"""Open3D and xatlas operations shared by the Windows helper and WSL AI worker."""
import json
from pathlib import Path
import sys

import numpy as np
from campus_core import cpu_threads, tile_indices


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def ground_mesh(pts, voxel, budget=None):
    import open3d as o3d
    from scipy.spatial import Delaunay, QhullError
    # Select the measured point nearest the median height in each XY cell.
    # Keep street terrain a height field. Budget XY cells before triangulation
    # to avoid folding its UVs or splitting a road into tiny texture islands.
    spacing = voxel
    for _ in range(4):
        cell = np.floor(pts[:, :2]/spacing).astype(np.int64)
        cells, inv = np.unique(cell, axis=0, return_inverse=True)
        if budget is None or 2*len(cells) <= budget:
            break
        spacing *= np.sqrt(2.10*len(cells)/budget)
    inv = inv.ravel()
    order = np.lexsort((pts[:, 2], inv))
    counts = np.bincount(inv)
    keep = order[np.cumsum(counts) - 1 - counts//2]
    v=pts[keep]
    if len(v) < 3:
        return None
    try:
        faces = Delaunay(v[:, :2]).simplices
    except QhullError:
        # A scan strip at the edge of a tile may be a line, not a surface.
        if np.linalg.matrix_rank(v[:, :2].astype(float) - v[0, :2]) < 2:
            return None
        raise
    tri=v[faces]; dist=np.max(np.linalg.norm(tri-np.roll(tri,1,axis=1),axis=2),axis=1)
    faces=faces[dist<max(voxel*12,2.0)]
    m=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v),o3d.utility.Vector3iVector(faces)); m.remove_unreferenced_vertices()
    return m


class NeuralMesher:
    def __init__(self, mode, device):
        self.mode=mode; self.device=device; self.model=None
        if mode=='NKSR':
            import torch, nksr
            if device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA not available in worker; run GPU probe or select CPU (slow).')
            self.torch=torch; self.nksr=nksr; self.model=nksr.Reconstructor(torch.device(device))

    def mesh(self, pts, voxel):
        import open3d as o3d
        cloud=o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts.astype(float)))
        cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=max(voxel*5,.25),max_nn=40))
        try: cloud.orient_normals_consistent_tangent_plane(min(30,len(pts)-1))
        except RuntimeError as err: log(f'Warning: normal orientation incomplete: {err}')
        if self.mode=='NKSR':
            # Points are locally centered; no map-scale precision loss.
            offset=pts.mean(0); xyz=self.torch.as_tensor(pts-offset,device=self.device,dtype=self.torch.float32)
            normals=self.torch.as_tensor(np.asarray(cloud.normals).copy(),device=self.device,dtype=self.torch.float32)
            field=self.model.reconstruct(xyz,normals,voxel_size=voxel)
            result=field.extract_dual_mesh(mise_iter=1)
            verts=result.v.detach().cpu().numpy()+offset; faces=result.f.detach().cpu().numpy()
            mesh=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(verts),o3d.utility.Vector3iVector(faces))
            del xyz,normals,result,field
            if self.device=='cuda': self.torch.cuda.empty_cache()
        else:
            extent=max(np.ptp(pts,axis=0)); depth=int(np.clip(np.ceil(np.log2(max(extent/voxel,16))),5,10))
            mesh,density=o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(cloud,depth=depth,n_threads=cpu_threads())
            mesh.remove_vertices_by_mask(np.asarray(density)<np.quantile(density,.06))
        return mesh


def trim_mesh(mesh, pts, key, size, max_gap):
    """Drop triangles far from measured data, then assign by centroid to tile.
    This avoids overlap drawing and most unsupported sheets, not a watertight seam guarantee.
    """
    from scipy.spatial import cKDTree
    v=np.asarray(mesh.vertices); f=np.asarray(mesh.triangles)
    if not len(f): return mesh
    centers = v[f].mean(1)
    valid = np.ones(len(f), dtype=bool)
    if key is not None:
        valid &= np.all(tile_indices(centers, size) == key, axis=1)
    tree=cKDTree(pts); dist=tree.query(centers,workers=cpu_threads())[0]
    # Centroid may be farther from samples on wide flat faces; threshold tuned by user.
    valid &= dist<=max_gap
    mesh.remove_triangles_by_mask(~valid); mesh.remove_unreferenced_vertices()
    mesh.remove_degenerate_triangles(); mesh.remove_duplicated_triangles(); mesh.remove_duplicated_vertices(); return mesh


def unwrap(mesh):
    import xatlas
    verts = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.triangles, dtype=np.uint32)
    mapping, indices, uv = xatlas.parametrize(verts, faces)
    return verts[mapping], indices.reshape(-1, 3), uv


class GeometryBuilder:
    def __init__(self, *, method, device, voxel, tile_size, max_gap, triangle_budget, lods, clean_objects=False, street_lidar=False):
        self.street = street_lidar
        self.clean = clean_objects
        self.method, self.device = method, device
        self.voxel, self.tile_size = voxel, tile_size
        self.max_gap = max(max_gap, voxel * 3)
        self.budget, self.lods = triangle_budget, lods
        self.model = None

    def __call__(self, points, key, terrain, *, shell=None):
        if shell is not None:
            import open3d as o3d
            mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(shell[0]),
                                             o3d.utility.Vector3iVector(shell[1]))
        elif terrain:
            mesh = ground_mesh(points, max(.1, self.voxel), self.budget if self.street else None)
            if mesh is None:
                return None
        else:
            if self.model is None:
                self.model = NeuralMesher(self.method, self.device)
            mesh = self.model.mesh(points, self.voxel)
        # Completed walls deliberately span gaps without drone observations.
        if shell is None:
            mesh = trim_mesh(mesh, points, key, self.tile_size, self.max_gap)
        if key is None and shell is None and len(mesh.triangles):
            component, counts, areas = mesh.cluster_connected_triangles()
            tiny = np.asarray(counts) < min(100, max(counts)*.02)
            if self.clean:
                # A tiny detached patch can still have hundreds of triangles
                # at high Poisson depth. Cull by physical area as well.
                tiny |= np.asarray(areas) < min(.25, .02*max(areas))
            mesh.remove_triangles_by_mask(tiny[np.asarray(component)])
            mesh.remove_unreferenced_vertices()
        planar_uv = terrain and self.street and len(mesh.triangles) <= self.budget
        if len(mesh.triangles) > self.budget:
            mesh = mesh.simplify_quadric_decimation(self.budget)
        mesh.remove_degenerate_triangles()
        mesh.remove_unreferenced_vertices()
        if len(mesh.triangles) < 4:
            return {}
        if planar_uv:
            verts = np.asarray(mesh.vertices, dtype=np.float32)
            faces = np.asarray(mesh.triangles, dtype=np.uint32)
            xy = verts[:, :2]
            uv = (xy-xy.min(axis=0))/np.maximum(np.ptp(xy, axis=0), 1.e-6)
            levels = {0: (verts, faces, uv)}
        else:
            levels = {0: unwrap(mesh)}
        if self.lods:
            for lod, ratio in [(1, .5), (2, .15)]:
                target = max(4, int(len(mesh.triangles) * ratio))
                low = mesh.simplify_quadric_decimation(target)
                low.remove_degenerate_triangles()
                low.remove_unreferenced_vertices()
                if len(low.triangles) >= 4:
                    levels[lod] = unwrap(low)
        return levels


def serve(spool, options):
    """Reuse the imported native libraries for every object in this run."""
    build = GeometryBuilder(**options)
    for line in sys.stdin:
        key, terrain, has_shell = json.loads(line)
        if not terrain and not has_shell and options["method"] == "NKSR":
            raise RuntimeError("NKSR needs the separate WSL2 AI worker. See docs/guide.md.")
        points = np.load(spool / 'points.npy', allow_pickle=False)
        shell = None
        if has_shell:
            with np.load(spool / 'shell.npz', allow_pickle=False) as arrays:
                shell = arrays['vertices'], arrays['faces']
        levels = build(points, key, terrain, shell=shell)
        if levels:
            np.savez(spool / 'geometry.npz', **{
                f'{name}{lod}': array for lod, arrays in levels.items()
                for name, array in zip(('v', 'f', 'uv'), arrays)
            })
        response = None if levels is None else list(levels)
        del levels, points
        # Native libraries can print diagnostics to stdout.
        print('\nLASER_RESULT ' + json.dumps(response), flush=True)


if __name__ == '__main__':
    serve(Path(sys.argv[1]), json.loads(sys.argv[2]))
