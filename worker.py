"""Local, tiled campus reconstruction: LAS/LAZ -> a textured scene or tiled assets.
Run in a separate Python environment. Windows defaults to Poisson on CPU. NKSR requires a separate AI worker.
"""
from pathlib import Path
import argparse, json, os, tempfile, gc, uuid
import numpy as np
from campus_core import tile_indices, spatial_sample, laser_classes, raster_surface
from scene_export import MODES, SceneExporter


def log(msg): print(msg,flush=True)


def load_tiles(source, spool, tile_size, voxel, max_points):
    import laspy
    paths=sorted(p for p in source.rglob('*') if p.is_file() and p.suffix.lower() in ('.las', '.laz')) if source.is_dir() else [source]
    if not paths: raise FileNotFoundError('No LAS/LAZ files found')
    boxes=[]; crs_values=[]; has_rgb=False
    for p in paths:
        with laspy.open(p) as fh:
            h=fh.header; boxes.append((h.mins,h.maxs))
            try:
                crs=h.parse_crs(); crs_values.append(str(crs) if crs else None)
                if crs and crs.is_geographic: raise ValueError('LAS must be projected into metric coordinates, not longitude/latitude')
                if crs and crs.axis_info and any(abs(x.unit_conversion_factor-1)>1e-6 for x in crs.axis_info[:2]):
                    raise ValueError('LAS horizontal units must be metres; reproject first')
            except ValueError: raise
            except Exception: crs_values.append(None)
    if len(set(v for v in crs_values if v is not None))>1: raise ValueError('Input LAS files have differing CRS; reproject to one CRS first')
    origin=np.floor(np.min([b[0] for b in boxes],axis=0)).astype(float)
    count=0; serial=0; keys=set()
    for p in paths:
        log(f'Reading {p.name}')
        with laspy.open(p) as fh:
            for chunk in fh.chunk_iterator(500_000):
                pts=np.column_stack((chunk.x,chunk.y,chunk.z)).astype(float)-origin
                cl=np.asarray(chunk.classification,dtype=np.uint8)
                dims=set(chunk.point_format.dimension_names)
                if {'red','green','blue'}<=dims:
                    rgb=np.column_stack((chunk.red,chunk.green,chunk.blue)).astype(np.float32)
                    # LAS standard RGB is 16-bit. Detect common 8-bit-in-16-bit files per chunk.
                    scale=65535 if rgb.max(initial=0)>255 else 255
                    rgb/=scale; has_rgb=True
                    rgb_valid=np.ones(len(pts),np.uint8)
                else:
                    rgb=np.zeros((len(pts),3),np.float32); rgb_valid=np.zeros(len(pts),np.uint8)
                keep=np.isfinite(pts).all(1)&~np.isin(cl,[7,18]); count+=int(keep.sum())
                pts,cl,rgb,rgb_valid=pts[keep],cl[keep],rgb[keep],rgb_valid[keep]
                ij=tile_indices(pts,tile_size)
                unique, inv=np.unique(ij,axis=0,return_inverse=True)
                order=np.argsort(inv); bounds=np.r_[0,np.cumsum(np.bincount(inv,minlength=len(unique)))]
                for i,key in enumerate(unique):
                    ids=order[bounds[i]:bounds[i+1]]; key=tuple(map(int,key)); keys.add(key)
                    # Preserve original color samples for later texture baking; cap each load later.
                    q,r,c,rv=spatial_sample(pts[ids],voxel*.5,max_points,rgb[ids],cl[ids],rgb_valid[ids])
                    folder=spool/f'{key[0]}_{key[1]}'; folder.mkdir(exist_ok=True)
                    np.savez(folder/f'{serial:08}.npz',xyz=q.astype(np.float32),rgb=r,cls=c,rgb_valid=rv)
                serial+=1
    return origin, sorted(keys), count, has_rgb, crs_values[0] if crs_values else None


def get_tile(spool,key,size,overlap,voxel,limit):
    # Incrementally merge, bounding RAM even for unusually dense scans.
    q=np.empty((0,3),np.float32); RGB=q.copy(); cl=np.empty(0,np.uint8); rv=cl.copy()
    x,y=key; lo=np.array([x*size,y*size])-overlap; hi=(np.array([x,y])+1)*size+overlap
    for i in range(x-1,x+2):
        for j in range(y-1,y+2):
            for file in sorted((spool/f'{i}_{j}').glob('*.npz')):
                with np.load(file) as s:
                    pts=s['xyz']; keep=np.all((pts[:,:2]>=lo)&(pts[:,:2]<hi),axis=1)
                    q=np.concatenate([q,pts[keep]]); RGB=np.concatenate([RGB,s['rgb'][keep]])
                    cl=np.concatenate([cl,s['cls'][keep]]); rv=np.concatenate([rv,s['rgb_valid'][keep]])
                if len(q)>limit*2:
                    q,RGB,cl,rv=spatial_sample(q,voxel*.5,limit,RGB,cl,rv)
    return spatial_sample(q,voxel*.5,limit,RGB,cl,rv)


def clusters(points, cell_size=1.0, minimum=100):
    """Connected occupied XY cells: efficient approximate object instance separation."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    cells,inv=np.unique(np.floor(points[:,:2]/cell_size).astype(np.int64),axis=0,return_inverse=True)
    lookup={tuple(c):i for i,c in enumerate(cells)}; rows=[]; cols=[]
    for i,(x,y) in enumerate(cells):
        for dx,dy in [(1,0),(0,1),(1,1),(1,-1)]:
            j=lookup.get((x+dx,y+dy))
            if j is not None: rows.append(i); cols.append(j)
    a=coo_matrix((np.ones(len(rows)),(rows,cols)),shape=(len(cells),len(cells))).tocsr()
    _,labels=connected_components(a,directed=False); point_labels=labels[inv]
    order=np.argsort(point_labels); starts=np.r_[0,np.cumsum(np.bincount(point_labels))]
    small=[]
    for i in range(len(starts)-1):
        ids=order[starts[i]:starts[i+1]]
        if len(ids)>=minimum: yield ids
        else: small.append(ids)
    # Don't silently delete small clusters; preserve as pooled geometry.
    if small: yield np.concatenate(small)


def ground_mesh(pts, voxel):
    import open3d as o3d
    from scipy.spatial import Delaunay, QhullError
    # Select the measured point nearest the median height in each XY cell.
    cell=np.floor(pts[:,:2]/voxel).astype(np.int64)
    _,inv=np.unique(cell,axis=0,return_inverse=True)
    order=np.argsort(inv); cuts=np.r_[0,np.cumsum(np.bincount(inv))]; keep=[]
    for i,j in zip(cuts[:-1],cuts[1:]):
        ids=order[i:j]; keep.append(ids[np.argmin(abs(pts[ids,2]-np.median(pts[ids,2])))])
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
            mesh,density=o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(cloud,depth=depth,n_threads=4)
            mesh.remove_vertices_by_mask(np.asarray(density)<np.quantile(density,.06))
        return mesh


def trim_mesh(mesh, pts, key, size, max_gap):
    """Drop triangles far from measured data, then assign by centroid to tile.
    This avoids overlap drawing and most unsupported sheets, not a watertight seam guarantee.
    """
    from scipy.spatial import cKDTree
    v=np.asarray(mesh.vertices); f=np.asarray(mesh.triangles)
    if not len(f): return mesh
    centers=v[f].mean(1); ix=tile_indices(centers,size)
    valid=(ix[:,0]==key[0])&(ix[:,1]==key[1])
    tree=cKDTree(pts); dist=tree.query(centers,workers=4)[0]
    # Centroid may be farther from samples on wide flat faces; threshold tuned by user.
    valid &= dist<=max_gap
    mesh.remove_triangles_by_mask(~valid); mesh.remove_unreferenced_vertices()
    mesh.remove_degenerate_triangles(); mesh.remove_duplicated_triangles(); mesh.remove_duplicated_vertices(); return mesh


def atlas_export(exporter, base, mesh, support, support_rgb, support_valid, origin, texture_size, projector, photo_support, ortho=None, ortho_tolerance=.7, *, lod=False):
    import xatlas
    from scipy.spatial import cKDTree
    from scipy.ndimage import distance_transform_edt
    from PIL import Image
    v=np.asarray(mesh.vertices,dtype=np.float32); f=np.asarray(mesh.triangles,dtype=np.uint32)
    vm,tri,uv=xatlas.parametrize(v,f)
    verts=v[vm]; tri=np.asarray(tri).reshape(-1,3)
    positions,valid,normals=raster_surface(verts,tri,uv,texture_size,return_normals=True)
    if not valid.any(): raise RuntimeError('Texture atlas rasterization yielded no valid texels')
    flat=positions[valid]; colors=np.full((len(flat),3),.55,np.float32); photo_coverage=0.0; ortho_coverage=0.0
    if support_valid.any():
        tree=cKDTree(support[support_valid.astype(bool)]); d,idx=tree.query(flat,workers=4)
        colors[:]=support_rgb[support_valid.astype(bool)][idx]
    if ortho is not None:
        colors,covered=ortho.colors(flat,normals[valid],photo_support,origin,colors,ortho_tolerance); ortho_coverage=float(covered.mean())
    if projector is not None:
        colors,covered=projector.colors(flat,photo_support,origin,colors); photo_coverage=float(covered.mean())
    img=np.zeros((texture_size,texture_size,3),np.uint8); img[valid]=(np.clip(colors,0,1)*255+.5).astype(np.uint8)
    # Pad the gutters using nearest valid texel to avoid black seams at mip levels.
    _,indices=distance_transform_edt(~valid,return_indices=True)
    img=img[tuple(indices)]
    files = exporter.add(base, verts, tri, uv, Image.fromarray(img), lod=lod)
    return {**files, 'triangles':int(len(tri)),'vertices':int(len(verts)),'photo_coverage':photo_coverage,'orthophoto_coverage':ortho_coverage,'texture_size':texture_size}


def main(args):
    if not args.scan.strip():
        raise ValueError('Provide a LAS/LAZ file or scan directory')
    source = Path(args.scan).expanduser().resolve()
    out = (Path(args.output).expanduser().resolve() if args.output else
           Path.cwd() / 'output' / f'run_{uuid.uuid4().hex[:8]}')
    log(f'Output: {out}')
    log(f'Non-terrain reconstruction: {args.method} ({args.device if args.method == "NKSR" else "CPU, conventional"})')
    if not source.exists(): raise FileNotFoundError(source)
    if source.is_file() and source.suffix.lower() not in ['.las','.laz']: raise ValueError('Expected LAS or LAZ')
    if not 0<=args.overlap<args.tile_size/2: raise ValueError('Overlap must be nonnegative and below half the tile size')
    if args.preview_tiles < 0: raise ValueError('Preview tile count must be zero (all) or positive')
    if out.exists() and any(out.iterdir()): raise ValueError('Output directory must be empty (prevents overwriting existing assets)')
    out.mkdir(parents=True,exist_ok=True)
    manifest={'status':'running','output_mode':args.output_mode,'scenes':{},'assets':[],'warnings':[],'vegetation_instances':[]}
    def save():
        tmp=out/'manifest.tmp'; tmp.write_text(json.dumps(manifest,indent=2)); tmp.replace(out/'manifest.json')
    save()
    projector=None; ortho=None
    try:
        if args.photos:
            from registered_photos import PhotoProjector
            projector=PhotoProjector(args.photos)
        model = None
        with (tempfile.TemporaryDirectory(prefix='campus-spool-', dir=out) as directory,
              SceneExporter(out, Path(directory), args.output_mode) as exporter):
            spool=Path(directory); origin,keys,count,has_rgb,crs=load_tiles(source,spool,args.tile_size,args.voxel,args.max_points)
            if args.orthophoto:
                from orthophoto import OrthophotoProjector
                ortho=OrthophotoProjector(args.orthophoto,args.lidar_crs or crs)
            manifest.update(origin_lidar_xyz=origin.tolist(),crs=args.lidar_crs or crs,units='metres',obj_axes='Z-up',glb_axes='Y-up',input_points=count,tile_count=len(keys),method=args.method,texture_source=('registered_photos+orthophoto' if projector and ortho else 'registered_photos' if projector else 'orthophoto' if ortho else 'LAS RGB' if has_rgb else 'neutral_gray'))
            if not has_rgb and projector is None and ortho is None: manifest['warnings'].append('No registered photographs or LiDAR RGB: textures are neutral gray, not real appearance.')
            if ortho and not has_rgb and not projector: manifest['warnings'].append('Orthophoto only: steep facades and uncovered areas use neutral gray. Ground-level photographs or LAS RGB are required for true facade textures.')
            if args.preview_tiles: keys=keys[:args.preview_tiles]
            manifest.update(selected_tile_count=len(keys), vegetation=args.vegetation,
                            glb_from_local_xyz=['x', 'z', '-y'])
            for number,key in enumerate(keys,1):
                log(f'Tile {number}/{len(keys)}: {key}')
                q,rgb,cl,rv=get_tile(spool,key,args.tile_size,args.overlap,args.voxel,args.max_points)
                if len(q)<50: continue
                labels=laser_classes(cl) if args.segmentation!='none' else np.zeros(len(cl),np.uint8)
                if args.segmentation=='RandLA-Net':
                    from segmentation import classify_external
                    labels=classify_external(q,rgb,rv,labels,args.seg_python,args.seg_config,args.seg_checkpoint,spool)
                groups=[(0,'unclassified'),(1,'terrain'),(2,'building'),(3,'vegetation'),(4,'prop')]
                for label,name in groups:
                    ids=np.flatnonzero(labels==label)
                    if len(ids)<50: continue
                    segments=clusters(q[ids], max(.65,args.voxel*4),100) if label in (2,3,4) else [np.arange(len(ids))]
                    for inst,sub in enumerate(segments,1):
                        ix=ids[sub]; pts=q[ix]
                        if len(pts)<50: continue
                        # Keep vegetation as placement metadata instead of reconstructing expensive leaves.
                        if label==3 and args.vegetation=='instances':
                            center=pts.mean(0)
                            if tuple(tile_indices(center[None,:],args.tile_size)[0])==key:
                                manifest['vegetation_instances'].append({'center_xyz':center.tolist(),'bbox_min':pts.min(0).tolist(),'bbox_max':pts.max(0).tolist(),'point_count':len(pts)})
                            continue
                        points,=spatial_sample(pts,args.voxel,args.max_points)
                        if len(points)<50: continue
                        stem=f'tile_{key[0]}_{key[1]}_{name}_{inst:03d}'; base=out/stem
                        try:
                            if label == 1:
                                mesh = ground_mesh(points, max(.1, args.voxel))
                                if mesh is None:
                                    manifest['warnings'].append(f'{stem}: insufficient non-collinear ground samples')
                                    continue
                            else:
                                if model is None:
                                    model = NeuralMesher(args.method, args.device)
                                mesh = model.mesh(points, args.voxel)
                            mesh=trim_mesh(mesh,points,key,args.tile_size,max(args.max_gap,args.voxel*3))
                        except Exception as e:
                            raise RuntimeError(f'{stem}: reconstruction failed; try larger voxel/less dense tile or smaller points cap: {e}') from e
                        if len(mesh.triangles)<4: continue
                        if len(mesh.triangles)>args.triangle_budget:
                            mesh=mesh.simplify_quadric_decimation(args.triangle_budget)
                        mesh.remove_degenerate_triangles(); mesh.remove_unreferenced_vertices()
                        if len(mesh.triangles) < 4:
                            continue
                        support = (pts, rgb[ix], rv[ix], origin)
                        projection = (projector, q, ortho, max(args.max_gap, args.voxel * 4))
                        stat = atlas_export(exporter, base, mesh, *support, args.texture_size, *projection)
                        entry = {'name': stem, 'class': name, 'tile': list(key),
                                 'reconstruction': 'Delaunay' if label == 1 else args.method,
                                 **stat, 'lods': []}
                        if args.lods:
                            for lod,ratio in [(1,.5),(2,.15)]:
                                target=max(4,int(len(mesh.triangles)*ratio)); low=mesh.simplify_quadric_decimation(target)
                                low.remove_degenerate_triangles(); low.remove_unreferenced_vertices()
                                if len(low.triangles)<4: continue
                                b = out / f'{stem}_LOD{lod}'
                                resolution = max(256, args.texture_size // (2 ** lod))
                                stat2 = atlas_export(exporter, b, low, *support, resolution, *projection, lod=True)
                                entry['lods'].append({'level':lod,**stat2})
                        manifest['assets'].append(entry); save(); log(f'  {stem} : {stat["triangles"]:,} triangles')
                        del mesh; gc.collect()
            meshed = {tuple(asset['tile']) for asset in manifest['assets']}
            missing = [key for key in keys if key not in meshed]
            manifest['tiles_without_mesh'] = missing
            if missing:
                manifest['warnings'].append(
                    f'{len(missing)} selected tile(s) produced no mesh. Check density, class labels, '
                    'voxel size and vegetation mode. Instance placements are metadata only.')
            for warning in manifest['warnings']:
                log(f'Warning: {warning}')
            if not meshed:
                raise RuntimeError('No mesh assets produced. Check manifest warnings and scan parameters.')
            manifest['scenes'] = exporter.finish()
            if 'unity' in manifest['scenes']:
                manifest['unity_from_local_xyz'] = ['x', 'z', 'y']
            if 'blend' in manifest['scenes']:
                manifest['blend_from_local_xyz'] = ['x', 'y', 'z']
            for scene in manifest['scenes'].values():
                log(f'Scene: {out / scene}')
        manifest['status']='complete'; save(); log(f'Finished: {len(manifest["assets"])} assets in {out}')
    except BaseException as e:
        manifest.update(status='failed',error=str(e)); save(); raise
    finally:
        if ortho is not None: ortho.close()


def parse():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scan',required=True); p.add_argument('--output',help='Empty directory (default: output/run_<id>)'); p.add_argument('--photos',default='')
    p.add_argument('--output-mode', choices=list(MODES), default='scene-glb',
                   help='GLB (default), OBJ, Blender, Unity, separate tiles, or all GLB/OBJ outputs')
    p.add_argument('--orthophoto',default=''); p.add_argument('--lidar-crs',default='')
    p.add_argument('--method', choices=['NKSR', 'Poisson'], default='Poisson' if os.name == 'nt' else 'NKSR')
    p.add_argument('--device', choices=['cuda', 'cpu'])
    p.add_argument('--segmentation',choices=['LAS classification','RandLA-Net','none'],default='LAS classification')
    p.add_argument('--seg-python',default=''); p.add_argument('--seg-config',default=''); p.add_argument('--seg-checkpoint',default='')
    p.add_argument('--tile-size',type=float,default=30); p.add_argument('--overlap',type=float,default=2); p.add_argument('--voxel',type=float,default=.12)
    p.add_argument('--max-points',type=int,default=400000); p.add_argument('--triangle-budget',type=int,default=40000); p.add_argument('--max-gap',type=float,default=.7)
    p.add_argument('--texture-size',type=int,choices=[256,512,1024,2048,4096],default=1024)
    p.add_argument('--vegetation',choices=['instances','mesh'],default='mesh'); p.add_argument('--preview-tiles',type=int,default=0,help='Limit tiles (default: 0 = full scan)'); p.add_argument('--lods',action='store_true')
    args = p.parse_args()
    if args.device is None:
        args.device = 'cuda' if args.method == 'NKSR' else 'cpu'
    return args

if __name__=='__main__': main(parse())
