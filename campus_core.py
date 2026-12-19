"""Dependency-light geometry / export utilities. All positions are in metres, Z-up."""
from pathlib import Path
import json
import os
import numpy as np


def cpu_threads():
    """Use all available logical cores on a 9950X3D, respecting process affinity."""
    return min(32, getattr(os, 'process_cpu_count', os.cpu_count)() or 1)


def tile_indices(xyz, size):
    if size <= 0:
        raise ValueError('tile_size must be positive')
    return np.floor(np.asarray(xyz)[:, :2] / size).astype(np.int64)


def spatial_sample(xyz, spacing, limit, *arrays):
    """Keep representative measured samples, rather than averaging across edges."""
    xyz = np.asarray(xyz)
    if not len(xyz):
        return (xyz, *arrays)
    if spacing > 0:
        cells = np.floor(xyz / spacing).astype(np.int64)
        _, pick = np.unique(cells, axis=0, return_index=True)
    else:
        pick = np.arange(len(xyz))
    if len(pick) > limit:
        # Deterministic, spread over the sorted spatial cells.
        pick = pick[np.linspace(0, len(pick)-1, limit, dtype=np.int64)]
    return (xyz[pick], *(np.asarray(a)[pick] for a in arrays))


def laser_classes(cls):
    """Conservative mapping of common ASPRS classes; unknown remains unknown."""
    cls = np.asarray(cls)
    out = np.zeros(len(cls), dtype=np.uint8)
    out[np.isin(cls, [2, 11])] = 1  # terrain / road
    out[cls == 6] = 2  # building
    out[np.isin(cls, [3, 4, 5])] = 3  # vegetation
    out[np.isin(cls, [15, 16, 17])] = 4  # towers, connectors, bridge decks
    out[np.isin(cls, [7, 18])] = 255  # noise
    return out


def similarity(src, dst):
    """Fit y = scale * R @ x + t, using surveyed corresponding points."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 3 or len(src) < 3:
        raise ValueError('Need matching arrays of at least three 3D control points')
    a, b = src-src.mean(0), dst-dst.mean(0)
    if np.linalg.matrix_rank(a) < 2 or np.linalg.matrix_rank(b) < 2:
        raise ValueError('Control points must not be collinear')
    u, s, vt = np.linalg.svd(a.T @ b)
    d = np.ones(3); d[-1] = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag(d) @ u.T
    scale = np.dot(s,d) / np.sum(a*a)
    t = dst.mean(0)-scale*(r@src.mean(0))
    residual = np.linalg.norm(src @ r.T * scale + t - dst, axis=1)
    return scale, r, t, residual


def project(points, world_to_camera, intrinsics):
    """Camera uses COLMAP axes (+x right,+y down,+z forward), pixel units."""
    m = np.asarray(world_to_camera, dtype=float)
    q = np.asarray(points, dtype=float) @ m[:3,:3].T + m[:3,3]
    z = q[:,2]
    fx, fy, cx, cy = intrinsics
    with np.errstate(divide='ignore', invalid='ignore'):
        u = q[:,0] / z * fx + cx
        v = q[:,1] / z * fy + cy
    return u,v,z


def obj_export(path, verts, faces, uv=None, image=None):
    path = Path(path)
    has_uv = uv is not None and image is not None
    if has_uv:
        mtl = path.with_suffix('.mtl')
        mtl.write_text(f'newmtl campus\nKd 1 1 1\nmap_Kd {Path(image).name}\n', encoding='utf-8')
    with path.open('w', encoding='utf-8') as f:
        f.write('# CampusRebuild | metres, Z-up, shared local origin\n')
        if has_uv: f.write(f'mtllib {mtl.name}\nusemtl campus\n')
        obj_geometry(f, verts, faces, uv if has_uv else None)


def obj_geometry(f, verts, faces, uv=None, offset=0):
    """Append one object, keeping position and UV indices in lockstep."""
    np.savetxt(f, verts, fmt='v %.6f %.6f %.6f')
    if uv is not None:
        np.savetxt(f, uv, fmt='vt %.8f %.8f')
        i = np.asarray(faces, dtype=np.int64)+1+offset
        for a,b,c in i:
            f.write(f'f {a}/{a} {b}/{b} {c}/{c}\n')
    else:
        np.savetxt(f, np.asarray(faces,dtype=np.int64)+1+offset, fmt='f %d %d %d')


def raster_surface(vertices, faces, uvs, size, return_normals=False, *, row_start=0, rows=None):
    """Rasterize UV charts into world positions; image y goes down, UV v goes up."""
    coords = np.asarray(uvs, float)*[size, -size]+[-.5,size-.5]
    verts = np.asarray(vertices, float)
    rows = size-row_start if rows is None else rows
    pos = np.zeros((rows,size,3), dtype=np.float32)
    valid = np.zeros((rows,size), dtype=bool)
    normals = np.zeros((rows,size,3), dtype=np.float32) if return_normals else None
    faces = np.asarray(faces, dtype=int)
    if rows < size:
        y = coords[faces, 1]
        faces = faces[(y.max(axis=1) >= row_start) & (y.min(axis=1) < row_start+rows)]
    for tri in faces:
        a,b,c = coords[tri]; e=b-a; g=c-a
        det=e[0]*g[1]-e[1]*g[0]
        if abs(det)<1e-10: continue
        lo=np.maximum(np.ceil(np.min([a,b,c],axis=0)).astype(int),0)
        hi=np.minimum(np.floor(np.max([a,b,c],axis=0)).astype(int),size-1)
        lo[1] = max(lo[1], row_start)
        hi[1] = min(hi[1], row_start+rows-1)
        if np.any(hi<lo): continue
        xx,yy=np.meshgrid(np.arange(lo[0],hi[0]+1),np.arange(lo[1],hi[1]+1))
        dx,dy=xx-a[0],yy-a[1]
        beta=(dx*g[1]-dy*g[0])/det; gamma=(e[0]*dy-e[1]*dx)/det
        ok=(beta>=-1e-6)&(gamma>=-1e-6)&(beta+gamma<=1+1e-6)
        if not np.any(ok): continue
        yy -= row_start
        pa,pb,pc=verts[tri]
        pos[yy[ok],xx[ok]]=pa+beta[ok,None]*(pb-pa)+gamma[ok,None]*(pc-pa)
        valid[yy[ok],xx[ok]]=True
        if return_normals:
            normal=np.cross(pb-pa,pc-pa); length=np.linalg.norm(normal)
            if length>1e-12: normals[yy[ok],xx[ok]]=normal/length
    return (pos,valid,normals) if return_normals else (pos,valid)


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))
