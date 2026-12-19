"""Local, tiled campus reconstruction: LAS/LAZ/ROS1 bag -> a textured scene or tiled assets.
Run in a separate Python environment. Windows defaults to Poisson on CPU. NKSR requires a separate AI worker.
"""
from pathlib import Path
import argparse, json, os, platform, tempfile, gc, uuid
import numpy as np
from campus_core import tile_indices, spatial_sample, laser_classes
from scene_export import MODES, SceneExporter
from geometry_session import geometry_session


def log(msg): print(msg,flush=True)


def scan_paths(source):
    extensions = ('.las', '.laz', '.bag')
    paths = sorted(p for p in source.rglob('*') if p.is_file() and p.suffix.lower() in extensions) \
        if source.is_dir() else [source]
    if not paths or any(p.suffix.lower() not in extensions for p in paths):
        raise ValueError('Choose a LAS, LAZ or ROS1 .bag file, or a registered LAS/LAZ directory.')
    if len(paths) > 1 and any(p.suffix.lower() == '.bag' for p in paths):
        raise ValueError('Choose one .bag directly. Separate drives and LAS files may use different local frames.')
    return paths


def inspect_scan(source, *, cache=None, metadata=None, options=None):
    import laspy
    paths = scan_paths(source)
    if paths[0].suffix.lower() == '.bag':
        from rosbag_reader import prepare
        if cache is None:
            with tempfile.TemporaryDirectory() as tmp:
                return inspect_scan(source, cache=Path(tmp), metadata=metadata, options=options)
        bag = prepare(paths[0], cache, **(options or {}))
        if metadata is not None:
            metadata['rosbag'] = bag
        return (paths, np.asarray(bag['origin']), None, bag['points'],
                bag['color_source'] != 'neutral_gray', np.asarray(bag['maximum']))
    boxes=[]; crs_values=[]; has_rgb=False
    count = 0
    for p in paths:
        with laspy.open(p) as fh:
            h=fh.header; boxes.append((h.mins,h.maxs))
            count += h.point_count
            if {'red', 'green', 'blue'} <= set(h.point_format.dimension_names):
                has_rgb = True
            try:
                crs=h.parse_crs(); crs_values.append(str(crs) if crs else None)
                if crs and crs.is_geographic: raise ValueError('LAS must be projected into metric coordinates, not longitude/latitude')
                if crs and crs.axis_info and any(abs(x.unit_conversion_factor-1)>1e-6 for x in crs.axis_info[:2]):
                    raise ValueError('LAS horizontal units must be metres; reproject first')
            except ValueError: raise
            except Exception: crs_values.append(None)
    if len(set(v for v in crs_values if v is not None))>1: raise ValueError('Input LAS files have differing CRS; reproject to one CRS first')
    origin=np.floor(np.min([b[0] for b in boxes],axis=0)).astype(float)
    return paths, origin, crs_values[0], count, has_rgb, np.max([b[1] for b in boxes], axis=0)


def _las_chunks(paths):
    import laspy
    for p in paths:
        log(f'Reading {p.name}')
        with laspy.open(p) as fh:
            for chunk in fh.chunk_iterator(500_000):
                pts=np.column_stack((chunk.x,chunk.y,chunk.z)).astype(float)
                cl=np.asarray(chunk.classification,dtype=np.uint8)
                dims=set(chunk.point_format.dimension_names)
                if {'red','green','blue'}<=dims:
                    rgb=np.column_stack((chunk.red,chunk.green,chunk.blue)).astype(np.float32)
                    # LAS standard RGB is 16-bit. Detect common 8-bit-in-16-bit files per chunk.
                    scale=65535 if rgb.max(initial=0)>255 else 255
                    rgb/=scale
                    rgb_valid=np.ones(len(pts),np.uint8)
                else:
                    rgb=np.zeros((len(pts),3),np.float32); rgb_valid=np.zeros(len(pts),np.uint8)
                yield pts, cl, rgb, rgb_valid


def load_tiles(source, spool, tile_size, voxel, max_points, *, cache=None, metadata=None, options=None):
    info = metadata if metadata is not None else {}
    cache = cache or spool
    if 'rosbag' not in info:
        paths, origin, crs, _, has_rgb, _ = inspect_scan(source, cache=cache, metadata=info, options=options)
    if 'rosbag' in info:
        from rosbag_reader import chunks
        bag = info['rosbag']
        origin, crs = np.asarray(bag['origin']), None
        has_rgb = bag['color_source'] != 'neutral_gray'
        stream = chunks(cache, bag)
    else:
        stream = _las_chunks(paths)
    count, keys = 0, set()
    for serial, (pts, cl, rgb, rgb_valid) in enumerate(stream):
        pts = pts-origin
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
    return origin, sorted(keys), count, has_rgb, crs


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


# Keep position, normal, projection and nearest-neighbour buffers independent
# of atlas resolution. All bands use the same UV grid and color sources.
ATLAS_BAND_PIXELS = 2 * 1024**2


def bake_texture(geometry, support, support_rgb, support_valid, origin, texture_size, projector,
                 photo_support, ortho=None, ortho_tolerance=.7, *, rasterizer=None, facade=None, windows=None,
                 neutral_uv=None):
    from scipy.ndimage import distance_transform_edt
    from PIL import Image
    from acceleration import ColorLookup, TextureRasterizer

    if rasterizer is None:
        rasterizer = TextureRasterizer('CPU')
    valid = np.zeros((texture_size, texture_size), bool)
    img = np.zeros((*valid.shape, 3), np.uint8)
    available = support_valid.astype(bool)
    sources = []
    # A roof-only flight has no evidence for wall color. Limit facade transfer
    # to nearby measured vertical returns rather than smearing roof RGB down.
    if available.any():
        sources.append((False, ColorLookup(support[available], rasterizer), support_rgb[available], np.inf))
        if facade is not None and (available & facade).any():
            wall = available & facade
            sources.append((True, ColorLookup(support[wall], rasterizer), support_rgb[wall], .75))

    # Camera selection must stay fixed across bands of the same object.
    if projector is not None:
        center = geometry[0].mean(axis=0, dtype=np.float64) + origin
    if windows:
        from window_detail import WindowColor
        panes = WindowColor(windows)
    photo_hits = ortho_hits = neutral = window_hits = 0
    stride = max(1, ATLAS_BAND_PIXELS // texture_size)
    for start in range(0, texture_size, stride):
        band = slice(start, min(start+stride, texture_size))
        positions, mask, normals = rasterizer(*geometry, texture_size, row_start=start, rows=band.stop-start)
        if not mask.any():
            continue
        valid[band] = mask
        if neutral_uv is not None:
            # Keep the unobserved closing cap in the atlas, but exclude it
            # from projection and nearest-return transfer (including roof RGB).
            u0, v0, u1, v1 = neutral_uv
            box = np.rint(np.array([1-v1, 1-v0, u0, u1])*texture_size).astype(int)
            area = np.s_[max(0, box[0]-start):max(0, box[1]-start), box[2]:box[3]]
            hidden = mask[area]
            neutral += np.count_nonzero(hidden)
            img[band][area][hidden] = 140
            hidden[:] = False
            if not mask.any():
                continue
        flat, normals = positions[mask], normals[mask]
        del positions
        colors = np.full((len(flat), 3), .55, np.float32)
        colored = np.zeros(len(flat), bool)
        walls = np.zeros(len(flat), bool) if facade is None else abs(normals[:, 2]) <= .65
        for is_wall, tree, rgb, distance in sources:
            targets = np.flatnonzero(walls == is_wall)
            if not len(targets):
                continue
            idx = tree.query(flat[targets], distance)
            hit = idx >= 0
            selected = targets[hit]
            colors[selected] = rgb[idx[hit]]
            colored[selected] = True
        if ortho is not None:
            colors, covered = ortho.colors(flat, normals, photo_support, origin, colors, ortho_tolerance)
            colored |= covered
            ortho_hits += np.count_nonzero(covered)
        if projector is not None:
            colors, covered = projector.colors(flat, photo_support, origin, colors, center=center)
            colored |= covered
            photo_hits += np.count_nonzero(covered)
        if windows:
            window_hits += panes.shade(flat, colors, colored)
        neutral += len(flat)-np.count_nonzero(colored)
        img[band][mask] = (np.clip(colors, 0, 1)*255+.5).astype(np.uint8)

    total = np.count_nonzero(valid)
    if not total:
        raise RuntimeError('Texture atlas rasterization yielded no valid texels')
    # Pad the gutters globally so a band boundary cannot become a seam.
    if total < valid.size:
        indices = distance_transform_edt(~valid, return_distances=False, return_indices=True)
        img = img[tuple(indices)]
    return Image.fromarray(img), dict(triangles=len(geometry[1]), vertices=len(geometry[0]),
                                      photo_coverage=photo_hits/total, orthophoto_coverage=ortho_hits/total,
                                      texture_size=texture_size, neutral_coverage=neutral/total,
                                      inferred_window_coverage=window_hits/total,
                                      cuda_color_texels=sum(tree.cuda_hits for _, tree, _, _ in sources))


def atlas_export(exporter, base, geometry, *args, lod=False):
    image, stats = bake_texture(geometry, *args)
    files = exporter.add(base, *geometry, image, lod=lod)
    return {**files, **stats}


def mesh_parts(args, key, q, labels, build, manifest):
    """Yield named UV meshes and indices of their measured support points."""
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
            stem=f'tile_{key[0]}_{key[1]}_{name}_{inst:03d}'
            try:
                levels = build(points, key, label == 1)
            except Exception as e:
                raise RuntimeError(f'{stem}: reconstruction failed: {e}') from e
            if levels is None:
                manifest['warnings'].append(f'{stem}: insufficient non-collinear ground samples')
                continue
            if not levels:
                continue
            yield stem, name, ix, levels


def check_coverage(keys, manifest):
    meshed = {tuple(key) for asset in manifest['assets']
              for key in asset.get('source_tiles', [asset['tile']])}
    missing = [key for key in keys if key not in meshed]
    manifest['tiles_without_mesh'] = missing
    if missing:
        manifest['warnings'].append(
            f'{len(missing)} selected tile(s) produced no mesh. Check density, class labels, '
            'voxel size and vegetation mode. Instance placements are metadata only.')
    for warning in manifest['warnings']:
        log(f'Warning: {warning}')
    if not meshed:
        raise RuntimeError('No mesh assets produced. Check density, class labels, voxel size and vegetation mode.')



def main(args):
    if not args.scan.strip():
        raise ValueError('Provide a LAS/LAZ file, ROS1 bag or scan directory')
    source = Path(args.scan).expanduser().resolve()
    out = (Path(args.output).expanduser().resolve() if args.output else
           Path.cwd() / 'output' / f'run_{uuid.uuid4().hex[:8]}')
    log(f'Output: {out}')
    log(f'Non-terrain reconstruction: {args.method} ({args.device if args.method == "NKSR" else "CPU, conventional"})')
    if not source.exists(): raise FileNotFoundError(source)
    scan_paths(source)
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
        with (tempfile.TemporaryDirectory(prefix='campus-spool-', dir=out) as directory,
              SceneExporter(out, Path(directory), args.output_mode) as exporter,
              geometry_session(args, Path(directory)) as build):
            manifest['worker_python'] = platform.python_version()
            spool = Path(directory)
            options = {k: v for k, v in vars(args).items() if k.startswith('bag_')}
            origin, keys, count, has_rgb, crs = load_tiles(source, spool, args.tile_size, args.voxel,
                                                           args.max_points, metadata=manifest, options=options)
            if 'rosbag' in manifest:
                poses = manifest['rosbag']['poses']
                (spool/poses).replace(out/poses)
                if manifest['rosbag']['alignment'] == 'Estimate motion (ICP)':
                    manifest['warnings'].append('Estimated ICP trajectory in first-scan coordinates. Drift is possible.')
            color_source = manifest.get('rosbag', {}).get('color_source', 'LAS RGB')
            if args.orthophoto:
                from orthophoto import OrthophotoProjector
                ortho=OrthophotoProjector(args.orthophoto,args.lidar_crs or crs)
            manifest.update(origin_lidar_xyz=origin.tolist(),crs=args.lidar_crs or crs,units='metres',obj_axes='Z-up',glb_axes='Y-up',input_points=count,tile_count=len(keys),method=args.method,texture_source=('registered_photos+orthophoto' if projector and ortho else 'registered_photos' if projector else 'orthophoto' if ortho else color_source if has_rgb else 'neutral_gray'))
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
                for stem, name, ix, levels in mesh_parts(args, key, q, labels, build, manifest):
                    base = out / stem
                    pts = q[ix]
                    support = (pts, rgb[ix], rv[ix], origin)
                    projection = (projector, q, ortho, max(args.max_gap, args.voxel * 4))
                    stat = atlas_export(exporter, base, levels.pop(0), *support, args.texture_size, *projection)
                    entry = {'name': stem, 'class': name, 'tile': list(key),
                             'reconstruction': 'Delaunay' if name == 'terrain' else args.method,
                             **stat, 'lods': []}
                    for lod, geometry in levels.items():
                        b = out / f'{stem}_LOD{lod}'
                        resolution = max(256, args.texture_size // (2 ** lod))
                        stat2 = atlas_export(exporter, b, geometry, *support, resolution, *projection, lod=True)
                        entry['lods'].append({'level':lod, **stat2})
                    manifest['assets'].append(entry); save(); log(f'  {stem} : {stat["triangles"]:,} triangles')
                    del levels; gc.collect()
            check_coverage(keys, manifest)
            if ortho:
                manifest['orthophotos'] = ortho.report()
                if not ortho.used:
                    manifest['warnings'].append('No valid orthophoto texels. Check scan alignment and raster coverage.')
            manifest['scenes'] = exporter.finish()
            if 'unity' in manifest['scenes']:
                manifest['unity_from_local_xyz'] = ['x', 'z', 'y']
            if 'blend' in manifest['scenes']:
                exporter.record_blender(manifest)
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
    from rosbag_reader import add_arguments
    add_arguments(p)
    args = p.parse_args()
    if args.device is None:
        args.device = 'cuda' if args.method == 'NKSR' else 'cpu'
    return args

if __name__=='__main__': main(parse())
