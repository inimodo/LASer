"""One ComfyUI stage in the isolated worker. Arrays never enter ComfyUI's Python."""
from collections import Counter
import json
from pathlib import Path
import platform
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
from PIL import Image

from geometry_session import geometry_session
from scene_export import SceneExporter
from worker import (bake_texture, check_coverage, get_tile, inspect_scan, laser_classes,
                    load_tiles, log, mesh_parts)


def progress(index, count, label):
    log(f'LASER_PROGRESS {index} {count} {label}')


def read_info(folder):
    return json.loads((Path(folder) / 'info.json').read_text(encoding='utf-8'))


def scan(args, work):
    paths, origin, crs, count, rgb, maximum = inspect_scan(Path(args.scan))
    if not count:
        raise ValueError('The selected scan contains no points.')
    size = ' × '.join(f'{v:.1f}' for v in maximum - origin)
    summary = (f'{len(paths)} file(s) · {count:,} points\n'
               f'Extent from local origin: {size} m\n'
               f'CRS: {crs or "missing — verify metre units"}\n'
               f'LAS RGB: {"available" if rgb else "absent"}')
    return summary, {'scan': args.scan}


def tile_path(folder, key):
    return Path(folder) / f'tile_{key[0]}_{key[1]}.npz'


def tile_preview(path, xyz, labels):
    if not len(xyz):
        return
    xy = xyz[:, :2]
    scale = 381 / max(float(np.ptp(xy, axis=0).max()), .01)
    x, y = np.rint((xy - xy.min(axis=0)) * scale).astype(int).T
    # Keep the highest measured return per pixel.
    z_order = xyz[:, 2].argsort()
    palette = np.array([[173, 189, 199], [39, 183, 183], [255, 170, 72],
                        [133, 201, 88], [208, 126, 223]], np.uint8)
    pixels = np.full((384, 384, 3), [20, 29, 38], np.uint8)
    pixels[382 - y[z_order], x[z_order] + 1] = palette[labels[z_order]]
    Image.fromarray(pixels).save(path)


def tiles(args, work):
    if not 0 <= args.overlap < args.tile_size / 2:
        raise ValueError('Overlap must be less than half the tile size.')
    source = Path(read_info(args.scan_folder)['scan'])
    counts = Counter()
    with tempfile.TemporaryDirectory(dir=work) as raw:
        spool = Path(raw)
        origin, keys, count, rgb, crs = load_tiles(source, spool, args.tile_size, args.voxel, args.max_points)
        if not keys:
            raise ValueError('No usable points after removing noise and non-finite coordinates.')
        selected = keys[:args.preview_tiles] if args.preview_tiles else keys
        for i, key in enumerate(selected, 1):
            xyz, colors, cls, valid = get_tile(spool, key, args.tile_size, args.overlap, args.voxel, args.max_points)
            labels = laser_classes(cls) if args.segmentation == 'LAS classification' else np.zeros_like(cls)
            if i == 1:
                tile_preview(work / 'preview.png', xyz, labels)
            amounts = np.bincount(labels, minlength=5)
            counts.update(dict(zip(('Other', 'Terrain', 'Buildings', 'Vegetation', 'Props'), map(int, amounts))))
            np.savez(tile_path(work, key), xyz=xyz, colors=colors, labels=labels, valid=valid)
            progress(i, len(selected), f'Tile {key} · {len(xyz):,} samples')
    info = dict(origin_lidar_xyz=origin.tolist(), crs=crs, units='metres', obj_axes='Z-up',
                glb_axes='Y-up', glb_from_local_xyz=['x', 'z', '-y'], input_points=count,
                tile_count=len(keys), selected_tile_count=len(selected), keys=selected,
                has_rgb=rgb, tile_size=args.tile_size, voxel=args.voxel, max_points=args.max_points,
                segmentation=args.segmentation, overlap=args.overlap)
    summary = (f'{len(selected):,} / {len(keys):,} tiles selected\n'
               f'{sum(counts.values()):,} samples incl. overlap\n' +
               '\n'.join(f'{k}: {v:,}' for k, v in counts.items() if v))
    return summary, info


def mesh(args, work):
    info = read_info(args.tiles_folder)
    keys = [tuple(k) for k in info.pop('keys')]
    args.voxel, args.tile_size, args.max_points = info['voxel'], info['tile_size'], info['max_points']
    info.update(method=args.method, vegetation=args.vegetation, max_gap=args.max_gap,
                warnings=[], assets=[], vegetation_instances=[])
    total = 0
    with tempfile.TemporaryDirectory(dir=work) as tmp, geometry_session(args, Path(tmp)) as build:
        for i, key in enumerate(keys, 1):
            with np.load(tile_path(args.tiles_folder, key), allow_pickle=False) as tile:
                xyz, labels = tile['xyz'], tile['labels']
            for name, kind, ix, levels in mesh_parts(args, key, xyz, labels, build, info):
                entry = dict(name=name, tile=key, lods=[], triangles=len(levels[0][1]),
                             reconstruction='Delaunay' if kind == 'terrain' else args.method)
                entry['class'] = kind
                total += entry['triangles']
                for level, (verts, faces, uv) in levels.items():
                    stem = name if level == 0 else f'{name}_LOD{level}'
                    if level:
                        entry['lods'].append({'level': level})
                    np.savez(work / (stem + '.npz'), verts=verts, faces=faces, uv=uv)
                np.save(work / (name + '.npy'), ix, allow_pickle=False)
                info['assets'].append(entry)
                log(f'{name} · {entry["triangles"]:,} triangles')
            progress(i, len(keys), f'Meshed tile {key}')
    check_coverage(keys, info)
    summary = (f'{len(info["assets"]):,} objects · {total:,} triangles\n'
               f'{len(info["tiles_without_mesh"])} tiles without meshes\n'
               f'{len(info["vegetation_instances"])} foliage placements\n'
               f'{sum(len(a["lods"]) for a in info["assets"])} extra LODs')
    return summary, info


def variants(asset):
    yield asset['name'], 0, asset
    for lod in asset['lods']:
        yield f'{asset["name"]}_LOD{lod["level"]}', lod['level'], lod


def geometry(folder, name):
    with np.load(Path(folder) / (name + '.npz'), allow_pickle=False) as data:
        return data['verts'], data['faces'], data['uv']


def bake(args, work):
    info = read_info(args.mesh_folder)
    origin = np.asarray(info['origin_lidar_xyz'])
    info['crs'] = args.lidar_crs or info['crs']
    sources = []
    projector = ortho = None
    if args.photos:
        from registered_photos import PhotoProjector
        projector = PhotoProjector(args.photos)
        sources.append('registered_photos')
    if args.orthophoto:
        from orthophoto import OrthophotoProjector
        ortho = OrthophotoProjector(args.orthophoto, info['crs'])
        sources.append('orthophoto')
    if info.pop('has_rgb'):
        sources.append('LAS RGB')
    elif not sources:
        info['warnings'].append('No scan RGB or imagery. Textures are neutral gray.')
    else:
        info['warnings'].append('Uncovered areas without LAS RGB use neutral gray.')
    info['texture_source'] = ' + '.join(sources) or 'neutral_gray'
    previous = None
    try:
        for i, asset in enumerate(info['assets'], 1):
            if previous != asset['tile']:
                previous = asset['tile']
                with np.load(tile_path(args.tiles_folder, previous), allow_pickle=False) as tile:
                    xyz, colors, valid = tile['xyz'], tile['colors'], tile['valid']
            ix = np.load(Path(args.mesh_folder) / (asset['name'] + '.npy'), allow_pickle=False)
            support = xyz[ix], colors[ix], valid[ix]
            for name, level, target in variants(asset):
                size = max(256, args.texture_size // (2 ** level))
                image, stats = bake_texture(geometry(args.mesh_folder, name), *support, origin,
                                            size, projector, xyz, ortho, max(info['max_gap'], info['voxel'] * 4))
                image.save(work / (name + '.png'))
                if i == 1 and level == 0:
                    image.thumbnail((384, 384))
                    image.save(work / 'preview.png')
                target.update(stats)
            progress(i, len(info['assets']), f'Baked {asset["name"]}')
    finally:
        if ortho is not None:
            ortho.close()
    summary = (f'{info["texture_source"]}\n{len(info["assets"])} atlases at {args.texture_size} px\n'
               f'Average ortho coverage: {np.mean([a["orthophoto_coverage"] for a in info["assets"]]):.1%}\n'
               f'Average photo coverage: {np.mean([a["photo_coverage"] for a in info["assets"]]):.1%}')
    return summary, info


def export(args, work):
    info = read_info(args.bake_folder)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    info.update(status='running', worker_python=platform.python_version(), scenes={}, output_mode=args.mode)

    def save():
        tmp = out / 'manifest.tmp'
        tmp.write_text(json.dumps(info, indent=2), encoding='utf-8')
        tmp.replace(out / 'manifest.json')

    save()
    try:
        with tempfile.TemporaryDirectory(dir=out) as tmp, SceneExporter(out, Path(tmp), args.mode) as writer:
            for i, asset in enumerate(info['assets'], 1):
                for name, level, target in variants(asset):
                    with Image.open(Path(args.bake_folder) / (name + '.png')) as image:
                        target.update(writer.add(out / name, *geometry(args.mesh_folder, name), image,
                                                 lod=bool(level)))
                progress(i, len(info['assets']), f'Exported {asset["name"]}')
            info['scenes'] = writer.finish()
        if 'unity' in info['scenes']:
            info['unity_from_local_xyz'] = ['x', 'z', 'y']
        if 'blend' in info['scenes']:
            info['blend_from_local_xyz'] = ['x', 'y', 'z']
        info['status'] = 'complete'
    except BaseException as exc:
        info.update(status='failed', error=str(exc))
        raise
    finally:
        save()
    scene = next(iter(info['scenes'].values()), '')
    return f'{len(info["assets"])} objects · {args.mode}\n{out / scene}', {
        'scene': scene, 'warnings': info['warnings']}


if __name__ == '__main__':
    stage, folder = sys.argv[1:]
    work = Path(folder)
    args = SimpleNamespace(**json.loads((work / 'request.json').read_text(encoding='utf-8')))
    fn = {'scan': scan, 'tiles': tiles, 'mesh': mesh, 'bake': bake, 'export': export}[stage]
    summary, info = fn(args, work)
    if info.get('warnings'):
        summary += f'\n{len(info["warnings"])} warning(s) · {info["warnings"][-1]}'
    # Keep potentially large tile, placement and asset lists out of the ComfyUI process.
    if stage != 'export':
        (work / 'info.json').write_text(json.dumps(info), encoding='utf-8')
    result = {'summary': summary, 'scene': info.get('scene')}
    (work / 'result.json').write_text(json.dumps(result), encoding='utf-8')
