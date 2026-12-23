"""One ComfyUI stage in the isolated worker. Arrays never enter ComfyUI's Python."""
from collections import Counter
import json
from pathlib import Path
import platform
import shutil
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
from PIL import Image

from blend_budget import DEFAULT_BUDGET_MIB, describe
from campus_core import cpu_threads, spatial_sample, tile_indices
from instances import classify_drone, tile_path
from geometry_session import geometry_session
from scene_export import SceneExporter
from worker import (bake_texture, check_coverage, get_tile, inspect_scan, laser_classes,
                    load_tiles, log, mesh_parts)


def progress(index, count, label):
    log(f'LASER_PROGRESS {index} {count} {label}')


def read_info(folder):
    return json.loads((Path(folder) / 'info.json').read_text(encoding='utf-8'))


def scan(args, work):
    info = dict(scan=args.scan)
    options = {k: v for k, v in vars(args).items() if k.startswith('bag_')}
    paths, origin, crs, count, rgb, maximum = inspect_scan(
        Path(args.scan), cache=work, metadata=info, options=options)
    if not count:
        raise ValueError('The selected scan contains no points.')
    size = ' × '.join(f'{v:.1f}' for v in maximum - origin)
    summary = f'{len(paths)} file(s) · {count:,} points\nExtent from local origin: {size} m\n'
    if 'rosbag' in info:
        bag = info['rosbag']
        if bag.get('decoder'):
            summary += (f'ROS1 Ouster packets · {bag["topic"]} · {bag["frames"]} frames\n'
                        f'{bag["sensor"]} · {bag["columns"]} × {bag["beams"]} · {bag["calibration"]}\n')
        else:
            summary += f'ROS1 PointCloud2 · {bag["topic"]} · {bag["frames"]} / {bag["available_frames"]} frames\n'
        summary += (f'{bag["source_frame"]} → {bag["target_frame"]} · {bag["alignment"]}\n'
                    f'{bag["color_source"]} · no CRS supplied by ROS')
        if bag['chain']:
            summary += '\nPose sources: ' + ', '.join(step['source'] for step in bag['chain'])
        if bag['alignment'] in ('Estimate motion (ICP)', 'Ouster SLAM'):
            summary += '\nEstimated local trajectory. Check for drift.'
    else:
        summary += (f'CRS: {crs or "missing — verify metre units"}\n'
                    f'LAS RGB: {"available" if rgb else "absent"}')
    info.update(crs=crs, bounds=[*origin[:2].tolist(), *maximum[:2].tolist()])
    return summary, info


def _copy_poses(info, source, destination):
    if 'rosbag' in info:
        name = info['rosbag']['poses']
        shutil.copyfile(Path(source)/name, destination/name)


def images(args, work):
    from orthophoto import OrthophotoProjector
    scan = read_info(args.scan_folder)
    ortho = OrthophotoProjector(args.orthophoto, args.lidar_crs or scan['crs'], scan['bounds'])
    report = ortho.report()
    ortho.close()
    readers = ', '.join(sorted(set(item['reader'] for item in report)))
    return f'{len(report)} overlapping orthophoto(s) · {readers}', {'images': report}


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


def _aerial_network(source, spool, origin, overhead):
    """Run the pretrained network over the whole scan, or say why it does not apply."""
    from aerial_ai import AerialIndex, MODEL
    from worker import return_chunks, scan_paths
    folder = spool/'aerial'
    folder.mkdir()
    index = AerialIndex(folder)
    for xyz, codes, returns in return_chunks(scan_paths(source)):
        xyz = xyz-origin
        keep = ~overhead.mask(xyz)
        index.add(xyz[keep], codes[keep], returns[keep])
    reason = index.reason()
    if reason:
        return None, reason
    return index.predict(lambda i, n: progress(i, n, f'{MODEL} window')), ''


def tiles(args, work):
    if not 0 <= args.overlap < args.tile_size / 2:
        raise ValueError('Overlap must be less than half the tile size.')
    scan_info = read_info(args.scan_folder)
    source = Path(scan_info['scan'])
    city = args.segmentation == 'City AI'
    if city and 'rosbag' in scan_info:
        raise ValueError('City AI requires aerial LAS/LAZ. Use laser_scene.json for street scans.')
    street = args.segmentation == 'Street LiDAR' or ('rosbag' in scan_info and
              args.segmentation in ('LAS + drone inference', 'LAS + facade repair'))
    counts = Counter()
    from street_shading import IntensityRange
    intensity = IntensityRange() if 'intensity_scale' in scan_info.get('rosbag', {}) else None
    inferred = linked = repaired = roads = 0
    with tempfile.TemporaryDirectory(dir=work) as raw:
        from city_roofs import GradeIndex
        grade = GradeIndex() if city else None
        spool = Path(raw)
        origin, keys, count, rgb, crs = load_tiles(source, spool, args.tile_size, args.voxel, args.max_points,
                                                    cache=Path(args.scan_folder), metadata=scan_info, grade_index=grade)
        aerial, skipped = None, ''
        if grade is not None:
            grade.prepare()
            from overhead import LISTED_RETURNS, Overhead, relabel
            overhead = Overhead(((key, get_tile(spool, key, args.tile_size, max(args.overlap, 3.), args.voxel,
                                                args.max_points)[0], None) for key in keys), args.tile_size)
            aerial, skipped = _aerial_network(source, spool, origin, overhead)
            if aerial is not None:
                from aerial_ai import NetworkEvidence
                evidence = NetworkEvidence()
        if not keys:
            raise ValueError('No usable points after removing noise and non-finite coordinates.')
        selected = keys[:args.preview_tiles] if args.preview_tiles else keys
        for i, key in enumerate(selected, 1):
            xyz, colors, cls, valid = get_tile(spool, key, args.tile_size, args.overlap, args.voxel, args.max_points)
            if city:
                keep = ~overhead.mask(xyz)
                xyz, colors, cls, valid = xyz[keep], colors[keep], cls[keep], valid[keep]
            labels = laser_classes(cls) if args.segmentation != 'none' else np.zeros_like(cls)
            links = np.empty((0, 2), np.int32)
            extra = {}
            if city:
                from city_ai import classify, road_mask
                votes = None if aerial is None else aerial.query(xyz)
                labels, links = classify(xyz, cls, grade, votes)
                extra['codes'] = cls.astype(np.uint8)
                extra['road'] = road_mask(xyz, cls, colors, valid, labels == 1)
                owned = np.all(tile_indices(xyz, args.tile_size) == key, axis=1)
                if votes is not None:
                    evidence.add(xyz[owned], labels[owned], votes[owned])
                inferred += int(np.count_nonzero(owned & (cls <= 1) & (labels != 0)))
                repaired += int(np.count_nonzero(owned & np.isin(cls, [3, 4, 5]) & (labels == 2)))
                linked += int(np.count_nonzero(owned[np.unique(links[:, 0])]))
                roads += int(np.count_nonzero(owned & extra['road']))
            elif street or args.segmentation in ('LAS + drone inference', 'LAS + facade repair'):
                prior = labels
                labels, links = classify_drone(xyz, labels, repair=args.segmentation == 'LAS + facade repair',
                                               street=street)
                inferred += int(np.count_nonzero((prior == 0) & (labels != 0)))
                # An overlap can see the same balcony from several tiles.
                source_ids = links[:, 0]
                owned = np.all(tile_indices(xyz[source_ids], args.tile_size) == key, axis=1)
                linked += int(owned.sum())
                repaired += int(np.count_nonzero(prior[source_ids[owned]] == 3))
            if intensity is not None:
                intensity.update(colors, valid)
            if i == 1:
                tile_preview(work / 'preview.png', xyz, labels)
            amounts = np.bincount(labels, minlength=5)
            counts.update(dict(zip(('Other', 'Terrain', 'Buildings', 'Vegetation', 'Props'), map(int, amounts))))
            np.savez(tile_path(work, key), xyz=xyz, colors=colors, labels=labels, valid=valid,
                     facade_links=links, **extra)
            progress(i, len(selected), f'Tile {key} · {len(xyz):,} samples')
    removed = 0
    if city:
        parts = overhead.parts+relabel(work, selected, args.tile_size)
        removed = sum(map(len, parts))
        listed = [part for part in parts if len(part) >= LISTED_RETURNS]
        if listed:
            np.savez(work/'overhead.npz', *listed)
    info = dict(origin_lidar_xyz=origin.tolist(), crs=crs, units='metres', blend_axes='Z-up', input_points=count,
                tile_count=len(keys), selected_tile_count=len(selected), keys=selected,
                has_rgb=rgb, tile_size=args.tile_size, voxel=args.voxel, max_points=args.max_points,
                segmentation=args.segmentation, street_lidar=street, overlap=args.overlap, inferred_samples=inferred,
                linked_facade_samples=linked, repaired_vegetation_samples=repaired,
                scan_bounds=scan_info.get('bounds'))
    if 'rosbag' in scan_info:
        info['rosbag'] = scan_info['rosbag']
        if intensity is not None:
            info['rosbag']['intensity_levels'] = intensity.levels().tolist()
        _copy_poses(info, args.scan_folder, work)
    summary = (f'{len(selected):,} / {len(keys):,} tiles selected\n'
               f'{sum(counts.values()):,} samples incl. overlap\n' +
               '\n'.join(f'{k}: {v:,}' for k, v in counts.items() if v))
    if city:
        from city_ai import MODEL, LAYERS
        info.update(classifier=MODEL, layer_counts=dict(zip(LAYERS, counts.values())), road_samples=roads)
        if aerial is not None:
            from aerial_ai import MODEL as NETWORK
            info['classifier'] = f'{NETWORK} + {MODEL}'
            evidence.save(work)
        elif skipped:
            info['classifier_note'] = f'Pretrained aerial network not used because {skipped}.'
        summary = (f'{info["classifier"]}\n{len(selected)} / {len(keys)} tiles · including overlap\n' +
                   ' · '.join(f'{k} {v:,}' for k, v in info['layer_counts'].items()) +
                   f'\n{roads:,} road samples · {repaired:,} vegetation labels reassigned to structures')
        info['overhead_samples_removed'] = removed
        if removed:
            summary += f'\n{removed:,} returns from cranes, cables or strays set aside'
        if skipped:
            summary += '\n'+info['classifier_note']
    if street:
        summary += '\nStreet LiDAR · vertical surfaces can form buildings without roofs'
    if inferred:
        summary += f'\n{inferred:,} inferred sample labels'
    if street or args.segmentation in ('LAS + drone inference', 'LAS + facade repair'):
        summary += (f'\nGeometric classification · {linked:,} facade returns linked to roofs'
                    f'\n{repaired:,} supplied vegetation labels changed (excluding overlap)')
    return summary, info


def _store_mesh(work, info, entry, levels):
    name = entry['name']
    entry.update(lods=[], triangles=len(levels[0][1]))
    for level, (verts, faces, uv) in levels.items():
        stem = name if level == 0 else f'{name}_LOD{level}'
        if level:
            entry['lods'].append({'level': level})
        np.savez(work / (stem + '.npz'), verts=verts, faces=faces, uv=uv)
    info['assets'].append(entry)
    log(f'{name} · {entry["triangles"]:,} triangles · {entry["reconstruction"]}')


def _objects(args, keys, build, work, tmp, info):
    from buildings import building_shell, facade_mask
    from instances import KINDS, ObjectIndex
    from facade_ai import FacadeFilter
    from street import street_surface
    from cleanup import keep_returns
    log('Grouping objects across tile boundaries')
    index = ObjectIndex(keys, args, tmp)
    info['joined_wings'] = index.joined_wings
    counts = Counter()
    clean = getattr(args, 'clean_objects', False)
    info.update(clean_objects=clean, removed_samples=0, removed_objects=0)
    if info.get('street_lidar'):
        from city_quality import GroundIndex
        from city_models import Incomplete
        from city_pipeline import street_object
        ground_index = GroundIndex(work)
        for surface in info['assets']:
            if surface['class'] == 'terrain':
                with np.load(work/(surface['name']+'.npz')) as data:
                    ground_index.add(surface['name'], surface['tile'], data['verts'])
    for label, tiles, xyz, colors, valid, ground in index.objects(info):
        if clean:
            keep = keep_returns(xyz, ground, label, args.voxel)
            if keep.sum() < 30:
                info['removed_objects'] += 1
                info['removed_samples'] += len(xyz)
                continue
            info['removed_samples'] += int((~keep).sum())
            xyz, colors, valid = xyz[keep], colors[keep], valid[keep]
        if info.get('street_lidar') and label in (3, 4):
            try:
                entry, model = street_object(xyz, ground, tiles, ground_index, args.voxel, args.triangle_budget)
            except Incomplete:
                info['removed_objects'] += 1
                info['removed_samples'] += len(xyz)
                continue
            kind = entry['class']
            counts[kind] += 1
            name = f'{kind}_{counts[kind]:05d}'
            entry['name'] = name
            _store_mesh(work, info, entry, {0: model})
            np.savez(work / (name + '_support.npz'), xyz=xyz, colors=colors, valid=valid)
            continue
        kind = KINDS[label]
        counts[kind] += 1
        name = f'{kind}_{counts[kind]:05d}'
        if label == 3 and args.vegetation == 'instances':
            info['vegetation_instances'].append(dict(name=name, center_xyz=xyz.mean(0).tolist(),
                bbox_min=xyz.min(0).tolist(), bbox_max=xyz.max(0).tolist(), point_count=len(xyz)))
            continue
        entry = dict(name=name, tile=tiles[0], source_tiles=tiles, reconstruction=args.method)
        entry['class'] = 'vegetation' if label == 3 else kind
        shell = levels = None
        extra = {}
        guided = args.building_mode == 'Scan-guided walls'
        refinement = FacadeFilter() if guided and label == 2 and getattr(args, 'refine_facades', False) else None
        if label == 2 and guided and info.get('street_lidar'):
            wall = street_surface(xyz, ground, args.voxel, args.max_gap, args.triangle_budget, refinement)
            if wall is not None:
                vertices, faces, uv, stats = wall
                shell = vertices, faces
                if len(faces) <= args.triangle_budget and not args.lods:
                    levels = {0: (vertices, faces, uv)}
                entry.update(stats, reconstruction='Measured street facade')
                extra['facade'] = np.ones(len(xyz), bool)
        if shell is None and label == 2 and (guided or args.building_mode == 'Roof + inferred walls'):
            completed = building_shell(xyz, ground, args.voxel, guided=guided, max_gap=args.max_gap,
                                       budget=args.triangle_budget, refinement=refinement, clean=clean,
                                       infer_windows=getattr(args, 'infer_windows', False))
            if completed is None:
                info['warnings'].append(f'{name}: no reliable roof footprint. Using {args.method} on the samples.')
            else:
                vertices, faces, stats = completed
                side = facade_mask(xyz, vertices[:stats['roof_vertices']])
                if stats['inferred_walls']:
                    shell = vertices, faces
                    method = 'Roof + fitted facade' if stats['facade_samples'] else 'Roof + inferred walls'
                    entry.update(stats, reconstruction=method)
                    extra['facade'] = side
                elif guided and side.sum() >= 30:
                    info['warnings'].append(f'{name}: no nearby ground. Using {args.method} on the roof and side returns.')
                else:
                    shell = vertices, faces
                    entry.update(stats, reconstruction='Roof triangulation')
                    info['warnings'].append(f'{name}: no reliable ground near the roof. Wall base unknown.')
        if shell is not None and refinement and refinement.samples:
            entry.update(facade_refinement='Local depth MLP', neural_wall_samples=refinement.samples)
        if levels is None:
            points, = spatial_sample(xyz, args.voxel, args.max_points)
            if shell is None and len(points) < 30:
                info['warnings'].append(f'{name}: too few samples after voxel filtering.')
                continue
            try:
                levels = build(points, None, False, shell=shell)
            except Exception as exc:
                raise RuntimeError(f'{name}: reconstruction failed: {exc}') from exc
        if not levels:
            info['warnings'].append(f'{name}: no supported triangles.')
            continue
        _store_mesh(work, info, entry, levels)
        np.savez(work / (name + '_support.npz'), xyz=xyz, colors=colors, valid=valid, **extra)


def mesh(args, work):
    info = read_info(args.tiles_folder)
    keys = [tuple(k) for k in info.pop('keys')]
    args.voxel, args.tile_size, args.max_points = info['voxel'], info['tile_size'], info['max_points']
    args.street_lidar = info.get('street_lidar', False)
    grouped = hasattr(args, 'object_spacing')
    info.update(method=args.method, vegetation=args.vegetation, max_gap=args.max_gap,
                warnings=[], assets=[], vegetation_instances=[], cpu_threads=cpu_threads())
    if 'rosbag' in info:
        _copy_poses(info, args.tiles_folder, work)
        if info['rosbag']['alignment'] in ('Estimate motion (ICP)', 'Ouster SLAM'):
            info['warnings'].append('Estimated trajectory in first-scan coordinates. Drift is possible.')
    if grouped:
        info.update(building_mode=args.building_mode, object_spacing_m=args.object_spacing)
        if info['selected_tile_count'] < info['tile_count']:
            info['warnings'].append('Preview boundaries may truncate buildings and trees. Use all tiles for the final scene.')
    with tempfile.TemporaryDirectory(dir=work) as tmp, geometry_session(args, Path(tmp)) as build:
        for i, key in enumerate(keys, 1):
            with np.load(tile_path(args.tiles_folder, key), allow_pickle=False) as tile:
                xyz, labels = tile['xyz'], tile['labels']
            if info.get('street_lidar') and getattr(args, 'clean_objects', False):
                from street import smooth_road
                xyz[labels == 1] = smooth_road(xyz[labels == 1])
            if grouped:
                labels[labels != 1] = 255  # only ground here, no anonymous mesh fallback
            for name, kind, ix, levels in mesh_parts(args, key, xyz, labels, build, info):
                entry = dict(name=name, tile=key, reconstruction='Delaunay' if kind == 'terrain' else args.method)
                entry['class'] = kind
                _store_mesh(work, info, entry, levels)
                np.save(work / (name + '.npy'), ix, allow_pickle=False)
            progress(i, len(keys)+int(grouped), f'Meshed tile {key}')
        if grouped:
            _objects(args, keys, build, work, Path(tmp), info)
            progress(len(keys)+1, len(keys)+1, 'Reconstructed individual objects')
    check_coverage(keys, info)
    assets = info['assets']
    counts = Counter(a['class'] for a in assets)
    inferred_only = sum(bool(a.get('inferred_walls')) and not a.get('facade_samples') for a in assets)
    fitted = [a for a in assets if a.get('facade_samples')]
    info['reconstruction_counts'] = dict(Counter(a['reconstruction'] for a in assets))
    neural = info['reconstruction_counts'].get('NKSR', 0)
    neural_buildings = sum(a['class'] == 'building' and a['reconstruction'] == 'NKSR' for a in assets)
    if inferred_only and info.get('building_mode') == 'Scan-guided walls':
        info['warnings'].append(f'{inferred_only} building(s) lack usable side returns. '
                                'Their walls follow the roof outline.')
    summary = (f'{len(assets):,} objects · {sum(a["triangles"] for a in assets):,} triangles\n'
               f'{counts["building"]} buildings · {len(fitted)} with fitted relief · '
               f'{inferred_only} with only inferred walls\n'
               f'NKSR (AI) · {neural} meshes including {neural_buildings} buildings\n'
               f'{counts["vegetation"]} vegetation meshes · {counts["prop"]} props\n'
               f'{len(info["tiles_without_mesh"])} tiles without meshes\n'
               f'{len(info["vegetation_instances"])} foliage placements\n'
               f'{sum(len(a["lods"]) for a in assets)} extra LODs')
    if info.get('building_mode') == 'Scan-guided walls':
        refined = [a for a in assets if a.get('neural_wall_samples')]
        street = info['reconstruction_counts'].get('Measured street facade', 0)
        panels = sum(a.get('street_panels', 0) for a in assets)
        joins = sum(a.get('inferred_corner_joins', 0) for a in assets)
        summary += (f'\n{street} street buildings · {panels} measured panels · {joins} inferred corner joins'
                    f'\n{len(refined)} buildings refined with local neural filter')
        fill = sum(asset.get('roof_gap_fill_m2', 0.) for asset in assets)
        summary += f'\nRoof wings joined: {info["joined_wings"]} · {fill:.1f} m² of short roof gaps inferred'
    if info.get('clean_objects'):
        summary += f'\nCleanup · {info["removed_samples"]:,} returns · {info["removed_objects"]} whole objects removed'
    info['inferred_windows'] = sum(a.get('inferred_windows', 0) for a in assets)
    if info['inferred_windows']:
        summary += f'\n{info["inferred_windows"]} illustrative windows (unmeasured)'
        info['warnings'].append('Illustrative recessed windows are procedural estimates.')
    if fitted:
        coverage = np.mean([a['facade_coverage'] for a in fitted])
        sparse = sum(a['facade_coverage'] < .10 for a in fitted)
        summary += f'\nMean scan support on fitted facades: {coverage:.1%} · gaps inferred'
        if sparse:
            summary += f'\n{sparse} fitted building(s) have under 10% wall support'
    return summary, info


def variants(asset):
    yield asset['name'], 0, asset
    for lod in asset['lods']:
        yield f'{asset["name"]}_LOD{lod["level"]}', lod['level'], lod


def geometry(folder, name):
    with np.load(Path(folder) / (name + '.npz'), allow_pickle=False) as data:
        return data['verts'], data['faces'], data['uv']


def texture_resolution(asset, points, maximum, adaptive):
    """Allocate extra pixels to buildings with multiple elevations and roof charts."""
    if not adaptive:
        return maximum
    building = asset['class'] == 'building'
    limit = maximum if building else min(2048, maximum)
    if 'source_tiles' not in asset:
        return limit
    extent = float(np.ptp(points, axis=0).max())
    density = 64
    if building:
        density = 256 if maximum >= 8192 else 128
    return min(limit, 2 ** int(np.ceil(np.log2(max(256., density*extent)))))


def bake_batch(args, work, info, atlas, preview=True):
    log('Atlas rasterization: ' + atlas.name)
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
        ortho = OrthophotoProjector(args.orthophoto, info['crs'], info.get('scan_bounds'))
        sources.append('orthophoto')
    bag = info.get('rosbag', {})
    shading = None
    if 'intensity_scale' in bag:
        shading = getattr(args, 'bag_shading', 'Filtered intensity')
        info['bag_shading'] = shading
    if info.pop('has_rgb') and shading != 'Neutral':
        sources.append(shading or bag.get('color_source', 'LAS RGB'))
    elif shading == 'Neutral':
        if not sources:
            sources.append('neutral_gray')
    elif not sources:
        info['warnings'].append('No scan RGB or imagery. Textures are neutral gray.')
    else:
        info['warnings'].append('Uncovered areas without LAS RGB use neutral gray.')
    info['texture_source'] = ' + '.join(sources) or 'neutral_gray'
    previous = None
    try:
        for i, asset in enumerate(info['assets'], 1):
            keys = asset.get('source_tiles', [asset['tile']])
            if previous != keys:
                previous = keys
                with np.load(tile_path(args.tiles_folder, keys[0]), allow_pickle=False) as tile:
                    xyz, colors, valid = tile['xyz'], tile['colors'], tile['valid']
                for key in keys[1:]:
                    with np.load(tile_path(args.tiles_folder, key), allow_pickle=False) as tile:
                        xyz = np.concatenate((xyz, tile['xyz']))
                    if len(xyz) > info['max_points']:
                        xyz, = spatial_sample(xyz, info['voxel'], info['max_points'])
            facade = None
            if 'source_tiles' in asset:
                with np.load(Path(args.mesh_folder) / (asset['name'] + '_support.npz')) as points:
                    support = points['xyz'], points['colors'], points['valid']
                    if 'facade' in points:
                        facade = points['facade']
            else:
                ix = np.load(Path(args.mesh_folder) / (asset['name'] + '.npy'), allow_pickle=False)
                support = xyz[ix], colors[ix], valid[ix]
            if shading == 'Filtered intensity':
                from street_shading import filtered_intensity
                levels = bag.get('intensity_levels', [0., .5, 1.])
                support = support[0], filtered_intensity(*support, levels), support[2]
            elif shading == 'Neutral':
                support = support[0], support[1], np.zeros_like(support[2])
            resolution = texture_resolution(asset, support[0], args.texture_size,
                                            getattr(args, 'adaptive_textures', False))
            if 'atlas_columns' in asset:
                # Each leaf triangle needs a few texels of its own.
                resolution = max(resolution, min(2048, args.texture_size, 2**int(np.ceil(np.log2(5*asset['atlas_columns'])))))
            for name, level, target in variants(asset):
                size = max(256, resolution // (2 ** level))
                image, stats = bake_texture(geometry(args.mesh_folder, name), *support, origin,
                                            size, projector, xyz, ortho, max(info['max_gap'], info['voxel'] * 4),
                                            rasterizer=atlas, facade=facade, windows=asset.get('window_layout'),
                                            neutral_uv=asset.get('neutral_uv'), foliage=asset.get('foliage'),
                                            plain_walls=asset.get('checked', False))
                target['atlas_device'] = atlas.name
                image.save(work / (name + '.png'))
                if preview and i == 1 and level == 0:
                    image.thumbnail((384, 384))
                    image.save(work / 'preview.png')
                target.update(stats)
            progress(i, len(info['assets']), f'Baked {asset["name"]}')
    finally:
        if ortho is not None:
            info['orthophotos'] = ortho.report()
            ortho.close()
    info['atlas_device'] = atlas.name
    if atlas.reason:
        info['atlas_cpu_reason'] = atlas.reason
    return info


def bake(args, work):
    from acceleration import TextureRasterizer
    from parallel_work import cuda_cards, parallel_bake
    info = read_info(args.mesh_folder)
    _copy_poses(info, args.mesh_folder, work)
    mode = getattr(args, 'acceleration', 'CPU')
    cards = cuda_cards(mode)
    if len(cards) >= 2 and len(info['assets']) >= 2:
        log(f'Baking on {len(cards)} CUDA devices')
        info = parallel_bake(args, work, info, cards)
    else:
        info = bake_batch(args, work, info, TextureRasterizer(mode))
    sizes = sorted({a['texture_size'] for a in info['assets']})
    dimensions = ' / '.join(map(str, sizes))
    summary = (f'{info["texture_source"]} · {info["atlas_device"]}\n{len(info["assets"])} atlases at {dimensions} px\n'
               f'Average ortho coverage: {np.mean([a["orthophoto_coverage"] for a in info["assets"]]):.1%}\n'
               f'Average photo coverage: {np.mean([a["photo_coverage"] for a in info["assets"]]):.1%}')
    info['cuda_color_texels'] = sum(target['cuda_color_texels'] for asset in info['assets']
                                     for _, _, target in variants(asset))
    summary += f'\n{info["cuda_color_texels"]:,} scan colors sampled on CUDA'
    if 'orthophotos' in info:
        used = sum(row['used'] for row in info['orthophotos'])
        summary += f'\n{used} of {len(info["orthophotos"])} images sampled'
        if not used:
            info['warnings'].append('No valid orthophoto texels. Check scan alignment and raster coverage.')
    summary += f'\nAverage neutral area: {np.mean([a["neutral_coverage"] for a in info["assets"]]):.1%}'
    return summary, info


def export(args, work):
    info = read_info(args.bake_folder)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    info.update(status='running', worker_python=platform.python_version(), scenes={}, output_mode='scene-blend')

    diagnostics = work

    def save():
        tmp = diagnostics / 'manifest.tmp'
        tmp.write_text(json.dumps(info, indent=2), encoding='utf-8')
        tmp.replace(diagnostics / 'manifest.json')

    save()
    try:
        _copy_poses(info, args.bake_folder, diagnostics)
        if 'class_map' in info:
            shutil.copyfile(Path(args.mesh_folder)/'preview.png', diagnostics/info['class_map'])
        if 'rejection_map' in info:
            shutil.copyfile(Path(args.mesh_folder)/info['rejection_map'], diagnostics/info['rejection_map'])
        budget = getattr(args, 'blender_texture_budget_mib', DEFAULT_BUDGET_MIB)
        with (tempfile.TemporaryDirectory(dir=out) as tmp,
              SceneExporter(out, Path(tmp), blender_texture_budget_mib=budget) as writer):
            for i, asset in enumerate(info['assets'], 1):
                name = asset['name']
                mesh = geometry(args.mesh_folder, name)
                if 'collections' not in asset:
                    from city_categories import collection_path
                    asset['collections'] = collection_path(asset['class'], mesh[0], asset)
                with Image.open(Path(args.bake_folder) / (name + '.png')) as image:
                    surface = None
                    if asset.get('checked'):
                        from surface_materials import assign
                        surface = assign(*mesh, image, asset['class'], asset.get('facade_layout'))
                        if surface:
                            asset['inferred_materials_m2'] = surface[3]
                    writer.add(out / name, *mesh, image, metadata=asset, surface=surface)
                progress(i, len(info['assets']), f'Exported {name}')
            info.update(blend_from_local_xyz=['x', 'y', 'z'], scenes={'blend': 'scene.blend'},
                        blend_object_pivots='Bottom center for solids. World placement preserved.')
            save()
            for path in ('manifest.json', info.get('class_map'), info.get('rejection_map'), info.get('rosbag', {}).get('poses')):
                if path:
                    shutil.copyfile(diagnostics/path, Path(tmp)/path)
            info['scenes'] = writer.finish()
            writer.record_blender(info)
        info['status'] = 'complete'
    except BaseException as exc:
        info.update(status='failed', error=str(exc))
        raise
    finally:
        save()
    scene = next(iter(info['scenes'].values()), '')
    summary = f'{len(info["assets"])} objects · Blender\n{out / scene}'
    if 'blend_textures' in info:
        summary += '\n' + describe(info['blend_textures'])
    return summary, {'scene': scene, 'warnings': info['warnings']}


def run_stage(stage, work, params):
    args = SimpleNamespace(**params)
    if stage in ('objects', 'models', 'verify'):
        from city_pipeline import split, reconstruct, verify
        fn = {'objects': split, 'models': reconstruct, 'verify': verify}[stage]
    else:
        fn = {'scan': scan, 'images': images, 'tiles': tiles, 'mesh': mesh, 'bake': bake, 'export': export}[stage]
    summary, info = fn(args, work)
    if info.get('warnings'):
        summary += f'\n{len(info["warnings"])} warning(s) · {info["warnings"][-1]}'
    # Keep potentially large tile, placement and asset lists out of the ComfyUI process.
    if stage != 'export':
        (work / 'info.json').write_text(json.dumps(info), encoding='utf-8')
    result = {'summary': summary, 'scene': info.get('scene')}
    (work / 'result.json').write_text(json.dumps(result), encoding='utf-8')
    return summary


if __name__ == '__main__':
    stage, folder = sys.argv[1:]
    work = Path(folder)
    run_stage(stage, work, json.loads((work / 'request.json').read_text(encoding='utf-8')))
