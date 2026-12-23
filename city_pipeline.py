"""Disk-backed object and quality checkpoints for the strict LAS/LAZ graph."""
from collections import Counter
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.spatial import cKDTree

from aerial_ai import NetworkEvidence
from city_ai import KINDS, instance_model, shape_features, roof_groups
from city_models import Incomplete, radial_object, terrain
from city_preview import ClassMap
from city_categories import collection_path, dimensions
from city_sections import buildings, is_large_roof
from city_quality import GroundIndex, check_mesh, scan_support
from city_trace import SHEET, TraceIds, describe_candidate, largest, lost_buildings, save_sheet
from campus_core import tile_indices
from cleanup import keep_returns
from facade_layout import RESERVE, add_windows
from ground_fill import GroundFill
from instances import ObjectIndex, crowns, tile_path
from worker import log


def _read(folder):
    return json.loads((Path(folder)/'info.json').read_text(encoding='utf-8'))


def _counts(items):
    return ' · '.join(f'{name} {n}' for name, n in sorted(Counter(items).items())) or 'None'


NETWORK_SHARE = .75
EXPECTED = {2: ('building',), 3: ('tree', 'shrub')}
TRACE = ('trace_id', 'parent', 'point_layer', 'center_xyz', 'samples', 'source_tiles', 'footprint_m2',
         'outline_near_ground', 'class', 'confidence')


def _reject(info, stage, name, reason, item=()):
    """Keep the measurements behind a decision, not only its message."""
    entry = dict(stage=stage, name=name, reason=str(reason))
    entry.update((k, item[k]) for k in TRACE if k in item)
    entry.update(getattr(reason, 'evidence', {}))
    info['rejected'].append(entry)


def _local_grade(points, ground):
    distance, ix = cKDTree(ground[:, :2]).query(np.median(points[:, :2], axis=0), k=12)
    return float(np.median(ground[ix, 2])), distance[0]


def _identify(points, ground, threshold, layer=None):
    if len(ground) < 12:
        raise Incomplete('no local ground')
    grade, base_distance = _local_grade(points, ground)
    features = shape_features(points, grade)
    score = instance_model().predict(features)
    # Long vehicles and low outbuildings overlap in the extended model.
    # Recheck broad structure proposals with the house-scale network.
    if layer == 2 and score[1] < threshold and len(points) >= 75:
        width, length = dimensions(points)
        if width >= 2.65 and length <= 34:
            local = instance_model(extended=False).predict(features)
            if local[1] >= threshold:
                score = local
    best = score.argmax()
    kind = KINDS[best]
    try:
        if not best or score[best] < threshold:
            raise Incomplete('unknown or low confidence', threshold=threshold)
        _plausible(kind, points, grade, base_distance)
    except Incomplete as exc:
        exc.evidence.update(best_class=kind, class_score=round(float(score[best]), 4),
                            building_score=round(float(score[1]), 4))
        raise
    return kind, round(float(score[best]), 4), grade


def _classify(points, ground, threshold, layer, evidence=0.):
    """Class, score, grade and the evidence that replaced a low object score.

    A broad measured roof is a building even outside the classifier's training sizes. A group
    that the pretrained aerial network clearly labels keeps that class. Metric limits still apply.
    """
    trusted = evidence >= NETWORK_SHARE
    try:
        kind, score, grade = _identify(points, ground, threshold, layer)
        if not trusted or kind in EXPECTED[layer]:
            return kind, score, grade, {}
        score = 0.
    except Incomplete as exc:
        if layer not in EXPECTED or len(ground) < 12:
            raise
        score = exc.evidence.get('building_score', 0.) if layer == 2 else 0.
        grade = _local_grade(points, ground)[0]
        if not trusted and not (layer == 2 and is_large_roof(points, grade, 150., classified=False)):
            raise
    grade, distance = _local_grade(points, ground)
    kind = 'building'
    if layer == 3:
        kind = 'tree' if np.percentile(points[:, 2], 99)-grade >= 2.6 else 'shrub'
    _plausible(kind, points, grade, distance)
    return kind, score, grade, dict(network_evidence=round(evidence, 3)) if trusted else dict(roof_evidence=True)


def _plausible(kind, points, grade, base_distance):
    """Metric limits that a confident class score cannot override."""
    low, high = np.percentile(points[:, 2], [1, 99])-grade
    if kind != 'building' and base_distance > 1.25:
        raise Incomplete('no nearby base samples', base_distance_m=round(float(base_distance), 2))
    if kind not in ('building', 'tree') and low > .55:
        raise Incomplete('unsupported elevated cluster')
    if kind in ('street_lamp', 'pole', 'sign'):
        shaft = points[points[:, 2] < grade+.7*high]
        if high > 14 or len(shaft) < 12 or dimensions(shaft)[1] > .55:
            raise Incomplete('no credible shaft')
    if kind == 'fence' and high > 4:
        raise Incomplete('excessive fence height')
    if kind == 'tree' and dimensions(points)[0] < .11*high:
        raise Incomplete('implausibly narrow crown')
    if kind == 'shrub' and low > .40:
        raise Incomplete('insufficient low foliage')
    if kind == 'tree' and (high < 2.4 or high-low < max(1.3, .3*high)):
        raise Incomplete('insufficient crown')
    if kind == 'building' and (high < 2. or len(points) < 75):
        raise Incomplete('insufficient structure')


def street_object(xyz, ground, tiles, index, voxel, budget):
    """Apply the same instance and solid checks to mobile vegetation and props."""
    kind, score, grade = _identify(xyz, ground, .70)
    if kind == 'building':
        raise Incomplete('a building requires facade or roof evidence')
    v, f, uv, stats, _ = radial_object(xyz, kind, grade, voxel, budget)
    model = v.astype(np.float32), f.astype(np.int32), uv.astype(np.float32)
    verts, faces = check_mesh(*model, solid=True)
    stats.update(tile=tiles[0], source_tiles=tiles, checked=True, closed_solid=True,
                 grade=grade, confidence=score, samples=len(xyz), reconstruction='RBF object field',
                 scan_support=scan_support(xyz, verts, kind, voxel, .65),
                 ground_contact=index.contact(tiles, verts, faces))
    stats['class'] = kind
    stats['collections'] = collection_path(kind, xyz, stats)
    return stats, model


def split(args, work):
    info = _read(args.tiles_folder)
    args.tile_size, args.max_points = info['tile_size'], info['max_points']
    args.voxel = info['voxel']
    args.clean_objects = True
    keys = list(map(tuple, info['keys']))
    info.update(objects=[], rejected=[], confidence_threshold=args.confidence,
                object_spacing_m=args.object_spacing, min_samples=args.min_samples, warnings=[])
    index = ObjectIndex(keys, args, work)
    evidence = NetworkEvidence(args.tiles_folder)
    preview = ClassMap(info)
    counts = Counter()
    ids_at = TraceIds(info['origin_lidar_xyz'])
    footprints = {}

    def trace(layer, tiles, points, ground, **extra):
        fields, cells = describe_candidate(ids_at(layer, points), layer, tiles, points, ground)
        footprints[fields['trace_id']] = cells
        return fields | extra

    for number, (layer, tiles, xyz, rgb, valid, ground) in enumerate(index.objects(info), 1):
        group = trace(layer, tiles, xyz, ground)
        try:
            keep = keep_returns(xyz, ground, layer, info['voxel'])
            if keep.sum() < args.min_samples:
                raise Incomplete('too few returns', kept_returns=int(keep.sum()))
            xyz, rgb, valid = xyz[keep], rgb[keep], valid[keep]
            kind, score, grade, broad = _classify(xyz, ground, args.confidence, layer, evidence(layer, xyz))
            # Correct canopy proposals from the point pass before fitting.
            if kind == 'building':
                groups = roof_groups(xyz, ground, info['voxel'])
            elif kind == 'tree' and layer != 3:
                groups = crowns(xyz)
            else:
                groups = [slice(None)]
        except Incomplete as exc:
            _reject(info, 'classify', f'group_{number}', exc, group)
            continue
        for part, ids in enumerate(groups):
            points = xyz[ids]
            source = group
            if len(groups) > 1:
                source = trace(layer, tiles, points, ground, parent=group['trace_id'])
                try:
                    if len(points) < args.min_samples:
                        raise Incomplete('too few instance samples')
                    kind, score, grade, broad = _classify(points, ground, args.confidence, layer, evidence(layer, points))
                except Incomplete as exc:
                    _reject(info, 'classify', f'group_{number}_{part}', exc, source)
                    continue
            preview.add(kind, points)
            counts[kind] += 1
            name = f'{kind}_{counts[kind]:05d}'
            info['objects'].append(source | dict(name=name, tile=tiles[0], source_tiles=tiles,
                                                 confidence=score, grade=grade, samples=len(points),
                                                 **{'class': kind}))
            info['objects'][-1].update(broad)
            local = {}
            if kind == 'building':
                low, high = points[:, :2].min(0)-12., points[:, :2].max(0)+12.
                local['ground'] = ground[((ground[:, :2] >= low) & (ground[:, :2] <= high)).all(axis=1)]
            np.savez(work/(name+'.npz'), xyz=points, colors=rgb[ids], valid=valid[ids], **local)
        if number % 50 == 0:
            log(f'Classified {number} groups')
    for name, tiles, xyz, reason, returns in lost_buildings(args.tiles_folder, keys, info['tile_size'], ids_at):
        ground = _ground(args.tiles_folder, tiles)
        fields, footprints[name] = describe_candidate(name, 0, tiles, xyz, ground)
        fields.update(point_layer=reason.rsplit('labelled ')[-1], samples=returns)
        _reject(info, 'label', name, reason, fields)
    path = Path(args.tiles_folder)/'overhead.npz'
    if path.is_file():
        with np.load(path) as parts:
            for xyz in parts.values():
                tiles = np.unique(tile_indices(xyz, info['tile_size']), axis=0)
                name = ids_at('overhead', xyz)
                fields, footprints[name] = describe_candidate(name, 0, tiles, xyz, _ground(args.tiles_folder, tiles))
                _reject(info, 'label', name, 'thin overhead structure, such as a crane', fields)
    np.savez(work/'footprints.npz', **footprints)
    preview.save(work/'preview.png', '03   Classified objects before fitting')
    return (f'Instance MLP · {len(info["objects"])} objects\n{_counts(o["class"] for o in info["objects"])}'
            f'\nExcluded {len(info["rejected"])} · {_counts(r["reason"] for r in info["rejected"])}'
            + largest(info['rejected'])), info


def _ground(folder, tiles):
    parts = []
    for key in tiles:
        with np.load(tile_path(folder, key)) as tile:
            parts.append(tile['xyz'][tile['labels'] == 1])
    return np.concatenate(parts)


def _candidate(work, info, item, model, xyz, rgb, valid, facade=None):
    v, f, uv, stats = model
    stats = dict(stats)
    measured = stats.pop('measured_faces', None)
    known = {} if measured is None else dict(measured=measured)
    name = item['name']
    item.update(stats, triangles=len(f), lods=[], samples=len(xyz))
    item['collections'] = collection_path(item['class'], v if item['class'] == 'building' else xyz, item)
    np.savez(work/(name+'.npz'), verts=v.astype(np.float32), faces=f.astype(np.int32), uv=uv.astype(np.float32), **known)
    extra = {} if facade is None else dict(facade=facade)
    np.savez(work/(name+'_support.npz'), xyz=xyz, colors=rgb, valid=valid, **extra)
    info['candidates'].append(item)


def reconstruct(args, work):
    info = _read(args.objects_folder)
    objects = info.pop('objects')
    keys = info.pop('keys')
    info.update(candidates=[], method='Local RBF networks', triangle_budget=args.triangle_budget,
                max_gap=.7, vegetation_instances=[], tiles_without_mesh=[], workflow='City AI')
    total = len(keys)+len(objects)
    sequence = Counter()
    ids_at = TraceIds(info['origin_lidar_xyz'])
    shutil.copyfile(Path(args.objects_folder)/'footprints.npz', work/'footprints.npz')
    fill = GroundFill(args.tiles_folder, keys)
    for i, key in enumerate(keys, 1):
        with np.load(tile_path(args.tiles_folder, key)) as tile:
            surface = tile['labels'] == 1
            structures = tile['xyz'][tile['labels'] == 2]
            xyz, rgb = tile['xyz'][surface], tile['colors'][surface]
            valid, road = tile['valid'][surface], tile['road'][surface]
        if len(xyz) >= 12:
            for kind, v, f, uv, stats, ix in terrain(xyz, road, key, info['tile_size'], info['voxel'],
                                                      args.triangle_budget, structures, fill.at(tuple(key))):
                sequence[kind] += 1
                item = dict(name=f'{kind}_{sequence[kind]:05d}', tile=key, source_tiles=[key], trace_id=ids_at(kind, v),
                            reconstruction='RBF height field', **{'class': kind})
                _candidate(work, info, item, (v, f, uv, stats), xyz[ix], rgb[ix], valid[ix])
        log(f'LASER_PROGRESS {i} {total} Ground tile {key}')
    def fit(item):
        local = dict(rejected=[], candidates=[])
        name, kind = item['name'], item['class']
        with np.load(Path(args.objects_folder)/(name+'.npz')) as data:
            xyz = data['xyz']
            try:
                if kind == 'building':
                    solids = buildings(xyz, data['ground'], item['grade'], info['voxel'],
                                       int(RESERVE*args.triangle_budget))
                    for part, (result, keep, extra) in enumerate(solids):
                        result = add_windows(result, xyz[keep], args.triangle_budget)
                        method = extra.pop('method', 'RBF roof and facade fields')
                        section = item | extra | dict(reconstruction=method)
                        if part:
                            section.update(name=f'{name}_{part}', trace_id=f'{item["trace_id"]}.{part}',
                                           parent=item['trace_id'])
                        _candidate(work, local, section, result[:4], xyz[keep], data['colors'][keep],
                                   data['valid'][keep], result[4])
                else:
                    result = radial_object(xyz, kind, item['grade'], info['voxel'], args.triangle_budget)
                    item['reconstruction'] = ('Leaf clumps on scan returns' if kind in ('tree', 'shrub')
                                              else 'RBF cross sections')
                    _candidate(work, local, item, result[:4], xyz, data['colors'], data['valid'], result[4])
            except Incomplete as exc:
                _reject(local, 'reconstruct', name, exc, item)
        return local

    from parallel_work import geometry_workers
    with geometry_workers(len(objects)) as distribute:
        for i, result in enumerate(distribute(fit, objects), len(keys)+1):
            info['candidates'].extend(result['candidates'])
            info['rejected'].extend(result['rejected'])
            log(f'LASER_PROGRESS {i} {total} Processed {objects[i-len(keys)-1]["name"]}')
    candidates = info['candidates']
    houses = [a for a in candidates if a['class'] == 'building']
    coverage = np.mean([a['facade_coverage'] for a in houses]) if houses else 0.
    failures = [r['reason'] for r in info['rejected'] if r['stage'] == 'reconstruct']
    return (f'{len(candidates)} candidates · {sum(a["triangles"] for a in candidates):,} triangles\n'
            f'{_counts(a["reconstruction"] for a in candidates)}\n'
            f'{sum(a["facade_samples"] for a in houses):,} facade returns · mean wall coverage {coverage:.1%}\n'
            f'Fitting exclusions · {_counts(failures)}'
            + largest([r for r in info['rejected'] if r['stage'] == 'reconstruct'])), info


def verify(args, work):
    info = _read(args.models_folder)
    candidates = info.pop('candidates')
    info['assets'] = []
    info['min_scan_support'] = getattr(args, 'min_scan_support', .65)
    ground = GroundIndex(work)
    preview = ClassMap(info)
    # Ground comes first. Do not copy any failed candidate into the bake checkpoint.
    for i, item in enumerate(candidates, 1):
        name, kind = item['name'], item['class']
        source = Path(args.models_folder)
        solid = kind not in ('ground', 'road')
        try:
            if kind not in (*KINDS[1:], 'ground', 'road') or not item.get('surface_units'):
                raise Incomplete('no classified model')
            if solid and item['confidence'] < info['confidence_threshold'] and not (
                    item.get('roof_evidence') or item.get('network_evidence')):
                raise Incomplete('low confidence')
            with np.load(source/(name+'.npz')) as mesh:
                verts, faces = check_mesh(mesh['verts'], mesh['faces'], mesh['uv'], solid=solid)
            if solid:
                with np.load(source/(name+'_support.npz')) as points:
                    item['scan_support'] = scan_support(points['xyz'], verts, kind, info['voxel'],
                                                        info['min_scan_support'], faces=faces)
                item['ground_contact'] = ground.contact(item['source_tiles'], verts, faces)
            else:
                ground.add(name, item['tile'], verts)
        except Incomplete as exc:
            _reject(info, 'validate', name, exc, item)
            log(f'LASER_PROGRESS {i} {len(candidates)} Excluded {name} · {exc}')
            continue
        preview.add(kind, verts, faces)
        item.update(checked=True, connected_components=1, closed_solid=solid)
        for suffix in ('.npz', '_support.npz'):
            shutil.copyfile(source/(name+suffix), work/(name+suffix))
        info['assets'].append(item)
        log(f'LASER_PROGRESS {i} {len(candidates)} Accepted {name}')
    if not info['assets']:
        raise ValueError('No supported models or terrain. Include nearby ground in the LAS selection. '
                         + _counts(r['reason'] for r in info['rejected']) + largest(info['rejected']))
    preview.save(work/'preview.png', '05   Accepted models and terrain')
    if getattr(args, 'tiles_folder', None):
        with np.load(source/'footprints.npz') as footprints:
            tiles = _read(args.tiles_folder)
            if save_sheet(work/SHEET, info['rejected'], footprints, args.tiles_folder, tiles['keys'], info['tile_size']):
                info['rejection_map'] = SHEET
    info['class_map'] = 'classes.png'
    info['reconstruction_counts'] = dict(Counter(a['reconstruction'] for a in info['assets']))
    if not any(a['closed_solid'] for a in info['assets']):
        info['warnings'].append('Only terrain passed. Inspect instance scores and reconstruction support.')
    return (f'Accepted {len(info["assets"])} · {_counts(a["class"] for a in info["assets"])}\n'
            f'Excluded {len(info["rejected"])} · {_counts(r["reason"] for r in info["rejected"])}'
            + largest(info['rejected'])), info
