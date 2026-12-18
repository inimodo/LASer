"""Conservative drone classification and instance ownership across scan tiles."""
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree

from campus_core import spatial_sample, tile_indices

KINDS = {2: 'building', 3: 'tree', 4: 'prop'}


def tile_path(folder, key):
    return Path(folder) / f'tile_{key[0]}_{key[1]}.npz'


def _grid(xyz, spacing):
    cells = np.floor(xyz[:, :2]/spacing).astype(np.int64)
    cells -= cells.min(axis=0)
    return tuple(cells.T), tuple(cells.max(axis=0)+1)


def _fill(values):
    nearest = nd.distance_transform_edt(~np.isfinite(values), return_distances=False, return_indices=True)
    return values[tuple(nearest)]


def _wall_columns(points):
    """Look for thin rows of returns repeated at several heights, unlike a crown."""
    cells, shape = _grid(points, .25)
    lo, hi = np.full(shape, np.inf), np.full(shape, -np.inf)
    np.minimum.at(lo, cells, points[:, 2])
    np.maximum.at(hi, cells, points[:, 2])
    mid = (points[:, 2] > lo[cells]+.55) & (points[:, 2] < hi[cells]-.55)
    stacks = np.zeros(shape, bool)
    stacks[tuple(axis[mid] for axis in cells)] = True
    stacks &= (hi-lo) >= 1.8
    # Measure cross-wall scatter in *all* neighbouring occupied cells. Looking
    # only at tall stacks would mistake the outline of a hollow crown for a wall.
    occupied = np.isfinite(hi)
    repeated = stacks[occupied]
    if repeated.sum() < 3:
        return np.zeros(len(points), bool)
    xy = points[:, :2].astype(float)
    uv = np.ravel_multi_index(cells, shape)
    _, group = np.unique(uv, return_inverse=True)
    group = group.ravel()
    centers = np.column_stack([np.bincount(group, weights=t) for t in xy.T])/np.bincount(group)[:, None]
    tree = cKDTree(centers)
    dist, near = tree.query(centers[repeated], k=min(32, len(centers)))
    inside = dist <= .72
    count = inside.sum(axis=1)
    delta = (centers[near]-centers[repeated, None]) * inside[:, :, None]
    mean = delta.sum(axis=1) / count[:, None]
    cov = (delta.transpose(0, 2, 1) @ delta) / count[:, None, None] - mean[:, :, None]*mean[:, None, :]
    minor, major = np.linalg.eigvalsh(cov).T
    line = ((inside & repeated[near]).sum(axis=1) >= 3) & (major >= .04) & (minor < .008)
    aligned = np.zeros(shape, bool)
    aligned[stacks] = line
    return nd.binary_dilation(aligned)[cells]


def drone_labels(xyz, labels):
    return classify_drone(xyz, labels)[0]


def classify_drone(xyz, labels, *, repair=False):
    """Estimate classes and link stacked facade returns to their supporting roof.

    Original labels are protected unless the user opts into vegetation repair.
    Links affect instance ownership only. XYZ and colors stay at their scan positions.
    """
    unknown = labels == 0
    eligible = unknown | (labels == 2) | ((labels == 3) & repair)
    empty = np.empty((0, 2), np.int32)
    if not eligible.any() or len(xyz) < 50:
        return labels, empty
    cells, shape = _grid(xyz, .6)
    high = np.full(shape, -np.inf)
    np.maximum.at(high, cells, xyz[:, 2])
    if (labels == 1).sum() >= 20:
        ground = np.full(shape, np.inf)
        known = labels == 1
        np.minimum.at(ground, tuple(axis[known] for axis in cells), xyz[known, 2])
        ground = nd.median_filter(_fill(ground), size=3)
    else:
        # A morphological opening removes local hills due to roofs and trees.
        low = np.full(shape, np.inf)
        np.minimum.at(low, cells, xyz[:, 2])
        ground = nd.median_filter(_fill(low), 3)
        for width in (5, 11, 23, 45):
            opened = nd.grey_opening(ground, size=width)
            # Allow gentle slopes and scan-edge gradients at coarser scales.
            ground = np.where(ground-opened > .25 + .035*width, opened, ground)
    height = xyz[:, 2] - ground[cells]
    result = labels.copy()
    result[unknown & (np.abs(height) < .35)] = 1

    # A planar slope has little residual against opposite neighbours. Rough or
    # multi-level crowns have large residuals even when densely sampled.
    surface = _fill(high)
    padded = np.pad(surface, 1, mode='edge')
    residual = np.maximum(abs(padded[2:, 1:-1] + padded[:-2, 1:-1] - 2*surface),
                          abs(padded[1:-1, 2:] + padded[1:-1, :-2] - 2*surface))
    elevated = (high - ground) > 2.0
    planar = nd.uniform_filter((elevated & (residual < .45)).astype(float), size=3) >= .55
    patches, _ = nd.label(planar)
    large = (np.bincount(patches.ravel())[patches] >= 8) & planar
    roofs = elevated & nd.binary_dilation(large, iterations=2)
    if (large & elevated).any():
        # A lower crown beside a tall building is not part of its roof.
        local = _fill(np.where(large & elevated, high, np.nan))
        roofs &= abs(high-local) < 1.5
    result[unknown & (height >= .35)] = 4
    result[unknown & (height >= .35) & elevated[cells]] = 3
    result[unknown & (height >= .35) & roofs[cells]] = 2
    # A row of balconies outside the footprint used to become a separate tree.
    # Anchor to the upper envelope of broad roofs, never to the low returns.
    anchors = np.flatnonzero((result == 2) & large[cells] & (xyz[:, 2] >= high[cells]-.25))
    candidates = np.flatnonzero(eligible & ((result == 3) | (result == 4)
                                            | ((result == 2) & ~roofs[cells])))
    if not len(anchors) or len(candidates) < 9:
        return result, empty
    d, near = cKDTree(xyz[anchors, :2]).query(xyz[candidates, :2])
    support = anchors[near]
    close = (d < 3.75) & (xyz[candidates, 2] < xyz[support, 2]-.35)
    candidates, support = candidates[close], support[close]
    if len(candidates) < 9:
        return result, empty
    aligned = _wall_columns(xyz[candidates]) & (d[close] < 3.)
    links = np.column_stack((candidates[aligned], support[aligned])).astype(np.int32)
    result[links[:, 0]] = 2
    return result, links


def crowns(points):
    """Separate touching crowns at distinct high points with a lower saddle."""
    single = [np.arange(len(points))]
    if len(points) < 120 or max(np.ptp(points[:, :2], axis=0)) < 3:
        return single
    # Avoid a huge dense grid for a long, connected forest strip.
    step = max(.4, float(np.ptp(points[:, :2], axis=0).max()) / 1024)
    cells, shape = _grid(points, step)
    top = np.full(shape, -np.inf)
    np.maximum.at(top, cells, points[:, 2])
    surface = nd.gaussian_filter(np.where(np.isfinite(top), top, points[:, 2].min()), 1)
    peaks = (nd.maximum_filter(surface, size=7) == surface) & np.isfinite(top)
    regions, count = nd.label(peaks)
    if count <= 1:
        return single
    centers = np.array(nd.maximum_position(surface, regions, np.arange(1, count+1)))
    seeds = []
    for p in centers[np.argsort(-surface[tuple(centers.T)])]:
        if seeds:
            distance = np.linalg.norm(np.asarray(seeds)-p, axis=1)
            q = seeds[np.argmin(distance)]
            if distance.min()*step < 2:
                continue
            line = np.rint(np.linspace(p, q, 20)).astype(int)
            if surface[tuple(p)]-surface[tuple(line.T)].min() < .65:
                continue
        seeds.append(p)
    if len(seeds) < 2:
        return single
    indices = np.column_stack(cells)
    ids = cKDTree(seeds).query(indices)[1]
    viable = np.flatnonzero(np.bincount(ids, minlength=len(seeds)) >= 50)
    if len(viable) < 2:
        return single
    ids = cKDTree(np.array(seeds)[viable]).query(indices)[1]
    return np.split(np.argsort(ids), np.cumsum(np.bincount(ids))[:-1])


def _components(xyz, labels, key, size, spacing, links):
    """Only the owning tile contributes any given point, even when overlaps are enabled."""
    owned = np.all(tile_indices(xyz, size) == key, axis=1)
    for label in KINDS:
        ids = np.flatnonzero(owned & (labels == label))
        if not len(ids):
            continue
        # A shared global grid lets adjacent tiles agree on the occupied cells.
        xy = xyz[ids, :2]
        if label == 2 and len(links):
            source, target = links[owned[links[:, 0]]].T
            xy[np.searchsorted(ids, source)] = xyz[target, :2]
        cells = np.floor(xy/spacing).astype(np.int64)
        offset = cells.min(axis=0)
        local = cells-offset
        grid = np.zeros(local.max(axis=0)+1, bool)
        grid[tuple(local.T)] = True
        regions, _ = nd.label(grid, np.ones((3, 3)))
        parts = regions[tuple(local.T)]
        order = np.argsort(parts)
        for group in np.split(order, np.cumsum(np.bincount(parts)[1:])[:-1]):
            position = xy[group] - np.array(key)*size
            margin = max(spacing*2, 3.) if label == 2 else spacing*2
            border = np.any((position < margin) | (position > size-margin), axis=1)
            yield label, ids[group], np.unique(cells[group[border]], axis=0)


class ObjectIndex:
    """Union adjacent components on tile edges. Keep per-point membership on disk."""
    def __init__(self, keys, args, folder):
        self.args = args
        self.folder = folder
        parent, parts, boundary = [], [], {}

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for key in keys:
            with np.load(tile_path(args.tiles_folder, key)) as tile:
                xyz, labels = tile['xyz'], tile['labels']
                links = tile.get('facade_links', ())
            membership = np.full(len(xyz), -1, dtype=np.int32)
            for label, ids, cells in _components(xyz, labels, key, args.tile_size, args.object_spacing, links):
                part = len(parent)
                parent.append(part)
                parts.append((label, key, len(ids)))
                membership[ids] = part
                for x, y in cells:
                    for dx in (-1, 0, 1):
                        for dy in (-1, 0, 1):
                            other = boundary.get((label, x+dx, y+dy))
                            if other is not None:
                                a, b = find(part), find(other)
                                parent[max(a, b)] = min(a, b)
                    boundary[label, x, y] = part
            if (membership >= 0).any():
                np.save(self._file(key), membership)

        self.groups = defaultdict(lambda: defaultdict(list))
        self.counts = defaultdict(int)
        for i, (label, key, count) in enumerate(parts):
            group = (label, find(i))
            self.groups[group][key].append(i)
            self.counts[group] += count

    def _file(self, key):
        return self.folder / f'parts_{key[0]}_{key[1]}.npy'

    def objects(self, info):
        args = self.args

        @lru_cache(maxsize=3)
        def load(key):
            with np.load(tile_path(args.tiles_folder, key)) as tile:
                return (tile['xyz'], tile['colors'], tile['valid'], tile['labels'], np.load(self._file(key)))

        skipped = 0
        for group, members in self.groups.items():
            label, _ = group
            if self.counts[group] < 30:
                skipped += 1
                continue
            xyz = np.empty((0, 3), np.float32)
            colors, ground = xyz.copy(), xyz.copy()
            valid = np.empty(0, np.uint8)
            for key, parts in members.items():
                points, rgb, rv, labels, membership = load(key)
                mask = np.isin(membership, parts)
                xyz = np.concatenate((xyz, points[mask]))
                colors = np.concatenate((colors, rgb[mask]))
                valid = np.concatenate((valid, rv[mask]))
                if label == 2:
                    ground = np.concatenate((ground, points[labels == 1]))
                    if len(ground) > args.max_points:
                        ground, = spatial_sample(ground, .4, args.max_points)
                if len(xyz) > args.max_points:
                    xyz, colors, valid = spatial_sample(xyz, args.voxel*.5, args.max_points, colors, valid)
            for ids in (crowns(xyz) if label == 3 else [slice(None)]):
                yield label, list(members), xyz[ids], colors[ids], valid[ids], ground
        if skipped:
            info['warnings'].append(f'Ignored {skipped} disconnected object clusters with fewer than 30 points.')
