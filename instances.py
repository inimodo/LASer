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


def _facade_rows(points):
    """Recognize repeated masonry at several depths without merging a nearby crown.

    A single plane test fails at every pilaster, reveal and projecting cornice.
    Look for neighbouring narrow columns that have sustained support through
    several metres of height. Separate, thin horizontal bands can join them.
    """
    step = .16
    cells, index = np.unique(np.floor(points[:, :2]/step).astype(np.int32),
                             axis=0, return_inverse=True)
    index = index.ravel()
    bands = np.floor(points[:, 2]/.5).astype(np.int32)
    occupied = np.unique(np.column_stack((index, bands)), axis=0)
    count = np.bincount(occupied[:, 0], minlength=len(cells))
    start = np.cumsum(count)-count
    span = occupied[start+count-1, 1]-occupied[start, 1]+1
    # Vote once per half-metre band, regardless of local point density.
    tall = (count >= 7) & (count >= .65*span)
    if tall.sum() < 3:
        return np.zeros(len(points), bool)
    # Dense foliage can also fill many height bands. Check the horizontal
    # scatter of all returns in each 3x3 neighbourhood, at the finer scale
    # needed to separate a pilaster from the wall behind it.
    xy = (cells+.5)*step
    x, y = (points[:, :2].astype(float)-xy[0]).T
    dist, local = cKDTree(xy).query(xy, k=min(9, len(xy)))

    def moment(values):
        total = np.bincount(index, weights=values)
        return np.where(dist <= 1.45*step, total[local], 0.).sum(axis=1)

    n = moment(np.ones(len(index)))
    u, v = moment(x)/n, moment(y)/n
    xx, yy, cross = moment(x*x)/n-u*u, moment(y*y)/n-v*v, moment(x*y)/n-u*v
    spread = np.hypot(xx-yy, 2*cross)
    planar = ((xx+yy-spread) < 2*.045**2) & ((xx+yy+spread) > 2*.07**2)
    core = xy[tall & planar]
    if len(core) < 3:
        return np.zeros(len(points), bool)
    distance = cKDTree(core).query(core, k=3)[0]
    stable = core[distance[:, -1] < .51]
    if len(stable) < 3:
        return np.zeros(len(points), bool)
    near = cKDTree(stable).query(xy)[0]
    attached = (near < .27) | ((near < .80) & planar & (n >= 8))
    return attached[index]


def _continuous_roof(roof, high, elevated):
    """Recover a measured slope between roof patches beside a ridge or pediment."""
    recovered = roof.copy()
    for axis in (0, 1):
        # Only bridge between two roof cells in the same row. The intermediate
        # cells must all be elevated and follow the same measured grade.
        values, mask = np.moveaxis(high, axis, 1), np.moveaxis(roof, axis, 1)
        valid = np.moveaxis(elevated, axis, 1)
        target = np.moveaxis(recovered, axis, 1)
        for width in range(2, min(11, values.shape[1])):
            left, right = values[:, :-width], values[:, width:]
            possible = mask[:, :-width] & mask[:, width:]
            possible &= ~mask[:, 1:1+left.shape[1]]
            rows, cols = np.nonzero(possible)
            if not len(rows):
                continue
            start, end = left[rows, cols], right[rows, cols]
            steps = np.arange(1, width)
            ix = rows[:, None], cols[:, None]+steps
            expected = start[:, None]+(end-start)[:, None]*(steps/width)
            fit = (valid[ix] & (abs(values[ix]-expected) < .40)).all(axis=1)
            fit &= abs(start-end) < .65*width
            target[rows[fit, None], cols[fit, None]+steps] = True
    return recovered


def drone_labels(xyz, labels):
    return classify_drone(xyz, labels)[0]


def classify_drone(xyz, labels, *, repair=False, street=False, reference=None):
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
    if reference is not None:
        ground = np.full(shape, np.inf)
        np.minimum.at(ground, cells, reference)
        ground = _fill(ground)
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
        roofs = _continuous_roof(roofs, high, elevated)
    result[unknown & (height >= .35)] = 4
    result[unknown & (height >= .35) & elevated[cells]] = 3
    result[unknown & (height >= .35) & roofs[cells]] = 2
    if street:
        # A car can see vertical masonry without a single roof return. Look
        # for repeated thin planes independently of the aerial roof test.
        above = np.flatnonzero(eligible & (height > .18))
        if len(above) >= 30:
            side = xyz[above]
            from street import wall_panels
            row = (wall_panels(side) >= 0) | _wall_columns(side) | _facade_rows(side)
            if row.any():
                row |= cKDTree(side[row]).query(side, distance_upper_bound=.23)[0] < .23
                result[above[row]] = 2
                # The ground cutoff also catches the lowest brick courses.
                # Only reclaim points directly beneath a measured low wall.
                low_wall = side[row & (height[above] < 1.)]
                feet = np.flatnonzero(unknown & (height > .08) & (height <= .18))
                if len(low_wall) and len(feet):
                    dist = cKDTree(low_wall[:, :2]).query(xyz[feet, :2], distance_upper_bound=.08)[0]
                    result[feet[dist < .08]] = 2
    # A row of balconies outside the footprint used to become a separate tree.
    # Anchor to the upper envelope of broad roofs, never to the low returns.
    anchors = np.flatnonzero((result == 2) & large[cells] & (xyz[:, 2] >= high[cells]-.25))
    candidates = np.flatnonzero(eligible & (result >= 2))
    if not len(anchors) or len(candidates) < 9:
        return result, empty
    d, near = cKDTree(xyz[anchors, :2]).query(xyz[candidates, :2])
    support = anchors[near]
    close = (d < 3.75) & (xyz[candidates, 2] < xyz[support, 2]-.35)
    candidates, support = candidates[close], support[close]
    if len(candidates) < 9:
        return result, empty
    # Include already-correct side returns when finding the local planes.
    # Otherwise a single projecting strip has no context on either side.
    side = xyz[candidates]
    aligned = _wall_columns(side) | _facade_rows(side)
    if aligned.any():
        # Reconnect small scan gaps within an established band, including
        # edge pixels of visible cornices and recessed window panels.
        aligned |= cKDTree(side[aligned]).query(side, distance_upper_bound=.23)[0] < .23
    needs_link = (result[candidates] != 2) | ~roofs[cells][candidates]
    attach = aligned & (d[close] < 3.) & needs_link
    links = np.column_stack((candidates[attach], support[attach])).astype(np.int32)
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


def _roof_contacts(xyz, labels, membership, spacing):
    """Report one-cell dropouts between similar-height roof sections.

    Only keep the contact cells for the global pass. Overlap samples from an
    adjacent tile are resolved to their owner after all tiles are indexed.
    """
    if not (labels == 2).any() or spacing > .8:
        return
    xy = np.floor(xyz[:, :2]/spacing).astype(np.int64)
    lo = xy.min(axis=0)
    xy -= lo
    shape = xy.max(axis=0)+1
    occupied = np.zeros(shape, bool)
    occupied[tuple(xy[labels == 1].T)] = True
    top = np.full(shape, -np.inf)
    part = np.full(shape, -1, np.int32)
    ids = np.flatnonzero(labels == 2)
    cells = tuple(xy[ids].T)
    np.maximum.at(top, cells, xyz[ids, 2])
    highest = ids[xyz[ids, 2] == top[cells]]
    np.maximum.at(part, tuple(xy[highest].T), membership[highest])
    occupied |= np.isfinite(top)
    for axis in (0, 1):
        z, index, blocked = (np.moveaxis(grid, axis, 0) for grid in (top, part, occupied))
        hit = (~blocked[1:-1] & np.isfinite(z[:-2]) & np.isfinite(z[2:])
               & (index[:-2] != index[2:]))
        for i, j in zip(*np.nonzero(hit)):
            if abs(z[i, j]-z[i+2, j]) > .65:
                continue
            owners = []
            for row in (i, i+2):
                if index[row, j] >= 0:
                    owners.append(int(index[row, j]))
                else:
                    x, y = (row, j) if axis == 0 else (j, row)
                    owners.append((2, x+lo[0], y+lo[1]))
            yield owners[0], owners[1], axis, i+lo[axis], j+lo[1-axis]


def _paired_seams(contacts, boundary, find, spacing):
    """A missing flight strip can separate two wings of the same courtyard.

    Require two distinct joins on the same scan line. A single shared edge
    between neighbouring houses is insufficient.
    """
    runs = defaultdict(set)
    for a, b, axis, row, col in contacts:
        if isinstance(a, tuple):
            a = boundary.get(a)
        if isinstance(b, tuple):
            b = boundary.get(b)
        if a is None or b is None:
            continue
        a, b = sorted((find(a), find(b)))
        if a != b:
            runs[a, b, axis, row].add(col)
    for (a, b, _, _), columns in runs.items():
        ordered = np.array(sorted(columns))
        spans = np.split(ordered, np.flatnonzero(np.diff(ordered) > 1)+1)
        broad = [span for span in spans if len(span)*spacing >= 1.5]
        if len(broad) >= 2 and (broad[-1][0]-broad[0][-1]-1)*spacing >= 3.:
            yield a, b


class ObjectIndex:
    """Union adjacent components on tile edges. Keep per-point membership on disk."""
    def __init__(self, keys, args, folder):
        self.args = args
        self.folder = folder
        parent, parts, boundary, contacts = [], [], {}, []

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
            if getattr(args, 'building_mode', 'Scan-guided walls') == 'Scan-guided walls':
                contacts.extend(_roof_contacts(xyz, labels, membership, args.object_spacing))
            if (membership >= 0).any():
                np.save(self._file(key), membership)

        self.joined_wings = 0
        for a, b in _paired_seams(contacts, boundary, find, args.object_spacing):
            a, b = find(a), find(b)
            if a != b:
                parent[max(a, b)] = min(a, b)
                self.joined_wings += 1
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
                if label == 2 or getattr(args, "clean_objects", False):
                    ground = np.concatenate((ground, points[labels == 1]))
                    if len(ground) > args.max_points:
                        ground, = spatial_sample(ground, .4, args.max_points)
                if len(xyz) > args.max_points:
                    xyz, colors, valid = spatial_sample(xyz, args.voxel*.5, args.max_points, colors, valid)
            for ids in (crowns(xyz) if label == 3 else [slice(None)]):
                yield label, list(members), xyz[ids], colors[ids], valid[ids], ground
        if skipped:
            info['warnings'].append(f'Ignored {skipped} disconnected object clusters with fewer than 30 points.')
