"""Fit one continuous, outward-facing wall to a roof ring and side returns."""
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree

from campus_core import cpu_threads


def below_eaves(points, roof, voxel):
    """Exclude stacked ledges below a wider, higher roof from the roof outline."""
    step = max(.35, 2*voxel)
    xy = np.vstack((points[:, :2], roof[:, :2]))
    cells, cell = np.unique(np.floor(xy/step).astype(np.int64), axis=0, return_inverse=True)
    source, at = np.split(cell.ravel(), [len(points)])
    low, high = np.full(len(cells), np.inf), np.full(len(cells), -np.inf)
    np.minimum.at(low, source, points[:, 2])
    np.maximum.at(high, at, roof[:, 2])
    # Look up coarse cells instead of letting dense wall samples outvote the roof.
    # Require several higher neighbours so a chimney cannot erase the eave.
    stacked = np.flatnonzero(high-low > 1.)
    reject = np.zeros(len(roof), bool)
    if len(stacked) and len(cells) >= 4:
        # Include the immediate neighbours of a stack. A few centimetres of
        # measurement noise can put the tip of a ledge in the next cell.
        stacked = np.flatnonzero(cKDTree(cells[stacked]).query(cells)[0] <= 1.5)
        tree = cKDTree(cells)
        upper = np.full(len(cells), -np.inf)
        for start in range(0, len(stacked), 10000):
            ids = stacked[start:start+10000]
            d, near = tree.query(cells[ids], k=min(len(cells), 80))
            envelope = np.where(d*step < 2., high[near] - .6*d*step, -np.inf)
            upper[ids] = np.partition(envelope, -4, axis=1)[:, -4]
        reject = roof[:, 2] < upper[at]-.35
    return reject


def _runs(xy, edges, tolerance, counts):
    """Simplify the directed eaves into straight runs, keeping holes separate.

    The original ring vertices remain shared with the roof. Only wall fitting
    uses these straight lines, so a noisy outline need not become vertical ribs.
    """
    following = np.empty(len(xy), int)
    following[edges[:, 0]] = edges[:, 1]
    seen = np.zeros(len(xy), bool)
    for first in range(len(xy)):
        if seen[first]:
            continue
        ring = []
        i = first
        while not seen[i]:
            ring.append(i)
            seen[i] = True
            i = following[i]
        # Start and split at distant corners to avoid a seam halfway along a wall.
        ring = np.asarray(ring)
        corner = np.linalg.norm(xy[ring]-xy[first], axis=1).argmax()
        ring = np.roll(ring, -corner)
        opposite = np.linalg.norm(xy[ring]-xy[ring[0]], axis=1).argmax()
        pending = [ring[:opposite+1], np.r_[ring[opposite:], ring[0]]]
        while pending:
            ids = pending.pop()
            if len(ids) < 3:
                continue
            delta = xy[ids[-1]] - xy[ids[0]]
            width = np.linalg.norm(delta)
            if width < 1.e-6:
                continue
            axis = delta/width
            normal = np.array([axis[1], -axis[0]])
            path = xy[ids]-xy[ids[0]]
            error = abs(path @ normal)
            along = path @ axis
            # A few centimetres of jitter can reverse adjacent projections
            # on a sampled eave. Split real folds but do not turn noisy points
            # into new corners, which would disable fitting between them.
            backward = np.maximum.accumulate(along)-along
            # With dense side evidence a shallow projection belongs in the
            # measured profile. Treating its ends as corners would taper the
            # full facade to zero depth at both ends of every pilaster.
            limit = max(.40, tolerance) if counts[ids].sum() >= 6*len(ids) else tolerance
            if error.max() > limit or backward.max() > .15:
                cut = int(np.maximum(error, backward)[1:-1].argmax())+1
                pending.extend((ids[:cut+1], ids[cut:]))
                continue
            # Columns closer than a centimetre would merge into one vertex.
            if np.any(np.diff(along) < .01):
                distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
                along = .9*np.maximum.accumulate(np.clip(along, 0, width)) + .1*width*distance/distance[-1]
            yield ids, along, normal


def _profile(samples, query, gap):
    """Sample the outer supported layer in facade coordinates (along, elevation)."""
    tree = cKDTree(samples[:, :2])
    result = np.full(len(query), np.nan)
    for start in range(0, len(query), 20000):
        xy = query[start:start+20000]
        distances, indices = tree.query(xy, k=min(len(samples), 10))
        # Prefer the visible outer surface of a ledge over the wall behind it.
        # A solitary outlier cannot set the depth of a cell.
        near = distances <= np.minimum(gap, np.maximum(.24, distances[:, :1]+.16))
        # Pick the outermost cluster of three consistent depths, never
        # average two distinct layers into a ridge halfway between them.
        # Outside the admissible depth range, sort missing neighbours last.
        values = np.where(near, samples[indices, 2], -10.)
        values.sort(axis=1)
        layers = values[:, ::-1]
        coherent = (layers[:, 2:] > -10.) & (layers[:, :-2]-layers[:, 2:] < .14)
        estimate = layers[np.arange(len(xy)), coherent.argmax(axis=1)+1]
        keep = abs(values-estimate[:, None]) < .10
        depth = np.sum(values*keep, axis=1)/keep.sum(axis=1)
        # With dense returns a shallow reveal often loses its edges to
        # three slightly more distant masonry hits. Prefer a compact local
        # consensus there. Retain the outer layer for overlapping balconies.
        if indices.shape[1] >= 5:
            local = samples[indices[:, :5], 2]
            middle = np.median(local, axis=1)
            agree = abs(local-middle[:, None]) < .05
            dense = (distances[:, 4] < min(gap, .15)) & (agree.sum(axis=1) >= 4)
            depth = np.where(dense & (abs(middle-depth) < .20),
                             (local*agree).sum(axis=1)/agree.sum(axis=1), depth)
        result[start:start+len(xy)] = np.where(coherent.any(axis=1), depth, np.nan)
    return result


def _levels(top, base, rows):
    """Keep middle floors horizontal, easing into pitched eaves and sloped ground."""
    # A pure fractional height stair-steps ledges when the terrain slopes.
    z = np.linspace(top, base, rows+1)[1:]
    hi, lo = np.median(top), np.median(base)
    fraction = np.arange(1, rows+1)[:, None]/rows
    common = np.linspace(hi, lo, rows+1)[1:, None]
    # Only straighten where the two transition zones stay strictly monotone.
    aligned = np.maximum(abs(top-hi), abs(base-lo)) < .20*(hi-lo)
    z[:, aligned] = (common + np.maximum(1-4*fraction, 0)*(top[aligned]-hi)
                     + np.maximum(4*fraction-3, 0)*(base[aligned]-lo))
    z[-1] = base
    return z


def _align_steps(fitted):
    """Stabilize a vertical edge when successive samples flip between two planes.

    Work between ledges. Both neighbours must persist at distinct depths, so
    a recess or cornice that crosses the column breaks the run.
    """
    left, middle, right = fitted[:, :-2], fitted[:, 1:-1], fitted[:, 2:]
    on_left = abs(middle-left) < .08
    edge = (abs(left-right) > .18) & (on_left | (abs(middle-right) < .08))
    stable = edge[1:] & edge[:-1] & (abs(np.diff(left, axis=0)) < .08) & (abs(np.diff(right, axis=0)) < .08)
    changing = stable & (on_left[1:] != on_left[:-1])
    for col in np.flatnonzero(changing.sum(axis=0) >= 2):
        ends = np.flatnonzero(~stable[:, col])+1
        for start, stop in zip(np.r_[0, ends], np.r_[ends, len(fitted)]):
            if stop-start < 6 or changing[start:stop-1, col].sum() < 2:
                continue
            rows = slice(start, stop)
            side = left if on_left[rows, col].mean() >= .5 else right
            middle[rows, col] = side[rows, col]


def _denoise(fitted):
    """Remove isolated spikes but keep narrow vertical details and sharp ledges."""
    left, middle, right = fitted[:, :-2], fitted[:, 1:-1], fitted[:, 2:]
    spike = (abs(left-right) < .08) & (abs(middle-left) > .14)
    repeated = abs(np.diff(middle, axis=0)) < .08
    spike[1:] &= ~repeated
    spike[:-1] &= ~repeated
    fitted[:, 1:-1] = np.where(spike, (left+right)*.5, middle)
    _align_steps(fitted)
    padded = np.pad(fitted, 1, constant_values=np.nan)
    total, count = np.zeros_like(fitted), np.zeros_like(fitted)
    for i, j in np.ndindex(3, 3):
        other = padded[i:i+len(fitted), j:j+fitted.shape[1]]
        close = abs(other-fitted) <= .052
        total += np.where(close, other, 0)
        count += close
    return np.divide(total, count, out=fitted, where=count > 0)


def _continuous(hits, cell_area, minimum=1.5):
    """Keep relief where returns cover a coherent patch in m2. A few hits only leave dents."""
    filled = nd.binary_closing(np.pad(hits, 2), np.ones((3, 3)))[2:-2, 2:-2]
    solid = nd.binary_opening(filled, np.ones((3, 3)))
    regions, _ = nd.label(solid)
    area = np.bincount(regions.ravel(), np.broadcast_to(cell_area, hits.shape).ravel())
    area[0] = 0
    return hits & (area >= minimum)[regions]


def fit_walls(points, rim, edges, base_z, voxel, max_gap, budget, refinement=None, windows=None, *, field=None):
    """Return successive rings from eave to ground, retaining one shared seam.

    Each straight run is a single depth field. Unsupported locations follow a
    fitted wall plane. No second full-height wall is left behind the relief.
    """
    xy = rim[:, :2]
    height = rim[:, 2]-base_z
    near, column = cKDTree(xy).query(points[:, :2], workers=cpu_threads())
    # Keep side evidence separate from rooftops and ground. At the eave a
    # vertical stack may share XY with the roof itself.
    side = ((near <= 1.8) & (points[:, 2] < rim[column, 2]-.35)
            & (points[:, 2] > base_z[column]+.18))
    candidates = np.flatnonzero(side)
    if len(candidates) >= 6:
        # Reject isolated hits before fitting high-frequency wall relief.
        distance = cKDTree(points[candidates]).query(points[candidates], k=4,
                                                     workers=cpu_threads())[0][:, -1]
        candidates = candidates[distance <= min(.85, max(max_gap, 3*voxel))]
    spacing = max(.065, voxel) if field is not None else max(.16, voxel*1.5)
    rows = int(np.ceil(height.max()/spacing))
    # Preserve vertical sampling on large facades where a row every metre
    # could miss an entire cornice. The final per-object face cap still applies.
    detail = min(2*budget, 2*len(candidates))
    limit = min(200000, max(12000, 2*budget + detail))
    if field is not None:
        # The city graph closes each solid without decimation. Preserve the
        # measured footprint and fit only as many rows as the remaining budget allows.
        limit = budget//2
    rows = min(rows, max(1, limit//len(rim)), 512) if len(candidates) >= 6 else 1
    if windows is not None:
        rows = max(rows, min(int(np.ceil(height.max()/.22)), max(1, limit//len(rim)), 512))
    illustrated = np.zeros(rows, bool)
    grid = np.broadcast_to(rim, (rows, *rim.shape)).copy()
    grid[:, :, 2] = _levels(rim[:, 2], base_z, rows)
    supported = np.zeros((rows, len(rim)), bool)
    sample_count = 0
    # Group samples once by closest column. Avoid testing every return against
    # every side of a complex footprint.
    order = candidates[np.argsort(column[candidates])]
    counts = np.bincount(column[order], minlength=len(rim))
    offsets = np.r_[0, np.cumsum(counts)]
    runs = list(_runs(xy, edges, max(.28, 1.5*voxel), counts))
    for ids, along, normal in runs:
        interior = ids[1:-1]
        line = xy[ids[0]] + np.outer(along[1:-1], [-normal[1], normal[0]])
        grid[:, interior, :2] = line
        if rows < 2:
            continue
        take = np.concatenate([order[offsets[i]:offsets[i+1]] for i in interior])
        if len(take) < 6:
            continue
        delta = points[take, :2]-xy[ids[0]]
        s = delta @ [-normal[1], normal[0]]
        depth = delta @ normal
        valid = (s >= 0) & (s <= along[-1]) & (abs(depth) <= 1.65)
        if valid.sum() < 6:
            continue
        # At a given height, a recess is allowed to be deeper than the outer
        # plane. At corners taper to the shared edge to avoid crossing walls.
        samples = np.column_stack((s, points[take, 2], depth))[valid]
        z = grid[:, interior, 2]
        query = np.column_stack((np.broadcast_to(along[1:-1], z.shape).ravel(), z.ravel()))
        fitted = _profile(samples, query, min(.65, max_gap)).reshape(z.shape)
        hits = np.isfinite(fitted)
        if np.count_nonzero(hits.any(axis=0)) < 2:
            continue
        if field is not None:
            fitted = field.relief(samples, query, fitted.ravel(), max(.085, spacing)).reshape(z.shape)
        if refinement is not None:
            fitted = refinement.apply(fitted)
        fitted = _denoise(fitted)
        if field is not None:
            spread = np.gradient(along)[1:-1]*height[interior]/rows
            measured = _continuous(hits, spread)
        else:
            measured = hits
        sample_count += len(samples)
        supported[:, interior] = hits
        # Extend a consistent setback through small blind spots. Sparse rows
        # of balconies alone are not evidence of a full-height setback.
        baseline = np.zeros(len(interior))
        strong = hits.mean(axis=0) >= .5
        if strong.any():
            baseline[strong] = np.nanmedian(fitted[:, strong], axis=0)
        fitted = np.where(measured, fitted, baseline)
        room = .8*np.minimum(along[1:-1], along[-1]-along[1:-1])
        grid[:, interior, :2] += np.clip(fitted, -room, room)[:, :, None]*normal
    if windows is not None:
        from window_detail import window_bays
        for ids, along, normal in runs:
            for rows_used in window_bays(grid, rim, ids, along, normal, base_z, supported, windows):
                illustrated[rows_used] = True
    # Estimate supported area in the unrolled wall chart, before decimation.
    a, b = edges.T
    weights = np.linalg.norm(xy[a]-xy[b], axis=1)*(height[a]+height[b])*.5
    support = supported.mean(axis=0)
    coverage = np.average((support[a]+support[b])*.5, weights=weights)
    # Do not tessellate every floor if the scan contains only a few ledges.
    occupied = supported.any(axis=1) | illustrated
    keep = occupied.copy()
    keep[:-1] |= occupied[1:]
    keep[1:] |= occupied[:-1]
    keep[-1] = True
    grid = grid[keep]
    if len(grid) == 1 and np.any(abs(grid[0, :, :2]-xy) > .01):
        # Transition under the eave once instead of draping outline noise
        # down a full storey. The rest of an unobserved wall stays planar.
        collar = grid.copy()
        collar[0, :, 2] = rim[:, 2]-np.minimum(.18, .5*height)
        grid = np.concatenate((collar, grid))
    return grid, sample_count, float(coverage)
