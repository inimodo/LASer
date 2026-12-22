"""Keep a well-measured large roof when its detailed shell fails.

The fallback samples the roof on a regular grid aligned with the building. Shared
cell edges make each section a closed solid without pinched or open junctions.
"""
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import ConvexHull, QhullError, cKDTree

from buildings import _perimeter, _roof_samples
from city_models import Incomplete, house
from city_quality import check_mesh, scan_support

MIN_AREA = 60.
MIN_PLANAR = .6
LARGE_AREA = 400.
LARGE_PLANAR = .5  # dormers and chimneys roughen a large historic roof


def _heights(points, cell):
    ij = np.floor(points[:, :2]/cell).astype(np.int64)
    offset = ij.min(axis=0)-3
    ij -= offset
    top = np.full(ij.max(axis=0)+4, -np.inf)
    np.maximum.at(top, tuple(ij.T), points[:, 2])
    return top, offset


def _fill(values, mask):
    near = nd.distance_transform_edt(~mask, return_distances=False, return_indices=True)
    return values[tuple(near)]


def roof_evidence(points, grade):
    """Area of the raised footprint and the share of it that is locally flat or sloped."""
    if len(points) < 200:
        return 0., 0.
    cell = .5
    top, _ = _heights(points, cell)
    mask = np.isfinite(top) & (top > grade+2.5)
    if not mask.any():
        return 0., 0.
    z = _fill(top, mask)
    residual = np.minimum(abs(z[2:, 1:-1]+z[:-2, 1:-1]-2*z[1:-1, 1:-1]),
                          abs(z[1:-1, 2:]+z[1:-1, :-2]-2*z[1:-1, 1:-1]))
    inner = nd.binary_erosion(mask)[1:-1, 1:-1]
    planar = float(np.mean(residual[inner] < .16)) if inner.sum() >= 20 else 0.
    return float(mask.sum()*cell**2), planar


def is_large_roof(points, grade, minimum=MIN_AREA, *, classified=True):
    area, planar = roof_evidence(points, grade)
    limit = LARGE_PLANAR if classified and area >= LARGE_AREA else MIN_PLANAR
    return area >= minimum and planar >= limit


def split_ground(ground):
    """Separate flat roofs that were labelled ground from the actual site level."""
    cells, ix = np.unique(np.floor(ground[:, :2]/3).astype(np.int64), axis=0, return_inverse=True)
    ix = ix.ravel()
    order = np.lexsort((ground[:, 2], ix))
    count = np.bincount(ix)
    low = ground[order[np.cumsum(count)-count+count//20], 2]
    d, near = cKDTree(cells*3.).query(cells*3., k=min(len(cells), 200))
    if d.ndim == 1:
        return ground, ground[:0]
    site = np.sort(np.where(d < 32, low[near], np.inf), axis=1)
    usable = np.isfinite(site).sum(axis=1)
    level = site[np.arange(len(site)), usable//8]
    raised = ground[:, 2] > level[ix]+3.5
    return ground[~raised], ground[raised]


def visible(points, vertices, faces):
    """Exclude returns under the roof and well inside the outline, such as below glass."""
    top = vertices[np.unique(faces)]
    rim = vertices[np.unique(_perimeter(faces))]
    below = top[cKDTree(top[:, :2]).query(points[:, :2])[1], 2]-points[:, 2]
    inside = cKDTree(rim[:, :2]).query(points[:, :2])[0]
    return (below < .5) | (inside < 1.2)


def _angle(xy):
    hull = xy[ConvexHull(xy).vertices]
    edge = hull-np.roll(hull, 1, axis=0)
    angles = np.unique(np.arctan2(edge[:, 1], edge[:, 0]) % (np.pi/2))
    area = []
    for t in angles:
        c, s = np.cos(t), np.sin(t)
        area.append(np.prod(np.ptp(hull @ [[c, -s], [s, c]], axis=0)))
    return angles[np.argmin(area)]


def _unpinch(mask):
    """Two solid cells cannot meet at a corner alone."""
    while True:
        a, b, c, d = mask[:-1, :-1], mask[1:, 1:], mask[:-1, 1:], mask[1:, :-1]
        first, second = a & b & ~c & ~d, c & d & ~a & ~b
        if not (first.any() or second.any()):
            return mask
        mask[:-1, 1:] |= first
        mask[:-1, :-1] |= second


def _smooth(vertices, faces, cell):
    """Relax the stair steps of diagonal eaves without folding a triangle."""
    a, b = _perimeter(faces).T
    xy = vertices[:, :2]
    start = xy.copy()
    after, before = np.arange(len(xy)), np.arange(len(xy))
    after[a], before[b] = b, a
    rim = np.unique(a)
    for _ in range(6):
        moved = .5*xy[rim]+.25*(xy[after[rim]]+xy[before[rim]])
        xy[rim] = start[rim]+np.clip(moved-start[rim], -.42*cell, .42*cell)
    for _ in range(8):
        p, q, r = np.moveaxis(xy[faces], 1, 0)
        area = (q[:, 0]-p[:, 0])*(r[:, 1]-p[:, 1])-(q[:, 1]-p[:, 1])*(r[:, 0]-p[:, 0])
        bad = np.unique(faces[area < .08*cell**2])
        if not len(bad):
            return
        xy[bad] = start[bad]


def roof_sections(points, ground, voxel, budget):
    """Yield separate roof surfaces as vertices and upward triangles."""
    site, raised = split_ground(ground)
    if len(raised):
        # A raised patch belongs here only next to this building's own returns.
        d = cKDTree(points[:, :2]).query(raised[:, :2])[0]
        near = raised[d < 25]
    else:
        near = raised
    source = np.vstack((points, near)).astype(float)
    try:
        t = _angle(points[:, :2].astype(float))
    except QhullError:
        raise Incomplete('no usable outline')
    axes = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    area = len(np.unique(np.floor(source[:, :2]), axis=0))
    cell = max(.3, 2.5*voxel, np.sqrt(area*5.5/budget))
    samples = _roof_samples(source, voxel, True, dense=True)
    if samples is None:
        raise Incomplete('no reliable roof and wall base')
    local = samples.copy()
    local[:, :2] = local[:, :2] @ axes
    top, offset = _heights(local, cell)
    seen = np.isfinite(top)
    # Isolated spikes and strays do not belong to a roof.
    z = _fill(top, seen)
    middle = nd.median_filter(z, 5)
    top[seen & (abs(z-middle) > 2.5)] = -np.inf
    seen = np.isfinite(top)
    if not seen.any():
        raise Incomplete('no reliable roof and wall base')
    # Close dropouts, but keep every opening that shows measured ground.
    reach = max(1, int(round(.9/cell)))
    disk = np.hypot(*np.mgrid[-reach:reach+1, -reach:reach+1]) <= reach+.3
    padded = np.pad(seen, reach+1)
    mask = nd.binary_closing(padded, disk)[reach+1:-reach-1, reach+1:-reach-1]
    g = np.floor((site[:, :2] @ axes)/cell).astype(np.int64)-offset
    g = g[((g >= 0) & (g < mask.shape)).all(axis=1)]
    open_ground = np.zeros_like(mask)
    open_ground[tuple(g.T)] = True
    mask &= seen | ~open_ground
    # Glass and dark panels leave larger holes. Without ground inside they are roof.
    holes, count = nd.label(nd.binary_fill_holes(mask) & ~mask)
    if count:
        area = np.bincount(holes.ravel())*cell**2
        lit = np.bincount(holes.ravel(), open_ground.ravel())
        close = (area <= 40) & (lit == 0)
        close[0] = False
        mask |= close[holes]
    mask = nd.binary_opening(mask, np.ones((3, 3)))
    z = _fill(top, seen)
    # Trim crowns that lean on the building. A roof is smooth in one direction.
    rough = np.minimum(abs(np.roll(z, 1, 0)+np.roll(z, -1, 0)-2*z), abs(np.roll(z, 1, 1)+np.roll(z, -1, 1)-2*z))
    calm = nd.uniform_filter((rough < .2).astype(float)*mask, 7)/np.maximum(nd.uniform_filter(mask.astype(float), 7), .02)
    trimmed = nd.binary_opening(mask & (calm > .38), np.ones((3, 3)))
    if trimmed.sum() > .5*mask.sum():
        mask = trimmed
    mask = _unpinch(np.pad(mask, 1))
    z, seen = np.pad(z, 1, mode='edge'), np.pad(seen, 1)
    offset = offset-1
    regions, count = nd.label(mask)
    if not count:
        raise Incomplete('no reliable roof and wall base')
    size = np.bincount(regions.ravel())[1:]*cell**2
    for i in np.argsort(-size):
        if size[i] < max(15., .02*size.max()):
            break
        part = regions == i+1
        # Average only roof cells around each corner, never the courtyard.
        weight, total = (np.pad(q, 1) for q in (part.astype(float), z*part))
        n, s = (q[1:, 1:]+q[:-1, 1:]+q[1:, :-1]+q[:-1, :-1] for q in (weight, total))
        used = n > 0
        index = np.full(n.shape, -1)
        index[used] = np.arange(used.sum())
        x, y = np.nonzero(used)
        v = np.c_[(np.c_[x, y]+offset)*cell, s[used]/n[used]]
        i0, j0 = np.nonzero(part)
        a, b = index[i0, j0], index[i0+1, j0]
        c, d = index[i0+1, j0+1], index[i0, j0+1]
        f = np.vstack((np.c_[a, b, c], np.c_[a, c, d]))
        _smooth(v, f, cell)
        v[:, :2] = v[:, :2] @ axes.T
        yield v, f, dict(roof_sections=1, roof_gap_fill_m2=round(float((part & ~seen).sum()*cell**2), 3),
                         roof_grid_m=round(float(cell), 4)), size[i], site


def _checked(result, points, voxel, minimum):
    v, f, uv, stats, _ = result
    vertices, faces = check_mesh(v.astype(np.float32), f, uv.astype(np.float32), solid=True)
    return scan_support(points, vertices, 'building', voxel, minimum, faces=faces)


def buildings(points, ground, grade, voxel, budget, minimum=.65):
    """Return fitted solids as (model, kept returns, extra metadata), detailed shell first."""
    everything = np.ones(len(points), bool)
    result = None
    try:
        result = house(points, ground, voxel, budget)
        _checked(result, points, voxel, minimum)
        return [(result, everything, {})]
    except Incomplete as exc:
        failure = exc
    if not is_large_roof(points, grade):
        # Validation reports the final reason for shells that were completed.
        if result is None:
            raise failure
        return [(result, everything, {})]
    note = dict(detailed_failure=str(failure))
    if result is not None:
        v, f, _, stats, _ = result
        keep = visible(points, v[:stats['roof_vertices']], f[:stats['roof_triangles']])
        try:
            _checked(result, points[keep], voxel, minimum)
            return [(result, keep, note | dict(interior_returns=int((~keep).sum())))]
        except Incomplete:
            pass
    solids = []
    for v, f, stats, area, site in roof_sections(points, ground, voxel, budget):
        # Each return supports the section below it, and only that section.
        d = cKDTree(v[:, :2]).query(points[:, :2])[0]
        own = d < max(2., 2*stats['roof_grid_m'])
        keep = own.copy()
        keep[own] = visible(points[own], v, f)
        if keep.sum() < 75:
            continue
        for walls in (points[keep], points[:0]):
            # Measured relief first. Plain walls remain closed if relief fails.
            try:
                model = house(walls, site, voxel, budget, roof=(v, f, area, stats), reference=points[keep])
                _checked(model, points[keep], voxel, minimum)
            except Incomplete:
                continue
            solids.append((model, keep, note | dict(interior_returns=int((own & ~keep).sum()),
                                                    method='Gridded roof section')))
            break
    if not solids:
        raise failure
    return solids
