"""Recover street-facing measured surfaces even when the car never sees a roof."""
import numpy as np
from scipy.spatial import Delaunay, QhullError, cKDTree


def _ground_rim(vertices, local, faces, rim, ground, max_gap):
    """Extend bottom edges through small gaps to the local street grade."""
    if len(ground) < 3 or not len(rim):
        return vertices, local, faces, 0
    # In a CCW chart only rightward edges face down. Test both endpoints,
    # preserving high sills and openings with no nearby road measurements.
    rim = rim[local[rim[:, 1], 0] > local[rim[:, 0], 0] + .001]
    ids, edges = np.unique(rim.ravel(), return_inverse=True)
    dist, near = cKDTree(ground[:, :2]).query(vertices[ids, :2], k=min(len(ground), 12))
    grade = np.median(ground[near, 2], axis=1)
    drop = vertices[ids, 2] - grade
    reliable = (dist[:, 2] < .65) & (dist[:, -1] < 1.) & (drop > 0) & (drop <= min(.5, max_gap))
    edges = edges.reshape(-1, 2)
    edges = edges[reliable[edges].all(axis=1)]
    if not len(edges):
        return vertices, local, faces, 0
    used, remap = np.unique(edges.ravel(), return_inverse=True)
    a, b = ids[edges].T
    c, d = remap.reshape(-1, 2).T + len(vertices)
    foot = vertices[ids[used]].copy()
    foot[:, 2] = grade[used] - .02
    uv = np.column_stack((local[ids[used], 0], foot[:, 2]))
    faces = np.vstack((faces, np.column_stack((a, c, b)), np.column_stack((c, d, b))))
    return np.vstack((vertices, foot)), np.vstack((local, uv)), faces, 2*len(edges)


def _stabilize(local, depth):
    """Suppress centimetre-scale scatter within planes, preserving depth discontinuities."""
    tree = cKDTree(local)
    result = depth.copy()
    for start in range(0, len(local), 16000):
        block = slice(start, start+16000)
        dist, ix = tree.query(local[block], k=min(len(local), 24))
        delta = depth[ix] - depth[block, None]
        near = (dist < .30) & (abs(delta) < .072)
        count = near.sum(axis=1)
        result[block] += np.where(count >= 7, (near*delta).sum(axis=1)/count, 0.)
    return result


def _despeckle(chart):
    """Suppress isolated depth spikes, retaining narrow horizontal or vertical ledges."""
    if min(chart.shape) < 5:
        return
    here = chart[2:-2, 2:-2]
    # Require measurements on both sides. A median that agrees in either
    # direction protects even a one-cell-wide, continuous feature.
    rows = np.lib.stride_tricks.sliding_window_view(chart[:, 2:-2], 5, axis=0)
    cols = np.lib.stride_tricks.sliding_window_view(chart[2:-2], 5, axis=1)
    a, b = np.median(rows, axis=2), np.median(cols, axis=2)
    isolated = ((here-a)*(here-b) > 0) & (abs(a-here) > .035) & (abs(b-here) > .035)
    here[isolated] = np.where(abs(here-a) < abs(here-b), a, b)[isolated]


def _align_steps(chart):
    """Regularize a one-cell wobble on a repeated window edge or sill.

    Only borrow depth from the immediate perpendicular neighbour if the
    same layer continues on both sides along the edge. Leave unsupported
    gaps and thin continuous projections alone.
    """
    adjusted = 0
    for wall in (chart, chart.T):
        if min(wall.shape) < 7:
            continue
        view = np.lib.stride_tricks.sliding_window_view(wall, (7, 3))
        here = wall[3:-3, 1:-1]
        sides = view[:, :, :, 1]
        for offset in (0, 2):
            candidate = view[:, :, 3, offset]
            row, col = np.nonzero((abs(here-candidate) > .085) &
                                  (abs(here-candidate) < .8))
            line = sides[row, col]
            agrees = abs(line-candidate[row, col, None]) < .045
            common = ((agrees.sum(axis=1) >= 4) & agrees[:, :3].any(axis=1)
                      & agrees[:, 4:].any(axis=1) & np.isfinite(line).all(axis=1))
            here[row[common], col[common]] = candidate[row[common], col[common]]
            adjusted += int(common.sum())
    return adjusted


def wall_panels(points):
    """Find continuous vertical planes from tall occupied columns, independent of roofs.

    Vote once per column so that a parked car or one very dense sweep
    cannot dominate. Return nearest panel indices, with -1 for unmatched points.
    """
    owner = np.full(len(points), -1, np.int32)
    if len(points) < 70:
        return owner
    xy = points[:, :2].astype(float)
    grid = np.floor(xy/.18).astype(np.int64)
    _, inv, counts = np.unique(grid[:, 0]*int(np.ptp(grid[:, 1])+1)+grid[:, 1],
                               return_inverse=True, return_counts=True)
    lo, hi = np.full(len(counts), np.inf), np.full(len(counts), -np.inf)
    np.minimum.at(lo, inv, points[:, 2])
    np.maximum.at(hi, inv, points[:, 2])
    mid = (points[:, 2] > lo[inv]+.5) & (points[:, 2] < hi[inv]-.5)
    tall = (hi-lo >= 1.5) & (counts >= 5) & (np.bincount(inv, mid) > 0)
    anchors = np.column_stack([np.bincount(inv, v)/counts for v in xy.T])[tall]
    rng = np.random.default_rng(42)
    best = np.full(len(points), .60)
    panels = 0
    for _ in range(16):
        if len(anchors) < 14:
            break
        sample = anchors if len(anchors) <= 2048 else anchors[rng.choice(len(anchors), 2048, replace=False)]
        a, b = sample[rng.integers(len(sample), size=(2, 192))]
        diff = b-a
        length = np.linalg.norm(diff, axis=1)
        if length.max() < 2.4:
            break
        normals = diff[:, ::-1]*[1., -1.]/np.maximum(length[:, None], 1.e-6)
        offset = (normals*a).sum(axis=1)
        residual = abs(sample[:, :1]*normals[:, 0]+sample[:, 1:]*normals[:, 1]-offset)
        votes = np.maximum(0., 1.-(residual/.24)**2).sum(axis=0)
        pick = np.argmax(np.where(length >= 2.4, votes, -1.))
        normal, center = normals[pick], a[pick]
        for radius in (.23, .18):
            fit = anchors[abs((anchors-center) @ normal) < radius]
            if len(fit) < 3:
                break
            center = fit.mean(axis=0)
            normal = np.linalg.eigh((fit-center).T @ (fit-center))[1][:, 0]
        along = np.array([-normal[1], normal[0]])
        distance = abs((anchors-center) @ normal)
        u = (anchors-center) @ along
        run = np.sort(u[distance < .21])
        for strip in np.split(run, np.flatnonzero(np.diff(run) > 1.)+1):
            if len(strip) < 14 or strip[-1]-strip[0] < 2.4:
                continue
            left, right = strip[0]-.32, strip[-1]+.32
            nearby = (u >= left) & (u <= right) & (distance < .85)
            # Reject lines through a volumetric canopy or a row of trunks.
            if len(strip) < .50*nearby.sum() or len(np.unique(np.floor(strip/.4))) < 1.8*(right-left):
                continue
            d = abs((xy-center) @ normal)
            position = (xy-center) @ along
            use = (d < best) & (position >= left) & (position <= right)
            owner[use], best[use] = panels, d[use]
            panels += 1
        anchors = anchors[distance > .43]
    return owner


def _corner_shift(chart, distance, corner, limit):
    """Taper a translation from the last supported vertex of each dense grid row."""
    vertices, _, _, stats = chart
    near = np.flatnonzero(distance < .85)
    near = near[distance[near].argsort()]
    _, first, row = np.unique(vertices[near, 2], return_index=True, return_inverse=True)
    if len(first)*2 > len(near):  # Unstructured, sparse chart.
        return None
    outer = distance[near[first]]
    shift = corner-vertices[near[first], :2]
    ok = ((outer <= min(2*stats['wall_spacing_m'], .25)) &
          (np.linalg.norm(shift, axis=1) <= limit))
    if ok.sum() < 5:
        return None
    weight = (.85-distance[near])/(.85-np.minimum(outer[row], .25))
    return near, weight[:, None]*(shift*ok[:, None])[row]


def _align_corners(charts, max_gap):
    """Bring nearby panel ends to a common vertical seam without welding their UVs."""
    ends = []
    for index, (v, _, uv, _) in enumerate(charts):
        xy = v[:, :2].astype(float)
        axis = np.linalg.eigh(np.cov(xy.T))[1][:, 1]
        for end in (0., 1.):
            dist = abs(uv[:, 0]-end)*np.ptp(xy @ axis)
            edge = dist < .35
            if edge.sum() >= 12:
                ends.append((index, np.median(xy[edge], axis=0), axis, dist, v[edge, 2]))
    joined = set()
    for i, (a, pa, axis, da, za) in enumerate(ends):
        for j in range(i):
            b, pb, other, db, zb = ends[j]
            if j in joined or i in joined or a == b or abs(axis @ other) > .85:
                continue
            if np.linalg.norm(pa-pb) > min(max_gap+.35, .85):
                continue
            if min(za.max(), zb.max())-max(za.min(), zb.min()) < 1.5:
                continue
            t, _ = np.linalg.solve(np.column_stack((axis, -other)), pb-pa)
            corner = pa + t*axis
            limit = min(.45, max_gap)
            left = _corner_shift(charts[a], da, corner, limit)
            right = _corner_shift(charts[b], db, corner, limit)
            if left is not None and right is not None:
                for k, (near, shift) in ((a, left), (b, right)):
                    charts[k][0][near, :2] += shift
                joined.update((i, j))
    return len(joined)//2


def street_surface(points, ground, voxel, max_gap, budget, refinement=None):
    """Keep connected corners in one object, with a depth chart per elevation."""
    if len(points) < 80:
        return None
    # A shallow bay or cornice is part of one elevation. Preserve it as
    # relief when a single chart can represent the complete surface.
    single = _single_surface(points, ground, voxel, max_gap, budget, refinement)
    if single is not None:
        return single
    ids = wall_panels(points)
    counts = np.bincount(ids[ids >= 0])
    groups = np.flatnonzero(counts >= 80)
    if len(groups) < 2 or counts[groups].sum() < .90*len(points):
        return None
    charts = []
    for group in groups:
        share = round(budget * counts[group]/counts[groups].sum())
        chart = _single_surface(points[ids == group], ground, voxel, max_gap, share, refinement)
        if chart is not None:
            charts.append(chart)
    measured = sum(c[3]['facade_samples'] for c in charts)
    # Never discard a substantial roof or unmatched side to force a street fit.
    if len(charts) < 2 or measured < .90*len(points):
        return None
    joins = _align_corners(charts, max_gap)
    widths = np.array([np.linalg.norm(np.ptp(v[:, :2], axis=0)) for v, _, _, _ in charts])
    start = offset = 0
    triangles = []
    for width, (v, f, uv, _) in zip(widths/widths.sum(), charts):
        margin = min(.005, .1*width)
        uv[:, 0] = start + margin + uv[:, 0]*(width-2*margin)
        start += width
        triangles.append(f+offset)
        offset += len(v)
    stats = dict(street_panels=len(charts), inferred_corner_joins=joins, facade_samples=measured,
                 facade_coverage=round(float(np.average([c[3]['facade_coverage'] for c in charts],
                                                        weights=widths)), 4),
                 wall_spacing_m=max(c[3]['wall_spacing_m'] for c in charts),
                 inferred_walls=bool(joins) or any(c[3]['inferred_walls'] for c in charts))
    for key in ('inferred_base_triangles', 'aligned_edge_samples'):
        stats[key] = sum(c[3][key] for c in charts)
    return np.vstack([c[0] for c in charts]), np.vstack(triangles), np.vstack([c[2] for c in charts]), stats


def _local_depth(uv, depth, local, step):
    """Pool repeated sweeps in wall coordinates before fitting relief."""
    tree = cKDTree(uv)
    result = np.empty(len(local))
    for start in range(0, len(local), 8192):
        block = slice(start, start+8192)
        dist, ix = tree.query(local[block], k=min(32, len(uv)))
        values = depth[ix]
        near = dist <= np.maximum(dist[:, :1], min(.21, max(.10, 1.45*step)))
        # Median resists ghost returns. Retain the nearest layer when a
        # substantial fraction of local measurements support its depth.
        median = np.nanmedian(np.where(near, values, np.nan), axis=1)
        same = near & (abs(values-values[:, :1]) < .045)
        edge = (abs(values[:, 0]-median) > .09) & (same.sum(axis=1) >= .38*near.sum(axis=1))
        result[block] = np.where(edge, (values*same).sum(axis=1)/same.sum(axis=1), median)
    return result


def _single_surface(points, ground, voxel, max_gap, budget, refinement=None):
    """Use a vertical depth chart for single-sided walls. Reject broad roofs and corners."""
    if len(points) < 80:
        return None
    center = np.median(points[:, :2], axis=0)
    xy = points[:, :2].astype(float)-center
    _, axes = np.linalg.eigh(xy.T @ xy)
    normal = axes[:, 0]
    # The road and scanner are normally on the visible side of the building.
    if len(ground) and (np.median(ground[:, :2], axis=0)-center) @ normal < 0:
        normal = -normal
    along = np.array([-normal[1], normal[0]])
    depth = xy @ normal
    uv = np.column_stack((xy @ along, points[:, 2]))
    span = np.ptp(uv, axis=0)
    thickness = np.ptp(np.percentile(depth, [1, 99]))
    if min(span) < 1.8 or thickness > min(2.4, .24*span[0]):
        return None
    # A thin strip of roof also has little depth. Require vertical occupancy
    # over much of its length before treating it as a freestanding facade.
    strips, ids = np.unique(np.floor(uv[:, 0]/.5), return_inverse=True)
    ids = ids.ravel()
    top, bottom = np.full(len(strips), -np.inf), np.full(len(strips), np.inf)
    np.maximum.at(top, ids, uv[:, 1])
    np.minimum.at(bottom, ids, uv[:, 1])
    if np.mean(top-bottom > max(1.5, .45*span[1])) < .55:
        return None

    # Limit the chart size even for a sparse, very long roadside object.
    step = max(.04, voxel*.70, np.sqrt(2.23*np.prod(span)/min(500000, max(500, budget))))
    spacing_uv = span / np.maximum(1, np.floor(span/step))
    cells = np.rint((uv-uv.min(axis=0))/spacing_uv).astype(np.int64)
    shape = cells.max(axis=0)+1
    if np.prod(shape) > 1_000_000:
        return None
    cell, inv, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    # Widely separated scanner rings can be dense along the street and
    # sparse vertically. Work on a grid only near actual measurements.
    dense = len(cell) > .42*np.prod(shape)
    if dense:
        grid = np.indices(shape).reshape(2, -1).T
        local = uv.min(axis=0) + grid*spacing_uv
        distance, _ = cKDTree(uv).query(local, distance_upper_bound=min(.5*max_gap, 1.15*step))
        supported = np.isfinite(distance)
        cell, local = grid[supported], local[supported]
    else:
        # Sparse regions retain the original median-depth point per cell.
        order = np.lexsort((depth, inv.ravel()))
        picks = order[np.cumsum(counts)-1-counts//2]
        local = uv[picks]
    if len(local) < 3:
        return None
    try:
        chart_mesh = Delaunay(local)
        tri = chart_mesh.simplices
    except QhullError:
        return None
    edges = local[tri]-local[tri[:, [1, 2, 0]]]
    distances = np.linalg.norm(edges, axis=2)
    a, b = edges[:, 0], edges[:, 1]
    area2 = a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0]
    spacing = np.median(cKDTree(local).query(local, k=2)[0][:, 1])
    # Support wider angular spacing at distance without bridging full doors.
    gap = min(max_gap, max(3*step, 3.5*spacing, .38 if not dense else 0.))
    # Do not close windows, alleyways or unsupported stretches of the wall.
    keep = (distances.max(axis=1) <= gap) & (distances.prod(axis=1) < 2*gap*area2)
    d = _local_depth(uv, depth, local, step)
    keep &= np.ptp(d[tri], axis=1) <= 1.65
    if keep.sum() < 40 or area2[keep].sum() < .35*np.prod(span):
        return None
    adjusted = 0
    if refinement is not None or dense:
        chart = np.full(shape, np.nan)
        chart[tuple(cell.T)] = d
        if dense:
            _despeckle(chart)
            adjusted = _align_steps(chart)
        if refinement is not None:
            chart = refinement.apply(chart)
        d = chart[tuple(cell.T)]
    d = _stabilize(local, d)
    vertices = np.column_stack((center + np.outer(local[:, 0], along)+np.outer(d, normal), local[:, 1]))
    faces = tri[keep]
    adjacent = chart_mesh.neighbors[keep]
    row, opposite = np.nonzero((adjacent < 0) | ~keep[adjacent])
    rim = faces[row[:, None], (opposite[:, None] + [1, 2]) % 3]
    vertices, local, faces, added = _ground_rim(vertices, local, faces, rim, ground, max_gap)
    coverage = np.clip(.5*area2[keep].sum()/np.prod(span), 0., 1.)
    stats = dict(street_panels=1, facade_samples=len(points), facade_coverage=round(float(coverage), 4),
                 wall_spacing_m=round(float(step), 4), inferred_walls=bool(added),
                 inferred_base_triangles=added, aligned_edge_samples=adjusted)
    # The chart is already injective. Preserve it for an unsimplified mesh
    # instead of asking the generic atlas packer to rediscover hundreds of
    # tiny islands around windows. Remove points from discarded triangles.
    used, remapped = np.unique(faces.ravel(), return_inverse=True)
    uv = local[used]
    texcoords = (uv-uv.min(axis=0))/np.ptp(uv, axis=0)
    return (vertices[used].astype(np.float32), remapped.reshape(-1, 3).astype(np.int32),
            texcoords.astype(np.float32), stats)


def smooth_road(points):
    """Filter vertical jitter on measured pavement without averaging across curb steps."""
    if len(points) < 8:
        return points
    tree = cKDTree(points[:, :2])
    result = points.copy()
    for start in range(0, len(points), 8192):
        block = slice(start, start+8192)
        dist, ix = tree.query(points[block, :2], k=min(40, len(points)))
        z = points[ix, 2]
        same = (dist < .42) & (abs(z-points[block, None, 2]) < .10)
        median = np.nanmedian(np.where(same, z, np.nan), axis=1)
        result[block, 2] = np.where(same.sum(axis=1) >= 7, median, points[block, 2])
    return result
