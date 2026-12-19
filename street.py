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
        near = (dist < .30) & (abs(delta) < .045)
        count = near.sum(axis=1)
        result[block] += np.where(count >= 7, (near*delta).sum(axis=1)/count, 0.)
    return result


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


def street_surface(points, ground, voxel, max_gap, budget, refinement=None):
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
    step = max(.04, voxel*.70, np.sqrt(2.15*np.prod(span)/min(500000, max(5000, budget))))
    spacing_uv = span / np.maximum(1, np.floor(span/step))
    cells = np.rint((uv-uv.min(axis=0))/spacing_uv).astype(np.int64)
    shape = cells.max(axis=0)+1
    if np.prod(shape) > 1_000_000:
        return None
    cell, inv, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    # Stabilize straight sills on dense elevations. Query only within
    # one cell width so an empty doorway still breaks the surface.
    dense = len(cell) > .70*np.prod(shape)
    if dense:
        grid = np.indices(shape).reshape(2, -1).T
        local = uv.min(axis=0) + grid*spacing_uv
        distance, picks = cKDTree(uv).query(local, distance_upper_bound=.95*step)
        supported = np.isfinite(distance)
        cell, local, picks = grid[supported], local[supported], picks[supported]
    else:
        # Sparse regions retain the original median-depth point per cell.
        order = np.lexsort((depth, inv.ravel()))
        picks = order[np.cumsum(counts)-1-counts//2]
        local = uv[picks]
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
    gap = min(max_gap, max(3*step, 3.5*spacing))
    # Do not close windows, alleyways or unsupported stretches of the wall.
    keep = (distances.max(axis=1) <= gap) & (distances.prod(axis=1) < 2*gap*area2)
    keep &= np.ptp(depth[picks[tri]], axis=1) <= 1.65
    if keep.sum() < 40 or area2[keep].sum() < .35*np.prod(span):
        return None
    d = depth[picks]
    adjusted = 0
    if refinement is not None or dense:
        chart = np.full(shape, np.nan)
        chart[tuple(cell.T)] = d
        if dense:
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
    stats = dict(facade_samples=len(points), facade_coverage=round(float(coverage), 4),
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
