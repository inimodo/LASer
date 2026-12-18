"""Reconstruct roofs, fit side returns and mark inferred geometry."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, Delaunay, QhullError, cKDTree

from campus_core import cpu_threads
from facades import below_eaves, fit_walls


def _roof_samples(points, voxel, guided):
    # Use the highest return per XY cell. Reject isolated spikes and vertical-wall
    # returns below neighbouring eaves. Keep original world positions and slopes.
    cell = np.floor(points[:, :2]/max(voxel, .12)).astype(np.int64)
    order = np.argsort(-points[:, 2], kind='stable')
    _, ids = np.unique(cell[order], axis=0, return_index=True)
    roof = points[order[ids]].astype(float)
    if guided and len(roof) >= 10:
        roof = roof[~below_eaves(points, roof, voxel)]
    if len(roof) < 10:
        return None
    d, near = cKDTree(roof[:, :2]).query(roof[:, :2], k=9, workers=cpu_threads())
    median = np.median(roof[near[:, 1:], 2], axis=1)
    keep = abs(roof[:, 2]-median) < np.maximum(1., 1.5*d[:, 4])
    return roof[keep] if keep.sum() >= 10 else None


def _roof_triangles(roof, voxel):
    # Reject long bridges across courtyards, concavities and detached fragments.
    xy = roof[:, :2]
    try:
        delaunay = Delaunay(xy)
    except QhullError:
        return None
    spacing = np.median(cKDTree(xy).query(xy, k=2, workers=cpu_threads())[0][:, 1])
    limit = min(3., max(.85, 3.5*spacing, 4*voxel))
    faces = delaunay.simplices
    tri = xy[faces]
    edges = np.linalg.norm(tri - np.roll(tri, 1, axis=1), axis=2)
    a, b = tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]
    twice_area = a[:, 0]*b[:, 1] - a[:, 1]*b[:, 0]
    # The circumradius test also removes thin Delaunay fins along the boundary.
    valid = (edges.max(axis=1) < limit) & (edges.prod(axis=1) < 2*limit*twice_area)
    if valid.sum() < 4:
        return None
    neighbors = delaunay.neighbors
    i, j = np.nonzero(valid[:, None] & (neighbors >= 0) & valid[neighbors])
    graph = coo_matrix((np.ones(len(i)), (i, neighbors[i, j])), shape=(len(faces), len(faces)))
    _, labels = connected_components(graph, directed=False)
    area = np.bincount(labels, weights=twice_area * valid / 2)
    main = area.argmax()
    if area[main] < 2. or area[main] < .6 * area.sum():
        return None
    return faces[valid & (labels == main)], float(area[main])


def _perimeter(faces):
    # Delaunay emits CCW triangles. A directed boundary has its interior on the left.
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    _, first, counts = np.unique(np.sort(edges, axis=1), axis=0, return_index=True, return_counts=True)
    return edges[first[counts == 1]]


def _straighten(roof, faces, area, voxel):
    """Fit straight eaves only for a well-supported rectangular outline."""
    boundary = _perimeter(faces)
    xy = roof[:, :2]
    # Do not close courtyards or multiple rings.
    if len(roof) - (3*len(faces)+len(boundary))//2 + len(faces) != 1:
        return None
    hull = xy[ConvexHull(xy).vertices]
    # The minimum-area rectangle has a side parallel to a convex hull edge.
    edges = hull - np.roll(hull, 1, axis=0)
    angles = np.unique(np.arctan2(edges[:, 1], edges[:, 0]) % (np.pi/2))
    if len(angles) > 512:
        angles = angles[::int(np.ceil(len(angles)/512))]
    rotations = np.array([[[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]] for t in angles])
    axes = min(rotations, key=lambda frame: np.prod(np.ptp(hull @ frame, axis=0)))
    box = hull @ axes
    lo, hi = box.min(axis=0), box.max(axis=0)
    if area < .93 * np.prod(hi-lo) or min(hi-lo) < 2:
        return None
    uv = xy @ axes
    depth = np.min(np.minimum(uv-lo, hi-uv), axis=1)
    if depth[boundary].max() > max(.35, 2*voxel):
        return None
    # Resample each eave at sub-metre intervals so a gable keeps its pitch.
    corners = np.array([lo, [hi[0], lo[1]], hi, [lo[0], hi[1]]])
    outline = np.vstack([np.linspace(a, b, max(2, int(np.ceil(np.linalg.norm(a-b)/max(.3, voxel)))),
                                     endpoint=False)
                         for a, b in zip(corners, np.roll(corners, -1, axis=0))]) @ axes.T
    distances, ids = cKDTree(xy).query(outline, k=4)
    if distances[:, 0].max() > max(.5, 2*voxel):
        return None
    weights = 1/(distances+.01)**2
    z = (weights*roof[ids, 2]).sum(axis=1)/weights.sum(axis=1)
    inside = roof[depth > max(.12, voxel)]
    regular = np.vstack((inside, np.column_stack((outline, z))))
    try:
        tri = Delaunay(regular[:, :2]).simplices
    except QhullError:
        return None
    # Collinear eaves occasionally form very thin numerical triangles.
    a, b, c = np.moveaxis(regular[tri, :2], 1, 0)
    area2 = (b[:, 0]-a[:, 0])*(c[:, 1]-a[:, 1]) - (c[:, 0]-a[:, 0])*(b[:, 1]-a[:, 1])
    tri = tri[area2 > 1e-8]
    if len(_perimeter(tri)) != len(outline):
        return None
    return regular, tri, float(np.prod(hi-lo))


def facade_mask(points, roof):
    """Exclude the upper surface even on lower roof wings and sloping roofs."""
    nearest = cKDTree(roof[:, :2]).query(points[:, :2], workers=cpu_threads())[1]
    return points[:, 2] < roof[nearest, 2]-.35


def building_shell(points, ground, voxel, *, guided=True, max_gap=.7, budget=40000):
    """Return one indexed roof + wall mesh, or None for a non-roof-like segment."""
    roof = _roof_samples(points, voxel, guided)
    if roof is None:
        return None
    result = _roof_triangles(roof, voxel)
    if result is None:
        return None
    faces, area = result
    used, remapped = np.unique(faces.ravel(), return_inverse=True)
    roof, faces = roof[used], remapped.reshape(-1, 3)
    regular = _straighten(roof, faces, area, voxel)
    if regular is not None:
        roof, faces, area = regular
    boundary = _perimeter(faces)
    perimeter, ids = np.unique(boundary.ravel(), return_inverse=True)
    rim = roof[perimeter]
    stats = dict(roof_area_m2=round(area, 2), inferred_walls=False, wall_base=None,
                 footprint='fitted rectangle' if regular else 'sampled outline', roof_vertices=len(roof),
                 facade_samples=0, facade_coverage=0.)
    if len(ground) < 6:
        return roof, faces, stats
    distances, neighbors = cKDTree(ground[:, :2]).query(
        rim[:, :2], k=min(len(ground), 16), workers=cpu_threads())
    nearby = (distances[:, 0] <= 12.)
    if nearby.sum() < 3 or nearby.mean() < .25:
        return roof, faces, stats
    elevation = np.median(ground[neighbors, 2], axis=1)
    # Interpolate across small gaps in the measured ground around the building.
    if not nearby.all():
        close = cKDTree(rim[nearby, :2]).query(rim[~nearby, :2])[1]
        elevation[~nearby] = elevation[nearby][close]
    if np.median(rim[:, 2]-elevation) < 1.5:
        return None
    base_z = np.minimum(elevation - .08, rim[:, 2] - .05)
    edges = ids.reshape(-1, 2)
    if guided:
        sides = points[facade_mask(points, roof)]
        rings, count, coverage = fit_walls(sides, rim, edges, base_z, voxel, max_gap, budget)
        stats.update(facade_samples=count, facade_coverage=round(coverage, 4))
    else:
        rings = rim[None].copy()
        rings[0, :, 2] = base_z
    # The upper row references the actual roof vertices. Every lower row
    # shares edges with the next, including around courtyard openings.
    rows = np.arange(rings.shape[0]*len(rim)).reshape(-1, len(rim)) + len(roof)
    index = np.vstack((perimeter, rows))
    a, b = index[:-1, edges].reshape(-1, 2).T
    c, d = index[1:, edges].reshape(-1, 2).T
    walls = np.vstack((np.column_stack((a, c, d)), np.column_stack((a, d, b))))
    stats.update(inferred_walls=True, wall_base='nearby ground samples', wall_edges=len(boundary),
                 ground_range_m=[round(float(t), 3) for t in (elevation.min(), elevation.max())])
    return np.vstack((roof, rings.reshape(-1, 3))), np.vstack((faces, walls)), stats
