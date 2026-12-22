"""Reconstruct roofs, fit side returns and mark inferred geometry."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, Delaunay, QhullError, cKDTree

from campus_core import cpu_threads
from facades import below_eaves, fit_walls


def _roof_samples(points, voxel, guided, *, dense=False):
    # Use the highest return per XY cell. Reject isolated spikes and vertical-wall
    # returns below neighbouring eaves. Keep original world positions and slopes.
    cell = np.floor(points[:, :2]/max(voxel, .055 if dense else .12)).astype(np.int64)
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


def _roof_triangles(roof, voxel, *, guided, ground):
    """Keep substantial roof wings and distinguish short dropouts from courtyards."""
    xy = roof[:, :2]
    try:
        delaunay = Delaunay(xy)
    except QhullError:
        return None
    samples = cKDTree(xy)
    spacing = np.median(samples.query(xy, k=2, workers=cpu_threads())[0][:, 1])
    limit = min(3., max(.85, 3.5*spacing, 4*voxel))
    faces = delaunay.simplices
    tri = xy[faces]
    edges = np.linalg.norm(tri - np.roll(tri, 1, axis=1), axis=2)
    a, b = tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]
    twice_area = a[:, 0]*b[:, 1] - a[:, 1]*b[:, 0]
    # The circumradius test removes thin Delaunay fins along the boundary.
    diameter = edges.prod(axis=1)/np.maximum(twice_area, 1.e-12)
    valid = (edges.max(axis=1) < limit) & (diameter < 2*limit)
    if valid.sum() < 4:
        return None

    # A missing scan strip can cut through a long connected roof. Only restore
    # compact, slope-compatible triangles bracketed by roof samples. Ground
    # inside the gap is evidence of a courtyard, passage or actual setback.
    filled = np.zeros(len(faces), bool)
    if guided:
        candidate = np.flatnonzero(~valid & (diameter <= 2.4))
        if len(candidate):
            z = roof[faces[candidate], 2]
            slopes = abs(z-np.roll(z, 1, axis=1))
            safe = (slopes < .22 + 1.15*edges[candidate]).all(axis=1)
            if len(ground):
                centers = tri[candidate].mean(axis=1)
                d = cKDTree(ground[:, :2]).query(centers)[0]
                safe &= d > .80*samples.query(centers)[0]
            filled[candidate[safe]] = True
            valid |= filled

    neighbors = delaunay.neighbors
    i, j = np.nonzero(valid[:, None] & (neighbors >= 0) & valid[neighbors])
    graph = coo_matrix((np.ones(len(i)), (i, neighbors[i, j])), shape=(len(faces), len(faces)))
    _, labels = connected_components(graph, directed=False)
    area = np.bincount(labels, weights=twice_area * valid / 2)
    main = area.argmax()
    # Do not let a larger wing erase a second well-sampled section. Reject
    # scattered returns where no section has enough support to form a roof.
    keep = np.zeros(len(area), bool)
    keep[main] = True
    if guided:
        keep |= (area >= np.clip(.04*area[main], 2., 12.)) & (np.bincount(labels) >= 12)
    if area[main] < 2. or area[keep].sum() < .6*area.sum():
        return None
    selected = valid & keep[labels]
    stats = dict(roof_sections=int(keep.sum()),
                 roof_gap_fill_m2=round(float(twice_area[filled & selected].sum()*.5), 3))
    return faces[selected], float(area[keep].sum()), stats


def _perimeter(faces, *, owners=False):
    # Delaunay emits CCW triangles. A directed boundary has its interior on the left.
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    _, first, counts = np.unique(np.sort(edges, axis=1), axis=0, return_index=True, return_counts=True)
    boundary = first[counts == 1]
    if owners:
        return edges[boundary], boundary % len(faces)
    return edges[boundary]


def _split_junctions(roof, faces, boundary):
    """Separate triangle fans that touch only at one corner.

    A hole can touch another hole or the outer eave at a single return. Give
    each fan its own vertex so every boundary can be followed independently.
    """
    junctions = np.flatnonzero(np.bincount(boundary[:, 0]) > 1)
    if not len(junctions):
        return roof, faces
    rows, slots = np.nonzero(np.isin(faces, junctions))
    incident = {}
    for row, slot in zip(rows, slots):
        incident.setdefault(faces[row, slot], []).append((row, slot))
    copies = []
    for vertex, around in incident.items():
        # Rotate each CCW triangle to start at this vertex. The other two
        # vertices form a directed chain from one open edge to the next.
        chain = {faces[r, (s+1)%3]: (faces[r, (s+2)%3], r, s) for r, s in around}
        starts = sorted(set(chain) - {entry[0] for entry in chain.values()})
        for edge in starts[1:]:
            new = len(roof)+len(copies)
            copies.append(vertex)
            while edge in chain:
                edge, row, slot = chain.pop(edge)
                faces[row, slot] = new
    return np.vstack((roof, roof[copies])), faces


def _refine_edges(roof, faces, sides, voxel, budget, *, dense=False):
    """Subdivide long eaves and their incident roof triangles, with no T-junctions."""
    boundary, owners = _perimeter(faces, owners=True)
    a, b = boundary.T
    # Reserve subdivisions for measured walls. On a large building, spending
    # the same budget on blind walls wastes rows needed for narrow ledges.
    lengths = np.linalg.norm(roof[b, :2]-roof[a, :2], axis=1)
    centers = (roof[b, :2]+roof[a, :2])*.5
    near = cKDTree(sides[:, :2]).query(centers)[0] <= 1.8 + .5*lengths
    if dense:
        # Keep the original roof triangulation when possible. Subdivide eaves
        # according to wall area left in the budget after both horizontal caps.
        height = max(1., np.median(roof[a, 2])-np.percentile(sides[:, 2], 2))
        area = lengths[near].sum()*height
        quads = max(1, budget//2-len(faces))
        step = max(.06, voxel, np.sqrt(area/quads))
        divisions = np.where(near, np.maximum(1, np.rint(lengths/step)), 1).astype(int)
    else:
        step = max(.13, voxel*1.35, lengths[near].sum()/min(10000, max(512, budget//24)))
        divisions = np.where(near, np.ceil(lengths/step), 1).astype(int)
    split = np.flatnonzero(divisions > 1)
    if not len(split):
        return roof, faces
    extra, added = [], []
    # Only the small perimeter subset needs changes. A corner triangle may
    # have two or three boundary edges, so fan from its centroid in that case.
    cuts = {}
    for e in split:
        i, j = boundary[e]
        n = divisions[e]
        first = len(roof)+len(extra)
        extra.extend(np.linspace(roof[i], roof[j], n, endpoint=False)[1:])
        cuts.setdefault(owners[e], {})[i] = [i, *range(first, first+n-1), j]
    retained = np.ones(len(faces), bool)
    for row, paths in cuts.items():
        retained[row] = False
        tri = faces[row]
        if len(paths) == 1:
            path, = paths.values()
            pivot = next(v for v in tri if v != path[0] and v != path[-1])
            added.extend((i, j, pivot) for i, j in zip(path, path[1:]))
        else:
            pivot = len(roof)+len(extra)
            extra.append(roof[tri].mean(axis=0))
            for i, j in zip(tri, np.roll(tri, -1)):
                path = paths.get(i, [i, j])
                added.extend((u, v, pivot) for u, v in zip(path, path[1:]))
    return np.vstack((roof, extra)), np.vstack((faces[retained], added))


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


def _sampled_roof(points, ground, voxel, guided, budget, clean, field):
    """Triangulate the upper returns and separate eaves that touch at a corner."""
    roof = _roof_samples(points, voxel, guided, dense=field is not None)
    if roof is None:
        return None
    if field is not None:
        # Keep the full set of wall samples. Only decimate the upper sheet
        # when roof + mirrored floor would consume the wall allocation.
        original = roof
        spacing = max(.055, voxel)
        quota = max(500, budget//8)
        while len(roof) > quota:
            spacing *= max(1.2, np.sqrt(len(roof)/quota))
            cells = np.floor(original[:, :2]/spacing).astype(np.int64)
            _, keep = np.unique(cells, axis=0, return_index=True)
            roof = original[keep]
    if guided and clean:
        from cleanup import stabilize_roof
        stabilize_roof(roof, voxel)
    # The edge test must follow the actual XY grid. Using the original
    # fine voxel here can split a continuous roof at a steep level change.
    grid = spacing if field is not None else voxel
    result = _roof_triangles(roof, grid, guided=guided, ground=ground)
    if result is None:
        return None
    faces, area, roof_stats = result
    if field is not None:
        roof_stats.update(roof_grid_m=round(float(spacing), 4))
    used, remapped = np.unique(faces.ravel(), return_inverse=True)
    roof, faces = roof[used], remapped.reshape(-1, 3)
    regular = _straighten(roof, faces, area, voxel) if roof_stats["roof_sections"] == 1 else None
    if regular is not None:
        roof, faces, area = regular
    if guided and regular is None:
        original = len(roof)
        roof, faces = _split_junctions(roof, faces, _perimeter(faces))
        if field is not None and len(roof) > original:
            # Give pinched eaves physical separation as well as different
            # indices. Otherwise welding UV seams reconnects the two fans.
            incident, first = np.unique(faces.ravel(), return_index=True)
            copies = incident >= original
            inside = roof[faces[first[copies]//3]].mean(axis=1)
            roof[incident[copies]] += .025*(inside-roof[incident[copies]])
    return roof, faces, area, roof_stats, regular


def building_shell(points, ground, voxel, *, guided=True, max_gap=.7, budget=40000, refinement=None,
                   clean=False, infer_windows=False, field=None, surface=None):
    """Return one indexed roof + wall mesh, or None for a non-roof-like segment."""
    if surface is not None:
        roof, faces, area, roof_stats = surface
        roof, faces, regular = roof.copy(), faces.copy(), None
    else:
        result = _sampled_roof(points, ground, voxel, guided, budget, clean, field)
        if result is None:
            return None
        roof, faces, area, roof_stats, regular = result
    roof_data = roof.copy() if field is not None else None
    sides = points[facade_mask(points, roof)] if guided else ()
    if guided and infer_windows and len(ground) >= 6:
        roof, faces = _refine_edges(roof, faces, roof, voxel, budget)
    elif len(sides) >= 30 and len(ground) >= 6:
        roof, faces = _refine_edges(roof, faces, sides, voxel, budget, dense=field is not None)
    if field is not None:
        z = field.fit(roof_data[:, :2], roof_data[:, 2], roof[:, :2], max(.14, 2*voxel))
        roof[:, 2] += np.clip(z-roof[:, 2], -.045, .045)
    boundary = _perimeter(faces)
    perimeter, ids = np.unique(boundary.ravel(), return_inverse=True)
    rim = roof[perimeter]
    stats = dict(**roof_stats, roof_area_m2=round(area, 2), inferred_walls=False, wall_base=None,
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
        windows = [] if infer_windows else None
        wall_budget = budget if field is None else max(0, budget-2*len(faces))
        rings, count, coverage = fit_walls(sides, rim, edges, base_z, voxel, max_gap, wall_budget,
                                           refinement, windows, field=field)
        if windows:
            stats.update(window_layout=windows, inferred_windows=len(windows))
        stats.update(facade_samples=count, facade_coverage=round(coverage, 4))
    else:
        rings = rim[None].copy()
        rings[0, :, 2] = base_z
    # The upper row references the actual roof vertices. Every lower row
    # shares edges with the next, including around courtyard openings.
    if field is not None:
        stats.update(roof_triangles=len(faces), wall_rows=len(rings))
        # Close the ground contact with the same triangulation as the roof.
        rings[-1, :, :2] = rim[:, :2]
    rows = np.arange(rings.shape[0]*len(rim)).reshape(-1, len(rim)) + len(roof)
    index = np.vstack((perimeter, rows))
    a, b = index[:-1, edges].reshape(-1, 2).T
    c, d = index[1:, edges].reshape(-1, 2).T
    walls = np.vstack((np.column_stack((a, c, d)), np.column_stack((a, d, b))))
    stats.update(inferred_walls=True, wall_base='nearby ground samples', wall_edges=len(boundary),
                 ground_range_m=[round(float(t), 3) for t in (elevation.min(), elevation.max())])
    return np.vstack((roof, rings.reshape(-1, 3))), np.vstack((faces, walls)), stats
