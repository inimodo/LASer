"""Generate one continuous surface per instance. All coordinates remain metric, Z up."""
import numpy as np
from scipy.spatial import cKDTree

from buildings import building_shell, facade_mask, _perimeter
from city_field import SurfaceField
from facade_ai import FacadeFilter


class Incomplete(ValueError):
    """Expected lack of evidence. A failed implementation must still stop the run."""

    def __init__(self, reason, **evidence):
        super().__init__(reason)
        self.evidence = evidence


def _extent(xy):
    return (xy-xy.min(0))/np.maximum(np.ptp(xy, axis=0), 1.e-6)


def _walls_uv(vertices, boundary, rows):
    """Walk each outer or courtyard ring in order. Separate UV seams only."""
    a, b = boundary.T
    next_edge = dict(zip(a, range(len(a))))
    if len(next_edge) != len(a) or set(a) != set(b):
        raise Incomplete('branched eaves')
    order = []
    for vertex in a:
        if vertex not in next_edge:
            continue
        while vertex in next_edge:
            i = next_edge.pop(vertex)
            order.append(i)
            vertex = b[i]
        order.append(-1)
    # A short gutter between successive closed loops prevents color bleed.
    length = np.linalg.norm(vertices[a, :2]-vertices[b, :2], axis=1)
    spans = np.where(np.array(order) < 0, .35, length[order])
    u = np.cumsum(np.r_[0., spans])/spans.sum()
    pairs = np.empty((len(a), 2), int)
    for i, index in enumerate(order):
        if index >= 0:
            pairs[index] = [i, i+1]
    wall = np.empty((len(u)-1, rows+1, 2))
    wall[:, :, 0] = .005+.99*u[:-1, None]
    wall[:, :, 1] = np.linspace(.59, .005, rows+1)
    # Points on adjacent charts have distinct UVs but identical XYZ.
    corners = np.empty(len(u)-1, int)
    corners[pairs[:, 0]], corners[pairs[:, 1]] = a, b
    perimeter, inv = np.unique(corners, return_inverse=True)
    wall_ids = len(vertices)+inv[None, :]+np.arange(rows)[:, None]*len(perimeter)
    ids = np.vstack((corners, wall_ids))
    grid = np.arange(ids.size).reshape(ids.shape)
    x, y = grid[:-1, pairs].reshape(-1, 2).T
    z, w = grid[1:, pairs].reshape(-1, 2).T
    faces = np.vstack((np.c_[x, z, w], np.c_[x, w, y]))
    return ids.ravel(), faces, wall.transpose(1, 0, 2).reshape(-1, 2)


def house(points, ground, step, budget, *, roof=None, reference=None):
    """Learn elevation and wall depth from returns, then close the shell at grade.

    A supplied roof surface skips triangulation. Reference returns set the facade mask.
    """
    for attempt in range(4):
        field, mlp = SurfaceField(), FacadeFilter()
        result = building_shell(points, ground, step, guided=True, budget=budget, clean=True,
                                refinement=mlp, field=field, surface=roof)
        if result is None or not result[2]['inferred_walls']:
            raise Incomplete('no reliable roof and wall base')
        v, f, stats = result
        if stats['roof_sections'] != 1:
            raise Incomplete('disconnected roof sections', roof_sections=stats['roof_sections'])
        count = len(f)+stats['roof_triangles']
        if count <= budget or roof is not None:
            break
        step *= max(1.25, np.sqrt(count/budget)*1.12)
    else:
        raise Incomplete('solid exceeds triangle budget', triangles=int(count), triangle_budget=budget)
    n = stats['roof_vertices']
    top = v[:n]
    roof_faces = f[:stats['roof_triangles']]
    boundary = _perimeter(roof_faces)
    perimeter = np.unique(boundary)
    if len(perimeter) != len(boundary):
        raise Incomplete('open roof junction')
    ids, walls, side_uv = _walls_uv(top, boundary, stats['wall_rows'])
    # The floor uses exactly the final ring positions. Its winding faces down.
    floor = top.copy()
    foot = v[-len(perimeter):]
    floor[:, 2] = foot[cKDTree(foot[:, :2]).query(top[:, :2])[1], 2]
    floor[perimeter] = foot
    xy = _extent(top[:, :2])
    uv = np.vstack((xy*[.88, .39]+[.005, .605], xy*[.09, .09]+[.90, .90], side_uv))
    vertices = np.vstack((top, floor, v[ids]))
    faces = np.vstack((roof_faces, roof_faces[:, ::-1]+n, walls+2*n))
    stats.update(surface_units=field.units, learned_samples=field.observations,
                 neural_wall_samples=mlp.samples, facade_refinement='RBF depth and local MLP',
                 surface_spacing_m=round(float(step), 4), inferred_floor=True,
                 neutral_uv=[.895, .895, 1., 1.])
    return vertices, faces, uv, stats, facade_mask(points if reference is None else reference, top)


def _ring_mesh(rings):
    """Closed loft with one seam, independent cap UVs and outward winding."""
    h, w, _ = rings.shape
    body = np.concatenate((rings, rings[:, :1]), axis=1).reshape(-1, 3)
    v, u = np.mgrid[0:h, 0:w+1]
    uv = np.c_[u.ravel()/w, v.ravel()*.78/(h-1)]
    a = np.arange(len(body)).reshape(h, w+1)[:-1, :-1].ravel()
    b = a+w+1
    faces = [np.c_[a, a+1, b], np.c_[a+1, b+1, b]]
    for i, ring in enumerate((rings[0], rings[-1])):
        cap = np.vstack((ring, ring.mean(0)))
        j = np.arange(w)+len(body)
        tri = np.c_[j, np.roll(j, -1), np.full(w, len(body)+w)]
        faces.append(tri if i else tri[:, ::-1])
        body = np.vstack((body, cap))
        uv = np.vstack((uv, .18*_extent(cap[:, :2])+[.01+.22*i, .81]))
    return body, np.vstack(faces), uv


def _sections(local, z, levels, angle, step, kind, field):
    """Learn a cross section versus elevation for thin, long or top-heavy objects."""
    order = np.argsort(z)
    # Use robust section endpoints as training targets. Sampling by height
    # keeps the pole and the head of a lamp distinct even at different densities.
    window = max(step, .06)
    z_sorted = z[order]
    left = np.searchsorted(z_sorted, levels-window)
    right = np.searchsorted(z_sorted, levels+window)
    used = right-left >= 5
    if used.sum() < 4:
        raise Incomplete('insufficient vertical sections')
    box = np.array([np.percentile(local[order[i:j]], [2, 98], axis=0)
                    for i, j in zip(left[used], right[used])])
    x = np.c_[levels, np.zeros_like(levels)]
    # Clamp extrapolation to the first and last observations.
    query = np.clip(x, x[used].min(0), x[used].max(0))
    predicted = np.column_stack([field.fit(x[used], y, query, window*1.35)
                                 for y in box.reshape(len(box), 4).T]).reshape(-1, 2, 2)
    predicted = np.clip(predicted, box.min(0), box.max(0))
    center = predicted.mean(axis=1)
    radii = np.maximum(.023, .5*(predicted[:, 1]-predicted[:, 0]))
    direction = np.c_[np.cos(angle), np.sin(angle)]
    square = direction/np.max(abs(direction), axis=1, keepdims=True)
    if kind == 'fence':
        # The two ends must not zigzag with missing endpoint returns.
        center[:, 1] = np.median(center[:, 1])
        radii[:, 1] = np.percentile(radii[:, 1], 95)
    if kind in ('pole', 'sign', 'street_lamp'):
        round_section = np.max(radii, axis=1) < .175
        radii[round_section] = np.mean(radii[round_section], axis=1, keepdims=True)
    else:
        round_section = np.zeros(len(levels), bool)
    profile = np.where(round_section[:, None, None], direction, square)
    return (center[:, None]+profile*radii[:, None]).reshape(-1, 2)


def radial_object(points, kind, grade, step, budget):
    """Grow plants from leaf clumps. Loft other objects in their principal frame."""
    if kind in ('tree', 'shrub'):
        from city_plants import plant
        return plant(points, kind, grade, budget)
    center = np.median(points[:, :2], axis=0)
    height = np.percentile(points[:, 2], 99.8)-grade
    if height < .45:
        raise Incomplete('insufficient height')
    xy = points[:, :2]-center
    axes = np.linalg.eigh(np.cov(xy.T))[1]
    if np.linalg.det(axes) < 0:
        axes[:, 0] *= -1
    local = xy @ axes
    z = points[:, 2]-grade
    radii = np.maximum(.045, np.percentile(abs(local), 97, axis=0))
    scale = np.clip(np.mean(radii), .12, 3.)
    columns = 8*int(np.clip(np.ceil(2*np.pi*scale/(8*step)), 4, 22))
    rows = min(budget//(2*columns), int(np.clip(np.ceil(height/step), 18, 220)))
    if rows < 6:
        raise Incomplete('insufficient surface budget')
    angle = np.linspace(-np.pi, np.pi, columns, endpoint=False)
    levels = np.linspace(-.08, height, rows)
    h = np.repeat(levels, columns)
    field = SurfaceField()
    profile = _sections(local, z, levels, angle, step, kind, field)
    vertices = np.c_[center+profile @ axes.T, grade+h]
    v, f, uv = _ring_mesh(vertices.reshape(rows, columns, 3))
    stats = dict(surface_units=field.units, learned_samples=len(points),
                 inferred_base=True, inferred_unseen_sides=True)
    return v, f, uv, stats, None


def terrain(points, road, key, tile_size, voxel, budget, structures=None, fill=None):
    """One bounded grid per tile. The same vertices meet along road/ground edges.

    fill gives inferred heights for gaps. Those faces are marked and cannot support an object.
    """
    from ground_fill import MAX_STEP
    from city_quality import components

    cells = min(int(np.sqrt(budget/2)), int(np.ceil(tile_size/max(.13, 2*voxel))))
    if cells < 2:
        return
    step = tile_size/cells
    grid = np.indices((cells+1, cells+1)).reshape(2, -1).T
    xy = tile_size*np.asarray(key)+grid*step
    tree = cKDTree(points[:, :2])
    d, near = tree.query(xy, k=5)
    valid = (d[:, 0] <= max(.5, step*1.6)) & (d[:, -1] < max(.9, step*2))
    # Aerial scans often have a narrow blind strip along a facade. Extend
    # only stable neighboring ground towards the structure, never across an
    # unobserved courtyard or street. The contact test remains mandatory.
    apron = np.zeros(len(valid), bool)
    if structures is not None and len(structures) >= 75:
        edge = np.flatnonzero(~valid & (d[:, -1] < 2.4) &
                              (np.ptp(points[near, 2], axis=1) < .20))
        close, index = cKDTree(structures[:, :2]).query(xy[edge], k=4)
        tall = structures[index, 2].max(axis=1)-points[near[edge, 0], 2] > 2
        apron[edge[tall & (close[:, -1] < 2.3)]] = True
    if not valid.any():
        return
    field = SurfaceField()
    z = np.median(points[near, 2], axis=1)
    estimate = field.fit(points[:, :2], points[:, 2], xy[valid], max(.24, step*1.5))
    # Without close returns the fit leans towards the median of its own tile,
    # which would open a crack to the next tile. Keep the local height there.
    close = d[valid, 0] <= .75*step
    z[valid] += np.where(close, np.clip(estimate-z[valid], -.09, .09), 0)
    valid |= apron
    inferred = np.zeros(len(xy), bool)
    if fill is not None:
        gap = np.flatnonzero(~valid)
        height = fill(xy[gap])
        found = np.isfinite(height)
        z[gap[found]] = height[found]
        inferred[gap[found]] = True
    v = np.c_[xy, z]
    a = np.arange(len(xy)).reshape(cells+1, cells+1)[:-1, :-1].ravel()
    b = a+cells+1
    faces = np.vstack((np.c_[a, b, b+1], np.c_[a, b+1, a+1]))
    rise = np.ptp(z[faces], axis=1)
    measured = valid[faces].all(axis=1) & (rise < max(.28, step))
    keep = measured
    if fill is not None:
        keep = measured | ((valid | inferred)[faces].all(axis=1) & (rise < max(MAX_STEP, step)))
    faces, measured = faces[keep], measured[keep]
    street = road[near[faces, 0]].sum(axis=1) >= 2
    for kind, selected in [('road', street), ('ground', ~street)]:
        f, known = faces[selected], measured[selected]
        if not len(f):
            continue
        _, ix = components(f)
        groups = np.bincount(ix)
        for segment in np.flatnonzero(groups >= max(12, 3./step**2)):
            if not known[ix == segment].any():
                continue
            used, inv = np.unique(f[ix == segment], return_inverse=True)
            support = np.unique(near[used])
            stats = dict(inferred_apron_vertices=int(apron[used].sum()),
                         surface_units=field.units, learned_samples=field.observations,
                         inferred_ground_m2=round(float((~known[ix == segment]).sum()*step**2/2), 2),
                         measured_faces=known[ix == segment], surface_spacing_m=round(step, 4))
            yield kind, v[used], inv.reshape(-1, 3), _extent(xy[used]), stats, support
