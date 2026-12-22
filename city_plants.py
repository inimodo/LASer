"""Grow one closed plant from measured returns: a stem, limbs and leaf clumps.

Clumps sit on scan returns. The stem, limbs, leaf tufts and the unseen underside
of a crown are inferred. A tetrahedral isosurface keeps the plant one solid.
"""
from itertools import permutations

import numpy as np
from scipy import ndimage as nd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

LEAF = np.array([.25, .34, .14])
BARK = np.array([.29, .23, .17])


def isosurface(values, axes):
    """Closed surface of values > 0 on a rectilinear grid, by marching tetrahedra."""
    shape = np.array(values.shape)
    values = np.where(abs(values) < 1.e-5, -1.e-5, values).ravel()
    strides = np.array([shape[1]*shape[2], shape[2], 1])
    cube = np.arange(values.size).reshape(shape)[:-1, :-1, :-1].ravel()
    corners = np.array([(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]) @ strides
    count = (values[cube[:, None]+corners] > 0).sum(axis=1)
    cube = cube[(count > 0) & (count < 8)]
    tets = np.array([np.r_[0, np.cumsum(strides[list(p)])] for p in permutations(range(3))])
    tets = (cube[:, None, None]+tets).reshape(-1, 4)
    inside = values[tets] > 0
    count = inside.sum(axis=1)
    # Sort inside corners first. Every crossing edge joins an inside and an outside corner.
    tets = np.take_along_axis(tets, np.argsort(~inside, axis=1, kind='stable'), axis=1)
    one, two, three = (tets[count == n] for n in (1, 2, 3))
    edges = [one[:, [[0, 1], [0, 2], [0, 3]]], three[:, [[0, 3], [1, 3], [2, 3]]],
             two[:, [[0, 2], [0, 3], [1, 3]]], two[:, [[0, 2], [1, 3], [1, 2]]]]
    edges = np.concatenate(edges)
    inner = np.concatenate((one[:, [0]*3], three[:, :3], two[:, [0, 1, 0]], two[:, [0, 1, 1]]))
    keys, faces = np.unique(edges.reshape(-1, 2) @ [values.size, 1], return_inverse=True)
    a, b = keys//values.size, keys % values.size

    def position(ids):
        return np.column_stack([axis[i] for axis, i in zip(axes, np.unravel_index(ids, shape))])

    t = np.clip(values[a]/(values[a]-values[b]), .1, .9)[:, None]
    vertices = position(a)*(1-t)+position(b)*t
    faces = faces.reshape(-1, 3)
    p, q, r = np.moveaxis(vertices[faces], 1, 0)
    outward = (p+q+r)/3-position(inner.ravel()).reshape(-1, 3, 3).mean(axis=1)
    flip = (np.cross(q-p, r-p)*outward).sum(axis=1) < 0
    faces[flip] = faces[flip][:, ::-1]
    return vertices, faces


def _clumps(points, spacing):
    cells, ix = np.unique(np.floor(points/spacing).astype(np.int64), axis=0, return_inverse=True)
    ix = ix.ravel()
    count = np.bincount(ix)
    return np.column_stack([np.bincount(ix, v)/count for v in points.T])


def _underside(clumps, stem, bottom, spacing, rng):
    """Close a crown that the aircraft only saw from above. Skip measured regions."""
    offset = clumps[:, :2]-stem
    angle = np.arctan2(offset[:, 1], offset[:, 0])
    radius = np.linalg.norm(offset, axis=1)
    added = []
    for a in np.arange(-np.pi, np.pi, np.pi/6):
        sector = abs((angle-a+np.pi) % (2*np.pi)-np.pi) < .4
        if sector.sum() < 3:
            continue
        reach = np.percentile(radius[sector], 85)
        rim = np.median(clumps[sector & (radius >= .7*reach), 2])
        for f in np.arange(.15, 1., spacing/max(rim-bottom, spacing)):
            r = reach*np.sqrt(1-f*f)*rng.uniform(.65, .95)
            b = a+rng.uniform(-.25, .25)
            added.append([stem[0]+r*np.cos(b), stem[1]+r*np.sin(b), rim-f*(rim-bottom)])
    if not added:
        return np.empty((0, 3))
    added = np.array(added)
    return added[cKDTree(clumps).query(added)[0] > .8*spacing]


def _tube(start, end, first, last):
    n = max(2, int(np.ceil(np.linalg.norm(end-start)/(.45*min(first, last)))))
    t = np.linspace(0, 1, n)[:, None]
    return np.c_[start+(end-start)*t, first+(last-first)*t]


def _field(query, spheres, k):
    d, ix = cKDTree(spheres[:, :3]).query(query, k=min(k, len(spheres)))
    if d.ndim == 1:
        d, ix = d[:, None], ix[:, None]
    return (spheres[ix, 3]-d).max(axis=1)


def _triangle_uv(n):
    """Give every triangle its own texels, two per square."""
    columns = int(np.ceil(np.sqrt(np.ceil(n/2))))
    i = np.arange(n)
    corner = np.c_[(i//2) % columns, (i//2)//columns]
    low = np.array([[.08, .08], [.80, .08], [.08, .80]])
    uv = np.where((i % 2 == 0)[:, None, None], low, 1-low)
    return ((corner[:, None]+uv)/columns).reshape(-1, 2), columns


def plant(points, kind, grade, budget):
    """Return the same tuple as radial_object. All measured positions stay in place."""
    from city_models import Incomplete
    points = points.astype(float)
    top = np.percentile(points[:, 2], 99.8)
    height = top-grade
    if height < .45:
        raise Incomplete('insufficient height')
    tree = kind == 'tree'
    points = points[(points[:, 2] < top+.5) & (points[:, 2] > grade-.2)]
    size = max(np.ptp(np.percentile(points[:, :2], [2, 98], axis=0), axis=0).max(), .4)
    extent = max(size, height)
    spacing = np.clip(extent*(.075 if tree else .11), .22, 1.1)
    rng = np.random.default_rng(int(abs(points[:, :2].sum())) % 2**32)
    stem = np.median(points[:, :2], axis=0)
    crown = points
    if tree:
        # Returns on the trunk should not become leaves.
        away = np.linalg.norm(points[:, :2]-stem, axis=1) > max(.35, .05*size)
        crown = points[(points[:, 2] > grade+.4*height) | (away & (points[:, 2] > grade+.12*height))]
        if len(crown) < 12:
            raise Incomplete('insufficient crown')
    leaves = _clumps(crown, spacing)
    measured = len(leaves)
    if tree:
        bottom = min(np.percentile(crown[:, 2], 8), grade+.42*height)
        bottom = max(bottom, grade+.16*height)
        leaves = np.vstack((leaves, _underside(leaves, stem, bottom, spacing, rng)))
    else:
        # Bushes and hedges have foliage down to the ground.
        plan = np.unique(np.floor(leaves[:, :2]/spacing), axis=0)
        low = np.c_[(plan+.5)*spacing, np.full(len(plan), grade+.25*spacing)]
        leaves = np.vstack((leaves, low[cKDTree(leaves[:, :2]).query(low[:, :2])[0] < .8*spacing]))
        bottom = grade
    leaves = np.c_[leaves, spacing*rng.uniform(.58, .98, len(leaves))]

    limit = np.clip(budget//10, 20000, 48000) if tree else np.clip(budget//24, 10000, 20000)
    cell = np.clip(extent/34, .11, .42)
    trunk = np.clip(.022*height, .07, .42)
    for _ in range(9):
        limb = .9*cell
        fork = max(bottom, grade+.3*height) if tree else grade+.3*height
        peak = np.array([*stem, grade+.8*height])
        wood = [_tube(np.array([*stem, grade-.12]), np.array([*stem, fork]), 1.25*trunk, trunk),
                _tube(np.array([*stem, fork]), peak, max(trunk, limb), limb)]
        # Join each separate leaf group to the stem with one rising limb.
        pairs = cKDTree(leaves[:, :3]).query_pairs(1.5*spacing, output_type='ndarray')
        gap = np.linalg.norm(leaves[pairs[:, 0], :3]-leaves[pairs[:, 1], :3], axis=1)
        pairs = pairs[gap < leaves[pairs, 3].sum(axis=1)-.9*cell]
        graph = coo_matrix((np.ones(len(pairs), bool), pairs.T), shape=(len(leaves),)*2)
        group = connected_components(graph, directed=False)[1]
        for i in range(group.max()+1):
            part = leaves[group == i, :3]
            end = part[np.linalg.norm(part[:, :2]-stem, axis=1).argmin()]
            rise = .6*np.linalg.norm(end[:2]-stem)
            start = np.array([*stem, np.clip(end[2]-rise, min(fork, peak[2]), peak[2])])
            wood.append(_tube(start, end, limb, limb))
        wood = np.vstack(wood)
        spheres = np.vstack((leaves, wood))
        lo = (spheres[:, :3]-spheres[:, 3:]).min(axis=0)-1.5*cell
        hi = (spheres[:, :3]+spheres[:, 3:]).max(axis=0)+1.5*cell
        axes = []
        for i in range(3):
            axis = np.arange(lo[i], hi[i]+cell, cell)
            if i < 2 and tree:
                # A slim trunk needs finer planes without refining the whole crown.
                fine = stem[i]+trunk*np.array([-1.7, -.6, .6, 1.7])
                axis = np.r_[axis[(axis < fine[0]-.25*cell) | (axis > fine[-1]+.25*cell)], fine]
            axes.append(np.sort(axis))
        grid = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 3)
        foliage = _field(grid, leaves, 8)
        # Break up the round clumps at the scale of small twigs.
        ripple = np.sin(grid @ np.array([[5.1, 2.3, 1.7], [-2.9, 4.7, 2.1], [1.3, -2.2, 5.3]])/(2.2*spacing))
        foliage += .13*spacing*ripple.sum(axis=1)
        shape = [len(a) for a in axes]
        # Fill the hidden interior. Spend triangles on the visible outline.
        reach = max(1, int(round(.8*spacing/cell)))
        solid = np.pad((foliage > 0).reshape(shape), reach+1)
        solid = nd.binary_closing(solid, iterations=reach)
        solid = nd.binary_erosion(nd.binary_fill_holes(solid), iterations=max(1, reach-1))
        solid = solid[(slice(reach+1, -reach-1),)*3]
        foliage[solid.ravel()] = np.maximum(foliage[solid.ravel()], .3*cell)
        values = np.maximum(foliage, _field(grid, wood, 12)).reshape(shape)
        for i in range(3):
            end = np.moveaxis(values, i, 0)
            end[[0, -1]] = np.minimum(end[[0, -1]], -.01)
        v, f = isosurface(values, axes)
        if 2.8*len(f) <= limit:
            break
        cell *= max(1.12, np.sqrt(2.8*len(f)/limit))
    else:
        raise Incomplete('solid exceeds triangle budget', triangles=int(3*len(f)), triangle_budget=int(limit))
    edges = np.concatenate((f[:, :2], f[:, 1:]))
    part = connected_components(coo_matrix((np.ones(len(edges), bool), edges.T), shape=(len(v),)*2),
                                directed=False)[1]
    keep = part == np.bincount(part).argmax()
    f = f[keep[f].all(axis=1)]
    # Raise a small tuft on every leaf triangle. This cannot open the surface.
    p, q, r = np.moveaxis(v[f], 1, 0)
    normal = np.cross(q-p, r-p)
    twice = np.linalg.norm(normal, axis=1)
    if (twice < 1.e-9).any():
        raise Incomplete('degenerate triangles')
    center = (p+q+r)/3
    leafy = twice > .02*cell**2
    if tree:
        leafy &= (_field(center, leaves, 6) > _field(center, wood, 8)-.05*cell) & (center[:, 2] > bottom-1.4*spacing)
    length = np.sqrt(twice)*rng.uniform(.25, .85, len(f))
    tip = center+normal/twice[:, None]*length[:, None]
    # Leaves droop slightly and never share one direction.
    tip += rng.normal(0, .16, tip.shape)*np.sqrt(twice)[:, None]-[0, 0, .05]*length[:, None]
    p, q, r, tip = (x[leafy] for x in (p, q, r, tip))
    soup = np.concatenate((v[f[~leafy]], np.stack((p, q, tip), 1), np.stack((q, r, tip), 1),
                           np.stack((r, p, tip), 1)))
    uv, columns = _triangle_uv(len(soup))
    stats = dict(surface_units=len(leaves), learned_samples=len(points), leaf_clumps=len(leaves),
                 measured_clumps=measured, inferred_base=True, inferred_unseen_sides=True,
                 atlas_columns=columns, surface_spacing_m=round(float(cell), 3),
                 foliage=dict(stem=stem.tolist(), radius=float(1.9*trunk), crown=float(bottom),
                              low=float(grade), high=float(top)))
    return soup.reshape(-1, 3), np.arange(3*len(soup)).reshape(-1, 3), uv, stats, None


def shade(xyz, colors, colored, foliage, base=None):
    """Fill only texels without imagery or scan color. Use the plant's own measured tone."""
    empty = np.flatnonzero(~colored)
    if base is None:
        base = LEAF
        if colored.sum() > 50:
            base = np.median(colors[colored], axis=0)*.92
    p = xyz[empty].astype(float)
    # Deterministic variation in small patches, with darker lower foliage.
    patch = np.floor(p/.22).astype(np.int64)
    noise = np.sin(patch @ [127.1, 311.7, 74.7])*43758.5453
    noise -= np.floor(noise)
    rise = np.clip((p[:, 2]-foliage['crown'])/max(.1, foliage['high']-foliage['crown']), 0, 1)
    tone = base*((.62+.38*rise)*(.82+.36*noise))[:, None]
    bark = (np.linalg.norm(p[:, :2]-foliage['stem'], axis=1) < foliage['radius']) & (p[:, 2] < foliage['crown'])
    tone[bark] = BARK*(.8+.4*noise[bark, None])
    colors[empty] = np.clip(tone, 0, 1)
    return base, len(empty)
