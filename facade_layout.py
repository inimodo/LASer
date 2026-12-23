"""Plan plausible windows on walls that the scan did not see.

Only the layout is stored with the mesh. The windows are a repeating material, so
the measured shape does not change. Everything here is inferred, never measured.
"""
import numpy as np
from scipy.spatial import cKDTree

from buildings import _perimeter
from facades import _runs

# Material, storey height and window spacing in metres.
CLASSIC = 'windows_classic', 3.6, 2.9
MODERN = 'windows_modern', 3.3, 3.4
REPEAT = 4        # storeys and bays in one texture
SEEN = .35        # share of square metres with returns that keeps a wall as scanned
RESERVE = .92    # share of the triangle budget left to the measured shape
MAX_LEVELS = 12   # horizontal cuts per building


def _snap(values, reach, pick):
    """Let walls of similar height share one level."""
    result = values.copy()
    order = np.argsort(values)
    groups = np.split(order, np.flatnonzero(np.diff(values[order]) > reach)+1)
    for ids in groups:
        if np.ptp(values[ids]) < 3*reach:
            result[ids] = pick(values[ids])
    return result


def plan(vertices, faces, stats, points):
    """Return the style and one row per wall.

    A row holds start x, y, direction x, y, width, bottom, top, bays, storeys and the
    cells left blank because the scan shows a ledge, balcony or recess there.
    """
    n = stats['roof_vertices']
    if stats['roof_area_m2'] < 30:
        return None
    top = vertices[:n]
    boundary = _perimeter(faces[:stats['roof_triangles']])
    perimeter, ids = np.unique(boundary.ravel(), return_inverse=True)
    if len(perimeter) != len(boundary):
        return None
    rim, foot = top[perimeter], vertices[perimeter+n, 2]
    height = np.median(rim[:, 2]-foot)
    tri = top[faces[:stats['roof_triangles']]]
    normal = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    level = np.abs(normal[:, 2])/np.maximum(np.linalg.norm(normal, axis=1), 1.e-12)
    flat = np.average(level > .978, weights=normal[:, 2].clip(1.e-9)) > .6
    style, storey, spacing = MODERN if flat else CLASSIC
    if height < 2.6 or (height < 3.2 and stats['roof_area_m2'] < 60):
        return None  # garages and sheds
    tree = cKDTree(points[:, :2]) if len(points) else None
    rows = []
    for ring, _, _ in _runs(rim[:, :2], ids.reshape(-1, 2), .28, np.zeros(len(rim), int)):
        start, end = rim[ring[0], :2], rim[ring[-1], :2]
        width = np.linalg.norm(end-start)
        bottom, high = foot[ring].max()+.1, np.percentile(rim[ring, 2], 5)-.2
        if width < 2.6 or high-bottom < 2.3:
            continue
        axis = (end-start)/width
        if tree is not None:
            near = points[tree.query_ball_point((start+end)/2, width/2+1)]
            s, away = (near[:, :2]-start) @ axis, (near[:, :2]-start) @ [axis[1], -axis[0]]
            on = (abs(away) < .8) & (s > 0) & (s < width) & (near[:, 2] > bottom) & (near[:, 2] < high)
            cells = np.unique(np.floor(np.c_[s, near[:, 2]-bottom][on]).astype(int), axis=0)
            if len(cells) > SEEN*np.ceil(width)*np.ceil(high-bottom):
                continue
        rows.append([*start, *axis, width, bottom, high])
    if not rows:
        return None
    rows = np.array(rows)
    rows[:, 5] = _snap(rows[:, 5], .4, np.max)
    rows[:, 6] = _snap(rows[:, 6], .4, np.min)
    walls = vertices[faces[2*stats['roof_triangles']:]]
    middle = walls.mean(axis=1)
    normal = np.cross(walls[:, 1]-walls[:, 0], walls[:, 2]-walls[:, 0])/2
    # Prefer the largest walls when a complex building needs too many cuts.
    kept, levels = [], set()
    for row in rows[np.argsort(-rows[:, 4]*(rows[:, 6]-rows[:, 5]), kind='stable')]:
        both = levels | {round(float(row[5]), 3), round(float(row[6]), 3)}
        clear = row[6]-row[5]
        if len(both) > MAX_LEVELS or clear < 2.2:
            continue
        levels = both
        bays, storeys = max(1, int(row[4]/spacing+.35)), max(1, round(clear/storey))
        blank = _relief(middle, normal, row, bays, storeys)
        kept.append([*np.round(row, 3).tolist(), bays, storeys, blank])
    return dict(style=style, walls=kept) if kept else None


def _relief(middle, normal, row, bays, storeys):
    """Cells where the finished wall leaves its plane. Measured shape goes before invented windows.

    normal has the length of the face area in m2. Only faces turned like the wall count,
    because other walls of the building can meet it at any angle.
    """
    start, axis, width, bottom, top = row[:2], row[2:4], *row[4:7]
    out = np.array([axis[1], -axis[0]])
    s, away, facing = (middle[:, :2]-start) @ axis, (middle[:, :2]-start) @ out, normal[:, :2] @ out
    on = ((abs(away) > .1) & (abs(away) < 1.7) & (s > 0) & (s < width) & (middle[:, 2] > bottom)
          & (middle[:, 2] < top) & (facing > .7*np.linalg.norm(normal, axis=1)))
    cell = (s[on]/width*bays).astype(int)+((middle[on, 2]-bottom)/(top-bottom)*storeys).astype(int)*bays
    return np.flatnonzero(np.bincount(cell, facing[on], bays*storeys) > .4).tolist()


def cut(vertices, faces, uv, levels):
    """Split every triangle at the given heights. Shared edges get identical new points."""
    v, f, uv = np.asarray(vertices, float), np.asarray(faces), np.asarray(uv, float)
    for level in sorted(levels):
        side = v[:, 2]-level
        side = np.where(abs(side) < 2.e-3, 0., side)
        sign = np.sign(side[f])
        crossing = (sign.min(axis=1) < 0) & (sign.max(axis=1) > 0)
        if not crossing.any():
            continue
        tri, signs = f[crossing], sign[crossing]
        # Start each triangle at the corner on the plane, or else at the lone corner.
        touching = (signs == 0).any(axis=1)
        lone = signs == -np.sign(signs.sum(axis=1))[:, None]
        first = np.where(touching, (signs == 0).argmax(axis=1), lone.argmax(axis=1))
        tri = np.take_along_axis(tri, (first[:, None]+np.arange(3)) % 3, axis=1)
        a, b, c = tri.T
        edges = np.vstack((np.c_[b, c][touching], np.c_[a, b][~touching], np.c_[a, c][~touching]))
        # Order the ends by position, because charts repeat the same edge with other indices.
        p, q = v[edges[:, 0]], v[edges[:, 1]]
        swap = (p[:, 0] > q[:, 0]) | ((p[:, 0] == q[:, 0]) & ((p[:, 1] > q[:, 1])
                | ((p[:, 1] == q[:, 1]) & (p[:, 2] > q[:, 2]))))
        edges[swap] = edges[swap, ::-1]
        unique, at = np.unique(edges, axis=0, return_inverse=True)
        at = at.ravel()+len(v)
        i, j = unique.T
        share = (side[i]/(side[i]-side[j]))[:, None]
        point = v[i]+share*(v[j]-v[i])
        point[:, 2] = level
        v, uv = np.vstack((v, point)), np.vstack((uv, uv[i]+share*(uv[j]-uv[i])))
        k, m = touching.sum(), (~touching).sum()
        d = at[:k]
        e, g = at[k:k+m], at[k+m:]
        a0, b0, c0 = tri[touching].T
        a1, b1, c1 = tri[~touching].T
        f = np.vstack((f[~crossing], np.c_[a0, b0, d], np.c_[a0, d, c0],
                       np.c_[a1, e, g], np.c_[e, b1, c1], np.c_[e, c1, g]))
    return v, f, uv


def add_windows(model, points, budget):
    """Cut the walls at the planned storeys and record the layout. Keep the model if that fails."""
    from city_models import Incomplete
    from city_quality import check_mesh

    v, f, uv, stats, facade = model
    layout = plan(v, f, stats, points[facade])
    if layout is None:
        return model
    walls = layout['walls']  # largest first
    while walls:
        vertices, faces, coords = cut(v, f, uv, {level for row in walls for level in row[5:7]})
        if len(faces) <= budget:
            break
        walls = walls[:int(.7*len(walls))]
    else:
        return model
    layout['walls'] = walls
    try:
        check_mesh(vertices.astype(np.float32), faces, coords.astype(np.float32), solid=True)
    except Incomplete:
        return model
    windows = sum(row[7]*row[8]-len(row[9]) for row in layout['walls'])
    return vertices, faces, coords, stats | dict(facade_layout=layout, inferred_windows=int(windows)), facade


def locate(layout, middle, normal):
    """Return the wall row of each face center, or -1. Faces must lie on the planned plane."""
    found = np.full(len(middle), -1)
    for i, (x, y, dx, dy, width, bottom, top, bays, storeys, blank) in enumerate(layout['walls']):
        delta = middle[:, :2]-[x, y]
        s, away = delta @ [dx, dy], delta @ [dy, -dx]
        facing = normal[:, :2] @ [dy, -dx]
        on = np.flatnonzero((abs(away) < .5) & (s > 0) & (s < width) & (facing > .85)
                            & (middle[:, 2] > bottom) & (middle[:, 2] < top))
        cell = (s[on]/width*bays).astype(int)+((middle[on, 2]-bottom)/(top-bottom)*storeys).astype(int)*bays
        found[on[~np.isin(cell, blank)]] = i
    return found


def coordinates(layout, wall, corners):
    """Fit whole bays and storeys to each wall. Neighbors start at different texture cells."""
    row = np.array([w[:9] for w in layout['walls']], float)[wall]
    s = ((corners[:, :, :2]-row[:, None, :2])*row[:, None, 2:4]).sum(axis=2)
    u = s/row[:, None, 4]*row[:, None, 7]
    v = (corners[:, :, 2]-row[:, None, 5])/(row[:, None, 6]-row[:, None, 5])*row[:, None, 8]
    shift = np.c_[wall % REPEAT, wall//REPEAT % REPEAT]
    return (np.stack((u, v), axis=2)+shift[:, None])/REPEAT
