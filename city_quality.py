"""Fail closed on ambiguous, detached, open or unsupported reconstruction candidates."""
from functools import lru_cache

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from city_models import Incomplete


def components(faces, *, solid=False):
    """Face connectivity across shared edges. A shared point alone is insufficient."""
    edges = np.concatenate((faces[:, :2], faces[:, 1:], faces[:, [2, 0]])).astype(np.int64)
    lo, hi = np.minimum(*edges.T), np.maximum(*edges.T)
    if np.any(lo == hi):
        raise Incomplete('collapsed edge')
    code = lo*(hi.max()+1)+hi
    order = np.argsort(code)
    paired = code[order[1:]] == code[order[:-1]]
    if np.any(paired[1:] & paired[:-1]):
        raise Incomplete('non-manifold edge')
    if solid and 2*np.count_nonzero(paired) != len(edges):
        raise Incomplete('open solid')
    a, b = order[:-1][paired], order[1:][paired]
    if np.any(edges[a, 0] == edges[b, 0]):
        raise Incomplete('inconsistent winding')
    n = len(faces)
    if solid:
        # The corners incident on a manifold vertex form a single fan.
        # Pair each outgoing edge's start with the reverse edge's end.
        start = np.r_[a, b]
        end = (np.r_[b, a]+n) % (3*n)
        ring = coo_matrix((np.ones(len(start), bool), (start, end)), shape=(3*n, 3*n))
        fans = connected_components(ring, directed=False, return_labels=False)
        if fans != np.count_nonzero(np.bincount(faces.ravel())):
            raise Incomplete('pinched vertex')
    graph = coo_matrix((np.ones(len(a), bool), (a % n, b % n)), shape=(n, n))
    return connected_components(graph, directed=False)


def check_mesh(vertices, faces, uv, *, solid):
    """Inspect the exact float32 vertices sent to the exporter, welding UV seams."""
    if (len(faces) < 4 or len(vertices) != len(uv) or faces.min() < 0 or faces.max() >= len(vertices)
            or not np.isfinite(vertices).all() or not np.isfinite(uv).all()):
        raise Incomplete('invalid mesh data')
    if not np.bincount(faces.ravel(), minlength=len(vertices)).all():
        raise Incomplete('loose vertex')
    unique, ix = np.unique(vertices, axis=0, return_inverse=True)
    welded = ix.ravel()[faces]
    count, _ = components(welded, solid=solid)
    if count != 1:
        raise Incomplete('detached faces', components=int(count))
    a, b, c = np.moveaxis((unique.astype(float)-unique.mean(0))[welded], 1, 0)
    normals = np.cross(b-a, c-a)
    if (np.linalg.norm(normals, axis=1) < 1.e-10).any():
        raise Incomplete('degenerate triangles')
    if solid and (a*normals).sum()/6 < .001:
        raise Incomplete('invalid solid volume')
    if not solid and np.any(normals[:, 2] <= 0):
        raise Incomplete('overturned ground')
    return unique, welded


def scan_support(points, vertices, kind, voxel, minimum, *, faces=None):
    """Check the input returns against the predicted surface, including high details."""
    distance = cKDTree(vertices).query(points)[0]
    tolerance = max(3*voxel, .27 if kind == 'building' else .18)
    if kind in ('tree', 'shrub'):
        # Multiple returns penetrate the foliage.
        tolerance = max(tolerance, .24*np.ptp(points[:, :2], axis=0).max())
    hits = distance <= tolerance
    if kind == 'building' and faces is not None and not hits.all():
        # A point can land on a long triangle far from all three corners.
        # Test closest points on nearby triangles before rejecting sparse walls.
        from trimesh.triangles import closest_point
        centers = cKDTree(vertices[faces].mean(axis=1))
        missed = np.flatnonzero(~hits)
        k = min(len(faces), 8)
        for start in range(0, len(missed), 4096):
            ids = missed[start:start+4096]
            near = centers.query(points[ids], k=k)[1]
            tri = vertices[faces[near.ravel()]]
            q = np.repeat(points[ids], k, axis=0)
            dist = np.linalg.norm(q-closest_point(tri, q), axis=1)
            hits[ids] = dist.reshape(-1, k).min(axis=1) <= tolerance
    score = float(np.mean(hits))
    if score < minimum:
        raise Incomplete('insufficient scan support', scan_support=round(score, 4), minimum=minimum)
    return round(score, 4)


def _intersects(start, end, triangles):
    """Vectorized segment/triangle test. Proximity alone cannot establish contact."""
    p, q, r = np.moveaxis(triangles.astype(float), 1, 0)
    edge1, edge2 = q-p, r-p
    direction = end-start
    h = np.cross(direction, edge2)
    det = (h*edge1).sum(axis=1)
    valid = abs(det) > 1.e-12
    det[~valid] = 1.
    s = start-p
    u = (s*h).sum(axis=1)/det
    k = np.cross(s, edge1)
    v = (direction*k).sum(axis=1)/det
    t = (edge2*k).sum(axis=1)/det
    return valid & (u >= 0) & (v >= 0) & (u+v <= 1.) & (t >= 0) & (t <= 1.)


class GroundIndex:
    """Only accepted terrain triangles can support an object. Bound the tile cache."""

    def __init__(self, folder):
        self.by_tile = {}

        @lru_cache(maxsize=4)
        def load(name):
            with np.load(folder/(name+'.npz')) as data:
                faces = data['faces']
                if 'measured' in data:
                    faces = faces[data['measured']]
                tri = data['verts'][faces]
            return tri, cKDTree(tri[:, :, :2].mean(axis=1))

        self.load = load

    def add(self, name, key, vertices):
        item = name, vertices.min(0), vertices.max(0)
        self.by_tile.setdefault(tuple(key), []).append(item)

    def contact(self, keys, vertices, faces):
        low, high = vertices.min(0), vertices.max(0)
        edges = np.concatenate((faces[:, :2], faces[:, 1:], faces[:, [2, 0]]))
        edges = edges[edges[:, 0] < edges[:, 1]]
        a, b = vertices[edges].transpose(1, 0, 2)
        for key in keys:
            for name, lo, hi in self.by_tile.get(tuple(key), ()):
                if (high < lo).any() or (low > hi).any():
                    continue
                candidate = ((np.maximum(a, b) >= lo) & (np.minimum(a, b) <= hi)).all(axis=1)
                ids = np.flatnonzero(candidate)
                if not len(ids):
                    continue
                tri, tree = self.load(name)
                for start in range(0, len(ids), 4096):
                    ix = ids[start:start+4096]
                    xy = .5*(a[ix, :2]+b[ix, :2])
                    _, near = tree.query(xy, k=min(len(tri), 12))
                    near = near.reshape(len(ix), -1)
                    i = np.repeat(ix, near.shape[1])
                    if _intersects(a[i], b[i], tri[near.ravel()]).any():
                        return name
        raise Incomplete('no intersection with accepted ground')
