"""Native CUDA texture rasterization using NVIDIA Warp in the isolated worker."""
import numpy as np
import warp as wp


@wp.func
def barycentric(a: wp.vec2, b: wp.vec2, c: wp.vec2, x: int, y: int):
    e = b-a
    g = c-a
    p = wp.vec2(float(x), float(y))-a
    det = e[0]*g[1] - e[1]*g[0]
    if wp.abs(det) < 1.e-10:
        return wp.vec2(-2., -2.)
    return wp.vec2((p[0]*g[1]-p[1]*g[0])/det, (e[0]*p[1]-e[1]*p[0])/det)


@wp.kernel
def select_faces(faces: wp.array[wp.vec3i], coords: wp.array[wp.vec2],
                 size: int, row_start: int, rows: int, winners: wp.array[int]):
    i, lane = wp.tid()
    f = faces[i]
    a = coords[f[0]]
    b = coords[f[1]]
    c = coords[f[2]]
    x0 = wp.max(0, int(wp.ceil(wp.min(a[0], wp.min(b[0], c[0])))))
    x1 = wp.min(size-1, int(wp.floor(wp.max(a[0], wp.max(b[0], c[0])))))
    y0 = wp.max(row_start, int(wp.ceil(wp.min(a[1], wp.min(b[1], c[1])))))
    y1 = wp.min(row_start+rows-1, int(wp.floor(wp.max(a[1], wp.max(b[1], c[1])))))
    if x0 <= x1 and y0 <= y1:
        width = x1-x0+1
        for j in range(lane, (y1-y0+1)*width, 32):
            x = x0+j%width
            y = y0+j//width
            w = barycentric(a, b, c, x, y)
            if w[0] >= -1.e-6 and w[1] >= -1.e-6 and w[0]+w[1] <= 1.000001:
                # Match the CPU's last-face rule along shared UV edges.
                wp.atomic_max(winners, (y-row_start)*size+x, i+1)


@wp.kernel
def interpolate(verts: wp.array[wp.vec3], faces: wp.array[wp.vec3i],
                coords: wp.array[wp.vec2], size: int, row_start: int, winners: wp.array[int],
                pos: wp.array[wp.vec3], normals: wp.array[wp.vec3]):
    pixel = wp.tid()
    if winners[pixel] > 0:
        f = faces[winners[pixel]-1]
        w = barycentric(coords[f[0]], coords[f[1]], coords[f[2]], pixel%size, row_start+pixel//size)
        a = verts[f[0]]
        b = verts[f[1]]-a
        c = verts[f[2]]-a
        pos[pixel] = a + b*w[0] + c*w[1]
        normals[pixel] = wp.normalize(wp.cross(b, c))


def rasterize(vertices, faces, uvs, size, device, *, row_start=0, rows=None):
    rows = size-row_start if rows is None else rows
    coords = np.asarray(uvs)*[size, -size]+[-.5, size-.5]
    v = wp.array(np.ascontiguousarray(vertices, dtype=np.float32), dtype=wp.vec3, device=device)
    f = wp.array(np.ascontiguousarray(faces, dtype=np.int32), dtype=wp.vec3i, device=device)
    uv = wp.array(np.ascontiguousarray(coords, dtype=np.float32), dtype=wp.vec2, device=device)
    winners = wp.zeros(size*rows, dtype=wp.int32, device=device)
    p = wp.zeros(size*rows, dtype=wp.vec3, device=device)
    n = wp.zeros_like(p)
    wp.launch(select_faces, dim=(len(faces), 32), inputs=[f, uv, size, row_start, rows, winners], device=device)
    wp.launch(interpolate, dim=size*rows, inputs=[v, f, uv, size, row_start, winners, p, n], device=device)
    return (p.numpy().reshape(rows, size, 3), winners.numpy().reshape(rows, size) > 0,
            n.numpy().reshape(rows, size, 3))


@wp.kernel
def nearest_sample(tree: wp.uint64, points: wp.array[wp.vec3], queries: wp.array[wp.vec3],
                   limit: float, indices: wp.array[int]):
    """Expand until the nearest candidate lies inside the searched sphere."""
    i = wp.tid()
    center = queries[i]
    best = float(limit*limit)
    found = int(-1)
    radius = float(0.06)
    # Typical roof and street texels find support on the first or second pass.
    # Limit traversal on very sparse surfaces. The host resolves distant misses.
    for _ in range(4):
        radius = wp.min(radius, limit)
        extent = wp.vec3(radius)
        query = wp.bvh_query_aabb(tree, center-extent, center+extent)
        j = int(0)
        while wp.bvh_query_next(query, j):
            diff = points[j]-center
            dist = wp.dot(diff, diff)
            if dist < best or (dist == best and j < found):
                best = dist
                found = j
        if best <= radius*radius:
            break
        radius *= 3.
    indices[i] = found


class SampleIndex:
    """One spatial index per color source, reused for all atlas bands."""
    def __init__(self, points, device):
        self.device = device
        self.points = wp.array(np.ascontiguousarray(points, dtype=np.float32), dtype=wp.vec3, device=device)
        self.tree = wp.Bvh(self.points, self.points)

    def query(self, xyz, limit):
        queries = wp.array(np.ascontiguousarray(xyz, dtype=np.float32), dtype=wp.vec3, device=self.device)
        result = wp.empty(len(xyz), dtype=wp.int32, device=self.device)
        wp.launch(nearest_sample, dim=len(xyz), inputs=[self.tree.id, self.points, queries, limit, result],
                  device=self.device)
        return result.numpy()
