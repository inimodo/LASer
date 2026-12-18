"""Windowed, CRS-aware orthophoto mosaics. Never project aerial imagery on vertical walls."""
from functools import lru_cache

import numpy as np
from pyproj import CRS, Transformer
from scipy.spatial import cKDTree

from campus_core import cpu_threads
from raster_source import Raster, sources


def top_surface_mask(points, normals, support, tolerance):
    # Compare against a local upper envelope, including other objects over terrain.
    candidates = np.flatnonzero(np.abs(normals[:, 2]) > .65)
    mask = np.zeros(len(points), bool)
    if not len(candidates) or not len(support):
        return mask
    tree = cKDTree(support[:, :2])
    k = min(12, len(support))
    for batch in np.array_split(candidates, max(1, int(np.ceil(len(candidates)/50000)))):
        d, idx = tree.query(points[batch, :2], k=k, workers=cpu_threads())
        if k == 1:
            d, idx = d[:, None], idx[:, None]
        height = np.where(d <= max(tolerance, .5), support[idx, 2], -np.inf).max(1)
        mask[batch] = np.isfinite(height) & (points[batch, 2] >= height-tolerance)
    return mask


def bilinear(data, valid, x, y):
    """Sample pixel centres, renormalizing around masks without filling no-data holes."""
    x = np.clip(x - .5, 0, data.shape[1]-1)
    y = np.clip(y - .5, 0, data.shape[0]-1)
    a, b = x.astype(int), y.astype(int)
    dx, dy = x-a, y-b
    total = np.zeros((len(a), 3), np.float32)
    weights = np.zeros(len(a), np.float32)
    for i, wx in ((0, 1-dx), (1, dx)):
        for j, wy in ((0, 1-dy), (1, dy)):
            u = np.minimum(a+i, data.shape[1]-1)
            v = np.minimum(b+j, data.shape[0]-1)
            w = (wx*wy) * valid[v, u]
            total += data[v, u] * w[:, None]
            weights += w
    return total / np.maximum(weights[:, None], 1e-8), valid[(y+.5).astype(int), (x+.5).astype(int)]


class OrthophotoProjector:
    def __init__(self, path, lidar_crs, bounds=None):
        if not lidar_crs:
            raise ValueError('LAS CRS is missing. Supply the actual source CRS in lidar_crs_override. Do not guess.')
        src = CRS.from_user_input(lidar_crs)
        if not src.is_projected or any(abs(a.unit_conversion_factor - 1) > 1e-6 for a in src.axis_info[:2]):
            raise ValueError('LiDAR coordinates must be projected, metric coordinates.')
        self.groups = {}
        self.used = set()
        self.rasters = []
        self._block = lru_cache(maxsize=8)(self._read_block)
        for files in sources(path):
            tile = Raster.open(*files)
            corners = [tile.transform * (x, y) for x in (0, tile.width) for y in (0, tile.height)]
            left, bottom = np.min(corners, axis=0)
            right, top = np.max(corners, axis=0)
            if tile.crs not in self.groups:
                self.groups[tile.crs] = Transformer.from_crs(src, tile.crs, always_xy=True), []
            transformer, items = self.groups[tile.crs]
            if bounds is not None:
                x0, y0, x1, y1 = transformer.transform_bounds(*bounds, densify_pts=21)
                if x0 > right or y0 > top or x1 < left or y1 < bottom:
                    continue
            items.append((len(self.rasters), left, bottom, right, top))
            self.rasters.append(tile)
        if not self.rasters:
            raise ValueError('No orthophoto overlaps the scan. Verify LAS CRS, the image .prj and world files.')

    def report(self):
        return [dict(file=t.path.name, crs=t.crs.to_string(), georeference=t.georeference,
                     reader='external GDAL' if t.external else 'Rasterio', used=i in self.used)
                for i, t in enumerate(self.rasters)]

    def _read_block(self, index, col, row):
        tile = self.rasters[index]
        # One-pixel halo so interpolation stays continuous at read-window edges.
        x, y = max(0, col*1024-1), max(0, row*1024-1)
        data, valid = tile.read(x, y, min(1026, tile.width-x), min(1026, tile.height-y))
        return x, y, data, valid

    def colors(self, points, normals, support, origin, initial, tolerance):
        result = initial.copy()
        covered = np.zeros(len(points), bool)
        candidate = np.flatnonzero(top_surface_mask(points, normals, support, tolerance))
        for start in range(0, len(candidate), 200000):
            batch = candidate[start:start+200000]
            world = points[batch, :2].astype(np.float64) + origin[:2]
            for transformer, tiles in self.groups.values():
                if not tiles:
                    continue
                xx, yy = transformer.transform(world[:, 0], world[:, 1])
                extent = np.min(xx), np.min(yy), np.max(xx), np.max(yy)
                for index, left, bottom, right, top in tiles:
                    if extent[0] > right or extent[1] > top or extent[2] < left or extent[3] < bottom:
                        continue
                    tile = self.rasters[index]
                    col, row = (~tile.transform) * (xx, yy)
                    inside = (~covered[batch] & (col >= 0) & (row >= 0) &
                              (col < tile.width) & (row < tile.height))
                    if not inside.any():
                        continue
                    ids, u, v = batch[inside], col[inside], row[inside]
                    blocks = np.column_stack((u, v)).astype(int) // 1024
                    for bx, by in np.unique(blocks, axis=0):
                        select = (blocks[:, 0] == bx) & (blocks[:, 1] == by)
                        x, y, data, valid = self._block(index, int(bx), int(by))
                        values, ok = bilinear(data, valid, u[select]-x, v[select]-y)
                        hit = ids[select][ok]
                        if len(hit):
                            result[hit] = values[ok]
                            covered[hit] = True
                            self.used.add(index)
        return result, covered

    def close(self):
        self._block.cache_clear()
