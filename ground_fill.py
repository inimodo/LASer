"""Bridge terrain gaps below vehicles, plants and buildings with clearly marked inferred ground."""
from functools import lru_cache

import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import QhullError, cKDTree

from city_sections import split_ground
from instances import tile_path

SPACING = .5
REACH = 12.      # metres to measured ground
SEEN = 1.5       # any return this close shows that the place belongs to the scan
MAX_STEP = 2.    # height of a kerb, stair or low retaining wall inside one grid cell


class GroundFill:
    """Neighboring tiles share their samples, so both sides of an edge get the same height."""

    def __init__(self, folder, keys):
        self.keys = set(map(tuple, keys))

        @lru_cache(maxsize=16)
        def load(key):
            with np.load(tile_path(folder, key)) as tile:
                xyz, ground = tile['xyz'], tile['labels'] == 1
            cells = np.floor(xyz[:, :2]/SPACING).astype(np.int64)
            seen = np.unique(cells, axis=0, return_index=True)[1]
            # The lowest return of a cell comes first.
            order = np.lexsort((xyz[ground, 2], *cells[ground].T))
            first = np.unique(cells[ground][order], axis=0, return_index=True)[1]
            return xyz[ground][order[first]].astype(float), xyz[seen, :2].astype(float)

        self.load = load

    def at(self, key):
        near = [(key[0]+x, key[1]+y) for x in (-1, 0, 1) for y in (-1, 0, 1)]
        ground, seen = map(np.vstack, zip(*[self.load(k) for k in near if k in self.keys]))
        # Overlapping tiles repeat samples. Roofs labelled ground must not become ramps.
        ground = ground[np.unique(ground[:, :2], axis=0, return_index=True)[1]]
        if len(ground) >= 12:
            ground = split_ground(ground)[0]

        def height(xy):
            z = np.full(len(xy), np.nan)
            if len(ground) < 12 or not len(xy):
                return z
            tree = cKDTree(ground[:, :2])
            inside = tree.query(xy)[0] <= REACH
            unseen = np.flatnonzero(inside & (cKDTree(seen).query(xy)[0] > SEEN))
            # Without any return, require ground on all four sides. Stop at the edge of the scan.
            for i, ids in zip(unseen, tree.query_ball_point(xy[unseen], REACH)):
                dx, dy = (ground[ids, :2]-xy[i]).T
                inside[i] = len(np.unique((dx > 0)+2*(dy > 0))) == 4
            try:
                z[inside] = LinearNDInterpolator(ground[:, :2], ground[:, 2])(xy[inside])
            except QhullError:
                pass
            return z

        return height
