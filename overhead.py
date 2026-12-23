"""Find cranes, cables and stray returns hanging over a site before they become solids.

A crane jib is narrow, far above whatever is under it, and open: the scanner also sees the
roof or street directly below. A solid tower or chimney hides what is beneath it.

The first pass runs before classification, because a crane also confuses the labels around it.
"""
import numpy as np
from scipy import ndimage as nd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from campus_core import tile_indices
from instances import tile_path

CELL = .5
RADIUS = 4        # cells. Anything narrower than about 4 m is a candidate.
EXCESS = 6.       # metres above the broad surface around it
GAP = 3.          # metres without any return below the candidate
OPEN = .5         # share of the plan outline that must be see-through
VOXEL = 1.5
MAX_PLANT = .5    # a slender tree also has a gap below its crown,
CLEAR = 12.       # but no crown this narrow hangs so far above everything else
LISTED_RETURNS = 100  # a crane has more, and smaller strays are only counted
_DISK = np.hypot(*np.mgrid[-RADIUS:RADIUS+1, -RADIUS:RADIUS+1]) <= RADIUS+.3


def _surface(xyz):
    """Height of each return above the broad surface around it, and that surface."""
    ij = np.floor(xyz[:, :2]/CELL).astype(np.int64)
    ij -= ij.min(axis=0)
    ix = np.ravel_multi_index(ij.T, ij.max(axis=0)+1)
    top = np.full(ij.max(axis=0)+1, -np.inf)
    np.maximum.at(top.reshape(-1), ix, xyz[:, 2])
    seen = np.isfinite(top)
    # Fill dropouts from the lowest neighbor, so that a gap cannot widen a jib.
    low = nd.minimum_filter(np.where(seen, top, np.inf), 3)
    known = np.isfinite(low)
    low = low[tuple(nd.distance_transform_edt(~known, return_distances=False, return_indices=True))]
    broad = nd.grey_opening(np.where(seen, top, low), footprint=_DISK, mode='nearest').reshape(-1)[ix]
    return xyz[:, 2]-broad, broad


def _columns(xyz, high):
    """Lowest candidate per column, and the empty height below it down to the next return."""
    cells = np.floor(xyz[:, :2]/CELL).astype(np.int64)
    _, ix = np.unique(cells, axis=0, return_inverse=True)
    ix = ix.ravel()
    n = ix.max()+1
    lowest, under = np.full(n, np.inf), np.full(n, -np.inf)
    np.minimum.at(lowest, ix[high], xyz[high, 2])
    rest = ~high & (xyz[:, 2] < lowest[ix])
    np.maximum.at(under, ix[rest], xyz[rest, 2])
    gap = np.where(np.isfinite(under) & np.isfinite(lowest), lowest-under, 0.)
    ids = ix[high]
    return lowest[ids], np.where(gap > GAP, gap, 0.)[ids]


class Overhead:
    """Overhead structures of a whole scan, found from tiles with an overlap."""

    def __init__(self, tiles, tile_size):
        """tiles yields (key, xyz, labels). Labels are None before classification."""
        rows = []
        classified = False
        for key, xyz, labels in tiles:
            if len(xyz) < 40:
                continue
            excess, broad = _surface(xyz)
            high = excess > EXCESS
            if labels is not None:
                classified = True
                high &= labels != 1
            if not high.any():
                continue
            lowest, gap = _columns(xyz, high)
            owned = np.all(tile_indices(xyz[high], tile_size) == key, axis=1)
            plant = labels[high] == 3 if classified else np.zeros(high.sum())
            rows.append(np.c_[xyz[high], plant, gap, lowest, broad[high]][owned])
        self.parts = []
        plan = {}
        rows = np.vstack(rows) if rows else np.empty((0, 7))
        for p in _connected(rows):
            if not classified and len(p) < LISTED_RETURNS:
                continue  # leave small strays to the labelled pass
            cells, first = np.unique(np.floor(p[:, :2]/CELL).astype(np.int64), axis=0, return_index=True)
            gap = p[first, 4]
            clear = gap > 0
            if clear.mean() < OPEN:
                continue
            if (not classified or p[:, 3].mean() > MAX_PLANT) and np.median(gap[clear]) < CLEAR:
                continue
            # A mast has no gap. Follow it down to the surface it stands on.
            floor = np.where(clear, p[first, 5]-.1, p[first, 6]+.5)
            for cell, z in zip(map(tuple, cells.tolist()), floor):
                plan[cell] = min(plan.get(cell, np.inf), z)
            self.parts.append(p[:, :3])
        self.floor = np.array(list(plan.values()))
        self.tree = cKDTree(np.array(list(plan))) if plan else None

    def mask(self, xyz):
        """Returns that belong to an overhead structure."""
        result = np.zeros(len(xyz), bool)
        if self.tree is not None and len(xyz):
            distance, ix = self.tree.query(np.floor(xyz[:, :2]/CELL), distance_upper_bound=.5)
            inside = np.isfinite(distance)
            result[inside] = xyz[inside, 2] >= self.floor[ix[inside]]
        return result


def _connected(rows):
    if not len(rows):
        return []
    voxels, ix = np.unique(np.floor(rows[:, :3]/VOXEL).astype(np.int64), axis=0, return_inverse=True)
    pairs = cKDTree(voxels).query_pairs(1.8, output_type='ndarray')
    graph = coo_matrix((np.ones(len(pairs), bool), pairs.T), shape=(len(voxels),)*2)
    group = connected_components(graph, directed=False)[1][ix.ravel()]
    order = np.argsort(group, kind='stable')
    return [rows[i] for i in np.split(order, np.cumsum(np.bincount(group))[:-1])]


def relabel(folder, keys, tile_size):
    """Second pass with class labels, for smaller cables and strays in the saved tiles."""
    def load():
        for key in keys:
            with np.load(tile_path(folder, key)) as tile:
                yield key, tile['xyz'], tile['labels']

    found = Overhead(load(), tile_size)
    for key in keys if found.parts else ():
        path = tile_path(folder, key)
        with np.load(path) as tile:
            data = dict(tile)
        labels = data['labels']
        remove = found.mask(data['xyz']) & (labels != 1)
        if remove.any():
            labels[remove] = 0
            links = data['facade_links']
            data['facade_links'] = links[np.all(labels[links] == 2, axis=1)]
            np.savez(path, **data)
    return found.parts
