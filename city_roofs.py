"""Cross-tile terrain evidence and attachment of ornate facades to elevated roofs."""
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree


class GradeIndex:
    """Keep sparse ground seeds even if a tile falls entirely inside one roof."""

    def __init__(self):
        self.bins = [{}, {}]

    def add(self, xyz, codes):
        for cells, select in zip(self.bins, (codes <= 1, np.isin(codes, (2, 11)))):
            p = xyz[select]
            if not len(p):
                continue
            keys = np.floor(p[:, :2]/6).astype(np.int64)
            key, ix = np.unique(keys, axis=0, return_inverse=True)
            # A few multipath returns far below ground must not set the grade.
            # Skip up to four of the lowest in a dense cell.
            count = np.bincount(ix.ravel())
            order = np.lexsort((p[:, 2], ix.ravel()))
            z = p[order[np.cumsum(count)-count+np.minimum(count//20, 4)], 2]
            for cell, value, count in zip(map(tuple, key), z, count):
                if count >= 5:
                    cells[cell] = min(cells.get(cell, np.inf), value)

    def prepare(self):
        self.references = []
        for cells in self.bins[::-1]:
            if len(cells) >= 5:
                self.references.append((cKDTree((np.array(list(cells))+.5)*6),
                                        np.array(list(cells.values())), cells is self.bins[1]))
        self.bins.clear()

    def correct(self, xyz, grade):
        # Only abrupt, building-sized changes qualify. Do not flatten a hillside.
        cells, ix = np.unique(np.floor(xyz[:, :2]/3), axis=0, return_inverse=True)
        query = (cells+.5)*3
        for tree, z, surveyed in self.references:
            k = min(len(z), 6 if surveyed else 180)
            d, j = tree.query(query, k=k)
            pos = k//2 if surveyed else k//6
            low = np.partition(z[j], pos, axis=1)[:, pos]
            supported = (d[:, pos] < 60) & (d[:, -1] < 95)
            threshold = 2.5+.13*d[:, pos] if surveyed else 7.
            use = supported[ix] & (grade > (low+threshold)[ix])
            if use.any():
                return np.where(use, low[ix], grade)
        return grade


def attach_walls(xyz, height, layer, flat, scatter, above):
    """Gather repeated storeys near broad roof patches before object grouping."""
    cells = np.floor((xyz[:, :2]-xyz[:, :2].min(0))/.55).astype(int)
    shape = cells.max(0)+1
    tops = (height > 4) & (layer == 2) & flat
    roof = np.zeros(shape, bool)
    roof[tuple(cells[tops].T)] = True
    core = nd.uniform_filter(roof.astype(float), 7, mode='constant') > .57
    if not core.any():
        return np.empty((0, 2), np.int32)
    roof_ids = np.flatnonzero(tops & nd.binary_dilation(core, iterations=4)[tuple(cells.T)])
    # Several distinct occupied vertical bands are stronger evidence than a
    # dense isolated clump. Keep foliage outside these thin stacks separate.
    side = above & ~flat & (scatter < .34)
    ids = np.flatnonzero(side)
    if not len(ids):
        return np.empty((0, 2), np.int32)
    index = np.ravel_multi_index(cells[ids].T, shape)
    bands = np.unique(np.c_[index, np.floor(height[ids]/1.25).astype(int)], axis=0)
    count = np.bincount(bands[:, 0], minlength=np.prod(shape))
    ids = ids[count[index] >= 5]
    if not len(ids):
        return np.empty((0, 2), np.int32)
    d, near = cKDTree(xyz[roof_ids, :2]).query(xyz[ids, :2])
    target = roof_ids[near]
    use = (d <= 2.25) & (xyz[ids, 2] < xyz[target, 2]-.25)
    layer[ids[use]] = 2
    return np.c_[ids[use], target[use]].astype(np.int32)
