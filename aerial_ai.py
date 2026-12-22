"""Label unclassified aerial scans with IGN's pretrained network and LASer's own classifier.

Fifty-metre windows overlap by half, so four differently centered views vote on every place.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from aerial_net import (AerialNet, BRIDGE, BUILDING, CLASSES, GROUND, OTHER, STRUCTURE, VEGETATION, WATER, WINDOW,
                        predict_window)
from aerial_weights import verified, weights_path
from campus_core import tile_indices
from parallel_work import geometry_workers

MODEL = 'IGN FRACTAL RandLA-Net'
CELL = WINDOW/2
GRID = .25
PRIOR = .2       # vote of LASer's own classifier, chosen on 24 labelled urban patches
REACH = 1.
RAISED = 2.   # metres above the terrain envelope
PLAN = .5     # cell of the building evidence map
FLIPS = ((1, 1), (-1, 1), (1, -1), (-1, -1))


def _softmax(x):
    x = np.exp(x-x.max(axis=1, keepdims=True))
    return x/x.sum(axis=1, keepdims=True)


class AerialIndex:
    """Voxel averages and class probabilities per 25 m cell. Points stay on disk."""

    def __init__(self, folder, weights=None):
        self.folder = Path(folder)
        self.weights = weights
        self.parts = {}
        self.points = self.unlabelled = self.multiple = 0

    def add(self, xyz, codes, returns):
        keep = np.isfinite(xyz).all(axis=1) & ~np.isin(codes, (7, 18))
        xyz, codes, returns = xyz[keep], codes[keep], returns[keep]
        self.points += len(xyz)
        self.unlabelled += int((codes <= 1).sum())
        self.multiple += int((returns[:, 1] > 1).sum())
        cells, ix = np.unique(tile_indices(xyz, CELL), axis=0, return_inverse=True)
        order = np.argsort(ix.ravel(), kind='stable')
        for cell, ids in zip(cells, np.split(order, np.cumsum(np.bincount(ix.ravel()))[:-1])):
            cell = tuple(map(int, cell))
            voxel, group, count = np.unique(np.floor(xyz[ids]/GRID).astype(np.int64), axis=0,
                                            return_inverse=True, return_counts=True)
            sums = np.column_stack([np.bincount(group.ravel(), v) for v in (*xyz[ids].T, *returns[ids].T)])
            number = self.parts.get(cell, 0)
            np.savez(self.folder/f'part_{cell[0]}_{cell[1]}_{number}.npz', voxel=voxel, sums=sums, count=count)
            self.parts[cell] = number+1

    def reason(self):
        """Why the network cannot be trusted with this scan, if so."""
        if self.unlabelled < .5*self.points:
            return 'the scan already has class labels'
        if self.multiple < .005*self.points:
            return 'the scan has no return numbers'
        if not verified(self.weights or weights_path()):
            return 'its weights are missing. Rerun setup_windows.cmd'
        return ''

    def _merge(self, cell):
        parts = []
        for i in range(self.parts[cell]):
            with np.load(self.folder/f'part_{cell[0]}_{cell[1]}_{i}.npz') as part:
                parts.append((part['voxel'], part['sums'], part['count']))
        voxel, sums, count = map(np.concatenate, zip(*parts))
        _, ix = np.unique(voxel, axis=0, return_inverse=True)
        total = np.bincount(ix.ravel(), count)
        mean = np.column_stack([np.bincount(ix.ravel(), v)/total for v in sums.T])
        np.save(self._file('cell', cell), mean)

    def _file(self, name, cell):
        return self.folder/f'{name}_{cell[0]}_{cell[1]}.npy'

    def predict(self, progress=lambda *args: None):
        net = AerialNet(self.weights or weights_path())
        cells = sorted(self.parts)
        for cell in cells:
            self._merge(cell)
        load = lru_cache(maxsize=64)(lambda cell: np.load(self._file('cell', cell)))
        windows = sorted({(x-dx, y-dy) for x, y in cells for dx in (0, 1) for dy in (0, 1)})

        def run(window):
            inside = [c for dx in (0, 1) for dy in (0, 1) if (c := (window[0]+dx, window[1]+dy)) in self.parts]
            data = [load(c) for c in inside]
            stack = np.concatenate(data)
            seed = [abs(v)*2+(v < 0) for v in window]
            logits = predict_window(net, stack[:, :3], stack[:, 3:], np.random.default_rng(seed),
                                    flip=FLIPS[(window[0]+2*window[1]) % 4])
            return inside, np.split(_softmax(logits), np.cumsum([len(d) for d in data])[:-1])

        votes, waiting = {}, {c: 4 for c in cells}
        with geometry_workers(len(windows)) as distribute:
            for i, (inside, parts) in enumerate(distribute(run, windows), 1):
                for cell, probability in zip(inside, parts):
                    votes[cell] = votes.get(cell, 0)+probability/4
                    waiting[cell] -= 1
                    if not waiting[cell]:
                        np.save(self._file('vote', cell), votes.pop(cell).astype(np.float32))
                progress(i, len(windows))
        return self

    def query(self, xyz):
        """Probabilities of the nearest averaged sample. Zero where there is none within a metre."""
        result = np.zeros((len(xyz), len(CLASSES)), np.float32)
        if not len(xyz):
            return result
        low, high = tile_indices(np.array([xyz.min(0)-REACH, xyz.max(0)+REACH]), CELL)
        cells = [c for x in range(low[0], high[0]+1) for y in range(low[1], high[1]+1) if (c := (x, y)) in self.parts]
        if cells:
            where = np.concatenate([np.load(self._file('cell', c)) for c in cells])[:, :3]
            vote = np.concatenate([np.load(self._file('vote', c)) for c in cells])
            distance, ix = cKDTree(where).query(xyz)
            near = distance < REACH
            result[near] = vote[ix[near]]
        return result


def fuse(layer, codes, probability, height):
    """Combine both classifiers on unlabelled points. Supplied LAS classes keep their existing treatment.

    The network's "other", water and bridge classes are weak on roofs and street furniture.
    LASer's own layer decides there. A flat roof can look like ground to the network. It
    cannot be ground when it stands well above the local terrain envelope.
    """
    layer = layer.astype(np.uint8)
    ids = np.flatnonzero((codes <= 1) & (probability.sum(axis=1) > .5))
    p, own = probability[ids].copy(), layer[ids]
    raised = (height[ids] > RAISED) & (own != 1)
    p[raised, OTHER] += p[raised, GROUND]
    p[raised, GROUND] = 0
    score = np.zeros((len(ids), 5), np.float32)
    score[:, 1], score[:, 2], score[:, 3] = p[:, GROUND], p[:, BUILDING], p[:, VEGETATION]
    score *= 1-PRIOR
    unsure = p[:, [OTHER, WATER, BRIDGE, STRUCTURE]].sum(axis=1)
    fallback = np.where((own == 1) & (p[:, OTHER]+p[:, STRUCTURE] > .5), 4, own)
    np.add.at(score, (np.arange(len(ids)), fallback), (1-PRIOR)*unsure)
    np.add.at(score, (np.arange(len(ids)), own), PRIOR)
    result = layer.copy()
    result[ids] = score.argmax(axis=1)
    return result


class NetworkEvidence:
    """Mean network probability of each layer's own samples on a coarse plan grid."""
    CLASS = {2: BUILDING, 3: VEGETATION}

    def __init__(self, folder=None):
        self.cells = {layer: {} for layer in self.CLASS}
        path = Path(folder)/'network.npz' if folder else None
        if path and path.is_file():
            with np.load(path) as data:
                for layer, cells in self.cells.items():
                    cells.update(zip(map(tuple, data[f'cells{layer}'].tolist()), data[f'mean{layer}'].tolist()))

    def add(self, xyz, layers, probability):
        for layer, kind in self.CLASS.items():
            use = layers == layer
            if use.any():
                cells, ix = np.unique(tile_indices(xyz[use], PLAN), axis=0, return_inverse=True)
                mean = np.bincount(ix.ravel(), probability[use, kind])/np.bincount(ix.ravel())
                self.cells[layer].update(zip(map(tuple, cells.tolist()), mean.tolist()))

    def save(self, folder):
        data = {}
        for layer, cells in self.cells.items():
            data[f'cells{layer}'] = np.array(list(cells), np.int64).reshape(-1, 2)
            data[f'mean{layer}'] = np.array(list(cells.values()), np.float32)
        np.savez(Path(folder)/'network.npz', **data)

    def __call__(self, layer, xyz):
        known = self.cells.get(layer)
        if not known:
            return 0.
        cells = np.unique(tile_indices(xyz, PLAN), axis=0)
        return float(np.mean([known.get(c, 0.) for c in map(tuple, cells.tolist())]))
