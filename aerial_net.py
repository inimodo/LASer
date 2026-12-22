"""Run IGN's pretrained aerial LiDAR network (RandLA-Net) with NumPy and SciPy alone.

Weights: IGNF/FRACTAL-LidarHD_7cl_randlanet, Etalab 2.0. Architecture: Myria3D, BSD 3-Clause,
Copyright (c) 2021, Institut National de l'Information Geographique et Forestiere.
The weights are not part of this repository. aerial_weights.py downloads and checks them.
"""
from collections import OrderedDict
import pickle
import zipfile

import numpy as np
from scipy.spatial import cKDTree

from campus_core import cpu_threads

CLASSES = ('other', 'ground', 'vegetation', 'building', 'water', 'bridge', 'permanent_structure')
OTHER, GROUND, VEGETATION, BUILDING, WATER, BRIDGE, STRUCTURE = range(7)
WINDOW = 50.
NEIGHBORS = 16
DECIMATION = 4
MAX_NODES = 40000
MIN_NODES = 300


class _Inert:
    """Stand in for training state. Code named inside the checkpoint never runs."""

    def __new__(cls, *args, **kwargs):
        return object.__new__(cls)

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        pass

    def __setitem__(self, key, value):
        pass


class _Tensors(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ('collections', 'OrderedDict'):
            return OrderedDict
        if (module, name) == ('torch._utils', '_rebuild_tensor_v2'):
            return lambda storage, offset, shape, stride, *rest: (storage, offset, shape, stride)
        if module == 'torch' and name.endswith('Storage'):
            return name
        return _Inert

    def persistent_load(self, pid):
        return pid


def read_weights(path):
    """Read the float arrays of a PyTorch checkpoint without PyTorch."""
    arrays = {}
    with zipfile.ZipFile(path) as archive:
        root = next(n for n in archive.namelist() if n.endswith('/data.pkl'))[:-len('data.pkl')]
        with archive.open(root+'data.pkl') as stream:
            state = _Tensors(stream).load()['state_dict']
        for name, ((_, kind, key, *_), offset, shape, stride) in state.items():
            if kind != 'FloatStorage':
                continue
            steps = tuple(int(np.prod(shape[i+1:])) for i in range(len(shape)))
            if tuple(stride) != steps:
                raise ValueError(f'Unsupported tensor layout: {name}')
            data = np.frombuffer(archive.read(f'{root}data/{key}'), '<f4')
            arrays[name.removeprefix('model.')] = data[offset:offset+int(np.prod(shape))].reshape(shape)
    return arrays


def _leaky(x):
    return np.where(x > 0, x, .2*x)


class AerialNet:
    def __init__(self, path):
        self.weights = read_weights(path)
        self.layers = {}
        for name in [n[:-len('.weight')] for n in self.weights if n.endswith('.weight') and '.norms.' not in n]:
            weight = self.weights[name+'.weight'].astype(np.float32)
            bias = self.weights.get(name+'.bias', np.zeros(len(weight), np.float32))
            norm = name.replace('.lins.', '.norms.')+'.module.'
            if norm != name+'.module.' and norm+'running_var' in self.weights:
                # Fold the trained batch normalization into the linear layer.
                gain = self.weights[norm+'weight']/np.sqrt(self.weights[norm+'running_var']+1.e-6)
                bias = (bias-self.weights[norm+'running_mean'])*gain+self.weights[norm+'bias']
                weight = weight*gain[:, None]
            self.layers[name] = weight.T, bias

    def _linear(self, name, x):
        weight, bias = self.layers[name]
        return x @ weight+bias

    def _attend(self, name, x, near, encoding):
        local = np.concatenate((x[near], _leaky(self._linear(name+'.mlp_encoder.lins.0', encoding))), axis=2)
        score = self._linear(name+'.mlp_attention.lins.0', local)
        score = np.exp(score-score.max(axis=1, keepdims=True))
        pooled = (score*local).sum(axis=1)/score.sum(axis=1)
        return _leaky(self._linear(name+'.mlp_post_attention.lins.0', pooled))

    def _block(self, name, x, pos):
        k = min(NEIGHBORS, len(pos))
        near = cKDTree(pos).query(pos, k=k, workers=cpu_threads())[1].reshape(len(pos), k)
        short = self._linear(name+'.shortcut.lins.0', x)
        x = _leaky(self._linear(name+'.mlp1.lins.0', x))
        there = pos[near]
        offset = there-pos[:, None]
        encoding = np.concatenate((np.broadcast_to(pos[:, None], there.shape), there, offset,
                                   np.sqrt((offset**2).sum(axis=2, keepdims=True))), axis=2)
        for part in ('.lfa1', '.lfa2'):
            x = self._attend(name+part, x, near, encoding)
        return _leaky(self._linear(name+'.mlp2.lins.0', x)+short)

    def logits(self, x, pos, rng):
        x, pos = x.astype(np.float32), pos.astype(np.float32)
        x = self._linear('fc0', x)
        skips = []
        for i in range(1, 5):
            x = self._block(f'block{i}', x, pos)
            if i == 1:
                skips.append((x, pos))
            keep = rng.permutation(len(pos))[:max(1, len(pos)//DECIMATION)]
            x, pos = x[keep], pos[keep]
            if i < 4:
                skips.append((x, pos))
        x = _leaky(self._linear('mlp_summit.lins.0', x))
        for i in range(4, 0, -1):
            skip, where = skips[i-1]
            nearest = cKDTree(pos).query(where, workers=cpu_threads())[1]
            x = _leaky(self._linear(f'fp{i}.nn.lins.0', np.concatenate((x[nearest], skip), axis=1)))
            pos = where
        for i in range(2):
            x = _leaky(self._linear(f'mlp_classif.lins.{i}', x))
        return self._linear('fc_classif', x)


def predict_window(net, pos, returns, rng, *, flip=(1, 1)):
    """Class logits for one window of grid samples, from positions and return numbers.

    Color and intensity stay blank. The network was as accurate without them on labelled
    test patches, and scanner-specific intensity made it miss whole flat roofs.
    """
    total = np.empty((len(pos), len(CLASSES)), np.float32)
    order = rng.permutation(len(pos))
    for ids in np.array_split(order, max(1, -(-len(pos)//MAX_NODES))):
        fill = np.resize(ids, max(len(ids), MIN_NODES))
        p = pos[fill].astype(float)
        p[:, :2] = (p[:, :2]-p[:, :2].mean(0))*flip
        p[:, 2] -= p[:, 2].min()
        x = np.zeros((len(fill), 9), np.float32)
        x[:, 1:3] = returns[fill]/7.
        total[ids] = net.logits(x, p*(2/WINDOW), rng)[:len(ids)]
    return total
