"""Pretrained aerial network: safe weights, fusion rules and object evidence."""
from collections import OrderedDict
import io
from pathlib import Path
import pickle
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

import comfy_loader  # noqa: F401
import aerial_ai
from aerial_ai import AerialIndex, NetworkEvidence, fuse
from aerial_net import (AerialNet, BUILDING, CLASSES, GROUND, OTHER, VEGETATION, WATER, predict_window, read_weights)
from aerial_weights import install, verified, weights_path
from city_ai import classify
from city_models import Incomplete
from city_pipeline import _classify


def votes(*kinds):
    return np.eye(len(CLASSES), dtype=np.float32)[list(kinds)]


class FakeNet:
    """Height decides the class, so window handling can be checked without weights."""

    def __init__(self, path):
        pass

    def logits(self, x, pos, rng):
        return np.where((pos[:, 2:] > .1), votes(BUILDING), votes(GROUND))*20


class TestWeights(unittest.TestCase):
    def test_checkpoint_code_never_runs(self):
        ran = []
        torch, utils, evil = (types.ModuleType(n) for n in ('torch', 'torch._utils', 'evil'))

        def _rebuild_tensor_v2(*args):
            raise AssertionError('The reader must supply its own')

        class FloatStorage:
            pass

        def attack():
            ran.append(1)

        _rebuild_tensor_v2.__module__, FloatStorage.__module__, attack.__module__ = 'torch._utils', 'torch', 'evil'
        FloatStorage.__qualname__ = 'FloatStorage'
        _rebuild_tensor_v2.__qualname__, attack.__qualname__ = '_rebuild_tensor_v2', 'attack'
        utils._rebuild_tensor_v2, torch.FloatStorage, evil.attack = _rebuild_tensor_v2, FloatStorage, attack
        values = np.arange(12, dtype='<f4')

        class Storage:
            pass

        class Tensor:
            def __reduce__(self):
                return _rebuild_tensor_v2, (Storage(), 4, (2, 4), (4, 1), False, OrderedDict())

        class Payload:
            def __reduce__(self):
                return attack, ()

        class Writer(pickle.Pickler):
            def persistent_id(self, obj):
                return ('storage', FloatStorage, '0', 'cpu', 12) if isinstance(obj, Storage) else None

        with patch.dict(sys.modules, {'torch': torch, 'torch._utils': utils, 'evil': evil}):
            body = io.BytesIO()
            Writer(body, 2).dump({'extra': Payload(), 'state_dict': OrderedDict({'model.fc0.weight': Tensor()})})
            with tempfile.TemporaryDirectory() as td:
                path = Path(td)/'m.ckpt'
                with zipfile.ZipFile(path, 'w') as archive:
                    archive.writestr('archive/data.pkl', body.getvalue())
                    archive.writestr('archive/data/0', values.tobytes())
                weights = read_weights(path)
        self.assertFalse(ran)
        np.testing.assert_array_equal(weights['fc0.weight'], values[4:].reshape(2, 4))

    def test_download_must_match_checksum(self):
        with tempfile.TemporaryDirectory() as td:
            source = Path(td)/'other.bin'
            source.write_bytes(b'not the model')
            target = Path(td)/'models'/'m.ckpt'
            with self.assertRaisesRegex(RuntimeError, 'checksum'):
                install(target, source.as_uri())
            self.assertEqual(list(target.parent.iterdir()), [])

    @unittest.skipUnless(verified(weights_path()), 'Pretrained aerial weights are not installed')
    def test_real_weights_match_pytorch(self):
        """Expected logits come from the published equations evaluated in PyTorch 2.16."""
        rng = np.random.default_rng(3)
        x = np.zeros((1200, 9), np.float32)
        x[:, 1:3] = 1/7
        pos = rng.uniform(-1, 1, (1200, 3)).astype(np.float32)
        logits = AerialNet(weights_path()).logits(x, pos, np.random.default_rng(1))
        expected = [[5.592, -11.226, 5.128, -4.606, -6.803, -3.761, 16.821],
                    [0.504, -0.059, 0.597, -1.03, 4.13, 0.738, 3.108]]
        np.testing.assert_allclose(logits[[0, 600]], expected, atol=.005)

    @unittest.skipUnless(verified(weights_path()), 'Pretrained aerial weights are not installed')
    def test_roof_without_wall_returns_stays_a_structure(self):
        """The network calls this roof ground. The height rule must keep it."""
        rng = np.random.default_rng(4)
        x, y = rng.uniform(-25, 25, (2, 40000))
        house = (abs(x+8) < 6) & (abs(y) < 5)
        z = np.where(house, 7+.6*(5-abs(y)), .02*x)+rng.normal(0, .02, len(x))
        q = rng.normal(size=(5000, 3))
        q *= 3.5*rng.uniform(.55, 1, (5000, 1))/np.linalg.norm(q, axis=1, keepdims=True)
        xyz = np.vstack((np.c_[x, y, z], q+[12, 5, 8])).astype(np.float32)
        returns = np.ones((len(xyz), 2))
        returns[40000:] = np.c_[rng.integers(1, 4, 5000), np.full(5000, 3)]
        codes = np.ones(len(xyz), np.uint8)
        with tempfile.TemporaryDirectory() as td:
            index = AerialIndex(Path(td))
            index.add(xyz.astype(float), codes, returns)
            self.assertEqual(index.reason(), '')
            layer, _ = classify(xyz, codes, None, index.predict().query(xyz))
        self.assertGreater((layer[:40000][house] == 2).mean(), .9)
        self.assertGreater((layer[:40000][~house] == 1).mean(), .95)
        self.assertGreater((layer[40000:] == 3).mean(), .95)


class TestFusion(unittest.TestCase):
    def test_network_decides_only_where_it_is_reliable(self):
        # own layer, LAS code, network class, height, expected layer
        cases = [(2, 1, VEGETATION, 6, 3), (3, 1, BUILDING, 6, 2), (4, 0, GROUND, .1, 1),
                 (3, 1, OTHER, 2, 3), (1, 1, WATER, 0, 1),
                 (2, 1, GROUND, 8, 2),   # a flat roof is not ground
                 (1, 1, GROUND, 8, 1),   # a terrace that both call ground is
                 (2, 6, VEGETATION, 6, 2)]   # supplied classes keep their treatment
        own, codes, kinds, height, expected = map(np.array, zip(*cases))
        result = fuse(own, codes, votes(*kinds), height.astype(float))
        self.assertEqual(result.tolist(), expected.tolist())
        blank = np.zeros((len(own), len(CLASSES)), np.float32)
        self.assertEqual(fuse(own, codes, blank, height).tolist(), own.tolist())

    def test_overlapping_windows_cover_every_sample_across_chunks(self):
        rng = np.random.default_rng(2)
        xy = rng.uniform(-40, 70, (30000, 2))
        roof = (xy[:, 0] > 5) & (xy[:, 0] < 30) & (abs(xy[:, 1]) < 12)
        xyz = np.c_[xy, 9.*roof]
        returns = np.c_[np.ones(30000), rng.integers(1, 3, 30000)]
        with tempfile.TemporaryDirectory() as td, patch.object(aerial_ai, 'AerialNet', FakeNet):
            index = AerialIndex(Path(td), 'unused')
            for part in np.array_split(np.arange(30000), 3):
                index.add(xyz[part], np.ones(len(part)), returns[part])
            result = index.predict().query(xyz.astype(np.float32))
            np.testing.assert_allclose(result.sum(axis=1), 1, atol=1.e-4)
            np.testing.assert_array_equal(result.argmax(axis=1) == BUILDING, roof)
            self.assertFalse(index.query(np.array([[500., 500., 0.]])).any())

    def test_unsuitable_scans_keep_the_local_classifier(self):
        xyz = np.random.default_rng(1).uniform(0, 20, (500, 3))
        for codes, returns, reason in [(6, 2, 'already has class'), (1, 1, 'no return numbers'), (1, 2, 'missing')]:
            with self.subTest(reason=reason), tempfile.TemporaryDirectory() as td:
                index = AerialIndex(Path(td), Path(td)/'absent.ckpt')
                index.add(xyz, np.full(500, codes), np.full((500, 2), returns))
                self.assertIn(reason, index.reason())

    def test_object_evidence_overrides_scores_but_not_metric_limits(self):
        rng = np.random.default_rng(5)
        ground = np.c_[rng.uniform(-9, 9, (900, 2)), np.zeros(900)]
        odd = np.c_[rng.uniform(-3, 3, (400, 2)), rng.uniform(3, 5, 400)]
        layers, kinds = np.full(400, 2), votes(*[BUILDING]*400)
        evidence = NetworkEvidence()
        evidence.add(odd, layers, kinds)
        with tempfile.TemporaryDirectory() as td:
            evidence.save(td)
            evidence = NetworkEvidence(td)
        self.assertAlmostEqual(evidence(2, odd), 1, places=4)
        self.assertEqual(evidence(3, odd), 0)
        self.assertEqual(NetworkEvidence()(2, odd), 0)
        with patch('city_pipeline._identify', side_effect=Incomplete('unknown or low confidence', building_score=.2)):
            with self.assertRaisesRegex(Incomplete, 'low confidence'):
                _classify(odd, ground, .7, 2, .3)
            kind, score, _, note = _classify(odd, ground, .7, 2, .9)
            self.assertEqual((kind, score, note), ('building', .2, {'network_evidence': .9}))
            self.assertEqual(_classify(odd, ground, .7, 3, .9)[0], 'tree')
            with self.assertRaisesRegex(Incomplete, 'insufficient structure'):
                _classify(odd*[1, 1, .3], ground, .7, 2, .9)


if __name__ == '__main__':
    unittest.main()
