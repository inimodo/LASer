"""Measured features, object cleanup and unmeasured details must stay distinguishable."""
import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from buildings import building_shell
from cleanup import keep_returns, stabilize_roof
from facade_ai import FacadeFilter
from test_buildings import samples
from test_facades import facade_scan
from window_detail import WindowColor


class TestCleanup(unittest.TestCase):
    def test_isolated_returns_above_local_terrain(self):
        _, g = samples()
        rng = np.random.default_rng(42)
        patch = rng.uniform([2., 6., 4.], [2.65, 6.6, 4.4], (400, 3))
        for kind in (3, 4):
            self.assertFalse(keep_returns(patch, g, kind, .12).any())
            self.assertTrue(keep_returns(patch, np.empty((0, 3)), kind, .12).all())
            self.assertTrue(keep_returns(patch-[0, 0, 3.8], g, kind, .12).all())
            self.assertTrue(keep_returns(patch, g+[0, 0, 3.8], kind, .12).all())
        pts = np.vstack((patch, patch[:4]+[0, 0, 3.]))
        mask = keep_returns(pts, g, 2, .12)
        self.assertTrue(mask[:-4].all())
        self.assertFalse(mask[-4:].any())

    def test_shallow_measured_pane_and_sill_survive_noise(self):
        roof, g = samples()
        roof[:, 2] = 7.
        x, z = np.meshgrid(np.arange(4.05, 11.98, .08), np.arange(.2, 6.95, .08))
        pane = (abs(x-8) < .65) & (abs(z-4) < .8)
        sill = (abs(x-8) < .78) & (abs(z-3.1) < .1)
        p = np.c_[x.ravel(), (4+.115*pane-.13*sill).ravel(), z.ravel()]
        p += np.random.default_rng(42).normal(0, .026, p.shape)
        v, _, stats = building_shell(np.vstack((roof, p)), g, .12, clean=True, refinement=FacadeFilter())
        self.assertNotIn('inferred_windows', stats)
        front = v[(v[:, 1] < 5) & (abs(v[:, 0]-8) < 2.8) & (abs(v[:, 2]-4) < 2)]
        for height, span, expected in ((4., .64, 4.115), (3.1, .10, 3.87)):
            panel = front[(abs(front[:, 0]-8) < .50) & (abs(front[:, 2]-height) < span)]
            self.assertGreater(len(panel), 4)
            self.assertAlmostEqual(np.median(panel[:, 1]), expected, delta=.025)
        self.assertGreater((front[:, 1] > 4.08).mean()*5.6*4, 1.65)

    def test_clean_roof_preserves_pitch_and_step(self):
        roof, _ = samples()
        roof[:, 2] += .8*(roof[:, 1] > 7)
        noisy = roof.copy()
        noisy[:, 2] += np.random.default_rng(13).normal(0, .035, len(roof))
        stabilize_roof(noisy, .12)
        np.testing.assert_array_equal(noisy[:, :2], roof[:, :2])
        self.assertLess(np.sqrt(np.mean((noisy[:, 2]-roof[:, 2])**2)), .023)

    def test_windows_only_on_blind_walls_with_connected_edges(self):
        xyz, labels, _ = facade_scan()
        v, f, stats = building_shell(xyz[labels != 1], xyz[labels == 1], .12,
                                     infer_windows=True, clean=True)
        layout = np.array(stats['window_layout'])
        self.assertGreater(len(layout), 5)
        self.assertFalse((layout[:, 4] < -.95).any())  # no estimated panes on the scanned front
        edge = np.vstack((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]))
        ids, counts = np.unique(np.sort(edge, axis=1), axis=0, return_counts=True)
        self.assertEqual(counts.max(), 2)
        self.assertTrue((v[ids[counts == 1], 2] < 1).all())
        paint = WindowColor(layout)
        colors = np.ones((len(layout), 3))
        valid = np.arange(len(layout)) % 2 == 0
        self.assertEqual(paint.shade(layout[:, :3], colors, valid.copy()), (~valid).sum())
        np.testing.assert_array_equal(colors[valid], 1.)
