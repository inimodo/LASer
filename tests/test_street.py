"""Street scenes with simultaneous noisy sweeps, windows and a rotated corner."""
import unittest

import numpy as np

from instances import classify_drone
from street import smooth_road, street_surface, wall_panels
from street_shading import IntensityRange, filtered_intensity


class StreetTests(unittest.TestCase):
    def test_noisy_corner_keeps_recesses_and_separate_uvs(self):
        rng = np.random.default_rng(39)
        u, z = np.mgrid[0:9:.055, .18:5:.055].reshape(2, -1)
        window = (abs(u-4) < .8) & (abs(z-2.6) < .9)
        side = np.column_stack((u, -.21*window, z))
        walls = np.vstack((side, side[:, [1, 0, 2]]))
        walls += rng.normal(0., [.045, .045, .012], walls.shape)
        x, y = np.mgrid[.05:9:.16, .05:9:.16].reshape(2, -1)
        ground = np.column_stack((x, y, np.zeros(len(x))))
        rotation = np.array([[.8, .6, 0.], [-.6, .8, 0.], [0., 0., 1.]])
        points = np.vstack((walls, ground)) @ rotation
        labels = np.zeros(len(points), np.uint8)
        labels[len(walls):] = 1
        classes, _ = classify_drone(points, labels, street=True)
        self.assertGreater(np.mean(classes[:len(walls)] == 2), .97)
        v, f, uv, stats = street_surface(points[classes == 2], ground @ rotation, .10, .7, 40000)
        self.assertEqual(stats['street_panels'], 2)
        self.assertEqual(stats['inferred_corner_joins'], 1)
        self.assertLessEqual(len(f), 40000)
        self.assertTrue(((uv >= 0) & (uv <= 1)).all())
        self.assertLess(np.ptp(uv[f, 0], axis=1).max(), .05)
        # Multiple UV islands meet at the same physical seam.
        xyz = v @ rotation.T
        seam = xyz[np.linalg.norm(xyz[:, :2], axis=1) < .1]
        self.assertGreater(np.ptp(seam[:, 2]), 4.)
        for along in (0, 1):
            t, d, h = xyz[:, [along, 1-along, 2]].T
            glass = d[(abs(t-4) < .5) & (abs(h-2.6) < .6)]
            solid = d[(abs(t-6) < .5) & (abs(h-2.6) < .6)]
            self.assertAlmostEqual(np.median(glass)-np.median(solid), -.21, delta=.025)
            self.assertLess(np.std(solid), .015)

    def test_roof_and_volumetric_returns_do_not_form_a_panel(self):
        rng = np.random.default_rng(470)
        canopy = rng.uniform([0, 0, 1], [6, 6, 6], (12000, 3))
        self.assertTrue((wall_panels(canopy) == -1).all())
        roof = canopy.copy()
        roof[:, 2] = 4.+.2*roof[:, 0]
        self.assertIsNone(street_surface(roof, canopy[:0], .12, .7, 40000))

    def test_sparse_beam_rows_preserve_door_gap(self):
        x, z = np.mgrid[0:8:.06, .2:5:.32].reshape(2, -1)
        wall = np.column_stack((x, x*0, z))[(abs(x-3.) > .9) | (z > 2.4)]
        v, f, _, stats = street_surface(wall, wall[:0], .1, .5, 40000)
        self.assertGreater(stats['facade_coverage'], .8)
        centers = v[f].mean(axis=1)
        self.assertFalse(((abs(centers[:, 0]-3.) < .65) & (centers[:, 2] < 2.)).any())

    def test_vertical_road_filter_preserves_curb(self):
        x, y = np.mgrid[0:4:.06, 0:4:.06].reshape(2, -1)
        curb = (y >= 2.)*.17
        road = np.column_stack((x, y, curb+np.random.default_rng(5).normal(0, .026, len(x))))
        clean = smooth_road(road)
        np.testing.assert_array_equal(clean[:, :2], road[:, :2])
        self.assertLess(np.std(clean[:, 2]-curb), .009)
        self.assertGreater(np.median(clean[np.isclose(y, 2.04), 2]), .15)

    def test_reflectivity_rejects_glints_without_losing_contrast(self):
        x, y = np.mgrid[0:6:.05, 0:2:.05].reshape(2, -1)
        xyz = np.column_stack((x, y, x*0))
        signal = np.where(x < 3, 50., 18.) + np.random.default_rng(62).normal(0, 12, len(x))
        signal[::61] = 255
        raw = np.repeat(np.maximum(signal, 0)[:, None], 3, axis=1)/255.
        valid = np.ones(len(x), bool)
        valid[::101] = False
        hist = IntensityRange()
        for ix in np.array_split(np.arange(len(x)), 3):
            hist.update(raw[ix], valid[ix])
        filtered = filtered_intensity(xyz, raw, valid, hist.levels())
        np.testing.assert_array_equal(filtered[~valid], raw[~valid])
        np.testing.assert_array_equal(filtered[:, 0], filtered[:, 2])
        bright = filtered[(x < 2.75) & valid, 0]
        dark = filtered[(x > 3.25) & valid, 0]
        self.assertGreater(bright.mean()-dark.mean(), .20)
        self.assertLess(bright.std(), .025)
        self.assertLess(dark.std(), .025)
        # A single isolated flash has no surface support.
        alone = filtered_intensity(xyz[:1], raw[:1], ~valid[:1], hist.levels())
        np.testing.assert_allclose(alone, .57)
