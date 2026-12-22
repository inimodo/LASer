"""Large roofs survive a failed detailed shell. Plants stay closed and follow the scan."""
import unittest
from unittest.mock import patch

import numpy as np

import city_sections
from city_models import Incomplete, radial_object
from city_plants import isosurface, shade
from city_quality import check_mesh, components, scan_support


def block(rng, *, crown=False):
    """A courtyard block with a flat inner roof that was labelled ground."""
    x, y = rng.uniform(-6, 46, (2, 70000))
    edge = np.minimum.reduce([x, 40-x, y, 34-y])
    roof = (edge > 0) & ~((x > 12) & (x < 28) & (y > 11) & (y < 23))
    z = np.where(roof, 12+.6*np.clip(edge, 0, 6), 0)+rng.normal(0, .02, len(x))
    if crown:
        z = np.where(roof, 9+rng.uniform(0, 4, len(x)), z)
    glass = np.hypot(x-6, y-17) < 1.8
    x, y, z, roof = (q[~(glass & roof)] for q in (x, y, z, roof))
    inner = roof & (x > 28) & (x < 32) & (y > 13) & (y < 21)
    z[inner] = 6.
    turn = np.array([[.83, .56], [-.56, .83]])/np.hypot(.83, .56)
    xyz = np.c_[np.c_[x, y] @ turn, z].astype(np.float32)
    return xyz[roof & ~inner], xyz[~roof | inner]


class TestRecovery(unittest.TestCase):
    def test_failed_shell_falls_back_to_a_closed_section(self):
        points, ground = block(np.random.default_rng(8))
        real = city_sections.house

        def fail(*args, roof=None, **kwargs):
            if roof is None:
                raise Incomplete('pinched vertex')
            return real(*args, roof=roof, **kwargs)

        with patch('city_sections.house', fail):
            (model, keep, note), = city_sections.buildings(points, ground, 0., .075, 80000)
        v, f, uv, stats, _ = model
        a, w = check_mesh(v.astype(np.float32), f, uv.astype(np.float32), solid=True)
        self.assertEqual(note['detailed_failure'], 'pinched vertex')
        self.assertGreater(scan_support(points[keep], a, 'building', .075, .65, faces=w), .9)
        self.assertGreater(stats['roof_gap_fill_m2'], 7)
        # The courtyard stays open. The inner roof labelled as ground is part of the building.
        self.assertAlmostEqual(stats['roof_area_m2'], 40*34-16*12, delta=60)
        self.assertAlmostEqual(v[:, 2].min(), 0, delta=.2)

    def test_canopy_and_small_failures_stay_excluded(self):
        rng = np.random.default_rng(3)
        crown, ground = block(rng, crown=True)
        with patch('city_sections.house', side_effect=Incomplete('no reliable roof and wall base')):
            with self.assertRaisesRegex(Incomplete, 'no reliable roof'):
                city_sections.buildings(crown, ground, 0., .075, 80000)
            points, ground = block(rng)
            small = points[(np.ptp(points[:, :2], axis=0) > 0).all()*(points[:, 0] < points[:, 0].min()+5)]
            with self.assertRaisesRegex(Incomplete, 'no reliable roof'):
                city_sections.buildings(small, ground, 0., .075, 80000)

    def test_only_hidden_interior_returns_are_set_aside(self):
        x, y = np.mgrid[0:11, 0:11].reshape(2, -1)*2.
        v = np.c_[x, y, np.full(121, 10.)]
        i = np.arange(121).reshape(11, 11)[:-1, :-1].ravel()
        f = np.vstack((np.c_[i, i+11, i+12], np.c_[i, i+12, i+1]))
        keep = city_sections.visible(np.array([[10, 10, 9.8], [10, 10, 4], [.5, 10, 4]]), v, f)
        self.assertEqual(keep.tolist(), [True, False, True])

    def test_isosurface_is_closed_for_random_fields(self):
        for seed in range(12):
            values = np.random.default_rng(seed).normal(size=(9, 8, 7))
            for axis in range(3):
                np.moveaxis(values, axis, 0)[[0, -1]] = -1
            v, f = isosurface(values, [np.arange(n, dtype=float) for n in values.shape])
            components(f, solid=True)
            a, b, c = np.moveaxis(v[f], 1, 0)
            self.assertGreater((a*np.cross(b, c)).sum(), 0)

    def test_plants_are_single_solids_from_sparse_and_one_sided_scans(self):
        rng = np.random.default_rng(6)
        for kind, count, size, middle in [('tree', 3000, (4, 3.5, 4), 8), ('tree', 70, (1.2, 1.2, 1.5), 4),
                                          ('shrub', 400, (.8, .8, .7), .8), ('shrub', 900, (4, .5, .7), .8)]:
            with self.subTest(kind=kind, count=count):
                q = rng.normal(size=(count, 3))
                q /= np.linalg.norm(q, axis=1)[:, None]
                q[:, 2] = abs(q[:, 2])  # returns from above only
                xyz = (q*size+[200, 150, middle]).astype(np.float32)
                v, f, uv, stats, _ = radial_object(xyz, kind, 0., .075, 480000)
                a, w = check_mesh(v.astype(np.float32), f, uv.astype(np.float32), solid=True)
                self.assertGreater(scan_support(xyz, a, kind, .075, .65), .9)
                self.assertLess(v[:, 2].min(), 0)
                self.assertLess(len(f), 50000)
                self.assertAlmostEqual(v[:, 2].max(), xyz[:, 2].max(), delta=1.2)
                if kind == 'tree':
                    stem = v[v[:, 2] < .1*xyz[:, 2].max()]
                    self.assertLess(np.ptp(stem[:, 0]), 1.2)
                    self.assertGreater(stats['leaf_clumps'], stats['measured_clumps'])

    def test_measured_color_is_never_replaced(self):
        xyz = np.array([[0, 0, 5], [1, 0, 5], [0, 0, .5]], float)
        colors = np.array([[.8, .1, .1], [.5, .5, .5], [.5, .5, .5]])
        shade(xyz, colors, np.array([True, False, False]), dict(stem=[0, 0], radius=.3, crown=2., high=6.))
        self.assertEqual(colors[0].tolist(), [.8, .1, .1])
        self.assertGreater(colors[1, 1], colors[1, 0])
        self.assertGreater(colors[2, 0], colors[2, 1])


if __name__ == '__main__':
    unittest.main()
