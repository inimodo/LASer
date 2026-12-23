"""Straight outlines, closed roof dropouts, wall tones and repeating materials."""
import unittest

import numpy as np
from PIL import Image
from scipy.spatial import Delaunay

import comfy_loader  # noqa: F401
from buildings import _needles, _perimeter, _rings, close_dropouts, straighten_outline
from facades import _continuous
from surface_materials import KINDS, assign, texture
from worker import bake_texture


def sheet(rng, hole=0., jitter=.12):
    """A 12 x 8 m roof turned by 30 degrees with a ragged edge."""
    x, y = np.meshgrid(np.arange(0, 12.01, .4), np.arange(0, 8.01, .4))
    p = np.c_[x.ravel(), y.ravel()]
    p = p[np.linalg.norm(p-[6, 4], axis=1) > hole]
    edge = (p[:, 0] < .1) | (p[:, 0] > 11.9) | (p[:, 1] < .1) | (p[:, 1] > 7.9)
    p[edge] += rng.uniform(-jitter, jitter, (edge.sum(), 2))
    f = Delaunay(p).simplices
    f = f[np.linalg.norm(p[f].mean(axis=1)-[6, 4], axis=1) > hole]
    f = f[np.linalg.norm(p[f]-p[np.roll(f, 1, axis=1)], axis=2).max(axis=1) < .9]
    turn = np.array([[np.cos(.52), -np.sin(.52)], [np.sin(.52), np.cos(.52)]])
    return np.c_[p @ turn.T, np.full(len(p), 9.)], f, turn


def signed(v, f):
    a, b, c = np.moveaxis(v[f, :2], 1, 0)
    return .5*((b-a)[:, 0]*(c-a)[:, 1]-(b-a)[:, 1]*(c-a)[:, 0])


class TestOutline(unittest.TestCase):
    def test_ragged_edges_become_straight_without_folds(self):
        roof, faces, turn = sheet(np.random.default_rng(2))
        before = roof.copy()
        self.assertGreater(straighten_outline(roof, faces, .4), 50)
        self.assertGreater(signed(roof, faces).min(), 0)
        self.assertLess(np.linalg.norm(roof-before, axis=1).max(), .7)
        rim = roof[np.unique(_perimeter(faces)), :2] @ turn
        for axis, side in ((0, 0), (0, 12), (1, 0), (1, 8)):
            across, along = rim[:, axis], rim[:, 1-axis]
            edge = (abs(across-side) < .3) & (along > .5) & (along < 7.5)
            self.assertGreater(edge.sum(), 10)
            self.assertLess(np.ptp(across[edge]), .04)

    def test_hanging_eave_returns_are_lifted(self):
        roof, faces, _ = sheet(np.random.default_rng(5))
        rim = np.unique(_perimeter(faces))
        roof[rim[::6], 2] -= 1.5
        straighten_outline(roof, faces, .4)
        self.assertGreater((roof[:, 2] > 8.9).mean(), .985)

    def test_scattered_wall_hits_leave_no_dents(self):
        hits = np.zeros((40, 60), bool)
        hits[5:30, 5:30] = True
        hits[33:36, 50:53] = hits[2, 40] = True
        kept = _continuous(hits, np.full(60, .02))
        np.testing.assert_array_equal(kept, hits & (np.indices(hits.shape)[1] < 30))

    def test_dropout_closes_but_courtyard_with_ground_stays(self):
        roof, faces, _ = sheet(np.random.default_rng(3), hole=1.2)
        self.assertEqual(len(_rings(_perimeter(faces))), 2)
        closed, area = close_dropouts(roof, faces, np.empty((0, 3)))
        self.assertEqual(len(_rings(_perimeter(closed))), 1)
        self.assertGreater(signed(roof, closed).min(), 0)
        self.assertAlmostEqual(area, signed(roof, closed).sum()-signed(roof, faces).sum(), places=6)
        center = roof[:, :2].mean(axis=0)
        ground = np.c_[center+[[0, 0], [.2, 0], [0, .2]], np.zeros(3)]
        same, area = close_dropouts(roof, faces, ground)
        self.assertEqual((len(same), area), (len(faces), 0.))

    def test_needle_is_found_and_chimney_kept(self):
        roof, _, _ = sheet(np.random.default_rng(4), jitter=0.)
        chimney = np.linalg.norm(roof[:, :2]-roof[300, :2], axis=1) < .6
        roof[chimney, 2] += 1.4
        needle = np.argmax(np.linalg.norm(roof[:, :2]-roof[300, :2], axis=1))
        roof[needle, 2] += 1.4
        found = _needles(roof, np.full(len(roof), .4))
        self.assertGreater(chimney.sum(), 4)
        self.assertEqual(np.flatnonzero(found).tolist(), [needle])


class TestMaterials(unittest.TestCase):
    def test_textures_repeat_and_keep_the_mean_color(self):
        for kind in KINDS:
            with self.subTest(kind):
                detail, normal = (np.asarray(image).astype(float) for image in texture(kind))
                np.testing.assert_allclose(detail[..., :3].mean(axis=(0, 1)), 127.5, atol=2.5)
                self.assertGreater(normal[..., 2].min(), 127)
                for axis in (0, 1):
                    inner = abs(np.diff(detail, axis=axis)).mean(axis=(1-axis, 2)).max()
                    seam = abs(detail.take(0, axis)-detail.take(-1, axis)).mean()
                    self.assertLess(seam, 1.2*inner+1)

    def test_house_gets_metric_upright_details(self):
        # Red gable roof on two walls. Triangles have their own corners.
        quads = [([0, 0, 0], [10, 0, 0], [10, 0, 6], [0, 0, 6]), ([10, 8, 0], [0, 8, 0], [0, 8, 6], [10, 8, 6]),
                 ([0, 0, 6], [10, 0, 6], [10, 4, 9], [0, 4, 9]), ([10, 8, 6], [0, 8, 6], [0, 4, 9], [10, 4, 9])]
        v = np.array(quads, float).reshape(-1, 3)
        f = np.array([[i, i+1, i+2] for i in range(0, 16, 4)]+[[i, i+2, i+3] for i in range(0, 16, 4)])
        uv = np.full((16, 2), .25)
        names, slots, detail, area = assign(v, f, uv, Image.new('RGB', (64, 64), (170, 90, 70)), 'building')
        self.assertEqual(names, ['plaster', 'roof_tiles'])
        np.testing.assert_array_equal(slots, [0, 0, 1, 1]*2)
        self.assertEqual(area, dict(plaster=120., roof_tiles=100.))
        for i, tri in enumerate(f):
            p, q = v[tri], detail[i]*KINDS[names[slots[i]]]
            # Distances survive, the pattern is not mirrored, and up stays up.
            np.testing.assert_allclose(np.linalg.norm(p-np.roll(p, 1, 0), axis=1),
                                       np.linalg.norm(q-np.roll(q, 1, 0), axis=1), rtol=1.e-4)
            self.assertGreater(signed(q, np.array([[0, 1, 2]]))[0], 0)
            self.assertGreater((p[:, 2]-p[:, 2].mean()) @ q[:, 1], 0)
        self.assertEqual(assign(v, f, uv, Image.new('RGB', (64, 64), (130, 135, 140)), 'building')[0],
                         ['plaster', 'roof_sheet'])
        self.assertIsNone(assign(v, f, uv, Image.new('RGB', (64, 64)), 'vehicle'))

    def test_unseen_wall_takes_the_measured_tone_and_is_reported(self):
        v = np.array([[0, 0, 0], [10, 0, 0], [10, 0, 5], [0, 0, 5]], float)
        f, uv = np.array([[0, 1, 2], [0, 2, 3]]), np.array([[0, 0], [1, 0], [1, 1], [0, 1.]])
        rng = np.random.default_rng(1)
        seen = np.c_[rng.uniform(0, 3, 400), np.zeros(400), rng.uniform(0, 5, 400)]
        image, stats = bake_texture((v, f, uv), seen, np.tile([.8, .6, .4], (400, 1)), np.ones(400, bool),
                                    np.zeros(3), 128, None, .7, facade=np.ones(400, bool), plain_walls=True)
        np.testing.assert_allclose(np.asarray(image)[64, 120], [204, 153, 102], atol=1)
        self.assertAlmostEqual(stats['inferred_wall_color'], .63, delta=.05)
        self.assertEqual(stats['neutral_coverage'], 0)


if __name__ == '__main__':
    unittest.main()
