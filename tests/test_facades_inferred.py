"""Inferred windows leave the measured solid intact. Chimneys become upright boxes."""
import unittest

import numpy as np
from PIL import Image

import comfy_loader  # noqa: F401
from buildings import square_chimneys
from city_models import house
from city_quality import check_mesh
from facade_layout import add_windows, cut, locate
from surface_materials import WINDOWS, assign, texture


def block(rng, walls=()):
    """A flat 16 x 10 m block, 12 m high, on sloping ground."""
    roof = np.c_[rng.uniform(0, 16, 7000), rng.uniform(0, 10, 7000), rng.normal(12, .01, 7000)]
    ground = np.c_[rng.uniform(-8, 24, (9000, 1)), rng.uniform(-8, 18, (9000, 1)), np.zeros(9000)]
    ground[:, 2] = .02*ground[:, 0]
    out = (ground[:, 0] < -.1) | (ground[:, 0] > 16.1) | (ground[:, 1] < -.1) | (ground[:, 1] > 10.1)
    points = [roof]
    if 'south' in walls:
        points.append(np.c_[rng.uniform(0, 16, 9000), rng.normal(0, .01, 9000), rng.uniform(.5, 11.5, 9000)])
    return np.vstack(points), ground[out]


def volume(v, f):
    a, b, c = np.moveaxis(v[f], 1, 0)
    return (a*np.cross(b, c)).sum()/6


class TestWindows(unittest.TestCase):
    def test_layout_keeps_the_solid_and_fits_whole_windows(self):
        points, ground = block(np.random.default_rng(1))
        before = house(points, ground, .12, 40000)
        v, f, uv, stats, _ = add_windows(before, points, 60000)
        check_mesh(v.astype(np.float32), f, uv.astype(np.float32), solid=True)
        self.assertAlmostEqual(volume(v, f), volume(before[0], before[1]), places=4)
        layout = stats['facade_layout']
        self.assertEqual(layout['style'], 'windows_modern')
        self.assertEqual(len(layout['walls']), 4)
        self.assertEqual(stats['inferred_windows'], sum(w[7]*w[8] for w in layout['walls']))
        image = Image.new('RGB', (64, 64), (180, 180, 180))
        names, slots, detail, area = assign(v, f, uv, image, 'building', layout)
        chosen = slots == names.index('windows_modern')
        # No face crosses a storey limit, and the texture covers the planned walls.
        corners = v[f[chosen]]
        self.assertGreater(corners[:, :, 2].min(), min(w[5] for w in layout['walls'])-.01)
        self.assertLess(corners[:, :, 2].max(), max(w[6] for w in layout['walls'])+.01)
        planned = sum(w[4]*(w[6]-w[5]) for w in layout['walls'])
        self.assertAlmostEqual(area['windows_modern']/planned, 1, delta=.03)
        normal = np.cross(corners[:, 1]-corners[:, 0], corners[:, 2]-corners[:, 0])
        normal /= np.linalg.norm(normal, axis=1)[:, None]
        row = locate(layout, corners.mean(axis=1), normal)
        for i, wall in enumerate(layout['walls']):
            u, w = np.moveaxis(detail[chosen][row == i], 2, 0)
            self.assertAlmostEqual(np.ptp(u)*4, wall[7], delta=.05)
            self.assertAlmostEqual(np.ptp(w)*4, wall[8], delta=.05)
            self.assertAlmostEqual(w.min()*4, round(w.min()*4), delta=.01)

    def test_measured_wall_and_shed_get_no_windows(self):
        points, ground = block(np.random.default_rng(2), walls=('south',))
        model = house(points, ground, .12, 40000)
        layout = add_windows(model, points, 60000)[3]['facade_layout']
        self.assertEqual(len(layout['walls']), 3)
        self.assertTrue(all(abs(w[1]) > .5 or abs(w[1]+w[3]*w[4]) > .5 for w in layout['walls']))
        shed = points[(points[:, 0] < 5) & (points[:, 1] < 5)]
        near = ground[np.linalg.norm(ground[:, :2]-2.5, axis=1) < 12]
        inside = (near[:, 0] < 5.1) & (near[:, 1] < 5.1) & (near[:, 0] > -.1) & (near[:, 1] > -.1)
        self.assertNotIn('facade_layout', add_windows(house(shed, near[~inside], .12, 40000), shed, 60000)[3])

    def test_measured_balcony_leaves_its_bay_blank(self):
        rng = np.random.default_rng(6)
        points, ground = block(rng)
        balcony = np.c_[rng.uniform(1.5, 3., 900), rng.uniform(-.9, -.4, 900), rng.uniform(4.5, 5.6, 900)]
        points = np.vstack((points, balcony))
        layout = add_windows(house(points, ground, .12, 40000), points, 60000)[3]['facade_layout']
        south, = [w for w in layout['walls'] if w[2] > .99]
        self.assertTrue(south[9])
        columns = {cell % south[7] for cell in south[9]}
        self.assertLessEqual(max(columns), 1)
        self.assertTrue(all(not w[9] for w in layout['walls'] if w is not south))

    def test_a_small_budget_drops_walls_instead_of_growing(self):
        points, ground = block(np.random.default_rng(3))
        model = house(points, ground, .12, 40000)
        self.assertLessEqual(len(add_windows(model, points, len(model[1])+100)[1]), len(model[1])+100)
        self.assertIs(add_windows(model, points, len(model[1])), model)

    def test_cut_through_corners_edges_and_flat_faces(self):
        import trimesh
        box = trimesh.creation.box((2, 2, 2))
        v, f, _ = cut(box.vertices, box.faces, np.zeros((8, 2)), [-1, -.3, 0, .0011, 1, 5])
        check_mesh(v.astype(np.float32), f, np.zeros((len(v), 2), np.float32), solid=True)
        self.assertAlmostEqual(volume(v, f), 8, places=2)
        z = v[f][:, :, 2]
        self.assertFalse(((z.min(axis=1) < -.31) & (z.max(axis=1) > -.29)).any())

    def test_window_textures_repeat_and_have_glossy_glass(self):
        for kind in WINDOWS:
            detail, normal = map(np.asarray, texture(kind))
            glass = detail[..., 3] < 40
            self.assertTrue(.08 < glass.mean() < .4)
            self.assertLess(detail[glass][:, :3].mean(), .5*detail[~glass][:, :3].mean())
            self.assertLess(abs(detail[0].astype(int)-detail[-1]).mean(), 8)
            self.assertLess(abs(detail[:, 0].astype(int)-detail[:, -1]).mean(), 8)


class TestChimneys(unittest.TestCase):
    def test_chimney_is_square_and_ridge_and_dormer_stay(self):
        x, y = np.meshgrid(np.arange(0, 14, .2), np.arange(0, 9, .2))
        roof = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
        roof[:, 2] = 8-.8*abs(roof[:, 1]-4.5)
        plain, count = square_chimneys(roof)
        self.assertEqual(count, 0)
        self.assertIs(plain, roof)
        dormer = (abs(roof[:, 0]-10) < 1.6) & (abs(roof[:, 1]-2) < 1.1)
        roof[dormer, 2] = np.maximum(roof[dormer, 2], 7.6)
        stack = (abs(roof[:, 0]-4) < .35) & (abs(roof[:, 1]-6) < .35)
        roof[stack, 2] = 9.
        result, count = square_chimneys(roof)
        self.assertEqual(count, 1)
        near = (abs(result[:, 0]-4) < .7) & (abs(result[:, 1]-6) < .7)
        heights = result[near, 2]
        self.assertTrue(((abs(heights-9) < .01) | (abs(heights-(8-.8*abs(result[near, 1]-4.5))) < .1)).all())
        self.assertGreater((abs(heights-9) < .01).sum(), 7)


if __name__ == '__main__':
    unittest.main()
