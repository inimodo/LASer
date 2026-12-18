from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from buildings import building_shell
from instances import drone_labels, crowns


def samples():
    x, y = np.meshgrid(np.arange(0, 20, .25), np.arange(0, 15, .25))
    roof = (x >= 4) & (x <= 12) & (y >= 4) & (y <= 10)
    ground = np.c_[x[~roof], y[~roof], .04*x[~roof]]
    building = np.c_[x[roof], y[roof], 7-.35*np.abs(x[roof]-8)]
    return building, ground


class TestBuildings(unittest.TestCase):
    def test_pitched_roof_only_gets_grounded_outward_walls(self):
        roof, ground = samples()
        verts, faces, stats = building_shell(roof, ground, .12)
        self.assertTrue(stats['inferred_walls'])
        self.assertAlmostEqual(stats['roof_area_m2'], 48, places=2)
        triangles = verts[faces]
        normals = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
        walls = abs(normals[:, 2]) < 1e-8
        self.assertTrue((normals[~walls, 2] > 0).all())
        center = triangles[walls].mean(axis=1)-[8, 7, 0]
        self.assertTrue((np.sum(center*normals[walls], axis=1) > 0).all())
        self.assertAlmostEqual(verts[:, 2].max(), 7)
        base = verts[verts[:, 2] < 2]
        self.assertGreater(len(base), 40)
        np.testing.assert_allclose(base[:, 2], .04*base[:, 0]-.08, atol=.06)
        edges = np.sort(np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
        unique, counts = np.unique(edges, axis=0, return_counts=True)
        self.assertTrue((counts <= 2).all())
        self.assertTrue((verts[unique[counts == 1], 2] < 2).all())

    def test_rotated_outline_and_concave_roof(self):
        roof, ground = samples()
        rotation = np.array([[.8, -.6], [.6, .8]])
        roof[:, :2] = roof[:, :2] @ rotation
        ground[:, :2] = ground[:, :2] @ rotation
        v, _, stats = building_shell(roof, ground, .12)
        self.assertEqual(stats['footprint'], 'fitted rectangle')
        base = v[stats['roof_vertices']:, :2] @ rotation.T
        on_edge = np.minimum(abs(abs(base[:, 0]-8)-4), abs(abs(base[:, 1]-7)-3))
        self.assertLess(on_edge.max(), 1.e-6)
        roof, ground = samples()
        missing = (roof[:, 0] > 8) & (roof[:, 1] > 7)
        _, _, stats = building_shell(roof[~missing], ground, .12)
        self.assertEqual(stats['footprint'], 'sampled outline')
        self.assertLess(stats['roof_area_m2'], 38)

    def test_no_ground_does_not_invent_absolute_height(self):
        roof, ground = samples()
        for missing in (ground[:0], ground + [200, 300, 0]):
            vertices, _, stats = building_shell(roof, missing, .12)
            self.assertFalse(stats['inferred_walls'])
            self.assertGreater(vertices[:, 2].min(), 5)

    def test_drone_segmentation_respects_known_labels(self):
        roof, ground = samples()
        xyz = np.vstack((roof, ground))
        labels = np.zeros(len(xyz), np.uint8)
        labels[0] = 3
        inferred = drone_labels(xyz, labels)
        self.assertEqual(inferred[0], 3)
        self.assertGreater((inferred[:len(roof)] == 2).mean(), .92)
        self.assertGreater((inferred[len(roof):] == 1).mean(), .95)

    def test_touching_trees(self):
        x, y = np.meshgrid(np.arange(0, 10, .15), np.arange(0, 5, .15))
        z = 9-np.minimum((x-2.5)**2, (x-7.5)**2)*.5-(y-2.5)**2*.5
        points = np.c_[x.ravel(), y.ravel(), z.ravel()]
        parts = crowns(points)
        self.assertEqual(len(parts), 2)
        self.assertEqual(len(np.unique(np.concatenate(parts))), len(points))
