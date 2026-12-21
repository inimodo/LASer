"""Large multi-storey roofs, ornamental walls and Blender subcategory estimates."""
import unittest
from unittest.mock import patch

import numpy as np
import trimesh

from city_ai import classify
from city_categories import collection_path
from city_models import house, Incomplete
from city_quality import check_mesh, scan_support
from city_roofs import GradeIndex
from parallel_work import distribute_atlases, geometry_workers


class TestHalls(unittest.TestCase):
    def test_unlabeled_roof_only_tile_uses_nearby_ground(self):
        x, y = np.mgrid[0:54:.4, 0:54:.4].reshape(2, -1)
        ring = (x < 6) | (x > 48) | (y < 6) | (y > 48)
        ground = np.c_[x[ring], y[ring], np.zeros(ring.sum())]
        index = GradeIndex()
        index.add(ground, np.full(len(ground), 2))
        index.prepare()
        x, y = np.mgrid[17:37:.2, 17:37:.2].reshape(2, -1)
        roof = np.c_[x, y, 16+.1*x]
        labels, _ = classify(roof, np.ones(len(x)), index)
        self.assertGreater((labels == 2).mean(), .95)
        self.assertFalse((labels == 1).any())
        slope = .05*x
        np.testing.assert_array_equal(index.correct(roof, slope), slope)

    def test_stray_returns_below_ground_do_not_lift_the_site(self):
        rng = np.random.default_rng(12)
        x, y = np.mgrid[0:90:.3, 0:90:.3].reshape(2, -1)
        ground = np.c_[x, y, .01*x]
        strays = np.c_[rng.uniform(0, 90, (300, 2)), rng.uniform(-60, -15, 300)]
        xyz = np.vstack((ground, strays))
        index = GradeIndex()
        index.add(xyz, np.ones(len(xyz)))
        index.prepare()
        tile = xyz[(xyz[:, :2] > 30).all(axis=1) & (xyz[:, :2] < 60).all(axis=1)]
        labels, _ = classify(tile, np.ones(len(tile)), index)
        self.assertGreater((labels[tile[:, 2] > -1] == 1).mean(), .95)

    def test_detailed_hall_with_a_small_triangle_budget(self):
        x, y = np.mgrid[0:36:.15, 0:21:.15].reshape(2, -1)
        roof = np.c_[x, y, 12+.2*np.minimum(y, 21-y)+3*(abs(x-18) < 6)]
        x, z = np.mgrid[0:36:.1, .4:12:.12].reshape(2, -1)
        walls = np.c_[x, .25*(x%3 < 1)-.36*(z%4 < .25), z]
        xyz = np.vstack((roof, walls))
        x, y = np.mgrid[-4:40:.4, -4:25:.4].reshape(2, -1)
        ground = np.c_[x, y, .002*x][(x < 0) | (x > 36) | (y < 0) | (y > 21)]
        verts, faces, uv, stats, _ = house(xyz, ground, .075, 60000)
        self.assertGreater(stats['roof_grid_m'], .15)
        self.assertGreater(stats['facade_samples'], 5000)
        self.assertLessEqual(len(faces), 60000)
        v, f = check_mesh(verts.astype(np.float32), faces, uv, solid=True)
        self.assertGreater(scan_support(xyz, v, 'building', .075, .65, faces=f), .7)

    def test_wall_centers_are_supported_but_detached_samples_still_fail(self):
        box = trimesh.creation.box(extents=[10., 10., 10.])
        samples = np.array([[5., 0., 0.], [5., 1., 1.]])
        for offset, supported in [(0, True), (2, False)]:
            if supported:
                self.assertEqual(scan_support(samples, box.vertices, 'building', .075, .9, faces=box.faces), 1)
            else:
                with self.assertRaises(Incomplete):
                    scan_support(samples+[offset, 0, 0], box.vertices, 'building', .075, .9, faces=box.faces)

    def test_collection_estimates_use_measured_proportions(self):
        for kind, size, path in [
                ('vehicle', (4.4, 1.8, 1.45), ['Vehicles', 'Cars']),
                ('vehicle', (10., 2.5, 3.2), ['Vehicles', 'Buses']),
                ('vehicle', (7., 2.5, 2.45), ['Vehicles', 'Trucks']),
                ('vehicle', (5., 2., 2.3), ['Vehicles', 'Vans']),
                ('vehicle', (2., .8, 1.3), ['Vehicles', 'Motorcycles']),
                ('tree', (2., 2., 8.), ['Plants', 'Trees', 'Narrow crowns']),
                ('shrub', (6., 1., 1.4), ['Plants', 'Hedges']),
                ('road', (15., 8., 0.), ['Terrain', 'Roads', 'Wide roads']),
                ('pole', (.2, .2, 1.), ['Street furniture', 'Bollards'])]:
            with self.subTest(path=path):
                points = np.mgrid[0:1:11j, 0:1:9j, 0:1:11j].reshape(3, -1).T*size
                self.assertEqual(collection_path(kind, points, {}), path)

    def test_weighted_gpu_queue_and_nested_cpu_threads(self):
        from campus_core import cpu_threads
        jobs = distribute_atlases([{'class': 'terrain', 'triangles': 200}]*15, [(1, 42), (0, 84)])
        self.assertEqual([len(jobs[i]) for i in [0, 1]], [10, 5])
        self.assertEqual(sorted(jobs[0]+jobs[1]), list(range(15)))
        with patch('parallel_work.cpu_threads', return_value=16), patch('campus_core.os.process_cpu_count', return_value=16, create=True):
            with geometry_workers(8) as distribute:
                self.assertEqual(list(distribute(lambda _: cpu_threads(), range(8))), [4]*8)
            self.assertEqual(cpu_threads(), 16)
