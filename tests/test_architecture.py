"""Reproduce disconnected wings and repeated historic facade details without a survey file."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import laspy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from buildings import _perimeter, _split_junctions, building_shell
from facades import _denoise
from instances import ObjectIndex, _paired_seams, classify_drone
from stage_worker import read_info, run_stage


def university():
    """Sloped roofs around a courtyard, two flight gaps, a pediment and pilasters."""
    x, y = np.meshgrid(np.arange(-15, 136)/5, np.arange(-15, 106)/5)
    outer = (x >= 0) & (x <= 24) & (y >= 0) & (y <= 18)
    court = (x > 5) & (x < 19) & (y > 5) & (y < 13)
    ground = ~outer | court
    terrain = np.c_[x[ground], y[ground], .013*x[ground]]
    gap = ((x < 5.1) | (x > 18.9)) & (y > 4.8) & (y < 6.)
    hole = (x > 10) & (x < 11.6) & (y > 14) & (y < 15.6)
    top = ~ground & ~gap & ~hole
    pitch = np.minimum.reduce((x, 24-x, y, 18-y))
    z = 10 + .65*np.minimum(pitch, 5-pitch)
    entry = (x > 9) & (x < 15) & (y <= 3)
    z[entry] += 1.6-.42*abs(x[entry]-12)
    roof = np.c_[x[top], y[top], z[top]]
    u, h = np.meshgrid(np.arange(.15, 23.91, .1), np.arange(.6, 9.81, .12))
    d = .15-.32*((u % 2) < .53)-.4*((h > 7.5) & (h < 7.9))-.55*((u > 9) & (u < 15))
    front = np.c_[u.ravel(), d.ravel(), h.ravel()]
    t, h = np.meshgrid(np.arange(5.1, 18.9, .12), np.arange(.6, 9.81, .12))
    bay = (t > 10) & (t < 14) & (h > 4) & (h < 7)
    back = np.c_[t.ravel(), np.where(bay, 12.5, 13.16).ravel(), h.ravel()]
    xyz = np.vstack((roof, front, back, terrain))
    xyz += np.random.default_rng(42).normal(0, .018, xyz.shape)
    labels = np.zeros(len(xyz), np.uint8)
    labels[:len(roof)] = 2
    labels[-len(terrain):] = 1
    return xyz, labels


class TestArchitecture(unittest.TestCase):
    def assert_shell(self, building, ground):
        v, f, stats = building_shell(building, ground, .12)
        self.assertAlmostEqual(stats['roof_area_m2'], 24*18-14*8, delta=6)
        self.assertGreater(stats['roof_gap_fill_m2'], 10)
        self.assertGreater(stats['facade_samples'], 24000)
        self.assertLess(stats['facade_coverage'], .5)
        # No spanning triangles over measured courtyard ground.
        centers = v[f].mean(axis=1)
        self.assertFalse(((abs(centers[:, 0]-12) < 6) & (abs(centers[:, 1]-9) < 3)).any())
        # No open seams between the eaves and walls after edge subdivision.
        self.assertTrue((v[_perimeter(f), 2] < .6).all())
        for x, y, z in [(12, 12.5, 5), (10.25, -.72, 6), (11., -.4, 6), (8.2, -.17, 6)]:
            region = v[(abs(v[:, 0]-x) < .16) & (abs(v[:, 2]-z) < .18) & (abs(v[:, 1]-y) < 1.9)]
            self.assertTrue(len(region))
            self.assertAlmostEqual(np.median(region[:, 1]), y, delta=.12)

    def test_four_tile_repair_keeps_front_wing(self):
        xyz, labels = university()
        offset = np.array([400000, 5200000, 100])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cloud = laspy.create(point_format=3, file_version='1.2')
            cloud.header.offsets = offset
            cloud.header.scales = [.001]*3
            cloud.x, cloud.y, cloud.z = (xyz+offset).T
            # Explicitly label the entire facade as LAS high vegetation.
            cloud.classification = np.choose(labels, [5, 2, 6]).astype(np.uint8)
            cloud.write(root/'site.las')
            scan, tiles = root/'scan', root/'tiles'
            scan.mkdir()
            tiles.mkdir()
            run_stage('scan', scan, dict(scan=str(root/'site.las')))
            run_stage('tiles', tiles, dict(scan_folder=str(scan), tile_size=18, overlap=2, voxel=.12,
                                         max_points=400000, preview_tiles=0, segmentation='LAS + facade repair'))
            info = read_info(tiles)
            info['warnings'] = []
            args = SimpleNamespace(tiles_folder=tiles, tile_size=18, object_spacing=.6,
                                   voxel=.12, max_points=400000, building_mode='Scan-guided walls')
            index = ObjectIndex(list(map(tuple, info['keys'])), args, root)
            self.assertEqual(index.joined_wings, 1)
            (label, keys, pts, _, _, ground), = index.objects(info)
            self.assertEqual(label, 2)
            self.assertEqual(len(keys), 4)
            origin = np.asarray(info['origin_lidar_xyz'])-offset
            self.assert_shell(pts+origin, ground+origin)

    def test_unclassified_rotated_facade(self):
        xyz, labels = university()
        labels[labels == 2] = 0
        frame = np.array([[.8, -.6, 0.], [.6, .8, 0.], [0., 0., 1.]])
        points = xyz @ frame
        result, _ = classify_drone(points, labels)
        self.assertGreater((result[labels == 0] == 2).mean(), .98)
        v, _, stats = building_shell(points[result == 2], points[result == 1], .12)
        self.assertGreater(stats['facade_samples'], 24000)
        self.assertGreater(v[:, 2].max(), 12.)

    def test_long_front_keeps_all_five_cornices(self):
        # A long perimeter used to consume the wall budget horizontally
        # and skip the third ledge between successive height samples.
        x, y = np.meshgrid(np.arange(-4, 84.01, .25), np.arange(-4, 64.01, .25))
        edge = np.minimum.reduce((x, 80-x, y, 60-y))
        top = (edge >= 0) & (edge < 12)
        ground = np.c_[x[~top], y[~top], .01*x[~top]]
        z = 24+.5*np.minimum(edge, 12-edge)
        roof = np.c_[x[top], y[top], z[top]]
        u, h = np.meshgrid(np.arange(.1, 79.8, .13), np.arange(.8, 23.8, .15))
        depth = np.where((u % 3) < .57, -.35, .2)-.55*((h % 4) < .36)
        pts = np.vstack((roof, np.c_[u.ravel(), depth.ravel(), h.ravel()]))
        pts += np.random.default_rng(42).normal(0, .026, pts.shape)
        v, _, stats = building_shell(pts, ground, .12)
        wall = v[stats['roof_vertices']:].reshape(-1, stats['wall_edges'], 3)
        x, y, _ = wall[len(wall)//2].T
        face = wall[:, (x > 3) & (x < 77) & (y < 2)]
        baseline = np.median(face[:, :, 1], axis=0)
        for height in (4.2, 8.2, 12.2, 16.2, 20.2):
            band = abs(face[:, :, 2]-height) < .3
            depth = baseline-np.min(np.where(band, face[:, :, 1], np.inf), axis=0)
            self.assertGreater((depth > .3).mean(), .9)
            self.assertAlmostEqual(np.median(depth), .55, delta=.06)

    def test_measured_ground_blocks_a_short_roof_bridge(self):
        x, y = np.meshgrid(np.arange(51)/5, np.arange(31)/5)
        alley = (x > 4.2) & (x < 5.8)
        roof = np.c_[x[~alley], y[~alley], np.full((~alley).sum(), 7.)]
        ground = np.c_[x[alley], y[alley], np.zeros(alley.sum())]
        _, _, stats = building_shell(roof, ground, .12)
        self.assertEqual(stats['roof_sections'], 2)
        self.assertEqual(stats['roof_gap_fill_m2'], 0.)

    def test_preserve_disconnected_roofs_without_spanning_the_street(self):
        x, y = np.meshgrid(np.arange(21)/4, np.arange(21)/4)
        section = np.c_[x.ravel(), y.ravel(), np.full(x.size, 8.)]
        pts = np.vstack((section, section + [9, 0, 0]))
        v, f, stats = building_shell(pts, pts[:0], .12)
        self.assertEqual(stats['roof_sections'], 2)
        self.assertAlmostEqual(stats['roof_area_m2'], 50.)
        self.assertLess(np.ptp(v[f, 0], axis=1).max(), 1.)
        # Adjacent houses with a single matching edge remain separate.
        contacts = [(0, 1, 0, 1, col) for col in range(10)]
        self.assertFalse(list(_paired_seams(contacts, {}, int, .6)))

    def test_touching_at_one_corner_does_not_disable_fitting(self):
        v = np.array([[0, 0, 7], [1, 0, 7], [0, 1, 7], [-1, 0, 7], [0, -1, 7]])
        f = np.array([[0, 1, 2], [0, 3, 4]])
        xyz, faces = _split_junctions(v, f.copy(), _perimeter(f))
        np.testing.assert_array_equal(xyz[faces], v[f])
        self.assertEqual(len(np.unique(_perimeter(faces)[:, 0])), 6)

    def test_edge_filter_preserves_ledge_and_thin_pilaster(self):
        wall = np.zeros((20, 10))
        wall[:, 4:7] = .35
        wall[:, 1] = .22
        wall[[2, 5, 6, 13, 16], 4] = 0.
        wall[10] += .5
        fixed = _denoise(wall)
        np.testing.assert_allclose(fixed[10], wall[10])
        np.testing.assert_allclose(fixed[:, 1], wall[:, 1])
        np.testing.assert_allclose(fixed[:, 4], wall[:, 5])
