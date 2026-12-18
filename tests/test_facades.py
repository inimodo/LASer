"""Regression cases for layered drone facades and nearby vegetation."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import laspy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from buildings import building_shell
from instances import classify_drone
from make_demo_las import write_demo
from project_cli import build
from test_buildings import samples


def facade_scan():
    """One tall building with a setback, projecting bay and four ledges."""
    roof, ground = samples()
    roof[:, 2] = 12.
    x, z = np.meshgrid(np.arange(4.5, 11.51, .1), np.arange(.6, 11.72, .1))
    bay = (x > 5.5) & (x < 7.8) & (z > 3.5) & (z < 6.5)
    front = np.c_[x.ravel(), np.where(bay, 3.45, 4.22).ravel(), z.ravel()]
    x, z = np.meshgrid(np.arange(8.6, 11.41, .1), np.arange(1, 11.5, .1))
    ledge = z % 2.6 < .45
    bands = np.c_[x[ledge], np.full(ledge.sum(), 2.85), z[ledge]]
    xyz = np.vstack([roof, front, bands, ground])
    xyz += np.random.default_rng(42).normal(0, .026, xyz.shape)
    labels = np.zeros(len(xyz), np.uint8)
    labels[:len(roof)] = 2
    labels[-len(ground):] = 1
    return xyz, labels, slice(len(roof)+len(front), -len(ground))


class TestFacades(unittest.TestCase):
    def assert_relief(self, vertices):
        for x, z, y in ((6.6, 5., 3.45), (6.6, 8., 4.22), (9.8, 8., 2.85), (9.8, 6., 4.22)):
            near = vertices[(abs(vertices[:, 0]-x) < .35) & (abs(vertices[:, 2]-z) < .17)
                            & (vertices[:, 1] < 6.)]
            self.assertTrue(len(near), (x, z))
            # The profile replaces the old curtain. No backing wall at y=4.
            np.testing.assert_allclose(near[:, 1], y, atol=.09)

    def test_return_depth_rotation_and_connected_edges(self):
        xyz, labels, _ = facade_scan()
        rotation = np.array([[.8, -.6], [.6, .8]])
        xyz[:, :2] = xyz[:, :2] @ rotation
        v, f, stats = building_shell(xyz[labels != 1], xyz[labels == 1], .12)
        self.assertGreater(stats['facade_samples'], 5000)
        self.assertTrue(.2 < stats['facade_coverage'] < .35)  # Only the front was scanned.
        v[:, :2] = v[:, :2] @ rotation.T
        self.assert_relief(v)
        edges = np.vstack((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]))
        unique, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
        self.assertLessEqual(counts.max(), 2)
        self.assertTrue((v[unique[counts == 1], 2] < 1).all())
        a, b, c = np.moveaxis(v[f], 1, 0)
        normals = np.cross(b-a, c-a)
        self.assertTrue((np.linalg.norm(normals, axis=1) > 1.e-9).all())
        front = (v[f, 1].max(axis=1) < 5) & (v[f, 0].min(axis=1) > 5) & (v[f, 0].max(axis=1) < 11)
        front &= v[f, 2].max(axis=1) < 11
        self.assertTrue(front.any())
        self.assertTrue((normals[front, 1] < 0).all())

    def test_roof_only_is_explicit_and_ignores_outliers(self):
        roof, ground = samples()
        outliers = np.array([[7, 3.1, 3.5], [7, 3.1, 2.5], [7, 3.1, 1.]])
        v, _, stats = building_shell(np.vstack((roof, outliers)), ground, .12)
        self.assertEqual(stats['facade_coverage'], 0.)
        self.assertEqual(stats['facade_samples'], 0)
        self.assertTrue(stats['inferred_walls'])
        self.assertGreaterEqual(v[:, 1].min(), 3.99)
        self.assertEqual(len(v), stats['roof_vertices']+stats['wall_edges'])

    def test_demo_wall_recess_projection_and_roof_edge(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'demo.las'
            write_demo(path)
            cloud = laspy.read(path)
        xyz = cloud.xyz - [400000, 5000000, 200]
        building = np.asarray(cloud.classification) == 6
        v, _, stats = building_shell(xyz[building], xyz[~building], .12)
        self.assertAlmostEqual(stats['roof_area_m2'], 64.)
        self.assertGreater(stats['facade_coverage'], .8)
        for x, z, y in ((6., 2.8, 3.35), (10., 2.8, 4.45), (8., 2.8, 4.), (6., 4.5, 4.)):
            front = v[(abs(v[:, 0]-x) < .35) & (abs(v[:, 2]-z) < .2) & (v[:, 1] < 6)]
            self.assertTrue(len(front))
            np.testing.assert_allclose(front[:, 1], y, atol=.02)

    def test_legacy_extrusion_still_available(self):
        xyz, labels, _ = facade_scan()
        v, _, stats = building_shell(xyz[labels != 1], xyz[labels == 1], .12, guided=False)
        self.assertEqual(stats['facade_samples'], 0)
        self.assertFalse((v[stats['roof_vertices']:, 2] > 1).any())

    def test_stacks_rejoin_roof_and_known_trees_are_protected(self):
        xyz, labels, bands = facade_scan()
        inferred, links = classify_drone(xyz, labels)
        self.assertTrue((inferred[bands] == 2).all())
        self.assertTrue(np.isin(np.arange(len(xyz))[bands], links[:, 0]).all())
        self.assertTrue((inferred[links[:, 1]] == 2).all())
        labels[bands] = 3
        self.assertTrue((classify_drone(xyz, labels)[0][bands] == 3).all())
        corrected, _ = classify_drone(xyz, labels, repair=True)
        self.assertTrue((corrected[bands] == 2).all())
        self.assertTrue((labels[bands] == 3).all())
        # A nearby hollow crown also has returns at several heights.
        tree = np.random.default_rng(5).normal(size=(1800, 3))
        tree = tree/np.linalg.norm(tree, axis=1)[:, None]*[1.15, 1.15, 3]+[8, 2., 6]
        corrected, _ = classify_drone(np.vstack((xyz, tree)), np.r_[labels, np.full(len(tree), 3)], repair=True)
        self.assertTrue((corrected[len(xyz):] == 3).all())

    def test_export_preserves_facade_across_tiles(self):
        import trimesh
        xyz, labels, _ = facade_scan()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cloud = laspy.create(point_format=3, file_version='1.2')
            offset = np.array([400000, 5200000, 100])
            cloud.header.offsets = offset
            cloud.header.scales = [.001]*3
            cloud.x, cloud.y, cloud.z = (xyz+offset).T
            cloud.classification = np.choose(labels, [1, 2, 6]).astype(np.uint8)
            cloud.red = np.where(labels == 0, 65535, 0).astype(np.uint16)
            cloud.write(root/'site.las')
            out = build(root/'site.las', 'scene-glb', output=root/'scene', tile_size=10, texture_size=256)
            data = json.loads((out/'manifest.json').read_text(encoding='utf-8'))
            self.assertEqual(data['building_mode'], 'Scan-guided walls')
            self.assertGreater(data['linked_facade_samples'], 0)
            self.assertNotIn('NKSR', data['reconstruction_counts'])
            self.assertEqual(data['reconstruction_counts']['Roof + fitted facade'], 1)
            house, = [a for a in data['assets'] if a['class'] != 'terrain']
            self.assertGreaterEqual(len(house['source_tiles']), 2)
            self.assertGreater(house['facade_coverage'], .2)
            scene = trimesh.load_scene(out/'scene.glb', process=False)
            mesh = scene.geometry[house['name']]
            texture = np.asarray(mesh.visual.material.baseColorTexture)
            self.assertTrue(np.any(texture[:, :, 0] == 255))
            local = mesh.vertices[:, [0, 2, 1]]*[1, -1, 1]
            self.assert_relief(local + (np.array(data['origin_lidar_xyz'])-offset))
