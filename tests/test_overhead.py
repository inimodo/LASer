"""Cranes and strays leave the scene. Solid towers and trees stay. Terrain has no gaps."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

import comfy_loader  # noqa: F401
from city_models import Incomplete, terrain
from city_quality import GroundIndex, check_mesh
from ground_fill import GroundFill
from instances import tile_path
from overhead import Overhead, relabel


def plane(rng, x, y, z, n):
    return np.c_[rng.uniform(*x, n), rng.uniform(*y, n), np.full(n, float(z))]


def site(rng):
    """Street, a 12 m roof and a solid 3 m lift tower that hides the roof below it."""
    street, roof = plane(rng, (0, 60), (0, 30), 0, 60000), plane(rng, (20, 40), (5, 25), 12, 14000)
    street = street[~((abs(street[:, 0]-30) < 10) & (abs(street[:, 1]-15) < 10))]
    roof = roof[~((abs(roof[:, 0]-30) < 1.5) & (abs(roof[:, 1]-20) < 1.5))]
    return street, roof, plane(rng, (28.5, 31.5), (18.5, 21.5), 20, 500)


def tiles(xyz, labels=None):
    for i in range(2):
        use = (xyz[:, 0] >= i*30-3) & (xyz[:, 0] < i*30+33)
        yield (i, 0), xyz[use], None if labels is None else labels[use]


class TestOverhead(unittest.TestCase):
    def test_crane_is_found_before_classification_and_solids_stay(self):
        rng = np.random.default_rng(3)
        solid = np.vstack(site(rng))
        jib = plane(rng, (4, 50), (9, 10.6), 38, 1800)
        mast = np.c_[rng.uniform(4, 5.6, (900, 1)), rng.uniform(9, 10.6, (900, 1)), rng.uniform(.8, 38, 900)]
        xyz = np.vstack((solid, jib, mast))
        found = Overhead(tiles(xyz), 30)
        mask = found.mask(xyz)
        n = len(solid)
        self.assertEqual(len(found.parts), 1)
        self.assertGreater(mask[n:n+1800].mean(), .99)
        self.assertGreater(mask[n+1800:].mean(), .95)
        self.assertLess(mask[:n].sum(), 5)
        self.assertFalse(Overhead(tiles(solid), 30).mask(solid).any())

    def test_labels_separate_cables_from_slender_trees(self):
        rng = np.random.default_rng(4)
        street = plane(rng, (0, 60), (0, 30), 0, 60000)
        cable = plane(rng, (5, 50), (20, 20.4), 8, 600)
        crown = np.c_[rng.uniform(40, 42, (700, 1)), rng.uniform(5, 7, (700, 1)), rng.uniform(7, 10, 700)]
        xyz = np.vstack((street, cable, crown)).astype(np.float32)
        labels = np.repeat(np.array([1, 2, 3], np.uint8), [60000, 600, 700])
        self.assertFalse(Overhead(tiles(xyz), 30).mask(xyz).any())
        with tempfile.TemporaryDirectory() as td:
            for key, p, kind in tiles(xyz, labels):
                np.savez(tile_path(td, key), xyz=p, labels=kind, facade_links=np.array([[0, 0]]))
            parts = relabel(td, [(0, 0), (1, 0)], 30)
            self.assertEqual(sum(map(len, parts)), 600)
            for key, p, before in tiles(xyz, labels):
                with np.load(tile_path(td, key)) as tile:
                    np.testing.assert_array_equal(tile['labels'], np.where(before == 2, 0, before))


class TestGroundFill(unittest.TestCase):
    def build(self, xyz, labels, keys):
        surfaces = {}
        with tempfile.TemporaryDirectory() as td:
            for key in keys:
                low = np.array(key)*20.-3
                use = ((xyz[:, :2] >= low) & (xyz[:, :2] < low+26)).all(axis=1)
                np.savez(tile_path(td, key), xyz=xyz[use].astype(np.float32), labels=labels[use])
            fill = GroundFill(td, keys)
            for key in keys:
                with np.load(tile_path(td, key)) as tile:
                    p = tile['xyz'][tile['labels'] == 1]
                surfaces[key] = list(terrain(p, np.zeros(len(p), bool), key, 20, .12, 60000, None, fill.at(key)))
        return surfaces

    def test_gap_across_a_tile_edge_is_closed_without_a_step(self):
        rng = np.random.default_rng(5)
        xyz = plane(rng, (0, 40), (0, 20), 0, 40000)
        xyz[:, 2] = .06*xyz[:, 0]
        van = (abs(xyz[:, 0]-20) < 3) & (abs(xyz[:, 1]-10) < 2)
        cut = xyz[:, 1] > 8-.3*xyz[:, 0]  # the scan ends along a slanted edge
        xyz[van, 2] += 2
        labels = np.where(van, 4, 1)
        keep = cut | van
        result = self.build(xyz[keep], labels[keep], [(0, 0), (1, 0)])
        edges = []
        for key, parts in result.items():
            (_, v, f, uv, stats, _), = parts
            check_mesh(v.astype(np.float32), f, uv.astype(np.float32), solid=False)
            error = abs(v[:, 2]-.06*v[:, 0])
            inside = v[:, 1] > 8-.3*v[:, 0]
            self.assertLess(error[inside].max(), .04)
            self.assertLess(error.max(), .08)  # the outer rim has returns on one side only
            self.assertGreater(stats['inferred_ground_m2'], 8)
            self.assertEqual(len(stats['measured_faces']), len(f))
            side = v[abs(v[:, 0]-20) < 1.e-6]
            edges.append(side[side[:, 1].argsort()])
            # Nothing is invented beyond the edge of the scan.
            self.assertGreater((v[:, 1]-(8-.3*v[:, 0])).min(), -1.8)
        np.testing.assert_allclose(edges[0][:, 1], edges[1][:, 1])
        np.testing.assert_allclose(edges[0][:, 2], edges[1][:, 2], atol=.02)

    def test_inferred_ground_cannot_support_an_object(self):
        import trimesh
        cube = trimesh.creation.box()
        v = np.array([[-2, -2, 0], [2, -2, 0], [2, 2, 0], [-2, 2, 0], [9, 9, 0], [9, 8, 0]], np.float32)
        f = np.array([[0, 1, 2], [0, 2, 3], [2, 5, 4]])
        for measured, supported in [([True]*3, True), ([False, False, True], False)]:
            with tempfile.TemporaryDirectory() as td:
                np.savez(Path(td)/'g.npz', verts=v, faces=f, measured=np.array(measured))
                index = GroundIndex(Path(td))
                index.add('g', (0, 0), v)
                if supported:
                    self.assertEqual(index.contact([(0, 0)], cube.vertices, cube.faces), 'g')
                else:
                    with self.assertRaises(Incomplete):
                        index.contact([(0, 0)], cube.vertices, cube.faces)


if __name__ == '__main__':
    unittest.main()
