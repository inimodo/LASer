from pathlib import Path
from unittest.mock import patch
import sys
import tempfile
import unittest

import laspy
import numpy as np
from pyproj import CRS
import rasterio
from rasterio.transform import from_origin

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from blend_input import capture
from test_buildings import samples


class TestProject(unittest.TestCase):
    def test_house_crosses_scan_and_image_boundaries(self):
        self._cross_boundaries(city=False)

    def test_city_uses_both_orthophotos_and_keeps_inferred_floor_neutral(self):
        # Exercise Windows-style process spawning, image caches and ordered
        # merging on CPU even when the test machine has no CUDA devices.
        import stage_worker
        original = stage_worker.bake

        def dual_cpu(args, work):
            args.acceleration = 'CPU'
            return original(args, work)

        with (patch('parallel_work.cuda_cards', return_value=[(0, 84), (1, 42)]),
              patch('stage_worker.bake', dual_cpu)):
            self._cross_boundaries(city=True)

    def _cross_boundaries(self, city):
        import trimesh
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            roof, ground = samples()
            points = np.vstack([roof, ground]) + [400000, 5200000, 100]
            header = laspy.LasHeader(point_format=3, version='1.2')
            header.add_crs(CRS.from_epsg(32633))
            header.offsets = [400000, 5200000, 100]
            header.scales = [.001]*3
            cloud = laspy.LasData(header)
            cloud.x, cloud.y, cloud.z = points.T
            cloud.classification = np.r_[np.full(len(roof), 6), np.full(len(ground), 2)].astype(np.uint8)
            cloud.green = np.full(len(points), 65535, np.uint16)
            scan = root / 'Häuser.las'
            cloud.write(scan)
            for i, color in enumerate(([255, 0, 0], [0, 0, 255])):
                with rasterio.open(root/f'tile_{i}.tif', 'w', driver='GTiff', width=100, height=150,
                                   count=3, dtype='uint8', crs='EPSG:32633',
                                   transform=from_origin(400000+10*i, 5200015, .1, .1)) as ds:
                    ds.write(np.broadcast_to(np.array(color, np.uint8)[:, None, None], (3, 150, 100)))
            scene = capture(scan, root, output=root/'scene', tile_size=10, texture_size=256, city=city)
            data = scene.report
            if city:
                self.assertEqual(data['atlas_device'], 'CPU + CPU')
            self.assertTrue(all(tile['used'] for tile in data['orthophotos']))
            house, = [a for a in data['assets'] if a['class'] == 'building']
            self.assertTrue(house['inferred_walls'])
            self.assertGreaterEqual(len(house['source_tiles']), 2)
            if city:
                # Only the floor stays gray. Walls get a plain tone and are listed as inferred.
                self.assertGreater(house['neutral_coverage'], 0)
                self.assertGreater(house['inferred_wall_color'], .2)
                self.assertTrue(np.all(scene.textures[house['name']][:, :, :3] == [184, 176, 163], axis=2).any())
            else:
                self.assertGreater(house['neutral_coverage'], .2)
                self.assertEqual(house['inferred_wall_color'], 0)
            self.assertGreater(house['orthophoto_coverage'], .1)
            mesh = scene.geometry[house['name']]
            texture = scene.textures[house['name']][:, :, :3]
            for sample in ([255, 0, 0], [0, 0, 255], [140, 140, 140]):
                self.assertTrue(np.all(texture == sample, axis=2).any(), sample)
            self.assertFalse(np.all(texture == [0, 255, 0], axis=2).any())
            self.assertAlmostEqual(mesh.bounds[0, 0], 4)
            self.assertAlmostEqual(mesh.bounds[1, 0], 12)
