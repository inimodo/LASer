from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from pyproj import CRS
import rasterio
from rasterio.transform import from_origin

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from orthophoto import OrthophotoProjector
from raster_source import Raster, sources, world_transform, _external_metadata, _external_window


class TestImages(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def image(self, name, x, rgb, width=4):
        path = self.root / name
        with rasterio.open(path, 'w', driver='GTiff', width=width, height=4, count=3,
                           dtype='uint8', crs='EPSG:32633', transform=from_origin(x, 104, 1, 1)) as ds:
            ds.write(np.broadcast_to(np.array(rgb, np.uint8)[:, None, None], (3, 4, width)))
        return path

    def test_adjacent_mosaic_and_walls(self):
        self.image('b.tif', 204, [0, 0, 255])
        self.image('a.TIFF', 200, [255, 0, 0])
        self.image('far.tif', 400, [0, 255, 0])
        mosaic = OrthophotoProjector(self.root, 'EPSG:32633', (200, 100, 208, 104))
        p = np.array([[3.9, 2, 1], [4, 2, 1], [2, 2, 1], [10, 2, 1.]])
        n = np.array([[0, 0, 1]]*2 + [[1, 0, 0], [0, 0, 1]])
        colors, mask = mosaic.colors(p, n, p, np.array([200, 100, 0]), np.full_like(p, .5), .7)
        np.testing.assert_array_equal(mask, [1, 1, 0, 0])
        np.testing.assert_allclose(colors, [[1, 0, 0], [0, 0, 1], [.5]*3, [.5]*3])
        self.assertEqual([x['used'] for x in mosaic.report()], [True, True])
        mosaic.close()
        with self.assertRaisesRegex(ValueError, 'overlaps'):
            OrthophotoProjector(self.root, 'EPSG:32633', (0, 0, 1, 1))

    def test_sidecar_registration_with_external_reader(self):
        image = self.root / 'Graz-2022_TOP10cm_RGB_6922-25-1.ECW'
        image.touch()
        world = image.with_suffix('.eww')
        world.write_text('0.1\n0.02\n0.01\n-0.1\n500000.05\n5200000.95\n')
        image.with_suffix('.PRJ').write_text(CRS.from_epsg(32633).to_wkt('WKT1_ESRI'))
        np.testing.assert_allclose(world_transform(world)*(.5, .5), [500000.05, 5200000.95])
        with patch('raster_source._external_metadata', return_value=(self.root, {'size': [30000, 30000]})), \
                patch('raster_source._external_window') as window:
            window.return_value = (np.ones((1026, 1026, 3)), np.ones((1026, 1026), bool))
            ortho = OrthophotoProjector(self.root, 'EPSG:32633')
            p = np.array([[.05, .95, 4.], [.15, .97, 4.]])
            _, mask = ortho.colors(p, np.array([[0, 0, 1]]*2), p, np.array([500000, 5200000, 0]),
                                   np.zeros_like(p), .5)
            self.assertTrue(mask.all())
            window.assert_called_once_with(self.root, image, 0, 0, 1026, 1026)
            self.assertEqual(ortho.report()[0]['reader'], 'external GDAL')
            ortho.close()
        with patch('raster_source._gdal_bins', return_value=[]):
            with self.assertRaisesRegex(RuntimeError, 'LASER_GDAL_BIN'):
                Raster.open(*next(sources(image)))

    @unittest.skipUnless(shutil.which('gdal_translate') and shutil.which('gdalinfo'), 'needs GDAL CLI')
    def test_external_gdal_commands(self):
        # Exercise the external window protocol on a real TIFF. ECW decoding needs its own driver.
        image = self.image('orthophoto 1.tif', 200, [255, 0, 0])
        folder, info = _external_metadata(image, RuntimeError('test'))
        self.assertEqual(info['size'], [4, 4])
        colors, valid = _external_window(folder, image, 1, 1, 2, 2)
        self.assertEqual(colors.shape, (2, 2, 3))
        self.assertTrue(valid.all() and colors[:, :, 0].all())

    def test_interpolation_over_block_boundary(self):
        path = self.image('long.tif', 200, [0, 0, 0], 1026)
        with rasterio.open(path, 'r+') as ds:
            data = ds.read(1)
            data[:, 1024:] = 255
            ds.write(data, 1)
        p = np.array([[1023.75, 2, 0], [1024.25, 2, 0]])
        ortho = OrthophotoProjector(path, 'EPSG:32633')
        colors, _ = ortho.colors(p, np.array([[0, 0, 1]]*2), p, np.array([200, 100, 0]),
                                 np.zeros_like(p), .5)
        np.testing.assert_allclose(colors[:, 0], [.25, .75])
        ortho.close()
