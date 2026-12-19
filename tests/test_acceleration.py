import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from campus_core import raster_surface


class TestAtlas(unittest.TestCase):
    def test_required_cuda_never_silently_switches(self):
        from acceleration import TextureRasterizer
        with patch.dict(sys.modules, warp=None):
            with self.assertRaisesRegex(RuntimeError, 'CUDA atlas baking unavailable'):
                TextureRasterizer('CUDA required')
            self.assertEqual(TextureRasterizer('Auto').name, 'CPU')

    def test_building_texture_size(self):
        from stage_worker import texture_resolution
        points = np.array([[0, 0, 0], [24., 18., 10.]])
        building = {'class': 'building', 'source_tiles': [[0, 0]]}
        for size in (256, 2048, 4096, 8192):
            self.assertEqual(texture_resolution(building, points, size, True), size)
        self.assertEqual(texture_resolution(building, points/4, 4096, True), 1024)
        for asset in ({'class': 'terrain'}, {**building, 'class': 'vegetation'}):
            self.assertEqual(texture_resolution(asset, points, 8192, True), 2048)
            self.assertEqual(texture_resolution(asset, points, 4096, False), 4096)

    def test_bands_match_single_bake_including_gutters_and_coverage(self):
        from worker import bake_texture
        v = np.array([[0., 0, 0], [1., 0, 0], [1., 1., 0]])
        geometry = (v, np.array([[0, 1, 2]]), v[:, :2]*.75)
        args = (geometry, v, np.eye(3), np.zeros(3, bool), np.zeros(3), 64, None, v)

        class Ortho:
            def colors(self, points, normals, support, origin, colors, tolerance):
                hit = points[:, 1] > .25
                colors[hit] = points[hit]
                return colors, hit

        expected, stats = bake_texture(*args, ortho=Ortho())
        with patch('worker.ATLAS_BAND_PIXELS', 7*64):
            image, result = bake_texture(*args, ortho=Ortho())
        np.testing.assert_array_equal(np.asarray(image), np.asarray(expected))
        self.assertGreater(result['orthophoto_coverage'], 0)
        self.assertGreater(result['neutral_coverage'], 0)
        self.assertEqual(result, stats)

    @unittest.skipUnless(importlib.util.find_spec('warp'), 'NVIDIA Warp extension unavailable')
    def test_scan_color_index_matches_cpu_including_misses(self):
        from acceleration import ColorLookup
        from cuda_atlas import SampleIndex
        import warp as wp

        rng = np.random.default_rng(42)
        queries = rng.uniform(0, 20, (10000, 3)).astype(np.float32)
        points = rng.uniform(0, 20, (5000, 3)).astype(np.float32)
        reference = ColorLookup(points, None)
        for device in ['cpu'] + wp.get_cuda_devices():
            index = SampleIndex(points, device)
            for radius in (.75, 1.6):
                expected = reference.query(queries, radius)
                self.assertTrue((expected < 0).any())
                np.testing.assert_array_equal(index.query(queries, radius), expected)
            # Even without a GPU, run the mixed search on the Warp CPU backend.
            with patch('acceleration.TextureRasterizer') as rasterizer:
                rasterizer.device.is_cuda = True
                lookup = ColorLookup(points, rasterizer)
                lookup.gpu = index
                np.testing.assert_array_equal(lookup.query(queries, np.inf), reference.query(queries, np.inf))
                self.assertGreater(lookup.cuda_hits, 0)
                self.assertLess(lookup.cuda_hits, len(queries))
                rasterizer._unavailable.assert_not_called()

    @unittest.skipUnless(importlib.util.find_spec('warp'), 'NVIDIA Warp extension unavailable')
    def test_warp_kernel_matches_reference(self):
        from cuda_atlas import rasterize
        import warp as wp

        v = np.array([[0, 0, 0], [1, 0, 1], [1, 1, 0], [0, 1, 2.]])
        f = np.array([[0, 1, 2], [0, 2, 3], [0, 0, 0]])
        uv = v[:, :2]*.75
        expected = raster_surface(v, f, uv, 64, return_normals=True)
        for device in ['cpu'] + wp.get_cuda_devices():
            p, valid, n = rasterize(v, f, uv, 64, device)
            np.testing.assert_array_equal(valid, expected[1])
            np.testing.assert_allclose(p, expected[0], atol=1e-5)
            np.testing.assert_allclose(n, expected[2], atol=1e-5)
            for start, rows in ((0, 11), (11, 42), (53, 11)):
                part = rasterize(v, f, uv, 64, device, row_start=start, rows=rows)
                for band, full in zip(part, expected):
                    np.testing.assert_allclose(band, full[start:start+rows], atol=1e-5)
