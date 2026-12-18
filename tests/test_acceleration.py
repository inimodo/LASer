import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from campus_core import raster_surface


class TestAtlas(unittest.TestCase):
    def test_required_cuda_never_silently_switches(self):
        from unittest.mock import patch
        from acceleration import TextureRasterizer
        with patch.dict(sys.modules, warp=None):
            with self.assertRaisesRegex(RuntimeError, 'CUDA atlas baking unavailable'):
                TextureRasterizer('CUDA required')
            self.assertEqual(TextureRasterizer('Auto').name, 'CPU')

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
