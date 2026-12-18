from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from blend_budget import DEFAULT_BUDGET_MIB, MIB, fit, mip_bytes, texture_plan
from recover_blend import recover


class TestBlendBudget(unittest.TestCase):
    def test_large_scene_uses_one_budget_across_all_images(self):
        plan = texture_plan([(2048, 2048)]*1000 + [(128, 128)]*400)
        self.assertGreater(plan['estimated_original_bytes'], 16 * 1024*MIB)
        self.assertLessEqual(plan['estimated_texture_bytes'], DEFAULT_BUDGET_MIB*MIB)
        self.assertEqual(plan['resized'], 1000)
        self.assertEqual(fit((128, 128), plan['max_edge_px']), (128, 128))
        self.assertEqual(fit((4096, 2048), 512), (512, 256))
        self.assertEqual(mip_bytes(4, 2), 4*(8+2+1))

    def test_full_quality_for_small_scenes_and_explicit_override(self):
        for sizes, budget in [([(1024, 1024)], 10), ([(4096, 4096)]*200, 0)]:
            plan = texture_plan(sizes, budget)
            self.assertEqual(plan['resized'], 0)
            self.assertEqual(plan['estimated_texture_bytes'], plan['estimated_original_bytes'])
        with self.assertRaises(ValueError):
            texture_plan([(512, 512)], -1)

    def test_recovery_uses_new_filename(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)/'Gärten & Hallen.blend'
            safe = path.with_name('Gärten & Hallen_safe.blend')
            path.write_bytes(b'original')
            safe.write_bytes(b'existing')
            with patch('recover_blend.find_blender', return_value='blender.exe'), \
                    patch('recover_blend.run_blender') as run:
                output = recover(path, 1024)
                self.assertEqual(output.name, 'Gärten & Hallen_safe_2.blend')
                run.assert_called_once_with('blender.exe', 'recover', path.resolve(), output, 1024)
            self.assertEqual(path.read_bytes(), b'original')
            self.assertEqual(safe.read_bytes(), b'existing')
