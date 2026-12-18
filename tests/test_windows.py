"""Platform selection without overriding pathlib's view of the test host."""
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import scene_export
import worker

spec = importlib.util.spec_from_file_location('laser_node', ROOT / '__init__.py')
node = importlib.util.module_from_spec(spec)
spec.loader.exec_module(node)


class TestWindows(unittest.TestCase):
    def test_worker_selection(self):
        with patch.object(node, 'os', types.SimpleNamespace(name='nt')):
            mode = node._compact_worker_mode
            self.assertEqual(mode('Poisson', ''), 'native')
            self.assertEqual(mode('Poisson', r'C:\User Files\Scripts\python.exe'), 'native')
            self.assertEqual(mode('NKSR', ''), 'WSL2')
            self.assertEqual(mode('Poisson', '/home/user/campus-env/bin/python'), 'WSL2')

    def test_installer_location(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / 'Local AppData'
            win = types.SimpleNamespace(name='nt', environ={'LOCALAPPDATA': str(root)})
            installed = root / 'LASer' / 'worker-3.15.3' / 'Scripts' / 'python.exe'
            installed.parent.mkdir(parents=True)
            installed.touch()
            with patch.object(node, 'os', win):
                self.assertEqual(node._native_worker(), installed)

    def test_cli_preserves_explicit_ai(self):
        with patch.object(worker, 'os', types.SimpleNamespace(name='nt')):
            for flags, result in [([], ('Poisson', 'cpu')), (['--method', 'NKSR'], ('NKSR', 'cuda'))]:
                with patch.object(sys, 'argv', ['worker.py', '--scan', 'test.las', *flags]):
                    args = worker.parse()
                    self.assertEqual((args.method, args.device), result)

    def test_blender_msi_locations(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td) / 'Program Files'
            for version in ('4.3', '4.10', '3.6'):
                exe = folder / 'Blender Foundation' / f'Blender {version}' / 'blender.exe'
                exe.parent.mkdir(parents=True)
                exe.touch()
            win = types.SimpleNamespace(name='nt', getenv={'ProgramFiles': str(folder)}.get)
            with patch.object(scene_export, 'os', win), patch('scene_export.shutil.which', return_value=None):
                self.assertEqual(Path(scene_export.find_blender()).parent.name, 'Blender 4.10')

    def test_blender_override(self):
        with patch.dict(os.environ, LASER_BLENDER='"D:\\My Apps\\blender.exe"'), \
                patch('scene_export.shutil.which', return_value='custom') as which:
            self.assertEqual(scene_export.find_blender(), 'custom')
            which.assert_called_once_with(r'D:\My Apps\blender.exe')
