"""Scene round trips and an isolated worker smoke test using only generated data."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scene_export import Glb, MODES, SceneExporter


class TestScenes(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.spool = self.out / 'spool'
        self.spool.mkdir()

    def add(self, exporter, name, x=0, lod=False):
        verts = np.array([[x, 2, 4], [x+1, 2, 4], [x, 3, 5]], dtype=float)
        faces = np.array([[0, 1, 2]])
        uv = np.array([[0., 0.], [1., 0.], [0., 1.]])
        img = Image.new('RGB', (2, 2), (x, 90, 100))
        return exporter.add(self.out / name, verts, faces, uv, img, lod=lod)

    def test_selective_exports(self):
        expected = {
            'scene-glb': {'scene.glb'},
            'scene-obj': {'scene.obj', 'scene.mtl', 'part.png'},
            'tiles-glb': {'part.glb'},
            'tiles-obj': {'part.obj', 'part.mtl', 'part.png'},
        }
        expected['tiles'] = expected['tiles-obj'] | expected['tiles-glb']
        expected['all'] = set.union(*expected.values())
        for mode in MODES:
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as td:
                self.out = Path(td)
                with SceneExporter(self.out, self.spool, mode) as exporter:
                    files = self.add(exporter, 'part')
                    scenes = exporter.finish()
                self.assertEqual({p.name for p in self.out.iterdir()}, expected[mode])
                self.assertEqual(set(files.values()) | set(scenes.values()),
                                 {p for p in expected[mode] if not p.endswith('.mtl')})

    def test_glb_limit(self):
        with self.assertRaisesRegex(ValueError, 'tiles-glb'):
            Glb.check_size(2**32)

    @unittest.skipUnless(importlib.util.find_spec('trimesh'), 'needs worker dependencies')
    def test_scene_round_trip(self):
        import trimesh
        with SceneExporter(self.out, self.spool, 'all') as exporter:
            self.add(exporter, 'terrain')
            self.add(exporter, 'house', 70)
            self.add(exporter, 'house_LOD1', 70, lod=True)
            scenes = exporter.finish()
        glb = trimesh.load_scene(self.out / scenes['glb'], process=False)
        obj = trimesh.load_scene(self.out / scenes['obj'], process=False)
        self.assertEqual(set(glb.geometry), {'terrain', 'house'})
        self.assertEqual(set(obj.geometry), set(glb.geometry))
        for name, x in [('house', 70), ('terrain', 0)]:
            g, o = glb.geometry[name], obj.geometry[name]
            np.testing.assert_allclose(o.bounds, [[x, 2, 4], [x+1, 3, 5]])
            np.testing.assert_allclose(g.vertices, o.vertices[:, [0, 2, 1]] * [1, 1, -1])
            np.testing.assert_allclose(g.visual.uv, o.visual.uv)
            for image in (g.visual.material.baseColorTexture, o.visual.material.image):
                self.assertEqual(image.getpixel((0, 0)), (x, 90, 100))

    @unittest.skipUnless(os.name != 'nt' and all(importlib.util.find_spec(m)
                         for m in ['laspy', 'open3d', 'xatlas', 'trimesh']),
                         'needs native Linux/macOS worker dependencies')
    def test_scan_only_node(self):
        import laspy
        import trimesh
        spec = importlib.util.spec_from_file_location('laser_node', ROOT / '__init__.py')
        node = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(node)
        # Two disconnected patches, no RGB or imagery. Each occupies its own tile.
        scan = self.out / 'two patches.LAS'
        header = laspy.LasHeader(point_format=0, version='1.2')
        header.offsets = [400000, 5000000, 100]
        las = laspy.LasData(header)
        x, y = np.meshgrid(np.arange(12) * .25, np.arange(12) * .25)
        las.x = 400000 + np.r_[x.ravel(), x.ravel()+40]
        las.y = 5000000 + np.tile(y.ravel(), 2)
        las.z = np.repeat([100., 103.], x.size)
        las.classification = np.full(x.size * 2, 2, dtype=np.uint8)
        las.write(scan)
        paths = types.SimpleNamespace(get_output_directory=lambda: str(self.out))
        with patch.dict(sys.modules, folder_paths=paths):
            result = node.LASerScene().run(str(scan), 'scene-glb', 'Poisson', sys.executable)
        manifest, directory, scene = map(Path, result['result'])
        data = json.loads(manifest.read_text())
        self.assertEqual(data['origin_lidar_xyz'], [400000, 5000000, 100])
        self.assertEqual(data['selected_tile_count'], 2)
        self.assertEqual(data['texture_source'], 'neutral_gray')
        self.assertEqual(data['scenes'], {'glb': scene.name})
        self.assertEqual(set(directory.iterdir()), {manifest, scene})
        loaded = trimesh.load_scene(scene)
        self.assertEqual(set(loaded.geometry), {asset['name'] for asset in data['assets']})
        np.testing.assert_allclose(loaded.bounds, [[0, 0, -2.75], [42.75, 3, 0]])

    @unittest.skipUnless(all(importlib.util.find_spec(m)
                         for m in ['laspy', 'lazrs', 'open3d', 'xatlas', 'pyproj']),
                         'needs LAZ and worker dependencies')
    def test_laz_cli_sparse_edge(self):
        import laspy
        from pyproj import CRS
        import subprocess
        scan = self.out / 'terrain.laz'
        header = laspy.LasHeader(point_format=0, version='1.2')
        header.add_crs(CRS.from_epsg(32632))
        header.offsets = [400000, 5000000, 100]
        las = laspy.LasData(header)
        x, y = np.meshgrid(np.arange(12) * .25, np.arange(12) * .25)
        # Second tile is a single line. It should not abort the good tile.
        las.x = 400000 + np.r_[x.ravel(), np.repeat(40., 70)]
        las.y = 5000000 + np.r_[y.ravel(), np.arange(70) * .25]
        las.z = np.full(x.size + 70, 100.)
        las.classification = np.full(x.size + 70, 2, dtype=np.uint8)
        las.write(scan)
        subprocess.run([sys.executable, str(ROOT / 'worker.py'), '--scan', str(scan)],
                       cwd=self.out, check=True)
        manifest, = (self.out / 'output').glob('run_*/manifest.json')
        data = json.loads(manifest.read_text())
        self.assertEqual(data['status'], 'complete')
        self.assertEqual(data['crs'], 'EPSG:32632')
        self.assertEqual(data['tiles_without_mesh'], [[1, 0]])
        self.assertEqual(data['assets'][0]['reconstruction'], 'Delaunay')
        self.assertTrue((manifest.parent / 'scene.glb').is_file())
