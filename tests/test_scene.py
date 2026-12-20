"""Scene round trips and an isolated worker smoke test using only generated data."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scene_export import SceneExporter, find_blender


class TestScenes(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.spool = self.out / 'spool'
        self.spool.mkdir()

    def add(self, exporter, name, x=0):
        verts = np.array([[x, 2, 4], [x+1, 2, 4], [x, 3, 5]], dtype=float)
        faces = np.array([[0, 1, 2]])
        uv = np.array([[0., 0.], [1., 0.], [0., 1.]])
        img = Image.new('RGB', (2, 2), (x, 90, 100))
        return exporter.add(self.out / name, verts, faces, uv, img)

    def test_blender_missing(self):
        with patch('scene_export.find_blender', return_value=None):
            with self.assertRaisesRegex(RuntimeError, 'LASER_BLENDER'):
                with SceneExporter(self.out, self.spool):
                    self.fail('Should fail before processing the scan')

    @unittest.skipUnless(find_blender(), 'needs Blender')
    def test_blender_reopen(self):
        import subprocess
        with SceneExporter(self.out, self.spool) as exporter:
            self.add(exporter, 'terrain')
            self.add(exporter, 'house', 70)
            scenes = exporter.finish()
        scene = self.out / scenes['blend']
        self.assertEqual(scene.name, 'scene.blend')
        self.assertFalse((self.out / 'scene.glb').exists())
        self.assertEqual(set(self.out.iterdir()), {scene, self.spool})
        check = """
import bpy
meshes = {obj.name: obj for obj in bpy.context.scene.objects if obj.type == 'MESH'}
if set(meshes) != {'terrain', 'house'}:
    raise RuntimeError('Unexpected scene contents')
for screen in bpy.data.screens:
    for area in screen.areas:
        if area.type == 'VIEW_3D':
            shading = area.spaces.active.shading
            if (shading.type, shading.color_type) != ('SOLID', 'VERTEX'):
                raise RuntimeError('Unsafe viewport startup')
for name, x in [('house', 70), ('terrain', 0)]:
    obj = meshes[name]
    if obj.data.color_attributes.active_color.data_type != 'BYTE_COLOR':
        raise RuntimeError('Missing vertex preview')
    points = [obj.matrix_world @ v.co for v in obj.data.vertices]
    if min(v.x for v in points) != x or max(v.z for v in points) != 5:
        raise RuntimeError('Unexpected mesh placement')
    images = [n.image for n in obj.active_material.node_tree.nodes if n.type == 'TEX_IMAGE']
    if not obj.data.uv_layers or not images or not all(i.packed_file for i in images):
        raise RuntimeError('Missing UV or packed texture')
"""
        subprocess.run([exporter.blender, '--background', '--factory-startup', str(scene),
                        '--python-exit-code', '1', '--python-expr', check], check=True)

    @unittest.skipUnless(all(importlib.util.find_spec(m)
                         for m in ['laspy', 'trimesh']),
                         'needs native worker dependencies')
    def test_scan_only_node(self):
        import laspy
        import trimesh
        from comfy_loader import node
        # Two disconnected patches, no RGB or imagery. Each occupies its own tile.
        scan = self.out / 'Gärten & two patches.LAS'
        header = laspy.LasHeader(point_format=0, version='1.2')
        header.offsets = [400000, 5000000, 100]
        las = laspy.LasData(header)
        x, y = np.meshgrid(np.arange(12) * .25, np.arange(12) * .25)
        las.x = 400000 + np.r_[x.ravel(), x.ravel()+40]
        las.y = 5000000 + np.tile(y.ravel(), 2)
        las.z = np.repeat([100., 103.], x.size)
        las.classification = np.full(x.size * 2, 2, dtype=np.uint8)
        las.write(scan)
        from blend_input import capture
        scene = capture(scan, output=self.out/'scene', texture_size=256, city=False)
        data = scene.report
        self.assertEqual(data['worker_python'], sys.version.split()[0])
        self.assertEqual(data['origin_lidar_xyz'], [400000, 5000000, 100])
        self.assertEqual(data['selected_tile_count'], 2)
        self.assertEqual(data['texture_source'], 'neutral_gray')
        self.assertEqual(data['scenes'], {'blend': 'scene.blend'})
        self.assertEqual(set(scene.geometry), {asset['name'] for asset in data['assets']})
        xyz = np.vstack([g.vertices for g in scene.geometry.values()])
        np.testing.assert_allclose([xyz.min(0), xyz.max(0)], [[0, 0, 0], [42.75, 2.75, 3]])

    @unittest.skipUnless(all(importlib.util.find_spec(m)
                         for m in ['laspy', 'lazrs', 'pyproj']),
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
        from blend_input import capture
        data = capture(scan, output=self.out/'scene', city=False, texture_size=256).report
        self.assertEqual(data['crs'], 'EPSG:32632')
        self.assertEqual(data['tiles_without_mesh'], [[1, 0]])
        self.assertEqual(data['assets'][0]['reconstruction'], 'Delaunay')
        self.assertEqual(data['scenes'], {'blend': 'scene.blend'})
