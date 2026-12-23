"""Integration with Blender's Python module in a separate environment, no graphics device required."""
import hashlib
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from blend_budget import MIB, mip_bytes
from scene_export import SceneExporter


@unittest.skipUnless(importlib.util.find_spec('bpy'), 'requires the separate Blender Python module')
class TestBlenderAPI(unittest.TestCase):
    def test_city_blender_welds_uv_seams_without_losing_loop_coordinates(self):
        import bpy
        import blender_export

        bpy.ops.wm.read_factory_settings(use_empty=True)
        corners = np.array([[4, 3, 2], [5, 3, 2], [4, 4, 2], [4, 3, 3]], np.float32)
        v = corners[[0, 2, 1, 0, 1, 3, 1, 2, 3, 2, 0, 3]]
        uv = np.arange(24, dtype=np.float32).reshape(-1, 2)/24.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'solid.npz'
            np.savez(path, verts=v, faces=np.arange(12).reshape(4, 3), uv=uv)
            obj = blender_export.create_object(bpy.context.scene, {}, 'street_lamp_00001', path,
                                               bpy.data.materials.new('Lamp'), semantic='street_lamp',
                                               collections=['Street furniture', 'Street lamps'])
        parent = bpy.context.scene.collection.children['Street furniture']
        self.assertEqual(obj.users_collection[0], parent.children['Street lamps'])
        self.assertEqual(len(obj.data.vertices), 4)
        self.assertEqual(len(obj.data.edges), 6)
        np.testing.assert_allclose([obj.data.vertices[i.vertex_index].co+obj.location for i in obj.data.loops], v)
        coords = np.empty(24, np.float32)
        obj.data.uv_layers.active.uv.foreach_get('vector', coords)
        np.testing.assert_allclose(coords.reshape(-1, 2), uv)

    def test_new_scene_and_legacy_recovery(self):
        import bpy
        import blender_export

        def invoke(executable, *args):
            blender_export.main(*args)

        def assert_open(path, expected_width):
            bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=True, use_scripts=False)
            viewports = [space for s in bpy.data.screens for area in s.areas
                         for space in area.spaces if space.type == 'VIEW_3D']
            self.assertTrue(viewports)
            self.assertTrue(all(v.shading.type == 'SOLID' and v.shading.color_type == 'VERTEX' for v in viewports))
            self.assertTrue(all(v.region_3d.view_distance < v.clip_end for v in viewports if v.region_3d))
            objects = bpy.context.scene.objects
            self.assertEqual(len(objects), 3)
            house = objects['building_00001']
            self.assertEqual(house.users_collection[0].name, 'Buildings')
            self.assertEqual(house['LASer reconstruction'], 'Roof + fitted facade')
            self.assertEqual(house['LASer wall scan support (%)'], 32.5)
            self.assertEqual(house['LASer facade samples'], 240)
            np.testing.assert_allclose(house.location, [101, 202, 7])
            np.testing.assert_allclose(house.matrix_world @ house.data.vertices[0].co, [100, 200, 7])
            self.assertEqual(len(house.data.polygons), 1)
            self.assertTrue(house.data.uv_layers.active)
            layer = house.data.color_attributes.active_color
            self.assertEqual((layer.data_type, layer.domain), ('BYTE_COLOR', 'POINT'))
            np.testing.assert_allclose(layer.data[0].color_srgb[:3], [1, 0, 0], atol=.01)
            np.testing.assert_allclose(layer.data[2].color_srgb[:3], [0, 0, 1], atol=.01)
            textures = [img for img in bpy.data.images if img.packed_file]
            self.assertEqual(len(textures), 2)
            for image in textures:
                self.assertEqual(tuple(image.size), (expected_width, expected_width))
            for obj in objects:
                nodes = obj.active_material.node_tree.nodes
                shader = next(n for n in nodes if n.type == 'BSDF_PRINCIPLED')
                self.assertTrue(shader.inputs['Base Color'].links[0].from_node.image.packed_file)
            return textures

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            with tempfile.TemporaryDirectory(dir=out) as spool, \
                    patch('scene_export.find_blender', return_value='bpy'), \
                    patch('scene_export.run_blender', side_effect=invoke), \
                    SceneExporter(out, Path(spool)) as writer:
                verts = np.array([[100, 200, 7], [102, 200, 7], [100, 204, 9]], np.float32)
                uv = np.array([[.25, .25], [.75, .25], [.25, .75]])
                image = Image.new('RGB', (512, 512), 'red')
                image.paste('blue', (0, 0, 512, 256))
                for i in range(3):
                    if i == 2:
                        image = Image.new('RGB', (512, 512), 'green')
                    writer.add(out/f'building_{i+1:05}', verts+[i*10, 0, 0], np.array([[0, 1, 2]]), uv, image,
                               metadata=dict(reconstruction='Roof + fitted facade', facade_coverage=.325,
                                             facade_samples=240))
                writer.finish()
                self.assertEqual(writer.blend_stats['duplicates_shared'], 1)
                self.assertFalse((Path(spool)/'scene.glb').exists())

            # Reopen after removal of all staging files. Recreate an older startup
            # workspace without vertex colors and preserve an untouched original.
            assert_open(out/'scene.blend', 512)
            legacy, safe = out/'legacy.blend', out/'safe.blend'
            for obj in bpy.context.scene.objects:
                obj.data.color_attributes.remove(obj.data.color_attributes.active_color)
            for screen in bpy.data.screens:
                for area in screen.areas:
                    if area.type == 'VIEW_3D':
                        area.spaces.active.shading.color_type = 'TEXTURE'
            bpy.ops.wm.save_as_mainfile(filepath=str(legacy))
            before = hashlib.sha256(legacy.read_bytes()).digest()
            blender_export.main('recover', legacy, safe, 1)
            self.assertEqual(hashlib.sha256(legacy.read_bytes()).digest(), before)
            textures = assert_open(safe, 304)
            self.assertLessEqual(sum(mip_bytes(*im.size) for im in textures), MIB)
            with self.assertRaises(FileExistsError):
                blender_export.main('recover', legacy, safe, 1)
            bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_surface_materials_share_groups_and_survive_recovery(self):
        import bpy
        import blender_export
        from surface_materials import assign

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            verts = np.array([[0, 0, 0], [4, 0, 0], [4, 0, 3], [0, 0, 3], [4, 4, 5], [0, 4, 5.]])
            faces = np.array([[0, 1, 2], [0, 2, 3], [3, 2, 4], [3, 4, 5]])
            uv = verts[:, :2]/4
            with tempfile.TemporaryDirectory(dir=out) as spool, \
                    patch('scene_export.find_blender', return_value='bpy'), \
                    patch('scene_export.run_blender', side_effect=lambda _, *args: blender_export.main(*args)), \
                    SceneExporter(out, Path(spool)) as writer:
                for i, color in enumerate(('gray', 'silver')):
                    image = Image.new('RGB', (256, 256), color)
                    writer.add(out/f'building_{i+1:05}', verts+[9*i, 0, 0], faces, uv, image,
                               surface=assign(verts, faces, uv, image, 'building'))
                writer.finish()
            blender_export.main('recover', out/'scene.blend', out/'safe.blend', 1)
            for name in ('scene.blend', 'safe.blend'):
                bpy.ops.wm.open_mainfile(filepath=str(out/name), load_ui=True, use_scripts=False)
                self.assertEqual({g.name for g in bpy.data.node_groups}, {'LASer plaster', 'LASer roof sheet'})
                self.assertTrue(all(i.packed_file for i in bpy.data.images if i.type == 'IMAGE'))
                self.assertEqual(len([i for i in bpy.data.images if i.packed_file]), 6)
                for obj in bpy.context.scene.objects:
                    mesh = obj.data
                    self.assertEqual([p.material_index for p in mesh.polygons], [0, 0, 1, 1])
                    self.assertEqual(mesh.uv_layers.active.name, 'UVMap')
                    self.assertIn('LASer detail', mesh.uv_layers)
                    for material in mesh.materials:
                        nodes = material.node_tree.nodes
                        shader = next(n for n in nodes if n.type == 'BSDF_PRINCIPLED')
                        for socket in ('Base Color', 'Roughness', 'Normal'):
                            self.assertEqual(shader.inputs[socket].links[0].from_node.type, 'GROUP')
                        self.assertEqual(nodes.active.type, 'TEX_IMAGE')
                        self.assertTrue(nodes.active.image.packed_file)
            bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_mixed_budget_and_shared_image_match_manifest(self):
        import bpy
        import blender_export

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            with tempfile.TemporaryDirectory(dir=out) as spool, \
                    patch('scene_export.find_blender', return_value='bpy'), \
                    patch('scene_export.run_blender', side_effect=lambda _, *args: blender_export.main(*args)), \
                    SceneExporter(out, Path(spool), blender_texture_budget_mib=1) as writer:
                verts = np.array([[0., 0., 1.], [1., 0., 1.], [0., 1., 1.]])
                assets = []
                for name, color in [('prop_00001', 'blue'), ('building_00001', 'blue'), ('terrain', 'red')]:
                    writer.add(out/name, verts, np.array([[0, 1, 2]]), verts[:, :2],
                               Image.new('RGB', (512, 512), color))
                    assets.append(dict(name=name, texture_size=512))
                writer.finish()
                writer.record_blender({'assets': assets})
            bpy.ops.wm.open_mainfile(filepath=str(out/'scene.blend'), load_ui=True, use_scripts=False)
            for asset in assets:
                obj = bpy.context.scene.objects[asset['name']]
                image = obj.active_material.node_tree.nodes.active.image
                self.assertEqual(image.size[0], asset['blender_texture_size'])
            self.assertEqual(assets[0]['blender_texture_size'], assets[1]['blender_texture_size'])
            self.assertEqual(assets[1]['blender_texture_size'], 2*assets[2]['blender_texture_size'])
            self.assertLessEqual(writer.blend_stats['estimated_texture_bytes'], MIB)
            bpy.ops.wm.read_factory_settings(use_empty=True)
