"""Run inside Blender in background mode, with an embedded GLB as input."""
import sys

import bpy
from mathutils import Vector


def build(source, destination):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if 'FINISHED' not in bpy.ops.import_scene.gltf(filepath=source):
        raise RuntimeError('Blender could not import the reconstructed scene')
    scene = bpy.context.scene
    scene.unit_settings.system = 'METRIC'
    scene.unit_settings.scale_length = 1.0
    meshes = [obj for obj in scene.objects if obj.type == 'MESH']
    if not meshes:
        raise RuntimeError('No meshes were imported into Blender')
    bpy.ops.file.pack_all()
    if any(not img.packed_file for img in bpy.data.images if img.source == 'FILE'):
        raise RuntimeError('Blender could not pack all textures')

    # Frame the scan when opening the file, including for large local offsets.
    corners = [obj.matrix_world @ Vector(v) for obj in meshes for v in obj.bound_box]
    lo = Vector(tuple(map(min, zip(*corners))))
    hi = Vector(tuple(map(max, zip(*corners))))
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == 'VIEW_3D':
                view = area.spaces.active
                view.region_3d.view_location = (lo + hi) / 2
                view.region_3d.view_distance = max(1, (hi - lo).length * 1.2)
                view.clip_end = max(view.clip_end, view.region_3d.view_distance * 4)
                view.shading.color_type = 'TEXTURE'
    bpy.ops.object.select_all(action='DESELECT')
    if 'FINISHED' not in bpy.ops.wm.save_as_mainfile(filepath=destination):
        raise RuntimeError('Blender could not save the scene')


if __name__ == '__main__':
    build(*sys.argv[sys.argv.index('--') + 1:])
