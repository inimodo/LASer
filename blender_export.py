"""Run inside Blender in background mode, with an embedded GLB as input."""
import sys

import bpy
from mathutils import Matrix, Vector


def organize(scene, meshes):
    """Give independently reconstructed objects useful pivots without moving the scene."""
    groups = {}
    for obj in meshes:
        kind = obj.name.split('_')[0]
        group = {'building': 'Buildings', 'tree': 'Trees', 'prop': 'Props'}.get(kind)
        if group:
            corners = [Vector(v) for v in obj.bound_box]
            lo = Vector(tuple(map(min, zip(*corners))))
            hi = Vector(tuple(map(max, zip(*corners))))
            pivot = (lo + hi) / 2
            pivot.z = lo.z
            if obj.data.users > 1:
                obj.data = obj.data.copy()
            obj.data.transform(Matrix.Translation(-pivot))
            obj.matrix_world = obj.matrix_world @ Matrix.Translation(pivot)
        else:
            group = 'Terrain' if 'terrain' in obj.name else 'Other'
        if group not in groups:
            collection = bpy.data.collections.new(group)
            scene.collection.children.link(collection)
            groups[group] = collection
        original = list(obj.users_collection)
        groups[group].objects.link(obj)
        for collection in original:
            collection.objects.unlink(obj)
    bpy.context.view_layer.update()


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
    organize(scene, meshes)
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
