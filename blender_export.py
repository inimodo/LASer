"""Build or recover a LASer scene in background Blender, without drawing the file."""
from collections import defaultdict
import json
from pathlib import Path
import struct
import sys

import bpy
from mathutils import Vector
import numpy as np

# Blender runs --python scripts without adding their parent to sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from blend_budget import building_image, describe, fit, image_limit, texture_plan, record_textures


DETAIL_UV = 'LASer detail'


def create_object(scene, groups, name, geometry, material, semantic=None, collections=None):
    """Import one indexed Z-up mesh at a time, keeping each object's pivot local."""
    with np.load(geometry, allow_pickle=False) as arrays:
        vertices = np.ascontiguousarray(arrays['verts'], dtype=np.float32)
        indices = np.ascontiguousarray(arrays['faces'], dtype=np.int32).ravel()
        uvs = np.ascontiguousarray(arrays['uv'], dtype=np.float32)
        detail = arrays['detail_uv'].ravel() if 'detail_uv' in arrays else None
        slots = arrays['slots'].astype(np.int32) if 'slots' in arrays else None
    group = {'building': 'Buildings', 'tree': 'Trees', 'prop': 'Props'}.get(name.split('_')[0])
    loop_uv = uvs[indices]
    if semantic:
        group = {'building': 'Buildings', 'tree': 'Trees', 'shrub': 'Shrubs', 'vehicle': 'Vehicles',
                 'fence': 'Fences', 'street_lamp': 'Street lamps', 'pole': 'Poles', 'sign': 'Signs',
                 'road': 'Roads', 'ground': 'Terrain'}[semantic]
        # UV charts share positions. Blender stores UVs per loop, so keep
        # a single connected mesh even at the roof/floor and radial seams.
        vertices, remap = np.unique(vertices, axis=0, return_inverse=True)
        indices = remap.ravel()[indices].astype(np.int32)
    pivot = np.zeros(3, dtype=np.float32)
    if group and semantic not in ('ground', 'road'):
        lo, hi = vertices.min(axis=0), vertices.max(axis=0)
        pivot[:2] = (lo[:2]+hi[:2])*.5
        pivot[2] = lo[2]
        vertices -= pivot
    elif not group:
        group = 'Terrain' if 'terrain' in name else 'Other'
    parent = scene.collection
    path = ()
    for label in collections or [group]:
        path += (label,)
        if path not in groups:
            groups[path] = bpy.data.collections.new(label)
            parent.children.link(groups[path])
        parent = groups[path]

    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(vertices))
    mesh.vertices.foreach_set('co', vertices.ravel())
    mesh.loops.add(len(indices))
    mesh.loops.foreach_set('vertex_index', indices)
    mesh.polygons.add(len(indices)//3)
    mesh.polygons.foreach_set('loop_start', np.arange(0, len(indices), 3, dtype=np.int32))
    mesh.update(calc_edges=True)
    layer = mesh.uv_layers.new(name='UVMap', do_init=False)
    layer.uv.foreach_set('vector', loop_uv.ravel())
    if detail is not None:
        extra = mesh.uv_layers.new(name=DETAIL_UV, do_init=False)
        extra.uv.foreach_set('vector', detail)
        mesh.uv_layers.active = mesh.uv_layers['UVMap']
        mesh.uv_layers['UVMap'].active_render = True
    for entry in material if isinstance(material, list) else [material]:
        mesh.materials.append(entry)
    if slots is not None:
        mesh.polygons.foreach_set('material_index', slots)
    obj = bpy.data.objects.new(name, mesh)
    obj.location = pivot
    parent.objects.link(obj)
    return obj


def surface_group(kind, folder):
    """One shared node group per material kind. An edit applies to the whole scene."""
    name = f'LASer {kind.replace("_", " ")}'
    group = bpy.data.node_groups.get(name)
    if group:
        return group
    group = bpy.data.node_groups.new(name, 'ShaderNodeTree')
    group.interface.new_socket('Color', in_out='INPUT', socket_type='NodeSocketColor')
    for socket, kind_of in (('Color', 'Color'), ('Roughness', 'Float'), ('Normal', 'Vector')):
        group.interface.new_socket(socket, in_out='OUTPUT', socket_type='NodeSocket'+kind_of)
    nodes, links = group.nodes, group.links

    def node(kind_of, x, y):
        made = nodes.new(kind_of)
        made.location = x, y
        return made

    source, target = node('NodeGroupInput', -500, 300), node('NodeGroupOutput', 500, 0)
    coordinates = node('ShaderNodeUVMap', -800, 0)
    coordinates.uv_map = DETAIL_UV
    pictures = []
    for part, y in (('detail', 0), ('normal', -300)):
        picture = node('ShaderNodeTexImage', -500, y)
        picture.image = bpy.data.images.load(str(folder/f'{kind}_{part}.png'))
        picture.image.colorspace_settings.name = 'Non-Color'
        picture.image.alpha_mode = 'CHANNEL_PACKED'
        picture.image.pack()
        picture.image.filepath_raw = f'//{kind}_{part}.png'
        links.new(coordinates.outputs['UV'], picture.inputs['Vector'])
        pictures.append(picture)
    # The detail stores half the color factor, so mid gray leaves the atlas unchanged.
    double = node('ShaderNodeVectorMath', -150, 0)
    double.operation = 'SCALE'
    double.inputs['Scale'].default_value = 2.
    product = node('ShaderNodeVectorMath', 100, 200)
    product.operation = 'MULTIPLY'
    normal = node('ShaderNodeNormalMap', 100, -300)
    normal.uv_map = DETAIL_UV
    color, roughness = pictures[0].outputs['Color'], pictures[0].outputs['Alpha']
    if kind.startswith('windows'):
        # One switch hides these inferred windows in the whole scene.
        switch = node('ShaderNodeValue', -800, 300)
        switch.name = switch.label = 'Show inferred windows'
        switch.outputs[0].default_value = 1.
        plain = node('ShaderNodeVectorMath', -330, 0)
        plain.operation = 'SUBTRACT'
        plain.inputs[1].default_value = (.5, .5, .5)
        blend = node('ShaderNodeVectorMath', -230, 0)
        blend.operation = 'MULTIPLY_ADD'
        blend.inputs[2].default_value = (.5, .5, .5)
        matte = node('ShaderNodeMapRange', 100, 0)
        matte.inputs['To Min'].default_value = .88
        links.new(color, plain.inputs[0])
        links.new(plain.outputs[0], blend.inputs[0])
        links.new(switch.outputs[0], blend.inputs[1])
        links.new(switch.outputs[0], matte.inputs['Value'])
        links.new(roughness, matte.inputs['To Max'])
        links.new(switch.outputs[0], normal.inputs['Strength'])
        color, roughness = blend.outputs[0], matte.outputs[0]
    links.new(color, double.inputs[0])
    links.new(source.outputs['Color'], product.inputs[0])
    links.new(double.outputs[0], product.inputs[1])
    links.new(product.outputs[0], target.inputs['Color'])
    links.new(roughness, target.inputs['Roughness'])
    links.new(pictures[1].outputs['Color'], normal.inputs['Color'])
    links.new(normal.outputs['Normal'], target.inputs['Normal'])
    return group


def create_material(name, image, detail=None):
    material = bpy.data.materials.new(name)
    if bpy.app.version < (5, 0, 0):
        material.use_nodes = True
    nodes = material.node_tree.nodes
    surface = next(n for n in nodes if n.type == 'BSDF_PRINCIPLED')
    surface.inputs['Roughness'].default_value = 1.
    texture = nodes.new('ShaderNodeTexImage')
    texture.location = (surface.location.x - 340, surface.location.y)
    texture.image = image
    nodes.active = texture
    links = material.node_tree.links
    if detail is None:
        links.new(texture.outputs['Color'], surface.inputs['Base Color'])
        return material
    texture.location.x -= 220
    group = nodes.new('ShaderNodeGroup')
    group.node_tree = detail
    group.location = (surface.location.x - 220, surface.location.y)
    links.new(texture.outputs['Color'], group.inputs['Color'])
    nodes.active = texture
    for output, socket in (('Color', 'Base Color'), ('Roughness', 'Roughness'), ('Normal', 'Normal')):
        links.new(group.outputs[output], surface.inputs[socket])
    return material


def preview(mesh, pixels):
    """Four bytes per vertex. The shader still uses the original UVs and image."""
    if not mesh.uv_layers.active or not mesh.loops:
        return
    uv = np.empty((len(mesh.loops), 2), dtype=np.float32)
    mesh.uv_layers.active.uv.foreach_get('vector', uv.ravel())
    indices = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get('vertex_index', indices)
    # Blender pixels and UV coordinates share a bottom-left origin.
    height, width = pixels.shape[:2]
    uv = np.clip(uv * [width, height], [0, 0], [width-1, height-1]).astype(np.int32)
    rgba = np.ones((len(mesh.vertices), 4), dtype=np.float32)
    rgba[indices] = pixels[uv[:, 1], uv[:, 0]]
    layer = mesh.color_attributes.get('LASer preview')
    if layer is None:
        layer = mesh.color_attributes.new(name='LASer preview', type='BYTE_COLOR', domain='POINT')
    if layer.domain == 'POINT':
        # LASer PNGs are byte-backed sRGB. foreach_get returns their encoded values.
        layer.data.foreach_set('color_srgb', rgba.ravel())
        mesh.color_attributes.active_color = layer


def prepare_image(image, meshes, edge):
    """Decode at most one atlas at a time, including when recovering a large file."""
    try:
        size = tuple(image.size)
        if min(size) <= 0:
            raise ValueError(f'Cannot read texture {image.name}')
        if max(size) > edge:
            image.scale(*fit(size, edge))
        if image.is_dirty or not image.packed_file:
            image.pack()
        if not image.packed_file:
            raise RuntimeError(f'Could not pack {image.name}')
        width, height = image.size
        pixels = np.empty((height, width, 4), np.float32)
        image.pixels.foreach_get(pixels.ravel())
        for mesh in meshes:
            preview(mesh, pixels)
    finally:
        image.buffers_free()


def configure_view(scene, meshes):
    """Opening the file should never ask Workbench to upload every image to VRAM."""
    bpy.context.view_layer.update()
    corners = [obj.matrix_world @ Vector(v) for obj in meshes for v in obj.bound_box]
    lo = Vector(tuple(map(min, zip(*corners))))
    hi = Vector(tuple(map(max, zip(*corners))))
    center = (lo+hi)/2
    distance = max(1., (hi-lo).length * 1.2)
    for screen in bpy.data.screens:
        for area in screen.areas:
            for space in area.spaces:
                if space.type != 'VIEW_3D':
                    continue
                space.shading.type = 'SOLID'
                space.shading.color_type = 'VERTEX'
                space.clip_end = max(space.clip_end, distance*4)
                region = space.region_3d
                if region:
                    region.view_perspective = 'PERSP'
                    region.view_location = center
                    region.view_distance = distance
    scene.display.shading.color_type = 'VERTEX'


def report_progress(index, total):
    if index == total or index % max(25, total//50) == 0:
        print(f'Prepared {index:,} / {total:,} Blender textures and vertex previews', flush=True)


def build(source, budget):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = 'METRIC'
    scene.unit_settings.scale_length = 1.0
    records = json.loads(source.read_text(encoding='utf-8'))
    plan = texture_plan([tuple(row['size']) for row in records], budget,
                        buildings=[building_image(row) for row in records])
    groups = {}
    for index, row in enumerate(records, 1):
        image = bpy.data.images.load(str(source.parent / row['file']), check_existing=False)
        objects = []
        for asset in row['objects']:
            name = asset['name']
            mat = [create_material(f'{name} {kind.replace("_", " ")}', image, surface_group(kind, source.parent))
                   for kind in asset.get('surfaces', ())] or create_material(name, image)
            obj = create_object(scene, groups, name, source.parent / asset['geometry'], mat,
                                asset.get('semantic_class'), asset.get('collections'))
            if 'collections' in asset:
                obj['LASer category estimate'] = ' / '.join(asset['collections'])
            if 'trace_id' in asset:
                obj['LASer trace ID'] = asset['trace_id']
            if 'semantic_class' in asset:
                obj['LASer class'] = asset['semantic_class']
                obj['LASer closed solid'] = asset['closed_solid']
                obj['LASer RBF units'] = asset['surface_units']
                if asset['closed_solid']:
                    obj['LASer class score'] = asset['confidence']
                    obj['LASer ground contact'] = asset['ground_contact']
                    obj['LASer scan support (%)'] = round(100*asset['scan_support'], 2)
            if 'reconstruction' in asset:
                obj['LASer reconstruction'] = asset['reconstruction']
            if 'facade_coverage' in asset:
                obj['LASer wall scan support (%)'] = round(100*asset['facade_coverage'], 2)
                obj['LASer facade samples'] = asset['facade_samples']
            if 'inferred_windows' in asset:
                obj['LASer illustrative windows'] = asset['inferred_windows']
            if 'facade_refinement' in asset:
                obj['LASer refinement'] = asset['facade_refinement']
                obj['LASer refined samples'] = asset['neural_wall_samples']
            if 'roof_gap_fill_m2' in asset:
                obj['LASer roof gap fill (m²)'] = asset['roof_gap_fill_m2']
                obj['LASer roof sections'] = asset['roof_sections']
            objects.append(obj)
        prepare_image(image, [obj.data for obj in objects], image_limit(plan, row))
        image.filepath_raw = '//' + row['file']
        report_progress(index, len(records))
    manifest = source.parent/'manifest.json'
    if manifest.is_file():
        data = json.loads(manifest.read_text(encoding='utf-8'))
        data['status'] = 'complete'
        plan['duplicates_shared'] = len(data['assets'])-len(records)
        record_textures(data, plan, records)
        report = bpy.data.texts.new('LASer manifest.json')
        report.write(json.dumps(data, indent=2, ensure_ascii=False))
        report.use_fake_user = True
        for name in filter(None, (data.get('class_map'), data.get('rejection_map'))):
            image = bpy.data.images.load(str(source.parent/name))
            image.pack()
            image.filepath_raw = '//' + name
            image.use_fake_user = True
        poses = data.get('rosbag', {}).get('poses')
        if poses:
            track = bpy.data.texts.new(poses)
            track.write((source.parent/poses).read_text(encoding='utf-8'))
            track.use_fake_user = True
    return scene, plan


def packed_size(image):
    # Old LASer files contain GLB-embedded PNGs. Read their header without decoding.
    header = image.packed_file.data[:24]
    if header.startswith(b'\x89PNG\r\n\x1a\n') and len(header) == 24:
        return struct.unpack('>II', header[16:24])
    try:
        return tuple(image.size)
    finally:
        image.buffers_free()


def recover(source, budget):
    # Ignore the failed workspace and any embedded scripts. No window is created.
    bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False, use_scripts=False)
    if bpy.app.version_file[:2] > bpy.app.version[:2]:
        raise RuntimeError('Choose Blender matching or newer than the file via LASER_BLENDER.')
    scene = bpy.context.scene
    by_image = defaultdict(list)
    for obj in scene.objects:
        if obj.type != 'MESH' or not obj.active_material:
            continue
        tree = obj.active_material.node_tree
        if tree:
            for node in tree.nodes:
                if node.type == 'TEX_IMAGE' and node.image and node.image.packed_file:
                    by_image[node.image].append(obj.data)
                    break
    if not by_image:
        raise ValueError('No packed mesh textures found. Choose a LASer scene.blend file.')
    plan = texture_plan([packed_size(image) for image in by_image], budget)
    for index, (image, meshes) in enumerate(by_image.items(), 1):
        prepare_image(image, meshes, plan['max_edge_px'])
        report_progress(index, len(by_image))
    return scene, plan


def main(operation, source, destination, budget):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination.exists() or destination == source:
        raise FileExistsError(f'Refusing to overwrite {destination}')
    scene, plan = {'build': build, 'recover': recover}[operation](source, int(budget))
    meshes = [obj for obj in scene.objects if obj.type == 'MESH']
    if not meshes:
        raise RuntimeError('No meshes in the scene')
    configure_view(scene, meshes)
    scene['LASer texture budget MiB'] = plan['budget_mib']
    scene['LASer estimated texture MiB'] = plan['estimated_texture_bytes']/1024**2
    print(describe(plan), flush=True)
    if 'FINISHED' not in bpy.ops.wm.save_as_mainfile(filepath=str(destination), check_existing=False,
                                                     relative_remap=False):
        raise RuntimeError('Blender could not save the scene')
    if operation == 'build':
        (source.parent/'blend_stats.json').write_text(json.dumps(plan), encoding='utf-8')


if __name__ == '__main__':
    main(*sys.argv[sys.argv.index('--') + 1:])
