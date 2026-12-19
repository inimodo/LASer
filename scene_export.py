"""Write named LOD0 objects incrementally. Only metadata grows with scene size."""
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess

import numpy as np

from blend_budget import DEFAULT_BUDGET_MIB, image_limit
from campus_core import obj_export, obj_geometry


# Each mode selects (combined scene formats, individual asset formats).
MODES = {
    'scene-glb': (('glb',), ()),
    'scene-obj': (('obj',), ()),
    'scene-blend': (('blend',), ()),
    'scene-unity': (('unity',), ()),
    'tiles-glb': ((), ('glb',)),
    'tiles-obj': ((), ('obj',)),
    'tiles': ((), ('glb', 'obj')),
    'all': (('glb', 'obj'), ('glb', 'obj')),
}


class Glb:
    """glTF 2.0 with a single aligned binary buffer and embedded PNGs."""
    def __init__(self, binary):
        self.binary = binary
        self.doc = {
            'asset': {'version': '2.0', 'generator': 'LASer'},
            'scene': 0, 'scenes': [{'nodes': []}], 'nodes': [], 'meshes': [],
            'materials': [], 'images': [], 'textures': [],
            'bufferViews': [], 'accessors': [],
        }

    @staticmethod
    def check_size(size):
        if size >= 2**32:
            raise ValueError('GLB exceeds the 4 GiB limit. Use tiles-glb or scene-obj.')

    def view(self, data, **options):
        offset = self.binary.tell()
        self.check_size(offset + len(data))
        self.binary.write(data)
        self.binary.write(b'\0' * (-len(data) % 4))
        views = self.doc['bufferViews']
        views.append({'buffer': 0, 'byteOffset': offset, 'byteLength': len(data), **options})
        return len(views) - 1

    def accessor(self, data, kind, component, **bounds):
        items = self.doc['accessors']
        target = 34963 if kind == 'SCALAR' else 34962  # element array / vertex array
        items.append({'bufferView': self.view(data.tobytes(), target=target), 'count': len(data),
                      'componentType': component, 'type': kind, **bounds})
        return len(items) - 1

    def add(self, name, verts, faces, uv, png):
        # Z-up -> Y-up, and bottom-left -> top-left texture origin.
        xyz = verts[:, [0, 2, 1]].astype('<f4')
        xyz[:, 2] *= -1
        st = uv.astype('<f4')
        st[:, 1] = 1 - st[:, 1]
        pos = self.accessor(xyz, 'VEC3', 5126, min=xyz.min(0).tolist(), max=xyz.max(0).tolist())
        tex = self.accessor(st, 'VEC2', 5126)
        indices = self.accessor(faces.astype('<u4').ravel(), 'SCALAR', 5125)
        doc = self.doc
        i = len(doc['nodes'])
        doc['images'].append({'bufferView': self.view(png), 'mimeType': 'image/png'})
        doc['textures'].append({'source': i})
        doc['materials'].append({'name': name, 'pbrMetallicRoughness': {
            'baseColorTexture': {'index': i}, 'metallicFactor': 0, 'roughnessFactor': 1}})
        doc['meshes'].append({'name': name, 'primitives': [{
            'attributes': {'POSITION': pos, 'TEXCOORD_0': tex}, 'indices': indices, 'material': i}]})
        doc['nodes'].append({'name': name, 'mesh': i})
        doc['scenes'][0]['nodes'].append(i)

    def write(self, path):
        length = self.binary.tell()
        self.doc['buffers'] = [{'byteLength': length}]
        meta = json.dumps(self.doc, separators=(',', ':'), allow_nan=False).encode()
        meta += b' ' * (-len(meta) % 4)
        total = 28 + len(meta) + length
        self.check_size(total)
        self.binary.seek(0)
        with path.open('wb') as dest:
            dest.write(struct.pack('<4sIII4s', b'glTF', 2, total, len(meta), b'JSON'))
            dest.write(meta)
            dest.write(struct.pack('<I4s', length, b'BIN\0'))
            shutil.copyfileobj(self.binary, dest, length=1024**2)


def find_blender():
    override = os.getenv('LASER_BLENDER')
    if override:
        return shutil.which(override.strip('"'))
    blender = shutil.which('blender')
    if blender or os.name != 'nt':
        return blender

    # The Windows MSI installs into a versioned folder without updating PATH.
    roots = [os.getenv('ProgramW6432'), os.getenv('ProgramFiles')]
    if os.getenv('LOCALAPPDATA'):
        roots.append(Path(os.environ['LOCALAPPDATA']) / 'Programs')
    candidates = []
    for root in filter(None, roots):
        for exe in (Path(root) / 'Blender Foundation').glob('Blender */blender.exe'):
            version = re.fullmatch(r'Blender (\d+)\.(\d+)', exe.parent.name)
            if version and int(version[1]) >= 4 and exe.is_file():
                candidates.append((int(version[1]), int(version[2]), str(exe)))
    return max(candidates)[2] if candidates else None


def run_blender(blender, operation, source, destination, budget_mib):
    script = Path(__file__).with_name('blender_export.py')
    subprocess.run([blender, '--background', '--factory-startup', '--disable-autoexec',
                    '--python-exit-code', '1', '--python', str(script), '--', operation,
                    str(source), str(destination), str(budget_mib)], check=True)
    if not destination.is_file():
        raise RuntimeError(f'Blender returned without saving {destination}')


class SceneExporter:
    def __init__(self, out, spool, mode, *, blender_texture_budget_mib=DEFAULT_BUDGET_MIB):
        self.out, self.spool = out, spool
        self.scenes, self.tiles = MODES[mode]
        self.offset = 0
        self.glb = None
        self.blender_texture_budget_mib = blender_texture_budget_mib
        self.blend_stats = None
        self.blend_images = {}
        self.blend_objects = 0

    def __enter__(self):
        if 'unity' in self.scenes:
            from unity_export import UnityScene
            self.unity = UnityScene(self.spool / 'Unity')
        if 'blend' in self.scenes:
            self.blender = find_blender()
            if not self.blender:
                raise RuntimeError('Install Blender 4.x or 5.x in the worker environment and add blender '
                                   'to PATH or set LASER_BLENDER to its executable.')
        if 'obj' in self.scenes:
            (self.spool / 'scene.obj').write_text('mtllib scene.mtl\n', encoding='utf-8')
        if 'glb' in self.scenes:
            self.glb = Glb((self.spool / 'scene.bin').open('w+b'))
        return self

    def __exit__(self, *exc):
        if self.glb is not None:
            self.glb.binary.close()

    def add(self, base, verts, faces, uv, image, *, lod=False, metadata=None):
        # Lower detail variants stay separate so they never overlap LOD0.
        scenes = () if lod else self.scenes
        tiles = self.tiles
        if lod and not tiles:
            # Native scenes contain only LOD0. Keep optional variants portable.
            tiles = ('obj',) if 'obj' in self.scenes else ('glb',)
        name = base.name
        files = {}
        buf = io.BytesIO()
        image.save(buf, format='PNG')
        png = buf.getvalue()
        if 'blend' in scenes:
            # One file per mesh. Never make Blender hold a combined glTF buffer,
            # the decoded scene and all decompressed images at the same time.
            key = hashlib.sha256(png).digest()
            if key not in self.blend_images:
                filename = f'atlas_{len(self.blend_images):06d}.png'
                (self.spool / filename).write_bytes(png)
                self.blend_images[key] = dict(file=filename, size=image.size, objects=[])
            geometry = f'mesh_{self.blend_objects:06d}.npz'
            np.savez(self.spool / geometry, verts=verts, faces=faces, uv=uv)
            record = dict(name=name, geometry=geometry)
            if metadata:
                if metadata.get('checked'):
                    record['semantic_class'] = metadata['class']
                    for field in ('confidence', 'surface_units', 'scan_support', 'closed_solid', 'ground_contact'):
                        if field in metadata:
                            record[field] = metadata[field]
                for field in ('reconstruction', 'facade_coverage', 'facade_samples',
                              'roof_sections', 'roof_gap_fill_m2', 'facade_refinement', 'neural_wall_samples', 'inferred_windows'):
                    if field in metadata:
                        record[field] = metadata[field]
            self.blend_images[key]['objects'].append(record)
            self.blend_objects += 1
        if 'obj' in scenes or 'obj' in tiles:
            texture = base.with_suffix('.png')
            texture.write_bytes(png)
            files['texture'] = texture.name
        if 'obj' in scenes:
            with (self.spool / 'scene.mtl').open('a', encoding='utf-8') as mtl:
                mtl.write(f'newmtl {name}\nKd 1 1 1\nmap_Kd {texture.name}\n\n')
            with (self.spool / 'scene.obj').open('a', encoding='utf-8') as obj:
                obj.write(f'o {name}\nusemtl {name}\n')
                obj_geometry(obj, verts, faces, uv, self.offset)
            self.offset += len(verts)
        if 'unity' in scenes:
            self.unity.add(name, verts, faces, uv, png)
        if not lod and self.glb is not None:
            self.glb.add(name, verts, faces, uv, png)
        if 'obj' in tiles:
            obj_export(base.with_suffix('.obj'), verts, faces, uv, texture)
            files['obj'] = name + '.obj'
        if 'glb' in tiles:
            tile = Glb(io.BytesIO())
            tile.add(name, verts, faces, uv, png)
            tile.write(base.with_suffix('.glb'))
            files['glb'] = name + '.glb'
        return files

    def record_blender(self, info):
        """Keep bake resolution separate from the packed Blender texture size."""
        info['blend_from_local_xyz'] = ['x', 'y', 'z']
        info['blend_textures'] = self.blend_stats
        info['blend_viewport'] = 'Solid with vertex colors'
        packed = {}
        for record in self.blend_images.values():
            edge = min(max(record['size']), image_limit(self.blend_stats, record))
            for obj in record['objects']:
                packed[obj['name']] = edge
        for asset in info['assets']:
            asset['blender_texture_size'] = packed[asset['name']]

    def finish(self):
        if self.glb is not None:
            self.glb.write(self.spool / 'scene.glb')
        if 'blend' in self.scenes:
            source = self.spool / 'blend_index.json'
            source.write_text(json.dumps(list(self.blend_images.values())), encoding='utf-8')
            run_blender(self.blender, 'build', source, self.spool / 'scene.blend', self.blender_texture_budget_mib)
            self.blend_stats = json.loads((self.spool / 'blend_stats.json').read_text(encoding='utf-8'))
            self.blend_stats['duplicates_shared'] = self.blend_objects - len(self.blend_images)
        if 'unity' in self.scenes:
            (self.spool / 'Unity').replace(self.out / 'Unity')
            return {'unity': 'Unity/scene.unity'}
        if 'obj' in self.scenes:
            (self.spool / 'scene.mtl').replace(self.out / 'scene.mtl')
        for fmt in self.scenes:
            filename = 'scene.' + fmt
            (self.spool / filename).replace(self.out / filename)
        return {fmt: 'scene.' + fmt for fmt in self.scenes}
