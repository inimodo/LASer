"""Write named LOD0 objects incrementally. Only metadata grows with scene size."""
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np

from blend_budget import DEFAULT_BUDGET_MIB, record_textures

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
    def __init__(self, out, spool, *, blender_texture_budget_mib=DEFAULT_BUDGET_MIB):
        self.out, self.spool = out, spool
        self.blender_texture_budget_mib = blender_texture_budget_mib
        self.blend_stats = None
        self.blend_images = {}
        self.blend_objects = 0

    def __enter__(self):
        self.blender = find_blender()
        if not self.blender:
            raise RuntimeError('Install Blender 4.x or 5.x and add blender to PATH or set LASER_BLENDER to its executable.')
        return self

    def __exit__(self, *exc):
        pass  # The caller owns the temporary spool.

    def add(self, base, verts, faces, uv, image, *, metadata=None, surface=None):
        name = base.name
        buf = io.BytesIO()
        image.save(buf, format='PNG')
        png = buf.getvalue()
        # One file per mesh. Never make Blender hold a combined glTF buffer,
        # the decoded scene and all decompressed images at the same time.
        key = hashlib.sha256(png).digest()
        if key not in self.blend_images:
            filename = f'atlas_{len(self.blend_images):06d}.png'
            (self.spool / filename).write_bytes(png)
            self.blend_images[key] = dict(file=filename, size=image.size, objects=[])
        geometry = f'mesh_{self.blend_objects:06d}.npz'
        extra = {}
        record = dict(name=name, geometry=geometry)
        if surface:
            from surface_materials import texture
            record['surfaces'], slots, detail_uv, _ = surface
            extra = dict(slots=slots, detail_uv=detail_uv)
            for kind in record['surfaces']:
                if not (self.spool/f'{kind}_detail.png').exists():
                    for part, picture in zip(('detail', 'normal'), texture(kind)):
                        picture.save(self.spool/f'{kind}_{part}.png')
        np.savez(self.spool / geometry, verts=verts, faces=faces, uv=uv, **extra)
        if metadata:
            if metadata.get('collections'):
                record['collections'] = metadata['collections']
            if metadata.get('trace_id'):
                record['trace_id'] = metadata['trace_id']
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

    def record_blender(self, info):
        """Keep bake resolution separate from the packed Blender texture size."""
        record_textures(info, self.blend_stats, self.blend_images.values())

    def finish(self):
        source = self.spool / 'blend_index.json'
        source.write_text(json.dumps(list(self.blend_images.values())), encoding='utf-8')
        run_blender(self.blender, 'build', source, self.spool / 'scene.blend', self.blender_texture_budget_mib)
        self.blend_stats = json.loads((self.spool / 'blend_stats.json').read_text(encoding='utf-8'))
        self.blend_stats['duplicates_shared'] = self.blend_objects - len(self.blend_images)
        (self.spool / 'scene.blend').replace(self.out / 'scene.blend')
        return {'blend': 'scene.blend'}
