"""Inspect Blender's native Z-up mesh inputs on workers without a Blender installation."""
import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image
import trimesh

from blend_budget import texture_plan
from project_cli import build


def capture(scan, *args, **kwargs):
    scene = SimpleNamespace(geometry={}, textures={}, attachments={})

    def inspect(executable, operation, source, destination, budget):
        spool = source.parent
        scene.report = json.loads((spool/'manifest.json').read_text(encoding='utf-8'))
        rows = json.loads(source.read_text(encoding='utf-8'))
        for row in rows:
            with Image.open(spool/row['file']) as image:
                texture = np.array(image)
            for record in row['objects']:
                name = record['name']
                with np.load(spool/record['geometry']) as arrays:
                    mesh = trimesh.Trimesh(arrays['verts'], arrays['faces'], process=False)
                    mesh.visual = trimesh.visual.TextureVisuals(uv=arrays['uv'])
                scene.geometry[name] = mesh
                scene.textures[name] = texture
        for path in ('classes.png', 'rejections.png', 'bag_poses.jsonl'):
            if (spool/path).is_file():
                scene.attachments[path] = (spool/path).read_bytes()
        plan = texture_plan([tuple(row['size']) for row in rows], budget)
        (spool/'blend_stats.json').write_text(json.dumps(plan))
        destination.touch()

    with patch('scene_export.find_blender', return_value='test'), patch('scene_export.run_blender', inspect):
        out = build(scan, *args, **kwargs)
    assert list(out.iterdir()) == [out/'scene.blend']
    return scene
