"""Reopen both Windows launcher outputs with Blender's Python API."""
import json
from pathlib import Path
import sys

import bpy


def check(root):
    workflows = set()
    for path in root.glob('run_*/scene.blend'):
        assert list(path.parent.iterdir()) == [path]
        bpy.ops.wm.open_mainfile(filepath=str(path.resolve()), load_ui=True, use_scripts=False)
        scene = bpy.context.scene
        data = json.loads(bpy.data.texts['LASer manifest.json'].as_string())
        assert data['worker_python'] == '3.15.3' and data['status'] == 'complete'
        assert data['scenes'] == {'blend': 'scene.blend'}
        assert len(scene.objects) == len(data['assets'])
        for asset in data['assets']:
            obj = scene.objects[asset['name']]
            group = scene.collection
            assert len(asset['collections']) >= 2
            for label in asset['collections']:
                group = group.children[label]
            assert obj.users_collection[:] == (group,)
            image = obj.active_material.node_tree.nodes.active.image
            assert image.packed_file and max(image.size) == asset['blender_texture_size']
        if 'rosbag' in data:
            workflows.add('drive')
            bag = data['rosbag']
            assert bag['frames'] == 3 and bag['target_frame'] == 'map'
            assert len(bpy.data.texts[bag['poses']].as_string().splitlines()) == 3
            assert any(a.get('neural_wall_samples', 0) > 0 for a in data['assets'])
        else:
            workflows.add('city')
            assert data['workflow'] == 'City AI'
            assert bpy.data.images[data['class_map']].packed_file
            assert bpy.data.images[data['rejection_map']].packed_file
            assert all('trace_id' in a for a in data['assets']+data['rejected'])
            assert all(a['checked'] for a in data['assets'])
            assert sum(a['closed_solid'] for a in data['assets']) == 9
            assert set(scene.collection.children.keys()) == {
                'Buildings', 'Terrain', 'Vehicles', 'Plants', 'Street furniture'}
    assert workflows == {'city', 'drive'}


if __name__ == '__main__':
    check(Path(sys.argv[1]))
