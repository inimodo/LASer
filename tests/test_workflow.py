import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from comfy_loader import ROOT, node

API = json.loads((ROOT / 'workflows/laser_scene_api.json').read_text(encoding='utf-8'))


class TestGraph(unittest.TestCase):
    def test_graph_matches_api_and_registered_types(self):
        graph = json.loads((ROOT / 'workflows/laser_scene.json').read_text(encoding='utf-8'))
        # ComfyUI's built-in notes are canvas-only and absent from API prompts.
        nodes = {str(n['id']): n for n in graph['nodes'] if n['type'] != 'Note'}
        self.assertEqual(set(nodes), set(API))
        links = {link[0]: link[1:] for link in graph['links']}
        self.assertEqual(len(links), 17)
        self.assertEqual(API['13']['class_type'], 'LASerInputs')
        values = API['13']['inputs']
        self.assertEqual(values['output_mode'], 'scene-blend')
        self.assertEqual(values['building_mode'], 'Scan-guided walls')
        self.assertEqual(values['texture_size'], '4096')
        self.assertIn('8192', node.NODE_CLASS_MAPPINGS['LASerInputs'].FIELDS['texture_size'][0])
        self.assertEqual(values['acceleration'], 'Auto (CUDA / CPU)')
        for i in range(1, 7):
            self.assertEqual(API[str(i)]['inputs']['settings'], ['13', i-1])
            self.assertEqual(nodes[str(i)]['widgets_values'], [0])
        for key, n in nodes.items():
            entry = API[key]
            self.assertEqual(n['type'], entry['class_type'])
            if n['type'] != 'PreviewAny':
                cls = node.NODE_CLASS_MAPPINGS[n['type']]
                spec = cls.INPUT_TYPES()
                fields = {**spec['required'], **spec.get('optional', {})}
                self.assertEqual(list(fields), list(entry['inputs']))
                self.assertEqual(list(cls.RETURN_NAMES), [o['name'] for o in n['outputs']])
                self.assertEqual(list(cls.RETURN_TYPES), [o['type'] for o in n['outputs']])
                values = [v for v in entry['inputs'].values() if not isinstance(v, list)]
                self.assertEqual(n['widgets_values'], values)
            for slot, port in enumerate(n['inputs']):
                src, idx = entry['inputs'][port['name']]
                output = nodes[src]['outputs'][idx]
                self.assertIn(port['link'], output['links'])
                self.assertEqual(links[port['link']], [int(src), idx, int(key), slot, output['type']])
                self.assertIn(port['type'], ('*', output['type']))
        for i in range(1, 7):
            source, idx = API[str(i + 6)]['inputs']['source']
            self.assertEqual(source, str(i))
            self.assertEqual(nodes[source]['outputs'][idx]['name'], 'report')

    def test_reported_ubuntu_error_is_actionable(self):
        failure = subprocess.CompletedProcess([], 1, b'', 'Ubuntu unavailable'.encode('utf-16-le'))
        with tempfile.TemporaryDirectory() as td:
            paths = types.SimpleNamespace(get_output_directory=lambda: td)
            with (patch.dict(sys.modules, folder_paths=paths),
                  patch.object(node.bridge, 'os', types.SimpleNamespace(name='nt')),
                  patch.object(node.bridge.subprocess, 'run', return_value=failure) as call):
                with self.assertRaisesRegex(RuntimeError, '(?s)Ubuntu unavailable.*Poisson.*wsl -l -v'):
                    node.LASerScene().run(td, 'scene-blend', 'NKSR', '')
                self.assertEqual(call.call_args.args[0], ['wsl.exe', '-d', 'Ubuntu', '--exec', 'printenv', 'HOME'])
                log = Path(td) / 'runtime.log'
                log.write_text('Python: 3.15.3 test-worker\n', encoding='utf-8')
                with patch.object(node.workflow_nodes, 'run_logged', return_value=log) as probe:
                    with self.assertRaisesRegex(RuntimeError, '(?s)NKSR check failed.*Ubuntu unavailable.*Runtime log:'):
                        node.workflow_nodes.LASerRuntime().run('NKSR (WSL2 + CUDA)', sys.executable, 'Ubuntu', '')
                    probe.assert_called_once()
                    self.assertIn('wsl -l -v', log.read_text(encoding='utf-8'))

    def test_blender_budget_only_affects_export(self):
        params = dict(API['13']['inputs'])
        self.assertEqual(params.pop('blender_texture_budget_mib'), 3072)
        inputs = node.project_nodes.LASerInputs()
        old_prompt = inputs.run(**params)
        self.assertEqual(old_prompt[-1]['blender_texture_budget_mib'], 3072)
        changed = inputs.run(**params, blender_texture_budget_mib=1024)
        self.assertEqual(old_prompt[:-1], changed[:-1])
        self.assertEqual(changed[-1]['blender_texture_budget_mib'], 1024)

    def test_sidecar_changes_only_affect_image_settings(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / 'tile.ecw').touch()
            world = root / 'tile.eww'
            world.write_text('old')
            config = dict(API['13']['inputs'], orthophotos=td)
            inputs = node.project_nodes.LASerInputs()
            first = inputs.run(**config)
            world.write_text('moved')
            second = inputs.run(**config)
            self.assertEqual([a != b for a, b in zip(first, second)], [False, True, False, False, True, False])

    def test_scan_fingerprint(self):
        cls = node.NODE_CLASS_MAPPINGS['LASerScan']
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'test.LAS'
            path.write_bytes(b'old')
            initial = cls.IS_CHANGED(td)
            path.write_bytes(b'changed')
            self.assertNotEqual(initial, cls.IS_CHANGED(td))

    def test_mobile_scan_options_invalidate_only_dependent_branches(self):
        editor = node.project_nodes.LASerInputs()
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)/'drive.BAG'
            path.write_bytes(b'old')
            params = dict(API['13']['inputs'], scan_path=td)
            initial = editor.run(**params)
            self.assertTrue(initial[3]['refine_facades'])
            changed = editor.run(**(params | dict(bag_shading='Neutral')))
            self.assertEqual([i for i in range(6) if initial[i] != changed[i]], [4])
            for change in (dict(bag_topic='/front'), dict(bag_frame_limit=20),
                           dict(bag_target_frame='world'), dict(bag_alignment='Already registered'),
                           dict(refine_facades=False), {}):
                if not change:
                    path.write_bytes(b'updated')
                new = editor.run(**(params | change))
                changed = [i for i, (a, b) in enumerate(zip(initial, new)) if a != b]
                self.assertEqual(changed, [3] if 'refine_facades' in change else [1])
            legacy = editor.run(**{k: v for k, v in params.items()
                                   if not k.startswith('bag_') and k != 'refine_facades'})
            self.assertEqual(legacy[1]['bag_frame_limit'], 0)
            self.assertFalse(legacy[3]['refine_facades'])
            self.assertEqual(legacy[4]['bag_shading'], 'Filtered intensity')

    def test_stages_can_fail_retry_and_reexport(self):
        import laspy
        import numpy as np
        import trimesh
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = types.SimpleNamespace(get_temp_directory=lambda: str(root / 'temp'),
                                          get_output_directory=lambda: str(root / 'out'))
            source = root / 'Höhe 1.las'
            scan = laspy.create(point_format=0)
            x, y = np.meshgrid(np.arange(12) * .25, np.arange(12) * .25)
            scan.x, scan.y, scan.z = x.ravel(), y.ravel(), np.zeros(x.size)
            scan.classification = np.full(x.size, 2, np.uint8)
            scan.write(source)
            inputs = node.project_nodes.LASerInputs()
            settings = dict(API['13']['inputs'], worker_python=sys.executable, scan_path=f'"{source}"',
                            acceleration='CPU', texture_size='256', generate_lods=True)
            instances = {k: node.NODE_CLASS_MAPPINGS[v['class_type']]() for k, v in API.items()
                         if v['class_type'] != 'PreviewAny'}
            results = {}

            def run(i, **overrides):
                results['13'] = inputs.run(**(settings | overrides))
                entry = API[str(i)]
                args = {k: results[v[0]][v[1]] if isinstance(v, list) else v
                        for k, v in entry['inputs'].items()}
                result = instances[str(i)].run(**args)
                results[str(i)] = result['result']
                log = Path(result['result'][-1].split('Log: ')[-1])
                self.assertTrue(log.is_file())
                return result

            with (patch.dict(sys.modules, folder_paths=paths),
                  patch.object(node.bridge, 'wsl_output', side_effect=AssertionError('unexpected WSL'))):
                run(1)
                with self.assertRaisesRegex(RuntimeError, '(?s)images failed.*CRS.*Log:'):
                    run(2, orthophotos='missing.tif')
                run(2)
                with self.assertRaisesRegex(RuntimeError, '(?s)tiles failed.*Overlap.*Log:'):
                    run(3, overlap_m=5, tile_size_m=5)
                tiles = run(3)
                self.assertIn('Terrain: 144', tiles['result'][1])
                self.assertIn('images', tiles['ui'])
                run(4, generate_lods=True)
                with self.assertRaisesRegex(RuntimeError, '(?s)bake failed.*CRS.*Log:'):
                    run(5, orthophotos='missing.tif')
                baked = run(5, texture_size='256')
                self.assertIn('images', baked['ui'])
                manifest, folder, scene, report = run(6, output_mode='scene-glb')['result']
                data = json.loads(Path(manifest).read_text())
                self.assertEqual(data['status'], 'complete')
                self.assertEqual(data['assets'][0]['reconstruction'], 'Delaunay')
                self.assertEqual(data['tiles_without_mesh'], [])
                self.assertEqual(len(data['assets'][0]['lods']), 2)
                self.assertEqual(len(trimesh.load_scene(scene).geometry), 1)
                for i in range(1, 6):
                    run(i, output_mode='scene-unity')
                _, folder2, scene2, _ = run(6, output_mode='scene-unity')['result']
                self.assertNotEqual(folder, folder2)
                self.assertTrue(Path(scene2).is_file() and Path(scene).is_file())
                self.assertEqual(len(list((root / 'temp' / 'laser').glob('mesh-*.log'))), 1)
            instances.clear()
            results.clear()
            del tiles, baked
            self.assertFalse(any(p.is_dir() for p in (root / 'temp' / 'laser').iterdir()))
            self.assertTrue(Path(scene2).is_file())
