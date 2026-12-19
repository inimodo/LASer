"""Regression cases for the object-first graph, including the actual GLB."""
from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import trimesh

from comfy_loader import node, ROOT
from city_ai import classify
from city_field import SurfaceField
from city_models import Incomplete
from city_quality import check_mesh, GroundIndex, scan_support
from make_city_demo import write_city
from project_cli import build
from stage_worker import run_stage, read_info


API = json.loads((ROOT/'workflows/laser_city_api.json').read_text(encoding='utf-8'))
OBJECTS = Counter(building=1, tree=2, shrub=1, street_lamp=1, pole=1, sign=1, fence=1, vehicle=1)


class TestCityGraph(unittest.TestCase):
    def test_connections_match_registered_nodes_and_api(self):
        graph = json.loads((ROOT/'workflows/laser_city.json').read_text(encoding='utf-8'))
        nodes = {str(n['id']): n for n in graph['nodes'] if n['type'] != 'Note'}
        self.assertEqual(set(nodes), set(API))
        links = {i: fields for i, *fields in graph['links']}
        self.assertEqual(len(links), 20)
        for key, n in nodes.items():
            entry = API[key]
            self.assertEqual(n['type'], entry['class_type'])
            values = entry['inputs']
            if n['type'] != 'PreviewAny':
                cls = node.NODE_CLASS_MAPPINGS[n['type']]
                self.assertEqual(list(cls.INPUT_TYPES()['required']), list(values))
                self.assertEqual(list(cls.RETURN_TYPES), [o['type'] for o in n['outputs']])
                self.assertEqual(n['widgets_values'], [v for v in values.values() if not isinstance(v, list)])
            for slot, port in enumerate(n['inputs']):
                src, index = values[port['name']]
                out = nodes[src]['outputs'][index]
                self.assertIn(port['link'], out['links'])
                self.assertEqual(links[port['link']], [int(src), index, int(key), slot, out['type']])
                self.assertIn(port['type'], ('*', out['type']))
        for i in range(2, 9):
            self.assertEqual(API[str(i)]['inputs']['settings'], ['1', i-2])
            source, index = API[str(i+7)]['inputs']['source']
            self.assertEqual(source, str(i))
            self.assertEqual(nodes[source]['outputs'][index]['name'], 'report')
        self.assertEqual(API['7']['inputs']['meshes'], ['6', 0])
        self.assertEqual(nodes['5']['outputs'][0]['type'], 'LASER_CANDIDATES')

    def test_settings_isolate_validation_from_training_and_export(self):
        inputs = node.NODE_CLASS_MAPPINGS['LASerCityInputs']()
        params = dict(API['1']['inputs'])
        first = inputs.run(**params)
        self.assertEqual(first[1]['segmentation'], 'City AI')
        params['min_scan_support'] = .9
        second = inputs.run(**params)
        self.assertEqual([i for i in range(7) if first[i] != second[i]], [4])
        self.assertEqual(second[4], {'min_scan_support': .9})
        with self.assertRaisesRegex(ValueError, 'laser_scene'):
            node.NODE_CLASS_MAPPINGS['LASerCityRead']().run({'scan_path': 'drive.bag'})


class TestCityQuality(unittest.TestCase):
    def test_exclude_unsupported_codes_and_tiny_patches(self):
        xyz = np.random.default_rng(358).random((300, 3)).astype(np.float32)
        labels, links = classify(xyz, np.full(len(xyz), 17, np.uint8))
        self.assertFalse(labels.any())
        self.assertEqual(len(links), 0)
        self.assertFalse(classify(xyz[:15], np.full(15, 6, np.uint8))[0].any())

    def test_per_object_surface_learns_depth(self):
        rng = np.random.default_rng(177)
        xy = rng.random((3000, 2))*4.
        q = rng.random((800, 2))*3.6+.2
        field = SurfaceField()
        prediction = field.fit(xy, .23*np.sin(2*xy[:, 0]), q, .15)
        self.assertGreater(field.units, 0)
        self.assertLess(np.std(prediction-.23*np.sin(2*q[:, 0])), .01)

    def test_reject_loose_open_and_detached_geometry(self):
        cube = trimesh.creation.box()
        v, f = np.array(cube.vertices, np.float32), np.asarray(cube.faces)
        uv = v[:, :2]+.5
        check_mesh(v, f, uv, solid=True)
        with self.assertRaisesRegex(Incomplete, 'open solid'):
            check_mesh(v, f[:-1], uv, solid=True)
        with self.assertRaisesRegex(Incomplete, 'loose vertex'):
            check_mesh(np.vstack((v, v[0]+5)), f, np.vstack((uv, uv[0])), solid=True)
        with self.assertRaisesRegex(Incomplete, 'detached faces'):
            check_mesh(np.vstack((v, v+2)), np.vstack((f, f+8)), np.vstack((uv, uv)), solid=True)
        with self.assertRaisesRegex(Incomplete, 'pinched vertex'):
            check_mesh(np.vstack((v, v+1)), np.vstack((f, f+8)), np.vstack((uv, uv)), solid=True)
        with self.assertRaisesRegex(Incomplete, 'scan support'):
            scan_support(v+1, v, 'vehicle', .075, .65)

    def test_only_approved_files_cross_the_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, out = Path(tmp)/'models', Path(tmp)/'approved'
            source.mkdir()
            out.mkdir()
            info = dict(candidates=[], rejected=[], warnings=[], confidence_threshold=.7,
                        map_bounds_xy=[[-2, -2], [2, 2]], voxel=.075)

            def save(name, kind, v, f, score=.95):
                info['candidates'].append({'name': name, 'class': kind, 'tile': [0, 0],
                                           'source_tiles': [[0, 0]], 'confidence': score,
                                           'surface_units': 30, 'reconstruction': 'test'})
                np.savez(source/(name+'.npz'), verts=v, faces=f, uv=v[:, :2]/4+.5)
                np.savez(source/(name+'_support.npz'), xyz=v)

            floor = np.array([[-2, -2, 0], [2, -2, 0], [2, 2, 0], [-2, 2, 0], [0, 0, 0]], np.float32)
            save('site', 'ground', floor, [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
            cube = trimesh.creation.box()
            v, f = np.asarray(cube.vertices, np.float32), np.asarray(cube.faces)
            save('unknown', 'prop', v, f)
            save('ambiguous', 'building', v, f, score=.68)
            save('hovering', 'building', v+[0, 0, 1], f)
            save('open', 'building', v, f[:-1])
            save('accepted', 'building', v, f)
            (source/'info.json').write_text(json.dumps(info), encoding='utf-8')
            run_stage('verify', out, dict(models_folder=str(source), min_scan_support=.65))
            data = read_info(out)
            self.assertEqual([a['name'] for a in data['assets']], ['site', 'accepted'])
            self.assertEqual({a['name'] for a in data['rejected']}, {'unknown', 'ambiguous', 'hovering', 'open'})
            self.assertEqual({p.stem for p in out.glob('*.npz')},
                             {'site', 'site_support', 'accepted', 'accepted_support'})

    def test_ground_contact_requires_real_intersection(self):
        with tempfile.TemporaryDirectory() as tmp:
            vertices = np.array([[-2, -2, 0], [2, -2, 0], [2, 2, 0], [-2, 2, 0]], np.float32)
            np.savez(Path(tmp)/'floor.npz', verts=vertices, faces=[[0, 1, 2], [0, 2, 3]])
            index = GroundIndex(Path(tmp))
            index.add('floor', [0, 0], vertices)
            cube = trimesh.creation.box()
            self.assertEqual(index.contact([[0, 0]], cube.vertices, cube.faces), 'floor')
            with self.assertRaisesRegex(Incomplete, 'no intersection'):
                index.contact([[0, 0]], cube.vertices+[0, 0, .501], cube.faces)
            # Overlapping vertical extents alone do not qualify.
            with self.assertRaisesRegex(Incomplete, 'no intersection'):
                index.contact([[0, 0]], cube.vertices+[3, 0, 0], cube.faces)


class TestCityScene(unittest.TestCase):
    def test_unlabeled_scan_separates_instances(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_city(root/'street.laz', labeled=False)
            for name in ('scan', 'tiles', 'objects'):
                (root/name).mkdir()
            run_stage('scan', root/'scan', dict(scan=str(root/'street.laz')))
            run_stage('tiles', root/'tiles', dict(scan_folder=str(root/'scan'), segmentation='City AI',
                      overlap=2, tile_size=30, voxel=.075, max_points=400000, preview_tiles=0))
            run_stage('objects', root/'objects', dict(tiles_folder=str(root/'tiles'), object_spacing=.48,
                      confidence=.70, min_samples=55))
            result = read_info(root/'objects')
            self.assertEqual(Counter(a['class'] for a in result['objects']), OBJECTS)
            self.assertGreater(result['road_samples'], 5000)
            self.assertTrue(result['rejected'])

    def test_export_measured_windows_and_only_supported_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_city(root/'town.las')
            out = build(root/'town.las', 'scene-glb', output=root/'scene', texture_size=256, city=True)
            data = json.loads((out/'manifest.json').read_text(encoding='utf-8'))
            self.assertEqual(data['workflow'], 'City AI')
            self.assertTrue((out/data['class_map']).is_file())
            self.assertGreater(data['repaired_vegetation_samples'], 10000)
            self.assertGreater(len(data['rejected']), 0)
            scene = trimesh.load_scene(out/'scene.glb', process=False)
            self.assertEqual(set(scene.geometry), {a['name'] for a in data['assets']})
            solids = [a for a in data['assets'] if a['closed_solid']]
            self.assertEqual(Counter(a['class'] for a in solids), OBJECTS)
            grade = {a['name'] for a in data['assets'] if a['class'] in ('ground', 'road')}
            self.assertEqual(len(grade)+len(solids), len(data['assets']))
            self.assertTrue(any(g.startswith('road_') for g in grade))
            for a in data['assets']:
                self.assertTrue(a['checked'])
                self.assertGreater(a['surface_units'], 0)
                self.assertLessEqual(a['triangles'], data['triangle_budget'])
                if not a['closed_solid']:
                    continue
                self.assertIn(a['ground_contact'], grade)
                self.assertGreaterEqual(a['scan_support'], .65)
                self.assertGreaterEqual(a['confidence'], .70)
                mesh = scene.geometry[a['name']]
                mesh.merge_vertices(merge_tex=True, merge_norm=True)
                self.assertTrue(mesh.is_volume, a['name'])
                self.assertEqual(mesh.body_count, 1)
            house, = [a for a in solids if a['class'] == 'building']
            self.assertGreater(house['triangles'], max(40000, house['samples']))
            self.assertGreater(house['neural_wall_samples'], 10000)
            v = scene.geometry[house['name']].vertices
            xyz = v[:, [0, 2, 1]]*[1, -1, 1]+data['origin_lidar_xyz']-[406000, 5200000, 200]
            for x, z, depth in ((7.5, 2.1, .24), (7.5, 5.3, .24), (9., 2.1, 0.), (7.5, 1.08, -.15)):
                near = (abs(xyz[:, 0]-x) < .25) & (abs(xyz[:, 2]-z) < .08) & (abs(xyz[:, 1]-11) < 1)
                self.assertGreater(near.sum(), 4)
                self.assertAlmostEqual(np.median(xyz[near, 1])-11., depth, delta=.06)
