"""A missing building must lead back to one place, one stage and its measurements."""
from pathlib import Path
import tempfile
import unittest

import laspy
import numpy as np
from PIL import Image

from city_trace import TraceIds, footprint, largest, lost_buildings, ranked, save_sheet
from instances import tile_path
from stage_worker import read_info, run_stage

ORIGIN = np.array([406000., 5200000., 200.])


def grid(x0, x1, y0, y1, step):
    return np.mgrid[x0:x1:step, y0:y1:step].reshape(2, -1)


class TestTrace(unittest.TestCase):
    def test_ids_name_survey_positions_in_any_order(self):
        a, b = np.full((9, 3), 4.2), np.full((9, 3), 17.8)
        first, second = TraceIds(ORIGIN), TraceIds(ORIGIN)
        self.assertEqual([first(2, a), first(2, b)], ['S406004_5200004', 'S406017_5200017'])
        self.assertEqual([second(2, b), second(2, a)], ['S406017_5200017', 'S406004_5200004'])
        self.assertEqual(second(2, a+.1), 'S406004_5200004-2')
        self.assertEqual(second(3, a), 'V406004_5200004')

    def test_outline_keeps_courtyard_and_separates_ground_contact(self):
        x, y = grid(0, 20, 0, 20, .25)
        ring = (x < 6) | (x > 14) | (y < 6) | (y > 14)
        roof = np.c_[x, y, np.full(len(x), 9.)][ring]
        x, y = grid(-2, 0, -2, 22, .25)
        cells, fields = footprint(roof, np.c_[x, y, 0*x])
        self.assertAlmostEqual(fields['footprint_m2'], 400-64, delta=20)
        state = {(x, y): s for x, y, s in cells}
        self.assertNotIn((20, 20), state)
        self.assertEqual([state[0, 20], state[39, 20], state[5, 20]], [1, 2, 0])
        self.assertEqual(footprint(roof, np.empty((0, 3)))[1]['outline_near_ground'], 0.)

    def test_lost_class_6_area_crosses_tiles_and_ignores_thin_facades(self):
        x, y = grid(24, 36, 5, 15, .25)
        wing = np.c_[x, y, 6+0*x]
        x, z = grid(2, 28, 0, 8, .2)
        facade = np.c_[x, 25+0*x, z]
        xyz = np.vstack((wing, facade)).astype(np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            for key in [(0, 0), (1, 0)]:
                # Both tiles see the overlap. Each return still counts once.
                np.savez(tile_path(tmp, key), xyz=xyz, labels=np.full(len(xyz), 3, np.uint8),
                         codes=np.full(len(xyz), 6, np.uint8))
            (name, tiles, _, reason, returns), = lost_buildings(tmp, [(0, 0), (1, 0)], 30, TraceIds(ORIGIN))
            self.assertEqual(name[0], 'L')
            self.assertEqual(tiles.tolist(), [[0, 0], [1, 0]])
            self.assertIn('vegetation', reason)
            self.assertAlmostEqual(returns, len(wing), delta=.1*len(wing))
            np.savez(tile_path(tmp, (0, 0)), xyz=xyz, labels=np.full(len(xyz), 2, np.uint8),
                     codes=np.full(len(xyz), 6, np.uint8))
            self.assertEqual(list(lost_buildings(tmp, [(0, 0)], 30, TraceIds(ORIGIN))), [])

    def test_large_structures_rank_before_foliage_and_scraps(self):
        rows = [dict(stage='classify', trace_id=i, reason='r', point_layer=layer, footprint_m2=area)
                for i, layer, area in [('scrap', 'structure', 1.), ('tree', 'vegetation', 90.), ('wing', 'structure', 40.)]]
        self.assertEqual([r['trace_id'] for r in ranked(rows+[dict(stage='validate', name='ground_00001')])],
                         ['wing', 'tree', 'scrap'])
        self.assertEqual(largest(rows), '\nwing · 40 m² · r')
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(save_sheet(Path(tmp)/'none.png', [], {}, tmp, [], 30), 0)

    def test_two_missing_buildings_are_explained_by_the_real_stages(self):
        rng = np.random.default_rng(5)
        x, y = grid(0, 68, 0, 40, .25)
        # A blind ring around each building prevents contact with the terrain.
        blind = ((x > 2) & (x < 38) & (y > 6) & (y < 34)) | ((x > 46) & (x < 64) & (y > 8) & (y < 30))
        ground = np.c_[x, y, .008*x][~blind]
        x, y = grid(6, 34, 10, 30, .2)
        roof = np.c_[x, y, 9+0*x]
        porous = rng.uniform([50, 12, .5], [60, 26, 9], (45000, 3))
        xyz = np.vstack((ground, roof, porous))+rng.normal(0, .01, (len(ground)+len(roof)+len(porous), 3))+ORIGIN
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            header = laspy.LasHeader(point_format=3, version='1.2')
            header.offsets, header.scales = ORIGIN, [.001]*3
            las = laspy.LasData(header)
            las.x, las.y, las.z = xyz.T
            las.classification = np.repeat([2, 6], [len(ground), len(xyz)-len(ground)]).astype(np.uint8)
            las.write(root/'site.las')

            def run(stage, **params):
                (root/stage).mkdir()
                return run_stage(stage, root/stage, params)

            folders = {k+'_folder': str(root/k) for k in ('scan', 'tiles', 'objects', 'models')}
            run('scan', scan=str(root/'site.las'))
            run('tiles', scan_folder=folders['scan_folder'], segmentation='City AI', overlap=3, tile_size=30,
                voxel=.12, max_points=400000, preview_tiles=0)
            run('objects', tiles_folder=folders['tiles_folder'], object_spacing=.48, confidence=.7, min_samples=55)
            run('models', tiles_folder=folders['tiles_folder'], objects_folder=folders['objects_folder'],
                triangle_budget=60000)
            summary = run('verify', tiles_folder=folders['tiles_folder'], models_folder=folders['models_folder'])
            objects = read_info(root/'objects')
            result = read_info(root/'verify')

            hall, = [r for r in result['rejected'] if r['stage'] == 'validate']
            self.assertEqual(hall['reason'], 'no intersection with accepted ground')
            self.assertEqual(hall['outline_near_ground'], 0)
            self.assertAlmostEqual(hall['footprint_m2'], 560, delta=35)
            # The local origin is rounded down from the noisy scan minimum.
            offset = np.array(result['origin_lidar_xyz'])[:2]-ORIGIN[:2]
            np.testing.assert_allclose(hall['center_xyz'][:2]+offset, [20, 20], atol=.5)
            # The same ID follows the candidate even though it was renamed.
            source, = [o for o in objects['objects'] if o['name'] == hall['name']]
            self.assertEqual(source['trace_id'], hall['trace_id'])
            self.assertIn(hall['trace_id'], summary)

            wing, = [r for r in result['rejected'] if r['stage'] == 'label']
            self.assertEqual(wing['reason'], 'LAS building returns labelled vegetation')
            np.testing.assert_allclose(wing['center_xyz'][:2]+offset, [55, 19], atol=1)
            scored = [r for r in result['rejected'] if 'class_score' in r]
            self.assertTrue(scored)
            self.assertTrue(all('building_score' in r for r in scored))
            ids = [a['trace_id'] for a in result['assets']+result['rejected']]
            self.assertEqual(len(ids), len(set(ids)))
            with Image.open(root/'verify'/result['rejection_map']) as sheet:
                self.assertGreater(min(sheet.size), 400)


if __name__ == '__main__':
    unittest.main()
