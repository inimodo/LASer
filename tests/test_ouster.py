import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rosbag_reader import POSES, chunks, prepare


class TestOuster(unittest.TestCase):
    def test_auto_packet_decode_legacy_sidecar_and_frame_limit(self):
        python = Path(sys.prefix)/'ouster'/('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            subprocess.run([str(python), str(Path(__file__).with_name('ouster_fixture.py')), td], check=True)
            path = root/'test.bag'
            report = prepare(path, root, bag_frame_limit=2)
            self.assertEqual(report['frames'], 2)
            self.assertEqual(report['topic'], '/os/lidar_packets')
            self.assertEqual(report['alignment'], 'Ouster SLAM')
            self.assertEqual(report['points'], 2*64*2048)
            poses = [json.loads(row) for row in (root/POSES).read_text().splitlines()]
            self.assertEqual([p['frame_id'] for p in poses], [100, 101])
            self.assertGreater(poses[-1]['last_column_to_target'][0][3], .04)
            xyz, _, rgb, valid = next(chunks(root, report))
            self.assertTrue(valid.all() and np.isfinite(xyz).all())
            self.assertAlmostEqual(rgb.max(), 1.)
            self.assertGreater(np.ptp(xyz[:, 0]), 19.)
            metadata = (root/'lidar.json').rename(root/'custom sensor.json')
            with self.assertRaisesRegex(ValueError, 'bag_metadata'):
                prepare(path, root)
            report = prepare(path, root, bag_metadata=str(metadata), bag_frame_limit=1)
            self.assertEqual(report['frames'], 1)
            self.assertEqual(report['calibration'], metadata.name)
            with self.assertRaisesRegex(ValueError, 'bag_topic'):
                prepare(path, root, bag_topic='/os/imu_packets')
