"""Write genuine indexed ROS1 recordings and exercise the native worker without ROS."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from rosbags.rosbag1 import Writer
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bag_motion import PoseGraph, ScanOdometry
from make_demo_bag import cloud, header, street, transform, write_demo
from project_cli import build
from rosbag_reader import CLOUD, ICP, ODOM, POSES, REGISTERED, chunks, decode, prepare, ros_types
from worker import scan_paths


class TestBag(unittest.TestCase):
    def setUp(self):
        cache = tempfile.TemporaryDirectory()
        self.addCleanup(cache.cleanup)
        self.root = Path(cache.name)
        self.path = self.root/'Straße 1.BAG'

    def test_motion_and_lz4(self):
        write_demo(self.path)
        report = prepare(self.path, self.root)
        self.assertEqual(report['frames'], 3)
        self.assertEqual(report['target_frame'], 'map')
        self.assertEqual([s['source'] for s in report['chain']], ['tf_static', 'tf'])
        (xyz, labels, color, valid), = chunks(self.root, report)
        expected, rgb = street()
        np.testing.assert_allclose(xyz, np.tile(expected, (3, 1)), atol=1e-6)
        np.testing.assert_allclose(color[:len(rgb), 0], (rgb >> 16)/255., atol=1e-6)
        self.assertTrue(valid.all())
        self.assertFalse(labels.any())
        poses = [json.loads(row) for row in (self.root/POSES).read_text().splitlines()]
        self.assertEqual(poses[1]['source_to_target'][0][3], .5)
        self.assertEqual(poses[1]['source_to_target'][2][3], 1.6)

    def test_odometry_rotation_and_missing_time(self):
        types = ros_types().types

        def geom(name, *args):
            return types['geometry_msgs/msg/'+name](*args)

        v = geom('Vector3', 0., 0., 0.)
        twist = geom('TwistWithCovariance', geom('Twist', v, v), np.zeros(36))
        graph = PoseGraph()
        for t, angle in [(10**9, 0), (2*10**9, np.pi/2)]:
            p = geom('Pose', geom('Point', 10., 20., 0.),
                     geom('Quaternion', 0., 0., np.sin(angle/2), np.cos(angle/2)))
            odom = types[ODOM](header(types, t, '/odom'), '/base', geom('PoseWithCovariance', p, np.zeros(36)), twist)
            graph.add(odom, t, '/odom')
        graph.add(transform(types, 0, 'base', 'lidar', (1., 0., 0.)), 0, 'tf_static')
        target, path, lookup = graph.resolve('lidar')
        self.assertEqual(target, 'odom')
        self.assertEqual(path[-1]['source'], 'odometry')
        time = 1500000000
        np.testing.assert_allclose(lookup(time)[:3, 3], [10+2**-.5, 20+2**-.5, 0.])
        inverse = graph.resolve('odom', 'lidar')[2]
        np.testing.assert_allclose(lookup(time) @ inverse(time), np.eye(4), atol=1.e-9)
        with self.assertRaisesRegex(ValueError, 'time-matched'):
            lookup(3*10**9)
        graph.add(odom, t, '/wheel_odometry')
        with self.assertRaisesRegex(ValueError, 'Conflicting odometry'):
            graph.resolve('lidar')
        # A TF source for this pair supersedes both odometry estimators.
        graph.add(transform(types, t, 'odom', 'base', (5., 0., 0.)), t, '/tf')
        bad = transform(types, t, 'odom', 'unrelated', (0., 0., 0.))
        bad.transforms[0].transform.rotation.w = 0.
        graph.add(bad, t, '/tf')
        np.testing.assert_array_equal(graph.resolve('lidar')[2](t)[:3, 3], [6., 0., 0.])
        with self.assertRaisesRegex(ValueError, 'Invalid translation or quaternion'):
            graph.resolve('unrelated')[2](t)

    def test_padded_big_endian_packed_rgb_and_intensity(self):
        types = ros_types().types
        msg = cloud(types, 1, 'map', np.zeros((4, 3)), np.zeros(4))
        msg.height = msg.width = 2
        msg.row_step, msg.is_bigendian = 40, True
        msg.data = np.zeros(80, np.uint8)
        records = np.ndarray((2, 2, 4), dtype='>f4', buffer=msg.data, strides=(40, 16, 4))
        records[:, :, 0] = [[np.nan, 2], [3, 4]]
        records[:, :, 1:3] = [5., 6.]
        records.view('>u4')[:, :, 3] = 0xff80a030
        msg.fields[-1].name = 'rgba'
        xyz, rgb, _, source = decode(msg)
        self.assertEqual(source, 'PointCloud2 RGB')
        np.testing.assert_allclose(xyz, [[2, 5, 6], [3, 5, 6], [4, 5, 6]])
        np.testing.assert_allclose(rgb*255., np.tile([128, 160, 48], (3, 1)))
        msg.fields[-1].name = 'intensity'
        records[:, :, 3] = 37.
        np.testing.assert_allclose(decode(msg)[1], 37.)
        msg.fields.pop()
        self.assertFalse(decode(msg)[2].any())
        msg.row_step = 20
        with self.assertRaisesRegex(ValueError, 'row_step'):
            decode(msg)

    def test_bz2_selection_and_preview(self):
        write_demo(self.path, second_topic=True, compression=Writer.CompressionFormat.BZ2)
        with self.assertRaisesRegex(ValueError, r'bag_topic.*/lidar/points.*/other'):
            prepare(self.path, self.root)
        r = prepare(self.path, self.root, bag_topic='/other', bag_frame_limit=2)
        self.assertEqual((r['available_frames'], r['frames']), (3, 2))
        np.testing.assert_allclose(next(chunks(self.root, r))[0], np.tile(street()[0], (2, 1)), atol=1.e-6)
        (self.root/'map.laz').touch()
        with self.assertRaisesRegex(ValueError, 'one .bag'):
            scan_paths(self.root)

    def test_registered_map_intensity_scales_across_frames(self):
        store = ros_types()
        with Writer(self.path) as writer:
            topic = writer.add_connection('/points', CLOUD, typestore=store)
            for i, value in enumerate([20., 80.], 1):
                msg = cloud(store.types, i, '/map', np.array([[i, 0., 0.]]), np.zeros(1))
                msg.fields[-1].name = 'reflectivity'
                msg.data.view('<f4')[3] = value
                writer.write(topic, i, store.serialize_ros1(msg, CLOUD))
        report = prepare(self.path, self.root)
        self.assertEqual(report['color_source'], 'LiDAR intensity (grayscale)')
        self.assertEqual(report['chain'], [])
        _, _, colors, valid = next(chunks(self.root, report))
        np.testing.assert_allclose(colors, [[.25]*3, [1.]*3])
        self.assertTrue(valid.all())

    def test_intensity_bake_modes_share_a_registered_mesh(self):
        from PIL import Image
        from stage_worker import read_info, run_stage

        store = ros_types()
        xyz, _ = street()
        with Writer(self.path) as writer:
            topic = writer.add_connection('/points', CLOUD, typestore=store)
            msg = cloud(store.types, 1, '/map', xyz, np.zeros(len(xyz)))
            msg.fields[-1].name = 'intensity'
            values = msg.data.view('<f4')[3::4]
            values[:] = np.where(xyz[:, 0] > 0., 40., 20.)
            values[::41] = 250.
            writer.write(topic, 1, store.serialize_ros1(msg, CLOUD))

        def stage(name, tag='', **options):
            folder = self.root/(name+tag)
            folder.mkdir()
            run_stage(name, folder, options)
            return str(folder)

        scan = stage('scan', scan=str(self.path))
        tiles = stage('tiles', scan_folder=scan, tile_size=30, overlap=2, voxel=.12, max_points=400000,
                      preview_tiles=0, segmentation='Street LiDAR')
        mesh = stage('mesh', tiles_folder=tiles, method='Poisson', device='cpu', triangle_budget=40000,
                     max_gap=.7, vegetation='mesh', lods=False, building_mode='Scan-guided walls',
                     object_spacing=.6, clean_objects=True)
        for tag in ('Filtered intensity', 'Raw intensity', 'Neutral'):
            settings = {} if tag == 'Filtered intensity' else dict(bag_shading=tag)
            result = stage('bake', tag, tiles_folder=tiles, mesh_folder=mesh, orthophoto='',
                           lidar_crs='', photos='', texture_size=256, acceleration='Auto', **settings)
            report = read_info(result)
            self.assertEqual(report['bag_shading'], tag)
            self.assertAlmostEqual(report['rosbag']['intensity_levels'][2], .16, places=4)
            with Image.open(Path(result)/'building_00001.png') as image:
                gray = np.asarray(image)[:, :, 0]
            if tag == 'Neutral':
                self.assertEqual(np.ptp(gray), 0)
            elif tag == 'Raw intensity':
                self.assertEqual(gray.max(), 255)
            else:
                self.assertGreater(np.ptp(gray), 40)
                self.assertLess(gray.max(), 230)
                self.assertGreater(gray.min(), 60)

    def test_missing_poses_do_not_stack_scans(self):
        write_demo(self.path, poses=False, compression=None)
        with self.assertRaisesRegex(ValueError, 'Cannot align'):
            prepare(self.path, self.root)
        with self.assertRaisesRegex(ValueError, 'mounting transform'):
            prepare(self.path, self.root, bag_target_frame='map')
        self.assertEqual(prepare(self.path, self.root, bag_frame_limit=1)['frames'], 1)
        self.assertEqual(prepare(self.path, self.root, bag_alignment=REGISTERED)['frames'], 3)

    def test_missing_pointcloud_topic(self):
        store = ros_types()
        kind = 'std_msgs/msg/String'
        with Writer(self.path) as writer:
            topic = writer.add_connection('/packets', kind, typestore=store)
            writer.write(topic, 1, store.serialize_ros1(store.types[kind]('no xyz'), kind))
        with self.assertRaisesRegex(ValueError, 'PointCloud2.*/packets'):
            prepare(self.path, self.root)

    def test_icp_recovers_rigid_motion_and_rejects_one_plane(self):
        rng = np.random.default_rng(42)
        points = rng.uniform(-4, 4, (12000, 3))
        for i in range(3):
            points[i*4000:i*4000+4000, i] = 3.
        rotation = Rotation.from_euler('z', .035).as_matrix()
        translation = [.22, .13, .06]
        store = ros_types()
        with Writer(self.path) as writer:
            topic = writer.add_connection('/points', CLOUD, typestore=store)
            for i, xyz in enumerate([points, (points-translation) @ rotation]):
                msg = cloud(store.types, i+1, 'sensor', xyz, np.zeros(len(xyz)))
                writer.write(topic, i+1, store.serialize_ros1(msg, CLOUD))
        r = prepare(self.path, self.root, bag_alignment=ICP)
        self.assertEqual(r['target_frame'], 'first_scan')
        registered = next(chunks(self.root, r))[0]
        np.testing.assert_allclose(registered[:len(points)], registered[len(points):], atol=.002)
        icp = ScanOdometry()
        icp.update(points[:4000])
        with self.assertRaisesRegex(ValueError, 'cannot determine'):
            icp.update(points[:4000])

    def test_bag_to_glb_without_imagery(self):
        import trimesh
        write_demo(self.path)
        out = build(self.path, 'scene-glb', output=self.root/'out', texture_size=256)
        report = json.loads((out/'manifest.json').read_text(encoding='utf-8'))
        self.assertEqual(report['texture_source'], 'PointCloud2 RGB')
        self.assertIsNone(report['crs'])
        self.assertTrue(report['street_lidar'])
        self.assertEqual(len((out/report['rosbag']['poses']).read_text().splitlines()), 3)
        house, = [a for a in report['assets'] if a['class'] == 'building']
        self.assertEqual(house['reconstruction'], 'Measured street facade')
        self.assertGreater(house['neural_wall_samples'], 5000)
        self.assertGreater(house['inferred_base_triangles'], 100)
        scene = trimesh.load_scene(out/'scene.glb', process=False)
        mesh = scene.geometry[house['name']]
        self.assertTrue(np.all(np.isfinite(mesh.visual.uv)))
        xyz = mesh.vertices[:, [0, 2, 1]]*[1, -1, 1]+report['origin_lidar_xyz']
        self.assertGreater(np.ptp(xyz[xyz[:, 2] < .02, 0]), 15.)
        for x, z, y in ((0., 3., 4.5), (4., 1., 5.28), (-4., 4., 5.), (-6.4, 6., 5.14)):
            part = xyz[(abs(xyz[:, 0]-x) < .3) & (abs(xyz[:, 2]-z) < .3)]
            self.assertGreater(len(part), 5)
            self.assertAlmostEqual(np.median(part[:, 1]), y, delta=.025)
        # A long narrow cornice should survive all the way to the exported mesh.
        cornice = xyz[(abs(xyz[:, 2]-7.5) < .16) & (xyz[:, 1] < 4.83)]
        self.assertGreater(np.ptp(cornice[:, 0]), 15.)

    def test_street_mesh_preserves_openings_and_requires_ground_for_base(self):
        from street import street_surface
        x, z = np.meshgrid(np.arange(0., 12., .1), np.arange(.25, 6., .1))
        keep = (abs(x-3.) > 1.) | (z > 2.5)
        wall = np.column_stack((x[keep], np.zeros(keep.sum()), z[keep]))
        for ground in (np.empty((0, 3)), np.array([[0., -3., 0.]])):
            v, f, uv, stats = street_surface(wall, ground, .1, .7, 40000)
            self.assertEqual(stats['inferred_base_triangles'], 0)
            self.assertGreaterEqual(v[:, 2].min(), .25)
        x, y = np.meshgrid(np.arange(0., 6., .15), np.arange(-3., 0., .15))
        road = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
        v, f, uv, stats = street_surface(wall, road, .1, .7, 40000)
        self.assertGreater(stats['inferred_base_triangles'], 0)
        self.assertGreaterEqual(v[v[:, 0] > 7., 2].min(), .25)
        self.assertTrue((np.cross(v[f[:, 1]]-v[f[:, 0]], v[f[:, 2]]-v[f[:, 0]])[:, 1] < 0.).all())
        centers = v[f].mean(axis=1)
        self.assertFalse(((abs(centers[:, 0]-3.) < .75) & (centers[:, 2] < 2.2)).any())

    def test_local_depth_network_denoises_steps_and_preserves_missing_returns(self):
        from facade_ai import FacadeFilter
        x, z = np.meshgrid(np.arange(221), np.arange(100))
        target = .003*x+.50*((x % 30) < 10)-.22*(z % 30 < 4)
        measured = target+np.random.default_rng(13).normal(0, .026, target.shape)
        measured[10:30, 50:60] = np.nan
        result = FacadeFilter().apply(measured)
        np.testing.assert_array_equal(np.isnan(result), np.isnan(measured))
        self.assertLessEqual(np.nanmax(abs(result-measured)), .050001)
        self.assertLess(np.nanmean((result-target)**2), .45*np.nanmean((measured-target)**2))
