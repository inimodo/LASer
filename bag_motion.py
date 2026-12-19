"""Frame transforms for mobile ROS1 PointCloud2 recordings. Coordinates are in metres."""
from bisect import bisect_left
from collections import defaultdict, deque

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

FIXED_FRAMES = ('map', 'world', 'odom', 'global')


def frame(name):
    return name.strip().strip('/')


def stamp(header, recorded):
    return header.stamp.sec*10**9 + header.stamp.nanosec or recorded


def matrix(position, rotation):
    xyz = np.array([position.x, position.y, position.z])
    quat = np.array([rotation.x, rotation.y, rotation.z, rotation.w])
    if not np.isfinite(xyz).all() or not np.isfinite(quat).all() or np.linalg.norm(quat) < 1.e-8:
        # A bag can include uninitialized poses from unrelated estimators.
        # Reject invalid samples only if the selected trajectory needs them.
        return None
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_quat(quat).as_matrix()
    pose[:3, 3] = xyz
    return pose


class PoseGraph:
    """TF maps child coordinates to parent. Prefer TF over duplicate odometry."""
    def __init__(self):
        self.tracks = defaultdict(dict)
        self.static = {}
        self.odometry = defaultdict(dict)
        self.odom_topics = defaultdict(set)

    def add(self, message, recorded, topic):
        if hasattr(message, 'transforms'):
            for tf in message.transforms:
                pair = frame(tf.child_frame_id), frame(tf.header.frame_id)
                value = matrix(tf.transform.translation, tf.transform.rotation)
                if frame(topic).split('/')[-1] == 'tf_static':
                    self.static[pair] = value
                else:
                    self.tracks[pair][stamp(tf.header, recorded)] = value
        else:
            pair = frame(message.child_frame_id), frame(message.header.frame_id)
            if not all(pair) or pair[0] == pair[1]:
                return
            self.odom_topics[pair].add(topic)
            pose = message.pose.pose
            self.odometry[pair][stamp(message.header, recorded)] = matrix(pose.position, pose.orientation)

    def route(self, source, requested, single):
        # A map or odom cloud is already in a fixed frame. Never apply the
        # vehicle transform twice. For other frames, walk both directions.
        if not requested and source.split('/')[-1] in FIXED_FRAMES:
            return source, []
        neighbors = defaultdict(list)
        for pair in sorted(self.static.keys() | self.tracks.keys() | self.odometry.keys()):
            child, parent = pair
            if child and parent and child != parent:
                neighbors[child].append((parent, pair, False))
                neighbors[parent].append((child, pair, True))
        paths = {source: []}
        queue = deque([source])
        while queue:
            node = queue.popleft()
            for other, pair, inverse in neighbors[node]:
                if other not in paths:
                    paths[other] = paths[node]+[(pair, inverse)]
                    queue.append(other)
        if requested:
            if requested not in paths:
                raise ValueError(f'No TF/odometry path from {source!r} to {requested!r}. '
                                 f'Reachable frames: {", ".join(paths)}. Check the sensor mounting transform.')
            return requested, paths[requested]
        for name in FIXED_FRAMES:
            for candidate, path in paths.items():
                if candidate.split('/')[-1] == name:
                    return candidate, path
        # A custom localization frame is usable when it is the unique root
        # of a moving chain, e.g. camera_init -> body -> lidar.
        roots = [name for name, path in paths.items() if path and
                 all(inverse for _, _, inverse in neighbors[name]) and
                 any(pair in self.tracks or pair in self.odometry for pair, _ in path)]
        if len(roots) == 1:
            return roots[0], paths[roots[0]]
        if single:
            return source or 'sensor', []
        raise ValueError(f'Cannot align moving clouds in frame {source!r}. No unique fixed frame. '
                         f'Reachable frames: {", ".join(paths)}. Supply matching TF/odometry and sensor '
                         'mounting data, set bag_target_frame, or use Estimate motion (ICP) for overlapping '
                         'scans. Use Already registered only for clouds in a common fixed frame.')

    def resolve(self, source, requested='', single=False):
        target, path = self.route(source, requested, single)
        edges, descriptions = [], []
        for pair, inverse in path:
            if pair in self.tracks:
                data, kind = self.tracks[pair], 'tf'
            elif pair in self.static:
                data, kind = None, 'tf_static'
            else:
                if len(self.odom_topics[pair]) > 1:
                    topics = ', '.join(sorted(self.odom_topics[pair]))
                    raise ValueError(f'Conflicting odometry for {pair[0]} → {pair[1]} on {topics}. '
                                     'Record a single odometry source or supply the corresponding TF.')
                data, kind = self.odometry[pair], 'odometry'
            times = sorted(data) if data else None
            edges.append((pair, inverse, data, times))
            descriptions.append(dict(child=pair[0], parent=pair[1], inverse=inverse, source=kind))
            if kind == 'odometry':
                descriptions[-1]['topic'] = next(iter(self.odom_topics[pair]))

        def transform(t):
            out = np.eye(4)
            for pair, inverse, data, times in edges:
                invalid = f'Invalid translation or quaternion for {pair[0]} → {pair[1]} at {t} ns.'
                if times is None:
                    pose = self.static[pair]
                elif t in data:
                    pose = data[t]
                else:
                    i = bisect_left(times, t)
                    if i == 0 or i == len(times) or times[i]-times[i-1] > 1_000_000_000:
                        raise ValueError(f'Missing time-matched pose {pair[0]} → {pair[1]} at {t} ns. '
                                         'Check clock synchronization, TF and odometry coverage. '
                                         'LASer will not extrapolate or bridge gaps over one second.')
                    a, b = data[times[i-1]], data[times[i]]
                    if a is None or b is None:
                        raise ValueError(invalid)
                    fraction = (t-times[i-1])/(times[i]-times[i-1])
                    pose = np.eye(4)
                    pose[:3, 3] = (1-fraction)*a[:3, 3]+fraction*b[:3, 3]
                    rotations = Rotation.from_matrix([a[:3, :3], b[:3, :3]])
                    pose[:3, :3] = Slerp([0., 1.], rotations)(fraction).as_matrix()
                if pose is None:
                    raise ValueError(invalid)
                out = (np.linalg.inv(pose) if inverse else pose) @ out
            return out
        return target, descriptions, transform


class ScanOdometry:
    """Opt-in, local point-to-plane ICP. No global coordinates or loop closure."""
    def __init__(self):
        self.previous = None
        self.pose = np.eye(4)
        self.step = np.eye(4)

    def update(self, xyz):
        from scipy.spatial import cKDTree
        from campus_core import spatial_sample
        points, = spatial_sample(xyz, .18, 18000)
        if len(points) < 100:
            raise ValueError('ICP requires at least 100 distinct local samples in each scan.')
        if self.previous is not None:
            base = self.previous
            tree = cKDTree(base)
            patch = base[tree.query(base, k=12)[1]]
            patch -= patch.mean(axis=1, keepdims=True)
            eigen, axes = np.linalg.eigh(patch.transpose(0, 2, 1) @ patch)
            planar = (eigen[:, 1] > 1.e-5) & (eigen[:, 0] < .25*eigen[:, 1])
            guess = self.step.copy()
            for radius in (1.5, .65, .30):
                for _ in range(10):
                    moved = points @ guess[:3, :3].T + guess[:3, 3]
                    distance, idx = tree.query(moved)
                    good = (distance < radius) & planar[idx]
                    if good.sum() < max(60, .2*len(points)):
                        raise ValueError('ICP has too little overlap or planar support. Use recorded poses.')
                    p, n = moved[good], axes[idx[good], :, 0]
                    error = np.sum((base[idx[good]]-p)*n, axis=1)
                    weight = np.sqrt(np.minimum(1., .08/np.maximum(abs(error), 1.e-9)))
                    jac = np.column_stack((np.cross(p, n), n))
                    step, _, rank, _ = np.linalg.lstsq(jac*weight[:, None], error*weight, rcond=1.e-4)
                    if rank < 6:
                        raise ValueError('ICP cannot determine motion from these surfaces. Use recorded poses.')
                    delta = np.eye(4)
                    delta[:3, :3] = Rotation.from_rotvec(step[:3]).as_matrix()
                    delta[:3, 3] = step[3:]
                    guess = delta @ guess
                    if np.linalg.norm(step) < 1.e-5:
                        break
            if np.median(abs(error)) > .10 or np.linalg.norm(guess[:3, 3]) > 5.:
                raise ValueError('ICP alignment is unreliable at this frame. Use recorded poses.')
            self.pose = self.pose @ guess
            self.step = guess
        self.previous = points
        return self.pose
