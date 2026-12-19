"""Read indexed ROS1 bags locally. Cache aligned points once for repeated mesh tests."""
import json
from pathlib import Path

import numpy as np

from bag_motion import FIXED_FRAMES, PoseGraph, ScanOdometry, frame, stamp

CLOUD = 'sensor_msgs/msg/PointCloud2'
TF = 'tf2_msgs/msg/TFMessage'
ODOM = 'nav_msgs/msg/Odometry'
POSES = 'bag_poses.jsonl'
AUTO = 'Auto (TF / odometry)'
ICP = 'Estimate motion (ICP)'
REGISTERED = 'Already registered'
TYPES = {1: 'i1', 2: 'u1', 3: 'i2', 4: 'u2', 5: 'i4', 6: 'u4', 7: 'f4', 8: 'f8'}


def ros_types():
    from rosbags.typesys import Stores, get_types_from_msg, get_typestore
    store = get_typestore(Stores.ROS1_NOETIC)
    if TF not in store.types:
        store.register(get_types_from_msg('geometry_msgs/TransformStamped[] transforms\n', TF))
    return store


def decode(cloud):
    """Honor field byte offsets, row padding and the sender's endianness."""
    w, h, stride, row = cloud.width, cloud.height, cloud.point_step, cloud.row_step
    if not w or not h:
        return None
    if min(w, h, stride) <= 0 or row < w*stride or len(cloud.data) < row*h:
        raise ValueError('Malformed PointCloud2 dimensions, row_step or truncated data.')
    endian = '>' if cloud.is_bigendian else '<'
    fields = {f.name.lower(): f for f in cloud.fields}

    def values(key, packed=False):
        f = fields[key]
        if f.datatype not in TYPES or f.count != 1:
            raise ValueError(f'Unsupported PointCloud2 field {key}. Expected a scalar.')
        dtype = np.dtype(endian+TYPES[f.datatype])
        if f.offset < 0 or f.offset+dtype.itemsize > stride or (packed and dtype.itemsize != 4):
            raise ValueError(f'Invalid offset or width for PointCloud2 field {key}.')
        # Packed PCL RGB may be stored as float32. Reinterpret the bits before
        # converting byte order so even RGBA bit patterns representing NaN survive.
        if packed:
            dtype = np.dtype(endian+'u4')
        return np.ndarray((h, w), dtype=dtype, buffer=cloud.data, offset=f.offset,
                          strides=(row, stride)).ravel()

    if not all(name in fields for name in 'xyz'):
        raise ValueError(f'PointCloud2 needs Cartesian x, y, z in metres. Fields: {", ".join(fields)}')
    xyz = np.column_stack([values(k) for k in 'xyz']).astype(np.float64)
    keep = np.isfinite(xyz).all(axis=1)
    if not keep.any():
        return None
    color = np.zeros((len(xyz), 3), np.float32)
    source = 'neutral_gray'
    if 'rgb' in fields or 'rgba' in fields:
        bits = values('rgb' if 'rgb' in fields else 'rgba', packed=True)
        for i, shift in enumerate((16, 8, 0)):
            color[:, i] = ((bits >> shift) & 255)/255.
        source = 'PointCloud2 RGB'
    elif all(k in fields for k in 'rgb'):
        channels = [values(k) for k in 'rgb']
        float_scale = 255. if any(v.dtype.kind == 'f' and (v[keep] > 1.).any() for v in channels) else 1.
        for i, v in enumerate(channels):
            scale = np.iinfo(v.dtype).max if v.dtype.kind in 'ui' else float_scale
            color[:, i] = np.clip(v/scale, 0, 1)
        source = 'PointCloud2 RGB'
    elif 'intensity' in fields or 'reflectivity' in fields:
        key = 'intensity' if 'intensity' in fields else 'reflectivity'
        color[:] = np.maximum(0, values(key))[:, None]
        source = 'LiDAR intensity (grayscale)'
    valid = np.isfinite(color).all(axis=1) & (source != 'neutral_gray')
    color[~valid] = 0
    return xyz[keep], color[keep], valid[keep].astype(np.uint8), source


def _select(reader, topic):
    clouds = [c for c in reader.connections if c.msgtype == CLOUD and c.msgcount]
    available = sorted({c.topic for c in clouds})
    if not available:
        topics = ', '.join(f'{c.topic} ({c.msgtype})' for c in reader.connections[:12])
        raise ValueError('No sensor_msgs/PointCloud2 topic in this ROS1 bag. Decode raw packets with '
                         f'the sensor driver and record PointCloud2. Found: {topics or "empty bag"}.')
    selected = topic.strip() or (available[0] if len(available) == 1 else '')
    if selected not in available:
        raise ValueError(f'Set bag_topic to one PointCloud2 topic. Available: {", ".join(available)}')
    return [c for c in clouds if c.topic == selected], available


def _motion(reader, store, clouds, limit, requested):
    graph = PoseGraph()
    poses = [c for c in reader.connections if c.msgtype in (TF, 'tf/msg/tfMessage', ODOM)]
    if not poses:
        return graph
    # Don't scan the entire drive for poses when the selected topic is
    # already in a fixed frame. The cache rejects frame changes.
    _, _, raw = next(reader.messages(connections=clouds))
    src = frame(store.deserialize_ros1(raw, CLOUD).header.frame_id)
    if (requested and src == requested) or (not requested and src.split('/')[-1] in FIXED_FRAMES):
        return graph
    stop = None
    if limit:
        # Use the bag index, without decoding the rest of the drive during a preview.
        times = sorted(e.time for c in clouds for e in reader.indexes[c.id][:limit])
        if len(times) >= limit:
            stop = times[limit-1]+1_000_000_001
    for conn, recorded, raw in reader.messages(connections=poses, stop=stop):
        msg = store.deserialize_ros1(raw, ODOM if conn.msgtype == ODOM else TF)
        graph.add(msg, recorded, conn.topic)
    return graph


def prepare(path, folder, *, bag_topic='', bag_target_frame='', bag_alignment=AUTO, bag_frame_limit=0):
    """Stream messages into bounded point blocks. Only the pose index lives across frames."""
    try:
        from rosbags.rosbag1 import Reader, ReaderError
    except ImportError as exc:
        raise RuntimeError('ROS bag reader is missing. Rerun setup_windows.cmd in the updated LASer folder.') from exc
    if bag_frame_limit < 0 or bag_alignment not in (AUTO, ICP, REGISTERED):
        raise ValueError('Invalid bag_frame_limit or bag_alignment.')
    requested = frame(bag_target_frame)
    if requested and bag_alignment != AUTO:
        raise ValueError('bag_target_frame only applies to Auto (TF / odometry). Clear it for local scans.')
    try:
        with Reader(path) as reader:
            clouds, available = _select(reader, bag_topic)
            total = sum(c.msgcount for c in clouds)
            count = min(total, bag_frame_limit or total)
            store = ros_types()
            graph = _motion(reader, store, clouds, bag_frame_limit, requested) if bag_alignment == AUTO else None
            report = dict(format='ROS1 bag v2.0', topic=clouds[0].topic, topics=available,
                          available_frames=total, selected_frames=count, alignment=bag_alignment,
                          poses=POSES, input_file=Path(path).name)
            with (folder/POSES).open('w', encoding='utf-8') as log:
                return _cache(reader, store, clouds, graph, requested, report, folder, log)
    except ReaderError as exc:
        raise ValueError(f'Cannot open indexed ROS1 bag v2.0 {Path(path).name}. '
                         f'Check its format and index. {exc}') from exc


def _cache(reader, store, clouds, graph, requested, report, folder, log):
    motion = ScanOdometry() if report['alignment'] == ICP else None
    lower, upper = np.full(3, np.inf), np.full(3, -np.inf)
    blocks = points = frames = dropped = pending = 0
    maximum = 0.
    buffers = []
    limit = report['selected_frames']

    def flush():
        nonlocal pending, blocks
        if buffers:
            xyz, colors, valid = (np.concatenate(a) for a in zip(*buffers))
            np.savez(folder/f'cloud_{blocks:06}.npz', xyz=xyz, colors=colors, valid=valid)
            blocks += 1
            buffers.clear()
            pending = 0

    for number, (_, recorded, raw) in enumerate(reader.messages(connections=clouds), 1):
        cloud = store.deserialize_ros1(raw, CLOUD)
        t = stamp(cloud.header, recorded)
        src = frame(cloud.header.frame_id)
        decoded = decode(cloud)
        dropped += cloud.width*cloud.height
        if decoded is not None:
            xyz, colors, valid, source = decoded
            dropped -= len(xyz)
            if not frames:
                if graph is not None:
                    target, route, transform = graph.resolve(src, requested, limit == 1)
                else:
                    target = 'first_scan' if motion else src or 'registered'
                    route = []
                report.update(source_frame=src, target_frame=target, chain=route, color_source=source)
            if src != report['source_frame'] or source != report['color_source']:
                raise ValueError('PointCloud2 frame or color encoding changed during the drive. Split this bag.')
            if motion:
                pose = motion.update(xyz)
            elif graph is not None:
                pose = transform(t)
            else:
                pose = np.eye(4)
            xyz = xyz @ pose[:3, :3].T + pose[:3, 3]
            lower = np.minimum(lower, xyz.min(axis=0))
            upper = np.maximum(upper, xyz.max(axis=0))
            maximum = max(maximum, float(colors.max()))
            points += len(xyz)
            frames += 1
            print(json.dumps(dict(index=number, stamp_ns=t, source_to_target=pose.tolist())), file=log)
            buffers.append((xyz, colors, valid))
            pending += len(xyz)
            if pending >= 250_000:
                flush()
        if number == limit or number % 100 == 0:
            print(f'LASER_PROGRESS {number} {limit} Read {points:,} mobile points', flush=True)
        if number == limit:
            break
    flush()
    if not points:
        raise ValueError('Selected PointCloud2 messages contain no finite XYZ points.')
    report.update(frames=frames, discarded_points=dropped, blocks=blocks,
                  origin=np.floor(lower).tolist(), maximum=upper.tolist(), points=points)
    if report['color_source'].startswith('LiDAR intensity'):
        report['intensity_scale'] = maximum or 1.
    return report


def chunks(folder, report):
    for i in range(report['blocks']):
        with np.load(Path(folder)/f'cloud_{i:06}.npz', allow_pickle=False) as data:
            xyz = data['xyz']
            yield (xyz, np.zeros(len(xyz), np.uint8),
                   data['colors']/report.get('intensity_scale', 1.), data['valid'])


def add_arguments(parser):
    parser.add_argument('--bag-topic', default='', help='One PointCloud2 topic. Auto if unique.')
    parser.add_argument('--bag-target-frame', default='', help='Fixed frame in the recorded TF graph')
    parser.add_argument('--bag-frame-limit', type=int, default=0, help='First N cloud messages. 0 reads all.')
    parser.add_argument('--bag-alignment', choices=[AUTO, REGISTERED, ICP], default=AUTO)
