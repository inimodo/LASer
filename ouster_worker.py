"""Decode ROS1 Ouster packets with the isolated Windows Ouster SDK."""
import json
from pathlib import Path
import sys

import numpy as np
from ouster.sdk import core, mapping
from rosbags.rosbag1 import Reader

from bag_motion import ScanOdometry
from rosbag_reader import ICP, POSES, cache_frames


def payload(raw):
    # Both PacketMsg.buf and std_msgs/String use ROS1 length-prefixed bytes.
    if len(raw) < 4 or int.from_bytes(raw[:4], 'little') != len(raw)-4:
        raise ValueError('Invalid ROS1 Ouster packet or metadata length.')
    return memoryview(raw)[4:]


def select_packets(reader, topic):
    channels = [c for c in reader.connections if c.msgcount and
                c.msgtype in ('ouster_ros/msg/PacketMsg', 'ouster_sensor_msgs/msg/PacketMsg')]
    # Remapped streams can have arbitrary names. The SDK's smallest lidar
    # packets are much larger than the legacy 48-byte IMU messages.
    topics = sorted({c.topic for c in channels if 'imu' not in c.topic.split('/')[-1].lower()
                     and len(next(reader.messages(connections=[c]))[2]) > 512})
    selected = topic or (topics[0] if len(topics) == 1 else '')
    if selected not in topics:
        raise ValueError(f'Set bag_topic to one Ouster LiDAR packet topic. Available: {", ".join(topics) or "none"}')
    return [c for c in channels if c.topic == selected], topics


def calibration(reader, path, topic, metadata):
    if metadata:
        file = Path(metadata)
    else:
        strings = [c for c in reader.connections if c.msgtype == 'std_msgs/msg/String'
                   and c.msgcount and c.topic.endswith('/metadata')]
        matching = [c for c in strings if c.topic.rpartition('/')[0] == topic.rpartition('/')[0]]
        if matching or len(strings) == 1:
            conn, _, raw = next(reader.messages(connections=matching or strings))
            return payload(raw).tobytes().decode('utf-8-sig'), conn.topic
        candidates = [path.with_suffix('.json'), path.with_name(path.stem+'_metadata.json'),
                      path.with_name('lidar.json'), path.with_name('metadata.json')]
        file = next((p for p in candidates if p.is_file()), None)
    if not file or not file.is_file():
        raise ValueError('Raw Ouster packets require sensor calibration. Set bag_metadata to the matching '
                         'sensor JSON or place lidar.json beside the .bag.')
    return file.read_text(encoding='utf-8-sig'), file.name


def rotations(reader, channels, info):
    layout = core.PacketFormat(info)
    batch = core.FrameBatcher(info)
    frame = core.LidarFrame(info)
    for _, stamp, raw in reader.messages(connections=channels):
        buf = payload(raw)
        size = layout.lidar_packet_size
        # Older ouster_ros versions include one trailing byte.
        if len(buf) not in (size, size+1):
            raise ValueError(f'Ouster packet size {len(buf)} disagrees with bag_metadata ({size}). '
                             'Check sensor model, UDP profile and bag_topic.')
        packet = core.LidarPacket(layout)
        packet.buf[:] = np.frombuffer(buf, np.uint8, count=size)
        packet.host_timestamp = stamp
        if packet.validate(info) != core.PacketValidationFailure.NONE:
            raise ValueError('Ouster packet ID disagrees with bag_metadata. Use the JSON from this recording.')
        if batch.batch(packet, frame):
            yield frame
            frame = core.LidarFrame(info)
    if batch.batched_packets():
        batch.finalize_frame(frame)
        yield frame


def registered(reader, channels, info, report):
    lut = core.XYZLut(info)
    icp = ScanOdometry() if report['alignment'] == ICP else None
    slam = None
    for frame in rotations(reader, channels, info):
        valid = (frame.status & 1) != 0
        mask = valid[None, :] & (frame.field('RANGE') > 0)
        if valid.sum() < info.w//4 or mask.sum() < 100:
            report['skipped_partial_frames'] += 1
            continue
        xyz = lut(frame)[mask]
        if icp:
            pose = icp.update(xyz)
            xyz = xyz @ pose[:3, :3].T + pose[:3, 3]
        else:
            if slam is None:
                slam = mapping.SlamEngine.create([info])
            result = slam.update(core.FrameSet([frame]))
            poses = result.frames()[0].body_to_world
            # The SDK estimates one pose per azimuth column. Keep scanner
            # motion within the revolution instead of rigidly moving a sweep.
            col = np.nonzero(mask)[1]
            xyz = np.einsum('nij,nj->ni', poses[col, :3, :3], xyz) + poses[col, :3, 3]
            pose = poses[frame.get_first_valid_column()]
        if not np.isfinite(xyz).all() or not np.isfinite(pose).all():
            raise ValueError('Non-finite Ouster trajectory. Check calibration and capture timing.')
        values = frame.field('REFLECTIVITY')[mask].astype(np.float32)
        colors = np.repeat(values[:, None], 3, axis=1)
        record = dict(stamp_ns=int(frame.get_first_valid_receive_timestamp()), frame_id=int(frame.frame_id),
                      valid_columns=int(valid.sum()), source_to_target=pose.tolist())
        if not icp:
            record.update(last_column_to_target=poses[frame.get_last_valid_column()].tolist())
        yield mask.size, (xyz, colors, np.ones(len(xyz), np.uint8), record)


def convert(path, folder, topic, metadata, alignment, limit):
    with Reader(path) as reader:
        channels, topics = select_packets(reader, topic)
        topic = channels[0].topic
        raw, name = calibration(reader, path, topic, metadata)
        try:
            info = core.LidarInfo(raw)
            if not info.w or not info.h or not len(info.beam_altitude_angles) or not len(info.beam_azimuth_angles):
                raise ValueError('Missing beam geometry or scan dimensions')
        except Exception as exc:
            raise ValueError(f'Cannot use Ouster calibration {name}. Check bag_metadata. {exc}') from exc
        total = sum(c.msgcount for c in channels)
        estimate = max(1, round(total*info.format.columns_per_packet/info.w))
        report = dict(format='ROS1 bag v2.0', decoder='Ouster PacketMsg', input_file=path.name,
                      sensor=info.prod_line, columns=info.w, beams=info.h, fps=info.fps,
                      calibration=name, topic=topic, topics=topics, poses=POSES, packets=total,
                      available_frames=estimate, selected_frames=limit, skipped_partial_frames=0,
                      source_frame='ouster_body', target_frame='first_scan', chain=[],
                      alignment=ICP if alignment == ICP else 'Ouster SLAM', per_column_poses=alignment != ICP,
                      color_source='LiDAR intensity (Ouster reflectivity)')
        print(f'Ouster {info.prod_line} {info.w}x{info.h} · {topic} · {report["alignment"]}', flush=True)
        with (folder/POSES).open('w', encoding='utf-8') as log:
            cache_frames(registered(reader, channels, info, report), report, folder, log)
        report['selected_frames'] = report['frames']
        (folder/'ouster_report.json').write_text(json.dumps(report), encoding='utf-8')


if __name__ == '__main__':
    path, folder, *options, limit = sys.argv[1:]
    try:
        convert(Path(path), Path(folder), *options, int(limit))
    except Exception as exc:
        (Path(folder)/'ouster_error.txt').write_text(str(exc), encoding='utf-8')
        raise
