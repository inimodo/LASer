"""Generate a moving legacy OS-1-64 ROS1 stream using the SDK's design values."""
from pathlib import Path
import sys
import json

import numpy as np
from ouster.sdk import core
from rosbags.rosbag1 import Writer
from rosbags.typesys import get_typestore, get_types_from_msg, Stores


def generate(root):
    info = core.LidarInfo.from_default(core.LidarMode._2048x10)
    source = json.loads(info.to_json_string())
    legacy = dict(**source['sensor_info'], **source['beam_intrinsics'], **source['imu_intrinsics'],
                  **source['lidar_intrinsics'], lidar_mode='2048x10', data_format=source['lidar_data_format'])
    (root/'lidar.json').write_text(json.dumps(legacy), encoding='utf-8')
    kind = 'ouster_ros/msg/PacketMsg'
    store = get_typestore(Stores.ROS1_NOETIC)
    store.register(get_types_from_msg('uint8[] buf\n', kind))
    layout = core.PacketFormat(info)
    rays = core.XYZLut(info)(np.full((info.h, info.w), 100000, np.uint32))/100.
    with Writer(root/'test.bag') as writer:
        lidar = writer.add_connection('/os/lidar_packets', kind, typestore=store)
        imu = writer.add_connection('/os/imu_packets', kind, typestore=store)
        for i in range(3):
            frame = core.LidarFrame(info)
            frame.frame_id = 100+i
            frame.timestamp[:] = 1000000000+i*100000000+np.arange(info.w)*48828
            frame.status[:] = 1
            frame.measurement_id[:] = np.arange(info.w)
            frame.receive_timestamp[:] = frame.timestamp[::16]
            frame.field('REFLECTIVITY')[:] = np.arange(info.h)[:, None]+20
            # Intersect rays with a box as the car moves 12 cm per revolution.
            bounds = np.where(rays > 0, [12.-i*.12, 9., 5.], [-8.-i*.12, -11., -1.6])
            frame.field('RANGE')[:] = (np.min(bounds/rays, axis=2)*1000).astype(np.uint32)
            writer.write(imu, int(frame.timestamp[0]), (48).to_bytes(4, 'little')+bytes(48))
            for n, packet in enumerate(core.frame_to_packets(frame, layout, info.init_id, int(info.sn))):
                buf = bytes(packet.buf)+b'\0'  # extra trailing byte from older ROS drivers
                writer.write(lidar, int(frame.timestamp[n*16]), len(buf).to_bytes(4, 'little')+buf)


if __name__ == '__main__':
    generate(Path(sys.argv[1]))
