"""Generate a small, synthetic ROS1 drive for local setup and registration checks."""
import argparse
from pathlib import Path

import numpy as np
from rosbags.rosbag1 import Writer

from rosbag_reader import CLOUD, TF, ros_types


def street():
    x, y = np.meshgrid(np.arange(-10, 10.01, .20), np.arange(-3, 5.01, .20))
    street = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
    x, z = np.meshgrid(np.arange(-8, 8.01, .08), np.arange(.05, 8.01, .08))
    # Model the visible street elevation only, including repeated reveals
    # and a projecting bay. The reconstruction has no access to these masks.
    bay = (abs(x) < 1.8) & (z > 2.3) & (z < 4.5)
    inset = (abs(x-4) < .7) & (z > .3) & (z < 2.5)
    dx = np.min(abs(x[..., None]-[-6.4, -4., -1.4, 1.4, 4., 6.4]), axis=2)
    dz = np.minimum(abs(z-1.42), abs(z-6.02))
    window = (dx < .69) & (dz < .76) & ~inset
    sill = (dx < .82) & (dz > .76) & (dz < .91) & ~inset
    cornice = (z > 7.39) & (z < 7.65)
    wall = np.c_[x.ravel(), (5.-.5*bay+.28*inset+.14*window-.12*sill-.22*cornice).ravel(), z.ravel()]
    xyz = np.vstack((street, wall))
    xyz += np.random.default_rng(42).normal(0, .012, xyz.shape)
    rgb = np.full(len(xyz), 0x686D73)
    paint = rgb[len(street):].reshape(x.shape)
    paint[:] = 0xD5BB8C
    paint[window | bay] = 0x527692
    paint[sill | cornice | (window & ((dx < .07) | (dz < .07))) |
          (bay & ((abs(x) > 1.6) | (abs(z-3.4) > .88) | (abs(abs(x)-.53) < .08)))] = 0xF5EEE1
    paint[inset] = 0x6E4533
    return xyz, rgb


def header(types, ns, name):
    return types['std_msgs/msg/Header'](0, types['builtin_interfaces/msg/Time'](*divmod(ns, 10**9)), name)


def transform(types, ns, parent, child, translation):
    def item(name, *values):
        return types['geometry_msgs/msg/'+name](*values)
    tf = item('Transform', item('Vector3', *translation), item('Quaternion', 0., 0., 0., 1.))
    return types[TF]([item('TransformStamped', header(types, ns, parent), child, tf)])


def cloud(types, ns, name, xyz, rgb):
    field = types['sensor_msgs/msg/PointField']
    fields = [field(k, i*4, 7, 1) for i, k in enumerate(('x', 'y', 'z', 'rgb'))]
    data = np.zeros((len(xyz), 4), '<f4')
    data[:, :3] = xyz
    data.view('<u4')[:, 3] = rgb
    return types[CLOUD](header(types, ns, name), 1, len(data), fields, False, 16, 16*len(data),
                        data.view(np.uint8).ravel(), True)


def write_demo(path, *, poses=True, frame='lidar', second_topic=False, compression=Writer.CompressionFormat.LZ4):
    xyz, rgb = street()
    store = ros_types()
    types = store.types
    writer = Writer(path)
    if compression:
        writer.set_compression(compression)
    with writer:
        def add(topic, kind):
            return writer.add_connection(topic, kind, typestore=store)

        def send(conn, ns, obj):
            writer.write(conn, ns, store.serialize_ros1(obj, conn.msgtype))

        points = add('/lidar/points', CLOUD)
        if second_topic:
            other = add('/other', CLOUD)
        start = 10**9
        if poses:
            static, tf = add('/tf_static', TF), add('/tf', TF)
            send(static, start, transform(types, start, 'base_link', 'lidar', (0., 0., 1.6)))
            for i in (0, 2):
                t = start+i*100_000_000
                send(tf, t, transform(types, t, 'map', 'base_link', (.5*i, 0., 0.)))
        for i in range(3):
            t = start+i*100_000_000
            samples = xyz-[.5*i, 0., 1.6] if poses else xyz
            msg = cloud(types, t, frame, samples, rgb)
            send(points, t, msg)
            if second_topic:
                send(other, t, msg)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    write_demo(parser.parse_args().path)
