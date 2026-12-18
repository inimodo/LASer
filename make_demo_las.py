"""Generate a small, classified RGB scan with a bay and a recessed facade."""
import argparse

import laspy
import numpy as np


def write_demo(output):
    x, y = np.meshgrid(np.linspace(0, 20, 180), np.linspace(0, 20, 180))
    ground = np.c_[x.ravel(), y.ravel(), (.1*np.sin(x)).ravel()]
    inside = (x >= 4) & (x <= 12) & (y >= 4) & (y <= 12)
    roof = np.c_[x[inside], y[inside], np.full(inside.sum(), 5.)]
    u, z = np.meshgrid(np.linspace(4, 12, 100), np.linspace(0, 5, 75))
    q, h = u.ravel(), z.ravel()
    front = np.full(len(q), 4.)
    front[(q > 5) & (q < 7.5) & (h > 1.6) & (h < 3.8)] -= .65
    front[(q > 9) & (q < 11) & (h > .3) & (h < 3.8)] += .45
    building = np.vstack([np.c_[q, front, h], np.c_[q, np.full(len(q), 12), h],
                          np.c_[np.full(len(q), 4), q, h], np.c_[np.full(len(q), 12), q, h], roof])
    xyz = np.vstack([ground, building])+[400000, 5000000, 200]
    classes = np.r_[np.full(len(ground), 2), np.full(len(building), 6)]
    colors = np.where(classes[:, None] == 2, [26000, 36000, 22000], [47000, 39000, 30000])
    header = laspy.LasHeader(point_format=3, version='1.2')
    header.offsets = np.floor(xyz.min(0))
    header.scales = [.001]*3
    las = laspy.LasData(header)
    las.x, las.y, las.z = xyz.T
    las.classification = classes.astype(np.uint8)
    las.red, las.green, las.blue = colors.astype(np.uint16).T
    las.write(output)
    print(output, len(xyz), 'points')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', default='campus_demo.las', nargs='?')
    write_demo(parser.parse_args().output)
