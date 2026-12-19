"""Generate a small aerial LAS fixture with an intentionally mislabeled street facade."""
import argparse
from pathlib import Path

import laspy
import numpy as np


def write_city(path, *, labeled=True):
    rng = np.random.default_rng(108)
    clouds, colors, labels = [], [], []

    def add(xyz, color, code=1):
        clouds.append(xyz+rng.normal(0, .009, xyz.shape))
        colors.append(np.broadcast_to(color, xyz.shape))
        labels.append(np.full(len(xyz), code, np.uint8))

    # A two-storey pitched house. No ground observations inside its footprint.
    x, y = np.mgrid[0:28:.13, 0:23:.13].reshape(2, -1)
    road = (y >= 4) & (y <= 8)
    site = (x > 6) & (x < 18) & (y > 11) & (y < 20)
    surface = np.c_[x, y, .008*x]
    add(surface[~site & ~road], [111, 143, 88], 2)
    add(surface[road], [100, 103, 105], 11)

    x, y = np.mgrid[6:18.01:.10, 11:20.01:.10].reshape(2, -1)
    add(np.c_[x, y, 7.3+.38*np.minimum(y-11, 20-y)], [156, 79, 56], 6)
    x, z = np.mgrid[6:18.01:.075, .19:7.3:.075].reshape(2, -1)
    dx = abs((x-6) % 3-1.5)
    dz = abs((z-.4) % 3.2-1.7)
    pane = (dx < .74) & (dz < .95)
    ledge = (dx < .90) & (dz >= .95) & (dz < 1.10)
    depth = .24*pane-.15*ledge-.18*((z > 6.85) & (z < 7.10))
    color = np.where(pane[:, None], [57, 91, 112], [220, 193, 149])
    add(np.c_[x, 11+depth, z], color, 5)
    add(np.c_[x, np.full(len(z), 20), z], [220, 193, 149], 6)
    for end in (6, 18):
        y, z = np.mgrid[11:20.01:.095, .2:9:.095].reshape(2, -1)
        keep = z < 7.3+.38*np.minimum(y-11, 20-y)
        add(np.c_[np.full(len(y), end), y, z][keep], [219, 194, 155], 6)

    def shaft(x, y, radius, height, color):
        angle, z = np.mgrid[0:2*np.pi:16j, .12:height:.075].reshape(2, -1)
        add(np.c_[x+radius*np.cos(angle), y+radius*np.sin(angle), z], color)

    shaft(4., 9., .105, 5.5, [68, 76, 80])
    x, y, z = np.mgrid[3.58:4.43:.045, 8.82:9.19:.045, 5.42:5.72:.045].reshape(3, -1)
    add(np.c_[x, y, z], [232, 224, 172])
    shaft(19., 9., .08, 4.5, [99, 99, 104])
    shaft(23., 9., .055, 2.7, [110, 110, 110])
    x, z = np.mgrid[22.58:23.43:.045, 2.03:2.72:.045].reshape(2, -1)
    add(np.c_[x, np.full(len(x), 9.), z], [50, 93, 179])

    for x, y, h, r in [(3., 16., 7., 2.1), (23., 17., 8., 2.4), (25., 2., 1.5, .82)]:
        high = h > 2
        if high:
            shaft(x, y, .17, h*.52, [107, 81, 57])
        unit = rng.normal(size=(2600 if high else 630, 3))
        unit /= np.linalg.norm(unit, axis=1, keepdims=True)
        profile = unit*rng.uniform(.72, 1, (len(unit), 1))
        extent = (h*.33 if high else h*.45)
        add(profile*[r, .85*r, extent]+[x, y, h-extent+.13],
            [54, 112, 64] if high else [86, 118, 52], 5 if high else 3)
    x, z = np.mgrid[4:13:.10, .15:1.55:.075].reshape(2, -1)
    add(np.c_[x, np.full(len(x), 2.), z], [150, 112, 77])
    # Vehicle with a lower bonnet, tapered cabin and both side panels.
    x, y = np.mgrid[15:19.41:.075, 5:6.81:.075].reshape(2, -1)
    roof = np.minimum(1., np.maximum(0., (1.7-abs(x-17.35))/.58))
    add(np.c_[x, y, .97+.68*roof], [65, 110, 142])
    x, z = np.mgrid[15:19.41:.065, .32:1.66:.065].reshape(2, -1)
    keep = (z < .97) | (abs(x-17.35) < 1.7-(z-.97)*.86)
    for side in (5., 6.8):
        add(np.c_[x, np.full(len(x), side), z][keep],
            np.where(z[keep, None] < .97, [65, 110, 142], [40, 59, 72]))

    # Unsupported clutter should never become a scene asset.
    add(rng.uniform([14, 2, 4.2], [15, 2.45, 4.55], (240, 3)), [255, 0, 0])
    xyz = np.vstack(clouds)+[406000., 5200000., 200.]
    header = laspy.LasHeader(point_format=3, version='1.2')
    header.offsets = np.floor(xyz.min(axis=0))
    header.scales = [.001]*3
    las = laspy.LasData(header)
    las.x, las.y, las.z = xyz.T
    las.classification = np.concatenate(labels) if labeled else np.ones(len(xyz), np.uint8)
    las.red, las.green, las.blue = (np.vstack(colors)*257).astype(np.uint16).T
    las.write(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--unlabeled', action='store_true')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new file.')
    write_city(args.output, labeled=not args.unlabeled)
