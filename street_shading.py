"""Grayscale fallbacks for ROS intensity. No camera RGB is processed here."""
import numpy as np
from scipy.spatial import cKDTree


class IntensityRange:
    """One bounded histogram for the drive, including float PointCloud2 data."""

    def __init__(self):
        self.bins = np.zeros(65536, np.int64)

    def update(self, colors, valid):
        # Samples arrive normalized by the raw maximum. A square-root scale
        # keeps resolution when a few retroreflectors dominate that maximum.
        index = np.rint(65535*np.sqrt(colors[valid.astype(bool), 0])).astype(np.int32)
        self.bins += np.bincount(index, minlength=len(self.bins))

    def levels(self):
        cumulative = self.bins.cumsum()
        positions = cumulative[-1]*np.array([.1, .5, .9])
        return (np.searchsorted(cumulative, positions)/65535.)**2


def filtered_intensity(points, colors, valid, levels):
    """Reject isolated flashes before averaging. Keep recesses separate in 3D."""
    use = valid.astype(bool)
    if not use.any():
        return colors
    low, middle, high = levels
    scale = max(high-low, .65*middle, 1.e-8)
    xyz = points[use]
    tree = cKDTree(xyz)
    values = colors[use, 0]
    gray = np.empty_like(values)
    for start in range(0, len(xyz), 8192):
        block = slice(start, start+8192)
        dist, ix = tree.query(xyz[block], k=min(64, len(xyz)))
        dist, ix = dist.reshape(len(ix), -1), ix.reshape(len(ix), -1)
        nearby = dist < .36
        samples = values[ix]
        median = np.nanmedian(np.where(nearby, samples, np.nan), axis=1)
        clipped = np.clip(samples-median[:, None], -.33*scale, .33*scale)
        weights = nearby*np.exp(-(dist/.22)**2)
        intensity = median + (clipped*weights).sum(axis=1)/weights.sum(axis=1)
        # Sparse, uncorroborated hits fade to the drive's midtone.
        trust = np.minimum(1., (nearby.sum(axis=1)-1)/8.)
        gray[block] = .57 + .31*trust*np.tanh(1.7*(intensity-middle)/scale)
    result = colors.copy()
    result[use] = gray[:, None]
    return result
