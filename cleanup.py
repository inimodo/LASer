"""Conservative object-level cleanup in metric scan coordinates."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from campus_core import cpu_threads


def keep_returns(xyz, ground, label, voxel):
    """Split XY groups in 3D before meshing so airborne scraps cannot seed a surface."""
    if len(xyz) < 30:
        return np.ones(len(xyz), bool)
    # Use small occupied cells, not a dense all-pairs graph of the returns.
    step = max(.30, 2*voxel)
    cells, inv = np.unique(np.floor(xyz/step).astype(np.int32), axis=0, return_inverse=True)
    pair = cKDTree(cells).query_pairs(1.75, output_type='ndarray')
    graph = coo_matrix((np.ones(len(pair), np.uint8), pair.T), shape=(len(cells),)*2)
    n, groups = connected_components(graph, directed=False)
    ids = groups[inv.ravel()]
    count = np.bincount(ids)
    lo, hi = np.full((n, 3), np.inf), np.full((n, 3), -np.inf)
    np.minimum.at(lo, ids, xyz)
    np.maximum.at(hi, ids, xyz)
    span = hi-lo
    # Avoid erasing whole roof sections, long ledges and tree crowns when
    # a gap separates them from the rest of the observations.
    tiny = (span.max(axis=1) < .85) & (count < min(80, .025*len(xyz)))
    if label == 2:
        tiny &= count < 12  # small measured window ledges may be disconnected
    tiny &= count < count.max()
    if label in (3, 4) and len(ground) >= 8:
        # A compact floating group can have hundreds of samples. Require
        # nearby measured ground, and exclude larger branches and overhead lines.
        small = (span.max(axis=1) < 1.65) & (span[:, 2] < .95)
        candidates = np.flatnonzero(small & (count >= 30))
        if len(candidates):
            dist, ix = cKDTree(ground[:, :2]).query((lo[candidates, :2]+hi[candidates, :2])/2, k=8)
            z = ground[ix, 2]
            airborne = (dist[:, -1] < 2.) & (np.ptp(z, axis=1) < .6)
            airborne &= lo[candidates, 2]-np.median(z, axis=1) > 1.4
            tiny[candidates[airborne]] = True
    return ~tiny[ids]


def stabilize_roof(roof, voxel):
    """Fit overlapping local planes, retaining discontinuities and supported ridges."""
    tree = cKDTree(roof[:, :2])
    z = roof[:, 2].copy()
    for start in range(0, len(roof), 10000):
        block = slice(start, start+10000)
        q = roof[block]
        d, ix = tree.query(q[:, :2], k=min(len(roof), 24), workers=cpu_threads())
        delta = roof[ix]-q[:, None]
        xy = delta[:, :, :2]
        dz = delta[:, :, 2]
        radius = np.clip(5*voxel, .55, 1.)
        support = (d < radius) & (abs(dz) < .13+.85*d)
        design = np.concatenate((xy, np.ones_like(dz[:, :, None])), axis=2)
        weights = support.astype(float)
        for _ in range(2):
            wt = design.transpose(0, 2, 1)*weights[:, None]
            matrix = wt @ design + np.eye(3)*1.e-7
            fit = np.linalg.solve(matrix, wt @ dz[:, :, None])
            residual = abs(dz-(design @ fit)[:, :, 0])
            weights = support*(residual < .095)
        # Reject poorly supported fits, steep walls and shifts over 8 cm.
        shift = fit[:, 2, 0]
        safe = ((weights.sum(axis=1) >= 6) & (weights.sum(axis=1) >= .8*support.sum(axis=1))
                & (abs(shift) <= .08) & (np.linalg.norm(fit[:, :2, 0], axis=1) < 1.25))
        z[block] += np.where(safe, shift, 0.)
    roof[:, 2] = z
