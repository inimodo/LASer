"""Per-instance radial basis function networks for metric surface reconstruction.

Hidden units are compact radial kernels on two grids. Fit output weights from
each scan by normalized gradient descent, then evaluate at new mesh positions.
Only occupied units are stored, even for long, sparse facades.
"""
import numpy as np
from scipy.sparse import csr_matrix


def _features(xy, spacing):
    uv = xy/spacing
    # A radius of sqrt(2) needs at most 3x3 nearest centers.
    center = np.rint(uv).astype(np.int64)
    offsets = np.array([(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)])
    delta = (uv-center)[:, None]-offsets
    kernel = np.maximum(0., 1.-.5*(delta**2).sum(axis=2))**3
    kernel /= kernel.sum(axis=1, keepdims=True)
    width = np.ptp(center[:, 1])+5
    keys = (center[:, 0]*width+center[:, 1])[:, None]+offsets[:, 0]*width+offsets[:, 1]
    units, group = np.unique(keys.ravel(), return_inverse=True)
    matrix = csr_matrix((kernel.ravel(), group, np.arange(0, keys.size+1, 9)), shape=(len(uv), len(units)))
    matrix.eliminate_zeros()
    return matrix


class SurfaceField:
    def __init__(self):
        self.units = self.observations = 0

    def fit(self, xy, values, query, spacing):
        """Coarse fit plus a residual network. Do not extrapolate fine relief across voids."""
        values = np.asarray(values, float)
        base = np.median(values)
        target = values-base
        result = np.full(len(query), base)
        self.observations += len(values)
        samples = np.vstack((xy, query))
        for size in (3*spacing, spacing):
            matrix = _features(samples, size)
            train, predict = matrix[:len(xy)], matrix[len(xy):]
            support = np.asarray(train.sum(axis=0)).ravel()
            active = support > .001
            self.units += int(active.sum())
            weights = np.zeros_like(support)
            for _ in range(7):
                residual = target-train @ weights
                weights += (train.T @ residual)/np.maximum(.05, support)
            target -= train @ weights
            strength = predict @ active.astype(float)
            result += (predict @ weights)/np.maximum(.35, strength)
            del matrix, train, predict
        return result

    def relief(self, samples, query, profile, spacing):
        valid = np.isfinite(profile)
        if not valid.any():
            return profile
        # The visible-layer consensus chooses which wall to learn where
        # multiple surfaces share a ray. Preserve discontinuities at reveals.
        from scipy.spatial import cKDTree
        dist, ix = cKDTree(query[valid]).query(samples[:, :2])
        use = (dist < 2*spacing) & (abs(samples[:, 2]-profile[valid][ix]) < .10)
        if use.sum() < 8:
            return profile
        fit = self.fit(samples[use, :2], samples[use, 2], query[valid], spacing)
        profile[valid] += .8*np.clip(fit-profile[valid], -.035, .035)
        return profile
