"""Small local neural depth filter for measured wall charts. No external weights."""
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=1)
def train_filter():
    """Train once per mesh process on simulated noisy sloped planes and step edges.

    Learn the correction to the centre return from eight relative depths.
    An odd network (tanh without biases) preserves constant planes exactly
    and treats projections and recesses symmetrically.
    """
    rng = np.random.default_rng(815)
    offsets = np.array([(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j], np.float32)
    weights = [rng.normal(0, .35, (8, 24)).astype(np.float32), rng.normal(0, .1, (24, 1)).astype(np.float32)]
    first = [np.zeros_like(w) for w in weights]
    second = [np.zeros_like(w) for w in weights]
    batch = 256
    for step in range(1, 401):
        # Distances in units of 5 cm. Randomize edge position, orientation
        # and depth independently of the noise on the central measurement.
        slope = rng.normal(0, .24, (batch, 2)) @ offsets.T
        angle = rng.uniform(-np.pi, np.pi, (batch, 1))
        side = np.hstack((np.cos(angle), np.sin(angle))) @ offsets.T > rng.uniform(.05, 2., (batch, 1))
        depth = slope + side*rng.uniform(-12., 12., (batch, 1))
        noise = rng.normal(size=(batch, 9))*rng.uniform(.06, .8, (batch, 1))
        inputs = np.clip(depth+noise[:, 1:]-noise[:, :1], -3, 3).astype(np.float32)
        target = -noise[:, :1].astype(np.float32)
        hidden = np.tanh(inputs @ weights[0])
        error = (hidden @ weights[1]-target)/batch
        gradients = [inputs.T @ ((error @ weights[1].T)*(1-hidden**2)), hidden.T @ error]
        # Adam on a fresh mini-batch. Keep the seed and training budget fixed.
        for w, m, v, g in zip(weights, first, second, gradients):
            m[:] = .9*m + .1*g
            v[:] = .999*v + .001*g*g
            w -= .012 * (m/(1-.9**step)) / (np.sqrt(v/(1-.999**step))+1.e-8)
    return weights


class FacadeFilter:
    """Refine only well-sampled regions. Never create or displace missing samples."""
    def __init__(self):
        self.samples = 0

    def apply(self, depth):
        if min(depth.shape) < 3:
            return depth
        view = np.lib.stride_tricks.sliding_window_view(depth, (3, 3))
        result = depth.copy()
        stride = max(1, 32000//view.shape[1])
        for start in range(0, len(view), stride):
            patches = view[start:start+stride]
            center = patches[:, :, 1, 1]
            neighbors = patches.reshape(*center.shape, 9)[:, :, [0, 1, 2, 3, 5, 6, 7, 8]]
            delta = neighbors-center[:, :, None]
            keep = np.isfinite(delta).all(axis=2) & ((abs(delta) < .10).sum(axis=2) >= 5)
            if not keep.any():
                continue
            w1, w2 = train_filter()
            features = np.clip(delta[keep]/.05, -3, 3).astype(np.float32)
            correction = np.tanh(features @ w1) @ w2
            result[start+1:start+1+len(center), 1:-1][keep] += .05*np.clip(correction[:, 0], -1, 1)
            self.samples += int(keep.sum())
        return result
