"""Small, reproducible local classifiers for outdoor LAS scenes.

Train on procedurally sampled point clouds, including partial views and clutter.
Scores are model preferences, not calibrated probabilities of survey accuracy.
"""
from functools import lru_cache

import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree

from campus_core import cpu_threads

KINDS = ('unknown', 'building', 'tree', 'shrub', 'vehicle', 'pole', 'street_lamp', 'sign', 'fence')
LAYERS = ('unknown', 'ground', 'structure', 'vegetation', 'street_object')
MODEL = 'LASer synthetic neighborhood and instance MLP v2'


class Classifier:
    """One hidden layer, Adam and softmax cross-entropy, trained once per stage."""

    def __init__(self, x, labels):
        rng = np.random.default_rng(1287)
        self.mean = x.mean(axis=0)
        self.scale = np.maximum(.001, x.std(axis=0))
        x = ((x-self.mean)/self.scale).astype(np.float32)
        y = np.eye(max(labels)+1, dtype=np.float32)[labels]
        weights = [rng.normal(0, .28, (x.shape[1], 48)), np.zeros(48),
                   rng.normal(0, .18, (48, y.shape[1])), np.zeros(y.shape[1])]
        self.params = [w.astype(np.float32) for w in weights]
        m, v = [[np.zeros_like(w) for w in self.params] for _ in range(2)]
        a, b, c, d = self.params
        for step in range(1, 801):
            ix = rng.integers(len(x), size=128)
            h = np.tanh(x[ix] @ a + b)
            delta = (_softmax(h @ c + d)-y[ix])/len(ix)
            grad = (delta @ c.T)*(1-h*h)
            gradients = (x[ix].T @ grad, grad.sum(0), h.T @ delta, delta.sum(0))
            for w, g, first, second in zip(self.params, gradients, m, v):
                first *= .9
                first += .1*g
                second *= .999
                second += .001*g*g
                w -= .006*(first/(1-.9**step))/(np.sqrt(second/(1-.999**step))+1.e-7)

    def predict(self, x):
        a, b, c, d = self.params
        scaled = np.clip((x-self.mean)/self.scale, -5., 5.).astype(np.float32)
        return _softmax(np.tanh(scaled @ a + b) @ c + d)


def _softmax(scores):
    exp = np.exp(scores-scores.max(axis=-1, keepdims=True))
    return exp/exp.sum(axis=-1, keepdims=True)


def _training_shape(kind, rng, n):
    """Sample returns in metres above local grade. Vary density and viewing angle."""
    rand = rng.uniform
    x, y, z = rand(-.5, .5, (3, n))
    z += .5
    angle = rand(-np.pi, np.pi, n)
    if kind in ('building', 'vehicle'):
        if kind == 'building':
            length, width, height = rand(3, 34), rand(2.6, 18), rand(2.4, 23)
            roof = z > rand(0., .86)
        else:
            length, width, height = rand(3, 5.7), rand(1.45, 2.4), rand(1.15, 2.05)
            roof = z > rand(.25, .75)
        end = (~roof) & (rand(size=n) < .35)
        side = ~roof & ~end
        x[end] = np.sign(x[end])*.5
        y[side] = np.sign(y[side])*.5
        z[~roof] = rand(.0, 1., (~roof).sum())
        z[roof] = 1.-rand(0, .38)*abs(x[roof])
        x, y, z = x*length, y*width, z*height
        if kind == 'vehicle':
            z += rand(.06, .25)
    elif kind in ('tree', 'shrub'):
        high = kind == 'tree'
        height = rand(3.2, 20.) if high else rand(.55, 2.5)
        radius = rand(.14, .48)*height if high else rand(.45, 1.8)
        bottom = rand(.18, .64) if high else rand(0., .22)
        stem = z < (rand(0, .22) if high else 0)
        z[stem] = rand(0, bottom, stem.sum())
        z[~stem] = rand(bottom, 1., (~stem).sum())
        profile = np.sqrt(np.clip(1.-((2*z-bottom-1)/(1-bottom))**2, 0, 1))
        r = np.where(stem, .12, radius*profile*np.sqrt(rand(.02, 1, n)))
        x, y, z = r*np.sin(angle), r*np.cos(angle)*rand(.55, 1.1), z*height
    elif kind in ('pole', 'street_lamp', 'sign'):
        r = rand(.035, .16)
        x, y = r*np.sin(angle), r*np.cos(angle)
        height = rand(2., 12.)
        if kind != 'pole':
            head = rng.random(n) < rand(.12, .5)
            sign = kind == 'sign'
            height = rand(1.8, 3.6) if sign else rand(4., 11.)
            z[head] = rand(.72 if sign else .91, 1, head.sum())
            x[head] = rand(-.5, .5, head.sum())*rand(.55, 1.4)
            if sign:
                y[head] = 0.
            else:
                x[head] += rand(0., 1.)
                y[head] *= 2.
        z *= height
    elif kind == 'fence':
        x, y, z = x*rand(2., 18.), y*rand(.04, .35), z*rand(.8, 2.8)
    elif kind == 'ground':
        x, y = x*rand(3., 12.), y*rand(3., 12.)
        z *= 0.
    else:
        # Detached scraps, cables, irregular clumps and ambiguous short objects.
        x, y, z = x*rand(.1, 4.), y*rand(.05, 2.8), z*rand(.15, 2.7)+rand(.1, 7.)
    return np.column_stack((x, y, z))+rng.normal(0., rand(.004, .052), (n, 3))


def shape_features(xyz, grade):
    """Rotation and translation invariant, including roof-only and canopy-only views."""
    xy = xyz[:, :2].astype(float)
    uv = (xy-xy.mean(0)) @ np.linalg.eigh(np.cov(xy.T))[1]
    z = xyz[:, 2]-grade
    low, high = np.percentile(z, [1, 99])
    width, length = np.sort(np.ptp(np.percentile(uv, [1, 99], axis=0), axis=0))
    scale = max(high, .1)
    features = [np.log1p(length), np.log1p(width), np.log1p(scale), low/scale, width/max(.01, length)]
    for mask in (z < .5*scale, (z >= .5*scale) & (z < .82*scale), z >= .82*scale):
        span = np.ptp(uv[mask], axis=0) if mask.sum() >= 4 else np.zeros(2)
        features.extend([mask.mean(), *np.log1p(np.sort(span))])
    # A heavily sampled wall with few roof returns has a similar height
    # histogram to a crown. Discriminate them by local surface scatter.
    sample = xyz[np.linspace(0, len(xyz)-1, min(len(xyz), 640), dtype=int)]
    near = cKDTree(sample).query(sample[::5], k=min(len(sample), 12))[1]
    patch = sample[near].astype(float)
    patch -= patch.mean(axis=1, keepdims=True)
    eig = np.linalg.eigvalsh(patch.transpose(0, 2, 1) @ patch)
    scatter = np.sqrt(np.maximum(0., eig[:, 0])/np.maximum(1.e-7, eig[:, 2]))
    features.extend(np.percentile(scatter, [25, 50, 75]))
    return np.array(features)


def patch_features(xyz, height, neighbors):
    """Local linearity, planarity, scatter, normal and vertical extent at two scales."""
    features = [np.log1p(np.maximum(height, 0.)), np.clip(height, -.3, .3)]
    for k in (min(12, neighbors.shape[1]), neighbors.shape[1]):
        patch = xyz[neighbors[:, :k]].astype(float)
        patch -= patch.mean(axis=1, keepdims=True)
        values, axes = np.linalg.eigh(patch.transpose(0, 2, 1) @ patch/k)
        extent = np.sqrt(np.maximum(values, 0.))
        relative = extent[:, :2]/np.maximum(.001, extent[:, 2:])
        features.extend([*relative.T, np.log1p(extent[:, 0]), abs(axes[:, 2, 0]),
                         abs(axes[:, 2, 2]), np.log1p(np.ptp(patch[:, :, 2], axis=1))])
    return np.column_stack(features)


@lru_cache(maxsize=1)
def patch_model():
    rng = np.random.default_rng(420)
    x, y = [], []
    for kind, label in [('ground', 1), ('building', 2), ('tree', 3), ('shrub', 3),
                        ('pole', 4), ('sign', 4), ('street_lamp', 4), ('vehicle', 4),
                        ('fence', 4), ('unknown', 0)]:
        for _ in range(25 if label != 2 else 75):
            p = _training_shape(kind, rng, rng.integers(300, 1800))
            ix = rng.integers(len(p), size=48)
            neighbors = cKDTree(p).query(p[ix], k=40)[1]
            x.append(patch_features(p, p[ix, 2], neighbors))
            y.extend([label]*len(ix))
    # Dense facade and roof neighborhoods at several scan resolutions.
    for _ in range(90):
        radius = rng.uniform(.14, .9)
        p = rng.uniform(-radius, radius, size=(240, 3))
        p[:, 1] = rng.normal(0., rng.uniform(.003, .03), len(p))
        if rng.random() < .5:
            p[:, 1] += (p[:, 0] > .1)*rng.uniform(.08, .35)
        if rng.random() < .35:
            p = p[:, [0, 2, 1]]
            p[:, 2] += rng.uniform(-.6, .6)*p[:, 0]
        p[:, 2] += rng.uniform(1.8, 18.)
        ix = np.arange(48)
        neighbors = cKDTree(p).query(p[ix], k=40)[1]
        x.append(patch_features(p, p[ix, 2], neighbors))
        y.extend([2]*len(ix))
    return Classifier(np.vstack(x), y)


@lru_cache(maxsize=2)
def instance_model(*, extended=True):
    rng = np.random.default_rng(760)
    samples, labels = [], []
    for index, kind in enumerate(KINDS):
        for _ in range(165):
            p = _training_shape(kind, rng, rng.integers(80, 650))
            samples.append(shape_features(p, rng.normal(0, .065)))
            labels.append(index)
    if not extended:
        return Classifier(np.array(samples), labels)
    # Include longer vehicles, narrow two-wheelers, low posts and campus
    # buildings outside the dimensions of the original house/car examples.
    for kind, extent, count in [
            ('vehicle', (12., 2.55, 3.2), 80), ('vehicle', (6., 2., 2.4), 50),
            ('vehicle', (2.1, .74, 1.25), 80), ('pole', (.22, .22, 1.1), 35),
            ('building', (79., 38., 22.), 85)]:
        for _ in range(count):
            p = _training_shape(kind, rng, rng.integers(100, 550))
            p -= p.min(0)
            p *= np.array(extent)*rng.uniform(.8, 1.2, 3)/np.maximum(.01, np.ptp(p, axis=0))
            samples.append(shape_features(p, rng.normal(-.11, .05)))
            labels.append(KINDS.index(kind))
    return Classifier(np.array(samples), labels)


def _grade(xyz, known):
    """Fit the low envelope, rejecting isolated high patches even if labelled ground."""
    cells = np.floor((xyz[:, :2]-xyz[:, :2].min(0))/.6).astype(int)
    low = np.full(cells.max(0)+1, np.inf)
    np.minimum.at(low, tuple(cells.T), xyz[:, 2])
    if known.sum() >= 20:
        supplied = np.full_like(low, np.inf)
        np.minimum.at(supplied, tuple(cells[known].T), xyz[known, 2])
        low = supplied
    low = low[tuple(nd.distance_transform_edt(~np.isfinite(low), return_distances=False, return_indices=True))]
    ground = nd.median_filter(low, 3)
    for size in (5, 15, 35, 65):
        opened = nd.grey_opening(ground, size)
        ground = np.where(ground-opened > .30+.035*size, opened, ground)
    return ground[tuple(cells.T)]


def classify(xyz, codes, grade_index=None, aerial=None):
    """Separate semantic layers. LAS labels are evidence, never automatic admission.

    aerial holds optional class probabilities of the pretrained network for each point.
    """
    from instances import classify_drone
    if len(xyz) < 40:
        return np.zeros(len(xyz), np.uint8), np.empty((0, 2), np.int32)
    compatible = np.isin(codes, [0, 1, 2, 3, 4, 5, 6, 11, 15])
    known = np.isin(codes, [2, 11])
    grade = _grade(xyz, known)
    reference = None
    if grade_index is not None and known.sum() < 20:
        adjusted = grade_index.correct(xyz, grade)
        if adjusted is not grade:
            grade = reference = adjusted
    height = xyz[:, 2]-grade
    model = patch_model()
    scores = np.zeros((len(xyz), len(LAYERS)), np.float32)
    flat = np.zeros(len(xyz), bool)
    scatter = np.zeros(len(xyz), np.float32)
    tree = cKDTree(xyz)
    for start in range(0, len(xyz), 16000):
        block = slice(start, start+16000)
        ix = tree.query(xyz[block], k=40, workers=cpu_threads())[1]
        features = patch_features(xyz, height[block], ix)
        scores[block] = model.predict(features)
        scatter[block] = features[:, 8]
        flat[block] = (features[:, 5] > .65) & (features[:, 2] < .24)
    # Consensus on the road suppresses the low courses of walls and isolated mislabels.
    surface = (abs(height) < .24) & (known | ((scores[:, 1] > .55) & (codes <= 1)))
    prior = surface.astype(np.uint8)
    hints, links = classify_drone(xyz, prior, street=False, reference=reference)
    layer = np.zeros(len(xyz), np.uint8)
    layer[surface] = 1
    above = compatible & ~surface & (height > .12)
    # Anchor planar neighborhoods to coherent aerial patches. A mislabeled
    # row of windows can return to a roof without swallowing an adjacent crown.
    roof = above & ((hints == 2) | (codes == 6)) & (scores[:, 3] < .8)
    solid = above & (scores[:, 2] > .65)
    anchors = roof & (solid | (codes == 6))
    if anchors.any():
        near = cKDTree(xyz[anchors, :2]).query(xyz[:, :2], workers=cpu_threads())[0]
        roof |= (near < .55) & above & (scores[:, 3] < .85)
        roof |= (near < 1.8) & solid
    layer[above] = 4
    layer[above & ((scores[:, 3] > .5) | np.isin(codes, [3, 4, 5]))] = 3
    layer[roof] = 2
    # A crown can have a smooth upper envelope. Look through it at the
    # distribution of vertical returns instead of trusting the outline.
    foliage = above & (scatter > .34) & ((scores[:, 3] > .20) | np.isin(codes, [3, 4, 5]))
    layer[above & (layer == 4) & (scores[:, 0] > .85)] = 0
    if len(links):
        a, b = links.T
        accepted = above[a] & (layer[b] == 2)
        links = links[accepted]
        layer[links[:, 0]] = 2
    # Use canopy/structure consensus in small columns to avoid splitting a
    # single stem into many parts. Unknown points are never pooled for export.
    cells = np.floor(xyz[:, :2]/.42).astype(np.int64)
    _, group = np.unique(cells[:, 0]*(np.ptp(cells[:, 1])+1)+cells[:, 1], return_inverse=True)
    count = np.bincount(group, above)
    for label in (3, 2):
        votes = np.bincount(group, layer == label)
        choose = above & (votes[group] > .45*count[group]) & (layer != 2)
        layer[choose] = label
    canopy = _canopy_consensus(xyz, above, foliage, scores, scatter)
    layer[canopy] = 3
    # Keep a rough bush from becoming two objects in different layers.
    leaves = (layer == 3) & (scatter > .19)
    if leaves.any():
        uncertain = np.flatnonzero((layer == 4) & (scatter > .21))
        d = cKDTree(xyz[leaves]).query(xyz[uncertain], k=[4], distance_upper_bound=.36)[0]
        layer[uncertain[d[:, 0] < .36]] = 3
    if len(links):
        links = links[np.all(layer[links] == 2, axis=1)]
    # A projecting bay can have an air gap between its XY footprint and
    # the main roof. Link only lower returns to a nearby measured roof plane.
    tops = np.flatnonzero((layer == 2) & flat & (height > 2.))
    sides = np.flatnonzero((layer == 2) & ~flat)
    if len(tops) and len(sides):
        d, j = cKDTree(xyz[tops, :2]).query(xyz[sides, :2])
        targets = tops[j]
        use = (d > .26) & (d < 1.65) & (xyz[sides, 2]+.32 < xyz[targets, 2])
        links = np.vstack((links, np.c_[sides[use], targets[use]])).astype(np.int32)
    from city_roofs import attach_walls
    stacked = attach_walls(xyz, height, layer, flat, scatter, above)
    if len(stacked):
        links = np.vstack((links, stacked))
    if aerial is not None:
        from aerial_ai import fuse
        layer = fuse(layer, codes, aerial, height)
        links = links[np.all(layer[links] == 2, axis=1)]
    return layer, links


def roof_groups(points, ground, voxel):
    """Split thin bridges between houses, then resolve distinct roof islands."""
    from buildings import _roof_samples, _roof_triangles
    from city_quality import components

    whole = [np.arange(len(points))]
    if len(points) < 150:
        return whole
    step = max(.5, np.ptp(points[:, :2], axis=0).max()/1200)
    cells = np.floor((points[:, :2]-points[:, :2].min(0))/step).astype(int)+3
    mask = np.zeros(cells.max(0)+4, bool)
    mask[tuple(cells.T)] = True
    core = nd.binary_opening(nd.binary_closing(mask), np.ones((4, 4)))
    region, _ = nd.label(core)
    retain = np.flatnonzero(np.bincount(region.ravel())*step**2 >= 8.)
    core &= np.isin(region, retain)
    if core.any() and np.unique(region[core]).size > 1:
        where = cKDTree(np.argwhere(core)).query(cells)[1]
        _, labels = np.unique(region[core][where], return_inverse=True)
        whole = np.split(labels.argsort(), np.cumsum(np.bincount(labels))[:-1])
    groups = []
    for ids in whole:
        roof = _roof_samples(points[ids], voxel, True, dense=True)
        result = None if roof is None else _roof_triangles(roof, voxel, guided=True, ground=ground)
        if result is None or result[2]['roof_sections'] == 1:
            groups.append(ids)
            continue
        faces = result[0]
        _, pieces = components(faces)
        # Associate a bay or facade with the closest roof in XY. Use the
        # exact return indices to preserve color and object ownership.
        centers = roof[faces, :2].mean(axis=1)
        owner = pieces[cKDTree(centers).query(points[ids, :2])[1]]
        groups.extend(np.split(ids[owner.argsort()], np.cumsum(np.bincount(owner))[:-1]))
    return groups


def _canopy_consensus(xyz, above, foliage, scores, scatter):
    """Treat a crown and the stem below it as one layer when neighbors agree."""
    cells = np.floor((xyz[:, :2]-xyz[:, :2].min(0))/.38).astype(int)
    shape = cells.max(0)+1
    canopy = np.zeros(shape, bool)
    votes = foliage | (above & (scores[:, 3] > .32) & (scatter > .27))
    canopy[tuple(cells[votes].T)] = True
    # An isolated lamp head or a few rough masonry returns are insufficient.
    # Require support in both horizontal directions. A stack of projecting
    # stone sills can be long and rough but is typically only one cell deep.
    core = nd.uniform_filter(canopy.astype(float), 5, mode='constant') >= .52
    core &= nd.minimum_filter(nd.maximum_filter(canopy, 2), 5)
    nearby = nd.binary_dilation(core, iterations=2)
    return above & nearby[tuple(cells.T)] & ((scatter > .23) | (scores[:, 3] > .2))


def road_mask(xyz, codes, colors, valid, ground):
    """Honor road class 11. Infer only long, neutral paved strips with RGB evidence."""
    road = ground & (codes == 11)
    if road.any() or not valid.any():
        return road
    ids = np.flatnonzero(ground & valid.astype(bool))
    if len(ids) < 100:
        return road
    rgb = colors[ids]
    neutral = (np.ptp(rgb, axis=1) < .07) & (rgb.mean(axis=1) < .66)
    if neutral.mean() > .83 or neutral.sum() < 100:
        return road
    cells = np.floor((xyz[ids, :2]-xyz[ids, :2].min(0))/.45).astype(int)
    area = np.zeros(cells.max(0)+1, bool)
    area[tuple(cells[neutral].T)] = True
    regions, count = nd.label(nd.binary_opening(area, np.ones((3, 3))))
    for group in range(1, count+1):
        region = np.argwhere(regions == group)*.45
        if len(region) < 90:
            continue
        uv = region @ np.linalg.eigh(np.cov(region.T))[1]
        width, length = np.sort(np.ptp(uv, axis=0)+.45)
        if 2.5 <= width <= 12. and length > 2.6*width and len(region)*.45**2 > .63*width*length:
            road[ids[regions[tuple(cells.T)] == group]] = True
    return road
