"""Sharp repeating surface detail for buildings and terrain.

The baked atlas keeps the real color. These textures add grain, roof tiles and
seams at close range. Kinds are guessed from slope and color, never measured.
"""
import numpy as np
from PIL import Image

SIZE = 1024
WALL = .65       # largest vertical normal component of a wall
PITCHED = .978   # cosine of 12 degrees
# Metres covered by one repetition.
KINDS = dict(plaster=2., roof_tiles=1.8, roof_sheet=2.4, roof_gravel=1.2, asphalt=1.5, grass=2.)
# Bay and storey in metres. One texture shows four of each, fitted to the wall.
WINDOWS = dict(windows_classic=(2.9, 3.6), windows_modern=(3.4, 3.3))


def _noise(rng, low, high, stretch=1., size=SIZE):
    """Band-limited noise that repeats at the border. Units are cycles per tile."""
    f = np.fft.fftfreq(size, 1/size)
    radius = np.hypot(f[:, None]/stretch, f[None, :])
    band = np.exp(-(radius/high)**2)*(1-np.exp(-(radius/low)**2))
    wave = np.fft.ifft2(np.fft.fft2(rng.standard_normal((size, size)))*band).real
    return wave/wave.std()


def _pebbles(rng, count):
    """Rounded stones with their own shade, from the distance to repeated random centers."""
    from scipy.spatial import cKDTree
    p = rng.random((count, 2))
    grid = (np.indices((SIZE, SIZE)).reshape(2, -1).T+.5)/SIZE
    d, near = cKDTree(p, boxsize=1.).query(grid, k=2)
    edge = np.clip((d[:, 1]-d[:, 0])*np.sqrt(count)*1.6, 0, 1)
    return np.sqrt(edge).reshape(SIZE, SIZE), rng.standard_normal(count)[near[:, 0]].reshape(SIZE, SIZE)


def _windows(kind):
    """Four bays and storeys of recessed windows with varied glass, blinds and curtains."""
    size, rng = 2*SIZE, np.random.default_rng(50+list(WINDOWS).index(kind))
    bay, storey = WINDOWS[kind]
    grain = _noise(rng, 160, 800, size=size)
    height = .0005*grain
    color = np.repeat((1+.02*grain+.03*_noise(rng, 2, 12, size=size))[..., None], 3, axis=2)
    rough = np.full((size, size), .88)
    x = (np.arange(size)+.5)/size*4*bay
    y = (np.arange(size)[::-1]+.5)/size*4*storey

    def box(left, right, low, high, *, depth=None, tone=None, shine=None):
        area = np.ix_((y > low) & (y < high), (x > left) & (x < right))
        if depth is not None:
            height[area] = depth
        if tone is not None:
            color[area] = tone
        if shine is not None:
            rough[area] = shine

    classic = kind == 'windows_classic'
    half, sill, head, frame = (.58, .85, 2.85, .07) if classic else (1.05, .95, 2.45, .05)
    white = (1.55, 1.55, 1.52) if classic else (.42, .43, .45)
    for i in range(4):
        for j in range(4):
            c, z = (i+.5)*bay, j*storey
            if classic:
                # Plain surround, a small cornice and a sill.
                box(c-half-.16, c+half+.16, z+sill, z+head+.16, depth=.035, tone=(1.18, 1.17, 1.14))
                box(c-half-.24, c+half+.24, z+head+.16, z+head+.30, depth=.10, tone=(1.22, 1.21, 1.18))
                box(c-half-.24, c+half+.24, z+head+.12, z+head+.16, tone=(.62, .61, .60))
            box(c-half-.10, c+half+.10, z+sill-.08, z+sill, depth=.07, tone=(1.2, 1.2, 1.18))
            box(c-half-.10, c+half+.10, z+sill-.13, z+sill-.08, tone=(.66, .65, .64))
            box(c-half, c+half, z+sill, z+head, depth=-.10, tone=white, shine=.45)
            if classic:
                bars = [(c-half, c, z+sill, z+2.15), (c, c+half, z+sill, z+2.15), (c-half, c+half, z+2.15, z+head)]
            else:
                bars = [(c-half, c-.25, z+sill, z+head), (c-.25, c+half, z+sill, z+head)]
            shade, blind = rng.uniform(.10, .24), rng.random()
            drop = rng.uniform(.25, .75) if blind < .3 else 0.
            for left, right, low, high in bars:
                left, right, low, high = left+frame, right-frame, low+frame, high-frame
                area = np.ix_((y > low) & (y < high), (x > left) & (x < right))
                rise = ((y[(y > low) & (y < high)]-low)/(high-low))[:, None, None]
                # Reflected sky above and a darker room below.
                color[area] = shade*np.array([.80, .95, 1.12])*(.65+.75*rise)
                height[area], rough[area] = -.125, .07
                if blind > .62:
                    fold = 1+.10*np.sin(x[(x > left) & (x < right)]*70+i)
                    inner = (.42+.25*rng.random())*fold[None, :, None]*np.array([1.03, 1., .94])
                    mask = abs(x[(x > left) & (x < right)]-c) > .55*half
                    color[area] = np.where(mask[None, :, None], inner*(.8+.2*rise), color[area])
                bottom = z+head-drop*(head-sill)
                if drop and bottom < high:
                    slat = .62+.10*np.sin(y*90)
                    rows = (y > max(low, bottom)) & (y < high)
                    color[np.ix_(rows, (x > left) & (x < right))] = slat[rows][:, None, None]
            # Shadow below the head and beside the reveal.
            for strip, dark in ((.05, .45), (.12, .75)):
                color[np.ix_((y > z+head-strip) & (y < z+head), abs(x-c) < half)] *= dark
            color[np.ix_((y > z+sill) & (y < z+head), (x > c-half) & (x < c-half+.05))] *= .6
    return color, rough, height, (4*bay/size, 4*storey/size)


def texture(kind):
    """Return color factor plus roughness as RGBA, and a normal map. Both repeat."""
    if kind in WINDOWS:
        color, rough, height, (across, up) = _windows(kind)
        return _encode(np.clip(color, 0, 2), rough, height, across, up)
    rng = np.random.default_rng(list(KINDS).index(kind))
    y, x = (np.indices((SIZE, SIZE))+.5)/SIZE
    y = 1-y  # V points up
    tint = np.zeros((SIZE, SIZE, 3))
    if kind == 'plaster':
        height = .0006*_noise(rng, 40, 220)+.0010*_noise(rng, 4, 20)
        shade = 1+.025*_noise(rng, 40, 220)+.035*_noise(rng, 1, 6)
        rough = .88+.03*_noise(rng, 10, 60)
    elif kind == 'roof_tiles':
        rows, columns = 12, 10
        row = np.floor(y*rows)
        u = x*columns+.5*(row % 2)
        across, down = u % 1-.5, 1-(y*rows) % 1  # down is 1 at the exposed lower edge
        lower = 1-.30*(1-np.sqrt(np.clip(1-(2*across)**2, 0, 1)))
        body = down < lower
        gap = np.clip((.5-abs(across))/.035, 0, 1)
        height = np.where(body, .006+.010*down, .003)*(.35+.65*gap)+.0003*_noise(rng, 30, 160)
        own = rng.standard_normal((rows, columns))[row.astype(int) % rows, np.floor(u).astype(int) % columns]
        shade = (1+.09*own)*np.where(body, 1., .55)*(.55+.45*gap)*(1+.04*_noise(rng, 4, 60))
        rough = .78+.04*_noise(rng, 8, 60)
        tint[..., 0], tint[..., 2] = .03*own, -.03*own
    elif kind == 'roof_sheet':
        across = (x*4) % 1-.5
        seam = np.exp(-(across/.018)**2)
        height = .022*seam+.0012*_noise(rng, 1, 5)
        shade = 1+.10*seam-.22*np.exp(-((abs(across)-.05)/.02)**2)+.04*_noise(rng, 2, 14)
        rough = .48+.06*_noise(rng, 2, 20)
    elif kind in ('roof_gravel', 'asphalt'):
        stones, own = _pebbles(rng, 6000 if kind == 'roof_gravel' else 16000)
        depth, contrast = (.006, .17) if kind == 'roof_gravel' else (.0018, .11)
        height = depth*stones+depth*.3*_noise(rng, 2, 8)
        shade = (.72+.33*stones)*(1+contrast*own)*(1+.05*_noise(rng, 1, 5))
        rough = .93-.04*stones
    else:
        blades = _noise(rng, 30, 260, stretch=3.)+.8*_noise(rng, 60, 300)
        height = .006*blades+.008*_noise(rng, 3, 12)
        shade = 1+.13*blades+.10*_noise(rng, 2, 14)
        rough = np.full((SIZE, SIZE), .95)
        warm = _noise(rng, 2, 10)
        tint[..., 0], tint[..., 2] = .05*warm, -.04*warm
    # A mean of one keeps the measured color of the atlas.
    color = np.clip(shade[..., None], .2, 1.9)*(1+tint)
    color = np.clip(color/color.mean(axis=(0, 1)), 0, 2)
    return _encode(color, rough, height, KINDS[kind]/SIZE, KINDS[kind]/SIZE)


def _encode(color, rough, height, across, up):
    detail = np.dstack((color/2, np.clip(rough, .05, 1)))
    # A reveal is steeper than a normal map can show. Limit the slope.
    dx = np.clip((np.roll(height, -1, 1)-np.roll(height, 1, 1))/(2*across), -1.5, 1.5)
    dy = np.clip((np.roll(height, 1, 0)-np.roll(height, -1, 0))/(2*up), -1.5, 1.5)
    normal = np.dstack((-dx, -dy, np.ones_like(dx)))
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    return tuple(Image.fromarray((np.clip(a, 0, 1)*255+.5).astype(np.uint8)) for a in (detail, normal*.5+.5))


def _directions(angle, weight):
    """Snap noisy face directions to the main ones, so that a pattern runs on across faces."""
    result = np.zeros(len(angle))
    left = np.ones(len(angle), bool)
    while left.any():
        bins = np.floor((angle[left] % (2*np.pi))/np.radians(5)).astype(int) % 72
        peak = (np.bincount(bins, weight[left]+1.e-9, 72).argmax()+.5)*np.radians(5)
        away = (angle-peak+np.pi) % (2*np.pi)-np.pi
        near = left & (abs(away) < np.radians(20))
        result[near] = peak+np.average(away[near], weights=weight[near]+1.e-9)
        left &= ~near
    return result


def _local(values, weight, xy, cell):
    """Average over small plan cells. Single noisy faces must not switch the material."""
    _, ix = np.unique(np.floor(xy/cell).astype(np.int64), axis=0, return_inverse=True)
    ix = ix.ravel()
    total = np.bincount(ix, weight+1.e-9)
    return np.column_stack([np.bincount(ix, column*(weight+1.e-9))/total for column in values.T])[ix]


def assign(vertices, faces, uv, image, kind, layout=None):
    """Return material names, one index per face, detail UVs per corner and areas in m2."""
    if kind not in ('building', 'ground', 'road'):
        return None
    corners = np.asarray(vertices, float)[faces]
    normal = np.cross(corners[:, 1]-corners[:, 0], corners[:, 2]-corners[:, 0])
    twice = np.linalg.norm(normal, axis=1)
    normal /= np.maximum(twice, 1.e-12)[:, None]
    middle = corners.mean(axis=1)
    pixels = np.asarray(image.convert('RGB'))
    at = uv[faces].mean(axis=1)*[image.width, image.height]
    x = np.clip(at[:, 0].astype(int), 0, image.width-1)
    y = np.clip((image.height-at[:, 1]).astype(int), 0, image.height-1)
    rgb = pixels[y, x].astype(float)
    names = [*KINDS, *WINDOWS]
    chosen = np.zeros(len(faces), int)
    up = np.zeros((len(faces), 3))
    right = np.zeros((len(faces), 3))
    up[:, 1] = right[:, 0] = 1
    if kind == 'road':
        chosen[:] = names.index('asphalt')
    elif kind == 'ground':
        r, g, b = _local(rgb, twice, middle[:, :2], 1.).T
        chosen[:] = np.where((g > 1.03*r) & (g > 1.06*b), names.index('grass'), names.index('asphalt'))
    else:
        wall = abs(normal[:, 2]) <= WALL
        floor = normal[:, 2] < -WALL
        roof = np.flatnonzero(~wall & ~floor)
        if len(roof):
            weight = twice[roof]
            broad = _local(normal[roof], weight, middle[roof, :2], 1.5)
            broad /= np.maximum(np.linalg.norm(broad, axis=1), 1.e-9)[:, None]
            pitched = broad[:, 2] < PITCHED
            chosen[roof] = names.index('roof_gravel')
            slope = roof[pitched]
            if len(slope):
                red = (rgb[slope, 0] > 1.2*rgb[slope, 2]) & (rgb[slope, 0] > 1.06*rgb[slope, 1])
                tiled = np.average(red, weights=twice[slope]+1.e-9) > .5
                chosen[slope] = names.index('roof_tiles' if tiled else 'roof_sheet')
                angle = _directions(np.arctan2(broad[pitched, 1], broad[pitched, 0]), twice[slope])
                # Rows of tiles follow the eave and seams run down the slope.
                level = np.hypot(broad[pitched, 0], broad[pitched, 1])
                steep = np.c_[-np.cos(angle)*broad[pitched, 2], -np.sin(angle)*broad[pitched, 2], level]
                up[slope] = steep
                right[slope] = np.c_[-np.sin(angle), np.cos(angle), np.zeros(len(angle))]
        if wall.any():
            angle = _directions(np.arctan2(normal[wall, 1], normal[wall, 0]), twice[wall])
            up[wall] = 0, 0, 1
            right[wall] = np.c_[-np.sin(angle), np.cos(angle), np.zeros(len(angle))]
    scale = np.array([*KINDS.values(), *[1.]*len(WINDOWS)])[chosen]
    detail = np.stack([(corners*axis[:, None]).sum(axis=2)/scale[:, None] for axis in (right, up)], axis=2)
    if layout and kind == 'building':
        from facade_layout import coordinates, locate
        row = locate(layout, middle, normal)
        on = row >= 0
        chosen[on] = names.index(layout['style'])
        detail[on] = coordinates(layout, row[on], corners[on])
    # Whole repetitions cancel out. Smaller numbers keep float32 precise.
    used, slots = np.unique(chosen, return_inverse=True)
    detail -= np.floor(detail.reshape(-1, 2).mean(axis=0))
    area = np.bincount(slots.ravel(), twice/2)
    return ([names[i] for i in used], slots.ravel().astype(np.uint8), detail.astype(np.float32),
            {names[i]: round(float(a), 1) for i, a in zip(used, area)})
