"""Follow every City candidate from point labels to its acceptance or rejection.

Trace IDs name a place in the survey, not a processing order. The letter gives the
point layer and the numbers the whole-metre survey X and Y of the candidate's center.
"""
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as nd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from campus_core import tile_indices
from instances import tile_path

CELL = .5
GROUND_REACH = 1.
MIN_LOST_M2 = 20.
MIN_STRUCTURE_M2 = 5.  # smaller scraps cannot be a missing building section
PANELS = 12
SHEET = 'rejections.png'
LETTERS = {2: 'S', 3: 'V', 4: 'P', 'lost': 'L', 'overhead': 'O', 'ground': 'G', 'road': 'R'}
LAYERS = ('unknown', 'ground', 'structure', 'vegetation', 'street object')
COLORS = ('#7d8a94', '#3c505c', '#f3aa56', '#57c286', '#be92ed')
NEAR, FAR = '#4fe3ff', '#ff4d5e'


class TraceIds:
    """Repeatable for the same scan and settings. Neighbors in one metre get a suffix."""

    def __init__(self, origin):
        self.origin = np.asarray(origin, float)[:2]
        self.used = Counter()

    def __call__(self, layer, xyz):
        x, y = np.floor(np.median(xyz[:, :2], axis=0)+self.origin).astype(int)
        name = f'{LETTERS[layer]}{x}_{y}'
        self.used[name] += 1
        return name if self.used[name] == 1 else f'{name}-{self.used[name]}'


def footprint(xyz, ground):
    """Occupied plan cells, with 1 for an outline near ground returns and 2 for one without."""
    cells = np.unique(np.floor(xyz[:, :2]/CELL).astype(np.int64), axis=0)
    offset = cells.min(0)-2
    mask = np.zeros(cells.max(0)-offset+3, bool)
    mask[tuple((cells-offset).T)] = True
    mask = nd.binary_closing(mask)
    edge = mask & ~nd.binary_erosion(mask)
    state = mask.astype(np.int32)-1
    outline = np.argwhere(edge)+offset
    centers = (outline+.5)*CELL
    lo, hi = centers.min(0)-GROUND_REACH, centers.max(0)+GROUND_REACH
    near = ground[((ground[:, :2] >= lo) & (ground[:, :2] <= hi)).all(axis=1), :2]
    grounded = np.zeros(len(outline), bool)
    if len(near):
        grounded = cKDTree(near).query(centers, distance_upper_bound=GROUND_REACH)[0] < GROUND_REACH
    state[edge] = np.where(grounded, 1, 2)
    where = np.argwhere(mask)
    fields = dict(footprint_m2=round(float(len(where)*CELL**2), 1),
                  outline_near_ground=round(float(grounded.mean()), 3))
    return np.c_[where+offset, state[mask]].astype(np.int32), fields


def describe_candidate(trace_id, layer, tiles, xyz, ground):
    """JSON fields that stay with a candidate, and its plan cells for the overlay."""
    cells, fields = footprint(xyz, ground)
    return dict(trace_id=trace_id, point_layer=LAYERS[layer], center_xyz=np.median(xyz, axis=0).astype(float).round(2).tolist(),
                samples=len(xyz), source_tiles=[list(map(int, t)) for t in tiles], **fields), cells


def lost_buildings(folder, keys, tile_size, ids):
    """Find supplied class 6 areas that never became structure candidates."""
    found = []
    for key in keys:
        with np.load(tile_path(folder, key)) as tile:
            if 'codes' not in tile:
                return
            xyz, labels, codes = tile['xyz'], tile['labels'], tile['codes']
        use = (codes == 6) & np.all(tile_indices(xyz, tile_size) == key, axis=1)
        if not use.any():
            continue
        cells, ix = np.unique(np.floor(xyz[use, :2]/CELL).astype(np.int64), axis=0, return_inverse=True)
        votes = np.zeros((len(cells), len(LAYERS)), np.int64)
        np.add.at(votes, (ix.ravel(), labels[use]), 1)
        lost = votes[:, 2] < .5*votes.sum(axis=1)
        z = np.bincount(ix.ravel(), xyz[use, 2])/votes.sum(axis=1)
        found.append(np.c_[cells, z, votes][lost])
    rows = np.vstack(found) if found else np.empty((0, 8))
    if not len(rows):
        return
    # A relabelled facade is a narrow strip. Keep cells with a filled neighborhood.
    pairs = cKDTree(rows[:, :2]).query_pairs(1.5, output_type='ndarray')
    core = np.bincount(pairs.ravel(), minlength=len(rows)) >= 5
    pairs = pairs[core[pairs].all(axis=1)]
    graph = coo_matrix((np.ones(len(pairs), bool), pairs.T), shape=(len(rows),)*2)
    group = connected_components(graph, directed=False)[1]
    area = np.bincount(group[core], minlength=group.max()+1)*CELL**2
    for i in np.flatnonzero(area >= MIN_LOST_M2):
        part = rows[core & (group == i)]
        xyz = np.c_[(part[:, :2]+.5)*CELL, part[:, 2]]
        votes = part[:, 3:].sum(axis=0)
        votes[2] = 0
        label = LAYERS[votes.argmax()]
        tiles = np.unique(tile_indices(xyz, tile_size), axis=0)
        yield ids('lost', xyz), tiles, xyz, f'LAS building returns labelled {label}', int(part[:, 3:].sum())


def _structural(entry):
    building = (entry.get('point_layer') == 'structure' or entry['trace_id'][0] == 'L'
                or entry.get('class') == 'building')
    return building and entry['footprint_m2'] >= MIN_STRUCTURE_M2


def ranked(rejected):
    """Largest missing structures first, then other mapped exclusions."""
    return sorted((r for r in rejected if 'footprint_m2' in r),
                  key=lambda r: (not _structural(r), -r['footprint_m2'], r['trace_id']))


def largest(rejected, count=3):
    rows = [r for r in ranked(rejected) if _structural(r)][:count]
    return ''.join(f'\n{r["trace_id"]} · {r["footprint_m2"]:,.0f} m² · {r["reason"]}' for r in rows)


def _panel(cells, load, keys, tile_size, size):
    lo, hi = cells[:, :2].min(0)*CELL, (cells[:, :2].max(0)+1)*CELL
    span = max(12., (hi-lo).max()+8.)
    lo = (lo+hi-span)/2
    scale = size/span
    pixels = np.zeros(size*size, np.uint8)
    top = np.full(size*size, -np.inf)
    dot = int(np.clip(round(.16*scale), 1, 5))
    first, last = np.floor(lo/tile_size).astype(int), np.floor((lo+span)/tile_size).astype(int)
    for key in np.ndindex(*(last-first+1)):
        key = tuple(int(v) for v in first+key)
        if key not in keys:
            continue
        xyz, labels = load(key)
        xy = np.floor((xyz[:, :2]-lo)*scale).astype(int)
        # The highest return wins each pixel, as seen from the aircraft.
        order = np.argsort(xyz[:, 2])
        for dx, dy in np.ndindex(dot, dot):
            x, y = (xy[order]+[dx, dy]).T
            inside = (x >= 0) & (x < size) & (y >= 0) & (y < size)
            index = (size-1-y[inside])*size+x[inside]
            z, label = xyz[order[inside], 2], labels[order[inside]]
            higher = z >= top[index]
            top[index[higher]] = z[higher]
            pixels[index[higher]] = label[higher]+1
    palette = np.array([list(bytes.fromhex(c[1:])) for c in ('#111d27', *COLORS)], np.uint8)
    image = Image.fromarray(palette[pixels.reshape(size, size)])
    draw = ImageDraw.Draw(image)
    half = max(1., .16*scale)
    for x, y, state in cells[cells[:, 2] > 0]:
        px, py = ((np.array([x, y])+.5)*CELL-lo)*scale
        draw.rectangle((px-half, size-py-half, px+half, size-py+half), fill=NEAR if state == 1 else FAR)
    bar = 10 if span > 30 else 2
    draw.line((12, size-14, 12+bar*scale, size-14), fill='white', width=3)
    draw.text((12, size-36), f'{bar} m', fill='white', font=ImageFont.load_default(size=15))
    return image


def save_sheet(path, rejected, footprints, tiles_folder, keys, tile_size):
    """Overlay the largest rejections on their point labels. The manifest lists all."""
    rows = [r for r in ranked(rejected) if r['trace_id'] in footprints][:PANELS]
    if not rows:
        return 0
    keys = set(map(tuple, keys))

    @lru_cache(maxsize=4)
    def load(key):
        with np.load(tile_path(tiles_folder, key)) as tile:
            return tile['xyz'], tile['labels']

    size, gap, caption, head = 400, 14, 104, 92
    columns = min(3, max(2, len(rows)))
    lines = -(-len(rows)//columns)
    sheet = Image.new('RGB', (gap+columns*(size+gap), head+lines*(size+caption+gap)), '#1b2c39')
    draw = ImageDraw.Draw(sheet)
    draw.text((gap, 10), f'{len(rows)} largest of {len(rejected)} exclusions · structures first', fill='white',
              font=ImageFont.load_default(size=22))
    small = ImageFont.load_default(size=15)
    x, y = gap, 44
    legend = [*zip(COLORS, LAYERS), (NEAR, 'outline, ground returns within 1 m'), (FAR, 'outline, no ground returns')]
    for color, label in legend:
        width = 24+draw.textlength(label, font=small)
        if x+width > sheet.width-gap:
            x, y = gap, y+22
        draw.rectangle((x, y+3, x+12, y+15), fill=color)
        draw.text((x+18, y), label, fill='#e9f2f7', font=small)
        x += width+14
    for i, row in enumerate(rows):
        x, y = gap+(i % columns)*(size+gap), head+(i//columns)*(size+caption+gap)
        sheet.paste(_panel(footprints[row['trace_id']], load, keys, tile_size, size), (x, y))
        score = ''
        if 'class_score' in row:
            score = f'Class {row["best_class"].replace("_", " ")} {row["class_score"]:.2f}'
            if row['best_class'] != 'building':
                score += f' · building {row["building_score"]:.2f}'
        elif 'class' in row:
            score = f'Class {row["class"].replace("_", " ")} {row["confidence"]:.2f}'
        texts = [(row['trace_id'], 'white'), (f'{row["stage"]} · {row["reason"]}', '#ffb3ba'),
                 (f'{row["footprint_m2"]:,.1f} sq m · {row["samples"]:,} returns'
                  f' · {row["outline_near_ground"]:.0%} near ground', '#afc5d5'),
                 (score, '#afc5d5')]
        for line, (text, color) in enumerate(texts):
            draw.text((x, y+size+6+line*23), text, fill=color, font=ImageFont.load_default(size=16))
    sheet.save(path)
    return len(rows)
