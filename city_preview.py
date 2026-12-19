"""Small fixed-memory plan view for reviewing classes before and after validation."""
from collections import Counter

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import maximum_filter

COLORS = {
    'ground': '#3c505c', 'road': '#8094af', 'building': '#f3aa56', 'tree': '#57c286',
    'shrub': '#b3d46a', 'vehicle': '#75baff', 'street_lamp': '#ffe582', 'pole': '#be92ed',
    'sign': '#f08caa', 'fence': '#37d1cf',
}


class ClassMap:
    def __init__(self, info):
        if 'keys' in info:
            keys = np.asarray(info['keys'])
            area = np.array([keys.min(0), keys.max(0)+1])*info['tile_size']
            info['map_bounds_xy'] = area.tolist()
        lo, hi = np.array(info['map_bounds_xy'])
        self.center = (lo+hi)*.5
        self.scale = 734./max(hi-lo)
        self.raster = np.zeros((768, 768), np.uint8)
        self.counts = Counter()

    def add(self, kind, xyz, faces=None):
        # A fixed layer priority keeps small street objects visible even if the
        # input order changes. This preview shows class locations, not elevation.
        xy = (xyz[:, :2]-self.center)*[self.scale, -self.scale]+384
        xy = np.clip(xy, 0, 767).astype(np.int32)
        x, y = xy.T
        color = 1+list(COLORS).index(kind)
        np.maximum.at(self.raster, (y, x), color)
        if faces is not None:
            # At overview scale most triangles are already subpixel. Fill
            # larger ones too, including the interiors of roof and road faces.
            triangles = xy[faces]
            large = np.ptp(triangles, axis=1).max(axis=1) > 2
            if large.any():
                mask = Image.new('L', (768, 768))
                draw = ImageDraw.Draw(mask)
                for tri in triangles[large].reshape(-1, 6):
                    draw.polygon(tri.tolist(), fill=color)
                np.maximum(self.raster, np.asarray(mask), out=self.raster)
        self.counts[kind] += 1

    def save(self, path, title):
        bg = '#111d27'
        palette = np.array([list(bytes.fromhex(c[1:])) for c in [bg, *COLORS.values()]], np.uint8)
        plan = Image.fromarray(palette[maximum_filter(self.raster, 3)])
        draw = ImageDraw.Draw(plan)
        draw.text((16, 14), '+Y', fill='#aac0d4', font=ImageFont.load_default(size=20))
        frame = Image.new('RGB', (768, 964), '#1b2c39')
        frame.paste(plan)
        draw = ImageDraw.Draw(frame)
        draw.text((24, 787), title, fill='white', font=ImageFont.load_default(size=27))
        font = ImageFont.load_default(size=19)
        for i, (kind, color) in enumerate(COLORS.items()):
            x, y = 24+(i % 5)*145, 838+(i//5)*56
            draw.rounded_rectangle((x, y, x+12, y+31), radius=4, fill=color)
            draw.text((x+21, y-6), kind.replace('_', ' ').capitalize(), fill='#e9f2f7', font=font)
            draw.text((x+21, y+16), str(self.counts[kind]), fill='#afc5d5', font=font)
        frame.save(path)
