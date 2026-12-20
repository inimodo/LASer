"""Estimate Blender collection paths from metric dimensions and measured profiles."""
import numpy as np


def dimensions(xyz):
    xy = np.asarray(xyz[:, :2], float)
    centered = xy-xy.mean(0)
    axes = np.linalg.eigh(centered.T @ centered)[1]
    outline = np.percentile(centered @ axes, [1, 99], axis=0)
    width, length = np.sort(outline[1]-outline[0])
    return width, length


def collection_path(kind, xyz, stats):
    """The leaf is an estimate, never a new source classification."""
    width, length = dimensions(xyz)
    z = xyz[:, 2]
    low, high = np.percentile(z, [1, 99])
    height = high-stats.get('grade', low)
    if kind == 'building':
        if high-low > 30:
            leaf = 'High rises'
        elif stats.get('roof_area_m2', 0) > 900:
            leaf = 'Large complexes'
        elif stats.get('roof_vertices'):
            relief = np.ptp(np.percentile(z[:stats['roof_vertices']], [5, 95]))
            leaf = 'Flat roofs' if relief < .65 else 'Pitched roofs' if relief < 4 else 'Multi-level roofs'
        else:
            leaf = 'Street facades'
        return ['Buildings', leaf]
    if kind in ('ground', 'terrain'):
        slope = (high-low)/max(length, .1)
        return ['Terrain', 'Level ground' if slope < .035 else 'Slopes' if slope < .18 else 'Banks']
    if kind == 'road':
        return ['Terrain', 'Roads', 'Wide roads' if width >= 7 else 'Local roads' if width >= 3 else 'Lanes']
    if kind in ('tree', 'vegetation'):
        ratio = length/max(height, .1)
        return ['Plants', 'Trees', 'Narrow crowns' if ratio < .36 else
                'Spreading crowns' if ratio > .75 else 'Rounded crowns']
    if kind == 'shrub':
        return ['Plants', 'Hedges' if length > 2.8*width else
                'Low bushes' if height < 1.2 else 'Shrubs' if height < 2 else 'Tall bushes']
    if kind == 'vehicle':
        if width < 1.15 and length < 3.2:
            leaf = 'Motorcycles'
        elif length >= 8.5 and height > 2.3:
            # Long, continuous high cabins distinguish buses from shorter cabs.
            upper = xyz[z > low+.8*(high-low)]
            span = dimensions(upper)[1] if len(upper) >= 5 else 0
            leaf = 'Buses' if span > .82*length else 'Trucks'
        elif length >= 6.5:
            leaf = 'Trucks'
        elif height >= 1.95:
            leaf = 'Vans'
        else:
            leaf = 'Cars'
        return ['Vehicles', leaf]
    if kind == 'pole':
        leaf = 'Bollards' if height < 1.6 else 'Utility poles' if height > 6 else 'Posts'
    elif kind == 'sign':
        leaf = 'Large signs' if length > 1.2 else 'Traffic signs'
    elif kind == 'street_lamp':
        leaf = 'Street lamps'
    elif kind == 'fence':
        leaf = 'Low barriers' if height < 1.1 else 'Fences'
    else:
        leaf = 'Street objects'
    return ['Street furniture', leaf]
