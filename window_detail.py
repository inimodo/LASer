"""Illustrative window relief for unseen elevations. Disabled unless requested."""
import numpy as np
from scipy.spatial import cKDTree


def window_bays(grid, rim, ids, along, normal, base, supported, windows):
    """Inset vertices of the existing wall so the pane never floats off its parent."""
    if len(ids) < 7 or len(grid) < 8 or along[-1] < 3.2:
        return
    width = along[-1]
    bottom = np.median(base[ids])
    height = np.median(rim[ids, 2])-bottom
    if height < 3. or np.ptp(base[ids]) > 1.:
        return
    floors = max(1, round(height/3.25))
    pitch = height/floors
    bays = max(1, int(width/2.75))
    inside = ids[1:-1]
    s = along[1:-1]
    for x in (np.arange(bays)+.5)*width/bays:
        col = np.flatnonzero(abs(s-x) < .68)
        if len(col) < 3 or s[col[-1]]-s[col[0]] < .75 or col[0] == 0 or col[-1] == len(s)-1:
            continue
        columns = inside[col]
        z = np.median(grid[:, columns, 2], axis=1)
        for center in bottom+(np.arange(floors)+.52)*pitch:
            rows = np.flatnonzero(abs(z-center) < min(.84, .25*pitch))
            if len(rows) < 4 or rows.min() < 1 or rows.max() >= len(grid)-2:
                continue
            # Respect returns even just outside the candidate opening.
            margin = np.flatnonzero(abs(z-center) < 1.12)
            if supported[np.ix_(margin, inside[abs(s-x) < 1.])].any():
                continue
            opening = np.ix_(rows, columns)
            points = grid[opening]
            if np.ptp(points[:, :, 2], axis=1).max() > .20:
                continue
            # Keep the transition to the inset short. Bound every move by
            # its original interval to preserve the order of the wall grid.
            left, right = col[0]-1, col[-1]+1
            top, bottom_row = rows[0]-1, rows[-1]+1
            border = inside[left:right+1]
            if supported[np.ix_(np.arange(top, bottom_row+2), border)].any():
                continue
            if np.ptp(grid[np.ix_(rows, border)][:, :, :2] @ normal) > .05:
                continue
            tangent = np.array([-normal[1], normal[0]])
            for edge, neighbor in ((left, left+1), (right, right-1)):
                grid[top:bottom_row+2, inside[edge], :2] += .89*(s[neighbor]-s[edge])*tangent
            for edge, neighbor in ((top, top+1), (bottom_row, bottom_row-1)):
                grid[edge, border, 2] += .87*(grid[neighbor, border, 2]-grid[edge, border, 2])
            # Bring the next row up to the underside of the projecting sill.
            # Otherwise a whole strip of wall would slope towards its lip.
            grid[bottom_row+1, border, 2] += .82*(grid[bottom_row, border, 2]-grid[bottom_row+1, border, 2])
            points[:, :, :2] -= .16*normal
            grid[opening] = points
            grid[rows[-1]+1, columns, :2] += .075*normal
            supported_rows = slice(rows[0]-1, rows[-1]+3)
            center_xyz = (points[0, 0]+points[-1, -1])*.5
            half = [(s[col[-1]]-s[col[0]])*.5, (z[rows[0]]-z[rows[-1]])*.5]
            windows.append([*center_xyz, *normal, *half])
            yield supported_rows


class WindowColor:
    def __init__(self, windows):
        self.items = np.asarray(windows)
        self.tree = cKDTree(self.items[:, :3])

    def shade(self, xyz, colors, colored):
        # Apply only on uncolored parts of the estimated pane. Registered
        # cameras and actual scan colors always take precedence.
        total = 0
        ids = np.flatnonzero(~colored)
        for start in range(0, len(ids), 100000):
            block = ids[start:start+100000]
            d, ix = self.tree.query(xyz[block], distance_upper_bound=1.2)
            mask = np.isfinite(d)
            selected = block[mask]
            data = self.items[ix[mask]]
            delta = xyz[selected]-data[:, :3]
            normal = data[:, 3:5]
            u = abs(delta[:, 1]*normal[:, 0]-delta[:, 0]*normal[:, 1])
            v = abs(delta[:, 2])
            pane = (u <= data[:, 5]+.02) & (v <= data[:, 6]+.02)
            pane &= abs((delta[:, :2]*normal).sum(axis=1)) < .07
            frame = (u > data[:, 5]-.055) | (v > data[:, 6]-.055) | (u < .025) | (v < .025)
            colors[selected[pane]] = [.21, .29, .35]
            colors[selected[pane & frame]] = [.78, .76, .71]
            colored[selected[pane]] = True
            total += int(pane.sum())
        return total
