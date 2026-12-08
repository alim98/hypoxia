"""Step 2. What a vessel is here, and how much vessel each place in the tissue has.

Vessel cells = cells the Migliozzi 2025 authors labelled 'vasculature' (endothelial and mural cells; their
annotation, not ours). `marker_table` shows that these cells carry the endothelial and mural marker genes.

Vessel share around a point = (vessel cells near it) / (all cells near it), where "near" is a Gaussian weight of
length ell. It is a share, not a count, so dense and sparse tissue are comparable.
"""
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from . import config as C


def is_vessel(cells):
    return (cells.cell_type == C.VESSEL).to_numpy()


def busy_window(cells, size=500.0, q=0.95):
    """(x0, y0, size) of a window centred on a vessel-rich 100 um patch (q-quantile of vessel cells) inside mostly
    malignant tissue, for zoomed figures."""
    b = 100.0
    g = pd.DataFrame(dict(bx=np.floor(cells.x / b).astype(int), by=np.floor(cells.y / b).astype(int),
                          v=is_vessel(cells), m=cells.cell_type.isin(C.MALIGNANT)))
    g = g.groupby(['bx', 'by']).agg(v=('v', 'sum'), m=('m', 'mean'), n=('v', 'size'))
    g = g[(g.n > 20) & (g.m > 0.5)]
    bx, by = (g.v - g.v.quantile(q)).abs().idxmin()
    return ((bx + 0.5) * b - size / 2, (by + 0.5) * b - size / 2, size)


def marker_table(cells, counts, genes):
    """Per cell type: mean log1p(counts per 1,000) and % of cells with >= 1 count, for each gene."""
    norm = counts.multiply(1000.0 / np.maximum(cells.total.to_numpy(), 1)[:, None]).tocsr()
    norm.data = np.log1p(norm.data)
    rows = []
    for ct, idx in cells.groupby('cell_type').indices.items():
        m = np.asarray(norm[idx].mean(0)).ravel()
        f = 100 * np.asarray((counts[idx] > 0).mean(0)).ravel()
        rows += [dict(cell_type=ct, gene=g, mean_log_expr=a, pct_expressing=b) for g, a, b in zip(genes, m, f)]
    return pd.DataFrame(rows)


def distance_to_vessel(points_xy, vessel_xy):
    """Distance (um) from each point to the nearest vessel cell."""
    return cKDTree(vessel_xy).query(points_xy)[0]


def kernel_share(point, vessel_xy, all_xy, ell):
    """Exact Gaussian-weighted vessel share at one point (used for the explanatory figure)."""
    w = lambda p: np.exp(-((p - point) ** 2).sum(1) / (2 * ell ** 2)).sum()
    return w(vessel_xy) / w(all_xy)


class Raster:
    """10 um count raster over the whole section (200 um margin), as in v2 (vb2_prep.cell_units)."""

    def __init__(self, all_xy):
        self.lo = all_xy.min(0) - 200
        self.nx, self.ny = ((all_xy.max(0) - self.lo + 200) // C.GRID).astype(int) + 1

    def counts(self, xy):
        ij = ((xy - self.lo) // C.GRID).astype(int)
        return np.bincount(ij[:, 1] * self.nx + ij[:, 0], minlength=self.nx * self.ny).reshape(self.ny, self.nx).astype(float)

    def at(self, img, points_xy):
        gj = np.clip(((points_xy[:, 0] - self.lo[0]) // C.GRID).astype(int), 0, self.nx - 1)
        gi = np.clip(((points_xy[:, 1] - self.lo[1]) // C.GRID).astype(int), 0, self.ny - 1)
        return img[gi, gj]


def log_vessel_share(points_xy, vessel_xy, all_xy, ells=C.ELL):
    """log vessel share at each point and each ell (points x ells), exactly as in v2:
    vessel and all-cell counts on a 10 um raster, Gaussian smoothing of both, ratio, + 0.1 x section share."""
    R = Raster(all_xy)
    V, A = R.counts(vessel_xy), R.counts(all_xy)
    r0 = V.sum() / A.sum()
    S = np.empty((len(points_xy), len(ells)))
    for k, ell in enumerate(ells):
        Vs, As = gaussian_filter(V, ell / C.GRID, mode='constant'), gaussian_filter(A, ell / C.GRID, mode='constant')
        S[:, k] = np.log(R.at(Vs, points_xy) / np.maximum(R.at(As, points_xy), 1e-9) + 0.1 * r0)
    return S
