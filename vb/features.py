"""Steps 5-7. Turn tiles into model inputs, exactly as v2 (vb2_prep.py) did.

- spatial+  : remove the slow (500 um) trend from the vessel share, so the vessel term only uses local variation
              and cannot take credit for large-scale structure (Dupont et al. 2022);
- density   : local cell density, a nuisance covariate (crowded tissue reads differently);
- field grid: 150 um grid on which the model puts its smooth regional field;
- held-out  : 1 in 5 of the 500 um blocks is hidden from the fit and used to score predictions;
- assemble  : random cap to NCAP tiles, readout gene filter, expected counts (exposure), save .npz.
"""
import hashlib

import numpy as np
from scipy.ndimage import gaussian_filter

from . import config as C
from .readouts import gene_groups
from .vessels import Raster


def zs(v):
    s = np.nanstd(v)
    return (v - np.nanmean(v)) / s if s > 0 else v * 0


def smooth_at_points(x, y, val, sigma):
    """Normalised Gaussian smooth of point values (10 um raster), read back at the points."""
    x0, y0 = x.min() - 3 * sigma, y.min() - 3 * sigma
    nx, ny = int((x.max() - x0 + 3 * sigma) / C.GRID) + 1, int((y.max() - y0 + 3 * sigma) / C.GRID) + 1
    ix, iy = ((x - x0) // C.GRID).astype(int), ((y - y0) // C.GRID).astype(int)
    V, N = np.zeros((ny, nx)), np.zeros((ny, nx))
    np.add.at(V, (iy, ix), val)
    np.add.at(N, (iy, ix), 1.0)
    Vs, Ns = gaussian_filter(V, sigma / C.GRID, mode='constant'), gaussian_filter(N, sigma / C.GRID, mode='constant')
    return Vs[iy, ix] / np.maximum(Ns[iy, ix], 1e-9)


def spatial_plus(S, x, y):
    """Per kernel length: S minus its 500 um smooth, then standardised. Returns (residual, trend)."""
    trend = np.column_stack([smooth_at_points(x, y, S[:, k], C.SPLUS) for k in range(S.shape[1])])
    return np.column_stack([zs(S[:, k] - trend[:, k]) for k in range(S.shape[1])]), trend


def density(points_xy, all_xy):
    """Standardised log cell density (all cells, Gaussian 50 um)."""
    R = Raster(all_xy)
    return zs(np.log(R.at(gaussian_filter(R.counts(all_xy), 50 / C.GRID, mode='constant'), points_xy) + 1e-3))


def field_index(x, y):
    """Index of each tile in the 150 um field grid, and the grid shape (rows, cols)."""
    ix = ((x - (x.min() - C.FIELD_GRID / 2)) // C.FIELD_GRID).astype(int)
    iy = ((y - (y.min() - C.FIELD_GRID / 2)) // C.FIELD_GRID).astype(int)
    return iy * (ix.max() + 1) + ix, (int(iy.max()) + 1, int(ix.max()) + 1)


def heldout(section, x, y):
    """True for tiles in held-out 500 um blocks (fixed by a hash of section and block, as in v2)."""
    bx, by = np.floor(x / C.BLOCK).astype(int), np.floor(y / C.BLOCK).astype(int)
    return np.array([int(hashlib.sha256(f'VB2:{section}:{i}:{j}'.encode()).hexdigest(), 16) % C.HELD_EVERY == 0
                     for i, j in zip(bx, by)])


def assemble(tiles, S_plus, D, cell, shape, hold, genes, seed=C.SEED):
    """Model inputs for one section (v2 format). Keeps a random NCAP tiles, drops readout genes with fewer than
    MIN_GENE_COUNTS counts, and computes exposure E = tile total x the gene's share of all counts.
    Returns (inputs dict, boolean mask of the tiles kept)."""
    keep = np.random.default_rng(seed).random(len(tiles)) < min(1.0, C.NCAP / len(tiles))
    O, N = gene_groups(genes)
    Y = tiles.loc[keep, ['g_' + g for g in O + N]].to_numpy()
    T = tiles.loc[keep, 'total'].to_numpy(float)
    ok = Y.sum(0) >= C.MIN_GENE_COUNTS
    Y, used = Y[:, ok], [g for g, o in zip(O + N, ok) if o]
    E = T[:, None] * (Y.sum(0) + 0.5) / T.sum()
    d = dict(S=S_plus[keep], D=D[keep], x=tiles.cx.to_numpy()[keep], y=tiles.cy.to_numpy()[keep],
             sec=np.zeros(keep.sum(), int), cell=cell[keep], hold=hold[keep], ell=C.ELL, grid_0=np.array(shape),
             Y=Y.astype(np.int32), E=E, genes=np.array(used), ngroup=np.array([0 if g in O else 1 for g in used]),
             nsec=1)
    return d, keep
