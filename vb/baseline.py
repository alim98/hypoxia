"""Step 4. First look without a model (v1 baseline): is there less hypoxia near vessels?

Uncertainty: Bayesian bootstrap over 500 um blocks (Rubin 1981). Blocks, not cells, are resampled, because
neighbouring cells are not independent.
"""
import numpy as np
import pandas as pd

from . import config as C

DBINS = np.array([0, 20, 40, 60, 80, 120, 160, 240, 320, 480, np.inf])


def block_id(x, y):
    bx, by = np.floor(np.asarray(x) / C.BLOCK).astype(int), np.floor(np.asarray(y) / C.BLOCK).astype(int)
    return pd.factorize(pd.Series(bx).astype(str) + '_' + pd.Series(by).astype(str))[0]


def bayes_boot(blocks, stat, n=300, seed=0):
    """stat(unit_weights) evaluated under n Dirichlet(1) weightings of the blocks; returns 5, 50, 95 percentiles."""
    rng = np.random.default_rng(seed)
    w = rng.dirichlet(np.ones(blocks.max() + 1), size=n)
    return np.percentile([stat(wi[blocks]) for wi in w], [5, 50, 95])


def distance_curve(dist, k, total, blocks):
    """Hypoxia per distance-to-vessel bin, relative to the section average (1 = average).
    dist: um to nearest vessel cell; k: O-gene counts; total: all counts (per malignant cell)."""
    b = np.digitize(dist, DBINS) - 1
    rate = k.sum() / total.sum()
    rows = []
    for j in range(len(DBINS) - 1):
        m = b == j
        if m.sum() < 50:
            continue
        lo, md, hi = bayes_boot(blocks[m], lambda w: (w @ k[m]) / (w @ total[m]) / rate)
        rows.append(dict(bin=f'{DBINS[j]:.0f}-{DBINS[j + 1]:.0f}', mid=(DBINS[j] + min(DBINS[j + 1], 640)) / 2,
                         cells=int(m.sum()), rel=md, lo=lo, hi=hi))
    return pd.DataFrame(rows)


def wcorr(a, b, w):
    a, b = a - w @ a / w.sum(), b - w @ b / w.sum()
    return (w @ (a * b)) / np.sqrt((w @ a ** 2) * (w @ b ** 2))


def kernel_correlation(h, S, blocks, ells=C.ELL):
    """Correlation of tile hypoxia h with log vessel share at each kernel length (median, 90 % interval)."""
    return pd.DataFrame([dict(ell=e, **dict(zip(('lo', 'r', 'hi'), bayes_boot(blocks, lambda w: wcorr(h, S[:, k], w)))))
                         for k, e in enumerate(ells)])
