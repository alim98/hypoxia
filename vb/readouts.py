"""Step 3. The hypoxia readout: HIF-target RNA counts in malignant cells, pooled into 50 um tiles.

O genes = HIF targets (hypoxia). N genes = stress / wound genes, a second readout the model keeps apart from O.
Only malignant cells are read, so a change in cell-type mix does not pass as a change in hypoxia.
"""
import numpy as np
import pandas as pd

from . import config as C


def readout_cells(cells, counts, genes):
    """Malignant cells with position, total counts and one count column per readout gene (g_<gene>)."""
    m = cells.cell_type.isin(C.MALIGNANT).to_numpy()
    out = cells.loc[m, ['x', 'y', 'cell_type', 'total']].reset_index(drop=True)
    sub = counts[m]
    for j, g in enumerate(genes):
        out['g_' + g] = sub[:, j].toarray().ravel().astype(np.int32)
    return out


def gene_groups(genes):
    """O and N genes present on the panel, in config order."""
    return [g for g in C.O_GENES if g in genes], [g for g in C.N_GENES if g in genes]


def log_rate_ratio(k, total):
    """log((k + .5) / (expected + .5)), expected = total x section rate; 0 = section average."""
    k, total = np.asarray(k, float), np.asarray(total, float)
    return np.log((k + 0.5) / (total * k.sum() / total.sum() + 0.5))


def make_tiles(rc, genes):
    """Sum counts over 50 um tiles; keep tiles with >= MIN_CELLS malignant cells. cx, cy = tile centre (um)."""
    t = rc.assign(tx=np.floor(rc.x / C.TILE).astype(int), ty=np.floor(rc.y / C.TILE).astype(int), n=1)
    t = t.groupby(['tx', 'ty'], as_index=False)[['n', 'total'] + ['g_' + g for g in genes]].sum()
    t = t[t.n >= C.MIN_CELLS].reset_index(drop=True)
    t['cx'], t['cy'] = (t.tx + 0.5) * C.TILE, (t.ty + 0.5) * C.TILE
    return t


def gene_table(rc, genes):
    """Per readout gene: group, counts in malignant cells, % cells with >= 1 count."""
    O, N = gene_groups(genes)
    return pd.DataFrame([dict(gene=g, group='O (hypoxia)' if g in O else 'N (stress)', counts=int(rc['g_' + g].sum()),
                              pct_cells=round(100 * float((rc['g_' + g] > 0).mean()), 2)) for g in O + N])
