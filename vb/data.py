"""Step 1. Load one Migliozzi CosMx 6K section: cell positions, cell types, total counts and a few genes.

The full matrix (~540k cells x 6175 genes, ~900 MB on disk) is read once; only the genes asked for are kept.
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import config as C


def load_section(patient=C.PATIENT, genes=()):
    """Returns (cells, counts, genes_kept).
    cells: DataFrame, one row per cell: x, y (um), cell_type, total (all counts of the cell).
    counts: csr matrix cells x genes_kept (raw counts)."""
    p = C.DATA / patient.upper()
    obs = pd.read_parquet(f'{p}_obs.parquet', columns=['x_um', 'y_um', 'cellType'])
    panel = [g for g in open(f'{p}_genes.txt').read().split('\n') if g]
    X = sp.load_npz(f'{p}_counts.npz').tocsr()
    assert X.shape == (len(obs), len(panel)), (X.shape, len(obs), len(panel))
    keep = [g for g in genes if g in panel]
    cells = pd.DataFrame(dict(x=obs.x_um.to_numpy(float), y=obs.y_um.to_numpy(float),
                              cell_type=obs.cellType.astype(str).to_numpy(),
                              total=np.asarray(X.sum(1)).ravel().astype(float)))
    counts = X[:, [panel.index(g) for g in keep]].tocsr()
    return cells, counts, keep


def cell_type_table(cells):
    """Number and share of cells per type, with the role each type plays in the model."""
    t = cells.cell_type.value_counts().rename('cells').to_frame()
    t['share_%'] = (100 * t.cells / t.cells.sum()).round(1)
    t['role'] = ['vessel' if c == C.VESSEL else 'readout (malignant)' if c in C.MALIGNANT else 'context only'
                 for c in t.index]
    return t
