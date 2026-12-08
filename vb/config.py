"""All paths and constants in one place. Values are those of the frozen VESSELBAYES v2 run
(main/initial/experiments/ideas/VESSELBAYES_20261207/PREREG_V2.md), so this walkthrough reproduces it."""
from pathlib import Path

import numpy as np

ROOT = Path('/mnt/lustre/home/claassen/clami464')
DATA = ROOT / 'main/storage/data/migliozzi2025_cosmx/prep6k'   # Migliozzi 2025 CosMx 6K, one file set per patient
OUT = ROOT / 'main/storage/vesselbayes/walkthrough'           # everything this walkthrough writes
V2 = ROOT / 'main/storage/vesselbayes/v2'                     # frozen v2 results (read-only)

PATIENT = 'um09'   # strongest v2 patient: beta_O -0.49, share_v_O 0.23, held-out gain 222 +- 31

# cell populations (labels from the Migliozzi 2025 annotation, column cellType)
MALIGNANT = ('GPM', 'MTC', 'NEU', 'PPR')
VESSEL = 'vasculature'

# readout genes (v2): O = HIF targets (hypoxia), N = stress / wound response
O_GENES = ['CA9', 'EGLN3', 'ANKRD37', 'NDRG1', 'BNIP3', 'PDK1', 'LDHA', 'SLC2A1', 'HILPDA', 'ADM', 'VEGFA', 'P4HA1']
N_GENES = ['DDIT3', 'TNFRSF12A', 'CD44', 'CHI3L1', 'CXCL14', 'ATF3', 'ATF4', 'ASNS', 'TRIB3', 'CHAC1', 'SESN2',
           'DDIT4', 'PPP1R15A']
MIN_GENE_COUNTS = 200   # a readout gene needs >= 200 counts over the fitted tiles

# genes used only to show what a "vasculature" cell is
VESSEL_MARKERS = {'endothelial': ['PECAM1', 'VWF', 'CLDN5', 'CDH5', 'FLT1', 'KDR', 'ESAM', 'PLVAP'],
                  'mural': ['RGS5', 'PDGFRB', 'ACTA2'],
                  'basement membrane': ['COL4A1']}

# geometry (um)
TILE = 50.0          # readout unit: 50 um tile of malignant cells
MIN_CELLS = 3        # tiles with fewer malignant cells are dropped
GRID = 10.0          # raster for the kernel convolutions
ELL = np.geomspace(15, 600, 12)   # candidate kernel lengths for the vessel share
SPLUS = 500.0        # spatial+ smoothing length
FIELD_GRID = 150.0   # grid of the regional field
BLOCK = 500.0        # held-out blocks
HELD_EVERY = 5       # 1 in 5 blocks held out (by hash)
NCAP = 4000          # tiles kept per patient for the fit (random)
SEED = 7

# sampler (v2 frozen: 2 chains, 400 + 400, tree depth 8, target acceptance 0.85)
WARMUP, SAMPLES, CHAINS, DEPTH, TARGET_ACCEPT = 400, 400, 2, 8, 0.85
