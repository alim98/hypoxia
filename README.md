# VESSELBAYES walkthrough

A step-by-step, modular version of the VESSELBAYES v2 model: how much of the hypoxia pattern in glioblastoma tissue
local blood vessels explain, and over what distance. Every step has its own module and its own figures in the
notebook.

- **Data:** Migliozzi et al. 2025, CosMx 6K, patient `um09`. This is the strongest v2 patient in the cohort with the
  strongest v1 correlation. Any of `um08` to `um15` can be run instead.
- **Model:** identical maths to the frozen v2 run. The original code is in
  `main/initial/experiments/ideas/VESSELBAYES_20261207/scripts/vb2_*.py`, the rules in `PREREG_V2.md`, and the
  results in `RESULTS_V2.md`.

## Layout

| Path | Step | Content |
|---|---|---|
| `vb/config.py` | – | all paths and constants (gene lists, tile size, kernel lengths, sampler) |
| `vb/data.py` | 1 | load one CosMx section: cells, cell types, counts |
| `vb/vessels.py` | 2, 5 | vessel cells, marker check, distance to vessel, vessel share at 12 kernel lengths |
| `vb/readouts.py` | 3 | hypoxia (O) and stress (N) genes, malignant cells, 50 µm tiles |
| `vb/baseline.py` | 4 | no-model first look: hypoxia against distance, and correlation against ℓ (v1) |
| `vb/features.py` | 6, 7 | spatial+, density, field grid, held-out blocks, model inputs |
| `vb/model.py` | 8 | NumPyro model; maps of the fitted vessel, field and density terms |
| `vb/fit.py` | 9, 11 | NUTS fit, sampler checks, held-out ELPD (cached) |
| `vb/simulate.py` | 12 | calibration: plant parameters, simulate, refit |
| `vb/pool.py` | 13 | all 8 patients from the frozen v2 fits, normal–normal pooling |
| `vb/plots.py` | all | every figure |
| `notebooks/walkthrough.ipynb` | 1–13 | the notebook, without outputs |
| `notebooks/walkthrough_um09.ipynb` | 1–13 | the same notebook, run, with all figures |
| `scripts/run_notebook.sbatch` | – | runs the notebook headless on a compute node |
| `tests/test_vb.py` | – | self-checks on synthetic data (`pytest tests/`) |

Outputs (inputs, fits, calibration) go to `main/storage/vesselbayes/walkthrough/<patient>/`. Fits are cached: a
second run loads them. Set `FORCE = True` in the notebook to refit.

## How to run

The notebook reads a 900 MB count matrix and runs MCMC, so do not run it on login1.

**Interactive, cell by cell:**

1. In a login-node terminal, run `jgpu a3`. It prints a URL.
2. In VS Code, open the notebook.
3. Open the kernel picker and choose **Select Another Kernel → Existing Jupyter Server**, then paste the URL.
4. Run the cells in order. The first cell sets `JAX_PLATFORMS=cpu`.
5. When you are done, run `jgpu stop`.

**Headless:** `sbatch scripts/run_notebook.sbatch um09`. It writes `notebooks/walkthrough_um09.ipynb`.

**Time:** about 40–60 min the first time, for three fits and one calibration world. Later runs take a few minutes,
because the fits are cached.
