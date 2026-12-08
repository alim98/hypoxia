"""Small self-checks on synthetic data (no real data, runs in seconds):  pytest tests/"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vb import features, pool, vessels  # noqa: E402


def test_raster_share_matches_exact_kernel():
    rng = np.random.default_rng(0)
    allxy = rng.uniform(0, 2000, (20000, 2))
    vxy = allxy[rng.random(len(allxy)) < 0.05]
    pt = np.array([[1000.0, 1000.0]])
    S = vessels.log_vessel_share(pt, vxy, allxy, ells=[100.0])
    r0 = len(vxy) / len(allxy)
    raster = np.exp(S[0, 0]) - 0.1 * r0
    exact = vessels.kernel_share(pt[0], vxy, allxy, 100.0)
    assert abs(raster - exact) < 0.1 * exact


def test_heldout_is_fixed_and_about_one_in_five():
    x, y = np.meshgrid(np.arange(25, 20000, 50.0), np.arange(25, 20000, 50.0))
    h1 = features.heldout('um09', x.ravel(), y.ravel())
    assert np.array_equal(h1, features.heldout('um09', x.ravel(), y.ravel()))
    assert 0.15 < h1.mean() < 0.25


def test_spatial_plus_removes_the_trend():
    x, y = [v.ravel() for v in np.meshgrid(np.arange(0, 5000, 50.0), np.arange(0, 5000, 50.0))]
    S = (x / 5000.0)[:, None]                       # pure large-scale gradient
    res, trend = features.spatial_plus(S + 0.01 * np.sin(x / 30)[:, None], x, y)
    inner = (x > 1500) & (x < 3500) & (y > 1500) & (y < 3500)
    assert np.abs(np.corrcoef(res[inner, 0], x[inner])[0, 1]) < 0.1


def test_pool_recovers_common_mean():
    out = pool.pool(np.full(8, -0.3), np.full(8, 0.01), scale=0.5)
    assert abs(out['mu'][1] + 0.3) < 0.02
