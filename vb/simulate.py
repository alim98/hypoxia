"""Step 12. Calibration (v2 gate S0): plant known parameters on this patient's real tiles, simulate counts from
the model, refit, and check that the posterior recovers what was planted. Planted ranges as in v2 (vb2_run.cmd_sim).
"""
import jax
import jax.numpy as jnp
import numpy as np
from numpyro import handlers

from . import model as M
from .fit import SCALARS, run_nuts


def plant(d, seed):
    rng = np.random.default_rng(1000 + seed)
    K = len(d['ell'])
    ell = float(np.exp(rng.uniform(np.log(30), np.log(300))))
    return dict(t_ell=float(np.interp(np.log(ell), np.log(d['ell']), np.arange(K))),
                beta_O=rng.uniform(-0.8, -0.1), gamma_O=rng.uniform(-0.3, 0.3), sdf_O=rng.uniform(0.3, 1.0),
                rho_O=float(np.exp(rng.uniform(np.log(300), np.log(1500)))),
                beta_N=rng.uniform(-0.3, 0.3), gamma_N=rng.uniform(-0.3, 0.3), sdf_N=rng.uniform(0.3, 1.0),
                rho_N=float(np.exp(rng.uniform(np.log(300), np.log(1500)))))


def planted_world(d, seed=0):
    """Fit the model to counts simulated with planted parameters. Returns (truth, posterior draws, info)."""
    train = ~d['hold'].astype(bool)
    ds = dict(d, _sim=True)
    cond = handlers.condition(M.model, data={k: jnp.asarray(v) for k, v in plant(d, seed).items()})
    tr = handlers.trace(handlers.seed(cond, jax.random.PRNGKey(seed))).get_trace(ds, train=train)
    truth = {k: float(tr[k]['value']) for k in SCALARS if k in tr}
    ds = dict(d, Y=np.asarray(tr['y']['value']).astype(np.int32))
    chains, info = run_nuts(ds, 'full', train=train, seed=seed)
    return truth, {k: v.ravel() for k, v in chains.items() if k in SCALARS}, info
