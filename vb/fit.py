"""Step 9. Fit the model with NUTS, score held-out tiles, save a small summary.

Variants (same tiles, same held-out blocks):
  full     : vessel term + density + regional field
  novessel : density + field          -> what the vessel term adds
  nofield  : vessel term + density    -> what the field adds
Results are cached in OUT/<patient>/fits/<variant>.npz; a second call loads them (force=True refits).
"""
import json
import time

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp
from numpyro.diagnostics import summary
from numpyro.infer import MCMC, NUTS, init_to_median

from . import config as C
from . import model as M

SCALARS = ['beta_O', 'beta_N', 'log_ell', 'gamma_O', 'gamma_N', 'sdf_O', 'sdf_N', 'rho_O', 'rho_N',
           'share_v_O', 'share_f_O', 'share_v_N', 'share_f_N']


def run_nuts(d, variant='full', train=None, seed=0, target_accept=C.TARGET_ACCEPT):
    """Returns (draws by chain for every site, sampler info)."""
    kw = dict(use_vessel=variant != 'novessel', use_field=variant != 'nofield', train=train)
    k = NUTS(M.model, target_accept_prob=target_accept, max_tree_depth=C.DEPTH, init_strategy=init_to_median(num_samples=15))
    mc = MCMC(k, num_warmup=C.WARMUP, num_samples=C.SAMPLES, num_chains=C.CHAINS, chain_method='vectorized',
              progress_bar=False)
    t0 = time.time()
    mc.run(jax.random.PRNGKey(seed), d, extra_fields=('diverging', 'num_steps'), **kw)
    chains = {k: np.asarray(v) for k, v in mc.get_samples(group_by_chain=True).items()}
    ex = mc.get_extra_fields()
    diag = summary({k: v for k, v in chains.items() if k in SCALARS}, group_by_chain=True)
    steps = np.asarray(ex['num_steps'])
    info = dict(minutes=round((time.time() - t0) / 60, 1), divergences=int(np.asarray(ex['diverging']).sum()),
                pct_at_max_depth=float(100 * (steps >= 2 ** C.DEPTH - 1).mean()),
                rhat={k: float(np.nanmax(v['r_hat'])) for k, v in diag.items()},
                ess={k: float(np.nanmin(v['n_eff'])) for k, v in diag.items()})
    return chains, info


def heldout_lpd(d, flat):
    """Log predictive density of each held-out tile (all genes), averaged over posterior draws."""
    idx = np.flatnonzero(d['hold'])
    lp = []
    for c in np.array_split(idx, max(1, len(idx) // 200)):
        ll = M.unit_loglik(d, flat, c)                                   # draws x tiles
        lp.append(np.asarray(logsumexp(jnp.asarray(ll), axis=0)) - np.log(ll.shape[0]))
    return idx, np.concatenate(lp)


def fit(d, variant, outdir, force=False, seed=0):
    """Fit one variant (or load it). Returns a dict: info, chains (scalars), held-out lpd, latent components."""
    f = outdir / f'{variant}.npz'
    if f.exists() and not force:
        z = np.load(f, allow_pickle=True)
        return z['res'].item()
    chains, info = run_nuts(d, variant, train=~d['hold'].astype(bool), seed=seed)
    flat = {k: v.reshape((-1,) + v.shape[2:]) for k, v in chains.items()}
    idx, lp = heldout_lpd(d, flat)
    fields = {tag: M.field_grid_mean(d, flat, tag) for tag in ('O', 'N') if f'w_{tag}_0' in flat}
    res = dict(variant=variant, info=info, chains={k: v for k, v in chains.items() if k in SCALARS + ['t_ell']},
               held_idx=idx, held_lpd=lp, field_grid=fields)
    outdir.mkdir(parents=True, exist_ok=True)
    np.savez(f, res=np.array(res, dtype=object))
    json.dump(dict(variant=variant, info=info, elpd_held=float(lp.sum()), post=posterior_table(res).to_dict('index')),
              open(outdir / f'{variant}.json', 'w'), indent=1, default=float)
    return res


def posterior_table(res):
    """Median and 90 % interval of each scalar; ell shown in um."""
    import pandas as pd
    rows = {}
    for k, v in res['chains'].items():
        if k == 't_ell':
            continue
        v = np.exp(v.ravel()) if k == 'log_ell' else v.ravel()
        lo, md, hi = np.percentile(v, [5, 50, 95])
        rows['ell_um' if k == 'log_ell' else k] = dict(median=md, q5=lo, q95=hi, rhat=res['info']['rhat'].get(k),
                                                       ess=res['info']['ess'].get(k))
    return pd.DataFrame.from_dict(rows, orient='index').round(4)


def elpd_difference(res_a, res_b):
    """Held-out gain of model a over model b: sum over tiles and its SE (same held-out tiles in both)."""
    assert np.array_equal(res_a['held_idx'], res_b['held_idx'])
    dif = res_a['held_lpd'] - res_b['held_lpd']
    return dict(delta=float(dif.sum()), se=float(dif.std() * np.sqrt(len(dif))), tiles=int(len(dif)))
