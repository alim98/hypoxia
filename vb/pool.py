"""Step 13. All 8 Migliozzi patients: per-patient posteriors from the frozen v2 run (read-only) and a
normal-normal pooled estimate (same code as v2 vb2_pool.pool). The unit of replication is the patient.
"""
import numpy as np
import pandas as pd

from . import config as C

POOL_SCALE = {'beta_O': 0.5, 'beta_N': 0.5, 'log_ell': 1.0, 'share_v_O': 0.2, 'share_f_O': 0.3}
POOL_PRIOR = {'log_ell': (np.log(100.0), 0.7)}


def pool(m, s, scale, mu_prior=None, seed=11):
    """m_p ~ N(mu, s_p^2 + tau^2); mu flat (or normal prior); tau ~ half-normal(scale); exact on a tau grid.
    Returns 5/50/95 % of mu (pooled mean), tau (spread between patients) and a new patient's value."""
    rng = np.random.default_rng(seed)
    m, s = np.asarray(m, float), np.maximum(np.asarray(s, float), 1e-6)
    tau = np.linspace(0, 4 * scale, 400)
    lp, mh, vm = (np.empty_like(tau) for _ in range(3))
    for i, t in enumerate(tau):
        w = 1 / (s ** 2 + t ** 2); W, Wm = w.sum(), w @ m
        if mu_prior is not None:
            W, Wm = W + 1 / mu_prior[1] ** 2, Wm + mu_prior[0] / mu_prior[1] ** 2
        vm[i] = 1 / W; mh[i] = vm[i] * Wm
        lp[i] = -0.5 * t ** 2 / scale ** 2 + 0.5 * np.log(vm[i]) + 0.5 * np.log(w).sum() - 0.5 * (w @ (m - mh[i]) ** 2)
        if mu_prior is not None:
            lp[i] += -0.5 * (mh[i] - mu_prior[0]) ** 2 / mu_prior[1] ** 2
    p = np.exp(lp - lp.max()); p /= p.sum()
    j = rng.choice(len(tau), 4000, p=p)
    mu = rng.normal(mh[j], np.sqrt(vm[j])); new = rng.normal(mu, tau[j])
    q = lambda v: np.percentile(v, [5, 50, 95])
    return dict(mu=q(mu), tau=q(tau[j]), new=q(new), p_mu_neg=float((mu < 0).mean()))


def v2_patients(cohort='migliozzi'):
    """Per patient: mean and SD of each scalar (full model) and the held-out gain over novessel, from v2/fits."""
    rows = []
    for f in sorted((C.V2 / 'fits').glob(f'{cohort}__*__full_draws.npz')):
        pat = f.name.split('__')[1]
        z = np.load(f)
        r = dict(patient=pat)
        for k in POOL_SCALE:
            if k in z.files:
                r[k + '_m'], r[k + '_s'] = float(z[k].mean()), float(z[k].std())
        g = f.parent / f.name.replace('__full_', '__novessel_')
        if g.exists():
            dif = z['held_lpd'] - np.load(g)['held_lpd']
            r['delta_elpd_vs_novessel'], r['delta_se'] = float(dif.sum()), float(dif.std() * np.sqrt(len(dif)))
        rows.append(r)
    return pd.DataFrame(rows).set_index('patient')


def pooled(tab):
    """Pooled estimate for each scalar from a v2_patients table."""
    return {k: pool(tab[k + '_m'], tab[k + '_s'], sc, POOL_PRIOR.get(k)) for k, sc in POOL_SCALE.items()
            if k + '_m' in tab}
