"""Step 8. The Bayesian model (NumPyro). Same maths as the frozen v2 model
(main/initial/experiments/ideas/VESSELBAYES_20261207/scripts/vb2_model.py); only helpers were added.

Per tile i, two latent scores:
  O_i = beta_O * S_i(ell) + gamma_O * D_i + f_O(x_i)      hypoxia latent
  N_i = beta_N * S_i(ell) + gamma_N * D_i + f_N(x_i)      stress / wound latent
  S_i(ell) : spatial+ log vessel share at kernel length ell (ell is learned, log-uniform over 15-600 um)
  D_i      : log cell density
  f        : smooth regional field (Matern-type GMRF on a 150 um grid; learned SD and range)
Readouts: count y_ig ~ NegBin(E_ig * exp(a_g + lam_g * latent_i), phi_g); O genes load on O, N genes on N.
lam_g has geometric mean 1 per group, which fixes the latent scale, so beta_O is "change in log hypoxia RNA
per SD of local vessel share".
Variance shares: share_v = var(vessel term) / var(latent); share_f = var(field) / var(latent), on training tiles.
"""
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from jax.scipy.fft import idctn

from . import config as C

ELL_WIDTH = 0.6   # Gaussian interpolation width over the ell grid (index units)


def prepare(d):
    """Add the derived arrays the model needs to an inputs dict (from features.assemble or an .npz)."""
    d = dict(d)
    nsec = int(d['nsec'])
    d['shapes'] = [tuple(int(v) for v in d[f'grid_{s}']) for s in range(nsec)]
    d['slices'] = [np.flatnonzero(d['sec'] == s) for s in range(nsec)]
    d['rna'] = 'Y' in d
    d['lam'] = [(2 - 2 * np.cos(np.pi * np.arange(ny) / ny))[:, None] + (2 - 2 * np.cos(np.pi * np.arange(nx) / nx))[None, :]
                for ny, nx in d['shapes']]
    return d


def load(path):
    z = np.load(path, allow_pickle=False)
    return prepare({k: z[k] for k in z.files})


def ell_weights(t, K):
    """Smooth weights over the K kernel lengths around continuous index t."""
    return jax.nn.softmax(-(t - jnp.arange(K)) ** 2 / (2 * ELL_WIDTH ** 2))


def _field(name, shape, lam, sd, rho_um):
    w = numpyro.sample(name, dist.Normal(0.0, 1.0).expand(list(shape)).to_event(2))
    return _field_from_w(w, lam, sd, rho_um)


def _field_from_w(w, lam, sd, rho_um):
    """GMRF field from white noise w in the DCT basis; marginal SD ~ sd, range ~ rho_um."""
    kap2 = 8.0 / (rho_um / C.FIELD_GRID) ** 2           # kappa = sqrt(8 nu) / range, nu = 1, grid units
    spec = (1.0 / (kap2 + lam)).at[0, 0].set(0.0)        # remove the constant mode
    return sd * idctn(spec * w, norm='ortho') / jnp.sqrt(jnp.sum(spec ** 2) / (spec.size - 1))


def model(d, use_vessel=True, use_field=True, train=None):
    U, K = d['S'].shape
    sec = jnp.asarray(d['sec']); nsec = len(d['shapes'])
    tr = jnp.ones(U, bool) if train is None else jnp.asarray(train)
    groups = (0, 1) if d['rna'] and (d['ngroup'] == 1).any() else (0,)
    latent = {}
    for gname in groups:
        tag = 'O' if gname == 0 else 'N'
        L = jnp.zeros(U)
        if use_vessel:
            if 't_ell' not in latent:
                t = numpyro.sample('t_ell', dist.Uniform(0.0, K - 1.0))
                wk = ell_weights(t, K)
                latent['t_ell'] = jnp.asarray(d['S']) @ wk
                numpyro.deterministic('log_ell', jnp.log(jnp.asarray(d['ell'])) @ wk)
            b = numpyro.sample(f'beta_{tag}', dist.Normal(0.0, 1.0))
            vterm = b * latent['t_ell']
            L = L + vterm
        g = numpyro.sample(f'gamma_{tag}', dist.Normal(0.0, 1.0))
        L = L + g * jnp.asarray(d['D'])
        if use_field:
            sd = numpyro.sample(f'sdf_{tag}', dist.HalfNormal(1.0))
            rho = numpyro.sample(f'rho_{tag}', dist.LogNormal(jnp.log(600.0), 0.6))
            parts = [_field(f'w_{tag}_{s}', d['shapes'][s], jnp.asarray(d['lam'][s]), sd, rho).ravel()[jnp.asarray(d['cell'][d['slices'][s]])]
                     for s in range(nsec)]
            fterm = jnp.concatenate(parts)
            L = L + fterm
        numpyro.deterministic(f'lat_{tag}', L)
        m = tr.astype(jnp.float32); n = m.sum()
        var = lambda v: jnp.sum(m * (v - jnp.sum(m * v) / n) ** 2) / n
        vt = var(L)
        if use_vessel:
            numpyro.deterministic(f'share_v_{tag}', var(vterm) / vt)
        if use_field:
            numpyro.deterministic(f'share_f_{tag}', var(fterm) / vt)
        latent[tag] = L
    grp = np.asarray(d['ngroup']); G = len(grp)
    eta = numpyro.sample('eta', dist.Normal(0.0, 0.5).expand([G]).to_event(1))
    lam = jnp.zeros(G)
    for gname in groups:
        idx = np.flatnonzero(grp == gname)
        lam = lam.at[idx].set(jnp.exp(eta[idx] - eta[idx].mean()))
    a = numpyro.sample('a', dist.Normal(0.0, 1.0).expand([nsec, G]).to_event(2))
    Lmat = jnp.where(jnp.asarray(grp)[None, :] == 0, latent['O'][:, None], latent.get('N', latent['O'])[:, None])
    lin = a[sec] + lam[None, :] * Lmat
    phi = numpyro.sample('phi', dist.LogNormal(jnp.log(10.0), 1.0).expand([G]).to_event(1))
    numpyro.sample('y', dist.NegativeBinomial2(jnp.asarray(d['E']) * jnp.exp(lin), phi[None, :]).mask(tr[:, None]).to_event(2),
                   obs=None if d.get('_sim') else jnp.asarray(d['Y']))


def unit_loglik(d, samples, idx):
    """log p(all readout genes of tile i | draw), for tiles idx; returns (draws, len(idx))."""
    grp = np.asarray(d['ngroup']); sec = d['sec'][idx]
    eta = samples['eta']
    lam = np.zeros_like(eta)
    for gname in np.unique(grp):
        j = np.flatnonzero(grp == gname)
        lam[:, j] = np.exp(eta[:, j] - eta[:, j].mean(1, keepdims=True))
    LO = samples['lat_O'][:, idx]
    LN = samples['lat_N'][:, idx] if 'lat_N' in samples else LO
    Lm = np.where(grp[None, None, :] == 0, LO[:, :, None], LN[:, :, None])
    lin = samples['a'][:, sec, :] + lam[:, None, :] * Lm
    mu = d['E'][idx][None] * np.exp(lin)
    ll = dist.NegativeBinomial2(jnp.asarray(mu), jnp.asarray(samples['phi'][:, None, :])).log_prob(jnp.asarray(d['Y'][idx][None]))
    return np.asarray(ll.sum(-1))


def field_grid_mean(d, samples, tag='O'):
    """Posterior mean of the regional field on its 150 um grid (single-section inputs)."""
    assert len(d['shapes']) == 1
    lam = jnp.asarray(d['lam'][0])
    f = lambda w, sd, rho: _field_from_w(w, lam, sd, rho)
    return np.asarray(jax.vmap(f)(jnp.asarray(samples[f'w_{tag}_0']), jnp.asarray(samples[f'sdf_{tag}']),
                                  jnp.asarray(samples[f'rho_{tag}'])).mean(0))


def terms(S, D, cell, chains, field_grid=None, tag='O'):
    """Posterior-mean vessel, density and field terms of a latent at any tiles (e.g. all tiles, not only the
    fitted ones). S, D, cell as built by features.py for those tiles."""
    ch = {k: np.asarray(v).ravel() for k, v in chains.items()}
    out = dict(density=ch[f'gamma_{tag}'].mean() * D)
    if f'beta_{tag}' in ch:
        W = np.asarray(jax.vmap(lambda t: ell_weights(t, S.shape[1]))(jnp.asarray(ch['t_ell'])))   # draws x K
        out['vessel'] = ((ch[f'beta_{tag}'][:, None] * W).mean(0)) @ S.T
    if field_grid is not None:
        out['field'] = field_grid.ravel()[cell]
    out['total'] = sum(out.values())
    return out


def prior_field(shape, sd=1.0, rho_um=600.0, seed=0):
    """One draw of the regional field on a grid of `shape`, to see what the prior allows."""
    ny, nx = shape
    lam = (2 - 2 * np.cos(np.pi * np.arange(ny) / ny))[:, None] + (2 - 2 * np.cos(np.pi * np.arange(nx) / nx))[None, :]
    w = np.random.default_rng(seed).standard_normal(shape)
    return np.asarray(_field_from_w(jnp.asarray(w), jnp.asarray(lam), sd, rho_um))
