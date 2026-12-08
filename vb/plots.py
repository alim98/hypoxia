"""Figures for every step. Each function draws on a matplotlib Axes (or makes one) and returns it."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Rectangle

from . import config as C
from .vessels import kernel_share

GROUP_COLOR = {'malignant': '#c8c8c8', 'other': '#6baed6', 'vessel': '#d62728'}
plt.rcParams.update({'figure.dpi': 110, 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})


def _ax(ax, size=(6, 5)):
    return ax if ax is not None else plt.subplots(figsize=size)[1]


def cell_group(cells):
    return np.where(cells.cell_type == C.VESSEL, 'vessel',
                    np.where(cells.cell_type.isin(C.MALIGNANT), 'malignant', 'other'))


def _scalebar(ax, um):
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    ax.plot([x0 + 0.05 * (x1 - x0), x0 + 0.05 * (x1 - x0) + um], [y0 + 0.05 * (y1 - y0)] * 2, 'k-', lw=3)
    ax.text(x0 + 0.05 * (x1 - x0) + um / 2, y0 + 0.07 * (y1 - y0), f'{um:g} µm', ha='center', va='bottom')


def tissue_map(cells, ax=None, box=None, s=0.05, title=''):
    """All cells: malignant (grey), vessel (red), other (blue). box = (x0, y0, size) marks a zoom window."""
    ax = _ax(ax, (7, 7)); g = cell_group(cells)
    for name in ('malignant', 'other', 'vessel'):
        m = g == name
        ax.scatter(cells.x[m], cells.y[m], s=s * (4 if name == 'vessel' else 1), c=GROUP_COLOR[name], lw=0,
                   rasterized=True, label=f'{name} ({m.sum():,})')
    if box:
        ax.add_patch(Rectangle(box[:2], box[2], box[2], fill=False, ec='k', lw=1.5))
    ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title)
    ax.legend(markerscale=30, loc='upper right', fontsize=8, frameon=True)
    _scalebar(ax, 1000)
    return ax


def zoom(cells, box, ax=None, color=None, cmap='magma', s=8, title=''):
    """Cells inside box = (x0, y0, size). color: per-cell values (same length as cells) instead of groups."""
    ax = _ax(ax, (6, 6)); x0, y0, w = box
    m = ((cells.x >= x0) & (cells.x < x0 + w) & (cells.y >= y0) & (cells.y < y0 + w)).to_numpy()
    c = cells[m]
    if color is None:
        g = cell_group(c)
        for name in ('malignant', 'other', 'vessel'):
            k = g == name
            ax.scatter(c.x[k], c.y[k], s=s * (1.6 if name == 'vessel' else 1), c=GROUP_COLOR[name], lw=0, label=name)
        ax.legend(markerscale=2, fontsize=8, loc='upper right')
    else:
        v = np.asarray(color)[m]; o = np.argsort(v)
        sc = ax.scatter(c.x.to_numpy()[o], c.y.to_numpy()[o], s=s, c=v[o], cmap=cmap, lw=0,
                        vmax=np.percentile(v, 99) if v.max() > 0 else 1)
        plt.colorbar(sc, ax=ax, shrink=0.7)
    ax.set_xlim(x0, x0 + w); ax.set_ylim(y0, y0 + w); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title); _scalebar(ax, 100)
    return ax


def marker_dotplot(tab, genes, ax=None):
    """Dot size = % of cells with >= 1 count; colour = mean log expression. Rows = cell types."""
    ax = _ax(ax, (0.55 * len(genes) + 2.5, 5))
    order = tab.groupby('cell_type').mean_log_expr.mean().sort_values().index
    t = tab.set_index(['cell_type', 'gene'])
    for i, ct in enumerate(order):
        for j, g in enumerate(genes):
            r = t.loc[(ct, g)]
            sc = ax.scatter(j, i, s=3 + 4 * r.pct_expressing, c=[r.mean_log_expr], cmap='Reds', vmin=0,
                            vmax=tab.mean_log_expr.max(), edgecolor='#666666', lw=0.3)
    ax.set_xticks(range(len(genes)), genes, rotation=60, ha='right'); ax.set_yticks(range(len(order)), order)
    for lab in ax.get_yticklabels():
        if lab.get_text() == C.VESSEL:
            lab.set_color(GROUP_COLOR['vessel']); lab.set_fontweight('bold')
    plt.colorbar(sc, ax=ax, shrink=0.6, label='mean log(1 + counts per 1,000)')
    for p in (10, 50, 100):
        ax.scatter([], [], s=3 + 4 * p, c='w', edgecolor='#666666', label=f'{p} %')
    ax.legend(title='% cells', loc='upper left', bbox_to_anchor=(1.25, 1), frameon=False, labelspacing=1.5)
    return ax


def kernel_schematic(cells, point, ells=(25, 100, 300), ax=None):
    """How 'vessel share' is computed around one tile centre: Gaussian circles of radius ell."""
    w = 2.4 * max(ells)
    ax = zoom(cells, (point[0] - w / 2, point[1] - w / 2, w), ax=ax, s=3)
    v = cells[cells.cell_type == C.VESSEL][['x', 'y']].to_numpy(); a = cells[['x', 'y']].to_numpy()
    near = (np.abs(a - point) < w).all(1)
    for e, col in zip(ells, ('#1a9850', '#fdae61', '#542788')):
        sh = kernel_share(np.asarray(point), v[(np.abs(v - point) < w).all(1)], a[near], e)
        ax.add_patch(Circle(point, e, fill=False, ec=col, lw=2, label=f'ell = {e} µm: vessel share {100 * sh:.1f} %'))
    ax.plot(*point, 'k+', ms=12, mew=2)
    ax.legend(fontsize=8, loc='lower right')
    ax.set_title('vessel share = Gaussian-weighted vessel cells / all cells')
    return ax


def _log_ticks(ax, ticks):
    ax.set_xscale('log'); ax.minorticks_off()
    ax.set_xticks(ticks, [f'{t:g}' for t in ticks])


def tile_image(tiles, v, ax=None, title='', cmap='RdBu_r', center=True, label='', vmax=None, bar=1000):
    """Value per 50 µm tile as an image (tissue without tiles is white). vmax fixes the colour range;
    bar = scale-bar length (µm)."""
    ax = _ax(ax, (6, 6))
    tx, ty, v = tiles.tx.to_numpy(), tiles.ty.to_numpy(), np.asarray(v, float)
    img = np.full((ty.max() - ty.min() + 1, tx.max() - tx.min() + 1), np.nan)
    img[ty - ty.min(), tx - tx.min()] = v
    lo, hi = np.nanpercentile(v, [2, 98])
    if center:
        hi = max(abs(lo), abs(hi)) if vmax is None else vmax; lo = -hi
    elif vmax is not None:
        hi = vmax
    im = ax.imshow(img, origin='lower', cmap=cmap, vmin=lo, vmax=hi, interpolation='nearest',
                   extent=[tx.min() * C.TILE, (tx.max() + 1) * C.TILE, ty.min() * C.TILE, (ty.max() + 1) * C.TILE])
    plt.colorbar(im, ax=ax, shrink=0.7, label=label)
    ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title)
    _scalebar(ax, bar)
    return ax


def points(x, y, v, ax=None, title='', label='', cmap='RdBu_r', s=6):
    """Values at points (e.g. held-out tiles), colour range symmetric around 0."""
    ax = _ax(ax, (6, 6)); hi = np.nanpercentile(np.abs(v), 98)
    sc = ax.scatter(x, y, c=v, s=s, cmap=cmap, vmin=-hi, vmax=hi, lw=0)
    plt.colorbar(sc, ax=ax, shrink=0.7, label=label)
    ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title)
    _scalebar(ax, 1000)
    return ax


def distance_curve(df, ax=None):
    ax = _ax(ax, (5.5, 3.8))
    ax.fill_between(df.mid, df.lo, df.hi, color='#f47230', alpha=0.25, lw=0)
    ax.plot(df.mid, df.rel, 'o-', color='#f47230')
    ax.axhline(1, color='#666666', ls='--', lw=0.8)
    ax.set_xlabel('distance from malignant cell to nearest vessel cell (µm)')
    ax.set_ylabel('hypoxia RNA, relative to section average')
    ax.set_title('Hypoxia rises with distance from vessels (90 % interval, block bootstrap)')
    return ax


def kernel_correlation(curves, ax=None):
    """curves: {label: DataFrame(ell, lo, r, hi)} from baseline.kernel_correlation."""
    ax = _ax(ax, (5.5, 3.8))
    for (lab, df), col in zip(curves.items(), ('#257de0', '#00b894', '#f47230')):
        ax.fill_between(df.ell, df.lo, df.hi, color=col, alpha=0.2, lw=0)
        ax.plot(df.ell, df.r, 'o-', color=col, label=lab)
    ax.axhline(0, color='#666666', lw=0.8); _log_ticks(ax, [15, 30, 60, 100, 200, 400, 600])
    ax.set_xlabel('kernel length ell (µm)'); ax.set_ylabel('correlation with tile hypoxia')
    ax.legend(fontsize=8)
    return ax


def corr_heatmap(R, genes, n_O, ax=None):
    ax = _ax(ax, (6.5, 5.5))
    im = ax.imshow(R, cmap='RdBu_r', vmin=-0.6, vmax=0.6)
    ax.set_xticks(range(len(genes)), genes, rotation=90); ax.set_yticks(range(len(genes)), genes)
    ax.axhline(n_O - 0.5, color='k'); ax.axvline(n_O - 0.5, color='k')
    plt.colorbar(im, ax=ax, shrink=0.7, label='correlation over tiles')
    ax.set_title('gene-gene correlation over tiles (O genes top-left, N genes bottom-right)')
    return ax


def trace(res, keys, axs):
    for k, ax in zip(keys, axs):
        v = res['chains'][k]
        v = np.exp(v) if k == 'log_ell' else v
        for c in range(v.shape[0]):
            ax.plot(v[c], lw=0.6, alpha=0.8, label=f'chain {c + 1}')
        ax.set_title(f"{'ell (µm)' if k == 'log_ell' else k}: R-hat {res['info']['rhat'].get(k, np.nan):.3f}, "
                     f"ESS {res['info']['ess'].get(k, np.nan):.0f}", fontsize=9)
        ax.set_xlabel('draw')
    axs[0].legend(fontsize=7)


def posterior(v, ax, title, xlabel=''):
    """Histogram of posterior draws v; title gives the median [90 % interval]."""
    v = np.asarray(v).ravel()
    ax.hist(v, bins=40, color='#f47230', alpha=0.7)
    lo, md, hi = np.percentile(v, [5, 50, 95])
    for q in (lo, hi):
        ax.axvline(q, color='k', ls='--', lw=0.8)
    ax.set_title(f'{title}\n{md:.3g} [{lo:.3g}, {hi:.3g}]', fontsize=9); ax.set_xlabel(xlabel); ax.set_yticks([])


def recovery(truth, post, keys, axs):
    """S0: planted value (x) against posterior median and 90 % interval (y)."""
    for k, ax in zip(keys, axs):
        if k not in truth:
            ax.set_visible(False); continue
        t, (lo, md, hi) = truth[k], np.percentile(post[k], [5, 50, 95])
        ok = lo <= t <= hi
        ax.errorbar([0], [md], yerr=[[md - lo], [hi - md]], fmt='o', color='#1a9850' if ok else '#d62728', capsize=4)
        ax.axhline(t, color='k', ls='--', lw=1, label='planted')
        ax.set_xticks([]); ax.set_title(f"{k}: {'recovered' if ok else 'missed'}", fontsize=9); ax.legend(fontsize=7)


def forest(tab, key, ax, pooled=None, highlight=C.PATIENT, extra=None, xlabel=''):
    """Per patient mean +- 1.64 SD (normal approx. of the posterior), pooled mean, optional extra point."""
    tf = (np.exp if key == 'log_ell' else (lambda z: z))
    pats = list(tab.index)
    for i, p in enumerate(pats):
        m, s = tab.loc[p, key + '_m'], tab.loc[p, key + '_s']
        col = '#d62728' if p == highlight else '#444444'
        ax.plot(tf(np.array([m - 1.64 * s, m + 1.64 * s])), [i, i], color=col, lw=2)
        ax.plot(tf(m), i, 'o', color=col)
    if extra is not None:
        ax.plot(extra[1], pats.index(extra[0]) + 0.3, 'D', color='#257de0', ms=5)
    if pooled is not None:
        lo, md, hi = tf(pooled['mu'])
        ax.axvspan(lo, hi, color='#f47230', alpha=0.2, lw=0); ax.axvline(md, color='#f47230', lw=1.5)
    ax.set_yticks(range(len(pats)), pats); ax.set_xlabel(xlabel)
    if key == 'log_ell':
        _log_ticks(ax, [15, 30, 60, 100, 200, 400])
    if key.startswith('beta'):
        ax.axvline(0, color='#666666', lw=0.8, ls='--')
