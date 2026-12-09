"""PNG charts from p1_results.json / p2_results.json"""
from mlcommon import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
BLUE, ORANGE, AQUA, GRAY, INK, INK2 = '#257de0', '#f47230', '#00b894', '#9c9c9c', '#191919', '#666666'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': GRAY, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False})


def forest(ax, names, m, lo, hi, color, title, xlabel):
    y = np.arange(len(names))[::-1]; ax.axvline(0, color=GRAY, lw=1)
    ax.hlines(y, lo, hi, color=color, lw=2); ax.plot(m, y, 'o', color=color, ms=6, mec='white', mew=1.5)
    ax.set_yticks(y); ax.set_yticklabels(names); ax.set_title(title, loc='left', color=INK, fontsize=10); ax.set_xlabel(xlabel); ax.grid(axis='x', color='#e6e6e6', lw=.6)


def p1():
    R = json.loads((ML / 'p1_results.json').read_text()); T = {r['variant']: r for r in R['rolling']}; K = {(r['variant'], r['set']): r for r in R['kalshi']}
    V = [v for v in T if v != 'DF4']; fig, ax = plt.subplots(1, 3, figsize=(14, 5.2))
    forest(ax[0], V, [T[v]['vsDF4'] for v in V], [T[v]['vsDF4_lo'] for v in V], [T[v]['vsDF4_hi'] for v in V], BLUE, 'Rolling 2023-26 (82 races): vs DF4', 'winner log-loss difference (<0 = better than DF4)')
    V2 = V + ['MR26', 'MRpre']; V2 = [v for v in V2 if v != 'B0'] + ['B0']
    forest(ax[1], V2, [K[(v, 'all22')]['vs_add'] for v in V2], [K[(v, 'all22')]['lo'] for v in V2], [K[(v, 'all22')]['hi'] for v in V2], ORANGE, '2026 (22): model alone vs Kalshi add', '<0 = better than market')
    forest(ax[2], V2, [K[(v, 'all22')]['pool_vs_add'] for v in V2], [K[(v, 'all22')]['pool_lo'] for v in V2], [K[(v, 'all22')]['pool_hi'] for v in V2], AQUA, '2026 (22): 0.5/0.5 pool vs Kalshi add', '<0 = better than market')
    fig.tight_layout(); fig.savefig(ML / 'p1_forest.png', dpi=150); plt.close(fig)
    C = [r for r in R['calib'] if r['set'] == '2026']; S = [r['slot'] for r in C]; x = np.arange(len(S)); fig, a = plt.subplots(figsize=(7, 3.8)); w = .16
    for k, (v, col, lab) in enumerate((('actual', INK, 'actual win share'), ('mkt_add', GRAY, 'Kalshi add'), ('B0', BLUE, 'B0'), ('XGB', ORANGE, 'XGB'), ('RK_pair', AQUA, 'RK_pair'))):
        a.bar(x + (k - 2) * w, [r[v] for r in C], w * .9, color=col, label=lab)
    a.set_xticks(x); a.set_xticklabels(S); a.set_ylabel('mean P per race (sum over cars in slot)'); a.set_title('2026 calibration by qualifying slot (22 races)', loc='left', color=INK, fontsize=10); a.legend(frameon=False, ncol=5, fontsize=8); a.grid(axis='y', color='#e6e6e6', lw=.6)
    fig.tight_layout(); fig.savefig(ML / 'p1_calib.png', dpi=150); plt.close(fig)


def p2():
    R = json.loads((ML / 'p2_results.json').read_text())['variants']; V = [v for v in ['GBR', 'GBR_noA3', 'GBR_pre', 'C1now', 'benter_add', 'A3_shrink', 'market', 'A3'] if v in R]
    fig, ax = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for a, (k, ttl, col) in zip(ax, (('all', 'all minutes (18 races)', BLUE), ('first5', 'first 5 minutes', ORANGE), ('rest', 'after minute 5', AQUA))):
        g = (lambda v: R[v]['vs_add']) if k == 'all' else (lambda v: R[v]['splits'][k]['vs_add'])
        forest(a, V, [g(v)['mean'] for v in V], [g(v)['lo'] for v in V], [g(v)['hi'] for v in V], col, ttl, 'log-loss vs mkt_add (<0 = better)')
    fig.tight_layout(); fig.savefig(ML / 'p2_inrace.png', dpi=150); plt.close(fig)


if __name__ == '__main__':
    p1()
    if (ML / 'p2_results.json').exists(): p2()
