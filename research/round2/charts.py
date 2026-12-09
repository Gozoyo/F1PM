"""PNG charts for the three experiments (dot + 95% CI, one hue, zero line). python charts.py form|scen|mech"""
import sys, json; from pathlib import Path
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = Path(__file__).resolve().parent; INK, MUT, GRID, BLUE, GRAY, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#2a78d6', '#9a9890', '#fcfcfb'
plt.rcParams.update({'font.size': 10, 'text.color': INK, 'axes.labelcolor': MUT, 'xtick.color': MUT, 'ytick.color': INK, 'axes.edgecolor': GRID, 'figure.facecolor': SURF, 'axes.facecolor': SURF})


def forest(ax, names, m, lo, hi, hl, title, notes=None):
    y = np.arange(len(names))[::-1]
    for k, n, a, b, c in zip(y, names, m, lo, hi):
        col = BLUE if n in hl else GRAY
        if np.isfinite(b): ax.plot([b, c], [k, k], color=col, lw=2, solid_capstyle='round')
        ax.plot(a, k, 'o', ms=8, color=col, mec=SURF, mew=1.5)
    ax.axvline(0, color=MUT, lw=1); ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5)); ax.grid(axis='x', color=GRID); ax.set_axisbelow(True); ax.spines[['top', 'right', 'left']].set_visible(False); ax.tick_params(length=0); ax.set_yticks(y, names); ax.set_title(title, loc='left', fontsize=10, color=MUT)


def save(fig, p, t): fig.suptitle(t, x=.01, ha='left', fontsize=12.5); fig.tight_layout(rect=(0, 0, 1, .96)); fig.savefig(p, dpi=150); plt.close(fig)


m = sys.argv[1]
if m == 'form':
    T = pd.read_csv(R / 'form/table_rolling.csv'); T = T[T.variant != 'B0'].sort_values('dLL'); K = pd.read_csv(R / 'form/table_kalshi2026.csv'); K = K[K.set == 'all22'].set_index('variant')
    L = list(T.variant); fig, ax = plt.subplots(1, 2, figsize=(13, 8)); forest(ax[0], L, T.dLL, T.lo, T.hi, {'DF4', 'NESTED'}, 'Winner log loss minus current baseline B0, 82 races 2023-26 (left = better)')
    Q = K.loc[L]; forest(ax[1], L, Q.model_vs_add, Q.model_vs_add_lo, Q.model_vs_add_hi, {'DF4', 'NESTED'}, 'Model alone minus Kalshi (additive de-vig), 22 races of 2026'); save(fig, R / 'form/form_variants.png', 'Form features at T1: driver form helps vs the baseline, nothing beats Kalshi')
    P = pd.read_csv(R / 'form/per_race_2026.csv'); o = P.race.drop_duplicates().tolist(); fig, ax = plt.subplots(figsize=(11, 4.6))
    for v, c, lab in (('B0', GRAY, 'B0 (current features)'), ('DF4', BLUE, 'DF4 (driver form)')): z = P[P.variant == v].set_index('race').loc[o]; y = (z.model - z.mkt_add).cumsum().values; ax.plot(range(len(o)), y, color=c, lw=2); ax.text(len(o) - .8, y[-1], lab, va='center', color=INK, fontsize=9)
    ax.axhline(0, color=MUT, lw=1); ax.set_xticks(range(len(o)), o, rotation=60, fontsize=8); ax.set_xlim(-.5, len(o) + 4); ax.grid(axis='y', color=GRID); ax.spines[['top', 'right', 'left']].set_visible(False); ax.tick_params(length=0); ax.set_title('Cumulative log loss minus Kalshi (additive de-vig); below 0 = model ahead', loc='left', fontsize=10, color=MUT); save(fig, R / 'form/cumulative_2026.png', '2026: the early lead of the model was given back in the last races')
if m == 'scen':
    S = pd.read_csv(R / 'scenarios/scenarios.csv'); S = S[(~S.scenario.str.startswith(('winner', 'favourite won', 'favourite lost', 'without', 'pole team'))) & (S.n >= 3)]; names = [f'{a} (n={b})' for a, b in zip(S.scenario, S.n)]
    fig, ax = plt.subplots(1, 2, figsize=(13, 8), sharey=True); hl = {n for n, v in zip(names, S.verdict) if v.startswith('strong')}; forest(ax[0], names, S.B0_vs_add, S.lo, S.hi, hl, 'B0 model minus Kalshi (left = model better; blue = CI excludes 0)'); forest(ax[1], names, S.pool_vs_add, S.pool_lo, S.pool_hi, {n for n, b, c in zip(names, S.pool_lo, S.pool_hi) if b > 0 or c < 0}, '0.5/0.5 log pool minus Kalshi'); save(fig, R / 'scenarios/scenario_splits.png', 'Where the T1 model beats Kalshi, 2026 (race bootstrap 95% CI; ~25 splits, so about one false hit is expected)')
    C = pd.read_csv(R / 'scenarios/calibration_by_slot.csv'); C = C[C.basis == 'quali']; x = np.arange(len(C)); fig, ax = plt.subplots(figsize=(9, 4.8)); ax.bar(x - .2, C.hist_rate, .34, color=GRAY, label='won 2023-25 (70 races)'); ax.bar(x + .2, C.rate26, .34, color=BLUE, label='won 2026 (22 races)')
    ax.errorbar(x - .2, C.hist_rate, [C.hist_rate - C.hist_lo, C.hist_hi - C.hist_rate], fmt='none', ecolor=MUT, lw=1); ax.errorbar(x + .2, C.rate26, [C.rate26 - C.lo26, C.hi26 - C.rate26], fmt='none', ecolor=MUT, lw=1)
    for k, p in zip(x, C.price_add): ax.plot([k - .42, k + .42], [p, p], color=INK, lw=2); ax.text(k + .44, p, f'{p:.2f}', fontsize=9, va='center')
    ax.plot([], [], color=INK, lw=2, label='Kalshi T1 price 2026 (additive de-vig)'); ax.set_xticks(x, C.slot); ax.legend(frameon=False); ax.grid(axis='y', color=GRID); ax.set_axisbelow(True); ax.spines[['top', 'right', 'left']].set_visible(False); ax.tick_params(length=0); ax.set_xlabel('qualifying position'); save(fig, R / 'scenarios/calibration_by_slot.png', 'Pole won more often than Kalshi priced; P3-P6 less often (95% Wilson intervals)')
if m == 'mech':
    J = json.loads((R / 'inrace_mech/results.json').read_text())['variants']; V = json.loads((R / 'inrace_mech/dev.json').read_text()); n = [k for k in V if k != 'A3']; fig, ax = plt.subplots(1, 3, figsize=(16, 6)); forest(ax[0], n, [V[k]['d']['mean'] for k in n], [V[k]['d']['lo'] for k in n], [V[k]['d']['hi'] for k in n], {k for k in n if V[k]['d']['hi'] < 0 or V[k]['d']['lo'] > 0}, '2023-25 development: log loss minus A3 (56 races)')
    n = [k for k in J if 'vs_base' in J[k]]; forest(ax[1], n, [J[k]['vs_base']['mean'] for k in n], [J[k]['vs_base']['lo'] for k in n], [J[k]['vs_base']['hi'] for k in n], {k for k in n if J[k]['verdict'] != 'neutral'}, '2026 LORO: minus the same model without it (18 races)')
    n = list(J); forest(ax[2], n, [J[k]['vs_mkt_add']['mean'] for k in n], [J[k]['vs_mkt_add']['lo'] for k in n], [J[k]['vs_mkt_add']['hi'] for k in n], {k for k in n if J[k]['vs_mkt_add']['hi'] < 0}, '2026 LORO: minus Kalshi (additive de-vig)'); save(fig, R / 'inrace_mech/mechanisms.png', 'In-race mechanisms: left = better, blue = 95% CI excludes 0')
