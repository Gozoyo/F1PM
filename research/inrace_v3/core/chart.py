import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent)); import reg, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
T = pd.read_csv(reg.V3 / 'comparison.csv').set_index('variant')
L = [('C1now', 'C1now (chosen)'), ('C1', 'C1 lagged market'), ('benter_add', 'Benter (baseline)'), ('A3_shrink', 'A3 shrink blend'), ('D_intE', 'D interactions'), ('A3_benter', 'A3 + Benter'), ('F_circ_pass_bl', 'F circuit blend'), ('D_full', 'D full'), ('D_min', 'D minimal'), ('C_sharp', 'C sharpening only'), ('E1', 'E event overlay'), ('mkt_add', 'Kalshi, additive de-vig'), ('C_A_A3:C1now', 'C1now on arm A model'), ('B_ens_benter', 'B + Benter'), ('log_pool_add', 'Log pool'), ('market', 'Kalshi, proportional'), ('B_gbm', 'B boosting alone'), ('A3', 'A3 alone'), ('F_circ_pass', 'F alone'), ('A1', 'A1 alone'), ('v2', 'v2 alone')]
L = [(v, n) for v, n in L if v in T.index]; y = range(len(L))[::-1]; INK, MUT, GRID, BLUE, GRAY = '#0b0b0b', '#52514e', '#e4e3df', '#2a78d6', '#9a9890'
plt.rcParams.update({'font.size': 10, 'text.color': INK, 'axes.labelcolor': MUT, 'xtick.color': MUT, 'ytick.color': INK, 'axes.edgecolor': GRID, 'figure.facecolor': '#fcfcfb', 'axes.facecolor': '#fcfcfb'})
fig, ax = plt.subplots(1, 2, figsize=(13, 8), sharey=True)
for a, (m, lo, hi, t) in zip(ax, (('vs_add', 'va_lo', 'va_hi', 'Log loss minus additive-devigged Kalshi (left is better)'), ('pnl', 'pnl_lo', 'pnl_hi', 'Simulated PnL per race, 5 units per trade (right is better)'))):
    for k, (v, n) in zip(y, L):
        c = BLUE if v == 'C1now' else GRAY if T.pure_market[v] or v in ('benter_add', 'v2', 'log_pool_add') else MUT; r = T.loc[v]
        a.plot([r[lo], r[hi]], [k, k], color=c, lw=2, solid_capstyle='round'); a.plot(r[m], k, 'o', ms=8, color=c, mec='#fcfcfb', mew=1.5)
    a.axvline(0, color=MUT, lw=1); a.grid(axis='x', color=GRID); a.set_axisbelow(True); a.spines[['top', 'right', 'left']].set_visible(False); a.tick_params(length=0); a.set_title(t, loc='left', fontsize=10, color=MUT)
ax[0].set_yticks(list(y), [n for _, n in L]); ax[0].set_xlim(-.22, .46); fig.suptitle('In-race winner models, leave-one-race-out on 18 dry 2026 races (race bootstrap 95% CI)', x=.01, ha='left', fontsize=13)
fig.tight_layout(rect=(0, 0, 1, .97)); fig.savefig(reg.V3 / 'comparison.png', dpi=150)
