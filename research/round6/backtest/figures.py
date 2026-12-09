"""PNG figures from results.json (white background, labelled axes, units)."""
import json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
import guard  # noqa
R = json.load(open('results.json', encoding='utf8'))
C = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#6a4ce2']; INK = '#191919'; INK2 = '#666666'
plt.rcParams.update({'font.size': 11, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white', 'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': .8, 'legend.frameon': False})


def ci(ax, y, b, col, lab=None, mk='o'):
    a = b['all']; ax.errorbar([a['mean']], [y], xerr=[[a['mean'] - a['lo']], [a['hi'] - a['mean']]], fmt=mk, color=col, ms=8, capsize=3, lw=2, label=lab)


# 1 windows
P = R['part1_windows']
fig, axs = plt.subplots(1, 2, figsize=(10, 4.6), gridspec_kw=dict(width_ratios=[1.1, 1]))
ax = axs[0]; labs = ['T0 (−72 h)\n2026 only', 'T1 (quali+1 h)', 'T1 + 12 h', 'Start − 1 h', 'Lights-out']
for i, w in enumerate(['T0', 'T1', 'T12', 'H1', 'LO']):
    ci(ax, i + .15, P[f'pre_{w}_pool']['s'], C[0], 'market-anchored π (log pool)' if i == 0 else None)
    ci(ax, i - .15, P[f'pre_{w}_model']['s'], C[1], 'model-only π (DF4)' if i == 0 else None, 's')
ax.set_yticks(range(5)); ax.set_yticklabels(labs); ax.invert_yaxis(); ax.axvline(0, color=INK2, lw=1); ax.set_xlabel(r'P&L per race (\$, flat \$10 bets), 95% CI'); ax.set_title('Pre-race windows (46 races)', loc='left', fontsize=12)
ax.legend(loc='upper center', bbox_to_anchor=(.5, -.16), ncol=2, fontsize=9)
ax = axs[1]; rows = [('in_exp_min0-3', 'Min 0–3, expanding\n(13 races)'), ('in_exp_anymin', 'Any minute, expanding\n(13 races)'), ('in_loro_min0-3', 'Min 0–3, LORO\n(18 races)'), ('in_loro_anymin', 'Any minute, LORO\n(18 races)')]
for i, (k, l) in enumerate(rows):
    ci(ax, i + .15, P[f'{k}_pool']['s'], C[0]); ci(ax, i - .15, P[f'{k}_model']['s'], C[1], mk='s')
ax.set_yticks(range(4)); ax.set_yticklabels([l for _, l in rows]); ax.invert_yaxis(); ax.axvline(0, color=INK2, lw=1); ax.set_xlabel(r'P&L per race (\$, flat \$10 bets), 95% CI'); ax.set_title('In-race windows (2026, dry)', loc='left', fontsize=12)
fig.tight_layout(); fig.savefig('fig1_windows.png', dpi=200); plt.close(fig)

# 2 sizing
SP = R['sizing_paths']; n = len(SP['flat10_nocap']); x = np.arange(n); i25 = R['equity']['years'].count(2025)
fig, axs = plt.subplots(1, 3, figsize=(14, 4.4))
for ax, cap, tt in ((axs[0], 'nocap', 'No per-race cap'), (axs[1], 'cap5', '5% per-race cap')):
    for c, (k, l) in zip(C, [('flat10', 'flat $10'), ('flat1pct', 'flat 1%'), ('kelly_1', 'full Kelly'), ('kelly_1/2', '½ Kelly'), ('kelly_1/4', '¼ Kelly'), ('kelly_1/8', '⅛ Kelly')]):
        ax.plot(x, SP[f'{k}_{cap}'], color=c, lw=2, label=l)
    ax.set_yscale('log'); ax.axvline(i25, color=INK2, ls=':', lw=1); ax.text(i25 + .5, .02, '2026 →', color=INK2, fontsize=9, transform=ax.get_xaxis_transform())
    ax.set_xlabel('Race number (2025 → 2026)'); ax.set_ylabel('Wealth ($, log scale)'); ax.set_title(tt, loc='left', fontsize=12)
axs[0].legend(fontsize=9, loc='upper left')
ax = axs[2]; GC = R['part2_edge_error']['growth_curve']
for c, cap, l in ((C[0], 'nocap', 'no cap'), (C[1], 'cap5', '5% cap')):
    ax.plot([g['f'] for g in GC[cap]], [g['mean_log_growth'] * 100 for g in GC[cap]], 'o-', color=c, lw=2, ms=5, label=l)
ax.axhline(0, color=INK2, lw=1); ax.set_xlabel('Kelly fraction'); ax.set_ylabel('Mean log growth per race (%)'); ax.set_title('Ex-post growth vs fraction (in-sample)', loc='left', fontsize=12); ax.legend(fontsize=9)
fig.tight_layout(); fig.savefig('fig2_sizing.png', dpi=200); plt.close(fig)

# 3 overlays
O = R['part3_overlays']; ks = ['no_race_cap', 'no_contract_cap', 'no_pole_stop', 'no_researcher_veto', 'no_event_freeze', 'no_hedge', 'no_last10', 'no_inrace_component']
lab = ['per-race cap 5%', 'per-contract cap 2%', 'pole stop (calib. gap)', 'researcher veto', 'event freeze / cancel', '+15-pt half-sell hedge', 'no trades last 10 min', 'in-race component']
fig, ax = plt.subplots(figsize=(7.5, 4.6))
for i, k in enumerate(ks): ci(ax, i, O[k]['full_minus']['pnl'], C[0])
ax.set_yticks(range(len(ks))); ax.set_yticklabels(lab); ax.invert_yaxis(); ax.axvline(0, color=INK2, lw=1)
ax.set_xlabel('Full minus (full without overlay): $ per race, 95% CI'); ax.set_title('Marginal value of each overlay (46 races)', loc='left', fontsize=12)
fig.tight_layout(); fig.savefig('fig3_overlays.png', dpi=200); plt.close(fig)

# 4 equity, 5 drawdown
E = R['equity']; x = np.arange(len(E['full']))
S = [('full', 'Full strategy', C[0], '-'), ('no_gates', 'No gates (¼ Kelly, no caps/overlays)', C[1], '-'), ('market_only', 'Market-only π', C[2], '-'), ('full_loro_inrace', 'Full, LORO in-race model (not rolling)', C[0], ':')]
fig, ax = plt.subplots(figsize=(8, 4.6))
for k, l, c, ls in S: ax.plot(x, E[k], color=c, ls=ls, lw=2, label=l)
ax.axvline(i25, color=INK2, ls=':', lw=1); ax.text(i25 + .5, ax.get_ylim()[1] * .95, '2026 →', color=INK2, fontsize=9, va='top'); ax.text(.5, ax.get_ylim()[1] * .95, '2025', color=INK2, fontsize=9, va='top')
ax.set_xlabel('Race number (race order, 2025 → 2026)'); ax.set_ylabel('Wealth ($)'); ax.set_title('Equity curves, $1,000 start', loc='left', fontsize=12); ax.legend(fontsize=9, loc='upper left', bbox_to_anchor=(0, .9))
fig.tight_layout(); fig.savefig('fig4_equity.png', dpi=200); plt.close(fig)
fig, ax = plt.subplots(figsize=(8, 4.8))
for k, l, c, ls in S:
    w = np.array(E[k]); pk = np.maximum.accumulate(w); ax.plot(x, -100 * (pk - w) / pk, color=c, ls=ls, lw=2, label=l)
ax.axvline(i25, color=INK2, ls=':', lw=1); ax.set_xlabel('Race number (race order, 2025 → 2026)'); ax.set_ylabel('Drawdown from peak (%)'); ax.set_title('Drawdown', loc='left', fontsize=12); ax.legend(fontsize=9, loc='upper center', bbox_to_anchor=(.5, -.2), ncol=2)
fig.tight_layout(); fig.savefig('fig5_drawdown.png', dpi=200); plt.close(fig)
print('figures ok')
