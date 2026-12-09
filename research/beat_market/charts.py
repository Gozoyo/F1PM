"""Charts + merged results.json. Run after run_b.py (asrun) and run_b.py redfix."""
import site; site.addsitedir(site.getusersitepackages())
import json, pickle, datetime as dt
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.dates as md
R = Path(__file__).resolve().parent; L = lambda n: json.loads((R / n).read_text('utf8'))
A, B, F = L('results_a.json'), L('asrun_results_b.json'), L('redfix_results_b.json')
(R / 'results.json').write_text(json.dumps(dict(part_a=A, part_b_as_run=B, part_b_redflag_fix_posthoc=F), indent=1))
INK, MUT, GRID = '#0b0b0b', '#52514e', '#e4e3df'; C = dict(market='#2a78d6', model_v2='#eb6834', benter='#1baf7a'); NM = dict(market='Kalshi mid (normalised)', model_v2='Model v2', benter='Benter blend')
plt.rcParams.update({'font.size': 10, 'text.color': INK, 'axes.labelcolor': MUT, 'xtick.color': MUT, 'ytick.color': MUT, 'axes.edgecolor': GRID, 'figure.facecolor': '#fcfcfb', 'axes.facecolor': '#fcfcfb'})
P = pickle.loads((R / 'asrun__monza_paths.pkl').read_bytes()); Q = pickle.loads((R / 'redfix__monza_paths.pkl').read_bytes()); t = [dt.datetime.fromtimestamp(x, dt.timezone.utc) for x in P['g']]
ep = lambda h: dt.datetime.fromisoformat('2026-09-06T' + h + '+00:00')
fig, ax = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
for a, d in zip(ax, ('ANT', 'RUS', 'VER')):
    j = P['AC'].index(d); a.axvspan(ep('13:07:43'), ep('13:46:03'), color='#efeeea', lw=0); a.axvspan(ep('14:17:45'), ep('14:19:42'), color='#e0dfda', lw=0)
    for v in C: a.plot(t, P['paths'][v][:, j], color=C[v], lw=2, label=NM[v])
    a.plot(t, Q['paths']['model_v2'][:, j], color=C['model_v2'], lw=1.2, ls=':', label='Model v2, red-flag bug fixed (post hoc)')
    a.set_ylim(0, 1); a.grid(axis='y', color=GRID, lw=.8); a.set_axisbelow(True); a.set_ylabel(f'P({d} wins)')
    for s in ('top', 'right'): a.spines[s].set_visible(False)
ax[0].text(ep('13:26:00'), .93, 'red flag', color=MUT, ha='center'); ax[0].text(ep('14:20:20'), .93, 'VSC', color=MUT)
ax[0].legend(loc='upper left', bbox_to_anchor=(0, 1.3), ncol=4, frameon=False); ax[2].xaxis.set_major_formatter(md.DateFormatter('%H:%M')); ax[2].set_xlabel('UTC, 6 Sep 2026')
fig.suptitle('Monza 2026 winner probability by minute: one-time test (ANT won)', x=.01, ha='left', y=.99, fontsize=13); fig.tight_layout(rect=(0, 0, 1, .98)); fig.savefig(R / 'monza_v2_paths.png', dpi=150); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(12, 4.8)); W = A['qualifying']['weights']; x = [w['race'] for w in W]
for k, c, n in (('a', C['market'], 'a (market)'), ('b', C['model_v2'], 'b (model)')): ax[0].plot(x, [w[k] for w in W], color=c, lw=2, marker='o', ms=8, label=n)
ax[0].plot(x, [w['a_flb'] for w in W], color=MUT, lw=1.5, ls='--', label='a, market-only (favourite-longshot)'); ax[0].set_title('Part A: weights by target race (fitted on earlier races)', loc='left', fontsize=11)
f = ['BEL', 'HUN', 'DUT', 'ITA']
for k, c, o in (('a', C['market'], -.09), ('b', C['model_v2'], .09)):
    ax[1].scatter([i + o for i in range(4)], [B['blend_weights'][r][k] for r in f], color=c, s=80, zorder=3, label=f'{k} ({"market" if k == "a" else "model"})')
    for i, r in enumerate(f): ax[1].annotate(f"{B['blend_weights'][r][k]:.2f}", (i + o, B['blend_weights'][r][k]), xytext=(-9 if k == 'a' else 9, 0), textcoords='offset points', va='bottom' if abs(B['blend_weights'][r][k]) < .05 else 'center', ha='right' if k == 'a' else 'left', color=MUT)
ax[1].set_xticks(range(4), [f'{r}\n(fit on {"+".join(B["blend_weights"][r]["train"])})' for r in f], fontsize=8); ax[1].set_xlim(-.6, 3.6); ax[1].set_title('Part B: in-race weights by held-out race', loc='left', fontsize=11)
for a in ax:
    a.axhline(0, color=MUT, lw=.8); a.grid(axis='y', color=GRID, lw=.8); a.set_axisbelow(True); a.legend(frameon=False, fontsize=9)
    for s in ('top', 'right'): a.spines[s].set_visible(False)
ax[0].set_ylabel('exponent'); ax[0].set_ylim(0, 2.6); fig.tight_layout(); fig.savefig(R / 'blend_weights.png', dpi=150)
