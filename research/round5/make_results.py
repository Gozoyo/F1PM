"""Collect Part A/B outputs into results.json and draw PNGs."""
import json, pickle, sys
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R5 = Path(__file__).resolve().parent; sys.path.insert(0, str(R5))
from a_common import rboot, RACES
from a_ql import GRID

ar = json.loads((R5 / 'a_rules.json').read_text()); L = pickle.loads((R5 / 'a_rules_logs.pkl').read_bytes()); ql = pickle.loads((R5 / 'a_ql_results.pkl').read_bytes())
bp = json.loads((R5 / 'b_prerace.json').read_text('utf8')); au = json.loads((R5 / 'a_austin.json').read_text()) if (R5 / 'a_austin.json').exists() else None
per = {'NoTrade': {c: 0. for c in RACES}, 'Rule': L['per']['Rule'], 'MCedge': L['per']['MCedge']}
for name, ue in (('QL', True), ('QLm', False)): per[name] = {r['test']: r['pnl'] for r in ql if r['use_edge'] == ue}
A = {}
for k, v in per.items():
    x = [v[c] for c in RACES]; A[k] = dict(pnl=rboot(x), without_best=float(np.mean(sorted(x)[:-1])), per_race={c: round(v[c], 3) for c in RACES})
A['Rule']['trades'] = ar['A']['Rule']['trades']; A['MCedge']['trades'] = ar['A']['MCedge']['trades']; A['NoTrade']['trades'] = 0
for name, ue in (('QL', True), ('QLm', False)):
    rs = [r for r in ql if r['use_edge'] == ue]; s = {k: sum(r['stats'][k] for r in rs) for k in rs[0]['stats']}
    A[name].update(trades=s['trades'], nonhold_share=s['nonhold'] / s['dec'], nonhold_flat_share=s['nonhold_flat'] / max(1, s['flat']), nonhold_open_share=s['nonhold_open'] / max(1, s['open']), decisions=s['dec'],
                   races_with_trades=sum(r['stats']['trades'] > 0 for r in rs), insample_mean=float(np.mean([r['insample_mean'] for r in rs])),
                   seed_sd_mean=float(np.mean([np.std(r['seed_pnl']) for r in rs])), single_seed_pnl=rboot([np.mean(r['seed_pnl']) for r in [x for x in rs]]),
                   cfg_counts={str(GRID[g]): sum(r['cfg'] == g for r in rs) for g in range(len(GRID))}, visited_states=float(np.mean([r['visited'] for r in rs])), visited_nonhold=float(np.mean([r['visited_nonhold'] for r in rs])))
pairs = {f'{a}-{b}': rboot([per[a][c] - per[b][c] for c in RACES]) for a, b in (('QL', 'MCedge'), ('QL', 'Rule'), ('QL', 'QLm'), ('Rule', 'MCedge'), ('QLm', 'NoTrade'))}
res = dict(partA=dict(policies=A, paired=pairs, theta_rule_all18=ar['A']['theta_rule'], theta_mce_all18=ar['A']['theta_mce'], rule_theta_table=ar['A']['rule_theta_table'], mce_theta_table=ar['A']['mce_theta_table'], austin=({k: ({a: b for a, b in v.items() if a != 'log'} if isinstance(v, dict) else v) for k, v in au.items()} if au else None)),
           partB=dict(prerace={k: v for k, v in bp.items() if k != 'per_race'}, inrace=ar['B2']))
(R5 / 'results.json').write_text(json.dumps(res, indent=1, default=float))

# ---- charts
cols = {'NoTrade': '#9aa0a6', 'Rule': '#1f77b4', 'MCedge': '#ff7f0e', 'QL': '#2ca02c', 'QLm': '#8c564b'}
fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw=dict(width_ratios=[1, 2.2]))
ks = list(A); m = [A[k]['pnl']['mean'] for k in ks]; lo = [A[k]['pnl']['lo'] if A[k]['pnl']['lo'] is not None else 0 for k in ks]; hi = [A[k]['pnl']['hi'] if A[k]['pnl']['hi'] is not None else 0 for k in ks]
ax[0].bar(ks, m, color=[cols[k] for k in ks]); ax[0].errorbar(ks, m, yerr=[np.array(m) - lo, np.array(hi) - m], fmt='none', ecolor='k', capsize=4); ax[0].axhline(0, color='k', lw=.6)
ax[0].set_ylabel('USD per race (USD 1000 bankroll, USD 10 units)'); ax[0].set_title('Part A: mean P&L per race, 95% race-bootstrap CI (LORO, 18 races)', fontsize=9)
x = np.arange(len(RACES)); wd = .2
for i, k in enumerate(['Rule', 'MCedge', 'QL', 'QLm']): ax[1].bar(x + (i - 1.5) * wd, [per[k][c] for c in RACES], wd, color=cols[k], label=k)
ax[1].set_xticks(x); ax[1].set_xticklabels(RACES, rotation=60, fontsize=8); ax[1].axhline(0, color='k', lw=.6); ax[1].legend(fontsize=8); ax[1].set_title('Per-race P&L (ITA Rule = +177, clipped)', fontsize=9)
ax[1].set_ylim(-40, 70)
plt.tight_layout(); plt.savefig(R5 / 'partA_policies.png', dpi=150); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
V = bp['variants']; ks = ['full', 'no_researcher', 'no_journalist', 'no_analyst', 'no_boss', 'full_nogap']
m = [V[k]['pnl']['mean'] for k in ks]; lo = [V[k]['pnl']['lo'] for k in ks]; hi = [V[k]['pnl']['hi'] for k in ks]
ax[0].bar(ks, m, color=['#1f77b4'] + ['#ff7f0e'] * 4 + ['#9aa0a6']); ax[0].errorbar(ks, m, yerr=[np.array(m) - lo, np.array(hi) - m], fmt='none', ecolor='k', capsize=4); ax[0].axhline(0, color='k', lw=.6)
ax[0].set_title('Part B1 pre-race (46 races): P&L per race, 95% CI', fontsize=9); ax[0].tick_params(axis='x', rotation=30, labelsize=8); ax[0].set_ylabel('USD per race (USD 1000 bankroll)')
I = ar['B2']['variants']; ks2 = ['full', 'no_researcher', 'no_strategist', 'no_analyst', 'no_boss']
m = [I[k]['pnl']['mean'] for k in ks2]; lo = [I[k]['pnl']['lo'] for k in ks2]; hi = [I[k]['pnl']['hi'] for k in ks2]
ax[1].bar(ks2, m, color=['#1f77b4'] + ['#ff7f0e'] * 4); ax[1].errorbar(ks2, m, yerr=[np.array(m) - lo, np.array(hi) - m], fmt='none', ecolor='k', capsize=4); ax[1].axhline(0, color='k', lw=.6)
ax[1].set_title('Part B2 in-race (18 races): P&L per race, 95% CI', fontsize=9); ax[1].tick_params(axis='x', rotation=30, labelsize=8)
plt.tight_layout(); plt.savefig(R5 / 'partB_ablation.png', dpi=150); plt.close()
print(json.dumps(res['partA']['policies'], indent=0, default=float)[:3000]); print(pairs)
