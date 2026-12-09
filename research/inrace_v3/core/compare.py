"""Final LORO comparison: pool, selection, nested selection, reality check, sensitivities. No Austin."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as E, panel as Q, numpy as np, pandas as pd, pickle, json
V3 = Q.V3; ev = Q.races(); Z = {c: Q.load(c) for c in ev}; BASE = {'market', 'mkt_add', 'mkt_pow', 'v2', 'benter', 'benter_add', 'log_pool', 'log_pool_add'}
PR = {}; seen = {}
for a in ['baseline', 'A', 'B', 'C', 'C_A_A3', 'C_B_B_ens', 'C_B_B_gbm', 'D', 'E', 'F']:
    for v, p in pickle.loads((V3 / 'arms' / a / 'preds.pkl').read_bytes()).items():
        n = v if a == 'baseline' or a in 'ABCDEF' else f'{a}:{v}'; PR[n] = p
        seen[n] = a
mkt = {'market', 'mkt_add', 'mkt_pow'} | {n for n in PR if n.endswith('_sharp')}
LL = pd.DataFrame({n: [E.ll(np.asarray(p[c], float), Z[c]['w']).mean() for c in ev] for n, p in PR.items()}, index=ev); rows = []; ALLT = {}
for n, p in PR.items():
    s = E.score(p); t, tr = E.trade_test(p); ALLT[n] = tr; d, a, sg = s['diff'], s['diff_add'], s['seg']
    rows.append(dict(arm=seen[n], variant=n, LL=s['ll'], brier=s['brier'], vs_market=d['mean'], vm_lo=d['lo'], vm_hi=d['hi'], vs_add=a['mean'], va_lo=a['lo'], va_hi=a['hi'], wins_add=s['wins_add'], brier_vs_add=s['diff_brier_add']['mean'], bva_lo=s['diff_brier_add']['lo'], bva_hi=s['diff_brier_add']['hi'],
                     brier_vs_market=s['diff_brier']['mean'], **{f'{k}_{q}': sg[k][q2] for k in sg for q, q2 in (('LL', 'll'), ('add', 'mkt_add'))}, **{f'{k}_d{q}': sg[k]['vs_add'][q] for k in sg for q in ('mean', 'lo', 'hi')},
                     pnl=t['pnl']['mean'], pnl_lo=t['pnl']['lo'], pnl_hi=t['pnl']['hi'], trades=t['n_trades'], theta=t['theta_final'], fees=t['fees'], stake=t['stake'], pure_market=n in mkt))
T = pd.DataFrame(rows).sort_values('LL'); T.to_csv(V3 / 'comparison.csv', index=False)
elig = [n for n in LL if n not in mkt]; best = LL[elig].mean().idxmin()
# nested selection
ne = []
for c in ev:
    b = LL.drop(c)[elig].mean().idxmin(); ne.append((c, b, LL.loc[c, b], LL.loc[c, 'mkt_add'], LL.loc[c, 'market']))
ne = pd.DataFrame(ne, columns=['race', 'picked', 'll', 'add', 'market'])
# reality check: max over eligible variants of mean(add - variant), centred race bootstrap
D = LL[elig].rsub(LL['mkt_add'], axis=0).values; n = len(ev); rng = np.random.default_rng(1); ix = rng.integers(0, n, (10000, n)); m = D.mean(0); sd = D.std(0, ddof=1) / np.sqrt(n)
bm = D[ix].mean(1) - m; pv = float((bm.max(1) >= m.max()).mean()); pvt = float(((bm / sd).max(1) >= (m / sd).max()).mean()); j = elig.index(best); bt = m / sd
drop = {c: float((LL[best] - LL['mkt_add']).drop(c).mean()) for c in ev}
o = dict(n_variants=len(elig), best=best, best_ll=float(LL[best].mean()), reality_p=pv, reality_p_studentised=pvt, nested=E.rboot(ne.ll - ne['add']), nested_vs_market=E.rboot(ne.ll - ne.market), nested_ll=float(ne.ll.mean()), nested_picks=ne.picked.value_counts().to_dict(),
         vs_benter_add=E.rboot(LL[best] - LL['benter_add']), drop_one=drop, best_without_ITA=E.rboot((LL[best] - LL['mkt_add']).drop('ITA')))
(V3 / 'selection.json').write_text(json.dumps(o, indent=1, default=float)); LL.to_csv(V3 / 'per_race_ll.csv')
pickle.dump(ALLT, open(V3 / 'cache' / 'alltrades.pkl', 'wb'))
pd.set_option('display.width', 230, 'display.max_columns', 40, 'display.max_rows', 100)
print(T[['arm', 'variant', 'LL', 'vs_market', 'vs_add', 'va_lo', 'va_hi', 'wins_add', 'brier_vs_add', 'ph0_dmean', 'ph1_dmean', 'ph2_dmean', 'green_dmean', 'neutral_dmean', 'pnl', 'pnl_lo', 'pnl_hi', 'trades']].round(3).to_string()); print(json.dumps(o, indent=0, default=float)); print(ne.to_string())
