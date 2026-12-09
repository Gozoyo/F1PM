"""Post-hoc diagnostics of the chosen C1now (NOT used for selection)."""
import os
for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[k] = '1'
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent)); import evaluate as E, panel as Q, numpy as np, pandas as pd, json, pickle
m = E.load_method(Q.V3 / 'arms' / 'C'); ev = Q.races(); B = E.load_method(Q.V3 / 'arms' / 'baseline'); V0 = {c: B.v2([x for x in ev if x != c], c) for c in ev}
def froz(k): return {c: np.repeat(V0[c][[min(k, len(V0[c]) - 1)]], len(V0[c]), 0) for c in ev}
def job(a):
    nm, c = a; Z = m.panels(ev); V = {'live': V0, 'frozen_min0': froz(0), 'frozen_min20': froz(20)}[nm]; tr = [x for x in ev if x != c]
    h = m.select('C1now', Z, V, tr); return nm, c, m.apply('C1now', Z[c], V[c], h)
if __name__ == '__main__':
    from multiprocessing import Pool
    with Pool(8) as p: R = p.map(job, [(n, c) for n in ('frozen_min0', 'frozen_min20') for c in ev], chunksize=1)
    O = {}
    for n in ('frozen_min0', 'frozen_min20'):
        pr = {c: x for k, c, x in R if k == n}; s = E.score(pr); O[n] = dict(ll=s['ll'], diff_add=s['diff_add'], wins=s['wins_add'], seg={k: s['seg'][k]['vs_add']['mean'] for k in s['seg']}); print(n, O[n])
    P = pickle.loads((Q.V3 / 'arms/C/preds.pkl').read_bytes()); sh, c1 = P['C_sharp'], P['C1now']; rows = []
    tr = {r['race']: r for r in []}
    t = json.loads((Q.V3 / 'arms/C/results.json').read_text()); TT = pd.DataFrame(t['trades']['C1now']); TT.to_csv(Q.V3 / 'c1now_trades.csv', index=False)
    TT['win'] = [Q.load(r)['win'] for r in TT.race]; TT['is_winner'] = TT.driver == TT.win; TT['phase'] = [int(Q.load(r)['phase'][k]) for r, k in zip(TT.race, TT.k)]
    print(TT.groupby('side').pnl.agg(['size', 'sum'])); print(TT.groupby('phase').pnl.agg(['size', 'sum', 'mean'])); print(TT.groupby('stat').pnl.agg(['size', 'sum'])); print(TT.groupby('is_winner').pnl.agg(['size', 'sum']))
    print(TT.groupby('race').pnl.agg(['size', 'sum']).round(2).T.to_string()); print('minute0-2 entries', TT[TT.k <= 2].pnl.agg(['size', 'sum']).to_dict())
    print('fees', TT.fees.sum(), 'stake', (TT.n * TT.entry).sum(), 'top5 trades share', TT.pnl.sort_values(ascending=False).head(5).to_list(), 'total', TT.pnl.sum())
    for c in ev: rows.append(dict(race=c, win=Q.load(c)['win'], c1=E.ll(c1[c], Q.load(c)['w']).mean(), sharp=E.ll(sh[c], Q.load(c)['w']).mean(), add=E.ll(Q.load(c)['pa'], Q.load(c)['w']).mean(), v2=E.ll(V0[c], Q.load(c)['w']).mean(), v2m0=E.ll(V0[c][:1], Q.load(c)['w'])[0], add0=E.ll(Q.load(c)['pa'][:1], Q.load(c)['w'])[0]))
    r = pd.DataFrame(rows); r.to_csv(Q.V3 / 'per_race_c1now.csv', index=False); print(r.round(3).to_string()); a = r.win == 'ANT'; print('ANT', (r.c1 - r['add'])[a].mean(), a.sum(), 'non-ANT', (r.c1 - r['add'])[~a].mean(), (~a).sum(), 'boot non-ANT', E.rboot((r.c1 - r['add'])[~a]))
    (Q.V3 / 'posthoc.json').write_text(json.dumps(O, indent=1, default=float))
