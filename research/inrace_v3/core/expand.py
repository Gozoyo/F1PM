"""Expanding window for C1now and benter_add: second stage fitted only on races before the test race (min 5). First stage = cached single-LORO v2 (structural parameters, no winner labels; later races do enter those, stated)."""
import os
for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[k] = '1'
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent)); import evaluate as E, panel as Q, numpy as np, json
from blend import fit_benter_minutes, pool_t
m = E.load_method(Q.V3 / 'arms' / 'C'); ev = Q.races(); B = E.load_method(Q.V3 / 'arms' / 'baseline')
V = {c: B.v2([x for x in ev if x != c], c) for c in ev}; Z = m.panels(ev)
def one(i):
    c = ev[i]; tr = ev[:i]; h = m.select('C1now', Z, V, tr); hs = m.select('C_sharp', Z, V, tr); ab = fit_benter_minutes([(np.log(Z[q]['pa']), np.log(V[q]), Z[q]['w']) for q in tr])
    return c, dict(C1now=m.apply('C1now', Z[c], V[c], h), C_sharp=m.apply('C_sharp', Z[c], V[c], hs), benter_add=pool_t(Z[c]['pa'], V[c], ab))
if __name__ == '__main__':
    from multiprocessing import Pool
    with Pool(8) as p: R = dict(p.map(one, range(5, len(ev)), chunksize=1))
    O = {}
    for v in ('C1now', 'C_sharp', 'benter_add'):
        pr = {c: R[c][v] for c in R}; s = E.score(pr); t, _ = E.trade_test(pr); O[v] = dict(ll=s['ll'], add=s['ll_add'], mkt=s['ll_mkt'], diff_add=s['diff_add'], diff=s['diff'], wins_add=s['wins_add'], n=s['n_races'], per={c: s['per_race'][c]['ll'] for c in pr}, pnl=t['pnl'])
        print(v, {k: O[v][k] for k in ('ll', 'add', 'mkt', 'diff_add', 'wins_add', 'n', 'pnl')})
    (Q.V3 / 'expanding.json').write_text(json.dumps(O, indent=1, default=float))
