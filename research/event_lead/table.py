"""Part 3 table: per whole minute, base p and p(SC/VSC declared now) with the A3 engine, LORO parameters."""
import os
for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[k] = '1'
import sys, pickle, numpy as np; sys.dont_write_bytecode = True
from pathlib import Path
EL = Path(__file__).resolve().parent; AD = EL.parent / 'inrace_v3/arms/A'; sys.path.insert(0, str(AD))
import mc_a as A, json
A.CA = EL / 'cache' / 'A'; Q = A.Q; HY = dict(A.HYP, **json.loads((AD / 'hyp.json').read_text())); OUT = EL / 'cache' / 'table'; OUT.mkdir(parents=True, exist_ok=True); NS = 2000


def job(c):
    f = OUT / f'{c}.pkl'
    if f.exists(): return c, 'cached'
    th = A.fit([A.race_stats(Q.loadX(x)) for x in Q.races() if x != c], A.hist_stats()); X = Q.loadX(c); G = A.M.minutes(X); D = len(X['DN']); P = {k: np.full((len(G), D), np.nan) for k in ('base', 'SC', 'VSC')}; stat = []; bad = 0
    for k, T in enumerate(G):
        s = A.state(X, T, th, True, HY); stat.append(s['stat'])
        if k % 10 == 0:
            u = A.state(A.M.truncate(X, T), T, th, True, HY); bad += not all(np.allclose(s[q], u[q], atol=1e-6) if not isinstance(s[q], str) else s[q] == u[q] for q in s)
        P['base'][k] = A.sim_b(s, th, HY, NS)[0]
        if s['stat'] == 'GREEN':
            for e in ('SC', 'VSC'): P[e][k] = A.sim_b(dict(s, stat=e, el=0., opp=True), th, HY, NS)[0]
    pickle.dump(dict(G=G, AC=X['AC'], stat=np.array(stat), P=P, lookahead_bad=bad, pit={k: th[k] for k in ('pit_green', 'pit_sc', 'pit_vsc', 'vsc_factor', 'sc_mean', 'vsc_mean')}), open(f, 'wb')); return c, len(G), bad


if __name__ == '__main__':
    from multiprocessing import Pool
    A.hist_stats(); [A.race_stats(Q.loadX(c)) for c in Q.races()]
    with Pool(8) as p:
        for r in p.imap_unordered(job, Q.races(), chunksize=1): print(r, flush=True)
