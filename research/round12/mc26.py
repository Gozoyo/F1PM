"""Round 12: CAUSAL re-run of the 2026 Monte Carlo (A3) at lap-row minutes. The round-8 2026 A3 numbers were leave-one-race-out (structural
parameters partly from LATER 2026 races, no winner labels); here race c uses only 2023-25 dry races + 2026 races finished before c.
Original note of mc25.py follows. Round 12: Monte Carlo (arm A3 engine, inrace_v3/arms/A/mc_a.py, imported read-only) for the 2025 Kalshi races, so that MC can be a
component of the in-race forecast in BOTH seasons.
Causal set-up for 2025 race c: structural parameters fitted on 2023-24 dry races + 2025 dry races that finished before c (never c itself
or later races). Probabilities are computed only at the lap-row minutes used by the forecast (G[k] of every leader lap row), NS = 2000.
Caveat (disclosed): the 6 A3 constants in hyp.json were chosen on 2023-25 races, so 2025 has a mild hyper-parameter look-ahead."""
from r12 import *
import time
from multiprocessing import Pool
AA = REV / 'inrace_v3' / 'arms' / 'A'
NS = 2000


def _imp():
    sys.path.insert(0, str(AA)); import mc_a as A; import json
    HY = dict(A.HYP, **json.loads((AA / 'hyp.json').read_text())); return A, HY


def work(args):
    c, hid, train_ids, SH, ks, G, AC = args
    A, HY = _imp(); t0 = time.time()
    S = [A.race_stats(A.Q.loadX(i)) for i in train_ids]
    th = A.fit(S, SH); X = A.Q.loadX(c); IX = {a: i for i, a in enumerate(AC)}
    out = {}
    for k in ks:
        T = float(G[k]); s = A.state(X, T, th, True, HY); p = A.sim_b(s, th, HY, NS)[0]
        v = np.full(len(AC), 1e-4)
        for jd, a in enumerate(X['AC']):
            if a in IX: v[IX[a]] = max(float(p[jd]), 1e-4)
        out[int(k)] = v / v.sum()
    return c, out, dict(hist_id=hid, n_train_2025=len(train_ids), sec=time.time() - t0)


def main():
    import core12 as C
    A, HY = _imp(); import hist
    meta = {z['id']: z for z in hist.list_races()}; ids = A.hist_ids()
    X0 = {i: A.hist_X(i) for i in ids}
    def year(i): return int(meta[i]['year'])
    def circ(i): return X0[i]['meta']['circuit']
    SH = [A.race_stats(X0[i]) for i in ids]
    jobs = []; S26 = [c for c in C.S26 if c != 'UNIS']; T0 = {c: C.L[c]['T0'] for c in S26}
    for c in sorted(S26, key=lambda c: T0[c]):
        tr = [x for x in S26 if T0[x] < T0[c] - 3600]
        R = C.lap_rows(c); ks = sorted({o['k'] for o in R}); jobs.append((c, c, tr, SH, ks, C.P[c]['G'], list(C.P[c]['AC'])))
    print('jobs', len(jobs), 'SH', len(SH), flush=True)
    MC = {}; INFO = {}
    with Pool(8) as pool:
        for c, out, info in pool.imap_unordered(work, jobs):
            MC[c] = out; INFO[c] = info; print(c, info, flush=True)
    (CACHE / 'mc26.pkl').write_bytes(pickle.dumps(dict(MC=MC, INFO=INFO, NS=NS, HY=HY)))
    print('DONE', flush=True)


if __name__ == '__main__': main()
