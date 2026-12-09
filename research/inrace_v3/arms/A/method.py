"""Arm A: bug-fixed in-race Monte Carlo (mc_a.py). Variants declared before any scoring of evaluation races:
A1          v2 engine + fixes 1-3 (pit-lane compound, cheap stop at entry status, two-compound rule, pooled wear prior with FP2 down-weighted), lap-end state as v2
A2          A1 + minute state (stale interval feed, line crossings, lap share, run flag, stale zero of a former leader, pit gap clock)
A3          A2 state + new engine: cars held up behind slower cars (one global passing threshold), SC length, empirical stop hazards; constants in hyp.json chosen on 2023-25
A2_benter, A3_benter   log-linear blend with mkt_add (pa), weights fitted LORO on single-LORO first-stage predictions
A3_shrink   same blend for A3 with weights shrunk to (market 1, model 0): ridge equal to one race-equivalent of curvature"""
import os
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(_k, '1')
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
import mc_a as A, numpy as np, hashlib, json, pickle
from blend import fit_benter_minutes, pool_t
Q = A.Q; VARIANTS = ['A1', 'A2', 'A3', 'A2_benter', 'A3_benter', 'A3_shrink']; NS = 2000; RIDGE = 1 / 17
HY = dict(A.HYP, **json.loads((A.A / 'hyp.json').read_text())) if (A.A / 'hyp.json').exists() else dict(A.HYP)
VER = hashlib.md5((A.A / 'mc_a.py').read_bytes() + json.dumps(HY, sort_keys=True).encode()).hexdigest()[:6]
_H = None


def same(a, b): return all((a[k] == b[k] if isinstance(a[k], (str, int, bool, float)) else np.allclose(a[k], b[k], equal_nan=True, atol=1e-7)) for k in a)


def first(train, c):
    """{'A1','A2','A3'} predictions for race c, structural parameters fitted on train (no winner labels); cached"""
    global _H
    Q.unlock(c); tr = sorted(x for x in train if x != c); f = A.CA / f'p_{c}_{hashlib.md5("+".join(tr).encode()).hexdigest()[:10]}_{VER}.pkl'
    if f.exists(): return pickle.loads(f.read_bytes())
    if _H is None: _H = A.hist_stats()
    th = A.fit([A.race_stats(Q.loadX(x)) for x in tr], _H); X = Q.loadX(c); P = dict(A1=[], A2=[], A3=[])
    for k, T in enumerate(A.M.minutes(X)):
        s1, s2, s3 = (lambda Z: (A.state(Z, T, th, False), A.state(Z, T, th, True), A.state(Z, T, th, True, HY)))(X)
        if k % 10 == 0:
            Y = A.M.truncate(X, T)
            for s, u in ((s1, A.state(Y, T, th, False)), (s2, A.state(Y, T, th, True)), (s3, A.state(Y, T, th, True, HY))): assert same(s, u), ('LOOK-AHEAD', c, k, [q for q in s if not same({q: s[q]}, {q: u[q]})])
        P['A1'].append(A.sim_a(s1, th, NS)[0]); P['A2'].append(A.sim_a(s2, th, NS)[0]); P['A3'].append(A.sim_b(s3, th, HY, NS)[0])
    P = {k: np.array(v) for k, v in P.items()}; Q.awrite(f, P); return P


def shrunk(sets, lam=RIDGE):
    """mean-over-races winner log loss + lam/2 |b - (1, 0)|^2"""
    from scipy.optimize import minimize
    def o(b):
        f = 0.; g = np.zeros(2)
        for lm, lo, w in sets:
            Z = np.stack([lm, lo], 2); u = Z @ b; u = u - u.max(1, keepdims=True); p = np.exp(u); p /= p.sum(1, keepdims=True); f -= np.log(p[:, w]).mean(); g -= (Z[:, w] - (p[..., None] * Z).sum(1)).mean(0)
        n = len(sets); d = b - np.array([1., 0.]); return f / n + lam / 2 * d @ d, g / n + lam * d
    return minimize(o, np.array([1., 0.]), jac=True, method='BFGS').x


def floor(p): p = np.maximum(p, 1e-5); return p / p.sum(1, keepdims=True)


def predict(train, test):
    full = sorted(set(train) | ({test} if test != 'UNIS' else set())); pv = {q: first(full, q) for q in train}; p = first(train, test); Z = {q: Q.load(q) for q in train}; z = Q.load(test); out = {k: floor(p[k]) for k in ('A1', 'A2', 'A3')}
    for k in ('A2', 'A3'):
        S = [(np.log(Z[q]['pa']), np.log(pv[q][k]), Z[q]['w']) for q in train]; out[k + '_benter'] = floor(pool_t(z['pa'], p[k], fit_benter_minutes(S)))
    out['A3_shrink'] = floor(pool_t(z['pa'], p['A3'], shrunk(S))); return out
