"""Baselines: v2 (inrace_mc, RED_FIX), Benter blend, equal log pool, market. First-stage v2 predictions are cached in cache/v2_*.pkl."""
import sys, hashlib; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'core'))
import panel as Q, numpy as np, pickle
from panel import M
from scipy.optimize import minimize_scalar
from blend import fit_benter_minutes, pool_t
VARIANTS = ['market', 'mkt_add', 'mkt_pow', 'v2', 'benter', 'benter_add', 'log_pool', 'log_pool_add']


def v2(train, c):
    """v2 probabilities for race c with structural parameters fitted on train (no winner labels used)"""
    Q.unlock(c); tr = sorted(x for x in train if x != c); f = Q.CACHE / f'v2_{c}_{hashlib.md5("+".join(tr).encode()).hexdigest()[:10]}.pkl'
    if f.exists(): return pickle.loads(f.read_bytes())
    th = M.fit([Q.loadX(x) for x in tr]); X = Q.loadX(c); P = []
    for k, T in enumerate(M.minutes(X)):
        s = M.state(X, T, th)
        if k % 10 == 0:
            Y = M.state(M.truncate(X, T), T, th)
            for q in s: assert (s[q] == Y[q] if isinstance(s[q], str) else np.allclose(s[q], Y[q], equal_nan=True)), ('LOOK-AHEAD', c, q)
        P.append(M.simulate(s, th))
    P = np.array(P); f.write_bytes(pickle.dumps(P)); return P


def v2_single_loro(train, test):
    """protocol: {q: v2 trained on (train + test) minus q} for training races; structural parameters only, no labels"""
    full = sorted(set(train) | ({test} if test != 'UNIS' else set())); return {q: v2(full, q) for q in train}


def predict(train, test):
    Z = {q: Q.load(q) for q in train}; pv = v2_single_loro(train, test); z = Q.load(test); p = v2(train, test); fit = lambda k: fit_benter_minutes([(np.log(Z[q][k]), np.log(pv[q]), Z[q]['w']) for q in train])
    a = minimize_scalar(lambda a: np.mean([-np.log(np.clip(pool_t(Z[q]['pm'], Z[q]['pm'], [a, 0])[:, Z[q]['w']], 1e-4, 1)).mean() for q in train]), bounds=(.3, 4), method='bounded').x
    return dict(market=z['pm'], mkt_add=z['pa'], mkt_pow=pool_t(z['pm'], z['pm'], [a, 0]), v2=p, benter=pool_t(z['pm'], p, fit('pm')), benter_add=pool_t(z['pa'], p, fit('pa')), log_pool=pool_t(z['pm'], p, [.5, .5]), log_pool_add=pool_t(z['pa'], p, [.5, .5]))
