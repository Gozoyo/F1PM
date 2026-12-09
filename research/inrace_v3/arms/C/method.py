"""Arm C: market-anchored Bayesian update (market = prior, model = evidence). VARIANTS fixed before any scoring.
phase terms: x(t) = x_phase(3) + x_neutral*[SC/VSC/RED]; status terms: x(t) = x_green / x_neutral. eps-smoothed log p (model, and market where only changes are used).
 C_sharp : p ~ exp( a(t) log pa )                                     control, no model
 C1      : a(t) log pa(G-60s) + b(t) log model                        lagged market
 C1now   : a(t) log pa        + b(t) log model
 C2      : a(t) log pa + K1(s) d1 + K3(s) d3 ; d_h = change of the log model over h minutes, minus the market change if sub=1 (sub by inner LORO)
 C2f     : a(t) log pa + e ; e_t = (1-g)(e_{t-1} + u(s) dmodel_t - dmarket_t): steady-state Kalman filter, latent log-odds observed through the market with gain g, model change = control input (g=1 -> C_sharp)
 C3      : a(t) log pa + c(s) exp(-(t-s)/tau) [ (model change since s) - (market change since s) ], s = last minute before the last status change (first minute if none)
All have a(t) (ridge to 1) so every one except C1 (lagged market) nests C_sharp; model terms ridge to 0; both penalties (and sub, g, tau) chosen jointly by inner LORO, ties -> more shrinkage."""
import os
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[_k] = '1'
import sys, pickle, hashlib, json, importlib.util; from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parents[1] / 'core'))
import panel as Q, numpy as np
VARIANTS = ['C_sharp', 'C1', 'C1now', 'C2', 'C2f', 'C3']; EPS = 1e-3; LA = [1., .1, .01]; LB = [100., 1., .1, .01]


def _mod(arm):
    n = f'armmod_{arm}'
    if n not in sys.modules:
        f = HERE.parent / arm / 'method.py'; sys.path.append(str(f.parent)); s = importlib.util.spec_from_file_location(n, f); m = importlib.util.module_from_spec(s); sys.modules[n] = m; s.loader.exec_module(m)
    return sys.modules[n]


def _arm_pred(arm, var, train, q):
    """prediction of arm variant for q trained on `train`; from preds.pkl when that is the LORO set, otherwise computed and cached in arms/C/cache"""
    Q.unlock(q)
    if q in Q.races() and set(train) == set(Q.races()) - {q}: return pickle.loads((HERE.parent / arm / 'preds.pkl').read_bytes())[var][q]
    d = HERE / 'cache'; d.mkdir(exist_ok=True); f = d / f'{arm}_{var}_{q}_{hashlib.md5("+".join(sorted(train)).encode()).hexdigest()[:10]}.pkl'
    if not f.exists(): Q.awrite(f, _mod(arm).predict(sorted(train), q)[var])
    return pickle.loads(f.read_bytes())


def model_probs(train, test, src='v2'):
    """({q: P for q in train}, P_test). src 'v2', 'A', 'B', or 'A:variant' / 'B:variant'. Single LORO: q is predicted from (train + test) - q (test left out of it for UNIS).
    Without a variant name the arm's non-market variant with the lowest mean log loss on the TRAINING races is used."""
    if src == 'v2': B = _mod('baseline'); return B.v2_single_loro(train, test), B.v2(train, test)
    arm, _, var = src.partition(':'); full = set(train) | ({test} if test != 'UNIS' else set())
    if not var:
        pp = pickle.loads((HERE.parent / arm / 'preds.pkl').read_bytes()); nm = [v for v in pp if not v.startswith(('market', 'mkt'))]
        var = min(nm, key=lambda v: np.mean([-np.log(np.clip(pp[v][q][:, Q.load(q)['w']], 1e-4, 1)).mean() for q in train]))
    return {q: _arm_pred(arm, var, sorted(full - {q}), q) for q in train}, _arm_pred(arm, var, train, test)


def slog(p): return np.log((p + EPS) / (1 + EPS * p.shape[1]))
def lagd(x, h): return x - x[np.maximum(np.arange(len(x)) - h, 0)]
def by_phase(x, z): return [np.where((z['phase'] == k)[:, None], x, 0.) for k in range(3)] + [x * z['neutral'][:, None]]
def by_stat(x, z): return [x * ~z['neutral'][:, None], x * z['neutral'][:, None]]


def decayed(x, g):
    """e_t = (1-g)(e_{t-1} + x_t)"""
    e = np.zeros_like(x)
    for t in range(1, len(x)): e[t] = (1 - g) * (e[t - 1] + x[t])
    return e


def since(z):
    """index of the last minute before the last status change (0 if none yet)"""
    s = np.zeros(len(z['stat']), int)
    for t in range(1, len(s)): s[t] = t - 1 if z['stat'][t] != z['stat'][t - 1] else s[t - 1]
    return s


def options(v):
    return {'C2': [dict(sub=0), dict(sub=1)], 'C2f': [dict(g=g) for g in (1., .95, .85, .7, .5)], 'C3': [dict(tau=t) for t in (5., 15., 1e9)]}.get(v, [{}])


def feats(v, z, P, o):
    """(offset, features (minutes, drivers, d), number of leading a-parameters). z: panel race (+ 'pl' lagged market)"""
    la, lm, lk = np.log(z['pa']), slog(P), slog(z['pa']); A = by_phase(np.log(z['pl']) if v == 'C1' else la, z); off = np.zeros_like(la); B = []
    if v in ('C1', 'C1now'): B = by_phase(lm, z)
    if v == 'C2': B = [f for h in (1, 3) for f in by_stat(lagd(lm, h) - o['sub'] * lagd(lk, h), z)]
    if v == 'C2f':
        B = [decayed(f, o['g']) for f in by_stat(lagd(lm, 1), z)]; off = -decayed(lagd(lk, 1), o['g'])
    if v == 'C3':
        s = since(z); B = by_stat(((lm - lm[s]) - (lk - lk[s])) * np.exp(-(np.arange(len(s)) - s) / o['tau'])[:, None], z)
    if v == 'k2': B = [f for h in (1, 3) for f in by_stat(lagd(lk, h), z)]   # diagnostics only: market momentum, no model
    return off, np.stack(A + B, 2), 4


def soft(u): u = u - u.max(1, keepdims=True); e = np.exp(u); return e / e.sum(1, keepdims=True)


def fit(D, W, lam, b0, b=None):
    """D = stacked (offset, F, winner col, race id, n); W race weights (sum 1); minimises weighted race-mean log loss + sum lam (b-b0)^2 by damped Newton (convex)"""
    O, F, w, r, n = D; sw = W[r] / n[r]; k = sw > 0; O, F, w, sw = O[k], F[k], w[k], sw[k]; b = b0.copy() if b is None else b.copy(); i = np.arange(len(w)); Fw = F[i, w]

    def obj(b): u = O + F @ b; m = u.max(1); return float((sw * (m + np.log(np.exp(u - m[:, None]).sum(1)) - u[i, w])).sum() + (lam * (b - b0) ** 2).sum())
    f = obj(b); F2 = F.reshape(-1, F.shape[2])
    for _ in range(50):
        p = soft(O + F @ b); m = np.einsum('ij,ijk->ik', p, F); g = (sw[:, None] * (m - Fw)).sum(0) + 2 * lam * (b - b0)
        H = (F * (p * sw[:, None])[..., None]).reshape(F2.shape).T @ F2 - (m * sw[:, None]).T @ m + np.diag(2 * lam)
        s = np.linalg.solve(H + 1e-12 * np.eye(len(b)), g); t = 1.
        while t > 1e-6 and obj(b - t * s) > f: t /= 2
        if t <= 1e-6: break
        b = b - t * s; f2 = obj(b)
        if f - f2 < 1e-9: break
        f = f2
    return b


def stack(v, Z, PR, codes, o):
    L = [feats(v, Z[q], PR[q], o) for q in codes]; n = np.array([len(x[0]) for x in L]); D = max(x[0].shape[1] for x in L)
    pad = lambda x, c: np.pad(x, ((0, 0), (0, D - x.shape[1])) + ((0, 0),) * (x.ndim - 2), constant_values=c)   # absent cars: offset -1e3
    return (np.vstack([pad(x[0], -1e3) for x in L]), np.vstack([pad(x[1], 0) for x in L]), np.concatenate([[Z[q]['w']] * k for q, k in zip(codes, n)]), np.repeat(np.arange(len(codes)), n), n), L[0][2]


def setup(Dm, na, la, lb, a_fixed=False):
    d = Dm[1].shape[2]; b0 = np.zeros(d); b0[:3] = 1.; return np.r_[np.full(na, 1e6 if a_fixed else la), np.full(d - na, lb)], b0


def select(v, Z, PR, codes, a_fixed=False):
    """inner LORO over (option, lam_a, lam_b); returns the final fit on all codes"""
    R = len(codes); best = None
    for o in options(v):
        Dm, na = stack(v, Z, PR, codes, o); st = None
        for la in ([1.] if a_fixed else LA):
            for lb in (LB if Dm[1].shape[2] > na else [1.]):
                lam, b0 = setup(Dm, na, la, lb, a_fixed); st = fit(Dm, np.full(R, 1 / R), lam, b0, st); s = []
                for k in range(R):
                    W = np.full(R, 1 / (R - 1)); W[k] = 0; b = fit(Dm, W, lam, b0, st); m = Dm[3] == k; p = soft(Dm[0][m] + Dm[1][m] @ b); s.append(-np.log(np.clip(p[np.arange(m.sum()), Dm[2][m]], 1e-4, 1)).mean())
                if best is None or np.mean(s) < best['inner'] - 1e-6: best = dict(inner=float(np.mean(s)), opt=o, la=la, lb=lb, b=st)
    return best


def panels(codes):
    Z = {q: dict(Q.load(q)) for q in codes}
    for q in codes: Z[q]['pl'] = Q.market_hist(q, 60)
    return Z


def apply(v, z, P, h):
    off, F, _ = feats(v, z, P, h['opt']); p = np.clip(soft(off + F @ h['b']), 1e-5, None); return p / p.sum(1, keepdims=True)


def predict(train, test, src=None, variants=VARIANTS, log=True):
    src = src or os.environ.get('C_SRC', 'v2'); Z = panels(list(train) + [test]); PR, PT = model_probs(train, test, src); out, H = {}, {}
    for v in variants: H[v] = select(v, Z, PR, list(train)); out[v] = apply(v, Z[test], PT, H[v])
    if log and test != 'UNIS':
        d = Path(os.environ.get('C_OUT', HERE)) / 'fits'; d.mkdir(parents=True, exist_ok=True); (d / f'{test}.json').write_text(json.dumps({v: dict(h, b=h['b'].tolist()) for v, h in H.items()}))
    return out
