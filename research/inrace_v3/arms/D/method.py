"""Arm D: stacking by a small conditional logit, p_i(t) ~ exp(sum_k beta_k x_k,i(t)). VARIANTS, features and grids were written BEFORE any scoring.
x_i in: M = log pa (mkt_add), V = eps-smoothed log v2, B = eps-smoothed log arm-B, G = -log(1+min(gap to leader s,60))/2 (arm B table, retired cars at the cap).
driver-invariant covariates (interactions only): r = laps-remaining fraction - .5, n = 1 under SC/VSC/RED.
 D_sharp : M, Mr, Mn                                          control: market only, no model
 D_min   : M, V, B                                            no interactions
 D_int   : (M, V, B) x (1, r, n)
 D_full  : D_int + G, G r
 D_nov2  : (M, B) x (1, r, n)
 D_intE  : D_int with B_ens instead of B_gbm                  (the only use of B_ens)
Equal race weight (a race's minutes share weight 1/R). Ridge to beta(M)=1 and 0 for everything else; penalty la for the M terms, lb for all other terms, chosen jointly by inner LORO
over the training races (ties -> more shrinkage). First stage: v2 = single-LORO (structural parameters, no labels), B = frozen 2023-25 models (no 2026 labels).
Grids are those of arm C widened by one step at each end because arm C's README says its choices sat on the grid edge (known to the author before any D score)."""
import os
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(_k, '1')
import sys, json, importlib.util; from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parents[1] / 'core'))
import panel as Q, numpy as np
VARIANTS = ['D_sharp', 'D_min', 'D_int', 'D_full', 'D_nov2', 'D_intE']; EPS = 1e-3; LA = [10., 1., .1, .01, .001]; LB = [1000., 100., 10., 1., .1, .01, .001]
SPEC = dict(D_sharp=['M', 'Mr', 'Mn'], D_min=['M', 'V', 'B'], D_int=['M', 'Mr', 'Mn', 'V', 'Vr', 'Vn', 'B', 'Br', 'Bn'], D_full=['M', 'Mr', 'Mn', 'V', 'Vr', 'Vn', 'B', 'Br', 'Bn', 'G', 'Gr'],
            D_nov2=['M', 'Mr', 'Mn', 'B', 'Br', 'Bn'], D_intE=['M', 'Mr', 'Mn', 'V', 'Vr', 'Vn', 'E', 'Er', 'En'])


def _mod(arm):
    n = f'armmod_{arm}'
    if n not in sys.modules:
        f = HERE.parent / arm / 'method.py'; sys.path.append(str(f.parent)); s = importlib.util.spec_from_file_location(n, f); m = importlib.util.module_from_spec(s); sys.modules[n] = m; s.loader.exec_module(m)
    return sys.modules[n]


def slog(p): return np.log((p + EPS) / (1 + EPS * p.shape[1]))


def feats(z, pv, pb, pe, gap):
    """{name: (minutes, drivers)} from the panel race z, v2, B_gbm, B_ens, gap to leader (s)"""
    b = dict(M=np.log(z['pa']), V=slog(pv), B=slog(pb), E=slog(pe), G=-np.log1p(np.clip(gap, 0, 60)) / 2); r = (.5 - z['frac'])[:, None]; n = z['neutral'][:, None]
    return {k + s: x * c for k, x in b.items() for s, c in (('', 1.), ('r', r), ('n', n))}


def race(c, pv):
    B = _mod('B'); z = Q.load(c); t = B.F.table(c); assert (t['G'] == z['G']).all() and list(t['AC']) == list(z['AC']), c
    p = B.raw(c); return dict(F=feats(z, pv, p['B_gbm'], p['B_ens'], t['R'][..., B.F.IX['gap']].astype(float)), w=z['w'] if 'w' in z else None)


def inputs(train, test):
    b = _mod('baseline'); PV = b.v2_single_loro(train, test); Z = {q: race(q, PV[q]) for q in train}; Z[test] = race(test, b.v2(train, test)); return Z


def design(Z, v): return np.stack([Z['F'][k] for k in SPEC[v]], 2)
def soft(u): u = u - u.max(1, keepdims=True); e = np.exp(u); return e / e.sum(1, keepdims=True)
def prior(v): s = SPEC[v]; return np.array([1. if k == 'M' else 0. for k in s]), np.array([k[0] == 'M' for k in s])


def stack(Z, v, codes):
    """(offset, F, winner col, race id, minutes per race); cars absent from a smaller field: offset -1e3"""
    L = [design(Z[q], v) for q in codes]; n = np.array([len(x) for x in L]); D = max(x.shape[1] for x in L); pad = lambda x, c: np.pad(x, ((0, 0), (0, D - x.shape[1])) + ((0, 0),) * (x.ndim - 2), constant_values=c)
    return np.vstack([pad(np.zeros(x.shape[:2]), -1e3) for x in L]), np.vstack([pad(x, 0.) for x in L]), np.repeat([Z[q]['w'] for q in codes], n), np.repeat(np.arange(len(codes)), n), n


def fit(D, W, lam, b0, b=None):
    """weighted race-mean log loss + sum lam (b-b0)^2 by damped Newton (convex); from arm C"""
    O, F, w, r, n = D; sw = W[r] / n[r]; k = sw > 0; O, F, w, sw = O[k], F[k], w[k], sw[k]; b = (b0 if b is None else b).copy(); i = np.arange(len(w)); Fw = F[i, w]; F2 = F.reshape(-1, F.shape[2])

    def obj(b): u = O + F @ b; m = u.max(1); return float((sw * (m + np.log(np.exp(u - m[:, None]).sum(1)) - u[i, w])).sum() + (lam * (b - b0) ** 2).sum())
    f = obj(b)
    for _ in range(60):
        p = soft(O + F @ b); m = np.einsum('ij,ijk->ik', p, F); g = (sw[:, None] * (m - Fw)).sum(0) + 2 * lam * (b - b0); H = (F * (p * sw[:, None])[..., None]).reshape(F2.shape).T @ F2 - (m * sw[:, None]).T @ m + np.diag(2 * lam)
        s = np.linalg.solve(H + 1e-12 * np.eye(len(b)), g); t = 1.
        while t > 1e-6 and obj(b - t * s) > f: t /= 2
        if t <= 1e-6: break
        b = b - t * s; f2 = obj(b)
        if f - f2 < 1e-9: break
        f = f2
    return b


def lams(v, la, lb): b0, a = prior(v); return np.where(a, la, lb), b0


def select(Z, v, codes):
    """inner LORO over (la, lb); final fit on all codes"""
    R = len(codes); D = stack(Z, v, codes); best = None; st = None
    for la in LA:
        for lb in (LB if not prior(v)[1].all() else [1.]):
            lam, b0 = lams(v, la, lb); st = fit(D, np.full(R, 1 / R), lam, b0, st); s = []
            for k in range(R):
                W = np.full(R, 1 / (R - 1)); W[k] = 0; b = fit(D, W, lam, b0, st); m = D[3] == k; p = soft(D[0][m] + D[1][m] @ b); s.append(-np.log(np.clip(p[np.arange(m.sum()), D[2][m]], 1e-4, 1)).mean())
            if best is None or np.mean(s) < best['inner'] - 1e-6: best = dict(inner=float(np.mean(s)), la=la, lb=lb, b=st)
    return best


def apply(Z, v, b): p = np.clip(soft(design(Z, v) @ b), 1e-5, None); return p / p.sum(1, keepdims=True)


def predict(train, test, variants=VARIANTS, log=True):
    train = list(train); Z = inputs(train, test); H = {v: select(Z, v, train) for v in variants}
    if log and test != 'UNIS': d = HERE / 'fits'; d.mkdir(exist_ok=True); (d / f'{test}.json').write_text(json.dumps({v: dict(h, b=dict(zip(SPEC[v], h['b'].tolist()))) for v, h in H.items()}))
    return {v: apply(Z[test], v, H[v]['b']) for v in variants}
