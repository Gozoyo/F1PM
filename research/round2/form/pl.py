"""Vectorised Plackett-Luce on the top 3 (same likelihood as local_model/prerace_pl.py): ridge on standardised coefficients, damped Newton."""
import numpy as np
G = ['lg', 'gap']
SPEC = {'B0': G + ['cons'], 'G': G, 'EW2': G + ['EW2'], 'EW4': G + ['EW4'], 'EW8': G + ['EW8'], 'DF4': G + ['DF4'], 'DF8': G + ['DF8'], 'KF_fin': G + ['KF_fin'], 'KF_res': G + ['KF_res'], 'RDC': G + ['RDC'], 'B0_RDC': G + ['cons', 'RDC'],
        'LR_drv': G + ['LR_drv'], 'LR_team': G + ['LR_team'], 'RCRAFT': G + ['RCRAFT'], 'TQ': G + ['TQ'], 'FxFront': G + ['FxFront'], 'FxLog': G + ['FxLog'], 'ALL': G + ['EW4', 'KF_res', 'RDC', 'LR_team', 'RCRAFT', 'TQ']}


def X_(r, cols): return np.column_stack([r['f'][k] for k in cols])


def pack(rows, cols, mu, sd):
    n = max(len(r['nums']) for r in rows); R = len(rows); Z = np.zeros((R, n, len(cols))); M = np.zeros((R, n), bool); C = np.array([r['top3'] for r in rows])
    for k, r in enumerate(rows): m = len(r['nums']); Z[k, :m] = (X_(r, cols) - mu) / sd; M[k, :m] = True
    return Z, M, C


def obj(b, Z, M, C, w, lam):
    f = .5 * lam * b @ b; g = lam * b; H = lam * np.eye(len(b)); av = M.copy(); U = Z @ b; i = np.arange(len(Z))
    for s in range(C.shape[1]):
        u = np.where(av, U, -np.inf); mx = u.max(1, keepdims=True); e = np.where(av, np.exp(u - mx), 0.); p = e / e.sum(1, keepdims=True); m = np.einsum('rd,rdk->rk', p, Z); c = C[:, s]
        f -= (w * np.log(p[i, c])).sum(); g = g - (w[:, None] * (Z[i, c] - m)).sum(0); H = H + np.einsum('rd,rdk,rdl->kl', p * w[:, None], Z, Z) - (m * w[:, None]).T @ m; av[i, c] = False
    return f, g, H


def fit(rows, cols, lam=1., weights=None):
    A = np.vstack([X_(r, cols) for r in rows]); mu, sd = A.mean(0), A.std(0); sd = np.where(sd > 1e-9, sd, 1.); Z, M, C = pack(rows, cols, mu, sd); w = np.ones(len(rows)) if weights is None else np.asarray(weights, float); b = np.zeros(len(cols))
    for _ in range(100):
        f, g, H = obj(b, Z, M, C, w, lam); s = np.linalg.solve(H, g); t = 1.
        while obj(b - t * s, Z, M, C, w, lam)[0] > f + 1e-12 and t > 1e-8: t /= 2
        b = b - t * s
        if abs(s).max() * t < 1e-9: break
    return b, mu, sd


def util(th, r, cols): return (X_(r, cols) - th[1]) / th[2] @ th[0]
def soft(u): u = u - u.max(); e = np.exp(u); return e / e.sum()


def top3_ll(u, top3):
    """Plackett-Luce log-likelihood of the realised top 3"""
    av = np.ones(len(u), bool); l = 0.
    for c in top3: e = np.exp(u - u[av].max()) * av; l += np.log(e[c] / e.sum()); av[c] = False
    return l


def temp_c(rows, us, key, lam=1.):
    """c of utility x exp(c s), 1-D, ridge lam, by grid + golden refinement on the training races (in-sample utilities, as a second stage)"""
    f = lambda c: .5 * lam * c * c - sum(top3_ll(u * np.exp(c * r['s'][key]), r['top3']) for r, u in zip(rows, us)); g = np.linspace(-1.5, 1.5, 31); c = g[np.argmin([f(x) for x in g])]
    for h in (.05, .02, .01): z = c + np.arange(-2, 3) * h; c = z[np.argmin([f(x) for x in z])]
    return c
