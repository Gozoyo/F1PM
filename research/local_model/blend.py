"""Market layers: de-vig, favourite-longshot p^a, Benter log-linear blend, log pool. Weights are always fitted by the caller on earlier races."""
import numpy as np
EPS = 1e-4


def softmax(u): e = np.exp(u - u.max()); return e / e.sum()
def sig(x): return 1 / (1 + np.exp(-x))
def logit(p): p = np.clip(p, EPS, 1 - EPS); return np.log(p / (1 - p))


def devig_prop(mid):
    """winner market: proportional normalisation to sum 1"""
    return np.asarray(mid, float) / np.sum(mid)


def devig_topk(mid, k):
    """top-k market: common logit shift so that the probabilities sum to k and stay inside (0, 1)"""
    l = logit(np.asarray(mid, float)); lo, hi = -15., 15.
    if not 0 < k < len(l): return sig(l)
    for _ in range(80):
        m = (lo + hi) / 2
        if sig(l + m).sum() > k: hi = m
        else: lo = m
    return sig(l + (lo + hi) / 2)


def newton(obj, x, it=200):
    """damped Newton; obj returns (f, gradient, Hessian)"""
    for _ in range(it):
        f, g, H = obj(x); s = np.linalg.solve(H, g); t = 1.
        while obj(x - t * s)[0] > f + 1e-12 and t > 1e-8: t /= 2
        x = x - t * s
        if abs(s).max() * t < 1e-10: break
    return x


def stages(Z, choice):
    """negative log likelihood, gradient, Hessian of sequential (Plackett-Luce) choices with utilities Z@b"""
    def o(b, lam=0.):
        lam = np.broadcast_to(lam, b.shape); f = .5 * (lam * b) @ b; g = lam * b; H = np.diag(lam).astype(float)
        for z, ch in zip(Z, choice):
            av = np.ones(len(z), bool)
            for c in ch:
                u = z @ b; u = u - u[av].max(); e = np.exp(u) * av; p = e / e.sum(); m = p @ z
                f -= np.log(p[c]); g = g - (z[c] - m); H = H + (z * p[:, None]).T @ z - np.outer(m, m); av[c] = False
        return f, g, H
    return o


def fit_loglinear(rows, cols):
    """weights of log-probability columns by conditional-logit MLE on past winners: ['pm'] gives a (p^a), ['pm','po'] gives Benter (a, b)"""
    o = stages([np.column_stack([np.log(r[c]) for c in cols]) for r in rows], [[r['w']] for r in rows])
    return newton(lambda b: (lambda f, g, H: (f, g, H + 1e-9 * np.eye(len(b))))(*o(b)), np.ones(len(cols)) / len(cols))


def flb(pm, a): return softmax(a * np.log(pm))
def benter(pm, po, ab): return softmax(ab[0] * np.log(pm) + ab[1] * np.log(po))
def log_pool(pm, po, w=.5): return softmax(w * np.log(pm) + (1 - w) * np.log(po))
def log_pool_binary(pm, po, w=.5): return sig(w * logit(pm) + (1 - w) * logit(po))


def pool_t(pm, po, b):
    """per-minute version: arrays (minutes, drivers)"""
    u = b[0] * np.log(pm) + b[1] * np.log(po); u -= u.max(1, keepdims=True); p = np.exp(u); return p / p.sum(1, keepdims=True)


def fit_benter_minutes(sets):
    """sets: [(log pm, log po, winner column)] one per race, equal weight per race"""
    b = np.array([.5, .5])
    def o(b):
        f, g, H = 0., np.zeros(2), 1e-9 * np.eye(2)
        for lm, lo, w in sets:
            Z = np.stack([lm, lo], 2); u = Z @ b; u -= u.max(1, keepdims=True); p = np.exp(u); p /= p.sum(1, keepdims=True); m = (p[..., None] * Z).sum(1); n = len(lm)
            f -= np.log(p[:, w]).mean(); g -= (Z[:, w] - m).mean(0); H = H + (np.einsum('td,tda,tdb->ab', p, Z, Z) - m.T @ m) / n
        return f, g, H
    for _ in range(200):
        f, g, H = o(b); s = np.linalg.solve(H, g); t = 1.
        while o(b - t * s)[0] > f and t > 1e-9: t /= 2
        b = b - t * s
        if abs(t * s).max() < 1e-10: break
    return b
