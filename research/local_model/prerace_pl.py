"""Pre-race Plackett-Luce model. Features per car: log(grid slot), gap in last qualifying segment (s, capped 5), constructor past finish pct
(shrunk with 4 pseudo-results at 0.5). Fitted on the top 3 of earlier races: ridge (lambda 1 on standardised coefficients) MLE, damped Newton."""
import numpy as np
from blend import newton, stages, softmax, fit_loglinear, flb, benter, log_pool
LAM = 1.; NDRAW = 10000; SEED = 598; FEATURES = ['log_grid', 'quali_gap', 'constructor']


def fit(rows, lam=LAM, feat='X'):
    """rows: races strictly before the target. Returns (beta, mean, sd); beta=0 (uniform) with no history."""
    if not rows: return np.zeros(3), np.zeros(3), np.ones(3)
    A = np.vstack([r[feat] for r in rows]); mu, sd = A.mean(0), A.std(0); sd = np.where(sd > 1e-9, sd, 1)
    o = stages([(r[feat] - mu) / sd for r in rows], [r['top3'] for r in rows])
    return newton(lambda b: o(b, lam), np.zeros(A.shape[1])), mu, sd


def utility(th, X): b, mu, sd = th; return (X - mu) / sd @ b
def predict_win(th, X): return softmax(utility(th, X))


def sample_ranks(u, n=NDRAW, seed=SEED):
    """(n, cars) finishing rank 0.. of each car: PL sampling by the Gumbel trick"""
    g = np.random.default_rng(seed).gumbel(size=(n, len(u))); return np.argsort(np.argsort(-(u + g), 1), 1)


def predict_topk(th, X, ks=(3, 5, 10), n=NDRAW, seed=SEED):
    r = sample_ranks(utility(th, X), n, seed); return {k: ((r < k).sum(0) + .5) / (n + 1) for k in ks}


def predict_h2h(th, X, n=NDRAW, seed=SEED):
    """matrix P[a, b] = P(car a ahead of car b). Under PL this equals e^ua / (e^ua + e^ub); Monte Carlo as requested"""
    r = sample_ranks(utility(th, X), n, seed); return (r[:, :, None] < r[:, None, :]).mean(0)


def rolling(D, first=5):
    """fills r['po'] for every race from earlier races only; returns scored variants for races first.."""
    betas = {}
    for i, r in enumerate(D):
        assert all(h['T1'] < r['T1'] for h in D[:i]); r['th'] = fit(D[:i]); r['po'] = predict_win(r['th'], r['X']); betas[r['code']] = r['th'][0]
    S, W = [], []
    for i in range(first, len(D)):
        r, tr = D[i], D[:i]; a = fit_loglinear(tr, ['pm'])[0]; ab = fit_loglinear(tr, ['pm', 'po']); W.append(dict(race=r['code'], a_flb=a, a=ab[0], b=ab[1]))
        P = dict(market=r['pm'], model=r['po'], flb=flb(r['pm'], a), benter=benter(r['pm'], r['po'], ab), equal=log_pool(r['pm'], r['po'])); r['P'] = P
        for n, p in P.items():
            y = np.eye(len(p))[r['w']]; S.append(dict(race=r['code'], variant=n, winner=r['ac'][r['w']], p_winner=p[r['w']], logloss=-np.log(p[r['w']]), brier=((p - y) ** 2).sum()))
    return S, W, betas
