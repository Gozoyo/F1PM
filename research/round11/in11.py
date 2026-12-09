"""Round 11 in-race stack, evaluated WITHIN each season, strictly chronologically (what we would actually have run live).
Per season (2025: 20 dry Kalshi races; 2026: 18 dry Kalshi races) the first W = 5 races are warm-up; every later race t is predicted with
  - race-data hazard: refit on all dry races before t (same season weight 1, earlier seasons weight 0.5);
  - market-side models (market hazard, recalibration, fusion stack): fitted on the same season's races before t only.
Ablations: price-change-rate features removed from the market hazard, the fusion and the recalibration. MC (A3) as a 3rd component on 2026 only."""
from r11 import *
import core11 as C
from scipy.optimize import minimize
L, P = C.L, C.P
S26 = list(C.S26); S25 = sorted(C.S25, key=lambda c: L[c]['T0'])
SEASONS = {'2025': S25, '2026': S26}; W = 5
MC = {c: d['A3'] for c, d in load_pkl(REV / 'round8' / 'cache' / 'inrace.pkl').items()}   # A3 Monte Carlo win probabilities (2026 only, minute grid)


# ---------------------------------------------------------------- weighted race hazard, as-of every race
def fit_logit_w(X, Y, w, lam=1.):
    X = np.asarray(X, float); y = np.asarray(Y, float); w = np.asarray(w, float)
    mu, sd = np.average(X, 0, w), np.sqrt(np.average((X - np.average(X, 0, w)) ** 2, 0, w)); sd = np.where(sd > 1e-9, sd, 1.)
    Z = np.column_stack([np.ones(len(X)), (X - mu) / sd]); b = np.zeros(Z.shape[1]); m = np.average(y, weights=w); b[0] = math.log(m / (1 - m))
    for _ in range(60):
        p = 1 / (1 + np.exp(-Z @ b)); g = Z.T @ (w * (p - y)) + lam * np.r_[0, b[1:]]; H = (Z * (w * p * (1 - p))[:, None]).T @ Z + lam * np.diag(np.r_[0, np.ones(len(b) - 1)])
        s = np.linalg.solve(H, g); b -= s
        if abs(s).max() < 1e-8: break
    return dict(b=b, mu=mu, sd=sd, n=len(y), ev=int(y.sum()))


def race_hazard_asof(code):
    T0 = L[code]['T0']; yr = L[code]['year']; tr = [c for c in C.DRY if L[c]['T0'] < T0 - 3600 and c != 'UNIS']
    X, Y, Wt = [], [], []
    for c in tr:
        x, y = C.pseudo(c, None, C.FN); X += x; Y += y; Wt += [1. if L[c]['year'] == yr else .5] * len(y)
    th = fit_logit_w(X, Y, Wt); th['use'] = C.FN; th['excl'] = None; th['n_races'] = len(tr); return th


# ---------------------------------------------------------------- cloglog models
def H(p): return -math.log(min(max(p, 1e-3), 1 - 1e-3))   # v2: clip to [.001, .999] so log H stays in [-6.9, 1.9] (v1 used 1e-6: high leverage)


def feats(o, kind):
    lm = math.log(H(o['p'])); f = o['f']; rho = o['rho']
    if kind == 'MH': return [lm, f, lm * f]
    if kind == 'MHr': return [lm, f, lm * f, rho, rho * f]
    lr = math.log(H(o['Pr']))
    if kind == 'F': return [lm, lr, f, lm * f, lr * f]
    if kind == 'Fr': return [lm, lr, f, lm * f, lr * f, rho, rho * f]
    if kind == 'F3': lc = math.log(H(o['Pmc'])); return [lm, lr, lc, f, lm * f, lr * f, lc * f]


def fit_cll(R, kind, lam=.01):
    X = np.array([[1.] + feats(o, kind) for o in R]); y = np.array([o['y'] for o in R]); b0 = np.zeros(X.shape[1]); b0[1] = 1.   # start = raw market
    def obj(b):
        eta = np.clip(X @ b, -12, 6); S = np.clip(np.exp(-np.exp(eta)), 1e-9, 1 - 1e-9)
        return -(y * np.log(S) + (1 - y) * np.log(1 - S)).mean() + lam * ((b[1:] - b0[1:]) ** 2).sum()   # ridge towards the raw market
    return minimize(obj, b0, method='BFGS').x


LAMS = [.01, .1, 1.]


def fit_cll_cv(tr, ROWS, kind):
    """ridge strength chosen by leave-one-race-out CV on the training races only"""
    best = None
    for lam in LAMS:
        v = []
        for x in tr:
            b = fit_cll([o for z in tr if z != x for o in ROWS[z]], kind, lam)
            v.append(np.mean([-(o['y'] * math.log(q) + (1 - o['y']) * math.log(1 - q)) for o in ROWS[x] for q in [pred_cll(b, o, kind)]]))
        if best is None or np.mean(v) < best[0]: best = (np.mean(v), lam)
    return fit_cll([o for z in tr for o in ROWS[z]], kind, best[1]), best[1]


def pred_cll(b, o, kind): return float(np.clip(math.exp(-math.exp(np.clip(np.r_[1., feats(o, kind)] @ b, -12, 6))), 1e-6, 1 - 1e-6))


# ---------------------------------------------------------------- recalibration with / without price-change lags
def rfe(d, lags=True):
    X = C.recal_feats(d); return X if lags else X[..., [0, 4]]


def fit_rc(DS, lags):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    X = np.vstack([rfe(d, lags).reshape(-1, 5 if lags else 2) for d in DS]); Y = np.concatenate([np.tile((np.arange(d['pa'].shape[1]) == d['w']).astype(float), len(d['G'])) for d in DS])
    sc = StandardScaler().fit(X); return sc, LogisticRegression(C=1., max_iter=2000).fit(sc.transform(X), Y), lags


def pred_rc(d, m):
    sc, lr, lags = m; X = rfe(d, lags); T, J, k = X.shape; q = lr.predict_proba(sc.transform(X.reshape(-1, k)))[:, 1].reshape(T, J); q = np.maximum(q, 1e-4); return q / q.sum(1, keepdims=True)


# ---------------------------------------------------------------- main
def main():
    ROWS = {}; INFO = {}
    for s, races in SEASONS.items():
        for c in races:
            th = race_hazard_asof(c); R = C.lap_rows(c)
            for o in R:
                o['Pr'] = C.P_race(th, c, o['row']); o['season'] = s
                if c in MC: o['Pmc'] = float(np.clip(MC[c][o['k'], o['j']], 1e-4, 1 - 1e-4))
            ROWS[c] = R; INFO[c] = dict(n_train_races=th['n_races'], events=th['ev'])
        print('race hazard as-of done', s, flush=True)
    KINDS = ['MH', 'MHr', 'F', 'Fr']; COEF = {}
    for s, races in SEASONS.items():
        for t in range(W, len(races)):
            c = races[t]; tr = races[:t]; TR = [o for x in tr for o in ROWS[x]]; COEF[c] = {}
            for k in KINDS + (['F3'] if s == '2026' else []):
                b, lam = fit_cll_cv(tr, ROWS, k); COEF[c][k] = dict(b=b.tolist(), lam=lam)
                for o in ROWS[c]: o['P_' + k] = pred_cll(b, o, k)
            for nm, lags in (('RC', True), ('RC0', False)):
                q = pred_rc(P[c], fit_rc([P[x] for x in tr], lags))
                for o in ROWS[c]: o['P_' + nm] = float(np.clip(q[o['k'], o['j']], 1e-6, 1 - 1e-6))
            for o in ROWS[c]: o['test'] = True
        print('market side done', s, flush=True)
    (CACHE / 'in11.pkl').write_bytes(pickle.dumps(dict(ROWS=ROWS, COEF=COEF, INFO=INFO, SEASONS=SEASONS, W=W)))


if __name__ == '__main__': main()
