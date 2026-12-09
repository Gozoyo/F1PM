"""Round 12 in-race forecast: phase-wise fusion of four survival views of the current leader, with ridge towards the market.
Components at every leader lap row (all OUT-OF-SAMPLE for the race they score, so the stack is fitted on honest inputs):
  m   market survival = additive de-vig price pa, recalibrated by the multi-contract logistic (RC0, no lags), first stage fitted on EARLIER
      races of the same season (raw pa for the first 2 races of a season)            -> 'calibrated additive de-vig'
  r   race-data landmark hazard  P = prod(1 - h)  (round 11, weighted refit as of each race)
  c   Monte Carlo A3 win probability of the leader (round 12 causal runs: mc25.pkl, mc26.pkl)
Fusion (complementary log-log = cumulative-hazard space, z = log(-log P)):
  z = sum_phase 1[phase] * (a_ph + b_ph z_m + c_ph z_r + d_ph z_c),  phases 0-25% / 25-75% / 75-100% of laps
  ridge  lam * sum (a_ph^2 + (b_ph - 1)^2 + c_ph^2 + d_ph^2)  -> with no evidence the forecast IS the (calibrated) market
  lam chosen by leave-one-race-out CV on the training races; training = earlier races of the SAME season (within-season, W = 5 warm-up)
Variants: S_ph (main), S_lin (round-11 style linear-in-f), S_ph_noMC, S_ph_raw (raw pa as market input), S_ph_rate (+ price-change rate
rho, rho*f: ablation), S_ph_sc (separate coefficients under SC/VSC/RED)."""
from r12 import *
from scipy.optimize import minimize
Z11 = load_pkl(REV / 'round11' / 'cache' / 'in11.pkl'); SEASONS = Z11['SEASONS']; W = Z11['W']
import core12 as C
P = C.P
MC = {**load_pkl(CACHE / 'mc25.pkl')['MC'], **load_pkl(CACHE / 'mc26.pkl')['MC']}
PH = (0., .25, .75, 1.01); PHN = ['0-25%', '25-75%', '75-100%']
LAMS = [.003, .01, .03, .1, .3, 1.]


def zz(p): p = min(max(p, 1e-3), 1 - 1e-3); return math.log(-math.log(p))
def ph(f): return int(np.clip(np.digitize(f, PH) - 1, 0, 2))


# ---------------------------------------------------------------- first stage: rolling calibrated de-vig (RC0)
def fit_rc(DS, lags):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    def rfe(d): X = C.recal_feats(d); return X if lags else X[..., [0, 4]]
    k = 5 if lags else 2
    X = np.vstack([rfe(d).reshape(-1, k) for d in DS]); Y = np.concatenate([np.tile((np.arange(d['pa'].shape[1]) == d['w']).astype(float), len(d['G'])) for d in DS])
    sc = StandardScaler().fit(X); lr = LogisticRegression(C=1., max_iter=2000).fit(sc.transform(X), Y)
    def pred(d):
        X = rfe(d); T, J, kk = X.shape; q = lr.predict_proba(sc.transform(X.reshape(-1, kk)))[:, 1].reshape(T, J); q = np.maximum(q, 1e-4); return q / q.sum(1, keepdims=True)
    return pred, (sc.mean_.tolist(), sc.scale_.tolist(), lr.coef_[0].tolist(), float(lr.intercept_[0]))


def build_rows():
    ROWS = {}; FS = {}
    for s, races in SEASONS.items():
        for t, c in enumerate(races):
            R = [dict({k: v for k, v in o.items() if not k.startswith('P_') and k != 'test'}) for o in Z11['ROWS'][c]]
            if t >= 2: pred, info = fit_rc([P[x] for x in races[:t]], False); Q = pred(P[c]); FS[c] = info
            else: Q = None
            for o in R:
                o['Pm'] = float(np.clip(Q[o['k'], o['j']], 1e-4, 1 - 1e-4)) if Q is not None else o['p']
                o['Pmc'] = float(np.clip(MC[c][o['k']][o['j']], 1e-4, 1 - 1e-4)); o['ph'] = ph(o['f']); o['neu'] = int(o['stat'] != 'GREEN')
                o['Q'] = Q[o['k']] if Q is not None else np.clip(P[c]['pa'][o['k']], 1e-4, 1); o['MCv'] = MC[c][o['k']]; o['pav'] = np.clip(P[c]['pa'][o['k']], 1e-4, 1); o['w'] = int(P[c]['w'])
            ROWS[c] = R
    return ROWS, FS


# ---------------------------------------------------------------- stack design
def design(o, kind):
    """returns (x, b0): feature vector and its ridge target"""
    zm = zz(o['p'] if kind == 'S_ph_raw' else o['Pm']); zr = zz(o['Pr']); zc = zz(o['Pmc']); f = o['f']
    if kind == 'MH_ph':   # calibrated market only, phase-wise re-calibration (no race information)
        base, tgt = [1., zm], [0., 1.]
    elif kind == 'S_ph_noMC':
        base, tgt = [1., zm, zr], [0., 1., 0.]
    elif kind == 'S_ph_noR':
        base, tgt = [1., zm, zc], [0., 1., 0.]
    else:
        base, tgt = [1., zm, zr, zc], [0., 1., 0., 0.]
    if kind == 'S_lin':
        x = base + [v * f for v in base]; b0 = tgt + [0.] * len(tgt); return np.array(x), np.array(b0)
    x = np.zeros(3 * len(base)); x[o['ph'] * len(base):(o['ph'] + 1) * len(base)] = base; b0 = np.tile(tgt, 3)
    if kind == 'S_ph_rate':
        x = np.r_[x, o['rho'], o['rho'] * f]; b0 = np.r_[b0, 0., 0.]
    if kind == 'S_ph_sc':
        x = np.r_[x, o['neu'] * np.array(base)]; b0 = np.r_[b0, np.zeros(len(base))]
    return x, b0


KINDS = ['MH_ph', 'S_ph', 'S_lin', 'S_ph_noMC', 'S_ph_noR', 'S_ph_raw', 'S_ph_rate', 'S_ph_sc']


def fit_stack(R, kind, lam, b0=None):
    XB = [design(o, kind) for o in R]; X = np.array([x for x, _ in XB]); T = XB[0][1] if b0 is None else b0; y = np.array([o['y'] for o in R])
    def obj(b):
        eta = np.clip(X @ b, -12, 6); S = np.clip(np.exp(-np.exp(eta)), 1e-9, 1 - 1e-9); r = b - T
        g_eta = np.where((X @ b > -12) & (X @ b < 6), (y * (-np.exp(eta)) + (1 - y) * (np.exp(eta) * S / (1 - S))), 0.)
        return -(y * np.log(S) + (1 - y) * np.log(1 - S)).mean() + lam * r @ r, -(X.T @ g_eta) / len(y) + 2 * lam * r
    return minimize(obj, T.copy(), jac=True, method='L-BFGS-B').x


def pred_stack(b, o, kind): x, _ = design(o, kind); return float(np.clip(math.exp(-math.exp(np.clip(x @ b, -12, 6))), 1e-6, 1 - 1e-6))


def bll1(q, y): return -(y * math.log(q) + (1 - y) * math.log(1 - q))


def fit_cv(tr, ROWS, kind, b0=None, lams=LAMS, extra=None):
    """lam by leave-one-race-out CV inside the training races; extra = rows always added to training (e.g. a down-weighted prior season)"""
    best = None
    for lam in lams:
        v = []
        for x in tr:
            b = fit_stack([o for z in tr if z != x for o in ROWS[z]] + (extra or []), kind, lam, b0); v.append(np.mean([bll1(pred_stack(b, o, kind), o['y']) for o in ROWS[x]]))
        if best is None or np.mean(v) < best[0]: best = (np.mean(v), lam)
    return fit_stack([o for z in tr for o in ROWS[z]] + (extra or []), kind, best[1], b0), best[1]


def full_dist(o, PL, mix):
    """winner distribution over all contracts: leader gets PL, the rest share 1 - PL in proportion to cal. market^(1-mix) * MC^mix"""
    q = np.maximum(np.asarray(o['Q'], float), 1e-4) ** (1 - mix) * np.maximum(np.asarray(o['MCv'], float), 1e-4) ** mix; q[o['j']] = 0.; q = q / q.sum() * (1 - PL); q[o['j']] = PL; return q


def main():
    ROWS, FS = build_rows(); COEF = {}
    for s, races in SEASONS.items():
        for t in range(W, len(races)):
            c = races[t]; tr = races[:t]; COEF[c] = {}
            for k in KINDS:
                b, lam = fit_cv(tr, ROWS, k); COEF[c][k] = dict(b=b.tolist(), lam=lam)
                for o in ROWS[c]: o['P_' + k] = pred_stack(b, o, k)
            for o in ROWS[c]:
                o['test'] = True; o['P_M'] = o['p']; o['P_RC0'] = o['Pm']; o['P_MC'] = o['Pmc']; o['P_R'] = o['Pr']
                o11 = [z for z in Z11['ROWS'][c] if z['k'] == o['k']][0]; o['P_RC'] = o11['P_RC']; o['P_F11'] = o11['P_F']
            print(c, {k: round(v['lam'], 3) for k, v in COEF[c].items()}, flush=True)
    (CACHE / 'in12.pkl').write_bytes(pickle.dumps(dict(ROWS=ROWS, COEF=COEF, FS=FS, SEASONS=SEASONS, W=W, KINDS=KINDS, PHN=PHN)))
    print('DONE')


if __name__ == '__main__': main()
