"""Round 10 models.
(1) Race-data hazard: landmark discrete-time logistic hazard of the current leader permanently losing the lead.
(2) Market-implied hazard: complementary-log-log model of the leader's cumulative hazard backed out of price level and price-change rate.
(3) Fusion of (1) and (2) in cumulative-hazard space (= geometric blend of survival probabilities, as in rounds 6-8).
Two out-of-sample designs:  A = fit on 2026 (+2023/24 lap data), test on 20 dry 2025 races;  B = fit on 2025 (+2023/24), test on 18 dry 2026 races."""
from r10 import *
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
DAT = load_pkl(CACHE / 'data10.pkl'); L = DAT['L']; P = DAT['P']; S26 = DAT['S26']; S25 = DAT['S25']
RS = [dict(code=c, circuit=v['circuit'], year=v['year']) for c, v in L.items()]
LAPS7 = {r['meta']['code']: r for r in load_pkl(REV / 'round7' / 'cache' / 'laps.pkl')}
DRY = [c for c, v in L.items() if v['wet'] <= .05 and v['start1']]


# ================================================================ track descriptors with an excluded season
def track(circuit, year, excl=None, k=1.):
    E = []
    for c, r in LAPS7.items():
        m = r['meta']; s = r['stats']; y = m['year'] or 2026
        if y >= year or y == excl or (m['wet'] or 0) > .05 or (s['passes'] == 0 and s['n_pit'] == 0) or c == 'UNIS': continue
        E.append(dict(circuit=m['circuit'], OD=float(s['passes']), scvsc=s['scvsc_per_lap']))
    o = {}
    for n in ('OD', 'scvsc'):
        g = [z[n] for z in E]; cc = [z[n] for z in E if z['circuit'] == circuit]
        if not g: o[n] = 0.; continue
        mu, sd = float(np.mean(g)), float(np.std(g)) or 1.; shr = (len(cc) * (float(np.mean(cc)) if cc else 0) + k * mu) / (len(cc) + k); o[n] = (shr - mu) / sd
    o['street'] = float(circuit in STREET); return o


_TK = {}
def tk(code, excl):
    key = (code, excl)
    if key not in _TK: v = L[code]; _TK[key] = track(v['circuit'], v['year'], excl)
    return _TK[key]


# ================================================================ (1) race-data landmark hazard
FN = ['g', 'td', 'oL', 'o2', 'pitL', 'pit2', 'cdiff', 'SC', 'VSC', 'RED', 'OD', 'scvsc', 'street', 'gOD', 'str', 'dg3', 'logh', 'remk', 'logremk', 'g_logh', 'SC_logh', 'str_logh', 'dg3_logh']


def trend(code, n):
    """leader pulling away (+) or being caught (-): change of the gap to P2 over the last 3 laps, s/lap; 0 if leader/P2 changed,
    a pit stop or a neutralisation lies in the window"""
    rows = _RB.setdefault(code, {r['n']: r for r in L[code]['rows']}); a = rows.get(n); b = rows.get(n - 3)
    if a is None or b is None or a['leader'] != b['leader'] or a['p2'] != b['p2']: return 0.
    for k in range(n - 3, n + 1):
        r = rows.get(k)
        if r is None or r['stat'] != 'GREEN' or r['pitL'] or r['pit2']: return 0.
    return float(np.clip((a['gap'] - b['gap']) / 3, -3, 3))


_RB = {}


def state(row, NL, n, T, code=None):
    g = math.log1p(float(np.clip(row['gap'] if np.isfinite(row['gap']) else 30, 0, 60)))
    return dict(g=g, td=float(np.clip(row['ageL'] - row['age2'], -30, 30)) / 10, oL=row['owedL'], o2=row['owed2'], pitL=row['pitL'], pit2=row['pit2'],
                cdiff=float(np.clip(row['cL'] - row['c2'], -2, 2)) * row['comp_known'], SC=float(row['stat'] == 'SC'), VSC=float(row['stat'] == 'VSC'), RED=float(row['stat'] == 'RED'),
                OD=T['OD'], scvsc=T['scvsc'], street=T['street'], gOD=g * T['OD'], str=float(np.clip(row['str'], -5, 5)), dg3=trend(code, n) if code else 0.)


def xrow(s, h, remk, NL, use):
    lh = math.log(h); v = dict(s, logh=lh, remk=remk / NL, logremk=math.log(remk), g_logh=s['g'] * lh, SC_logh=s['SC'] * lh, str_logh=s['str'] * lh, dg3_logh=s['dg3'] * lh)
    return [v[f] for f in use]


_PS = {}
def pseudo(code, excl, use):
    key = (code, excl, tuple(use))
    if key not in _PS: _PS[key] = _pseudo(code, excl, use)
    return _PS[key]


def _pseudo(code, excl, use):
    """landmark pseudo-observations: landmark n (leader L), future laps k = n..T, event at the last lap T >= n that L leads (if L does not win)"""
    v = L[code]; rows = v['rows']; NL = v['NL']; fin = v['final']; T = tk(code, excl)
    lead = {r['n']: r['leader'] for r in rows}; X = []; Y = []
    for r in rows:
        n = r['n']
        if n < 1 or n >= fin: continue
        Lr = r['leader']; s = state(r, NL, n, T, code); last = max(k for k in range(n, fin + 1) if lead.get(k) == Lr)
        wins = last >= fin
        for k in range(n, (fin if wins else last + 1)):
            X.append(xrow(s, k - n + 1, max(NL - k, 1), NL, use)); Y.append(float((not wins) and k == last))
    return X, Y


def fit_logit(X, Y, lam=1.):
    X = np.asarray(X, float); y = np.asarray(Y, float)
    mu, sd = X.mean(0), X.std(0); sd = np.where(sd > 1e-9, sd, 1.); Z = np.column_stack([np.ones(len(X)), (X - mu) / sd]); b = np.zeros(Z.shape[1])
    b[0] = math.log(max(y.mean(), 1e-4) / (1 - max(y.mean(), 1e-4)))
    for _ in range(60):
        p = 1 / (1 + np.exp(-Z @ b)); g = Z.T @ (p - y) + lam * np.r_[0, b[1:]]; H = (Z * (p * (1 - p))[:, None]).T @ Z + lam * np.diag(np.r_[0, np.ones(len(b) - 1)])
        s = np.linalg.solve(H, g); b -= s
        if abs(s).max() < 1e-8: break
    return dict(b=b, mu=mu, sd=sd, n=len(y), ev=int(y.sum()))


def fit_race(codes, excl, use=FN):
    X, Y = [], []
    for c in codes:
        x, y = pseudo(c, excl, use); X += x; Y += y
    th = fit_logit(X, Y); th['use'] = use; th['excl'] = excl; th['n_races'] = len(codes); return th


def P_race(th, code, row):
    """P(current leader wins) = prod_k (1 - h_k) over the remaining scheduled laps"""
    v = L[code]; NL = v['NL']; n = row['n']; s = state(row, NL, n, tk(code, th['excl']), code); use = th['use']
    ks = np.arange(n, NL); X = np.array([xrow(s, k - n + 1, max(NL - k, 1), NL, use) for k in ks])
    z = th['b'][0] + ((X - th['mu']) / th['sd']) @ th['b'][1:]; h = 1 / (1 + np.exp(-z)); return float(np.clip(np.prod(1 - h), 1e-6, 1 - 1e-6))


# ================================================================ lap rows on minute panels
def lap_index(d):
    ns, ks = [], []; nm = len(d['G'])
    for n in range(0, d['NL'] + 1):
        idx = np.where(d['lap'] == n)[0]
        if len(idx) == 0 or idx[0] + 1 >= nm: continue
        ns.append(n); ks.append(int(idx[0]))
    return np.array(ns), np.array(ks)


def lap_rows(code):
    """leader lap rows with market quantities (causal)"""
    d = P[code]; NL = d['NL']; ns, ks = lap_index(d); km = dict(zip(ns.tolist(), ks.tolist())); out = []
    rowsL = {r['n']: r for r in L[code]['rows']}
    for n, k in zip(ns, ks):
        if n < 1 or n >= NL: continue
        j = d['leader'][k]
        if j < 0 or n not in rowsL: continue
        p = float(np.clip(d['pa'][k, j], 1e-4, 1 - 1e-4)); rem = NL - n; lb = -math.log(p) / rem
        def lp(m):
            kk = km.get(n - m); return math.log(float(np.clip(d['pa'][kk, j], 1e-4, 1 - 1e-4))) if kk is not None else math.log(p)
        r3 = (math.log(p) - lp(3)) / 3; r1 = math.log(p) - lp(1)
        out.append(dict(code=code, n=int(n), k=int(k), j=int(j), rem=rem, f=n / NL, p=p, lam=lb, r3=r3, r1=r1, rho=float(np.clip(r3 / max(lb, 1e-4), -5, 5)),
                        y=float(j == d['w']), gap=float(rowsL[n]['gap']), stat=rowsL[n]['stat'], row=rowsL[n]))
    return out


# ================================================================ (2) market-implied hazard (cloglog)
def mfeat(o):
    z1 = math.log(-math.log(o['p'])); f = o['f']; return [z1, f, z1 * f, o['rho'], o['rho'] * f]


def nll_cloglog(beta, X, y, lam=1e-3):
    eta = np.clip(X @ beta, -12, 6); H = np.exp(eta); S = np.clip(np.exp(-H), 1e-9, 1 - 1e-9)
    return -(y * np.log(S) + (1 - y) * np.log(1 - S)).mean() + lam * (beta[2:] ** 2).sum()


def fit_mkt(R):
    X = np.array([[1.] + mfeat(o) for o in R]); y = np.array([o['y'] for o in R])
    b0 = np.zeros(X.shape[1]); b0[1] = 1.
    r = minimize(nll_cloglog, b0, args=(X, y), method='BFGS'); return r.x


def P_mkt(beta, o): return float(np.clip(math.exp(-math.exp(np.clip(np.r_[1., mfeat(o)] @ beta, -12, 6))), 1e-6, 1 - 1e-6))


# ================================================================ (3) fusion in cumulative-hazard space
def sp(x): return np.log1p(np.exp(x))


def fuse_H(th, Hm, Hr, f):
    a = sp(th[0] + th[1] * f); b = sp(th[2] + th[3] * f); return a * Hm + b * Hr + sp(th[4]) * 0  # (no free constant: H=0 must stay P=1)


def fit_fuse(Hm, Hr, f, y):
    def obj(th):
        H = fuse_H(th, Hm, Hr, f); S = np.clip(np.exp(-H), 1e-9, 1 - 1e-9); return -(y * np.log(S) + (1 - y) * np.log(1 - S)).mean()
    r = minimize(obj, np.array([.5, 0., -1., 0., 0.]), method='Nelder-Mead', options=dict(maxiter=4000, xatol=1e-4, fatol=1e-8)); return r.x


# ================================================================ round 8/9 recalibration (baseline), copied from round9/ir9.py
def lg(p, c=8.): p = np.clip(p, 1e-4, 1 - 1e-4); return np.clip(np.log(p / (1 - p)), -c, c)
def lagd(x, h): i = np.maximum(np.arange(len(x)) - h, 0); return x - x[i]


def recal_feats(d):
    pa = np.clip(d['pa'], 1e-4, 1 - 1e-4); l = lg(pa); fr = np.broadcast_to((1 - d['frac'])[:, None], pa.shape)
    return np.stack([l, lagd(l, 1), lagd(l, 5), lagd(l, 15), l * fr], -1)


def fit_recal(DS):
    X = np.vstack([recal_feats(d).reshape(-1, 5) for d in DS]); Y = np.concatenate([np.tile((np.arange(d['pa'].shape[1]) == d['w']).astype(float), len(d['G'])) for d in DS])
    sc = StandardScaler().fit(X); return sc, LogisticRegression(C=1., max_iter=2000).fit(sc.transform(X), Y)


def recal_forecast(d, model):
    sc, m = model; X = recal_feats(d); T, J, p = X.shape; q = m.predict_proba(sc.transform(X.reshape(-1, p)))[:, 1].reshape(T, J); q = np.maximum(q, 1e-4); return q / q.sum(1, keepdims=True)


# ================================================================ design runner
_REC = {}


def run_design(train, test, excl, hist_years):
    """train/test: lists of panel codes. Race hazard: hist_years + the train season (leave-one-race-out for train rows). Returns rows with all predictions."""
    base = [c for c in DRY if L[c]['year'] in hist_years]
    th_test = fit_race(base + list(train), excl)
    th_test_nostr = fit_race(base + list(train), excl, [f for f in FN if not f.startswith('str')])
    th_test_notrack = fit_race(base + list(train), excl, [f for f in FN if f not in ('OD', 'scvsc', 'street', 'gOD')])
    out = {'train': {}, 'test': {}}
    tr = list(train); K = min(5, len(tr)); folds = [tr[i::K] for i in range(K)]       # 5-fold out-of-fold race-hazard predictions on train rows
    for fo in folds:
        th = fit_race(base + [x for x in tr if x not in fo], excl)
        for c in fo:
            R = lap_rows(c)
            for o in R: o['Pr'] = P_race(th, c, o['row'])
            out['train'][c] = R
    for c in test:
        R = lap_rows(c)
        for o in R: o['Pr'] = P_race(th_test, c, o['row']); o['Pr_nostr'] = P_race(th_test_nostr, c, o['row']); o['Pr_notrack'] = P_race(th_test_notrack, c, o['row'])
        out['test'][c] = R
    TR = [o for c in train for o in out['train'][c]]
    beta = fit_mkt(TR)
    for part in ('train', 'test'):
        for c, R in out[part].items():
            for o in R: o['Pm'] = P_mkt(beta, o)
    y = np.array([o['y'] for o in TR]); f = np.array([o['f'] for o in TR])
    Hm = np.array([-math.log(o['Pm']) for o in TR]); Hr = np.array([-math.log(o['Pr']) for o in TR]); Hp = np.array([-math.log(o['p']) for o in TR])
    thF = fit_fuse(Hm, Hr, f, y); thF0 = fit_fuse(Hp, Hr, f, y)
    rec = _REC.get(tuple(train))
    if rec is None: rec = _REC[tuple(train)] = fit_recal([P[c] for c in train])
    for part in ('train', 'test'):
        for c, R in out[part].items():
            q = recal_forecast(P[c], rec)
            for o in R:
                o['Pf'] = float(np.clip(math.exp(-fuse_H(thF, -math.log(o['Pm']), -math.log(o['Pr']), o['f'])), 1e-6, 1 - 1e-6))
                o['Pf0'] = float(np.clip(math.exp(-fuse_H(thF0, -math.log(o['p']), -math.log(o['Pr']), o['f'])), 1e-6, 1 - 1e-6))
                o['Prc'] = float(np.clip(q[o['k'], o['j']], 1e-6, 1 - 1e-6))
    coef = dict(race=dict(zip(['const'] + th_test['use'], th_test['b'].tolist())), race_n=th_test['n'], race_events=th_test['ev'], race_n_races=th_test['n_races'],
                mkt=dict(zip(['const', 'log(-log p)', 'f', 'log(-log p)*f', 'rho', 'rho*f'], beta.tolist())),
                fuse={f: dict(a_mkt=float(sp(thF[0] + thF[1] * f)), b_race=float(sp(thF[2] + thF[3] * f))) for f in (0, .25, .5, .75, .9)},
                fuse_rawmkt={f: dict(a_mkt=float(sp(thF0[0] + thF0[1] * f)), b_race=float(sp(thF0[2] + thF0[3] * f))) for f in (0, .25, .5, .75, .9)})
    return out, coef, dict(thF=thF, thF0=thF0, beta=beta)


if __name__ == '__main__':
    t0 = __import__('time').time()
    A = run_design(S26, S25, excl=2025, hist_years=(2023, 2024)); print('A done', __import__('time').time() - t0, flush=True)
    B = run_design(S25, S26, excl=None, hist_years=(2023, 2024)); print('B done', __import__('time').time() - t0, flush=True)
    # C: chronological rolling over 2026 -- for each 2026 race, everything fitted on the 20 dry 2025 races + earlier 2026 races
    C = {}
    for i, c in enumerate(S26):
        C[c] = run_design(S25 + S26[:i], [c], excl=None, hist_years=(2023, 2024))
    print('C done', __import__('time').time() - t0, flush=True)
    for nm, (o, coef, th) in (('A', A), ('B', B)):
        print('== design', nm); print(json.dumps(coef, indent=0))
    (CACHE / 'model10.pkl').write_bytes(pickle.dumps(dict(A=A, B=B, C=C)))
