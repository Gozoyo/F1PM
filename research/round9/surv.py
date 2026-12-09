"""Round 7 logistic hazard of permanent lead loss (code copied from round7/partC.py; round7 modules not imported because of their guard)."""
from r9 import *
LAPS = load_pkl(REV / 'round7' / 'cache' / 'laps.pkl')
_pr = load_pkl(REV / 'round2' / 'form' / 'preds.pkl'); ORDER = {d['code']: i for i, d in enumerate(_pr['D'])}
for _r in LAPS: _r['ord'] = ORDER[_r['meta']['code']]
LAPS.sort(key=lambda r: r['ord']); BYC = {r['meta']['code']: r for r in LAPS}
DRY = [r for r in LAPS if (r['meta']['wet'] or 0) <= .05 and min(x['n'] for x in r['rows']) <= 1]


def feats(gap, rem, NL, td, oL, o2, stat):
    g = float(np.clip(gap if np.isfinite(gap) else 30, 0, 60))
    return [math.log1p(g), rem / NL, math.log(rem), float(np.clip(td, -30, 30)), oL, o2, float(stat == 'SC'), float(stat == 'VSC'), float(stat == 'RED')]


FN = ['log1p_gap', 'rem_frac', 'log_rem', 'tyre_age_diff', 'leader_owes_stop', 'p2_owes_stop', 'SC', 'VSC', 'RED']


def race_rows(r):
    rows = r['rows']; NLr = max(r['NL'], r['final']); out = []; later = {}; seen = set()
    for row in reversed(rows):
        later[row['n']] = set(seen); seen.add(row['leader'])
    for row in rows:
        n = row['n']
        if n >= r['final']: continue
        rem = NLr - n; ev = int(row['leader'] not in later[n])
        out.append((rem, row['gap'], feats(row['gap'], rem, NLr, row['ageL'] - row['age2'], row['owedL'], row['owed2'], row['stat']), ev))
    return out


RR = {r['meta']['code']: race_rows(r) for r in LAPS}


def fit_logit(train, lam=1.):
    X = np.array([x for c in train for _, _, x, _ in RR[c]]); y = np.array([ev for c in train for *_, ev in RR[c]], float)
    mu, sd = X.mean(0), X.std(0); sd = np.where(sd > 1e-9, sd, 1.); Z = np.column_stack([np.ones(len(X)), (X - mu) / sd]); b = np.zeros(Z.shape[1])
    b[0] = math.log(max(y.mean(), 1e-4) / (1 - max(y.mean(), 1e-4)))
    for _ in range(50):
        p = 1 / (1 + np.exp(-Z @ b)); g = Z.T @ (p - y) + lam * np.r_[0, b[1:]]; H = (Z * (p * (1 - p))[:, None]).T @ Z + lam * np.diag(np.r_[0, np.ones(len(b) - 1)])
        s = np.linalg.solve(H, g); b -= s
        if abs(s).max() < 1e-8: break
    return dict(b=b, mu=mu, sd=sd, n=len(y), events=int(y.sum()))


def h_logit(th, x):
    z = th['b'][0] + ((np.asarray(x) - th['mu']) / th['sd']) @ th['b'][1:]; return 1 / (1 + np.exp(-z))


def predict(row, NL, lg):
    """P(current leader wins) under the logistic hazard with round 7's declared projection; plus one-lap hazard"""
    rem = NL - row['n']
    if rem <= 0: return dict(logit=1., h_logit=0.)
    rems = np.arange(rem, 0, -1); half = math.ceil(rem / 2); td = row['ageL'] - row['age2']
    xs = [feats(row['gap'], q, NL, td, row['owedL'] if k < half else 0, row['owed2'] if k < half else 0, row['stat'] if k == 0 else 'GREEN') for k, q in enumerate(rems)]
    hl = h_logit(lg, np.array(xs)); return dict(logit=float(np.prod(1 - hl)), h_logit=float(hl[0]))


_FIT = {}


def model_for(code):
    """chronological: dry races strictly before the target (Austin 2026 excluded)"""
    if code not in _FIT:
        o = ORDER[code]; tr = [r['meta']['code'] for r in DRY if r['ord'] < o and r['meta']['code'] != 'UNIS']; _FIT[code] = (fit_logit(tr), len(tr))
    return _FIT[code]
