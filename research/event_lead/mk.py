"""Trade-tape helpers"""
from sig import *
_T = {}


def tape(code):
    if code not in _T:
        d = pickle.loads((RAW / 'trades' / f'{code}.pkl').read_bytes()); o = {}
        for a, v in d['trades'].items():
            if not len(v): continue
            y = v[v[:, 3] == 1]; n = v[v[:, 3] == 0]; o[a] = dict(t=v[:, 0], p=v[:, 1], q=v[:, 2], yt=y[:, 0], yp=y[:, 1], nt=n[:, 0], np=n[:, 1])
        _T[code] = o
    return _T[code]


def mid(D, s, kind='mid'):
    """price proxy at time s (uses trades <= s). 'last' = last print"""
    j = np.searchsorted(D['t'], s, 'right') - 1
    if j < 0: return np.nan
    if kind == 'last': return D['p'][j]
    a = np.searchsorted(D['yt'], s, 'right') - 1; b = np.searchsorted(D['nt'], s, 'right') - 1
    if a < 0 or b < 0: return D['p'][j]
    A, B = D['yp'][a], D['np'][b]
    return D['p'][j] if B > A else (A + B) / 2   # crossed prints: one side is stale, use the newest


def fresh(D, s, w=1800):
    j = np.searchsorted(D['t'], s, 'right') - 1
    return j >= 0 and s - D['t'][j] <= w


def boot(vals, ids, f=lambda v: v.mean(), B=10000, seed=598):
    """race-block bootstrap of f(concatenated values)"""
    g = np.random.default_rng(seed); u = sorted(set(ids)); ids = np.array(ids); v = np.asarray(vals, float); ix = [np.where(ids == r)[0] for r in u]; out = []
    for _ in range(B): out.append(f(v[np.concatenate([ix[k] for k in g.integers(0, len(u), len(u))])]))
    return np.nanpercentile(out, [2.5, 97.5]).tolist()
