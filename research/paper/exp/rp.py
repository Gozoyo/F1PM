"""Paper experiments shared helpers (copy of round12/r12.py): paths, write guard, race bootstrap, verdicts."""
import os
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(_k, '1')
import sys, json, pickle, math
sys.dont_write_bytecode = True
from pathlib import Path
HERE = Path(__file__).resolve().parent; REV = HERE.parent.parent
sys.path.insert(0, str(HERE.parent)); import guard  # noqa: F401  (blocks writes outside reviewpaper)
import numpy as np
B = 10000; SEED = 598
CACHE = HERE / 'cache'; CACHE.mkdir(exist_ok=True)


def fee(c): return .07 * c * (1 - c)


def boot(x, b=B, seed=SEED, w=None):
    """race bootstrap of a mean (x per race). If w given: ratio sum(x)/sum(w)."""
    x = np.asarray(x, float)
    if w is None:
        ok = np.isfinite(x); x = x[ok]; n = len(x)
        if n == 0: return dict(mean=None, lo=None, hi=None, n=0)
        if n == 1: return dict(mean=float(x[0]), lo=None, hi=None, n=1)
        I = np.random.default_rng(seed).integers(0, n, (b, n)); m = x[I].mean(1); est = float(x.mean())
    else:
        w = np.asarray(w, float); ok = np.isfinite(x) & np.isfinite(w); x, w = x[ok], w[ok]; n = len(x)
        if n < 2: return dict(mean=float(x.sum() / w.sum()) if n else None, lo=None, hi=None, n=n)
        I = np.random.default_rng(seed).integers(0, n, (b, n)); m = x[I].sum(1) / np.maximum(w[I].sum(1), 1e-12); est = float(x.sum() / w.sum())
    o = dict(mean=est, lo=float(np.quantile(m, .025)), hi=float(np.quantile(m, .975)), lo90=float(np.quantile(m, .05)), hi90=float(np.quantile(m, .95)), n=int(n))
    if w is None:
        o['npos'] = int((x > 0).sum()); o['nneg'] = int((x < 0).sum())
        best = np.argmax(x) if est > 0 else np.argmin(x); o['without_best'] = float(np.delete(x, best).mean())
        o['verdict'] = verdict(o)
    return o


def verdict(o):
    if o.get('lo') is None: return 'none'
    m, lo, hi = o['mean'], o['lo'], o['hi']
    if lo > 0 or hi < 0:
        if np.sign(o['without_best']) == np.sign(m): return 'strong'
        return 'medium'
    if (o['lo90'] > 0 and o['npos'] >= 2 / 3 * o['n']) or (o['hi90'] < 0 and o['nneg'] >= 2 / 3 * o['n']): return 'medium'
    if m != 0: return 'weak'
    return 'none'


def fmt(o, d=3):
    if o is None or o.get('mean') is None: return 'n/a'
    if o.get('lo') is None: return f'{o["mean"]:+.{d}f}'
    return f'{o["mean"]:+.{d}f} [{o["lo"]:+.{d}f}, {o["hi"]:+.{d}f}]'


def fmtu(o, d=3):
    """unsigned format"""
    if o is None or o.get('mean') is None: return 'n/a'
    if o.get('lo') is None: return f'{o["mean"]:.{d}f}'
    return f'{o["mean"]:.{d}f} [{o["lo"]:.{d}f}, {o["hi"]:.{d}f}]'


def jdump(obj, path):
    def cv(o):
        if isinstance(o, dict): return {str(k): cv(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)): return [cv(v) for v in o]
        if isinstance(o, (np.floating,)): return None if not np.isfinite(o) else float(o)
        if isinstance(o, float): return None if not math.isfinite(o) else o
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, np.bool_): return bool(o)
        if isinstance(o, np.ndarray): return cv(o.tolist())
        return o
    Path(path).write_text(json.dumps(cv(obj), indent=1))


def load_pkl(p): return pickle.loads(Path(p).read_bytes())


STREET = {'Melbourne', 'Miami', 'Montreal', 'Monte Carlo', 'Baku', 'Singapore', 'Las Vegas', 'Jeddah'}   # round5/round3 list


def multi(diffs, b=B, seed=SEED):
    """family of paired per-race differences {name: array over the same races}: per-variant CI, Holm-adjusted bootstrap p, max-|t| simultaneous CI.
    Same resample indices for every variant."""
    names = list(diffs); X = np.array([np.asarray(diffs[k], float) for k in names]); R = X.shape[1]
    I = np.random.default_rng(seed).integers(0, R, (b, R)); M = X[:, I].mean(2)          # (k, b)
    est = X.mean(1); se = M.std(1)
    p = np.array([min(1., 2 * min((m <= 0).mean(), (m >= 0).mean())) for m in M])
    order = np.argsort(p); k = len(p); holm = np.empty(k); run = 0.
    for r, j in enumerate(order): run = max(run, min(1., (k - r) * p[j])); holm[j] = run
    t = np.abs((M - est[:, None]) / np.where(se > 0, se, 1)[:, None]).max(0); qc = float(np.quantile(t, .95))
    out = {}
    for j, nm in enumerate(names):
        o = boot(X[j]); o['p_boot'] = float(p[j]); o['p_holm'] = float(holm[j]); o['sim_lo'] = float(est[j] - qc * se[j]); o['sim_hi'] = float(est[j] + qc * se[j])
        o['verdict_raw'] = o['verdict']
        if o['verdict'] in ('strong', 'medium') and holm[j] >= .05: o['verdict'] = 'weak'
        out[nm] = o
    out['_maxt_crit'] = qc
    return out


def clipn(p, lo=1e-4):
    p = np.maximum(np.asarray(p, float), lo); return p / p.sum(-1, keepdims=True)
