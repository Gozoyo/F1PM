"""Round 3 ML: shared paths, round2 data, bootstrap. Read-only use of round2/inrace_v3 code and caches (nothing written there)."""
import os
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(_k, '1')
import sys; sys.dont_write_bytecode = True
from pathlib import Path
ML = Path(__file__).resolve().parent; REV = ML.parents[1]; R2F = REV / 'round2' / 'form'; V3 = REV / 'inrace_v3'
sys.path[:0] = [str(R2F)]
import numpy as np, json, pickle
SEED = 598; B = 10000
STREET26 = {'AUS', 'MIA', 'CAN', 'MON', 'AZE', 'SIN', 'LASV'}          # round2 scenarios list (Madring not street)
STREETH = {'Melbourne', 'Miami', 'Montreal', 'Monte Carlo', 'Baku', 'Singapore', 'Las Vegas', 'Jeddah'}
POST = ['MEX', 'BRAZ', 'LASV', 'QATA']


def boot(x, seed=SEED):
    x = np.asarray(x, float); x = x[np.isfinite(x)]; n = len(x)
    if n < 2: return dict(mean=float(x.mean()) if n else None, se=None, lo=None, hi=None, n=n, wins=int((x < 0).sum()))
    m = x[np.random.default_rng(seed).integers(0, n, (B, n))].mean(1)
    return dict(mean=float(x.mean()), se=float(x.std(ddof=1) / n ** .5), lo=float(np.quantile(m, .025)), hi=float(np.quantile(m, .975)), n=n, wins=int((x < 0).sum()))


def verdict(b, n_min=8):
    """same rule as round2 scenarios: strong = CI excludes 0 and n >= 8; weak = |mean| >= .10 and >= 2/3 races same sign; negative = model better"""
    if b['n'] < 2 or b['lo'] is None: return 'none'
    if b['n'] >= n_min and (b['hi'] < 0 or b['lo'] > 0): return 'strong+' if b['hi'] < 0 else 'strong-'
    if b['n'] >= 4 and abs(b['mean']) >= .10 and (b['wins'] / b['n'] >= 2 / 3 if b['mean'] < 0 else b['wins'] / b['n'] <= 1 / 3): return 'weak+' if b['mean'] < 0 else 'weak-'
    return 'none'


def jdump(p, o): Path(p).write_text(json.dumps(o, indent=1, default=lambda z: z.tolist() if hasattr(z, 'tolist') else float(z) if isinstance(z, (np.floating, np.integer)) else str(z)), 'utf8')
