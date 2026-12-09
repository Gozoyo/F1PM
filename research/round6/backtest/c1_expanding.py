"""Expanding-window C1now (second stage on earlier races only), re-run of inrace_v3/core/expand.py logic; saves per-minute preds here."""
import os
for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[k] = '1'
import sys, pickle, time; sys.dont_write_bytecode = True
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); import guard
V3 = HERE.parents[1] / 'inrace_v3'; sys.path.insert(0, str(V3 / 'core'))
import evaluate as E, panel as Q, numpy as np
m = E.load_method(Q.V3 / 'arms' / 'C'); ev = Q.races(); B = E.load_method(Q.V3 / 'arms' / 'baseline')
V = {c: B.v2([x for x in ev if x != c], c) for c in ev}; Z = m.panels(ev)
out = {}
for i in range(5, len(ev)):
    t = time.time(); c = ev[i]; tr = ev[:i]; h = m.select('C1now', Z, V, tr)
    out[c] = dict(C1now=m.apply('C1now', Z[c], V[c], h), v2=V[c], train=tr)
    print(c, len(tr), 'secs %.0f' % (time.time() - t), flush=True)
(HERE / 'c1_expanding.pkl').write_bytes(pickle.dumps(out))
print('done', list(out))
