import os
for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[k] = '1'
import sys; from pathlib import Path; H = Path(__file__).resolve().parent; V3 = H.parent; sys.path.insert(0, str(V3 / 'core'))
import evaluate as E, panel as Q, numpy as np, json, pickle, pandas as pd
from multiprocessing import Pool
assert os.environ.get('INRACE_ALLOW_AUSTIN') == '1' and not (H / 'result.json').exists()
C = lambda: E.load_method(V3 / 'arms' / 'C'); B = lambda: E.load_method(V3 / 'arms' / 'baseline')
def warm(a): tr, c = a; B().v2(tr, c); return a[1]
if __name__ == '__main__':
    ev = Q.races(); pre = ev[:ev.index('MEX')]; print(len(ev), 'pre-Austin', pre, flush=True)
    jobs = [(ev, 'UNIS'), (pre, 'UNIS')] + [([x for x in pre if x != q], q) for q in pre]
    with Pool(8) as p: p.map(warm, jobs, chunksize=1)
    out = {}; tr = {}; z = Q.load('UNIS')
    cmp = json.loads((V3 / 'arms/C/results.json').read_text())['variants']; bas = json.loads((V3 / 'arms/baseline/results.json').read_text())['variants']
    for tag, train in (('main', ev), ('pre_austin', pre)):
        p = dict(B().predict(train, 'UNIS')); c = C().predict(train, 'UNIS', variants=['C_sharp', 'C1now']); p.update(c)
        for v, x in p.items():
            s = E.score({'UNIS': x}); l, la, lm = E.ll(x, z['w']), E.ll(z['pa'], z['w']), E.ll(z['pm'], z['w']); th = (cmp.get(v) or bas.get(v))['trade']['theta_final']; t = E.trades(z, x, th)
            bl = lambda d: (lambda r: [float(d.mean()), float(np.quantile(r, .025)), float(np.quantile(r, .975))])(np.array([np.concatenate([d[i:i + 5] for i in ix * 5]).mean() for ix in np.random.default_rng(1).integers(0, len(d) // 5, (4000, len(d) // 5))]))
            out[f'{tag}:{v}'] = dict(ll=float(l.mean()), vs_market=bl(l - lm), vs_add=bl(l - la), brier=float(E.brier(x, z['w']).mean()), phase_ll={k: float(l[z['phase'] == k].mean()) for k in (0, 1, 2)}, green=float(l[~z['neutral']].mean()), neutral=float(l[z['neutral']].mean()) if z['neutral'].any() else None, theta=th, pnl=float(sum(q['pnl'] for q in t)), n_trades=len(t), fees=float(sum(q['fees'] for q in t)), trades=t)
        tr[tag] = p
    out['_info'] = dict(minutes=len(z['G']), win=z['win'], mins_by_phase=np.bincount(z['phase'], minlength=3).tolist(), status={s: int((z['stat'] == s).sum()) for s in set(z['stat'])}, market_add_phase={k: float(E.ll(z['pa'], z['w'])[z['phase'] == k].mean()) for k in (0, 1, 2)}, market_phase={k: float(E.ll(z['pm'], z['w'])[z['phase'] == k].mean()) for k in (0, 1, 2)}, market_add_brier=float(E.brier(z['pa'], z['w']).mean()), market_brier=float(E.brier(z['pm'], z['w']).mean()))
    (H / 'result.json').write_text(json.dumps(out, indent=1, default=float)); pickle.dump(dict(preds=tr, G=z['G'], AC=z['AC'], pm=z['pm'], pa=z['pa'], stat=z['stat'], lap=z['lap'], w=z['w']), open(H / 'preds.pkl', 'wb'))
    print(json.dumps(out['_info'], default=float))
    for k, o in out.items():
        if k[0] != '_': print(f"{k:24s} LL {o['ll']:.4f} vs mkt {o['vs_market'][0]:+.3f} [{o['vs_market'][1]:+.3f},{o['vs_market'][2]:+.3f}] vs add {o['vs_add'][0]:+.3f} [{o['vs_add'][1]:+.3f},{o['vs_add'][2]:+.3f}] brier {o['brier']:.3f} ph {[round(v,3) for v in o['phase_ll'].values()]} g {o['green']:.3f} n {o['neutral']} theta {o['theta']} pnl {o['pnl']:+.2f} n {o['n_trades']}")
