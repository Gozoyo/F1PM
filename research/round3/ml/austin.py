"""Austin (UNIS) one-time hold-out for Part 2. Run once, after p2_eval. Caches that v3 code would write are redirected to round3/ml/cache."""
import os, shutil
os.environ['INRACE_ALLOW_AUSTIN'] = '1'
from mlcommon import *
assert not (ML / 'austin_result.json').exists(), 'Austin already opened'
CA = ML / 'cache'; (CA / 'A').mkdir(parents=True, exist_ok=True); (CA / 'B').mkdir(parents=True, exist_ok=True)
for f in (V3 / 'arms/A/cache').glob('rs_*.pkl'):
    if not (CA / 'A' / f.name).exists(): shutil.copy(f, CA / 'A' / f.name)
sys.path[:0] = [str(V3 / 'arms/B'), str(V3 / 'arms/A'), str(V3 / 'core')]
import importlib.util


def load(name, path):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


import p2_run as R, evaluate as E, panel as Q, xgboost as xgb
if __name__ == '__main__':
    ev = json.loads((V3 / 'races.json').read_text())['eval']
    FB = load('featuresB', V3 / 'arms/B/features.py'); FB.BC = CA / 'B'; sys.modules['features'] = FB
    BM = load('methodB', V3 / 'arms/B/method.py'); AM = load('methodA', V3 / 'arms/A/method.py'); AM.A.CA = CA / 'A'
    z = Q.load('UNIS'); tab = FB.table('UNIS'); a3 = AM.first(ev, 'UNIS')['A3']; bg = BM.raw('UNIS')['B_gbm']
    X, names, lm, ex = R.race_data('UNIS', z, tab, a3, bg); D = R.load_all(ev); D['UNIS'] = dict(X=X, names=names, lm=lm, ex=ex, w=z['w'], n=len(z['G']), AC=z['AC'])
    AP = pickle.loads((V3 / 'austin_holdout/preds.pkl').read_bytes())['preds']['main']; P2 = json.loads((ML / 'p2_results.json').read_text())
    preds = {k: AP[k] for k in ('market', 'mkt_add', 'benter_add', 'C1now')}; cfgs = {}
    for v, extra in R.VARS.items():
        cfg, n, _ = R.choose(D, ev, extra); m = R.fit(D, ev, extra, cfg, n) if n else None; preds[v] = R.predict(m, D['UNIS'], extra, n); cfgs[v] = (cfg, n)
    preds['A3'] = np.maximum(a3, 1e-4) / np.maximum(a3, 1e-4).sum(1, keepdims=True); out = dict(_info=dict(minutes=len(z['G']), win=z['win'], status={s: int((z['stat'] == s).sum()) for s in set(z['stat'])}, cfgs=cfgs))
    la = E.ll(z['pa'], z['w']); k5 = np.arange(len(la)) < 5
    for v, p in preds.items():
        l = E.ll(p, z['w']); th = P2['variants'].get(v, {}).get('trade', {}).get('theta_final'); t = E.trades(z, p, th) if th else []
        out[v] = dict(ll=float(l.mean()), vs_add=float((l - la).mean()), first5_vs_add=float((l - la)[k5].mean()), rest_vs_add=float((l - la)[~k5].mean()), phase={k: float((l - la)[z['phase'] == k].mean()) for k in (0, 1, 2)},
                      status={s: float((l - la)[z['stat'] == s].mean()) for s in set(z['stat'])}, theta=th, pnl=float(sum(q['pnl'] for q in t)), n_trades=len(t), trades=t)
        print(f"{v:11s} LL {l.mean():.4f} vs add {(l - la).mean():+.4f} first5 {(l - la)[k5].mean():+.3f} rest {(l - la)[~k5].mean():+.3f} pnl {out[v]['pnl']:+.2f} ({len(t)})", flush=True)
    # hedge rule (pole / Kalshi T1 favourite)
    P1 = pickle.loads((ML / 'p1_preds.pkl').read_bytes()); i = [j for j in P1['MK'] if P1['rows'][j]['code'] == 'UNIS'][0]; r = P1['rows'][i]; MK = P1['MK'][i]; H = {}
    for who, k0 in (('pole', 0), ('fav', int(np.argmax(MK['pa'])))):
        a = r['ac'][k0]; ask = float(MK['ask'][k0]); j = z['AC'].index(a); win = float(j == z['w']); buy = 10 * ask + E.fee(10, ask); hold = 10 * win - buy
        for trig in ('GBR', 'C1now', 'market_only'):
            p = preds['mkt_add' if trig == 'market_only' else trig][:, j]; mid = z['mid'][:, j]; hit = next((k for k in range(len(mid) - 1) if np.isfinite(mid[k]) and mid[k] - mid[0] >= .15 and (trig == 'market_only' or p[k] - p[0] >= .15)), None)
            hed = hold if hit is None else 5 * float(z['bid'][hit + 1, j]) - E.fee(5, float(z['bid'][hit + 1, j])) + 5 * win - buy; H[f'{who}|{trig}'] = dict(driver=a, ask=ask, win=win, hold=hold, hedge=hed, trig_min=hit)
    out['hedge'] = H; print(json.dumps(H, default=float)); jdump(ML / 'austin_result.json', out); pickle.dump(preds, open(ML / 'austin_preds.pkl', 'wb'))
