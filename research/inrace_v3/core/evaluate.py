"""The only scorer. evaluate(preds) with preds = {variant: {code: P(minutes, drivers)}} -> dict; run(arm_dir) does LORO for an arm's method.py."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
import panel as Q, numpy as np, math, json, pickle, importlib.util, time, traceback
THETA = [.03, .05, .075, .10, .15, .20, .25]; B = 10000


def fee(n, p): return math.ceil(round(.07 * n * p * (1 - p) * 100, 9)) / 100


def ll(P, w): return -np.log(np.clip(P[:, w], 1e-4, 1))


def brier(P, w): return ((P - np.eye(P.shape[1])[w]) ** 2).sum(1)


def rboot(x, seed=1):
    """race-block bootstrap of the mean over races; nan races dropped"""
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) < 2: return dict(mean=float(x.mean()) if len(x) else None, lo=None, hi=None, n=len(x))
    ix = np.random.default_rng(seed).integers(0, len(x), (B, len(x))); m = x[ix].mean(1)
    return dict(mean=float(x.mean()), lo=float(np.quantile(m, .025)), hi=float(np.quantile(m, .975)), n=len(x))


def trades(P, p, th):
    """simulated trades for one race at threshold th (see PROTOCOL)"""
    out = []; n = len(P['G']); bid, ask, mid = P['bid'], P['ask'], P['mid']
    for j in range(p.shape[1]):
        for k in range(n - 3):   # fill at k+1 <= n-3: no entry in the last 2 minutes
            if not np.isfinite(mid[k, j]) or abs(p[k, j] - mid[k, j]) <= th: continue
            s = 1 if p[k, j] > mid[k, j] else -1; pr = round(float(ask[k + 1, j] if s > 0 else 1 - bid[k + 1, j]), 4)
            if not .02 <= pr <= .98: continue
            m = int(5 / (pr + .07 * pr * (1 - pr)))
            while m and m * pr + fee(m, pr) > 5: m -= 1
            if not m: continue
            x = round(float(bid[-1, j] if s > 0 else 1 - ask[-1, j]), 4); f1 = fee(m, pr); f2 = fee(m, x) if 0 < x < 1 else 0.
            out.append(dict(race=P['code'], driver=P['AC'][j], side='YES' if s > 0 else 'NO', k=k, lap=int(P['lap'][k]), stat=str(P['stat'][k]), p=float(p[k, j]), mid=float(mid[k, j]), entry=pr, exit=x, n=m, fees=f1 + f2, pnl=m * (x - pr) - f1 - f2)); break
    return out


def trade_test(pr, codes=None):
    codes = codes or list(pr); TR = {c: {t: trades(Q.load(c), pr[c], t) for t in THETA} for c in codes}; pn = np.array([[sum(z['pnl'] for z in TR[c][t]) for t in THETA] for c in codes]); out = {}
    allt = []
    for i, c in enumerate(codes):
        o = np.delete(pn, i, 0).mean(0); b = max(range(len(THETA)), key=lambda k: (round(o[k], 9), k)); z = TR[c][THETA[b]]; out[c] = dict(theta=THETA[b], pnl=float(pn[i, b]), n=len(z), fees=sum(t['fees'] for t in z)); allt += z
    o = pn.mean(0); b = max(range(len(THETA)), key=lambda k: (round(o[k], 9), k))
    return dict(per_race=out, pnl=rboot([v['pnl'] for v in out.values()]), n_trades=len(allt), fees=float(sum(t['fees'] for t in allt)), stake=float(sum(t['n'] * t['entry'] for t in allt)), win_rate=float(np.mean([t['pnl'] > 0 for t in allt])) if allt else None,
                theta_final=THETA[b], mean_pnl_by_theta={str(t): float(v) for t, v in zip(THETA, o)}), allt


def score(pr, codes=None):
    """pr {code: P}. Full score dict vs market."""
    codes = codes or list(pr); R = {}; seg = {k: [] for k in ('ph0', 'ph1', 'ph2', 'green', 'neutral')}; sga = {k: [] for k in seg}; sab = {k: [] for k in seg}
    for c in codes:
        Z = Q.load(c); p = np.asarray(pr[c], float); assert p.shape == Z['pm'].shape, (c, p.shape); assert np.allclose(p.sum(1), 1, atol=1e-6) and np.isfinite(p).all(), c
        w = Z['w']; l, lm, la = ll(p, w), ll(Z['pm'], w), ll(Z['pa'], w); b, bm = brier(p, w), brier(Z['pm'], w); R[c] = dict(ll=float(l.mean()), ll_mkt=float(lm.mean()), brier=float(b.mean()), brier_mkt=float(bm.mean()), ll_add=float(la.mean()), brier_add=float(brier(Z['pa'], w).mean()), n=len(l))
        for k, m in dict(ph0=Z['phase'] == 0, ph1=Z['phase'] == 1, ph2=Z['phase'] == 2, green=~Z['neutral'], neutral=Z['neutral']).items():
            seg[k].append((l - lm)[m].mean() if m.any() else np.nan); sga[k].append((l - la)[m].mean() if m.any() else np.nan); sab[k].append((l[m].mean(), la[m].mean()) if m.any() else (np.nan, np.nan))
    D = [R[c]['ll'] - R[c]['ll_mkt'] for c in codes]
    return dict(ll=float(np.mean([R[c]['ll'] for c in codes])), ll_mkt=float(np.mean([R[c]['ll_mkt'] for c in codes])), brier=float(np.mean([R[c]['brier'] for c in codes])), brier_mkt=float(np.mean([R[c]['brier_mkt'] for c in codes])),
                ll_add=float(np.mean([R[c]['ll_add'] for c in codes])), diff_add=rboot([R[c]['ll'] - R[c]['ll_add'] for c in codes]), wins_add=int(sum(R[c]['ll'] < R[c]['ll_add'] for c in codes)), diff_brier_add=rboot([R[c]['brier'] - R[c]['brier_add'] for c in codes]),
                diff=rboot(D), diff_brier=rboot([R[c]['brier'] - R[c]['brier_mkt'] for c in codes]), wins=int(sum(x < 0 for x in D)), n_races=len(codes), per_race=R,
                seg={k: dict(rboot(v), ll=float(np.nanmean([a for a, _ in sab[k]])), mkt_add=float(np.nanmean([a for _, a in sab[k]])), vs_add=rboot(sga[k])) for k, v in seg.items()})


def evaluate(preds, arm_dir, extra=None):
    arm_dir = Path(arm_dir); arm_dir.mkdir(parents=True, exist_ok=True); out = {}; allt = {}
    for v, pr in preds.items(): out[v] = score(pr); out[v]['trade'], allt[v] = trade_test(pr)
    (arm_dir / 'results.json').write_text(json.dumps(dict(variants=out, trades=allt, extra=extra or {}), indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))
    (arm_dir / 'preds.pkl').write_bytes(pickle.dumps(preds))
    print(f'{"variant":26s} {"LL":>7s} {"vs mkt":>8s} {"vs mkt_add":>10s} {"95% CI vs add":>18s} wins_add {"PnL/race":>8s} {"CI":>16s} n')
    for v, o in sorted(out.items(), key=lambda z: z[1]['ll']):
        d, t = o['diff_add'], o['trade']; print(f"{v:26s} {o['ll']:7.4f} {o['diff']['mean']:+8.4f} {d['mean']:+10.4f} [{d['lo']:+.3f},{d['hi']:+.3f}] {o['wins_add']}/{o['n_races']} {t['pnl']['mean']:+8.2f} [{t['pnl']['lo']:+.2f},{t['pnl']['hi']:+.2f}] {t['n_trades']}")
    return out


def load_method(arm_dir):
    p = Path(arm_dir) / 'method.py'; s = importlib.util.spec_from_file_location('method_' + Path(arm_dir).name, p); m = importlib.util.module_from_spec(s); sys.path.insert(0, str(p.parent)); s.loader.exec_module(m); return m


def _one(a): d, tr, c = a; return c, load_method(d).predict(tr, c)


def run(arm_dir, procs=6):
    from multiprocessing import Pool
    ev = Q.races(); jobs = [(str(arm_dir), [x for x in ev if x != c], c) for c in ev]
    if procs > 1:
        with Pool(procs) as p: res = dict(p.imap_unordered(_one, jobs))
    else: res = dict(map(_one, jobs))
    return evaluate({v: {c: res[c][v] for c in ev} for v in res[ev[0]]}, arm_dir)


if __name__ == '__main__': t = time.time(); run(Path(sys.argv[1]).resolve(), int(sys.argv[2]) if len(sys.argv) > 2 else 6); print('sec', round(time.time() - t))
