"""Arm C diagnostics (not variants): lead/lag, paired tests vs C_sharp, coefficient bootstrap, ablations, truncation tests. Run after evaluate.py. python -X utf8 diag.py [src]"""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import method as m, evaluate as E, numpy as np, json, pickle, os
from multiprocessing import Pool
Q = m.Q; M = Q.M; EV = Q.races(); SRC = sys.argv[1] if len(sys.argv) > 1 else 'v2'
OUT = m.HERE if SRC == 'v2' else m.HERE.parent / ('C_' + SRC.replace(':', '_'))
ABL = [('C1now', True), ('C2', True), ('C2f', True), ('C3', True), ('k2', False), ('k2', True)]   # (variant, a fixed at 1)


def abl(c):
    tr = [x for x in EV if x != c]; Z = m.panels(tr + [c]); PR, PT = m.model_probs(tr, c, SRC)
    L = {}
    for h in (3, 10):   # model input h minutes old (first minute held): level information or timing?
        g = lambda P: P[np.maximum(np.arange(len(P)) - h, 0)]; pl = {q: g(P) for q, P in PR.items()}; L[f'C1now_modellag{h}'] = m.apply('C1now', Z[c], g(PT), m.select('C1now', Z, pl, tr))
    return c, L | {v + ('_a1' if f else ''): m.apply(v, Z[c], PT, m.select(v, Z, PR, tr, f)) for v, f in ABL}


def trunc(c):
    """rebuild market, status, phase and v2 of 6 minutes from truncated race data and compare with the cached panel / v2; prefix test of every feature set"""
    X = Q.loadX(c); z = m.panels([c])[c]; tr = [x for x in EV if x != c]; th = M.fit([Q.loadX(x) for x in tr]); P = m._mod('baseline').v2(tr, c); n = len(z['G']); bad = []
    for k in np.linspace(3, n - 1, 6).astype(int):
        T = z['G'][k]; Y = M.truncate(X, T); s = M.state(Y, T, th)
        if M.stat_at(Y, T) != z['stat'][k]: bad.append((int(k), 'status'))
        if min(max([l['n'] for l in Y['laps'] if l['e'] <= T], default=0), X['NL']) != z['lap'][k]: bad.append((int(k), 'lap'))
        if not np.allclose(M.simulate(s, th), P[k], atol=1e-6): bad.append((int(k), 'v2', float(np.abs(M.simulate(s, th) - P[k]).max())))
        q = Q.add_devig(Q.quotes(c, z['G'][:k + 1], z['AC']).mean(2))
        if not np.allclose(q, z['pa'][:k + 1]): bad.append((int(k), 'market'))
        zz = {a: (b[:k + 1] if isinstance(b, np.ndarray) and b.shape[:1] == (n,) else b) for a, b in z.items()}
        for v in m.VARIANTS:
            for o in m.options(v):
                f0, F0, _ = m.feats(v, z, P, o); f1, F1, _ = m.feats(v, zz, P[:k + 1], o)
                if not (np.allclose(f0[:k + 1], f1) and np.allclose(F0[:k + 1], F1)): bad.append((int(k), v, str(o)))
    d = np.diff(z['G']); lag = np.abs(z['pl'][1:] - z['pa'][:-1])[d == 60].max()
    return c, dict(bad=bad, max_lag_vs_shifted_pa=float(lag), candle_after_T=candle_after(c, z))


def candle_after(c, z):
    """number of quotes whose last candle ends after T (must be 0): remove every candle after T from the raw rows and compare at 5 minutes"""
    import pandas as pd; d, pre = M.KALSHI[c]; nb = 0
    for k in np.linspace(0, len(z['G']) - 1, 5).astype(int):
        for j, a in enumerate(z['AC']):
            f = d / f'candles1m_{pre}-{a}.json'; f = f if f.exists() else f.with_name(f.stem + '_live.json')
            if not f.exists(): continue
            r = [x for x in Q.candle_rows(M.JJ(f)) if x[0] <= z['G'][k] and x[1] is not None and x[2] is not None and not (x[1] <= 0 and x[2] >= .99)]
            v = (r[-1][1] + r[-1][2]) / 2 if r else np.nan
            nb += not np.isclose(v, z['mid'][k, j], equal_nan=True)
    return int(nb)


def lead():
    Z = m.panels(EV); PR = {}
    for c in EV: PR[c] = m.model_probs([x for x in EV if x != c], c, SRC)[1]
    out = {}; corr = lambda x, y: float(np.corrcoef(x, y)[0, 1]) if len(x) > 20 and x.std() > 0 and y.std() > 0 else np.nan
    for sc in ('logit', 'prob'):
        for grp in ('all', 'green', 'neutral'):
            T = {}
            for h in range(1, 11):
                R = {k: [] for k in ('model_leads', 'market_leads', 'b_model', 'b_market', 'gap')}
                for c in EV:
                    z = Z[c]; f = m.slog if sc == 'logit' else (lambda p: p); a, b = f(PR[c]), f(z['pa']); n = len(a); ix = np.arange(1, n - h)
                    if grp != 'all': ix = ix[z['neutral'][ix] == (grp == 'neutral')]
                    if len(ix) < 5: [R[k].append(np.nan) for k in R]; continue
                    k = (np.maximum(PR[c], z['pa'])[ix] >= .02); dm, dk = (a[ix] - a[ix - 1])[k], (b[ix] - b[ix - 1])[k]; fk, fm = (b[ix + h] - b[ix])[k], (a[ix + h] - a[ix])[k]
                    R['model_leads'].append(corr(dm, fk)); R['market_leads'].append(corr(dk, fm)); R['gap'].append(corr((a[ix] - b[ix])[k], fk))
                    q = np.linalg.lstsq(np.c_[dm, dk, np.ones(len(dm))], fk, rcond=None)[0]; R['b_model'].append(q[0]); R['b_market'].append(q[1])
                T[h] = {k: dict(E.rboot(v), per_race=dict(zip(EV, map(float, v)))) for k, v in R.items()}
            out[f'{sc}_{grp}'] = T
    ct = []
    for c in EV:
        a, b = m.slog(PR[c]), m.slog(Z[c]['pa']); k = np.maximum(PR[c], Z[c]['pa'])[1:] >= .02; ct.append(corr(np.diff(a, axis=0)[k], np.diff(b, axis=0)[k]))
    out['contemporaneous_logit'] = E.rboot(ct); return out


def coefs(B=400):
    Z = m.panels(EV); PR = {c: m.model_probs([x for x in EV if x != c], c, SRC)[1] for c in EV}; out = {}; g = np.random.default_rng(1)
    for v, o in (('C_sharp', {}), ('C1', {}), ('C1now', {}), ('C2', dict(sub=0)), ('C2', dict(sub=1)), ('C2f', dict(g=.85)), ('C2f', dict(g=.5)), ('C3', dict(tau=5.)), ('C3', dict(tau=15.)), ('C3', dict(tau=1e9))):
        D, na = m.stack(v, Z, PR, EV, o); lam, b0 = m.setup(D, na, .1, .01); b = m.fit(D, np.full(18, 1 / 18), lam, b0); S = [m.fit(D, np.bincount(g.integers(0, 18, 18), minlength=18) / 18, lam, b0, b) for _ in range(B)]
        out[v + str(o)] = dict(b=b.tolist(), lo=np.quantile(S, .025, 0).tolist(), hi=np.quantile(S, .975, 0).tolist(), n_a=na)
    return out


if __name__ == '__main__':
    pr = pickle.loads((OUT / 'preds.pkl').read_bytes()); res = {}
    with Pool(5) as p: A = dict(p.imap_unordered(abl, EV)); tr = p.map_async(trunc, ['ITA', 'MON', 'DUT', 'AUS', 'BRI']).get() if SRC == 'v2' else []
    ab = {v: {c: A[c][v] for c in EV} for v in A[EV[0]]}; S = {v: E.score(x) for v, x in {**pr, **ab}.items()}; base = S['C_sharp']['per_race']
    f = lambda v, ref: dict(E.rboot([S[v]['per_race'][c]['ll'] - ref[c]['ll'] for c in EV]), wins=int(sum(S[v]['per_race'][c]['ll'] < ref[c]['ll'] for c in EV)), per_race={c: S[v]['per_race'][c]['ll'] - ref[c]['ll'] for c in EV})
    res['scores'] = {v: dict(ll=s['ll'], brier=s['brier'], diff_add=s['diff_add'], vs_C_sharp=f(v, base)) for v, s in S.items()}
    seg = {}   # C1now vs C_sharp by segment
    for v in pr:
        seg[v] = {}
        for k, mk in dict(ph0=lambda z: z['phase'] == 0, ph1=lambda z: z['phase'] == 1, ph2=lambda z: z['phase'] == 2, green=lambda z: ~z['neutral'], neutral=lambda z: z['neutral']).items():
            x = []
            for c in EV:
                z = Q.load(c); i = mk(z); x.append((E.ll(pr[v][c], z['w']) - E.ll(pr['C_sharp'][c], z['w']))[i].mean() if i.any() else np.nan)
            seg[v][k] = E.rboot(x)
    res['seg_vs_C_sharp'] = seg; res['truncation'] = dict(tr); res['coef_boot'] = coefs(); res['leadlag'] = lead()
    (OUT / 'diag.json').write_text(json.dumps(res, indent=1))
    for v, s in res['scores'].items(): d = s['vs_C_sharp']; print(f"{v:10s} LL {s['ll']:.4f} vs add {s['diff_add']['mean']:+.4f} [{s['diff_add']['lo']:+.3f},{s['diff_add']['hi']:+.3f}]  vs C_sharp {d['mean']:+.4f} [{d['lo']:+.3f},{d['hi']:+.3f}] {d['wins']}/18")
    print({v: {k: [round(x[y], 3) for y in ('mean', 'lo', 'hi')] for k, x in s.items()} for v, s in seg.items()})
    print('trunc', res['truncation'])
    for k, s in res['coef_boot'].items(): print(k, ' '.join(f"{b:+.2f}[{l:+.2f},{h:+.2f}]" for b, l, h in zip(s['b'], s['lo'], s['hi'])))
    L = res['leadlag']; print('contemp', L.pop('contemporaneous_logit'))
    for g, t in L.items():
        for k in ('model_leads', 'market_leads', 'b_model', 'b_market', 'gap'): print(f'{g:14s} {k:12s}', ' '.join(f"{h}:{t[h][k]['mean']:+.3f}[{t[h][k]['lo']:+.2f},{t[h][k]['hi']:+.2f}]" for h in (1, 2, 3, 5, 10)))
