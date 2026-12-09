"""Arm D diagnostics (nothing here is a variant). Run after evaluate.py. writes diag.json"""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import method as m, evaluate as E, numpy as np, json, pickle
from multiprocessing import Pool
Q = m.Q; M = Q.M; EV = Q.races(); V = m.VARIANTS; FIT = lambda c: json.loads((m.HERE / 'fits' / f'{c}.json').read_text()); _Z = {}


def Zs():
    """inputs; every first-stage prediction is the single-LORO one, hence the same whichever race is the test race"""
    if not _Z: _Z.update(m.inputs([x for x in EV if x != EV[0]], EV[0]))
    return _Z


def L(p, w): return float(E.ll(p, w).mean())


def dropfit(d):
    """race d removed from training (and scoring): LL of every other race, penalties re-used from the main run of that fold"""
    Z = Zs(); o = {}
    for c in EV:
        if c == d: continue
        tr = [x for x in EV if x not in (c, d)]; fi = FIT(c)
        for v in V:
            lam, b0 = m.lams(v, fi[v]['la'], fi[v]['lb']); b = m.fit(m.stack(Z, v, tr), np.full(len(tr), 1 / len(tr)), lam, b0); o.setdefault(v, {})[c] = L(m.apply(Z[c], v, b), Z[c]['w'])
    return d, o


def noITA(c): Z = Zs(); tr = [x for x in EV if x not in (c, 'ITA')]; return c, {v: m.select(Z, v, tr) for v in ('D_sharp', 'D_min', 'D_int', 'D_nov2')}


def expand(c):
    """second stage fitted on earlier races only (first stages unchanged, i.e. v2 structural parameters still LORO)"""
    Z = Zs(); G0 = {x: Q.load(x)['G'][0] for x in EV}; tr = [x for x in EV if G0[x] < G0[c]]
    if len(tr) < 5: return c, None
    return c, {v: L(m.apply(Z[c], v, m.select(Z, v, tr)['b']), Z[c]['w']) for v in ('D_sharp', 'D_min', 'D_int', 'D_nov2')}


def trunc(c):
    """end to end: rebuild market, status, lap, v2 state + simulation, B features + models, gap from data truncated at T; compare final D probabilities with preds.pkl"""
    Bm = m._mod('B'); X = Q.loadX(c); z = Q.load(c); tr = [x for x in EV if x != c]; th = M.fit([Q.loadX(x) for x in tr]); bad = []; fi = FIT(c); PP = pickle.loads((m.HERE / 'preds.pkl').read_bytes()); n = 0; mx = 0.
    mo = Bm.model(); T0 = Bm.T0
    for k in np.unique(np.linspace(1, len(z['G']) - 1, 12).astype(int)):
        T = z['G'][k]; Y = M.truncate(X, T); R = Bm.F.features(Y, T)[None].astype('f4').astype(float); l = T0.floor(T0.pred_logit(mo['logit'], Bm.F.logit_X(R))); g = T0.floor(T0.pred_gbm(mo['gbm'], Bm.F.gbm_X(R))); e = T0.floor(T0.ens(l, g, mo['w']))
        v2 = M.simulate(M.state(Y, T, th), th)[None]; st = M.stat_at(Y, T); lap = min(max([q['n'] for q in Y['laps'] if q['e'] <= T], default=0), X['NL'])
        d, pre = M.KALSHI[c]; mid = []
        for a in z['AC']:   # market from the raw candles ending <= T only
            f = d / f'candles1m_{pre}-{a}.json'; f = f if f.exists() else f.with_name(f.stem + '_live.json'); r = [x for x in Q.candle_rows(M.JJ(f)) if x[0] <= T and x[1] is not None and x[2] is not None and not (x[1] <= 0 and x[2] >= .99)] if f.exists() else []
            mid.append((r[-1][1] + r[-1][2]) / 2 if r else np.nan)
        zz = dict(pa=Q.add_devig(np.array(mid)[None]), frac=np.array([lap / X['NL']]), neutral=np.array([st != 'GREEN'])); Zt = dict(F=m.feats(zz, v2, g, e, R[..., Bm.F.IX['gap']]))
        for v in V:
            p = m.apply(Zt, v, np.array([fi[v]['b'][s] for s in m.SPEC[v]])); dd = float(np.abs(p[0] - PP[v][c][k]).max()); mx = max(mx, dd); n += 1
            if dd > 1e-4: bad.append((int(k), v, dd))
    return c, dict(checks=n, bad=bad, max_abs=mx)


def boot(v, B=400):
    Z = Zs(); D = m.stack(Z, v, EV); R = len(EV); fi = [FIT(c)[v] for c in EV]; la, lb = np.median([f['la'] for f in fi]), np.median([f['lb'] for f in fi]); lam, b0 = m.lams(v, la, lb); g = np.random.default_rng(1); b = m.fit(D, np.full(R, 1 / R), lam, b0)
    S = np.array([m.fit(D, np.bincount(g.integers(0, R, R), minlength=R) / R, lam, b0, b) for _ in range(B)]); return v, {s: (float(b[i]), float(np.quantile(S[:, i], .025)), float(np.quantile(S[:, i], .975))) for i, s in enumerate(m.SPEC[v])}


if __name__ == '__main__':
    PR = pickle.loads((m.HERE / 'preds.pkl').read_bytes()); ext = {}
    for k, a, v in (('benter_add', 'baseline', 'benter_add'), ('mkt_add', 'baseline', 'mkt_add'), ('v2', 'baseline', 'v2'), ('B_gbm', 'B', 'B_gbm'), ('C1now', 'C', 'C1now')): ext[k] = pickle.loads((m.HERE.parent / a / 'preds.pkl').read_bytes())[v]
    for s in ('B_B_ens', 'B_B_gbm'):
        f = m.HERE.parent / f'C_{s}' / 'preds.pkl'
        if f.exists(): ext[f'C1now_{s}'] = pickle.loads(f.read_bytes())['C1now']
    S = {v: {c: L(p[c], Q.load(c)['w']) for c in EV} for v, p in {**PR, **ext}.items()}; df = lambda a, b, cs=EV: dict(E.rboot([S[a][c] - S[b][c] for c in cs]), wins=int(sum(S[a][c] < S[b][c] for c in cs)))
    res = dict(per_race=S); sh = lambda d: f"{d['mean']:+.4f} [{d['lo']:+.3f},{d['hi']:+.3f}] {d.get('wins', '')}"
    print('== vs D_sharp | vs benter_add | vs C1now'); res['vs'] = {}
    for v in S: res['vs'][v] = {r: df(v, r) for r in ('D_sharp', 'benter_add', 'C1now', 'mkt_add')}; print(f"{v:14s} {np.mean(list(S[v].values())):.4f}", ' | '.join(sh(res['vs'][v][r]) for r in ('D_sharp', 'benter_add', 'C1now')))
    print('== segments vs D_sharp'); res['seg'] = {}
    for v in V[1:]:
        res['seg'][v] = {}
        for k, mk in dict(ph0=lambda z: z['phase'] == 0, ph1=lambda z: z['phase'] == 1, ph2=lambda z: z['phase'] == 2, green=lambda z: ~z['neutral'], neutral=lambda z: z['neutral']).items():
            x = []
            for c in EV: z = Q.load(c); i = mk(z); x.append((E.ll(PR[v][c], z['w']) - E.ll(PR['D_sharp'][c], z['w']))[i].mean() if i.any() else np.nan)
            res['seg'][v][k] = E.rboot(x)
        print(v, {k: sh(d) for k, d in res['seg'][v].items()})
    print('== coefficients across folds (median [min,max]) and penalties'); res['coef'] = {}; F = {c: FIT(c) for c in EV}
    for v in V:
        res['coef'][v] = {s: [float(f([F[c][v]['b'][s] for c in EV])) for f in (np.median, min, max)] for s in m.SPEC[v]}; cnt = lambda k: {x: sum(F[c][v][k] == x for c in EV) for x in sorted({F[c][v][k] for c in EV})}
        print(v, ' '.join(f"{s} {a:+.2f}[{b:+.2f},{c:+.2f}]" for s, (a, b, c) in res['coef'][v].items()), 'la', cnt('la'), 'lb', cnt('lb'), 'inner', round(np.mean([F[c][v]['inner'] for c in EV]), 4))
    print('== per race LL'); cols = ['mkt_add', 'v2', 'B_gbm', 'C1now'] + V; print('race ' + ' '.join(f'{x[:8]:>8s}' for x in cols))
    for c in EV: print(f'{c:5s}' + ' '.join(f'{S[x][c]:8.3f}' for x in cols), Q.load(c)['win'], Q.load(c)['lap'][-1])
    print('== worst minutes (variant minus mkt_add) per race, D_int'); res['worst'] = {}
    for c in EV:
        z = Q.load(c); x = E.ll(PR['D_int'][c], z['w']) - E.ll(z['pa'], z['w']); k = np.argsort(-x)[:3]; res['worst'][c] = [dict(k=int(i), lap=int(z['lap'][i]), stat=str(z['stat'][i]), d=float(x[i]), p=float(PR['D_int'][c][i, z['w']]), mkt=float(z['pa'][i, z['w']]), v2=float(ext['v2'][c][i, z['w']]), B=float(ext['B_gbm'][c][i, z['w']]), top=z['AC'][int(PR['D_int'][c][i].argmax())]) for i in k]
        w = res['worst'][c][0]; print(c, z['win'], w)
    print('== drop race from scoring only: v - mkt_add / v - D_sharp'); res['drop_score'] = {}
    for d in EV:
        cs = [c for c in EV if c != d]; res['drop_score'][d] = {v: (df(v, 'mkt_add', cs), df(v, 'D_sharp', cs)) for v in V[1:]}; print(d, ' ; '.join(f'{v}: {sh(a)} / {sh(b)}' for v, (a, b) in res['drop_score'][d].items() if v in ('D_min', 'D_int', 'D_nov2')), flush=True)
    with Pool(5) as p:
        tr = p.map_async(trunc, ['ITA', 'MON', 'DUT', 'AUS', 'BRI'], chunksize=1); dr = p.map_async(dropfit, EV, chunksize=1); bo = p.map_async(boot, V, chunksize=1); ni = p.map_async(noITA, [c for c in EV if c != 'ITA'], chunksize=1); ex = p.map_async(expand, EV, chunksize=1)
        res['drop_refit'] = dict(dr.get()); res['trunc'] = dict(tr.get()); res['boot'] = dict(bo.get()); ni = dict(ni.get()); ex = {c: x for c, x in ex.get() if x}
    print('== drop race from training AND scoring (penalties of main run): v - mkt_add mean, v - D_sharp [CI]')
    for d in EV:
        o = res['drop_refit'][d]; cs = [c for c in EV if c != d]; print(d, ' ; '.join(f"{v}: {np.mean([o[v][c] - S['mkt_add'][c] for c in cs]):+.4f} / {sh(E.rboot([o[v][c] - o['D_sharp'][c] for c in cs]))}" for v in V[1:]))
    Z = Zs(); print('== ITA removed, penalties re-selected'); o = {v: {c: L(m.apply(Z[c], v, ni[c][v]['b']), Z[c]['w']) for c in ni} for v in next(iter(ni.values()))}; cs = list(ni); res['noITA'] = o
    for v in o: print(v, f'{np.mean(list(o[v].values())):.4f}', 'vs add', sh(E.rboot([o[v][c] - S['mkt_add'][c] for c in cs])), 'vs sharp', sh(E.rboot([o[v][c] - o['D_sharp'][c] for c in cs])))
    cs = sorted(ex, key=lambda c: Q.load(c)['G'][0]); res['expand'] = ex; print('== expanding window', cs)
    for v in ex[cs[0]]: print(v, 'vs add', sh(E.rboot([ex[c][v] - S['mkt_add'][c] for c in cs])), 'vs sharp', sh(E.rboot([ex[c][v] - ex[c]['D_sharp'] for c in cs])))
    print('== trunc', res['trunc']); print('== race bootstrap of coefficients (18 races, median penalties)')
    for v, b in res['boot'].items(): print(v, ' '.join(f'{s} {x:+.2f}[{l:+.2f},{h:+.2f}]' for s, (x, l, h) in b.items()))
    (m.HERE / 'diag.json').write_text(json.dumps(res, indent=1, default=float))
