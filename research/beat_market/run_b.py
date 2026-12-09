"""Part B: folds, market-aware layers, one-time Monza scoring, block bootstrap, charts.   python -I -X utf8 run_b.py
Monza (ITA) is never in any training set. LORO folds for BEL/HUN/DUT train on the other two training races; the Monza fold trains on all three.
Blend weights and the delta slope are fitted on out-of-fold model probabilities of the fold's training races."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
import model_v2 as M, numpy as np, pandas as pd, json, pickle, time
from multiprocessing import Pool
R = M.R; TR = ('BEL', 'HUN', 'DUT'); WIN = dict(BEL='ANT', HUN='NOR', DUT='NOR', ITA='ANT')
KDIR = {c: M.DIR[c] / 'kalshi' for c in (*TR, 'ITA')}
key = lambda c, tr: f'{c}|{"+".join(tr)}'
FOLDS = {'BEL': ('HUN', 'DUT'), 'HUN': ('BEL', 'DUT'), 'DUT': ('BEL', 'HUN'), 'ITA': TR}
oof = lambda tr: {c: tuple(x for x in tr if x != c) for c in tr}


def job(a):
    c, tr, out = a; th = M.fit([M.load(x) for x in tr]); X = M.load(c); G = M.minutes(X); P, I = [], []
    for k, T in enumerate(G):
        s = M.state(X, T, th)
        if k % 10 == 0:
            Y = M.state(M.truncate(X, T), T, th)
            for q in s: assert (s[q] == Y[q] if isinstance(s[q], str) else np.allclose(s[q], Y[q], equal_nan=True)), ('LOOK-AHEAD', c, M.hm(T), q)
        P.append(M.simulate(s, th)); I.append((s['lap'], s['stat'], [round(float(v), 3) for v in s['slope']]))
    print('done', key(c, tr), len(G), flush=True)
    return key(c, tr), dict(G=G, P=np.array(P), info=I, AC=X['AC'], th=th, lap_end={n: min((l['e'] for l in X['laps'] if l['n'] == n), default=None) for n in range(1, X['NL'] + 1)}, status=X['status'])


def market(c, G, AC):
    out = np.full((len(G), len(AC)), np.nan)
    for j, a in enumerate(AC):
        f = KDIR[c] / f'candles1m_KXF1RACE-{c}GP26-{a}.json'
        if not f.exists(): continue
        z = sorted(json.loads(f.read_text('utf8'))['candlesticks'], key=lambda k: k['end_period_ts'])
        g = lambda v: np.nan if v is None else float(v)
        d = pd.DataFrame([(k['end_period_ts'], g(k['yes_bid']['close']), g(k['yes_ask']['close'])) for k in z], columns=['t', 'b', 'a']).set_index('t').ffill()
        m = ((d.a + d.b) / 2); out[:, j] = m.reindex(m.index.union(G)).ffill().reindex(G).values
    assert np.isnan(out).all(0).sum() <= 1, c  # only a driver with no market (TSU) may be missing
    over = np.nansum(out, 1); out = np.where(np.isnan(out) | (out <= 0), .0005, out); return out / out.sum(1, keepdims=True), over


def newton_blend(sets):  # sets: list of (log pm, log po, winner col); equal weight per race
    b = np.array([.5, .5])
    def o(b):
        f, g, H = 0., np.zeros(2), 1e-9 * np.eye(2)
        for lm, lo, w in sets:
            Z = np.stack([lm, lo], 2); u = Z @ b; u -= u.max(1, keepdims=True); p = np.exp(u); p /= p.sum(1, keepdims=True); m = (p[..., None] * Z).sum(1); n = len(lm)
            f -= np.log(p[:, w]).mean(); g -= (Z[:, w] - m).mean(0); H = H + (np.einsum('td,tda,tdb->ab', p, Z, Z) - m.T @ m) / n
        return f, g, H
    for _ in range(200):
        f, g, H = o(b); s = np.linalg.solve(H, g); t = 1.
        while o(b - t * s)[0] > f and t > 1e-9: t /= 2
        b = b - t * s
        if abs(t * s).max() < 1e-10: break
    return b


def pool(pm, po, b): u = b[0] * np.log(pm) + b[1] * np.log(po); u -= u.max(1, keepdims=True); p = np.exp(u); return p / p.sum(1, keepdims=True)
def lg(p): p = np.clip(p, .005, .995); return np.log(p / (1 - p))


def delta_xy(pm, po):
    x, y = [], []; lm, lo = lg(pm), lg(po)
    for t in range(3, len(pm) - 5):
        s = pm[t] >= .02; x += list((lo[t] - lo[t - 3])[s]); y += list((lm[t + 5] - lm[t])[s])
    return np.array(x), np.array(y)


def ols(x, y): xc = x - x.mean(); return float(xc @ (y - y.mean()) / (xc @ xc))


def delta_fit(XY, order):
    c = ols(np.concatenate([XY[r][0] for r in order]), np.concatenate([XY[r][1] for r in order])); oos = {}
    for r in order:
        o = [q for q in order if q != r]; tr = ols(np.concatenate([XY[q][0] for q in o]), np.concatenate([XY[q][1] for q in o]))
        oos[r] = dict(train_slope=tr, heldout_slope=ols(*XY[r]), oos_corr=float(np.corrcoef(tr * XY[r][0], XY[r][1])[0, 1]), n=len(XY[r][0]))
    keep = c > 0 and all(v['train_slope'] > 0 and v['heldout_slope'] > 0 for v in oos.values())  # positive in every held-out race
    return c, keep, oos


def delta_adj(pm, po, c):
    d = np.zeros_like(pm); lo = lg(po); d[3:] = lo[3:] - lo[:-3]; u = np.log(pm / (1 - pm)) + c * d; p = 1 / (1 + np.exp(-u)); return p / p.sum(1, keepdims=True)


def boot(ds, rng, B=4000):  # list of per-race minute difference series; 5-minute blocks within race; mean of race means
    res = np.zeros(B)
    for d in ds:
        bl = [d[i:i + 5] for i in range(0, len(d), 5)]; n = len(bl); S = np.array([b.sum() for b in bl]); L = np.array([len(b) for b in bl])
        ix = rng.integers(0, n, (B, n)); res += S[ix].sum(1) / L[ix].sum(1)
    res /= len(ds); return dict(mean=float(np.mean([d.mean() for d in ds])), lo=float(np.quantile(res, .025)), hi=float(np.quantile(res, .975)), p_better=float((res < 0).mean()))


def main():
    jobs = {}
    for c, tr in FOLDS.items():
        jobs[key(c, tr)] = (c, tr, 0)
        for q, t2 in oof(tr).items(): jobs[key(q, t2)] = (q, t2, 0)
    TAG = 'redfix_' if M.RED_FIX else 'asrun_'; cache = R / f'{TAG}_preds.pkl'; base = R / 'asrun__preds.pkl'
    if cache.exists(): PR = pickle.loads(cache.read_bytes())
    elif M.RED_FIX:  # only DUT and ITA have a red flag; BEL/HUN forecasts are unchanged
        PR = pickle.loads(base.read_bytes())
        with Pool(5) as p: PR.update(dict(p.imap_unordered(job, [a for a in jobs.values() if a[0] in ('DUT', 'ITA')], chunksize=1)))
        cache.write_bytes(pickle.dumps(PR))
    else:
        with Pool(4) as p: PR = dict(p.imap_unordered(job, sorted(jobs.values(), key=lambda a: -M.NLAPS[a[0]]), chunksize=1))
        cache.write_bytes(pickle.dumps(PR))
    MK = {c: market(c, PR[key(c, FOLDS[c])]['G'], PR[key(c, FOLDS[c])]['AC']) for c in FOLDS}; OV = {c: float(np.mean(v[1])) for c, v in MK.items()}; MK = {c: v[0] for c, v in MK.items()}
    V = ['market', 'model_v2', 'benter', 'delta_adj']; LL = {}; BR = {}; W = {}; paths = {}; DL = {}
    for c, tr in FOLDS.items():
        z = PR[key(c, tr)]; pm, po = MK[c], z['P']; w = z['AC'].index(WIN[c]); sets = []; XY = {}
        for q, t2 in oof(tr).items():
            zz = PR[key(q, t2)]; sets.append((np.log(MK[q]), np.log(zz['P']), zz['AC'].index(WIN[q]))); XY[q] = delta_xy(MK[q], zz['P'])
        b = newton_blend(sets); s, keep, oos = delta_fit(XY, tr); pr = dict(market=pm, model_v2=po, benter=pool(pm, po, b), delta_adj=delta_adj(pm, po, s if keep else 0.))
        pr['delta_forced'] = delta_adj(pm, po, s)  # information only: what the slope would have done if it had not been gated
        eye = np.eye(pm.shape[1])[w]; W[c] = dict(a=float(b[0]), b=float(b[1]), train=tr, in_sample_LL=[float(-np.mean(b_)) for b_ in [[np.log(pool(np.exp(l), np.exp(o), b)[:, k]).mean() for l, o, k in sets]]][0])
        DL[c] = dict(slope=s, kept=bool(keep), oos=oos); paths[c] = pr
        LL[c] = {v: -np.log(np.clip(p[:, w], 1e-4, 1)) for v, p in pr.items()}; BR[c] = {v: float(((p - eye) ** 2).sum(1).mean()) for v, p in pr.items()}
    rng = np.random.default_rng(1); al = V + ['delta_forced']
    tab = {v: dict(monza=float(LL['ITA'][v].mean()), **{c: float(LL[c][v].mean()) for c in TR}, loro_mean=float(np.mean([LL[c][v].mean() for c in FOLDS])), train3_mean=float(np.mean([LL[c][v].mean() for c in TR]))) for v in al}
    bt = {v: dict(monza=boot([LL['ITA'][v] - LL['ITA']['market']], rng), loro4=boot([LL[c][v] - LL[c]['market'] for c in FOLDS], rng)) for v in al[1:]}
    z = PR[key('ITA', TR)]; A = z['AC'].index('ANT'); g = z['G']; lapt = {}
    for L in (3, 27, 28, 30, 40, 50):
        i = int(np.searchsorted(g, z['lap_end'][L])); lapt[f'L{L}'] = dict(minute=M.hm(g[i]), **{v: round(float(paths['ITA'][v][i, A]), 3) for v in V})
    out = dict(logloss=tab, brier=BR, bootstrap_vs_market=bt, blend_weights=W, delta=DL, p_ant_monza=lapt, n_minutes={c: len(PR[key(c, FOLDS[c])]['G']) for c in FOLDS}, market_overround=OV,
               params={c: {k: v for k, v in PR[key(c, FOLDS[c])]['th'].items()} for c in FOLDS})
    z_ll = {v: LL['ITA'][v] for v in V}; t0 = [int(i) for i in np.argsort(-(z_ll['model_v2'] - z_ll['market']))[:12]]
    out['monza_worst_minutes_model_vs_market'] = [(M.hm(g[i]), z['info'][i][0], z['info'][i][1], round(float(z_ll['model_v2'][i]), 2), round(float(z_ll['market'][i]), 2)) for i in sorted(t0)]
    st = [x[1] for x in z['info']]; laps = np.array([x[0] for x in z['info']]); red = np.array([s == 'RED' for s in st]); seg = dict(before_red=(laps <= 3) & ~red, red=red, L6_27=(laps > 3) & (laps <= 27) & ~red, L28_39=(laps >= 28) & (laps < 40), L40_flag=laps >= 40)
    nr = {c: np.array([x[1] != 'RED' for x in PR[key(c, FOLDS[c])]['info']]) for c in FOLDS}  # scores without red-flag minutes
    out['ex_red'] = {v: dict(**{c: float(LL[c][v][nr[c]].mean()) for c in FOLDS}, loro_mean=float(np.mean([LL[c][v][nr[c]].mean() for c in FOLDS]))) for v in V}
    out['ex_red_boot'] = {v: dict(monza=boot([(LL['ITA'][v] - LL['ITA']['market'])[nr['ITA']]], rng), loro4=boot([(LL[c][v] - LL[c]['market'])[nr[c]] for c in FOLDS], rng)) for v in V[1:]}
    print('EXRED', pd.DataFrame(out['ex_red']).T.round(4).to_string(), json.dumps(out['ex_red_boot']))
    out['monza_segments'] = {k: dict(n=int(m.sum()), **{v: float(z_ll[v][m].mean()) for v in V}) for k, m in seg.items() if m.any()}
    (R / f'{TAG}results_b.json').write_text(json.dumps(out, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))
    pd.DataFrame([dict(race=c, ts_utc=M.hm(PR[key(c, FOLDS[c])]['G'][i]), lap=PR[key(c, FOLDS[c])]['info'][i][0], status=PR[key(c, FOLDS[c])]['info'][i][1], driver=a, **{v: round(float(paths[c][v][i, j]), 5) for v in V})
                  for c in FOLDS for i in range(len(PR[key(c, FOLDS[c])]['G'])) for j, a in enumerate(PR[key(c, FOLDS[c])]['AC']) if max(paths[c][v][i, j] for v in V) > .005]).to_csv(R / f'{TAG}minute_probs.csv', index=False)
    print(pd.DataFrame(tab).T.round(4).to_string()); print(json.dumps(bt, indent=0)); print(json.dumps(W)); print(json.dumps(DL)); print(json.dumps(lapt)); print(json.dumps(out['monza_segments'])); print(out['monza_worst_minutes_model_vs_market']); print(BR); print(OV)
    pickle.dump(dict(g=g, paths=paths['ITA'], AC=z['AC'], status=z['status'], info=z['info']), open(R / f'{TAG}_monza_paths.pkl', 'wb'))


if __name__ == '__main__': t = time.time(); main(); print('sec', time.time() - t)
