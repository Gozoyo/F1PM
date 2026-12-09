"""Arm E event study, event-only trading, truncation tests. Writes event_study.json. Never touches UNIS."""
from evlib import *
import evaluate as EV, json, pandas as pd
ME = EV.load_method(HERE)
ev = Q.races(); Z = {c: Q.load(c) for c in ev}; OUT = {}; HZ = [1, 2, 3, 5, 10]; MINP = .02
lo = lambda p: np.log(np.clip(p, 2e-4, 1 - 2e-4) / (1 - np.clip(p, 2e-4, 1 - 2e-4)))
E = {c: race_events(c, ev) for c in ev}


def rb(fn, races, B=4000, seed=1):
    """race-block bootstrap of a statistic of a list of races"""
    r = np.random.default_rng(seed); v = [fn([races[i] for i in r.integers(0, len(races), len(races))]) for _ in range(B)]; v = [x for x in v if np.isfinite(x)]
    return dict(est=float(fn(races)), lo=float(np.quantile(v, .025)), hi=float(np.quantile(v, .975)))


# ---------- 1. truncation tests: every event of every race: score(X) == score(truncate(X, te)); and the overlay path of minute T unchanged when data after T removed
bad = 0; n = 0
for c in ev:
    tr = [x for x in ev if x != c]; th = theta(tr); lw = law(tr); X = Q.loadX(c)
    for e in E[c]:
        Y = M.truncate(X, e['t']); a = score(Y, e['t'], e['s'], th, lw); n += 1; bad += not all(np.allclose(a[k], e['sc'][k], equal_nan=True) for k in a); assert M.stat_at(Y, e['t']) == e['s']
        for d in (30, 90, 240):   # later truncation: the event list known so far is unchanged, so nothing is revised
            q = M.truncate(X, e['t'] + d); m = [x for x in q['status'] if x[0] <= e['t']]; bad += m != [x for x in X['status'] if x[0] <= e['t']]
# path test: overlay (weights use 'end' of the neutralisation: only G < end, i.e. status at G itself) - recompute from truncated X at every 7th active minute
pt = 0; pb = 0
for c in ('BRI', 'BEL', 'MEX', 'AZE', 'MON'):
    tr = [x for x in ev if x != c]; th = theta(tr); lw = law(tr); X = Q.loadX(c); z = Z[c]; F, _ = fev(z, E[c], 'short'); F2, _ = fev(z, E[c], 'long', 10)
    for k in range(3, len(z['G']), 4):
        T = z['G'][k]; Y = M.truncate(X, T); ee = [dict(e, sc=score(Y, e['t'], e['s'], th, lw)) for e in events(Y, end=9e15)]; f, _ = fev(z, ee, 'short'); g, _ = fev(z, ee, 'long', 10); pt += 1; pb += not (np.allclose(f[k], F[k]) and np.allclose(g[k], F2[k]))
OUT['truncation'] = dict(events=n, event_mismatch=bad, path_minutes=pt, path_mismatch=pb)
print('truncation', OUT['truncation'])

# ---------- 2. rows: one per event x contender
R = []; evs = []
for c in ev:
    z = Z[c]; G = z['G']; n = len(G)
    for j, e in enumerate(E[c]):
        k0 = int(np.searchsorted(G, e['t'], 'right') - 1)
        if k0 < 0 or k0 + 1 >= n: continue
        pre = z['pa'][k0]; g = e['sc']['g']; id_ = f'{c}{j}'; s = g - (pre @ g - pre * g) / np.maximum(1 - pre, 1e-6)   # relative to the pa-weighted rest of the field
        mk = lambda q: g_rel(q, pre)
        g_rel = lambda q, p: q - (p @ q - p * q) / np.maximum(1 - p, 1e-6)
        st, bu = g_rel(e['sc']['stop'], pre), g_rel(e['sc']['bunch'], pre); hist = {m: Q.market_hist(c, 60 * m)[k0] for m in (1, 2, 3)} if True else {}
        evs.append(dict(id=id_, race=c, s=e['s'], prev=e['prev'], k0=k0, lap=int(z['lap'][k0]), NL=z['NL'], n_after=n - 1 - k0, dur=round((e['end'] - e['t']) / 60, 1), wait=float(G[k0 + 1] - e['t'])))
        for i in range(len(z['AC'])):
            if pre[i] < MINP: continue
            r = dict(id=id_, race=c, s=e['s'], d=z['AC'][i], win=int(i == z['w']), pre=pre[i], score=s[i], stop=st[i], bunch=bu[i], pos=e['sc']['pos'][i], need=e['sc']['need'][i], chance=e['sc']['chance'][i], passed=bool(e['sc']['passed'][i]), run=bool(e['sc']['run'][i]), age=e['sc']['age'][i], gap=e['sc']['gap'][i])
            for m in range(0, 11): r[f'd{m}'] = lo(z['pa'][k0 + m, i]) - lo(pre[i]) if k0 + m < n else np.nan
            for m in (1, 2, 3): r[f'b{m}'] = lo(pre[i]) - lo(hist[m][i])
            R.append(r)
D = pd.DataFrame(R); V = pd.DataFrame(evs); D.to_csv(HERE / 'event_rows.csv', index=False); V.to_csv(HERE / 'events.csv', index=False)
OUT['n_events'] = dict(total=len(V), by_status=V.s.value_counts().to_dict(), races=int(V.race.nunique()), from_green=V[V.prev == 'GREEN'].s.value_counts().to_dict(), contender_rows=len(D), fresh_first_lap=int((V.lap < 1).sum()))
print(OUT['n_events'])

# ---------- 3. speed of the market: first m with projection of cumulative move on the 10-min move >= .5; also total-variation
sp = []
for c in ev:
    z = Z[c]; n = len(z['G'])
    for v in [x for x in evs if x['race'] == c]:
        k0 = v['k0']
        if k0 + 10 >= n: continue
        for nm, base in (('k0', z['pa'][k0]), ('k0-2', z['pa'][max(0, k0 - 2)])):
            f10 = z['pa'][k0 + 10] - base; nn = f10 @ f10; tv = .5 * np.abs(f10).sum()
            if tv < .02: continue
            fr = [float((z['pa'][k0 + m] - base) @ f10 / nn) for m in range(-1 if nm != 'k0' else 0, 11)]; off = -1 if nm != 'k0' else 0; hit = next(m + off for m in range(len(fr)) if fr[m] >= .5)
            sp.append(dict(id=v['id'], race=c, s=v['s'], base=nm, t50=hit, tv=tv, f0=fr[-off], f1=fr[1 - off], f2=fr[2 - off], f3=fr[3 - off], f5=fr[5 - off]))
S = pd.DataFrame(sp); OUT['speed'] = {}
for b in ('k0', 'k0-2'):
    for s in [None] + ST:
        q = S[(S.base == b) & ((S.s == s) if s else True)]
        if len(q): OUT['speed'][f'{b}/{s or "ALL"}'] = dict(n=len(q), median_t50_min=float(q.t50.median()), t50_counts=q.t50.value_counts().sort_index().to_dict(), median_frac={k: float(q[k].median()) for k in ('f0', 'f1', 'f2', 'f3', 'f5')}, mean_tv=float(q.tv.mean()))
print(json.dumps(OUT['speed'], indent=0, default=str)[:3500])

# ---------- 4. regressions of the market move on the score, LORO (fit on other races, predict this one), race-block bootstrap
def reg(df, y, xs, races):
    """LORO OLS through the origin; returns per-race SSE0, SSE1 and full-sample slope"""
    df = df[np.isfinite(df[y])]; acc = {}
    for c in races:
        a, t = df[df.race != c], df[df.race == c]
        if not len(t): continue
        b = np.linalg.lstsq(a[xs].values, a[y].values, rcond=None)[0] if len(a) else np.zeros(len(xs)); acc[c] = (float((t[y] ** 2).sum()), float(((t[y] - t[xs].values @ b) ** 2).sum()))
    return acc, df


def summ(df, y, x):
    cs = sorted(df.race.unique()); acc, q = reg(df, y, [x], cs); pxy = {c: ((q[q.race == c][x] * q[q.race == c][y]).sum(), (q[q.race == c][x] ** 2).sum()) for c in cs}; slope = lambda L: (lambda a: float((a[0] / a[1]) if a[1] > 0 else np.nan))(np.sum([pxy[c] for c in L], 0))
    r2 = lambda L: 1 - sum(acc[c][1] for c in L if c in acc) / max(1e-9, sum(acc[c][0] for c in L if c in acc)); pre = {c: ((q.race == c) & (q[x].abs() > .05) & (q[y].abs() > 1e-9)) for c in cs}
    hh = {c: ((np.sign(q[m][x]) == np.sign(q[m][y])).sum(), m.sum()) for c, m in pre.items()}; hit = lambda L: (lambda a: float(a[0] / a[1]) if a[1] else np.nan)(np.sum([hh[c] for c in L], 0))
    # per event: sign of the score of the driver with the largest |move| is implicit in hit; also the pooled rank correlation
    return dict(n=int(len(q)), slope=rb(slope, cs, 1500), r2_loro=rb(r2, cs, 1500), hit=rb(hit, cs, 1500), n_hit=int(sum(v[1] for v in hh.values())))


OUT['reg'] = {}
for s in ['ALL'] + ST:
    df0 = D if s == 'ALL' else D[D.s == s]
    if df0.race.nunique() < 3: continue
    for x in (['score', 'stop', 'bunch'] if s == 'ALL' else ['score']):
        o = {}
        for m in HZ:
            df = df0.copy(); df['y0'] = df[f'd{m}']; df['y1'] = df[f'd{m + 1}'] - df['d1'] if m < 10 else df['d10'] - df['d1']   # start 1 minute later: fills are delayed
            df['y2'] = df[f'd{min(10, m + 2)}'] - df['d2']; o[f'from_k0+2_{m}m'] = summ(df, 'y2', x); o[f'from_k0_{m}m'] = summ(df, 'y0', x); o[f'from_k0+1_{m}m'] = summ(df, 'y1', x)
        o['move_before(k0-1..k0)'] = summ(df0.assign(y=df0.b1), 'y', x); o['move_before(k0-3..k0)'] = summ(df0.assign(y=df0.b3), 'y', x); o['minute_0-1'] = summ(df0.assign(y=df0.d1), 'y', x)
        OUT['reg'][f'{s}/{x}'] = o
# does the 0-1 move itself predict the rest (momentum) and does the score add to it?
for s in ['ALL'] + ST:
    df = (D if s == 'ALL' else D[D.s == s]).copy(); df['rest'] = df.d10 - df.d1; df['rest5'] = df.d5 - df.d1
    OUT['reg'][f'{s}/rest_of_move'] = dict(on_0_1_move=summ(df, 'rest', 'd1'), on_score=summ(df, 'rest', 'score'), on_0_1_move_5m=summ(df, 'rest5', 'd1'), on_score_5m=summ(df, 'rest5', 'score'))
    OUT['reg'][f'{s}/score_vs_0_1'] = float(np.corrcoef(df.score, df.d1)[0, 1]) if len(df) > 2 else None
# did the winner's score come out positive (outcome not market)?
w = D[D.win == 1]; OUT['winner_score'] = dict(n=len(w), mean=float(w.score.mean()), share_pos=float((w.score > 0).mean()), by_s={s: float(w[w.s == s].score.mean()) for s in ST if (w.s == s).any()})
for k in ('ALL/score', 'SC/score', 'VSC/score', 'RED/score'):
    if k in OUT['reg']: print(k, {h: (round(v['slope']['est'], 3), round(v['slope']['lo'], 3), round(v['slope']['hi'], 3), 'R2', round(v['r2_loro']['est'], 3), 'hit', round(v['hit']['est'], 2), round(v['hit']['lo'], 2), round(v['hit']['hi'], 2), v['n_hit']) for h, v in OUT['reg'][k].items()})
for k in OUT['reg']:
    if k.endswith('rest_of_move'): print(k, {h: (round(v['slope']['est'], 3), round(v['slope']['lo'], 3), round(v['slope']['hi'], 3), round(v['r2_loro']['est'], 3), round(v['hit']['est'], 2)) for h, v in OUT['reg'][k].items()})
print(OUT['winner_score'])

# ---------- 5. event-only trading with the standard fill rules
PR = pickle.loads((HERE / 'preds.pkl').read_bytes()); PR['mkt_add'] = {c: Z[c]['pa'] for c in ev}; PR['benter_add'] = pickle.loads((HERE.parent / 'baseline' / 'preds.pkl').read_bytes())['benter_add']
TH = EV.THETA


def etrades(c, P, p, th):
    out = []; z = P; G = z['G']; n = len(G)
    for e in E[c]:
        for j in range(p.shape[1]):
            for k in np.flatnonzero((G >= e['t']) & (G <= e['t'] + 180)):
                if k + 1 > n - 3 or not np.isfinite(z['mid'][k, j]) or abs(p[k, j] - z['mid'][k, j]) <= th: continue
                s = 1 if p[k, j] > z['mid'][k, j] else -1; pr = round(float(z['ask'][k + 1, j] if s > 0 else 1 - z['bid'][k + 1, j]), 4)
                if not .02 <= pr <= .98: continue
                m = int(5 / (pr + .07 * pr * (1 - pr)))
                while m and m * pr + EV.fee(m, pr) > 5: m -= 1
                if not m: continue
                q = dict(race=c, ev=f'{e["s"]}@{e["sc"]["lap"]}', s=e['s'], driver=z['AC'][j], side=s, entry=pr, n=m, f1=EV.fee(m, pr))
                for nm, kx in (('10m', min(k + 1 + 10, n - 1)), ('flag', n - 1)):
                    x = round(float(z['bid'][kx, j] if s > 0 else 1 - z['ask'][kx, j]), 4); f2 = EV.fee(m, x) if 0 < x < 1 else 0.; q['pnl_' + nm] = m * (x - pr) - q['f1'] - f2; q['exit_' + nm] = x
                out.append(q); break
    return out


OUT['event_trades'] = {}
for v, pr in PR.items():
    T = {c: {t: etrades(c, Z[c], pr[c], t) for t in TH} for c in ev}
    for nm in ('10m', 'flag'):
        pn = np.array([[sum(q['pnl_' + nm] for q in T[c][t]) for t in TH] for c in ev]); nev = np.array([len(E[c]) for c in ev]); per, tr = [], []
        for i, c in enumerate(ev):
            o = np.delete(pn, i, 0).mean(0); b = max(range(len(TH)), key=lambda k: (round(o[k], 9), k)); per.append(pn[i, b]); tr += T[c][TH[b]]
        rate = lambda L: float(sum(per[ev.index(c)] for c in L) / sum(len(E[c]) for c in L)); fx = EV.rboot(per)
        OUT['event_trades'][f'{v}/exit_{nm}'] = dict(pnl_per_event=rb(rate, ev, 4000), pnl_per_race=fx, n_trades=len(tr), win=float(np.mean([q['pnl_' + nm] > 0 for q in tr])) if tr else None, mean_pnl_by_theta={str(t): float(x) for t, x in zip(TH, pn.sum(0) / nev.sum())})
print('event trades: per event PnL [CI], trades')
for k, v in OUT['event_trades'].items(): p = v['pnl_per_event']; print(f"{k:24s} {p['est']:+.3f} [{p['lo']:+.3f},{p['hi']:+.3f}] n={v['n_trades']} per race {v['pnl_per_race']['mean']:+.2f}  by theta {({t: round(x, 2) for t, x in v['mean_pnl_by_theta'].items()})}")

# ---------- 5b. EXPLORATORY (not a declared variant, added after the event study was seen): trade the score directly with the LORO slope of the k0+1 -> k0+3 log-odds move
OUT['explore'] = {}
for grp in ('ALL', 'SC', 'VSC'):
    for h in (3, 10, 99):
        T = {c: {} for c in ev}; cost = []
        for c in ev:
            for t in TH[:5]:
                T[c][t] = []
            a = D[(D.race != c) & ((D.s == grp) | (grp == 'ALL'))]; a = a[np.isfinite(a.d3)]; b = float((a.score * (a.d3 - a.d1)).sum() / (a.score ** 2).sum()); z = Z[c]; n = len(z['G'])
            for q in D[(D.race == c) & ((D.s == grp) | (grp == 'ALL'))].itertuples():
                v = V[V.id == q.id].iloc[0]; j = z['AC'].index(q.d); k = int(v.k0) + 1
                if k + 1 > n - 3: continue
                p0 = z['mid'][k, j]; edge = b * q.score * p0 * (1 - p0)
                for t in TH[:5]:
                    if not np.isfinite(edge) or abs(edge) <= t: continue
                    sd = 1 if edge > 0 else -1; pr = round(float(z['ask'][k + 1, j] if sd > 0 else 1 - z['bid'][k + 1, j]), 4)
                    if not .02 <= pr <= .98: continue
                    m = int(5 / (pr + .07 * pr * (1 - pr)))
                    while m and m * pr + EV.fee(m, pr) > 5: m -= 1
                    kx = min(k + 1 + h, n - 1); x = round(float(z['bid'][kx, j] if sd > 0 else 1 - z['ask'][kx, j]), 4); T[c][t].append(m * (x - pr) - EV.fee(m, pr) - (EV.fee(m, x) if 0 < x < 1 else 0)) if m else None
        OUT['explore'][f'{grp}/exit+{h}'] = {str(t): dict(EV.rboot([sum(T[c][t]) for c in ev if len(E[c])]), trades=sum(len(T[c][t]) for c in ev)) for t in TH[:5]}
for k, v in OUT['explore'].items(): print('EXPL', k, {t: (round(x['mean'], 2), round(x['lo'], 2), round(x['hi'], 2), x['trades']) for t, x in v.items()})
# ---------- 6. fitted quantities
OUT['fits'] = {}
for c in ev:
    i = {}; ME.predict([x for x in ev if x != c], c, i); OUT['fits'][c] = {k: np.round(v, 3).tolist() if hasattr(v, 'tolist') else v for k, v in i.items() if k != 'benter_add'}
    lw = law([x for x in ev if x != c]); OUT['fits'][c].update(pit_green=round(lw['g'], 1), ratio={k: round(v, 3) for k, v in lw['ratio'].items()}, n_pit=lw['n'], n_green=lw['ngreen'], hist_races=len(hist_ok()))
for c in ev[:3]: print(c, OUT['fits'][c])
# held-out winner LL only over overlay minutes, E1 vs pa
OUT['active_ll'] = {}
for nm, base in (('E1', 'mkt_add'), ('E2', 'mkt_add'), ('E3', 'benter_add'), ('E4', 'mkt_add'), ('E4b', 'mkt_add')):
    o = []
    for c in ev:
        F, _ = fev(Z[c], E[c], 'short'); a = F.any((1, 2)); w = Z[c]['w']
        if nm == 'E2': a = fev(Z[c], E[c], 'long', 10)[0].any((1, 2))
        if a.any(): o.append(float((EV.ll(PR[nm][c], w) - EV.ll(PR[base][c], w))[a].mean()))
    OUT['active_ll'][nm] = dict(EV.rboot(o), races=len(o))
print({k: (round(v['mean'], 4), round(v['lo'], 4), round(v['hi'], 4), v['races']) for k, v in OUT['active_ll'].items()})
(HERE / 'event_study.json').write_text(json.dumps(OUT, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o)))
