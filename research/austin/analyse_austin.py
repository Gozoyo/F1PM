"""Austin in-race outputs (same set as Monza) from preds.pkl. python -X utf8 analyse_austin.py"""
import sys, json, pickle, datetime as dt
from pathlib import Path
A = Path(__file__).resolve().parent; sys.path.insert(0, str(A.parent / 'local_model'))
import numpy as np, pandas as pd
import common as C, inrace_mc as M, inrace_runs as I
from blend import fit_benter_minutes, pool_t
from multiprocessing import Pool
Z = pickle.loads((A / 'preds.pkl').read_bytes()); PR, TR, PRE = Z['PR'], Z['TR'], Z['PRE']; M.RED_FIX = True
WIN = {c: [a for a, v in (C.quotes('KXF1RACE', c, C.T1[c]), C.results('KXF1RACE', c))[1].items() if v == 'yes'][0] for c in PRE + ['UNIS']}
z = PR[I.key('UNIS', TR)]; G, AC, th = z['G'], z['AC'], z['th']; pm, over = I.market('UNIS', G, AC); w = AC.index(WIN['UNIS']); sets = []; oo = {}
for q in TR:
    zz = PR[I.key(q, tuple(x for x in TR if x != q))]; mq, _ = I.market(q, zz['G'], zz['AC']); wq = zz['AC'].index(WIN[q]); sets.append((np.log(mq), np.log(zz['P']), wq)); oo[q] = (mq, zz['P'], wq, zz['G'])
ab = fit_benter_minutes(sets); V = dict(market=pm, model_v2=z['P'], benter=pool_t(pm, z['P'], ab), log_pool=pool_t(pm, z['P'], [.5, .5])); V['model_v2_incl_wet_BAH_training'] = PR[I.key('UNIS', tuple(PRE))]['P']
OUT = dict(minutes=len(G), winner=WIN['UNIS'], train=TR, wet_excluded=Z['wet'], benter_ab=ab.tolist(), overround=float(over.mean()), logloss={k: float(I.ll(p, w).mean()) for k, p in V.items()}, brier={k: float(((p - np.eye(len(AC))[w]) ** 2).sum(1).mean()) for k, p in V.items()})
rng = np.random.default_rng(1); OUT['boot_vs_market'] = {k: I.boot([I.ll(p, w) - I.ll(pm, w)], rng) for k, p in V.items() if k != 'market'}
lap = np.array([x[0] for x in z['info']]); OUT['segments'] = {n: dict(n=int(m.sum()), **{k: float(I.ll(p, w)[m].mean()) for k, p in V.items()}) for n, m in dict(L0_14=lap < 15, L15_28=(lap >= 15) & (lap < 29), L29_42=(lap >= 29) & (lap < 43), L43_flag=lap >= 43).items() if m.any()}
# leave-one-race-out scores on the training races (information; Benter refitted without the race)
lo = {}
for j, q in enumerate(TR):
    mq, po, wq, _ = oo[q]; b = fit_benter_minutes([s for k, s in enumerate(sets) if k != j]); lo[q] = dict(minutes=len(po), market=float(I.ll(mq, wq).mean()), model_v2=float(I.ll(po, wq).mean()), benter=float(I.ll(pool_t(mq, po, b), wq).mean()), log_pool=float(I.ll(pool_t(mq, po, [.5, .5]), wq).mean()))
OUT['training_loro'] = lo; OUT['params'] = {k: v for k, v in th.items() if k not in ('fp_net', 'neu_detail')}; OUT['fp2_prior_austin'] = M.load('UNIS')['fp']
print(json.dumps({k: OUT[k] for k in ('minutes', 'train', 'wet_excluded', 'benter_ab', 'logloss', 'brier', 'boot_vs_market', 'segments', 'fp2_prior_austin')}, indent=0, default=float)); print(pd.DataFrame(lo).T.round(3).to_string())
print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in OUT['params'].items()})
pd.DataFrame([dict(ts_utc=C.iso(G[i]), lap=z['info'][i][0], status=z['info'][i][1], driver=a, **{v: round(float(p[i, j]), 5) for v, p in V.items()}) for i in range(len(G)) for j, a in enumerate(AC) if max(p[i, j] for p in V.values()) > .005]).to_csv(A / 'minute_probs.csv', index=False)

# ---- lap points
X = M.load('UNIS'); NL = X['NL']; PTS = list(range(NL + 1)); T = {0: X['T0'] - 30, **{t: min(l['e'] for l in X['laps'] if l['n'] == t) for t in PTS[1:]}}
SS = {}
for t in PTS:
    SS[t] = M.state(X, T[t], th); Y = M.state(M.truncate(X, T[t]), T[t], th)
    for q in SS[t]: assert SS[t][q] == Y[q] if isinstance(SS[t][q], str) else np.allclose(SS[t][q], Y[q], equal_nan=True), ('LOOK-AHEAD', t, q)
GR = dict(laps_remaining=['lap', 'frac', 'NL', 'fresh', 'T', 'n'], gaps_positions=['run', 'pos', 'gap'], tyre_stop=['comp', 'age', 'owed'], pace=['mean', 'sd', 'slope', 'slsd'], track_status=['stat'])


def steps(a, s):
    """P after swapping each group of the state from a to s, in order"""
    cur = dict(a); out = []
    for g, ks in GR.items():
        cur = dict(cur, **{k: s[k] for k in ks}); out.append(M.simulate(cur, th))
    return out


def job(t): return t, (M.simulate(SS[t], th), steps(SS[t - 1], SS[t]) if t else None)


def main():
    P, AT = {}, []
    for t in PTS:
        _, (p, st) = job(t); P[t] = p
        if t: q = P[t - 1]; row = {}
        if t:
            for g, r in zip(GR, st): row[g] = r - q; q = r
            assert np.allclose(sum(row.values()), P[t] - P[t - 1]); AT.append((t, t - 1, row))
    fl = lambda x: np.floor(x / 60) * 60; ce = lambda x: np.ceil(x / 60) * 60; g2 = np.arange(fl(T[0]) - 300, G[-1] + 901, 60); mk_, _ = I.market('UNIS', g2, AC); MK = pd.DataFrame(mk_, index=g2, columns=AC)
    mk = lambda d, m: float(MK.at[m, d]); lo, hi = {t: fl(T[t]) for t in PTS}, {t: ce(T[t]) for t in PTS}
    pd.DataFrame([dict(lap=t, ts_utc=C.iso(T[t]), driver=d, p_model=round(float(P[t][i]), 4), p_market=round(mk(d, lo[t]), 4), p_market_next_minute=round(mk(d, hi[t]), 4), p_benter=round(float(pool_t(MK.loc[[lo[t]]].values, P[t][None], ab)[0, i]), 4),
                       p_log_pool=round(float(pool_t(MK.loc[[lo[t]]].values, P[t][None], [.5, .5])[0, i]), 4)) for t in PTS for i, d in enumerate(AC)]).to_csv(A / 'lap_probs.csv', index=False)
    ov = M.JJ(M.DIR['UNIS'] / 'overtakes.json'); KW = [('SAFETY CAR DEPLOYED', 'SC'), ('VSC DEPLOYED', 'VSC'), ('VSC ENDING', 'VSC-end'), ('TRACK CLEAR', 'clear'), ('RED FLAG', 'RED'), ('STANDING START', 'restart')]
    def tags(d, p, t):
        n = X['DN'][AC.index(d)]; a, b = T[p], T[t]; o = []; i = AC.index(d)
        if any(x['d'] == n and a < x['exit'] and x['entry'] <= b for x in X['pit']): o.append('pit')
        for kw, l in KW:
            if any(a < r['t'] <= b and r['m'].startswith(kw) for r in X['rc']): o.append(l)
        u = sum(a < M.ep(x['date']) <= b and x['overtaking_driver_number'] == n for x in ov); v = sum(a < M.ep(x['date']) <= b and x['overtaken_driver_number'] == n for x in ov)
        if u: o.append(f'+{u} pass')
        if v: o.append(f'-{v} passed')
        g = SS[t]['gap'][i] - SS[p]['gap'][i]
        if abs(g) > 2: o.append(f'gap{g:+.1f}s')
        if SS[p]['pos'][i] != SS[t]['pos'][i]: o.append(f'P{int(SS[p]["pos"][i])}>P{int(SS[t]["pos"][i])}')
        if SS[p]['comp'][i] != SS[t]['comp'][i]: o.append(f'{M.COMPS[int(SS[p]["comp"][i])][0]}>{M.COMPS[int(SS[t]["comp"][i])][0]}')
        return ';'.join(o)
    TOP = [AC[i] for i in np.argsort(-np.max([P[t] for t in PTS], axis=0), kind='stable')[:6]]; comps = list(GR)
    at = pd.DataFrame([dict(lap=t, prev_lap=p, ts_utc=C.iso(T[t]), driver=d, p_prev=round(float(P[p][AC.index(d)]), 4), p_now=round(float(P[t][AC.index(d)]), 4), dp=round(float(P[t][AC.index(d)] - P[p][AC.index(d)]), 4),
                            **{c: round(float(v[AC.index(d)]), 4) for c, v in row.items()}, tags=tags(d, p, t)) for t, p, row in AT for d in TOP]); at.to_csv(A / 'attribution.csv', index=False)
    OUT['attribution_share'] = (at[comps].abs().sum() / at[comps].abs().sum().sum()).round(3).to_dict()
    def cov_mkt(d, p, t, dm):
        for m in np.arange(lo[p] + 60, T[t] + 601, 60):
            if m in MK.index and (mk(d, m) - mk(d, lo[p])) * np.sign(dm) >= abs(dm) / 2: return round((m - T[t]) / 60, 1)
        return 'never within 10 min'
    def cov_mod(d, p, t, dk):
        i = AC.index(d)
        for s in PTS:
            if T[p] < T[s] <= T[t] + 600 and (P[s][i] - P[p][i]) * np.sign(dk) >= abs(dk) / 2: return round((T[s] - T[t]) / 60, 1)
        return 'never within 10 min'
    ev = []
    for t, p, _ in AT:
        for d in AC:
            i = AC.index(d); dm = float(P[t][i] - P[p][i]); dk = mk(d, lo[t]) - mk(d, lo[p])
            x = dict(lap=t, ts=M.hm(T[t]), driver=d, tags=tags(d, p, t), dp_model=round(dm, 3), dp_market=round(dk, 3), dp_market_next_min=round(mk(d, hi[t]) - mk(d, hi[p]), 3), p_model=round(float(P[t][i]), 3), p_market=round(mk(d, lo[t]), 3))
            if abs(dm) > .05: ev.append(dict(kind='model_move', **x, half_cover_min=cov_mkt(d, p, t, dm)))
            if abs(dk) > .05 and not dm * np.sign(dk) >= abs(dk) / 2: ev.append(dict(kind='market_move_model_did_not', **x, half_cover_min=cov_mod(d, p, t, dk)))
    ev = pd.DataFrame(ev); ev.to_csv(A / 'events.csv', index=False); mm, e2 = ev[ev.kind == 'model_move'], ev[ev.kind != 'model_move']
    def sm(x): n = pd.to_numeric(x.half_cover_min, errors='coerce'); return dict(n=len(x), by_lap_end=int((n <= 0).sum()), in_1min=int(((n > 0) & (n <= 1)).sum()), in_1_10min=int((n > 1).sum()), never=int(n.isna().sum()))
    OUT['events'] = dict(model_moves=sm(mm), market_moves=sm(e2), sign_agree=[int((np.sign(mm.dp_model) == np.sign(mm.dp_market)).sum()), len(mm)], placebo_opposite=int(sum(cov_mkt(x.driver, x.lap - 1, x.lap, -x.dp_model) != 'never within 10 min' for x in mm.itertuples())))
    E = [t for t in PTS if t < NL]; c_ = lambda v: max(v, 1e-4); OUT['lap_logloss'] = dict(n=len(E), model=float(np.mean([-np.log(c_(P[t][w])) for t in E])), market_last_min=float(np.mean([-np.log(c_(mk(WIN['UNIS'], lo[t]))) for t in E])))
    def leadlag(d, src):
        j = AC.index(d); x, y = np.diff(src[:, j]), np.diff(pm[:, j]); o = {}
        for L in range(-5, 6): u, v = (x[:len(x) - L], y[L:]) if L >= 0 else (x[-L:], y[:L]); o[L] = round(float(np.corrcoef(u, v)[0, 1]), 3)
        b = max(o, key=lambda q: o[q]); return dict(corr_by_lag=o, peak_lag_min=b, peak_corr=o[b], n=len(x), approx_95=round(1.96 / np.sqrt(len(x)), 2))
    LG = {d: leadlag(d, z['P']) for d in sorted(AC, key=lambda d: -pm[:, AC.index(d)].max())[:3]}; OUT['leadlag'] = LG
    json.dump(dict(convention='corr(dModel[m], dMarket[m+lag]); lag>0: model first; whole minutes lights to flag', leadlag=LG), open(A / 'leadlag.json', 'w'), indent=1); (A / 'inrace_results.json').write_text(json.dumps(OUT, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))
    pd.set_option('display.width', 250, 'display.max_columns', 20, 'display.max_colwidth', 60, 'display.max_rows', 300)
    print('TOP', TOP, OUT['attribution_share'], OUT['events'], OUT['lap_logloss']); print(json.dumps(LG)); print(mm.reindex(mm.dp_model.abs().sort_values(ascending=False).index).head(20).to_string()); print(e2.reindex(e2.dp_market.abs().sort_values(ascending=False).index).head(15).to_string())
    print('status', [(M.hm(a), s) for a, s in X['status'][1:]]); print([(t, M.hm(T[t]), [(d, round(float(P[t][AC.index(d)]), 2), round(mk(d, lo[t]), 2)) for d in TOP[:3]]) for t in range(0, NL + 1, 4)])
    # ---- chart
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.dates as md
    D = lambda s: dt.datetime.fromtimestamp(s, dt.timezone.utc); col = dict(market='#2a78d6', model_v2='#eb6834', benter='#1baf7a', log_pool='#8a63d2'); NM = dict(market='Kalshi mid (normalised)', model_v2='Model v2', benter='Benter blend', log_pool='Log pool'); INK, MUT, GRID = '#0b0b0b', '#52514e', '#e4e3df'
    plt.rcParams.update({'font.size': 10, 'text.color': INK, 'axes.labelcolor': MUT, 'xtick.color': MUT, 'ytick.color': MUT, 'axes.edgecolor': GRID, 'figure.facecolor': '#fcfcfb', 'axes.facecolor': '#fcfcfb'})
    fig, ax = plt.subplots(3, 1, figsize=(12, 10), sharex=True); S = X['status']
    for a, d in zip(ax, sorted(AC, key=lambda d: -pm[:, AC.index(d)].max())[:3]):
        for k, (s0, s) in enumerate(S):
            if s != 'GREEN': a.axvspan(D(s0), D(S[k + 1][0] if k + 1 < len(S) else G[-1]), color='#e0dfda', lw=0)
        for v in col: a.plot([D(x) for x in G], V[v][:, AC.index(d)], color=col[v], lw=2 if v in ('market', 'model_v2') else 1.4, label=NM[v])
        for x in X['pit']:
            if x['d'] == X['DN'][AC.index(d)]: a.axvline(D(x['entry']), color=MUT, lw=.8, ls=':')
        a.set_ylim(0, 1); a.grid(axis='y', color=GRID); a.set_axisbelow(True); a.set_ylabel(f'P({d} wins)'); a.spines[['top', 'right']].set_visible(False)
    ax[0].legend(loc='upper left', bbox_to_anchor=(0, 1.2), ncol=4, frameon=False); ax[2].xaxis.set_major_formatter(md.DateFormatter('%H:%M')); ax[2].set_xlabel('UTC, 25 Oct 2026 (grey = VSC/SC, dotted = that car pits)')
    fig.suptitle(f'Austin 2026 winner probability by minute ({WIN["UNIS"]} won)', x=.01, ha='left', y=.99, fontsize=13); fig.tight_layout(rect=(0, 0, 1, .98)); fig.savefig(A / 'win_prob_paths.png', dpi=150); plt.close(fig)
    fig, a = plt.subplots(figsize=(12, 5)); y = at[at.driver == WIN['UNIS']]; up = np.zeros(len(y)); dn = np.zeros(len(y))
    for c, n in zip(['#2a78d6', '#eb6834', '#1baf7a', '#8a63d2', '#b88a2c'], comps): v = y[n].values; a.bar(y.lap, v, bottom=np.where(v >= 0, up, dn), color=c, label=n, width=.8); up += np.maximum(v, 0); dn += np.minimum(v, 0)
    a.plot(y.lap, y.dp, 'k.', label='total change'); a.axhline(0, color=MUT, lw=.8); a.grid(axis='y', color=GRID); a.set_axisbelow(True); a.spines[['top', 'right']].set_visible(False); a.set_xlabel('lap'); a.set_ylabel('change in P(win)'); a.legend(ncol=3, frameon=False); a.set_title(f'{WIN["UNIS"]}: attribution of each lap\'s change', loc='left'); fig.tight_layout(); fig.savefig(A / 'winner_attribution.png', dpi=150)


if __name__ == '__main__': main()
