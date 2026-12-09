"""Kalshi comparison, attribution, events, lead/lag, charts. Run after model.py:  python -I analyse.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import model as M
import json, pickle, numpy as np, pandas as pd
R = M.R; AC = M.AC; PTS = M.PTS
with open(R / '_cache.pkl', 'rb') as f: C = pickle.load(f)
SS, P, AT = C['SS'], C['P'], C['AT']; T = {t: SS[t]['T'] for t in PTS}
k = pd.read_csv(M.B / 'kalshi_minute.csv'); k = k[k.market_ticker.str.startswith('KXF1RACE-')].copy()
k['drv'] = k.market_ticker.str[-3:]; k['ts'] = [M.ep(s) for s in k.ts_utc]; G = np.arange(k.ts.min(), k.ts.max() + 1, 60)
b = k.pivot(index='ts', columns='drv', values='yes_bid').reindex(G).ffill()
a = k.pivot(index='ts', columns='drv', values='yes_ask').reindex(G).ffill()
mid = (a + b) / 2; MK = mid.div(mid.sum(axis=1), axis=0)
lo = {t: np.floor(T[t] / 60) * 60 for t in PTS}  # last completed candle minute: no look-ahead for the market
hi = {t: np.ceil(T[t] / 60) * 60 for t in PTS}   # minute containing T_t: market sees up to 60 s more
mk = lambda d, m: float(MK.at[m, d]) if d in MK else np.nan
pd.DataFrame([dict(lap=t, ts_utc=M.iso(T[t]), driver=d, p_model=round(float(P[t][i]), 4), p_market=round(mk(d, lo[t]), 4), p_market_next_minute=round(mk(d, hi[t]), 4))
              for t in PTS for i, d in enumerate(AC)]).to_csv(R / 'lap_probs.csv', index=False)
TOP = [AC[i] for i in np.argsort(-np.max([P[t] for t in PTS], axis=0), kind='stable')[:6]]; print('TOP', TOP)
# ---- event tags
ov = M.J('overtakes.json'); X = M.load(); rc = X['rc']
KW = [('SAFETY CAR DEPLOYED', 'SC'), ('VSC DEPLOYED', 'VSC'), ('VSC ENDING', 'VSC-end'), ('RED FLAG -', 'RED'), ('STANDING START', 'restart')]
def tags(d, p, t):
    n = M.DN[AC.index(d)]; A, Z = T[p], T[t]; out = []; i = AC.index(d)
    for x in X['pit']:
        if x['d'] == n and x['n'] != 3 and A < x['exit'] and x['entry'] <= Z: out.append('pit')
        if x['d'] == n and x['n'] == 3 and A < x['exit'] <= Z: out.append('redflag-tyres')
    for kw, l in KW:
        if any(A < r['t'] <= Z and r['m'].startswith(kw) for r in rc): out.append(l)
    u = sum(A < M.ep(o['date']) <= Z and o['overtaking_driver_number'] == n for o in ov)
    v = sum(A < M.ep(o['date']) <= Z and o['overtaken_driver_number'] == n for o in ov)
    if u: out.append(f'+{u} pass')
    if v: out.append(f'-{v} passed')
    g = SS[t]['gp']['gap'][i] - SS[p]['gp']['gap'][i]
    if abs(g) > 2: out.append(f'gap{g:+.1f}s')
    op, np_ = SS[p]['gp']['pos'][i], SS[t]['gp']['pos'][i]
    if op != np_: out.append(f'P{int(op)}>P{int(np_)}')
    return ';'.join(out)
rows = []
for t, p, row in AT:
    for d in TOP:
        i = AC.index(d); rows.append(dict(lap=t, prev_lap=p, ts_utc=M.iso(T[t]), driver=d, p_prev=round(float(P[p][i]), 4), p_now=round(float(P[t][i]), 4),
            dp=round(float(P[t][i] - P[p][i]), 4), **{c: round(float(v[i]), 4) for c, v in row.items()}, tags=tags(d, p, t)))
at = pd.DataFrame(rows); at.to_csv(R / 'attribution.csv', index=False)
comps = ['laps_remaining', 'gaps_positions', 'tyre_stop', 'pace', 'track_status']
print('share of |dp| by component', (at[comps].abs().sum() / at[comps].abs().sum().sum()).round(3).to_dict())
# ---- event table
def cover_market(d, p, t, dm):
    base = mk(d, lo[p])
    for m in np.arange(lo[p] + 60, T[t] + 601, 60):
        if m in MK.index and (mk(d, m) - base) * np.sign(dm) >= abs(dm) / 2: return round((m - T[t]) / 60, 1)
    return 'never within 10 min'
def cover_model(d, p, t, dk):
    i = AC.index(d); base = P[p][i]
    for s in PTS:
        if T[p] < T[s] <= T[t] + 600 and (P[s][i] - base) * np.sign(dk) >= abs(dk) / 2: return round((T[s] - T[t]) / 60, 1)
    return 'never within 10 min'
ev = []
for t, p, _ in AT:
    for d in AC:
        if d not in MK: continue
        i = AC.index(d); dm = float(P[t][i] - P[p][i]); dk = mk(d, lo[t]) - mk(d, lo[p]); dk2 = mk(d, hi[t]) - mk(d, hi[p])
        z = dict(lap=t, ts=M.hm(T[t]), driver=d, tags=tags(d, p, t), dp_model=round(dm, 3), dp_market=round(dk, 3), dp_market_next_min=round(dk2, 3))
        if abs(dm) > .05: ev.append(dict(kind='model_move', **z, half_cover_min=cover_market(d, p, t, dm)))
        if abs(dk) > .05 and not (dm * np.sign(dk) >= abs(dk) / 2): ev.append(dict(kind='market_move_model_did_not', **z, half_cover_min=cover_model(d, p, t, dk)))
ev = pd.DataFrame(ev); ev.to_csv(R / 'events.csv', index=False)
mm = ev[ev.kind == 'model_move']; e2 = ev[ev.kind != 'model_move']
def summ(x):
    n = pd.to_numeric(x.half_cover_min, errors='coerce'); return dict(n=len(x), by_lap_end=int((n <= 0).sum()), in_1min=int(((n > 0) & (n <= 1)).sum()), in_1_10min=int((n > 1).sum()), never=int(n.isna().sum()))
print('model moves', summ(mm)); print('market moves', summ(e2))
print('sign agree same-lap', int((np.sign(mm.dp_model) == np.sign(mm.dp_market)).sum()), len(mm))
# placebo: same half-cover test against the market with the opposite sign
pl = 0
for x in mm.itertuples():
    p = [q for t, q, _ in AT if t == x.lap][0]; pl += cover_market(x.driver, p, x.lap, -x.dp_model) != 'never within 10 min'
print('placebo opposite-direction coverage', pl, 'of', len(mm))
# ---- log loss
E = [t for t in PTS if t < M.NL]; A_ = AC.index('ANT'); clip = lambda v: max(v, 1 / M.N)
ll = lambda f, ts=E: float(np.mean([-np.log(clip(f(t))) for t in ts]))
LL = {}
for nm, ts in dict(all=E, pre_restart=[0, 1, 2, 3], laps6_27=list(range(6, 28)), laps28_52=list(range(28, 53))).items():
    LL[nm] = dict(n=len(ts), model=ll(lambda t: P[t][A_], ts), market_last_min=ll(lambda t: mk('ANT', lo[t]), ts), market_next_min=ll(lambda t: mk('ANT', hi[t]), ts),
        sens_literal_spec=ll(lambda t: C['literal'][t][A_], ts), sens_fuel03=ll(lambda t: C['noridge_fuel03'][t][A_], ts))
print(json.dumps(LL, indent=0))
worse = sum(-np.log(clip(P[t][A_])) < -np.log(clip(mk('ANT', lo[t]))) for t in E); print('model better on', worse, 'of', len(E))
# ---- lead/lag: corr(dModel[m], dMarket[m+lag]); lag>0 means the model moved first
def leadlag(d, A, Z):
    m = G[(G >= A) & (G <= Z)]; i = AC.index(d); pm = np.array([P[max(t for t in PTS if T[t] <= x)][i] for x in m]); x = np.diff(pm); y = np.diff(MK.loc[m, d].values); o = {}
    for L in range(-5, 6):
        u, v = (x[:len(x) - L], y[L:]) if L >= 0 else (x[-L:], y[:L])
        o[L] = round(float(np.corrcoef(u, v)[0, 1]), 3)
    best = max(o, key=lambda q: o[q]); return dict(corr_by_lag=o, peak_lag_min=best, peak_corr=o[best], n=len(x), approx_95=round(1.96 / np.sqrt(len(x)), 2))
W = dict(racing_laps_6_53=(M.ep('2026-09-06T13:48:00Z'), M.ep('2026-09-06T14:55:00Z')), full_race=(M.ep('2026-09-06T13:03:00Z'), M.ep('2026-09-06T14:55:00Z')))
LG = {w: {d: leadlag(d, *z) for d in ('ANT', 'RUS', 'VER')} for w, z in W.items()}
json.dump(dict(convention='corr(dModel[m], dMarket[m+lag]); lag>0: model first', leadlag=LG, log_loss_ANT=LL, summary=dict(model_moves=summ(mm), market_moves=summ(e2))), open(R / 'leadlag.json', 'w'), indent=1)
for w in LG:
    for d in LG[w]: print(w, d, LG[w][d])
print('lap ANT/RUS/VER model|market lo|hi')
for t in (0, 3, 27, 28, 30, 40, 50): print(t, M.hm(T[t]), [(d, round(float(P[t][AC.index(d)]), 3), round(mk(d, lo[t]), 3), round(mk(d, hi[t]), 3)) for d in ('ANT', 'RUS', 'VER')], 'lit', C['literal'][t][A_], 'f03', C['noridge_fuel03'][t][A_])
pd.set_option('display.width', 250, 'display.max_columns', 20, 'display.max_rows', 200, 'display.max_colwidth', 60)
print(mm.reindex(mm.dp_model.abs().sort_values(ascending=False).index).head(18).to_string()); print(e2.reindex(e2.dp_market.abs().sort_values(ascending=False).index).head(15).to_string())
print(at[at.driver == 'ANT'].reindex(columns=['lap', 'p_now', 'dp'] + comps + ['tags']).to_string())
# ---- charts
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.dates as md, datetime as dt
col = ['#4269d0', '#ff725c', '#3ca951', '#a463f2', '#9c6b4e', '#6cc5b0']; D = lambda s: dt.datetime.fromtimestamp(s, dt.timezone.utc)
fig, ax = plt.subplots(figsize=(13, 6.5))
for (s, e, c, l) in (('13:06:49', '13:07:43', '#f5d76e', 'SC'), ('13:07:43', '13:46:03', '#f1a9a0', 'Red flag'), ('14:17:45', '14:19:42', '#c5e1a5', 'VSC')):
    ax.axvspan(D(M.ep('2026-09-06T' + s + 'Z')), D(M.ep('2026-09-06T' + e + 'Z')), color=c, alpha=.6, label=l, lw=0)
m = G[(G >= M.ep('2026-09-06T13:00:00Z')) & (G <= M.ep('2026-09-06T14:56:00Z'))]
for c, d in zip(col, TOP):
    ax.step([D(T[t]) for t in PTS], [P[t][AC.index(d)] for t in PTS], where='post', color=c, lw=1.8, label=d)
    if d in MK: ax.plot([D(x) for x in m], MK.loc[m, d], color=c, ls='--', lw=1.1)
ax.xaxis.set_major_formatter(md.DateFormatter('%H:%M')); ax.set_xlabel('UTC'); ax.set_ylabel('P(win)'); ax.set_ylim(0, 1.02); ax.set_title('Monza 2026: model (solid) vs Kalshi mid, normalised (dashed)'); ax.legend(ncol=5, loc='upper left', fontsize=9); fig.tight_layout(); fig.savefig(R / 'win_prob_paths.png', dpi=130)
fig, ax = plt.subplots(figsize=(13, 6)); z = at[at.driver == 'ANT']; up = np.zeros(len(z)); dn = np.zeros(len(z)); ax.set_ylim(-.65, .5)
for c, n in zip(col, comps):
    v = z[n].values; ax.bar(z.lap, v, bottom=np.where(v >= 0, up, dn), color=c, label=n, width=.8); up += np.maximum(v, 0); dn += np.minimum(v, 0)
ax.plot(z.lap, z.dp, 'k.', label='total change'); ax.axhline(0, color='k', lw=.6); ax.set_xlabel('lap (bar = change since previous forecast point)'); ax.set_ylabel('change in P(ANT wins)'); ax.set_title('ANT: attribution of each lap\'s change'); ax.legend(ncol=3, fontsize=9); fig.tight_layout(); fig.savefig(R / 'ant_attribution.png', dpi=130)
