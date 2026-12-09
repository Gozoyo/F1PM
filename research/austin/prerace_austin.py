"""Austin pre-race: T0 (first session start, no grid) and T1 (qualifying end + 1 h). PL fitted on the 17 earlier 2026 races. Writes prerace_T0.csv, prerace_T1.csv, prerace_results.json."""
import sys, json
from pathlib import Path
A = Path(__file__).resolve().parent; sys.path.insert(0, str(A.parent / 'local_model'))
import numpy as np, pandas as pd
import common as C, prerace_pl as P
from blend import devig_prop, log_pool, flb, benter, fit_loglinear
OUT = {}


def mkt(c, T, ac):
    q = C.quotes('KXF1RACE', c, T); mid = np.array([max(sum(q[a]) / 2, .0005) if a in q and np.isfinite(sum(q[a])) else .0005 for a in ac]); return devig_prop(mid), mid.sum()


def tab(ac, team, P_, n=8):
    z = pd.DataFrame(dict(driver=ac, team=team, **P_)); z['top'] = z[['market', 'model']].max(axis=1); return z.sort_values('market', ascending=False).head(n).drop(columns='top')


def score(P_, w): return {k: dict(p_winner=float(p[w]), logloss=float(-np.log(p[w])), brier=float(((p - np.eye(len(p))[w]) ** 2).sum())) for k, p in P_.items()}


# ---- T1
for src in ('qualifying', 'starting_grid'):
    D = C.build(src); r = D[-1]; tr = D[:-1]; assert r['code'] == 'UNIS' and all(x['T1'] < r['T1'] for x in tr)
    for i, x in enumerate(D): x['po'] = P.predict_win(P.fit(D[:i]), x['X'])
    a = fit_loglinear(tr, ['pm'])[0]; ab = fit_loglinear(tr[0:], ['pm', 'po']); pm = r['pm']
    V = dict(market=pm, model=r['po'], flb=flb(pm, a), benter=benter(pm, r['po'], ab), log_pool=log_pool(pm, r['po'])); t = tab(r['ac'], r['team'], V); t.insert(2, 'slot', [r['slot'][r['ac'].index(d)] for d in t.driver])
    OUT[f'T1_{src}'] = dict(cutoff=C.iso(r['T1']), overround=float(r['overround']), winner=r['ac'][r['w']], winner_slot=r['slot'][r['w']], scores=score(V, r['w']), weights=dict(a_flb=float(a), a=float(ab[0]), b=float(ab[1])), beta=dict(zip(P.FEATURES, P.fit(tr)[0].tolist())), top8=t.to_dict('records'))
    t.to_csv(A / f'prerace_T1_{src}.csv', index=False); print(src, OUT[f'T1_{src}']['cutoff'], 'a,b', a, ab); print(t.round(3).to_string()); print(pd.DataFrame(score(V, r['w'])).T.round(3).to_string())
    fin = [r['ac'][j] for j in np.argsort(r['finish'])[:5]]

# ---- T0: no grid. Features from results of earlier races only: previous-race finish pct, previous-race quali gap, constructor shrunk pct
D = C.build('qualifying')
for i, r in enumerate(D):
    if i == 0: continue
    pv = D[i - 1]; assert C.RACE_START[pv['code']] < C.T0[r['code']]; fp = {}; n = len(pv['nums']); cl = int((pv['finish'] < 99).sum())
    for k, d in enumerate(pv['nums']): fp[d] = ((pv['finish'][k] if pv['finish'][k] < 99 else (cl + 1 + n) / 2) - 1) / (n - 1)
    gp = dict(zip(pv['nums'], pv['X'][:, 1])); mf, mg = float(np.median(list(fp.values()))), float(np.median(list(gp.values())))
    r['X0'] = np.array([[fp.get(d, mf), gp.get(d, mg), r['X'][j, 2]] for j, d in enumerate(r['nums'])]); r['sees'] = pv['code']
r = D[-1]; th = P.fit(D[1:-1], feat='X0'); po = P.predict_win(th, r['X0']); T0 = C.T0['UNIS']; pm, ov = mkt('UNIS', T0, r['ac']); assert T0 < C.ep(C.ses('UNIS', 'Practice 1')['date_start']) + 1
V = dict(market=pm, model=po, log_pool=log_pool(pm, po)); t = tab(r['ac'], r['team'], V); t.to_csv(A / 'prerace_T0.csv', index=False)
OUT['T0'] = dict(cutoff=C.iso(T0), form_race=r['sees'], overround=float(ov), scores=score(V, r['w']), beta=dict(prev_finish=th[0][0], prev_quali_gap=th[0][1], constructor=th[0][2]), top8=t.to_dict('records'))
OUT['result_top5'] = fin; OUT['sprint_weekend'] = any(s['session_name'].startswith('Sprint') for s in C.SES if s['meeting_key'] == C.MEET['UNIS']); OUT['sessions'] = [(s['session_name'], s['date_start']) for s in C.SES if s['meeting_key'] == C.MEET['UNIS']]
print('T0', C.iso(T0), 'overround', ov); print(t.round(3).to_string()); print(pd.DataFrame(score(V, r['w'])).T.round(3).to_string()); print(OUT['sprint_weekend'], OUT['sessions'], fin, OUT['T0']['beta'])
(A / 'prerace_results.json').write_text(json.dumps(OUT, indent=1, default=float))
