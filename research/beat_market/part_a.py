"""Part A: pre-race (T1 = qualifying end + 1 h) Plackett-Luce model and market blends.  python -I -X utf8 part_a.py
All fits use races strictly before the target race. Monza (ITA) is scored once, after fitting on the 12 earlier races."""
import site; site.addsitedir(site.getusersitepackages())
import json, sys, datetime as dt
from pathlib import Path
import numpy as np, pandas as pd
R = Path(__file__).resolve().parent; RAW = R / 'raw'
J = lambda n: json.loads((RAW / n).read_text('utf8'))
CC = ['AUS', 'CHI', 'JAP', 'MIA', 'CAN', 'MON', 'BAR', 'AUT', 'BRI', 'BEL', 'HUN', 'DUT', 'ITA']
ep = lambda s: dt.datetime.fromisoformat(s.replace('Z', '+00:00')).timestamp()
S = [s for s in J('sessions_2026.json') if not s['is_cancelled'] and s['date_start'] < '2026-09-07']
Q = [s for s in S if s['session_name'] == 'Qualifying']; RC = [s for s in S if s['session_name'] == 'Race']
assert len(Q) == len(RC) == 13
K = pd.read_csv(R.parent / 'kalshi' / 'kalshi_f1_2026_candles.csv', dtype={'yes_bid_close': float})
K = K[K.series_ticker == 'KXF1RACE'].copy(); K['ts'] = pd.to_datetime(K.candle_end_ts_utc).astype('int64')
K['ts'] = [ep(s) for s in K.candle_end_ts_utc]


def finish_pct(res):
    pos = {x['driver_number']: x['position'] for x in res}; n = len(res); cl = [d for d in pos if pos[d]]
    tail = (len(cl) + 1 + n) / 2  # unclassified share the mean of the remaining places
    return {d: ((pos[d] or tail) - 1) / (n - 1) for d in pos}


def build(grid_src):
    out = []; tm_hist = {}
    for i, c in enumerate(CC):
        q, r = Q[i], RC[i]; qr = J(f'a/session_result_{q["session_key"]}.json')
        dd = {d['driver_number']: d for d in J(f'a/drivers_{q["session_key"]}.json')}
        QR = {x['driver_number']: x for x in qr}; nums = sorted(dd)
        pos = {d: (QR[d]['position'] if d in QR else None) for d in nums}
        miss = [d for d in nums if not pos[d]]; mx = max(p for p in pos.values() if p)
        for d in miss: pos[d] = mx + (1 + len(miss)) / 2
        gap = {}
        for d in nums:
            g = QR.get(d, {}).get('gap_to_leader') or []; g = g if isinstance(g, list) else [g]
            g = [x for x in g if isinstance(x, (int, float))]; gap[d] = min(g[-1], 5.) if g else np.nan
        mg = np.nanmax(list(gap.values())); gap = {d: mg if np.isnan(v) else v for d, v in gap.items()}
        if grid_src == 'starting_grid':
            g = {x['driver_number']: x['position'] for x in J(f'a/starting_grid_{q["session_key"]}.json')}
            pos = {d: g.get(d, 22) for d in nums}
        tf = {}
        for d in nums:
            h = tm_hist.get(dd[d]['team_name'], []); tf[d] = (sum(h) + 4 * .5) / (len(h) + 4)
        X = np.array([[np.log(pos[d]), gap[d], tf[d]] for d in nums])
        # ---- market at T1
        T1 = ep(q['date_end']) + 3600; k = K[(K.event_ticker == f'KXF1RACE-{c}GP26') & (K.ts <= T1)].sort_values('ts')
        mid = {}
        for tk, g in k.groupby('market_ticker'):
            g = g.ffill(); b, a = g.yes_bid_close.iloc[-1], g.yes_ask_close.iloc[-1]; mid[tk[-3:]] = (b + a) / 2
        ac = [dd[d]['name_acronym'] for d in nums]
        nomkt = [a for a in ac if not (mid.get(a, np.nan) > 0)]; extra = {a: round(v, 4) for a, v in mid.items() if a not in ac}
        pm = np.array([mid[a] if mid.get(a, np.nan) > 0 else .0005 for a in ac]); over = pm.sum(); pm = pm / over
        rr = J(f'a/session_result_{r["session_key"]}.json'); rp = {x['driver_number']: x['position'] for x in rr}
        order = [nums.index(d) for d in sorted((d for d in rp if rp[d]), key=lambda d: rp[d])[:3] if d in nums]
        kw = K[(K.event_ticker == f'KXF1RACE-{c}GP26') & (K.market_result == 'yes')].market_ticker.str[-3:].unique()
        assert list(kw) == [ac[order[0]]], (c, kw, ac[order[0]])
        out.append(dict(code=c, ac=ac, X=X, pm=pm, top3=order, w=order[0], T1=T1, overround=over, nomkt=nomkt, extra=extra))
        # results of race i become history only after features for race i were built
        rd = {d['driver_number']: d for d in J(f'a/drivers_{r["session_key"]}.json')}
        for d, v in finish_pct(rr).items(): tm_hist.setdefault(rd[d]['team_name'], []).append(v)
    return out


def newton(obj, x, it=200):
    for _ in range(it):
        f, g, H = obj(x); s = np.linalg.solve(H, g); t = 1.
        while obj(x - t * s)[0] > f + 1e-12 and t > 1e-8: t /= 2
        x = x - t * s
        if abs(s).max() * t < 1e-10: break
    return x


def stages(Z, choice):  # negative log lik, grad, hess of sequential (Plackett-Luce) choices with utilities Z@b
    def o(b, lam=0.):
        f = .5 * lam * b @ b; g = lam * b; H = lam * np.eye(len(b))
        for z, ch in zip(Z, choice):
            av = np.ones(len(z), bool)
            for c in ch:
                u = z @ b; u = u - u[av].max(); e = np.exp(u) * av; p = e / e.sum(); m = p @ z
                f -= np.log(p[c]); g = g - (z[c] - m); H = H + (z * p[:, None]).T @ z - np.outer(m, m); av[c] = False
        return f, g, H
    return o


def fit_pl(tr):
    if not tr: return np.zeros(3), np.zeros(3), np.ones(3)
    A = np.vstack([r['X'] for r in tr]); mu, sd = A.mean(0), A.std(0); sd = np.where(sd > 1e-9, sd, 1)
    o = stages([(r['X'] - mu) / sd for r in tr], [r['top3'] for r in tr]); return newton(lambda b: o(b, 1.), np.zeros(3)), mu, sd


def softmax(u): e = np.exp(u - u.max()); return e / e.sum()


def fit_blend(tr, cols):
    Z = [np.column_stack([np.log(r[c]) for c in cols]) for r in tr]; o = stages(Z, [[r['w']] for r in tr])
    return newton(lambda b: (lambda f, g, H: (f, g, H + 1e-9 * np.eye(len(b))))(*o(b)), np.ones(len(cols)) / len(cols))


def run(grid_src):
    D = build(grid_src); betas = []
    for i, r in enumerate(D):
        b, mu, sd = fit_pl(D[:i]); r['po'] = softmax((r['X'] - mu) / sd @ b); betas.append(b.round(3).tolist())
    rows = []; W = []
    for i in range(5, 13):
        r = D[i]; tr = D[:i]; a = fit_blend(tr, ['pm'])[0]; ab = fit_blend(tr, ['pm', 'po'])
        P = dict(market=r['pm'], model=r['po'], flb=softmax(a * np.log(r['pm'])), benter=softmax(ab[0] * np.log(r['pm']) + ab[1] * np.log(r['po'])),
                 equal=softmax(.5 * np.log(r['pm']) + .5 * np.log(r['po'])))
        W.append(dict(race=r['code'], n_train=i, a_flb=a, a=ab[0], b=ab[1]))
        for n, p in P.items():
            y = np.zeros(len(p)); y[r['w']] = 1
            rows.append(dict(race=r['code'], variant=n, winner=r['ac'][r['w']], p_winner=p[r['w']], logloss=-np.log(p[r['w']]), brier=((p - y) ** 2).sum()))
    return D, pd.DataFrame(rows), pd.DataFrame(W), betas


if __name__ == '__main__':
    out = {}
    for src in ('qualifying', 'starting_grid'):
        D, S_, W, betas = run(src); t = S_[S_.race != 'ITA'].groupby('variant')[['logloss', 'brier']].mean(); z = S_[S_.race == 'ITA'].set_index('variant')
        o = ['market', 'model', 'flb', 'benter', 'equal']; print('==', src)
        print(pd.concat({'rolling': t.loc[o], 'monza': z.loc[o, ['logloss', 'brier', 'p_winner']]}, axis=1).round(4).to_string()); print(W.round(3).to_string())
        print(S_.pivot(index='race', columns='variant', values='logloss').loc[CC[5:], o].round(3).to_string())
        out[src] = dict(rolling=t.loc[o].to_dict('index'), monza=z.loc[o, ['logloss', 'brier', 'p_winner']].to_dict('index'),
                        weights=W.to_dict('records'), per_race=S_.to_dict('records'), pl_beta_standardised_by_target=dict(zip(CC, betas)))
        for r in D: print(r['code'], 'overround %.3f' % r['overround'], 'no market', r['nomkt'], 'market only', r['extra'], 'winner', r['ac'][r['w']], 'mkt %.3f mod %.3f' % (r['pm'][r['w']], r['po'][r['w']]))
        print('betas', betas)
        z = D[-1]; i = np.argsort(-z['pm'])[:6]; print([(z['ac'][j], round(float(z['pm'][j]), 3), round(float(z['po'][j]), 3)) for j in i])
    (R / 'results_a.json').write_text(json.dumps(out, indent=1, default=float))
