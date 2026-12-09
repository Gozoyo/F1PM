"""Part 3.2-3.3: model v market v log pool by market type, and a fee-aware betting simulation at T1. Races 6-12, Monza, and after Monza to Austin.
PL is refitted before every race on earlier races only; the log pool has fixed weight 0.5. Quotes: last hourly candle ending at or before T1 (asserted)."""
import json, math
from pathlib import Path
import numpy as np, pandas as pd
import common as C, prerace_pl as P
from blend import devig_prop, devig_topk, log_pool, log_pool_binary, logit, sig
from net import candle_rows
MT = C.R / 'market_types'; RAW = MT / 'raw'; RACES = C.CC[5:]; K_OF = dict(podium=3, top5=5, top10=10); SER = dict(winner='KXF1RACE', podium='KXF1RACEPODIUM', top5='KXF1TOP5', top10='KXF1TOP10')
TYPES = ['winner', 'podium', 'top5', 'top10', 'h2h']


def raw_quotes(pattern, c):
    """{ticker: (bid, ask, result)} from market_types/raw"""
    o = {}
    for f in sorted(RAW.glob(f'markets_*_{pattern}*_p*.json')):
        for m in C.jl(f)['markets']:
            tk = m['ticker']; cf = RAW / f'candles60_{tk}.json'; cf = cf if cf.exists() else cf.with_name(cf.stem + '_live.json')
            if not cf.exists(): continue
            r = [x for x in candle_rows(C.jl(cf)) if x[0] <= C.T1[c]]
            if not r: continue
            assert max(x[0] for x in r) <= C.T1[c]; z = pd.DataFrame(r).ffill().iloc[-1]; o[tk] = (float(z[1]), float(z[2]), m['result'])
    return o


def contracts(D):
    rows = []
    for i, r in enumerate(D):
        if r['code'] not in RACES: continue
        c = r['code']; th = P.fit(D[:i]); assert all(h['T1'] < r['T1'] for h in D[:i]); ix = {a: j for j, a in enumerate(r['ac'])}; pw = P.predict_win(th, r['X']); tk = P.predict_topk(th, r['X']); H = P.predict_h2h(th, r['X'])
        for ty in ('winner', 'podium', 'top5', 'top10'):
            if ty in ('winner', 'podium'): q = C.quotes(SER[ty], c, C.T1[c]); rs = C.results(SER[ty], c); Q = {a: (*q[a], rs[a]) for a in q}
            else: Q = {t[-3:]: v for t, v in raw_quotes(f'{SER[ty]}-{C.EV[c]}', c).items()}
            al = [a for a in Q if a in ix and np.isfinite(Q[a][0] + Q[a][1])]
            if not al: continue
            mid = np.array([max((Q[a][0] + Q[a][1]) / 2, .0005) for a in al]); po = (pw if ty == 'winner' else tk[K_OF[ty]])[[ix[a] for a in al]]
            if ty == 'winner': pm = devig_prop(mid); lp = log_pool(pm, po / po.sum())
            else: pm = devig_topk(mid, K_OF[ty]); lp = log_pool_binary(pm, po); lp = devig_topk(lp, K_OF[ty])
            for a, m, o, l in zip(al, pm, po, lp):
                b, s, res = Q[a]
                if res in ('yes', 'no'): rows.append(dict(race=c, type=ty, id=a, bid=b, ask=s, y=int(res == 'yes'), market=m, model=o, pool=l, primary=True))
        ev = {}
        for t, v in raw_quotes(f'KXF1H2H-{C.EV[c]}', c).items(): ev.setdefault(t.rsplit('-', 1)[0], {})[t[-3:]] = v
        for e, z in ev.items():
            if len(z) != 2 or any(a not in ix for a in z): print('skip', e, list(z)); continue
            a, b = sorted(z); m = {x: (z[x][0] + z[x][1]) / 2 for x in z}; pm = m[a] / (m[a] + m[b]); po = H[ix[a], ix[b]]; l = float(log_pool_binary(pm, po))
            for x, pmk, pol, lpx in ((a, pm, po, l), (b, 1 - pm, 1 - po, 1 - l)):
                if z[x][2] in ('yes', 'no'): rows.append(dict(race=c, type='h2h', id=f'{x}>{b if x == a else a}', bid=z[x][0], ask=z[x][1], y=int(z[x][2] == 'yes'), market=pmk, model=pol, pool=lpx, primary=x == a))
    return pd.DataFrame(rows)


def score(d):
    d = d[d.primary]; o = dict(n=len(d), races=d.race.nunique()); y = d.y.values
    for v in ('model', 'market', 'pool'):
        p = np.clip(d[v].values, 1e-4, 1 - 1e-4); o[f'LL_{v}'] = float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()); o[f'Br_{v}'] = float(((p - y) ** 2).mean())
    L = lambda v: -(y * np.log(np.clip(d[v], 1e-4, 1)) + (1 - y) * np.log(np.clip(1 - d[v], 1e-4, 1)))
    for v in ('model', 'pool'):  # race-clustered difference against the market
        g = (L(v) - L('market')).groupby(d.race).mean(); o[f'd_{v}'] = float(g.mean()); o[f'd_{v}_se'] = float(g.std(ddof=1) / np.sqrt(len(g))) if len(g) > 1 else np.nan
    return o


def fee(P_): return .07 * P_ * (1 - P_)
def order_fee(n, P_): return math.ceil(round(.07 * n * P_ * (1 - P_) * 100, 9)) / 100


def simulate_bets(d, col, thr):
    """bankroll 100 per race and market type; quarter Kelly; 5% cap per contract; 20% cap per race; whole contracts; best edge first"""
    bets = []
    for c, g in d.groupby('race', sort=False):
        cand = []
        for x in g.itertuples():
            p = getattr(x, col)
            for side, pr, pw, win in (('YES', x.ask, p, x.y), ('NO', 1 - x.bid, 1 - p, 1 - x.y)):
                pr = round(pr, 4)
                if not 0 < pr < 1: continue
                cost = pr + fee(pr); e = pw - cost
                if e > thr and cost < 1: cand.append((e, x.id, side, pr, pw, win, cost))
        left = 20.
        for e, id_, side, pr, pw, win, cost in sorted(cand, key=lambda z: (-z[0], z[1])):
            s = min(.25 * e / (1 - cost), .05) * 100; s = min(s, left); n = int(s / cost + 1e-9)
            while n and n * pr + order_fee(n, pr) > s + 1e-9: n -= 1
            if not n: continue
            f = order_fee(n, pr); st = n * pr + f; left -= st; bets.append(dict(race=c, id=id_, side=side, price=pr, n=n, stake=st, pnl=n * win - st, edge=e))
    return pd.DataFrame(bets, columns=['race', 'id', 'side', 'price', 'n', 'stake', 'pnl', 'edge'])


def summ(b):
    if not len(b): return dict(pnl_lo95=0., pnl_hi95=0., bets=0, staked=0., pnl=0., ros=np.nan, worst_race='-', worst_pnl=0.)
    g = b.groupby('race').pnl.sum().reindex(RACES).fillna(0).values; rg = np.random.default_rng(598); bs = g[rg.integers(0, len(g), (4000, len(g)))].sum(1)  # race-resampling interval
    g = b.groupby('race').pnl.sum(); return dict(pnl_lo95=float(np.quantile(bs, .025)), pnl_hi95=float(np.quantile(bs, .975)), bets=len(b), staked=b.stake.sum(), pnl=b.pnl.sum(), ros=b.pnl.sum() / b.stake.sum(), worst_race=g.idxmin(), worst_pnl=g.min())


def main():
    allE, allB, allK = [], [], []
    for src in ('qualifying', 'starting_grid'):
        D = C.build(src); d = contracts(D); d.insert(0, 'grid', src); d.to_csv(MT / f'contracts_{src}.csv', index=False)
        for ty in TYPES:
            x = d[d.type == ty]
            allE.append(dict(grid=src, type=ty, subset='all quotes', **score(x))); n = x[x.ask - x.bid <= .10 + 1e-9]
            if len(n[n.primary]): allE.append(dict(grid=src, type=ty, subset='spread<=10c', **score(n)))
            for col in ('pool', 'model'):
                for thr in (0., .02, .05):
                    b = simulate_bets(x, col, thr); b.assign(type=ty, p=col, thr=thr).to_csv(MT / 'bets' / f'{src}_{ty}_{col}_{thr}.csv', index=False); allB.append(dict(grid=src, type=ty, p=col, thr=thr, bucket='all', **summ(b)))
                    for nm, m in (('<10c', b.price < .1), ('10-50c', (b.price >= .1) & (b.price <= .5)), ('>50c', b.price > .5)): allB.append(dict(grid=src, type=ty, p=col, thr=thr, bucket=nm, **summ(b[m])))
    E, B = pd.DataFrame(allE), pd.DataFrame(allB); E.to_csv(C.R / 'market_type_table.csv', index=False); B.to_csv(C.R / 'betting_table.csv', index=False)
    pd.set_option('display.width', 250, 'display.max_rows', 600, 'display.max_columns', 30)
    print(E.round(4).to_string()); print(B[B.bucket == 'all'].round(3).to_string())
    print(B[B.bucket != 'all'].groupby(['grid', 'p', 'thr', 'bucket'])[['bets', 'staked', 'pnl']].sum().assign(ros=lambda z: z.pnl / z.staked).round(3).to_string())


if __name__ == '__main__': (MT / 'bets').mkdir(exist_ok=True); main()
