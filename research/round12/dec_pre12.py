"""Round 12 Decision Model 1 (pre-race). Flow, run once per race right after qualifying (snapshot T1):
  data   A1 (OpenF1 qualifying + grid) -> quali gap, grid; A3 (results history) -> team strength, driver form; A6 (Kalshi KXF1RACE book) -> bid/ask
  model  DF4 (Plackett-Luce) and RF_4f, each fitted only on earlier races (round 8 rolling predictions, read-only)
  pool   pi ∝ DF4^.25 · RF^.25 · K^.5, K = additive de-vig of the T1 mid prices (weights: see prerace12.py)
  edge   YES_j: pi_j - ask_j - fee(ask_j);   NO_j: (1 - pi_j) - (1 - bid_j) - fee(1 - bid_j)       fee(c) = .07 c (1 - c)
  gate   liquidity: bid > 0 and ask - bid <= 10c (early-2025 books were often 0/85c);
         edge > delta, fill within [cmin, .95], at most kmax contracts per race (largest edges first)
  size   flat $10 per contract-position, or 1/4 Kelly on a $100 race budget (variant)
  choose delta / cmin / side on EARLIER races only (>= 10 earlier races; else the declared default); stand aside if all were negative
Fills: the T1 quote itself (+0 / +1c / +2c slippage). Settlement: race winner. 46 Kalshi races 2025-26.
Heatmap: realised net edge per $1 contract by (ask bucket x model-minus-market disagreement bucket)."""
from r12 import *
import itertools
D = load_pkl(REV / 'round2' / 'form' / 'preds.pkl')['D']
PP = load_pkl(REV / 'round8' / 'cache' / 'prerace_preds.pkl')['P']
RECS = sorted(load_pkl(REV / 'round6' / 'backtest' / 'prerace.pkl')['recs'], key=lambda r: r['T']['T1'])
WTS = (.25, .25, .5)


def norm(v): v = np.maximum(np.asarray(v, float), 1e-6); return v / v.sum()
def geo(ps, ws): l = sum(w * np.log(norm(p)) for p, w in zip(ps, ws)); e = np.exp(l - l.max()); return e / e.sum()


def race_inputs(r):
    i = r['i']; mk = r['MK']['T1']; pi = geo([PP[i]['DF4'], PP[i]['RF_4f'], PP[i]['kalshi_add']], WTS)
    return dict(i=i, code=r['code'], year=r['year'], pi=pi, K=norm(PP[i]['kalshi_add']), bid=np.asarray(mk['bid'], float), ask=np.asarray(mk['ask'], float), w=int(r['win']), ac=r['ac'])


RACES = [race_inputs(r) for r in RECS]
SPREAD = .10


def liquid(x, j): a, b = x['ask'][j], x['bid'][j]; return bool(np.isfinite(a) and np.isfinite(b) and b > 0 and a - b <= SPREAD + 1e-9)
GRID = dict(delta=[.01, .02, .03, .05], cmin=[.03, .10, .25], side=['YES', 'BOTH'], kmax=[1, 3])
DEFAULT = dict(delta=.03, cmin=.10, side='YES', kmax=1)


def cands(x, prm, slip=0.):
    out = []
    for j in range(len(x['pi'])):
        a, b = x['ask'][j], x['bid'][j]
        if not liquid(x, j): continue
        if np.isfinite(a) and prm['cmin'] <= a <= .95:
            fill = a + slip; e = x['pi'][j] - fill - fee(fill)
            if e > prm['delta']: out.append(dict(j=j, side='YES', fill=fill, edge=e, prob=x['pi'][j], win=int(j == x['w'])))
        if prm['side'] == 'BOTH' and np.isfinite(b) and b > 0:
            nfill = 1 - b + slip
            if prm['cmin'] <= nfill <= .95:
                e = (1 - x['pi'][j]) - nfill - fee(nfill)
                if e > prm['delta']: out.append(dict(j=j, side='NO', fill=nfill, edge=e, prob=1 - x['pi'][j], win=int(j != x['w'])))
    return sorted(out, key=lambda z: -z['edge'])[:prm['kmax']]


def pnl(z, sizing='flat', budget=100.):
    cost = z['fill'] + fee(z['fill'])
    if sizing == 'flat': stake = 10.
    else:   # 1/4 Kelly for a binary contract bought at all-in cost `cost`, believed prob p
        p = z['prob']; k = max((p - cost) / (1 - cost), 0.); stake = .25 * k * budget
    return stake * (z['win'] - cost) / cost, stake


def race_pnl(x, prm, slip=0., sizing='flat'):
    B_ = cands(x, prm, slip); r = [pnl(z, sizing) for z in B_]; return sum(a for a, _ in r), sum(s for _, s in r), B_


def backtest(warm=10, slip=0., sizing='flat', fixed=None):
    per, nb, wins, stakes, CH, bets = [], 0, 0, 0., [], []
    for t, x in enumerate(RACES):
        if t < warm: continue
        prm = fixed
        if prm is None:
            best = None
            for v in itertools.product(*GRID.values()):
                pm = dict(zip(GRID, v)); tot = sum(race_pnl(y, pm, 0., sizing)[0] for y in RACES[:t])
                if best is None or tot > best[0] + 1e-9: best = (tot, pm)
            prm = best[1] if best[0] > 0 else None
        CH.append(prm)
        if prm is None: per.append(0.); continue
        p, s, B_ = race_pnl(x, prm, slip, sizing); per.append(p); nb += len(B_); wins += sum(z['win'] for z in B_); stakes += s
        bets += [dict(z, race=x['code'], drv=x['ac'][z['j']]) for z in B_]
    per = np.array(per); h = len(per) // 2
    return dict(pnl_per_race=boot(per), total=float(per.sum()), n=nb, wins=wins, staked=stakes, roi=float(per.sum() / stakes) if stakes else None,
                first_half=float(per[:h].sum()), second_half=float(per[h:].sum()), per_race=per.tolist(), choices=CH, bets=bets)


def heat():
    """every (race, driver) YES opportunity at T1: net = win - ask - fee(ask), binned by ask and by pi - K (model minus market, de-vig)"""
    AB = [0, .03, .10, .25, .50, 1.01]; ABN = ['<3c', '3-10c', '10-25c', '25-50c', '>=50c']
    DB = [-1, -.03, -.01, .01, .03, 1]; DBN = ['< -3pt', '-3..-1', '-1..+1', '+1..+3', '> +3pt']
    T = {}
    for x in RACES:
        for j in range(len(x['pi'])):
            a = x['ask'][j]
            if not (liquid(x, j) and .01 <= a <= .99): continue
            ia = int(np.digitize(a, AB) - 1); idd = int(np.digitize(x['pi'][j] - x['K'][j], DB) - 1)
            T.setdefault((ia, idd), []).append(dict(race=x['code'], net=int(j == x['w']) - a - fee(a), win=int(j == x['w']), ask=a))
    out = {}
    for (ia, idd), v in T.items():
        races = sorted({e['race'] for e in v})
        out[f'{ABN[ia]}|{DBN[idd]}'] = dict(n=len(v), races=len(races), wins=int(sum(e['win'] for e in v)), net=float(np.mean([e['net'] for e in v])),
                                           net_boot=boot([np.mean([e['net'] for e in v if e['race'] == c]) for c in races], b=2000), ask=float(np.mean([e['ask'] for e in v])))
    return dict(cells=out, ABN=ABN, DBN=DBN)


def calib():
    """by ask bucket: mean de-vig market prob, mean model prob, realised win rate (all 46 x 20 contracts)"""
    AB = [0, .03, .10, .25, .50, 1.01]; o = {}
    for k in range(5):
        a, m, w, n = [], [], [], 0
        for x in RACES:
            for j in range(len(x['pi'])):
                if liquid(x, j) and AB[k] <= x['ask'][j] < AB[k + 1]: a.append(x['K'][j]); m.append(x['pi'][j]); w.append(int(j == x['w']))
        o[k] = dict(n=len(w), market=float(np.mean(a)), model=float(np.mean(m)), win=float(np.mean(w)), wins=int(sum(w)))
    return o


def main():
    res = dict(n_races=len(RACES), first=RACES[0]['code'], last=RACES[-1]['code'])
    res['nested'] = {f'slip{s}': backtest(slip=s / 100) for s in (0, 1, 2)}
    res['nested_kelly'] = backtest(sizing='kelly')
    res['fixed_default'] = {f'slip{s}': backtest(slip=s / 100, fixed=DEFAULT) for s in (0, 2)}
    res['liquid_contracts'] = sum(liquid(x, j) for x in RACES for j in range(len(x['pi']))); res['liquid_by_race'] = {x['code']: sum(liquid(x, j) for j in range(len(x['pi']))) for x in RACES}
    fav = []
    for x in RACES[10:]:
        js = [j for j in range(len(x['pi'])) if liquid(x, j)]
        if not js: fav.append(0.); continue
        j = max(js, key=lambda j: x['K'][j]); a = x['ask'][j]; fav.append(pnl(dict(fill=a, win=int(j == x['w']), prob=1.))[0])
    res['baseline_buy_favourite'] = dict(pnl_per_race=boot(fav), total=float(sum(fav)), per_race=fav)
    res['model_minus_favourite'] = boot(np.array(res['nested']['slip0']['per_race']) - np.array(fav))
    res['heat'] = heat(); res['calib'] = calib()
    jdump(res, HERE / 'dec_pre12.json'); (CACHE / 'dec_pre12.pkl').write_bytes(pickle.dumps(res))
    for k, v in list(res['nested'].items()) + [('kelly', res['nested_kelly'])] + [('fixed ' + a, b) for a, b in res['fixed_default'].items()]:
        print(f'{k:12s} $/race {fmt(v["pnl_per_race"], 2)} {v["pnl_per_race"]["verdict"]} total {v["total"]:.2f} bets {v["n"]} wins {v["wins"]} roi {v["roi"]} halves {v["first_half"]:.1f}/{v["second_half"]:.1f}')
    print('fav baseline', fmt(res['baseline_buy_favourite']['pnl_per_race'], 2), 'model - fav', fmt(res['model_minus_favourite'], 2))
    print('last choice', res['nested']['slip0']['choices'][-1], 'stand-aside races', sum(c is None for c in res['nested']['slip0']['choices']))
    for k, v in sorted(res['heat']['cells'].items()): print('  ', k, v['n'], v['wins'], round(v['net'], 3), fmt(v['net_boot']))
    print(res['calib'])


if __name__ == '__main__': main()
