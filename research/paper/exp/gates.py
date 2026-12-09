"""Paper experiments 2 and 3 (in-race decision layer), from the round-12 forecasts (read-only: round12/cache/in12x.pkl, round10 panels).
Exp 2  consistency gates x position sizing, leader contract, 28 within-season test races (15 of 2025 + 13 of 2026).
       Edge = P_RC0 - ask - fee(ask) for YES (mirror for NO). Gates:
         none        edge > delta only
         late        progress >= 0.75 forced
         agree_R     race survival on the same side of the all-in cost
         agree_MC    Monte Carlo on the same side
         agree_RMC   both (= round-12 recommended rule)
         agree_all   race survival, MC and the four-way fusion
         strict_RMC  race survival and MC each clear cost + delta (not only cost)
       delta / fmin / side chosen on EARLIER test races of the same season (round-12 grid; default for the first 3; stand aside if all negative).
       Sizing: flat $10; fractional Kelly k * f*, f* = (q - c) / (1 - c), q = model prob of the side, c = all-in cost, on a $100 race budget
       (k = .1 / .25 / .5), never above $100.
Exp 3  time x price: every leader YES entry (first row per race x cell, next-minute ask, fee) on all 38 dry races: mean net return per $1 staked,
       volatility, Sharpe (mean / sd per entry), hit rate, max drawdown of the chronological cumulative return, and the same for NO."""
from rp import *
import itertools
Z = load_pkl(REV / 'round12' / 'cache' / 'in12x.pkl'); ROWS = Z['ROWS']; SEASONS = Z['SEASONS']; W = Z['W']
P = load_pkl(REV / 'round10' / 'cache' / 'data10.pkl')['P']
GRID = dict(delta=[.03, .05, .08], fmin=[0., .5, .75], side=['YES', 'BOTH']); DEFAULT = dict(delta=.05, fmin=.5, side='YES')
GATES = ['none', 'late', 'agree_R', 'agree_MC', 'agree_RMC', 'agree_all', 'strict_RMC']
SIZES = {'flat $10': None, 'Kelly x0.10': .1, 'Kelly x0.25': .25, 'Kelly x0.50': .5}


def quote(c, o, side, slip=0.):
    d = P[c]; j, k = o['j'], o['k']
    if side == 'YES':
        a, a1 = d['ask'][k, j], d['ask'][k + 1, j]
        if not (np.isfinite(a) and np.isfinite(a1) and .01 <= a <= .99): return None
        a1 = a1 + slip; return (a, a1) if .01 <= a1 <= .99 else None
    b, b1 = d['bid'][k, j], d['bid'][k + 1, j]
    if not (np.isfinite(b) and np.isfinite(b1)): return None
    n0, n1 = 1 - b, 1 - b1 + slip
    return (n0, n1) if .01 <= n0 <= .99 and .01 <= n1 <= .99 else None


def bets(c, gate, prm, size=None, slip=0.):
    out = []; done = set(); fmin = max(prm['fmin'], .75) if gate == 'late' else prm['fmin']
    for o in ROWS[c]:
        if o['f'] < fmin: continue
        for side in (('YES', 'NO') if prm['side'] == 'BOTH' else ('YES',)):
            if (o['j'], side) in done: continue
            q = quote(c, o, side)
            if q is None: continue
            cost = q[0] + fee(q[0]); sd = lambda x: x if side == 'YES' else 1 - x; pr = sd(o['P_RC0']); edge = pr - cost
            if edge <= prm['delta']: continue
            comps = {'agree_R': ['P_R'], 'agree_MC': ['P_MC'], 'agree_RMC': ['P_R', 'P_MC'], 'agree_all': ['P_R', 'P_MC', 'P_S_ph'], 'strict_RMC': ['P_R', 'P_MC']}.get(gate, [])
            thr = cost + (prm['delta'] if gate == 'strict_RMC' else 0.)
            if not all(sd(o[k]) > thr for k in comps): continue
            q = quote(c, o, side, slip)
            if q is None: continue
            fill = q[1]; allin = fill + fee(fill); win = o['y'] if side == 'YES' else 1 - o['y']
            stake = 10. if size is None else min(100., size * max((pr - allin) / (1 - allin), 0.) * 100.)
            if stake <= 0: continue
            done.add((o['j'], side)); out.append(dict(race=c, side=side, f=o['f'], price=o['p'], fill=fill, win=win, stake=stake, pnl=stake * (win - allin) / allin))
    return out


def choose(gate, races, t):
    prev = races[W:t]
    if len(prev) < 3: return DEFAULT
    best = None
    for v in itertools.product(*GRID.values()):
        pm = dict(zip(GRID, v)); tot = sum(b['pnl'] for x in prev for b in bets(x, gate, pm))
        if best is None or tot > best[0] + 1e-9: best = (tot, pm)
    return best[1] if best[0] > 0 else None


def summary(per, B_):
    per = np.asarray(per); cum = np.cumsum(per); sd = per.std(ddof=1)
    st = sum(b['stake'] for b in B_)
    return dict(pnl_per_race=boot(per), total=float(per.sum()), n=len(B_), wins=int(sum(b['win'] for b in B_)), staked=float(st), roi=float(per.sum() / st) if st else None,
                sd_race=float(sd), sharpe_race=float(per.mean() / sd) if sd > 0 else None, max_dd=float((np.maximum.accumulate(np.r_[0, cum]) - np.r_[0, cum]).max()),
                races_traded=int(sum(1 for c in set(b['race'] for b in B_))), per_race=per.tolist())


def exp2():
    res = {}
    races_all = SEASONS['2025'][W:] + SEASONS['2026'][W:]
    for gate in GATES:
        CH = {}
        for s, races in SEASONS.items():
            for t in range(W, len(races)): CH[races[t]] = choose(gate, races, t)
        res[gate] = {}
        for sz, k in SIZES.items():
            for slip in (0., .02):
                B_ = [b for c in races_all if CH[c] is not None for b in bets(c, gate, CH[c], k, slip)]
                per = [sum(b['pnl'] for b in B_ if b['race'] == c) for c in races_all]
                res[gate][f'{sz}|slip{int(slip * 100)}'] = summary(per, B_)
        res[gate]['stand_aside'] = sum(v is None for v in CH.values())
    fam = multi({g: np.array(res[g]['flat $10|slip0']['per_race']) for g in GATES})
    for g in GATES: res[g]['holm'] = fam[g]['p_holm']
    return res


FB = [0, .25, .5, .75, 1.0001]; FBN = ['0-25%', '25-50%', '50-75%', '75-100%']
PB = [0, .3, .5, .7, .85, 1.0001]; PBN = ['<30c', '30-50c', '50-70c', '70-85c', '>=85c']


def exp3():
    out = {}
    order = sorted(SEASONS['2025'] + SEASONS['2026'], key=lambda c: P[c]['T0'])
    for side in ('YES', 'NO'):
        T = {}
        for c in order:
            seen = set()
            for o in ROWS[c]:
                ce = (int(np.clip(np.digitize(o['f'], FB) - 1, 0, 3)), int(np.clip(np.digitize(o['p'], PB) - 1, 0, 4)))
                if ce in seen: continue
                q = quote(c, o, side)
                if q is None: continue
                seen.add(ce); allin = q[1] + fee(q[1]); win = o['y'] if side == 'YES' else 1 - o['y']
                T.setdefault(ce, []).append(dict(race=c, r=(win - allin) / allin, win=win))
        cells = {}
        for (a, b), v in T.items():
            r = np.array([z['r'] for z in v]); cum = np.cumsum(r); sd = r.std(ddof=1) if len(r) > 1 else np.nan
            cells[f'{FBN[a]}|{PBN[b]}'] = dict(n=len(r), mean=float(r.mean()), sd=float(sd), sharpe=float(r.mean() / sd) if sd and sd > 0 else None, hit=float(np.mean([z['win'] for z in v])),
                                              max_dd=float((np.maximum.accumulate(np.r_[0, cum]) - np.r_[0, cum]).max()), boot=boot([np.mean([z['r'] for z in v if z['race'] == cc]) for cc in sorted({z['race'] for z in v})], b=2000))
        out[side] = cells
    return out


def main():
    r2 = exp2(); r3 = exp3(); jdump(dict(gates=r2, time_price=r3, FBN=FBN, PBN=PBN), HERE / 'gates.json'); (CACHE / 'gates.pkl').write_bytes(pickle.dumps(dict(gates=r2, time_price=r3)))
    for g in GATES:
        for k, v in r2[g].items():
            if not isinstance(v, dict): continue
            print(f'{g:11s} {k:22s} $/race {fmt(v["pnl_per_race"], 2)} n {v["n"]:3d} wins {v["wins"]:3d} roi {v["roi"] if v["roi"] is None else round(v["roi"], 3)} sd {v["sd_race"]:.2f} sharpe {v["sharpe_race"] if v["sharpe_race"] is None else round(v["sharpe_race"], 3)} dd {v["max_dd"]:.1f}')
        print('   stand aside', r2[g]['stand_aside'], 'holm', round(r2[g]['holm'], 3))
    for side in ('YES', 'NO'):
        for k, v in sorted(r3[side].items()): print(side, k, v['n'], f'mean {v["mean"]:+.3f} sd {v["sd"]:.3f} sharpe {v["sharpe"]} hit {v["hit"]:.2f} dd {v["max_dd"]:.2f}', fmt(v['boot']))


if __name__ == '__main__': main()
