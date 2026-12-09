"""Round 12 evaluation (within season, chronological, 28 test races = 15 in 2025 + 13 in 2026):
1 forecast scores of every component and fusion variant (leader binary log loss, per race, minus the raw market and minus the calibrated de-vig)
2 which model is best in which phase + the fitted phase weights (cumulative-hazard exponents) and their stability
3 full winner distribution (all contracts) log loss
4 price-change-rate ablation inside the new fusion
5 Decision Model 2 (in-race): rules on the leader contract, parameters chosen on earlier races of the same season; heatmaps"""
from r12 import *
import itertools
from in12 import full_dist
Z = load_pkl(CACHE / 'in12x.pkl'); ROWS = Z['ROWS']; SEASONS = Z['SEASONS']; W = Z['W']; COEF = Z['COEF']; KINDS = Z['KINDS']; PHN = Z['PHN']
import core12 as C
P = C.P
KEYS = ['P_M', 'P_RC0', 'P_RC', 'P_R', 'P_MC', 'P_MH_ph', 'P_S_ph', 'P_S_lin', 'P_S_ph_noMC', 'P_S_ph_noR', 'P_S_ph_raw', 'P_S_ph_rate', 'P_S_ph_sc', 'P_F11', 'P_PX5', 'P_PX2', 'P_PX20']
NAME = {'P_M': '原始市场(加法去抽水)', 'P_RC0': '校准去抽水(多合约 logistic)', 'P_RC': '校准去抽水+价格滞后(v11)', 'P_R': '赛事生存', 'P_MC': '蒙特卡洛', 'P_MH_ph': '市场生存(分阶段)',
        'P_S_ph': '四合一分阶段融合(主)', 'P_S_lin': '四合一线性随进度', 'P_S_ph_noMC': '融合去掉MC', 'P_S_ph_noR': '融合去掉赛事生存', 'P_S_ph_raw': '融合用原始价格',
        'P_S_ph_rate': '融合+价格变化率', 'P_S_ph_sc': '融合+安全车分开', 'P_F11': 'v11 融合', 'P_PX5': '分阶段专家(主)', 'P_PX2': '分阶段专家 eta2', 'P_PX20': '分阶段专家 eta20'}
FB = [0, .25, .5, .75, 1.0001]; FBN = ['0-25%', '25-50%', '50-75%', '75-100%']
PB = [0, .3, .5, .7, .85, 1.0001]; PBN = ['<30c', '30-50c', '50-70c', '70-85c', '>=85c']


def bll(p, y): p = np.clip(p, 1e-4, 1 - 1e-4); return -(y * np.log(p) + (1 - y) * np.log(1 - p))
def TEST(s): return SEASONS[s][W:]
def per_race(races, k, sel=lambda o: True):
    out = []
    for c in races:
        v = [bll(o[k], o['y']) for o in ROWS[c] if sel(o)]; out.append(np.mean(v) if v else np.nan)
    return np.array(out)


def scores():
    out = {}
    for scope in ('2025', '2026', 'pooled'):
        races = TEST('2025') + TEST('2026') if scope == 'pooled' else TEST(scope)
        L = {k: per_race(races, k) for k in KEYS}; o = dict(n=len(races), ll={k: boot(v) for k, v in L.items()})
        o['vs_mkt'] = multi({k: L[k] - L['P_M'] for k in KEYS if k != 'P_M'})
        o['vs_rc0'] = {k: boot(L[k] - L['P_RC0']) for k in KEYS if k != 'P_RC0'}
        o['by_phase'] = {}
        for i, nm in enumerate(PHN):
            sel = lambda z, i=i: z['ph'] == i; base = per_race(races, 'P_M', sel)
            o['by_phase'][nm] = {k: boot(per_race(races, k, sel) - base) for k in KEYS if k != 'P_M'}
            o['by_phase'][nm]['_n_rows'] = sum(1 for c in races for z in ROWS[c] if z['ph'] == i)
        o['rate_ablation'] = boot(L['P_S_ph_rate'] - L['P_S_ph'])
        o['rate_ablation_fixed_lam'] = {tag: boot(per_race(races, f'R_S_ph_rate_{tag}') - per_race(races, f'R_S_ph_{tag}')) for tag in ('same', 'l01', 'l1')}
        o['rate_ablation_recal'] = boot(L['P_RC'] - L['P_RC0'])
        o['per_race'] = {k: L[k].tolist() for k in ('P_M', 'P_RC0', 'P_S_ph', 'P_RC')}
        out[scope] = o
    return out


def weights():
    """S_ph coefficients by phase across the 28 test fits (each fitted on earlier same-season races): exponents of
    H = e^a * Hm^b * Hr^c * Hmc^d  (cumulative hazard), i.e. how much each survival view counts in that phase"""
    out = {}
    for s in ('2025', '2026'):
        A = np.array([COEF[c]['S_ph']['b'] for c in TEST(s)]); lam = [COEF[c]['S_ph']['lam'] for c in TEST(s)]; o = dict(lam=lam)
        for i, nm in enumerate(PHN):
            blk = A[:, 4 * i:4 * i + 4]
            o[nm] = {k: dict(mean=float(blk[:, j].mean()), min=float(blk[:, j].min()), max=float(blk[:, j].max()), last=float(blk[-1, j]))
                     for j, k in enumerate(['a', 'b_market', 'c_race', 'd_mc'])}
        out[s] = o
    return out


def full():
    """winner log loss over ALL contracts at every leader lap row (test races)"""
    out = {}
    for scope in ('2025', '2026', 'pooled'):
        races = TEST('2025') + TEST('2026') if scope == 'pooled' else TEST(scope); R = {}
        for c in races:
            for key, f in (('raw market', lambda o: o['pav'] / o['pav'].sum()), ('calibrated de-vig', lambda o: np.asarray(o['Q'])),
                           ('MC', lambda o: np.asarray(o['MCv'])), ('S_ph + market shares', lambda o: full_dist(o, o['P_S_ph'], 0.)),
                           ('S_ph + market/MC shares', lambda o: full_dist(o, o['P_S_ph'], .5))):
                R.setdefault(key, []).append(np.mean([-math.log(max(f(o)[o['w']] / f(o).sum(), 1e-4)) for o in ROWS[c]]))
        base = np.array(R['raw market']); out[scope] = {k: dict(ll=boot(np.array(v)), minus_raw=boot(np.array(v) - base)) for k, v in R.items()}
    return out


# ================================================================ Decision Model 2 (in-race, leader contract)
def cell(f, p): return int(np.clip(np.digitize(f, FB) - 1, 0, 3)), int(np.clip(np.digitize(p, PB) - 1, 0, 4))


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


def payoff(o, side, fill, stake=10.):
    win = o['y'] if side == 'YES' else 1 - o['y']; return stake * (win - fill - fee(fill)) / (fill + fee(fill)), win


GRID = dict(delta=[.03, .05, .08], fmin=[0., .5, .75], side=['YES', 'BOTH'])
DEFAULT = dict(delta=.05, fmin=.5, side='YES')
RULES = {'S_ph': 'P_S_ph', 'RC0': 'P_RC0', 'RC': 'P_RC', 'S_ph+agree': 'P_S_ph', 'PX': 'P_PX5', 'PX+agree': 'P_PX5', 'RC0+agree': 'P_RC0'}


def race_bets(c, rule, prm, slip=0., stake=10., extra=0.):
    out = []; done = set(); src = RULES[rule]
    for o in ROWS[c]:
        if o['f'] < prm['fmin']: continue
        for side in (('YES', 'NO') if prm['side'] == 'BOTH' else ('YES',)):
            if (o['j'], side) in done: continue
            q = quote(c, o, side)
            if q is None: continue
            cost = q[0] + fee(q[0]); pr = o[src] if side == 'YES' else 1 - o[src]; edge = pr - cost
            if edge <= prm['delta'] + extra: continue
            if rule.endswith('+agree'):   # every component must be on the same side of the price
                comps = [o['P_RC0'], o['P_R'], o['P_MC']]
                if not all((x if side == 'YES' else 1 - x) > cost for x in comps): continue
            q = quote(c, o, side, slip)
            if q is None: continue
            pl, win = payoff(o, side, q[1], stake); done.add((o['j'], side))
            out.append(dict(race=c, rule=rule, side=side, f=o['f'], n=o['n'], price=o['p'], fill=q[1], win=win, pnl=pl, prob=o[src], edge=edge))
    return out


def choose(rule, races, t):
    prev = races[W:t]
    if len(prev) < 3: return DEFAULT, 'default'
    best = None
    for v in itertools.product(*GRID.values()):
        pm = dict(zip(GRID, v)); tot = sum(b['pnl'] for x in prev for b in race_bets(x, rule, pm))
        if best is None or tot > best[0] + 1e-9: best = (tot, pm)
    return (best[1], 'chosen') if best[0] > 0 else (None, 'stand aside')


def decision(stake_fn=None, extra_fn=None):
    res = {}; ALLB = {r: {0.: [], .02: []} for r in RULES}; CHO = {r: {} for r in RULES}
    for s, races in SEASONS.items():
        for t in range(W, len(races)):
            c = races[t]; nprev = t - W
            for rule in RULES:
                prm, why = choose(rule, races, t); CHO[rule][c] = (prm, why)
                if prm is None: continue
                st = stake_fn(nprev) if stake_fn else 10.; ex = extra_fn(nprev) if extra_fn else 0.
                for slip in ALLB[rule]: ALLB[rule][slip] += race_bets(c, rule, prm, slip, st, ex)
    for rule in RULES:
        o = {}
        for scope in ('2025', '2026', 'pooled'):
            races = TEST('2025') + TEST('2026') if scope == 'pooled' else TEST(scope); o[scope] = {}
            for slip, B_ in ALLB[rule].items():
                per = np.array([sum(b['pnl'] for b in B_ if b['race'] == c) for c in races]); n = sum(1 for b in B_ if b['race'] in races); h = len(races) // 2
                cum = np.cumsum(per)
                o[scope][f'slip{int(slip * 100)}'] = dict(n=n, wins=int(sum(b['win'] for b in B_ if b['race'] in races)), pnl_per_race=boot(per), total=float(per.sum()),
                                                          first_half=float(per[:h].sum()), second_half=float(per[h:].sum()), max_drawdown=float((np.maximum.accumulate(np.r_[0, cum]) - np.r_[0, cum]).max()),
                                                          races_traded=int(sum(any(b['race'] == c for b in B_) for c in races)), per_race=per.tolist())
        o['bets'] = ALLB[rule][0.]; res[rule] = o
    fam = multi({r: np.array(res[r]['pooled']['slip0']['per_race']) for r in RULES})
    for r in RULES: res[r]['pooled_holm'] = fam[r]['p_holm']; res[r]['pooled_verdict'] = fam[r]['verdict']
    res['_choices'] = CHO; return res


def heat_disagree():
    """test races: every leader lap row with a YES quote. Realised net edge per $1 (win - next-minute ask - fee) by
    phase x model edge bucket (P_S_ph - ask - fee). One entry per (race, phase, bucket) = first row that falls there."""
    EB = [-1, -.10, -.05, -.02, .02, .05, .10, 1]; EBN = ['<-10', '-10..-5', '-5..-2', '-2..+2', '+2..+5', '+5..+10', '>+10']
    out = {}
    for key in ('P_S_ph', 'P_RC0', 'P_PX5'):
        T = {}
        for c in TEST('2025') + TEST('2026'):
            seen = set()
            for o in ROWS[c]:
                q = quote(c, o, 'YES')
                if q is None: continue
                e = o[key] - q[0] - fee(q[0]); ce = (o['ph'], int(np.digitize(e, EB) - 1))
                if ce in seen: continue
                seen.add(ce); T.setdefault(ce, []).append(dict(race=c, net=o['y'] - q[1] - fee(q[1]), win=o['y'], edge=e))
        out[key] = {f'{PHN[a]}|{EBN[b]}': dict(n=len(v), net=float(np.mean([z['net'] for z in v])), edge=float(np.mean([z['edge'] for z in v])),
                                              net_boot=boot([np.mean([z['net'] for z in v if z['race'] == c]) for c in sorted({z['race'] for z in v})], b=2000))
                    for (a, b), v in T.items()}
    return dict(cells=out, EBN=EBN)


def heat_net():
    """all 38 dry Kalshi races (descriptive): realised net edge per (progress x leader price) cell, YES and NO"""
    T = {}
    for c in SEASONS['2025'] + SEASONS['2026']:
        seen = set()
        for o in ROWS[c]:
            ce = cell(o['f'], o['p'])
            for side in ('YES', 'NO'):
                if (ce, side) in seen: continue
                q = quote(c, o, side)
                if q is None: continue
                seen.add((ce, side)); win = o['y'] if side == 'YES' else 1 - o['y']
                T.setdefault((ce, side), []).append(dict(race=c, net=win - q[1] - fee(q[1]), win=win))
    return {f'{FBN[k[0][0]]}|{PBN[k[0][1]]}|{k[1]}': dict(n=len(v), net=float(np.mean([e['net'] for e in v])),
                                                         net_boot=boot([np.mean([e['net'] for e in v if e['race'] == c]) for c in sorted({e['race'] for e in v})], b=2000))
            for k, v in T.items()}


def main():
    res = dict(scores=scores(), weights=weights(), full=full(), px_weights={c: w.tolist() for c, w in Z['PX_W'].items()}, EX=Z['EX'])
    for s, o in res['scores'].items():
        print(f'== {s} ({o["n"]} test races)')
        for k in KEYS:
            v = o['vs_mkt'].get(k); r = o['vs_rc0'].get(k)
            print(f'   {NAME[k]:22s} ll {fmtu(o["ll"][k], 4)}  -mkt {fmt(v, 4) if v else "":28s} {v["verdict"] if v else "":7s} -RC0 {fmt(r, 4) if r else ""}')
        for ph, v in o['by_phase'].items(): print('     ', ph, v['_n_rows'], {NAME[k][:8]: f'{x["mean"]:+.3f}' for k, x in v.items() if not k.startswith('_')})
        print('   rate ablation (S_ph + rate - S_ph):', fmt(o['rate_ablation'], 4), 'fixed lam', {k: fmt(v, 4) for k, v in o['rate_ablation_fixed_lam'].items()}, 'recal lags', fmt(o['rate_ablation_recal'], 4))
    for s, o in res['weights'].items():
        print('weights', s, 'lam', o['lam'])
        for ph in PHN: print('   ', ph, {k: f'{v["mean"]:+.2f} [{v["min"]:+.2f},{v["max"]:+.2f}]' for k, v in o[ph].items()})
    for s, o in res['full'].items(): print('full', s, {k: f'{v["ll"]["mean"]:.4f} ({fmt(v["minus_raw"], 4)})' for k, v in o.items()})
    res['decision'] = decision()
    for r in RULES:
        print(f'== rule {r}: Holm {res["decision"][r]["pooled_holm"]:.3f} {res["decision"][r]["pooled_verdict"]}')
        for scope in ('2025', '2026', 'pooled'):
            for sl in ('slip0', 'slip2'):
                z = res['decision'][r][scope][sl]
                print(f'   {scope} {sl}: bets {z["n"]} wins {z["wins"]} $/race {fmt(z["pnl_per_race"], 2)} total {z["total"]:.2f} halves {z["first_half"]:.2f}/{z["second_half"]:.2f} maxDD {z["max_drawdown"]:.2f} traded {z["races_traded"]}')
    res['heat_disagree'] = heat_disagree(); res['heat_net'] = heat_net()
    for k, v in sorted(res['heat_disagree']['cells']['P_S_ph'].items()): print('  hd', k, v['n'], f'{v["edge"]:+.3f}', fmt(v['net_boot']))
    (CACHE / 'eval12.pkl').write_bytes(pickle.dumps(res)); jdump({k: v for k, v in res.items()}, HERE / 'results12.json')


if __name__ == '__main__': main()
