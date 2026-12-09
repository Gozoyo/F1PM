"""Round 11 evaluation (within-season, chronological): forecast scores, price-change-rate ablation, F1-market diagnostics,
net-edge heatmap, and the decision model (rules, parameters chosen only on earlier races of the same season)."""
from r11 import *
import itertools
Z = load_pkl(CACHE / 'in11.pkl'); ROWS = Z['ROWS']; SEASONS = Z['SEASONS']; W = Z['W']
DAT = load_pkl(REV / 'round10' / 'cache' / 'data10.pkl'); P = DAT['P']
KEYS = ['p', 'Pr', 'P_MH', 'P_MHr', 'P_F', 'P_Fr', 'P_RC', 'P_RC0']
FB = [0, .25, .5, .75, 1.0001]; FBN = ['0-25%', '25-50%', '50-75%', '75-100%']
PB = [0, .3, .5, .7, .85, 1.0001]; PBN = ['<30c', '30-50c', '50-70c', '70-85c', '>=85c']


def bll(p, y): p = np.clip(p, 1e-4, 1 - 1e-4); return -(y * np.log(p) + (1 - y) * np.log(1 - p))
def per_race(races, k): return np.array([np.mean(bll(np.array([o[k] for o in ROWS[c]]), np.array([o['y'] for o in ROWS[c]]))) for c in races])
def TEST(s): return SEASONS[s][W:]
def cell(f, p): return int(np.clip(np.digitize(f, FB) - 1, 0, 3)), int(np.clip(np.digitize(p, PB) - 1, 0, 4))


# ================================================================ forecast scores
def scores():
    out = {}
    for s in ('2025', '2026', 'pooled'):
        races = TEST('2025') + TEST('2026') if s == 'pooled' else TEST(s); keys = KEYS + (['Pmc', 'P_F3'] if s == '2026' else [])
        per = {k: per_race(races, k) for k in keys}
        o = dict(n=len(races), ll={k: boot(v) for k, v in per.items()}, vs_mkt=multi({k: per[k] - per['p'] for k in keys[1:]}),
                 ablation=dict(MH_rate=boot(per['P_MHr'] - per['P_MH']), F_rate=boot(per['P_Fr'] - per['P_F']), RC_lags=boot(per['P_RC'] - per['P_RC0'])),
                 per_race={c: {k: float(per[k][i]) for k in keys} for i, c in enumerate(races)})
        o['by_phase'] = {}
        for i in range(4):
            def pp(c, k):
                v = [(x[k], x['y']) for x in ROWS[c] if FB[i] <= x['f'] < FB[i + 1]]
                return float(np.mean(bll(np.array([a for a, _ in v]), np.array([b for _, b in v])))) if v else np.nan
            o['by_phase'][FBN[i]] = {k: boot([pp(c, k) - pp(c, 'p') for c in races]) for k in ('Pr', 'P_MH', 'P_F', 'P_RC')}
        out[s] = o
    return out


# ================================================================ why the price-change rate carries no information in F1
def diagnostics():
    races = SEASONS['2025'] + SEASONS['2026']; ev_abs = 0.; all_abs = 0.; n_ev = 0; n_all = 0; pairs = []; reg = []
    for c in races:
        R = ROWS[c]; rr = {o['n']: o for o in R}
        for o in R:
            q = rr.get(o['n'] - 1)
            if q is None or q['j'] != o['j']: continue
            d = math.log(o['p'] / (1 - o['p'])) - math.log(q['p'] / (1 - q['p'])); row = o['row']
            event = row['pitL'] or row['pit2'] or row['stat'] != 'GREEN' or q['stat'] != 'GREEN'
            all_abs += abs(d); n_all += 1
            if event: ev_abs += abs(d); n_ev += 1
            q2 = rr.get(o['n'] - 2)
            if q2 is not None and q2['j'] == o['j']:
                d0 = math.log(q['p'] / (1 - q['p'])) - math.log(q2['p'] / (1 - q2['p'])); pairs.append((c, d0, d, bool(event)))
        for o in R:
            q = rr.get(o['n'] - 3)
            if q is None or q['j'] != o['j']: continue
            reg.append((c, math.log(o['p'] / (1 - o['p'])), math.log(o['p'] / (1 - o['p'])) - math.log(q['p'] / (1 - q['p'])), o['f'], o['y']))
    pairs = np.array([(a, b) for _, a, b, _ in pairs]); ac = float(np.corrcoef(pairs[:, 0], pairs[:, 1])[0, 1])
    # race-bootstrap CI of the lag-1 autocorrelation and of the Δ3 coefficient in y ~ logit p + f + Δ3
    rc = sorted(set(x[0] for x in reg)); rng = np.random.default_rng(SEED)
    def coef(rows):
        X = np.array([[1, a, b * 0 + f, b] for _, a, b, f, _ in rows]); y = np.array([r[-1] for r in rows], float); bb = np.zeros(4)
        for _ in range(40):
            p = 1 / (1 + np.exp(-X @ bb)); g = X.T @ (p - y) + 1e-3 * bb; Hh = (X * (p * (1 - p))[:, None]).T @ X + 1e-3 * np.eye(4); bb -= np.linalg.solve(Hh, g)
        return bb
    by = {c: [r for r in reg if r[0] == c] for c in rc}; b0 = coef(reg); bs = []
    for _ in range(500):
        s = rng.integers(0, len(rc), len(rc)); bs.append(coef([r for i in s for r in by[rc[i]]]))
    bs = np.array(bs)
    return dict(share_laps_event=n_ev / n_all, share_abs_move_event=ev_abs / all_abs, mean_abs_move_event=ev_abs / max(n_ev, 1), mean_abs_move_green=(all_abs - ev_abs) / max(n_all - n_ev, 1),
                lag1_autocorr=ac, n_pairs=len(pairs), d3_coef=dict(mean=float(b0[3]), lo=float(np.quantile(bs[:, 3], .025)), hi=float(np.quantile(bs[:, 3], .975))),
                level_coef=dict(mean=float(b0[1]), lo=float(np.quantile(bs[:, 1], .025)), hi=float(np.quantile(bs[:, 1], .975))), n_reg=len(reg))


# ================================================================ entries / bets on the leader contract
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


def cell_entries(races):
    """one entry per (race, cell, side) at the first lap row of the cell: realised net edge per $1 contract = win - fill - fee"""
    E = []
    for c in races:
        seen = set()
        for o in ROWS[c]:
            ce = cell(o['f'], o['p'])
            for side in ('YES', 'NO'):
                if (ce, side) in seen: continue
                q = quote(c, o, side)
                if q is None: continue
                seen.add((ce, side)); win = o['y'] if side == 'YES' else 1 - o['y']
                E.append(dict(race=c, cell=ce, side=side, net=win - q[1] - fee(q[1]), price=o['p'], fill=q[1], win=win))
    return E


def cell_post(hist, k0=10.):
    T = {}
    for e in hist: T.setdefault((e['cell'], e['side']), []).append(e['net'])
    return {k: (sum(v) / (len(v) + k0), len(v)) for k, v in T.items()}


GRID = dict(delta=[.03, .05, .08], fmin=[0., .5, .75], side=['YES', 'BOTH'])
DEFAULT = dict(delta=.05, fmin=.5, side='YES')
RULES = ['RC', 'MH', 'F', 'F+agree', 'Cell', 'RC+Cell']
SRC = {'RC': 'P_RC', 'MH': 'P_MH', 'F': 'P_F', 'F+agree': 'P_F', 'RC+Cell': 'P_RC'}


def race_bets(c, rule, prm, post, slip=0.):
    out = []; done = set()
    for o in ROWS[c]:
        sides = ('YES', 'NO') if (rule == 'Cell' or prm['side'] == 'BOTH') else ('YES',)
        if rule != 'Cell' and o['f'] < prm['fmin']: continue
        for side in sides:
            if (o['j'], side) in done: continue
            q = quote(c, o, side)
            if q is None: continue
            cost = q[0] + fee(q[0]); cp = post.get((cell(o['f'], o['p']), side), (0., 0))[0] if post is not None else 0.
            if rule == 'Cell':
                if cp <= .02: continue
            else:
                pr = o[SRC[rule]]; edge = (pr if side == 'YES' else 1 - pr) - cost
                if edge <= prm['delta']: continue
                if rule == 'F+agree':
                    a, b = (o['Pr'], o['P_MH']) if side == 'YES' else (1 - o['Pr'], 1 - o['P_MH'])
                    if not (a > cost and b > cost): continue
                if rule == 'RC+Cell' and cp <= 0: continue
            q = quote(c, o, side, slip)
            if q is None: continue
            pl, win = payoff(o, side, q[1]); done.add((o['j'], side))
            out.append(dict(race=c, rule=rule, side=side, f=o['f'], n=o['n'], price=o['p'], fill=q[1], win=win, pnl=pl, prob=o.get(SRC.get(rule, 'p'), o['p'])))
    return out


def decision():
    res = {}; ALLB = {r: {0.: [], .01: [], .02: []} for r in RULES}; CHO = {r: {} for r in RULES}
    for s, races in SEASONS.items():
        for t in range(W, len(races)):
            c = races[t]; post = cell_post(cell_entries(races[:t]))
            prev_tests = races[W:t]
            for rule in RULES:
                prm = DEFAULT
                if rule != 'Cell' and len(prev_tests) >= 3:
                    best = None
                    for v in itertools.product(*GRID.values()):
                        pm = dict(zip(GRID, v))
                        tot = 0.; nb = 0
                        for x in prev_tests:
                            px = cell_post(cell_entries(races[:races.index(x)])) if 'Cell' in rule else None
                            B_ = race_bets(x, rule, pm, px); tot += sum(b['pnl'] for b in B_); nb += len(B_)
                        if best is None or tot > best[0] + 1e-9: best = (tot, nb, pm)
                    prm = best[2] if best[0] > 0 else None          # stand aside if nothing was profitable on earlier races
                CHO[rule][c] = prm
                if prm is None and rule != 'Cell': continue
                for slip in ALLB[rule]: ALLB[rule][slip] += race_bets(c, rule, prm or DEFAULT, post if 'Cell' in rule else None, slip)
    for rule in RULES:
        o = {}
        for scope in ('2025', '2026', 'pooled'):
            races = TEST('2025') + TEST('2026') if scope == 'pooled' else TEST(scope); o[scope] = {}
            for slip, B_ in ALLB[rule].items():
                per = np.array([sum(b['pnl'] for b in B_ if b['race'] == c) for c in races]); n = sum(1 for b in B_ if b['race'] in races)
                h = len(races) // 2
                o[scope][f'slip{int(slip * 100)}'] = dict(n=n, wins=int(sum(b['win'] for b in B_ if b['race'] in races)), yes=sum(1 for b in B_ if b['race'] in races and b['side'] == 'YES'),
                                                          pnl_per_race=boot(per), total=float(per.sum()), per_1=float(per.sum() / (10 * n)) if n else None,
                                                          first_half=float(per[:h].sum()), second_half=float(per[h:].sum()), worst=float(min([b['pnl'] for b in B_ if b['race'] in races], default=0.)),
                                                          races_traded=int((np.array([any(b['race'] == c for b in B_) for c in races])).sum()), per_race=per.tolist())
        o['bets'] = ALLB[rule][0.]; res[rule] = o
    races = TEST('2025') + TEST('2026')
    fam = multi({r: np.array(res[r]['pooled']['slip0']['per_race']) for r in RULES})
    for r in RULES: res[r]['pooled_holm'] = fam[r]['p_holm']; res[r]['pooled_verdict'] = fam[r]['verdict']
    res['_choices'] = CHO
    return res


def heat_net():
    """realised net edge per (phase x leader price) cell, YES and NO side, per season; plus mean model edge (P_RC - cost) for comparison"""
    out = {}
    for s, races in list(SEASONS.items()) + [('pooled', SEASONS['2025'] + SEASONS['2026'])]:
        E = cell_entries(races); T = {}
        for e in E: T.setdefault((e['cell'], e['side']), []).append(e)
        out[s] = {f'{FBN[k[0][0]]}|{PBN[k[0][1]]}|{k[1]}': dict(n=len(v), races=len({e['race'] for e in v}), net=float(np.mean([e['net'] for e in v])),
                                                               net_boot=boot([np.mean([e['net'] for e in v if e['race'] == c]) for c in sorted({e['race'] for e in v})], b=2000),
                                                               win=float(np.mean([e['win'] for e in v])), fill=float(np.mean([e['fill'] for e in v]))) for k, v in T.items()}
    return out


def main():
    res = dict(scores=scores()); print('scores done', flush=True)
    for s, o in res['scores'].items():
        print(f'== {s} ({o["n"]} test races)')
        for k, v in o['vs_mkt'].items():
            if k.startswith('_'): continue
            print(f'   {k:6s} ll {fmtu(o["ll"][k], 4)}  -mkt {fmt(v, 4)} holm {v["p_holm"]:.3f} {v["verdict"]}')
        print('   ablation (with rate - without):', {k: fmt(v, 4) for k, v in o['ablation'].items()})
        for ph, v in o['by_phase'].items(): print('     ', ph, {k: fmt(x, 3) for k, x in v.items()})
    res['diag'] = diagnostics(); print('diag', json.dumps(res['diag'], indent=0), flush=True)
    res['heat_net'] = heat_net(); print('heat done', flush=True)
    res['decision'] = decision()
    for r in RULES:
        print(f'== rule {r}: pooled Holm {res["decision"][r]["pooled_holm"]:.3f} {res["decision"][r]["pooled_verdict"]}')
        for scope in ('2025', '2026', 'pooled'):
            for sl in ('slip0', 'slip2'):
                z = res['decision'][r][scope][sl]
                print(f'   {scope} {sl}: bets {z["n"]} wins {z["wins"]} yes {z["yes"]} $/race {fmt(z["pnl_per_race"], 2)} total {z["total"]:.2f} per$1 {z["per_1"]} 1st/2nd half {z["first_half"]:.2f}/{z["second_half"]:.2f} worst {z["worst"]:.2f} traded {z["races_traded"]}')
    (CACHE / 'eval11.pkl').write_bytes(pickle.dumps(res)); jdump(res, HERE / 'results.json')


if __name__ == '__main__': main()
