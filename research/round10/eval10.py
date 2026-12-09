"""Round 10 evaluation: scores of the two survival models and their fusion (designs A, B, C), disagreement heatmap, decision layer."""
from r10 import *
import itertools
M = load_pkl(CACHE / 'model10.pkl'); DAT = load_pkl(CACHE / 'data10.pkl'); P = DAT['P']; S26 = DAT['S26']; S25 = DAT['S25']
KEYS = ['p', 'Pr', 'Pm', 'Pf', 'Pf0', 'Prc']
NAME = dict(p='market (additive de-vig)', Pr='race-data hazard', Pm='market-implied hazard', Pf='fused (race + market hazard)', Pf0='fused (race + raw market)', Prc='recalibration (round 8/9)')
LB = [0, .10, .25, .50, .75, .90, 1.0001]; LBN = ['0-10%', '10-25%', '25-50%', '50-75%', '75-90%', '90-100%']
PB = [0, .30, .50, .70, .85, .95, 1.0001]; PBN = ['<30c', '30-50c', '50-70c', '70-85c', '85-95c', '>=95c']


def bll(p, y): p = np.clip(p, 1e-4, 1 - 1e-4); return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def test_rows(design):
    if design in ('A', 'B'): return M[design][0]['test']
    return {c: M['C'][c][0]['test'][c] for c in S26}


def train_rows(design, c=None):
    if design in ('A', 'B'): return M[design][0]['train']
    return M['C'][c][0]['train']


def scores(R):
    cs = list(R); o = dict(n_races=len(cs), n_rows=int(sum(len(R[c]) for c in cs)))
    per = {k: dict(ll=[np.mean(bll(np.array([x[k] for x in R[c]]), np.array([x['y'] for x in R[c]]))) for c in cs],
                   br=[np.mean((np.array([x[k] for x in R[c]]) - np.array([x['y'] for x in R[c]])) ** 2) for c in cs]) for k in KEYS}
    o['ll'] = {k: boot(per[k]['ll']) for k in KEYS}; o['brier'] = {k: boot(per[k]['br']) for k in KEYS}
    o['ll_vs_mkt'] = multi({k: np.array(per[k]['ll']) - np.array(per['p']['ll']) for k in KEYS[1:]})
    o['brier_vs_mkt'] = multi({k: np.array(per[k]['br']) - np.array(per['p']['br']) for k in KEYS[1:]})
    o['by_phase'] = {}
    for i in range(len(LB) - 1):
        def pp(c, k):
            v = [(x[k], x['y']) for x in R[c] if LB[i] <= x['f'] < LB[i + 1]]
            return np.mean(bll(np.array([a for a, _ in v]), np.array([b for _, b in v]))) if v else np.nan
        o['by_phase'][LBN[i]] = {k: boot([pp(c, k) - pp(c, 'p') for c in cs]) for k in ('Pr', 'Pm', 'Pf', 'Prc')}
    return o


# ================================================================ heatmap
def heat(R):
    rows = [x for c in R for x in R[c]]; H = {}
    for i in range(6):
        for j in range(6):
            S = [x for x in rows if LB[i] <= x['f'] < LB[i + 1] and PB[j] <= x['p'] < PB[j + 1]]
            if not S: continue
            p = np.array([x['p'] for x in S]); pr = np.array([x['Pr'] for x in S]); pf = np.array([x['Pf'] for x in S]); y = np.array([x['y'] for x in S])
            H[(i, j)] = dict(n=len(S), races=len({x['code'] for x in S}), price=float(p.mean()), win=float(y.mean()), race=float(pr.mean()), fused=float(pf.mean()),
                             dis=float((pr - p).mean()), absdis=float(np.abs(pr - p).mean()), y_minus_p=float((y - p).mean()), y_minus_race=float((y - pr).mean()),
                             brier_gain_race=float(((p - y) ** 2 - (pr - y) ** 2).mean()), brier_gain_fused=float(((p - y) ** 2 - (pf - y) ** 2).mean()))
    return H


# ================================================================ decision layer
GRID = dict(delta=[.02, .04, .06, .08], fmin=[0., .25, .5, .75], side=['YES', 'NO', 'BOTH'], gate=['none', 'agree'])


def bets(R, key, prm, slip=0., stake=10.):
    """leader contract only. Decision on the first minute of a lap (quotes at that minute), fill at the next minute (+slip), Kalshi fee, held to
    settlement. At most one bet per (race, driver, side)."""
    out = []
    for c, rows in R.items():
        d = P[c]; done = set()
        for x in rows:
            if x['f'] < prm['fmin']: continue
            j, k = x['j'], x['k']; q = x[key]; y = x['y']
            for side in (('YES', 'NO') if prm['side'] == 'BOTH' else (prm['side'],)):
                if (j, side) in done: continue
                if side == 'YES':
                    a, a1 = d['ask'][k, j], d['ask'][k + 1, j]
                    if not (np.isfinite(a) and np.isfinite(a1) and .01 <= a <= .99): continue
                    edge = q - a - fee(a)
                    if prm['gate'] == 'agree' and not (x['Pr'] > a + fee(a) and x['Pm'] > a + fee(a)): continue
                    if edge <= prm['delta']: continue
                    a1 = a1 + slip
                    if not (.01 <= a1 <= .99): continue
                    pl = stake * (y - a1 - fee(a1)) / (a1 + fee(a1)); out.append(dict(race=c, side=side, f=x['f'], n=x['n'], driver=d['AC'][j], price=float(x['p']), q=q, fill=float(a1), win=y, pnl=pl))
                else:
                    b, b1 = d['bid'][k, j], d['bid'][k + 1, j]
                    if not (np.isfinite(b) and np.isfinite(b1)): continue
                    n0 = 1 - b; n1 = 1 - b1 + slip
                    if not (.01 <= n0 <= .99): continue
                    edge = (1 - q) - n0 - fee(n0)
                    if prm['gate'] == 'agree' and not ((1 - x['Pr']) > n0 + fee(n0) and (1 - x['Pm']) > n0 + fee(n0)): continue
                    if edge <= prm['delta'] or not (.01 <= n1 <= .99): continue
                    pl = stake * ((1 - y) - n1 - fee(n1)) / (n1 + fee(n1)); out.append(dict(race=c, side=side, f=x['f'], n=x['n'], driver=d['AC'][j], price=float(x['p']), q=q, fill=float(n1), win=1 - y, pnl=pl))
                done.add((j, side))
    return out


def select(R, key):
    best = None
    for v in itertools.product(*GRID.values()):
        prm = dict(zip(GRID, v)); B_ = bets(R, key, prm); tot = sum(b['pnl'] for b in B_)
        if len(B_) < 5: continue
        if best is None or tot > best[0] + 1e-9 or (abs(tot - best[0]) < 1e-9 and len(B_) < best[1]): best = (tot, len(B_), prm)
    if best is None or best[0] <= 0: return dict(prm=None, train_pnl=best[0] if best else None, train_bets=best[1] if best else 0)
    return dict(prm=best[2], train_pnl=best[0], train_bets=best[1])


def summarize(B_, races):
    per = [sum(b['pnl'] for b in B_ if b['race'] == c) for c in races]; st = sum(10. for _ in B_)
    return dict(n=len(B_), wins=int(sum(b['win'] for b in B_)), yes=sum(b['side'] == 'YES' for b in B_), no=sum(b['side'] == 'NO' for b in B_),
                pnl_total=float(sum(per)), pnl_per_race=boot(per), pnl_per_1=float(sum(per) / st) if st else None,
                worst=float(min([b['pnl'] for b in B_], default=0)), races_with_bets=sum(1 for c in races if any(b['race'] == c for b in B_)))


def decision(design):
    out = {}
    for key in ('Pf', 'Prc', 'Pm', 'Pr'):
        if design in ('A', 'B'):
            sel = select(train_rows(design), key); R = test_rows(design); races = list(R)
            o = dict(selected=sel)
            for slip in (0., .01, .02):
                B_ = bets(R, key, sel['prm'], slip) if sel['prm'] else []; o[f'slip{int(slip * 100)}'] = summarize(B_, races)
                if slip == 0: o['bets'] = B_
        else:   # C: re-select before every 2026 race on 2025 + earlier 2026 races
            sels = {}; Bs = {0.: [], .01: [], .02: []}
            for c in S26:
                s = select(train_rows('C', c), key); sels[c] = s
                for slip in Bs:
                    if s['prm']: Bs[slip] += bets({c: test_rows('C')[c]}, key, s['prm'], slip)
            o = dict(selected=sels, bets=Bs[0.])
            for slip, B_ in Bs.items(): o[f'slip{int(slip * 100)}'] = summarize(B_, S26)
        out[key] = o
    fam = {k: v['slip0']['pnl_per_race'] for k, v in out.items() if v['slip0']['pnl_per_race'].get('lo') is not None}
    if fam:
        X = {k: [sum(b['pnl'] for b in out[k]['bets'] if b['race'] == c) for c in (list(test_rows(design)))] for k in fam}
        mm = multi(X)
        for k in fam: out[k]['holm_p'] = mm[k]['p_holm']; out[k]['verdict'] = mm[k]['verdict']
    return out


def fixed_rules(design):
    """descriptive: P&L by heatmap cell of a fixed rule (fused model, delta .04, both sides) on the test rows -- exploratory, not selected"""
    R = test_rows(design); B_ = bets(R, 'Pf', dict(delta=.04, fmin=0., side='BOTH', gate='none')); T = {}
    for b in B_:
        i = int(np.clip(np.digitize(b['f'], LB) - 1, 0, 5)); j = int(np.clip(np.digitize(b['price'], PB) - 1, 0, 5)); T.setdefault(f'{LBN[i]}|{PBN[j]}|{b["side"]}', []).append(b['pnl'])
    return {k: dict(n=len(v), pnl=float(sum(v)), mean=float(np.mean(v))) for k, v in T.items()}


def main():
    res = dict(coef={d: M[d][1] for d in ('A', 'B')}, coef_C_last=M['C'][S26[-1]][1])
    res['scores'] = {d: scores(test_rows(d)) for d in ('A', 'B', 'C')}
    res['scores_train'] = {d: scores(train_rows(d)) for d in ('A', 'B')}
    for d in ('A', 'B', 'C'):
        s = res['scores'][d]; print(f'== scores design {d}: races {s["n_races"]} rows {s["n_rows"]}')
        for k in KEYS: print(f'   {k:4s} ll {fmtu(s["ll"][k], 4)} brier {fmtu(s["brier"][k], 4)}' + ('' if k == 'p' else f'  -mkt {fmt(s["ll_vs_mkt"][k], 4)} holm {s["ll_vs_mkt"][k]["p_holm"]:.3f} {s["ll_vs_mkt"][k]["verdict"]}'))
        for ph, v in s['by_phase'].items(): print('     ', ph, {k: fmt(x, 3) for k, x in v.items()})
    # ablations on design A/B test rows
    res['ablation'] = {}
    for d in ('A', 'B'):
        R = test_rows(d); cs = list(R)
        def L_(c, k): return np.mean(bll(np.array([x[k] for x in R[c]]), np.array([x['y'] for x in R[c]])))
        res['ablation'][d] = {k: boot([L_(c, k) - L_(c, 'Pr') for c in cs]) for k in ('Pr_nostr', 'Pr_notrack')}
        print('ablation', d, {k: fmt(v, 4) for k, v in res['ablation'][d].items()})
    # heatmap on pooled out-of-sample rows: 2025 (design A) + 2026 rolling (design C)
    RA = test_rows('A'); RC = test_rows('C'); pooled = dict(RA); pooled.update(RC)
    res['heat'] = {'pooled': {f'{LBN[i]}|{PBN[j]}': v for (i, j), v in heat(pooled).items()}, '2025': {f'{LBN[i]}|{PBN[j]}': v for (i, j), v in heat(RA).items()},
                   '2026': {f'{LBN[i]}|{PBN[j]}': v for (i, j), v in heat(RC).items()}}
    print('== heat (pooled) cells with |dis| >= .10:')
    for k, v in sorted(res['heat']['pooled'].items(), key=lambda z: -z[1]['absdis']):
        if v['absdis'] >= .10 and v['n'] >= 20: print('  ', k, {a: round(b, 3) if isinstance(b, float) else b for a, b in v.items()})
    # decision layer
    res['decision'] = {}
    for d in ('A', 'B', 'C'):
        o = decision(d); res['decision'][d] = o; print('== decision design', d)
        for k, v in o.items():
            sel = v['selected'] if d != 'C' else {c: s['prm'] for c, s in v['selected'].items()}
            print(f'   {k:4s} sel {sel if d != "C" else "(per race)"}')
            for s in ('slip0', 'slip1', 'slip2'):
                z = v[s]; print(f'        {s} bets {z["n"]} wins {z["wins"]} yes/no {z["yes"]}/{z["no"]} $/race {fmt(z["pnl_per_race"], 2)} per$1 {z["pnl_per_1"]} worst {z["worst"]:.2f}', v.get('verdict', ''), v.get('holm_p', ''))
    res['decision_C_choices'] = {k: {c: s['prm'] for c, s in res['decision']['C'][k]['selected'].items()} for k in res['decision']['C']}
    res['fixed_rule_cells'] = {d: fixed_rules(d) for d in ('A', 'C')}
    (CACHE / 'eval10.pkl').write_bytes(pickle.dumps(res))
    jdump({k: v for k, v in res.items()}, HERE / 'results.json')


if __name__ == '__main__': main()
