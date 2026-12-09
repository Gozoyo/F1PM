"""A4: shrink de-vigged market (additive) toward empirical grid-slot win rates (past data only). Rolling evaluation. See PROTOCOL.md."""
from pcommon import *
LAMS = [0., .1, .2, .3, .4, .5]; BK = [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 9), (10, 99)]; BN = ['P1', 'P2', 'P3', 'P4', 'P5', 'P6-10', 'P11+']


def bucket(k): return next(j for j, (a, b) in enumerate(BK) if a <= k <= b)


def grid_prior(past, field):
    """past = [(winner slot index)], field = number of cars in the target race -> per-slot probability vector (len field)"""
    sizes = np.array([sum(1 for k in range(field) if bucket(k) == j) for j in range(len(BK))], float); share = sizes / field
    wins = np.zeros(len(BK))
    for s in past: wins[bucket(min(s, field - 1))] += 1
    rate = (wins + share) / (len(past) + 1); g = np.array([rate[bucket(k)] / sizes[bucket(k)] for k in range(field)]); return g / g.sum(), rate


def verdict(b):
    if b['n'] < 2 or b['lo'] is None: return 'none'
    if b['n'] >= 8 and (b['hi'] < 0 or b['lo'] > 0): return 'strong (rule better)' if b['hi'] < 0 else 'strong (market better)'
    if b['hi90'] < 0 or b['lo90'] > 0: return 'medium (rule better)' if b['hi90'] < 0 else 'medium (market better)'
    if abs(b['mean']) >= .02 and b['n'] >= 4 and ((b['nneg'] if b['mean'] < 0 else b['npos']) / b['n'] >= 2 / 3): return 'weak (rule better)' if b['mean'] < 0 else 'weak (market better)'
    return 'none'


def main():
    W, K, EV = load_all(); Q = Quotes(K); past = []; rows = []
    for w in W:
        o = quali_order(w); win = winner(w); ws = o.index(win) if win in o else len(o) - 1
        has = w['code'] in EV and 'KXF1RACE' in EV[w['code']] and w['year'] >= 2025
        if has:
            q = Q.at(EV[w['code']]['KXF1RACE'], w['T1'])
            mid = np.array([(q[a][0] + q[a][1]) / 2 if a in q and np.isfinite(q[a][0]) and np.isfinite(q[a][1]) and (q[a][0] + q[a][1]) > 0 else .0005 for a in o])
            ask = np.array([q[a][1] if a in q and np.isfinite(q[a][1]) and 0 < q[a][1] < 1 else np.nan for a in o])
            pa = add_devig(mid); g, rate = grid_prior(past, len(o))
            rows.append(dict(code=w['code'], year=w['year'], w=ws, pa=pa, g=g, ask=ask, rate=rate, npast=len(past)))
        past.append(ws)   # result enters history only after the race (W is sorted by start; rknown < next T1 asserted in data.py)
    # per race LL for each lambda (linear and log pool)
    for r in rows:
        for l in LAMS:
            p = (1 - l) * r['pa'] + l * r['g']; r[f'lin{l}'] = -np.log(p[r['w']])
            u = (1 - l) * np.log(r['pa']) + l * np.log(r['g']); pl_ = np.exp(u - u.max()); pl_ /= pl_.sum(); r[f'log{l}'] = -np.log(pl_[r['w']])
    # nested lambda: earlier races with Kalshi prices, >= 5 else 0
    for k, r in enumerate(rows):
        e = rows[:k]
        r['lam'] = 0. if len(e) < 5 else LAMS[int(np.argmin([np.mean([z[f'lin{l}'] for z in e]) for l in LAMS]))]
        r['nested'] = r[f'lin{r["lam"]}']; r['p_nested'] = (1 - r['lam']) * r['pa'] + r['lam'] * r['g']
        e2 = [z for z in e if z['year'] == r['year']]
        r['lam26only'] = 0. if len(e2) < 5 else LAMS[int(np.argmin([np.mean([z[f'lin{l}'] for z in e2]) for l in LAMS]))]
        r['nested26only'] = r[f'lin{r["lam26only"]}']
        # edge trades of the nested rule at T1 ask
        pn = r['p_nested']; a = r['ask']; ok = np.isfinite(a); edge = np.where(ok, pn - np.nan_to_num(a) - fee(np.nan_to_num(a)), -1); buy = edge > .03
        r['n_bets'] = int(buy.sum()); r['bet_pnl'] = float(sum((int(i == r['w']) - a[i] - fee(a[i])) for i in np.where(buy)[0])); r['bet_slots'] = [int(i) + 1 for i in np.where(buy)[0]]
    T = pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, np.ndarray)} for r in rows]); out = dict(n=len(T), n2025=int((T.year == 2025).sum()), n2026=int((T.year == 2026).sum()))
    tab = []
    for s, m in (('2026', T.year == 2026), ('2025', T.year == 2025), ('pooled', T.year > 0)):
        z = T[m]
        if not len(z): continue
        for c in [f'lin{l}' for l in LAMS[1:]] + [f'log{l}' for l in LAMS[1:]] + ['nested', 'nested26only']:
            b = boot((z[c] - z['lin0.0']).values); tab.append(dict(set=s, rule=c, n=b['n'], LL=float(z[c].mean()), LL_mkt=float(z['lin0.0'].mean()), d=b['mean'], lo=b['lo'], hi=b['hi'], lo90=b['lo90'], hi90=b['hi90'], wins=b['nneg'], verdict=verdict(b)))
        bb = boot(z.bet_pnl.values); tab.append(dict(set=s, rule='nested_bets_pnl_per_race', n=bb['n'], d=bb['mean'], lo=bb['lo'], hi=bb['hi'], wins=int(z.n_bets.sum())))
    TB = pd.DataFrame(tab); TB.to_csv(P / 'a4_table.csv', index=False); T.to_csv(P / 'a4_per_race.csv', index=False)
    out['table'] = TB.to_dict('records'); out['lam_choices'] = T[['code', 'lam', 'lam26only']].to_dict('records')
    # calibration by slot bucket, 2026: realised vs market vs grid prior vs nested rule
    cal = []
    for s, m in (('2026', T.year == 2026), ('2025', T.year == 2025)):
        rr = [r for r, k in zip(rows, m) if k]
        for j, nm in enumerate(BN):
            idx = lambda r: [k for k in range(len(r['pa'])) if bucket(k) == j]
            cal.append(dict(set=s, bucket=nm, real=np.mean([bucket(r['w']) == j for r in rr]), mkt_add=np.mean([r['pa'][idx(r)].sum() for r in rr]), grid=np.mean([r['g'][idx(r)].sum() for r in rr]), nested=np.mean([r['p_nested'][idx(r)].sum() for r in rr])))
    out['calibration'] = cal; out['grid_rates_last'] = dict(zip(BN, rows[-1]['rate'].tolist()))
    jdump(P / 'a4_results.json', out)
    pd.set_option('display.width', 250, 'display.max_columns', 30, 'display.max_rows', 200)
    print(TB.round(4).to_string()); print(pd.DataFrame(cal).round(3).to_string()); print(T[['code', 'npast', 'lam', 'lam26only', 'n_bets', 'bet_slots', 'bet_pnl']].to_string()); print(out['grid_rates_last'])
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    for s, c, dx in (('2026', '#2a6fdb', 0), ('2025', '#d9822b', .012)):
        z = TB[(TB.set == s) & TB.rule.str.startswith('lin')]
        if not len(z): continue
        x = np.array([float(r[3:]) for r in z.rule]) + dx; ax[0].errorbar(x, z.d, yerr=[z.d - z.lo, z.hi - z.d], color=c, marker='o', capsize=3, label=f'{s} linear shrink')
        n = TB[(TB.set == s) & (TB.rule == 'nested')].iloc[0]; ax[0].errorbar([.56 + dx], [n.d], yerr=[[n.d - n.lo], [n.hi - n.d]], color=c, marker='D', capsize=3)
    ax[0].axhline(0, color='k', lw=.6); ax[0].set_xlabel('shrink weight λ  (diamond = nested λ)'); ax[0].set_ylabel('Δ winner log loss vs mkt_add (neg = rule better)'); ax[0].legend(fontsize=8)
    C = pd.DataFrame(cal); C = C[C.set == '2026']; x = np.arange(len(C))
    for k, (col, c) in enumerate((('real', 'k'), ('mkt_add', '#2a6fdb'), ('grid', '#999'), ('nested', '#2bb673'))): ax[1].bar(x + (k - 1.5) * .2, C[col], .2, color=c, label=col)
    ax[1].set_xticks(x, C.bucket); ax[1].set_title('2026: mean prob mass per quali bucket vs realised win share'); ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(P / 'a4_shrink.png', dpi=130)


if __name__ == '__main__': main()
