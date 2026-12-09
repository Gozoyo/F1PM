"""A1 price path T1 -> lights-out (+ buy P&L after fees) and A2 podium markets (Poisson-binomial). See PROTOCOL.md."""
from pcommon import *
TIMES = [('T1', lambda w: w['T1']), ('T1+12h', lambda w: w['T1'] + 12 * 3600), ('start-1h', lambda w: w['rstart'] - 3600), ('start', lambda w: w['rstart'])]


def devig_sum(m, S):
    lo, hi = -.5, .5
    for _ in range(60):
        x = (lo + hi) / 2
        if np.maximum(m - x, .0002).sum() > S: lo = x
        else: hi = x
    return np.minimum(np.maximum(m - hi, .0002) * S / np.maximum(m - hi, .0002).sum(), .99)


def pbin(p):
    d = np.zeros(len(p) + 1); d[0] = 1.
    for q in p: d[1:] = d[1:] * (1 - q) + d[:-1] * q; d[0] *= 1 - q
    return d


def pb_test(p, k):
    d = pbin(np.asarray(p, float)); up = float(d[k:].sum()); lo = float(d[:k + 1].sum()); two = float(d[d <= d[k] + 1e-15].sum())
    return dict(obs=int(k), exp=float(np.sum(p)), n=len(p), p_upper=up, p_lower=lo, p_two=min(1., two))


def main():
    W, K, EV = load_all(); Q = Quotes(K); recs = []; pod = []; warn = []
    for w in W:
        if w['code'] not in EV or 'KXF1RACE' not in EV[w['code']]: continue
        o = quali_order(w); ac = o; win = winner(w); t3 = top3(w); pole, p2 = o[0], o[1]
        for tn, tf in TIMES:
            t = tf(w); q = Q.at(EV[w['code']]['KXF1RACE'], t)
            if q is None: continue
            mid = np.array([(q[a][0] + q[a][1]) / 2 if a in q and np.isfinite(q[a][0]) and np.isfinite(q[a][1]) and (q[a][0] + q[a][1]) > 0 else .0005 for a in ac])
            kw = [a for a, v in q.items() if v[2] == 'yes']
            if kw != [win]: warn.append(f'{w["code"]}: Kalshi winner {kw} vs W winner {win}')
            pa = add_devig(mid); pm = mid / mid.sum()
            for role, a in (('pole', pole), ('P2', p2)):
                k = ac.index(a); bid, ask = (q[a][0], q[a][1]) if a in q else (np.nan, np.nan)
                ok = np.isfinite(ask) and 0 < ask < 1
                recs.append(dict(code=w['code'], year=w['year'], time=tn, role=role, drv=a, win=int(a == win), mid=mid[k], bid=bid, ask=ask, pa=pa[k], pm=pm[k], over=mid.sum(),
                                 quote_age_h=(t - q[a][3]) / 3600 if a in q and q[a][3] else np.nan, pnl=(int(a == win) - ask - fee(ask)) if ok else np.nan, gap12=gap12(w)))
        # podium
        ev = EV[w['code']].get('KXF1RACEPODIUM')
        for tn in ('T1', 'start'):
            if not ev: break
            t = dict(TIMES)[tn](w); q = Q.at(ev, t)
            if q is None: break
            mid = np.array([(q[a][0] + q[a][1]) / 2 if a in q and np.isfinite(q[a][0]) and np.isfinite(q[a][1]) and (q[a][0] + q[a][1]) > 0 else .0005 for a in ac])
            kw = sorted(a for a, v in q.items() if v[2] == 'yes')
            if kw != sorted(t3): warn.append(f'{w["code"]} podium: Kalshi {kw} vs W {sorted(t3)}')
            pp = np.minimum(mid * 3 / mid.sum(), .99); padd = devig_sum(mid, 3.)
            for role, a in (('pole', pole), ('P2', p2)):
                k = ac.index(a); ask = q[a][1] if a in q else np.nan; ok = np.isfinite(ask) and 0 < ask < 1
                pod.append(dict(code=w['code'], year=w['year'], time=tn, role=role, drv=a, pod=int(a in t3), mid=mid[k], ask=ask, pp=pp[k], padd=padd[k], sum_mid=mid.sum(), pnl=(int(a in t3) - ask - fee(ask)) if ok else np.nan))
    A = pd.DataFrame(recs); D = pd.DataFrame(pod); A.to_csv(P / 'a1_quotes.csv', index=False); D.to_csv(P / 'a2_podium.csv', index=False)
    out = dict(warnings=warn, n_races={str(y): int(A[(A.year == y)].code.nunique()) for y in (2025, 2026)})
    SETS = {'2026': A.year == 2026, '2025': A.year == 2025, 'pooled': A.year > 0}
    # A1 tables
    t1 = []
    for s, m in SETS.items():
        for role in ('pole', 'P2', 'front'):
            for tn, _ in TIMES:
                if role == 'front':
                    z = A[m & (A.time == tn)].groupby('code').agg(pnl=('pnl', lambda v: v.sum() if v.notna().all() else np.nan), mid=('mid', 'sum'), pa=('pa', 'sum'), win=('win', 'sum'), ask=('ask', 'sum'))
                else:
                    z = A[m & (A.time == tn) & (A.role == role)].set_index('code')
                if not len(z): continue
                base = A[m & (A.time == 'T1') & ((A.role == role) if role != 'front' else True)].groupby('code').mid.sum()
                dr = (z.mid - base.reindex(z.index)).values
                bp = boot(z.pnl.values); bm = boot(z.mid.values); bw = boot(z.win.values); bpa = boot(z.pa.values); bd = boot(dr)
                t1.append(dict(set=s, role=role, time=tn, n=len(z), n_pnl=int(z.pnl.notna().sum()), mid=bm['mean'], mid_lo=bm['lo'], mid_hi=bm['hi'], pa=bpa['mean'], ask=float(np.nanmean(z.ask)),
                               win_rate=bw['mean'], win_lo=bw['lo'], win_hi=bw['hi'], drift_vs_T1=bd['mean'], drift_lo=bd['lo'], drift_hi=bd['hi'],
                               pnl=bp['mean'], pnl_lo=bp['lo'], pnl_hi=bp['hi'], pnl_lo90=bp['lo90'], pnl_hi90=bp['hi90']))
    T = pd.DataFrame(t1); T.to_csv(P / 'a1_table.csv', index=False); out['A1'] = T.to_dict('records')
    # Poisson-binomial on the winner market (pole wins vs mkt_add), per set and time
    pbw = []
    for s, m in SETS.items():
        for tn, _ in TIMES:
            for role in ('pole', 'P2'):
                z = A[m & (A.time == tn) & (A.role == role)]
                if len(z): pbw.append(dict(set=s, time=tn, role=role, **pb_test(z.pa.values, int(z.win.sum())), exp_prop=float(z.pm.sum())))
    out['A1_poisson_binomial_winner'] = pbw
    # A2
    t2 = []
    if len(D):
        for s in ('2026', '2025', 'pooled'):
            m = (D.year == int(s)) if s != 'pooled' else (D.year > 0)
            for tn in ('T1', 'start'):
                for role in ('pole', 'P2', 'front'):
                    z = D[m & (D.time == tn) & ((D.role == role) if role != 'front' else True)]
                    if not len(z): continue
                    for pc in ('pp', 'padd'):
                        r = pb_test(z[pc].values, int(z['pod'].sum())); b = boot((z['pod'] - z[pc]).values) if role != 'front' else boot(z.groupby('code').apply(lambda g: (g['pod'] - g[pc]).sum()).values)
                        bp = boot(z.pnl.values) if role != 'front' else boot(z.groupby('code').pnl.apply(lambda v: v.sum() if v.notna().all() else np.nan).values)
                        t2.append(dict(set=s, time=tn, role=role, devig=pc, races=int(z.code.nunique()), **r, resid=b['mean'], resid_lo=b['lo'], resid_hi=b['hi'], mean_mid=float(z['mid'].mean()), pnl=bp['mean'], pnl_lo=bp['lo'], pnl_hi=bp['hi']))
    T2 = pd.DataFrame(t2); T2.to_csv(P / 'a2_table.csv', index=False); out['A2'] = T2.to_dict('records'); out['A2_available'] = bool(len(D))
    out['podium_sum_mid'] = D.groupby(['year', 'time']).sum_mid.describe().reset_index().to_dict('records') if len(D) else None
    out['quote_age_T1_h'] = A[A.time == 'T1'].quote_age_h.describe().to_dict()
    jdump(P / 'a1a2_results.json', out)
    pd.set_option('display.width', 250, 'display.max_columns', 40, 'display.max_rows', 400)
    print('\n'.join(warn)); print(out['n_races'])
    print(T[['set', 'role', 'time', 'n', 'n_pnl', 'mid', 'mid_lo', 'mid_hi', 'pa', 'ask', 'win_rate', 'drift_vs_T1', 'drift_lo', 'drift_hi', 'pnl', 'pnl_lo', 'pnl_hi']].round(3).to_string())
    print(pd.DataFrame(pbw).round(4).to_string())
    if len(T2): print(T2.round(4).to_string())
    print('quote age T1', out['quote_age_T1_h'])
    # chart
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6)); xs = np.arange(len(TIMES)); lab = [t for t, _ in TIMES]
    for j, (s, c) in enumerate((('2026', '#2a6fdb'), ('2025', '#d9822b'))):
        for role, ls in (('pole', '-'), ('P2', '--')):
            z = T[(T.set == s) & (T.role == role)]
            if not len(z): continue
            ax[0].errorbar(xs + j * .06, z['mid'], yerr=[z['mid'] - z.mid_lo, z.mid_hi - z['mid']], color=c, ls=ls, marker='o', capsize=3, label=f'{s} {role} mid')
            ax[0].axhline(z.win_rate.iloc[0], color=c, ls=ls, lw=.8, alpha=.6)
            ax[1].errorbar(xs + j * .06 + (.15 if role == 'P2' else 0), z.pnl, yerr=[z.pnl - z.pnl_lo, z.pnl_hi - z.pnl], color=c, ls='none', marker='o' if role == 'pole' else 's', capsize=3, label=f'{s} {role}')
    ax[0].set_xticks(xs, lab); ax[0].set_title('Mean Kalshi mid (thin line = realised win rate)'); ax[0].legend(fontsize=7)
    ax[1].axhline(0, color='k', lw=.6); ax[1].set_xticks(xs, lab); ax[1].set_title('Buy at ask, P&L per $1 contract after 0.07c(1-c)'); ax[1].legend(fontsize=7)
    if len(T2):
        z = T2[(T2.devig == 'padd') & (T2.role != 'front')]; lbl = [f'{a}\n{b}\n{c}' for a, b, c in zip(z.set, z.time, z.role)]
        ax[2].bar(np.arange(len(z)) - .2, z.exp, .4, label='expected (market)', color='#999'); ax[2].bar(np.arange(len(z)) + .2, z.obs, .4, label='observed', color='#2a6fdb')
        ax[2].set_xticks(np.arange(len(z)), lbl, fontsize=6); ax[2].set_title('Podium count: market-implied (additive de-vig) vs observed'); ax[2].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(P / 'a1_price_path.png', dpi=130)


if __name__ == '__main__': main()
