"""Exp 1: rolling-origin scoring of every declared variant, 2026 T1 vs Kalshi. Writes preds.pkl, results.json, csv tables."""
import data as DT, features as FT, pl as P, numpy as np, pandas as pd, json, pickle, sys
sys.path.insert(0, str(DT.REV / 'local_model')); import common as CM
F = DT.F; FIRST = 10; SEED = 598; B = 10000
KEV = {c: c + ('26' if c in ('BAH', 'SIN', 'UNIS', 'MEX', 'BRAZ', 'LASV', 'QATA') else 'GP26') for c in DT.jl(DT.RAW / 'weekends_2026.json')}


def boot(x, seed=SEED):
    x = np.asarray(x, float); x = x[np.isfinite(x)]; n = len(x)
    if n < 2: return dict(mean=float(x.mean()) if n else None, se=None, lo=None, hi=None, n=n)
    m = x[np.random.default_rng(seed).integers(0, n, (B, n))].mean(1); return dict(mean=float(x.mean()), se=float(x.std(ddof=1) / n ** .5), lo=float(np.quantile(m, .025)), hi=float(np.quantile(m, .975)), n=n, wins=int((x < 0).sum()))


def add_devig(m):
    lo, hi = -.5, .5
    for _ in range(60):
        x = (lo + hi) / 2
        if np.maximum(m - x, .0002).sum() > 1: lo = x
        else: hi = x
    p = np.maximum(m - hi, .0002); return p / p.sum()


def market(r):
    """KXF1RACE quotes: last hourly candle ending <= T1. Driver codes are used only to join prices to cars."""
    CM.EV[r['code']] = KEV[r['code']]; q = CM.quotes('KXF1RACE', r['code'], r['T1']); mid = {a: (b + s) / 2 for a, (b, s) in q.items()}
    k = CM._K; ts = k[(k.event_ticker == f'KXF1RACE-{KEV[r["code"]]}') & (k.ts <= r['T1'])].ts.max(); assert ts <= r['T1']
    m = np.array([mid[a] if mid.get(a, np.nan) > 0 else .0005 for a in r['ac']]); w = [a for a, v in CM.results('KXF1RACE', r['code']).items() if v == 'yes']
    assert w == [r['ac'][r['w']]], (r['code'], w); return dict(pm=m / m.sum(), pa=add_devig(m), mid=m, over=float(m.sum()), age_min=float((r['T1'] - ts) / 60), bid=np.array([q.get(a, (np.nan,) * 2)[0] for a in r['ac']]), ask=np.array([q.get(a, (np.nan,) * 2)[1] for a in r['ac']]), nomkt=[a for a in r['ac'] if not mid.get(a, np.nan) > 0])


def predict_all(D):
    """{variant: {index: (prob, utility or None)}} rolling origin; every fit uses rows[:i] only"""
    out = {}
    for i in range(FIRST, len(D)):
        r = D[i]; tr = D[:i]; assert all(h['T1'] < r['T1'] for h in tr)
        for v, cols in P.SPEC.items():
            th = P.fit(tr, cols); u = P.util(th, r, cols); out.setdefault(v, {})[i] = (P.soft(u), u, th[0])
        th = P.fit(tr, P.SPEC['ALL'], 10.); u = P.util(th, r, P.SPEC['ALL']); out.setdefault('ALL_r10', {})[i] = (P.soft(u), u, th[0])
        th = P.fit(tr, P.SPEC['B0'], 1., [.3 ** (r['year'] > h['year']) if r['year'] > h['year'] else 1. for h in tr]); u = P.util(th, r, P.SPEC['B0']); out.setdefault('B0_disc', {})[i] = (P.soft(u), u, th[0])
        t26 = [h for h in tr if h['year'] == 2026]
        if r['year'] == 2026 and len(t26) >= 5: th = P.fit(t26, P.SPEC['B0']); u = P.util(th, r, P.SPEC['B0']); out.setdefault('B0_26', {})[i] = (P.soft(u), u, th[0])
        tg = P.fit(tr, P.G); us = [P.util(tg, h, P.G) for h in tr]
        for k in ('TEMP_dom', 'TEMP_seas'): c = P.temp_c(tr, us, k); u = P.util(tg, r, P.G) * np.exp(c * r['s'][k]); out.setdefault(k, {})[i] = (P.soft(u), u, np.array([c]))
        l = np.mean([np.log(out[v][i][0]) for v in ('B0', 'EW4', 'KF_fin', 'KF_res', 'RDC', 'LR_team', 'RCRAFT', 'TQ')], 0); out.setdefault('ENS', {})[i] = (P.soft(l), l, None)
    return out


def main():
    W, miss = DT.load(); D = FT.build(W); chk = dict(identity=FT.test_identity(W), truncation=FT.test_truncation(W)); print(chk); assert chk['identity'] < 1e-9 and chk['truncation'][1] < 1e-9
    PR = predict_all(D); V = [v for v in PR if v != 'B0_26']; idx = list(range(FIRST, len(D)))
    LL = pd.DataFrame({v: [-np.log(PR[v][i][0][D[i]['w']]) for i in idx] for v in V}, index=idx); T3 = pd.DataFrame({v: [P.top3_ll(PR[v][i][1], D[i]['top3']) for i in idx] for v in V}, index=idx)
    # nested selection: best past mean among V
    pick = {}
    for k, i in enumerate(idx):
        pick[i] = 'B0' if k < 10 else LL.loc[idx[:k]].mean().idxmin()
        PR.setdefault('NESTED', {})[i] = PR[pick[i]][i]
    LL['NESTED'] = [LL.loc[i, pick[i]] for i in idx]; T3['NESTED'] = [T3.loc[i, pick[i]] for i in idx]; V = V + ['NESTED']
    yr = np.array([D[i]['year'] for i in idx]); rows = []
    for v in V:
        d = LL[v] - LL['B0']; t = T3[v] - T3['B0']; b = boot(d); t_ = boot(-t)
        rows.append(dict(variant=v, n=len(idx), LL=LL[v].mean(), dLL=b['mean'], se=b['se'], lo=b['lo'], hi=b['hi'], wins=b.get('wins'), top3_ll=T3[v].mean(), dtop3=t.mean(), top3_se=t.std(ddof=1) / len(t) ** .5, **{f'd{y}': d[yr == y].mean() for y in (2023, 2024, 2025, 2026)}, LL_2023_25=LL[v][yr < 2026].mean(), d_2023_25=d[yr < 2026].mean(), se_2023_25=d[yr < 2026].std(ddof=1) / (yr < 2026).sum() ** .5))
    T = pd.DataFrame(rows).sort_values('dLL'); T.to_csv(F / 'table_rolling.csv', index=False)
    # multiplicity: studentised max-t over all non-baseline variants (improvement = B0 - v)
    vs = [v for v in V if v != 'B0']; Dm = np.column_stack([(LL['B0'] - LL[v]).values for v in vs]); n = len(Dm); m = Dm.mean(0); sd = Dm.std(0, ddof=1) / n ** .5; ix = np.random.default_rng(SEED).integers(0, n, (B, n)); bt = (Dm[ix].mean(1) - m) / sd; ptm = float((bt.max(1) >= (m / sd).max()).mean()); best_t = vs[int(np.argmax(m / sd))]
    # same without B0-vs-pure-scale question: best variant by 2023-25 only
    best = T[~T.variant.isin(['NESTED'])].set_index('variant').LL_2023_25.idxmin()
    # (ii) 2026 vs Kalshi
    i26 = [i for i in idx if D[i]['year'] == 2026]; MK = {i: market(D[i]) for i in i26}; rec = []
    for i in i26:
        r = D[i]; w = r['w']; mk = MK[i]
        for v in V + ['B0_26']:
            if i not in PR[v]: continue
            p = PR[v][i][0]; pl_ = P.soft(.5 * np.log(mk['pm']) + .5 * np.log(p)); pa_ = P.soft(.5 * np.log(mk['pa']) + .5 * np.log(p))
            rec.append(dict(race=r['code'], variant=v, winner=r['ac'][w], slot=r['slot'][w], model=-np.log(p[w]), mkt_prop=-np.log(mk['pm'][w]), mkt_add=-np.log(mk['pa'][w]), pool_prop=-np.log(pl_[w]), pool_add=-np.log(pa_[w]), p_model=p[w], p_prop=mk['pm'][w], p_add=mk['pa'][w]))
    R = pd.DataFrame(rec); R.to_csv(F / 'per_race_2026.csv', index=False); order26 = [D[i]['code'] for i in i26]; SETS = dict(all22=order26, r6plus=order26[5:], post_austin=['MEX', 'BRAZ', 'LASV', 'QATA'], pre_austin_incl=[c for c in order26 if c not in ('MEX', 'BRAZ', 'LASV', 'QATA')]); kal = []
    for v in V + ['B0_26']:
        for s, cs in SETS.items():
            z = R[(R.variant == v) & R.race.isin(cs)]
            if v == 'B0_26' and s in ('all22', 'pre_austin_incl'): continue
            o = dict(variant=v, set=s, n=len(z), LL=z.model.mean(), mkt_prop=z.mkt_prop.mean(), mkt_add=z.mkt_add.mean(), pool_prop=z.pool_prop.mean(), pool_add=z.pool_add.mean())
            for a in ('prop', 'add'):
                for k in ('model', f'pool_{a}'): b = boot(z[k] - z[f'mkt_{a}']); o.update({f'{k.split("_")[0]}_vs_{a}': b['mean'], f'{k.split("_")[0]}_vs_{a}_se': b['se'], f'{k.split("_")[0]}_vs_{a}_lo': b['lo'], f'{k.split("_")[0]}_vs_{a}_hi': b['hi'], f'{k.split("_")[0]}_vs_{a}_wins': b['wins']})
            kal.append(o)
    K = pd.DataFrame(kal); K.to_csv(F / 'table_kalshi2026.csv', index=False)
    coefs = {v: PR[v][idx[-1]][2].tolist() for v in V if PR[v][idx[-1]][2] is not None}
    res = dict(n_races=len(D), missing=miss, checks=dict(identity_max_change=chk['identity'], truncation=chk['truncation']), rolling=T.to_dict('records'), max_t=dict(p=ptm, best=best_t, t=float((m / sd).max())), best_variant_2023_25=best, nested_picks=pd.Series(pick).value_counts().to_dict(), nested_picks_2026=pd.Series({D[i]['code']: pick[i] for i in i26}).to_dict(), kalshi_2026=kal, coefs_last_fit_standardised=coefs, quote_age_min={D[i]['code']: MK[i]['age_min'] for i in i26}, overround={D[i]['code']: MK[i]['over'] for i in i26}, nomkt={D[i]['code']: MK[i]['nomkt'] for i in i26})
    (F / 'results.json').write_text(json.dumps(res, indent=1, default=float), 'utf8')
    pickle.dump(dict(D=D, PR={v: {i: x[0] for i, x in z.items()} for v, z in PR.items()}, U={v: {i: x[1] for i, x in z.items()} for v, z in PR.items()}, MK=MK, idx=idx, LL=LL, T3=T3, best=best), open(F / 'preds.pkl', 'wb'))
    pd.set_option('display.width', 250, 'display.max_columns', 40, 'display.max_rows', 200); print(T.round(4).to_string()); print('max-t p', ptm, best_t, 'best 23-25', best, res['nested_picks'])
    print(K[['variant', 'set', 'n', 'LL', 'mkt_prop', 'mkt_add', 'pool_add', 'model_vs_prop', 'model_vs_prop_lo', 'model_vs_prop_hi', 'model_vs_add', 'model_vs_add_lo', 'model_vs_add_hi', 'model_vs_add_wins', 'pool_vs_add', 'pool_vs_add_lo', 'pool_vs_add_hi']].round(3).to_string())
    print(coefs)


if __name__ == '__main__': main()
