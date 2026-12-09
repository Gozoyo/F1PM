"""STEPS 1 (in-race), 2 (lap x price grid OOS) and 3 (market-implied vs empirical hazard, survival-corrected market). See PROTOCOL.md."""
from ir9 import *
import surv as SV
from scipy.optimize import minimize
from scipy.stats import beta as BETA
from sklearn.isotonic import IsotonicRegression
PAN = load_pkl(CACHE / 'panels.pkl'); P9 = PAN['P']; SETS = PAN['sets']
D26 = load26()
GAPB = [0, 1, 3, 8, 1e9]; GAPN = ['<1s', '1-3s', '3-8s', '>=8s']


# ================================================================ lap rows with leader survival quantities
def lap_rows(d):
    """per lap row: n, k (minute), leader j, pa vector, rem, frac, lam_mkt, P_emp, lam_emp, h1_emp, gap"""
    lg_, ntr = SV.model_for(d['code']); NL = d['NL']; ns, ks = lap_index(d); out = []
    for n, k in zip(ns, ks):
        if n < 1 or n >= NL: continue
        j = d['leader'][k]; row = d['lap_rows'].get(n)
        if j < 0 or row is None: continue
        rem = NL - n; pr = SV.predict(row, NL, lg_); p = float(np.clip(d['pa'][k, j], 1e-4, 1 - 1e-6)); pe = float(np.clip(pr['logit'], 1e-6, 1 - 1e-9))
        out.append(dict(n=int(n), k=int(k), j=int(j), rem=rem, f=n / NL, p=p, lam_mkt=-math.log(p) / rem, P_emp=pe, lam_emp=-math.log(pe) / rem, h1=pr['h_logit'],
                        gap=float(row['gap']), y=float(j == d['w'])))
    return out, ntr


def whittaker(y, lam=25.):
    n = len(y)
    if n < 3: return np.asarray(y, float)
    Dm = np.diff(np.eye(n), 2, axis=0); return np.linalg.solve(np.eye(n) + lam * Dm.T @ Dm, np.asarray(y, float))


def add_inst(rows):
    """instantaneous market hazard from a Whittaker-smoothed log p within leader spells of >= 5 consecutive laps"""
    for o in rows: o['lam_inst'] = np.nan
    i = 0
    while i < len(rows):
        j = i
        while j + 1 < len(rows) and rows[j + 1]['j'] == rows[i]['j'] and rows[j + 1]['n'] == rows[j]['n'] + 1: j += 1
        seg = rows[i:j + 1]
        if len(seg) >= 5:
            z = whittaker([math.log(o['p']) for o in seg])
            for q in range(len(seg)): seg[q]['lam_inst'] = max(0., (z[q + 1] - z[q]) if q + 1 < len(seg) else (z[q] - z[q - 1]))
        i = j + 1
    return rows


def surv_vec(pa, j, lam_m, lam_e, rem, f, ab):
    a, b = ab; w = 1 / (1 + math.exp(-(a + b * f))); lc = (1 - w) * lam_m + w * lam_e; P = math.exp(-lc * rem)
    v = np.asarray(pa, float).copy(); pj = v[j]; others = 1 - pj
    v = v * ((1 - P) / others if others > 1e-9 else 1.); v[j] = P; return clipn(v)


def survcorr_minutes(d, ab, cache):
    """survival-corrected market at every minute (leader quantities from the current lap row)"""
    lg_, _ = SV.model_for(d['code']); NL = d['NL']; P = d['pa'].copy()
    for t in range(len(d['G'])):
        n = int(d['lap'][t]); j = d['leader'][t]; row = d['lap_rows'].get(n)
        if n < 1 or n >= NL or j < 0 or row is None: continue
        if (d['code'], n) not in cache: cache[(d['code'], n)] = SV.predict(row, NL, lg_)['logit']
        pe = float(np.clip(cache[(d['code'], n)], 1e-6, 1 - 1e-9)); p = float(np.clip(d['pa'][t, j], 1e-4, 1 - 1e-6)); rem = NL - n
        P[t] = surv_vec(d['pa'][t], j, -math.log(p) / rem, -math.log(pe) / rem, rem, n / NL, ab)
    return clipn(P)


# ================================================================ grid entries
def entries(d, P=None):
    """round 7 primary grid: one entry per (contract, lap bucket) at the first lap row of the bucket; buy YES at next-minute ask"""
    ns, ks = lap_index(d); fr = ns / d['NL']; out = []
    for b in range(6):
        t = np.where((fr >= LB[b]) & (fr < LB[b + 1]))[0]
        if not len(t): continue
        k = ks[t[0]]
        for j in range(len(d['AC'])):
            m = d['mid'][k, j]
            if not np.isfinite(m): continue
            p = m if P is None else P[k, j]; a = d['ask'][k + 1, j]; y = float(j == d['w'])
            pnl = (y - a - fee(a)) / (a + fee(a)) if np.isfinite(a) and .01 <= a <= .99 else np.nan
            out.append(dict(race=d['code'], lb=b, pb=int(np.clip(np.digitize(p, PB) - 1, 0, 5)), p=float(p), mid=float(m), f=float(fr[t[0]]), y=y, a=float(a) if np.isfinite(a) else np.nan, pnl=pnl, j=j, k=int(k)))
    return out


def ratio_stat(num, den, b=B, seed=SEED):
    """race-cluster ratio bootstrap of sum(num)/sum(den) with verdict (without the most favourable race) and two-sided p"""
    num = np.asarray(num, float); den = np.asarray(den, float); ok = den > 0
    if ok.sum() == 0: return dict(mean=None, n_races=0)
    est = num.sum() / den.sum(); n = len(num)
    I = np.random.default_rng(seed).integers(0, n, (b, n)); m = num[I].sum(1) / np.maximum(den[I].sum(1), 1e-12); m = m[den[I].sum(1) > 0]
    o = dict(mean=float(est), lo=float(np.quantile(m, .025)), hi=float(np.quantile(m, .975)), lo90=float(np.quantile(m, .05)), hi90=float(np.quantile(m, .95)),
             p_boot=float(min(1., 2 * min((m <= 0).mean(), (m >= 0).mean()))), n_races=int(ok.sum()), n=float(den.sum()))
    contrib = np.where(ok, num / np.maximum(den, 1e-12), np.nan); best = np.nanargmax(contrib) if est > 0 else np.nanargmin(contrib)
    nb, db = np.delete(num, best), np.delete(den, best); o['without_best'] = float(nb.sum() / db.sum()) if db.sum() > 0 else 0.
    npos = int(((contrib > 0) & ok).sum()); nneg = int(((contrib < 0) & ok).sum())
    if o['lo'] > 0 or o['hi'] < 0: o['verdict'] = 'strong' if np.sign(o['without_best']) == np.sign(est) else 'medium'
    elif (o['lo90'] > 0 and npos >= 2 / 3 * ok.sum()) or (o['hi90'] < 0 and nneg >= 2 / 3 * ok.sum()): o['verdict'] = 'medium'
    else: o['verdict'] = 'weak' if est != 0 else 'none'
    return o


def holm(fam):
    ks = [k for k in fam if fam[k].get('p_boot') is not None]; p = np.array([fam[k]['p_boot'] for k in ks]); order = np.argsort(p); run = 0.
    for r, i in enumerate(order):
        run = max(run, min(1., (len(p) - r) * p[i])); fam[ks[i]]['p_holm'] = run; fam[ks[i]]['verdict_raw'] = fam[ks[i]]['verdict']
        if fam[ks[i]]['verdict'] in ('strong', 'medium') and run >= .05: fam[ks[i]]['verdict'] = 'weak'
    return fam


def cp_lower(k, n): return float(BETA.ppf(.025, k, n - k + 1)) if k > 0 else 0.


def hyp_tests(E, races, tradeable=True):
    """H2a, H2b on grid entries; H2c handled separately. per-race sums"""
    out = {}
    for nm, f in (('H2a_longshots_<10c', lambda e: e['mid'] < .10), ('H2b_fav_>=70c_after_50%', lambda e: e['mid'] >= .70 and e['f'] >= .50)):
        S = [e for e in E if f(e) and (np.isfinite(e['pnl']) or not tradeable)]
        num = [sum(e['pnl'] for e in S if e['race'] == c) for c in races] if tradeable else None
        den = [sum(1 for e in S if e['race'] == c) for c in races]
        wins = [sum(e['y'] for e in S if e['race'] == c) for c in races]; pr = [sum((e['a'] + fee(e['a'])) if tradeable else e['mid'] for e in S if e['race'] == c) for c in races]
        n = int(sum(den)); k = int(sum(wins))
        o = dict(n=n, wins=k, win_rate=k / n if n else None, mean_cost=float(sum(pr) / n) if n else None, cp95=[cp_lower(k, n), float(BETA.ppf(.975, k + 1, n - k)) if k < n else 1.] if n else None,
                 win_minus_cost=ratio_stat(np.array(wins) - np.array(pr), den))
        if tradeable: o['pnl_per_$1'] = ratio_stat(num, den)
        out[nm] = o
    return out


def h2c(DS, tradeable=True):
    bets = []; per = []
    for d in DS:
        ns, ks = lap_index(d); t = np.where(ns >= .9 * d['NL'])[0]
        if not len(t): per.append((0., 0, 0., 0.)); continue
        k = ks[t[0]]; m = np.where(np.isfinite(d['mid'][k]), d['mid'][k], -1); j = int(np.argmax(m)); a = d['ask'][k + 1, j]
        if m[j] >= .70 and (not tradeable or (np.isfinite(a) and .01 <= a <= .99)):
            y = float(j == d['w']); c = (a + fee(a)) if tradeable else m[j]; pl = (y - a - fee(a)) / (a + fee(a)) if tradeable else np.nan
            bets.append(dict(race=d['code'], driver=d['AC'][j], mid=float(m[j]), ask=float(a) if tradeable else None, win=y, pnl=pl)); per.append((pl if tradeable else 0., 1, y - c, y))
        else: per.append((0., 0, 0., 0.))
    per = np.array(per); n = int(per[:, 1].sum()); k = int(per[:, 3].sum())
    o = dict(n=n, wins=k, cp95=[cp_lower(k, n), 1. if k == n else float(BETA.ppf(.975, k + 1, n - k))] if n else None, win_minus_cost=ratio_stat(per[:, 2], per[:, 1]), bets=bets,
             mean_cost=float(np.mean([(b['ask'] + fee(b['ask'])) if tradeable else b['mid'] for b in bets])) if bets else None)
    if tradeable: o['pnl_per_$1'] = ratio_stat(per[:, 0], per[:, 1])
    return o


def grid_table(E, races, key='p'):
    T = {}
    for lb in range(6):
        for pb in range(6):
            S = [e for e in E if e['lb'] == lb and (e['pb'] if key == 'p' else int(np.clip(np.digitize(e[key], PB) - 1, 0, 5))) == pb]
            if not S: continue
            n = len(S); k = sum(e['y'] for e in S); St = [e for e in S if np.isfinite(e['pnl'])]
            o = dict(n=n, races=len({e['race'] for e in S}), win=k / n, price=float(np.mean([e[key] for e in S])), cp_lo=cp_lower(int(k), n))
            if St and np.isfinite(St[0]['pnl']):
                o['pnl'] = ratio_stat([sum(e['pnl'] for e in St if e['race'] == c) for c in races], [sum(1 for e in St if e['race'] == c) for c in races], b=2000)
            T[f'{LBN[lb]}|{PBN[pb]}'] = o
    return T


# ================================================================ main
def main():
    res = dict(sets={k: v for k, v in SETS.items()})
    K25 = [P9[k] for k in SETS['K25_dry']]; KALL = [P9[k] for k in SETS['K_all']]; PMN = [P9[k] for k in SETS['PM_new']]; PMA = [P9[k] for k in SETS['PM_all']]
    print('sets', {k: len(v) for k, v in SETS.items()}, flush=True)
    # ---------------- 2026 fits (frozen)
    recal = fit_recal([D26[c] for c in R18])
    res['recal_coef'] = dict(coef=recal[1].coef_[0].tolist(), intercept=float(recal[1].intercept_[0]))
    E26 = [e for c in R18 for e in entries(D26[c])]
    X26 = np.array([[lg(e['mid']), e['f'], lg(e['mid']) * e['f']] for e in E26]); Y26 = np.array([e['y'] for e in E26])
    sc2 = StandardScaler().fit(X26); m2 = LogisticRegression(C=1., max_iter=2000).fit(sc2.transform(X26), Y26)
    iso = {b: IsotonicRegression(y_min=1e-4, y_max=1 - 1e-4, out_of_bounds='clip').fit([e['mid'] for e in E26 if e['lb'] == b], [e['y'] for e in E26 if e['lb'] == b]) for b in range(6)}
    res['grid_fit'] = dict(n_2026_entries=len(E26), M2_coef_std=m2.coef_[0].tolist(), M2_intercept=float(m2.intercept_[0]))
    def m2p(mid, f): x = np.array([[lg(mid), f, lg(mid) * f]]); return float(m2.predict_proba(sc2.transform(x))[0, 1])
    def m2_minutes(d):
        l = lg(np.clip(mid0(d), 1e-4, 1)); fr = np.broadcast_to(d['frac'][:, None], l.shape); X = np.stack([l, fr, l * fr], -1).reshape(-1, 3)
        q = m2.predict_proba(sc2.transform(X))[:, 1].reshape(l.shape); return clipn(q / q.sum(1, keepdims=True))
    # ---------------- STEP 3 rows and fit of w(f) on 2026
    R26 = {c: add_inst(lap_rows(D26[c])[0]) for c in R18}
    def obj(ab):
        v = []
        for c in R18:
            d = D26[c]; L = [-math.log(max(surv_vec(d['pa'][o['k']], o['j'], o['lam_mkt'], o['lam_emp'], o['rem'], o['f'], ab)[d['w']], 1e-4)) for o in R26[c]]; v.append(np.mean(L))
        return float(np.mean(v))
    opt = minimize(obj, x0=[-2., 0.], method='Nelder-Mead', options=dict(xatol=1e-3, fatol=1e-6, maxiter=400)); AB = tuple(opt.x)
    res['survcorr_fit'] = dict(a=AB[0], b=AB[1], obj_2026=opt.fun, obj_2026_w0=obj((-50., 0.)), w_at=[{'f': f, 'w': 1 / (1 + math.exp(-(AB[0] + AB[1] * f)))} for f in (0, .25, .5, .75, .9, 1.)])
    print('survcorr fit', res['survcorr_fit'], flush=True)
    # ---------------- forecasts on OOS panels (minute level)
    cache = {}; FC = {}
    for d in KALL + PMA:
        key = d['src'] + '|' + d['code']
        FC[key] = dict(pa=clipn(d['pa']), raw_mid=raw_mid(d), prop=prop(d), shin=shin(mid0(d)), recal=recal_forecast(d, recal), S1=s1_raw(d, 20, 'down'), grid_M2=m2_minutes(d),
                       survcorr=survcorr_minutes(d, AB, cache))
    (CACHE / 'fc_oos.pkl').write_bytes(pickle.dumps(FC))
    MODS = ['raw_mid', 'prop', 'shin', 'recal', 'S1', 'grid_M2', 'survcorr']
    res['inrace'] = {}
    for sn, DS in (('K25_dry', K25), ('K_all', KALL), ('PM_new', PMN), ('PM_all', PMA)):
        if len(DS) < 3: res['inrace'][sn] = dict(n=len(DS)); continue
        M = {d['code']: {m: metrics(FC[d['src'] + '|' + d['code']][m], d) for m in ['pa'] + MODS} for d in DS}; cs = list(M)
        o = dict(n=len(cs), races=cs, table={m: {k: boot([M[c][m][k] for c in cs]) for k in ('ll', 'brier', 'bll', 'pw', 'top1')} for m in ['pa'] + MODS})
        o['vs_pa_ll'] = multi({m: [M[c][m]['ll'] - M[c]['pa']['ll'] for c in cs] for m in MODS})
        o['vs_pa_brier'] = multi({m: [M[c][m]['brier'] - M[c]['pa']['brier'] for c in cs] for m in MODS})
        o['vs_pa_bll'] = multi({m: [M[c][m]['bll'] - M[c]['pa']['bll'] for c in cs] for m in MODS})
        o['by_phase_vs_pa'] = {ph: {m: boot([M[c][m]['ll_' + ph] - M[c]['pa']['ll_' + ph] for c in cs]) for m in ('recal', 'S1', 'grid_M2', 'survcorr')} for ph in PHN}
        o['per_race_ll'] = {c: {m: M[c][m]['ll'] for m in ['pa'] + MODS} for c in cs}
        res['inrace'][sn] = o
        print('== in-race', sn, len(cs), 'pa ll', fmtu(o['table']['pa']['ll']), flush=True)
        for m in MODS: print(f'   {m:9s} ll {fmtu(o["table"][m]["ll"])} -pa {fmt(o["vs_pa_ll"][m])} holm {o["vs_pa_ll"][m]["p_holm"]:.3f} {o["vs_pa_ll"][m]["verdict"]} | brier {fmt(o["vs_pa_brier"][m])} | bll {fmt(o["vs_pa_bll"][m], 4)}')
    # Kalshi vs Polymarket in-race agreement on common 2025 races
    com = [d['code'] for d in K25 if 'P|' + d['code'] in P9]
    if com:
        ag = []
        for c in com:
            dk, dp = P9['K|' + c], P9['P|' + c]; Gc = np.intersect1d(dk['G'], dp['G']); ik = np.searchsorted(dk['G'], Gc); ip = np.searchsorted(dp['G'], Gc)
            jj = [(dk['AC'].index(a), dp['AC'].index(a)) for a in dk['AC'] if a in dp['AC']]
            A = dk['pa'][ik][:, [x for x, _ in jj]]; Bm = dp['pa'][ip][:, [y for _, y in jj]]
            ag.append(dict(code=c, mad=float(np.abs(A - Bm).mean()), mad_leader=float(np.mean([abs(dk['pa'][i, dk['leader'][i]] - dp['pa'][q, dp['AC'].index(dk['AC'][dk['leader'][i]])]) for i, q in zip(ik, ip) if dk['leader'][i] >= 0 and dk['AC'][dk['leader'][i]] in dp['AC']])),
                           ll_k=metrics(clipn(dk['pa']), dk)['ll'], ll_p=metrics(clipn(dp['pa']), dp)['ll']))
        res['k_vs_pm_inrace'] = dict(n=len(ag), mad=boot([a['mad'] for a in ag]), mad_leader=boot([a['mad_leader'] for a in ag]), ll_pm_minus_k=boot([a['ll_p'] - a['ll_k'] for a in ag]), per=ag)
        print('K vs PM in-race', len(ag), fmt(res['k_vs_pm_inrace']['mad'], 4), 'leader', fmt(res['k_vs_pm_inrace']['mad_leader'], 4), 'll pm-k', fmt(res['k_vs_pm_inrace']['ll_pm_minus_k']))
    # ---------------- STEP 2 grid
    res['grid'] = {}
    for sn, DS, tr in (('K25_dry', K25, True), ('K_all', KALL, True), ('PM_new', PMN, False), ('PM_all', PMA, False)):
        if len(DS) < 3: continue
        races = [d['code'] for d in DS]; E = [e for d in DS for e in entries(d)]
        if not tr:
            for e in E: e['pnl'] = np.nan; e['a'] = np.nan
        Hy = hyp_tests(E, races, tradeable=tr); Hy['H2c_fav_at_90%_mid>=.70'] = h2c(DS, tradeable=tr)
        if tr:
            fam = {k: v['pnl_per_$1'] for k, v in Hy.items()}; holm(fam)
        o = dict(n_entries=len(E), hyp=Hy, market=grid_table(E, races))
        if tr or True:
            # model-price grids and scores (M1 recal, M2 logistic grid, M3 isotonic)
            for e in E:
                d = P9[('K|' if tr else 'P|') + e['race']]; fc = FC[d['src'] + '|' + d['code']]
                e['M1'] = float(fc['recal'][e['k'], e['j']]); e['M2'] = m2p(e['mid'], e['f']); e['M3'] = float(iso[e['lb']].predict([e['mid']])[0]); e['pa'] = float(d['pa'][e['k'], e['j']])
            for key in ('M1', 'M2', 'M3'): o['grid_' + key] = grid_table(E, races, key)
            def bl(e, k): p = min(max(e[k], 1e-4), 1 - 1e-4); return -(e['y'] * math.log(p) + (1 - e['y']) * math.log(1 - p))
            sc = {}
            for key in ('mid', 'pa', 'M1', 'M2', 'M3'):
                sc[key] = dict(bll=[np.mean([bl(e, key) for e in E if e['race'] == c]) for c in races], brier=[np.mean([(e[key] - e['y']) ** 2 for e in E if e['race'] == c]) for c in races])
            o['entry_scores'] = {key: dict(bll=boot(v['bll']), brier=boot(v['brier'])) for key, v in sc.items()}
            o['entry_vs_mid'] = multi({key: np.array(sc[key]['bll']) - np.array(sc['mid']['bll']) for key in ('pa', 'M1', 'M2', 'M3')})
            o['entry_vs_pa'] = multi({key: np.array(sc[key]['bll']) - np.array(sc['pa']['bll']) for key in ('M1', 'M2', 'M3')})
            if tr:   # trading rule on the calibrated grid price (YES only, delta .02)
                for key in ('M2', 'M3'):
                    S = [e for e in E if np.isfinite(e['a']) and e[key] - e['a'] - fee(e['a']) > .02]
                    o['trade_' + key] = dict(n=len(S), wins=int(sum(e['y'] for e in S)), **{'pnl_per_$1': ratio_stat([sum(e['pnl'] for e in S if e['race'] == c) for c in races], [sum(1 for e in S if e['race'] == c) for c in races])})
        res['grid'][sn] = o
        print('== grid', sn, 'entries', len(E), flush=True)
        for k, v in Hy.items():
            print('  ', k, 'n', v['n'], 'wins', v['wins'], 'cp', None if v['cp95'] is None else [round(x, 3) for x in v['cp95']], 'cost', v.get('mean_cost'), 'win-cost', fmt(v['win_minus_cost']),
                  '' if 'pnl_per_$1' not in v else f'pnl/$1 {fmt(v["pnl_per_$1"])} holm {v["pnl_per_$1"].get("p_holm", float("nan")):.3f} {v["pnl_per_$1"]["verdict"]}')
        if 'entry_vs_mid' in o:
            for k in ('pa', 'M1', 'M2', 'M3'): print('   entry bll vs mid', k, fmt(o['entry_vs_mid'][k], 4), o['entry_vs_mid'][k]['verdict'])
            for k in ('M1', 'M2', 'M3'): print('   entry bll vs pa', k, fmt(o['entry_vs_pa'][k], 4), o['entry_vs_pa'][k]['verdict'])
        for k in ('trade_M2', 'trade_M3'):
            if k in o: print('  ', k, o[k]['n'], o[k]['wins'], fmt(o[k]['pnl_per_$1']))
    # ---------------- STEP 3 hazards: OOS and 2026
    res['hazard'] = {}
    ROWS = {}
    for sn, DS in (('K25_dry', K25), ('K_all', KALL), ('2026_18', [D26[c] for c in R18]), ('PM_new', PMN)):
        if len(DS) < 3: continue
        rr = {}
        for d in DS:
            rows, ntr = lap_rows(d); rr[d['code']] = add_inst(rows)
        ROWS[sn] = rr; cs = list(rr); o = dict(n=len(cs), by_frac={}, by_gap={})
        def per(c, f, g):
            v = [g(x) for x in rr[c] if f(x)]; v = [z for z in v if np.isfinite(z)]; return float(np.mean(v)) if v else np.nan
        for i in range(6):
            f = lambda x, i=i: LB[i] <= x['f'] < LB[i + 1]
            o['by_frac'][LBN[i]] = dict(lam_mkt=boot([per(c, f, lambda x: x['lam_mkt']) for c in cs]), lam_emp=boot([per(c, f, lambda x: x['lam_emp']) for c in cs]),
                                        diff=boot([per(c, f, lambda x: x['lam_mkt'] - x['lam_emp']) for c in cs]),
                                        inst_mkt=boot([per(c, f, lambda x: x['lam_inst']) for c in cs]), h1_emp=boot([per(c, f, lambda x: x['h1']) for c in cs]),
                                        inst_diff=boot([per(c, f, lambda x: x['lam_inst'] - x['h1']) for c in cs]),
                                        leader_win=boot([per(c, f, lambda x: x['y']) for c in cs]), mean_p=boot([per(c, f, lambda x: x['p']) for c in cs]), mean_Pemp=boot([per(c, f, lambda x: x['P_emp']) for c in cs]),
                                        n_rows=int(sum(1 for c in cs for x in rr[c] if f(x))))
        for i in range(4):
            f = lambda x, i=i: GAPB[i] <= x['gap'] < GAPB[i + 1]
            o['by_gap'][GAPN[i]] = dict(diff=boot([per(c, f, lambda x: x['lam_mkt'] - x['lam_emp']) for c in cs]), inst_diff=boot([per(c, f, lambda x: x['lam_inst'] - x['h1']) for c in cs]),
                                       lam_mkt=boot([per(c, f, lambda x: x['lam_mkt']) for c in cs]), lam_emp=boot([per(c, f, lambda x: x['lam_emp']) for c in cs]),
                                       leader_win=boot([per(c, f, lambda x: x['y']) for c in cs]), mean_p=boot([per(c, f, lambda x: x['p']) for c in cs]), n_rows=int(sum(1 for c in cs for x in rr[c] if f(x))))
            for lo, hi, nm in ((0, .5, 'first half'), (.5, 1.01, 'second half')):
                f2 = lambda x, i=i, lo=lo, hi=hi: GAPB[i] <= x['gap'] < GAPB[i + 1] and lo <= x['f'] < hi
                o['by_gap'][GAPN[i] + '|' + nm] = dict(diff=boot([per(c, f2, lambda x: x['lam_mkt'] - x['lam_emp']) for c in cs]), n_rows=int(sum(1 for c in cs for x in rr[c] if f2(x))))
        res['hazard'][sn] = o
        print('== hazard', sn, len(cs))
        for b, v in o['by_frac'].items(): print('  ', b, 'mkt', fmt(v['lam_mkt'], 4), 'emp', fmt(v['lam_emp'], 4), 'diff', fmt(v['diff'], 4), v['diff']['verdict'], '| inst', fmt(v['inst_mkt'], 4), 'h1', fmt(v['h1_emp'], 4), 'idiff', fmt(v['inst_diff'], 4), '| win', fmt(v['leader_win'], 2), 'p', fmt(v['mean_p'], 2), 'Pemp', fmt(v['mean_Pemp'], 2))
        for b, v in o['by_gap'].items(): print('  ', b, 'diff', fmt(v['diff'], 4), v['diff'].get('verdict'), 'n', v['n_rows'])
    # ---------------- STEP 3 (iv) survival-corrected market at lap rows: scores and trading
    res['survcorr'] = {}
    for sn in ('K25_dry', 'K_all', 'PM_new', '2026_18'):
        if sn not in ROWS: continue
        rr = ROWS[sn]; cs = list(rr); sc = {}; pnl = []; bets = []
        DSm = {d['code']: d for d in (K25 if sn == 'K25_dry' else KALL if sn == 'K_all' else PMN if sn == 'PM_new' else [D26[c] for c in R18])}
        for c in cs:
            d = DSm[c]; L = {'pa': [], 'surv': []}; Bq = {'pa': [], 'surv': []}; BL = {'pa': [], 'surv': []}; LL1 = {'pa': [], 'surv': []}
            done = set(); tot = 0.
            for o in rr[c]:
                pa = clipn(d['pa'][o['k']]); sv = surv_vec(d['pa'][o['k']], o['j'], o['lam_mkt'], o['lam_emp'], o['rem'], o['f'], AB); y = np.zeros(len(pa)); y[d['w']] = 1
                for nm, v in (('pa', pa), ('surv', sv)):
                    L[nm].append(-math.log(max(v[d['w']], 1e-4))); Bq[nm].append(((v - y) ** 2).sum()); vc = np.clip(v, 1e-4, 1 - 1e-4); BL[nm].append(-(y * np.log(vc) + (1 - y) * np.log(1 - vc)).mean())
                    q = float(np.clip(v[o['j']], 1e-4, 1 - 1e-4)); LL1[nm].append(-(o['y'] * math.log(q) + (1 - o['y']) * math.log(1 - q)))
                if d['src'] == 'PM': continue
                k1 = o['k'] + 1
                for j in range(len(pa)):
                    yj = float(j == d['w'])
                    for side in ('YES', 'NO'):
                        if (j, side) in done: continue
                        if side == 'YES':
                            a = d['ask'][o['k'], j]; a1 = d['ask'][k1, j]
                            if not (np.isfinite(a) and np.isfinite(a1) and .01 <= a <= .99 and .01 <= a1 <= .99): continue
                            if sv[j] - a - fee(a) > .02: pl = 10 * (yj - a1 - fee(a1)) / (a1 + fee(a1)); tot += pl; done.add((j, side)); bets.append(dict(race=c, n=o['n'], f=o['f'], driver=d['AC'][j], side=side, p=float(sv[j]), fill=float(a1), win=yj, pnl=pl, leader=j == o['j']))
                        else:
                            b0 = d['bid'][o['k'], j]; b1 = d['bid'][k1, j]
                            if not (np.isfinite(b0) and np.isfinite(b1)): continue
                            n0, n1 = 1 - b0, 1 - b1
                            if not (.01 <= n0 <= .99 and .01 <= n1 <= .99): continue
                            if (1 - sv[j]) - n0 - fee(n0) > .02: pl = 10 * ((1 - yj) - n1 - fee(n1)) / (n1 + fee(n1)); tot += pl; done.add((j, side)); bets.append(dict(race=c, n=o['n'], f=o['f'], driver=d['AC'][j], side=side, p=float(sv[j]), fill=float(n1), win=1 - yj, pnl=pl, leader=j == o['j']))
            sc[c] = {nm: dict(ll=np.mean(L[nm]), brier=np.mean(Bq[nm]), bll=np.mean(BL[nm]), ll_leader=np.mean(LL1[nm])) for nm in L}; pnl.append(tot)
        o = dict(n=len(cs), ll_pa=boot([sc[c]['pa']['ll'] for c in cs]), ll_surv=boot([sc[c]['surv']['ll'] for c in cs]),
                 diff=dict(ll=boot([sc[c]['surv']['ll'] - sc[c]['pa']['ll'] for c in cs]), brier=boot([sc[c]['surv']['brier'] - sc[c]['pa']['brier'] for c in cs]),
                           bll=boot([sc[c]['surv']['bll'] - sc[c]['pa']['bll'] for c in cs]), ll_leader=boot([sc[c]['surv']['ll_leader'] - sc[c]['pa']['ll_leader'] for c in cs])))
        for lo, hi, nm in ((0, .5, 'first half'), (.5, .9, '50-90%'), (.9, 1.01, 'last 10%')):
            def part(c, k, lo=lo, hi=hi):
                d = DSm[c]; v = [-math.log(max((surv_vec(d['pa'][x['k']], x['j'], x['lam_mkt'], x['lam_emp'], x['rem'], x['f'], AB) if k == 'surv' else clipn(d['pa'][x['k']]))[d['w']], 1e-4)) for x in rr[c] if lo <= x['f'] < hi]
                return float(np.mean(v)) if v else np.nan
            o['diff']['ll|' + nm] = boot([part(c, 'surv') - part(c, 'pa') for c in cs])
        if sn != 'PM_new':
            o['trade'] = dict(pnl_per_race=boot(pnl), n_bets=len(bets), wins=int(sum(b['win'] for b in bets)), yes=sum(b['side'] == 'YES' for b in bets), no=sum(b['side'] == 'NO' for b in bets),
                              pnl_yes=float(sum(b['pnl'] for b in bets if b['side'] == 'YES')), pnl_no=float(sum(b['pnl'] for b in bets if b['side'] == 'NO')), bets=bets)
        res['survcorr'][sn] = o
        print('== survcorr', sn, len(cs), 'll pa', fmtu(o['ll_pa']), 'surv', fmtu(o['ll_surv']), {k: fmt(v, 4) + ' ' + v['verdict'] for k, v in o['diff'].items()},
              '' if 'trade' not in o else f"trade {fmt(o['trade']['pnl_per_race'], 2)} bets {o['trade']['n_bets']} wins {o['trade']['wins']} yes {o['trade']['yes']} no {o['trade']['no']}", flush=True)
    # S1 paper trading at delta .02 on OOS Kalshi (for completeness)
    res['S1_trade'] = {}
    for sn, DS in (('K25_dry', K25), ('K_all', KALL)):
        pr = [sum(t['pnl'] for t in trades(FC[d['src'] + '|' + d['code']]['S1'], d, .02)) for d in DS]; nb = sum(len(trades(FC[d['src'] + '|' + d['code']]['S1'], d, .02)) for d in DS)
        res['S1_trade'][sn] = dict(pnl_per_race=boot(pr), n_bets=nb); print('S1 trade', sn, fmt(res['S1_trade'][sn]['pnl_per_race'], 2), nb)
    (CACHE / 'rows.pkl').write_bytes(pickle.dumps(dict(ROWS=ROWS, AB=AB)))
    jdump(res, HERE / 'inrace9.json')


if __name__ == '__main__': main()
