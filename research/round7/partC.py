"""Part C: survival model of the lead (permanent lead loss), market-implied vs empirical hazard. See PROTOCOL.md."""
from r7 import *
import math
LAPS = load_pkl(CACHE / 'laps.pkl'); LD = load_pkl(CACHE / 'lap18.pkl'); R18 = list(LD)
pr = load_pkl(REV / 'round2' / 'form' / 'preds.pkl'); ORDER = {d['code']: i for i, d in enumerate(pr['D'])}
for r in LAPS: r['ord'] = ORDER[r['meta']['code']]
LAPS.sort(key=lambda r: r['ord']); BYC = {r['meta']['code']: r for r in LAPS}
DRY = [r for r in LAPS if r['meta']['wet'] <= .05]
GE = [1, 2, 3, 4, 5, 6, 11, 16, 21, 31, 46, 10 ** 6]          # laps-remaining groups (lower edges)
GAPB = [0, 1, 3, 8, 1e9]
LB = [0, .10, .25, .50, .75, .90, 1.0001]; LBN = ['0-10%', '10-25%', '25-50%', '50-75%', '75-90%', '90-100%']


def grp(rem): return int(np.searchsorted(GE, rem, 'right') - 1)
def gapb(g): return int(np.clip(np.searchsorted(GAPB, g, 'right') - 1, 0, 3))


def feats(gap, rem, NL, td, oL, o2, stat):
    g = float(np.clip(gap if np.isfinite(gap) else 30, 0, 60))
    return [math.log1p(g), rem / NL, math.log(rem), float(np.clip(td, -30, 30)), oL, o2, float(stat == 'SC'), float(stat == 'VSC'), float(stat == 'RED')]


FN = ['log1p_gap', 'rem_frac', 'log_rem', 'tyre_age_diff', 'leader_owes_stop', 'p2_owes_stop', 'SC', 'VSC', 'RED']


def race_rows(r):
    """at-risk rows: (rem, gap, x, event) for laps 1..final-1"""
    rows = r['rows']; NLr = max(r['NL'], r['final']); out = []
    later = {}
    seen = set()
    for row in reversed(rows):
        later[row['n']] = set(seen); seen.add(row['leader'])
    for row in rows:
        n = row['n']
        if n >= r['final']: continue
        rem = NLr - n; ev = int(row['leader'] not in later[n])
        out.append((rem, row['gap'], feats(row['gap'], rem, NLr, row['ageL'] - row['age2'], row['owedL'], row['owed2'], row['stat']), ev))
    return out


RR = {r['meta']['code']: race_rows(r) for r in LAPS}


def fit_km(train):
    d = np.zeros(len(GE) - 1); n = np.zeros(len(GE) - 1); dg = np.zeros((4, len(GE) - 1)); ng = np.zeros((4, len(GE) - 1))
    for c in train:
        for rem, gap, x, ev in RR[c]:
            g = grp(rem); d[g] += ev; n[g] += 1; b = gapb(gap); dg[b, g] += ev; ng[b, g] += 1
    h = d / np.maximum(n, 1); hg = (dg + 2 * h) / (ng + 2)      # gap strata shrunk toward pooled (2 pseudo-laps)
    return dict(h=h, hg=hg, n=n, d=d, ng=ng, dg=dg)


def fit_logit(train, lam=1.):
    X = np.array([x for c in train for _, _, x, _ in RR[c]]); y = np.array([ev for c in train for *_, ev in RR[c]], float)
    mu, sd = X.mean(0), X.std(0); sd = np.where(sd > 1e-9, sd, 1.); Z = np.column_stack([np.ones(len(X)), (X - mu) / sd]); b = np.zeros(Z.shape[1])
    b[0] = math.log(max(y.mean(), 1e-4) / (1 - max(y.mean(), 1e-4)))
    for _ in range(50):
        p = 1 / (1 + np.exp(-Z @ b)); g = Z.T @ (p - y) + lam * np.r_[0, b[1:]]; H = (Z * (p * (1 - p))[:, None]).T @ Z + lam * np.diag(np.r_[0, np.ones(len(b) - 1)])
        s = np.linalg.solve(H, g); b -= s
        if abs(s).max() < 1e-8: break
    return dict(b=b, mu=mu, sd=sd, n=len(y), events=int(y.sum()))


def h_logit(th, x):
    z = th['b'][0] + ((np.asarray(x) - th['mu']) / th['sd']) @ th['b'][1:]; return 1 / (1 + np.exp(-z))


def predict(row, NL, km, lg):
    """P(current leader wins) from lap row under KM, KM-gap, logistic (declared projection rule) + one-lap hazards"""
    rem = NL - row['n']
    if rem <= 0: return dict(km=1., kmg=1., logit=1., h_km=0., h_logit=0.)
    rems = np.arange(rem, 0, -1); gi = [grp(q) for q in rems]; b = gapb(row['gap'])
    pkm = float(np.prod(1 - km['h'][gi])); pkg = float(np.prod(1 - km['hg'][b, gi]))
    half = math.ceil(rem / 2); td = row['ageL'] - row['age2']
    xs = [feats(row['gap'], q, NL, td, row['owedL'] if k < half else 0, row['owed2'] if k < half else 0, row['stat'] if k == 0 else 'GREEN') for k, q in enumerate(rems)]
    hl = h_logit(lg, np.array(xs)); return dict(km=pkm, kmg=pkg, logit=float(np.prod(1 - hl)), h_km=float(km['h'][gi[0]]), h_logit=float(hl[0]))


def bll(p, y): p = min(max(p, 1e-4), 1 - 1e-4); return -(y * math.log(p) + (1 - y) * math.log(1 - p))


def main():
    res = dict(n_races_lap_data=len(LAPS), n_dry=len(DRY), leader_last_vs_winner=[(r['meta']['code'], r['leader_last'], r['winner']) for r in LAPS if r['leader_last'] != r['winner']])
    # ---------------- (2) descriptive full-sample hazard (in-sample, for the table) + logistic coefficients on 2023-25
    hist = [r['meta']['code'] for r in DRY if r['meta']['year'] <= 2025]
    km_all = fit_km(hist); lg_all = fit_logit(hist)
    res['km_2023_25'] = dict(groups=[f'{GE[i]}' + (f'-{GE[i + 1] - 1}' if GE[i + 1] - 1 != GE[i] else '') for i in range(len(GE) - 1)], h=km_all['h'], n=km_all['n'], events=km_all['d'],
                             h_by_gap={f'{GAPB[b]}-{GAPB[b + 1]}s': km_all['dg'][b] / np.maximum(km_all['ng'][b], 1) for b in range(4)}, n_by_gap={f'{GAPB[b]}-{GAPB[b + 1]}s': km_all['ng'][b] for b in range(4)})
    res['logit_2023_25'] = dict(features=FN, coef_std=lg_all['b'][1:], intercept=lg_all['b'][0], n=lg_all['n'], events=lg_all['events'], mu=lg_all['mu'], sd=lg_all['sd'])
    # ---------------- rolling evaluation on dry 2024-2025 history races (no market): fit on all earlier dry races
    roll = []
    for r in DRY:
        if r['meta']['year'] not in (2024, 2025): continue
        tr = [q['meta']['code'] for q in DRY if q['ord'] < r['ord']]; km = fit_km(tr); lg = fit_logit(tr); NL = max(r['NL'], r['final'])
        L = {k: [] for k in ('km', 'kmg', 'logit')}; yv = []; P = {k: [] for k in L}
        for row in r['rows']:
            y = float(row['leader'] == r['winner']); pp = predict(row, NL, km, lg)
            for k in L: L[k].append(bll(pp[k], y)); P[k].append(pp[k])
            yv.append(y)
        roll.append(dict(code=r['meta']['code'], ll={k: float(np.mean(v)) for k, v in L.items()}, p=P, y=yv))
    res['rolling_2024_25'] = dict(n=len(roll), ll={k: boot([z['ll'][k] for z in roll]) for k in ('km', 'kmg', 'logit')},
                                  logit_minus_km=boot([z['ll']['logit'] - z['ll']['km'] for z in roll]), logit_minus_kmg=boot([z['ll']['logit'] - z['ll']['kmg'] for z in roll]))
    # ---------------- 18 races with market
    per = {}; cal = []
    for c in R18:
        d = LD[c]; r = BYC[c]; tr = [q['meta']['code'] for q in DRY if q['ord'] < r['ord'] and q['meta']['code'] != 'UNIS']
        km = fit_km(tr); lg = fit_logit(tr); NL = d['NL']; rows = d['lap_rows']; out = []
        for t, n in enumerate(d['n']):
            j = d['leader'][t]
            if j < 0 or n not in rows: continue
            row = rows[n]; pp = predict(row, NL, km, lg); y = float(j == d['w'])
            o = dict(n=int(n), frac=float(n / NL), rem=int(NL - n), y=y, pa=float(d['pa'][t, j]), mid=float(d['mid'][t, j]), bid1=float(d['bid1'][t, j]), ask1=float(d['ask1'][t, j]), gap=row['gap'], stat=row['stat'], **pp)
            for k, v in d['models'].items(): o[k] = float(v[t, j])
            # drift: next lap same leader
            if t + 1 < len(d['n']) and d['leader'][t + 1] == j and d['n'][t + 1] == n + 1: o['dlogp'] = math.log(max(d['pa'][t + 1, j], 1e-4)) - math.log(max(d['pa'][t, j], 1e-4))
            out.append(o)
        per[c] = dict(rows=out, train_n=len(tr), logit_events=lg['events'])
    MODS = ['pa', 'mid', 'km', 'kmg', 'logit', 'A3_loro', 'C1_loro', 'v2_exp', 'C1_exp']
    def race_ll(c, k, f=lambda o: True):
        v = [bll(o[k], o['y']) for o in per[c]['rows'] if k in o and np.isfinite(o[k]) and f(o)]; return float(np.mean(v)) if v else np.nan
    def race_br(c, k): v = [(o[k] - o['y']) ** 2 for o in per[c]['rows'] if k in o and np.isfinite(o[k])]; return float(np.mean(v)) if v else np.nan
    res['ll18'] = {}; res['brier18'] = {}; res['ll18_vs_pa'] = {}
    for setn, S in (('18', R18), ('13exp', [c for c in R18 if 'C1_exp' in LD[c]['models']])):
        for k in MODS:
            if any(k not in per[c]['rows'][0] for c in S): continue
            res['ll18'][f'{setn}|{k}'] = boot([race_ll(c, k) for c in S]); res['brier18'][f'{setn}|{k}'] = boot([race_br(c, k) for c in S])
            if k != 'pa': res['ll18_vs_pa'][f'{setn}|{k}'] = boot([race_ll(c, k) - race_ll(c, 'pa') for c in S])
        for lo, hi, nm in ((0, .5, 'first half'), (.5, .9, '50-90%'), (.9, 1.01, 'last 10%')):
            for k in ('km', 'kmg', 'logit', 'v2_exp', 'A3_loro'):
                if any(k not in per[c]['rows'][0] for c in S): continue
                res['ll18_vs_pa'][f'{setn}|{k}|{nm}'] = boot([race_ll(c, k, lambda o: lo <= o['frac'] < hi) - race_ll(c, 'pa', lambda o: lo <= o['frac'] < hi) for c in S])
    # calibration (pooled laps, 10 bins) for pa, logit, kmg, A3
    edges = np.array([0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0001]); res['calibration'] = {}
    for k in ('pa', 'logit', 'kmg', 'km', 'A3_loro'):
        P = np.array([o[k] for c in R18 for o in per[c]['rows']]); Y = np.array([o['y'] for c in R18 for o in per[c]['rows']]); b = np.clip(np.digitize(P, edges) - 1, 0, 9)
        res['calibration'][k] = [dict(bin=f'{edges[i]:.1f}-{min(edges[i + 1], 1):.1f}', n=int((b == i).sum()), pred=float(P[b == i].mean()) if (b == i).any() else None, obs=float(Y[b == i].mean()) if (b == i).any() else None) for i in range(10)]
    # ---------------- (1)+(4) hazards by lap-fraction bucket
    res['hazard'] = {}
    for i in range(6):
        f = lambda o: LB[i] <= o['frac'] < LB[i + 1] and o['rem'] > 0
        def lam(c, k): v = [-math.log(min(max(o[k], 1e-4), 1 - 1e-6)) / o['rem'] for o in per[c]['rows'] if f(o)]; return float(np.mean(v)) if v else np.nan
        def drift(c): v = [o['dlogp'] for o in per[c]['rows'] if f(o) and 'dlogp' in o]; return float(np.mean(v)) if v else np.nan
        def h1(c, k): v = [o[k] for o in per[c]['rows'] if f(o)]; return float(np.mean(v)) if v else np.nan
        res['hazard'][LBN[i]] = dict(lam_mkt=boot([lam(c, 'pa') for c in R18]), lam_logit=boot([lam(c, 'logit') for c in R18]), lam_km=boot([lam(c, 'km') for c in R18]), lam_kmg=boot([lam(c, 'kmg') for c in R18]),
                                     mkt_minus_logit=boot([lam(c, 'pa') - lam(c, 'logit') for c in R18]), mkt_minus_kmg=boot([lam(c, 'pa') - lam(c, 'kmg') for c in R18]),
                                     drift_mkt=boot([drift(c) for c in R18]), h1_logit=boot([h1(c, 'h_logit') for c in R18]), h1_km=boot([h1(c, 'h_km') for c in R18]),
                                     leader_win_rate=boot([np.mean([o['y'] for o in per[c]['rows'] if f(o)]) if any(f(o) for o in per[c]['rows']) else np.nan for c in R18]),
                                     mean_pa=boot([h1(c, 'pa') for c in R18]), mean_logit=boot([h1(c, 'logit') for c in R18]))
    res['hazard_constant'] = dict(lam_mkt=boot([np.mean([-math.log(min(max(o['pa'], 1e-4), 1 - 1e-6)) / o['rem'] for o in per[c]['rows'] if o['rem'] > 0]) for c in R18]),
                                  lam_logit=boot([np.mean([-math.log(min(max(o['logit'], 1e-4), 1 - 1e-6)) / o['rem'] for o in per[c]['rows'] if o['rem'] > 0]) for c in R18]),
                                  drift_mkt=boot([np.mean([o['dlogp'] for o in per[c]['rows'] if 'dlogp' in o]) for c in R18]),
                                  realised_perm_loss_per_lap=float(np.mean([ev for c in R18 for *_, ev in RR[c]])))
    # ---------------- (4) tradable gap: rule on the logistic (and KM-gap) survival probability
    res['trade'] = {}
    for key in ('logit', 'kmg'):
        for mode in ('first', 'per_bucket'):
            pnl_r = []; bets = []
            for c in R18:
                done = set(); tot = 0.
                for o in per[c]['rows']:
                    if o['n'] < 1: continue
                    a, bd = o['ask1'], o['bid1']
                    if not (np.isfinite(a) and np.isfinite(bd)) or a - bd > .10 + 1e-9: continue
                    bk = int(np.digitize(o['frac'], LB) - 1)
                    for side, p, cpx in ((1, o[key], a), (-1, 1 - o[key], 1 - bd)):
                        tag = (side,) if mode == 'first' else (side, bk)
                        if tag in done or not (.01 <= cpx <= .99): continue
                        if p - cpx - fee(cpx) > .02:
                            win = o['y'] if side > 0 else 1 - o['y']; pl = 10 * (win - cpx - fee(cpx)) / (cpx + fee(cpx)); tot += pl; done.add(tag)
                            bets.append(dict(race=c, n=o['n'], frac=o['frac'], side=side, price=cpx, p=p, win=win, pnl=pl))
                pnl_r.append(tot)
            res['trade'][f'{key}|{mode}'] = dict(pnl_per_race=boot(pnl_r), n_bets=len(bets), hit=float(np.mean([b['win'] for b in bets])) if bets else None,
                                                 yes_bets=sum(b['side'] > 0 for b in bets), no_bets=sum(b['side'] < 0 for b in bets),
                                                 pnl_yes=float(sum(b['pnl'] for b in bets if b['side'] > 0)), pnl_no=float(sum(b['pnl'] for b in bets if b['side'] < 0)),
                                                 late_yes=dict(n=sum(1 for b in bets if b['side'] > 0 and b['frac'] >= .5), pnl=float(sum(b['pnl'] for b in bets if b['side'] > 0 and b['frac'] >= .5))),
                                                 bets=bets)
    (CACHE / 'partC_per.pkl').write_bytes(pickle.dumps(dict(per=per, roll=roll)))
    jdump(res, HERE / 'partC.json')
    print('dry races', len(DRY), 'mismatch', res['leader_last_vs_winner'])
    print('KM h by rem group', np.round(km_all['h'], 4), 'n', km_all['n'].astype(int))
    print('logit coef (std)', dict(zip(FN, np.round(lg_all['b'][1:], 3))), 'events', lg_all['events'], 'n', lg_all['n'])
    print('rolling 24-25', {k: fmt(v) for k, v in res['rolling_2024_25']['ll'].items()}, 'logit-km', fmt(res['rolling_2024_25']['logit_minus_km']))
    for k, v in res['ll18'].items(): print('LL', k, fmt(v), ' vs pa', fmt(res['ll18_vs_pa'].get(k)))
    for k, v in res['ll18_vs_pa'].items():
        if k.count('|') == 2: print('LLsub', k, fmt(v))
    for b, v in res['hazard'].items(): print('HAZ', b, 'mkt', fmt(v['lam_mkt'], 4), 'logit', fmt(v['lam_logit'], 4), 'kmg', fmt(v['lam_kmg'], 4), 'diff', fmt(v['mkt_minus_logit'], 4), 'drift', fmt(v['drift_mkt'], 4), 'h1', fmt(v['h1_logit'], 4), 'winrate', fmt(v['leader_win_rate'], 2), 'pa', fmt(v['mean_pa'], 2), 'logitP', fmt(v['mean_logit'], 2))
    print('const', {k: (fmt(v, 4) if isinstance(v, dict) else v) for k, v in res['hazard_constant'].items()})
    for k, v in res['trade'].items(): print('TRADE', k, fmt(v['pnl_per_race'], 2), v['n_bets'], 'hit', v['hit'], 'yes', v['yes_bets'], v['pnl_yes'], 'no', v['no_bets'], v['pnl_no'], 'lateyes', v['late_yes'])
    for k, v in res['calibration'].items(): print('CAL', k, [(z['bin'], z['n'], None if z['pred'] is None else round(z['pred'], 3), None if z['obs'] is None else round(z['obs'], 3)) for z in v])


if __name__ == '__main__': main()
