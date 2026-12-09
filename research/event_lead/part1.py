"""Part 1: lead table, false alarms, hazard model. Output part1.json, cache/hazard.pkl"""
import os
for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[k] = '4'
from sig import *
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
O = load_all(); OUT = {}; RG = np.random.default_rng(598)
EV = [e for o in O for e in o['ev']]; PR = [e for e in EV if e['prev'] == 'GREEN']; byk = {o['z']['key']: o for o in O}
ok_b = lambda o: o['hasb']
OUT['counts'] = dict(races=len(O), events=len(EV), primary=len(PR), by_type={s: sum(e['s'] == s for e in EV) for s in ('SC', 'VSC', 'RED')}, primary_by_type={s: sum(e['s'] == s for e in PR) for s in ('SC', 'VSC', 'RED')}, primary_by_year={y: sum(e['year'] == y for e in PR) for y in (2023, 2024, 2025, 2026)},
                     escalations={f'{a}->{b}': sum(e['prev'] == a and e['s'] == b for e in EV) for a in ('SC', 'VSC', 'RED') for b in ('SC', 'VSC', 'RED') if any(e['prev'] == a and e['s'] == b for e in EV)},
                     lap1_2min=sum(e['t'] - byk[e['key']]['T0'] < 120 for e in PR), races_no_pit=[o['z']['id'] for o in O if not o['haspit']], races_no_car=[o['z']['id'] for o in O if not o['hasb']], races_no_weather=[o['z']['id'] for o in O if not len(o['weather'])], races_no_radio=[o['z']['id'] for o in O if not o['n_radio']], green_hours=sum(b - a for o in O for a, b in green(o)) / 3600)


def comb(o, names): return np.sort(np.concatenate([o['raw'][n] for n in names]))


def series(o, n): return comb(o, LEADSET) if n == 'ANY_LEADSET' else comb(o, ['a1_yellow', 'a2_dbl_yellow']) if n == 'YELLOW_any' else comb(o, ['b_slow_car', 'c2_lap_overdue']) if n == 'CAR_any' else combo(o) if n == 'DY_AND_SLOW' else o['raw'][n]


def combo(o):
    """double yellow or stopped message and slow car within 60 s of one another: fires at the later"""
    A = comb(o, ['a2_dbl_yellow', 'a3_stopped', 'a5_debris_rec']); B = comb(o, ['b_slow_car', 'c2_lap_overdue']); return np.array(sorted(max(a, b) for a in A for b in B if abs(a - b) <= 60))


def control(o, w=300.):
    """green time with no event declared in the next w seconds"""
    et = sorted(e['t'] for e in o['ev']); out = []
    for a, b in green(o):
        n = [t for t in et if t >= b - 1e-6]; stop = min(b, (n[0] - w) if n else b)
        if stop > a: out.append((a, stop))
    return out


NAMES = SIGS + ['YELLOW_any', 'CAR_any', 'DY_AND_SLOW', 'ANY_LEADSET']; need_b = ('b_slow_car', 'CAR_any', 'DY_AND_SLOW', 'ANY_LEADSET'); need_w = ('d1_rain_on',); need_r = ('d2_radio',)


def avail(o, n): return (o['hasb'] if n in need_b else True) and (len(o['weather']) > 0 if n in need_w else True) and (o['n_radio'] > 0 if n in need_r else True)


def one(n, events, lag=0.):
    lead120, lead300, first300, has60 = [], [], [], []; N = 0
    for e in events:
        o = byk[e['key']]
        if not avail(o, n): continue
        N += 1; s = series(o, n) + lag; lo = max(e['t'] - 300, e['lastg'] if e['lastg'] else o['T0']); w = s[(s >= lo) & (s < e['t'])]
        lead300.append(e['t'] - w[0] if len(w) else np.nan); w2 = w[w >= e['t'] - 120]; lead120.append(e['t'] - w2[0] if len(w2) else np.nan); has60.append(bool((w >= e['t'] - 60).any()))
    q = lambda x: [round(float(v), 1) for v in np.nanpercentile(x, [50, 25, 75])] if np.isfinite(x).any() else [None] * 3
    l3, l1 = np.array(lead300), np.array(lead120); r = dict(n=N, share300=float(np.isfinite(l3).mean()), share120=float(np.isfinite(l1).mean()), share60=float(np.mean(has60)), lead120_med_iqr=q(l1), lead300_med_iqr=q(l3), share_lead_ge10=float((l1 >= 10).mean()), share_lead_ge30=float((l1 >= 30).mean()))
    return r


def fa(n, boot=True):
    R = []
    for o in O:
        if not avail(o, n): continue
        s = series(o, n); fires = merge(s); C = control(o); hrs = sum(b - a for a, b in C) / 3600; k = sum(((fires >= a) & (fires < b)).sum() for a, b in C)
        win = hit = 0
        for a, b in C:
            for x in np.arange(a, b - 300 + 1e-6, 300): win += 1; hit += bool(((s >= x) & (s < x + 300)).any())
        g = green(o); et = np.array(sorted(e['t'] for e in o['ev'] if e['prev'] == 'GREEN')); fg = [t for a, b in g for t in fires if a <= t < b]; tp = sum(bool(((et > t) & (et <= t + 120)).any()) for t in fg); R.append((k, hrs, win, hit, len(fg), tp))
    R = np.array(R, float); f = lambda S: (S[:, 0].sum() / S[:, 1].sum(), S[:, 3].sum() / S[:, 2].sum(), S[:, 5].sum() / max(1, S[:, 4].sum())); p = f(R); B = np.array([f(R[RG.integers(0, len(R), len(R))]) for _ in range(2000)]); ci = np.percentile(B, [2.5, 97.5], 0).T.round(3).tolist()
    return dict(fa_per_hour=float(p[0]), fa_ci=ci[0], ctrl_window_share=float(p[1]), ctrl_ci=ci[1], precision120=float(p[2]), prec_ci=ci[2], green_alarms=int(R[:, 4].sum()), control_hours=float(R[:, 1].sum()))


OUT['signals'] = {n: one(n, PR) | fa(n) for n in NAMES}
OUT['signals_by_type'] = {s: {n: one(n, [e for e in PR if e['s'] == s]) for n in NAMES} for s in ('SC', 'VSC', 'RED')}
OUT['signals_2026'] = {n: one(n, [e for e in PR if e['year'] == 2026]) for n in NAMES}
OUT['signals_excl_lap1'] = {n: one(n, [e for e in PR if e['t'] - byk[e['key']]['T0'] >= 120]) for n in NAMES}
OUT['escalation_signals'] = {n: one(n, [e for e in EV if e['prev'] != 'GREEN']) for n in ('a2_dbl_yellow', 'a5_debris_rec', 'b_slow_car', 'a6_rain_grip')}
same = [sum(bool((np.abs(byk[e['key']]['raw'][n] - e['t']) <= 1).any()) for e in PR) / len(PR) for n in ('a1_yellow', 'a2_dbl_yellow')]; OUT['yellow_within_1s_of_declaration'] = same
# one-row-per-event table
rows = []
for e in EV:
    o = byk[e['key']]; r = dict(race=e['race'], type=e['s'], prev=e['prev'], t=iso(e['t']), since_T0=round(e['t'] - o['T0']))
    for n in SIGS:
        s = o['raw'][n]; lo = max(e['t'] - 300, e['lastg'] or o['T0']); w = s[(s >= lo) & (s < e['t'])]; r[n + '_first300'] = round(e['t'] - w[0], 1) if len(w) else ''; w2 = w[w >= e['t'] - 120]; r[n + '_first120'] = round(e['t'] - w2[0], 1) if len(w2) else ''
    rows.append(r)
import csv
with open(EL / 'events.csv', 'w', newline='', encoding='utf8') as f: w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)

# ---------------------------------------------------------------- hazard
H_SIG = [s for s in SIGS]
def grid(o, lag=0., hor=120):
    X, y, t_, gp = [], [], [], []; et = np.array(sorted(e['t'] for e in o['ev'] if e['prev'] == 'GREEN')); S = {k: o['raw'][k] + lag for k in H_SIG}; W = o['weather']; NL = len(o['leader'])
    st = np.array([(a + lag, b + lag) for _, a, b in o['stop']]).reshape(-1, 2)
    for a, b in green(o):
        for t in np.arange(np.ceil(a / 10) * 10, b, 10):
            f = []
            for k in H_SIG:
                s = S[k]; i60, i180, it = np.searchsorted(s, [t - 60, t - 180, t], 'right'); i60 = max(i60, np.searchsorted(s, a)) if k not in ('d1_rain_on',) else i60; i180 = max(i180, np.searchsorted(s, a)); f += [float(it > i60), float(min(i60, it) > i180)]
            lap = int((o['leader'] <= t).sum()); nstop = min(2, int(((st[:, 0] <= t) & (st[:, 1] >= t) & (t - st[:, 0] < 300)).sum())); j = np.searchsorted(W[:, 0], t - lag, 'right') - 1
            f += [nstop, float(lap < 1), float(1 <= lap < 3), lap / NL, float(j >= 0 and W[j, 1] > 0), float(t - a < 120 and a > o['T0'] + 1)]
            X.append(f); y.append(float(((et > t) & (et <= t + hor)).any())); t_.append(t)
    return np.array(X, float), np.array(y), np.array(t_)


FN = [f'{k}_{w}' for k in H_SIG for w in ('60', '60_180')] + ['nstop', 'lap1', 'lap2_3', 'frac', 'wet', 'restart2min']
def cols(kind):
    base = ['lap1', 'lap2_3', 'frac', 'wet', 'restart2min']
    if kind == 'full': return list(range(len(FN)))
    if kind == 'rc': return [i for i, n in enumerate(FN) if n[0] == 'a' or n in base]
    if kind == 'car': return [i for i, n in enumerate(FN) if n[0] in 'bc' or n == 'nstop' or n in base]
    return [FN.index(n) for n in base]


def run(lag, kind='full', hor=120):
    G = [grid(o, lag, hor) for o in O if o['hasb']]; OO = [o for o in O if o['hasb']]; yr = np.array([o['z']['year'] for o in OO]); P = [None] * len(G); ci = cols(kind)
    for Y in (2023, 2024, 2025, 2026):
        tr = [i for i in range(len(G)) if yr[i] != Y]; X = np.vstack([G[i][0][:, ci] for i in tr]); y = np.concatenate([G[i][1] for i in tr]); m, s = X.mean(0), X.std(0) + 1e-9
        lr = LogisticRegression(C=1., max_iter=2000).fit((X - m) / s, y)
        for i in range(len(G)):
            if yr[i] == Y: P[i] = lr.predict_proba((G[i][0][:, ci] - m) / s)[:, 1]
    y = np.concatenate([g[1] for g in G]); p = np.concatenate(P); ids = np.repeat(np.arange(len(G)), [len(g[1]) for g in G]); base = y.mean()
    r = dict(n=len(y), pos=int(y.sum()), base=float(base), auc=float(roc_auc_score(y, p)), ap=float(average_precision_score(y, p)), brier=float(((p - y) ** 2).mean()), brier_base=float(base * (1 - base)))
    r['brier_skill'] = 1 - r['brier'] / r['brier_base']; idx = [np.where(ids == i)[0] for i in range(len(G))]; b = []
    for _ in range(500):
        q = np.concatenate([idx[i] for i in RG.integers(0, len(G), len(G))])
        if y[q].any(): b.append(roc_auc_score(y[q], p[q]))
    r['auc_ci'] = np.percentile(b, [2.5, 97.5]).tolist(); r['auc_by_year'] = {}
    for Y in (2023, 2024, 2025, 2026):
        m = np.isin(ids, np.where(yr == Y)[0]); r['auc_by_year'][Y] = float(roc_auc_score(y[m], p[m]))
    m1 = np.concatenate([g[0][:, FN.index('lap1')] + g[0][:, FN.index('lap2_3')] for g in G]) == 0; r['auc_after_lap3'] = float(roc_auc_score(y[m1], p[m1]))
    lo = np.log(np.clip(p, 1e-5, 1 - 1e-5) / (1 - np.clip(p, 1e-5, 1 - 1e-5)))[:, None]; c = LogisticRegression(C=1e6).fit(lo, y); r['cal_slope'], r['cal_int'] = float(c.coef_[0, 0]), float(c.intercept_[0])
    ed = [0, .01, .02, .04, .07, .1, .2, .3, .5, 1.0001]; r['calibration'] = [dict(lo=a, hi=b, n=int(((p >= a) & (p < b)).sum()), pred=float(p[(p >= a) & (p < b)].mean()), obs=float(y[(p >= a) & (p < b)].mean())) for a, b in zip(ed, ed[1:]) if ((p >= a) & (p < b)).any()]
    qd = np.quantile(p, np.linspace(0, 1, 11)); dec = np.clip(np.searchsorted(qd, p, 'right') - 1, 0, 9); r['deciles'] = [dict(pred=float(p[dec == k].mean()), obs=float(y[dec == k].mean())) for k in range(10) if (dec == k).any()]
    # operational: upward crossings, 60 s merge
    ops = {}
    for th in (.1, .2, .3, .5):
        al = tp = 0; hit = set(); leads = []; hrs = 0; ne = 0
        for o, g, pp in zip(OO, G, P):
            t = g[2]; cr = merge(t[pp >= th]); et = [e['t'] for e in o['ev'] if e['prev'] == 'GREEN']; ne += len(et); hrs += len(t) / 360
            for c in cr:
                n = [e for e in et if c < e <= c + 120]; al += 1; tp += bool(n)
            for e in et:
                w = t[(pp >= th) & (t < e) & (t >= e - 120)]
                if len(w): leads.append(e - w[0])
        ops[str(th)] = dict(alarms=al, true=tp, precision=tp / max(1, al), events=ne, caught=len(leads), recall=len(leads) / ne, lead_med_iqr=[round(float(x), 1) for x in np.percentile(leads, [50, 25, 75])] if leads else None, fa_per_hour=(al - tp) / hrs)
    r['ops'] = ops; return r, dict(zip([o['z']['key'] for o in OO], [(g[2], pp) for g, pp in zip(G, P)]))


OUT['hazard'] = {}
for nm, lag, kind, hor in (('full_lag0', 0., 'full', 120), ('full_lag5', 5., 'full', 120), ('rc_only_lag5', 5., 'rc', 120), ('car_only_lag5', 5., 'car', 120), ('context_only', 0., 'ctx', 120), ('POSTHOC_full_lag5_horizon30s', 5., 'full', 30), ('POSTHOC_full_lag5_horizon60s', 5., 'full', 60)):
    OUT['hazard'][nm], pr = run(lag, kind, hor); print(nm, {k: OUT['hazard'][nm][k] for k in ('auc', 'auc_ci', 'ap', 'brier_skill', 'cal_slope', 'auc_after_lap3')}, flush=True)
    if nm == 'full_lag5': (CA / 'hazard.pkl').write_bytes(pickle.dumps(pr))
(EL / 'part1.json').write_text(json.dumps(OUT, indent=1), 'utf8'); print(json.dumps(OUT['counts']))
for n, r in OUT['signals'].items(): print(f"{n:14s} n={r['n']} s300={r['share300']:.2f} s120={r['share120']:.2f} s60={r['share60']:.2f} lead120={r['lead120_med_iqr']} lead300={r['lead300_med_iqr']} FA/h={r['fa_per_hour']:.2f}{r['fa_ci']} ctrl={r['ctrl_window_share']:.3f} prec={r['precision120']:.3f} {r['prec_ci']}")
