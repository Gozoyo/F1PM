"""Arm B state table. ONE causal feature function for 2023-25 (training) and 2026 (serving).

features(X, T) -> array (drivers, len(RAW)): state of every car at epoch second T, in the order X['DN']. X is a race-input dict in the
                  inrace_mc.load structure (panel.loadX(code) for 2026, hist_X(id) for 2023-25). Only records time-stamped <= T are used
                  (test: leak_test.py compares with features(M.truncate(X, T), T)). No driver identity, no market, no session_result.
table(c)       -> dict(id, G, AC, w, R(minutes, drivers, RAW), stat, lap, frac, NL) for a 2026 code or a 2023-25 id; minutes G are M.minutes(X),
                  identical to panel.load(c)['G'] for 2026. Cached in arms/B/cache/tab_<c>.pkl.
logit_X(R), gbm_X(R), base_X(R) -> design arrays (.., features) derived from RAW only (within-minute operations).
RAW columns (gaps in s): see RAW below. eff = gap with owed stops priced at today's pit loss for the current status (leader of eff = 0)."""
import os
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(_k, '1')
import sys; from pathlib import Path; B = Path(__file__).resolve().parent; sys.path.insert(0, str(B.parents[1] / 'core'))
import panel as Q, hist as H, numpy as np, pickle, re, warnings
from panel import M
warnings.filterwarnings('ignore', message='All-NaN slice')
BC = B / 'cache'; BC.mkdir(exist_ok=True)
RAW = ['run', 'rank', 'gap', 'ahead', 'behind', 'rem', 'fr', 'soft', 'med', 'hard', 'age', 'stops', 'owed', 'inpit', 'GREEN', 'SC', 'VSC', 'RED', 'loss', 'gpos', 'qgap',
       'pace', 'pace5', 'nclean', 'eff', 'effrank', 'eff2', 'need', 'leadlap', 'statage']
IX = {k: i for i, k in enumerate(RAW)}; FAC = dict(GREEN=1., SC=.5, VSC=.55, RED=0.); LIFE = np.array([.35, .5, .65, .5])  # a-priori constants, never tuned
# scheduled distance: OpenF1 2023-25 lists a phantom extra lap at many circuits, so hist.NL (max lap number) is 1 too long there
SCHED = {'Sakhir': 57, 'Jeddah': 50, 'Melbourne': 58, 'Baku': 51, 'Miami': 57, 'Monte Carlo': 78, 'Catalunya': 66, 'Montreal': 70, 'Spielberg': 71, 'Silverstone': 52, 'Hungaroring': 70, 'Spa-Francorchamps': 44,
         'Zandvoort': 72, 'Monza': 53, 'Singapore': 62, 'Suzuka': 53, 'Lusail': 57, 'Austin': 56, 'Mexico City': 71, 'Interlagos': 71, 'Las Vegas': 50, 'Yas Marina Circuit': 58, 'Shanghai': 56, 'Imola': 63}
SPEC = {'2023_Monza_9157': 51, '2025_Spielberg_9955': 70}   # aborted start, distance cut before lights out
# excluded for data reasons: 2025 Miami has no lap start times at all; 2023 Melbourne has no pit feed and three red flags (state and finish not reconstructable)
BADID = {'2025_Miami_10033', '2023_Melbourne_7787'}
# pit-lane entry / exit relative to the start-finish line (s), used only for the six early-2023 races without a pit feed (medians of the same circuit in other years)
PITOFF = {'Sakhir': (1.7, 23), 'Jeddah': (1, 20.5), 'Melbourne': (15, 2), 'Baku': (1.3, 19.3), 'Miami': (5.5, 17), 'Monte Carlo': (23.6, .6)}


def hist_meta(): return H.list_races()


def hist_ids(years=(2023, 2024, 2025)):
    """usable dry races (INTERMEDIATE/WET share <= 5%)"""
    return [z['id'] for z in hist_meta() if z['year'] in years and z.get('wet', 1) <= .05 and z.get('maxlap') and z['id'] not in BADID]


def hist_X(id_):
    """H.loadX with work-arounds: own cache folder, pit feed rebuilt from stints if missing, scheduled laps, red-flag restart wording, missing chequered flag"""
    z = [r for r in hist_meta() if r['id'] == id_][0]; nopit = not H.path(z, 'pit').exists(); c0, p0, l0 = H.CACHE, H.path, H.list_races
    try:
        H.CACHE = BC; H.list_races = lambda: [z]
        if nopit: (BC / 'nopit.json').write_text('[]'); H.path = lambda q, n: BC / 'nopit.json' if n == 'pit' else p0(q, n)
        X = H.loadX(id_)
    finally: H.CACHE, H.path, H.list_races = c0, p0, l0
    X['NL'] = SPEC.get(id_, SCHED[z['circuit']]); X['laps'] = [l for l in X['laps'] if l['n'] <= X['NL']]
    if nopit:
        a, b = PITOFF[z['circuit']]; s = {(l['d'], l['n']): l['s'] for l in X['laps']}; X['pit'] = []
        for q in H.JJ(H.path(z, 'stints')):
            k = (q['driver_number'], q['lap_start'] or 1)
            if k[1] > 1 and k in s: X['pit'].append(dict(d=k[0], n=k[1] - 1, entry=s[k] - a, exit=s[k] + b, lane=a + b))
    if X['qbest_from_race']: X['qgap'] = np.full(len(X['DN']), 1.)
    rc = []
    for r in sorted(X['rc'], key=lambda r: r['t']):
        rc.append(r); g = re.match(r'RACE WILL RESUME AT (\d+):(\d+)(.*)', r['m'])
        if g and 'START' in g[3]:  # announced restart time = pit exit opens then (same minute past the hour in every time zone used)
            t = r['t'] - r['t'] % 3600 + 60 * int(g[2]); t += 3600 * (t < r['t'] - 120); rc += [dict(t=r['t'], m='STANDING START PROCEDURE'), dict(t=max(t, r['t'] + 1), m='PIT EXIT OPEN')]
    if not any(r['m'].startswith('CHEQ') for r in rc): rc.append(dict(t=min(l['e'] for l in X['laps'] if l['n'] == X['NL']), m='CHEQUERED FLAG'))
    X['rc'] = sorted(rc, key=lambda r: r['t']); M.prep(X); return X


def _pre(X):
    """per-race arrays (static index; every look-up below filters on time <= T)"""
    if '_B' in X: return X['_B']
    L = sorted(X['laps'], key=lambda l: l['e']); D = len(X['DN'])
    X['_B'] = dict(e=np.array([l['e'] for l in L]), s=np.array([l['s'] for l in L]), n=np.array([l['n'] for l in L]), i=np.array([X['IX'][l['d']] for l in L]), dur=np.array([l['dur'] or np.nan for l in L], float), D=D)
    return X['_B']


def features(X, T):
    P = _pre(X); D = P['D']; NL = X['NL']; F = np.zeros((D, len(RAW))); stat = M.stat_at(X, T); fin = (P['e'] <= T) & (P['s'] <= T); done = np.zeros(D, int); np.maximum.at(done, P['i'][fin], P['n'][fin]); done = np.minimum(done, NL)
    t = int(done.max()); m = (P['n'] == t + 1) & (P['s'] <= T); ts = P['s'][m].min() if m.any() else (T if t else X['T0']); frac = 0. if stat == 'RED' else float(np.clip((T - ts) / ((1.05 if stat == 'GREEN' else 1.5) * X['qbest']), 0, .95))
    rem = max(NL - t - frac, .1)
    # ---- order, gaps, running flag (same rules as inrace_mc.state, RED_FIX)
    pits = [p for p in X['pit'] if p['exit'] <= T]; inp = {p['d']: T - p['entry'] for p in X['pit'] if p['entry'] <= T < p['exit']}; ex = {(p['d'], p['n'] + 1) for p in pits}
    j = np.searchsorted(X['_ivt'], T, 'right'); gl = X['_ivt'][j - 1] if j else 0; redT = [a for a, s in X['status'] if s == 'RED' and a <= T]; run = np.ones(D, bool); pos = np.zeros(D); gap = np.full(D, np.nan)
    comp = np.full(D, 3); age = np.zeros(D); owed = np.ones(D, bool); pend = np.zeros(D); ns = np.zeros(D); late = T > X['T0'] + 90
    lanes = [p['lane'] for p in pits if 15 < p['lane'] < 45]; loss = (4 * 23.5 + (len(lanes) * np.median(lanes) if lanes else 0)) / (4 + len(lanes)) - 2; now = loss * FAC[stat]
    for i, d in enumerate(X['DN']):
        tv = X['_iv'][d]; k = np.searchsorted(tv[0], T, 'right'); last = tv[0][k - 1] if k else 0; g = tv[1][k - 1] if k else None; pos[i] = M.asof(X['_pos'][d], T, X['gpos'][i])
        if stat == 'RED': run[i] = not (late and last < redT[-1] - 75) and not (T > redT[-1] + 300 and not any(q['d'] == d and redT[-1] - 60 <= q['entry'] <= T for q in X['pit']))
        elif late and last < gl - (2.5 * X['qbest'] if pos[i] == 1 or g == 0 else 75): run[i] = False
        S = sorted((s for s in X['stints'] if s['d'] == d and (s['ls'] == 1 or s['ls'] <= done[i] or (d, s['ls']) in ex)), key=lambda s: s['ls']); ns[i] = sum(p['d'] == d for p in pits)
        if S: comp[i] = M.COMPS.index(S[-1]['c']); age[i] = S[-1]['a0'] + max(0, done[i] + 1 - S[-1]['ls'])
        owed[i] = len({s['c'] for s in S}) < 2
        if d in inp and stat != 'RED': pend[i] = now * max(0, 1 - inp[d] / 24.); age[i] = 0; owed[i] = False
        if g is not None and T > X['T0']: gap[i] = 1.03 * X['qbest'] * int(g[1:].split()[0]) if isinstance(g, str) else g
    rk = np.argsort(np.argsort(np.where(run, pos, 900 + pos), kind='stable'), kind='stable')   # 0 = leader
    gap = np.where(np.isnan(gap) | (stat == 'RED'), .5 * rk, gap); gap[rk == 0] = 0.; gap = np.minimum(np.where(run, gap, 200.), 200.)
    o = np.argsort(rk); gs = gap[o]; ah = np.zeros(D); bh = np.zeros(D); ah[o[1:]] = gs[1:] - gs[:-1]; bh[o[:-1]] = ah[o[1:]]; bh[o[-1]] = 60
    # ---- pace: clean green laps relative to the field median of the same lap number, shrunk to the qualifying gap
    ng = M.nongreen(X, T); ok = fin & (P['n'] > 1) & np.isfinite(P['dur']) & (P['n'] <= NL)
    for a, b in ng: ok &= ~((P['s'] < b) & (P['e'] > a))
    bad = [X['IX'][p['d']] * 1000 + p['n'] + q for p in X['pit'] if p['entry'] <= T for q in (0, 1)]
    if bad: ok &= ~np.isin(P['i'] * 1000 + P['n'], bad)
    i_, n_, d_ = P['i'][ok], P['n'][ok], P['dur'][ok]; pr = .6 * (X['qgap'] - np.median(X['qgap'])); sm = np.zeros(D); ct = np.zeros(D); r5 = np.zeros(D); c5 = np.zeros(D)
    if len(n_):
        Z = np.full((NL + 2, D), np.nan); Z[n_, i_] = d_; Z = Z[np.isfinite(Z).sum(1) >= 5]
        if len(Z):
            Z = Z - np.nanmedian(Z, 1)[:, None]; Z[np.abs(Z) > 4] = np.nan; fz = np.isfinite(Z); ct = fz.sum(0); sm = np.nansum(Z, 0)
            back = np.cumsum(fz[::-1], 0)[::-1]; l5 = fz & (back <= 5); r5 = np.where(l5, Z, 0).sum(0); c5 = l5.sum(0)
    pace = (sm + 6 * pr) / (ct + 6); pace5 = (r5 + 3 * pace) / (c5 + 3); lead = int(o[0])
    # ---- effective order after owed stops
    need = 1 / (1 + np.exp(-((age + rem) / NL - LIFE[comp]) / .08)); need = np.where(owed, 1., need); need = need * np.clip(rem / 4, 0, 1)
    R_ = np.where(run, 0, 1e4); eff = gap + pend + owed * now; eff2 = gap + pend + need * now; eff = eff - (eff + R_).min(); eff2 = eff2 - (eff2 + R_).min(); er = np.argsort(np.argsort(eff + R_, kind='stable'), kind='stable')
    c_ = lambda a: np.minimum(a, 200.); st = [a for a, s in X['status'] if a <= T][-1]
    col = dict(run=run, rank=rk + 1, gap=gap, ahead=c_(ah), behind=np.minimum(bh, 60), rem=rem, fr=rem / NL, soft=comp == 0, med=comp == 1, hard=comp == 2, age=age, stops=ns, owed=owed, inpit=[d in inp and stat != 'RED' for d in X['DN']], loss=loss, gpos=X['gpos'], qgap=X['qgap'],
               pace=pace - pace[lead], pace5=pace5 - pace5[lead], nclean=ct, eff=c_(eff), effrank=er + 1, eff2=c_(eff2), need=need, leadlap=t, statage=min((T - st) / 60, 20) if st else 20)
    for s in FAC: col[s] = float(stat == s)
    for k, v in col.items(): F[:, IX[k]] = v
    return F


def table(c):
    Q.unlock(c); f = BC / f'tab_{c.replace(" ", "_")}.pkl'
    if f.exists(): return pickle.loads(f.read_bytes())
    h = c[:2] == '20'; X = hist_X(c) if h else Q.loadX(c); G = M.minutes(X); R = np.array([features(X, T) for T in G])   # 2026 labels are never stored here
    o = dict(id=c, G=G, AC=X['AC'], w=X['w'] if h else None, R=R.astype('f4'), stat=np.array([M.stat_at(X, T) for T in G]), lap=R[:, 0, IX['leadlap']], frac=R[:, 0, IX['leadlap']] / X['NL'], NL=X['NL']); Q.awrite(f, o); return o


def _c(R): return {k: R[..., i].astype(float) for k, i in IX.items()}


def logit_f(R):
    """design dict for the conditional logit"""
    v = _c(R); r = np.maximum(v['rem'], .3); s = np.sqrt(r); fr = v['fr']; run = v['run']; L = (v['rank'] == 1) * 1.; E = (v['effrank'] == 1) * 1.
    g = np.minimum(v['gap'], 60) * run; e = np.minimum(v['eff'], 60) * run; e2 = np.minimum(v['eff2'], 60) * run
    rr = np.log(np.minimum(v['rank'], 15)); er = np.log(np.minimum(v['effrank'], 15)); neu = v['SC'] + v['VSC']; pj = np.clip(v['eff2'] * run + .7 * v['pace'] * v['rem'], -40, 60); lg, le, le2 = np.log1p(g), np.log1p(np.maximum(e, 0)), np.log1p(np.maximum(e2, 0)); c5 = lambda a: np.minimum(a, 6.)
    pc = np.clip(v['pace'], -1.5, 2.5); p5 = np.clip(v['pace5'], -1.5, 2.5); q = np.minimum(v['qgap'], 2); lgp = np.log(v['gpos']); cush = np.log1p(np.clip(v['behind'], 0, 40)) * L; ow, nd = v['owed'], v['need']
    return dict(notrun=1 - run, L=L, L_late=L * (1 - fr), E=E, E_late=E * (1 - fr), rr=rr, rr_fr=rr * fr, er=er, er_fr=er * fr, lg=lg, lg_fr=lg * fr, le=le, le_fr=le * fr, le2=le2, le2_fr=le2 * fr, g_s=c5(g / s), e_s=c5(e / s), e2_s=c5(e2 / s), g_r=c5(g / r), e_r=c5(e / r),
                pj_s=np.clip(pj / s, -4, 8), pj_l=np.sign(pj) * np.log1p(np.abs(pj)), pc=pc, pc_fr=pc * fr, p5=p5, p5_fr=p5 * fr, q=q, q_fr=q * fr, lgp=lgp, lgp_fr=lgp * fr, ow=ow, ow_fr=ow * fr, ow_neu=ow * neu, need=nd, need_fr=nd * fr, stops=np.minimum(v['stops'], 3),
                inpit=v['inpit'], inpit_neu=v['inpit'] * neu, soft=v['soft'], hard=v['hard'], hard_fr=v['hard'] * fr, age=v['age'] / 20, age_fr=v['age'] / 20 * fr, lg_sc=lg * v['SC'], lg_vsc=lg * v['VSC'], le_sc=le * v['SC'], le_vsc=le * v['VSC'], rr_neu=rr * neu, L_neu=L * neu, g_s_neu=c5(g / s) * neu,
                rr_red=rr * v['RED'], L_red=L * v['RED'], cush=cush, cush_late=cush * (1 - fr), cush_s=np.minimum(np.clip(v['behind'], 0, 40) / s, 6) * L)


def logit_X(R): return np.stack([np.broadcast_to(a, R.shape[:-1]) for a in logit_f(R).values()], -1)


def base_X(R):
    """baseline design: position and laps remaining only (plus retired flag)"""
    v = _c(R); fr = v['fr']; L = (v['rank'] == 1) * 1.; rr = np.log(v['rank']); P2 = (v['rank'] == 2) * 1.; return np.stack([1 - v['run'], L, L * fr, L * np.sqrt(fr), rr, rr * fr, rr * np.sqrt(fr), P2, P2 * fr], -1)


GN = ['run', 'rank', 'gap', 'ahead', 'behind', 'rem', 'fr', 'comp', 'age', 'stops', 'owed', 'inpit', 'neu', 'red', 'gpos', 'qgap', 'pace', 'pace5', 'eff', 'effrank', 'eff2', 'need', 'gs', 'es', 'e2s', 'pjs', 'agerel']
GMONO = dict(run=1, rank=-1, gap=-1, behind=1, gpos=-1, qgap=-1, pace=-1, pace5=-1, eff=-1, effrank=-1, eff2=-1, gs=-1, es=-1, e2s=-1, pjs=-1)


def gbm_X(R):
    v = _c(R); s = np.sqrt(np.maximum(v['rem'], .3)); ld = (v['rank'] == 1); v['comp'] = v['soft'] + 2 * v['med'] + 3 * v['hard']; v['neu'] = v['SC'] + v['VSC']; v['red'] = v['RED']; v['gs'] = v['gap'] / s; v['es'] = v['eff'] / s; v['e2s'] = v['eff2'] / s
    v['pjs'] = np.clip(v['eff2'] + .7 * v['pace'] * v['rem'], -40, 200) / s; v['agerel'] = v['age'] - (v['age'] * ld).sum(-1, keepdims=True); return np.stack([np.broadcast_to(v[k], v['gap'].shape) for k in GN], -1)


if __name__ == '__main__':
    from multiprocessing import Pool
    with Pool(5) as p:
        for o in p.imap(table, hist_ids() + Q.races(), chunksize=2):
            R = o['R']; w = o['w']; print(o['id'], R.shape, 'NL', o['NL'], 'maxlap', int(o['lap'].max()), {s: int((o['stat'] == s).sum()) for s in set(o['stat'])}, '' if w is None else f"winner notrun {1 - R[:, w, 0].mean():.2f} winner final rank {int(R[-1, w, 1])} gap {R[-1, w, 2]:.1f}", 'run end', int(R[-1, :, 0].sum()), 'owed end', int((R[-1, :, IX['owed']] * R[-1, :, 0]).sum()), 'nan', int(np.isnan(R).sum()), flush=True)
