"""Exp 3: where/why the T1 model beats Kalshi. Uses form/preds.pkl (T1 predictions, T1 quotes). Writes results.json, csv tables."""
import os
for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[k] = '1'
import sys; sys.dont_write_bytecode = True
from pathlib import Path
H = Path(__file__).resolve().parent; R2 = H.parent; REV = R2.parent
sys.path[:0] = [str(R2 / 'form'), str(REV / 'inrace_v3' / 'core')]
import numpy as np, pandas as pd, pickle, json, math
import data as DT, pl as P
B = 10000; SEED = 598
Z = pickle.loads((R2 / 'form' / 'preds.pkl').read_bytes()); D, PR, MK, idx, BEST = Z['D'], Z['PR'], Z['MK'], Z['idx'], Z['best']; I26 = list(MK); BESTN = f'BEST({BEST})'
STREET = {'AUS', 'MIA', 'CAN', 'MON', 'AZE', 'SIN', 'LASV'}; POST = ['MEX', 'BRAZ', 'LASV', 'QATA']


def boot(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]; n = len(x)
    if n == 0: return dict(n=0)
    m = x[np.random.default_rng(SEED).integers(0, n, (B, n))].mean(1); return dict(n=n, mean=float(x.mean()), lo=float(np.quantile(m, .025)) if n > 1 else None, hi=float(np.quantile(m, .975)) if n > 1 else None, wins=int((x < 0).sum()))


def verdict(b):
    if b['n'] < 2: return 'no evidence'
    if b['n'] >= 8 and (b['hi'] < 0 or b['lo'] > 0): return 'strong (model better)' if b['hi'] < 0 else 'strong (market better)'
    if b['n'] >= 4 and abs(b['mean']) >= .10 and (b['wins'] / b['n'] >= 2 / 3 if b['mean'] < 0 else b['wins'] / b['n'] <= 1 / 3): return 'weak (model better)' if b['mean'] < 0 else 'weak (market better)'
    return 'no evidence'


def pbin(p):
    """Poisson-binomial pmf"""
    f = np.array([1.])
    for q in p: f = np.convolve(f, [1 - q, q])
    return f


def pb_test(wins, p): f = pbin(np.clip(p, 0, 1)); o = f[wins]; return float(min(1., f[f <= o + 1e-12].sum()))
def wilson(k, n): z = 1.96; c = (k + z * z / 2) / (n + z * z); h = z * math.sqrt(k * (n - k) / n + z * z / 4) / (n + z * z); return c - h, c + h
def fee(p): return math.ceil(round(.07 * p * (1 - p) * 100, 9)) / 100
def pool(a, b): u = .5 * np.log(a) + .5 * np.log(b); return P.soft(u)


# ---------------------------------------------------------------- slot frequency benchmark (2023-25)
def slotbin(s): s = int(round(s)); return 0 if s == 1 else 1 if s == 2 else 2 if s == 3 else 3 if s <= 6 else 4
BINS = ['P1', 'P2', 'P3', 'P4-6', 'P7+']
hist = [r for r in D if r['year'] < 2026]; cnt = np.zeros(30)
for r in hist: cnt[int(round(r['slot'][r['w']]))] += 1
fr = {1: (cnt[1] + 1) / (len(hist) + 1)}


def slotprob(r):
    """2023-25 winner frequency by quali slot, 1 pseudo-win spread over slots; slots 4-6 and 7+ share their mass"""
    n = len(r['slot']); w = np.zeros(n); b = np.array([slotbin(s) for s in r['slot']]); c = [cnt[1], cnt[2], cnt[3], cnt[4:7].sum(), cnt[7:].sum()]
    for k in range(5): m = b == k; w[m] = (c[k] + .2) / max(m.sum(), 1)
    return w / w.sum()


rows = []
for i in I26:
    r = D[i]; m = MK[i]; w = r['w']; sl = np.array(r['slot']); gr = {d: g for d, g in r['grid'].items()}; og = [gr.get(d) for d in r['nums']]; pen = any(og[k] is not None and int(round(sl[k])) != og[k] for k in range(len(sl)) if sl[k] <= 6)
    fav = int(np.argmax(m['pa'])); g = sorted(r['gapv'][k] for k in range(len(sl)) if sl[k] <= 3); gp = [r['gapv'][k] for k in range(len(sl)) if int(sl[k]) == 2][0]
    o = dict(race=r['code'], winner=r['ac'][w], win_team=r['team'][w], win_slot=sl[w], win_grid=og[w], pole=r['ac'][0], pole_team=r['team'][0], fav=r['ac'][fav], fav_is_pole=fav == 0, fav_price=float(m['mid'][fav]), fav_pa=float(m['pa'][fav]), gap12=gp, penalty_top6=pen, sprint=r['sprint'], street=r['code'] in STREET, wet=r['wet'] > .05, half='early' if I26.index(i) < 11 else 'late', quote_age=m['age_min'], over=m['over'],
             mkt_add=-np.log(m['pa'][w]), mkt_prop=-np.log(m['pm'][w]), p_mkt=m['pa'][w])
    for v, nm in (('B0', 'B0'), ('B0_26', 'B0_26'), (BEST, BESTN)):
        if i in PR[v]: p = PR[v][i]; o.update({nm: -np.log(p[w]), f'd_{nm}': -np.log(p[w]) + np.log(m['pa'][w]), f'dp_{nm}': -np.log(p[w]) + np.log(m['pm'][w]), f'pool_{nm}': -np.log(pool(m['pa'], p)[w]) + np.log(m['pa'][w]), f'p_{nm}': p[w], f'ppole_{nm}': p[0]})
    o['pole_mkt'] = m['pa'][0]; q = slotprob(r); o['d_slot'] = -np.log(q[w]) + np.log(m['pa'][w]); o['d_slotpool'] = -np.log(pool(m['pa'], q)[w]) + np.log(m['pa'][w]); rows.append(o)
T = pd.DataFrame(rows); T.to_csv(H / 'per_race.csv', index=False)
OUT = dict(best=BEST, n=len(T)); summ = {}
for nm, sub in (('all22', T), ('races6plus', T.iloc[5:]), ('through_Austin_18', T[~T.race.isin(POST)]), ('post_Austin_4', T[T.race.isin(POST)])):
    s = dict(mkt_add=float(sub.mkt_add.mean()), mkt_prop=float(sub.mkt_prop.mean()))
    for v in ('B0', 'B0_26', BESTN):
        if sub[v].notna().any(): s[v] = dict(ll=float(sub[v].mean()), vs_add=boot(sub[f'd_{v}']), vs_prop=boot(sub[f'dp_{v}']), pool_vs_add=boot(sub[f'pool_{v}']))
    s['slot_only'] = dict(vs_add=boot(sub.d_slot), pool_vs_add=boot(sub.d_slotpool)); summ[nm] = s
OUT['summary'] = summ

# ---------------------------------------------------------------- 2. calibration by slot
cal = []
for basis in ('quali', 'grid'):
    for k, bn in enumerate(BINS):
        a = {}; W = D
        def slots(r):
            if basis == 'quali': return np.array([slotbin(s) for s in r['slot']])
            g = [r['grid'].get(d) for d in r['nums']]; return np.array([slotbin(x) if x else 4 for x in g])
        h = [int(slots(r)[r['w']] == k) for r in W if r['year'] < 2026 and (basis == 'quali' or r['grid'])]; n26 = [int(slots(D[i])[D[i]['w']] == k) for i in I26]; pr = {q: [float(MK[i][q][slots(D[i]) == k].sum()) for i in I26] for q in ('pa', 'pm', 'mid')}
        lo, hi = wilson(sum(h), len(h)); lo26, hi26 = wilson(sum(n26), len(n26)); pn = []
        for i in I26:
            s = 0.; nb = 0; r = D[i]; m = MK[i]
            for j in np.where(slots(r) == k)[0]:
                a_ = m['ask'][j]
                if np.isfinite(a_) and .02 <= a_ <= .98: s += (1. if j == r['w'] else 0.) - a_ - fee(a_); nb += 1
            pn.append((s, nb, sum(m['ask'][j] for j in np.where(slots(r) == k)[0] if np.isfinite(m['ask'][j]) and .02 <= m['ask'][j] <= .98)))
        stake = sum(x[2] for x in pn); b = boot([x[0] for x in pn])
        mdl = {v: float(np.mean([PR[v][i][slots(D[i]) == k].sum() for i in I26 if i in PR[v]])) for v in ('B0', BEST)}
        cal.append(dict(basis=basis, slot=bn, hist_wins=sum(h), hist_n=len(h), hist_rate=float(np.mean(h)), hist_lo=lo, hist_hi=hi, wins26=sum(n26), n26=len(n26), rate26=float(np.mean(n26)), lo26=lo26, hi26=hi26, rate_2326=float((sum(h) + sum(n26)) / (len(h) + len(n26))), price_mid=float(np.mean(pr['mid'])), price_prop=float(np.mean(pr['pm'])), price_add=float(np.mean(pr['pa'])), exp_wins26_add=float(np.sum(pr['pa'])), p_poisbin_add=pb_test(sum(n26), pr['pa']), p_poisbin_prop=pb_test(sum(n26), pr['pm']), B0_mean=mdl['B0'], best_mean=mdl[BEST], buy_pnl_per_race=b['mean'], buy_lo=b['lo'], buy_hi=b['hi'], n_buys=sum(x[1] for x in pn), roi=float(sum(x[0] for x in pn) / stake) if stake else None))
fr2 = []
for i in I26: fr2.append((int(D[i]['slot'][D[i]['w']] <= 2), float(MK[i]['pa'][np.array(D[i]['slot']) <= 2].sum())))
hfr = [int(r['slot'][r['w']] <= 2) for r in D if r['year'] < 2026]; OUT['front_row'] = dict(wins26=sum(a for a, _ in fr2), n=len(fr2), price_add=float(np.mean([b for _, b in fr2])), hist_rate=float(np.mean(hfr)), hist_n=len(hfr), p_poisbin=pb_test(sum(a for a, _ in fr2), [b for _, b in fr2]), first_half=dict(wins=sum(a for a, _ in fr2[:11]), price=float(np.mean([b for _, b in fr2[:11]]))), second_half=dict(wins=sum(a for a, _ in fr2[11:]), price=float(np.mean([b for _, b in fr2[11:]]))))
C = pd.DataFrame(cal); C.to_csv(H / 'calibration_by_slot.csv', index=False); OUT['calibration'] = cal
byyear = {str(y): {b: int(sum(slotbin(r['slot'][r['w']]) == k for r in D if r['year'] == y)) for k, b in enumerate(BINS)} for y in (2023, 2024, 2025, 2026)}; OUT['wins_by_slot_year'] = byyear

# ---------------------------------------------------------------- 3. scenario splits
med = float(T.gap12.median()); S = [('all 22', T.race.notna()), ('races 6+', T.index >= 5), ('post-Austin (MEX BRAZ LASV QATA)', T.race.isin(POST)), ('through Austin', ~T.race.isin(POST)), ('pole = favourite', T.fav_is_pole), ('pole != favourite', ~T.fav_is_pole), ('gap P1-P2 < 0.15 s', T.gap12 < .15), ('gap P1-P2 >= 0.15 s', T.gap12 >= .15), (f'gap < median ({med:.3f} s)', T.gap12 < med), ('gap >= median', T.gap12 >= med), ('top-6 grid penalty', T.penalty_top6), ('no top-6 penalty', ~T.penalty_top6), ('sprint weekend', T.sprint), ('non-sprint', ~T.sprint), ('street', T.street), ('permanent', ~T.street), ('early (first 11)', T.half == 'early'), ('late (last 11)', T.half == 'late'), ('favourite < .35', T.fav_price < .35), ('favourite .35-.5', (T.fav_price >= .35) & (T.fav_price < .5)), ('favourite >= .5', T.fav_price >= .5), ('dry', ~T.wet), ('wet', T.wet),
     ('winner from pole', T.win_slot == 1), ('winner P2', T.win_slot == 2), ('winner P3 or lower', T.win_slot >= 3), ('favourite won', T.fav == T.winner), ('favourite lost', T.fav != T.winner)]
for t in T.win_team.unique(): S.append((f'winner team {t}', T.win_team == t)); S.append((f'without wins of {t}', T.win_team != t))
for t in T.pole_team.unique(): S.append((f'pole team {t}', T.pole_team == t))
for d in T.winner.value_counts().index[:3]: S.append((f'without wins of driver {d}', T.winner != d))
sp = []
for n, m in S:
    post = n.startswith(('winner ', 'favourite won', 'favourite lost')); z = T[np.asarray(m, bool)]; b = boot(z.d_B0); b2 = boot(z.d_B0_26); b3 = boot(z[f'd_{BESTN}']); b4 = boot(z.pool_B0); b5 = boot(z.dp_B0); b6 = boot(z.d_slot)
    sp.append(dict(scenario=n, conditions_on_outcome=post or 'without wins' in n, n=b['n'], B0_vs_add=b.get('mean'), lo=b.get('lo'), hi=b.get('hi'), wins=b.get('wins'), verdict=verdict(b), pool_vs_add=b4.get('mean'), pool_lo=b4.get('lo'), pool_hi=b4.get('hi'), B0_vs_prop=b5.get('mean'), B0_26_n=b2['n'], B0_26_vs_add=b2.get('mean'), B0_26_lo=b2.get('lo'), B0_26_hi=b2.get('hi'), verdict_B0_26=verdict(b2), best_vs_add=b3.get('mean'), best_lo=b3.get('lo'), best_hi=b3.get('hi'), slot_only_vs_add=b6.get('mean'), slot_lo=b6.get('lo'), slot_hi=b6.get('hi')))
SP = pd.DataFrame(sp); SP.to_csv(H / 'scenarios.csv', index=False); OUT['scenarios'] = sp
# correlation of edge with the model's extra weight on pole
T['extra_pole'] = T.ppole_B0 - T.pole_mkt; OUT['extra_pole'] = dict(mean=float(T.extra_pole.mean()), share_positive=float((T.extra_pole > 0).mean()), corr_with_diff=float(np.corrcoef(T.extra_pole, T.d_B0)[0, 1]), diff_if_pole_wins=float(T.d_B0[T.win_slot == 1].mean()), diff_else=float(T.d_B0[T.win_slot != 1].mean()))

# ---------------------------------------------------------------- 5. C1now first minutes
import panel as Q, evaluate as E
c1 = pickle.loads((Q.V3 / 'arms' / 'C' / 'preds.pkl').read_bytes())['C1now']; tr = pd.read_csv(Q.V3 / 'c1now_trades.csv'); cr = []
for c in Q.races():
    z = Q.load(c); t = T[T.race == c].iloc[0]; k = slice(0, 5); d5 = (E.ll(c1[c][k], z['w']) - E.ll(z['pa'][k], z['w'])).mean(); dr = (E.ll(c1[c][5:], z['w']) - E.ll(z['pa'][5:], z['w'])).mean(); e = tr[(tr.race == c) & (tr.k <= 3)]; cr.append(dict(race=c, d_first5=d5, d_rest=dr, pnl_k3=e.pnl.sum(), n_k3=len(e), pnl_all=tr[tr.race == c].pnl.sum(), **{q: t[q] for q in ('fav_is_pole', 'gap12', 'penalty_top6', 'sprint', 'street', 'half', 'fav_price', 'win_team', 'pole_team', 'win_slot', 'd_B0')}))
CR = pd.DataFrame(cr); CR.to_csv(H / 'c1now_first_minutes.csv', index=False); cs = []
for n, m in [('all 18', CR.race.notna()), ('pole = favourite', CR.fav_is_pole), ('pole != favourite', ~CR.fav_is_pole), ('gap < 0.15', CR.gap12 < .15), ('gap >= 0.15', CR.gap12 >= .15), ('top-6 penalty', CR.penalty_top6), ('no penalty', ~CR.penalty_top6), ('sprint', CR.sprint), ('non-sprint', ~CR.sprint), ('street', CR.street), ('permanent', ~CR.street), ('early', CR.half == 'early'), ('late', CR.half == 'late'), ('favourite < .35', CR.fav_price < .35), ('favourite .35-.5', (CR.fav_price >= .35) & (CR.fav_price < .5)), ('favourite >= .5', CR.fav_price >= .5)] + [(f'without wins of {t}', CR.win_team != t) for t in CR.win_team.unique()]:
    z = CR[np.asarray(m, bool)]; b, p_ = boot(z.d_first5), boot(z.pnl_k3); cs.append(dict(scenario=n, n=b['n'], d_first5=b.get('mean'), lo=b.get('lo'), hi=b.get('hi'), wins=b.get('wins'), verdict=verdict(b), pnl_k3=p_.get('mean'), pnl_lo=p_.get('lo'), pnl_hi=p_.get('hi'), trades=int(z.n_k3.sum())))
pd.DataFrame(cs).to_csv(H / 'c1now_scenarios.csv', index=False); OUT['c1now'] = cs; OUT['c1now_corr_T1diff_vs_first5'] = float(np.corrcoef(CR.d_first5, CR.d_B0)[0, 1]); OUT['c1now_rest'] = boot(CR.d_rest)
(H / 'results.json').write_text(json.dumps(OUT, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o)), 'utf8')
pd.set_option('display.width', 260, 'display.max_columns', 50, 'display.max_rows', 200); print(T[['race', 'winner', 'win_slot', 'win_grid', 'pole', 'fav', 'fav_price', 'gap12', 'penalty_top6', 'mkt_add', 'B0', 'B0_26', BESTN, 'd_B0', 'd_B0_26', 'pool_B0', 'd_slot']].round(3).to_string())
print(json.dumps(summ, indent=0, default=float)); print(C.round(3).to_string()); print(byyear, OUT['front_row']); print(SP.round(3).to_string()); print(OUT['extra_pole']); print(pd.DataFrame(cs).round(3).to_string()); print(OUT['c1now_corr_T1diff_vs_first5'], OUT['c1now_rest'])
