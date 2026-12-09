"""Round 6 back-test, parts 1-5. Writes results.json, per-race CSVs and PNGs in this folder only."""
import json, sys, numpy as np, pandas as pd
from engine import *
from bt_data import WINS
OUT = {}
S = Strategy(); recs = S.recs
KINDS = ['model', 'pool', 'market']


def summ(x, years):
    x = np.asarray(x, float); y = np.asarray(years)
    b = boot(x); b['verdict'] = verdict(b)
    return dict(all=b, y2025=boot(x[y == 2025]) if (y == 2025).sum() else None, y2026=boot(x[y == 2026]) if (y == 2026).sum() else None)


# ------------------------------------------------------------------ Part 1: windows
def pre_window(w, kind, delta=.02, spread=.10):
    per, yrs, nb, hits, codes = [], [], 0, [], []
    for z in recs:
        if not z['MK'][w]['ok']: continue
        cs = sorted(cands(z, w, kind, delta, spread, model=True, pole=False), key=lambda b: -b['edge'])[:5]; p = 0.
        for b in cs:
            m = ncon(10., b['c'])
            if not m: continue
            y = pays(z, b); p += m * y - m * b['c'] - fee(m, b['c']); nb += 1; hits.append(y)
        per.append(p); yrs.append(z['year']); codes.append(z['code'])
    return dict(s=summ(per, yrs), nbets=nb, hit=float(np.mean(hits)) if hits else None, per=dict(zip(codes, per)), nraces=len(per))


def in_window(src, kind, first_min, delta=.02, spread=.10):
    per, nb, hits, codes = [], 0, [], []
    for c, X in S.I.items():
        if X[src] is None: continue
        R = X['R']; P = R['pa'] if kind == 'market' else X[src][kind]; n = len(R['G']); opened = set(); p = 0.; k_open = 0
        for k in range(n - 1):
            if first_min is not None and (R['G'][k] - R['G'][0]) / 60 > first_min: break
            if k + 1 >= n - 2 or k_open >= 5: break
            cs = []
            for j in range(len(R['AC'])):
                if j in opened: continue
                b, a = R['bid'][k, j], R['ask'][k, j]
                if not (np.isfinite(b) and np.isfinite(a)) or a - b > spread + 1e-9: continue
                for side, q, cc in ((1, P[k, j], a), (-1, 1 - P[k, j], 1 - b)):
                    if .01 <= cc <= .99 and q - cc - fpc(cc) > delta: cs.append((q - cc - fpc(cc), j, side))
            for e, j, side in sorted(cs, reverse=True):
                if k_open >= 5 or j in opened: continue
                cf = R['ask'][k + 1, j] if side > 0 else 1 - R['bid'][k + 1, j]
                m = ncon(10., cf)
                if not m: continue
                y = float(j == R['w']) if side > 0 else float(j != R['w']); p += m * y - m * cf - fee(m, cf); opened.add(j); k_open += 1; nb += 1; hits.append(y)
        per.append(p); codes.append(c)
    return dict(s=summ(per, [2026] * len(per)), nbets=nb, hit=float(np.mean(hits)) if hits else None, per=dict(zip(codes, per)), nraces=len(per))


P1 = {}
for w in WINS:
    for k in KINDS: P1[f'pre_{w}_{k}'] = pre_window(w, k)
for src in ('exp', 'loro'):
    for nm, fm in (('min0-3', 3), ('anymin', None)):
        for k in KINDS: P1[f'in_{src}_{nm}_{k}'] = in_window(src, k, fm)
# pre-race restricted to the same 13 / 18 in-race races (to compare like with like)
inr13 = [c for c in S.I if S.I[c]['exp'] is not None]; inr18 = list(S.I)
for w in ('T0', 'T1', 'LO'):
    for nm, cs in (('13', inr13), ('18', inr18)):
        v = [P1[f'pre_{w}_pool']['per'][c] for c in cs if c in P1[f'pre_{w}_pool']['per']]; P1[f'pre_{w}_pool_on{nm}inrace'] = dict(s=summ(v, [2026] * len(v)), nraces=len(v))
# rolling window choice (pool, flat $10) among windows available both years
cand_w = ['T1', 'T12', 'H1', 'LO']; ch, roll = [], []
for i, z in enumerate(recs):
    if i < 5: w = 'LO'
    else:
        sc = {w: np.mean([P1[f'pre_{w}_pool']['per'][recs[h]['code']] for h in range(i)]) for w in cand_w}; w = max(cand_w, key=lambda x: (round(sc[x], 9), x == 'LO'))
    ch.append(w); roll.append(P1[f'pre_{w}_pool']['per'][z['code']])
P1['rolling_window_choice'] = dict(s=summ(roll, [z['year'] for z in recs]), choices=dict(pd.Series(ch).value_counts()), last_choice=ch[-1])
P1['pairs'] = {f'LO_pool_minus_{w}_pool': summ([P1['pre_LO_pool']['per'][c] - P1[f'pre_{w}_pool']['per'][c] for c in P1[f'pre_{w}_pool']['per']],
                                                [z['year'] for z in recs if z['code'] in P1[f'pre_{w}_pool']['per']]) for w in ('T0', 'T1', 'T12', 'H1')}
OUT['part1_windows'] = {k: {a: b for a, b in v.items() if a != 'per'} for k, v in P1.items()}
OUT['part1_per_race'] = {k: v['per'] for k, v in P1.items() if 'per' in v}
print('PART 1')
for k, v in P1.items():
    if 's' in v: a = v['s']['all']; print(f"{k:34s} n{v.get('nraces', a['n']):3d} {a['mean']:+7.2f} [{a['lo']:+.2f},{a['hi']:+.2f}] bets {v.get('nbets', '-')} hit {v.get('hit')} 2025 {v['s']['y2025']['mean'] if v['s']['y2025'] else '-'} verdict {a.get('verdict')}")
print('rolling choices', P1['rolling_window_choice']['choices'])

# ------------------------------------------------------------------ Part 2: sizing (lights-out, model + pole, no gates)
SZ = [('flat10', dict(sizing='flat10')), ('flat1pct', dict(sizing='flat1')), ('kelly_1', dict(kelly=1.)), ('kelly_1/2', dict(kelly=.5)), ('kelly_1/4', dict(kelly=.25)), ('kelly_1/8', dict(kelly=.125))]
base2 = dict(NOGATES)
P2 = {}
for nm, kw in SZ:
    for capnm, cap in (('nocap', None), ('cap5', .05)):
        rows, bl = S.run(**dict(base2, **kw, race_cap=cap))
        pnl = [r['pnl'] for r in rows]; ret = [r['ret'] for r in rows]; yrs = [r['year'] for r in rows]
        st = path_stats(pnl, ret, dollars=(nm == 'flat10'))
        W = BANK + np.concatenate([[0], np.cumsum(pnl)]); i25 = sum(1 for y in yrs if y == 2025)
        P2[f'{nm}_{capnm}'] = dict(stats=st, ret_pct=summ(np.array(ret) * 100, yrs), pnl=summ(pnl, yrs), nbets=len(bl), staked=float(sum(r['staked'] for r in rows)),
                                   wealth_end_2025=float(W[i25]), growth_2026=float(W[-1] / W[i25]), path=W.tolist())
print('PART 2')
for k, v in P2.items(): s = v['stats']; print(f"{k:18s} term {s['terminal']:9.1f} logg {s['mean_log_growth']:+.4f} dd {s['max_dd']:.3f} sh {s['sharpe']} Ploss50 {s['p_loss50']:.4f} Pdd50 {s['p_dd50']:.4f} end25 {v['wealth_end_2025']:.0f}")
# edge estimation error: bets of the no-gate lights-out strategy (bet list does not depend on size)
_, bl = S.run(**dict(base2, kelly=.25))
E = pd.DataFrame(bl); E['real'] = E['pay'] - E['c'] - .07 * E['c'] * (1 - E['c'])
def ratio(d):
    g = d.groupby('race'); pr = g['edge'].sum(); re = g['real'].sum(); races = list(pr.index); rng = np.random.default_rng(SEED); rs = []
    for _ in range(B):
        ix = rng.integers(0, len(races), len(races)); a = pr.values[ix].sum(); b = re.values[ix].sum(); rs.append(b / a if a else np.nan)
    sl = np.polyfit(d['edge'], d['real'], 1)[0] if len(d) > 2 else None
    return dict(n=len(d), races=len(races), mean_pred=float(d['edge'].mean()), mean_real=float(d['real'].mean()), ratio=float(d['real'].sum() / d['edge'].sum()),
                ratio_lo=float(np.nanquantile(rs, .025)), ratio_hi=float(np.nanquantile(rs, .975)), ols_slope=float(sl) if sl is not None else None, hit=float(d['pay'].mean()), mean_p=float(d['p'].mean()))
EDGE = {'all': ratio(E), 'model': ratio(E[E.kind == 'model']), 'pole': ratio(E[E.kind == 'pole']), 'model_2025': ratio(E[(E.kind == 'model') & (E.year == 2025)]), 'model_2026': ratio(E[(E.kind == 'model') & (E.year == 2026)])}
# predicted-edge deciles for the model bets
M = E[E.kind == 'model'].copy(); M['bin'] = pd.qcut(M['edge'], 4, labels=False, duplicates='drop')
EDGE['model_by_quartile'] = M.groupby('bin').agg(n=('edge', 'size'), pred=('edge', 'mean'), real=('real', 'mean'), p=('p', 'mean'), hit=('pay', 'mean')).reset_index().to_dict('records')
# ex-post growth vs Kelly fraction (in-sample illustration)
FR = [0, .05, .1, .125, .15, .2, .25, .3, .4, .5, .6, .75, 1., 1.25, 1.5]; GC = {}
for capnm, cap in (('nocap', None), ('cap5', .05)):
    GC[capnm] = []
    for f in FR:
        rows, _ = S.run(**dict(base2, kelly=max(f, 1e-9), race_cap=cap)); W = BANK + np.concatenate([[0], np.cumsum([r['pnl'] for r in rows])])
        GC[capnm].append(dict(f=f, mean_log_growth=float(np.mean(np.log(np.maximum(W[1:], 1e-9) / W[:-1]))), terminal=float(W[-1])))
EDGE['growth_curve'] = GC
OUT['part2_sizing'] = {k: {a: b for a, b in v.items() if a != 'path'} for k, v in P2.items()}; OUT['part2_edge_error'] = EDGE
print('EDGE', {k: v for k, v in EDGE.items() if k not in ('growth_curve', 'model_by_quartile')})

# ------------------------------------------------------------------ Part 3: overlays (leave one out vs full)
VAR = {'full': {}, 'no_race_cap': dict(race_cap=None), 'no_contract_cap': dict(contract_cap=None), 'no_pole_stop': dict(pole_stop=False), 'no_researcher_veto': dict(veto=False),
       'no_event_freeze': dict(freeze=False), 'no_hedge': dict(hedge=False), 'no_last10': dict(last10=False), 'no_inrace_component': dict(inrace=None),
       'full_loro_inrace': dict(inrace='loro'), 'no_gates': NOGATES, 'market_only': dict(NOGATES, kind='market', pole=False)}
RUN = {}
for k, kw in VAR.items(): RUN[k] = S.run(**kw)
P3 = {}
fr = RUN['full'][0]
for k, (rows, bl) in RUN.items():
    pnl = [r['pnl'] for r in rows]; ret = [r['ret'] for r in rows]; yrs = [r['year'] for r in rows]
    d = dict(stats=path_stats(pnl, ret), pnl=summ(pnl, yrs), ret_pct=summ(np.array(ret) * 100, yrs), nbets=len(bl), n_pre=sum(r['nbets'] for r in rows), n_in=sum(r['nin'] for r in rows),
             n_hedge=sum(r['nhedge'] for r in rows), hit=float(np.mean([b['pay'] for b in bl])) if bl else None, staked=float(sum(r['staked'] for r in rows)),
             model_gate_races=sum(r['gate_model'] for r in rows), pole_gate_races=sum(r['gate_pole'] for r in rows),
             pnl_by_kind={kd: float(sum(b['n'] * b['pay'] - b['cost'] for b in bl if b['kind'] == kd)) for kd in ('model', 'pole', 'inrace')})
    if k != 'full':
        d['full_minus'] = dict(pnl=summ([a['pnl'] - b['pnl'] for a, b in zip(fr, rows)], yrs), ret_pct=summ([(a['ret'] - b['ret']) * 100 for a, b in zip(fr, rows)], yrs),
                               d_max_dd=RUN['full'][0] and path_stats([a['pnl'] for a in fr], [a['ret'] for a in fr])['max_dd'] - d['stats']['max_dd'],
                               d_p_loss50=path_stats([a['pnl'] for a in fr], [a['ret'] for a in fr])['p_loss50'] - d['stats']['p_loss50'],
                               identical=all(abs(a['pnl'] - b['pnl']) < 1e-9 for a, b in zip(fr, rows)))
    P3[k] = d
OUT['part3_overlays'] = P3
OUT['part3_per_race_full'] = [dict(r) for r in RUN['full'][0]]
OUT['part3_bets_full'] = RUN['full'][1]
OUT['inrace_veto'] = {s: S.inveto(s) for s in ('exp', 'loro')}
print('PART 3')
for k, v in P3.items():
    a = v['pnl']['all']; s = v['stats']; fm = v.get('full_minus')
    print(f"{k:22s} {a['mean']:+7.2f} [{a['lo']:+.2f},{a['hi']:+.2f}] 25 {v['pnl']['y2025']['mean']:+.2f} 26 {v['pnl']['y2026']['mean']:+.2f} term {s['terminal']:8.1f} dd {s['max_dd']:.3f} P50 {s['p_loss50']:.4f} bets {v['nbets']} in {v['n_in']} hedge {v['n_hedge']} kinds {v['pnl_by_kind']}"
          + (f" | full-: {fm['pnl']['all']['mean']:+.2f} [{fm['pnl']['all']['lo']:+.2f},{fm['pnl']['all']['hi']:+.2f}] {fm['pnl']['all']['verdict']} same={fm['identical']}" if fm else ''))

# ------------------------------------------------------------------ Part 5: sensitivity
SEN = {}
for nm, kw in [('delta_0', dict(delta=0.)), ('delta_.02 (base)', {}), ('delta_.05', dict(delta=.05)), ('spread_5c', dict(spread=.05)), ('spread_10c (base)', {}), ('spread_none', dict(spread=None)),
               ('gap_.10s', dict(gapmin=.10)), ('gap_.15s (base)', {}), ('gap_.20s', dict(gapmin=.20))]:
    rows, bl = S.run(**kw); pnl = [r['pnl'] for r in rows]; yrs = [r['year'] for r in rows]; st = path_stats(pnl, [r['ret'] for r in rows])
    SEN[nm] = dict(pnl=summ(pnl, yrs), terminal=st['terminal'], max_dd=st['max_dd'], p_loss50=st['p_loss50'], nbets=len(bl), in_sample_flag='base value set on these data / earlier rounds; any choice among these rows is in-sample')
OUT['part5_sensitivity'] = SEN
print('PART 5')
for k, v in SEN.items(): a = v['pnl']['all']; print(f"{k:18s} {a['mean']:+7.2f} [{a['lo']:+.2f},{a['hi']:+.2f}] 25 {v['pnl']['y2025']['mean']:+.2f} 26 {v['pnl']['y2026']['mean']:+.2f} term {v['terminal']:.0f} dd {v['max_dd']:.3f} bets {v['nbets']}")

# ------------------------------------------------------------------ save
pd.DataFrame(OUT['part3_per_race_full']).to_csv('per_race_full.csv', index=False)
pd.DataFrame(RUN['full'][1]).to_csv('bets_full.csv', index=False)
EQ = {k: [BANK] + [r['W0'] + r['pnl'] for r in RUN[k][0]] for k in ('full', 'no_gates', 'market_only', 'full_loro_inrace')}
OUT['equity'] = dict(codes=[r['code'] for r in RUN['full'][0]], years=[r['year'] for r in RUN['full'][0]], **EQ)
OUT['sizing_paths'] = {k: v['path'] for k, v in P2.items()}
dflt = lambda o: o.tolist() if hasattr(o, 'tolist') else float(o) if isinstance(o, (np.floating,)) else int(o) if isinstance(o, np.integer) else bool(o) if isinstance(o, np.bool_) else str(o)
open('results.json', 'w', encoding='utf8').write(json.dumps(OUT, indent=1, default=dflt))
print('saved')
