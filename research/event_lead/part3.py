"""Part 3: accuracy of the pre-computed conditional table and fee-inclusive simulation (18 dry 2026 races)"""
import os
for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[k] = '1'
from mk import *
sys.path.insert(0, str(V3 / 'core')); import panel as Q
from scipy.stats import spearmanr
O = {o['z']['code']: o for o in load_all() if o['z']['year'] == 2026}; OUT = {}; CODES = [c for c in Q.races() if (CA / 'table' / f'{c}.pkl').exists()]
HZ = pickle.loads((CA / 'hazard.pkl').read_bytes()); TB, PN = {}, {}
for c in CODES:
    T = pickle.loads((CA / 'table' / f'{c}.pkl').read_bytes()); P = Q.load(c); assert T['AC'] == P['AC'] and np.allclose(T['G'], P['G']); pa = P['pa']; L = {}
    for e in ('SC', 'VSC'):
        q = np.log(pa) + np.log(T['P'][e]) - np.log(T['P']['base']); q = np.exp(q - np.nanmax(q, 1, keepdims=True)); q /= q.sum(1, keepdims=True); L[e] = q - pa; L['raw_' + e] = T['P'][e] - T['P']['base']
    TB[c] = dict(T, d=L); PN[c] = P
OUT['lookahead_bad'] = {c: int(TB[c]['lookahead_bad']) for c in CODES}; OUT['model'] = 'A3 (arms/A/mc_a.py sim_b, hyp.json), LORO parameters, NS=2000'; OUT['races'] = CODES; OUT['pit_params'] = {c: {k: round(float(v), 2) for k, v in TB[c]['pit'].items()} for c in CODES}
PRE = [e for o in load_all() if o['z']['year'] < 2026 for e in o['ev'] if e['prev'] == 'GREEN' and e['s'] in ('SC', 'VSC')]; wSC = float(np.mean([e['s'] == 'SC' for e in PRE])); OUT['wSC_2023_25'] = wSC
def rowat(c, t):
    k = int(np.searchsorted(TB[c]['G'], t, 'right')) - 1
    return k if k >= 0 and TB[c]['stat'][k] == 'GREEN' else None
EV = [e for c in CODES for e in O[c]['ev'] if e['prev'] == 'GREEN' and e['s'] in ('SC', 'VSC')]
# ------------------------------------------------ accuracy
R = []; noTable = []
for e in EV:
    c = e['code']; k = rowat(c, e['t'] - 1)
    if k is None: noTable.append((c, e['s'], iso(e['t']))); continue
    for j, a in enumerate(PN[c]['AC']):
        D = tape(c).get(a); pa = PN[c]['pa'][k, j]; d = TB[c]['d'][e['s']][k, j]; dr = TB[c]['d']['raw_' + e['s']][k, j]
        if D is None or not (pa >= .02 or abs(d) >= .01): continue
        ka = min(k + 11, len(PN[c]['G']) - 1); g = PN[c]['G']; k10 = int(np.searchsorted(g, min(e['t'] + 600, g[-1]), 'right')) - 1
        R.append(dict(code=c, s=e['s'], t=e['t'], drv=a, pa=pa, d=d, dr=dr, mv=mid(D, e['t'] + 600) - mid(D, e['t'] - 1), mv60=mid(D, e['t'] + 60) - mid(D, e['t'] - 1), cmv=PN[c]['pa'][k10, j] - pa, end_lt10=e['t'] + 600 > O[c]['T1']))
OUT['events_used'] = len(EV) - len(noTable); OUT['events_no_table'] = noTable
def acc(rs, x='d', y='mv'):
    X, Y = np.array([r[x] for r in rs]), np.array([r[y] for r in rs]); ok = np.isfinite(X) & np.isfinite(Y); X, Y = X[ok], Y[ok]; ids = np.array([r['code'] for r in rs])[ok]
    if len(X) < 5: return dict(n=len(X))
    cr = lambda q: np.corrcoef(X[q], Y[q])[0, 1]; u = sorted(set(ids)); g = np.random.default_rng(598); ix = {r: np.where(ids == r)[0] for r in u}; bc, bs, bl = [], [], []
    m = (abs(X) >= .01); m3 = (abs(X) >= .01) & (abs(Y) >= .01); sg = lambda q: np.mean(np.sign(X[q]) == np.sign(Y[q])) if len(q) else np.nan
    for _ in range(3000):
        q = np.concatenate([ix[u[k]] for k in g.integers(0, len(u), len(u))]); bc.append(cr(q)); bs.append(sg(q[m3[q]])); bl.append(X[q] @ Y[q] / (X[q] @ X[q]))
    pc = lambda b: np.nanpercentile(b, [2.5, 97.5]).round(3).tolist()
    return dict(n=len(X), events=len({(r['code'], r['t']) for r in rs}), pearson=round(float(cr(np.arange(len(X)))), 3), pearson_ci=pc(bc), spearman=round(float(spearmanr(X, Y).statistic), 3), slope=round(float(X @ Y / (X @ X)), 3), slope_ci=pc(bl), n_sign=int(m3.sum()), sign_agree=round(float(sg(np.where(m3)[0])), 3), sign_ci=pc(bs), mean_abs_table=round(float(abs(X).mean()), 4), mean_abs_move=round(float(abs(Y).mean()), 4), r2_vs_zero=round(float(1 - ((Y - X) ** 2).sum() / (Y ** 2).sum()), 3))
OUT['accuracy'] = {f'{n}|{x}|{y}': acc([r for r in R if n == 'both' or r['s'] == n], x, y) for n in ('both', 'SC', 'VSC') for x in ('d', 'dr') for y in ('mv', 'mv60', 'cmv')}
# size of table itself over all green minutes
OUT['table_size'] = {e: dict(share_minutes_with_3c=float(np.mean([np.nanmax(abs(TB[c]['d'][e][k])) >= .03 for c in CODES for k in range(len(TB[c]['G'])) if TB[c]['stat'][k] == 'GREEN'])), median_max_abs=float(np.median([np.nanmax(abs(TB[c]['d'][e][k])) for c in CODES for k in range(len(TB[c]['G'])) if TB[c]['stat'][k] == 'GREEN']))) for e in ('SC', 'VSC')}
# ------------------------------------------------ simulation
def candle(c, a, t, side):
    """quote at first minute end >= t"""
    P = PN[c]; k = int(np.searchsorted(P['G'], t - 1e-6)); j = P['AC'].index(a)
    if k >= len(P['G']): return None, None
    b, s = P['bid'][k, j], P['ask'][k, j]; v = s if side == 'buy' else b
    return (float(v), float(P['G'][k])) if np.isfinite(v) else (None, None)
fee = lambda p: .07 * p * (1 - p)


def fill(c, a, t, side, wait, kind):
    """price (YES terms) to buy (ask side) or sell (bid side) YES at/after t"""
    D = tape(c).get(a)
    if D is not None and kind == 'tape':
        tt, pp = (D['yt'], D['yp']) if side == 'buy' else (D['nt'], D['np']); i = np.searchsorted(tt, t, 'left')
        if i < len(tt) and tt[i] <= t + wait: return float(pp[i]), float(tt[i])
    return candle(c, a, t, side)


def simulate(entries, th, kind='tape', slip=0., hold=600.):
    """entries: (code, t_entry, t_table, type|'mix', event flag). returns list of trades"""
    tr = []; busy = {}; tried = 0
    for c, t, tt, ty, real in sorted(entries, key=lambda z: (z[0], z[1])):
        k = rowat(c, tt)
        if k is None: continue
        d = TB[c]['d'][ty][k] if ty != 'mix' else wSC * TB[c]['d']['SC'][k] + (1 - wSC) * TB[c]['d']['VSC'][k]
        for j, a in enumerate(PN[c]['AC']):
            if not abs(d[j]) >= th or busy.get((c, a), 0) > t: continue
            up = d[j] > 0; tried += 1; p, te = fill(c, a, t, 'buy' if up else 'sell', 60, kind)
            if p is None or te > O[c]['T1'] - 60: continue
            p = p + slip if up else p - slip
            if not .02 <= p <= .98: continue
            tx = min(te + hold, O[c]['T1'] + 600); x, tz = fill(c, a, tx, 'sell' if up else 'buy', 120, kind)
            if x is None: x = float(mid(tape(c)[a], tx)) if a in tape(c) else p; x = x + (-.01 if up else .01)
            x = min(max(x - slip if up else x + slip, 0.), 1.); g = (x - p) if up else (p - x); f = fee(p) + fee(x); tr.append(dict(code=c, drv=a, t=te, up=bool(up), d=float(d[j]), p=p, x=x, gross=g, fee=f, net=g - f, real=bool(real), wait=te - t)); busy[c, a] = tx
    return tr, tried


def rep(tr, tried=None, codes=CODES):
    s = {c: 0. for c in codes}
    for r in tr: s[r['code']] += r['net']
    v = np.array(list(s.values())) * 100; g = np.random.default_rng(598); b = v[g.integers(0, len(v), (10000, len(v)))].mean(1); o = dict(trades=len(tr), tried=tried, races_with_trades=len({r['code'] for r in tr}), pnl_per_race_c=round(float(v.mean()), 2), ci_per_race_c=np.percentile(b, [2.5, 97.5]).round(2).tolist())
    if tr:
        n = np.array([r['net'] for r in tr]) * 100; o.update(total_c=round(float(n.sum()), 1), net_per_trade_c=round(float(n.mean()), 2), net_per_trade_ci=[round(x, 2) for x in boot(n, [r['code'] for r in tr], B=3000)], gross_per_trade_c=round(float(np.mean([r['gross'] for r in tr]) * 100), 2), fee_per_trade_c=round(float(np.mean([r['fee'] for r in tr]) * 100), 2), win=round(float((n > 0).mean()), 3), from_real_events=sum(r['real'] for r in tr), net_real_c=round(float(sum(r['net'] for r in tr if r['real']) * 100), 1), net_false_c=round(float(sum(r['net'] for r in tr if not r['real']) * 100), 1), pos_races=int((v > 0).sum()))
    return o


def inwin(c, t, w=120): return any(0 < e['t'] - t <= w for e in O[c]['ev'] if e['prev'] == 'GREEN')
def entries(rule, lat):
    E = []
    if rule == 'decl': E = [(e['code'], e['t'] + lat, e['t'] - 1, e['s'], True) for e in EV]
    for c in CODES:
        o = O[c]; gi = green(o); ing = lambda t: any(a <= t < b for a, b in gi)
        if rule in ('alarm', 'oracle'):
            raw = np.concatenate([o['raw'][n] for n in LEADSET])
            if rule == 'alarm': E += [(c, t + lat, t, 'mix', inwin(c, t)) for t in merge(raw) if ing(t)]
            else:
                for e in o['ev']:
                    if e['prev'] != 'GREEN' or e['s'] == 'RED': continue
                    w = raw[(raw >= max(e['t'] - 120, e['lastg'])) & (raw < e['t'])]
                    if len(w): E.append((c, w.min() + lat, w.min(), 'mix', True))
        if rule.startswith('hazard'):
            th = float(rule[6:] or .3); t, p = HZ[o['z']['key']]; E += [(c, x + lat - 5, x - 5, 'mix', inwin(c, x)) for x in merge(t[p >= th])]   # features already lagged 5 s; lat=5 is live
    return E


S = OUT['sim'] = {}; keep = {}
for rule in ('decl', 'alarm', 'hazard0.3', 'oracle'):
    for th in (.02, .03, .05): tr, n = simulate(entries(rule, 5), th); S[f'{rule}|th{th}|tape|lat5'] = rep(tr, n); keep[rule, th] = tr
    for lat in (0, 2, 10, 30): S[f'{rule}|th0.03|tape|lat{lat}'] = rep(*simulate(entries(rule, lat), .03))
    S[f'{rule}|th0.03|candle|lat5'] = rep(*simulate(entries(rule, 5), .03, 'candle')); S[f'{rule}|th0.03|tape+1c|lat5'] = rep(*simulate(entries(rule, 5), .03, 'tape', .01)); S[f'{rule}|th0.03|tape|lat5|to_end_hold30m'] = rep(*simulate(entries(rule, 5), .03, 'tape', 0., 1800.))
for h in (.1, .2): S[f'hazard{h}|th0.03|tape|lat5'] = rep(*simulate(entries(f'hazard{h}', 5), .03))
for ty in ('SC', 'VSC'): S[f'decl_{ty}|th0.03|tape|lat5'] = rep([r for r in keep['decl', .03] if any(e['code'] == r['code'] and e['s'] == ty and 0 <= r['t'] - e['t'] <= 190 for e in EV)])
pd_rows = [dict(rule=k[0], th=k[1], **r) for k, v in keep.items() for r in v]
import csv
with open(EL / 'trades_sim.csv', 'w', newline='', encoding='utf8') as f: w = csv.DictWriter(f, pd_rows[0].keys()); w.writeheader(); w.writerows(pd_rows)
OUT['rows'] = [dict(r, t=iso(r['t'])) for r in R]
(EL / 'part3.json').write_text(json.dumps(OUT, indent=1, default=float), 'utf8')
print(len(EV), 'events', noTable, 'wSC', wSC, OUT['table_size'], sum(OUT['lookahead_bad'].values()))
for k, v in OUT['accuracy'].items(): print(k, v)
for k, v in S.items(): print(k, v)
