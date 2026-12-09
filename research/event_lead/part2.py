"""Part 2: second-level market timing around declarations, 2026"""
from mk import *
O = [o for o in load_all() if o['z']['year'] == 2026]; G = np.random.default_rng(598); byc = {o['z']['code']: o for o in O}
OFF = [-120, -60, -30, -10, -5, 0, 5, 10, 30, 60, 120, 300, 600]; OUT = {}


def first_sig(o, t, lastg):
    s = np.concatenate([o['raw'][n] for n in LEADSET]); lo = max(t - 120, lastg or o['T0']); s = s[(s >= lo) & (s < t)]
    return float(s.min()) if len(s) else None


def study(points, kind):
    """points: list of dict(code,t,...). affected drivers = |p(+600)-p(-120)|>=3c"""
    rows = []
    for e in points:
        for a, D in tape(e['code']).items():
            if not fresh(D, e['t'] - 120): continue
            p = [mid(D, e['t'] + s, kind) for s in OFF]; mv = p[-1] - p[0]
            rows.append(dict(e, drv=a, p=np.array(p), mv=mv, aff=abs(mv) >= .03 - 1e-9, pre60=abs(mid(D, e['t'] - .001, kind) - p[1])))
    return rows


def path(rows, events):
    A = [r for r in rows if r['aff']];
    if not A: return dict(events=0)
    den = sum(abs(r['mv']) for r in A); pooled = [sum(np.sign(r['mv']) * (r['p'][k] - r['p'][0]) for r in A) / den for k in range(len(OFF))]; ev = {}
    for r in A: ev.setdefault((r['code'], r['t']), []).append(r)
    es = {k: [sum(np.sign(r['mv']) * (r['p'][j] - r['p'][0]) for r in v) / sum(abs(r['mv']) for r in v) for j in range(len(OFF))] for k, v in ev.items()}
    M = np.array(list(es.values())); num = np.array([sum(np.sign(r['mv']) * (r['p'][OFF.index(0)] - r['p'][0]) for r in v) for v in ev.values()]); dn = np.array([sum(abs(r['mv']) for r in v) for v in ev.values()]); ids = [k[0] for k in ev]
    g = np.random.default_rng(598); u = sorted(set(ids)); b = []
    for _ in range(5000):
        q = np.concatenate([[i for i, r in enumerate(ids) if r == u[k]] for k in g.integers(0, len(u), len(u))]).astype(int); b.append(num[q].sum() / dn[q].sum())
    return dict(events=len(ev), drivers=len(A), offsets=OFF, pooled=[round(float(x), 3) for x in pooled], event_median=np.round(np.median(M, 0), 3).tolist(), pooled_at_decl_ci=np.percentile(b, [2.5, 97.5]).round(3).tolist(), events_half_before_decl=float((M[:, OFF.index(0)] >= .5).mean()), mean_abs_move=float(den / len(A)))


EV = [dict(code=o['z']['code'], t=e['t'], s=e['s'], prev=e['prev'], lastg=e['lastg'], sig=first_sig(o, e['t'], e['lastg']) if e['prev'] == 'GREEN' else None, lap1=e['t'] - o['T0'] < 180) for o in O for e in o['ev']]
CT = []
for o in O:
    et = np.array([e['t'] for e in o['ev']]); c = [x for a, b in green(o) for x in np.arange(max(a, o['T0'] + 180), b, 1) if not ((et > x - 60) & (et <= x + 720)).any() and x + 600 < o['T1']]
    for x in G.choice(c, min(5, len(c)), replace=False): CT.append(dict(code=o['z']['code'], t=float(x)))
OUT['n'] = dict(events=len(EV), primary=sum(e['prev'] == 'GREEN' for e in EV), controls=len(CT), trades=int(sum(len(D['t']) for c in byc for D in tape(c).values())))
PR = [e for e in EV if e['prev'] == 'GREEN' and not e['lap1']]; OUT['n']['primary_not_first3min'] = len(PR)
for kind in ('mid', 'last'):
    R = study(EV, kind); C = study(CT, kind); k = OUT[kind] = {}; P = [r for r in R if r['prev'] == 'GREEN']
    sel = dict(all_events=R, primary=P, primary_no_first3min=[r for r in P if not r['lap1']], SC=[r for r in P if r['s'] == 'SC'], VSC=[r for r in P if r['s'] == 'VSC'], RED=[r for r in R if r['s'] == 'RED'], escalation=[r for r in R if r['prev'] != 'GREEN'], with_lead_signal=[r for r in P if r['sig']], no_lead_signal=[r for r in P if not r['sig']], control=C)
    for n, v in sel.items(): k[n] = path(v, None)
    for n, v in sel.items():
        x = [r['pre60'] for r in v if r['p'][0] >= .02 or r['aff']]; k[n]['pre60_mean_abs_c'] = float(100 * np.nanmean(x)) if x else None; k[n]['pre60_share_ge3c'] = float(np.nanmean(np.array(x) >= .03)) if x else None
    a = [(100 * r['pre60'], r['code']) for r in P if r['p'][0] >= .02]; k['pre60_primary_ci'] = boot([x for x, _ in a], [c for _, c in a], np.nanmean, 2000); a = [(100 * r['pre60'], r['code']) for r in C if r['p'][0] >= .02]; k['pre60_control_ci'] = boot([x for x, _ in a], [c for _, c in a], np.nanmean, 2000)
# delay from first signal to first 3c trade, affected drivers
rows = []
for r in study(EV, 'mid'):
    if not r['aff'] or r['prev'] != 'GREEN': continue
    D = tape(r['code'])[r['drv']]; sg = np.sign(r['mv'])
    def firsthit(s0):
        base = mid(D, s0 - .001); j = np.searchsorted(D['t'], s0, 'left'); m = (sg * (D['p'][j:] - base) >= .03 - 1e-9) & (D['t'][j:] <= r['t'] + 600); return float(D['t'][j:][m][0]) if m.any() else None
    hs = firsthit(r['sig']) if r['sig'] else None; hd = firsthit(r['t']); hb = firsthit(r['t'] - 120)
    rows.append(dict(code=r['code'], t=r['t'], s=r['s'], drv=r['drv'], mv=r['mv'], sig=r['sig'], lead=r['t'] - r['sig'] if r['sig'] else None, sig_to_hit=hs - r['sig'] if hs else None, hit_minus_decl=hs - r['t'] if hs else None, decl_to_hit=hd - r['t'] if hd else None, lap1=r['lap1'], base120_hit=hb - r['t'] if hb else None))
ev = {}
for r in rows: ev.setdefault((r['code'], r['t']), []).append(r)
E1 = []
for k, v in ev.items():
    hs = [r['sig_to_hit'] for r in v if r['sig_to_hit'] is not None]; hd = [r['hit_minus_decl'] for r in v if r['hit_minus_decl'] is not None]; h0 = [r['decl_to_hit'] for r in v if r['decl_to_hit'] is not None]
    E1.append(dict(code=k[0], t=iso(k[1]), s=v[0]['s'], n_aff=len(v), lead=v[0]['lead'], first_sig_to_hit=min(hs) if hs else None, first_hit_minus_decl=min(hd) if hd else None, first_decl_to_hit=min(h0) if h0 else None, maxmove=max(abs(r['mv']) for r in v)))
def q(x): x = [v for v in x if v is not None]; return dict(n=len(x), med_iqr=np.percentile(x, [50, 25, 75]).round(1).tolist()) if x else dict(n=0)
def summ(E): w = [e for e in E if e['first_sig_to_hit'] is not None]; return dict(events=len(E), with_signal=sum(e['lead'] is not None for e in E), signal_lead=q([e['lead'] for e in E]), signal_to_first_3c_trade=q([e['first_sig_to_hit'] for e in E]), hit_minus_decl=q([e['first_hit_minus_decl'] for e in E]), decl_to_first_3c=q([e['first_decl_to_hit'] for e in E]), share_hit_before_decl=float(np.mean([e['first_hit_minus_decl'] < 0 for e in w])) if w else None, share_hit_within_10s_after_decl=float(np.mean([e['first_decl_to_hit'] is not None and e['first_decl_to_hit'] <= 10 for e in E])) if E else None)
OUT['delay'] = dict(all=summ(E1), SC=summ([e for e in E1 if e['s'] == 'SC']), VSC=summ([e for e in E1 if e['s'] == 'VSC']), events=E1)
# POST-HOC benchmark (not in PROTOCOL): same first-3c-trade statistic at control times with a pseudo-signal 31.5 s (median real lead) before the pseudo-declaration
CE = {}
for r in study(CT, 'mid'):
    if not r['aff']: continue
    D = tape(r['code'])[r['drv']]; sg = np.sign(r['mv'])
    def fh(s0):
        base = mid(D, s0 - .001); j = np.searchsorted(D['t'], s0, 'left'); m = (sg * (D['p'][j:] - base) >= .03 - 1e-9) & (D['t'][j:] <= r['t'] + 600); return float(D['t'][j:][m][0]) if m.any() else None
    a = fh(r['t'] - 31.5); b = fh(r['t']); CE.setdefault((r['code'], r['t']), []).append((a, b))
ds = [min([x[0] for x in v if x[0]], default=None) for v in CE.values()]; dd = [min([x[1] for x in v if x[1]], default=None) for v in CE.values()]; ks = list(CE)
OUT['delay']['control_posthoc'] = dict(events=len(ks), pseudo_signal_to_first_3c=q([a - k[1] + 31.5 for a, k in zip(ds, ks) if a]), share_hit_before_pseudo_decl=float(np.mean([a is not None and a < k[1] for a, k in zip(ds, ks)])), pseudo_decl_to_first_3c=q([b - k[1] for b, k in zip(dd, ks) if b]), share_hit_within_10s=float(np.mean([b is not None and b - k[1] <= 10 for b, k in zip(dd, ks)])), share_hit_within_60s=float(np.mean([b is not None and b - k[1] <= 60 for b, k in zip(dd, ks)])))
OUT['delay']['share_hit_within_60s_after_decl'] = {n: float(np.mean([e['first_decl_to_hit'] is not None and e['first_decl_to_hit'] <= 60 for e in E1 if n == 'all' or e['s'] == n])) for n in ('all', 'SC', 'VSC')}
print(OUT['delay']['control_posthoc'], OUT['delay']['share_hit_within_60s_after_decl'])
(EL / 'part2.json').write_text(json.dumps(OUT, indent=1, default=float), 'utf8')
print(json.dumps(OUT['n']))
for kind in ('mid', 'last'):
    for n, v in OUT[kind].items(): print(kind, n, {a: v[a] for a in ('events', 'drivers', 'pooled', 'pooled_at_decl_ci', 'event_median', 'events_half_before_decl', 'pre60_mean_abs_c', 'pre60_share_ge3c') if a in v} if isinstance(v, dict) else v)
print(OFF)
for n in ('all', 'SC', 'VSC'): print(n, OUT['delay'][n])
