"""Pre-race: DF4 vs RF vs ensembles -- accuracy AND stability.
Predictions are the rolling (strictly earlier races) out-of-sample predictions of round 8 (read-only), 82 races 2023-08..2026-11; 46 with Kalshi T1 prices."""
from r11 import *
from scipy.optimize import minimize
pr = load_pkl(REV / 'round2' / 'form' / 'preds.pkl'); D = pr['D']
PP = load_pkl(REV / 'round8' / 'cache' / 'prerace_preds.pkl')['P']
PRE = load_pkl(REV / 'round6' / 'backtest' / 'prerace.pkl')['recs']; I46 = sorted(z['i'] for z in PRE)
I82 = sorted(PP)


def norm(v): v = np.maximum(np.asarray(v, float), 1e-6); return v / v.sum()
def geo(ps, ws): l = sum(w * np.log(norm(p)) for p, w in zip(ps, ws)); e = np.exp(l - l.max()); return e / e.sum()
def ll(p, i): return -math.log(max(norm(p)[D[i]['w']], 1e-4))


def stack(prev, names, i):
    """log-linear stacking weights (>= 0, free sum) fitted on earlier races only; equal weights until 10 earlier races exist"""
    if len(prev) < 10: return np.ones(len(names)) / len(names)
    def obj(w): w = np.abs(w); return np.mean([ll(geo([PP[k][n] for n in names], w), k) for k in prev]) + 1e-3 * (w ** 2).sum()
    return np.abs(minimize(obj, np.ones(len(names)) / len(names), method='Nelder-Mead', options=dict(maxiter=600)).x)


def run(S, with_mkt):
    M = {}; W = {}
    for t, i in enumerate(S):
        p = PP[i]; prev = S[:t]
        add = lambda k, v: M.setdefault(k, []).append(v)
        add('DF4', ll(p['DF4'], i)); add('RF', ll(p['RF_4f'], i)); add('XGB', ll(p['XGB_4f'], i)); add('ridge', ll(p['ridge_logit'], i))
        add('DF4+RF (1:1)', ll(geo([p['DF4'], p['RF_4f']], [.5, .5]), i))
        w = stack(prev, ['DF4', 'RF_4f'], i); W.setdefault('DF4+RF stack', []).append(w.tolist()); add('DF4+RF stack', ll(geo([p['DF4'], p['RF_4f']], w), i))
        if with_mkt:
            add('Kalshi', ll(p['kalshi_add'], i)); add('DF4+K', ll(geo([p['DF4'], p['kalshi_add']], [.5, .5]), i)); add('RF+K', ll(geo([p['RF_4f'], p['kalshi_add']], [.5, .5]), i))
            add('DF4+RF+K (1:1:1)', ll(geo([p['DF4'], p['RF_4f'], p['kalshi_add']], [1 / 3] * 3), i))
            add('DF4+RF+K (.25/.25/.5)', ll(geo([p['DF4'], p['RF_4f'], p['kalshi_add']], [.25, .25, .5]), i))
            w = stack(prev, ['DF4', 'RF_4f', 'kalshi_add'], i); W.setdefault('DF4+RF+K stack', []).append(w.tolist()); add('DF4+RF+K stack', ll(geo([p['DF4'], p['RF_4f'], p['kalshi_add']], w), i))
    return M, W


def stability(M, S, ref):
    yrs = np.array([D[i]['year'] for i in S]); out = {}
    for k, v in M.items():
        v = np.array(v); r = np.array(M[ref]); d = v - r; cum = np.cumsum(d)
        roll = np.array([v[j:j + 10].mean() for j in range(len(v) - 9)])
        o = dict(ll=boot(v), d_ref=boot(d), by_year={int(y): float(v[yrs == y].mean()) for y in sorted(set(yrs))},
                 d_ref_by_year={int(y): float(d[yrs == y].mean()) for y in sorted(set(yrs))},
                 sd_race=float(v.std()), worst_race=float(v.max()), q90=float(np.quantile(v, .9)), share_beats_ref=float((d < 0).mean()),
                 roll10_sd=float(roll.std()), roll10_worst=float(roll.max()), max_drawup_vs_ref=float(max(np.maximum.accumulate(cum) - cum)) if k != ref else 0.,
                 worst_drawdown_vs_ref=float((cum - np.minimum.accumulate(cum)).max()) if k != ref else 0.)
        out[k] = o
    fam = multi({k: np.array(M[k]) - np.array(M[ref]) for k in M if k != ref})
    for k in fam:
        if k in out: out[k]['holm_p'] = fam[k]['p_holm']; out[k]['verdict'] = fam[k]['verdict']
    return out


res = {}
for nm, S, mk, ref in (('82 rolling races (no market)', I82, False, 'DF4'), ('46 Kalshi races', I46, True, 'Kalshi')):
    M, W = run(S, mk); st = stability(M, S, ref); res[nm] = dict(n=len(S), stats=st, last_weights={k: v[-1] for k, v in W.items()})
    if mk: res[nm]['vs_RF'] = {k: boot(np.array(v) - np.array(M['RF'])) for k, v in M.items() if k != 'RF'}
    print(f'== {nm} (n={len(S)}, reference {ref})')
    for k, o in st.items():
        print(f'  {k:24s} ll {fmtu(o["ll"])}  -ref {fmt(o["d_ref"])} {o.get("verdict", "")}  by-year {{{", ".join(f"{y}:{x:.3f}" for y, x in o["by_year"].items())}}}  sd {o["sd_race"]:.3f} worst {o["worst_race"]:.2f} q90 {o["q90"]:.2f} roll10sd {o["roll10_sd"]:.3f} roll10worst {o["roll10_worst"]:.3f} beats-ref {o["share_beats_ref"]:.2f}')
    if mk:
        for k, v in res[nm]['vs_RF'].items(): print(f'     vs RF: {k:24s} {fmt(v)}')
    print('  last stack weights', res[nm]['last_weights'])
jdump(res, HERE / 'prerace11.json')
