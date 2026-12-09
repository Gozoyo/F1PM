"""Out-of-sample test of pooling on 2023-25: predict season s circuit values from the other seasons (strict LOSO) and, as deployed, with the season level re-estimated from the other races of season s."""
import pool as P, numpy as np, json
from scipy.special import xlogy
E = [P.extract(i) for i in P.hist_ids()]; SIG = .8; out = {}
def run(mode):
    R = {}
    for s in (2023, 2024, 2025):
        for e in [e for e in E if e['year'] == s]:
            tr = [x for x in E if x['year'] != s] + ([x for x in E if x['year'] == s and x is not e] if mode == 'deploy' else [])
            if not any(x['ck'] == e['ck'] for x in tr): continue        # same circuits for all three predictors
            def nnp(name, get):
                t = [(x['ck'], x['year'], *get(x)) for x in tr if get(x)]; o = get(e)
                if not o or not any(r[0] == e['ck'] for r in t): return
                f = P.nn(t, s); R.setdefault(name, []).append((o[0], o[1], f['level'], f['level'] + f['raw'][e['ck']], f['level'] + f['u'][e['ck']]))
            for k in ('pit', 'neu', 'start'): nnp(k, lambda x: x[k])
            for c in range(3): nnp(f'net_{P.M.COMPS[c]}', lambda x: x['net'].get(c))
            for k in ('SC', 'VSC', 'RED'):
                f = P.gp([(x['ck'], x['year'], x[k], x['laps']) for x in tr], s); l = f['level'] * e['laps']; R.setdefault(k, []).append((e[k], None, l, l * f['raw'][e['ck']], l * f['r'][e['ck']]))
            f = P.bb([(x['ck'], x['year'], *x['dnf']) for x in tr], s); R.setdefault('dnf', []).append((e['dnf'], None, P.bb_pred(f, None), P.bb_pred(f, e['ck'], 'raw'), P.bb_pred(f, e['ck'])))
            f = P.pass_fit(tr, s, SIG) if len(e['pass']) > 20 else None; f and R.setdefault('pass', []).append((e['pass'], None, f['level'], f['level'] * f['raw'].get(e['ck'], 1.), f['level'] * f['r'].get(e['ck'], 1.)))
    T = {}
    for k, v in R.items():
        d = []
        for o in v:
            if k in ('SC', 'VSC', 'RED'): d.append([-(xlogy(o[0], m) - m) for m in o[2:]])
            elif k == 'dnf': d.append([-(o[0][0] * np.log(m) + (o[0][1] - o[0][0]) * np.log(1 - m)) / o[0][1] for m in o[2:]])
            elif k == 'pass':
                a = []
                for m in o[2:]: p = np.clip(P.pprob(o[0], m, SIG), 1e-9, 1 - 1e-9); a.append(-(o[0][:, 2] * np.log(p) + (1 - o[0][:, 2]) * np.log(1 - p)).mean())
                d.append(a)
            else: d.append([(o[0] - m) ** 2 for m in o[2:]])
        d = np.array(d); ix = np.random.default_rng(1).integers(0, len(d), (4000, len(d))); ci = lambda j, i: [float(q) for q in np.quantile((d[:, j] - d[:, i])[ix].mean(1), [.025, .975])]
        T[k] = dict(n=len(d), metric='NLL' if k in ('SC', 'VSC', 'RED', 'dnf', 'pass') else 'MSE', glob=float(d[:, 0].mean()), raw=float(d[:, 1].mean()), shrunk=float(d[:, 2].mean()), shr_minus_glob=ci(2, 0), shr_minus_raw=ci(2, 1), corr_shrunk=float(np.corrcoef([o[0] for o in v], [o[4] for o in v])[0, 1]) if k not in ('dnf', 'pass') else None)
    return T
for mode in ('strict', 'deploy'):
    out[mode] = run(mode); print(mode)
    for k, t in out[mode].items(): print(f"{k:11s} n={t['n']} {t['metric']} glob {t['glob']:.4g} raw {t['raw']:.4g} shrunk {t['shrunk']:.4g}  shr-glob CI {np.round(t['shr_minus_glob'],4)}  shr-raw CI {np.round(t['shr_minus_raw'],4)} corr {t['corr_shrunk']}")
ids = P.Q.races(); f = P.fit_all(E + [P.extract(c) for c in ids], 2026); nm = {e['ck']: e['circuit'] for e in E}; nm.update({P.Q.WK[c]['Race']['ck']: c for c in ids})
for k in ('pit', 'neu', 'start', 'net0', 'net1', 'net2'): print(k, 'levels', {s: round(float(x), 3) for s, x in f[k]['levels'].items()}, 'tu', round(f[k]['tu2'] ** .5, 4), 'te', round(f[k]['te2'] ** .5, 4), 'u', {nm[c]: round(float(x), 3) for c, x in sorted(f[k]['u'].items(), key=lambda z: z[1])})
for k in ('SC', 'VSC', 'RED'): print(k, 'level', round(f[k]['level'], 4), 'a', f[k]['a'], 'b', f[k]['b'], {nm[c]: round(x, 2) for c, x in sorted(f[k]['r'].items(), key=lambda z: z[1])})
print('dnf', f['dnf']['level'], f['dnf']['a'], f['dnf']['b'], {nm[c]: round(x, 2) for c, x in sorted(f['dnf']['off'].items(), key=lambda z: z[1])})
print('pass', f['pass']['lam'], 'a', f['pass']['a'], {nm[c]: round(x, 2) for c, x in sorted(f['pass']['r'].items(), key=lambda z: z[1])})
json.dump(out, open('loso.json', 'w'), indent=1)
