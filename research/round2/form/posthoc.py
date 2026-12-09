"""POST-HOC (added after seeing the declared results): why the gap coefficient flips on 2023-25, whether DF4 survives other training sets, and leave-one-driver checks. Not used for selection."""
import data as DT, features as FT, pl as P, run as RN, numpy as np, json, pickle, pandas as pd
Z = pickle.loads((DT.F / 'preds.pkl').read_bytes()); D, idx, LL, MK = Z['D'], Z['idx'], Z['LL'], Z['MK']
for r in D:
    r['f']['gapc'] = np.minimum(r['f']['gap'], 1.5); q = r['f']['lg']; r['f']['DFd'] = r['f']['DF4'] - r['f']['EW4']
V = {'G_cap15': (['lg', 'gapc'], 'all'), 'B0_cap15': (['lg', 'gapc', 'cons'], 'all'), 'DF4_cap15': (['lg', 'gapc', 'DF4'], 'all'), 'DF4_26only': (['lg', 'gap', 'DF4'], '26'), 'DF4_disc': (['lg', 'gap', 'DF4'], 'disc'), 'DF4+EW4': (['lg', 'gap', 'DF4', 'EW4'], 'all'), 'DF4+LR_team': (['lg', 'gap', 'DF4', 'LR_team'], 'all'), 'DF4-only': (['DF4'], 'all'), 'lg-only': (['lg'], 'all')}
rows, pr = [], {}
for v, (cols, mode) in V.items():
    for i in idx:
        r = D[i]; tr = D[:i]; assert all(h['T1'] < r['T1'] for h in tr); w = None
        if mode == '26':
            tr = [h for h in tr if h['year'] == 2026]
            if len(tr) < 5 or r['year'] != 2026: continue
        if mode == 'disc': w = [.3 if r['year'] > h['year'] else 1. for h in tr]
        th = P.fit(tr, cols, 1., w); pr.setdefault(v, {})[i] = P.soft(P.util(th, r, cols))
    ii = list(pr[v]); l = np.array([-np.log(pr[v][i][D[i]['w']]) for i in ii]); b0 = LL['B0'].loc[ii].values; y = np.array([D[i]['year'] for i in ii]); k = [i for i in ii if i in MK]
    m = np.array([-np.log(pr[v][i][D[i]['w']]) + np.log(MK[i]['pa'][D[i]['w']]) for i in k]); pl_ = np.array([-np.log(P.soft(.5 * np.log(pr[v][i]) + .5 * np.log(MK[i]['pa']))[D[i]['w']]) + np.log(MK[i]['pa'][D[i]['w']]) for i in k])
    rows.append(dict(variant=v, n=len(ii), LL=l.mean(), vs_B0=RN.boot(l - b0), by_year={str(q): float((l - b0)[y == q].mean()) for q in sorted(set(y))}, vs_add_2026=RN.boot(m), pool_vs_add_2026=RN.boot(pl_))); print(v, len(ii), round(l.mean(), 4), {a: round(b, 3) for a, b in rows[-1]['vs_B0'].items()}, 'add', round(m.mean(), 3), 'pool', round(pl_.mean(), 3))
# which winners carry DF4's gain
d = LL['DF4'] - LL['B0']; win = pd.Series({i: D[i]['ac'][D[i]['w']] for i in idx}); tab = pd.DataFrame(dict(d=d, win=win)); g = tab.groupby('win').d.agg(['size', 'sum', 'mean']).sort_values('sum'); print(g); lo = {w: RN.boot(d[win != w]) for w in g.index[g['size'] >= 5]}; print({w: {a: round(b, 3) for a, b in v.items()} for w, v in lo.items()})
# the cases where a driver-form model can differ from team form: driver effect vs team-mate
(DT.F / 'posthoc.json').write_text(json.dumps(dict(variants=rows, DF4_gain_by_winner=g.reset_index().to_dict('records'), DF4_without_winner=lo), indent=1, default=float))
