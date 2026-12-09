"""POST-HOC (after the declared splits): (1) B0 / DF4 with the official starting grid (publication time unproven: may contain information after T1), (2) drop-one-race influence, (3) number of nominally significant splits expected by chance (sign-flip permutation)."""
import sys; from pathlib import Path
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H.parent / 'form'))
import pl as P, run as RN, numpy as np, pandas as pd, pickle, json
Z = pickle.loads((H.parent / 'form' / 'preds.pkl').read_bytes()); D, idx, MK = Z['D'], Z['idx'], Z['MK']; T = pd.read_csv(H / 'per_race.csv'); out = {}
for r in D:
    g = [r['grid'].get(d) for d in r['nums']]; n = len(g); r['f']['lgg'] = np.log([x if x else n for x in g]); r['okg'] = sum(x is not None for x in g) >= 15
DG = {}
for v, cols in (('B0_grid', ['lgg', 'gap', 'cons']), ('DF4_grid', ['lgg', 'gap', 'DF4'])):
    d, dp, code = [], [], []
    for i in MK:
        tr = [h for h in D[:i] if h['okg']]; r = D[i]; th = P.fit(tr, cols); p = P.soft(P.util(th, r, cols)); w = r['w']; pa = MK[i]['pa']; d.append(-np.log(p[w]) + np.log(pa[w])); dp.append(-np.log(P.soft(.5 * np.log(p) + .5 * np.log(pa))[w]) + np.log(pa[w])); code.append(r['code'])
    d = np.array(d); dp = np.array(dp); po = np.isin(code, ['MEX', 'BRAZ', 'LASV', 'QATA']); pen = T.penalty_top6.values
    out[v] = dict(all22=RN.boot(d), pool=RN.boot(dp), post_austin=RN.boot(d[po]), through_austin=RN.boot(d[~po]), penalty_races=RN.boot(d[pen]), no_penalty=RN.boot(d[~pen]), per_race=dict(zip(code, d.round(3).tolist()))); print(v, {k: {a: (round(b, 3) if b is not None else None) for a, b in x.items()} for k, x in out[v].items() if k != 'per_race'}, out[v]['per_race'])
for c in ('d_B0', 'd_BEST(DF4)', 'pool_B0'): out['drop_one_' + c] = {r: float(T[c][T.race != r].mean()) for r in T.race}
print({k: (round(min(v.values()), 3), round(max(v.values()), 3)) for k, v in out.items() if k.startswith('drop')})
# chance: permute race labels of the scenario masks against the differences, count |splits with bootstrap CI excluding 0 and n >= 8|
SP = pd.read_csv(H / 'scenarios.csv'); masks = [T.fav_is_pole, ~T.fav_is_pole, T.gap12 < .15, T.gap12 >= .15, T.penalty_top6, ~T.penalty_top6, T.sprint, ~T.sprint, T.street, ~T.street, T.half == 'early', T.half == 'late', T.fav_price < .5, T.fav_price >= .5, ~T.wet]; rng = np.random.default_rng(598); cnt = []
for _ in range(400):
    x = rng.permutation(T.d_B0.values); k = 0
    for m in masks:
        z = x[np.asarray(m, bool)]
        if len(z) < 8: continue
        q = z[rng.integers(0, len(z), (800, len(z)))].mean(1); k += (np.quantile(q, .025) > 0) | (np.quantile(q, .975) < 0)
    cnt.append(k)
out['perm_strong_splits'] = dict(mean=float(np.mean(cnt)), p95=float(np.quantile(cnt, .95)), n_masks=len(masks)); print(out['perm_strong_splits'])
(H / 'posthoc.json').write_text(json.dumps(out, indent=1, default=float))
