"""Paper experiment 1: does a forgetting factor help DF4?
DF4 already forgets: driver form = exponentially weighted mean of past finish percentiles with half-life 4 races and x0.5 per season boundary
(round2/form/features.py). Here we sweep (i) the feature half-life h in {1,2,3,4,6,8,12,24,no decay} and the season discount b in {1,.5,.25},
and (ii) a SAMPLE forgetting factor in the Plackett-Luce fit (training race j weighted 0.5^((i-1-j)/H), H in {10,20,40}).
Same rolling origin as round 2 (82 races, every fit on earlier races only). Honest selection: nested choice of (h, b) on earlier scored races.
Round-2 code is read, not modified: features.py source is loaded and only the DF half-life loop is widened."""
from rp import *
import types
F2 = REV / 'round2' / 'form'; sys.path.insert(0, str(F2))
import data as DT, pl as PL
HS = [1, 2, 3, 4, 6, 8, 12, 24, 10 ** 6]; BS = [1., .5, .25]; HSAMP = [10, 20, 40]
src = (F2 / 'features.py').read_text(encoding='utf8')
old = "        for h in (4, 8): f[f'DF{h}'] = {d: ew(drvf.get(d, []), i, yr, h) for d in nums}"
assert old in src
new = old + "\n        for h in HS_:\n            for bb in BS_: f[f'DFh{h}_b{bb}'] = {d: ew(drvf.get(d, []), i, yr, h, bound=bb) for d in nums}"
FT = types.ModuleType('features_x'); FT.__dict__['HS_'] = HS; FT.__dict__['BS_'] = BS; exec(compile(src.replace(old, new), 'features_x', 'exec'), FT.__dict__)
G = ['lg', 'gap']; FIRST = 10


def main():
    W, miss = DT.load(); D = FT.build(W); idx = list(range(FIRST, len(D)))
    keys = [f'DFh{h}_b{b}' for h in HS for b in BS]
    LL = {k: [] for k in keys}; LL['B0'] = []; LL['DF4_orig'] = []
    for H in HSAMP: LL[f'DF4_sampleH{H}'] = []
    for i in idx:
        r = D[i]; tr = D[:i]; w = r['w']
        for k in keys + ['B0', 'DF4_orig']:
            cols = G + ['cons'] if k == 'B0' else G + (['DF4'] if k == 'DF4_orig' else [k]); th = PL.fit(tr, cols); LL[k].append(-math.log(max(PL.soft(PL.util(th, r, cols))[w], 1e-4)))
        for H in HSAMP:
            cols = G + ['DF4']; th = PL.fit(tr, cols, 1., [.5 ** ((i - 1 - j) / H) for j in range(i)]); LL[f'DF4_sampleH{H}'].append(-math.log(max(PL.soft(PL.util(th, r, cols))[w], 1e-4)))
        if i % 10 == 0: print(i, flush=True)
    L = {k: np.array(v) for k, v in LL.items()}; ref = L['DFh4_b0.5']
    assert np.allclose(ref, L['DF4_orig']), 'DF4 reproduction failed'
    # nested: at race t choose (h, b) with best mean on earlier scored races (>= 10), else DF4
    nest = []; picks = []
    for t in range(len(idx)):
        if t < 10: k = 'DFh4_b0.5'
        else: k = min(keys, key=lambda z: L[z][:t].mean())
        nest.append(L[k][t]); picks.append(k)
    L['NESTED_hb'] = np.array(nest)
    yrs = np.array([D[i]['year'] for i in idx])
    out = dict(n=len(idx), grid={k: dict(ll=float(L[k].mean()), minus_DF4=boot(L[k] - ref), by_year={int(y): float((L[k] - ref)[yrs == y].mean()) for y in sorted(set(yrs))}) for k in L},
               picks_last=picks[-1], picks_count={k: picks.count(k) for k in set(picks)}, fam=None)
    fam = multi({k: L[k] - ref for k in L if k not in ('DFh4_b0.5', 'DF4_orig')}); out['holm'] = {k: dict(p_holm=v['p_holm'], verdict=v['verdict']) for k, v in fam.items() if not k.startswith('_')}
    jdump(out, HERE / 'forget.json'); (CACHE / 'forget.pkl').write_bytes(pickle.dumps(dict(L=L, idx=idx, years=yrs, HS=HS, BS=BS)))
    for k in sorted(L, key=lambda z: L[z].mean()): print(f'{k:16s} {L[k].mean():.4f} {fmt(out["grid"][k]["minus_DF4"], 4)} holm {out["holm"].get(k, {}).get("p_holm", "")}')
    print('nested picks', out['picks_count'])


if __name__ == '__main__': main()
