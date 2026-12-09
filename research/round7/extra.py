"""Post-hoc (flagged in-sample) checks suggested by Parts B/C: buying the late favourite; survival-model YES bets after half distance."""
from r7 import *
LD = load_pkl(CACHE / 'lap18.pkl'); R = list(LD); C = json.loads((HERE / 'partC.json').read_text())
res = {}
for thr_f in (.5, .75, .9):
    for thr_p in (.7, .9):
        x = []; info = []
        for c in R:
            d = LD[c]; t = np.where(d['frac'] >= thr_f)[0]
            if not len(t): x.append(0.); continue
            t = t[0]; j = int(np.nanargmax(d['mid'][t])); a = d['ask1'][t, j]
            if d['mid'][t, j] >= thr_p and np.isfinite(a) and .01 <= a <= .99:
                y = float(j == d['w']); x.append((y - a - fee(a)) / (a + fee(a))); info.append((c, round(float(a), 3), y))
            else: x.append(np.nan)
        x = np.array(x); ok = np.isfinite(x)
        res[f'fav_mid>={thr_p}_at_frac>={thr_f}'] = dict(all=boot(x[ok]), first9=boot(x[:9][ok[:9]]), last9=boot(x[9:][ok[9:]]), bets=info)
bets = C['trade']['logit|per_bucket']['bets']
pr = [sum(b['pnl'] for b in bets if b['race'] == c and b['side'] > 0 and b['frac'] >= .5) for c in R]
res['logit_yes_after_half_$10_per_race'] = boot(pr)
jdump(res, HERE / 'extra.json')
for k, v in res.items(): print(k, fmt(v['all'] if 'all' in v else v), ('first9 ' + fmt(v['first9']) + ' last9 ' + fmt(v['last9']) + ' n ' + str(len(v['bets']))) if 'all' in v else '')
