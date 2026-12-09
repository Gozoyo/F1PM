"""Checks on the three TRAINING races only: fitted parameters, look-ahead proof by physical truncation, running-car flags. Monza is not loaded."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
import model_v2 as M, time, numpy as np, json
Xs = {c: M.load(c) for c in ('BEL', 'HUN', 'DUT')}
for c, X in Xs.items(): print(c, M.hm(X['T0']), [(M.hm(t), s) for t, s in X['status'][1:]], X['fp'])
for tr in (('BEL', 'HUN', 'DUT'), ('HUN', 'DUT'), ('BEL', 'DUT'), ('BEL', 'HUN'), ('BEL',), ('HUN',), ('DUT',)):
    th = M.fit([Xs[c] for c in tr]); print(tr, json.dumps({k: v for k, v in th.items() if k not in ('fp_net', 'neu_detail')}, default=float));
    if len(tr) == 3: print(th['neu_detail']); TH = th
for c, X in Xs.items():
    o = []; t0 = time.time(); G = M.minutes(X)
    for T in G[::9]:
        s = M.state(X, T, TH); p = M.simulate(s, TH); Y = M.state(M.truncate(X, T), T, TH)
        for k in s: assert (s[k] == Y[k] if isinstance(s[k], str) else np.allclose(s[k], Y[k], equal_nan=True)), (c, M.hm(T), k, s[k], Y[k])
        o.append((M.hm(T)[:5], s['lap'], round(s['frac'], 2), s['stat'], int(s['run'].sum()), [(X['AC'][i], round(float(p[i]), 2)) for i in np.argsort(-p)[:3]], s['slope'].round(3).tolist()))
    print(c, round(time.time() - t0, 1), 's', len(G), 'minutes'); [print('  ', z) for z in o]
