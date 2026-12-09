"""check that the M1 pass-suppression switch is live: in every Y/DY minute sampled in dev, does it change any path? (zy forced to -5 as an extreme)"""
import mc_m as S, dev as DV, numpy as np, pickle
A, M = S.A, S.M; R = pickle.load(open('dev_raw.pkl', 'rb')); ids = A.hist_ids(); th = A.fit([], [A.race_stats(A.hist_X(i)) for i in ids]); mp = pickle.load(open('params_full.pkl', 'rb'))
for i in ids:
    if not (R[i]['A3'][:, 3] >= 3).any(): continue
    X = A.hist_X(i); G = M.minutes(X) if any(r['m'].startswith('CHEQ') for r in X['rc']) else None
    if G is None: continue
    for T in G[2::6][R[i]['A3'][:, 3] >= 3]:
        s = S.state(X, T, th, DV.HY); o = {}
        for n, z in (('off', None), ('fit', mp['zy']), ('-5', -5.)):
            o[n] = S.sim(s, th, DV.HY, dict(mp, zy=z if z is not None else 0.), dict(S.SW0, sup=int(z is not None)), 1000, None)
        print(i, s['cat'], s['stat'], 'zy', round(mp['zy'], 3), 'order cells changed fit', int((o['fit'][1] != o['off'][1]).sum()), 'extreme', int((o['-5'][1] != o['off'][1]).sum()), 'max dp', round(float(abs(o['fit'][0] - o['off'][0]).max()), 4), round(float(abs(o['-5'][0] - o['off'][0]).max()), 4))
