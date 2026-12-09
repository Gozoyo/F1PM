import method as B, numpy as np
A, Q = B.A, B.Q; n = bad = 0; th = A.fit([A.race_stats(Q.loadX(c)) for c in Q.races() if c not in ('MEX', 'LASV', 'MON', 'DUT')], A.hist_stats())
for c in ('MEX', 'LASV', 'MON', 'DUT'):
    X = Q.loadX(c); m = 0
    for T in A.M.minutes(X)[::4]:
        Y = A.M.truncate(X, T)
        for mi, h in ((False, A.HYP), (True, A.HYP), (True, B.HY)): n += 1; bad += not B.same(A.state(X, T, th, mi, h), A.state(Y, T, th, mi, h))
        # inputs after T corrupted as well: winner column never read
        Y['w'] = 0; Y['win'] = None
    print(c, n, bad, flush=True)
