import pool as P, mc, numpy as np, time
Q, M = P.Q, P.M
def exact():
    """lam absent and N=5000: identical to v2"""
    th = M.fit([Q.loadX(x) for x in ('AUS', 'CHI', 'JAP')]); mc.N = 5000; n = 0
    for c in ('HUN', 'MON', 'MEX'):
        X = Q.loadX(c); G = M.minutes(X)
        for k in (2, 45, 80):
            s = M.state(X, G[k], th); t = time.time(); a = M.simulate(s, th); t1 = time.time(); b = mc.simulate(s, th); t2 = time.time(); assert np.array_equal(a, b), (c, k); n += 1
            print(c, k, 'v2 %.2fs' % (t1 - t), 'fast %.2fs' % (t2 - t1), flush=True)
            mc.simulate(s, {**th, 'lam': .5}); print('   lam %.2fs' % (time.time() - t2))
    mc.N = 2000; print('exact reproduction', n, 'states OK')



def trunc():
    """state and probabilities unchanged when everything after T is physically deleted; the fitted model never contains the predicted race"""
    import method as F
    for c in ('MON', 'ITA', 'MEX', 'LASV', 'SIN'):
        th, f = F.fitted([x for x in Q.races() if x != c], c); X = Q.loadX(c); ck = Q.WK[c]['Race']['ck']; n = 0
        assert all(F.key([x for x in Q.races()], c) != F.key([x for x in Q.races() if x != z], c) for z in Q.races() if z != c)
        for v in ('F_global', 'F_circ', 'F_circ_pass'):
            t = F.params(f, th, ck, X['NL'], v)
            for T in M.minutes(X)[3::9]:
                a, b = mc.state(X, T, t), mc.state(M.truncate(X, T), T, t)
                for q in a: assert (a[q] == b[q] if isinstance(a[q], str) else np.allclose(a[q], b[q], equal_nan=True)), (c, v, q)
                if n % 5 == 0: assert np.array_equal(mc.simulate(a, t), mc.simulate(b, t))
                n += 1
        print(c, 'truncation OK', n, 'states', flush=True)


if __name__ == '__main__': exact(); trunc()
