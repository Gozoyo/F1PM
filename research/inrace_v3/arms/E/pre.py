from evlib import *
from multiprocessing import Pool
def one(c):
    ev = Q.races(); return c, len(race_events(c, ev)), len(hist_events([x for x in ev if x != c]))
if __name__ == '__main__':
    ev = Q.races(); law(ev); lw = law(ev); print('law', lw['g'], lw['ratio'], lw['n'], lw['ngreen'], lw['fg'], {s: (len(d), np.round(np.quantile(d, [.1, .5, .9]))) for s, d in lw['dur'].items()}, len(hist_ok()))
    with Pool(5) as p:
        for r in p.imap_unordered(one, ev): print(*r, flush=True)
