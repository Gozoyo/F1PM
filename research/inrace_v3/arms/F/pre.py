import method as F, time
from multiprocessing import Pool
def j(c):
    t = time.time(); P = F.first([x for x in F.Q.races() if x != c], c); return c, P['F_circ'].shape, round(time.time() - t)
if __name__ == '__main__':
    print('PASS_MODE', F.PASS_MODE)
    L = sorted(F.Q.races(), key=lambda c: -len(F.Q.load(c)['G']))
    with Pool(5) as p:
        for r in p.imap_unordered(j, L): print(*r, flush=True)
