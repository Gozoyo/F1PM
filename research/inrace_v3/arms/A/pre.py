import method as B
from multiprocessing import Pool
def j(c):
    P = B.first([x for x in B.Q.races() if x != c], c); print(c, P['A1'].shape, flush=True)
if __name__ == '__main__':
    B.A.hist_stats(); [B.A.race_stats(B.Q.loadX(c)) for c in B.Q.races()]
    with Pool(5) as p: p.map(j, B.Q.races(), chunksize=1)
