import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import method as B, panel as Q
from multiprocessing import Pool
def j(c):
    P = B.v2([x for x in Q.races() if x != c], c); print(c, P.shape, flush=True)
if __name__ == '__main__':
    with Pool(9) as p: p.map(j, Q.races(), chunksize=1)
