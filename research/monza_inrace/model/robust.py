import sys, io, contextlib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
with contextlib.redirect_stdout(io.StringIO()):
    import analyse as A
import numpy as np
M=A.M; G=A.G; T=A.T; PTS=A.PTS
lo_,hi_=M.ep('2026-09-06T13:48:00Z'),M.ep('2026-09-06T14:55:00Z')
rng=np.random.default_rng(1)
f=lambda x,y,L:np.corrcoef(x[:len(x)-L] if L>=0 else x[-L:],y[L:] if L>=0 else y[:L])[0,1]
for d in ('ANT','RUS','VER'):
    m=G[(G>=lo_)&(G<=hi_)]; i=A.AC.index(d)
    x=np.diff([A.P[max(t for t in PTS if T[t]<=q)][i] for q in m]); y=np.diff(A.MK.loc[m,d].values)
    L=max(range(-5,6),key=lambda q:f(x,y,q)); u=x[:len(x)-L] if L>=0 else x[-L:]; v=y[L:] if L>=0 else y[:L]
    pr=(u-u.mean())*(v-v.mean()); j=int(np.argmax(abs(pr)))
    null=[max(f(np.roll(x,s),y,q) for q in range(-5,6)) for s in rng.integers(6,len(x)-6,2000)]
    W=max(range(-15,16),key=lambda q:f(x,y,q))
    print(d,'peak',L,round(f(x,y,L),3),'| drop biggest minute',M.hm(m[(j if L>=0 else j-L)+1]),round(np.corrcoef(np.delete(u,j),np.delete(v,j))[0,1],3),'| circ-shift p(max)',round(float(np.mean(np.array(null)>=f(x,y,L))),3),'| widest -15..15 peak',W,round(f(x,y,W),3))
print('raw bid/ask/normalised, sum of mids')
for q in ('13:50','13:54','13:56','13:58','14:00','14:03','14:18','14:20','14:34','14:36','14:37','14:38','14:40','14:48','14:49','14:50','14:51','14:53'):
    t=M.ep('2026-09-06T'+q+':00Z'); print(q,[(d,round(float(A.b.at[t,d]),2),round(float(A.a.at[t,d]),2),round(float(A.MK.at[t,d]),3)) for d in('ANT','RUS')],round(float(A.mid.loc[t].sum()),3))
