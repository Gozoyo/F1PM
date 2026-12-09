import sys; sys.path.insert(0,'core'); sys.path.insert(0,'arms/baseline')
import panel as Q, evaluate as E, numpy as np, pickle
from blend import fit_benter_minutes, pool_t
from scipy.optimize import minimize_scalar
ev=Q.races(); Z={c:Q.load(c) for c in ev}; P=pickle.load(open('arms/baseline/preds.pkl','rb'))
def sharp(train):
    f=lambda a: np.mean([E.ll(pool_t(Z[q]['pm'],Z[q]['pm'],[a,0]),Z[q]['w']).mean() for q in train]); return minimize_scalar(f,bounds=(.3,4),method='bounded').x
A={c:sharp([q for q in ev if q!=c]) for c in ev}; S={c:pool_t(Z[c]['pm'],Z[c]['pm'],[A[c],0]) for c in ev}
def addi(c):  # additive de-vig: subtract a common amount per contract, floor
    m=np.where(np.isnan(Z[c]['mid'])|(Z[c]['mid']<=0),.0005,Z[c]['mid']); lo=np.zeros(len(m)); hi=np.full(len(m),.2)
    for _ in range(60):
        x=(lo+hi)/2; t=np.maximum(m-x[:,None],.0002).sum(1); lo=np.where(t>1,x,lo); hi=np.where(t>1,hi,x)
    p=np.maximum(m-hi[:,None],.0002); return p/p.sum(1,keepdims=True)
D={c:addi(c) for c in ev}
for n,p in dict(mkt_pow=S,mkt_add=D).items():
    s=E.score(p); t,_=E.trade_test(p); print(n,round(s['ll'],4),{k:round(v,3) for k,v in s['diff'].items()},s['wins'],{k:round(v,2) for k,v in t['pnl'].items()},t['n_trades'])
print('a',{c:round(v,2) for c,v in A.items()})
print('%5s %6s %6s %6s %6s %6s %6s win'%('race','mkt','pow','add','v2','bent','over'))
for c in ev:
    w=Z[c]['w']; print('%5s'%c,*['%6.3f'%E.ll(x,w).mean() for x in (Z[c]['pm'],S[c],D[c],P['v2'][c],P['benter'][c])],'%.3f'%Z[c]['over'].mean(),Z[c]['win'])
b=fit_benter_minutes([(np.log(Z[q]['pm']),np.log(P['v2'][q]),Z[q]['w']) for q in ev]); print('benter all',b)
# spread of mid: how much of overround is 1-cent-tick floor on dead cars
c='AUT'; z=Z[c]; k=40; print(sorted(zip(np.round(z['mid'][k],4),z['bid'][k],z['ask'][k],z['AC']),reverse=True)[:22])
