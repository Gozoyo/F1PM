import method as B, numpy as np, json, pickle
from blend import fit_benter_minutes
r=json.load(open('results.json',encoding='utf8'))['variants']; b=json.load(open('../baseline/results.json',encoding='utf8'))['variants']
for v in B.VARIANTS:
    o=r[v]; print(v,round(o['ll'],4),'brier',round(o['brier'],4),'vs mkt %+.3f [%+.3f,%+.3f] %d'%(*[o['diff'][k] for k in('mean','lo','hi')],o['wins']),{k:'%.3f vs %.3f'%(s['ll'],s['mkt_add']) for k,s in o['seg'].items()},o['trade']['theta_final'],round(o['trade']['fees'],1))
for k in r['A3']['per_race']:
    print('%5s'%k,'add %.3f v2 %.3f'%(r['A3']['per_race'][k]['ll_add'],b['v2']['per_race'][k]['ll']),*['%s %.3f'%(v,r[v]['per_race'][k]['ll']) for v in B.VARIANTS],'|',b['benter_add']['per_race'][k]['ll'].__round__(3))
Q=B.Q; P=pickle.load(open('preds.pkl','rb')); ev=Q.races()
for v in('A2','A3'):
    S=[(np.log(Q.load(q)['pa']),np.log(P[v][q]),Q.load(q)['w']) for q in ev]; print(v,fit_benter_minutes(S),B.shrunk(S))
for c in ('AUS','LASV','MEX','AZE','QATA','DUT'):
    z=Q.load(c); w=z['w']; print(c,z['win'],[(int(z['lap'][k]),z['stat'][k][0],round(z['pa'][k,w],2),round(P['A3'][c][k,w],2)) for k in range(0,len(z['G']),7)])
