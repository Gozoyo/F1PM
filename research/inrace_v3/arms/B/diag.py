import sys,json,numpy as np
sys.path.insert(0,'arms/B'); import method as m
Q=m.Q; r=json.load(open('arms/B/results.json'))['variants']; ev=Q.races()
for v,o in r.items():
    print(v,round(o['diff']['mean'],3),'CI',[round(o['diff'][k],3) for k in('lo','hi')],o['wins'],'brier',round(o['brier'],4),{k:(round(s['ll'],3),round(s['mkt_add'],3),round(s['vs_add']['mean'],3),round(s['vs_add']['lo'],3),round(s['vs_add']['hi'],3)) for k,s in o['seg'].items()},'theta',o['trade']['theta_final'],round(o['trade']['fees'],1))
print('race',*r); 
for c in ev: print(c,round(r['B_gbm']['per_race'][c]['ll_add'],3),*[round(o['per_race'][c]['ll'],3) for o in r.values()])
for v in('B_logit','B_ens'): print(v,m.weights(ev,v))
# calibration slope on 2026 (diagnostic)
import pickle; P=pickle.load(open('arms/B/preds.pkl','rb'))
for v in('B_logit','B_gbm','B_ens'): c=m.T0.calib([P[v][q] for q in ev],[Q.load(q)['w'] for q in ev]); print(v,'slope',round(c['slope'],2),[(round(a[2],2),round(a[3],2)) for a in c['table'][3:]])
