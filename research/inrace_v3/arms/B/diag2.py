import sys; sys.path.insert(0,'arms/B'); import method as m, pickle, numpy as np
Q=m.Q; P=pickle.load(open('arms/B/preds.pkl','rb'))['B_gbm']
for c in ('ITA','BAR','QATA','BEL'):
    z=Q.load(c); t=m.F.table(c)['R']; w=z['w']; print(c,'winner',z['win'])
    for k in range(0,len(z['G']),8):
        r=t[k]; l=int(np.argmin(r[:,1])); print(int(z['lap'][k]),z['stat'][k],'p_w %.2f pa %.2f rank %d gap %.1f owed %d need %.1f stops %d'%(P[c][k,w],z['pa'][k,w],r[w,1],r[w,2],r[w,12],r[w,27],r[w,11]),'leader',z['AC'][l],'%.2f'%P[c][k,l],'grid',r[w,19])
