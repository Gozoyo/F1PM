from r11 import *
Z=load_pkl(CACHE/'in11.pkl'); R=Z['ROWS']
def bll(p,y): p=np.clip(p,1e-4,1-1e-4); return -(y*np.log(p)+(1-y)*np.log(1-p))
for s,races in Z['SEASONS'].items():
    T=races[Z['W']:]
    keys=['p','Pr','P_MH','P_MHr','P_F','P_Fr','P_RC','P_RC0']+(['Pmc','P_F3'] if s=='2026' else [])
    per={k:np.array([np.mean(bll(np.array([o[k] for o in R[c]]),np.array([o['y'] for o in R[c]]))) for c in T]) for k in keys}
    print(s,len(T),{k:round(v.mean(),4) for k,v in per.items()})
    for k in keys[1:]: print('   ',k,fmt(boot(per[k]-per['p']),4))
    print('   lams', {k:[Z['COEF'][c][k]['lam'] for c in T] for k in ('F','MH')})
