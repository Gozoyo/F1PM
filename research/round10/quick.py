from r10 import *
M=load_pkl(CACHE/'model10.pkl')
def bll(p,y): p=np.clip(p,1e-4,1-1e-4); return -(y*np.log(p)+(1-y)*np.log(1-p))
for nm in 'AB':
    out,coef,th=M[nm]
    print('== design',nm,'fuse',{k:(round(v['a_mkt'],3),round(v['b_race'],3)) for k,v in coef['fuse'].items()})
    for part in ('train','test'):
        R=out[part]; cs=list(R); res={}
        keys=[k for k in ('p','Pr','Pr_nostr','Pr_notrack','Pm','Pf','Pf0','Prc') if k in R[cs[0]][0]]
        for key in keys: res[key]=[np.mean(bll(np.array([o[key] for o in R[c]]),np.array([o['y'] for o in R[c]]))) for c in cs]
        print('  ',part,len(cs),{k:round(np.mean(v),4) for k,v in res.items()})
        for key in keys[1:]: print('      ',key,'-p',fmt(boot(np.array(res[key])-np.array(res['p'])),4))
