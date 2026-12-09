"""Training races only: how often does the running flag drop a classified finisher, or keep a retired car?"""
import sys;from pathlib import Path;sys.path.insert(0,str(Path(__file__).resolve().parent))
import model_v2 as M,numpy as np
Xs={c:M.load(c) for c in('BEL','HUN','DUT')};th=M.fit(list(Xs.values()))
for c,X in Xs.items():
    fin=[d for d in X['DN'] if max((l['n'] for l in X['laps'] if l['d']==d),default=0)>=X['NL']-4];bad=[];keep=[];G=M.minutes(X)
    for T in G:
        s=M.state(X,T,th)
        for d in X['DN']:
            i=X['IX'][d]
            if d in fin and not s['run'][i]: bad.append((M.hm(T),X['AC'][i]))
            if d not in fin and s['run'][i]:
                l=X['_iv'][d][0][-1]
                if T>l+60: keep.append((M.hm(T),X['AC'][i]))
    print(c,len(G),'finisher flagged out',len(bad),bad[:8],'| retired kept >60s',len(keep),keep[:12])
