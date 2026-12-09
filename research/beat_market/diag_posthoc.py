"""Post-hoc diagnostic (not used for any fit): why v2 likes ANT under the Monza red flag, and VSC-stop pricing at 14:20."""
import sys;from pathlib import Path;sys.path.insert(0,str(Path(__file__).resolve().parent))
import model_v2 as M,numpy as np
Xs={c:M.load(c) for c in('BEL','HUN','DUT')};th=M.fit(list(Xs.values()));X=M.load('ITA');A=X['AC'].index('ANT')
for h in('13:30','14:20'):
    s=M.state(X,M.ep(f'2026-09-06T{h}:00Z'),th); print(h,'as is',round(M.simulate(s,th)[A],3),'slope',s['slope'].round(3),'sd',s['slsd'].round(3))
    z=dict(s,slope=np.full(3,s['slope'].mean())); print('  one slope for all compounds',round(M.simulate(z,th)[A],3))
    z=dict(s,slope=np.full(3,.048)); print('  all compounds at training-race slope .048',round(M.simulate(z,th)[A],3))
