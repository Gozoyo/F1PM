"""Aggregate the 18 dry 2026 minute panels to laps: quotes, model prices, current leader. Read-only use of inrace_v3/round5/round6 caches."""
from r7 import *
sys.path.insert(0, str(REV / 'inrace_v3' / 'core'))
import panel as Q
RACES = Q.races()


def build():
    f = CACHE / 'lap18.pkl'
    if f.exists(): return load_pkl(f)
    A3 = load_pkl(REV / 'inrace_v3' / 'arms' / 'A' / 'preds.pkl')['A3']
    C1 = load_pkl(REV / 'inrace_v3' / 'arms' / 'C' / 'preds.pkl')['C1now']
    E = load_pkl(REV / 'round6' / 'backtest' / 'c1_expanding.pkl')
    L = {r['meta']['code']: r for r in load_pkl(CACHE / 'laps.pkl')}
    out = {}
    for c in RACES:
        P = Q.load(c); lap = np.asarray(P['lap']); nm = len(P['G']); AC = list(P['AC']); NL = int(P['NL'])
        mods = dict(C1_loro=np.asarray(C1[c], float), A3_loro=np.asarray(A3[c], float))
        if c in E: mods['C1_exp'] = np.asarray(E[c]['C1now'], float); mods['v2_exp'] = np.asarray(E[c]['v2'], float)
        for k, v in mods.items(): assert v.shape == P['bid'].shape, (c, k, v.shape)
        R = L[c]; lead = {r['n']: r['leader'] for r in R['rows']}; rows = {r['n']: r for r in R['rows']}
        ns, ks = [], []
        for n in range(0, NL + 1):
            idx = np.where(lap == n)[0]
            if len(idx) == 0 or idx[0] + 1 >= nm: continue
            ns.append(n); ks.append(int(idx[0]))
        ns = np.array(ns); ks = np.array(ks)
        li = np.array([AC.index(lead[n]) if n in lead and lead[n] in AC else -1 for n in ns])
        d = dict(code=c, NL=NL, n=ns, k=ks, frac=ns / NL, AC=AC, w=int(P['w']), win=P['win'], leader=li,
                 mid=P['mid'][ks], pa=P['pa'][ks], bid=P['bid'][ks], ask=P['ask'][ks], bid1=P['bid'][ks + 1], ask1=P['ask'][ks + 1], stat=np.asarray(P['stat'])[ks],
                 models={k: v[ks] for k, v in mods.items()}, lap_rows={n: rows[n] for n in ns if n in rows})
        out[c] = d
        print(c, 'laps', len(ns), 'of', NL + 1, 'leader missing', int((li < 0).sum()), 'models', list(mods))
    f.write_bytes(pickle.dumps(out)); return out


if __name__ == '__main__': build()
