"""Build the pre-race (46 races x 5 windows) and in-race inputs. Read-only use of round2/round4/round5/inrace_v3 caches."""
import os
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(_k, '1')
import sys, pickle, math; sys.dont_write_bytecode = True
from pathlib import Path
HERE = Path(__file__).resolve().parent; REV = HERE.parents[1]; sys.path.insert(0, str(HERE)); import guard
sys.path.insert(0, str(REV / 'round5'))
import numpy as np
import b_prerace as BP
PC, PL = BP.PC, BP.PL
WINS = ['T0', 'T1', 'T12', 'H1', 'LO']


def rolling_cols(D, cols, first=10):
    return {i: PL.soft(PL.util(PL.fit(D[:i], cols), D[i], cols)) for i in range(first, len(D))}


def build():
    f = HERE / 'prerace.pkl'
    if f.exists(): return pickle.loads(f.read_bytes())
    pr = pickle.loads((REV / 'round2' / 'form' / 'preds.pkl').read_bytes()); D = pr['D']
    Dg, nfb = BP.grid_rows(D); Pq = BP.rolling(D); Pg = BP.rolling(Dg); P0 = rolling_cols(D, ['DF4'])
    chk = max(float(np.abs(Pq[i] - pr['PR']['DF4'][i]).max()) for i in Pq)
    W, K, EV = PC.load_all(); Q = PC.Quotes(K); Wc = {w['code']: w for w in W}
    idx = [i for i, r in enumerate(D) if r['year'] >= 2025 and r['code'] in EV and 'KXF1RACE' in EV[r['code']] and r['code'] != 'ABUD']
    recs = []
    for i in idx:
        r = D[i]; w = Wc[r['code']]; ev = EV[r['code']]['KXF1RACE']
        T = dict(T0=w['rstart'] - 72 * 3600, T1=w['T1'], T12=w['T1'] + 12 * 3600, H1=w['rstart'] - 3600, LO=w['rstart'])
        MK = {}
        for k, t in T.items():
            q = Q.at(ev, t); mk = BP.market(Q, ev, r['ac'], t)
            ts = [v[3] for v in q.values() if v[3] is not None]; mk['nquoted'] = int(np.isfinite(mk['ask']).sum()); mk['stale_h'] = (t - max(ts)) / 3600 if ts else None
            mk['ok'] = mk['nquoted'] >= 5 and mk['stale_h'] is not None and mk['stale_h'] <= 3
            MK[k] = mk
        gg = int(np.argmin(Dg[i]['gslot']))
        recs.append(dict(i=i, code=r['code'], year=r['year'], circuit=r['circuit'], ac=list(r['ac']), win=r['w'], gap=PC.gap12(w), street=r['circuit'] in BP.STREETH,
                         pole=dict(T1=0, T12=0, H1=gg, LO=gg), base=dict(T1=float(np.mean([D[h]['w'] == 0 for h in range(i)])), T12=float(np.mean([D[h]['w'] == 0 for h in range(i)])),
                         H1=float(np.mean([D[h]['w'] == int(np.argmin(Dg[h]['gslot'])) for h in range(i)])), LO=float(np.mean([D[h]['w'] == int(np.argmin(Dg[h]['gslot'])) for h in range(i)]))),
                         P=dict(T0=P0[i], T1=Pq[i], T12=Pq[i], H1=Pg[i], LO=Pg[i]), MK=MK, T=T))
    out = dict(recs=recs, df4_repro=chk, grid_fallbacks=nfb)
    f.write_bytes(pickle.dumps(out)); return out


def inrace():
    """{code: dict(R=round5 race panel, loro=dict(pool, model), exp=dict(pool, model) or None)}"""
    import a_common as AC
    A = pickle.loads((REV / 'inrace_v3' / 'arms' / 'A' / 'preds.pkl').read_bytes())['A3']
    E = pickle.loads((HERE / 'c1_expanding.pkl').read_bytes()); out = {}
    for c in AC.RACES:
        R = AC.race_data(c)
        out[c] = dict(R=R, loro=dict(pool=R['c1'], model=np.asarray(A[c], float)), exp=dict(pool=np.asarray(E[c]['C1now'], float), model=np.asarray(E[c]['v2'], float)) if c in E else None)
    return out


if __name__ == '__main__':
    o = build(); print('races', len(o['recs']), 'df4 repro', o['df4_repro'], 'grid fallbacks', o['grid_fallbacks'])
    for w in WINS: print(w, 'ok', sum(z['MK'][w]['ok'] for z in o['recs']), '2025', sum(z['MK'][w]['ok'] for z in o['recs'] if z['year'] == 2025), 'max stale h', max((z['MK'][w]['stale_h'] or 0) for z in o['recs'] if z['MK'][w]['ok']))
    I = inrace(); print('inrace', len(I), 'exp', sum(v['exp'] is not None for v in I.values()))
    for c, v in I.items():
        if v['exp'] is not None: assert v['exp']['pool'].shape == v['R']['bid'].shape, c
