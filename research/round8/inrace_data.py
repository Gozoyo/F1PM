"""Assemble the 18 in-race minute panels (market, state, model prices) into one cache. Read-only use of inrace_v3 / round6 caches."""
from r8 import *
sys.path.insert(0, str(REV / 'inrace_v3' / 'arms' / 'B'))
import features as F            # arm B: state tables + designs (read-only; tables are cached)
RACES = ['AUS', 'CHI', 'JAP', 'MIA', 'MON', 'BAR', 'AUT', 'BRI', 'BEL', 'HUN', 'DUT', 'ITA', 'SPA', 'AZE', 'SIN', 'MEX', 'LASV', 'QATA']
PRIMARY = RACES[5:]


def build():
    f = CACHE / 'inrace.pkl'
    if f.exists(): return load_pkl(f)
    A3 = load_pkl(REV / 'inrace_v3' / 'arms' / 'A' / 'preds.pkl')['A3']; C1 = load_pkl(REV / 'inrace_v3' / 'arms' / 'C' / 'preds.pkl')['C1now']
    E = load_pkl(REV / 'round6' / 'backtest' / 'c1_expanding.pkl')
    out = {}
    for c in RACES:
        P = load_pkl(REV / 'inrace_v3' / 'cache' / f'panel_{c}.pkl'); T = F.table(c)
        assert list(T['AC']) == list(P['AC']) and np.array_equal(T['G'], P['G']), c
        Rr = T['R'].astype(float); IX = F.IX
        rem = np.maximum(Rr[:, 0, IX['rem']], .1)
        el = (np.asarray(P['G'], float) - P['T0']) / 60; done = P['NL'] - rem
        mpl = np.where(done >= 2, el / np.maximum(done, 1e-9), 1.6); mpl = np.clip(mpl, .9, 4.)
        d = dict(code=c, G=np.asarray(P['G']), NL=int(P['NL']), AC=list(P['AC']), w=int(P['w']), bid=P['bid'], ask=P['ask'], mid=P['mid'], pa=P['pa'],
                 lap=np.asarray(P['lap']), frac=np.asarray(P['frac']), stat=np.asarray(P['stat']), rem=rem, Rmin=rem * mpl, R=Rr,
                 A3=np.asarray(A3[c], float), C1_loro=np.asarray(C1[c], float))
        if c in E: d['C1_exp'] = np.asarray(E[c]['C1now'], float); d['v2_exp'] = np.asarray(E[c]['v2'], float)
        for k in ('A3', 'C1_loro', 'C1_exp'):
            if k in d: assert d[k].shape == P['bid'].shape
        out[c] = d
        print(c, 'minutes', len(d['G']), 'NL', d['NL'], 'C1_exp' in d, 'mpl median %.2f' % np.median(mpl))
    f.write_bytes(pickle.dumps(out)); return out


def hist():
    """dry 2023-25 state tables with winners (training only for state models)"""
    f = CACHE / 'hist_state.pkl'
    if f.exists(): return load_pkl(f)
    out = []
    for i in F.hist_ids():
        T = F.table(i)
        if T['w'] is None: continue
        out.append(dict(id=i, R=T['R'], w=int(T['w']), NL=T['NL'], frac=T['frac']))
    print('hist races', len(out)); f.write_bytes(pickle.dumps(out)); return out


if __name__ == '__main__': build(); hist()
