"""post-hoc diagnostics, written AFTER the scores (not variants): X_MV = D_min without B; Benter weights per fold; power of the truncation test; trading without ITA/BAR; ITA without refit"""
import diag as g, method as m, evaluate as E, numpy as np, json, pickle
from multiprocessing import Pool
Q = m.Q; M = Q.M; EV = Q.races(); m.SPEC['X_MV'] = ['M', 'V']


def mv(c):
    Z = g.Zs(); tr = [x for x in EV if x != c]; h = m.select(Z, 'X_MV', tr); b = m._mod('baseline'); pv = b.v2_single_loro(tr, c); W = b.fit_benter_minutes([(np.log(Q.load(q)['pa']), np.log(pv[q]), Q.load(q)['w']) for q in tr])
    return c, g.L(m.apply(Z[c], 'X_MV', h['b']), Z[c]['w']), h, np.asarray(W).tolist()


def power(c):
    """same comparison with data cut 3 minutes earlier, and with 3 minutes later: both must differ from preds.pkl"""
    Bm = m._mod('B'); X = Q.loadX(c); z = Q.load(c); out = []
    for dt in (-180, 0, 180):
        d = 0.
        for k in np.linspace(5, len(z['G']) - 6, 8).astype(int):
            T = z['G'][k]; R0 = Bm.F.table(c)['R'][k]; d = max(d, float(np.abs(Bm.F.features(M.truncate(X, T + dt), T + dt).astype('f4') - R0).max()))
        out.append(d)
    return c, out


if __name__ == '__main__':
    with Pool(5) as p: r = p.map(mv, EV, chunksize=1); pw = p.map(power, ['ITA', 'AUS', 'DUT'])
    S = json.loads((m.HERE / 'diag.json').read_text())['per_race']; L = {c: x for c, x, _, _ in r}; f = lambda d: f"{d['mean']:+.4f} [{d['lo']:+.3f},{d['hi']:+.3f}]"
    print('X_MV LL', np.mean(list(L.values())), 'D_min-X_MV', f(E.rboot([S['D_min'][c] - L[c] for c in EV])), 'X_MV-D_sharp', f(E.rboot([L[c] - S['D_sharp'][c] for c in EV])), 'X_MV-mkt_add', f(E.rboot([L[c] - S['mkt_add'][c] for c in EV])))
    for c, x, h, W in r: print(c, round(x, 3), 'X_MV la lb b', h['la'], h['lb'], h['b'].round(2), 'benter', np.round(W, 2), 'benter_add', round(S['benter_add'][c], 3), 'D_min', round(S['D_min'][c], 3))
    print('power (max |feature diff| at T-180, T, T+180)', pw)
    R = json.loads((m.HERE / 'results.json').read_text())['variants']
    for v in ('D_full', 'D_intE', 'D_min'):
        pr = R[v]['trade']['per_race']
        for drop in ((), ('ITA',), ('ITA', 'BAR')): print(v, 'PnL without', drop, f(E.rboot([pr[c]['pnl'] for c in EV if c not in drop])))
    for v in ('D_full', 'D_intE'):
        for d in ('ITA', 'LASV'):
            cs = [c for c in EV if c != d]; print(v, 'scoring without', d, 'vs add', f(E.rboot([S[v][c] - S['mkt_add'][c] for c in cs])), 'vs sharp', f(E.rboot([S[v][c] - S['D_sharp'][c] for c in cs])), 'vs benter_add', f(E.rboot([S[v][c] - S['benter_add'][c] for c in cs])), 'vs C1now', f(E.rboot([S[v][c] - S['C1now'][c] for c in cs])))
    for c in ('ITA', 'LASV'): print(c, {v: (x['la'], x['lb'], {a: round(b, 2) for a, b in x['b'].items()}) for v, x in g.FIT(c).items()})
