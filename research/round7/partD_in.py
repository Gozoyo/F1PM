"""Part D in-race: v2 Monte Carlo with track-specific parameters from earlier seasons (M1 shrunk, M2 separate) vs M0 (cached v2, no track info).
Structural parameters single-LORO over the other 17 races, as the cached v2 (not chronological, flagged)."""
from r7 import *
import math, hashlib, time
from multiprocessing import Pool


def setup():
    sys.path.insert(0, str(REV / 'inrace_v3' / 'core'))
    import panel as Q
    return Q, Q.M


def overrides(c, NL, th):
    from desc import descriptors
    pr = load_pkl(REV / 'round2' / 'form' / 'preds.pkl'); circ = {d['code']: d['circuit'] for d in pr['D'] if d['year'] == 2026}[c]
    d = descriptors(circ, 2026); sc = d['sc']; o = {}
    for nm, k in (('M1', 1.), ('M2', 0.)):
        if sc['races'] == 0: o[nm] = dict(h_sc=th['h_sc'], h_vsc=th['h_vsc'], pit_green=th['pit_green'], PASS=.4, note='no history: global'); continue
        h_sc = (sc['sc'] + k * th['h_sc'] * NL) / (sc['laps'] + k * NL); h_vsc = (sc['vsc'] + k * th['h_vsc'] * NL) / (sc['laps'] + k * NL)
        pl = d['shr']['pit_loss'] if k else d['sep']['pit_loss']; od = d['shr']['OD'] if k else d['sep']['OD']
        pit = th['pit_green'] + (pl - d['glob']['pit_loss']) if pl is not None else th['pit_green']
        PASS = .4 * float(np.clip(d['glob']['OD'] / od, .5, 2)) if od else .4
        o[nm] = dict(h_sc=h_sc, h_vsc=h_vsc, pit_green=pit, PASS=PASS, circuit=circ, n_hist=sc['races'])
    return o


def run(c):
    Q, M = setup(); ev = Q.races(); t0 = time.time()
    tr = sorted(x for x in ev if x != c); th = M.fit([Q.loadX(x) for x in tr]); X = Q.loadX(c); G = M.minutes(X)
    f0 = REV / 'inrace_v3' / 'cache' / f'v2_{c}_{hashlib.md5("+".join(tr).encode()).hexdigest()[:10]}.pkl'; P0 = load_pkl(f0)
    ov = overrides(c, X['NL'], th); out = dict(M0=P0, ov=ov, th=dict(h_sc=th['h_sc'], h_vsc=th['h_vsc'], pit_green=th['pit_green']))
    # reproduction check of the cached v2 on 5 minutes
    chk = []
    for k in np.linspace(0, len(G) - 1, 5).astype(int):
        M.PASS = .4; chk.append(float(np.abs(M.simulate(M.state(X, G[k], th), th) - P0[k]).max()))
    out['repro_maxdiff'] = max(chk)
    for nm, o in ov.items():
        t2 = dict(th); t2.update(h_sc=o['h_sc'], h_vsc=o['h_vsc'], pit_green=o['pit_green']); M.PASS = o['PASS']
        out[nm] = np.array([M.simulate(M.state(X, T, t2), t2) for T in G])
    M.PASS = .4; out['secs'] = time.time() - t0
    return c, out


def main():
    f = CACHE / 'partD_in_raw.pkl'
    if f.exists(): R = load_pkl(f)
    else:
        Q, M = setup(); ev = Q.races()
        with Pool(6) as pool:
            R = {}
            for c, o in pool.imap_unordered(run, ev):
                R[c] = o; print(c, 'repro', o['repro_maxdiff'], 'secs %.0f' % o['secs'], {k: {a: round(b, 4) if isinstance(b, float) else b for a, b in v.items()} for k, v in o['ov'].items()}, flush=True)
        f.write_bytes(pickle.dumps(R))
    LD = load_pkl(CACHE / 'lap18.pkl'); sys.path.insert(0, str(REV / 'inrace_v3' / 'core')); import panel as Q
    res = dict(races=list(R), repro_maxdiff=max(o['repro_maxdiff'] for o in R.values()), overrides={c: o['ov'] for c, o in R.items()}, global_th={c: o['th'] for c, o in R.items()})
    L = {}
    for c, o in R.items():
        P = Q.load(c); w = P['w']; pa = P['pa']; l = lambda X: float(np.mean(-np.log(np.clip(X[:, w], 1e-4, 1))))
        pool = lambda X: (lambda u: np.exp(u - u.max(1, keepdims=True)) / np.exp(u - u.max(1, keepdims=True)).sum(1, keepdims=True))(.5 * np.log(np.clip(pa, 1e-6, 1)) + .5 * np.log(np.clip(X, 1e-6, 1)))
        L[c] = {k: l(o[k]) for k in ('M0', 'M1', 'M2')}; L[c]['market'] = l(pa)
        for k in ('M0', 'M1', 'M2'): L[c][k + '_pool'] = l(pool(o[k]))
    ks = ['market', 'M0', 'M1', 'M2', 'M0_pool', 'M1_pool', 'M2_pool']
    res['ll'] = {k: boot([L[c][k] for c in R]) for k in ks}
    res['vs_M0'] = {k: boot([L[c][k] - L[c]['M0'] for c in R]) for k in ('M1', 'M2')}
    res['vs_M0_pool'] = {k: boot([L[c][k + '_pool'] - L[c]['M0_pool'] for c in R]) for k in ('M1', 'M2')}
    res['vs_market'] = {k: boot([L[c][k] - L[c]['market'] for c in R]) for k in ks[1:]}
    hist = [c for c in R if R[c]['ov']['M1'].get('n_hist')]
    res['vs_M0_with_history'] = dict(n=len(hist), M1=boot([L[c]['M1'] - L[c]['M0'] for c in hist]), M2=boot([L[c]['M2'] - L[c]['M0'] for c in hist]))
    res['per_race'] = L
    jdump(res, HERE / 'partD_in.json')
    print('repro', res['repro_maxdiff']); print({k: fmtu(v) for k, v in res['ll'].items()}); print('vs M0', {k: fmt(v) for k, v in res['vs_M0'].items()}, 'pool', {k: fmt(v) for k, v in res['vs_M0_pool'].items()})
    print('vs market', {k: fmt(v) for k, v in res['vs_market'].items()}); print('with history', res['vs_M0_with_history']['n'], fmt(res['vs_M0_with_history']['M1']), fmt(res['vs_M0_with_history']['M2']))


if __name__ == '__main__': main()
