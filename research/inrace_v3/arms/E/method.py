"""ARM E: event overlay at SC / VSC / RED starts. PRE-DECLARED VARIANTS (written before any scoring):
E1  mkt_add + beta_status * score, weight decaying linearly to 0 over 5 min, only while the neutralisation lasts. beta: winner log loss on training events, N(0,.5) prior.
E2  mkt_add + beta_status * score * 2^(-t/h) to the flag (all events add up); h in {5,10,20,40,inf} min chosen on training races (penalised LL).
E3  E1 refitted on benter_add instead of mkt_add (benter weights for each training race fitted without it).
E4  E1 shape, beta from the 2023-25 conditional logit (pre-event position, gap, laps left, pace + score); no market used in the fit.
E4b frozen pre-event quote x exp(historical beta*score), blended (log, linearly over 5 min) into the live mkt_add: the overlay's view if the market lagged."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
from evlib import *
from blend import fit_benter_minutes, pool_t
import importlib.util as _iu
_s = _iu.spec_from_file_location('base_method', HERE.parent / 'baseline' / 'method.py'); BL = _iu.module_from_spec(_s); _s.loader.exec_module(BL)
VARIANTS = ['E1', 'E2', 'E3', 'E4', 'E4b']


def predict(train, test, info=None):
    train = sorted(x for x in train if x != test); full = sorted(set(train) | ({test} if test != 'UNIS' else set())); Z = {q: Q.load(q) for q in train}; z = Q.load(test)
    E = {q: race_events(q, full) for q in train}; e = race_events(test, train); out = {}
    S = {q: fev(Z[q], E[q], 'short') for q in train}; s = fev(z, e, 'short')
    b1, _ = fit_beta([(Z[q]['pa'], *S[q], Z[q]['w']) for q in train]); out['E1'] = apply(z['pa'], s[0], b1)
    c2 = [(fit_beta([(Z[q]['pa'], *fev(Z[q], E[q], 'long', h), Z[q]['w']) for q in train], 'race'), h) for h in HL]
    (b2, _), h2 = min(c2, key=lambda t: t[0][1]); out['E2'] = apply(z['pa'], fev(z, e, 'long', h2)[0], b2)
    pv = BL.v2_single_loro(train, test); v = BL.v2(train, test); bf = lambda qs: fit_benter_minutes([(np.log(Z[q]['pa']), np.log(pv[q]), Z[q]['w']) for q in qs])
    B = {q: pool_t(Z[q]['pa'], pv[q], bf([x for x in train if x != q])) for q in train}; b = pool_t(z['pa'], v, bf(train))
    b3, _ = fit_beta([(B[q], *S[q], Z[q]['w']) for q in train]); out['E3'] = apply(b, s[0], b3)
    b4, cf, n4 = clogit(hist_events(train)); out['E4'] = apply(z['pa'], s[0], b4)
    L = np.log(z['pa']).copy()
    for x in e:
        k0 = np.searchsorted(z['G'], x['t'], 'right') - 1
        if k0 < 0: continue
        for k in np.flatnonzero((z['G'] >= x['t']) & (z['G'] < x['t'] + K) & (z['G'] < x['end'])):
            w = 1 - (z['G'][k] - x['t']) / K; L[k] = (1 - w) * np.log(z['pa'][k]) + w * (np.log(z['pa'][k0]) + b4[ST.index(x['s'])] * x['sc']['g'])
    out['E4b'] = np.exp(L - L.max(1, keepdims=True)); out['E4b'] /= out['E4b'].sum(1, keepdims=True)
    if info is not None: info.update(b1=b1, b2=b2, h2=h2, b3=b3, b4=b4, clogit=cf, n_hist=n4, benter_add=b)
    return {k: np.maximum(p, 1e-5) / np.maximum(p, 1e-5).sum(1, keepdims=True) for k, p in out.items()}
