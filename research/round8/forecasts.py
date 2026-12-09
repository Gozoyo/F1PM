"""All in-race forecasts of round 8 (expanding on the 13 primary races; LORO on 18, flagged). Writes cache/fc.pkl."""
from ir import *
import time


def run(scheme):
    """scheme 'exp': train = earlier races (targets = PRIMARY); 'loro': train = the other 17 (targets = all 18)"""
    FC, INFO = {}, {}
    targets = PRIMARY if scheme == 'exp' else RACES
    for c in targets:
        t0 = time.time(); i = RACES.index(c); train = RACES[:i] if scheme == 'exp' else [r for r in RACES if r != c]; d = DATA[c]; q = {}; info = dict(train=train)
        q['market_add'] = clipn(d['pa']); q['raw_mid'] = mid0(d); q['prop'] = prop(d); q['shin'] = shin(mid0(d))
        k = fit_power([(mid0(DATA[r]), DATA[r]['w']) for r in train]); q['power'] = power_p(mid0(d), k); info['power_k'] = k
        rm = fit_recal(train); q['recal'] = recal_forecast(c, rm); info['recal_coef'] = rm[1].coef_[0].tolist()
        q['S1'], info['S1_choice'] = s1(c, train)
        for nm, um in (('S2', False), ('S3', True)):
            mdl = fit_hazard(train, um); q[nm] = s2_forecast(c, mdl, um); info[nm + '_rows'] = mdl[2:]; info[nm + '_coef'] = (mdl[1].coef_[0]).tolist()
            Ptr = {r: s2_forecast(r, mdl, um) for r in train}; info[nm + '_delta'], info[nm + '_delta_tot'] = pick_delta(Ptr)
        Ptr = {r: recal_forecast(r, rm) for r in train}; info['recal_delta'], _ = pick_delta(Ptr)
        ks = info['S1_choice']; info['S1_delta'], _ = pick_delta({r: s1_all(r)[ks] for r in train})
        q['A3'] = clipn(d['A3']); q['C1_loro'] = clipn(d['C1_loro'])
        info['C1_delta'], _ = pick_delta({r: clipn(DATA[r]['C1_loro']) for r in (train if scheme == 'exp' else train)})
        if 'C1_exp' in d: q['C1_exp'] = clipn(d['C1_exp']); q['v2_exp'] = clipn(d['v2_exp'])
        FC[c] = q; INFO[c] = info
        print(scheme, c, f'{time.time() - t0:.0f}s', 'k=%.2f' % k, 'S1', ks, 'S2 rows/events', info['S2_rows'], 'deltas', info['S1_delta'], info['S2_delta'], info['S3_delta'], info['recal_delta'], info['C1_delta'], flush=True)
    return FC, INFO


if __name__ == '__main__':
    out = {}
    for s in ('exp', 'loro'): out[s] = run(s)
    (CACHE / 'fc.pkl').write_bytes(pickle.dumps(out))
