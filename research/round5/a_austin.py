"""Part A locked hold-out: Austin (UNIS). Everything chosen on the 18 races; one run. Writes a_austin.json."""
import os
os.environ['INRACE_ALLOW_AUSTIN'] = '1'
from a_ql import *

if __name__ == '__main__':
    ar = json.loads((R5 / 'a_rules.json').read_text()); thR, thM = ar['A']['theta_rule'], ar['A']['theta_mce']
    U = race_data('UNIS'); out = dict(theta_rule=thR, theta_mce=thM, minutes=len(U['G']), status=sorted(set(U['stat'].tolist())), yellow_minutes=int(U['yellow'].sum()))
    p, lg = run_rule(U, thR); out['Rule'] = dict(pnl=p, trades=n_trades(lg), log=lg)
    p, lg = run_mcedge(U, thM); out['MCedge'] = dict(pnl=p, trades=n_trades(lg), log=lg)
    for ue, name in ((True, 'QL'), (False, 'QLm')):
        Dall = {c: prep(race_data(c), ue) for c in RACES}; Q, g, cv, Qs = fit_fold(RACES, ue, Dall); DU = prep(U, ue)
        st = dict(dec=0, nonhold=0, nonhold_flat=0, nonhold_open=0, flat=0, open=0, trades=0); pnl = episode(DU, Q, stats=st)
        out[name] = dict(pnl=pnl, cfg=GRID[g], stats=st, seed_pnl=[episode(DU, q_) for q_ in Qs], insample_mean=float(np.mean(evalQ([Dall[c] for c in RACES], Q))))
    (R5 / 'a_austin.json').write_text(json.dumps(out, indent=1, default=float))
    for k in ('Rule', 'MCedge', 'QL', 'QLm'): print(k, {a: b for a, b in out[k].items() if a != 'log'})
