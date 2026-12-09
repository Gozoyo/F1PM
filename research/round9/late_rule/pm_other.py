"""(b) 2024 Polymarket events list 8 drivers + 'Other': spread the 'Other' price equally over the unlisted drivers, then re-score pre-race."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import prerace9 as PR
from r9 import *
from panels import add_devig
OUT = Path(__file__).resolve().parent
D, PM, PP = PR.D, PR.PM, PR.PP


def pm_vec2(i):
    c = D[i]['code']
    if c not in PM: return None, 0
    z = PM[c]; pa = dict(zip(z['AC'], z['pa'])); raw = dict(zip(z['AC'], z['p']))
    oth = [a for a in z['AC'] if a.startswith('OTHER')]
    v = np.array([pa.get(a, np.nan) for a in D[i]['ac']], float)
    if np.isfinite(v).sum() < 3 or z['win'] != D[i]['ac'][D[i]['w']]: return None, 0
    miss = ~np.isfinite(v); om = sum(pa[a] for a in oth)
    if oth and miss.any(): v[miss] = om / miss.sum()
    v = np.where(np.isfinite(v), v, .0002); return v / v.sum(), int(miss.sum()) if oth else 0


IP = [i for i in range(10, len(D)) if pm_vec2(i)[0] is not None]
base = ['DF4', 'ridge_logit', 'RF_4f', 'XGB_4f', 'grid_softmax']
M = {i: {m: PR.met(PP[i][m], D[i]['w']) for m in base} | {'pm_other_spread': PR.met(pm_vec2(i)[0], D[i]['w']), 'pm_round9': PR.met(PR.pm_vec(i), D[i]['w'])} for i in IP}
n24 = [i for i in IP if str(D[i]['year']) == '2024']
res = dict(n=len(IP), n_2024=len(n24), filled_drivers_per_2024_race={D[i]['code']: pm_vec2(i)[1] for i in n24},
           ll_pm_round9=boot([M[i]['pm_round9']['ll'] for i in IP]), ll_pm_other_spread=boot([M[i]['pm_other_spread']['ll'] for i in IP]),
           spread_minus_round9=boot([M[i]['pm_other_spread']['ll'] - M[i]['pm_round9']['ll'] for i in IP]),
           vs_pm_spread=multi({m: [M[i][m]['ll'] - M[i]['pm_other_spread']['ll'] for i in IP] for m in base}),
           calibration_pm_spread=PR.calib(IP, lambda i: pm_vec2(i)[0]))
jdump(res, OUT / 'pm_other.json')
print('races', len(IP), '2024', len(n24), res['filled_drivers_per_2024_race'])
print('pm round9', fmtu(res['ll_pm_round9']), 'spread', fmtu(res['ll_pm_other_spread']), 'diff', fmt(res['spread_minus_round9']))
for m in base: o = res['vs_pm_spread'][m]; print(' ', m, fmt(o), o['verdict'], PR.within(o))
c = res['calibration_pm_spread']; print('cal slope', c['slope'], 'int', c['intercept'])
