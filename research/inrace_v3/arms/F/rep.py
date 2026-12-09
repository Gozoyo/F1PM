import sys, json, pickle, numpy as np, method as F
R = json.load(open('results.json'))['variants']; B = json.load(open('../baseline/results.json'))['variants']; V = list(R)
print('race', *V, 'v2 benter_add mkt_add')
for c in R[V[0]]['per_race']: print(c, *['%.3f' % R[v]['per_race'][c]['ll'] for v in V], *['%.3f' % B[v]['per_race'][c]['ll'] for v in ('v2', 'benter_add', 'mkt_add')])
print('mean', *['%.4f' % R[v]['ll'] for v in V])
for v in V: print(v, 'brier %.4f mkt %.4f' % (R[v]['brier'], R[v]['brier_mkt']), 'vs mkt', {k: round(x, 3) for k, x in R[v]['diff'].items()}, 'vs add', {k: round(x, 3) for k, x in R[v]['diff_add'].items()}, R[v]['wins'], R[v]['wins_add'], {k: (round(s['ll'], 3), round(s['mkt_add'], 3), round(s['vs_add']['lo'], 2), round(s['vs_add']['hi'], 2)) for k, s in R[v]['seg'].items()}, 'pnl', {k: round(x, 2) for k, x in R[v]['trade']['pnl'].items()}, R[v]['trade']['n_trades'], R[v]['trade']['fees'], R[v]['trade']['theta_final'])
import evaluate as E
P = pickle.load(open('preds.pkl', 'rb')); BP = pickle.load(open('../baseline/preds.pkl', 'rb'))
def pd(a, b, n): d = np.array([R[a]['per_race'][c]['ll'] - (B if b in B else R)[b]['per_race'][c]['ll'] for c in R[a]['per_race']]); print(n, {k: round(x, 4) for k, x in E.rboot(d).items()}, int((d < 0).sum()))
pd('F_global', 'v2', 'F_global-v2'); pd('F_circ_fixed', 'F_global', 'fixed-global'); pd('F_circ', 'F_global', 'circ-global'); pd('F_circ_pass', 'F_circ', 'pass-circ'); pd('F_circ_pass', 'v2', 'pass-v2'); pd('F_circ_pass_bl', 'benter_add', 'pass_bl-benter_add'); pd('F_circ_bl', 'benter_add', 'circ_bl-benter_add')
ev = F.Q.races(); Z = {q: F.Q.load(q) for q in ev}
for v in ('F_circ', 'F_circ_pass'):
    print(v, 'weights', {c: np.round(F.fit_benter_minutes([(np.log(Z[q]['pa']), np.log(P[v][q]), Z[q]['w']) for q in ev if q != c]), 2).tolist() for c in ev})
for c in ('MON', 'LASV', 'MEX', 'SIN', 'ITA', 'BAR'):
    th, f = F.fitted([x for x in ev if x != c], c); X = F.Q.loadX(c)
    for v in ('F_global', 'F_circ_pass'):
        t = F.params(f, th, F.Q.WK[c]['Race']['ck'], X['NL'], v); print(c, v, {k: round(t[k], 4) for k in ('pit_green', 'pit_neu', 'h_sc', 'h_vsc', 'h_red', 'sd_start', 'h_dnf', 'lam') if k in t}, 'net', np.round(t['net0'], 3), 'v2', {k: round(th[k], 4) for k in ('pit_green', 'pit_neu', 'h_sc', 'h_vsc', 'h_red', 'sd_start', 'h_dnf', 'sig_e')} if v == 'F_global' else '')
