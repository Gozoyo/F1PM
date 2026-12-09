"""Part 2: (a) anonymisation, (b) identity swap at Monza, (c) does knowing who help out of sample. Writes name_blind_results.json."""
import json
import numpy as np, pandas as pd
import common as C, prerace_pl as P
from blend import softmax, newton, stages
OUT = {}
rng = np.random.default_rng(598)

# (a) -------------------------------------------------------------------------------------------------
nums, teams = set(), set()
for c in C.CC[:13]:
    for s in ('Qualifying', 'Race'):
        for d in C.rawa(f'drivers_{C.ses(c, s)["session_key"]}.json'): nums.add(d['driver_number']); teams.add(d['team_name'])
nums, teams = sorted(nums), sorted(teams); perm = rng.permutation(np.arange(1000, 1000 + len(nums)))
an = dict(num={n: int(v) for n, v in zip(nums, perm)}, team={t: f'T{v}' for t, v in zip(teams, rng.permutation(len(teams)))})
for src in ('starting_grid', 'qualifying'):
    A, B = C.build(src, 'ITA', market=False), C.build(src, 'ITA', anon=an); mw = mk = mh = 0.; per = {}
    for i, (a, b) in enumerate(zip(A, B)):
        ta, tb = P.fit(A[:i]), P.fit(B[:i]); pa = dict(zip([an['num'][n] for n in a['nums']], P.predict_win(ta, a['X']))); pb = dict(zip(b['nums'], P.predict_win(tb, b['X'])))
        e = max(abs(pa[k] - pb[k]) for k in pa); mw = max(mw, e); per[a['code']] = e
        ka, kb = P.predict_topk(ta, a['X']), P.predict_topk(tb, b['X'])
        ia = [an['num'][n] for n in a['nums']]; same = [b['nums'].index(x) for x in ia]
        mk = max(mk, max(np.abs(ka[k] - kb[k][same]).max() for k in ka)); ha, hb = P.predict_h2h(ta, a['X']), P.predict_h2h(tb, b['X']); mh = max(mh, np.abs(ha - hb[np.ix_(same, same)]).max())
    OUT[f'a_{src}'] = dict(n_forecasts=len(A), drivers=len(nums), teams=len(teams), max_abs_change_win=float(mw), max_abs_change_topk=float(mk), max_abs_change_h2h=float(mh))

# (b) -------------------------------------------------------------------------------------------------
def swap(pairs):
    def f(c, ix, pos, gap):
        if c != 'ITA': return
        for x, y in pairs:
            i, j = ix[x], ix[y]; pos[i], pos[j] = pos[j], pos[i]; gap[i], gap[j] = gap[j], gap[i]
    return f
for src in ('starting_grid', 'qualifying'):
    base = C.build(src, 'ITA'); th = P.fit(base[:12]); r = base[12]; p0 = dict(zip(r['ac'], P.predict_win(th, r['X']))); f0 = {a: r['X'][i] for i, a in enumerate(r['ac'])}; rows = []
    for name, pairs in (('GAS<->ANT', [('GAS', 'ANT')]), ('RUS<->NOR', [('RUS', 'NOR')]), ('both', [('GAS', 'ANT'), ('RUS', 'NOR')])):
        z = C.build(src, 'ITA', override=swap(pairs))[12]; p1 = dict(zip(z['ac'], P.predict_win(th, z['X'])))
        # full exchange: the constructor feature goes with the slot as well -> probabilities must be exchanged exactly
        X = z['X'].copy()
        for x, y in pairs: i, j = z['ac'].index(x), z['ac'].index(y); X[[i, j], 2] = X[[j, i], 2]
        p2 = dict(zip(z['ac'], P.predict_win(th, X)))
        for x, y in pairs:
            for d, o in ((x, y), (y, x)):
                rows.append(dict(swap=name, driver=d, slot_before=float(np.exp(f0[d][0])), slot_after=float(np.exp(f0[o][0])), gap_before=f0[d][1], gap_after=f0[o][1], constructor=f0[d][2], p_before=p0[d], p_after=p1[d],
                                 p_of_swapped_partner_before=p0[o], p_after_if_constructor_also_moves=p2[d]))
    OUT[f'b_{src}'] = rows

# (c) -------------------------------------------------------------------------------------------------
def fit_fe(rows, lam_d):
    """PL with a ridge driver effect: utility = standardised features @ b + alpha[driver]; driver = car number"""
    _, mu, sd = P.fit(rows); ids = sorted({n for r in rows for n in r['nums']}); Z = []
    for r in rows:
        E = np.zeros((len(r['nums']), len(ids))); E[np.arange(len(E)), [ids.index(n) for n in r['nums']]] = 1; Z.append(np.hstack([(r['X'] - mu) / sd, E]))
    o = stages(Z, [r['top3'] for r in rows]); lam = np.r_[np.ones(3) * P.LAM, np.ones(len(ids)) * lam_d]
    b = newton(lambda v: o(v, lam), np.zeros(len(lam))); return b[:3], dict(zip(ids, b[3:])), mu, sd


for src in ('starting_grid', 'qualifying'):
    D = C.build(src, 'UNIS'); S = []
    for r in D: r['X4'] = np.column_stack([r['X'], r['df']]); r['X3d'] = np.column_stack([r['X'][:, :2], r['df']])
    for i in range(5, len(D)):
        r, tr = D[i], D[:i]; w = r['w']; V = dict(base=P.predict_win(P.fit(tr), r['X']))
        for lam in (1., 4.):
            b, al, mu, sd = fit_fe(tr, lam); V[f'driver_FE_ridge{lam:.0f}'] = softmax((r['X'] - mu) / sd @ b + np.array([al.get(n, 0.) for n in r['nums']]))
        V['plus_driver_past_finish'] = P.predict_win(P.fit(tr, feat='X4'), r['X4']); V['driver_past_finish_instead_of_constructor'] = P.predict_win(P.fit(tr, feat='X3d'), r['X3d'])
        for k, p in V.items(): S.append(dict(race=r['code'], v=k, ll=-np.log(p[w])))
    S = pd.DataFrame(S).pivot(index='race', columns='v', values='ll').loc[[r['code'] for r in D[5:]]]; d = S.sub(S['base'], axis=0); per = dict(races6_12=list(S.index[:7]), monza=['ITA'], after_monza_to_austin=list(S.index[8:]), all13=list(S.index))
    OUT[f'c_{src}'] = {k: dict({p: float(S.loc[x, k].mean()) for p, x in per.items()}, diff_all=float(d[k].mean()), se_diff=float(d[k].std(ddof=1) / np.sqrt(len(d))), races_better=int((d[k] < 0).sum())) for k in S.columns}
(C.R / 'name_blind_results.json').write_text(json.dumps(OUT, indent=1, default=float))
for k, v in OUT.items(): print(k); print(pd.DataFrame(v).T.round(4).to_string() if k[0] == 'c' else pd.DataFrame(v).round(4).to_string() if k[0] == 'b' else v)
