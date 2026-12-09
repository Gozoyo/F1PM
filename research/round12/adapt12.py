"""Round 12: adaptive models with very little data (5-19 earlier races of the same season). Which fix works?
Forecast side (S_ph = phase-wise four-way fusion):
  cv          ridge towards the calibrated market, lambda by LORO-CV (in12 default)
  cv_1se      same, but the strongest lambda within one SE of the CV optimum (grid up to 10): stabler choice with few races
  no_ridge    lambda = 1e-4 (what happens without regularisation)
  strong      lambda = 1 fixed (almost the market)
  prior_tgt   (2026) ridge towards LAST SEASON's fitted coefficients instead of the market (hierarchical / partial pooling)
  pooled      (2026) last season's races added to the training rows (complete pooling)
  prior_W0    (2026) no warm-up at all: race 1 of 2026 uses the 2025 model, then shrinks towards it -> 18 instead of 13 test races
Decision side (rule S_ph, parameters from earlier races):
  base, ramp (stake grows 10 * min(1, (n+1)/8) with n earlier test races), hurdle (edge must beat delta + .05/sqrt(n+1)),
  prior_rule (2026: decision parameters chosen on the 2025 test races and used from the first 2026 race)."""
from r12 import *
import in12 as I
import eval12 as E
Z = load_pkl(CACHE / 'in12x.pkl'); ROWS = Z['ROWS']; SEASONS = Z['SEASONS']; W = Z['W']
E.ROWS = ROWS


LAMS2 = [.003, .01, .03, .1, .3, 1., 3., 10.]


def fit_cv_1se(tr, kind='S_ph'):
    """one-standard-error rule: the STRONGEST ridge whose LORO-CV loss is within 1 SE (over races) of the best -> stabler with few races"""
    M = []
    for lam in LAMS2:
        v = []
        for x in tr:
            b = I.fit_stack([o for z in tr if z != x for o in ROWS[z]], kind, lam); v.append(np.mean([I.bll1(I.pred_stack(b, o, kind), o['y']) for o in ROWS[x]]))
        M.append(v)
    M = np.array(M); m = M.mean(1); g = int(np.argmin(m)); se = (M - M[g]).std(1, ddof=1) / math.sqrt(M.shape[1])
    ok = [i for i in range(len(LAMS2)) if m[i] - m[g] <= se[i] + 1e-12]; lam = LAMS2[max(ok)]
    return I.fit_stack([o for z in tr for o in ROWS[z]], kind, lam), lam


def ll_race(c, key):
    key = 'p' if key == 'P_M' else key; return float(np.mean([I.bll1(min(max(o[key], 1e-4), 1 - 1e-4), o['y']) for o in ROWS[c]]))


def main():
    out = {}
    S25, S26 = SEASONS['2025'], SEASONS['2026']
    b25, lam25 = I.fit_cv(S25, ROWS, 'S_ph')   # last season's model (all 2025 races), used only for 2026
    out['b25'] = dict(b=b25.tolist(), lam=lam25)
    for s, races in SEASONS.items():
        for t in range(0, len(races)):
            c = races[t]; tr = races[:t]
            if t >= W:
                b, lam = fit_cv_1se(tr); out.setdefault('lam_1se', {})[c] = lam
                for o in ROWS[c]: o['A_cv_1se'] = I.pred_stack(b, o, 'S_ph')
                for nm, lam in (('no_ridge', 1e-4), ('strong', 1.)):
                    b = I.fit_stack([o for z in tr for o in ROWS[z]], 'S_ph', lam)
                    for o in ROWS[c]: o['A_' + nm] = I.pred_stack(b, o, 'S_ph')
            if s == '2026':
                if t >= W:
                    b, _ = I.fit_cv(tr, ROWS, 'S_ph', b0=b25)
                    for o in ROWS[c]: o['A_prior_tgt'] = I.pred_stack(b, o, 'S_ph')
                    b, _ = I.fit_cv(tr, ROWS, 'S_ph', extra=[o for z in S25 for o in ROWS[z]])
                    for o in ROWS[c]: o['A_pooled'] = I.pred_stack(b, o, 'S_ph')
                b = b25 if t < 2 else I.fit_cv(tr, ROWS, 'S_ph', b0=b25)[0]
                for o in ROWS[c]: o['A_prior_W0'] = I.pred_stack(b, o, 'S_ph')
        print('done', s, flush=True)
    F = {}
    for s in ('2025', '2026'):
        tests = races = SEASONS[s][W:]; base = np.array([ll_race(c, 'P_M') for c in tests]); o = {}
        for nm in ['P_S_ph', 'P_RC0', 'A_cv_1se', 'A_no_ridge', 'A_strong'] + (['A_prior_tgt', 'A_pooled', 'A_prior_W0'] if s == '2026' else []):
            o[nm] = boot(np.array([ll_race(c, nm) for c in tests]) - base)
        if s == '2026':   # all 18 races (prior_W0 has no warm-up): compare with raw market and with the race-by-race calibrated de-vig
            allr = SEASONS[s]; b2 = np.array([ll_race(c, 'P_M') for c in allr])
            o['W0_all18_minus_mkt'] = boot(np.array([ll_race(c, 'A_prior_W0') for c in allr]) - b2)
            o['W0_first5_minus_mkt'] = boot(np.array([ll_race(c, 'A_prior_W0') for c in allr[:W]]) - b2[:W])
        F[s] = o
    out['forecast'] = F
    # ---------------- decision side
    D = {}
    D['base'] = E.decision()
    D['ramp'] = E.decision(stake_fn=lambda n: 10. * min(1., (n + 1) / 8))
    D['hurdle'] = E.decision(extra_fn=lambda n: .05 / math.sqrt(n + 1))
    # prior_rule: 2026 races use the parameters chosen on ALL 2025 test races, from race 1 (needs a forecast for every 2026 race -> A_prior_W0)
    for c in S26:
        for o in ROWS[c]: o['P_W0'] = o['A_prior_W0']
    E.RULES['W0'] = 'P_W0'
    import itertools
    best = None
    for v in itertools.product(*E.GRID.values()):
        pm = dict(zip(E.GRID, v)); tot = sum(b['pnl'] for x in S25[W:] for b in E.race_bets(x, 'S_ph', pm))
        if best is None or tot > best[0]: best = (tot, pm)
    pm = best[1]; per = np.array([sum(b['pnl'] for b in E.race_bets(c, 'W0', pm)) for c in S26]); per2 = np.array([sum(b['pnl'] for b in E.race_bets(c, 'W0', pm, .02)) for c in S26])
    D['prior_rule_2026_all18'] = dict(params=pm, pnl_per_race=boot(per), total=float(per.sum()), slip2=boot(per2), per_race=per.tolist(),
                                      first5=float(per[:W].sum()), n=sum(len(E.race_bets(c, 'W0', pm)) for c in S26))
    out['decision'] = {k: ({r: {sc: v[r][sc]['slip0'] for sc in ('2025', '2026', 'pooled')} for r in ('S_ph', 'RC0', 'RC')} if k != 'prior_rule_2026_all18' else v) for k, v in D.items()}
    jdump(out, HERE / 'adapt12.json'); (CACHE / 'adapt12.pkl').write_bytes(pickle.dumps(out))
    for s, o in F.items(): print(s, {k: fmt(v, 4) for k, v in o.items()})
    for k in ('base', 'ramp', 'hurdle'):
        for r in ('S_ph', 'RC0', 'RC'):
            z = out['decision'][k][r]; print(k, r, {sc: f'{fmt(z[sc]["pnl_per_race"], 2)} n={z[sc]["n"]} dd={z[sc]["max_drawdown"]:.1f}' for sc in z})
    z = D['prior_rule_2026_all18']; print('prior rule 2026 all 18', z['params'], fmt(z['pnl_per_race'], 2), 'slip2', fmt(z['slip2'], 2), 'first5', z['first5'], 'n', z['n'])


if __name__ == '__main__': main()
