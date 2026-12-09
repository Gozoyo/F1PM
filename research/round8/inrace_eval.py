"""Parts A, B (in-race) and C (in-race): scores, families with Holm / max-|t|, calibration, paper trading. Writes inrace.json + cache/inrace_eval.pkl."""
from ir import *
FCX = load_pkl(CACHE / 'fc.pkl'); ST = load_pkl(CACHE / 'fc_state.pkl')['FC']
EXP, IEXP = FCX['exp']; LORO, ILORO = FCX['loro']
METS = ['bll', 'll', 'brier', 'pw', 'top1', 'top3', 'll_lead', 'brier_lead', 'll_top3', 'brier_top3'] + ['ll_' + p for p in PHN] + ['ll_lead_' + p for p in PHN]


def fcs(scheme):
    """forecast dict per race for a scheme: 'exp' = 13 primary races, 'loro' = 18"""
    out = {}
    for c in (PRIMARY if scheme == 'exp' else RACES):
        q = dict((EXP if scheme == 'exp' else LORO)[c]); q.update(ST[c]); q['uniform'] = np.full(DATA[c]['pa'].shape, 1 / DATA[c]['pa'].shape[1]); out[c] = q
    return out


def score(F):
    return {c: {m: metrics(P, DATA[c]) for m, P in q.items()} for c, q in F.items()}


def table(S, models, races):
    return {m: {k: boot([S[c][m][k] for c in races]) for k in METS} for m in models}


def fam(S, models, ref, races, met='ll'):
    return multi({m: [S[c][m][met] - S[c][ref][met] for c in races] for m in models if m != ref})


def phase_fams(S, models, ref, races):
    out = {}
    for p in PHN:
        ok = [c for c in races if np.isfinite(S[c][ref]['ll_' + p])]; out[p] = fam(S, models, ref, ok, 'll_' + p)
    return out


def trading(F, races, info, models=('S1', 'S2', 'S3', 'recal', 'C1_exp', 'C1_loro')):
    out = {}
    for m in models:
        key = {'C1_exp': 'C1', 'C1_loro': 'C1'}.get(m, m) + '_delta'; per = []; nb = 0; nw = 0; stake = 0.; bets = []
        for c in races:
            if m not in F[c]: continue
            dl = info[c].get(key); tr = trades(F[c][m], DATA[c], dl) if dl is not None else []
            per.append(sum(t['pnl'] for t in tr)); nb += len(tr); nw += sum(t['pnl'] > 0 for t in tr); stake += 10 * len(tr)
            bets += [dict(race=c, delta=dl, **{k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in t.items()}) for t in tr]
        if not per: continue
        out[m] = dict(per_race=boot(per), n_bets=nb, n_win=int(nw), staked=stake, total=float(sum(per)), roi=float(sum(per) / stake) if stake else None,
                      deltas={c: info[c].get(key) for c in races}, bets=bets)
    return out


def calib(F, races, models, nb=10):
    out = {}
    for m in models:
        ps, ys, rs = [], [], []
        for k, c in enumerate(races):
            p, y = calib_rows(F[c][m], DATA[c]); ps.append(p); ys.append(y); rs.append(np.full(len(p), k))
        p = np.concatenate(ps); y = np.concatenate(ys); r = np.concatenate(rs); b = np.minimum((p * nb).astype(int), nb - 1); rows = []
        for q in range(nb):
            s = b == q
            if s.sum() == 0: continue
            # race-cluster bootstrap of the realised frequency in the bin
            R = len(races); num = np.bincount(r[s], weights=y[s], minlength=R); den = np.bincount(r[s], minlength=R).astype(float)
            I = np.random.default_rng(SEED).integers(0, R, (2000, R)); f = num[I].sum(1) / np.maximum(den[I].sum(1), 1e-9)
            rows.append(dict(bin=q, n=int(s.sum()), mean_p=float(p[s].mean()), freq=float(y[s].mean()), lo=float(np.quantile(f, .025)), hi=float(np.quantile(f, .975))))
        out[m] = rows
    return out


def main():
    res = {}
    for scheme in ('exp', 'loro'):
        F = fcs(scheme); S = score(F); races = list(F); info = IEXP if scheme == 'exp' else ILORO
        allm = sorted({m for c in races for m in F[c]}); allm = [m for m in allm if all(m in F[c] for c in races)]
        R = dict(races=races, models=allm, table=table(S, allm, races))
        A_models = ['S1', 'S2', 'S3'] + (['C1_exp'] if scheme == 'exp' else ['C1_loro'])
        R['A_vs_market'] = {met: fam(S, A_models, 'market_add', races, met) for met in ('ll', 'brier', 'll_lead', 'brier_lead', 'll_top3')}
        R['A_vs_market_by_phase'] = phase_fams(S, A_models, 'market_add', races)
        R['A_trading'] = trading(F, races, info)
        maps = ['raw_mid', 'prop', 'shin', 'power', 'recal', 'S1', 'S2', 'market_add']
        R['B_vs_additive'] = {met: fam(S, maps, 'market_add', races, met) for met in ('ll', 'brier', 'bll')}
        R['B_vs_additive_by_phase'] = phase_fams(S, maps, 'market_add', races)
        best = min(maps, key=lambda m: R['table'][m]['ll']['mean']); R['B_best'] = best; R['B_others_minus_best'] = fam(S, maps, best, races)
        cm = ['uniform', 'state_LPM', 'state_logit', 'state_XGB', 'A3', 'market_add', 'S1', 'S2', 'S3', 'recal'] + (['C1_exp', 'v2_exp'] if scheme == 'exp' else ['C1_loro'])
        R['C_vs_market'] = fam(S, cm, 'market_add', races)
        R['calib'] = calib(F, races, ['market_add', 'raw_mid', 'S1', 'S2', 'S3', 'recal', 'power', 'A3', 'state_XGB'] + (['C1_exp'] if scheme == 'exp' else ['C1_loro']))
        R['info'] = {c: {k: v for k, v in info[c].items() if k != 'train'} for c in races}
        R['per_race'] = S
        res[scheme] = R
        print('=====', scheme, len(races), 'races')
        for m in allm:
            t = R['table'][m]; print(f'{m:12s} ll {fmtu(t["ll"])} brier {fmtu(t["brier"])} pw {fmtu(t["pw"])} top1 {fmtu(t["top1"],2)} lead-ll {fmtu(t["ll_lead"])}', ' '.join(f'{p}:{t["ll_"+p]["mean"]:.3f}' for p in PHN))
        for met in ('ll', 'll_lead'):
            for m, o in R['A_vs_market'][met].items():
                if m[0] != '_': print('A', met, m, fmt(o), 'holm %.3f' % o['p_holm'], o['verdict'], 'sim [%.3f,%.3f]' % (o['sim_lo'], o['sim_hi']))
        for p, f in R['A_vs_market_by_phase'].items(): print('A phase', p, {m: fmt(o) + ' ' + o['verdict'] for m, o in f.items() if m[0] != '_'})
        for m, o in R['A_trading'].items(): print('trade', m, fmt(o['per_race'], 2), 'bets', o['n_bets'], 'wins', o['n_win'], 'roi', None if o['roi'] is None else round(o['roi'], 3))
        for m, o in R['B_vs_additive']['ll'].items():
            if m[0] != '_': print('B', m, fmt(o), 'holm %.3f' % o['p_holm'], o['verdict'], '| brier', fmt(R['B_vs_additive']['brier'][m]), R['B_vs_additive']['brier'][m]['verdict'], '| bll', fmt(R['B_vs_additive']['bll'][m], 4), R['B_vs_additive']['bll'][m]['verdict'])
        print('B best', best, {m: fmt(o) for m, o in R['B_others_minus_best'].items() if m[0] != '_'})
        for m, o in R['C_vs_market'].items():
            if m[0] != '_': print('C', m, fmt(o), 'holm %.3f' % o['p_holm'], o['verdict'])
    jdump(res, HERE / 'inrace.json')


if __name__ == '__main__': main()
