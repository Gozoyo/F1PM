"""Part B: lap-by-lap price dynamics on the 18 dry 2026 races. See PROTOCOL.md."""
from r7 import *
LD = load_pkl(CACHE / 'lap18.pkl'); RACES = list(LD)
LB = [0, .10, .25, .50, .75, .90, 1.0001]; LBN = ['0-10%', '10-25%', '25-50%', '50-75%', '75-90%', '90-100%']
PB = [0, .10, .30, .50, .70, .90, 1.0001]; PBN = ['<10c', '10-30c', '30-50c', '50-70c', '70-90c', '>=90c']
NB = 20; EDGES = np.linspace(0, 1, NB + 1)
EXP = [c for c in RACES if 'C1_exp' in LD[c]['models']]


# ---------------------------------------------------------------- B1 curves
def curves():
    series = {'market (pa)': lambda d: d['pa'], 'market mid': lambda d: d['mid'], 'C1now expanding': lambda d: d['models'].get('C1_exp'), 'v2 MC expanding': lambda d: d['models'].get('v2_exp'),
              'A3 MC LORO': lambda d: d['models']['A3_loro'], 'C1now LORO': lambda d: d['models']['C1_loro']}
    out = {}
    for who in ('winner', 'leader'):
        out[who] = {}
        for nm, g in series.items():
            M = np.full((len(RACES), NB), np.nan)
            for r, c in enumerate(RACES):
                d = LD[c]; P = g(d)
                if P is None: continue
                j = np.full(len(d['n']), d['w']) if who == 'winner' else d['leader']
                v = np.array([P[t, j[t]] if j[t] >= 0 else np.nan for t in range(len(j))])
                b = np.clip(np.digitize(d['frac'], EDGES) - 1, 0, NB - 1)
                for q in range(NB):
                    x = v[(b == q) & np.isfinite(v)]
                    if len(x): M[r, q] = x.mean()
            out[who][nm] = M
        if who == 'leader':   # share of laps on which the current leader goes on to win
            M = np.full((len(RACES), NB), np.nan)
            for r, c in enumerate(RACES):
                d = LD[c]; b = np.clip(np.digitize(d['frac'], EDGES) - 1, 0, NB - 1); y = (d['leader'] == d['w']).astype(float); y[d['leader'] < 0] = np.nan
                for q in range(NB):
                    x = y[(b == q) & np.isfinite(y)]
                    if len(x): M[r, q] = x.mean()
            out[who]['outcome: leader wins'] = M
    return out


def band(M, seed=SEED):
    """mean over races per bin with race-bootstrap 95% band"""
    rng = np.random.default_rng(seed); R = M.shape[0]; I = rng.integers(0, R, (2000, R)); m = np.nanmean(M, 0)
    bs = np.array([np.nanmean(M[i], 0) for i in I]); return m, np.nanquantile(bs, .025, 0), np.nanquantile(bs, .975, 0)


# ---------------------------------------------------------------- B2 grid
def contracts(price_key='mid', races=None, unit='first'):
    """one row per (race, driver, lap bucket) at the first lap of the bucket"""
    rows = []
    for c in (races or RACES):
        d = LD[c]
        P = d['mid'] if price_key == 'mid' else d['models'].get(price_key)
        if P is None: continue
        for b in range(6):
            t = np.where((d['frac'] >= LB[b]) & (d['frac'] < LB[b + 1]))[0]
            if not len(t): continue
            for t in (t[:1] if unit == 'first' else t):
              for j in range(len(d['AC'])):
                p = P[t, j]; m = d['mid'][t, j]
                if not (np.isfinite(p) and np.isfinite(m)): continue
                a = d['ask1'][t, j]; y = float(j == d['w'])
                pnl = (y - a - fee(a)) / (a + fee(a)) if np.isfinite(a) and .01 <= a <= .99 else np.nan
                rows.append((c, b, int(np.clip(np.digitize(p, PB) - 1, 0, 5)), p, m, y, a, pnl, int(j == d['leader'][t])))
    return rows


def grid(rows, races, b=B, seed=SEED, minn=10):
    """cell stats with race-cluster bootstrap and max-|t| adjusted P&L CIs (same resamples for all cells)"""
    R = len(races); ri = {c: i for i, c in enumerate(races)}
    S = np.zeros((6, 6, 5, R)); N = np.zeros((6, 6, R)); NP = np.zeros((6, 6, R))   # sums: price, mid, y, pnl ; counts ; pnl counts
    for c, lb, pb, p, m, y, a, pnl, isl in rows:
        if c not in ri: continue
        r = ri[c]; S[lb, pb, 0, r] += p; S[lb, pb, 1, r] += m; S[lb, pb, 2, r] += y; N[lb, pb, r] += 1
        if np.isfinite(pnl): S[lb, pb, 3, r] += pnl; NP[lb, pb, r] += 1
    I = np.random.default_rng(seed).integers(0, R, (b, R))
    cnt = lambda X: np.stack([X[..., i].sum(-1) for i in I])   # (b, 6, 6)
    nb = cnt(N); npb = cnt(NP); wb = cnt(S[:, :, 2]); pb_ = cnt(S[:, :, 0]); pnb = cnt(S[:, :, 3])
    with np.errstate(invalid='ignore', divide='ignore'):
        est = dict(n=N.sum(-1), races=(N > 0).sum(-1), price=S[:, :, 0].sum(-1) / N.sum(-1), mid=S[:, :, 1].sum(-1) / N.sum(-1), win=S[:, :, 2].sum(-1) / N.sum(-1),
                   pnl=S[:, :, 3].sum(-1) / NP.sum(-1), npnl=NP.sum(-1))
        est['gap'] = est['win'] - est['price']
        bw = wb / nb; bg = bw - pb_ / nb; bp = pnb / npb
    q = lambda X, a: np.nanquantile(X, a, 0)
    out = dict(est=est, win_ci=(q(bw, .025), q(bw, .975)), gap_ci=(q(bg, .025), q(bg, .975)), pnl_ci=(q(bp, .025), q(bp, .975)))
    se = np.nanstd(bp, 0); ok = (est['npnl'] >= minn) & (est['races'] >= 5) & (se > 0)
    tmax = np.nanmax(np.abs(np.where(ok, (bp - est['pnl']) / np.where(se > 0, se, 1), np.nan)), axis=(1, 2)); qc = float(np.nanquantile(tmax, .95))
    out['pnl_adj_ci'] = (est['pnl'] - qc * se, est['pnl'] + qc * se); out['maxt_crit'] = qc; out['eligible'] = ok
    out['n_cells_ci_excl0'] = int(np.sum(ok & ((out['pnl_ci'][0] > 0) | (out['pnl_ci'][1] < 0)))); out['n_cells_adj_excl0'] = int(np.sum(ok & ((out['pnl_adj_ci'][0] > 0) | (out['pnl_adj_ci'][1] < 0))))
    out['n_eligible'] = int(ok.sum())
    return out


def cell_eval(rows, races, lb, pb):
    """P&L per $1 for one cell on a race set: race-cluster bootstrap ratio"""
    s = {c: [0., 0, 0., 0.] for c in races}
    for c, l, p, pr_, m, y, a, pnl, isl in rows:
        if c in s and l == lb and p == pb and np.isfinite(pnl): s[c][0] += pnl; s[c][1] += 1; s[c][2] += y; s[c][3] += pr_
    x = np.array([v[0] for v in s.values()]); w = np.array([v[1] for v in s.values()], float); keep = w > 0
    if keep.sum() == 0: return dict(n=0)
    o = boot(x[keep], w=w[keep]); o['contracts'] = int(w.sum()); o['races'] = int(keep.sum()); o['win'] = float(sum(v[2] for v in s.values()) / w.sum()); o['price'] = float(sum(v[3] for v in s.values()) / w.sum())
    return o


def select_test(rows, train, test, k=3, minn=10):
    g = grid(rows, train, b=200, minn=minn); e = g['est']; ok = (e['npnl'] >= minn) & (e['races'] >= 5)
    cand = sorted([(e['pnl'][i, j], i, j) for i in range(6) for j in range(6) if ok[i, j] and np.isfinite(e['pnl'][i, j])], reverse=True)[:k]
    return [dict(cell=f'{LBN[i]} x {PBN[j]}', lap_bucket=LBN[i], price_bucket=PBN[j], train=cell_eval(rows, train, i, j), test=cell_eval(rows, test, i, j)) for _, i, j in cand]


def tab(g):
    e = g['est']; T = []
    for i in range(6):
        for j in range(6):
            if e['n'][i, j] == 0: continue
            T.append(dict(lap=LBN[i], price=PBN[j], n=int(e['n'][i, j]), races=int(e['races'][i, j]), mean_price=e['price'][i, j], mean_mid=e['mid'][i, j], win=e['win'][i, j], win_ci=[g['win_ci'][0][i, j], g['win_ci'][1][i, j]],
                          gap=e['gap'][i, j], gap_ci=[g['gap_ci'][0][i, j], g['gap_ci'][1][i, j]], pnl=e['pnl'][i, j], pnl_ci=[g['pnl_ci'][0][i, j], g['pnl_ci'][1][i, j]],
                          pnl_adj_ci=[g['pnl_adj_ci'][0][i, j], g['pnl_adj_ci'][1][i, j]], eligible=bool(g['eligible'][i, j])))
    return T


def main():
    res = dict(races=RACES, expanding_races=EXP, lap_buckets=LBN, price_buckets=PBN)
    C = curves(); res['curves'] = {}
    for who, d in C.items():
        res['curves'][who] = {nm: dict(zip(('mean', 'lo', 'hi'), band(M))) for nm, M in d.items()}
    # winner/leader gap market minus model by quarter of the race (per race mean over laps, CI over races)
    qs = [(0, .25), (.25, .5), (.5, .75), (.75, 1.01)]; res['gap_by_quarter'] = {}
    for who in ('winner', 'leader'):
        for mod in ('v2 MC expanding', 'C1now expanding', 'A3 MC LORO'):
            for lo, hi in qs:
                cols = [q for q in range(NB) if lo <= EDGES[q] < hi]
                x = np.nanmean(C[who]['market (pa)'][:, cols] - C[who][mod][:, cols], 1)
                res['gap_by_quarter'][f'{who}|{mod}|{lo:.2f}-{hi:.2f}'] = boot(x)
            if who == 'leader':
                for lo, hi in qs:
                    cols = [q for q in range(NB) if lo <= EDGES[q] < hi]
                    res['gap_by_quarter'][f'leader|market-outcome|{lo:.2f}-{hi:.2f}'] = boot(np.nanmean(C['leader']['market (pa)'][:, cols] - C['leader']['outcome: leader wins'][:, cols], 1))
    (CACHE / 'partB_curves.pkl').write_bytes(pickle.dumps(dict(C=C, EDGES=EDGES, RACES=RACES)))
    # grids
    res['grids'] = {}; res['select'] = {}
    for key, races, lab in (('mid', RACES, 'market mid (18 races)'), ('C1_exp', EXP, 'C1now expanding (13 races)'), ('v2_exp', EXP, 'v2 MC expanding (13 races)'),
                            ('A3_loro', RACES, 'A3 MC LORO (18, not chronological)'), ('C1_loro', RACES, 'C1now LORO (18, not chronological)')):
        rows = contracts(key, races); g = grid(rows, races)
        res['grids'][key] = dict(label=lab, n_contracts=len(rows), cells=tab(g), maxt_crit=g['maxt_crit'], n_eligible=g['n_eligible'], n_cells_ci_excl0=g['n_cells_ci_excl0'], n_cells_adj_excl0=g['n_cells_adj_excl0'],
                                 expected_by_chance=.05 * g['n_eligible'])
        h = len(races) // 2 if key in ('mid', 'A3_loro', 'C1_loro') else 6
        res['select'][key] = dict(train=races[:h], test=races[h:], cells=select_test(rows, races[:h], races[h:]))
        if key == 'mid': (CACHE / 'partB_rows_mid.pkl').write_bytes(pickle.dumps(rows))
        print('==', lab, 'contracts', len(rows), 'eligible', g['n_eligible'], 'CI excl 0', g['n_cells_ci_excl0'], 'adjusted', g['n_cells_adj_excl0'], 'crit', round(g['maxt_crit'], 2))
        for t in tab(g):
            if t['eligible']: print(f"  {t['lap']:8s} {t['price']:7s} n{t['n']:4d} r{t['races']:2d} p {t['mean_price']:.3f} win {t['win']:.3f} gap {t['gap']:+.3f} [{t['gap_ci'][0]:+.3f},{t['gap_ci'][1]:+.3f}] pnl/$ {t['pnl']:+.3f} [{t['pnl_ci'][0]:+.3f},{t['pnl_ci'][1]:+.3f}] adj [{t['pnl_adj_ci'][0]:+.2f},{t['pnl_adj_ci'][1]:+.2f}]")
        for s in res['select'][key]['cells']: print('  SELECT', s['cell'], 'train', fmt(s['train']), s['train'].get('contracts'), '| test', fmt(s['test']), s['test'].get('contracts'), s['test'].get('races'))
    # exploratory (added after the first run showed thin cells): every lap is an entry, race-cluster bootstrap
    res['grids_all_laps'] = {}; res['select_all_laps'] = {}
    for key, races, lab in (('mid', RACES, 'market mid, all laps (18 races)'), ('v2_exp', EXP, 'v2 MC expanding, all laps (13)'), ('C1_exp', EXP, 'C1now expanding, all laps (13)')):
        rows = contracts(key, races, unit='all'); g = grid(rows, races, minn=30)
        res['grids_all_laps'][key] = dict(label=lab, n_obs=len(rows), cells=tab(g), maxt_crit=g['maxt_crit'], n_eligible=g['n_eligible'], n_cells_ci_excl0=g['n_cells_ci_excl0'], n_cells_adj_excl0=g['n_cells_adj_excl0'], expected_by_chance=.05 * g['n_eligible'])
        h = len(races) // 2 if key == 'mid' else 6
        res['select_all_laps'][key] = dict(train=races[:h], test=races[h:], cells=select_test(rows, races[:h], races[h:], minn=30))
        print('== ALL LAPS', lab, 'obs', len(rows), 'eligible', g['n_eligible'], 'CI excl 0', g['n_cells_ci_excl0'], 'adjusted', g['n_cells_adj_excl0'], 'crit', round(g['maxt_crit'], 2))
        for t in tab(g):
            if t['eligible']: print(f"  {t['lap']:8s} {t['price']:7s} n{t['n']:5d} r{t['races']:2d} p {t['mean_price']:.3f} win {t['win']:.3f} gap {t['gap']:+.3f} [{t['gap_ci'][0]:+.3f},{t['gap_ci'][1]:+.3f}] pnl/$ {t['pnl']:+.3f} [{t['pnl_ci'][0]:+.3f},{t['pnl_ci'][1]:+.3f}] adj [{t['pnl_adj_ci'][0]:+.2f},{t['pnl_adj_ci'][1]:+.2f}]")
        for s_ in res['select_all_laps'][key]['cells']: print('  SELECT', s_['cell'], 'train', fmt(s_['train']), s_['train'].get('contracts'), '| test', fmt(s_['test']), s_['test'].get('contracts'), s_['test'].get('races'))
    jdump(res, HERE / 'partB.json')


if __name__ == '__main__': main()
