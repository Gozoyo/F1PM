"""Part A: tabular Q-learning policies (QL with model edge in the state, QLm market-only). See PROTOCOL.md."""
import os
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(_k, '1')
from a_common import *
import random, itertools, time
GRID = [dict(alpha=a, gamma=g, eps=e) for a in (.05, .2) for g in (.95, 1.0) for e in (.05, .2)]
EPOCHS = 200; SEEDS = 5; NPH, NPR, NED, NST, NPOS = 4, 4, 5, 3, 3
FEAS = {0: (0, 1, 2), 1: (0, 2), -1: (0, 1)}   # actions 0 hold, 1 buy, 2 sell; by position


def prep(R, use_edge=True):
    """static per-race arrays as python lists for a fast inner loop"""
    n, J = R['mid'].shape; mid = R['mid'].copy()
    for j in range(J):   # forward fill mids
        last = np.nan
        for k in range(n):
            if np.isfinite(mid[k, j]) and mid[k, j] > 0: last = mid[k, j]
            else: mid[k, j] = last
    e = R['c1'] - R['pa']; T0 = R['G'][0]; mins = (R['G'] - T0) / 60
    ph = np.where(mins <= 3, 0, np.where(R['frac'] < .25, 1, np.where(R['frac'] < .75, 2, 3)))
    st = np.where(R['stat'] != 'GREEN', 2, np.where(R['yellow'], 1, 0))
    pr = np.clip(np.digitize(np.nan_to_num(mid, nan=0.), [.25, .5, .75]), 0, 3)
    ed = np.digitize(e, [-.05, -.02, .02 + 1e-12, .05 + 1e-12]) if use_edge else np.zeros_like(pr)
    base = ((ph[:, None] * NPR + pr) * (NED if use_edge else 1) + ed) * NST + st[:, None]   # * NPOS + (pos+1)
    start = [next((k for k in range(n) if np.isfinite(mid[k, j]) and mid[k, j] >= MINP), n) for j in range(J)]
    yes = np.where((R['ask'] >= .02) & (R['ask'] <= .98), R['ask'], np.nan); no = np.where((R['bid'] >= .02) & (R['bid'] <= .98), 1 - R['bid'], np.nan)
    nyes = [[ncontracts(float(yes[k, j])) if np.isfinite(yes[k, j]) else 0 for j in range(J)] for k in range(n)]
    nno = [[ncontracts(float(no[k, j])) if np.isfinite(no[k, j]) else 0 for j in range(J)] for k in range(n)]
    return dict(n=n, J=J, mid=mid.tolist(), bid=R['bid'].tolist(), ask=R['ask'].tolist(), base=base.tolist(), start=start, nyes=nyes, nno=nno, w=R['w'], code=R['code'],
                elig=(np.nan_to_num(mid, nan=0.) >= MINP).tolist())


def _fee(m, c): return math.ceil(round(.07 * m * c * (1 - c) * 100, 9)) / 100


def episode(D, Q, alpha=0., gamma=1., eps=0., rng=None, learn=False, stats=None):
    """one race; returns realised P&L (sum of rewards). Q is a flat list over state*3+action."""
    n, J, mid, bid, ask, base, start, w = D['n'], D['J'], D['mid'], D['bid'], D['ask'], D['base'], D['start'], D['w']
    pos = [0] * J; nc = [0] * J; opens = 0; total = 0.; ntr = 0
    for k in range(n):
        last = k == n - 1
        for j in range(J):
            if k < start[j]: continue
            p = pos[j]; s = base[k][j] * NPOS + p + 1; m0 = mid[k][j]
            if last:
                v0 = (nc[j] * m0 if p > 0 else nc[j] * (1 - m0)) if p else 0.
                v1 = (nc[j] * (1. if j == w else 0.) if p > 0 else nc[j] * (0. if j == w else 1.)) if p else 0.
                r = v1 - v0; total += r
                if learn: Q[s * 3] += alpha * (r - Q[s * 3])
                continue
            # feasible actions
            fa = [0]
            b1, a1 = bid[k + 1][j], ask[k + 1][j]; q_ok = b1 == b1 and a1 == a1
            if p == 0:
                if opens < RACE_CAP and k + 1 < n - 2 and D['elig'][k][j]:
                    if D['nyes'][k + 1][j]: fa.append(1)
                    if D['nno'][k + 1][j]: fa.append(2)
            elif q_ok: fa.append(2 if p > 0 else 1)
            if stats is not None: stats['dec'] += 1
            if learn and rng.random() < eps: a = rng.choice(fa)
            else:
                a = 0; best = Q[s * 3]
                for x in fa[1:]:
                    if Q[s * 3 + x] > best + 1e-12: a, best = x, Q[s * 3 + x]
            if stats is not None and a != 0: stats['nonhold'] += 1; stats['nonhold_flat' if p == 0 else 'nonhold_open'] += 1
            if stats is not None: stats['flat' if p == 0 else 'open'] += 1
            m1 = mid[k + 1][j]; v0 = (nc[j] * m0 if p > 0 else nc[j] * (1 - m0)) if p else 0.
            if a == 0:
                np_ = p; r = ((nc[j] * m1 if p > 0 else nc[j] * (1 - m1)) - v0) if p else 0.
            elif p == 0:
                side = 1 if a == 1 else -1; c = a1 if side > 0 else 1 - b1; mm = D['nyes'][k + 1][j] if side > 0 else D['nno'][k + 1][j]; f = _fee(mm, c)
                r = (mm * m1 if side > 0 else mm * (1 - m1)) - mm * c - f; pos[j] = np_ = side; nc[j] = mm; opens += 1; ntr += 1
            else:
                x = b1 if p > 0 else 1 - a1; f = _fee(nc[j], x) if 0 < x < 1 else 0.; r = nc[j] * x - f - v0; pos[j] = np_ = 0; nc[j] = 0; ntr += 1
            total += r
            if learn:
                s2 = base[k + 1][j] * NPOS + np_ + 1; nxt = max(Q[s2 * 3 + x] for x in FEAS[np_])
                Q[s * 3 + a] += alpha * (r + gamma * nxt - Q[s * 3 + a])
    if stats is not None: stats['trades'] += ntr
    return total


def train(Ds, cfg, seed, nstate):
    Q = [0.] * (nstate * 3); rng = random.Random(seed); order = list(range(len(Ds)))
    for _ in range(EPOCHS):
        rng.shuffle(order)
        for i in order: episode(Ds[i], Q, cfg['alpha'], cfg['gamma'], cfg['eps'], rng, learn=True)
    return Q


def evalQ(Ds, Q, stats=None): return [episode(D, Q, stats=stats) for D in Ds]


def nstates(use_edge): return NPH * NPR * (NED if use_edge else 1) * NST * NPOS


def fit_fold(train_codes, use_edge, Dall):
    """inner 4-fold CV over train_codes (date order, index mod 4), pick config, retrain 5 seeds, average Q"""
    ns = nstates(use_edge); tr = [Dall[c] for c in train_codes]; cv = {}
    for gi, cfg in enumerate(GRID):
        sc = []
        for f in range(4):
            a = [D for i, D in enumerate(tr) if i % 4 != f]; b = [D for i, D in enumerate(tr) if i % 4 == f]
            Q = train(a, cfg, 1000 + f, ns); sc += evalQ(b, Q)
        cv[gi] = float(np.mean(sc))
    gbest = max(cv, key=lambda g: (round(cv[g], 9), -g)); cfg = GRID[gbest]
    Qs = [train(tr, cfg, s, ns) for s in range(SEEDS)]; Q = list(np.mean(Qs, 0))
    return Q, gbest, cv, Qs


def visited_nonhold(Q, use_edge):
    """share of states (with any nonzero Q) whose greedy feasible action is not hold"""
    ns = nstates(use_edge); vis = 0; nh = 0
    for s in range(ns):
        p = s % NPOS - 1; q = [Q[s * 3 + a] for a in FEAS[p]]
        if any(abs(x) > 1e-12 for x in q):
            vis += 1; a = FEAS[p][int(np.argmax(q))]
            if q[FEAS[p].index(a)] > q[0] + 1e-12: nh += 1
    return vis, nh


def _job(arg):
    test, use_edge = arg
    Dall = {c: prep(race_data(c), use_edge) for c in RACES}; tr = [c for c in RACES if c != test]
    t = time.time(); Q, g, cv, Qs = fit_fold(tr, use_edge, Dall)
    st = dict(dec=0, nonhold=0, nonhold_flat=0, nonhold_open=0, flat=0, open=0, trades=0); pnl = episode(Dall[test], Q, stats=st)
    ins = evalQ([Dall[c] for c in tr], Q); seed_pnl = [episode(Dall[test], q_) for q_ in Qs]
    vis, nh = visited_nonhold(Q, use_edge)
    return dict(test=test, use_edge=use_edge, pnl=pnl, cfg=g, cv=cv, stats=st, insample_mean=float(np.mean(ins)), seed_pnl=seed_pnl, visited=vis, visited_nonhold=nh, sec=time.time() - t)


if __name__ == '__main__':
    from multiprocessing import Pool
    for c in RACES: race_data(c)   # build cache serially
    jobs = [(c, ue) for ue in (True, False) for c in RACES]
    with Pool(18) as P: res = P.map(_job, jobs, chunksize=1)
    (R5 / 'a_ql_results.pkl').write_bytes(pickle.dumps(res))
    for r in res: print(r['test'], 'edge' if r['use_edge'] else 'mkt', round(r['pnl'], 2), 'cfg', r['cfg'], 'ins', round(r['insample_mean'], 2), r['stats'], 'sec', round(r['sec']))
