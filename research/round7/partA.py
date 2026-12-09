"""Part A: pre-race benchmark table at T1 (winner market). See PROTOCOL.md."""
from r7 import *
import math
pr = load_pkl(REV / 'round2' / 'form' / 'preds.pkl'); D = pr['D']; PR = pr['PR']
W, _ = load_pkl(REV / 'round2' / 'form' / 'cache' / 'weekends.pkl')
assert [w['code'] for w in W] == [d['code'] for d in D]
X3 = load_pkl(REV / 'round3' / 'ml' / 'p1_preds.pkl')
assert [r['code'] for r in X3['rows']] == [d['code'] for d in D] and all(r['ac'] == d['ac'] for r, d in zip(X3['rows'], D))
PRE = load_pkl(REV / 'round6' / 'backtest' / 'prerace.pkl')['recs']
IDX = list(range(10, len(D)))
LN = math.log(10) / 400


def soft(u): u = np.asarray(u, float); u = u - u.max(); e = np.exp(u); return e / e.sum()


# ---------------------------------------------------------------- 2. grid-slot win rates
def slot_rates(i):
    wins = np.zeros(30); n = 0
    for h in range(i):
        s = int(round(D[h]['slot'][D[h]['w']])); wins[s] += 1; n += 1
    return wins, n


def p_slot(i):
    wins, n = slot_rates(i); s = np.rint(D[i]['slot']).astype(int); r = (wins[s] + .5) / (n + .5 * 20); return r / r.sum()


# ---------------------------------------------------------------- 3. one-parameter grid softmax
def p_gsoft(i):
    ls = [(np.log(np.array(D[h]['slot'], float)), D[h]['w']) for h in range(i)]
    def nll(b): return -sum(math.log(max(soft(-b * l)[w], 1e-300)) for l, w in ls)
    g = np.linspace(0, 6, 61); b = g[np.argmin([nll(x) for x in g])]
    for h in (.05, .01): z = b + np.arange(-5, 6) * h; z = z[z >= 0]; b = z[np.argmin([nll(x) for x in z])]
    return soft(-b * np.log(np.array(D[i]['slot'], float))), float(b)


# ---------------------------------------------------------------- 4. Elo
def elo_paths(K):
    """pre-race ratings for every race: driver dict, team dict (each from earlier races only)"""
    Rd, Rt = {}, {}; out = []
    for h, w in enumerate(W):
        out.append((dict(Rd), dict(Rt)))
        res = w['res']; team = w['rteam']; cars = [a for a in res if a in team]
        big = 1 + max([v for v in res.values() if v] or [0])
        pos = {a: (res[a] if res[a] else big) for a in cars}; n = len(cars)
        dd = {a: 0. for a in cars}; dt = {}
        for a in cars:
            for b in cars:
                if a == b: continue
                S = 1. if pos[a] < pos[b] else (.5 if pos[a] == pos[b] else 0.)
                Ed = 1 / (1 + 10 ** ((Rd.get(b, 1500) - Rd.get(a, 1500)) / 400)); dd[a] += K / (n - 1) * (S - Ed)
                if team[a] != team[b]:
                    Et = 1 / (1 + 10 ** ((Rt.get(team[b], 1500) - Rt.get(team[a], 1500)) / 400)); dt[team[a]] = dt.get(team[a], 0.) + K / (n - 1) * (S - Et)
        for a in cars: Rd[a] = Rd.get(a, 1500) + dd[a]
        for t, v in dt.items(): Rt[t] = Rt.get(t, 1500) + v
    return out


KS = [4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256]; CS = np.round(np.arange(.25, 5.01, .25), 2)
EP = {K: elo_paths(K) for K in KS}


def elo_util(K, h, kind):
    Rd, Rt = EP[K][h]; r = D[h]; tm = W[h]['qteam']
    ud = np.array([Rd.get(a, 1500) - 1500 for a in r['ac']]); ut = np.array([Rt.get(tm.get(a, r['team'][k]), 1500) - 1500 for k, a in enumerate(r['ac'])])
    return {'drv': ud, 'team': ut, 'both': ud + ut}[kind] * LN


# winner log-lik table LLE[kind][K][c][h]
LLE = {}
for kind in ('drv', 'team', 'both'):
    LLE[kind] = {K: {c: np.array([math.log(soft(c * elo_util(K, h, kind))[D[h]['w']]) for h in range(len(D))]) for c in CS} for K in KS}


def p_elo(i, kind):
    best = max(((K, c) for K in KS for c in CS), key=lambda kc: LLE[kind][kc[0]][kc[1]][:i].sum())
    return soft(best[1] * elo_util(best[0], i, kind)), best


# ---------------------------------------------------------------- metrics
def metrics(p, w):
    p = np.asarray(p, float); y = np.zeros(len(p)); y[w] = 1
    g = int((p > p[w] + 1e-12).sum()); e = int((np.abs(p - p[w]) <= 1e-12).sum())   # ties broken at random: expected hit
    return dict(top1=float(g == 0) / e, top3=0. if g >= 3 else min(1., (3 - g) / e), brier=float(((p - y) ** 2).sum()), ll=float(-math.log(max(p[w], 1e-4))), pw=float(p[w]))


def main():
    P = {}; info = {'gsoft_beta': {}, 'elo_choice': {}}
    for i in IDX:
        r = D[i]; n = len(r['ac']); q = {}
        q['uniform'] = np.ones(n) / n
        q['slot_rate'] = p_slot(i)
        q['grid_softmax'], info['gsoft_beta'][r['code']] = p_gsoft(i)
        for kind, nm in (('drv', 'elo_driver'), ('team', 'elo_team'), ('both', 'elo_driver_team')):
            q[nm], ch = p_elo(i, kind); info['elo_choice'].setdefault(nm, {})[r['code']] = ch
        q['PL_B0'] = np.asarray(PR['B0'][i]); q['DF4'] = np.asarray(PR['DF4'][i]); q['XGB'] = np.asarray(X3['PR']['XGB'][i])
        for k, v in q.items(): assert len(v) == n and abs(v.sum() - 1) < 1e-6, (k, r['code'])
        P[i] = q
    mk = {}
    for z in PRE:
        i = z['i']; m = z['MK']['T1']; assert z['ac'] == D[i]['ac'] and z['win'] == D[i]['w']
        pa = np.asarray(m['pa'], float); mid = np.where(np.isfinite(m['mid']) & (np.asarray(m['mid']) > 0), m['mid'], .0005); pp = mid / mid.sum()
        P[i]['kalshi_add'] = pa; P[i]['kalshi_prop'] = pp; P[i]['pool_DF4_mkt'] = soft(.5 * np.log(P[i]['DF4']) + .5 * np.log(pa)); mk[i] = dict(ok=m['ok'], stale_h=m['stale_h'], nquoted=m['nquoted'])
    I46 = [z['i'] for z in PRE]
    models = ['uniform', 'slot_rate', 'grid_softmax', 'elo_driver', 'elo_team', 'elo_driver_team', 'PL_B0', 'DF4', 'XGB', 'kalshi_add', 'kalshi_prop', 'pool_DF4_mkt']
    M = {i: {k: metrics(v, D[i]['w']) for k, v in P[i].items()} for i in IDX}
    res = dict(n82=len(IDX), n46=len(I46), races46=[D[i]['code'] for i in I46], market_ok_T1=sum(mk[i]['ok'] for i in I46), tables={}, paired={}, info=info)
    for setname, S, ref in (('82', IDX, 'DF4'), ('46', I46, 'kalshi_add'), ('46_2025', [i for i in I46 if D[i]['year'] == 2025], 'kalshi_add'), ('46_2026', [i for i in I46 if D[i]['year'] == 2026], 'kalshi_add'),
                            ('82_2026', [i for i in IDX if D[i]['year'] == 2026], 'DF4')):
        T = {}; Pd = {}
        for m in models:
            if any(m not in M[i] for i in S): continue
            T[m] = {met: boot([M[i][m][met] for i in S]) for met in ('top1', 'top3', 'brier', 'll', 'pw')}
            if m != ref: Pd[m] = {met: boot([M[i][m][met] - M[i][ref][met] for i in S]) for met in ('top1', 'top3', 'brier', 'll', 'pw')}
        res['tables'][setname] = T; res['paired'][setname] = dict(ref=ref, diff=Pd)
    # also paired vs DF4 on the 46 set (model vs DF4)
    res['paired']['46_vs_DF4'] = dict(ref='DF4', diff={m: {met: boot([M[i][m][met] - M[i]['DF4'][met] for i in I46]) for met in ('ll', 'brier', 'top1')} for m in models if m != 'DF4'})
    res['per_race'] = {D[i]['code']: {m: M[i][m] for m in M[i]} for i in IDX}
    jdump(res, HERE / 'partA.json')
    (CACHE / 'partA_preds.pkl').write_bytes(pickle.dumps(dict(P=P, I46=I46, IDX=IDX)))
    for s in ('82', '46'):
        print('==', s)
        for m, t in res['tables'][s].items(): print(f'{m:16s} top1 {fmtu(t["top1"],2)} top3 {fmtu(t["top3"],2)} brier {fmtu(t["brier"])} ll {fmtu(t["ll"])} pw {fmtu(t["pw"])}')
    print('elo choices last', {k: v[D[IDX[-1]]['code']] for k, v in info['elo_choice'].items()}, 'beta last', info['gsoft_beta'][D[IDX[-1]]['code']])


if __name__ == '__main__': main()
