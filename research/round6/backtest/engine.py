"""Back-test engine: pre-race candidate bets, sizing, in-race execution with overlays, compounding wealth."""
import math, numpy as np
from bt_data import build, inrace, PC
BANK = 1000.; SEED = 598; B = 10000


def fpc(c): return .07 * c * (1 - c)
def fee(n, p): return math.ceil(round(.07 * n * p * (1 - p) * 100, 9)) / 100


def ncon(stake, c):
    if not (np.isfinite(c) and .01 <= c <= .99) or stake <= 0: return 0
    m = int(stake / (c + fpc(c)))
    while m and m * c + fee(m, c) > stake: m -= 1
    return m


def boot(x, seed=SEED):
    x = np.asarray(x, float); n = len(x)
    if n < 2: return dict(mean=float(x.mean()) if n else None, lo=None, hi=None, n=n)
    m = x[np.random.default_rng(seed).integers(0, n, (B, n))].mean(1); xs = np.sort(x)
    return dict(mean=float(x.mean()), lo=float(np.quantile(m, .025)), hi=float(np.quantile(m, .975)), lo90=float(np.quantile(m, .05)), hi90=float(np.quantile(m, .95)),
                n=n, npos=int((x > 0).sum()), nneg=int((x < 0).sum()), without_best=float(xs[:-1].mean()), without_worst=float(xs[1:].mean()))


def verdict(b):
    """protocol scale; 'best race' = the race most favourable to the sign of the mean"""
    if b.get('lo') is None or abs(b['mean']) < 1e-9: return 'none'
    s = np.sign(b['mean']); excl = b['lo'] > 0 or b['hi'] < 0
    drop = b['without_best'] if s > 0 else b['without_worst']
    if excl and np.sign(drop) == s: return 'strong'
    if excl: return 'medium'
    same = (b['npos'] if s > 0 else b['nneg']) / b['n']
    if (b['lo90'] > 0 or b['hi90'] < 0) and same >= 2 / 3: return 'medium'
    return 'weak'


def soft(u): u = u - u.max(); e = np.exp(u); return e / e.sum()


def pi_of(z, w, kind):
    mk = z['MK'][w]
    if kind == 'market': return mk['pa']
    if kind == 'model': return z['P'][w]
    return soft(.5 * np.log(mk['pa']) + .5 * np.log(z['P'][w]))


def cands(z, w, kind='pool', delta=.02, spread=.10, model=True, pole=True, gapmin=.15):
    """candidate pre-race bets at window w: dict(kind, i, side, c, p, edge, kelly)"""
    mk = z['MK'][w]; out = []
    if not mk['ok']: return out
    if model:
        pi = pi_of(z, w, kind)
        for i in range(len(pi)):
            b, a = mk['bid'][i], mk['ask'][i]
            if not (np.isfinite(b) and np.isfinite(a)): continue
            if spread is not None and a - b > spread + 1e-9: continue
            for side, p, c in ((1, pi[i], a), (-1, 1 - pi[i], 1 - b)):
                if not .01 <= c <= .99: continue
                e = p - c - fpc(c)
                if e > delta: out.append(dict(kind='model', i=i, side=side, c=float(c), p=float(p), edge=float(e), kelly=float(e / (1 - c - fpc(c)))))
    if pole and w in z['pole'] and not z['street'] and np.isfinite(z['gap']) and z['gap'] >= gapmin - 1e-9:
        i = z['pole'][w]; a = mk['ask'][i]; base = z['base'][w]
        if np.isfinite(a) and .01 <= a <= .99 and a + fpc(a) < base - .05:
            e = base - a - fpc(a); out.append(dict(kind='pole', i=i, side=1, c=float(a), p=float(base), edge=float(e), kelly=float(e / (1 - a - fpc(a)))))
    return out


def pays(z, b): return float(b['i'] == z['win']) if b['side'] > 0 else float(b['i'] != z['win'])


def ll(p, w): return -math.log(max(float(p[w]), 1e-4))


def max_dd(W):
    W = np.asarray(W, float); pk = np.maximum.accumulate(W); return float(((pk - W) / pk).max())


def path_stats(pnl, rets, W0=BANK, seed=SEED, nb=B, dollars=False):
    """terminal wealth, log growth, DD, sharpe-like, bootstrap P(terminal loss>50%), P(DD>50%)"""
    pnl = np.asarray(pnl, float); r = np.asarray(rets, float); W = W0 + np.concatenate([[0], np.cumsum(pnl)])
    rng = np.random.default_rng(seed); ix = rng.integers(0, len(r), (nb, len(r)))
    P = W0 + np.cumsum(pnl[ix], 1) if dollars else W0 * np.cumprod(1 + np.maximum(r[ix], -1), 1)
    P = np.concatenate([np.full((nb, 1), W0), P], 1); pk = np.maximum.accumulate(P, 1); dd = ((pk - P) / np.where(pk > 0, pk, 1)).max(1)
    lg = np.log(np.maximum(W[1:], 1e-9) / W[:-1])
    return dict(terminal=float(W[-1]), mean_log_growth=float(lg.mean()), max_dd=max_dd(W), sharpe=float(r.mean() / r.std(ddof=1)) if r.std() > 0 else None, mean_ret=float(r.mean()),
                p_loss50=float((P[:, -1] < .5 * W0).mean()), p_dd50=float((dd > .5).mean()), boot_median_terminal=float(np.median(P[:, -1])), boot_q05_terminal=float(np.quantile(P[:, -1], .05)),
                boot_q95_terminal=float(np.quantile(P[:, -1], .95)))


class Lot:
    __slots__ = ('j', 'side', 'n', 'c', 'hedged', 'kind')
    def __init__(s, j, side, n, c, kind): s.j, s.side, s.n, s.c, s.hedged, s.kind = j, side, n, c, False, kind


def scale_caps(bets, W, race_cap, contract_cap):
    """bets have 'stake'; per-contract cap then per-race cap; without a race cap total <= W"""
    if contract_cap is not None:
        by = {}
        for b in bets: by.setdefault(b['i'], []).append(b)
        for v in by.values():
            t = sum(b['stake'] for b in v)
            if t > contract_cap * W:
                for b in v: b['stake'] *= contract_cap * W / t
    t = sum(b['stake'] for b in bets); lim = (race_cap if race_cap is not None else 1.) * W
    if t > lim:
        for b in bets: b['stake'] *= lim / t
    return bets


DEFAULT = dict(window='LO', kind='pool', delta=.02, spread=.10, gapmin=.15, kelly=.25, sizing='kelly', race_cap=.05, contract_cap=.02, pole=True, model=True,
               pole_stop=True, veto=True, inrace='exp', freeze=True, hedge=True, last10=True, compound=True)
NOGATES = dict(race_cap=None, contract_cap=None, pole_stop=False, veto=False, inrace=None, freeze=False, hedge=False, last10=False)


class Strategy:
    def __init__(s):
        o = build(); s.recs = o['recs']; s.I = inrace()
        s.ll_q = [ll(pi_of(z, 'LO', 'pool'), z['win']) for z in s.recs]; s.ll_a = [ll(z['MK']['LO']['pa'], z['win']) for z in s.recs]
        s.pole_cal = [float(z['win'] == z['pole']['LO']) - float(z['MK']['LO']['mid'][z['pole']['LO']]) for z in s.recs]
        s._inveto = {}

    def gates(s, k):
        prev = range(max(0, k - 10), k)
        gm = len(prev) >= 5 and np.mean([s.ll_q[h] - s.ll_a[h] for h in prev]) <= 0
        gp = len(prev) >= 5 and np.mean([s.pole_cal[h] for h in prev]) >= .05
        return bool(gm), bool(gp)

    def inveto(s, src):
        if src in s._inveto: return s._inveto[src]
        codes = [c for c in s.I if s.I[c][src] is not None]; d = {}
        for c in codes:
            R = s.I[c]['R']; p = s.I[c][src]['pool']; w = R['w']; d[c] = float((-np.log(np.clip(p[:, w], 1e-4, 1)) + np.log(np.clip(R['pa'][:, w], 1e-4, 1))).mean())
        v = {}
        for i, c in enumerate(codes):
            prev = codes[max(0, i - 5):i]; v[c] = bool(len(prev) >= 3 and np.mean([d[x] for x in prev]) > 0)
        s._inveto[src] = (v, d); return s._inveto[src]

    def run(s, **kw):
        cfg = dict(DEFAULT, **kw); W = BANK; rows = []; betlog = []
        for k, z in enumerate(s.recs):
            gm, gp = s.gates(k)
            if not cfg['veto']: gm = True
            if not cfg['pole_stop']: gp = True
            bets = cands(z, cfg['window'], cfg['kind'], cfg['delta'], cfg['spread'], cfg['model'] and gm, cfg['pole'] and gp, cfg['gapmin'])
            Wb = W if cfg['compound'] else BANK
            for b in bets:
                b['stake'] = {'kelly': cfg['kelly'] * b['kelly'] * Wb, 'flat10': 10., 'flat1': .01 * Wb}[cfg['sizing']]
            bets = scale_caps(bets, Wb, cfg['race_cap'], cfg['contract_cap'])
            cash = 0.; lots = []; spent = 0.; npre = 0
            for b in bets:
                m = ncon(b['stake'], b['c'])
                if not m: continue
                cost = m * b['c'] + fee(m, b['c']); cash -= cost; spent += cost; lots.append(Lot(b['i'], b['side'], m, b['c'], b['kind'])); npre += 1
                betlog.append(dict(race=z['code'], year=z['year'], kind=b['kind'], side=b['side'], c=b['c'], p=b['p'], edge=b['edge'], n=m, cost=cost, pay=pays(z, b), stage='pre'))
            nin = nh = 0
            if z['year'] == 2026 and z['code'] in s.I:
                cash, spent, nin, nh = s.inrace_exec(z, cfg, lots, cash, spent, Wb, betlog)
            else:
                for L in lots: L.j = L.j  # pre-race index space
            for L in lots:
                if L.n <= 0: continue
                win = s.I[z['code']]['R']['w'] if (z['year'] == 2026 and z['code'] in s.I) else z['win']
                y = float(L.j == win) if L.side > 0 else float(L.j != win); cash += L.n * y
            rows.append(dict(code=z['code'], year=z['year'], W0=W, pnl=cash, ret=cash / Wb, staked=spent, nbets=npre, nin=nin, nhedge=nh, gate_model=gm, gate_pole=gp))
            W += cash
        return rows, betlog

    def inrace_exec(s, z, cfg, lots, cash, spent, Wb, betlog):
        """lots: pre-race lots with j = index in z['ac']; remapped here to panel columns"""
        X = s.I[z['code']]; R = X['R']; AC = list(R['AC']); n = len(R['G'])
        for L in lots:
            a = z['ac'][L.j]; assert a in AC, (z['code'], a); L.j = AC.index(a)
        assert AC.index(z['ac'][z['win']]) == R['w'], z['code']
        src = cfg['inrace']; P = X[src]['pool'] if src and X[src] is not None else None
        veto = bool(cfg['veto'] and P is not None and s.inveto(src)[0].get(z['code'], False))
        opened = set(); nin = nh = 0; bid, ask, G = R['bid'], R['ask'], R['G']
        ev = lambda k: R['stat'][k] != 'GREEN' or bool(R['yellow'][k])
        for k in range(n - 1):
            last = k >= n - 10
            if cfg['hedge'] and not (cfg['last10'] and last):
                for L in lots:
                    if L.hedged or L.n < 2: continue
                    now = bid[k, L.j] if L.side > 0 else 1 - ask[k, L.j]
                    if np.isfinite(now) and now >= L.c + .15:
                        x = bid[k + 1, L.j] if L.side > 0 else 1 - ask[k + 1, L.j]
                        if not (np.isfinite(x) and 0 < x < 1): continue
                        m = L.n // 2; cash += m * x - fee(m, x); L.n -= m; L.hedged = True; nh += 1
            if P is None or veto or (G[k] - G[0]) / 60 > 3 or k + 1 >= n - 2 or (cfg['last10'] and last): continue
            if cfg['freeze'] and ev(k): continue
            cs = []
            for j in range(len(AC)):
                if j in opened: continue
                b, a = bid[k, j], ask[k, j]
                if not (np.isfinite(b) and np.isfinite(a)) or (cfg['spread'] is not None and a - b > cfg['spread'] + 1e-9): continue
                for side, p, c in ((1, P[k, j], a), (-1, 1 - P[k, j], 1 - b)):
                    if not .01 <= c <= .99: continue
                    e = p - c - fpc(c)
                    if e > cfg['delta'] and not any(L.j == j and L.side == -side and L.n > 0 for L in lots): cs.append((e, j, side, p, c))
            for e, j, side, p, c in sorted(cs, reverse=True):
                if cfg['freeze'] and ev(k + 1): continue           # cancel: minute k+1 is an event minute
                cf = ask[k + 1, j] if side > 0 else 1 - bid[k + 1, j]
                if not (np.isfinite(cf) and .01 <= cf <= .99): continue
                kel = e / (1 - c - fpc(c))
                st = {'kelly': cfg['kelly'] * kel * Wb, 'flat10': 10., 'flat1': .01 * Wb}[cfg['sizing']]
                if cfg['contract_cap'] is not None:
                    st = min(st, cfg['contract_cap'] * Wb - sum(L.n * L.c for L in lots if L.j == j))
                st = min(st, (cfg['race_cap'] if cfg['race_cap'] is not None else 1.) * Wb - spent)
                m = ncon(st, cf)
                if not m: continue
                cost = m * cf + fee(m, cf); cash -= cost; spent += cost; lots.append(Lot(j, side, m, cf, 'inrace')); opened.add(j); nin += 1
                y = float(j == R['w']) if side > 0 else float(j != R['w'])
                betlog.append(dict(race=z['code'], year=z['year'], kind='inrace', side=side, c=cf, p=p, edge=e, n=m, cost=cost, pay=y, stage='in', minute=k + 1))
        return cash, spent, nin, nh
