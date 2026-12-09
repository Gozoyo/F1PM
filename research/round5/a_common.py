"""Part A shared data and policy simulator. Read-only use of inrace_v3 (panels, C1now LORO preds, core/panel for race dirs)."""
import os, sys, json, pickle, math
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
R5 = Path(__file__).resolve().parent; REV = R5.parent; V3 = REV / 'inrace_v3'
sys.path.insert(0, str(V3 / 'core'))
CACHE = R5 / 'cache'; CACHE.mkdir(exist_ok=True)
UNIT = 10.0; RACE_CAP = 3; MINP = .10; B = 10000
THETA = [.02, .03, .05, .075, .10, .15]
RACES = json.loads((V3 / 'races.json').read_text())['eval']


def fee(n, p): return math.ceil(round(.07 * n * p * (1 - p) * 100, 9)) / 100


def ncontracts(c):
    if not (.02 <= c <= .98): return 0
    m = int(UNIT / (c + .07 * c * (1 - c)))
    while m and m * c + fee(m, c) > UNIT: m -= 1
    return m


def rboot(x, seed=1, b=B):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 2: return dict(mean=float(x.mean()) if len(x) else None, lo=None, hi=None, n=len(x))
    m = x[np.random.default_rng(seed).integers(0, len(x), (b, len(x)))].mean(1)
    return dict(mean=float(x.mean()), lo=float(np.quantile(m, .025)), hi=float(np.quantile(m, .975)), lo90=float(np.quantile(m, .05)), hi90=float(np.quantile(m, .95)), n=len(x), npos=int((x > 0).sum()), nneg=int((x < 0).sum()))


def _ep(s):
    import datetime as dt
    return dt.datetime.fromisoformat(s.replace('Z', '+00:00')).timestamp()


def race_data(c):
    """panel + C1now + yellow/rain flags for race c. UNIS only when INRACE_ALLOW_AUSTIN=1."""
    p = CACHE / f'race_{c}.pkl'
    if c == 'UNIS' and os.environ.get('INRACE_ALLOW_AUSTIN') != '1': raise PermissionError('Austin is the locked hold-out')
    if p.exists(): return pickle.loads(p.read_bytes())
    import panel as Q
    P = Q.load(c)
    if c == 'UNIS': c1 = pickle.loads((V3 / 'austin_holdout' / 'preds.pkl').read_bytes())['preds']['main']['C1now']
    else: c1 = pickle.loads((V3 / 'arms' / 'C' / 'preds.pkl').read_bytes())['C1now'][c]
    d = Path(Q.M.DIR[c]); rc = json.loads((d / 'race_control.json').read_text('utf8')); st = json.loads((d / 'stints.json').read_text('utf8'))
    G = P['G']; ys = [_ep(r['date']) for r in rc if (r.get('flag') or '') in ('YELLOW', 'DOUBLE YELLOW')]
    yellow = np.array([any(T - 60 < t <= T for t in ys) for T in G])
    # rain: first wet/inter stint (its lap_start mapped to minutes via panel lap) or race-control RAIN+WET message
    wl = [s['lap_start'] for s in st if s.get('compound') in ('INTERMEDIATE', 'WET') and s.get('lap_start')]
    rmsg = [_ep(r['date']) for r in rc if 'RAIN' in (r.get('message') or '').upper() and 'WET' in (r.get('message') or '').upper()]
    rain = np.zeros(len(G), bool)
    if wl: rain |= P['lap'] >= min(wl)
    if rmsg: rain |= G >= min(rmsg)
    rain = np.maximum.accumulate(rain)
    out = dict(code=c, G=G, AC=P['AC'], w=P['w'], bid=P['bid'], ask=P['ask'], mid=P['mid'], pa=P['pa'], c1=np.asarray(c1, float), frac=P['frac'], phase=P['phase'],
               stat=np.array([str(s) for s in P['stat']]), yellow=yellow, rain=rain, n_yellow_msgs=len(ys), n_rain_msgs=len(rmsg), wet_laps=wl[:3])
    p.write_bytes(pickle.dumps(out)); return out


# ---------------------------------------------------------------- simulator
class Book:
    """positions per contract for one race; handles fills, fees, cap, settlement; returns realised P&L and trade log"""
    def __init__(s, R, cap=RACE_CAP):
        s.R = R; s.pos = {}; s.n = {}; s.cash = 0.; s.opens = 0; s.cap = cap; s.log = []

    def price(s, k, j, side):
        """fill price at minute k for buying YES (side +1) or NO (side -1)"""
        b, a = s.R['bid'][k, j], s.R['ask'][k, j]
        if not (np.isfinite(b) and np.isfinite(a)): return None
        return float(a) if side > 0 else float(1 - b)

    def can_open(s, k, j, side):
        n = len(s.R['G'])
        if s.pos.get(j, 0) != 0 or (s.cap is not None and s.opens >= s.cap) or k + 1 >= n - 2: return False
        c = s.price(k + 1, j, side); return c is not None and ncontracts(c) > 0

    def open(s, k, j, side, tag=''):
        """decided at k, filled at k+1"""
        c = s.price(k + 1, j, side); m = ncontracts(c); f = fee(m, c); s.cash -= m * c + f; s.pos[j] = side; s.n[j] = m; s.opens += 1
        s.log.append(dict(k=k, j=j, act='open', side=side, price=c, n=m, fee=f, tag=tag)); return m, c, f

    def can_close(s, k, j):
        if s.pos.get(j, 0) == 0 or k + 1 >= len(s.R['G']): return False
        b, a = s.R['bid'][k + 1, j], s.R['ask'][k + 1, j]; return np.isfinite(b) and np.isfinite(a)

    def close(s, k, j, tag=''):
        side = s.pos[j]; m = s.n[j]; b, a = float(s.R['bid'][k + 1, j]), float(s.R['ask'][k + 1, j]); x = b if side > 0 else 1 - a
        f = fee(m, x) if 0 < x < 1 else 0.; s.cash += m * x - f; s.pos[j] = 0; s.log.append(dict(k=k, j=j, act='close', side=side, price=x, n=m, fee=f, tag=tag)); return x

    def settle(s):
        w = s.R['w']
        for j, side in s.pos.items():
            if side: s.cash += s.n[j] * ((1. if j == w else 0.) if side > 0 else (0. if j == w else 1.)); s.log.append(dict(k=len(s.R['G']), j=j, act='settle', side=side, n=s.n[j]))
        return s.cash


def n_trades(log): return sum(1 for z in log if z['act'] in ('open', 'close'))


# ---------------------------------------------------------------- rule-type policies
def run_rule(R, th, freeze=True, rain_stop=True, first=3, last_open=5, last10=True, spread_cap=.10, cap=RACE_CAP, veto=False):
    """R1-R6 rule; parameters let Part B switch gates off"""
    bk = Book(R, cap); n = len(R['G']); e = R['c1'] - R['pa']; T0 = R['G'][0]
    if veto: return 0., bk.log
    for k in range(n):
        mins = (R['G'][k] - T0) / 60
        if mins > first or mins > last_open: break
        if last10 and k >= n - 10: break
        if freeze and (R['stat'][k] != 'GREEN' or R['yellow'][k]): continue
        if rain_stop and R['rain'][k]: break
        for j in range(e.shape[1]):
            if not np.isfinite(R['mid'][k, j]) or R['mid'][k, j] < MINP or abs(e[k, j]) <= th: continue
            if spread_cap is not None and not (R['ask'][k, j] - R['bid'][k, j] <= spread_cap + 1e-9): continue
            side = 1 if e[k, j] > 0 else -1
            if bk.can_open(k, j, side): bk.open(k, j, side, 'R1')
    return bk.settle(), bk.log


def run_mcedge(R, th, cap=RACE_CAP):
    bk = Book(R, cap); n = len(R['G']); e = R['c1'] - R['pa']
    for k in range(n):
        for j in range(e.shape[1]):
            p = bk.pos.get(j, 0)
            if p and e[k, j] * p < 0 and bk.can_close(k, j): bk.close(k, j, 'flip'); continue
            if not p and np.isfinite(R['mid'][k, j]) and R['mid'][k, j] >= MINP and abs(e[k, j]) > th:
                side = 1 if e[k, j] > 0 else -1
                if bk.can_open(k, j, side): bk.open(k, j, side, 'edge')
    return bk.settle(), bk.log


def nested_theta(pnl):
    """pnl[race][theta] -> {race: theta chosen on the others (max mean, ties -> larger)}"""
    cs = list(pnl); out = {}
    for c in cs:
        o = np.array([np.mean([pnl[d][t] for d in cs if d != c]) for t in THETA]); out[c] = THETA[max(range(len(THETA)), key=lambda i: (round(o[i], 9), i))]
    return out


def all_theta(pnl):
    o = np.array([np.mean([pnl[d][t] for d in pnl]) for t in THETA]); return THETA[max(range(len(THETA)), key=lambda i: (round(o[i], 9), i))]
