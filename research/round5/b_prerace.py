"""Part B1: pre-race 6+1 role ablation over the 46 Kalshi winner markets (2025+2026). See PROTOCOL.md."""
import os
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(_k, '1')
import sys, json, pickle, math, copy; sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
R5 = Path(__file__).resolve().parent; REV = R5.parent
sys.path.insert(0, str(REV / 'round4' / 'pole'))
import pcommon as PC            # also puts round2/form on sys.path
import pl as PL
BANK = 1000.; CAP = .05; SEED = 598
STREETH = {'Melbourne', 'Miami', 'Montreal', 'Monte Carlo', 'Baku', 'Singapore', 'Las Vegas', 'Jeddah'}   # round3 mlcommon list
CODES = ['B0', 'DF4']


def fee(n, p): return math.ceil(round(.07 * n * p * (1 - p) * 100, 9)) / 100
def fpc(c): return .07 * c * (1 - c)


def boot(x): return PC.boot(x)


def grid_rows(D):
    """copy of round2 rows with lg = log(official grid slot); car missing from grid -> back of grid"""
    G = copy.deepcopy(D); nfb = 0
    for r in G:
        g = r['grid']; mx = max([v for v in g.values() if v] or [len(r['ac'])])
        sl = []
        for a, s in zip(r['ac'], r['slot']):
            v = g.get(a)
            if not v: v = mx + 1; nfb += 1
            sl.append(v)
        r['gslot'] = sl; r['f']['lg'] = np.log(np.array(sl, float))
    return G, nfb


def rolling(D, first=10):
    out = {}
    for i in range(first, len(D)):
        th = PL.fit(D[:i], PL.SPEC['DF4']); out[i] = PL.soft(PL.util(th, D[i], PL.SPEC['DF4']))
    return out


def soft(u): u = u - u.max(); e = np.exp(u); return e / e.sum()


def market(Q, ev, ac, t):
    q = Q.at(ev, t)
    mid = np.array([(q[a][0] + q[a][1]) / 2 if a in q and np.isfinite(q[a][0]) and np.isfinite(q[a][1]) and q[a][0] + q[a][1] > 0 else .0005 for a in ac])
    bid = np.array([q[a][0] if a in q else np.nan for a in ac]); ask = np.array([q[a][1] if a in q else np.nan for a in ac])
    return dict(mid=mid, pa=PC.add_devig(mid), bid=bid, ask=ask)


def buy(stake, c, win):
    """stake $ on a contract at price c paying win (1/0) -> (cost, pnl, n)"""
    if not (np.isfinite(c) and .01 <= c <= .99) or stake <= 0: return 0., 0., 0
    m = int(stake / (c + fpc(c)))
    while m and m * c + fee(m, c) > stake: m -= 1
    if not m: return 0., 0., 0
    cost = m * c + fee(m, c); return cost, m * win - cost, m


def decide(r, mk, p_model, q, win_idx, pole_idx, gate_model, gate_pole, base, analyst=True, gapok=True):
    """list of (stake $, price, pays-if-win flag...) bets for one race"""
    bets = []
    if gate_model:
        for i in range(len(q)):
            b, a = mk['bid'][i], mk['ask'][i]
            if not (np.isfinite(b) and np.isfinite(a)): continue
            sp = a - b
            for side, p, c in ((1, q[i], a), (-1, 1 - q[i], 1 - b)):
                if not .01 <= c <= .99: continue
                if analyst:
                    edge = p - c - fpc(c)
                    if edge >= .02 and sp <= .10 + 1e-9: bets.append(dict(kind='model', i=i, side=side, c=c, stake=BANK * edge / (1 - c - fpc(c)) / 4))
                elif p - c > 0: bets.append(dict(kind='model', i=i, side=side, c=c, stake=BANK * .01))
    if gate_pole and pole_idx is not None and gapok:
        a = mk['ask'][pole_idx]
        if np.isfinite(a) and .01 <= a <= .99:
            if analyst and a + fpc(a) < base - .05: bets.append(dict(kind='pole', i=pole_idx, side=1, c=a, stake=BANK * (base - a - fpc(a)) / (1 - a - fpc(a)) / 4))
            elif not analyst and base > a: bets.append(dict(kind='pole', i=pole_idx, side=1, c=a, stake=BANK * .01))
    tot = sum(z['stake'] for z in bets)
    if analyst and tot > CAP * BANK:
        for z in bets: z['stake'] *= CAP * BANK / tot
    res = []
    for z in bets:
        wins = (z['i'] == win_idx) if z['side'] > 0 else (z['i'] != win_idx); cost, pnl, m = buy(z['stake'], z['c'], float(wins)); z.update(cost=cost, pnl=pnl, n=m)
        if m: res.append(z)
    return res


def main():
    pr = pickle.loads((REV / 'round2' / 'form' / 'preds.pkl').read_bytes()); D = pr['D']
    Dq = D; Dg, nfb = grid_rows(D)
    Pq = rolling(Dq); Pg = rolling(Dg)
    chk = max(float(np.abs(Pq[i] - pr['PR']['DF4'][i]).max()) for i in Pq)   # reproduces round2 DF4
    W, K, EV = PC.load_all(); Q = PC.Quotes(K); Wc = {w['code']: w for w in W}
    idx = [i for i, r in enumerate(D) if r['year'] >= 2025 and r['code'] in EV and 'KXF1RACE' in EV[r['code']] and r['code'] != 'ABUD']
    # pole base rates (rolling, all earlier races 2023+)
    recs = []
    for i in idx:
        r = D[i]; w = Wc[r['code']]; mk = market(Q, EV[r['code']]['KXF1RACE'], r['ac'], w['rstart']); mk1 = market(Q, EV[r['code']]['KXF1RACE'], r['ac'], w['T1'])
        win = r['w']; gq = 0; gg = int(np.argmin(Dg[i]['gslot']))
        bq = np.mean([D[h]['w'] == 0 for h in range(i)]); bg = np.mean([D[h]['w'] == int(np.argmin(Dg[h]['gslot'])) for h in range(i)])
        gap = PC.gap12(w)
        recs.append(dict(i=i, code=r['code'], year=r['year'], circuit=r['circuit'], win=win, mk=mk, mk1=mk1, pq=Pq[i], pg=Pg[i], qq=soft(.5 * np.log(mk['pa']) + .5 * np.log(Pq[i])), qg=soft(.5 * np.log(mk['pa']) + .5 * np.log(Pg[i])),
                         pole_q=gq, pole_g=gg, base_q=bq, base_g=bg, gap=gap, street=r['circuit'] in STREETH, ac=r['ac']))
    ll = lambda p, w: -math.log(max(p[w], 1e-4))
    for z in recs:
        z['ll_add'] = ll(z['mk']['pa'], z['win']); z['ll_qg'] = ll(z['qg'], z['win']); z['ll_qq'] = ll(z['qq'], z['win']); z['ll_pg'] = ll(z['pg'], z['win']); z['ll_pq'] = ll(z['pq'], z['win'])
    # researcher gates (previous <=10 of the 46; >=5 needed)
    def gates(key_ll, pole_key):
        gm, gp = [], []
        for k, z in enumerate(recs):
            prev = recs[max(0, k - 10):k]
            gm.append(len(prev) >= 5 and np.mean([p[key_ll] - p['ll_add'] for p in prev]) <= 0)
            gp.append(len(prev) >= 5 and np.mean([float(p['win'] == p[pole_key]) - p['mk']['mid'][p[pole_key]] for p in prev]) >= .05)
        return gm, gp
    GMg, GPg = gates('ll_qg', 'pole_g'); GMq, GPq = gates('ll_qq', 'pole_q')
    V = {}
    def run(name, journalist=True, researcher=True, analyst=True, gapfilter=True):
        out = []
        for k, z in enumerate(recs):
            q = z['qg'] if journalist else z['qq']; pole = z['pole_g'] if journalist else z['pole_q']; base = z['base_g'] if journalist else z['base_q']
            gm = (GMg if journalist else GMq)[k] if researcher else True; gp = (GPg if journalist else GPq)[k] if researcher else True
            gapok = (not gapfilter or (np.isfinite(z['gap']) and z['gap'] >= .15)) and not z['street']
            bets = decide(z, z['mk'], None, q, z['win'], pole, gm, gp, base, analyst, gapok)
            llv = (z['ll_qg'] if journalist else z['ll_qq']) if gm else z['ll_add']
            out.append(dict(code=z['code'], year=z['year'], pnl=sum(b['pnl'] for b in bets), staked=sum(b['cost'] for b in bets), nbets=len(bets), npole=sum(b['kind'] == 'pole' for b in bets),
                            pnl_pole=sum(b['pnl'] for b in bets if b['kind'] == 'pole'), pnl_model=sum(b['pnl'] for b in bets if b['kind'] == 'model'), ll=llv, ll_add=z['ll_add'], gate_model=bool(gm), gate_pole=bool(gp),
                            bets=[(z['ac'][b['i']], b['kind'], b['side'], round(b['c'], 3), b['n'], round(b['pnl'], 2)) for b in bets]))
        V[name] = out
    run('full'); run('no_researcher', researcher=False); run('no_journalist', journalist=False); run('no_analyst', analyst=False)
    run('full_nogap', gapfilter=False)
    nb = []
    for z in recs:
        f = int(np.argmax(z['pg'])); cost, pnl, m = buy(.02 * BANK, z['mk']['ask'][f], float(f == z['win']))
        nb.append(dict(code=z['code'], year=z['year'], pnl=pnl, staked=cost, nbets=int(m > 0), npole=0, pnl_pole=0., pnl_model=pnl, ll=z['ll_pg'], ll_add=z['ll_add'], gate_model=True, gate_pole=False, bets=[(z['ac'][f], 'fav', 1, z['mk']['ask'][f], m, round(pnl, 2))]))
    V['no_boss'] = nb
    res = dict(n_races=len(recs), grid_fallbacks=nfb, df4_reproduction_maxdiff=chk, races=[z['code'] for z in recs], variants={}, full_minus={}, identical={})
    for k, v in V.items():
        x = [o['pnl'] for o in v]; st = sum(o['staked'] for o in v)
        res['variants'][k] = dict(pnl=boot(x), pnl_2025=boot([o['pnl'] for o in v if o['year'] == 2025]), pnl_2026=boot([o['pnl'] for o in v if o['year'] == 2026]), roi=sum(x) / st if st else None, staked=st, nbets=sum(o['nbets'] for o in v),
                                  npole=sum(o['npole'] for o in v), pnl_pole=sum(o['pnl_pole'] for o in v), pnl_model=sum(o['pnl_model'] for o in v), races_model_gate=sum(o['gate_model'] for o in v), races_pole_gate=sum(o['gate_pole'] for o in v),
                                  ll=float(np.mean([o['ll'] for o in v])), ll_vs_add=boot([o['ll'] - o['ll_add'] for o in v]), without_best=float(np.mean(sorted(x)[:-1])))
        if k != 'full':
            res['full_minus'][k] = dict(pnl=boot([a['pnl'] - b['pnl'] for a, b in zip(V['full'], v)]), ll=boot([a['ll'] - b['ll'] for a, b in zip(V['full'], v)]))
            res['identical'][k] = all(a['bets'] == b['bets'] for a, b in zip(V['full'], v))
    res['ll_models'] = {k: dict(ll=float(np.mean([z[k] for z in recs])), vs_add=boot([z[k] - z['ll_add'] for z in recs])) for k in ('ll_qg', 'll_qq', 'll_pg', 'll_pq', 'll_add')}
    res['per_race'] = {k: [dict((a, b) for a, b in o.items()) for o in v] for k, v in V.items()}
    (R5 / 'b_prerace.json').write_text(json.dumps(res, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else float(o) if isinstance(o, (np.floating, np.integer, np.bool_)) else str(o)), 'utf8')
    print('races', len(recs), 'grid fallbacks', nfb, 'DF4 reproduction max diff', chk)
    for k, v in res['variants'].items(): print(f"{k:14s} pnl {v['pnl']['mean']:+7.2f} [{v['pnl']['lo']:+.2f},{v['pnl']['hi']:+.2f}] roi {v['roi'] if v['roi'] is None else round(v['roi'], 3)} bets {v['nbets']} pole {v['npole']} pnl_pole {v['pnl_pole']:+.1f} model {v['pnl_model']:+.1f} gateM {v['races_model_gate']} gateP {v['races_pole_gate']} LLvsAdd {v['ll_vs_add']['mean']:+.4f} [{v['ll_vs_add']['lo']:+.3f},{v['ll_vs_add']['hi']:+.3f}]")
    for k, v in res['full_minus'].items(): print('full -', k, 'pnl', {a: round(b, 3) if isinstance(b, float) else b for a, b in v['pnl'].items()}, 'll', round(v['ll']['mean'], 4), 'identical', res['identical'][k])
    print(res['ll_models'])


if __name__ == '__main__': main()
