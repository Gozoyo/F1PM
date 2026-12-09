"""2026 scoring of the frozen switches (chosen.json). python score.py pre | eval | austin"""
import os
for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[k] = '1'
import sys, json, pickle; from pathlib import Path
import mc_m as S, numpy as np, pandas as pd
import evaluate as E
from multiprocessing import Pool
A, M, Q = S.A, S.M, S.Q; H = A.A; PROCS = 10; N = 2000
HY = dict(A.HYP, **json.loads((H / 'hyp.json').read_text())); CK = lambda c: Q.WK[c]['Race']['ck']
VN = ['A3', 'M1', 'M2', 'M3', 'M123', 'MSEL']
def SWS(): return json.loads((H / 'chosen.json').read_text())['switches']
def floor(p): p = np.maximum(p, 1e-5); return p / p.sum(1, keepdims=True)


def same(a, b): return a == b if isinstance(a, (str, int, bool)) else np.allclose(a, b, equal_nan=True, atol=1e-7)


def flags(X, G, sts):
    """situation flags per minute, causal"""
    o = {k: [] for k in ('neutral', 'alert', 'pit', 'battle', 'calm')}
    for T, s in zip(G, sts):
        n = s['stat'] != 'GREEN'; al = not n and s['since'] <= 180; run = s['run']; top = [j for j in np.argsort(np.where(run, s['pos'], 99))[:6] if run[j]]; dn = {X['DN'][j] for j in top}
        pit = not n and any(T - 180 <= p['entry'] <= T and p['d'] in dn for p in X['pit']); g = s['gap'][top[1]] if len(top) > 1 else 99.; ba = bool(not n and 0 <= g < 1. and not s['fresh'])
        for k, v in (('neutral', n), ('alert', al), ('pit', pit), ('battle', ba), ('calm', not (n or al or pit or ba))): o[k].append(v)
    return {k: np.array(v) for k, v in o.items()}


def first(a):
    """all variants for race c, structural parameters from train (2026, no labels) + 2023-25; mechanism parameters from 2023-25 only"""
    tr, c = a; f = H / 'cache' / f'pred_{c}_{len(tr)}.pkl'
    if f.exists(): return c, pickle.loads(f.read_bytes())
    Q.unlock(c); HS = A.hist_stats(); th = A.fit([A.race_stats(Q.loadX(x)) for x in tr if x != c], HS); mp = pickle.loads((H / 'params_full.pkl').read_bytes()); sw = SWS(); X = Q.loadX(c); P = {v: [] for v in VN}; G = M.minutes(X); sts = []; nchk = 0
    for k, T in enumerate(G):
        s = S.state(X, T, th, HY); sts.append(s)
        if k % 10 == 0:
            z = S.state(M.truncate(X, T), T, th, HY); nchk += 1
            for q in s: assert same(s[q], z[q]), ('LOOK-AHEAD', c, k, q)
        done = {}
        for v in VN:
            key = json.dumps(sw[v], sort_keys=True)
            if key not in done: done[key] = S.sim(s, th, HY, mp, sw[v], N, CK(c))[0]
            P[v].append(done[key])
    o = dict(P={v: np.array(x) for v, x in P.items()}, flags=flags(X, G, sts), nchk=nchk, cat=np.array([s['cat'] for s in sts])); Q.awrite(f, o); return c, o


def Cmod(): return E.load_method(Q.V3 / 'arms' / 'C')


def blend(a):
    v, c, tr, PR, pt = a; m = Cmod(); Z = m.panels(list(tr) + [c]); h = m.select('C1now', Z, PR, list(tr)); return v, c, m.apply('C1now', Z[c], pt, h), h['b'].tolist()


def situ(pr, FL, ev, ref=None):
    o = {}
    for k in ('neutral', 'alert', 'pit', 'battle', 'calm'):
        d, l, r_, n = [], [], [], 0
        for c in ev:
            z = Q.load(c); m = FL[c][k]
            if not m.any(): continue
            a = E.ll(pr[c], z['w'])[m].mean(); b = E.ll(z['pa'] if ref is None else ref[c], z['w'])[m].mean(); l.append(a); r_.append(b); d.append(a - b); n += int(m.sum())
        o[k] = dict(E.rboot(d), ll=float(np.mean(l)), ref=float(np.mean(r_)), minutes=n)
    return o


if __name__ == '__main__':
    mode = sys.argv[1]; ev = Q.races()
    if mode in ('pre', 'eval'):
        assert os.environ.get('INRACE_ALLOW_AUSTIN') != '1'
        with Pool(PROCS) as p: R = dict(p.imap_unordered(first, [([x for x in ev if x != c], c) for c in ev]))
        old = pickle.loads((Q.V3 / 'arms' / 'A' / 'preds.pkl').read_bytes())['A3']; mx = max(float(np.abs(floor(R[c]['P']['A3']) - old[c]).max()) for c in ev); print('A3 reproduction max abs diff', mx, 'truncation checks', sum(R[c]['nchk'] for c in ev), flush=True)
        FL = {c: R[c]['flags'] for c in ev}; PR = {v: {c: floor(R[c]['P'][v]) for c in ev} for v in VN}
        jobs = [(v, c, [x for x in ev if x != c], {q: PR[v][q] for q in ev if q != c}, PR[v][c]) for v in VN for c in ev]
        with Pool(PROCS) as p: BL = p.map(blend, jobs, chunksize=1)
        fits = {}
        for v, c, x, b in BL: PR.setdefault(v + '_C1', {})[c] = x; fits.setdefault(v, {})[c] = b
        oldC = pickle.loads((Q.V3 / 'arms' / 'C' / 'preds.pkl').read_bytes()); PR['C1now_v2(ref)'] = oldC['C1now']
        res = {}; LL = pd.DataFrame({v: [E.ll(PR[v][c], Q.load(c)['w']).mean() for c in ev] for v in PR}, index=ev); LL['mkt_add'] = [E.ll(Q.load(c)['pa'], Q.load(c)['w']).mean() for c in ev]; LL['market'] = [E.ll(Q.load(c)['pm'], Q.load(c)['w']).mean() for c in ev]; LL.to_csv(H / 'per_race_ll.csv')
        for v in PR:
            s = E.score(PR[v]); t, _ = E.trade_test(PR[v]); base = 'A3_C1' if v.endswith('_C1') else 'A3'; o = dict(ll=s['ll'], brier=s['brier'], vs_mkt_add=s['diff_add'], vs_market=s['diff'], wins_add=s['wins_add'], seg={k: s['seg'][k]['vs_add'] for k in s['seg']}, pnl=t['pnl'], n_trades=t['n_trades'], situ_vs_add=situ(PR[v], FL, ev))
            if v in ('A3', 'A3_C1', 'C1now_v2(ref)'): pass
            else: d = LL[v] - LL[base]; o['vs_base'] = dict(E.rboot(d), wins=int((d < 0).sum())); o['situ_vs_base'] = situ(PR[v], FL, ev, PR[base]); o['verdict'] = 'helps' if o['vs_base']['hi'] < 0 else 'hurts' if o['vs_base']['lo'] > 0 else 'neutral'
            res[v] = o; print(f"{v:14s} LL {o['ll']:.4f} vs add {o['vs_mkt_add']['mean']:+.4f} [{o['vs_mkt_add']['lo']:+.3f},{o['vs_mkt_add']['hi']:+.3f}] {o['wins_add']}/18", 'vs base', {k: round(x, 4) for k, x in o.get('vs_base', {}).items()}, o.get('verdict'), 'pnl', {k: round(x, 2) for k, x in o['pnl'].items()}, flush=True)
        flagmin = {k: int(sum(FL[c][k].sum() for c in ev)) for k in FL[ev[0]]}
        (H / 'results.json').write_text(json.dumps(dict(variants=res, mkt_add=float(LL.mkt_add.mean()), market=float(LL.market.mean()), a3_reproduction_maxdiff=mx, flag_minutes=flagmin, truncation_checks=sum(R[c]['nchk'] for c in ev), switches=SWS()), indent=1, default=float)); pickle.dump(dict(PR=PR, FL=FL, fits=fits, cat={c: R[c]['cat'] for c in ev}), open(H / 'preds.pkl', 'wb'))
    if mode == 'austin':
        assert os.environ.get('INRACE_ALLOW_AUSTIN') == '1' and not (H / 'austin.json').exists() and (H / 'results.json').exists()
        D = pickle.loads((H / 'preds.pkl').read_bytes()); c = 'UNIS'; _, o = first((ev, c)); z = Q.load(c); w = z['w']; P = {v: floor(o['P'][v]) for v in VN}
        with Pool(6) as p: BL = p.map(blend, [(v, c, ev, {q: D['PR'][v][q] for q in ev}, P[v]) for v in VN])
        for v, _, x, b in BL: P[v + '_C1'] = x
        P['mkt_add'] = z['pa']; P['market'] = z['pm']; out = {}
        for v, x in P.items():
            l = E.ll(x, w); out[v] = dict(ll=float(l.mean()), vs_add=float((l - E.ll(z['pa'], w)).mean()), brier=float(E.brier(x, w).mean()), phase={k: float(l[z['phase'] == k].mean()) for k in range(3)}, situ={k: float(l[m].mean()) if m.any() else None for k, m in o['flags'].items()}); print(v, {k: (round(q, 3) if isinstance(q, float) else q) for k, q in out[v].items() if k != 'situ'})
        (H / 'austin.json').write_text(json.dumps(dict(opened='once', n_minutes=len(z['G']), flag_minutes={k: int(m.sum()) for k, m in o['flags'].items()}, variants=out), indent=1)); pickle.dump(dict(P=P, flags=o['flags']), open(H / 'austin_preds.pkl', 'wb'))
