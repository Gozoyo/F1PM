"""Causal T1 features. History is read only through past(w): earlier races with rknown <= T1 (asserted). build(W, rename=None) -> list of row dicts."""
import data as DT, numpy as np
NOQ = 5.


def finish_pct(res):
    n = len(res); cl = [d for d in res if res[d]]; tail = (len(cl) + 1 + n) / 2
    return {d: ((res[d] or tail) - 1) / (n - 1) for d in res}


def ew(entries, i, year, h, prior=.5, pseudo=2., bound=.5):
    """entries [(race index, year, value)]; half-life h races, x bound per season boundary, pseudo results at prior"""
    num = pseudo * prior; den = pseudo
    for j, y, v in entries:
        assert j < i; w = .5 ** ((i - 1 - j) / h) * bound ** (year - y); num += w * v; den += w
    return num / den


def kf_ml(obs, i, year, Q=(.01, .03, .1, .3, 1.), RHO=(.3, .6, .9)):
    """obs {team: [(race index, year, y)]} (centred at 0). Random walk x_t = x_{t-1} + q, season boundary x -> rho x + extra variance; unit obs variance, scale concentrated out. ML over (q, rho) on the past only. -> {team: predicted mean}"""
    best = None
    for q in Q:
        for rho in RHO:
            ll = 0.; s2 = 0.; n = 0; m_ = {}
            for t, z in obs.items():
                m, P, jp, yp = 0., 1., None, None
                for j, y, v in sorted(z):
                    if jp is not None:
                        P += q * (j - jp)
                        if y > yp: m *= rho ** (y - yp); P += 1 - rho ** 2
                    S = P + 1.; e = v - m; s2 += e * e / S; ll -= .5 * np.log(S); n += 1; K = P / S; m += K * e; P *= 1 - K; jp, yp = j, y
                m_[t] = m * (rho ** (year - yp) if jp is not None and year > yp else 1.)
            if n < 20: return {}
            l = ll - n / 2 * np.log(s2 / n)
            if best is None or l > best[0]: best = (l, m_, q, rho)
    return best[1]


def build(W, rename=None):
    """rename = (driver map, team map): identity test. Rows are sorted in a name-free order (quali position, gap)."""
    fd = (lambda d: rename[0][d]) if rename else (lambda d: d); ft = (lambda t: rename[1][t]) if rename else (lambda t: t); out = []; H = []
    teamf, drvf, teamS, resid, rdc, tq, kfin, kres = {}, {}, {}, {}, {}, {}, {}, {}; kv = []   # histories
    ols = []   # (log grid, gap, finish pct) of past races
    for i, w in enumerate(W):
        for h in H: assert h['rknown'] <= w['T1'], ('LOOK-AHEAD', h['code'], w['code'])
        assert w['qknown'] <= w['T1'] < w['rstart']; yr = w['year']
        Q = {fd(d): v for d, v in w['q'].items()}; team = {fd(d): ft(t) for d, t in w['qteam'].items()}; nums = [d for d in team]; ac = {fd(d): a for d, a in w['qac'].items()}
        pos = {d: Q[d][0] if d in Q else None for d in nums}; mx = max(p for p in pos.values() if p); ms = [d for d in nums if not pos[d]]
        for d in ms: pos[d] = mx + (1 + len(ms)) / 2
        gap = {d: min(Q[d][1], NOQ) if d in Q and np.isfinite(Q[d][1]) else np.nan for d in nums}; mg = np.nanmax(list(gap.values())); gap = {d: mg if np.isnan(v) else v for d, v in gap.items()}
        nums.sort(key=lambda d: (pos[d], gap[d], team[d] if not rename else str(d))); lg = {d: np.log(pos[d]) for d in nums}
        tm = {}; [tm.setdefault(team[d], []).append(d) for d in nums]
        f = {}
        f['lg'] = lg; f['gap'] = gap
        f['cons'] = {d: (sum(teamS.get((team[d], yr), [])) + 2.) / (len(teamS.get((team[d], yr), [])) + 4) for d in nums}
        for h in (2, 4, 8): f[f'EW{h}'] = {d: ew(teamf.get(team[d], []), i, yr, h) for d in nums}
        for h in (4, 8): f[f'DF{h}'] = {d: ew(drvf.get(d, []), i, yr, h) for d in nums}
        for k, ob in (('KF_fin', kfin), ('KF_res', kres)): m = kf_ml(ob, i, yr); f[k] = {d: m.get(team[d], 0.) for d in nums}
        f['RDC'] = {d: ew(rdc.get(team[d], []), i, yr, 4, 0., 2.) for d in nums}
        lr = {fd(d): v for d, v in w['lr'].items()}; L = {d: lr[d][0] * lr[d][1] / (lr[d][1] + 8.) for d in nums if d in lr}; L = {d: np.clip(v, -2.5, 2.5) for d, v in L.items()}
        f['LR_drv'] = {d: L[d] if d in L else np.mean([L[e] for e in tm[team[d]] if e in L] or [0.]) for d in nums}
        f['LR_team'] = {d: np.mean([L[e] for e in tm[team[d]] if e in L] or [0.]) for d in nums}
        f['RCRAFT'] = {d: ew(resid.get(d, []), i, yr, 8, 0., 10.) for d in nums}
        f['TQ'] = {d: sum(tq.get(d, [])) / (len(tq.get(d, [])) + 5) for d in nums}
        fr = {d: f['EW4'][d] - .5 for d in nums}; f['FxFront'] = {d: fr[d] * (pos[d] <= 2) for d in nums}; f['FxLog'] = {d: fr[d] * lg[d] for d in nums}
        pole = nums[0]; s_dom = -(f['EW4'][pole] - np.mean([f['EW4'][d] for d in nums[1:4]])) * 5; s_seas = min(sum(z['year'] == yr for z in H) / 20, 1.2) - .5
        rp = {fd(d): v for d, v in w['res'].items()}; order = [nums.index(d) for d in sorted((d for d in rp if rp[d] and d in nums), key=lambda d: rp[d])[:3]]
        assert len(order) == 3 and rp[nums[order[0]]] == 1, w['code']
        out.append(dict(code=w['code'], year=yr, T1=w['T1'], nums=nums, ac=[ac[d] for d in nums], team=[team[d] for d in nums], slot=[pos[d] for d in nums], gapv=[gap[d] for d in nums], f={k: np.array([v[d] for d in nums], float) for k, v in f.items()},
                        s=dict(TEMP_dom=s_dom, TEMP_seas=s_seas), top3=order, w=order[0], wet=w['wet'], sprint=w['sprint'], circuit=w['circuit'], grid={fd(d): p for d, p in w['grid'].items()}, qbest=w['qbest']))
        # ---- result of this race enters history only now
        fp = finish_pct(rp); rt = {fd(d): ft(t) for d, t in w['rteam'].items()}; per = {}
        for d, v in fp.items():
            if d not in rt: continue
            per.setdefault(rt[d], []).append(v); drvf.setdefault(d, []).append((i, yr, v)); teamS.setdefault((rt[d], yr), []).append(v)
        for t, v in per.items(): teamf.setdefault(t, []).append((i, yr, float(np.mean(v)))); kfin.setdefault(t, []).append((i, yr, float(.5 - np.mean(v)) * 4))
        if len(ols) >= 60:
            A = np.array(ols); X = np.column_stack([np.ones(len(A)), A[:, 0], A[:, 1]]); b = np.linalg.lstsq(X, A[:, 2], rcond=None)[0]; rs = {}
            for d in nums:
                if d in fp: e = b[0] + b[1] * lg[d] + b[2] * gap[d] - fp[d]; resid.setdefault(d, []).append((i, yr, e)); rs.setdefault(rt.get(d, team[d]), []).append(e)
            for t, v in rs.items(): kres.setdefault(t, []).append((i, yr, float(np.mean(v)) * 5))
        ols += [(lg[d], gap[d], fp[d]) for d in nums if d in fp]
        # race pace minus quali pace (% of lap), team mean, field median centred
        qb = {d: 100 * (Q[d][2] / w['qbest'] - 1) for d in nums if d in Q and np.isfinite(Q[d][2])}; rpc = {fd(d): v for d, v in w['rp'].items()}; z = {}
        both = [d for d in rpc if d in qb and rpc[d][1] >= 15 and qb[d] < 7]
        if len(both) >= 10:
            mq = np.median([qb[d] for d in both]); mr = np.median([rpc[d][0] for d in both])
            for d in both: z.setdefault(team[d], []).append((rpc[d][0] - mr) - (min(qb[d], 4.) - mq))
            for t, v in z.items(): rdc.setdefault(t, []).append((i, yr, float(np.clip(np.mean(v), -2, 2))))
        for t, ds in tm.items():
            ds = [d for d in ds if d in qb and qb[d] < 7]
            if len(ds) == 2:
                for a, c in (ds, ds[::-1]): tq.setdefault(a, []).append(float(np.clip(qb[a] - qb[c], -1, 1)))
        H.append(dict(code=w['code'], rknown=w['rknown'], year=yr))
    return out


def test_identity(W, seed=598):
    """random renaming of drivers and teams: every feature of every car must be unchanged"""
    rng = np.random.default_rng(seed); ds = sorted({d for w in W for d in list(w['qteam']) + list(w['rteam']) + list(w['res'])}); ts = sorted({t for w in W for t in list(w['qteam'].values()) + list(w['rteam'].values())})
    md = dict(zip(ds, (int(v) for v in rng.permutation(np.arange(1000, 1000 + len(ds)))))); mt = dict(zip(ts, [f'T{v}' for v in rng.permutation(len(ts))])); A, B = build(W), build(W, (md, mt)); mx = 0.
    for a, b in zip(A, B):
        jx = [b['nums'].index(md[d]) for d in a['nums']]
        for k in a['f']: mx = max(mx, float(np.abs(a['f'][k] - b['f'][k][jx]).max()))
    return mx


def test_truncation(W, every=7):
    """drop all later races and blank the target result: features of race i must not change"""
    import copy
    full = build(W); mx = 0.; n = 0
    for i in range(10, len(W), every):
        Z = copy.deepcopy(W[:i + 1]); rr = list(Z[i]['res']); Z[i]['res'] = {d: k + 1 for k, d in enumerate(reversed([d for d in rr if d in Z[i]['qteam']]))}; Z[i]['rp'] = {}; Z[i]['grid'] = {}
        a = build(Z)[i]; n += 1
        for k in a['f']: mx = max(mx, float(np.abs(a['f'][k] - full[i]['f'][k]).max()))
    return n, mx


if __name__ == '__main__':
    W, _ = DT.load(); print('identity max change', test_identity(W)); print('truncation (n, max change)', test_truncation(W))
