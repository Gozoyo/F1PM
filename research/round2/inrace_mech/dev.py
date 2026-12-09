"""2023-25 development, leave-one-year-out: statistics, parameter fits, grid of constants. Writes dev.json, params_loyo.json, chosen.json. No 2026 data."""
import mc_m as S, numpy as np, json, pickle, sys, time
from multiprocessing import Pool
A, M = S.A, S.M; PROCS = 10
HY = dict(A.HYP, **json.loads((A.A / 'hyp.json').read_text()))
Z0 = S.SW0; CFG = {'A3': Z0}
for e in (.5, 1.):
    for u in (0, 1): CFG[f'M1_eta{e}_sup{u}'] = dict(Z0, M1=e, sup=u)
for g in (.5, 1.):
    for t in (0, 1): CFG[f'M2_g{g}_trk{t}'] = dict(Z0, M2=g, trk=t)
CFG.update(M3_cov=dict(Z0, cov=1), M3_ol=dict(Z0, ol=1), M3_both=dict(Z0, cov=1, ol=1))


def stat_job(i): X = A.hist_X(i); return i, S.mech_stats(X, X['meta']['ck'], X['meta']['year'])


def job(a):
    i, th, mp, cfg, step, N = a; X = A.hist_X(i); ck = X['meta']['ck']; G = M.minutes(X) if any(r['m'].startswith('CHEQ') for r in X['rc']) else np.arange(np.ceil(X['T0'] / 60) * 60, max(X['_ld'].values()) if A.laps_by(X) else 0, 60)
    fr = fin(X); fr[X['w']] = -1; out = {k: [] for k in cfg}
    for n, T in enumerate(G[2::step]):
        s = S.state(X, T, th, HY)
        if n % 10 == 0:
            Y = M.truncate(X, T); z = S.state(Y, T, th, HY)
            for q in s: assert same(s[q], z[q]), ('LOOK-AHEAD', i, n, q)
        for k, sw in cfg.items():
            p, o = S.sim(s, th, HY, mp, sw, N, ck); rk = np.argsort(o, 1); top = [j for j in np.argsort(np.where(s['run'], s['pos'], 99))[:6] if s['run'][j]]; pl = []
            for x in range(len(top)):
                for y in range(x + 1, len(top)): q = np.clip((rk[:, top[x]] < rk[:, top[y]]).mean(), .005, .995); pl.append(-np.log(q if fr[top[x]] < fr[top[y]] else 1 - q))
            out[k].append((s['lap'] / X['NL'], -np.log(max(p[X['w']], 1e-4)), np.mean(pl) if pl else np.nan, s['cat'], s['stat'] != 'GREEN', s['since']))
    return i, {k: np.array(v, float) for k, v in out.items()}


def same(a, b): return a == b if isinstance(a, (str, int, bool, float)) and not isinstance(a, float) else np.allclose(a, b, equal_nan=True, atol=1e-7)


def fin(X):
    lb = A.laps_by(X); last = {d: max([n for n, e in lb[d]], default=0) for d in X['DN']}; e = {d: X['_le'].get((d, last[d]), 9e18) for d in X['DN']}
    return np.argsort(np.argsort([-last[d] * 1e6 + (e[d] - X['T0']) if last[d] else 0 for d in X['DN']]))


def boot(x, seed=598):
    x = np.asarray(x, float); m = x[np.random.default_rng(seed).integers(0, len(x), (10000, len(x)))].mean(1); return dict(mean=float(x.mean()), lo=float(np.quantile(m, .025)), hi=float(np.quantile(m, .975)), n=len(x), wins=int((x < 0).sum()))


if __name__ == '__main__':
    t0 = time.time(); ids = A.hist_ids()
    with Pool(PROCS) as p: MS = dict(p.map(stat_job, ids, chunksize=2))
    RS = {i: A.race_stats(A.hist_X(i)) for i in ids}; yr = lambda i: i[:4]; TH, MP = {}, {}
    for y in ('2023', '2024', '2025'): tr = [i for i in ids if yr(i) != y]; TH[y] = A.fit([], [RS[i] for i in tr]); MP[y] = S.fit([MS[i] for i in tr], RS, TH[y])
    th_all = A.fit([], [RS[i] for i in ids]); full = S.fit([MS[i] for i in ids], RS, th_all); pickle.dump(full, open(A.A / 'params_full.pkl', 'wb'))
    js = lambda m: {k: (v.round(3).tolist() if hasattr(v, 'round') and not isinstance(v, float) else v) for k, v in m.items() if k not in ('pq',)}
    (A.A / 'params_loyo.json').write_text(json.dumps(dict({y: js(MP[y]) for y in MP}, full=js(full)), indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))
    f = full; print('races', len(ids), 'cats laps', {k: round(v, 1) for k, v in f['n_laps_cat'].items()})
    for c, n in enumerate(S.CATS): print('mult', n, 'lap1 SC/VSC/RED', f['mult'][c, 0].round(2), 'lap2', f['mult'][c, 1].round(2))
    print('pass', f['n_pass'], f['pass_rate'], 'coef [1, dpace, in1 on, in1 off, yellow]', f['pb'].round(3), 'tau', f['tau'], f['tau_ll']); print('track', {k: round(float(v), 2) for k, v in f['track'].items()}); print('cover', f['cb'].round(3), f['n_cover'], 'outlap', f['ol'], f['ol_n'], 'pit sd', f['pit_sd'], flush=True)
    with Pool(PROCS) as p: R = dict(p.imap_unordered(job, [(i, TH[yr(i)], MP[yr(i)], CFG, 6, 1000) for i in ids]))
    pickle.dump(R, open(A.A / 'dev_raw.pkl', 'wb')); res = {}; L = {k: np.array([R[i][k][:, 1].mean() for i in ids]) for k in CFG}; PLL = {k: np.array([np.nanmean(R[i][k][:, 2]) for i in ids]) for k in CFG}
    for k in CFG:
        z = np.vstack([R[i][k] for i in ids]); z0 = np.vstack([R[i]['A3'] for i in ids]); al = (z[:, 4] == 0) & (z[:, 3] > 0)
        res[k] = dict(ll=float(L[k].mean()), pl=float(PLL[k].mean()), d=boot(L[k] - L['A3']), dpl=boot(PLL[k] - PLL['A3']), alert_ll=float(z[al, 1].mean()), alert_d=float((z[al, 1] - z0[al, 1]).mean()), n_alert=int(al.sum()), by_year={y: float(np.mean([L[k][j] - L['A3'][j] for j, i in enumerate(ids) if yr(i) == y])) for y in ('2023', '2024', '2025')})
        print(f'{k:16s} ll {res[k]["ll"]:.4f} pl {res[k]["pl"]:.4f} d {res[k]["d"]["mean"]:+.4f} [{res[k]["d"]["lo"]:+.4f},{res[k]["d"]["hi"]:+.4f}] dpl {res[k]["dpl"]["mean"]:+.4f} [{res[k]["dpl"]["lo"]:+.4f},{res[k]["dpl"]["hi"]:+.4f}] alert {res[k]["alert_d"]:+.4f} n{res[k]["n_alert"]}', flush=True)
    ch = {}
    for m in ('M1', 'M2', 'M3'): ch[m] = min((k for k in CFG if k.startswith(m)), key=lambda k: res[k]['ll'])
    sw = {m: CFG[ch[m]] for m in ch}; mg = lambda ms: {k: next((sw[m][k] for m in ms if sw[m][k]), 0) for k in Z0}; sel = [m for m in ch if res[ch[m]]['ll'] < res['A3']['ll']]
    final = dict(A3=Z0, M1=sw['M1'], M2=sw['M2'], M3=sw['M3'], M123=mg(['M1', 'M2', 'M3']), MSEL=mg(sel)); (A.A / 'chosen.json').write_text(json.dumps(dict(choice=ch, selected=sel, switches=final), indent=1)); (A.A / 'dev.json').write_text(json.dumps(res, indent=1)); print(ch, sel, final, 'sec', round(time.time() - t0))
