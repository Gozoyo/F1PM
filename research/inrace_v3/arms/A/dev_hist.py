"""development on 2023-25 only: winner log loss and pairwise order log loss of the MC (leave-one-year-out structural fit)"""
import mc_a as A, numpy as np, sys, json, time
from multiprocessing import Pool
M = A.M
def final_rank(X):
    lb = A.laps_by(X); last = {d: max([n for n, e in lb[d]], default=0) for d in X['DN']}; e = {d: X['_le'].get((d, last[d]), 9e18) for d in X['DN']}
    return np.argsort(np.argsort([-last[d] * 1e6 + (e[d] - X['T0']) if last[d] else 0 for d in X['DN']]))
def job(a):
    i, th, cfg, step, N = a; X = A.hist_X(i); G = M.minutes(X) if any(r['m'].startswith('CHEQ') for r in X['rc']) else np.arange(np.ceil(X['T0'] / 60) * 60, max(X['_ld'].values()) if A.laps_by(X) else 0, 60)
    fr = final_rank(X); fr[X['w']] = -1; out = {k: [] for k in cfg}
    for T in G[2::step]:
        S = {}
        for k, (eng, mi, hyp) in cfg.items():
            h = dict(A.HYP, **hyp); key = (mi, h['tw'], h['hl'])
            if key not in S: S[key] = A.state(X, T, th, mi, h)
            s = S[key]; p, o = A.sim_a(s, th, N) if eng == 'a' else A.sim_b(s, th, h, N); rk = np.argsort(o, 1)
            top = [j for j in np.argsort(np.where(s['run'], s['pos'], 99))[:6] if s['run'][j]]; pl = []
            for x in range(len(top)):
                for y in range(x + 1, len(top)): q = np.clip((rk[:, top[x]] < rk[:, top[y]]).mean(), .005, .995); pl.append(-np.log(q if fr[top[x]] < fr[top[y]] else 1 - q))
            lead = int(np.argmin(np.where(s['run'], s['pos'], 99))); out[k].append((s['lap'] / X['NL'], -np.log(max(p[X['w']], 1e-4)), np.mean(pl) if pl else np.nan, p[lead], lead == X['w'], s['stat'] != 'GREEN'))
    return i, {k: np.array(v, float) for k, v in out.items()}
def run(cfg, step=6, N=1000, procs=5, ids=None):
    ids = ids or A.hist_ids(); st = {i: A.race_stats(A.hist_X(i)) for i in A.hist_ids()}; th = {y: A.fit([], [s for i, s in st.items() if not i.startswith(y)]) for y in ('2023', '2024', '2025')}
    with Pool(procs) as p: R = dict(p.imap_unordered(job, [(i, th[i[:4]], cfg, step, N) for i in ids]))
    res = {}
    for k in cfg:
        Z = [R[i][k] for i in ids]; res[k] = dict(ll=np.mean([z[:, 1].mean() for z in Z]), pl=np.mean([np.nanmean(z[:, 2]) for z in Z]), se=np.std([z[:, 1].mean() for z in Z]) / len(Z) ** .5)
        for n, (a, b) in dict(ph0=(0, .25), ph1=(.25, .75), ph2=(.75, 2)).items(): res[k][n] = np.nanmean([z[(z[:, 0] >= a) & (z[:, 0] < b), 1].mean() if ((z[:, 0] >= a) & (z[:, 0] < b)).any() else np.nan for z in Z])
        z = np.vstack(Z); res[k]['leadp'] = z[:, 3].mean(); res[k]['leadw'] = z[:, 4].mean(); n = z[:, 5] > 0; res[k]['neu'] = z[n, 1].mean()
        res[k]['y'] = [round(float(np.mean([R[i][k][:, 1].mean() for i in ids if i.startswith(y)])), 3) for y in ('2023', '2024', '2025')]; print(f"{k:22s}", {a: round(float(b), 4) if a != 'y' else b for a, b in res[k].items()}, flush=True)
    return R, res, ids
if __name__ == '__main__':
    t = time.time(); R, res, ids = run(eval(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
    print(time.time() - t)
    print('END')
