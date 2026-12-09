"""Development on 2023-25 dry races only (no 2026 labels): chooses the overtaking mechanism (PASS_MODE) and measures whether circuit parameters help. Leave-one-race-out, every 5th minute."""
import method as F, pool as P, mc, numpy as np, json, pickle
from multiprocessing import Pool
Q, M = P.Q, P.M
DV = [('F_global', None), ('F_circ_fixed', None), ('F_circ', None), ('F_circ_pass', 'lam'), ('F_circ_pass', 'thr')]


def mins(X):
    t = [r['t'] for r in X['rc'] if r['m'].startswith('CHEQUERED')]; mx = max(l['n'] for l in X['laps'])
    t = t[0] if t else min(l['s'] + (l['dur'] or 90) for l in X['laps'] if l['n'] == mx); return np.arange(np.ceil(X['T0'] / 60) * 60, np.floor(t / 60) * 60 + 1, 60)


def j(i):
    p = P.FC / f'dev_{i.replace(" ", "_")}.pkl'
    if p.exists(): return i, pickle.loads(p.read_bytes())
    e = P.extract(i); th = pickle.loads((P.FC / 'dev_th.pkl').read_bytes()); f = P.fit_all([P.extract(x) for x in P.hist_ids() if x != i], e['year'], th['sig_e']); X = P.H.loadX(i); X['NL'] = P.hist_NL(e['ck']); out = {}
    th['dflt_net'] = float(np.mean([f[f'net{c}']['level'] for c in range(3)]))
    for v, m in DV:
        t2 = F.params(f, th, e['ck'], X['NL'], v, m); out[v + (f'_{m}' if m else '')] = np.array([mc.simulate(mc.state(X, T, t2), t2)[X['w']] for T in mins(X)[2::5]])
    Q.awrite(p, out); return i, out


if __name__ == '__main__':
    if not (P.FC / 'dev_th.pkl').exists(): th = M.fit([Q.loadX(x) for x in Q.races()]); Q.awrite(P.FC / 'dev_th.pkl', {k: v for k, v in th.items() if k not in ('fp_net', 'neu_detail', 'race_slopes')})
    R = {}
    with Pool(5) as p:
        for i, o in p.imap_unordered(j, P.hist_ids()): R[i] = {k: float(-np.log(np.clip(v, 1e-4, 1)).mean()) for k, v in o.items()}; print(i, {k: round(v, 3) for k, v in R[i].items()}, flush=True)
    K = list(next(iter(R.values()))); m = {k: float(np.mean([r[k] for r in R.values()])) for k in K}; ix = np.random.default_rng(1).integers(0, len(R), (10000, len(R))); d = {}
    for k in K: x = np.array([r[k] - r['F_global'] for r in R.values()]); d[k] = [float(x.mean())] + [float(q) for q in np.quantile(x[ix].mean(1), [.025, .975])]
    print(m, d); (P.HERE / 'dev.json').write_text(json.dumps(dict(PASS_MODE='lam' if m['F_circ_pass_lam'] <= m['F_circ_pass_thr'] else 'thr', mean_ll=m, diff_vs_F_global=d, per_race=R), indent=1))
