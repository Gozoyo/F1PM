"""Attribution on 2023-25 only (added after dev.json, changes no choice): overtaking mechanism with the season-global lam (no circuit factor) vs circuit lam, other parameters = F_circ."""
from dev import *
def jg(i):
    e = P.extract(i); th = pickle.loads((P.FC / 'dev_th.pkl').read_bytes()); f = P.fit_all([P.extract(x) for x in P.hist_ids() if x != i], e['year'], th['sig_e']); X = P.H.loadX(i); X['NL'] = P.hist_NL(e['ck'])
    th['dflt_net'] = float(np.mean([f[f'net{c}']['level'] for c in range(3)])); t2 = F.params(f, th, e['ck'], X['NL'], 'F_circ_pass', 'lam'); t2['lam'] = f['pass']['level']
    return i, float(-np.log(np.clip(np.array([mc.simulate(mc.state(X, T, t2), t2)[X['w']] for T in mins(X)[2::5]]), 1e-4, 1)).mean())
if __name__ == '__main__':
    D = json.loads((P.HERE / 'dev.json').read_text())
    with Pool(5) as p: R = dict(p.imap_unordered(jg, P.hist_ids()))
    x = np.array([D['per_race'][i]['F_circ_pass_lam'] - R[i] for i in R]); ix = np.random.default_rng(1).integers(0, len(x), (10000, len(x))); o = dict(mean_ll_lam_global=float(np.mean(list(R.values()))), circ_minus_global=[float(x.mean())] + [float(q) for q in np.quantile(x[ix].mean(1), [.025, .975])], per_race=R)
    print({k: v for k, v in o.items() if k != 'per_race'}); (P.HERE / 'dev_glob.json').write_text(json.dumps(o, indent=1))
