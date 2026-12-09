"""ARM F: track-specific in-race parameters with partial pooling inside the v2 Monte Carlo (mc.py, N=2000).
Declared before scoring (6 variants, all reported):
 F_global       v2 nuisance fit on 2026 training races; pit loss, hazards, wear prior, start noise, DNF = 2026 level of the pooled 2023-26 model (no circuit effect)
 F_circ_fixed   F_global + circuit-specific green / neutral pit loss and SC/VSC/RED hazards
 F_circ         F_circ_fixed + circuit-specific wear prior, start noise, DNF
 F_circ_pass    F_circ + circuit-specific overtaking (mode fixed on 2023-25 races only, see dev.json: PASS_MODE)
 F_circ_bl, F_circ_pass_bl   Benter blends of F_circ and F_circ_pass with mkt_add (pa), weights LORO by blend.fit_benter_minutes
First stage for training race q: parameters from all other races (incl. the test race unless UNIS), as v2_single_loro."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
import pool as P, mc, numpy as np, hashlib, pickle, math, json
from blend import fit_benter_minutes, pool_t
Q, M = P.Q, P.M
VARIANTS = ['F_global', 'F_circ_fixed', 'F_circ', 'F_circ_pass', 'F_circ_bl', 'F_circ_pass_bl']; BASE = VARIANTS[:4]
_d = P.HERE / 'dev.json'; PASS_MODE = json.loads(_d.read_text())['PASS_MODE'] if _d.exists() else 'lam'


def key(train, c): return c + '_' + hashlib.md5('+'.join(sorted(x for x in train if x != c)).encode()).hexdigest()[:10]


def params(f, th, ck, NL, variant, mode=None):
    """th: v2 nuisance parameters; f: pool.fit_all result (season level already inside f[...]['level'])"""
    mode = mode or PASS_MODE; A = variant != 'F_global'; B = variant in ('F_circ', 'F_circ_pass'); k = lambda on: ck if on else None; o = dict(th)
    o['pit_green'] = P.nn_pred(f['pit'], k(A))[0]; o['pit_neu'] = float(np.clip(P.nn_pred(f['neu'], k(A))[0], 0, o['pit_green']))
    for s, n in (('SC', 'h_sc'), ('VSC', 'h_vsc'), ('RED', 'h_red')): o[n] = f[s]['level'] * f[s]['r'].get(k(A), 1.)
    z = [P.nn_pred(f[f'net{c}'], k(B)) for c in range(3)]; o['net0'] = [a for a, _ in z]; o['net0_var'] = [v for _, v in z]
    o['sd_start'] = math.exp(P.nn_pred(f['start'], k(B))[0]); o['h_dnf'] = -math.log(1 - P.bb_pred(f['dnf'], k(B))) / NL
    if variant == 'F_circ_pass':
        r = f['pass']['r'].get(ck, 1.)
        if mode == 'lam': o['lam'] = f['pass']['level'] * r
        else: o['thr'] = M.PASS / r
    return o


def fitted(train, c):
    """(v2 nuisance th, pooled model) from training races without c"""
    tr = sorted(x for x in train if x != c); p = P.FC / f'th_{key(train, c)}.pkl'
    if p.exists(): return pickle.loads(p.read_bytes())
    th = M.fit([Q.loadX(x) for x in tr]); th = {k: v for k, v in th.items() if k not in ('fp_net', 'neu_detail', 'race_slopes')}
    f = P.fit_all([P.extract(i) for i in P.hist_ids() + tr], 2026, th['sig_e']); Q.awrite(p, (th, f)); return th, f


def first(train, c):
    """{variant: P(minutes, drivers)}; parameters from train without c, no labels. Built-in truncation test every 10th minute."""
    Q.unlock(c); p = P.FC / f'F_{PASS_MODE}_{key(train, c)}.pkl'
    if p.exists(): return pickle.loads(p.read_bytes())
    th, f = fitted(train, c); X = Q.loadX(c); ck = Q.WK[c]['Race']['ck']; out = {v: [] for v in BASE}; TH = {v: params(f, th, ck, X['NL'], v) for v in BASE}
    for k, T in enumerate(M.minutes(X)):
        Xt = M.truncate(X, T) if k % 10 == 0 else None
        for v in BASE:
            s = mc.state(X, T, TH[v])
            if Xt is not None:
                Y = mc.state(Xt, T, TH[v])
                for q in s: assert (s[q] == Y[q] if isinstance(s[q], str) else np.allclose(s[q], Y[q], equal_nan=True)), ('LOOK-AHEAD', c, v, q)
            out[v].append(mc.simulate(s, TH[v]))
    out = {v: np.array(x) for v, x in out.items()}; Q.awrite(p, out); return out


def floor(p): p = np.maximum(p, 1e-5); return p / p.sum(1, keepdims=True)


def predict(train, test):
    full = sorted(set(train) | ({test} if test != 'UNIS' else set())); Z = {q: Q.load(q) for q in train}; pv = {q: first(full, q) for q in train}; z = Q.load(test); out = dict(first(train, test))
    for v, n in (('F_circ', 'F_circ_bl'), ('F_circ_pass', 'F_circ_pass_bl')):
        b = fit_benter_minutes([(np.log(Z[q]['pa']), np.log(pv[q][v]), Z[q]['w']) for q in train]); out[n] = pool_t(z['pa'], out[v], b)
    return {v: floor(out[v]) for v in VARIANTS}
