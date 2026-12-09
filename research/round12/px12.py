"""Round 12: phase experts = 'each model is responsible for the period it is best at', learned ONLINE and causally.
For test race t of a season and phase p (0-25 / 25-75 / 75-100 % of laps):
  w_e(t, p) ∝ prior_e * exp(-eta * sum_{earlier test races r < t} mean log loss of expert e on race r, phase p)
  P_PX = sum_e w_e P_e   (linear opinion pool = tempered Bayesian model averaging; eta = 5 declared, 2 and 20 as sensitivity)
Experts: raw market (M), calibrated de-vig (RC0), four-way fusion (S_ph), race survival (R), Monte Carlo (MC).
Prior (declared): RC0 .4, M .2, S_ph .2, R .1, MC .1. The first test race of a season uses the prior only.
Also: price-change-rate ablation with the ridge strength held fixed (removes the confound of a different CV choice)."""
from r12 import *
import in12 as I
Z = load_pkl(CACHE / 'in12.pkl'); ROWS = Z['ROWS']; SEASONS = Z['SEASONS']; W = Z['W']; COEF = Z['COEF']
EX = ['P_M', 'P_RC0', 'P_S_ph', 'P_R', 'P_MC']; PRIOR = np.array([.2, .4, .2, .1, .1]); ETAS = [2., 5., 20.]; ETA = 5.


def bl(q, y): q = min(max(q, 1e-6), 1 - 1e-6); return -(y * math.log(q) + (1 - y) * math.log(1 - q))


def race_phase_loss(c):
    out = np.full((3, len(EX)), np.nan)
    for p in range(3):
        R = [o for o in ROWS[c] if o['ph'] == p]
        if R: out[p] = [np.mean([bl(o[e], o['y']) for o in R]) for e in EX]
    return out


def main():
    WT = {}
    for s, races in SEASONS.items():
        tests = races[W:]; LS = {c: race_phase_loss(c) for c in tests}
        for t, c in enumerate(tests):
            for eta in ETAS:
                cum = np.zeros((3, len(EX)))
                for r in tests[:t]: cum += np.nan_to_num(LS[r])
                w = PRIOR[None, :] * np.exp(-eta * (cum - cum.min(1, keepdims=True))); w /= w.sum(1, keepdims=True)
                if eta == ETA: WT[c] = w
                for o in ROWS[c]: o[f'P_PX{int(eta)}'] = float(np.clip(w[o['ph']] @ np.array([o[e] for e in EX]), 1e-6, 1 - 1e-6))
            o0 = ROWS[c]
        print(s, 'final weights (rows = phases, cols =', EX, ')\n', np.round(WT[tests[-1]], 3), flush=True)
    # ---- rate ablation with lambda held fixed at the value S_ph chose for that race (and at fixed .1 / 1)
    for s, races in SEASONS.items():
        for t in range(W, len(races)):
            c = races[t]; tr = races[:t]; TR = [o for z in tr for o in ROWS[z]]
            for tag, lam in (('same', COEF[c]['S_ph']['lam']), ('l01', .1), ('l1', 1.)):
                for k in ('S_ph', 'S_ph_rate'):
                    b = I.fit_stack(TR, k, lam)
                    for o in ROWS[c]: o[f'R_{k}_{tag}'] = I.pred_stack(b, o, k)
        print('rate ablation fits done', s, flush=True)
    Z['ROWS'] = ROWS; Z['PX_W'] = WT; Z['EX'] = EX
    (CACHE / 'in12x.pkl').write_bytes(pickle.dumps(Z)); print('DONE')


if __name__ == '__main__': main()
