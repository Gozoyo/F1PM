"""Pre-race: does model + market beat the random forest? Pools of RF / DF4 / Kalshi on the 46 Kalshi races (predictions read-only from round 8)."""
from r10 import *
from scipy.optimize import minimize
pr = load_pkl(REV / 'round2' / 'form' / 'preds.pkl'); D = pr['D']
PP = load_pkl(REV / 'round8' / 'cache' / 'prerace_preds.pkl')['P']
PRE = load_pkl(REV / 'round6' / 'backtest' / 'prerace.pkl')['recs']; I46 = sorted(z['i'] for z in PRE)
def norm(v): v = np.maximum(np.asarray(v, float), 1e-6); return v / v.sum()
def geo(ps, ws): l = sum(w * np.log(norm(p)) for p, w in zip(ps, ws)); e = np.exp(l - l.max()); return e / e.sum()
def ll(p, i): return -math.log(max(norm(p)[D[i]['w']], 1e-4))
def stack_w(prev, names):
    """rolling log-linear stacking weights (sum free, >=0) fitted on earlier Kalshi races only"""
    if len(prev) < 8: return np.ones(len(names)) / len(names)
    def obj(w): w = np.abs(w); return np.mean([ll(geo([PP[i][n] for n in names], w), i) for i in prev])
    return np.abs(minimize(obj, np.ones(len(names)) / len(names), method='Nelder-Mead').x)
MOD = {}
for k, i in enumerate(I46):
    p = PP[i]; prev = I46[:k]
    MOD.setdefault('Kalshi', []).append(ll(p['kalshi_add'], i)); MOD.setdefault('RF', []).append(ll(p['RF_4f'], i)); MOD.setdefault('DF4', []).append(ll(p['DF4'], i))
    MOD.setdefault('pool DF4+K', []).append(ll(geo([p['DF4'], p['kalshi_add']], [.5, .5]), i))
    MOD.setdefault('pool RF+K', []).append(ll(geo([p['RF_4f'], p['kalshi_add']], [.5, .5]), i))
    MOD.setdefault('pool RF+DF4+K', []).append(ll(geo([p['RF_4f'], p['DF4'], p['kalshi_add']], [1 / 3] * 3), i))
    w = stack_w(prev, ['RF_4f', 'DF4', 'kalshi_add']); MOD.setdefault('rolling stack RF/DF4/K', []).append(ll(geo([p['RF_4f'], p['DF4'], p['kalshi_add']], w), i))
res = dict(n=len(I46), ll={k: boot(v) for k, v in MOD.items()}, vs_RF=multi({k: np.array(v) - np.array(MOD['RF']) for k, v in MOD.items() if k != 'RF'}),
           vs_K=multi({k: np.array(v) - np.array(MOD['Kalshi']) for k, v in MOD.items() if k != 'Kalshi'}), last_stack_w=w.tolist())
for k in MOD: print(f'{k:24s} ll {fmtu(res["ll"][k])}', '' if k == 'RF' else f'-RF {fmt(res["vs_RF"][k])} holm {res["vs_RF"][k]["p_holm"]:.2f}', '' if k == 'Kalshi' else f'| -K {fmt(res["vs_K"][k])} holm {res["vs_K"][k]["p_holm"]:.2f}')
print('last stack weights RF, DF4, K', np.round(w, 3))
jdump(res, HERE / 'prerace10.json')
