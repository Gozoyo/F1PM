"""Arm B: data-driven in-race win probability (conditional logit + softmax gradient boosting), trained on 2023-25 dry races only (train.py -> models.pkl).
VARIANTS declared before any 2026 scoring:
  B_logit  ridge conditional logit          B_gbm  boosting            B_ens  log-pool of the two (weight from 2023-24 CV)
  B_logit_benter, B_ens_benter  = Benter blends with pa (mkt_add), two weights fitted on the 2026 training races (blend.fit_benter_minutes)
The unblended variants ignore train. The arm's representative is chosen on 2025 validation only (models.pkl['val_best'])."""
import train as T0, features as F, numpy as np, pickle
import xgboost as xgb
from blend import fit_benter_minutes, pool_t
VARIANTS = ['B_logit', 'B_gbm', 'B_ens', 'B_logit_benter', 'B_ens_benter']
Q = F.Q; _m = {}


def model():
    if not _m:
        _m.update(pickle.loads((F.B / 'models.pkl').read_bytes())); b = xgb.Booster(params=dict(nthread=1)); b.load_model(bytearray(_m['gbm_raw'])); _m['gbm'] = b
    return _m


def raw(c):
    """unblended probabilities for any 2026 code or 2023-25 id (in-sample for 2023-25): {'B_logit','B_gbm','B_ens'}"""
    m = model(); R = F.table(c)['R'].astype(float); l = T0.floor(T0.pred_logit(m['logit'], F.logit_X(R))); g = T0.floor(T0.pred_gbm(m['gbm'], F.gbm_X(R))); return dict(B_logit=l, B_gbm=g, B_ens=T0.floor(T0.ens(l, g, m['w'])))


def weights(train, v):
    Z = {q: Q.load(q) for q in train}; return fit_benter_minutes([(np.log(Z[q]['pa']), np.log(raw(q)[v]), Z[q]['w']) for q in train])


def predict(train, test):
    p = raw(test); z = Q.load(test); t = F.table(test); assert (t['G'] == z['G']).all() and list(t['AC']) == list(z['AC']), test; out = dict(p)
    for v in ('B_logit', 'B_ens'): out[v + '_benter'] = T0.floor(pool_t(z['pa'], p[v], weights(train, v)))
    return out
