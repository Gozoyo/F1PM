"""Part C in-race: state-only models (LPM, logistic, XGBoost) on arm B designs; trained on dry 2023-25 + earlier 2026 races. Writes cache/fc_state.pkl."""
from r8 import *
import time
import inrace_data as ID
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
F = ID.F; DATA = ID.build(); HIST = ID.hist(); RACES = ID.RACES


def rows(R, w):
    XL = F.logit_X(R); XG = F.gbm_X(R); T, J = R.shape[:2]; y = np.zeros((T, J)); y[:, w] = 1
    return XL.reshape(T * J, -1), XG.reshape(T * J, -1), y.ravel()


HROWS = [rows(h['R'].astype(float), h['w']) for h in HIST]
RROWS = {c: rows(DATA[c]['R'], DATA[c]['w']) for c in RACES}


def norm(q, T, J): q = np.maximum(q.reshape(T, J), 1e-4); return q / q.sum(1, keepdims=True)


def main():
    FC = {}; INFO = {}
    for i, c in enumerate(RACES):
        t0 = time.time(); tr = HROWS + [RROWS[r] for r in RACES[:i]]
        XL = np.vstack([a for a, _, _ in tr]); XG = np.vstack([b for _, b, _ in tr]); Y = np.concatenate([y for _, _, y in tr])
        XL = np.nan_to_num(XL); sc = StandardScaler().fit(XL); Z = sc.transform(XL)
        xl, xg, _ = RROWS[c]; T, J = DATA[c]['pa'].shape; zt = sc.transform(np.nan_to_num(xl))
        A = np.column_stack([np.ones(len(Z)), Z]); beta = np.linalg.lstsq(A, Y, rcond=None)[0]
        q_lpm = norm(np.column_stack([np.ones(len(zt)), zt]) @ beta, T, J)
        lr = LogisticRegression(C=1., max_iter=3000).fit(Z, Y); q_lr = norm(lr.predict_proba(zt)[:, 1], T, J)
        bst = xgb.XGBClassifier(n_estimators=300, max_depth=3, learning_rate=.05, subsample=.8, random_state=SEED, n_jobs=4, tree_method='hist').fit(XG, Y)
        q_xgb = norm(bst.predict_proba(xg)[:, 1], T, J)
        FC[c] = dict(state_LPM=q_lpm, state_logit=q_lr, state_XGB=q_xgb); INFO[c] = dict(n_train_rows=int(len(Y)), n_train_races=len(tr), lpm_clipped_share=float((np.column_stack([np.ones(len(zt)), zt]) @ beta < 1e-4).mean()))
        print(c, f'{time.time() - t0:.0f}s', INFO[c], flush=True)
    (CACHE / 'fc_state.pkl').write_bytes(pickle.dumps(dict(FC=FC, INFO=INFO)))


if __name__ == '__main__': main()
