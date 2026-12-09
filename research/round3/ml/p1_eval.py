"""Part 1 scoring from p1_preds.pkl -> p1_results.json, p1_rolling.csv, p1_kalshi.csv, p1_calib.csv"""
from mlcommon import *
import pandas as pd, pl as P, p1_features as PF
Z = pickle.loads((ML / 'p1_preds.pkl').read_bytes()); PR, U, rows, idx, i26, MK, INFO, pick = Z['PR'], Z['U'], Z['rows'], Z['idx'], Z['i26'], Z['MK'], Z['INFO'], Z['pick']
NEW = ['XGB', 'XGB_odds', 'XGB_nopen', 'HGB', 'HGB_odds', 'RF', 'RF_odds', 'RK_pair', 'RK_ndcg', 'PL_gbm', 'PL_gbm_only']
ROLL = ['B0', 'DF4'] + NEW + ['NESTED']; MRV = ['MR26', 'MRpre']
wl = lambda v, i: -np.log(max(PR[v][i][rows[i]['w']], 1e-12)); t3 = lambda v, i: P.top3_ll(U[v][i], rows[i]['top3'])
LL = pd.DataFrame({v: [wl(v, i) for i in idx] for v in ROLL}, index=idx); T3 = pd.DataFrame({v: [t3(v, i) for i in idx] for v in ROLL}, index=idx); yr = np.array([rows[i]['year'] for i in idx])
gp = np.array([rows[i]['gp2'] for i in idx])


def roll_table():
    out = []
    for v in ROLL:
        a, b = boot(LL[v] - LL['B0']), boot(LL[v] - LL['DF4']); t = T3[v] - T3['B0']
        out.append(dict(variant=v, LL=LL[v].mean(), vsB0=a['mean'], vsB0_lo=a['lo'], vsB0_hi=a['hi'], vsB0_wins=a['wins'], vsDF4=b['mean'], vsDF4_lo=b['lo'], vsDF4_hi=b['hi'], vsDF4_wins=b['wins'],
                        verdict_vsB0=verdict(a), verdict_vsDF4=verdict(b), top3_vsB0=t.mean(), top3_se=t.std(ddof=1) / len(t) ** .5, **{f'vsDF4_{y}': (LL[v] - LL['DF4'])[yr == y].mean() for y in (2023, 2024, 2025, 2026)},
                        smallgap_vsB0=(LL[v] - LL['B0'])[gp < .15].mean(), biggap_vsB0=(LL[v] - LL['B0'])[gp >= .15].mean(), smallgap_LL=LL[v][gp < .15].mean()))
    return pd.DataFrame(out)


def maxt(base='DF4'):
    vs = NEW; Dm = np.column_stack([(LL[base] - LL[v]).values for v in vs]); n = len(Dm); m = Dm.mean(0); sd = Dm.std(0, ddof=1) / n ** .5
    ix = np.random.default_rng(SEED).integers(0, n, (B, n)); bt = (Dm[ix].mean(1) - m) / sd; return dict(p=float((bt.max(1) >= (m / sd).max()).mean()), best=vs[int(np.argmax(m / sd))], t=float((m / sd).max()))


def kalshi():
    codes = [rows[i]['code'] for i in i26]; SETS = dict(all22=codes, first11=codes[:11], second11=codes[11:], r6plus=codes[5:], post_austin=POST, gap_lt015=[rows[i]['code'] for i in i26 if rows[i]['gp2'] < .15], gap_ge015=[rows[i]['code'] for i in i26 if rows[i]['gp2'] >= .15])
    rec = []
    for i in i26:
        r = rows[i]; w = r['w']; pa = MK[i]['pa']
        for v in ROLL + MRV:
            p = PR[v][i]; pool = P.soft(.5 * np.log(pa) + .5 * np.log(p)); rec.append(dict(race=r['code'], variant=v, model=-np.log(p[w]), mkt_add=-np.log(pa[w]), pool=-np.log(pool[w]), p_model=p[w], p_add=pa[w]))
    R = pd.DataFrame(rec); out = []
    for v in ROLL + MRV:
        for s, cs in SETS.items():
            z = R[(R.variant == v) & R.race.isin(cs)]; a, b = boot(z.model - z.mkt_add), boot(z.pool - z.mkt_add)
            out.append(dict(variant=v, set=s, n=len(z), LL=z.model.mean(), mkt_add=z.mkt_add.mean(), vs_add=a['mean'], lo=a['lo'], hi=a['hi'], wins=a['wins'], verdict=verdict(a), pool_vs_add=b['mean'], pool_lo=b['lo'], pool_hi=b['hi'], pool_wins=b['wins'], pool_verdict=verdict(b)))
    return R, pd.DataFrame(out), SETS


def sbin(s): s = int(round(s)); return 'P1' if s == 1 else 'P2' if s == 2 else 'P3' if s == 3 else 'P4-6' if s <= 6 else 'P7+'


def calib():
    out = []
    for nm, I in (('2026', i26), ('rolling82', idx)):
        for b in ('P1', 'P2', 'P3', 'P4-6', 'P7+'):
            o = dict(set=nm, slot=b, races=len(I), wins=int(sum(sbin(rows[i]['slot'][rows[i]['w']]) == b for i in I)))
            for v in ROLL + (MRV + ['mkt_add'] if nm == '2026' else []):
                o[v] = float(np.mean([sum((MK[i]['pa'] if v == 'mkt_add' else PR[v][i])[k] for k in range(len(rows[i]['ac'])) if sbin(rows[i]['slot'][k]) == b) for i in I]))
            o['actual'] = o['wins'] / len(I); out.append(o)
    return pd.DataFrame(out)


def importance():
    sh = np.mean([INFO[i]['shap'] for i in i26], 0); g = INFO[idx[-1]]['gain']; gain = {PF.FEATS[int(k[1:])]: v for k, v in g.items()}
    return dict(mean_abs_shap_2026=dict(zip(PF.FEATS, sh.tolist())), gain_last_fit=gain, shap_winner_mean_2026=dict(zip(PF.FEATS, np.mean([INFO[i]['shap_w'] for i in i26], 0).tolist())))


def configs():
    o = {}
    for v in ('XGB', 'HGB', 'RF', 'RK_pair', 'RK_ndcg', 'MR26'):
        o[v] = pd.Series([str(INFO[i][v]) for i in INFO if v in INFO[i]]).value_counts().to_dict()
    o['MRpre_ab'] = {rows[i]['code']: INFO[i]['MRpre'] for i in i26 if 'MRpre' in INFO[i]}; o['nested_picks'] = pd.Series(pick).value_counts().to_dict(); o['nested_picks_2026'] = {rows[i]['code']: pick[i] for i in i26}
    return o


if __name__ == '__main__':
    pd.set_option('display.width', 250, 'display.max_columns', 40, 'display.max_rows', 300)
    T = roll_table(); T.to_csv(ML / 'p1_rolling.csv', index=False); mt = maxt(); R, K, SETS = kalshi(); K.to_csv(ML / 'p1_kalshi.csv', index=False); R.to_csv(ML / 'p1_per_race_2026.csv', index=False); C = calib(); C.to_csv(ML / 'p1_calib.csv', index=False)
    res = dict(n_rolling=len(idx), rolling=T.to_dict('records'), maxt_vs_DF4=mt, kalshi=K.to_dict('records'), sets=SETS, calib=C.to_dict('records'), importance=importance(), configs=configs())
    jdump(ML / 'p1_results.json', res)
    print(T.round(3).to_string()); print('max-t', mt)
    print(K[K.set.isin(['all22', 'first11', 'second11', 'post_austin', 'gap_lt015', 'r6plus'])].round(3).to_string()); print(C.round(3).to_string()); print(json.dumps(res['importance'], indent=0, default=float)); print(json.dumps(res['configs'], default=str)[:3000])
