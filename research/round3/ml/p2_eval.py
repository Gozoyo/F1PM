"""Part 2 scoring: v3 scorer + first-5-min / status splits + v3 trading rule + pre-race-YES hedge rule -> p2_results.json"""
from mlcommon import *
sys.path[:0] = [str(V3 / 'core')]
import evaluate as E, panel as Q, pandas as pd
Z = pickle.loads((ML / 'p2_preds.pkl').read_bytes()); ev = Z['ev']; G = Z['PR']; INFO = Z['INFO']
L = lambda f: pickle.loads((V3 / f).read_bytes())
BA, CC, AA = L('arms/baseline/preds.pkl'), L('arms/C/preds.pkl'), L('arms/A/preds.pkl')
PRD = dict(G, market=BA['market'], mkt_add=BA['mkt_add'], benter_add=BA['benter_add'], C1now=CC['C1now'], A3_shrink=AA['A3_shrink'], A3=AA['A3'])
ORDER = ['GBR', 'GBR_noA3', 'GBR_pre', 'C1now', 'benter_add', 'A3_shrink', 'mkt_add', 'market', 'A3']


def splits(pr):
    o = {}
    masks = dict(first5=lambda z: np.arange(len(z['G'])) < 5, rest=lambda z: np.arange(len(z['G'])) >= 5, GREEN=lambda z: z['stat'] == 'GREEN', SC=lambda z: z['stat'] == 'SC', VSC=lambda z: z['stat'] == 'VSC', RED=lambda z: z['stat'] == 'RED')
    for k, f in masks.items():
        d = []; a = []; b = []
        for c in ev:
            z = Q.load(c); m = f(z)
            if not m.any(): continue
            l, la = E.ll(pr[c], z['w'])[m], E.ll(z['pa'], z['w'])[m]; d.append((l - la).mean()); a.append(l.mean()); b.append(la.mean())
        bb = boot(d); o[k] = dict(n_races=len(d), ll=float(np.mean(a)), mkt_add=float(np.mean(b)), vs_add=bb, verdict=verdict(bb))
    return o


def hedge():
    P1 = pickle.loads((ML / 'p1_preds.pkl').read_bytes()); rows, MK = P1['rows'], P1['MK']; ix = {rows[i]['code']: i for i in MK}; out = {}
    for who in ('pole', 'fav'):
        for trig in ('GBR', 'C1now', 'market_only'):
            rec = []
            for c in ev:
                z = Q.load(c); i = ix[c]; r = rows[i]; k0 = 0 if who == 'pole' else int(np.argmax(MK[i]['pa'])); a = r['ac'][k0]; ask = float(MK[i]['ask'][k0])
                if not np.isfinite(ask) or a not in z['AC']: continue
                j = z['AC'].index(a); win = float(j == z['w']); buy = 10 * ask + E.fee(10, ask); hold = 10 * win - buy
                mid = z['mid'][:, j]; p = PRD['mkt_add'][c][:, j] if trig == 'market_only' else PRD[trig][c][:, j]; hit = None
                for k in range(len(mid) - 1):
                    if np.isfinite(mid[k]) and mid[k] - mid[0] >= .15 and (trig == 'market_only' or p[k] - p[0] >= .15): hit = k; break
                hed = hold
                if hit is not None:
                    bid = float(z['bid'][hit + 1, j]); hed = 5 * bid - E.fee(5, bid) + 5 * win - buy
                rec.append(dict(race=c, driver=a, win=win, ask=ask, hold=hold, hedge=hed, trig_min=hit, sell=None if hit is None else float(z['bid'][hit + 1, j])))
            d = pd.DataFrame(rec); out[f'{who}|{trig}'] = dict(n=len(d), triggers=int(d.trig_min.notna().sum()), hold=boot(d.hold), hedge=boot(d.hedge), diff=boot(d.hedge - d.hold), sd_hold=float(d.hold.std()), sd_hedge=float(d.hedge.std()), rows=d.to_dict('records'))
    return out


if __name__ == '__main__':
    res = {}; allt = {}
    for v in ORDER:
        pr = PRD[v]; s = E.score(pr, ev); t, allt[v] = E.trade_test(pr, ev); sp = splits(pr)
        res[v] = dict(ll=s['ll'], vs_add=s['diff_add'], wins_add=s['wins_add'], verdict=verdict(dict(s['diff_add'], wins=s['wins_add'])), vs_market=s['diff'], phases={k: dict(ll=s['seg'][k]['ll'], vs_add=s['seg'][k]['vs_add']) for k in s['seg']}, splits=sp,
                      per_race={c: s['per_race'][c]['ll'] - s['per_race'][c]['ll_add'] for c in ev}, trade=t)
        print(f"{v:11s} LL {s['ll']:.4f} vs add {s['diff_add']['mean']:+.4f} [{s['diff_add']['lo']:+.3f},{s['diff_add']['hi']:+.3f}] wins {s['wins_add']}/18  first5 {sp['first5']['vs_add']['mean']:+.3f} [{sp['first5']['vs_add']['lo']:+.3f},{sp['first5']['vs_add']['hi']:+.3f}] rest {sp['rest']['vs_add']['mean']:+.3f} [{sp['rest']['vs_add']['lo']:+.3f},{sp['rest']['vs_add']['hi']:+.3f}]"
              f" | PnL/race {t['pnl']['mean']:+.2f} [{t['pnl']['lo']:+.2f},{t['pnl']['hi']:+.2f}] n {t['n_trades']} theta {t['theta_final']}", flush=True)
        print('    status', {k: (sp[k]['n_races'], round(sp[k]['vs_add']['mean'], 3)) for k in ('GREEN', 'SC', 'VSC', 'RED')}, 'phases', {k: round(s['seg'][k]['vs_add']['mean'], 3) for k in s['seg']})
    H = hedge()
    for k, o in H.items(): print('hedge', k, 'n', o['n'], 'trig', o['triggers'], 'hold %.2f hedge %.2f diff %.2f [%s,%s] sd %.2f/%.2f' % (o['hold']['mean'], o['hedge']['mean'], o['diff']['mean'], o['diff']['lo'], o['diff']['hi'], o['sd_hold'], o['sd_hedge']))
    cfg = {v: {c: (INFO[v][c]['cfg']['max_depth'], INFO[v][c]['cfg']['min_child_weight'], INFO[v][c]['n']) for c in ev} for v in INFO}
    gain = {v: pd.DataFrame([{k2: INFO[v][c]['gain'].get(f'f{j}', 0.) for j, k2 in enumerate(INFO[v][c]['names'])} for c in ev]).mean().sort_values(ascending=False).round(2).to_dict() for v in INFO}
    print(json.dumps(cfg)); print(json.dumps(gain)[:2500])
    jdump(ML / 'p2_results.json', dict(variants=res, hedge=H, configs=cfg, gain=gain)); pickle.dump(allt, open(ML / 'p2_trades.pkl', 'wb'))
