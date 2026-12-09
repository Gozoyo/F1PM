"""Paper: (a) pre-race baseline comparison of every rolling model stored in round 8 (82 races; 46 with Kalshi T1),
(b) favourite-longshot reliability: pre-race (46 races, all liquid contracts) and in-race (leader rows of all 38 dry races, de-vig price bins),
(c) in-race scores of the forecasting candidates for the paper table (from round12 results, re-read, not recomputed)."""
from rp import *
D = load_pkl(REV / 'round2' / 'form' / 'preds.pkl')['D']
PP = load_pkl(REV / 'round8' / 'cache' / 'prerace_preds.pkl')['P']
RECS = load_pkl(REV / 'round6' / 'backtest' / 'prerace.pkl')['recs']; I46 = sorted(z['i'] for z in RECS); I82 = sorted(PP)
Z = load_pkl(REV / 'round12' / 'cache' / 'in12x.pkl'); ROWS = Z['ROWS']; SEASONS = Z['SEASONS']


def norm(v): v = np.maximum(np.asarray(v, float), 1e-6); return v / v.sum()
def geo(ps, ws): l = sum(w * np.log(norm(p)) for p, w in zip(ps, ws)); e = np.exp(l - l.max()); return e / e.sum()
def ll(p, i): return -math.log(max(norm(p)[D[i]['w']], 1e-4))


def baselines():
    names = [k for k in PP[I82[0]] if k not in ('kalshi_add', 'pool_DF4_mkt')]; out = {}
    for nm, S in (('82', I82), ('46', I46)):
        L = {k: np.array([ll(PP[i][k], i) for i in S]) for k in names}
        if nm == '46':
            L['Kalshi (additive de-vig)'] = np.array([ll(PP[i]['kalshi_add'], i) for i in S])
            L['DF4^.25 RF^.25 K^.5'] = np.array([ll(geo([PP[i]['DF4'], PP[i]['RF_4f'], PP[i]['kalshi_add']], (.25, .25, .5)), i) for i in S])
            L['DF4^.5 K^.5'] = np.array([ll(geo([PP[i]['DF4'], PP[i]['kalshi_add']], (.5, .5)), i) for i in S])
            L['RF^.5 K^.5'] = np.array([ll(geo([PP[i]['RF_4f'], PP[i]['kalshi_add']], (.5, .5)), i) for i in S])
            ref = L['Kalshi (additive de-vig)']
        else: ref = L['uniform']
        top1 = {k: float(np.mean([int(np.argmax(norm(PP[i][k] if k in PP[i] else PP[i]['DF4']))) == D[i]['w'] for i in S])) if k in PP[S[0]] else None for k in L}
        out[nm] = {k: dict(ll=boot(v), minus_ref=boot(v - ref), top1=top1.get(k)) for k, v in L.items()}
    return out


def reliability():
    pre = {}; AB = [0, .03, .10, .25, .50, 1.01]
    for k in range(5):
        a, w = [], []
        for r in RECS:
            mk = r['MK']['T1']; bid, ask = np.asarray(mk['bid'], float), np.asarray(mk['ask'], float); K = norm(PP[r['i']]['kalshi_add'])
            for j in range(len(ask)):
                if np.isfinite(ask[j]) and np.isfinite(bid[j]) and bid[j] > 0 and ask[j] - bid[j] <= .1 + 1e-9 and AB[k] <= ask[j] < AB[k + 1]: a.append(K[j]); w.append(int(j == r['win']))
        pre[k] = dict(lo=AB[k], hi=AB[k + 1], n=len(w), price=float(np.mean(a)) if a else None, win=float(np.mean(w)) if w else None, wins=int(sum(w)))
    inr = {}; PB = [0, .2, .4, .6, .8, .9, .95, 1.0001]
    for k in range(len(PB) - 1):
        per = {}
        for c in SEASONS['2025'] + SEASONS['2026']:
            for o in ROWS[c]:
                if PB[k] <= o['p'] < PB[k + 1]: per.setdefault(c, []).append((o['p'], o['y']))
        p = [x for v in per.values() for x, _ in v]; y = [z for v in per.values() for _, z in v]
        inr[k] = dict(lo=PB[k], hi=PB[k + 1], rows=len(y), races=len(per), price=float(np.mean(p)) if p else None, win=float(np.mean(y)) if y else None,
                      win_minus_price=boot([np.mean([z - x for x, z in v]) for v in per.values()], b=2000) if per else None)
    return dict(prerace=pre, inrace=inr)


def main():
    out = dict(baselines=baselines(), reliability=reliability())
    jdump(out, HERE / 'extra.json')
    for nm, o in out['baselines'].items():
        print('==', nm)
        for k, v in sorted(o.items(), key=lambda z: z[1]['ll']['mean']): print(f'  {k:26s} {fmtu(v["ll"])} -ref {fmt(v["minus_ref"])} top1 {v["top1"]}')
    print(json.dumps(out['reliability'], indent=0, default=str)[:3000])


if __name__ == '__main__': main()
