"""Reproduce the earlier pre-race rolling numbers (races 6-12, Monza) and the Monza in-race v2 numbers; write run_all_results.json.
python -X utf8 run_all.py"""
import json, hashlib, pickle, sys
from pathlib import Path
import numpy as np, pandas as pd
import common as C, prerace_pl as P


def manifest():
    files = sorted((C.BM / 'raw').rglob('*.json')) + sorted((C.REV / 'monza_inrace' / 'raw').rglob('*.json')) + [C.REV / 'kalshi' / 'kalshi_f1_2026_candles.csv', C.REV / 'kalshi' / 'raw' / 'series.json'] \
        + sorted((C.AU / 'raw').rglob('*.json')) + sorted((C.R / 'market_types' / 'raw').rglob('*.json'))
    rows = []
    for f in files:
        b = f.read_bytes()
        if f.suffix == '.csv': n = b.count(b'\n') - 1
        else:
            d = json.loads(b); n = len(d) if isinstance(d, list) else max([len(v) for v in d.values() if isinstance(v, list)], default=1)
        rows.append((f.relative_to(C.REV).as_posix(), hashlib.sha256(b).hexdigest(), n, len(b)))
    pd.DataFrame(rows, columns=['path_under_review', 'sha256', 'rows', 'bytes']).to_csv(C.R / 'data' / 'manifest.csv', index=False); print('manifest', len(rows))


def main():
    manifest(); out = dict(prerace={}, inrace={}); bad = 0; old = C.jl(C.BM / 'results_a.json')
    for src in ('qualifying', 'starting_grid'):
        S, W, b = P.rolling(C.build(src, 'ITA')); S = pd.DataFrame(S); t = S[S.race != 'ITA'].groupby('variant')[['logloss', 'brier']].mean(); m = S[S.race == 'ITA'].set_index('variant')
        for v in t.index:
            for per, x, o in (('races6_12', t.loc[v], old[src]['rolling'][v]), ('monza', m.loc[v], old[src]['monza'][v])):
                e = max(abs(x[k] - o[k]) for k in ('logloss', 'brier')); bad += e > 1e-6
                out['prerace'][f'{src}|{per}|{v}'] = dict(logloss=float(x.logloss), brier=float(x.brier), earlier_logloss=o['logloss'], match=bool(e < 1e-6))
        out[f'pl_beta_{src}'] = {k: v.round(4).tolist() for k, v in b.items()}; out[f'weights_{src}'] = W
    import inrace_runs as I
    from multiprocessing import Pool
    TR = ('BEL', 'HUN', 'DUT'); jobs = [('ITA', TR, False)] + [(q, tuple(x for x in TR if x != q), False) for q in TR]
    cache = C.R / 'data' / 'monza_v2_preds.pkl'
    with Pool(4) as p: PR = dict(p.imap_unordered(I.job, jobs, chunksize=1))
    cache.write_bytes(pickle.dumps(PR))
    z = PR[I.key('ITA', TR)]; pm, _ = I.market('ITA', z['G'], z['AC']); w = z['AC'].index('ANT'); sets = []
    for q in TR:
        zz = PR[I.key(q, tuple(x for x in TR if x != q))]; sets.append((np.log(I.market(q, zz['G'], zz['AC'])[0]), np.log(zz['P']), zz['AC'].index(I.WIN[q])))
    b = I.fit_benter_minutes(sets); nr = np.array([x[1] != 'RED' for x in z['info']]); ob = C.jl(C.BM / 'asrun_results_b.json')
    for v, p in dict(market=pm, model_v2=z['P'], benter=I.pool_t(pm, z['P'], b), log_pool=I.pool_t(pm, z['P'], [.5, .5])).items():
        L = I.ll(p, w); o = ob['logloss'].get(v, {}).get('monza'); ox = ob['ex_red'].get(v, {}).get('ITA')
        mt = None if o is None else bool(abs(L.mean() - o) < 1e-6 and abs(L[nr].mean() - ox) < 1e-6); bad += mt is False
        out['inrace'][v] = dict(minutes=len(L), logloss=float(L.mean()), ex_red=float(L[nr].mean()), earlier=o, earlier_ex_red=ox, match=mt)
    out['inrace_benter_ab'] = b.tolist(); out['inrace_params_monza'] = {k: v for k, v in z['th'].items() if k not in ('fp_net', 'neu_detail')}
    out['all_match'] = bad == 0
    (C.R / 'run_all_results.json').write_text(json.dumps(out, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))
    print(pd.DataFrame(out['prerace']).T.to_string()); print(pd.DataFrame(out['inrace']).T.to_string()); print('Benter a,b', b, 'ALL MATCH', out['all_match'], 'mismatches', bad)


if __name__ == '__main__': main()
