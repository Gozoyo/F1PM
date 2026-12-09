"""Part D pre-race: one PL model for all tracks with track descriptors vs none vs fully separate. 82 rolling races."""
from r7 import *
import copy, math
sys.path.insert(0, str(REV / 'round2' / 'form'))
import pl as PL
from desc import descriptors
pr = load_pkl(REV / 'round2' / 'form' / 'preds.pkl'); D = copy.deepcopy(pr['D']); PR = pr['PR']
IDX = list(range(10, len(D)))
DESC = {}
for r in D:
    d = descriptors(r['circuit'], r['year']); DESC[r['code']] = d; z = d['z']; st = float(r['circuit'] in STREET)
    r['f']['lgOD'] = r['f']['lg'] * z['OD']; r['f']['gapOD'] = r['f']['gap'] * z['OD']; r['f']['lgST'] = r['f']['lg'] * st; r['f']['lgSC'] = r['f']['lg'] * z['scvsc']
SPEC = dict(P0=['lg', 'gap', 'DF4'], P1=['lg', 'gap', 'DF4', 'lgOD', 'gapOD'], P1b=['lg', 'gap', 'DF4', 'lgOD', 'gapOD', 'lgST', 'lgSC'])


def ll(p, w): return -math.log(max(p[w], 1e-4))


def main():
    P = {k: {} for k in ('P0', 'P1', 'P1b', 'P2')}; coef = {k: {} for k in ('P1', 'P1b')}; nsep = {}
    for i in IDX:
        for k in ('P0', 'P1', 'P1b'):
            th = PL.fit(D[:i], SPEC[k]); P[k][i] = PL.soft(PL.util(th, D[i], SPEC[k]))
            if k != 'P0': coef[k][D[i]['code']] = (th[0] / th[2]).tolist()   # per raw unit
        same = [D[h] for h in range(i) if D[h]['circuit'] == D[i]['circuit']]; nsep[D[i]['code']] = len(same)
        if len(same) >= 2: th = PL.fit(same, SPEC['P0']); P['P2'][i] = PL.soft(PL.util(th, D[i], SPEC['P0']))
        else: P['P2'][i] = P['P0'][i]
    chk = max(float(np.abs(P['P0'][i] - PR['DF4'][i]).max()) for i in IDX)
    PRE = load_pkl(REV / 'round6' / 'backtest' / 'prerace.pkl')['recs']; I46 = [z['i'] for z in PRE]; PA = {z['i']: np.asarray(z['MK']['T1']['pa'], float) for z in PRE}
    sub = [i for i in IDX if nsep[D[i]['code']] >= 2]; info = [i for i in IDX if D[i]['year'] >= 2024]
    res = dict(df4_reproduction_maxdiff=chk, n82=len(IDX), n_sep_fallback=sum(nsep[D[i]['code']] < 2 for i in IDX), n_sub=len(sub), sets={})
    for nm, S in (('82', IDX), ('2024+ (descriptors available)', info), ('>=2 earlier same-circuit races', sub), ('46 Kalshi', I46)):
        o = {k: boot([ll(P[k][i], D[i]['w']) for i in S]) for k in P}
        o['vs_P0'] = {k: boot([ll(P[k][i], D[i]['w']) - ll(P['P0'][i], D[i]['w']) for i in S]) for k in ('P1', 'P1b', 'P2')}
        if nm == '46 Kalshi':
            o['kalshi_add'] = boot([ll(PA[i], D[i]['w']) for i in S]); o['vs_kalshi'] = {k: boot([ll(P[k][i], D[i]['w']) - ll(PA[i], D[i]['w']) for i in S]) for k in P}
        res['sets'][nm] = o
    last = D[IDX[-1]]['code']
    res['coef_last_race_per_unit'] = {k: dict(zip(SPEC[k], coef[k][last])) for k in coef}
    res['coef_path_lgOD'] = {D[i]['code']: coef['P1'][D[i]['code']][3] for i in IDX}
    res['descriptors_2026'] = {r['code']: dict(circuit=r['circuit'], raw=DESC[r['code']]['raw'], z=DESC[r['code']]['z'], n=DESC[r['code']]['n']) for r in D if r['year'] == 2026}
    jdump(res, HERE / 'partD_pre.json'); (CACHE / 'partD_pre.pkl').write_bytes(pickle.dumps(dict(P=P, IDX=IDX)))
    print('DF4 repro', chk, 'sep fallbacks', res['n_sep_fallback'], 'of', len(IDX))
    for nm, o in res['sets'].items():
        print('==', nm, {k: fmtu(o[k]) for k in P}, '| vs P0', {k: fmt(v) for k, v in o['vs_P0'].items()})
        if 'vs_kalshi' in o: print('   kalshi', fmtu(o['kalshi_add']), {k: fmt(v) for k, v in o['vs_kalshi'].items()})
    print('coef last', res['coef_last_race_per_unit'])


if __name__ == '__main__': main()
