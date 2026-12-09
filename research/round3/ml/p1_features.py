"""Part 1 T1 feature table. Starts from round2's causal rows D (form/preds.pkl, features already identity/truncation tested there) and the
round2 weekend table W, and adds: gap to car behind, P1-P2 gap, team-mate gap, previous-race finish, sprint finish (only sprints that end
before T1), street flag, grid-penalty flag (official grid != quali slot; publication time not provable -> also a no-penalty sensitivity), season round.
build() -> list of dict(code, year, i, X (cars x features), names, slot, w, top3, order (finish rank per car, 99 = not classified), ac, team, sprint, gap12)."""
from mlcommon import *
import data as DT
FEATS = ['lg', 'gap', 'behind', 'p12', 'tmgap', 'cons', 'EW4', 'DF4', 'prev', 'spr', 'has_spr', 'street', 'pen', 'round']


def sprint_maps():
    """{code: (sprint end epoch, {acronym: finish pct})} from sprint lap times (classification = laps done desc, then end of last lap)"""
    out = {}
    for y in (2023, 2024, 2025, 2026):
        S = DT.jl(DT.RAW / f'sessions_{y}.json'); mk = {}
        for s in S:
            if not s.get('is_cancelled'): mk.setdefault(s['meeting_key'], {})[s['session_name']] = s
        wk26 = {v['Race']['key']: c for c, v in DT.jl(DT.RAW / 'weekends_2026.json').items()} if y == 2026 else {}
        for m, ss in mk.items():
            if 'Race' not in ss or 'Qualifying' not in ss or 'Sprint' not in ss: continue
            r, q, sp = ss['Race'], ss['Qualifying'], ss['Sprint']; qk = q['session_key']
            if y == 2026:
                if r['session_key'] not in wk26: continue
                c = wk26[r['session_key']]; laps = DT.first(*[b / c / 'SPRINT_laps.json' for b in (DT.RAW / 'b', DT.AU / 'b', DT.BM / 'b')]); qd = DT.first(*[a / f'drivers_{qk}.json' for a in (DT.RAW / 'a', DT.AU / 'a', DT.BM / 'a')])
            else:
                c = f'{y}_{r["circuit_short_name"]}'; laps = DT.first(DT.R2 / 'raw' / 'p' / f'laps_{sp["session_key"]}.json'); qd = DT.first(DT.R2 / 'raw' / 'q' / f'drivers_{qk}.json')
            if not laps or not qd: out[c] = (DT.ep(sp['date_end']), None); continue
            ac = {x['driver_number']: x['name_acronym'] for x in qd}; best = {}
            for l in laps:
                if not l.get('date_start') or not l.get('lap_duration'): continue
                e = DT.ep(l['date_start']) + l['lap_duration']; d = l['driver_number']
                if d not in best or l['lap_number'] > best[d][0] or (l['lap_number'] == best[d][0] and e < best[d][1]): best[d] = (l['lap_number'], e)
            ordr = sorted(best, key=lambda d: (-best[d][0], best[d][1])); n = max(len(ac), len(ordr))
            pct = {ac[d]: k / (n - 1) for k, d in enumerate(ordr) if d in ac}
            for d in ac:
                if ac[d] not in pct: pct[ac[d]] = 1.
            out[c] = (DT.ep(sp['date_end']), pct)
    return out


def build(trunc=None):
    """trunc = (i, scramble) for the truncation test: only W[:i+1], target result scrambled"""
    W, _ = DT.load(); D = pickle.loads((R2F / 'preds.pkl').read_bytes())['D']; SP = sprint_maps(); rows = []
    n = len(W) if trunc is None else trunc[0] + 1
    if trunc is not None:
        import copy; W = copy.deepcopy(W[:n]); r = list(W[-1]['res']); W[-1]['res'] = {d: k + 1 for k, d in enumerate(reversed(r))}
    for i in range(n):
        w, d = W[i], D[i]; assert w['code'] == d['code']; T1 = w['T1']; ac = d['nums']; m = len(ac)
        prevw = None
        if i > 0: prevw = W[i - 1]; assert prevw['rknown'] <= T1, ('LOOK-AHEAD prev', w['code'])
        f = d['f']; slot = np.array(d['slot'], float); gv = np.array(d['gapv'], float); o = np.argsort(slot, kind='stable')
        beh = np.full(m, 1.); beh[o[:-1]] = np.clip(gv[o[1:]] - gv[o[:-1]], 0, 2)
        p12 = float(np.clip(gv[o[1]] - gv[o[0]], 0, 2))
        tm = {}; [tm.setdefault(t, []).append(k) for k, t in enumerate(d['team'])]
        tmg = np.array([np.clip(gv[k] - np.mean([gv[j] for j in tm[d['team'][k]] if j != k] or [gv[k]]), -2, 2) for k in range(m)])
        if prevw is not None:
            fp = __import__('features').finish_pct(prevw['res']); prev = np.array([fp.get(a, .5) for a in ac])
        else: prev = np.full(m, .5)
        sp = SP.get(w['code']); spr = np.full(m, .5); has = 0.
        if w['sprint'] and sp and sp[1] is not None and sp[0] <= T1: spr = np.array([sp[1].get(a, .5) for a in ac]); has = 1.
        street = float(w['code'] in STREET26 if w['year'] == 2026 else w['circuit'] in STREETH)
        pen = np.array([float(a in w['grid'] and w['grid'][a] is not None and int(round(slot[k])) != w['grid'][a]) for k, a in enumerate(ac)])
        rnd = sum(z['year'] == w['year'] for z in W[:i])
        X = np.column_stack([f['lg'], f['gap'], beh, np.full(m, p12), tmg, f['cons'], f['EW4'], f['DF4'], prev, spr, np.full(m, has), np.full(m, street), pen, np.full(m, float(rnd))])
        res = w['res']; order = np.array([res.get(a) or 99 for a in ac], float)
        rows.append(dict(code=w['code'], year=w['year'], i=i, T1=T1, X=X, slot=slot, w=d['w'], top3=d['top3'], order=order, ac=ac, team=d['team'], sprint=w['sprint'], gap12=p12, gp2=float(gv[o[1]]), wet=w['wet']))
    return rows


def test_truncation(every=9):
    full = build(); mx = 0.; k = 0
    for i in range(10, len(full), every):
        a = build((i, True))[i]; mx = max(mx, float(np.abs(a['X'] - full[i]['X']).max())); k += 1
    return k, mx


if __name__ == '__main__':
    R = build(); print(len(R), R[0]['X'].shape)
    for r in R:
        if r['X'][0, FEATS.index('has_spr')]: print(r['code'], 'sprint winner(s) pct0:', [r['ac'][k] for k in np.where(r['X'][:, FEATS.index('spr')] == 0)[0]])
    print('pen races', [r['code'] for r in R if r['X'][:, FEATS.index('pen')].sum()][:40])
    print('truncation', test_truncation())
