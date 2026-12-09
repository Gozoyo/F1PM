"""Applies the protocol's race-selection rules (no scores computed). Writes races.json."""
import panel as Q, numpy as np, json, sys
rows = {}; ev = []
for c in Q.ORDER:
    if c == 'UNIS': rows[c] = 'HOLD-OUT'; continue
    try:
        w = Q.wet_share(c)
        if w > .05: rows[c] = f'excluded: wet ({w:.0%} INTERMEDIATE/WET stints)'; continue
        P = Q.load(c); nq = int((~np.isnan(P['mid'])).any(0).sum()); top = np.argsort(-np.nan_to_num(P['mid'][0]))[:3]; miss = float(np.isnan(P['mid'][:, top]).mean())
        sr = {x['driver_number']: x['position'] for x in Q.M.JJ(Q.M.DIR[c] / 'session_result.json')}; w1 = [d for d in sr if sr[d] == 1][0]
        d = dict(minutes=len(P['G']), quoted=nq, drivers=len(P['AC']), miss_top3=round(miss, 3), win=P['win'], of_win=P['AC'][P['DN'].index(w1)], maxlap=int(P['lap'].max()), NL=P['NL'], over=round(float(P['over'].mean()), 3),
                 stat={s: int((P['stat'] == s).sum()) for s in set(P['stat'])}, hours=round((P['G'][-1] - P['G'][0]) / 3600, 2))
        ok = nq >= 15 and miss <= .2
        rows[c] = d if ok else f'excluded: no usable minute data {d}'
        if ok: ev.append(c)
    except Exception as e: rows[c] = f'ERROR {e!r}'
for c, r in rows.items(): print(c, r)
(Q.V3 / 'races.json').write_text(json.dumps(dict(eval=ev, detail=rows), indent=1, default=str)); print(len(ev), ev)
