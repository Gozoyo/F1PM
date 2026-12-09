"""Part 4: rain"""
from mk import *
OUT = dict(races=[], fa={}); O = load_all(); WET = ('INTERMEDIATE', 'WET')


def temp_drops(w, T0, T1, d=2.0):
    o = []
    for i in range(len(w)):
        t = w[i, 0]
        if not T0 <= t <= T1: continue
        m = w[(w[:, 0] >= t - 600) & (w[:, 0] <= t), 2].max()
        if m - w[i, 2] >= d: o.append(t)
    return merge(o, 600)


dry_h = 0.; fr = ft = 0; nr = nt = tp_r = tp_t = 0
for o in O:
    z = o['z']; w = o['weather']; st = get(z, 'stints') or []; T0, T1 = o['T0'], o['T1']
    ws = [s for s in st if s['compound'] in WET]; first = [s for s in st if (s['lap_start'] or 1) == 1]; wetstart = np.mean([s['compound'] in WET for s in first]) > .5 if first else False
    stops = []; LS = {(l['driver_number'], l['lap_number']): ep(l['date_start']) for l in get(z, 'laps') if l['date_start']}
    for s in ws:   # dry -> wet switch of one car (so a second rain phase of a wet-start race counts too)
        if (s['lap_start'] or 1) <= 1: continue
        pv = [x for x in st if x['driver_number'] == s['driver_number'] and x['stint_number'] < s['stint_number']]
        if not pv or max(pv, key=lambda x: x['stint_number'])['compound'] in WET: continue
        p = [q for q in o['pit'] if q[0] == s['driver_number'] and q[1] == s['lap_start'] - 1]; t = p[0][2] if p else LS.get((s['driver_number'], s['lap_start']))
        if t: stops.append((t, s['driver_number'], s['lap_start']))
    stops.sort(); rain = len(w) and ((w[:, 0] >= T0 - 60) & (w[:, 0] <= T1) & (w[:, 1] > 0)).any(); on = o['raw']['d1_rain_on']; td = temp_drops(w, T0, T1) if len(w) else np.array([])
    hrs = (T1 - T0) / 3600; fs = next((x[0] for x in stops if sum(0 <= y[0] - x[0] <= 600 for y in stops) >= 3), None) if stops else None; gamble = bool(stops) and fs is None
    if len(w):
        for x in on: nr += 1; tp_r += bool(stops) and any(0 < s[0] - x <= 900 for s in stops)
        for x in td: nt += 1; tp_t += bool(stops) and any(0 < s[0] - x <= 900 for s in stops)
        if not ws: dry_h += hrs; fr += len(on); ft += len(td)
    if not (rain or ws): continue
    r = dict(id=z['id'], wet_share=len(ws) / max(1, len(st)), wetstart=bool(wetstart), n_wet_stops=len(stops), rain_onsets=[iso(x) for x in on], rain_at_T0=bool(len(w) and w[max(0, np.searchsorted(w[:, 0], T0) - 1), 1] > 0), first_inter=iso(fs) if fs else None, third_inter=iso([x[0] for x in stops if x[0] >= fs][2]) if fs else None, weather=bool(len(w)), no_pit=not o['haspit'], gamble_only=gamble)
    if fs:
        b = on[(on < fs) & (on >= fs - 1800)]; r['lead_rain_first_s'] = float(fs - b[0]) if len(b) else None; r['lead_rain_last_s'] = float(fs - b[-1]) if len(b) else None; a = on[on >= fs]; r['rain_flag_after_s'] = float(a[0] - fs) if len(a) and not len(b) else None
        r['already_raining'] = bool(len(w) and not len(b) and w[max(0, np.searchsorted(w[:, 0], fs) - 1), 1] > 0); c = td[(td < fs) & (td >= fs - 1800)]; r['lead_temp_s'] = float(fs - c[0]) if len(c) else None
        m = [x for x in o['rc'] if fs - 1800 <= x['t'] < fs and any(k in x['m'] for k in ('SLIPPERY', 'LOW GRIP', 'RISK OF RAIN', 'RAIN'))]; r['lead_rc_grip_s'] = float(fs - m[0]['t']) if m else None
        ev = [e for e in o['ev'] if fs - 600 <= e['t'] <= fs + 900]; r['events_near'] = [(e['s'], round(e['t'] - fs)) for e in ev]
    if z['code'] and (RAW / 'trades' / f'{z["code"]}.pkl').exists():
        tp = tape(z['code']); anchors = [('rain', float(x)) for x in on] + ([('first_inter', float(fs))] if fs else []); mk = []
        for nm, x in anchors:
            pr = {a: mid(D, x - 5) for a, D in tp.items()}; pr = {a: v for a, v in pr.items() if np.isfinite(v)}; top = sorted(pr, key=lambda a: -pr[a])[:5]
            mk.append(dict(anchor=nm, t=iso(x), fav=top[0], path={s: {a: round(float(mid(tp[a], x + s)), 3) for a in top} for s in (-600, -300, -60, 0, 60, 120, 300, 600)}, max_abs_move={s: round(max(abs(mid(tp[a], x + s) - mid(tp[a], x)) for a in top), 3) for s in (60, 300, 600)}, pre_move={s: round(max(abs(mid(tp[a], x) - mid(tp[a], x - s)) for a in top), 3) for s in (60, 300, 600)}))
        if fs and r.get('lead_rain_last_s'):
            x0 = fs - r['lead_rain_first_s']; pr = {a: mid(D, x0) for a, D in tp.items()}; top = sorted([a for a in pr if np.isfinite(pr[a])], key=lambda a: -pr[a])[:5]; r['mkt_max_move_rain_to_first_inter'] = round(max(abs(mid(tp[a], fs) - pr[a]) for a in top), 3); r['mkt_max_move_rain_to_inter_plus10m'] = round(max(abs(mid(tp[a], fs + 600) - pr[a]) for a in top), 3)
        r['market'] = mk
    OUT['races'].append(r)
OUT['fa'] = dict(dry_race_hours=dry_h, rain_onsets_in_dry_races=fr, temp_drops_in_dry_races=ft, rain_fa_per_hour=fr / dry_h, temp_fa_per_hour=ft / dry_h, rain_onsets=nr, rain_precision_15min=tp_r / max(1, nr), temp_drops=nt, temp_precision_15min=tp_t / max(1, nt), races_with_weather=sum(len(o['weather']) > 0 for o in O))
F = [r for r in OUT['races'] if r.get('first_inter')]; g = lambda k: [r[k] for r in F if r.get(k) is not None]; q = lambda x: np.percentile(x, [50, 25, 75]).round(0).tolist() if len(x) else None
OUT['summary'] = dict(rain_races=len(OUT['races']), dry_to_wet_first_inter=len(F), with_rain_lead=len(g('lead_rain_last_s')), lead_first_onset_med_iqr=q(g('lead_rain_first_s')), lead_last_onset_med_iqr=q(g('lead_rain_last_s')), rain_flag_after_stop=len(g('rain_flag_after_s')), already_raining=sum(r['already_raining'] for r in F), with_temp_lead=len(g('lead_temp_s')), temp_lead_med_iqr=q(g('lead_temp_s')), with_rc_grip=len(g('lead_rc_grip_s')), rc_lead_med_iqr=q(g('lead_rc_grip_s')))
(EL / 'part4.json').write_text(json.dumps(OUT, indent=1, default=float), 'utf8'); print(json.dumps(OUT['summary']), json.dumps(OUT['fa']))
for r in OUT['races']: print({k: v for k, v in r.items() if k not in ('market', 'rain_onsets')})
for r in OUT['races']:
    for m in r.get('market', []): print(r['id'], m['anchor'], m['t'], m['fav'], 'post', m['max_abs_move'], 'pre', m['pre_move'])
