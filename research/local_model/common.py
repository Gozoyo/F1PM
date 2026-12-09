"""Shared loaders: 2026 race registry, pre-race feature rows (as-of T1), Kalshi T0/T1 quotes."""
import json, datetime as dt
from pathlib import Path
import numpy as np, pandas as pd
R = Path(__file__).resolve().parent; REV = R.parent
BM = REV / 'beat_market'; AU = REV / 'austin'
ep = lambda s: dt.datetime.fromisoformat(s.replace('Z', '+00:00')).timestamp()
iso = lambda t: dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
jl = lambda p: json.loads(Path(p).read_text('utf8'))
# chronological order of completed 2026 races up to and including Austin; meeting_key from OpenF1
MEET = dict(AUS=1279, CHI=1280, JAP=1281, MIA=1284, CAN=1285, MON=1286, BAR=1287, AUT=1288, BRI=1289, BEL=1290, HUN=1291, DUT=1292,
            ITA=1293, SPA=1294, AZE=1295, BAH=1308, SIN=1296, UNIS=1297)
CC = list(MEET); EV = {c: c + ('26' if c in ('BAH', 'SIN', 'UNIS') else 'GP26') for c in CC}
SES = jl(BM / 'raw' / 'sessions_2026.json')
assert sum(s['session_name'] == 'Race' for s in SES if s['meeting_key'] in MEET.values()) == len(CC)
ses = lambda c, n: [s for s in SES if s['meeting_key'] == MEET[c] and s['session_name'] == n][0]
Q_END = {c: ep(ses(c, 'Qualifying')['date_end']) for c in CC}; T1 = {c: Q_END[c] + 3600 for c in CC}
RACE_START = {c: ep(ses(c, 'Race')['date_start']) for c in CC}
assert [RACE_START[c] for c in CC] == sorted(RACE_START.values())
# no weekend session of race i starts before race i-1 has ended, so "results of race i-1" are always available at T0 of race i
T0 = {c: min(ep(s['date_start']) for s in SES if s['meeting_key'] == MEET[c]) for c in CC}
for a, b in zip(CC, CC[1:]): assert ep(ses(a, 'Race')['date_end']) < T0[b]


def rawa(name):
    for base in (BM / 'raw' / 'a', AU / 'raw' / 'a'):
        if (base / name).exists(): return jl(base / name)
    raise FileNotFoundError(name)


_K = None


def quotes(series, c, T):
    """{driver: (bid, ask)} = last hourly candle ending at or before T."""
    global _K
    if _K is None:
        _K = pd.read_csv(REV / 'kalshi' / 'kalshi_f1_2026_candles.csv'); _K['ts'] = [ep(s) for s in _K.candle_end_ts_utc]
    k = _K[(_K.event_ticker == f'{series}-{EV[c]}') & (_K.ts <= T)].sort_values('ts'); o = {}
    assert len(k) and k.ts.max() <= T
    for tk, g in k.groupby('market_ticker'):
        g = g.ffill(); o[tk[-3:]] = (float(g.yes_bid_close.iloc[-1]), float(g.yes_ask_close.iloc[-1]))
    return o


def results(series, c):
    k = _K[_K.event_ticker == f'{series}-{EV[c]}'].drop_duplicates('market_ticker'); return {t[-3:]: r for t, r in zip(k.market_ticker, k.market_result)}


def finish_pct(res):
    pos = {x['driver_number']: x['position'] for x in res}; n = len(res); cl = [d for d in pos if pos[d]]
    tail = (len(cl) + 1 + n) / 2  # unclassified cars share the mean of the remaining places
    return {d: ((pos[d] or tail) - 1) / (n - 1) for d in pos}


def build(grid_src='starting_grid', upto=None, anon=None, override=None, market=True):
    """One dict per race. grid_src: 'qualifying' (timed classification, known at T1) or 'starting_grid' (official grid; OpenF1 gives it no time stamp).
    anon = dict(num={driver_number: id}, team={name: id}): identities are replaced before any feature is computed.
    override(c, nums_acr, pos, gap): counterfactual hook. Rows are in a name-free canonical order (grid slot, gap, constructor)."""
    out = []; tm = {}; dh = {}; fd = (lambda d: anon['num'][d]) if anon else (lambda d: d); ft = (lambda t: anon['team'][t]) if anon else (lambda t: t)
    for c in CC[:CC.index(upto) + 1] if upto else CC:
        q, r = ses(c, 'Qualifying'), ses(c, 'Race'); assert ep(q['date_end']) < T1[c] < ep(r['date_start'])
        load = lambda n, s: [dict(x, driver_number=fd(x['driver_number'])) for x in rawa(f'{n}_{s["session_key"]}.json')]
        dd = {d['driver_number']: (f'D{d["driver_number"]}' if anon else d['name_acronym'], ft(d['team_name'])) for d in load('drivers', q)}
        QR = {x['driver_number']: x for x in load('session_result', q)}; nums = sorted(dd)
        pos = {d: (QR[d]['position'] if d in QR and isinstance(QR[d]['position'], int) else None) for d in nums}; miss = [d for d in nums if not pos[d]]; mx = max(p for p in pos.values() if p)
        for d in miss: pos[d] = mx + (1 + len(miss)) / 2
        gap = {}
        for d in nums:
            g = QR.get(d, {}).get('gap_to_leader') or []; g = g if isinstance(g, list) else [g]
            g = [x for x in g if isinstance(x, (int, float))]; gap[d] = min(g[-1], 5.) if g else np.nan
        mg = np.nanmax(list(gap.values())); gap = {d: mg if np.isnan(v) else v for d, v in gap.items()}; qpos = dict(pos)
        if grid_src == 'starting_grid':
            g = {x['driver_number']: x['position'] for x in load('starting_grid', q)}; pos = {d: g.get(d, 22) for d in nums}
        if override: override(c, {dd[d][0]: d for d in nums}, pos, gap)
        tf = {d: (sum(tm.get(dd[d][1], [])) + 4 * .5) / (len(tm.get(dd[d][1], [])) + 4) for d in nums}
        nums.sort(key=lambda d: (pos[d], gap[d], tf[d])); ac = [dd[d][0] for d in nums]
        df = [(sum(dh.get(d, [])) + 4 * .5) / (len(dh.get(d, [])) + 4) for d in nums]
        rr = load('session_result', r); rp = {x['driver_number']: x['position'] for x in rr}
        order = [nums.index(d) for d in sorted((d for d in rp if rp[d]), key=lambda d: rp[d])[:3]]
        row = dict(code=c, nums=nums, ac=ac, team=[dd[d][1] for d in nums], X=np.array([[np.log(pos[d]), gap[d], tf[d]] for d in nums]), slot=[pos[d] for d in nums],
                   qpos=[qpos[d] for d in nums], df=np.array(df), top3=order, w=order[0], T1=T1[c], finish=np.array([rp.get(d) or 99 for d in nums], float), dns=[d not in rp for d in nums])
        if market and not anon:
            m = quotes('KXF1RACE', c, T1[c]); mid = {a: (b + s) / 2 for a, (b, s) in m.items()}
            pm = np.array([mid[a] if mid.get(a, np.nan) > 0 else .0005 for a in ac]); row.update(pm=pm / pm.sum(), overround=pm.sum(), nomkt=[a for a in ac if not mid.get(a, np.nan) > 0])
            kw = [a for a, v in results('KXF1RACE', c).items() if v == 'yes']; assert kw == [ac[order[0]]], (c, kw, ac[order[0]])
        out.append(row)
        rd = {d['driver_number']: ft(d['team_name']) for d in load('drivers', r)}
        for d, v in finish_pct(rr).items(): tm.setdefault(rd[d], []).append(v); dh.setdefault(d, []).append(v)  # becomes history only now
    return out
