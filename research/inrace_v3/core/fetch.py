import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
from reg import *
from net import *
LOG = V3 / 'raw' / f'fetch_{sys.argv[1]}.jsonl'
ep = lambda s: dt.datetime.fromisoformat(s.replace('Z', '+00:00')).timestamp()
g = lambda q, n: of(q, RAW / n, LOG)
RN = 'laps stints pit race_control position intervals drivers session_result'.split()
if sys.argv[1] == 'of26':
    S26 = g('sessions?year=2026', 'sessions_2026.json')
    for s in S26:
        if s['session_name'] == 'Race': print(s['meeting_key'], s['session_key'], s['circuit_short_name'].encode('ascii', 'replace').decode(), s['date_start'], s.get('is_cancelled'), flush=True)
    mk = dict(MEET)
    for s in S26:
        if s['session_name'] == 'Race' and s['date_start'] > '2026-11-15':
            for k, c in (('Vegas', 'LASV'), ('Lusail', 'QATA')):
                if k in s['circuit_short_name'] or k in s['location']: mk[c] = s['meeting_key']
    print(mk, flush=True); K_ = {}
    for c in ORDER: K_[c] = {s['session_name']: dict(key=s['session_key'], start=s['date_start'], end=s['date_end'], circuit=s['circuit_short_name'], ck=s['circuit_key']) for s in S26 if s['meeting_key'] == mk[c]}
    (RAW / 'weekends_2026.json').write_text(json.dumps(K_, indent=1))
    for c in NEW:
        ss = K_[c]; q = ss['Qualifying']['key']; r = ss['Race']['key']
        for n in ('session_result', 'starting_grid', 'drivers'): g(f'{n}?session_key={q}', f'a/{n}_{q}.json')
        for n in RN: g(f'{n}?session_key={r}', f'b/{c}/{n}.json')
        for nm, fn in ((('Practice 2', 'FP2'),) if 'Practice 2' in ss else (('Practice 1', 'FP1'), ('Sprint', 'SPRINT'))):
            for n in ('laps', 'stints', 'race_control'): g(f'{n}?session_key={ss[nm]["key"]}', f'b/{c}/{fn}_{n}.json')
        print('OF', c, flush=True)
elif sys.argv[1] == 'kal':
    K_ = json.loads((RAW / 'weekends_2026.json').read_text())
    for c in NEW:
        t0 = ep(K_[c]['Race']['start']) - 3600; ms = markets(KEV[c], RAW / 'kalshi' / c, LOG); n = 0
        for m in ms:
            d = candles('KXF1RACE', m['ticker'], t0, t0 + 5 * 3600, 1, RAW / 'kalshi' / c / f'candles1m_{m["ticker"]}.json', LOG); n += len(d['candlesticks']) if d else 0
        print('KAL', c, len(ms), n, flush=True)
elif sys.argv[1] == 'hist':
    for y in (2025, 2024, 2023):
        for s in g(f'sessions?year={y}', f'sessions_{y}.json'):
            if s['session_name'] != 'Race' or s.get('is_cancelled'): continue
            k = s['session_key']; old = REV / 'austin' / 'raw' / 'h' / f'{y}_{s["circuit_short_name"]}'
            for n in RN:
                if not (old / f'{n}.json').exists(): g(f'{n}?session_key={k}', f'h/{k}/{n}.json')
            print('H', y, k, s['circuit_short_name'].encode('ascii', 'replace').decode(), flush=True)
print('ALLDONE', flush=True)
