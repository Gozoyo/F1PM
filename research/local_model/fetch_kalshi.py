"""Kalshi pulls: (1) 1-minute race-window candles for Austin and the 4 races before it; (2) hourly snapshots up to T1 for other F1 series."""
from net import *
R = Path(__file__).resolve().parents[1]; MT = R / 'local_model' / 'market_types'; A = R / 'austin'
ep = lambda s: dt.datetime.fromisoformat(s.replace('Z', '+00:00')).timestamp()
S26 = json.loads((R / 'beat_market/raw/sessions_2026.json').read_text('utf8'))
MK = dict(MON=1286, BAR=1287, AUT=1288, BRI=1289, BEL=1290, HUN=1291, DUT=1292, ITA=1293, SPA=1294, AZE=1295, BAH=1308, SIN=1296, UNIS=1297)
SUF = {c: (c + 'GP26' if c not in ('BAH', 'SIN', 'UNIS') else c + '26') for c in MK}
ses = lambda c, n: [s for s in S26 if s['meeting_key'] == MK[c] and s['session_name'] == n][0]
L1 = MT / 'manifest.jsonl'; L2 = A / 'fetch_log_kalshi.jsonl'
for c in ('UNIS', 'SPA', 'AZE', 'BAH', 'SIN'):
    t0 = ep(ses(c, 'Race')['date_start']) - 3600
    for ser in ('KXF1RACE',) + (('KXF1RACEPODIUM',) if c == 'UNIS' else ()):
        ms = markets(f'{ser}-{SUF[c]}', A / 'raw' / 'kalshi' / c, L2); print(c, ser, len(ms), flush=True)
        for m in ms: candles(ser, m['ticker'], t0, t0 + 5 * 3600, 1, A / 'raw' / 'kalshi' / c / f'candles1m_{m["ticker"]}.json', L2)
print('inrace done', flush=True)
h2h = []
for f in ('events_KXF1H2H.json', 'events_KXF1H2H_settled.json'):
    h2h += [e['event_ticker'] for e in json.loads((R / 'kalshi/raw' / f).read_text('utf8'))['events']]
for c in MK:
    T1 = ep(ses(c, 'Qualifying')['date_end']) + 3600
    evs = [(s, f'{s}-{SUF[c]}') for s in ('KXF1TOP5', 'KXF1TOP10', 'KXF1POLE', 'KXF1FASTLAP')]
    evs += [('KXF1H2H', e) for e in sorted(set(h2h)) if e.startswith(f'KXF1H2H-{SUF[c]}')]
    for s, e in evs:
        ms = markets(e, MT / 'raw', L1); print(c, e, len(ms), flush=True)
        for m in ms: candles(s, m['ticker'], T1 - 4 * 86400, T1, 60, MT / 'raw' / f'candles60_{m["ticker"]}.json', L1)
print('ALL DONE', flush=True)
