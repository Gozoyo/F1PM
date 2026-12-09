"""Read-only public Kalshi GETs for the 2025 KXF1RACE / KXF1RACEPODIUM events (hourly candles T1-3h .. race start+1h).
Uses review/local_model/net.py (imported, unchanged). Everything is written to round4/pole/cache only."""
import sys; sys.dont_write_bytecode = True
from pathlib import Path
P = Path(__file__).resolve().parent; REV = P.parents[1]; C = P / 'cache' / 'k25'; LOG = P / 'cache' / 'fetch_log_kalshi25.jsonl'
sys.path[:0] = [str(REV / 'local_model'), str(REV / 'round2' / 'form')]
import net as N, data as DT, json, datetime as dt
W, _ = DT.load(); W25 = [w for w in W if w['year'] == 2025]
ev = {}
for f in ('events_KXF1RACE_settled.json', 'events_KXF1RACEPODIUM_settled.json'):
    for e in json.loads((REV / 'kalshi' / 'raw' / f).read_text('utf8'))['events']:
        if e['event_ticker'].endswith('25'): ev[e['event_ticker']] = e
ep = lambda s: dt.datetime.fromisoformat(s.replace('Z', '+00:00')).timestamp()
mapping = {}
for e in sorted(ev):
    ser = e.split('-')[0]; ms = N.markets(e, C, LOG)
    if not ms: print('no markets', e, flush=True); continue
    t = [ep(m[k]) for m in ms for k in ('expected_expiration_time', 'close_time', 'expiration_time') if m.get(k)]
    tx = min(t); w = min(W25, key=lambda w: abs(w['rstart'] - tx) if tx >= w['rstart'] - 6 * 3600 else 1e12)
    d = (tx - w['rstart']) / 3600; mapping[e] = dict(code=w['code'], exp_minus_start_h=d, title=ev[e].get('sub_title'), n=len(ms))
    print(e, ev[e].get('sub_title'), '->', w['code'], 'exp-start h %.1f' % d, len(ms), flush=True)
    if not (-6 < d < 72): print('  UNMATCHED, skip candles', flush=True); continue
    for m in ms: N.candles(ser, m['ticker'], w['T1'] - 3 * 3600, w['rstart'] + 3600, 60, C / f'candles60_{m["ticker"]}.json', LOG)
(P / 'cache' / 'k25_mapping.json').write_text(json.dumps(mapping, indent=1), 'utf8'); print('DONE', flush=True)
