"""Combine round 8 outputs into results.json (headline numbers + pointers)."""
from r8 import *
import json
IR = json.loads((HERE / 'inrace.json').read_text()); PRx = json.loads((HERE / 'prerace.json').read_text())
def strip(o):
    if isinstance(o, dict): return {k: strip(v) for k, v in o.items() if k not in ('per_race', 'bets')}
    return o
res = dict(protocol='PROTOCOL.md', note_2025_minute='no 2025 1-minute Kalshi data in cache (hourly only); in-race = 18 dry 2026 races',
           inrace={k: strip(v) for k, v in IR.items()}, prerace=strip(PRx))
jdump(res, HERE / 'results.json'); print('ok', (HERE / 'results.json').stat().st_size)
