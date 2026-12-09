"""Read-only OpenF1 pulls for 2023-25 weekends (quali classification + drivers, practice/sprint laps+stints held BEFORE T1). Cached in round2/raw. Uses local_model/net.py (throttle 2.1 s, retries)."""
import sys; sys.dont_write_bytecode = True
from pathlib import Path
R = Path(__file__).resolve().parent; REV = R.parent; sys.path.insert(0, str(REV / 'local_model'))
import net, json
RAW = R / 'raw'; LOG = R / 'fetch_log.jsonl'; jl = lambda p: json.loads(Path(p).read_text('utf8'))
g = lambda q, n: net.of(q, RAW / n, LOG)
for y in (2025, 2024, 2023):
    S = jl(REV / 'inrace_v3' / 'raw' / f'sessions_{y}.json'); mk = {}
    for s in S:
        if not s.get('is_cancelled'): mk.setdefault(s['meeting_key'], {})[s['session_name']] = s
    for m, ss in mk.items():
        if 'Race' not in ss or 'Qualifying' not in ss: continue
        qk = ss['Qualifying']['session_key']; qe = net.dt.datetime.fromisoformat(ss['Qualifying']['date_end'])
        for n in ('session_result', 'drivers'): g(f'{n}?session_key={qk}', f'q/{n}_{qk}.json')
        for nm in ('Practice 1', 'Practice 2', 'Sprint'):
            if nm not in ss: continue
            if nm == 'Practice 1' and 'Practice 2' in ss: continue   # FP1 only when there is no FP2
            if net.dt.datetime.fromisoformat(ss[nm]['date_end']) > qe + net.dt.timedelta(hours=1): continue   # after T1 (2023 sprint weekends): never fetched
            k = ss[nm]['session_key']
            for n in ('laps', 'stints'): g(f'{n}?session_key={k}', f'p/{n}_{k}.json')
    print(y, 'done', flush=True)
print('ALL DONE')
