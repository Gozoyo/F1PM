"""OpenF1 pulls for Austin 2026, the races between Monza and Austin, and 2023-25 history."""
from net import *
R = Path(__file__).resolve().parents[1]; A = R / 'austin'; RAW = A / 'raw'; LOG = A / 'fetch_log_openf1.jsonl'
g = lambda q, n: of(q, RAW / n, LOG)
S26 = g('sessions?year=2026', 'sessions_2026.json'); g('meetings?year=2026', 'meetings_2026.json')
RN = 'laps stints pit race_control position intervals drivers session_result overtakes weather'.split()
NEW = {'SPA': 1294, 'AZE': 1295, 'BAH': 1308, 'SIN': 1296, 'UNIS': 1297}
for c, mk in NEW.items():
    ss = {s['session_name']: s for s in S26 if s['meeting_key'] == mk}; print(c, list(ss), flush=True)
    for nm in ('Qualifying', 'Race'):
        k = ss[nm]['session_key']
        for n in ('session_result', 'drivers') + (('starting_grid',) if nm == 'Qualifying' else ()):
            g(f'{n}?session_key={k}', f'a/{n}_{k}.json')
    k = ss['Race']['session_key']
    for n in RN: g(f'{n}?session_key={k}', f'b/{c}/{n}.json')
    for nm, fn in (('Practice 1', 'FP1'), ('Practice 2', 'FP2'), ('Practice 3', 'FP3'), ('Sprint', 'SPRINT'), ('Qualifying', 'Q')):
        if nm not in ss: continue
        need = c == 'UNIS' or fn in ('FP2', 'SPRINT') or (fn == 'FP1' and 'Practice 2' not in ss)
        if not need: continue
        for n in ('laps', 'stints', 'race_control', 'pit') + (('drivers', 'session_result', 'weather') if c == 'UNIS' else ()):
            g(f'{n}?session_key={ss[nm]["session_key"]}', f'b/{c}/{fn}_{n}.json')
print('2026 done', flush=True)
for y in (2023, 2024, 2025):
    S = g(f'sessions?year={y}', f'sessions_{y}.json')
    for s in S:
        if s['circuit_short_name'] in ('Monza', 'Austin'):
            c = s['circuit_short_name']; k = s['session_key']; nm = s['session_name']; d = f'h/{y}_{c}'
            if nm == 'Race':
                for n in RN: g(f'{n}?session_key={k}', f'{d}/{n}.json')
            elif nm == 'Qualifying':
                for n in ('session_result', 'drivers', 'starting_grid'): g(f'{n}?session_key={k}', f'{d}/Q_{n}.json')
            elif nm in ('Practice 1', 'Practice 2', 'Sprint'):
                f = {'Practice 1': 'FP1', 'Practice 2': 'FP2', 'Sprint': 'SPRINT'}[nm]
                for n in ('laps', 'stints', 'pit'): g(f'{n}?session_key={k}', f'{d}/{f}_{n}.json')
print('h done', flush=True)
for y in (2023, 2024, 2025):
    for s in g(f'sessions?year={y}', f'sessions_{y}.json'):
        if s['session_name'] == 'Qualifying': g(f'starting_grid?session_key={s["session_key"]}', f'g/starting_grid_{s["session_key"]}.json')
        if s['session_name'] == 'Race': g(f'session_result?session_key={s["session_key"]}', f'g/session_result_{s["session_key"]}.json')
print('ALL DONE', flush=True)
