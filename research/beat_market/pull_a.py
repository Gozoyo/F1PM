import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).resolve().parent))
from net import *
S=save(f'{OF}/sessions?year=2026','sessions_2026.json')
save(f'{OF}/meetings?year=2026','meetings_2026.json')
for s in S:
    if s['session_name'] in('Qualifying','Race') and s['date_start']<'2026-09-07':
        k=s['session_key']
        save(f'{OF}/session_result?session_key={k}',f'a/session_result_{k}.json')
        save(f'{OF}/drivers?session_key={k}',f'a/drivers_{k}.json')
        if s['session_name']=='Qualifying': save(f'{OF}/starting_grid?session_key={k}',f'a/starting_grid_{k}.json')
print('done',flush=True)
