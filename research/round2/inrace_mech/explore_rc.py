import json,glob,re,collections
from pathlib import Path
C={y:collections.Counter() for y in ['2023','2024','2025','2026']}
S={}
for y in (2023,2024,2025):
    for s in json.load(open(f'inrace_v3/raw/sessions_{y}.json',encoding='utf8')): S[str(s['session_key'])]=str(y)
F=[(S[Path(p).parent.name],p) for p in glob.glob('inrace_v3/raw/h/*/race_control.json')]+[('2026',p) for p in glob.glob('inrace_v3/raw/b/*/race_control.json')+glob.glob('austin/raw/b/[ABS]*/race_control.json')+glob.glob('beat_market/raw/b/*/race_control.json')+glob.glob('monza_inrace/raw/race_control.json')]
n=collections.Counter(y for y,_ in F); print(n)
for y,p in F:
    if 'UNIS' in p: continue
    for r in json.load(open(p,encoding='utf8')):
        m=re.sub(r'\d+','#',r['message'] or ''); m=re.sub(r'\(.*?\)','()',m)
        if any(k in m for k in('DRS','OVERTAKE','OVERRIDE','BOOST','MODE','LOW GRIP','DEBRIS','STOPPED','YELLOW','INCIDENT','SLIPPERY','RECOVERY','MANUAL')) : C[y][m[:70]]+=1
for y in C: print(y); [print('   ',v,k) for k,v in C[y].most_common(30)]
for y in C: print(y,{k:v for k,v in C[y].items() if any(w in k for w in('DRS','OVERTAKE','OVERRIDE','BOOST','MODE'))})
