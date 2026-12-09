"""Monza 2026 in-race raw pull (stdlib only, read-only public GETs)."""
import json,time,hashlib,urllib.request,urllib.error,urllib.parse,datetime as dt
from pathlib import Path
R=Path(__file__).resolve().parent; RAW=R/'raw'
OF='https://api.openf1.org/v1'; K='https://api.elections.kalshi.com/trade-api/v2'
man=[]; last=[0]
def now(): return dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
def get(url,gap=0.36):
    for i in range(7):
        time.sleep(max(0,last[0]+gap-time.time())); last[0]=time.time()
        try:
            with urllib.request.urlopen(urllib.request.Request(url,headers={'Accept':'application/json','User-Agent':'python-urllib'}),timeout=90) as r: return r.status,r.read()
        except urllib.error.HTTPError as e:
            b=e.read()
            if e.code!=429 and e.code<500: return e.code,b
            st=e.code; 
        except (urllib.error.URLError,TimeoutError,ConnectionError,OSError) as e: st=0;b=repr(e).encode()
        print('retry',st,url[:140],flush=True); time.sleep(2**i)
    return st,b
def save(url,name,gap=0.36):
    st,b=get(url,gap)
    e=dict(file=name,url=url,status=st,retrieved_utc=now())
    if st==200:
        p=R/name; p.parent.mkdir(parents=True,exist_ok=True); p.write_bytes(b); e.update(sha256=hashlib.sha256(b).hexdigest(),bytes=len(b))
    else: e.update(error=b[:300].decode('utf8','replace')); print('FAIL',st,url,b[:200],flush=True)
    man.append(e); return json.loads(b) if st==200 else None
S=save(f'{OF}/sessions?meeting_key=1293','raw/sessions.json',2.1)
SK=[s for s in S if s['session_name']=='Race'][0]['session_key']
for n in 'laps stints pit race_control position intervals drivers weather session_result overtakes starting_grid'.split():
    d=save(f'{OF}/{n}?session_key={SK}',f'raw/{n}.json',2.1); print(n,None if d is None else len(d),flush=True)
# starting_grid is published under the qualifying session
d=save(f'{OF}/starting_grid?session_key=11357','raw/starting_grid_q11357.json',2.1); print('grid q',d and len(d))
T0,T1=1788696000,1788710400  # 2026-09-06 12:00Z-16:00Z
for ev in ('KXF1RACE-ITAGP26','KXF1RACEPODIUM-ITAGP26'):
    ms=[];cur='';pg=0
    while True:
        d=save(f'{K}/historical/markets?event_ticker={ev}&limit=200'+(f'&cursor={cur}' if cur else ''),f'raw/kalshi/markets_{ev}_p{pg}.json')
        ms+=d['markets'];cur=urllib.parse.quote(d.get('cursor') or '');pg+=1
        if not cur or not d['markets']: break
    tk=sorted({m['ticker'] for m in ms}); print(ev,len(tk),flush=True)
    for t in tk:
        d=save(f'{K}/historical/markets/{t}/candlesticks?start_ts={T0}&end_ts={T1}&period_interval=1',f'raw/kalshi/candles1m_{t}.json')
        print(t,None if d is None else len(d['candlesticks']),flush=True)
(R/'raw_fetch_log.json').write_text(json.dumps(man,indent=1))
