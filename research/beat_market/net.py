"""Cached read-only public GETs (stdlib). Every response is stored under raw/ with url, time, sha256."""
import json,time,hashlib,urllib.request,urllib.error,urllib.parse,datetime as dt
from pathlib import Path
R=Path(__file__).resolve().parent; RAW=R/'raw'
OF='https://api.openf1.org/v1'; K='https://api.elections.kalshi.com/trade-api/v2'
_last=[0.]; LOG=R/'fetch_log.jsonl'
def get(url,gap):
    st,b=0,b''
    for i in range(8):
        time.sleep(max(0,_last[0]+gap-time.time())); _last[0]=time.time()
        try:
            with urllib.request.urlopen(urllib.request.Request(url,headers={'Accept':'application/json','User-Agent':'python-urllib'}),timeout=120) as r: return r.status,r.read()
        except urllib.error.HTTPError as e:
            st,b=e.code,e.read()
            if st!=429 and st<500: return st,b
        except (urllib.error.URLError,TimeoutError,ConnectionError,OSError) as e: st,b=0,repr(e).encode()
        print('retry',st,url[:140],flush=True); time.sleep(2**i)
    return st,b
def save(url,name,gap=2.1):
    p=RAW/name
    if p.exists(): return json.loads(p.read_text('utf8'))
    st,b=get(url,gap); e=dict(file=name,url=url,status=st,utc=dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'))
    if st==200: p.parent.mkdir(parents=True,exist_ok=True); p.write_bytes(b); e.update(sha256=hashlib.sha256(b).hexdigest(),bytes=len(b))
    else: e['error']=b[:200].decode('utf8','replace'); print('FAIL',st,url,b[:150],flush=True)
    with open(LOG,'a',encoding='utf8') as f: f.write(json.dumps(e)+'\n')
    return json.loads(b) if st==200 else None
