"""Build tidy CSVs + manifest from raw/ (stdlib only)."""
import json,csv,hashlib,datetime as dt
from pathlib import Path
R=Path(__file__).resolve().parent; RAW=R/'raw'
L=lambda n:json.loads((RAW/n).read_text('utf8'))
iso=lambda t:dt.datetime.fromtimestamp(t,dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
P=dt.datetime.fromisoformat
names={}
for f in (RAW/'kalshi').glob('markets_*.json'):
    for m in json.loads(f.read_text('utf8'))['markets']: names[m['ticker']]=m['yes_sub_title']
rows=[]
for f in sorted((RAW/'kalshi').glob('candles1m_*.json')):
    t=f.stem[len('candles1m_'):]; d=json.loads(f.read_text('utf8')); assert d['ticker']==t
    for c in d['candlesticks']:
        v=lambda k:'' if c[k]['close'] is None else c[k]['close']
        rows.append([t,names[t],iso(c['end_period_ts']),v('yes_bid'),v('yes_ask'),v('price'),c['volume']])
def w(n,h,rs):
    with open(R/n,'w',newline='',encoding='utf8') as f: x=csv.writer(f);x.writerow(h);x.writerows(rs)
    print(n,len(rs))
w('kalshi_minute.csv','market_ticker driver_label ts_utc yes_bid yes_ask price volume'.split(),rows)
acr={d['driver_number']:d['name_acronym'] for d in L('drivers.json')}
laps=sorted(L('laps.json'),key=lambda r:(r['driver_number'],r['lap_number'])); st=L('stints.json')
pos={}
for p in sorted(L('position.json'),key=lambda r:r['date']): pos.setdefault(p['driver_number'],[]).append((P(p['date']),p['position']))
start={(l['driver_number'],l['lap_number']):l['date_start'] for l in laps}
out=[];multi=nost=0
for l in laps:
    d,n=l['driver_number'],l['lap_number']
    end=start.get((d,n+1)); end=P(end) if end else (P(l['date_start'])+dt.timedelta(seconds=l['lap_duration']) if l['lap_duration'] and l['date_start'] else None)
    po=''
    # small tolerance: position messages land ~at the line crossing
    if end:
        for t,v in pos.get(d,[]):
            if t<=end+dt.timedelta(seconds=2): po=v
    s=[x for x in st if x['driver_number']==d and x['lap_start']<=n<=x['lap_end']]
    multi+=len(s)>1; nost+=not s
    s=max(s,key=lambda x:x['stint_number']) if s else None
    out.append([d,acr.get(d,''),n,l['date_start'],end.isoformat() if end else '',l['lap_duration'] if l['lap_duration'] is not None else '',po,
      *( [s['stint_number'],s['compound'],s['tyre_age_at_start']+n-s['lap_start']] if s else ['','','']),l['is_pit_out_lap']])
w('laps.csv','driver_number driver lap_number date_start lap_end_utc lap_duration position stint_number compound tyre_age is_pit_out_lap'.split(),out)
print('multi-stint',multi,'no-stint',nost,'no-pos',sum(o[6]=='' for o in out))
log=json.loads((R/'raw_fetch_log.json').read_text())
fs=[]
for e in log:
    p=R/e['file']
    if e['status']==200: assert hashlib.sha256(p.read_bytes()).hexdigest()==e['sha256']
    fs.append(e)
now=dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
for n in ('kalshi_minute.csv','laps.csv','pull.py','build.py'):
    b=(R/n).read_bytes(); fs.append(dict(file=n,url=None,derived_from='raw/' if n.endswith('csv') else None,retrieved_utc=now,sha256=hashlib.sha256(b).hexdigest(),bytes=len(b)))
(R/'manifest.json').write_text(json.dumps(dict(race_session_key=11361,kalshi_window_utc=['2026-09-06T12:00:00Z','2026-09-06T16:00:00Z'],
 notes=['kalshi ts_utc = candle end_period_ts (minute END); yes_bid/yes_ask/price = minute close in dollars; price blank = no trade that minute','Kalshi returns a sparse series: not every minute has a candle; no forward fill applied','laps.position = last /position record at or before lap_end_utc + 2s (derived; OpenF1 /laps has no position)','laps.lap_end_utc = next lap date_start, else date_start+lap_duration','tyre_age = tyre_age_at_start + lap_number - lap_start','starting_grid is 404 for 11361; saved from qualifying session 11357'],files=fs),indent=1))
