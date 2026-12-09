import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).resolve().parent))
from net import *
RACES=dict(BEL=(1290,11334,11328,'2026-07-19'),HUN=(1291,11342,11336,'2026-07-26'),DUT=(1292,11353,None,'2026-08-23'),ITA=(1293,11361,11355,'2026-09-06'))
SPR=11348; DUT_FP1=11343
for c,(m,rk,fp,day) in RACES.items():
    if c!='ITA':
        for n in 'laps stints pit race_control position intervals drivers session_result overtakes weather'.split():
            d=save(f'{OF}/{n}?session_key={rk}',f'b/{c}/{n}.json'); print(c,n,None if d is None else len(d),flush=True)
    for nm,k in ([('FP2',fp)] if fp else [('FP1',DUT_FP1),('SPRINT',SPR)]):
        for n in 'laps stints race_control pit'.split():
            d=save(f'{OF}/{n}?session_key={k}',f'b/{c}/{nm}_{n}.json'); print(c,nm,n,None if d is None else len(d),flush=True)
    if c!='ITA':
        ev=f'KXF1RACE-{c}GP26'; t0=int(dt.datetime.fromisoformat(day+'T12:00:00+00:00').timestamp()); t1=t0+4*3600
        ms=[]
        for base in ('historical/markets','markets'):
            d=save(f'{K}/{base}?event_ticker={ev}&limit=200',f'b/{c}/kalshi/markets_{base.split("/")[0]}.json',.4)
            if d and d['markets']: ms=d['markets'];break
        tk=sorted({x['ticker'] for x in ms}); print(ev,len(tk),flush=True)
        for t in tk:
            d=save(f'{K}/historical/markets/{t}/candlesticks?start_ts={t0}&end_ts={t1}&period_interval=1',f'b/{c}/kalshi/candles1m_{t}.json',.4)
            if d is None: d=save(f'{K}/series/KXF1RACE/markets/{t}/candlesticks?start_ts={t0}&end_ts={t1}&period_interval=1',f'b/{c}/kalshi/candles1m_{t}.json',.4)
            print(t,None if d is None else len(d['candlesticks']),flush=True)
print('done')
