"""python fetch.py of | kal"""
import pickle, urllib.parse, numpy as np
from reg2 import *
LOG = RAW / f'fetch_{sys.argv[1]}.jsonl'


def window(z):
    L = [l for l in get(z, 'laps') if l['date_start']]; T0 = race_T0(z); ch = [ep(r['date']) for r in get(z, 'race_control') if (r['message'] or '').startswith('CHEQUERED')]
    T1 = ch[0] if ch else max(ep(l['date_start']) for l in L); return T0, T1


def slow(z):
    """speed<60 samples -> arrays (driver, t, speed); one request per hour of race, re-tried in halves when the server fails"""
    f = RAW / 'slow' / f'{z["key"]}.npz'; f.parent.mkdir(exist_ok=True)
    if f.exists(): return
    T0, T1 = window(z); rows = []; todo = [(a, min(a + 1800, T1 + 1)) for a in np.arange(T0 - 1, T1, 1800)]
    while todo:
        a, b = todo.pop(0); u = f'{net.OF}/car_data?session_key={z["key"]}&speed%3C60&date%3E={iso(a)}&date%3C={iso(b)}'
        st, body = net.get(u, 2.1)
        with open(LOG, 'a', encoding='utf8') as g: g.write(json.dumps(dict(url=u, status=st, bytes=len(body), error=None if st == 200 else body[:200].decode('utf8', 'replace'))) + '\n')
        if st == 200: rows += [(d['driver_number'], ep(d['date']), d['speed']) for d in json.loads(body)]
        elif st == 404: pass
        elif b - a > 200: todo = [(a, (a + b) / 2), ((a + b) / 2, b)] + todo
        else: print('FAIL', st, u, body[:150], flush=True)
    r = np.array(rows, float).reshape(-1, 3); np.savez_compressed(f, d=r[:, 0].astype('i2'), t=r[:, 1], v=r[:, 2].astype('f4'), win=np.array([T0, T1])); print('SLOW', z['id'], len(r), flush=True)


if sys.argv[1] == 'of':
    R = races()
    for z in R:
        for n in ('race_control', 'laps', 'pit', 'stints', 'position', 'intervals', 'drivers', 'weather', 'team_radio'):
            if not src(z, n).exists(): net.of(f'{n}?session_key={z["key"]}', RAW / 'of' / str(z['key']) / f'{n}.json', LOG)
        print('OF', z['id'], flush=True)
    for z in R:
        try: slow(z)
        except Exception as e: print('BAD', z['id'], repr(e), flush=True)
elif sys.argv[1] == 'kal':
    for z in races():
        c = z['code']
        if not c: continue
        tk = sorted(p.stem.replace('candles1m_', '').replace('_live', '') for p in CAND[c].glob('candles1m_KXF1RACE-*.json')); tk = sorted(set(tk)); T0, T1 = window(z); old = T1 < ep('2026-10-02T00:00:00Z')
        o = {}; f = RAW / 'trades' / f'{c}.pkl'; f.parent.mkdir(exist_ok=True)
        if f.exists(): continue
        for t in tk:
            rows = []
            for base in (('historical/trades', 'markets/trades') if old else ('markets/trades', 'historical/trades')):
                cur = ''; n = 0
                while True:
                    u = f'{net.K}/{base}?ticker={t}&limit=1000&min_ts={int(T0 - 2400)}&max_ts={int(T1 + 900)}' + (f'&cursor={urllib.parse.quote(cur)}' if cur else '')
                    st, body = net.get(u, .42)
                    with open(LOG, 'a', encoding='utf8') as g: g.write(json.dumps(dict(url=u, status=st, bytes=len(body), error=None if st == 200 else body[:200].decode('utf8', 'replace'))) + '\n')
                    if st != 200: print('FAIL', st, u, body[:150], flush=True); break
                    d = json.loads(body); tr = d.get('trades') or []
                    rows += [(ep(x['created_time']), float(x['yes_price_dollars']), float(x['count_fp']), x['taker_side'] == 'yes') for x in tr]; n += len(tr); cur = d.get('cursor') or ''
                    if not cur or not tr: break
                if n: break
            o[t.split('-')[-1]] = np.array(sorted(rows), float).reshape(-1, 4)
        f.write_bytes(pickle.dumps(dict(code=c, win=(T0, T1), trades=o))); print('KAL', c, len(tk), sum(map(len, o.values())), flush=True)
print('ALLDONE', flush=True)
