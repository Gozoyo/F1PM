"""Cached, throttled, read-only public GETs (stdlib). Saves raw JSON plus a JSONL manifest (url, status, utc, sha256, bytes)."""
import json, time, hashlib, urllib.request, urllib.error, urllib.parse, datetime as dt
from pathlib import Path
OF = 'https://api.openf1.org/v1'; K = 'https://api.elections.kalshi.com/trade-api/v2'
_last = {}


def get(url, gap):
    st, b = 0, b''; host = url.split('/')[2]
    for i in range(9):
        time.sleep(max(0, _last.get(host, 0) + gap - time.time())); _last[host] = time.time()
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={'Accept': 'application/json', 'User-Agent': 'python-urllib'}), timeout=120) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            st, b = e.code, e.read()
            if st != 429 and st < 500: return st, b
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            st, b = 0, repr(e).encode()
        print('retry', st, url[:140], flush=True); time.sleep(min(60, 2 ** i))
    return st, b


def save(url, path, gap, log):
    p = Path(path); miss = p.with_suffix('.missing')
    if p.exists(): return json.loads(p.read_text('utf8'))
    if miss.exists(): return None
    st, b = get(url, gap); e = dict(file=str(p), url=url, status=st, utc=dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'))
    p.parent.mkdir(parents=True, exist_ok=True)
    if st == 200:
        p.write_bytes(b); e.update(sha256=hashlib.sha256(b).hexdigest(), bytes=len(b))
    else:
        e['error'] = b[:200].decode('utf8', 'replace'); print('FAIL', st, url, b[:150], flush=True)
        if st == 404: miss.write_text(e['error'], 'utf8')
    with open(log, 'a', encoding='utf8') as f: f.write(json.dumps(e) + '\n')
    return json.loads(b) if st == 200 else None


def of(q, path, log): return save(f'{OF}/{q}', path, 2.1, log)
def ka(q, path, log): return save(f'{K}/{q}', path, .42, log)


def markets(ev, folder, log):
    """markets of one event: live endpoint first, then /historical. Paginates."""
    for base in ('markets', 'historical/markets'):
        ms = []; cur = ''; pg = 0
        while True:
            q = f'{base}?event_ticker={ev}&limit=200' + (f'&cursor={urllib.parse.quote(cur)}' if cur else '')
            d = ka(q, Path(folder) / f'markets_{base.split("/")[0]}_{ev}_p{pg}.json', log)
            if not d or not d.get('markets'): break
            ms += d['markets']; cur = d.get('cursor') or ''; pg += 1
            if not cur: break
        if ms: return ms
    return []


def candles(series, tk, t0, t1, period, path, log):
    """historical endpoint first (settled markets), then live."""
    q = f'candlesticks?start_ts={int(t0)}&end_ts={int(t1)}&period_interval={period}'; p = Path(path); lv = p.with_name(p.stem + '_live.json')
    for f in (p, lv):
        if f.exists(): return json.loads(f.read_text('utf8'))
    d = ka(f'historical/markets/{tk}/{q}', p, log)
    return d if d is not None else ka(f'series/{series}/markets/{tk}/{q}', lv, log)


def fnum(x): return float('nan') if x in (None, '') else float(x)


def cl(c, k):
    z = c.get(k) or {}
    return fnum(z.get('close_dollars', z.get('close')))


def candle_rows(d):
    return sorted((c['end_period_ts'], cl(c, 'yes_bid'), cl(c, 'yes_ask'), cl(c, 'price'), fnum(c.get('volume_fp', c.get('volume')))) for c in d['candlesticks'])
