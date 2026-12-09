"""STEP 0: polite public GETs (no auth) with raw JSON cache + fetch log under round9/data."""
from r9 import *
import urllib.request, urllib.parse, hashlib, time, datetime
DATA = HERE / 'data'; DATA.mkdir(exist_ok=True)
LOG = DATA / 'fetch_log.jsonl'
H = {'User-Agent': 'research-client/1.0', 'Accept': 'application/json'}


def get(url, fname, sleep=.3, force=False):
    f = DATA / fname
    if f.exists() and not force: return json.loads(f.read_text(encoding='utf8'))
    st = None; body = b''
    for k in range(4):
        try:
            r = urllib.request.urlopen(urllib.request.Request(url, headers=H), timeout=40); st = r.status; body = r.read(); break
        except urllib.error.HTTPError as e:
            st = e.code; body = b''
            if e.code in (429, 500, 502, 503): time.sleep(2 * (k + 1)); continue
            break
        except Exception as e:
            st = repr(e)[:100]; time.sleep(2 * (k + 1))
    time.sleep(sleep)
    with open(LOG, 'a') as fh:
        fh.write(json.dumps(dict(file=fname, url=url, status=st, utc=datetime.datetime.utcnow().strftime('%Y-%m-%dT%H:%M:%SZ'), sha256=hashlib.sha256(body).hexdigest(), bytes=len(body))) + '\n')
    if st != 200: return None
    f.parent.mkdir(parents=True, exist_ok=True); f.write_bytes(body)
    try: return json.loads(body)
    except Exception: return None


K = 'https://api.elections.kalshi.com/trade-api/v2'


def kalshi25():
    MAP = json.loads((REV / 'round4' / 'pole' / 'cache' / 'k25_mapping.json').read_text(encoding='utf8'))
    LAPS = {r['meta']['code']: r for r in load_pkl(REV / 'round7' / 'cache' / 'laps.pkl')}
    rep = {}
    for ev, m in MAP.items():
        code = m['code']
        if code not in LAPS: rep[ev] = 'no lap table'; print(ev, code, 'NO LAPS'); continue
        T0r = LAPS[code]['T0']; T0 = int(T0r if np.isfinite(T0r) else LAPS[code]['rows'][0]['t'] - 95); s, e = T0 - 1800, T0 + 9000
        mk = json.loads((REV / 'round4' / 'pole' / 'cache' / 'k25' / f'markets_historical_{ev}_p0.json').read_text(encoding='utf8'))['markets']
        ok = 0
        for x in mk:
            t = x['ticker']
            j = get(f'{K}/historical/markets/{t}/candlesticks?start_ts={s}&end_ts={e}&period_interval=1', f'k25/c1_{t}.json')
            if j and j.get('candlesticks'): ok += 1
        rep[ev] = dict(code=code, n_markets=len(mk), n_with_1m=ok, T0=T0)
        print(ev, code, len(mk), 'with 1m candles', ok, flush=True)
    # series endpoint check (recorded only)
    t = list(MAP)[0]
    j = get(f'{K}/series/KXF1RACE/markets/{t}-VER/candlesticks?start_ts=0&end_ts=1&period_interval=1', 'k25/series_check.json')
    rep['_series_endpoint_ok'] = j is not None
    jdump(rep, DATA / 'k25_report.json')


G = 'https://gamma-api.polymarket.com'; C = 'https://clob.polymarket.com'


def poly_events():
    seen = {}
    for q in ['Grand Prix Winner', 'F1 Grand Prix Winner', 'Grand Prix winner 2024', 'Grand Prix winner 2026', 'F1 GP winner']:
        for page in (1, 2, 3):
            j = get(f'{G}/public-search?q={urllib.parse.quote(q)}&limit_per_type=50&page={page}&events_status=all', f'pm/search_{q.replace(" ", "_")}_{page}.json')
            if not j: break
            for e in j.get('events', []) or []:
                ttl = (e.get('title') or '').lower()
                if 'grand prix' in ttl and 'winner' in ttl and not any(w in ttl for w in ('indy', 'detroit', 'motogp', 'chevrolet', 'nascar', 'constructor', 'driver champ', 'pole', 'podium', 'fastest')):
                    seen[e['slug']] = dict(slug=e['slug'], title=e.get('title'), end=e.get('endDate'), id=e.get('id'))
    for tag in ('f1', 'formula-1', 'formula1'):
        for off in range(0, 600, 100):
            j = get(f'{G}/events?tag_slug={tag}&limit=100&offset={off}&closed=true', f'pm/tag_{tag}_{off}.json')
            if not j: break
            for e in j:
                ttl = (e.get('title') or '').lower()
                if 'grand prix' in ttl and 'winner' in ttl and not any(w in ttl for w in ('indy', 'detroit', 'motogp', 'chevrolet', 'nascar', 'pole', 'podium', 'fastest')):
                    seen[e['slug']] = dict(slug=e['slug'], title=e.get('title'), end=e.get('endDate'), id=e.get('id'))
            if len(j) < 100: break
    print('PM events', len(seen)); jdump(seen, DATA / 'pm_events_index.json'); return seen


def poly_event_detail(slug):
    j = get(f'{G}/events?slug={slug}', f'pm/event_{slug}.json')
    return j[0] if j else None


def poly_hist(token, s, e, tag):
    return get(f'{C}/prices-history?market={token}&startTs={s}&endTs={e}&fidelity=1', f'pm/ph_{tag}_{token[-12:]}_{s}.json', sleep=.25)


if __name__ == '__main__':
    if 'k' in sys.argv[1:]: kalshi25()
    if 'p' in sys.argv[1:]: poly_events()


def surname_ac(name):
    import unicodedata
    n = unicodedata.normalize('NFKD', name).encode('ascii', 'ignore').decode().strip()
    if 'zhou' in n.lower(): return 'ZHO'
    parts = n.split()
    return parts[-1][:3].upper() if parts else None


def poly_all():
    idx = json.loads((DATA / 'pm_events_index.json').read_text(encoding='utf8'))
    LAPS = {r['meta']['code']: r for r in load_pkl(REV / 'round7' / 'cache' / 'laps.pkl')}
    D = load_pkl(REV / 'round2' / 'form' / 'preds.pkl')['D']; T1 = {d['code']: float(d['T1']) for d in D}
    races = []
    for c, r in LAPS.items():
        T0 = r['T0'] if np.isfinite(r['T0']) else r['rows'][0]['t'] - 95
        races.append((c, float(T0)))
    out = {}
    for slug, e in idx.items():
        ttl = e['title'].lower()
        if 'sprint' in ttl or 'f2' in ttl or 'moto' in ttl or 'cycl' in ttl or 'melodi' in ttl or not e['end']: continue
        end = datetime.datetime.fromisoformat(e['end'].replace('Z', '+00:00')).timestamp()
        import re
        mm = re.search(r'(\d{4}-\d{2}-\d{2})$', slug)
        if mm: end = datetime.datetime.fromisoformat(mm.group(1) + 'T23:59:00+00:00').timestamp()   # slug carries the race date (fix, see Errors)
        cand = [(c, T0) for c, T0 in races if -2 * 86400 <= end - T0 <= 9 * 86400]
        if not cand: print('NO RACE', slug); continue
        c, T0 = min(cand, key=lambda z: abs(end - z[1]))
        if c == 'UNIS': print('LOCKED, skip', slug); continue
        ev = poly_event_detail(slug)
        if not ev: continue
        mk = []
        for m in ev['markets']:
            nm = m.get('groupItemTitle') or m.get('question'); toks = json.loads(m.get('clobTokenIds') or '[]')
            if not toks: continue
            ac = surname_ac(nm) if nm and 'other' not in nm.lower() and 'field' not in nm.lower() else 'OTHER'
            yes = toks[json.loads(m.get('outcomes', '["Yes","No"]')).index('Yes')] if 'Yes' in m.get('outcomes', '') else toks[0]
            h = poly_hist(yes, int(T0) - 1800, int(T0) + 9000, slug)
            h1 = poly_hist(yes, int(T1[c]) - 7200, int(T1[c]) + 600, slug) if c in T1 else None
            mk.append(dict(name=nm, ac=ac, token=yes, outcomePrices=m.get('outcomePrices'), closed=m.get('closed'), n_race=len(h['history']) if h else None, n_t1=len(h1['history']) if h1 else None))
        out[slug] = dict(code=c, T0=T0, T1=T1.get(c), title=e['title'], markets=mk)
        print(slug, '->', c, len(mk), 'race pts', sum((x['n_race'] or 0) > 0 for x in mk), 'T1 pts', sum((x['n_t1'] or 0) > 0 for x in mk), flush=True)
    jdump(out, DATA / 'pm_report.json')


if __name__ == '__main__' and 'pa' in sys.argv[1:]: poly_all()
