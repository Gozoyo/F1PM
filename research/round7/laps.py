"""Lap tables for all races with OpenF1 lap data (2023-2025 history caches + 2026 races, Austin locked) and per-race track statistics."""
from r7 import *
import json
sys.path.insert(0, str(REV / 'inrace_v3' / 'core'))
import panel as Q            # read-only: loadX reads raw OpenF1 files / existing caches
from panel import M
import hist as H
NINE = M.NINE
pr = load_pkl(REV / 'round2' / 'form' / 'preds.pkl'); D = pr['D']; CIRC26 = {d['code']: d['circuit'] for d in D if d['year'] == 2026}
W, _ = load_pkl(REV / 'round2' / 'form' / 'cache' / 'weekends.pkl'); WIN = {}
for w in W: WIN[w['code']] = [a for a, v in w['res'].items() if v == 1][0]


def race_list():
    L = []
    for z in H.list_races():
        if not z['ok']: continue
        L.append(dict(id=z['id'], year=z['year'], circuit=z['circuit'], date=z['date'], wet=z['wet'], src='hist', code=f'{z["year"]}_{z["circuit"]}'))
    wk = json.loads((Q.RAW / 'weekends_2026.json').read_text())
    for c in CIRC26:
        if c == 'UNIS': continue
        L.append(dict(id=c, year=2026, circuit=CIRC26[c], date=wk[c]['Race'].get('date_start', '') if isinstance(wk[c].get('Race'), dict) else '', wet=None, src='2026', code=c))
    return L


def loadX(z): return H.loadX(z['id']) if z['src'] == 'hist' else Q.loadX(z['id'])


def table(X):
    """per-lap arrays (laps 1..final)"""
    DN = X['DN']; ix = X['IX']; nd = len(DN)
    E = {}; S = {}; DUR = {}
    for l in X['laps']:
        if l['e'] < NINE: E[(l['d'], l['n'])] = l['e']; S[(l['d'], l['n'])] = l['s']; DUR[(l['d'], l['n'])] = l['dur']
    final = max(n for (_, n) in E)
    pitn = {}
    for p in X['pit']: pitn.setdefault(p['d'], set()).add(p['n'])
    st = sorted(X['stints'], key=lambda s: s['ls'])
    ng = M.nongreen(X, NINE)
    rows = []
    for n in range(1, final + 1):
        done = sorted([(E[(d, n)], d) for d in DN if (d, n) in E])
        if len(done) < 2: continue
        order = [d for _, d in done]; L, P2 = order[0], order[1]; tL = E[(L, n)]
        def tyre(d):
            s = [x for x in st if x['d'] == d and x['ls'] <= n]
            if not s: return None, 0, 1
            age = s[-1]['a0'] + n - s[-1]['ls']; used = {x['c'] for x in s}; return s[-1]['c'], age, int(len(used) < 2)
        cL, aL, oL = tyre(L); c2, a2, o2 = tyre(P2)
        sL = S.get((L, n), tL - 90); green = not any(a < tL and b > sL for a, b in ng)
        rows.append(dict(n=n, order=order, leader=L, p2=P2, gap=float(E[(P2, n)] - tL), ageL=aL, age2=a2, owedL=oL, owed2=o2, stat=M.stat_at(X, tL), t=tL, green=green,
                         pitL=int(n in pitn.get(L, ()) or (n - 1) in pitn.get(L, ())), pit2=int(n in pitn.get(P2, ()) or (n - 1) in pitn.get(P2, ()))))
    return rows, final, E, S, DUR, pitn, ng


def track_stats(X, rows, final, E, S, DUR, pitn, ng):
    """passes, pit loss, SC/VSC deployments per lap, degradation slope"""
    passes = 0
    for a, b in zip(rows, rows[1:]):
        if not b['green'] or a['n'] < 1: continue
        n1 = b['n']; ok = [d for d in a['order'] if d in b['order'] and not (pitn.get(d, set()) & {a['n'], n1})]
        ra = {d: k for k, d in enumerate(a['order'])}; rb = {d: k for k, d in enumerate(b['order'])}
        for i in range(len(ok)):
            for j in range(i + 1, len(ok)):
                x, y = ok[i], ok[j]
                if (ra[x] - ra[y]) * (rb[x] - rb[y]) < 0: passes += 1
    def clean(d, n):
        return (d, n) in DUR and DUR[(d, n)] and n > 1 and n not in pitn.get(d, ()) and (n - 1) not in pitn.get(d, ()) and not any(a < E[(d, n)] and b > S[(d, n)] for a, b in ng)
    losses = []
    for p in X['pit']:
        d, n = p['d'], p['n']
        if p['lane'] > 60 or n <= 1 or (d, n) not in DUR or (d, n + 1) not in DUR or not DUR[(d, n)] or not DUR[(d, n + 1)]: continue
        if any(a < E[(d, n + 1)] and b > S[(d, n)] for a, b in ng): continue
        ref = [DUR[(d, k)] for k in range(n - 5, n + 7) if k not in (n, n + 1) and clean(d, k)]
        if len(ref) >= 3: losses.append(DUR[(d, n)] + DUR[(d, n + 1)] - 2 * float(np.median(ref)))
    dep = sum(1 for (t, s), (t0, s0) in zip(X['status'][1:], X['status'][:-1]) if s in ('SC', 'VSC') and s0 != s)
    deps_sc = sum(1 for (t, s), (t0, s0) in zip(X['status'][1:], X['status'][:-1]) if s == 'SC' and s0 != s)
    slopes = []
    st = sorted(X['stints'], key=lambda s: (s['d'], s['ls']))
    for k, s in enumerate(st):
        nxt = [x['ls'] for x in st if x['d'] == s['d'] and x['ls'] > s['ls']]; end = min(nxt) - 1 if nxt else final
        z = [(n, DUR[(s['d'], n)]) for n in range(s['ls'] + 1, end + 1) if clean(s['d'], n)]
        if len(z) < 8: continue
        md = np.median([v for _, v in z]); z = [(n, v) for n, v in z if abs(v / md - 1) < .02]
        if len(z) < 8: continue
        x = np.array([n for n, _ in z], float); y = np.array([v for _, v in z]); slopes.append(float(np.polyfit(x, y, 1)[0]))
    return dict(passes=passes, pit_loss=float(np.median(losses)) if losses else None, n_pit=len(losses), scvsc_per_lap=dep / final, sc_per_lap=deps_sc / final,
                n_scvsc=dep, deg=float(np.median(slopes)) if slopes else None, n_stints=len(slopes))


def build():
    f = CACHE / 'laps.pkl'
    if f.exists(): return load_pkl(f)
    out = []
    for z in race_list():
        try:
            X = loadX(z)
        except Exception as e:
            print('SKIP', z['id'], repr(e)[:200]); continue
        rows, final, E, S, DUR, pitn, ng = table(X)
        acr = dict(zip(X['DN'], X['AC']))
        for r in rows:
            r['leader'] = acr[r['leader']]; r['p2'] = acr[r['p2']]; r['order'] = [acr[d] for d in r['order']]
        if z['wet'] is None:
            st = [s for s in M.JJ(Q.M.DIR[z['id']] / 'stints.json')] if z['id'] in Q.M.DIR else []
            z['wet'] = sum(s['compound'] in ('INTERMEDIATE', 'WET') for s in st) / max(1, len(st))
        ts = track_stats(X, rows, final, E, S, DUR, pitn, ng)
        win = WIN.get(z['code'])
        out.append(dict(meta=z, NL=X['NL'], final=final, rows=rows, stats=ts, winner=win, leader_last=rows[-1]['leader'], T0=X['T0'], qbest=X['qbest']))
        print(z['id'], z['circuit'], 'laps', final, 'NL', X['NL'], 'wet %.2f' % z['wet'], 'win', win, 'lastleader', rows[-1]['leader'], ts, flush=True)
    f.write_bytes(pickle.dumps(out)); return out


if __name__ == '__main__':
    o = build(); print('races', len(o), 'leader_last != winner:', [(r['meta']['id'], r['leader_last'], r['winner']) for r in o if r['leader_last'] != r['winner']])
