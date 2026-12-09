"""A3: small-gap (P1-P2 quali gap < 0.15 s) races, descriptive. See PROTOCOL.md."""
from pcommon import *
GAP = .15


def rdir(c):
    if c == 'ITA': return REV / 'monza_inrace' / 'raw'
    for b in (DT.RAW / 'b' / c, DT.AU / 'b' / c, DT.BM / 'b' / c):
        if (b / 'session_result.json').exists(): return b
    return None


def ld(d, n):
    p = d / n
    return DT.jl(p) if p.exists() else None


def race_facts(c):
    d = rdir(c); o = dict(dir=str(d))
    drv = ld(d, 'drivers.json'); num = {x['driver_number']: x['name_acronym'] for x in drv}; o['num'] = num
    laps = ld(d, 'laps.json') or []; pos = ld(d, 'position.json'); rc = ld(d, 'race_control.json') or []; st = ld(d, 'stints.json') or []
    # position at the end of lap 1 = last position record <= the driver's lap-2 start
    l2 = {num.get(l['driver_number']): DT.ep(l['date_start']) for l in laps if l['lap_number'] == 2 and l.get('date_start')}
    p1 = {}
    if pos:
        P_ = sorted(((DT.ep(x['date']), num.get(x['driver_number']), x['position']) for x in pos), key=lambda z: z[0])
        for a, t in l2.items():
            v = [p for tt, aa, p in P_ if aa == a and tt <= t + 1]
            if v: p1[a] = v[-1]
    o['lap1'] = p1; o['has_position'] = pos is not None
    ev = []
    for x in rc:
        m = (x.get('message') or '').upper(); cat = x.get('category') or ''
        if 'VIRTUAL SAFETY CAR DEPLOYED' in m: ev.append(('VSC', x.get('lap_number')))
        elif 'SAFETY CAR DEPLOYED' in m: ev.append(('SC', x.get('lap_number')))
        elif x.get('flag') == 'RED' or m.startswith('RED FLAG'): ev.append(('RED', x.get('lap_number')))   # not 'CHEQUERED FLAG' / 'RED FLAG INFRINGEMENT'
    seen = []; [seen.append(e) for e in ev if e not in seen]; o['neutral'] = seen
    stn = {}
    for s in st: stn.setdefault(num.get(s['driver_number']), []).append((s['stint_number'], s['compound']))
    o['stints'] = {a: [c for _, c in sorted(v)] for a, v in stn.items()}
    return o


def main():
    W, _ = DT.load(); out = []; ctx = []
    for i, w in enumerate(W):
        g = gap12(w); o = quali_order(w); win = winner(w); wslot = o.index(win) + 1 if win in o else None
        ctx.append(dict(code=w['code'], year=w['year'], gap12=g, pole_won=int(win == o[0]), p2_won=int(win == o[1]), wslot=wslot))
        if w['year'] != 2026 or not (g < GAP): continue
        f = race_facts(w['code']); pole, p2 = o[0], o[1]; prev = W[i - 1]['res'] if i else {}
        lr = w['lr']; lrrank = {a: k + 1 for k, a in enumerate(sorted(lr, key=lambda a: lr[a][0]))}
        res = w['res']; tm = w['qteam']
        out.append(dict(code=w['code'], gap12=round(g, 3), pole=pole, P2=p2, winner=win, winner_slot=wslot, P3=o[2],
                        pole_finish=res.get(pole), P2_finish=res.get(p2), pole_lap1=f['lap1'].get(pole), P2_lap1=f['lap1'].get(p2), winner_lap1=f['lap1'].get(win),
                        neutral=';'.join(f'{a}@L{b}' for a, b in f['neutral']) or '-', pole_stints='-'.join(c[0] for c in f['stints'].get(pole, [])), winner_stints='-'.join(c[0] for c in f['stints'].get(win, [])),
                        teammates_pole_P2=tm.get(pole) == tm.get(p2), winner_teammate_of_pole=tm.get(win) == tm.get(pole) and win != pole,
                        fp=w['fp'], lr_pole=lr.get(pole, (np.nan,))[0], lr_P2=lr.get(p2, (np.nan,))[0], lr_winner=lr.get(win, (np.nan,))[0], lr_rank_pole=lrrank.get(pole), lr_rank_P2=lrrank.get(p2), lr_rank_winner=lrrank.get(win),
                        prev_pole=prev.get(pole), prev_P2=prev.get(p2), prev_winner=prev.get(win), wet=round(w['wet'], 2)))
    T = pd.DataFrame(out)
    def flag(r, k):
        if r.winner == r.pole: return None
        if k == 'lr': return bool(np.isfinite(r.lr_winner) and np.isfinite(r.lr_pole) and r.lr_winner < r.lr_pole)
        return bool(r.prev_winner and (not r.prev_pole or r.prev_winner < r.prev_pole))
    T['flag_longrun'] = [flag(r, 'lr') for r in T.itertuples()]; T['flag_prev'] = [flag(r, 'prev') for r in T.itertuples()]
    # would the same flags have fired falsely in small-gap races the pole won? (P2 better long run / P2 ahead last race)
    T['P2_better_longrun'] = [bool(np.isfinite(r.lr_P2) and np.isfinite(r.lr_pole) and r.lr_P2 < r.lr_pole) for r in T.itertuples()]
    T['P2_ahead_prev'] = [bool(r.prev_P2 and (not r.prev_pole or r.prev_P2 < r.prev_pole)) for r in T.itertuples()]
    T.to_csv(P / 'a3_small_gap_2026.csv', index=False)
    C = pd.DataFrame(ctx); C['small'] = C.gap12 < GAP
    ctxs = C.groupby(['year', 'small']).agg(n=('code', 'size'), pole_win=('pole_won', 'mean'), p2_win=('p2_won', 'mean')).reset_index()
    lost = T[T.winner != T.pole]
    summ = dict(n_small_2026=len(T), pole_won=int((T.winner == T.pole).sum()), P2_won=int((T.winner == T.P2).sum()), other=int(((T.winner != T.pole) & (T.winner != T.P2)).sum()),
                n_lost=len(lost), lost_flag_longrun=int(lost.flag_longrun.sum()), lost_flag_prev=int(lost.flag_prev.sum()),
                won_but_P2_better_longrun=int(T[T.winner == T.pole].P2_better_longrun.sum()), won_but_P2_ahead_prev=int(T[T.winner == T.pole].P2_ahead_prev.sum()),
                lost_P2_better_longrun=int(lost.P2_better_longrun.sum()), lost_P2_ahead_prev=int(lost.P2_ahead_prev.sum()),
                lost_pole_lost_lap1=int((lost.pole_lap1 > 1).sum()), won_pole_lost_lap1=int((T[T.winner == T.pole].pole_lap1 > 1).sum()),
                context=ctxs.to_dict('records'))
    jdump(P / 'a3_results.json', dict(summary=summ, races=T.to_dict('records')))
    pd.set_option('display.width', 300, 'display.max_columns', 50); print(T.T.to_string()); print(json.dumps(summ, indent=1, default=float))


if __name__ == '__main__': main()
