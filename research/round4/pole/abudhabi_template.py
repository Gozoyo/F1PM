"""Pre-registered Abu Dhabi 2026 T1 template (PROTOCOL.md part B). PRINTS ONLY - this script contains no order code and never trades.

Usage
  dry run on Qatar 2026 (cached data, history = races before Qatar):
      python -X utf8 abudhabi_template.py --dry-run QATA
  Abu Dhabi at T1 (quali end + 1 h) with your own CSVs:
      python -X utf8 abudhabi_template.py --quali quali.csv --prices prices.csv [--bankroll 1000]
        quali.csv : acr,position,gap[,team]   (gap = gap_to_leader in the driver's last quali segment, OpenF1 session_result style; pole 0)
        prices.csv: acr,bid,ask              (Kalshi KXF1RACE-ABUD26 yes bid / yes ask in dollars)
  or let it pull both (read-only public GETs: OpenF1 session_result/drivers, Kalshi markets):  --fetch
"""
import argparse, sys, math
from pcommon import *
import features as FT, pl as PL
import a4 as A4
KELLY = .25; CAP = .05; MIN_EDGE = .02; MAKER_MARGIN = .03


def target_weekend(code, q, team, T1, hist):
    """synthetic weekend dict for features.build (result = quali order as a placeholder; T1 features never read the target's result)"""
    o = sorted(q, key=lambda a: (q[a][0] or 99, q[a][1]))
    return dict(code=code, year=2026, circuit=code, ck=0, T1=T1, rstart=T1 + 3600, rknown=T1 + 7200, qknown=T1 - 3600, sprint=False, q=q, qteam=team, qac={a: a for a in q},
                res={a: k + 1 for k, a in enumerate(o)}, rteam=team, grid={}, wet=0., rp={}, lr={}, fp=None, qbest=np.nan)   # qbest only feeds post-race history


def df4(hist, tw):
    D = FT.build(hist + [tw]); th = PL.fit(D[:-1], PL.SPEC['DF4']); r = D[-1]; return r['ac'], PL.soft(PL.util(th, r, PL.SPEC['DF4'])), r


def kelly(q, c):
    cost = c + fee(c); e = q - cost; return e, (KELLY * e / (1 - cost) if e > MIN_EDGE else 0.)


def maker(q, bid, ask):
    if not np.isfinite(ask): ask = 1.
    for L in np.arange(round(ask * 100) - 1, 0, -1) / 100:
        if q - L - fee(L) >= MAKER_MARGIN: return L if (not np.isfinite(bid) or L >= bid) else None
    return None


def run(code, quali, team, prices, T1, hist, bankroll, truth=None):
    q = {a: (int(p), float(g), np.nan) for a, (p, g) in quali.items()}
    ac, pdf, row = df4(hist, target_weekend(code, q, team, T1, hist))
    mid = np.array([(prices[a][0] + prices[a][1]) / 2 if a in prices and np.isfinite(prices[a][0] + prices[a][1]) and sum(prices[a]) > 0 else .0005 for a in ac])
    pa = add_devig(mid); pool = PL.soft(.5 * np.log(pa) + .5 * np.log(pdf))
    past = [quali_order(w).index(winner(w)) if winner(w) in quali_order(w) else len(quali_order(w)) - 1 for w in hist]
    g, _ = A4.grid_prior(past, len(ac)); lam = 0.
    try:   # A4 nested choice: lambda with the best mean linear-shrink LL over all earlier races with Kalshi T1 prices (2025 + 2026)
        R4 = pd.read_csv(P / 'a4_per_race.csv'); hc = {w['code'] for w in hist}; R4 = R4[R4.code.isin(hc)]
        if len(R4) >= 5: lam = float(A4.LAMS[int(np.argmin([R4[f'lin{l}'].mean() for l in A4.LAMS]))])
    except Exception as e: print('shrink lambda unavailable:', e)
    ps = (1 - lam) * pa + lam * g
    rows = []
    for k, a in enumerate(ac):
        bid, ask = prices.get(a, (np.nan, np.nan)); qk = pool[k]
        ey, fy = kelly(qk, ask) if np.isfinite(ask) and 0 < ask < 1 else (np.nan, 0.)
        en, fn = kelly(1 - qk, 1 - bid) if np.isfinite(bid) and 0 < bid < 1 else (np.nan, 0.)
        rows.append(dict(slot=k + 1, drv=a, gap=row['gapv'][k], DF4=pdf[k], mkt_add=pa[k], pool=qk, shrink=ps[k], bid=bid, ask=ask, edge_yes=ey, edge_no=en, f_yes=fy, f_no=fn, maker_bid=maker(qk, bid, ask)))
    T = pd.DataFrame(rows); tot = T.f_yes.sum() + T.f_no.sum(); sc = min(1., CAP / tot) if tot > 0 else 1.
    T['stake_yes'] = T.f_yes * sc * bankroll; T['stake_no'] = T.f_no * sc * bankroll
    T['n_yes'] = [math.floor(s / (c + fee(c))) if s > 0 else 0 for s, c in zip(T.stake_yes, T.ask)]; T['n_no'] = [math.floor(s / ((1 - b) + fee(1 - b))) if s > 0 else 0 for s, b in zip(T.stake_no, T.bid)]
    pd.set_option('display.width', 220, 'display.max_columns', 30)
    show = T[['slot', 'drv', 'gap', 'DF4', 'mkt_add', 'pool', 'shrink', 'bid', 'ask', 'edge_yes', 'edge_no', 'stake_yes', 'n_yes', 'stake_no', 'n_no', 'maker_bid']].copy()
    print(f'\n=== {code} T1 template  (bankroll {bankroll:.0f}; 1/4 Kelly, cap {CAP:.0%} per race, fee 0.07c(1-c), min edge {MIN_EDGE}; shrink λ={lam} info only) ===')
    print(f'Kalshi overround (sum of mids) = {mid.sum():.3f};  Kelly scale applied = {sc:.3f};  total stake = {T.stake_yes.sum() + T.stake_no.sum():.2f}')
    print(show[(show.slot <= 10) | (show.stake_yes > 0) | (show.stake_no > 0)].round(3).to_string(index=False))
    print('decision prob = pool (0.5/0.5 log pool of DF4 and mkt_add). maker_bid = highest cent limit < ask with pool - L - fee >= 0.03 and >= current bid (YES side only).')
    print('NO ORDERS ARE PLACED BY THIS SCRIPT.')
    if truth: print(f'[dry run only] actual winner: {truth}')
    return T, lam


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--dry-run'); ap.add_argument('--quali'); ap.add_argument('--prices'); ap.add_argument('--fetch', action='store_true'); ap.add_argument('--bankroll', type=float, default=1000.)
    a = ap.parse_args(); W, _ = DT.load()
    if a.dry_run:
        i = [w['code'] for w in W].index(a.dry_run); w = W[i]; hist = W[:i]
        quali = {d: (v[0] or 99, v[1] if np.isfinite(v[1]) else 5.) for d, v in w['q'].items()}
        for d, v in quali.items():
            if quali[d][0] == 1: quali[d] = (1, 0.)
        _, K, EV = load_all(); qq = Quotes(K).at(EV[w['code']]['KXF1RACE'], w['T1']); prices = {d: (v[0], v[1]) for d, v in qq.items()}
        T, lam = run(w['code'], quali, w['qteam'], prices, w['T1'], hist, a.bankroll, truth=winner(w))
        R2 = pickle.loads((R2F / 'preds.pkl').read_bytes()); j = [r['code'] for r in R2['D']].index(w['code']); ref = dict(zip(R2['D'][j]['ac'], R2['PR']['DF4'][j]))
        dmax = max(abs(ref[d] - p) for d, p in zip(T.drv, T.DF4)); print(f'check vs round2 rolling DF4 for {w["code"]}: max |diff| = {dmax:.2e}')
        T.to_csv(P / f'template_dryrun_{w["code"]}.csv', index=False); jdump(P / f'template_dryrun_{w["code"]}.json', dict(check_df4_maxdiff=dmax, lam=lam, table=T.to_dict('records')))
        return
    if a.fetch:
        sys.path.insert(0, str(REV / 'local_model')); import net as N, time
        L = P / 'cache' / 'fetch_log_abud.jsonl'; stamp = time.strftime('%Y%m%dT%H%M%S', time.gmtime())
        S = N.of('sessions?year=2026&session_name=Qualifying', P / 'cache' / 'abud' / f'sessions_{stamp}.json', L); s = sorted(S, key=lambda z: z['date_start'])[-1]; print('quali session', s['session_key'], s.get('circuit_short_name'), s['date_end'])
        qr = N.of(f'session_result?session_key={s["session_key"]}', P / 'cache' / 'abud' / f'qres_{stamp}.json', L); dr = N.of(f'drivers?session_key={s["session_key"]}', P / 'cache' / 'abud' / f'drivers_{stamp}.json', L)
        ac = {x['driver_number']: x['name_acronym'] for x in dr}; Qd = DT.quali(qr); quali = {ac[d]: (v[0] or 99, (0. if v[0] == 1 else (v[1] if np.isfinite(v[1]) else 5.))) for d, v in Qd.items() if d in ac}
        team = {ac[x['driver_number']]: DT.LINE.get(x['team_name'], x['team_name']) for x in dr}
        m = N.ka('markets?event_ticker=KXF1RACE-ABUD26&limit=200', P / 'cache' / 'abud' / f'kalshi_{stamp}.json', L)['markets']
        prices = {x['ticker'].rsplit('-', 1)[1]: (float(x.get('yes_bid_dollars') or 0), float(x.get('yes_ask_dollars') or 1)) for x in m}
        T1 = DT.ep(s['date_end']) + 3600
    else:
        qd = pd.read_csv(a.quali); pr = pd.read_csv(a.prices); last = W[-1]['qteam']
        quali = {r.acr: (int(r.position), float(r.gap)) for r in qd.itertuples()}; team = {r.acr: (getattr(r, 'team', None) or last.get(r.acr, 'UNK')) for r in qd.itertuples()}
        prices = {r.acr: (float(r.bid), float(r.ask)) for r in pr.itertuples()}; T1 = W[-1]['rknown'] + 86400
    T, _ = run('ABUD', quali, team, prices, T1, W, a.bankroll); T.to_csv(P / 'template_ABUD_output.csv', index=False)


if __name__ == '__main__': main()
