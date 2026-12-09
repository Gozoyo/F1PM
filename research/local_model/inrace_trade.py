"""Part 3.4: in-race rule on the winner market for Monza and Austin (simulation only; no orders are placed).
Signal: |model v2 - raw market mid| > 0.10 with the same sign at 3 consecutive whole minutes. Buy YES if the model is higher, NO if lower, at the ask of the NEXT
minute (fill delay). One trade per driver, 5 units of stake, whole contracts, exit at the bid of the last whole minute before the flag; taker fee both ways."""
import pickle, json
import numpy as np, pandas as pd
import common as C, inrace_mc as M, inrace_runs as I
from market_eval import order_fee
rows = []
PM = pickle.loads((C.R / 'data' / 'monza_v2_preds.pkl').read_bytes()); AZ = pickle.loads((C.AU / 'preds.pkl').read_bytes())
for c, z, win in (('ITA', PM[I.key('ITA', ('BEL', 'HUN', 'DUT'))], 'ANT'), ('UNIS', AZ['PR'][I.key('UNIS', AZ['TR'])], 'ANT')):
    G, AC = z['G'], z['AC']; q = I.quotes_1m(c, G, AC); bid, ask = q[..., 0], q[..., 1]; d = z['P'] - q.mean(2)
    for j, a in enumerate(AC):
        for k in range(2, len(G) - 2):
            s = np.sign(d[k, j])
            if not all(np.isfinite(d[k - i, j]) and abs(d[k - i, j]) > .10 and np.sign(d[k - i, j]) == s for i in range(3)): continue
            pr = round(float(ask[k + 1, j] if s > 0 else 1 - bid[k + 1, j]), 4); out = round(float(bid[-1, j] if s > 0 else 1 - ask[-1, j]), 4)
            if not 0 < pr < 1: continue
            n = int(5 / (pr + .07 * pr * (1 - pr)))
            if not n: continue
            f1 = order_fee(n, pr); f2 = order_fee(n, out) if out > 0 else 0.; y = int((a == win) == (s > 0))
            rows.append(dict(race=c, driver=a, side='YES' if s > 0 else 'NO', signal_utc=M.hm(G[k]), lap=z['info'][k][0], status=z['info'][k][1], p_model=float(z['P'][k, j]), mid=float(q[k, j].mean()), entry=pr, exit_bid=out, n=n, fees=f1 + f2, spread_entry=float(ask[k + 1, j] - bid[k + 1, j]),
                             pnl=n * (out - pr) - f1 - f2, pnl_if_held_to_settlement=n * (y - pr) - f1)); break
t = pd.DataFrame(rows); t.to_csv(C.R / 'inrace_trades.csv', index=False); pd.set_option('display.width', 250, 'display.max_columns', 30); print(t.round(3).to_string())
g = t.groupby('race').agg(trades=('pnl', 'size'), staked=('entry', lambda x: float((x * t.loc[x.index, 'n']).sum())), fees=('fees', 'sum'), pnl=('pnl', 'sum'), pnl_settle=('pnl_if_held_to_settlement', 'sum')); print(g.round(2).to_string())
