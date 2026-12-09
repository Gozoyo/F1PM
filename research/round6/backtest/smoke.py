from engine import *
S = Strategy()
for nm, kw in [('full', {}), ('nogates', NOGATES), ('market', dict(kind='market', pole=False, **NOGATES)), ('loro', dict(inrace='loro'))]:
    rows, bl = S.run(**kw)
    print(nm, round(sum(r['pnl'] for r in rows), 2), 'final', round(rows[-1]['W0'] + rows[-1]['pnl'], 2), 'bets', len(bl), 'in', sum(r['nin'] for r in rows), 'hedges', sum(r['nhedge'] for r in rows))
