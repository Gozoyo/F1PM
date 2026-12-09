"""Collect sub-results into results.json with the protocol verdicts for A1 P&L cells."""
from pcommon import *
A = json.loads((P / 'a1a2_results.json').read_text('utf8')); T = pd.DataFrame(A['A1'])


def v_pnl(role, time):
    z = {s: T[(T.set == s) & (T.role == role) & (T.time == time)].iloc[0] for s in ('2026', '2025', 'pooled')}
    same = np.sign(z['2026'].pnl) == np.sign(z['2025'].pnl); d = 'buy profitable' if z['pooled'].pnl > 0 else 'buy loses'
    if (z['pooled'].pnl_lo > 0 or z['pooled'].pnl_hi < 0) and same: return f'strong ({d})'
    if any(z[s].pnl_lo > 0 or z[s].pnl_hi < 0 for s in z): return f'medium ({d})'
    if same: return f'weak ({d})'
    return 'none'


V = {f'{r}@{t}': v_pnl(r, t) for r in ('pole', 'P2', 'front') for t in ('T1', 'T1+12h', 'start-1h', 'start')}
out = dict(protocol='PROTOCOL.md', A1_pnl_verdicts=V, A1=A, A3=json.loads((P / 'a3_results.json').read_text('utf8')), A4=json.loads((P / 'a4_results.json').read_text('utf8')),
           B_dryrun_QATA=json.loads((P / 'template_dryrun_QATA.json').read_text('utf8')))
jdump(P / 'results.json', out); print(json.dumps(V, indent=1))
