"""Follow-up (a): late-race (>= 75% distance) recalibration YES rule with fill / slippage / size-cap models. See late_rule/PROTOCOL.md."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ir9 import *            # imports r9 -> round9 write guard
from scipy.stats import beta as BETA
OUT = Path(__file__).resolve().parent
PAN = load_pkl(CACHE / 'panels.pkl'); P9 = PAN['P']; SETS = PAN['sets']
D26 = load26()
DELTAS = [0, .01, .02, .03, .05, .08, .10]
FILLS = ['i_next_ask', 'ii_ask+1c', 'ii_ask+2c', 'iii_size_cap']


def volume(d):
    """volume of the candle ending at each grid minute, per contract (0 if no candle); None if no file"""
    V = np.zeros((len(d['G']), len(d['AC']))); src = []
    for j, a in enumerate(d['AC']):
        if d['src'] == 'K25': fs = [DATA_DIR / 'k25' / f"c1_{d['event']}-{a}.json"]
        else:
            fs = [p for base in (REV / 'inrace_v3' / 'raw' / 'kalshi' / d['code'], DATA_DIR / 'k26' / d['code']) if base.exists()
                  for p in base.glob(f'candles1m_*-{a}*.json')]
        f = next((x for x in fs if x.exists()), None)
        if f is None: continue
        src.append(f.name)
        for c in json.loads(f.read_text(encoding='utf8'))['candlesticks']:
            v = c.get('volume', c.get('volume_fp')); k = np.searchsorted(d['G'], c['end_period_ts'])
            if k < len(d['G']) and d['G'][k] == c['end_period_ts'] and v not in (None, ''): V[k, j] = float(v)
    return V


DATA_DIR = HERE / 'data'


def bets(P, d, delta, fill='i_next_ask', V=None, stake=10.):
    out = []; T, J = P.shape
    for j in range(J):
        y = float(j == d['w'])
        for t in range(T - 1):
            if d['frac'][t] < .75: continue
            a = d['ask'][t, j]
            if not (np.isfinite(a) and .01 <= a <= .99): continue
            if P[t, j] - a - fee(a) > delta:
                a1 = d['ask'][t + 1, j]
                if not np.isfinite(a1): break
                s = {'ii_ask+1c': .01, 'ii_ask+2c': .02}.get(fill, 0.)
                px = round(a1 + s, 4)
                if px > .99 or px < .01: break                   # no fill -> no trade for this contract
                cost = px + fee(px); n = stake / cost
                if fill == 'iii_size_cap': n = min(n, V[t + 1, j])
                if n <= 0: break
                out.append(dict(race=d['code'], driver=d['AC'][j], t=t, frac=float(d['frac'][t]), p=float(P[t, j]), ask=float(a), fill=px, n=float(n), staked=float(n * cost),
                                win=y, pnl=float(n * (y - cost))))
                break
    return out


def summarise(B, races):
    per = [sum(b['pnl'] for b in B if b['race'] == c) for c in races]; n = len(B); k = int(sum(b['win'] for b in B))
    o = dict(pnl_per_race=boot(per), n_bets=n, wins=k, hit=k / n if n else None, staked=float(sum(b['staked'] for b in B)),
             pnl_per_dollar=float(sum(b['pnl'] for b in B) / sum(b['staked'] for b in B)) if n else None,
             worst_loss=float(min((b['pnl'] for b in B), default=0.)), mean_fill=float(np.mean([b['fill'] for b in B])) if n else None,
             breakeven_win=float(np.mean([b['fill'] + fee(b['fill']) for b in B])) if n else None, races_with_bets=len({b['race'] for b in B}))
    if n and n - k <= 2:
        o['cp95'] = [float(BETA.ppf(.025, k, n - k + 1)) if k > 0 else 0., float(BETA.ppf(.975, k + 1, n - k)) if k < n else 1.]
    return o


def main():
    res = {}
    # ---------------- delta on 2026 (expanding-window recalibration, 13 races)
    P26 = {}
    for i, c in enumerate(R18[5:], start=5):
        P26[c] = recal_forecast(D26[c], fit_recal([D26[x] for x in R18[:i]]))
    tot = {dl: sum(b['pnl'] for c in P26 for b in bets(P26[c], D26[c], dl)) for dl in DELTAS}
    best = max(tot, key=tot.get); delta = best if tot[best] > 0 else None
    res['delta_selection_2026'] = dict(total_pnl_by_delta=tot, chosen=delta, n_races=len(P26))
    print('2026 selection', {k: round(v, 2) for k, v in tot.items()}, 'chosen', delta, flush=True)
    if delta is None:
        res['note'] = 'best 2026 total P&L <= 0: rule makes no trades'; jdump(res, OUT / 'late_rule.json'); return
    res['ref_2026_13'] = summarise([b for c in P26 for b in bets(P26[c], D26[c], delta)], list(P26))
    # ---------------- test on 2025 with recalibration frozen on all 18 2026 races
    model = fit_recal([D26[c] for c in R18])
    res['tests'] = {}; allbets = {}
    for sn in ('K25_dry', 'K_all'):
        DS = [P9[k] for k in SETS[sn]]; races = [d['code'] for d in DS]; R = {}
        for d in DS:
            d['_P'] = recal_forecast(d, model); d['_V'] = volume(d)
        for fl in FILLS:
            B = [b for d in DS for b in bets(d['_P'], d, delta, fl, d['_V'])]; R[fl] = summarise(B, races); allbets[f'{sn}|{fl}'] = B
            if fl == 'iii_size_cap':
                full = {(b['race'], b['driver']): b for b in allbets[f'{sn}|i_next_ask']}
                R[fl]['share_of_stake_filled'] = float(sum(b['staked'] for b in B) / max(sum(full[(b['race'], b['driver'])]['staked'] for b in B if (b['race'], b['driver']) in full), 1e-9)) if B else None
                R[fl]['bets_with_zero_volume_skipped'] = len(allbets[f'{sn}|i_next_ask']) - len(B)
        fam = multi({fl: [sum(b['pnl'] for b in allbets[f'{sn}|{fl}'] if b['race'] == c) for c in races] for fl in FILLS})
        for fl in FILLS: R[fl]['holm'] = dict(p_holm=fam[fl]['p_holm'], verdict=fam[fl]['verdict'], verdict_raw=fam[fl]['verdict_raw'])
        res['tests'][sn] = R
        print('==', sn, len(races))
        for fl, o in R.items():
            print(f"  {fl:13s} $/race {fmt(o['pnl_per_race'], 2)} {o['holm']['verdict']} (Holm {o['holm']['p_holm']:.3f}) bets {o['n_bets']} wins {o['wins']} hit {o['hit']} $/$1 {o['pnl_per_dollar']} worst {o['worst_loss']:.2f} cp {o.get('cp95')} be {o['breakeven_win']} filled {o.get('share_of_stake_filled')}")
    res['bets'] = {k: v for k, v in allbets.items()}
    res['depth_note'] = 'Cached candles carry per-minute traded volume and open interest only; no order-book depth is available.'
    jdump(res, OUT / 'late_rule.json')
    for b in allbets['K25_dry|i_next_ask']: print('  bet', b['race'], b['driver'], round(b['frac'], 2), 'p', round(b['p'], 3), 'ask', b['ask'], 'fill', b['fill'], 'win', b['win'], 'pnl', round(b['pnl'], 2))


if __name__ == '__main__': main()
