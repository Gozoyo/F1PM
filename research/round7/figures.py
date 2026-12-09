"""Round 7 figures (white background, labelled axes with units)."""
from r7 import *
import json
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
C = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2']
plt.rcParams.update({'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white', 'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': .6, 'axes.edgecolor': '#666666', 'axes.titlesize': 11})
J = lambda n: json.loads((HERE / n).read_text())
LAB = dict(uniform='Uniform', slot_rate='Grid-slot win rates', grid_softmax='Grid softmax (1 par.)', elo_driver='Elo driver', elo_team='Elo team', elo_driver_team='Elo driver+team',
           PL_B0='Plackett–Luce B0', DF4='DF4 (PL + form)', XGB='XGBoost', kalshi_add='Kalshi additive', kalshi_prop='Kalshi proportional', pool_DF4_mkt='Pool DF4 + Kalshi')


def figA():
    A = J('partA.json'); fig, ax = plt.subplots(1, 2, figsize=(10, 4.6), sharex=True)
    for a, s, t in ((ax[0], '82', '82 rolling races 2023–26 (no market)'), (ax[1], '46', '46 races with Kalshi (2025–26)')):
        T = A['tables'][s]; ms = [m for m in T if m != 'uniform']; ms.sort(key=lambda m: -T[m]['ll']['mean'])
        for k, m in enumerate(ms):
            o = T[m]['ll']; col = C[1] if m.startswith('kalshi') or m.startswith('pool') else (C[0] if m in ('DF4', 'XGB', 'PL_B0') else '#8a8a8a')
            a.plot([o['lo'], o['hi']], [k, k], color=col, lw=2); a.plot(o['mean'], k, 'o', color=col, ms=7)
        a.set_yticks(range(len(ms))); a.set_yticklabels([LAB[m] for m in ms]); a.set_title(t); a.set_xlabel('Winner log loss (nats, lower is better)')
        a.axvline(T['uniform']['ll']['mean'], color='#bbbbbb', ls=':')
    ax[0].text(.98, .02, 'uniform = %.2f' % A['tables']['82']['uniform']['ll']['mean'], transform=ax[0].transAxes, ha='right', fontsize=8, color='#666666')
    fig.suptitle('Part A — pre-race benchmarks at T1: mean with 95% race-bootstrap CI', fontsize=11); fig.tight_layout(); fig.savefig(HERE / 'figA_benchmarks.png', dpi=200); plt.close(fig)


def figB1():
    Z = load_pkl(CACHE / 'partB_curves.pkl'); C_ = Z['C']; E = Z['EDGES']; x = (E[:-1] + E[1:]) / 2
    import partB as PB
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for a, who, t in ((ax[0], 'winner', 'Eventual winner'), (ax[1], 'leader', 'Current leader')):
        ser = [('market (pa)', C[0], 'Kalshi (additive de-vig), 18 races', '-'), ('C1now expanding', C[2], 'C1now (market-anchored), expanding, 13', '-'),
               ('v2 MC expanding', C[1], 'v2 Monte Carlo alone, 13', '-'), ('A3 MC LORO', C[4], 'A3 MC alone, LORO (not chronological), 18', '--')]
        if who == 'leader': ser.append(('outcome: leader wins', '#191919', 'Share of laps: leader goes on to win', ':'))
        for k, col, lab, ls in ser:
            m, lo, hi = PB.band(C_[who][k]); a.plot(x, m, ls, color=col, lw=2, label=lab)
            if k in ('market (pa)', 'v2 MC expanding', 'outcome: leader wins'): a.fill_between(x, lo, hi, color=col, alpha=.12, lw=0)
        a.set_title(t); a.set_xlabel('Fraction of race laps completed'); a.set_xlim(0, 1); a.set_ylim(0, 1.02)
    ax[0].set_ylabel('Win probability / price (US dollars per 1-dollar contract)'); ax[1].legend(fontsize=7.5, loc='lower right', frameon=False)
    fig.suptitle('Part B — price paths by lap fraction, 2026 dry races (bands: 95% race bootstrap)', fontsize=11); fig.tight_layout(); fig.savefig(HERE / 'figB1_price_paths.png', dpi=200); plt.close(fig)


def heat(a, cells, LBN, PBN, key, title, ci='pnl_ci'):
    M = np.full((6, 6), np.nan); N = np.zeros((6, 6), int); S = np.zeros((6, 6), bool)
    for c in cells:
        i, j = LBN.index(c['lap']), PBN.index(c['price']); M[i, j] = c[key]; N[i, j] = c['n']; S[i, j] = c['eligible'] and (c[ci][0] > 0 or c[ci][1] < 0)
    lim = .5 if key == 'pnl' else .3
    im = a.imshow(M.T, origin='lower', cmap='RdBu', norm=TwoSlopeNorm(0, -lim, lim), aspect='auto')
    for i in range(6):
        for j in range(6):
            if N[i, j]: a.text(i, j, f'{M[i, j]:+.2f}{"*" if S[i, j] else ""}\nn={N[i, j]}', ha='center', va='center', fontsize=6.5, color='white' if abs(M[i, j]) > .3 else '#191919')
    a.set_xticks(range(6)); a.set_xticklabels(LBN, rotation=30, fontsize=8); a.set_yticks(range(6)); a.set_yticklabels(PBN, fontsize=8)
    a.set_xlabel('Lap-fraction bucket (share of race completed)'); a.set_ylabel('Market mid price bucket'); a.set_title(title, fontsize=9.5); a.grid(False); return im


def figB2():
    B_ = J('partB.json'); fig, ax = plt.subplots(1, 2, figsize=(11, 4.8))
    im = heat(ax[0], B_['grids']['mid']['cells'], B_['lap_buckets'], B_['price_buckets'], 'pnl', 'One entry per contract per bucket (primary)\nP&L per dollar staked, next-minute ask, after fee')
    heat(ax[1], B_['grids_all_laps']['mid']['cells'], B_['lap_buckets'], B_['price_buckets'], 'pnl', 'Every lap an entry (exploratory)\nP&L per dollar staked, next-minute ask, after fee')
    ax[1].set_ylabel(''); fig.subplots_adjust(wspace=.25)
    cb = fig.colorbar(im, ax=ax, shrink=.85); cb.set_label('P&L per dollar staked (US dollars); colour clipped at ±0.5')
    fig.suptitle('Part B — buy-and-hold P&L by lap and price, 18 dry 2026 races (* = eligible cell whose 95% race-bootstrap CI excludes 0, unadjusted)', fontsize=10)
    fig.savefig(HERE / 'figB2_calibration_grid.png', dpi=200, bbox_inches='tight'); plt.close(fig)


def figC():
    Cc = J('partC.json'); H = Cc['hazard']; b = list(H); x = np.arange(len(b))
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.3))
    for k, (key, col, lab) in enumerate((('lam_mkt', C[0], 'Market-implied (−log p / laps left)'), ('lam_logit', C[1], 'Logistic hazard model'), ('lam_kmg', C[2], 'Kaplan–Meier by gap'))):
        m = [H[q][key]['mean'] for q in b]; lo = [H[q][key]['lo'] for q in b]; hi = [H[q][key]['hi'] for q in b]
        ax[0].errorbar(x + (k - 1) * .18, m, yerr=[np.subtract(m, lo), np.subtract(hi, m)], fmt='o', color=col, ms=6, lw=1.8, capsize=0, label=lab)
    ax[0].set_xticks(x); ax[0].set_xticklabels(b, rotation=20); ax[0].set_xlabel('Lap-fraction bucket'); ax[0].set_ylabel('Average remaining hazard of losing the lead (per lap)')
    ax[0].set_title('Hazard implied for the current leader'); ax[0].legend(fontsize=8, frameon=False)
    for key, col, lab in (('pa', C[0], 'Kalshi (additive)'), ('logit', C[1], 'Logistic survival'), ('kmg', C[2], 'KM by gap'), ('A3_loro', C[4], 'A3 MC (LORO)')):
        z = [q for q in Cc['calibration'][key] if q['n'] >= 10]; ax[1].plot([q['pred'] for q in z], [q['obs'] for q in z], 'o-', color=col, lw=2, ms=5, label=lab)
    ax[1].plot([0, 1], [0, 1], color='#999999', ls=':'); ax[1].set_xlabel('Predicted P(current leader wins)'); ax[1].set_ylabel('Observed share of laps where leader won')
    ax[1].set_title('Calibration, all laps of 18 races (bins with n ≥ 10)'); ax[1].legend(fontsize=8, frameon=False); ax[1].set_xlim(0, 1); ax[1].set_ylim(0, 1.02)
    fig.suptitle('Part C — survival view of the lead, 2026 dry races (95% race-bootstrap CIs)', fontsize=11); fig.tight_layout(); fig.savefig(HERE / 'figC_hazard.png', dpi=200); plt.close(fig)


def figD():
    P = J('partD_pre.json'); I = J('partD_in.json'); rows = []
    for s in ('82', '>=2 earlier same-circuit races'):
        for k, lab in (('P1', 'pooled + OD interactions'), ('P1b', '+ street & SC interactions'), ('P2', 'separate per circuit')):
            rows.append((f'Pre-race {lab} [{s.split(" ")[0]}]', P['sets'][s]['vs_P0'][k], C[0]))
    for k, lab in (('M1', 'MC, track params shrunk'), ('M2', 'MC, track params separate')):
        rows.append((f'In-race {lab} [18]', I['vs_M0'][k], C[1])); rows.append((f'In-race {lab}, pooled w/ market [18]', I['vs_M0_pool'][k], C[2]))
    fig, a = plt.subplots(figsize=(8, 4.6))
    for k, (lab, o, col) in enumerate(rows[::-1]):
        a.plot([o['lo'], o['hi']], [k, k], color=col, lw=2); a.plot(o['mean'], k, 'o', color=col, ms=7)
    a.axvline(0, color='#666666', lw=1); a.set_yticks(range(len(rows))); a.set_yticklabels([r[0] for r in rows[::-1]], fontsize=8)
    a.set_xlabel('Change in winner log loss vs no track info (nats; > 0 = worse)'); a.set_title('Part D — does track information help? (mean, 95% race-bootstrap CI)', fontsize=10)
    fig.tight_layout(); fig.savefig(HERE / 'figD_track_info.png', dpi=200); plt.close(fig)


if __name__ == '__main__':
    figA(); figB1(); figB2(); figC()
    if (HERE / 'partD_in.json').exists(): figD()
    print('ok')
