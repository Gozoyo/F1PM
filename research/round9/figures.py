"""Round 9 figures (static PNG). Palette: reference categorical slots in fixed order."""
from r9 import *
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
C = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
GR = '#666666'; TX = '#191919'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': '#999999', 'axes.labelcolor': TX, 'xtick.color': GR, 'ytick.color': GR, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': .6, 'lines.linewidth': 2})
PRE = json.loads((HERE / 'prerace9.json').read_text(encoding='utf8')); IR = json.loads((HERE / 'inrace9.json').read_text(encoding='utf8'))
NM = {'DF4': 'DF4 (PL)', 'ridge_logit': 'Ridge logit', 'RF_4f': 'Random forest', 'XGB_4f': 'XGBoost', 'grid_softmax': 'Grid softmax', 'pool_DF4_mkt': 'Pool DF4+Kalshi', 'kalshi_add': 'Kalshi additive', 'polymarket': 'Polymarket additive'}


def fig1():
    cal = dict(PRE['calibration46']); keys = list(cal)
    if 'calibration_pm_all' in PRE: cal['polymarket'] = PRE['calibration_pm_all']; keys.append('polymarket')
    fig, ax = plt.subplots(2, 4, figsize=(13, 6.6), sharex=True, sharey=True); ax = ax.ravel()
    for i, k in enumerate(keys):
        a = ax[i]; cv = [z for z in cal[k]['curve'] if z['n']]
        a.plot([0, 1], [0, 1], color='#bbbbbb', lw=1, ls='--')
        x = [z['pred'] for z in cv]; y = [z['obs'] for z in cv]
        a.vlines(x, [z['lo'] for z in cv], [z['hi'] for z in cv], color=C[i % 8], lw=1.2, alpha=.6)
        a.plot(x, y, '-o', color=C[i % 8], ms=5, mec='white', mew=1)
        for z in cv: a.annotate(str(z['n']), (z['pred'], z['obs']), textcoords='offset points', xytext=(4, -9), fontsize=6.5, color=GR)
        s, it = cal[k]['slope'], cal[k]['intercept']
        a.set_title(f"{NM.get(k, k)}  ({cal[k]['n_races']} races)", fontsize=9, color=TX, loc='left')
        a.text(.03, .93, f"slope {s['mean']:.2f} [{s['lo']:.2f}, {s['hi']:.2f}]\nintercept {it['mean']:+.2f}", transform=a.transAxes, fontsize=7.5, va='top', color=TX)
        a.set_xlim(-.02, 1.02); a.set_ylim(-.02, 1.02)
    for a in ax[len(keys):]: a.axis('off')
    for a in ax[4:]: a.set_xlabel('mean predicted P(win) in bin')
    ax[0].set_ylabel('observed win rate'); ax[4].set_ylabel('observed win rate')
    fig.suptitle('Fig 1. Pre-race reliability at T1 (quali end + 1 h). Points = bins (count shown), bars = Wilson 95%. Slope > 1: under-confident', x=.01, ha='left', fontsize=10)
    fig.tight_layout(); fig.savefig(HERE / 'fig1_calibration.png', dpi=150); plt.close(fig)


def fig2():
    g = IR['grid']['K25_dry']; LBN = ['0-10%', '10-25%', '25-50%', '50-75%', '75-90%', '90-100%']; PBN = ['<10c', '10-30c', '30-50c', '50-70c', '70-90c', '>=90c']
    M = np.full((6, 6), np.nan); N = np.zeros((6, 6), int)
    for k, v in g['market'].items():
        l, p = k.split('|'); i, j = PBN.index(p), LBN.index(l); M[i, j] = v['win'] - v['price']; N[i, j] = v['n']
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw=dict(width_ratios=[1.25, 1]))
    a = ax[0]; Mm = np.ma.masked_invalid(M); im = a.imshow(Mm, cmap='RdBu', vmin=-.35, vmax=.35, origin='lower', aspect='auto')
    for i in range(6):
        for j in range(6):
            if N[i, j]: a.text(j, i, f'{M[i, j]:+.2f}\nn={N[i, j]}', ha='center', va='center', fontsize=7, color=TX)
    a.set_xticks(range(6)); a.set_xticklabels(LBN); a.set_yticks(range(6)); a.set_yticklabels(PBN); a.grid(False)
    a.set_xlabel('share of race distance done'); a.set_ylabel('market mid at entry'); a.set_title('Win rate − mean price, 20 dry 2025 races (out of sample)', loc='left', fontsize=9.5)
    plt.colorbar(im, ax=a, fraction=.04, label='win rate − price')
    a = ax[1]; H = [('H2a: <10c', 'H2a_longshots_<10c'), ('H2b: ≥70c after 50%', 'H2b_fav_>=70c_after_50%'), ('H2c: fav ≥70c at 90%', 'H2c_fav_at_90%_mid>=.70')]
    for s, (sn, col) in enumerate((('K25_dry', C[0]), ('K_all', C[1]))):
        hy = IR['grid'][sn]['hyp']
        for i, (lab, k) in enumerate(H):
            o = hy[k]['pnl_per_$1']; y = i + (s - .5) * .25
            a.errorbar(o['mean'], y, xerr=[[o['mean'] - o['lo']], [o['hi'] - o['mean']]], fmt='o', color=col, ms=6, capsize=3, label=('20 dry 2025 races' if sn == 'K25_dry' else '26 incl. wet') if i == 0 else None)
            a.annotate(f"{hy[k]['wins']}/{hy[k]['n']} won", (o['mean'], y), textcoords='offset points', xytext=(6, 4), fontsize=7, color=GR)
    a.axvline(0, color='#999999', lw=1); a.set_yticks(range(3)); a.set_yticklabels([h[0] for h in H]); a.set_xlabel('P&L per $1 at next-minute ask, after fee (95% race-bootstrap CI)')
    a.set_title('Pre-registered round-7 hypotheses, out of sample', loc='left', fontsize=9.5); a.legend(fontsize=7.5, loc='lower right'); a.set_xlim(-1.1, .35)
    fig.suptitle('Fig 2. Lap × price grid on new races', x=.01, ha='left', fontsize=10); fig.tight_layout(); fig.savefig(HERE / 'fig2_lap_price_grid_oos.png', dpi=150); plt.close(fig)


def fig3():
    LBN = ['0-10%', '10-25%', '25-50%', '50-75%', '75-90%', '90-100%']; x = np.arange(6)
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.4))
    for a, sn, tt in ((ax[0], 'K25_dry', '20 dry 2025 races (out of sample)'), (ax[1], '2026_18', '18 dry 2026 races (reference)')):
        h = IR['hazard'][sn]['by_frac']
        for k, lab, col in (('lam_mkt', 'market: −log p / laps left', C[0]), ('lam_emp', 'logistic hazard (history)', C[1])):
            m = [h[b][k]['mean'] for b in LBN]; lo = [h[b][k]['lo'] for b in LBN]; hi = [h[b][k]['hi'] for b in LBN]
            a.plot(x, m, '-o', color=col, ms=5, label=lab); a.fill_between(x, lo, hi, color=col, alpha=.15, lw=0)
        a.set_xticks(x); a.set_xticklabels(LBN, fontsize=8); a.set_title(tt, loc='left', fontsize=9.5); a.set_xlabel('share of race distance done'); a.legend(fontsize=7.5)
    ax[0].set_ylabel('average remaining hazard per lap\n(current leader loses the lead for good)')
    a = ax[2]; GN = ['<1s', '1-3s', '3-8s', '>=8s']
    for s, (sn, col, lab) in enumerate((('K25_dry', C[0], '2025 dry'), ('2026_18', C[2], '2026 dry'))):
        h = IR['hazard'][sn]['by_gap']; m = np.array([h[g]['diff']['mean'] for g in GN]); lo = np.array([h[g]['diff']['lo'] for g in GN]); hi = np.array([h[g]['diff']['hi'] for g in GN])
        a.errorbar(np.arange(4) + (s - .5) * .2, m, yerr=[m - lo, hi - m], fmt='o', color=col, capsize=3, label=lab)
    a.axhline(0, color='#999999', lw=1); a.set_xticks(range(4)); a.set_xticklabels(GN); a.set_xlabel('gap of leader to P2'); a.set_ylabel('market − empirical hazard per lap')
    a.set_title('Where they diverge, by gap', loc='left', fontsize=9.5); a.legend(fontsize=7.5)
    fig.suptitle('Fig 3. Market-implied vs empirical hazard of the leader (95% race-bootstrap bands)', x=.01, ha='left', fontsize=10); fig.tight_layout(); fig.savefig(HERE / 'fig3_hazard_mkt_vs_emp.png', dpi=150); plt.close(fig)


def fig4():
    fit = IR['survcorr_fit']; f = np.linspace(0, 1, 101); w = 1 / (1 + np.exp(-(fit['a'] + fit['b'] * f)))
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    ax[0].plot(f, w, color=C[0]); ax[0].set_xlabel('share of race distance done'); ax[0].set_ylabel('weight on empirical hazard w(f)'); ax[0].set_ylim(0, 1)
    ax[0].set_title(f"Weight fitted on 2026 (a={fit['a']:.2f}, b={fit['b']:.2f})", loc='left', fontsize=9.5)
    a = ax[1]; parts = ['ll|first half', 'll|50-90%', 'll|last 10%', 'll']; lab = ['first half', '50–90%', 'last 10%', 'all laps']
    for s, (sn, col, nm) in enumerate((('K25_dry', C[0], '2025 dry (OOS)'), ('K_all', C[1], 'incl. wet (OOS)'), ('2026_18', C[2], '2026 (fit set)'))):
        if sn not in IR['survcorr']: continue
        d = IR['survcorr'][sn]['diff']; m = np.array([d[p]['mean'] for p in parts]); lo = np.array([d[p]['lo'] for p in parts]); hi = np.array([d[p]['hi'] for p in parts])
        a.errorbar(np.arange(4) + (s - 1) * .2, m, yerr=[m - lo, hi - m], fmt='o', color=col, capsize=3, label=nm)
    a.axhline(0, color='#999999', lw=1); a.set_xticks(range(4)); a.set_xticklabels(lab); a.set_ylabel('winner log loss: corrected − market (nats)'); a.legend(fontsize=7.5)
    a.set_title('Score vs raw additive market (below 0 = better)', loc='left', fontsize=9.5)
    a = ax[2]; rows = [('survcorr', 'K25_dry', 'survival-corrected, 2025 dry'), ('survcorr', 'K_all', 'survival-corrected, incl. wet'), ('survcorr', '2026_18', 'survival-corrected, 2026 (fit set)')]
    for i, (k, sn, nm) in enumerate(rows):
        o = IR['survcorr'][sn]['trade']['pnl_per_race']; a.errorbar(o['mean'], i, xerr=[[o['mean'] - o['lo']], [o['hi'] - o['mean']]], fmt='o', color=C[i], capsize=3)
        a.annotate(f"{IR['survcorr'][sn]['trade']['n_bets']} bets", (o['mean'], i), textcoords='offset points', xytext=(6, 5), fontsize=7, color=GR)
    a.axvline(0, color='#999999', lw=1); a.set_yticks(range(3)); a.set_yticklabels([r[2] for r in rows], fontsize=8); a.set_xlabel('\$ per race (\$10 bets, δ=.02, fee, next-minute fill)')
    a.set_title('Paper trading', loc='left', fontsize=9.5)
    fig.suptitle('Fig 4. Survival-corrected market: shrink the market hazard toward the empirical one late in the race', x=.01, ha='left', fontsize=10); fig.tight_layout(); fig.savefig(HERE / 'fig4_survival_corrected.png', dpi=150); plt.close(fig)


if __name__ == '__main__':
    fig1(); fig2(); fig3(); fig4(); print('figures ok')
