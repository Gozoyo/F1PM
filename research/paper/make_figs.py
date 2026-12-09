"""All paper figures (English). Reads round-12 caches/json and the paper experiments (exp/*.json) read-only; writes figs/*.pdf + .png."""
import sys; from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE / 'exp')); sys.path.insert(0, str(HERE))
from rp import *
HERE = Path(__file__).resolve().parent
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#888888',
                     'xtick.color': '#555555', 'ytick.color': '#555555', 'axes.titlesize': 9, 'legend.fontsize': 7.5, 'pdf.fonttype': 42})
FIG = HERE / 'figs'; R12 = REV / 'round12'
DIV = LinearSegmentedColormap.from_list('div', ['#c62f30', '#f3a3a3', '#efefef', '#84b9f3', '#1757ac'])   # red = loss, blue = gain
SEQ = LinearSegmentedColormap.from_list('seq', ['#efefef', '#84b9f3', '#1757ac'])
C = dict(raw='#7a7a7a', rc0='#257de0', race='#00b894', mc='#f2a600', fus='#f47230', px='#6a4ce2', pink='#ee7fac', dark='#222222')
PHN = ['0-25%', '25-75%', '75-100%']


def save(fig, name): fig.savefig(FIG / f'{name}.pdf', bbox_inches='tight'); fig.savefig(FIG / f'{name}.png', dpi=200, bbox_inches='tight'); plt.close(fig)
def star(ci): return '*' if ci and ci.get('lo') is not None and (ci['lo'] > 0 or ci['hi'] < 0) else ''


# ------------------------------------------------------------------ 1 pipeline
def pipeline():
    fig, ax = plt.subplots(figsize=(7.2, 3.7)); ax.set_xlim(0, 100); ax.set_ylim(0, 62); ax.axis('off')
    EC = '#555555'
    def box(x, y, w, h, title, body, fc, sub=None):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.0', fc=fc, ec=EC, lw=.7))
        ax.text(x + w / 2, y + h - 1.6, title, ha='center', va='top', fontsize=7.3, weight='bold')
        yy = y + h - 5.2
        if sub: ax.text(x + w / 2, yy, sub, ha='center', va='top', fontsize=6.1, style='italic', color='#555555'); yy -= 3.6
        ax.text(x + w / 2, yy, body, ha='center', va='top', fontsize=6.2, linespacing=1.35)
    def arr(x1, y1, x2, y2, lab=None, dy=1.2):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='-|>', color=EC, lw=.9, shrinkA=0, shrinkB=0))
        if lab: ax.text((x1 + x2) / 2, max(y1, y2) + dy, lab, ha='center', va='bottom', fontsize=5.6, color='#555555', style='italic')
    for x, t in ((12, 'DATA AGENTS'), (37, 'QUALITY GATE'), (62, 'MODELS'), (90, 'DECISION')):
        ax.text(x, 60.5, t, ha='center', va='center', fontsize=6.6, color='#444444', weight='bold')
    BL, OR, GR, GN, PU = '#e8f1fd', '#fdf1e3', '#f2f2f2', '#e9f8f3', '#f3effd'
    rows = ((45, 'A1  Pace & Timing', 'grid, qualifying gap\ngap to P2, lap times', BL), (32, 'A2  Tyres & Pits', 'compound, tyre age\npit stops, owed stops', BL),
            (19, 'A3  Track & Paddock', 'driver form, SC rate\nrace control, rain', BL), (6, 'A6  Market (Kalshi)', 'bid / ask, 1-min candles\nfee schedule', OR))
    for y, t, b, fc in rows:
        box(0, y, 24, 11, t, b, fc); ax.plot([24, 27], [y + 5.5, y + 5.5], color=EC, lw=.9)
    ax.plot([27, 27], [11.5, 50.5], color=EC, lw=.9); arr(27, 31, 30, 31)
    box(30, 12, 14, 38, 'A4  Data QA', 'timestamp ≤\ndecision time\n\nsame event\n\nlap ↔ minute\naligned\n\nquotes fresh\n\nany failure:\nno forecast,\nno trade', GR)
    box(50, 33, 25, 23, 'A5  Pre-race model', 'DF4 Plackett–Luce\nrandom forest\nde-vigged market\ngeometric pool .25/.25/.5\n→ π for every driver', GN, sub='once, at T1 (qualifying + 1 h)')
    box(50, 4, 25, 25, 'A5  In-race models', 'calibrated de-vig (RC0)\nrace-data survival\nMonte Carlo simulator\nphase fusion / experts\n→ S(t) for the leader', GN, sub='every lap')
    box(80, 12, 20, 38, 'A7  Decision', 'edge = q − ask − fee\n\ngates\nliquidity, phase,\nrace survival / MC\nagree with edge\n\nsizing\n$10 flat or ¼ Kelly\n\n→ order + audit log', PU)
    arr(44, 38, 50, 44.5); arr(44, 24, 50, 16.5)
    arr(75, 44.5, 80, 38); arr(75, 16.5, 80, 24)
    save(fig, 'fig1_pipeline')


# ------------------------------------------------------------------ 2 pre-race models + forgetting
def prerace_models():
    X = json.loads((HERE / 'exp' / 'extra.json').read_text())['baselines']['46']; Fg = json.loads((HERE / 'exp' / 'forget.json').read_text())['grid']
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.4), gridspec_kw=dict(width_ratios=[1.05, 1]))
    ax = axs[0]
    keys = [('DF4^.25 RF^.25 K^.5', 'Pool DF4.25 RF.25 K.5'), ('RF^.5 K^.5', 'Pool RF.5 K.5'), ('DF4^.5 K^.5', 'Pool DF4.5 K.5'), ('RF_4f', 'Random forest (4 feat.)'), ('ridge_logit', 'Ridge logit'),
            ('DF4', 'DF4 (Plackett-Luce)'), ('XGB_4f', 'XGBoost (4 feat.)'), ('grid_softmax', 'Grid softmax'), ('PL_B0', 'PL baseline B0'), ('elo_driver', 'Elo (driver)')]
    for y, (k, nm) in enumerate(keys):
        o = X[k]['minus_ref']; col = C['rc0'] if k.startswith('DF4^.25') else ('#444444' if '^' in k else '#999999')
        ax.errorbar(o['mean'], y, xerr=[[o['mean'] - o['lo']], [o['hi'] - o['mean']]], fmt='o', ms=4, color=col, capsize=2, lw=.9)
    ax.axvline(0, color='#666666', lw=.8); ax.set_yticks(range(len(keys))); ax.set_yticklabels([n for _, n in keys]); ax.invert_yaxis()
    ax.set_xlabel('winner log loss minus Kalshi  (left = better, 46 races)'); ax.set_title('(a) Only pools that include\nthe market beat Kalshi', fontsize=8.5); ax.grid(axis='x', color='#e8e8e8', lw=.6)
    ax = axs[1]; HS = [1, 2, 3, 4, 6, 8, 12, 24, 48]; HK = [1, 2, 3, 4, 6, 8, 12, 24, 1000000]
    for b, col, nm in ((1.0, C['raw'], 'no season discount'), (0.5, C['rc0'], 'x0.5 per season (DF4)'), (0.25, C['race'], 'x0.25 per season')):
        m = [Fg[f'DFh{h}_b{b}']['minus_DF4']['mean'] for h in HK]; ax.plot(HS, m, marker='o', ms=3.5, lw=1.4, color=col, label=nm)
    for H, mk in ((10, 's'), (20, 'D'), (40, '^')):
        pass
    ax.scatter([4], [0], marker='*', s=120, color='#c62f30', zorder=6, label='DF4 (h = 4, x0.5 per season)')
    nf = Fg['DFh1000000_b1.0']['minus_DF4']; ax.annotate(f'no forgetting\n{nf["mean"]:+.3f} [{nf["lo"]:+.3f}, {nf["hi"]:+.3f}]', (48, nf['mean']), xytext=(-8, 0), textcoords='offset points', ha='right', va='center', fontsize=6.2)
    ax.annotate('flat region, h = 2-4', (2.8, -.009), xytext=(0, 26), textcoords='offset points', ha='center', fontsize=6.2, arrowprops=dict(arrowstyle='-', color='#999999', lw=.6))
    ax.axhline(0, color='#666666', lw=.8); ax.set_xscale('log'); ax.set_xticks(HS); ax.set_xticklabels([str(h) for h in HS[:-1]] + ['none'])
    ax.set_xlabel('half-life of driver form (races)'); ax.set_ylabel('log loss minus DF4 (lower = better)'); ax.set_title('(b) Forgetting is needed;\nDF4 already sits at the optimum', fontsize=8.5); ax.legend(frameon=False, fontsize=6.2, loc='center left', bbox_to_anchor=(0, .6))
    ax.grid(axis='y', color='#e8e8e8', lw=.6)
    fig.tight_layout(); save(fig, 'fig2_prerace_models')


# ------------------------------------------------------------------ 3 weights
def weights():
    PRE = json.loads((R12 / 'prerace12.json').read_text()); PK = load_pkl(R12 / 'cache' / 'prerace12.pkl')
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.2), gridspec_kw=dict(width_ratios=[1.05, 1]))
    ax = axs[0]; G = np.array(PK['GRID3']); M = PK['M46'].mean(0); d = M - M.min(); s = PRE['46']['surface']
    sc = ax.scatter(G[:, 0], G[:, 1], c=d, cmap=SEQ.reversed(), vmin=0, vmax=.06, s=26, marker='s', lw=0)
    W1 = np.array(s['within_1se']); ax.scatter(W1[:, 0], W1[:, 1], s=26, marker='s', facecolor='none', edgecolor='#555555', lw=.4)
    ax.scatter(.25, .25, marker='*', s=110, color='#c62f30', zorder=5, label='declared prior .25/.25/.5')
    ax.scatter(s['best'][0], s['best'][1], marker='X', s=50, color=C['dark'], zorder=5, label='in-sample best .15/.50/.35')
    ax.scatter([], [], s=20, marker='s', facecolor='none', edgecolor='#555555', label='within 1 SE of best')
    ax.set_xlabel('DF4 weight $w_D$'); ax.set_ylabel('RF weight $w_R$  (market = 1 - $w_D$ - $w_R$)'); ax.set_title(f'(a) Flat surface: {s["n_within_1se"]} of 231 weightings tie with the best', fontsize=8.5)
    fig.colorbar(sc, ax=ax, shrink=.8, label='log loss minus best'); ax.legend(frameon=False, fontsize=6.2, loc='upper right')
    ax = axs[1]; N = PRE['46']['nested']; keys = ['fixed prior', 'nested n0=40', 'nested n0=20', 'nested n0=10', 'nested n0=5', 'nested n0=0', 'bagged']
    lab = {'fixed prior': 'fixed prior .25/.25/.5', 'nested n0=0': 'argmin on past races', 'nested n0=5': 'shrink to prior, n0=5', 'nested n0=10': 'shrink to prior, n0=10',
           'nested n0=20': 'shrink to prior, n0=20', 'nested n0=40': 'shrink to prior, n0=40', 'bagged': 'bagged argmin'}
    for y, k in enumerate(keys):
        o = N[k]['minus_kalshi']; ax.errorbar(o['mean'], y, xerr=[[o['mean'] - o['lo']], [o['hi'] - o['mean']]], fmt='o', ms=4, color=C['rc0'] if k == 'fixed prior' else '#888888', capsize=2, lw=.9)
    ax.axvline(0, color='#666666', lw=.8); ax.set_yticks(range(len(keys))); ax.set_yticklabels([lab[k] for k in keys]); ax.invert_yaxis()
    ax.set_xlabel('log loss minus Kalshi  (left = better, 36 test races)'); ax.set_title('(b) Learning the weights from data does worse than the fixed prior', fontsize=8.5); ax.grid(axis='x', color='#e8e8e8', lw=.6)
    fig.tight_layout(); save(fig, 'fig3_weights')


# ------------------------------------------------------------------ 4 example race
def example(code='2025_Lusail'):
    Z = load_pkl(R12 / 'cache' / 'in12x.pkl'); R = Z['ROWS'][code]; P = load_pkl(REV / 'round10' / 'cache' / 'data10.pkl')['P'][code]
    n = np.array([o['n'] for o in R]); fig, ax = plt.subplots(figsize=(7.2, 2.9))
    for o in R:
        if o['stat'] != 'GREEN': ax.axvspan(o['n'] - .5, o['n'] + .5, color='#f2a600', alpha=.18, lw=0)
    for k, col, nm, lw in (('p', C['raw'], 'raw market (additive de-vig)', 1.0), ('P_RC0', C['rc0'], 'calibrated de-vig (RC0)', 1.6), ('P_R', C['race'], 'race-data survival', 1.2),
                           ('P_MC', C['mc'], 'Monte Carlo', 1.2), ('P_S_ph', C['fus'], 'phase-wise fusion', 1.2)):
        ax.plot(n, [o[k] for o in R], color=col, lw=lw, label=nm)
    AC = P['AC']; prev = None; alt = 0
    for o in R:
        if o['j'] != prev: ax.text(o['n'], 1.035 - .05 * (alt % 2), AC[o['j']], fontsize=6.3, ha='center', color='#333333'); ax.axvline(o['n'], color='#cccccc', lw=.5, ls=':'); prev = o['j']; alt += 1
    ax.set_ylim(0, 1.09); ax.set_xlabel('lap'); ax.set_ylabel('P(current leader wins)'); ax.set_xlim(n.min() - 1, n.max() + 1)
    ax.set_title(f'2025 Qatar GP: P(current leader wins) by lap. Labels = new leader, shaded = SC/VSC, winner {AC[P["w"]]}', fontsize=8)
    ax.legend(frameon=False, ncol=5, loc='upper center', bbox_to_anchor=(.5, -.2), fontsize=6.6); fig.tight_layout(); save(fig, 'fig4_example_race')


# ------------------------------------------------------------------ 5 phases + MoE
def phases():
    R = load_pkl(R12 / 'cache' / 'eval12.pkl'); Z = load_pkl(R12 / 'cache' / 'in12x.pkl')
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 3.2), gridspec_kw=dict(width_ratios=[1.6, 1, 1]))
    V = [('P_M', 'raw market', C['raw']), ('P_RC0', 'calibrated de-vig', C['rc0']), ('P_R', 'race survival', C['race']), ('P_MC', 'Monte Carlo', C['mc']),
         ('P_S_ph', 'phase-wise fusion', C['fus']), ('P_PX5', 'phase experts (mix of all)', C['px'])]
    ax = axs[0]; bp = R['scores']['pooled']['by_phase']; x = np.arange(3); A = V[1:]
    for i, (k, nm, col) in enumerate(A):
        m = np.array([bp[ph][k]['mean'] for ph in PHN]); xx = x + (i - 2) * .17
        ax.bar(xx, m, width=.16, color=col, edgecolor='white', lw=.4)
        for xi, mi in zip(xx, m): ax.text(xi, mi + (.006 if mi >= 0 else -.006), f'{mi:+.2f}'.replace('0.', '.'), ha='center', va='bottom' if mi >= 0 else 'top', fontsize=4.6, rotation=90)
    ax.axhline(0, color='#444444', lw=.9); ax.set_xticks(x); ax.set_xticklabels(PHN); ax.set_xlabel('race progress')
    ax.set_ylabel('log loss minus raw market'); ax.set_ylim(-.14, .31); ax.grid(axis='y', color='#e8e8e8', lw=.6)
    ax.text(-.45, .29, 'worse than market', fontsize=6, color='#c62f30', va='top'); ax.text(-.45, -.135, 'better than market', fontsize=6, color='#1757ac', va='bottom')
    ax.set_title('(a) Accuracy of each view by phase', fontsize=8)
    EX = [(V[0][1], V[0][2]), (V[1][1], V[1][2]), (V[4][1], V[4][2]), (V[2][1], V[2][2]), (V[3][1], V[3][2])]   # PX_W column order: raw, RC0, fusion, race, MC
    for ax, sea, lt in zip(axs[1:], ('2025', '2026'), 'bc'):
        w = np.array(Z['PX_W'][Z['SEASONS'][sea][-1]]); left = np.zeros(3)
        for e, (nm, col) in enumerate(EX):
            ax.barh(np.arange(3), w[:, e], left=left, color=col, edgecolor='white', lw=1, height=.7)
            for ph in range(3):
                if w[ph, e] >= .12: ax.text(left[ph] + w[ph, e] / 2, ph, f'{w[ph, e]:.0%}', ha='center', va='center', fontsize=6.6, color='#222222' if col == C['mc'] else 'white', weight='bold')
            left += w[:, e]
        ax.set_yticks(range(3)); ax.set_yticklabels(PHN); ax.invert_yaxis(); ax.set_xlim(0, 1); ax.set_xticks([0, .5, 1]); ax.set_xticklabels(['0', '50%', '100%'])
        ax.set_xlabel('weight in the phase-expert mix'); ax.set_title(f'({lt}) {sea}: expert weights at season end', fontsize=7.2)
        for sp in ('left',): ax.spines[sp].set_visible(False)
        ax.tick_params(axis='y', length=0)
    from matplotlib.patches import Patch
    fig.legend([Patch(color=c) for _, _, c in V], [n for _, n, _ in V], frameon=False, ncol=6, loc='upper center', bbox_to_anchor=(.5, 1.0), fontsize=6.6, handlelength=1.2, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, .92)); save(fig, 'fig5_phases')


# ------------------------------------------------------------------ 6 favourite-longshot
def flb():
    X = json.loads((HERE / 'exp' / 'extra.json').read_text())['reliability']
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for ax, key, t, xl in ((axs[0], 'prerace', '(a) Pre-race: favourites under-priced (46 races)', 'de-vig market probability (bin mean)'),
                           (axs[1], 'inrace', '(b) In-race: leaders under-priced (38 races)', 'leader de-vig price (bin mean)')):
        V = [v for v in X[key].values() if v['price'] is not None]; p = np.array([v['price'] for v in V]); w = np.array([v['win'] for v in V]); nn = np.array([v.get('n', v.get('rows')) for v in V])
        ax.plot([0, 1], [0, 1], color='#999999', lw=.8, ls='--'); ax.scatter(p, w, s=np.clip(nn / 2, 8, 120), color=C['rc0'], zorder=3)
        for pi, wi, ni in zip(p, w, nn):
            if (pi > .1 or key == 'inrace') and pi < .9: ax.annotate(f'n={ni}', (pi, wi), textcoords='offset points', xytext=(6, -10), fontsize=6)
        ax.fill_between([0, 1], [0, 1], [1.03, 1.03], color=C['rc0'], alpha=.05, lw=0); ax.text(.04, .93, 'above the line:\nwins more often than priced', fontsize=6.3, color='#1757ac', va='top')
        if key == 'inrace':
            for v in V:
                ci = v['win_minus_price']; ax.vlines(v['price'], v['price'] + ci['lo'], v['price'] + ci['hi'], color=C['rc0'], lw=.8, alpha=.6)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.03); ax.set_xlabel(xl); ax.set_ylabel('realised win frequency'); ax.set_title(t, fontsize=8)
    fig.tight_layout(); save(fig, 'fig6_flb')


def heat(ax, cells, rows, cols, keyf, val='net', ci='net_boot', nmin=5, vlim=.3, fmt_='{:+.2f}'):
    Zm = np.full((len(rows), len(cols)), np.nan); N = np.zeros_like(Zm, dtype=int)
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            v = cells.get(keyf(r, c))
            if v and v.get(val) is not None: N[i, j] = v['n']; Zm[i, j] = v[val] if v['n'] >= nmin else np.nan
    im = ax.imshow(Zm, cmap=DIV, norm=TwoSlopeNorm(0, -vlim, vlim), origin='lower', aspect='auto')
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            if N[i, j]:
                v = cells[keyf(r, c)]; s_ = (fmt_.format(v[val]) + (star(v.get(ci)) if ci else '') + '\n') if np.isfinite(Zm[i, j]) else ''
                ax.text(j, i, s_ + f'n={N[i, j]}', ha='center', va='center', fontsize=5.8)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, fontsize=6.5); ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows, fontsize=6.5)
    for sp in ax.spines.values(): sp.set_visible(False)
    return im


# ------------------------------------------------------------------ 7 pre-race decision
def dec_pre():
    DP = load_pkl(R12 / 'cache' / 'dec_pre12.pkl'); H = DP['heat']
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.1))
    ABN = ['<3c', '3-10c', '10-25c', '25-50c', '>=50c']; DBN = ['< -3pt', '-3..-1', '-1..+1', '+1..+3', '> +3pt']
    im = heat(axs[0], H['cells'], H['ABN'], H['DBN'], lambda r, c: f'{r}|{c}', nmin=3, vlim=.4)
    axs[0].set_yticklabels(ABN); axs[0].set_xticklabels(DBN); axs[0].set_xlabel('model minus market (probability points)'); axs[0].set_ylabel('ask at T1')
    axs[0].set_title('(a) Profit per \\$1 (buy YES): longshots lose, favourites the model likes win', fontsize=7.5); fig.colorbar(im, ax=axs[0], shrink=.8, label='win - ask - fee')
    ax = axs[1]; n = DP['nested']
    ax.plot(np.cumsum(n['slip0']['per_race']), color=C['rc0'], lw=1.6, label='Decision Model 1')
    ax.plot(np.cumsum(n['slip2']['per_race']), color=C['race'], lw=1.2, label='same, +2c fill')
    ax.plot(np.cumsum(DP['baseline_buy_favourite']['per_race']), color=C['raw'], lw=1.0, ls='--', label='buy the favourite')
    ax.axhline(0, color='#666666', lw=.8); ax.set_xlabel('test race (36, chronological)'); ax.set_ylabel('cumulative P&L (\\$, \\$10 per position)')
    o = n['slip0']['pnl_per_race']; ax.set_title(f'(b) Out-of-sample P&L: {o["mean"]:+.2f} \\$/race [{o["lo"]:+.2f}, {o["hi"]:+.2f}]', fontsize=8); ax.legend(frameon=False); ax.grid(axis='y', color='#e8e8e8', lw=.6)
    fig.tight_layout(); save(fig, 'fig7_decision_prerace')


# ------------------------------------------------------------------ 8 in-race decision: model edge reliability + gates P&L
def dec_in():
    R = load_pkl(R12 / 'cache' / 'eval12.pkl'); G = json.loads((HERE / 'exp' / 'gates.json').read_text())['gates']
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.1), gridspec_kw=dict(width_ratios=[1.15, 1]))
    hd = R['heat_disagree']; EBN = hd['EBN']
    im = heat(axs[0], hd['cells']['P_S_ph'], PHN, EBN, lambda r, c: f'{r}|{c}', nmin=5)
    axs[0].set_xticklabels(EBN, fontsize=6, rotation=30); axs[0].set_xlabel('model edge = fusion prob. - ask - fee (cents)'); axs[0].set_ylabel('race progress'); axs[0].set_title('(a) Fusion edge is reliable only in the last quarter', fontsize=8)
    fig.colorbar(im, ax=axs[0], shrink=.8, label='win - next ask - fee')
    ax = axs[1]
    for g, col, nm, lw in (('none', C['raw'], 'no gate', 1.0), ('late', C['race'], 'late (>= 75%)', 1.0), ('agree_R', C['pink'], 'race survival agrees', 1.0), ('agree_MC', C['mc'], 'MC agrees', 1.6), ('agree_RMC', C['rc0'], 'both agree', 1.6)):
        per = G[g]['flat $10|slip0']['per_race']; ax.plot(np.cumsum(per), color=col, lw=lw, label=f'{nm} ({np.mean(per):+.2f}/race)')
    ax.axhline(0, color='#666666', lw=.8); ax.axvline(14.5, color='#bbbbbb', lw=.7, ls=':'); yl = ax.get_ylim(); ax.text(7, yl[0] + .04 * (yl[1] - yl[0]), '2025', ha='center', fontsize=6.5, color='#777777'); ax.text(21, yl[0] + .04 * (yl[1] - yl[0]), '2026', ha='center', fontsize=6.5, color='#777777')
    ax.set_xlabel('test race (15 of 2025, then 13 of 2026)'); ax.set_ylabel('cumulative P&L (\\$, \\$10 flat)'); ax.set_title('(b) Requiring MC to agree removes the losses', fontsize=8); ax.legend(frameon=False, fontsize=6.3); ax.grid(axis='y', color='#e8e8e8', lw=.6)
    fig.tight_layout(); save(fig, 'fig8_decision_inrace')


# ------------------------------------------------------------------ 9 gates x sizing
def gates_sizing():
    G = json.loads((HERE / 'exp' / 'gates.json').read_text())['gates']
    GN = [('none', 'no gate', C['raw']), ('late', 'late only', C['race']), ('agree_R', 'race surv. agrees', C['pink']), ('agree_MC', 'MC agrees', C['mc']),
          ('agree_RMC', 'both agree', C['rc0']), ('strict_RMC', 'both clear cost+delta', C['px'])]
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.1))
    ax = axs[0]
    for g, nm, col in GN:
        v = G[g]['flat $10|slip0']; o = v['pnl_per_race']
        dx0 = {'late': -.35, 'strict_RMC': .35}.get(g, 0); ax.errorbar(v['max_dd'] + dx0, o['mean'], yerr=[[o['mean'] - o['lo']], [o['hi'] - o['mean']]], fmt='o', ms=5, color=col, capsize=2, lw=.8)
        dx, off, ha = {'late': (-.35, (-5, -12), 'right'), 'agree_RMC': (0, (-5, 14), 'right'), 'strict_RMC': (.35, (5, -16), 'left'), 'none': (0, (6, 4), 'left')}.get(g, (0, (6, 2), 'left'))
        ax.annotate(f"{nm}\n({v['wins']}/{v['n']} won)", (v['max_dd'] + dx, o['mean']), xytext=off, textcoords='offset points', fontsize=6.2, va='center', ha=ha)
    ax.axhline(0, color='#666666', lw=.8); ax.set_xlim(-1.5, 24); ax.set_xlabel('max drawdown (\$)  (left = safer)'); ax.set_ylabel('\$ per race, 95% CI  (up = better)')
    ax.set_title('(a) Flat \$10: MC agreement gives return without drawdown', fontsize=8); ax.grid(color='#eeeeee', lw=.6)
    ax = axs[1]; KS = [('Kelly x0.10', .1), ('Kelly x0.25', .25), ('Kelly x0.50', .5)]
    for g, nm, col in GN:
        xs = [G[g][f'{k}|slip0']['max_dd'] for k, _ in KS]; ys = [G[g][f'{k}|slip0']['pnl_per_race']['mean'] for k, _ in KS]
        ax.plot(xs, ys, color=col, lw=1.2, marker='o', ms=3.5, label=nm); ax.scatter(xs[-1], ys[-1], s=30, color=col, zorder=4)
    ax.axhline(0, color='#666666', lw=.8); ax.set_xlabel('max drawdown (\$)'); ax.set_ylabel('\$ per race (mean)')
    ax.set_title('(b) Bigger Kelly fraction (0.10 → 0.25 → 0.50):\nmore return and more drawdown, same Sharpe', fontsize=8); ax.legend(frameon=False, fontsize=6.2, loc='lower right'); ax.grid(color='#eeeeee', lw=.6)
    fig.tight_layout(); save(fig, 'fig9_gates_sizing')


# ------------------------------------------------------------------ 10 time x price risk/return
def time_price():
    T = json.loads((HERE / 'exp' / 'gates.json').read_text()); Y = T['time_price']['YES']; FBN, PBN = T['FBN'], T['PBN']
    fig, axs = plt.subplots(1, 3, figsize=(7.6, 2.9))
    for ax, (val, t, vl, f_) in zip(axs, (('mean', '(a) Return per \\$1: best late, at 70c+', .4, '{:+.2f}'), ('sd', '(b) Risk (sd): high below 50c', None, '{:.2f}'), ('sharpe', '(c) Sharpe: high-price leaders', 1.5, '{:+.2f}'))):
        if val == 'sd':
            Zm = np.full((5, 4), np.nan); N = np.zeros((5, 4), int)
            for i, p in enumerate(PBN):
                for j, f in enumerate(FBN):
                    v = Y.get(f'{f}|{p}')
                    if v: Zm[i, j] = v['sd'] if v['n'] >= 5 else np.nan; N[i, j] = v['n']
            im = ax.imshow(Zm, cmap=SEQ, vmin=0, vmax=2., origin='lower', aspect='auto')
            for i in range(5):
                for j in range(4):
                    if N[i, j]: ax.text(j, i, (f'{Zm[i, j]:.2f}\n' if np.isfinite(Zm[i, j]) else '') + f'n={N[i, j]}', ha='center', va='center', fontsize=5.8)
            ax.set_xticks(range(4)); ax.set_xticklabels(FBN, fontsize=6.3); ax.set_yticks(range(5)); ax.set_yticklabels(PBN, fontsize=6.3)
            for sp in ax.spines.values(): sp.set_visible(False)
        else:
            im = heat(ax, Y, PBN, FBN, lambda r, c: f'{c}|{r}', val=val, ci='boot' if val == 'mean' else None, nmin=5, vlim=vl, fmt_=f_)
        ax.set_title(t, fontsize=8); ax.set_xlabel('race progress'); fig.colorbar(im, ax=ax, shrink=.75); ax.set_xticklabels(['0-25', '25-50', '50-75', '75-100'], fontsize=6.3)
    axs[0].set_ylabel('leader de-vig price'); fig.suptitle('Buying the race leader (YES), one entry per race and cell, next-minute ask + fee, 38 dry races 2025-26', fontsize=8)
    fig.tight_layout(); save(fig, 'fig10_time_price')


if __name__ == '__main__':
    for f in (pipeline, prerace_models, weights, example, phases, flb, dec_pre, dec_in, gates_sizing, time_price): f(); print('ok', f.__name__, flush=True)
