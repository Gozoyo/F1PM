"""Round 8 figures (static PNGs) from inrace.json and prerace.json."""
from r8 import *
import json
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
IR = json.loads((HERE / 'inrace.json').read_text()); PRx = json.loads((HERE / 'prerace.json').read_text())
C = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17']; GREY = '#6b6b6b'; INK = '#222222'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': '#bbbbbb', 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': .8})
PHN = ['0-25%', '25-50%', '50-75%', '75-100%']
E = IR['exp']
NAME = {'market_add': 'Market (additive)', 'S1': 'S1 slope hazard', 'S2': 'S2 hazard regression', 'S3': 'S3 = S2 + MC', 'C1_exp': 'C1now (expanding)', 'recal': 'Learned recalibration'}


def fig1():
    fig, ax = plt.subplots(figsize=(8, 4.6)); x = np.arange(4)
    for k, m in enumerate(['S1', 'S2', 'S3', 'C1_exp', 'recal']):
        t = E['table'][m]; y = [t['ll_' + p]['mean'] for p in PHN]; lo = [t['ll_' + p]['lo'] for p in PHN]; hi = [t['ll_' + p]['hi'] for p in PHN]
        off = (k - 2) * .06; ax.errorbar(x + off, y, yerr=[np.subtract(y, lo), np.subtract(hi, y)], color=C[k], lw=2, marker='o', ms=6, capsize=0, label=NAME[m])
    t = E['table']['market_add']; ax.plot(x, [t['ll_' + p]['mean'] for p in PHN], color=GREY, lw=2, ls='--', marker='s', ms=6, label=NAME['market_add'])
    ax.set_xticks(x, ['0–25%', '25–50%', '50–75%', '75–100%']); ax.set_xlabel('Share of race laps completed'); ax.set_ylabel('Winner log loss (lower is better)')
    ax.set_title('Part A: winner log loss by race phase, 13 races (chronological), 95% race-bootstrap CI', fontsize=10, loc='left')
    ax.legend(frameon=False, fontsize=9); fig.tight_layout(); fig.savefig(HERE / 'figA1_phase_logloss.png', dpi=200); plt.close(fig)


def fig2():
    fig, ax = plt.subplots(figsize=(5.6, 5.2)); ax.plot([0, 1], [0, 1], color='#bbbbbb', lw=1)
    for k, m in enumerate(['S1', 'S2', 'S3', 'C1_exp', 'recal']):
        r = E['calib'][m]; ax.plot([z['mean_p'] for z in r], [z['freq'] for z in r], color=C[k], lw=2, marker='o', ms=5, label=NAME[m])
    r = E['calib']['market_add']; ax.plot([z['mean_p'] for z in r], [z['freq'] for z in r], color=GREY, lw=2, ls='--', marker='s', ms=5, label=NAME['market_add'])
    ax.set_xlabel('Forecast probability (bin mean)'); ax.set_ylabel('Realised win frequency'); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_title('Part A: calibration, contract-minutes of 13 races', fontsize=10, loc='left'); ax.legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig(HERE / 'figA2_calibration.png', dpi=200); plt.close(fig)


def fig3():
    maps = ['raw_mid', 'prop', 'shin', 'power', 'recal', 'S1', 'S2']; lab = {'raw_mid': '(i) raw mid', 'prop': '(ii) proportional', 'shin': "(iv') Shin", 'power': '(iv) power k', 'recal': '(vi) recalibration', 'S1': '(v) S1', 'S2': '(v) S2'}
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
    panels = [('Pre-race T1, 46 races', PRx['mapping']['46']['vs_additive_ll'], PRx['mapping']['46']['vs_additive_bll']), ('In-race, 13 races', E['B_vs_additive']['ll'], E['B_vs_additive']['bll'])]
    for ax, (tt, fl, fb) in zip(axs, panels):
        ms = [m for m in maps if m in fl]; y = np.arange(len(ms))[::-1]
        for k, (f, nm, col, off) in enumerate(((fl, 'winner log loss', C[0], .12), (fb, 'per-contract log loss ×10', C[1], -.12))):
            sc = 10 if k else 1
            for yy, m in zip(y, ms):
                o = f[m]; ax.plot([o['lo'] * sc, o['hi'] * sc], [yy + off] * 2, color=col, lw=2); ax.plot(o['mean'] * sc, yy + off, 'o', color=col, ms=6, label=nm if m == ms[0] else None)
                if o['p_holm'] < .05: ax.text(o['hi'] * sc, yy + off, ' *', va='center', color=INK, fontsize=9)
        ax.axvline(0, color=GREY, lw=1); ax.set_yticks(y, [lab[m] for m in ms]); ax.set_title(tt, fontsize=10, loc='left'); ax.set_xlabel('Difference vs additive de-vig (lower is better)')
        if ax is axs[0]: ax.legend(frameon=False, fontsize=8, loc='lower right')
    fig.suptitle('Part B: price → probability mappings vs additive (95% CI; * Holm p < .05)', fontsize=10, x=.01, ha='left'); fig.tight_layout(); fig.savefig(HERE / 'figB_mappings.png', dpi=200); plt.close(fig)


def fig4():
    fig, axs = plt.subplots(1, 3, figsize=(14, 5.4))
    sets = [('Pre-race, 82 races (no market)', PRx['tables']['82'], 'DF4'), ('Pre-race, 46 Kalshi races', PRx['tables']['46'], 'kalshi_add'), ('In-race, 13 races (minute mean)', E['table'], 'market_add')]
    for ax, (tt, T, ref) in zip(axs, sets):
        ms = [m for m in T if m != 'uniform' and m not in ('raw_mid', 'prop', 'shin', 'power')]; ms = sorted(ms, key=lambda m: T[m]['ll']['mean'])[::-1]; y = np.arange(len(ms))
        for yy, m in zip(y, ms):
            o = T[m]['ll']; col = C[0] if m == ref else GREY
            ax.plot([o['lo'], o['hi']], [yy, yy], color=col, lw=2); ax.plot(o['mean'], yy, 'o', color=col, ms=6)
        ax.set_yticks(y, ms, fontsize=8); ax.set_title(tt, fontsize=10, loc='left'); ax.set_xlabel('Winner log loss (lower is better)'); ax.axvline(T[ref]['ll']['mean'], color=C[0], lw=1, ls=':')
    fig.suptitle('Part C: baseline table, 95% race-bootstrap CI (blue = reference; uniform omitted: 3.02 / 3.04 / 3.09)', fontsize=10, x=.01, ha='left'); fig.tight_layout(); fig.savefig(HERE / 'figC_baselines.png', dpi=200); plt.close(fig)


if __name__ == '__main__': fig1(); fig2(); fig3(); fig4(); print('ok')
