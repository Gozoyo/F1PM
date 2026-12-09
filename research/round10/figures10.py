"""Round 10 figures."""
from r10 import *
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
plt.rcParams.update({'font.family': ['Microsoft YaHei', 'SimHei', 'DejaVu Sans'], 'axes.unicode_minus': False, 'font.size': 9,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#999999', 'axes.labelcolor': '#191919', 'xtick.color': '#666666', 'ytick.color': '#666666'})
R = load_pkl(CACHE / 'eval10.pkl')
LBN = ['0-10%', '10-25%', '25-50%', '50-75%', '75-90%', '90-100%']; PBN = ['<30c', '30-50c', '50-70c', '70-85c', '85-95c', '>=95c']
DIV = LinearSegmentedColormap.from_list('div', ['#1757ac', '#84b9f3', '#efefef', '#f3a3a3', '#c62f30'])
CAT = dict(Pr='#257de0', Pm='#f47230', Pf='#00b894', Prc='#6a4ce2')
LAB = dict(Pr='赛事数据风险模型', Pm='市场隐含风险模型', Pf='融合（赛事+市场风险）', Prc='再校准（第8/9轮）')


def heat_fig(H, title, path):
    specs = [('dis', '(a) 赛事模型 − 市场价格\n（正 = 赛事模型更看好领跑者）', .4),
             ('y_minus_p', '(b) 实际胜率 − 市场价格\n（正 = 市场低估领跑者）', .4),
             ('brier_gain_fused', '(c) 融合模型相对市场的 Brier 改进\n（正 = 融合更准）', .1)]
    fig, axs = plt.subplots(1, 3, figsize=(15, 5.2))
    for ax, (key, t, lim) in zip(axs, specs):
        Z = np.full((6, 6), np.nan); N = np.zeros((6, 6), int)
        for i in range(6):
            for j in range(6):
                v = H.get(f'{LBN[i]}|{PBN[j]}')
                if v: N[j, i] = v['n']; Z[j, i] = v[key] if v['n'] >= 15 else np.nan
        im = ax.imshow(Z, cmap=DIV, norm=TwoSlopeNorm(0, -lim, lim), origin='lower', aspect='auto')
        for i in range(6):
            for j in range(6):
                if N[j, i]:
                    txt = f'{Z[j, i]:+.2f}\nn={N[j, i]}' if np.isfinite(Z[j, i]) else f'n={N[j, i]}'
                    ax.text(i, j, txt, ha='center', va='center', fontsize=7.5, color='#191919')
        ax.set_xticks(range(6)); ax.set_xticklabels(LBN, rotation=30); ax.set_yticks(range(6)); ax.set_yticklabels(PBN)
        ax.set_xlabel('比赛进度（已完成圈数比例）'); ax.set_ylabel('领跑者市场价格（去抽水）'); ax.set_title(t, fontsize=9.5)
        for s in ax.spines.values(): s.set_visible(False)
        fig.colorbar(im, ax=ax, shrink=.8)
    fig.suptitle(title, fontsize=11); fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def phase_fig(path):
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    for ax, d, t in zip(axs, ('A', 'B', 'C'), ('设计 A：2026 拟合 → 2025 检验（20 场）', '设计 B：2025 拟合 → 2026 检验（18 场）', '设计 C：滚动（2025 + 之前的 2026）→ 2026（18 场）')):
        bp = R['scores'][d]['by_phase']; x = np.arange(6)
        for k in ('Pr', 'Pm', 'Pf', 'Prc'):
            m = np.array([bp[ph][k]['mean'] for ph in LBN]); lo = np.array([bp[ph][k]['lo'] for ph in LBN]); hi = np.array([bp[ph][k]['hi'] for ph in LBN])
            ax.plot(x, m, color=CAT[k], lw=2, marker='o', ms=5, label=LAB[k]); ax.fill_between(x, lo, hi, color=CAT[k], alpha=.10, lw=0)
        ax.axhline(0, color='#666666', lw=1); ax.set_xticks(x); ax.set_xticklabels(LBN, rotation=30); ax.set_title(t, fontsize=9.5); ax.grid(axis='y', color='#e6e6e6', lw=.6)
        ax.set_xlabel('比赛进度')
    axs[0].set_ylabel('领跑者二元对数损失 − 市场（负 = 更准）'); axs[0].legend(fontsize=8, frameon=False, loc='upper right'); axs[0].set_ylim(-.3, .5)
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def pnl_fig(path):
    fig, ax = plt.subplots(figsize=(9, 4.2)); y = 0; ticks = []; labels = []
    for d, t in (('A', 'A: 2026→2025'), ('B', 'B: 2025→2026'), ('C', 'C: 滚动 2026')):
        for k in ('Pf', 'Prc', 'Pm', 'Pr'):
            o = R['decision'][d][k]['slip0']; pr = o['pnl_per_race']
            if pr.get('lo') is not None: ax.plot([pr['lo'], pr['hi']], [y, y], color=CAT[k], lw=2)
            ax.plot(pr['mean'] if pr.get('mean') is not None else 0, y, 'o', color=CAT[k], ms=7)
            ticks.append(y); labels.append(f'{t} | {LAB[k]}（{o["n"]} 笔，赢 {o["wins"]}）'); y -= 1
        y -= .6
    ax.axvline(0, color='#666666', lw=1); ax.set_yticks(ticks); ax.set_yticklabels(labels, fontsize=8); ax.set_xlabel('每场比赛盈亏（美元，每笔 10 美元，扣手续费，下一分钟成交）及 95% CI')
    ax.grid(axis='x', color='#e6e6e6', lw=.6); fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


heat_fig(R['heat']['pooled'], '领跑者生存：市场 vs 赛事模型（样本外合并：2025 设计 A + 2026 设计 C，38 场；n<15 的格子不着色）', HERE / 'fig1_survival_heatmap.png')
heat_fig(R['heat']['2025'], '同上，仅 2025（设计 A，20 场）', HERE / 'fig1b_heatmap_2025.png')
heat_fig(R['heat']['2026'], '同上，仅 2026（设计 C 滚动，18 场）', HERE / 'fig1c_heatmap_2026.png')
phase_fig(HERE / 'fig2_phase_logloss.png'); pnl_fig(HERE / 'fig3_decision_pnl.png'); print('ok')
