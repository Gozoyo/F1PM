"""Round 11 figures."""
from r11 import *
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
plt.rcParams.update({'font.family': ['Microsoft YaHei', 'SimHei', 'DejaVu Sans'], 'axes.unicode_minus': False, 'font.size': 9,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#999999', 'xtick.color': '#666666', 'ytick.color': '#666666'})
R = load_pkl(CACHE / 'eval11.pkl'); Z = load_pkl(CACHE / 'in11.pkl')
FBN = ['0-25%', '25-50%', '50-75%', '75-100%']; PBN = ['<30c', '30-50c', '50-70c', '70-85c', '>=85c']
DIV = LinearSegmentedColormap.from_list('div', ['#1757ac', '#84b9f3', '#efefef', '#f3a3a3', '#c62f30'])
CAT = {'RC': '#257de0', 'F': '#00b894', 'F+agree': '#f2a600', 'MH': '#f47230', 'Cell': '#6a4ce2', 'RC+Cell': '#ee7fac'}
LAB = {'RC': '再校准 + 净优势规则', 'F': '融合生存模型', 'F+agree': '融合 + 一致闸门', 'MH': '市场风险模型', 'Cell': '热图格子规则', 'RC+Cell': '再校准 + 格子'}


def heat():
    fig, axs = plt.subplots(1, 3, figsize=(16, 5))
    for ax, s, side, t in ((axs[0], 'pooled', 'YES', '(a) 买领跑者 YES：实际净优势（38 场合并）'), (axs[1], 'pooled', 'NO', '(b) 买领跑者 NO：实际净优势（38 场合并）'), (axs[2], None, None, '(c) 预测模型相对市场的对数损失差（赛季内滚动，28 场）')):
        if s:
            H = R['heat_net'][s]; Zm = np.full((5, 4), np.nan); N = np.zeros((5, 4), int)
            for i, f in enumerate(FBN):
                for j, p in enumerate(PBN):
                    v = H.get(f'{f}|{p}|{side}')
                    if v: N[j, i] = v['n']; Zm[j, i] = v['net'] if v['n'] >= 12 else np.nan
            im = ax.imshow(Zm, cmap=DIV, norm=TwoSlopeNorm(0, -.3, .3), origin='lower', aspect='auto')
            for i in range(4):
                for j in range(5):
                    if N[j, i]:
                        v = H.get(f'{FBN[i]}|{PBN[j]}|{side}'); ci = v['net_boot']
                        star = '*' if ci.get('lo') is not None and (ci['lo'] > 0 or ci['hi'] < 0) else ''
                        ax.text(i, j, (f'{Zm[j, i]:+.3f}{star}\n' if np.isfinite(Zm[j, i]) else '') + f'n={N[j, i]}', ha='center', va='center', fontsize=8)
            ax.set_xticks(range(4)); ax.set_xticklabels(FBN); ax.set_yticks(range(5)); ax.set_yticklabels(PBN); ax.set_xlabel('比赛进度'); ax.set_ylabel('领跑者去抽水价格')
            for sp in ax.spines.values(): sp.set_visible(False)
            fig.colorbar(im, ax=ax, shrink=.8, label='每张合约：胜 − 成交价 − 手续费（美元）')
        else:
            bp = R['scores']['pooled']['by_phase']; x = np.arange(4)
            for k, c, nm in (('P_RC', '#257de0', '再校准'), ('P_MH', '#f47230', '市场风险模型'), ('P_F', '#00b894', '融合'), ('Pr', '#6a4ce2', '赛事风险模型')):
                m = [bp[ph][k]['mean'] for ph in FBN]; lo = [bp[ph][k]['lo'] for ph in FBN]; hi = [bp[ph][k]['hi'] for ph in FBN]
                ax.plot(x, m, color=c, lw=2, marker='o', ms=5, label=nm); ax.fill_between(x, lo, hi, color=c, alpha=.10, lw=0)
            ax.axhline(0, color='#666666', lw=1); ax.set_xticks(x); ax.set_xticklabels(FBN); ax.set_xlabel('比赛进度'); ax.set_ylabel('− 市场（负 = 更准）'); ax.legend(frameon=False, fontsize=8); ax.grid(axis='y', color='#e6e6e6')
        ax.set_title(t, fontsize=9.5)
    fig.suptitle('* = 按比赛重抽样 95% CI 不含 0；成交 = 下一分钟卖价/买价，含 Kalshi 手续费 0.07·c·(1−c)；n < 12 不着色', fontsize=9)
    fig.tight_layout(); fig.savefig(HERE / 'fig1_net_edge_heatmap.png', dpi=160); plt.close(fig)


def cum():
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.4), sharey=True)
    for ax, s in zip(axs, ('2025', '2026')):
        races = Z['SEASONS'][s][Z['W']:]
        for r in ('RC', 'F', 'F+agree', 'MH', 'Cell', 'RC+Cell'):
            per = R['decision'][r][s]['slip0']['per_race']; ax.plot(range(1, len(per) + 1), np.cumsum(per), color=CAT[r], lw=2.4 if r == 'RC' else 1.4, label=LAB[r], marker='o', ms=3)
        ax.axhline(0, color='#666666', lw=1); ax.set_xticks(range(1, len(races) + 1)); ax.set_xticklabels([c.replace('2025_', '')[:6] for c in races], rotation=60, fontsize=7.5)
        ax.set_title(f'{s} 赛季（前 {Z["W"]} 场为热身，参数只用本季更早的比赛选择）', fontsize=9.5); ax.grid(axis='y', color='#e6e6e6')
    axs[0].set_ylabel('累计盈亏（美元，每笔 10 美元，扣费，下一分钟成交）'); axs[0].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(HERE / 'fig2_decision_cumulative.png', dpi=160); plt.close(fig)


heat(); cum(); print('ok')
