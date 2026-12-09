"""Round 12 figures."""
from r12 import *
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
plt.rcParams.update({'font.family': ['Microsoft YaHei', 'SimHei', 'DejaVu Sans'], 'axes.unicode_minus': False, 'font.size': 9,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#999999', 'xtick.color': '#666666', 'ytick.color': '#666666'})
DIV = LinearSegmentedColormap.from_list('div', ['#1757ac', '#84b9f3', '#efefef', '#f3a3a3', '#c62f30'])
SEQ = LinearSegmentedColormap.from_list('seq', ['#1757ac', '#84b9f3', '#efefef'])
CAT = ['#257de0', '#00b894', '#f2a600', '#f47230', '#6a4ce2', '#ee7fac', '#7a7a7a']
PRE = json.loads((HERE / 'prerace12.json').read_text()); PK = load_pkl(CACHE / 'prerace12.pkl')
R = load_pkl(CACHE / 'eval12.pkl'); DP = load_pkl(CACHE / 'dec_pre12.pkl'); Z = load_pkl(CACHE / 'in12x.pkl')
PHN = ['0-25%', '25-75%', '75-100%']


def star(ci): return '*' if ci.get('lo') is not None and (ci['lo'] > 0 or ci['hi'] < 0) else ''


def fig_pre():
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw=dict(width_ratios=[1.1, 1]))
    ax = axs[0]; G = np.array(PK['GRID3']); M = PK['M46'].mean(0); d = M - M.min(); s = PRE['46']['surface']
    sc = ax.scatter(G[:, 0], G[:, 1], c=d, cmap=SEQ.reversed(), vmin=0, vmax=.06, s=95, marker='s', lw=0)
    W1 = np.array(s['within_1se']); ax.scatter(W1[:, 0], W1[:, 1], s=95, marker='s', facecolor='none', edgecolor='#555555', lw=.6)
    for w, sh in s['boot_argmin_top'][:8]: ax.scatter(w[0], w[1], s=1500 * sh, color='#f2a600', alpha=.55, lw=0)
    ax.scatter(.25, .25, marker='*', s=260, color='#c62f30', zorder=5, label='采用的先验 .25/.25/.5')
    ax.scatter(s['best'][0], s['best'][1], marker='X', s=120, color='#222222', zorder=5, label=f'46 场内最优 {s["best"][0]:.2f}/{s["best"][1]:.2f}/{1 - s["best"][0] - s["best"][1]:.2f}')
    ax.scatter([], [], s=80, color='#f2a600', alpha=.55, label='重抽样后“最优点”出现的频率'); ax.scatter([], [], s=60, marker='s', facecolor='none', edgecolor='#555555', label='与最优相差 < 1 个标准误')
    ax.set_xlabel('DF4 权重 wD'); ax.set_ylabel('RF 权重 wR'); ax.set_title(f'(a) 权重面（市场权重 = 1 − wD − wR）：{s["n_within_1se"]}/231 个组合与最优无显著差别', fontsize=9.5)
    fig.colorbar(sc, ax=ax, shrink=.8, label='平均对数损失 − 最优（越浅越好）'); ax.legend(frameon=False, fontsize=7.5, loc='upper right')
    ax = axs[1]; N = PRE['46']['nested']; keys = ['fixed prior', 'nested n0=40', 'nested n0=20', 'nested n0=10', 'nested n0=5', 'nested n0=0', 'bagged']
    lab = {'fixed prior': '固定先验 .25/.25/.5', 'nested n0=0': '每场按历史最优（不收缩）', 'nested n0=5': '向先验收缩 n0=5', 'nested n0=10': '向先验收缩 n0=10',
           'nested n0=20': '向先验收缩 n0=20', 'nested n0=40': '向先验收缩 n0=40', 'bagged': '重抽样平均权重'}
    for y, k in enumerate(keys):
        o = N[k]['minus_kalshi']; ax.errorbar(o['mean'], y, xerr=[[o['mean'] - o['lo']], [o['hi'] - o['mean']]], fmt='o', color=CAT[0] if k == 'fixed prior' else '#7a7a7a', capsize=3, ms=6)
        ax.text(o['hi'] + .005, y, f'{o["mean"]:+.3f}', va='center', fontsize=8)
    ax.axvline(0, color='#666666', lw=1); ax.set_yticks(range(len(keys))); ax.set_yticklabels([lab[k] for k in keys]); ax.invert_yaxis()
    ax.set_xlabel('对数损失 − Kalshi（负 = 更准；36 场测试，权重只用更早比赛选）'); ax.set_title('(b) 用数据去“挑”权重反而更差：越靠近先验越好', fontsize=9.5); ax.grid(axis='x', color='#e6e6e6')
    fig.tight_layout(); fig.savefig(HERE / 'fig1_prerace_weights.png', dpi=160); plt.close(fig)


def fig_phase():
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.6), gridspec_kw=dict(width_ratios=[1.2, 1, 1]))
    ax = axs[0]; bp = R['scores']['pooled']['by_phase']; x = np.arange(3)
    for i, (k, nm) in enumerate((('P_RC0', '校准去抽水（市场生存）'), ('P_R', '赛事生存'), ('P_MC', '蒙特卡洛'), ('P_S_ph', '四合一分阶段融合'), ('P_PX5', '分阶段专家'))):
        m = [bp[p][k]['mean'] for p in PHN]; lo = [bp[p][k]['lo'] for p in PHN]; hi = [bp[p][k]['hi'] for p in PHN]
        ax.plot(x + (i - 2) * .04, m, color=CAT[i], lw=2, marker='o', ms=5, label=nm); ax.vlines(x + (i - 2) * .04, lo, hi, color=CAT[i], lw=1, alpha=.6)
    ax.axhline(0, color='#666666', lw=1); ax.set_xticks(x); ax.set_xticklabels(PHN); ax.set_xlabel('比赛进度'); ax.set_ylabel('领跑者对数损失 − 原始市场（负 = 更准）')
    ax.set_title('(a) 谁在哪个阶段更准（28 场测试，赛季内滚动）', fontsize=9.5); ax.legend(frameon=False, fontsize=7.5); ax.grid(axis='y', color='#e6e6e6'); ax.set_ylim(-.2, .4)
    EXN = ['原始市场', '校准去抽水', '四合一融合', '赛事生存', '蒙特卡洛']
    for ax, s in zip(axs[1:], ('2025', '2026')):
        last = Z['SEASONS'][s][-1]; w = np.array(Z['PX_W'][last]); left = np.zeros(3)
        for e in range(5):
            ax.barh(np.arange(3), w[:, e], left=left, color=CAT[[6, 0, 3, 1, 2][e]], edgecolor='white', lw=2, label=EXN[e]); left += w[:, e]
        for p in range(3):
            e = int(np.argmax(w[p])); ax.text(.5, p, f'{EXN[e]} {w[p, e]:.0%}', ha='center', va='center', fontsize=8.5, color='white' if w[p, e] > .5 else '#222222')
        ax.set_yticks(range(3)); ax.set_yticklabels(PHN); ax.invert_yaxis(); ax.set_xlim(0, 1); ax.set_xlabel('权重（赛季最后一场时）')
        ax.set_title(f'({"b" if s == "2025" else "c"}) {s}：在线学到的“分阶段负责人”', fontsize=9.5)
    h, l = axs[2].get_legend_handles_labels(); fig.legend(h, l, frameon=False, fontsize=8, loc='lower center', bbox_to_anchor=(.68, 0), ncol=5)
    fig.tight_layout(rect=(0, .06, 1, 1)); fig.savefig(HERE / 'fig2_inrace_phase_experts.png', dpi=160); plt.close(fig)


def heat(ax, cells, rows, cols, keyf, title, xl, yl, nmin=5, vlim=.3, label='每张合约：胜 − 成交价 − 手续费（美元）'):
    Zm = np.full((len(rows), len(cols)), np.nan); N = np.zeros_like(Zm, dtype=int)
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            v = cells.get(keyf(r, c))
            if v: N[i, j] = v['n']; Zm[i, j] = v['net'] if v['n'] >= nmin else np.nan
    im = ax.imshow(Zm, cmap=DIV.reversed(), norm=TwoSlopeNorm(0, -vlim, vlim), origin='lower', aspect='auto')
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            if N[i, j]:
                v = cells[keyf(r, c)]; ax.text(j, i, (f'{v["net"]:+.2f}{star(v["net_boot"])}\n' if np.isfinite(Zm[i, j]) else '') + f'n={N[i, j]}', ha='center', va='center', fontsize=7.5)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, fontsize=8); ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows, fontsize=8); ax.set_xlabel(xl); ax.set_ylabel(yl)
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.set_title(title, fontsize=9.5); return im


def fig_dec_pre():
    fig, axs = plt.subplots(1, 2, figsize=(14, 5)); H = DP['heat']
    im = heat(axs[0], H['cells'], H['ABN'], H['DBN'], lambda r, c: f'{r}|{c}', '(a) 赛前：买 YES 的实际净优势（46 场 × 可交易合约）', '模型 − 市场（去抽水概率差）', '排位后卖价 ask', nmin=3, vlim=.4)
    fig.colorbar(im, ax=axs[0], shrink=.8, label='每张合约：胜 − 卖价 − 手续费（蓝 = 赚）')
    ax = axs[1]; n = DP['nested']
    for k, c, nm in (('slip0', CAT[0], '决策模型 1（参数只用更早比赛选）'), ('slip2', CAT[1], '同上，成交价 +2c')):
        ax.plot(np.cumsum(n[k]['per_race']), color=c, lw=2, label=nm)
    ax.plot(np.cumsum(DP['baseline_buy_favourite']['per_race']), color='#7a7a7a', lw=1.4, ls='--', label='对照：每场买市场热门')
    ax.axhline(0, color='#666666', lw=1); ax.set_xlabel('测试比赛序号（2025 第 11 站起，共 36 场）'); ax.set_ylabel('累计盈亏（美元，每个仓位 10 美元，扣费）')
    o = n['slip0']['pnl_per_race']; ax.set_title(f'(b) 赛前决策回测：{o["mean"]:+.2f} 美元/场 [{o["lo"]:+.2f}, {o["hi"]:+.2f}]', fontsize=9.5); ax.legend(frameon=False, fontsize=8); ax.grid(axis='y', color='#e6e6e6')
    fig.tight_layout(); fig.savefig(HERE / 'fig3_decision_prerace.png', dpi=160); plt.close(fig)


def fig_dec_in():
    fig, axs = plt.subplots(1, 3, figsize=(18, 5), gridspec_kw=dict(width_ratios=[1, 1.15, 1.1]))
    FBN = ['0-25%', '25-50%', '50-75%', '75-100%']; PBN = ['<30c', '30-50c', '50-70c', '70-85c', '>=85c']
    im = heat(axs[0], R['heat_net'], PBN, FBN, lambda r, c: f'{c}|{r}|YES', '(a) 买领跑者 YES 的实际净优势（38 场，描述性）', '比赛进度', '领跑者去抽水价格', nmin=12)
    hd = R['heat_disagree']; EBN = hd['EBN']
    im = heat(axs[1], hd['cells']['P_S_ph'], PHN, EBN, lambda r, c: f'{r}|{c}', '(b) 模型说的优势 vs 实际净优势（28 场测试）', '模型优势 = 融合概率 − 卖价 − 手续费（美分）', '比赛进度', nmin=5)
    fig.colorbar(im, ax=axs[1], shrink=.8, label='实际：胜 − 下一分钟卖价 − 手续费（蓝 = 赚）')
    ax = axs[2]; D = R['decision']; i = 0
    for r, nm in (('RC0', '校准去抽水 + 净优势'), ('RC0+agree', '同上 + 赛事生存/MC 同向'), ('S_ph+agree', '融合 + 三者同向'), ('S_ph', '融合 + 净优势'), ('PX', '分阶段专家 + 净优势')):
        per = D[r]['pooled']['slip0']['per_race']; ax.plot(np.cumsum(per), color=CAT[i], lw=2.4 if r == 'RC0+agree' else 1.5, label=f'{nm}  {np.mean(per):+.2f}/场'); i += 1
    ax.axhline(0, color='#666666', lw=1); ax.set_xlabel('测试比赛（2025 的 15 场，然后 2026 的 13 场）'); ax.set_ylabel('累计盈亏（美元，每笔 10 美元，扣费，下一分钟成交）')
    ax.axvline(14.5, color='#bbbbbb', lw=1, ls=':'); ax.set_title('(c) 赛中决策规则（参数只用本季更早比赛选）', fontsize=9.5); ax.legend(frameon=False, fontsize=7.5); ax.grid(axis='y', color='#e6e6e6')
    fig.suptitle('* = 按比赛重抽样 95% CI 不含 0；Kalshi 手续费 0.07·c·(1−c)', fontsize=9)
    fig.tight_layout(); fig.savefig(HERE / 'fig4_decision_inrace.png', dpi=160); plt.close(fig)


fig_pre(); fig_phase(); fig_dec_pre(); fig_dec_in(); print('ok')
