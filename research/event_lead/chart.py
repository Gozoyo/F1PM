import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
EL = Path(__file__).resolve().parent; J = lambda n: json.loads((EL / n).read_text('utf8')); p1, p2, p3, p4 = [J(f'part{i}.json') for i in (1, 2, 3, 4)]
plt.rcParams.update({'font.family': ['Microsoft YaHei', 'SimHei', 'DejaVu Sans'], 'axes.unicode_minus': False, 'font.size': 9.5, 'axes.edgecolor': '#c3c2b7', 'axes.labelcolor': '#52514e', 'xtick.color': '#52514e', 'ytick.color': '#52514e', 'text.color': '#0b0b0b', 'figure.facecolor': '#fcfcfb', 'axes.facecolor': '#fcfcfb', 'axes.spines.top': False, 'axes.spines.right': False})
B, R, G, MUT = '#2a78d6', '#eb6834', '#1baf7a', '#898781'; fig, ax = plt.subplots(2, 2, figsize=(14, 9.5))
a = ax[0, 0]; nm = [('ANY_LEADSET', '任一强信号'), ('YELLOW_any', '黄旗/双黄旗'), ('b_slow_car', '慢车 <60km/h 5秒'), ('c1_iv_silent', '间隔数据中断'), ('DY_AND_SLOW', '双黄旗+慢车'), ('c2_lap_overdue', '圈时超 20 秒'), ('a6_rain_grip', '雨/湿滑消息'), ('d2_radio', '车队无线电密集'), ('a4_incident', '事故记录'), ('d1_rain_on', '降雨标志')]
y = np.arange(len(nm))[::-1]; s = [p1['signals'][k] for k, _ in nm]; a.barh(y, [100 * v['share120'] for v in s], height=.55, color=B)
for yy, v in zip(y, s): a.text(100 * v['share120'] + 1, yy, f"提前 {v['lead120_med_iqr'][0]:.0f} 秒 · 误报 {v['fa_per_hour']:.1f}/时 · 精度 {100 * v['precision120']:.0f}%", va='center', color='#52514e', fontsize=8.5)
a.set_yticks(y, [n for _, n in nm]); a.set_xlim(0, 135); a.set_xticks([0, 25, 50, 75, 100]); a.set_xlabel('宣布前 120 秒内出现过该信号的事件占比 (%)'); a.set_title(f"1 信号领先：118 次绿旗下的 SC/VSC/红旗（2023–26）", loc='left')
a = ax[0, 1]; off = np.array(p2['mid']['SC']['offsets']); xs = np.arange(len(off))
for k, c, l in (('SC', B, f"安全车 (n={p2['mid']['SC']['events']})"), ('VSC', R, f"虚拟安全车 (n={p2['mid']['VSC']['events']})"), ('control', MUT, f"随机对照 (n={p2['mid']['control']['events']})")):
    v = 100 * np.array(p2['mid'][k]['pooled']); a.plot(xs, v, color=c, lw=2, marker='o', ms=5, label=l)
a.axvline(list(off).index(0), color='#c3c2b7', lw=1); a.text(list(off).index(0) + .08, 103, '宣布', color='#52514e', fontsize=8.5); a.set_xticks(xs, [str(o) for o in off]); a.set_xlabel('距宣布的秒数（刻度不等距）'); a.set_ylabel('已完成的移动占比 (%)'); a.grid(axis='y', color='#e1e0d9', lw=.7); a.legend(frameon=False, loc='upper left'); a.set_title('2 市场：宣布前不比随机时刻走得多，安全车在宣布后 30 秒跳', loc='left')
a = ax[1, 0]
for e, c, l in (('SC', B, '安全车'), ('VSC', R, '虚拟安全车')):
    w = [r for r in p3['rows'] if r['s'] == e]; a.scatter([100 * r['d'] for r in w], [100 * r['mv'] for r in w], s=34, color=c, edgecolor='#fcfcfb', lw=1, label=l)
lm = 75; a.plot([-30, 30], [-30, 30], color=MUT, lw=1, ls='--'); a.text(21, 25, '1:1', color='#52514e'); a.axhline(0, color='#c3c2b7', lw=.8); a.axvline(0, color='#c3c2b7', lw=.8); A = p3['accuracy']['both|d|mv']; a.set_xlabel('预计算表：宣布后概率变化（百分点）'); a.set_ylabel('市场 10 分钟实际变化（分）'); a.legend(frameon=False, loc='upper left')
a.set_title(f"3 条件表：r={A['pearson']:.2f} [{A['pearson_ci'][0]:.2f}, {A['pearson_ci'][1]:.2f}]，方向对 {100 * A['sign_agree']:.0f}%（33 次事件）", loc='left')
a = ax[1, 1]; rows = [('decl|th0.03|tape|lat5', '宣布 +5 秒'), ('alarm|th0.03|tape|lat5', '每次强信号 +5 秒（含误报）'), ('hazard0.3|th0.03|tape|lat5', '风险模型 ≥0.30'), ('oracle|th0.03|tape|lat5', '神谕：只做真事件的信号\n（现实做不到）'), ('decl|th0.03|candle|lat5', '宣布 +5 秒，按分钟报价成交')]
y = np.arange(len(rows))[::-1]
for yy, (k, l) in zip(y, rows):
    v = p3['sim'][k]; c = MUT if 'oracle' in k else B; lo, hi = v['ci_per_race_c']; a.plot([lo, hi], [yy, yy], color=c, lw=2); a.plot(v['pnl_per_race_c'], yy, 'o', color=c, ms=8); a.text(36, yy, f"{v['pnl_per_race_c']:+.1f}，{v['trades']} 笔", va='center', color='#52514e')
a.axvline(0, color='#52514e', lw=1); a.set_yticks(y, [l for _, l in rows]); a.set_xlim(-38, 52); a.set_ylim(-.6, len(rows) - .4); a.grid(axis='x', color='#e1e0d9', lw=.7); a.set_xlabel('每场净盈亏（分，每笔 1 张合约，扣点差和手续费；95% 区间）'); a.set_title('4 交易：没有一条可执行的规则区间在 0 以上', loc='left')
fig.tight_layout(pad=2); fig.savefig(EL / 'event_lead.png', dpi=150)
h = p1['hazard']; R_ = dict(counts=p1['counts'], signals=p1['signals'], signals_by_type=p1['signals_by_type'], signals_2026=p1['signals_2026'], escalation=p1['escalation_signals'], hazard=h, part2={k: v for k, v in p2.items()}, part3={k: v for k, v in p3.items() if k != 'rows'}, part4=p4, seeds=dict(bootstrap=598, mc=598))
(EL / 'results.json').write_text(json.dumps(R_, indent=1, ensure_ascii=False), 'utf8')
