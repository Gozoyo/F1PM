"""Round 11: the 6+1 team as a data contract.  Each agent owns a fixed set of inputs (source, endpoint, fields, cadence, cutoff) and
writes one JSON handoff with a common header.  `SPEC` is the contract for a live weekend (example: 2026 Abu Dhabi GP, Yas Marina);
`replay(code)` rebuilds every handoff for a past race from the cached raw data (here: 2025 Abu Dhabi GP) and runs the model + decision
layer on it, so the whole chain is executable end to end.  No network access in replay mode."""
from r11 import *
import hashlib, datetime as dt
import core11 as C
OUT = HERE / 'handoffs'; OUT.mkdir(exist_ok=True)
OF = 'https://api.openf1.org/v1'; KAL = 'https://api.elections.kalshi.com/trade-api/v2'; PMG = 'https://gamma-api.polymarket.com'; PMC = 'https://clob.polymarket.com'

# ===================================================================== the contract (live weekend)
SPEC = {
 'A1 遥测分析师 (Pace & Timing)': dict(
   pre=[('排位成绩：每位车手最快圈、名次', f'{OF}/session_result?session_key=<Q>; {OF}/laps?session_key=<Q>', '排位结束 + 1 h（T1）', '赛前 DF4/RF：排位差距 gap = min(3, 车手最快 − 杆位)'),
        ('发车格（含处罚后的名次）', f'{OF}/starting_grid?session_key=<Q>', 'T1（处罚公告后更新）', '赛前：log(发车位)'),
        ('FP2/FP3 长距离节奏（可选，只做核对）', f'{OF}/laps?session_key=<FP2>', 'FP3 结束', '不进模型（第二轮实验：LR_team/LR_drv 变差）')],
   live=[('每圈：每位车手圈结束时间、圈速', f'{OF}/laps?session_key=<R>&date_start>=<last>', '每 20–60 s 轮询', '领跑者 / P2、领先差距 gap（秒）'),
         ('名次、间隔', f'{OF}/position, {OF}/intervals', '每 20–60 s', 'gap、最近 3 圈差距变化 dg3')]),
 'A2 比赛策略师 (Tyres & Pits)': dict(
   pre=[('赛道历史进站损失、预计停站数', '历史 OpenF1 pit + laps（往年同赛道）', '赛前', 'MC 参数；领跑者是否还欠一次进站'),
        ('各车手可用轮胎（新/旧套数，可选）', 'FIA 文件（手工）', 'T1', '记录，不进模型')],
   live=[('每位车手当前配方、胎龄', f'{OF}/stints?session_key=<R>', '每圈', '赛事风险模型：胎龄差 td、配方差 cdiff、owedL / owed2'),
         ('进站记录（进站圈、维修区时间）', f'{OF}/pit?session_key=<R>', '每圈', 'pitL / pit2 标记')]),
 'A3 赛道与围场情报 (原“记者”)': dict(
   pre=[('赛道描述量：超车次数、SC/VSC 率、是否街道赛', '往年 OpenF1 laps / race_control，向全体均值收缩（只用往年）', '赛季开始前即可', '赛事风险模型 OD / scvsc / street；风控'),
        ('车手 / 车队近期成绩（状态）', f'{OF}/session_result（本季及往年各站正赛）', '上一站结束后', 'DF4 的“近期状态”（半衰期 4 场）、车队强度'),
        ('参赛名单、换人、发车处罚', f'{OF}/drivers?session_key=<R>; FIA 文件', 'T1', '名单一致性检查（输入闸门）'),
        ('天气预报（降雨概率）', f'{OF}/weather（历史）; 气象预报（手工）', 'T1', '湿地比赛不交易（模型只在干地验证）')],
   live=[('赛事控制：SC / VSC / 红旗 / 黄旗 / 处罚', f'{OF}/race_control?session_key=<R>', '每 20 s', '赛事风险模型 SC/VSC/RED；决策闸门（黄旗、红旗时暂停下单）'),
         ('赛道天气（降雨）', f'{OF}/weather?session_key=<R>', '每分钟', '降雨 → 暂停交易')]),
 'A4 预测研究员 (Data QA & Model Registry)': dict(
   pre=[('各代理交接的完整性、时间戳、同一赛事与截止时间', '读取 A1–A3、A6 的交接文件', 'T1', '输入闸门：任一项失败 → 不发布 / 不交易'),
        ('模型版本、滚动重拟合记录、最近 10 场表现', '本地注册表', '每站赛后', '发布闸门：模型最近表现不差于市场')],
   live=[('圈数 ↔ 分钟对齐、领跑者一致性、报价陈旧度', '读取 A1、A6 的实时数据', '每分钟', '数据异常 → 冻结决策')]),
 'A5 模拟引擎 (Models)': dict(
   pre=[('DF4（Plackett–Luce）+ RF 集成，与市场融合', 'A1/A3 特征 + A6 价格', 'T1', '赛前概率 π = DF4^.25 · RF^.25 · 市场^.5（归一化）')],
   live=[('再校准（全合约）、市场风险模型、赛事风险模型、融合；MC 作参考', 'A1/A2/A3 状态 + A6 价格', '每分钟', '每位车手的夺冠概率；领跑者生存概率')]),
 'A6 市场分析师 (Market)': dict(
   pre=[('Kalshi 冠军市场：每个车手合约的买价/卖价、深度', f'{KAL}/events?series_ticker=KXF1RACE; {KAL}/markets/<ticker>/orderbook', 'T1 及之后每分钟', '加法去抽水 pa；可成交价'),
        ('Polymarket 同一市场（交叉核对）', f'{PMG}/events?slug=...; {PMC}/prices-history?market=<token>&fidelity=1', 'T1', '一致性检查（两市场差距过大 → 不交易）')],
   live=[('Kalshi 1 分钟 K 线 / 盘口', f'{KAL}/series/KXF1RACE/markets/<ticker>/candlesticks?period_interval=1; orderbook', '每分钟', '买价、卖价、成交量；下一分钟成交价'),
         ('手续费表', 'Kalshi 费用表：0.07·C·P·(1−P)，向上取整到美分', '赛季', '净优势计算')]),
 'A7 决策经理 (Decision)': dict(
   pre=[('赛前交易：净优势 = π − 卖价 − 手续费 > 0.02，1/4 Kelly，单场 ≤ 5%', 'A5 + A6', 'T1 → 熄灯', '下单 / 不下单 + 日志')],
   live=[('赛中交易：只交易当前领跑者合约，再校准净优势 > δ，进度 ≥ f_min；参数只用本季更早的比赛选择', 'A5 + A6 + A3 闸门', '每圈第一分钟', '下单 / 不下单 + 日志')]),
}


def header(agent, event, cutoff, sources):
    return dict(run_id=f'R11-{event}-{agent.split()[0]}', event_id=event, agent=agent, mode='REPLAY_FROM_CACHE', forecast_cutoff_utc=cutoff,
                analysis_run_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'), sources=sources, target_post_race_data_used_for_pre_race=False, status='READY')


def sha(p):
    p = Path(p); return hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.exists() else None


# ===================================================================== replay of a past race
def replay(code='2025_Yas Marina Circuit'):
    pr = load_pkl(REV / 'round2' / 'form' / 'preds.pkl'); D = pr['D']; i = [k for k, d in enumerate(D) if d['code'] == code][0]; d = D[i]
    PP = load_pkl(REV / 'round8' / 'cache' / 'prerace_preds.pkl')['P'][i]
    PRE = {z['i']: z for z in load_pkl(REV / 'round6' / 'backtest' / 'prerace.pkl')['recs']}[i]
    T1 = dt.datetime.fromtimestamp(d['T1'], dt.timezone.utc).isoformat(); ev = code.replace(' ', '_'); od = OUT / ev; od.mkdir(exist_ok=True)
    L = C.L[code]; Z = load_pkl(CACHE / 'in11.pkl'); ROWS = Z['ROWS'][code]; E = load_pkl(CACHE / 'eval11.pkl'); prm = E['decision']['_choices']['RC'].get(code)
    src_laps = REV / 'round7' / 'cache' / 'laps.pkl'; src_pre = REV / 'round2' / 'form' / 'preds.pkl'; src_k = REV / 'round9' / 'cache' / 'panels.pkl'
    H = {}
    H['A1'] = dict(header('A1 Telemetry', ev, T1, [dict(path=str(src_pre), sha=sha(src_pre)), dict(path=str(src_laps), sha=sha(src_laps))]),
                   pre=dict(drivers=d['ac'], grid=[int(round(math.exp(x))) for x in d['f']['lg']] if 'lg' in d['f'] else None, quali_gap_s=[round(float(x), 3) for x in d['f']['gap']]),
                   live=[dict(lap=r['n'], leader=r['leader'], p2=r['p2'], gap_s=round(r['gap'], 3), status=r['stat']) for r in L['rows']])
    H['A2'] = dict(header('A2 Strategist', ev, T1, [dict(path=str(src_laps), sha=sha(src_laps))]),
                   live=[dict(lap=r['n'], tyre_age_leader=r['ageL'], tyre_age_p2=r['age2'], compound_leader=['S', 'M', 'H', 'I', 'W'][r['cL']], compound_p2=['S', 'M', 'H', 'I', 'W'][r['c2']],
                              leader_owes_stop=r['owedL'], p2_owes_stop=r['owed2'], leader_pitted=r['pitL'], p2_pitted=r['pit2']) for r in L['rows']])
    tk = C.tk(code, None)
    H['A3'] = dict(header('A3 Track & Paddock', ev, T1, [dict(path=str(src_laps), sha=sha(src_laps)), dict(path=str(src_pre), sha=sha(src_pre))]),
                   pre=dict(circuit=L['circuit'], track_z=tk, wet_share=L['wet'], driver_form_DF4=[round(float(x), 3) for x in d['f']['DF4']], teams=d['team']),
                   live=[dict(lap=r['n'], status=r['stat']) for r in L['rows'] if r['stat'] != 'GREEN'])
    pa = np.asarray(PRE['MK']['T1']['pa'], float)
    H['A6'] = dict(header('A6 Market', ev, T1, [dict(path=str(src_k), sha=sha(src_k))]),
                   pre=dict(kalshi_T1_devig=dict(zip(d['ac'], np.round(pa, 4).tolist())), n_quoted=PRE['MK']['T1'].get('nquoted')),
                   live=[dict(lap=o['n'], leader_price_devig=round(o['p'], 4), bid=float(C.P[code]['bid'][o['k'], o['j']]), ask=float(C.P[code]['ask'][o['k'], o['j']])) for o in ROWS])
    gates = dict(same_event=True, cutoff_ok=True, grid_complete=bool(len(d['ac']) >= 18), kalshi_quotes=bool(PRE['MK']['T1'].get('ok', True)), dry=L['wet'] <= .05,
                 lap_minute_alignment=bool(all(o['j'] >= 0 for o in ROWS)))
    H['A4'] = dict(header('A4 Researcher', ev, T1, []), gates=gates, release=all(gates.values()),
                   model_versions=dict(prerace='DF4 + RF_4f + Kalshi, log-linear .25/.25/.5 (round 11)', inrace='recalibration fitted on earlier races of the same season (round 11)'))
    def g(ps, ws):
        l = sum(w * np.log(np.maximum(np.asarray(p, float), 1e-6) / np.maximum(np.asarray(p, float), 1e-6).sum()) for p, w in zip(ps, ws)); e = np.exp(l - l.max()); return e / e.sum()
    pi = g([PP['DF4'], PP['RF_4f'], pa], [.25, .25, .5])
    H['A5'] = dict(header('A5 Simulation', ev, T1, [dict(path=str(REV / 'round8' / 'cache' / 'prerace_preds.pkl'), sha=sha(REV / 'round8' / 'cache' / 'prerace_preds.pkl'))]),
                   pre={a: dict(DF4=round(float(x), 4), RF=round(float(y), 4), market=round(float(z), 4), ensemble=round(float(w), 4)) for a, x, y, z, w in zip(d['ac'], PP['DF4'], PP['RF_4f'], pa, pi) if w > .01},
                   live=[dict(lap=o['n'], leader=C.P[code]['AC'][o['j']], market=round(o['p'], 4), recal=round(o['P_RC'], 4), race_hazard=round(o['Pr'], 4), market_hazard=round(o['P_MH'], 4), fused=round(o['P_F'], 4)) for o in ROWS])
    # A7: pre-race decision (net edge > .02 at the T1 ask) and in-race decisions (the round 11 rule, parameters chosen on earlier 2025 races)
    ask = np.asarray(PRE['MK']['T1']['ask'], float); pre_dec = []
    for a, p, k in zip(d['ac'], pi, ask):
        if np.isfinite(k) and .01 <= k <= .99:
            e = p - k - fee(k)
            if e > .02: pre_dec.append(dict(driver=a, side='YES', model=round(float(p), 4), ask=float(k), net_edge=round(float(e), 4)))
    live_dec = [b for b in E['decision']['RC']['bets'] if b['race'] == code]
    H['A7'] = dict(header('A7 Manager', ev, T1, []), release=H['A4']['release'], prerace_orders=pre_dec, inrace_rule_params=prm,
                   inrace_orders=[dict(lap=b['n'], side=b['side'], leader_price=round(b['price'], 3), model=round(b['prob'], 3), fill=b['fill'], result_pnl_usd=round(b['pnl'], 2)) for b in live_dec],
                   winner=L['winner'])
    for k, v in H.items(): jdump(v, od / f'{k}.json')
    return {k: (len(v.get('live', [])), len(v.get('pre', {})) if isinstance(v.get('pre'), dict) else 0) for k, v in H.items()}, H['A7']


if __name__ == '__main__':
    jdump(SPEC, HERE / 'agent_data_contract.json')
    s, a7 = replay(); print(s); print(json.dumps(a7, ensure_ascii=False, indent=1)[:2500])
