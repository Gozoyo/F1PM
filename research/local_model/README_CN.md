# F1 预测市场本地模型（local_model）

只读公开数据，只做模拟，不登录、不下单。需要 Python 3.12 + numpy、pandas、matplotlib（不需要 scipy）。随机种子固定（598；自助法为 1）。

## 1. 如何运行

在 `review\local_model\` 下：

```powershell
python -X utf8 run_all.py
```

```powershell
python -X utf8 name_blind.py
```

```powershell
python -X utf8 market_eval.py
```

```powershell
python -X utf8 inrace_trade.py
```

Austin 部分在 `review\austin\` 下，依次运行 `prerace_austin.py`、`run_inrace.py`、`analyse_austin.py`、`track_compare.py`。`inrace_trade.py` 需要先有 `run_all.py` 和 `run_inrace.py` 的输出。下载脚本 `fetch_openf1.py`、`fetch_kalshi.py` 有缓存，文件已存在就不会再请求。

## 2. 文件、输入、输出

| 文件 | 作用 | 输入 | 输出 |
|---|---|---|---|
| `net.py` | 限速、重试（429）、缓存的只读下载；每次下载记录网址、时间、SHA-256 | OpenF1、Kalshi 公开接口 | raw JSON + 下载日志 |
| `fetch_openf1.py` / `fetch_kalshi.py` | 下载 Austin、Monza 之后各站、2023–25 历史、其他 Kalshi 市场 | 同上 | `austin\raw\`、`market_types\raw\` |
| `common.py` | 比赛登记表、截止时间断言、T1 赛前特征、Kalshi 报价 | `beat_market\raw\a`、`austin\raw\a`、`kalshi\kalshi_f1_2026_candles.csv` | 每场比赛一个字典 |
| `prerace_pl.py` | 赛前 Plackett-Luce：`fit()`、`predict_win()`、`predict_topk()`（1 万次抽样）、`predict_h2h()`、`rolling()` | 特征矩阵、历史前三名 | 概率 |
| `inrace_mc.py` | 赛中 v2 蒙特卡洛（5000 条路径），文件头列出状态、参数、常数 | 单圈、轮胎、进站、赛会信息、位置、间隔 | 每分钟夺冠概率 |
| `inrace_runs.py` | 赛中折叠运行、分钟市场对齐、对数损失、分块自助法 | `inrace_mc.py`、1 分钟 K 线 | 概率数组 |
| `blend.py` | 去水、p^a（热门–冷门偏差）、Benter 融合、对数池 | 市场与模型概率 | 融合概率 |
| `run_all.py` | 生成 `data\manifest.csv`，复现旧数字 | 全部 | `run_all_results.json` |
| `name_blind.py` | 匿名化、身份互换、车手效应检验 | 2026 赛前数据 | `name_blind_results.json` |
| `market_eval.py` | 各市场类型评分、含手续费的下注模拟 | T1 报价 | `market_type_table.csv`、`betting_table.csv`、`market_types\bets\` |
| `inrace_trade.py` | 赛中规则模拟（Monza、Austin） | 分钟概率与报价 | `inrace_trades.csv` |

`data\manifest.csv` 列出每个输入文件的路径、SHA-256、行数；不复制大文件。

## 3. 每个阶段能看到什么（as-of 规则）

| 阶段 | 截止时间 | 可用 | 不可用 |
|---|---|---|---|
| T0 | 周末第一节开始 | 之前各站的成绩、上一站排位差距、T0 前的报价 | 本周末任何数据 |
| T1 | 排位赛计划结束 + 1 小时 | 本站排位成绩、之前各站成绩、T1 前最后一根小时 K 线 | 正赛数据、T1 之后的报价 |
| 赛中 | 每个整分钟 T | 时间戳 ≤ T 的单圈、位置、间隔、进站、赛会信息；本周末练习赛长距离；结构参数来自更早的比赛 | T 之后的一切；本场 `session_result` |

代码里的检查：
- `common.py` 断言 T1 在排位结束之后、正赛开始之前，并断言上一站在 T0 前已结束；报价断言时间戳 ≤ 截止时间。
- 每场的赛果在该场特征算完后才进入历史。
- 赛中每 10 分钟（Austin 另加每一圈）把 T 之后的数据删掉，重算状态，要求完全一致。
- Austin 不在任何训练集中。

**注意：** OpenF1 的正式发车顺位（`starting_grid`）没有发布时间戳，无法证明在 T1 之前已公布（例如 Monza 的 ANT 从 P7 降到 P19）。因此 T1 的主要结果用排位成绩（`qualifying`）；`starting_grid` 版本同时给出，但下注回测可能含前视。

## 4. 固定常数（不拟合）

- 赛前：岭惩罚 λ = 1，差距上限 5 秒，车队均值用 4 个 0.5 的伪结果收缩，抽样 10,000 次。
- 赛中：超车阈值 0.4 秒，HSTOP 0.2，5000 条路径，安全车后车距 1 秒，发车格间隔 0.25 秒，噪声用 5 圈分块。
- 对数池权重 0.5。
- 下注：每场每类市场本金 100，1/4 凯利，单合约 5%，单场 20%，整数张合约；费用 = 0.07 × P × (1 − P) × 张数，按单向上取整到分。

## 5. 拟合参数

赛前 PL（标准化系数；均值和标准差用于标准化）：

| 目标 | 顺位来源 | log(顺位) | 排位差距 | 车队 | 均值 | 标准差 |
|---|---|---|---|---|---|---|
| Monza（前 12 站） | 排位 | −0.989 | −1.624 | −0.018 | 2.203, 1.282, 0.500 | 0.803, 0.950, 0.139 |
| Monza | 正式 | −0.985 | −1.713 | −0.009 | 同上 | 同上 |
| Austin（前 17 站） | 排位 | −0.835 | −1.858 | −0.240 | 2.203, 1.323, 0.500 | 0.803, 1.001, 0.151 |
| Austin | 正式 | −0.799 | −2.005 | −0.223 | 同上 | 同上 |
| Austin T0（无顺位） | — | 上一站名次 −0.330 | 上一站排位差距 −1.332 | −0.683 | | |

市场层：

| 目标 | p^a 的 a | Benter a（市场） | Benter b（模型） |
|---|---|---|---|
| Monza 赛前（排位） | 1.597 | 0.837 | 0.996 |
| Austin 赛前（排位） | 1.573 | 0.964 | 0.717 |
| Austin 赛前（正式） | 1.573 | 1.097 | 0.513 |
| Monza 赛中（训练 BEL、HUN、DUT） | — | 0.666 | 1.307 |
| Austin 赛中（训练 7 站） | — | 0.725 | 2.039 |

赛中结构参数：

| 参数 | Monza（3 站） | Austin（7 站） |
|---|---|---|
| 燃油 秒/圈 | 0.0479 | 0.0515 |
| tau（衰退斜率的站间标准差） | 0.069 | 0.084 |
| 回归残差 | 0.688 | 0.771 |
| 单圈噪声 sig_e | 0.961 | 1.126 |
| 正赛配速对排位差距 beta_q / 残差 tau_d | 1.058 / 0.615 | 0.997 / 0.632 |
| 绿旗进站损失（次数） | 21.15（83） | 22.53（121） |
| SC/VSC 进站损失（次数） | 13.17（22） | 12.74（43） |
| VSC 间隔系数 | 1.0 | 1.0 |
| 每圈风险 SC / VSC / 红旗 / 退赛 | .0080 / .0294 / .0080 / .0034 | .0110 / .0232 / .0061 / .0035 |
| 起步名次标准差 | 2.78 | 2.26 |

Austin 训练集为 BEL、HUN、DUT、ITA、SPA、AZE、SIN；BAH（OpenF1 记录地点为 Kuala Lumpur，湿地，INTERMEDIATE 轮胎）按“湿胎 stint 超过 5%”的规则排除，因为模型没有湿胎。

## 6. 已知问题

1. 赛中模型在赛车处于进站通道时仍用旧配方，直到新轮胎数据出现；Austin 第 24–25 圈 ANT 的概率因此从 .66 降到 .28 再升到 .75。没有为 Austin 修正，因为它是测试场。
2. Monza 的一次性运行用 `RED_FIX=False` 复现；Austin 使用修正后的 `RED_FIX=True`（Austin 没有红旗）。
3. PL 只用前三名拟合，前五、前十概率是外推。
4. 前五、前十和 H2H 市场价差大；没有盘口深度数据，小时收盘价不保证能成交。
5. Benter 的赛中权重只由 7 个获胜者识别，跨赛事不确定性很大；分钟级自助区间不反映这一点。
