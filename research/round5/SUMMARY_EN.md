# Round 5: Monte Carlo vs Q-learning, the value of the 6+1 roles, and a data inventory

All numbers below are simulations on cached data. No orders were placed. `PROTOCOL.md` was written before any fit, P&L or score in this round. Code: `a_common.py`, `a_rules.py`, `a_ql.py`, `a_austin.py`, `b_prerace.py`, `make_results.py`. Outputs: `results.json` (all tables), `a_rules.json`, `b_prerace.json`, `a_austin.json`, `partA_policies.png`, `partB_ablation.png`, plus logs.

Money units: $1000 bankroll. One unit is 1% of bankroll ($10 of cost). Kalshi taker fee is 0.07·c·(1−c), rounded up to the cent per order. YES is bought at the ask and NO at 1 − bid. CIs are 95% race-block bootstrap intervals (10,000 resamples). Verdict scale (fixed in the protocol):
- **strong**: the CI excludes 0 and the sign survives dropping the best race.
- **medium**: the 95% CI excludes 0 only, or the 90% CI excludes 0 with at least 2/3 of races having the same sign.
- **weak**: there is a direction, but the CIs include 0.
- **none**: anything else.

## Headline

| Question | Answer | Verdict |
|---|---|---|
| Does a learned Q-learning policy beat the MC-based policies in-race? | No. QL: −0.41 $/race [−2.81, +2.17]. It almost always holds (99.2% of decisions). | none |
| Is the hand-written rule R1–R6 better than "trade the MC edge any time"? | Rule +13.88 [−1.50, +36.81], MC-edge −3.26 [−6.75, +0.46]. Paired difference +17.14 [+1.18, +39.77], or +7.84 [−0.89, +17.96] without Monza. | medium (rule > MC-edge); the rule alone is weak |
| Which 6+1 role matters most pre-race? | Trading-analyst gates. Full minus no-analyst: +9.49 $/race [+3.45, +16.02], or +8.22 [+2.54, +14.20] without the best race. | strong |
| Which role matters most in-race? | Boss gates (time window, caps, threshold). Full minus no-boss: +18.03 [+1.49, +42.15], or +7.99 [−0.64, +18.13] without Monza. | medium |
| Researcher, journalist, strategist? | Small or nil effects (see B). The in-race researcher veto never fired. The in-race event freeze cost $0.43/race. | weak / none |

## Part A: Monte Carlo (C1) vs reinforcement learning, as in-race decision policies

**Framing for the paper.** The Monte Carlo engine (A3/v2 simulation, combined with the market as C1now in inrace_v3, arm C) is a *probability estimator*: it gives P(win) for every driver every minute. Q-learning is a *policy learner*: it never estimates a probability, only the value of hold/buy/sell in a coarse state. To compare them as decision policies, the MC output is turned into policies (Rule R1–R6 and MC-edge). All policies then face the same minutes, quotes, fees, 1-minute fill latency, 1%-per-trade and 3%-per-race caps, and settlement.

**Data.** The 18 dry 2026 races from inrace_v3 (AUS … QATA, 1-minute Kalshi KXF1RACE bid/ask). Evaluation is leave-one-race-out (LORO). C1now predictions for race r were fitted without race r. Every threshold and hyper-parameter was chosen inside the 17 training races. Austin (UNIS) is not one of the 18, so it was the locked hold-out, run once at the end. It had already been opened in inrace_v3, so it is not pristine. Contracts traded: any contract whose mid was ≥ 10c at the decision minute. No race in the 18 had rain (no INTER/WET stints, no rain messages), so the R5 rain stop never triggered.

### A1. LORO results (18 races, $ per race)

| Policy | Mean P&L [95% CI] | Without best race | Races +/− | Trades (opens+closes) | Verdict |
|---|---|---|---|---|---|
| 1. No trade | 0 | 0 | – | 0 | – |
| 2. Rule R1–R6 (C1 edge in min 0–3, freezes, θ nested = .05 in 17/18 folds) | **+13.88 [−1.50, +36.81]** | +4.28 (without ITA) | 11/6 | 34 | weak (profit) |
| 3. MC-edge (C1 vs mkt_add at any minute; θ nested .03 or .15) | −3.26 [−6.75, +0.46] | −4.11 | 7/11 | 85 | weak (loss); 90% CI [−6.25, −0.14] |
| 4. Q-learning, state with C1 edge | −0.41 [−2.81, +2.17] | −1.08 | 6/7 | 54 | none |
| 4b. Q-learning, market-only state | −0.76 [−2.71, +1.05] | −1.20 | 3/5 | 28 | none |

Paired differences (positive means the first policy is better):

| Pair | Mean [95% CI] |
|---|---|
| QL − MC-edge | +2.85 [−0.93, +6.55] |
| QL − Rule | −14.29 [−35.93, +0.97] |
| QL − QL-market | +0.35 [−3.25, +4.10] |
| Rule − MC-edge | +17.14 [+1.18, +39.77]; without ITA +7.84 [−0.89, +17.96] (90% CI [+0.38, +16.11]) |

- **The rule's profit is one race.** In Monza (ITA), the rule bought Antonelli YES at 5c in minute 1 (187 contracts; he started P19 after a grid penalty) and he won: +$177. Suzuka (JAP) adds +$58. Without ITA, the rule makes +4.28 [−3.53, +13.60]. Both of these are "start-of-race repricing" trades, the same finding as inrace_v3. The rule wins mainly by trading *only* at the start, so it never takes the losing mid-race trades that MC-edge takes.
- **MC-edge loses** because the edge the model sees mid-race is mostly noise after fees and the bid–ask spread. This matches inrace_v3: there is no faster-than-market in-race signal.

### A2. What Q-learning learned

- State: 4 phase × 4 price × 5 edge × 3 status × 3 position buckets = 720 states (QL); 144 states without the edge bucket (QL-market). Actions: hold/buy/sell. Reward: mark-to-mid P&L after fees, with the terminal reward at settlement. Training: 200 epochs over the training races, ε-greedy. The config was chosen by inner 4-fold CV from the grid α ∈ {.05, .2}, γ ∈ {.95, 1}, ε ∈ {.05, .2}. The final policy is the average of 5 seeds' Q tables.
- **The learned policy is almost always "hold".** At test time the greedy action differed from hold in 0.82% of decisions (QL). By position: 0.47% when flat, 4.7% when holding a position, which is mostly closing. QL-market: 0.43% of decisions. QL traded in 13 of 18 test races (≈3 trades per race), and QL-market in 8. About 69 of ~398 visited states (17%) had a non-hold greedy action.
- Chosen configs: mostly α = .05 (17/18 folds), mixed γ and ε. QL-market's choice was spread across all 8 configs, a sign that the CV signal is flat.
- **Overfitting is visible even with this coarse table.**
  - QL in-sample: +4.41 $/race on its own 17 training races vs −0.41 out of sample.
  - The single-seed policies are noisier. The average SD across 5 seeds is $6.0 per race for the same test race. Their mean P&L is −0.41 for QL and −2.64 [−5.21, −0.64] for QL-market. Averaging the Q tables mostly pushes the policy back towards "hold".
  - With 17 training races (≈ 6,000 decisions, but only 17 independent outcomes, i.e. winners), most of the 720 × 3 Q-values are learned from a handful of visits. Any "learned" trade is fitted to one or two races. This is the main reason tabular RL cannot be recommended on one season.
- Interpretation: given costs, Q-learning rediscovered that doing nothing is close to optimal. It did *not* discover the start-of-race repricing that the rule exploits. The "first 0–3 minutes" bucket exists in the state, but only 17 race starts are available to learn from, and the profit sits in one or two of them.

### A3. Austin hold-out (one race, run once)

| Policy | P&L | Trades |
|---|---|---|
| Rule (θ = .05 chosen on all 18) | +11.92 | 2 (VER NO, ANT YES at minute 0; ANT won) |
| MC-edge (θ = .03) | +11.92 | 2 (the same two trades) |
| QL (α .05, γ .95, ε .2) | +1.45 (single seeds +1.45 … +9.78) | 4 |
| QL-market (α .05, γ .95, ε .2) | +2.13 (single seeds −2.09 … +5.30) | 2 |

All four are positive in Austin, but one race is no evidence. The rule's Austin trades are again start-of-race trades.

## Part B: How much does the 6+1 structure help? (counterfactual ablation)

### B0. Which roles are code and which are LLM agents in the final pipeline

I inspected the code: **no file under `review/` calls an LLM API.** The "agents" were Claude sessions that wrote and ran the code offline (research work). At run time every role is a Python module or a rule inside a script. The multi-agent prompt design in HW2 is the conceptual origin; it is not what executes.

| Role | Where it lives in the code | Type |
|---|---|---|
| 1 Telemetry analyst | `round2/form/data.py` and `features.py` (quali gap, slot, race pace, long runs); `local_model/inrace_mc.py` state (laps, gaps, tyres) | code |
| 2 Race strategist | `inrace_mc.py` structural parameters (pit loss, SC/VSC/red hazards, cheap SC stops); the event freeze exists only as rules R3–R5 (simulated in this round) | code + rule |
| 3 Journalist | OpenF1 `starting_grid` and `race_control` parsing (`inrace_mc.load`, `panel.py`); no FIA documents, no news reading | code |
| 4 Researcher | LORO/rolling scorers (`inrace_v3/core/evaluate.py`, round2 `run.py`, round4 `a4.py`); the rolling veto is specified in the report and implemented only in this round's simulation | code |
| 5 Simulation engine | `local_model/inrace_mc.py` (v2), `inrace_v3/arms/A` (A3), arm C (C1now) | code |
| 6 Trading analyst | fee/edge/Kelly/cap in `round4/pole/abudhabi_template.py` and `inrace_v3/core/evaluate.trades` | code |
| 7 Boss | the template's gates plus a human decision; there is no order-placing code | rule + human |

### B1. Pre-race (lights-out entry), winner market, 46 races (24 in 2025, 22 in 2026)

- **Full pipeline.**
  - Model: DF4 Plackett–Luce, refitted rolling on all earlier races 2023+ with log(**official grid slot**). This reproduces round2 DF4 exactly when the qualifying slot is used (max difference 0.0).
  - Decision probability q: a 0.5/0.5 log pool with mkt_add.
  - Model bets (trading analyst): edge after fee ≥ .02, spread ≤ 10c, ¼ Kelly, 5% race cap.
  - Pole rule A9.2 (analyst + journalist): buy the grid-P1 car if ask + fee < (rolling pole win rate − .05), gap P1–P2 ≥ .15 s, not a street circuit.
  - Researcher: model bets only if the last ≤10 races show LL(q) ≤ LL(mkt_add) (≥5 races needed). The pole rule stops if the last ≤10 races' pole mispricing is < .05.
- **Caveat.** The .15 s gap filter was found post hoc in round4 on these same 46 races. The pole component is therefore in-sample; the `full_nogap` row drops the filter.

| Variant | P&L $/race [95% CI] | 2025 / 2026 | Bets | Staked $ | ROI | LL vs mkt_add [CI] |
|---|---|---|---|---|---|---|
| **Full pipeline** | **+10.97 [+1.79, +21.09]** (without best race CHI: +8.88 [+0.37, +18.15]) | +2.54 / +20.17 | 46 (4 pole) | 1077 | +47% | −.014 [−.061, +.032] |
| No researcher | +8.82 [−1.16, +19.47] | +2.56 / +15.64 | 80 | 1684 | +24% | −.028 [−.094, +.038] |
| No journalist (quali order) | +9.75 [+1.37, +19.08] | +2.20 / +17.99 | 58 | 1205 | +37% | −.028 [−.080, +.022] |
| No strategist / event freeze | n/a pre-race (no in-race events before lights-out): identical to full | | | | | |
| No trading-analyst gates | +1.48 [−4.18, +7.65] | −0.13 / +3.24 | 114 | 1110 | +6% | as full |
| No boss gates (DF4 favourite, 2% every race) | +6.20 [+0.06, +12.37] | +5.82 / +6.60 | 46 | 909 | +31% | +.045 [−.085, +.174] (DF4 alone) |
| Full without the .15 s gap filter (sensitivity) | +8.65 [−2.95, +21.22] | +2.68 / +15.15 | 55 (13 pole) | 1327 | +30% | as full |

The full pipeline's profit splits about equally into the pole rule (+$256 total from 4 bets, all won: CHI, AUT, UNIS, BRAZ; +5.57 $/race [+0.66, +11.76]) and the model bets (+$248, +5.40 $/race [−1.85, +13.41]). Most of it comes in 2026; in 2025 the full pipeline earns only +2.54 [−7.95, +15.06].

Paired, full minus ablation (positive means the role helped):

| Role removed | ΔP&L $/race [95% CI] | ΔLL [CI] | Verdict |
|---|---|---|---|
| Researcher | +2.15 [−2.79, +7.31] (helped in 9 races, hurt in 7) | +.013 [−.034, +.061] | weak |
| Journalist | +1.22 [−1.63, +4.13] (12 / 10) | +.013 [−.024, +.059] | weak |
| Trading analyst | **+9.49 [+3.45, +16.02]** (21 / 7); without the best race +8.22 [+2.54, +14.20] | 0 | **strong** |
| Boss (all gates) | +4.77 [−4.77, +15.41] (20 / 26) | −.060 [−.161, +.043] | weak |

Notes:
- **Researcher.** The veto blocked the model in the first 5 races and in the stretches of 2025 where the model was worse than the market. It halved the staked amount and doubled ROI, but the P&L gain is not significant. In the full pipeline the gate passed in 26 of 46 races.
- **Journalist.** The official-grid model is *not* better calibrated than the qualifying-order model (LL −.028 vs −.039 vs mkt_add, i.e. slightly worse). The P&L effect comes from a few penalty cases. Example: in Las Vegas 2026, quali P1 ANT started P6, and the no-journalist version bought ANT YES at 17c (−$13). Overall the role has no measurable effect.
- **Trading analyst.** Without the fee/margin/spread/Kelly gates the pipeline makes 114 small bets on every positive raw edge, and the model part loses (−$14 in total). This is the only role whose removal clearly changes the outcome pre-race.
- **Boss.** Blindly buying the DF4 favourite every race is still slightly profitable (+6.20), because the favourite is usually the pole-sitter and the pole is underpriced (round4). So the gates add only a non-significant +4.77.

### B2. In-race (18 races; full = Rule R1–R6 plus researcher veto)

| Variant | P&L $/race [95% CI] | Trades | Full − variant [CI] | Verdict |
|---|---|---|---|---|
| Full | +13.88 [−1.50, +36.81] | 34 | – | – |
| No researcher (no rolling veto) | +13.88 (identical) | 34 | 0 | **none: the veto never fired** (at every point of the season C1now beat mkt_add on average over the previous 5 races) |
| No strategist (trade through yellow/SC/VSC/red/rain) | +14.31 [−1.24, +37.29] | 37 (5 opens during events) | −0.43 [−1.00, −0.04] | none (the freeze cost a little; 5 races, $8 in total) |
| No trading-analyst gates (any edge, no spread cap, no race cap; R2/R6 windows kept) | +13.90 [−2.01, +36.61] | 60 | −0.02 [−5.95, +5.00] | none |
| No boss gates (MC-edge θ = 0, all minutes, no caps, no freeze, no veto) | −4.15 [−10.41, +2.66] | 357 | **+18.03 [+1.49, +42.15]**; without ITA +7.99 [−0.64, +18.13] (90% CI [+0.74, +16.22]) | medium |
| No journalist | not testable without re-running the MC with qualifying order. Note: the largest in-race win (ITA, Antonelli from P19) exists only because the MC used the official grid. | | | – |

**Which role changed the outcome most.** Pre-race, the **trading analyst** (strong). In-race, the **boss's time window and caps** (medium; the gain without Monza is not significant). The researcher's veto, the journalist's grid and the strategist's event freeze made **no measurable difference** in these samples. The freeze rule is still sensible as protection, but the data do not show that it earns anything: the 5 trades it blocked would have made +$8 in total.

## Part C: Data inventory (what the code actually uses)

All pulls are public, read-only HTTP GETs through `local_model/net.py` (stdlib urllib, throttled, cached as raw JSON with a JSONL manifest: url, status, UTC time, sha256) or near-identical copies (`beat_market/net.py`, `monza_inrace/pull.py`, `event_lead/fetch.py`). No API key is used. There are two hosts: OpenF1 `https://api.openf1.org/v1` and Kalshi `https://api.elections.kalshi.com/trade-api/v2`.

| # | Source (endpoint → cached file) | Fields used | Time stamp used | Used by | Missing / unreliable |
|---|---|---|---|---|---|
| 1 | OpenF1 `sessions?year=Y`, `meetings?year=Y` → `raw/sessions_Y.json` | session_key, meeting_key, session_name, date_start, date_end, circuit_short_name, is_cancelled | quali `date_end` gives T1 = quali end + 1 h; race `date_start` = lights-out | all | Scheduled, not actual times; delays are invisible. Cancelled 2026 races are flagged only by `is_cancelled`. |
| 2 | OpenF1 `session_result?session_key=` (quali, race) | position, driver_number, gap_to_leader (per Q segment), duration | none (known after the session) | pre-race features (slot, gap), labels | The quali gap is the gap in the last segment reached, so it is not comparable between Q1 and Q3 drivers. Non-classified drivers have position None and are put at the back. Race result is cross-checked with Kalshi settlement. |
| 3 | OpenF1 `drivers?session_key=` | driver_number, name_acronym, team_name | none | identity, team features | Car numbers change between seasons (linked by acronym); team names change (mapping table). |
| 4 | OpenF1 `starting_grid?session_key=<quali>` | position, driver_number, lap_duration | **none: no publication time** | in-race MC grid, round3 penalty flag, this round's journalist | Cannot prove the grid was known before T1. Cars missing in 2023 Melbourne (BOT, PER) and 2023 Zandvoort (MAG); pit-lane starters ambiguous. The FIA "Final Starting Grid" document is not pulled. |
| 5 | OpenF1 `laps?session_key=` (race, FP1/FP2, sprint) | driver_number, lap_number, date_start, lap_duration | `date_start` (+ duration) | in-race state, race pace, long runs, sprint order | Phantom extra lap (scheduled laps off by one). Missing `date_start` (2025 Miami: `ValueError: arange: cannot compute length`). 2023 Interlagos stops at the red flag. |
| 6 | OpenF1 `stints?session_key=` | driver_number, lap_start, lap_end, compound, tyre_age_at_start | via lap number | tyre state; wet share (dry rule: ≤5% INTER/WET stints); rain stop | Pit-lane compound artefact (Austin L24). No tyre-set history. **Wet tyres are only a filter: no model of intermediate/wet pace.** |
| 7 | OpenF1 `pit?session_key=` | driver_number, lap_number, date, lane_duration | `date` (exit), date − lane_duration (entry) | MC pit loss, cheap SC stops | 404 for 6 early-2023 races (rebuilt from stints; 2023 Melbourne dropped). Lane time only, no stationary time. |
| 8 | OpenF1 `race_control?session_key=` | date, lap_number, category, flag, scope, sector, message | `date` | SC/VSC/RED/GREEN status per minute, yellow flags, chequered flag (end of clock), event studies | Parsed from free text. The string "CHEQUERED FLAG" contains "RED FLAG" (round4 bug, fixed). Sector yellows are frequent (4–73 per race). |
| 9 | OpenF1 `position?session_key=` | date, driver_number, position | `date` | MC state, lap-1 changes | Sparse at the start. |
| 10 | OpenF1 `intervals?session_key=` | date, driver_number, gap_to_leader, interval | `date` | MC gaps, 1-s trains | Non-numeric strings ("+1 LAP"); missing under SC. |
| 11 | OpenF1 `weather?session_key=` | date, rainfall, track/air temperature | `date` | event_lead rain onsets, Austin diagnostics | Coarse rainfall flag; no model uses it. |
| 12 | OpenF1 `overtakes`, `team_radio` | date, drivers | `date` | round2 overtaking checks, event_lead | Incomplete; not in any final model. |
| 13 | OpenF1 `car_data?speed<60&date>…` | driver_number, date, speed | `date` | event_lead slow-car detector | Very large; pulled in windows; one study only. |
| 14 | Kalshi `events` lists, `markets?event_ticker=` and `historical/markets` | ticker, event_ticker, result, expiration | expiration (to match 2025 events to races) | all market work; label check | Series: KXF1RACE, KXF1RACEPODIUM, KXF1TOP5, KXF1TOP10, KXF1POLE, KXF1FASTLAP, KXF1H2H. **No F1 race markets in 2023–24.** 2025 podium markets missing for 4 events. |
| 15 | Kalshi `historical/markets/{tk}/candlesticks` or `series/{s}/markets/{tk}/candlesticks` (period 1 or 60 min) → `candles1m_*.json`, `candles60_*.json`, `kalshi/kalshi_f1_2026_candles.csv` | end_period_ts, yes_bid.close, yes_ask.close, price.close, volume, open_interest | `end_period_ts`; quote at t = last candle ending ≤ t | every price in every study | Candle **close only**: no depth, no size, no intra-minute path; fills assumed at the close for any size. Dead cars quoted at 0/1c create ~10% overround (additive de-vig). Empty books carried forward. One 2025 market had 0 candles. 2025 T1 hourly spreads were wide. |
| 16 | Kalshi `markets/trades`, `historical/trades` | created_time, yes_price_dollars, count_fp, taker_side | `created_time` | event_lead (who moves first) | Not used for fills in any back-test. |
| 17 | Derived tables: round2 `form/cache/weekends.pkl` (92 races), `weekends_2026.json`, inrace_v3 `cache/panel_*.pkl`, round4 `cache/k25_mapping.json` | joins of the above | inherited | all later rounds | Hash-checked in inrace_v3 (`austin_holdout/CHOSEN.md`). T1 uses scheduled times (row 1). |

Missing or unreliable fields that limited the work, most important first:
1. **Official starting-grid time stamp** (FIA Final Starting Grid). Without it, a grid feature at T1 may be look-ahead. This round uses the grid only at the lights-out entry.
2. **Kalshi order-book depth and executable size.** Every P&L assumes the candle close can be traded in full. The big start-of-race wins (ITA 187 contracts at 5c) are where this matters most.
3. **FIA documents** (stewards' decisions, penalties, weather notices). Not pulled; penalties are inferred as grid − quali.
4. **Sprint classification.** Rebuilt from lap times in round3, not the official result. Sprint weekends are flagged only by the presence of a Sprint session.
5. **Wet tyres / rain.** There is only the compound per stint and a coarse rainfall flag, with no wet-pace model. Wet races (CAN, BAH/Kuala Lumpur, BRAZ) are excluded in-race, and R5 is "stop".
6. **Actual session times** (quali end, red-flag restarts). Scheduled times are used.
7. **Pit stationary time, tyre sets, upgrades, radio content.** Not available or not used.

## Honest limits

- The effective sample is the number of races: 18 in-race and 46 pre-race. Every in-race profit figure depends on one or two races (ITA, JAP). The pre-race pole component is in-sample (post-hoc gap filter) and had only 4 bets.
- The C1now LORO predictions were fitted on later races too (LORO is not chronological). The in-race "researcher veto" therefore sees LORO scores, which flatters C1. This is one reason it never fired.
- In-race fills assume unlimited size at the 1-minute close with a 1-minute delay. Pre-race fills assume the last hourly close before lights-out.
- Q-learning was given a deliberately small, fixed grid and a coarse table. A richer function approximator would overfit more, not less, on 17 races.
- Austin was used once here, but it had already been opened in inrace_v3, so it is not a clean test.

## Errors (verbatim)

- First Q-learning run, market-only variant, before any result was produced: `IndexError: list index out of range` (in `episode`, `nxt = max(Q[s2 * 3 + x] for x in FEAS[np_])`). Cause: the state index still multiplied by the 5 edge buckets when the edge was dropped. Fixed (`(NED if use_edge else 1)`) and both variants were rerun from scratch; no partial result was used.
- No other errors or warnings in `a_rules.log`, `b_prerace.log`, `a_austin.log`, `make_results.log`.
