# From Assignment 2 to the Final Project: What Changed and Why

The course brief says: *"You may further develop your Assignment 2 into your final project. However, you must clearly demonstrate the improvements and enhancements made from Assignment 2 to the final project."*

This document gives that comparison. Each HW2 claim cites the HW2 stage report (`HW/HW2/HW2_F1_Model_Stage_Report_EN.pdf`, Monza Stage 100.4.2) or the Baku audit (`HW/HW2/Final_Audit_Report_EN.md`). Each final-project claim cites the paper (`research/paper/paper.pdf`) and its claim ledger (`research/paper/CLAIMS.md`).

## 1. One-paragraph summary

HW2 built an auditable pre-race forecasting **process**: six isolated LLM specialists, a final manager, cutoff discipline and release gates. It ended with an honest negative result. The full model was **worse than the qualifying-only baseline** (winner log loss 1.436 vs 1.284, worse in 6 of 7 folds). No market prices were available, so betting stayed unauthorized.

The final project keeps HW2's governance ideas but replaces the forecasting core. The changes are:
- **Data:** LLM hand-offs are replaced by a typed data pipeline (the 6+1 agent data contract).
- **Validation:** one season of 12 races is replaced by an 82-race rolling evaluation, plus 46 races with real Kalshi prices.
- **Market:** the market is used as an input, and every result is reported net of Kalshi fees.
- **Scope:** an in-race layer and two decision models are added.

The HW2 stage report ended by asking for *"a new version that must beat the qualifying-only baseline"*. The final project delivers that version:
- **Against a qualifying-only baseline** (grid and qualifying gap only, the same kind of baseline HW2 lost to): DF4 beats it by −0.109 log loss, 95% CI [−0.211, −0.010], over 82 races.
- **Against Kalshi:** the pre-race pool beats the de-vigged Kalshi price by −0.101, CI [−0.184, −0.023], over 46 races.

## 2. Side-by-side

| Dimension | HW2 (Assignment 2) | Final project | Why it changed |
|---|---|---|---|
| **Question** | Pre-race win/podium probabilities for one event at a time (Baku, Monza) | Can public data beat Kalshi's winner prices **before and during** the race, and does that survive fees? | HW2 had no market to compare against. A prediction-market course needs the market as the benchmark. |
| **Agents** | 6 LLM specialists (Telemetry, Strategist, Journalist, Researcher, Simulation, Betting) + Final Manager, exchanging free-text hand-offs | 6+1 **data agents** with a written data contract: A1 pace, A2 tyres and pits, A3 track and paddock, A6 market, A4 data QA gate, A5 models, A7 decision | HW2 hand-offs carried untraceable numbers. The HW2 audit criticised the Journalist's invented "+0.15–0.20 s" upgrade gain. Each final agent owns a typed data slice with a source and timestamp. |
| **Data** | 12 completed 2026 races (264 entrant rows); no practice, tyre or market data | OpenF1 2023–2026 (92 races; laps, stints, pits, race control) plus Kalshi pre-race quotes (46 races) and 1-minute candles (38 dry races) | More races are needed before anything can be called validated. The minute candles are what make in-race work possible. |
| **Pre-race model** | Penalized finishing-order model + reliability (DNS/DNF) + Monte Carlo (250,000 draws); recency half-life 180 days | Plackett–Luce DF4 with an exponentially forgotten driver-form feature (half-life 4 races, ×0.5 per season), a random forest, and a geometric pool with the market (.25/.25/.5) | The HW2 model lost to the grid baseline. DF4's form feature is what beats it, and pooling with the market adds more. |
| **Validation** | Rolling origin over 7 folds; full model **worse** than grid-only (+0.152 log loss) | Rolling origin over 82 races; within-season rolling over 28 in-race test races; race-block bootstrap CIs; Holm correction | Seven folds cannot settle a calibration claim (the HW2 report says so itself). |
| **Hyper-parameters** | Recency half-life 120/180/270 days tested as sensitivity | Forgetting sweep (half-life 1–24 races, 3 season discounts, sample decay, nested choice). DF4 sits on the optimum plateau, so it is kept. | A direct answer to "should recent races count more?" |
| **Weights** | n/a | 231-point weight surface plus nested selection. The weights are a **declared prior**, because learning them from data does worse out of sample. | Avoids overfitting with roughly 46 races. |
| **Market** | Betting Analyst found no pre-cutoff odds; one run used post-cutoff odds, flagged as look-ahead | Kalshi quotes at T1 with additive de-vig; official fee 0.07·c·(1−c); liquidity gate (bid > 0, spread ≤ 10 c) | A real, timestamped market makes edge and EV measurable. |
| **In-race** | Not attempted | Four views of P(leader wins): calibrated de-vig (RC0), landmark discrete-time race survival, causal Monte Carlo, phase-wise cloglog fusion with ridge to the market, and online phase experts (MoE) | New layer. Each view is assigned the race phase where it is most accurate. |
| **Monte Carlo** | Static MC; Baku V1 pathology P(win) = P(podium) = P(top 5) = 87.4% (win or DNF only) | Lap-by-lap simulator: tyre wear, pit hazards, SC/VSC/red, cars held up behind slower cars; recomputed causally at every lap | Fixes the HW2 "toy model" critique. MC is now one view among four and a trade filter. |
| **Decisions** | Betting not authorized | Decision Model 1 (pre-race): +$2.73/race, CI [−0.33, +5.90], 36 tests. Decision Model 2 (in-race): MC-agreement gate +$1.70/race, CI [+0.90, +2.73], 16/16 bets won (exploratory). All net of fees, parameters chosen on earlier races only. | Turns probabilities into a tested trading rule. |
| **Risk management** | Bankroll and EV discussed qualitatively | Fractional Kelly vs flat stakes, consistency gates, stake ramp-up, drawdown, Sharpe, time × price risk–return maps, peso-problem caveat | Asked for in the final project. |
| **Market findings** | n/a | Favourite–longshot bias: pre-race favourites ≥ 50 c won 72% vs 60% implied; in-race leaders at 80–90 c won 97%. Price-change rate adds nothing beyond the level (ablation). | New empirical contribution. |
| **Leakage control** | Cutoff gates, hash-bound inputs, `PIPELINE_BLOCKED` as a valid outcome | Kept: A4 QA gate (timestamp ≤ decision time, same event, fresh quotes); every fit on earlier races only; protocols written before results (rounds 5, 7–9); write guards on every script | The HW2 governance ideas carried over. |
| **Deliverable** | Stage report + charters; method validation only | 20-page paper, reproducible code (`run_final.py`), claim ledger, human–AI disclosure | |

## 3. What was kept from HW2

- **Role separation.** The six HW2 specialist roles map onto the final data agents:

  | HW2 role | Final agent |
  |---|---|
  | Telemetry | A1 Pace & Timing |
  | Strategist | A2 Tyres & Pits |
  | Journalist | A3 Track & Paddock |
  | Researcher | A4 QA / audit |
  | Simulation | A5 Models |
  | Betting Analyst + Final Manager | A6 Market + A7 Decision |

- **Cutoff discipline.** HW2's "behave exactly as if it were run before the race" became the A4 gate and the rolling-origin protocol.
- **Honest negative results.** HW2 reported that its model lost to the grid baseline. The final paper likewise reports that race survival and MC alone are worse than the market, that learned weights do worse than a fixed prior, and that price-change rates add nothing.
- **Monte Carlo as a framework.** The HW2 audit concluded that *"Monte Carlo itself is not the problem; what is actually being simulated … is the real issue."* The final MC simulates the race lap by lap.

## 4. What was dropped, and why

- **Free-text LLM hand-offs as model inputs.** Their numbers could not be traced to a source (for example the Stage 100.5 hand-offs). In the final system, agents pass data, not prose.
- **Per-event narrative modifiers** (upgrades, news). There is no prior with known uncertainty, and the HW2 audit warned that such modifiers bring hallucinations back in.
- **The DNS/DNF-separated finishing-order model.** For the winner market it lost to the grid baseline. The final project models the winner directly (Plackett–Luce top-3) and handles retirements in the in-race survival model and the MC.

## 5. Limitations that remain

- 28–36 test races for the trading rules is still small. The MC-agreement gate was chosen post hoc and must be pre-registered and tested on 2027 races.
- Fills assume execution at the next-minute quote, with no order-book depth.
- No real orders were placed in either project.
