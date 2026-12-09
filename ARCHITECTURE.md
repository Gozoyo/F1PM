# Architecture: the 6+1 agent system and where each piece lives

![pipeline](research/paper/figs/fig1_pipeline.png)

All paths below are under `research/`. Every script writes only inside its own folder: a write guard (`guard.py`) raises an error on any other write.

## Data agents

| Agent | Owns | Source | Code |
|---|---|---|---|
| **A1 Pace & Timing** | Grid, qualifying gap; in-race gap to P2, lap times | OpenF1 `session_result`, `starting_grid`, `laps` | `round2/fetch.py`, `inrace_v3/core/fetch.py`, `round7` lap tables → `round7/cache/laps.pkl` |
| **A2 Tyres & Pits** | Compound, tyre age, pit stops, owed stops | OpenF1 `stints`, `pit` | `round10/data10.py` (leader lap rows) |
| **A3 Track & Paddock** | Driver form (DF4), track SC rate and overtaking, street flag, race control (SC/VSC/red), rain | OpenF1 `race_control`, `weather`; earlier seasons for track descriptors | `round2/form/features.py`, `round10/data10.py` |
| **A6 Market** | Kalshi `KXF1RACE` bid/ask at T1; 1-minute candles; fee schedule | Kalshi public trade API v2 (no account) | `local_model/fetch_kalshi.py`, `round6/backtest/bt_data.py`, `round8`/`round9` minute panels → `round10/cache/data10.pkl` |
| **A4 Data QA** | Timestamp ≤ decision time, same event, lap ↔ minute alignment, fresh quotes. Any failure means no forecast and no trade. | — | `round11/agents11.py` (contract and checks), `round11/agent_data_contract.json` |

`round11/agents11.py` is the written data contract. For each agent it records the source, endpoint, fields, cadence and cutoff, and it can replay every hand-off for a past race.

## A5 Models

**Pre-race.** Runs once per race at T1, one hour after the end of qualifying.

| Model | What it is | Code |
|---|---|---|
| DF4 | Plackett–Luce on the top 3; features: log grid, qualifying gap, team, driver form (EW mean of finish percentile, half-life 4 races, ×0.5 per season) | `round2/form/pl.py`, `features.py` |
| RF | Random forest on the same 4 features, plus all baselines (ridge logit, XGBoost, Elo, grid softmax …) | `round8/prerace.py` → `round8/cache/prerace_preds.pkl` |
| Pool | π ∝ DF4^.25 · RF^.25 · Kalshi^.5 (declared prior) | `round12/prerace12.py` |

**In-race.** Runs every lap and gives the probability that the current leader wins.

| View | What it is | Code |
|---|---|---|
| Market + additive de-vig | p = max(m − x, .0002), with x chosen so the prices sum to 1 | `round12/core12.py` |
| RC0, calibrated de-vig | Multi-contract logistic on logit p and logit p·(1−progress); same-season races only | `round12/core12.py`, `in12.py` |
| Race survival | Landmark discrete-time logistic hazard of losing the lead for good; refit as of each race | `round11/in11.py` (`race_hazard_asof`) |
| Monte Carlo | Lap-by-lap simulator: pace, tyre wear, pit hazards, SC/VSC/red, held-up cars; 2,000 runs, causal | `inrace_v3/arms/A/mc_a.py`, `round12/mc25.py`, `mc26.py` |
| Phase-wise fusion | cloglog stack per phase (0–25 / 25–75 / 75–100%), ridge towards RC0, λ chosen by leave-one-race-out CV | `round12/in12.py` |
| Phase experts (MoE) | Exponential weights per phase over the five views | `round12/px12.py` |

## A7 Decision

| Rule | Code |
|---|---|
| Decision Model 1 (pre-race): edge = π − ask − fee > δ, liquidity gate, parameters chosen on earlier races | `round12/dec_pre12.py` |
| Decision Model 2 (in-race): edge from RC0; phase gate; consistency gate (race survival and/or MC agree); next-minute fills | `round12/eval12.py`, `paper/exp/gates.py` |
| Sizing and small-sample controls: flat $10, fractional Kelly, stake ramp-up, 1-SE ridge rule | `paper/exp/gates.py`, `round12/adapt12.py` |

## Evaluation

- **Pre-race:** rolling origin over 82 races, 46 of them with Kalshi prices.
- **In-race:** within-season rolling with 5 warm-up races; 15 test races in 2025 and 13 in 2026.
- **Uncertainty:** race-block bootstrap (10,000 resamples, seed 598); Holm correction within each family of tests.

## Data flow when you run `run_final.py`

```
bundled OpenF1 weekend table (round2/form/cache/weekends.pkl) + Kalshi 2026 candles
  └─ round2/form/run.py     DF4 and form variants, rolling          → round2/form/preds.pkl
     round8/prerace.py      RF, XGB, Elo, ridge … baselines, rolling → round8/cache/prerace_preds.pkl
bundled in-race caches (laps.pkl, data10.pkl, prerace.pkl, inrace.pkl, mc25/mc26.pkl)
  └─ round11/in11.py        race survival as of each race       → round11/cache/in11.pkl
     round12/prerace12.py   pre-race pool and weights           → prerace12.json
     round12/dec_pre12.py   Decision Model 1                    → dec_pre12.json
     round12/in12.py        RC0, fusion                         → cache/in12.pkl
     round12/px12.py        phase experts                       → cache/in12x.pkl
     round12/eval12.py      scores + Decision Model 2           → results12.json
     round12/adapt12.py     small-sample remedies               → adapt12.json
     paper/exp/*.py         baselines, FLB, gates×Kelly, time×price, forgetting
     paper/make_figs.py     the 10 paper figures                → paper/figs/
```

## What is not bundled

The raw API pulls (about 0.5 GB of OpenF1 and Kalshi JSON) are not in this repository. They are needed only to:

- rebuild the caches from scratch, using the fetch scripts listed above (public endpoints, no keys);
- rerun the Monte Carlo simulations (`round12/mc25.py`, `mc26.py`).

The pipeline itself starts from the bundled caches.

## Research trail

Rounds 2–12 are kept as they were run. Each has a `SUMMARY_CN.md` or `SUMMARY_EN.md`; several also have a `PROTOCOL.md` written before any result was computed.

| Round | Topic |
|---|---|
| 2 | Driver/team form features (DF4) |
| 3 | Tree models |
| 4 | Pole mispricing |
| 5 | Monte Carlo vs Q-learning |
| 6 | Pre-race back-test |
| 7 | Benchmarks and lap-by-lap prices |
| 8 | Survival from the price slope |
| 9 | Out-of-sample minute data |
| 10 | Agents, two survival models, heat maps, decision layer |
| 11 | Data contract, DF4/RF pool, rate ablation |
| 12 | Final model v12 |
