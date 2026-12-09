# F1PM: Forecasting and Trading Formula 1 Winner Contracts on Kalshi

IDS598 final project. Can public race data beat Kalshi's F1 race-winner prices, before the race and lap by lap during it? And does any edge survive Kalshi's fee and spread?

## Deliverables

| # | Deliverable | File |
|---|---|---|
| 1 | Paper (20 pages, 10 figures) | [`research/paper/paper.pdf`](research/paper/paper.pdf); source in `research/paper/paper.tex`; every number traced in [`CLAIMS.md`](research/paper/CLAIMS.md) |
| 2 | Runnable implementation of the full model architecture | [`run_final.py`](run_final.py); map of agents → code in [`ARCHITECTURE.md`](ARCHITECTURE.md) |
| 3 | Human–AI disclosure | [`HUMAN_AI_DISCLOSURE.md`](HUMAN_AI_DISCLOSURE.md) |
| 4 | Improvements over Assignment 2 | [`HW2_vs_FINAL.md`](HW2_vs_FINAL.md) |

## The system in one picture

![6+1 agent pipeline](research/paper/figs/fig1_pipeline.png)

Data agents feed one quality gate:
- **A1** pace and timing;
- **A2** tyres and pits;
- **A3** track, driver form and race control;
- **A6** Kalshi quotes.

**A4** blocks anything that is late, misaligned or stale.

**A5** produces the forecasts:
- **Pre-race,** at T1 = qualifying + 1 h: π ∝ DF4^.25 · RF^.25 · Kalshi^.5.
- **In-race,** every lap: four views of the probability that the current leader wins:
  - calibrated de-vig (RC0);
  - race-data survival;
  - Monte Carlo;
  - a phase-wise fusion with ridge towards the market, plus online phase experts.

**A7** trades only when the edge clears fee + δ and the consistency gates agree.

## Main results (out of sample)

| | Result |
|---|---|
| Pre-race pool vs Kalshi (46 races) | log loss −0.101, 95% CI [−0.184, −0.023] |
| DF4 vs qualifying-only baseline (82 races) | −0.109 [−0.211, −0.010] |
| In-race calibrated de-vig vs raw market (28 test races) | −0.035 [−0.076, +0.021] |
| Decision Model 1, pre-race (36 test races) | +$2.73/race [−0.33, +5.90]; 21 of 28 bets won |
| Decision Model 2, in-race, MC-agreement gate (28 test races, exploratory) | +$1.70/race [+0.90, +2.73]; 16 of 16 bets won |
| Favourite–longshot bias | In-race leaders priced at 80–90c won 97% of the time |

All P&L figures are net of Kalshi's fee and use the next-minute ask (in-race) or the T1 quote (pre-race). No real orders were ever placed. Sample sizes are small (28–36 test races), so treat the trading results as exploratory.

## How to run

```bash
pip install -r requirements.txt
python run_final.py                    # full chain, about 8 min on a laptop
python run_final.py --quick            # skip the two slow paper experiments
python run_final.py --demo 2025_Lusail # lap-by-lap forecasts of one test race (after a run)
```

`run_final.py` reruns the model chain in order:
1. Pre-race models refit, rolling, from the bundled OpenF1 weekend table (`round2/form/cache/weekends.pkl`): DF4, then RF and the baselines.
2. Race survival.
3. Pre-race pool and Decision Model 1.
4. RC0 and fusion.
5. Phase experts.
6. Evaluation and Decision Model 2.
7. Small-sample remedies.
8. The paper experiments and figures.

At the end it prints the headline numbers before and after the rerun, so you can check that they reproduce. To rebuild the PDF, run `pdflatex paper.tex` twice in `research/paper`.

### What is bundled and what is not

| Bundled | Not bundled |
|---|---|
| The parsed OpenF1 weekend table and the Kalshi 2026 candles used by the pre-race models | Raw OpenF1 and Kalshi JSON pulls, about 0.5 GB |
| Intermediate caches for the in-race layer: lap tables, Kalshi minute panels | |
| The Monte Carlo outputs | |

The unbundled raw data can be re-fetched from the public OpenF1 and Kalshi endpoints with the fetch scripts listed in `ARCHITECTURE.md`. No API keys are needed. It is required only to rebuild the in-race caches or rerun the Monte Carlo simulator.

## Repository layout

```
run_final.py            one-command reproduction
ARCHITECTURE.md         agents -> code, data flow
HW2_vs_FINAL.md         what changed since Assignment 2
HUMAN_AI_DISCLOSURE.md  who did what
research/
  paper/                paper.tex/pdf, figs/, make_figs.py, exp/ (forgetting, gates x Kelly, time x price, FLB), CLAIMS.md
  round2 ... round12/   the research trail, each with code, PROTOCOL/SUMMARY and results
  inrace_v3/arms/A/     Monte Carlo race simulator
  local_model/          shared loaders and fetch helpers (OpenF1, Kalshi)
```
