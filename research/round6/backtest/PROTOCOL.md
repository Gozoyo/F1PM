# Round 6 protocol: full strategy back-test (written 2026-12-02, before any result of this round)

Folder rules: all outputs go to `review/round6/backtest/` only. Cached data and code under `review/` (round2 form, round4/pole incl. the
2025 Kalshi pull, round5, inrace_v3, local_model) are imported read-only. A write guard in the code raises if any file outside this folder is
opened for writing. No new data are pulled. No orders. HW files are not touched. Screen not used. Before this file I only inspected data
shapes: race lists, candle coverage (2025 Kalshi hourly candles start ~24 h before lights-out; 2026 candles start ≥106 h before), which
caches exist, and the code of rounds 4–5.

## Common
- Bankroll $1000 at the first traded race. Kalshi taker fee 0.07·c·(1−c) per contract, rounded up to the cent per order. YES bought at
  the ask; NO bought at 1 − bid; YES sold at the bid. Settlement 1/0, no fee. Contracts priced outside [.01, .99] are not traded.
- Races: the 46 Kalshi winner markets of round5 B1 (2025: 24, 2026: 22, in date order; 2026 ABUD excluded as in round4/5).
  In-race: the 18 dry 2026 races of inrace_v3 with 1-minute bid/ask (Austin stays the locked hold-out of round5; not used in-race).
- CIs: 95% percentile race-block bootstrap, B = 10,000, seed 598. Verdicts (as round5): strong = CI excludes 0 and the sign holds
  without the best race; medium = 95% CI excludes 0 only, or 90% CI excludes 0 with ≥ 2/3 of races of the same sign; weak = direction,
  CI includes 0; none = otherwise.
- 2025-only and 2026-only results are reported separately everywhere it matters.

## Parameters fixed from earlier rounds (NOT chosen here; they were set or confirmed on 2025/2026 data, so they are in-sample)
δ = .02 (min edge after fee), spread cap 10c, log-pool weight .5/.5 (DF4 and mkt_add), ¼ Kelly, 5% race cap, pole rule A9.2
(ask + fee < rolling pole base rate − .05; P1–P2 quali gap ≥ .15 s; not a street circuit), researcher veto (previous ≤10 races, ≥5
needed: LL(q) ≤ LL(mkt_add)), pole stop (previous ≤10 races, ≥5 needed: mean pole win − mean pole mid ≥ .05), in-race window
minutes 0–3 and freezes (round5 R1–R6), the +15-point half-sell. The .15 s value was fixed in round2, but the finding that the pole is
underpriced only above it was a post-hoc split in round4 on all 46 races (2025 and 2026). So no part of 2025 is a pristine test of the
pole rule; 2025 is cleaner only for the DF4 model bets (DF4 was designed in round2 on 2023–2026 races without prices; its pre-race
P&L on 2025 Kalshi prices was first seen in round4/5). Everything that is fitted (DF4 coefficients, pole base rate, gates) is rolling:
it uses only races before the traded one.

## Models
- Pre-race DF4 Plackett–Luce (round2 `pl.py`, ridge 1), refitted on all earlier races 2023+ for every race (as round5).
  T1 and T1+12h: lg = log(qualifying slot). 1 h before start and lights-out: lg = log(official starting-grid slot) (round5 "journalist";
  the grid has no publication time stamp, so it is used only at the two latest windows).
  T0 (pre-weekend, before FP1): no quali exists, so the model is PL on the DF4 form feature alone, same rolling fit.
- In-race C1now (inrace_v3 arm C: time-varying log pool of mkt_add and the v2 Monte Carlo). Primary = EXPANDING-window C1now: second
  stage fitted only on earlier 2026 races (≥5 needed, so races 6–18 = 13 races), re-computed here with `inrace_v3/core/expand.py`
  logic and saved to this folder. Stated: the v2 first stage (structural parameters, no winner labels) is single-LORO, so later races
  enter it. Sensitivity = LORO C1now (all 18, not chronological). In-race "model only" = v2 Monte Carlo (expanding run) / A3 (LORO).

## Decision probabilities π
model-only (DF4 or v2), market-anchored (pre-race: softmax(.5 log mkt_add + .5 log p_DF4); in-race: C1now), market-only (mkt_add).
Market-only is a check: it should (almost) never pass the fee + δ filter.

## Rule (all windows)
For each driver: YES if π − ask − fee(ask) > δ; NO if (1 − π) − (1 − bid) − fee(1 − bid) > δ; spread ≤ 10c. Hold to settlement.

## Part 1 — time windows (model bets only, flat $10 per bet, at most 5 bets per race, δ = .02, no other gates)
Quotes: last hourly candle ending ≤ t (forward-filled), t = T0 = lights-out − 72 h (2026 only: 2025 has no candles that early);
T1 = quali end + 1 h; T1 + 12 h; lights-out − 1 h; lights-out (last hourly candle ≤ race start, as round5). In-race (18 races, 1-minute
panel, decision at minute k with quotes at k, fill at k+1 quotes, no opens in the last 2 minutes): minutes 0–3 (first qualifying minute
per contract, hold); any minute (first qualifying minute per contract, hold). Each window × π ∈ {model-only, market-anchored, market-only}.
Report per-race P&L mean with CI, 2025/2026 split, bets, hit rate (share of bets that paid out), without-best-race mean.
Window choice for later parts: fixed in advance = lights-out (round5 template). Check: a rolling choice (at race i, the window with the
highest mean P&L on races < i, ≥5 needed, default lights-out) over the windows available in both years (T1, T1+12h, −1 h, lights-out).

## Part 2 — sizing (lights-out; model bets with market-anchored π + pole rule; no researcher gates, no pole stop)
Compounding wealth W in race order. Stakes (cost): flat $10; flat 1% of W; f·Kelly with f ∈ {1, ½, ¼, ⅛}, Kelly per bet
k = (p − c − φ)/(1 − c − φ) of W (p = π for model bets, p = pole base rate for the pole rule); each with and without a 5% per-race cap
(total stake scaled down proportionally). Without the cap, total stake is still scaled down to ≤ W. Report terminal wealth, mean log
growth per race (log W_t/W_{t−1}), max drawdown (% from peak), mean/sd of per-race return, P(terminal loss > 50%) and P(drawdown > 50%)
from 10,000 race-bootstrap sequences of the 46 per-race returns (iid resampling of races; flat $10 resamples $ P&L), 2025/2026 split.
Edge-error argument: for every model/pole bet, predicted edge (p − c − φ) vs realised (payout − c − φ) per $1 contract; ratio of means and
slope with race-bootstrap CI; plus the ex-post log-growth curve over Kelly fractions 0–1.5 (in-sample, illustration only).

## Part 3 — overlays (full = lights-out + ¼ Kelly + all overlays; leave-one-out vs full, paired CI)
Pre-race overlays: per-race cap 5% of W; per-contract cap 2% of W; pole stop (rolling 10-race calibration gap < .05 → no pole bets);
researcher veto (rolling 10-race LL(π) vs LL(mkt_add) → no model bets). In-race (18 races; for the expanding primary, races 6–18):
in-race component = market-anchored C1now rule at minutes 0–3 sized ¼ Kelly, sharing the race cap; overlays: event freeze/cancel (no opens
in a non-GREEN or yellow minute; an order decided at k is cancelled if minute k+1 is non-GREEN or yellow); +15-point half-sell (when the
bid of a held YES is ≥ entry + .15, sell half at that bid once; NO positions symmetric on 1 − ask); no trading in the last 10 minutes
(no opens and no hedge sells). Pre-race positions on the 18 races are tracked through the race for the hedge. Report the change in mean P&L
per race, max drawdown and P(loss > 50%) for each removed overlay, with CIs on the P&L change.

## Part 4 — figures
Equity curve over the 46 races (2025 → 2026): full strategy, no-gates (lights-out ¼ Kelly model + pole, no caps/gates/overlays), market-only.
Drawdown figure for the same three.

## Part 5 — sensitivity
Full strategy with δ ∈ {0, .02, .05}, spread cap ∈ {5c, 10c, none}, pole margin ∈ {.10, .15, .20 s}, one at a time; every row flagged as
in-sample (the base values .02/10c/.15 were set on these data or earlier rounds).

Outputs: `SUMMARY_EN.md`, `results.json`, PNGs (white, labelled axes and units), code, logs. Errors quoted verbatim.
