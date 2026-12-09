# Round 6: full strategy back-test (model → trading window → position size → risk management)

All numbers are simulations on cached data. No orders were placed, and no new data were pulled. I wrote `PROTOCOL.md` before computing any result. All outputs are in this folder. A write guard (`guard.py`) blocks writes anywhere else.

- **Code:** `c1_expanding.py` (expanding-window in-race model), `bt_data.py` (inputs), `engine.py` (simulator), `run_all.py` (parts 1–5), `figures.py`.
- **Outputs:** `results.json` (every table, per-race values and equity paths), `per_race_full.csv`, `bets_full.csv`, `fig1_windows.png` … `fig5_drawdown.png`, and the logs `run_all.log` and `c1_expanding.log`.

**Setup.**
- $1,000 starting bankroll.
- Kalshi taker fee 0.07·c·(1−c), rounded up to the cent per order. YES is bought at the ask, NO at 1 − bid, and sales are at the bid.
- 46 Kalshi winner markets: 24 races in 2025 and 22 in 2026. In-race: the 18 dry 2026 races with 1-minute quotes.
- CIs are 95% race-block bootstrap intervals (10,000 resamples).
- Verdict scale (same as round5):
  - **strong**: the CI excludes 0 and the sign holds without the best race.
  - **medium**: the 95% CI excludes 0, or the 90% CI excludes 0 with at least 2/3 of races having the same sign.
  - **weak**: there is a direction, but the CI includes 0.
  - **none**: anything else.

**What is in-sample.** Some parameters were fixed in earlier rounds after those rounds had seen the 2025–2026 prices:
- δ = .02, the 10c spread cap, and the .5/.5 log pool;
- ¼ Kelly and the 5% race cap;
- the pole rule: the .15 s margin was set in round2, but the "pole is underpriced only above .15 s" split was found post hoc in round4 on all 46 races;
- the 10-race researcher and pole gates;
- the in-race minute 0–3 window and the +15-point hedge.

So **no part of 2025 is a pristine test of the pole rule.** 2025 is the cleaner test only for the DF4 model bets, because DF4 itself was designed without prices.

Everything that is fitted uses only races before the one traded: the DF4 refit, the pole base rate, the gates, and the in-race C1now second stage (expanding window). The in-race v2 first stage is single-LORO, so later races enter its structural parameters (no winner labels are used).

## Headline

| Question | Answer | Verdict |
|---|---|---|
| Does the full strategy make money? (lights-out entry + ¼ Kelly + all overlays + in-race minutes 0–3, rolling models) | **+5.71 $/race [−1.64, +13.47]**; $1,000 → $1,262; max drawdown 5.5%; P(loss > 50%) = 0.0000 | weak |
| … in 2025 only (the cleaner test) | **+2.04 [−6.04, +11.90]**; $1,000 → ≈$1,047 after 24 races | weak |
| … in 2026 only | +9.71 [−2.40, +21.87] | weak |
| Which window? | Pre-race, with market-anchored π: T1 +3.20, T1+12h +2.78, start − 1 h +4.56, lights-out +4.41 $/race (flat $10). All CIs include 0, and the windows do not differ (lights-out − start − 1 h: −0.15 [−1.43, +1.22]). T0 (2026 only) +7.50 [−6.04, +25.08]. | weak; no window is better |
| Model-only vs market-anchored π | Model-only DF4 loses at every pre-race window (−1.2 to −7.4 $/race). The pool is positive at every window. In-race, model-only v2/A3 loses strongly (−20.6 [−33.8, −2.4]). | pool > model-only (direction consistent; the in-race model-only loss is strong) |
| Market-only π | Trades almost never: 0–2 bets per window over 46 races, −0.09 $/race | as expected |
| In-race windows (rolling C1now, 13 races) | Minutes 0–3: −2.65 [−16.77, +14.65]. Any minute: +5.63 [−13.99, +28.26]. Only the non-chronological LORO version is significant (any minute +22.57 [+2.86, +48.32]). | weak / none (the LORO result is not admissible) |
| Sizing | Ex post, uncapped Kelly gives far more terminal wealth (full Kelly $20,428), but drawdown is 75% and P(drawdown > 50%) = 0.77. Realised edges are too noisy to estimate the true edge: ratio realised/predicted 1.83 [−0.15, +3.46]. ¼–⅛ Kelly keeps P(drawdown > 50%) ≤ 0.0005. | supports fractional Kelly + cap (argument; not a significance test) |
| Overlays | None changes mean P&L significantly. The caps, researcher veto and hedge cut the drawdown (no-veto 13.2% vs full 5.5%; no-hedge 9.3%). The per-contract cap costs −3.15 [−8.26, +1.55] $/race, mostly by shrinking 4 winning pole bets. | weak / none for each |
| Gates vs no gates | No-gates (uncapped ¼ Kelly) earns +48.42 [+8.38, +95.53]; full − no-gates = −42.72 [−85.78, −6.59]. But 2025 gives +3.87 [−17.68, +25.92], and half the profit is 4 pole bets that were all won (in-sample rule). | strong in-sample (2026-driven); not evidence in 2025 |

**Bottom line for the paper.**
- With strictly rolling parameters, the full strategy is a small, low-risk positive: about +0.5–0.9% of bankroll per race. Its CI includes 0, and 2025 alone is close to 0.
- Ordering of the evidence: market-anchoring > model-only (consistent), and fractional Kelly with caps > Kelly (risk argument). Timing within the pre-race weekend matters little.
- The in-race component adds nothing once its model is fitted chronologically.

## 1. Trading windows (model bets only, flat $10 per bet, ≤ 5 bets per race, δ = .02, spread ≤ 10c)

| Window | Races | π = log pool: $/race [CI] | Bets | Hit rate | 2025 / 2026 | π = model only | π = market only |
|---|---|---|---|---|---|---|---|
| T0 = lights-out − 72 h (pre-weekend) | 22 (2026; 2025 has no candles this early) | +7.50 [−6.04, +25.08] | 48 | .56 | – / +7.50 | −7.39 [−22.55, +12.42] (DF4-form only) | 0 bets |
| T1 = quali end + 1 h | 46 | +3.20 [−1.66, +8.86] | 67 | .64 | +3.23 / +3.17 | −2.57 [−8.73, +4.26] | 0 bets |
| T1 + 12 h | 46 | +2.78 [−2.46, +8.67] | 80 | .63 | +1.97 / +3.66 | −3.13 [−9.10, +3.22] | 1 bet |
| Lights-out − 1 h (grid model) | 46 | +4.56 [−0.25, +10.08] | 72 | .71 | +3.48 / +5.74 | −2.14 [−7.90, +4.23] | 2 bets |
| Lights-out (grid model; last hourly candle) | 46 | +4.41 [−0.68, +10.07] | 76 | .67 | +2.20 / +6.82 | −1.17 [−7.08, +5.15] | 2 bets, −$6 |
| In-race minutes 0–3, expanding C1now | 13 | −2.65 [−16.77, +14.65] | 48 | .56 | – | −20.57 [−33.81, −2.41] (v2) **strong loss** | 0 bets |
| In-race any minute, expanding C1now | 13 | +5.63 [−13.99, +28.26] | 61 | .61 | – | −20.57 (v2) | 0 bets |
| In-race minutes 0–3, LORO C1now (not rolling) | 18 | +15.61 [−0.44, +39.00] | 59 | .83 | – | −17.90 [−27.84, −7.12] (A3) | 4 bets |
| In-race any minute, LORO C1now (not rolling) | 18 | +22.57 [+2.86, +48.32] | 82 | .84 | – | −19.01 [−28.19, −9.45] | 5 bets |

- **Pre-race: every window is weakly positive with the pool and weakly negative with the model alone.** Paired, lights-out minus T1 is +1.21 [−2.50, +5.17] and lights-out minus T1+12h is +1.63 [−0.77, +4.14]. Waiting until the grid is known adds little.
- **Rolling window choice.** At each race I took the window with the best past mean (≥5 races). It picked start − 1 h in 35 races and lights-out in 11, and earned +3.83 [−1.09, +9.41]. This is no better than fixing lights-out in advance.
- **T0 vs lights-out on the same 2026 races.** On the 13 races where the expanding model exists: T0 +11.55 vs lights-out +5.76. On the 18 in-race races: +8.50 vs +7.70. The T0 CIs are about ±20, so this says nothing.
- **In-race.** The positive in-race numbers exist only with the LORO model, which trains on later races. With the chronologically fitted C1now the start-of-race window is −2.65. The round5 "start-of-race repricing" profit therefore does not survive a rolling fit; in 2026 it depends on ITA and on leakage from later races.
- **Market-only π trades twice pre-race.** The rule should never fire with market-only π, but it did: twice pre-race (lights-out, a NO side) and 4–5 times in-race (LORO set). This happens when the additive de-vig pushes a price below the bid by more than fee + δ. These bets lost $6 in total, a small artefact of de-vigging the dead-car overround.

## 2. Position sizing (lights-out, pool model bets + pole rule, no gates, compounding)

| Sizing | Cap | Terminal $ | Mean log growth / race | Max DD | Mean / sd per race | P(terminal loss > 50%) | P(DD > 50%) | Wealth after 2025 | Bootstrap terminal 5% / median |
|---|---|---|---|---|---|---|---|---|---|
| flat $10 | none / 5% | 1,271 | +.0052 | 7.8% | .28 | 0 | 0 | 1,053 | 1,047 / 1,266 |
| flat 1% | none / 5% | 1,295 | +.0056 | 7.7% | .28 | 0 | 0 | 1,050 | 1,039 / 1,289 |
| full Kelly | none | 20,428 | +.0656 | **74.8%** | .32 | .018 | **.77** | 938 | 999 / 20,162 |
| full Kelly | 5% | 1,387 | +.0071 | 21.8% | .20 | 0 | .0001 | 1,014 | 907 / 1,383 |
| ½ Kelly | none | 7,912 | +.0450 | 46.1% | .33 | .0014 | .12 | 1,116 | 1,568 / 7,691 |
| ½ Kelly | 5% | 1,448 | +.0081 | 20.0% | .23 | 0 | 0 | 1,038 | 961 / 1,444 |
| ¼ Kelly | none | 3,228 | +.0255 | 25.5% | .33 | .0001 | .0005 | 1,093 | 1,378 / 3,172 |
| **¼ Kelly** | **5%** | **1,452** | **+.0081** | **17.6%** | **.25** | **0** | **0** | 1,045 | 992 / 1,445 |
| ⅛ Kelly | none | 1,867 | +.0136 | 13.4% | .33 | 0 | 0 | 1,054 | 1,203 / 1,849 |
| ⅛ Kelly | 5% | 1,422 | +.0076 | 13.0% | .28 | 0 | 0 | 1,038 | 1,045 / 1,417 |

Mean return per race (% of wealth): ¼ Kelly + cap gives +0.88% [−0.12, +1.94], with 2025 at +0.24% [−1.12, +1.68]. Full Kelly without a cap gives +11.1% [+2.1, +21.7], with 2025 at +2.1% [−6.6, +11.1]. In 2025, full Kelly *lost* money (wealth 938 after 24 races, a 75% drawdown on the way). Every uncapped Kelly variant earned its terminal wealth in 2026.

**The edge-estimation-error argument for fractional Kelly.** These are the 80 bets of the no-gate lights-out strategy (76 model, 4 pole):
- **Predicted edge per $1 contract:** .067. **Realised:** .123. Ratio 1.83, race-bootstrap CI [−0.15, +3.46]. For model bets only: 1.64 [−0.57, +3.63]. In 2025: 0.56 [−2.76, +3.75]. In 2026: 2.53 [−0.13, +4.95].
- **By quartile of predicted edge** (.029, .044, .063, .100): realised edges are .059, .041, .001, .285. They are not monotone.
- **What this means.** Over 46 races, the true edge cannot be pinned down to better than a factor of several. It is consistent with zero and with three times the model's estimate. Kelly is optimal only when the edge is known. With an edge that may be overstated, the growth-optimal fraction shrinks, and over-betting is far more costly than under-betting: growth falls quickly past the optimum, and the drawdown risk of full Kelly is P(DD > 50%) = .77.
- **Ex-post growth curve** (`fig2_sizing.png`, right panel; this is in-sample).
  - **Without a cap**, growth rises up to about 1.25× Kelly. That is only because 2026 happened to be favourable. In 2025 full Kelly lost.
  - **With the 5% cap**, growth is flat from ⅛ to ½ Kelly: about 0.8% per race.
- **Recommendation:** ¼ Kelly with a 5% race cap. It takes most of the capped growth, with a drawdown of about 18% here and P(DD > 50%) ≈ 0.

## 3. Risk-management overlays (full = lights-out + ¼ Kelly + all overlays + in-race minutes 0–3, expanding C1now)

| Variant | $/race [CI] | 2025 / 2026 | Terminal $ | Max DD | P(loss > 50%) | Full − variant: $/race [CI] | Verdict |
|---|---|---|---|---|---|---|---|
| **Full** | **+5.71 [−1.64, +13.47]** | +2.04 / +9.71 | 1,262 | 5.5% | 0 | – | weak |
| no per-race cap (5%) | +5.71 [−2.82, +14.78] | +1.81 / +9.97 | 1,263 | 6.0% | 0 | −0.01 [−2.52, +2.10] | none |
| no per-contract cap (2%) | +8.86 [−0.46, +19.03] | +2.19 / +16.13 | 1,408 | 7.4% | 0 | −3.15 [−8.26, +1.55] | weak (the cap costs money) |
| no pole stop (calibration gap < .05) | identical | | | | | 0 (never binding) | none |
| no researcher veto | +6.70 [−1.67, +15.62] | +2.75 / +11.01 | 1,308 | **13.2%** | 0 | −0.99 [−5.46, +3.06] | weak; the veto halves the drawdown |
| no event freeze / cancel (in-race) | +6.57 [−0.98, +14.57] | +2.04 / +11.51 | 1,302 | 5.5% | 0 | −0.86 [−2.70, +0.31] | weak (the freeze costs a little) |
| no +15-point half-sell hedge | +6.94 [−3.51, +18.11] | +2.04 / +12.29 | 1,319 | **9.3%** | 0 | −1.23 [−5.70, +3.13] | weak; the hedge cuts the drawdown |
| no "no trades in last 10 min" | identical | | | | | 0 (never binding) | none |
| no in-race component | +5.74 [−0.49, +12.62] | +2.04 / +9.79 | 1,264 | 5.5% | 0 | −0.04 [−3.55, +4.10] | none |
| full with LORO in-race model (not rolling) | +8.23 [+0.71, +16.47] | +2.04 / +14.98 | 1,378 | 5.5% | 0 | −2.52 [−7.89, +2.34] | not admissible |

- **P&L by component (full strategy).** Model bets: +$48.9 in 2025 (14 bets, hit .57) and +$164.5 in 2026 (28 bets, hit .75). Pole: +$141.9 (4 bets, all 2026, all won). In-race: −$44.5 (21 bets, hit .38).
- **Gates passed.** The researcher veto allowed model bets in 26 of 46 races. The pole gate was open in 39 of 46 races. The in-race veto never fired, with either model (as in round5).
- **Overlays as risk tools, not profit sources.** No overlay changes mean P&L significantly; they act as **risk tools**. In P(loss > 50%) every variant rounds to 0 under ¼ Kelly + caps, so the measurable risk effect is the max drawdown. The researcher veto (5.5% vs 13.2%), the hedge (vs 9.3%) and the per-contract cap (vs 7.4%) each lower it. The pole stop and the last-10-minutes rule never bound in these samples.

## 4. Equity curves and drawdown

- `fig4_equity.png`: wealth in race order, 2025 → 2026, for the full strategy (with the LORO in-race variant dotted), no gates, and market-only.
- `fig5_drawdown.png`: the drawdown for the same curves.

Full: flat through 2025 (lowest point −5.5%), then up in 2026 to $1,262. No gates: −25% by mid-2025, then $3,228 on the 2026 pole and favourite wins. Market-only: flat at $996.

## 5. Sensitivity (full strategy; every row is in-sample)

| Change | $/race [CI] | 2025 / 2026 | Terminal $ | Max DD | Bets |
|---|---|---|---|---|---|
| δ = 0 | +3.37 [−2.82, +10.19] | +1.27 / +5.67 | 1,155 | 6.5% | 109 |
| **δ = .02 (base)** | **+5.71 [−1.64, +13.47]** | +2.04 / +9.71 | 1,262 | 5.5% | 67 |
| δ = .05 | +4.07 [−1.69, +10.22] | +0.73 / +7.71 | 1,187 | 5.0% | 43 |
| spread cap 5c | +5.70 (same bets as 10c up to rounding) | | 1,262 | 5.5% | 67 |
| spread cap none | +5.71 (identical) | | 1,262 | 5.5% | 67 |
| pole margin .10 s | +5.22 [−2.06, +12.91] | +1.18 / +9.62 | 1,240 | 7.4% | 70 |
| **pole margin .15 s (base)** | +5.71 | | 1,262 | 5.5% | 67 |
| pole margin .20 s | +4.92 [−2.34, +12.56] | +2.04 / +8.07 | 1,226 | 5.5% | 66 |

The base values happen to be the best row in each block. Because these base values were set by earlier rounds that looked at these same data, that ordering is not evidence. The spread cap never binds at lights-out, because winner-market spreads there are ≤ 5c. The results move by only ±$2.5 per race across all settings: no setting changes the qualitative answer.

## Honest limits

- **The effective sample is races:** 46 pre-race, 13 in-race (rolling). Every CI is wide.
- **The 2026 profit rests on a few large wins.** Four pole bets were all won, and the pole rule's margin is a post-hoc finding on these races.
- **Fills.** Pre-race fills assume the last hourly candle close can be traded in any size. In-race fills assume the next 1-minute close. There is no depth data.
- **2025 has no T0 window,** because its Kalshi candles start about 24 h before the race.
- **Grid timing.** The official grid has no publication time stamp. It is used only at start − 1 h and at lights-out.
- **The in-race first stage (v2 structural parameters) is single-LORO.** Even the "expanding" C1now is therefore not fully chronological.
- **The bootstrap treats races as iid.** It ignores season-level regime shifts, which is the main risk visible here (2025 vs 2026).

## Errors (verbatim)

1. **First attempt to write the engine file.** It was written through a bash heredoc combined with an inline `python -c`. The shell returned `/usr/bin/bash: -c: line 145: unexpected EOF while looking for matching ``''` and no file was written. I re-wrote it with the file tool. No result was affected.
2. **First smoke test.** `AttributeError: partially initialized module 'data' has no attribute 'jl' (most likely due to a circular import)`. My `data.py` shadowed round2's `data.py`. I renamed it to `bt_data.py` and reran from scratch. No result had been produced before the fix.
3. **Figure script.** `SyntaxWarning: invalid escape sequence '\$'` in two axis labels. These were cosmetic and fixed by using raw strings. The first render also showed a mathtext-garbled "$" in two axis labels and a legend overlapping data; both were fixed before the final PNGs.
4. No errors or warnings appear in `c1_expanding.log` or `run_all.log`. The write guard never triggered.
