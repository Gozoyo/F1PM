# Round 9: new out-of-sample minute data, calibrated benchmarks, the lap × price grid re-tested, and a survival-corrected market

**What this round did.**
- Rounds 7–8 had in-race minute prices for only 18 dry 2026 races. Every in-race finding was in-sample.
- This round downloaded **new, independent minute data**:
  - Kalshi 1-minute quotes for all 24 races of 2025;
  - Polymarket 1-minute prices for 42 race-winner events (July 2024 – Nov 2026).
- It then re-tested the round 7 claims **only on races that rounds 7–8 never used**.

**Rules followed.**
- `PROTOCOL.md` was written before any result. Both amendments are dated and were made before any result.
- No orders, no trading-API login, no account actions. Only public unauthenticated GET market-data endpoints were used, with pauses between requests.
- No pretrained or downloaded models: every model was fitted from scratch on this machine.
- No screen, no SSH/GPU server.
- Every file is in `review/round9/`, and every script imports the write guard. A final check (`find -newer`) found no file changed outside the folder.

**Statistics.**
- CIs are 95% race-bootstrap intervals (10,000 resamples, seed 598). The calibration-slope CIs use 2,000 resamples (see Deviations).
- Verdicts use the round 8 scale (strong / medium / weak / none). Within a family of comparisons, strong or medium is downgraded to weak unless the Holm-adjusted p < .05.
- "Log loss" is −log(probability the forecast gave the actual winner), in nats. Lower is better.

## Data obtained (STEP 0)

| Source | What worked | Races usable |
|---|---|---|
| Kalshi 2025 | Public `/historical/markets/{ticker}/candlesticks?period_interval=1`: 1-minute bid/ask for every contract, from 30 min before lights-out to +2.5 h. The `/series/...` endpoint returns 404 for settled 2025 markets. The public trades endpoint also works, but was not needed. | 24 races downloaded. 23 matched to OpenF1 laps (2025 Miami's cached lap table starts at lap 25, so it is excluded). **Primary out-of-sample set "K25-dry": the 20 dry 2025 races.** |
| Kalshi 2026, wet | Kuala Lumpur (`BAH`) fetched the same way; Canada (CAN) and Brazil (BRAZ) already cached. | Sensitivity set **"K_all"** = 20 dry + 3 wet 2025 + 3 wet 2026 = **26 races**. |
| Polymarket | gamma `events` + `clob prices-history?fidelity=1`: one price per minute (last trade / mid). There is **no bid/ask history**, so Polymarket is used for scoring forecasts and for win-rate checks only, never for P&L. | In-race: **"PM_new"** = 36 races not in rounds 7–8 (11 from 2024, 22 from 2025, BAH, BRAZ); **"PM_all"** = 40 races. Pre-race (T1): 41 races. |

Every 2025 Kalshi settlement winner matched the OpenF1 classified winner. Polymarket's 2024 events list only 7–11 drivers each.

## Headline

| Question | Answer (95% CI) | Verdict |
|---|---|---|
| **1a. Pre-race: are the models within ~0.05 nats of the market?** (46 Kalshi races, T1 = quali end + 1 h) | Model − Kalshi log loss: DF4 −0.016 [−0.159, +0.120]; ridge −0.042; RF −0.068; XGB +0.013; grid softmax +0.046; pool −0.063 [−0.139, +0.009]. No difference survives Holm (all p_Holm ≥ .53). | **Tied with the market** (weak everywhere). The point estimates are within 0.05 for 4 of 6 models, but **no model is *shown* to be within 0.05**: every 90% CI is wider than ±0.05. |
| 1b. Calibration pre-race | Calibration slopes (1 = calibrated; above 1 = too cautious, below 1 = too confident): Kalshi 1.40 [1.10, 1.86]; DF4 1.49 [1.20, 2.04]; pool 1.55; ridge 1.30; RF 1.08; XGB 0.99; grid 1.11; Polymarket 1.08 [0.75, 1.76]. | **Kalshi pre-race prices are under-confident:** favourites are priced too low. RF, XGB and Polymarket are close to calibrated. |
| 1c. Second market: Polymarket vs Kalshi (30 common races) | Prices agree closely: mean \|difference\| 0.008 per driver, logit correlation .97, same favourite in 97% of races. Polymarket log loss is lower: −0.072 [−0.155, −0.004]. | Polymarket better pre-race (strong as a single test; in the vs-Polymarket family Holm p = .25, so weak) |
| **1d. In-race on new races** (20 dry 2025 races, all models frozen on 2026) | vs Kalshi additive: recalibration −0.054 [−0.081, −0.015] (Holm p = .036); survival-corrected +0.001; S1 +0.251; Shin +0.085; proportional +0.177. | **Recalibration beats the raw market out of sample (strong).** In round 8 this was only weak. |
| **H2a** Contracts under 10c lose | 1 win in 2,139 entries; P&L −0.994 per $1 [−1.000, −0.981]; Holm p < .001. Polymarket: 3 wins in 3,128 entries at a mean price of 1.0c. | **strong — replicates** |
| **H2b** Favourites ≥ 70c after half distance are underpriced | Kalshi: 49 of 51 won, against a mean cost (ask + fee) of .922. Win rate − cost +0.038 [−0.045, +0.088]; P&L +0.042 per $1 [−0.058, +0.103]; Holm p = .73. Polymarket: **85 of 85 won** at a mean price of .898. Exact 95% lower bound on the win rate .958 > .898. | Kalshi (tradeable): **weak** — right sign, not significant after the ask and fee. Polymarket (prices only): the underpricing itself is confirmed. |
| **H2c** Post-hoc rule: buy the favourite once at 90% distance if mid ≥ .70 | Kalshi: 14 of 15 won; P&L −0.043 per $1 [−0.202, +0.040]. The single loss (Piastri, Hungary 2025, bought at .88) wiped out the 14 small wins. Polymarket: 32 of 32 won at a mean price of .943 (+0.057). | **weak — not confirmed as a profitable trade** |
| 3a. Where do market and empirical hazards diverge? | First 25% of the race: the market's leader hazard is much lower than history's (−0.031 [−0.037, −0.025] per lap; strong in 2025, 2026 and Polymarket). Last 10%: the market's is higher (2025: +0.073 [+0.013, +0.154], strong). By gap: the market is *less* worried than history when the leader is within 3 s, and *more* worried when the gap is ≥ 3–8 s. | strong, replicates round 7, sharper by gap |
| **3b. Survival-corrected market** (w(f) fitted on 2026) | 20 dry 2025 races, winner log loss: +0.0004 [−0.048, +0.034] overall. First half +0.032 (worse, strong), last 10% −0.090 [−0.215, −0.006] (better, strong). Paper trading **−12.26 $/race [−17.53, −6.64]**. Polymarket (36 races): +0.041 [+0.002, +0.091], worse. | **No overall gain, loses money** (overall: none/weak; trading: strong negative) |

## STEP 1 — Benchmarks (`prerace9.json`, `fig1_calibration.png`; in-race in `inrace9.json → inrace`)

**Pre-race, 46 Kalshi races (24 in 2025, 22 in 2026).** "Within 0.05": *shown* if the 90% CI of model − market lies inside ±0.05; *on average* if only the point estimate does.

| Model | Log loss | Brier | Calib. slope | Calib. intercept | − Kalshi (Holm p) | Within 0.05? |
|---|---|---|---|---|---|---|
| Kalshi additive | 1.069 [0.892, 1.252] | .551 | 1.40 [1.10, 1.86] | +0.44 | – | – |
| DF4 (PL top-3) | 1.053 [0.868, 1.246] | .521 | 1.49 [1.20, 2.04] | +0.62 | −0.016 [−0.159, +0.120] (1.00) | on average |
| Ridge logit | 1.027 | .536 | 1.30 [1.03, 1.76] | +0.34 | −0.042 [−0.164, +0.083] (1.00) | on average |
| Random forest | 1.001 | .513 | 1.08 [0.85, 1.48] | +0.08 | −0.068 [−0.236, +0.107] (1.00) | outside (better), not significant |
| XGBoost | 1.082 | .528 | 0.99 [0.79, 1.37] | −0.01 | +0.013 [−0.193, +0.233] (1.00) | on average |
| Grid softmax | 1.115 | .529 | 1.11 [0.92, 1.41] | +0.15 | +0.046 [−0.177, +0.268] (1.00) | on average |
| Pool .5 DF4 + .5 Kalshi | 1.006 | .515 | 1.55 [1.23, 2.12] | +0.60 | −0.063 [−0.139, +0.009] (.53) | outside (better), not significant |
| Polymarket additive (41 races) | – | – | 1.08 [0.75, 1.76] | +0.10 | see below | – |

- **Reliability curve for Kalshi** (each bin: count, then predicted → observed):
  - below 2c: 728 driver-races, 0.2% → 0%;
  - 10–20c: 43, 14% → 16%;
  - 30–50c: 32, 39% → 38%;
  - **50–70c: 21, 61% → 76%**.
  - In plain words: below 50c the prices are well calibrated, but the favourite is underpriced. This is the same favourite–longshot pattern found in-race.
- **By year,** model − Kalshi:
  - 2025: DF4 −0.073, pool −0.092;
  - 2026: DF4 +0.045, pool −0.031.
  - The sign flips between years for DF4, so there is no stable edge.
- **Polymarket vs Kalshi, 30 common races:**
  - log loss: Polymarket 0.981, Kalshi 1.052; difference −0.072 [−0.155, −0.004];
  - Brier difference −0.028 [−0.060, −0.002].
  - Against Polymarket, every model is worse on average (DF4 +0.059, ridge +0.078, RF +0.076). The pool with Kalshi is level: +0.007 [−0.085, +0.097]. All are weak.
- **All 41 Polymarket T1 races,** model − Polymarket:
  - DF4 −0.108 [−0.481, +0.147];
  - the other models within ±0.03.
  - These CIs are wide because the 2024 Polymarket events list only 7–11 drivers.
- **Verdict.** Our pre-race models are *close to* the market, never reliably better or worse. That is what an efficient market predicts, and it argues against leakage. With 46 races, the CIs are about ±0.13 nats wide, so equivalence within 0.05 cannot be *proven*.

**In-race benchmark on new races** (minute-level winner log loss; all models frozen on 2026 data; Holm over 7 alternatives).

| Model | 20 dry 2025 (Kalshi) | − market (Holm p) | 26 incl. wet | 36 Polymarket-new | − market (Holm p) |
|---|---|---|---|---|---|
| Market additive | 0.405 [0.257, 0.604] | – | 0.474 | 0.588 | – |
| Recalibration (2026-fitted) | **0.351** | **−0.054 [−0.081, −0.015] (.036) strong** | −0.060 (.004) strong | 0.538 | −0.050 [−0.083, −0.004] (.19) weak |
| Logistic grid M2 (renormalised) | 0.409 | +0.004 (1.0) weak | +0.011 | 0.537 | −0.052 (.19) weak |
| Survival-corrected | 0.406 | +0.001 (1.0) weak | +0.031 | 0.628 | +0.040 (.19) weak |
| S1 (round 8) | 0.656 | +0.251 [+0.031, +0.556] (.011) strong | +0.368 | 0.863 | +0.275 strong |
| Shin | 0.490 | +0.085 strong | +0.080 | 0.587 | −0.001 |
| Proportional | 0.583 | +0.177 strong | +0.168 | 0.633 | +0.045 |
| Raw mid* | 0.366 | −0.039 | −0.052 | 0.470 | −0.118 |

- \*As in round 8, the raw mid "wins" winner log loss only because its prices sum to more than 1. On proper scores it is worse than additive: Brier +0.016 [+0.002, +0.037], per-contract log loss +0.012 (strong).
- **The recalibration gain is concentrated after half distance:**
  - 50–75%: −0.106 [−0.137, −0.066];
  - 75–100%: −0.065 [−0.104, −0.015];
  - 0–25%: +0.008.
- **Kalshi vs Polymarket in-race (20 common 2025 races):**
  - mean \|difference\| 0.008 per contract;
  - but 0.053 [0.027, 0.099] on the current leader;
  - log loss difference −0.006 [−0.139, +0.125].

## STEP 2 — Lap × price grid, out of sample (`inrace9.json → grid`, `fig2_lap_price_grid_oos.png`)

**Setup.** The buckets and the entry unit are identical to round 7: one entry per contract per lap bucket, at the bucket's first lap, buying YES at the next-minute ask, fee included. Only races never used in rounds 7–8 are included. Holm is applied over H2a–H2c. The "CP" interval is the exact Clopper–Pearson 95% interval for the win rate.

| Hypothesis | Set | Entries (wins) | Win rate, CP 95% | Mean cost* | P&L per $1 | Verdict |
|---|---|---|---|---|---|---|
| H2a < 10c | K25-dry | 2,139 (1) | [.000, .003] | .030 | −0.994 [−1.000, −0.981] | **strong** (Holm < .001) |
| | K_all | 2,809 (1) | [.000, .002] | .028 | −0.995 | strong |
| | PM_new | 3,128 (3) | [.000, .003] | .010 (price) | n/a | win − price −0.009 [−0.012, −0.007] |
| H2b ≥ 70c, ≥ 50% done | K25-dry | 51 (49) | [.865, .995] | .922 | +0.042 [−0.058, +0.103] | weak (Holm .73) |
| | K_all | 62 (60) | [.888, .996] | .923 | +0.049 [−0.036, +0.099] | weak |
| | PM_new | 85 (85) | [**.958**, 1] | .898 (price) | n/a | win − price **+0.102 [+0.087, +0.118]** |
| H2c fav at 90% if mid ≥ .70 | K25-dry | 15 (14) | [.681, .998] | .970 | −0.043 [−0.202, +0.040] | weak (Holm .73) |
| | K_all | 19 (18) | [.740, .999] | .967 | −0.024 | weak |
| | PM_new | 32 (32) | [.891, 1] | .943 (price) | n/a | +0.057 [+0.039, +0.078] |

\*Kalshi: next-minute ask plus fee. Polymarket: price.

**The full grid (20 dry 2025 races; market mid; `fig2`).** For each cell, win rate − mean price:
- **Longshots under 10c, every lap bucket:** −0.01 to −0.02 (329–373 entries each, 0 wins in five of six buckets).
- **50–70c in the first half:** +0.18 to +0.30, but only 8–9 entries per cell. These were not pre-registered, so they are exploratory.
- **70–90c at 25–75%:** +0.16 / +0.18 (9 and 14 entries, all won).
- **≥ 90c after 75%:** +0.03 to +0.05 (all won).
- **10–50c:** mostly negative (−0.06 to −0.25).

The pattern matches round 7. The size of the favourite cells is again within what one loss would erase.

**Model-price grids and the improved grid** (fitted only on the 2,358 entries of 2026, scored on new races).

Per-entry binary log loss, model − raw mid:

| Model | 20 dry 2025 races | 36 Polymarket-new races |
|---|---|---|
| `pa` (additive) | −0.0128 [−0.0219, −0.0059] | −0.011 |
| M1 recalibration | **−0.0155 [−0.0256, −0.0068]** | −0.016 |
| M2 logistic in (logit p, f, logit p × f) | −0.0116 [−0.0168, −0.0058] | −0.010 |
| M3 isotonic per lap bucket | −0.0027 [−0.0149, +0.0184] | +0.007 |

Against `pa`, the same score gives:
- M1 −0.0027 [−0.0055, +0.0015];
- M2 +0.0012;
- M3 +0.0101 (all weak).

In plain words: removing the overround (additive de-vig) gives most of the gain. A calibrated grid adds little, and isotonic per bucket overfits 2026.

**Trading the improved grid** (YES if calibrated P − ask − fee > .02):
- M2: 49 bets, 39 won, −0.082 per $1 [−0.194, +0.037];
- M3: 80 bets, 48 won, **−0.258 [−0.355, −0.152]**.

**STEP 2 verdict.**
- The longshot loss replicates out of sample (strong).
- Late favourites do win more often than their price says. On Polymarket this is now proven by an exact bound (85/85 against a price of .90).
- On Kalshi, **after the ask and the 7%·p(1−p) fee, the edge is not significant**: H2b +4c per $1 with a CI through 0; H2c negative.
- At .97–.99 asks, the upside per bet is about 1c. One upset (Hungary 2025: Piastri at .715 mid / .88 ask with 30% of laps left, beaten on strategy) costs as much as 14 wins.

## STEP 3 — Survival model backing out the market's probability (`inrace9.json → hazard, survcorr`, `fig3`, `fig4`)

**(i) Market-implied hazard.** The *average remaining* hazard is λ̄_mkt = −log p / laps left. The *instantaneous* hazard is the lap-to-lap rise of a Whittaker-smoothed log p within each leader spell (λ = 25; spells of 5 or more laps). This replaces round 8's noisy raw minute slope.

**(ii) Empirical hazard.** This is round 7's logistic hazard of *permanent lead loss*, with covariates:
- gap;
- whether the leader / P2 still owes a stop;
- tyre-age difference;
- laps remaining;
- SC / VSC / red flag.

It is refit chronologically: each target uses only the dry races before it, from 2023 on.

**(iii) Comparison** (λ = per-lap hazard; market − empirical; 20 dry 2025 races, out of sample).

| Lap fraction | λ̄ market | λ̄ empirical | Difference | Instantaneous: market | Instantaneous: empirical h1 | Leader win rate | Leader price |
|---|---|---|---|---|---|---|---|
| 0–10% | .011 | .042 | **−.031 [−.037, −.025]** | .031 | .026 | .83 | .57 |
| 10–25% | .012 | .032 | **−.020 [−.028, −.014]** | .018 | .026 | .82 | .61 |
| 25–50% | .030 | .028 | +.002 [−.009, +.016] | .020 | .029 | .73 | .58 |
| 50–75% | .044 | .056 | −.011 [−.035, +.010] | .025 | .059 | .76 | .64 |
| 75–90% | .047 | .044 | +.003 [−.037, +.035] | .006 | .042 | .90 | .76 |
| 90–100% | .104 | .031 | **+.073 [+.013, +.154]** | .010 | .034 | .95 | .83 |

**By gap to P2** (difference in average hazard, market − empirical):

| Gap | 2025 dry | 2026 dry | Polymarket-new |
|---|---|---|---|
| < 1 s | −.055 [−.102, −.016] | −.050 | −.079 |
| 1–3 s | −.023 [−.038, −.010] | −.010 | −.027 |
| 3–8 s | +.020 [−.007, +.052] | +.008 | +.011 |
| ≥ 8 s | +.014 [−.001, +.033] | +.012 | +.010 |

All three sets agree.

**Where they diverge.**
1. **Early in the race,** the empirical model is far too pessimistic about the leader: it gives P(leader wins) about .15, while in 2025 the leader actually won 83% of the time.
   - The market (.57) is closer, but it was also too low in 2025, a McLaren-dominated year.
2. **When the leader is close to P2 (< 3 s),** history says the lead is fragile, but the market treats it as fairly safe.
3. **When the leader is comfortably clear (≥ 3 s), and in the last 10%,** the market prices more risk than history supports. This is the "late favourite underpriced" effect, now confirmed out of sample (+.073 per lap, strong).
4. **Instantaneous rates.** After half distance, the smoothed market price rises *more slowly* than the empirical one-lap hazard implies: 50–75% −.029 [−.058, −.008]; 75–90% −.036 [−.089, −.003]. The market under-reacts to every lap the leader survives.

**(iv) Survival-corrected market (pre-registered).**
- **Method.** λ_c = (1 − w(f))·λ̄_mkt + w(f)·λ̄_emp, then P(leader) = exp(−λ_c · laps left); the other drivers are rescaled so the probabilities sum to 1.
- **Fitted weight** (18 2026 races only): w(f) = sigmoid(−4.20 + 6.43 f). That is .01 at the start, .27 at half distance, .65 at 75% and .83 at 90%. On 2026 itself it improves winner log loss from 0.591 to 0.577.

| Set (lap rows) | Market log loss | Corrected − market | First half | 50–90% | Last 10% | Brier diff. | Per-contract log loss diff. | Paper trading $/race (bets) |
|---|---|---|---|---|---|---|---|---|
| 20 dry 2025 (out of sample) | 0.399 | +0.0004 [−0.048, +0.034] | +0.032 [+0.014, +0.051] | −0.019 | **−0.090 [−0.215, −0.006]** | +0.002 | +0.0002 | **−12.26 [−17.53, −6.64]** (74; 28 YES −$143, 46 NO −$102) |
| 26 incl. wet | 0.457 | +0.030 [−0.026, +0.096] | +0.026 | +0.037 | +0.020 | +0.015 | +0.002 | −11.54 [−17.13, −6.13] (105) |
| 36 Polymarket-new | 0.573 | **+0.041 [+0.002, +0.091]** | +0.030 | +0.054 | +0.026 | +0.027 | +0.002 | n/a |
| 18 2026 (fit set, in-sample) | 0.591 | −0.014 [−0.054, +0.022] | −0.008 | −0.017 | −0.025 | −0.007 | −0.001 | +3.89 [−11.57, +23.84] (83) |

**What the correction does.**
- It helps where the market is too pessimistic late in the race: the last 10% of dry 2025 races, strong.
- It hurts earlier, because the empirical hazard (even at small weight) pulls the leader down while early leaders actually won 70–83% of the time.
- Net effect: zero on dry 2025 and slightly worse on Polymarket.
- Its trades lose money. Both its YES bets on leaders and its NO bets on challengers lose after fees: it bets against the market exactly when the market is right.

**Round 8 S1 on new races (for completeness).**
- Winner log loss: +0.251 [+0.031, +0.556] vs market on dry 2025; +0.275 on Polymarket-new (strong, worse).
- Paper trading at δ = .02: **−105 $/race [−136, −74]** over 313 bets.
- The rate of change of the price is still no substitute for its level.
- S2 was not run on new races: it needs per-driver gap tables on the new minute grid, which the cached data do not provide without new fitting choices. This was declared in the protocol.

**STEP 3 verdict.**
- The divergences are real and replicate out of sample: market more relaxed early and with close gaps; more pessimistic late and with large gaps (strong).
- Shrinking the market's hazard toward the empirical one **does not** improve the market overall out of sample, and it is not tradeable (strong negative for trading).
- The useful part of the signal is captured better by a simple **learned recalibration of the price**, fitted on 2026 and tested on 2025: −0.054 nats, strong. It is a direct map from (price, recent price changes, fraction of race left) to probability.

## What this means (plain language)

1. **Our forecasting models are about as good as the betting market before the race.** They are not dramatically better or worse, which is what you would expect if the market is efficient and our models do not cheat. Kalshi pre-race prices undervalue the favourite. Polymarket was slightly better than Kalshi on the 30 races both covered.
2. **Long shots in a race are a bad buy.** Out of more than 2,000 sub-10c entries in new races, exactly 1 won. This is now firmly established on data the hypothesis was not built on.
3. **Late-race favourites really are a bit underpriced.** On Polymarket, 85 of 85 such favourites won at an average price of 90c. But on Kalshi, after paying the ask and the fee, the profit is a few cents per dollar with a CI through zero, and one upset erases it.
4. **The market's mistakes are systematic and depend on the gap to P2.**
   - The market treats a lead under 3 s as safer than history says.
   - It treats a lead of 3 s or more, or any lead late in the race, as riskier than history says.
   - A simple recalibration of the price learned on 2026 improves forecasts on 2025 by about 0.05 nats. A survival-model "correction" does not.

## Honest limits

- **Sample sizes.** 20 out-of-sample dry Kalshi races; ~36 Polymarket races, which overlap the Kalshi races in 2025 (the two are not independent evidence for 2025). 46 pre-race races.
- **Losses.** In the favourite tests the number of losses is 0–2, so the exact bounds, not the bootstrap, are the honest uncertainty.
- **Fills** assume the next-minute ask fills in any size. Real depth at .97–.99 is thin.
- **Polymarket** has no bid/ask history here. Its "price" is the last trade / mid, so its win-rate − price gaps are not P&L.
- **Years differ.** 2025 was a McLaren/Verstappen year with strong leaders (leader at lap 1 won 83%), while 2026 was not (49%). Models fitted on 2026 and scored on 2025 test transfer *across seasons*. That is harsher than within-season, and it uses later data to predict earlier races. No 2025 outcome was used in any 2026 fit.
- **Empirical hazard.** The logistic hazard is the round 7 specification. Its early-race pessimism, from the projection rule and temporary pit-cycle leaders, was known and was not re-tuned, by design.
- **Several alternatives were reported** (in-race family of 7, 3 hypotheses, 3 grid models). Holm is applied within each declared family, but not across the whole round.

## Errors and deviations (verbatim / as they happened)

1. **Kalshi fetch, first run, crashed on 2025 Miami:** `ValueError: cannot convert float NaN to integer` (lights-out time missing in the lap table). Fix: T0 = first lap end − 95 s (Amendment 1b), then re-run (cached files skipped). Later, Miami was excluded anyway: its lap table starts at lap 25 (Amendment 2).
2. **Polymarket fetch, first run:** `UnicodeDecodeError: 'gbk' codec can't decode byte 0x93 in position 286: illegal multibyte sequence` (Windows default encoding when re-reading cached JSON). The same error hit my first attempt to append Amendment 1 to `PROTOCOL.md`. Fix: explicit `encoding='utf8'` everywhere; re-run.
3. **The Kalshi fetcher also began downloading 2025 *podium* markets,** because the round 4 mapping lists them. I stopped it (`Stop-Process` on PID 30248) after three podium events. Those files are unused, and `panels.py` filters to `KXF1RACE-` events.
4. **Polymarket race matching.**
   - The first pass matched 2026 events by end date and mis-assigned four of them to the next race: US→MEX, Mexico→BRAZ, "Bahrain" (actually the Kuala Lumpur race)→SIN, Las Vegas→QATA. Those four got 0 price points, so no data were contaminated.
   - Fix: use the race date in the slug, and re-fetch.
   - The fix then matched the not-yet-run Abu Dhabi 2026 event to Qatar. `panels.py` now skips any event whose slug date is more than 1.5 days from the race, so that event was dropped (it also had no winner).
   - All of this happened before any score was computed.
5. **`inrace9.py` first launch:** `SyntaxError: positional argument follows keyword argument` (a keyword named `pnl_per_$1`). Fixed before anything ran.
6. **Deviations from the protocol.**
   - Calibration-slope CIs use 2,000 bootstrap resamples instead of 10,000 (Newton refits). The grid cells' P&L CIs also use 2,000.
   - The S1 trading threshold is fixed at δ = .02 rather than chosen on training races.
   - The survival training set drops races whose lap table starts after lap 1. This only affects 2025 Miami, which round 7 had included.
   - "PM_new" is the protocol's literal definition (not in round 7's 18), so it includes 2025 races that are also in the Kalshi set.
   - For the survival-corrected market, the "leader binary log loss" equals the winner log-loss difference by construction (the other drivers are rescaled proportionally), so it is not reported separately.
7. The first `inrace9.py` run (before the Polymarket download finished) produced Kalshi numbers identical to the final run; I looked at them before finishing the Polymarket data. Nothing was changed in response: no model, threshold or set was altered after seeing them.
8. **Write guard:** never fired. `find -newer guard.py` outside `review/round9/` found no files.

## Files

- **Protocol:** `PROTOCOL.md`.
- **Code:**
  - `r9.py` — helpers + guard;
  - `guard.py`;
  - `fetch.py` — public GETs + fetch log;
  - `panels.py` — minute panels and sets;
  - `ir9.py` — metrics, trading, S1, mappings, copied from round 8;
  - `surv.py` — round 7 hazard;
  - `prerace9.py`, `inrace9.py`, `figures.py`, `make_results.py`.
- **Data:**
  - `data/` — raw JSON (`k25/`, `k26/BAH/`, `pm/`), `fetch_log.jsonl` with URL, time, status and sha256;
  - `data_report.json` — per-race coverage and winner checks;
  - `cache/panels.pkl`, `cache/fc_oos.pkl`, `cache/rows.pkl`.
- **Results:** `prerace9.json`, `inrace9.json` (full), `results.json` (combined, without per-bet lists); logs `prerace9.log`, `inrace9.log`, `data/*.log`.
- **Figures:** `fig1_calibration.png`, `fig2_lap_price_grid_oos.png`, `fig3_hazard_mkt_vs_emp.png`, `fig4_survival_corrected.png`.

---

## NEW SECTION (added later, 2026-12-03): Follow-up (a) late-race recalibration trading rule, and (b) data gaps

Everything above this line is unchanged. The pre-registration is `late_rule/PROTOCOL.md`, and `PROTOCOL.md` Amendment 3 points to it; both were written before any result. Code and outputs: `late_rule/rule.py`, `late_rule/late_rule.json`, `late_rule/rule.log`, `late_rule/pm_other.py`, `late_rule/pm_other.json`.

**Rule.**
- **When:** only at minutes with ≥ 75% of race distance done. YES bets only.
- **Signal:** buy when the 2026-fitted recalibrated probability − (ask + fee) > δ.
- **Size:** at most one entry per contract per race, $10 stake, held to settlement.
- **Choice of δ (2026 only):** expanding-window recalibration on the 13 races BAR → QATA. Total 2026 P&L by δ:
  - δ = 0: $22.56; .01: $20.60; .02: $20.60; **.03: $24.51 (chosen)**; .05: $22.53; .08: $18.87; .10: $12.90.
  - On those 13 races (in-sample for δ), the rule made 13 bets and won 12: +1.89 $/race [−0.67, +4.31].
- **Test:** recalibration frozen on all 18 2026 races, δ = .03.

**Fill models.**
- (i) next-minute ask;
- (ii) next-minute ask + 1c, or + 2c (no trade if the price exceeds .99);
- (iii) size cap = the contracts traded in the fill minute (the candle's `volume`).
- **Depth:** the cached candles carry only per-minute traded volume and open interest. **There is no order-book depth**, so (iii) is a crude liquidity proxy.

**Results (95% race-bootstrap CI; family = the 4 fill models, Holm).**

| Set | Fill | $/race | Verdict (Holm p) | Bets (wins) | Hit | P&L per $1 | Worst single loss | Mean cost (break-even win rate) | Exact 95% CI for P(win) |
|---|---|---|---|---|---|---|---|---|---|
| 20 dry 2025 | (i) next ask | +0.27 [−0.94, +1.01] | weak (1.00) | 17 (16) | .94 | +0.032 | −$10.00 | .906 | [.713, .999] |
| | (ii) +1c | +0.18 [−1.01, +0.90] | weak | 17 (16) | .94 | +0.022 | −$10.00 | .915 | [.713, .999] |
| | (ii) +2c | +0.10 [−1.08, +0.80] | weak | 17 (16) | .94 | +0.011 | −$10.00 | .924 | [.713, .999] |
| | (iii) size cap | +0.08 [−1.11, +0.81] | weak | 15 (14) | .93 | +0.011 | −$10.00 | .910 | [.681, .998] |
| 26 incl. wet | (i) next ask | +0.41 [−0.56, +1.00] | weak (1.00) | 22 (21) | .95 | +0.049 | −$10.00 | .906 | [.772, .999] |
| | (ii) +1c | +0.32 [−0.64, +0.90] | weak | 22 (21) | .95 | +0.038 | −$10.00 | .916 | [.772, .999] |
| | (ii) +2c | +0.23 [−0.71, +0.80] | weak | 22 (21) | .95 | +0.027 | −$10.00 | .925 | [.772, .999] |
| | (iii) size cap | +0.26 [−0.69, +0.85] | weak | 20 (19) | .95 | +0.036 | −$10.00 | .909 | [.751, .999] |

**Size cap.**
- On the 20 dry races, 2 of the 17 bets had no traded volume in the fill minute and were skipped.
- For the rest, 94% of the $10 stake could be filled (95% on the 26-race set).

**What it does in practice.**
- The rule bets on the race leader at about 75–83% distance in 17 of 20 races, typically at an ask of .84–.96.
- Sixteen bets won, gaining $0.29–$1.77 each.
- The one loss was again Piastri, Hungary 2025: filled at .76 at 76% distance, −$10.
- That single loss cancels about 60% of all the gains.

**Verdict: weak.**
- The rule has the right sign under every fill model, but no CI excludes 0.
- Each extra cent of slippage costs about $0.08 per race.
- The exact lower bound on its win probability (.71) is far below the break-even rate (.91).
- The out-of-sample gain in forecast accuracy (−0.054 nats) does **not** translate into a demonstrable trading profit at Kalshi's late-race prices.

**(b) Data gaps — what could and could not be fixed.**
- **2025 Miami cannot be added.** I re-queried OpenF1 (`/v1/laps?session_key=10033&driver_number=81`). It returns only 33 laps for the race winner, and lap 1 has no start time. Laps 2–25 are missing at the source, not only in our cache, so a complete lap table cannot be built from OpenF1. Miami stays excluded.
- **The 2024 Polymarket events cannot be filled with real per-driver prices.** Each lists 8 drivers plus one "Other" contract; the other drivers were never listed. As a sensitivity check, I spread the "Other" price equally over the 10–14 unlisted drivers of each 2024 race and re-scored the 41 Polymarket pre-race races:
  - Polymarket log loss 1.307 [0.963, 1.768] vs 1.289 before; difference +0.017 [+0.003, +0.042]. It is slightly worse, because every 2024 winner was a listed driver.
  - Models − Polymarket: DF4 −0.126 [−0.522, +0.139]; ridge −0.049; RF −0.046; XGB +0.001; grid −0.011. All weak.
  - Calibration slope 1.12 [0.82, 1.76].
  - The conclusions of STEP 1 are unchanged.

**Deviations in the follow-up:** none. The 2026 "reference" figure is in-sample for δ and is shown only for context.
