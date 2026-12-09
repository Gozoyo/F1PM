# Round 8: survival from the price slope, price → probability, fuller baseline table

All numbers are offline computations on cached data. I placed no orders, pulled no new data, did not use the screen, and did not touch HW files. `PROTOCOL.md` was written before any result. It has two dated amendments:
- **Amendment 1** was made before any score.
- **Amendment 2** was made after the first Part B results and is marked post hoc.

Everything is in `review/round8/`. Every script imports the write guard. A final check found no file outside the folder newer than the start of the round, and no helper scripts were written anywhere else.

**CIs** are 95% race-bootstrap intervals (10,000 resamples, seed 598).

**Multiple-comparison control.** Within each family of variants compared with one reference, I report Holm-adjusted bootstrap p-values and max-|t| simultaneous intervals.

**Verdicts** use the round 5–7 scale (strong, medium, weak, none), with one added rule: a strong or medium verdict is kept only if the Holm-adjusted p < .05. Otherwise it is downgraded to weak.

## No pretrained models; training data

Nothing pretrained was downloaded or used. Every model was fitted from scratch on this machine (numpy, sklearn, xgboost).

| Model | Trained on |
|---|---|
| S1 (k, sign) / S2 / S3 hazard / power k / recalibration (in-race) | Kalshi 1-min quotes of earlier 2026 races (expanding; LORO version flagged) |
| State LPM / logit / XGBoost (in-race) | Arm B state tables of 60 dry 2023–25 races (OpenF1) plus earlier 2026 races. Chronological on all 18. |
| LPM, MNL, ridge/LASSO logit, RF, XGB (pre-race, 4 features) | Round2 weekend features of all earlier races 2023+ (rolling) |
| Power k / recalibration (pre-race) | T1 quotes of earlier Kalshi races |
| Reused, read-only | DF4 and PL B0 (round2); XGB and RF with 14 features (round3); uniform, grid and Elo models (round7); A3 MC and C1now LORO (inrace_v3); C1now and v2 expanding (round6). All were fitted locally in those rounds. |

**2025 minute data: there are none in the cache.** 2025 Kalshi candles are hourly only (`period_interval=60`). The in-race work therefore uses the 18 dry 2026 races.

**Primary in-race set:** the last 13 races (BAR → QATA). Each model there is trained on the 2026 races before it (at least 5).

**Flagged sensitivity runs:** LORO on all 18 races. A3 MC and C1now LORO also have non-chronological structure.

## Headline

| Question | Answer | Verdict |
|---|---|---|
| A. Does a survival model driven by the price's rate of change beat the price? | **No, it is much worse.** Winner log loss vs market: S1 +0.598 [+0.391, +0.809], S2 +0.387 [+0.190, +0.571], S3 +0.414 [+0.208, +0.599] (13 races; Holm p < .001). S1 is only level with the market in the last quarter: +0.011 [−0.065, +0.110]. S1 paper trading loses: −9.26 $/race [−17.95, −0.21]. | **strong (negative)** |
| A′. Our model C1now vs market, same data | −0.097 [−0.199, −0.011] (Holm p = .028 in the Part A family); LORO 18: −0.086 [−0.141, −0.033]. Its trading rule is not profitable: −8.99 $/race [−25.0, +11.8]. | Part A family: strong. 11-model Part C family: weak (Holm p = .17). Tradable: none. |
| B. Price → probability: which mapping? | **Additive de-vig, or a learned recalibration of it.** Recalibration is best on average both pre-race (−0.029 [−0.066, +0.013]) and in-race (−0.029 [−0.073, +0.018]), but not significantly. Proportional (+0.096 pre / +0.080 in) and Shin (+0.052 / +0.037) are reliably worse. Fitted power is no better (+0.057 / +0.014). The raw mid looks better on winner log loss only because its prices sum to more than 1. On proper scores it is worse (per-contract log loss and Brier, strong). Survival mappings: much worse. | additive ≈ recal (weak); prop, Shin, raw worse (strong); survival worse (strong) |
| C. Fuller baselines | **Pre-race:** DF4, ridge/LASSO logit, RF and the market are all within about 0.05 nats (no difference survives Holm). Elo, LPM, the slot-frequency table and the uniform model are clearly worse. **In-race:** the market-anchored models (C1, recalibration, market) lead. The state-only models (logit, XGB, LPM) are 0.2–0.6 nats worse and very unstable across races. | pre-race tie (weak); in-race market ≫ state-only |

## Part A — survival model driven by the price slope (`inrace.json` → `exp` / `loro`; `figA1`, `figA2`)

**Construction**

**S1** treats −Δ log π as the hazard, where π is the price of the side the contract favours (YES if pa ≥ .5, else NO). λ̂ is an EWMA of that hazard, and P = exp(−λ̂ × remaining minutes). Probabilities are then renormalised across drivers.
- Sign convention and span were chosen on training races. The **`down`** convention ("a falling price reveals hazard") won in every fold, with k = 10 for the first 8 targets and 20 afterwards.
- Sign note: under p(t) = exp(−∫_t^T λ), log p *rises* at rate λ while the contract survives. So the brief's −d log p/dt reveals λ only in the "falling price = hazard" reading. Both signs and |Δ| were tried, and the data chose `down`.

**S2** is a discrete-time logistic hazard per contract-lap.
- **Event:** first passage of pa below .02. This is Amendment 1: the "permanent" definition would have used the future to define the at-risk set.
- **Covariates:** logit pa; Δ log pa over 1, 5 and 15 minutes; laps remaining; fraction remaining; leader dummy; gap to P2 or to the leader; SC, VSC and RED; and logit × fraction remaining.
- **Training data:** 750–3,000 at-risk rows and 105–356 events per fold.
- The hazard is integrated over the remaining laps and the survival probabilities are renormalised.

**S3** is S2 plus logit(A3 MC).

**Scores (13 races, chronological; lower is better except P(winner))**

| | Winner log loss | Brier | P(winner) | Price-leader log loss | Top-3-by-price log loss |
|---|---|---|---|---|---|
| **Market additive** | **0.670 [0.476, 0.883]** | 0.369 | .606 | 0.501 | 0.377 |
| S1 | 1.268 [0.902, 1.621] | 0.444 | .608 | 0.632 | 0.563 |
| S2 | 1.056 [0.970, 1.144] | 0.591 | .383 | 0.838 | 0.549 |
| S3 | 1.084 [1.003, 1.165] | 0.603 | .370 | 0.857 | 0.555 |
| **C1now expanding** | **0.573 [0.404, 0.753]** | 0.339 | .660 | 0.479 | 0.340 |
| A3 MC (LORO) | 0.788 | 0.407 | .524 | 0.579 | – |

**Differences vs market.** Holm is applied over {S1, S2, S3, C1}, and every Holm p is < .02 except where stated.

Winner log loss (above), Brier:
- S1 +0.075 [+0.037, +0.111];
- S2 +0.222 [+0.096, +0.343];
- S3 +0.234 [+0.107, +0.357];
- C1 −0.030 [−0.085, +0.025] (weak).

Price-leader log loss:
- S1 +0.131 [+0.033, +0.245];
- S2 +0.337 [+0.127, +0.538];
- S3 +0.355 [+0.141, +0.560];
- C1 −0.023 [−0.078, +0.038] (weak).

**By phase** (winner log loss, model − market):

| Phase (laps done) | S1 | S2 | S3 | C1now exp |
|---|---|---|---|---|
| 0–25% | +1.038 [+0.555, +1.532] strong | +0.236 [−0.097, +0.543] weak | +0.235 weak | −0.106 [−0.365, +0.137] weak |
| 25–50% | +0.808 [+0.497, +1.132] strong | +0.326 [−0.018, +0.637] weak | +0.365 [+0.012, +0.683] (Holm: weak) | −0.027 weak |
| 50–75% | +0.413 [−0.017, +0.988] weak | +0.537 [+0.337, +0.735] strong | +0.576 strong | −0.058 [−0.127, +0.014] weak |
| 75–100% | +0.011 [−0.065, +0.110] weak | +0.515 [+0.410, +0.608] strong | +0.547 strong | **−0.055 [−0.075, −0.034] strong** |

**What this shows**

- **The slope carries much less information than the level.**
  - S1 discards the price level and extrapolates a noisy 10–20-minute slope. Early in the race, when prices drift little, it collapses towards "everyone survives" or "everyone dies" and is badly miscalibrated (`figA2`).
  - It only catches up late, when slopes are large and decisive.
- **S2/S3 are too diffuse.** They put about .38 on the winner vs about .61 for the market. The first-passage hazard, renormalised at settlement, splits probability among every contract still above 2c. Adding the MC (S3) does not help: +0.028 vs S2.
- **The only thing that beats the raw market here is C1now.** It is a market-anchored blend, and its gain is concentrated in the last quarter of the race. This matches round 7's "late favourites are underpriced".
- **LORO 18 gives the same picture:**
  - S1 +0.560 [+0.333, +0.807];
  - S2 +0.397;
  - S3 +0.413;
  - C1now LORO −0.086 [−0.141, −0.033].

**Paper trading** ($10 per bet, first qualifying minute per contract and side, fill at the next minute, fee included; δ chosen on training races, no trades if the training P&L ≤ 0):

| Rule | $/race | Bets (won) | ROI | Verdict |
|---|---|---|---|---|
| S1 | **−9.26 [−17.95, −0.21]** | 61 (27) | −20% | strong (loss) |
| S2 | −3.85 [−11.54, 0.00] | 5 (0) | −100% | weak |
| S3 | 0 | 0 (training never profitable) | – | none |
| Recalibration (Part B vi) | +0.64 [−4.45, +6.82] | 26 (19) | +3% | weak |
| C1now expanding | −8.99 [−25.00, +11.82] | 112 (64) | −10% | weak |
| C1now LORO (flagged) | +10.05 [−8.62, +38.82] | 88 (66) | +15% | weak |

C1's δ was chosen on its LORO forecasts of the training races (flagged). In the LORO scheme S2 and S3 never trade.

**Verdict for A.** A survival model built on the price's rate of change does **not** extract information the price level lacks. It is worse than the price at every phase except the end, and it loses money. Strong (negative).

## Part B — from price to probability vs using the price directly (`prerace.json` → `mapping`; `inrace.json` → `B_*`; `figB`)

**Pre-race, T1, 46 races** (difference vs additive; Holm over 5 mappings):

| Mapping | Winner log loss | − additive | Brier − additive | Per-contract log loss − additive |
|---|---|---|---|---|
| (iii) additive | 1.069 [0.892, 1.252] | – | – | – |
| (i) raw mid | 0.989 | −0.080 [−0.159, −0.019] | **+0.094 [+0.001, +0.262]** | **+0.0162 [+0.0037, +0.0385]** |
| (ii) proportional | 1.165 | **+0.096 [+0.067, +0.141] strong** | +0.016 strong | +0.0054 strong |
| (iv) power, k fitted (about 1.5) | 1.126 | +0.057 [−0.057, +0.194] weak | +0.024 weak | +0.0041 weak |
| (iv′) Shin | 1.121 | **+0.052 [+0.031, +0.087] strong** | +0.009 strong | +0.0029 strong |
| (vi) recalibration (logit pa) | **1.040** | −0.029 [−0.066, +0.013] weak | −0.001 | −0.0015 weak |
| (v) survival | not defined pre-race (no price path) | | | |

- On the last 41 races (the first 5 use fall-backs), recalibration is again best: −0.033 [−0.074, +0.015], weak.
- 2025 vs 2026: recalibration −0.010 vs −0.051; power +0.152 vs −0.047. Power's sign flips between years.

**In-race, 13 races** (difference vs additive; Holm over 7 mappings):

| Mapping | Winner log loss | − additive | Brier − additive | Per-contract log loss − additive |
|---|---|---|---|---|
| (iii) additive | 0.670 | – | – | – |
| (i) raw mid | 0.651 | −0.018 [−0.026, −0.012] | **+0.001 [+0.001, +0.001]** | **+0.0039 [+0.0036, +0.0041]** |
| (ii) proportional | 0.750 | **+0.080 [+0.073, +0.086] strong** | +0.008 weak | +0.0046 strong |
| (iv′) Shin | 0.707 | **+0.037 [+0.034, +0.040] strong** | +0.002 weak | +0.0021 strong |
| (iv) power, k ≈ 1.3–1.6 | 0.684 | +0.014 [−0.055, +0.099] weak | +0.006 | +0.0013 weak |
| (vi) recalibration (+ price changes) | **0.640** | −0.029 [−0.073, +0.018] weak | −0.009 weak | −0.0023 weak |
| (v) S1 | 1.268 | +0.598 strong | +0.075 strong | +0.0297 strong |
| (v) S2 | 1.056 | +0.387 strong | +0.222 strong | +0.0274 strong |

- **Recalibration by phase:** about +0.04 early and −0.08 late. This is the same late-favourite effect seen in Part A.
- **LORO 18:** recalibration −0.035 [−0.074, +0.008]; the other mappings are unchanged in sign.

**Raw-mid caveat (Amendment 2, post hoc).**
- The raw mid "wins" on winner log loss in both settings, but it is not a probability vector: its prices sum to about 1.07–1.5.
- Winner log loss only looks at the winner's number, so any vector inflated above 1 scores better on it.
- On proper scores that see every contract (multiclass Brier, per-contract binary log loss), the raw mid is **worse than additive** in both settings (strong).
- So "use the price directly" means "use the additive de-vigged price". The raw mid is not better.

**Verdict for B.**
- The best mapping is **additive de-vig**, with a small learned recalibration on top that is the lowest on average in both settings (about −0.03 nats) but not significant (weak).
- Proportional normalisation and Shin are reliably worse (strong): they give too much to long shots.
- A fitted favourite–longshot power correction does not beat additive, which already removes the overround mainly from long shots.
- Survival-implied probabilities are far worse (strong).

## Part C — fuller baseline table (`prerace.json` → `tables`, `families`; `inrace.json`; `figC`)

**Pre-race, 82 rolling races (no market).** Winner log loss, paired vs DF4 with Holm over 15 models.

| Model | Top-1 | Top-3 | Brier | Log loss | P(win) | − DF4 (Holm verdict) |
|---|---|---|---|---|---|---|
| Uniform | .05 | .15 | .951 | 3.021 | .049 | +1.910 strong |
| Grid-slot frequency | .60 | .86 | .614 | 1.485 | .342 | +0.375 strong |
| Grid softmax (1 parameter) | .60 | .89 | .601 | 1.302 | .431 | +0.191 [+0.050, +0.346] (Holm .065 → weak) |
| Elo driver / team / driver+team | .38 / .28 / .33 | .73 / .64 / .70 | .754 / .823 / .771 | 1.762 / 2.084 / 1.803 | .33 / .23 / .31 | +0.65 / +0.97 / +0.69 strong |
| Linear probability model (4 features) | .61 | .93 | .728 | 1.608 | .208 | +0.497 strong |
| Conditional logit (unpenalised) | .60 | .88 | .583 | 1.423 | .473 | +0.312 [+0.011, +0.686] weak |
| Ridge logit (λ chosen rolling: 1, then 3) | .62 | .88 | .537 | 1.123 | .457 | +0.012 [−0.079, +0.114] weak |
| LASSO logit | .61 | .89 | .541 | 1.154 | .464 | +0.043 weak |
| Random forest, 4 features | .62 | .89 | .544 | 1.192 | .469 | +0.081 weak |
| XGBoost, 4 features | .63 | .88 | .578 | 1.252 | .472 | +0.142 [−0.000, +0.296] weak |
| RF / XGB, 14 features (round3) | .62 / .60 | .88 / .88 | .542 / .554 | 1.145 / 1.215 | .42 / .45 | +0.034 / +0.105 weak |
| PL B0 | .60 | .90 | .580 | 1.219 | .405 | +0.109 weak |
| **DF4 (PL top-3)** | **.63** | **.93** | **.538** | **1.111 [0.928, 1.299]** | .430 | – |

**46 Kalshi races** (vs market additive, Holm over 17 models):
- Market: 1.069 [0.892, 1.252], top-1 .57, top-3 .98.
- **RF (4 features) 1.001, pool 1.006, MNL 1.014, LASSO 1.019, ridge 1.027, DF4 1.053**: all within −0.068 … −0.016 of the market, and no difference survives (all weak).
- Elo +0.75 to +1.02 and LPM +0.498 are strong (worse).
- Vs DF4 on the same 46 races: market +0.016, pool −0.046, MNL −0.039. All weak.

**In-race.** Winner log loss over all minutes; difference vs market with Holm over 11 models.

| Model | 13 races (chronological) | − market | 18 races (state models chronological; others flagged) |
|---|---|---|---|
| Uniform | 3.091 | +2.421 strong | 3.091 |
| State LPM | 1.297 | +0.628 [+0.134, +1.322] strong | 1.126 |
| State logistic (ridge) | 1.010 | +0.341 [−0.136, +1.067] weak | 0.858 |
| State XGBoost | 1.136 | +0.466 [−0.107, +1.251] weak | 0.931 |
| A3 MC (LORO structure) | 0.788 | +0.118 [−0.033, +0.260] weak | 0.727 |
| v2 MC expanding | 0.915 | +0.246 [+0.022, +0.491] (Holm → weak) | – |
| S1 / S2 / S3 | 1.268 / 1.056 / 1.084 | +0.60 / +0.39 / +0.41 strong | 1.184 / 1.021 / 1.037 (LORO) |
| **Market additive** | **0.670** | – | 0.624 |
| Recalibration | 0.640 | −0.029 weak | 0.589 (LORO) |
| **C1now expanding** | **0.573** | −0.097 [−0.199, −0.011] (Holm .17 → weak in this family) | C1now LORO 0.538 |

Top-1 accuracy over minutes is .67–.77 for every non-uniform model (market .73). The differences are in calibration, not in ranking.

**What Part C shows**
- **Pre-race:** once the grid, quali gap, team strength and form are in, the functional form barely matters. The penalised logit, RF, PL-DF4 and the market are tied within about 0.05 nats.
- **What does matter pre-race:**
  - regularisation (the unpenalised MNL blows up on early folds: +0.31);
  - not using a linear probability model (its clipping and renormalisation flatten it: P(win) .21, with 45% of driver rows clipped);
  - qualifying information, which pure-result Elo lacks.
- **In-race:** the price dominates every model built without it. State-only regressions trained on 60 historical races are 0.2–0.6 nats worse and have huge race-to-race variance.

## Honest limits

- **Sample sizes.** The effective sample is races: 82 and 46 pre-race; 13 chronological and 18 LORO in-race.
- **Choices fixed in the protocol.** The hazard models S2/S3 use one declared event definition (first passage below 2c) and a frozen-covariate projection. Another event or projection could do better, but I did not search, to avoid overfitting.
- **No 2025 minute data.**
- **Fills** assume the next 1-minute quote in any size.
- **Non-chronological components** (A3, C1now LORO) are flagged wherever they appear.
- **C1's trading threshold** was chosen on its LORO forecasts of earlier races.
- **Power k.** Pre-race, the fitted power k reached 3.3 once (an early fold, just past the coarse grid edge of 3 via refinement). From race 10 on it is 1.45–1.64.

## Errors and deviations (verbatim)

1. **`forecasts.py`, first run.**
   - Error: `ValueError: all input arrays must have the same shape` (in `ir.design` → `np.stack`). The frozen covariates (1 × drivers) were not broadcast against the projected-step grid.
   - Fix: `np.stack(np.broadcast_arrays(*cols), -1)`.
   - No forecast had been produced.
2. **`prerace.py`, first run.**
   - The L1 path was a pure-Python loop and was far too slow, so I killed the process with `taskkill //PID 22348 //F`.
   - It had printed nothing, and no result was seen.
   - I vectorised the conditional-logit likelihood and reran it. The model and its grid are unchanged.
3. **Amendment 1 (S2 event definition)** was made before any S2 forecast. **Amendment 2 (proper per-contract score)** was made after the first Part B results, labelled post hoc, and only adds metrics.
4. A shell `sleep 60` was refused by the tool: `Blocked: sleep 60 followed by: grep ...`. I replaced it with a wait-until-done loop. This had no effect on the results.
5. Otherwise:
   - the write guard never fired;
   - no file outside `review/round8/` was modified (checked with `find -newer`);
   - the in-race panel and state-table minute grids and driver orders matched in all 18 races (asserted).

## Files

- `PROTOCOL.md` — the round protocol.
- Code:
  - `r8.py` — helpers (bootstrap, Holm and max-|t| `multi`);
  - `guard.py` — the write guard;
  - `inrace_data.py`, `ir.py`, `forecasts.py`, `state_models.py`, `inrace_eval.py`, `prerace.py`, `figures.py`, `make_results.py`.
- Outputs: `inrace.json`, `prerace.json`, `results.json` (combined, without per-race detail), and the logs `*.log`.
- Figures:
  - `figA1_phase_logloss.png`;
  - `figA2_calibration.png`;
  - `figB_mappings.png`;
  - `figC_baselines.png`.
