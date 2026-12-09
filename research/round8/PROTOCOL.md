# Round 8 protocol: survival from the price slope, price → probability mappings, fuller baseline table

Written 2026-12-03, before any result of this round was computed. Before writing it I only inspected data shapes and the code of earlier
rounds (round2 `preds.pkl`, round3 `p1_preds.pkl`, round6 `prerace.pkl` / `c1_expanding.pkl`, round7 caches, inrace_v3 minute panels,
arm A/C predictions, arm B state tables). No outcome, score or P&L of this round was looked at.

## Rules
- All outputs go to `review/round8/` only. `guard.py` (copy of round7) raises on any write outside this folder; every script imports it.
  No helper scripts in /tmp or anywhere else. HW files are not touched. No new data are pulled. No orders. Screen not used.
- **No pretrained model is downloaded or used.** Every model is fitted from scratch on this machine on cached OpenF1 2023–26 data and
  cached Kalshi 2025–26 quotes (sklearn / xgboost / numpy, all fitted here). Earlier-round predictions that are reused (DF4, PL B0, round3
  XGB/RF, Elo/grid benchmarks of round7, A3 MC, C1now) were themselves fitted locally from scratch in those rounds and are read-only here.
- **2025 minute data:** the cache holds only hourly Kalshi candles for 2025 (`round4/pole/cache/k25`, `period_interval=60`); 1-minute candles
  exist only for 2026 races (and the Monza 2026 pull). So all in-race work uses the 18 dry 2026 races (Austin stays locked).
- Chronological fitting. Pre-race: a fitted quantity for race *i* uses races before *i* only. In-race: calendar order of the 18 races
  (AUS, CHI, JAP, MIA, MON, BAR, AUT, BRI, BEL, HUN, DUT, ITA, SPA, AZE, SIN, MEX, LASV, QATA). Anything fitted on market data of 2026 races is
  trained on the 2026 races before the target; the **primary in-race evaluation set is the last 13 races (BAR → QATA)**, each with ≥ 5
  training races (the same 13 as round6's expanding C1now). State-only models (no market input) are trained on dry 2023–25 races plus
  2026 races before the target, so they are chronological on all 18. A leave-one-race-out (LORO) version on all 18 is reported for
  sensitivity and flagged **not chronological**. A3 MC structural parameters and C1now (LORO) are not chronological (flagged as in round7).
- CIs: 95% percentile race-block bootstrap, B = 10,000, seed 598; paired differences bootstrapped per race (per-race mean first).
- Multiple comparisons: within each family of variants compared with one reference I report (a) Holm-adjusted two-sided bootstrap
  p-values (p = 2·min(share of resampled mean differences ≤ 0, share ≥ 0)) and (b) max-|t| simultaneous 95% intervals from the same
  resamples. Verdicts (round5–7 scale): strong = CI excludes 0 and the sign holds without the most favourable race; medium = 95% CI
  excludes 0 only, or 90% CI excludes 0 with ≥ 2/3 of races of the same sign; weak = a direction, CI includes 0; none otherwise.
  **Added rule for families:** strong/medium is kept only if the Holm-adjusted p < .05; otherwise it is downgraded to weak (both shown).
- Kalshi taker fee φ(c) = 0.07·c·(1−c) per contract. YES bought at the ask, NO at 1 − bid; decision on minute t quotes, fill at minute t+1.
- Probabilities are clipped to ≥ 1e-4 before logs; winner log loss = −log max(p_w, 1e-4).

## Data per minute (in-race)
`inrace_v3/cache/panel_<race>.pkl`: minute grid G, bid/ask/mid, additive de-vig `pa`, leader lap, status, winner. State features: arm B
table `inrace_v3/arms/B/cache/tab_<id>.pkl` (same minute grid, checked), 2023–25 dry history tables for training state models.
Model prices: A3 MC (arm A, LORO structure), C1now (arm C, LORO), C1now / v2 expanding (round6, 13 races). Remaining time: laps remaining
`rem` from the state table; remaining minutes R = rem × m, where m = elapsed minutes since lights-out / laps done (laps done ≥ 2), else 1.6.

## Part A — survival model driven by the rate of change of the price
Forecast every contract (22 drivers) at every minute; renormalise across drivers.
- **S1 constant-hazard extrapolation.** For contract j at minute t use the side it favours: YES with price π = pa_j if pa_j ≥ .5, else NO with
  π = 1 − pa_j ("symmetric treatment"). Δ_t = log π_t − log π_{t−1}. λ̂ = EWMA (span k minutes, over the last 3k minutes) of a signed
  per-minute rate, with the sign convention a hyper-parameter: `down` λ̂ = max(0, −EWMA Δ) (a falling price reveals hazard, as in the
  brief); `up` λ̂ = max(0, +EWMA Δ) (the sign implied by π(t) = exp(−∫_t^T λ): conditional on survival log π rises at rate λ);
  `abs` λ̂ = EWMA |Δ| (volatility as hazard). Floor λ̂ ≥ 1e-4 per minute. P(side wins) = exp(−λ̂·R). P(YES) = that, or 1 − that for the NO side;
  then normalised across drivers. k ∈ {3, 5, 10, 20} × sign ∈ {down, up, abs}: chosen on the training races by winner log loss (12 combos).
- **S2 discrete-time hazard regression.** Unit = (race, driver, lap n), n = 0 … NL−1, at the first minute of lap n. Event "contract goes
  to 0": τ_j = first lap from which pa_j < .02 at every later sampled lap; a loser never below .02 dies at settlement (lap NL); the winner
  never dies. At-risk rows: n ≤ τ_j, event = (n = τ_j). Logistic hazard (L2, C = 1, standardised) on: logit pa, Δ log pa over 1, 5 and
  15 minutes, log(1 + laps remaining), fraction remaining, leader dummy, log(1 + gap to P2) for the leader, log(1 + gap to leader) for
  others (gaps from the state table, cap 60 s), SC / VSC / RED dummies, logit pa × fraction remaining. Fitted on the 2026 races before the
  target. Forecast at minute t: covariates frozen except laps remaining / fraction, which step down; status = current for the first
  projected lap then GREEN; S_j = Π_{n = lap_t}^{NL−1} (1 − h_j(n)); P(win)_j = S_j / Σ S.
- **S3** = S2 + logit(A3 MC probability) and its interaction with fraction remaining (A3: LORO structural parameters, flagged).
- References: market additive `pa`; C1now expanding (13 races, primary); C1now LORO and A3 (18, flagged).
- Metrics: winner log loss over all minutes (mean over minutes within a race, then over races), by race phase (fraction of laps:
  [0, .25), [.25, .5), [.5, .75), [.75, 1]), multiclass Brier Σ_i (p_i − y_i)², probability on the winner; binary log loss / Brier for the
  price leader (highest mid) and for the top-3 contracts by mid; calibration curves (pooled contract-minutes, 10 probability bins).
  Paired vs market with CI; family {S1, S2, S3, C1} vs market with Holm and max-|t|.
- Paper trading: buy YES if P − ask − φ(ask) > δ, buy NO if (1 − P) − (1 − bid) − φ(1 − bid) > δ (asks/NO-prices in [.01, .99]); first
  qualifying minute per (race, driver, side); fill at minute t+1; $10 per bet, hold to settlement. δ ∈ {.02, .05, .10, .15, .20, .30} chosen
  on training races by total training P&L; if the best training P&L ≤ 0, no trades. P&L per race with CI. Same rule for S1, S2, S3, C1,
  and the Part B recalibration.

## Part B — from price to probability vs using the price directly
Mappings: (i) raw mid as probability (no normalisation); (ii) proportional mid/Σmid; (iii) additive de-vig (reference); (iv) power
p_i ∝ mid_i^k with k fitted by maximum winner likelihood on earlier races; (iv′) Shin (z solved per race/minute so that Σp = 1, no fit);
(v) survival-implied (S1, S2 of Part A; in-race only — there is no price path pre-race); (vi) learned recalibration: per-contract
logistic regression of the outcome on logit(pa) (+ in-race: Δ logit pa over 1, 5, 15 min and logit pa × fraction remaining), fitted on
earlier races, then renormalised. Missing mids → .0005 (panel convention).
- Pre-race: T1 (qualifying end + 1 h), 46 Kalshi races (round6 `prerace.pkl`). Fitted mappings (iv, vi) need ≥ 5 earlier market races;
  for the first 5 races they fall back to k = 1 (proportional) / additive (declared). Sensitivity: last 41 races only. Pre-race price-change
  features are not available for 2025 (hourly candles start about 24 h before lights-out, about when T1 is), so (vi) pre-race uses logit pa only.
- In-race: 13 primary races (chronological), 18 LORO flagged. Metrics as Part A (log loss, by phase, Brier, P(winner)).
- Family: all mappings vs additive, Holm + max-|t|; "best" = lowest mean log loss, with its paired difference vs every other mapping.

## Part C — fuller baseline table
Pre-race (T1; 82 rolling races = round2 indices 10–91, and the 46 Kalshi races). Training for race i = all round2 races before i (2023+).
Features for the new regressions = the PL feature set: log grid `lg`, qualifying gap `gap`, team strength `cons`, form `DF4` (round2 features).
1 uniform; 2 grid-slot frequency; 3 one-parameter grid softmax; 4 Elo (driver; team and driver+team also shown) — 1–4 reused from the round7
cache (same folds); 5 linear probability model: OLS of the win indicator on the 4 features, predictions clipped to ≥ 1e-4, renormalised;
6 conditional (multinomial) logit: softmax of a linear index, winner likelihood only (no top-3 PL truncation), ridge 1e-6; 7 ridge logit
and 8 LASSO logit: same likelihood, L2 / L1 penalty on standardised features, λ ∈ {.1, .3, 1, 3, 10, 30} chosen for race i by the rolling
log loss over races 10 … i−1 (needs ≥ 5, else λ = 1); 9 random forest (sklearn, 500 trees, max_depth 5, min_samples_leaf 5, seed 598)
and 10 XGBoost (binary logistic, max_depth 2, 100 rounds, eta .1, min_child_weight 1, seed 598) on driver rows with the 4 features,
renormalised within the race; also round3's 14-feature rolling XGB and RF as reference rows; 11 PL B0 and DF4 (round2); 12 market additive;
13 log pool 0.5 DF4 + 0.5 market.
In-race (18 races; primary comparison on 13): uniform over drivers; linear probability model and logistic regression (L2, C = 1,
standardised) on the arm B logit design (state only, no market), XGBoost (binary, max_depth 3, 300 rounds, eta .05, subsample .8,
seed 598) on the arm B gbm design — all trained on dry 2023–25 + earlier 2026 races (chronological on 18), renormalised per minute;
A3 MC (LORO); C1now (expanding 13; LORO 18); market additive; survival S1/S2/S3.
Metrics: top-1 accuracy (random tie-break), top-3 hit, Brier, winner log loss, mean probability on the winner (in-race: means over minutes
within race). Paired vs DF4 (82) / market (46, in-race) with CI and Holm across the models of each table.

## Amendments
- Amendment 1 (2026-12-03, while coding S2, before any forecast or score was computed): the "permanent" death time τ_j (pa below .02 at
  every later lap) makes the at-risk set depend on the future: the only at-risk rows priced below .02 would be contracts that later
  recover, so the fitted hazard at low prices would be biased low. I replace it with the **first-passage** event: a contract is at risk at
  lap n if pa ≥ .02 at every sampled lap before n (observable at that time); event = first sampled lap with pa < .02. Contracts already below
  .02 at forecast time still receive the fitted hazard (extrapolated; monotone in logit pa). Settlement is handled by the renormalisation
  P_j = S_j / Σ S. If no projected lap remains (after the flag) one step with 1 lap remaining is used.
- Amendment 2 (2026-12-03, AFTER the first Part B results were seen; flagged as post hoc): the raw mid is not a normalised distribution
  (Σ mid ≈ 1.07–1.5), so winner log loss alone rewards it for its overround. I add a proper per-contract score that is valid for
  unnormalised vectors: mean binary log loss over all contracts `bll` = mean_j −[y_j log p_j + (1 − y_j) log(1 − p_j)] (clipped 1e-4), and I
  report the multiclass Brier next to winner log loss for every mapping. Nothing else changes.
