# Round 7 protocol: benchmarks, lap-by-lap price dynamics, survival model of the lead, one model for all tracks

Written 2026-12-03, before any result of this round was computed. Before writing it I only inspected data shapes and code of earlier
rounds (round2 form rows, round3 XGB predictions, round4/5/6 market caches, inrace_v3 panels and history caches, `inrace_mc.py`) and timed
one Monte Carlo minute (≈0.7 s). No outcome, score or P&L of this round was looked at.

## Rules
- All outputs go to `review/round7/` only. `guard.py` (copy of round6) raises on any write outside this folder. Earlier caches/code are
  imported read-only. HW files are not touched. No new data are pulled. No orders. Screen not used.
- **No pretrained model is downloaded or used.** Every model of this round is fitted from scratch, locally, on our own cached data
  (OpenF1 race/qualifying data 2023–2026, Kalshi quotes 2025–2026). The summary lists each model and its training data.
- Chronological fitting: every fitted quantity for race *i* uses only races before *i* (or earlier seasons, where stated). Anything that is
  not chronological is flagged "not chronological" / "in-sample".
- CIs: 95% percentile race-block bootstrap (resample races with replacement), B = 10,000, seed 598. Paired differences are bootstrapped per race.
- Verdicts (as round5/6): strong = 95% CI excludes 0 and the sign holds without the most favourable race; medium = 95% CI excludes 0 only,
  or 90% CI excludes 0 with ≥ 2/3 of races of the same sign; weak = a direction, CI includes 0; none = otherwise.
- Kalshi taker fee φ(c) = 0.07·c·(1−c) per contract (P&L per $1 uses the unrounded fee). YES bought at the ask, NO at 1 − bid.

## Part A — pre-race benchmark table (T1 = qualifying end + 1 h, winner market)
Races: (i) the 82 rolling races (round2 indices 10–91, 2023 round 11 → 2026 Qatar), non-market models; (ii) the 46 Kalshi winner markets
2025+2026 (round5/6 set, T1 quotes from round6 `prerace.pkl`), all models. Driver set = round2 row (`ac`), slot = qualifying order.
Models (probabilities over the drivers of the race):
1. Uniform 1/n.
2. Grid-slot win rates: P(win | qualifying slot s) = (wins from slot s + 0.5)/(races + 0.5·20) over all earlier races (2023+), renormalised within the race (the analogue of a constant-λ Poisson).
3. One-parameter grid softmax: p ∝ exp(−β·log s), β by maximum winner likelihood over earlier races.
4. Elo from race results only (round2 weekends: classified positions; unclassified = behind all classified, tied among themselves):
   multi-player pairwise Elo, R_i += K/(n−1)·Σ_j (S_ij − E_ij), start 1500, new driver/team 1500. (4a) driver Elo, (4b) team Elo (each car
   carries its team's rating; same-team pairs skipped), (4c) driver + team (sum of the two rating deviations). Win probability p ∝ exp(c·R/400·ln 10).
   K ∈ {4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256} and c ∈ {0.25 … 5} chosen by winner log likelihood over earlier races only (rolling; the first targets
   use 2023 rounds 1–10). Ratings themselves are updated only with results of earlier races.
5. Plackett–Luce B0 (round2 rolling predictions). 6. DF4 (round2 rolling). 7. XGBoost (round3 `p1_preds` `XGB`, rolling, round3 config).
8. Kalshi additive de-vig at T1 (`pa`). 9. Kalshi proportional (mid / Σ mid). 10. Log pool softmax(.5 log DF4 + .5 log pa).
Metrics per race: top-1 hit (argmax = winner), top-3 hit (winner among the model's 3 highest), multiclass Brier Σ_i (p_i − y_i)²,
winner log loss −log max(p_w, 1e-4), probability on the winner. Mean with CI; paired differences vs DF4 (82 set) and vs Kalshi additive (46 set).
Expected answer (sanity): DF4/XGB close to the market and to simple grid benchmarks, not far better.

## Part B — lap-by-lap price dynamics (18 dry 2026 races with 1-minute Kalshi quotes; Austin stays locked)
Lap aggregation: price at lap n = quotes at the first panel minute whose completed-lap count (leader) equals n (lap 0 = first minute);
laps without such a minute are skipped. Lap fraction f = n / scheduled laps. Market probability = additive de-vig `pa`; also the raw mid.
Model prices: expanding C1now and v2 Monte Carlo from round6 `c1_expanding.pkl` (races 6–18, 13 races; second stage chronological, v2 first
stage single-LORO structural parameters, flagged) and, for all 18 races, LORO C1now / A3 (not chronological, flagged).
Current leader at lap n = first car to complete lap n (OpenF1 laps). Eventual winner = settled Kalshi winner.
(1) Curves vs lap fraction (20 bins): mean market price and mean model price for the eventual winner and for the current leader, with
race-bootstrap bands; plus the share of laps on which the current leader goes on to win.
(2) Calibration grid. Units: one observation per (race, driver, lap-fraction bucket), taken at the first lap of the bucket (decision on that
minute's quotes, fill at the next minute's ask). Lap buckets [0,.10), [.10,.25), [.25,.50), [.50,.75), [.75,.90), [.90,1]. Price buckets on
the mid: <.10, .10–.30, .30–.50, .50–.70, .70–.90, ≥.90. Per cell: n contracts, n races, mean mid, realised win rate, gap = win rate − mean mid,
P&L per $1 = mean over contracts of (y − a − φ(a))/(a + φ(a)) (asks outside [.01, .99] excluded from P&L), race-bootstrap CIs. Same grid
with buckets on the model price (expanding C1now, expanding v2; and LORO C1now/A3 on 18 races, flagged), P&L still at the market ask.
Selection/test: on the first 9 races (calendar order of the 18) choose the cell with the highest mean P&L per $1 among cells with ≥ 10
contracts and ≥ 5 races (also the top 3 cells); report its P&L on the last 9 races with CI. Multiple-comparison warning: 36 cells per grid;
I report how many cells have a CI excluding 0 against the ≈1.8 expected by chance, and a race-bootstrap max-|t| adjusted check.

## Part C — survival model of the lead
Lap table for every race with lap data (inrace_v3 history caches 2023–2025: 64 races; 2026 races via `panel.loadX`, Austin excluded):
per lap n: running order by lap-end time, leader, P2, gap leader–P2 (s, at the line), tyre ages, compounds used, owed stop (fewer than 2 dry
compounds used), pit in/out, track status at the leader's line crossing (inrace_mc `status_track`). Dry races only (wet share ≤ 5%) for fitting.
Event: the leader at lap n never leads again at any later lap ("permanent lead loss"); laps n = 1 … NL−1 are at risk. Then
P(leader at n wins) = Π_{k ≥ n} (1 − h_k). Check: leader at the last lap = classified winner (mismatches reported).
(1) Market-implied hazard on the leader's contract: level-implied average remaining hazard λ̄_mkt(n) = −log p_n / (NL − n); drift-implied
λ_mkt = mean Δ log p per lap over laps where the leader stays leader; constant and by lap-fraction bucket.
(2) Empirical hazard: (a) Kaplan–Meier/actuarial by laps remaining (groups 1,2,3,4,5,6–10,11–15,16–20,21–30,31–45,46+), pooled;
(b) the same stratified by gap to P2 (<1, 1–3, 3–8, ≥8 s, gap frozen); (c) discrete-time logistic hazard with covariates log(1+gap) (cap 60 s),
fraction of race remaining, laps remaining (log), tyre-age difference leader − P2 (cap ±30), leader owes a stop, P2 owes a stop, status
(SC, VSC, RED dummies); ridge 1 on standardised covariates. Fit for each 2026 target race on all dry 2023–2025 races plus dry 2026 races
before it. Projection rule (declared now): gap and tyre-age difference frozen, laps remaining updated, status = current for the next lap
then GREEN, an owed stop stays owed for the first ⌈rem/2⌉ projected laps then is cleared. Also a rolling evaluation on 2024–2025 (fit on all
earlier races) for calibration with more races.
(3) On the 18 races, per lap, for the current leader: market `pa` vs KM vs KM-gap vs logistic vs v2/C1 (expanding, 13 races; LORO A3, 18,
flagged) vs outcome: binary log loss and Brier (mean over laps within race, then over races), paired vs market with CI, calibration plot.
(4) λ̄_mkt vs λ̄_model by lap-fraction bucket (difference with CI). Tradable gap: buy leader YES when P_logit − ask − φ > .02, or leader NO when
(1 − P_logit) − (1 − bid) − φ > .02, first qualifying lap per race and side (fill next minute), $10 per bet, hold to settlement; also
one entry per lap bucket. P&L per race with CI. All in-sample warnings stated.

## Part D — one model for all tracks with track descriptors
Descriptors per circuit, from races at that circuit in earlier seasons only (year < target year), from the lap tables above:
overtaking difficulty OD = on-track passes per race (pairs that swap order between consecutive lap ends, both cars completing both laps,
neither pitting on either lap, lap ≥ 2, GREEN during the lap); green pit loss = median over green stops of in-lap + out-lap − 2 × the driver's
median green non-pit lap within ±5 laps; SC/VSC hazard = SC+VSC deployments per lap; tyre degradation = median within-stint slope of green
lap time on lap number (s/lap, fuel not removed), stints ≥ 8 clean laps; street flag (round5 list). Shrinkage to the global mean of earlier
seasons with weight k = 1 race: x_c = (n_c·mean_c + 1·global)/(n_c + 1); standardised by the earlier-season global mean/sd; no earlier season → 0.
Role map: telemetry analyst (degradation, pace), race strategist (pit loss, SC/VSC hazard), journalist (street flag, circuit facts,
passes counted from official timing), forecasting researcher (shrinkage/validation), simulation engine (uses them).
Pre-race (82 rolling races, PL top-3 likelihood, ridge 1, rolling): P0 = DF4 (no track info); P1 = DF4 + lg×OD + gap×OD (pooled +
track covariates); P1b = P1 + lg×street + lg×SC-hazard (sensitivity); P2 = fully separate: DF4 refitted only on earlier races at the same
circuit (needs ≥ 2, else falls back to P0; count reported). Winner log loss, paired vs P0 with CI, on 82 and on the subset with ≥ 2 earlier
same-circuit races; 46-race subset vs Kalshi.
In-race (18 races; structural parameters single-LORO as in round6, flagged): M0 = v2 as cached (no track info); M1 = pooled + track:
h_SC, h_VSC = (track events + k·global rate·laps)/(track laps + k·laps) with k = 1 race; pit_green = global + shrunk(track − global) of my
pit-loss measure; passing threshold PASS = 0.4 s × clip(OD_global/OD_track(shrunk), .5, 2); M2 = fully separate (k = 0; no history → global).
Score: minute log loss of the winner (mean per race), paired vs M0 and vs market with CI; also the 0.5/0.5 log pool with the market.
- Amendment (before final Part A numbers, after a first run showed the chosen Elo K at the grid edge 64 and ties in the uniform model counted as hits): K grid extended to 256 and c to 5; top-1/top-3 hits now use random tie-breaking (expected hit), which matters only for the uniform model.
- Amendment (Part B, after the first grid run, labelled exploratory): the one-entry-per-bucket grid leaves most cells above 10c with
  < 10 contracts. I add an "all laps" grid (every lap of every contract is an entry; same race-cluster bootstrap; cells need ≥ 30 entries
  and ≥ 5 races) with the same 9/9 select/test. The pre-declared first-lap grid stays primary.
- Amendment (Part D, before any Part D score): descriptors use dry races only (wet share ≤ 5%) with valid lap data (2023 Interlagos has
  no usable laps; Austin 2026 excluded as locked); pit loss needs ≥ 5 clean green stops in a race, degradation ≥ 10 stints.
