# Round 9 protocol: new out-of-sample minute data, benchmarks with calibration, lap × price grid OOS, survival-corrected market

Written 2026-12-03, before any result of this round was computed. Before writing it I only (a) read the code, summaries and cache
*structures* of rounds 2–8, and (b) sent three availability probes: one Kalshi 1-minute historical candle request for one 2025 contract
(HTTP 200, non-empty), one Kalshi historical trades request (HTTP 200), and one Polymarket gamma search (2024–2025 "Grand Prix Winner"
events exist). I did not look at any outcome, score or P&L of this round's data.

## Rules
- All outputs go to `review/round9/` only. `guard.py` (copy of round8) raises on any write outside this folder; every script imports it
  (through `r9.py`). HW files and earlier rounds are read-only. No orders, no trading-API authentication, no account actions; only public
  unauthenticated GET market-data endpoints, with ≥ 0.25 s between requests. Screen not used. No SSH/GPU server.
- **No pretrained model is downloaded or used.** Every model is fitted from scratch on this machine (numpy / sklearn / xgboost); earlier
  rounds' predictions reused here were themselves fitted locally and are read-only.
- Raw JSON of every request is cached under `round9/data/` with a fetch log (URL, UTC time, status, sha256).
- CIs: 95% race-block bootstrap, B = 10,000, seed 598, per-race means first (round 8 helpers). Verdict scale identical to round 8:
  strong = CI excludes 0 and the sign holds without the most favourable race; medium = 95% CI excludes 0 only, or 90% CI excludes 0 with
  ≥ 2/3 of races of the same sign; weak = a direction, CI includes 0; none otherwise. Within a family compared with one reference:
  Holm-adjusted bootstrap p-values; strong/medium kept only if Holm p < .05, otherwise downgraded to weak (both shown).
- Kalshi taker fee φ(c) = 0.07·c·(1−c). YES bought at the ask, NO at 1 − bid; decision on minute t, fill at minute t+1 quotes; $10 per bet
  (or $1 for "per $1" grid P&L), held to settlement.
- Probabilities clipped to [1e-4, 1 − 1e-4] before logs.

## STEP 0 — data
(a) **Kalshi 2025 race-winner markets** (tickers from `round4/pole/cache/k25_mapping.json`): 1-minute candles from the public historical
endpoint `/trade-api/v2/historical/markets/{ticker}/candlesticks?period_interval=1` over [lights-out − 30 min, lights-out + 2.5 h]
(lights-out T0 from the round 7 OpenF1 lap tables). The series endpoint is tried as well and the result recorded. Trades are only a fallback
if candles fail. Minute quotes = yes_bid / yes_ask close of the last candle with end ≤ minute, carried forward, empty books (bid ≤ 0 and
ask ≥ .99) treated as missing (the 2026 panel convention); mid = (bid+ask)/2; missing mid → .0005; additive de-vig `pa` exactly as
`inrace_v3/core/panel.add_devig`. Settlement winner = the Kalshi `result == yes` market (cross-checked with the round 2 classified winner).
(b) **Polymarket** F1 race-winner events 2024–2026 (gamma `events` / `public-search`), per-driver YES token `prices-history` at
fidelity = 1 over the same race window and around T1 (qualifying end + 1 h, from round6 `prerace.pkl` where available; otherwise
the round 2 weekend table). Polymarket has no historical bid/ask here, so it is used **for probability scoring only, never for P&L**.
Price = the returned `p`; additive de-vig across the event's driver contracts with the same function ("Other/field" contracts kept
in the de-vig but never scored as a driver).
- Lap alignment: from the round 7 OpenF1 lap tables (`round7/cache/laps.pkl`, 2023–2026), laps done at minute t = number of laps whose
  leader lap-end time ≤ t (as in the 2026 panels); frac = laps done / NL; leader, P2 gap, tyre ages, owed stops, status from that lap row.
  OpenF1 is fetched only if a race is missing.
- **Out-of-sample (OOS) in-race sets, declared now:**
  - **K25-dry (primary)**: 2025 races with Kalshi 1-minute data covering ≥ 80% of race minutes for the top-6 pre-race contracts, and
    wet share ≤ .05 (round 7 rule).
  - K25-all: same with wet races (sensitivity).
  - PM-new: Polymarket races with minute data that are not among round 7's 18 races (2024 races; any 2026 race not in the 18), probability
    scoring only (secondary).
  - Any 2026 race after round 7's set with Kalshi minute data (none expected: the next race is after today).
- If neither source yields minute data, this is stated and Steps 2–3 OOS parts are reported as not testable.

## STEP 1 — benchmarks (should be close to market, not far better)
**Pre-race** (T1 = quali end + 1 h; the 46 Kalshi races of round 8, predictions read from `round8/cache/prerace_preds.pkl`):
models DF4, ridge logit, RF (4 features), XGB (4 features), grid softmax, pool (.5 DF4 + .5 Kalshi, log-linear), Kalshi additive.
- Winner log loss, Brier, model − Kalshi with race-bootstrap CI, Holm over the 6 models.
- Reliability curves: pooled driver-race rows, bins [0, .02, .05, .10, .20, .30, .50, .70, 1] with counts, mean predicted, observed rate
  and a Wilson 95% interval. Calibration intercept/slope: logistic regression of the win indicator on logit(p) (pooled rows), race-
  bootstrap CI (slope 1 / intercept 0 = calibrated; slope < 1 = over-confident).
- Polymarket: on races where a Polymarket T1 price exists, Polymarket additive as a second market benchmark (log loss vs Kalshi on common
  races; agreement: mean |pK − pP| over drivers, correlation of logits for drivers with p ≥ .01, top-1 agreement), and every model −
  Polymarket.
- **"Within ~0.05 nats" decision:** *within (shown)* if the 90% CI of model − market lies inside [−0.05, +0.05]; *within on average* if
  only the point estimate does; *outside* otherwise (and the side is stated).
**In-race on new races** (K25-dry primary): models frozen on earlier data only: market additive (reference), raw mid, proportional, Shin,
the round 8 recalibration (logistic on logit pa, Δ logit pa over 1/5/15 min, logit pa × fraction remaining) **fitted on all 18 2026
races**, the round 8 S1 (sign `down`, k = 20, the setting chosen on the last 2026 folds), the Step 2 grid calibrations, the Step 3
survival-corrected market. Winner log loss over all minutes (mean within race, then over races), multiclass Brier, per-contract binary log
loss, by phase (quarters of laps). Family vs market additive with Holm.

## STEP 2 — lap × price grid, out-of-sample test (no re-search)
Buckets (round 7): lap fraction [0, .10, .25, .50, .75, .90, 1]; price [0, .10, .30, .50, .70, .90, 1]. Unit (round 7 primary grid): one
entry per (race, contract, lap bucket) at the first minute of the bucket; price = mid at that minute; buy YES at the next-minute ask;
P&L per $1 = (win − ask − φ(ask)) / (ask + φ(ask)); entries need a finite next-minute ask in [.01, .99].
- **H2a** (longshots lose): entries with mid < .10: mean P&L per $1 < 0, and win rate < mean ask.
- **H2b** (late favourites underpriced): entries with mid ≥ .70 and lap fraction ≥ .50: win rate > mean ask + fee and mean P&L per $1 > 0.
- **H2c** (post-hoc round 7 rule, now tested OOS): per race, at the first minute with laps done ≥ 0.9·NL, take the contract with the
  highest mid; if mid ≥ .70 buy YES once at the next-minute ask; P&L per $1 > 0.
- Test only on the OOS sets (primary K25-dry; K25-all sensitivity; Polymarket cannot be traded, so only win rate vs price there).
  Statistic per hypothesis: per-race sum of P&L / per-race number of bets (ratio bootstrap over races) and win rate − mean price.
  Holm over {H2a, H2b, H2c} (one-sided direction declared above, two-sided bootstrap p as in round 8). Exact Clopper–Pearson 95% lower
  bound on the win rate wherever losses are 0 (and generally), compared with the break-even rate (mean ask + fee).
- Grid tables: win rate vs mean price per cell, with n, races, P&L per $1 and CI, for market mid AND for model prices: (M1) the round 8
  recalibration fitted on 2026 (C1/MC unavailable on new races); (M2) improved grid: logistic calibration of win on
  [logit p, frac, logit p × frac] fitted on 2026 grid entries; (M3) isotonic regression of win on mid within each lap bucket, fitted on
  2026 grid entries. M2/M3 scored on OOS entries vs raw mid and vs `pa` (per-entry binary log loss and Brier, race bootstrap).

## STEP 3 — survival model backing out the market's final win probability
Unit: (race, lap n) at the first minute of lap n (laps 1 … NL−1), current leader j (round 7 Part C). p = pa_j at that minute.
(i) Market-implied hazard. Average remaining: λ̄_mkt = −log p / (laps remaining). Instantaneous: within each leader spell (consecutive laps
with the same leader, ≥ 5 laps), smooth y_n = log p_n with a Whittaker smoother (second-difference penalty, λ = 25 on the lap grid);
λ_inst = max(0, ŷ_{n+1} − ŷ_n) (under p = exp(−Σ remaining h), log p rises by the current hazard while the leader survives).
(ii) Empirical hazard: round 7 logistic hazard of permanent lead loss (log1p gap, fraction remaining, log laps remaining, tyre-age
difference, leader / P2 owes stop, SC/VSC/RED), refit chronologically on dry races before the target (2023+), and its declared projection
(owed stop kept for half the remaining laps) → P_emp, λ̄_emp = −log P_emp / rem; one-lap h1_emp.
(iii) Compare λ̄_mkt − λ̄_emp and λ_inst − h1_emp by lap-fraction bucket (6) and by gap bucket [0,1), [1,3), [3,8), ≥ 8 s, race-bootstrap
CIs, on K25-dry (OOS) and on the 18 2026 races (reference). Also realised: leader-wins rate per bucket.
(iv) **Survival-corrected market (pre-registered):** λ_c = (1 − w(f)) λ̄_mkt + w(f) λ̄_emp, w(f) = sigmoid(a + b f), f = lap fraction;
P_leader = exp(−λ_c · rem); other drivers p_i = pa_i (1 − P_leader) / (1 − pa_leader). (a, b) fitted only on the 18 2026 races by
minimising winner log loss over lap rows (Nelder–Mead from (−2, 0)). Rows with no leader (lap 0) keep pa. Scored on K25-dry
(primary) vs raw additive market: winner log loss, Brier, per-contract log loss (all at lap rows), race bootstrap. Paper trading:
δ = .02, $10, first qualifying lap row per (race, driver, side), fill at the next-minute quote, fee, YES at ask / NO at 1 − bid.
Also S1 (round 8, `down`, k = 20) on K25-dry, for completeness. Round 8 S2 needs per-driver gap tables on the new minute grid; it is
reported only if those can be built from cached OpenF1 data without new fitting choices (otherwise stated as not run).
Family for Step 3 scoring vs market: {survival-corrected, S1, recalibration} with Holm.

## Outputs
`SUMMARY_EN.md`, `results.json`, figures `fig1_calibration.png`, `fig2_lap_price_grid_oos.png`, `fig3_hazard_mkt_vs_emp.png`,
`fig4_survival_corrected.png`. Amendments below are dated; post-hoc ones are marked.

## Amendments
**Amendment 1 (2026-12-03, before any result; made while data were downloading).**
(a) Three 2026 races were not in round 7's 18 because they were wet: Canada (CAN, wet .12), Kuala Lumpur (`BAH`, .16) and
Brazil (BRAZ, .53). Their Kalshi 1-minute candles are cached in `inrace_v3/raw/kalshi` (CAN, BRAZ) or fetched here (BAH). They are added
to the **K_all sensitivity set** only (never to the primary K25-dry set). Austin 2026 (UNIS) stays locked and is skipped for Polymarket too.
(b) The 2025 Miami lap table has no lights-out time; T0 = first leader lap end − 95 s (the median offset in the other races).
(c) Polymarket T1 price = the last `prices-history` point at or before T1 (within the 2 h before it); drivers without a point are left
missing (→ .0005 in the de-vig, the panel convention).

**Amendment 2 (2026-12-03, before any result; after building the panels, only coverage/lap checks looked at).**
The cached OpenF1 lap table of 2025 Miami starts at lap 25 (laps 1–24 missing), so its minute → lap alignment is impossible. 2025
Miami is excluded from every in-race set (K25-dry = 20 races). Rule applied generally: any race whose lap table starts after lap 1 is
excluded. All 24 2025 Kalshi race events returned 1-minute candles for every contract; coverage of the top-6 contracts is 100% after
carry-forward in every race. The Kalshi fetcher also started downloading 2025 *podium* markets (the round 4 mapping file lists them);
I stopped it after three podium events; those files are unused.

**Amendment 3 (2026-12-03, written before any result of the follow-up).** Follow-up (a), a late-race recalibration trading rule, is
pre-registered in `late_rule/PROTOCOL.md`; its outputs live in `late_rule/`.
