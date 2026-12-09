# Exp 1 protocol: form features for the T1 Plackett-Luce model (written 2026-12-01 before any model was fitted or scored)

## Data and clock
- All completed races 2023 - QATA 2026 with qualifying and race classification. Wet races kept (baseline keeps them), flagged.
- T1 = scheduled qualifying end + 1 h. Every input record carries `known_at` (session end); the feature builder only reads records with known_at <= T1 of the target race and asserts it. The target race's result enters history only after its own features are computed. Grid = qualifying classification (official starting grid has no publication time), as in the baseline.
- Practice: FP2; FP1 + Sprint on sprint weekends, only sessions that end before T1 (2023 sprints ran after T1, so FP1 only).
- Features are numeric only. Team/driver ids are used only to link a car to its own past records. Test: random renaming of drivers/teams must leave every probability unchanged.

## Model
Same as baseline: PL on top 3, ridge lambda 1 on standardised coefficients, probabilities = softmax. Trained on all earlier races (expanding, 2023+). Scored rolling-origin from race 11 of 2023 on.

## Variants (all reported). G = log quali position + last-segment gap (cap 5 s)
0. `B0` G + constructor season-to-date mean finish pct (4 pseudo-results, reset each season) = the current baseline features, trained on 2023+
1. `G` no team. `B0_disc` B0 with earlier seasons weighted 0.3. `B0_26` B0 trained on 2026 only (the literal old model; scored only from 2026 race 6)
2. (a) `EW2 EW4 EW8` G + exponentially weighted team finish pct, half-life in races; entries from each earlier season additionally x0.5; 2 pseudo-results at 0.5
3. driver form `DF4 DF8` G + EW driver finish pct, same rules
4. (b) `KF_fin` G + random-walk Kalman team strength on finish pct; `KF_res` same on finish minus expected-given-grid residual. q/r and season-boundary decay by ML on past races only
5. (c) `RDC` G + EW(hl 4) team [race pace - quali pace] in % of lap, past races; `B0_RDC` B0 + RDC. Race pace = driver effect in regression dur ~ driver + lap + compound x age on clean green laps, dry races
6. (d) `LR_drv`, `LR_team` G + this weekend's long-run pace (driver effect in dur ~ driver + compound + compound x age, stints with >= 5 clean laps; shrunk n/(n+8); missing = team-mate, else 0)
7. (e) `RCRAFT` G + EW(hl 8) driver (expected - actual finish pct given grid), 10 pseudo-results at 0; `TQ` G + mean capped quali % gap to team-mate over past races, 5 pseudo
8. (f) `FxFront` G + EW4 x front-row; `FxLog` G + EW4 x log grid (no main effect); `TEMP_dom` G-utility x exp(c s), s = EW4 of the pole team minus mean EW4 of P2-P4 teams; `TEMP_seas` s = season progress. c has ridge 1
9. `ALL` G+EW4+KF_res+RDC+LR_team+RCRAFT+TQ lambda 1; `ALL_r10` lambda 10; `ENS` geometric mean of the probabilities of B0 EW4 KF_fin KF_res RDC LR_team RCRAFT TQ
10. `NESTED` for each target race the variant (1-9 incl. B0, excl. B0_26) with the best mean winner log loss over all earlier scored races (>= 10, else B0)

## Metrics
- Primary (i): mean paired difference in winner log loss, variant - B0, over all rolling races; SE and race bootstrap 95% CI (10000, seed 598); studentised max-t bootstrap over all variants for multiplicity. Secondary: top-3 PL log-likelihood.
- Primary (ii): 22 races of 2026 at T1 vs Kalshi (KXF1RACE, last hourly candle <= T1): model, market, 0.5/0.5 log pool; differences vs market with proportional de-vig (old) and additive de-vig (`add`, decisive as in inrace_v3). Also races 6+ and MEX BRAZ LASV QATA separately.
- "Best variant" handed to Exp 3 = lowest mean winner log loss on 2023-2025 rolling races only (2026 not used).
- Anything else is post-hoc and will be labelled so.
