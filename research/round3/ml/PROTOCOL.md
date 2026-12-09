# Round 3 ML protocol: tree / boosted models (written 2026-12-02 before any tree model was fitted or scored)

Software: xgboost 3.4.1, scikit-learn 1.8.0 (LightGBM and SHAP are NOT installed; LightGBM-style boosting = sklearn
HistGradientBoostingClassifier; SHAP = xgboost's built-in TreeSHAP `pred_contribs`). CPU only, seed 598 everywhere, nthread 1 per fit, process pool.
Nothing in HW\ or existing review folders is written; round2 / inrace_v3 code and caches are imported read-only (caches that would be written
for Austin are redirected into this folder).

## Part 1: pre-race (T1 = scheduled qualifying end + 1 h)

Data: round2 `form` rows (92 races 2023 - QATA 2026, features already identity/truncation-tested there) + `p1_features.py` additions.
Features (14, per car): log quali slot, quali gap to pole (cap 5 s), gap to the car behind (cap 2), P1-P2 gap (race-level, cap 2), team-mate
quali gap (clip +-2), team season-to-date mean finish (`cons`), team EWMA hl4 (`EW4`), driver EWMA hl4 (`DF4`), previous-race finish pct (driver,
0.5 if absent), sprint finish pct (only sprints ending before T1; 2023 sprints ran after T1 -> missing = 0.5) + has-sprint flag, street flag,
grid-penalty flag (official grid != quali slot), season round. Look-ahead: previous race `rknown <= T1` and sprint end `<= T1` asserted;
truncation test (later races removed, target result scrambled) must give 0 change. Known caveat: the official grid's publication time is not
provable (round2 note), so the penalty flag may be partly post-T1; sensitivity `XGB_nopen` drops it.

Scoring: rolling origin, targets = races 11..92 (n = 82), each fit on all earlier races only (asserted). Hyper-parameters chosen inside the
training set only: inner validation = the last min(15, max(4, n//4)) training races, fitted on the training races before them; chosen
config/rounds are then refit on all training races. Small grids:
- XGB classifier (binary:logistic, lr .05, subsample .8, colsample .8, lambda 1): depth {2,3} x min_child_weight {1,5}; rounds {25,50,100,200,400}.
- HGB (sklearn HistGradientBoosting, LightGBM-style leaf-wise): max_leaf_nodes {4,8} x min_samples_leaf {10,40}, lr .05; iterations {25,50,100,200}.
- RF (sklearn, 300 trees, sqrt features): max_depth {3,5,None} x min_samples_leaf {5,20}.
- Rankers (XGBRanker `rank:pairwise`, `rank:ndcg`; relevance P1=4, P2=3, P3=2, P4-P10=1, else 0, i.e. top-3 weighted): depth {2,3}; rounds as XGB;
  probability = softmax(beta * score), beta from {0.25..8} chosen on the same inner validation.
Variants (all reported):
- a) `XGB`, `HGB`, `RF`: P(win) per car normalised within race by dividing by the sum (primary); `*_odds` = softmax of the logit (sensitivity). `XGB_nopen`.
- b) `RK_pair`, `RK_ndcg`.
- c) market residual (2026 only, Kalshi KXF1RACE T1 quotes from round2, additive de-vig `pa`):
  `MR26` XGB binary with base_margin = logit(pa) and the 14 features, trained only on 2026 races strictly before the target; depth {1,2},
  rounds {0,10,25,50,100} (0 = the market), chosen by inner leave-one-race-out over those training races; needs >= 5 prior 2026 races, else = market.
  `MRpre` pretrain-without-price: log p = a log pa + b log p_XGB (p_XGB = the rolling XGB of (a), trained 2023+ without price), (a, b) by
  conditional-logit ML with ridge 1 toward (1, 0) on prior 2026 races (>= 5, else market).
- d) `PL_gbm` = round2 PL (top-3, ridge 1) on [log slot, gap, DF4, s], s = XGB logit (out-of-fold 5-fold-by-race inside the training set for the
  training races, full training fit for the target; XGB config = the one chosen for (a) at that target). `PL_gbm_only` = PL on [s].
- Baselines from round2 (same races): `B0`, `DF4`. `NESTED` = per target, the variant among a, b, d, B0, DF4 with the best mean winner LL over
  earlier scored races (>= 10 earlier, else B0).
Metrics: winner log loss (primary), top-3 PL log-likelihood (classifiers/rankers: PL on log p), paired vs B0 and vs DF4 with race-bootstrap 95% CI
(10000, seed 598) and studentised max-t over the new variants; 2026 (22 races) vs Kalshi `add` (model alone and 0.5/0.5 log pool), sets: all 22,
first half (11), second half (11), races 6+ (17), post-Austin (MEX BRAZ LASV QATA). Verdict per variant: strong = CI excludes 0 and n >= 8;
weak = |mean| >= .10 with >= 2/3 races the same sign; else none. Feature importance: XGB gain and mean |TreeSHAP| over the 2026 rolling
predictions. Calibration by quali slot (P1, P2, P3, P4-6, P7+): mean predicted P vs actual wins (2026; all 82). Specific check: 2026 races with
P1-P2 gap < 0.15 s (round2: model strongly worse than market there): does any variant remove that gap?

## Part 2: in-race (18 dry 2026 races, LORO; Austin opened once at the end)

Panel: inrace_v3 `core/panel` minutes (mkt_add = additive de-vig `pa`), Arm B causal state table (leak-tested there), Arm A A3 first-stage
cache (structural parameters from the other 17 races, no winner labels, as in v3), Arm B `B_gbm` (trained on 2023-25 only).
Model: XGB binary:logistic, base_margin = logit(pa), so trees learn only a correction to the market; probabilities normalised within minute.
Inputs: logit(pa), minute change of logit(pa) (t vs t-1), position, gap to leader / car ahead / car behind, compound, tyre age, stops, owed stop,
need-to-stop, in-pit, laps left and fraction, running flag, SC/VSC/RED, minutes since last status change, minute index, logit(A3).
Row weight 100/minutes (each race equal). Grid: depth {1,2,3} x min_child_weight {20,100}, lr .05, subsample .8, colsample .8, lambda 10;
rounds {0,25,50,100,200,400} (0 = market); chosen by grouped 6-fold CV over the 17 training races (per-race mean LL).
Variants: `GBR` (above), `GBR_noA3` (without A3), `GBR_pre` (+ logit of B_gbm, the 2023-25 pretrained non-market model).
Comparators: `mkt_add`, `market` (proportional), `C1now`, `benter_add` (= Benter), `A3_shrink` (v3 preds).
Scores: v3 `core/evaluate.score` (LL, vs mkt_add with race bootstrap, phases 25/50/25, green/neutral) plus first 5 minutes vs rest and by status
(GREEN, SC, VSC, RED). Trading: v3 rule unchanged (|p - mid| > theta, theta chosen LORO from {.03..25}, fill next minute: YES at ask,
NO at 1 - bid, fee .07 P(1-P) per side rounded up to the cent, 5 units, exit at last-minute bid). Hedge rule (declared now): hold 10 pre-race YES
bought at the T1 ask (+fee) on (H1) the pole sitter and (H2) the Kalshi T1 favourite; sell 5 at the next-minute bid (-fee) the first minute
where both model and market mid are >= 15 points above their race-start (minute 0) values; rest settles 1/0. Compare with holding,
for model = GBR, C1now, and market-only trigger. Austin: GBR / GBR_noA3 / GBR_pre refit on all 18 races, config chosen by the same CV, scored once.
Leak checks: no target race in training (asserted); per-minute inputs use only rows <= t (truncation check on the market-change feature).
Anything else is post-hoc and labelled so.
