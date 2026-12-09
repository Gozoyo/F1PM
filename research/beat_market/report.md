# Beating Kalshi without tuning on Monza

**Answer: no reliable edge.** Pre-race, every variant loses to Kalshi on Monza, although the model and the equal blend beat it on races 6-12. In-race, v2 and the Benter blend beat Kalshi on Monza, but not on the 4-race average in any way distinguishable from zero. Most of v2's Monza gain is a red-flag artefact.

## Part A: T1 = scheduled qualifying end + 1 h
Mean winner log loss / multiclass Brier (sum over drivers).

| variant | races 6-12 LL | Brier | Monza LL | Brier | P(ANT) |
|---|---|---|---|---|---|
| market | 1.254 | 0.613 | **2.856** | 1.117 | 0.057 |
| model (Plackett-Luce) | **0.966** | **0.494** | 3.626 | 1.229 | 0.027 |
| (i) p_mkt^a | 1.265 | 0.643 | 3.596 | 1.443 | 0.027 |
| (ii) Benter | 1.080 | 0.569 | 4.314 | 1.342 | 0.013 |
| (iii) equal log pool | 1.073 | 0.540 | 3.086 | **1.102** | 0.046 |

- Fitted on all 12 races, applied to Monza: (i) a = 1.597; (ii) a = 0.837, b = 0.996. Rolling range over races 6-12: a 0.82-1.51, b 0.69-0.91, (i) a 1.41-2.04.
- LL minus market on races 6-12 (mean, SE over 7 races, wins): model -0.288, 0.102, 6/7; equal -0.181, 0.054, 6/7; Benter -0.174, 0.249, 5/7; (i) +0.011, 0.211, 5/7.
- Equal has a slightly lower Monza Brier than market (1.102 v 1.117), but gives ANT less probability.
- Sensitivity with official starting grid (includes ANT's drop P7 to P19): rolling model 0.944, Benter 1.067, equal 1.061; Monza 4.859, 5.587, 3.699.

## Part B: every minute, lights to flag (BEL 85, HUN 100, DUT 125, ITA 111). Mean winner log loss

| variant | Monza | BEL | HUN | DUT | LORO mean (4) | ex-red Monza (72 min) | ex-red LORO |
|---|---|---|---|---|---|---|---|
| market | 1.422 | 0.365 | 0.711 | 1.191 | 0.922 | 0.839 | 0.786 |
| v2 | 0.997 | 0.654 | 0.749 | 1.213 | 0.903 | 0.966 | 0.859 |
| Benter | 0.796 | 0.222 | 0.586 | 2.150 | 0.939 | 0.652 | 1.067 |
| delta-adjusted | 1.431 | 0.370 | 0.705 | 1.189 | 0.923 | 0.838 | 0.785 |

Paired 5-minute block bootstrap, LL minus market (95% CI):

| variant | Monza | 4-race mean | Monza ex-red | 4-race ex-red |
|---|---|---|---|---|
| v2 | -0.425 [-0.800, -0.061] | -0.019 [-0.127, 0.082] | +0.126 [-0.147, 0.341] | +0.073 [-0.017, 0.150] |
| Benter | -0.626 [-0.912, -0.350] | +0.017 [-0.184, 0.225] | -0.188 [-0.386, -0.039] | +0.281 [0.053, 0.536] |
| delta | +0.009 [-0.021, 0.051] | +0.001 [-0.007, 0.013] | -0.001 [-0.018, 0.019] | -0.001 [-0.008, 0.006] |

The bootstrap resamples minutes inside a race with one winner. It does not measure race-to-race uncertainty, so a Monza CI clear of zero is not evidence of skill.

- Benter a, b: Monza fold 0.67, 1.31; BEL fold -0.01, 3.02; HUN 1.19, 0.13; DUT 1.37, 3.55. Three training winners (effective n = 3) cannot identify them.
- Delta slope (fit on BEL+HUN+DUT) 0.403; held-out-race slopes BEL 0.324, HUN 0.317, DUT 0.455; OOS correlation 0.13, 0.19, 0.37. Positive out of sample, so kept in every fold, but it adds no score.
- P(ANT) at the first whole minute at/after the leader finished the lap (v2 / market / Benter): L3 .387/.096/.425; L27 .441/.422/.567; L28 .233/.527/.320; L30 .300/.582/.465; L40 .473/.405/.484; L50 .889/.884/.994.
- Monza segments, LL market/v2/Benter: before red (4 min) 2.77/1.35/1.43; red (39) 2.50/1.06/1.06; L6-27 (33) 1.07/1.22/0.86; L28-39 (17) 0.45/1.01/0.56; L40-flag (18) 0.36/0.37/0.19.

Fitted structural values (BEL+HUN+DUT): fuel 0.0479 s/lap (SE 0.0009); pit loss 21.1 s green (83 stops), 13.2 s SC/VSC (22 stops); lap noise 0.96 s; lap-1 start sd 2.78 places; VSC gap factor 1.0; hazards per lap SC .008, VSC .029, red .008; DNF .0034.

## Largest failure and cause
At 14:20 (end of the VSC, L28) v2 drops ANT from .44 to .23 while the market goes to .53. ANT had stopped for fresh mediums; RUS stayed out on 25-lap hards. v2 gives hards 0.007 s/lap of wear and mediums 0.003, so the fresh tyre is worth almost nothing. Two causes: after the red flag everyone restarted on fresh tyres at the same lap, so tyre age and lap number are collinear; and Monza FP2 net slopes are near zero or negative (M -0.060, S -0.009, H +0.013). Post-hoc diagnostic, not used: with the training-race slope 0.048 for all compounds v2 gives ANT .515, market .527.

The same FP2 prior inflates v2 under the red flag. The HARD starters are forced to MEDIUM, whose prior slope is negative and clipped at zero, which lifts ANT from P12 to .39; one common slope gives .22.

## Deviations and caveats
1. **Monza is not a pristine test.** The v2 change list in the brief (cheap VSC stop, red-flag reset) was motivated by v1's Monza errors. I also read v1's Monza output first. Parameters were not fitted on it, but the design was informed by it.
2. LORO never trains on Monza: BEL/HUN/DUT folds train on the other two training races. Stacking uses out-of-fold model probabilities.
3. **Bug found after the one-time Monza run:** the running-car flag dropped GAS, VER and COL during part of the red flag. Headline numbers are as run. A labelled post-hoc fix (`redfix_*`) gives Monza v2 1.002, Benter 0.793, delta 1.426; LORO .905/.938/.922. Nothing changes materially. The fix itself drops RUS for one minute (13:08).
4. DUT was a sprint weekend with no FP2; FP1 + Sprint long runs were used. BEL FP2 had only 2 usable long runs.
5. FP2 cannot separate fuel from wear within a stint: it gives a net slope; fuel is added from the race fit.
6. `monza_t1_ladder` not found, so the Plackett-Luce fallback was used. Grid = qualifying classification; gap = gap in the last qualifying segment run, capped at 5 s; constructor prior shrunk by 4 pseudo-results. Ridge penalty is half lambda times squared norm.
7. At Monza the Part A model put 0.48 on pole-sitter GAS (market 0.08). It has no car-pace feature beyond qualifying and the team mean.
8. Not fitted: passing threshold 0.4 s (from v1), 0.2/lap chance of a green stop once it pays, 5-lap noise blocks. Safety-car bunching at 1 s per car is from v1.
9. The v2 fitted SC/VSC loss compares with non-stopping cars within 30 s on track, revised from all cars after the training-race fit gave implausible values.
10. Drivers without a market get a floor; HAD's market (did not race) is dropped in DUT and ITA. Normalised market includes ~10% overround.
11. Red-flag end: "PIT EXIT OPEN" after the restart procedure, or first lap under 2x best qualifying lap. FP2 `/pit` returned 404 (not needed). The truncation look-ahead check passed every 10th minute in all runs.

Files: `part_a.py`, `model_v2.py`, `run_b.py` (`asrun`, `redfix`), `charts.py`, `test_train.py`, `diag_posthoc.py`, `results.json`, `asrun_*`, `redfix_*`, `raw/`, `fetch_log.jsonl`.
