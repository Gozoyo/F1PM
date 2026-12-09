# In-race v3 protocol (written before any v3 result, 2026-11-30)

## Races
- Evaluation set: every 2026 race already run (AUS ... QATA) that (1) is not cancelled, (2) has OpenF1 race data, (3) has 1-minute KXF1RACE winner candles covering lights to flag, (4) is dry: at most 5% of race stints on INTERMEDIATE/WET (rule carried over unchanged from the Austin study).
- A race with < 15 of its drivers quoted, or with two-sided quotes for the pre-race top 3 missing in more than 20% of minutes, is excluded as "no usable minute data". Exclusions are listed with the reason.
- **Austin (UNIS) is the final hold-out.** `core/panel.py` refuses to load it unless `INRACE_ALLOW_AUSTIN=1`, which is set only for the one final run. No arm may read review/austin UNIS files, results or logs. Pre-existing contamination, stated up front: the task text names one Austin fact (pit-lane compound artefact, L24) and one Monza fact (VSC cheap stop, L28), so arm A is *designed* with knowledge of them; Austin is therefore not a pristine test of arm A, only of the fitted quantities. The author of this protocol has also seen review/local_model/README section 6, which mentions the Austin L24 path, and knows the Austin winner from the old code.
- Monza (ITA) is an ordinary LORO race; no tuning on it.

## Clock, market, labels
- Minutes T = whole UTC minutes from ceil(median lap-1 start) to floor(chequered flag). Everything used at T has a timestamp <= T.
- Market: last KXF1RACE bid/ask 1-minute candle ending <= T per driver. An empty book (bid 0 and ask >= .99, or missing) carries forward the last two-sided quote. mid=(bid+ask)/2, missing or 0 -> 0.0005, de-vig = proportional normalisation.
- Winner label = Kalshi settlement (checked against OpenF1 session_result).

## Scores
- Per-minute winner log loss -ln(clip(p_w,1e-4,1)) and multiclass Brier. Race score = mean over its minutes; overall = unweighted mean of race scores.
- Paired difference vs market: race-block bootstrap (resample races, B=10000, seed 1), 95% percentile CI, plus number of races won. With one winner per race the effective sample size is the number of races.
- Splits: phase by leader-completed laps / scheduled laps (<.25, .25-.75, >=.75); track status GREEN vs SC/VSC/RED. Split scores are means over races having such minutes.
- Baselines: market, v2 (local_model/inrace_mc.py, RED_FIX=True), Benter (weights fitted LORO on the other races), equal log pool.

## LORO
- Every fitted quantity for race r uses only the other non-Austin dry races (plus 2023-2025). Hyper-parameters are chosen inside the training races (inner LORO) or on 2023-2025, never on r.
- v2-type structural parameters (pit loss, fuel, hazards...) do not use winner labels; second-stage fits therefore use single-LORO first-stage predictions (training race q's prediction comes from parameters fitted on all races but q). Second-stage weights never see race r's label or market path.
- LORO is not chronological: races later in 2026 train earlier ones. Sensitivity for the chosen method: expanding window.

## Choosing
- All declared variants of all arms enter one pool. Chosen method = lowest overall LORO log loss among non-market methods. No other criterion.
- Because the minimum of many variants is optimistic, also report nested selection: for each race, pick the best variant on the other races and score it on the held-out race.
- Then exactly one Austin run of the chosen method (trained on all non-Austin dry races), with the market, v2, Benter and log pool printed beside it. Pre-specified sensitivity: same method trained only on races before Austin. Nothing is re-chosen afterwards.

## Trading test
- Signal at minute t: |p - raw mid| > theta with p the method probability. Fill at minute t+1: YES at ask, NO at 1-bid. Price must be in [.02,.98]; whole contracts for at most 5 units including fee; one trade per driver per race (first signal); no entry in the last 2 minutes. Exit at the last whole-minute bid (YES) / 1-ask (NO) before the flag. Taker fee 0.07 P (1-P) per contract on both legs, rounded up to a cent per order.
- theta grid {.03,.05,.075,.10,.15,.20,.25}; for race r theta maximises mean PnL on the other races (ties -> larger). Report PnL per race, mean, race-bootstrap 95% CI, trades, fees. Simulation only, no orders.

## Interface for arms
- `arms/<X>/method.py`: `VARIANTS` and `predict(train_codes, test_code) -> {variant: array(minutes, drivers)}`, rows/columns aligned with `core/panel.load(code)`. Rows sum to 1. Fixed seeds.
- `core/evaluate.py` is the only scorer; it writes results.json.

## Amendment 1 (after the baselines were scored, before any arm A-F was run)
- Finding: the ~10% overround is almost entirely dead cars quoted 0/1 cent (mid 0.5c x ~18 cars). Proportional de-vig therefore scales the favourites down ~10%, and any sharpening "beats" it: p^a (LORO a~1.45) -0.076, and parameter-free additive de-vig -0.082 in 18/18 races, with no information about the race.
- So `market` (proportional, as the task defines it) stays in every table, but the **decisive benchmark is `mkt_add`**: subtract one common amount x(t) from every mid (floor 0.0002) so the probabilities sum to 1. No fitted parameter. "Beats Kalshi" in the report means beating mkt_add with a race-bootstrap CI below 0. Both differences are reported for every variant.
- `panel.load(c)['pa']` holds mkt_add; arms that take the market as an input should use it. Added baselines: mkt_add, mkt_pow (p^a, LORO), benter_add (Benter on mkt_add).
- Pure market transforms (market, mkt_add, mkt_pow) are baselines and not eligible as "chosen method". Selection rule otherwise unchanged (lowest LORO log loss).
- inrace_mc draws enlarged for Monaco (78 laps > 73 rows; IndexError "index 74 is out of bounds for axis 0 with size 74"); other races keep their random numbers.
- The v2 Monaco random numbers are therefore new. BRAZ, CAN, BAH excluded as wet.
