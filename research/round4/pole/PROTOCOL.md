# Round 4 — pole mispricing deep dive + Abu Dhabi 2026 template (protocol)

Written 2026-12-02, before any price-path statistic, P&L, podium test or shrink-rule score was computed. Only a data inventory
(`explore.py`: candle coverage per 2026 event, no outcomes compared with prices) and the read-only 2025 Kalshi pull (`fetch25.py`) ran first.

Folder rules: everything is written to `review/round4/pole/` only. Existing code is imported read-only (`round2/form/data.py`,
`features.py`, `pl.py`, `local_model/net.py`, round2 `preds.pkl`); HW files are never touched. No orders are ever placed. Seed 598,
race-block bootstrap with 10000 resamples for every CI.

## Data
- Races: round2 weekend table `W` (92 races, 2023 – Qatar 2026; T1 = scheduled quali end + 1 h; `rstart` = race start).
- Kalshi 2026: `review/kalshi/kalshi_f1_2026_candles.csv` (hourly candles, KXF1RACE and KXF1RACEPODIUM, 22 completed races + ABUD).
- Kalshi 2025: KXF1RACE / KXF1RACEPODIUM settled events pulled by `fetch25.py` (public GET, hourly candles T1−3 h … start+1 h), matched to
  `W` by market expiration vs race start. Kalshi had no F1 race markets in 2023–24 in the cached event lists, so 2023–24 have no prices.
- Quote of a market at time t = the last hourly candle ending at or before t (bid/ask close, forward-filled within market).
  mid = (bid+ask)/2; a market with no positive mid gets 0.0005 (round2 rule). De-vig: additive (`mkt_add`, round2 `add_devig`) and proportional.
- "Pole" = quali classification P1 (known at T1; a later grid penalty does not change it); "P2" = quali P2; "front row" = both.

## A1. Price path T1 → lights-out
Times: T1, T1+12 h, start−1 h, start (candle ending at the race start = last quote before lights-out).
Per race and time: pole and P2 mid, ask, mkt_add prob. Reported: mean over races with race-bootstrap CI; drift = value(t) − value(T1) with CI;
realised win rate of pole / P2.
P&L per 1-contract buy at the ask at each entry time, held to settlement: 1{win} − ask − 0.07·ask·(1−ask) (Kalshi taker fee, unrounded;
rounding up to the cent per order is a further small cost, noted). Contracts: pole, P2, front row (one of each; P&L summed).
Sets: 2026 (22), 2025 (as available), pooled. Missing ask at an entry time → that race is dropped for that entry (count reported).
Verdicts (A1, A2): strong = 95% CI excludes 0 in the pooled set and both years' means have the same sign (or 2026 only if 2025 missing, n≥8);
medium = 95% CI excludes 0 in one set but not robust as above; weak = mean in the stated direction in both sets, CI includes 0;
none = otherwise. 12 entry×contract P&L cells per set are tested: a strong result in one cell only is read with that multiplicity in mind.

## A2. Podium (top-3) markets
KXF1RACEPODIUM at T1 (and lights-out as a sensitivity). Podium prob = mid scaled so the race's 20–22 podium mids sum to 3 (proportional),
capped at .99; additive variant as sensitivity. Test: under H0 "market podium probs are calibrated", the count of pole (resp. P2, front-row)
podiums across races is Poisson-binomial(p_i); report observed vs expected, exact one-sided p (upper tail; the hypothesis is underpricing) and
two-sided p, plus bootstrap CI of mean(1{podium} − p). Also buy-at-ask podium P&L after fees. The same Poisson-binomial test is applied to the
winner market (pole wins vs mkt_add) as a cross-check of A1.

## A3. Small-gap races (P1–P2 quali gap < 0.15 s), 2026 — descriptive only
For each: pole, P2, winner and winner's quali slot; lap-1 position change of pole and P2 (OpenF1 `position` at the end of lap 1 if cached);
SC/VSC/red-flag periods (race control); pit-stop count/compounds; whether pole and winner were team-mates; FP2 (or FP1+sprint) long-run pace
rank of pole vs winner (`W.lr`, the round2 long-run effect, lower = faster); previous-race finish of pole vs winner. "Flagged" = the eventual
winner (if not pole) had a better long-run pace than the pole, or finished ahead of the pole in the previous race. Counts given with n; no test.
2023–25 small-gap pole win rate given as context only.

## A4. Shrink-to-grid rule (fixed here)
Grid-slot buckets by quali slot: P1, P2, P3, P4, P5, P6–P10, P11+. Empirical win rate of bucket b estimated from races strictly before the
target (all 2023–25 races in `W` + earlier 2026 races), Dirichlet smoothing with 1 pseudo-race spread as the pooled base rate:
rate_b = (wins_b + 1·share_b) / (n_races + 1), share_b = bucket size / field size. Per car g_i = rate_b(i) / |bucket b(i)| (cars in that
bucket in the target race), renormalised to sum 1 over the race's cars.
Rule: p_λ = (1−λ)·mkt_add + λ·g, λ ∈ {0, .1, .2, .3, .4, .5} (fixed grid). Log-linear pool `(mkt_add)^(1−λ) g^λ` = sensitivity only.
Evaluation: rolling over the 22 2026 races, winner log loss vs mkt_add (difference; negative = rule better), race-bootstrap CI.
Each fixed λ is reported (6 rows; multiplicity noted) and a NESTED λ: for target k, λ minimising mean LL over all earlier races that have
Kalshi T1 prices (2025 if pulled, then earlier 2026); fewer than 5 earlier races → λ = 0. Verdict for NESTED as in round3
(strong = CI excludes 0, n ≥ 8; weak = |mean| ≥ .02 and ≥ 2/3 races same sign; medium = 90% CI excludes 0 but 95% does not; none).
Also reported on 2025 (rates from 2023–24 + earlier 2025) as an out-of-sample check, and a buy-at-ask "edge" P&L of the NESTED rule
(buy any car whose p_λ − ask − fee > .03 at T1; 1 contract each) — descriptive.

## B. Abu Dhabi 2026 template (`abudhabi_template.py`)
Pre-registered, nothing fitted on Abu Dhabi outcomes. Inputs at T1: quali classification (acronym, team, position, gap to pole) and Kalshi
KXF1RACE bid/ask per driver (CSV, or optional read-only fetch). Outputs per driver: DF4 (round2 PL lg+gap+DF4, ridge 1, fitted on all 92 races
2023 – Qatar 2026), mkt_add, pooled 0.5/0.5 log pool of DF4 and mkt_add (= decision probability q), shrink-rule p_λ (info only, λ = the A4
nested choice using all 2025+2026 races), YES edge = q − ask − 0.07·ask(1−ask), NO edge = (1−q) − (1−bid) − fee; ¼-Kelly stake
f = ¼·edge/(1−cost) per contract side with positive edge > 0.02; total across the race capped at 5% of bankroll (scaled down pro rata);
suggested maker limit = highest cent price L < ask with q − L − 0.07·L(1−L) ≥ 0.03, shown only if L ≥ bid (else "no quote"). The script
prints, never places orders. Dry-run on Qatar 2026 using only data available at Qatar T1 (history = races before Qatar); check that its DF4
equals round2's rolling DF4 for Qatar.

## Outputs
`results.json`, `SUMMARY_CN.md` (Chinese), PNGs (`a1_price_path.png`, `a2_podium.png`, `a4_shrink.png`), CSV tables, logs.
