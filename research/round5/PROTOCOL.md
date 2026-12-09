# Round 5 protocol (written 2026-12-02, before any fit, P&L or score of this round)

Folder rules: everything is written to `review/round5/` only. Cached data and code under `review/` (inrace_v3, round2, round3, round4,
local_model) are imported read-only or copied; nothing outside this folder is modified; HW files are never touched; no orders are placed;
the screen is not used. Only inspection of data shapes (race lists, panel keys, track-status values, grid coverage) was done before this file.

Common: bankroll $1000 (fixed, not compounded). One "unit" = 1% of bankroll = $10 of cost. Taker fee 0.07·c·(1−c) per contract,
rounded up to the cent per order (inrace_v3 `fee`). Buy YES at the ask, sell (or buy NO) at the bid (NO price = 1 − bid). Settlement pays
1/0 with no fee. Race-block bootstrap, B = 10000, seed 1 (Part A, same as inrace_v3) / seed 598 (Part B, same as round4); 95% percentile CI.
Verdicts: strong = 95% CI excludes 0 and the sign holds without the single best race; medium = 95% CI excludes 0 only, or 90% CI excludes 0
and ≥ 2/3 of races same sign; weak = mean in a direction, CIs include 0; none = otherwise / |mean| tiny.

## Part A — Monte Carlo (C1) vs Q-learning as in-race decision policies

Framing: the MC engine (inrace_v3 arm C, C1now = market prior + A3/v2 MC model, LORO) estimates probabilities; Q-learning learns a policy.
Both are scored as *decision policies* on the same minute data, same costs, same caps.

Data: the 18 dry 2026 races of inrace_v3 (`races.json`: AUS CHI JAP MIA MON BAR AUT BRI BEL HUN DUT ITA SPA AZE SIN MEX LASV QATA),
cached panels `inrace_v3/cache/panel_*.pkl` (1-minute Kalshi KXF1RACE bid/ask, mkt_add, lap, phase, track status), C1now LORO
predictions `inrace_v3/arms/C/preds.pkl` (for race r fitted without r). Austin (UNIS) is not among the 18, so it is the locked hold-out:
loaded once at the end (`INRACE_ALLOW_AUSTIN=1` only in `a_austin.py`), with everything chosen on the 18. Austin was already opened in
inrace_v3 (stated contamination: C1now's Austin numbers are known), so it is a check of the *policies'* fitted choices only.
Yellow flags: OpenF1 race_control messages with flag YELLOW or DOUBLE YELLOW (any scope); a minute k is "yellow" if such a message has
timestamp in (G[k] − 60 s, G[k]]. Rain: first INTERMEDIATE/WET stint start or a race-control message containing "RAIN" with "WET" (after this
the R5 stop applies). Track status from the panel (GREEN / SC / VSC / RED).

Clock and fills: decisions at minute k use information ≤ G[k]; fills at minute k+1 quotes (1-minute latency, as inrace_v3). Valid fill
price must be in [.02, .98]. No opening when k+1 is one of the last 2 minutes. Contract count n = largest whole number with
n·c + fee(n, c) ≤ $10. Universe: contracts whose mid at k is ≥ .10 (opens only); an open position is tracked until settlement or closed.
Position per contract ∈ {−1, 0, +1} unit (−1 = NO bought). Race cap: at most 3 opens per race (3% of bankroll). Closing is always allowed
(YES sold at bid, NO sold at 1 − ask, fee on each leg). Positions left open are held to settlement.

Edge e = C1now − mkt_add (per contract, per minute).

Policies:
1. NoTrade: P&L 0.
2. Rule R1–R6: open in the sign of e at k ≤ 3 (first 0–3 minutes) if |e| > θ_R and spread (ask − bid) at k ≤ .10 (R1); no opens after 5 min (R2);
   no opens in a yellow minute (R3) or when status ≠ GREEN (R4); stop all opens after rain (R5); no trades in the last 10 minutes (R6). Hold to
   settlement. θ_R from {.02, .03, .05, .075, .10, .15} maximising mean P&L over the other 17 races (ties → larger θ).
3. MC-edge: at any minute, open in the sign of e when |e| > θ_M and flat; close when e has the opposite sign to the position (e·pos < 0).
   No time/status restriction other than the common clock rules. θ_M from the same grid, chosen the same way (nested in training races).
4. Q-learning (tabular): state = (phase bucket: k ≤ 3 / frac < .25 / .25–.75 / ≥ .75; price bucket of mid: [.10,.25) [.25,.5) [.5,.75) [.75,1];
   edge bucket: e < −.05, [−.05,−.02), [−.02,.02], (.02,.05], > .05; track status: GREEN / GREEN-with-yellow / SC-VSC-RED; position −1/0/+1).
   Actions {hold, buy 1 unit, sell 1 unit} (buy when short = close, sell when long = close, buy/sell when flat = open long/short). Infeasible
   actions (beyond ±1, race cap reached, invalid price, last minutes) are masked to hold. Reward = mark-to-mid change of the contract's
   value from k to k+1 including the k+1 fill (execution cost vs mid and fee charged at fill); terminal reward marks to settlement 1/0.
   Sum of rewards = realised P&L. Each (race, contract) is one trajectory; a contract enters at its first minute with mid ≥ .10.
   Training: episodes = training races in random order (seeded), 200 epochs, ε-greedy, Q initialised at 0, tabular update
   Q ← Q + α(r + γ max_a' Q(s', ·) − Q). Hyper-parameter grid (fixed): α ∈ {.05, .2}, γ ∈ {.95, 1.0}, ε ∈ {.05, .2} (8 configs).
   Selection nested: for test race r, each config is scored by inner 4-fold CV over the 17 training races (folds = training races sorted
   by date, index mod 4), greedy policy, mean P&L per race; best config (ties → smaller α, larger ε order is irrelevant: first in grid order)
   is retrained on all 17 with 5 seeds and the 5 Q tables are averaged. Test: greedy (ε = 0) on race r; ties and unvisited states → hold.
   Variant 4b QL-market: identical but the state has no edge bucket (market-only).
   Reported: per-race P&L, mean with race-bootstrap CI, trades, how often the greedy action ≠ hold (over test decision points with flat
   and with open positions, and over visited states), config chosen per fold. Overfitting: 720 (QL) / 144 (QL-market) states × 3 actions
   learned from ~17 races; report in-sample (training) P&L vs out-of-sample.
Pairwise: QL − MC-edge, QL − Rule, QL − QL-market, paired race bootstrap.
Austin: θ_R, θ_M, QL config chosen on all 18 (LORO-mean criterion for θ, 4-fold CV for QL) and trained on all 18; one run on UNIS.

## Part B — Ablation of the 6+1 roles

### B1. Pre-race (T1 → lights-out), winner market, 46 races (2025: 24, 2026: 22, round4 set)
Model: round2 PL DF4 (lg + gap + DF4, ridge 1), rolling origin (fit on all earlier races 2023+), re-implemented by importing round2 `pl.py`.
Full ("journalist") version: the `lg` feature = log(official starting-grid slot) for training and target races (grid from OpenF1
starting_grid; car missing from the grid → back of grid); "no journalist" = the original round2 version with log(qualifying slot).
Entry: the last hourly Kalshi candle ending ≤ race start (lights-out quote, round4 `Quotes`); T1 entry is a sensitivity.
Decision probability q = softmax(.5 log mkt_add + .5 log p_DF4) (Abu Dhabi template rule).
Full pipeline per race (both components share a per-race cap of 5% of bankroll, scaled down proportionally when exceeded):
- Winner bets (model): YES on driver i if q_i − ask_i − fee/contract ≥ .02 and spread ≤ .10; NO if (1 − q_i) − (1 − bid_i) − fee ≥ .02 and
  spread ≤ .10; stake = ¼ Kelly f = (p − c − φ)/(1 − c − φ)/4 of bankroll. Researcher publish gate: model bets allowed only if over the
  previous ≤ 10 races of the 46 (≥ 5 needed, else veto) mean[LL(q) − LL(mkt_add)] ≤ 0.
- Pole rule (A9.2): buy the pole-sitter (official grid P1; quali P1 without the journalist) if ask + fee < b − .05, where b = pole win rate of
  all earlier races 2023+ (rolling); P1–P2 quali gap ≥ .15 s; not a street circuit (round3 STREETH list); stake ¼ Kelly at p = b.
  Researcher stop: over the previous ≤ 10 races with prices (≥ 5 needed, else stop), if mean(pole win) − mean(pole mid) < .05, stop.
  Stated: the .15 s gap split was found post hoc in round4 on these same 46 races, so the pole rule is in-sample; a sensitivity drops it.
Ablations (one role removed at a time; the rest unchanged):
- no researcher: no publish gate and no pole stop.
- no journalist: qualifying order instead of official grid (model feature and pole identity).
- no strategist/event freeze: no effect pre-race (no in-race events before lights-out); reported as "n/a pre-race", tested in B2.
- no trading-analyst gates: any edge q − c > 0 (no fee in the threshold, no .02 margin, no spread cap), fixed stake 1% per bet, no Kelly,
  no race cap; pole rule fires when b > ask. Researcher gate kept.
- no boss gates at all: every race, buy the model's favourite (argmax p_DF4, grid version) YES at the ask with a fixed 2% stake; no gates.
Scores: P&L per race ($, $1000 bankroll) and ROI per $ staked; log loss of the probability each variant acts on, vs mkt_add
(full: q when the publish gate passes else mkt_add; no researcher: q always; no journalist: q from the quali model, gated; no analyst: as full;
no boss: p_DF4). Paired difference full − ablation per race with CI. "Most important role" = largest |mean paired P&L difference|; a role whose
removal changes nothing (identical decisions) is reported as "no measurable difference".

### B2. In-race, 18 races (Part A machinery)
Full = Rule R1–R6 + researcher veto (in-race: trading in race r allowed only if over the previous ≤ 5 of the 18 races in date order (≥ 3 needed,
else allowed — no history means the rule's own evidence decides) mean[LL(C1now) − LL(mkt_add)] ≤ 0).
- no researcher: no veto. - no strategist: drop R3, R4, R5 (trade through yellow/SC/VSC/red/rain).
- no analyst gates: drop the θ threshold (any |e| > 0), the spread cap and the 3% race cap; keep 1% stake and the R2/R6 time windows.
- no boss gates: MC-edge with θ = 0, all minutes, no race cap, no freezes, no veto.
- no journalist: not testable in-race without re-running the MC with qualifying order (C1now inputs already use the official grid) — n/a.
θ_R chosen nested exactly as in Part A for each variant that has θ.

## Part C — Data inventory
Read the fetch/load code actually used (local_model, inrace_v3/core, round2, round3, round4, event_lead, austin) and list every source:
file/endpoint, fields used, time stamps, and missing/unreliable fields. No new data is pulled.

## Outputs
`SUMMARY_EN.md`, `results.json`, PNGs, code (`a_*.py`, `b_*.py`), logs. Errors are quoted verbatim.
