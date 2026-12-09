# Round 9 follow-up (a): late-race recalibration trading rule — protocol

Written 2026-12-03, before any result of this follow-up was computed. Known before writing: the round 9 results in `../SUMMARY_EN.md`
(in particular that the 2026-fitted recalibration beats the market on the 20 dry 2025 races, −0.054 nats, with its gain after half
distance; no P&L of a recalibration rule on 2025 had been computed). Before writing I only checked which fields the cached candles carry:
`volume` (contracts traded in the minute) and `open_interest`; there is **no order-book depth** in any cached data.
Same rules as round 9: writes only inside `review/round9/` (the round 9 write guard is imported by every script), no orders, no
trading-API authentication, CPU only, no GPU/SSH, no pretrained models.

## Rule (pre-registered)
- Probability: the round 8/9 in-race recalibration (logistic on logit pa, Δ logit pa over 1/5/15 min, logit pa × fraction remaining,
  standardised, C = 1; renormalised across drivers), exactly `ir9.fit_recal` / `ir9.recal_forecast`.
- Active only at minutes with laps done / NL ≥ 0.75. YES only. Decision at minute t: buy if P_t − ask_t − φ(ask_t) > δ, with
  ask_t ∈ [.01, .99], φ(c) = .07·c·(1−c). One entry per contract per race (the first qualifying minute). Stake $10, held to settlement.
- **δ chosen on 2026 only**: grid δ ∈ {0, .01, .02, .03, .05, .08, .10}. For each 2026 race from the 6th on (BAR … QATA, 13 races),
  the recalibration is fitted on the 2026 races before it (expanding window, as round 8); δ = the value with the highest total P&L on
  those 13 races under fill model (i). If the best total is ≤ 0, the rule makes no trades. For the 2025 test, the recalibration is
  fitted on all 18 2026 races (frozen) and used with that δ.

## Fill / slippage models
(i) fill at the next-minute ask a₁ = ask_{t+1}; (ii) a₁ + 1c and (ii′) a₁ + 2c; a fill price above .99 means **no fill** (no trade).
(iii) size cap: contracts bought = min(10 / (a₁ + φ(a₁)), V_{t+1}), where V_{t+1} is the `volume` of the candle ending at the fill minute
(0 if no candle); P&L scaled to the filled size; the share of the $10 stake filled is reported. This is a crude liquidity proxy (all
traded volume in that minute, at any price, any side), not depth.

## Test sets and metrics
Primary: the 20 dry 2025 races (K25-dry). Sensitivity: 26 races (K_all, adds 3 wet 2025 + 3 wet 2026 races). Reference only: the 13
2026 selection races (in-sample for δ). Per fill model: $/race with 95% race bootstrap CI (10,000, seed 598) and round 8 verdict;
number of bets, hit rate, P&L per $1 staked, worst single loss; exact Clopper–Pearson 95% interval for the win probability and
the break-even win rate (mean cost) when losses are 0–2. Family = the four fill models on K25-dry, Holm.

## Then, only if time remains: (b)
Add 2025 Miami (needs a complete OpenF1 lap table) and check whether 2024 Polymarket events that list only some drivers can be
filled. Reported as data work; no new hypothesis.

## Amendments
(none yet)
