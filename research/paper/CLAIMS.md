# Claim ledger: paper.tex

Every number in the paper maps to the file below. Paths are relative to `review/`.

| Section / claim | Source |
|---|---|
| Abstract, §4.3: pool .25/.25/.5 = 0.968, −0.101 [−0.184, −0.023] vs Kalshi 1.069 (46 races) | round12/prerace12.json (M46), paper/exp/extra.json `baselines.46` |
| §4.1: DF4 vs B0 −0.109 [−0.211, −0.010], max-t p = .12 | round2/form/SUMMARY_CN.md |
| §4.1, Fig 2b: forgetting sweep, nested +0.020, sample decay H | paper/exp/forget.json |
| §4.2, Fig 2a: baselines on 46 and 82 races, pole winner 30/46, 49/82 | paper/exp/extra.json, round12/prerace12.json |
| §4.4, Fig 3: 131/231 within 1 SE, best .15/.50/.35 = 0.954, prior −best 0.013 [−0.022, +0.047], bootstrap mean weights, season optima, nested selection | round12/prerace12.json (GRID3, nested) |
| §5.1: MC 2026 causal 0.420 vs LORO 0.435 | round12/results12.json, round12/SUMMARY_CN.md |
| §5.5, Table 2, Fig 5: in-race log-loss differences, by phase, expert weights, full-distribution LL, clip sensitivity | round12/results12.json (`scores`, `weights`, `full`, `px_weights`), round12/adapt12.json |
| §6.1, Fig 7: Decision Model 1 +2.73 [−0.33, +5.90], slippage, ¼ Kelly, favourite baseline, heat map, 250 liquid contracts | round12/dec_pre12.json |
| §6.2, Fig 8a: Decision Model 2, claimed vs realised edge | round12/results12.json (`decision`, `heat_disagree`) |
| §7.1, Table 3, Fig 8b/9: gates × Kelly, Holm | paper/exp/gates.json (`gates`) |
| §7.2, Table 4: small-sample remedies, ramp, 1-SE | round12/adapt12.json |
| §8.1, Fig 6: favourite–longshot bias, pre-race and in-race | paper/exp/extra.json (`reliability`) |
| §8.2, Fig 10: time × price | paper/exp/gates.json (`time_price`) |
| §9.1, Table 5: rate ablation; 11.0% / 15.8% / −0.063 autocorrelation; Δ3 coefficient | round12/results12.json (`rate_ablation*`), round11/results.json, round11/SUMMARY_CN.md |
| §9.2: 2025→2026 market hazard +0.149; early leader win 83% vs ~45% | round10/SUMMARY_CN.md |
| §2.1: Kalshi fee formula | kalshi.com fee schedule PDF (web check, December 2026) |
| §1, §9.2: 2026 regulations | formula1.com 2026 rules explainer; fia.com (web check) |

## Open items for the authors

- `[MISSING: author names and affiliation]`
- Check each reference before submission. They are classic works, cited from memory with minimal metadata; none were invented. Web sources are marked "accessed".
- The gate and Kelly comparison is post hoc and exploratory. Pre-register it before claiming it holds.
