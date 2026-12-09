# Exp 2 protocol: three in-race mechanisms on engine A3 (written 2026-12-01 before any run)

Base = copy of `inrace_v3/arms/A/mc_a.py` (`mc_m.py`), A3 state and engine, constants `arms/A/hyp.json` unchanged, N = 2000 paths, seed 598. Each mechanism is a switch. With all switches off the engine must reproduce A3 exactly (asserted against arms/A/preds.pkl).

Everything used at minute T has a timestamp <= T. Truncation test (`M.truncate`) every 10th minute in every run, all switches on.

## Mechanisms (all parameters fitted on 2023-25, no winner labels)
**M1 incidents.** Category at T from race control: DY (double yellow active), Y (yellow active), R (yellow cleared < 90 s ago, or stopped / debris / recovery message < 120 s ago), I (incident noted < 120 s ago), 0 none. Active = not cleared by `CLEAR IN TRACK SECTOR k` / `TRACK CLEAR`, max 180 s. SC, VSC, RED hazard multipliers for the current lap and the next lap = (event rate in the window | category) / (overall green rate), shrunk with 20 pseudo-laps at the overall rate. Overtaking suppression: logit shift of the pass probability in Y/DY during the current lap, from 2023-25 pairs.
**M2 overtake mode.** Pass rows: B directly behind A, gap < 1.5 s at the line, green, no stops; passed at the next line. Logistic: pace difference + [gap < 1 & DRS on] + [gap < 1 & DRS off] + circuit effect (partially pooled; tau by leave-one-year-out among 0, .2, .4, .8). In the simulation P(pass) = logistic((adv - pas)/ps + gamma z), z = centred fitted shift. DRS / OVERTAKE ENABLED / DISABLED from race control up to T; a fresh start or restart disables it for the first lap; SC and red restarts disable it for one lap in simulated futures; an active yellow disables it for the current lap. 2026 uses the DRS coefficients of 2023-25 (transfer assumption, not fitted on 2026).
**M3 undercut and response.** (i) cover: when the car directly behind (< 6 s) stops on lap n, the car ahead gets an extra logit on its stop hazard on laps n+1 and n+2: c0(lag) + c1 gap + c2 age/NL (ridge 1, offset = A3 stop model), fitted on green stops 2023-25. (ii) out-lap: residual of laps with tyre age 1-3 against the linear wear model, and empirical scatter of the green pit loss (so an undercut can succeed or fail).

## Choice of constants: 2023-25 only, leave-one-year-out, every 6th minute, N = 1000
Grid: M1 eta in {.5, 1} (power on multipliers) x suppression on/off; M2 gamma in {.5, 1} x track factor on/off; M3 cover only, out-lap only, both. Per mechanism the lowest mean winner log loss. `M123` = all three with the chosen constants; `MSEL` = only those that improved 2023-25 log loss. Constants frozen in `chosen.json` before any 2026 scoring.

## Scoring (18 dry 2026 races, LORO, panel and evaluate.py of inrace_v3)
Variants: A3 (base), A3+M1, A3+M2, A3+M3, M123, MSEL; each alone, and C1now-blended (arms/C `select/apply`, weights inner LORO). Primary metric: mean winner log loss vs `mkt_add`; and **vs the matching A3 run (paired, race bootstrap 95% CI)** to decide helps / hurts / neutral: helps = CI of the paired difference below 0, hurts = above 0, otherwise neutral.
Situation breakdown (minutes, flags not exclusive): SC/VSC/RED; alert (green, yellow/incident message <= 180 s ago); pit window (green, a top-6 running car entered the pits <= 180 s ago); close battle (green, P1-P2 gap < 1 s); calm green (none of these).
Austin: opened exactly once, after everything above is frozen, all variants listed above trained on the 18 races. Austin was already opened once in inrace_v3 for other methods (disclosed), it is a hold-out for these mechanisms only.
Any later addition is labelled post-hoc.
