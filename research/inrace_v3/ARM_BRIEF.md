# Shared rules for every arm (read PROTOCOL.md first, it is binding)

Folder: C:\Users\gzy\Desktop\26Fall\IDS598\review\inrace_v3. You own ONLY `arms/<your letter>/`. Do not edit anything else (core/, other arms, cache/ is written by code only, anything outside inrace_v3). Windows, use Git Bash + `python -X utf8` (3.12; numpy, pandas, scipy, sklearn 1.8, xgboost 3.4.1 installed; install nothing). No browser, no windows, no logins, no network, no orders. Do not spawn agents. Fixed seeds. Set OPENBLAS/OMP/MKL_NUM_THREADS=1 before numpy import in multiprocess scripts; at most 5 worker processes (several arms share 20 threads). Foreground commands time out at 10 min: run long jobs with run_in_background and wait for completion.

**Austin (UNIS) is locked**: never set INRACE_ALLOW_AUSTIN, never open review/austin UNIS raw files, results, csv, json, png, logs or review/local_model README/inrace_trades. Your code must still work for test code 'UNIS' when the coordinator runs it (generic code, no hard-coded list of codes).

Causality: everything used at minute T must be time-stamped <= T. Include a truncation test (`M.truncate`, or your own) on at least 3 races, report it. Never use session_result of the predicted race.

Core API (`sys.path.insert(0, '<v3>/core')`):
- `import panel as Q`: `Q.races()` = 18 evaluation codes; `Q.load(c)` -> dict with G (minute epochs), AC (acronyms), DN (car numbers), NL, w (winner col), bid, ask, mid, pm (proportional de-vig), pa (additive de-vig = decisive benchmark mkt_add), lap, frac, phase(0/1/2), stat ('GREEN','SC','VSC','RED'), neutral; all (minutes, drivers). `Q.market_hist(c, secs)` = pa computed at G - secs. `Q.loadX(c)` = race inputs X for `Q.M` (local_model/inrace_mc.py: read it: load, state, simulate, fit, truncate, stat_at, green_laps...).
- `core/hist.py`: `list_races()`, `loadX(id)` = 2023-25 races in the same X structure (X['w'] winner col, no Kalshi, fp empty; 2023-25 keys: wet share, ok).
- baseline: `arms/baseline/method.py` `v2(train, c)`, `v2_single_loro(train, test)` (cached; all 18 LORO v2 predictions are already in cache), and `arms/baseline/preds.pkl` {variant:{code:P}}.
- `python -X utf8 core/evaluate.py arms/<X> 5` runs LORO on your `method.py` and writes results.json and preds.pkl (the only scorer). `method.py`: `VARIANTS`, `predict(train_codes, test_code) -> {variant: P}`; P rows sum to 1, strictly positive (floor about 1e-5 then renormalise).
Baselines (18 races, mean LL): market .7056, mkt_add .6238, mkt_pow .6298, v2 .8427, benter .5773, benter_add .5745, log_pool_add .6358.

Discipline: pre-declare your variants (keep the list short, max ~6) at the top of method.py BEFORE scoring and report every variant you scored, including bad ones. All fitting/hyper-parameters from training races (inner LORO) or 2023-25 only. Never tune by looking at the LORO score of the evaluation races; if you fix a genuine bug after scoring, say so. Only 18 winners: use few parameters, ridge toward sensible priors (e.g. market weight 1, model weight 0).

Deliverables in arms/<X>/: method.py, results.json (by evaluate.py), preds.pkl, README_CN.md (Chinese, short: idea, what was done, result table vs market and mkt_add with CI, by phase and status, trading, honest limits, 已知问题). Final message to the coordinator (English, under 350 words): variants and numbers, what failed with exact errors, leakage tests, the largest remaining failure.
