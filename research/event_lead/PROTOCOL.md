# Event-lead protocol (written 2026-12-01, before any result of this study was computed)

Known beforehand (contamination): inrace_v3/SUMMARY_CN.md and arms/E/README_CN.md, i.e. the 37-event minute-level study (SC/RED market half-moved within about 1 min, VSC about 4 min; arm E's score not tradable). The 2026 events are therefore not a fresh sample for Part 3. Before writing this file I only looked at race_control message vocabulary counts and API response formats.

## Data
- OpenF1 historical API, all 2023-2026 Race sessions (not sprints) already run and not cancelled. Kalshi KXF1RACE trades with created_time (microseconds): /historical/trades before the cutoff 2026-10-02, /markets/trades after.
- Throttle: OpenF1 2.1 s between calls (its anonymous limit is 30/min), Kalshi 0.42 s; retry on 429/5xx. Everything is written under event_lead/ only (model caches redirected here). No orders.
- car_data: server filter speed<60, whole race (first lap start to chequered flag), so controls are a census, not a sample (replaces the +-5 min fetch by driver). Raw rows are reduced to slow episodes; raw not kept.
- Race window: T0 = median lap-1 start; end = CHEQUERED FLAG message.
- Austin 2026 (UNIS) stays locked for the in-race model (core/panel.py refuses it; the flag is reserved for its one final run), so it is in Parts 1, 2, 4 but not in Part 3.

## Events
Status track from race_control: 'SAFETY CAR DEPLOYED' -> SC, 'VSC DEPLOYED'/'VIRTUAL SAFETY CAR DEPLOYED' -> VSC, message starting 'RED FLAG' -> RED; GREEN at 'TRACK CLEAR' (after RED: PIT EXIT OPEN after a restart procedure, or a lap under 2 x best lap), as inrace_mc.status_track. Events = every transition into SC/VSC/RED inside the race window. Primary set: declared from GREEN. Escalations (SC->RED, VSC->SC, ...) reported separately. Declaration time = message timestamp (1 s resolution).
Look-back window of an event: [max(t-300, T0, last return to GREEN), t).

## Part 1 signals (first causal timestamp)
- a1 YELLOW (sector), a2 DOUBLE YELLOW (sector), a3 'STOPPED', a4 INCIDENT noted/investigated (not track limits / pit lane / speeding / false start), a5 DEBRIS / RECOVERY VEHICLE / MARSHALS ON TRACK / OFF TRACK, a6 rain/grip: 'RISK OF RAIN', 'SLIPPERY', 'LOW GRIP', 'RAIN'.
- b slow car: car_data speed<60 continuously >=5 s (sample gap <=2 s); fires 5 s after the episode starts. Not inside [entry-15 s, exit+15 s] of a /pit row of that car, not before T0+90 s, not for races without pit data. Post-hoc pit times stand in for a live geofence (slightly optimistic).
- c1 interval feed silent: car emitted at least 5 rows, others still emit, silence 30 s (leader/pit excluded); c2 lap overdue: elapsed time in lap > median of own last 3 green laps + 20 s, no pit row touching that lap; fires at that moment.
- d1 weather rainfall 0->1; d2 team_radio timestamps: count in 60 s >= 3 (count only).

Report per signal: share of primary events preceded by at least one firing in the look-back window; also within 120 s and 60 s; lead = t - FIRST firing within the 120 s look-back (headline) and 300 s; median, IQR. Alarms of the same signal within 60 s of the previous one are merged.
False-alarm rate: merged firings per hour in control time = GREEN race time with no event within the next 5 min. Also share of non-overlapping 5-min control windows containing a firing, and precision = share of green firings followed by an event within 120 s. Race-block bootstrap CIs (B=2000, seed 598).

Hazard model: 10 s grid over GREEN time; y = event in (t, t+120]; features = each signal fired in the last 60 s and in the last 60-180 s, number of cars currently stopped (capped at 2), lap-1-3 flag, race fraction, wet flag (rainfall on). Logistic regression, L2 C=1, standardised, leave-one-season-out. AUC (race-bootstrap CI), Brier vs base rate, calibration by decile and slope. Also with all signals delayed 5 s (live latency): that is the deployable figure. Ablation: constant, race_control only, car data only.

## Part 2 market timing (2026, all events incl. UNIS, BAH, CAN, BRAZ)
Mid proxy from trades: mean of the last taker-buy-YES print and the last taker-sell print (carry forward). Base = value at t-120 s; end = t+600 s. Affected = |end-base| >= 3 c, plus a trade within the previous 30 min. Share of move done by time s: sum sign*(p(s)-base)/sum|end-base| pooled and event median, at s = t-60, -30, -10, 0, +5, +10, +30, +60, +120, +300. Benchmark: the same at random GREEN control times (no event within 10 min after; 5 per race, seed 598). Placebo: |move| in [-60,0) against controls.
First lead signal = first firing of {a1,a2,a3,a5,b,c2} in the 120 s before t. Delay from it to the first trade >= 3 c beyond the pre-signal mid in the final direction; share of events where that trade is before the declaration.

## Part 3 table
Model: A3 engine (arms/A/mc_a.py, sim_b, hyp.json), structural parameters fitted LORO on the other 17 dry races + 2023-25, NS=2000, fixed seed. At each whole minute of each of 18 dry races: base p, p(SC declared now), p(VSC declared now): state with stat set to SC/VSC, el=0, opp=True (the engine's cheap-stop rule for a just-declared neutralisation). Table delta (primary): model delta transplanted onto the market: q = softmax(log mkt_add + log(p_ev/p_base)); delta = q - mkt_add. Raw model delta secondary. The C1now blend is not used for the table because its neutral terms are fitted on post-event data and it only re-weights a model level.
Used row: last whole minute <= declaration time - 1 s (causal).
Accuracy: GREEN->SC/VSC events, drivers with mkt_add>=2% or |delta|>=1c: Pearson/Spearman correlation and sign agreement of delta with the mid-proxy move from t-1 s to t+600 s (candle mid as cross-check), slope; for SC, VSC, and both; race-bootstrap CI. Table column = actual event type.
Trading rule: trade drivers with |delta|>=3 c (primary; 2 and 5 c sensitivity) in the direction of delta (YES if up, NO if down). Entry at (i) declaration+5 s, (ii) first lead alarm+5 s for EVERY alarm including false ones, (iii) hazard model crossing 0.30 (trained on 2023-25, scored on 2026)+5 s incl. false ones, (iv) oracle: first lead signal of real events only (not attainable; upper bound). At a signal the event type is unknown: delta = wSC*SC+wVSC*VSC with the 2023-25 green-event mix. Position closes at entry+600 s, one open position per driver at a time.
Fills: entry at the first taker print on our side at/after the entry time within 60 s, else the next 1-min candle ask / 1-bid; exit at the first opposite-side print within 120 s, else candle bid. Price in [.02,.98]. Fee 0.07 P(1-P) per contract on both legs, unrounded; 1 contract, result in cents per contract; no size limit modelled. Sensitivity: candle quotes only, extra 1 c slippage per leg, latencies 0/2/10/30 s.
CI: race-block bootstrap, B=10000, seed 598, percentile. Decision rule: 'survives fees' only if the CI lower bound > 0 for a pre-registered primary row (i)-(iii), 3 c.
Latency: OpenF1 live is 3-5 s behind the source (assumption, not measurable from historical data); 5 s assumed, order time neglected. Historical timestamps do not prove live availability.

## Part 4 rain
Races with any INTERMEDIATE/WET stint or rainfall=1 in the race window. First inter stop = pit entry of the first stint on INTERMEDIATE/WET with lap_start>1 when the race was dry before. Lead = that - first rainfall 0->1 (in the 30 min before); track-temp trigger = drop >= 2.0 C from the maximum of the previous 10 min. False alarms: rainfall onset or temp trigger with no inter stop within 15 min, per hour over all dry races. Market: mid-proxy path of the pre-onset favourite and max |move| of the top-5 drivers from rain flag to first inter stop and to +10 min (2026).

## Reporting
All failures with exact error text. Any deviation listed in SUMMARY_CN.md.
