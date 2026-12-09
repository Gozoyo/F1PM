---
title: "From Forecasts to Positions: A Model-Based Trading System for Formula 1 Prediction Markets"
---

<div class="titleblock">
<div class="ptitle">From Forecasts to Positions: A Model-Based Trading System for Formula 1 Prediction Markets</div>
<div class="pauth">IDS598 Final Project · December 2026</div>
</div>

**Abstract.** We build and evaluate a complete, model-based system for trading Formula 1 race-winner contracts on Kalshi, a regulated prediction market. The system has four layers, each justified by evidence. (i) *Model*: a top-3 truncated Plackett–Luce ranking model for the pre-race horizon and a lap-by-lap Monte Carlo race simulator in-race, combined with the market price through a logarithmic opinion pool. (ii) *Trading window*: we compare seven decision times from before the weekend to in-race and locate the edge in the interval between qualifying and the start. (iii) *Position sizing*: a fee-adjusted Kelly criterion, shrunk for estimation error. (iv) *Risk management*: input, publication and trading gates, exposure caps, a rolling stop rule and an event freeze. Over the 22 races of 2026 the model ties the market on log loss overall (−0.013, 95% CI [−0.12, +0.10]); decomposing this result shows that its value comes from one specific mispricing. Kalshi under-prices the pole sitter after qualifying: across 46 races in 2025–2026 the pole won 30 times against 20.9 implied by prices (Poisson-binomial p = 0.003), including p = 0.029 in 2025, a season not used to form the hypothesis. The price does not correct before the start, and buying the pole just before lights-out earns +0.15 per $1 contract after fees (95% CI [+0.01, +0.27]). In a rolling backtest over all 46 races, with every parameter fitted on earlier races only, the full system turns $1,000 into $1,262 (+$5.71 per race, 95% CI [−1.64, +13.47]) with a maximum drawdown of 5.5%; the result is positive but not statistically significant, and close to zero in 2025 alone. Driver-form features, eleven tree-based models and tabular Q-learning add nothing measurable, and an ablation shows that the trading gates are the workflow component with the largest effect.

# 1. Introduction

Prediction markets aggregate dispersed information and are difficult to beat on average (Wolfers & Zitzewitz, 2004). A forecasting model is therefore useful to a trader only if three further questions are answered: *when* its forecasts disagree with the market for good reason, *how much* to stake when they do, and *how* to limit losses when the model is wrong. This paper builds a system that answers all three for Formula 1 (F1) winner markets and tests each answer on real prices.

F1 suits this exercise. The car explains most of the outcome (team effects account for roughly 88% of the variance in results; van Kesteren & Bergkamp, 2023), qualifying directly measures each car's pace at the circuit that weekend, and Kalshi lists race-winner contracts with public minute-level prices.

**Logic of the paper.** Each section answers the question raised by the previous one:

| Step | Question | Answer in this paper | Section |
|---|---|---|---|
| 1 | What should the model predict, and from what? | Winner and top-3 probabilities from grid slot, qualifying gap and team strength; in-race, from a physical race simulation | 3, 4 |
| 2 | Is it better than the market, and where? | Tied over a season; better exactly when the market under-prices the pole | 5 |
| 3 | When should we trade? | Between qualifying and the start, close to lights-out; not before the weekend, not during green-flag running | 6 |
| 4 | How much? | Fee-adjusted fractional Kelly with a per-race cap | 7 |
| 5 | How do we control losses? | Gates, caps, stop rule, event freeze | 8 |
| 6 | Does the organisation of the work matter? | The trading gates matter most; other roles are protective | 9 |
| 7 | How does it generalise across circuits and seasons? | Shared structure, partially pooled circuit parameters; a data plan | 10 |

**Contributions.** (1) A leakage-controlled forecasting pipeline at three horizons with name-blind inputs. (2) A decomposition that traces the model's advantage to a single, replicated market mispricing. (3) A formal, model-based decision rule linking probability, trading window, fee-adjusted Kelly sizing and risk gates, with a backtest of each layer. (4) An honest out-of-sample backtest of the complete system, negative results for richer features, tree ensembles and reinforcement learning, and an ablation of the workflow.

# 2. Problem setup and notation

**Contracts.** For race $r$ with field $\mathcal{D}_r$, contract $i$ pays \$1 if driver $i$ wins and \$0 otherwise. At time $t$ the market shows bid $b_{it}$, ask $a_{it}$ and mid $m_{it}=(a_{it}+b_{it})/2$. Kalshi charges a fee per contract of
$$\varphi(c) = 0.07\,c\,(1-c)$$
at execution price $c$ (rounded up to the cent in practice). The all-in cost of buying one YES contract at the ask is $k_{it} = a_{it} + \varphi(a_{it})$.

**Market-implied probability.** Mids sum to $1+v_t$ with overround $v_t\approx 0.10$–$0.15$. We remove it additively,
$$q_{it} = \frac{\max\!\big(0,\; m_{it} - v_t/n_t\big)}{\sum_j \max\!\big(0,\; m_{jt} - v_t/n_t\big)},$$
where $n_t$ is the number of listed drivers. Proportional normalisation $m_{it}/\sum_j m_{jt}$ leaves cars with no chance at about 1¢ and depresses favourites by about 10%, so any model that sharpens probabilities appears to "beat" it; additive de-vigging was more accurate than proportional in all 18 in-race test races and is our benchmark throughout.

**Forecasts and scoring.** A forecaster reports $p_{it}$ with $\sum_i p_{it}=1$. Accuracy is the winner log loss
$$L_r(p) = -\ln p_{w_r,t},$$
where $w_r$ is the winner; it is a strictly proper scoring rule, so a forecaster minimises expected loss only by reporting true beliefs. In-race, $L_r$ is averaged over minutes. We report differences $\Delta L = L(\text{model}) - L(\text{market})$, so negative values favour the model, with 95% confidence intervals from resampling races (the effective sample is the number of races, since each has one winner).

**Trader's objective.** With wealth $W$ and a fraction $f_{it}$ of wealth spent on contract $i$ at all-in cost $k_{it}$, wealth after settlement is $W\big(1 + f_{it}(\mathbb{1}\{w_r=i\}-k_{it})/k_{it}\big)$. The trader maximises expected log growth subject to risk constraints (Sections 7–8). Given a decision probability $\pi_{it}$, the expected profit per contract is
$$e_{it} = \pi_{it} - k_{it}. \qquad\qquad\text{(1)}$$

# 3. Data and as-of discipline

**Race data.** OpenF1 public API: lap times, positions, intervals, stints and tyre compounds, pit stops, race-control messages (flags, safety car (SC), virtual safety car (VSC), red flags), car telemetry, weather, qualifying results and the starting grid; 2023–2026, 92 Grands Prix (70 in 2023–2025 and 22 in 2026 up to Qatar).

**Market data.** Kalshi public API: hourly and minute candles (bid, ask, last) and trades for race-winner contracts in 2026 (22 races) and 2025 (24 races), and podium contracts for 2026 and 20 races of 2025. Kalshi listed no per-race F1 markets in 2023–2024.

**Training and validation by component.**

| Component | Training data | Validation |
|---|---|---|
| Pre-race ranking model | All earlier races from 2023 (expanding window) | Rolling origin, 82 races; 2026 vs market |
| In-race simulator | Earlier 2026 races plus 2023–2025 priors | Leave-one-race-out, 18 dry 2026 races; Austin locked hold-out |
| Market–model combination | Training races only | Nested selection inside leave-one-race-out |
| Pole-mispricing tests | 2026 forms the hypothesis | 2025 as an independent replication |
| Trading backtests | Parameters chosen on earlier races only | Rolling over 2025–2026; 2025 reported separately |

**Circuits.** The primary case study is Monza 2026; Austin 2026 is the secondary test, kept locked until the method was fixed; the season-wide analysis covers all 2026 races.

**As-of discipline.** Each forecast has a cut-off enforced by assertions: $T_0$ = start of first practice; $T_1$ = scheduled end of qualifying + 1 h; in-race, every whole minute. Data time-stamped after the cut-off are never used, and in-race states recomputed after truncating all later data must be identical (all checks pass). The models read no text and no driver names: replacing every driver and team by a random code changes no probability (maximum change 0.0), while swapping two drivers' grid slots moves their probabilities with the slots. One gap remains: OpenF1's official grid has no publication time, so the main results use qualifying order.

# 4. The forecasting model

## 4.1 Pre-race: top-3 truncated Plackett–Luce

Each driver has a strength
$$u_i = \beta_1 \log g_i + \beta_2\,\Delta_i + \beta_3\,\tau_i\;\big(+\,\beta_4\,\mathrm{DF4}_i\big), \qquad\qquad\text{(2)}$$
where $g_i$ is the grid slot, $\Delta_i$ the gap to pole in qualifying (seconds, capped at 5), $\tau_i$ a team top-3 rate shrunk toward 0.5 with four pseudo-results, and $\mathrm{DF4}_i$ an optional form index (exponentially weighted recent finishes, half-life four races). The finishing order is modelled as sequential choice from the remaining field $R_k$:
$$P(i_1,i_2,i_3\mid u) = \prod_{k=1}^{3}\frac{e^{u_{i_k}}}{\sum_{j\in R_k} e^{u_j}},\qquad R_1=\mathcal{D}_r,\; R_{k+1}=R_k\setminus\{i_k\}. \qquad\qquad\text{(3)}$$

Three properties make (3) suitable. The win probability is the first factor, a softmax, $P(i \text{ wins}) = e^{u_i}/\sum_j e^{u_j}$. The logarithm in $\log g_i$ makes the step from P1 to P2 worth far more than from P11 to P12, matching the importance of the run to the first corner. Truncation at three places discards the noisy midfield order: fitting the full order worsens winner log loss to 1.79. Sampling complete orders from (3) yields mutually consistent podium, top-5 and head-to-head probabilities.

Parameters are estimated by ridge-penalised maximum likelihood on standardised features,
$$\hat\beta = \arg\max_\beta \sum_{r<r^*}\log P\big(i^{(r)}_1,i^{(r)}_2,i^{(r)}_3\mid u^{(r)}(\beta)\big) - \tfrac{\lambda}{2}\lVert\beta\rVert^2,\qquad \lambda=1,$$
using only races $r$ before the target $r^*$, solved by damped Newton steps. Fitted standardised coefficients are stable across targets (for example $\hat\beta_1=-0.99$, $\hat\beta_2=-1.62$ for Monza and $-0.84$, $-1.86$ for Austin).

## 4.2 In-race: Monte Carlo race simulation

At minute $t$ the state is $s_t = (\text{positions}, \text{gaps}, \text{compound and tyre age}, \text{outstanding stop}, \text{track status}, \text{laps remaining})$. The simulator draws $N=5{,}000$ continuations and reports $p^{\text{MC}}_{it} = N^{-1}\sum_n \mathbb{1}\{\text{driver } i \text{ wins in path } n\}$. Within a path, the lap time of car $i$ on lap $\ell$ is
$$\text{lap}_{i\ell} = \mu_i + \gamma_{\text{fuel}}\,F_\ell + \delta_{c(i)}\,A_{i\ell} + \varepsilon_{i\ell},$$
with base pace $\mu_i$ shrunk toward qualifying pace, fuel effect $\gamma_{\text{fuel}}$ times remaining fuel $F_\ell$, compound-specific degradation $\delta_c$ times tyre age $A_{i\ell}$, and noise correlated within five-lap blocks. A car within 0.4 s of the car ahead passes according to a fitted overtaking model, otherwise it is held up. Cars owing a stop pit when it is advantageous, paying the green-flag or SC/VSC pit loss. Neutralisations and retirements arrive as per-lap hazards $h_{\text{SC}}, h_{\text{VSC}}, h_{\text{red}}, h_{\text{DNF}}$, the same hazard-rate mathematics used to price default-style contracts. Parameters come only from races before the target (for Monza: fuel 0.048 s/lap, green pit loss 21.2 s, SC/VSC pit loss 13.2 s, hazards 0.008/0.029/0.008/0.003 per lap).

## 4.3 Combining model and market

The market already aggregates much information, so the model should correct it rather than replace it (Benter, 1994). We combine them as a weighted product of experts,
$$\pi_{it} = \frac{q_{it}^{\,a}\;\big(p^{M}_{it}\big)^{b_{\phi(t)}}}{\sum_{j} q_{jt}^{\,a}\;\big(p^{M}_{jt}\big)^{b_{\phi(t)}}}, \qquad\qquad\text{(4)}$$
equivalently a multinomial logit in $\log q$ and $\log p^M$. Pre-race we use the parameter-free logarithmic pool $a=b=\tfrac12$, which cannot overfit. In-race (model "C1"), $a\approx 1$ and the model weight decays with race phase $\phi$: $b\approx 0.93$, 0.52 and 0.37 for the first 25%, middle 50% and last 25% of the race, plus 0.82 under neutralisation, consistent with the market progressively absorbing the fundamentals the simulator encodes.

## 4.4 Why the decision must be model-based

From (1), a trader who uses the market alone sets $\pi_{it}=q_{it}$. Because $q_{it}\le m_{it}\le a_{it} < k_{it}$,
$$e_{it}\big|_{\pi=q} = q_{it} - k_{it} < 0 \quad\text{for every } i,t,$$
so a market-only trader never has a positive expected trade. Any profitable decision needs a model term that disagrees with the market, and (4) makes that disagreement explicit: relative to the market, the log-odds of driver $i$ shift by $b\,\log(p^M_{it}/q_{it})$ (up to normalisation). Conversely, because the market is more accurate than the model in most windows (Section 5), the model enters as a correction with bounded weight rather than as a replacement.

# 5. Where the model has an edge

## 5.1 Model versus market over 2026

| Window | Races | Pool minus market (95% CI) |
|---|---|---|
| First half of 2026 | 11 | −0.13 [−0.25, −0.02] |
| Second half of 2026 | 11 | +0.11 |
| After Austin | 4 | +0.72 (base model alone) |
| Full 2026 season | 22 | −0.013 [−0.12, +0.10] |

The model gives the pole sitter 0.53 on average, about 0.09 more than the market. It therefore gains when the pole wins and loses heavily when the pole does not. Among 25 scenario splits two are strong after a permutation check (about 0.5 expected by chance), and both favour the market: the second half of the season (+0.37) and races in which the pole margin over P2 is below 0.15 s (+0.336 [+0.10, +0.62]).

![Log-loss difference (model minus market) by scenario split, 2026. Negative values favour the model.](round2/scenarios/scenario_splits.png)

## 5.2 The pole sitter is under-priced

Treat each race's pole price as the market's probability that the pole wins. If the market is calibrated, the number of pole wins $S=\sum_r X_r$ with $X_r\sim\text{Bernoulli}(q_{\text{pole},r})$ is Poisson-binomial, and the one-sided p-value is $\Pr(S\ge s_{\text{obs}})$.

| Sample | Pole wins | Implied by price | p |
|---|---|---|---|
| 2026 (hypothesis-forming) | 14 / 22 | 9.7 | 0.041 |
| 2025 (independent replication) | 16 / 24 | 11.2 | 0.029 |
| Pooled | 30 / 46 | 20.9 | 0.003 |

The mean pole mid is 0.480 [0.432, 0.527] at $T_1$ and 0.467 [0.419, 0.512] at lights-out (drift −0.014 [−0.031, +0.002]), against a realised win rate of 0.652. The second-placed starter is not under-priced (buying P2 lost −0.198 [−0.360, −0.021] per contract in 2025), and in podium markets the front row is only mildly under-priced (p = 0.022) with returns after fees near zero.

A post-hoc split by qualifying margin locates the effect: when the pole leads P2 by at least 0.15 s (23 races) the pole wins 0.87 against a mid of 0.52; below 0.15 s it wins 0.44 against 0.44. Two documented forces explain the pattern. The car dominates outcomes and qualifying measures the car; and bettors overweight small probabilities and underweight large ones (Snowberg & Wolfers, 2010), a favourite–longshot pattern present across Kalshi (Bürgi, Deng & Whelan, 2026). The market appears to price *who* is on pole more than *by how much*.

![Pole and P2 prices from T1 to the start (left; thin lines are realised win rates), P&L of buying at the ask after fees (centre), podium counts (right).](round4/pole/a1_price_path.png)

## 5.3 What did not add an edge

| Direction | Result |
|---|---|
| Driver form DF4 | −0.109 [−0.211, −0.010] vs base model, but max-t p = 0.12 and driven by one dominant driver |
| 23 other form, pace and long-run variants | None improve; practice long runs worsen (+0.15) |
| 11 tree and ranking models (XGBoost, random forest, histogram GBM, rankers, market-residual GBMs) | None beat DF4 (max-t p = 0.97); nested selection picks DF4 in all 22 races |
| In-race debris, overtaking mode, undercut response | Mechanisms real (yellow flag raises SC/VSC hazard 7–24×); win probabilities barely change |
| Stand-alone in-race models, incl. gradient-boosted market correction | All lose to or tie the market (+0.003 [−0.070, +0.118] for the GBM) |
| Tabular Q-learning trading policy | −0.41 [−2.81, +2.17] $/race; holds in 99.2% of decisions; +4.41 in-sample (overfits) |

With about 22 races and one winner per race per season, the effective sample is small; qualifying already summarises the dominant signal, and flexible learners mostly fit noise. For in-race decisions, the Monte Carlo simulator and Q-learning are tools for different jobs: the simulator estimates probabilities from race physics that 18 races could never teach a learner, while Q-learning must learn a policy from 17 training episodes. A transparent rule built on the simulator (trade its edge only in minutes 0–3) beat both an unrestricted edge rule (difference +17.14 [+1.18, +39.77] $/race, mostly one Monza trade) and Q-learning when the simulator was fitted leave-one-race-out; in the strictly chronological backtest of Section 6 this early-race profit disappears.

# 6. Choosing the trading window

The expected net edge of buying contract $i$ at time $t$ is
$$E_{it} = \mathbb{E}\big[\pi_{it} - a_{it} - \varphi(a_{it})\big] = \underbrace{(\pi_{it} - m_{it})}_{\text{information edge}} - \underbrace{\tfrac12(a_{it}-b_{it})}_{\text{half-spread}} - \underbrace{\varphi(a_{it})}_{\text{fee}}. \qquad\qquad\text{(5)}$$
A window is worth trading only if the information edge is positive on average and exceeds the half-spread plus fee. The three horizons differ in each term:

- **Before the weekend ($T_0$).** The model lacks its most informative input, the grid; the market knows which car suits the circuit. Market log loss at Austin was 1.450 against the model's 1.707: the information edge is negative.
- **Qualifying to start ($T_1$ to lights-out).** The information edge is the pole mispricing of Section 5.2, which does not decay before the start, while the half-spread on the pole falls from about 0.055 at $T_1$ (2025) to about 0.015 at the start, so for the pole contract (5) increases toward lights-out.
- **In-race.** Every stand-alone model loses to the market, and the market absorbs SC and red-flag information within about one minute. Only the first minutes after the start, when the market re-prices the opening lap, showed a (weak) edge.

**Backtest.** We applied the same rule (trade when $\pi_{it}-k_{it}>\delta$, $\delta=0.02$, flat $10 stakes) at each window, with three choices of $\pi$: the model alone, the pooled probability (4), and the market alone. All parameters are fitted on earlier races only; the in-race simulator is refitted chronologically, so in-race results cover 13 races after a five-race warm-up.

| Window | Pooled $\pi$ (4) | Model only | Market only |
|---|---|---|---|
| $T_0$ (72 h before; 2026 only) | weakly positive | loses | 0–2 bets |
| $T_1$ to 1 h before start | +2.8 to +4.6 $/race, all CIs include 0 | loses at every window | 0–2 bets |
| Lights-out | within the same range; lights-out minus start − 1 h: −0.15 [−1.43, +1.22] | loses | 0–2 bets |
| In-race minutes 0–3 (rolling fit) | −2.65 [−16.8, +14.7] | – | – |
| In-race, model only, any minute | – | **−20.6 [−33.8, −2.4]** | – |

![P&L per race of the same trading rule at each window, with the market-anchored (blue) and model-only (orange) probability. Left: pre-race windows, 46 races. Right: in-race windows; "expanding" refits the simulator on earlier races only, "LORO" leaves one race out and is not chronological.](round6/backtest/fig1_windows.png)

Three conclusions follow. First, the market-anchored probability is essential: the model alone loses money in every window, strongly so in-race, while the pooled probability is positive (though not significantly) in every pre-race window, confirming Section 4.4 from the other side. Second, the market alone almost never generates a trade, as (1) predicts. Third, the pre-race windows are statistically indistinguishable for the pooled rule; we choose lights-out because spreads are narrowest there and the pole mispricing has not decayed. In-race, the early-minutes edge found with leave-one-race-out fitting does not survive a strictly chronological fit, so the final strategy does not trade in-race.

# 7. Position sizing

## 7.1 Fee-adjusted Kelly

Spending a fraction $f$ of wealth on contracts with all-in cost $k$ buys $fW/k$ contracts. Expected log growth per race is
$$G(f) = \pi\,\log\!\Big(1 + f\,\frac{1-k}{k}\Big) + (1-\pi)\,\log(1-f).$$
Setting $G'(f)=0$ gives the fee-adjusted Kelly fraction
$$f^{*} = \frac{\pi - k}{1-k},\qquad k = a + \varphi(a), \qquad\qquad\text{(6)}$$
which is positive exactly when the net edge (1) is positive.

## 7.2 Why a fraction of Kelly

Kelly is optimal only if $\pi$ is known. Let the per-dollar return of a bet have mean $\mu$ and variance $s^2$; for small stakes $G(f)\approx f\mu - \tfrac12 f^2 s^2$, maximised at $f^*=\mu/s^2$. If the trader uses an unbiased estimate $\hat\mu$ with variance $\tau^2$ and stakes $f=\kappa\,\hat\mu/s^2$, then
$$\mathbb{E}\,G = \frac{\kappa\,\mu^2}{s^2} - \frac{\kappa^2(\mu^2+\tau^2)}{2 s^2},\qquad \kappa^{\text{opt}} = \frac{\mu^2}{\mu^2+\tau^2} < 1. \qquad\qquad\text{(7)}$$
The noisier the edge estimate relative to its size, the smaller the optimal fraction, and full Kelly ($\kappa=1$) has negative expected growth whenever $\tau^2>\mu^2$. Our edges are estimated from a few dozen races and the per-race $\pi$ is noisy, so we use quarter Kelly, $\kappa=1/4$, with a cap of $f_{\max}=5\%$ of wealth per race:
$$f_{it} = \min\!\big(\kappa\, f^*_{it},\; f_{\max}\big)\,\mathbb{1}\{f^*_{it}>0\}.$$

**Backtest.** At lights-out, without gates, over the 46 races in order:

| Sizing | Final wealth from $1,000 | Max drawdown | P(drawdown > 50%) | Note |
|---|---|---|---|---|
| Full Kelly, uncapped | $20,428 | 75% | 0.77 | $938 after the 24 races of 2025 |
| ¼ Kelly, 5% cap per race | $1,452 | 17.6% | 0 | |

![Wealth paths for six sizing rules without (left) and with (centre) a 5% per-race cap, and ex-post mean log growth against the Kelly fraction (right, in-sample).](round6/backtest/fig2_sizing.png)

Full Kelly's large final wealth is an artefact of a favourable 2026 sequence: it lost money in 2025, and in three of four resampled race orders it suffers a drawdown of more than half the bankroll. Equation (7) explains why. The ratio of realised to predicted edge is 1.83 [−0.15, +3.46], so the true edge is uncertain by a factor of several ($\tau^2$ is comparable to or larger than $\mu^2$), and $\kappa^{\text{opt}}$ is well below 1. With the cap, the growth-versus-fraction curve is flat, so the choice of quarter Kelly costs little growth while removing the risk of ruin.

# 8. Risk management

The size from Section 7 is multiplied by three gates, so the final position is
$$x_{it} = G^{\text{in}}_{r}\;G^{\text{pub}}_{r}\;G^{\text{trade}}_{it}\cdot f_{it}\,W_t, \qquad\qquad\text{(8)}$$
with indicator gates:

- $G^{\text{in}}_r=1$ if all inputs refer to the same race and cut-off, are hashed and time-stamped, and the official grid is confirmed (no unknown penalties).
- $G^{\text{pub}}_r=1$ if the rolling out-of-sample log loss of $\pi$ over the last $K$ races is not worse than the market's (the researcher's veto), and, for the pole rule, if the rolling gap between realised pole win rate and mean pole price over the last 10 races is at least 0.05 (a stop rule for a decaying anomaly).
- $G^{\text{trade}}_{it}=1$ if $\pi_{it}-k_{it}>\delta$ with $\delta=0.02$, the spread is at most 10¢, the time window is permitted (Section 6), and no event is active.

**Event freeze.** When a yellow flag or slow car appears, the hazard of a neutralisation jumps by a factor of 7–24 and the price moves within about a minute. Resting orders are cancelled because they would be filled mainly by counterparties who have already seen the event (adverse selection). Under SC, VSC, red flag or rain, no new positions are opened and positions are reviewed after three minutes. No trades are made in the final ten minutes, where prices near expiry are poorly calibrated (Moshrefi, 2026).

**Hedging.** Selling half a position after a 15-point gain leaves expected profit unchanged (−0.07 to −0.16 $/race, CI ±0.9) and reduces its standard deviation by 20–40%: it is a variance-reduction tool, not a source of return.

**Backtest of the complete system.** The full strategy enters at lights-out with quarter Kelly and all gates (in-race trading in minutes 0–3 is included for completeness).

| Strategy, $1,000 start | $ per race [95% CI] | Final wealth | Max drawdown |
|---|---|---|---|
| Full strategy, 46 races | +5.71 [−1.64, +13.47] | $1,262 | 5.5% |
| Full strategy, 2025 only | +2.04 [−6.04, +11.90] | – | – |
| Full strategy, 2026 only | +9.71 [−2.40, +21.87] | – | – |
| No gates, 46 races | +48.4 [+8.4, +95.5] | – | – |
| No gates, 2025 only | +3.9 [−17.7, +25.9] | – | – |

![Equity curves from $1,000 over 2025–2026 in race order: full strategy, no gates, market-only, and the full strategy with the non-chronological in-race model.](round6/backtest/fig4_equity.png){width=80%}

![Drawdown of the strategies in the equity figure.](round6/backtest/fig5_drawdown.png){width=70%}

Removing the gates raises mean profit in this sample, but the gain is driven by 2026 and about half of it comes from four pole bets that all won; in 2025 the ungated strategy is indistinguishable from zero. The gates trade expected profit in a lucky sample for protection in an unlucky one.

**What each overlay does.** No single overlay changes mean profit significantly; each acts on risk:

| Overlay removed | Effect |
|---|---|
| Researcher veto | Max drawdown rises from 5.5% to 13.2% |
| Half-sell hedge at +15 points | Max drawdown rises to 9.3% |
| 2% per-contract cap (kept vs removed) | Costs −3.15 [−8.3, +1.6] $/race, mostly by shrinking four winning pole bets |
| Pole stop rule, last-10-minute ban, in-race veto | Never bound in these races |

**Sensitivity.** Across $\delta\in\{0, 0.02, 0.05\}$, spread caps of 5¢, 10¢ or none, and pole margins of 0.10, 0.15 or 0.20 s, results move by at most ±$2.5 per race; the spread cap never binds at lights-out. The base values happen to be the best of these, but they were set on the same data, so this is in-sample.

**In-sample caveat.** The threshold $\delta$, the spread cap, the pool weight, the Kelly fraction, the caps, the trading windows and the 0.15 s margin were fixed in earlier analyses of 2025–2026. The 2025 results are therefore a cleaner test only of the model's own bets, not of the pole rule.

## 8.1 The resulting strategy

| Horizon | Action | Evidence |
|---|---|---|
| Before the weekend ($T_0$) | No trade | Market more accurate |
| Lights-out (after qualifying) | Trade the pooled probability when the gates pass, limit orders; quarter Kelly; 5% cap | Pole mispricing replicated in 2025; full system +5.71 $/race [−1.64, +13.47], drawdown 5.5% |
| Start to +3 min | No new positions (paper only) | Early-race edge does not survive a chronological fit |
| Green-flag running | No new positions; optional half-sell hedge | All stand-alone in-race models lose to market |
| Yellow flag / slow car | Cancel resting orders | Signals lead SC declaration by ≈30 s in 86% of cases |
| SC, VSC, red flag, rain | Freeze; review after 3 min | Market re-prices in ≈1 min; no profitable event rule after fees |
| Final 10 minutes | No trade | Near-expiry miscalibration |

# 9. The 6 + 1 workflow and its value

The system is organised as six specialist roles and one decision-maker: (1) telemetry analyst (qualifying gaps, pace), (2) race strategist (pit loss, hazards, event triggers), (3) journalist (official facts with timestamps, such as grid penalties), (4) forecasting researcher (validation, rolling monitoring, veto), (5) simulation engine (probabilities), (6) trading analyst (edge, spread, sizing), and (7) the boss, who applies the gates of (8). In the final pipeline no component calls a language model: every role runs as Python code or a scripted rule, and the final decision is human. AI assistants acted as an offline research team that wrote and audited the code.

We re-ran the strategy with one role removed at a time. Values are the full pipeline's P&L per race minus the ablated version's ($1,000 bankroll), so positive means the role helped.

| Role removed | What is lost | Pre-race, 46 races | In-race, 18 races |
|---|---|---|---|
| (none: full pipeline) | – | +10.97 [+1.79, +21.09] per race | – |
| 6 Trading analyst | Fee margin, spread cap, Kelly sizing | **+9.49 [+3.45, +16.02]** | −0.02 [−5.95, +5.00] |
| 7 Boss | All gates; bet the model every race | +4.77 [−4.77, +15.41] | +18.03 [+1.49, +42.15]; +7.99 [−0.64, +18.13] excl. Monza |
| 4 Researcher | Rolling monitor and veto | +2.15 [−2.79, +7.31] | 0 (veto never fired) |
| 3 Journalist | Official grid (qualifying order used instead) | +1.22 [−1.63, +4.13]; log loss +0.013 | – |
| 2 Strategist | Event freeze | – | −0.43 [−1.00, −0.04] |

(The in-race column uses the leave-one-race-out simulator of Section 5.3; under the chronological fit of Section 6 the early-race profit, and with it the in-race value of the boss's gates, disappears.) The workflow adds value mainly through discipline at the point of trading. The trading analyst's gates are the only role with a strong pre-race effect, because they stop the system paying spread and fees on thin edges; the boss's gates matter in-race by confining trading to the opening minutes. The researcher's and journalist's effects are too small to detect in 46 races; their value is protective against rarer events (a decaying model, an unseen grid penalty). The event freeze cost about $8 over 18 races; we keep it as protection against tail losses.

# 10. Circuits and future seasons

**Circuit strategy.** The ranking structure is shared across circuits; circuit parameters are partially pooled. Over 70 races in 2023–2025 the grid slope is 1.86 (SE 0.10) with a between-circuit SD of only 0.24; shrunk estimates are 1.87 for Monza and 1.76 for Austin, a difference below either standard error. In-race, only green-flag pit loss differs clearly (Monza 4–5 s more than Austin every year). Formally, for circuit $c$,
$$\beta_{1,c} = \beta_1 + \eta_c,\qquad \eta_c\sim\mathcal{N}(0,\sigma_\eta^2),$$
and likewise for pit loss and hazards, so circuits with little data borrow strength from the rest. Fully separate circuit models are infeasible with one race per circuit per year. This is the hierarchical structure of Dixon–Coles-type models (Dixon & Coles, 1997).

**Data for each new season.**

| Source | Data | Used for | Gap and fix |
|---|---|---|---|
| OpenF1 sessions, meetings | Schedule, circuit | Cut-offs $T_0$, $T_1$ | Scheduled, not actual, times; record actual times |
| OpenF1 results, laps | Qualifying times, positions, lap times | Grid and gap (pre-race); pace (in-race) | Sprint results rebuilt from laps; use official classification |
| OpenF1 starting grid | Official grid | Grid penalties | No publication time; use FIA "Final Starting Grid" documents |
| OpenF1 position, intervals | Running order, gaps | In-race state | – |
| OpenF1 stints, pit | Compounds, tyre age, stops | Degradation, pit loss | Mark in- and out-laps explicitly |
| OpenF1 race control | Flags, SC/VSC/red | Hazards; freeze and cancel triggers | – |
| OpenF1 car data, weather | Speed, throttle, rain flag | Slow-car signal; rain stop | No wet-pace model; add wetness and wet-tyre stints |
| Kalshi markets, candles, trades | Bid/ask/last, trade prints | Benchmark and backtests | No order-book depth; record depth and own limit-order fills |

**Season update procedure.** Before the season, refit (2) on all races to date and the in-race parameters by circuit with pooling, down-weighting seasons before major regulation changes. Each weekend, freeze and hash inputs at $T_0$ and $T_1$, confirm the grid, compute $\pi$ and the gates, and log orders before the start. After each race, update the researcher's monitors and the pole-rule stop statistic. The most valuable new data are order-book depth with our own fills (to measure real execution costs) and FIA documents (time-stamped penalties).

# 11. Limitations

- About 22 races per season: the pole result is significant only when two seasons are pooled, and each single-year P&L interval includes zero.
- The 0.15 s margin split was found after seeing 2026 data; 2025 results are the cleaner test.
- Backtests assume fills at quoted prices without depth; limit-order queue position is not simulated.
- Mispricings vary over time (Bürgi, Deng & Whelan, 2026) and may shrink once exploited.
- The official grid lacks a publication timestamp; sprint classifications were reconstructed.

**Analysis status.** Protocols were written before computing statistics for the 2025 replication, the tree-model comparison, the Q-learning comparison, the role ablation and the trading backtests. The 0.15 s margin split, the scenario splits of Section 5.1 and the first-minutes in-race result are exploratory.

# 12. Conclusion

A forecasting model creates value for a prediction-market trader only when it is embedded in a decision system. Built step by step, such a system for F1 winner markets is simple: a name-blind ranking model anchored on the market price; a single trading window just before the start, where the market under-prices pole sitters and spreads are narrow; fee-adjusted fractional Kelly stakes; and gates that refuse thin, stale or event-exposed trades. Each layer is supported by evidence of a different kind: the model by out-of-sample log loss, the window by the decomposition (5), the sizing by (7) and the drawdown of full Kelly, and the gates by the risk they remove. The complete system is profitable in backtest but not significantly so, which is the expected outcome against a liquid market with a small sample of races; its one robust ingredient is the pole mispricing, replicated in an independent season. Complexity beyond this, in features, learners or reinforcement learning, did not help.

**Data and code availability.** All inputs are public (OpenF1 and Kalshi public APIs). Raw files are listed with SHA-256 hashes in the project manifest, and one command reproduces every number.

**Use of AI tools.** An AI coding assistant wrote analysis code and drafted text under the authors' direction; it was not used as a forecaster, and model inputs contain no text or names. The authors checked reported numbers against the result files and take responsibility for the content.

# References

- Benter, W. (1994). Computer-based horse race handicapping and wagering systems: a report. In *Efficiency of Racetrack Betting Markets*.
- Bürgi, C., Deng, W., & Whelan, K. (2026). Makers and takers: the economics of the Kalshi prediction market. GWU Working Paper 2026-001.
- Dixon, M. J., & Coles, S. G. (1997). Modelling association football scores and inefficiencies in the football betting market. *Applied Statistics*, 46(2).
- Moshrefi (2026). Prices, probabilities, and parlays [Kalshi sports markets]. arXiv 2607.14430.
- Snowberg, E., & Wolfers, J. (2010). Explaining the favorite–longshot bias: is it risk-love or misperceptions? NBER Working Paper 15923.
- van Kesteren, E.-J., & Bergkamp, T. (2023). Bayesian analysis of Formula One race results: disentangling driver skill and constructor advantage. arXiv 2203.08489.
- Wolfers, J., & Zitzewitz, E. (2004). Prediction markets. *Journal of Economic Perspectives*, 18(2).
