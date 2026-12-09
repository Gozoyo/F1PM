# Human–AI Disclosure (Final Project)

Course policy (HW2 brief): *"Announce and attach AI dialogues/links if you are using it."* This file is that announcement for the whole final project: the paper, the code in this repository, and the supporting documents.

## 1. Tools used

| Tool | Used for |
|---|---|
| **Claude (Anthropic)** in the Claude desktop app (Code tab, project threads) on the student's PC | Data fetching scripts, all models and experiments in `research/round2`–`round12` and `research/paper/exp`, figures (`make_figs.py`), Chinese round reports (`SUMMARY_CN.md`), and the English draft (`paper.tex`) |
| Assembling this repository (`run_final.py`, `ARCHITECTURE.md`, `HW2_vs_FINAL.md`, this file), done by Claude at the student's request on 2026-12-09 | Packaging and documentation only; no model was changed |
| *(earlier homework, for completeness)* Google Antigravity Agent | Used in HW1; see the HW1 report, §7. Not used for this paper |

**Dialogue links / transcripts:**
- Claude project thread: https://claude.ai/code/project/chan_01Lwd8jKMxSeXb1ZDjZVfpQ8?thread=cmsg_01Lwd8jKMxSeXb1ZDjZVfpQ81nMCVfKMjfncuf8osnEkBM (private to the author's account; a shared copy or an exported transcript can be provided on request)

The conversation ran in early December 2026 (the round-5 protocol is dated 2026-12-02; the last figure revision was on 2026-12-08). It spans research rounds 2–12, then the paper and figure revisions.

## 2. Who decided what

**The student set the research direction and made the modelling decisions.** Each item below was asked for or approved by the student in the chat.

- **Research questions and scope.** Beat Kalshi's F1 winner prices before and during the race, using public data only. No real trading and no account actions.
- **Local, within-season models.** Each season gets its own model rather than one cross-season model, because the rules change every year.
- **In-race structure.** Combine Monte Carlo, race survival, market survival and additive de-vigging, and give each view the phase of the race it is best at. Adjust their influence by race phase, use ridge shrinkage towards the market, and keep MC as an auxiliary reference.
- **Questioning the logistic recalibration.** The student questioned why the in-race forecast ended up as a logistic recalibration. This led to the phase-wise fusion and the phase-expert analysis (§5 of the paper).
- **What to keep in the paper.** Keep the price-change-rate ablation as a reported null result. Keep the decision-model heat maps.
- **Small samples.** The student raised the small-sample problem. The remedies tested in §7.2 (ridge, the one-SE rule, stake ramp-up) came out of that discussion.
- **Paper outline.** The student gave the nine-part narrative and requested the extra analyses:
  - a forgetting factor for DF4;
  - a comparison of consistency gates and Kelly sizing;
  - return, volatility, drawdown and Sharpe by time × price.
- **Figure review.** The student asked for Figure 1 to be redrawn and Figure 5 to be clarified.

**Claude implemented, ran and drafted under that direction.**
- Wrote and ran every script: data pulls from OpenF1 and Kalshi public endpoints, models, bootstrap evaluation, experiments and figures.
- Proposed technical choices that the student then reviewed. These included:
  - the additive de-vig benchmark;
  - race-block bootstrap with Holm correction;
  - landmark discrete-time hazard;
  - cloglog fusion with ridge towards the market;
  - exponential-weights phase experts;
  - liquidity gate;
  - the one-SE rule for λ.
- Reported negative results alongside positive ones. Examples: race survival and MC alone are worse than the market; learning the pool weights from data does worse than a fixed prior; the rate features add nothing.
- Searched the literature and official documentation (for example, the Kalshi fee schedule and the 2026 F1 regulations) and offered methodological suggestions.
- Drafted the Chinese round reports and the English paper text.

## 3. Safeguards against AI errors

- **Number tracing.** Every number in the paper is listed in `CLAIMS.md` with its source results file. Before delivery the paper was re-checked against those files. Two sentences without a traceable source were deleted, and one wrong claim about the late phase was corrected.
- **No invented citations.** References are classic, well-known works or official documentation (Kalshi fee schedule, OpenF1, FIA / Formula 1 rules). They were not checked against their publishers. The authors must verify each one before submission.
- **Out-of-sample discipline.**
  - Every fit uses earlier races only.
  - Protocols for rounds 5, 7, 8 and 9 (`roundN/PROTOCOL.md`) were written before results were computed.
  - Post hoc analyses are labelled as exploratory in the paper. The main example is the MC-agreement gate.
- **Write guards.** Each script can only write inside its own folder. HW files were never modified by the AI.
- **Untraceable inputs excluded.** HW2 Stage 100.5 agent hand-offs that were free-text LLM prose with untraceable numbers were not used as model inputs.

## 4. Author's statement

Author's statement (Zhengyue Guo): I provided the thinking, guidance and ideas behind the project: what to ask, which models to combine, and how to judge them. The AI processed the data, ran the experiments, searched the literature and offered suggestions. I reviewed its results, questioned choices I found unconvincing, and decided what went into the final model and the report.

## 5. Relation to the AI use in HW2

HW2 used LLM specialist agents (six specialists and a Final Manager) to collect evidence and draft hand-offs; see `HW/HW2` and the HW2 stage report, §4. In the final project LLM agents no longer produce model inputs. The 6+1 agents are data components defined by code, and the AI acted as the programmer and analyst under the student's direction. See `HW2_vs_FINAL.md`.

## 6. Where the AI-generated material is

| Material | Location |
|---|---|
| Experiment code and outputs | `research/round2` … `research/round12`, `research/paper/exp` |
| Figures | `research/paper/figs` (generated by `research/paper/make_figs.py`) |
| Round reports (Chinese) | `research/roundN/SUMMARY_CN.md` |
| Paper draft | `research/paper/paper.tex`, `paper.pdf` |
| Claim ledger | `research/paper/CLAIMS.md` |
| Reproduction script and docs | `run_final.py`, `README.md`, `ARCHITECTURE.md`, `HW2_vs_FINAL.md` |
