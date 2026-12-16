**Review report: "What Can Online Operator Learning Add? The Value of Information, Measured with a Budget-Fair Audit and an Exactly Solvable Laboratory" (IEEE CEC 2027, anonymous)**

**A. Claimed contributions**

The paper argues that the only thing online operator learning can add over the best offline competitor with the same actions is the value of the information the run reveals. It audits learners against an "information ladder": validated schedule, offline state-feedback policy pi(t,i), Bayes-optimal B*, and an oracle that knows the hidden variable. It defines two estimands: potential Phi = I - C and efficiency (L - C)/Phi. The ladder is computed exactly in an RLS_1/RLS_2 hyper-heuristic on LeadingOnes with a hidden per-run quality q in {0.3, 1, 3}. The audit is then applied to DE (strategy selection, parameter control, two-segment two-sided potential), to scheduling and to ALNS. A probe-then-commit DE learner recovers a hidden BBOB function label.

**B. Novelty audit**

**C1. Information-ladder audit and the estimands potential/efficiency.**
- *What is known:*
  - Comparing adaptive control with offline-tuned static or dynamic baselines is established: Francesca et al., EvoCOP 2011 [13]; Yuan et al., LION 2014 [14]; Karafotias et al., IEEE TEVC 2015 [12].
  - Switching potential relative to a per-instance or virtual best was quantified by Vermetten et al. (GECCO 2019, 2020) [26, 27].
  - Algorithm-selection practice scores selectors by the share of the VBS-SBS gap they close (ASlib, Bischl et al., AIJ 2016) [41]. Efficiency is that ratio, with a different C and I.
  - In Bayesian RL / POMDP control, the gap between the Bayes-adaptive optimum and the best open-loop or memoryless policy is the textbook value of information (Howard 1966, IEEE Trans. SSC; the survey of Ghavamzadeh et al., Found. Trends ML 2015).
- *What is new:* stacking these baselines into one ladder that shares the learner's action space, and pricing the tuning. In the laboratory, every rung is computed exactly, so state feedback, in-run history and the hidden variable can be separated.
- *Novelty:* 3/5.
- *Verdict:* useful methodology, but mostly a careful combination of known good practice. It stands only with the laboratory behind it.

**C2. The hidden-quality LeadingOnes laboratory with exact rungs.**
- *What is known:*
  - The LeadingOnes DAC benchmark with exactly computable optimal policies is Biedenkapp et al. (GECCO 2022) [19].
  - Selection hyper-heuristics over RLS_k on LeadingOnes are analysed by Lissovoi, Oliveto and Warwicker (ECJ 2020) [17] and Doerr et al. (GECCO 2018) [22].
  - Fitness-dependent optimal mutation for LeadingOnes is in Böttcher, Doerr and Neumann (PPSN 2010) [52] and Doerr, Doerr and Yang (TCS 2020) [53].
- *What is new:*
  - a per-run latent multiplier q, which turns the benchmark into a small POMDP;
  - an exact Bayes-optimal policy by DP over (t, level, belief);
  - a fixed-budget, pathwise myopic-optimality statement for known q.
- *The proposition:* its proof idea (the jump distribution after an improvement is independent of the operator, plus a coupling on uniforms) is plausible, but it is close to folklore. The paper concedes that the expected-time version is known.
- *Novelty:* 3/5.
- *Verdict:* a genuine and clean extension. It is still a toy: two operators, a three-point prior, one scalar.

**C3. Practical-host potential audit (90 cells) and the two-sided DE bound.**
- *What is new:* the hindsight upper bound uses forked runs with common random numbers over all 25 two-segment policies, set against a cross-fitted lower bound. This is a nice, cheap device that I have not seen in exactly this form.
- *Novelty:* 3/5.
- *Verdict:* informative, but heavily affected by the ceiling (see C). The negative findings (no learner beyond the validated action in most cells) repeat what [13]-[15] already reported.

**C4. SHADE vs a validated static distribution with the same sampler.**
- *Assessment:* this is a good control: +0.016 decades, with a 90% interval of [-0.14, +0.17]. Comparing success-history adaptation against its own non-adaptive sampler is rarely done this cleanly.
- *Limits:* equivalence is not established. A single control on one host is a modest finding.
- *Novelty:* 3/5.

**C5. Probe-then-commit with a hidden BBOB label.**
- *What is known:*
  - Per-run algorithm selection from trajectory features is Kostovska et al. (PPSN 2022) [28].
  - That BBOB functions are almost perfectly classifiable from landscape or trajectory features across instances is well documented in the ELA literature. One example is the work of Renau, Dreo, Doerr and Doerr on ELA robustness and classification (around 2020-2021; unverified details).
- *What is new:* very little. A failure under leave-one-function-out (LOFO) is expected.
- *Novelty:* 2/5.
- *Verdict:* does not stand on its own. It works as an illustration of the "hidden class" rung.

**C6. Mechanism findings: Q-Learning lock-in from first-index tie breaking, depletion, and credit misalignment.**
- *Assessment:* useful practical warnings. Implementation artefacts of this kind are known anecdotally, but the order-invariance test (17 of 19 cells) is a concrete contribution.
- *Novelty:* 2-3/5.

**C. Soundness audit**

**Strongest parts**
- In the laboratory everything that can be exact is exact. The simulated means match the exact values within four standard errors, the runs are paired with shared q and initial level, and 20,000 runs per cell give half-widths of 0.1-0.3. The decomposition in Table I is internally consistent.
- The data-driven pi(t,i), fitted only on tuning runs and evaluated exactly, answers the obvious objection that the offline rung uses the true model.
- The SHADE-vs-validated-distribution control and the budget-fair random control are right-headed.
- The paper is candid about negative results:
  - "None of fourteen learners tuned per function gains over random choice";
  - the lower bound "does not predict where learners gain" (Fisher p = 0.69);
  - the LOFO loss of up to 5.6 decades;
  - a failed prediction is reported.

**Threats and gaps**

1. **The central laboratory comparison is model-based vs model-based.**
   - Structure-aware learners "know the process" and the prior, and so do pi(t,i) and B*. The claim that offline state feedback "reaches what structure-aware learners reach" is therefore close to tautological: a myopic or Thompson posterior policy plus the true level-dependent model should be near pi(t,i) when the in-run value of information is small.
   - The informative test is the data-driven arm. There, the conclusion "learned from data, an online learner loses most of it" rests on one particular learned-table Thompson design (a multiplicative factor on a log-uniform grid) and on generic contextual Thompson learners. The offline policy uses quintiles of the fitted factors, a structure closely matched to the true generative model.
   - This asymmetry means the 1.0-1.4 point gap may say more about learner design than about online vs offline. A fair arm would give the online learner exactly the same fitted model (a prior over the factor from the same MLE quintiles). That is essentially the Bayes learner with an empirical prior, and I would expect it to close most of the gap.
   - The abstract's phrasing ("an online learner with learned tables ... loses most of it") overgeneralises from that one design.

2. **"Small" is a framing, not a finding.**
   - B* - pi(t,i) is 0.6-1.2 points of final level; the oracle-schedule gap is 2.9-4.6 points. History is therefore 20-35% of the total potential, hardly negligible.
   - "Small" also depends on the chosen prior. With a three-point prior {0.3, 1, 3} spanning a 10x range, the belief resolves fast. A prior with more mass near the switch point, or a q that changes within the run (non-stationary), would raise the history rung.
   - The paper should show how the history rung scales with prior spread, n and c, not three or five hand-picked cells. The ladder stops at n = 400.

3. **Ceiling effects in DE.**
   - D = 10 with 10^5 evaluations solves many BBOB functions to the 10^-8 floor. The upper bound is "zero in 13 of the 24 functions (the validated policy reaches the error floor)".
   - The conclusion that practical potential is mostly absent is therefore partly a budget artefact. The 90-cell table (73 cells without detectable potential) inherits this, together with saturated P||C_max classes, where random choice hits the lower bound in 7-96% of runs.
   - Tighter budgets, or D = 20/40, are needed before "little potential" generalises.

4. **The hindsight upper bound is optimistically biased by noise.** The maximum of 25 noisy outcomes on one run overstates the true potential. The authors acknowledge that it "includes run noise". Paired replicates of each fork would allow a debiased estimate (for example, max-of-means across replicate forks).

5. **The 14 DE learners all lose to random choice.**
   - This contradicts a large AOS literature: Fialho et al. [1]; Qin et al. [11] report gains of SaDE-type strategy adaptation.
   - The paper attributes the losses to credit misalignment and the error floor. Without a sanity check that the reimplementations reproduce published AOS-DE results on some reference setting, a reviewer cannot rule out implementation weakness. The authors themselves note that JADE, SHADE and jDE are reimplementations on a common operator.

6. **"Predictions" and registration.**
   - Hypotheses were logged in an internal, hash-stamped diary, and the batteries were sequential, "so earlier results shaped later ones".
   - That is good hygiene, not preregistration in the sense that would license confirmatory inference. Tallies such as "11 of 12 predictions held" carry little evidential weight: the predictions were made by authors who already had results from neighbouring cells.
   - I would drop the tallies from the abstract and the results text.

7. **The hidden-label experiment.**
   - The class model is trained on the same 24 functions it is tested on; only instances change. On BBOB, instance transforms are mild, so a recognition rate of 0.82-0.87 is unsurprising.
   - 86% of the potential sits in three functions (Bent Cigar and the two Rosenbrocks). Without them the potential is 0.10 decades, below the 0.1-decade margin's spirit.
   - The headline "+0.59 over the single strategy of the pool" is thus essentially three functions.
   - The "fresh instances" confirmation uses the same functions and is not out-of-distribution. Function is the unit for the tests (n = 24, effectively three).

8. **Statistical units in the scheduling and ALNS hosts.** Three seeds, and "one seed" for the R||C_max headroom, are thin for equivalence claims. The R||C_max "beaten in 2 (by less than 0.02 points)" needs the interval widths.

9. **Generality of the thesis.** The headline is stated as a general law ("what online learning can add ... is the value of information"). As a definition, this is true by construction once C is the best offline policy over the same action space, including history-dependent policies. If C excludes history-dependent offline policies, B* is itself an offline policy. B* is computable offline from the prior, so "online learning" vs "offline policy" collapses: B* *is* an offline-designed adaptive policy.
   - The paper needs to state precisely what "online learning" means: a learner that does not have the prior? The conceptual claim currently borders on tautology. The empirical content is the size of the rungs, which is shown in one toy and noisily bounded in DE.

**Claims in the abstract the evidence does not carry**
- "No learner captures more than a quarter of it." True for the learners tested, but the set excludes the obvious Bayes learner with an empirical-Bayes factor prior.
- "SHADE shows no detectable difference from a validated static distribution." Correct as stated, but readers will read it as equivalence, which the interval does not establish.
- "Realises most of the value of the label for the functions it was trained on." Correct, but the value is three functions.

**D. Score block and recommendation**

| Score | Value |
|---|---|
| Content and novelty | 58 |
| Overall | 51 |
| Relevance | 5 |
| Originality | 3 |
| Soundness | 3 |
| Evaluation | 3 |
| Significance | 3 |
| Clarity | 2 |
| Ceiling | 69 |
| Confidence | 4 |

**Recommendation:** weak reject. The content is borderline; the presentation is extremely dense, with abstract and results packed with numbers, entry IDs ("Entry 297") and parenthetical intervals, and with many claims split across tables that are hard to align.

**Three things that would move my score up by 10 points**
1. A formal, non-tautological statement of the thesis: precisely what "online learning" adds over offline-designed adaptive policies (B*), with a bound on the in-run value of information as a function of prior spread and budget.
2. A fair data-driven arm: an online Bayes learner using exactly the offline-fitted factor prior, plus a scaling study of the history rung over prior spread, n up to 1600 and non-stationary q.
3. DE at tighter budgets and higher D, so the potential is not censored by the error floor. Include a reproduction check of one published AOS-DE gain to validate the learner implementations.

**E. How to improve the content**

Proposals are ranked by expected score gain per unit of effort.

*Method proposals*

**M1. Debiased two-sided potential.**
- (i) For each fork, run R >= 5 replicate continuations and estimate the upper bound as the max over policies of replicate means, with a selection-bias correction (cross-validated or bootstrap optimism correction).
- (ii) This removes the "max of noisy outcomes" objection and makes the upper bound a real estimand.
- (iii) Effort: 3-4 days.
- (iv) Risk: low. The upper bound shrinks, which strengthens the "little potential" story.
- (v) Gain: +3.

**M2. Ladder-matched empirical-Bayes online learner.**
- (i) An online Bayes learner whose prior and likelihood are exactly the offline-fitted quintile model.
- (ii) This separates "online vs offline" from "good vs bad learner design", the biggest current confound.
- (iii) Effort: 2 days.
- (iv) Risk: high. It will likely recover most of the gap, undercutting the "learned from data, online loses" clause. But that is the honest result, and it re-centres the thesis on the right point: the model matters, the timing of learning does not.
- (v) Gain: +4.

**M3. Value-of-information decomposition estimator for practical hosts.**
- (i) Estimate, on tuning runs, the gain of a history-feature policy (for example, k-NN or a tree on probe features over time) over the state-only policy, cross-fitted, giving an empirical "history rung" for DE and IG.
- (ii) This makes the ladder operational outside the toy.
- (iii) Effort: 5 days.
- (iv) Risk: noisy, possibly null everywhere.
- (v) Gain: +3.

**M4. Reward-alignment diagnostic.**
- (i) Report the rank correlation between per-action mean credit and per-action true contribution, estimated by forking, as a pre-test for any AOS credit.
- (ii) It converts the "misalignment" anecdote into a tool.
- (iii) Effort: 3 days.
- (iv) Risk: low.
- (v) Gain: +2.

*Formal proposals*

**F1. Bound on the in-run value of information.**
- Candidate theorem: for the two-operator LeadingOnes POMDP with prior pi over q and budget T = cn^2, B* - V(pi(t,i)) <= C · I(q; H_tau) · ..., where tau is the expected number of RLS_2 trials before the posterior concentrates. Equivalently, B* - V(pi(t,i)) = O(n · Var_pi(log q)^{1/2} / sqrt(n)) in percent of n, which vanishes as n grows.
- This would turn "small" into a scaling law, and the reported shrinkage from n = 100 to 400 suggests it.
- Effort: 1-2 weeks. Gain: +5.

**F2. Identification of efficiency.**
- Definition: efficiency is identified from tuning data only if Phi is identified. Phi is identified from per-instance best actions when the class-level policy set is closed under per-instance selection. Give conditions (an exchangeable-instance model) under which the cross-fitted lower bound is consistent, and characterise its bias.
- This explains why the lower bound fails to discriminate.
- Effort: 1 week. Gain: +3.

**F3. When B* is offline.**
- Proposition: for any finite-horizon POMDP with known prior, the best policy over the learner's action space and information set is computable offline. Hence any online learner is weakly dominated by an offline-designed adaptive policy, and its value is bounded by the model-misspecification gap.
- Stating this forces a precise definition of "online learning" (learning when the prior or model is unknown) and makes the thesis non-tautological.
- Effort: 3 days. Gain: +3.

**F4. Myopic suboptimality with unknown q.**
- Characterise the prior region in which Bayes-myopic stops playing RLS_2 forever (incomplete learning, in the sense of Easley-Kiefer [45]), with a closed-form condition on (q_low, q_high, prior weights, level).
- Effort: 1 week. Gain: +2.

*Evidence proposals*

**E1. DE at censoring-free budgets.**
- (i) D = 20 and 40, budgets of 10^3·D and 10^4·D, and an ERT-style fixed-target analysis.
- (ii) Removes the floor artefact from "13 of 24 zero".
- (iii) Effort: 1 week of compute.
- (iv) Risk: potential and learner gains may appear, which would weaken the negative thesis.
- (v) Gain: +4.

**E2. Laboratory scaling.**
- (i) Run the ladder up to n = 1600, with a continuous log-normal q prior, a three-operator variant (RLS_1, RLS_2, RLS_3), and q that switches once mid-run.
- (ii) Tests whether "history is small" is robust or an artefact of the three-point prior. A non-stationary q is precisely where online learning should pay.
- (iii) Effort: 1 week.
- (iv) Risk: the history rung may grow, but either outcome is publishable.
- (v) Gain: +4.

**E3. Reproduction anchor.**
- (i) Reproduce one published AOS-DE result, for example SaDE or adaptive pursuit on CEC-2005/BBOB at the published budget.
- (ii) Validates the 14 learner implementations.
- (iii) Effort: 3-4 days.
- (iv) Risk: failing to reproduce would require fixes.
- (v) Gain: +3.

**E4. Out-of-distribution hidden label.**
- (i) Train the class model on BBOB and test on a different suite (CEC-2017, or MA-BBOB affine combinations).
- (ii) The current "fresh instances" test is in-distribution.
- (iii) Effort: 4 days.
- (iv) Risk: likely failure, which supports the "known family only" caveat.
- (v) Gain: +2.

*What to cut to make room:*
- the vote-counting of predictions;
- most of the scheduling/ALNS detail (one sentence plus a table row);
- the mechanisms paragraph, apart from the tie-break finding;
- one of the two DE figures.

*Journal version:* all of the above, plus full per-cell tables, the DP derivation and the proof of the proposition, the learner implementations validated against references, and a sensitivity analysis of the margins.

*Best version of this paper:* re-centre on one formal claim and one exact laboratory. In a POMDP with a known prior, the Bayes-optimal policy is offline-designable. What online learning can add is therefore bounded by the in-run value of information plus model misspecification, and that bound vanishes at a stated rate in n. The LeadingOnes laboratory computes every term exactly and shows the rate, including a non-stationary case where the value is large. DE then serves as a censoring-free, debiased two-sided-bound case study showing how to measure the terms in practice. Drop the six-host survey and the prediction tallies, and keep the SHADE control. The headline should be: "online learning pays only for the information a run reveals and the prior does not; we can compute both, and in standard settings both are small."

**F. Questions from the authors**

**Q1.** The ladder is mostly good practice, organised well. The delta over switching potential [26, 27], per-run selection [28] and DAC [23, 24] is that it insists on the same action space, prices tuning, and inserts state-feedback and Bayes-optimal rungs. The Bayes-adaptive vs open-loop gap is the classical value of information from decision theory. It is CEC-grade only if paired with exact computation (the laboratory) or with a formal result.

**Q2.** It is a meaningful but small extension of [19]: a latent per-run parameter makes it a POMDP, and exact B* is new to that benchmark. The decomposition supports "structure-aware learners sit on the state-feedback rung" for this prior and these sizes. But both sides use the true model, so the claim is near-tautological. The data-driven version is the real evidence, and its online comparator is not matched (see M2).

**Q3.** The lower bound is sound but conservative, and noise-sensitive. The upper bound is biased upward by the maximum over 25 noisy single runs and is censored by the error floor. It is informative where it is non-zero (f20-f22, f16). The paper is honest about the lower bound not predicting learner gains (p = 0.69), which I appreciate. It should conclude that a low lower bound is uninformative, and stop counting "cells without potential" as evidence.

**Q4.** Beyond per-run algorithm selection, it is informative only as a demonstration of the hidden-class rung. The main threats:
- in-distribution testing (the same 24 functions);
- concentration of the value in three functions;
- the function as the unit, with an effective sample size of about 3;
- the probe cost depending on the chosen pool.
The LOFO result is expected, and the out-of-suite test is missing.

**Q5.** Partly.
- The first clause is true by definition once B* is admitted as an offline competitor; state that explicitly.
- "Small, exact and unrealised": exact yes; "small" is 20-35% of the potential, and is prior-dependent; "unrealised" holds for the learners tested.
- "Offline state feedback even from tuning data reaches what structure-aware learners reach" is supported.
- "An online learner with tables learned from the same data loses most of it" is not supported as a general statement. It is one learner design with a mismatched model.

**Q6.** The single most valuable addition is the formal bound on the in-run value of information (F1), tested against the exact laboratory with continuous and non-stationary q (E2). Soften the "learned from data, online loses" clause and the six-host generality, and drop the prediction tallies.

SCORES: content_novelty=58; overall=51; relevance=5; originality=3; soundness=3; evaluation=3; significance=3; clarity=2; ceiling=69; recommendation=weak reject; confidence=4
