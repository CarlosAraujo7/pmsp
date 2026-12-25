**A. Claimed contributions**

1. A budget-fair "information ladder" (time schedule, offline (t,i) feedback, Bayes-optimal, oracle, all with the learner's actions), with the estimands potential and efficiency.
2. A LeadingOnes/RLS_k laboratory with a hidden per-run quality q, in which those rungs are computed numerically without simulation. The in-run layer is 0.6-1.2 points. Myopic and Thompson learners miss it; a knowledge-gradient (KG) learner captures most of it for n ≤ 200.
3. Formal statements: myopic optimality, a zero-layer condition, and vanishing of the layer at O(n^{-1/2+ε}). A pre-run diagnostic is added.
4. DE evidence: two-sided bounds, a D=20 regime where a schedule gains and 27 learners do not, and a matched static control for SHADE.
5. A probe-classify-commit learner for a hidden BBOB label.

**B. Novelty audit**

**C1, ladder and estimands. Novelty 2.5/5.**
- *Known:* expected value of perfect information (Howard 1966); the share of the oracle gap closed (ASlib, Bischl et al. 2016); switching potential (Vermetten et al., GECCO 2019 and 2020); oracle benchmarking of DE parameter control (Tanabe and Fukunaga 2020).
- *New:* placing an offline state-feedback rung between schedule and Bayes-optimal, and insisting on action-space parity.
- *Verdict:* useful methodology, but an assembly of known quantities. It stands only if it changes conclusions in practical hosts.

**C2, hidden-quality laboratory. Novelty 3/5.**
- *Known:* LeadingOnes DAC with known optimal policies (Biedenkapp et al. 2022); hidden-parameter MDPs (Doshi-Velez and Konidaris 2016); Bayes-adaptive MDPs (Duff 2002).
- *Missing related work:* latent bandits, where the model is learned offline and the latent state is identified online (Hong et al., "Latent Bandits Revisited", arXiv:2006.08714). This is structurally the paper's "KG on a fitted model". Also Ghosh et al., "Offline RL Policies Should be Trained to be Adaptive" (arXiv:2207.02200), which separates adaptive Bayes from Markovian policies.
- *New:* exact magnitudes in operator control.
- *Verdict:* the strongest contribution. It stands on its own.

**C3, formal results. Novelty 2.5/5.**
- Myopic optimality is, as the authors admit, a pathwise version of known results. The corollary is close to definitional.
- The vanishing proposition is the only substantive statement. It is a sketch, with no matching lower bound.

**C4, DE evidence. Novelty 2.5/5.**
- Offline choice beating online AOS is known (Francesca et al. 2011; Yuan et al. 2014).
- The SHADE versus validated-static-distribution control is a good idea, and the most interesting DE result for CEC. It is inconclusive.

**C5, probe-then-commit. Novelty 2/5.**
- This is per-run algorithm selection (Kostovska et al., PPSN 2022) with a 24-class LDA. The leave-one-function-out failure is honest but expected.

**C. Soundness audit**

*Strongest parts*
- Numerical truth, shared q and paired runs in the laboratory.
- The policy planned on the fitted model is evaluated under the true process.
- Forking with common random numbers in DE.
- Fresh instances 16-25, without refitting.
- Negative and post hoc results are reported.

*Threats, in order of seriousness*

1. **The (t,i) rung is not exact, and its error inflates the headline quantity.**
   - The abstract says "every rung is computed exactly". Section III says the policy uses 50 time blocks, is found by gradient ascent, and is "a lower bound on the best such policy". B* is a DP over every time step.
   - The layer B* − (t,i) therefore contains a time-discretisation penalty and a possible local-optimum gap.
   - The certificate (restarts add ≤ 0.005; vertex and random search agree in 12 small cells) tests the optimiser within the same class. Nothing reported tests the 50-block restriction or gives an upper bound on S.
   - The Limitations claim that the layer is an upper estimate "within that tolerance" is thus not established. With layers of 0.59-1.18 and a margin of 0.5, this matters.

2. **The numerical support for "vanishes" is weaker than it reads.**
   - The bound at n = 1600 is 0.69, 0.69 and 0.59 points for c = 0.1, 0.25 and 0.4.
   - From Table I, the layer at n = 100, c = 0.1 is already 0.61, and at n = 400, c = 0.4 it is 0.59. The bound at n = 1600 is therefore no smaller than layers seen at much smaller n.
   - Evidence of decline is the c = 0.4 series alone (0.98, 0.82, 0.59) plus the slope of the *bound*. The theorem carries the claim, not the "0.5 to 0.7 points" in the abstract.

3. **The proposition's hypothesis does not match the laboratory as worded.**
   - It requires max_a P_a^q(i) to increase with q at every level "as in the laboratory". Where RLS1 is best for two values of q, the maximum is the same for both. For q = 0.3 and q = 1 this holds for all i above about n/2.
   - The condition should be "nondecreasing, and strictly increasing on a stated early range", and the proof must show that the gap survives the flat region and the ceiling at n. I think this is repairable, but the current statement is not the one that applies.

4. **The DE upper bound is mostly uninformative, and the abstract hides this.**
   - Thirteen zeros are functions at the 10^-8 floor. This is a ceiling effect, which the abstract does disclose.
   - For the other ten the body says that a noise-only null "is as large as the bound in all 10". The abstract reports "above the margin in 10" and omits the null. A best-of-25 hindsight maximum is inflated by selection, so those ten functions are not evidence of potential.
   - The honest summary is: floor in 13, cannot be distinguished from noise in 10, and a cross-fitted lower bound above the margin in one.

5. **The D = 20 comparison mixes two kinds of information.**
   - The schedule is chosen per function, so it knows the label. The learners do not. The paper says this for D = 10 but not in the abstract's D = 20 sentence.
   - "This potential is temporal, not in-run information" is conditional on the function being known. RQ3 shows that when the label is hidden, in-run information is worth +0.59 decades over the pooled strategy. The D = 20 conclusion follows from how the class was defined.

6. **The 27 learners are below random choice.**
   - Relative to the validated strategy, random is −0.32 and the best objective-credited learner is −0.38. The success-credited ones range from −0.48 to −1.48.
   - Learners that cannot match uniform selection say little about the value of online learning. They may be badly tuned, over-exploiting or starved of data. No positive control shows any of them succeeding at D = 20 when a gain is planted.
   - The 27 learners are never enumerated. The text also says the schedule wins in "13 of 24" functions and then refers to "the 14 functions where it gains".

7. **KG is a partial success.**
   - At n = 400 KG scores 90.46 against 90.59 for (t,i). At c = 0.1 the fitted KG scores 39.59 against 39.76.
   - "Captured mostly by KG" therefore holds in four of five cells with the true model and three of five with the fitted one.
   - The favourable comparison ("0.3 to 1.2 points above the fitted state-feedback policy") uses a (t,i) policy that is itself degraded by the fit, by up to 0.74 points.

8. **The diagnostic has no baseline.**
   - Spearman 0.89 is over 22 cells of one generator. The spread s or the fitted oracle-minus-schedule gap might rank them equally well. A mean overestimate of 0.29 is large against layers near 0.6.

9. **Inference in DE.**
   - Averages over 24 functions are dominated by a few: +1.14 falls to +0.54 without the two Rosenbrock functions, and three functions carry the label potential.
   - The interval for the Bayes learner, +0.20 to +1.13, shows this. An efficiency of 0.99 without an interval suggests a precision that does not exist.
   - Schedules are selected on five tuning instances. The −2.1 decades on Gallagher is a selection error that deserves analysis.
   - "None beats beyond the margin" counts depend on power, which is not reported.

10. **Predictions.**
    - "84 of 99" is correctly described as not confirmatory, but the text still carries about fifteen "registered, x of y" tags. An internal log with sequential batteries gives no error control, and predictions of unequal difficulty should not be summed. Several key items scored 2 of 5 or 3 of 5.

**D. Score block and recommendation**

| Item | Score |
|---|---|
| Content and novelty | 58 |
| Overall | 50 |
| Ceiling | 69 |
| Relevance | 4 |
| Originality | 3 |
| Technical soundness | 3 |
| Experimental evaluation | 3 |
| Significance | 3 |
| Clarity | 2 |

**Recommendation: weak reject.** The laboratory is a real asset. The practical evidence does not yet show the central quantity (the in-run layer) in a real host. The paper is also extremely dense: the abstract alone holds about thirty numerical claims.

*Three things that would move my score by 10 points*
1. A practical host in which the in-run layer is positive, bounded with noise-corrected estimators, and realised by a learner.
2. A certified upper bound on the (t,i) rung, plus a complete theorem with a lower bound.
3. A positive control showing that the DE learners can succeed when a gain exists.

**E. How to improve the content** (points are my own estimates and are not additive)

*New methods*

**M1. Debiased potential estimator (+3; 3-5 days; low risk).**
- *What:* replicate each forked continuation R times with independent seeds after the switch. Estimate E[max_π μ_π(run state)] by cross-fitting (select on half the replicates, evaluate on the other half) for a lower limit, and by the double-sample maximum for an upper limit. Report both with intervals.
- *Why:* it separates predictable from irreducible variation, which the hindsight maximum cannot do.
- *Risk:* the potential may collapse to zero. That is still a clean result.

**M2. Certified gap for the (t,i) rung (+3; 4-7 days; medium risk).**
- *What:* compute an upper bound on S by an information relaxation with a penalty (Brown, Smith and Sun, Operations Research 2010), or by branch-and-bound over threshold policies. Refine the blocks through 50, 100, 200 and T.
- *Risk:* the layer may shrink below 0.5 in some cells.

**M3. Safe commit rule for unseen classes (+2.5; 5 days; medium risk).**
- *What:* add an open-set test to the probe learner (Mahalanobis or conformal p-value on the probe features). When the run looks unlike every known class, continue with the pooled strategy.
- *Why:* it attacks the 5.6-decade loss directly and turns a limitation into a method.
- *Risk:* the unseen functions may look like known ones.

**M4. Horizon-corrected KG (+1.5; 3 days; low risk).**
- *What:* cap the number of tests or use a multi-step lookahead, to repair the over-testing at q = 1 for n = 400. Freeze the rule before testing at n = 800.

*New formal content*

**F1. Matching lower bound (+3; 1-2 weeks; may fail).**
- *Candidate theorem:* for T = cn² and two values of q with distinct myopic thresholds, every (t,i) policy satisfies O − S ≥ C·n^{-1/2} points, because for the first Θ(n^{3/2}) steps the level distributions under the two values have total-variation distance bounded away from 1.
- *Caution:* check whether the two oracles disagree at those early levels. If they agree there, the loss arises only near the thresholds and the rate may be faster. That would be an equally good theorem.

**F2. Layer bounded by residual information (+3; 1 week; low-medium risk).**
- *Candidate proposition:* let R be the range of the final reward and H_t the history. Then B − S ≤ R·Σ_t E[TV(P(q | H_t), P(q | t, i_t))], or a Pinsker version using I(q; H_t | t, i_t).
- *Why:* it formalises "what the history knows beyond the state", explains both vanishing and drift, and gives a computable diagnostic.
- *Risk:* the bound may be loose.

**F3. Drift dichotomy (+2; 1 week; medium risk).**
- *Candidate theorem:* with m ≥ 1 switches at random times independent of n, and thresholds that differ over a range of positive measure, liminf (B − S) > 0. With m = 0 the layer tends to 0. A regime m = m_n would locate the transition.
- *Why:* the drift claim now rests on small sizes (n = 100 to 400).

**F4. Identification statement (+1; 2 days; low risk).**
- *What:* define the class C on which competitors are tuned, and prove the decomposition Φ = (value of the class label) + (within-class value). This resolves threat 5.

*New evidence*

**V1. A practical host with a positive in-run layer (+4; 1-2 weeks; medium-high risk).**
- *What:* use hidden instance heterogeneity *within* a class, for example DE on affine mixtures of BBOB functions, or ALNS on CVRP with mixed demand and clustering types. Compare the schedule, offline state-feedback, the latent-class learner and the label oracle, all without the label.
- *Risk:* the layer may be nil. Then say plainly that the phenomenon is confined to the laboratory.

**V2. Positive control at D = 20 (+2.5; 3-4 days; low risk).**
- *What:* plant an operator whose advantage is known, or make one strategy dominant after a random time, and show which of the 27 learners detect it. Report a dose-response curve.
- *Why:* without it, "none of 27" cannot be interpreted.

**V3. Equal-information comparison (+2; 2-3 days; low risk).**
- *What:* at D = 20, add the pooled schedule (one for all 24 functions) as competitor, and learners warm-started from the same tuning runs as the per-function schedule.
- *Risk:* some learners may beat the pooled schedule, which would qualify the thesis usefully.

**V4. Resolve SHADE (+2; 3-5 days of runs; low risk).**
- *What:* add seeds, instances and D = 20 until the interval for +0.016 lies inside or outside ±0.1. If between-function variance prevents this, report per-function equivalence.
- *Why:* CEC readers will care about this result most.

**V5. Diagnostic against trivial predictors (+1; 1 day; low risk).**
- *What:* compare it with s, the fitted oracle-minus-schedule gap and the threshold spread, on cells from a different generator.

*The paper I would love to read.* It would centre on one question: when does the run's history know something that its state does not? The headline would be a theorem (F2, with the vanishing and drift regimes as corollaries), an exact laboratory that verifies it with certified rungs, and one practical host where the same quantity is estimated without selection bias, is positive, and is realised by a latent-class KG learner that falls back safely on unknown classes. SHADE against the matched static distribution would be the single example of the audit on established algorithms. To make room, cut scheduling and routing, the Mechanisms subsection, the two-segment D = 10 bound, the prediction tallies, Fig. 2c and most of the misspecification numbers.

*Journal version.* Full proofs; all hosts with per-class tables; the complete learner roster with tuning budgets; the drift phase diagram; laboratories with more than two operators and a vector-valued hidden quality; OneMax or jump-type landscapes as a second exact host; and an independent replication under a public registration.

**F. Questions**

**Q1.** Mostly good practice, well assembled. The delta over switching potential is the separation of time, state and history. Over per-run selection, it is the matched offline rung. Over DAC, it is the Bayes-optimal rung. Over value of information, it is only the application. That is CEC-grade if demonstrated in a practical host; on its own it is borderline.

**Q2.** A meaningful extension, but still a toy: two operators, one scalar, and only one arm that is informative. The decomposition supports the claim that structure-aware learners here gain mostly state feedback. It does not support the general sentence "a learner's advantage over a time schedule is mostly state feedback". The generic learners in this laboratory have no such advantage, and the DE learners do not show one either.

**Q3.** The bound is valid as an upper bound for two-segment policies, but it is not informative once the noise null matches it. The D = 20 schedule gain is genuine. The failure of the learners concerns these learners, credits and data budgets, since they do not even match random choice. The two offline rules suggest little within-function information, but only for the features and two-class model used.

**Q4.** Only slightly beyond per-run algorithm selection. The useful parts are the cost of the probe (0.29-0.43 decades) and the free probe with the pooled strategy. The main threats are that training and test share the same 24 functions, that three functions carry the potential, that efficiency has no interval, and that the learner loses up to 5.6 decades on an unseen function.

**Q5.** The first clause is true by definition. The state-feedback clause is supported in the laboratory only. "Zero exactly when" is not what the corollary says: it characterises O = S and explicitly denies the converse for B = S. Vanishing is a real, modest result. Growth under a fixed number of switches is expected, because each segment gets longer. KG beating myopic is expected from theory, and the paper says so. The magnitudes are findings; the directions mostly are not.

**Q6.** Add a practical host with a positive, debiased and realised in-run layer (V1 with M1). Drop the general claim about "online learners" drawn from the 27 DE learners. Soften "every rung is computed exactly" and "captures most of it".

*Sources consulted:* [arXiv:2006.08714](https://arxiv.org/pdf/2006.08714), [arXiv:2207.02200](https://arxiv.org/pdf/2207.02200), [arXiv:2006.06586](https://arxiv.org/pdf/2006.06586), [arXiv:2204.09483](https://arxiv.org/pdf/2204.09483), [arXiv:2202.03259](https://arxiv.org/pdf/2202.03259). These were checked through search summaries, not read in full. Other citations are from the submission's own list or from memory (Brown, Smith and Sun 2010).

**G.**

`SCORES: content_novelty=58; overall=50; relevance=4; originality=3; soundness=3; evaluation=3; significance=3; clarity=2; ceiling=69; recommendation=weak reject; confidence=4`
