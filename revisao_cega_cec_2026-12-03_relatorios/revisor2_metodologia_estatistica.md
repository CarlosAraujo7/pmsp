**Referee 3 report: "Potential and Structure in Online Operator Learning: A Budget-Fair Audit with an Exactly Solvable Laboratory" (IEEE CEC 2027)**

(Note of the program chair: the agent labelled itself "Referee 3"; it is the methodology and statistics lens, referee 2 of this round.)

Lens: experimental methodology and statistics.

**A. Claimed contributions**

C1. A budget-fair audit. Each online learner is compared with a ladder of offline competitors that use the learner's own action space: a validated action, mixture, schedule or distribution. Two estimands come with it: the potential Φ = I − C (what an informed policy gains over the best offline competitor C) and the efficiency (L − C)/Φ.
C2. A hidden-quality version of LeadingOnes (an RLS_1/RLS_2 hyper-heuristic) with exact values. Generic learners stay below the validated schedule. Learners that know the process and a prior (Bayes, Thompson) beat it. The authors also prove that the myopic policy is optimal when the quality is known.
C3. A potential audit over six practical hosts: 73 of 90 cells show "no potential", and SHADE is said to be at parity with a validated static distribution.
C4. In DE/BBOB with a hidden function label, a probe-then-commit learner (LDA on probe features) realises 0.87 to 0.99 of the label's potential for functions it was trained on, but is unsafe for unseen functions.

**B. Novelty audit**

*C1 (audit, Φ, efficiency).* Prior work already covers most of this:
- Comparing a learner with a tuned static or offline competitor is established practice: Karafotias, Hoogendoorn and Eiben (IEEE TEVC 2015); Aleti and Moser (ACM CSUR 2016); Francesca et al. (EvoCOP 2011).
- The gap to an oracle and the share of that gap a method closes is the standard VBS/SBS "gap closed" metric in algorithm selection (Rice 1976; Bischl et al., AIJ 2016, ASlib).
- Switching potential between CMA-ES variants was quantified by Vermetten et al. (GECCO 2019).
- Parameter control has been benchmarked against an oracle by Tanabe and Fukunaga (IEEE TCYB 2020).
- DAC benchmarks with known optimal policies exist: Biedenkapp et al. (GECCO 2022).

What is new is how these are combined and enforced. The competitor must share the action space; the ladder explicitly includes schedules and static distributions; tuning is priced; and "potential" is a named quantity to estimate before the learner is designed. This is a useful discipline but mostly a codification of good practice.

Novelty 2/5. It does not stand alone as a CEC contribution without a stronger estimator (see C below).

*C2 (laboratory).*
- LeadingOnes control benchmarks with exact optimal policies exist: Biedenkapp et al. 2022; Doerr and Doerr 2020 (survey chapter); Lissovoi, Oliveto and Warwicker (ECJ 2020) for RLS_k neighbourhood control.
- The proposition (maximising the improvement probability at the current level is optimal) is close to known LeadingOnes results. Böttcher, Doerr and Neumann (PPSN 2010) showed that the optimal fitness-dependent mutation rate maximises the improvement probability. The free-rider structure, where the extra gain G is independent of the policy, is what makes the greedy choice optimal there too. Extending this to history-dependent, randomised policies is a modest technical step via a standard coupling.
- A per-run hidden quality, which turns the problem into a POMDP, is a new twist. But the finding that a Bayes-adaptive controller that knows the model and the prior beats every open-loop schedule is what POMDP theory predicts.

Novelty 2.5/5. The setting is pleasant and exactly computable, but close to a toy.

*C3 (potential audit in practical hosts).* This is a descriptive reanalysis; the authors say so in the caption of Table II. Negative results of this kind (learners that do not beat a tuned static choice) are in line with Alanazi and Lehre (CEC 2014) and Francesca et al. 2011. The SHADE result is interesting in itself: a validated static distribution matches SHADE.

Novelty 2.5/5. Valuable as evidence, but the inference is weak (see C).

*C4 (hidden-label DE).* Per-run algorithm selection from trajectory features is established:
- Kostovska et al. (PPSN 2022);
- Jankovic, Eftimov and Doerr on trajectory-based performance regression (EvoApps 2021; I am confident it exists but did not re-check the venue);
- landscape-feature identification of BBOB functions is a known, nearly solved classification task (ELA literature: Mersmann et al., GECCO 2011; Kerschke and Trautmann, ECJ 2019).

The authors frankly call their learner "per-run algorithm selection ... in its simplest form". The new element is only that it is framed as realising a measured potential.

Novelty 1.5/5. It does not stand on its own.

**C. Soundness audit**

*Strengths*
- The laboratory gives exact expected levels, and simulations are checked against them.
- In the hidden-label experiment, forking the state after the probe means every rung is evaluated on identical runs. That is a clean paired design.
- Cross-fitting is used for the heterogeneity term of Φ.
- Paired intervals are reported, and a ceiling condition (c = 0.6, gain −0.03 ± 0.04) acts as a negative control.
- The leave-one-function-out check is honest, and it undercuts the authors' own headline.
- The diagnosis of Q-Learning lock-in caused by the tie-break order, with a permutation test, is careful work.
- The limitations section is unusually candid.

*Threat 1: "Nothing to gain" is claimed from a lower-bound proxy and contradicted by Table II.*
The abstract says that in 73 of 90 cells "there is nothing to gain beyond the offline competitor". But the authors say that Φ in the practical hosts is "a lower bound estimated on the tuning data and does not bound the gain of a learner".

A lower bound below the margin cannot establish absence of potential. Absence would need an upper bound, or at least an equivalence test showing that Φ lies within the margin.

Table II itself refutes the strong reading. In the 73 "without potential" cells, the representative learner beats the competitor beyond the margin in 9 (12%), against 3 of 17 (18%) in the cells with potential. In DE parameter control, learners win beyond the margin in 5 of the 19 "no potential" cells and in 2 of the 5 "potential" cells.

So in the practical hosts the estimator barely discriminates. The claim that the potential "says where a learner gains" holds only in the laboratory, where Φ is exact, and in the hidden-label DE experiment, where Φ is defined over the same label family the learner targets (see Threat 3).

*Threat 2: The "parity" of SHADE fails the paper's own equivalence rule.*
SHADE versus the validated distribution is +0.016 decades, with a 90% interval of [−0.14, +0.17]. The paper's DE equivalence margin is ±0.1 decade. The interval is not inside the margin, so the declared TOST criterion (ref. [51]) does not support equivalence. SHADE is also ahead by at least 0.1 decade in 7 functions and behind in 3. "Inconclusive, compatible with parity" is the correct wording. The abstract's "parity (+0.02 decades)" overstates it.

*Threat 3: Circularity in the predictive claim of the hidden-label DE experiment.*
The reported rank correlation of 0.82 between tuning-run potential and test-run gain, and "beyond the margin in 7 of 7 functions with potential", compare two estimates of the same per-function quantity: the label-commit gain minus the pooled-commit gain. One estimate comes from instances 1–5, the other from instances 6–15.

If the classifier recognises the function (0.82 accuracy; trivially high on BBOB instance transforms), the learner's gain is approximately the label potential by construction. The correlation therefore mostly shows that per-function gaps are stable across BBOB instances. It is not a test of a nontrivial prediction.

A meaningful predictive test would pre-specify Φ on one host family and predict learner gains on a different one, or predict gains of learners not built around Φ.

*Threat 4: The unit of analysis and concentration of the effect.*
Means over the 24 functions are in log10 decades. The authors report that Bent Cigar and the two Rosenbrock functions carry 86% of the label potential, and that without them it is 0.10 decades, which equals the margin. So the headline efficiencies of 0.87 and 0.99 are effectively ratios computed on three functions.

Efficiencies are ratios of means with a noisy, small denominator, yet no interval is reported for any efficiency. Wilcoxon tests with 24 functions, and Holm within instances, treat functions as exchangeable units. That is weak for a family as heterogeneous and hand-picked as BBOB.

*Threat 5: Information versus structure (causal attribution in the laboratory).*
The text says "The barrier of the generic learners is structure, not information." But the structure-aware learners receive information that the generic learners do not: the level-dependent success probabilities, and a prior over q (a correct prior with three support points in the main condition).

The wrong-prior and fine-grid conditions are a good start. Even so, Bayes falls to −0.27 and −0.11 with the wrong prior, and Thompson keeps +0.9 to +2.3. The contrast is not identified as "structure". A fair decomposition would give a generic learner the same information, for example a contextual bandit with the level as context and the success-probability model as features. It would also give the structure-aware learner a learned model rather than an oracle model. Without that, Q2 cannot be answered in the authors' favour.

*Threat 6: Selection on the generic side.*
"The best generic learner ... is the best of its variants on the test runs". The authors note that this favours the generic side, which is correct for the laboratory claim. But the same max-over-14-learners appears in "beats the best of the fourteen generic learners by 0.91 decades" and in Table IV. There, the selection favours the generic baseline as an estimate yet makes the comparison non-standard: max-of-k is biased upward, so the reported superiority is conservative. That is acceptable, but it should be stated as such and done the same way everywhere.

*Threat 7: Pre-specified versus post hoc analyses.*
- "Registration" is an internal, md5-hashed log, and the batteries were sequential, so earlier results shaped later hypotheses. The authors admit both.
- "96 of 152 predictions held" (63%) has no reference point. What would a naive forecaster score? Which predictions were risky? Without a pre-stated hit rate or the list of predictions with outcomes, the count cannot be interpreted. It also invites selective emphasis: the failed prediction in the fresh-instance study (concentration 32% vs 86%) is reported, which is good, but most others are not shown.
- Table IV mixes a post hoc analysis (pooled-strategy probe on instances 6–15, K = 200) with a registered one (16–25, K = 100). The text's "beats the best class-agnostic strategy by 0.59 decades on fresh instances" compares across instance sets and probe lengths.
- There is no multiplicity control across the 152 predictions or across hosts.

*Threat 8: Margins chosen by host.*
The margins are ±0.05 (scheduling), ±0.1 decade (DE) and ±0.5 points (laboratory). The counts of cells with and without potential in Table II depend directly on these margins, yet there is no sensitivity analysis (for example, counts at half and double the margin). The 73/90 figure is therefore not a property of the hosts.

*Threat 9: Smaller points.*
- "Within four standard errors" is a loose goodness-of-fit check for an exact model; report a χ² statistic or the largest standardised deviation.
- The bandit model's 5.75× overstatement and the depletion argument are post hoc mechanisms.
- The generality of "only a learner that models the process realises it" rests on two operators, one scalar hidden variable and one problem.

*Abstract claims not carried by the evidence*
- "in 73 of 90 cells ... there is nothing to gain beyond the offline competitor" (Threats 1 and 8).
- "SHADE is at parity" (Threat 2).
- "Predictions were registered before each battery": internal and sequential (Threat 7).
- The implicit generality of "realises 0.99 of the potential": it holds for three functions of a known family.

**D. Score block and recommendation**

- Content-and-novelty: 55
- Overall: 50
- Relevance 4; originality 2; soundness 3; evaluation 3; significance 2; clarity 2
- Ceiling: 67
- Recommendation: weak reject
- Confidence: 4

Clarity, briefly: the paper is extremely dense with numbers. Notation such as "capture", "offline premium", "potential", "efficiency" and "beyond" piles up, and several key comparisons need cross-reading of tables, footnotes and daggers.

Three things that would each move my score up by about 10 points:
1. Replace the lower-bound Φ in practical hosts with an estimator that has a confidence interval and an upper bound, or an equivalence test. Re-state "absent" only where equivalence is shown, and add a margin-sensitivity table.
2. Run a non-circular, out-of-family predictive validation of potential. Pre-specify Φ, then predict the gains of independently designed learners on held-out hosts or functions, with a pre-stated success criterion.
3. Decompose information from structure in the laboratory, using information-matched generic learners and structure-aware learners whose models are learned.

**E. How to improve the content (ranked by gain per unit of effort)**

*E1 (evidence, 1–2 days, +3 points). Margin sensitivity and equivalence re-analysis of Table II and the SHADE claim.*
- What to do: recount cells at 0.5×, 1× and 2× margin; apply TOST per cell; report the cells where equivalence (absence) is established, separately from the cells that are merely not significant.
- Why it matters: it turns the core negative claim into a defensible one.
- Risk: the count of cells with established absence may shrink a lot. If so, that is the honest result.

*E2 (method, 3–5 days, +4 points). An interval estimator for Φ and for efficiency.*
- What to do: use a cross-fitted, debiased estimator of the informed-oracle gain minus the best rung (for example, sample splitting for the argmax over actions or schedules, so the winner's-curse bias is removed), with a cluster bootstrap over instances and functions. For efficiency, report a Fieller-type or bootstrap interval and do not report efficiency when Φ's interval includes the margin.
- Risk: low.

*E3 (method, 1 week, +4 points). An upper bound on potential in practical hosts.*
- What to do: Φ_upper is the gain of a hindsight oracle that picks the best action per generation using common random numbers (the forked state you already have). Lower ≤ Φ ≤ upper brackets the truth. Absence is supported when Φ_upper is below the margin.
- Why it matters: it answers Q3 directly.
- Risk: the hindsight oracle may be loose. Report the bracket anyway.

*E4 (method/evidence, 1 week, +4 points). Information-matched baselines in the laboratory.*
- What to do: test (a) a contextual bandit or Q-learner given the level and the known success-probability table; (b) Thompson with an empirical-Bayes prior learned on separate runs, not given; (c) a model-free learner with a belief-state feature (the running success rates of each operator).
- Why it matters: it identifies whether structure or information is what matters.
- Risk: moderate, because (a) may close most of the gap, which would rewrite "structure, not information".

*E5 (evidence, 1–2 weeks, +5 points). Out-of-family prediction.*
- What to do: pre-register Φ (with intervals) for a host family that has not been touched, for example the BBOB D = 20 or the BBOB-largescale functions, or CEC 2017 functions for the label experiment, and new P||Cmax families. Predict which cells a fixed panel of learners (including off-the-shelf DAC policies) will win, with a stated success criterion against a base rate (for example, AUC > 0.7). Use a public registry such as OSF.
- Risk: the prediction may fail; that would still be informative.

*E6 (evidence, 1 week, +3 points). Concentration-robust reporting in the DE label experiment.*
- What to do: report per-function results with intervals; give means excluding functions 8, 9 and 12; use a hierarchical model (random function effects) instead of Wilcoxon over 24 functions; compare across instance sets only for matched K and probe.
- Risk: the headline efficiency may become "about 1 on 3 functions, undefined elsewhere".

*E7 (formal, 1 week, +3 points). Identification of Φ.*
- Candidate definition: for an action space A and an offline class 𝒞 (static, mixture, schedule, distribution), Φ(𝒞) = sup over adapted policies π of E[f(π)] − sup over c ∈ 𝒞 of E[f(c)].
- Candidate proposition: Φ = 0 if and only if the conditional law of future rewards given the history is, under the best c, independent of the history's sufficient statistic, so the problem is "open-loop optimal". From this, derive a testable sufficient condition (for example, exchangeability of operator effects across runs).

*E8 (formal, 1–2 weeks, +3 points). A bound on the value of information in the hidden-q laboratory.*
- Candidate theorem: with q ∈ Q hidden and a per-iteration posterior-contraction rate κ(n), Φ = O(H(prior) / (κ T)), and the efficiency of Thompson is at least 1 − O(log|Q| / M_T). This explains the 0.25 → 0.89 trend with n, and replaces simulation with a statement.

*E9 (formal, 3 days, +2 points). Reposition the myopic-optimality proposition.*
- What to do: state it as a corollary of the Böttcher, Doerr and Neumann (2010) fitness-dependent optimality argument, extended to randomised, history-dependent policies. Then prove the non-trivial case: when q is hidden, the myopic-Bayes policy is not optimal (your Bayes learner stops playing RLS_2), and give the condition under which exploration of the informative operator is optimal. That would be genuinely new formal content.

*E10 (evidence, 1 week, +2 points). A second laboratory with a hidden variable that does not live in a single informative operator.*
- What to do: for example, OneMax with a hidden noise level, or LeadingOnes with k ∈ {1, 2, 3} and a hidden cost. This tests whether "only structure plus exploration realises the potential" generalises.

*E11 (evidence, 1 week, +2 points). Third-party DAC baselines.*
- What to do: run DACBench-style policies trained offline across instances (Adriaensen et al., JAIR 2022) as additional rungs. They are the natural "learned offline" competitor that your ladder currently omits.

*What to cut for room:* the Mechanisms paragraph (move it to a supplement); the ILS/flowshop/GA hosts (collapse them into one line); repeated restatements of numbers in the abstract, discussion and Table V.

*The best version of this paper.* Re-centre it on a single methodological claim: "the potential of online control can be bracketed, with intervals, before a learner is built, and the bracket predicts out of sample where learners gain." Its pieces would be the estimator pair (lower and upper bound, with intervals), the hidden-q laboratory as the exactly solvable validation of that estimator, and one pre-registered out-of-family prediction. The current "73 of 90" negative result becomes "absence is established in X cells and inconclusive in Y". The SHADE result becomes an equivalence-tested finding. The DE label experiment is cut down to the demonstration that the estimator bracket was realised, with the leave-one-function-out failure as an explicit boundary. For the journal version, add the formal value-of-information bound, the information-matched learners, the DAC baselines, the full list of predictions with outcomes, and a public pre-registration.

**F. Answers to the authors' questions**

*Q1.* Mostly known good practice. The delta is (i) the mandatory shared action space, including schedules and static distributions as rungs, (ii) pricing the tuning, and (iii) naming Φ as an estimand to measure before the learner is built. Gap-to-oracle metrics (ASlib, VBS/SBS), switching potential (Vermetten et al. 2019) and oracle benchmarks for parameter control (Tanabe and Fukunaga 2020) already exist. The delta becomes CEC-grade only if Φ comes with a sound interval estimator, an upper bound and demonstrated out-of-sample predictive validity.

*Q2.* It is a modest extension of the LeadingOnes DAC benchmark (Biedenkapp et al. 2022) into a POMDP; it is clean, but close to a toy. The conclusion does not follow as stated. The winning learners know the transition model and a correct, three-point prior, so the result shows that model plus prior plus exploration wins, as POMDP theory predicts. Separating structure from information needs information-matched generic learners and learned models (E4).

*Q3.* Not sound for the claims made. A lower-bound proxy cannot certify absence. The margins differ by host and have no sensitivity analysis. And Table II shows learners beating the competitor beyond the margin in 9 of 73 "no-potential" cells, more often in DE parameters than in cells with potential. It is informative as description, not as evidence of absence. It is not strictly circular, but it is uncalibrated.

*Q4.* It adds little over per-run algorithm selection; BBOB function identification from trajectories is easy, and the paired forked design is the strongest part. "Efficiency near 1 for known functions" holds, but it is largely by construction and concentrated in 3 functions (86% of Φ). "The pooled probe beats the best class-agnostic strategy by 0.59" is registered on 16–25, but it is compared with post hoc 6–15 numbers at a different K. "Exploration does not pay in DE" holds only for this probe design. "Unsafe for unseen functions" is the most solid and the most important result. Main threats, in order: concentration; the function as the unit (24 units, heterogeneous); a known family; cross-seed and cross-K comparisons.

*Q5.* Partially. "Measurable before" holds in the laboratory (exact Φ) and within the DE label family. There, however, the prediction is nearly tautological, because the gain and the potential estimate the same per-function gap. "Only a learner with the right structure realises it" is confounded with information. "Mostly absent in practical hosts" is not established, because the estimator is a lower bound and the equivalence criterion is not applied (SHADE's interval exceeds ±0.1). The predictive claim is supported in-family only.

*Q6.* The single most valuable addition is a pre-registered (public) out-of-family prediction study using a bracketed Φ estimator with intervals. Soften "nothing to gain" to "no detectable potential; absence established in k cells". Also drop "structure, not information" unless E4 supports it.

SCORES: content_novelty=55; overall=50; relevance=4; originality=2; soundness=3; evaluation=3; significance=2; clarity=2; ceiling=67; recommendation=weak reject; confidence=4
