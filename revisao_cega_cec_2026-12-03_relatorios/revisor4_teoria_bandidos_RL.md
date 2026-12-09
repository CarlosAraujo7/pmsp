**Referee report: "Potential and Structure in Online Operator Learning: A Budget-Fair Audit with an Exactly Solvable Laboratory" (IEEE CEC 2027)**

Reviewer lens: bandit theory and RL (Bayesian control, Thompson sampling, partial observability, offline vs online learning, DAC, the proposition and its proof). I cover the whole paper.

---

**A. Claimed contributions**

C1. A budget-fair audit protocol. A learner is compared with a ladder of offline competitors that use the same action space (validated action, mixture, one-switch schedule, static distribution), at matched budget and with tuning cost priced. The protocol defines two estimands: *potential* Φ = I − C (what an informed policy gains over the best offline competitor) and *efficiency* (L − C)/Φ.
C2. A hidden-quality extension of the RLS_1/RLS_2-on-LeadingOnes control benchmark with exact values, plus a proposition that the myopic policy is optimal when q is known.
C3. Empirical claims. In the laboratory, model-based Thompson/Bayes learners beat the validated schedule and generic learners do not. In 73/90 practical cells there is no potential. A probe-then-commit DE learner with an offline class model realises 0.87–0.99 of the potential of the hidden BBOB function label, but only for functions it was trained on.

---

**B. Novelty audit**

**C1 (audit, potential, efficiency).**
- What is already known:
  - Efficiency is the "closed gap" measure from algorithm selection, (SBS − AS)/(SBS − VBS): Rice 1976 [40]; Bischl et al., AIJ 2016 [41]; Lindauer et al., "The algorithm selection competitions 2015 and 2017", AIJ 2019.
  - Potential is a value-of-information quantity. It is the dynamic analogue of the VBS−SBS gap and closely related to the switching potential of Vermetten et al. (GECCO 2019 [26]; 2020 [27]).
  - Requiring a tuned static competitor is long-standing advice: Hooker 1995 [42]; Karafotias et al. 2015 [12]; Aleti & Moser 2016 [2]; Tanabe & Fukunaga 2020 [32] (parameter control against an oracle). Offline-vs-online comparisons: Francesca et al. 2011 [13]; Yuan et al. 2014 [14].
  - Chen, Buzdalov, Doerr & Dang (FOGA 2023, "Using automated algorithm configuration for parameter control"; unverified title) use tuned controls as baselines on theory benchmarks.
- What is new: the action-space-parity rule, the explicit ladder (mixture and schedule as rungs), and the "measure Φ before building the learner" framing.
- Novelty: 2/5. It is good practice made systematic, not a new concept. It stands as a methodological recommendation, not a stand-alone CEC contribution.

**C2 (hidden-quality laboratory and proposition).**
- What is already known:
  - The benchmark is Biedenkapp et al. GECCO 2022 [19]. Lissovoi, Oliveto & Warwicker ECJ 2020 [17] and Doerr et al. GECCO 2018 [22] study the same RLS_k selection.
  - Doerr, Doerr & Yang ("Optimal parameter choices via precise black-box analysis", GECCO 2016 / TCS 2020) already exploit the fact behind the proposition for RLS_k on LeadingOnes: free-rider gains are geometric and do not depend on the operator. With that fact, the fitness-dependent choice that maximises the improvement probability is optimal for expected optimisation time.
  - The proposition moves this to a fixed-budget, pathwise (coupling) statement. That is correct but routine.
  - The hidden-q construction is a hidden-parameter / latent MDP: Doshi-Velez & Konidaris, IJCAI 2016 (HiP-MDP); Kwon et al., NeurIPS 2021 (latent MDPs; unverified details).
  - Solving it with a known model and a prior is Bayes-adaptive RL (Duff 2002; Ghavamzadeh et al., FnT ML 2015). The Thompson learner is posterior sampling (Russo & Van Roy, Math. OR 2014; Osband, Russo & Van Roy, NeurIPS 2013).
  - The finding that "the Bayes learner that stops playing the informative arm is brittle" is the classical incomplete-learning failure of myopic Bayesian control: Rothschild 1974; Easley & Kiefer, Econometrica 1988; Harrison, Keskin & Zeevi, Management Science 2012 (myopic pricing with a two-point prior gets stuck). None of these are cited.
- What is new: putting this into an EC control benchmark with exact values, so efficiency can be measured exactly.
- Novelty: 2.5/5. Useful as an instrument. As a scientific finding ("structure plus exploration realises potential") it is expected.

**C3a (potential audit in practical hosts).**
- New negative evidence over several hosts, consistent with [13]–[16]. Novelty 3/5 as evidence. The estimator is weak, though (see C).

**C3b (DE hidden label).**
- What is already known:
  - Per-run algorithm selection from early-trajectory features: Kostovska et al. PPSN 2022 [28]; Jankovic & Doerr's adaptive landscape-aware selection (GECCO 2020; unverified exact venue).
  - Identifying BBOB functions from features is known to be easy: Renau et al., EvoApplications 2021 (BBOB function classification via ELA).
  - Failure to generalise to unseen functions under leave-one-function-out is well documented in the ELA-based selection literature (Kerschke & Trautmann, ECJ 2019).
- The paper itself calls this per-run algorithm selection "in its simplest form".
- Novelty: 2/5. The delta is the potential/efficiency accounting and the passive-probe observation.

---

**C. Soundness audit**

**Strengths**
- Exact Markov-chain values in the laboratory, checked against simulation (within 4 SE in 10 cells).
- The DE probe forks the state, so all rungs are paired.
- A confirmation on fresh instances 16–25 with frozen models: gain +1.27 decades, efficiency 0.87, 9/10 registered predictions held.
- Leave-one-function-out check reported honestly (loses up to 5.6 decades).
- The ceiling cell (c = 0.6: Φ = 0.3, gain −0.03 ± 0.04) acts as a sanity control.
- The tie-breaking lock-in diagnosis (P(a_t = 0) bound explaining 84% of the share; order-invariance permutation test in 17/19 cells) is a concrete, useful negative result about standard tabular Q-Learning.
- Limitations are stated candidly.

**Major threats**

1. **The informed oracle is the wrong ceiling under partial observability.** In the laboratory, I is the q-known oracle. No online learner can reach I: some of Φ is information that is only revealed through costly RLS_2 trials. The right benchmark for "how much of the realisable potential does a learner capture" is the Bayes-optimal policy of the POMDP/BAMDP. The state is (level, t, posterior over q ∈ {0.3, 1, 3}), which is two-dimensional on the simplex. It can be computed by dynamic programming with a discretised posterior at n = 100–400. Without it:
   - "Efficiency 0.25–0.89" mixes learner suboptimality with irreducible information cost.
   - The rise with n is largely posterior consistency (more trials per run), not structure.
   - We cannot tell whether Thompson is near-optimal or far from it.
   - The paper's own Proposition covers only the trivial known-q case. The interesting hidden-q case has no formal result at all.

2. **Model knowledge versus learning is confounded in the laboratory.** The structure-aware learners know P_k(i) as a function of the level and choose by level. The offline rung is a *time-based* one-switch schedule. A model-knowing but non-learning policy (myopic under the prior mean, or the best level-threshold policy for the prior mixture) is a closed-loop offline policy that sits between the two. I expect it to capture a large part of the +0.7 to +3.3 points. Until that rung is reported, the headline "only a learner that models the process (and explores) beats the best offline schedule" cannot be attributed to in-run learning about q. The DAC literature's offline policies are state-dependent ([19], [23], [24]). The ladder should include an offline-tuned level-dependent policy with the same actions; the paper's own parity rule would seem to require it. As it stands, the "barrier is structure, not information" claim (p. 3) is untested.

3. **The potential proxy does not predict in the practical hosts, according to the paper's own Table II.** Practical hosts:
   - With potential: 3 of 17 cells beyond the margin (18%).
   - Without potential: 9 of 73 beyond (12%).
   - DE parameters: 2/5 vs 5/19 (26%) beyond in cells *declared to have no potential*.
   - DE strategies: 4 of 24 beyond with Φ = 0.

   So (a) the proxy hardly discriminates where it matters, and (b) learners beat the competitor in cells where the abstract states "there is nothing to gain beyond the offline competitor". That confirms the proxy is a loose lower bound (heterogeneity plus one-switch dynamics), as the limitations section admits, and it contradicts the abstract's wording.

   The rank correlations of 0.82 and 0.78 come from settings where potential is large by construction (lab, function label) or from the correlation of learner gain with validated-action gain. Neither supports a predictive claim in practical hosts.

   Counting 90 "cells" also pseudo-replicates: 42 are P||Cmax variants of one host, and units within a host are not independent.

4. **"Potential is nearly absent" is relative to what the proxy can see.** Φ is estimated from per-instance static choice and a one-switch schedule. It cannot see value from state feedback (closed-loop control on stagnation, diversity, etc.), which is exactly what online learners are supposed to exploit. "Absent" should read "not detected by an open-loop proxy". An upper-bound or closed-loop estimate is needed before a negative claim of this strength. One option: the gain of an offline-trained state-feedback policy (DAC-style) evaluated on test runs.

5. **The DE label experiment concentrates potential in a few functions.** Bent Cigar and the two Rosenbrocks carry 86% of the label potential (32% on fresh instances, where the registered prediction failed). Means of log10 error over 24 functions are dominated by these. The "efficiency 0.99" is essentially "the LDA recognises these functions and looks up their best strategy". Instances 6–25 are BBOB transformations of functions in the training set, so this is closer to in-distribution classification than to learning.

   Efficiency is also measured against the label commit with the *same* probe. The validated schedule with the label known reaches +1.47 vs +0.86 for the Bayes learner, so the full label potential is not realised.

   "Exploration does not pay in DE" holds for this host (default strategy feedback already identifies the function). It should not be stated as a general finding.

6. **Statistics and registration.**
   - The equivalence margins (0.05, 0.1 decade, 0.5 points) are host-specific and chosen by the authors. The cell counts depend heavily on them; no sensitivity analysis is given.
   - Tests use functions as units (n = 24) while claims are per-instance.
   - Registration is an internal hash-stamped log. Batteries were sequential, and only 96/152 (63%) of predictions held. The paper uses "predictions were registered" rhetorically in the abstract, but the hit rate does not show predictive power. It would help to break down which kinds of prediction failed.
   - The generic laboratory learner is selected on the test runs. That favours the generic learners, which is conservative for the thesis, so this is fine.

7. **Proposition: correct but narrow.** The coupling is valid. Given the jumps (operator-independent, which holds for RLS_k on LeadingOnes because flipped positions beyond i+1 stay uniform), the level is monotone in the improvement count m. At each m, any policy's per-trial success probability is ≤ p*. So with shared uniforms the myopic policy's waiting times are pathwise no longer, and M_T^myopic ≥ M_T^π.

   But this is essentially known (see C2), and it is the least interesting case. The hidden-q facts the paper relies on have no formal statement:
   - Bayes-myopic is not optimal.
   - A Thompson-type policy has bounded loss.
   - The loss vanishes as n grows.

   The paper also calls the Proposition the reason "the potential is measurable before the learner exists". It only says the oracle is computable, not that Φ is estimable from offline data in general.

**Abstract claims not carried by the evidence**
- "In 73 of 90 cells … there is nothing to gain beyond the offline competitor": no. The proxy is a lower bound, and learners are beyond the margin in 9 of those 73 cells.
- "Learners that model the process and explore beat it": not attributable to learning without the model-knowing non-learning rung.
- "Measured before any learner is built" combined with "predictions held": the practical-host 2×2 shows almost no discrimination.

---

**D. Scores and recommendation**

| Criterion | Score |
|---|---|
| Content and novelty | 54 |
| Overall | 50 |
| Relevance | 4 |
| Originality | 2 |
| Soundness | 3 |
| Evaluation | 3 |
| Significance | 3 |
| Clarity | 2 |
| Ceiling | 67 |

On clarity: the text is extremely dense and full of numbers, the ladder and estimands are defined in one paragraph, and the figures are small. Readers outside the authors' internal vocabulary ("rung", "pooled commit", "Entry 297") will struggle.

**Recommendation:** weak reject.

**Three things that would move my score up by 10 points:**
1. Compute the Bayes-optimal hidden-q policy and report efficiency against it, together with a model-knowing, non-learning level-feedback rung.
2. An upper-bound or closed-loop potential estimate for the practical hosts. Either it confirms absence, or it is reconciled with the 9/73 cells where learners already beat the competitor.
3. A formal result for the hidden-q case (see E-F1/F2).

---

**E. How to improve the content** (ranked by expected gain per unit of effort)

**Methods**

- **M1. Bayes-optimal (BAMDP) ceiling and a "realisable potential" decomposition.**
  - What: Solve the hidden-q POMDP by DP over (i, t, discretised posterior). Split Φ = Φ_info-cost + Φ_realisable, where Φ_realisable = B* − C, and report efficiency as (L − C)/(B* − C).
  - Why: it separates learner quality from irreducible information cost. That is the central question of the paper.
  - Effort and risk: 4–6 days, feasible at n ≤ 400 (posterior over 3 atoms, 2-D grid). Risk: Thompson may be close to B*, which would weaken "structure matters" in its strong form. That is still a clean result.
  - Gain: +5.

- **M2. Missing rungs.**
  - What: (a) A model-aware non-learning policy (myopic under the prior mean, or the best level-threshold policy for the prior mixture, computed exactly). (b) An offline-trained state-feedback (DAC-style) policy with the same actions, for the laboratory and for DE.
  - Why: it fixes the model-knowledge vs learning confound (threat 2) and applies the paper's own parity rule.
  - Effort and risk: 3–5 days. Risk: (a) may capture most of the gain, which forces a reframing.
  - Gain: +5.

- **M3. Two-sided potential estimator.**
  - What: Keep the open-loop lower bound and add an upper bound, for example the gain of a hindsight per-run oracle over the same action space, or the closed-loop policy from M2 evaluated on held-out runs. Report Φ as an interval and classify cells as potential-absent only when the upper bound is below the margin.
  - Why: it makes the negative claim defensible (threats 3–4).
  - Effort and risk: 1 week. Risk: wide intervals.
  - Gain: +4.

- **M4. Information-directed probe.**
  - What: In DE, choose the probe length K and the probe strategy by expected value of information (Russo & Van Roy's information-directed sampling, or a stopping rule on the posterior), instead of a fixed K.
  - Why: it turns the "exploration doesn't pay" anecdote into a principled trade-off.
  - Effort and risk: 4 days. Risk: low.
  - Gain: +2.

**Formal content**

- **F1. Value of learning bound.**
  - Candidate statement: for the hidden-q laboratory with prior π over a finite Q, B* − C ≥ E_q[I_q] − C − δ(n), where δ(n) ≤ c·√(log|Q| / N_2(n)) and N_2(n) is the expected number of informative trials before the switch level n/2. So the realisable fraction of Φ tends to 1 as n grows.
  - Why: it would explain the efficiency curve in Table I formally.
  - Gain: +3.

- **F2. Incomplete learning of the myopic Bayes policy.**
  - Candidate proposition: if, under some posterior reachable with positive probability, RLS_1 has the higher posterior-mean success rate at all remaining levels, then Bayes-myopic stops sampling RLS_2 forever. Its belief freezes, and its loss relative to B* is bounded below by a positive constant times n.
  - Connect to Harrison, Keskin & Zeevi 2012.
  - Gain: +2.

- **F3. Decomposition identity for the ladder.**
  - Candidate statement: Φ = H_inst + H_dyn + H_state + H_info, where the terms are, in order, per-instance heterogeneity, open-loop dynamics, state-feedback value and in-run information value. Give conditions (e.g. stationarity of the operator ranking given the state) under which H_dyn = H_state = 0.
  - State which terms each proxy estimates. This would make "the potential estimator is a lower bound" precise and testable.
  - Gain: +3.

- **F4. Identification of Φ from offline data.**
  - Candidate statement: give conditions (a finite class mixture and probe features with sufficient statistics) under which Φ for a hidden label equals the expected per-class regret of the pooled competitor, and so is estimable from tuning runs without building a learner.
  - This would give the "measurable before the learner exists" claim real content.

**Evidence**

- **E1. A second laboratory with a different hidden variable.** For example OneMax with a hidden best mutation strength, or LeadingOnes where the hidden variable shifts the optimal switch level rather than scaling one operator. This tests whether the conclusions are artefacts of the multiplicative-q design. 5 days. Gain: +3.
- **E2. Margin-sensitivity curves and host-level (not cell-level) inference** for Table II, plus a 2×2 table with Fisher or permutation tests per host. 2 days. Gain: +2. Risk: it confirms the proxy does not discriminate. Report that honestly.
- **E3. DE label experiment robustness.** Remove the three dominant functions and report again. Use a different dimension (D = 20) and a different budget. Run a cross-family test (train on BBOB, test on CEC-2017-type functions) to quantify the "known family" limitation. 4 days. Gain: +3.
- **E4. A host with suspected state-feedback value.** For example DE with restarts or stagnation, or ALNS with very long runs, where learners are known to help. This checks that the audit can detect potential when it exists outside constructed settings. 1 week. Gain: +3.

**What to cut for room:** the scheduling/routing paragraph (move it to the supplement), most of "Mechanisms" except lock-in, Table V (redundant with the text), and some of the generic-learner enumeration.

**Journal version:** all of the above, full per-host tables, and the BAMDP analysis with the F1/F2 proofs. Add a section relating the estimands formally to closed-gap and VPI. Include the complete registration record, including the failed predictions.

**The best version of this paper:** a paper about the *value of information in operator control*. It would define the ladder decomposition (F3) and compute the Bayes-optimal ceiling exactly in one or two theory benchmarks (M1, F1, F2). The headline would be that what online learning can add equals the in-run information term, which is small unless the run reveals a hidden variable the offline competitor cannot condition on. The paper would then show, with a two-sided estimator, where practical hosts sit. Cut the "only structure-aware learners succeed" rhetoric (expected under a known model and prior). Present the DE label study as a case of per-run selection with a measured potential, not as a learner contribution.

---

**F. Answers to the authors' questions**

**Q1.** Mostly known good practice, systematised. Efficiency is the closed-gap ratio of algorithm selection. Potential is a VPI/VBS–SBS analogue, close to Vermetten et al.'s switching potential. The genuine delta is action-space parity and the mixture/schedule rungs. That is CEC-useful but not CEC-novel unless backed by formal decomposition and a closed-loop rung.

**Q2.** It is a meaningful instrument because the values are exact, but it is a small extension of [19]. The conclusion does not follow as stated. The learners know the model and the prior, and the offline rung is open-loop and time-based. A model-knowing level-feedback non-learner and the Bayes-optimal policy are needed before attributing the gain to learning plus exploration.

**Q3.** It is a lower bound that sees only open-loop heterogeneity and dynamics, with host-specific margins. Table II shows learners beat the competitor in 9 of 73 "no-potential" cells and only 3 of 17 "potential" cells. The reanalysis is not circular, but it is barely informative as a predictor and does not support "nothing to gain".

**Q4.** It is informative mainly as a confirmation on fresh instances. Conceptually it is per-run algorithm selection with an easy classification task. The conclusions:
- Efficiency ≈ 1: yes, but only relative to the same-probe label commit.
- The passive probe beats the class-agnostic strategy: yes.
- Exploration does not pay: host-specific.
- Unsafe for unseen functions: yes.

The biggest threats are concentration in three functions and the known-family setting. Seeds are paired by forking, so seed differences are not the issue.

**Q5.** Partly. "Where it exists only structure realises it" is supported in constructed settings but confounded (Q2). "Mostly absent" overreaches given a lower-bound proxy. "Measurable before the learner" is supported in the lab and the label setting, where potential is known by construction, but not in the practical hosts.

**Q6.** The single most valuable addition is the exact Bayes-optimal ceiling with the ladder decomposition (M1 plus F3). Soften the claim that practical hosts have no potential, and drop the general claim that exploration is not needed.

SCORES: content_novelty=54; overall=50; relevance=4; originality=2; soundness=3; evaluation=3; significance=3; clarity=2; ceiling=67; recommendation=weak reject; confidence=4
