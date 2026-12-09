**Referee report: "Potential and Structure in Online Operator Learning: A Budget-Fair Audit with an Exactly Solvable Laboratory" (IEEE CEC 2027)**

**A. Claimed contributions**

C1. A budget-fair audit for crediting online operator learners. A learner is compared with random control at matched budget and with a ladder of offline competitors that use the same action space: validated action, mixture, one-switch schedule and static distribution. Two estimands go with it: *potential* Φ = I − C and *efficiency* (L − C)/Φ.
C2. An exactly solvable laboratory: RLS₁/RLS₂ on LeadingOnes, with a hidden per-run quality q that scales the success probability of RLS₂. Generic learners stay below the validated schedule. Bayes and Thompson learners, which know the process, beat it by 0.7 to 3.3 points. The paper adds a proposition that the myopic policy is optimal when q is known.
C3. A potential audit across practical hosts (DE/BBOB strategies and parameters, P||Cmax, plus other hosts). In 73 of 90 cells there is no potential, and SHADE is at parity with a validated static (F, CR) distribution.
C4. A probe-then-commit learner for DE with a hidden function label (LDA on probe features). Its efficiency is about 0.99 for known functions, it gains +0.59 decades on fresh instances, and it is unsafe on unseen functions.

**B. Novelty audit**

*C1 (audit and estimands).*
- Known: per-instance oracles and the "share of the VBS–SBS gap closed" metric are standard in algorithm selection (Rice 1976; Bischl et al., AIJ 2016; Kerschke et al., ECJ 2019). Parameter control has been benchmarked against oracles and tuned static baselines (Karafotias et al., TEVC 2015; Tanabe & Fukunaga, TCyb 2020). Static tuning as the fair baseline is long-standing (Francesca et al. 2011; Yuan et al. 2014). Switching potential between algorithms during a run was quantified on BBOB (Vermetten et al., GECCO 2019/2020). DACBench (Eimer et al., IJCAI 2021) and the theory-inspired DAC benchmarks (Biedenkapp et al., GECCO 2022) compare against optimal and static policies.
- New: the explicit rule that the competitor must share the learner's action space (for example, SHADE against a validated *distribution*, not a 12-pair grid). Also new are the decomposition of the informed–offline gap into heterogeneity, dynamics and validation error, measured *before* a learner is built, and the packaging of all this as a checklist.
- Novelty: 2.5/5. It is a useful methodological consolidation, but each piece has close precedent. "Efficiency" is the gap-closed metric of algorithm selection, applied to an oracle relative to the best offline rung rather than to the SBS. The contribution stands as a well-argued good-practice paper, not as a new concept.

*C2 (laboratory and proposition).*
- Known: LeadingOnes with RLS_k and fitness-dependent control is the canonical exactly analysable DAC benchmark (Doerr, Doerr & Yang, "Optimal parameter choices via precise black-box analysis", TCS 2020; Biedenkapp et al. 2022). For expected runtime, the optimal fitness-dependent choice is known to be the one that maximises the per-level success probability, which follows from the free-rider structure. Hyper-heuristics with learning periods on LeadingOnes are analysed in Lissovoi et al. (ECJ 2020) and Doerr et al. (GECCO 2018).
- New: (i) a per-run hidden latent variable that makes the problem a POMDP/Bayesian bandit, with exact values computed by a forward recursion; (ii) a fixed-budget, pathwise coupling version of myopic optimality, which as far as I know adds little beyond the runtime result.
- Novelty: 3/5 for the hidden-q extension and 2/5 for the proposition. The extension stands, but the paper should credit Doerr–Doerr–Yang directly for the optimality structure. The proposition currently reads as if it were new.

*C3 (potential audit across hosts).*
- Known: the finding that tuned static configurations match adaptive DE is not new. Tanabe & Fukunaga 2020 benchmarked PCMs against an oracle and found limited benefit, and several studies report that SHADE's adaptation gains little over a well-tuned distribution. "Learning operator selection rarely beats tuned static" appears in Turkeš et al. (EJOR 2021) for ALNS.
- New: a common estimator applied across hosts, and the observation that the per-function DE label, not the instance or the state, carries the value.
- Novelty: 2.5/5. It is informative as a negative result, but it is a descriptive reanalysis (the authors say so), and the estimator has the weaknesses discussed in C below.

*C4 (DE hidden-label probe-then-commit).*
- Known: this is per-run algorithm selection from trajectory features (Kostovska et al., PPSN 2022, which the paper cites; Jankovic & Doerr's trajectory-based and ELA-based landscape-aware selection, about 2020–2021, unverified exact venue). Function identification on BBOB from ELA features is near-perfect within the 24 functions (Kerschke & Trautmann, ECJ 2019; Muñoz et al. 2015 survey, unverified). Under leave-one-function-out it is known to collapse.
- New: framing the result as "realising the potential", the zero-cost probe that plays the pooled strategy, and the efficiency numbers.
- Novelty: 2/5. The paper itself says "not as a new method". The results (0.99 within family, unsafe under LOFO) are what the algorithm-selection literature would predict.

**C. Soundness audit**

*Strengths.*
- The laboratory gives exact expected values. Simulated means match them within four standard errors, and the paired design (shared q and initial level) is sound.
- The myopic-optimality coupling looks correct. At improvement count m every policy is at the same level ℓ_m because the free-rider jumps G are coupled by count, so maximising the per-trial success probability reaches every count first, pathwise.
- The action-space parity point is well executed. The registered validated distribution (+0.81) against SHADE (+0.83, a difference of +0.016 with interval [−0.14, +0.17]) is a clean and useful control.
- The lock-in diagnosis (Q-Learning tie-breaking by the lowest index; order effect in 17/19 cells, none with random ties) is a concrete, reproducible catch that matters for the learnheuristics literature.
- Margins, Holm correction, equivalence intervals, the fresh-instance confirmation (instances 16–25) and LOFO are all welcome.

*Threats.*

1. **The laboratory's headline result follows by construction.** The structure-aware learners are given the transition model and a prior over q ∈ {0.3, 1, 3}. Only RLS₂ is informative about q. Given that, a Bayesian/Thompson learner beating a q-agnostic schedule is close to a corollary of the value of information in a Bayesian bandit. The informative finding is not "structure beats generic". It is the quantitative efficiency curve (0.25 → 0.89 as n grows) and the brittleness of Bayes-myopic. Fig. 1c helps: with the fine grid Thompson keeps +0.4 to +0.6. However, there is no learner in between: one that knows the operator family but has to learn the success-probability curve online, or a meta-learned prior. Without one, the conclusion that "the barrier of the generic learners is structure, not information" is underdetermined. The generic learners also lack the level i as state, so part of their shortfall is simply missing state.
2. **The potential estimator is a lower bound with host-specific margins.** In practical hosts Φ is "cross-fitted gain of the best action per instance over the class choice" plus the best schedule over the best single action. That ignores state-dependent control, which is exactly what DE parameter control and AOS claim to exploit. So "no potential in 73/90 cells" means "no potential detectable by per-instance or one-switch oracles". The paper admits Φ "does not bound the gain of a learner" (Limitations ii). Yet the abstract says "in practical hosts the potential is nearly absent", which overreaches.
   - Margins of 0.05 points (scheduling), 0.1 decade (DE) and 0.5 points (laboratory) are set per host, so the 73/90 count is not commensurable across hosts.
   - The cells are also not independent: 42 P||Cmax cells share instance families, and 24+24 DE cells share functions. A cell count used as evidence for the thesis is pseudo-replicated.
3. **The predictive claim is weak.** "Potential measured on tuning runs predicts where the learner gains" rests on rank correlations of 0.82 (DE label) and 0.40 (SHADE). In the laboratory, potential exists in 7/7 cells and the structure-aware learner is beyond the margin in 7/7. That is near-tautological, because the potential there is the exact oracle gap and the learner is a near-oracle. In practical hosts, potential is rarely positive, so the "prediction" is mostly that nothing gains where nothing can gain, which is uninformative about the predictive direction. The DE strategy-selection result (14 learners, none gains, mean −0.05 to −1.50) is consistent with "no potential". It is equally consistent with "these learners use a misaligned credit", which the authors themselves show (§IV-D: the success rate is a proxy, and the highest-success action is the validated one in only 5/24 functions). So absence of learner gain cannot be attributed to absence of potential, because the confound is uncontrolled. The 96/152 "registered predictions held" figure is uninterpretable without knowing which failed and why. A 63% hit rate is not strong support for a predictive theory, and the registry is internal, not public.
4. **The DE label experiment.**
   - (a) The function is the unit: 24 units, and 86% of the potential is carried by three functions (Bent Cigar, Rosenbrock ×2), dropping to 32% on fresh instances, as the authors report.
   - (b) "Efficiency 0.99" is relative to the label commit using the *same* probe. It therefore measures classification accuracy on a closed 24-class problem, which is known to be easy, not control quality.
   - (c) "+0.59 decades over the best class-agnostic strategy" compares against the pooled single strategy. But the probe-only-pooled learner is level with the strategy validated per function (+0.01). So it adds nothing beyond knowing the label, which is the point, but it is also the trivial upper target.
   - (d) LOFO shows losses of up to 5.6 decades. The method is therefore unsafe in exactly the setting that matters (new problems), so the "probe-and-classify realises the label potential" claim is restricted to a closed world.
   - (e) "Exploration does not pay in DE" is drawn from one probe design (random strategies per generation, K = 200). A softer probe (for example epsilon-mixing around the pooled strategy) was not tested, so the claim is too general.
   - (f) Several results are marked post hoc (the K = 200 pooled probe on instances 6–15), and the dagger notes make clear that registration was sequential.
5. **Baselines and generality.**
   - The DE setup is D = 10, population 100, 1,000 generations, and a single operator (current-to-pbest) for parameter control. No D = 20/40, no L-SHADE population reduction, no budget variation. "SHADE at parity" may not hold at higher D or smaller budgets, where adaptation is reported to matter more.
   - The "best generic learner" in the laboratory is chosen as the best variant on the test runs. That favours the generic side, which is acknowledged and acceptable.
   - Q-Learning conclusions are implementation-specific (zero-initialised table, tie rule).
6. **Causal language.** Phrases like "where it exists only a learner with the right structure realises it" generalise from one synthetic laboratory with known structure and one closed-world classification task. That is two existence proofs, not a law.

*Abstract claims not carried:* "the potential ... can be measured before the learner is built" (only as a lower bound, and with a confounded learner failure); "in practical hosts the potential is nearly absent" (lower-bound estimator, host-specific margins, pseudo-replicated cells); "Predictions were registered" (internal log, 63% held).

**D. Scores and recommendation**

- Content and novelty: 56
- Overall: 52. The paper is extremely dense: numbers stacked in every sentence, 5 tables and 2 multi-panel figures in 8 pages, and many forward references to internal "Entries". A CEC reader will struggle.
- Relevance 5, originality 3, soundness 3, evaluation 3, significance 3, clarity 2.
- Ceiling: 68.
- Recommendation: weak reject. It is close to borderline on content, but the overall presentation and the overreach in the abstract pull it down.

Three things that would each add about 10 points:
- (1) A learner that has to learn the structure, not be given it, and that realises the laboratory potential. This separates "structure" from "oracle knowledge".
- (2) A potential estimator that includes state-dependent oracles in DE, for example a DAC-style policy trained offline per function, so that "no potential" is not just "no per-instance or one-switch potential".
- (3) A clean test of the predictive claim in which credit misalignment is removed, so that learner failure can be attributed to absence of potential.

**E. How to improve the content**

*Method proposals*

- **M1. A state-conditioned potential estimator (an offline DAC oracle).** For each DE function, train a small offline policy that maps a few run-state features (diversity, stagnation, generation fraction) to strategies or (F, CR), by irace or CMA-ES over linear-policy weights on the tuning instances. Then define Φ_state = DAC − C.
  - (ii) Without it, "no potential" is a statement only about the weakest oracle family, and reviewers will say exactly that.
  - (iii) About 5–7 days; feasible with the numba DE.
  - (iv) Risk: it reveals state potential that learners miss. That would actually strengthen the "structure" thesis but undercut "potential is absent".
  - (v) +5.
- **M2. Credit-alignment correction.** Replace success-rate credit with an aligned credit: log-error improvement attributed per strategy by counterfactual or differences in individual offspring outcomes (fitness-improvement rank credit as in Fialho et al.). Re-run the 14 learners.
  - (ii) This decouples "no potential" from "wrong reward" (Threat 3).
  - (iii) About 3 days.
  - (iv) Risk: learners still fail. That is fine, and it supports the thesis.
  - (v) +4.
- **M3. A learner that learns the structure.** In the laboratory, use a hierarchical Bayesian learner that infers both the level-dependent success curves (monotone regression across runs, meta-learned on tuning runs) and q. Alternatively, use a recurrent policy meta-trained offline on tuning runs (an RL² style learner) with level i as input.
  - (ii) Answers Q2: does "structure" have to be given?
  - (iii) About 5 days.
  - (iv) Risk: low efficiency. Still informative.
  - (v) +4.
- **M4. A potential decomposition with confidence intervals and a bias correction** for the max-over-actions selection bias in the cross-fitted heterogeneity term, for example by nested cross-fitting. This makes the 73/90 count inferentially valid. About 2 days, +2.

*Formal proposals*

- **F1. A value-of-information bound in the laboratory.** Proposition: for prior π over q and horizon T, I − C ≤ E_π[ max_policy V(q) ] − max_policy E_π[V(q)], with equality for the informed oracle. The realisable potential of any non-anticipating policy is bounded by T·(expected information gain about q from RLS₂ samples) × (per-step regret of misclassification). This would give an analytic efficiency curve in n to compare against the observed 0.25 → 0.89. About 1–2 weeks. Risk: moderate, because it may be loose. +4.
- **F2. An identification result for potential.** Definition: a host has *state potential* if there exist two states s, s′ reachable under the best offline policy whose optimal actions differ, with a value gap above δ. Theorem candidate: if the optimal action is constant over every reachable state and the instance class is homogeneous (no latent variable), then every non-anticipating online learner has expected gain ≤ C + O(regret of learning that constant), so efficiency ≤ 0. This formalises "learning cannot pay without heterogeneity or dynamics". About 1 week. Low risk. +3.
- **F3. Credit alignment.** Define a credit r_t as *aligned* if argmax_a E[r_t | a, s] = argmax_a Q*(s, a) for all s. Proposition: under a misaligned credit, any consistent bandit converges to a policy with gain strictly below the validated action whenever the argmax differs on a set of positive occupancy. The laboratory provides an exact example (the proxy credit flips the sign). This formalises §IV-D and connects it to the DE failure. About 4 days. +3.
- **F4. Credit to prior work.** Restate the proposition as a fixed-budget, pathwise extension of the Doerr–Doerr–Yang fitness-dependent optimality, and give the case where the free-rider distribution depends on the operator, where myopic optimality fails. A counterexample is a valuable addition. About 3 days. +1.

*Evidence proposals*

- **E1. DE across D ∈ {5, 20, 40}, budgets ×0.1 and ×10, with L-SHADE (population reduction) and the CEC2017/2022 suites.** Tests whether "SHADE at parity with a validated distribution" survives where adaptation is reported to matter. About 5 days of compute. Risk: parity breaks at high D, which is interesting either way. +4.
- **E2. A second latent-variable host in a practical problem.** For example, P||Cmax instances with a hidden processing-time distribution family (uniform, bimodal, correlated) mixed within a class, so that per-run heterogeneity is planted. Check whether the potential estimator detects it and a structure-aware learner realises it. This is a planted-effect validation of the whole pipeline in a practical host. About 4 days. +4.
- **E3. An open-world DE label test.** Train the class model on BBOB and test on functions outside the family (CEC2017 hybrids, or BBOB with random rotations and compositions). Add a safety fallback (commit only when posterior entropy is below a threshold, else pooled) and report the safety/efficiency frontier. This turns the "unsafe" negative into a method. About 4 days. +4.
- **E4. Units of analysis.** Use instance-level and function-level hierarchical models (mixed effects) instead of cell counts. Report the 73/90 audit with function clustering. About 2 days. +2.

*The best version of this paper.* Re-centre on one claim: "the gain of an online learner is bounded by an offline-measurable potential, and realising it requires (a) an aligned credit and (b) structure matched to the latent variable". Present the laboratory as the place where this is proven (F1, F3) and simulated exactly, and present DE as the practical test with a state-aware potential estimator (M1), aligned credit (M2), and an open-world probe with a safety fallback (E3). Cut the scheduling, ALNS and flowshop cell counts to one summary sentence, drop the "96/152 predictions" framing, and move the lock-in and depletion details to an appendix or the journal version. For the journal special issue, add the full multi-host audit with clustering (E4), the planted-latent practical host (E2), the D/budget sweep (E1), and the formal section F1–F3.

**F. Answers to the authors' questions**

*Q1. Is the audit of CEC-grade novelty?* Mostly known good practice, carefully applied. The delta is: (i) the action-space parity rule (the SHADE vs validated distribution control is the best illustration); (ii) measuring an informed–offline gap before building a learner. Gap-closed metrics (VBS/SBS), switching potential (Vermetten et al.), DAC benchmarks with optimal policies (Biedenkapp et al. 2022) and PCM-vs-oracle benchmarking (Tanabe & Fukunaga 2020) already cover most of it. To be CEC-grade, it needs a formal identification result (F2) or a state-aware estimator (M1).

*Q2. Is the hidden-quality laboratory meaningful or a toy?* It is a meaningful small extension: a latent per-run variable turns the known LeadingOnes DAC benchmark into a Bayesian control problem with exact values. "Only a learner that models the process beats the schedule" largely follows by construction, since those learners are given the model and a prior. What is informative is the efficiency curve and the brittleness of the non-exploring learner. To make the claim non-trivial, add a learner that must learn the structure (M3).

*Q3. Is the potential estimator sound?* It is sound as a lower bound only. Because it omits state-dependent oracles and uses host-specific margins, "absent" means "not detectable by the weakest oracles". It is not strictly circular. But the predictive use is weak: learner failure is confounded by credit misalignment, and the cells are pseudo-replicated. It is informative descriptively, and should be reported with clustering and bias-corrected intervals.

*Q4. Is the DE hidden-label experiment informative?* Only marginally beyond per-run algorithm selection. Efficiency 0.99 measures closed-set function recognition, which is known to be easy on BBOB. The fresh-instance confirmation is good practice. "Exploration does not pay" holds for this probe only. "Unsafe for unseen functions" is the most important and most expected result. The main threats, in order: the function as the unit with three functions carrying most of the potential, the closed family, then seeds. Differing seeds matter least, because the paper forks the state for every rung.

*Q5. Does the thesis follow from the evidence?* Partly. "Potential is measurable beforehand" holds as a lower bound. "Only learners with the right structure realise it" rests on two existence cases. "Mostly absent in practical hosts" is plausible but overstated given the estimator. The predictive claim is not well supported: in the laboratory it is near-tautological, and in practical hosts it is dominated by null cells and confounded by credit.

*Q6. Journal version.* The single most valuable addition is a planted-latent practical host combined with a state-aware potential estimator (E2 + M1). That validates the pipeline end-to-end where the truth is known. Soften "in practical hosts potential is mostly absent" to "not detectable by per-instance and schedule oracles". Drop the registered-prediction tallies as evidence.

SCORES: content_novelty=56; overall=52; relevance=5; originality=3; soundness=3; evaluation=3; significance=3; clarity=2; ceiling=68; recommendation=weak reject; confidence=4
