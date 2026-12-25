**Review: "What Can Online Operator Learning Add? The Value of Information, Measured with a Budget-Fair Audit and an Exactly Solvable Laboratory"**

I read all 8 pages, including Tables I-III and Figs. 1-2, and made a few literature searches. Derived numbers below are my own hand calculations from Table I.

## A. Claimed contributions

- **C1.** A budget-fair audit. A learner is compared with an "information ladder" sharing its actions (schedule, offline (t,i) policy, Bayes-optimal B*, oracle), with the estimands potential and efficiency.
- **C2.** An exactly solvable hidden-quality laboratory (RLS_1/RLS_2 on LeadingOnes). The value only in-run learning can add is 0.6-1.2 points; myopic and Thompson learners miss it, and a knowledge-gradient (KG) learner mostly captures it.
- **C3.** Formal statements: myopic optimality, a zero-layer corollary, and vanishing of the layer at O(n^{-1/2+ε}), plus the observation that it grows under drift.
- **C4.** A pre-run diagnostic: a latent-class model fitted on tuning runs ranks the in-run layer over 22 cells (Spearman 0.89).
- **C5.** DE evidence: a two-sided bound at D=10, a validated schedule that no learner reaches at D=20, and SHADE matched by a tuned static distribution.
- **C6.** A probe-then-commit learner that recovers a hidden BBOB label for known functions only.

## B. Novelty audit

**C1, novelty 2.5/5.**
- *Known:* The components are standard: EVPI (Howard 1966), Bayes-adaptive MDPs (Duff 2002), the closed-gap score of algorithm selection (Bischl et al., ASlib 2016), offline versus online operator selection (Francesca et al. 2011; Yuan et al. 2014), and switching potential (Vermetten et al., GECCO 2019 and 2020).
- *New:* The (t,i) rung sits explicitly between schedule and learner, so state feedback is separated from in-run inference. Many AOS papers conflate the two.
- *Verdict:* Useful, but not sufficient alone.

**C2, novelty 3/5.**
- *Known:* LeadingOnes with a known optimal portfolio policy is Biedenkapp et al. (GECCO 2022). Later work on RLS_k extends its state description (Chen, Buzdalov, Doerr, Dang, FOGA 2025). Hidden-parameter MDPs and KG are standard.
- *New:* The per-run hidden type, and exact values for all four rungs.
- *Verdict:* This is the core of the paper and it stands. That myopic Bayes under-explores and KG does better is, as the authors concede, "what this theory predicts".

**C3, novelty 2.5/5.**
- Myopic optimality is the fixed-budget version of Böttcher et al. (2010) and Doerr et al. (2020). The corollary is nearly definitional.
- The vanishing result is the interesting one, but the stated rate looks far from tight (Section C).
- *Verdict:* Promising but unfinished.

**C4, novelty 3/5.** I know of no equivalent diagnostic in AOS. It is validated only inside the model family that generated the problem. *Verdict:* Does not yet stand for practice.

**C5, novelty 2.5/5.** Forking all 25 policies from the same state with common random numbers is a good design. The matched static distribution for SHADE is the best practical idea in the paper, though its result is "inconclusive". *Verdict:* Useful evidence.

**C6, novelty 1.5/5.**
- *Known:* Per-run selection from trajectories is Kostovska et al. (PPSN 2022). Classifying BBOB functions from cheap features is well established (Renau et al., EvoApplications 2021). Failure on unseen problems is documented ("Have We Hit a Wall in Algorithm Selection Generalization?", arXiv 2501.17663).
- *Verdict:* Does not stand alone.

## C. Soundness audit

**Strongest evidence.**
- Exact rungs remove simulation noise from the denominators.
- The fitted-model comparison is fair: KG and the (t,i) policy get the same tuning runs.
- The action-space parity control for SHADE overturns an apparent win (+0.83 against +0.81).
- The authors report failures openly: the KG tie at n=400, shape misspecification, and registered scores of 2/5 and 3/5.

**Serious threats.**

1. **The vanishing rate appears loose, and Table I says so.**
   - The proof uses a fixed probe of n^a steps with a > 3/2, to beat O(√n) fluctuations over the whole run.
   - The rates separate early by a constant factor, so the level gap keeps growing. A probe of order n log n, followed by a line on i/t, should make the crossing probability polynomially small by a time-uniform Chernoff argument. That costs O(log n) levels, i.e. O(log n / n) in relative terms, not n^{-1/2+ε}.
   - At c=0.4, oracle minus (t,i) is 2.08, 1.49 and 0.94 points for n=100, 200 and 400. In levels that is 2.08, 2.98 and 3.76: increments of 0.90 and 0.78 per doubling. This looks logarithmic; √n growth would give 4.16 at n=400.
   - B* minus (t,i) is 0.98, 1.64 and 2.36 levels, with similar increments.
   - Three sizes prove nothing, and the 50-block restriction on π may matter as n grows. Still, the headline theorem probably describes the authors' probe, not the phenomenon.

2. **The n=1600 bound is uninformative.** The exact in-run layer is already 0.59 at n=400, c=0.4. The advertised bound at n=1600 for that c is also 0.59. "Bounds it by 0.5 to 0.7 points" therefore shows no shrinkage beyond n=400, and most of these values exceed the paper's own ±0.5 margin.

3. **The KG claim does not survive scale.**
   - At c=0.4, my capture estimates from Table I are 0.89 (n=100), 0.63 (n=200) and about -0.22 (n=400).
   - This is a downward trend, not an isolated "tie". The abstract's "0.63 to 1.0 for n ≤ 200" selects the favourable range.
   - The rule multiplies a one-step gain at the current level by the whole remaining budget. The value of knowing q expires once the level passes the thresholds, so over-testing is structural.

4. **The abstract omits the null for the D=10 bound.** It says the bound is "above the margin in 10" functions. Section IV-B says a noise-only null "is as large as the bound in all 10", and that the cross-fitted lower bound is below the margin in 23 of 24. The honest summary is that no two-segment potential is distinguishable from hindsight noise. The 13 zeros are floor effects, so the upper bound is informative almost nowhere.

5. **Information asymmetry at D=20.**
   - The strategy and the schedule are chosen per function; the online learners start without that label. The paper makes this caveat at D=10 but not in the D=20 headline.
   - Label knowledge is worth +0.47 to +0.61 decades at D=10, comparable to the +0.63 schedule gain. "None of 27 learners reaches it" therefore mixes the value of the label with the failure of online learning.
   - The pooled, class-agnostic strategy and schedule at D=20 should be the primary competitors.

6. **The learners may simply be poor.** Success-credit learners score -0.48 to -1.48 against random's -0.32, so all seven are worse than random. That indicates harmful credit or excessive greed, not a limit of online learning. No positive control in DE shows that any of these learners can exploit a potential that exists.

7. **"This potential is temporal, not in-run information" is over-claimed.** It rests on two offline rules (error at the cuts; two latent classes) fitted on five tuning instances per function. Failure of two models is not evidence of a zero layer. No D=20 hindsight bound or null is reported.

8. **The diagnostic's units are not independent.** The 22 cells share one process and vary few parameters. The other Spearman 0.89 (DE, tuning against test) is a reliability coefficient for the same estimate, not a prediction of an in-run layer.

9. **The hidden-label experiment.** Efficiency 0.99 is relative to a pooled commit damaged by its own probe. Against the unprobed pooled strategy the gain is +0.18, or +0.26 with p=0.17 on fresh instances. The cheap probe is the real result (+0.59, p=0.002). Potential is carried by three functions, so the effective sample is small.

10. **"84 of 99 predictions held".** With an internal log, sequential batteries and self-chosen thresholds, this is not evidence, as the authors say. It should not occupy space.

**Abstract claims not carried by the evidence:** the D=10 bound without its null; "none of 27" without the label caveat; KG "captures" without the trend; "the value grows with the run" under drift, which rests on n=100 to 400 with no asymptotic statement.

## D. Scores and recommendation

- Content and novelty: **58**. Overall: **52**. Ceiling: **70**.
- Relevance 5, originality 3, soundness 3, evaluation 3, significance 3, clarity 2.
- Recommendation: **weak reject**. The laboratory is worthwhile, but the paper is overloaded and its practical half does not test the thesis cleanly.

**Three things that would move my score up by 10 points:**
1. A tight law for the in-run layer, with matching upper and lower bounds, contrasted with a constant layer under drift.
2. One practical host where the in-run layer is demonstrably positive and a learner captures it, or a bound that excludes it with a proper null.
3. A KG variant that does not degrade with n.

## E. How to improve the content

### New methods

**M1. Trajectory-aware knowledge gradient.**
- (i) Replace "remaining budget times one-step gain" by the value of the posterior change integrated along the predicted level trajectory, so the value of information expires at the thresholds. Test n=100 to 1600, with true and fitted models.
- (ii) It fixes the main failure of the paper's own best learner and gives a method, not only a measurement.
- (iii) 4-6 days; feasible, since the fluid trajectory is one-dimensional.
- (iv) It may only match (t,i) at large n, where the layer is tiny. Report regret in levels as well.
- (v) +3.

**M2. A noise-corrected hindsight bound.**
- (i) From each forked state, run R independent continuations per action. Estimate E[max over actions of the conditional mean] minus the max of means by split-sample or nested estimation, with an interval.
- (ii) It separates state-dependent value from luck. The current bound cannot, because the null equals it.
- (iii) 5-8 days; compute-heavy but simple. Start with the 14 functions with schedule gains at D=20.
- (iv) It may show nil potential, which is still a clean result.
- (v) +4.

**M3. A calibrated diagnostic with a decision rule.**
- (i) Correct the +0.29 overestimate by parametric bootstrap on the fitted model. Output an interval and a "build / do not build a learner" decision, scored by decision regret on held-out cells.
- (ii) A practitioner needs a decision, not a rank correlation.
- (iii) 3-4 days.
- (iv) Intervals may be too wide with 100 runs.
- (v) +2.

### New formal content

**F1. A logarithmic law.**
- Candidate theorem: *Let T = cn², let q take finitely many values, and let the optimal improvement rates be separated by a constant factor on an initial linear range of levels and ordered thereafter. Then O - S = O(log n) levels, i.e. O(log n / n) of n.*
- Proof route: probe for Cn log n steps; commit by a line in (t,i); bound later crossings by a union of Chernoff bounds.
- Effort 4-7 days. Risk: the 50-block class must be refined with n. +4.

**F2. A matching lower bound.**
- Candidate: *If for some q the optimal operator is uninformative and another value of q has a different optimal operator, then every history-dependent policy loses Ω(log n) levels in prior mean against the oracle; otherwise the loss of B* is O(1).*
- This is a Lai-Robbins type dichotomy. See Agrawal, Teneketzis and Anantharam (IEEE TAC 1989) on finite parameter spaces.
- Oracle minus B* at c=0.4 is 1.10, 1.34 and 1.40 levels, which may be bounded or slowly logarithmic, so check numerically first.
- Effort 1-2 weeks. Risk: moderate, because state and history may share the same order and differ only in constants. That would itself be a sharp statement of what learning adds. +3.

**F3. Persistence under drift.**
- Candidate: *If q is redrawn at m ≥ 1 random times, uniform on the run, and the myopic thresholds differ on a set of levels of positive measure, then liminf (B - S) > 0 as a fraction of n, while O - B = O(m log n / n).*
- It turns "grows from n=100 to 400" into a phase distinction: vanishing versus constant.
- Effort 5-8 days. Low risk of being false; the lower bound on the loss of S needs care. +3.

**F4. Identifiability of the ladder.** Define the in-run layer as the value of the conditional information between history and q given (t,i). Bound B - S by the reward range times √(I(q; H_t | t, i_t)/2), summed over decisions, by Pinsker. Effort 3 days. It may be loose. +1.

### New evidence

**E1. Class-agnostic competitors and a positive control at D=20.**
- (i) Add the pooled strategy, pooled schedule and pooled state policy. Also plant a hidden operator quality in DE, for example by corrupting one strategy at random per run, and check that the learners detect it.
- (ii) It removes the label confound and shows whether the 27 learners can learn at all.
- (iii) 3-5 days.
- (iv) If the learners fail the planted control, the negative claim becomes one about these learners. That is worth knowing.
- (v) +4. This is the best gain per effort.

**E2. A practical host with drift or hidden type.**
- (i) Use ALNS or IG with instances from a mixture of structures (clustered/uniform CVRP; correlated/uncorrelated times), or instance data that change mid-run. Compute the diagnostic first, then run KG on the fitted model.
- (ii) It tests the thesis where it predicts learning should pay.
- (iii) 8-12 days.
- (iv) The layer may be small, given that scheduling has "little headroom". Screen with the diagnostic and publish the screening.
- (v) +4.

**E3. A second exact laboratory.** Use OneMax with RLS_k or a (1+λ) portfolio, where the fitness state determines the process and dynamic programming remains exact. Add three operators and a two-dimensional q. Effort 5-7 days. Low risk; it tests whether 0.6-1.2 points and the log law are properties of LeadingOnes. +3.

**E4. Larger n.** Compute the exact (t,i) and B* rungs at n=800, and (t,i) at n=1600, with time blocks refined in proportion, and plot regret in levels against log n. Effort 3-4 days; memory for B* is the constraint. +2.

### The best version of this paper

Re-centre on one question: when does information that only the run reveals survive the state of the run? The headline would be: "The state of the search already reveals a static hidden quality, so in-run learning is worth only logarithmically many levels; it is worth a constant fraction of the run when the quality drifts, and a trajectory-aware knowledge gradient realises it." The laboratory proves the law, the diagnostic predicts where a practical host lies, and one host confirms a positive and a negative case.

**To cut:** the scheduling and routing summaries, the Mechanisms section, the prediction tally, most of the RQ3 table (keep the cheap probe in two sentences), the homogeneous laboratory, and half the abstract.

**Journal version:** full proofs, both laboratories, the D=20 nested bound, all hosts with per-class tables, misspecification and tuning-price curves, and the matched static-distribution audit of the SHADE family.

## F. Answers to the questions

**Q1.** Mostly a careful assembly of good practice. The delta is the (t,i) rung as a mandatory competitor, which separates state feedback from inference, plus action-space parity. Switching-potential work has no inference layer, per-run selection reports no Bayes-optimal rung, and DAC does not price what remains after the state. Borderline CEC-grade alone; adequate when joined to the laboratory.

**Q2.** A meaningful extension, though small. The exact B* rung supports the claim that structure-aware learners mostly re-earn state feedback. It supports it for two operators, one scalar q and one process with a constant RLS_1 rate. Generality needs a second laboratory.

**Q3.** The forking design is sound, and the hindsight maximum is a valid upper bound for that policy family. It is weakly informative, since the null equals it in all 10 positive functions and 13 zeros are at the floor. At D=20 the schedule gain is real. The learner result concerns these learners and credits, and is confounded by the label. "Adds nothing" is shown for two offline models only.

**Q4.** Only modestly informative. The cheap-probe result on fresh instances is the useful part. Main threats: the same 24 functions in training and test, three functions carrying the potential, a self-damaged baseline for the 0.99 efficiency, and losses of up to 5.6 decades on unseen functions.

**Q5.**
- The first two clauses follow, the first by definition.
- "Zero exactly when" is too strong. The paper's corollary gives sufficiency for B = S and explicitly denies the converse.
- "Vanishes" is proved in sketch, with a rate I believe is loose.
- "Grows under drift" is numerical over a short range.
- "Captured mostly by KG" fails at n=400.
- Qualitatively these are expected from bandit and adaptive-control theory. The new parts are the exact sizes, the role of the state as a sufficient signal of q, and the diagnostic.

**Q6.** Add the tight static-versus-drift law (F1-F3), checked on a second laboratory. If only one empirical item is possible, add a practical host with a positive in-run layer. Drop the claim that KG captures the layer in general, and soften "none of 27 online learners" to a statement about label-blind learners with these credits.

## G.

SCORES: content_novelty=58; overall=52; relevance=5; originality=3; soundness=3; evaluation=3; significance=3; clarity=2; ceiling=70; recommendation=weak reject; confidence=4
