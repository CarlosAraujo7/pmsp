**Review report: "What Can Online Operator Learning Add? The Value of Information, Measured with a Budget-Fair Audit and an Exactly Solvable Laboratory" (IEEE CEC 2027, anonymous submission)**

**A. Claimed contributions**

The paper argues that the right comparison for an online operator learner is the best offline policy over the same action space, not the host without the learner. What online learning can add beyond that policy is the value of the information the run reveals. To measure it the paper offers: (C1) a budget-fair audit with an "information ladder" (validated schedule, offline (t,i) state-feedback policy, Bayes-optimal B*, oracle) and the estimands potential Φ = I − C and efficiency (L − C)/Φ; (C2) an exactly solvable laboratory (RLS1/RLS2 on LeadingOnes with a per-run hidden quality q multiplying RLS2's success probability) plus a fixed-budget myopic-optimality proposition; (C3) a two-sided bound on the potential in DE strategy selection, and lower-bound audits on 90 practical cells; (C4) a probe-then-commit DE learner with a hidden BBOB function label.

**B. Novelty audit**

**C1. Audit and information ladder.**
- *Already known.* Comparing against a tuned static competitor at equal budget is long-standing advice: Hooker 1995 (J. Heuristics); Karafotias et al. 2015 (IEEE TEVC); Bartz-Beielstein et al. 2020 (benchmarking best practice). Direct offline-vs-online comparisons exist: Francesca et al. 2011 (EvoCOP); Yuan et al. 2014 (LION). The "gap closed relative to the per-instance oracle" is standard in algorithm selection: Rice 1976; Bischl et al. 2016 (AIJ, ASlib). Switching potential was quantified for CMA-ES variants by Vermetten et al. 2019 (GECCO) and on BBOB by Vermetten et al. 2020 (GECCO). The value of information is classical decision theory (Howard 1966, IEEE Trans. Systems Science and Cybernetics). Dynamic algorithm configuration (DAC) already defines policies of state and time: Biedenkapp et al. 2020 (ECAI); Adriaensen et al. 2022 (JAIR).
- *New here.* The organisation of these competitors into a nested ladder over a shared action space. The explicit split "state feedback (offline) vs in-run history vs hidden variable". The insistence on parity of the action space; the SHADE vs validated-static-distribution control is a good example.
- *Novelty 3/5.* Mostly a careful synthesis of good practice; the delta is the framing and the parity discipline. It stands as a methodological contribution only if the ladder yields conclusions that change practice. It partly does: SHADE ≈ validated static distribution, and Thompson ≈ the (t,i) policy.

**C2. Hidden-quality laboratory.**
- *Already known.* LeadingOnes with RLS_k as a control benchmark with exact optimal policies: Biedenkapp et al. 2022 (GECCO, ref [19]). Optimal fitness-dependent mutation rates: Böttcher, Doerr and Neumann 2010 (PPSN); Doerr, Doerr and Yang 2020 (TCS). Hyper-heuristics with learning periods: Lissovoi, Oliveto and Warwicker 2020 (ECJ); Doerr et al. 2018 (GECCO). Incomplete learning of myopic Bayesian control: Easley and Kiefer 1988; Harrison et al. 2012.
- *New here.* The per-run hidden quality, which turns the benchmark into a partially observed control problem whose Bayes-optimal policy is computed exactly. This is a genuinely useful extension.
- *The proposition.* It is essentially the known result transposed to the fixed-budget, pathwise setting by a coupling argument (the paper concedes this). It is incremental.
- *Novelty 3.5/5.* The laboratory stands on its own as a contribution. The proposition does not.

**C3. Two-sided potential in DE.**
- *Already known.* Hindsight-best switching on the same run: Vermetten et al. 2019/2020. Common random numbers and forking the state are standard simulation practice.
- *New here.* The cross-fitted lower bound paired with a hindsight upper bound, and the honest report that the lower bound does not predict learner gains (Fisher p = 0.69).
- *Novelty 2.5/5.* Useful as an instrument, but only for the two-segment family.

**C4. Probe-then-commit with a hidden label.**
- *Already known.* Per-run algorithm selection from trajectory features: Kostovska et al. 2022 (PPSN), and the paper says so itself. Landscape-feature classification of BBOB functions is well established. Collapse under leave-one-function-out is a known weakness of BBOB-trained selectors.
- *New here.* Little beyond the efficiency-against-potential measurement.
- *Novelty 2/5.* It works as a measuring instrument, not a contribution in its own right.

**C. Soundness audit**

*Strengths*
- The laboratory computes every rung exactly by a forward distribution. The simulated learners are paired with the exact rungs through shared q and initial level, and they match the exact values within four standard errors. This is unusually rigorous for the AOS literature.
- The action-space-parity control for SHADE is exactly the right experiment. Reporting that equivalence is *not* established (+0.016 decades, interval [−0.14, +0.17] against a ±0.1 margin) is honest.
- The paper repeatedly reports nulls and failed predictions: Fisher p = 0.69; the 86% vs 32% concentration prediction that failed; loss of up to 5.6 decades leave-one-function-out (LOFO). A fresh-instance confirmation (instances 16–25) with frozen class models is good practice.
- The diagnostics of credit misalignment and Q-learning lock-in (ties broken by first index, 55–73% repetition) are valuable cautions for the learnheuristics literature.

*Threats and gaps*

1. **The decomposition is order-dependent and not identified as stated.** "State (offline) adds 1.2 to 2.5, history adds 0.6 to 1.2, hidden variable 0.29 to 1.3" attributes value along one ordering of a nested chain. The level at time t is itself a noisy statistic of q, so the "state" rung already contains part of the information about the hidden variable. Calling the (t,i) gain "not learning" is therefore partly semantic. A Bayes-optimal policy restricted to (t,i) implicitly estimates q from the level. The claim that learners' advantage "is mostly not learning" depends on putting the q-informative statistic i into the "state" bucket. The authors should say so, or report an alternative decomposition, for example the value of information about q holding the state fixed, or a Shapley-type attribution.
2. **The (t,i) rung is a lower bound found by projected gradient ascent over 50 time blocks.** B* − (t,i) is then an *upper* bound on the history layer, which conservatively supports "small". But "Thompson sits ≤ 0.23 above (t,i)" and "(t,i) is 0.30 ahead at n = 400" compare a simulated learner with a possibly sub-optimal rung. Report the optimality gap of the ascent; dynamic programming over (t,i) with a belief marginalised over the q prior is feasible here.
3. **Headline "learned from data loses most of the gain": attribution is unclear.** The data-driven (t,i) policy and the learned-table Thompson learner use the same tables, but they differ in many ways: one is optimised offline, the other uses a posterior over a log-uniform factor grid online. Thompson with learned tables loses 0.3–1.6 points relative to true tables, yet the *same* estimated tables give a good (t,i) policy. That suggests the loss comes from the online posterior machinery (prior misspecification on the factor, early mis-steps), not from "online learning" per se. Without an ablation the sentence in the abstract over-generalises from one learner design.
4. **The upper bound in DE is a maximum over 25 noisy outcomes, so it is optimistically biased.** It is informative essentially only when it is zero. It is zero in 13 of 24 functions *because the validated policy reaches the 1e-8 floor*: this is a ceiling artifact, not evidence that there is "no potential" in an algorithmic sense. A budget or precision where no function hits the floor (or a fixed-target metric) is needed. The bound also covers only two-segment policies, while the learners act every generation, so it does not bound what they could reach. The paper admits this in its limitations, but the abstract's "zero in 13 of 24 functions" invites over-reading.
5. **Units and replication in DE are thin.** Instances 1–5 tune and 6–15 test, with 3 seeds each. BBOB instances of a function are transformations of the same landscape, so "fresh instances" is a weak generalisation test, and LOFO shows exactly that. Function-level means are driven by a few functions (Bent Cigar and the Rosenbrocks carry 86% of the label potential on 6–15). Medians or trimmed summaries, and a count-based summary per function, should be primary.
6. **Predictions and registration.** The "11 of 12 predictions held" tallies are rhetorically used as corroboration, but:
   - the predictions are in an internal hash-stamped log, not an independent registry;
   - batteries were sequential and adapted to earlier results;
   - several predictions are directional claims with high prior probability (e.g. that oracle > schedule).
   Report the predictions with their stated margins and a sense of how risky each was. Otherwise the counts carry little evidential weight.
7. **Multiple comparisons.** Holm is applied within unspecified families. Across 90 cells, 24 functions, many learners and several hosts, the family structure matters. The "beyond the margin" counts mix cells from heterogeneous hosts (Table II), and cells within a host are not independent units.
8. **Scope of the laboratory.** It has two operators, three q values, and q acting on one operator only. This is the setting in which exploration is cheap and the myopic structure is nearly optimal (the proposition). "The value of in-run information is small" may be a property of this design: a hidden variable that interacts with state non-monotonically, or that makes the optimal operator switch, could produce much larger history value. The generality claim exceeds the evidence.
9. **Budget fairness.** Gains are at "equal iterations". CPU-time pricing is mentioned for tuning (the offline price), but the probe cost and the learners' overhead are not reported in wall-clock time.
10. **Abstract overreach.** Two phrases are framed as general but rest on one laboratory and one DE learner design: "unrealised by the learners tested" (true only for the generic learners; the structure-aware ones are given the true model) and "an online learner with learned tables loses most of it".

**D. Score block and recommendation**

| Score | Value |
|---|---|
| Content and novelty | 60 |
| Overall | 55 |
| Relevance | 4/5 |
| Originality | 3/5 |
| Soundness | 3/5 |
| Evaluation | 3/5 |
| Significance | 3/5 |
| Clarity | 2/5 |
| Ceiling (content) | 71 |
| Confidence | 4/5 |

Recommendation: **borderline** (leaning weak reject on presentation). The paper is extremely dense. Nearly every sentence carries 2–4 numbers, the abstract is a results dump, and internal log references ("Entry 297/298") leak into the captions.

Three things that would move my score up by 10 points:
1. An identification-clean decomposition: an exact Bayes-optimal policy restricted to (t,i), and an order-free attribution of state vs history vs hidden variable.
2. A second laboratory in which the hidden variable changes *which* operator is optimal, showing whether in-run information value stays small.
3. An ablation that isolates why the learned-table online learner loses: prior, factor grid, or online decision rule.

**E. How to improve the content (ranked by gain per effort)**

*Methods*
- **M1. Order-free decomposition (Shapley over the information sets {time, level, history, q}).** (i) Compute the value of each policy class restricted to each subset of information, exactly in the laboratory. (ii) This removes the arbitrariness of the ladder ordering (threat 1). (iii) 3–5 days, feasible with the existing forward-distribution code. (iv) Risk: the "state" share may shrink and "information about q" grow, which reframes the "not learning" claim. (v) +4.
- **M2. A debiased hindsight upper bound for DE.** (i) Cross-fit the hindsight max: choose the best of 25 on half of the seeds and evaluate on the other half. Alternatively, bootstrap the optimism of the max-of-25 and report a bias-corrected upper bound. (ii) It turns the upper bound into an estimator rather than an optimistic extreme. (iii) 2 days. (iv) Risk: low; the bounds will tighten. (v) +2.
- **M3. A value-of-information diagnostic usable without a model.** (i) On a practical host, estimate the "expected value of perfect information" as oracle-per-run minus best offline policy, and the "expected value of sample information" as the gain of a policy using the first-K-generation features. Report the ratio as a pre-learning go/no-go test, validated by whether it predicts learner gains across cells. (ii) It gives practitioners a tool, the most portable output of the paper. (iii) 5–7 days. (iv) Risk: it may fail to predict, like the lower bound in Table II. (v) +3.
- **M4. A learned-table online learner ablation ladder.** (i) Same tables; vary prior (true vs learned), factor grid, and decision rule (Thompson vs Bayes-myopic vs plan-on-posterior). (ii) It settles threat 3. (iii) 2–3 days. (iv) Risk: the loss may be an implementation artifact, weakening the headline. (v) +3.

*Formal content*
- **F1. Bound on the value of in-run information in the laboratory.** Candidate statement: for RLS_k on LeadingOnes with hidden quality q drawn from a prior π on a finite set, consider B* − sup over (t,i) policies. It is at most C · Var_π(posterior after O(n) steps) · n/T, so it vanishes as T/n² grows when the belief concentrates through the level process. This explains the observed shrinkage with n.
- **F2. Sufficiency of the level for q.** Candidate proposition: when q multiplies only one operator's success probability, the pair (t, i) together with the counts of successes of each operator is a sufficient statistic for q. Equivalently, state the condition under which the level alone carries all the information about q. This makes precise what "state" absorbs.
- **F3. Identification of potential.** Define Φ_F(C) = E[sup over π in F of Y_π] − sup over π in C of E[Y_π] for policy families F ⊇ C. Show that the cross-fitted lower bound is consistent from below and the hindsight max is consistent from above, with a finite-sample optimism term of order σ√(2 log |F|) over the common-random-number runs. This formalises Section IV-B.
- **F4. A counterexample model.** Candidate model: a laboratory with three operators in which q determines which operator is optimal at mid-range levels. Prove that B* − (t,i) is then Ω(1) in percent of n. This establishes when online learning can matter, a needed counterweight to the "small" result.

*Evidence*
- **E1. A second hidden variable that flips the optimal operator** (F4 model, or OneMax/jump with a hidden mutation-strength quality). 1 week. Risk: it may show large in-run value. That would actually enrich the thesis ("the value is small *when*…"). +4.
- **E2. DE at a precision or budget where no function hits the 1e-8 floor, or with fixed-target runtimes (ERT).** This removes the ceiling artifact in the "zero potential" claims. 3–4 days. +2.
- **E3. More seeds (≥ 15 per instance) and a cross-suite generalisation test.** Train the label model on BBOB and test on CEC 2017/2022 functions or on BBOB with D = 20. This addresses LOFO fragility and pseudo-replication. 1 week. +2.
- **E4. A wall-clock budget variant** for the scheduling hosts, including learner overhead. 2 days. +1.

*What to cut for room:* most of Section IV-D (mechanisms), half the per-cell numbers in the text (move them to tables), and the scheduling/ALNS paragraph (keep one line plus Table II).

*Journal version:* everything above, plus the full prediction list with margins, a complete Table II per cell, and a tutorial-style "rule of use" checklist with a worked example on a published learnheuristic.

*Best version of the paper.* Re-centre on the laboratory as a partially observed control benchmark with exact rungs, and on one theorem-backed message. In-run information about a hidden operator quality is worth little when the quality only scales one operator, because the state absorbs it. It can be worth a lot when the quality changes the optimal operator, and here is a diagnostic to tell the two regimes apart before building a learner. Keep DE strategy selection (two-sided bound) and the SHADE parity control as the practical demonstrations. Cut the 90-cell lower-bound audit to one sentence, and drop probe-then-commit or reduce it to a paragraph. The headline would be "When can online operator learning beat the best offline policy? Exactly when the run reveals decision-relevant hidden information, and here is how to measure it."

**F. Answers to the authors' questions**

- **Q1 (novelty of the audit).** Mostly good practice, carefully assembled. Specifically:
  - *Switching potential* (Vermetten et al. 2019/2020) uses hindsight bounds; the ladder adds intermediate rungs.
  - *Per-run selection* (Kostovska et al. 2022) is one rung.
  - *DAC* (Biedenkapp et al. 2020; Adriaensen et al. 2022) defines the state-feedback policy class.
  - *Value of information* is classical (Howard 1966).

  The delta is the nested ladder over a shared action space with an exactly computable B*, plus the parity discipline. The novelty is CEC-grade only together with the laboratory.
- **Q2 (laboratory: toy or extension, and does the decomposition hold?).** It is a meaningful extension of Biedenkapp et al. (2022): exact POMDP rungs are rare and valuable. It is still a small instance, though: two operators, three q values, and q scaling one operator only. The decomposition supports "structure-aware learners reach roughly the (t,i) rung" (≤ 0.23 points above it). But "mostly state feedback, not learning" depends on the level being an informative statistic of q (threat 1). Show it with an order-free attribution.
- **Q3 (two-sided bound in DE).** The construction (forking, common random numbers, all 25 policies) is sound. The upper bound is optimistically biased, so cross-fit it. The "zero in 13 of 24" is a floor effect, and the bound covers only two-segment policies, not per-generation control. The paper is honest about the lower bound in the other hosts: the Fisher p = 0.69 result is reported, and the text says a low bound is not evidence of nothing to gain.
- **Q4 (hidden function label).** It is informative mainly as a calibration of the efficiency estimand: 0.99 of the label's potential is realised for known functions. As a method it is per-run algorithm selection. The threats that matter most:
  - BBOB instances are transformations of one landscape, so "fresh instances" barely generalises (LOFO loses up to 5.6 decades);
  - three functions carry the potential;
  - only 3 seeds per instance;
  - K and the shrinkage were tuned on the tuning instances of the same functions.
- **Q5 (does the thesis follow?).**
  - *Partly.* "Value of information is the ceiling" is a definition, not a finding.
  - *Supported for this laboratory:* "small, exact, unrealised".
  - *Under-identified:* "offline state feedback fitted on tuning data reaches what structure-aware learners reach" holds, but the contrasting claim that the online learner with learned tables "loses most of it" may reflect that learner's prior and grid rather than online learning (threat 3).
  - *Generalisation:* to practical hosts it is only weakly supported (DE only, two-segment family).
- **Q6 (journal version).**
  - *Single best addition:* the second laboratory in which the hidden variable changes the optimal operator, with a formal result on when in-run information is worth Ω(1) (F4 plus E1). It turns a negative result into a characterisation.
  - *Soften:* "learned from data, the structure loses most of the gain", and the general reading of "potential zero in 13 functions".
  - *Drop or demote:* the prediction-count tallies as evidence.

SCORES: content_novelty=60; overall=55; relevance=4; originality=3; soundness=3; evaluation=3; significance=3; clarity=2; ceiling=71; recommendation=borderline; confidence=4
