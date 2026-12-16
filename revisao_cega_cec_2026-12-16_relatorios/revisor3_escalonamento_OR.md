**Review of "What Can Online Operator Learning Add? The Value of Information, Measured with a Budget-Fair Audit and an Exactly Solvable Laboratory" (IEEE CEC 2027, anonymous submission)**

**A. Claimed contributions**

C1. A budget-fair audit protocol. It compares a learner with random control at matched budget and with an "information ladder" of offline competitors that use the same action space (single action, mixture, schedule, static distribution, offline state-feedback policy (t,i), Bayes-optimal B*, oracle). It adds the estimands potential Φ = I − C and efficiency (L − C)/Φ.
C2. An exactly solvable laboratory: a hyper-heuristic over RLS1/RLS2 on LeadingOnes, with a hidden per-run quality q on RLS2. Every rung is computed exactly, and the gap is decomposed into state, in-run history and hidden variable. The paper also gives a fixed-budget proposition: with known q, the myopic policy is pathwise optimal.
C3. Practical hosts: a two-sided potential bound for DE strategy selection over 25 two-segment policies with common random numbers, and evidence over 90 cells and six hosts that learners, including SHADE, do not beat matched offline competitors.
C4. A probe-then-commit DE learner that realises the value of a hidden BBOB function label for known functions, but loses up to 5.6 decades on an unseen function.

**B. Novelty audit**

**C1 (audit and ladder).** Much of this is already known.
- Comparing online control against offline-tuned static or dynamic configurations is established: Francesca et al. (EvoCOP 2011), Yuan et al. (LION 2014) and Karafotias et al. (IEEE TEVC 2015), all cited.
- "Potential" as the gain of switching against the best static choice is the virtual-best-switching idea of Vermetten et al. (GECCO 2019, 2020).
- Normalising by the share of the gap to the oracle that is closed is standard in algorithm selection: the closed-gap metric of ASlib (Bischl et al., AIJ 2016).
- An offline state-feedback policy π(t,i) is exactly what dynamic algorithm configuration produces: Biedenkapp et al. (ECAI 2020), Adriaensen et al. (JAIR 2022). The DAC LeadingOnes benchmark of Biedenkapp et al. (GECCO 2022) already provides optimal policies over RLS_k portfolios. Chen, Buzdalov, Doerr and Dang (FOGA 2023, "Using automated algorithm configuration for parameter control") tuned state-dependent control policies offline on LeadingOnes-type problems and matched theory-derived ones.
- "Value of information" as the gap between the informed and uninformed optimal policies is classical decision theory (Howard, IEEE Trans. SSC 1966).

What is new is the organisation: every competitor of the learner is put on one ladder that shares its action space, and the gap is decomposed into "state" versus "in-run history" versus "hidden variable". That framing is useful and I have not seen it written this way. But each rung is a known construct, and the paper adds no new estimator with stated properties (bias, variance, coverage). Novelty 2.5/5. As a methodological checklist, it does not stand on its own.

**C2 (laboratory).** The base is the RLS_k-on-LeadingOnes control benchmark ([19], Biedenkapp et al. 2022). Optimal fixed-budget and fixed-target control of LeadingOnes is well understood: Böttcher, Doerr and Neumann (PPSN 2010) and Doerr, Doerr and Yang (TCS 2020). Learning versus earning under a hidden parameter is classical: Easley and Kiefer (Econometrica 1988), Harrison et al. (Management Science 2012).

The new parts are:
- the hidden per-run quality, which turns the benchmark into a POMDP with a scalar latent;
- exact B* computed by dynamic programming over (t, level, belief);
- the exact three-way decomposition.

That is a genuine, if small, extension. The proposition is close to known results. The authors themselves note that the myopic rule is optimal for expected time, and the fixed-budget pathwise version follows from a standard coupling argument. Novelty 3/5. The laboratory stands as a clean instrument, but it is small: two operators, three q values, n ≤ 400 for the exact rungs.

**C3 (practical potential).** The hindsight-over-forked-runs upper bound is a direct application of common random numbers and state forking. Vermetten et al. (2019) computed switching potential with real switches and found the predicted gain was not realised, which the paper cites. Using a cross-fitted lower bound is sensible. The finding that SHADE matches a validated static distribution with the same sampler is interesting and new as a matched control, but the result is a non-difference without established equivalence (interval [−0.14, +0.17] against a ±0.1 margin). Novelty 2.5/5.

**C4 (probe-then-commit).** The paper itself calls this "per-run algorithm selection … in its simplest form". That is Kostovska et al. (PPSN 2022), and more generally landscape-feature-based selection on BBOB (the ELA literature, e.g. Kerschke and Trautmann, Evolutionary Computation 2019). The new part is measuring it against the label oracle on the same runs. Novelty 2/5. It does not stand alone, but it is a coherent illustration of the "hidden variable" rung.

**C. Soundness audit**

**Strengths**
- Matched-budget random control, paired runs, common random numbers and forking. Engineering-wise this is better than most of the learnheuristics literature.
- Exact rungs in the laboratory, with simulated learners matching the exact values "within four standard errors in all ten registered cells".
- Honest reporting of negative and limiting results:
  - the lower-bound potential does not discriminate (3/17 vs 9/73, Fisher p = 0.69);
  - LOFO losses of up to 5.6 decades;
  - concentration of the label potential in three functions;
  - one failed prediction out of ten;
  - "Not yet externally reviewed".
- The SHADE versus validated-static-distribution control is exactly the kind of control the field omits.

**Threats and gaps**

1. **The "small value of information" is largely built into the laboratory.** q multiplies only RLS2's success probability. RLS2 is the better operator only up to about n/2. Only three q values are used, and q is well identified by a few RLS2 outcomes. Under these choices, the in-run layer B* − (t,i) is necessarily a small fraction. The value is 0.6–1.2 points, and the paper also reports the irreducible remainder: oracle minus B* is 1.1–1.3 points at n = 100, falling to 0.35 at n = 400. The headline "the value … is small" is therefore a property of one designed instance family, not a general finding. There is no sweep over the informativeness of the hidden variable (spread of q, number of operators it affects, a q that also changes the switch point) showing when the in-run layer becomes large.

2. **The rungs use the true model.** The (t,i) policy and B* use the process model and the prior, and so do the "structure-aware" learners. The claim "offline state feedback reaches what structure-aware learners reach" compares two model-based procedures. The data-driven version is the important one: it is "0.13 to 0.74 points" below the true-model (t,i), still above the schedule, and 1.0–1.4 points above the learned-table learner in 4 of 5 cells. But here the learned-table learner is a specific, possibly weak, design: multiplicative q factor, log-uniform grid. Its loss could be an artefact of that design rather than of online learning per se. The data-driven offline policy also uses the same parametric family. The asymmetry the abstract emphasises ("an online learner with learned tables loses most of it") rests on one learner construction.

3. **The learners are weak by construction, and the strongest "online" competitor in the ladder is DAC-like.** Generic learners are tabular Q-learning (with first-index tie-breaking, shown to cause lock-in), UCB, probability matching, AP, ETC, sliding-window UCB, DMAB and GRG. Missing are:
   - a contextual learner that uses (t,i) as features with a properly tuned prior;
   - a policy-gradient DAC agent trained offline then fine-tuned online.

   In the DE hosts, "none of fourteen learners tuned per function gains over random choice". That is consistent with the well-known weakness of credit-assignment AOS in DE, but it also suggests the baselines are strawmen relative to modern adaptive DE (L-SHADE, jSO), which are not included. That "best of its variants on the test runs" favours the generic side is acknowledged.

4. **DE scale and replication.**
   - The setting is D = 10, population 100, 1000 generations, with instances 1–5 for tuning and 6–15 for testing, 3 seeds each. BBOB instances of one function are shifts and rotations of the same landscape, so "fresh instances 16–25" is weak out-of-sample evidence. LOFO is the real generalisation test, and it fails (mean +0.02, up to −5.6).
   - Means over 24 functions are driven by a handful: "Bent Cigar and the two Rosenbrock functions carry 86%" of the label potential on 6–15, but 32% on 16–25. This instability across instance sets of the same functions is a warning sign about the estimates themselves.
   - With 24 functions as units, the reported p-values (e.g. p = 0.002) are fine as descriptives but say little about the population of problems.

5. **The two-sided bound.**
   - The hindsight upper bound is the maximum over 25 outcomes on a single run. It therefore includes selection on noise: the expected maximum of 25 noisy draws exceeds the best expected policy. It is an upper bound on the best two-segment policy's realised outcome, which is fine as a bound but loose. The paper should report the noise-only value of that maximum (e.g. the same maximum across 25 replicate runs of a single fixed policy).
   - It bounds only one-switch policies at a fixed switch time (500 generations). Multi-switch or state-feedback policies could exceed it.
   - Claiming "zero in 13 of 24 functions" with the validated policy at the error floor is a ceiling effect, not an absence of potential. At D = 10 with 10⁵ evaluations, many BBOB functions are solved. A harder budget or D = 20/40 would change the picture.

6. **Scheduling and routing.** P||Cmax "sits close to its ceiling", with random choice reaching the lower bound in 7–96% of runs. Including these cells in the "90 practical cells, 73 with no potential" tally inflates the negative message with near-trivial cells. ALNS uses the X instances with n ≤ 200 and one seed for the headroom figure.

7. **The "predictions".** They are recorded in an internal hash-stamped log, the batteries are sequential, and "earlier results shaped later ones". Counts such as "11 of 12 predictions held" and "4 of 5" are presented as quasi-confirmatory, but:
   - the predictions are directional or interval statements about quantities that, in the laboratory, are exact and computable before running anything;
   - there is no account of how many candidate predictions were considered.

   This is good hygiene, but it should not be used rhetorically as evidence of validity. Table II is explicitly "a descriptive reanalysis".

8. **Abstract claims beyond the evidence.**
   - "The value that only in-run learning can add is 0.6 to 1.2 points" is true only for this laboratory family and q grid.
   - "SHADE shows no detectable difference from a validated static distribution" is correct, but the abstract should say that equivalence was not established.
   - "Realises most of the value of the label" holds for the random-strategy probe on known functions. But the probe costs 0.29–0.43 decades, so the learner is only +0.18 over the class-agnostic pooled single strategy, and 0.29 below the per-function validated strategy.
   - Overall the abstract's tone ("what online learning can add … is the value of the information") reads as a general thesis, whereas the evidence is one synthetic POMDP plus one DE setting.

9. **The proposition's role.** It justifies that the informed oracle is myopic, which is needed for exact computation. It is not itself a finding about learning. The "tested against 1,500 random policies" check is a sanity check, not evidence.

**D. Score block and recommendation**

| Item | Score |
|---|---|
| Content-and-novelty | 57 |
| Overall | 52 |
| Relevance to CEC | 4 |
| Originality/novelty | 3 |
| Technical soundness | 3 |
| Experimental evaluation | 3 |
| Significance/impact | 2 |
| Clarity of presentation | 2 |
| Ceiling (content) | 69 |

- **Recommendation:** weak reject.
- **Confidence:** 4.

The overall score is lower than the content score because of extreme density. The paper has five tables and two dense multi-panel figures in 8 pages, many numbers and internal "Entry 297/298" references, and the reader must reconstruct the ladder from scattered text.

**The three things that would move my score up by 10 points**
1. A sweep in the laboratory over the informativeness of the hidden variable, with a formal characterisation of when B* − (t,i) is large. This turns a single "small" number into a law.
2. A strong online competitor: a contextual Bayesian or DAC-style learner using (t,i) features, plus L-SHADE/jSO in DE, so the negative result is not against weak learners.
3. Harder DE regimes (D = 20/40, tighter budgets, no floor effects) with more seeds, plus a noise-calibrated version of the hindsight upper bound.

**E. How to improve the content (ranked by expected gain per effort)**

**METHOD**

**M1. Noise-calibrated two-sided potential estimator.**
- *(i) What to do:* Debias the hindsight maximum over the 25 policies by subtracting the expected maximum under the null of no policy difference. This can be estimated by permuting policy labels across replicate runs, or by 25 replicate runs of the validated policy. Report a bias-corrected upper bound with a bootstrap interval.
- *(ii) Why it matters:* The current upper bound conflates selection on noise with real potential.
- *(iii) Effort and feasibility:* 3–4 days.
- *(iv) Risk:* The corrected bound may collapse to near zero in most functions. That strengthens the thesis but shrinks the "where potential remains" story.
- *(v) Points:* +3.

**M2. Plug-in value-of-information estimator for practical hosts.**
- *(i) What to do:* Estimate the in-run information layer outside the laboratory. Fit a small latent-class model of the run's feedback on tuning runs, then compute B̂* by approximate dynamic programming (or by Monte Carlo rollouts on forked states) against the fitted (t,i)-analogue.
- *(ii) Why it matters:* Currently the in-run layer is only measured where the truth is known. A reviewer wants the decomposition to be usable in practice.
- *(iii) Effort and feasibility:* 1–2 weeks on DE.
- *(iv) Risk:* The model is misspecified and the estimates are noisy.
- *(v) Points:* +4.

**M3. A predictive diagnostic that works.**
- *(i) What to do:* The lower-bound potential fails to predict learner gains (p = 0.69). Propose and validate a diagnostic that does, for example the forked-run upper bound, or a "regret-of-switching" statistic. Evaluate it out of sample, with a pre-specified threshold and reported sensitivity and specificity across the 90 cells.
- *(ii) Why it matters:* A working diagnostic turns the audit from a post-mortem into a tool.
- *(iii) Effort and feasibility:* 1 week.
- *(iv) Risk:* Moderate. No statistic may discriminate.
- *(v) Points:* +3.

**M4. A strong state-aware online learner.**
- *(i) What to do:* Build a contextual Thompson or LinUCB learner using (t,i) features, warm-started from the offline policy and allowed to update online.
- *(ii) Why it matters:* It isolates whether "online loses" is about online learning or about the specific table parametrisation.
- *(iii) Effort and feasibility:* 3–5 days.
- *(iv) Risk:* It may beat the offline (t,i) policy, which would undercut a part of the thesis. That would be informative either way.
- *(v) Points:* +3.

**FORMAL**

**F1. Value-of-information bound.**
- *(i) What to do:* Prove a bound of the form: for hidden q with prior π on a finite set, B* − V(t,i) ≤ Σ_t E[TV(P_q(·|t,i), P̄(·|t,i))] · Δ_max, where Δ_max is the largest one-step difference in success probability between operators. Show it is tight in the laboratory.
- *(ii) Why it matters:* This makes "the value is small" a consequence of a measurable quantity (how much the hidden variable changes the best action), not of one design.
- *(iii) Effort and feasibility:* 1–2 weeks.
- *(iv) Risk:* The bound may be loose.
- *(v) Points:* +4.

**F2. Characterisation of when history matters.**
- *(i) What to do:* State and prove: "If argmax_k p_k(i; q) is the same for all q at every level i, then B* = V(t,i) = oracle." Then characterise the set of levels where the optimal action depends on q, and show that the in-run value scales with the expected time spent in that set.
- *(ii) Why it matters:* It gives a structural explanation of the 0.6–1.2 points, and predicts the sweep in D-1.
- *(iii) Effort and feasibility:* 1 week.
- *(iv) Risk:* Low.
- *(v) Points:* +3.

**F3. Identification statement for the audit.**
- *(i) What to do:* Define net gain L − C and potential Φ under a randomised design with forking. State conditions (common random numbers, no tuning leakage, matched CPU) under which the cross-fitted lower bound is unbiased for a lower bound on Φ, and the hindsight maximum is an upper bound up to an explicit noise term (connecting to M1).
- *(ii) Why it matters:* It gives the audit the formal status that the "estimands" language implies.
- *(iii) Effort and feasibility:* 1 week.
- *(iv) Risk:* Low.
- *(v) Points:* +2.

**F4. Learning-versus-earning asymptotics.**
- *(i) What to do:* For the laboratory with budget T = cn², show that (B* − V(t,i))/n → 0 as n → ∞ at a stated rate, because the belief concentrates in O(log n) RLS2 trials while the relevant phase lasts Θ(n²).
- *(ii) Why it matters:* This explains why the potential shrinks with n, and why Thompson's efficiency rises with n (0.46–0.71).
- *(iii) Effort and feasibility:* 1–2 weeks.
- *(iv) Risk:* Moderate.
- *(v) Points:* +3.

**EVIDENCE**

**D-1. Informativeness sweep in the laboratory.**
- *(i) What to do:* Vary the q spread (e.g. {0.1, 1, 10}), let q affect both operators or shift the switch level, and add a third operator (RLS3). Plot the in-run layer against the F1/F2 quantity.
- *(ii) Why it matters:* This is the most direct answer to "built-in smallness".
- *(iii) Effort and feasibility:* 1 week; the exact DP is cheap.
- *(iv) Risk:* The layer may become large in some regimes, which refines rather than refutes the thesis.
- *(v) Points:* +5.

**D-2. Harder DE regimes and state-of-the-art adaptive DE.**
- *(i) What to do:* Run D = 20 and 40, with budgets that avoid the error floor, 15+ seeds, and L-SHADE/jSO against matched static distributions. Include CEC-suite functions.
- *(ii) Why it matters:* It removes floor effects and strawman concerns.
- *(iii) Effort and feasibility:* 1–2 weeks of compute.
- *(iv) Risk:* Adaptive DE may beat its static control at higher D, which would weaken the claim about SHADE.
- *(v) Points:* +4.

**D-3. A combinatorial host with a real hidden variable.**
- *(i) What to do:* For example, ALNS on CVRP where the hidden variable is the instance cluster type (clustered vs random customers), or PMSP with a hidden processing-time distribution. Run probe-then-commit with LOFO.
- *(ii) Why it matters:* It shows the third rung outside BBOB, where instance families are more genuinely distinct.
- *(iii) Effort and feasibility:* 1–2 weeks.
- *(iv) Risk:* There may be no potential to find.
- *(v) Points:* +3.

**D-4. A fair DAC competitor.**
- *(i) What to do:* Train an offline DAC policy (e.g. on the DACBench LeadingOnes setup, or irace over a parametrised (t,i) rule) without the true model, and compare it with the paper's data-driven (t,i).
- *(ii) Why it matters:* It connects the offline rung to the DAC literature.
- *(iii) Effort and feasibility:* 1 week.
- *(iv) Risk:* Low.
- *(v) Points:* +2.

**What to cut for room (8 pages)**
- The mechanisms section (lock-in, depletion, misalignment). It is interesting but tangential.
- The scheduling and routing details. Keep one line pointing to the journal version.
- Most of Table II.
- Fig. 2c.

**For the journal version**
- All hosts, with full per-cell tables.
- F1–F4 with proofs.
- The sweep D-1.
- L-SHADE/jSO at higher D.
- A public preregistration of the remaining confirmatory tests.

**Best version.** I would love to read a paper titled "When can online operator learning beat offline state feedback? An exact value-of-information analysis". Its core would be:
- the laboratory, generalised by a sweep;
- a theorem bounding B* − V(t,i) by a measurable quantity: how much the hidden variable changes the optimal action, times how long the run spends where it does;
- one practical demonstration (DE at a non-trivial dimension) that the bound's empirical analogue predicts where learners gain.

Cut most of the scheduling and routing material and the mechanisms section. The headline should not be "online learning adds little". It should be "online learning adds exactly the value of the information about a hidden variable that changes the optimal action, which is measurable before building a learner, and is small whenever that variable is identified quickly relative to the budget".

**F. Answers to the authors' questions**

**Q1 (audit novelty).** Mostly known good practice, assembled well. The delta over the literature:
- over switching potential (Vermetten 2019/2020): the action-space-matched ladder and the separation of the state rung from the history rung;
- over per-run algorithm selection (Kostovska 2022): measurement against the label oracle on forked runs;
- over DAC: nothing new methodologically, since the (t,i) rung is a DAC policy;
- over value of information: the application of the classical B* − V decomposition to operator control.

It reaches CEC grade only if accompanied by formal content (F1–F3) or a diagnostic that works (M3).

**Q2 (laboratory).** A meaningful but minimal extension of the Biedenkapp et al. (2022) benchmark: it is the first hidden-parameter version I know of with exact B*. As configured, it is close to a toy (two operators, three q values), and the smallness of the history layer is partly a design consequence. The decomposition supports the claim that structure-aware learners' gain over the schedule is mostly state feedback: Bayes/Thompson are at most 0.23 above (t,i). But it only does so for model-based learners in this family.

**Q3 (two-sided DE bound).** The cross-fitted lower bound is sound. The hindsight upper bound is valid for one-switch policies on that run, but it is inflated by selection on noise and is uninformative where the validated policy hits the floor (13 functions). Report a noise-corrected version and harder regimes. The paper is honest that the lower-bound potential does not predict learner gains (p = 0.69). That honesty, however, also means the audit's practical diagnostic is currently unvalidated.

**Q4 (hidden label in DE).** It adds a clean oracle-referenced efficiency (0.99 on known functions), which per-run algorithm selection papers usually lack. The threats that matter most:
- BBOB instances are near-duplicates, so the fresh-instance confirmation is weak;
- the potential is concentrated in 3 functions (86% vs 32% across instance sets);
- LOFO failure;
- the probe cost erases most of the gain over the pooled strategy (+0.18).

**Q5 (thesis).** Partially.
- "Value of information is exact and small in the laboratory": yes, for this laboratory.
- "Unrealised by the learners tested": yes, but the learners are weak, and Thompson's efficiency against B* is 0.46–0.71, which is partial realisation, not none.
- "Offline state feedback fitted only on tuning data reaches what structure-aware learners reach": supported, since it is within 0.13–0.74 of the true-model policy and above the schedule.
- "An online learner with learned tables loses most of it": shown for one learner construction only; it needs M4.

**Q6 (journal version).** The single most valuable addition is F1 plus D-1: a bound on the in-run value of information, validated by a sweep that makes the in-run layer both small and large. I would soften the generality of "what online learning can add is small", and drop the implication that the six practical hosts show learners failing in general. Many of those cells are at ceiling, and the generic learners are not state of the art.

SCORES: content_novelty=57; overall=52; relevance=4; originality=3; soundness=3; evaluation=3; significance=2; clarity=2; ceiling=69; recommendation=weak reject; confidence=4
