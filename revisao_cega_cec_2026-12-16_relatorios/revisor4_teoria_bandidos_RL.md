**Review report, IEEE CEC 2027 submission: "What Can Online Operator Learning Add? The Value of Information, Measured with a Budget-Fair Audit and an Exactly Solvable Laboratory"**

(I read INSTRUCTIONS.md again, including the refreshed Section F, and all 8 pages of the PDF, figures and tables included. I did not run any web searches; the citations below are works I am certain exist, and doubtful ones are marked.)

---

**A. Claimed contributions**

C1. A budget-fair audit for learning-guided metaheuristics. It has two parts:
- an "information ladder" of offline competitors that use the learner's own action space: single action, mixture, validated schedule, validated static distribution, offline state-feedback policy, Bayes-optimal policy B*, and an oracle that knows the hidden variable;
- two estimands, potential Φ = I − C and efficiency (L − C)/Φ.

C2. A hidden-quality extension of the LeadingOnes operator-control benchmark (RLS1 vs RLS2, with a per-run hidden quality q ∈ {0.3, 1, 3} on RLS2). Every rung is computed exactly. It shows that structure-aware learners stay on the state-feedback rung, and that the in-run value of information, B* − π(t,i) = 0.6 to 1.2 points, goes unrealised.

C3. A proposition that the myopic policy is optimal pathwise at a fixed budget for LeadingOnes with known operator probabilities.

C4. Practical hosts:
- a two-sided potential bound for DE strategy selection: a hindsight maximum over 25 two-segment policies with common random numbers, and a cross-fitted lower bound;
- 90 practical cells in which learners rarely beat matched offline competitors; SHADE is indistinguishable from a validated static distribution;
- a probe-then-commit DE learner that realises 0.87 to 0.99 of the value of a hidden BBOB function label on known functions and loses up to 5.6 decades on an unseen one.

---

**B. Novelty audit**

**C1: information ladder and potential/efficiency.**
- What is known. Comparing an adaptive method against offline-tuned static and dynamic competitors is established good practice:
  - Karafotias et al. 2015 (TEVC) and Aleti & Moser 2016 (CSUR) make the case for tuned static baselines;
  - Francesca et al. 2011 (EvoCOP) and Yuan et al. 2014 (LION) compared offline-tuned and online-adapted operator selection directly;
  - Biedenkapp et al. 2020 (ECAI) and Adriaensen et al. 2022 (JAIR) frame dynamic algorithm configuration (DAC) as an offline-learned, state-feedback policy, so it is exactly the "(t,i)" rung;
  - the closed-gap metric of algorithm-selection libraries (Bischl et al. 2016, AIJ) is formally an efficiency against an oracle;
  - the switching potential of CMA-ES variants was measured by Vermetten et al. 2019 and 2020 (GECCO).
- The decomposition itself (oracle minus Bayes-optimal = value of perfect information; Bayes-optimal minus best memoryless policy = value of memory/adaptivity) is textbook decision analysis and POMDP theory:
  - expected value of perfect information (Raiffa & Schlaifer 1961);
  - EVPI and the value of the stochastic solution in stochastic programming (Birge 1982, Mathematical Programming);
  - Bayes-adaptive MDPs (Duff 2002, PhD thesis; Ghavamzadeh et al. 2015, FnT ML);
  - hidden-parameter MDPs (Doshi-Velez & Konidaris 2016, IJCAI).
  The paper cites the economics line (Rothschild 1974; Easley & Kiefer 1988) but not these.
- What is new. Packaging the ladder as a reporting protocol for learning-guided metaheuristics with "parity of the action space". Concretely, comparing SHADE to a validated static distribution over (F, CR), not to fixed pairs, is a useful and somewhat under-used control.
- Novelty 2.5/5. As methodology it stands; as a concept it is a renaming of EVPI and the value of memory. It should say so explicitly.

**C2: hidden-quality LeadingOnes laboratory.**
- What is known.
  - The fixed-quality benchmark comes from Biedenkapp et al. 2022 (GECCO) [19].
  - Selection hyper-heuristics on LeadingOnes come from Lissovoi, Oliveto & Warwicker 2020 (ECJ) and Doerr et al. 2018 (GECCO).
  - Exact optimal fitness-dependent control of LeadingOnes is known from Böttcher, Doerr & Neumann 2010 (PPSN) and Doerr, Doerr & Yang 2020 (TCS).
- What is new. Making a per-run latent variable part of the benchmark and computing B* by exact dynamic programming over (time, level, belief). This turns the benchmark into a small Bayes-adaptive MDP with an exactly known value of information, which is a genuinely useful object for the DAC community.
- Novelty 3.5/5. This is the paper's strongest and most original piece.

**C3: proposition.**
- Myopic optimality for expected optimisation time is known ([52], [53]). The fixed-budget pathwise coupling (same uniforms, "a success of any policy implies a success of the myopic one") is a clean small addition. The general direction (fixed-budget statements on LeadingOnes) has been studied (Doerr, Jansen, Witt & Zarges 2013, GECCO; unverified title).
- Novelty 2/5. It is a lemma, needed to make the oracle exact, but not a contribution in its own right.

**C4: practical hosts.**
- Using a hindsight maximum over a forked family with common random numbers as an upper bound is a natural extension of Vermetten et al. 2020's virtual-switching analysis.
- Probe-then-commit is per-run algorithm selection with landscape-like features:
  - Kostovska et al. 2022 (PPSN) [28];
  - Jankovic & Doerr 2020 (GECCO; unverified exact venue);
  - Kerschke & Trautmann 2019 (ECJ) on ELA-based selection, including the known failure to generalise to unseen function classes.
- The negative findings are useful replications: SHADE is about equal to a validated static distribution, and Q-learning's "lock-in" comes from first-index tie-breaking.
- Novelty 2/5. Value as negative and replication evidence is moderate.

---

**C. Soundness audit**

**Strongest parts.**
1. The laboratory is exact, paired (shared q and initial level), and the simulated means match the exact values within four standard errors in all ten registered cells.
2. Every claim on the ladder in Table I is a computed value, not an estimate.
3. Action-space parity in DE parameter control (validated static distribution +0.81 vs SHADE +0.83, Table III) is the right control and clearly reported, including the honest statement that equivalence is not established (90% interval [−0.14, +0.17] is wider than the margin).
4. The Fisher p = 0.69 result, showing that the lower-bound potential does not predict where learners gain, is reported against the authors' own interest. So is the leave-one-function-out loss of up to 5.6 decades.

**Main threats.**

1. **"Unrealised by every learner we tested" is a statement about the learners chosen, not about online learning.**
   - B* itself is an online learner. It is the Bayes-optimal adaptive policy, so the in-run value of information is realised by definition by the right online learner.
   - The learners tested are Thompson sampling and Bayes-myopic. Both are known to be suboptimal in finite horizon with informative-but-costly actions:
     - Russo & Van Roy 2014 (NeurIPS) and 2018 (OR), information-directed sampling, show Thompson sampling can be arbitrarily worse than the Bayes-optimal policy when information and reward are decoupled;
     - incomplete learning of myopic Bayes policies is the authors' own reference [45], [46].
   - That these two sit on the state-feedback rung is what bandit theory predicts. It does not show that the value is unrealisable.
   - Missing learners include:
     - a knowledge-gradient or IDS policy;
     - Bayes-UCB with horizon-aware exploration;
     - a POMCP / BAMCP approximation (Guez, Silver & Dayan 2012, NeurIPS);
     - a recurrent meta-RL policy trained offline on tuning runs (RL², Duan et al. 2016 arXiv; VariBAD, Zintgraf et al. 2020, ICLR). This last one is exactly the DAC-style learner that can realise in-run information from data.
   - Without them, the headline "unrealised" is weak.

2. **"The loss is in learning online, not in the data" (abstract, Section IV-A, Q5).**
   - The comparison is between a data-driven (t,i) policy optimised against a fitted multiplicative model, and a Thompson learner with learned tables and a log-uniform factor grid.
   - The 1.0 to 1.4 point gap could come from:
     - Thompson's exploration cost under a misspecified prior;
     - the grid;
     - the band discretisation of the generic learners.
   - None of these is "online learning" per se. The proper control is the Bayes-optimal policy under the *fitted* model (a data-driven B̂*). If B̂* also loses, the claim is about model misspecification; if it does not, the claim is about the Thompson heuristic. Either way the causal attribution is not identified by the current design.

3. **Approximate rung.** π(t,i) is a lower bound found by projected gradient ascent over 50 time blocks. So B* − π(t,i) is an *upper* bound on the history value, and "within 0.23 points of the best learner" compares a learner to an approximate optimum.
   - Optimal memoryless POMDP policies are hard in general. Here, however, the state space is small enough to report the duality gap, or to check refinement to 100 or 200 blocks.

4. **Generality of the laboratory.** There are two operators, a scalar q acting only on RLS2, a three-point prior, and a quadratic budget. The value of information is small partly by construction:
   - only one operator is informative;
   - the RLS2 vs RLS1 crossover at n/2 makes the decision trivial for half the run.
   - The conclusion "the value is small" cannot be generalised without varying the prior spread, the number of hidden types, and whether q affects both operators. Indeed the value falls from 1.2 to 0.6 with n, which suggests it vanishes asymptotically, which is itself a result to prove.

5. **Ceiling and floor effects in DE.**
   - With D = 10, 1000 generations, a population of 100 and a 1e-8 floor, the upper bound is zero in 13 of 24 functions "because the validated policy reaches the error floor".
   - This is a budget choice, not evidence of no potential. Larger D (20, 40) or smaller budgets would test whether "potential is concentrated in multimodal functions" holds.
   - The hindsight maximum over 25 noisy outcomes per run also includes the selection on noise, which the paper acknowledges. It should be debiased, for example by the expected maximum under exchangeable noise from replicated forks.

6. **Restricted upper bound.** The two-segment upper bound fixes the switch at generation 500. It bounds that family, not adaptive control.

7. **Probe-then-commit.**
   - Training and test instances are transformations of the same 24 functions, so a recognition rate of 0.82 to 0.87 is function-identity classification.
   - Efficiency 0.99 is measured against a label-commit that uses the same probe, which makes it nearly tautological once recognition is high.
   - The informative numbers are +0.59 over the pooled strategy on fresh instances (p = 0.002, n = 24 functions) and the LOFO failure.
   - The registered concentration prediction failed: 32% of the potential in three functions on fresh instances, against a predicted 86%. So the per-function distribution of value is unstable.

8. **Registration.** Predictions are logged internally, with md5 hashes. Batteries are sequential, and later hypotheses were informed by earlier results (Limitations iii). "11 of 12" and "4 of 4" read as confirmatory, but the hypotheses are not independent and come from the same team iterating. Table II is explicitly post hoc. The abstract should not mix registered and post-hoc numbers without marking them.

9. **Statistics.** The function is the unit (n = 24), the Wilcoxon tests are Holm-corrected, and margins of 0.1 decade / 0.5 point / 0.05 point are chosen by the authors with no stated justification. Many comparisons across Tables I to IV are not jointly corrected. The cell totals in Table II (90 cells) mix hosts with very different headroom.

**Abstract claims that exceed the evidence.**
- "No learner captures more than a quarter of [the in-run value]". This is true only for the learners selected (threat 1).
- "The loss is in learning online" (threat 2).
- "SHADE shows no detectable difference" is fine. It should not be read as equivalence, which the body admits was not established.

---

**D. Score block and recommendation**

| Item | Score |
|---|---|
| Content-and-novelty | 61 |
| Overall | 55 |
| Relevance to CEC | 4 |
| Originality | 3 |
| Soundness | 3 |
| Experimental evaluation | 3 |
| Significance | 3 |
| Clarity | 2 |
| Ceiling (content) | 73 |

Recommendation: borderline, leaning weak reject on overall presentation.

On clarity: the paper is extremely dense. Every paragraph carries 5 to 10 numbers, there are references to internal "Entry 297/298", and Fig. 1b and Fig. 2b are legible only with effort. Four RQ threads compete for 8 pages.

Three things that would move my score up by 10 points:
1. Add strong Bayes-adaptive learners (IDS or knowledge gradient, BAMCP, and a recurrent meta-RL / DAC policy trained on the tuning runs) to the laboratory, and report whether any realises B* − π(t,i).
2. Add a data-driven B̂* control to separate "online learning" from "model misspecification".
3. A formal result on how the in-run value of information scales with n and prior spread, plus a laboratory variant where the value is large, to show the audit discriminates.

---

**E. How to improve the content** (ranked by expected gain per unit of effort)

**METHOD proposals**

M1. **A data-driven Bayes-optimal control.**
- (i) Fit the multiplicative model and prior on the tuning runs, as already done for π̂(t,i). Solve the exact DP for B̂* under that model, and evaluate it exactly in the true process.
- (ii) It isolates whether learned-table Thompson's 1.0 to 1.4 point loss is due to online exploration or to the fitted model. This is the causal claim of the abstract.
- (iii) 2 to 3 days; the DP already exists.
- (iv) Risk: B̂* may realise the value. That refutes "learned from data, structure loses most of the gain", but gives a sharper, true statement.
- (v) +4.

M2. **Horizon-aware Bayesian learners: knowledge gradient / IDS / BAMCP.**
- (i) Implement the knowledge gradient (Frazier, Powell & Dayanik 2008, SIAM J. Control Optim.) and IDS (Russo & Van Roy 2018, OR) on the laboratory posterior. Optionally add BAMCP with a few thousand simulations per decision.
- (ii) This directly answers whether the in-run value is "unrealised" or only unrealised by myopic and Thompson rules.
- (iii) 4 to 6 days, numba-feasible.
- (iv) Risk: they capture most of the value. That reframes the thesis as "the right Bayesian learner realises it; standard AOS learners do not", which is a more useful message.
- (v) +4.

M3. **A recurrent meta-learned controller (DAC with memory).**
- (i) Train a small GRU policy offline on tuning runs (policy gradient or evolution strategies) with inputs (t, i, recent outcomes), and compare it to π̂(t,i) and B*.
- (ii) DAC is the main competing paradigm, and RL² / VariBAD-style agents are what realise value of information in hidden-parameter MDPs. Reviewers from DAC will ask for this.
- (iii) 7 to 10 days.
- (iv) Risk: training instability.
- (v) +3.

M4. **A debiased hindsight bound.**
- (i) Replicate forks with independent seeds after the switch, and subtract the expected maximum of 25 exchangeable outcomes, or report max-of-means rather than mean-of-maxes.
- (ii) It makes the DE upper bound an estimate of policy potential rather than of noise selection.
- (iii) 3 days.
- (iv) Low risk.
- (v) +2.

**FORMAL proposals**

F1. **Decomposition theorem.**
- Definition: V_O ≥ V_{B*} ≥ V_{π(t,i)} ≥ V_sched. Here V_O − V_{B*} is the expected value of perfect information and V_{B*} − V_{π(t,i)} is the value of memory.
- Proposition: for any online learner L using the same actions, L − π(t,i) ≤ V_{B*} − V_{π(t,i)}; this follows from the Bayes optimality of B*.
- Stating it with the Birge and Raiffa–Schlaifer terminology costs half a column and converts C1 from "protocol" to "identified estimands".
- +2, 1 day.

F2. **Asymptotics of the value of information in the laboratory.**
- Candidate theorem: with T = cn² and a finite prior over q, (V_{B*} − V_{π(t,i)})/n → 0 as n → ∞. The reason is that after O(log n) RLS2 trials in the first half of the run the posterior concentrates, while the decision-relevant window around the crossover level grows linearly. A rate such as O(√(log n / n)) might be provable.
- This would explain the observed drop from 1.2 to 0.35 and turn "small" into a theorem with conditions. It would also say when the value is not small: when the crossover depends on q, and when the informative operator is costly to try.
- +4, 1 to 2 weeks.

F3. **When state feedback suffices (a sufficiency condition).**
- Proposition: if the level process's transition kernel given (t, i, a) is such that the posterior on q is a measurable function of (t, i) almost surely under the optimal policy, then the value of memory is zero.
- More useful is a bound: V_{B*} − V_{π(t,i)} ≤ L·E[ dTV( p(q | history), p(q | t, i) ) ], where L is the Lipschitz constant of the value in the belief.
- This formalises the paper's key empirical observation, that the level reached at time t carries information about q.
- +3.

F4. **Coupling lemma extension.**
- Extend the fixed-budget myopic proposition to the known-q case with k operators and any fitness-level process where the jump distribution after an improvement does not depend on the operator. State it as a general fitness-level dominance result.
- +1.

**EVIDENCE proposals**

E1. **Laboratory variants where information matters.**
- Let q affect both operators in opposite directions, use a 5-point or continuous prior, add a third operator that is costly but informative, and use OneMax with RLS_k (Doerr's fitness-dependent k).
- Show cells where V_{B*} − V_{π(t,i)} is large, and test whether the learners realise it. An audit that only ever reports "small" is open to the charge that it cannot discriminate.
- 5 to 7 days. Risk: the values stay small, which strengthens the claim.
- +4.

E2. **DE at larger dimension and tighter budgets.**
- D = 20 and 40, with budgets of 2,000·D and 10,000·D, to remove floor effects in the 13 functions with zero upper bound.
- Repeat the two-sided potential and the probe-then-commit experiments.
- 1 to 2 weeks of compute.
- +3.

E3. **Real out-of-family generalisation for the probe learner.**
- Train on BBOB and test on CEC 2017 / 2022 functions or on affine function combinations (Vermetten et al.'s MA-BBOB, 2023; unverified venue). Add an abstain-to-pooled rule triggered by posterior entropy, and report regret.
- This answers the 5.6-decade safety issue constructively.
- 5 days.
- +3.

E4. **One real combinatorial host with nontrivial headroom.**
- For example R||Cmax, already present: a full ladder there, including an offline state-feedback policy.
- +2.

**What to cut to make room (8 pages).** Section IV-D (the Q-learning lock-in and depletion mechanisms) and most of the scheduling/ALNS numbers. Make Table II a one-line summary. Drop the SHADE paragraph to two sentences.

**Journal version.** Put in it the full Bayes-adaptive learner comparison (M1 to M3), the formal results F1 to F3, the laboratory variants (E1), the DE dimension sweep, the scheduling and ALNS hosts in full, and the whole prediction log with timestamps.

**The paper I would love to read.** A paper re-centred entirely on the laboratory as a Bayes-adaptive control benchmark for evolutionary computation. Its headline would be: "In a hidden-parameter LeadingOnes MDP, we compute exactly the value of perfect information and the value of memory, prove how they scale with n, and show which learners realise them: standard AOS/Thompson/myopic learners stall at the offline state-feedback rung; horizon-aware Bayesian or meta-learned recurrent controllers do (or do not) reach B*." The DE label experiment would follow as one practical illustration that a learned class model realises the value of a hidden label only in-family. The other 90-cell practical audit would be compressed to one table. The rhetorical claim that "online learning adds little" would be replaced by a precise one: what learners can add is bounded by an identified estimand, and the standard AOS learners realise a known, computable fraction of it.

---

**F. Answers to the authors' questions**

**Q1.** Mostly known good practice, formalised well. The ladder is EVPI plus the value of memory from decision theory and POMDPs, and the "(t,i)" rung is DAC. The genuine delta is:
- action-space parity, notably the validated static distribution as a competitor for SHADE;
- the insistence on computing the rungs exactly in a benchmark;
- a two-sided potential rather than only an oracle gap (as in the closed-gap metric of algorithm-selection work).
That is a useful methodological contribution, but not CEC-grade novelty by itself. Its novelty comes from the laboratory.

**Q2.** It is a meaningful extension, not a toy: it is the first EC control benchmark I know of with an exactly solvable Bayes-adaptive optimum. The decomposition does support "structure-aware learners sit on the state-feedback rung". It does not support the claim that the remaining value is out of reach of online learning, because only Thompson and myopic rules were tested, and B* itself is an online learner. The (t,i) value is also only a lower bound from gradient ascent.

**Q3.** The two-sided bound is sound as defined, and the common random numbers are well used. It is informative only where floors do not bind; its zeros in 13 functions are a budget artefact. It is biased upward by the maximum over noisy outcomes, and it bounds only one-switch policies with a fixed switch time. The paper is honest about the lower bound in the other hosts (Fisher p = 0.69), which, as a consequence, undercuts "potential" as a practical predictor outside DE strategy selection.

**Q4.** It adds little beyond per-run algorithm selection (Kostovska et al. 2022) except the efficiency accounting and the zero-cost probe observation. The threats that matter most are:
- same-function train/test (recognition is near-classification);
- efficiency measured against a same-probe label commit;
- the concentration in three functions (and the failed concentration prediction);
- the LOFO collapse.
The +0.59 decades on fresh instances is the result to keep.

**Q5.** Partly.
- Supported: "the value is the value of information", by construction; "small and exact in the laboratory"; "offline state feedback reaches what structure-aware learners reach".
- Not supported: "unrealised" in general, which needs horizon-aware Bayesian or meta-RL learners.
- Not identified: "an online learner with tables learned from the same data loses most of it, whereas offline state feedback keeps it". This needs a data-driven B̂* control, because the gap may come from Thompson under misspecification, not from learning online.

**Q6.**
- Add: the Bayes-adaptive learner comparison (data-driven B̂*, knowledge gradient / IDS, recurrent meta-RL) together with the asymptotic value-of-information theorem.
- Soften: the generic claim that online learning adds little, and the abstract's "unrealised by the learners" framing, into "standard AOS learners realise at most X% of an identified bound".
- Drop: most of the scheduling and ALNS narrative.

SCORES: content_novelty=61; overall=55; relevance=4; originality=3; soundness=3; evaluation=3; significance=3; clarity=2; ceiling=73; recommendation=borderline; confidence=4
