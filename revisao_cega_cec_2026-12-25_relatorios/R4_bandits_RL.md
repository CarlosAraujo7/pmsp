**Reviewer's note on blindness (for the coordinator, not part of the review).** The context I was started with contained project memory, including scores and summaries of earlier review rounds, plus the git log. I read only the two permitted files, ran a few prior-art searches, and based the review on the PDF alone. I cannot prove the scores are free of anchoring, so do not count this as a fully blind replicate.

# Review: "What Can Online Operator Learning Add?"

## A. Claimed contributions

- **C1.** A "budget-fair audit": an information ladder of policies sharing the learner's actions (validated schedule, offline state feedback (t,i), Bayes-optimal, oracle), with the estimands potential and efficiency.
- **C2.** An exactly computed laboratory: RLS_k, k in {1,2}, on LeadingOnes with a hidden per-run quality q. State feedback explains most of the learners' gain; the in-run layer is 0.6-1.2 points; a knowledge-gradient (KG) learner captures much of it.
- **C3.** Formal results: myopic optimality for known q, a zero-layer corollary, and an O(n^{-1/2+ε}) vanishing rate. Under drift the layer grows. A pre-run diagnostic ranks it.
- **C4.** A two-sided potential bound for DE strategy selection, and negative results for 27 online learners at D=20.
- **C5.** Probe-then-commit with a hidden BBOB label.

## B. Novelty audit

**C1, ladder and estimands. Novelty 2.5/5.**
- *Known:* Oracle-gap normalisation is standard in algorithm selection (Bischl et al., ASlib, AIJ 2016). Switching potential was quantified by Vermetten et al. (GECCO 2019, 2020). Static-versus-dynamic comparison is the core of DAC (Biedenkapp et al., ECAI 2020; Adriaensen et al., JAIR 2022). Oracle − Bayes and Bayes − restricted policy are expected-value-of-information quantities (Howard 1966).
- *New:* Inserting an offline (t,i) rung and a Bayes-optimal rung between schedule and oracle, with action-space parity enforced.
- *Verdict:* A useful protocol. It stands only together with C2.

**C2, laboratory. Novelty 3/5.**
- *Known:* Biedenkapp et al. (GECCO 2022) give optimal portfolio policies on LeadingOnes. The paper misses Covini, Antipov and Doerr, "Enhancing Parameter Control Policies with State Information" (arXiv:2507.08368, 2025). That work derives optimal or near-optimal RLS_k policies on LeadingOnes for different amounts of state information, which is very close to the "value of a richer state" rung. The sentence "None measures the potential before the learner is built, equalises the action space..." must be re-argued against it. The hidden parameter is a HiP-MDP, and exploiting an offline-fitted latent model online is the latent-bandit setting (Hong et al., "Latent Bandits Revisited", NeurIPS 2020), also uncited.
- *New:* The hidden quality, the exact B*, and exact sizes for each rung.
- *Verdict:* The strongest contribution, and it stands alone.

**C3, formal results. Novelty 2.5/5.**
- Myopic optimality is acknowledged as a fixed-budget variant of known results. The corollary is close to a tautology: a maximiser of a prior mean attains the mean of the maxima only if it is optimal everywhere.
- The vanishing rate is new for this process, but it is an explore-then-commit argument with an elementary coupling. Growth under drift is expected from non-stationary bandits.
- *Verdict:* Supporting material as it stands. It could become the core (see E).

**C4, DE. Novelty 2.5/5.**
- Offline choices beating adaptation is reported (Francesca et al. 2011; Yuan et al. 2014, both cited). The forked common-random-number bound is a good device. The D=20 finding that potential exists but is purely temporal is mildly new.
- *Verdict:* Useful empirical evidence, but not decisive.

**C5, hidden label. Novelty 2/5.**
- This is per-run algorithm selection from trajectory features (Kostovska et al., PPSN 2022), with BBOB function recognition as the intermediate step.
- *Verdict:* Does not stand on its own.

## C. Soundness audit

**Strongest evidence**
- Exact forward distributions and dynamic programming remove simulation noise from the rungs.
- Learners are paired on q and the initial level.
- The fitted-model KG is compared with the policy planned on the *same* fitted model (0.02-0.10 below it). This separates planning loss from model loss.
- SHADE is matched against a validated static distribution with the same sampler. Few DE papers do this.
- The authors report unfavourable results: 2 of 5 predictions held in two batteries, and a 5.6-decade loss on an unseen function.

**Serious threats**

1. **The central decomposition mislabels learning as "state".**
   - Under a hidden q, (t,i) is not a pure optimisation state. Progress i at time t is close to a sufficient statistic for q. The paper's own proof makes this explicit: the (t,i) policy plays RLS2 as a probe, "separates the levels of the values of q", then acts by "reading q off (t,i)". That is probe-and-classify, which is in-run identification with compressed memory.
   - So the statement that the state-feedback policy "does not learn", and that the in-run layer is "the only part that requires learning within the run", are definitional rather than empirical.
   - B* is itself computable offline, as the introduction concedes. B* − (t,i) is therefore the *value of memory beyond (t,i)*, not the value of online learning. What vanishes with n is the need for memory. The value of identifying q (oracle − best policy that ignores q) does not vanish.
   - A level-only rung π(i) is missing. It would show how much of the 1.2-2.5 points of "state" is implicit inference about q.

2. **The schedule rung is weak.** It is described as "a schedule with the best switch time", that is, one switch. The state gain therefore mixes open-loop versus closed-loop control with one switch versus many. The optimal open-loop schedule should be computed.

3. **KG's success does not extend in n.**
   - From Table I at c=0.4, my computed captures are about 0.89 (n=100), 0.63 (n=200) and −0.22 (n=400: KG 90.46, (t,i) 90.59, B* 91.18).
   - The abstract calls the last case "a tie". The trend is a systematic decline, and the paper attributes it to over-testing RLS2 at q=1. A rule multiplying a one-step gain by the whole remaining budget should over-explore as T=cn² grows.
   - "Captured mostly by KG" is a small-n statement.

4. **Effect size versus margin.** The authors' own equivalence margin is ±0.5 points, and the layer is 0.59-1.18. Capture ratios with denominators near 0.6 are fragile. The offline policy uses 50 time blocks, while B* appears to use every step. The time-discretisation part of the layer is not reported.

5. **The rate may be loose.**
   - The exponent 3/2 arises from requiring the probe gap to dominate later O(√n) fluctuations. In this laboratory the oracle rates for q=0.3, 1 and 3 differ strictly at early levels, so level gaps grow linearly after a short probe.
   - A probe of O(log n) levels then looks sufficient, suggesting O(log n / n) for O − S. This is my heuristic, not a proof.
   - Table I agrees in direction: O − S at c=0.4 is 2.08, 1.49, 0.94, with local slopes of about −0.48 and −0.66, steepening past −1/2. The "open" matching lower bound may be false.

6. **The D=10 upper bound is mostly uninformative, and the abstract hides this.** It is zero in 13 functions because of the error floor. In the 10 functions where it exceeds the margin, a noise-only null "is as large as the bound in all 10". The abstract reports "above the margin in 10" and omits the null. The honest summary is 13 floored and 10 not distinguishable from hindsight noise.

7. **The D=20 negative is conditional on the models tried.**
   - There is no upper bound at D=20, so "this potential is temporal, not in-run information" rests on one threshold-type rule and one two-class latent model. A two-class model fitted on few tuning runs can fail to find information that exists.
   - I see no reported positive control in DE, although the paper's own "rule of use" demands a planted effect.

8. **Asymmetric information.** The validated strategy and schedule are selected *per function*, so they know the label. Online learners must identify a good strategy within 600 generations. Tuning learners' hyperparameters per function does not give them an equivalent prior. A warm-started learner initialised from the same tuning runs is the fair counterpart at D=20.

9. **"Budget-fair" is not demonstrated.** The method says competitors are evaluated "with the tuning priced", but I found no price in the results. A reader cannot tell after how many runs offline tuning pays.

10. **Generality and inference.** Means over 24 functions are dominated by a few: strategy selection drops from +1.14 to +0.54 without the two Rosenbrock functions, and three functions carry the label potential. The diagnostic's Spearman of 0.89 is over 22 cells from the same generative family it assumes, with no trivial baseline such as the prior spread of q.

11. **"84 of 99 predictions held"** is not evidence. Predictions differ in difficulty, the batteries were sequential, and the log is internal. The paper admits this, so the tally should go.

**Abstract claims the evidence does not carry**
- "The value that only in-run learning can add" (threat 1).
- The D=10 bound without its null (threat 6).
- Drift: "the value grows with the run instead" is shown for n=100 to 400. With a fixed number of switches the layer should saturate, so "persists" is safe and "grows" is not.
- The abstract does not call the zero-layer condition exact, but the thesis as phrased in Q5 does. The corollary proves it for O − S only and concedes B = S < O is possible.

## D. Scores and recommendation

| Item | Score |
|---|---|
| Content and novelty | 57 |
| Overall | 50 |
| Relevance | 5 |
| Originality | 3 |
| Soundness | 3 |
| Evaluation | 3 |
| Significance | 3 |
| Clarity | 2 |
| Ceiling | 70 |

**Recommendation: weak reject.** The laboratory is careful, but its headline depends on a questionable label. The theory is mostly expected, and the practical half is inconclusive or conditional. On presentation, the abstract carries over twenty numbers, Section IV is an unbroken stream of results, Fig. 1a is overloaded, and six hosts are compressed into sentences.

**Three things that would add 10 points**
1. Redefine the decomposition as implicit identification versus explicit memory, with a π(i) rung and an optimal open-loop schedule.
2. Prove a sharp two-sided rate separating memory-based from (t,i) policies.
3. Show one practical host where in-run information provably has value and a learner captures it, with a planted positive control.

## E. How to improve the content

Ranked by gain per unit of effort. The risk column says how each could fail or undercut the thesis.

| # | Type | Proposal | Days | Risk | Points |
|---|---|---|---|---|---|
| 1 | Formal | Memory-ladder redefinition | 3-4 | Low; may shrink "state feedback" | +3 to +4 |
| 2 | Formal | Sharp rates | 7-10 | Medium | +3 to +4 |
| 3 | Method | Horizon-corrected KG | 3-4 | Low | +2 |
| 4 | Evidence | Planted hidden variable in DE | 5-7 | Medium | +3 |
| 5 | Evidence | Warm-started learners at D=20 | 4 | May overturn the negative | +2 |
| 6 | Method | Noise-corrected potential estimator | 4-5 | Low | +2 |
| 7 | Method | Diagnostic with a decision rule | 5 | Medium | +1 to +2 |
| 8 | Formal | Drift law | 5-7 | Medium | +1 to +2 |
| 9 | Evidence | Second exactly solvable process | 5-8 | Medium | +2 |

**Formal content**

- **(1) Memory ladder.**
  - *Definition:* for a statistic φ of the history, let V(φ) be the best value over policies measurable in φ. The layers are V(t), V(i), V(t,i), V(history), oracle. Call V(t,i) − V(i) the *implicit identification value* and V(history) − V(t,i) the *explicit memory value*.
  - *Why:* it removes the strongest conceptual objection and links directly to Covini et al. Compute the control case with q known: any V(t,i) − V(i) that remains there is a deadline effect, not inference. By the paper's myopic proposition it should be zero, which is a clean identification result.
- **(2) Sharp rates.**
  - *Candidate theorem:* if oracle rates differ strictly across q at the starting levels, then O − B = O(log n / n) and O − S = O(log n / n). If two values of q share the same oracle rate after the probe but need different actions later, then O − S = Ω(n^{-1/2}) while O − B = O(log n / n).
  - *Why:* this gives a dichotomy for when a learner needs memory, which is a genuine finding. If the second half fails, the first half still improves the published bound. The Table I values of O − B at c=0.4 (1.10, 0.67, 0.35) are compatible with a rate near 1/n.
- **(8) Drift law.**
  - *Candidate:* with K switches per run, history-based policies lose O(K log n / n), while (t,i) policies lose Θ(1) for fixed K ≥ 1. The layer then converges to a positive constant. Computing that constant replaces "grows" with a statement that can be tested.

**Methods**

- **(3) Horizon-corrected KG.** Replace the one-step gain × remaining budget with the best m-step lookahead value per unit cost (the KG(*) idea of Frazier and Powell), or with truncated dynamic programming over the posterior. Test at n=400, 800 and 1600. This addresses the visible failure at n=400. If it still fails, the paper gains an honest boundary.
- **(6) Noise-corrected potential.** Fork R replicates per policy after the switch. Split replicates into selection and evaluation halves to remove the maximisation bias, and report an interval for E[max over policies of the conditional mean]. This would turn "10 functions above the margin but equal to the null" into an answer. Run it at D=20 as well, where the upper bound is missing.
- **(7) Diagnostic with a decision rule.** Correct the overestimation by parametric bootstrap from the fitted latent-class model. Output "learn / do not learn" with an error rate, compare with trivial baselines (spread of q, between-run variance), and validate outside the generating family.

**Evidence**

- **(4) Planted hidden variable in DE.** Per run, hide a variable that changes which strategy is best, for example a random rotation or conditioning level, or a noise level, with a tunable strength. Show that the audit detects potential, that the latent-class learner captures it, and that both go to zero with the strength. This is the missing positive control and connects the two halves of the paper.
- **(5) Warm-started learners at D=20.** Initialise bandit priors per time segment from the same tuning runs the schedule uses. If they tie the schedule, the message becomes "the prior matters, not the adaptation". If they win, the thesis must be softened, but the paper improves.
- **(9) Second exact process.** OneMax with RLS_k, or LeadingOnes with four operators and two hidden parameters. The aim is to show that the rates and KG's behaviour are not specific to one chain. Exact B* may need belief discretisation.

**The version I would love to read.** Re-centre on one question: *when does an operator selector need memory?* The headline would be: "A policy that sees only time and progress already identifies a hidden operator quality implicitly. Explicit memory is worth something only in short runs, under drift, or when different hidden values progress at the same speed, and we give the rates." The laboratory carries the exact ladder, the dichotomy theorem and a horizon-corrected learner. One DE section then shows the same pattern with a planted variable and with the D=20 schedule.

**To make room,** cut the scheduling, routing and ALNS sentences, the parameter-control table, most of Section IV-D, the prediction tally and the leading-index Q-Learning remark. Compress the label experiment to one paragraph.

**For the journal version,** include all hosts, full proofs, the tuning price curves, the SHADE analysis, the leave-one-function-out study and the complete misspecification grid.

## F. Answers to the authors' questions

**Q1.** Mostly good practice assembled well, with a real but modest delta. Switching potential, oracle gaps, static-versus-dynamic comparison and value of information all exist. The delta is the matched action space plus two intermediate rungs, (t,i) and B*, that split the oracle gap. By itself this is slightly below CEC-grade novelty; with exact values in the laboratory it reaches it.

**Q2.** A meaningful extension, although still a small model: two operators, one scalar, and only one informative arm. Exactness is its merit. The decomposition is arithmetically valid but the labels are not. (t,i) contains information on q, so "state" includes implicit learning. It supports "learners add little beyond a (t,i) policy", not "learners gain mostly without learning".

**Q3.** The forking design is sound, and the hindsight maximum is a valid upper bound for that policy family. It is weakly informative at D=10 because of the floor (13 functions) and the noise null (all 10 others above the margin). The D=20 schedule gain is genuine. The learner negative concerns these learners, credits and cold starts. The statement that no in-run information exists is not established without an upper bound and a positive control.

**Q4.** Only slightly. It confirms per-run selection with a class model, on fresh instances, which is good practice. The main threats are: a closed world of 24 functions whose instances are transformations of one another; label potential carried by three functions; a random-strategy probe that is not significantly better than the pooled strategy on fresh instances (p = 0.17); a better probe that was introduced post hoc; and failure on unseen functions, which is the case practitioners face.

**Q5.** In part.
- The first clause is true by construction.
- The second is supported numerically in the laboratory but depends on calling (t,i) "not learning".
- "Zero exactly when" is proved for O − S, not for the in-run layer.
- Vanishing is a correct, expected consequence of consistent identification, and the rate may be loose. "Grows" under drift should be "persists".
- "Mostly captured by KG" fails at n=400.
- The diagnostic ranks cells inside its own model family.

The sizes are new; the directions are expected from Bayesian adaptive control and from restless or non-stationary bandits.

**Q6.** Add the two-sided rate dichotomy (proposal 2), illustrated by the planted DE experiment. Drop the claim that the in-run layer is "what online learning adds" and call it the value of memory beyond time and progress. Soften the KG claim to short horizons, and remove the prediction tally.

## G. Scores

SCORES: content_novelty=57; overall=50; relevance=5; originality=3; soundness=3; evaluation=3; significance=3; clarity=2; ceiling=70; recommendation=weak reject; confidence=4
