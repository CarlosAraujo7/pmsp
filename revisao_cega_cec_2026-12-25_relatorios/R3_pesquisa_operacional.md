**A. CLAIMED CONTRIBUTIONS**

The paper asks what an online operator-selection learner can add beyond offline-tuned competitors with the same actions.
- **C1.** A budget-fair audit: an "information ladder" (validated schedule, offline policy of time and level (t,i), Bayes-optimal B*, oracle) with the estimands potential and efficiency.
- **C2.** An exactly computable laboratory: RLS_1/RLS_2 on LeadingOnes with a hidden per-run multiplier q. The in-run layer B*−(t,i) is 0.6–1.2 points. Myopic and Thompson learners miss it; a knowledge-gradient (KG) learner largely captures it.
- **C3.** Formal results: myopic optimality for known q, a zero-layer corollary, and vanishing of the layer with n at O(n^(-1/2+ε)). Numerically, the layer grows when q drifts.
- **C4.** A pre-run diagnostic from tuning runs (Spearman 0.89).
- **C5.** DE evidence: a two-segment hindsight bound, a D=20 regime where a schedule gains but 27 learners do not, and a matched static control for SHADE.
- **C6.** A probe-then-commit learner for a hidden BBOB function label.

**B. NOVELTY AUDIT**

**C1, the ladder. Novelty 2.5/5.**
- *Known:* offline-tuned versus online operator selection (Francesca et al., EvoCOP 2011; Yuan et al., LION 2014). Share of the oracle gap closed (ASlib, AIJ 2016). Expected value of perfect information (Howard, 1966). Potential of switching (Vermetten et al., GECCO 2019 and 2020). DE parameter control against an oracle (Tanabe and Fukunaga, IEEE T. Cybernetics 2020).
- *New:* assembling these around one action space, with an offline state-feedback rung between schedule and Bayes-optimal.
- *Verdict:* useful methodology, but it does not stand alone as theory or method. The (t,i) rung is also conceptually mislabelled (see C, point 1).

**C2, the laboratory. Novelty 3/5.**
- *Known:* LeadingOnes with ground-truth policies for DAC (Biedenkapp et al., GECCO 2022). The effect of richer state on LeadingOnes control policies is studied in "Enhancing Parameter Control Policies with State Information" (arXiv 2507.08368, 2025), which is not cited. Hidden-parameter MDPs, Bayes-adaptive MDPs and KG are standard.
- *New:* the hidden type, and the size of each layer.
- *Verdict:* the most original part. It stands as a benchmark. The qualitative learner ranking is what theory predicts, as the authors concede.

**C3, formal results. Novelty 2.5/5.**
- Myopic optimality is a pathwise restatement of known LeadingOnes results (Böttcher et al. 2010; Doerr et al. 2020). The corollary is close to definitional.
- The vanishing proposition is new here, but it is an explore-then-exploit argument with a sublinear probe: any identifiable static parameter has vanishing normalised regret.
- *Verdict:* only the vanishing result carries weight, and it lacks a lower bound.

**C4, the diagnostic. Novelty 3/5.**
- Closest prior art, not cited: "To Switch or not to Switch: Predicting the Benefit of Switching between Algorithms based on Trajectory Features" (Vermetten, Wang, Sim, Hart, EvoApplications 2023, arXiv 2302.09075). It predicts switching benefit on BBOB, with leave-one-function-out validation.
- *New:* predicting the value of in-run learning rather than of switching.
- *Verdict:* promising, but validated only in the laboratory that motivated it.

**C5, the DE audit. Novelty 2.5/5.** The forked two-segment design is careful. The matched static distribution for SHADE is the most useful practical control in the paper. The rest replicates "offline tuning wins".

**C6, the hidden label. Novelty 2/5.** This is per-run algorithm selection from trajectory features (Kostovska et al., PPSN 2022) with a classifier in the middle. It does not stand alone.

**C. SOUNDNESS AUDIT**

*Strongest evidence.* Exact forward evaluation of policies; paired runs; the fitted-model comparison, in which KG beats the (t,i) policy fitted on the same tuning runs by 0.3–1.2 points in all five cells; the SHADE control; fresh instances 16–25; and candid reporting of failed predictions.

*Most serious threats.*

1. **The (t,i) rung is not "state feedback without learning".** The paper says of it, "it does not learn". By the paper's own first proposition, for known q the optimal policy depends on the level i only. The gain from adding t to i therefore comes from q being unknown: elapsed time and level together form a statistic of q. The vanishing proof says so explicitly ("reading q off (t,i)").
   - So the 1.2–2.5 points attributed to "state" mix reaction to progress with implicit identification of the hidden variable from the run.
   - The headline "a learner's advantage is mostly state feedback" depends on where this line is drawn. A level-only rung π(i) is missing. Without it the decomposition does not support the central claim.

2. **The numerical case for vanishing is thin.** For c=0.4, Table I gives an exact layer of 0.98, 0.82 and 0.59 points at n=100, 200 and 400. The upper bound at n=1600 is also 0.59. The bound therefore shows no decline beyond the value already measured at n=400, and it remains above the 0.5 margin. The proposition may be true, but "vanishes" is not visible at practical sizes. There is also a definitional gap: the computed (t,i) policy uses 50 time blocks, whereas the proof needs a probe that is a shrinking fraction of the budget.

3. **"Exact" B\*.** Dynamic programming over a continuous belief needs a grid or a finite reachable set. No discretisation error is reported. In Table I, KG scores 40.38 against B*=40.37, and captures reach 1.1. Simulation noise probably explains this, but a numerical bound should be given, since the layer is only 0.6–1.2 points.

4. **KG fails where scale begins.** At n=400 KG (90.46) is below (t,i) (90.59) while B* is 91.18, so it captures none of a 0.59-point layer. The abstract calls this "a tie". The positive claim holds for n≤200 with two operators and three values of q.

5. **The DE hindsight bound is nearly uninformative.** The maximum over 25 noisy outcomes is biased upward, and the authors' own noise-only null is as large as the bound in all 10 functions above the margin. The 13 zeros are functions at the error floor, so they are zero by construction. The abstract reports "zero in 13 … above the margin in 10" but omits the null result.

6. **"This potential is temporal, not in-run information" is over-claimed.** It rests on two offline rules, one using the error at the cuts and one a two-class model, both fitted on five tuning instances per function. Their failure is absence of evidence, not a bound.

7. **The D=20 learners face an informational asymmetry.** The validated strategy and schedule are chosen per function, so they know the label; the paper admits this for D=10. The average deficits (−0.48 to −1.48 decades) are worse than random (−0.32), which suggests that these credits and learners malfunction. The "27 learners" are variants of a few families, not 27 independent tests. A label-blind pooled schedule should be the primary comparator.

8. **The 0.99 efficiency has a favourable denominator.** The pooled commit starts 0.43 decades below the no-probe single strategy. Against that strategy the gain is +0.18, or +0.26 with p=0.17 on fresh instances. The cheaper probe is more convincing (+0.59, p=0.002), but BBOB instances are transformations of the same 24 functions, and three functions carry the label potential.

9. **The diagnostic's 22 cells are not independent.** Spread and budget vary systematically, so a trivial predictor such as the spread s might also rank them well. No such baseline is reported.

10. **"84 of 99 predictions held" is not evidence.** The log is internal, the batteries sequential, and prediction difficulty is unknown. The paper says so, yet repeats "registered, x of y" throughout.

*Abstract claims not carried by the evidence:* "state-feedback" as something separate from learning; the DE bound without its null; and the implied generality of the KG result.

**D. SCORES AND RECOMMENDATION**

- Content and novelty: 57
- Overall: 50
- Relevance 5, originality 3, soundness 3, evaluation 3, significance 3, clarity 2
- Ceiling: 69
- Recommendation: weak reject

The abstract and Section IV are extremely dense, and many results appear only as parenthetical numbers.

*Three things that would move my score up by 10 points:*
1. A decomposition that separates reaction to the level from implicit identification, with a π(i) rung.
2. A matching lower bound, or a law for the layer that covers both static and drifting q.
3. One practical host where the in-run layer is shown to be positive, predicted beforehand by the diagnostic, and then realised by a learner.

**E. HOW TO IMPROVE THE CONTENT**

Ranked by expected gain per unit of effort. Durations are rough estimates of researcher working time.

1. **[Evidence/Method] Add the level-only rung π(i).**
   - (i) Compute the best π(i) exactly in all existing cells. Report schedule, π(i), π(t,i), B* and oracle.
   - (ii) It repairs the main conceptual flaw.
   - (iii) 1–2 days; the forward code exists.
   - (iv) High risk to the current wording: much of the "state" layer may turn out to be identification. That would be a better finding.
   - (v) +3 to +4.

2. **[Method] Penalised information-relaxation bounds for DE.**
   - (i) Replace the raw hindsight maximum with a dual bound: subtract a zero-mean penalty for using future information, built from a fitted value function (Brown, Smith and Sun, *Operations Research* 58(4), 2010).
   - (ii) It turns an admitted noise maximum into a usable upper bound.
   - (iii) 5–8 days; replicated continuations from the switch point are needed.
   - (iv) The bound may stay loose with a poor value model.
   - (v) +3 to +4.

3. **[Evidence] A practical host with a designed hidden variable.**
   - (i) Use ALNS or iterated greedy on instance mixtures where the best operator differs by a hidden type that cheap features do not reveal. Compute the diagnostic first, then run the learners.
   - (ii) The scheduling and routing hosts currently have almost no headroom ("beaten in 2" of 69 cells), so they cannot test the thesis.
   - (iii) 8–12 days.
   - (iv) Cheap features may reveal the type.
   - (v) +4.

4. **[Formal] A lower bound for the static layer.**
   - (i) *Candidate:* "If two values of q in the prior have distinct myopic thresholds, then for T=cn² there is a constant C>0 with O−S ≥ C·n^(-1/2)/polylog(n) points." The route is a two-point testing argument on the time at which (t,i) can distinguish q.
   - (ii) It makes the proposition a rate theorem.
   - (iii) 7–15 days.
   - (iv) The rate may be wrong; the reported slopes (−0.37 to −0.53) are for an upper bound. A bound on B−S is harder and more relevant.
   - (v) +3.

5. **[Formal] A theorem for drift.**
   - (i) *Candidate:* "If q switches at rate λ/T with λ fixed and the thresholds differ on a set of levels visited for a constant fraction of the run, then liminf(B−S)>0 as n→∞, while an adaptive policy attains O−B→0." The level aggregates past values of q, whereas recent outcomes identify the current one.
   - (ii) It would give a dichotomy (static vanishes, drifting persists) instead of a trend over two sizes.
   - (iii) 7–12 days.
   - (iv) Constants may be awkward.
   - (v) +4.

6. **[Formal] Define implicit identification.**
   - (i) *Candidate:* "The identification share of a policy class is V(π(t,i))−V(π(i)), and it is zero whenever the prior on q is degenerate." The first proposition gives the second half.
   - (ii) It gives proposal 1 a formal basis.
   - (iii) 1–2 days.
   - (iv) Low risk.
   - (v) +1 to +2.

7. **[Method] A horizon-corrected KG.**
   - (i) Replace the factor "remaining budget" with the remaining number of steps at which the decision would actually change, computed on the fitted model. Test at n=400 and beyond.
   - (ii) It targets the reported failure ("testing RLS2 too long").
   - (iii) 3–5 days.
   - (iv) It may help only at q=1.
   - (v) +2.

8. **[Method] A calibrated diagnostic.**
   - (i) Correct the 0.29-point overestimate by a parametric bootstrap and return an interval with a "build / do not build a learner" decision. Compare it with trivial predictors (s, c, n).
   - (ii) It converts a ranking into a tool.
   - (iii) 3–4 days.
   - (iv) Trivial predictors may do equally well.
   - (v) +2.

9. **[Evidence] More operators and hidden dimensions.**
   - (i) Use k∈{1,2,3,4} with a two-dimensional hidden quality. Use a planner with bounds where exact dynamic programming is infeasible.
   - (ii) The present lab has a single informative arm ("Only RLS2 carries information about q").
   - (iii) 6–10 days.
   - (iv) Exactness is lost.
   - (v) +2 to +3.

10. **[Evidence] Label-blind comparators at D=20.**
    - (i) Compare the 27 learners with a pooled strategy and a pooled schedule.
    - (ii) It removes the asymmetry.
    - (iii) 1–2 days from existing runs.
    - (iv) Some learners may then look better.
    - (v) +1 to +2.

*What would have to go to make room:* the scheduling and routing sentences, the mechanisms section, Fig. 2, most of the hidden-label experiment, the prediction tallies and the homogeneous-quality paragraph.

*The paper I would love to read.* Re-centre on one question: when does information revealed during the run have value that a policy of time and progress cannot obtain? Open with the five-rung decomposition, including π(i). Prove the dichotomy: static hidden quality is read off progress and the layer vanishes; drifting quality is not, and the layer persists. Give the calibrated diagnostic as the practical tool. Validate it on one host with headroom and one without, with predictions made beforehand. The headline would be: "Progress over time already identifies a static hidden quality; online learners earn their keep only when the quality changes or the run is short, and this can be estimated before building one."

**F. ANSWERS TO THE AUTHORS' QUESTIONS**

**Q1.** Mostly good practice, well assembled. The delta over switching potential and DAC is the offline state-feedback rung with action-space parity. The delta over value of information is applying it to operator control, with exact sizes. That is CEC-relevant but modest unless the rungs are cleanly interpreted.

**Q2.** It is a meaningful extension of the LeadingOnes DAC benchmark, though still a toy: two operators, one scalar, one informative arm. The decomposition is numerically credible but does not support "state feedback, not learning", because (t,i) identifies q implicitly. Add π(i).

**Q3.** Sound as a bound over two-segment policies, but weakly informative: the D=10 zeros are floor effects and the positive values match the noise null. The D=20 result is a genuine finding about these learners and credits. It is not yet one about online learning, because the comparators know the function and the offline rules were fitted on five instances.

**Q4.** Only slightly beyond per-run algorithm selection. The useful addition is the accounting of probe cost. The main threats are that BBOB instances are near-copies of known functions, that three functions carry the potential, that efficiency is measured against a handicapped baseline, and that losses reach 5.6 decades on unseen functions.

**Q5.** Partly.
- That online learning adds the value of in-run information is true by construction, as the abstract says.
- The zero condition is stated too strongly in your question. The corollary proves "if and only if" for O=S, not for B=S, and notes that B=S<O can occur.
- Vanishing under static q and the KG advantage are expected from bandit and Bayesian-control theory; their sizes here are new.
- Growth under drift is interesting but rests on n=100→400 and has no proof.
- The diagnostic is a genuine, if local, finding.

**Q6.** The single best addition is the static/drift dichotomy as a theorem, paired with a practical host where the diagnostic predicts a positive layer and a learner realises it. Drop the claim that state feedback "does not learn". Soften "temporal, not in-run information" and the breadth of the negative claims about DE learners. A journal version should also contain the full DP and gradient-ascent certification, complete proofs, per-function DE tables, and the scheduling and routing hosts with instance classes built to have headroom.

*Sources consulted by web search (search results only, not full papers):*
- [To Switch or not to Switch (arXiv 2302.09075)](https://arxiv.org/abs/2302.09075v1)
- [Information Relaxations and Duality in Stochastic Dynamic Programs](https://pubsonline.informs.org/doi/10.1287/opre.1090.0796)
- [Enhancing Parameter Control Policies with State Information (arXiv 2507.08368)](https://arxiv.org/pdf/2507.08368)
- [Theory-inspired Parameter Control Benchmarks for DAC (arXiv 2202.03259)](https://arxiv.org/abs/2202.03259)

My search found no earlier Bayes-adaptive treatment of a hidden type in LeadingOnes control, but it was brief and is not proof of absence.

**G.**

`SCORES: content_novelty=57; overall=50; relevance=5; originality=3; soundness=3; evaluation=3; significance=3; clarity=2; ceiling=69; recommendation=weak reject; confidence=4`
