**Referee report: "Potential and Structure in Online Operator Learning: A Budget-Fair Audit with an Exactly Solvable Laboratory" (IEEE CEC 2027)**
Reviewer lens: scheduling and OR (iterated greedy, ALNS, host and benchmark design, headroom, relevance to practitioners). I read pages 1-8, including the figures and tables. I did no web searches. The prior art below is cited from memory. Items marked "(unverified)" are ones I could not confirm in detail.

---

**A. Claimed contributions**

C1. A budget-fair audit. Any learner is compared with a ladder of offline competitors that use the *same action space*: a validated single action, a mixture, a one-switch schedule, or a static distribution. All are tuned on separate runs and run at equal CPU budget. Two estimands go with it: *potential* Φ = I − C, and *efficiency* (L − C)/Φ.
C2. An exactly solvable laboratory: an RLS1/RLS2 hyper-heuristic on LeadingOnes with a hidden quality q per run. Generic learners capture at most 0.64 of the headroom and stay below the schedule. Bayes and Thompson learners that know the process beat the schedule by 0.7 to 3.3 points. A proposition proves that the myopic policy is optimal when q is known.
C3. A potential audit over six practical hosts (DE strategies and parameters, P||Cmax IG, and others): potential is "nil" in 73 of 90 cells, and SHADE is at parity with a validated static distribution.
C4. Probe-then-commit in DE with a hidden BBOB function label: an LDA over probe features plus commit. Efficiency is 0.99 on known functions, +0.59 decades over the class-agnostic strategy on fresh instances, and the learner is unsafe for unseen functions.

---

**B. Novelty audit**

**C1 (audit ladder, potential, efficiency).**
- What is known:
  - Tuned static baselines are a standard demand. Karafotias, Hoogendoorn and Eiben (2015, IEEE TEVC) and Aleti and Moser (2016, ACM CSUR) make it, and both are cited.
  - Offline-versus-online comparisons exist: Francesca et al. (2011, EvoCOP), Yuan et al. (2014, LION), Turkeš, Sörensen and Hvattum (2021, EJOR). Turkeš et al. is a meta-analysis that already found ALNS adaptiveness contributes little.
  - Algorithm selection measures the share of the virtual-best-solver gap that is closed: Rice (1976); Bischl et al. (2016, AIJ), ASlib; Kerschke, Hoos, Neumann and Trautmann (2019, ECJ) (unverified detail).
  - DAC benchmarks have known optimal policies: Biedenkapp et al. (2022, GECCO).
  - The switching potential between algorithms has been measured: Vermetten et al. (2019, GECCO; 2020, GECCO).
- What is new: three things packaged together. (i) The explicit rule that the competitor must share the learner's action space. (ii) The schedule and mixture rungs. (iii) Reporting potential before the learner is built, with efficiency normalised by it. "Efficiency" is essentially "fraction of the VBS–SBS gap closed" (ASlib), with the SBS replaced by the best rung of the ladder.
- Novelty: 2.5/5. It is good practice made explicit and operational. It is useful, but the conceptual delta is small.

**C2 (hidden-quality LeadingOnes laboratory, myopic proposition).**
- What is known:
  - Exact or near-exact analyses of RLS-type control on LeadingOnes: Lissovoi, Oliveto and Warwicker (2020, ECJ); Doerr, Lissovoi, Oliveto and Warwicker (2018, GECCO); Biedenkapp et al. (2022, GECCO).
  - A fitness-dependent optimal policy for RLS_k on LeadingOnes is known in the literature. Results by Doerr and colleagues use exactly this forward-distribution property (unverified exact reference).
- What is new: (i) the hidden per-run quality, which turns the problem into a POMDP with a Bayes ceiling; (ii) exact headroom decomposition; (iii) the demonstration that generic bandit-type learners stay below the offline schedule.
- The proposition: the coupling argument is neat and appears correct. With a known level-dependent success probability and i.i.d. jumps, a greedy policy maximising the number of improvements is close to folklore.
- The headline "only a learner that models the process beats the schedule" is close to tautological. The Bayes and Thompson learners are given the true transition model and a prior over q. A Bayes-adaptive policy in a correctly specified POMDP should beat any open-loop schedule whenever the value of information is positive. The authors concede this in limitation (i).
- Novelty: 3/5. It is a meaningful extension of the theory-inspired DAC benchmarks, but the substantive finding is mostly "value of information is positive and bandits ignore state".

**C3 (potential audit across practical hosts).**
- What is known: little gain from adaptivity in ALNS (Turkeš et al., 2021), and parity of classical selection mechanisms with random selection (Alanazi and Lehre, 2014, CEC).
- What is new: a quantitative count (73/90) together with the SHADE versus validated-distribution parity. The SHADE result is the most interesting single empirical finding to me.
- Novelty: 2.5/5. In addition, the estimator problems discussed in C weaken it.

**C4 (hidden-label probe-then-commit in DE).**
- What is known:
  - Per-run algorithm selection from trajectory features: Kostovska et al. (2022, PPSN), cited.
  - Trajectory or exploratory-landscape-analysis-based recognition of BBOB functions is well known, with high accuracy across instances of the same function: Mersmann et al. (2011, GECCO), ELA; Kerschke and Trautmann (2019, ECJ) (unverified detail); Jankovic and Doerr, trajectory-based ELA (2021, unverified).
- The authors themselves call it "per-run algorithm selection … in its simplest form".
- Recognising a BBOB function from 200 DE generations on another instance of the *same* function is not a hard problem. Efficiency 0.99 is therefore expected.
- Novelty: 2/5. Its role is as a measuring instrument for the label potential, and that is legitimate. It is not a contribution in itself.

---

**C. Soundness audit**

**Strongest parts**
- Exact values in the laboratory. The authors check simulated means against exact forward distributions in all ten registered cells. This is a real methodological asset.
- Paired designs (shared q and initial level), paired 90% intervals, and equivalence margins with Holm correction.
- Pricing the tuning cost, and the action-space parity control for SHADE: the same sampler with centres tuned per function. This is exactly the right control. It cleanly shows that SHADE's apparent edge (+0.14 over the validated pair) is action-space richness, not adaptation (+0.016, interval [−0.14, +0.17]).
- The negative-control cell (c = 0.6: potential 0.3, gain −0.03 ± 0.04).
- Honest limitations, including 96 of 152 predictions held.

**Most serious threats**

1. **Ceiling effects and host design in scheduling (my main concern).**
   - The P||Cmax hosts use p_j ~ U[1,100] on identical machines, plus families B, C and E. These are notoriously easy: an IG with greedy reconstruction reaches or nearly reaches the trivial lower bound max(Σp/m, p_max) on most instances.
   - The margin is ±0.05 (percent of makespan relative to random). If the IG is within 0.1% of the lower bound, there is *nothing for any method* to gain, offline or online. "No potential" is then a property of the instance generator, not of online learning in scheduling.
   - The paper never reports the gap to the lower bound or to the optimum in the scheduling cells. Only on R||Cmax ("with real headroom") is there any headroom, and that is one host.
   - The practitioner claim "in the practical hosts tested it is mostly absent" therefore needs absolute headroom per cell: random choice versus a lower bound or best-known value.
   - Without that, 42 of the 90 "practical" cells (Table II) may be measuring saturation.
   - The same question applies to the CVRP ALNS: X instances with n ≤ 200 and eight synthetic classes. What is the gap to the best-known solution (BKS)?

2. **The potential estimator is a lower bound but is used to assert absence.**
   - In practical hosts, Φ is estimated from heterogeneity (a cross-fitted best action per instance), dynamics (best schedule versus best single action) and validation error.
   - That is a lower bound on what an informed policy could gain. It considers only open-loop, per-instance information, not state-feedback policies within a run.
   - "Nil potential in 73 of 90 cells" is thus "the lower bound is below the margin". That does not establish absence, as the authors admit in limitation (ii) ("does not bound the gain of a learner").
   - The abstract nevertheless says "nothing to gain beyond the offline competitor". That claim exceeds the evidence.
   - In DE, the potential "does not bound the gain" (rank correlation 0.40 with SHADE's gain). This is direct evidence that the lower-bound proxy misses closed-loop potential.

3. **Partial circularity in the predictive claim.**
   - Potential and the competitor are both built from the same ladder, on the same tuning runs, as the gain.
   - That "learners are beyond the margin in 18 of the 19 cells with potential and none of the 29 without" is partly mechanical. If the ladder cannot exploit some per-instance or label information, a learner that exploits exactly that information gains, and the probe-then-commit learner is designed for exactly that.
   - The rank correlations (0.82, 0.78) are between estimands sharing the same denominators and margins.
   - A non-circular test would predict the gain of a learner *not designed around* the identified source of potential.

4. **Laboratory conclusions depend on the oracle-informed learners.**
   - The comparison generic-versus-structured confounds structure with *privileged knowledge*: the exact success probabilities at q = 1 and the prior support.
   - The wrong-prior experiment is welcome. Thompson keeps +0.9 to +2.3, while Bayes falls to −0.27. But it misspecifies only the prior, not the process.
   - A fair test of "structure" would give the structured learner a model *learned* from tuning runs, as in DE. That would close the gap between C2 and C4.

5. **DE label experiment.**
   - The unit is the function (24 units), and potential is concentrated: Bent Cigar and the two Rosenbrock functions carry 86% of it on 6-15 and 32% on fresh instances. That one registered prediction failed.
   - "Fresh instances" of a BBOB function differ only by shift, rotation and scaling, so the generalisation shown is very narrow. LOFO shows losses up to 5.6 decades, and the authors correctly flag the learner as unsafe.
   - "Exploration does not pay in DE" is shown for one specific probe design (random strategies versus the pooled strategy). It is not a general statement.
   - Comparisons on 16-25 use different seeds and K = 100 versus 200 on 6-15. The 6-15 numbers for the pooled probe are post hoc.

6. **Statistical and registration issues.**
   - Registration is an internal log with md5 hashes, not a public registry. Batteries were sequential, and 96 of 152 predictions held (63%).
   - The reader cannot tell which analyses in the abstract are registered and which are post hoc. For example, the 73/90 audit is "a descriptive reanalysis".
   - The best generic learner is selected on test runs, which favours the generic side. That is conservative for the paper's thesis, which is fine.

7. **Generality of the IG/ALNS story.**
   - The IG accepts only non-worsening candidates, giving a median of 0.58 positive rewards per action per run. A credit signal that sparse means *no* reward-driven learner can work. That is a property of how the reward was defined, not of online learning in scheduling.
   - A reward that uses relative deterioration, acceptance under simulated annealing, or new-best events (as in Ropke and Pisinger's ALNS scoring, 2006, Transportation Science) would test this properly. Practitioners do not use truncated-improvement credit with strict acceptance.

**Claims in the abstract that the evidence does not carry**
- "In 73 of 90 cells … there is nothing to gain beyond the offline competitor." The evidence shows a lower bound below the margin, on possibly saturated hosts.
- "The potential … can be measured before the learner is built" (thesis). This is supported only for the specific kinds of potential the ladder can see.
- "Exploration does not pay in DE" (Discussion). This holds for one probe design.

---

**D. Score block and recommendation**

| Item | Score |
|---|---|
| Content and novelty | 55 |
| Overall | 51 |
| Relevance | 4 |
| Originality | 3 |
| Soundness | 3 |
| Experimental evaluation | 3 |
| Significance | 3 |
| Clarity | 2 |
| Ceiling | 67 |

Clarity is low because the paper is extremely dense: three research questions, six hosts, two control problems and a proposition in 8 pages. Many numbers are given without their absolute context.

Recommendation: weak reject.

Three things that would move my score up by 10 points:
1. Absolute headroom per practical cell, with harder scheduling and VRP instances where the IG/ALNS is far from the bound. Show whether "no potential" survives real headroom.
2. An upper bound or a closed-loop estimate of potential in at least one practical host, so that "absent" becomes a two-sided statement.
3. In the laboratory, a structured learner whose model is *learned* from tuning runs, not given. This would show that "structure" and not "oracle knowledge" is the active ingredient, and it would unify C2 and C4.

---

**E. How to improve the content**

Proposals are ranked within each group by expected gain per unit of effort.

**Method proposals**

M1. **Two-sided potential estimator.**
- (i) Add an upper-bound estimate: a hindsight-optimal per-run policy. For IG/DE, use the best sequence found by a rollout or beam search over actions with common random numbers on the same seed. This gives Φ_upper alongside the current Φ_lower.
- (ii) It turns "absent" from an argument from a lower bound into a bracketed estimate. It is the single biggest soundness fix.
- (iii) 5-8 days with CRN replay in numba.
- (iv) Risk: Φ_upper may be large in scheduling (hindsight overfits noise). If so, the thesis has to be softened to "unrealisable", which is still a publishable finding.
- (v) +5.

M2. **Credit-signal diagnostic.**
- (i) Define a per-cell credit informativeness statistic: the mutual information, or the rank correlation, between the per-action reward and the action's validated contribution to the final objective, estimated on tuning runs. Then show that it predicts learner failure independently of Φ.
- (ii) It separates "no potential" from "potential, but no usable signal". The paper currently mixes the two (Section IV.D, "Misalignment", "Depletion").
- (iii) 3-4 days.
- (iv) Low risk.
- (v) +3.

M3. **Learned-structure Bayes learner in the laboratory.**
- (i) Fit the level-dependent success model and a q-mixture by EM on tuning runs, then run Bayes and Thompson with the fitted model.
- (ii) It removes the oracle-knowledge confound and makes the laboratory and the DE results the same story: structure learned offline, state inferred online.
- (iii) 3 days.
- (iv) Risk: with misfit, the gain over the schedule may shrink to about 0. That is informative either way.
- (v) +4.

M4. **A pre-learner test.** Turn potential into a formal decision rule. A one-sided bootstrap test of H0: Φ ≤ margin from k pilot instances, with the power curve versus k reported, tells practitioners how many tuning instances suffice. +2.

**Formal proposals**

F1. **Decomposition theorem.**
- Candidate statement: for any learner L and offline ladder C, I − C = Φ_het + Φ_dyn + Φ_hid. Here Φ_het is the per-instance gain of an open-loop policy, Φ_dyn the gain of a state-dependent policy given the instance, and Φ_hid the value of information of the hidden per-run variable. Each term is identifiable under stated conditions: Φ_het from cross-fitted tuning, Φ_dyn from known-q oracles, Φ_hid as an EVPI.
- Show which terms the current estimator captures (Φ_het plus part of Φ_dyn), so that the lower-bound gap is characterised exactly.
- +4.

F2. **Bound on generic learners in the hidden-q model.**
- Candidate statement: any learner that is history-independent of the level (for example, a stationary bandit over operator rewards) achieves at most the gain of the best stationary mixture plus O(√(K/T)), while the Bayes policy achieves EVPI minus the cost of learning q.
- This would make "generic learners stay below the schedule" a theorem rather than an observation.
- +4.

F3. **Ceiling or saturation proposition for scheduling hosts.**
- Candidate statement: if random choice already reaches gap g to the lower bound, then Φ ≤ g, and the margin implies a no-potential verdict whenever g < margin.
- Then report g per cell. This formalises the ceiling concern and lets readers separate saturation from genuine absence.
- +3.

F4. **Value of a probe.** In the hidden-label model, give the expected cost of a K-step probe versus the posterior error. The optimal K* trades classification error against probe regret, and the result "a free probe (pooled strategy) dominates" becomes a corollary when probe actions coincide with the best class-agnostic action. +2.

**Evidence proposals**

E1. **Hard scheduling and routing instances.**
- Use instances with real headroom: Taillard flowshop 50×20 and 100×20, VRF large instances, R||Cmax with correlated times, or CVRP X with n ≥ 300 against the BKS. Use the same protocol and report the gap to the bound.
- (ii) This directly addresses the ceiling concern and the practitioner relevance.
- (iii) 6-10 days.
- (iv) Risk: potential may appear, which would change the thesis to "potential is instance-hardness-dependent". That is a better paper.
- (v) +5.

E2. **ALNS with standard scoring.** Use the Ropke–Pisinger score (σ1/σ2/σ3, segment-based weights) with simulated-annealing acceptance, since practitioners use this configuration, and a richer operator set (5-8 destroy/repair pairs). Currently 0 of 40 library selectors gain, but the host may be configured unfavourably. 4-5 days, +3.

E3. **DE label experiment beyond BBOB transformations.**
- Unseen functions from another suite (CEC 2017/2022 or MA-BBOB affine combinations), and a stratified analysis without the three potential-carrying functions, reported in the main table.
- The current 86% concentration makes C4 rest on three functions.
- 4 days, +3.

E4. **Replication of a published learner claim.** Re-run one or two published Q-learning-in-IG results (for example, the flowshop setting of Karimi-Mamaghan et al., 2023, EJOR) under the audit and show which part of the reported gain survives. This is the most persuasive evidence for practitioners. 5 days, +3.

**What to cut to make room in the 8 pages:** the R||Cmax lock-in mechanics (IV.D "Lock-in"), the parameter-control sub-ladder detail (keep only the SHADE parity line), and most of the DE strategy-selection numbers in IV.B.

**Journal version:** all of the above, the full decomposition (F1), full per-cell tables with absolute gaps, the public preregistration of the confirmation batteries, and a practitioner checklist with a worked IG and ALNS example.

**The paper I would love to read.** Re-centre on one claim: "Before building an online learner, measure how much there is to learn and of what kind. Most reported gains vanish against a same-action-space offline competitor, and the remaining potential is value of information about a hidden per-run variable, which only a learner with an (offline-learned) model of that variable can realise." Make the decomposition (heterogeneity / dynamics / hidden information) the formal core. The laboratory gives exact values for each term. DE (hidden label) and one hard scheduling host with real headroom are the two practical demonstrations, with a learned-structure learner in both. Cut the broad 6-host census, or demote it to a supplementary table with absolute gaps. Drop "potential is mostly absent in practice" as a headline and replace it with "absent where the host is saturated or the credit is sparse, as diagnosed by statistics X and Y".

---

**F. Answers to the authors' questions**

**Q1 (audit novelty).** It is mostly good practice made explicit. The delta over ASlib-style VBS/SBS closure, Vermetten et al.'s switching potential and Karafotias et al.'s tuned baselines is twofold: (a) the rule that the competitor shares the action space, including schedule and distribution rungs, and (b) estimating Φ before building the learner. That is a useful methodological consolidation. It is not CEC-grade novelty alone; it becomes stronger if Φ is bracketed (M1) and decomposed (F1).

**Q2 (laboratory).** It is a meaningful, if small, extension of the theory-inspired DAC benchmarks, because exact values and a Bayes ceiling are valuable. But "only a learner that models the process beats the schedule" largely follows by construction: those learners are given the process and a prior. The non-trivial part is that generic learners fail *despite* 2.8-4.5 points of potential. Test structure learned from data (M3).

**Q3 (potential audit).** The estimator is a sound lower bound, but it is used as if two-sided. Margins differ by host, and absolute headroom (gap to bound) is missing, so saturated hosts count as "no potential". The predictive correlation is partly circular: the same ladder and tuning runs define both quantities. It is informative descriptively, and weak as evidence for the thesis.

**Q4 (DE hidden label).** Beyond per-run algorithm selection, it adds the potential and efficiency accounting and the free-probe observation. Efficiency near 1 for known functions follows, but is expected for BBOB instance transformations. "Exploration does not pay" holds for this probe design only. "Unsafe on unseen functions" follows clearly. The threats that matter most are concentration in three functions and the function as unit (n = 24); the known family is secondary, and the seed differences matter least.

**Q5 (thesis).** The first and second parts are supported in the laboratory and in DE-label. "Mostly absent in practice" is not established: the estimator is a lower bound, the hosts may be saturated, and the credit design is unfavourable. The predictive claim holds for the potential the ladder can see, and is partly circular.

**Q6 (journal).** The single most valuable addition is hard instances with measured headroom plus a two-sided potential estimate (E1 + M1). Soften or drop "in the practical hosts tested it is mostly absent" and the census framing; replace it with a diagnosis of *why* (saturation, credit sparsity, label concentration).

---

SCORES: content_novelty=55; overall=51; relevance=4; originality=3; soundness=3; evaluation=3; significance=3; clarity=2; ceiling=67; recommendation=weak reject; confidence=4
