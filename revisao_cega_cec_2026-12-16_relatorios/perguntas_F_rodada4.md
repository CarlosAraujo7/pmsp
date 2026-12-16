**F. Questions the authors ask you to answer** (briefly, 2-5 lines each):

- Q1. Is the audit (an "information ladder" of policies that share the learner's action space:
  validated time schedule, offline state-feedback policy, Bayes-optimal policy, oracle; plus
  the estimands "potential" and "efficiency") a contribution of CEC-grade novelty, or mostly
  known good practice? What exactly is the delta over the literature on switching potential,
  per-run algorithm selection, dynamic algorithm configuration and value of information?
- Q2. Is the hidden-quality laboratory (a hyper-heuristic over two local-search operators on
  LeadingOnes with a per-run hidden quality; exact schedule, exact state-feedback policy,
  exact Bayes-optimal policy, exact oracle) a meaningful extension of known control benchmarks
  or a toy? Does the decomposition (state, in-run history, hidden variable) support the claim
  that what structure-aware learners gain over a schedule is mostly state feedback that an
  offline policy also delivers?
- Q3. The potential in practical hosts: is the two-sided bound for DE strategy selection (all
  25 two-segment policies on the same run with common random numbers; hindsight upper bound,
  cross-fitted lower bound) sound and informative? Is the paper honest about the lower-bound
  potential of the other hosts (it reports that this bound does not predict where learners
  gain)?
- Q4. The differential-evolution experiment with a hidden function label (probe, class model,
  commit; a confirmation on fresh instances; a leave-one-function-out check). Is it
  informative beyond known per-run algorithm selection? Which threats matter most?
- Q5. Does the thesis follow from the evidence: "what online learning can add beyond the best
  offline competitor with the same actions is the value of the information the run reveals;
  in the laboratory that value is small, exact and unrealised by the learners tested; offline
  state feedback, even when fitted only on tuning data, reaches what structure-aware learners
  reach, whereas an online learner with tables learned from the same data loses most of it"?
- Q6. For a longer journal version (no page limit), which single addition would most raise
  the value of the work, and which part of the current thesis would you drop or soften?

