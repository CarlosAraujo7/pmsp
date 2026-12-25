# Review instructions (IEEE CEC 2027, double-anonymous)

You are an anonymous, expert and skeptical reviewer for the IEEE Congress on Evolutionary
Computation (CEC 2027). The submission is the PDF `submission_cec2027.pdf`, in the same
folder as this file (8 pages, two columns, double-anonymous). Read all 8 pages with the Read
tool (pages "1-8"), looking at the figures and tables and not only at the text.

## Rules of engagement

- Read only these two files. Do not open any other file on this computer, do not run shell
  commands to explore the machine, and do not search for the paper, its authors or its code
  (this is a double-anonymous review: finding the authors would be a violation).
- You MAY use web search and arXiv search to check prior art for specific techniques, claims,
  standard methods or known results ("has this been shown before?"). Cite only works that you
  actually found or are certain exist, and mark any doubtful citation with "(unverified)".
- Stay in role: write as a reviewer, not as the authors' assistant. Do not be polite at the
  expense of accuracy, and do not inflate the score.

## Two scores

Give TWO separate scores, both from 0 to 100, with the same anchors: 40 = reject (little that
is new, or unsound); 50 = weak reject; 58 = borderline; 65 = weak accept (roughly the CEC
acceptance threshold); 75 = accept (solid, clear contribution); 85 = strong accept (one of the
best papers of the conference); 95 = landmark. Be calibrated and skeptical.

1. **Content-and-novelty score.** Ignore completely the quality of the writing, the
   organisation, readability, density of numbers, notation hygiene, typography, figure
   legibility, the effect of the page limit on the exposition, and typos. If something is hard
   to follow, work to understand it anyway and judge the substance. Judge instead:
   (a) what is new: concepts, methods, formal statements, empirical findings, relative to prior
   art; (b) whether the claims are true and supported by the evidence: validity of the
   experimental design, of the estimators and of the statistical inference, confounds,
   circularity, claims that exceed the evidence; (c) how general and significant the findings
   are for the evolutionary-computation community and for metaheuristics research at large.
   Score it as if the writing were perfect and nothing else changed.
2. **Overall score as a normal CEC program-committee reviewer.** The same anchors, but now
   including clarity, organisation, density and legibility of figures and tables, as a real
   reviewer would weigh them for a conference paper with an 8-page limit.

Also give 1-5 scores (1 = poor, 3 = acceptable, 5 = excellent) for: relevance to CEC,
originality/novelty, technical soundness, experimental evaluation (design and strength of
evidence), significance/impact, and clarity of presentation (this last one only).

Also give a **ceiling score** (content and novelty): the score you would give if the authors
carried out your top recommended improvements (Section E) well.

## Report format (English; aim for 1,800-2,600 words; be specific and quote the paper's own numbers or claims when you criticise them)

**A. Claimed contributions** in your own words (at most 6 lines). This checks that the content
is understandable.

**B. Novelty audit.** For each claimed contribution (C1, C2, ...): what is already known (cite
prior work: author, year, venue), what is new here, a novelty rating 1-5, and your verdict on
whether the contribution stands on its own.

**C. Soundness audit.** The strongest parts of the evidence; the most serious threats to
validity or logical gaps (design, estimators, baselines, ceiling effects, generality,
statistical inference, causal language, the hidden-information experiments and the way the
paper's "predictions" are used); claims in the abstract that the evidence does not carry.

**D. Score block and recommendation.** The numbers above and a recommendation (strong accept /
accept / weak accept / borderline / weak reject / reject), plus "the three things that would
move my score up by 10 points".

**E. HOW TO IMPROVE THE CONTENT.** This is the part the authors value most. Propose concrete
additions, ranked by expected gain in your score per unit of effort. For each proposal: (i)
what to do; (ii) why it matters to a reviewer; (iii) effort (days) and feasibility; (iv) the
risk that it fails or undercuts the thesis; (v) the points it would add. Give at least:

- 3 proposals of a new METHOD (an algorithmic or analytic contribution: for example an
  estimator, a diagnostic, a decomposition, a learner, a test);
- 3 proposals of new FORMAL content (definitions, propositions, identification results,
  bounds, axioms, or a model in which the phenomenon can be proved or simulated); state a
  candidate definition or theorem in one or two sentences, so that the authors can start
  working on it;
- 3 proposals of new EVIDENCE (host problems, algorithms, regimes, benchmarks, controls,
  replications).

Then, in one paragraph, describe the best version of this paper that you would love to read:
what to re-centre, what to cut, what the headline claim should be.

Feasibility envelope for the proposals: the authors can run new computational experiments on
one workstation (numba-compiled Python implementations of iterated greedy, local search, ALNS,
differential evolution and several learners) over a few weeks, can add formal analysis, and
want a single paper (no splitting into two papers). Proposals must be additions to what is
shown (new experiments, analyses, formal content); the existing experiments stay as they are.
Do not let the 8-page limit constrain your proposals: say what you would add and, separately,
what would have to go to make room. The authors also plan a longer journal version with no
page limit (a special issue of a metaheuristics journal): say what you would put in it.

**F. Questions the authors ask you to answer** (briefly, 2-5 lines each):

- Q1. Is the audit (an "information ladder" of policies that share the learner's action space:
  validated time schedule, offline state-feedback policy, Bayes-optimal policy, oracle; plus
  the estimands "potential" and "efficiency") a contribution of CEC-grade novelty, or mostly
  known good practice? What exactly is the delta over the literature on switching potential,
  per-run algorithm selection, dynamic algorithm configuration and value of information?
- Q2. Is the hidden-quality laboratory (a hyper-heuristic over two local-search operators on
  LeadingOnes with a per-run hidden quality; exact schedule, exact state-feedback policy,
  exact Bayes-optimal policy, exact oracle; a sweep over the spread of the hidden quality) a
  meaningful extension of known control benchmarks or a toy? Does the decomposition (state,
  in-run history, hidden variable) support the paper's claims about what learners gain?
- Q3. The potential in practical hosts: is the two-sided bound for DE strategy selection sound
  and informative (all segment policies on the same run with common random numbers; hindsight
  upper bound, noise-only null, cross-fitted lower bound)? At D=10 it is nil; at D=20 with a
  tight budget a validated three-segment schedule gains, none of the online learners tested reaches it, and offline rules that use the
  observed run add nothing to it. Is this a genuine finding about online learning or about the
  particular learners, credits and models?
- Q4. The differential-evolution experiment with a hidden function label (probe, class model,
  commit; a confirmation on fresh instances; a leave-one-function-out check). Is it
  informative beyond known per-run algorithm selection? Which threats matter most?
- Q5. Does the thesis follow from the evidence: "what online learning can add beyond the best
  offline competitor with the same actions is the value of the information the run reveals;
  most of what structure-aware learners gain over a schedule is state feedback that an offline
  policy also delivers; the value that only in-run learning adds is zero exactly when one
  state-feedback policy is optimal for every hidden value, vanishes as the run grows when the
  hidden quality orders the progress of the run (a proposition with an exact bound), but
  persists and grows when the hidden quality drifts within the run, and it is captured mostly
  by a knowledge-gradient learner that values information by the remaining budget (and models
  the drift); a pre-run diagnostic from tuning runs ranks where it is"? Are these genuine
  findings or expected consequences of known theory (bandits, Bayesian adaptive control,
  restless/non-stationary bandits)?
- Q6. For a longer journal version (no page limit), which single addition would most raise
  the value of the work, and which part of the current thesis would you drop or soften?

**G. Last line, machine-readable, in exactly this format:**

`SCORES: content_novelty=<0-100>; overall=<0-100>; relevance=<1-5>; originality=<1-5>; soundness=<1-5>; evaluation=<1-5>; significance=<1-5>; clarity=<1-5>; ceiling=<0-100>; recommendation=<one of the six>; confidence=<1-5>`
