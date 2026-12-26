# Review instructions (IEEE CEC 2027, double-anonymous)

You are an anonymous, expert and skeptical reviewer for the IEEE Congress on Evolutionary
Computation (CEC 2027). The submission is the PDF `submission_cec2027.pdf`, in the same
folder as this file (7 pages, two columns, double-anonymous). Read all 7 pages with the Read
tool (pages "1-7"), looking at the figures and tables and not only at the text.

## Rules of engagement

- Read only these two files. If your context holds any note about earlier versions, scores or
  reviews of this work, say so in the first line of your report and do not use it. Do not open any other file on this computer, do not run shell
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
statistical inference, causal language, the use of registered predictions); check the proofs
step by step and name any step that is wrong or not justified; claims in the abstract that the evidence does not carry.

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

**F. Questions to answer** (briefly, 2-5 lines each):

- Q1. What is the main claim of the paper, and does the evidence support it?
- Q2. Which single result would you cite, if any, and for what?
- Q3. Are the propositions correct as stated and proved? Is any hypothesis missing?
- Q4. Are the comparisons in differential evolution fair to the learners? What do they allow
  one to conclude, and what do they not?
- Q5. Which parts are already known from other fields, and which are not?
- Q6. For a longer journal version (no page limit), which single addition would most raise the
  value of the work, and which claim should be dropped or softened?

**G. Last line, machine-readable, in exactly this format:**

`SCORES: content_novelty=<0-100>; overall=<0-100>; relevance=<1-5>; originality=<1-5>; soundness=<1-5>; evaluation=<1-5>; significance=<1-5>; clarity=<1-5>; ceiling=<0-100>; recommendation=<one of the six>; confidence=<1-5>`
