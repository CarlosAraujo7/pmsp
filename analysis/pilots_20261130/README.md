# Pilots of 30/11/2026 (exploratory, NOT pre-registered)

Scripts behind the numbers of `vertentes_para_romper_o_teto_2026-11-30.md`. They are scratch analyses written to decide which directions deserve a registered battery; none of them is cited as a result in the paper. Run from the repository root (they use absolute paths of the author's machine for `results/`; adjust `R`/`ROOT` if needed).

| script | question | key output |
|---|---|---|
| `pilot_bayes.py` | does a learner that knows the structure (the chain and the prior of the hidden quality, not the quality itself) beat the validated schedule in the hidden-quality laboratory? | Bayes/Thompson capture 0.78-0.92 of the informed headroom against 0.70 of the schedule |
| `pilot_check.py` | is the pilot simulator right? | random 79.890 (exact 79.890), informed oracle 90.81 +- 0.05 (exact 90.73) with 60,000 runs |
| `pilot_recognizer.py` | can the class of a BBOB function be recognised from 100 random points (the cost of the initial population) well enough to apply its validated strategy? | no: 59% accuracy, gain +0.44..+0.49 against +0.67 of the pooled strategy |
| `pilot_potential_de.py` | is there instance-level potential (cross-fitted best strategy per instance beyond the validated strategy per function)? | mean -0.04 decade (test data of Entry 289) |
| `pilot_potential_pc.py` | same for the 12 (F, CR) pairs and, for comparison, the 5 strategies, with tuning data | -0.02 and -0.17 decade |
| `pilot_dyn_pc.py` | dynamic headroom (best schedule minus best single pair/strategy) on tuning data | +0.074 (pairs), +0.276 (strategies) |
