# PMSP Learnheuristics: is it the mechanism or the policy?

Code, data and paper source for a study that decomposes the gains of
Q-Learning-guided metaheuristics for the identical-parallel-machine
makespan problem (P||Cmax) into the contribution of the **search mechanism**
(Iterated Greedy, `ig_ql`; Iterated Local Search, `ils_ql`) and of the
**learned selection policy**. Companion repository for the manuscript in
`paper/learnheuristic_pmsp.tex` ("Mechanism or policy? Budget-fair attribution
of the gains of learning-guided metaheuristics in scheduling"), a working draft
whose recommended venue is the *Journal of Heuristics* (`DECISAO_SUBMISSAO.md`),
with its supplementary material in `paper/supplementary_material.tex`. Text in
red in the PDFs marks what is still to be improved (`\draftmarkstrue` in the
preambles; set `\draftmarksfalse` to remove it).

## Repository structure

- `pmsp/` -- core package: instance/solution representation (`instance.py`,
  `solution.py`), constructive heuristic (`constructive.py`), operators and
  selectors (`operators.py`, `selectors.py`, `fixed_selector.py`), the tabular
  Q-Learning agent (`qlearning.py`), the ILS and IG search engines (`ils.py`,
  `ig.py`; both accept injected `reward_fn`/`state_fn` and, for IG,
  `initial_solution`), the adaptive dispatch rule (`apriori_select.py`), the
  hybrid/racing prototypes (`hybrid.py`, `racing.py`), the reimplemented
  published baselines (`multifit.py`, `sa.py`, `bco.py`, plus `ldm.py`, the
  Largest Differencing Method; fidelity to each original publication is
  documented in each module's docstring and cross-checked in `tests/`),
  `seeding.py` (best of LPT/MULTIFIT/LDM as IG start), `rewards.py` (dense
  reward used in the signal test), `generators.py` (six processing-time
  distributions) and `exact.py` (certified lower bound from the linear
  relaxation of the arc-flow model, validated against brute force and
  against the optima of the iAF method).
- `experiment/` -- driver (`runner.py`, `config.py`) and one script per
  extension, named after the diary entry it supports. Pre-specified batteries
  of the final study: `run_seeded_baselines_entrada102.py` (LDM, seeded IG),
  `run_signal_headroom_entrada104.py` (headroom, dense reward, pre-training),
  `run_hyperparam_sensitivity_entrada105.py`, `run_timing_entrada107.py`,
  `run_new_distributions_entrada108.py`, `run_seed_variance_entrada109.py`,
  `run_equal_cpu_entrada110.py`, `run_dsel_entrada114.py` (destruction size as the action space),
  `run_external_confirm2_entrada115.py` (second confirmatory test), `run_ils_seeded_entrada117.py`,
  `run_seed_variance_all_entrada117.py`, `run_unrelated_entrada118.py` (R||Cmax: tuning, calibration, test, exact),
  `run_budget_law_entrada121.py`, `run_dsel_budget_entrada121.py`, `run_unrelated_budget_entrada121.py`,
  `run_igcv_seed_entrada121.py` (tuned destruction size + strong start), `run_unrelated_law_entrada124.py`,
  `run_igls_p_entrada124.py`, `run_igcvls_entrada127.py` (recipe with local search; equal CPU),
  `run_unrelated_large_entrada127.py` (R||Cmax 1000 x 50 vs MILP), `run_igls_eq_entrada129.py` (hybrid at equal CPU),
  `run_unrelated_policy_entrada133.py` (policy at 1000 x 50, equal CPU), `run_unrelated_valid_entrada135.py`
  (offline validation vs policy at 1000 x 50), `run_rcmax_benchmark_entrada137.py` (external validation on the standard R||Cmax
  benchmark of Fanjul-Peyro and Ruiz; data in `external_benchmarks/rcmax_fanjul_ruiz/`, not redistributed), `run_recipe_budget_entrada139.py` (quality vs budget of the recipe),
  `run_lpig_benchmark_entrada141.py`, `run_lpig_large_entrada143.py` and `run_lpigsr_benchmark_entrada149.py` (IG started from the linear relaxation of R||Cmax, `pmsp/unrelated_lp.py`, followed by a restricted MILP, `pmsp/unrelated_srmilp.py`), `run_lprc_benchmark_entrada156.py` (LP-reduced-cost candidates for the restricted MILP; `pmsp/window_bandits.py` and `pilot_window_bandits_entrada155.py` are the pilot of window-aware bandits), `run_pfsp_entrada152.py` (third problem: permutation flowshop, `pmsp/pfsp.py`), `run_pfsp_taillard_entrada159.py` (replication on Taillard's classic instances, regenerated from the published generator by `external_benchmarks/pfsp_taillard/generate_taillard.py`), `run_ctx_entrada159.py` (learners of another class for the destruction size: offline instance-conditional selector and the contextual bandit `pmsp/linucb.py`), `run_igls_fast_entrada162.py` and `run_ils_fast_entrada162.py` (sensitivity of the equal-CPU conclusions to the efficiency of the implementation: vectorized local search and ILS operators `pmsp/operators_fast.py`, results identical to the loop versions), `run_neural_entrada162.py` (neural Q-learner `pmsp/neuralq.py` and offline MLP selector), `run_online_replic_entrada167.py` (LinUCB and neural Q in the other two environments), `run_dpolicy_entrada145.py` (prospective test of the
  headroom law with the destruction size as the action; `diag_dpolicy_reward_entrada147.py` is its post hoc diagnostic); earlier ones: `run_state_recalibration_entrada98.py`,
  `run_granularity_factorial_entrada98.py`, `run_sota_sensitivity_entrada90.py`.
  The R||Cmax model (instance, constructive heuristic, IG with 4 destruction strategies and local search, ILS,
  LP bound, MILP) is in `pmsp/unrelated.py` and `pmsp/unrelated_exact.py`.
- `analysis/` -- post-processing: statistics (`stats.py`: Wilcoxon,
  Holm-Bonferroni, paired rank-biserial effect size, bootstrap intervals), LaTeX
  table generators (`make_table_*.py`, `make_tables_*.py`), figures
  (`make_figure_pareto.py`, `plots.py`), the **pre-specified analysis scripts**
  (`report_entradaNNN_*.py`) and the audits (`audit_entrada*.py`;
  `audit_entrada113_final_claims.py`, `audit_entrada126_final_claims.py`, `audit_entrada127_cycle4_claims.py` and
  `audit_entrada133_cycle5_claims.py` recompute the numbers
  stated in the manuscript from the CSV files and compare them with the text).
- `data/` -- synthetic instance generation and the 180 materialised
  instances of the six original classes; the 12 classes of the study regenerate
  each instance from its seed, `PMSPInstance.random(n, m, seed=BASE_SEED + rep)`.
- `external_benchmarks/pcmax_symmetry2025/` -- external validation on the public
  benchmark of Ostojic et al. (2025); see its own `README.md` and the section
  "External benchmark data" below.
- `results/` -- `results.csv` (synthetic battery, 23 methods x 12 classes), the
  CSV/TXT outputs of every later experiment, and `entradaNNN_prereg_hashes.txt`
  (md5 hashes of the code and data frozen **before** each pre-specified analysis).
- `tests/` -- 1,475 unit and regression tests (`pytest`, a few minutes).
- `pmsp/budgetfair.py` -- the budget-fair attribution protocol as a small problem-independent library (paired test with equivalence reading, Holm, sequential cost-ratio calibration, equal-CPU iterations, budget share, decision/cost split, minimum detectable effect, planted-effect power); tests in `tests/test_budgetfair.py`.
- `cec/` -- the IEEE CEC 2027 version (IEEEtran, 8 pages A4 incl. references, double-anonymous build with `bash cec/build.sh anon`; identical machines and the permutation flowshop): `cec2027_paper.tex`, generated tables and figure. **Main draft since 30/11/2026: `cec/cec2027_v9.tex`** (re-framed around the exactly solvable laboratory and the ladder of offline competitors; build `bash cec/build_v9.sh [anon]`, numbers audited by `python -m analysis.audit_cec_v9`); `cec2027_paper.tex` (v7) is the last audited version in the earlier format and `cec2027_v8.tex` is superseded
  (`analysis/make_table_cec.py`, `analysis/make_table_cec2.py`, `analysis/make_table_cec5.py`, `analysis/make_fig_cec4.py`); its numbers are audited by `analysis/audit_cec_claims.py`, `audit_cec_claims2.py` and `audit_cec_claims3.py` (530 checks).
- Cycles 43-44 (Entries 271-273): offline knowledge as the starting point of the online learner (`experiment/run_cycle43_warmqo_entrada271.py`, `analysis/report_entrada271_warmqo.py`) and the control without learning (`experiment/run_cycle44_frozenqo_entrada272.py`, `analysis/report_entrada272_frozenqo.py`): an optimistic Q-Learning warm-started with the prior of the other sizes gains 1.07 points (cold: 0.31; transferred static action: 0.38), learning adds 0.67 points over the same prior without learning when the prior was transferred and costs 0.28 when it was exact; global false-discovery control over 3,318 tests (`analysis/report_entrada273_global.py`: 1,486 of 1,550 confirmed tests survive). `REPRODUCE.md` describes how to check and re-run everything.
- Cycles 39-41 (Entries 266-268): the value of offline knowledge by granularity against online learning on the standard benchmark (`experiment/run_cycle39_arms_entrada266.py`, `analysis/report_entrada266_granularity.py`, post hoc `analysis/report_entrada266b_posthoc.py`; one action for all instances gains 51% of the class-validated gain, the instance size 89%, the best online learner 17%; online learning beat a transferred static action only at unseen extreme sizes); a second domain outside scheduling, an iterated local search for the Euclidean TSP (`pmsp/tsp_numba.py`, `pmsp/instance_tsp.py`, `experiment/run_cycle40_tsp_entrada267.py`, `analysis/report_entrada267_tsp.py`, `tests/test_tsp_entrada267.py`): the findings repeat, 10 of 10 predictions; the protocol at equal CPU time on the standard benchmark (`experiment/run_cycle41_eqcpu_fanjul_entrada268.py`, `analysis/report_entrada268_eqcpu_fanjul.py`; the validated action still beats the learners in 44 of 49 pairs and loses 2, on correlated machines); the TSP host on 37 published TSPLIB instances (`external_benchmarks/tsplib/`, `pmsp/instance_tsplib.py`, `experiment/run_cycle42_tsplib_entrada270.py`, `analysis/report_entrada270_tsplib.py`; the static action ends 1.2% above the optimum, 9 of 9 predictions); and the global false-discovery control over 3,240 tests (`analysis/report_entrada269_global.py`: 1,435 of 1,497 confirmed tests survive). Figure: `analysis/make_fig_journal_granularity.py`.
- Cycle 38 (Entry 265): the CEC paper corrected for the order-of-actions finding (`cec/cec2027_paper.tex`; audits `audit_cec_claims*.py`, 530 checks) and the global Benjamini-Yekutieli control extended to Entries 256-264 (`analysis/report_entrada265_global.py`): 1,020 of the 1,048 confirmed tests survive over 1,844 tests.
- Cycle 38 (Entry 264): the order-invariant Q-Learning on the held-out published P||Cmax instances (`experiment/run_cycle38_qperm_pub_entrada264.py`, `experiment/pipeline_cycle38_qperm_pub_entrada264.sh`, `analysis/report_entrada264_qperm_pub.py`): it does not reproduce the confirmed gains of the standard learner in family C (it loses 0.12-0.25 points) and the correlation between headroom and gain turns from +0.65 to -0.74. 7 of 7 predictions.
- Cycle 37 (Entry 263): the order-invariant Q-Learning at T = 10,000 on the standard benchmark (`experiment/run_cycle37_qperm_longT_entrada263.py`, `analysis/report_entrada263_qperm_longT.py`): gains in none of 7 types (the standard learner: 2). 4 of 5 predictions.
- Cycles 34-36 (Entries 258-262): why the standard Q-Learning loses and where its gains came from. It repeats the action listed first (55-73% of its choices; zero-initialised table, ties broken by index; `experiment/run_cycle34_mechanism_entrada258.py`, `analysis/report_entrada258_mechanism*.py`); with the validated action moved to index 0 it recovers 81-86% of the validated gain; an order-invariant version (`experiment/run_cycle35_qperm_entrada260.py`, `experiment/run_cycle35_qperm_pcmax_entrada261.py`) gains beyond the margin in none of 51 cells. Long horizon, T = 10,000, on the standard benchmark (`experiment/run_cycle34_longT_entrada258.py`, `analysis/report_entrada258L_longT.py`): the validated action is 2.7% above the best known (4.9% at T = 1,000) and no learner beats it. A neural policy trained offline by evolution strategies (`pmsp/ur_numba_neural.py`, `experiment/train_neural_entrada259.py`, `experiment/run_cycle36_neural_test_entrada262.py`, `analysis/report_entrada262_neural.py`, `tests/test_neural_entrada259.py`) recovers two thirds of the validated gain (a constant mixture trained offline, 60%; the best online learner, 18%). Hashes in `results/entrada258*_prereg_hashes*.txt`, `entrada26[0-4]_prereg_hashes.txt`.
- Cycles 32-33 (Entries 256-257): the standard R||Cmax benchmark of Fanjul-Peyro and Ruiz with best known solutions (`experiment/run_cycle32_fanjul_entrada256.py`, `analysis/report_entrada256_fanjul.py`; 700 test and 280 tuning instances, three action spaces, seven learners) and the journal-length manuscript (`journal/`, no page limit; build with `bash journal/build.sh`; tables by `analysis/make_table_journal.py`; numbers audited by `analysis/audit_journal_claims.py`, which also checks the registered-prediction counters). The estimator simulation is `analysis/sim_crossfit_estimator.py`.
- Cycle 31 (Entry 255): irace (static configuration and tuned Q-Learning) and the two published AOS designs on the published R||Cmax families (`experiment/run_cycle31_irace_ext_entrada255.py`, `experiment/run_cycle31_pubaos_ext_entrada255.py`, `analysis/report_entrada255_ext_competitors.py`): irace's static configuration is at parity with the validated action in every cell (within 0.07 points); irace-tuned Q-Learning gains beyond the margin in five of six cells; the validated action beats the three learners in all 18 comparisons. 5 of 6 predictions held (244/308 in 40 batteries).
- Cycle 30 (Entry 254): the protocol on the published R||Cmax instance families (uncorrelated, correlated jobs, correlated machines; 25 sizes each; `pmsp/instance_ur_ext.py`, `experiment/run_cycle30_ur_external_entrada254.py`, `analysis/report_entrada254_ur_external.py`): the validated action beats every learner in all 30 learner-cell pairs (0.42-2.64 points) and none beats it, but Q-Learning gains beyond the margin in four of six cells, up to 53% and 65% of the validated gain on correlated machines. 4 of 6 predictions held (244/308 in 39 batteries).
- Cycle 28 (Entry 250): long horizons on unrelated machines (`experiment/run_cycle28_horizon_ur_entrada250.py`, `analysis/report_entrada250_ur_horizon.py`): at T = 5,000, 20,000 and 100,000, with Q-Learning's exploration also scaled to T, the validated gain falls (1.00 and 2.18 to 0.31 and 0.45 points) and Q-Learning never beats random choice, while the validated action beats every learner at every horizon (24 of 24). 5 of 6 predictions held. Blind review #7 of v7h: single 64.3, paired v7h vs v7e +2.3 in both orders.
- Cycle 27 (Entry 249): closed-loop (state-dependent) oracles, a myopic lookahead and a rollout oracle over the validated action (`pmsp/closedloop_numba.py`, `experiment/run_cycle27_closedloop_entrada249.py`, `analysis/report_entrada249_closedloop.py`): both get hundreds of times the evaluations and the validated action still beats them in all eight host-space cells; they are references, not upper bounds. 5 of 6 predictions held.
- Cycle 26 (Entry 248): equal CPU time on unrelated machines (`experiment/run_cycle26_eqcpu_ur_entrada248.py`, `analysis/report_entrada248_ur_eqcpu.py`): the validated action, with its own cost ratio, still beats all five learners in all ten learner-space pairs (0.94-2.17 points); Q-Learning with fifteen actions and the ALNS roulette gain over random choice at equal CPU time, but through the cost effect. 4 of 6 predictions held. Cycle 25 (Entries 246-247): blind review of v7e (single 65.4, paired v7e vs v7 +3.0) and a corrected global false-discovery control (`analysis/report_entrada247_global.py`; the earlier count double-counted its own output).
- Cycle 24 (Entries 244-245): irace (R 4.6.1, irace 4.5) as the configurator of the static configuration (continuous destruction size and strategy) and of Q-Learning's four hyperparameters, per class, at the tuning cost of the validated action and at 3x and 10x (`experiment/run_cycle24_irace_entrada244.py`, `experiment/irace_target_entrada244.R`, `analysis/report_entrada244_irace.py`): the irace configuration is at parity with the validated action on P||Cmax and 0.15-0.19 points behind on R||Cmax, never ahead at any budget; irace-tuned Q-Learning stays behind the validated action in all four host-space pairs. 8 of 8 predictions held.
- Cycle 23 (Entries 242-243): two published AOS designs in the protocol (an episodic binary-state Q-Learning in the style of Karimi-Mamaghan et al. and an FRRMAB-style bandit; hyperparameters tuned on the tuning instances; `pmsp/ig_numba_agents6.py`, `pmsp/ur_numba_agents6.py`, `experiment/run_cycle23_pubaos_entrada242.py`, `analysis/report_entrada242_pubaos.py`): neither gains on P||Cmax; on R||Cmax they gain only with fifteen actions (at most 14% of the validated action's gain), which beats both in 8 of 8 comparisons.
- Cycle 22d (Entries 240-241): the offline selector on the unrelated-machines host with its training cost charged (`pmsp/ur_features.py`, `experiment/run_cycle22_urselector_entrada240.py`, `analysis/report_entrada240_urselector.py`): it beats the best online learner but only ties the validated action and the class table.
- Cycle 22c (Entries 238-239): the time-varying competitor (the best three-phase schedule of actions per class; `pmsp/sched_numba.py`, `experiment/run_cycle22_sched_entrada238.py`, `analysis/report_entrada238_sched.py`): no better than the static validated action; `tests/` now holds 1,503 tests.
- Cycle 22b (Entries 234-236): a new host with real headroom, the IG for unrelated machines (R||Cmax; `pmsp/ur_numba.py`, `pmsp/ur_numba_agents.py`, `pmsp/ur_numba_agents5.py`, `pmsp/instance_ur.py`, `experiment/run_cycle22_ur_entrada234.py`, `analysis/report_entrada234_ur.py`), tested with the headroom threshold frozen and the hypotheses registered before the test; the offline selector's training cost is charged in the paper; `tests/` now holds 1,497 tests.
- Cycle 22 (Entries 231-232): blind review #5 (63.6) fixes and a paired blind A/B of a three-question variant against the five-question version; the CEC paper is now version 6 (three research questions plus a check on other hosts, a Terms paragraph and a registered/post hoc status column); the five-question version is kept as `cec/cec2027_paper_5rq.tex`.
- Cycle 21 (Entries 226-230): after blind review #4 (60.5), the cross-fitted headroom at finer times (`experiment/run_cycle21_cffine_entrada228.py`, `analysis/report_entrada228_cf_fine.py`), estimator variants with cluster-bootstrap intervals (`analysis/report_entrada227_cfvariants.py`), and the one-sided reading of the headroom rule (necessary, not sufficient; `analysis/report_entrada222_threshold.py`); the CEC paper rewritten accordingly.
- Cycle 20 (Entries 222-225): post hoc check of the headroom threshold (base rate, balanced accuracy, leave-one-host-out; `analysis/report_entrada222_threshold.py`), an optimistic-initialization Q-Learning tuned per family (`experiment/run_cycle20_optq_entrada223.py`, `analysis/report_entrada223_optq.py`; it does not repair the online learner), and the CEC paper tightened to five research questions with the algorithm-selection positioning.
- Cycle 19 (Entries 208-222): cross-fitted oracle headroom and the unified headroom rule (`analysis/report_entrada209_cforacle.py`), warm-started Q-Learning (`pmsp/ig_numba_agents5.py`), selector and warm Q at equal CPU, long horizon in family C, statistical robustness (Pratt, permutation, global Benjamini-Yekutieli) and a population-based host (steady-state genetic algorithm, `pmsp/ga_numba.py`) with its validated mixture; each battery has its pre-registered report and hashes.
- Cycle 18 (Entries 195-207): validated action at equal CPU (`experiment/run_cycle18_valeq_entrada195.py`), pre-test VNR (`pmsp.budgetfair.validated_to_noise`, `analysis/pretest_vnr_entrada198.py`) with out-of-sample validation on family F (Entry 199/201), offline instance-conditioned selector and its controls
  (`pmsp/pcmax_features.py`, `experiment/run_cycle18_selector*_entrada200.py`), tuned and plateau-reward Q-Learning (`pmsp/ig_numba_agents4.py`, Entry 203/204), and the compiled permutation flowshop with the same protocol (`pmsp/pfsp_numba.py`, `pmsp/pfsp_features.py`, Entries 197/198 and 205/206). Each battery has its pre-registered report (`analysis/report_entrada*.py`) and `results/entrada*_prereg_hashes.txt`.
- `paper/` -- the manuscript and its supplement (`elsarticle`), figures, tables
  generated by `analysis/make_table*`, and `build.sh` (compiles both, in the
  right order, and reports pages, errors and undefined references).
- `diario_pesquisa.md` -- the research diary (numbered entries, in Portuguese):
  the dated, append-only record of decisions, hypotheses and results. It is the
  provenance of the pre-specifications (it is a dated, hash-stamped record,
  **not** a public registry).
- `ANALISE_E_PLANO_EJOR.md`, `ENQUADRAMENTO_EJOR.md`, `AVALIACAO_CRITICA_05102026.md`,
  `LEI_GERAL_PESQUISA.md` -- strategy, framing, the critical self-assessment
  that drove the revision, and the author's methodological ground rules.
- `archive/` -- superseded material kept for the record (dated backups, one-off
  patch scripts, build logs); ignored by git.

## Environment

Python 3.12 (developed and run on Windows 11; the code is platform independent).
`requirements.txt` pins the versions in which every result was produced:

```
pip install -r requirements.txt
```

The certified bound uses the HiGHS solver shipped with SciPy
(`scipy.optimize.linprog`, `method="highs-ipm"`); no commercial solver is needed.
LaTeX: MiKTeX or TeX Live with `xelatex` and `bibtex`
(`elsarticle.cls` and `elsarticle-harv.bst` are in `paper/`).

## Reproducing the results

1. Test suite: `python -m pytest tests` (1,110 tests, ~15 s), including
   hand-computed regression cases for every reimplemented baseline, brute-force
   checks of the certified bound, determinism checks of the new hooks, and the
   arbitrary-precision overflow fix for the external instances.
2. Synthetic battery: `python experiment/runner.py` (see `experiment/config.py`).
   Each later experiment is a single command, e.g.
   `python -m experiment.run_seeded_baselines_entrada102 --workers 12`;
   external instances: `cd external_benchmarks/pcmax_symmetry2025 &&
   python run_external_battery.py --methods ldm,ig_ql_seed,ig_random_seed
   --output results_external_seeded_entrada102.csv`.
3. Pre-specified analyses: `python -m analysis.report_entrada102_seeded_baselines`
   (and `..._entrada104_signal_headroom`, `..._entrada105_hyperparam_sensitivity`,
   `..._entrada108_new_distributions`, `..._entrada109_seed_variance`,
   `..._entrada110_equal_cpu`; earlier: `report_entrada90_*`, `report_entrada94_*`,
   `report_entrada98_*`). Before re-running any of them, check the frozen files
   against `results/entradaNNN_prereg_hashes.txt` (`md5sum -c` style);
   amendments made before results were read are listed at the end of each file.
4. Tables and figures: `python -m analysis.make_table_stronger_baselines`,
   `analysis.make_table_policy_robustness`, `analysis.make_tables_supplement_robust`,
   `analysis.make_figure_pareto` (and the older `make_table_*`).
4b. Cycle 5-7 tables: `python -m analysis.make_tables_cycle5` (needs the `report_entrada127_*`, `report_entrada129_*`, `report_entrada133_*`, `report_entrada135_*`
   outputs and `analysis.explore_entrada134_policy_by_dist`, a post hoc analysis).
5. Audit: `python -m analysis.audit_entrada113_final_claims`, `analysis.audit_entrada126_final_claims`, `analysis.audit_entrada127_cycle4_claims` and
   `analysis.audit_entrada133_cycle5_claims` (225 checks covering Cycles 5-11).
6. Paper: `bash paper/build.sh` (main -> supplement -> main; main ~29 pages, supplement ~45). The main paper is
   `paper/short/*.tex`; the moved material is generated by `python paper/make_s_moved.py` into `paper/s_moved.tex`; the
   46-page version `paper/learnheuristic_pmsp_long.tex` is a historical record, superseded in places
   (`paper/LONG_VERSION_SUPERSEDED.md`). Venue decision: `DECISAO_SUBMISSAO.md`; trajectory and lessons:
   `TRAJETORIA_E_LICOES.md`; reusable methodology: `PLAYBOOK_METODOLOGIA_CLAUDE_CODE.md`.
6b. Cycles 12-14 (Entradas 158-175; each batch has its pre-registration in the docstring of its `analysis/report_entradaNNN_*.py`,
   hashes in `results/entradaNNN_prereg_hashes.txt`): Taillard replication (`run_pfsp_taillard_entrada159.py`), LinUCB and
   instance-conditional learners (`run_ctx_entrada159.py`), the literature audit (`analysis/litaudit_*`, rounds 1 and 2), vectorized local search
   and ILS (`pmsp/operators_fast.py`; `run_igls_fast_entrada162.py`, `run_ils_fast_entrada162.py`), neural learners
   (`pmsp/neuralq.py`, `pmsp/dqn.py`; `run_neural_entrada162.py`, `run_dqn_entrada173.py`), online replication and larger offline training sets
   (`run_online_replic_entrada167.py`, `run_reserve_arms_entrada168.py`), learners over the operators of the ILS (`run_ils_dqn_entrada176.py`),
   the vectorized-ILS timing and equal-CPU repeats (`run_timing_ils_fast_entrada174.py`, `run_equal_cpu_fast_entrada178.py`), and the compiled IG with an evaluation counter
   (`pmsp/ig_numba.py`, needs `numba`; `run_numba_entrada170.py`, `analysis/report_entrada170_numba.py`). Independent processes
   (`--shard i --nshards N`, then `--merge`) instead of a process pool. Compiled learners and larger action spaces (`pmsp/ig_numba_agents.py`, `run_agents_numba_entrada180.py`). Pre-registration hashes can be checked ignoring line endings with `python -m analysis.verify_prereg_hashes [pattern]` (entries for core modules that evolved after a freeze report `MUDOU`, as expected). Audits: `python -m analysis.audit_entrada159_claims`,
   `analysis.audit_entrada162_claims`, `analysis.audit_entrada171_claims`, `analysis.audit_short_numbers`.
7. Certified bound for new instances:
   `from pmsp.exact import lp_lower_bound; lp_lower_bound(p, m, upper_bound)`
   returns `(LB, proven_optimal, seconds)`.

Randomness: every run is deterministic given its seed (`numpy.random.default_rng`);
re-executing `ig_ql` on 850 instances reproduced every stored makespan exactly,
and the new hooks reproduce the stored `ig_ql_cal` makespans (checked by
`run_signal_headroom_entrada104 --check` and `run_hyperparam_sensitivity_entrada105 --check`).

## External benchmark data

The external-validation section evaluates all methods on the public instance set
released with:

> Ostojic, D., Ramljak, D., Urosevic, A., Jolovic, M., Draskovic, R.,
> Kakka, J., Jaksic Kruger, T., Davidovic, T. (2025). Systematic
> Literature Review of Optimization Algorithms for P||Cmax Problem.
> *Symmetry*, 17(2), 178.

The four raw instance families (B, C, E, F) are **not** duplicated in this
repository; download them from the source named in
`external_benchmarks/pcmax_symmetry2025/README.md` and place the `.zip` files
alongside `loader.py`, which reads them directly. `manifest.csv` (tracked)
lists the stratified sample used in the paper (6,780 instances: B 2,000,
C 2,000, E 2,000, F 780), and `manifest_holdout_entrada90.csv` lists the
4,160 further instances reserved for the pre-specified confirmatory test
(Entradas 90-91). `results_external_symmetry2025.csv` (89,648 rows) and the
other CSV files in that folder are this study's own output, not third-party
data. Two hygiene notes: 4 manifest members have all 13 methods recorded twice
(52 `(member, method)` pairs: the same file ran under two instance indices
after a manifest regeneration), and 112 family-B instances from an older
manifest are present in the CSV but outside the current manifest. The analysis
scripts drop duplicates by `(member, method)` and restrict to the manifest; no
stored row was altered.

## Author

Carlos Vinicio Dantas Araujo, M.Sc. student, Computer Science,
Universidade Estadual do Ceara (UECE), Brazil.

## License and citation

Code: MIT. Result files and generated tables/figures: CC BY 4.0 (see `LICENSE`).
The external benchmark instances remain under their original terms.
Citation metadata: `CITATION.cff` (repository URL and DOI to be filled in
when the repository is made public).

## Generative AI disclosure

Portions of this codebase, the research diary, and the manuscript were
drafted with the assistance of a generative AI tool (Claude, Anthropic),
under the author's direction and review; see the paper's own
"Declaration of Generative AI and AI-Assisted Technologies" section for the
statement accompanying the submitted manuscript.
- Cycles 45-46 (Entries 274-276): the warm-start finding replicated in the TSP host (`pmsp/tsp_warm.py`, `experiment/run_cycle45_warmtsp_entrada274.py`, `experiment/run_cycle46_warmtsplib_entrada275.py`, `analysis/report_entrada274_warmtsp.py`, `report_entrada275_warmtsplib.py`): learning costs little against a nearly exact prior (0.005-0.046 points), adds 0.72 points against a reversed one, and on the TSPLIB adds 0.07 points on small instances and costs 0.16 on the others; global false-discovery control over 3,578 tests (`analysis/report_entrada276_global.py`: 1,606 of 1,674 confirmed tests survive). `journal/main_short.tex` is the condensed version (36 pages; `bash journal/build_short.sh`, checked by `analysis/audit_journal_short.py`); the full manuscript (69 pages) is its supplementary material.
- Cycles 47-48 (Entries 277-280, after two independent blind reviews, `revisao_cega_2026-11-15.md`): the price of offline knowledge (`analysis/report_entrada277_cost.py`: tuning cost, learning curve in the number of tuning instances, equal total compute), the ceiling and margin sensitivity of the synthetic classes (`report_entrada278_ceiling.py`), and the correction of our order diagnostic: a per-run permutation of the action list is not an order-invariant control; Q-Learning with ties broken at random (`pmsp/ur_ties.py`, `ig_ties.py`, `tsp_ties.py`; `experiment/run_cycle47_ties_entrada279.py`, `run_cycle48_tiesall_entrada280.py`; `report_entrada279_ties.py`, `report_entrada280_tiesall.py`, `report_entrada280b_headline.py`) gains beyond the margin in 32 of the 85 cells and follows the headroom (rank correlation 0.81), recovering 12-18% of the validated gain on the standard benchmark. The journal and CEC texts were corrected accordingly (`analysis/audit_journal_277_280.py`, `analysis/audit_cec_claims4.py`).
- Cycles 49-50 (Entries 281-282, roadmap items P2 and P1): where online learning could pay with scarce tuning data (`experiment/run_cycle49_scarce_entrada281.py`, `analysis/report_entrada281_scarce.py`: even with one tuning instance per class the warm-started learner does not beat the static action; it is only less sensitive to the sample) and the protocol unchanged on a third-party implementation, an ALNS for the CVRP built on the `alns` library (`pmsp/cvrp_alns.py`, `experiment/run_cycle50_cvrp_entrada282.py`, `analysis/report_entrada282_cvrp.py`, `report_entrada282b_xposthoc.py`; published instances from CVRPLIB under `external_benchmarks/cvrp_x/raw`). Audits: `analysis/audit_journal_281_282.py`.
- Cycles 51-52 (Entries 283-285b, the CEC revision of 20-21/11/2026): reanalysis without new runs (`analysis/report_entrada283_reanalysis.py`, `report_entrada283b_cec69.py`: capture ratio of the learners with class-level bootstrap, the order of the actions in one table, the first-action equivalence, the class table) and the ablation of the IG's components, greedy against random reconstruction with no descent, the short descent and a full descent, including the classical ILS with the kick size tuned in its favour (`pmsp/ig_recon.py`, `pmsp/ig_recon2.py`, `experiment/run_cycle51_ablation_entrada284.py`, `run_cycle52_fulldescent_entrada285.py`, `run_cycle52b_fixedsize_entrada285b.py`, `analysis/report_entrada284_ablation.py`, `report_entrada285_fulldescent.py`, `report_entrada285b_fixedsize.py`). The CEC paper was rewritten (`cec/cec2027_paper.tex`, Figure 1 by `analysis/make_fig_cec7.py`, tables by `analysis/make_table_cec_classes.py` and `make_table_cec_ablation.py`) and audited by `analysis/audit_cec_claims.py`, `2`, `3`, `4` (through `analysis/audit_cec_overrides.py`) and the new `audit_cec_claims5.py`; the review that motivated it is `revisao_cega_cec_2026-11-18.md`.
- Cycles 53-55 (Entries 286-290, the plan of the second blind review of the CEC paper, 22/11/2026; `revisao_cega_cec_2026-11-22.md`): estimands and coupling on stored data (`analysis/report_entrada286_estimands.py`); per-decision logs of the random control and the learnability model, whose pre-registered gate failed (`experiment/run_cycle54_logs_entrada287.py`, `analysis/report_entrada287_learnability.py`, `pmsp/make_logged_cores.py`); the order-invariance permutation test and the zero-row accounting of Q-Learning (`pmsp/order_test.py`, `experiment/run_cycle54b_order_entrada288.py`); a horizon dose-response (`experiment/run_cycle54c_horizon_entrada290.py`); and the protocol on differential evolution with strategy selection on the BBOB functions, where no online learner beats random choice (`pmsp/de_host.py`, `experiment/run_cycle55_de_entrada289.py`, `analysis/report_entrada289_de.py`; needs `cma`). Steps in `experiment/pipeline_cycle53_55_entradas286_290.sh`; the numbers of the diary are audited by `analysis/audit_entradas286_290.py` (180 checks). Cycle 56 (Entry 291, `experiment/run_cycle56_credit_entrada291.py`) tests credits aligned with the objective in the DE host. The v7 CEC paper (audited) and the journal manuscript were not changed; the re-framed draft is `cec/cec2027_v8.tex` (`bash cec/build_v8.sh`, numbers audited by `analysis/audit_cec_v8.py`).
- Cycles 57-58 (Entries 292-293, research authorised on 26/11/2026; `pesquisa_novos_caminhos_2026-11-26.md`): a literature search found a mis-citation of ours (Alanazi and Lehre 2014 show that the classical hyper-heuristic mechanisms perform alike; fixed in the CEC v7 and v8), the direct prior art of the central thesis (Francesca et al. 2011, Yuan et al. 2014) and a theory-backed regime where learning should pay (Lissovoi, Oliveto and Warwicker 2020); the exactly solvable laboratory (`pmsp/lo_exact.py`, `pmsp/lo_host.py`, `experiment/pipeline_cycle57_lo_entradas292.sh`): the validated schedule captures 97-100% of the headroom and beats every learner, whose capture rises with the information per run (paired offline premium from 2.9 to 1.0 points between n = 100 and 1600, no crossover); the ladder of offline policies and fourteen learners tuned per function in DE (`pmsp/de_policies.py`, `experiment/pipeline_cycle58_de_entrada293.sh`): a validated mixture or schedule adds about 0.3 decades to the validated strategy, none of the fourteen learners gains over random choice, and the function label is worth 0.47 decades; draft v9 of the CEC paper (`cec/cec2027_v9.tex`, `bash cec/build_v9.sh`, audit `analysis/audit_cec_v9.py`).
- Cycles 59-62 (Entries 294-298, 30/11-01/12/2026; `vertentes_para_romper_o_teto_2026-11-30.md`, `resultados_e_contribuicoes_2026-11-30.md`): the paper is re-framed around **potential** (what an informed policy gains beyond the best offline competitor with the same actions, measured before any learner is built) and **structure** (only a learner that models the process and explores realises it). Entries 294-294c: parameter control in DE (SHADE is at parity with a validated static distribution once the action space is equalised); Entries 295-295b: a Bayes/Thompson learner beats the validated schedule in the hidden-quality laboratory (efficiency 0.25 to 0.89) and a proof by coupling that the myopic policy is optimal when the quality is known; Entry 296: the potential audit (73 of 90 practical cells have none); Entries 297-298: probe-then-commit in DE with a hidden function label (`pmsp/de_probe.py`; a class model of the feedback of a short probe realises 0.99 of the potential of the label for known functions, and a probe that plays only the pooled strategy beats the best class-agnostic strategy by 0.59 decades on fresh instances; for unseen functions it is unsafe); 96 of 152 registered predictions in sixteen batteries. Draft v10: `cec/cec2027_v10.tex` (`bash cec/build_v10.sh [anon]`, audit `python -m analysis.audit_cec_v10`).
