# 10 — Paper, Report & Review Deck

The `paper/` folder holds:

| File | What it is |
|---|---|
| `paper.tex` | IEEE conference-format research paper (paper 1) |
| `report.tex` | Project Phase II (External Review) report in the Amrita format |
| `slides.tex` | Beamer deck for the review |
| `figures/` | `arch.pdf` (v3 architecture, used by all three documents; `arch_v3.png` is the same figure as a PNG for the handbook, the documentation site and GitHub; editable source `arch.drawio`), `bench_cd.png` and `bench_anytime.png` (benchmark figures, copies of `results_v3/summary/`), `arch.png` (v2 architecture; source `arch_source.html`), `arch_legacy.png` (the panel-review diagram), `logo.png`. The slides also use `approval.png`, which is added fresh for each review and is not tracked |
| `links.md` | GitHub repository, documentation site, Zenodo dataset (`doi:10.5281/zenodo.23645119`) |
| `panel_review.pdf` | The rendered panel-review deck (local only, git-ignored) |

**Status.** All three documents describe v3 and report the v3 results ([08b](08b-results-v3.md)): the surrogate benchmark (12 tasks × 5 seeds, 18 methods) as the main evidence, the replication on fresh seeds, and the real-data case study on four datasets. They make the same claims with the same numbers. The wording each claim may use, and the wordings the evidence does not support, are fixed in `plans/paper-notes.md` (Phase 8.1). The v2 versions (Covertype and Adult, one seed) are in git history. Build any of them with `latexmk -pdf <file>.tex` inside `paper/`, or upload the folder to Overleaf.

The Zenodo record (EvoSynth-Bench, concept DOI 10.5281/zenodo.23645119) is at **v3.0.0** (doi:10.5281/zenodo.24728489, 2 December 2026): the real datasets' exact test / search / train row indices, a loader, the v2 run records, and all v3 runs in `results/v3/` (everything in `results_v3/` except the `model.pkl` checkpoints, with local paths replaced by `.`). It was made with `tools/export_bench_release.py` and uploaded as one `.tar.xz` archive.

---

## Part A — The paper (`paper/paper.tex`)

**Title:** *EvoSynth: Compute-Efficient Online Selection Among Evolutionary Optimizers for Hyperparameter Optimization*
**Authors:** Shivam Kharat, Siddharth Ladda, Kaushal Loya, Paarthu Reddy, Priyansh Narang — Dept. of CSE, Amrita School of Computing, Amrita Vishwa Vidyapeetham, Coimbatore.
**Index terms:** hyperparameter optimization, algorithm selection, algorithm portfolios, evolutionary algorithms, multi-armed bandit, benchmarking.

**Framing.** EvoSynth is presented as online algorithm selection among evolutionary optimizers, not as a complete AutoML system. Which single optimizer suits a task is known only after running them all; the question is whether a portfolio can match the best one without that knowledge, and at what cost. The reported configuration is the island mode with the cost-aware reward, called "EvoSynth" in the paper.

| Section | Content |
|---|---|
| Abstract | The question; the method (GA, PSO, DE, CMA-ES under a UCB1 bandit, islands or shared population, confirm before select); accuracy level with DE and significantly above Optuna TPE, random search, GA and NGOpt; about a quarter less compute than DE (0.77, replicated at 0.73 on fresh seeds); not cheaper than PSO, not faster to a target, not faster in wall-clock time; real data within 0.21 points |
| I. Introduction | HPO and CASH; evolutionary optimizers and No Free Lunch; online algorithm selection as the framing; three contributions (system, benchmark protocol, evidence with negative results) |
| II. Related Work | A. HPO and CASH (random search, SMAC, TPE, Optuna, Auto-WEKA, FLAML, MaxUCB, overtuning, reshuffling); B. algorithm selection and portfolios (PAP, AMALGAM, NGOpt, RL-DAS, MsMA, MetaBBO), stating that combining optimizers is not new and the contribution is the evaluation; C. island models and benchmarks (YAHPO, rbv2, carps, COCO, Demšar) |
| III. Method | Fig. 1 (`arch.pdf`); A. search space and evaluation; B. island mode (tiers, composite reward, UCB1, swap, rollback, elite exchange); C. shared-population mode; D. cost-aware reward; E. confirm before select |
| IV. Experimental Setup | A. surrogate benchmark (Table I: the 12 YAHPO tasks; noise σ = 0.36 points calibrated on real data); B. the 18 methods; C. statistics and compute measures (ERT, total compute, per-task geometric-mean ratios); D. ablations and the two pre-registered confirmations; E. real-data case study |
| V. Results | A. accuracy (Table II, Fig. 2 critical-difference diagram; the gap to the per-task oracle); B. compute (Table III, both seed sets; Fig. 3 anytime curves; the saving comes mainly from the portfolio); C. ablations and final selection; D. real-data case study (Table IV, test score and one-thread search time); E. NAS demonstration |
| VI. Discussion | A. what the portfolio buys (insurance at a discount; not better than PSO; no per-task selection); B. threats to validity (surrogates, power, selection of findings, measured cost, one seed on real data) |
| VII. Conclusion | Summary; future work: more tasks, predicted cost, where the saving comes from, MaxUCB and carps |
| Data Availability | Code, docs site, EvoSynth-Bench DOI, `results_v3/` |

### References (42)
Every method, baseline, model, dataset and library the paper uses is cited; textbook concepts and standard statistical tests are not (Demšar 2006 is cited for the statistical procedure). The bibliography is split into **Research Papers**, **Conference Papers**, **Books and Book Chapters**, **Datasets** and **Preprints**, each in order of first citation. It includes nine of the ten recent (2024–2026) papers of the literature review; TabArena is cited only in the report and on the slides. What each reference says and how EvoSynth uses it is in [11-papers.md](11-papers.md). The report lists 43 references, built the same way; the slides list only the ten recent papers.

---

## Part B — Review deck (`paper/slides.tex`)

**Title slide:** the v3 title; 23CSE498 Project Phase II (External Review), Team 2, Type 1 research project.
- Team: CB.SC.U4CSE23445 Shivam Kharat; CB.SC.U4CSE23565 Siddharth Ladda; CB.SC.U4CSE23627 Kaushal Loya; CB.SC.U4CSE23639 Paarthu Reddy; CB.SC.U4CSE23642 Priyansh Narang.
- Guide: **Dr. Thangavelu S.**, Associate Professor, Dept. of CSE. The next slide shows the guide's approval (`approval.png`).

| Slide | Content |
|---|---|
| 1. Problem and motivation | the question (match the best optimizer without knowing it; at what cost); existing work and the gap (combining is not new; the gap is evidence); three objectives |
| 2. Workflow | the architecture figure `arch.pdf` only |
| 3. Components | the two population designs; composite, cost-aware and UCB1 formulas; the surrogate benchmark; evaluation metrics |
| 4. Implementation | module table, including the shared-population controller, the surrogate benchmark, baselines and statistics |
| 5. Core modules | island-mode control flow; study design (2,268 benchmark runs); default parameters |
| 6. Results: accuracy | the accuracy table (selected rows of the 18 methods) and the critical-difference diagram |
| 7. Results: compute | per-task compute against DE, PSO and Optuna on both seed sets; the main result, its limits, and the correction of the earlier pooled figure |
| 8. Results: real data | test score and one-thread search time on the four datasets; no wall-clock win; the live demo (`evosynth run --full --dataset adult`) |
| 9. Justification | why a portfolio and a bandit; evaluation choices (per-task statistics, pre-registration, confirm before select); limitations; future scope, including problem statement 2 |
| References | the ten recent (2024–2026) review papers only (see [11-papers.md](11-papers.md)) |

The deck ends with "Thank You — Questions & Viva Voce".

---

## Part C — Review report (`paper/report.tex`)

In the Amrita format (maroon headings, team and guide table):

| Section | Content |
|---|---|
| 1. Abstract | as the paper |
| 2. Problem, motivation, literature | problem statement and objectives; the literature table of the ten recent papers; the research gap (combining is not new; the gap is evidence for HPO) |
| 3. Methodology | `arch.pdf`; latent space; composite and cost-aware rewards; UCB1; island mode; shared-population mode; confirm before select |
| 4. Implementation | environment and repository; module table; experimental protocol (benchmark, statistics, pre-registered confirmations, real data) |
| 5. Results | accuracy table; per-task compute table with the replication and the correction note; ablations and final selection; real-data table; the Covertype swap and rollback; the NAS demonstration |
| 6. Justification | why a portfolio, a bandit, per-task statistics and pre-registration; edge cases |
| 7. Conclusion | conclusion, limitations, future scope |
| 8. Deliverables | repository, research paper (draft), docs site, EvoSynth-Bench; individual certifications: Shivam Kharat, Siddharth Ladda and Priyansh Narang — *Supervised Machine Learning in Python* (Udemy, 11 h); Kaushal Loya and Paarthu Reddy — *AI and Meta-Heuristics (Combinatorial Optimization) Python* (Udemy, 17.5 h) |

The deck follows the review template: it has no technical-enrichment slide; the individual Udemy certifications are listed in the report (§8). Images are looked up in `figures/`, `../` and `./`, so the deck builds both inside `paper/` and in the template's original folder layout.

---

## Quiz

**1.** What does the paper claim about EvoSynth's accuracy, and what does it not claim?

<details><summary>Answer</summary>

That it is statistically indistinguishable from the best single optimizer (DE) and from PSO, and significantly more accurate than Optuna TPE, random search, GA alone and NGOpt. It does not claim to beat DE, to match it on every task, or to choose the best optimizer per task.
</details>

**2.** What is the paper's main result, and why is it called a replicated result?

<details><summary>Answer</summary>

Against DE, cost-aware EvoSynth uses about a quarter less total training compute at the same accuracy (per-task ratio 0.77 on seeds 0–4). Because it was found after looking at the data, a decision rule was written down and DE and PSO were re-run on fresh seeds 5–9: the ratio was 0.73 (10 of 12 tasks, p = 0.034) with no significant score difference.
</details>

**3.** Name the four tables of the paper.

<details><summary>Answer</summary>

Table I, the 12 surrogate tasks; Table II, accuracy of the methods; Table III, compute per task against each method on both seed sets; Table IV, the real-data case study with one-thread search times.
</details>

**4.** Which figure replaced the panel-review architecture diagram, and what does it show?

<details><summary>Answer</summary>

The v3 figure `arch.pdf` (PNG: `arch_v3.png`), drawn in draw.io. It has four panels: search space and evaluation; the portfolio controller in both modes, islands in two tiers and the AMALGAM-style shared population; credit assignment with the composite and cost-aware rewards and the UCB1 bandit; and selection and output, ending with confirm before select, one refit and a held-out test score. The v2 figure (`arch.png`) and the panel-review diagram (`arch_legacy.png`) are kept.
</details>

**5.** What must be checked in the paper folder before the next submission?

<details><summary>Answer</summary>

That `approval.png` for that review is in `paper/figures/` (it changes for every review), that all three documents build on Overleaf (the compute table on slide 7 and the real-data table in the report are the most likely to overflow), that the Poker Hand DOI is correct, and that any number changed in `results_v3/` is also changed in `plans/paper-notes.md` and in all three documents.
</details>
