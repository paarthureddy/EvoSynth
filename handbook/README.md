# EvoSynth — Project Handbook

*EvoSynth: Dynamic Multi-Armed Bandit Meta-Optimizer for Automated Model Selection and Hyperparameter Tuning* · Group G002, Capstone / Project Phase 2 (course 23CSE498), Department of CSE · Guide: Dr. Thangavelu S.

This folder describes the whole EvoSynth project: the problem, the idea, the design, the code, the experiments and the results. It is written so that someone can understand, explain, reproduce or rebuild the project from these files alone.

**Start with [01-overview.md](01-overview.md).** It states the problem, explains how EvoSynth works, summarises the results, and lists every chapter with reading paths.

## Reading it as one page

The chapters are also built into a single HTML page with a chapter sidebar, in two editions:

| Edition | File | Contents |
|---|---|---|
| Full | `evosynth-handbook.html` | Every chapter, including the end-of-chapter quizzes and the review-preparation chapter (13) |
| Faculty | `evosynth-handbook-faculty.html` | The same chapters without the review-preparation material and the quizzes, for sharing with faculty |

Build both with:

```bash
cd handbook/htmlbuild && npm install && npm run build
```

The HTML files are generated and not committed. Passages that appear only in the full edition are marked in the markdown with `<!-- team-only -->` … `<!-- /team-only -->`.

## Other files

| Path | Contents |
|---|---|
| `run-walkthrough.html` | An interactive, animated walkthrough of one run in 20 steps; open it in a browser. |
| `figures/` | The handbook's figures, the project logo, and `make_figures.py` / `make_results_figures.py`, which regenerate them. |
| `templates/08b-results-v3.src.md` | The text of chapter 08b; `tools/make_results_v3_chapter.py` fills in its tables from `results_v3/`. |
| `htmlbuild/` | The HTML builder (`build.mjs`) and the page template. |
