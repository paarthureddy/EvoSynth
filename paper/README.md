# Paper, report and presentation (Group G002)

| File | What it is |
|---|---|
| `paper.tex` | Conference paper (IEEEtran), v3: *EvoSynth: Compute-Efficient Online Selection Among Evolutionary Optimizers for HPO*. Main evidence: 12 YAHPO surrogate tasks × 5 seeds (+ fresh seeds 5–9 for the replication); real-data case study on Covertype, Adult, Poker Hand, HIGGS. Claims and their allowed wording: `../plans/paper-notes.md` (Phase 8.1). Figures `bench_cd.png` and `bench_anytime.png` are copies of `results_v3/summary/`. The v2 version is in git history (commit 16e9930 and earlier). |
| `report.tex` | Project Phase II (External Review) report in the Amrita format, including the individual certifications. |
| `slides.tex` | Review slides (Beamer), on the department's review template. |
| `figures/` | Images: `arch.png` (current architecture; source `arch_source.html`, rendered with headless Chrome), `arch_legacy.png` (the panel-review architecture), `logo.png`. Same images as `docs/public/`. |
| `links.md` | Dataset DOI, repository and documentation site. |
| `panel_review.pdf` | Slides as presented at the Panel Review (local only, git-ignored). |

Build from this folder with any LaTeX distribution (MiKTeX, TeX Live, Tectonic) or Overleaf:
`latexmk -pdf paper.tex`, `latexmk -pdf report.tex`, `latexmk -pdf slides.tex`.

**Missing figure:** `slides.tex` uses `approval.png`, which changes for every review and is not
kept in the repository. Put it into `figures/` (or next to `slides.tex`) before building the slides.

The report and slides still describe v2 until Phase 8.3. The paper's numbers come from `results_v3/` (handbook chapter 08b); the report's and slides' from `results/summary/` (seed 42); see [`handbook/08-results.md`](../handbook/08-results.md)
and [`handbook/10-paper.md`](../handbook/10-paper.md). The panel-review (v1) version of the paper is
in git history (tag `v1-panel-review`, local).
