# Paper, report and presentation (Group G002)

| File | What it is |
|---|---|
| `paper.tex` | Conference paper (IEEEtran), v3: *EvoSynth: Compute-Efficient Online Selection Among Evolutionary Optimizers for HPO*. Main evidence: 12 YAHPO surrogate tasks × 5 seeds (+ fresh seeds 5–9 for the replication); real-data case study on Covertype, Adult, Poker Hand, HIGGS. Claims and their allowed wording: `../plans/paper-notes.md` (Phase 8.1). Figures `bench_cd.png` and `bench_anytime.png` are copies of `results_v3/summary/`. The v2 version is in git history (commit 16e9930 and earlier). |
| `report.tex` | Project Phase II (External Review) report in the Amrita format, v3 results, including the individual certifications. |
| `slides.tex` | Review slides (Beamer), on the department's review template, v3 results (13 frames; references: the 10 recent papers only). |
| `figures/` | Images: `arch.pdf` (v3 architecture used by the paper, report and slides; editable source `arch.drawio`, made with the draw.io connector; `arch_v3.png` is a 3x PNG of it), `arch.png` (v2 architecture; source `arch_source.html`, rendered with headless Chrome), `arch_legacy.png` (the panel-review architecture), `logo.png`. Same images as `docs/public/`. |
| `links.md` | Dataset DOI, repository and documentation site. |
| `panel_review.pdf` | Slides as presented at the Panel Review (local only, git-ignored). |

Build from this folder with any LaTeX distribution (MiKTeX, TeX Live, Tectonic) or Overleaf:
`latexmk -pdf paper.tex`, `latexmk -pdf report.tex`, `latexmk -pdf slides.tex`.

**Missing figure:** `slides.tex` uses `approval.png`, which changes for every review and is not
kept in the repository. Put it into `figures/` (or next to `slides.tex`) before building the slides.

All three describe v3, with the same claims and numbers, from `results_v3/` (handbook chapter 08b; claim wording in `../plans/paper-notes.md`). The v2 versions (Covertype and Adult, seed 42, `results/summary/`) are in git history up to commit e8bc596 for the report and slides; see also [`handbook/08-results.md`](../handbook/08-results.md)
and [`handbook/10-paper.md`](../handbook/10-paper.md). The panel-review (v1) version of the paper is
in git history (tag `v1-panel-review`, local).
