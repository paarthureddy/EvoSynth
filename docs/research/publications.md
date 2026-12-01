# Publications and Citation

## Documents

| Document | What it is | Source |
|---|---|---|
| **Paper** | *EvoSynth: Compute-Efficient Online Selection Among Evolutionary Optimizers for Hyperparameter Optimization*, IEEE conference format (draft). Main evidence: the surrogate benchmark and its replication; real-data case study | [`paper/paper.tex`](https://github.com/paarthureddy/EvoSynth/blob/main/paper/paper.tex) |
| **Project report** | Project Phase II report, with the full method, implementation, results and the correction notes | [`paper/report.tex`](https://github.com/paarthureddy/EvoSynth/blob/main/paper/report.tex) |
| **Slides** | Review presentation (Beamer, 13 frames) | [`paper/slides.tex`](https://github.com/paarthureddy/EvoSynth/blob/main/paper/slides.tex) |
| **Architecture figure** | Vector PDF and editable draw.io source | [`paper/figures/`](https://github.com/paarthureddy/EvoSynth/tree/main/paper/figures) |

Build any of them with `latexmk -pdf <file>.tex` inside `paper/`, or upload the folder to Overleaf. All three report the same claims with the same numbers, from `results_v3/`.

## Data and code

| Resource | Link |
|---|---|
| Code (MIT licence) | [github.com/paarthureddy/EvoSynth](https://github.com/paarthureddy/EvoSynth) |
| Dataset: EvoSynth-Bench, all versions | [doi.org/10.5281/zenodo.23645119](https://doi.org/10.5281/zenodo.23645119) |
| EvoSynth-Bench v3.0.0: every v3 run | [doi.org/10.5281/zenodo.24728489](https://doi.org/10.5281/zenodo.24728489) |
| Dataset repository | [github.com/laddasiddharth/EvoSynth-Bench](https://github.com/laddasiddharth/EvoSynth-Bench) |
| Documentation | This site |

## Citing

The dataset and run records:

```bibtex
@dataset{evosynth_bench_2026,
  author    = {Loya, Kaushal and Ladda, Siddharth and Reddy, Paarthu and Narang, Priyansh and Kharat, Shivam},
  title     = {EvoSynth-Bench: Benchmark Splits and Results for AutoML Meta-Optimizers},
  year      = {2026},
  publisher = {Zenodo},
  version   = {v3.0.0},
  doi       = {10.5281/zenodo.24728489},
  url       = {https://doi.org/10.5281/zenodo.24728489}
}
```

The software:

```bibtex
@software{evosynth_2026,
  author = {Kharat, Shivam and Ladda, Siddharth and Loya, Kaushal and Reddy, Paarthu and Narang, Priyansh},
  title  = {EvoSynth: Compute-Efficient Online Selection Among Evolutionary Optimizers for Hyperparameter Optimization},
  year   = {2026},
  url    = {https://github.com/paarthureddy/EvoSynth}
}
```

## Key references

| Topic | Reference |
|---|---|
| No Free Lunch | Wolpert & Macready, 1997 |
| UCB1 | Auer, Cesa-Bianchi & Fischer, 2002 |
| Algorithm portfolios | Peng, Tang, Chen & Yao, 2010 (PAP); Vrugt & Robinson, 2007 (AMALGAM) |
| Optimizer selection | Meunier et al., 2022 (NGOpt); Guo et al., 2024 (RL-DAS) |
| Optimizers | Kennedy & Eberhart, 1995 (PSO); Storn & Price, 1997 (DE); Hansen & Ostermeier, 2001 (CMA-ES) |
| Baselines | Bergstra & Bengio, 2012 (random search); Bergstra et al., 2011 and Akiba et al., 2019 (TPE, Optuna); Wang et al., 2021 (FLAML) |
| Benchmark | Pfisterer et al., 2022 (YAHPO Gym); Binder, Pfisterer & Bischl, 2020 (rbv2 data) |
| Statistics | Demšar, 2006 (comparing classifiers over many datasets); Hansen et al., 2021 (COCO, expected running time) |
| Overtuning | Schneider et al., 2025 (overtuning in HPO) |

The paper and report list every reference in full.

## Team

Group G002, Department of Computer Science and Engineering, Amrita School of Computing, Amrita Vishwa Vidyapeetham: Shivam Kharat, Siddharth Ladda, Kaushal Loya, Paarthu Reddy and Priyansh Narang.
