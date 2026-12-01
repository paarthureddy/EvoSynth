---
layout: home

hero:
  name: "EvoSynth"
  text: "Online Selection Among Evolutionary Optimizers"
  tagline: "GA, PSO, DE and CMA-ES tune the same model while a UCB1 bandit moves the budget to whichever is making progress. As accurate as the best single optimizer, without knowing in advance which one it is, and with about a quarter less training compute."
  image:
    src: /logo.png
    alt: EvoSynth logo
  actions:
    - theme: brand
      text: Get Started
      link: /guide/introduction
    - theme: alt
      text: Quick Start
      link: /guide/quick-start
    - theme: alt
      text: Results
      link: /results/
    - theme: alt
      text: GitHub
      link: https://github.com/paarthureddy/EvoSynth

features:
  - icon: 🎯
    title: A Bandit over Four Optimizers
    details: GA, PSO, DE and CMA-ES search one shared encoding of the hyperparameters. A UCB1 bandit, fed with a five-part composite reward, moves the evaluation budget during the run.
    link: /concepts/bandit
    linkText: How credit is assigned
  - icon: 🧬
    title: Islands or One Shared Population
    details: The optimizers either compete on islands in two tiers, with promotion, swaps, rollback and elite exchange, or create offspring from one shared population, AMALGAM-style.
    link: /concepts/island-mode
    linkText: The two controller modes
  - icon: 💰
    title: Cost-Aware Reward
    details: Optionally, each optimizer's reward is divided by its relative cost per evaluation, so cheap progress ranks higher. This is the setting that saves compute against DE.
    link: /concepts/bandit#the-cost-aware-reward
    linkText: The cost-aware reward
  - icon: ✅
    title: Confirm Before Select
    details: The five best configurations are re-scored with 5-fold cross-validation before the final pick, then refitted once and scored once on held-out rows.
    link: /concepts/selection
    linkText: Selection and the final model
  - icon: 📊
    title: Measured, with Corrections Shown
    details: 12 benchmark tasks × 5 seeds × 18 methods, per-task statistics, a pre-registered replication on fresh seeds, a real-data study, and a public record of every claim that was corrected.
    link: /results/
    linkText: See the results
  - icon: 🔭
    title: Glass-Box Telemetry
    details: Every promotion, swap, rollback, injection and share decision is logged to the run folder and streamed live to a React dashboard.
    link: /dashboard/overview
    linkText: The dashboard
---

## At a glance

| | |
|---|---|
| **Question** | Hyperparameter optimizers differ, and by the No Free Lunch theorem none is best on every problem. Can a portfolio that picks among them while it runs match the best one without knowing it in advance, and does it save anything? |
| **Accuracy** | Statistically level with the best single optimizers (DE and PSO) on 12 surrogate benchmark tasks; significantly better than Optuna TPE, random search, GA alone and Nevergrad's NGOpt. |
| **Compute** | With the cost-aware reward, 0.77× DE's total training compute at the same score (lower on 11 of 12 tasks, p = 0.002); 0.73× on fresh seeds under a rule fixed before running (10 of 12, p = 0.034). |
| **Not shown** | No wall-clock win at equal parallelism, no advantage over PSO alone, and no per-task choice better than always running DE. See [Limitations](/results/limitations). |
| **Data and runs** | Every run record, trajectory and summary table is published as [EvoSynth-Bench v3.0.0](https://doi.org/10.5281/zenodo.24728489) on Zenodo. |

## Where to start

| If you want to… | Read |
|---|---|
| Understand the idea in five minutes | [Introduction](/guide/introduction) |
| Run it on your machine | [Quick Start](/guide/quick-start), then [Installation](/guide/installation) |
| See how the engine decides | [Architecture](/concepts/architecture) → [Island Mode](/concepts/island-mode) → [UCB1 Bandit](/concepts/bandit) |
| Check the evidence | [Results at a Glance](/results/) → [Surrogate Benchmark](/results/benchmark) → [Corrections and History](/results/history) |
| Use it as a library or extend it | [Controllers](/reference/controller), [Custom Evaluator](/developer/custom-evaluator), [Adding an Optimizer](/developer/adding-optimizer) |
| Cite it | [Publications and Citation](/research/publications) |
