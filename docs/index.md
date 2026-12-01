---
layout: home

hero:
  name: "EvoSynth"
  text: "Online Selection Among Evolutionary Optimizers"
  tagline: "As accurate as the best single optimizer, without knowing in advance which one it is, and with about a quarter less training compute"
  image:
    src: /logo.png
    alt: EvoSynth Logo
  actions:
    - theme: brand
      text: Get Started
      link: /guide/introduction
    - theme: alt
      text: Results
      link: /guide/results
    - theme: alt
      text: GitHub
      link: https://github.com/paarthureddy/EvoSynth

features:
  - icon: 🎯
    title: UCB1 Bandit over Four Optimizers
    details: GA, PSO, DE and CMA-ES search the same space; a UCB1 bandit moves the evaluation budget online to whichever is making progress.
  - icon: 🧬
    title: Islands or a Shared Population
    details: The optimizers either compete on islands in two tiers, with promotion, swaps and rollback, or create offspring from one shared population, AMALGAM-style.
  - icon: 💰
    title: Cost-Aware Reward
    details: An optional reward divides each optimizer's progress by its relative cost per evaluation, so cheaper progress ranks higher.
  - icon: ✅
    title: Confirm Before Select
    details: The five best configurations are re-scored with 5-fold cross-validation before the final pick, guarding against overtuning on noisy scores.
  - icon: 📊
    title: Measured, Not Claimed
    details: 12 benchmark tasks × 5 seeds × 18 methods, per-task statistics, a pre-registered replication, and a real-data case study on four datasets.
  - icon: 🔭
    title: Glass-Box Observability
    details: Every promotion, swap, rollback and share decision is logged and streamed live to a React dashboard.
---
