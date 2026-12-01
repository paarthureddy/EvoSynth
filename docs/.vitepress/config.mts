import { defineConfig } from "vitepress";

// docs/ is the master copy of the documentation. tools/sync_docs_site.py copies the pages into
// the website repository (evosynth-docs/) and writes its config from this file, replacing the
// base path and the logo. Edit here, not there.

const sidebar = [
  {
    text: "Getting Started",
    collapsed: false,
    items: [
      { text: "Introduction", link: "/guide/introduction" },
      { text: "Quick Start", link: "/guide/quick-start" },
      { text: "Installation", link: "/guide/installation" },
      { text: "Configuration", link: "/guide/configuration" },
      { text: "Commands", link: "/guide/commands" },
      { text: "FAQ", link: "/guide/faq" },
    ],
  },
  {
    text: "How EvoSynth Works",
    collapsed: false,
    items: [
      { text: "Architecture", link: "/concepts/architecture" },
      { text: "Search Space and Encoding", link: "/concepts/search-space" },
      { text: "Island Mode", link: "/concepts/island-mode" },
      { text: "Shared-Population Mode", link: "/concepts/shared-population" },
      { text: "UCB1 Bandit", link: "/concepts/bandit" },
      { text: "Composite Reward", link: "/concepts/composite-reward" },
      { text: "Selection and Final Model", link: "/concepts/selection" },
      { text: "Evaluation and Datasets", link: "/concepts/evaluation" },
    ],
  },
  {
    text: "Optimizers",
    collapsed: false,
    items: [
      { text: "Overview", link: "/algorithms/" },
      { text: "Genetic Algorithm", link: "/algorithms/genetic-algorithm" },
      { text: "Particle Swarm", link: "/algorithms/particle-swarm" },
      { text: "Differential Evolution", link: "/algorithms/differential-evolution" },
      { text: "CMA-ES", link: "/algorithms/cmaes" },
      { text: "Baselines", link: "/algorithms/baselines" },
    ],
  },
  {
    text: "Experiments and Results",
    collapsed: false,
    items: [
      { text: "Results at a Glance", link: "/results/" },
      { text: "Surrogate Benchmark", link: "/results/benchmark" },
      { text: "Real-Data Study", link: "/results/real-data" },
      { text: "Ablations and Replication", link: "/results/ablations" },
      { text: "Limitations", link: "/results/limitations" },
      { text: "Corrections and History", link: "/results/history" },
      { text: "Reproducing the Results", link: "/results/reproduce" },
    ],
  },
  {
    text: "Live Dashboard",
    collapsed: true,
    items: [
      { text: "Overview", link: "/dashboard/overview" },
      { text: "Reading the Metrics", link: "/dashboard/interpreting-data" },
      { text: "Event Stream (SSE)", link: "/dashboard/sse-protocol" },
    ],
  },
  {
    text: "API Reference",
    collapsed: true,
    items: [
      { text: "Controllers", link: "/reference/controller" },
      { text: "Evaluators", link: "/reference/evaluator" },
      { text: "Search Spaces", link: "/reference/search-space" },
      { text: "Benchmark Problems", link: "/reference/benchmarks" },
      { text: "Run Folders and Files", link: "/reference/run-files" },
      { text: "Settings Reference", link: "/reference/settings" },
    ],
  },
  {
    text: "Developer Guide",
    collapsed: true,
    items: [
      { text: "Project Layout", link: "/developer/project-layout" },
      { text: "Adding an Optimizer", link: "/developer/adding-optimizer" },
      { text: "Custom Evaluator", link: "/developer/custom-evaluator" },
      { text: "Testing and Contributing", link: "/developer/testing" },
    ],
  },
  {
    text: "Research",
    collapsed: true,
    items: [
      { text: "Comparison with AutoML Tools", link: "/research/comparative_analysis" },
      { text: "Publications and Citation", link: "/research/publications" },
    ],
  },
];

export default defineConfig({
  base: "/EvoSynth/",
  title: "EvoSynth",
  description:
    "Compute-efficient online selection among evolutionary optimizers for hyperparameter optimization",
  lastUpdated: true,
  cleanUrls: true,

  head: [["link", { rel: "icon", type: "image/png", href: "/EvoSynth/logo.png" }]],

  themeConfig: {
    siteTitle: "EvoSynth",
    logo: "/logo.png",

    nav: [
      { text: "Guide", link: "/guide/introduction", activeMatch: "/guide/" },
      { text: "How It Works", link: "/concepts/architecture", activeMatch: "/concepts/|/algorithms/" },
      { text: "Results", link: "/results/", activeMatch: "/results/" },
      { text: "Reference", link: "/reference/controller", activeMatch: "/reference/|/developer/|/dashboard/" },
      {
        text: "More",
        items: [
          { text: "Comparison with AutoML Tools", link: "/research/comparative_analysis" },
          { text: "Publications and Citation", link: "/research/publications" },
          { text: "Dataset (EvoSynth-Bench)", link: "https://doi.org/10.5281/zenodo.23645119" },
        ],
      },
    ],

    sidebar: {
      "/guide/": sidebar,
      "/concepts/": sidebar,
      "/algorithms/": sidebar,
      "/results/": sidebar,
      "/dashboard/": sidebar,
      "/reference/": sidebar,
      "/developer/": sidebar,
      "/research/": sidebar,
    },

    socialLinks: [{ icon: "github", link: "https://github.com/paarthureddy/EvoSynth" }],

    editLink: {
      pattern: "https://github.com/paarthureddy/EvoSynth/edit/main/docs/:path",
      text: "Edit this page on GitHub",
    },

    footer: {
      message: "EvoSynth: online selection among evolutionary optimizers for hyperparameter optimization. Code under the MIT licence.",
      copyright: "Group G002, Department of CSE, Amrita Vishwa Vidyapeetham",
    },

    search: { provider: "local" },

    outline: { level: [2, 3], label: "On this page" },
  },
});
