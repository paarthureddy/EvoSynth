"""
Shared-population variant of EvoSynth (to-do plan 4.4; the faculty's objections 2 and 3).

Instead of islands and tiers, ONE population of N individuals is shared by all four algorithms,
in the style of AMALGAM (Vrugt and Robinson, PNAS 2007):

  1. N random individuals are evaluated: the shared population P.
  2. Every generation, N offspring are created. The UCB1 bandit splits them among GA, PSO, DE and
     CMA-ES; each algorithm gets at least min_share · N.
  3. Every algorithm creates its offspring FROM THE SAME population P:
       GA      tournament selection, arithmetic crossover, Gaussian mutation ([optimizers.ga])
       DE      rand/1/bin, base / difference vectors and targets drawn from P ([optimizers.de])
       PSO     each individual carries a velocity and a personal best; the global best is P's best;
               a child inherits the updated velocity and personal best of its parent ([optimizers.pso])
       CMA-ES  mean and covariance re-estimated each generation from the best half of P by weighted
               recombination (rank-mu update, blended with the previous covariance), then sampled
  4. Parents and offspring are merged and the best N survive ((mu + lambda) selection).
  5. Credit (AMALGAM's "reproductive success"): an algorithm's reward is the share of its offspring
     that survived into the next population. The bandit scores each algorithm by an exponentially
     weighted mean of its rewards plus the UCB1 bonus c·sqrt(ln N_evals / n_algo), and the next
     generation's shares are proportional to those scores. With [bandit] reward =
     "composite_per_cost" the reward is divided by the algorithm's relative cost per evaluation.

Same budget, evaluator interface, population.csv logging, confirm-before-select and result fields as
the island model, so the two can be compared directly. The composite score and the tier settings are
not used in this mode ([composite] normalisation does not apply).

Settings: [engine] population_mode = "shared", pop_size, budget; [shared] min_share, reward_memory;
[bandit] c, reward; [optimizers.*].
"""
import time

import numpy as np

from evosynth.config import get_settings
from evosynth.engine.controller import DynamicOptimizer, _header, _sep
from evosynth.optimizers.de import DifferentialEvolution
from evosynth.optimizers.ga import GeneticAlgorithm
from evosynth.seeding import stream

ALGOS = ("GA", "PSO", "DE", "CMAES")


class SharedPopulationController(DynamicOptimizer):
    def __init__(self, search_space, evaluator, budget=None, pop_size=None, max_workers=None,
                 population_csv=None, **_ignored):
        super().__init__(search_space, evaluator, budget=budget, pop_size=pop_size,
                         max_workers=max_workers, population_csv=population_csv)
        cfg = get_settings()
        self.min_share = cfg.shared.min_share
        self.reward_memory = cfg.shared.reward_memory
        self.pso = cfg.optimizers.pso
        self.dims = len(list(self.space.keys()))
        self.rng = stream("engine", "shared")
        # GA and DE operators reused as-is on the shared population (their populations are set to P)
        self._ga = GeneticAlgorithm(self.space, self.pop_size, rng=stream("engine", "shared", "GA"))
        self._de = DifferentialEvolution(self.space, self.pop_size, rng=stream("engine", "shared", "DE"))
        self._rng_pso = stream("engine", "shared", "PSO")
        self._pso_cursor = 0                             # PSO parents taken round-robin over P
        self._rng_cma = stream("engine", "shared", "CMAES")
        self._cma_C = None
        self.reward = {a: None for a in ALGOS}           # exponentially weighted reward per algorithm
        self.shares_history = []

    # ------------------------------------------------------------------ operators
    def _offspring_ga(self, P, n):
        self._ga.population = list(P)
        return [("GA", v, None) for v in self._ga.ask(n)]

    def _offspring_de(self, P, n):
        self._de.population = list(P)
        return [("DE", v, None) for v in self._de.ask(n)]

    def _offspring_pso(self, P, n):
        p = self.pso
        gbest = P[0].vector
        out = []
        for _ in range(n):
            parent = P[self._pso_cursor % len(P)]
            self._pso_cursor += 1
            vel = getattr(parent, "velocity", None)
            if vel is None:
                vel = self._rng_pso.uniform(-p.init_velocity, p.init_velocity, self.dims)
            pbest = getattr(parent, "pbest_pos", parent.vector)
            r1, r2 = self._rng_pso.random(self.dims), self._rng_pso.random(self.dims)
            new_vel = p.w * vel + p.c1 * r1 * (pbest - parent.vector) + p.c2 * r2 * (gbest - parent.vector)
            pos = np.clip(parent.vector + new_vel, 0.0, 1.0)
            out.append(("PSO", pos, {"velocity": new_vel, "parent": parent}))
        return out

    def _offspring_cma(self, P, n):
        mu = max(2, len(P) // 2)
        elite = np.array([ind.vector for ind in P[:mu]])
        w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
        w /= w.sum()
        mean = w @ elite
        d = elite - mean
        C_mu = (d * w[:, None]).T @ d
        mu_eff = 1.0 / np.sum(w ** 2)
        c_mu = min(1.0, mu_eff / (self.dims ** 2 / 2 + mu_eff))           # learning rate of the rank-mu update
        self._cma_C = C_mu if self._cma_C is None else (1 - c_mu) * self._cma_C + c_mu * C_mu
        C = self._cma_C + 1e-8 * np.eye(self.dims)
        try:
            L = np.linalg.cholesky(C)
        except np.linalg.LinAlgError:
            L = np.diag(np.sqrt(np.clip(np.diag(C), 1e-8, None)))
        z = self._rng_cma.standard_normal((n, self.dims))
        return [("CMAES", np.clip(mean + L @ zi, 0.0, 1.0), None) for zi in z]

    # ------------------------------------------------------------------ shares
    def _shares(self, n):
        n_min = max(1, int(round(self.min_share * n)))
        free = max(0, n - n_min * len(ALGOS))
        scores = {}
        for a in ALGOS:
            r = self.reward[a] if self.reward[a] is not None else 0.5          # uninformed start
            scores[a] = max(1e-6, r + self.bandit.bonus(self.algo_evals[a], max(1, self.evals_used)))
        total = sum(scores.values())
        raw = {a: free * scores[a] / total for a in ALGOS}
        shares = {a: n_min + int(np.floor(raw[a])) for a in ALGOS}
        left = n - sum(shares.values())
        for a in sorted(ALGOS, key=lambda a: raw[a] - np.floor(raw[a]), reverse=True)[:left]:
            shares[a] += 1
        return shares, scores

    # ------------------------------------------------------------------ run
    def run(self):
        start = time.time()
        print(_sep())
        print(_header(f"EVOSYNTH SHARED POPULATION (N={self.pop_size}, budget {self.budget})"))
        print(_sep())
        P = self._initialize_population(self.dims)                # best first
        gen = 0
        print(f"\n  {'Gen':>4}  {'GA':>4} {'PSO':>4} {'DE':>4} {'CMA':>4}  {'Best':>8}  {'Budget':>11}")
        while self.evals_used < self.budget:
            gen += 1
            n = min(self.pop_size, self.budget - self.evals_used)
            shares, scores = self._shares(n)
            prev_best = P[0].fitness
            proposals = (self._offspring_ga(P, shares["GA"]) + self._offspring_pso(P, shares["PSO"])
                         + self._offspring_de(P, shares["DE"]) + self._offspring_cma(P, shares["CMAES"]))
            children = []
            for algo in ALGOS:
                batch = [x for x in proposals if x[0] == algo]
                if not batch:
                    continue
                inds = self._evaluate_batch([v for _, v, _ in batch], f"S_{algo}")
                for ind, (_, _, extra) in zip(inds, batch):
                    if extra is not None:                         # PSO memory travels with the child
                        parent = extra["parent"]
                        ind.velocity = extra["velocity"]
                        pb_pos = getattr(parent, "pbest_pos", parent.vector)
                        pb_score = getattr(parent, "pbest_score", parent.fitness)
                        if ind.fitness > pb_score:
                            ind.pbest_pos, ind.pbest_score = np.copy(ind.vector), ind.fitness
                        else:
                            ind.pbest_pos, ind.pbest_score = pb_pos, pb_score
                children.extend(inds)
            if not children:
                break
            merged = sorted(P + children, key=lambda i: i.fitness, reverse=True)
            P = merged[:self.pop_size]
            survivors = {id(i) for i in P}
            costs = {a: [] for a in ALGOS}
            rates = {}
            for a in ALGOS:
                mine = [c for c in children if c.source_algorithm == f"S_{a}"]
                costs[a] = [getattr(c, "cost", None) if getattr(c, "cost", None) is not None else c.eval_seconds
                            for c in mine]
                rates[a] = (sum(id(c) in survivors for c in mine) / len(mine)) if mine else None
            if self.reward_mode == "composite_per_cost":
                means = {a: float(np.mean(costs[a])) for a in ALGOS if costs[a]}
                avg = float(np.mean([v for v in means.values() if v > 0])) if any(v > 0 for v in means.values()) else 0
                for a in ALGOS:
                    if rates[a] is not None and avg > 0 and means.get(a, 0) > 0:
                        rates[a] /= min(4.0, max(0.25, means[a] / avg))
            for a in ALGOS:
                if rates[a] is None:
                    continue
                m = self.reward_memory
                self.reward[a] = rates[a] if self.reward[a] is None else m * self.reward[a] + (1 - m) * rates[a]
                self.bandit.update(a, rates[a])
            self.shares_history.append({"gen": gen, "evals": self.evals_used, "shares": shares,
                                        "survival": rates, "score": scores})
            self.scoring_history.append({"evals": self.evals_used,
                                         "islands": {f"S_{a}": {"share": shares[a], "survival": rates[a],
                                                                "ucb": scores[a]} for a in ALGOS}})
            self._switch({"action": "Shares", "algo": "System",
                          "details": " ".join(f"{a}:{shares[a]}" for a in ALGOS)})
            flag = " <-- NEW BEST" if P[0].fitness > prev_best else ""
            print(f"  {gen:>4}  {shares['GA']:>4} {shares['PSO']:>4} {shares['DE']:>4} {shares['CMAES']:>4}  "
                  f"{P[0].fitness:>7.2f}%  {self.evals_used:>4}/{self.budget}{flag}")
            self.reporter.emit("progress", {"evals": self.evals_used, "budget": self.budget})

        self.population = P
        print(f"\n  [SHARED] {gen} generations in {time.time() - start:.1f}s; best {self.best_individual.fitness:.4f}% "
              f"by {self.best_individual.source_algorithm}")
        return self.best_individual


def make_controller(search_space, evaluator, **kwargs):
    """The controller chosen by [engine] population_mode: islands (DynamicOptimizer) or shared."""
    if get_settings().engine.population_mode == "shared":
        return SharedPopulationController(search_space, evaluator, **kwargs)
    return DynamicOptimizer(search_space, evaluator, **kwargs)
