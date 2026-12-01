# 04 — The Four Optimizers

All optimizers live in `src/evosynth/optimizers/`; their constants are in `settings/optimizers.toml`. They operate **only** on latent vectors in `[0,1]^d` and never see real hyperparameter values.

---

## 1. The ask/tell contract (`base.py`)

```mermaid
sequenceDiagram
    participant C as Controller
    participant O as Optimizer (e.g. PSO)
    participant E as Evaluator
    C->>O: tell(seed island)  (first call seeds it)
    loop each iteration
        C->>O: ask(n)
        O-->>C: n vectors in [0,1]^d
        C->>E: evaluate each (parallel)
        E-->>C: scores
        C->>O: tell(individuals with fitness)
    end
    C->>O: inject(elites or random members)
```

```python
class BaseOptimizer:
    def __init__(self, search_space, pop_size, rng=None):
        self.search_space = search_space
        self.pop_size = pop_size
        self.rng = rng or stream("optimizer", ClassName)   # own seeded generator (v2)
        self.dimensions = len(search_space.get_hyperparameters())
        self.population = []          # list[Individual], kept sorted best-first by subclasses

    def ask(self, num_samples):       # -> list[np.ndarray] in [0,1]^d
        raise NotImplementedError

    def tell(self, evaluated_individuals):   # Individuals with .fitness set
        raise NotImplementedError

    def inject(self, individuals):    # replace the worst members with evaluated individuals
        ...                           # (subclasses with search state override it)
```

The controller relies on four things:

1. `ask(n)` returns `n` vectors.
2. `tell(list)` absorbs evaluated individuals. **The first `tell` is used to seed the optimizer** with an existing population: the T1 seeds, or T1 + reserve for T2, or the swap populations.
3. `.population` holds the current island, sorted best-first and truncated to `pop_size`.
4. `.pop_size` is the island size. In Tier 2, `ask(opt.pop_size)` is called each iteration.
5. `inject(list)` places already-evaluated individuals (random injection, elite sharing) and keeps the optimizer's own state consistent.

All randomness comes from `self.rng`; the controller passes each optimizer its own generator, so runs are reproducible from `run.seed`.

Fitness is **maximised** (accuracy in %).

---

## 2. Genetic Algorithm (`ga.py`)

| Item | Implementation |
|---|---|
| Constructor | `GeneticAlgorithm(space, pop_size, mutation_rate=0.1)` |
| Cold start | If the population has fewer than 2 members, `ask` returns uniform random vectors |
| Parent selection | Binary tournament, done twice: sample 2 random members and keep the fitter one as p1; repeat for p2 |
| Crossover | Continuous arithmetic crossover with a per-gene random weight: `alpha ~ U(0,1)^d`, `child = alpha·p1 + (1−alpha)·p2` |
| Mutation | Each gene independently, with probability 0.1, gets `N(0, 0.1)` noise added |
| Bounds | `np.clip(child, 0, 1)` |
| Survivor selection (`tell`) | (μ+λ) elitism: append the evaluated offspring to the population, sort by fitness, keep the top `pop_size` |

**Character:** global exploration by blending parents, with light Gaussian mutation. Strong elitism means the best individual is never lost.

---

## 3. Particle Swarm Optimization (`pso.py`)

| Item | Implementation |
|---|---|
| Constants | Inertia `w = 0.5`, cognitive `c1 = 1.5`, social `c2 = 1.5` |
| Particle state | `pos`, `vel`, `pbest_pos`, `pbest_score`. The swarm holds `gbest_pos` and `gbest_score`. |
| Seeding | The first `tell` (while there are no particles) only stores the individuals in `self.population`. On the first `ask`, `_seed_particles_from_population()` turns each stored individual into a particle (its position is the vector, its pbest is its fitness, its velocity is `U(−0.1, 0.1)`). It then pads with random particles up to `pop_size` and sets gbest from the seeds. |
| First `ask` after seeding | Already **moves** the particles (velocity update), so no evaluation is spent re-scoring the seeds (a v2 correction). |
| Velocity update | `v ← w·v + c1·r1·(pbest − x) + c2·r2·(gbest − x)`, with `r1, r2 ~ U(0,1)^d` |
| Position update | `x ← clip(x + v, 0, 1)`. Velocity is not clamped. |
| Particle indexing | Round-robin: a cursor moves to the next particle on every proposal, so all particles move even when `n` is smaller than the swarm. `ask` records which particle proposed each vector. |
| `tell` | Maps each evaluated individual back to the particle that proposed it: sets `pos` to the evaluated vector and updates pbest and gbest on improvement. Then merges into `self.population`, sorts, and truncates to `pop_size`. |
| `inject` | Resets the worst particles (lowest pbest) to the injected positions with new velocities, and updates gbest if a newcomer beats it. |
| Pure cold start | With no seed population, it creates `pop_size` random particles |

**Character:** fast, momentum-driven convergence towards the personal and global bests. It is the most exploitative optimizer and the most prone to collapse on noisy landscapes.

---

## 4. Differential Evolution (`de.py`)

| Item | Implementation |
|---|---|
| Constants | Mutation factor `F = 0.8`, crossover rate `CR = 0.7` |
| Cold start | With fewer than 3 population members, returns random vectors |
| Strategy | **DE/rand/1/bin** |
| Target vector | `x_i = population[i % pop_len]`, cycling through the population |
| Donor | Choose 3 distinct indices `a, b, c ≠ i`. If fewer than 3 candidates exist, sample with replacement. Then `v = clip(a + F·(b − c), 0, 1)`. |
| Crossover | Binomial: `u = copy(x_i)`. For each gene j, `u_j = v_j` if `rand < CR` or `j == j_rand` (one gene is guaranteed to come from the donor). |
| Target choice | Round-robin over the population, so asking for fewer trials than `pop_size` still covers every member over successive asks. |
| Selection (`tell`) | **One-to-one** (classic DE): each trial replaces only its own target, when its fitness is at least as good (a v2 correction). The seeding `tell` (no pending trials) keeps the best `pop_size`. |

**Character:** robust exploration by vector differences that scale naturally with the population's spread: large steps while the population is spread out, fine steps once it converges.

---

## 5. CMA-ES (`cmaes.py`)

Wraps the `cma` library's `CMAEvolutionStrategy`.

| Item | Implementation |
|---|---|
| Lazy initialisation | Happens on the first `ask`. The mean is the population mean if a seed population exists, else `0.5·1`. |
| Settings | `sigma0 = 0.25`, `bounds = [0, 1]`, `popsize = max(4, pop_size)`, `verbose = −9`, `randn` = the optimizer's own generator (so `cma` never reseeds NumPy from the clock) |
| `ask(n)` | Draws from a buffer (`pending_solutions`). When the buffer is empty it calls `es.ask()` for a full generation, then hands out vectors one at a time. Results are clipped to `[0, 1]`. |
| `tell` | Buffers `(vector, −fitness)` pairs (CMA-ES minimises), but only for solutions sampled from the current distribution. Once a full generation is in, it calls `es.tell` exactly once for that generation. A numerical failure is printed and the distribution restarts around the population mean (`n_restarts`). |
| Seed handling | The seeding `tell` occurs before `es` exists, so the seeds only join `self.population`; their mean becomes the distribution's mean. They are never reported to `cma`. (In v1 they were, together with the first generation, which made `cma` refuse most updates; the error was swallowed.) |
| `inject` | Replaces the worst members and restarts the distribution around the new population. |
| Population tracking | Merge, sort, keep the top `pop_size`. This is used for scoring, sharing and injection. |

**Character:** adapts a full covariance matrix over the d latent dimensions, which suits fine-tuning correlated continuous parameters. (In the v1 runs CMA-ES was credited with the Covertype 300 and 500 winners, but its distribution was rarely updated then; see [08-results.md](08-results.md) for the re-run.)

---

## 6. Side-by-side

| | GA | PSO | DE | CMA-ES |
|---|---|---|---|---|
| Family | Evolutionary | Swarm | Evolutionary (vector differences) | Evolution strategy |
| Key constants | mutation p = 0.1, σ = 0.1 | w = 0.5, c1 = c2 = 1.5 | F = 0.8, CR = 0.7 | σ0 = 0.25 |
| Uses fitness ranks | Tournament (size 2) | pbest / gbest | Trial vs own target | Weighted recombination (inside `cma`) |
| Memory across iterations | Population | Particles (pos, vel, pbest) + gbest | Population | Mean, covariance, step size |
| Warm start from seeds | Yes (population) | Yes (particles built from seeds, moved on the first step) | Yes (population) | Yes (mean = seed mean) |
| Survivor selection | (μ+λ) | Particle replacement + tracked top population | One-to-one | CMA update + tracked top population |
| Typical role | Broad exploration | Fast exploitation | Robust exploration | Fine-tuning correlated dimensions |

The "NFL" summary of each optimizer used in the v1 review presentation: GA explores globally but converges slowly; PSO accelerates quickly but converges prematurely; DE navigates robustly but is sensitive to diversity collapse; CMA-ES handles ill-conditioned problems well but is heavier.

---

## 7. Adding a new optimizer

1. Create `src/evosynth/optimizers/my_opt.py` (constants in `settings/optimizers.toml`) with a subclass of `BaseOptimizer` that implements `ask(n)` and `tell(inds)`:
   - keep `self.population` sorted best-first and truncated to `self.pop_size`;
   - treat the first `tell` as a seed population;
   - always return vectors clipped to `[0, 1]`;
   - draw all randomness from `self.rng`;
   - override `inject` if the optimizer has state beyond `self.population`.
2. Export it in `optimizers/__init__.py`.
3. In `controller.py`:
   - import it and add a branch to `_make_optimizer`, e.g. `if algo_key == 'MYOPT': return MyOpt(space, pop_size, rng=rng)`;
   - add `'MYOPT'` to `self.algo_evals`, `self.cooldowns` and `self._algo_stats`.
4. **Watch the structural assumptions.** The current tier logic hard-codes four families:
   - the Step 2 `seeds` dict splits Tier 1 into **4** slices;
   - Step 4 promotes exactly 2 and keeps exactly 2.

   A fifth optimizer therefore needs the split (`t1_count // 4` and the seeds dict) and the `top2` / `bot2` logic generalised.

---

## 8. Nevergrad baselines (`optimizers/external.py`, v3)

These are **baselines**, not members of EvoSynth's portfolio. They answer two review questions: is EvoSynth's own GA / PSO / DE / CMA-ES as good as a standard library's, and is a bandit portfolio better than an existing optimizer *selector*? They come from Nevergrad, Meta's gradient-free optimization library, and run over exactly the same search space, evaluator, decoder and budget as EvoSynth.

| Method (folder name) | Nevergrad optimizer | What it is |
|---|---|---|
| `ng_ngopt` | NGOpt | Nevergrad's optimizer selector: it picks an algorithm from the dimension, budget and variable types, with rules derived from massive benchmarking (Meunier et al. 2022). The closest existing method to EvoSynth's idea |
| `ng_de` | TwoPointsDE | Nevergrad's differential evolution |
| `ng_pso` | PSO | Nevergrad's particle swarm |
| `ng_cma` | CMA | Nevergrad's CMA-ES, through the same `cma` package EvoSynth uses |

**Two parametrizations** (`[optimizers.nevergrad] parametrization`):
- **`typed` (default):** Nevergrad sees each hyperparameter with its real type: a choice, a log-scale or linear range, an integer. Every candidate is encoded back into the latent vector in [0,1]^d that decodes to it, so the evaluator and decoder are unchanged. This lets NGOpt choose its algorithm from the true variable types.
- **`array`:** Nevergrad sees the plain [0,1]^d array that EvoSynth sees. The v3 pilot used it, and NGOpt then picked COBYLA, a local method, on the 39-dimensional space and did poorly. That is why `typed` became the default. Typed is not better everywhere (NGOpt was worse on the `ranger` tasks with it, CMA better), so the main study ran both, as `ng_*` and `ng_*__array`.

**Two compatibility shims.** Nevergrad 1.0.12 needs two fixes with numpy 2.4: its MetaModel calls `float()` on a one-element array, which is patched; and its COBYLA wrapper leaves a messaging thread running, so the wrapper's `close()` stops it, or the process would hang at exit.

**What they did on the benchmark** ([08b](08b-results-v3.md), Table A1): EvoSynth was significantly more accurate than NGOpt (both parametrizations), Nevergrad's PSO, and its CMA with plain vectors; it was not significantly different from Nevergrad's DE (either parametrization) or from its CMA with the typed parametrization. EvoSynth's own DE alone had the best mean rank of all 18 methods, ahead of Nevergrad's DE, so the portfolio's members are competitive implementations.

**Commands.** `evosynth bench --methods ng_ngopt,ng_de,ng_pso,ng_cma` on the surrogate benchmark; `evosynth baselines --test ngopt` on real data (folder `ng_ngopt`). Both need the project's `.venv`, where Nevergrad is installed ([12](12-setup-and-usage.md)).

---

## Quiz

**1.** What four methods make up the optimizer contract the controller relies on?
<details><summary>Answer</summary>`ask(n)`, `tell(individuals)`, `inject(individuals)`, and the `population` / `pop_size` attributes (plus the `rng` every optimizer draws from).</details>

**2.** Why must every optimizer draw randomness only from `self.rng`?
<details><summary>Answer</summary>So each optimizer's random stream is seeded from `run.seed` and independent of the others, making runs reproducible.</details>

**3.** What did PSO's first `ask` do in v1, and what does it do now?
<details><summary>Answer</summary>v1 returned the seed positions unchanged, so already-evaluated configurations were evaluated again; now the first step already moves the particles.</details>

**4.** Why does PSO move particles round-robin?
<details><summary>Answer</summary>So that when the controller asks for fewer candidates than the swarm size, every particle still moves in turn (in v1 only the first n ever moved).</details>

**5.** Describe DE's selection now and in v1.
<details><summary>Answer</summary>Now one-to-one: a trial replaces only its own target if at least as good. v1 pooled trials and population and kept the best pop_size.</details>

**6.** What was wrong with CMA-ES in v1, and how is it fixed?
<details><summary>Answer</summary>The seed individuals were reported to cma together with the first generation, so cma refused the update and the error was swallowed; now only samples from the current distribution are reported, once per generation, and failures are printed and trigger a restart.</details>

**7.** What does CMA-ES do when members are injected into its island?
<details><summary>Answer</summary>It replaces its worst members and restarts its distribution around the new population mean.</details>

**8.** Give GA's selection, crossover, mutation and survival rules.
<details><summary>Answer</summary>Binary tournament; arithmetic blend with random α per dimension; Gaussian mutation σ 0.1 with probability 0.1; elitist (μ+λ) survival.</details>

**9.** Which optimizer is best suited to correlated continuous hyperparameters, and why?
<details><summary>Answer</summary>CMA-ES: its covariance matrix learns the correlation and stretches the search along it.</details>

**10.** What structural assumption must change to add a fifth optimizer family?
<details><summary>Answer</summary>Tier 1 has exactly four islands (one per family), so the number of islands in the tier split (and the Tier 1 share) must change too.</details>

**N1.** Why are the Nevergrad optimizers baselines and not part of EvoSynth's portfolio?
<details><summary>Answer</summary>They answer whether EvoSynth's own optimizers and its bandit portfolio compare well with a standard library and an existing optimizer selector (NGOpt). Putting them into the portfolio would remove that comparison.</details>

**N2.** What is the difference between the typed and array parametrizations, and why does it matter for NGOpt?
<details><summary>Answer</summary>Typed shows Nevergrad each hyperparameter's real type (choice, log or linear range, integer); array shows the plain [0,1]^d vector EvoSynth uses. NGOpt chooses its algorithm from the variable types: with array it picked COBYLA on the 39-dimensional space and did poorly.</details>
