# Differential Evolution (DE)

**Role:** robust exploration with steps that scale with the population's spread.
**Code:** [`src/evosynth/optimizers/de.py`](https://github.com/paarthureddy/EvoSynth/blob/main/src/evosynth/optimizers/de.py) · constants in `[optimizers.de]`.

## How it works: DE/rand/1/bin

For each target member **x**<sub>i</sub> (visited round robin over the population):

1. **Donor.** Pick three distinct members **a**, **b**, **c** other than **x**<sub>i</sub>, and build **v** = clip(**a** + F (**b** − **c**), 0, 1).
2. **Binomial crossover.** Start from a copy of **x**<sub>i</sub>; each gene j takes the donor's value with probability CR, and one randomly chosen gene always does, so the trial differs from its target.
3. **One-to-one selection.** After evaluation, the trial replaces **its own target** only if it scores at least as well.

| Setting | Default | Meaning |
|---|---|---|
| `F` | 0.8 | Differential weight: the size of the step |
| `CR` | 0.7 | Crossover rate: the share of genes taken from the donor |

**Cold start.** With fewer than 3 members, `ask` returns random vectors.

## Character

The step **b** − **c** is a difference between two members, so it is large while the population is spread out and small once it converges: DE adapts its step size without any extra parameter. One-to-one selection keeps diversity, because a good trial can only replace its own target, not crowd out the whole population.

## How it did

DE alone had the **best mean rank of all 18 methods** (3.83) and a mean test score of 90.73. EvoSynth is statistically level with it on accuracy. With the cost-aware reward, EvoSynth reached the same score with 0.77× DE's total compute (lower on 11 of 12 tasks, p = 0.002), and 0.73× on fresh seeds. DE was the best single optimizer on 5 of 12 tasks. See [Surrogate Benchmark](/results/benchmark).

EvoSynth's DE also ranked ahead of Nevergrad's DE, so the portfolio's members are competitive implementations.

## Corrections

In v1, DE pooled parents and trials and kept the best of both, instead of comparing each trial with its own target, and its targets always started from the first members. Both were fixed in v2 ([Corrections and History](/results/history)).
