# Changelog

## Unreleased

### Added
- A six-page paper in the IEEE conference format, in `article/`, with its LaTeX source and print figures.
- A crossover control, `ga:headless`: neuron crossover with a random genome instead of the other parent
  (Jones, 1995), run 30 times on `swingup` (`results/headless/`).
- The fraction of randomly drawn networks that solve each task (`scripts/analyze_difficulty.py`,
  `results/difficulty.json`).
- A classical design tuned under pushes, randomized physics and sensor noise
  (`scripts/tune_classical.py --perturbed`), so that networks trained under perturbations are compared
  with a controller tuned under the same conditions.

### Changed
- The README is organized around one results table, with animations of equal size side by side.
- Explanations drawn inside the figures moved to the paper's captions, and figure text is larger.

## 2.0.0 — 2026-12-17

A complete rewrite after a full review of version 1.0. The project grew from a single CartPole script
into a tested package with four control tasks, a physics model validated against Gymnasium and MuJoCo,
and a benchmark that reports results over independent runs on held-out episodes.

### Fixed (problems found in 1.0)

Genetic algorithm
- Crossover computed the average of the two parents and then discarded it, returning two *new random*
  networks. Every crossover was in effect a random restart.
- Tournament candidates were drawn from indices 1 to n−1, and the elite was stored at index 0, so the
  elite could never be picked as a parent. (The selection function's outer loop was also dead code: it
  returned during its first iteration.)
- Mutation only shuffled the rows of each weight matrix, so it never produced a new weight value. When
  no crossover happened it shuffled the parents themselves, in place: individuals shared between
  generations (the elite was copied forward by reference) could change after being evaluated.
- The docstring described fitness-proportionate selection; the code did tournament selection.

Neural network
- No biases, and a ReLU on the output layer: every negative pre-activation produced exactly 0, so for
  many weight settings the action was constant and did not depend on the input at all.
- The layer sizes were duplicated in two files, and a comment described a sigmoid where a ReLU was used.

Environment and evaluation
- Every episode started from the same hard-coded state, so a network was evaluated on one trajectory
  only, and the reported "solutions" were not tested on any other start state.
- When replaying a result, the first observation came from `env.reset()` while the simulator had been
  moved to a different state.
- A penalty for leaving ±4.2 m could never trigger, because the episode already ends at ±2.4 m.
- The `gym` package and its four-value `step` API have been obsolete since 2022.

Persistence and tooling
- Saving the best weights crashed: `np.save` of a list of differently shaped arrays raises an error in
  NumPy ≥ 1.24, and the target directory `best/` did not exist.
- No dependency list, tests, command-line interface or reproducible seeding; plotting code was commented
  out.
- The README's observation table labeled the pole's angular velocity "velocity at tip" (wording from
  the old Gym documentation) and listed the observation bounds (±4.8 m, ±24°) without the limits that
  end an episode (±2.4 m, ±12°).

### Added
- Neural network with biases, tanh hidden layers, a linear output and LeCun initialization, operating on
  a flat genome. Batched forward pass for a whole population.
- A real-valued GA: tournament selection without replacement, uniform crossover at neuron or gene level,
  Gaussian mutation and re-evaluated elites. Random search under the same evaluation budget as a
  baseline.
- A vectorized cart-pole simulator that reproduces Gymnasium `CartPole-v1` exactly and agrees with
  MuJoCo to about 1e-5 rad with RK4 integration.
- Tasks: `balance` (`CartPole-v1`), `setpoint` (track a moving target), `swingup` (start hanging) and
  `swingup-setpoint`. Robustness options: random pushes, randomized physics, sensor noise.
- Classical reference controllers: LQR, and energy-based swing-up with an LQR catch.
- A training protocol with separate training, validation and test episodes: every run spends its whole
  budget, and the returned network is chosen on validation episodes.
- `benchmark` command: independent runs, Wilson and bootstrap confidence intervals, paired tests between
  variants (sign-flip, exact up to 20 pairs, and exact McNemar, Holm-adjusted), re-scoring in MuJoCo and
  Gymnasium, raw results as JSON. Interrupted benchmarks resume; parts run on several machines combine
  with `merge`. `summarize` recomputes the statistics from saved results.
- A tuning study of every method on validation episodes (`scripts/tune.py`,
  `scripts/tune_classical.py`).
- Animated GIFs, an interactive window (click to move the target, arrow keys push the cart), and fitness
  plots.
- 156 tests, Ruff linting, continuous integration on Python 3.10–3.13, packaging with a `ga-nn` entry
  point.
- Documentation: README, the study written up as a paper (`docs/PAPER.md`) with its preregistration
  (`docs/PREREGISTRATION.md`), reproducible figures (`scripts/make_figures.py`), the complete experiment
  records (`results/`), and pre-trained controllers with their provenance (`models/README.md`).

## 1.0 — 2020-03-18

Initial version: a GA training a 4-4-2-1 network on Gym's `CartPole-v1`.
