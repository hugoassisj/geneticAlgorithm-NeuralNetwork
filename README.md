<p align="center">
  <img src="docs/figures/swingup.gif" width="49%" alt="An evolved neural network swings the pole up from hanging and holds it upright">
  <img src="docs/figures/setpoint.gif" width="49%" alt="An evolved neural network balances the pole while driving the cart to a target that jumps every 5 seconds">
</p>

# Evolving cart-pole controllers with a genetic algorithm

A genetic algorithm trains small neural networks to balance a pole on a cart, to drive the cart to a
target that keeps moving, and to swing the pole up from hanging, using nothing but the total reward of
each episode. The GA is compared with ablations of itself, with random search at the same budget and
with classical controllers designed from the physics. Each learning method in the table below was run 30
times per task, and every score comes from test episodes that played no part in training or in choosing
any setting.

[![tests](https://github.com/hugoassisj/geneticAlgorithm-NeuralNetwork/actions/workflows/tests.yml/badge.svg)](https://github.com/hugoassisj/geneticAlgorithm-NeuralNetwork/actions/workflows/tests.yml)
![Python 3.10–3.13](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)

## Results

Runs solved out of 30, and the median test score (the maximum is the episode length in steps). The
classical column is a single controller per task, scored on the same test episodes:

| task | GA, neuron crossover | GA, gene crossover | GA, mutation only | random search | classical, tuned |
|---|---|---|---|---|---|
| `balance` (`CartPole-v1`), 500 steps | 30 · 500.0 | 30 · 500.0 | 30 · 500.0 | 30 · 500.0 | 500.0 |
| `setpoint`, 1000 steps | 30 · 911.8 | 30 · 911.5 | 30 · 910.0 | 0 · 725.6 | 877.1 |
| `swingup`, 500 steps | 27 · 440.3 | 22 · 439.2 | **30** · 440.8 | 0 · 114.8 | 413.1 |
| `swingup-setpoint`, 1000 steps | 30 · 867.8 | 30 · 866.3 | 30 · 862.7 | 0 · 254.8 | 818.3 |

- On `CartPole-v1` a GA cannot be told apart from random search. Every method solves it in every run,
  and in most runs one of the first 100 networks drawn at random already balances for all 500 steps.
- On the three harder tasks random search solves none of its 90 runs, and every GA run scores higher
  than the random-search run with the same seed.
- Mutation alone is enough: it is the only GA variant that solves all 120 of its runs, and where every
  GA variant solves every run they are within 1 % of each other. With the initial, untuned settings,
  exchanging whole neurons beat exchanging single weights on `swingup`, first in an exploratory
  comparison and then in a [preregistered](docs/PREREGISTRATION.md) test on 20 fresh runs per variant
  (Holm-adjusted p = 0.028). With tuned settings the difference is no longer significant.
- The evolved networks beat LQR and energy-based swing-up, tuned on the same validation episodes, in 259
  of 270 runs on the three harder tasks. On the set-point tasks they collapse under sensor noise they
  never met in training. Networks trained with pushes, changed physics and noise hold up under all three
  at once and match or beat the classical controllers there.
- With Euler integration the simulator reproduces Gymnasium's `CartPole-v1` bit for bit. Re-scored with
  MuJoCo computing the dynamics, the 660 trained networks change their test score by a median of 0.00.

<p align="center">
  <img src="docs/figures/test_scores.png" width="100%" alt="Test score of every run of every method on each task. GA runs cluster near the maximum; random-search runs lie far below the solved threshold on every task except balance.">
</p>

<p align="center">
  <img src="docs/figures/swingup_setpoint.gif" width="49%" alt="An evolved network swings the pole up, then drives the cart after a target that jumps every 5 seconds">
  <img src="docs/figures/balance_perturbed.gif" width="49%" alt="A network trained under perturbations keeps the pole up through random pushes, changed physical parameters and sensor noise">
</p>

The full study is in [docs/PAPER.md](docs/PAPER.md). Each animation shows the first test episode of the
run closest to the median, not a hand-picked one. The perturbed one uses a network trained under
perturbations; the others use the bundled models in [`models/`](models/README.md).

## How it works

<p align="center">
  <img src="docs/figures/system_diagram.png" width="100%" alt="System overview: the genetic algorithm evolves a population of genomes; the genes of each genome are grouped by neuron and become the weights of a neural network; the network controls a simulated cart-pole in closed loop; the return is the fitness. Training, validation and test episodes are disjoint, and test scores are re-checked in MuJoCo.">
</p>

A controller is a network with one tanh hidden layer, and its genome is the flat vector of its weights.
Each generation, every genome is scored on the same freshly drawn training episodes; the two best are
kept, parents are picked by tournament, recombined (whole neurons, single weights, or not at all) and
mutated with Gaussian noise. Fifty times per run, the five fittest genomes are scored on 100 fixed
validation episodes, and the best of them is the run's result. Its reported score is the mean return on
100 test episodes that played no part in training or in choosing any setting. The simulator advances a
whole population over many episodes in one NumPy call, which is what makes 30 runs per method
affordable.

<p align="center">
  <img src="docs/figures/evolution.gif" width="100%" alt="The best network of one swing-up run at four points of its evolution, from aimless swinging to a clean swing-up and hold">
</p>

## Quick start

```bash
git clone https://github.com/hugoassisj/geneticAlgorithm-NeuralNetwork.git
cd geneticAlgorithm-NeuralNetwork
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

python -m ga_nn play models/swingup.npz --mujoco            # score a trained controller, also in MuJoCo
python -m ga_nn play models/setpoint.npz --interactive      # click to move the target, arrow keys push
python -m ga_nn train --task balance --seed 0               # train one in seconds
python -m ga_nn train --task swingup --stop-when-solved --plot fitness.png
```

`python -m ga_nn --help` lists every command and option.

## Reproducing the study

`scripts/run_experiments.sh` reruns the tuning study, the main experiments and the robustness study, up
to the figures, in about 120 CPU hours. The exploratory and preregistered runs used earlier settings and
are reproduced at commit `82beb05`. Each benchmark can be split across machines by method or by seed
range (`--variants`, `--first-seed`, `--runs`), and `python -m ga_nn merge` combines the parts. An
interrupted benchmark or tuning run picks up where it stopped. `python -m ga_nn summarize
results/main/*.json` prints the full statistics behind the table above.

## Repository

```
ga_nn/        the package: network, genetic algorithm, physics, tasks, training protocol, statistics,
              classical controllers, Gymnasium and MuJoCo replays, rendering, command line
tests/        156 tests of the claims made in the paper
scripts/      experiments, tuning, robustness evaluation, figures
results/      every run's raw record and trained controller
models/       one trained controller per task, used by the examples above
docs/         the paper, the preregistration and the figures
```

## License and citation

MIT, see [LICENSE](LICENSE). To cite this work, see [CITATION.cff](CITATION.cff). Version 2.0 is a
rewrite of the 2020 original; [CHANGELOG.md](CHANGELOG.md) lists what was wrong in 1.0.
