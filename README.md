<h1 align="center">Evolving cart-pole controllers with a genetic algorithm</h1>

<p align="center">
  Small neural networks, trained by a genetic algorithm on nothing but each episode's total reward,
  balance a cart-pole, follow a moving target and swing the pole up from hanging.
</p>

<p align="center">
  <a href="https://github.com/hugoassisj/neuroevolution-cartpole/actions/workflows/tests.yml"><img src="https://github.com/hugoassisj/neuroevolution-cartpole/actions/workflows/tests.yml/badge.svg" alt="tests"></a>
  <img src="https://img.shields.io/badge/python-3.10%E2%80%933.13-3776ab?logo=python&logoColor=white" alt="Python 3.10–3.13">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-2ea44f" alt="MIT license"></a>
  <a href="https://github.com/astral-sh/ruff"><img src="https://img.shields.io/badge/lint-ruff-d7ff64?logo=ruff&logoColor=black" alt="linted with Ruff"></a>
  <a href="article/neuroevolution-cartpole.pdf"><img src="https://img.shields.io/badge/paper-PDF-257de0" alt="paper (PDF)"></a>
  <a href="docs/PREREGISTRATION.md" title="The crossover hypothesis was committed before the runs that tested it"><img src="https://img.shields.io/badge/preregistration-crossover%20test-8c8c8c" alt="preregistration of the crossover test"></a>
</p>

<p align="center">
  <a href="#results">Results</a> ·
  <a href="#see-it-run">See it run</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#reproducing-the-study">Reproducing the study</a> ·
  <a href="article/neuroevolution-cartpole.pdf">Paper (PDF)</a>
</p>

<p align="center">
  <img src="docs/figures/swingup.gif" width="49%" alt="An evolved neural network swings the pole up from hanging and holds it upright">
  <img src="docs/figures/swingup_setpoint.gif" width="49%" alt="An evolved network swings the pole up, then drives the cart after a target that jumps every 5 seconds">
</p>

The GA is compared with ablations of itself, with random search at the same budget and with classical
controllers designed from the physics. Each learning method was run 30 times per task, and every score
comes from test episodes that played no part in training or in choosing any setting. The study is
written up as a six-page paper, [article/neuroevolution-cartpole.pdf](article/neuroevolution-cartpole.pdf), with its LaTeX source in
[article/](article); [docs/PAPER.md](docs/PAPER.md) is the full report, with every table, the tuning
study and the threats to validity.

## Results

Median test score over 30 runs per method, with the number of runs that reached the solved threshold
below it. `balance` is Gymnasium's `CartPole-v1`; the classical controller is a single, deterministic
design per task.

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">task</th>
      <th colspan="3">genetic algorithm</th>
      <th rowspan="2">random<br>search</th>
      <th rowspan="2">classical<br>controller</th>
    </tr>
    <tr>
      <th>neuron crossover</th>
      <th>gene crossover</th>
      <th>mutation only</th>
    </tr>
  </thead>
  <tbody>
    <tr><td><code>balance</code><br><sub>max 500</sub></td><td align="center">500.0<br><sub>30/30</sub></td><td align="center">500.0<br><sub>30/30</sub></td><td align="center">500.0<br><sub>30/30</sub></td><td align="center">500.0<br><sub>30/30</sub></td><td align="center">500.0</td></tr>
    <tr><td><code>setpoint</code><br><sub>max 1000</sub></td><td align="center">911.8<br><sub>30/30</sub></td><td align="center">911.5<br><sub>30/30</sub></td><td align="center">910.0<br><sub>30/30</sub></td><td align="center">725.6<br><sub>0/30</sub></td><td align="center">877.1</td></tr>
    <tr><td><code>swingup</code><br><sub>max 500</sub></td><td align="center">440.3<br><sub>27/30</sub></td><td align="center">439.2<br><sub>22/30</sub></td><td align="center">440.8<br><sub>30/30</sub></td><td align="center">114.8<br><sub>0/30</sub></td><td align="center">413.1</td></tr>
    <tr><td><code>swingup-setpoint</code><br><sub>max 1000</sub></td><td align="center">867.8<br><sub>30/30</sub></td><td align="center">866.3<br><sub>30/30</sub></td><td align="center">862.7<br><sub>30/30</sub></td><td align="center">254.8<br><sub>0/30</sub></td><td align="center">818.3</td></tr>
  </tbody>
</table>

- On `CartPole-v1` a GA cannot be told apart from random search. 1.6 % of networks drawn at random
  solve it, every method solves it in every run, and in most runs one of the first 100 random networks
  already balances for all 500 steps.
- On the three harder tasks random search solves none of its 90 runs, and every GA run scores higher
  than the random-search run with the same seed.
- Mutation alone is enough: it is the only GA variant that solves all 120 of its runs, and where every
  GA variant solves every run they are within 1 % of each other. Crossover does pass on useful genes:
  crossing with random genomes instead of the other parent solves only 14 of 30 runs on `swingup`. With the initial, untuned settings,
  exchanging whole neurons beat exchanging single weights on `swingup`, first in an exploratory
  comparison and then in a [preregistered](docs/PREREGISTRATION.md) test on 20 fresh runs per variant
  (Holm-adjusted p = 0.028). With tuned settings the difference is no longer significant.
- The evolved networks beat LQR and energy-based swing-up, tuned on the same validation episodes, in 259
  of 270 runs on the three harder tasks. On the set-point tasks they collapse under sensor noise they
  never met in training. Networks trained with pushes, changed physics and noise hold up under all three
  at once and match or beat there classical controllers tuned under the same perturbations.
- With Euler integration the simulator reproduces Gymnasium's `CartPole-v1` bit for bit. Re-scored with
  MuJoCo computing the dynamics, the 660 trained networks change their test score by a median of 0.00.

<p align="center">
  <img src="docs/figures/test_scores.png" width="100%" alt="Test score of every run of every method on each task. GA runs cluster near the maximum; random-search runs lie far below the solved threshold on every task except balance.">
  <br>
  <sub>Every run of the main benchmark. Bar: median; dashed: solved threshold; under each column, runs solved.</sub>
</p>

## See it run

<p align="center">
  <img src="docs/figures/setpoint.gif" width="49%" alt="An evolved neural network balances the pole while driving the cart to a target that jumps every 5 seconds">
  <img src="docs/figures/balance_perturbed.gif" width="49%" alt="A network trained under perturbations keeps the pole up through random pushes, changed physical parameters and sensor noise">
</p>

Every animation shows the first test episode of the run closest to the median, not a hand-picked one.
The perturbed one uses a network trained under perturbations; the others use the bundled models in
[`models/`](models/README.md). Below, the best network of one swing-up run at four points of its
evolution.

<p align="center">
  <img src="docs/figures/evolution.gif" width="100%" alt="The best network of one swing-up run at four points of its evolution, from aimless swinging to a clean swing-up and hold">
</p>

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

## Quick start

```bash
git clone https://github.com/hugoassisj/neuroevolution-cartpole.git
cd neuroevolution-cartpole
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
to the figures. This took about 130 CPU hours on the 4-core x86-64 cloud machines of the study. On a
10-core ARM64 PC with 16 GB of RAM it would take roughly 100, or about 13 hours with eight runs at a
time, extrapolated from one task. The exploratory and
preregistered runs used earlier settings and are reproduced at commit `75c1b26`. Each benchmark can be
split across machines by method or by seed range (`--variants`, `--first-seed`, `--runs`), and
`python -m ga_nn merge` combines the parts. An interrupted benchmark or tuning run picks up where it
stopped. `python -m ga_nn summarize results/main/*.json` prints the full statistics behind the table
above.

## Repository layout

```
ga_nn/        the package: network, genetic algorithm, physics, tasks, training protocol, statistics,
              classical controllers, Gymnasium and MuJoCo replays, rendering, command line
tests/        158 tests of the claims made in the paper
scripts/      experiments, tuning, robustness evaluation, figures
results/      every run's raw record and trained controller
models/       one trained controller per task, used by the examples above
article/      the six-page paper: LaTeX source, bibliography, figures and PDF
docs/         the full report, the preregistration and the figures
```

## License and citation

MIT, see [LICENSE](LICENSE). To cite this work, see [CITATION.cff](CITATION.cff).
