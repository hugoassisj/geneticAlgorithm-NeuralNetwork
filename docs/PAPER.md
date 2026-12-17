# Evolving neural-network controllers for the cart-pole: crossover, baselines and robustness

Hugo Assis Juste · December 2026 · code, data and figures: this repository

## Abstract

Neural-network controllers for the cart-pole were evolved with a genetic algorithm (GA) on four tasks:
`CartPole-v1`, tracking a moving set-point, swinging the pole up from hanging, and swinging up followed
by tracking. The simulator reproduces Gymnasium's `CartPole-v1` exactly and agrees with MuJoCo. Three GA
variants, with neuron-level, gene-level or no crossover, were compared with random search at the same
evaluation budget and with linear-quadratic and energy-based controllers. Except on `CartPole-v1`, which
every method solves, the settings of every method were tuned on validation episodes; each search method
was run 30 times per task and scored on held-out test episodes. Random search solves `CartPole-v1` as
reliably as the GA, usually with one of its first 100 random networks, but solved none of its 90 runs on
the three harder tasks; every GA variant solved 22 to 30 of 30 runs of each. The GA did not need
crossover: mutation alone was the only variant to solve all 120 of its runs, and wherever every variant
solved every run their scores differed by less than 1 %. Crossing with random genomes instead of with
the other parent did far worse, so crossover passes on useful genes. With the initial, untuned settings,
neuron-level crossover outperformed gene-level crossover in a preregistered test on fresh runs. The
evolved networks scored higher than the tuned classical controllers in 259 of 270 runs on the three
harder tasks, but on the set-point tasks failed under sensor noise they had not been trained with;
trained under pushes, randomized physics and noise, they matched or beat, with all three present,
classical controllers tuned under the same perturbations.

## 1. Introduction

The cart-pole is one of the oldest benchmarks in learning control (Barto, Sutton & Anderson, 1983). Its
`CartPole-v1` version in Gymnasium (Towers et al., 2025) is often the first task a new method is tried
on, including neuroevolution, the training of neural networks by evolutionary search instead of gradient
descent (Montana & Davis, 1989; Whitley, Starkweather & Bogart, 1990; Stanley & Miikkulainen, 2002; Such
et al., 2017). Two questions are easy to skip in such experiments. Is the task hard enough to tell a
search method from chance? And do the conclusions hold over many independent runs, scored on episodes
the method never saw (Henderson et al., 2018; Agarwal et al., 2021)?

This study evolves fixed-topology neural controllers with a genetic algorithm (GA) on four tasks of
increasing difficulty: `CartPole-v1` itself, holding the cart at a moving set-point, swinging the pole
up from hanging, and swinging up followed by set-point tracking. The simulator reproduces `CartPole-v1`
exactly and agrees with the MuJoCo physics engine (Todorov, Erez & Tassa, 2012) to about $10^{-5}$ rad.
The GA is compared with ablations of itself, with random search at the same evaluation budget, and with
classical controllers designed from the model, each with settings tuned on validation episodes (Figure
1). Results are measured over 30 independent runs per method on held-out test episodes. The hypotheses
about crossover that came out of an exploratory analysis were preregistered and tested on fresh runs.

The questions are:

- **RQ1.** Does `CartPole-v1` distinguish a GA from random search?
- **RQ2.** On the harder tasks, does the GA outperform random search at the same evaluation budget?
- **RQ3.** Does crossover help, and does it matter whether whole neurons or single weights are
  exchanged?
- **RQ4.** How do the evolved controllers compare with linear-quadratic regulation and energy-based
  swing-up designed from the model?
- **RQ5.** Do the controllers tolerate pushes, changed physical parameters and sensor noise that they
  were not trained on, and does training under these perturbations help?
- **RQ6.** Which settings of the GA and the network work best at a fixed budget, and how much does
  tuning them on validation episodes change the answers to RQ2–RQ4?

![System overview](figures/system_diagram.png)

*Figure 1. The evolution loop, the mapping from genome to network, the closed control loop and the
evaluation protocol.*

## 2. Methods

### 2.1 Cart-pole model

A cart of mass $M$ moves on a horizontal track; a uniform rigid pole of mass $m$ and half-length $l$ is
hinged on top of it. $x$ is the cart position, $\theta$ the pole angle from upright (positive towards
$+x$) and $F$ the horizontal force on the cart. With the corrected equations of Florian (2007):

$$
\ddot\theta = \frac{g\sin\theta - \cos\theta\,\dfrac{F + m l\dot\theta^{2}\sin\theta}{M+m}}
                   {l\left(\dfrac{4}{3} - \dfrac{m\cos^{2}\theta}{M+m}\right)},
\qquad
\ddot x = \frac{F + m l\dot\theta^{2}\sin\theta}{M+m} - \frac{m l\,\ddot\theta\cos\theta}{M+m}.
$$

| constant | value | | constant | value |
|---|---|---|---|---|
| gravity $g$ | 9.8 m/s² | | control step $\tau$ | 0.02 s (50 Hz) |
| cart mass $M$ | 1.0 kg | | force limit | 10 N |
| pole mass $m$ | 0.1 kg | | track | ±2.4 m |
| pole half-length $l$ | 0.5 m | | friction | none |

These are the equations and constants of `CartPole-v1`. The force is held constant during each control
step.

### 2.2 Simulator and its validation

A run evaluates tens of networks on several episodes per generation for thousands of generations, and
needs hundreds of millions of simulation steps. Stepping one environment object per network is too slow
for that, so the simulator evaluates the equations on NumPy arrays and advances the whole population and
all episodes in one call. Gymnasium also hard-codes the episode end at ±12°, so it cannot express
swing-up.

Gymnasium integrates with explicit Euler. That is adequate near upright but not for a swinging pole
(Figure 2): from the same start and under the same random forces, explicit Euler departs from the true
motion by several radians within 10 s, and, without forcing, it injects about $4\,mgl$ of energy in 30
s. `balance` keeps explicit Euler so that it *is* `CartPole-v1`; the other tasks use the classical
fourth-order Runge–Kutta method (RK4).

![Integrator accuracy against MuJoCo](figures/physics_validation.png)

*Figure 2. (a) Angle error against MuJoCo for the same start (0.3 rad from hanging) and the same random
force sequence. (b) Energy drift without force. RK4 stays within about $10^{-5}$ rad of MuJoCo and
conserves energy to $2\cdot10^{-7}\,mgl$ over 30 s. Both simulate the same bodies (a 1 kg cart and a
uniform 0.1 kg, 1 m pole, without friction) with 0.02 s control steps; MuJoCo integrates with RK4 at 0.5
ms, and explicit Euler is the integrator of Gymnasium's `CartPole-v1`.*

The simulator was checked against two independent implementations. With explicit Euler it reproduces
Gymnasium's `CartPole-v1` trajectories bit for bit, and complete episodes return identical rewards. With
RK4 it agrees with a MuJoCo model of the same two bodies (a cart on a slider joint and a uniform rod on
a hinge, integrated by MuJoCo with RK4 at 0.5 ms), which uses none of the equations above. Every network
trained in experiments E1, E2 and E5 (Section 3) was also re-scored with MuJoCo computing the dynamics
(Section 4.7).

### 2.3 Tasks

| task | start | length | action | observation | episode ends early when |
|---|---|---|---|---|---|
| `balance` (`CartPole-v1`) | near upright | 500 steps (10 s) | ±10 N | $x, \dot x, \theta, \dot\theta$ | $\lvert\theta\rvert > 12°$ or $\lvert x\rvert > 2.4$ m |
| `setpoint` | near upright | 1000 steps | $10\tanh(y)$ N | $x, x - x^{*}, \dot x, \theta, \dot\theta$ | $\lvert\theta\rvert > 12°$ or $\lvert x\rvert > 2.4$ m |
| `swingup` | hanging | 500 steps | $10\tanh(y)$ N | $x, \dot x, \cos\theta, \sin\theta, \dot\theta$ | $\lvert x\rvert > 2.4$ m |
| `swingup-setpoint` | hanging | 1000 steps | $10\tanh(y)$ N | $x, x - x^{*}, \dot x, \cos\theta, \sin\theta, \dot\theta$ | $\lvert x\rvert > 2.4$ m |

$y$ is the network output. Every state variable starts uniformly in $[-0.05, 0.05]$, Gymnasium's
distribution; a hanging start adds $\pi$ to the angle. When the pole may rotate freely its angle is
observed as $(\cos\theta, \sin\theta)$, which is continuous across full turns. Except in `balance`, the
observations are divided by fixed typical magnitudes (2.4 m for positions, 2 m/s, 12° for an angle, 1
for its cosine and sine, and 5 rad/s) so that all network inputs have a similar scale. In the set-point
tasks the target $x^{*}$ is drawn uniformly from $[-1.5, 1.5]$ m and redrawn every 5 s.

**Rewards.** Every per-step reward lies in $[0, 1]$, so the maximum return equals the episode length.
With $\rho(e, w) = 1/(1 + (e/w)^{2})$:

- `balance`: $r = 1$ per step, Gymnasium's reward.
- `setpoint`: $r = \tfrac12 + \tfrac12\,\rho(x - x^{*}, 0.25\,\text{m})$: half for staying up, half for
  being near the target.
- swing-up tasks: $r = \tfrac{1 + \cos\theta}{2}\cdot\bigl[\tfrac12 + \tfrac12\rho(x - x^{*},
  0.25\,\text{m})\bigr]\cdot\bigl[\tfrac12 + \tfrac12\rho(\dot\theta, 2\,\text{rad/s})\bigr]$, with
  $x^{*} = 0$ for `swingup`. The product of uprightness, distance and a penalty on spinning follows the
  DeepMind Control Suite cart-pole (Tassa et al., 2018). A pole that spins at one revolution per second
  with the cart on target earns about 0.27 per step, against up to 1 when held upright and still.

**Solved thresholds**, on the mean return over the 100 test episodes:

| task | threshold | rationale |
|---|---|---|
| `balance` | 475 | Gymnasium's threshold for `CartPole-v1`. |
| `setpoint` | 850 | After each target jump the cart needs about a second to travel, during which the tracking half of the reward is low, so perfect tracking is impossible. |
| `swingup` | 350 | A good swing-up takes about 1.5 s and earns little; holding the pole up, still and centered for the rest of the episode then yields 410–440. The threshold leaves room for a slower swing-up or a less precise hold. |
| `swingup-setpoint` | 700 | As `swingup`, plus the travel after each target jump. |

The thresholds of the three new tasks are this study's own definitions. They were fixed before the
experiments reported here and are applied uniformly to every method.

**Perturbations** (off unless stated): random pushes on the cart, with probability 0.02 per step, each a
one-step force of 20–40 N in a random direction; physical parameters drawn per episode (cart mass
×0.8–1.2, pole mass ×0.5–1.5, pole length ×0.6–1.4); and Gaussian sensor noise with a standard deviation
of 5 % of each observation's typical magnitude.

**Episode randomness.** Every random quantity of an episode comes from its integer seed through an
independent random stream per quantity (start, targets, pushes, physical parameters, noise). Switching
pushes on therefore leaves the start states and targets of the same seeds unchanged, so perturbed and
unperturbed scores are paired.

### 2.4 Controller

The controller is a fully connected network with one tanh hidden layer of $h$ units and one linear
output, with $h$ set per task (Section 2.8). The output is linear so that the controller can command
both directions; in `balance` the action is $\operatorname{sign}(y)$, otherwise the force is
$10\tanh(y)$ N. Weights are initialized from $\mathcal N(0, 1/n_\text{in})$, the fan-in scaling of LeCun
et al. (1998), and biases at zero, which keeps the hidden units in their responsive range at the start. The genome is the flat vector of all
weights and biases. Each gene is labeled with the neuron it feeds, so a neuron's incoming weights and
its bias form a group.

### 2.5 Genetic algorithm

The GA is generational, with a population of $P$ genomes. Each generation:

1. **Evaluation.** Every genome is scored on the same $E$ freshly drawn training episodes (common random
   numbers).
2. **Elitism.** The 2 best genomes are copied unchanged. They are re-evaluated with everyone else in the
   next generation, so one lucky evaluation cannot keep a genome on top.
3. **Selection.** Each parent is the fittest of $k$ distinct genomes drawn uniformly at random, and
   tournaments are independent. With distinct fitness values, the individual of rank $r$ (1 = worst) among
   $P$ wins a tournament with probability $\binom{r-1}{k-1}/\binom{P}{k}$ (Goldberg & Deb, 1991); only the
   ranking matters.
4. **Crossover.** With probability 0.7, two parents produce two complementary children by uniform
   crossover; otherwise they are copied.
5. **Mutation.** Each gene of each child is perturbed with probability $p_m$ by Gaussian noise of
   standard deviation $\sigma$.

Three variants differ only in step 4. **`ga:neuron`** inherits each neuron's whole group (incoming
weights and bias) from one parent (Montana & Davis, 1989). **`ga:gene`** inherits every weight
independently. **`ga:none`** has no crossover. Hidden neurons can be permuted without changing the
function a network computes, so two parents may implement similar solutions with their neurons in a
different order. Gene-level crossover then mixes weights of unrelated neurons, the *competing
conventions* problem (Whitley et al., 1990; Stanley & Miikkulainen, 2002). Neuron-level crossover keeps
each neuron's input weights together, although it does not align neurons between parents.

**`ga:headless`** is a control for crossover, Jones's (1995) headless chicken test: each selected parent is
crossed, neuron group by neuron group, with a fresh genome from the initialization distribution instead of
with the other parent. It uses the operator of `ga:neuron`, but the genes it brings in come from outside
the population, so if crossover helped only by making large jumps, `ga:headless` would do as well. It uses the settings of
`ga:neuron`.

**`random-search`** keeps the two elites and replaces every other genome with a new one from the
initialization distribution. It shares the network, the episode budget, the evaluation, the elitism and
the model selection with the GA, so a difference between them comes from selection and variation, not
from the rest of the method. Its population size and episodes per generation were tuned separately
(Section 2.8).

### 2.6 Classical reference controllers

Two designs per task use the nominal model and observe exactly what the networks observe, including
sensor noise. They have no state estimator and no memory.

- **Linear-quadratic regulator (LQR)** for the upright tasks. The model is linearized about upright,
  discretized with a zero-order hold at 0.02 s, and the discrete algebraic Riccati equation is solved by
  a doubling algorithm (Anderson, 1978). The weights follow Bryson's rule (Bryson & Ho, 1975):
  $Q = \operatorname{diag}(1/2.4^{2}, 1/2^{2}, 1/(12°)^{2}, 1/5^{2})$, $R = 1/10^{2}$, i.e. the track
  limit, the typical speeds, the angle limit and the force limit. For a set-point the regulated position
  is $x - x^{*}$. In `balance` the action is the sign of the LQR force.
- **Energy-based swing-up** (Åström & Furuta, 2000) for the hanging starts. The cart acceleration is
  $a = a_\text{max}\,\operatorname{sat}(k_E\,e\,\operatorname{sign}(\dot\theta\cos\theta)) - \omega_x^{2}x - 2\omega_x\dot x$,
  where $e$ is the pendulum energy relative to upright, normalized so that hanging at rest is $-2$, and
  the last two terms keep the cart near the center. The acceleration is converted to a force with the
  nominal model. Once $\lvert\theta\rvert$ falls below a capture angle the LQR takes over.

The **a priori** design fixes every constant from the model and the limits: $a_\text{max} = 10/1.1$ m/s²
(the full actuator), $k_E = 10$, $\omega_x = 1$ rad/s and a capture angle of 12°. One of these,
$a_\text{max}$, was set after an exploratory look at validation episodes, which showed the initial
choice of $g/2$ to be too weak. The **validation-tuned** design picks, by exhaustive grid search on the
100 validation episodes, the Bryson limits for position and angle, a clip on the position error, and the
swing-up constants with the capture angle (96 candidates for the upright tasks, 8100 for the swing-up
tasks). The networks use the same validation episodes for model selection and for the choice of their
settings (Section 2.8), so both sides see the same data. A third design, **tuned under perturbations**,
repeats the same grid search with pushes, randomized physics and sensor noise all on, the conditions under
which E5 trains networks (`results/tuning/classical-perturbed.json`). No design ever saw a test episode.

### 2.7 Training and evaluation protocol

Episodes come from integer seeds in three disjoint ranges:

| episodes | seeds | used for |
|---|---|---|
| training | drawn at random from $[0, 10^{9})$, new every generation | fitness |
| validation | $10^{9}, \dots, 10^{9}+99$ | choice of the returned network, choice of the settings of every method |
| test | $3\cdot10^{9}, \dots, 3\cdot10^{9}+99$ | reported scores only |

Every run spends its whole budget. At 50 checkpoints spread evenly over the run (the last in the final
generation), the five genomes with the best training fitness are scored on the validation episodes. The
returned network is the validated genome with the best validation score. Because it is chosen on the
validation episodes, its validation score is biased upwards; the reported score is its mean return on
the test episodes, which never influenced any decision. A run's time to solve is the number of episodes
simulated (training and validation) until the first checkpoint at which a validated network reached the
solved score. All methods of a task share the run seeds and the test episodes, so every comparison is
paired.

### 2.8 Choice of settings

Each task has a fixed budget of training episodes per run, set before the study: 25 000 for `balance`,
240 000 for `setpoint`, 600 000 for `swingup` and 800 000 for `swingup-setpoint`. A run with population
$P$ and $E$ episodes per generation has $G = \text{budget}/(PE)$ generations, so a smaller population or
fewer episodes per generation buy more generations. Every setting below was chosen on the validation
episodes, with run seeds from 1000 on, which the benchmark does not use.

**GA.** Configurations were sampled at random (Bergstra & Bengio, 2012) from $h \in \{8, 16, 32, 64\}$,
$P \in \{50, 100, 200, 400\}$, $E \in \{2, 4, 8\}$, $k \in \{2, 3, 5, 8\}$, $\sigma$ log-uniform in
$[0.05, 1]$ and $p_m$ log-uniform in $[0.02, 0.5]$, with two elites and crossover probability 0.7
throughout. The initial settings of the study ($h = 16$, or 24 for `swingup-setpoint`; $P = 200$;
$E = 4$, or 3 for `swingup`; $k = 3$; $\sigma = 0.2$; $p_m = 0.1$) were one more candidate. Every
candidate was trained on a few run seeds (screening); the best few and the initial settings were trained
on further seeds (confirmation); the selected configuration has the best mean validation score over all
its runs and had to beat the initial settings. `setpoint`: 16 sampled candidates, 3 screening seeds, the
best 4 confirmed on 7 more. `swingup`: 12 candidates, 3 screening seeds, the best 3 confirmed on 5 more.
`swingup-setpoint`, the most expensive task, was not searched: the configurations selected for
`setpoint` and `swingup` were compared with the initial settings on 5 seeds. Each GA variant was tuned
separately on the same candidates and seeds, so that no variant runs with settings chosen for another.

**Random search.** Only $P$ and $E$ affect it. All 12 combinations were screened on 3 seeds, and the
best two and the combination selected for the GA were confirmed on 4 more.

`balance` was not tuned: every method solves it in every run (Section 4) with settings fixed in advance
($h = 8$, $P = 50$, $E = 5$, $k = 3$, $\sigma = 0.2$, $p_m = 0.1$).

| task | method | $h$ (weights) | $P \times E \times G$ | $k$ | $p_m$ | $\sigma$ | mean validation score: initial → selected |
|---|---|---|---|---|---|---|---|
| `balance` | GA variants | 8 (49) | 50 × 5 × 100 | 3 | 0.1 | 0.2 | not tuned |
| | `random-search` | 8 (49) | 50 × 5 × 100 | | | | not tuned |
| `setpoint` | GA variants | 16 (113) | 50 × 2 × 2400 | 8 | 0.075 | 0.597 | 891.1 → 915.2 (neuron), 888.3 → 914.7 (gene), 898.4 → 913.3 (none) |
| | `random-search` | 16 (113) | 100 × 2 × 1200 | | | | 724.1 → 748.2 |
| | classical, tuned | | | | | | 880.6 |
| `swingup` | GA variants | 32 (225) | 200 × 4 × 750 | 8 | 0.082 | 0.662 | 346.6 → 440.7 (neuron), 341.6 → 437.9 (gene), 420.8 → 440.8 (none) |
| | `random-search` | 32 (225) | 200 × 2 × 1500 | | | | 114.4 → 118.3 |
| | classical, tuned | | | | | | 413.4 |
| `swingup-setpoint` | `ga:neuron`, `ga:gene` | 16 (129) | 50 × 2 × 8000 | 8 | 0.075 | 0.597 | 796.9 → 871.6 (neuron), 860.7 → 869.5 (gene) |
| | `ga:none` | 32 (257) | 200 × 4 × 1000 | 8 | 0.082 | 0.662 | 862.7 → 866.5 |
| | `random-search` | 16 (129) | 50 × 2 × 8000 | | | | 251.9, initial kept |
| | classical, tuned | | | | | | 836.1 |

*$h$: hidden units; $P$: population; $E$: training episodes per generation; $G$: generations; $k$:
tournament size; $p_m$, $\sigma$: mutation rate and step. Every GA variant selected the same
configuration, except mutation only on `swingup-setpoint`. Random search started from the population
size and episodes per generation selected for `ga:neuron`.*

Figure 3 shows the outcome of every configuration. The classical controllers were tuned on the same
validation episodes (Section 2.6).

![Tuning study](figures/tuning.png)

*Figure 3. Mean validation score of every configuration of the tuning study, per method. The grey strip
marks the configuration each method selected. Each dot is the mean over the configuration's 3 to 10
training runs (run seeds from 1000, disjoint from the benchmark); the y-axes do not start at zero.*

### 2.9 Statistical analysis

For each method we report the number of solved runs with a 95 % Wilson interval (Wilson, 1927); the
median test score and the interquartile mean (IQM; Agarwal et al., 2021), each with a 95 %
percentile-bootstrap interval over runs (10 000 resamples; Efron, 1979); and the median time to solve
(Section 2.7) of the runs that reached the solved score on validation.

Methods are compared run by run on shared seeds:

- **Scores.** Two-sided sign-flip test of the mean paired difference (Fisher, 1935), which assumes
  neither normality nor equal variances. All $2^{N}$ sign patterns are enumerated for N ≤ 20; for N =
  30, $10^{5}$ random patterns are drawn. The mean difference is reported with a paired bootstrap
  interval, with the Vargha–Delaney $A_{12}$, the probability that a run of the first method scores
  higher than a run of the second (Vargha & Delaney, 2000; Arcuri & Briand, 2011), and with the
  difference that the test would detect with 80 % power given the observed spread of the paired
  differences (by simulation: 0.53 standard deviations for N = 30, 0.66 for N = 20).
- **Solved runs.** Exact two-sided McNemar test on the runs solved by only one of the two methods
  (McNemar, 1947).
- **Multiplicity.** p-values are adjusted with Holm's method (Holm, 1979), separately for each test,
  over all pairs of methods within a task. The preregistered test (E2) follows its own plan instead: one
  Holm adjustment over its two hypotheses.

## 3. Experiments

| | experiment | tasks | methods | run seeds | runs per method | data |
|---|---|---|---|---|---|---|
| E1 | main benchmark | all four | `ga:neuron`, `ga:gene`, `ga:none`, `random-search` | 100–129 | 30 | `results/main/` |
| E2 | confirmatory test, preregistered | `swingup` | `ga:neuron`, `ga:gene`, `ga:none` | 200–219 | 20 | `results/confirmatory/` |
| E3 | classical controllers | all four | LQR, energy swing-up with LQR, a priori, tuned, and tuned under perturbations | — | deterministic | `results/tuning/classical.json`, `results/tuning/classical-perturbed.json`, `results/robustness.json` |
| E4 | robustness | all four | the controllers of E1, E3 and E5 under perturbations | — | — | `results/robustness.json` |
| E5 | training under perturbations | all four | `ga:neuron` | 100–129 | 30 | `results/perturbed-training/` |
| E6 | tuning study | `setpoint`, `swingup`, `swingup-setpoint` | all four | from 1000 | 3–10 per configuration | `results/tuning/` |
| E7 | crossover control | `swingup` | `ga:headless` | 100–129 | 30 | `results/headless/` |
| E8 | random networks | all four | networks drawn from the initialization distribution | — | 100 000 on `balance`, 10 000 on the others | `results/difficulty.json` |
| E9 | shared settings | `swingup-setpoint` | `ga:none` with the settings of the crossover variants | 100–129 | 30 | `results/shared-settings/` |

**History of the study.** An exploratory benchmark came first: 10 runs per method on run seeds 100–109
(20 on `balance`, and `swingup-setpoint` with `ga:neuron` only), with the initial settings and a
protocol that stopped a run as soon as its returned network reached the solved score on validation
(`results/exploratory/`). Its analysis produced the hypotheses that were preregistered and then tested
on fresh run seeds (E2). It also showed that stopping at the threshold returns networks that barely pass
it: on `setpoint`, all 30 GA runs stopped early, their median test score was 848–853 against a threshold
of 850, and 15 of the 30 fell below it on the test episodes. Runs now spend their whole budget (Section
2.7), and the settings were tuned (E6) before E1, E3, E4 and E5 were run. E2 had been completed under
the earlier protocol and is reported as preregistered. Commit `75c1b26` reproduces the exploratory and
confirmatory records exactly.

## 4. Results

Every number below is a mean return on the 100 test episodes unless stated otherwise. Brackets hold 95 %
bootstrap intervals; p-values are Holm-adjusted as described in Section 2.9. The complete tables, with
every paired comparison, are printed by `python -m ga_nn summarize results/main/*.json`; Figure 4 shows
every run.

| task | method | solved | median test score | IQM | median episodes until solved |
|---|---|---|---|---|---|
| `balance` | each of the four | 30/30 | 500.0 [500.0, 500.0] | 500.0 | 1 000 |
| `setpoint` | `ga:neuron` | 30/30 | 911.8 [910.6, 913.2] | 911.9 | 15 900 |
| | `ga:gene` | 30/30 | 911.5 [908.1, 912.8] | 910.9 | 18 550 |
| | `ga:none` | 30/30 | 910.0 [907.1, 911.8] | 909.6 | 15 900 |
| | `random-search` | 0/30 | 725.6 [717.4, 735.8] | 726.8 | — |
| `swingup` | `ga:neuron` | 27/30 | 440.3 [439.9, 440.5] | 440.2 | 186 300 |
| | `ga:gene` | 22/30 | 439.2 [435.2, 440.2] | 430.2 | 230 300 |
| | `ga:none` | 30/30 | 440.8 [440.6, 440.8] | 440.8 | 137 000 |
| | `random-search` | 0/30 | 114.8 [113.5, 118.5] | 115.8 | — |
| `swingup-setpoint` | `ga:neuron` | 30/30 | 867.8 [866.3, 869.0] | 867.7 | 99 000 |
| | `ga:gene` | 30/30 | 866.3 [863.1, 867.7] | 865.8 | 82 500 |
| | `ga:none` | 30/30 | 862.7 [861.2, 863.9] | 862.7 | 198 000 |
| | `random-search` | 0/30 | 254.8 [245.4, 261.5] | 253.9 | — |

*Solved: runs whose returned network reached the threshold on the test episodes. Episodes until solved
count training and validation episodes up to the first checkpoint at which a validated network reached
the threshold on validation, over the runs that did.*

![Test scores of every run](figures/test_scores.png)

*Figure 4. Test score of every run of E1. Each dot is one run, the bar the median of the method and the
dashed line the solved threshold; runs with equal scores overlap. Under each column, the number of runs
that reached the threshold.*

### 4.1 `CartPole-v1` does not tell a GA from random search (RQ1)

Of 100 000 networks drawn from the initialization distribution (E8), 1 598 solved `balance` on the test
episodes (1.6 %, 95 % Wilson interval 1.5–1.7 %), and 1 097 scored 500 on every one of them. At that rate a
group of 98 random networks contains a solver with probability 0.79. Earlier measurements agree: random
weight guessing solved single-pole balancing in about 200 evaluations on average (Gomez, Schmidhuber &
Miikkulainen, 2008), and more than 3 % of random linear policies solve `CartPole-v0` (Oller, Glasmachers & Cuccu,
2020). None of the 10 000 random networks of each harder task solved it; the best scored 705.7 on
`setpoint`, 97.4 on `swingup` and 199.6 on `swingup-setpoint`.

Every run of every method solved the task, and 116 of the 120 returned networks scored the maximum of
500 on all 100 test episodes. Random search was as fast as the GA: in 24 of its 30 runs, a network among
the first 98 sampled from the initialization distribution already reached the solved threshold on validation
at the first checkpoint, as in 22 to 24 runs of each GA variant. On this task a success says nothing about the search
method; Mania, Guy & Recht (2018) made a related observation for linear policies on locomotion
benchmarks.

### 4.2 On the harder tasks the GA leaves random search far behind (RQ2)

Random search solved none of the 90 runs of `setpoint`, `swingup` and `swingup-setpoint`; each GA
variant solved at least 22 of 30 on each task. Paired by run seed, `ga:neuron` scored 182.4 points
[174.2, 190.2] more than random search on `setpoint`, 309.4 [293.4, 322.6] more on `swingup` and 611.8
[606.5, 617.0] more on `swingup-setpoint`. Every GA run scored higher than every random-search run
($A_{12} = 1$), and all nine GA-versus-random-search comparisons on these tasks have adjusted p < 0.001
on both tests. Random search plateaus within the first tenth of the budget, at a level that the GA
passes within the first few percent (Figure 5).

![Fitness curves](figures/fitness_curves.png)

*Figure 5. Best training fitness of each generation, median and interquartile range over the 30 runs of
each method; dashed, the solved threshold. With fewer episodes per evaluation the best of a population
is noisier and higher: random search uses 2 on `swingup` and the GA 4, mutation alone uses 4 on
`swingup-setpoint` and the other methods 2. `balance` is not shown, because a network of the first,
random generation already scores 500 in most runs.*

The difference is qualitative. On 10 test episodes per network (`scripts/analyze_behavior.py`),
random-search networks on `swingup` pass through upright in 97 % of the episodes, but late (median 6.0
s) and while the pole is spinning: they end a median of 3.2 turns from where they started and spend 16 %
of the second half of the episode within 12° of upright. GA networks of all three variants bring the
pole up in a median of 1.5 s and keep it there for 89 % (`ga:gene`) to 100 % (`ga:none`) of the second
half. On `setpoint`, random search finds networks that keep the pole up but follow the target loosely:
their cart is a median of 0.27 m from the target, against 0.01 m for the GA, and 9 % of their episodes
end early, against 1 %.

### 4.3 Crossover adds little and can add failures (RQ3)

On `setpoint` the three GA variants are indistinguishable. Each solved all 30 runs, and every paired
difference between them is within ±2.1 points with an interval that includes zero (adjusted p ≥ 0.32);
the sign-flip test would have detected differences of about 4 points.

On `swingup` mutation alone is the most reliable. `ga:none` solved all 30 runs, `ga:neuron` 27 and
`ga:gene` 22. It solved 8 runs that `ga:gene` did not, against none the other way (McNemar p = 0.023),
but only 3 more than `ga:neuron` (p = 0.36). Its mean exceeded that of `ga:gene` by 38.4 points
[18.9, 61.1] and that of `ga:neuron` by 14.7 [0.7, 33.0] (both p < 0.001, $A_{12}$ = 0.90 and 0.78);
against `ga:neuron` the sign-flip test responds to a consistent gap of 0.6 points in the 27 runs both
solved, not to the three failures. Crossover added failed runs and cost the typical run less than a
point. The difference between neuron and gene crossover, +23.6 [−0.7, +49.7], is not
significant here (p = 0.063).

Mutation alone also reached the threshold soonest on `swingup` (median 137 000 episodes, against 186 300
for `ga:neuron` and 230 300 for `ga:gene`; Figure 6). On `swingup-setpoint` it was the slowest (198 000,
against 99 000 and 82 500), with eight times as many episodes per generation as the other two (200
networks on 4 episodes, against 50 on 2).

![Run-time distributions](figures/runtime_distribution.png)

*Figure 6. Fraction of runs whose returned network had reached the solved threshold on validation,
against the training and validation episodes simulated. Runs that never reached it are censored at the
budget; random search reached it in no run.*

On `swingup-setpoint` every run of every variant solved the task, and the variants are within 0.6 % of
each other. Neuron crossover scored 3.9 points [1.0, 6.7] more than mutation alone ($A_{12}$ = 0.79,
adjusted p = 0.038); the differences between neuron and gene crossover (+1.9 [−1.8, +5.9]) and between
gene crossover and mutation alone (+2.0 [−1.7, +5.4]) are not significant (adjusted p = 0.62). Mutation
alone ran here with the `swingup` settings that its own tuning selected (Section 2.8), so this
comparison is between variants at their own settings.

**Shared settings (E9).** To separate the variant from its settings, `ga:none` was trained again on the
same run seeds with the settings of the two crossover variants. It solved 30 of 30 runs, with a median
test score of 862.7 [857.5, 866.4] and an IQM of 861.9. Neuron crossover scored 6.2 points [1.9, 10.7]
more ($A_{12}$ = 0.72) and gene crossover 4.3 points [0.4, 8.5] more. The lead of neuron crossover did
not shrink when mutation alone used the same settings, and it stays below 1 % of the score. It is not
significant once E9 is counted: adjusted over all ten pairs of the five methods on the task, as for E7,
neuron crossover against mutation alone has p = 0.067 with either settings, and gene crossover against
E9 has p = 0.21. The two runs of mutation alone do not differ detectably (+2.3 [−1.9, +6.6] for its own
settings, adjusted p = 0.90). Both comparisons use the same `ga:neuron` runs, so E9 is not an
independent confirmation.

On each of the three tasks, neuron crossover had a higher mean score than gene crossover (+1.1, +23.6
and +1.9 points), but no difference was significant in the main benchmark.

**Crossover control (E7).** Crossing with random genomes did far worse than crossing with the other
parent. `ga:headless` solved 14 of 30 runs on `swingup`, with a median test score of 309.5 [289.9, 404.4].
`ga:neuron` scored 81.3 points [47.7, 112.2] more ($A_{12}$ = 0.94) and solved 16 runs that `ga:headless`
did not, against 3 the other way; `ga:gene` scored 57.7 [27.1, 87.0] more ($A_{12}$ = 0.85); every
`ga:none` run scored above every `ga:headless` run. Adjusted over all ten pairs of the five methods on
`swingup`, the three score differences have p ≤ 0.003 and the solved-run differences p = 0.022 (neuron),
0.17 (gene) and < 0.001 (mutation only). `python -m ga_nn merge` of `results/main/swingup.json` and
`results/headless/swingup.json`, followed by `python -m ga_nn summarize`, prints these comparisons.

**Preregistered test (E2).** The exploratory benchmark had suggested that neuron crossover beats gene
crossover on `swingup`. The hypotheses were committed before 20 fresh runs per variant were carried out,
with the initial, untuned settings and the earlier stopping protocol (Section 3). Both were confirmed:
`ga:neuron` scored 27.1 points [7.5, 45.3] more than `ga:gene` ($A_{12}$ = 0.77, H1 adjusted p = 0.028)
and solved 8 runs that `ga:gene` did not, against 1 the other way (H2 adjusted p = 0.039). The estimate
that was not tested, `ga:neuron` minus `ga:none`, came out at −18.1 [−37.4, +2.6]: mutation alone solved
15 of the 20 runs, against 9 for `ga:neuron` and 2 for `ga:gene`. In the exploratory runs that suggested
the hypotheses, the difference had been 43.7 points [23.1, 59.6] (Holm-adjusted p = 0.018), with 7 runs
solved by `ga:neuron` only and none by `ga:gene` only. On `swingup` the confirmatory test and the main
benchmark, with different seeds, settings and protocols, point the same way, with neuron crossover ahead
of gene crossover; only the preregistered test is significant (main benchmark: +23.6 [−0.7, +49.7],
adjusted p = 0.063). Both also put mutation alone ahead of either, which only the main benchmark tested.
The preregistration names the records by their earlier paths: `results/swingup.json` is now
`results/exploratory/swingup.json` and `results/confirmatory_swingup.json` is
`results/confirmatory/swingup.json`.

### 4.4 The evolved networks outperform the classical controllers (RQ4)

| task | LQR / energy swing-up, a priori | tuned on validation | GA runs above the tuned controller |
|---|---|---|---|
| `balance` | 500.0 | 500.0 | ties: 87 of 90 score 500, 3 score 496.7 to 499.8 |
| `setpoint` | 768.1 | 877.1 | 90 of 90 |
| `swingup` | 393.0 | 413.1 | 79 of 90 (all 30 of `ga:none`) |
| `swingup-setpoint` | 697.8 | 818.3 | 90 of 90 |

Tuning on validation raised the classical controllers by 20 to 120 points, and the tuned designs solve
every task. The GA networks still score higher in nearly every run: by a median of 34 points on
`setpoint`, 27 on `swingup` and 47 on `swingup-setpoint`. The two kinds of controller swing up equally
fast (median 1.58 s for the classical design, 1.52 to 1.56 s for the GA variants); the networks gain
while holding and tracking. Two properties of the tasks favor them: the reward is not the quadratic
cost the LQR minimizes, and the force saturates at 10 N, which the linear design ignores. A network
trained on the reward itself is shaped by both, which may explain the gap; this was not tested
separately.

### 4.5 The networks are brittle to unseen perturbations; training under them largely fixes it (RQ5)

![Robustness](figures/robustness.png)

*Figure 7. Test scores without and with perturbations that the networks of E1 never met in training:
`ga:neuron` and random search from E1, `ga:neuron` trained under perturbations (E5) and the classical
controllers (E3). Circles: median over the 30 runs, with the interquartile range; diamonds and squares:
the classical controllers. Pushes come with probability 0.02 per step and a size of 20 to 40 N, the physical
parameters are drawn per episode, and the sensor noise is 5 % of each signal's typical magnitude. The
table below also gives `ga:gene` and `ga:none`.*

| task | controller | nominal | pushes | physics | noise | all three |
|---|---|---|---|---|---|---|
| `balance` | `ga:neuron` | 500.0 (30/30) | 492.1 (24/30) | 500.0 (28/30) | 354.7 (10/30) | 276.1 (1/30) |
|  | `ga:gene` | 500.0 (30/30) | 484.9 (24/30) | 499.7 (25/30) | 241.7 (6/30) | 186.4 (1/30) |
|  | `ga:none` | 500.0 (30/30) | 482.8 (21/30) | 499.5 (25/30) | 246.9 (8/30) | 204.9 (1/30) |
|  | `random-search` | 500.0 (30/30) | 485.0 (21/30) | 499.7 (26/30) | 271.5 (9/30) | 216.1 (2/30) |
|  | `ga:neuron` trained with perturbations | 500.0 (30/30) | 499.7 (30/30) | 500.0 (30/30) | 500.0 (30/30) | 491.5 (30/30) |
|  | classical, a priori | 500.0 | 500.0 | 500.0 | 500.0 | 491.5 |
|  | classical, tuned | 500.0 | 500.0 | 500.0 | 500.0 | 491.5 |
|  | classical, tuned under perturbations | 500.0 | 500.0 | 500.0 | 500.0 | 484.1 |
| `setpoint` | `ga:neuron` | 911.9 (30/30) | 429.2 (0/30) | 611.2 (1/30) | 48.2 (0/30) | 46.6 (0/30) |
|  | `ga:gene` | 910.9 (30/30) | 430.7 (0/30) | 620.6 (0/30) | 39.4 (0/30) | 42.1 (0/30) |
|  | `ga:none` | 909.6 (30/30) | 440.2 (0/30) | 615.2 (0/30) | 64.4 (0/30) | 52.8 (0/30) |
|  | `random-search` | 726.8 (0/30) | 88.4 (0/30) | 701.3 (0/30) | 720.9 (0/30) | 85.4 (0/30) |
|  | `ga:neuron` trained with perturbations | 842.9 (10/30) | 820.2 (0/30) | 842.2 (10/30) | 829.5 (1/30) | 744.5 (0/30) |
|  | classical, a priori | 768.1 | 748.6 | 768.2 | 759.0 | 713.4 |
|  | classical, tuned | 877.1 | 735.2 | 754.4 | 675.4 | 460.4 |
|  | classical, tuned under perturbations | 834.0 | 819.6 | 834.0 | 822.0 | 734.8 |
| `swingup` | `ga:neuron` | 440.2 (27/30) | 342.7 (12/30) | 229.5 (3/30) | 256.9 (3/30) | 144.1 (0/30) |
|  | `ga:gene` | 430.2 (22/30) | 322.6 (11/30) | 215.5 (3/30) | 212.0 (5/30) | 150.0 (0/30) |
|  | `ga:none` | 440.8 (30/30) | 347.9 (15/30) | 255.2 (3/30) | 211.3 (5/30) | 124.6 (0/30) |
|  | `random-search` | 115.8 (0/30) | 83.8 (0/30) | 87.5 (0/30) | 108.8 (0/30) | 79.2 (0/30) |
|  | `ga:neuron` trained with perturbations | 426.3 (30/30) | 414.1 (30/30) | 420.6 (30/30) | 400.2 (30/30) | 375.4 (29/30) |
|  | classical, a priori | 393.0 | 337.2 | 233.2 | 344.4 | 182.5 |
|  | classical, tuned | 413.1 | 286.9 | 138.2 | 239.8 | 82.1 |
|  | classical, tuned under perturbations | 349.9 | 325.7 | 257.9 | 308.8 | 263.7 |
| `swingup-setpoint` | `ga:neuron` | 867.7 (30/30) | 656.0 (4/30) | 548.7 (0/30) | 185.6 (0/30) | 138.8 (0/30) |
|  | `ga:gene` | 865.8 (30/30) | 678.9 (10/30) | 536.7 (3/30) | 268.2 (0/30) | 153.0 (0/30) |
|  | `ga:none` | 862.7 (30/30) | 696.6 (14/30) | 584.9 (5/30) | 351.5 (0/30) | 188.5 (0/30) |
|  | `random-search` | 253.9 (0/30) | 242.1 (0/30) | 244.3 (0/30) | 253.6 (0/30) | 236.3 (0/30) |
|  | `ga:neuron` trained with perturbations | 813.5 (30/30) | 794.8 (30/30) | 794.1 (30/30) | 777.1 (30/30) | 705.9 (18/30) |
|  | classical, a priori | 697.8 | 625.8 | 441.3 | 655.0 | 323.2 |
|  | classical, tuned | 818.3 | 692.6 | 394.6 | 650.7 | 260.5 |
|  | classical, tuned under perturbations | 724.4 | 708.4 | 552.6 | 694.6 | 514.0 |

*IQM of the test scores over the 30 runs, with the runs that reached the solved threshold in brackets;
single scores for the classical controllers.*

Networks trained without perturbations lose much of their score under conditions they never saw. Sensor
noise is the most damaging perturbation for `ga:neuron` on three of the four tasks (on `swingup`,
randomized physics costs it more) and for `ga:gene` and `ga:none` on all four. On `setpoint`, the
networks of every GA variant end their episodes after a median of 19 to 21 steps (0.4 s). They act with
very high gain: with the cart at rest on its target, the noise alone drives a network's force to within
5 % of the ±10 N limit in 73 to 83 % of the steps (median over the runs of each variant). The force of a
random-search network has a standard deviation of 0.6 N there, against 9.2 to 9.5 N for the GA
variants. Nothing in noise-free training penalizes such gain, and the precise tracking it buys is
probably what separates 912 from 726. On `balance` the IQM of `ga:neuron` falls from 500 to 355 under
noise; on `swingup`, randomized physics roughly halves the score; on `swingup-setpoint`, noise leaves
186 of 868. The classical controllers lose less under noise, except the tuned design on `swingup`
(the tuned LQR keeps 675 of its 877 on `setpoint`), but changed physics costs them 37 to 67 % of their
score on the swing-up tasks (413 to 138 on `swingup`, 818 to 395 on `swingup-setpoint`), where energy
pumping relies on the nominal model.

Trained with all three perturbations on (E5), `ga:neuron` networks lose at most 13 % of their score
under any condition. Under all three at once they reach 491.5 on `balance` (the same as the classical
designs tuned without perturbations), 744.5 on `setpoint`, 375.4 on `swingup` and 705.9 on
`swingup-setpoint`, against 46.6, 144.1 and 138.8 for the networks trained without perturbations and
734.8, 263.7 and 514.0 for the classical design tuned under the same perturbations. They beat that design
in 23 of 30 runs on `setpoint` and in every run on the swing-up tasks. The price is a lower nominal score: 843 instead of 912 on `setpoint`, where the
threshold is then reached in 10 of 30 runs, and 814 instead of 868 on `swingup-setpoint`, where all 30
still reach it.

### 4.6 Tuning mattered more than the choice of variant (RQ6)

Tuning on validation episodes raised every GA variant's mean validation score: by 15 to 26 points on
`setpoint`, 20 to 96 on `swingup` and 4 to 75 on `swingup-setpoint` (Section 2.8 and Figure 3). Random
search gained 24 points on `setpoint`, 4 on `swingup` and nothing on `swingup-setpoint`, where its
initial settings stayed best. The selected GA configurations share a pattern: strong selection
($k = 8$), large mutation steps ($\sigma \approx 0.6$) applied to about 8 % of the weights, and, on the
set-point tasks, as many generations as the budget allows: a population of 50 evaluated on two episodes
buys 2400 and 8000 generations. `swingup` favored 200 genomes, four episodes and 32 hidden units, and
mutation alone preferred these settings on `swingup-setpoint` too, by less than half a point of
validation score.

Tuning did not change the answer to RQ2. In the exploratory benchmark, with the initial settings, random
search was also far behind (median test score 714 against 848 to 853 on `setpoint`, 112 against 310 to
359 on `swingup`). It changed the size of the crossover effect: with the initial settings the variants
differed by up to 79 points of validation score on `swingup` and 66 on `swingup-setpoint`, after tuning
by 3 and 5 (Section 2.8, Figure 3). Tuning also changed the answer to RQ4: with the initial settings,
the GA networks of the exploratory benchmark scored below the tuned classical controllers (median test
score 848 to 853 against 877.1 on `setpoint`, 310 to 359 against 413.1 on `swingup`), although their
earlier stopping protocol accounts for part of that gap.

### 4.7 Agreement with MuJoCo and Gymnasium

Re-scored with MuJoCo computing the dynamics, the 660 networks of E1, E2 and E5 changed their test score
by a median of 0.00 (70 % of them not at all, to two decimals) and at most 43.6 points. Without
perturbations no score moved by more than 4 points and no solved verdict changed; with them, the verdict
changed for 6 of the 120 networks of E5, all within 11 points of the threshold. The largest differences
come from networks trained and tested under perturbations, where a tiny numerical difference can decide
whether a push throws the pole over; there the MuJoCo scores are not biased in either direction (mean
differences −0.5, +1.7, +0.3 and +0.6 points on the four tasks). Every `balance` network of E1 scored
the same in Gymnasium's own `CartPole-v1` as in this simulator.

## 5. Discussion

**Random search as a baseline.** In most runs, one of the first 100 networks drawn at random already
solves `CartPole-v1`, so solving it is no evidence that a search method works. The three harder tasks
separate the methods by 180 to 612 points of test score, with no overlap between any GA variant and
random search. The random search used here samples from the initialization distribution; it is the right
null hypothesis for the question "do selection and variation do anything?", but it is weaker than the
random-direction search of Mania et al. (2018), which estimates a gradient. The conclusion is that the
GA beats chance, not that it beats every simple method.

**Crossover.** Exchanging whole neurons was the better of the two crossovers. The competing-conventions
argument (Section 2.5) predicts this, but so does the plainer fact that neuron crossover breaks fewer
co-adapted weights; aligning neurons before crossing (Montana & Davis, 1989) would separate the two. The difference was significant in a preregistered
test with untuned settings; in the main benchmark neuron crossover was ahead on average on each of the
three harder tasks, but not significantly. But in the main benchmark the GA without crossover was the
only variant to solve every run of every task, and where all variants solved every run they differed by
less than 1 %. Such et al. (2017) found a GA with mutation only competitive with deep reinforcement
learning on Atari games, for networks with millions of weights. The headless chicken control (E7) shows
that crossover is more than a large mutation here: replacing the other parent by a random genome cost 81
points against neuron crossover, so the genes a parent contributes are far better than random ones. On
`swingup` crossover still did more harm than good. One possibility is that under strong selection ($k = 8$) two parents are often good in
different ways, so that their offspring inherit half of each and the function of neither, while a mutated
copy stays close to one good parent.

**Tuning.** With the initial settings, the variants differed by up to 79 points of validation score on
`swingup` (341.6 for `ga:gene`, 346.6 for `ga:neuron`, 420.8 for `ga:none`) and 66 on
`swingup-setpoint`; after each was tuned separately, by at most 5.0. Mutation alone was the least
sensitive to the settings: untuned, it scored highest of the three variants on every tuned task.
Choosing from the same candidates, the variants selected the same configuration on every task but one,
and there mutation alone preferred the `swingup` settings by less than half a point of validation score,
well within the noise. The best settings depended more on the task than on the variant: a small
population ($P = 50$, two episodes per generation) on the set-point tasks, which buys 2400 to 8000
generations, and a larger one on `swingup`.

**Nominal scores and robustness.** On nominal episodes the networks beat the classical controllers in
nearly every run, because they optimize the task's reward with its force limit, while the LQR minimizes
a quadratic cost of a linear model. The same optimization, with nothing to penalize it, produced
`setpoint` networks with so much gain that sensor noise of 5 % of each input's typical magnitude (0.6°
in angle, 12 cm in position) saturates their output, and they fail within half a second. Training under
the perturbations removed the failure at a cost in nominal score (on `setpoint`, an IQM of 843 instead
of 912, below the threshold of 850), and under all three perturbations combined those networks matched
the classical designs on `balance` and scored higher on the other tasks, even against designs tuned under
the same perturbations, as dynamics randomization would
predict (Peng et al., 2018). A study that reports nominal scores only would have ranked the brittle
networks first.

## 6. Threats to validity

- **Equal tuning effort, not equal optimality.** Each GA variant chose its settings from the same
  candidates, and random search from all its own, so in E1 no method runs with settings chosen for
  another. A candidate list drawn once can still suit one variant better than another. The preregistered
  test (E2) ran every GA variant with the same initial, untuned settings and is independent evidence on
  crossover.
- **Reuse of the validation episodes.** They chose the settings of every method and the returned network
  of every run, so validation scores are optimistic. Every conclusion rests on the test episodes, which
  no decision within a run used. All experiments share these 100 test episodes, and the choice of
  `swingup` for E7 and of `swingup-setpoint` for E9 followed the test results of E1.
- **A modest tuning effort.** The GA search covered 13 to 17 configurations per task, and only 3 for
  `swingup-setpoint`. Better settings surely exist for every method, the classical controllers included.
  The comparison is between methods given a similar search effort on the same episodes, not between
  their best versions.
- **Classical baselines.** They are standard designs without a state estimator or a prediction horizon;
  model predictive control would likely score higher. The networks have no memory either.
- **Task definitions.** The rewards and solved thresholds of the three new tasks are this study's own.
  They were fixed before the experiments and are the same for every method, but other definitions would
  give other scores.
- **Simulation only.** The model has no friction, an ideal actuator and complete observations. The
  agreement with MuJoCo validates the integration of the equations, not the equations against a physical
  cart-pole.
- **One kind of machine.** Every reported result comes from the platform and versions of Section 7,
  on which runs repeat exactly from machine to machine. On other processors or library versions, rounding
  differences can change individual runs through the chaotic dynamics. Runs 100–115 of E9 were repeated on a 10-core ARM64
  PC with 16 GB of RAM and the same Python, NumPy and Gymnasium versions: none gave the same score, and
  their best-fitness histories parted after 464 to 4864 generations. Fifteen solved the task on both
  machines, with test scores at most 26 points apart; run 101 scored 848.4 on the cloud machine and 601.1,
  below the threshold, on the ARM64 PC. Success counts could therefore differ slightly on other hardware.
  These repeats were stopped after 16 of 30 runs, enter no result and are not in the repository.

## 7. Reproducibility

Everything in this paper can be regenerated from the repository. Each benchmark record in `results/`
holds every run's settings, fitness history, validation score and test score, and every network it
trained is saved next to it; the tuning records hold each run's settings and validation score. The
records of E1, E5, E9 and the tuning study also hold the commit, the platform and the versions of Python,
NumPy, Gymnasium and MuJoCo; the exploratory and confirmatory records hold only the runs; commit
`75c1b26` reproduces them (Section 3). `scripts/run_experiments.sh` reruns the classical tuning, the
tuning study, experiments E1, E3, E4, E5, E7 and E9 and the behavior analysis of Section 4;
`scripts/make_figures.py` and `scripts/make_diagram.py` redraw the figures from the records. The tuning
study starts from settings fixed in `scripts/tune.py`, not from the current recipes, so it does not
depend on its own outcome.

All randomness comes from integer seeds, so a run repeats exactly on the same platform. Single runs of
each record were repeated at the commit they were made with and gave identical scores: the exploratory
and confirmatory runs at `75c1b26` (which also predates the protocol change of Section 3), and the
`setpoint` and `swingup` tuning runs at their recorded commits. Records made on different commits are
combined only where the training code of the variants they hold did not change between those commits.
Some runs of `ga:none` on `swingup-setpoint` had been started with the settings of the crossover
variants before its own tuning finished; when that tuning selected other settings, they were discarded
and rerun. E9 reproduces the ten of them that had finished, 100–109, exactly. The commit metadata was
rewritten after the runs, without changing any file; `results/commit-map.txt` gives the current hash of
every commit recorded in `results/`. Runs 110–129 of `ga:neuron` on `swingup-setpoint` were run on three
different machines, and runs 118–120 and 127–129 of random search on two; scores and networks were identical.

The study ran on cloud machines of one kind (4-core x86-64 Linux, Python 3.13, NumPy 2.5, Gymnasium
1.4) in about 140 CPU hours, including the exploratory and preregistered runs. One run takes from a few
seconds (`balance`) to about 20 minutes
(`swingup-setpoint`, up to 37 minutes in the tuning study) on one core. Experiments were split across
machines by method or by range of run seeds and combined with `python -m ga_nn merge`, which keeps the
commit and versions of every part. Some machines had MuJoCo 4.1 and some 4.2; networks scored under 4.2
and re-scored under 4.1 gave identical returns.

## 8. Conclusion

`CartPole-v1` is too easy to judge a search method by: networks drawn at random solve it. On three
harder tasks, a GA trained small networks that solved 22 to 30 of 30 runs per variant and outscored
tuned LQR and energy-based controllers in 259 of 270 runs, while random search at the same budget solved
none of 90. Crossover was not needed. Only the variant without crossover solved every run; crossover passed on
useful genes on `swingup`, as a control with random partners showed, but added failed runs; and of
the two crossovers, exchanging whole neurons was the better one in a preregistered test. Nominal scores
overstate the evolved networks as controllers: trained without perturbations they fail under sensor
noise on the set-point tasks, and training under perturbations made them robust, at some cost in nominal
score. Tuning the settings of every method on validation episodes mattered more than the choice of GA
variant.

## References

- Agarwal, R., Schwarzer, M., Castro, P. S., Courville, A., & Bellemare, M. G. (2021). Deep
  reinforcement learning at the edge of the statistical precipice. *Advances in Neural Information
  Processing Systems*, 34, 29304–29320.
- Anderson, B. D. O. (1978). Second-order convergent algorithms for the steady-state Riccati equation.
  *International Journal of Control*, 28(2), 295–306.
- Arcuri, A., & Briand, L. (2011). A practical guide for using statistical tests to assess randomized
  algorithms in software engineering. *Proceedings of the 33rd International Conference on Software
  Engineering*, 1–10.
- Åström, K. J., & Furuta, K. (2000). Swinging up a pendulum by energy control. *Automatica*, 36(2),
  287–295.
- Barto, A. G., Sutton, R. S., & Anderson, C. W. (1983). Neuronlike adaptive elements that can solve
  difficult learning control problems. *IEEE Transactions on Systems, Man, and Cybernetics*, 13(5),
  834–846.
- Bergstra, J., & Bengio, Y. (2012). Random search for hyper-parameter optimization. *Journal of Machine
  Learning Research*, 13, 281–305.
- Bryson, A. E., & Ho, Y.-C. (1975). *Applied Optimal Control*. Hemisphere, Washington, DC.
- Efron, B. (1979). Bootstrap methods: another look at the jackknife. *The Annals of Statistics*, 7(1),
  1–26.
- Fisher, R. A. (1935). *The Design of Experiments*. Oliver & Boyd, Edinburgh.
- Florian, R. V. (2007). *Correct equations for the dynamics of the cart-pole system*. Center for
  Cognitive and Neural Studies (Coneural), Cluj-Napoca, Romania.
- Goldberg, D. E., & Deb, K. (1991). A comparative analysis of selection schemes used in genetic
  algorithms. *Foundations of Genetic Algorithms*, 1, 69–93.
- Gomez, F., Schmidhuber, J., & Miikkulainen, R. (2008). Accelerated neural evolution through cooperatively
  coevolved synapses. *Journal of Machine Learning Research*, 9, 937–965.
- Henderson, P., Islam, R., Bachman, P., Pineau, J., Precup, D., & Meger, D. (2018). Deep reinforcement
  learning that matters. *Proceedings of the AAAI Conference on Artificial Intelligence*, 32(1).
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of
  Statistics*, 6(2), 65–70.
- Jones, T. (1995). Crossover, macromutation, and population-based search. *Proceedings of the Sixth
  International Conference on Genetic Algorithms*, 73–80.
- LeCun, Y., Bottou, L., Orr, G. B., & Müller, K.-R. (1998). Efficient BackProp. In *Neural Networks:
  Tricks of the Trade*, Lecture Notes in Computer Science 1524, 9–50. Springer.
- Mania, H., Guy, A., & Recht, B. (2018). Simple random search of static linear policies is competitive
  for reinforcement learning. *Advances in Neural Information Processing Systems*, 31.
- McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or
  percentages. *Psychometrika*, 12(2), 153–157.
- Montana, D. J., & Davis, L. (1989). Training feedforward neural networks using genetic algorithms.
  *Proceedings of the 11th International Joint Conference on Artificial Intelligence*, 762–767.
- Oller, D., Glasmachers, T., & Cuccu, G. (2020). Analyzing reinforcement learning benchmarks with random
  weight guessing. *Proceedings of the 19th International Conference on Autonomous Agents and Multiagent
  Systems*, 975–982.
- Peng, X. B., Andrychowicz, M., Zaremba, W., & Abbeel, P. (2018). Sim-to-real transfer of robotic control
  with dynamics randomization. *IEEE International Conference on Robotics and Automation*, 3803–3810.
- Stanley, K. O., & Miikkulainen, R. (2002). Evolving neural networks through augmenting topologies.
  *Evolutionary Computation*, 10(2), 99–127.
- Such, F. P., Madhavan, V., Conti, E., Lehman, J., Stanley, K. O., & Clune, J. (2017). *Deep
  neuroevolution: genetic algorithms are a competitive alternative for training deep neural networks for
  reinforcement learning*. arXiv:1712.06567.
- Tassa, Y., Doron, Y., Muldal, A., Erez, T., Li, Y., de Las Casas, D., et al. (2018). *DeepMind Control
  Suite*. arXiv:1801.00690.
- Todorov, E., Erez, T., & Tassa, Y. (2012). MuJoCo: a physics engine for model-based control. *IEEE/RSJ
  International Conference on Intelligent Robots and Systems*, 5026–5033.
- Towers, M., Kwiatkowski, A., Balis, J., De Cola, G., Deleu, T., Goulão, M., et al. (2025). Gymnasium:
  a standard interface for reinforcement learning environments. *Advances in Neural Information Processing
  Systems 38, Datasets and Benchmarks Track*. arXiv:2407.17032.
- Vargha, A., & Delaney, H. D. (2000). A critique and improvement of the CL common language effect size
  statistics of McGraw and Wong. *Journal of Educational and Behavioral Statistics*, 25(2), 101–132.
- Whitley, D., Starkweather, T., & Bogart, C. (1990). Genetic algorithms and neural networks: optimizing
  connections and connectivity. *Parallel Computing*, 14(3), 347–361.
- Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. *Journal
  of the American Statistical Association*, 22(158), 209–212.

## Appendix A. Verification

The test suite (`pytest`, 158 tests) checks the claims of Section 2:

| claim | checked by |
|---|---|
| the simulator is `CartPole-v1` | identical trajectories and identical episode returns from the same start states (`test_physics`, `test_simulate`) |
| RK4 matches an independent engine | within $10^{-4}$ of MuJoCo after 10 s of random forcing, and within $10^{-5}$ for a body with changed mass and length; closed-loop returns agree to 0.1 % (`test_physics`, `test_simulate`) |
| the integrators behave as described | RK4 and semi-implicit Euler conserve energy, explicit Euler injects it (`test_physics`) |
| episodes are reproducible and independent | the same seed gives the same episode; enabling a perturbation leaves the other random streams unchanged; push frequency and size match their settings (`test_tasks`) |
| vectorization changes nothing | the batched rollout equals one network and one episode at a time with every perturbation on; the batched forward pass equals per-network passes (`test_simulate`, `test_network`) |
| the operators are the ones specified | tournament win frequencies match $\binom{r-1}{k-1}/\binom{n}{k}$; crossover only rearranges parental genes per locus; neuron crossover never splits a neuron; the headless control keeps whole neurons of one parent and draws the others at random; mutation rate and step size; elites are never mutated; ties keep incumbents (`test_ga`) |
| the initialization is as stated | unit-variance pre-activations; neuron groups cover exactly each neuron's incoming weights and bias (`test_network`) |
| the protocol cannot leak test data | disjoint seed ranges; the returned network is the best validated one; the episode budget is counted exactly (`test_train`) |
| the classical controllers are correct | the Riccati solution satisfies the equation and equals the converged recursion; the closed loop is stable for the nominal and every corner of the randomized physics; energy pumping never removes energy below the upright level; the LQR scores like the equivalent linear network (`test_reference`) |
| the statistics are right | Wilson, sign-flip, McNemar, Holm and $A_{12}$ against known values; the sign-flip test has size α without an effect; the detectable effect matches the normal approximation; runs are paired by seed, not by position (`test_benchmark`) |
