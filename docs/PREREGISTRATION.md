# Preregistration: confirmatory experiment on crossover in swing-up

This file was committed **before** the confirmatory experiment below was run. Git history records the
commit that added it and the later commit that added the confirmatory results.

## Background

The primary benchmark (`results/swingup.json`, seeds 100–109) compared four variants on `swingup`. Its
paired comparisons were exploratory: the hypothesis below was not stated in advance, and six comparisons
were made without correction. The largest difference between GA variants was:

| comparison (seeds 100–109) | mean test-score difference | p (sign-flip) | solved by only one | p (McNemar) |
|---|---|---|---|---|
| `ga:neuron` vs `ga:gene` | +43.7 | 0.006 | 7 / 0 | 0.016 |
| `ga:neuron` vs `ga:none` | +7.0 | 0.486 | 3 / 2 | 1.000 |

The proposed explanation is the *competing conventions* problem (Montana & Davis, 1989; Whitley et al.,
1990). Gene-level uniform crossover recombines single weights from two networks whose hidden neurons
may play different roles in a different order, which disrupts both parents' solutions. Neuron-level
crossover exchanges each hidden neuron's incoming weights and bias as one unit.

## Hypotheses

- **H1 (primary).** On `swingup`, the GA with neuron-level crossover (`ga:neuron`) reaches a different
  mean test score from the GA with gene-level crossover (`ga:gene`). The predicted direction is
  `ga:neuron` > `ga:gene`.
- **H2 (secondary).** `ga:neuron` solves more runs than `ga:gene`.
- **E1 (estimation only, no hypothesis test).** The difference between `ga:neuron` and mutation only
  (`ga:none`). The exploratory data do not support a directional claim. This difference is reported
  as an estimate with a 95 % interval and is not counted as confirmation of anything.

## Design

- Task, network, GA settings, budget, validation and test protocol: exactly as in the primary benchmark
  (the `swingup` recipe in `ga_nn/train.py`; training code unchanged since commit `fc2b01a`).
- Variants: `ga:neuron`, `ga:gene`, `ga:none`.
- **Fresh seeds 200–219** (N = 20 paired runs per variant), never used before; the same 100 test
  episodes as every other experiment.
- Command, run once, with no reruns and no exclusions:

```bash
python -m ga_nn benchmark --task swingup --runs 20 --first-seed 200 \
    --variants ga:neuron ga:gene ga:none --output results/confirmatory_swingup.json
```

## Analysis plan

- **H1**: exact two-sided paired sign-flip test of the mean test-score difference over the 20 seeds,
  α = 0.05. With exactly 20 pairs all 2²⁰ sign patterns are enumerated.
- **H2**: exact two-sided McNemar test on the solved/unsolved outcomes, α = 0.05.
- The H1 and H2 p-values are adjusted with Holm's method, and both adjusted values are reported.
- Effect size: Vargha–Delaney A₁₂ (the probability that a `ga:neuron` run scores higher than a
  `ga:gene` run) and the mean difference with a 95 % paired bootstrap interval.
- **E1**: mean difference `ga:neuron` − `ga:none` with a 95 % paired bootstrap interval.
- The outcome is reported whatever it is, in `docs/PAPER.md` and the README, next to the exploratory
  result.

---

*Note added on 2026-12-17, after the experiment. The text above is unchanged since it was committed. The
files it names were later moved: `results/swingup.json` is now `results/exploratory/swingup.json` and
`results/confirmatory_swingup.json` is now `results/confirmatory/swingup.json`. The outcome is reported
in Section 4.3 of [PAPER.md](PAPER.md). The commit metadata was later rewritten without changing any file:
commit `fc2b01a` is now `bbaecd1`, and this plan was committed as `59b6176`, now `81c22e3`.*
