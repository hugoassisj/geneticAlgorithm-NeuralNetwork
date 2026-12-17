# Pre-trained controllers

Each file is the network returned by one run of the main benchmark (`results/main/<task>.json`): among
the runs of `ga:neuron` that solved the task, the one whose test score is closest to their median (on a
tie, the lower seed). Scores are mean returns over the 100 test episodes.

| file | run seed | test score | MuJoCo score | solved threshold |
|---|---|---|---|---|
| `balance.npz` | 100 | 500.0 | 500.0 | 475 |
| `setpoint.npz` | 127 | 911.9 | 911.9 | 850 |
| `swingup.npz` | 104 | 440.3 | 440.3 | 350 |
| `swingup-setpoint.npz` | 105 | 868.3 | 868.3 | 700 |

Replay one with `python -m ga_nn play models/<file> --mujoco`, or drive it with `--interactive`.
`python scripts/make_figures.py models` regenerates this folder.
