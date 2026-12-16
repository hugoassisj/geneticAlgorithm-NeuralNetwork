#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

benchmark() { python -m ga_nn benchmark "$@"; }

benchmark --task balance --runs 30 --first-seed 100 \
    --output results/main/balance.json --save-models results/main/models
benchmark --task setpoint --runs 30 --first-seed 100 \
    --output results/main/setpoint.json --save-models results/main/models
benchmark --task swingup --runs 30 --first-seed 100 \
    --output results/main/swingup.json --save-models results/main/models
benchmark --task swingup-setpoint --runs 30 --first-seed 100 --variants ga:neuron \
    --output results/main/swingup-setpoint.json --save-models results/main/models

benchmark --task swingup --runs 20 --first-seed 200 --variants ga:neuron ga:gene ga:none \
    --output results/confirmatory/swingup.json --save-models results/confirmatory/models

for task in balance setpoint swingup; do
    benchmark --task "$task" --runs 30 --first-seed 100 --variants ga:neuron \
        --push-probability 0.02 --randomize-physics --observation-noise 0.05 \
        --output "results/perturbed-training/$task.json" --save-models results/perturbed-training/models
done

for sigma in 0.05 0.1 0.4; do
    benchmark --task setpoint --runs 10 --first-seed 300 --variants ga:neuron --mutation-sigma "$sigma" \
        --output "results/sensitivity/sigma-$sigma.json"
done
for budget in 50:1200 100:600 200:300 400:150; do
    benchmark --task setpoint --runs 10 --first-seed 300 --variants ga:neuron \
        --population "${budget%%:*}" --generations "${budget##*:}" \
        --output "results/sensitivity/population-${budget%%:*}.json"
done

python scripts/evaluate_robustness.py
python scripts/make_diagram.py
python scripts/make_figures.py
