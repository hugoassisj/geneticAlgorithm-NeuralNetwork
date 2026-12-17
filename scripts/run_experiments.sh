#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

benchmark() { python -m ga_nn benchmark "$@"; }

python scripts/tune_classical.py
python scripts/tune_classical.py --perturbed
python scripts/tune.py setpoint
python scripts/tune.py swingup --candidates 12 --finalists 3 --confirmation-runs 5
python scripts/tune.py swingup-setpoint --candidates 0 --transfer-from setpoint swingup \
    --screening-runs 5 --confirmation-runs 0 --finalists 2
for variant in ga:gene ga:none; do
    python scripts/tune.py setpoint --variant "$variant"
    python scripts/tune.py swingup --variant "$variant" --candidates 12 --finalists 3 --confirmation-runs 5
    python scripts/tune.py swingup-setpoint --variant "$variant" --candidates 0 --transfer-from setpoint swingup \
        --screening-runs 5 --confirmation-runs 0 --finalists 2
done
python scripts/tune.py setpoint swingup swingup-setpoint --variant random-search \
    --screening-runs 3 --confirmation-runs 4 --finalists 2

for task in balance setpoint swingup swingup-setpoint; do
    benchmark --task "$task" --runs 30 --first-seed 100 \
        --output "results/main/$task.json" --save-models results/main/models
done

for task in balance setpoint swingup swingup-setpoint; do
    benchmark --task "$task" --runs 30 --first-seed 100 --variants ga:neuron \
        --push-probability 0.02 --randomize-physics --observation-noise 0.05 \
        --output "results/perturbed-training/$task.json" --save-models results/perturbed-training/models
done

benchmark --task swingup --runs 30 --first-seed 100 --variants ga:headless \
    --output results/headless/swingup.json --save-models results/headless/models

benchmark --task swingup-setpoint --runs 30 --first-seed 100 --variants ga:none \
    --hidden 16 --population 50 --episodes 2 --generations 8000 \
    --tournament 8 --mutation-rate 0.075 --mutation-sigma 0.597 \
    --output results/shared-settings/swingup-setpoint.json --save-models results/shared-settings/models

python scripts/evaluate_robustness.py
python scripts/analyze_behavior.py
python scripts/analyze_difficulty.py
python scripts/make_diagram.py
python scripts/make_figures.py
