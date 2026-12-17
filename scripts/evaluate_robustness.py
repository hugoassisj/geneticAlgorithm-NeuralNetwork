import argparse
import json
from pathlib import Path

import numpy as np

from ga_nn.benchmark import interquartile_mean, markdown_table, model_filename
from ga_nn.cli import positive_int
from ga_nn.model import load_controller
from ga_nn.reference import (
    A_PRIORI,
    PERTURBATION_TUNED,
    VALIDATION_TUNED,
    reference_controller,
    reference_returns,
)
from ga_nn.simulate import Evaluator
from ga_nn.tasks import ALL_PERTURBATIONS, TASKS, evaluation_seeds

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "robustness.json"
TASK_ORDER = ["balance", "setpoint", "swingup", "swingup-setpoint"]
CONDITIONS = {
    "nominal": {},
    "pushes": {"push_probability": 0.02},
    "physics": {"randomize_physics": True},
    "noise": {"observation_noise": 0.05},
    "all three": ALL_PERTURBATIONS,
}
EXPERIMENTS = {
    RESULTS / "main": "{variant}",
    RESULTS / "perturbed-training": "{variant} trained with perturbations",
}


def evolved_scores(task: str, models: list[Path], test_seeds: list[int]) -> dict[str, list[float]]:
    controllers = [load_controller(path) for path in models]
    network = controllers[0].network
    population = np.stack([controller.genome for controller in controllers])
    scores = {}
    if any(controller.task.max_steps != TASKS[task].max_steps for controller in controllers):
        raise ValueError(f"{task}: every controller must be scored on the preset episode length")
    for condition, options in CONDITIONS.items():
        variation = TASKS[task].with_options(**options)
        scores[condition] = [round(float(score), 2) for score in Evaluator(variation, network)(population, test_seeds)]
    return scores


REFERENCE_DESIGNS = {"reference, a priori": lambda task: A_PRIORI,
                     "reference, tuned on validation": lambda task: VALIDATION_TUNED[task],
                     "reference, tuned under perturbations": lambda task: PERTURBATION_TUNED[task]}


def reference_scores(task: str, settings, test_seeds: list[int]) -> dict[str, list[float]]:
    scores = {}
    for condition, options in CONDITIONS.items():
        variation = TASKS[task].with_options(**options)
        controller = reference_controller(variation, settings)
        scores[condition] = [round(float(reference_returns(variation, controller, test_seeds).mean()), 2)]
    return scores


def evaluate_all(test_episodes: int) -> dict:
    test_seeds = evaluation_seeds("test", test_episodes)
    report = {"conditions": CONDITIONS, "test_episodes": test_episodes, "tasks": {}}
    for task in TASK_ORDER:
        entry = {}
        for directory, label in EXPERIMENTS.items():
            path = directory / f"{task}.json"
            if not path.exists():
                continue
            runs = json.loads(path.read_text())["runs"]
            for variant in dict.fromkeys(run["variant"] for run in runs):
                seeds = sorted(run["seed"] for run in runs if run["variant"] == variant)
                models = [directory / "models" / model_filename(task, variant, seed) for seed in seeds]
                name = label.format(variant=variant)
                entry[name] = {"seeds": seeds, "scores": evolved_scores(task, models, test_seeds)}
                print(f"{task:<17} {name:<40} {len(seeds)} controllers evaluated")
        for design, settings_for in REFERENCE_DESIGNS.items():
            entry[design] = {"seeds": [], "scores": reference_scores(task, settings_for(task), test_seeds)}
            print(f"{task:<17} {design:<40} evaluated")
        report["tasks"][task] = entry
    return report


def summary_cell(scores: list[float], threshold: float) -> str:
    if len(scores) == 1:
        return f"{scores[0]:.1f}" + (" (solved)" if scores[0] >= threshold else "")
    solved = sum(score >= threshold for score in scores)
    return f"{interquartile_mean(np.array(scores)):.1f} ({solved}/{len(scores)})"


def summary_table(report: dict) -> str:
    header = ["task", "controller", *CONDITIONS]
    rows = []
    for task, entry in report["tasks"].items():
        threshold = TASKS[task].solved_score
        for controller, data in entry.items():
            rows.append([task, controller, *[summary_cell(data["scores"][condition], threshold)
                                            for condition in CONDITIONS]])
    note = "Runs of a method: IQM of the test scores (runs solved / runs). Classical controllers: test score."
    return f"{note}\n\n{markdown_table(header, rows)}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Score every benchmark controller under perturbations unseen in "
                                                 "training, on the held-out test episodes.")
    parser.add_argument("--test-episodes", type=positive_int, default=100)
    report = evaluate_all(parser.parse_args().test_episodes)
    OUTPUT.write_text(json.dumps(report, indent=1))
    print(f"\n{summary_table(report)}\n\nwrote {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
