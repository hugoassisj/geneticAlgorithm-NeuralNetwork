import argparse
import dataclasses
import json
from pathlib import Path

from ga_nn.reference import PERTURBATION_TUNED, VALIDATION_TUNED, tune_on_validation, tuning_grid
from ga_nn.tasks import ALL_PERTURBATIONS, TASKS

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "tuning" / "classical.json"
PERTURBED_OUTPUT = ROOT / "results" / "tuning" / "classical-perturbed.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="Grid search of the classical controllers' settings on the "
                                                 "validation episodes; checks the result against VALIDATION_TUNED, "
                                                 "or PERTURBATION_TUNED with --perturbed.")
    parser.add_argument("tasks", nargs="*", help=f"any of {', '.join(VALIDATION_TUNED)} (default: all)")
    parser.add_argument("--perturbed", action="store_true",
                        help="tune on validation episodes with pushes, randomized physics and sensor noise")
    arguments = parser.parse_args()
    tasks = arguments.tasks or list(VALIDATION_TUNED)
    if unknown := set(tasks) - set(VALIDATION_TUNED):
        parser.error(f"unknown task: {', '.join(sorted(unknown))}")
    expected, output = (PERTURBATION_TUNED, PERTURBED_OUTPUT) if arguments.perturbed else (VALIDATION_TUNED, OUTPUT)
    expected_name = "PERTURBATION_TUNED" if arguments.perturbed else "VALIDATION_TUNED"
    report = {}
    for name in tasks:
        task = TASKS[name].with_options(**ALL_PERTURBATIONS) if arguments.perturbed else TASKS[name]
        result = tune_on_validation(task)
        grid = tuning_grid(task)
        report[name] = {
            "grid": {key: list(values) for key, values in grid.items()},
            "candidates": result.candidates,
            "selected": dataclasses.asdict(result.settings),
            "validation_score": round(result.validation_score, 2),
        }
        matches = result.settings == expected.get(name)
        print(f"{name}: {result.candidates} candidates, best validation score {result.validation_score:.2f}, "
              f"{'matches' if matches else 'DIFFERS FROM'} {expected_name}", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=1, default=str))
    print(f"wrote {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
