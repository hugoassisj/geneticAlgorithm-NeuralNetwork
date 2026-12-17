import argparse
import dataclasses
import json
from pathlib import Path

from ga_nn.reference import VALIDATION_TUNED, tune_on_validation, tuning_grid
from ga_nn.tasks import TASKS

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "tuning" / "classical.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="Grid search of the classical controllers' settings on the "
                                                 "validation episodes; checks the result against VALIDATION_TUNED.")
    parser.add_argument("tasks", nargs="*", help=f"any of {', '.join(VALIDATION_TUNED)} (default: all)")
    tasks = parser.parse_args().tasks or list(VALIDATION_TUNED)
    if unknown := set(tasks) - set(VALIDATION_TUNED):
        parser.error(f"unknown task: {', '.join(sorted(unknown))}")
    report = {}
    for name in tasks:
        result = tune_on_validation(TASKS[name])
        grid = tuning_grid(TASKS[name])
        report[name] = {
            "grid": {key: list(values) for key, values in grid.items()},
            "candidates": result.candidates,
            "selected": dataclasses.asdict(result.settings),
            "validation_score": round(result.validation_score, 2),
        }
        matches = result.settings == VALIDATION_TUNED[name]
        print(f"{name}: {result.candidates} candidates, best validation score {result.validation_score:.2f}, "
              f"{'matches' if matches else 'DIFFERS FROM'} VALIDATION_TUNED", flush=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=1, default=str))
    print(f"wrote {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
