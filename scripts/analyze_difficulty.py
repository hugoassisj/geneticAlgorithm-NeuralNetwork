import json
import time
from pathlib import Path

import numpy as np

from ga_nn.benchmark import wilson_interval
from ga_nn.network import MLP
from ga_nn.simulate import Evaluator
from ga_nn.tasks import TASKS, evaluation_seeds
from ga_nn.train import recipe_for

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "difficulty.json"
NETWORKS = {"balance": 100_000, "setpoint": 10_000, "swingup": 10_000, "swingup-setpoint": 10_000}
BATCH = 250
SEED = 7


def random_network_scores(task_name: str, count: int) -> np.ndarray:
    task = TASKS[task_name]
    network = MLP([task.observation_size, *recipe_for(task_name, "random-search").hidden, 1])
    evaluator = Evaluator(task, network)
    episodes = evaluation_seeds("test", 100)
    rng = np.random.default_rng(SEED)
    scores = []
    for start in range(0, count, BATCH):
        population = np.stack([network.init_genome(rng) for _ in range(min(BATCH, count - start))])
        scores.append(evaluator(population, episodes))
    return np.concatenate(scores)


def summary(task_name: str, scores: np.ndarray) -> dict:
    threshold = TASKS[task_name].solved_score
    solved = int(np.sum(scores >= threshold))
    low, high = wilson_interval(solved, len(scores))
    return {
        "networks": len(scores),
        "solved": solved,
        "solved fraction": solved / len(scores),
        "solved fraction 95% interval": [low, high],
        "networks scoring the maximum": int(np.sum(scores == TASKS[task_name].max_steps)),
        "best score": float(scores.max()),
        "median score": float(np.median(scores)),
        "threshold": threshold,
    }


def main() -> None:
    results = {}
    for task_name, count in NETWORKS.items():
        start = time.perf_counter()
        results[task_name] = summary(task_name, random_network_scores(task_name, count))
        print(f"{task_name}: {results[task_name]} ({time.perf_counter() - start:.0f} s)")
    OUTPUT.write_text(json.dumps(results, indent=2) + "\n")
    print(f"wrote {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
