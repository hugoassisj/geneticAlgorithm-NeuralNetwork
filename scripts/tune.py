import argparse
import dataclasses
import itertools
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from ga_nn.benchmark import config_as_dict, environment
from ga_nn.ga import GAConfig
from ga_nn.tasks import TASKS
from ga_nn.train import Recipe, TrainConfig, train

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "tuning"
INITIAL_RECIPES = {
    "setpoint": Recipe(hidden=(16,), generations=300, episodes=4, ga=GAConfig(population_size=200)),
    "swingup": Recipe(hidden=(16,), generations=1000, episodes=3, ga=GAConfig(population_size=200)),
    "swingup-setpoint": Recipe(hidden=(24,), generations=1000, episodes=4, ga=GAConfig(population_size=200)),
}
SPACE = {
    "hidden": [8, 16, 32, 64],
    "population_size": [50, 100, 200, 400],
    "episodes": [2, 4, 8],
    "tournament_size": [2, 3, 5, 8],
    "mutation_sigma": (0.05, 1.0),
    "mutation_rate": (0.02, 0.5),
}


def log_uniform(rng: np.random.Generator, low: float, high: float) -> float:
    return float(np.exp(rng.uniform(np.log(low), np.log(high))))


def initial_config(task: str) -> TrainConfig:
    recipe = INITIAL_RECIPES[task]
    return TrainConfig(task=TASKS[task], hidden=tuple(recipe.hidden), ga=recipe.ga, generations=recipe.generations,
                       episodes=recipe.episodes)


def random_search_grid(baseline: TrainConfig) -> list[TrainConfig]:
    budget = baseline.episode_budget
    combinations = itertools.product(SPACE["population_size"], SPACE["episodes"])
    return [dataclasses.replace(baseline, ga=dataclasses.replace(baseline.ga, population_size=population),
                                generations=budget // (population * episodes), episodes=episodes)
            for population, episodes in combinations
            if (population, episodes) != (baseline.ga.population_size, baseline.episodes)]


def sampled_config(task: str, budget: int, rng: np.random.Generator) -> TrainConfig:
    population = int(rng.choice(SPACE["population_size"]))
    episodes = int(rng.choice(SPACE["episodes"]))
    ga = GAConfig(
        population_size=population,
        tournament_size=int(rng.choice(SPACE["tournament_size"])),
        mutation_sigma=round(log_uniform(rng, *SPACE["mutation_sigma"]), 3),
        mutation_rate=round(log_uniform(rng, *SPACE["mutation_rate"]), 3),
    )
    return TrainConfig(task=TASKS[task], hidden=(int(rng.choice(SPACE["hidden"])),), ga=ga,
                       generations=budget // (population * episodes), episodes=episodes)


def transferred_config(task: str, budget: int, source: str) -> TrainConfig:
    report = json.loads((OUTPUT / f"{source}.json").read_text())
    chosen = report["configs"][report["selected"]]
    ga = GAConfig(**chosen["ga"])
    return TrainConfig(task=TASKS[task], hidden=tuple(chosen["hidden"]), ga=ga,
                       generations=budget // (ga.population_size * chosen["episodes"]), episodes=chosen["episodes"])


def validation_score(job: tuple[int, TrainConfig]) -> dict:
    index, config = job
    result = train(config, log=None)
    return {"config": index, "seed": config.seed, "validation_score": round(result.validation_score, 2),
            "generations_to_solve": result.generations_to_solve, "seconds": round(result.seconds, 1)}


def evaluate(configs: list[TrainConfig], indices: list[int], seeds: list[int], workers: int | None) -> list[dict]:
    jobs = [(index, dataclasses.replace(configs[index], seed=seed)) for seed in seeds for index in indices]
    runs = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for future in as_completed([executor.submit(validation_score, job) for job in jobs]):
            run = future.result()
            runs.append(run)
            print(f"  config {run['config']:2d} seed {run['seed']}: validation {run['validation_score']:7.1f} "
                  f"({run['seconds']:.0f} s)", flush=True)
    return sorted(runs, key=lambda run: (run["config"], run["seed"]))


def mean_scores(runs: list[dict]) -> dict[int, float]:
    by_config: dict[int, list[float]] = {}
    for run in runs:
        by_config.setdefault(run["config"], []).append(run["validation_score"])
    return {index: float(np.mean(scores)) for index, scores in by_config.items()}


def tune(task: str, method: str, candidates: int, transfer_from: list[str], screening_seeds: list[int],
         confirmation_seeds: list[int], finalists: int, workers: int | None) -> dict:
    environment_at_start = environment()
    budget = initial_config(task).episode_budget
    if method == "random-search":
        baseline = dataclasses.replace(transferred_config(task, budget, task), method=method)
        configs = [baseline, *random_search_grid(baseline)]
    else:
        baseline = initial_config(task)
        rng = np.random.default_rng(list(TASKS).index(task))
        configs = [baseline, *(transferred_config(task, budget, source) for source in transfer_from)]
        configs += [sampled_config(task, budget, rng) for _ in range(candidates)]
    print(f"{task}: budget {baseline.episode_budget:,} training episodes per run, {len(configs)} configurations",
          flush=True)
    screening = evaluate(configs, list(range(len(configs))), screening_seeds, workers)
    ranked = sorted((item for item in mean_scores(screening).items() if item[0] != 0), key=lambda item: -item[1])
    shortlist = [0, *sorted(index for index, _ in ranked[:finalists])]
    confirmation = evaluate(configs, shortlist, confirmation_seeds, workers)
    final = mean_scores([run for run in screening + confirmation if run["config"] in shortlist])
    winner = max((index for index in shortlist if index != 0), key=lambda index: final[index])
    if final[0] >= final[winner]:
        winner = 0
    print(f"{task}: selected configuration {winner} (mean validation {final[winner]:.1f}; "
          f"starting configuration {final[0]:.1f})")
    return {
        "task": task,
        "method": method,
        "environment": environment_at_start,
        "episode_budget": baseline.episode_budget,
        "space": SPACE,
        "transferred_from": transfer_from,
        "screening_seeds": screening_seeds,
        "confirmation_seeds": confirmation_seeds,
        "configs": [config_as_dict(config) for config in configs],
        "runs": screening + confirmation,
        "shortlist": shortlist,
        "mean_validation": {str(index): round(score, 2) for index, score in final.items()},
        "selected": winner,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Random search with successive halving over the GA and network "
                                                 "settings, at the task's episode budget, scored on validation "
                                                 "episodes only.")
    parser.add_argument("tasks", nargs="+", choices=list(INITIAL_RECIPES))
    parser.add_argument("--method", choices=["ga", "random-search"], default="ga",
                        help="random-search tries every population size and episode count of the space instead")
    parser.add_argument("--candidates", type=int, default=16, help="random configurations besides the recipe")
    parser.add_argument("--transfer-from", nargs="*", default=[], choices=list(INITIAL_RECIPES),
                        help="also try the configuration selected for these tasks, at this task's budget")
    parser.add_argument("--first-seed", type=int, default=1000)
    parser.add_argument("--screening-runs", type=int, default=3)
    parser.add_argument("--confirmation-runs", type=int, default=7)
    parser.add_argument("--finalists", type=int, default=4)
    parser.add_argument("--workers", type=int)
    args = parser.parse_args()
    seeds = list(range(args.first_seed, args.first_seed + args.screening_runs + args.confirmation_runs))
    for task in args.tasks:
        report = tune(task, args.method, args.candidates, args.transfer_from, seeds[:args.screening_runs],
                      seeds[args.screening_runs:], args.finalists, args.workers)
        output = OUTPUT / (f"{task}.json" if args.method == "ga" else f"{task}-{args.method}.json")
        OUTPUT.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=1))
        print(f"wrote {output.relative_to(ROOT)}\n")


if __name__ == "__main__":
    main()
