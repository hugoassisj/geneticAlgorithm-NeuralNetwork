import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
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


VARIANTS = ("ga:neuron", "ga:gene", "ga:none", "random-search")


def record_path(task: str, variant: str) -> Path:
    return OUTPUT / task / f"{variant.replace(':', '-')}.json"


def initial_config(task: str, crossover: str) -> TrainConfig:
    recipe = INITIAL_RECIPES[task]
    return TrainConfig(task=TASKS[task], hidden=tuple(recipe.hidden), ga=replace(recipe.ga, crossover=crossover),
                       generations=recipe.generations, episodes=recipe.episodes)


def random_search_grid(baseline: TrainConfig) -> list[TrainConfig]:
    budget = baseline.episode_budget
    combinations = itertools.product(SPACE["population_size"], SPACE["episodes"])
    return [replace(baseline, ga=replace(baseline.ga, population_size=population),
                                generations=budget // (population * episodes), episodes=episodes)
            for population, episodes in combinations
            if (population, episodes) != (baseline.ga.population_size, baseline.episodes)]


def sampled_config(task: str, budget: int, crossover: str, rng: np.random.Generator) -> TrainConfig:
    population = int(rng.choice(SPACE["population_size"]))
    episodes = int(rng.choice(SPACE["episodes"]))
    ga = GAConfig(
        population_size=population,
        tournament_size=int(rng.choice(SPACE["tournament_size"])),
        mutation_sigma=round(log_uniform(rng, *SPACE["mutation_sigma"]), 3),
        mutation_rate=round(log_uniform(rng, *SPACE["mutation_rate"]), 3),
        crossover=crossover,
    )
    return TrainConfig(task=TASKS[task], hidden=(int(rng.choice(SPACE["hidden"])),), ga=ga,
                       generations=budget // (population * episodes), episodes=episodes)


def transferred_config(task: str, budget: int, source: str, variant: str) -> TrainConfig:
    report = json.loads(record_path(source, variant).read_text())
    chosen = report["configs"][report["selected"]]
    ga = GAConfig(**chosen["ga"])
    return TrainConfig(task=TASKS[task], hidden=tuple(chosen["hidden"]), ga=ga,
                       generations=budget // (ga.population_size * chosen["episodes"]), episodes=chosen["episodes"])


def validation_score(job: tuple[int, TrainConfig]) -> dict:
    index, config = job
    result = train(config, log=None)
    return {"config": index, "seed": config.seed, "validation_score": round(result.validation_score, 2),
            "generations_to_solve": result.generations_to_solve, "seconds": round(result.seconds, 1)}


def resume(path: Path, configs: list[dict], environment_now: dict) -> tuple[dict, dict[tuple[int, int], dict]]:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"configs": configs, "environment": environment_now}) + "\n")
        return environment_now, {}
    header, *lines = path.read_text().splitlines()
    started = json.loads(header)
    if started["configs"] != configs or started["environment"]["code_version"] != environment_now["code_version"]:
        raise SystemExit(f"{path} holds runs of other configurations or another code version; delete it to start over")
    done, kept = {}, [header]
    for line in lines:
        try:
            run = json.loads(line)
        except json.JSONDecodeError:
            break
        done[run["config"], run["seed"]] = run
        kept.append(line)
    if len(kept) <= len(lines):
        path.write_text("\n".join(kept) + "\n")
    print(f"resuming from {path.relative_to(ROOT)}: {len(done)} runs already done", flush=True)
    return started["environment"], done


def evaluate(configs: list[TrainConfig], indices: list[int], seeds: list[int], workers: int | None,
             journal: Path, done: dict[tuple[int, int], dict]) -> list[dict]:
    wanted = [(index, seed) for seed in seeds for index in indices]
    runs = [done[key] for key in wanted if key in done]
    jobs = [(index, replace(configs[index], seed=seed)) for index, seed in wanted if (index, seed) not in done]
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for future in as_completed([executor.submit(validation_score, job) for job in jobs]):
            run = future.result()
            runs.append(run)
            with journal.open("a") as file:
                file.write(json.dumps(run) + "\n")
            print(f"  config {run['config']:2d} seed {run['seed']}: validation {run['validation_score']:7.1f} "
                  f"({run['seconds']:.0f} s)", flush=True)
    return sorted(runs, key=lambda run: (run["config"], run["seed"]))


def journal_path(task: str, variant: str) -> Path:
    return record_path(task, variant).with_suffix(".partial.jsonl")


def mean_scores(runs: list[dict]) -> dict[int, float]:
    by_config: dict[int, list[float]] = {}
    for run in runs:
        by_config.setdefault(run["config"], []).append(run["validation_score"])
    return {index: float(np.mean(scores)) for index, scores in by_config.items()}


def tune(task: str, variant: str, candidates: int, transfer_from: list[str], screening_seeds: list[int],
         confirmation_seeds: list[int], finalists: int, workers: int | None) -> dict:
    method, _, crossover = variant.partition(":")
    budget = initial_config(task, "neuron").episode_budget
    if method == "random-search":
        baseline = replace(transferred_config(task, budget, task, "ga:neuron"), method=method)
        configs = [baseline, *random_search_grid(baseline)]
    else:
        baseline = initial_config(task, crossover)
        rng = np.random.default_rng(list(TASKS).index(task))
        configs = [baseline, *(transferred_config(task, budget, source, variant) for source in transfer_from)]
        configs += [sampled_config(task, budget, crossover, rng) for _ in range(candidates)]
    journal = journal_path(task, variant)
    environment_at_start, done = resume(journal, json.loads(json.dumps([config_as_dict(c) for c in configs])),
                                        environment())
    print(f"{task}: budget {baseline.episode_budget:,} training episodes per run, {len(configs)} configurations",
          flush=True)
    screening = evaluate(configs, list(range(len(configs))), screening_seeds, workers, journal, done)
    ranked = sorted((item for item in mean_scores(screening).items() if item[0] != 0), key=lambda item: -item[1])
    shortlist = [0, *sorted(index for index, _ in ranked[:finalists])]
    confirmation = evaluate(configs, shortlist, confirmation_seeds, workers, journal, done)
    final = mean_scores([run for run in screening + confirmation if run["config"] in shortlist])
    winner = max((index for index in shortlist if index != 0), key=lambda index: final[index])
    if final[0] >= final[winner]:
        winner = 0
    print(f"{task}, {variant}: selected configuration {winner} (mean validation {final[winner]:.1f}; "
          f"starting configuration {final[0]:.1f})")
    return {
        "task": task,
        "variant": variant,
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
    parser = argparse.ArgumentParser(description="Random search over the settings of one method, at the task's "
                                                 "episode budget, with a screening and a confirmation stage, "
                                                 "scored on validation episodes only.")
    parser.add_argument("tasks", nargs="+", choices=list(INITIAL_RECIPES))
    parser.add_argument("--variant", choices=VARIANTS, default="ga:neuron",
                        help="random-search tries every population size and episode count of the space instead")
    parser.add_argument("--candidates", type=int, default=16, help="random configurations besides the initial settings")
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
        report = tune(task, args.variant, args.candidates, args.transfer_from, seeds[:args.screening_runs],
                      seeds[args.screening_runs:], args.finalists, args.workers)
        output = record_path(task, args.variant)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=1))
        journal_path(task, args.variant).unlink()
        print(f"wrote {output.relative_to(ROOT)}\n")


if __name__ == "__main__":
    main()
