import dataclasses
import json
import math
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import gym_check, mujoco_check
from .model import Controller, save_controller
from .simulate import Evaluator
from .train import TrainConfig, evaluation_seeds, train

Job = tuple[str, TrainConfig, int, Path | None]


@dataclass(frozen=True)
class RunRecord:
    variant: str
    task: str
    seed: int
    generations: int
    episodes_simulated: int
    seconds: float
    validation_score: float
    test_score: float
    solved_score: float
    solved: bool
    gymnasium_score: float | None = None
    mujoco_score: float | None = None
    mujoco_solved: bool | None = None
    best_history: tuple[float, ...] = ()
    mean_history: tuple[float, ...] = ()


def model_filename(task: str, variant: str, seed: int) -> str:
    return f"{task}_{variant.replace(':', '-')}_seed{seed}.npz"


def run_once(job: Job) -> RunRecord:
    variant, config, test_episodes, models_dir = job
    task = config.task
    result = train(config, log=None)
    if models_dir is not None:
        save_controller(Path(models_dir) / model_filename(task.name, variant, config.seed),
                        Controller(task, result.network, result.genome))

    seeds = evaluation_seeds("test", test_episodes)
    test_score = float(Evaluator(task, result.network)(result.genome, seeds)[0])
    gymnasium_score = None
    if gym_check.is_cartpole_v1(task):
        gymnasium_score = float(np.mean(gym_check.gymnasium_returns(result.network, result.genome, seeds,
                                                                    task.max_steps)))
    mujoco_score = None
    if mujoco_check.is_available():
        mujoco_score = float(np.mean(mujoco_check.mujoco_returns(task, result.network, result.genome, seeds)))

    return RunRecord(
        variant=variant,
        task=task.name,
        seed=int(config.seed),
        generations=result.generations,
        episodes_simulated=result.episodes_simulated,
        seconds=round(result.seconds, 2),
        validation_score=round(result.validation_score, 2),
        test_score=round(test_score, 2),
        solved_score=task.solved_score,
        solved=test_score >= task.solved_score,
        gymnasium_score=None if gymnasium_score is None else round(gymnasium_score, 2),
        mujoco_score=None if mujoco_score is None else round(mujoco_score, 2),
        mujoco_solved=None if mujoco_score is None else mujoco_score >= task.solved_score,
        best_history=tuple(round(stats.best, 2) for stats in result.history),
        mean_history=tuple(round(stats.mean, 2) for stats in result.history),
    )


def describe(record: RunRecord) -> str:
    verdict = "solved" if record.solved else "not solved"
    return (f"  {record.variant:<18} seed {record.seed:3d}: test {record.test_score:6.1f} ({verdict}), "
            f"{record.generations} generations, {record.seconds:.0f}s")


def run_benchmark(
    variants: dict[str, TrainConfig],
    runs: int,
    test_episodes: int = 100,
    workers: int | None = None,
    first_seed: int = 0,
    progress: Callable[[str], None] | None = print,
    models_dir: Path | None = None,
) -> list[RunRecord]:
    jobs = [
        (name, dataclasses.replace(config, seed=seed), test_episodes, models_dir)
        for seed in range(first_seed, first_seed + runs)
        for name, config in variants.items()
    ]
    report = progress or (lambda message: None)

    def collect(outcomes) -> list[RunRecord]:
        records = []
        for record in outcomes:
            report(describe(record))
            records.append(record)
        return records

    if workers == 1:
        return collect(map(run_once, jobs))
    with ProcessPoolExecutor(max_workers=workers) as executor:
        return collect(executor.map(run_once, jobs))


def wilson_interval(successes: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    if trials == 0:
        return (0.0, 1.0)
    p = successes / trials
    centre = (p + z * z / (2 * trials)) / (1 + z * z / trials)
    half_width = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / (1 + z * z / trials)
    return (max(0.0, centre - half_width), min(1.0, centre + half_width))


def bootstrap_median_interval(values: Sequence[float], resamples: int = 10_000, seed: int = 0) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    medians = np.median(rng.choice(values, size=(resamples, len(values)), replace=True), axis=1)
    low, high = np.percentile(medians, [2.5, 97.5])
    return (float(low), float(high))


@dataclass(frozen=True)
class Summary:
    variant: str
    runs: int
    solved: int
    success_interval: tuple[float, float]
    median_test: float
    median_interval: tuple[float, float]
    quartiles: tuple[float, float]
    median_episodes_to_solve: float | None
    median_seconds: float
    median_gymnasium: float | None
    mujoco_solved: int | None
    median_mujoco: float | None


def median_or_none(values: Sequence[float]) -> float | None:
    return float(np.median(values)) if len(values) else None


def summarize(records: Sequence[RunRecord]) -> list[Summary]:
    summaries = []
    for variant in dict.fromkeys(record.variant for record in records):
        group = [record for record in records if record.variant == variant]
        scores = [record.test_score for record in group]
        solved = [record for record in group if record.solved]
        mujoco = [record for record in group if record.mujoco_score is not None]
        first_quartile, third_quartile = np.percentile(scores, [25, 75])
        summaries.append(Summary(
            variant=variant,
            runs=len(group),
            solved=len(solved),
            success_interval=wilson_interval(len(solved), len(group)),
            median_test=float(np.median(scores)),
            median_interval=bootstrap_median_interval(scores),
            quartiles=(float(first_quartile), float(third_quartile)),
            median_episodes_to_solve=median_or_none([record.episodes_simulated for record in solved]),
            median_seconds=float(np.median([record.seconds for record in group])),
            median_gymnasium=median_or_none([r.gymnasium_score for r in group if r.gymnasium_score is not None]),
            mujoco_solved=sum(bool(record.mujoco_solved) for record in mujoco) if mujoco else None,
            median_mujoco=median_or_none([record.mujoco_score for record in mujoco]),
        ))
    return summaries


def format_table(summaries: Sequence[Summary]) -> str:
    show_mujoco = any(summary.median_mujoco is not None for summary in summaries)
    show_gymnasium = any(summary.median_gymnasium is not None for summary in summaries)
    header = ["variant", "solved", "success 95% CI", "median test score [95% CI]", "IQR",
              "median episodes to solve", "median time"]
    if show_mujoco:
        header += ["solved in MuJoCo", "median MuJoCo score"]
    if show_gymnasium:
        header.append("median Gymnasium score")

    def number(value: float | None, pattern: str = "{:.1f}") -> str:
        return "—" if value is None else pattern.format(value)

    rows = []
    for s in summaries:
        row = [
            s.variant,
            f"{s.solved}/{s.runs}",
            f"{100 * s.success_interval[0]:.0f}–{100 * s.success_interval[1]:.0f} %",
            f"{s.median_test:.1f} [{s.median_interval[0]:.1f}, {s.median_interval[1]:.1f}]",
            f"{s.quartiles[0]:.1f}–{s.quartiles[1]:.1f}",
            number(s.median_episodes_to_solve, "{:,.0f}"),
            f"{s.median_seconds:.0f} s",
        ]
        if show_mujoco:
            row += [f"{s.mujoco_solved}/{s.runs}", number(s.median_mujoco)]
        if show_gymnasium:
            row.append(number(s.median_gymnasium))
        rows.append(row)
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in rows])


def save_records(path: Path, records: Sequence[RunRecord], variants: dict[str, TrainConfig]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "variants": {
            name: {
                "task": json.loads(config.task.to_json()),
                "hidden": list(config.hidden),
                "activation": config.activation,
                "ga": dataclasses.asdict(config.ga),
                "generations": config.generations,
                "episodes": config.episodes,
                "validation_episodes": config.validation_episodes,
                "method": config.method,
            }
            for name, config in variants.items()
        },
        "runs": [dataclasses.asdict(record) for record in records],
    }
    path.write_text(json.dumps(payload, indent=1))
