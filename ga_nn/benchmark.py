import dataclasses
import functools
import itertools
import json
import math
import platform
import subprocess
import sys
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import gymnasium_replay, mujoco_replay
from .model import Controller, save_controller
from .simulate import Evaluator
from .tasks import evaluation_seeds
from .train import TrainConfig, train

Job = tuple[str, TrainConfig, int, Path | None]
DEFAULT_TEST_EPISODES = 100
VARIANT_ORDER = ("ga:neuron", "ga:gene", "ga:none", "random-search")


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
    generations_to_solve: int | None = None
    episodes_to_solve: int | None = None
    best_history: tuple[float, ...] = ()
    mean_history: tuple[float, ...] = ()
    measured_time_to_solve: bool = True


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
    if gymnasium_replay.is_cartpole_v1(task):
        gymnasium_score = float(np.mean(gymnasium_replay.gymnasium_returns(result.network, result.genome, seeds,
                                                                    task.max_steps)))
    mujoco_score = None
    if mujoco_replay.is_available():
        mujoco_score = float(np.mean(mujoco_replay.mujoco_returns(task, result.network, result.genome, seeds)))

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
        generations_to_solve=result.generations_to_solve,
        episodes_to_solve=result.episodes_to_solve,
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
    test_episodes: int = DEFAULT_TEST_EPISODES,
    workers: int | None = None,
    first_seed: int = 0,
    progress: Callable[[str], None] | None = print,
    models_dir: Path | None = None,
    completed: Sequence[RunRecord] = (),
    on_record: Callable[[RunRecord], None] | None = None,
) -> list[RunRecord]:
    done = {(record.variant, record.seed) for record in completed}
    jobs = [
        (name, dataclasses.replace(config, seed=seed), test_episodes, models_dir)
        for seed in range(first_seed, first_seed + runs)
        for name, config in variants.items()
        if (name, seed) not in done
    ]
    records = list(completed)

    def keep(record: RunRecord) -> None:
        if progress:
            progress(describe(record))
        if on_record:
            on_record(record)
        records.append(record)

    if workers == 1:
        for job in jobs:
            keep(run_once(job))
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            for future in as_completed([executor.submit(run_once, job) for job in jobs]):
                keep(future.result())
    order = list(variants)
    return sorted(records, key=lambda record: (record.seed, order.index(record.variant)))


def wilson_interval(successes: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    if trials == 0:
        return (0.0, 1.0)
    p = successes / trials
    center = (p + z * z / (2 * trials)) / (1 + z * z / trials)
    half_width = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / (1 + z * z / trials)
    return (max(0.0, center - half_width), min(1.0, center + half_width))


def interquartile_mean(values: Sequence[float], axis: int = -1) -> np.ndarray:
    ordered = np.sort(np.asarray(values, dtype=float), axis=axis)
    count = ordered.shape[axis]
    cut = count // 4
    return np.take(ordered, range(cut, count - cut), axis=axis).mean(axis=axis)


def bootstrap_interval(values: Sequence[float], statistic: Callable[..., np.ndarray], resamples: int = 10_000,
                       seed: int = 0) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    estimates = statistic(rng.choice(values, size=(resamples, len(values)), replace=True), axis=1)
    low, high = np.percentile(estimates, [2.5, 97.5])
    return (float(low), float(high))


def bootstrap_median_interval(values: Sequence[float], resamples: int = 10_000, seed: int = 0) -> tuple[float, float]:
    return bootstrap_interval(values, np.median, resamples, seed)


@dataclass(frozen=True)
class Summary:
    variant: str
    runs: int
    solved: int
    success_interval: tuple[float, float]
    median_test: float
    median_interval: tuple[float, float]
    iqm: float
    iqm_interval: tuple[float, float]
    quartiles: tuple[float, float]
    solved_on_validation: int | None
    median_episodes_to_solve: float | None
    median_seconds: float
    median_gymnasium: float | None
    mujoco_runs: int
    mujoco_solved: int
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
            iqm=float(interquartile_mean(scores)),
            iqm_interval=bootstrap_interval(scores, interquartile_mean),
            quartiles=(float(first_quartile), float(third_quartile)),
            solved_on_validation=(sum(record.episodes_to_solve is not None for record in group)
                                  if all(record.measured_time_to_solve for record in group) else None),
            median_episodes_to_solve=median_or_none([r.episodes_to_solve for r in group if r.episodes_to_solve]),
            median_seconds=float(np.median([record.seconds for record in group])),
            median_gymnasium=median_or_none([r.gymnasium_score for r in group if r.gymnasium_score is not None]),
            mujoco_runs=len(mujoco),
            mujoco_solved=sum(bool(record.mujoco_solved) for record in mujoco),
            median_mujoco=median_or_none([record.mujoco_score for record in mujoco]),
        ))
    return summaries


def markdown_table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in rows])


def format_table(summaries: Sequence[Summary]) -> str:
    show_mujoco = any(summary.median_mujoco is not None for summary in summaries)
    show_gymnasium = any(summary.median_gymnasium is not None for summary in summaries)
    header = ["variant", "solved", "success 95 % CI", "median test score [95 % CI]", "IQM [95 % CI]",
              "quartiles", "median episodes until solved on validation", "median time"]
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
            f"{s.iqm:.1f} [{s.iqm_interval[0]:.1f}, {s.iqm_interval[1]:.1f}]",
            f"{s.quartiles[0]:.1f}–{s.quartiles[1]:.1f}",
            ("not recorded" if s.solved_on_validation is None else
             f"{number(s.median_episodes_to_solve, '{:,.0f}')} ({s.solved_on_validation}/{s.runs} runs)"),
            f"{s.median_seconds:.0f} s",
        ]
        if show_mujoco:
            row += ["—" if not s.mujoco_runs else f"{s.mujoco_solved}/{s.mujoco_runs}", number(s.median_mujoco)]
        if show_gymnasium:
            row.append(number(s.median_gymnasium))
        rows.append(row)
    return markdown_table(header, rows)


EXACT_SIGN_FLIP_LIMIT = 20


def all_signed_sums(differences: np.ndarray) -> np.ndarray:
    sums = np.zeros(1)
    for difference in differences:
        sums = np.concatenate([sums + difference, sums - difference])
    return sums


def sign_flip_p_value(differences: Sequence[float], resamples: int = 100_000, seed: int = 0) -> float:
    differences = np.asarray(differences, dtype=float)
    count = len(differences)
    observed = abs(differences.sum())
    tolerance = 1e-9 * max(1.0, observed)
    if count <= EXACT_SIGN_FLIP_LIMIT:
        return float(np.mean(np.abs(all_signed_sums(differences)) >= observed - tolerance))
    signs = 1 - 2 * np.random.default_rng(seed).integers(0, 2, size=(resamples, count), dtype=np.int8)
    hits = int(np.sum(np.abs(signs @ differences) >= observed - tolerance))
    return (hits + 1) / (resamples + 1)


def sign_flip_power(effect: float, pairs: int, alpha: float = 0.05, datasets: int = 2000, patterns: int = 4000,
                    seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    flips = 1 - 2 * rng.integers(0, 2, size=(patterns, pairs))
    differences = rng.normal(effect, 1.0, size=(datasets, pairs))
    observed = np.abs(differences.mean(axis=1))
    flipped_means = np.abs(differences @ flips.T) / pairs
    p_values = np.mean(flipped_means >= observed[:, None] - 1e-12, axis=1)
    return float(np.mean(p_values <= alpha))


@functools.cache
def detectable_effect(pairs: int, power: float = 0.8, alpha: float = 0.05) -> float:
    low, high = 0.0, 4.0
    if pairs < 2 or sign_flip_power(high, pairs, alpha) < power:
        return math.inf
    for _ in range(12):
        middle = (low + high) / 2
        if sign_flip_power(middle, pairs, alpha) >= power:
            high = middle
        else:
            low = middle
    return high


def exact_mcnemar_p_value(only_first: int, only_second: int) -> float:
    discordant = only_first + only_second
    if discordant == 0:
        return 1.0
    tail = sum(math.comb(discordant, k) for k in range(min(only_first, only_second) + 1)) / 2**discordant
    return min(1.0, 2 * tail)


def holm_adjusted(p_values: Sequence[float]) -> list[float]:
    order = np.argsort(p_values, kind="stable")
    adjusted = [0.0] * len(p_values)
    running_max = 0.0
    for rank, index in enumerate(order):
        running_max = max(running_max, min(1.0, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = running_max
    return adjusted


def vargha_delaney_a12(first: Sequence[float], second: Sequence[float]) -> float:
    first, second = np.asarray(first, dtype=float)[:, None], np.asarray(second, dtype=float)[None, :]
    return float(np.mean((first > second) + 0.5 * (first == second)))


def bootstrap_mean_interval(values: Sequence[float], resamples: int = 10_000, seed: int = 0) -> tuple[float, float]:
    return bootstrap_interval(values, np.mean, resamples, seed)


@dataclass(frozen=True)
class Comparison:
    first: str
    second: str
    pairs: int
    mean_difference: float
    difference_interval: tuple[float, float]
    a12: float
    detectable_difference: float | None
    score_p_value: float
    only_first_solved: int
    only_second_solved: int
    solved_p_value: float
    score_p_holm: float = math.nan
    solved_p_holm: float = math.nan


def compare(first: str, second: str, pairs: Sequence[tuple[RunRecord, RunRecord]]) -> Comparison:
    first_scores = [a.test_score for a, _ in pairs]
    second_scores = [b.test_score for _, b in pairs]
    differences = np.subtract(first_scores, second_scores)
    spread = float(np.std(differences, ddof=1)) if len(differences) > 1 else math.inf
    only_first = sum(a.solved and not b.solved for a, b in pairs)
    only_second = sum(b.solved and not a.solved for a, b in pairs)
    return Comparison(
        first=first,
        second=second,
        pairs=len(pairs),
        mean_difference=float(differences.mean()),
        difference_interval=bootstrap_mean_interval(differences),
        a12=vargha_delaney_a12(first_scores, second_scores),
        detectable_difference=detectable_effect(len(pairs)) * spread if spread > 0 else None,
        score_p_value=sign_flip_p_value(differences),
        only_first_solved=only_first,
        only_second_solved=only_second,
        solved_p_value=exact_mcnemar_p_value(only_first, only_second),
    )


def paired_comparisons(records: Sequence[RunRecord]) -> list[Comparison]:
    variants = list(dict.fromkeys(record.variant for record in records))
    by_seed = {variant: {r.seed: r for r in records if r.variant == variant} for variant in variants}
    comparisons = []
    for first, second in itertools.combinations(variants, 2):
        seeds = sorted(by_seed[first].keys() & by_seed[second].keys())
        if seeds:
            comparisons.append(compare(first, second, [(by_seed[first][s], by_seed[second][s]) for s in seeds]))
    score_holm = holm_adjusted([c.score_p_value for c in comparisons])
    solved_holm = holm_adjusted([c.solved_p_value for c in comparisons])
    return [dataclasses.replace(c, score_p_holm=score, solved_p_holm=solved)
            for c, score, solved in zip(comparisons, score_holm, solved_holm, strict=True)]


def p_value(value: float) -> str:
    return "<0.001" if value < 0.001 else f"{value:.3f}"


def format_comparisons(comparisons: Sequence[Comparison]) -> str:
    header = ["comparison", "paired runs", "mean test-score difference [95 % CI]",
              "difference detectable at 80 % power", "A12", "p (sign-flip test) [Holm]",
              "solved by only the first / second", "p (McNemar test) [Holm]"]
    rows = [[f"{c.first} vs {c.second}",
             str(c.pairs),
             f"{c.mean_difference:+.1f} [{c.difference_interval[0]:+.1f}, {c.difference_interval[1]:+.1f}]",
             "—" if c.detectable_difference is None else f"{c.detectable_difference:.1f}",
             f"{c.a12:.2f}",
             f"{p_value(c.score_p_value)} [{p_value(c.score_p_holm)}]",
             f"{c.only_first_solved} / {c.only_second_solved}",
             f"{p_value(c.solved_p_value)} [{p_value(c.solved_p_holm)}]"] for c in comparisons]
    return markdown_table(header, rows)


COMPARISONS_TITLE = ("Paired comparisons (runs matched by seed; two-sided tests, sign-flip exact up to 20 pairs and "
                     "Monte Carlo above; in brackets, p-values Holm-adjusted over the comparisons in this table; "
                     "detectable: the mean difference that the sign-flip test detects with 80 % power at α = 0.05, "
                     "given the observed spread of the paired differences; A12: probability that a run of the first "
                     "variant scores higher than a run of the second):")


def report(records: Sequence[RunRecord]) -> str:
    text = format_table(summarize(records))
    comparisons = paired_comparisons(records)
    if comparisons:
        text += f"\n\n{COMPARISONS_TITLE}\n\n{format_comparisons(comparisons)}"
    return text


def merge_record_files(paths: Sequence[Path], output: Path) -> None:
    variants: dict[str, dict] = {}
    runs: list[dict] = []
    environments: list[dict] = []
    test_episodes: set[int] = set()
    for path in paths:
        part = json.loads(Path(path).read_text())
        for name, config in part["variants"].items():
            if variants.setdefault(name, config) != config:
                raise ValueError(f"{path}: variant {name!r} has other settings than in an earlier file")
        if "environments" not in part and "environment" not in part:
            raise ValueError(f"{path} records no environment; only benchmark files written since version 2.0 merge")
        test_episodes.add(part.get("test_episodes", DEFAULT_TEST_EPISODES))
        runs += part["runs"]
        environments += part.get("environments") or [{
            "variants": sorted({run["variant"] for run in part["runs"]}),
            "seeds": sorted({run["seed"] for run in part["runs"]}),
            **part["environment"],
        }]
    if len(test_episodes) != 1:
        raise ValueError(f"the files were tested on different numbers of episodes: {sorted(test_episodes)}")
    if len({json.dumps(config["task"], sort_keys=True) for config in variants.values()}) != 1:
        raise ValueError("the files hold runs of different tasks")
    keys = [(run["variant"], run["seed"]) for run in runs]
    if len(set(keys)) != len(keys):
        raise ValueError("a run appears in more than one file")
    seeds = {frozenset(run["seed"] for run in runs if run["variant"] == name) for name in variants}
    if len(seeds) != 1:
        raise ValueError("every variant needs the same run seeds, so that the comparisons stay paired")
    rank = {name: position for position, name in enumerate(VARIANT_ORDER)}
    order = sorted(variants, key=lambda name: rank.get(name, len(rank)))
    variants = {name: variants[name] for name in order}
    runs.sort(key=lambda run: (order.index(run["variant"]), run["seed"]))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"environments": environments, "test_episodes": test_episodes.pop(),
                                  "variants": variants, "runs": runs}, indent=1))


def record_from_dict(run: dict) -> RunRecord:
    return RunRecord(**{**run, "best_history": tuple(run["best_history"]), "mean_history": tuple(run["mean_history"]),
                        "measured_time_to_solve": "episodes_to_solve" in run})


def record_as_dict(record: RunRecord) -> dict:
    fields = dataclasses.asdict(record)
    del fields["measured_time_to_solve"]
    return fields


def load_records(path: Path) -> list[RunRecord]:
    return [record_from_dict(run) for run in json.loads(Path(path).read_text())["runs"]]


def journal_path(output: Path) -> Path:
    return Path(output).with_name(f"{Path(output).stem}.partial.jsonl")


def open_journal(path: Path, variants: dict[str, TrainConfig], protocol: dict,
                 environment_now: dict) -> tuple[dict, list[RunRecord]]:
    settings = json.loads(json.dumps({name: config_as_dict(config) for name, config in variants.items()}))
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"variants": settings, "protocol": protocol, "environment": environment_now}) + "\n")
        return environment_now, []
    header, *lines = path.read_text().splitlines()
    started = json.loads(header)
    if (started["variants"] != settings or started.get("protocol") != protocol
            or started["environment"]["code_version"] != environment_now["code_version"]):
        raise ValueError(f"{path} holds runs of other settings, seeds or test episodes, or of another code version; "
                         "delete it to start over")
    records, kept = [], [header]
    for line in lines:
        try:
            records.append(record_from_dict(json.loads(line)))
        except json.JSONDecodeError:
            break
        kept.append(line)
    if len(kept) <= len(lines):
        path.write_text("\n".join(kept) + "\n")
    return started["environment"], records


def append_to_journal(path: Path, record: RunRecord) -> None:
    with Path(path).open("a") as journal:
        journal.write(json.dumps(record_as_dict(record)) + "\n")


def code_version() -> str | None:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True,
                                cwd=Path(__file__).parent).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True,
                               text=True, check=True, cwd=Path(__file__).parent).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return commit + ("-modified" if dirty else "")


def environment() -> dict:
    from importlib.metadata import PackageNotFoundError, version

    packages = {}
    for name in ("numpy", "gymnasium", "mujoco"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return {"code_version": code_version(), "python": sys.version.split()[0], "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(), **packages}


def config_as_dict(config: TrainConfig) -> dict:
    fields = {field.name: getattr(config, field.name) for field in dataclasses.fields(config) if field.name != "seed"}
    return {**fields, "task": json.loads(config.task.to_json()), "hidden": list(config.hidden),
            "ga": dataclasses.asdict(config.ga)}


def save_records(path: Path, records: Sequence[RunRecord], variants: dict[str, TrainConfig],
                 environment_at_start: dict | None = None, test_episodes: int = DEFAULT_TEST_EPISODES) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "environment": environment_at_start or environment(),
        "test_episodes": test_episodes,
        "variants": {name: config_as_dict(config) for name, config in variants.items()},
        "runs": [record_as_dict(record) for record in records],
    }
    path.write_text(json.dumps(payload, indent=1))
