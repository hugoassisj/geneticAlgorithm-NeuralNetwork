import argparse
import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle

from ga_nn import cli, physics
from ga_nn.benchmark import markdown_table, model_filename
from ga_nn.model import load_controller
from ga_nn.mujoco_replay import MuJoCoCartPole
from ga_nn.physics import Physics
from ga_nn.render import canvas_of, save_animation, save_animation_grid
from ga_nn.simulate import Evaluator
from ga_nn.tasks import TASKS, evaluation_seeds
from ga_nn.train import TrainingRun

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "docs" / "figures"
ARTICLE_FIGURES = ROOT / "article" / "figures"
RESULTS = ROOT / "results"
MAIN = RESULTS / "main"
PERTURBED_TRAINING = RESULTS / "perturbed-training"
MODELS = ROOT / "models"
ROBUSTNESS = RESULTS / "robustness.json"
TUNING = RESULTS / "tuning"

INK, SECONDARY_INK, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894"]
BASELINE = "#8c8c8c"
VARIANTS = {
    "ga:neuron": (SERIES[0], "GA, neuron crossover"),
    "ga:gene": (SERIES[1], "GA, gene crossover"),
    "ga:none": (SERIES[2], "GA, mutation only"),
    "random-search": (BASELINE, "random search"),
}
TICK_LABELS = {
    "ga:neuron": "neuron\ncrossover",
    "ga:gene": "gene\ncrossover",
    "ga:none": "mutation\nonly",
    "random-search": "random\nsearch",
}
ARTICLE_NAMES = {"ga:neuron": "GA-N", "ga:gene": "GA-G", "ga:none": "GA-M", "random-search": "RS"}
ARTICLE_DASHES = {"ga:neuron": "-", "ga:gene": (0, (5, 1.5)), "ga:none": (0, (1, 1)), "random-search": "-"}
ARTICLE_STYLE = {
    "font.family": "serif",
    "font.serif": ["STIXGeneral"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.titlesize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "axes.linewidth": 0.6,
    "grid.linewidth": 0.5,
    "pdf.fonttype": 42,
}
ARTICLE_TEXT_WIDTH = 7.16
TASK_ORDER = ["balance", "setpoint", "swingup", "swingup-setpoint"]
SHOWCASE_VARIANT = "ga:neuron"
FIRST_TEST_SEED = evaluation_seeds("test", 1)[0]
NOMINAL = Physics()

plt.rcParams.update({
    "font.size": 12,
    "axes.edgecolor": SECONDARY_INK,
    "axes.labelcolor": INK,
    "axes.titlecolor": INK,
    "axes.titlesize": 13,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": SECONDARY_INK,
    "ytick.color": SECONDARY_INK,
    "legend.frameon": False,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})


def wrote(path: Path, detail: str = "") -> None:
    print(f"wrote {path.relative_to(ROOT)}{detail}")


def save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    wrote(path)


def angle_errors_against_mujoco(integrator: str, start, forces) -> np.ndarray:
    reference = MuJoCoCartPole()
    reference.reset(start)
    state, errors = start, []
    for force in forces:
        state = physics.step(state, force, Physics(), integrator)
        errors.append(abs(state[2] - reference.step(force)[2]))
    return np.array(errors)


def energy_drift(integrator: str, start, steps: int) -> np.ndarray:
    scale = physics.POLE_MASS * physics.GRAVITY * physics.POLE_HALF_LENGTH
    initial = physics.mechanical_energy(start, NOMINAL)
    state, drift = start, []
    for _ in range(steps):
        state = physics.step(state, 0.0, Physics(), integrator)
        drift.append(abs(physics.mechanical_energy(state, NOMINAL) - initial) / scale)
    return np.array(drift)


def figure_physics() -> None:
    integrators = {"rk4": "RK4", "semi-implicit": "semi-implicit Euler", "euler": "explicit Euler"}
    colors = dict(zip(integrators, SERIES, strict=True))
    start = (0.0, 0.0, np.pi - 0.3, 0.0)
    forces = np.random.default_rng(0).uniform(-physics.FORCE_MAG, physics.FORCE_MAG, size=500)
    free_swing_steps = 1500

    panels = [
        ("a  Pole-angle error against MuJoCo, random forcing", "|θ − θ MuJoCo| (rad)", len(forces),
         {name: angle_errors_against_mujoco(name, start, forces) for name in integrators}, (1e-10, 10)),
        ("b  Energy drift of a free swing", "|ΔE| / (m g l)", free_swing_steps,
         {name: energy_drift(name, start, free_swing_steps) for name in integrators}, (1e-9, 100)),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    for ax, (title, ylabel, steps, curves, ylim) in zip(axes, panels, strict=True):
        time = np.arange(1, steps + 1) * physics.TAU
        for name, label in integrators.items():
            values = np.maximum(curves[name], 1e-12)
            ax.plot(time, values, color=colors[name], linewidth=2)
            ax.annotate(label, (time[-1], values[-1]), xytext=(6, 0), textcoords="offset points",
                        color=INK, va="center", fontsize=11)
        ax.set(yscale="log", xlim=(0, time[-1]), ylim=ylim, xlabel="time (s)", ylabel=ylabel)
        ax.set_title(title, loc="left")
    fig.subplots_adjust(wspace=0.55)
    save(fig, FIGURES / "physics_validation.png")


def load_results(directory: Path = MAIN) -> dict:
    results = {task: json.loads((directory / f"{task}.json").read_text())
               for task in TASK_ORDER if (directory / f"{task}.json").exists()}
    if not results:
        raise SystemExit(f"no benchmark records in {directory.relative_to(ROOT)}: run scripts/run_experiments.sh first")
    return results


def runs_of(results: dict, task: str, variant: str) -> list[dict]:
    return [run for run in results[task]["runs"] if run["variant"] == variant]


def small_multiples(results: dict, height: float, skip: tuple[str, ...] = (), columns: int | None = None,
                    width: float = 3.6):
    tasks = [task for task in TASK_ORDER if task in results and task not in skip]
    columns = columns or len(tasks)
    rows = -(-len(tasks) // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(width * columns, height * rows), squeeze=False)
    return fig, list(zip(axes.flat, tasks, strict=False))


def draw_solved_line(ax, task: str) -> None:
    ax.axhline(TASKS[task].solved_score, color=SECONDARY_INK, linestyle=(0, (4, 3)),
               linewidth=1.25 * plt.rcParams["axes.linewidth"])
    ax.set_ylim(0, TASKS[task].max_steps * 1.02)
    ax.set_title(task, loc="left")


def figure_fitness(results: dict, path: Path = FIGURES / "fitness_curves.png", width: float = 3.6,
                   height: float = 3.5, names: dict | None = None, line_width: float = 2,
                   dashes: dict | None = None) -> None:
    fig, panels = small_multiples(results, height, skip=("balance",), width=width)
    for ax, task in panels:
        for variant, (color, label) in VARIANTS.items():
            label = (names or {}).get(variant, label)
            histories = [run["best_history"] for run in runs_of(results, task, variant)]
            if histories:
                settings = results[task]["variants"][variant]
                per_generation = settings["ga"]["population_size"] * settings["episodes"]
                episodes = per_generation * np.arange(1, len(histories[0]) + 1) / 1000
                q1, median, q3 = np.percentile(np.array(histories), [25, 50, 75], axis=0)
                layer = 1 if variant == "random-search" else 2
                ax.fill_between(episodes, q1, q3, color=color, alpha=0.15, linewidth=0, zorder=layer)
                ax.plot(episodes, median, color=color, linewidth=line_width, label=label, zorder=layer,
                        linestyle=(dashes or {}).get(variant, "-"))
        draw_solved_line(ax, task)
        ax.set_xlim(0, None)
        ax.set_xlabel("training episodes (thousands)")
    panels[0][0].set_ylabel("best training fitness")
    handles, labels = max((ax.get_legend_handles_labels() for ax, _ in panels), key=lambda pair: len(pair[0]))
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), bbox_to_anchor=(0.5, 0.98))
    fig.subplots_adjust(wspace=0.3)
    save(fig, path)


def swarm_offsets(values: np.ndarray, x_diameter: float, y_diameter: float, half_width: float) -> np.ndarray:
    slots = [0.0] + [sign * k * x_diameter for k in range(1, int(half_width / x_diameter) + 1) for sign in (1, -1)]
    placed: list[tuple[float, float]] = []
    offsets = np.zeros(len(values))

    def clearance(x: float, y: float) -> float:
        return min((((x - px) / x_diameter) ** 2 + ((y - py) / y_diameter) ** 2 for px, py in placed), default=np.inf)

    for index in np.argsort(values, kind="stable"):
        y = values[index]
        offsets[index] = next((x for x in slots if clearance(x, y) >= 1), max(slots, key=lambda x: clearance(x, y)))
        placed.append((offsets[index], y))
    return offsets


def figure_test_scores(results: dict, path: Path = FIGURES / "test_scores.png", columns: int = 2,
                       width: float = 5.5, height: float = 3.6, marker_points: float = 5.0,
                       names: dict | None = None) -> None:
    fig, panels = small_multiples(results, height, columns=columns, width=width)
    for ax, task in panels:
        variants = [variant for variant in VARIANTS if runs_of(results, task, variant)]
        draw_solved_line(ax, task)
        ax.set_xlim(-0.55, len(variants) - 0.45)
        box = ax.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
        x_diameter = marker_points / 72 * np.ptp(ax.get_xlim()) / box.width
        y_diameter = marker_points / 72 * np.ptp(ax.get_ylim()) / box.height
        for position, variant in enumerate(variants):
            scores = np.array([run["test_score"] for run in runs_of(results, task, variant)])
            offsets = swarm_offsets(scores, x_diameter, y_diameter, half_width=0.36)
            ax.scatter(position + offsets, scores, s=marker_points ** 2, color=VARIANTS[variant][0],
                       edgecolor="white", linewidth=0.12 * marker_points, zorder=3)
            ax.plot([position - 0.42, position + 0.42], [np.median(scores)] * 2, color=INK,
                    linewidth=0.32 * marker_points, zorder=2)
        solved = [sum(run["solved"] for run in runs_of(results, task, v)) for v in variants]
        totals = [len(runs_of(results, task, v)) for v in variants]
        counts = [f"{n}/{total}" for n, total in zip(solved, totals, strict=True)]
        if names:
            ax.set_xticks(range(len(variants)), [names[v] for v in variants], fontsize=6.8)
            for position, count in enumerate(counts):
                ax.text(position, 0.04 * TASKS[task].max_steps, count, ha="center", va="bottom",
                        fontsize=6.8, color=SECONDARY_INK)
        else:
            labels = [f"{TICK_LABELS[v]}\n{count}" for v, count in zip(variants, counts, strict=True)]
            ax.set_xticks(range(len(variants)), labels, fontsize="small")
        ax.grid(axis="x", visible=False)
    for ax, _ in panels[::columns]:
        ax.set_ylabel("mean return, 100 test episodes")
    fig.subplots_adjust(hspace=0.55, wspace=0.22)
    save(fig, path)


def figure_runtime(results: dict) -> None:
    fig, panels = small_multiples(results, 3.3, skip=("balance",))
    for ax, task in panels:
        budget = max(run["episodes_simulated"] for run in results[task]["runs"])
        start = budget / 100
        for variant, (color, label) in VARIANTS.items():
            runs = runs_of(results, task, variant)
            if not runs:
                continue
            reached = np.sort([run["episodes_to_solve"] for run in runs if run["episodes_to_solve"] is not None])
            fractions = np.arange(1, len(reached) + 1) / len(runs)
            ax.step(np.concatenate([[start], reached, [budget]]),
                    np.concatenate([[0], fractions, [fractions[-1] if len(fractions) else 0]]),
                    where="post", color=color, linewidth=2, label=label)
        ax.set_xscale("log")
        ax.set(xlim=(start, budget), ylim=(0, 1.02), xlabel="episodes simulated (log scale)")
        ax.set_title(task, loc="left")
        ax.xaxis.set_major_formatter(lambda value, _: f"{value / 1e3:.0f}k")
    panels[0][0].set_ylabel("fraction of runs")
    handles, labels = panels[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), bbox_to_anchor=(0.5, 1.1))
    fig.subplots_adjust(wspace=0.3)
    save(fig, FIGURES / "runtime_distribution.png")


ROBUSTNESS_SERIES = {
    "ga:neuron": ("GA, neuron crossover", SERIES[0], "o", True),
    "ga:neuron trained with perturbations": ("same GA, trained with perturbations", SERIES[1], "o", True),
    "random-search": ("random search", BASELINE, "o", True),
    "reference, tuned on validation": ("classical controller, tuned on validation", INK, "D", True),
    "reference, a priori": ("classical controller, a priori settings", INK, "D", False),
    "reference, tuned under perturbations": ("classical controller, tuned with perturbations", INK, "s", True),
}


def figure_robustness() -> None:
    report = json.loads(ROBUSTNESS.read_text())
    conditions = list(report["conditions"])
    tasks = [task for task in TASK_ORDER if task in report["tasks"]]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.4), squeeze=False)
    offsets = np.linspace(-0.28, 0.28, len(ROBUSTNESS_SERIES))
    for ax, task in zip(axes.flat, tasks, strict=False):
        for offset, (key, (label, color, marker, filled)) in zip(offsets, ROBUSTNESS_SERIES.items(), strict=True):
            if key not in report["tasks"][task]:
                continue
            scores = report["tasks"][task][key]["scores"]
            for position, condition in enumerate(conditions):
                values = np.array(scores[condition])
                low, middle, high = np.percentile(values, [25, 50, 75])
                if len(values) > 1:
                    ax.plot([position + offset] * 2, [low, high], color=color, linewidth=1.6, zorder=2)
                ax.plot(position + offset, middle, marker=marker, markersize={"o": 7, "D": 6, "s": 5.5}[marker],
                        color=color, markerfacecolor=color if filled else "white", markeredgewidth=1.4,
                        linestyle="none", zorder=3, label=label if position == 0 else None)
        draw_solved_line(ax, task)
        ax.set_xticks(range(len(conditions)), conditions)
        ax.set_xlim(-0.55, len(conditions) - 0.45)
        ax.grid(axis="x", visible=False)
    for ax in axes.flat[len(tasks):]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel("mean return, 100 test episodes")
    handles, labels = max((ax.get_legend_handles_labels() for ax in axes.flat), key=lambda pair: len(pair[0]))
    columns = 3
    order = [index for column in range(columns) for index in range(column, len(handles), columns)]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="lower center", ncol=columns,
               bbox_to_anchor=(0.5, 0.91))
    fig.subplots_adjust(top=0.86, bottom=0.08, hspace=0.35, wspace=0.22)
    save(fig, FIGURES / "robustness.png")


def tuning_report(task: str, variant: str) -> dict | None:
    path = TUNING / task / f"{variant.replace(':', '-')}.json"
    return json.loads(path.read_text()) if path.exists() else None


def mean_validation(report: dict) -> dict[int, float]:
    scores: dict[int, list[float]] = {}
    for run in report["runs"]:
        scores.setdefault(run["config"], []).append(run["validation_score"])
    return {index: float(np.mean(values)) for index, values in scores.items()}


def draw_tuning_panel(ax, reports: dict[str, dict], classical_score: float | None) -> None:
    means = {variant: mean_validation(report) for variant, report in reports.items()}
    configs = sorted({index for scores in means.values() for index in scores},
                     key=lambda index: -np.mean([scores[index] for scores in means.values() if index in scores]))
    offsets = np.linspace(-0.22, 0.22, len(reports)) if len(reports) > 1 else [0.0]
    half_width = (offsets[1] - offsets[0]) / 2 if len(reports) > 1 else 0.45
    for position, index in enumerate(configs):
        for offset, (variant, scores) in zip(offsets, means.items(), strict=True):
            if index == reports[variant]["selected"]:
                ax.axvspan(position + offset - half_width, position + offset + half_width, color=GRID, zorder=0,
                           linewidth=0)
            if index in scores:
                ax.plot(position + offset, scores[index], marker="o", markersize=5, color=VARIANTS[variant][0],
                        markeredgecolor="white", markeredgewidth=0.6, linestyle="none", zorder=3)
    if classical_score is not None:
        ax.axhline(classical_score, color=INK, linestyle=(0, (1, 2)), linewidth=1.2)
    ax.set_xticks([configs.index(0)], ["before\ntuning"], fontsize=10)
    ax.set_xlim(-0.7, len(configs) - 0.3)
    ax.grid(axis="x", visible=False)


def figure_tuning() -> None:
    classical = json.loads((TUNING / "classical.json").read_text())
    tasks = [task for task in TASK_ORDER if tuning_report(task, "ga:neuron")]
    fig, axes = plt.subplots(2, len(tasks), figsize=(3.9 * len(tasks), 6.4), squeeze=False,
                             gridspec_kw={"height_ratios": [1.6, 1]})
    for column, task in enumerate(tasks):
        ga = {variant: report for variant in ("ga:neuron", "ga:gene", "ga:none")
              if (report := tuning_report(task, variant))}
        draw_tuning_panel(axes[0][column], ga, classical[task]["validation_score"])
        axes[0][column].set_title(task, loc="left")
        axes[0][column].set_xlabel(f"{len(mean_validation(ga['ga:neuron']))} configurations, best first")
        random_search = tuning_report(task, "random-search")
        if random_search:
            draw_tuning_panel(axes[1][column], {"random-search": random_search}, None)
            axes[1][column].set_xlabel(f"{len(random_search['configs'])} configurations, best first")
        else:
            axes[1][column].axis("off")
    axes[0][0].set_ylabel("GA variants\nmean validation return")
    axes[1][0].set_ylabel("random search\nmean validation return")
    legend = [plt.Line2D([], [], marker="o", linestyle="none", color=VARIANTS[variant][0], label=VARIANTS[variant][1])
              for variant in VARIANTS]
    legend += [Rectangle((0, 0), 1, 1, color=GRID, label="configuration selected by that method"),
               plt.Line2D([], [], color=INK, linestyle=(0, (1, 2)), label="classical controller, tuned on validation")]
    fig.legend(handles=legend, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.93))
    fig.subplots_adjust(top=0.86, hspace=0.45, wspace=0.28)
    save(fig, FIGURES / "tuning.png")


def representative_run(results: dict, task: str) -> dict:
    runs = runs_of(results, task, SHOWCASE_VARIANT)
    candidates = [run for run in runs if run["solved"]] or runs
    median = np.median([run["test_score"] for run in candidates])
    return min(candidates, key=lambda run: (abs(run["test_score"] - median), run["seed"]))


MODELS_README = """# Pre-trained controllers

Each file is the network returned by one run of the main benchmark (`results/main/<task>.json`): among
the runs of `{variant}` that solved the task, the one whose test score is closest to their median (on a
tie, the lower seed). Scores are mean returns over the 100 test episodes.

{table}

Replay one with `python -m ga_nn play models/<file> --mujoco`, or drive it with `--interactive`.
`python scripts/make_figures.py models` regenerates this folder.
"""


def select_models(results: dict) -> None:
    MODELS.mkdir(exist_ok=True)
    rows = []
    for task in [task for task in TASK_ORDER if task in results]:
        run = representative_run(results, task)
        source = MAIN / "models" / model_filename(task, SHOWCASE_VARIANT, run["seed"])
        shutil.copyfile(source, MODELS / f"{task}.npz")
        rows.append([f"`{task}.npz`", str(run["seed"]), f"{run['test_score']:.1f}", f"{run['mujoco_score']:.1f}",
                     f"{TASKS[task].solved_score:g}"])
        print(f"models/{task}.npz <- {source.relative_to(ROOT)} (test score {run['test_score']:.1f})")
    table = markdown_table(["file", "run seed", "test score", "MuJoCo score", "solved threshold"], rows)
    (MODELS / "README.md").write_text(MODELS_README.format(variant=SHOWCASE_VARIANT, table=table))
    wrote(MODELS / "README.md")


def draw_strobe(ax, trajectory, until: int, every: int = 3) -> None:
    base = np.array(to_rgb(SERIES[0]))
    length = 2 * trajectory.pole_half_length
    frames = range(0, until, every)
    for k, i in enumerate(frames):
        strength = 0.12 + 0.88 * (k / max(1, len(frames) - 1)) ** 1.5
        color = 1 - strength * (1 - base)
        x, theta = trajectory.x[i], trajectory.theta[i]
        ax.plot([x, x + length * np.sin(theta)], [0, length * np.cos(theta)], color=color, linewidth=2.2,
                solid_capstyle="round", zorder=2 + k)
        ax.add_patch(Rectangle((x - 0.2, -0.08), 0.4, 0.16, facecolor=color, edgecolor="none", zorder=1 + k))
    ax.axhline(0, color=GRID, linewidth=1.5, zorder=0)
    ax.set_aspect("equal")
    ax.set_ylim(-1.15, 1.15)
    ax.axis("off")


EVOLUTION_FRACTIONS = (0, 0.05, 0.2)


class SnapshotRun(TrainingRun):
    def __init__(self, config, generations: list[int]):
        super().__init__(config, log=None)
        self.wanted = set(generations)
        self.snapshots: dict[int, np.ndarray] = {}

    def after_generation(self, stats, ranked_population: np.ndarray) -> bool:
        if stats.generation in self.wanted:
            self.snapshots[stats.generation] = ranked_population[0].copy()
        return super().after_generation(stats, ranked_population)


def figure_evolution(results: dict) -> None:
    run = representative_run(results, "swingup")
    arguments = cli.build_parser().parse_args(["train", "--task", "swingup"])
    config = cli.train_config(arguments, "ga", "neuron", run["seed"])
    snapshots = [round(fraction * config.generations) for fraction in EVOLUTION_FRACTIONS]
    snapshot_run = SnapshotRun(config, snapshots)
    result = snapshot_run.run()
    saved = load_controller(MODELS / "swingup.npz")
    if not np.array_equal(result.genome, saved.genome):
        raise SystemExit("the re-run did not reproduce models/swingup.npz")
    evaluator = Evaluator(saved.task, saved.network)
    genomes = [snapshot_run.snapshots[generation] for generation in snapshots] + [result.genome]
    titles = [f"best network of generation {generation}" for generation in snapshots]
    titles.append(f"returned network, after {result.generations} generations")
    trajectories = [evaluator.trajectory(genome, FIRST_TEST_SEED) for genome in genomes]
    save_animation_grid(trajectories, titles, FIGURES / "evolution.gif", columns=2)
    returns = ", ".join(f"{trajectory.total_reward:.1f}" for trajectory in trajectories)
    wrote(FIGURES / "evolution.gif", f" (returns {returns})")


def perturbed_training_model(task: str) -> Path:
    run = representative_run(load_results(PERTURBED_TRAINING), task)
    return PERTURBED_TRAINING / "models" / model_filename(task, SHOWCASE_VARIANT, run["seed"])


ANIMATION_ROWS = [
    [("swingup", False, "swingup.gif", "swing-up, then hold upright"),
     ("swingup-setpoint", False, "swingup_setpoint.gif", "swing-up, then follow the target")],
    [("setpoint", False, "setpoint.gif", "set-point: target jumps every 5 s"),
     ("balance", True, "balance_perturbed.gif", "balance under perturbations")],
]


def figure_animations() -> None:
    for row in ANIMATION_ROWS:
        demos = []
        for task, trained_under_perturbations, filename, title in row:
            path = perturbed_training_model(task) if trained_under_perturbations else MODELS / f"{task}.npz"
            controller = load_controller(path)
            trajectory = Evaluator(controller.task, controller.network).trajectory(controller.genome, FIRST_TEST_SEED)
            demos.append((path, filename, title, controller.task.uses_setpoint, trajectory))
        canvas = canvas_of([trajectory for *_, trajectory in demos])
        for path, filename, title, show_target, trajectory in demos:
            save_animation(trajectory, FIGURES / filename, title=title, show_target=show_target, canvas=canvas)
            wrote(FIGURES / filename, f" from {path.relative_to(ROOT)} (return {trajectory.total_reward:.1f})")


def article_figures(results: dict) -> None:
    with plt.rc_context(ARTICLE_STYLE):
        figure_test_scores(results, ARTICLE_FIGURES / "test_scores.pdf", columns=4, width=ARTICLE_TEXT_WIDTH / 4,
                           height=1.55, marker_points=2.6, names=ARTICLE_NAMES)
        figure_fitness(results, ARTICLE_FIGURES / "fitness_curves.pdf", width=ARTICLE_TEXT_WIDTH / 3, height=1.5,
                       names=ARTICLE_NAMES, line_width=1.1, dashes=ARTICLE_DASHES)


def figure_social_preview() -> None:
    controller = load_controller(MODELS / "swingup.npz")
    trajectory = Evaluator(controller.task, controller.network).trajectory(controller.genome, FIRST_TEST_SEED)
    caught = int(np.argmax(np.cos(trajectory.theta) > 0.99)) + 25
    center = trajectory.x[:caught].mean()

    fig = plt.figure(figsize=(12.8, 6.4), dpi=100)
    ax = fig.add_axes((0.05, 0.05, 0.9, 0.55))
    draw_strobe(ax, trajectory, caught)
    ax.set_xlim(center - 3.2, center + 3.2)
    fig.text(0.06, 0.86, "Genetic Algorithm × Neural Network", fontsize=34, color=INK, weight="bold")
    fig.text(0.06, 0.77, "Neuroevolution of cart-pole controllers: balance, set-point tracking and swing-up,",
             fontsize=17, color=SECONDARY_INK)
    fig.text(0.06, 0.715, "benchmarked over independent runs and validated against Gymnasium and MuJoCo.",
             fontsize=17, color=SECONDARY_INK)
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "social_preview.png", dpi=100, bbox_inches=None)
    plt.close(fig)
    wrote(FIGURES / "social_preview.png")


STEPS = {
    "physics": "integrator accuracy against MuJoCo",
    "results": "fitness curves, test scores and run-time distributions of the main benchmark",
    "robustness": "scores under perturbations, from results/robustness.json",
    "tuning": "validation scores of the tuning study, from results/tuning",
    "models": "copy one representative controller per task from the main benchmark to models/",
    "showcase": "animations, the evolution animation and the social preview image",
    "article": "print versions of the test scores and fitness curves for article/",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate docs/figures and models/ from the experiment records.")
    parser.add_argument("steps", nargs="*", metavar="step",
                        help="; ".join(f"{name}: {meaning}" for name, meaning in STEPS.items()) + " (default: all)")
    steps = parser.parse_args().steps or list(STEPS)
    if unknown := set(steps) - set(STEPS):
        parser.error(f"unknown step: {', '.join(sorted(unknown))}")
    if "physics" in steps:
        figure_physics()
    if "results" in steps:
        results = load_results()
        figure_fitness(results)
        figure_test_scores(results)
        figure_runtime(results)
    if "robustness" in steps:
        figure_robustness()
    if "tuning" in steps:
        figure_tuning()
    if "models" in steps:
        select_models(load_results())
    if "article" in steps:
        article_figures(load_results())
    if "showcase" in steps:
        figure_animations()
        figure_social_preview()
        figure_evolution(load_results())


if __name__ == "__main__":
    main()
