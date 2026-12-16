import argparse
import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle

from ga_nn import physics
from ga_nn.benchmark import model_filename
from ga_nn.model import load_controller
from ga_nn.mujoco_check import MuJoCoCartPole
from ga_nn.physics import Physics
from ga_nn.render import save_animation
from ga_nn.simulate import Evaluator
from ga_nn.tasks import TASKS
from ga_nn.train import evaluation_seeds

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "docs" / "img"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"

INK, SECONDARY_INK, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894"]
BASELINE = "#8c8c8c"
VARIANTS = {
    "ga:neuron": (SERIES[0], "GA, neuron crossover"),
    "ga:gene": (SERIES[1], "GA, gene crossover"),
    "ga:none": (SERIES[2], "GA, mutation only"),
    "random-search": (BASELINE, "random search"),
}
TASK_ORDER = ["balance", "setpoint", "swingup", "swingup-setpoint"]
SHOWCASE_VARIANT = "ga:neuron"
FIRST_TEST_SEED = evaluation_seeds("test", 1)[0]
NOMINAL = Physics()

plt.rcParams.update({
    "font.size": 10,
    "axes.edgecolor": SECONDARY_INK,
    "axes.labelcolor": INK,
    "axes.titlecolor": INK,
    "axes.titlesize": 11,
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


def save(fig, name: str) -> None:
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGES / name)
    plt.close(fig)
    print(f"wrote docs/img/{name}")


def caption(fig, text: str, y: float) -> None:
    fig.text(0.0, y, text, color=SECONDARY_INK, fontsize=8.5)


def mechanical_energy(state, body: Physics = NOMINAL) -> float:
    _, x_dot, theta, theta_dot = state
    m, M, l = body.pole_mass, body.cart_mass, body.pole_half_length
    pole_vx = x_dot + l * theta_dot * np.cos(theta)
    pole_vy = -l * theta_dot * np.sin(theta)
    rod_inertia = m * (2 * l) ** 2 / 12
    kinetic = 0.5 * M * x_dot**2 + 0.5 * m * (pole_vx**2 + pole_vy**2) + 0.5 * rod_inertia * theta_dot**2
    return kinetic + m * body.gravity * l * np.cos(theta)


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
    initial = mechanical_energy(start)
    state, drift = start, []
    for _ in range(steps):
        state = physics.step(state, 0.0, Physics(), integrator)
        drift.append(abs(mechanical_energy(state) - initial) / scale)
    return np.array(drift)


def figure_physics() -> None:
    integrators = {"rk4": "RK4", "semi-implicit": "semi-implicit Euler", "euler": "explicit Euler"}
    colours = dict(zip(integrators, SERIES, strict=True))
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
            ax.plot(time, values, color=colours[name], linewidth=2)
            ax.annotate(label, (time[-1], values[-1]), xytext=(6, 0), textcoords="offset points",
                        color=INK, va="center", fontsize=9)
        ax.set(yscale="log", xlim=(0, time[-1]), ylim=ylim, xlabel="time (s)", ylabel=ylabel)
        ax.set_title(title, loc="left")
    fig.subplots_adjust(wspace=0.55)
    caption(fig, "Identical bodies (1 kg cart, 0.1 kg uniform 1 m pole, no friction) and 0.02 s control steps. "
            "MuJoCo integrates with RK4 at 0.0005 s. Explicit Euler is Gymnasium CartPole-v1's integrator.", -0.04)
    save(fig, "physics_validation.png")


def load_results() -> dict:
    results = {task: json.loads((RESULTS / f"{task}.json").read_text())
               for task in TASK_ORDER if (RESULTS / f"{task}.json").exists()}
    if not results:
        raise SystemExit("no results/*.json found: run `python -m ga_nn benchmark` first")
    return results


def runs_of(results: dict, task: str, variant: str) -> list[dict]:
    return [run for run in results[task]["runs"] if run["variant"] == variant]


def padded_to(length: int, histories: list[list[float]]) -> np.ndarray:
    return np.array([list(history) + [history[-1]] * (length - len(history)) for history in histories])


def small_multiples(results: dict, height: float):
    tasks = [task for task in TASK_ORDER if task in results]
    fig, axes = plt.subplots(1, len(tasks), figsize=(3.6 * len(tasks), height), squeeze=False)
    return fig, list(zip(axes[0], tasks, strict=True))


def draw_solved_line(ax, task: str) -> None:
    ax.axhline(TASKS[task].solved_score, color=SECONDARY_INK, linestyle=(0, (4, 3)), linewidth=1)
    ax.set_ylim(0, TASKS[task].max_steps * 1.02)
    ax.set_title(task, loc="left")


def figure_fitness(results: dict) -> None:
    fig, panels = small_multiples(results, 3.5)
    for ax, task in panels:
        length = max(len(run["best_history"]) for run in results[task]["runs"])
        generations = np.arange(length)
        for variant, (colour, label) in VARIANTS.items():
            histories = [run["best_history"] for run in runs_of(results, task, variant)]
            if histories:
                q1, median, q3 = np.percentile(padded_to(length, histories), [25, 50, 75], axis=0)
                ax.fill_between(generations, q1, q3, color=colour, alpha=0.15, linewidth=0)
                ax.plot(generations, median, color=colour, linewidth=2, label=label)
        draw_solved_line(ax, task)
        ax.set_xlim(0, max(1, length - 1))
        ax.set_xlabel("generation")
    panels[0][0].set_ylabel("best training fitness")
    handles, labels = max((ax.get_legend_handles_labels() for ax, _ in panels), key=lambda pair: len(pair[0]))
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), bbox_to_anchor=(0.5, 1.1))
    fig.subplots_adjust(wspace=0.3)
    caption(fig, "Median (line) and interquartile range (band) over independent runs of the best fitness per "
            "generation, on that generation's training episodes. Runs that stopped early keep their last value. "
            "Dashed: solved threshold.", -0.06)
    save(fig, "fitness_curves.png")


def figure_test_scores(results: dict) -> None:
    jitter = np.random.default_rng(0)
    fig, panels = small_multiples(results, 3.6)
    for ax, task in panels:
        variants = [variant for variant in VARIANTS if runs_of(results, task, variant)]
        for position, variant in enumerate(variants):
            scores = np.array([run["test_score"] for run in runs_of(results, task, variant)])
            offsets = jitter.uniform(-0.18, 0.18, size=len(scores))
            ax.scatter(position + offsets, scores, s=36, color=VARIANTS[variant][0], edgecolor="white",
                       linewidth=1, zorder=3)
            ax.plot([position - 0.3, position + 0.3], [np.median(scores)] * 2, color=INK, linewidth=2, zorder=4)
        draw_solved_line(ax, task)
        ax.set_xticks(range(len(variants)), [VARIANTS[v][1].replace(", ", "\n") for v in variants], fontsize=8)
        ax.set_xlim(-0.6, len(variants) - 0.4)
        ax.grid(axis="x", visible=False)
    panels[0][0].set_ylabel("mean return, 100 test episodes")
    caption(fig, "One dot per independent run (the same seeds for every variant); black bar: median; dashed: solved "
            "threshold. Test episodes are never used for training or model selection.", -0.1)
    save(fig, "test_scores.png")


def representative_run(results: dict, task: str) -> dict:
    runs = runs_of(results, task, SHOWCASE_VARIANT)
    candidates = [run for run in runs if run["solved"]] or runs
    median = np.median([run["test_score"] for run in candidates])
    return min(candidates, key=lambda run: (abs(run["test_score"] - median), run["seed"]))


def select_models(results: dict) -> None:
    MODELS.mkdir(exist_ok=True)
    rows = []
    for task in results:
        run = representative_run(results, task)
        source = RESULTS / "models" / model_filename(task, SHOWCASE_VARIANT, run["seed"])
        shutil.copyfile(source, MODELS / f"{task}.npz")
        mujoco = "—" if run["mujoco_score"] is None else f"{run['mujoco_score']:.1f}"
        rows.append(f"| `{task}.npz` | {SHOWCASE_VARIANT} | {run['seed']} | {run['test_score']:.1f} | {mujoco} | "
                    f"{run['solved_score']:.0f} |")
        print(f"models/{task}.npz <- {source.relative_to(ROOT)}")
    (MODELS / "README.md").write_text("\n".join([
        "# Pre-trained controllers",
        "",
        "Each file is the controller of one benchmark run (`results/<task>.json`): among the runs of the "
        f"`{SHOWCASE_VARIANT}` variant that solved the task, the one whose test score is closest to their median.",
        "Scores are mean returns over the same 100 held-out test episodes.",
        "",
        "| file | variant | run seed | test score | MuJoCo score | solved threshold |",
        "|---|---|---|---|---|---|",
        *rows,
        "",
        "Replay one with `python -m ga_nn play models/<file> --mujoco`, or watch it with `--interactive`.",
        "",
    ]))


def draw_strobe(ax, trajectory, until: int, every: int = 3) -> None:
    base = np.array(to_rgb(SERIES[0]))
    length = 2 * trajectory.pole_half_length
    frames = range(0, until, every)
    for k, i in enumerate(frames):
        strength = 0.12 + 0.88 * (k / max(1, len(frames) - 1)) ** 1.5
        colour = 1 - strength * (1 - base)
        x, theta = trajectory.x[i], trajectory.theta[i]
        ax.plot([x, x + length * np.sin(theta)], [0, length * np.cos(theta)], color=colour, linewidth=2.2,
                solid_capstyle="round", zorder=2 + k)
        ax.add_patch(Rectangle((x - 0.2, -0.08), 0.4, 0.16, facecolor=colour, edgecolor="none", zorder=1 + k))
    ax.axhline(0, color=GRID, linewidth=1.5, zorder=0)
    ax.set_aspect("equal")
    ax.set_ylim(-1.15, 1.15)
    ax.axis("off")


def figure_showcase() -> None:
    demos = [
        ("balance", {}, "balance.gif", "balance: the CartPole-v1 benchmark"),
        ("balance", {"push_probability": 0.02}, "balance_pushes.gif",
         "balance under random pushes (unseen in training)"),
        ("setpoint", {}, "setpoint.gif", "set-point tracking: the target jumps every 5 s"),
        ("swingup", {}, "swingup.gif", "swing-up from hanging, then hold upright"),
        ("swingup-setpoint", {}, "swingup_setpoint.gif", "swing-up, then follow a moving target"),
    ]
    for task_name, variation, filename, title in demos:
        path = MODELS / f"{task_name}.npz"
        if not path.exists():
            print(f"skipped {filename}: {path.relative_to(ROOT)} not found")
            continue
        controller = load_controller(path)
        task = controller.task.with_options(**variation)
        trajectory = Evaluator(task, controller.network).trajectory(controller.genome, FIRST_TEST_SEED)
        save_animation(trajectory, IMAGES / filename, title=title, show_target=task.uses_setpoint)
        print(f"wrote docs/img/{filename} (return {trajectory.total_reward:.1f})")

    controller = load_controller(MODELS / "swingup.npz")
    trajectory = Evaluator(controller.task, controller.network).trajectory(controller.genome, FIRST_TEST_SEED)
    caught = int(np.argmax(np.cos(trajectory.theta) > 0.99)) + 25
    centre = trajectory.x[:caught].mean()

    fig, ax = plt.subplots(figsize=(10, 3.6))
    draw_strobe(ax, trajectory, caught)
    ax.set_xlim(trajectory.x[:caught].min() - 1.3, trajectory.x[:caught].max() + 1.3)
    ax.set_title(f"An evolved swing-up: the first {caught * physics.TAU:.1f} s, one exposure every 0.06 s, "
                 "older exposures fainter", color=SECONDARY_INK, fontsize=10, loc="left")
    save(fig, "hero_swingup.png")

    fig = plt.figure(figsize=(12.8, 6.4), dpi=100)
    ax = fig.add_axes((0.05, 0.05, 0.9, 0.55))
    draw_strobe(ax, trajectory, caught)
    ax.set_xlim(centre - 3.2, centre + 3.2)
    fig.text(0.06, 0.86, "Genetic Algorithm × Neural Network", fontsize=34, color=INK, weight="bold")
    fig.text(0.06, 0.77, "Neuroevolution of cart-pole controllers: balance, set-point tracking and swing-up,",
             fontsize=17, color=SECONDARY_INK)
    fig.text(0.06, 0.715, "benchmarked over independent runs and validated against Gymnasium and MuJoCo.",
             fontsize=17, color=SECONDARY_INK)
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGES / "social_preview.png", dpi=100, bbox_inches=None)
    plt.close(fig)
    print("wrote docs/img/social_preview.png")


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate the figures in docs/img and the controllers in models/.")
    parser.add_argument("steps", nargs="+", choices=["physics", "results", "models", "showcase"],
                        help="physics: integrators vs MuJoCo; results: benchmark figures; "
                             "models: pick showcase controllers from the benchmark; showcase: animations and images")
    steps = parser.parse_args().steps
    if "physics" in steps:
        figure_physics()
    if "results" in steps or "models" in steps:
        results = load_results()
        if "results" in steps:
            figure_fitness(results)
            figure_test_scores(results)
        if "models" in steps:
            select_models(results)
    if "showcase" in steps:
        figure_showcase()


if __name__ == "__main__":
    main()
