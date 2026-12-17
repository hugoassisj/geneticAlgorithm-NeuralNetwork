import argparse
import dataclasses
import functools
import sys
from pathlib import Path

import numpy as np

from . import benchmark
from .ga import CROSSOVERS, GenerationStats
from .gymnasium_replay import ENV_ID, gymnasium_returns, is_cartpole_v1
from .model import Controller, load_controller, save_controller
from .mujoco_replay import mujoco_returns
from .network import ACTIVATIONS
from .simulate import Evaluator
from .tasks import TASKS, Task, evaluation_seeds
from .train import METHODS, TrainConfig, recipe_for, train

EXAMPLES = """examples:
  python -m ga_nn train --task balance --seed 0
  python -m ga_nn train --task swingup --seed 0 --plot swingup.png
  python -m ga_nn play models/swingup.npz --mujoco --gif swingup.gif
  python -m ga_nn play models/setpoint.npz --interactive
  python -m ga_nn play models/balance.npz --push-probability 0.02
  python -m ga_nn benchmark --task balance --runs 20
  python -m ga_nn summarize results/main/swingup.json
"""


def task_with_variations(task: Task, args: argparse.Namespace) -> Task:
    return task.with_options(
        max_steps=args.max_steps,
        push_probability=args.push_probability,
        push_force=args.push_force,
        randomize_physics=args.randomize_physics,
        observation_noise=args.observation_noise,
    )


GA_OPTIONS = {
    "population": "population_size",
    "elite": "elite_count",
    "tournament": "tournament_size",
    "crossover_rate": "crossover_rate",
    "mutation_rate": "mutation_rate",
    "mutation_sigma": "mutation_sigma",
}


def given(args: argparse.Namespace, names: dict[str, str]) -> dict:
    return {field: getattr(args, name) for name, field in names.items() if getattr(args, name) is not None}


def train_config(args: argparse.Namespace, method: str, crossover: str, seed: int | None) -> TrainConfig:
    recipe = recipe_for(args.task, method if method == "random-search" else f"{method}:{crossover}")
    return TrainConfig(
        task=task_with_variations(TASKS[args.task], args),
        hidden=tuple(recipe.hidden if args.hidden is None else args.hidden),
        activation=args.activation,
        ga=dataclasses.replace(recipe.ga, crossover=crossover, **given(args, GA_OPTIONS)),
        generations=args.generations or recipe.generations,
        episodes=args.episodes or recipe.episodes,
        validation_episodes=args.validation_episodes,
        method=method,
        stop_when_solved=args.stop_when_solved,
        seed=seed,
    )


def save_fitness_plot(path: Path, history: list[GenerationStats], task: Task) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    generations = [stats.generation for stats in history]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.axhline(task.solved_score, color="#666666", linestyle="--", linewidth=1, label="solved score")
    ax.fill_between(generations, [s.worst for s in history], [s.best for s in history],
                    color="#257de0", alpha=0.15, linewidth=0, label="population range")
    ax.plot(generations, [s.mean for s in history], color="#257de0", linewidth=2, label="population mean")
    ax.plot(generations, [s.best for s in history], color="#f47230", linewidth=2, label="best individual")
    ax.set(xlabel="generation", ylabel="fitness (mean training-episode return)", ylim=(0, task.max_steps * 1.02),
           title=f"{task.name}: fitness on training episodes")
    ax.legend(loc="lower right", frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def command_train(args: argparse.Namespace) -> int:
    config = train_config(args, args.method, args.crossover, args.seed)
    result = train(config, log=None if args.quiet else print)
    task = config.task
    test_score = float(Evaluator(task, result.network)(result.genome, evaluation_seeds("test", args.test_episodes))[0])
    verdict = "solved" if test_score >= task.solved_score else "not solved"
    print(f"\nAfter {result.generations} generations ({result.episodes_simulated:,} episodes, {result.seconds:.1f}s): "
          f"validation {result.validation_score:.1f}, test {test_score:.1f} over {args.test_episodes} unseen "
          f"episodes -> {verdict} (threshold {task.solved_score:.0f} of {task.max_steps}).")
    output = args.output or Path("models") / f"{task.name}.npz"
    save_controller(output, Controller(task, result.network, result.genome))
    print(f"Saved the controller to {output}")
    if args.plot:
        save_fitness_plot(args.plot, result.history, task)
        print(f"Saved the fitness plot to {args.plot}")
    return 0


def command_play(args: argparse.Namespace) -> int:
    saved = load_controller(args.model)
    task = task_with_variations(saved.task, args)
    controller = Controller(task, saved.network, saved.genome)

    if args.interactive:
        from .render import InteractiveSession

        if task.randomize_physics or task.observation_noise:
            raise ValueError("--interactive uses the nominal physics without sensor noise")

        InteractiveSession(controller, push_force=task.push_force).show()
        return 0
    if args.gymnasium and not is_cartpole_v1(task):
        print("error: --gymnasium only applies to the plain balance task", file=sys.stderr)
        return 2

    seeds = evaluation_seeds("test", args.test_episodes)
    if args.gif and not 0 <= args.gif_episode < len(seeds):
        raise ValueError(f"--gif-episode must be in [0, {len(seeds)})")
    returns = Evaluator(task, controller.network).returns(controller.genome, seeds)[0]
    print(f"{task.name}: {len(returns)} test episodes, mean return {returns.mean():.1f} ± {returns.std():.1f} "
          f"(min {returns.min():.1f}, max {returns.max():.1f}; solved score {task.solved_score:.0f})")
    if args.gymnasium:
        gymnasium = gymnasium_returns(controller.network, controller.genome, seeds, task.max_steps)
        print(f"Gymnasium {ENV_ID}: mean return {np.mean(gymnasium):.1f} over {len(gymnasium)} episodes")
    if args.mujoco:
        mujoco = mujoco_returns(task, controller.network, controller.genome, seeds)
        print(f"MuJoCo physics: mean return {mujoco.mean():.1f} ± {mujoco.std():.1f} over {len(mujoco)} episodes")
    if args.gif:
        from .render import save_animation

        trajectory = Evaluator(task, controller.network).trajectory(controller.genome, seeds[args.gif_episode])
        save_animation(trajectory, args.gif, title=args.title or f"{task.name} (test episode {args.gif_episode})",
                       show_target=task.uses_setpoint)
        print(f"Saved the animation ({len(trajectory)} steps, return {trajectory.total_reward:.1f}) to {args.gif}")
    return 0


def benchmark_variants(args: argparse.Namespace) -> dict[str, TrainConfig]:
    variants = {}
    for variant in args.variants:
        method, _, crossover = variant.partition(":")
        if method not in METHODS or crossover not in ("", *CROSSOVERS):
            raise ValueError(f"bad variant {variant!r}; use METHOD[:CROSSOVER], e.g. ga:neuron or random-search")
        variants[variant] = train_config(args, method, crossover or "neuron", seed=None)
    budgets = {variant: episode_budget(config) for variant, config in variants.items()}
    if len(set(budgets.values())) > 1:
        listed = ", ".join(f"{variant} {budget:,}" for variant, budget in budgets.items())
        raise ValueError(f"the variants would train on different numbers of episodes ({listed}); "
                         "give all of --population, --episodes and --generations to compare at one budget")
    return variants


def episode_budget(config: TrainConfig) -> int:
    return config.ga.population_size * config.episodes * config.generations


def command_benchmark(args: argparse.Namespace) -> int:
    variants = benchmark_variants(args)
    output = args.output or Path("results") / f"{args.task}.json"
    journal = benchmark.journal_path(output)
    protocol = {"first_seed": args.first_seed, "runs": args.runs, "test_episodes": args.test_episodes}
    environment_at_start, completed = benchmark.open_journal(journal, variants, protocol, benchmark.environment())
    print(f"Benchmark on {args.task}: {args.runs} independent runs per variant, "
          f"{args.test_episodes} test episodes per run")
    if completed:
        print(f"Resuming from {journal}: {len(completed)} runs already done")
    records = benchmark.run_benchmark(variants, args.runs, args.test_episodes, args.workers, args.first_seed,
                                      models_dir=args.save_models, completed=completed,
                                      on_record=functools.partial(benchmark.append_to_journal, journal))
    print()
    print(benchmark.report(records))
    benchmark.save_records(output, records, variants, environment_at_start, args.test_episodes)
    journal.unlink()
    print(f"\nRaw results saved to {output}")
    return 0


def command_merge(args: argparse.Namespace) -> int:
    benchmark.merge_record_files(args.results, args.output)
    print(f"Merged {len(args.results)} files into {args.output}")
    return 0


def command_summarize(args: argparse.Namespace) -> int:
    for path in args.results:
        print(f"{path}\n")
        print(benchmark.report(benchmark.load_records(path)))
        print()
    return 0


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {value}")
    return number


def add_variation_options(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("task variations (default: as trained, or the task preset)")
    group.add_argument("--max-steps", type=positive_int, help="episode length in steps of 0.02 s")
    group.add_argument("--push-probability", type=float, help="chance per step of a random push on the cart")
    group.add_argument("--push-force", type=float,
                       help="largest push in newtons; each push lasts one step and has a random size and direction")
    group.add_argument("--randomize-physics", action=argparse.BooleanOptionalAction,
                       help="random pole length, pole mass and cart mass in every episode")
    group.add_argument("--observation-noise", type=float,
                       help="sensor noise std, relative to each signal's typical range")


def add_training_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--task", choices=sorted(TASKS), default="balance")
    group = parser.add_argument_group("training (defaults: the task's recipe)")
    group.add_argument("--generations", type=positive_int)
    group.add_argument("--population", type=positive_int, help="population size")
    group.add_argument("--episodes", type=positive_int, help="training episodes per fitness evaluation")
    group.add_argument("--hidden", type=positive_int, nargs="*",
                       help="hidden layer sizes; give the flag alone for a linear controller")
    group.add_argument("--activation", choices=sorted(ACTIVATIONS), default="tanh")
    group.add_argument("--elite", type=int, help="genomes copied unchanged")
    group.add_argument("--tournament", type=positive_int, help="tournament size")
    group.add_argument("--crossover-rate", type=float, help="probability that two parents are recombined")
    group.add_argument("--mutation-rate", type=float, help="probability that a gene is mutated")
    group.add_argument("--mutation-sigma", type=float, help="standard deviation of a mutation")
    group.add_argument("--validation-episodes", type=positive_int, default=100)
    group.add_argument("--test-episodes", type=positive_int, default=100)
    group.add_argument("--stop-when-solved", action="store_true",
                       help="stop as soon as a network reaches the solved score on the validation episodes")
    add_variation_options(parser)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m ga_nn",
        description="Evolve neural-network controllers for cart-pole tasks with a genetic algorithm.",
        epilog=EXAMPLES, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    train_parser = commands.add_parser("train", help="evolve a controller")
    add_training_options(train_parser)
    train_parser.add_argument("--method", choices=sorted(METHODS), default="ga")
    train_parser.add_argument("--crossover", choices=CROSSOVERS, default="neuron",
                              help="neuron: swap whole neurons; gene: swap single weights; none: mutation only")
    train_parser.add_argument("--seed", type=int, help="random seed for a reproducible run")
    train_parser.add_argument("--output", type=Path, help="default: models/<task>.npz")
    train_parser.add_argument("--plot", type=Path, help="save a fitness-per-generation plot")
    train_parser.add_argument("--quiet", action="store_true")
    train_parser.set_defaults(run=command_train)

    play_parser = commands.add_parser("play", help="score, animate or interact with a saved controller")
    play_parser.add_argument("model", type=Path)
    play_parser.add_argument("--test-episodes", type=positive_int, default=100, help="test episodes to score")
    play_parser.add_argument("--gymnasium", action="store_true",
                             help="also score on Gymnasium's CartPole-v1 (balance only)")
    play_parser.add_argument("--mujoco", action="store_true", help="also score with MuJoCo computing the physics")
    play_parser.add_argument("--gif", type=Path, help="save an animation of one test episode")
    play_parser.add_argument("--gif-episode", type=int, default=0, help="which test episode to animate")
    play_parser.add_argument("--title", help="title of the animation")
    play_parser.add_argument("--interactive", action="store_true",
                             help="live window: click to move the target or push, arrow keys push")
    add_variation_options(play_parser)
    play_parser.set_defaults(run=command_play)

    benchmark_parser = commands.add_parser("benchmark", help="independent repeated runs with statistics")
    add_training_options(benchmark_parser)
    benchmark_parser.add_argument("--runs", type=positive_int, default=10, help="independent runs per variant")
    benchmark_parser.add_argument("--first-seed", type=int, default=0)
    benchmark_parser.add_argument("--variants", nargs="+", default=["ga:neuron", "ga:gene", "ga:none", "random-search"],
                                  help="METHOD[:CROSSOVER] entries to compare")
    benchmark_parser.add_argument("--workers", type=positive_int, help="parallel processes (default: all CPUs)")
    benchmark_parser.add_argument("--output", type=Path, help="default: results/<task>.json")
    benchmark_parser.add_argument("--save-models", type=Path, help="save every run's controller in this directory")
    benchmark_parser.set_defaults(run=command_benchmark)

    summarize_parser = commands.add_parser("summarize", help="statistics and paired tests of saved benchmark results")
    summarize_parser.add_argument("results", nargs="+", type=Path, help="results/<task>.json files")
    summarize_parser.set_defaults(run=command_summarize)

    merge_parser = commands.add_parser("merge", help="combine benchmark results of one task run on several machines")
    merge_parser.add_argument("results", nargs="+", type=Path, help="results/<task>.json files")
    merge_parser.add_argument("--output", type=Path, required=True)
    merge_parser.set_defaults(run=command_merge)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.run(args)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
