import dataclasses
import json

import numpy as np
import pytest

from ga_nn import benchmark, cli
from ga_nn.model import load_controller
from ga_nn.render import InteractiveSession
from ga_nn.train import RECIPES, VARIANT_RECIPES


def train_small(tmp_path, task="balance", extra=()):
    model = tmp_path / f"{task}.npz"
    code = cli.main([
        "train", "--task", task, "--seed", "0", "--generations", "3", "--population", "10",
        "--episodes", "2", "--validation-episodes", "5", "--test-episodes", "5", "--max-steps", "60",
        "--output", str(model), "--plot", str(tmp_path / "fitness.png"), "--quiet", *extra,
    ])
    assert code == 0
    return model


def test_train_then_play_in_gymnasium_and_mujoco_and_save_a_gif(tmp_path, capsys):
    model = train_small(tmp_path)
    assert (tmp_path / "fitness.png").exists()
    controller = load_controller(model)
    assert controller.network.layer_sizes == (4, 8, 1)
    assert controller.task.max_steps == 60

    gif = tmp_path / "episode.gif"
    assert cli.main(["play", str(model), "--test-episodes", "3", "--gymnasium", "--mujoco", "--gif", str(gif)]) == 0
    out = capsys.readouterr().out
    assert "3 test episodes" in out and "Gymnasium CartPole-v1" in out and "MuJoCo" in out
    assert gif.stat().st_size > 0


def test_play_with_robustness_options(tmp_path, capsys):
    model = train_small(tmp_path, "setpoint")
    assert cli.main(["play", str(model), "--test-episodes", "2"]) == 0
    nominal = capsys.readouterr().out
    assert cli.main(["play", str(model), "--test-episodes", "2", "--push-probability", "0.05",
                      "--randomize-physics", "--observation-noise", "0.05"]) == 0
    perturbed = capsys.readouterr().out
    assert "setpoint: 2 test episodes" in perturbed
    assert perturbed != nominal


def test_gymnasium_replay_refuses_other_tasks(tmp_path, capsys):
    model = train_small(tmp_path, "swingup")
    assert cli.main(["play", str(model), "--test-episodes", "1", "--gymnasium"]) == 2


def test_linear_controller_and_mutation_only(tmp_path):
    model = train_small(tmp_path, extra=["--hidden", "--crossover", "none"])
    assert load_controller(model).network.layer_sizes == (4, 1)


def test_benchmark_command(tmp_path, capsys):
    output = tmp_path / "results.json"
    code = cli.main(["benchmark", "--task", "balance", "--runs", "2", "--generations", "2", "--population", "6",
                      "--episodes", "1", "--validation-episodes", "3", "--test-episodes", "3", "--max-steps", "50",
                      "--variants", "ga:neuron", "random-search", "--workers", "1", "--output", str(output)])
    assert code == 0
    assert output.exists()
    assert "| ga:neuron |" in capsys.readouterr().out
    assert cli.main(["summarize", str(output)]) == 0
    assert "| ga:neuron vs random-search |" in capsys.readouterr().out


def test_invalid_settings_exit_with_an_error(tmp_path, capsys):
    assert cli.main(["train", "--elite", "100", "--output", str(tmp_path / "m.npz")]) == 2
    assert "elite_count" in capsys.readouterr().err
    assert cli.main(["benchmark", "--variants", "ga:magic", "--runs", "1"]) == 2


def test_interactive_session_logic_without_a_window(tmp_path):
    controller = load_controller(train_small(tmp_path, "setpoint"))
    session = InteractiveSession(controller, seed=0)
    session.click(1.0)
    assert session.target == 1.0
    session.click(99.0)
    assert session.target < 2.4
    session.key("right")
    assert session.pending_push > 0
    session.advance()
    assert session.pending_push == 0 and session.steps == 1
    session.key(" ")
    state = session.state
    session.advance()
    assert session.state == state
    session.key(" ")
    for _ in range(500):
        session.advance()
    session.key("r")
    assert session.steps == 0 and np.isfinite(session.state).all()


def test_a_genome_that_does_not_fit_its_network_is_rejected(tmp_path):
    import pytest

    from ga_nn.model import Controller, save_controller
    from ga_nn.network import MLP
    from ga_nn.tasks import TASKS

    path = tmp_path / "broken.npz"
    save_controller(path, Controller(TASKS["balance"], MLP([4, 1]), np.zeros(3)))
    with pytest.raises(ValueError, match="does not match"):
        load_controller(path)


def test_every_variant_gets_its_own_recipe_at_the_same_budget():
    arguments = cli.build_parser().parse_args(["train", "--task", "setpoint"])
    ga = cli.train_config(arguments, "ga", "neuron", seed=None)
    random_search = cli.train_config(arguments, "random-search", "neuron", seed=None)
    assert random_search.ga.population_size == VARIANT_RECIPES["random-search"]["setpoint"].ga.population_size
    assert random_search.episode_budget == ga.episode_budget == RECIPES["setpoint"].episode_budget
    assert cli.train_config(arguments, "ga", "gene", seed=None).ga.population_size == ga.ga.population_size


def test_benchmarks_run_on_several_machines_merge_into_one_paired_record(tmp_path, capsys):
    common = ["benchmark", "--task", "balance", "--generations", "2", "--population", "6", "--episodes", "1",
              "--validation-episodes", "3", "--test-episodes", "3", "--max-steps", "50", "--workers", "1"]
    parts = {
        "random": ["--variants", "random-search", "--runs", "3", "--first-seed", "0"],
        "ga-0-1": ["--variants", "ga:neuron", "--runs", "2", "--first-seed", "0"],
        "ga-2": ["--variants", "ga:neuron", "--runs", "1", "--first-seed", "2"],
    }
    for name, options in parts.items():
        assert cli.main([*common, *options, "--output", str(tmp_path / f"{name}.json")]) == 0
    merged = tmp_path / "merged.json"
    assert cli.main(["merge", *(str(tmp_path / f"{name}.json") for name in parts), "--output", str(merged)]) == 0
    record = json.loads(merged.read_text())
    assert [(run["variant"], run["seed"]) for run in record["runs"]] == [
        ("ga:neuron", 0), ("ga:neuron", 1), ("ga:neuron", 2),
        ("random-search", 0), ("random-search", 1), ("random-search", 2)]
    assert list(record["variants"]) == ["ga:neuron", "random-search"]
    assert [part["seeds"] for part in record["environments"]] == [[0, 1, 2], [0, 1], [2]]
    capsys.readouterr()
    assert cli.main(["summarize", str(merged)]) == 0
    assert "| ga:neuron vs random-search |" in capsys.readouterr().out
    with pytest.raises(ValueError, match="more than one file"):
        benchmark.merge_record_files([tmp_path / "ga-0-1.json", tmp_path / "ga-0-1.json"], tmp_path / "x.json")
    with pytest.raises(ValueError, match="same run seeds"):
        benchmark.merge_record_files([tmp_path / "ga-0-1.json", tmp_path / "random.json"], tmp_path / "x.json")


def test_an_interrupted_benchmark_resumes_where_it_stopped(tmp_path, capsys):
    common = ["benchmark", "--task", "balance", "--generations", "2", "--population", "6", "--episodes", "1",
              "--validation-episodes", "3", "--test-episodes", "3", "--max-steps", "50", "--workers", "1",
              "--variants", "ga:neuron", "random-search", "--runs", "2"]
    fresh = tmp_path / "fresh.json"
    assert cli.main([*common, "--output", str(fresh)]) == 0
    assert not benchmark.journal_path(fresh).exists()

    resumed = tmp_path / "resumed.json"
    journal = benchmark.journal_path(resumed)
    variants = cli.benchmark_variants(cli.build_parser().parse_args([*common, "--output", str(resumed)]))
    environment_now = benchmark.environment()
    protocol = {"first_seed": 0, "runs": 2, "test_episodes": 3}
    benchmark.open_journal(journal, variants, protocol, environment_now)
    first = benchmark.run_benchmark({"ga:neuron": variants["ga:neuron"]}, 1, test_episodes=3, workers=1,
                                    first_seed=0, progress=None)
    benchmark.append_to_journal(journal, first[0])
    with journal.open("a") as file:
        file.write('{"variant": "random-search", "trunc')
    capsys.readouterr()
    assert cli.main([*common, "--output", str(resumed)]) == 0
    assert "1 runs already done" in capsys.readouterr().out
    assert not journal.exists()
    untimed = [dataclasses.replace(record, seconds=0.0) for record in benchmark.load_records(resumed)]
    assert untimed == [dataclasses.replace(record, seconds=0.0) for record in benchmark.load_records(fresh)]

    benchmark.open_journal(journal, variants, protocol, environment_now)
    with pytest.raises(ValueError, match="delete it to start over"):
        benchmark.open_journal(journal, {"ga:neuron": variants["random-search"]}, protocol, environment_now)
    with pytest.raises(ValueError, match="delete it to start over"):
        benchmark.open_journal(journal, variants, {**protocol, "test_episodes": 100}, environment_now)


def test_a_run_cut_off_while_being_written_does_not_hide_the_runs_after_it(tmp_path):
    arguments = ["benchmark", "--task", "balance", "--generations", "2", "--population", "6", "--episodes", "1",
                 "--validation-episodes", "3", "--max-steps", "50", "--variants", "ga:neuron"]
    variants = cli.benchmark_variants(cli.build_parser().parse_args(arguments))
    records = benchmark.run_benchmark(variants, 2, test_episodes=3, workers=1, progress=None)
    journal = tmp_path / "run.partial.jsonl"
    protocol = {"first_seed": 0, "runs": 2, "test_episodes": 3}
    environment_now = benchmark.environment()
    benchmark.open_journal(journal, variants, protocol, environment_now)
    benchmark.append_to_journal(journal, records[0])
    with journal.open("a") as file:
        file.write('{"variant": "ga:neuron", "trunc')
    benchmark.open_journal(journal, variants, protocol, environment_now)
    benchmark.append_to_journal(journal, records[1])
    assert benchmark.open_journal(journal, variants, protocol, environment_now)[1] == records


def test_overrides_that_would_give_the_variants_different_budgets_are_refused():
    parser = cli.build_parser()
    with pytest.raises(ValueError, match="different numbers of episodes"):
        cli.benchmark_variants(parser.parse_args(["benchmark", "--task", "setpoint", "--generations", "10"]))
    same = cli.benchmark_variants(parser.parse_args(["benchmark", "--task", "setpoint", "--generations", "10",
                                                     "--population", "20", "--episodes", "2"]))
    assert len({cli.episode_budget(config) for config in same.values()}) == 1
