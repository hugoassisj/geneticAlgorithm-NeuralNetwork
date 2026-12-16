import numpy as np

from ga_nn import cli
from ga_nn.model import load_controller
from ga_nn.render import InteractiveSession
from ga_nn.train import RANDOM_SEARCH_RECIPES, RECIPES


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


def test_every_method_gets_its_own_recipe_at_the_same_budget():
    arguments = cli.build_parser().parse_args(["train", "--task", "setpoint"])
    ga = cli.train_config(arguments, "ga", "neuron", seed=None)
    random_search = cli.train_config(arguments, "random-search", "neuron", seed=None)
    assert random_search.ga.population_size == RANDOM_SEARCH_RECIPES["setpoint"].ga.population_size
    assert random_search.episode_budget == ga.episode_budget == RECIPES["setpoint"].episode_budget
    assert cli.train_config(arguments, "ga", "gene", seed=None).ga.population_size == ga.ga.population_size
