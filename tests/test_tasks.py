import math

import numpy as np
import pytest

from ga_nn import tasks
from ga_nn.tasks import TASKS, Task, make_episodes


def test_balance_preset_is_cartpole_v1():
    task = TASKS["balance"]
    assert task.feature_names == ["x", "x_dot", "theta", "theta_dot"]
    assert task.max_steps == 500 and not task.continuous and task.integrator == "euler"
    assert math.isclose(task.angle_limit, 12 * 2 * math.pi / 360)
    assert task.solved_score == 475


def test_feature_layout_per_task():
    assert TASKS["setpoint"].feature_names == ["x", "error", "x_dot", "theta", "theta_dot"]
    assert TASKS["swingup"].feature_names == ["x", "x_dot", "cos", "sin", "theta_dot"]
    assert TASKS["swingup-setpoint"].observation_size == 6


def test_episodes_are_deterministic_per_seed():
    task = TASKS["swingup-setpoint"].with_options(push_probability=0.05, observation_noise=0.1,
                                                  randomize_physics=True)
    a, b = make_episodes(task, [3, 4]), make_episodes(task, [3, 4])
    for field in ("targets", "pushes", "sensor_noise"):
        np.testing.assert_array_equal(getattr(a, field), getattr(b, field))
    np.testing.assert_array_equal(a.initial_state, b.initial_state)
    np.testing.assert_array_equal(a.physics.pole_half_length, b.physics.pole_half_length)


def test_options_do_not_change_other_random_streams():
    plain = make_episodes(TASKS["setpoint"], range(5))
    pushed = make_episodes(TASKS["setpoint"].with_options(push_probability=0.1, randomize_physics=True), range(5))
    np.testing.assert_array_equal(plain.initial_state, pushed.initial_state)
    np.testing.assert_array_equal(plain.targets, pushed.targets)
    assert np.count_nonzero(pushed.pushes) > 0


def test_hanging_start_points_down():
    episodes = make_episodes(TASKS["swingup"], range(20))
    assert np.all(np.cos(episodes.initial_state[2]) < -0.99)


def test_setpoints_change_on_schedule_and_stay_in_range():
    task = TASKS["setpoint"]
    targets = make_episodes(task, [0]).targets[0]
    assert targets.shape == (task.max_steps,)
    assert np.all(np.abs(targets) <= task.setpoint_range)
    changes = np.flatnonzero(np.diff(targets)) + 1
    assert set(changes) <= set(range(task.setpoint_interval, task.max_steps, task.setpoint_interval))


def test_push_statistics():
    task = TASKS["balance"].with_options(push_probability=0.02, push_force=30.0)
    pushes = make_episodes(task, range(50)).pushes
    rate = np.count_nonzero(pushes) / pushes.size
    assert abs(rate - 0.02) < 0.005
    nonzero = np.abs(pushes[pushes != 0])
    assert nonzero.min() >= 15.0 and nonzero.max() <= 30.0


def test_rewards_are_bounded_and_peak_at_the_goal():
    for name in ("balance", "setpoint", "swingup", "swingup-setpoint"):
        task = TASKS[name]
        rng = np.random.default_rng(0)
        state = tuple(rng.normal(size=1000) * s for s in (1, 2, 3, 5))
        r = tasks.reward(task, state, rng.uniform(-1.5, 1.5, size=1000))
        assert np.all((r >= 0) & (r <= 1))
        assert tasks.reward(task, (0.7, 0.0, 0.0, 0.0), 0.7) == pytest.approx(1.0)


def test_termination_rules():
    balance, swingup = TASKS["balance"], TASKS["swingup"]
    assert tasks.terminated(balance, (0.0, 0.0, 0.25, 0.0))
    assert not tasks.terminated(swingup, (0.0, 0.0, 3.0, 0.0))
    assert tasks.terminated(swingup, (2.5, 0.0, 0.0, 0.0))


def test_discrete_and_continuous_actions():
    assert list(tasks.action_force(TASKS["balance"], np.array([-0.1, 0.1]))) == [-10.0, 10.0]
    force = tasks.action_force(TASKS["swingup"], np.array([-100.0, 0.0, 0.5]))
    assert force[0] == pytest.approx(-10.0) and force[1] == 0.0 and 0 < force[2] < 10


def test_task_json_round_trip():
    task = TASKS["swingup"].with_options(push_probability=0.01)
    assert Task.from_json(task.to_json()) == task


@pytest.mark.parametrize("kwargs", [{"start": "sideways"}, {"reward": "joy"}, {"integrator": "magic"},
                                    {"push_probability": 2.0}, {"start": "hanging"}])
def test_invalid_tasks_are_rejected(kwargs):
    with pytest.raises(ValueError):
        Task(name="bad", **kwargs)


def test_start_states_are_gymnasiums_for_the_same_seed():
    gym = pytest.importorskip("gymnasium")
    env = gym.make("CartPole-v1").unwrapped
    for seed in [0, 7, 3_000_000_000]:
        env.reset(seed=seed)
        np.testing.assert_array_equal(tasks.initial_state(TASKS["balance"], seed), env.state)


def test_only_the_plain_balance_task_is_cartpole_v1():
    from ga_nn.gymnasium_replay import is_cartpole_v1

    assert is_cartpole_v1(TASKS["balance"])
    assert is_cartpole_v1(TASKS["balance"].with_options(max_steps=200))
    assert not is_cartpole_v1(TASKS["balance"].with_options(integrator="rk4"))
    assert not is_cartpole_v1(TASKS["balance"].with_options(push_probability=0.01))
    assert not is_cartpole_v1(TASKS["setpoint"])
