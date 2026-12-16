import numpy as np
import pytest

from ga_nn.network import MLP
from ga_nn.simulate import Evaluator, rollout
from ga_nn.tasks import TASKS, make_episodes

PUSH_TOWARDS_FALL = np.array([0.0, 0.0, 1.0, 1.0, 0.0])


def test_vectorised_rollout_matches_one_genome_one_episode_at_a_time():
    task = TASKS["swingup-setpoint"].with_options(max_steps=150, push_probability=0.05, observation_noise=0.05,
                                                  randomize_physics=True)
    net = MLP([task.observation_size, 6, 1])
    rng = np.random.default_rng(0)
    population = np.stack([net.init_genome(rng) * 3 for _ in range(4)])
    seeds = [11, 12, 13]
    batched = rollout(task, net, population, make_episodes(task, seeds))
    for p in range(4):
        for e, seed in enumerate(seeds):
            single = rollout(task, net, population[p], make_episodes(task, [seed]))
            assert single[0, 0] == pytest.approx(batched[p, e])


def test_balance_returns_match_gymnasium_from_the_same_start_state():
    gym = pytest.importorskip("gymnasium")
    task, net = TASKS["balance"], MLP([4, 1])
    episodes = make_episodes(task, range(10))
    ours = rollout(task, net, PUSH_TOWARDS_FALL, episodes)
    env = gym.make("CartPole-v1")
    for e in range(10):
        env.reset(seed=0)
        env.unwrapped.state = np.array([v[e] for v in episodes.initial_state])
        observation, total, done = env.unwrapped.state.astype(np.float32), 0.0, False
        while not done:
            action = int(net.forward(net.layers(PUSH_TOWARDS_FALL), observation)[0] > 0)
            observation, reward, terminated, truncated, _ = env.step(action)
            total += reward
            done = terminated or truncated
        assert ours[0, e] == total


def test_recorded_trajectory_is_consistent_with_the_return():
    task, net = TASKS["balance"], MLP([4, 1])
    evaluator = Evaluator(task, net)
    trajectory = evaluator.trajectory(PUSH_TOWARDS_FALL, seed=5)
    assert trajectory.total_reward == evaluator(PUSH_TOWARDS_FALL, [5])[0] == len(trajectory)


def test_max_steps_caps_the_episode():
    task = TASKS["balance"].with_options(max_steps=20)
    assert Evaluator(task, MLP([4, 1]))(PUSH_TOWARDS_FALL, range(5))[0] == 20


def test_network_must_fit_the_task():
    with pytest.raises(ValueError, match="observations"):
        Evaluator(TASKS["swingup"], MLP([4, 1]))(PUSH_TOWARDS_FALL, [0])


def test_recorded_trajectory_ends_on_the_terminating_step():
    task, net = TASKS["balance"], MLP([4, 1])
    never_reacts = np.zeros(5)
    trajectory = Evaluator(task, net).trajectory(never_reacts, seed=0)
    assert 1 <= len(trajectory) < task.max_steps
    assert abs(trajectory.theta[-1]) > task.angle_limit or abs(trajectory.x[-1]) > 2.4


def test_mujoco_scores_close_to_our_simulator():
    mujoco_replay = pytest.importorskip("ga_nn.mujoco_replay")
    pytest.importorskip("mujoco")
    task, net = TASKS["setpoint"].with_options(max_steps=300), MLP([5, 1])
    crude_linear_tracker = np.array([-0.3, -1.0, -0.5, 4.0, 1.0, 0.0])
    ours = Evaluator(task, net).returns(crude_linear_tracker, range(5))[0]
    theirs = mujoco_replay.mujoco_returns(task, net, crude_linear_tracker, range(5))
    np.testing.assert_allclose(ours, theirs, rtol=1e-3)
