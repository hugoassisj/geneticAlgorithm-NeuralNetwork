from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np

from . import physics, tasks
from .network import MLP
from .tasks import Episodes, Task


@dataclass(frozen=True)
class Trajectory:
    x: np.ndarray
    theta: np.ndarray
    target: np.ndarray
    force: np.ndarray
    push: np.ndarray
    reward: np.ndarray
    pole_half_length: float
    dt: float = physics.TAU

    def __len__(self) -> int:
        return len(self.x)

    @property
    def total_reward(self) -> float:
        return float(self.reward.sum())


StepObserver = Callable[[physics.State, np.ndarray, np.ndarray, np.ndarray, np.ndarray], None]
Policy = Callable[[np.ndarray], np.ndarray]


def simulate(
    task: Task,
    policy: Policy,
    episodes: Episodes,
    batch_size: int = 1,
    observer: StepObserver | None = None,
) -> np.ndarray:
    shape = (batch_size, len(episodes))
    state = tuple(np.broadcast_to(value, shape).copy() for value in episodes.initial_state)
    alive = np.ones(shape, dtype=bool)
    returns = np.zeros(shape)

    for t in range(task.max_steps):
        target = episodes.targets[:, t]
        noise = None if episodes.sensor_noise is None else episodes.sensor_noise[:, t]
        observation = tasks.observe(task, state, target, noise)
        force = tasks.action_force(task, policy(observation))
        push = episodes.pushes[:, t]
        state = physics.step(state, force + push, episodes.physics, task.integrator)
        reward = tasks.reward(task, state, target)
        returns += np.where(alive, reward, 0.0)
        if observer is not None:
            observer(state, target, force, push, reward)
        alive &= ~tasks.terminated(task, state)
        if not alive.any():
            break
    return returns


def check_network_fits(task: Task, network: MLP) -> None:
    if network.layer_sizes[0] != task.observation_size:
        raise ValueError(f"task {task.name!r} has {task.observation_size} observations but the network "
                         f"expects {network.layer_sizes[0]} inputs")


def network_policy(network: MLP, population: np.ndarray) -> Policy:
    layers = network.population_layers(population)
    return lambda observation: network.forward(layers, observation)[..., 0]


def rollout(
    task: Task,
    network: MLP,
    population: np.ndarray,
    episodes: Episodes,
    observer: StepObserver | None = None,
) -> np.ndarray:
    population = np.atleast_2d(population)
    check_network_fits(task, network)
    return simulate(task, network_policy(network, population), episodes, len(population), observer)


def record_policy(task: Task, policy: Policy, seed: int) -> Trajectory:
    episodes = tasks.make_episodes(task, [seed])
    log: dict[str, list[float]] = {key: [] for key in ("x", "theta", "target", "force", "push", "reward")}

    def remember(state, target, force, push, reward) -> None:
        for key, value in (("x", state[0]), ("theta", state[2]), ("target", target),
                           ("force", force), ("push", push), ("reward", reward)):
            log[key].append(float(np.ravel(value)[0]))

    simulate(task, policy, episodes, observer=remember)
    pole_half_length = float(np.ravel(episodes.physics.pole_half_length)[0])
    return Trajectory(**{key: np.array(values) for key, values in log.items()}, pole_half_length=pole_half_length)


def record(task: Task, network: MLP, genome: np.ndarray, seed: int) -> Trajectory:
    check_network_fits(task, network)
    return record_policy(task, network_policy(network, np.atleast_2d(genome)), seed)


class Evaluator:
    def __init__(self, task: Task, network: MLP):
        self.task = task
        self.network = network

    def returns(self, population: np.ndarray, seeds: Iterable[int]) -> np.ndarray:
        return rollout(self.task, self.network, population, tasks.make_episodes(self.task, seeds))

    def __call__(self, population: np.ndarray, seeds: Iterable[int]) -> np.ndarray:
        return self.returns(population, seeds).mean(axis=1)

    def trajectory(self, genome: np.ndarray, seed: int) -> Trajectory:
        return record(self.task, self.network, genome, seed)
