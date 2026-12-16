from collections.abc import Iterable

import numpy as np

from .network import MLP
from .tasks import TASKS, Task, action_force

ENV_ID = "CartPole-v1"


def is_cartpole_v1(task: Task) -> bool:
    return task == TASKS["balance"].with_options(max_steps=task.max_steps)


def gymnasium_returns(network: MLP, genome: np.ndarray, seeds: Iterable[int], max_steps: int = 500) -> list[float]:
    import gymnasium as gym

    layers = network.layers(genome)
    env = gym.make(ENV_ID, max_episode_steps=max_steps)
    returns = []
    try:
        for seed in seeds:
            observation, _ = env.reset(seed=int(seed))
            total, done = 0.0, False
            while not done:
                force = action_force(TASKS["balance"], network.forward(layers, observation)[0])
                observation, reward, terminated, truncated, _ = env.step(int(force > 0))
                total += float(reward)
                done = terminated or truncated
            returns.append(total)
    finally:
        env.close()
    return returns
