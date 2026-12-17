import dataclasses
import json
import math
from collections.abc import Iterable
from dataclasses import dataclass
from enum import IntEnum

import numpy as np

from . import physics
from .physics import Physics, State

GYMNASIUM_ANGLE_LIMIT = 12 * 2 * math.pi / 360
TARGET_TOLERANCE = 0.25
SPIN_TOLERANCE = 2.0
SMALLEST_PUSH_FRACTION = 0.5

FEATURE_SCALES = {
    "x": physics.TRACK_LIMIT,
    "error": physics.TRACK_LIMIT,
    "x_dot": 2.0,
    "theta": GYMNASIUM_ANGLE_LIMIT,
    "cos": 1.0,
    "sin": 1.0,
    "theta_dot": 5.0,
}

RANDOMIZED_SCALE_RANGES = {
    "cart_mass": (0.8, 1.2),
    "pole_mass": (0.5, 1.5),
    "pole_half_length": (0.6, 1.4),
}

ALL_PERTURBATIONS = {"push_probability": 0.02, "randomize_physics": True, "observation_noise": 0.05}


TRAINING_SEEDS_END = 1_000_000_000
VALIDATION_SEEDS_START = TRAINING_SEEDS_END
TEST_SEEDS_START = 3_000_000_000


def training_seeds(rng: np.random.Generator, count: int) -> np.ndarray:
    return rng.integers(0, TRAINING_SEEDS_END, size=count)


def evaluation_seeds(split: str, count: int) -> list[int]:
    starts = {"validation": VALIDATION_SEEDS_START, "test": TEST_SEEDS_START}
    if split not in starts:
        raise ValueError(f"split must be 'validation' or 'test', got {split!r}")
    return list(range(starts[split], starts[split] + count))


class RandomStream(IntEnum):
    START = 0
    TARGETS = 1
    PUSHES = 2
    PHYSICS = 3
    NOISE = 4


@dataclass(frozen=True)
class Task:
    name: str
    start: str = "upright"
    continuous: bool = False
    max_steps: int = 500
    angle_limit: float | None = GYMNASIUM_ANGLE_LIMIT
    setpoint_range: float = 0.0
    setpoint_interval: int = 250
    reward: str = "alive"
    integrator: str = "euler"
    normalize_observations: bool = False
    solved_fraction: float = 0.95
    push_probability: float = 0.0
    push_force: float = 40.0
    randomize_physics: bool = False
    observation_noise: float = 0.0

    def __post_init__(self) -> None:
        if self.start not in ("upright", "hanging"):
            raise ValueError(f"start must be 'upright' or 'hanging', got {self.start!r}")
        if self.start == "hanging" and self.angle_limit is not None:
            raise ValueError("a hanging start needs angle_limit=None")
        if self.reward not in REWARDS:
            raise ValueError(f"unknown reward {self.reward!r}; choose from {sorted(REWARDS)}")
        if self.integrator not in physics.INTEGRATORS:
            raise ValueError(f"unknown integrator {self.integrator!r}")
        if self.max_steps < 1 or self.setpoint_interval < 1:
            raise ValueError("max_steps and setpoint_interval must be positive")
        if not 0.0 <= self.push_probability <= 1.0:
            raise ValueError("push_probability must be in [0, 1]")
        if min(self.setpoint_range, self.observation_noise, self.push_force) < 0:
            raise ValueError("setpoint_range, observation_noise and push_force must be non-negative")

    @property
    def uses_setpoint(self) -> bool:
        return self.setpoint_range > 0

    @property
    def pole_rotates_freely(self) -> bool:
        return self.angle_limit is None

    @property
    def feature_names(self) -> list[str]:
        target = ["error"] if self.uses_setpoint else []
        angle = ["cos", "sin"] if self.pole_rotates_freely else ["theta"]
        return ["x", *target, "x_dot", *angle, "theta_dot"]

    @property
    def observation_size(self) -> int:
        return len(self.feature_names)

    @property
    def solved_score(self) -> float:
        return self.solved_fraction * self.max_steps

    def with_options(self, **changes) -> "Task":
        return dataclasses.replace(self, **{key: value for key, value in changes.items() if value is not None})

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self), sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> "Task":
        return cls(**json.loads(text))


@dataclass(frozen=True)
class Episodes:
    seeds: np.ndarray
    initial_state: State
    targets: np.ndarray
    pushes: np.ndarray
    sensor_noise: np.ndarray | None
    physics: Physics

    def __len__(self) -> int:
        return len(self.seeds)


def random_stream(seed: int, stream: RandomStream) -> np.random.Generator:
    return np.random.default_rng([int(seed), int(stream)])


def initial_state(task: Task, seed: int) -> np.ndarray:
    state = random_stream(seed, RandomStream.START).uniform(-0.05, 0.05, size=4)
    if task.start == "hanging":
        state[2] += math.pi
    return state


def target_schedule(task: Task, seed: int) -> np.ndarray:
    if not task.uses_setpoint:
        return np.zeros(task.max_steps)
    segments = math.ceil(task.max_steps / task.setpoint_interval)
    rng = random_stream(seed, RandomStream.TARGETS)
    targets = rng.uniform(-task.setpoint_range, task.setpoint_range, size=segments)
    return np.repeat(targets, task.setpoint_interval)[:task.max_steps]


def push_schedule(task: Task, seed: int) -> np.ndarray:
    if task.push_probability == 0:
        return np.zeros(task.max_steps)
    rng = random_stream(seed, RandomStream.PUSHES)
    happens = rng.random(task.max_steps) < task.push_probability
    direction = rng.choice([-1.0, 1.0], size=task.max_steps)
    strength = rng.uniform(SMALLEST_PUSH_FRACTION, 1.0, size=task.max_steps) * task.push_force
    return happens * direction * strength


def episode_physics(task: Task, seeds: np.ndarray) -> Physics:
    if not task.randomize_physics:
        return Physics()
    draws = np.array([random_stream(seed, RandomStream.PHYSICS).uniform(size=3) for seed in seeds])
    nominal = Physics()
    scaled = {
        name: getattr(nominal, name) * (low + (high - low) * draws[:, column])
        for column, (name, (low, high)) in enumerate(RANDOMIZED_SCALE_RANGES.items())
    }
    return Physics(**scaled)


def sensor_noise(task: Task, seed: int) -> np.ndarray:
    scales = np.array([FEATURE_SCALES[name] for name in task.feature_names])
    shape = (task.max_steps, task.observation_size)
    return random_stream(seed, RandomStream.NOISE).normal(0.0, task.observation_noise, size=shape) * scales


def make_episodes(task: Task, seeds: Iterable[int]) -> Episodes:
    seeds = np.array([int(seed) for seed in seeds], dtype=np.int64)
    if seeds.size == 0:
        raise ValueError("need at least one episode seed")
    starts = np.array([initial_state(task, seed) for seed in seeds])
    return Episodes(
        seeds=seeds,
        initial_state=tuple(starts[:, i].copy() for i in range(4)),
        targets=np.array([target_schedule(task, seed) for seed in seeds]),
        pushes=np.array([push_schedule(task, seed) for seed in seeds]),
        sensor_noise=np.array([sensor_noise(task, seed) for seed in seeds]) if task.observation_noise > 0 else None,
        physics=episode_physics(task, seeds),
    )


def observe(task: Task, state: State, target, noise: np.ndarray | None = None) -> np.ndarray:
    x, x_dot, theta, theta_dot = state
    features = {
        "x": x,
        "error": x - target,
        "x_dot": x_dot,
        "theta": theta,
        "cos": np.cos(theta),
        "sin": np.sin(theta),
        "theta_dot": theta_dot,
    }
    names = task.feature_names
    observation = np.stack(np.broadcast_arrays(*(features[name] for name in names)), axis=-1)
    if noise is not None:
        observation = observation + noise
    if task.normalize_observations:
        observation = observation / np.array([FEATURE_SCALES[name] for name in names])
    return observation


def action_force(task: Task, output: np.ndarray) -> np.ndarray:
    if task.continuous:
        return physics.FORCE_MAG * np.tanh(output)
    return np.where(output > 0.0, physics.FORCE_MAG, -physics.FORCE_MAG)


def proximity(error, tolerance: float):
    return 1.0 / (1.0 + (error / tolerance) ** 2)


def alive_reward(state: State, target) -> np.ndarray:
    return np.ones_like(state[0])


def tracking_reward(state: State, target) -> np.ndarray:
    return 0.5 + 0.5 * proximity(state[0] - target, TARGET_TOLERANCE)


def swingup_reward(state: State, target) -> np.ndarray:
    x, _, theta, theta_dot = state
    upright = (1.0 + np.cos(theta)) / 2.0
    near_target = 0.5 + 0.5 * proximity(x - target, TARGET_TOLERANCE)
    not_spinning = 0.5 + 0.5 * proximity(theta_dot, SPIN_TOLERANCE)
    return upright * near_target * not_spinning


REWARDS = {"alive": alive_reward, "tracking": tracking_reward, "swingup": swingup_reward}


def reward(task: Task, state: State, target) -> np.ndarray:
    return REWARDS[task.reward](state, target)


def terminated(task: Task, state: State) -> np.ndarray:
    x, _, theta, _ = state
    off_track = np.abs(x) > physics.TRACK_LIMIT
    if task.pole_rotates_freely:
        return off_track
    return off_track | (np.abs(theta) > task.angle_limit)


TASKS: dict[str, Task] = {
    "balance": Task(name="balance"),
    "setpoint": Task(
        name="setpoint",
        continuous=True,
        max_steps=1000,
        setpoint_range=1.5,
        reward="tracking",
        integrator="rk4",
        normalize_observations=True,
        solved_fraction=0.85,
    ),
    "swingup": Task(
        name="swingup",
        start="hanging",
        continuous=True,
        angle_limit=None,
        reward="swingup",
        integrator="rk4",
        normalize_observations=True,
        solved_fraction=0.7,
    ),
    "swingup-setpoint": Task(
        name="swingup-setpoint",
        start="hanging",
        continuous=True,
        max_steps=1000,
        angle_limit=None,
        setpoint_range=1.5,
        reward="swingup",
        integrator="rk4",
        normalize_observations=True,
        solved_fraction=0.7,
    ),
}
