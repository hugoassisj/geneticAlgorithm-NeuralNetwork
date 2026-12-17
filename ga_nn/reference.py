import dataclasses
import itertools
import math
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from . import physics, tasks
from .physics import Physics
from .simulate import Policy, simulate
from .tasks import Task, evaluation_seeds

BRYSON_SCALES = (
    physics.TRACK_LIMIT,
    tasks.FEATURE_SCALES["x_dot"],
    tasks.GYMNASIUM_ANGLE_LIMIT,
    tasks.FEATURE_SCALES["theta_dot"],
)
OUTPUT_SATURATION = 1.0 - 1e-12
NOMINAL_PLANT = Physics()
ACTUATOR_ACCELERATION = physics.FORCE_MAG / (physics.CART_MASS + physics.POLE_MASS)


def linearize_upright(plant: Physics = NOMINAL_PLANT) -> tuple[np.ndarray, np.ndarray]:
    total_mass = plant.cart_mass + plant.pole_mass
    effective_length = plant.pole_half_length * (4.0 / 3.0 - plant.pole_mass / total_mass)
    angle_per_angle = plant.gravity / effective_length
    angle_per_force = -1.0 / (total_mass * effective_length)
    pole_share = plant.pole_mass * plant.pole_half_length / total_mass
    a = np.array([
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, -pole_share * angle_per_angle, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, angle_per_angle, 0.0],
    ])
    b = np.array([[0.0], [1.0 / total_mass - pole_share * angle_per_force], [0.0], [angle_per_force]])
    return a, b


def matrix_exponential(matrix: np.ndarray, terms: int = 20) -> np.ndarray:
    norm = np.linalg.norm(matrix, ord=1)
    squarings = max(0, math.ceil(math.log2(norm))) + 1 if norm > 0 else 0
    scaled = matrix / 2.0**squarings
    result = np.eye(len(matrix))
    term = np.eye(len(matrix))
    for k in range(1, terms + 1):
        term = term @ scaled / k
        result = result + term
    for _ in range(squarings):
        result = result @ result
    return result


def discretize_zero_order_hold(a: np.ndarray, b: np.ndarray, tau: float) -> tuple[np.ndarray, np.ndarray]:
    n, m = b.shape
    augmented = np.zeros((n + m, n + m))
    augmented[:n, :n] = a
    augmented[:n, n:] = b
    exponential = matrix_exponential(augmented * tau)
    return exponential[:n, :n], exponential[:n, n:]


def solve_dare(
    a: np.ndarray, b: np.ndarray, q: np.ndarray, r: np.ndarray, tolerance: float = 1e-13, max_doublings: int = 64
) -> np.ndarray:
    identity = np.eye(len(a))
    transition, coupling, cost = a, b @ np.linalg.solve(r, b.T), q
    for _ in range(max_doublings):
        inverse = np.linalg.inv(identity + coupling @ cost)
        next_cost = cost + transition.T @ cost @ inverse @ transition
        coupling = coupling + transition @ inverse @ coupling @ transition.T
        transition = transition @ inverse @ transition
        converged = np.linalg.norm(next_cost - cost) <= tolerance * np.linalg.norm(next_cost)
        cost = next_cost
        if converged:
            return (cost + cost.T) / 2
    raise RuntimeError("the Riccati doubling iteration did not converge")


def riccati_residual(p: np.ndarray, a: np.ndarray, b: np.ndarray, q: np.ndarray, r: np.ndarray) -> np.ndarray:
    gain = np.linalg.solve(r + b.T @ p @ b, b.T @ p @ a)
    return a.T @ p @ a - a.T @ p @ b @ gain + q - p


def lqr_gain(a: np.ndarray, b: np.ndarray, q: np.ndarray, r: np.ndarray) -> np.ndarray:
    p = solve_dare(a, b, q, r)
    return np.linalg.solve(r + b.T @ p @ b, b.T @ p @ a)


def bryson_weights(
    state_scales: Iterable[float] = BRYSON_SCALES, force_limit: float = physics.FORCE_MAG
) -> tuple[np.ndarray, np.ndarray]:
    return np.diag([1.0 / scale**2 for scale in state_scales]), np.array([[1.0 / force_limit**2]])


@dataclass(frozen=True)
class ReferenceSettings:
    position_scale: float = physics.TRACK_LIMIT
    angle_scale: float = tasks.GYMNASIUM_ANGLE_LIMIT
    position_error_limit: float = math.inf
    acceleration_limit: float = ACTUATOR_ACCELERATION
    energy_gain: float = 10.0
    centering_frequency: float = 1.0
    capture_angle: float = tasks.GYMNASIUM_ANGLE_LIMIT

    @property
    def state_scales(self) -> tuple[float, float, float, float]:
        return (self.position_scale, BRYSON_SCALES[1], self.angle_scale, BRYSON_SCALES[3])


A_PRIORI = ReferenceSettings()


@dataclass(frozen=True)
class LQRDesign:
    a: np.ndarray
    b: np.ndarray
    q: np.ndarray
    r: np.ndarray
    gain: np.ndarray

    @property
    def closed_loop(self) -> np.ndarray:
        return self.a - self.b @ self.gain

    @property
    def spectral_radius(self) -> float:
        return float(np.max(np.abs(np.linalg.eigvals(self.closed_loop))))


def design_lqr(
    settings: ReferenceSettings = A_PRIORI, plant: Physics = NOMINAL_PLANT, tau: float = physics.TAU
) -> LQRDesign:
    a, b = discretize_zero_order_hold(*linearize_upright(plant), tau)
    q, r = bryson_weights(settings.state_scales)
    return LQRDesign(a, b, q, r, lqr_gain(a, b, q, r))


@dataclass(frozen=True)
class Measurement:
    x: np.ndarray
    error: np.ndarray
    x_dot: np.ndarray
    theta: np.ndarray
    theta_dot: np.ndarray

    @property
    def regulation_error(self) -> np.ndarray:
        return np.stack([self.error, self.x_dot, self.theta, self.theta_dot], axis=-1)


def decode(task: Task, observation: np.ndarray) -> Measurement:
    names = task.feature_names
    if task.normalize_observations:
        observation = observation * np.array([tasks.FEATURE_SCALES[name] for name in names])
    features = {name: observation[..., column] for column, name in enumerate(names)}
    theta = features["theta"] if "theta" in features else np.arctan2(features["sin"], features["cos"])
    return Measurement(
        x=features["x"],
        error=features.get("error", features["x"]),
        x_dot=features["x_dot"],
        theta=theta,
        theta_dot=features["theta_dot"],
    )


def network_output_for(task: Task, force: np.ndarray) -> np.ndarray:
    if not task.continuous:
        return force
    return np.arctanh(np.clip(force / physics.FORCE_MAG, -OUTPUT_SATURATION, OUTPUT_SATURATION))


@dataclass(frozen=True)
class LQRController:
    task: Task
    design: LQRDesign
    position_error_limit: float

    def force(self, measured: Measurement) -> np.ndarray:
        limit = self.position_error_limit
        deviation = dataclasses.replace(measured, error=np.clip(measured.error, -limit, limit))
        return -(deviation.regulation_error @ self.design.gain[0])

    def __call__(self, observation: np.ndarray) -> np.ndarray:
        return network_output_for(self.task, self.force(decode(self.task, observation)))


@dataclass(frozen=True)
class EnergySwingUp:
    settings: ReferenceSettings = A_PRIORI
    plant: Physics = NOMINAL_PLANT

    @property
    def natural_frequency(self) -> float:
        return math.sqrt(0.75 * self.plant.gravity / self.plant.pole_half_length)

    def normalized_energy(self, theta: np.ndarray, theta_dot: np.ndarray) -> np.ndarray:
        return 0.5 * (theta_dot / self.natural_frequency) ** 2 + np.cos(theta) - 1.0

    def cart_acceleration(self, measured: Measurement) -> np.ndarray:
        energy = self.normalized_energy(measured.theta, measured.theta_dot)
        pumping = np.sign(measured.theta_dot * np.cos(measured.theta))
        swing = np.clip(self.settings.energy_gain * energy * pumping, -1.0, 1.0) * self.settings.acceleration_limit
        omega = self.settings.centering_frequency
        return swing - omega**2 * measured.x - 2.0 * omega * measured.x_dot

    def force(self, measured: Measurement) -> np.ndarray:
        state = (measured.x, measured.x_dot, measured.theta, measured.theta_dot)
        drift, _ = physics.accelerations(state, 0.0, self.plant)
        unit, _ = physics.accelerations(state, 1.0, self.plant)
        return (self.cart_acceleration(measured) - drift) / (unit - drift)


@dataclass(frozen=True)
class SwingUpThenLQR:
    task: Task
    swing_up: EnergySwingUp
    balance: LQRController
    capture_angle: float

    def __call__(self, observation: np.ndarray) -> np.ndarray:
        measured = decode(self.task, observation)
        near_upright = np.abs(measured.theta) < self.capture_angle
        force = np.where(near_upright, self.balance.force(measured), self.swing_up.force(measured))
        return network_output_for(self.task, force)


def reference_controller(task: Task, settings: ReferenceSettings = A_PRIORI) -> Policy:
    balance = LQRController(task, design_lqr(settings), settings.position_error_limit)
    if task.start == "upright":
        return balance
    return SwingUpThenLQR(task, EnergySwingUp(settings), balance, settings.capture_angle)


def reference_returns(task: Task, controller: Policy, seeds: Iterable[int]) -> np.ndarray:
    return simulate(task, controller, tasks.make_episodes(task, seeds))[0]


UPRIGHT_GRID: dict[str, tuple[float, ...]] = {
    "position_scale": (physics.TRACK_LIMIT, 1.0, 0.5, 0.25, 0.125, 0.0625),
    "angle_scale": tuple(tasks.GYMNASIUM_ANGLE_LIMIT * factor for factor in (1.0, 2.0, 0.5, 0.25)),
    "position_error_limit": (math.inf, 1.0, 0.5, 0.25),
}
SWINGUP_GRID: dict[str, tuple[float, ...]] = {
    "position_scale": (1.0, 0.5, 0.25, 0.125, 0.0625),
    "angle_scale": tuple(tasks.GYMNASIUM_ANGLE_LIMIT * factor for factor in (2.0, 1.0, 0.5)),
    "position_error_limit": (math.inf, 1.0, 0.5),
    "acceleration_limit": (ACTUATOR_ACCELERATION, ACTUATOR_ACCELERATION / 2),
    "energy_gain": (1.0, 3.0, 10.0, 30.0, 100.0, 300.0),
    "centering_frequency": (0.5, 1.0, 2.0),
    "capture_angle": tuple(math.radians(degrees) for degrees in (12, 30, 45, 60, 90)),
}


def tuning_grid(task: Task) -> dict[str, tuple[float, ...]]:
    return UPRIGHT_GRID if task.start == "upright" else SWINGUP_GRID


def grid_settings(grid: dict[str, tuple[float, ...]]) -> list[ReferenceSettings]:
    names = list(grid)
    return [ReferenceSettings(**dict(zip(names, values, strict=True))) for values in itertools.product(*grid.values())]


@dataclass(frozen=True)
class TuningResult:
    settings: ReferenceSettings
    validation_score: float
    candidates: int


def tune_on_validation(
    task: Task, validation_episodes: int = 100, grid: dict[str, tuple[float, ...]] | None = None
) -> TuningResult:
    seeds = evaluation_seeds("validation", validation_episodes)
    candidates = grid_settings(grid or tuning_grid(task))
    best, best_score = candidates[0], -math.inf
    for settings in candidates:
        score = float(reference_returns(task, reference_controller(task, settings), seeds).mean())
        if score > best_score:
            best, best_score = settings, score
    return TuningResult(best, best_score, len(candidates))


VALIDATION_TUNED: dict[str, ReferenceSettings] = {
    "balance": A_PRIORI,
    "setpoint": ReferenceSettings(position_scale=0.5, position_error_limit=1.0),
    "swingup": ReferenceSettings(
        position_scale=0.25, angle_scale=2 * tasks.GYMNASIUM_ANGLE_LIMIT, energy_gain=100.0,
        capture_angle=math.radians(45),
    ),
    "swingup-setpoint": ReferenceSettings(
        position_scale=0.25, angle_scale=2 * tasks.GYMNASIUM_ANGLE_LIMIT, position_error_limit=1.0, energy_gain=3.0,
        capture_angle=math.radians(30),
    ),
}

PERTURBATION_TUNED: dict[str, ReferenceSettings] = {
    "balance": ReferenceSettings(angle_scale=2 * tasks.GYMNASIUM_ANGLE_LIMIT),
    "setpoint": ReferenceSettings(position_scale=1.0, position_error_limit=1.0),
    "swingup": ReferenceSettings(
        position_scale=1.0, position_error_limit=1.0, energy_gain=1.0, centering_frequency=2.0,
        capture_angle=math.radians(45),
    ),
    "swingup-setpoint": ReferenceSettings(
        position_scale=1.0, angle_scale=2 * tasks.GYMNASIUM_ANGLE_LIMIT, energy_gain=1.0, centering_frequency=2.0,
        capture_angle=math.radians(30),
    ),
}
