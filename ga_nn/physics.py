from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

GRAVITY = 9.8
CART_MASS = 1.0
POLE_MASS = 0.1
POLE_HALF_LENGTH = 0.5
FORCE_MAG = 10.0
TAU = 0.02
TRACK_LIMIT = 2.4

State = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


@dataclass(frozen=True)
class Physics:
    cart_mass: np.ndarray | float = CART_MASS
    pole_mass: np.ndarray | float = POLE_MASS
    pole_half_length: np.ndarray | float = POLE_HALF_LENGTH
    gravity: float = GRAVITY


def accelerations(state: State, force, physics: Physics) -> tuple[np.ndarray, np.ndarray]:
    _, _, theta, theta_dot = state
    total_mass = physics.cart_mass + physics.pole_mass
    pole_mass_length = physics.pole_mass * physics.pole_half_length
    sin, cos = np.sin(theta), np.cos(theta)

    temp = (force + pole_mass_length * theta_dot**2 * sin) / total_mass
    theta_acc = (physics.gravity * sin - cos * temp) / (
        physics.pole_half_length * (4.0 / 3.0 - physics.pole_mass * cos**2 / total_mass)
    )
    x_acc = temp - pole_mass_length * theta_acc * cos / total_mass
    return x_acc, theta_acc


def euler_step(state: State, force, physics: Physics, tau: float) -> State:
    x, x_dot, theta, theta_dot = state
    x_acc, theta_acc = accelerations(state, force, physics)
    return (x + tau * x_dot, x_dot + tau * x_acc, theta + tau * theta_dot, theta_dot + tau * theta_acc)


def semi_implicit_euler_step(state: State, force, physics: Physics, tau: float) -> State:
    x, x_dot, theta, theta_dot = state
    x_acc, theta_acc = accelerations(state, force, physics)
    x_dot = x_dot + tau * x_acc
    theta_dot = theta_dot + tau * theta_acc
    return (x + tau * x_dot, x_dot, theta + tau * theta_dot, theta_dot)


def rk4_step(state: State, force, physics: Physics, tau: float) -> State:
    def derivative(s: State) -> State:
        x_acc, theta_acc = accelerations(s, force, physics)
        return (s[1], x_acc, s[3], theta_acc)

    def moved(slope: State, h: float) -> State:
        return tuple(value + h * rate for value, rate in zip(state, slope, strict=True))

    k1 = derivative(state)
    k2 = derivative(moved(k1, tau / 2))
    k3 = derivative(moved(k2, tau / 2))
    k4 = derivative(moved(k3, tau))
    slopes = zip(state, k1, k2, k3, k4, strict=True)
    return tuple(value + tau / 6 * (a + 2 * b + 2 * c + d) for value, a, b, c, d in slopes)


INTEGRATORS: dict[str, Callable[[State, object, Physics, float], State]] = {
    "euler": euler_step,
    "semi-implicit": semi_implicit_euler_step,
    "rk4": rk4_step,
}


def step(state: State, force, physics: Physics, integrator: str, tau: float = TAU) -> State:
    if integrator not in INTEGRATORS:
        raise ValueError(f"unknown integrator {integrator!r}; choose from {sorted(INTEGRATORS)}")
    return INTEGRATORS[integrator](state, force, physics, tau)


def mechanical_energy(state: State, physics: Physics) -> np.ndarray:
    _, x_dot, theta, theta_dot = state
    m, l = physics.pole_mass, physics.pole_half_length
    pole_vx = x_dot + l * theta_dot * np.cos(theta)
    pole_vy = -l * theta_dot * np.sin(theta)
    rod_inertia = m * (2 * l) ** 2 / 12
    kinetic = (0.5 * physics.cart_mass * x_dot**2 + 0.5 * m * (pole_vx**2 + pole_vy**2)
               + 0.5 * rod_inertia * theta_dot**2)
    return kinetic + m * physics.gravity * l * np.cos(theta)
