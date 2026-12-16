import numpy as np
import pytest

from ga_nn import physics
from ga_nn.physics import Physics


def test_matches_gymnasium_cartpole_exactly():
    gym = pytest.importorskip("gymnasium")
    env = gym.make("CartPole-v1").unwrapped
    rng = np.random.default_rng(0)
    for episode in range(10):
        env.reset(seed=episode)
        state = tuple(float(v) for v in env.state)
        for _ in range(200):
            action = int(rng.integers(2))
            _, _, terminated, _, _ = env.step(action)
            state = physics.step(state, physics.FORCE_MAG if action else -physics.FORCE_MAG, Physics(), "euler")
            np.testing.assert_allclose(state, env.state, rtol=0, atol=1e-12)
            if terminated:
                break


POLE = Physics()
TEN_SECONDS = 500
THIRTY_SECONDS = 1500


def energy(state, p=POLE):
    """Total mechanical energy of the cart-pole (pole as a uniform rod of length 2l)."""
    _, x_dot, theta, theta_dot = state
    m, M, l = p.pole_mass, p.cart_mass, p.pole_half_length
    pole_vx = x_dot + l * theta_dot * np.cos(theta)
    pole_vy = -l * theta_dot * np.sin(theta)
    inertia = m * (2 * l) ** 2 / 12
    kinetic = 0.5 * M * x_dot**2 + 0.5 * m * (pole_vx**2 + pole_vy**2) + 0.5 * inertia * theta_dot**2
    return kinetic + m * p.gravity * l * np.cos(theta)


@pytest.mark.parametrize("integrator, max_drift", [("rk4", 1e-5), ("semi-implicit", 1e-2)])
def test_free_swing_conserves_energy(integrator, max_drift):
    start = (0.0, 0.0, np.pi - 0.3, 0.0)
    scale = POLE.pole_mass * POLE.gravity * POLE.pole_half_length
    state = start
    for _ in range(THIRTY_SECONDS):
        state = physics.step(state, 0.0, POLE, integrator)
    assert abs(energy(state) - energy(start)) / scale < max_drift


def test_gymnasium_explicit_euler_pumps_energy_into_a_free_swing():
    start = (0.0, 0.0, np.pi - 0.3, 0.0)
    state = start
    for _ in range(THIRTY_SECONDS):
        state = physics.step(state, 0.0, POLE, "euler")
    assert energy(state) - energy(start) > POLE.pole_mass * POLE.gravity * POLE.pole_half_length


def test_rk4_agrees_with_mujoco_under_random_forcing():
    mujoco_replay = pytest.importorskip("ga_nn.mujoco_replay")
    pytest.importorskip("mujoco")
    rng = np.random.default_rng(0)
    for start in [(0.0, 0.0, np.pi - 0.3, 0.0), (0.5, -1.0, 0.2, 3.0)]:
        sim = mujoco_replay.MuJoCoCartPole()
        sim.reset(start)
        ours = start
        for force in rng.uniform(-10, 10, size=TEN_SECONDS):
            theirs = sim.step(force)
            ours = physics.step(ours, force, POLE, "rk4")
        np.testing.assert_allclose(ours, theirs, atol=1e-4)


def test_mujoco_model_follows_randomised_physics():
    mujoco_replay = pytest.importorskip("ga_nn.mujoco_replay")
    pytest.importorskip("mujoco")
    params = Physics(cart_mass=0.9, pole_mass=0.13, pole_half_length=0.7)
    sim = mujoco_replay.MuJoCoCartPole(0.9, 0.13, 0.7)
    start = (0.0, 0.0, 1.0, 0.0)
    sim.reset(start)
    ours = start
    for _ in range(100):
        theirs = sim.step(3.0)
        ours = physics.step(ours, 3.0, params, "rk4")
    np.testing.assert_allclose(ours, theirs, atol=1e-5)


def test_vectorised_step_matches_scalar_steps():
    rng = np.random.default_rng(0)
    states = rng.normal(size=(4, 7))
    forces = rng.normal(size=7) * 10
    batched = physics.step(tuple(states), forces, Physics(), "semi-implicit")
    for i in range(7):
        single = physics.step(tuple(states[:, i]), forces[i], Physics(), "semi-implicit")
        np.testing.assert_allclose([b[i] for b in batched], single)


def test_unknown_integrator():
    with pytest.raises(ValueError):
        physics.step((0.0, 0.0, 0.0, 0.0), 0.0, Physics(), "leapfrog")
