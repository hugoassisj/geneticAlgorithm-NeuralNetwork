import itertools
import math

import numpy as np
import pytest

from ga_nn import physics, reference, tasks
from ga_nn.network import MLP
from ga_nn.physics import Physics
from ga_nn.simulate import Evaluator
from ga_nn.tasks import TASKS
from ga_nn.train import evaluation_seeds


def finite_difference_jacobian(function, point: np.ndarray, step: float = 1e-6) -> np.ndarray:
    columns = []
    for i in range(len(point)):
        offset = np.zeros(len(point))
        offset[i] = step
        columns.append((function(point + offset) - function(point - offset)) / (2 * step))
    return np.stack(columns, axis=1)


def continuous_dynamics(point: np.ndarray) -> np.ndarray:
    state, force = tuple(point[:4]), point[4]
    x_acc, theta_acc = physics.accelerations(state, force, Physics())
    return np.array([point[1], x_acc, point[3], theta_acc])


def rk4_step_map(point: np.ndarray) -> np.ndarray:
    return np.array(physics.step(tuple(point[:4]), point[4], Physics(), "rk4"))


def test_linearisation_matches_the_equations_of_motion():
    a, b = reference.linearize_upright()
    jacobian = finite_difference_jacobian(continuous_dynamics, np.zeros(5))
    np.testing.assert_allclose(a, jacobian[:, :4], atol=1e-8)
    np.testing.assert_allclose(b, jacobian[:, 4:], atol=1e-8)


def test_matrix_exponential_of_a_generator_is_a_rotation():
    angle = 2.5
    rotation = reference.matrix_exponential(np.array([[0.0, -angle], [angle, 0.0]]))
    expected = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    np.testing.assert_allclose(rotation, expected, atol=1e-13)


def test_zero_order_hold_model_matches_one_rk4_step_of_the_simulator():
    design = reference.design_lqr()
    jacobian = finite_difference_jacobian(rk4_step_map, np.zeros(5))
    np.testing.assert_allclose(design.a, jacobian[:, :4], atol=1e-6)
    np.testing.assert_allclose(design.b, jacobian[:, 4:], atol=1e-6)


def test_bryson_weights_use_the_track_angle_and_force_limits():
    q, r = reference.bryson_weights()
    limits = [2.4, 2.0, 12 * math.pi / 180, 5.0]
    np.testing.assert_allclose(np.diag(q), [1 / limit**2 for limit in limits])
    np.testing.assert_allclose(r, [[1 / 100]])


def test_dare_solution_satisfies_the_riccati_equation():
    design = reference.design_lqr()
    p = reference.solve_dare(design.a, design.b, design.q, design.r)
    residual = reference.riccati_residual(p, design.a, design.b, design.q, design.r)
    assert np.max(np.abs(residual)) < 1e-10 * np.max(np.abs(p))
    np.testing.assert_array_equal(p, p.T)
    assert np.all(np.linalg.eigvalsh(p) > 0)


def test_dare_solution_equals_the_converged_riccati_recursion():
    design = reference.design_lqr()
    a, b, q, r = design.a, design.b, design.q, design.r
    p = q.copy()
    for _ in range(20_000):
        p = q + a.T @ p @ a - a.T @ p @ b @ np.linalg.solve(r + b.T @ p @ b, b.T @ p @ a)
    np.testing.assert_allclose(reference.solve_dare(a, b, q, r), p, rtol=1e-9)


def test_lqr_gain_pushes_towards_the_leaning_pole():
    gain = reference.design_lqr().gain[0]
    assert gain[2] < 0 and gain[3] < 0


def test_closed_loop_is_stable_for_the_nominal_and_every_randomised_corner_plant():
    design = reference.design_lqr()
    assert design.spectral_radius < 1
    nominal = Physics()
    for scales in itertools.product(*tasks.RANDOMIZED_SCALE_RANGES.values()):
        plant = Physics(**{name: getattr(nominal, name) * scale
                           for name, scale in zip(tasks.RANDOMIZED_SCALE_RANGES, scales, strict=True)})
        a, b = reference.discretize_zero_order_hold(*reference.linearize_upright(plant), physics.TAU)
        assert np.max(np.abs(np.linalg.eigvals(a - b @ design.gain))) < 1


@pytest.mark.parametrize("name", list(TASKS))
def test_decode_recovers_the_state_from_the_observation(name):
    task = TASKS[name]
    rng = np.random.default_rng(0)
    state = tuple(rng.uniform(-1.0, 1.0, size=(2, 3)) for _ in range(4))
    target = rng.uniform(-1.0, 1.0, size=3)
    measured = reference.decode(task, tasks.observe(task, state, target))
    np.testing.assert_allclose(measured.x, state[0], atol=1e-12)
    np.testing.assert_allclose(measured.x_dot, state[1], atol=1e-12)
    np.testing.assert_allclose(measured.theta, state[2], atol=1e-12)
    np.testing.assert_allclose(measured.theta_dot, state[3], atol=1e-12)
    expected_error = state[0] - target if task.uses_setpoint else state[0]
    np.testing.assert_allclose(measured.error, expected_error, atol=1e-12)


@pytest.mark.parametrize("name", list(TASKS))
def test_network_output_reproduces_the_force_through_the_action_mapping(name):
    task = TASKS[name]
    force = np.array([-25.0, -10.0, -3.0, 0.5, 7.0, 10.0, 40.0])
    applied = tasks.action_force(task, reference.network_output_for(task, force))
    expected = np.clip(force, -10, 10) if task.continuous else np.sign(force) * 10
    np.testing.assert_allclose(applied, expected, rtol=1e-10)


def test_lqr_balances_cartpole_v1_for_full_episodes():
    task = TASKS["balance"]
    returns = reference.reference_returns(task, reference.reference_controller(task), range(100))
    assert np.all(returns == task.max_steps)


def test_lqr_brings_the_cart_to_each_set_point():
    task = TASKS["setpoint"]
    trajectory = reference.reference_trajectory(task, reference.reference_controller(task), seed=7)
    assert len(trajectory) == task.max_steps
    segment_ends = np.arange(task.setpoint_interval - 1, task.max_steps, task.setpoint_interval)
    assert np.all(np.abs(trajectory.x[segment_ends] - trajectory.target[segment_ends]) < 0.1)


def test_energy_pumping_never_removes_energy_below_the_upright_level():
    swing_up = reference.EnergySwingUp(centring_frequency=0.0)
    rng = np.random.default_rng(1)
    theta, theta_dot = rng.uniform(-math.pi, math.pi, 1000), rng.uniform(-3.0, 3.0, 1000)
    zeros = np.zeros(1000)
    measured = reference.Measurement(x=zeros, error=zeros, x_dot=zeros, theta=theta, theta_dot=theta_dot)
    energy_rate = -swing_up.cart_acceleration(measured) * theta_dot * np.cos(theta)
    below = swing_up.normalised_energy(theta, theta_dot) < 0
    assert np.all(energy_rate[below] >= 0)


def test_energy_swing_up_then_lqr_holds_the_pole_upright_on_the_nominal_model():
    task = TASKS["swingup"]
    trajectory = reference.reference_trajectory(task, reference.reference_controller(task), seed=3)
    assert len(trajectory) == task.max_steps
    last_two_seconds = slice(-100, None)
    assert np.all(np.cos(trajectory.theta[last_two_seconds]) > math.cos(math.radians(2)))
    assert np.all(np.abs(trajectory.x) <= physics.TRACK_LIMIT)


def test_swing_up_hands_over_to_lqr_inside_the_capture_angle():
    task = TASKS["swingup"]
    controller = reference.reference_controller(task)
    state = tuple(np.array([value]) for value in (0.1, 0.0, 0.0, 0.0))
    near, far = (np.array([value]) for value in (0.1, 0.5))
    near_observation = tasks.observe(task, (*state[:2], near, state[3]), 0.0)
    far_observation = tasks.observe(task, (*state[:2], far, state[3]), 0.0)
    np.testing.assert_allclose(controller(near_observation), controller.balance(near_observation))
    swing_force = controller.swing_up.force(reference.decode(task, far_observation))
    np.testing.assert_allclose(controller(far_observation), reference.network_output_for(task, swing_force))


@pytest.mark.parametrize("name, hidden", [("balance", []), ("setpoint", []), ("swingup-setpoint", [4])])
def test_scoring_reuses_the_evaluator_episode_semantics(name, hidden):
    task = TASKS[name].with_options(max_steps=200, push_probability=0.05, observation_noise=0.05,
                                    randomize_physics=True)
    network = MLP([task.observation_size, *hidden, 1])
    genome = network.init_genome(np.random.default_rng(2)) * 2
    layers = network.layers(genome)
    seeds = range(20, 30)
    ours = reference.reference_returns(task, lambda observation: network.forward(layers, observation)[..., 0], seeds)
    np.testing.assert_array_equal(ours, Evaluator(task, network).returns(genome, seeds)[0])


def test_lqr_scores_like_the_equivalent_linear_network_on_balance():
    task = TASKS["balance"].with_options(push_probability=0.05, observation_noise=0.05)
    gain = reference.design_lqr().gain[0]
    network = MLP([4, 1])
    seeds = range(40)
    lqr = reference.reference_returns(task, reference.reference_controller(task), seeds)
    np.testing.assert_array_equal(lqr, Evaluator(task, network).returns(np.append(-gain, 0.0), seeds)[0])


def test_tuning_keeps_the_best_validation_candidate_and_the_first_on_ties():
    task = TASKS["setpoint"].with_options(max_steps=300)
    grid = {"position_limit": (2.4, 2.4, 0.5)}
    result = reference.tune_on_validation(task, episodes=5, grid=grid)
    seeds = evaluation_seeds("validation", 5)
    scores = [reference.reference_returns(task, reference.reference_controller(task, settings), seeds).mean()
              for settings in reference.grid_settings(grid)]
    assert result.candidates == 3
    assert result.validation_score == max(scores)
    assert result.settings == reference.grid_settings(grid)[int(np.argmax(scores))]
