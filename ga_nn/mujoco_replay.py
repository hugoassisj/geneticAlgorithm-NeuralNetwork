import importlib.util
from collections.abc import Iterable

import numpy as np

from . import physics, tasks
from .network import MLP
from .tasks import Task

SUBSTEPS = 40

CARTPOLE_XML = """
<mujoco model="cartpole">
  <option timestep="{timestep}" integrator="RK4" gravity="0 0 -{gravity}"/>
  <worldbody>
    <body name="cart">
      <joint name="slider" type="slide" axis="1 0 0"/>
      <inertial pos="0 0 0" mass="{cart_mass}" diaginertia="1e-3 1e-3 1e-3"/>
      <body name="pole">
        <joint name="hinge" type="hinge" axis="0 1 0"/>
        <inertial pos="0 0 {half_length}" mass="{pole_mass}" diaginertia="{rod_inertia} {rod_inertia} 1e-9"/>
      </body>
    </body>
  </worldbody>
  <actuator><motor joint="slider" gear="1"/></actuator>
</mujoco>
"""


def cartpole_xml(cart_mass: float = physics.CART_MASS, pole_mass: float = physics.POLE_MASS,
                 half_length: float = physics.POLE_HALF_LENGTH, gravity: float = physics.GRAVITY) -> str:
    uniform_rod_inertia = pole_mass * (2 * half_length) ** 2 / 12
    return CARTPOLE_XML.format(timestep=physics.TAU / SUBSTEPS, gravity=gravity, cart_mass=cart_mass,
                               pole_mass=pole_mass, half_length=half_length, rod_inertia=uniform_rod_inertia)


class MuJoCoCartPole:
    def __init__(self, cart_mass: float = physics.CART_MASS, pole_mass: float = physics.POLE_MASS,
                 half_length: float = physics.POLE_HALF_LENGTH):
        import mujoco

        self._mujoco = mujoco
        self.model = mujoco.MjModel.from_xml_string(cartpole_xml(cart_mass, pole_mass, half_length))
        self.data = mujoco.MjData(self.model)

    def reset(self, state: tuple[float, float, float, float]) -> None:
        self._mujoco.mj_resetData(self.model, self.data)
        x, x_dot, theta, theta_dot = state
        self.data.qpos[:] = (x, theta)
        self.data.qvel[:] = (x_dot, theta_dot)

    @property
    def state(self) -> tuple[float, float, float, float]:
        return (float(self.data.qpos[0]), float(self.data.qvel[0]), float(self.data.qpos[1]), float(self.data.qvel[1]))

    def step(self, force: float) -> tuple[float, float, float, float]:
        self.data.ctrl[0] = force
        self._mujoco.mj_step(self.model, self.data, nstep=SUBSTEPS)
        return self.state


def is_available() -> bool:
    return importlib.util.find_spec("mujoco") is not None


def mujoco_returns(task: Task, network: MLP, genome: np.ndarray, seeds: Iterable[int]) -> np.ndarray:
    episodes = tasks.make_episodes(task, seeds)
    layers = network.layers(genome)
    count = len(episodes)
    bodies = [np.broadcast_to(getattr(episodes.physics, name), (count,))
              for name in ("cart_mass", "pole_mass", "pole_half_length")]
    simulators: dict[tuple[float, float, float], MuJoCoCartPole] = {}
    returns = np.zeros(count)

    for e in range(count):
        body = tuple(float(values[e]) for values in bodies)
        if body not in simulators:
            simulators[body] = MuJoCoCartPole(*body)
        simulator = simulators[body]
        simulator.reset(tuple(float(values[e]) for values in episodes.initial_state))
        state = simulator.state
        for t in range(task.max_steps):
            target = episodes.targets[e, t]
            noise = None if episodes.sensor_noise is None else episodes.sensor_noise[e, t]
            observation = tasks.observe(task, state, target, noise)
            force = float(tasks.action_force(task, network.forward(layers, observation)[0]))
            state = simulator.step(force + episodes.pushes[e, t])
            returns[e] += float(tasks.reward(task, state, target))
            if tasks.terminated(task, state):
                break
    return returns
