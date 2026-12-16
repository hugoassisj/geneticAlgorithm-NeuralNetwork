from pathlib import Path

import numpy as np

from . import physics, tasks
from .model import Controller
from .physics import Physics
from .simulate import Trajectory

CART_WIDTH, CART_HEIGHT = 0.5, 0.25
PUSH_VISIBLE_STEPS = 12
FORCE_ARROW_METRES_PER_NEWTON = 0.05
PUSH_ARROW_METRES_PER_NEWTON = 0.02
CART_COLOUR, POLE_COLOUR, TARGET_COLOUR, PUSH_COLOUR = "#257de0", "#f47230", "#00b894", "#ec4647"


class CartPoleDrawing:
    def __init__(self, ax, pole_half_length: float = physics.POLE_HALF_LENGTH, show_target: bool = False):
        from matplotlib.patches import Rectangle

        self.ax = ax
        self.pole_length = 2.0 * pole_half_length
        half_width = physics.TRACK_LIMIT + 0.5
        half_height = self.pole_length + 0.25
        ax.set_xlim(-half_width, half_width)
        ax.set_ylim(-half_height, half_height)
        ax.set_aspect("equal")
        ax.set_yticks([])
        ax.set_xlabel("cart position (m)")
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
        ax.axhline(0.0, color="#8c8c8c", linewidth=1.5, zorder=0)
        for edge in (-physics.TRACK_LIMIT, physics.TRACK_LIMIT):
            ax.axvline(edge, color="#8c8c8c", linewidth=1.0, linestyle=":", zorder=0)

        self.target_line = ax.axvline(0.0, color=TARGET_COLOUR, linestyle="--", linewidth=1.2,
                                      visible=show_target, zorder=0)
        self.target_marker, = ax.plot([0.0], [-0.12], marker="^", markersize=10, color=TARGET_COLOUR,
                                      visible=show_target, zorder=1)
        self.cart = Rectangle((-CART_WIDTH / 2, -CART_HEIGHT / 2), CART_WIDTH, CART_HEIGHT,
                              facecolor=CART_COLOUR, edgecolor="#191919", zorder=3)
        ax.add_patch(self.cart)
        self.pole, = ax.plot([0, 0], [0, self.pole_length], color=POLE_COLOUR, linewidth=5,
                             solid_capstyle="round", zorder=4)
        self.axle, = ax.plot([0], [0], "o", color="#191919", markersize=4, zorder=5)
        self.arrows = []
        self.caption = ax.text(0.01, 0.97, "", transform=ax.transAxes, va="top", family="monospace", fontsize=9)

    def update(self, x: float, theta: float, target: float = 0.0, force: float = 0.0, push: float = 0.0,
               caption: str = "") -> None:
        self.cart.set_x(x - CART_WIDTH / 2)
        self.pole.set_data([x, x + self.pole_length * np.sin(theta)], [0.0, self.pole_length * np.cos(theta)])
        self.axle.set_data([x], [0.0])
        self.target_line.set_xdata([target, target])
        self.target_marker.set_xdata([target])
        for arrow in self.arrows:
            arrow.remove()
        self.arrows = []
        if force:
            self.arrows.append(self.ax.arrow(
                x, -0.25, FORCE_ARROW_METRES_PER_NEWTON * force, 0.0, width=0.02, head_width=0.08,
                head_length=0.06, color=CART_COLOUR, zorder=2))
        if push:
            length = PUSH_ARROW_METRES_PER_NEWTON * push
            tail = x - np.sign(push) * CART_WIDTH / 2 - length
            self.arrows.append(self.ax.arrow(
                tail, 0.0, length, 0.0, width=0.05, head_width=0.15, head_length=0.1, color=PUSH_COLOUR,
                length_includes_head=True, zorder=6))
        self.caption.set_text(caption)


def held_pushes(pushes: np.ndarray) -> np.ndarray:
    held = np.zeros_like(pushes)
    current, remaining = 0.0, 0
    for i, push in enumerate(pushes):
        if push:
            current, remaining = push, PUSH_VISIBLE_STEPS
        if remaining:
            held[i] = current
            remaining -= 1
    return held


def save_animation(trajectory: Trajectory, path: Path, title: str = "", show_target: bool = False,
                   fps: int = 25, dpi: int = 80) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    steps_per_frame = max(1, round(1.0 / (fps * trajectory.dt)))
    pushes = held_pushes(trajectory.push)
    returns = np.cumsum(trajectory.reward)

    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.set_title(title, fontsize=10)
    drawing = CartPoleDrawing(ax, trajectory.pole_half_length, show_target)

    def draw(i: int) -> list:
        drawing.update(trajectory.x[i], trajectory.theta[i], trajectory.target[i], trajectory.force[i], pushes[i],
                       f"t = {i * trajectory.dt:5.2f} s\nreturn {returns[i]:6.1f}")
        return []

    fig.tight_layout()
    animation = FuncAnimation(fig, draw, frames=range(0, len(trajectory), steps_per_frame))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    animation.save(path, writer=PillowWriter(fps=round(1.0 / (steps_per_frame * trajectory.dt))), dpi=dpi)
    plt.close(fig)


class InteractiveSession:
    def __init__(self, controller: Controller, push_force: float = 40.0, seed: int | None = None):
        self.task = controller.task
        self.network = controller.network
        self.layers = controller.network.layers(controller.genome)
        self.push_force = push_force
        self.rng = np.random.default_rng(seed)
        self.paused = False
        self.reset()

    def reset(self) -> None:
        episode = tasks.make_episodes(self.task, [int(self.rng.integers(2**31))])
        self.state = tuple(float(value[0]) for value in episode.initial_state)
        self.target = 0.0
        self.pending_push = 0.0
        self.visible_push, self.visible_push_steps = 0.0, 0
        self.force = 0.0
        self.steps = 0
        self.total_reward = 0.0

    def push(self, direction: float) -> None:
        self.pending_push = float(np.sign(direction)) * self.push_force

    def click(self, x: float) -> None:
        if self.task.uses_setpoint:
            reachable = physics.TRACK_LIMIT - 0.3
            self.target = float(np.clip(x, -reachable, reachable))
        else:
            self.push(x - self.state[0])

    def key(self, key: str) -> None:
        actions = {"left": lambda: self.push(-1), "right": lambda: self.push(+1), "r": self.reset,
                   " ": self.toggle_pause}
        if key in actions:
            actions[key]()

    def toggle_pause(self) -> None:
        self.paused = not self.paused

    def advance(self) -> None:
        if self.paused:
            return
        observation = tasks.observe(self.task, self.state, self.target)
        self.force = float(tasks.action_force(self.task, self.network.forward(self.layers, observation)[0]))
        push, self.pending_push = self.pending_push, 0.0
        if push:
            self.visible_push, self.visible_push_steps = push, PUSH_VISIBLE_STEPS
        new_state = physics.step(self.state, self.force + push, Physics(), self.task.integrator)
        self.state = tuple(float(value) for value in new_state)
        self.total_reward += float(tasks.reward(self.task, self.state, self.target))
        self.steps += 1
        if tasks.terminated(self.task, self.state):
            self.reset()

    def shown_push(self) -> float:
        if self.visible_push_steps == 0:
            return 0.0
        self.visible_push_steps -= 1
        return self.visible_push

    def caption(self) -> str:
        text = f"t = {self.steps * physics.TAU:6.2f} s\nreturn {self.total_reward:7.1f}"
        return text + "\n(paused)" if self.paused else text

    def show(self) -> None:
        import matplotlib.pyplot as plt
        from matplotlib.animation import FuncAnimation

        fig, ax = plt.subplots(figsize=(9, 4.2))
        click_action = "move target" if self.task.uses_setpoint else "push towards the click"
        ax.set_title(f"{self.task.name}: click to {click_action} · ←/→ push · r restart · space pause", fontsize=10)
        drawing = CartPoleDrawing(ax, show_target=self.task.uses_setpoint)
        fig.canvas.mpl_connect("key_press_event", lambda event: self.key(event.key))
        fig.canvas.mpl_connect(
            "button_press_event",
            lambda event: self.click(event.xdata) if event.inaxes is ax and event.xdata is not None else None)

        def frame(_) -> list:
            self.advance()
            drawing.update(self.state[0], self.state[2], self.target, self.force, self.shown_push(), self.caption())
            return []

        self.animation = FuncAnimation(fig, frame, interval=1000 * physics.TAU, cache_frame_data=False)
        plt.show()
