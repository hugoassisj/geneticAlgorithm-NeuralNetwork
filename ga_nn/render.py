from collections.abc import Sequence
from pathlib import Path

import numpy as np

from . import physics, tasks
from .model import Controller
from .physics import Physics
from .simulate import Trajectory

CART_WIDTH, CART_HEIGHT, WHEEL_RADIUS = 0.5, 0.22, 0.05
TRACK_HEIGHT = -CART_HEIGHT / 2 - 2 * WHEEL_RADIUS
PUSH_VISIBLE_STEPS = 12
FORCE_ARROW_METERS_PER_NEWTON = 0.05
SMALLEST_DRAWN_FORCE = 0.5
ARROW_GAP = 0.05
PUSH_ARROW_METERS_PER_NEWTON = 0.02
PANEL_WIDTH = 7.0
INK, SECONDARY_INK, TRACK_COLOR = "#191919", "#666666", "#bdbdbd"
CART_COLOR, POLE_COLOR, FORCE_COLOR, TARGET_COLOR, PUSH_COLOR = INK, "#257de0", "#e76624", SECONDARY_INK, "#009e7e"


def drawing_xlim() -> tuple[float, float]:
    return -physics.TRACK_LIMIT - 0.4, physics.TRACK_LIMIT + 0.4


def drawing_ylim(pole_length: float, pole_can_hang: bool) -> tuple[float, float]:
    return (-pole_length - 0.3 if pole_can_hang else TRACK_HEIGHT - 0.3), pole_length + 0.3


class CartPoleDrawing:
    def __init__(self, ax, pole_half_length: float = physics.POLE_HALF_LENGTH, show_target: bool = False,
                 pole_can_hang: bool = True, canvas_pole_length: float | None = None):
        from matplotlib.patches import Circle, FancyBboxPatch

        self.ax = ax
        self.pole_length = 2.0 * pole_half_length
        ax.set_xlim(*drawing_xlim())
        ax.set_ylim(*drawing_ylim(canvas_pole_length or self.pole_length, pole_can_hang))
        ax.set_aspect("equal")
        ax.grid(False)
        ax.set_yticks([])
        ax.set_xticks(range(-2, 3), [f"{tick} m" if tick else "0" for tick in range(-2, 3)])
        ax.tick_params(axis="x", length=0, labelsize=12, labelcolor=SECONDARY_INK, pad=2)
        for spine in ax.spines.values():
            spine.set_visible(False)
        limit = physics.TRACK_LIMIT
        ax.plot([-limit, limit], [TRACK_HEIGHT, TRACK_HEIGHT], color=TRACK_COLOR, linewidth=2, zorder=0,
                solid_capstyle="butt")
        for edge in (-limit, limit):
            ax.plot([edge, edge], [TRACK_HEIGHT, TRACK_HEIGHT + 0.18], color=TRACK_COLOR, linewidth=2, zorder=0)

        self.target_line, = ax.plot([0.0, 0.0], [TRACK_HEIGHT, self.pole_length], color=TARGET_COLOR,
                                    linestyle=(0, (4, 3)), linewidth=1.2, visible=show_target, zorder=0)
        self.target_marker, = ax.plot([0.0], [TRACK_HEIGHT - 0.12], marker="^", markersize=8, color=TARGET_COLOR,
                                      visible=show_target, zorder=1)
        self.target_label = ax.text(0.0, self.pole_length + 0.04, "target", ha="center", va="bottom", fontsize=12,
                                    color=TARGET_COLOR, visible=show_target)
        self.cart = FancyBboxPatch((-CART_WIDTH / 2, -CART_HEIGHT / 2), CART_WIDTH, CART_HEIGHT,
                                   boxstyle="round,pad=0,rounding_size=0.04", facecolor=CART_COLOR,
                                   edgecolor="none", zorder=3)
        ax.add_patch(self.cart)
        self.wheels = [Circle((0.0, TRACK_HEIGHT + WHEEL_RADIUS), WHEEL_RADIUS, facecolor=INK, zorder=2)
                       for _ in range(2)]
        for wheel in self.wheels:
            ax.add_patch(wheel)
        self.pole, = ax.plot([0, 0], [0, self.pole_length], color=POLE_COLOR, linewidth=5,
                             solid_capstyle="round", zorder=4)
        self.axle, = ax.plot([0], [0], "o", markerfacecolor="white", markeredgecolor=INK, markersize=5, zorder=5)
        self.transient = []
        self.caption = ax.text(1.0, 1.02, "", transform=ax.transAxes, ha="right", va="bottom", fontsize=13,
                               color=SECONDARY_INK)

    def update(self, x: float, theta: float, target: float = 0.0, force: float = 0.0, push: float = 0.0,
               caption: str = "") -> None:
        self.cart.set_x(x - CART_WIDTH / 2)
        for wheel, side in zip(self.wheels, (-1, 1), strict=True):
            wheel.set_center((x + side * CART_WIDTH / 3, TRACK_HEIGHT + WHEEL_RADIUS))
        self.pole.set_data([x, x + self.pole_length * np.sin(theta)], [0.0, self.pole_length * np.cos(theta)])
        self.axle.set_data([x], [0.0])
        self.target_line.set_xdata([target, target])
        self.target_marker.set_xdata([target])
        self.target_label.set_x(target)
        for artist in self.transient:
            artist.remove()
        self.transient = []
        if abs(force) >= SMALLEST_DRAWN_FORCE:
            length = FORCE_ARROW_METERS_PER_NEWTON * force
            head = min(0.08, 0.6 * abs(length))
            self.transient.append(self.ax.arrow(
                x + np.sign(force) * (CART_WIDTH / 2 + ARROW_GAP), 0.0, length, 0.0, width=0.03,
                head_width=0.1 * head / 0.08 + 0.03, head_length=head, color=FORCE_COLOR,
                length_includes_head=True, zorder=2))
        if push:
            length = PUSH_ARROW_METERS_PER_NEWTON * push
            tail = x - np.sign(push) * (CART_WIDTH / 2 + ARROW_GAP) - length
            height = CART_HEIGHT / 2 + 0.1
            self.transient.append(self.ax.arrow(
                tail, height, length, 0.0, width=0.05, head_width=0.15, head_length=0.1,
                color=PUSH_COLOR, length_includes_head=True, zorder=6))
            self.transient.append(self.ax.text(tail + length / 2, height + 0.1, "push", ha="center", va="bottom",
                                               fontsize=12, color=PUSH_COLOR, zorder=6))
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


def canvas_of(trajectories: Sequence[Trajectory]) -> tuple[float, bool]:
    pole_length = 2.0 * max(trajectory.pole_half_length for trajectory in trajectories)
    pole_can_hang = any(np.any(np.cos(trajectory.theta) < 0) for trajectory in trajectories)
    return pole_length, pole_can_hang


def save_animation(trajectory: Trajectory, path: Path, title: str = "", show_target: bool = False,
                   fps: int = 25, dpi: int = 100, canvas: tuple[float, bool] | None = None) -> None:
    save_animation_grid([trajectory], [title], path, columns=1, show_target=show_target, fps=fps, dpi=dpi,
                        canvas=canvas)


def save_animation_grid(trajectories: Sequence[Trajectory], titles: Sequence[str], path: Path, columns: int = 2,
                        show_target: bool = False, fps: int = 25, dpi: int = 100,
                        canvas: tuple[float, bool] | None = None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    dt = trajectories[0].dt
    steps_per_frame = max(1, round(1.0 / (fps * dt)))
    length = max(len(trajectory) for trajectory in trajectories)
    rows = -(-len(trajectories) // columns)
    pole_length, pole_can_hang = canvas or canvas_of(trajectories)
    row_height = PANEL_WIDTH * np.ptp(drawing_ylim(pole_length, pole_can_hang)) / np.ptp(drawing_xlim()) + 1.0
    fig, axes = plt.subplots(rows, columns, figsize=(PANEL_WIDTH * columns, row_height * rows), squeeze=False)
    panels = []
    for ax, trajectory, title in zip(axes.flat, trajectories, titles, strict=False):
        ax.set_title(title, fontsize=15, color=INK, loc="left")
        drawing = CartPoleDrawing(ax, trajectory.pole_half_length, show_target, pole_can_hang, pole_length)
        panels.append((drawing, trajectory, held_pushes(trajectory.push), np.cumsum(trajectory.reward)))
    for ax in axes.flat[len(trajectories):]:
        ax.axis("off")

    def draw(frame: int) -> list:
        for drawing, trajectory, pushes, returns in panels:
            i = min(frame, len(trajectory) - 1)
            drawing.update(trajectory.x[i], trajectory.theta[i], trajectory.target[i], trajectory.force[i],
                           pushes[i], f"t = {i * dt:.2f} s    return {returns[i]:.1f}")
        return []

    fig.tight_layout()
    animation = FuncAnimation(fig, draw, frames=range(0, length, steps_per_frame))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    animation.save(path, writer=PillowWriter(fps=round(1.0 / (steps_per_frame * dt))), dpi=dpi)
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
        text = f"t = {self.steps * physics.TAU:.2f} s    return {self.total_reward:.1f}"
        return text + "    (paused)" if self.paused else text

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
