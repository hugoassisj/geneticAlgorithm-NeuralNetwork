from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_hex, to_rgb
from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

from ga_nn.tasks import TASKS
from ga_nn.train import RECIPES, TrainConfig

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs" / "figures" / "system_diagram.png"

INK, SECONDARY_INK, GRID = "#191919", "#666666", "#e6e6e6"
CARD_EDGE, PANEL = "#d0d0d0", "#f3f3f3"
BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"
GREY, LIGHT_GREY = "#8c8c8c", "#c4c4c4"
WHITE = "#ffffff"

TITLE_SIZE, TEXT_SIZE, LABEL_SIZE, SMALL_SIZE = 11.5, 9, 8.5, 8
COLUMN_WIDTHS = (25.0, 33.0, 33.0, 25.0)
COLUMN_GAP = 6.5
TOP_ROW = (42.0, 30.0)
BOTTOM_ROW = (17.0, 18.0)
PROTOCOL_ROW = (1.5, 9.0)
DESCRIPTION_TOP = {TOP_ROW[1]: 7.6, BOTTOM_ROW[1]: 5.7}
FIGURE_SIZE = (13.55, 7.8)
LIMITS = ((0.0, 135.5), (0.0, 78.0))



def span(values, pattern: str = "{:g}") -> str:
    low, high = min(values), max(values)
    return pattern.format(low) if low == high else f"{pattern.format(low)}–{pattern.format(high)}"


SETTINGS = {
    "population": span([recipe.ga.population_size for recipe in RECIPES.values()]),
    "swingup_inputs": TASKS["swingup"].observation_size,
    "swingup_hidden": RECIPES["swingup"].hidden[0],
    "episodes": span([recipe.episodes for recipe in RECIPES.values()]),
    "tournament": span([recipe.ga.tournament_size for recipe in RECIPES.values()]),
    "elites": span([recipe.ga.elite_count for recipe in RECIPES.values()]),
    "crossover_rate": span([recipe.ga.crossover_rate for recipe in RECIPES.values()]),
    "mutation_rate": span([recipe.ga.mutation_rate for recipe in RECIPES.values()]),
    "mutation_sigma": span([recipe.ga.mutation_sigma for recipe in RECIPES.values()]),
    "validation_episodes": TrainConfig.validation_episodes,
}

RNG = np.random.default_rng(7)
BLUE_TINTS = (0.3, 0.5, 0.7, 0.85, 1.0)
CHILD_PATTERN = (0, 1, 1, 0)
MUTATED_CELLS = (4, 10)
GENE_CELL, BLOCK_GAP = 0.85, 0.5

plt.rcParams.update({
    "mathtext.fontset": "custom",
    "mathtext.rm": plt.rcParams["font.family"][0],
    "mathtext.it": f"{plt.rcParams['font.family'][0]}:italic",
    "mathtext.bf": f"{plt.rcParams['font.family'][0]}:bold",
    "mathtext.cal": plt.rcParams["font.family"][0],
    "mathtext.sf": plt.rcParams["font.family"][0],
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "savefig.facecolor": WHITE,
})


@dataclass(frozen=True)
class Box:
    x: float
    y: float
    w: float
    h: float

    @property
    def cx(self) -> float:
        return self.x + self.w / 2

    @property
    def cy(self) -> float:
        return self.y + self.h / 2

    @property
    def right(self) -> float:
        return self.x + self.w

    @property
    def top(self) -> float:
        return self.y + self.h


def tint(color: str, strength: float) -> str:
    rgb = np.array(to_rgb(color))
    return to_hex(1 - strength * (1 - rgb))


def column_boxes(row: tuple[float, float]) -> list[Box]:
    lefts = np.cumsum((0.0, *COLUMN_WIDTHS[:-1])) + COLUMN_GAP * np.arange(len(COLUMN_WIDTHS))
    return [Box(float(left), row[0], width, row[1]) for left, width in zip(lefts, COLUMN_WIDTHS, strict=True)]


def draw_card(ax, box: Box, fill: str = WHITE, edge: str = CARD_EDGE) -> None:
    ax.add_patch(FancyBboxPatch((box.x, box.y), box.w, box.h, boxstyle="round,pad=0,rounding_size=1.2",
                                facecolor=fill, edgecolor=edge, linewidth=1.0))


def draw_card_text(ax, box: Box, title: str, description: str) -> None:
    ax.text(box.cx, box.top - 2.6, title, ha="center", va="center", fontsize=TITLE_SIZE,
            fontweight="bold", color=INK)
    ax.text(box.cx, box.y + DESCRIPTION_TOP[box.h], description, ha="center", va="top", fontsize=TEXT_SIZE,
            color=SECONDARY_INK, linespacing=1.45)


def draw_arrow(ax, start, end, color: str = SECONDARY_INK, dashed: bool = False, width: float = 1.1) -> None:
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>,head_length=4.5,head_width=2.6", color=color,
                                 linewidth=width, linestyle=(0, (3, 2.5)) if dashed else "-",
                                 shrinkA=0, shrinkB=0, joinstyle="miter", capstyle="butt"))


def draw_dashed_route(ax, points) -> None:
    xs, ys = zip(*points, strict=True)
    ax.plot(xs, ys, color=SECONDARY_INK, linewidth=1.1, linestyle=(0, (3, 2.5)))
    (x0, y0), (x1, y1) = points[-2], points[-1]
    direction = np.array([x1 - x0, y1 - y0]) / np.hypot(x1 - x0, y1 - y0)
    draw_arrow(ax, tuple(np.array([x1, y1]) - 1.4 * direction), (x1, y1))


def draw_strip(ax, x: float, y: float, colors, cell: float = 0.9, height: float = 1.2,
               block_size: int | None = None, block_gap: float = 0.45) -> float:
    left = x
    for index, color in enumerate(colors):
        if block_size and index and index % block_size == 0:
            left += block_gap
        ax.add_patch(Rectangle((left, y - height / 2), cell * 0.82, height, facecolor=color, edgecolor="none"))
        left += cell
    return left - x


def blue_cells(count: int) -> list[str]:
    return [tint(BLUE, strength) for strength in RNG.choice(BLUE_TINTS, size=count)]


def grey_cells(count: int) -> list[str]:
    return [tint(GREY, strength) for strength in RNG.choice((0.35, 0.55, 0.75), size=count)]


def child_cells(parents: list[list[str]], pattern, block_size: int) -> list[str]:
    return [parents[pattern[i // block_size]][i] for i in range(len(parents[0]))]


def draw_population(ax, box: Box) -> None:
    rows, columns, cell = 6, 12, 1.65
    left = box.cx - columns * cell / 2
    for row in range(rows):
        y = box.top - 9.6 - row * cell
        for column, color in enumerate(blue_cells(columns)):
            ax.add_patch(Rectangle((left + column * cell, y - cell / 2), cell * 0.86, cell * 0.86,
                                   facecolor=color, edgecolor="none"))
    draw_card_text(ax, box, "Population",
                   f"{SETTINGS['population']} genomes, each a flat\nvector of weights and biases")


def network_layout(box: Box):
    middle = box.y + 15.4
    inputs = [(box.x + 10.5, middle + (2 - i) * 2.15) for i in range(5)]
    hidden = [(box.x + 18.5, middle + (2.5 - i) * 1.95) for i in range(6)]
    output = (box.x + 26.0, middle)
    return inputs, hidden, output


def draw_neuron(ax, center, color: str, radius: float = 0.62, edge: str = WHITE) -> None:
    ax.add_patch(Circle(center, radius, facecolor=color, edgecolor=edge, linewidth=0.8, zorder=3))


def draw_genome_blocks(ax, box: Box, hidden_count: int, inputs_per_neuron: int):
    block = inputs_per_neuron + 1
    colors = [BLUE] * block + [LIGHT_GREY] * block * (hidden_count - 1) + [ORANGE] * (hidden_count + 1)
    cell, gap = 0.5, 0.55
    width = len(colors) * cell + hidden_count * gap
    left, y = box.cx - width / 2, box.top - 5.6
    starts = [left + k * (block * cell + gap) for k in range(hidden_count + 1)]
    for k, start in enumerate(starts):
        size = block if k < hidden_count else hidden_count + 1
        for i in range(size):
            ax.add_patch(Rectangle((start + i * cell, y - 0.65), cell * 0.78, 1.3,
                                   facecolor=colors[min(k * block + i, len(colors) - 1)], edgecolor="none"))
    first_center = starts[0] + block * cell / 2
    last_center = starts[-1] + (hidden_count + 1) * cell / 2
    return (first_center, y - 0.65), (last_center, y - 0.65)


def draw_network(ax, box: Box) -> None:
    inputs, hidden, output = network_layout(box)
    for start in inputs:
        for index, end in enumerate(hidden):
            color, width = (BLUE, 0.9) if index == 0 else (GRID, 0.6)
            ax.plot(*zip(start, end, strict=True), color=color, linewidth=width, zorder=2 if index == 0 else 1)
    for start in hidden:
        ax.plot(*zip(start, output, strict=True), color=tint(ORANGE, 0.55), linewidth=0.7, zorder=1)
    for center in inputs:
        draw_neuron(ax, center, GREY)
    for index, center in enumerate(hidden):
        draw_neuron(ax, center, BLUE if index == 0 else LIGHT_GREY)
    draw_neuron(ax, output, ORANGE, radius=0.75)
    labels = [r"$x$", r"$\dot{x}$", r"$\cos\,\theta$", r"$\sin\,\theta$", r"$\dot{\theta}$"]
    for (x, y), label in zip(inputs, labels, strict=True):
        ax.text(x - 1.2, y, label, ha="right", va="center", fontsize=SMALL_SIZE, color=INK)
    ax.text(output[0] + 1.3, output[1], r"$y$", ha="left", va="center", fontsize=LABEL_SIZE, color=INK)
    first_block, output_block = draw_genome_blocks(ax, box, len(hidden), len(inputs))
    draw_connector(ax, first_block, (hidden[0][0] - 0.5, hidden[0][1] + 0.45), BLUE)
    draw_connector(ax, output_block, (output[0] + 0.35, output[1] + 0.7), ORANGE)
    draw_card_text(ax, box, "Genome → network",
                   "genes grouped by neuron: incoming weights + bias\n"
                   f"swingup: {SETTINGS['swingup_inputs']} inputs, {SETTINGS['swingup_hidden']} tanh hidden units "
                   "(drawn: 6)\n"
                   r"linear output $y$, force $F$ = 10 N · tanh($y$)")


def draw_connector(ax, start, end, color: str) -> None:
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-", connectionstyle="arc3,rad=0.15", color=color,
                                 linewidth=0.9, linestyle=(0, (2, 1.6)), shrinkA=0.3, shrinkB=0.3, zorder=2))


def draw_cart_pole(ax, box: Box) -> None:
    track_y, center, scale = box.y + 15.2, box.cx - 1.0, 5.2
    cart_x = center + 0.55 * scale
    ax.plot([center - 2.4 * scale, center + 2.4 * scale], [track_y, track_y], color=LIGHT_GREY, linewidth=1.4,
            solid_capstyle="butt")
    for position, label in ((-2.4, "−2.4 m"), (2.4, "+2.4 m")):
        x = center + position * scale
        ax.plot([x, x], [track_y - 0.5, track_y + 0.5], color=LIGHT_GREY, linewidth=1.2)
        ax.text(x, track_y - 1.3, label, ha="center", va="top", fontsize=SMALL_SIZE, color=SECONDARY_INK)
    target_x = center + 1.95 * scale
    ax.plot([target_x, target_x], [track_y, track_y + 7.6], color=SECONDARY_INK, linewidth=0.9,
            linestyle=(0, (2, 2)))
    ax.text(target_x, track_y + 8.2, r"target $x^{*}$", ha="center", va="bottom", fontsize=SMALL_SIZE,
            color=SECONDARY_INK)
    draw_position_marker(ax, center, cart_x, track_y - 1.9)
    cart_w, cart_h = 5.0, 2.3
    ax.add_patch(FancyBboxPatch((cart_x - cart_w / 2, track_y + 0.15), cart_w, cart_h,
                                boxstyle="round,pad=0,rounding_size=0.35", facecolor=INK, edgecolor="none", zorder=3))
    pivot = (cart_x, track_y + 0.15 + cart_h)
    draw_pole(ax, pivot, np.deg2rad(24.0), 8.6)
    arrow_y = track_y + 0.15 + cart_h / 2
    draw_arrow(ax, (cart_x - cart_w / 2 - 5.2, arrow_y), (cart_x - cart_w / 2 - 0.4, arrow_y), color=ORANGE,
               width=2.0)
    ax.text(cart_x - cart_w / 2 - 2.9, arrow_y + 1.0, r"$F$", ha="center", va="bottom", fontsize=LABEL_SIZE,
            color=INK)


def draw_position_marker(ax, origin: float, cart_x: float, y: float) -> None:
    ax.add_patch(FancyArrowPatch((origin, y), (cart_x, y), arrowstyle="-|>,head_length=3.5,head_width=2",
                                 color=SECONDARY_INK, linewidth=0.9, shrinkA=0, shrinkB=0))
    ax.plot([origin, origin], [y - 0.55, y + 0.55], color=SECONDARY_INK, linewidth=0.9)
    ax.text((origin + cart_x) / 2, y - 0.5, r"$x$", ha="center", va="top", fontsize=LABEL_SIZE, color=INK)


def draw_pole(ax, pivot, angle: float, length: float) -> None:
    tip = (pivot[0] + length * np.sin(angle), pivot[1] + length * np.cos(angle))
    ax.plot([pivot[0], pivot[0]], [pivot[1], pivot[1] + length * 0.75], color=SECONDARY_INK, linewidth=0.8,
            linestyle=(0, (2, 2)), zorder=2)
    ax.plot(*zip(pivot, tip, strict=True), color=BLUE, linewidth=4.2, solid_capstyle="round", zorder=4)
    ax.add_patch(Circle(pivot, 0.45, facecolor=WHITE, edgecolor=INK, linewidth=1.2, zorder=5))
    radius = length * 0.5
    ax.add_patch(Arc(pivot, 2 * radius, 2 * radius, theta1=90 - np.rad2deg(angle), theta2=90,
                     color=SECONDARY_INK, linewidth=0.9, zorder=2))
    middle = np.pi / 2 - angle / 2
    ax.text(pivot[0] + (radius + 1.0) * np.cos(middle), pivot[1] + (radius + 1.0) * np.sin(middle), r"$\theta$",
            ha="center", va="center", fontsize=LABEL_SIZE, color=INK)


def draw_simulation(ax, box: Box) -> None:
    draw_cart_pole(ax, box)
    draw_card_text(ax, box, "Simulation",
                   "frictionless cart-pole at 50 Hz (Δt = 0.02 s)\nRK4 (balance: Euler and ±10 N, as CartPole-v1)\n"
                   "all genomes × episodes in one vectorized step")


def draw_fitness(ax, box: Box) -> None:
    heights = np.array([11.5, 10.4, 10.0, 7.6, 6.7, 6.2, 5.1, 3.2, 3.0, 2.6])
    bar, step = 1.25, 1.65
    left = box.cx - len(heights) * step / 2
    base = box.y + 10.6
    for index, height in enumerate(heights):
        ax.add_patch(Rectangle((left + index * step, base), bar, height, facecolor=BLUE if index < 2 else LIGHT_GREY,
                               edgecolor="none"))
    ax.text(left + step, base + heights[0] + 0.8, "elites", ha="center", va="bottom", fontsize=SMALL_SIZE,
            color=SECONDARY_INK)
    draw_card_text(ax, box, "Fitness",
                   f"mean return over {SETTINGS['episodes']} training\nepisodes, new every generation")


def draw_tournament(ax, box: Box) -> None:
    heights, base = (3.0, 5.6, 4.1), box.y + 7.2
    left = box.x + 5.0
    for index, height in enumerate(heights):
        color = BLUE if height == max(heights) else LIGHT_GREY
        ax.add_patch(Rectangle((left + index * 1.9, base), 1.4, height, facecolor=color, edgecolor="none"))
    draw_arrow(ax, (left + 7.0, base + 2.6), (left + 10.4, base + 2.6))
    draw_strip(ax, left + 11.2, base + 2.6, blue_cells(6), cell=0.9)
    ax.text(left + 13.8, base + 4.0, "parent", ha="center", va="bottom", fontsize=SMALL_SIZE, color=SECONDARY_INK)
    draw_card_text(ax, box, "Tournament selection",
                   f"{SETTINGS['tournament']} genomes drawn at random;\nthe fittest becomes a parent")


def draw_crossover(ax, box: Box, parents: list[list[str]], child: list[str]) -> None:
    labels = ("parent 1", "parent 2", "child")
    rows = (box.top - 6.4, box.top - 8.4, box.top - 10.9)
    strip_left = box.x + 13.5
    for label, y, colors in zip(labels, rows, (*parents, child), strict=True):
        ax.text(strip_left - 1.2, y, label, ha="right", va="center", fontsize=SMALL_SIZE, color=SECONDARY_INK)
        draw_strip(ax, strip_left, y, colors, cell=GENE_CELL, block_size=3, block_gap=BLOCK_GAP)
    draw_card_text(ax, box, "Neuron-level crossover",
                   f"with probability {SETTINGS['crossover_rate']}, whole neurons from either parent\n"
                   "(also compared: single genes, and none)")


def draw_mutation(ax, box: Box, child: list[str], mutant: list[str]) -> None:
    y = box.top - 8.6
    width = len(child) * GENE_CELL + 3 * BLOCK_GAP
    left = box.cx - width - 2.6
    draw_strip(ax, left, y, child, cell=GENE_CELL, block_size=3, block_gap=BLOCK_GAP)
    draw_arrow(ax, (box.cx - 1.6, y), (box.cx + 1.6, y))
    draw_strip(ax, box.cx + 2.6, y, mutant, cell=GENE_CELL, block_size=3, block_gap=BLOCK_GAP)
    ax.text(box.cx + 2.6 + width / 2, y - 1.5, "mutated genes", ha="center", va="top", fontsize=SMALL_SIZE,
            color=SECONDARY_INK)
    ax.text(left + width / 2, y - 1.5, "child", ha="center", va="top", fontsize=SMALL_SIZE, color=SECONDARY_INK)
    draw_card_text(ax, box, "Gaussian mutation", f"each gene, with probability {SETTINGS['mutation_rate']},\n"
                   f"gets noise drawn from N(0, σ²), σ = {SETTINGS['mutation_sigma']}")


def draw_next_generation(ax, box: Box, children: list[list[str]]) -> None:
    rows = (box.top - 5.6, box.top - 7.0, box.top - 9.0, box.top - 10.4)
    strips = [blue_cells(12), blue_cells(12), *children]
    left = box.x + 2.8
    for y, colors in zip(rows, strips, strict=True):
        draw_strip(ax, left, y, colors, cell=0.85, height=1.1)
    ax.text(left + 11.3, (rows[0] + rows[1]) / 2, "2 elites", ha="left", va="center", fontsize=SMALL_SIZE,
            color=SECONDARY_INK)
    ax.text(left + 11.3, (rows[2] + rows[3]) / 2, "P − 2 children", ha="left", va="center", fontsize=SMALL_SIZE,
            color=SECONDARY_INK)
    draw_card_text(ax, box, "Next generation", "same size P; it becomes\nthe population")


def draw_arrow_label(ax, x: float, y: float, text: str, va: str) -> None:
    ax.text(x, y, text, ha="center", va=va, fontsize=SMALL_SIZE, color=SECONDARY_INK, linespacing=1.3)


def draw_top_row_links(ax, cards: list[Box]) -> None:
    population, network, simulation, fitness = cards
    gap_center = (population.right + network.x) / 2
    draw_arrow(ax, (population.right + 0.8, population.cy), (network.x - 0.8, population.cy))
    draw_arrow_label(ax, gap_center, population.cy + 0.8, "genome", "bottom")
    loop_center = (network.right + simulation.x) / 2
    draw_arrow(ax, (network.right + 0.8, network.cy + 3.0), (simulation.x - 0.8, network.cy + 3.0))
    draw_arrow_label(ax, loop_center, network.cy + 3.8, r"$F$", "bottom")
    draw_arrow(ax, (simulation.x - 0.8, network.cy - 3.0), (network.right + 0.8, network.cy - 3.0))
    draw_arrow_label(ax, loop_center, network.cy - 3.8, "state\n" + r"$x, \dot{x}, \theta, \dot{\theta}$", "top")
    draw_arrow(ax, (simulation.right + 0.8, simulation.cy), (fitness.x - 0.8, simulation.cy))
    draw_arrow_label(ax, (simulation.right + fitness.x) / 2, simulation.cy + 0.8, "returns", "bottom")


def draw_bottom_row_links(ax, top: list[Box], bottom: list[Box]) -> None:
    for left, right in pairwise(bottom):
        draw_arrow(ax, (right.x - 0.8, right.cy), (left.right + 0.8, right.cy))
    fitness, population = top[-1], top[0]
    down_x, up_x = fitness.right - 5.0, population.x + 5.0
    draw_arrow(ax, (down_x, fitness.y - 0.6), (down_x, bottom[-1].top + 0.6))
    draw_arrow(ax, (up_x, bottom[0].top + 0.6), (up_x, population.y - 0.6))
    lane = (fitness.y + bottom[0].top) / 2
    elite_start, elite_end = fitness.x + 5.0, population.right - 5.0
    draw_dashed_route(ax, [(elite_start, fitness.y - 0.6), (elite_start, lane), (elite_end, lane),
                           (elite_end, bottom[0].top + 0.6)])
    ax.text((elite_start + elite_end) / 2, lane + 0.5,
            f"the {SETTINGS['elites']} best genomes are copied unchanged (elitism)",
            ha="center", va="bottom", fontsize=SMALL_SIZE, color=SECONDARY_INK,
            bbox={"facecolor": WHITE, "edgecolor": "none", "pad": 1.5})


def draw_protocol(ax, boxes: list[Box]) -> None:
    texts = (
        (f"{SETTINGS['episodes']} training episodes per generation", "→ fitness, new seeds every time"),
        (f"{SETTINGS['validation_episodes']} validation episodes", "→ the returned network and all settings"),
        ("100 test episodes", "→ the reported score, never used to train"),
        ("same test episodes re-scored", "in MuJoCo (balance: also Gymnasium)"),
    )
    for box, (headline, detail) in zip(boxes, texts, strict=True):
        draw_card(ax, box, fill=PANEL, edge=PANEL)
        ax.text(box.cx, box.cy + 1.4, headline, ha="center", va="center", fontsize=TEXT_SIZE, color=INK)
        ax.text(box.cx, box.cy - 1.4, detail, ha="center", va="center", fontsize=SMALL_SIZE, color=SECONDARY_INK)
    for left, right in pairwise(boxes):
        draw_arrow(ax, (left.right + 0.8, left.cy), (right.x - 0.8, left.cy))


def draw_section_title(ax, y: float, text: str) -> None:
    ax.text(0.0, y, text, ha="left", va="center", fontsize=TITLE_SIZE + 1, fontweight="bold", color=SECONDARY_INK)


def main() -> None:
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.set_xlim(*LIMITS[0])
    ax.set_ylim(*LIMITS[1])
    ax.set_aspect("equal")
    ax.axis("off")
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)

    top, bottom, protocol = column_boxes(TOP_ROW), column_boxes(BOTTOM_ROW), column_boxes(PROTOCOL_ROW)
    for box in (*top, *bottom):
        draw_card(ax, box)
    draw_section_title(ax, TOP_ROW[0] + TOP_ROW[1] + 3.2, "Evolution loop")
    draw_population(ax, top[0])
    draw_network(ax, top[1])
    draw_simulation(ax, top[2])
    draw_fitness(ax, top[3])

    parents = [blue_cells(12), grey_cells(12)]
    child = child_cells(parents, CHILD_PATTERN, 3)
    mutant = [GREEN if index in MUTATED_CELLS else color for index, color in enumerate(child)]
    children = [child_cells([blue_cells(12), grey_cells(12)], pattern, 3) for pattern in ((0, 1, 0, 0), (1, 0, 1, 1))]
    children = [[GREEN if index == cell else color for index, color in enumerate(strip)]
                for strip, cell in zip(children, (7, 2), strict=True)]
    draw_next_generation(ax, bottom[0], children)
    draw_mutation(ax, bottom[1], child, mutant)
    draw_crossover(ax, bottom[2], parents, child)
    draw_tournament(ax, bottom[3])

    draw_top_row_links(ax, top)
    draw_bottom_row_links(ax, top, bottom)
    protocol_title = "Evaluation protocol: disjoint sets of episode seeds"
    draw_section_title(ax, PROTOCOL_ROW[0] + PROTOCOL_ROW[1] + 3.2, protocol_title)
    draw_protocol(ax, protocol)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT)
    plt.close(fig)
    print(f"wrote {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
