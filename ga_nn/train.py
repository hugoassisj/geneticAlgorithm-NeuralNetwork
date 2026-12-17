import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from .ga import GAConfig, GenerationStats, GeneticAlgorithm, RandomSearch
from .network import MLP
from .simulate import Evaluator
from .tasks import Task, evaluation_seeds, training_seeds

METHODS = {"ga": GeneticAlgorithm, "random-search": RandomSearch}

Log = Callable[[str], None]


@dataclass(frozen=True)
class Recipe:
    hidden: Sequence[int]
    generations: int
    episodes: int
    ga: GAConfig

    @property
    def episode_budget(self) -> int:
        return self.generations * self.ga.population_size * self.episodes

    def resized(self, population_size: int, episodes: int) -> "Recipe":
        return replace(self, generations=self.episode_budget // (population_size * episodes), episodes=episodes,
                       ga=replace(self.ga, population_size=population_size))


RECIPES = {
    "balance": Recipe(hidden=(8,), generations=100, episodes=5, ga=GAConfig(population_size=50)),
    "setpoint": Recipe(hidden=(16,), generations=2400, episodes=2,
                       ga=GAConfig(population_size=50, tournament_size=8, mutation_rate=0.075, mutation_sigma=0.597)),
    "swingup": Recipe(hidden=(32,), generations=750, episodes=4,
                      ga=GAConfig(population_size=200, tournament_size=8, mutation_rate=0.082, mutation_sigma=0.662)),
    "swingup-setpoint": Recipe(hidden=(16,), generations=8000, episodes=2,
                               ga=GAConfig(population_size=50, tournament_size=8, mutation_rate=0.075,
                                           mutation_sigma=0.597)),
}
VARIANT_RECIPES = {
    "ga:none": {
        "swingup-setpoint": Recipe(hidden=(32,), generations=1000, episodes=4,
                                   ga=GAConfig(population_size=200, tournament_size=8, mutation_rate=0.082,
                                               mutation_sigma=0.662)),
    },
    "random-search": {
        "setpoint": RECIPES["setpoint"].resized(population_size=100, episodes=2),
        "swingup": RECIPES["swingup"].resized(population_size=200, episodes=2),
    },
}


def recipe_for(task: str, variant: str) -> Recipe:
    return VARIANT_RECIPES.get(variant, {}).get(task, RECIPES[task])


@dataclass(frozen=True)
class TrainConfig:
    task: Task
    hidden: Sequence[int] = (8,)
    activation: str = "tanh"
    ga: GAConfig = field(default_factory=GAConfig)
    generations: int = 100
    episodes: int = 5
    validation_episodes: int = 100
    checkpoints: int = 50
    finalists: int = 5
    method: str = "ga"
    stop_when_solved: bool = False
    seed: int | None = None

    def __post_init__(self) -> None:
        if self.method not in METHODS:
            raise ValueError(f"unknown method {self.method!r}; choose from {sorted(METHODS)}")
        counts = (self.generations, self.episodes, self.validation_episodes, self.checkpoints, self.finalists)
        if min(counts) < 1:
            raise ValueError("generations, episodes, validation_episodes, checkpoints and finalists must be positive")

    @property
    def episode_budget(self) -> int:
        return self.generations * self.ga.population_size * self.episodes


@dataclass(frozen=True)
class TrainResult:
    network: MLP
    genome: np.ndarray
    validation_score: float
    history: list[GenerationStats]
    episodes_simulated: int
    seconds: float
    generations_to_solve: int | None = None
    episodes_to_solve: int | None = None

    @property
    def generations(self) -> int:
        return len(self.history)


class ValidationBoard:
    def __init__(self, evaluator: Evaluator, seeds: list[int]):
        self.evaluator = evaluator
        self.seeds = seeds
        self.scores: dict[bytes, float] = {}
        self.best_genome: np.ndarray | None = None
        self.best_score = -np.inf

    @property
    def episodes_simulated(self) -> int:
        return len(self.scores) * len(self.seeds)

    def score(self, genomes: np.ndarray) -> float:
        for genome in genomes:
            key = genome.tobytes()
            if key in self.scores:
                continue
            self.scores[key] = float(self.evaluator(genome, self.seeds)[0])
            if self.scores[key] > self.best_score:
                self.best_genome, self.best_score = genome.copy(), self.scores[key]
        return self.best_score


def checkpoint_generations(generations: int, checkpoints: int) -> frozenset[int]:
    count = min(generations, checkpoints)
    return frozenset(math.ceil((k + 1) * generations / count) - 1 for k in range(count))


class TrainingRun:
    def __init__(self, config: TrainConfig, log: Log | None):
        self.config = config
        self.log = log or (lambda message: None)
        self.rng = np.random.default_rng(config.seed)
        task = config.task
        self.network = MLP([task.observation_size, *config.hidden, 1], config.activation)
        self.evaluator = Evaluator(task, self.network)
        self.optimizer = METHODS[config.method](config.ga, self.network.init_genome, self.rng,
                                                self.network.neuron_groups())
        self.validation = ValidationBoard(self.evaluator, evaluation_seeds("validation", config.validation_episodes))
        self.checkpoints = checkpoint_generations(config.generations, config.checkpoints)
        self.training_episodes = 0
        self.generations_to_solve: int | None = None
        self.episodes_to_solve: int | None = None

    @property
    def episodes_simulated(self) -> int:
        return self.training_episodes + self.validation.episodes_simulated

    def fitness(self, population: np.ndarray, generation: int) -> np.ndarray:
        seeds = training_seeds(self.rng, self.config.episodes)
        self.training_episodes += len(population) * len(seeds)
        return self.evaluator(population, seeds)

    def after_generation(self, stats: GenerationStats, ranked_population: np.ndarray) -> bool:
        self.log(f"gen {stats.generation:4d} | best {stats.best:7.1f} | mean {stats.mean:7.1f} | "
                 f"worst {stats.worst:7.1f} | {stats.seconds:5.2f}s")
        if stats.generation not in self.checkpoints:
            return False
        best = self.validation.score(ranked_population[:self.config.finalists])
        self.log(f"           best validation score so far ({len(self.validation.seeds)} held-out episodes): "
                 f"{best:.1f}")
        solved = best >= self.config.task.solved_score
        if solved and self.generations_to_solve is None:
            self.generations_to_solve = stats.generation + 1
            self.episodes_to_solve = self.episodes_simulated
        return solved and self.config.stop_when_solved

    def run(self) -> TrainResult:
        started = time.perf_counter()
        config = self.config
        self.log(f"Task {config.task.name}: network {self.network.layer_sizes} "
                 f"({self.network.num_params} parameters), {config.method}, {config.ga}")
        result = self.optimizer.run(self.fitness, config.generations, self.after_generation)
        self.validation.score(result.final_population[:config.finalists])
        return TrainResult(
            network=self.network,
            genome=self.validation.best_genome,
            validation_score=self.validation.best_score,
            history=result.history,
            episodes_simulated=self.episodes_simulated,
            seconds=time.perf_counter() - started,
            generations_to_solve=self.generations_to_solve,
            episodes_to_solve=self.episodes_to_solve,
        )


def train(config: TrainConfig, log: Log | None = print) -> TrainResult:
    return TrainingRun(config, log).run()
