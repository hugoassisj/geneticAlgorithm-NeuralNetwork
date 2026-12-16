import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from .ga import GAConfig, GenerationStats, GeneticAlgorithm, RandomSearch
from .network import MLP
from .simulate import Evaluator
from .tasks import Task

TRAINING_SEED_LIMIT = 1_000_000_000
VALIDATION_SEED_START = 1_000_000_000
TEST_SEED_START = 3_000_000_000

METHODS = {"ga": GeneticAlgorithm, "random-search": RandomSearch}

Log = Callable[[str], None]


def evaluation_seeds(split: str, count: int) -> list[int]:
    starts = {"validation": VALIDATION_SEED_START, "test": TEST_SEED_START}
    if split not in starts:
        raise ValueError(f"split must be 'validation' or 'test', got {split!r}")
    return list(range(starts[split], starts[split] + count))


@dataclass(frozen=True)
class Recipe:
    hidden: Sequence[int]
    population: int
    generations: int
    episodes: int


RECIPES = {
    "balance": Recipe(hidden=(8,), population=50, generations=100, episodes=5),
    "setpoint": Recipe(hidden=(16,), population=200, generations=300, episodes=4),
    "swingup": Recipe(hidden=(16,), population=200, generations=1000, episodes=3),
    "swingup-setpoint": Recipe(hidden=(24,), population=200, generations=1000, episodes=4),
}


@dataclass(frozen=True)
class TrainConfig:
    task: Task
    hidden: Sequence[int] = (8,)
    activation: str = "tanh"
    ga: GAConfig = field(default_factory=GAConfig)
    generations: int = 100
    episodes: int = 5
    validation_episodes: int = 100
    finalists: int = 5
    method: str = "ga"
    early_stop: bool = True
    seed: int | None = None

    def __post_init__(self) -> None:
        if self.method not in METHODS:
            raise ValueError(f"unknown method {self.method!r}; choose from {sorted(METHODS)}")
        if min(self.generations, self.episodes, self.validation_episodes, self.finalists) < 1:
            raise ValueError("generations, episodes, validation_episodes and finalists must be positive")


@dataclass(frozen=True)
class TrainResult:
    network: MLP
    genome: np.ndarray
    validation_score: float
    history: list[GenerationStats]
    episodes_simulated: int
    seconds: float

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

    def score(self, genome: np.ndarray) -> float:
        key = genome.tobytes()
        if key not in self.scores:
            self.scores[key] = float(self.evaluator(genome, self.seeds)[0])
            if self.scores[key] > self.best_score:
                self.best_genome, self.best_score = genome.copy(), self.scores[key]
        return self.scores[key]


class TrainingRun:
    def __init__(self, config: TrainConfig, log: Log | None):
        self.config = config
        self.log = log or (lambda message: None)
        self.rng = np.random.default_rng(config.seed)
        task = config.task
        self.network = MLP([task.observation_size, *config.hidden, 1], config.activation)
        self.evaluator = Evaluator(task, self.network)
        self.optimiser = METHODS[config.method](config.ga, self.network.init_genome, self.rng,
                                                self.network.neuron_groups())
        self.validation = ValidationBoard(self.evaluator, evaluation_seeds("validation", config.validation_episodes))
        self.training_episodes = 0

    def fitness(self, population: np.ndarray, generation: int) -> np.ndarray:
        seeds = self.rng.integers(0, TRAINING_SEED_LIMIT, size=self.config.episodes)
        self.training_episodes += len(population) * len(seeds)
        return self.evaluator(population, seeds)

    def should_stop(self, stats: GenerationStats, best_genome: np.ndarray) -> bool:
        self.log(f"gen {stats.generation:4d} | best {stats.best:7.1f} | mean {stats.mean:7.1f} | "
                 f"worst {stats.worst:7.1f} | {stats.seconds:5.2f}s")
        solved_score = self.config.task.solved_score
        if not self.config.early_stop or stats.best < solved_score:
            return False
        score = self.validation.score(best_genome)
        self.log(f"           validation over {len(self.validation.seeds)} held-out episodes: {score:.1f}")
        return score >= solved_score

    def run(self) -> TrainResult:
        started = time.perf_counter()
        config = self.config
        self.log(f"Task {config.task.name}: network {self.network.layer_sizes} "
                 f"({self.network.num_params} parameters), {config.method}, {config.ga}")
        result = self.optimiser.run(self.fitness, config.generations, self.should_stop)
        for genome in result.final_population[:config.finalists]:
            self.validation.score(genome)
        return TrainResult(
            network=self.network,
            genome=self.validation.best_genome,
            validation_score=self.validation.best_score,
            history=result.history,
            episodes_simulated=self.training_episodes + self.validation.episodes_simulated,
            seconds=time.perf_counter() - started,
        )


def train(config: TrainConfig, log: Log | None = print) -> TrainResult:
    return TrainingRun(config, log).run()
