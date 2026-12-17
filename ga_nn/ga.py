import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

GenomeFactory = Callable[[np.random.Generator], np.ndarray]
FitnessFunction = Callable[[np.ndarray, int], np.ndarray]
CROSSOVERS = ("neuron", "gene", "none", "headless")


@dataclass(frozen=True)
class GAConfig:
    population_size: int = 50
    elite_count: int = 2
    tournament_size: int = 3
    crossover_rate: float = 0.7
    mutation_rate: float = 0.1
    mutation_sigma: float = 0.2
    crossover: str = "neuron"

    def __post_init__(self) -> None:
        if self.population_size < 2:
            raise ValueError("population_size must be at least 2")
        if not 0 <= self.elite_count < self.population_size:
            raise ValueError("elite_count must be in [0, population_size)")
        if not 1 <= self.tournament_size <= self.population_size:
            raise ValueError("tournament_size must be in [1, population_size]")
        if not 0.0 <= self.crossover_rate <= 1.0:
            raise ValueError("crossover_rate must be in [0, 1]")
        if not 0.0 <= self.mutation_rate <= 1.0:
            raise ValueError("mutation_rate must be in [0, 1]")
        if self.mutation_sigma < 0:
            raise ValueError("mutation_sigma must be non-negative")
        if self.crossover not in CROSSOVERS:
            raise ValueError(f"crossover must be one of {', '.join(CROSSOVERS)}")


@dataclass(frozen=True)
class GenerationStats:
    generation: int
    best: float
    mean: float
    worst: float
    seconds: float


@dataclass(frozen=True)
class GAResult:
    history: list[GenerationStats]
    final_population: np.ndarray
    final_fitness: np.ndarray

    @property
    def best_genome(self) -> np.ndarray:
        return self.final_population[0]

    @property
    def best_fitness(self) -> float:
        return float(self.final_fitness[0])


def rank_order(fitness: np.ndarray) -> np.ndarray:
    return np.argsort(-np.asarray(fitness), kind="stable")


def tournament_select(fitness: np.ndarray, size: int, rng: np.random.Generator) -> int:
    contenders = rng.choice(len(fitness), size=size, replace=False)
    return int(contenders[np.argmax(fitness[contenders])])


def uniform_crossover(
    a: np.ndarray, b: np.ndarray, rng: np.random.Generator, neuron_groups: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    if neuron_groups is None:
        coin_flips = rng.random(a.shape)
    else:
        coin_flips = rng.random(int(neuron_groups.max()) + 1)[neuron_groups]
    take_from_a = coin_flips < 0.5
    return np.where(take_from_a, a, b), np.where(take_from_a, b, a)


def gaussian_mutation(genome: np.ndarray, rate: float, sigma: float, rng: np.random.Generator) -> np.ndarray:
    mutated = rng.random(genome.shape) < rate
    return genome + mutated * rng.normal(0.0, sigma, size=genome.shape)


def next_generation(
    population: np.ndarray,
    fitness: np.ndarray,
    config: GAConfig,
    rng: np.random.Generator,
    neuron_groups: np.ndarray | None = None,
    new_genome: GenomeFactory | None = None,
) -> np.ndarray:
    groups = neuron_groups if config.crossover in ("neuron", "headless") else None
    size = len(population)
    offspring = [population[i].copy() for i in rank_order(fitness)[:config.elite_count]]
    while len(offspring) < size:
        mother = population[tournament_select(fitness, config.tournament_size, rng)]
        father = population[tournament_select(fitness, config.tournament_size, rng)]
        if config.crossover != "none" and rng.random() < config.crossover_rate:
            if config.crossover == "headless":
                children = tuple(uniform_crossover(parent, new_genome(rng), rng, groups)[0]
                                 for parent in (mother, father))
            else:
                children = uniform_crossover(mother, father, rng, groups)
        else:
            children = (mother.copy(), father.copy())
        for child in children[:size - len(offspring)]:
            offspring.append(gaussian_mutation(child, config.mutation_rate, config.mutation_sigma, rng))
    return np.stack(offspring)


class GeneticAlgorithm:
    def __init__(
        self,
        config: GAConfig,
        new_genome: GenomeFactory,
        rng: np.random.Generator | None = None,
        neuron_groups: np.ndarray | None = None,
    ):
        self.config = config
        self.new_genome = new_genome
        self.rng = rng if rng is not None else np.random.default_rng()
        self.population = self.random_genomes(config.population_size)
        self.neuron_groups = self._checked_groups(neuron_groups)

    def _checked_groups(self, neuron_groups: np.ndarray | None) -> np.ndarray | None:
        if neuron_groups is None:
            if self.config.crossover in ("neuron", "headless"):
                raise ValueError(f"crossover={self.config.crossover!r} needs neuron_groups")
            return None
        neuron_groups = np.asarray(neuron_groups, dtype=np.int64)
        if neuron_groups.shape != self.population.shape[1:] or neuron_groups.min() < 0:
            raise ValueError("neuron_groups needs one non-negative id per gene")
        return neuron_groups

    def random_genomes(self, count: int) -> np.ndarray:
        return np.stack([self.new_genome(self.rng) for _ in range(count)])

    def breed(self, fitness: np.ndarray) -> np.ndarray:
        return next_generation(self.population, fitness, self.config, self.rng, self.neuron_groups, self.new_genome)

    def run(
        self,
        fitness_of: FitnessFunction,
        generations: int,
        after_generation: Callable[[GenerationStats, np.ndarray], bool] | None = None,
    ) -> GAResult:
        if generations < 1:
            raise ValueError("generations must be at least 1")
        history = []
        fitness = np.empty(0)
        for generation in range(generations):
            started = time.perf_counter()
            if generation > 0:
                self.population = self.breed(fitness)
            fitness = self._evaluate(fitness_of, generation)
            order = rank_order(fitness)
            self.population, fitness = self.population[order], fitness[order]
            stats = GenerationStats(
                generation=generation,
                best=float(fitness[0]),
                mean=float(fitness.mean()),
                worst=float(fitness[-1]),
                seconds=time.perf_counter() - started,
            )
            history.append(stats)
            if after_generation is not None and after_generation(stats, self.population.copy()):
                break
        return GAResult(history, self.population.copy(), fitness.copy())

    def _evaluate(self, fitness_of: FitnessFunction, generation: int) -> np.ndarray:
        fitness = np.asarray(fitness_of(self.population, generation), dtype=np.float64)
        if fitness.shape != (len(self.population),):
            raise ValueError("the fitness function must return one value per individual")
        if not np.all(np.isfinite(fitness)):
            raise ValueError("the fitness function returned a non-finite value")
        return fitness


class RandomSearch(GeneticAlgorithm):
    def breed(self, fitness: np.ndarray) -> np.ndarray:
        elites = self.population[rank_order(fitness)[:self.config.elite_count]]
        return np.concatenate([elites, self.random_genomes(self.config.population_size - len(elites))])
