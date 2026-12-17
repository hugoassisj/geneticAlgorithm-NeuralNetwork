from itertools import pairwise

import numpy as np
import pytest

from ga_nn.ga import (
    GAConfig,
    GeneticAlgorithm,
    gaussian_mutation,
    next_generation,
    tournament_select,
    uniform_crossover,
)


def test_tournament_can_pick_every_index_including_the_first():
    rng = np.random.default_rng(0)
    fitness = np.arange(5, dtype=float)
    picked = {tournament_select(fitness, 1, rng) for _ in range(500)}
    assert picked == set(range(5))


def test_full_tournament_returns_the_best():
    rng = np.random.default_rng(0)
    fitness = np.array([3.0, 9.0, 1.0, 4.0])
    assert all(tournament_select(fitness, 4, rng) == 1 for _ in range(20))


def test_uniform_crossover_children_are_complementary():
    rng = np.random.default_rng(0)
    a, b = np.zeros(100), np.ones(100)
    c1, c2 = uniform_crossover(a, b, rng)
    np.testing.assert_array_equal(c1 + c2, np.ones(100))
    assert 0 < c1.sum() < 100
    assert a.sum() == 0 and b.sum() == 100


def test_gaussian_mutation_creates_new_values_and_leaves_the_parent_untouched():
    rng = np.random.default_rng(0)
    genome = np.zeros(1000)
    mutated = gaussian_mutation(genome, rate=0.1, sigma=1.0, rng=rng)
    assert np.all(genome == 0)
    changed = np.count_nonzero(mutated)
    assert 50 < changed < 150


def test_mutation_rate_bounds():
    rng = np.random.default_rng(0)
    genome = np.zeros(50)
    np.testing.assert_array_equal(gaussian_mutation(genome, 0.0, 1.0, rng), genome)
    assert np.count_nonzero(gaussian_mutation(genome, 1.0, 1.0, rng)) == 50


@pytest.mark.parametrize("size", [5, 6])
def test_next_generation_keeps_size_and_elites_without_aliasing(size):
    rng = np.random.default_rng(0)
    population = rng.normal(size=(size, 3))
    fitness = np.arange(size, dtype=float)
    config = GAConfig(population_size=size, elite_count=2, tournament_size=2)
    new = next_generation(population, fitness, config, rng)
    assert new.shape == population.shape
    np.testing.assert_array_equal(new[0], population[size - 1])
    np.testing.assert_array_equal(new[1], population[size - 2])
    assert not np.shares_memory(new, population)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"population_size": 1},
        {"elite_count": 50},
        {"tournament_size": 0},
        {"tournament_size": 51},
        {"crossover_rate": 1.5},
        {"mutation_rate": -0.1},
        {"mutation_sigma": -1.0},
        {"crossover": "group"},
    ],
)
def test_invalid_config_is_rejected(kwargs):
    with pytest.raises(ValueError):
        GAConfig(**kwargs)


def test_ga_maximizes_a_simple_function_and_elitism_never_loses_the_best():
    target = np.linspace(-1, 1, 10)

    def evaluate(population, generation):
        return -np.sum((population - target) ** 2, axis=1)

    rng = np.random.default_rng(42)
    ga = GeneticAlgorithm(GAConfig(population_size=40, crossover="gene"), lambda r: r.normal(size=10), rng)
    result = ga.run(evaluate, generations=200)
    assert result.best_fitness > -0.05
    assert len(result.history) == 200
    best = [s.best for s in result.history]
    assert all(b2 >= b1 for b1, b2 in pairwise(best))


def test_after_generation_sees_the_ranked_population_and_can_end_the_run():
    ga = GeneticAlgorithm(GAConfig(population_size=4, crossover="gene"), lambda r: r.normal(size=2),
                          np.random.default_rng(0))
    seen = []

    def after_generation(stats, ranked):
        seen.append(-np.abs(ranked).sum(axis=1))
        return stats.generation == 3

    result = ga.run(lambda pop, gen: -np.abs(pop).sum(axis=1), 100, after_generation)
    assert len(result.history) == 4
    assert all(np.all(np.diff(fitness) <= 0) for fitness in seen)


def test_runs_are_reproducible_with_a_seed():
    def run():
        ga = GeneticAlgorithm(GAConfig(population_size=10), lambda r: r.normal(size=4), np.random.default_rng(7),
                              np.array([0, 0, 1, 1]))
        return ga.run(lambda pop, gen: -np.abs(pop).sum(axis=1), 20).best_genome

    np.testing.assert_array_equal(run(), run())


def test_tournament_win_probability_of_rank_r_is_comb_r_minus_1_k_minus_1_over_comb_n_k():
    from math import comb

    n, k, draws = 6, 3, 60_000
    rng = np.random.default_rng(0)
    fitness = rng.permutation(n).astype(float)
    ranks = np.argsort(np.argsort(fitness)) + 1
    counts = np.bincount([tournament_select(fitness, k, rng) for _ in range(draws)], minlength=n)
    for i in range(n):
        p = comb(ranks[i] - 1, k - 1) / comb(n, k)
        tolerance = 4 * np.sqrt(p * (1 - p) / draws) + 1e-9
        assert abs(counts[i] / draws - p) <= tolerance


def test_crossover_only_rearranges_parental_genes_per_locus():
    rng = np.random.default_rng(3)
    a, b = rng.normal(size=50), rng.normal(size=50)
    c1, c2 = uniform_crossover(a, b, rng)
    for i in range(50):
        assert sorted([c1[i], c2[i]]) == sorted([a[i], b[i]])


def test_neuron_crossover_keeps_each_neuron_together():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(10), 5)
    a, b = np.zeros(50), np.ones(50)
    for _ in range(20):
        c1, _ = uniform_crossover(a, b, rng, groups)
        per_group = c1.reshape(10, 5)
        assert np.all((per_group == 0).all(axis=1) | (per_group == 1).all(axis=1))


def test_gaussian_mutation_statistics():
    rng = np.random.default_rng(0)
    genome = np.zeros(200_000)
    delta = gaussian_mutation(genome, rate=0.2, sigma=0.5, rng=rng)
    mutated = delta[delta != 0]
    assert abs(len(mutated) / len(genome) - 0.2) < 0.005
    assert abs(mutated.std() - 0.5) < 0.01
    assert abs(mutated.mean()) < 0.01


def test_elites_are_not_mutated_but_children_are():
    rng = np.random.default_rng(0)
    population = np.zeros((10, 20))
    fitness = np.arange(10.0)
    config = GAConfig(population_size=10, elite_count=3, mutation_rate=1.0, crossover_rate=0.0)
    new = next_generation(population, fitness, config, rng)
    assert np.all(new[:3] == 0)
    assert np.all(new[3:] != 0)


def test_neuron_crossover_needs_one_neuron_id_per_gene():
    with pytest.raises(ValueError):
        GeneticAlgorithm(GAConfig(population_size=4, crossover="neuron"), lambda r: r.normal(size=3))
    with pytest.raises(ValueError):
        GeneticAlgorithm(GAConfig(population_size=4), lambda r: r.normal(size=3), neuron_groups=np.zeros(2, int))


def test_mutation_only_children_are_mutated_copies_of_one_parent():
    rng = np.random.default_rng(0)
    population = np.repeat(np.arange(6.0)[:, None], 8, axis=1)
    config = GAConfig(population_size=6, elite_count=0, crossover="none", crossover_rate=1.0, mutation_rate=0.0)
    new = next_generation(population, np.arange(6.0), config, rng)
    assert all(len(set(child)) == 1 for child in new)


def test_headless_crossover_mixes_whole_neurons_of_one_parent_with_a_random_genome():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(10), 5)
    population = np.repeat(np.arange(1.0, 7.0)[:, None], 50, axis=1)
    config = GAConfig(population_size=6, elite_count=0, crossover="headless", crossover_rate=1.0, mutation_rate=0.0)
    new = next_generation(population, np.arange(6.0), config, rng, groups, lambda r: -r.random(50))
    for child in new:
        per_group = child.reshape(10, 5)
        from_parent = (per_group > 0).all(axis=1)
        assert np.all(from_parent | (per_group < 0).all(axis=1))
        assert len(set(child[child > 0])) == 1
        assert 0 < from_parent.sum() < 10


def test_random_search_keeps_elites_and_draws_fresh_genomes():
    from ga_nn.ga import RandomSearch

    rng = np.random.default_rng(0)
    search = RandomSearch(GAConfig(population_size=6, elite_count=2, crossover="none"), lambda r: r.normal(size=3),
                          rng)
    old = search.population.copy()
    fitness = np.arange(6.0)
    new = search.breed(fitness)
    np.testing.assert_array_equal(new[:2], old[[5, 4]])
    assert not any(np.array_equal(row, old_row) for row in new[2:] for old_row in old)


def test_final_population_is_sorted_best_first():
    ga = GeneticAlgorithm(GAConfig(population_size=8, crossover="gene"), lambda r: r.normal(size=2),
                          np.random.default_rng(0))
    result = ga.run(lambda pop, gen: -np.abs(pop).sum(axis=1), 5)
    assert np.all(np.diff(result.final_fitness) <= 0)
    np.testing.assert_array_equal(result.final_population[0], result.best_genome)


def test_elites_keep_their_place_on_ties():
    from ga_nn.ga import rank_order

    np.testing.assert_array_equal(rank_order(np.array([5.0, 7.0, 7.0, 5.0])), [1, 2, 0, 3])


def test_non_finite_fitness_is_an_error():
    ga = GeneticAlgorithm(GAConfig(population_size=4, crossover="gene"), lambda r: r.normal(size=2),
                          np.random.default_rng(0))
    with pytest.raises(ValueError, match="non-finite"):
        ga.run(lambda pop, gen: np.array([1.0, np.nan, 0.0, 2.0]), 3)
