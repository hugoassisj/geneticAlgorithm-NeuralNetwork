import numpy as np
import pytest

from ga_nn import benchmark, mujoco_check
from ga_nn.ga import GAConfig
from ga_nn.tasks import TASKS
from ga_nn.train import (
    TEST_SEED_START,
    TRAINING_SEED_LIMIT,
    VALIDATION_SEED_START,
    TrainConfig,
    evaluation_seeds,
    train,
)

SMALL = {
    "task": TASKS["balance"].with_options(max_steps=100),
    "hidden": (4,),
    "ga": GAConfig(population_size=10),
    "generations": 4,
    "episodes": 2,
    "validation_episodes": 10,
}


def test_seed_ranges_are_disjoint():
    assert TRAINING_SEED_LIMIT <= VALIDATION_SEED_START
    assert max(evaluation_seeds("validation", 10_000)) < TEST_SEED_START
    assert min(evaluation_seeds("test", 5)) == TEST_SEED_START


def test_training_is_reproducible():
    a = train(TrainConfig(**SMALL, seed=3), log=None)
    b = train(TrainConfig(**SMALL, seed=3), log=None)
    np.testing.assert_array_equal(a.genome, b.genome)
    assert a.validation_score == b.validation_score


def test_champion_is_the_best_validated_genome_and_budget_is_counted():
    result = train(TrainConfig(**SMALL, seed=0, early_stop=False), log=None)
    assert result.generations == 4
    from ga_nn.simulate import Evaluator

    score = Evaluator(SMALL["task"], result.network)(result.genome, evaluation_seeds("validation", 10))[0]
    assert score == result.validation_score
    training_episodes = 4 * 10 * 2
    one_validation = 10
    assert training_episodes + one_validation <= result.episodes_simulated <= training_episodes + 5 * one_validation


def test_early_stop_on_validation():
    config = TrainConfig(task=TASKS["balance"], hidden=(8,), ga=GAConfig(population_size=50),
                         generations=50, episodes=5, seed=0)
    result = train(config, log=None)
    assert result.validation_score >= config.task.solved_score
    assert result.generations < 50


def test_random_search_runs_through_the_same_pipeline():
    result = train(TrainConfig(**SMALL, seed=0, method="random-search"), log=None)
    assert result.genome.shape == (result.network.num_params,)


def test_invalid_method():
    with pytest.raises(ValueError):
        TrainConfig(task=TASKS["balance"], method="gradient-descent")


def test_wilson_interval_known_values():
    low, high = benchmark.wilson_interval(0, 10)
    assert low == 0 and high == pytest.approx(0.2775, abs=1e-3)
    low, high = benchmark.wilson_interval(10, 10)
    assert low == pytest.approx(0.7225, abs=1e-3) and high == 1
    low, high = benchmark.wilson_interval(5, 10)
    assert low == pytest.approx(0.2366, abs=1e-3) and high == pytest.approx(0.7634, abs=1e-3)


def test_bootstrap_interval_contains_the_median():
    values = np.random.default_rng(0).normal(size=40)
    low, high = benchmark.bootstrap_median_interval(values)
    assert low <= np.median(values) <= high


def test_benchmark_end_to_end(tmp_path):
    variants = {"ga:neuron": TrainConfig(**SMALL), "random-search": TrainConfig(**SMALL, method="random-search")}
    records = benchmark.run_benchmark(variants, runs=2, test_episodes=5, workers=1, progress=None,
                                      models_dir=tmp_path / "models")
    assert len(records) == 4
    assert len(list((tmp_path / "models").glob("*.npz"))) == 4
    assert all(len(r.best_history) == r.generations for r in records)
    assert {r.seed for r in records} == {0, 1}
    assert all(r.gymnasium_score is not None for r in records)
    if mujoco_check.is_available():
        assert all(r.mujoco_score is not None for r in records)
    summaries = benchmark.summarize(records)
    assert [s.variant for s in summaries] == ["ga:neuron", "random-search"]
    table = benchmark.format_table(summaries)
    assert "ga:neuron" in table and "Gymnasium" in table
    benchmark.save_records(tmp_path / "r.json", records, variants)
    assert (tmp_path / "r.json").read_text().count('"seed"') == 4
