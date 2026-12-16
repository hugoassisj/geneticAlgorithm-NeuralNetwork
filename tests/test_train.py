import numpy as np
import pytest

from ga_nn import benchmark, mujoco_replay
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
    if mujoco_replay.is_available():
        assert all(r.mujoco_score is not None for r in records)
    summaries = benchmark.summarize(records)
    assert [s.variant for s in summaries] == ["ga:neuron", "random-search"]
    table = benchmark.format_table(summaries)
    assert "ga:neuron" in table and "Gymnasium" in table
    benchmark.save_records(tmp_path / "r.json", records, variants)
    assert (tmp_path / "r.json").read_text().count('"seed"') == 4
    assert benchmark.load_records(tmp_path / "r.json") == records
    assert "ga:neuron vs random-search" in benchmark.report(records)


def record(variant: str, seed: int, score: float, solved: bool) -> benchmark.RunRecord:
    return benchmark.RunRecord(variant=variant, task="balance", seed=seed, generations=1, episodes_simulated=1,
                               seconds=0.0, validation_score=score, test_score=score, solved_score=475.0,
                               solved=solved)


def test_sign_flip_test_known_values():
    assert benchmark.sign_flip_p_value([1.0, 2.0, 3.0, 4.0, 5.0]) == pytest.approx(2 / 32)
    assert benchmark.sign_flip_p_value([1.0, -1.0, 2.0, -2.0]) == 1.0
    assert benchmark.sign_flip_p_value([0.0, 0.0]) == 1.0
    assert benchmark.sign_flip_p_value(np.ones(30)) == pytest.approx(0.0, abs=1e-4)


def test_sign_flip_power_is_alpha_without_effect_and_grows_with_it():
    assert benchmark.sign_flip_power(0.0, 20) == pytest.approx(0.05, abs=0.015)
    assert benchmark.sign_flip_power(0.5, 30) < benchmark.sign_flip_power(0.8, 30)
    assert benchmark.sign_flip_power(2.0, 10) > 0.99


def test_detectable_effect_matches_the_normal_approximation():
    assert benchmark.detectable_effect(30) == pytest.approx((1.96 + 0.84) / 30**0.5, abs=0.06)


def test_mcnemar_test_known_values():
    assert benchmark.exact_mcnemar_p_value(7, 0) == pytest.approx(2 / 128)
    assert benchmark.exact_mcnemar_p_value(0, 0) == 1.0
    assert benchmark.exact_mcnemar_p_value(3, 3) == 1.0
    assert benchmark.exact_mcnemar_p_value(4, 1) == pytest.approx(2 * 6 / 32)


def test_interquartile_mean_discards_the_outer_quarters():
    assert benchmark.interquartile_mean([100.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, -100.0]) == pytest.approx(3.5)
    assert benchmark.interquartile_mean([1.0, 2.0, 3.0]) == pytest.approx(2.0)
    batch = np.array([[1.0, 2.0, 3.0, 4.0], [4.0, 4.0, 4.0, 40.0]])
    assert benchmark.interquartile_mean(batch, axis=1) == pytest.approx([2.5, 4.0])


def test_holm_adjustment_known_values():
    assert benchmark.holm_adjusted([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert benchmark.holm_adjusted([0.5, 0.6]) == pytest.approx([1.0, 1.0])
    assert benchmark.holm_adjusted([]) == []


def test_vargha_delaney_a12_known_values():
    assert benchmark.vargha_delaney_a12([3, 4], [1, 2]) == 1.0
    assert benchmark.vargha_delaney_a12([1, 2], [3, 4]) == 0.0
    assert benchmark.vargha_delaney_a12([1, 2], [1, 2]) == 0.5
    assert benchmark.vargha_delaney_a12([2], [1, 2, 3]) == pytest.approx(0.5)


def test_bootstrap_mean_interval_contains_the_mean():
    values = np.random.default_rng(1).normal(5.0, 1.0, size=30)
    low, high = benchmark.bootstrap_mean_interval(values)
    assert low < values.mean() < high
    assert high - low < 1.5


def test_paired_comparisons_match_runs_by_seed():
    records = [record("a", 2, 10.0, True), record("a", 1, 7.0, True), record("a", 3, 0.0, False),
               record("b", 1, 5.0, False), record("b", 2, 4.0, False)]
    [comparison] = benchmark.paired_comparisons(records)
    assert (comparison.first, comparison.second, comparison.pairs) == ("a", "b", 2)
    assert comparison.mean_difference == pytest.approx(4.0)
    assert (comparison.only_first_solved, comparison.only_second_solved) == (2, 0)
