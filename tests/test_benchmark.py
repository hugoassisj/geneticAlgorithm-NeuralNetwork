import json

import numpy as np
import pytest

from ga_nn import benchmark, mujoco_replay
from ga_nn.ga import GAConfig
from ga_nn.tasks import TASKS
from ga_nn.train import TrainConfig

SMALL = {
    "task": TASKS["balance"].with_options(max_steps=100),
    "hidden": (4,),
    "ga": GAConfig(population_size=10),
    "generations": 4,
    "episodes": 2,
    "validation_episodes": 10,
}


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
    saved = json.loads((tmp_path / "r.json").read_text())
    assert len(saved["runs"]) == 4
    assert saved["variants"]["ga:neuron"]["checkpoints"] == 50
    assert saved["environment"]["numpy"] == np.__version__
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


def test_signed_sums_enumerate_every_sign_pattern():
    differences = np.array([1.0, 2.0, 4.0])
    expected = sorted(a + b + c for a in (1, -1) for b in (2, -2) for c in (4, -4))
    assert sorted(benchmark.all_signed_sums(differences)) == expected


def test_monte_carlo_sign_flip_agrees_with_enumeration_and_is_never_zero():
    differences = np.random.default_rng(2).normal(0.4, 1.0, size=21)
    exact = np.mean(np.abs(benchmark.all_signed_sums(differences)) >= abs(differences.sum()) - 1e-9)
    assert benchmark.sign_flip_p_value(differences) == pytest.approx(exact, abs=0.005)
    assert benchmark.sign_flip_p_value(np.ones(30), resamples=1000) == pytest.approx(1 / 1001)


def test_sign_flip_power_is_alpha_without_effect_and_grows_with_it():
    assert benchmark.sign_flip_power(0.0, 20) == pytest.approx(0.05, abs=0.015)
    assert benchmark.sign_flip_power(0.5, 30) < benchmark.sign_flip_power(0.8, 30)
    assert benchmark.sign_flip_power(2.0, 10) > 0.99


def test_detectable_effect_matches_the_normal_approximation():
    assert benchmark.detectable_effect(30) == pytest.approx((1.96 + 0.84) / 30**0.5, abs=0.06)


def test_no_difference_is_detectable_with_too_few_pairs():
    assert benchmark.detectable_effect(1) == float("inf")
    assert benchmark.detectable_effect(5) == float("inf")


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


def test_records_from_before_time_to_solve_was_measured_report_it_as_not_recorded():
    old = {key: value for key, value in benchmark.record_as_dict(record("ga:neuron", 0, 480.0, True)).items()
           if key not in ("generations_to_solve", "episodes_to_solve")}
    summary, = benchmark.summarize([benchmark.record_from_dict(old)])
    assert summary.solved_on_validation is None
    assert "not recorded" in benchmark.format_table([summary])
    unsolved, = benchmark.summarize([record("ga:neuron", 0, 100.0, False)])
    assert unsolved.solved_on_validation == 0


def test_identical_paired_results_have_no_detectable_difference():
    pairs = [(record("a", seed, 500.0, True), record("b", seed, 500.0, True)) for seed in range(10)]
    comparison = benchmark.compare("a", "b", pairs)
    assert comparison.detectable_difference is None and comparison.score_p_value == 1.0


def test_tiny_p_values_are_shown_as_a_bound():
    assert benchmark.p_value(0.00002) == "<0.001"
    assert benchmark.p_value(0.0391) == "0.039"
