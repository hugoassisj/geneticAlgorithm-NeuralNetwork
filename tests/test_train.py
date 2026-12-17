import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from ga_nn.ga import GAConfig
from ga_nn.simulate import Evaluator
from ga_nn.tasks import TASKS, TEST_SEEDS_START, TRAINING_SEEDS_END, VALIDATION_SEEDS_START, evaluation_seeds
from ga_nn.train import TrainConfig, TrainingRun, checkpoint_generations, recipe_for, train

SMALL = {
    "task": TASKS["balance"].with_options(max_steps=100),
    "hidden": (4,),
    "ga": GAConfig(population_size=10),
    "generations": 4,
    "episodes": 2,
    "validation_episodes": 10,
    "checkpoints": 2,
}


def test_seed_ranges_are_disjoint():
    assert TRAINING_SEEDS_END <= VALIDATION_SEEDS_START
    assert max(evaluation_seeds("validation", 10_000)) < TEST_SEEDS_START
    assert min(evaluation_seeds("test", 5)) == TEST_SEEDS_START


def test_training_is_reproducible():
    a = train(TrainConfig(**SMALL, seed=3), log=None)
    b = train(TrainConfig(**SMALL, seed=3), log=None)
    np.testing.assert_array_equal(a.genome, b.genome)
    assert a.validation_score == b.validation_score


def test_returned_genome_is_the_best_validated_one_and_every_episode_is_counted():
    run = TrainingRun(TrainConfig(**SMALL, seed=0), log=None)
    result = run.run()
    assert result.generations == 4
    assert result.validation_score == max(run.validation.scores.values())
    score = Evaluator(SMALL["task"], result.network)(result.genome, evaluation_seeds("validation", 10))[0]
    assert score == result.validation_score
    validated = len(run.validation.scores)
    assert 1 <= validated <= 2 * 5
    assert result.episodes_simulated == 4 * 10 * 2 + validated * 10


def test_checkpoints_are_evenly_spaced_and_include_the_last_generation():
    assert sorted(checkpoint_generations(25, 5)) == [4, 9, 14, 19, 24]
    assert sorted(checkpoint_generations(10, 3)) == [3, 6, 9]
    assert sorted(checkpoint_generations(3, 50)) == [0, 1, 2]
    assert len(checkpoint_generations(2400, 50)) == len(checkpoint_generations(75, 50)) == 50


def test_full_budget_by_default_and_the_first_solving_checkpoint_is_recorded():
    config = TrainConfig(task=TASKS["balance"], hidden=(8,), ga=GAConfig(population_size=50), generations=30,
                         episodes=5, checkpoints=3, seed=0)
    full = train(config, log=None)
    assert full.generations == 30
    assert full.validation_score >= config.task.solved_score
    assert full.generations_to_solve in (10, 20, 30)
    stopped = train(dataclasses.replace(config, stop_when_solved=True), log=None)
    assert stopped.generations == full.generations_to_solve
    assert stopped.episodes_to_solve == full.episodes_to_solve <= full.episodes_simulated


def test_random_search_runs_through_the_same_pipeline():
    result = train(TrainConfig(**SMALL, seed=0, method="random-search"), log=None)
    assert result.genome.shape == (result.network.num_params,)


def test_invalid_settings_are_rejected():
    with pytest.raises(ValueError):
        TrainConfig(task=TASKS["balance"], method="gradient-descent")
    with pytest.raises(ValueError):
        TrainConfig(task=TASKS["balance"], checkpoints=0)


def test_episode_budget():
    assert TrainConfig(**SMALL).episode_budget == 4 * 10 * 2


@pytest.mark.parametrize("record", sorted((Path(__file__).parents[1] / "results" / "tuning").glob("*/*.json")),
                         ids=lambda path: f"{path.parent.name}/{path.stem}")
def test_every_recipe_is_the_configuration_its_tuning_study_selected(record):
    report = json.loads(record.read_text())
    selected = report["configs"][report["selected"]]
    variant = record.stem if record.stem == "random-search" else record.stem.replace("-", ":", 1)
    recipe = recipe_for(record.parent.name, variant)
    assert (list(recipe.hidden), recipe.generations, recipe.episodes, recipe.ga.population_size) == \
        (selected["hidden"], selected["generations"], selected["episodes"], selected["ga"]["population_size"])
    if variant != "random-search":
        assert (recipe.ga.tournament_size, recipe.ga.mutation_rate, recipe.ga.mutation_sigma) == \
            (selected["ga"]["tournament_size"], selected["ga"]["mutation_rate"], selected["ga"]["mutation_sigma"])
