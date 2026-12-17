import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from ga_nn.reference import PERTURBATION_TUNED, VALIDATION_TUNED
from ga_nn.tasks import ALL_PERTURBATIONS

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("name", ["evaluate_robustness", "make_figures", "tune", "tune_classical"])
def test_every_script_explains_its_arguments(name):
    completed = subprocess.run([sys.executable, str(SCRIPTS / f"{name}.py"), "--help"], capture_output=True,
                               text=True, cwd=SCRIPTS.parent)
    assert completed.returncode == 0, completed.stderr
    assert "usage:" in completed.stdout


def test_classical_tuning_covers_every_task_by_default(monkeypatch, tmp_path):
    module = load_script("tune_classical")
    tuned = []

    def fake_tuning(task):
        tuned.append(task.name)
        return SimpleNamespace(settings=VALIDATION_TUNED[task.name], candidates=1, validation_score=0.0)

    monkeypatch.setattr(module, "tune_on_validation", fake_tuning)
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "OUTPUT", tmp_path / "classical.json")
    monkeypatch.setattr(sys, "argv", ["tune_classical.py"])
    module.main()
    assert tuned == list(VALIDATION_TUNED)
    assert (tmp_path / "classical.json").exists()


def test_perturbed_classical_tuning_runs_on_perturbed_episodes(monkeypatch, tmp_path):
    module = load_script("tune_classical")
    tuned = []

    def fake_tuning(task):
        tuned.append(task)
        return SimpleNamespace(settings=PERTURBATION_TUNED[task.name], candidates=1, validation_score=0.0)

    monkeypatch.setattr(module, "tune_on_validation", fake_tuning)
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "PERTURBED_OUTPUT", tmp_path / "classical-perturbed.json")
    monkeypatch.setattr(sys, "argv", ["tune_classical.py", "--perturbed", "setpoint"])
    module.main()
    assert [task.name for task in tuned] == ["setpoint"]
    assert all(getattr(tuned[0], name) == value for name, value in ALL_PERTURBATIONS.items())
    assert (tmp_path / "classical-perturbed.json").exists()


def test_an_interrupted_tuning_study_keeps_its_finished_runs(monkeypatch, tmp_path):
    module = load_script("tune")
    monkeypatch.setattr(module, "ROOT", tmp_path)
    journal = tmp_path / "study.partial.jsonl"
    environment_now = {"code_version": "abc"}
    started, done = module.resume(journal, [{"config": 0}], environment_now)
    assert (started, done) == (environment_now, {})
    finished = {"config": 0, "seed": 1000, "validation_score": 1.0, "generations_to_solve": None, "seconds": 1.0}
    with journal.open("a") as file:
        file.write(json.dumps(finished) + "\n" + '{"config": 0, "se')
    started, done = module.resume(journal, [{"config": 0}], {"code_version": "abc"})
    assert done == {(0, 1000): finished}
    later = {**finished, "seed": 1001}
    with journal.open("a") as file:
        file.write(json.dumps(later) + "\n")
    assert module.resume(journal, [{"config": 0}], environment_now)[1] == {(0, 1000): finished, (0, 1001): later}
    assert module.evaluate([], [0], [1000], 1, journal, done) == [finished]
    with pytest.raises(SystemExit, match="delete it to start over"):
        module.resume(journal, [{"config": 1}], environment_now)
    with pytest.raises(SystemExit, match="delete it to start over"):
        module.resume(journal, [{"config": 0}], {"code_version": "def"})
