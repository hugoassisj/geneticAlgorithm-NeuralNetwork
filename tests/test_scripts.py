import importlib.util
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from ga_nn.reference import VALIDATION_TUNED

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
