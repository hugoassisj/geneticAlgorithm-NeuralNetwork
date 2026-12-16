from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .network import MLP
from .tasks import Task


@dataclass(frozen=True)
class Controller:
    task: Task
    network: MLP
    genome: np.ndarray


def save_controller(path: Path, controller: Controller) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        genome=controller.genome,
        layer_sizes=np.array(controller.network.layer_sizes),
        activation=np.array(controller.network.hidden_activation),
        task=np.array(controller.task.to_json()),
    )


def load_controller(path: Path) -> Controller:
    with np.load(path, allow_pickle=False) as data:
        network = MLP(data["layer_sizes"].tolist(), str(data["activation"]))
        task = Task.from_json(str(data["task"]))
        genome = data["genome"].copy()
    if genome.shape != (network.num_params,):
        raise ValueError(f"{path}: genome does not match the network shape")
    return Controller(task, network, genome)
