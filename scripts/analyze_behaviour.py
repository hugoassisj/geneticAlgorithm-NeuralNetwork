import json
from pathlib import Path

import numpy as np

from ga_nn import physics
from ga_nn.benchmark import model_filename
from ga_nn.model import load_controller
from ga_nn.reference import VALIDATION_TUNED, reference_controller
from ga_nn.simulate import Trajectory, network_policy, record_policy
from ga_nn.tasks import TASKS, action_force, evaluation_seeds, observe, sensor_noise

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "results" / "main"
OUTPUT = ROOT / "results" / "behaviour.json"
EPISODES_PER_NETWORK = 10
UPRIGHT = np.cos(np.radians(12))
SATURATED_FORCE = 0.95 * physics.FORCE_MAG
NOISE = {"observation_noise": 0.05}


def runs_by_variant(task: str) -> dict[str, list[int]]:
    runs = json.loads((MAIN / f"{task}.json").read_text())["runs"]
    variants: dict[str, list[int]] = {}
    for run in runs:
        variants.setdefault(run["variant"], []).append(run["seed"])
    return variants


def trajectories(task, policy, seeds) -> list[Trajectory]:
    return [record_policy(task, policy, seed) for seed in seeds]


def network_trajectories(task_name: str, variant: str, run_seeds: list[int], task=None) -> list[list[Trajectory]]:
    task = task or TASKS[task_name]
    episode_seeds = evaluation_seeds("test", EPISODES_PER_NETWORK)
    result = []
    for run_seed in run_seeds:
        controller = load_controller(MAIN / "models" / model_filename(task_name, variant, run_seed))
        policy = network_policy(controller.network, controller.genome[None])
        result.append(trajectories(task, policy, episode_seeds))
    return result


def swing_up(episodes: list[Trajectory]) -> dict[str, float]:
    arrivals, held, turns = [], [], []
    for trajectory in episodes:
        cosine = np.cos(trajectory.theta)
        upright = np.nonzero(cosine > UPRIGHT)[0]
        if upright.size:
            arrivals.append(upright[0] * trajectory.dt)
        held.append(np.mean(cosine[len(cosine) // 2:] > UPRIGHT))
        turns.append(abs(trajectory.theta[-1] - trajectory.theta[0]) / (2 * np.pi))
    return {
        "episodes reaching upright": len(arrivals) / len(episodes),
        "median time to upright (s)": float(np.median(arrivals)) if arrivals else None,
        "upright share of the second half": float(np.mean(held)),
        "median net turns": float(np.median(turns)),
    }


def tracking(episodes: list[Trajectory], max_steps: int) -> dict[str, float]:
    return {
        "median distance to target (m)": float(np.median([np.median(np.abs(t.x - t.target)) for t in episodes])),
        "episodes ending early": float(np.mean([len(t) < max_steps for t in episodes])),
        "median episode length (steps)": float(np.median([len(t) for t in episodes])),
    }


def force_at_rest(task_name: str, variant: str, run_seeds: list[int]) -> dict[str, float]:
    task = TASKS[task_name].with_options(**NOISE)
    noise = np.concatenate([sensor_noise(task, seed) for seed in evaluation_seeds("test", EPISODES_PER_NETWORK)])
    rest = (np.zeros(len(noise)),) * 4
    observations = observe(task, rest, np.zeros(len(noise)), noise)
    saturated, spread = [], []
    for run_seed in run_seeds:
        controller = load_controller(MAIN / "models" / model_filename(task_name, variant, run_seed))
        force = action_force(task, network_policy(controller.network, controller.genome[None])(observations[None])[0])
        saturated.append(np.mean(np.abs(force) >= SATURATED_FORCE))
        spread.append(np.std(force))
    return {"median share of saturated steps": float(np.median(saturated)),
            "median force standard deviation (N)": float(np.median(spread))}


def flatten(nested: list[list[Trajectory]]) -> list[Trajectory]:
    return [trajectory for episodes in nested for trajectory in episodes]


def analyze() -> dict:
    report = {"episodes per network": EPISODES_PER_NETWORK, "upright within (degrees)": 12,
              "saturated at (N)": SATURATED_FORCE, "swingup": {}, "setpoint": {}}
    episode_seeds = evaluation_seeds("test", EPISODES_PER_NETWORK)
    for variant, run_seeds in runs_by_variant("swingup").items():
        report["swingup"][variant] = swing_up(flatten(network_trajectories("swingup", variant, run_seeds)))
    classical = reference_controller(TASKS["swingup"], VALIDATION_TUNED["swingup"])
    report["swingup"]["classical, tuned"] = swing_up(trajectories(TASKS["swingup"], classical, episode_seeds))
    max_steps = TASKS["setpoint"].max_steps
    noisy = TASKS["setpoint"].with_options(**NOISE)
    for variant, run_seeds in runs_by_variant("setpoint").items():
        report["setpoint"][variant] = {
            "nominal": tracking(flatten(network_trajectories("setpoint", variant, run_seeds)), max_steps),
            "noise": tracking(flatten(network_trajectories("setpoint", variant, run_seeds, noisy)), max_steps),
            "noise at rest on target": force_at_rest("setpoint", variant, run_seeds),
        }
    return report


def main() -> None:
    report = analyze()
    OUTPUT.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    print(f"wrote {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
