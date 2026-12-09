"""Recompute the standing and push measurements and figure series from the seven saved trials."""
import argparse
import csv
import json
from hashlib import sha256
from math import fsum, isclose
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
EXPERIMENT = ROOT / "experiments" / "standing_and_push"
TRIALS = {
    "quiet_stance": (10, (0, 0, 0), 1),
    "forward": (8, (0, -50, 0), 1),
    "forward_repeat": (8, (0, -50, 0), 1),
    "backward": (8, (0, 50, 0), 1),
    "lateral": (8, (50, 0, 0), 1),
    "uncontrolled_stance": (4, (0, 0, 0), 0),
    "uncontrolled_forward": (4, (0, -50, 0), 0),
}


def trial_folder(root, name):
    folder = root / name
    if folder.exists():
        return folder
    legacy = {
        "forward_repeat": "push_forward_50N_repeat",
        "forward": "push_forward_50N",
        "backward": "push_backward_50N",
        "lateral": "push_lateral_50N",
        "uncontrolled_forward": "servo_off_forward_50N",
        "uncontrolled_stance": "servo_off_0N",
        "quiet_stance": "standing_0N",
    }
    return root / legacy[name]


def check(root, figure_data=None):
    results, traces = {}, {}
    initial = None
    initial_point = None
    for name, (duration, force, servo) in TRIALS.items():
        folder = trial_folder(root, name)
        with (folder / "trajectory.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        if initial is None:
            initial = config["initial_qpos"], config["initial_qvel"]
        assert (config["initial_qpos"], config["initial_qvel"]) == initial
        assert len(rows) == duration * 1000 and config["timestep_s"] == 0.001
        assert config["controller_enabled"] == bool(servo)
        if any(force):
            pulse, = config["pulses"]
            assert pulse["body"] == "torso"
            initial_point = initial_point or pulse["point_local_m"]
            assert pulse["point_local_m"] == initial_point
        else:
            assert not config["pulses"]
        for i, row in enumerate(rows):
            expected = force if 2000 <= i < 2200 else (0, 0, 0)
            assert int(row["step"]) == i and float(row["interval_s"]) == 0.001 and isclose(float(row["time_s"]), i * 0.001)
            assert tuple(float(row[f"force_{a}_n"]) for a in "xyz") == expected
            assert int(row["controller_enabled"]) == servo
        times = [float(row["time_s"]) for row in rows]
        heights = [float(row["pelvis_height_m"]) for row in rows]
        flags = [int(row["fallen"]) for row in rows]
        final = summary["final_state"]
        first = next((i for i, flag in enumerate(flags) if flag), None)
        fallen_at = times[first] if first is not None else (duration if final["fallen"] else None)
        assert (fallen_at is not None) == summary["ever_fallen"]
        worst = 1000 * max(float(final["ground_penetration_m"]), max(float(row["ground_penetration_m"]) for row in rows))
        assert isclose(worst, summary["max_ground_penetration_m"] * 1000, abs_tol=1e-9)
        results[name] = dict(duration_s=duration, mean_support_n=mean(float(row["ground_z_n"]) for row in rows),
                             impulse_ns=[fsum(float(row[f"force_{a}_n"]) * float(row["interval_s"]) for row in rows) for a in "xyz"],
                             minimum_pelvis_m=min(min(heights),final["pelvis_height_m"]), first_flag_s=fallen_at,
                             min_after_flag_m=min(heights[first:]+[final["pelvis_height_m"]]) if first is not None else None,
                             height_at_flag_m=heights[first] if first is not None else None, peak_penetration_mm=worst)
        if name in ("forward", "backward"):
            traces[name] = times + [duration], heights + [final["pelvis_height_m"]], flags + [int(final["fallen"])]
    fwd, bwd = traces["forward"], traces["backward"]
    assert fwd[0] == bwd[0]
    if figure_data:
        with Path(figure_data).open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("time_s","forward_pelvis_height_m","backward_pelvis_height_m","forward_fall_flag","backward_fall_flag"))
            writer.writerows(zip(fwd[0],fwd[1],bwd[1],fwd[2],bwd[2]))
    return results


def check_states(root):
    import numpy as np
    paths = [trial_folder(root, n) for n in ("forward", "forward_repeat")]
    files = [p / ("joint_states.npz" if (p/"joint_states.npz").exists() else "trajectory.npz") for p in paths]
    with np.load(files[0], allow_pickle=False) as a, np.load(files[1], allow_pickle=False) as b:
        return {k: float(np.abs(a[k]-b[k]).max()) for k in ("qpos","qvel","terminal_qpos","terminal_qvel")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=EXPERIMENT/"trials")
    parser.add_argument("--figure-data", type=Path)
    parser.add_argument("--states", action="store_true", help="Compare saved joint states using NumPy.")
    args = parser.parse_args()
    if (ROOT/"SHA256SUMS.txt").is_file():
        for line in (ROOT/"SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
            digest, filename = line.split("  ", 1)
            if sha256((ROOT/filename).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Checksum mismatch: {filename}")
    result = check(args.folder,args.figure_data)
    if args.states:
        result["reset_differences"] = check_states(args.folder)
        assert max(result["reset_differences"].values()) == 0
    print(json.dumps(result,indent=2))

