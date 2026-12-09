"""Runnable M4 full-body experiment, evidence suite and live viewer."""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
import time

import mujoco
import numpy as np

from .fullbody import FullBodyExperiment
from .fullbody_recording import (decorate, export_trial, unique_output, view_options,
                                 write_json)


def report(folder, results, repeat):
    rows = []
    for name, summary in results.items():
        rows.append(f"<tr><td><a href='{name}/summary.json'>{name}</a></td>"
                    f"<td>{summary['duration_s']:.1f}</td><td>{summary['impulse_world_ns']}</td>"
                    f"<td>{summary['min_pelvis_height_m']:.4f}</td><td>{summary['max_torso_tilt_deg']:.3f}</td>"
                    f"<td>{summary['max_ground_penetration_m']*1000:.3f}</td>"
                    f"<td>{summary['mean_ground_to_weight_ratio']:.6f}</td><td>{summary['ever_fallen']}</td>"
                    f"<td><a href='{name}/curves.png'>curves</a> · <a href='{name}/trajectory.csv'>CSV</a> · "
                    f"<a href='{name}/trajectory.npz'>full states</a></td></tr>")
    content = """<!doctype html><html lang='en'><meta charset='utf-8'>
<title>M4 Full Body Simulation Validation</title><style>
body{font:16px/1.6 system-ui;max-width:1250px;margin:36px auto;padding:0 24px;color:#20303e;background:#f8fafc}
h1,h2{color:#12354b}table{border-collapse:collapse;width:100%;font-size:14px}th,td{border:1px solid #c8d5dd;padding:9px;text-align:left}
th{background:#e5eef3}img{max-width:100%;height:auto}.grid{display:grid;grid-template-columns:1fr 1fr;gap:24px}
.note{padding:18px;background:#e8f1f6;border-left:5px solid #267b9a}a{color:#176b92}
</style><h1>M4 Full Body Simulation Validation</h1>
<p>Physics-Constrained Prediction of 3D Human Responses to External Forces · 50 N verification</p>
<p class='note'><b>Scope:</b> Real MuJoCo integration of the detailed MyoSim full-body model, with a free six-degree-of-freedom root and ground contact support. The temporary controller uses internal joint servos. This is not a muscle recruitment policy, validated human recovery, stepping or machine learning.</p>
<h2>Model and control assumptions</h2><p>The original 123 joints, 129 position coordinates, 128 velocity coordinates, 416 muscle actuators, 424 tendons and 51 internal scalar joint couplings are retained. The model mass is 84.265 kg. The 122 added affine PD servos act only at internal joints; they do not drive the root. Original muscle controls are zero, while passive muscle forces remain. Servo limits are numerical limits, not human strength estimates. No pose is overwritten during integration.</p>
<p>The initial shoulder elevation is 0.15 rad to remove the default upper-arm/thorax overlap. The initial static contact equilibrium is computed offline. Ground solver settings and the implicitfast integrator are explicit in each config. Original collision shapes, friction and self-contact pairs are retained; the zero-mass segmented shell and blue joint axes are display only.</p>
<h2>Recorded experiments</h2><p>SI world axes: +Z up, -Y forward in the initial stance, +X subject left. A chest-local point follows the torso; force direction is fixed in world coordinates. Pulses occupy [2.0, 2.2) seconds. Both force and its moment about the torso COM are applied and logged.</p>
<table><tr><th>Trial</th><th>Seconds</th><th>Impulse xyz (N s)</th><th>Min pelvis (m)</th><th>Max tilt (deg)</th><th>Ground penetration (mm)</th><th>Mean ground force / weight</th><th>Fall flag</th><th>Evidence</th></tr>""" + "".join(rows) + "</table>"
    content += f"<p>Repeatability after full reset: maximum qpos difference {repeat['qpos_max_abs']:.3g}; maximum qvel difference {repeat['qvel_max_abs']:.3g}. Same process, same model and input. <a href='acceptance.json'>Machine-readable acceptance checks</a>.</p>"
    content += """<h2>M4 evidence checklist</h2><ul>
<li>Unsupported standing: ten-second trial, signed foot force versus weight, free-root and no-world-weld audit.</li>
<li>Repeatable push: two complete forward trials after reset, plus backward and lateral conditions.</li>
<li>Units and force timing: discrete pulse intervals, force and offset moment, integrated impulse; controller OFF trials are separately labelled.</li>
<li>Contact behaviour: per-contact signed world forces, geom IDs, distance and inclusion margin; maximum penetration includes terminal state. Positive-distance contacts can carry force within the original body margins.</li>
<li>Reset and state logging: full reset, CSV interval records, NPZ coordinates, velocities, accelerations, activation, controls, force components and body transforms; terminal state included.</li>
<li>Provenance: model.mjb is directly reloadable with the recorded MuJoCo version; SHA-256 manifests, source hashes, model integrity report and original muscle/added servo inventory accompany every trial.</li>
</ul><h2>Remaining gaps</h2><p>The declared trials establish an engineering M4 result only. Complete muscle control, natural responses, broad perturbation robustness and human data validation remain open. M5 standing recovery and single-step response are not claimed complete. M6 dataset design and M7 machine learning have not been undertaken. The fall flag is a geometric/contact rule, not a validated human response classifier. Controller-OFF collapse must be interpreted against its no-push control.</p>
<p><a href='acceptance.json'>Acceptance</a> · <a href='suite_results.json'>All numerical summaries</a> · <a href='standing_0N/model_integrity.json'>Structural integrity</a> · <a href='standing_0N/config.json'>Configuration and units</a></p></html>"""
    (folder/"report.html").write_text(content, encoding="utf-8")


def run_suite(e, folder, visuals=True):
    results = {}
    repeat_state = None
    repeat = None
    for name, enabled, force, duration in (
            ("standing_0N", True, (0, 0, 0), 10),
            ("push_forward_50N", True, (0, -50, 0), 8),
            ("push_forward_50N_repeat", True, (0, -50, 0), 8),
            ("push_backward_50N", True, (0, 50, 0), 8),
            ("push_lateral_50N", True, (50, 0, 0), 8),
            ("servo_off_0N", False, (0, 0, 0), 4),
            ("servo_off_forward_50N", False, (0, -50, 0), 4)):
        e.controller_enabled = enabled
        e.reset()
        if any(force): e.schedule_push(force, at_s=2)
        e.run(duration)
        results[name] = e.summary()
        if name == "push_forward_50N":
            repeat_state = (np.asarray(e.states["qpos"]), np.asarray(e.states["qvel"]))
        if name == "push_forward_50N_repeat":
            repeat = dict(qpos_max_abs=float(np.max(np.abs(np.asarray(e.states["qpos"])-repeat_state[0]))),
                          qvel_max_abs=float(np.max(np.abs(np.asarray(e.states["qvel"])-repeat_state[1]))))
        export_trial(e, folder/name, visuals=visuals and name in ("standing_0N", "push_forward_50N"))
        print(f"{name}: fallen={e.ever_fallen}; min pelvis={results[name]['min_pelvis_height_m']:.4f} m; "
              f"penetration={results[name]['max_ground_penetration_m']*1000:.3f} mm", flush=True)
    standing = results["standing_0N"]
    checks = dict(
        standing_10s=(not standing["ever_fallen"] and standing["min_pelvis_height_m"] > .90
                      and standing["max_torso_tilt_deg"] < 3),
        standing_weight_balance=abs(standing["mean_ground_to_weight_ratio"]-1) < .01,
        all_trials_ground_penetration_under_5mm=all(r["max_ground_penetration_m"] < .005 for r in results.values()),
        repeat_within_1e_minus_12=repeat["qpos_max_abs"] < 1e-12 and repeat["qvel_max_abs"] < 1e-12,
        no_root_actuator_force=all(r["max_root_actuator_force"] < 1e-8 for r in results.values()),
        forward_impulse_10Ns=abs(results["push_forward_50N"]["impulse_world_ns"][1]+10) < 1e-10,
        original_model_preserved=all(e.audit["checks"].values()))
    write_json(folder/"suite_results.json", results)
    write_json(folder/"acceptance.json", dict(passed=all(checks.values()), checks=checks, repeatability=repeat,
                                            thresholds="Prototype engineering criteria, not biological validation"))
    report(folder, results, repeat)
    print(f"M4 report: {folder/'report.html'}", flush=True)
    if not all(checks.values()):
        raise RuntimeError(f"M4 acceptance failed; inspect report: {checks}")


def live(e, folder, args):
    from mujoco import viewer as mjviewer
    camera, options = view_options()
    state = dict(paused=args.paused, reset=False, export=False, push=False)
    serial = 0
    def save():
        nonlocal serial
        if e.rows:
            serial += 1
            export_trial(e, folder/f"interactive_{serial:03d}", visuals=not args.no_visuals)
    def key_callback(key):
        if key == 32: state["paused"] = not state["paused"]
        elif key == 82: state["reset"] = True
        elif key == 69: state["export"] = True
        elif key == 80: state["push"] = True
    # Native GUI sync can write qpos, forces and physics options. Give it a
    # separate render copy so mouse/UI edits cannot contaminate recorded trials.
    view_model = copy.copy(e.model)
    view_data = mujoco.MjData(view_model)
    print("Space: pause | P: pulse | R: save and reset | E: export | close: save. Mouse drag rotates the camera; native physics edits do not affect the experiment.", flush=True)
    with mjviewer.launch_passive(view_model, view_data, key_callback=key_callback,
                                show_left_ui=False, show_right_ui=False) as viewer:
        viewer.cam.lookat[:] = camera.lookat
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = camera.distance, camera.azimuth, camera.elevation
        while viewer.is_running():
            started = time.perf_counter()
            if state["reset"]:
                save(); e.reset(); state["reset"] = False
            if state["export"]:
                save(); state["export"] = False
            if state["push"]:
                try: e.schedule_push(args.force, duration_s=args.push_duration)
                except ValueError as exc: print(exc, flush=True)
                state["push"] = False
            if not state["paused"]:
                for _ in range(max(1, round(1/60/e.dt))):
                    if e.step_index*e.dt >= args.duration:
                        state["paused"] = True
                        break
                    e.step()
            with viewer.lock():
                mujoco.mj_copyData(view_data, view_model, e.data)
                viewer.opt.geomgroup[:] = options.geomgroup
                viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = False
                viewer.user_scn.ngeom = 0
                decorate(viewer.user_scn, view_model, view_data, e.rows[-1] if e.rows else None)
            viewer.sync()
            if args.auto_close and e.step_index*e.dt >= args.duration:
                break
            time.sleep(max(0., 1/60-(time.perf_counter()-started)))
    save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--suite", action="store_true", help="Run supervisor evidence suite")
    parser.add_argument("--duration", type=float, default=8)
    parser.add_argument("--force", type=float, nargs=3, default=(0, -50, 0), metavar=("FX", "FY", "FZ"))
    parser.add_argument("--push-at", type=float, default=2)
    parser.add_argument("--push-duration", type=float, default=.2)
    parser.add_argument("--no-controller", action="store_true")
    parser.add_argument("--no-visuals", action="store_true", help="Skip OpenGL screenshots/GIF; curves still exported")
    parser.add_argument("--paused", action="store_true")
    parser.add_argument("--auto-close", action="store_true", help="Close live window after duration (smoke testing)")
    parser.add_argument("--timestep", type=float, default=.001)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not np.isfinite(args.duration) or args.duration <= 0:
        parser.error("duration must be finite and positive")
    e = FullBodyExperiment(timestep=args.timestep, controller_enabled=not args.no_controller)
    folder = unique_output(args.output)
    print(f"Full-body M4: {e.model.nq} qpos / {e.model.nv} velocities / {e.original_nu} muscles + "
          f"{e.model.nu-e.original_nu} temporary internal servos. Output: {folder}", flush=True)
    if args.suite:
        run_suite(e, folder, not args.no_visuals)
    else:
        if any(args.force): e.schedule_push(args.force, at_s=args.push_at, duration_s=args.push_duration)
        if args.headless:
            e.run(args.duration)
            export_trial(e, folder/"trial", visuals=not args.no_visuals)
            print(e.summary(), flush=True)
        else:
            live(e, folder, args)


if __name__ == "__main__":
    main()
