"""Self-contained full-body experiment exports and recorded-state visualisation."""
from __future__ import annotations

import csv
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import platform

import mujoco
import numpy as np

from .fullbody import PACKAGE, ROOT


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def unique_output(parent=None):
    parent = Path(parent) if parent else ROOT / "outputs" / "fullbody_m4"
    folder = parent / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    folder.mkdir(parents=True, exist_ok=False)
    return folder


def write_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8-sig") as stream:
        if rows:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def model_inventory(e):
    m = e.model
    joints = [dict(id=i, name=m.joint(i).name, type=int(m.jnt_type[i]),
                   body_id=int(m.jnt_bodyid[i]), qpos_address=int(m.jnt_qposadr[i]),
                   dof_address=int(m.jnt_dofadr[i]), range=m.jnt_range[i].tolist(),
                   unit="m" if m.jnt_type[i] == mujoco.mjtJoint.mjJNT_SLIDE else
                   "xyz metres + wxyz unit quaternion" if i == 0 else "rad") for i in range(m.njnt)]
    return dict(joints=joints,
                bodies=[m.body(i).name for i in range(m.nbody)],
                geoms=[dict(id=i, name=m.geom(i).name, body=int(m.geom_bodyid[i])) for i in range(m.ngeom)],
                actuators=[dict(id=i, name=m.actuator(i).name,
                                type="original_muscle" if i < e.original_nu else "temporary_internal_servo",
                                transmission=int(m.actuator_trntype[i]), target=int(m.actuator_trnid[i, 0]))
                           for i in range(m.nu)])


def export_trial(e, folder, *, visuals=True):
    """Caller supplies a new trial directory; never overwrite an old export."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    m = e.model
    summary = e.summary()
    mujoco.mj_saveModel(m, str(folder / "model.mjb"))
    model_hash = sha256((folder / "model.mjb").read_bytes()).hexdigest()
    sources = {}
    for path in sorted(PACKAGE.rglob("*")):
        if path.is_file() and path.suffix.lower() in (".xml", ".stl", ".obj", ".msh", ".png", ".py"):
            sources[str(path.relative_to(ROOT))] = sha256(path.read_bytes()).hexdigest()
    code_hashes = {name: sha256(content).hexdigest() for name, content in e.code_sources.items()}
    # Preserve the exact implementation alongside its hash for later review.
    code_dir = folder / "code_snapshot" / "motion_demo"
    code_dir.mkdir(parents=True)
    for name, content in e.code_sources.items():
        (code_dir/Path(name).name).write_bytes(content)
    config = dict(
        schema_version=1, created_utc=datetime.now(timezone.utc).isoformat(),
        model_sha256=model_hash, model_format="MuJoCo compiled MJB, includes meshes; load with matching MuJoCo",
        source_package="myo-sim 0.2.3; Apache-2.0", source_url="https://github.com/MyoHub/myo_sim",
        source_file_sha256=sources, code_sha256=code_hashes,
        python_version=platform.python_version(), mujoco_version=mujoco.__version__, numpy_version=np.__version__,
        platform=platform.platform(), timestep_s=e.dt, recording_rate_hz=1/e.dt,
        mass_kg=e.mass, gravity_m_s2=m.opt.gravity.tolist(),
        coordinate_system="SI world: +Z up, -Y anterior in reference stance, +X subject left; free 6-DoF root",
        state_convention="qpos root xyz + wxyz quaternion; internal hinge radians / slide metres; qvel tangent-space",
        sampling="Rows describe t; controls/forces act on [t,t+dt). NPZ terminal state is at duration_s.",
        body_cvel_convention="MuJoCo cvel: rotation then translation, COM-based spatial velocity; not body-origin velocity",
        contact_force_convention="contacts.csv world vector is force ON geom2; signed ground force is on human",
        controller="temporary affine internal joint PD + static inverse feedforward; original muscle ctrl=0, passive muscle forces retained",
        controller_enabled=e.controller_enabled, original_muscles=e.original_nu,
        temporary_servos=m.nu-e.original_nu, supports="foot-ground contact only; no root motor, mocap, weld or pose overwrite during integration",
        initial_qpos=e.qref.tolist(), initial_qvel=[0.]*m.nv, initial_act=[0.]*m.na,
        servo_kp=e.kp.tolist(), servo_kd=e.kd.tolist(), feedforward=e.feedforward.tolist(),
        servo_command=e.servo_command.tolist(), servo_force_limit=[-2000, 2000],
        servo_units="hinge N m, rad; slide N, m; ceiling is numerical, not physiological",
        pulses=[asdict(p) for p in e.pulses],
        quantized_pulses=[dict(start_s=p.start_step*e.dt, end_s=(p.start_step+p.steps)*e.dt,
                              duration_s=p.steps*e.dt) for p in e.pulses],
        executed_pulses=[dict(applied_steps=max(0, min(e.step_index, p.start_step+p.steps)-p.start_step),
                             impulse_world_ns=(np.array(p.force_world_n)*e.dt*
                                 max(0, min(e.step_index, p.start_step+p.steps)-p.start_step)).tolist()) for p in e.pulses],
        ground_contact=dict(priority=int(m.geom_priority[e.floor_id]),
                            solref=m.geom_solref[e.floor_id].tolist(), solimp=m.geom_solimp[e.floor_id].tolist(),
                            friction=m.geom_friction[e.floor_id].tolist(),
                            margin_m=float(m.geom_margin[e.floor_id]),
                            note="Original body margins remain: positive-distance contact can be active within margin"),
        limitations="No muscle recruitment controller, human response validation, stepping policy or trained predictor. Standing/push findings apply only to declared trials.")
    arrays = {name: np.asarray(values) for name, values in e.states.items()}
    arrays.update(time_s=np.asarray([r["time_s"] for r in e.rows]), interval_s=np.full(len(e.rows), e.dt),
                  terminal_qpos=e.data.qpos.copy(), terminal_qvel=e.data.qvel.copy(),
                  terminal_act=e.data.act.copy(), terminal_time_s=np.asarray(e.step_index*e.dt))
    np.savez_compressed(folder/"trajectory.npz", **arrays)
    write_csv(folder/"trajectory.csv", e.rows)
    write_csv(folder/"contacts.csv", e.contacts)
    inventory = model_inventory(e)
    write_csv(folder/"joints.csv", inventory["joints"])
    write_json(folder/"inventory.json", inventory)
    write_json(folder/"config.json", config)
    write_json(folder/"summary.json", summary)
    write_json(folder/"model_integrity.json", e.audit)
    plot_trial(e.rows, folder/"curves.png", e.mass)
    if visuals:
        render_trial(e, folder)
    # Hash every delivered file; model hash is separately exposed in config.
    write_json(folder/"manifest.json", {p.relative_to(folder).as_posix(): sha256(p.read_bytes()).hexdigest()
                                        for p in folder.rglob("*") if p.is_file()})
    return folder


def plot_trial(rows, path, mass):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = np.array([r["time_s"] for r in rows])
    field = lambda key: np.array([r[key] for r in rows])
    fig, axes = plt.subplots(3, 2, figsize=(12, 10), sharex=True, constrained_layout=True)
    for axis in "xyz":
        axes[0, 0].plot(t, field(f"force_{axis}_n"), label=axis.upper())
        axes[1, 0].plot(t, (field(f"com_{axis}_m")-rows[0][f"com_{axis}_m"])*1000, label=axis.upper())
    axes[0, 0].set_ylabel("Applied force (N)")
    axes[0, 1].plot(t, field("torso_tilt_deg")); axes[0, 1].set_ylabel("Torso tilt from vertical (deg)")
    axes[1, 0].set_ylabel("COM displacement (mm)")
    for side in ("left", "right"):
        axes[1, 1].plot(t, field(side+"_vertical_n"), label=side)
    axes[1, 1].axhline(mass*9.81/2, color="gray", ls="--", label="half body weight")
    axes[1, 1].set_ylabel("Foot vertical force (N)")
    axes[2, 0].plot(t, field("pelvis_height_m")); axes[2, 0].set_ylabel("Pelvis height (m)")
    axes[2, 1].plot(t, field("ground_penetration_m")*1000, label="ground")
    axes[2, 1].plot(t, field("self_penetration_m")*1000, label="self")
    axes[2, 1].axhline(5, color="red", ls=":", label="ground acceptance limit")
    axes[2, 1].set_ylabel("Contact penetration (mm)")
    # Do not magnify floating-point equilibrium noise into apparent movement.
    axes[0, 0].set_ylim(min(-5., min(field(f"force_{a}_n").min() for a in "xyz")*1.15),
                        max(5., max(field(f"force_{a}_n").max() for a in "xyz")*1.15))
    axes[0, 1].set_ylim(0, max(3., field("torso_tilt_deg").max()*1.1))
    com_extent = max(1., max(np.max(np.abs(field(f"com_{a}_m")-rows[0][f"com_{a}_m"]))*1000 for a in "xyz")*1.1)
    axes[1, 0].set_ylim(-com_extent, com_extent)
    axes[1, 1].set_ylim(0, max(mass*9.81*.7, field("left_vertical_n").max()*1.1,
                              field("right_vertical_n").max()*1.1))
    axes[2, 0].set_ylim(min(field("pelvis_height_m").min()-.005, rows[0]["pelvis_height_m"]-.01),
                        max(field("pelvis_height_m").max()+.005, rows[0]["pelvis_height_m"]+.01))
    for ax in axes.flat:
        ax.grid(alpha=.2)
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        if ax.get_legend_handles_labels()[0]: ax.legend(loc="best", fontsize=8)
    for ax in axes[-1]: ax.set_xlabel("Simulation time (s)")
    fig.suptitle("M4 MyoSim full-body dynamics | temporary internal PD servos | no muscle recruitment policy")
    fig.savefig(path, dpi=140)
    plt.close(fig)


def view_options():
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [-.025, .12, .90]
    camera.distance, camera.azimuth, camera.elevation = 2.9, 125, -8
    options = mujoco.MjvOption()
    options.geomgroup[5] = options.geomgroup[4] = 0
    options.geomgroup[3] = 1
    options.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = False
    return camera, options


def decorate(scene, model, data, row=None):
    from .display_model import draw_axes
    draw_axes(scene, model, data)
    floor = model.geom("floor").id
    for i in range(data.ncon):
        c = data.contact[i]
        if floor not in (c.geom1, c.geom2):
            continue
        contact_force = np.zeros(6)
        mujoco.mj_contactForce(model, data, i, contact_force)
        if contact_force[0] < 1:
            continue
        g = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([.009]*3),
                           c.pos + [0, 0, .005], np.eye(3).ravel(), np.array([.15, 1., .55, 1.], np.float32))
        scene.ngeom += 1
    if row is None or not any(row[f"force_{a}_n"] for a in "xyz"):
        return
    point = np.array([row[f"point_{a}_m"] for a in "xyz"])
    force = np.array([row[f"force_{a}_n"] for a in "xyz"])
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), point,
                       np.eye(3).ravel(), np.array([1., .4, .05, 1.], np.float32))
    # Arrow tip is the actual point of force application.
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, .016, point-force/150, point)
    scene.ngeom += 1


def render_trial(e, folder):
    """Visual replay of recorded qpos, never a scripted pose presented as physics."""
    from PIL import Image, ImageDraw, ImageFont
    e.model.vis.global_.offwidth = 900
    e.model.vis.global_.offheight = 900
    camera, options = view_options()
    replay = mujoco.MjData(e.model)
    try: font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 17)
    except OSError: font = ImageFont.load_default()
    interval = max(1, round(.05/e.dt))
    indices = list(range(0, len(e.rows), interval))
    frames = []
    with mujoco.Renderer(e.model, height=660, width=720) as renderer:
        for index in indices:
            replay.qpos[:] = e.states["qpos"][index]
            replay.qvel[:] = e.states["qvel"][index]
            replay.act[:] = e.states["act"][index]
            replay.ctrl[:] = e.states["ctrl"][index]
            replay.qfrc_applied[:] = e.states["qfrc_applied"][index]
            replay.xfrc_applied[:] = e.states["xfrc_applied"][index]
            mujoco.mj_forward(e.model, replay)
            renderer.update_scene(replay, camera=camera, scene_option=options)
            row = e.rows[index]
            decorate(renderer.scene, e.model, replay, row)
            canvas = Image.new("RGB", (720, 730), "#17222d")
            canvas.paste(Image.fromarray(renderer.render().copy()), (0, 70))
            draw = ImageDraw.Draw(canvas)
            draw.text((14, 8), "M4 full-body dynamics | recorded states | temporary joint servos", font=font, fill="white")
            draw.text((14, 33), f"t={row['time_s']:.2f} s | F=({row['force_x_n']:.0f}, {row['force_y_n']:.0f}, {row['force_z_n']:.0f}) N | control {'ON' if e.controller_enabled else 'OFF'}", font=font, fill="#b9dfea")
            frames.append(canvas)
        push_indices = [i for i, r in enumerate(e.rows) if any(r[f"force_{a}_n"] for a in "xyz")]
        target = push_indices[len(push_indices)//2] if push_indices else 0
        frames[min(len(frames)-1, round(target/interval))].save(Path(folder)/"preview.png")
    frames[0].save(Path(folder)/"replay.gif", save_all=True, append_images=frames[1:], duration=50, loop=0)
