"""Full-body dynamics with explicit, temporary internal joint servos.

The original MyoSim muscle model is retained. This is an engineering simulation
validation controller, not muscle recruitment, a human recovery policy or ML.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import sys

import mujoco
import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "third_party" / "myo_sim_0_2_3"


def project_couplings(model, qpos):
    """Initialise existing scalar polynomial couplings, without locking the root."""
    for _ in range(model.neq + 1):
        previous = qpos.copy()
        for i in range(model.neq):
            if model.eq_type[i] != mujoco.mjtEq.mjEQ_JOINT:
                raise ValueError("Unexpected non-joint equality: audit world supports first")
            a, b = model.eq_obj1id[i], model.eq_obj2id[i]
            if a == 0 or b == 0:
                raise ValueError("Root must not participate in a coupling")
            x = qpos[model.jnt_qposadr[b]] if b >= 0 else 0.0
            qpos[model.jnt_qposadr[a]] = np.polynomial.polynomial.polyval(x, model.eq_data[i, :5])
        if np.max(np.abs(qpos - previous)) < 1e-14:
            return
    raise RuntimeError("Joint coupling initialisation did not converge")


def calibrate(model):
    """Find static foot contact equilibrium; inverse forces are internal only.

    Inverse dynamics is used offline to obtain the servo feedforward. Runtime
    always uses mj_step and never writes the root pose or velocity.
    """
    data = mujoco.MjData(model)
    reference = model.qpos0.copy()
    # Remove default upper-arm/thorax overlap using actual shoulder coordinates.
    for side in ("r", "l"):
        reference[model.joint("shoulder_elv_" + side).qposadr] = 0.15
    project_couplings(model, reference)

    def residual(x):
        data.qpos[:] = reference
        data.qpos[2] = x[0]
        rotation = np.zeros(model.nv)
        rotation[3:5] = x[1:]
        mujoco.mj_integratePos(model, data.qpos, rotation, 1.0)
        data.qvel[:] = 0
        data.qacc[:] = 0
        mujoco.mj_inverse(model, data)
        return data.qfrc_inverse[[2, 3, 4]].copy()

    candidates = []
    # Contact activation is nonsmooth. Reject fits with residual root support.
    for pitch in (0.0, 0.01, -0.08):
        fit = least_squares(residual, [0.943, pitch, 0.0], diff_step=1e-7,
                            x_scale=[.005, .02, .02], max_nfev=500,
                            xtol=1e-12, ftol=1e-12, gtol=1e-10)
        residual(fit.x)
        if (np.linalg.norm(data.qfrc_inverse[:6]) < 1e-4
                and .90 < fit.x[0] < .98 and np.linalg.norm(fit.x[1:]) < .1):
            candidates.append((abs(fit.x[1]), fit.x.copy()))
    if not candidates:
        raise RuntimeError("No unsupported equilibrium found; refusing to add root support")
    _, solution = min(candidates, key=lambda item: item[0])
    residual(solution)
    qref = data.qpos.copy()
    inverse = data.qfrc_inverse.copy()
    mujoco.mj_forward(model, data)
    feedforward = inverse - data.qfrc_actuator
    mass_matrix = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, data, mass_matrix)
    diagonal = mass_matrix.diagonal().copy()
    kp = np.clip(diagonal * 150, .04, 1500)
    for j in range(1, model.njnt):
        name = model.joint(j).name
        if name.startswith(("ankle_angle", "subtalar_angle", "hip_")) or name in (
                "knee_angle_r", "knee_angle_l", "flex_extension", "lat_bending", "axial_rotation"):
            kp[model.jnt_dofadr[j]] = 1500
    kd = 2 * np.sqrt(kp * diagonal)
    kp[:6] = kd[:6] = feedforward[:6] = 0
    return qref, feedforward, kp, kd, {
        "equilibrium_root_residual_norm": float(np.linalg.norm(inverse[:6])),
        "equilibrium_root_inverse_force": inverse[:6].tolist(),
        "initial_shoulder_elevation_rad": .15,
        "method": "offline inverse contact equilibrium; runtime affine joint PD servos",
    }


def build_fullbody(timestep=.001):
    if not np.isfinite(timestep) or timestep <= 0 or timestep > .002:
        raise ValueError("Simulation timestep must be in (0, 0.002] seconds")
    if str(PACKAGE) not in sys.path:
        sys.path.insert(0, str(PACKAGE))
    import myo_sim
    from .display_model import build
    original, _, display_audit, spec = build(myo_sim, return_spec=True)
    spec.option.timestep = timestep
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    # Ground-only solver adaptation. Original collision geometry, masks, friction
    # and explicit self-contact pairs remain intact.
    floor = spec.geom("floor")
    floor.priority = 1
    floor.solref = [.004, 1]
    floor.solimp = [.99, .999, .001, .5, 2]
    base = spec.compile()
    qref, ff, kp, kd, calibration = calibrate(base)
    for j in range(1, base.njnt):
        if base.jnt_type[j] not in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
            raise ValueError("Temporary servos require scalar internal joints")
        dof = base.jnt_dofadr[j]
        spec.add_actuator(
            name="m4_servo_" + base.joint(j).name, target=base.joint(j).name,
            trntype=mujoco.mjtTrn.mjTRN_JOINT, gaintype=mujoco.mjtGain.mjGAIN_FIXED,
            gainprm=[1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            biastype=mujoco.mjtBias.mjBIAS_AFFINE,
            biasprm=[0, -kp[dof], -kd[dof], 0, 0, 0, 0, 0, 0, 0],
            forcelimited=True, forcerange=[-2000, 2000],
            group=5)
    model = spec.compile()
    # Preserve every original physical degree of freedom, coupling and muscle.
    fields = ["body_mass", "body_inertia", "body_parentid", "body_pos", "body_quat",
              "jnt_type", "jnt_bodyid", "jnt_axis", "jnt_pos", "jnt_range", "jnt_limited",
              "dof_damping", "dof_armature", "qpos0", "eq_type", "eq_obj1id", "eq_obj2id",
              "eq_data", "eq_solref", "eq_solimp", "eq_active0", "tendon_range",
              "tendon_stiffness", "tendon_damping", "tendon_adr", "tendon_num",
              "wrap_type", "wrap_objid", "wrap_prm", "geom_size", "geom_pos", "geom_quat",
              "geom_contype", "geom_conaffinity", "geom_friction", "pair_geom1",
              "pair_geom2", "pair_solref", "pair_solimp", "pair_friction"]
    checks = {field: bool(np.array_equal(getattr(original, field), getattr(model, field))) for field in fields}
    for field in ("actuator_trntype", "actuator_trnid", "actuator_dyntype", "actuator_dynprm",
                  "actuator_gaintype", "actuator_gainprm", "actuator_biastype", "actuator_biasprm",
                  "actuator_ctrlrange", "actuator_lengthrange", "actuator_gear"):
        checks[field] = bool(np.array_equal(getattr(original, field), getattr(model, field)[:original.nu]))
    checks["dimensions"] = all(getattr(original, n) == getattr(model, n)
                               for n in ("nq", "nv", "njnt", "nbody", "ntendon", "neq", "na"))
    checks["free_root"] = bool(model.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE)
    checks["no_mocap"] = model.nmocap == 0
    checks["no_root_servo"] = bool(np.all(model.actuator_trnid[original.nu:, 0] != 0))
    checks["joint_equalities_only"] = bool(np.all(model.eq_type == mujoco.mjtEq.mjEQ_JOINT))
    if not all(checks.values()):
        raise RuntimeError(f"Model preservation failed: {checks}")
    audit = dict(checks=checks, original_display_audit=display_audit,
                 original_muscles=original.nu, added_internal_servos=model.nu-original.nu,
                 nq=model.nq, nv=model.nv, joints=model.njnt, tendons=model.ntendon,
                 internal_joint_equalities=model.neq, calibration=calibration,
                 deliberate_changes=["timestep", "implicitfast integrator",
                                     "floor priority/solref/solimp", "122 bounded internal PD servos"],
                 control_limit="2000 N for slide / 2000 N m for hinge; numerical ceiling, not physiological")
    return model, qref, ff, kp, kd, audit


@dataclass(frozen=True)
class ForcePulse:
    start_step: int
    steps: int
    force_world_n: tuple[float, float, float]
    body: str
    point_local_m: tuple[float, float, float]
    requested_start_s: float
    requested_duration_s: float


class FullBodyExperiment:
    def __init__(self, *, timestep=.001, controller_enabled=True):
        (self.model, self.qref, self.feedforward, self.kp, self.kd,
         self.audit) = build_fullbody(timestep)
        self.data = mujoco.MjData(self.model)
        self.dt = float(self.model.opt.timestep)
        self.original_nu = self.audit["original_muscles"]
        self.root_id = int(self.model.jnt_bodyid[0])
        self.pelvis_id = self.model.body("pelvis").id
        self.torso_id = self.model.body("torso").id
        self.floor_id = self.model.geom("floor").id
        self.mass = float(self.model.body_mass.sum())
        self.controller_enabled = controller_enabled
        self.code_sources = {str(p.relative_to(ROOT)): p.read_bytes()
                             for p in sorted((ROOT/"motion_demo").glob("*.py"))}
        self.servo_command = self.feedforward[6:] + self.kp[6:] * self.qref[7:]
        # Push point derived from the original chest collision geom's position.
        refdata = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, refdata)
        self.torso_up_local = refdata.xmat[self.torso_id].reshape(3, 3).T @ np.array([0., 0., 1.])
        refdata.qpos[:] = self.qref
        mujoco.mj_forward(self.model, refdata)
        chest_world = refdata.geom_xpos[self.model.geom("thorax_coll2").id] + [0, -.11, 0]
        self.chest_point = refdata.xmat[self.torso_id].reshape(3, 3).T @ (chest_world-refdata.xpos[self.torso_id])
        self.foot_bodies = {self.model.body(name+side).id: side for side in ("l", "r")
                            for name in ("calcn_", "toes_", "talus_")}
        self.reset()

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        # Disable the complete servo force law, including its position/velocity
        # bias, for OFF controls. ctrl=0 alone would NOT turn an affine PD off.
        self.model.opt.disableactuator = 0 if self.controller_enabled else (1 << 5)
        self.data.qpos[:] = self.qref
        self.data.ctrl[self.original_nu:] = self.servo_command if self.controller_enabled else 0
        mujoco.mj_forward(self.model, self.data)
        self.step_index = 0
        self.pulses = []
        self.rows = []
        self.contacts = []
        self.states = {name: [] for name in (
            "qpos", "qvel", "qacc", "act", "ctrl", "actuator_force", "qfrc_actuator",
            "qfrc_passive", "qfrc_constraint", "qfrc_bias", "qfrc_applied", "xfrc_applied",
            "body_xpos", "body_xquat", "body_cvel", "qacc_warmstart", "eq_active")}
        self.initial_height = float(self.data.xpos[self.pelvis_id, 2])
        self.ever_fallen = False

    def schedule_push(self, force_world_n=(0, -50, 0), *, at_s=None, duration_s=.2,
                      body="torso", point_local_m=None):
        if body != "torso" and point_local_m is None:
            raise ValueError("A non-torso body requires its own explicit local push point")
        force = np.asarray(force_world_n, dtype=float)
        point = self.chest_point if point_local_m is None else np.asarray(point_local_m, dtype=float)
        start_s = self.step_index*self.dt if at_s is None else float(at_s)
        if (force.shape != (3,) or point.shape != (3,) or not np.all(np.isfinite(force))
                or not np.all(np.isfinite(point)) or not np.isfinite(start_s)
                or not np.isfinite(duration_s) or duration_s <= 0 or start_s < 0):
            raise ValueError("Finite 3D force/point, nonnegative start and positive duration required")
        if self.model.body(body).id <= 0:
            raise ValueError("Push must act on a physical body")
        start, steps = round(start_s/self.dt), max(1, round(duration_s/self.dt))
        if start < self.step_index:
            raise ValueError("Cannot push in the past")
        if any(start < p.start_step+p.steps and start+steps > p.start_step for p in self.pulses):
            raise ValueError("Overlapping pulses are not supported")
        pulse = ForcePulse(start, steps, tuple(force.tolist()), body, tuple(point.tolist()), start_s, float(duration_s))
        self.pulses.append(pulse)
        return pulse

    def contact_metrics(self, *, record=False):
        d, m = self.data, self.model
        ground = np.zeros(3)
        feet = {"l": np.zeros(3), "r": np.zeros(3)}
        penetration, self_penetration, other_ground = 0., 0., 0.
        for i in range(d.ncon):
            c = d.contact[i]
            force = np.zeros(6)
            mujoco.mj_contactForce(m, d, i, force)
            world_on_geom2 = c.frame.reshape(3, 3).T @ force[:3]
            is_ground = self.floor_id in (c.geom1, c.geom2)
            if is_ground:
                # MuJoCo reports force on geom2, with normal geom1 -> geom2.
                body_geom = c.geom2 if c.geom1 == self.floor_id else c.geom1
                body_force = world_on_geom2 if c.geom1 == self.floor_id else -world_on_geom2
                ground += body_force
                side = self.foot_bodies.get(int(m.geom_bodyid[body_geom]))
                if side:
                    feet[side] += body_force
                else:
                    other_ground += max(0., float(body_force[2]))
                penetration = max(penetration, -float(c.dist))
            else:
                self_penetration = max(self_penetration, -float(c.dist))
            if record:
                self.contacts.append(dict(
                    step=self.step_index, time_s=self.step_index*self.dt, contact_index=i,
                    geom1=int(c.geom1), geom2=int(c.geom2), ground=int(is_ground),
                    distance_m=float(c.dist), inclusion_margin_m=float(c.includemargin),
                    normal_force_n=float(force[0]),
                    **dict(zip(("x_m", "y_m", "z_m"), c.pos.tolist())),
                    **dict(zip(("force_on_geom2_x_n", "force_on_geom2_y_n", "force_on_geom2_z_n"), world_on_geom2.tolist()))))
        height = float(d.xpos[self.pelvis_id, 2])
        torso_z = d.xmat[self.torso_id].reshape(3, 3) @ self.torso_up_local
        mujoco.mj_subtreeVel(m, d)
        return dict(
            com_x_m=float(d.subtree_com[self.root_id, 0]),
            com_y_m=float(d.subtree_com[self.root_id, 1]),
            com_z_m=float(d.subtree_com[self.root_id, 2]), pelvis_height_m=height,
            com_vx_m_s=float(d.subtree_linvel[self.root_id, 0]),
            com_vy_m_s=float(d.subtree_linvel[self.root_id, 1]),
            com_vz_m_s=float(d.subtree_linvel[self.root_id, 2]),
            torso_tilt_deg=float(np.rad2deg(np.arccos(np.clip(torso_z[2], -1, 1)))),
            left_vertical_n=float(feet["l"][2]), right_vertical_n=float(feet["r"][2]),
            ground_x_n=float(ground[0]), ground_y_n=float(ground[1]), ground_z_n=float(ground[2]),
            ground_penetration_m=penetration, self_penetration_m=self_penetration,
            nonfoot_ground_vertical_n=other_ground,
            fallen=int(height < .65*self.initial_height or other_ground > 10),
            contacts=d.ncon)

    def step(self):
        d, m = self.data, self.model
        d.ctrl[:self.original_nu] = 0  # No active muscle recruitment policy.
        d.ctrl[self.original_nu:] = self.servo_command if self.controller_enabled else 0
        d.xfrc_applied[:] = 0
        d.qfrc_applied[:] = 0
        force, point, moment = np.zeros(3), np.zeros(3), np.zeros(3)
        body_id = -1
        for pulse in self.pulses:
            if pulse.start_step <= self.step_index < pulse.start_step+pulse.steps:
                body_id = m.body(pulse.body).id
                force[:] = pulse.force_world_n
                point[:] = d.xpos[body_id] + d.xmat[body_id].reshape(3, 3) @ pulse.point_local_m
                moment[:] = np.cross(point-d.xipos[body_id], force)
                d.xfrc_applied[body_id, :3] = force
                d.xfrc_applied[body_id, 3:] = moment
        mujoco.mj_forward(m, d)
        measures = self.contact_metrics(record=True)
        self.ever_fallen |= bool(measures["fallen"])
        self.rows.append(dict(
            step=self.step_index, time_s=self.step_index*self.dt, interval_s=self.dt,
            controller_enabled=int(self.controller_enabled), push_body_id=body_id,
            **dict(zip(("force_x_n", "force_y_n", "force_z_n"), force.tolist())),
            **dict(zip(("point_x_m", "point_y_m", "point_z_m"), point.tolist())),
            **dict(zip(("moment_x_nm", "moment_y_nm", "moment_z_nm"), moment.tolist())),
            root_actuation_max=float(np.max(np.abs(d.qfrc_actuator[:6]))),
            **measures))
        for name in self.states:
            source = {"body_xpos": "xpos", "body_xquat": "xquat", "body_cvel": "cvel"}.get(name, name)
            self.states[name].append(getattr(d, source).copy())
        old_time = d.time
        mujoco.mj_step(m, d)
        self.step_index += 1
        if (abs(d.time-old_time-self.dt) > 1e-8 or not np.all(np.isfinite(d.qpos))
                or not np.all(np.isfinite(d.qvel)) or any(w.number for w in d.warning)):
            raise RuntimeError("MuJoCo warning/reset/nonfinite state: reject this trial")
        mujoco.mj_forward(m, d)
        self.ever_fallen |= bool(self.contact_metrics()["fallen"])

    def run(self, duration_s):
        if not np.isfinite(duration_s) or duration_s <= 0:
            raise ValueError("Positive finite duration required")
        for _ in range(max(1, round(duration_s/self.dt))):
            self.step()

    def summary(self):
        if not self.rows:
            raise ValueError("No simulation samples to summarise")
        final = self.contact_metrics()
        weight = self.mass*abs(self.model.opt.gravity[2])
        servo = np.asarray(self.states["actuator_force"])[:, self.original_nu:]
        hinges = self.model.jnt_type[1:] == mujoco.mjtJoint.mjJNT_HINGE
        slides = self.model.jnt_type[1:] == mujoco.mjtJoint.mjJNT_SLIDE
        return dict(
            duration_s=self.step_index*self.dt, samples=len(self.rows), mass_kg=self.mass,
            weight_n=weight, controller_enabled=self.controller_enabled,
            impulse_world_ns=[sum(r[f"force_{a}_n"]*self.dt for r in self.rows) for a in "xyz"],
            max_ground_penetration_m=max([r["ground_penetration_m"] for r in self.rows]+[final["ground_penetration_m"]]),
            max_self_penetration_m=max([r["self_penetration_m"] for r in self.rows]+[final["self_penetration_m"]]),
            min_pelvis_height_m=min([r["pelvis_height_m"] for r in self.rows]+[final["pelvis_height_m"]]),
            max_torso_tilt_deg=max([r["torso_tilt_deg"] for r in self.rows]+[final["torso_tilt_deg"]]),
            mean_ground_to_weight_ratio=float(np.mean([r["ground_z_n"] for r in self.rows])/weight),
            max_root_actuator_force=max(r["root_actuation_max"] for r in self.rows),
            max_servo_hinge_torque_nm=float(np.max(np.abs(servo[:, hinges]))),
            max_servo_slide_force_n=float(np.max(np.abs(servo[:, slides]))),
            servo_saturation_samples=int(np.sum(np.any(np.abs(servo) >= 1999.999, axis=1))),
            max_muscle_force_n=float(np.max(np.abs(np.asarray(self.states["actuator_force"])[:, :self.original_nu]))),
            final_qvel_norm=float(np.linalg.norm(self.data.qvel)), ever_fallen=self.ever_fallen,
            final_state=final, pushes=[asdict(p) for p in self.pulses])
