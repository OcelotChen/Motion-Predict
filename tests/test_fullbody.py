"""Physical and data-contract checks for the detailed M4 model."""
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

import mujoco
import numpy as np

from motion_demo.fullbody import FullBodyExperiment
from motion_demo.fullbody_recording import export_trial


class FullBodyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.e = FullBodyExperiment()

    def setUp(self):
        self.e.controller_enabled = True
        self.e.reset()

    def test_model_preserved_and_free_root(self):
        e = self.e
        self.assertTrue(all(e.audit["checks"].values()))
        self.assertEqual((e.model.nq, e.model.nv, e.model.njnt, e.model.ntendon), (129, 128, 123, 424))
        self.assertEqual((e.original_nu, e.model.nu, e.model.na), (416, 538, 416))
        self.assertEqual(e.model.neq, 51)
        self.assertTrue(np.all(e.model.eq_type == mujoco.mjtEq.mjEQ_JOINT))
        self.assertTrue(np.all(e.model.actuator_group[:416] != 5))
        self.assertLess(e.audit["calibration"]["equilibrium_root_residual_norm"], 1e-4)

    def test_standing_ten_seconds_and_signed_weight_support(self):
        e = self.e
        e.run(10)
        s = e.summary()
        self.assertFalse(s["ever_fallen"])
        self.assertGreater(s["min_pelvis_height_m"], .90)
        self.assertLess(s["max_torso_tilt_deg"], 3)
        self.assertLess(abs(s["mean_ground_to_weight_ratio"]-1), .01)
        self.assertLess(s["max_ground_penetration_m"], .005)
        self.assertLess(s["max_root_actuator_force"], 1e-8)
        self.assertEqual(np.max(np.abs(e.states["qfrc_applied"])), 0)
        self.assertEqual(np.max(np.abs(e.states["xfrc_applied"])), 0)

    def test_no_ground_means_free_fall_even_with_servos(self):
        e = self.e
        old = e.model.opt.disableflags
        try:
            e.model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
            initial = e.contact_metrics()
            e.run(.05)
            final = e.contact_metrics()
            self.assertEqual(final["ground_z_n"], 0)
            self.assertAlmostEqual((final["com_vz_m_s"]-initial["com_vz_m_s"])/.05, -9.81, delta=.03)
            self.assertLess(abs(final["com_vx_m_s"]), .001)
            self.assertLess(abs(final["com_vy_m_s"]), .001)
        finally:
            e.model.opt.disableflags = old

    def test_force_timing_offset_moment_and_generalised_mapping(self):
        e = self.e
        e.schedule_push((30, -40, 0), at_s=.1, duration_s=.2)
        e.run(.4)
        s = e.summary()
        np.testing.assert_allclose(s["impulse_world_ns"], [6, -8, 0], atol=1e-12)
        active = [r for r in e.rows if r["push_body_id"] >= 0]
        self.assertEqual(len(active), 200)
        self.assertEqual(active[0]["time_s"], .1)
        self.assertEqual(active[-1]["time_s"], .299)
        i = 150
        replay = mujoco.MjData(e.model)
        replay.qpos[:] = e.states["qpos"][i]
        mujoco.mj_forward(e.model, replay)
        force = np.array([30., -40., 0.])
        point = np.array([e.rows[i][f"point_{a}_m"] for a in "xyz"])
        moment = np.cross(point-replay.xipos[e.torso_id], force)
        np.testing.assert_allclose(e.states["xfrc_applied"][i][e.torso_id, 3:], moment, atol=1e-12)
        at_point, at_com = np.zeros(e.model.nv), np.zeros(e.model.nv)
        mujoco.mj_applyFT(e.model, replay, force, np.zeros(3), point, e.torso_id, at_point)
        mujoco.mj_applyFT(e.model, replay, force, moment, replay.xipos[e.torso_id], e.torso_id, at_com)
        np.testing.assert_allclose(at_point, at_com, atol=1e-12)
        self.assertEqual(np.max(np.abs(e.data.xfrc_applied)), 0)
        self.assertLess(s["max_root_actuator_force"], 1e-8)

    def test_reset_replays_full_state_and_clears_input(self):
        e = self.e
        e.schedule_push((0, -50, 0), at_s=.2)
        e.run(1)
        expected = {key: np.array(e.states[key]) for key in ("qpos", "qvel", "act", "ctrl")}
        e.reset()
        self.assertEqual(e.data.time, 0)
        self.assertEqual(e.rows, [])
        self.assertEqual(e.pulses, [])
        self.assertEqual(np.max(np.abs(e.data.act)), 0)
        self.assertEqual(np.max(np.abs(e.data.xfrc_applied)), 0)
        self.assertEqual(np.max(np.abs(e.data.qfrc_applied)), 0)
        e.schedule_push((0, -50, 0), at_s=.2)
        e.run(1)
        for key in expected:
            np.testing.assert_array_equal(e.states[key], expected[key])

    def test_controller_off_disables_bias_as_well_as_command(self):
        e = self.e
        e.controller_enabled = False
        e.reset()
        e.run(.1)
        forces = np.asarray(e.states["actuator_force"])
        self.assertEqual(np.max(np.abs(forces[:, e.original_nu:])), 0)
        self.assertGreater(np.max(np.abs(forces[:, :e.original_nu])), 0)  # passive muscle still present

    def test_export_model_hash_and_exact_restart(self):
        e = self.e
        e.schedule_push((0, -50, 0), at_s=.02, duration_s=.02)
        e.run(.06)
        with tempfile.TemporaryDirectory(prefix="fullbody_m4_test_") as directory:
            folder = export_trial(e, Path(directory)/"trial", visuals=False)
            config = json.loads((folder/"config.json").read_text(encoding="utf-8"))
            self.assertEqual(sha256((folder/"model.mjb").read_bytes()).hexdigest(), config["model_sha256"])
            model = mujoco.MjModel.from_binary_path(str(folder/"model.mjb"))
            replay = mujoco.MjData(model)
            with np.load(folder/"trajectory.npz", allow_pickle=False) as arrays:
                self.assertEqual(arrays["qpos"].shape, (60, 129))
                self.assertEqual(arrays["act"].shape, (60, 416))
                replay.qpos[:] = arrays["qpos"][0]
                replay.qvel[:] = arrays["qvel"][0]
                replay.act[:] = arrays["act"][0]
                for i in range(60):
                    replay.ctrl[:] = arrays["ctrl"][i]
                    replay.xfrc_applied[:] = arrays["xfrc_applied"][i]
                    replay.qfrc_applied[:] = arrays["qfrc_applied"][i]
                    mujoco.mj_forward(model, replay)
                    mujoco.mj_step(model, replay)
                    mujoco.mj_forward(model, replay)
                np.testing.assert_allclose(replay.qpos, arrays["terminal_qpos"], atol=1e-10, rtol=0)
                np.testing.assert_allclose(replay.qvel, arrays["terminal_qvel"], atol=1e-9, rtol=0)

    def test_reject_bad_force_and_overlap(self):
        e = self.e
        for force in ((0, np.nan, 0), (1, 2)):
            with self.assertRaises(ValueError): e.schedule_push(force)
        with self.assertRaises(ValueError): e.schedule_push(at_s=-1)
        with self.assertRaises(ValueError): e.schedule_push(duration_s=0)
        e.schedule_push(at_s=.1)
        with self.assertRaises(ValueError): e.schedule_push(at_s=.2)


if __name__ == "__main__":
    unittest.main()
