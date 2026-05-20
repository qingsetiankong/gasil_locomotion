from __future__ import annotations

import argparse
import json
import os
import signal
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from numpy_compat import ensure_numpy_legacy_aliases

ensure_numpy_legacy_aliases()
os.environ.setdefault("TORCH_EXTENSIONS_DIR", "/tmp/torch_extensions")

import isaacgym  # noqa: F401
import numpy as np
import torch
from isaacgym import gymapi, gymtorch

from target_pose.replay_pose_csv import (
    CALF_LINK_LENGTH,
    ENV_TO_SDK_JOINT_ORDER,
    HIP_JOINT_INDICES_ENV,
    HIP_TO_THIGH_Y_OFFSET,
    LEG_JOINT_TRIPLES_ENV,
    LEG_LATERAL_SIGNS,
    ReplayLeggedRobot,
    SDK_JOINT_NAMES,
    THIGH_LINK_LENGTH,
    build_replay_env_cfg,
    build_sim_params,
)
from utils import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Open a simple Isaac Gym viewer with a standing Go2 pose, "
            "adjust height, and save the current 12D absolute joint target."
        )
    )
    parser.add_argument(
        "--output-dir",
        default="target_pose/pose",
        help="Directory used for saved 12D absolute joint target .npy files.",
    )
    parser.add_argument(
        "--name",
        default="standing",
        help="Filename prefix for saved poses.",
    )
    parser.add_argument(
        "--skill-name",
        default="standing",
        help="Skill name written into metadata.",
    )
    parser.add_argument(
        "--skill-id",
        type=int,
        default=0,
        help="Skill id written to metadata for the saved target pose.",
    )
    parser.add_argument(
        "--pose-source",
        choices=("start", "default", "file"),
        default="start",
        help="Initial standing pose source. Default: start.",
    )
    parser.add_argument(
        "--pose-file",
        default="",
        help="Optional .npy pose file used when --pose-source file.",
    )
    parser.add_argument(
        "--pose-file-space",
        choices=("absolute", "relative"),
        default="absolute",
        help="Whether a 12D pose file stores absolute or relative joint angles.",
    )
    parser.add_argument(
        "--sim-device",
        type=str,
        default="cuda:0",
        help="Simulation device, e.g. cuda:0 or cpu.",
    )
    parser.add_argument(
        "--use-gpu-pipeline",
        action="store_true",
        help="Enable Isaac Gym GPU tensor pipeline.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1,
        help="Random seed for deterministic setup.",
    )
    parser.add_argument(
        "--camera-follow",
        action="store_true",
        help="Keep the viewer camera following the robot base.",
    )
    parser.add_argument(
        "--base-height-step",
        type=float,
        default=0.01,
        help="Height step in meters for viewer hotkeys. Default 0.01.",
    )
    return parser.parse_args()


class StandingPoseSession:
    def __init__(
        self,
        env: ReplayLeggedRobot,
        args: argparse.Namespace,
        reference_target_env: np.ndarray,
    ) -> None:
        self.env = env
        self.args = args
        self.reference_target_env = np.asarray(reference_target_env, dtype=np.float32).reshape(12)
        self.output_dir = Path(args.output_dir).expanduser().resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.follow_camera = bool(args.camera_follow)
        self.paused = False
        self.stop_requested = False
        self.save_counter = 0
        self._manual_base_height_offset = 0.0
        self._base_height_step = float(max(args.base_height_step, 1.0e-4))
        self._previous_signal_handlers: dict[int, object] = {}
        self._env_ids_int32 = torch.tensor([0], dtype=torch.int32, device=self.env.device)
        self._default_dof_pos = self.env.default_dof_pos[0].detach().cpu().numpy().astype(np.float32)
        self._clip_actions = float(self.env.cfg.normalization.clip_actions)
        self._action_scale = float(self.env.cfg.control.action_scale)
        self._hip_scale_reduction = float(self.env.cfg.control.hip_scale_reduction)

        self._install_signal_handlers()
        self._subscribe_viewer_events()
        self.reset_robot_to_target()
        self._print_controls()
        self._log_pose("Initial")

    def _install_signal_handlers(self) -> None:
        for sig in (signal.SIGINT, signal.SIGTERM):
            self._previous_signal_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, self._handle_termination_signal)

    def restore_signal_handlers(self) -> None:
        for sig, previous_handler in self._previous_signal_handlers.items():
            signal.signal(sig, previous_handler)
        self._previous_signal_handlers.clear()

    def _handle_termination_signal(self, signum, _frame) -> None:
        self.stop_requested = True
        signal_name = signal.Signals(signum).name
        print(f"\n[INFO] Received {signal_name}, shutting down viewer...")
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(130)

    def _subscribe_viewer_events(self) -> None:
        viewer = self.env.viewer
        self.env.gym.subscribe_viewer_keyboard_event(viewer, gymapi.KEY_P, "save_pose")
        self.env.gym.subscribe_viewer_keyboard_event(viewer, gymapi.KEY_U, "base_height_up")
        self.env.gym.subscribe_viewer_keyboard_event(viewer, gymapi.KEY_J, "base_height_down")
        self.env.gym.subscribe_viewer_keyboard_event(viewer, gymapi.KEY_H, "base_height_reset")
        self.env.gym.subscribe_viewer_keyboard_event(viewer, gymapi.KEY_R, "reset_pose")

    def _print_controls(self) -> None:
        print("[INFO] Standing pose controls:")
        print(f"  U     : raise target height by {self._base_height_step:.4f} m")
        print(f"  J     : lower target height by {self._base_height_step:.4f} m")
        print("  H     : reset manual height offset")
        print("  P     : save current absolute target pose")
        print("  R     : reset robot to current standing target")
        print("  Space : pause / resume simulation")
        print("  Esc   : quit")

    def _reference_root_height(self) -> float:
        return float((self.env.base_init_state[2] + self.env.env_origins[0, 2]).item())

    def _compute_foot_position_in_hip_frame(
        self,
        leg_joint_angles: np.ndarray,
        lateral_sign: float,
    ) -> np.ndarray:
        hip_angle, thigh_angle, calf_angle = [float(value) for value in leg_joint_angles]
        thigh_vector = np.asarray(
            [
                -THIGH_LINK_LENGTH * np.sin(thigh_angle),
                0.0,
                -THIGH_LINK_LENGTH * np.cos(thigh_angle),
            ],
            dtype=np.float32,
        )
        calf_vector = np.asarray(
            [
                -CALF_LINK_LENGTH * np.sin(thigh_angle + calf_angle),
                0.0,
                -CALF_LINK_LENGTH * np.cos(thigh_angle + calf_angle),
            ],
            dtype=np.float32,
        )
        pre_hip_roll = np.asarray(
            [0.0, float(lateral_sign) * HIP_TO_THIGH_Y_OFFSET, 0.0],
            dtype=np.float32,
        ) + thigh_vector + calf_vector
        cos_hip = float(np.cos(hip_angle))
        sin_hip = float(np.sin(hip_angle))
        return np.asarray(
            [
                pre_hip_roll[0],
                cos_hip * pre_hip_roll[1] - sin_hip * pre_hip_roll[2],
                sin_hip * pre_hip_roll[1] + cos_hip * pre_hip_roll[2],
            ],
            dtype=np.float32,
        )

    def _solve_leg_ik_from_foot_position(
        self,
        foot_position_in_hip: np.ndarray,
        lateral_sign: float,
        leg_indices: tuple[int, int, int],
        reference_leg_angles: np.ndarray,
    ) -> np.ndarray:
        x_pos, y_pos, z_pos = [float(value) for value in foot_position_in_hip]
        yz_radius = float(np.hypot(y_pos, z_pos))
        yz_radius = max(yz_radius, HIP_TO_THIGH_Y_OFFSET + 1.0e-6)
        z_projected = -float(np.sqrt(max(yz_radius * yz_radius - HIP_TO_THIGH_Y_OFFSET * HIP_TO_THIGH_Y_OFFSET, 0.0)))
        hip_angle = float(np.arctan2(z_pos, y_pos) - np.arctan2(z_projected, float(lateral_sign) * HIP_TO_THIGH_Y_OFFSET))

        planar_x = -z_projected
        planar_y = -x_pos
        planar_reach = float(np.hypot(planar_x, planar_y))
        min_reach = abs(THIGH_LINK_LENGTH - CALF_LINK_LENGTH) + 1.0e-6
        max_reach = THIGH_LINK_LENGTH + CALF_LINK_LENGTH - 1.0e-6
        clipped_planar_reach = float(np.clip(planar_reach, min_reach, max_reach))
        if planar_reach > 1.0e-8 and abs(clipped_planar_reach - planar_reach) > 1.0e-8:
            scale = clipped_planar_reach / planar_reach
            planar_x *= scale
            planar_y *= scale
        elif planar_reach <= 1.0e-8:
            planar_x = clipped_planar_reach
            planar_y = 0.0

        cosine_calf = (
            planar_x * planar_x
            + planar_y * planar_y
            - THIGH_LINK_LENGTH * THIGH_LINK_LENGTH
            - CALF_LINK_LENGTH * CALF_LINK_LENGTH
        ) / (2.0 * THIGH_LINK_LENGTH * CALF_LINK_LENGTH)
        cosine_calf = float(np.clip(cosine_calf, -1.0, 1.0))
        calf_candidates = (-float(np.arccos(cosine_calf)), float(np.arccos(cosine_calf)))

        dof_limits = self.env.dof_pos_limits[list(leg_indices)].detach().cpu().numpy().astype(np.float32)
        best_solution = None
        best_score = float("inf")
        for calf_angle in calf_candidates:
            thigh_angle = float(
                np.arctan2(planar_y, planar_x)
                - np.arctan2(
                    CALF_LINK_LENGTH * np.sin(calf_angle),
                    THIGH_LINK_LENGTH + CALF_LINK_LENGTH * np.cos(calf_angle),
                )
            )
            candidate = np.asarray([hip_angle, thigh_angle, calf_angle], dtype=np.float32)
            violation = 0.0
            for local_idx in range(3):
                lower, upper = float(dof_limits[local_idx, 0]), float(dof_limits[local_idx, 1])
                violation += max(lower - float(candidate[local_idx]), 0.0)
                violation += max(float(candidate[local_idx]) - upper, 0.0)
            score = float(np.abs(candidate - reference_leg_angles).sum()) + 1000.0 * violation
            if score < best_score:
                best_score = score
                best_solution = candidate

        if best_solution is None:
            best_solution = reference_leg_angles.astype(np.float32, copy=True)

        return np.clip(best_solution, dof_limits[:, 0], dof_limits[:, 1]).astype(np.float32)

    def current_target_env(self) -> np.ndarray:
        if abs(self._manual_base_height_offset) <= 1.0e-8:
            return self.reference_target_env.astype(np.float32, copy=True)
        adjusted_target = self.reference_target_env.astype(np.float32, copy=True)
        base_frame_delta = np.asarray([0.0, 0.0, -float(self._manual_base_height_offset)], dtype=np.float32)
        for leg_indices, lateral_sign in zip(LEG_JOINT_TRIPLES_ENV, LEG_LATERAL_SIGNS):
            leg_angles = adjusted_target[list(leg_indices)].astype(np.float32, copy=True)
            desired_foot_position = self._compute_foot_position_in_hip_frame(
                leg_joint_angles=leg_angles,
                lateral_sign=lateral_sign,
            ) + base_frame_delta
            adjusted_target[list(leg_indices)] = self._solve_leg_ik_from_foot_position(
                foot_position_in_hip=desired_foot_position,
                lateral_sign=lateral_sign,
                leg_indices=leg_indices,
                reference_leg_angles=leg_angles,
            )
        return adjusted_target

    def current_action_env(self) -> np.ndarray:
        target_env = self.current_target_env()
        delta = target_env - self._default_dof_pos
        action = delta / self._action_scale
        action[HIP_JOINT_INDICES_ENV] /= self._hip_scale_reduction
        return np.clip(action, -self._clip_actions, self._clip_actions).astype(np.float32)

    def current_action_tensor(self) -> torch.Tensor:
        action = np.zeros((1, self.env.num_actions), dtype=np.float32)
        action[0, :12] = self.current_action_env()
        return torch.as_tensor(action, device=self.env.device, dtype=torch.float32)

    def refresh_buffers(self) -> None:
        self.env.gym.refresh_dof_state_tensor(self.env.sim)
        self.env.gym.refresh_actor_root_state_tensor(self.env.sim)
        self.env.base_quat[:] = self.env.root_states[:, 3:7]
        self.env.base_lin_vel[:] = torch.zeros_like(self.env.base_lin_vel)
        self.env.base_ang_vel[:] = torch.zeros_like(self.env.base_ang_vel)
        self.env.projected_gravity[:] = torch.zeros_like(self.env.projected_gravity)

    def reset_robot_to_target(self) -> None:
        target_env = self.current_target_env()
        current_action = self.current_action_env()

        self.env.root_states[0] = self.env.base_init_state
        self.env.root_states[0, :3] += self.env.env_origins[0]
        self.env.root_states[0, 2] += float(self._manual_base_height_offset)
        self.env.root_states[0, 7:13] = 0.0
        self.env.dof_pos[0] = torch.as_tensor(target_env, device=self.env.device, dtype=torch.float32)
        self.env.dof_vel[0] = 0.0
        self.env.actions[0] = torch.as_tensor(current_action, device=self.env.device, dtype=torch.float32)
        self.env.last_actions[0] = self.env.actions[0]
        self.env.last_dof_vel[0] = 0.0
        self.env.last_torques[0] = 0.0
        self.env.last_root_vel[0] = 0.0
        self.env.commands[0] = 0.0
        self.env.lag_buffer[0] = 0.0
        self.env.phase[0] = 0.0
        self.env.phase_time[0] = 0.0
        self.env.action_history_buf[0] = 0.0
        if self.env.obs_history_buf is not None:
            self.env.obs_history_buf[0] = 0.0

        self.env.gym.set_actor_root_state_tensor(self.env.sim, gymtorch.unwrap_tensor(self.env.root_states))
        self.env.gym.set_dof_state_tensor_indexed(
            self.env.sim,
            gymtorch.unwrap_tensor(self.env.dof_state),
            gymtorch.unwrap_tensor(self._env_ids_int32),
            1,
        )
        self.refresh_buffers()

    def step_simulation(self) -> None:
        self.env.actions[:] = self.current_action_tensor()
        for _ in range(self.env.cfg.control.decimation):
            self.env.torques = self.env._compute_torques(self.env.actions).view(self.env.torques.shape)
            self.env.gym.set_dof_actuation_force_tensor(
                self.env.sim,
                gymtorch.unwrap_tensor(self.env.torques),
            )
            self.env.gym.simulate(self.env.sim)
            if self.env.device == "cpu":
                self.env.gym.fetch_results(self.env.sim, True)
            self.env.gym.refresh_dof_state_tensor(self.env.sim)

        if self.env.device != "cpu":
            self.env.gym.fetch_results(self.env.sim, True)
        self.refresh_buffers()
        self.env.last_actions[:] = self.env.actions[:]
        self.env.last_dof_vel[:] = self.env.dof_vel[:]
        self.env.last_torques[:] = self.env.torques[:]
        self.env.last_root_vel[:] = self.env.root_states[:, 7:13]

    def get_base_height(self) -> float:
        return float(self.env._get_base_heights()[0].item())

    def get_sim_joint_abs_env(self) -> np.ndarray:
        return self.env.dof_pos[0].detach().cpu().numpy().astype(np.float32).copy()

    def update_camera(self) -> None:
        if not self.follow_camera:
            return
        base = self.env.root_states[0, :3].detach().cpu().numpy()
        camera_position = [float(base[0] + 2.0), float(base[1] - 2.0), float(base[2] + 1.0)]
        camera_target = [float(base[0]), float(base[1]), float(base[2] + 0.15)]
        self.env.set_camera(camera_position, camera_target)

    def _log_pose(self, prefix: str) -> None:
        print(
            f"[{prefix}] base_height={self.get_base_height():.4f} "
            f"offset={self._manual_base_height_offset:+.4f}"
        )

    def adjust_base_height(self, delta: float) -> None:
        self._manual_base_height_offset += float(delta)
        self.reset_robot_to_target()
        self._log_pose("Adjust")

    def reset_manual_base_height(self) -> None:
        self._manual_base_height_offset = 0.0
        self.reset_robot_to_target()
        self._log_pose("ResetHeight")

    def save_current_pose(self) -> None:
        self.save_counter += 1
        base_height = self.get_base_height()
        sim_joint_abs_env = self.get_sim_joint_abs_env()
        sim_joint_abs_sdk = sim_joint_abs_env[ENV_TO_SDK_JOINT_ORDER]
        target_joint_pose = sim_joint_abs_env.astype(np.float32)

        tag = f"{self.args.name}_save_{self.save_counter:03d}"
        npy_path = self.output_dir / f"{tag}_target_joint_abs.npy"
        meta_path = self.output_dir / f"{tag}_meta.json"
        np.save(npy_path, target_joint_pose.reshape(1, -1).astype(np.float32))

        meta = {
            "skill_name": str(self.args.skill_name),
            "skill_id": int(self.args.skill_id),
            "pose_source": str(self.args.pose_source),
            "pose_file": str(Path(self.args.pose_file).expanduser().resolve()) if self.args.pose_file else "",
            "pose_file_space": str(self.args.pose_file_space),
            "base_height": float(base_height),
            "manual_base_height_offset": float(self._manual_base_height_offset),
            "root_state_z": float(self.env.root_states[0, 2].item()),
            "joint_names_sdk": list(SDK_JOINT_NAMES),
            "target_joint_abs_env": sim_joint_abs_env.round(6).tolist(),
            "target_joint_abs_sdk": sim_joint_abs_sdk.round(6).tolist(),
            "target_pose_dim": int(target_joint_pose.shape[0]),
        }
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[SAVE] target_joint_abs: {npy_path}")
        print(f"[SAVE] meta: {meta_path}")
        self._log_pose("Saved")

    def handle_viewer_events(self) -> bool:
        if self.env.gym.query_viewer_has_closed(self.env.viewer):
            return False
        for evt in self.env.gym.query_viewer_action_events(self.env.viewer):
            if evt.value <= 0:
                continue
            if evt.action == "QUIT":
                return False
            if evt.action == "pause":
                self.paused = not self.paused
                print(f"[INFO] paused={self.paused}")
            elif evt.action == "save_pose":
                self.save_current_pose()
            elif evt.action == "base_height_up":
                self.adjust_base_height(self._base_height_step)
            elif evt.action == "base_height_down":
                self.adjust_base_height(-self._base_height_step)
            elif evt.action == "base_height_reset":
                self.reset_manual_base_height()
            elif evt.action == "reset_pose":
                self.reset_robot_to_target()
                self._log_pose("ResetPose")
        return True

    def draw_viewer(self) -> None:
        self.update_camera()
        self.env.gym.step_graphics(self.env.sim)
        self.env.gym.draw_viewer(self.env.viewer, self.env.sim, True)
        self.env.gym.sync_frame_time(self.env.sim)

    def run(self) -> None:
        while not self.stop_requested:
            if not self.handle_viewer_events():
                break
            if not self.paused:
                self.step_simulation()
            self.env.gym.poll_viewer_events(self.env.viewer)
            self.draw_viewer()


def load_reference_target_env(
    env: ReplayLeggedRobot,
    args: argparse.Namespace,
) -> np.ndarray:
    if args.pose_source == "default":
        return env.default_dof_pos[0].detach().cpu().numpy().astype(np.float32)
    if args.pose_source == "start":
        return env.default_start_pos[0].detach().cpu().numpy().astype(np.float32)
    if not args.pose_file:
        raise ValueError("--pose-file is required when --pose-source file")

    pose_path = Path(args.pose_file).expanduser().resolve()
    pose = np.load(pose_path).astype(np.float32).reshape(-1)
    if pose.shape[0] == 14:
        pose = pose[1:13]
    if pose.shape[0] != 12:
        raise ValueError(f"Expected pose file to contain 12D or 14D pose, got shape {pose.shape}")
    if args.pose_file_space == "relative":
        pose = pose + env.default_dof_pos[0].detach().cpu().numpy().astype(np.float32)
    return pose.astype(np.float32)


def main() -> None:
    args = parse_args()
    env_cfg = build_replay_env_cfg()
    env_cfg.seed = int(args.seed)
    set_seed(env_cfg.seed)
    sim_params = build_sim_params(
        env_cfg=env_cfg,
        sim_device=args.sim_device,
        use_gpu_pipeline=bool(args.use_gpu_pipeline),
    )

    env: ReplayLeggedRobot | None = None
    session: StandingPoseSession | None = None
    try:
        env = ReplayLeggedRobot(
            cfg=env_cfg,
            sim_params=sim_params,
            physics_engine=gymapi.SIM_PHYSX,
            sim_device=args.sim_device,
            headless=False,
        )
        reference_target_env = load_reference_target_env(env=env, args=args)
        session = StandingPoseSession(
            env=env,
            args=args,
            reference_target_env=reference_target_env,
        )
        session.run()
    except KeyboardInterrupt:
        print("\n[INFO] KeyboardInterrupt received, exiting pose viewer...")
    finally:
        if session is not None:
            session.restore_signal_handlers()
        if env is not None:
            if env.viewer is not None:
                env.gym.destroy_viewer(env.viewer)
            if env.sim is not None:
                env.gym.destroy_sim(env.sim)


if __name__ == "__main__":
    main()
