from __future__ import annotations

import argparse
import csv
import json
import os
import signal
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from numpy_compat import ensure_numpy_legacy_aliases

ensure_numpy_legacy_aliases()
os.environ.setdefault("TORCH_EXTENSIONS_DIR", "/tmp/torch_extensions")

import isaacgym  # noqa: F401
import numpy as np
import torch
from isaacgym import gymapi, gymtorch, gymutil
from isaacgym.torch_utils import get_axis_params, quat_rotate_inverse, to_torch

from configs import Go2PureCfg
from envs.legged_robot import LeggedRobot
from utils import class_to_dict, parse_sim_params, set_seed


CSV_JOINT_COLUMNS = (
    "FR_hip_joint_q",
    "FR_thigh_joint_q",
    "FR_calf_joint_q",
    "FL_hip_joint_q",
    "FL_thigh_joint_q",
    "FL_calf_joint_q",
    "RR_hip_joint_q",
    "RR_thigh_joint_q",
    "RR_calf_joint_q",
    "RL_hip_joint_q",
    "RL_thigh_joint_q",
    "RL_calf_joint_q",
)
SDK_JOINT_NAMES = (
    "FR_hip_joint",
    "FR_thigh_joint",
    "FR_calf_joint",
    "FL_hip_joint",
    "FL_thigh_joint",
    "FL_calf_joint",
    "RR_hip_joint",
    "RR_thigh_joint",
    "RR_calf_joint",
    "RL_hip_joint",
    "RL_thigh_joint",
    "RL_calf_joint",
)
SDK_TO_ENV_JOINT_ORDER = np.asarray([3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8], dtype=np.int64)
ENV_TO_SDK_JOINT_ORDER = np.argsort(SDK_TO_ENV_JOINT_ORDER)
HIP_JOINT_INDICES_ENV = np.asarray([0, 3, 6, 9], dtype=np.int64)
ENV_JOINT_NAMES = tuple(SDK_JOINT_NAMES[index] for index in SDK_TO_ENV_JOINT_ORDER.tolist())
LEG_JOINT_TRIPLES_ENV = (
    (0, 1, 2),
    (3, 4, 5),
    (6, 7, 8),
    (9, 10, 11),
)
LEG_LATERAL_SIGNS = (1.0, -1.0, 1.0, -1.0)
HIP_TO_THIGH_Y_OFFSET = 0.0955
THIGH_LINK_LENGTH = 0.213
CALF_LINK_LENGTH = 0.213


@dataclass
class CsvPoseSequence:
    joint_pos_sdk: np.ndarray
    row_numbers: np.ndarray
    stamps: np.ndarray | None
    robot_ticks: np.ndarray | None

    @property
    def num_frames(self) -> int:
        return int(self.joint_pos_sdk.shape[0])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Replay Go2 joint targets from a CSV or NPZ in Isaac Gym and save the "
            "currently displayed frame for SIL pose extraction."
        )
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Source CSV or NPZ path. If a CSV has a sibling NPZ, replay will prefer NPZ joint_pos.",
    )
    parser.add_argument(
        "--output-dir",
        default="target_pose/saved_csv_frames",
        help="Directory for saved frame files.",
    )
    parser.add_argument(
        "--frame-stride",
        type=int,
        default=10,
        help="Replay every N-th CSV row. Default 10 matches ~500 Hz CSV to 50 Hz control.",
    )
    parser.add_argument(
        "--start-frame",
        type=int,
        default=0,
        help="Raw CSV row index to start from.",
    )
    parser.add_argument(
        "--initial-frame",
        type=int,
        default=0,
        help="Replay-frame index after stride to show first.",
    )
    parser.add_argument(
        "--skill-name",
        default="",
        help="Optional skill name stored in saved metadata.",
    )
    parser.add_argument(
        "--skill-id",
        type=int,
        default=0,
        help="Skill id stored in saved target_pose arrays.",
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
        help=(
            "Enable Isaac Gym GPU tensor pipeline. "
            "Disabled by default in this replay tool because CPU pipeline is more stable for interactive pose playback."
        ),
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
        help="Manual base-height increment in meters for viewer hotkeys. Default 0.01.",
    )
    parser.add_argument(
        "--no-loop",
        dest="loop",
        action="store_false",
        help="Clamp at the last replay frame instead of looping.",
    )
    parser.set_defaults(loop=True)
    return parser.parse_args()


def _build_sample_indices(num_frames: int, frame_stride: int, start_frame: int) -> np.ndarray:
    stride = max(int(frame_stride), 1)
    start = max(int(start_frame), 0)
    if start >= num_frames:
        return np.zeros((0,), dtype=np.int64)
    return np.arange(start, num_frames, stride, dtype=np.int64)


def load_npz_pose_sequence(npz_path: Path, frame_stride: int, start_frame: int) -> CsvPoseSequence:
    data = np.load(npz_path, allow_pickle=False)
    if "joint_pos" not in data:
        raise KeyError(f"NPZ missing joint_pos: {npz_path}")

    joint_pos_sdk = np.asarray(data["joint_pos"], dtype=np.float32)
    if joint_pos_sdk.ndim != 2 or joint_pos_sdk.shape[1] != 12:
        raise ValueError(f"Expected joint_pos shape [N, 12], got {joint_pos_sdk.shape}")

    indices = _build_sample_indices(
        num_frames=int(joint_pos_sdk.shape[0]),
        frame_stride=frame_stride,
        start_frame=start_frame,
    )
    if indices.size == 0:
        raise ValueError("No replay frames were loaded from the NPZ.")

    timestamps = None
    if "timestamps" in data:
        timestamps = np.asarray(data["timestamps"], dtype=np.float64)[indices]

    robot_ticks = None
    if "robot_tick" in data:
        robot_ticks = np.asarray(data["robot_tick"], dtype=np.int64)[indices]

    return CsvPoseSequence(
        joint_pos_sdk=joint_pos_sdk[indices].astype(np.float32),
        row_numbers=indices.astype(np.int64),
        stamps=timestamps,
        robot_ticks=robot_ticks,
    )


def load_csv_pose_sequence(csv_path: Path, frame_stride: int, start_frame: int) -> CsvPoseSequence:
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        column_index = {name: idx for idx, name in enumerate(header)}
        missing = [name for name in CSV_JOINT_COLUMNS if name not in column_index]
        if missing:
            raise KeyError(f"Missing joint columns in CSV: {missing}")

        stamp_idx = column_index.get("stamp")
        robot_tick_idx = column_index.get("robot_tick")

        joint_rows: list[list[float]] = []
        row_numbers: list[int] = []
        stamps: list[float] = []
        robot_ticks: list[int] = []
        stride = max(int(frame_stride), 1)
        start = max(int(start_frame), 0)

        for raw_row_index, row in enumerate(reader):
            if raw_row_index < start:
                continue
            if (raw_row_index - start) % stride != 0:
                continue
            joint_rows.append([float(row[column_index[name]]) for name in CSV_JOINT_COLUMNS])
            row_numbers.append(raw_row_index)
            if stamp_idx is not None:
                stamps.append(float(row[stamp_idx]))
            if robot_tick_idx is not None:
                robot_ticks.append(int(float(row[robot_tick_idx])))

    if not joint_rows:
        raise ValueError("No replay frames were loaded from the CSV.")

    return CsvPoseSequence(
        joint_pos_sdk=np.asarray(joint_rows, dtype=np.float32),
        row_numbers=np.asarray(row_numbers, dtype=np.int64),
        stamps=np.asarray(stamps, dtype=np.float64) if stamps else None,
        robot_ticks=np.asarray(robot_ticks, dtype=np.int64) if robot_ticks else None,
    )


def load_pose_sequence(source_path: Path, frame_stride: int, start_frame: int) -> CsvPoseSequence:
    suffix = source_path.suffix.lower()
    if suffix == ".npz":
        print(f"[INFO] Using NPZ joint positions from {source_path}")
        return load_npz_pose_sequence(
            npz_path=source_path,
            frame_stride=frame_stride,
            start_frame=start_frame,
        )

    if suffix == ".csv":
        sibling_npz = source_path.with_suffix(".npz")
        if sibling_npz.exists():
            print(
                "[INFO] Detected sibling NPZ and using it for replay joint angles, "
                f"because CSV joint columns in this pose export may be misaligned: {sibling_npz}"
            )
            return load_npz_pose_sequence(
                npz_path=sibling_npz,
                frame_stride=frame_stride,
                start_frame=start_frame,
            )
        print(f"[INFO] No sibling NPZ found, falling back to CSV joint columns from {source_path}")
        return load_csv_pose_sequence(
            csv_path=source_path,
            frame_stride=frame_stride,
            start_frame=start_frame,
        )

    raise ValueError(f"Unsupported input suffix: {source_path.suffix}")


def build_replay_env_cfg() -> Go2PureCfg:
    env_cfg = Go2PureCfg()
    env_cfg.env.num_envs = 1
    env_cfg.env.episode_length_s = 1.0e9
    env_cfg.terrain.mesh_type = "plane"
    env_cfg.terrain.curriculum = False
    env_cfg.terrain.measure_heights = False
    env_cfg.commands.curriculum = False
    env_cfg.noise.add_noise = False
    env_cfg.domain_rand.randomize_friction = False
    env_cfg.domain_rand.randomize_restitution = False
    env_cfg.domain_rand.randomize_base_mass = False
    env_cfg.domain_rand.randomize_base_com = False
    env_cfg.domain_rand.push_robots = False
    env_cfg.domain_rand.randomize_motor = False
    env_cfg.domain_rand.randomize_kpkd = False
    env_cfg.domain_rand.randomize_lag_timesteps = False
    env_cfg.viewer.pos = [2.2, -2.2, 1.2]
    env_cfg.viewer.lookat = [0.0, 0.0, 0.35]
    return env_cfg


def build_sim_params(env_cfg: Go2PureCfg, sim_device: str, use_gpu_pipeline: bool):
    sim_device_type, _ = gymutil.parse_device_str(sim_device)
    use_gpu = sim_device_type == "cuda"
    args = SimpleNamespace(
        physics_engine=gymapi.SIM_PHYSX,
        device=sim_device_type,
        use_gpu=use_gpu,
        subscenes=1,
        use_gpu_pipeline=bool(use_gpu and use_gpu_pipeline),
        num_threads=0,
    )
    return parse_sim_params(args, {"sim": class_to_dict(env_cfg.sim)})


class ReplayLeggedRobot(LeggedRobot):
    def _init_buffers(self):
        actor_root_state = self.gym.acquire_actor_root_state_tensor(self.sim)
        dof_state_tensor = self.gym.acquire_dof_state_tensor(self.sim)

        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_actor_root_state_tensor(self.sim)

        self.root_states = gymtorch.wrap_tensor(actor_root_state)
        self.dof_state = gymtorch.wrap_tensor(dof_state_tensor)
        self.dof_pos = self.dof_state.view(self.num_envs, self.num_dof, 2)[..., 0]
        self.dof_vel = self.dof_state.view(self.num_envs, self.num_dof, 2)[..., 1]
        self.base_quat = self.root_states[:, 3:7]

        self.common_step_counter = 0
        self.extras = {}
        self.gravity_vec = to_torch(
            get_axis_params(-1.0, self.up_axis_idx),
            device=self.device,
        ).repeat((self.num_envs, 1))
        self.forward_vec = to_torch([1.0, 0.0, 0.0], device=self.device).repeat((self.num_envs, 1))
        self.torques = torch.zeros(
            self.num_envs,
            self.num_actions,
            dtype=torch.float,
            device=self.device,
            requires_grad=False,
        )
        self.p_gains = torch.zeros(self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.d_gains = torch.zeros(self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.actions = torch.zeros(
            self.num_envs,
            self.num_actions,
            dtype=torch.float,
            device=self.device,
            requires_grad=False,
        )
        self.last_actions = torch.zeros_like(self.actions)
        self.last_dof_vel = torch.zeros_like(self.dof_vel)
        self.last_torques = torch.zeros_like(self.torques)
        self.last_root_vel = torch.zeros_like(self.root_states[:, 7:13])

        str_rng = self.cfg.domain_rand.motor_strength_range
        kp_str_rng = self.cfg.domain_rand.kp_range
        kd_str_rng = self.cfg.domain_rand.kd_range
        self.motor_strength = (
            (str_rng[1] - str_rng[0])
            * torch.rand(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
            + str_rng[0]
        )
        self.kp_factor = (
            (kp_str_rng[1] - kp_str_rng[0])
            * torch.rand(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
            + kp_str_rng[0]
        )
        self.kd_factor = (
            (kd_str_rng[1] - kd_str_rng[0])
            * torch.rand(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
            + kd_str_rng[0]
        )

        self.contact_forces = torch.zeros(
            self.num_envs,
            self.num_bodies,
            3,
            dtype=torch.float,
            device=self.device,
            requires_grad=False,
        )
        self.force_sensor_tensor = torch.zeros(
            self.num_envs,
            4,
            6,
            dtype=torch.float,
            device=self.device,
            requires_grad=False,
        )
        self.feet_pos = torch.zeros(
            self.num_envs,
            len(self.feet_indices),
            3,
            dtype=torch.float,
            device=self.device,
            requires_grad=False,
        )
        self.feet_vel = torch.zeros_like(self.feet_pos)
        self.feet_air_time = torch.zeros(
            self.num_envs,
            len(self.feet_indices),
            dtype=torch.float,
            device=self.device,
            requires_grad=False,
        )
        self.last_contacts = torch.zeros(
            self.num_envs,
            len(self.feet_indices),
            dtype=torch.bool,
            device=self.device,
            requires_grad=False,
        )

        self.obs_history_buf = None
        if self.cfg.env.history_encoding:
            self.obs_history_buf = torch.zeros(
                self.num_envs,
                self.cfg.env.history_len,
                self.cfg.env.n_proprio,
                device=self.device,
                dtype=torch.float,
            )
        self.action_history_buf = torch.zeros(
            self.num_envs,
            self.cfg.env.history_len,
            self.num_dofs,
            device=self.device,
            dtype=torch.float,
        )

        self.commands = torch.zeros(
            self.num_envs,
            self.cfg.commands.num_commands,
            dtype=torch.float,
            device=self.device,
            requires_grad=False,
        )
        self.commands_scale = torch.tensor(
            [self.obs_scales.lin_vel, self.obs_scales.lin_vel, self.obs_scales.ang_vel],
            device=self.device,
            requires_grad=False,
        )
        self.base_lin_vel = quat_rotate_inverse(self.base_quat, self.root_states[:, 7:10])
        self.base_ang_vel = quat_rotate_inverse(self.base_quat, self.root_states[:, 10:13])
        self.projected_gravity = quat_rotate_inverse(self.base_quat, self.gravity_vec)

        self.base_height_points = torch.zeros(
            self.num_envs,
            1,
            3,
            device=self.device,
            requires_grad=False,
        )
        self.num_base_height_points = 1
        self.measured_heights = 0
        self.feet_heights = 0
        self.feet_local_heights = torch.zeros(
            self.num_envs,
            12,
            dtype=torch.float,
            device=self.device,
            requires_grad=False,
        )

        self.default_dof_pos = torch.zeros(self.num_dof, dtype=torch.float, device=self.device, requires_grad=False)
        self.default_start_pos = torch.zeros(self.num_dof, dtype=torch.float, device=self.device, requires_grad=False)
        for i in range(self.num_dofs):
            name = self.dof_names[i]
            angle = self.cfg.init_state.default_joint_angles[name]
            start_angle = self.cfg.init_state.start_joint_angles[name]
            self.default_dof_pos[i] = angle
            self.default_start_pos[i] = start_angle

            found = False
            for dof_name in self.cfg.control.stiffness.keys():
                if dof_name in name:
                    self.p_gains[i] = self.cfg.control.stiffness[dof_name]
                    self.d_gains[i] = self.cfg.control.damping[dof_name]
                    found = True
            if not found:
                self.p_gains[i] = 0.0
                self.d_gains[i] = 0.0

        self.default_dof_pos = self.default_dof_pos.unsqueeze(0)
        self.default_start_pos = self.default_start_pos.unsqueeze(0)

        if self.cfg.depth.use_camera:
            self.depth_buffer = torch.zeros(
                self.num_envs,
                self.cfg.depth.buffer_len,
                self.cfg.depth.resized[1],
                self.cfg.depth.resized[0],
                device=self.device,
            )

        self.lag_buffer = torch.zeros(
            self.num_envs,
            self.cfg.domain_rand.lag_timesteps,
            self.num_actions,
            device=self.device,
            requires_grad=False,
        )
        self.phase = torch.zeros(self.num_envs, 4, dtype=torch.float, device=self.device, requires_grad=False)
        self.phase_time = torch.zeros(self.num_envs, 4, dtype=torch.float, device=self.device, requires_grad=False)
        self.frequency = 2.0
        self.trot_gait = torch.zeros(1, 4, dtype=torch.float, device=self.device, requires_grad=False)
        self.trot_gait[:, 0] = torch.pi
        self.trot_gait[:, -1] = torch.pi
        self.trot_pattern1 = torch.tensor(
            [1.0, 0.0, 0.0, 1.0],
            dtype=torch.float,
            device=self.device,
            requires_grad=False,
        ).view(1, -1)
        self.trot_pattern2 = torch.tensor(
            [0.0, 1.0, 1.0, 0.0],
            dtype=torch.float,
            device=self.device,
            requires_grad=False,
        ).view(1, -1)


class CsvPoseReplaySession:
    def __init__(self, env: LeggedRobot, sequence: CsvPoseSequence, args: argparse.Namespace):
        self.env = env
        self.sequence = sequence
        self.args = args
        self.output_dir = Path(args.output_dir).expanduser().resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.current_index = int(np.clip(args.initial_frame, 0, sequence.num_frames - 1))
        self.pending_index = self.current_index
        self.paused = False
        self.follow_camera = bool(args.camera_follow)
        self.save_counter = 0
        self.stop_requested = False
        self._interrupt_count = 0
        self._previous_signal_handlers: dict[int, object] = {}
        self._env_ids_int32 = torch.tensor([0], dtype=torch.int32, device=self.env.device)
        self._default_dof_pos = self.env.default_dof_pos[0].detach().cpu().numpy().astype(np.float32)
        self._clip_actions = float(self.env.cfg.normalization.clip_actions)
        self._action_scale = float(self.env.cfg.control.action_scale)
        self._hip_scale_reduction = float(self.env.cfg.control.hip_scale_reduction)
        self._base_height_step = float(max(args.base_height_step, 1.0e-4))
        self._manual_base_height_offset = 0.0

        self._install_signal_handlers()
        self._subscribe_viewer_events()
        self.reset_robot_to_current_frame()
        self._print_controls()
        self._log_current_frame("Initial")

    def _install_signal_handlers(self) -> None:
        for sig in (signal.SIGINT, signal.SIGTERM):
            self._previous_signal_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, self._handle_termination_signal)

    def restore_signal_handlers(self) -> None:
        for sig, previous_handler in self._previous_signal_handlers.items():
            signal.signal(sig, previous_handler)
        self._previous_signal_handlers.clear()

    def _handle_termination_signal(self, signum, _frame) -> None:
        self._interrupt_count += 1
        self.stop_requested = True
        self.paused = False
        signal_name = signal.Signals(signum).name
        print(f"\n[INFO] Received {signal_name}, forcing replay shutdown...")
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(130)

    def _subscribe_viewer_events(self) -> None:
        viewer = self.env.viewer
        self.env.gym.subscribe_viewer_keyboard_event(viewer, gymapi.KEY_P, "save_frame")
        self.env.gym.subscribe_viewer_keyboard_event(viewer, gymapi.KEY_X, "prev_frame")
        self.env.gym.subscribe_viewer_keyboard_event(viewer, gymapi.KEY_C, "next_frame")
        self.env.gym.subscribe_viewer_keyboard_event(viewer, gymapi.KEY_R, "reset_robot")
        self.env.gym.subscribe_viewer_keyboard_event(viewer, gymapi.KEY_U, "base_height_up")
        self.env.gym.subscribe_viewer_keyboard_event(viewer, gymapi.KEY_J, "base_height_down")
        self.env.gym.subscribe_viewer_keyboard_event(viewer, gymapi.KEY_H, "base_height_reset")

    def _print_controls(self) -> None:
        print("[INFO] Replay controls:")
        print("  Space : pause / resume")
        print("  X     : previous replay frame (paused only)")
        print("  C     : next replay frame (paused only)")
        print(f"  U     : raise base height by {self._base_height_step:.4f} m (paused only)")
        print(f"  J     : lower base height by {self._base_height_step:.4f} m (paused only)")
        print("  H     : reset manual base-height offset (paused only)")
        print("  P     : save current frame")
        print("  R     : reset robot to current CSV frame")
        print("  Esc   : quit")

    @property
    def current_row_number(self) -> int:
        return int(self.sequence.row_numbers[self.current_index])

    def _normalize_index(self, index: int | None) -> int:
        return self.current_index if index is None else int(index)

    def _reference_target_sdk(self, index: int | None = None) -> np.ndarray:
        normalized = self._normalize_index(index)
        return self.sequence.joint_pos_sdk[normalized].astype(np.float32, copy=True)

    def _reference_target_env(self, index: int | None = None) -> np.ndarray:
        return self._reference_target_sdk(index=index)[SDK_TO_ENV_JOINT_ORDER]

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

    def _adjust_target_env_for_height(self, target_env: np.ndarray) -> np.ndarray:
        if abs(self._manual_base_height_offset) <= 1.0e-8:
            return target_env.astype(np.float32, copy=True)
        adjusted_target = target_env.astype(np.float32, copy=True)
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

    def current_target_env(self, index: int | None = None) -> np.ndarray:
        return self._adjust_target_env_for_height(self._reference_target_env(index=index))

    def current_target_sdk(self, index: int | None = None) -> np.ndarray:
        return self.current_target_env(index=index)[ENV_TO_SDK_JOINT_ORDER]

    def current_action_env(self, index: int | None = None) -> np.ndarray:
        target_env = self.current_target_env(index=index)
        delta = target_env - self._default_dof_pos
        action = delta / self._action_scale
        action[HIP_JOINT_INDICES_ENV] /= self._hip_scale_reduction
        return np.clip(action, -self._clip_actions, self._clip_actions).astype(np.float32)

    def current_action_tensor(self, index: int | None = None) -> torch.Tensor:
        action = np.zeros((1, self.env.num_actions), dtype=np.float32)
        action[0, :12] = self.current_action_env(index=index)
        return torch.as_tensor(action, device=self.env.device, dtype=torch.float32)

    def refresh_buffers(self) -> None:
        self.env.gym.refresh_dof_state_tensor(self.env.sim)
        self.env.gym.refresh_actor_root_state_tensor(self.env.sim)
        self.env.base_quat[:] = self.env.root_states[:, 3:7]
        self.env.base_lin_vel[:] = quat_rotate_inverse(self.env.base_quat, self.env.root_states[:, 7:10])
        self.env.base_ang_vel[:] = quat_rotate_inverse(self.env.base_quat, self.env.root_states[:, 10:13])
        self.env.projected_gravity[:] = quat_rotate_inverse(self.env.base_quat, self.env.gravity_vec)

    def _reference_root_height(self) -> float:
        return float((self.env.base_init_state[2] + self.env.env_origins[0, 2]).item())

    def _apply_manual_base_height_offset(self) -> None:
        self.snap_current_frame_pose()

    def adjust_base_height(self, delta: float) -> None:
        self._manual_base_height_offset += float(delta)
        self._apply_manual_base_height_offset()
        print(
            "[INFO] base_height_adjusted "
            f"base_height={self.get_base_height():.4f} "
            f"offset={self._manual_base_height_offset:+.4f}"
        )

    def reset_manual_base_height(self) -> None:
        self._manual_base_height_offset = 0.0
        self._apply_manual_base_height_offset()
        print(
            "[INFO] base_height_reset "
            f"base_height={self.get_base_height():.4f} "
            f"offset={self._manual_base_height_offset:+.4f}"
        )

    def reset_robot_to_current_frame(self) -> None:
        target_env = self.current_target_env(index=self.current_index)
        current_action = self.current_action_env(index=self.current_index)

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
        self.pending_index = self.current_index
        self.refresh_buffers()

    def snap_current_frame_pose(self) -> None:
        target_env = self.current_target_env(index=self.current_index)
        current_action = self.current_action_env(index=self.current_index)

        self.env.dof_pos[0] = torch.as_tensor(target_env, device=self.env.device, dtype=torch.float32)
        self.env.dof_vel[0] = 0.0
        self.env.root_states[0, 2] = self._reference_root_height() + float(self._manual_base_height_offset)
        self.env.root_states[0, 7:13] = 0.0
        self.env.actions[0] = torch.as_tensor(current_action, device=self.env.device, dtype=torch.float32)
        self.env.last_actions[0] = self.env.actions[0]
        self.env.last_dof_vel[0] = 0.0
        self.env.last_torques[0] = 0.0
        self.env.last_root_vel[0] = 0.0
        self.env.gym.set_actor_root_state_tensor(self.env.sim, gymtorch.unwrap_tensor(self.env.root_states))
        self.env.gym.set_dof_state_tensor_indexed(
            self.env.sim,
            gymtorch.unwrap_tensor(self.env.dof_state),
            gymtorch.unwrap_tensor(self._env_ids_int32),
            1,
        )
        self.pending_index = self.current_index
        self.refresh_buffers()

    def step_simulation(self) -> None:
        actions = self.current_action_tensor(index=self.pending_index)
        self.env.actions[:] = actions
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
        self.current_index = self.pending_index
        self.pending_index = (self.pending_index + 1) % self.sequence.num_frames if self.args.loop else min(
            self.pending_index + 1, self.sequence.num_frames - 1
        )

    def move_frame(self, delta: int) -> None:
        if self.args.loop:
            self.current_index = (self.current_index + int(delta)) % self.sequence.num_frames
        else:
            self.current_index = int(np.clip(self.current_index + int(delta), 0, self.sequence.num_frames - 1))
        self.pending_index = self.current_index
        self.snap_current_frame_pose()
        self._log_current_frame("Frame")

    def get_base_height(self) -> float:
        return float(self.env._get_base_heights()[0].item())

    def get_sim_joint_abs_env(self) -> np.ndarray:
        return self.env.dof_pos[0].detach().cpu().numpy().astype(np.float32).copy()

    def get_sim_joint_rel_env(self) -> np.ndarray:
        return (self.get_sim_joint_abs_env() - self._default_dof_pos).astype(np.float32)

    def save_current_frame(self) -> None:
        self.save_counter += 1
        base_height = self.get_base_height()
        target_joint_abs_env = self.current_target_env(index=self.current_index)
        target_joint_abs_sdk = target_joint_abs_env[ENV_TO_SDK_JOINT_ORDER]
        target_joint_rel_env = (target_joint_abs_env - self._default_dof_pos).astype(np.float32)
        sim_joint_abs_env = self.get_sim_joint_abs_env()
        sim_joint_rel_env = self.get_sim_joint_rel_env()
        sim_joint_abs_sdk = sim_joint_abs_env[ENV_TO_SDK_JOINT_ORDER]
        skill_id = int(self.args.skill_id)

        target_pose_csv = np.concatenate(
            [np.asarray([base_height], dtype=np.float32), target_joint_rel_env, np.asarray([float(skill_id)], dtype=np.float32)]
        )
        target_pose_sim = np.concatenate(
            [np.asarray([base_height], dtype=np.float32), sim_joint_rel_env, np.asarray([float(skill_id)], dtype=np.float32)]
        )
        target_pose_csv_abs = np.concatenate(
            [np.asarray([base_height], dtype=np.float32), target_joint_abs_env, np.asarray([float(skill_id)], dtype=np.float32)]
        )
        target_pose_sim_abs = np.concatenate(
            [np.asarray([base_height], dtype=np.float32), sim_joint_abs_env, np.asarray([float(skill_id)], dtype=np.float32)]
        )
        joint_order_tail = SDK_TO_ENV_JOINT_ORDER.astype(np.float32)
        target_pose_csv_with_joint_order = np.concatenate([target_pose_csv, joint_order_tail]).astype(np.float32)
        target_pose_sim_with_joint_order = np.concatenate([target_pose_sim, joint_order_tail]).astype(np.float32)
        target_pose_csv_abs_with_joint_order = np.concatenate([target_pose_csv_abs, joint_order_tail]).astype(np.float32)
        target_pose_sim_abs_with_joint_order = np.concatenate([target_pose_sim_abs, joint_order_tail]).astype(np.float32)

        stem = Path(self.args.input).stem
        tag = f"{stem}_frame_{self.current_row_number:05d}_save_{self.save_counter:03d}"
        npz_path = self.output_dir / f"{tag}.npz"
        meta_path = self.output_dir / f"{tag}_meta.json"
        target_pose_npy_path = self.output_dir / f"{tag}_target_joint_abs.npy"

        payload = {
            "source_csv": np.asarray([str(Path(self.args.input).resolve())]),
            "skill_name": np.asarray([str(self.args.skill_name)]),
            "skill_id": np.asarray([skill_id], dtype=np.int64),
            "replay_frame_index": np.asarray([self.current_index], dtype=np.int64),
            "source_row_index": np.asarray([self.current_row_number], dtype=np.int64),
            "base_height": np.asarray([base_height], dtype=np.float32),
            "root_state_z": np.asarray([float(self.env.root_states[0, 2].item())], dtype=np.float32),
            "target_joint_abs_sdk": target_joint_abs_sdk.reshape(1, -1).astype(np.float32),
            "target_joint_abs_env": target_joint_abs_env.reshape(1, -1).astype(np.float32),
            "target_joint_rel_env": target_joint_rel_env.reshape(1, -1).astype(np.float32),
            "sim_joint_abs_sdk": sim_joint_abs_sdk.reshape(1, -1).astype(np.float32),
            "sim_joint_abs_env": sim_joint_abs_env.reshape(1, -1).astype(np.float32),
            "sim_joint_rel_env": sim_joint_rel_env.reshape(1, -1).astype(np.float32),
            "target_pose_bank_csv": target_pose_csv.reshape(1, -1).astype(np.float32),
            "target_pose_bank_sim": target_pose_sim.reshape(1, -1).astype(np.float32),
            "target_pose_bank_csv_abs": target_pose_csv_abs.reshape(1, -1).astype(np.float32),
            "target_pose_bank_sim_abs": target_pose_sim_abs.reshape(1, -1).astype(np.float32),
            "joint_order_env_to_sdk": SDK_TO_ENV_JOINT_ORDER.reshape(1, -1).astype(np.int64),
            "joint_names_sdk": np.asarray(SDK_JOINT_NAMES),
            "joint_names_env": np.asarray(ENV_JOINT_NAMES),
            "target_pose_bank_csv_with_joint_order": target_pose_csv_with_joint_order.reshape(1, -1).astype(np.float32),
            "target_pose_bank_sim_with_joint_order": target_pose_sim_with_joint_order.reshape(1, -1).astype(np.float32),
            "target_pose_bank_csv_abs_with_joint_order": target_pose_csv_abs_with_joint_order.reshape(1, -1).astype(np.float32),
            "target_pose_bank_sim_abs_with_joint_order": target_pose_sim_abs_with_joint_order.reshape(1, -1).astype(np.float32),
        }
        if self.sequence.stamps is not None:
            payload["source_stamp"] = np.asarray([float(self.sequence.stamps[self.current_index])], dtype=np.float64)
        if self.sequence.robot_ticks is not None:
            payload["source_robot_tick"] = np.asarray([int(self.sequence.robot_ticks[self.current_index])], dtype=np.int64)

        np.savez_compressed(npz_path, **payload)

        meta = {
            "source_csv": str(Path(self.args.input).resolve()),
            "skill_name": str(self.args.skill_name),
            "skill_id": skill_id,
            "replay_frame_index": int(self.current_index),
            "source_row_index": int(self.current_row_number),
            "base_height": float(base_height),
            "manual_base_height_offset": float(self._manual_base_height_offset),
            "root_state_z": float(self.env.root_states[0, 2].item()),
            "target_pose_dim": 12,
            "target_pose_with_joint_order_dim": int(target_pose_sim_with_joint_order.shape[0]),
            "joint_order_env_to_sdk": SDK_TO_ENV_JOINT_ORDER.tolist(),
            "joint_names_sdk": list(SDK_JOINT_NAMES),
            "joint_names_env": list(ENV_JOINT_NAMES),
            "target_pose_bank_csv": target_pose_csv.round(6).tolist(),
            "target_pose_bank_sim": target_pose_sim.round(6).tolist(),
            "target_pose_bank_csv_abs": target_pose_csv_abs.round(6).tolist(),
            "target_pose_bank_sim_abs": target_pose_sim_abs.round(6).tolist(),
            "target_pose_bank_csv_with_joint_order": target_pose_csv_with_joint_order.round(6).tolist(),
            "target_pose_bank_sim_with_joint_order": target_pose_sim_with_joint_order.round(6).tolist(),
            "target_pose_bank_csv_abs_with_joint_order": target_pose_csv_abs_with_joint_order.round(6).tolist(),
            "target_pose_bank_sim_abs_with_joint_order": target_pose_sim_abs_with_joint_order.round(6).tolist(),
        }
        np.save(target_pose_npy_path, sim_joint_abs_env.reshape(1, -1).astype(np.float32))
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[SAVE] npz: {npz_path}")
        print(f"[SAVE] meta: {meta_path}")
        print(f"[SAVE] target_joint_abs: {target_pose_npy_path}")
        print(
            "[SAVE] frame="
            f"{self.current_index} raw_row={self.current_row_number} "
            f"base_height={base_height:.4f}"
        )

    def _log_current_frame(self, prefix: str) -> None:
        base_height = self.get_base_height()
        print(
            f"[{prefix}] replay_frame={self.current_index} "
            f"raw_row={self.current_row_number} base_height={base_height:.4f}"
        )

    def update_camera(self) -> None:
        if not self.follow_camera:
            return
        base = self.env.root_states[0, :3].detach().cpu().numpy()
        camera_position = [float(base[0] + 2.0), float(base[1] - 2.0), float(base[2] + 1.0)]
        camera_target = [float(base[0]), float(base[1]), float(base[2] + 0.15)]
        self.env.set_camera(camera_position, camera_target)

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
            elif evt.action == "save_frame":
                self.save_current_frame()
            elif evt.action == "prev_frame" and self.paused:
                self.move_frame(-1)
            elif evt.action == "next_frame" and self.paused:
                self.move_frame(1)
            elif evt.action == "reset_robot":
                self.reset_robot_to_current_frame()
                self._log_current_frame("Reset")
            elif evt.action == "base_height_up" and self.paused:
                self.adjust_base_height(self._base_height_step)
            elif evt.action == "base_height_down" and self.paused:
                self.adjust_base_height(-self._base_height_step)
            elif evt.action == "base_height_reset" and self.paused:
                self.reset_manual_base_height()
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
            if self.stop_requested:
                break
            self.env.gym.poll_viewer_events(self.env.viewer)
            self.draw_viewer()


def main() -> None:
    args = parse_args()
    csv_path = Path(args.input).expanduser().resolve()
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    sequence = load_pose_sequence(
        source_path=csv_path,
        frame_stride=args.frame_stride,
        start_frame=args.start_frame,
    )
    print(
        "[INFO] Loaded replay sequence: "
        f"{sequence.num_frames} frames "
        f"(input={csv_path}, stride={args.frame_stride}, start_frame={args.start_frame})"
    )
    print(
        "[INFO] Replay sim config: "
        f"sim_device={args.sim_device}, "
        f"use_gpu_pipeline={bool(args.use_gpu_pipeline)}"
    )

    env_cfg = build_replay_env_cfg()
    env_cfg.seed = int(args.seed)
    set_seed(env_cfg.seed)
    sim_params = build_sim_params(
        env_cfg=env_cfg,
        sim_device=args.sim_device,
        use_gpu_pipeline=bool(args.use_gpu_pipeline),
    )
    env: ReplayLeggedRobot | None = None
    env = ReplayLeggedRobot(
        cfg=env_cfg,
        sim_params=sim_params,
        physics_engine=gymapi.SIM_PHYSX,
        sim_device=args.sim_device,
        headless=False,
    )

    session: CsvPoseReplaySession | None = None
    try:
        session = CsvPoseReplaySession(env=env, sequence=sequence, args=args)
        session.run()
    except KeyboardInterrupt:
        print("\n[INFO] KeyboardInterrupt received, exiting replay...")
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
