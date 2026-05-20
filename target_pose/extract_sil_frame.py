from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


# pose_bank joint order is Unitree SDK-style [FR, FL, RR, RL].
# PasistLeggedRobot._build_imitation_obs currently uses the environment DOF
# order directly, which matches Isaac Gym asset order [FL, FR, RL, RR].
SDK_TO_ENV_JOINT_ORDER = np.asarray([3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8], dtype=np.int64)
ENV_TO_SDK_JOINT_ORDER = np.argsort(SDK_TO_ENV_JOINT_ORDER)
DEFAULT_DOF_POS_ENV = np.asarray(
    [0.1, 0.8, -1.5, -0.1, 0.8, -1.5, 0.1, 1.0, -1.5, -0.1, 1.0, -1.5],
    dtype=np.float32,
)
DEFAULT_DOF_POS_SDK = DEFAULT_DOF_POS_ENV[ENV_TO_SDK_JOINT_ORDER]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Inspect a pose-bank NPZ and export one frame as a 12D "
            "absolute joint target numpy file."
        )
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Source pose-bank NPZ path, for example pose_bank/crawl/go2_crawl.npz.",
    )
    parser.add_argument(
        "--frame-index",
        type=int,
        default=None,
        help="Exact frame index to export.",
    )
    parser.add_argument(
        "--candidate",
        choices=("middle", "mid_quiet", "stable_pose", "max_pose_delta", "min_front_support"),
        default=None,
        help="Use one of the built-in candidate frames instead of --frame-index.",
    )
    parser.add_argument(
        "--base-height",
        type=float,
        default=None,
        help="Optional base height stored only in metadata.",
    )
    parser.add_argument(
        "--use-sportmode-body-height",
        action="store_true",
        help="Fallback to sportmode_body_height[frame] when --base-height is omitted.",
    )
    parser.add_argument(
        "--skill-id",
        type=int,
        default=None,
        help="Optional override for metadata skill id.",
    )
    parser.add_argument(
        "--skill-name",
        default="",
        help="Optional override for metadata skill name.",
    )
    parser.add_argument(
        "--output",
        default="",
        help="Output .npy path. Default: next to input with frame index in the filename.",
    )
    parser.add_argument(
        "--inspect-only",
        action="store_true",
        help="Print candidate frames and exit without writing output.",
    )
    parser.add_argument(
        "--joint-order",
        choices=("env", "sdk"),
        default="env",
        help=(
            "Order of the exported 12 joint position values. "
            "'env' matches this repo's current imitation_obs order, "
            "'sdk' keeps the pose_bank order."
        ),
    )
    parser.add_argument(
        "--joint-space",
        choices=("absolute", "relative"),
        default="absolute",
        help=(
            "Joint space used in target_pose[1:13]. Default: absolute. "
            "Relative keeps the legacy pose_bank joint_pos_rel semantics."
        ),
    )
    parser.add_argument(
        "--window-start",
        type=float,
        default=0.2,
        help="Start fraction for candidate search window. Default: 0.2.",
    )
    parser.add_argument(
        "--window-end",
        type=float,
        default=0.8,
        help="End fraction for candidate search window. Default: 0.8.",
    )
    return parser.parse_args()


def load_pose_bank(npz_path: Path) -> dict[str, np.ndarray]:
    data = np.load(npz_path, allow_pickle=False)
    return {key: data[key] for key in data.files}


def get_skill_name(data: dict[str, np.ndarray], override: str) -> str:
    if override:
        return str(override)
    if "skill_name" not in data:
        return "unknown"
    skill_name = np.asarray(data["skill_name"]).reshape(-1)
    return str(skill_name[0]) if skill_name.size else "unknown"


def get_skill_id(data: dict[str, np.ndarray], override: int | None) -> int:
    if override is not None:
        return int(override)
    if "skill_id" not in data:
        return 0
    skill_id = np.asarray(data["skill_id"]).reshape(-1)
    return int(skill_id[0]) if skill_id.size else 0


def get_search_window(num_frames: int, start_frac: float, end_frac: float) -> tuple[int, int]:
    start = max(0, min(int(num_frames * start_frac), num_frames - 1))
    end = max(start + 1, min(int(num_frames * end_frac), num_frames))
    return start, end


def summarize_frame(
    data: dict[str, np.ndarray],
    frame_index: int,
    base_height: float | None = None,
) -> dict[str, object]:
    summary: dict[str, object] = {
        "frame_index": int(frame_index),
        "joint_pos_rel": np.asarray(data["joint_pos_rel"][frame_index], dtype=np.float32).round(6).tolist(),
        "joint_vel_norm": float(np.linalg.norm(data["joint_vel"][frame_index])),
    }
    if "projected_gravity" in data:
        summary["projected_gravity"] = (
            np.asarray(data["projected_gravity"][frame_index], dtype=np.float32).round(6).tolist()
        )
    if "foot_force" in data:
        summary["foot_force"] = np.asarray(data["foot_force"][frame_index]).astype(int).tolist()
    if "sportmode_body_height" in data:
        summary["sportmode_body_height"] = float(
            np.asarray(data["sportmode_body_height"][frame_index], dtype=np.float32)
        )
    if base_height is not None:
        summary["export_base_height"] = float(base_height)
    return summary


def build_candidates(
    data: dict[str, np.ndarray],
    window_start: float,
    window_end: float,
) -> dict[str, int]:
    joint_pos_rel = np.asarray(data["joint_pos_rel"], dtype=np.float32)
    joint_vel = np.asarray(data["joint_vel"], dtype=np.float32)
    num_frames = int(joint_pos_rel.shape[0])
    start, end = get_search_window(num_frames, window_start, window_end)
    window = slice(start, end)

    joint_vel_norm = np.linalg.norm(joint_vel, axis=1)
    pose_delta = np.abs(joint_pos_rel).sum(axis=1)
    stable_pose_score = pose_delta / (1.0 + joint_vel_norm)

    candidates = {
        "middle": num_frames // 2,
        "mid_quiet": int(start + np.argmin(joint_vel_norm[window])),
        "stable_pose": int(start + np.argmax(stable_pose_score[window])),
        "max_pose_delta": int(start + np.argmax(pose_delta[window])),
    }

    if "foot_force" in data:
        foot_force = np.asarray(data["foot_force"], dtype=np.float32)
        front_support = foot_force[:, 0] + foot_force[:, 1]
        rear_support = foot_force[:, 2] + foot_force[:, 3]
        support_score = front_support - rear_support + 20.0 * joint_vel_norm
        candidates["min_front_support"] = int(start + np.argmin(support_score[window]))
    else:
        candidates["min_front_support"] = candidates["mid_quiet"]
    return candidates


def print_candidate_report(
    data: dict[str, np.ndarray],
    candidates: dict[str, int],
    skill_name: str,
) -> None:
    num_frames = int(np.asarray(data["joint_pos_rel"]).shape[0])
    print(f"skill_name: {skill_name}")
    print(f"num_frames: {num_frames}")
    for name, frame_index in candidates.items():
        summary = summarize_frame(data, frame_index)
        print(f"[{name}]")
        print(json.dumps(summary, indent=2, ensure_ascii=False))


def resolve_frame_index(args: argparse.Namespace, candidates: dict[str, int]) -> int:
    if args.frame_index is not None and args.candidate is not None:
        raise ValueError("Use either --frame-index or --candidate, not both.")
    if args.frame_index is not None:
        return int(args.frame_index)
    if args.candidate is not None:
        return int(candidates[args.candidate])
    raise ValueError("Provide --frame-index or --candidate unless --inspect-only is used.")


def resolve_base_height(
    data: dict[str, np.ndarray],
    frame_index: int,
    explicit_base_height: float | None,
    use_sportmode_body_height: bool,
) -> float:
    if explicit_base_height is not None:
        return float(explicit_base_height)
    if use_sportmode_body_height and "sportmode_body_height" in data:
        return float(np.asarray(data["sportmode_body_height"][frame_index], dtype=np.float32))
    raise ValueError(
        "Base height is not available in the pose bank. "
        "Pass --base-height explicitly, or use --use-sportmode-body-height as a heuristic."
    )


def reorder_joint_values(joint_values: np.ndarray, joint_order: str) -> np.ndarray:
    if joint_order == "sdk":
        return joint_values
    if joint_order == "env":
        return joint_values[SDK_TO_ENV_JOINT_ORDER]
    raise ValueError(f"Unsupported joint_order: {joint_order}")


def get_default_dof_pos(joint_order: str) -> np.ndarray:
    if joint_order == "env":
        return DEFAULT_DOF_POS_ENV
    if joint_order == "sdk":
        return DEFAULT_DOF_POS_SDK
    raise ValueError(f"Unsupported joint_order: {joint_order}")


def build_output_path(npz_path: Path, output_arg: str, frame_index: int) -> Path:
    if output_arg:
        return Path(output_arg).expanduser().resolve()
    return npz_path.with_name(f"{npz_path.stem}_sil_frame_{frame_index:04d}_target_joint_abs.npy").resolve()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input).expanduser().resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    data = load_pose_bank(input_path)
    if "joint_pos_rel" not in data or "joint_vel" not in data:
        raise KeyError("Input NPZ must contain joint_pos_rel and joint_vel.")

    skill_name = get_skill_name(data, args.skill_name)
    skill_id = get_skill_id(data, args.skill_id)
    candidates = build_candidates(
        data=data,
        window_start=float(args.window_start),
        window_end=float(args.window_end),
    )
    print_candidate_report(data=data, candidates=candidates, skill_name=skill_name)

    if args.inspect_only:
        return

    frame_index = resolve_frame_index(args, candidates)
    num_frames = int(np.asarray(data["joint_pos_rel"]).shape[0])
    if frame_index < 0 or frame_index >= num_frames:
        raise IndexError(f"frame_index out of range: {frame_index}, num_frames={num_frames}")

    base_height = None
    if args.base_height is not None or bool(args.use_sportmode_body_height):
        base_height = resolve_base_height(
            data=data,
            frame_index=frame_index,
            explicit_base_height=args.base_height,
            use_sportmode_body_height=bool(args.use_sportmode_body_height),
        )

    joint_pos_rel = np.asarray(data["joint_pos_rel"][frame_index], dtype=np.float32).reshape(-1)
    joint_pos_rel = reorder_joint_values(joint_pos_rel, joint_order=str(args.joint_order))
    export_joint_values = joint_pos_rel.copy()
    export_joint_key = "export_joint_pos_rel"
    if str(args.joint_space) == "absolute":
        export_joint_values = joint_pos_rel + get_default_dof_pos(str(args.joint_order))
        export_joint_key = "export_joint_pos_abs"
    target_pose = export_joint_values.astype(np.float32)
    if target_pose.shape[0] != 12:
        raise ValueError(f"Expected 12D target pose, got {target_pose.shape[0]}")

    output_path = build_output_path(input_path, args.output, frame_index)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, target_pose.reshape(1, -1).astype(np.float32))

    meta = {
        "source_npz": str(input_path),
        "output_npy": str(output_path),
        "skill_name": skill_name,
        "skill_id": int(skill_id),
        "frame_index": int(frame_index),
        "joint_order": str(args.joint_order),
        "joint_space": str(args.joint_space),
        "target_pose_dim": int(target_pose.shape[0]),
        "source_joint_pos_rel": joint_pos_rel.round(6).tolist(),
        export_joint_key: export_joint_values.round(6).tolist(),
        "export_target_pose": target_pose.round(6).tolist(),
        "candidates": {key: int(value) for key, value in candidates.items()},
        "frame_summary": summarize_frame(data, frame_index, base_height=base_height),
    }
    if base_height is not None:
        meta["base_height"] = float(base_height)
    meta_path = output_path.with_name(f"{output_path.stem}_meta.json")
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    print("saved_target_pose_bank:")
    print(output_path)
    print("saved_metadata:")
    print(meta_path)
    print("selected_frame:")
    print(json.dumps(meta["frame_summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
