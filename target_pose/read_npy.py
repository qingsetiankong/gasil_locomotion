from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect a 12D or legacy 14D target pose npy file.")
    parser.add_argument("input", help="Path to the target pose .npy file.")
    parser.add_argument(
        "--save-joint-only",
        default="",
        help="Optional output path. When set, save a 12D absolute joint pose file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input).expanduser().resolve()
    pose = np.load(input_path).astype(np.float32).reshape(-1)

    joint_abs = pose
    if pose.shape[0] == 14:
        joint_abs = pose[1:13]
    if joint_abs.shape[0] != 12:
        raise ValueError(f"Expected 12D or legacy 14D target pose, got shape {pose.shape}")

    print(f"input: {input_path}")
    print(f"raw_shape: {pose.shape}")
    print("joint_abs_12d:")
    print(joint_abs)

    if args.save_joint_only:
        output_path = Path(args.save_joint_only).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(output_path, joint_abs.reshape(1, -1).astype(np.float32))
        print(f"saved: {output_path}")


if __name__ == "__main__":
    main()
