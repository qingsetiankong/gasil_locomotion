from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


DEFAULT_DIR = Path(__file__).resolve().parent / "saved_csv_frames"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Read a saved replay NPZ and optionally export a 12D absolute "
            "target joint pose numpy file."
        )
    )
    parser.add_argument(
        "--input",
        default="",
        help="NPZ path. If omitted, use the newest NPZ in target_pose/saved_csv_frames.",
    )
    parser.add_argument(
        "--precision",
        type=int,
        default=6,
        help="Decimal precision for printed arrays.",
    )
    parser.add_argument(
        "--save-targetpose",
        action="store_true",
        help=(
            "Save a 12D absolute target pose using joint angles from "
            "target_joint_abs_env."
        ),
    )
    parser.add_argument(
        "--output",
        default="",
        help="Output .npy path for the saved targetpose. If omitted, save next to the NPZ file.",
    )
    return parser.parse_args()


def resolve_input_path(input_arg: str) -> Path:
    if input_arg:
        input_path = Path(input_arg).expanduser().resolve()
        if not input_path.exists():
            raise FileNotFoundError(f"NPZ file not found: {input_path}")
        return input_path

    if not DEFAULT_DIR.exists():
        raise FileNotFoundError(f"Default NPZ directory not found: {DEFAULT_DIR}")

    npz_paths = sorted(DEFAULT_DIR.glob("*.npz"), key=lambda path: path.stat().st_mtime)
    if not npz_paths:
        raise FileNotFoundError(f"No NPZ files found in: {DEFAULT_DIR}")
    return npz_paths[-1].resolve()


def format_array(array: np.ndarray, precision: int) -> str:
    return np.array2string(
        np.asarray(array),
        precision=int(precision),
        suppress_small=False,
        separator=", ",
    )


def print_field(data: np.lib.npyio.NpzFile, key: str, precision: int) -> None:
    if key not in data:
        print(f"{key}: <missing>")
        return
    value = np.asarray(data[key])
    print(f"{key}:")
    print(f"  shape={value.shape}, dtype={value.dtype}")
    print(f"  value={format_array(value, precision=precision)}")


def ensure_2d_float32(array: np.ndarray, name: str) -> np.ndarray:
    value = np.asarray(array, dtype=np.float32)
    if value.ndim == 1:
        value = value.reshape(1, -1)
    if value.ndim != 2:
        raise ValueError(f"Expected {name} to be 2D, got shape {value.shape}")
    return value


def extract_absolute_joint_targets(data: np.lib.npyio.NpzFile) -> np.ndarray:
    if "target_pose_bank_csv_abs" in data:
        target_pose_bank_abs = ensure_2d_float32(
            data["target_pose_bank_csv_abs"],
            name="target_pose_bank_csv_abs",
        )
        if target_pose_bank_abs.shape[1] < 13:
            raise ValueError(
                f"Expected target_pose_bank_csv_abs shape [N, >=13], got {target_pose_bank_abs.shape}"
            )
        return target_pose_bank_abs[:, 1:13].astype(np.float32)

    if "target_joint_abs_env" not in data:
        raise KeyError("NPZ missing target_joint_abs_env")
    joint_abs = ensure_2d_float32(data["target_joint_abs_env"], name="target_joint_abs_env")
    if joint_abs.shape[1] != 12:
        raise ValueError(
            f"Expected target_joint_abs_env shape [N, 12], got {joint_abs.shape}"
        )
    return joint_abs.astype(np.float32)

def resolve_output_path(input_path: Path, output_arg: str) -> Path:
    if output_arg:
        return Path(output_arg).expanduser().resolve()
    return input_path.with_name(f"{input_path.stem}_target_joint_abs.npy").resolve()


def main() -> None:
    args = parse_args()
    input_path = resolve_input_path(args.input)

    print(f"Reading NPZ: {input_path}")
    with np.load(input_path, allow_pickle=False) as data:
        print_field(data, "target_pose_bank_csv", precision=args.precision)
        print()
        print_field(data, "target_pose_bank_sim", precision=args.precision)
        print()
        print_field(data, "target_pose_bank_csv_abs", precision=args.precision)
        print()
        print_field(data, "target_joint_abs_env", precision=args.precision)
        print()

        target_joint_abs = extract_absolute_joint_targets(data)
        print("target_joint_abs_env_from_target_pose:")
        print(f"  shape={target_joint_abs.shape}, dtype={target_joint_abs.dtype}")
        print(f"  value={format_array(target_joint_abs, precision=args.precision)}")

        if args.save_targetpose:
            output_path = resolve_output_path(input_path=input_path, output_arg=args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(output_path, target_joint_abs.astype(np.float32))
            print()
            print(f"Saved targetpose: {output_path}")


if __name__ == "__main__":
    main()
