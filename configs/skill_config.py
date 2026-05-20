from __future__ import annotations

import copy
import os
from dataclasses import dataclass
from typing import Any, Sequence

from global_config import ROOT_DIR


TARGET_POSE_DIR = os.path.join(ROOT_DIR, "target_pose", "pose")
FOOT_ORDER = ("FR", "FL", "RR", "RL")
ALL_FEET = (0, 1, 2, 3)
DEFAULT_ACTIVE_SKILL_NAMES = ("walk", "crawl", "stilt", "bipedalize")

# These keys are shared by every skill so the runner can consume one stable
# structure and the GPU reward path can stay branch-light.
DEFAULT_TASK_WEIGHTS = {
    "pose_weight": 0.0,
    "velocity_weight": 0.0,
    "yaw_weight": 0.0,
    "upright_weight": 0.0,
    "base_height_weight": 0.0,
    "lin_vel_z_penalty_weight": 0.0,
    "ang_vel_xy_penalty_weight": 0.0,
    "flat_orientation_penalty_weight": 0.0,
    "lateral_velocity_penalty_weight": 0.0,
    "support_contact_reward_weight": 0.0,
    "non_support_contact_penalty_weight": 0.0,
    "pose_sigma": 1.0,
    "velocity_sigma": 0.5,
    "yaw_sigma": 0.5,
    "upright_sigma": 0.25,
    "base_height_sigma": 0.05,
    "contact_force_threshold": 1.0,
}

POSITIVE_TASK_WEIGHT_KEYS = (
    "pose_weight",
    "velocity_weight",
    "yaw_weight",
    "upright_weight",
    "base_height_weight",
    "support_contact_reward_weight",
)


def build_task_weights(**overrides: float) -> dict[str, float]:
    weights = dict(DEFAULT_TASK_WEIGHTS)
    for key, value in overrides.items():
        if key not in weights:
            raise KeyError(f"Unknown task weight key: {key}")
        weights[key] = float(value)
    return weights


def estimate_optimal_task_reward(task_weights: dict[str, float]) -> float:
    return float(sum(max(task_weights[key], 0.0) for key in POSITIVE_TASK_WEIGHT_KEYS))


@dataclass(frozen=True)
class SkillSpec:
    name: str
    idx: int
    one_hot: tuple[float, ...]
    target_pose_path: str
    base_height_target: float
    task_weights: dict[str, float]
    optimal_task_reward: float
    support_feet: tuple[int, ...] = ALL_FEET

    @property
    def ids(self) -> int:
        return self.idx

    def to_config(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "idx": self.idx,
            "ids": self.idx,
            "one_hot": tuple(float(v) for v in self.one_hot),
            "target_pose_path": self.target_pose_path,
            "base_height_target": float(self.base_height_target),
            "task_weights": dict(self.task_weights),
            "optimal_task_reward": float(self.optimal_task_reward),
            "support_feet": tuple(int(v) for v in self.support_feet),
        }


walk_task_weights = build_task_weights(
    velocity_weight=1.00,
    yaw_weight=0.45,
    upright_weight=0.30,
    base_height_weight=0.20,
    lin_vel_z_penalty_weight=0.15,
    ang_vel_xy_penalty_weight=0.10,
    flat_orientation_penalty_weight=0.08,
    lateral_velocity_penalty_weight=0.05,
    velocity_sigma=0.50,
    yaw_sigma=0.50,
    upright_sigma=0.25,
    base_height_sigma=0.05,
)

crawl_task_weights = build_task_weights(
    pose_weight=0.10,
    velocity_weight=0.35,
    yaw_weight=0.10,
    upright_weight=0.20,
    base_height_weight=0.85,
    lin_vel_z_penalty_weight=0.25,
    ang_vel_xy_penalty_weight=0.20,
    flat_orientation_penalty_weight=0.25,
    lateral_velocity_penalty_weight=0.08,
    pose_sigma=1.20,
    velocity_sigma=0.35,
    yaw_sigma=0.50,
    upright_sigma=0.20,
    base_height_sigma=0.03,
)

stilt_task_weights = build_task_weights(
    pose_weight=0.15,
    velocity_weight=0.55,
    yaw_weight=0.20,
    upright_weight=0.45,
    base_height_weight=0.90,
    lin_vel_z_penalty_weight=0.20,
    ang_vel_xy_penalty_weight=0.18,
    flat_orientation_penalty_weight=0.16,
    lateral_velocity_penalty_weight=0.06,
    pose_sigma=1.00,
    velocity_sigma=0.45,
    yaw_sigma=0.45,
    upright_sigma=0.20,
    base_height_sigma=0.04,
)

# Bipedalize is treated as a rear-leg support skill for now. This matches the
# target-pose tooling that searches for frames with minimal front support.
bipedalize_task_weights = build_task_weights(
    pose_weight=0.40,
    velocity_weight=0.15,
    yaw_weight=0.05,
    upright_weight=0.80,
    base_height_weight=0.60,
    lin_vel_z_penalty_weight=0.35,
    ang_vel_xy_penalty_weight=0.35,
    flat_orientation_penalty_weight=0.30,
    lateral_velocity_penalty_weight=0.20,
    support_contact_reward_weight=0.60,
    non_support_contact_penalty_weight=0.60,
    pose_sigma=0.80,
    velocity_sigma=0.30,
    yaw_sigma=0.40,
    upright_sigma=0.15,
    base_height_sigma=0.05,
    contact_force_threshold=1.0,
)


class skills:
    walk = SkillSpec(
        name="walk",
        idx=0,
        base_height_target=0.25,
        one_hot=(1.0, 0.0, 0.0, 0.0),
        target_pose_path=os.path.join(TARGET_POSE_DIR, "go2_walk_clip.npy"),
        task_weights=walk_task_weights,
        optimal_task_reward=estimate_optimal_task_reward(walk_task_weights),
        support_feet=ALL_FEET,
    )

    crawl = SkillSpec(
        name="crawl",
        idx=1,
        base_height_target=0.10,
        one_hot=(0.0, 1.0, 0.0, 0.0),
        target_pose_path=os.path.join(TARGET_POSE_DIR, "go2_crawl_low_clip.npy"),
        task_weights=crawl_task_weights,
        optimal_task_reward=estimate_optimal_task_reward(crawl_task_weights),
        support_feet=ALL_FEET,
    )

    stilt = SkillSpec(
        name="stilt",
        idx=2,
        base_height_target=0.30,
        one_hot=(0.0, 0.0, 1.0, 0.0),
        target_pose_path=os.path.join(TARGET_POSE_DIR, "go2_stilt_clip.npy"),
        task_weights=stilt_task_weights,
        optimal_task_reward=estimate_optimal_task_reward(stilt_task_weights),
        support_feet=ALL_FEET,
    )

    bipedalize = SkillSpec(
        name="bipedalize",
        idx=3,
        base_height_target=0.35,
        one_hot=(0.0, 0.0, 0.0, 1.0),
        target_pose_path=os.path.join(TARGET_POSE_DIR, "go2_bipedalize_clip.npy"),
        task_weights=bipedalize_task_weights,
        optimal_task_reward=estimate_optimal_task_reward(bipedalize_task_weights),
        support_feet=(2, 3),
    )


ALL_SKILL_SPECS = (
    skills.walk,
    skills.crawl,
    skills.stilt,
    skills.bipedalize,
)
ALL_SKILL_NAMES = tuple(spec.name for spec in ALL_SKILL_SPECS)
SKILL_CONFIG_BY_NAME = {
    spec.name: spec.to_config()
    for spec in ALL_SKILL_SPECS
}


def build_skill_group(names: Sequence[str] | None = None) -> tuple[dict[str, Any], ...]:
    selected_names = ALL_SKILL_NAMES if names is None else tuple(names)
    skill_group = []
    for name in selected_names:
        if name not in SKILL_CONFIG_BY_NAME:
            available = ", ".join(ALL_SKILL_NAMES)
            raise KeyError(f"Unknown skill '{name}'. Available skills: {available}")
        skill_group.append(copy.deepcopy(SKILL_CONFIG_BY_NAME[name]))
    return tuple(skill_group)


def build_pasist_skill_bundle(names: Sequence[str] | None = None) -> dict[str, Any]:
    skill_configs = build_skill_group(names)
    return {
        "skill_configs": skill_configs,
        "skill_names": tuple(cfg["name"] for cfg in skill_configs),
        "skill_onehot_map": tuple(cfg["one_hot"] for cfg in skill_configs),
        "target_pose_paths": tuple(cfg["target_pose_path"] for cfg in skill_configs),
        "optimal_task_rewards": tuple(float(cfg["optimal_task_reward"]) for cfg in skill_configs),
        "skill_task_weights": tuple(copy.deepcopy(cfg["task_weights"]) for cfg in skill_configs),
        "skill_base_height_targets": tuple(float(cfg["base_height_target"]) for cfg in skill_configs),
        "skill_support_feet": tuple(tuple(cfg["support_feet"]) for cfg in skill_configs),
    }


DEFAULT_SKILL_BUNDLE = build_pasist_skill_bundle(DEFAULT_ACTIVE_SKILL_NAMES)
ALL_SKILL_BUNDLE = build_pasist_skill_bundle(ALL_SKILL_NAMES)
