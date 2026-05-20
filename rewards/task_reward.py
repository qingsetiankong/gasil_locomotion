from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch


def _infer_device(*values: Any) -> torch.device:
    for value in values:
        if torch.is_tensor(value):
            return value.device
    return torch.device("cpu")


def _as_float_tensor(value: Any, device: torch.device) -> torch.Tensor:
    if torch.is_tensor(value):
        return value.to(device=device, dtype=torch.float32)
    return torch.as_tensor(value, dtype=torch.float32, device=device)


def _as_long_tensor(value: Any, device: torch.device) -> torch.Tensor:
    if torch.is_tensor(value):
        return value.to(device=device, dtype=torch.long)
    return torch.as_tensor(value, dtype=torch.long, device=device)


def _as_float_vector_or_batch(value: Any, device: torch.device) -> torch.Tensor:
    tensor = _as_float_tensor(value, device=device)
    if tensor.ndim == 0:
        return tensor.reshape(1)
    return tensor


def _expand_target_joint_position(
    target_joint_position: Any,
    skill_ids: torch.Tensor,
    num_skills: int,
    device: torch.device,
) -> torch.Tensor:
    target = _as_float_vector_or_batch(target_joint_position, device=device)
    batch_size = int(skill_ids.shape[0])
    if target.ndim == 1:
        return target.unsqueeze(0).expand(batch_size, -1)
    if target.shape[0] == batch_size:
        return target
    if target.shape[0] == num_skills:
        return target.index_select(0, skill_ids)
    raise ValueError("target_joint_position must be [D], [B, D], or [num_skills, D]")


def _expand_skill_scalars(
    values: Sequence[float] | torch.Tensor | None,
    skill_ids: torch.Tensor,
    num_skills: int,
    device: torch.device,
) -> torch.Tensor | None:
    if values is None:
        return None
    tensor = _as_float_tensor(values, device=device)
    batch_size = int(skill_ids.shape[0])
    if tensor.ndim == 0:
        return tensor.expand(batch_size)
    if tensor.ndim == 1 and tensor.shape[0] == batch_size:
        return tensor
    if tensor.ndim == 1 and tensor.shape[0] == num_skills:
        return tensor.index_select(0, skill_ids)
    raise ValueError("skill scalar table must be scalar, [B], or [num_skills]")


def pose_tracking_reward_torch(
    current_joint_position: Any,
    target_joint_position: Any,
    sigma: float = 1.0,
) -> torch.Tensor:
    device = _infer_device(current_joint_position, target_joint_position)
    current = _as_float_vector_or_batch(current_joint_position, device=device)
    target = _as_float_vector_or_batch(target_joint_position, device=device)
    if current.shape != target.shape:
        if target.ndim == 1 and current.ndim >= 2 and current.shape[-1] == target.shape[-1]:
            target = target.unsqueeze(0).expand_as(current)
        else:
            raise ValueError("current_joint_position and target_joint_position must have matching shapes")
    error = torch.linalg.norm(current - target, dim=-1 if current.ndim >= 2 else 0)
    return torch.exp(-error / max(float(sigma), 1.0e-6))


def velocity_tracking_xy_exp_reward_torch(
    commanded_linear_velocity_xy: Any,
    measured_linear_velocity_xy: Any,
    std: float = 0.5,
) -> torch.Tensor:
    device = _infer_device(commanded_linear_velocity_xy, measured_linear_velocity_xy)
    commanded = _as_float_vector_or_batch(commanded_linear_velocity_xy, device=device)
    measured = _as_float_vector_or_batch(measured_linear_velocity_xy, device=device)
    if commanded.shape != measured.shape:
        raise ValueError("commanded_linear_velocity_xy and measured_linear_velocity_xy must match")
    error = torch.square(commanded - measured).sum(dim=-1 if measured.ndim >= 2 else 0)
    return torch.exp(-error / max(float(std) ** 2, 1.0e-6))


def yaw_tracking_exp_reward_torch(
    commanded_yaw_rate: Any,
    measured_yaw_rate: Any,
    std: float = 0.5,
) -> torch.Tensor:
    device = _infer_device(commanded_yaw_rate, measured_yaw_rate)
    commanded = _as_float_tensor(commanded_yaw_rate, device=device)
    measured = _as_float_tensor(measured_yaw_rate, device=device)
    error = torch.square(commanded - measured)
    return torch.exp(-error / max(float(std) ** 2, 1.0e-6))


def upright_posture_reward_torch(
    projected_gravity: Any,
    sigma: float = 0.25,
    upright_reference: tuple[float, float, float] = (0.0, 0.0, -1.0),
) -> torch.Tensor:
    device = _infer_device(projected_gravity)
    gravity = _as_float_vector_or_batch(projected_gravity, device=device)
    reference = torch.tensor(upright_reference, dtype=torch.float32, device=device)
    error = torch.linalg.norm(gravity - reference, dim=-1 if gravity.ndim >= 2 else 0)
    return torch.exp(-error / max(float(sigma), 1.0e-6))


def base_height_reward_torch(
    base_height: Any,
    target_base_height: Any,
    sigma: float = 0.05,
) -> torch.Tensor:
    device = _infer_device(base_height, target_base_height)
    height = _as_float_tensor(base_height, device=device)
    target = _as_float_tensor(target_base_height, device=device)
    return torch.exp(-torch.abs(height - target) / max(float(sigma), 1.0e-6))


def linear_velocity_z_l2_penalty_torch(measured_linear_velocity: Any) -> torch.Tensor:
    device = _infer_device(measured_linear_velocity)
    velocity = _as_float_vector_or_batch(measured_linear_velocity, device=device)
    if velocity.shape[-1] < 3:
        raise ValueError("measured_linear_velocity must include xyz")
    return torch.square(velocity[..., 2])


def angular_velocity_xy_l2_penalty_torch(measured_angular_velocity: Any) -> torch.Tensor:
    device = _infer_device(measured_angular_velocity)
    angular_velocity = _as_float_vector_or_batch(measured_angular_velocity, device=device)
    if angular_velocity.shape[-1] < 2:
        raise ValueError("measured_angular_velocity must include xy")
    return torch.square(angular_velocity[..., :2]).sum(dim=-1 if angular_velocity.ndim >= 2 else 0)


def flat_orientation_l2_penalty_torch(projected_gravity: Any) -> torch.Tensor:
    device = _infer_device(projected_gravity)
    gravity = _as_float_vector_or_batch(projected_gravity, device=device)
    return torch.square(gravity[..., :2]).sum(dim=-1 if gravity.ndim >= 2 else 0)


def lateral_velocity_l2_penalty_torch(measured_linear_velocity: Any) -> torch.Tensor:
    device = _infer_device(measured_linear_velocity)
    velocity = _as_float_vector_or_batch(measured_linear_velocity, device=device)
    if velocity.shape[-1] < 2:
        raise ValueError("measured_linear_velocity must include xy")
    return torch.square(velocity[..., 1])


def _resolve_contact_state_torch(
    feet_contact: Any,
    threshold: float,
) -> torch.Tensor:
    device = _infer_device(feet_contact)
    contact = _as_float_vector_or_batch(feet_contact, device=device)
    if contact.ndim != 2:
        raise ValueError("feet_contact must have shape [B, num_feet]")
    if torch.all((contact >= 0.0) & (contact <= 1.0)):
        return (contact > 0.5).to(dtype=torch.float32)
    return (contact > float(threshold)).to(dtype=torch.float32)


def support_contact_reward_torch(
    feet_contact: Any,
    support_feet: Sequence[int],
    threshold: float = 1.0,
) -> torch.Tensor:
    device = _infer_device(feet_contact)
    contact = _resolve_contact_state_torch(feet_contact, threshold=threshold).to(device=device)
    if len(support_feet) == 0:
        return torch.zeros(contact.shape[0], dtype=torch.float32, device=device)
    support_index = torch.as_tensor(tuple(support_feet), dtype=torch.long, device=device)
    return contact.index_select(dim=1, index=support_index).mean(dim=1)


def non_support_contact_penalty_torch(
    feet_contact: Any,
    support_feet: Sequence[int],
    threshold: float = 1.0,
) -> torch.Tensor:
    device = _infer_device(feet_contact)
    contact = _resolve_contact_state_torch(feet_contact, threshold=threshold).to(device=device)
    num_feet = int(contact.shape[1])
    support_set = set(int(index) for index in support_feet)
    non_support_feet = tuple(index for index in range(num_feet) if index not in support_set)
    if len(non_support_feet) == 0:
        return torch.zeros(contact.shape[0], dtype=torch.float32, device=device)
    non_support_index = torch.as_tensor(non_support_feet, dtype=torch.long, device=device)
    return contact.index_select(dim=1, index=non_support_index).mean(dim=1)


def _get_weight(task_weights: Mapping[str, float], key: str, default: float = 0.0) -> float:
    return float(task_weights.get(key, default))


def compute_single_skill_task_reward_torch(
    task_weights: Mapping[str, float],
    current_joint_position: Any | None = None,
    target_joint_position: Any | None = None,
    commanded_linear_velocity_xy: Any | None = None,
    measured_linear_velocity: Any | None = None,
    commanded_yaw_rate: Any | None = None,
    measured_angular_velocity: Any | None = None,
    projected_gravity: Any | None = None,
    base_height: Any | None = None,
    target_base_height: Any | None = None,
    feet_contact: Any | None = None,
    support_feet: Sequence[int] = (),
) -> torch.Tensor:
    device = _infer_device(
        current_joint_position,
        target_joint_position,
        commanded_linear_velocity_xy,
        measured_linear_velocity,
        commanded_yaw_rate,
        measured_angular_velocity,
        projected_gravity,
        base_height,
        target_base_height,
        feet_contact,
    )

    reward = None

    def _ensure_reward(reference: Any) -> torch.Tensor:
        nonlocal reward
        if reward is None:
            reference_tensor = _as_float_vector_or_batch(reference, device=device)
            batch_size = int(reference_tensor.shape[0])
            reward = torch.zeros(batch_size, dtype=torch.float32, device=device)
        return reward

    pose_weight = _get_weight(task_weights, "pose_weight")
    if pose_weight != 0.0:
        if current_joint_position is None or target_joint_position is None:
            raise ValueError("pose_weight requires current_joint_position and target_joint_position")
        current_reward = pose_weight * pose_tracking_reward_torch(
            current_joint_position=current_joint_position,
            target_joint_position=target_joint_position,
            sigma=_get_weight(task_weights, "pose_sigma", 1.0),
        )
        reward = current_reward if reward is None else reward + current_reward

    velocity_weight = _get_weight(task_weights, "velocity_weight")
    if velocity_weight != 0.0:
        if commanded_linear_velocity_xy is None or measured_linear_velocity is None:
            raise ValueError("velocity_weight requires commanded_linear_velocity_xy and measured_linear_velocity")
        current_reward = velocity_weight * velocity_tracking_xy_exp_reward_torch(
            commanded_linear_velocity_xy=commanded_linear_velocity_xy,
            measured_linear_velocity_xy=_as_float_vector_or_batch(
                measured_linear_velocity,
                device=device,
            )[..., :2],
            std=_get_weight(task_weights, "velocity_sigma", 0.5),
        )
        reward = current_reward if reward is None else reward + current_reward

    yaw_weight = _get_weight(task_weights, "yaw_weight")
    if yaw_weight != 0.0:
        if commanded_yaw_rate is None or measured_angular_velocity is None:
            raise ValueError("yaw_weight requires commanded_yaw_rate and measured_angular_velocity")
        current_reward = yaw_weight * yaw_tracking_exp_reward_torch(
            commanded_yaw_rate=commanded_yaw_rate,
            measured_yaw_rate=_as_float_vector_or_batch(measured_angular_velocity, device=device)[..., 2],
            std=_get_weight(task_weights, "yaw_sigma", 0.5),
        )
        reward = current_reward if reward is None else reward + current_reward

    upright_weight = _get_weight(task_weights, "upright_weight")
    if upright_weight != 0.0:
        if projected_gravity is None:
            raise ValueError("upright_weight requires projected_gravity")
        current_reward = upright_weight * upright_posture_reward_torch(
            projected_gravity=projected_gravity,
            sigma=_get_weight(task_weights, "upright_sigma", 0.25),
        )
        reward = current_reward if reward is None else reward + current_reward

    base_height_weight = _get_weight(task_weights, "base_height_weight")
    if base_height_weight != 0.0:
        if base_height is None or target_base_height is None:
            raise ValueError("base_height_weight requires base_height and target_base_height")
        current_reward = base_height_weight * base_height_reward_torch(
            base_height=base_height,
            target_base_height=target_base_height,
            sigma=_get_weight(task_weights, "base_height_sigma", 0.05),
        )
        reward = current_reward if reward is None else reward + current_reward

    if reward is None:
        reference = (
            current_joint_position
            if current_joint_position is not None
            else target_joint_position
            if target_joint_position is not None
            else measured_linear_velocity
            if measured_linear_velocity is not None
            else projected_gravity
            if projected_gravity is not None
            else base_height
            if base_height is not None
            else feet_contact
        )
        if reference is None:
            raise ValueError("At least one tensor input is required to infer batch size")
        reward = _ensure_reward(reference)

    lin_vel_z_penalty_weight = _get_weight(task_weights, "lin_vel_z_penalty_weight")
    if lin_vel_z_penalty_weight != 0.0:
        if measured_linear_velocity is None:
            raise ValueError("lin_vel_z_penalty_weight requires measured_linear_velocity")
        reward = reward - lin_vel_z_penalty_weight * linear_velocity_z_l2_penalty_torch(measured_linear_velocity)

    ang_vel_xy_penalty_weight = _get_weight(task_weights, "ang_vel_xy_penalty_weight")
    if ang_vel_xy_penalty_weight != 0.0:
        if measured_angular_velocity is None:
            raise ValueError("ang_vel_xy_penalty_weight requires measured_angular_velocity")
        reward = reward - ang_vel_xy_penalty_weight * angular_velocity_xy_l2_penalty_torch(measured_angular_velocity)

    flat_orientation_penalty_weight = _get_weight(task_weights, "flat_orientation_penalty_weight")
    if flat_orientation_penalty_weight != 0.0:
        if projected_gravity is None:
            raise ValueError("flat_orientation_penalty_weight requires projected_gravity")
        reward = reward - flat_orientation_penalty_weight * flat_orientation_l2_penalty_torch(projected_gravity)

    lateral_velocity_penalty_weight = _get_weight(task_weights, "lateral_velocity_penalty_weight")
    if lateral_velocity_penalty_weight != 0.0:
        if measured_linear_velocity is None:
            raise ValueError("lateral_velocity_penalty_weight requires measured_linear_velocity")
        reward = reward - lateral_velocity_penalty_weight * lateral_velocity_l2_penalty_torch(measured_linear_velocity)

    support_contact_reward_weight = _get_weight(task_weights, "support_contact_reward_weight")
    if support_contact_reward_weight != 0.0:
        if feet_contact is None:
            raise ValueError("support_contact_reward_weight requires feet_contact")
        contact_threshold = _get_weight(task_weights, "contact_force_threshold", 1.0)
        reward = reward + support_contact_reward_weight * support_contact_reward_torch(
            feet_contact,
            support_feet,
            threshold=contact_threshold,
        )

    non_support_contact_penalty_weight = _get_weight(task_weights, "non_support_contact_penalty_weight")
    if non_support_contact_penalty_weight != 0.0:
        if feet_contact is None:
            raise ValueError("non_support_contact_penalty_weight requires feet_contact")
        contact_threshold = _get_weight(task_weights, "contact_force_threshold", 1.0)
        reward = reward - non_support_contact_penalty_weight * non_support_contact_penalty_torch(
            feet_contact,
            support_feet,
            threshold=contact_threshold,
        )

    return reward


def compute_multi_skill_task_reward_torch(
    skill_ids: Any,
    skill_task_weights: Sequence[Mapping[str, float]],
    current_joint_position: Any | None = None,
    target_joint_position: Any | None = None,
    commanded_linear_velocity_xy: Any | None = None,
    measured_linear_velocity: Any | None = None,
    commanded_yaw_rate: Any | None = None,
    measured_angular_velocity: Any | None = None,
    projected_gravity: Any | None = None,
    base_height: Any | None = None,
    skill_base_height_targets: Sequence[float] | torch.Tensor | None = None,
    feet_contact: Any | None = None,
    skill_support_feet: Sequence[Sequence[int]] | None = None,
    return_components: bool = False,
) -> torch.Tensor | dict[str, torch.Tensor]:
    """Compute per-env task reward on GPU using a shared multi-skill tensor path.

    This is a skeleton on purpose:
    - it keeps all heavy math in torch
    - it uses one stable config schema for every skill
    - it leaves room for later skill-specific terms such as gait or keyframe terms
    """
    device = _infer_device(
        skill_ids,
        current_joint_position,
        target_joint_position,
        commanded_linear_velocity_xy,
        measured_linear_velocity,
        commanded_yaw_rate,
        measured_angular_velocity,
        projected_gravity,
        base_height,
        feet_contact,
    )
    skill_tensor = _as_long_tensor(skill_ids, device=device).reshape(-1)
    num_skills = len(skill_task_weights)
    if num_skills <= 0:
        raise ValueError("skill_task_weights must not be empty")

    target_joint_tensor = None
    if target_joint_position is not None:
        target_joint_tensor = _expand_target_joint_position(
            target_joint_position=target_joint_position,
            skill_ids=skill_tensor,
            num_skills=num_skills,
            device=device,
        )

    target_base_height_tensor = _expand_skill_scalars(
        values=skill_base_height_targets,
        skill_ids=skill_tensor,
        num_skills=num_skills,
        device=device,
    )

    if current_joint_position is not None:
        batch_size = int(_as_float_vector_or_batch(current_joint_position, device=device).shape[0])
    elif measured_linear_velocity is not None:
        batch_size = int(_as_float_vector_or_batch(measured_linear_velocity, device=device).shape[0])
    elif feet_contact is not None:
        batch_size = int(_as_float_vector_or_batch(feet_contact, device=device).shape[0])
    else:
        raise ValueError("At least one batched tensor input is required")

    task_reward = torch.zeros(batch_size, dtype=torch.float32, device=device)
    per_skill_reward = torch.zeros(num_skills, batch_size, dtype=torch.float32, device=device)

    for skill_idx, task_weights in enumerate(skill_task_weights):
        current_reward = compute_single_skill_task_reward_torch(
            task_weights=task_weights,
            current_joint_position=current_joint_position,
            target_joint_position=target_joint_tensor,
            commanded_linear_velocity_xy=commanded_linear_velocity_xy,
            measured_linear_velocity=measured_linear_velocity,
            commanded_yaw_rate=commanded_yaw_rate,
            measured_angular_velocity=measured_angular_velocity,
            projected_gravity=projected_gravity,
            base_height=base_height,
            target_base_height=target_base_height_tensor,
            feet_contact=feet_contact,
            support_feet=() if skill_support_feet is None else skill_support_feet[skill_idx],
        )
        per_skill_reward[skill_idx] = current_reward
        skill_mask = (skill_tensor == skill_idx).to(dtype=torch.float32)
        task_reward = task_reward + current_reward * skill_mask

    if not return_components:
        return task_reward

    return {
        "task_reward": task_reward,
        "per_skill_reward": per_skill_reward,
    }
