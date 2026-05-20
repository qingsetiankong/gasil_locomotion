from __future__ import annotations

from typing import Any, Mapping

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


def _as_float_vector_or_batch(value: Any, device: torch.device) -> torch.Tensor:
    tensor = _as_float_tensor(value, device=device)
    if tensor.ndim == 0:
        return tensor.reshape(1)
    return tensor


def _mean_except_batch(value: torch.Tensor) -> torch.Tensor:
    if value.ndim <= 1:
        return value
    # Use per-dimension mean so KiRAS-style coefficients remain numerically
    # usable in this codebase without exploding with 12-DoF sums.
    dims = tuple(range(1, value.ndim))
    return value.mean(dim=dims)


def _get_weight(
    weights: Mapping[str, float] | None,
    key: str,
    default: float = 0.0,
) -> float:
    if weights is None:
        return float(default)
    return float(weights.get(key, default))


def action_rate_l2_penalty_torch(
    action: Any,
    previous_action: Any,
) -> torch.Tensor:
    device = _infer_device(action, previous_action)
    current = _as_float_vector_or_batch(action, device=device)
    previous = _as_float_vector_or_batch(previous_action, device=device)
    if current.shape != previous.shape:
        raise ValueError("action and previous_action must match")
    return _mean_except_batch(torch.square(current - previous))


def torque_l2_penalty_torch(torques: Any) -> torch.Tensor:
    device = _infer_device(torques)
    torque_tensor = _as_float_vector_or_batch(torques, device=device)
    return _mean_except_batch(torch.square(torque_tensor))


def delta_torque_l2_penalty_torch(
    torques: Any,
    previous_torques: Any,
) -> torch.Tensor:
    device = _infer_device(torques, previous_torques)
    current = _as_float_vector_or_batch(torques, device=device)
    previous = _as_float_vector_or_batch(previous_torques, device=device)
    if current.shape != previous.shape:
        raise ValueError("torques and previous_torques must match")
    return _mean_except_batch(torch.square(current - previous))


def joint_acceleration_l2_penalty_torch(
    dof_velocity: Any,
    previous_dof_velocity: Any,
    dt: float,
) -> torch.Tensor:
    if float(dt) <= 0.0:
        raise ValueError("dt must be positive")
    device = _infer_device(dof_velocity, previous_dof_velocity)
    current = _as_float_vector_or_batch(dof_velocity, device=device)
    previous = _as_float_vector_or_batch(previous_dof_velocity, device=device)
    if current.shape != previous.shape:
        raise ValueError("dof_velocity and previous_dof_velocity must match")
    acceleration = (current - previous) / float(dt)
    return _mean_except_batch(torch.square(acceleration))


def angular_velocity_x_l2_penalty_torch(base_angular_velocity: Any) -> torch.Tensor:
    device = _infer_device(base_angular_velocity)
    angular_velocity = _as_float_vector_or_batch(base_angular_velocity, device=device)
    if angular_velocity.shape[-1] < 1:
        raise ValueError("base_angular_velocity must include x")
    return torch.square(angular_velocity[..., 0])


def angular_velocity_z_l2_penalty_torch(base_angular_velocity: Any) -> torch.Tensor:
    device = _infer_device(base_angular_velocity)
    angular_velocity = _as_float_vector_or_batch(base_angular_velocity, device=device)
    if angular_velocity.shape[-1] < 3:
        raise ValueError("base_angular_velocity must include z")
    return torch.square(angular_velocity[..., 2])


def linear_velocity_y_l2_penalty_torch(base_linear_velocity: Any) -> torch.Tensor:
    device = _infer_device(base_linear_velocity)
    linear_velocity = _as_float_vector_or_batch(base_linear_velocity, device=device)
    if linear_velocity.shape[-1] < 2:
        raise ValueError("base_linear_velocity must include y")
    return torch.square(linear_velocity[..., 1])


def compute_regularization_reward_torch(
    action: Any,
    previous_action: Any,
    torques: Any,
    previous_torques: Any,
    dof_velocity: Any,
    previous_dof_velocity: Any,
    base_angular_velocity: Any,
    base_linear_velocity: Any,
    dt: float,
    regularization_weights: Mapping[str, float] | None = None,
    return_components: bool = False,
) -> torch.Tensor | dict[str, torch.Tensor]:
    device = _infer_device(
        action,
        previous_action,
        torques,
        previous_torques,
        dof_velocity,
        previous_dof_velocity,
        base_angular_velocity,
        base_linear_velocity,
    )
    action_tensor = _as_float_vector_or_batch(action, device=device)
    reward = torch.zeros(action_tensor.shape[0], dtype=torch.float32, device=device)
    components: dict[str, torch.Tensor] = {}

    action_rate_weight = _get_weight(regularization_weights, "action_rate_penalty_weight", 0.0)
    if action_rate_weight != 0.0:
        penalty = action_rate_l2_penalty_torch(action=action, previous_action=previous_action)
        reward = reward - action_rate_weight * penalty
        components["action_rate_penalty"] = penalty

    torque_weight = _get_weight(regularization_weights, "torque_penalty_weight", 0.0)
    if torque_weight != 0.0:
        penalty = torque_l2_penalty_torch(torques=torques)
        reward = reward - torque_weight * penalty
        components["torque_penalty"] = penalty

    delta_torque_weight = _get_weight(regularization_weights, "delta_torque_penalty_weight", 0.0)
    if delta_torque_weight != 0.0:
        penalty = delta_torque_l2_penalty_torch(
            torques=torques,
            previous_torques=previous_torques,
        )
        reward = reward - delta_torque_weight * penalty
        components["delta_torque_penalty"] = penalty

    joint_acc_weight = _get_weight(regularization_weights, "joint_acceleration_penalty_weight", 0.0)
    if joint_acc_weight != 0.0:
        penalty = joint_acceleration_l2_penalty_torch(
            dof_velocity=dof_velocity,
            previous_dof_velocity=previous_dof_velocity,
            dt=dt,
        )
        reward = reward - joint_acc_weight * penalty
        components["joint_acceleration_penalty"] = penalty

    ang_vel_x_weight = _get_weight(regularization_weights, "angular_velocity_x_penalty_weight", 0.0)
    if ang_vel_x_weight != 0.0:
        penalty = angular_velocity_x_l2_penalty_torch(base_angular_velocity=base_angular_velocity)
        reward = reward - ang_vel_x_weight * penalty
        components["angular_velocity_x_penalty"] = penalty

    ang_vel_z_weight = _get_weight(regularization_weights, "angular_velocity_z_penalty_weight", 0.0)
    if ang_vel_z_weight != 0.0:
        penalty = angular_velocity_z_l2_penalty_torch(base_angular_velocity=base_angular_velocity)
        reward = reward - ang_vel_z_weight * penalty
        components["angular_velocity_z_penalty"] = penalty

    lin_vel_y_weight = _get_weight(regularization_weights, "linear_velocity_y_penalty_weight", 0.0)
    if lin_vel_y_weight != 0.0:
        penalty = linear_velocity_y_l2_penalty_torch(base_linear_velocity=base_linear_velocity)
        reward = reward - lin_vel_y_weight * penalty
        components["linear_velocity_y_penalty"] = penalty

    if not return_components:
        return reward

    components["regularization_reward"] = reward
    return components
