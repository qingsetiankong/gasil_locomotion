from __future__ import annotations

from typing import Any

import torch


def _infer_device(*values: Any) -> torch.device:
    for value in values:
        if torch.is_tensor(value):
            return value.device
    return torch.device("cpu")


def _as_reward_vector(value: Any, device: torch.device) -> torch.Tensor:
    if torch.is_tensor(value):
        tensor = value.to(device=device, dtype=torch.float32)
    else:
        tensor = torch.as_tensor(value, dtype=torch.float32, device=device)
    if tensor.ndim == 0:
        return tensor.reshape(1)
    if tensor.ndim == 2 and tensor.shape[1] == 1:
        return tensor.squeeze(-1)
    return tensor


def compute_sil_reward(
    discriminator_scores: torch.Tensor,
    positive_margin: float = 0.0,
) -> torch.Tensor:
    margin = float(positive_margin)
    denom = max(1.0 - margin, 1.0e-6)
    normalized = (discriminator_scores - margin) / denom
    return torch.clamp(normalized, min=0.0, max=1.0)


def compute_sil_weight(
    mean_dtw_distance: torch.Tensor | float,
    sigma_sil: float,
    dtw_decay_rate: float = 1.0,
) -> torch.Tensor:
    device = _infer_device(mean_dtw_distance)
    distance = _as_reward_vector(mean_dtw_distance, device=device)
    finite_mask = torch.isfinite(distance)
    if not torch.any(finite_mask):
        return torch.zeros_like(distance)
    excess = torch.clamp(distance - float(sigma_sil), min=0.0)
    weight = torch.exp(-float(dtw_decay_rate) * excess)
    return torch.where(finite_mask, weight, torch.zeros_like(weight))


def compute_sil_confidence_weight(
    score_margin: torch.Tensor | float,
    min_margin: float,
    max_margin: float,
) -> torch.Tensor:
    device = _infer_device(score_margin)
    margin = _as_reward_vector(score_margin, device=device)
    min_value = float(min_margin)
    max_value = float(max_margin)
    if max_value <= min_value:
        return (margin >= max_value).to(dtype=torch.float32)
    normalized = (margin - min_value) / (max_value - min_value)
    return torch.clamp(normalized, min=0.0, max=1.0)


def compute_sil_warmup_weight(
    expert_trajectory_count: torch.Tensor | float | int,
    warmup_start: int,
    warmup_trajectories: int,
) -> torch.Tensor:
    device = _infer_device(expert_trajectory_count)
    count = _as_reward_vector(expert_trajectory_count, device=device)
    start = float(max(warmup_start, 0))
    span = float(max(warmup_trajectories, 0))
    if span <= 0.0:
        return (count >= start).to(dtype=torch.float32)
    normalized = (count - start) / span
    return torch.clamp(normalized, min=0.0, max=1.0)


def compute_task_weight_torch(task_reward: Any, sigma_t: float) -> torch.Tensor:
    device = _infer_device(task_reward)
    task_reward_tensor = _as_reward_vector(task_reward, device=device)
    return torch.exp(-torch.abs(task_reward_tensor - float(sigma_t)))


def compute_total_reward_torch(
    task_reward: Any,
    sil_reward: Any,
    regularization_reward: Any,
    omega_t: Any,
    omega_sil: Any,
    omega_r: float = 1.0,
) -> torch.Tensor:
    device = _infer_device(task_reward, sil_reward, regularization_reward, omega_t, omega_sil)
    task_reward_tensor = _as_reward_vector(task_reward, device=device)
    sil_reward_tensor = _as_reward_vector(sil_reward, device=device)
    regularization_reward_tensor = _as_reward_vector(regularization_reward, device=device)
    omega_t_tensor = _as_reward_vector(omega_t, device=device)
    omega_sil_tensor = _as_reward_vector(omega_sil, device=device)
    return (
        omega_sil_tensor * omega_t_tensor * sil_reward_tensor
        + (1.0 - omega_t_tensor) * task_reward_tensor
        + float(omega_r) * regularization_reward_tensor
    )


def compute_reward_terms_torch(
    task_reward: Any,
    sil_reward: Any,
    regularization_reward: Any,
    sigma_t: float,
    omega_sil: Any,
    omega_r: float = 1.0,
) -> dict[str, torch.Tensor]:
    device = _infer_device(task_reward, sil_reward, regularization_reward, omega_sil)
    task_reward_tensor = _as_reward_vector(task_reward, device=device)
    sil_reward_tensor = _as_reward_vector(sil_reward, device=device)
    regularization_reward_tensor = _as_reward_vector(regularization_reward, device=device)
    omega_sil_tensor = _as_reward_vector(omega_sil, device=device)
    omega_t_tensor = compute_task_weight_torch(task_reward=task_reward_tensor, sigma_t=sigma_t)
    total_reward_tensor = compute_total_reward_torch(
        task_reward=task_reward_tensor,
        sil_reward=sil_reward_tensor,
        regularization_reward=regularization_reward_tensor,
        omega_t=omega_t_tensor,
        omega_sil=omega_sil_tensor,
        omega_r=omega_r,
    )
    return {
        "task_reward": task_reward_tensor,
        "sil_reward": sil_reward_tensor,
        "regularization_reward": regularization_reward_tensor,
        "omega_t": omega_t_tensor,
        "omega_sil": omega_sil_tensor,
        "omega_r": torch.full_like(task_reward_tensor, float(omega_r)),
        "total_reward": total_reward_tensor,
    }
