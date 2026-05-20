from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class TrajectoryEvaluation:
    skill_id: int
    task_return: float
    dtw_distance: float
    assessment_score: float
    accepted: bool
    trajectory_length: int


class TrajectorySelector:
    def __init__(
        self,
        num_skills: int,
        device: str = "cuda:0",
        dtw_weight: float = 1.0,
        default_threshold: float = float("-inf"),
        reference_length_ratio: float = 0.5,
        normalize_dtw: bool = True,
        dtw_feature_slices: tuple[tuple[int, int], ...] | None = None,
        task_reward_normalization_length: float = 24.0,
        min_task_return: float = float("-inf"),
        max_dtw_distance: float = float("inf"),
        imitation_joint_pos_slice: tuple[int, int] | None = None,
        imitation_joint_pos_offset: torch.Tensor | None = None,
        target_joint_pos_slice: tuple[int, int] | None = None,
        target_joint_pos_offset: torch.Tensor | None = None,
    ) -> None:
        self.device = torch.device(device)
        self.num_skills = int(num_skills)
        self.dtw_weight = float(dtw_weight)
        self.reference_length_ratio = float(max(reference_length_ratio, 1.0e-6))
        self.normalize_dtw = bool(normalize_dtw)
        self.dtw_feature_slices = dtw_feature_slices
        self.task_reward_normalization_length = float(max(task_reward_normalization_length, 1.0))
        self.min_task_return = float(min_task_return)
        self.max_dtw_distance = float(max_dtw_distance)
        self.imitation_joint_pos_slice = imitation_joint_pos_slice
        self.imitation_joint_pos_offset = self._prepare_joint_pos_offset(
            joint_pos_slice=imitation_joint_pos_slice,
            joint_pos_offset=imitation_joint_pos_offset,
            offset_name="imitation_joint_pos_offset",
        )
        self.target_joint_pos_slice = target_joint_pos_slice
        self.target_joint_pos_offset = self._prepare_joint_pos_offset(
            joint_pos_slice=target_joint_pos_slice,
            joint_pos_offset=target_joint_pos_offset,
            offset_name="target_joint_pos_offset",
        )
        self.best_scores = torch.full(
            (self.num_skills,),
            float(default_threshold),
            dtype=torch.float32,
            device=self.device,
        )

    def _prepare_joint_pos_offset(
        self,
        joint_pos_slice: tuple[int, int] | None,
        joint_pos_offset: torch.Tensor | None,
        offset_name: str,
    ) -> torch.Tensor | None:
        if joint_pos_offset is None:
            return None
        if joint_pos_slice is None:
            raise ValueError(f"{offset_name} requires a non-empty joint_pos_slice")
        start, end = joint_pos_slice
        expected_dim = int(end - start)
        offset_tensor = torch.as_tensor(
            joint_pos_offset,
            dtype=torch.float32,
            device=self.device,
        ).reshape(-1)
        if int(offset_tensor.shape[0]) != expected_dim:
            raise ValueError(
                f"{offset_name} dim mismatch: expected {expected_dim}, got {offset_tensor.shape[0]}"
            )
        return offset_tensor

    def _select_dtw_features_tensor(self, sequence_tensor: torch.Tensor) -> torch.Tensor:
        if self.dtw_feature_slices is None:
            return sequence_tensor
        features = [
            sequence_tensor[..., start:end]
            for start, end in self.dtw_feature_slices
        ]
        if not features:
            raise ValueError("dtw_feature_slices is empty")
        return torch.cat(features, dim=-1)

    def replicate_target_pose_tensor(
        self,
        target_pose: torch.Tensor,
        trajectory_length: int,
    ) -> torch.Tensor:
        reference_length = max(
            int(torch.ceil(torch.tensor(float(trajectory_length) * self.reference_length_ratio)).item()),
            1,
        )
        return target_pose.reshape(1, -1).repeat(reference_length, 1)

    def _extract_joint_sequence(
        self,
        sequence_tensor: torch.Tensor,
        joint_pos_slice: tuple[int, int] | None,
        joint_pos_offset: torch.Tensor | None,
    ) -> torch.Tensor:
        extracted = sequence_tensor
        if joint_pos_slice is not None:
            start, end = joint_pos_slice
            extracted = extracted[..., start:end]
        if joint_pos_offset is None:
            return extracted
        offset = joint_pos_offset.to(device=extracted.device, dtype=extracted.dtype)
        reshape_dims = [1] * extracted.ndim
        reshape_dims[-1] = offset.shape[0]
        return extracted + offset.reshape(*reshape_dims)

    def dtw_distance_torch(
        self,
        sequence_a: torch.Tensor,
        sequence_b: torch.Tensor,
    ) -> torch.Tensor:
        seq_a = self._select_dtw_features_tensor(sequence_a)
        seq_b = self._select_dtw_features_tensor(sequence_b)
        len_a = int(seq_a.shape[0])
        len_b = int(seq_b.shape[0])
        inf = torch.tensor(float("inf"), dtype=torch.float32, device=seq_a.device)
        cost = torch.full((len_a + 1, len_b + 1), inf.item(), dtype=torch.float32, device=seq_a.device)
        path_length = torch.full((len_a + 1, len_b + 1), inf.item(), dtype=torch.float32, device=seq_a.device)
        cost[0, 0] = 0.0
        path_length[0, 0] = 0.0
        for index_a in range(1, len_a + 1):
            row = seq_a[index_a - 1].unsqueeze(0)
            local_costs = torch.linalg.norm(row - seq_b, dim=1)
            for index_b in range(1, len_b + 1):
                predecessor_costs = torch.stack(
                    [
                        cost[index_a - 1, index_b],
                        cost[index_a, index_b - 1],
                        cost[index_a - 1, index_b - 1],
                    ]
                )
                predecessor_steps = torch.stack(
                    [
                        path_length[index_a - 1, index_b],
                        path_length[index_a, index_b - 1],
                        path_length[index_a - 1, index_b - 1],
                    ]
                )
                best_index = torch.argmin(predecessor_costs)
                cost[index_a, index_b] = local_costs[index_b - 1] + predecessor_costs[best_index]
                path_length[index_a, index_b] = predecessor_steps[best_index] + 1.0
        total_cost = cost[len_a, len_b]
        if not self.normalize_dtw:
            return total_cost
        total_steps = path_length[len_a, len_b]
        if float(total_steps.item()) <= 0.0:
            return total_cost
        return total_cost / total_steps

    def evaluate_episode_tensor(
        self,
        episode: dict[str, torch.Tensor],
        target_pose: torch.Tensor,
    ) -> TrajectoryEvaluation:
        imitation_sequence = episode["imitation_obs"].to(device=self.device, dtype=torch.float32)
        reward_task = episode["reward_task"].to(device=self.device, dtype=torch.float32).reshape(-1)
        skill_id = int(episode["skill_ids"].reshape(-1)[0].to(dtype=torch.long).item())
        imitation_sequence = self._extract_joint_sequence(
            imitation_sequence,
            joint_pos_slice=self.imitation_joint_pos_slice,
            joint_pos_offset=self.imitation_joint_pos_offset,
        )
        reference_sequence = self.replicate_target_pose_tensor(
            target_pose=target_pose.to(device=self.device, dtype=torch.float32),
            trajectory_length=int(imitation_sequence.shape[0]),
        )
        reference_sequence = self._extract_joint_sequence(
            reference_sequence,
            joint_pos_slice=self.target_joint_pos_slice,
            joint_pos_offset=self.target_joint_pos_offset,
        )
        dtw_tensor = self.dtw_distance_torch(imitation_sequence, reference_sequence)
        task_return_tensor = reward_task.sum()
        score_tensor = (
            task_return_tensor / self.task_reward_normalization_length
            - self.dtw_weight * dtw_tensor
        )
        passed_quality_gate = (
            float(task_return_tensor.item()) >= self.min_task_return
            and float(dtw_tensor.item()) <= self.max_dtw_distance
        )
        accepted = passed_quality_gate and bool(score_tensor > self.best_scores[skill_id])
        if accepted:
            self.best_scores[skill_id] = score_tensor.detach()
        return TrajectoryEvaluation(
            skill_id=skill_id,
            task_return=float(task_return_tensor.item()),
            dtw_distance=float(dtw_tensor.item()),
            assessment_score=float(score_tensor.item()),
            accepted=accepted,
            trajectory_length=int(imitation_sequence.shape[0]),
        )
