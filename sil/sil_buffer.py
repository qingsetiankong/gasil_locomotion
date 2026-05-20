from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch


@dataclass
class SILTrajectory:
    skill_id: int
    assessment_score: float
    imitation_observations: torch.Tensor
    command_onehots: torch.Tensor | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def length(self) -> int:
        return int(self.imitation_observations.shape[0])


class SILBuffer:
    def __init__(
        self,
        capacity_per_skill: int = 32,
        device: str = "cuda:0",
    ) -> None:
        self.capacity_per_skill = int(capacity_per_skill)
        self.device = torch.device(device)
        self._storage: dict[int, list[SILTrajectory]] = {}
        self._transition_cache: dict[int | None, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def __len__(self) -> int:
        return sum(len(entries) for entries in self._storage.values())

    def _invalidate_cache(self, skill_id: int | None = None) -> None:
        if skill_id is None:
            self._transition_cache.clear()
            return
        self._transition_cache.pop(skill_id, None)
        self._transition_cache.pop(None, None)

    def add_episode_tensor(
        self,
        episode: dict[str, torch.Tensor],
        assessment_score: float,
        skill_id: int,
        metadata: dict[str, Any] | None = None,
    ) -> bool:
        imitation_obs = episode["imitation_obs"].detach().to(device=self.device, dtype=torch.float32).clone()
        if imitation_obs.ndim != 2:
            raise ValueError("imitation_obs must be [T, D]")
        command_onehots = None
        if "command_onehots" in episode:
            command_onehots = episode["command_onehots"].detach().to(
                device=self.device,
                dtype=torch.float32,
            ).clone()
            if command_onehots.ndim != 2:
                raise ValueError("command_onehots must be [T, D]")
            if int(command_onehots.shape[0]) != int(imitation_obs.shape[0]):
                raise ValueError("command_onehots and imitation_obs must share the same length")

        entry = SILTrajectory(
            skill_id=int(skill_id),
            assessment_score=float(assessment_score),
            imitation_observations=imitation_obs,
            command_onehots=command_onehots,
            metadata={} if metadata is None else dict(metadata),
        )
        bucket = self._storage.setdefault(int(skill_id), [])
        accepted = False
        if len(bucket) < self.capacity_per_skill:
            bucket.append(entry)
            accepted = True
        else:
            worst_index = min(range(len(bucket)), key=lambda index: bucket[index].assessment_score)
            if entry.assessment_score > bucket[worst_index].assessment_score:
                bucket[worst_index] = entry
                accepted = True
        if accepted:
            bucket.sort(key=lambda item: item.assessment_score, reverse=True)
            self._invalidate_cache(skill_id=int(skill_id))
        return accepted

    def _eligible_entries(self, skill_id: int | None = None) -> list[SILTrajectory]:
        if skill_id is None:
            entries = []
            for bucket in self._storage.values():
                entries.extend(bucket)
            return [
                entry
                for entry in entries
                if entry.command_onehots is not None and entry.length >= 2
            ]
        return [
            entry
            for entry in self._storage.get(int(skill_id), [])
            if entry.command_onehots is not None and entry.length >= 2
        ]

    def num_transition_samples(self, skill_id: int | None = None) -> int:
        return int(
            sum(max(entry.length - 1, 0) for entry in self._eligible_entries(skill_id=skill_id))
        )

    def _build_transition_pool(
        self,
        skill_id: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        cache_key = None if skill_id is None else int(skill_id)
        if cache_key in self._transition_cache:
            return self._transition_cache[cache_key]

        entries = self._eligible_entries(skill_id=skill_id)
        if not entries:
            raise ValueError("SILBuffer has no transition samples")

        prev_imitation_chunks = []
        curr_imitation_chunks = []
        prev_command_chunks = []
        curr_command_chunks = []
        for entry in entries:
            prev_imitation_chunks.append(entry.imitation_observations[:-1])
            curr_imitation_chunks.append(entry.imitation_observations[1:])
            prev_command_chunks.append(entry.command_onehots[:-1])
            curr_command_chunks.append(entry.command_onehots[1:])

        pool = (
            torch.cat(prev_imitation_chunks, dim=0),
            torch.cat(curr_imitation_chunks, dim=0),
            torch.cat(prev_command_chunks, dim=0),
            torch.cat(curr_command_chunks, dim=0),
        )
        self._transition_cache[cache_key] = pool
        return pool

    def sample_transition_conditioned_torch(
        self,
        batch_size: int,
        skill_id: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        prev_imitation, curr_imitation, prev_command, curr_command = self._build_transition_pool(skill_id=skill_id)
        total_transitions = int(prev_imitation.shape[0])
        if total_transitions <= 0:
            raise ValueError("SILBuffer has no transition samples")
        sample_indices = torch.randint(
            low=0,
            high=total_transitions,
            size=(int(batch_size),),
            device=self.device,
        )
        return (
            prev_imitation[sample_indices],
            curr_imitation[sample_indices],
            prev_command[sample_indices],
            curr_command[sample_indices],
        )

    def mean_dtw(self) -> torch.Tensor:
        dtw_values = []
        for bucket in self._storage.values():
            for entry in bucket:
                if "dtw_distance" in entry.metadata:
                    dtw_values.append(float(entry.metadata["dtw_distance"]))
        if not dtw_values:
            return torch.tensor(float("inf"), dtype=torch.float32, device=self.device)
        return torch.as_tensor(dtw_values, dtype=torch.float32, device=self.device).mean()

    def summary(self) -> dict[int, dict[str, float]]:
        result: dict[int, dict[str, float]] = {}
        for skill_id, bucket in self._storage.items():
            scores = torch.as_tensor(
                [entry.assessment_score for entry in bucket],
                dtype=torch.float32,
                device=self.device,
            )
            lengths = torch.as_tensor(
                [entry.length for entry in bucket],
                dtype=torch.float32,
                device=self.device,
            )
            summary = {
                "count": float(len(bucket)),
                "mean_score": float(scores.mean().item()) if len(bucket) else 0.0,
                "max_score": float(scores.max().item()) if len(bucket) else 0.0,
                "min_score": float(scores.min().item()) if len(bucket) else 0.0,
                "mean_length": float(lengths.mean().item()) if len(bucket) else 0.0,
            }
            dtw_values = [
                float(entry.metadata["dtw_distance"])
                for entry in bucket
                if "dtw_distance" in entry.metadata
            ]
            if dtw_values:
                dtw_tensor = torch.as_tensor(dtw_values, dtype=torch.float32, device=self.device)
                summary["mean_dtw"] = float(dtw_tensor.mean().item())
                summary["min_dtw"] = float(dtw_tensor.min().item())
                summary["max_dtw"] = float(dtw_tensor.max().item())
            result[int(skill_id)] = summary
        return result
