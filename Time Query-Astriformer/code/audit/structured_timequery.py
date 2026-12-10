from __future__ import annotations
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import sys
import numpy as np
import torch
from timequery_v2 import base_curve
from timequery_v3_interaction import (
    InteractionConfig,
    predict_interaction,
    train_interaction_fixed_epochs,
)


@dataclass
class StructuredTimeQueryConfig:
    interaction_rank: int = 4
    d_model: int = 16
    n_frequencies: int = 4
    learning_rate: float = 0.003
    fixed_epochs: int = 12
    interaction_output_lambda: float = 1.0
    coefficient_lambda: float = 0.01
    smoothness_lambda: float = 0.001
    seeds: tuple[int, ...] = (20261901, 20261902, 20261903)


class StructuredTimeQueryRegressor:

    def __init__(self, config: StructuredTimeQueryConfig | None = None, device=None):
        self.config = config or StructuredTimeQueryConfig()
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")

    def _interaction_config(self, seed: int) -> InteractionConfig:
        return InteractionConfig(
            d_model=self.config.d_model,
            n_frequencies=self.config.n_frequencies,
            interaction_mode="tensor",
            interaction_rank=self.config.interaction_rank,
            shared_enabled=False,
            loss_mode="mse",
            wine_mean_lambda=0.0,
            derivative_lambda=0.0,
            interaction_lambda=self.config.interaction_output_lambda,
            embedding_lambda=self.config.coefficient_lambda,
            smooth_lambda=self.config.smoothness_lambda,
            weight_decay=0.0,
            lr=self.config.learning_rate,
        )

    def fit(self, data, train_indices: np.ndarray, seed_offset: int = 0):
        self.train_indices_ = np.asarray(train_indices)
        self.train_wines_ = np.sort(np.unique(data.wine[self.train_indices_]))
        self.members_ = []
        self.training_history_ = []
        for member_index, seed0 in enumerate(self.config.seeds):
            seed = int(seed0 + seed_offset)
            cfg = replace(self._interaction_config(seed), seed=seed)
            model, prepared, history = train_interaction_fixed_epochs(
                data, self.train_indices_, cfg, self.config.fixed_epochs, self.device
            )
            self.members_.append((model, prepared, seed0, seed))
            self.training_history_.extend(
                (
                    {"member_index": member_index, "seed_base": seed0, "seed_used": seed, **row}
                    for row in history
                )
            )
        return self

    def predict_components(self, data, indices: np.ndarray) -> dict[str, np.ndarray]:
        indices = np.asarray(indices)
        totals, interactions = ([], [])
        for model, prepared, _, _ in self.members_:
            total, _, interaction = predict_interaction(data, indices, model, prepared, self.device)
            totals.append(total)
            interactions.append(10.0 * interaction)
        reference = self.members_[0][1]
        assessor_main = 10.0 * reference.assessor_effect[data.assessor[indices]]
        shared_chemistry = 10.0 * base_curve(reference, data.chemistry[indices])
        interaction = np.mean(interactions, axis=0)
        total = np.mean(totals, axis=0)
        reconstructed = assessor_main + shared_chemistry + interaction
        if not np.allclose(total, reconstructed, atol=2e-05):
            raise RuntimeError("Structured component reconstruction failed.")
        return {
            "assessor_main": assessor_main.astype(np.float32),
            "shared_chemistry": shared_chemistry.astype(np.float32),
            "centered_interaction": interaction.astype(np.float32),
            "total": total.astype(np.float32),
        }

    def predict(self, data, indices: np.ndarray) -> np.ndarray:
        return self.predict_components(data, indices)["total"]

    @property
    def external_contract(self) -> dict:
        return {
            "input": "15 phenolics plus centered known-assessor identity",
            "output": "150-point complete astringency curve",
            "precomputed_additive_base": "internal stage",
            "interaction_centering": "exact across 18 known assessors",
            "fitting": "unified estimator with staged identifiable fitting",
        }

    def parameter_manifest(self) -> dict:
        first_model = self.members_[0][0]
        return {
            "config": asdict(self.config),
            "active_trainable_parameters_per_member": sum(
                (p.numel() for p in first_model.parameters() if p.requires_grad)
            ),
            "n_members": len(self.members_),
            "external_contract": self.external_contract,
        }
