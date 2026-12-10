from __future__ import annotations
import random
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from timequery_v2 import PreparedV2, prepare_v2, predict_v2
import sys
from pathlib import Path
from hybrid_timequery import HybridConfig, transform_chemistry
from models import ChemicalTokenizer, CrossReadout, FourierTimeEncoding


@dataclass
class InteractionConfig:
    d_model: int = 16
    n_heads: int = 4
    n_chem_layers: int = 1
    n_query_layers: int = 1
    n_frequencies: int = 4
    dropout: float = 0.1
    interaction_rank: int = 2
    interaction_mode: str = "latent_dot"
    shared_enabled: bool = True
    loss_mode: str = "huber"
    lr: float = 0.0008
    weight_decay: float = 0.01
    huber_delta: float = 0.05
    smooth_lambda: float = 0.001
    shared_correction_lambda: float = 0.01
    interaction_lambda: float = 0.1
    embedding_lambda: float = 0.01
    wine_mean_lambda: float = 0.25
    derivative_lambda: float = 0.0
    seed: int = 20261301


class LowRankInteractionTimeQuery(nn.Module):

    def __init__(self, cfg: InteractionConfig, n_features: int, n_assessors: int, n_times: int):
        super().__init__()
        self.cfg = cfg
        self.n_assessors = n_assessors
        self.tokenizer = ChemicalTokenizer(n_features, cfg.d_model)
        if cfg.n_chem_layers:
            layer = nn.TransformerEncoderLayer(
                d_model=cfg.d_model,
                nhead=cfg.n_heads,
                dim_feedforward=2 * cfg.d_model,
                dropout=cfg.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.chem_encoder = nn.TransformerEncoder(
                layer, cfg.n_chem_layers, enable_nested_tensor=False
            )
        else:
            self.chem_encoder = nn.Identity()
        self.time_encoder = FourierTimeEncoding(cfg.d_model, cfg.n_frequencies)
        self.query_layers = nn.ModuleList(
            [CrossReadout(cfg.d_model, cfg.n_heads, cfg.dropout) for _ in range(cfg.n_query_layers)]
        )
        self.shared_head = nn.Linear(cfg.d_model, 1)
        nn.init.zeros_(self.shared_head.weight)
        nn.init.zeros_(self.shared_head.bias)
        if not cfg.shared_enabled:
            for module in [self.tokenizer, self.chem_encoder, self.query_layers, self.shared_head]:
                for parameter in module.parameters():
                    parameter.requires_grad_(False)
        if cfg.interaction_rank > 0:
            self.assessor_embedding = nn.Embedding(n_assessors, cfg.interaction_rank)
            if cfg.interaction_mode == "latent_dot":
                nn.init.normal_(self.assessor_embedding.weight, std=0.05)
                self.interaction_basis = nn.Linear(cfg.d_model, cfg.interaction_rank, bias=False)
                nn.init.zeros_(self.interaction_basis.weight)
                self.chemistry_factors = None
                self.temporal_head = None
                self.interaction_log_scale = None
                self.interaction_coefficients = None
            elif cfg.interaction_mode == "cp":
                nn.init.normal_(self.assessor_embedding.weight, std=0.15)
                self.interaction_basis = None
                self.chemistry_factors = nn.Parameter(torch.empty(n_features, cfg.interaction_rank))
                nn.init.normal_(self.chemistry_factors, std=0.15)
                self.temporal_head = nn.Linear(cfg.d_model, cfg.interaction_rank, bias=False)
                nn.init.normal_(self.temporal_head.weight, std=0.15)
                self.interaction_log_scale = nn.Parameter(torch.tensor(-1.5))
                self.interaction_coefficients = None
            elif cfg.interaction_mode == "tensor":
                self.assessor_embedding = None
                self.interaction_basis = None
                self.chemistry_factors = None
                self.interaction_log_scale = None
                self.temporal_head = nn.Linear(cfg.d_model, cfg.interaction_rank, bias=False)
                nn.init.normal_(self.temporal_head.weight, std=0.15)
                self.interaction_coefficients = nn.Parameter(
                    torch.zeros(n_assessors, n_features, cfg.interaction_rank)
                )
            else:
                raise ValueError(f"Unknown interaction_mode: {cfg.interaction_mode}")
        else:
            self.assessor_embedding = None
            self.interaction_basis = None
            self.interaction_coefficients = None
        self.register_buffer("times", torch.linspace(-1.0, 1.0, n_times))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.chem_encoder(self.tokenizer(x))
        query = self.time_encoder(self.times).unsqueeze(0).expand(x.shape[0], -1, -1)
        for layer in self.query_layers:
            query, _ = layer(query, tokens)
        return query

    def forward(self, x: torch.Tensor, assessor: torch.Tensor):
        if self.cfg.shared_enabled:
            hidden = self.encode(x)
            shared = self.shared_head(hidden).squeeze(-1)
        else:
            hidden = None
            shared = torch.zeros((x.shape[0], self.times.numel()), device=x.device, dtype=x.dtype)
        if self.cfg.interaction_rank <= 0:
            return (shared, torch.zeros_like(shared))
        if self.cfg.interaction_mode == "tensor":
            coefficients = self.interaction_coefficients
            coefficients = coefficients - coefficients.mean(dim=0, keepdim=True)
            time_score = self.temporal_head(self.time_encoder(self.times))
            interaction = torch.einsum(
                "bj,bjr,tr->bt", x, coefficients[assessor], time_score
            ) / np.sqrt(self.cfg.interaction_rank)
            return (shared, interaction)
        embedding = self.assessor_embedding.weight
        embedding = embedding - embedding.mean(dim=0, keepdim=True)
        if self.cfg.interaction_mode == "latent_dot":
            ref_hidden = self.encode(torch.zeros_like(x))
            chemical_basis = self.interaction_basis(hidden - ref_hidden)
            interaction = torch.einsum("btk,bk->bt", chemical_basis, embedding[assessor])
        else:
            chemical_score = x @ self.chemistry_factors
            time_score = self.temporal_head(self.time_encoder(self.times))
            interaction = torch.einsum(
                "br,br,tr->bt", chemical_score, embedding[assessor], time_score
            ) / np.sqrt(self.cfg.interaction_rank)
            interaction = torch.exp(self.interaction_log_scale) * interaction
        return (shared, interaction)


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _base_cfg(seed: int) -> HybridConfig:
    return HybridConfig(
        input_transform="sqrt", base_pca_components=3, base_ridge_alpha=100.0, seed=seed
    )


def prepare_individual_training(data, train_indices, seed: int) -> PreparedV2:
    return prepare_v2(
        data,
        np.asarray(train_indices),
        _base_cfg(seed),
        assessor_shrinkage=0.0,
        base_mode="pca_ridge",
    )


def standardized_curve_chemistry(data, indices, prepared: PreparedV2) -> np.ndarray:
    x = transform_chemistry(data.chemistry[indices], prepared.input_transform)
    return prepared.scaler.transform(x).astype(np.float32)


def train_interaction_fixed_epochs(
    data, train_indices, cfg: InteractionConfig, epochs: int, device: str
):
    seed_everything(cfg.seed)
    train_indices = np.asarray(train_indices)
    prepared = prepare_individual_training(data, train_indices, cfg.seed)
    base_prediction = predict_v2(data, train_indices, prepared) / 10.0
    target = data.curves[train_indices].astype(np.float32) / 10.0 - base_prediction
    x_np = standardized_curve_chemistry(data, train_indices, prepared)
    assessor_np = data.assessor[train_indices].astype(np.int64)
    wine_np = data.wine[train_indices].astype(np.int64)
    model = LowRankInteractionTimeQuery(
        cfg, n_features=x_np.shape[1], n_assessors=len(data.assessor_names), n_times=len(data.times)
    ).to(device)
    x = torch.from_numpy(x_np).to(device)
    assessor = torch.from_numpy(assessor_np).to(device)
    target_t = torch.from_numpy(target).to(device)
    unique_wines = np.unique(wine_np)
    wine_groups = [torch.from_numpy(np.flatnonzero(wine_np == w)).to(device) for w in unique_wines]
    count_map = {w: np.sum(wine_np == w) for w in unique_wines}
    sample_weight = torch.tensor(
        [1.0 / count_map[w] for w in wine_np], dtype=torch.float32, device=device
    )
    sample_weight /= sample_weight.mean()
    assessor_counts = np.bincount(assessor_np, minlength=len(data.assessor_names)).astype(
        np.float32
    )
    embedding_penalty_weight = torch.from_numpy(
        assessor_counts.max() / np.clip(assessor_counts, 1, None)
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        shared, interaction = model(x, assessor)
        prediction = shared + interaction
        if cfg.loss_mode == "mse":
            element = (prediction - target_t).square().mean(dim=1)
        else:
            element = nn.functional.huber_loss(
                prediction, target_t, delta=cfg.huber_delta, reduction="none"
            ).mean(dim=1)
        individual_loss = (element * sample_weight).mean()
        wine_losses = []
        for idx in wine_groups:
            if cfg.loss_mode == "mse":
                wine_losses.append(
                    (prediction[idx].mean(dim=0) - target_t[idx].mean(dim=0)).square().mean()
                )
            else:
                wine_losses.append(
                    nn.functional.huber_loss(
                        prediction[idx].mean(dim=0),
                        target_t[idx].mean(dim=0),
                        delta=cfg.huber_delta,
                    )
                )
        wine_mean_loss = torch.stack(wine_losses).mean()
        smooth = (prediction[:, 2:] - 2 * prediction[:, 1:-1] + prediction[:, :-2]).square().mean()
        derivative = nn.functional.huber_loss(
            prediction[:, 1:] - prediction[:, :-1],
            target_t[:, 1:] - target_t[:, :-1],
            delta=cfg.huber_delta,
        )
        if model.interaction_coefficients is not None:
            embedding_penalty = (
                model.interaction_coefficients.square().mean(dim=(1, 2)) * embedding_penalty_weight
            ).mean()
        elif model.assessor_embedding is None:
            embedding_penalty = torch.zeros((), device=device)
        else:
            embedding_penalty = (
                model.assessor_embedding.weight.square().mean(dim=1) * embedding_penalty_weight
            ).mean()
        loss = (
            individual_loss
            + cfg.wine_mean_lambda * wine_mean_loss
            + cfg.derivative_lambda * derivative
            + cfg.smooth_lambda * smooth
            + cfg.shared_correction_lambda * shared.square().mean()
            + cfg.interaction_lambda * interaction.square().mean()
            + cfg.embedding_lambda * embedding_penalty
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        history.append(
            {
                "epoch": epoch,
                "loss": float(loss.detach().cpu()),
                "individual_loss": float(individual_loss.detach().cpu()),
                "wine_mean_loss": float(wine_mean_loss.detach().cpu()),
                "derivative_loss": float(derivative.detach().cpu()),
                "shared_rms": float(shared.square().mean().sqrt().detach().cpu()),
                "interaction_rms": float(interaction.square().mean().sqrt().detach().cpu()),
            }
        )
    return (model, prepared, history)


def predict_interaction(data, indices, model, prepared: PreparedV2, device: str):
    indices = np.asarray(indices)
    base = predict_v2(data, indices, prepared)
    x = torch.from_numpy(standardized_curve_chemistry(data, indices, prepared)).to(device)
    assessor = torch.from_numpy(data.assessor[indices].astype(np.int64)).to(device)
    model.eval()
    with torch.no_grad():
        shared, interaction = model(x, assessor)
    return (
        base + 10.0 * shared.cpu().numpy() + 10.0 * interaction.cpu().numpy(),
        shared.cpu().numpy(),
        interaction.cpu().numpy(),
    )
