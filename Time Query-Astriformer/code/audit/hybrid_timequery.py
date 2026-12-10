from __future__ import annotations
import copy
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from torch import nn
from data import TrainOnlyStandardizer
from metrics import curve_metrics
from models import ChemicalTokenizer, CrossReadout, FourierTimeEncoding, count_parameters


@dataclass
class HybridConfig:
    d_model: int = 16
    n_heads: int = 4
    n_chem_layers: int = 1
    n_query_layers: int = 1
    dropout: float = 0.1
    n_frequencies: int = 8
    time_encoding: str = "fourier"
    input_transform: str = "raw"
    global_operator: str = "none"
    lr: float = 0.0005
    weight_decay: float = 0.01
    loss: str = "huber"
    smooth_lambda: float = 0.001
    correction_lambda: float = 0.01
    max_epochs: int = 400
    patience: int = 60
    min_epochs: int = 30
    base_pca_components: int = 5
    base_ridge_alpha: float = 100.0
    seed: int = 20260801


class ResidualCorrectionTimeQuery(nn.Module):

    def __init__(self, cfg: HybridConfig, n_times=150, n_features=15):
        super().__init__()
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
        if cfg.time_encoding == "fourier":
            self.time_encoder = FourierTimeEncoding(cfg.d_model, cfg.n_frequencies)
        elif cfg.time_encoding == "rbf":
            self.time_encoder = RBFTimeEncoding(cfg.d_model, cfg.n_frequencies)
        else:
            raise ValueError(f"Unknown time encoding: {cfg.time_encoding}")
        self.query_layers = nn.ModuleList(
            [CrossReadout(cfg.d_model, cfg.n_heads, cfg.dropout) for _ in range(cfg.n_query_layers)]
        )
        self.head = nn.Linear(cfg.d_model, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.global_operator = cfg.global_operator
        if cfg.global_operator in {"deeponet", "concat"}:
            self.branch = nn.Sequential(
                nn.Linear(n_features, cfg.d_model),
                nn.GELU(),
                nn.Linear(cfg.d_model, cfg.d_model),
                nn.LayerNorm(cfg.d_model),
            )
        if cfg.global_operator == "deeponet":
            self.operator_scale = nn.Parameter(torch.tensor(0.0))
        elif cfg.global_operator == "concat":
            self.concat_head = nn.Linear(2 * cfg.d_model, 1)
            nn.init.zeros_(self.concat_head.weight)
            nn.init.zeros_(self.concat_head.bias)
        elif cfg.global_operator != "none":
            raise ValueError(f"Unknown global operator: {cfg.global_operator}")
        self.register_buffer("times", torch.linspace(-1.0, 1.0, n_times))

    def forward(self, x):
        tokens = self.chem_encoder(self.tokenizer(x))
        query = self.time_encoder(self.times).unsqueeze(0).expand(x.shape[0], -1, -1)
        for layer in self.query_layers:
            query, _ = layer(query, tokens)
        correction = self.head(query).squeeze(-1)
        if self.global_operator == "deeponet":
            branch = self.branch(x)
            operator = torch.einsum("bd,btd->bt", branch, query) / np.sqrt(query.shape[-1])
            correction = correction + self.operator_scale * operator
        elif self.global_operator == "concat":
            branch = self.branch(x)[:, None].expand(-1, query.shape[1], -1)
            correction = correction + self.concat_head(torch.cat([query, branch], dim=-1)).squeeze(
                -1
            )
        return correction


class RBFTimeEncoding(nn.Module):

    def __init__(self, d_model: int, n_centers: int = 8):
        super().__init__()
        self.register_buffer("centers", torch.linspace(-1.0, 1.0, n_centers))
        spacing = 2.0 / max(n_centers - 1, 1)
        self.log_width = nn.Parameter(torch.tensor(float(np.log(max(spacing, 0.01)))))
        self.proj = nn.Sequential(
            nn.Linear(n_centers + 1, d_model), nn.GELU(), nn.Linear(d_model, d_model)
        )

    def forward(self, times: torch.Tensor) -> torch.Tensor:
        width = torch.exp(self.log_width).clamp_min(0.001)
        rbf = torch.exp(-0.5 * ((times[:, None] - self.centers[None]) / width) ** 2)
        return self.proj(torch.cat([times[:, None], rbf], dim=-1))


def transform_chemistry(x: np.ndarray, method: str) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if method == "raw":
        return x
    if method == "log1p":
        return np.log1p(np.clip(x, 0, None)).astype(np.float32)
    if method == "sqrt":
        return np.sqrt(np.clip(x, 0, None)).astype(np.float32)
    raise ValueError(f"Unknown chemistry transform: {method}")
