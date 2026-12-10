from __future__ import annotations
import math
from dataclasses import dataclass
import torch
from torch import nn


class FourierTimeEncoding(nn.Module):

    def __init__(self, d_model: int, n_frequencies: int = 8):
        super().__init__()
        self.register_buffer(
            "freq", 2.0 ** torch.arange(n_frequencies, dtype=torch.float32) * math.pi
        )
        self.proj = nn.Sequential(
            nn.Linear(1 + 2 * n_frequencies, d_model), nn.GELU(), nn.Linear(d_model, d_model)
        )

    def forward(self, times: torch.Tensor) -> torch.Tensor:
        z = times[:, None] * self.freq[None, :]
        feat = torch.cat([times[:, None], torch.sin(z), torch.cos(z)], dim=-1)
        return self.proj(feat)


class ChemicalTokenizer(nn.Module):

    def __init__(self, n_features: int, d_model: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_features, d_model))
        self.bias = nn.Parameter(torch.empty(n_features, d_model))
        self.feature_id = nn.Parameter(torch.empty(n_features, d_model))
        nn.init.normal_(self.weight, std=0.05)
        nn.init.normal_(self.bias, std=0.02)
        nn.init.normal_(self.feature_id, std=0.05)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, :, None] * self.weight[None] + self.bias[None] + self.feature_id[None]


class CrossReadout(nn.Module):

    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_model, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, query: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        out, weights = self.attn(
            query, tokens, tokens, need_weights=True, average_attn_weights=False
        )
        out = self.norm1(query + out)
        out = self.norm2(out + self.ff(out))
        return (out, weights)


@dataclass
class ModelOutput:
    prediction: torch.Tensor
    population: torch.Tensor
    assessor_main: torch.Tensor
    interaction: torch.Tensor
    population_attention: torch.Tensor | None = None
    interaction_attention: torch.Tensor | None = None


class AdditiveInteractionTimeQueryTransformer(nn.Module):

    def __init__(
        self,
        n_features: int = 15,
        n_assessors: int = 18,
        n_times: int = 150,
        d_model: int = 32,
        n_heads: int = 4,
        n_chem_layers: int = 1,
        dropout: float = 0.1,
        n_frequencies: int = 8,
        mode: str = "interaction",
        output_activation: str = "linear",
        interaction_center_samples: int = 18,
    ):
        super().__init__()
        if mode not in {"chemistry", "additive", "interaction"}:
            raise ValueError(f"Unknown mode: {mode}")
        self.mode = mode
        self.n_assessors = n_assessors
        self.output_activation = output_activation
        self.interaction_center_samples = interaction_center_samples
        self.tokenizer = ChemicalTokenizer(n_features, d_model)
        if n_chem_layers:
            layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=2 * d_model,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.chem_encoder = nn.TransformerEncoder(
                layer, num_layers=n_chem_layers, enable_nested_tensor=False
            )
        else:
            self.chem_encoder = nn.Identity()
        self.time_encoder = FourierTimeEncoding(d_model, n_frequencies)
        self.population_reader = CrossReadout(d_model, n_heads, dropout)
        self.population_head = nn.Linear(d_model, 1)
        self.assessor_embedding = nn.Embedding(n_assessors, d_model)
        self.assessor_head = nn.Sequential(
            nn.Linear(2 * d_model, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, 1)
        )
        self.interaction_reader = CrossReadout(d_model, n_heads, dropout)
        self.interaction_head = nn.Linear(d_model, 1)
        self.interaction_log_scale = nn.Parameter(torch.tensor(-2.0))
        self.register_buffer("times", torch.linspace(-1.0, 1.0, n_times))

    def centered_assessor_embeddings(self) -> torch.Tensor:
        return self.assessor_embedding.weight - self.assessor_embedding.weight.mean(
            dim=0, keepdim=True
        )

    def _assessor_main_all(self, time: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        p, t = (emb.shape[0], time.shape[0])
        te = time[None].expand(p, t, -1)
        pe = emb[:, None].expand(p, t, -1)
        raw = self.assessor_head(torch.cat([te, pe], dim=-1)).squeeze(-1)
        return raw - raw.mean(dim=0, keepdim=True)

    def _interaction_for_emb(self, tokens: torch.Tensor, time: torch.Tensor, emb: torch.Tensor):
        query = time[None] + emb[:, None, :]
        hidden, attention = self.interaction_reader(query, tokens)
        return (self.interaction_head(hidden).squeeze(-1), attention)

    def forward(self, x: torch.Tensor, assessor: torch.Tensor) -> ModelOutput:
        tokens = self.chem_encoder(self.tokenizer(x))
        time = self.time_encoder(self.times.to(x.device))
        query = time[None].expand(x.shape[0], -1, -1)
        pop_hidden, pop_attention = self.population_reader(query, tokens)
        population = self.population_head(pop_hidden).squeeze(-1)
        zeros = torch.zeros_like(population)
        main = zeros
        interaction = zeros
        int_attention = None
        centered_emb = self.centered_assessor_embeddings()
        if self.mode in {"additive", "interaction"}:
            main_all = self._assessor_main_all(time, centered_emb)
            main = main_all[assessor]
        if self.mode == "interaction":
            raw, int_attention = self._interaction_for_emb(tokens, time, centered_emb[assessor])
            b = x.shape[0]
            if self.training and self.interaction_center_samples < self.n_assessors:
                selected = torch.randperm(self.n_assessors, device=x.device)[
                    : self.interaction_center_samples
                ]
            else:
                selected = torch.arange(self.n_assessors, device=x.device)
            p = selected.numel()
            token_all = (
                tokens[:, None]
                .expand(b, p, -1, -1)
                .reshape(b * p, tokens.shape[1], tokens.shape[2])
            )
            emb_all = centered_emb[selected][None].expand(b, p, -1).reshape(b * p, -1)
            value_all, _ = self._interaction_for_emb(token_all, time, emb_all)
            centered_raw = raw - value_all.reshape(b, p, -1).mean(dim=1)
            interaction = torch.exp(self.interaction_log_scale) * centered_raw
        prediction = population + main + interaction
        if self.output_activation == "sigmoid":
            prediction = torch.sigmoid(prediction)
        return ModelOutput(prediction, population, main, interaction, pop_attention, int_attention)


class DirectCurveMLP(nn.Module):

    def __init__(
        self, n_features=15, n_assessors=18, n_times=150, hidden=64, dropout=0.1, use_assessor=True
    ):
        super().__init__()
        self.use_assessor = use_assessor
        self.assessor = nn.Embedding(n_assessors, 8) if use_assessor else None
        n_in = n_features + (8 if use_assessor else 0)
        self.net = nn.Sequential(
            nn.Linear(n_in, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_times),
        )

    def forward(self, x: torch.Tensor, assessor: torch.Tensor) -> ModelOutput:
        z = torch.cat([x, self.assessor(assessor)], dim=-1) if self.use_assessor else x
        pred = self.net(z)
        zero = torch.zeros_like(pred)
        return ModelOutput(pred, pred, zero, zero)


def count_parameters(model: nn.Module) -> int:
    return sum((p.numel() for p in model.parameters() if p.requires_grad))
