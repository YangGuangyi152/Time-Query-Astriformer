from __future__ import annotations
import argparse
import json
import math
import os
from functools import partial
from pathlib import Path
from random import randrange
from typing import Callable

import numpy as np
import pandas as pd
import torch
from torch import nn, cat
from torch.nn import Module, ModuleList
from torch.utils._pytree import tree_flatten, tree_unflatten
import torch.nn.functional as F
from einops import rearrange, repeat, reduce, einsum
from einops.layers.torch import Rearrange, Reduce

ROOT = Path(__file__).resolve().parent
FEATURES = [
    "GC",
    "GA",
    "EGC",
    "PB1",
    "C",
    "CA",
    "EGCG",
    "EC",
    "PB2",
    "VL",
    "ECG",
    "FA",
    "p_CA",
    "Q",
    "KF",
]
DESCRIPTORS = ["TI", "Tm", "Pt", "Im", "Tc", "FI"]
INPUT_DIVISORS = np.array([2, 2, 2, 3, 2, 2, 2, 3, 3, 2, 2, 2, 2, 2, 2], dtype=np.float32)
VERSION = os.environ.get("ASTRIFORMER_HYPER_VERSION", "0.2.1")
VARIANTS = (
    "full",
    "no_assessor_embedding",
    "no_descriptor_supervision",
    "smooth_only",
    "local_only",
    "fixed_fusion",
)
__all__ = ["TimeQueryAstriformer", "Astriformer", "Prediction", "load_model", "save_checkpoint"]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def set_version(version):
    global VERSION
    if version not in {"0.2.1", "0.3.16"}:
        raise ValueError(f"Unsupported hyper-connections version: {version}")
    VERSION = version


def exists(v):
    return v is not None


def divisible_by(num, den):
    return num % den == 0


def default(v, d):
    return v if exists(v) else d


def identity(t):
    return t


def add(x, y):
    return x + y


def get_expand_reduce_stream_functions(
    num_streams, add_stream_embed=False, dim=None, disable=False
):
    if num_streams == 1 or disable:
        return (nn.Identity(), nn.Identity())
    if add_stream_embed:
        assert exists(
            dim
        ), "`dim` must be passed into get_init_and_expand_reduce_stream_functions for returning an expansion function with stream embeddings added"
        expand_fn = StreamEmbed(num_streams, dim, expand_to_streams=True)
    else:
        expand_fn = Reduce(pattern="b ... -> (b s) ...", reduction="repeat", s=num_streams)
    reduce_fn = Reduce(pattern="(b s) ... -> b ...", reduction="sum", s=num_streams)
    return (expand_fn, reduce_fn)


def get_init_and_expand_reduce_stream_functions(
    num_streams, num_fracs=1, dim=None, add_stream_embed=False, disable=None
):
    disable = default(disable, num_streams == 1 and num_fracs == 1)
    hyper_conn_klass = HyperConnections if not disable else Residual
    init_hyper_conn_fn = partial(hyper_conn_klass, num_streams, num_fracs=num_fracs)
    expand_reduce_fns = get_expand_reduce_stream_functions(
        num_streams, add_stream_embed=add_stream_embed, dim=dim, disable=disable
    )
    if exists(dim):
        init_hyper_conn_fn = partial(init_hyper_conn_fn, dim=dim)
    return (init_hyper_conn_fn, *expand_reduce_fns)


class RMSNorm(Module):

    def __init__(self, dim):
        super().__init__()
        self.scale = dim**0.5
        self.gamma = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        return F.normalize(x, dim=-1) * self.scale * (self.gamma + 1)


class Residual(Module):

    def __init__(
        self,
        *args,
        branch: Module | None = None,
        residual_transform: Module | None = None,
        **kwargs,
    ):
        super().__init__()
        self.branch = branch
        self.residual_transform = default(residual_transform, nn.Identity())

    def width_connection(self, residuals):
        return (residuals, residuals, dict())

    def depth_connection(self, branch_output, residuals):
        return branch_output + self.residual_transform(residuals)

    def decorate_branch(self, branch: Callable):
        assert not exists(self.branch), "branch was already wrapped on init"

        def forward_and_add_residual(residual, *args, **kwargs):
            branch_input, add_residual = self.forward(residual)
            branch_output = branch(branch_input, *args, **kwargs)
            residual = add_residual(branch_output)
            return residual

        return forward_and_add_residual

    def forward(self, residuals, *branch_args, **branch_kwargs):
        branch_input, residuals, residual_kwargs = self.width_connection(residuals)

        def add_residual_fn(branch_out):
            (branch_out, *rest), tree_spec = tree_flatten(branch_out)
            branch_out = self.depth_connection(branch_out, residuals, **residual_kwargs)
            return tree_unflatten((branch_out, *rest), tree_spec)

        if not exists(self.branch):
            return (branch_input, add_residual_fn)
        branch_output = self.branch(branch_input, *branch_args, **branch_kwargs)
        return add_residual_fn(branch_output)


class HyperConnections(Module):

    def __init__(
        self,
        num_residual_streams,
        *,
        dim,
        branch: Module | None = None,
        layer_index=None,
        tanh=True,
        channel_first=False,
        dropout=0.0,
        residual_transform: Module | None = None,
        add_branch_out_to_residual=True,
        num_input_views=1,
        depth_residual_fn=add,
        num_fracs=1,
    ):
        super().__init__()
        self.branch = branch
        self.version = VERSION
        self.act = nn.Tanh() if tanh else nn.Identity()
        assert num_fracs >= 1
        self.num_fracs = num_fracs
        self.has_fracs = num_fracs > 1
        self.split_fracs = Rearrange("b ... (f d) -> b ... f d", f=num_fracs)
        self.merge_fracs = Rearrange("b ... f d -> b ... (f d)")
        assert divisible_by(
            dim, num_fracs
        ), f"feature dimension ({dim}) must be divisible by the `num_fracs` ({num_fracs})"
        dim //= num_fracs
        self.norm = RMSNorm(dim)
        assert num_residual_streams > 0, "`num_residual_streams` must be greater than 0"
        self.num_residual_streams = num_residual_streams
        init_residual_index = (
            default(layer_index, randrange(num_residual_streams)) % num_residual_streams
        )
        num_residual_streams_fracs = num_residual_streams * num_fracs
        num_input_views_fracs = num_input_views * num_fracs
        assert num_input_views >= 1
        self.num_input_views = num_input_views
        init_alpha0 = torch.zeros((num_residual_streams_fracs, num_input_views_fracs))
        init_alpha0[init_residual_index, :] = 1.0
        self.static_alpha = nn.Parameter(
            cat((init_alpha0, torch.eye(num_residual_streams_fracs)), dim=1)
        )
        self.dynamic_alpha_fn = nn.Parameter(
            torch.zeros(dim, num_residual_streams_fracs + num_input_views_fracs)
        )
        self.dynamic_alpha_scale = nn.Parameter(torch.ones(()) * 0.01)
        self.add_branch_out_to_residual = add_branch_out_to_residual
        if add_branch_out_to_residual:
            self.static_beta = nn.Parameter(torch.ones(num_residual_streams_fracs))
            dynamic_beta_shape = (dim,) if num_fracs == 1 else (dim, num_fracs)
            self.dynamic_beta_fn = nn.Parameter(torch.zeros(dynamic_beta_shape))
            self.dynamic_beta_scale = nn.Parameter(torch.ones(()) * 0.01)
        self.dropout = nn.Dropout(dropout)
        self.channel_first = channel_first
        self.residual_transform = default(residual_transform, nn.Identity())
        self.depth_residual_fn = depth_residual_fn

    def width_connection(self, residuals):
        streams = self.num_residual_streams
        maybe_transformed_residuals = self.residual_transform(residuals)
        if self.channel_first:
            residuals = rearrange(residuals, "b d ... -> b ... d")
        residuals = self.split_fracs(residuals)
        residuals = rearrange(residuals, "(b s) ... d -> b ... s d", s=streams)
        normed = self.norm(residuals)
        wc_weight = self.act(normed @ self.dynamic_alpha_fn)
        dynamic_alpha = wc_weight * self.dynamic_alpha_scale
        static_alpha = rearrange(self.static_alpha, "(f s) d -> f s d", s=streams)
        alpha = dynamic_alpha + static_alpha
        alpha = self.split_fracs(alpha)
        beta = None
        if self.add_branch_out_to_residual:
            dc_weight = self.act(normed @ self.dynamic_beta_fn)
            if not self.has_fracs:
                dc_weight = rearrange(dc_weight, "... -> ... 1")
            dynamic_beta = dc_weight * self.dynamic_beta_scale
            static_beta = rearrange(self.static_beta, "... (s f) -> ... s f", s=streams)
            beta = dynamic_beta + static_beta
        mix_h = einsum(alpha, residuals, "... f1 s f2 t, ... f1 s d -> ... f2 t d")
        if self.num_input_views == 1:
            branch_input, residuals = (mix_h[..., 0, :], mix_h[..., 1:, :])
        else:
            branch_input, residuals = (
                mix_h[..., : self.num_input_views, :],
                mix_h[..., self.num_input_views :, :],
            )
            branch_input = rearrange(branch_input, "b ... v d -> v b ... d")
        if self.channel_first:
            branch_input = rearrange(branch_input, "b ... d -> b d ...")
        branch_input = self.merge_fracs(branch_input)
        if self.version == "0.2.1":
            return (branch_input, maybe_transformed_residuals, dict(beta=beta))
        if self.channel_first:
            residuals = rearrange(residuals, "b ... f s d -> (b s) (f d) ...")
        else:
            residuals = rearrange(residuals, "b ... f s d -> (b s) ... (f d)")
        return (branch_input, residuals, dict(beta=beta))

    def depth_connection(self, branch_output, residuals, *, beta):
        assert self.add_branch_out_to_residual
        branch_output = self.split_fracs(branch_output)
        if self.channel_first:
            branch_output = rearrange(branch_output, "b d ... -> b ... d")
        output = einsum(branch_output, beta, "b ... f1 d, b ... f1 s f2 -> b ... f2 s d")
        output = rearrange(output, "b ... s d -> (b s) ... d")
        output = self.merge_fracs(output)
        if self.channel_first:
            output = rearrange(output, "b ... d -> b d ...")
        residuals = self.depth_residual_fn(output, residuals)
        return self.dropout(residuals)

    def decorate_branch(self, branch: Callable):
        assert not exists(self.branch), "branch was already wrapped on init"

        def forward_and_add_residual(residual, *args, **kwargs):
            branch_input, add_residual = self.forward(residual)
            branch_output = branch(branch_input, *args, **kwargs)
            residual = add_residual(branch_output)
            return residual

        return forward_and_add_residual

    def forward(self, residuals, *branch_args, **branch_kwargs):
        branch_input, residuals, residual_kwargs = self.width_connection(residuals)

        def add_residual_fn(branch_out):
            if not self.add_branch_out_to_residual:
                return branch_out
            (branch_out, *rest), tree_spec = tree_flatten(branch_out)
            branch_out = self.depth_connection(branch_out, residuals, **residual_kwargs)
            return tree_unflatten((branch_out, *rest), tree_spec)

        if not exists(self.branch):
            return (branch_input, add_residual_fn)
        branch_output = self.branch(branch_input, *branch_args, **branch_kwargs)
        return add_residual_fn(branch_output)


class StreamEmbed(Module):

    def __init__(self, num_streams, dim, channel_first=False, expand_to_streams=False):
        super().__init__()
        self.channel_first = channel_first
        self.num_streams = num_streams
        self.expand_to_streams = expand_to_streams
        self.stream_embed = nn.Parameter(torch.zeros(num_streams, dim))

    def forward(self, residuals):
        if self.expand_to_streams:
            residuals = repeat(residuals, "b ... -> (b s) ...", s=self.num_streams)
        if self.channel_first:
            residuals = rearrange(residuals, "(b s) d ... -> b ... s d", s=self.num_streams)
        else:
            residuals = rearrange(residuals, "(b s) ... d -> b ... s d", s=self.num_streams)
        residuals = residuals + self.stream_embed
        if self.channel_first:
            residuals = rearrange(residuals, "b ... s d -> (b s) d ...", s=self.num_streams)
        else:
            residuals = rearrange(residuals, "b ... s d -> (b s) ... d", s=self.num_streams)
        return residuals


class AttentionPoolReduceStream(Module):

    def __init__(self, num_streams, dim, channel_first=False):
        super().__init__()
        self.num_streams = num_streams
        self.channel_first = channel_first
        self.to_attn_logits = nn.Linear(dim, dim, bias=False)
        self.to_attn_logits.weight.data.copy_(torch.eye(dim))

    def forward(self, residuals):
        if self.channel_first:
            residuals = rearrange(residuals, "(b s) d ... -> b ... s d", s=self.num_streams)
        else:
            residuals = rearrange(residuals, "(b s) ... d -> b ... s d", s=self.num_streams)
        attn_logits = self.to_attn_logits(residuals)
        attn = attn_logits.softmax(dim=-2)
        residuals = reduce(residuals * attn, "b ... s d -> b ... d", "sum")
        if self.channel_first:
            residuals = rearrange(residuals, "b ... d -> b d ...")
        return residuals


HyperConnections.get_expand_reduce_stream_functions = staticmethod(
    get_expand_reduce_stream_functions
)
HyperConnections.get_init_and_expand_reduce_stream_functions = staticmethod(
    get_init_and_expand_reduce_stream_functions
)


class GEGLU(Module):

    def forward(self, x):
        x, gates = x.chunk(2, dim=-1)
        return x * F.gelu(gates)


def FeedForward(dim, mult=4, dropout=0.0):
    return nn.Sequential(
        nn.LayerNorm(dim),
        nn.Linear(dim, dim * mult * 2),
        GEGLU(),
        nn.Dropout(dropout),
        nn.Linear(dim * mult, dim),
    )


class Attention(Module):

    def __init__(self, dim, heads=8, dim_head=64, dropout=0.0):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.scale = dim_head ** (-0.5)
        self.norm = nn.LayerNorm(dim)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Linear(inner_dim, dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        h = self.heads
        x = self.norm(x)
        q, k, v = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, "b n (h d) -> b h n d", h=h), (q, k, v))
        q = q * self.scale
        sim = torch.einsum("b h i d, b h j d -> b h i j", q, k)
        attn = sim.softmax(dim=-1)
        dropped_attn = self.dropout(attn)
        out = torch.einsum("b h i j, b h j d -> b h i d", dropped_attn, v)
        out = rearrange(out, "b h n d -> b n (h d)", h=h)
        out = self.to_out(out)
        return (out, attn)


class Transformer(Module):

    def __init__(
        self, dim, depth, heads, dim_head, attn_dropout, ff_dropout, num_residual_streams=4
    ):
        super().__init__()
        init_hyper_conn, self.expand_streams, self.reduce_streams = (
            HyperConnections.get_init_and_expand_reduce_stream_functions(
                num_residual_streams, disable=num_residual_streams == 1
            )
        )
        self.layers = ModuleList([])
        for _ in range(depth):
            self.layers.append(
                ModuleList(
                    [
                        init_hyper_conn(
                            dim=dim,
                            branch=Attention(
                                dim, heads=heads, dim_head=dim_head, dropout=attn_dropout
                            ),
                        ),
                        init_hyper_conn(dim=dim, branch=FeedForward(dim, dropout=ff_dropout)),
                    ]
                )
            )

    def forward(self, x, return_attn=False):
        post_softmax_attns = []
        x = self.expand_streams(x)
        for attn, ff in self.layers:
            x, post_softmax_attn = attn(x)
            post_softmax_attns.append(post_softmax_attn)
            x = ff(x)
        x = self.reduce_streams(x)
        if not return_attn:
            return x
        return (x, torch.stack(post_softmax_attns))


class NumericalEmbedder(Module):

    def __init__(self, dim, num_numerical_types):
        super().__init__()
        self.weights = nn.Parameter(torch.randn(num_numerical_types, dim))
        self.biases = nn.Parameter(torch.randn(num_numerical_types, dim))

    def forward(self, x):
        x = rearrange(x, "b n -> b n 1")
        return x * self.weights + self.biases


class FTTransformer(Module):

    def __init__(
        self,
        *,
        categories,
        num_continuous,
        dim,
        depth,
        heads,
        dim_head=16,
        dim_out=1,
        num_special_tokens=2,
        attn_dropout=0.0,
        ff_dropout=0.0,
        num_residual_streams=4,
    ):
        super().__init__()
        assert all(map(lambda n: n > 0, categories)), "number of each category must be positive"
        assert len(categories) + num_continuous > 0, "input shape must not be null"
        self.num_categories = len(categories)
        self.num_unique_categories = sum(categories)
        self.num_special_tokens = num_special_tokens
        total_tokens = self.num_unique_categories + num_special_tokens
        if self.num_unique_categories > 0:
            categories_offset = F.pad(
                torch.tensor(list(categories)), (1, 0), value=num_special_tokens
            )
            categories_offset = categories_offset.cumsum(dim=-1)[:-1]
            self.register_buffer("categories_offset", categories_offset)
            self.categorical_embeds = nn.Embedding(total_tokens, dim)
        self.num_continuous = num_continuous
        if self.num_continuous > 0:
            self.numerical_embedder = NumericalEmbedder(dim, self.num_continuous)
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.transformer = Transformer(
            dim=dim,
            depth=depth,
            heads=heads,
            dim_head=dim_head,
            attn_dropout=attn_dropout,
            ff_dropout=ff_dropout,
            num_residual_streams=num_residual_streams,
        )
        self.to_logits = nn.ModuleList(
            [nn.Sequential(nn.LayerNorm(dim), nn.ReLU(), nn.Linear(dim, 1)) for _ in range(dim_out)]
        )

    def forward(self, x_categ, x_numer, return_attn=False):
        assert (
            x_categ.shape[-1] == self.num_categories
        ), f"you must pass in {self.num_categories} values for your categories input"
        xs = []
        if self.num_unique_categories > 0:
            x_categ = x_categ + self.categories_offset
            x_categ = self.categorical_embeds(x_categ)
            xs.append(x_categ)
        if self.num_continuous > 0:
            x_numer = self.numerical_embedder(x_numer)
            xs.append(x_numer)
        x = torch.cat(xs, dim=1)
        b = x.shape[0]
        cls_tokens = repeat(self.cls_token, "1 1 d -> b 1 d", b=b)
        x = torch.cat((cls_tokens, x), dim=1)
        x, attns = self.transformer(x, return_attn=True)
        x = x[:, 0]
        logits = [head(x) for head in self.to_logits]
        logits = torch.cat(logits, dim=-1)
        if not return_attn:
            return logits
        return (logits, attns)


def continuous_time_features(times: torch.Tensor, n_frequencies: int = 6) -> torch.Tensor:
    u = 2.0 * times / 29.8 - 1.0
    features = [u, u.square(), u.pow(3)]
    for k in range(n_frequencies):
        frequency = math.pi * 2**k
        features.extend((torch.sin(frequency * u), torch.cos(frequency * u)))
    return torch.stack(features, dim=-1)


class StageExpert(nn.Module):

    def __init__(self, dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, 2 * dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class IndependentCrossQueryLayer(nn.Module):

    def __init__(self, dim: int, heads: int, ff_dim: int, dropout: float):
        super().__init__()
        self.query_norm = nn.LayerNorm(dim)
        self.memory_norm = nn.LayerNorm(dim)
        self.cross_attention = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.attention_dropout = nn.Dropout(dropout)
        self.ff_norm = nn.LayerNorm(dim)
        self.feed_forward = nn.Sequential(
            nn.Linear(dim, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, query: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        update, _ = self.cross_attention(
            self.query_norm(query),
            self.memory_norm(memory),
            self.memory_norm(memory),
            need_weights=False,
        )
        query = query + self.attention_dropout(update)
        return query + self.feed_forward(self.ff_norm(query))


class AuditedTimeQueryDecoder(nn.Module):

    def __init__(self, config: dict, variant: str):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.variant = variant
        dim = int(config["token_dimension"])
        n_frequencies = int(config["time_frequencies"])
        time_dim = 3 + 2 * n_frequencies
        dropout = float(config["time_query_dropout"])
        rank = int(config["functional_rank"])
        self.n_frequencies = n_frequencies
        self.functional_rank = rank
        self.time_encoder = nn.Sequential(
            nn.Linear(time_dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim), nn.LayerNorm(dim)
        )
        self.panelist_projection = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))
        self.cls_projection = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))
        self.metric_projection = nn.Sequential(
            nn.LayerNorm(6), nn.Linear(6, dim), nn.GELU(), nn.Linear(dim, dim)
        )
        self.cross_decoder = nn.ModuleList(
            [
                IndependentCrossQueryLayer(
                    dim,
                    int(config["time_query_heads"]),
                    int(config["time_query_feedforward_dimension"]),
                    dropout,
                )
                for _ in range(int(config["time_query_layers"]))
            ]
        )
        self.decoder_norm = nn.LayerNorm(dim)
        self.coefficient_head = nn.Sequential(
            nn.LayerNorm(2 * dim),
            nn.Linear(2 * dim, 4 * dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * dim, rank),
        )
        self.basis_head = nn.Sequential(
            nn.Linear(time_dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, rank)
        )
        self.stage_experts = nn.ModuleList([StageExpert(dim, dropout) for _ in range(3)])
        self.local_gate = nn.Parameter(torch.tensor(0.0))
        self.functional_gate = nn.Parameter(torch.tensor(0.0))

    @staticmethod
    def routing_weights(times: torch.Tensor) -> torch.Tensor:
        centers = torch.tensor([5.0, 15.0, 25.0], device=times.device, dtype=times.dtype)
        return torch.softmax(-0.5 * ((times[:, None] - centers[None]) / 5.0).square(), dim=-1)

    def forward(self, encoded_tokens, six_metrics_scaled, times, return_details=False):
        batch_size = encoded_tokens.shape[0]
        raw_time = continuous_time_features(times, self.n_frequencies)
        base_query = self.time_encoder(raw_time)[None].expand(batch_size, -1, -1)
        cls_context = encoded_tokens[:, 0]
        panelist_context = encoded_tokens[:, 1]
        context = (
            self.cls_projection(cls_context)
            + self.panelist_projection(panelist_context)
            + self.metric_projection(six_metrics_scaled)
        )
        decoded = base_query + context[:, None]
        for layer in self.cross_decoder:
            decoded = layer(decoded, encoded_tokens)
        decoded = self.decoder_norm(decoded)
        expert_values = torch.stack([expert(decoded) for expert in self.stage_experts], dim=-1)
        routing = self.routing_weights(times)
        local_curve = (expert_values * routing[None]).sum(dim=-1)
        coefficients = self.coefficient_head(torch.cat([cls_context, panelist_context], dim=-1))
        basis = self.basis_head(raw_time)
        smooth_curve = torch.einsum("br,tr->bt", coefficients, basis) / math.sqrt(
            self.functional_rank
        )
        local_weight = torch.sigmoid(self.local_gate)
        smooth_weight = torch.sigmoid(self.functional_gate)
        if self.variant == "local_only":
            curve = local_curve
        elif self.variant == "smooth_only":
            curve = smooth_curve
        elif self.variant == "fixed_fusion":
            curve = 0.5 * local_curve + 0.5 * smooth_curve
        else:
            curve = local_weight * local_curve + smooth_weight * smooth_curve
        if not return_details:
            return curve
        return {
            "curve": curve,
            "local_curve": local_curve,
            "smooth_curve": smooth_curve,
            "local_weight": local_weight,
            "smooth_weight": smooth_weight,
            "routing_weights": routing,
            "decoded_time_queries": decoded,
        }


class Adapter(nn.Module):
    def __init__(self, dim=32, width=96):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, width),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(width, dim),
        )
        self.scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, hidden):
        return hidden + self.scale * self.net(hidden)


class TimeQueryNetwork(nn.Module):
    def __init__(self, architecture, teacher, adapter_width=96, variant=None):
        super().__init__()
        self.variant = variant
        self.teacher = teacher
        self.adapter = Adapter(architecture["token_dimension"], adapter_width)
        decoder_variant = variant if variant in {"local_only", "smooth_only"} else "fixed_fusion"
        self.decoder = AuditedTimeQueryDecoder(architecture, decoder_variant)

    def freeze_teacher(self):
        if self.variant == "no_semantic_initialization":
            return
        self.teacher.eval()
        for parameter in self.teacher.parameters():
            parameter.requires_grad_(False)

    def effective_panelist(self, panelist):
        return torch.zeros_like(panelist) if self.variant == "no_assessor_embedding" else panelist

    def predict_descriptors(self, panelist, chemistry):
        return self.teacher(self.effective_panelist(panelist), chemistry)

    def forward(self, panelist, chemistry, times, details=False):
        model = self.teacher
        panelist = self.effective_panelist(panelist)
        categorical = model.categorical_embeds(panelist + model.categories_offset)
        numerical = model.numerical_embedder(chemistry)
        cls = model.cls_token.expand(len(chemistry), -1, -1)
        hidden = model.transformer(torch.cat((cls, categorical, numerical), dim=1))
        descriptors = torch.cat([head(hidden[:, 0]) for head in model.to_logits], dim=-1)
        context = (
            torch.zeros_like(descriptors)
            if self.variant == "no_descriptor_context"
            else descriptors
        )
        curve = self.decoder(self.adapter(hidden), context, times, return_details=details)
        return descriptors, curve


class ModelBundle:
    def __init__(self, checkpoint=None, device="cpu"):
        path = (
            Path(checkpoint)
            if checkpoint is not None
            else ROOT / "models/Time_Query_Astriformer.pt"
        )
        if path.is_dir():
            path = path / "Time_Query_Astriformer.pt"
        self.path = path.resolve()
        self.directory = self.path.parent
        payload = torch.load(self.path, map_location="cpu", weights_only=True)
        self.config = payload["config"]
        self.is_curve = True
        self.device = torch.device(device)
        set_version(self.config["hyper_connections_version"])
        architecture = self.config["architecture"]
        self.panelist_count = int(architecture["panelists"])
        teacher = FTTransformer(
            categories=[self.panelist_count],
            num_continuous=architecture["phenolics"],
            dim=architecture["token_dimension"],
            depth=architecture["encoder_depth"],
            heads=architecture["encoder_heads"],
            dim_head=architecture["attention_head_dimension"],
            dim_out=6,
            num_special_tokens=2,
            attn_dropout=architecture["attention_dropout"],
            ff_dropout=architecture["feedforward_dropout"],
            num_residual_streams=architecture["hyperconnection_streams"],
        )
        self.model = TimeQueryNetwork(
            architecture, teacher, self.config.get("adapter_width", 96), self.config.get("variant")
        )
        self.model.load_state_dict(payload["state_dict"], strict=True)
        self.model.to(self.device).eval()
        self.preprocessing = {
            name: value.detach().cpu().numpy().copy()
            for name, value in payload["preprocessing"].items()
        }
        prep = self.preprocessing
        if prep["x_mean"].shape != (15,) or prep["x_scale"].shape != (15,):
            raise ValueError("The model requires 15 fitted input scaling parameters.")
        if any(not np.isfinite(value).all() for value in prep.values()):
            raise ValueError("Model preprocessing parameters must be finite.")
        if np.any(prep["x_scale"] <= 0):
            raise ValueError("Input scales must be positive.")
        grid = prep["times"]
        if grid.ndim != 1 or len(grid) == 0 or np.any(np.diff(grid) <= 0):
            raise ValueError("The model time grid must be nonempty and increasing.")
        if prep["panelist_prior"].shape != (self.panelist_count, len(grid)):
            raise ValueError("The panelist prior must match the panelists and time grid.")

    def predict(
        self,
        chemistry,
        panelist,
        times=None,
        raw_descriptors=True,
        batch_size=128,
        include_curves=True,
    ):
        chemistry = np.asarray(chemistry, dtype=np.float32)
        numeric_panelist = np.asarray(panelist, dtype=np.float64).reshape(-1)
        if (
            chemistry.shape != (len(numeric_panelist), 15)
            or len(chemistry) == 0
            or not np.isfinite(chemistry).all()
            or not np.isfinite(numeric_panelist).all()
            or np.any(numeric_panelist != np.floor(numeric_panelist))
            or np.any((numeric_panelist < 0) | (numeric_panelist >= self.panelist_count))
        ):
            raise ValueError(
                "Expected finite rows of 15 phenolics and valid known panelist indices."
            )
        if not isinstance(batch_size, (int, np.integer)) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")
        panelist = numeric_panelist.astype(np.int64)
        prep = self.preprocessing
        x = ((chemistry - prep["x_mean"]) / prep["x_scale"]).astype(np.float32)
        descriptors, curves = [], []
        if self.is_curve and include_curves:
            times = prep["times"] if times is None else np.asarray(times, dtype=np.float32)
            if (
                times.ndim != 1
                or len(times) == 0
                or not np.isfinite(times).all()
                or np.any(np.diff(times) <= 0)
                or times.min() < prep["times"][0] - 1e-5
                or times.max() > prep["times"][-1] + 1e-5
            ):
                raise ValueError(
                    "Query times must increase within the model's recorded time range."
                )
            times = np.clip(times, prep["times"][0], prep["times"][-1])
            t = torch.as_tensor(times, device=self.device)
        else:
            if times is not None:
                raise ValueError("Time queries require trajectory prediction.")
            times = None
        with torch.inference_mode():
            for start in range(0, len(x), batch_size):
                xx = torch.from_numpy(x[start : start + batch_size]).to(self.device)
                pp = torch.from_numpy(panelist[start : start + batch_size, None]).to(self.device)
                if self.is_curve and include_curves:
                    d, r = self.model(pp, xx, t)
                    prior = np.stack(
                        [
                            np.interp(times, prep["times"], prep["panelist_prior"][i])
                            for i in panelist[start : start + batch_size]
                        ]
                    ).astype(np.float32)
                    curves.append(r.cpu().numpy() * 10.0 + prior)
                elif self.is_curve:
                    d = self.model.predict_descriptors(pp, xx)
                else:
                    d = self.model(pp, xx)
                descriptors.append(d.cpu().numpy())
        d = np.concatenate(descriptors)
        if raw_descriptors:
            if "descriptor_min" not in prep:
                raise ValueError("Descriptor output scaling parameters are required.")
            scale = prep["descriptor_max"] - prep["descriptor_min"]
            scale = np.where(scale == 0.0, 1.0, scale)
            d = d * scale + prep["descriptor_min"]
        curve = np.concatenate(curves) if curves else None
        if not np.isfinite(d).all() or (curve is not None and not np.isfinite(curve).all()):
            raise RuntimeError("Model prediction produced nonfinite values.")
        return {
            "descriptors": d,
            "curves": curve,
            "times": times,
        }


class Prediction:
    def __init__(self, metadata, output, descriptor_names):
        self.descriptors = pd.concat(
            [metadata, pd.DataFrame(output["descriptors"], columns=descriptor_names)], axis=1
        )
        self.times = output["times"]
        self.trajectories = None
        if output["curves"] is not None:
            self.trajectories = metadata.loc[metadata.index.repeat(len(self.times))].reset_index(
                drop=True
            )
            self.trajectories["time_s"] = np.tile(self.times, len(metadata))
            self.trajectories["predicted_intensity"] = output["curves"].reshape(-1)

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.descriptors.to_csv(directory / "descriptor_predictions.csv", index=False)
        if self.trajectories is not None:
            self.trajectories.to_csv(directory / "trajectory_predictions.csv", index=False)


class _Predictor:
    def __init__(self, directory, device):
        self.bundle = ModelBundle(directory, device)
        cfg = self.bundle.config
        self.feature_names = tuple(
            name.replace("p-CA", "p_CA") for name in cfg.get("feature_names", FEATURES)
        )
        self.descriptor_names = tuple(cfg.get("descriptor_names", DESCRIPTORS))
        self.panelist_codes = tuple(f"P{i + 1:02d}" for i in range(self.bundle.panelist_count))
        self._lookup = dict(zip(self.panelist_codes, range(len(self.panelist_codes))))
        self._divisors = np.asarray(cfg["input_divisors"], dtype=np.float32)
        if (
            self._divisors.shape != (15,)
            or not np.isfinite(self._divisors).all()
            or np.any(self._divisors <= 0)
        ):
            raise ValueError("The bundle must contain 15 positive input divisors.")
        self.time_grid = self.bundle.preprocessing.get("times")
        if self.time_grid is not None:
            self.time_grid = self.time_grid.copy()

    def _prepare(self, chemistry, panelists, input_space):
        if isinstance(chemistry, (str, Path)):
            frame = pd.read_csv(chemistry)
        elif isinstance(chemistry, pd.DataFrame):
            frame = chemistry.copy()
        elif isinstance(chemistry, dict):
            try:
                frame = pd.DataFrame(chemistry)
            except ValueError:
                frame = pd.DataFrame([chemistry])
        else:
            values = np.asarray(chemistry, dtype=np.float32)
            if values.ndim == 1:
                values = values[None]
            if values.ndim != 2 or values.shape[1] != 15:
                raise ValueError(
                    "Array input must have 15 phenolic columns in feature_names order."
                )
            frame = pd.DataFrame(values, columns=self.feature_names)
        frame = frame.rename(columns={"p-CA": "p_CA", "K": "KF"}).reset_index(drop=True)
        if frame.columns.duplicated().any():
            raise ValueError("Input column names must be unique after normalising compound names.")
        missing = set(self.feature_names) - set(frame.columns)
        if missing:
            raise ValueError(f"Missing phenolic columns: {sorted(missing)}")
        chemistry = frame.loc[:, list(self.feature_names)].to_numpy(np.float32)
        if len(chemistry) == 0 or not np.isfinite(chemistry).all() or np.any(chemistry < 0):
            raise ValueError("Phenolic input must contain nonnegative, finite measurements.")
        if input_space == "analytical":
            chemistry = chemistry / self._divisors
        elif input_space != "model":
            raise ValueError("input_space must be 'analytical' or 'model'.")
        if panelists is None:
            if "panelist_code" not in frame:
                raise ValueError("Supply a panelist code or a panelist_code column.")
            panelists = frame.panelist_code.to_numpy()
        panelists = np.asarray(panelists, dtype=str).reshape(-1)
        if len(panelists) == 1:
            panelists = np.repeat(panelists, len(frame))
        if len(panelists) != len(frame):
            raise ValueError("Supply one panelist code or one code for each input row.")
        unknown = sorted(set(panelists) - set(self._lookup))
        if unknown:
            raise ValueError(f"Unknown panelist codes: {unknown}. Available codes are P01 to P18.")
        indices = np.asarray([self._lookup[code] for code in panelists], dtype=np.int64)
        metadata = frame[
            [name for name in ("wine_id", "technical_replicate") if name in frame]
        ].copy()
        if "wine_id" not in metadata:
            metadata.insert(0, "wine_id", np.arange(1, len(frame) + 1))
        metadata["panelist_code"] = panelists
        return chemistry, indices, metadata

    def predict(
        self, chemistry, panelists=None, times=None, input_space="analytical", batch_size=128
    ):
        chemistry, indices, metadata = self._prepare(chemistry, panelists, input_space)
        output = self.bundle.predict(chemistry, indices, times=times, batch_size=batch_size)
        return Prediction(metadata, output, self.descriptor_names)

    def predict_descriptors(
        self, chemistry, panelists=None, input_space="analytical", batch_size=128
    ):
        chemistry, indices, metadata = self._prepare(chemistry, panelists, input_space)
        output = self.bundle.predict(
            chemistry, indices, batch_size=batch_size, include_curves=False
        )
        return Prediction(metadata, output, self.descriptor_names).descriptors


class TimeQueryAstriformer(_Predictor):
    def __init__(self, checkpoint=None, device="cpu"):
        super().__init__(checkpoint, device)


class Astriformer(TimeQueryAstriformer):
    def predict(
        self, chemistry, panelists=None, times=None, input_space="analytical", batch_size=128
    ):
        if times is not None:
            raise ValueError("The descriptor-only interface does not accept time queries.")
        chemistry, indices, metadata = self._prepare(chemistry, panelists, input_space)
        output = self.bundle.predict(
            chemistry, indices, batch_size=batch_size, include_curves=False
        )
        return Prediction(metadata, output, self.descriptor_names)


def load_model(checkpoint=None, device="cpu", descriptors_only=False):
    predictor = Astriformer if descriptors_only else TimeQueryAstriformer
    return predictor(checkpoint, device)


def save_checkpoint(path, state_dict, preprocessing, config, frozen_teacher=None):
    payload = {
        "config": config,
        "state_dict": {key: value.detach().cpu().contiguous() for key, value in state_dict.items()},
        "preprocessing": {
            key: torch.as_tensor(value).detach().cpu().contiguous()
            for key, value in preprocessing.items()
        },
    }
    if frozen_teacher is not None:
        payload["frozen_teacher_state_dict"] = {
            key: value.detach().cpu().contiguous() for key, value in frozen_teacher.items()
        }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--input", type=Path, default=ROOT / "data/phenolics.csv")
    parser.add_argument("--panelists")
    parser.add_argument("--times")
    parser.add_argument("--descriptors-only", action="store_true")
    parser.add_argument("--input-space", choices=["analytical", "model"], default="analytical")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "predictions")
    args = parser.parse_args()
    model = load_model(args.checkpoint, args.device, args.descriptors_only)
    frame = pd.read_csv(args.input).rename(columns={"p-CA": "p_CA", "K": "KF"})
    if "technical_replicate" in frame:
        frame = frame.groupby("wine_id", sort=True, as_index=False)[FEATURES].mean()
    if "wine_id" not in frame:
        frame.insert(0, "wine_id", np.arange(1, len(frame) + 1))
    if args.panelists is not None or "panelist_code" not in frame:
        codes = (
            model.panelist_codes
            if args.panelists in (None, "all")
            else [code.strip() for code in args.panelists.split(",")]
        )
        frame = frame.loc[frame.index.repeat(len(codes))].reset_index(drop=True)
        frame["panelist_code"] = np.tile(codes, len(frame) // len(codes))
    times = [float(value) for value in args.times.split(",")] if args.times is not None else None
    prediction = model.predict(
        frame, times=times, input_space=args.input_space, batch_size=args.batch_size
    )
    prediction.save(args.output_dir)


if __name__ == "__main__":
    main()
