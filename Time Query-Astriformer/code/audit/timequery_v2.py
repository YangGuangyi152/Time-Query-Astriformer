from __future__ import annotations
import random
import sys
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from torch import nn
from data import TrainOnlyStandardizer
from hybrid_timequery import HybridConfig, ResidualCorrectionTimeQuery, transform_chemistry


@dataclass
class PreparedV2:
    train_indices: np.ndarray
    train_wines: np.ndarray
    assessor_effect: np.ndarray
    assessor_basis: np.ndarray
    assessor_coefficients: np.ndarray
    assessor_counts: np.ndarray
    scaler: TrainOnlyStandardizer
    pca: PCA
    ridge: Ridge
    train_chemistry: np.ndarray
    train_wine_target: np.ndarray
    train_base: np.ndarray
    input_transform: str
    base_mode: str
    population_curve: np.ndarray


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def interpretable_basis(times: np.ndarray, population_curve: np.ndarray) -> np.ndarray:
    peak = int(np.argmax(population_curve))
    late = np.zeros_like(times, dtype=float)
    if peak < len(times) - 1:
        late[peak:] = (times[peak:] - times[peak]) / max(times[-1] - times[peak], 1e-06)
    raw = np.column_stack(
        [
            np.ones_like(times),
            population_curve - population_curve.mean(),
            np.gradient(population_curve, times),
            late,
        ]
    )
    return np.linalg.qr(raw)[0].astype(np.float32)


def fit_lowdim_assessor_effect(data, train_indices: np.ndarray, shrinkage: float):
    curves = data.curves[train_indices].astype(np.float64) / 10.0
    wines = data.wine[train_indices]
    assessors = data.assessor[train_indices]
    wine_levels = np.sort(np.unique(wines))
    assessor_levels = np.arange(len(data.assessor_names))
    wine_means = np.stack([curves[wines == wine].mean(axis=0) for wine in wine_levels])
    population = wine_means.mean(axis=0)
    basis = interpretable_basis(data.times, population)
    intercept = np.ones((len(train_indices), 1))
    wine_dummy = np.column_stack([(wines == w).astype(float) for w in wine_levels[1:]])
    assessor_dummy = np.column_stack([(assessors == p).astype(float) for p in assessor_levels[1:]])
    design = np.column_stack([intercept, wine_dummy, assessor_dummy])
    coefficients = np.linalg.lstsq(design, curves, rcond=None)[0]
    raw_effect = np.zeros((len(assessor_levels), curves.shape[1]))
    raw_effect[1:] = coefficients[1 + len(wine_levels) - 1 :]
    raw_effect -= raw_effect.mean(axis=0, keepdims=True)
    lowdim_coeff = raw_effect @ basis
    counts = np.asarray(
        [np.unique(wines[assessors == p]).size for p in assessor_levels], dtype=float
    )
    factor = counts / (counts + shrinkage)
    lowdim_coeff *= factor[:, None]
    effect = lowdim_coeff @ basis.T
    effect -= effect.mean(axis=0, keepdims=True)
    return (effect.astype(np.float32), basis, lowdim_coeff.astype(np.float32), counts)


def prepare_v2(
    data,
    train_indices: np.ndarray,
    cfg: HybridConfig,
    assessor_shrinkage: float,
    base_mode: str = "pca_ridge",
) -> PreparedV2:
    if base_mode not in {"pca_ridge", "population_mean"}:
        raise ValueError(f"Unknown base mode: {base_mode}")
    train_indices = np.asarray(train_indices)
    assessor_effect, basis, assessor_coefficients, counts = fit_lowdim_assessor_effect(
        data, train_indices, assessor_shrinkage
    )
    train_wines = np.sort(np.unique(data.wine[train_indices]))
    train_chemistry, target = ([], [])
    for wine in train_wines:
        idx = train_indices[data.wine[train_indices] == wine]
        train_chemistry.append(data.chemistry[idx[0]])
        target.append((data.curves[idx] / 10.0 - assessor_effect[data.assessor[idx]]).mean(axis=0))
    train_chemistry = np.asarray(train_chemistry, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    scaler = TrainOnlyStandardizer().fit(
        transform_chemistry(train_chemistry, cfg.input_transform), train_wines
    )
    pca = PCA(cfg.base_pca_components, random_state=cfg.seed).fit(target)
    ridge = Ridge(alpha=cfg.base_ridge_alpha).fit(
        scaler.transform(transform_chemistry(train_chemistry, cfg.input_transform)),
        pca.transform(target),
    )
    pca_base = pca.inverse_transform(
        ridge.predict(scaler.transform(transform_chemistry(train_chemistry, cfg.input_transform)))
    ).astype(np.float32)
    population_curve = target.mean(axis=0).astype(np.float32)
    base = (
        pca_base
        if base_mode == "pca_ridge"
        else np.repeat(population_curve[None], len(train_wines), axis=0)
    )
    return PreparedV2(
        train_indices=train_indices,
        train_wines=train_wines,
        assessor_effect=assessor_effect,
        assessor_basis=basis,
        assessor_coefficients=assessor_coefficients,
        assessor_counts=counts,
        scaler=scaler,
        pca=pca,
        ridge=ridge,
        train_chemistry=train_chemistry,
        train_wine_target=target,
        train_base=base,
        input_transform=cfg.input_transform,
        base_mode=base_mode,
        population_curve=population_curve,
    )


def base_curve(prepared: PreparedV2, chemistry: np.ndarray) -> np.ndarray:
    if prepared.base_mode == "population_mean":
        return np.repeat(prepared.population_curve[None], len(chemistry), axis=0)
    z = prepared.scaler.transform(transform_chemistry(chemistry, prepared.input_transform))
    return prepared.pca.inverse_transform(prepared.ridge.predict(z)).astype(np.float32)


def predict_v2(data, indices, prepared: PreparedV2, model=None, device="cpu") -> np.ndarray:
    indices = np.asarray(indices)
    unique_wines = np.sort(np.unique(data.wine[indices]))
    chemistry = np.stack(
        [data.chemistry[np.flatnonzero(data.wine == wine)[0]] for wine in unique_wines]
    )
    wine_curve = base_curve(prepared, chemistry)
    if model is not None:
        z = prepared.scaler.transform(transform_chemistry(chemistry, prepared.input_transform))
        model.eval()
        with torch.no_grad():
            correction = model(torch.from_numpy(z).to(device)).cpu().numpy()
        wine_curve = wine_curve + correction
    mapping = {int(wine): wine_curve[i] for i, wine in enumerate(unique_wines)}
    prediction = np.stack(
        [
            mapping[int(wine)] + prepared.assessor_effect[int(assessor)]
            for wine, assessor in zip(data.wine[indices], data.assessor[indices])
        ]
    )
    return 10.0 * prediction


def train_timequery_v2_fixed_epochs(
    data,
    train_indices: np.ndarray,
    cfg: HybridConfig,
    assessor_shrinkage: float,
    epochs: int,
    device: str,
    chemistry_sd_by_wine: dict[int, np.ndarray] | None = None,
    noise_scale: float = 0.0,
    base_mode: str = "pca_ridge",
):
    seed_everything(cfg.seed)
    prepared = prepare_v2(data, train_indices, cfg, assessor_shrinkage, base_mode=base_mode)
    device_t = torch.device(device)
    model = ResidualCorrectionTimeQuery(cfg, n_times=len(data.times)).to(device_t)
    target = torch.from_numpy(prepared.train_wine_target - prepared.train_base).to(device_t)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    rng = np.random.default_rng(cfg.seed)
    losses = []
    for _ in range(epochs):
        chemistry = prepared.train_chemistry.copy()
        if chemistry_sd_by_wine is not None and noise_scale > 0:
            sd = np.stack([chemistry_sd_by_wine[int(w)] for w in prepared.train_wines])
            chemistry = np.clip(chemistry + rng.normal(0, noise_scale * sd), 0, None).astype(
                np.float32
            )
        z = prepared.scaler.transform(transform_chemistry(chemistry, prepared.input_transform))
        x = torch.from_numpy(z).to(device_t)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        correction = model(x)
        curve_loss = nn.functional.huber_loss(correction, target, delta=0.05)
        second = correction[:, 2:] - 2 * correction[:, 1:-1] + correction[:, :-2]
        loss = (
            curve_loss
            + cfg.smooth_lambda * second.square().mean()
            + cfg.correction_lambda * correction.square().mean()
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return (model, prepared, losses)
