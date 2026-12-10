from __future__ import annotations
import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from torch import nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = ROOT
CONFIG_PATH = ROOT / "code/configs/time_query.json"
SOURCE_MODEL = Path(__file__).resolve().parent
ORIGINAL_MODEL = Path(__file__).resolve().parent
sys.path.insert(0, str(SOURCE_MODEL))
sys.path.insert(0, str(ORIGINAL_MODEL))
from astriformer_timequery import (
    IndependentCrossQueryLayer,
    StageExpert,
    continuous_time_features,
    load_original_model_class,
)

VARIANTS = (
    "full",
    "no_assessor_embedding",
    "no_descriptor_supervision",
    "smooth_only",
    "local_only",
    "fixed_fusion",
)
DESCRIPTORS = ("TI", "Tm", "Pt", "Im", "Tc", "FI")


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def time_masks(times: np.ndarray | torch.Tensor):
    return {
        "full_curve": times == times,
        "formation": times <= 10.0,
        "peak_hold": (times > 10.0) & (times <= 20.0),
        "late_decay": times > 20.0,
    }


def stage_loss_weights(times: torch.Tensor) -> torch.Tensor:
    weights = torch.zeros_like(times)
    for mask in (times <= 10.0, (times > 10.0) & (times <= 20.0), times > 20.0):
        weights[mask] = 1.0 / mask.sum()
    return weights / weights.mean()


from Time_Query_Astriformer import AuditedTimeQueryDecoder


class JointAstriformer(nn.Module):

    def __init__(self, config: dict, variant: str):
        super().__init__()
        FTTransformer = load_original_model_class()
        m = config["model"]
        self.variant = variant
        self.astriformer = FTTransformer(
            categories=[int(m["panelists"])],
            num_continuous=int(m["phenolics"]),
            dim=int(m["token_dimension"]),
            depth=int(m["encoder_depth"]),
            heads=int(m["encoder_heads"]),
            dim_head=int(m["attention_head_dimension"]),
            dim_out=6,
            num_special_tokens=2,
            attn_dropout=float(m["attention_dropout"]),
            ff_dropout=float(m["feedforward_dropout"]),
            num_residual_streams=int(m["hyperconnection_streams"]),
        )
        self.time_query = AuditedTimeQueryDecoder(m, variant)

    def effective_panelist(self, panelist: torch.Tensor) -> torch.Tensor:
        if self.variant == "no_assessor_embedding":
            return torch.zeros_like(panelist)
        return panelist

    def encode(self, panelist: torch.Tensor, chemistry: torch.Tensor) -> torch.Tensor:
        m = self.astriformer
        p = self.effective_panelist(panelist)
        categorical = m.categorical_embeds(p + m.categories_offset)
        numerical = m.numerical_embedder(chemistry)
        tokens = torch.cat((categorical, numerical), dim=1)
        cls = m.cls_token.expand(tokens.shape[0], -1, -1)
        return m.transformer(torch.cat((cls, tokens), dim=1))

    def forward(self, panelist, chemistry, times, return_details=False):
        tokens = self.encode(panelist, chemistry)
        cls = tokens[:, 0]
        metrics = torch.cat([head(cls) for head in self.astriformer.to_logits], dim=-1)
        trajectory = self.time_query(tokens, metrics, times, return_details=return_details)
        if not return_details:
            return (metrics, trajectory)
        return (metrics, trajectory)


def indices_for_wines(data: dict, wines) -> np.ndarray:
    return np.flatnonzero(data["eligible"] & np.isin(data["wine"], np.asarray(wines, int)))


def run_seed(repeat: int, fold: int) -> int:
    return 20268000 + 100 * repeat + fold


def fold_contract(config: dict, data: dict, repeat: int, fold: int):
    registry = pd.read_csv(ROOT / config["wine_split_registry"])
    frame = registry[(registry.repeat == repeat) & (registry.outer_fold == fold)].copy()
    locked = set(config["locked_wines_excluded_from_all_analysis"])
    frame = frame[~frame.wine_id.isin(locked)]
    test_wines = sorted(frame.loc[frame.outer_role == "test", "wine_id"].astype(int).tolist())
    development = frame[frame.outer_role == "development"]
    val_fold = int(config["early_stopping"]["selected_inner_fold"])
    validation_wines = sorted(
        development.loc[development.inner_validation_fold == val_fold, "wine_id"]
        .astype(int)
        .tolist()
    )
    fit_wines = sorted(
        development.loc[development.inner_validation_fold != val_fold, "wine_id"]
        .astype(int)
        .tolist()
    )
    fit_idx = indices_for_wines(data, fit_wines)
    validation_idx = indices_for_wines(data, validation_wines)
    test_idx = indices_for_wines(data, test_wines)
    if (
        set(fit_wines) & set(validation_wines)
        or set(fit_wines) & set(test_wines)
        or set(validation_wines) & set(test_wines)
    ):
        raise AssertionError("wine overlap")
    if len(test_idx) == 0 or len(validation_idx) == 0 or len(fit_idx) == 0:
        raise AssertionError("empty split")
    return (fit_idx, validation_idx, test_idx, fit_wines, validation_wines, test_wines)


def prepare_fold(data: dict, fit_idx: np.ndarray):
    x_scaler = StandardScaler().fit(data["chemistry"][fit_idx])
    y_scaler = MinMaxScaler().fit(data["descriptors"][fit_idx])
    x = x_scaler.transform(data["chemistry"]).astype(np.float32)
    y = y_scaler.transform(data["descriptors"]).astype(np.float32)
    return (x, y, x_scaler, y_scaler)


def scheduler_lr(epoch: int, max_epochs: int, base_lr: float, warmup: int) -> float:
    if epoch <= warmup:
        return base_lr * epoch / warmup
    progress = (epoch - warmup) / max(1, max_epochs - warmup)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def objective(metrics, curve, target_metrics, target_curve, times, config, variant):
    weights = config["loss_weights"]
    point = ((curve - target_curve).square() * stage_loss_weights(times)[None]).mean()
    first = F.mse_loss(curve[:, 1:] - curve[:, :-1], target_curve[:, 1:] - target_curve[:, :-1])
    second = F.mse_loss(
        curve[:, 2:] - 2 * curve[:, 1:-1] + curve[:, :-2],
        target_curve[:, 2:] - 2 * target_curve[:, 1:-1] + target_curve[:, :-2],
    )
    auc = F.mse_loss(
        torch.trapz(curve, times, dim=1) / 29.8, torch.trapz(target_curve, times, dim=1) / 29.8
    )
    peak = F.mse_loss(curve.max(1).values, target_curve.max(1).values)
    descriptor = F.mse_loss(metrics, target_metrics)
    descriptor_weight = (
        0.0 if variant == "no_descriptor_supervision" else float(weights["six_descriptor_mse"])
    )
    total = (
        float(weights["stage_balanced_point_mse"]) * point
        + float(weights["first_difference_mse"]) * first
        + float(weights["second_difference_mse"]) * second
        + float(weights["normalized_auc_mse"]) * auc
        + float(weights["maximum_intensity_mse"]) * peak
        + descriptor_weight * descriptor
    )
    return (
        total,
        {
            "curve_point": point,
            "first_difference": first,
            "second_difference": second,
            "auc": auc,
            "maximum_intensity": peak,
            "descriptor": descriptor,
        },
    )


def make_loader(data, x, y, indices, batch_size, seed, shuffle):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        TensorDataset(
            torch.from_numpy(data["panelist"][indices, None]),
            torch.from_numpy(x[indices]),
            torch.from_numpy(y[indices]),
            torch.from_numpy(data["curves_scaled"][indices]),
            torch.from_numpy(indices.astype(np.int64)),
        ),
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
    )


def predict(model, data, x, y_scaler, indices, device, batch_size=128):
    model.eval()
    times = torch.from_numpy(data["times"]).to(device)
    output = {key: [] for key in ("descriptors", "fused", "local", "smooth")}
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            ii = indices[start : start + batch_size]
            panelist = torch.from_numpy(data["panelist"][ii, None]).to(device)
            chemistry = torch.from_numpy(x[ii]).to(device)
            metric_scaled, details = model(panelist, chemistry, times, return_details=True)
            output["descriptors"].append(y_scaler.inverse_transform(metric_scaled.cpu().numpy()))
            output["fused"].append(details["curve"].cpu().numpy() * 10.0)
            output["local"].append(details["local_curve"].cpu().numpy() * 10.0)
            output["smooth"].append(details["smooth_curve"].cpu().numpy() * 10.0)
    result = {key: np.concatenate(value).astype(np.float32) for key, value in output.items()}
    result["local_weight"] = float(torch.sigmoid(model.time_query.local_gate).detach().cpu())
    result["smooth_weight"] = float(torch.sigmoid(model.time_query.functional_gate).detach().cpu())
    return result


def mean_curvewise_rmse(observed, predicted, wines, times, region="full_curve") -> float:
    mask = np.asarray(time_masks(times)[region])
    curve_rmse = np.sqrt(np.mean((predicted[:, mask] - observed[:, mask]) ** 2, axis=1))
    return float(
        pd.DataFrame({"wine": wines, "rmse": curve_rmse}).groupby("wine").rmse.mean().mean()
    )


def validation_losses(model, data, x, y, indices, device, config, variant):
    loader = make_loader(data, x, y, indices, int(config["optimization"]["batch_size"]), 1, False)
    times = torch.from_numpy(data["times"]).to(device)
    rows = []
    model.eval()
    with torch.no_grad():
        for panelist, chemistry, metrics, curve, _ in loader:
            panelist, chemistry = (panelist.to(device), chemistry.to(device))
            metrics, curve = (metrics.to(device), curve.to(device))
            pred_metrics, pred_curve = model(panelist, chemistry, times)
            total, parts = objective(
                pred_metrics, pred_curve, metrics, curve, times, config, variant
            )
            rows.append([float(total.cpu())] + [float(parts[key].cpu()) for key in parts])
    values = np.asarray(rows)
    names = [
        "total",
        "curve_point",
        "first_difference",
        "second_difference",
        "auc",
        "maximum_intensity",
        "descriptor",
    ]
    return {name: float(values[:, i].mean()) for i, name in enumerate(names)}


def train_one(config, data, variant, repeat, fold, device):
    seed = run_seed(repeat, fold)
    seed_all(seed)
    fit_idx, val_idx, test_idx, fit_wines, val_wines, test_wines = fold_contract(
        config, data, repeat, fold
    )
    x, y, x_scaler, y_scaler = prepare_fold(data, fit_idx)
    model = JointAstriformer(config, variant).to(device)
    optimizer = AdamW(
        model.parameters(),
        lr=float(config["optimization"]["learning_rate"]),
        weight_decay=float(config["optimization"]["weight_decay"]),
    )
    loader = make_loader(data, x, y, fit_idx, int(config["optimization"]["batch_size"]), seed, True)
    times = torch.from_numpy(data["times"]).to(device)
    max_epochs = int(config["early_stopping"]["max_epochs"])
    patience = int(config["early_stopping"]["patience"])
    min_improvement = float(config["early_stopping"]["minimum_improvement"])
    history = []
    best_state = None
    best_epoch = 0
    best_score = float("inf")
    remaining = patience
    started = time.time()
    for epoch in range(1, max_epochs + 1):
        lr = scheduler_lr(
            epoch,
            max_epochs,
            float(config["optimization"]["learning_rate"]),
            int(config["optimization"]["warmup_epochs"]),
        )
        for group in optimizer.param_groups:
            group["lr"] = lr
        model.train()
        epoch_rows = []
        for panelist, chemistry, metrics, curve, _ in loader:
            panelist, chemistry = (panelist.to(device), chemistry.to(device))
            metrics, curve = (metrics.to(device), curve.to(device))
            optimizer.zero_grad(set_to_none=True)
            pred_metrics, pred_curve = model(panelist, chemistry, times)
            total, parts = objective(
                pred_metrics, pred_curve, metrics, curve, times, config, variant
            )
            total.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(config["optimization"]["gradient_clip"])
            )
            optimizer.step()
            epoch_rows.append(
                [float(total.detach().cpu())] + [float(parts[key].detach().cpu()) for key in parts]
            )
        train_values = np.asarray(epoch_rows)
        component_names = [
            "total",
            "curve_point",
            "first_difference",
            "second_difference",
            "auc",
            "maximum_intensity",
            "descriptor",
        ]
        train_losses = {
            name: float(train_values[:, i].mean()) for i, name in enumerate(component_names)
        }
        val_result = predict(model, data, x, y_scaler, val_idx, device)
        val_rmse = mean_curvewise_rmse(
            data["curves"][val_idx], val_result["fused"], data["wine"][val_idx], data["times"]
        )
        val_losses = validation_losses(model, data, x, y, val_idx, device, config, variant)
        history.append(
            {
                "variant": variant,
                "repeat": repeat,
                "fold": fold,
                "seed": seed,
                "epoch": epoch,
                "learning_rate": lr,
                "validation_wine_macro_curvewise_rmse": val_rmse,
                **{f"train_{key}_loss": value for key, value in train_losses.items()},
                **{f"validation_{key}_loss": value for key, value in val_losses.items()},
            }
        )
        if val_rmse < best_score - min_improvement:
            best_score = val_rmse
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            remaining = patience
        else:
            remaining -= 1
        if epoch == 1 or epoch % 25 == 0:
            print(
                f"{variant} repeat={repeat} fold={fold} epoch={epoch} val_rmse={val_rmse:.4f} best={best_score:.4f}@{best_epoch}",
                flush=True,
            )
        if remaining <= 0:
            break
    if best_state is None:
        raise RuntimeError("no best state")
    model.load_state_dict(best_state)
    test_result = predict(model, data, x, y_scaler, test_idx, device)
    metadata = {
        "variant": variant,
        "repeat": repeat,
        "fold": fold,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_inner_validation_rmse": best_score,
        "elapsed_seconds": time.time() - started,
        "fit_wines": fit_wines,
        "early_validation_wines": val_wines,
        "outer_test_wines": test_wines,
        "n_fit_curves": len(fit_idx),
        "n_early_validation_curves": len(val_idx),
        "n_outer_test_curves": len(test_idx),
        "local_weight": test_result["local_weight"],
        "smooth_weight": test_result["smooth_weight"],
        "parameters": int(sum((p.numel() for p in model.parameters()))),
        "trainable_parameters": int(
            sum((p.numel() for p in model.parameters() if p.requires_grad))
        ),
        "x_mean": x_scaler.mean_.tolist(),
        "x_scale": x_scaler.scale_.tolist(),
        "descriptor_min": y_scaler.data_min_.tolist(),
        "descriptor_max": y_scaler.data_max_.tolist(),
    }
    return (model, pd.DataFrame(history), test_idx, test_result, metadata)


def save_prediction(data, indices, result, metadata, path: Path):
    np.savez_compressed(
        path,
        indices=indices.astype(np.int32),
        curve_id=data["curve_id"][indices],
        wine_id=data["wine"][indices].astype(np.int16),
        panelist_id=(data["panelist"][indices] + 1).astype(np.int16),
        times=data["times"],
        observed=data["curves"][indices],
        observed_descriptors=data["descriptors"][indices],
        predicted_descriptors=result["descriptors"],
        predicted_fused=result["fused"],
        predicted_local=result["local"],
        predicted_smooth=result["smooth"],
        local_weight=np.asarray(result["local_weight"], dtype=np.float32),
        smooth_weight=np.asarray(result["smooth_weight"], dtype=np.float32),
        metadata=np.asarray(json.dumps(metadata, ensure_ascii=False)),
    )


def audit_split_coverage(config, data):
    rows = []
    for repeat in range(int(config["outer_cv"]["repeats"])):
        seen = []
        for fold in range(int(config["outer_cv"]["folds_per_repeat"])):
            _, _, test_idx, fit_wines, val_wines, test_wines = fold_contract(
                config, data, repeat, fold
            )
            seen.extend(test_wines)
            rows.append(
                {
                    "repeat": repeat,
                    "fold": fold,
                    "n_fit_wines": len(fit_wines),
                    "n_early_validation_wines": len(val_wines),
                    "n_test_wines": len(test_wines),
                    "n_test_curves": len(test_idx),
                    "test_wines": ";".join(map(str, test_wines)),
                }
            )
        eligible_wines = sorted(set(data["wine"][data["eligible"]]))
        if sorted(seen) != eligible_wines or len(seen) != len(set(seen)):
            raise AssertionError(f"outer coverage failure repeat {repeat}")
    return pd.DataFrame(rows)


def load_inputs(config):
    from public_common import load_neural_inputs

    return load_neural_inputs(config)
