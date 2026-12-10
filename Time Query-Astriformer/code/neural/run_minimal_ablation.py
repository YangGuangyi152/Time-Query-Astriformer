from __future__ import annotations
import argparse
import copy
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.optim import AdamW
import train_staged_fold as S

ROOT = S.ROOT
OUT = ROOT / "minimal_ablation"
VARIANTS = [
    "no_assessor_embedding",
    "no_descriptor_context",
    "no_semantic_initialization",
    "local_only",
    "smooth_only",
]


class AblatedStaged(S.TimeQueryNetwork):
    def __init__(self, cfg, teacher, variant):
        if variant not in VARIANTS:
            raise ValueError(variant)
        super().__init__(cfg["model"], teacher, 96, variant)


def predict(model, data, x, y_scaler, indices, panelist_prior, device):
    model.eval()
    time = torch.from_numpy(data["times"]).to(device)
    curves, descriptors = ([], [])
    with torch.no_grad():
        for start in range(0, len(indices), 128):
            ii = indices[start : start + 128]
            panelist = torch.from_numpy(data["panelist"][ii, None]).to(device)
            chemistry = torch.from_numpy(x[ii]).to(device)
            d, curve = model(panelist, chemistry, time)
            descriptors.append(d.cpu().numpy())
            curves.append(curve.cpu().numpy() * 10.0 + panelist_prior[data["panelist"][ii]])
    return (np.concatenate(curves), y_scaler.inverse_transform(np.concatenate(descriptors)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--fold", type=int, choices=[0, 2, 4], required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-epochs", type=int, default=100)
    args = parser.parse_args()
    cfg = json.loads(S.CONTRACT.read_text())
    data = S.O.load_inputs(cfg)
    fit, validation, test, fit_wines, validation_wines, test_wines = S.O.fold_contract(
        cfg, data, 0, args.fold
    )
    x, y, _, y_scaler = S.O.prepare_fold(data, fit)
    requested = args.device
    if requested == "auto":
        requested = (
            "cuda"
            if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available() else "cpu"
        )
    if requested == "cuda" and (not torch.cuda.is_available()):
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device(requested)
    seed = 20269700 + args.fold + 100 * VARIANTS.index(args.variant)
    S.seed_all(seed)
    teacher = S.O.JointAstriformer(cfg, "fixed_fusion").astriformer
    if args.variant != "no_semantic_initialization":
        teacher.load_state_dict(
            torch.load(
                ROOT / f"development/repeat0_fold{args.fold}/teacher.pth",
                map_location="cpu",
                weights_only=False,
            )["state_dict"]
        )
    model = AblatedStaged(cfg, teacher, args.variant).to(device)
    model.freeze_teacher()
    panelist_prior = S.prior(data, fit)
    loader = S.loader(data, x, y, fit, 128, seed, True)
    optimizer = AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=0.0007, weight_decay=0.0001
    )
    time = torch.from_numpy(data["times"]).to(device)
    best_state, best_rmse, best_epoch, patience = (None, float("inf"), 0, 30)
    history = []
    for epoch in range(1, args.max_epochs + 1):
        model.train()
        if args.variant != "no_semantic_initialization":
            model.teacher.eval()
        losses = []
        for panelist, chemistry, _, target_curve, global_index in loader:
            panelist, chemistry = (panelist.to(device), chemistry.to(device))
            target_curve = target_curve.to(device)
            prior_scaled = torch.from_numpy(
                panelist_prior[data["panelist"][global_index.numpy()]] / 10.0
            ).to(device)
            target_residual = target_curve - prior_scaled
            optimizer.zero_grad()
            _, predicted = model(panelist, chemistry, time)
            loss = S.curve_loss(predicted, target_residual, time)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        factor = (
            min(1.0, epoch / 15.0)
            * 0.5
            * (1.0 + np.cos(np.pi * max(0, epoch - 15) / max(1, args.max_epochs - 15)))
        )
        for group in optimizer.param_groups:
            group["lr"] = 0.0007 * factor
        val_curve, _ = predict(model, data, x, y_scaler, validation, panelist_prior, device)
        val_rmse = S.O.mean_curvewise_rmse(
            data["curves"][validation], val_curve, data["wine"][validation], data["times"]
        )
        history.append(
            {
                "epoch": epoch,
                "train_curve_loss": np.mean(losses),
                "validation_curve_rmse": val_rmse,
                "lr": optimizer.param_groups[0]["lr"],
            }
        )
        if val_rmse < best_rmse - 1e-05:
            best_rmse, best_epoch = (val_rmse, epoch)
            best_state = copy.deepcopy(model.state_dict())
            patience = 30
        else:
            patience -= 1
        if patience <= 0:
            break
    if best_state is None:
        raise RuntimeError("No ablation checkpoint selected")
    model.load_state_dict(best_state)
    predicted, descriptor_head = predict(model, data, x, y_scaler, test, panelist_prior, device)
    metrics = {
        stage: S.O.mean_curvewise_rmse(
            data["curves"][test], predicted, data["wine"][test], data["times"], stage
        )
        for stage in ["full_curve", "formation", "peak_hold", "late_decay"]
    }
    metadata = {
        "variant": args.variant,
        "repeat": 0,
        "fold": args.fold,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_inner_validation_rmse": best_rmse,
        "fit_wines": fit_wines,
        "validation_wines": validation_wines,
        "test_wines": test_wines,
        "teacher_reused": args.variant != "no_semantic_initialization",
        "teacher_frozen": args.variant != "no_semantic_initialization",
        "panelist_prior_retained": True,
        "max_epochs": args.max_epochs,
        **metrics,
    }
    directory = OUT / args.variant / f"repeat0_fold{args.fold}"
    directory.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(directory / "history.csv", index=False)
    (directory / "metrics.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    np.savez_compressed(
        directory / "test_predictions.npz",
        indices=test,
        wine_id=data["wine"][test],
        panelist_id=data["panelist"][test] + 1,
        times=data["times"],
        observed=data["curves"][test],
        observed_descriptors=data["descriptors"][test],
        predicted_descriptors=descriptor_head,
        predicted=predicted,
    )
    torch.save({"state_dict": model.state_dict(), "metadata": metadata}, directory / "model.pth")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
