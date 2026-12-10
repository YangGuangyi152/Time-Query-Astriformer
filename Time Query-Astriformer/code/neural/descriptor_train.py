from __future__ import annotations
import copy
import os
import time
from dataclasses import asdict
from typing import Any, Dict, List, Tuple
import numpy as np
from descriptor_utils import (
    Config,
    append_results_csv,
    count_params_torch,
    dump_json,
    ensure_dir,
    eval_metrics,
    make_split,
    onehot_from_int,
    preprocess_data,
    set_seed,
)


def _resolve_device(cfg: Config) -> str:
    if cfg.device != "auto":
        return cfg.device
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def cosine_warmup_schedule(
    epoch: int, num_warmup_epochs: int, total_epochs: int, num_cycles: float
) -> float:
    if epoch < num_warmup_epochs:
        return 1.0
    progress = float(epoch - num_warmup_epochs) / float(max(1, total_epochs - num_warmup_epochs))
    return max(0.0, 0.5 * (1.0 + np.cos(np.pi * num_cycles * 2.0 * progress)))


def _build_fttransformer(
    cfg: Config, num_continuous: int, num_panelists: int, use_categories: bool
) -> Any:
    from Time_Query_Astriformer import FTTransformer

    categories = [num_panelists] if use_categories else []
    return FTTransformer(
        categories=categories,
        num_continuous=num_continuous,
        dim=cfg.d_model,
        depth=cfg.depth,
        heads=cfg.heads,
        dim_head=cfg.dim_head,
        dim_out=6,
        num_special_tokens=cfg.num_special_tokens,
        attn_dropout=cfg.attn_dropout,
        ff_dropout=cfg.ff_dropout,
        num_residual_streams=cfg.num_residual_streams,
    )


def _train_transformer_one_run(cfg: Config) -> Tuple[Dict[str, float], Dict[str, Any]]:
    import torch
    import torch.nn as nn
    from torch.optim.lr_scheduler import LambdaLR
    from torch.utils.data import DataLoader, TensorDataset

    set_seed(cfg.seed)
    device = _resolve_device(cfg)
    X_num, X_id_int, y, groups, artifacts = preprocess_data(cfg)
    tr_idx, va_idx = make_split(cfg, n=X_num.shape[0], y=y, groups=groups)
    P = len(artifacts.panelist_mapping) + (1 if cfg.use_unk else 0)
    if cfg.id_mode == "embedding":
        use_categories = True
        x_categ = X_id_int.reshape(-1, 1).astype(np.int64, copy=False)
        x_num = X_num
    elif cfg.id_mode == "none":
        use_categories = False
        x_categ = np.empty((X_num.shape[0], 0), dtype=np.int64)
        x_num = X_num
    elif cfg.id_mode == "onehot":
        use_categories = False
        x_categ = np.empty((X_num.shape[0], 0), dtype=np.int64)
        oh = onehot_from_int(X_id_int, num_classes=P)
        x_num = np.concatenate([X_num, oh], axis=1).astype(np.float32, copy=False)
    else:
        raise ValueError(f"Unknown id_mode={cfg.id_mode}")
    Xc_tr = torch.tensor(x_categ[tr_idx], dtype=torch.long)
    Xc_va = torch.tensor(x_categ[va_idx], dtype=torch.long)
    Xn_tr = torch.tensor(x_num[tr_idx], dtype=torch.float32)
    Xn_va = torch.tensor(x_num[va_idx], dtype=torch.float32)
    y_tr = torch.tensor(y[tr_idx], dtype=torch.float32)
    y_va = torch.tensor(y[va_idx], dtype=torch.float32)
    ds_tr = TensorDataset(Xc_tr, Xn_tr, y_tr)
    ds_va = TensorDataset(Xc_va, Xn_va, y_va)
    g = torch.Generator().manual_seed(cfg.seed)
    dl_tr = DataLoader(ds_tr, batch_size=cfg.batch_size, shuffle=True, generator=g)
    dl_va = DataLoader(ds_va, batch_size=cfg.batch_size, shuffle=False)
    model = _build_fttransformer(
        cfg, num_continuous=int(x_num.shape[1]), num_panelists=int(P), use_categories=use_categories
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = LambdaLR(
        optimizer,
        lr_lambda=lambda e: cosine_warmup_schedule(
            e,
            num_warmup_epochs=cfg.warmup_epochs,
            total_epochs=cfg.epochs,
            num_cycles=cfg.num_cycles,
        ),
    )
    loss_fn = nn.MSELoss()
    best_val_loss = float("inf")
    best_epoch = -1
    best_state = None
    t0 = time.time()
    for epoch in range(cfg.epochs):
        model.train()
        total_loss = 0.0
        train_preds, train_labels = ([], [])
        for cat, cont, yy in dl_tr:
            cat, cont, yy = (cat.to(device), cont.to(device), yy.to(device))
            optimizer.zero_grad(set_to_none=True)
            pred = model(cat, cont)
            if torch.isnan(pred).any():
                raise RuntimeError(
                    "NaN detected in model predictions! Check data or reduce learning rate."
                )
            loss = loss_fn(pred, yy)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.grad_clip)
            optimizer.step()
            total_loss += float(loss.item()) * int(yy.size(0))
            train_preds.append(pred.detach().cpu())
            train_labels.append(yy.detach().cpu())
        model.eval()
        val_loss = 0.0
        val_preds, val_labels = ([], [])
        with torch.no_grad():
            for cat, cont, yy in dl_va:
                cat, cont, yy = (cat.to(device), cont.to(device), yy.to(device))
                pred = model(cat, cont)
                val_loss += float(loss_fn(pred, yy).item()) * int(yy.size(0))
                val_preds.append(pred.detach().cpu())
                val_labels.append(yy.detach().cpu())
        y_train_pred = torch.cat(train_preds).numpy()
        y_train_true = torch.cat(train_labels).numpy()
        y_val_pred = torch.cat(val_preds).numpy()
        y_val_true = torch.cat(val_labels).numpy()
        if artifacts.y_scaler is not None:
            y_train_pred = artifacts.y_scaler.inverse_transform(y_train_pred)
            y_train_true = artifacts.y_scaler.inverse_transform(y_train_true)
            y_val_pred = artifacts.y_scaler.inverse_transform(y_val_pred)
            y_val_true = artifacts.y_scaler.inverse_transform(y_val_true)
        metrics_val = eval_metrics(y_val_true, y_val_pred)
        avg_train_loss = total_loss / max(1, len(tr_idx))
        avg_val_loss = val_loss / max(1, len(va_idx))
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_epoch = epoch + 1
            best_state = copy.deepcopy(model.state_dict())
            ensure_dir(cfg.out_dir)
            ckpt_path = os.path.join(cfg.out_dir, f"{cfg.run_name}.best.pth")
            torch.save(best_state, ckpt_path)
        scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"[{cfg.run_name}] Epoch {epoch + 1:03d}/{cfg.epochs} TrainLoss={avg_train_loss:.4f} ValLoss={avg_val_loss:.4f} ValR2_macro={metrics_val['r2_macro']:.4f} LR={current_lr:.6e}"
        )
    train_seconds = time.time() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    preds = []
    with torch.no_grad():
        for cat, cont, _yy in dl_va:
            pred = model(cat.to(device), cont.to(device))
            preds.append(pred.detach().cpu().numpy())
    y_pred = np.concatenate(preds, axis=0).astype(np.float32)
    y_true = y[va_idx]
    if artifacts.y_scaler is not None:
        y_true = artifacts.y_scaler.inverse_transform(y_true)
        y_pred = artifacts.y_scaler.inverse_transform(y_pred)
    metrics = eval_metrics(y_true, y_pred)
    extra = {
        "best_epoch": int(best_epoch),
        "val_loss_best": float(best_val_loss),
        "train_seconds": float(train_seconds),
        "n_params": int(count_params_torch(model)),
        "n_train": int(len(tr_idx)),
        "n_val": int(len(va_idx)),
        "device": device,
    }
    return (metrics, extra)


def _train_xgboost_one_run(cfg: Config) -> Tuple[Dict[str, float], Dict[str, Any]]:
    set_seed(cfg.seed)
    X_num, X_id_int, y, groups, artifacts = preprocess_data(cfg)
    tr_idx, va_idx = make_split(cfg, n=X_num.shape[0], y=y, groups=groups)
    if cfg.id_mode == "none":
        X = X_num
    elif cfg.id_mode == "onehot":
        P = len(artifacts.panelist_mapping) + (1 if cfg.use_unk else 0)
        oh = onehot_from_int(X_id_int, num_classes=P)
        X = np.concatenate([X_num, oh], axis=1).astype(np.float32, copy=False)
    else:
        raise ValueError("XGB ablation only supports id_mode in {'onehot','none'}.")
    try:
        import xgboost as xgb
    except Exception as e:
        raise ImportError("Need `pip install xgboost` for model_type=xgboost") from e
    params = dict(
        n_estimators=cfg.xgb_n_estimators,
        learning_rate=cfg.xgb_learning_rate,
        max_depth=cfg.xgb_max_depth,
        subsample=cfg.xgb_subsample,
        colsample_bytree=cfg.xgb_colsample_bytree,
        reg_lambda=cfg.xgb_reg_lambda,
        random_state=cfg.seed,
        objective="reg:squarederror",
        tree_method="auto",
    )
    t0 = time.time()
    models = []
    for k in range(6):
        m = xgb.XGBRegressor(**params)
        m.fit(X[tr_idx], y[tr_idx, k])
        models.append(m)
    y_pred = np.stack([m.predict(X[va_idx]) for m in models], axis=1).astype(np.float32)
    train_seconds = time.time() - t0
    y_true = y[va_idx]
    if artifacts.y_scaler is not None:
        y_true = artifacts.y_scaler.inverse_transform(y_true)
        y_pred = artifacts.y_scaler.inverse_transform(y_pred)
    metrics = eval_metrics(y_true, y_pred)
    extra = {
        "best_epoch": -1,
        "val_loss_best": float("nan"),
        "train_seconds": float(train_seconds),
        "n_params": -1,
        "n_train": int(len(tr_idx)),
        "n_val": int(len(va_idx)),
        "device": "cpu",
    }
    return (metrics, extra)


def train_one_run(cfg: Config) -> Dict[str, Any]:
    ensure_dir(cfg.out_dir)
    dump_json(os.path.join(cfg.out_dir, f"{cfg.run_name}.config.json"), asdict(cfg))
    if cfg.model_type == "transformer":
        metrics, extra = _train_transformer_one_run(cfg)
    elif cfg.model_type == "xgboost":
        metrics, extra = _train_xgboost_one_run(cfg)
    else:
        raise ValueError(f"Unknown model_type={cfg.model_type}")
    row: Dict[str, Any] = {}
    row.update(asdict(cfg))
    row.update(metrics)
    row.update(extra)
    return row


def run_many(configs: List[Config]) -> None:
    for cfg in configs:
        row = train_one_run(cfg)
        print(
            f"[DONE {cfg.run_name}] model={cfg.model_type} id={cfg.id_mode} R2_macro={row['r2_macro']:.4f} MAE_macro={row['mae_macro']:.4f} best_epoch={row.get('best_epoch', -1)} sec={row['train_seconds']:.1f}"
        )
        append_results_csv(cfg.results_csv, row)


def make_ablation_5(base: Config) -> List[Config]:

    def clone(**kw) -> Config:
        d = asdict(base)
        d.update(kw)
        return Config(**d)

    return [
        clone(
            run_name=f"{base.run_name}.tr.embedding", model_type="transformer", id_mode="embedding"
        ),
        clone(run_name=f"{base.run_name}.tr.onehot", model_type="transformer", id_mode="onehot"),
        clone(run_name=f"{base.run_name}.tr.none", model_type="transformer", id_mode="none"),
        clone(run_name=f"{base.run_name}.xgb.onehot", model_type="xgboost", id_mode="onehot"),
        clone(run_name=f"{base.run_name}.xgb.none", model_type="xgboost", id_mode="none"),
    ]
