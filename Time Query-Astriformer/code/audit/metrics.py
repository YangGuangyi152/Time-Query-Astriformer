from __future__ import annotations
import numpy as np


def curve_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, wines: np.ndarray, times: np.ndarray
) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    per_wine_rmse = []
    per_wine_mae = []
    for wine in np.unique(wines):
        mask = wines == wine
        per_wine_rmse.append(np.sqrt(np.mean(err[mask] ** 2)))
        per_wine_mae.append(np.mean(np.abs(err[mask])))
    auc_true = np.trapz(y_true, x=times, axis=1)
    auc_pred = np.trapz(y_pred, x=times, axis=1)
    im_true, im_pred = (y_true.max(axis=1), y_pred.max(axis=1))
    tm_true = times[np.argmax(y_true, axis=1)]
    tm_pred = times[np.argmax(y_pred, axis=1)]
    denom = np.sum((y_true - y_true.mean()) ** 2)
    corr = [
        np.corrcoef(a, b)[0, 1] if np.std(a) > 0 and np.std(b) > 0 else np.nan
        for a, b in zip(y_true, y_pred)
    ]
    return {
        "wine_macro_rmse": float(np.mean(per_wine_rmse)),
        "wine_macro_mae": float(np.mean(per_wine_mae)),
        "pooled_rmse": float(np.sqrt(np.mean(err**2))),
        "pooled_mae": float(np.mean(np.abs(err))),
        "pooled_r2": float(1.0 - np.sum(err**2) / denom) if denom > 0 else float("nan"),
        "curve_correlation": float(np.nanmean(corr)),
        "auc_mae": float(np.mean(np.abs(auc_pred - auc_true))),
        "im_mae": float(np.mean(np.abs(im_pred - im_true))),
        "tm_mae_s": float(np.mean(np.abs(tm_pred - tm_true))),
    }
