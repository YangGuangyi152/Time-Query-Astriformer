from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
from metrics import curve_metrics


def peak_midpoint(curve: np.ndarray, times: np.ndarray, fraction: float) -> float:
    peak = int(np.argmax(curve))
    threshold = fraction * float(curve[peak])
    left = peak
    right = peak
    while left > 0 and curve[left - 1] >= threshold:
        left -= 1
    while right < len(curve) - 1 and curve[right + 1] >= threshold:
        right += 1
    return float((times[left] + times[right]) / 2)


def descriptors(curves: np.ndarray, times: np.ndarray) -> dict[str, np.ndarray]:
    curves = np.asarray(curves)
    return {
        "AUC": np.trapz(curves, times, axis=1),
        "Im": curves.max(axis=1),
        "Tm_legacy": times[np.argmax(curves, axis=1)].astype(float),
        "Tm_primary": np.asarray([peak_midpoint(curve, times, 1.0) for curve in curves]),
        "Tm_sensitivity_97_5": np.asarray([peak_midpoint(curve, times, 0.975) for curve in curves]),
    }


def curve_metrics_v2(y_true, y_pred, wine_ids, times):
    result = curve_metrics(y_true, y_pred, wine_ids, times)
    result["tm_legacy_mae_s"] = result.pop("tm_mae_s")
    true = descriptors(y_true, times)
    pred = descriptors(y_pred, times)
    result["auc_mae"] = float(np.mean(np.abs(true["AUC"] - pred["AUC"])))
    result["im_mae"] = float(np.mean(np.abs(true["Im"] - pred["Im"])))
    result["tm_primary_mae_s"] = float(np.mean(np.abs(true["Tm_primary"] - pred["Tm_primary"])))
    result["tm_sensitivity_97_5_mae_s"] = float(
        np.mean(np.abs(true["Tm_sensitivity_97_5"] - pred["Tm_sensitivity_97_5"]))
    )
    return result


def per_wine_metrics_v2(y_true, y_pred, wine_ids, times):
    rows = []
    for wine in np.unique(wine_ids):
        mask = wine_ids == wine
        rows.append(
            {
                "wine_id": int(wine),
                **curve_metrics_v2(y_true[mask], y_pred[mask], wine_ids[mask], times),
            }
        )
    return rows
