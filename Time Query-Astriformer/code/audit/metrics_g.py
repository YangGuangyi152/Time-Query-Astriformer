from __future__ import annotations
import numpy as np


def peak_midpoint(curve: np.ndarray, times: np.ndarray) -> float:
    peak = int(np.argmax(curve))
    level = float(curve[peak])
    left = peak
    right = peak
    while left > 0 and curve[left - 1] >= level:
        left -= 1
    while right < len(curve) - 1 and curve[right + 1] >= level:
        right += 1
    return float((times[left] + times[right]) / 2)


def curve_correlation(observed: np.ndarray, predicted: np.ndarray) -> float:
    x = np.asarray(observed, dtype=float) - np.mean(observed)
    y = np.asarray(predicted, dtype=float) - np.mean(predicted)
    denominator = np.linalg.norm(x) * np.linalg.norm(y)
    if denominator < 1e-12:
        return 0.0
    return float(np.dot(x, y) / denominator)


def per_curve_metrics(
    observed: np.ndarray, predicted: np.ndarray, times: np.ndarray
) -> dict[str, np.ndarray]:
    observed = np.asarray(observed, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    return {
        "full_curve_rmse": np.sqrt(np.mean((observed - predicted) ** 2, axis=1)),
        "full_curve_mae": np.mean(np.abs(observed - predicted), axis=1),
        "curve_correlation": np.asarray(
            [curve_correlation(x, y) for x, y in zip(observed, predicted)]
        ),
        "auc_mae": np.abs(np.trapz(observed, times, axis=1) - np.trapz(predicted, times, axis=1)),
        "im_mae": np.abs(observed.max(axis=1) - predicted.max(axis=1)),
        "tm_mae_s": np.asarray(
            [
                abs(peak_midpoint(x, times) - peak_midpoint(y, times))
                for x, y in zip(observed, predicted)
            ]
        ),
    }


def bootstrap_mean(values: np.ndarray, draws: np.ndarray) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    boot = values[draws].mean(axis=1)
    return (float(values.mean()), float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975)))


def bootstrap_gain_and_coverage(baseline: np.ndarray, augmented: np.ndarray, draws: np.ndarray):
    baseline = np.asarray(baseline, dtype=float)
    augmented = np.asarray(augmented, dtype=float)
    gain_by_wine = baseline - augmented
    baseline_boot = baseline[draws].mean(axis=1)
    augmented_boot = augmented[draws].mean(axis=1)
    gain_boot = baseline_boot - augmented_boot
    coverage_boot = gain_boot / np.maximum(baseline_boot, 1e-12)
    baseline_mean = baseline.mean(axis=0)
    augmented_mean = augmented.mean(axis=0)
    gain = baseline_mean - augmented_mean
    coverage = gain / np.maximum(baseline_mean, 1e-12)
    return {
        "baseline": baseline_mean,
        "augmented": augmented_mean,
        "gain": gain,
        "gain_ci_low": np.quantile(gain_boot, 0.025, axis=0),
        "gain_ci_high": np.quantile(gain_boot, 0.975, axis=0),
        "coverage": coverage,
        "coverage_ci_low": np.quantile(coverage_boot, 0.025, axis=0),
        "coverage_ci_high": np.quantile(coverage_boot, 0.975, axis=0),
        "gain_by_wine": gain_by_wine,
    }
