from __future__ import annotations
import json
import math
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

BOOTSTRAPS = 5000
BOOT_SEED = 20260816


def stage_masks(times):
    return {
        "full_curve": np.ones(len(times), dtype=bool),
        "formation": times <= 10.0,
        "peak_hold": (times > 10.0) & (times <= 20.0),
        "late_decay": times > 20.0,
    }


def extract_descriptors(curves: np.ndarray, times: np.ndarray) -> np.ndarray:
    y = np.asarray(curves, float)
    t = np.asarray(times, float)
    if y.ndim == 1:
        y = y[None]
    dt = float(np.median(np.diff(t)))
    im = np.max(y, axis=1)
    tm = t[np.argmax(y, axis=1)]
    ti = np.trapz(y, t, axis=1)
    pt = np.sum(y >= 0.85 * im[:, None], axis=1) * dt
    total = np.sum(y, axis=1)
    tc = np.divide(
        np.sum(y * t[None], axis=1), total, out=np.full(len(y), np.nan), where=np.abs(total) > 1e-12
    )
    derivatives = np.diff(y, axis=1) / np.diff(t)[None]
    mean_derivative = np.mean(derivatives, axis=1, keepdims=True)
    fi = np.sqrt(np.sum((derivatives - mean_derivative) ** 2, axis=1) / y.shape[1])
    return np.column_stack([ti, tm, pt, im, tc, fi])


def ccc(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    finite = np.isfinite(x) & np.isfinite(y)
    x, y = (x[finite], y[finite])
    if len(x) < 3:
        return np.nan
    vx, vy = (np.var(x), np.var(y))
    denom = vx + vy + (np.mean(x) - np.mean(y)) ** 2
    if denom <= 0:
        return np.nan
    return float(2.0 * np.mean((x - np.mean(x)) * (y - np.mean(y))) / denom)


def bootstrap_mean(values, rng, n_boot=BOOTSTRAPS):
    values = np.asarray(values, float)
    boot = np.mean(values[rng.integers(0, len(values), size=(n_boot, len(values)))], axis=1)
    return (
        float(np.mean(values)),
        float(np.quantile(boot, 0.025)),
        float(np.quantile(boot, 0.975)),
        boot,
    )


def kmedoids(distance, k=3, starts=100, seed=BOOT_SEED):
    rng = np.random.default_rng(seed)
    n = len(distance)
    solutions = []
    for _ in range(starts):
        medoids = np.sort(rng.choice(n, k, replace=False))
        for __ in range(100):
            assignment = np.argmin(distance[:, medoids], axis=1)
            updated = medoids.copy()
            for cluster in range(k):
                members = np.flatnonzero(assignment == cluster)
                if len(members):
                    updated[cluster] = members[
                        np.argmin(distance[np.ix_(members, members)].sum(axis=1))
                    ]
            updated = np.sort(updated)
            if np.array_equal(updated, medoids):
                break
            medoids = updated
        assignment = np.argmin(distance[:, medoids], axis=1)
        cost = float(np.sum(distance[np.arange(n), medoids[assignment]]))
        solutions.append((tuple(medoids.tolist()), cost))
    min_cost = min((cost for _, cost in solutions))
    near_best = [m for m, cost in solutions if abs(cost - min_cost) <= 1e-09]
    counts = Counter(near_best)
    medoids, count = counts.most_common(1)[0]
    return (np.asarray(medoids), count / len(solutions), min_cost)
