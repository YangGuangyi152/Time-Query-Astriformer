from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
import sys
from pathlib import Path
from data import TrainOnlyStandardizer
from hybrid_timequery import transform_chemistry


def assessor_effect_code(assessor: np.ndarray, n_assessors: int) -> np.ndarray:
    return np.eye(n_assessors, dtype=np.float32)[assessor] - 1.0 / n_assessors


def direct_features(
    chemistry_scaled: np.ndarray, assessor: np.ndarray, n_assessors: int
) -> np.ndarray:
    return np.concatenate(
        [chemistry_scaled, assessor_effect_code(assessor, n_assessors)], axis=1
    ).astype(np.float32)


def make_direct_model(family: str, params: dict, seed: int):
    if family == "RF":
        return RandomForestRegressor(**params, bootstrap=True, random_state=seed, n_jobs=-1)
    if family == "XGBoost":
        return XGBRegressor(
            **params,
            objective="reg:squarederror",
            tree_method="hist",
            multi_strategy="one_output_per_tree",
            random_state=seed,
            n_jobs=4,
            verbosity=0,
        )
    if family == "PLS":
        return PLSRegression(**params, max_iter=3000, tol=1e-07)
    raise ValueError(f"Unknown family: {family}")


@dataclass
class DirectCurveRegressor:
    family: str
    model_params: dict
    response_components: int
    input_transform: str = "sqrt"
    seed: int = 20263001

    def fit(self, data, train_indices: np.ndarray):
        train_indices = np.asarray(train_indices)
        self.n_assessors_ = len(data.assessor_names)
        self.train_wines_ = np.sort(np.unique(data.wine[train_indices]))
        self.scaler_ = TrainOnlyStandardizer().fit(
            transform_chemistry(data.chemistry[train_indices], self.input_transform),
            data.wine[train_indices],
        )
        chemistry = self.scaler_.transform(
            transform_chemistry(data.chemistry[train_indices], self.input_transform)
        )
        features = direct_features(chemistry, data.assessor[train_indices], self.n_assessors_)
        target_curve = data.curves[train_indices].astype(np.float32) / 10.0
        self.response_pca_ = PCA(n_components=self.response_components, random_state=self.seed).fit(
            target_curve
        )
        target = self.response_pca_.transform(target_curve)
        self.model_ = make_direct_model(self.family, self.model_params, self.seed)
        counts = pd.Series(data.wine[train_indices]).value_counts()
        weights = np.asarray([1.0 / counts[int(w)] for w in data.wine[train_indices]], dtype=float)
        weights /= weights.mean()
        if self.family in {"RF", "XGBoost"}:
            self.model_.fit(features, target, sample_weight=weights)
        else:
            self.model_.fit(features, target)
        self.response_variance_explained_ = float(
            self.response_pca_.explained_variance_ratio_.sum()
        )
        return self

    def predict(self, data, indices: np.ndarray) -> np.ndarray:
        indices = np.asarray(indices)
        chemistry = self.scaler_.transform(
            transform_chemistry(data.chemistry[indices], self.input_transform)
        )
        features = direct_features(chemistry, data.assessor[indices], self.n_assessors_)
        score = np.asarray(self.model_.predict(features))
        if score.ndim == 1:
            score = score[:, None]
        return (10.0 * self.response_pca_.inverse_transform(score)).astype(np.float32)

    @property
    def external_contract(self) -> dict:
        return {
            "input": "15 phenolics plus centered known-assessor identity",
            "output": "150-point complete astringency curve",
            "precomputed_additive_base": False,
            "precomputed_interaction_features": False,
        }
