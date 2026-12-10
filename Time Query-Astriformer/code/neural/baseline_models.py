from __future__ import annotations
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
import numpy as np
import torch
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBRegressor

MODEL_NAMES = ("PLS", "RF", "XGB", "MLP")
SEED = 3407
XGB_JOBS = int(os.environ.get("ASTRIFORMER_XGB_JOBS", "-1"))


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def direct_input(data: dict) -> np.ndarray:
    return np.column_stack(
        [data["chemistry"].astype(np.float32), (data["panelist"] + 1).astype(np.float32)]
    )


def xgb_model(output_dim: int) -> XGBRegressor:
    kwargs = dict(
        n_estimators=2000,
        learning_rate=0.001,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=SEED,
        n_jobs=XGB_JOBS,
        tree_method="hist",
        objective="reg:squarederror",
        eval_metric="rmse",
        verbosity=0,
    )
    if output_dim > 1:
        kwargs["multi_strategy"] = "one_output_per_tree"
    return XGBRegressor(**kwargs)


class LegacyMLP(nn.Module):

    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def mlp_predict(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    output_dim: int,
    seed: int,
    device: torch.device,
) -> np.ndarray:
    seed_all(seed)
    scaler = StandardScaler().fit(x_train)
    x_fit = scaler.transform(x_train).astype(np.float32)
    x_out = scaler.transform(x_test).astype(np.float32)
    target = np.asarray(y_train, dtype=np.float32).reshape(len(y_train), output_dim)
    loader_generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x_fit), torch.from_numpy(target)),
        batch_size=16,
        shuffle=True,
        generator=loader_generator,
    )
    model = LegacyMLP(x_fit.shape[1], output_dim).to(device)
    optimizer = Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    for _ in range(500):
        model.train()
        for xb, yb in loader:
            xb, yb = (xb.to(device), yb.to(device))
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        prediction = model(torch.from_numpy(x_out).to(device)).cpu().numpy()
    return prediction


def scalar_predictions(
    name: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    seed: int,
    device: torch.device,
) -> np.ndarray:
    columns = []
    for target in range(y_train.shape[1]):
        y = y_train[:, target]
        if name == "PLS":
            model = PLSRegression()
            model.fit(x_train, y)
            pred = np.asarray(model.predict(x_test)).reshape(-1)
        elif name == "RF":
            model = RandomForestRegressor(random_state=SEED, n_jobs=-1)
            model.fit(x_train, y)
            pred = model.predict(x_test)
        elif name == "XGB":
            model = xgb_model(1)
            model.fit(x_train, y)
            pred = model.predict(x_test)
        elif name == "MLP":
            pred = mlp_predict(x_train, y, x_test, 1, seed + target, device).reshape(-1)
        else:
            raise ValueError(name)
        columns.append(pred)
    return np.column_stack(columns).astype(np.float32)


def curve_prediction(
    name: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    seed: int,
    device: torch.device,
) -> np.ndarray:
    if name == "PLS":
        model = PLSRegression()
        model.fit(x_train, y_train)
        pred = model.predict(x_test)
    elif name == "RF":
        model = RandomForestRegressor(random_state=SEED, n_jobs=-1)
        model.fit(x_train, y_train)
        pred = model.predict(x_test)
    elif name == "XGB":
        model = xgb_model(y_train.shape[1])
        model.fit(x_train, y_train)
        pred = model.predict(x_test)
    elif name == "MLP":
        pred = mlp_predict(x_train, y_train, x_test, y_train.shape[1], seed + 100, device)
    else:
        raise ValueError(name)
    return np.asarray(pred, dtype=np.float32)
