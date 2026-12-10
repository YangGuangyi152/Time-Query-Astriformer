from __future__ import annotations
import copy
import json
import math
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import r2_score
from torch import nn
from torch.optim import AdamW
import train_staged_fold as S


def fixed_teacher(cfg, data, x, y, fit, device, epochs, seed):
    S.seed_all(seed)
    model = S.O.JointAstriformer(cfg, "fixed_fusion").astriformer.to(device)
    loader = S.loader(data, x, y, fit, 64, seed, False)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0001)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for panelist, chemistry, target, _, _ in loader:
            panelist, chemistry, target = (
                panelist.to(device),
                chemistry.to(device),
                target.to(device),
            )
            optimizer.zero_grad()
            predicted = S.heads(model, S.encode(model, panelist, chemistry))
            loss = nn.functional.mse_loss(predicted, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        factor = 1.0 if epoch < 50 else 0.5 * (1.0 + math.cos(math.pi * (epoch - 50) / 750.0))
        for group in optimizer.param_groups:
            group["lr"] = 0.001 * factor
        history.append(
            {
                "epoch": epoch,
                "train_descriptor_scaled_mse": np.mean(losses),
                "lr": optimizer.param_groups[0]["lr"],
            }
        )
    return (model, pd.DataFrame(history))


def fixed_decoder(cfg, data, x, y, teacher, fit, device, epochs, seed):
    S.seed_all(seed)
    model = S.Staged(cfg, teacher, 96).to(device)
    model.freeze_teacher()
    panelist_prior = S.prior(data, fit)
    loader = S.loader(data, x, y, fit, 128, seed, True)
    optimizer = AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=0.0007, weight_decay=0.0001
    )
    time = torch.from_numpy(data["times"]).to(device)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        model.teacher.eval()
        losses = []
        for panelist, chemistry, _, target_curve, global_index in loader:
            panelist, chemistry, target_curve = (
                panelist.to(device),
                chemistry.to(device),
                target_curve.to(device),
            )
            prior_scaled = torch.from_numpy(
                panelist_prior[data["panelist"][global_index.numpy()]] / 10.0
            ).to(device)
            optimizer.zero_grad()
            _, predicted = model(panelist, chemistry, time)
            loss = S.curve_loss(predicted, target_curve - prior_scaled, time)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        factor = (
            min(1.0, epoch / 15.0) * 0.5 * (1.0 + math.cos(math.pi * max(0, epoch - 15) / 235.0))
        )
        for group in optimizer.param_groups:
            group["lr"] = 0.0007 * factor
        history.append(
            {
                "epoch": epoch,
                "train_curve_loss": np.mean(losses),
                "lr": optimizer.param_groups[0]["lr"],
            }
        )
    return (model, panelist_prior, pd.DataFrame(history))


def fixed_finetune(model, data, x, y, fit, prior, device, epochs, seed):
    reference = copy.deepcopy(model.teacher).to(device).eval()
    for parameter in reference.parameters():
        parameter.requires_grad_(False)
    for parameter in model.teacher.parameters():
        parameter.requires_grad_(False)
    for block in model.teacher.transformer.layers[-2:]:
        for parameter in block.parameters():
            parameter.requires_grad_(True)
    for parameter in model.teacher.to_logits.parameters():
        parameter.requires_grad_(False)
    low = [p for p in model.teacher.parameters() if p.requires_grad]
    fast = [
        p
        for name, p in model.named_parameters()
        if p.requires_grad and (not name.startswith("teacher."))
    ]
    optimizer = AdamW(
        [{"params": low, "lr": 1e-05}, {"params": fast, "lr": 0.0001}], weight_decay=0.0001
    )
    loader = S.loader(data, x, y, fit, 128, seed, True)
    time = torch.from_numpy(data["times"]).to(device)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        reference.eval()
        losses = []
        for panelist, chemistry, _, target_curve, global_index in loader:
            panelist, chemistry, target_curve = (
                panelist.to(device),
                chemistry.to(device),
                target_curve.to(device),
            )
            prior_scaled = torch.from_numpy(
                prior[data["panelist"][global_index.numpy()]] / 10.0
            ).to(device)
            with torch.no_grad():
                reference_hidden = S.encode(reference, panelist, chemistry)
                reference_descriptor = S.heads(reference, reference_hidden)
            hidden = S.encode(model.teacher, panelist, chemistry)
            descriptor = S.heads(model.teacher, hidden)
            curve = model.decoder(model.adapter(hidden), descriptor, time)
            preserve = nn.functional.mse_loss(
                descriptor, reference_descriptor
            ) + 0.05 * nn.functional.mse_loss(hidden, reference_hidden)
            loss = S.curve_loss(curve, target_curve - prior_scaled, time) + 2.0 * preserve
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        history.append({"epoch": epoch, "train_joint_loss": np.mean(losses)})
    return (model, pd.DataFrame(history))
