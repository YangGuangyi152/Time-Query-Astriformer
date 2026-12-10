from __future__ import annotations
import argparse, copy, json
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch.optim import AdamW
import train_staged_fold as S

ROOT = S.ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=0)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--epochs", type=int, default=80)
    a = ap.parse_args()
    cfg = json.loads(S.CONTRACT.read_text())
    data = S.O.load_inputs(cfg)
    fit, val, test, fw, vw, tw = S.O.fold_contract(cfg, data, a.repeat, a.fold)
    x, y, xs, ys = S.O.prepare_fold(data, fit)
    requested = a.device
    if requested == "auto":
        requested = (
            "cuda"
            if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available() else "cpu"
        )
    if requested == "cuda" and (not torch.cuda.is_available()):
        raise RuntimeError("CUDA requested but unavailable")
    dev = torch.device(requested)
    od = ROOT / "development" / f"repeat{a.repeat}_fold{a.fold}"
    base = torch.load(od / "staged_model.pth", map_location="cpu", weights_only=False)
    teacher = S.O.JointAstriformer(cfg, "fixed_fusion").astriformer
    teacher.load_state_dict(
        torch.load(od / "teacher.pth", map_location="cpu", weights_only=False)["state_dict"]
    )
    m = S.Staged(cfg, teacher, 96)
    m.load_state_dict(base["state_dict"])
    m.to(dev)
    ref = copy.deepcopy(m.teacher).to(dev).eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    for p in m.teacher.parameters():
        p.requires_grad_(False)
    for block in m.teacher.transformer.layers[-2:]:
        for p in block.parameters():
            p.requires_grad_(True)
    for p in m.teacher.to_logits.parameters():
        p.requires_grad_(False)
    pr = S.prior(data, fit)
    dl = S.loader(data, x, y, fit, 128, 20269500 + a.fold, True)
    t = torch.from_numpy(data["times"]).to(dev)
    low = [p for p in m.teacher.parameters() if p.requires_grad]
    fast = [
        p for n, p in m.named_parameters() if p.requires_grad and (not n.startswith("teacher."))
    ]
    opt = AdamW([{"params": low, "lr": 1e-05}, {"params": fast, "lr": 0.0001}], weight_decay=0.0001)
    base_v = S.predict_teacher(ref, data, x, ys, val, dev)
    base_r = S.macro_r2(data["descriptors"][val], base_v)
    best = copy.deepcopy(m.state_dict())
    bs = S.O.mean_curvewise_rmse(
        data["curves"][val],
        S.predict_curve(m, data, x, val, pr, dev),
        data["wine"][val],
        data["times"],
    )
    be = 0
    left = 20
    hist = []
    for ep in range(1, a.epochs + 1):
        m.train()
        ref.eval()
        ls = []
        for p, xx, _, yy, ii in dl:
            p, xx, yy, ii = (p.to(dev), xx.to(dev), yy.to(dev), ii.to(dev))
            target = yy - torch.from_numpy(pr[data["panelist"][ii.cpu().numpy()]] / 10).to(dev)
            with torch.no_grad():
                hr = S.encode(ref, p, xx)
                dr = S.heads(ref, hr)
            h = S.encode(m.teacher, p, xx)
            d = S.heads(m.teacher, h)
            hc = m.adapter(h)
            r = m.decoder(hc, d, t)
            pres = torch.nn.functional.mse_loss(d, dr) + 0.05 * torch.nn.functional.mse_loss(h, hr)
            loss = S.curve_loss(r, target, t) + 2 * pres
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([q for q in m.parameters() if q.requires_grad], 1)
            opt.step()
            ls.append(loss.item())
        vp = S.predict_curve(m, data, x, val, pr, dev)
        vr = S.O.mean_curvewise_rmse(data["curves"][val], vp, data["wine"][val], data["times"])
        vd = S.predict_teacher(m.teacher, data, x, ys, val, dev)
        d_r = S.macro_r2(data["descriptors"][val], vd)
        ve = vp - data["curves"][val]
        record = {
            "epoch": ep,
            "validation_curve_mse": float(np.mean(ve**2)),
            "validation_curve_rmse": vr,
            "validation_curve_pooled_r2": float(
                S.r2_score(data["curves"][val].reshape(-1), vp.reshape(-1))
            ),
            "validation_descriptor_r2": d_r,
            "descriptor_r2_change": d_r - base_r,
            "train_joint_loss": np.mean(ls),
        }
        if ep == 1 or ep % 5 == 0 or ep == a.epochs:
            tp = S.predict_curve(m, data, x, fit, pr, dev)
            te = tp - data["curves"][fit]
            record.update(
                {
                    "train_curve_mse": float(np.mean(te**2)),
                    "train_curve_rmse": S.O.mean_curvewise_rmse(
                        data["curves"][fit], tp, data["wine"][fit], data["times"]
                    ),
                    "train_curve_pooled_r2": float(
                        S.r2_score(data["curves"][fit].reshape(-1), tp.reshape(-1))
                    ),
                }
            )
        else:
            record.update(
                {
                    "train_curve_mse": np.nan,
                    "train_curve_rmse": np.nan,
                    "train_curve_pooled_r2": np.nan,
                }
            )
        hist.append(record)
        if d_r >= base_r - 0.01 and vr < bs - 1e-05:
            bs = vr
            be = ep
            best = copy.deepcopy(m.state_dict())
            left = 20
        else:
            left -= 1
        if left <= 0:
            break
    m.load_state_dict(best)
    pred = S.predict_curve(m, data, x, test, pr, dev)
    descriptor_pred = S.predict_teacher(m.teacher, data, x, ys, test, dev)
    metrics = {
        s: S.O.mean_curvewise_rmse(data["curves"][test], pred, data["wine"][test], data["times"], s)
        for s in ["full_curve", "formation", "peak_hold", "late_decay"]
    }
    metrics.update(
        {
            "best_epoch": be,
            "inner_curve_rmse": bs,
            "baseline_validation_descriptor_r2": base_r,
            "final_validation_descriptor_r2": S.macro_r2(
                data["descriptors"][val], S.predict_teacher(m.teacher, data, x, ys, val, dev)
            ),
        }
    )
    pd.DataFrame(hist).to_csv(od / "controlled_finetune_history.csv", index=False)
    torch.save(
        {"state_dict": m.state_dict(), "metrics": metrics}, od / "controlled_finetuned_model.pth"
    )
    (od / "controlled_finetune_metrics.json").write_text(json.dumps(metrics, indent=2))
    np.savez_compressed(
        od / "controlled_finetune_test_predictions.npz",
        indices=test,
        wine_id=data["wine"][test],
        panelist_id=data["panelist"][test] + 1,
        times=data["times"],
        observed=data["curves"][test],
        predicted=pred,
        observed_descriptors=data["descriptors"][test],
        predicted_descriptors=descriptor_pred,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
