from __future__ import annotations
import argparse, copy, importlib.util, json, math, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.metrics import r2_score
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from public_common import PACKAGE_ROOT, result_root

ROOT = result_root("time_query")
WS = PACKAGE_ROOT
O_PATH = Path(__file__).with_name("core_model.py")
CONTRACT = PACKAGE_ROOT / "code/configs/time_query.json"
spec = importlib.util.spec_from_file_location("batch_o", O_PATH)
O = importlib.util.module_from_spec(spec)
spec.loader.exec_module(O)


def seed_all(s):
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def macro_r2(y, p):
    return float(np.mean([r2_score(y[:, j], p[:, j]) for j in range(6)]))


def encode(m, p, x):
    c = m.categorical_embeds(p + m.categories_offset)
    n = m.numerical_embedder(x)
    cls = m.cls_token.expand(len(x), -1, -1)
    return m.transformer(torch.cat((cls, c, n), 1))


def heads(m, h):
    return torch.cat([z(h[:, 0]) for z in m.to_logits], -1)


from Time_Query_Astriformer import Adapter, TimeQueryNetwork


class Staged(TimeQueryNetwork):
    def __init__(self, cfg, teacher, adapter_width=96):
        super().__init__(cfg["model"], teacher, adapter_width)


def loader(data, x, y, idx, batch, seed, balanced=True):
    ds = TensorDataset(
        torch.from_numpy(data["panelist"][idx, None]),
        torch.from_numpy(x[idx]),
        torch.from_numpy(y[idx]),
        torch.from_numpy(data["curves_scaled"][idx]),
        torch.from_numpy(idx.astype(np.int64)),
    )
    if balanced:
        w = data["wine"][idx]
        cnt = pd.Series(w).value_counts()
        weights = np.array([1 / cnt[v] for v in w])
        sam = WeightedRandomSampler(
            torch.tensor(weights, dtype=torch.double),
            len(idx),
            replacement=True,
            generator=torch.Generator().manual_seed(seed),
        )
        return DataLoader(ds, batch_size=batch, sampler=sam)
    return DataLoader(
        ds, batch_size=batch, shuffle=True, generator=torch.Generator().manual_seed(seed)
    )


def predict_teacher(m, data, x, ys, idx, dev):
    out = []
    m.eval()
    with torch.no_grad():
        for s in range(0, len(idx), 256):
            ii = idx[s : s + 256]
            h = encode(
                m,
                torch.from_numpy(data["panelist"][ii, None]).to(dev),
                torch.from_numpy(x[ii]).to(dev),
            )
            out.append(heads(m, h).cpu().numpy())
    return ys.inverse_transform(np.concatenate(out))


def train_teacher(cfg, data, x, y, ys, fit, val, dev, seed, max_epochs=800):
    seed_all(seed)
    model = O.JointAstriformer(cfg, "fixed_fusion").astriformer.to(dev)
    dl = loader(data, x, y, fit, 64, seed, False)
    opt = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0001)
    best = None
    best_loss = 1000000000.0
    best_epoch = 0
    hist = []
    for ep in range(1, max_epochs + 1):
        model.train()
        ls = []
        for p, xx, yy, _, _ in dl:
            p, xx, yy = (p.to(dev), xx.to(dev), yy.to(dev))
            opt.zero_grad()
            pr = heads(model, encode(model, p, xx))
            loss = nn.functional.mse_loss(pr, yy)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            opt.step()
            ls.append(loss.item())
        fac = 1 if ep < 50 else 0.5 * (1 + math.cos(math.pi * (ep - 50) / 750))
        for g in opt.param_groups:
            g["lr"] = 0.001 * fac
        if ep == 1 or ep % 10 == 0 or ep == max_epochs:
            vp = predict_teacher(model, data, x, ys, val, dev)
            vl = float(
                np.mean(
                    (vp - data["descriptors"][val]) ** 2 / np.maximum(ys.data_range_, 1e-08) ** 2
                )
            )
            vr = macro_r2(data["descriptors"][val], vp)
            tp = predict_teacher(model, data, x, ys, fit, dev)
            tr = macro_r2(data["descriptors"][fit], tp)
            train_scaled = (ys.transform(tp) - y[fit]) ** 2
            hist.append(
                {
                    "epoch": ep,
                    "train_descriptor_r2": tr,
                    "validation_descriptor_r2": vr,
                    "train_scaled_mse": float(train_scaled.mean()),
                    "train_scaled_rmse": float(np.sqrt(train_scaled.mean())),
                    "validation_scaled_mse": vl,
                    "validation_scaled_rmse": float(np.sqrt(vl)),
                    "lr": opt.param_groups[0]["lr"],
                }
            )
            if vl < best_loss:
                best_loss = vl
                best_epoch = ep
                best = copy.deepcopy(model.state_dict())
    model.load_state_dict(best)
    return (model, pd.DataFrame(hist), best_epoch)


def prior(data, fit, shrink=8.0):
    pop = np.mean(
        [data["curves"][data["wine"] == w].mean(0) for w in np.unique(data["wine"][fit])], 0
    )
    out = np.tile(pop, (18, 1))
    for p in range(18):
        wines = []
        for w in np.unique(data["wine"][fit]):
            z = fit[(data["panelist"][fit] == p) & (data["wine"][fit] == w)]
            if len(z):
                wines.append(data["curves"][z].mean(0))
        if wines:
            out[p] = (len(wines) * np.mean(wines, 0) + shrink * pop) / (len(wines) + shrink)
    return out.astype(np.float32)


def curve_loss(pred, true, t):
    point = ((pred - true) ** 2 * O.stage_loss_weights(t)[None]).mean()
    first = nn.functional.mse_loss(pred[:, 1:] - pred[:, :-1], true[:, 1:] - true[:, :-1])
    second = nn.functional.mse_loss(
        pred[:, 2:] - 2 * pred[:, 1:-1] + pred[:, :-2],
        true[:, 2:] - 2 * true[:, 1:-1] + true[:, :-2],
    )
    auc = nn.functional.mse_loss(
        torch.trapz(pred, t, dim=1) / 29.8, torch.trapz(true, t, dim=1) / 29.8
    )
    peak = nn.functional.mse_loss(pred.max(1).values, true.max(1).values)
    return point + 0.08 * first + 0.01 * second + 0.03 * auc + 0.03 * peak


def predict_curve(m, data, x, idx, pr, dev):
    m.eval()
    out = []
    t = torch.from_numpy(data["times"]).to(dev)
    with torch.no_grad():
        for s in range(0, len(idx), 128):
            ii = idx[s : s + 128]
            p = torch.from_numpy(data["panelist"][ii, None]).to(dev)
            xx = torch.from_numpy(x[ii]).to(dev)
            _, r = m(p, xx, t)
            out.append(r.cpu().numpy() * 10 + pr[data["panelist"][ii]])
    return np.concatenate(out)


def train_decoder(cfg, data, x, y, ys, teacher, fit, val, dev, seed, width=96, max_epochs=250):
    seed_all(seed)
    m = Staged(cfg, teacher, width).to(dev)
    m.freeze_teacher()
    pr = prior(data, fit)
    dl = loader(data, x, y, fit, 128, seed, True)
    opt = AdamW([p for p in m.parameters() if p.requires_grad], lr=0.0007, weight_decay=0.0001)
    t = torch.from_numpy(data["times"]).to(dev)
    best = None
    bs = 1000000000.0
    be = 0
    left = 45
    hist = []
    for ep in range(1, max_epochs + 1):
        m.train()
        m.teacher.eval()
        ls = []
        for p, xx, _, yy, ii in dl:
            p, xx, yy, ii = (p.to(dev), xx.to(dev), yy.to(dev), ii.to(dev))
            target = yy - torch.from_numpy(pr[data["panelist"][ii.cpu().numpy()]] / 10).to(dev)
            opt.zero_grad()
            _, r = m(p, xx, t)
            loss = curve_loss(r, target, t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([q for q in m.parameters() if q.requires_grad], 1)
            opt.step()
            ls.append(loss.item())
        fac = min(1, ep / 15) * (
            0.5 * (1 + math.cos(math.pi * max(0, ep - 15) / max(1, max_epochs - 15)))
        )
        for g in opt.param_groups:
            g["lr"] = 0.0007 * fac
        vp = predict_curve(m, data, x, val, pr, dev)
        score = O.mean_curvewise_rmse(data["curves"][val], vp, data["wine"][val], data["times"])
        ve = vp - data["curves"][val]
        record = {
            "epoch": ep,
            "train_curve_loss": np.mean(ls),
            "validation_curve_mse": float(np.mean(ve**2)),
            "validation_curve_rmse": score,
            "validation_pooled_r2": float(
                r2_score(data["curves"][val].reshape(-1), vp.reshape(-1))
            ),
            "lr": opt.param_groups[0]["lr"],
        }
        if ep == 1 or ep % 5 == 0 or ep == max_epochs:
            tp = predict_curve(m, data, x, fit, pr, dev)
            te = tp - data["curves"][fit]
            record.update(
                {
                    "train_curve_mse": float(np.mean(te**2)),
                    "train_curve_rmse": O.mean_curvewise_rmse(
                        data["curves"][fit], tp, data["wine"][fit], data["times"]
                    ),
                    "train_pooled_r2": float(
                        r2_score(data["curves"][fit].reshape(-1), tp.reshape(-1))
                    ),
                }
            )
        else:
            record.update(
                {"train_curve_mse": np.nan, "train_curve_rmse": np.nan, "train_pooled_r2": np.nan}
            )
        hist.append(record)
        if score < bs - 1e-05:
            bs = score
            be = ep
            best = copy.deepcopy(m.state_dict())
            left = 45
        else:
            left -= 1
        if left <= 0:
            break
    m.load_state_dict(best)
    return (m, pr, pd.DataFrame(hist), be, bs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=0)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--teacher-epochs", type=int, default=800)
    ap.add_argument("--decoder-epochs", type=int, default=250)
    a = ap.parse_args()
    started = time.time()
    cfg = json.loads(CONTRACT.read_text())
    data = O.load_inputs(cfg)
    fit, val, test, fw, vw, tw = O.fold_contract(cfg, data, a.repeat, a.fold)
    x, y, xs, ys = O.prepare_fold(data, fit)
    requested = a.device
    if requested == "auto":
        requested = (
            "cuda"
            if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available() else "cpu"
        )
    if requested == "cuda" and (not torch.cuda.is_available()):
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    if requested == "mps" and (not torch.backends.mps.is_available()):
        raise RuntimeError("MPS was requested but is unavailable")
    dev = torch.device(requested)
    seed = 20269000 + 100 * a.repeat + a.fold
    od = ROOT / "development" / f"repeat{a.repeat}_fold{a.fold}"
    od.mkdir(parents=True, exist_ok=True)
    teacher, th, te = train_teacher(cfg, data, x, y, ys, fit, val, dev, seed, a.teacher_epochs)
    th.to_csv(od / "teacher_history.csv", index=False)
    torch.save({"state_dict": teacher.state_dict(), "best_epoch": te}, od / "teacher.pth")
    model, pr, ch, ce, cv = train_decoder(
        cfg, data, x, y, ys, teacher, fit, val, dev, seed + 1, 96, a.decoder_epochs
    )
    ch.to_csv(od / "decoder_history.csv", index=False)
    pred = predict_curve(model, data, x, test, pr, dev)
    descriptor_pred = predict_teacher(model.teacher, data, x, ys, test, dev)
    metrics = {
        s: O.mean_curvewise_rmse(data["curves"][test], pred, data["wine"][test], data["times"], s)
        for s in ["full_curve", "formation", "peak_hold", "late_decay"]
    }
    metrics.update(
        {
            "teacher_best_epoch": te,
            "decoder_best_epoch": ce,
            "inner_curve_rmse": cv,
            "repeat": a.repeat,
            "fold": a.fold,
            "device": str(dev),
            "cuda_name": torch.cuda.get_device_name(0) if dev.type == "cuda" else None,
            "elapsed_seconds": time.time() - started,
            "fit_wines": fw,
            "validation_wines": vw,
            "test_wines": tw,
        }
    )
    (od / "metrics.json").write_text(json.dumps(metrics, indent=2))
    np.savez_compressed(
        od / "test_predictions.npz",
        indices=test,
        wine_id=data["wine"][test],
        panelist_id=data["panelist"][test] + 1,
        times=data["times"],
        observed=data["curves"][test],
        predicted=pred,
        observed_descriptors=data["descriptors"][test],
        predicted_descriptors=descriptor_pred,
    )
    np.savez_compressed(
        od / "fold_preprocessing.npz",
        x_mean=xs.mean_,
        x_scale=xs.scale_,
        descriptor_min=ys.data_min_,
        descriptor_max=ys.data_max_,
        fit_indices=fit,
        validation_indices=val,
        test_indices=test,
        panelist_prior=pr,
    )
    torch.save({"state_dict": model.state_dict(), "metrics": metrics}, od / "staged_model.pth")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
