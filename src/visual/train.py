"""Training loop for the image model."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.data.augment import build_eval_transform, build_train_transform
from src.data.datasets import FaceImageDataset, make_balanced_sampler
from src.utils import compute_metrics, get_logger, resolve_path
from src.visual.model import build_model, save_checkpoint

DATA_PREFIXES = {
    "image": ["image"],
    "video": ["videocrops"],
    "both": ["image", "videocrops"],
    "extra": ["extracrops"],
    "all": ["image", "videocrops", "extracrops"],
}
SOURCE_NAMES = {"image": "140k_stylegan", "videocrops": "dfdc"}


def load_split_table(splits_dir: str | Path, data: str, split: str) -> pd.DataFrame:
    """Concatenate the split CSVs for ``data`` (see ``DATA_PREFIXES``).

    Returns columns path, label, group, source (generator / dataset name, for per-source metrics).
    """
    if data not in DATA_PREFIXES:
        raise ValueError(f"data must be one of {list(DATA_PREFIXES)}, got '{data}'")
    tables = []
    for prefix in DATA_PREFIXES[data]:
        p = Path(splits_dir) / f"{prefix}_{split}.csv"
        if not p.exists():
            raise FileNotFoundError(f"{p} not found - run scripts/make_splits.py first")
        t = pd.read_csv(p)
        if "source" not in t.columns:
            t["source"] = SOURCE_NAMES.get(prefix, prefix)
        tables.append(t[["path", "label", "group", "source"]])
    return pd.concat(tables, ignore_index=True)


def make_loaders(cfg, data: str) -> tuple[DataLoader, DataLoader]:
    """Build train/val loaders. Imbalanced training data is drawn with a balanced sampler."""
    splits_dir = resolve_path(cfg.paths.splits_dir)
    size, tr = cfg.data.image_size, cfg.train
    train_ds = FaceImageDataset(
        load_split_table(splits_dir, data, "train"), build_train_transform(size, cfg.augment)
    )
    val_ds = FaceImageDataset(load_split_table(splits_dir, data, "val"), build_eval_transform(size))

    fake_share = float(np.mean(train_ds.labels))
    sampler = make_balanced_sampler(train_ds.labels, cfg.project.seed)
    use_sampler = abs(fake_share - 0.5) > 0.05
    common = dict(
        batch_size=tr.batch_size, num_workers=tr.num_workers, pin_memory=torch.cuda.is_available()
    )
    train_loader = DataLoader(
        train_ds,
        sampler=sampler if use_sampler else None,
        shuffle=not use_sampler,
        drop_last=True,
        **common,
    )
    val_loader = DataLoader(val_ds, shuffle=False, **common)
    return train_loader, val_loader


@torch.no_grad()
def predict_probs(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    """Run a model over a loader; return ``(y_true, p_fake)``."""
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        logits = model(x.to(device, non_blocking=True)).squeeze(1)
        ps.append(torch.sigmoid(logits.float()).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(ys).astype(int), np.concatenate(ps)


def make_grad_scaler(enabled: bool):
    """``torch.amp.GradScaler`` on torch >= 2.3 (Kaggle), ``torch.cuda.amp`` on older torch."""
    if hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


@dataclass
class TrainResult:
    best_path: Path
    best_epoch: int
    best_metrics: dict


def train(cfg, data: str, device: torch.device, run_name: str | None = None) -> TrainResult:
    """Fine-tune the backbone, keep the checkpoint with the best ``cfg.train.monitor``.

    Logs per-epoch loss/metrics to TensorBoard under ``cfg.paths.runs_dir/run_name``.
    """
    from torch.utils.tensorboard import SummaryWriter

    log = get_logger("train", cfg.logging.level)
    tr = cfg.train
    train_loader, val_loader = make_loaders(cfg, data)
    log.info(
        "data=%s train=%d val=%d device=%s",
        data,
        len(train_loader.dataset),
        len(val_loader.dataset),
        device,
    )

    model = build_model(cfg.model).to(device)
    if device.type == "cuda" and torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
        log.info("using %d GPUs", torch.cuda.device_count())

    optimizer = torch.optim.AdamW(model.parameters(), lr=tr.lr, weight_decay=tr.weight_decay)
    total_steps = max(1, tr.epochs * len(train_loader))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=tr.lr, total_steps=total_steps, pct_start=0.1
    )
    criterion = nn.BCEWithLogitsLoss()
    use_amp = bool(tr.amp) and device.type == "cuda"
    scaler = make_grad_scaler(use_amp)

    run_name = run_name or f"{cfg.model.backbone}_{data}_{time.strftime('%Y%m%d-%H%M%S')}"
    writer = SummaryWriter(str(resolve_path(cfg.paths.runs_dir) / run_name))
    best_path = resolve_path(cfg.paths.models_dir) / cfg.model.weights_file
    monitor = tr.monitor.replace("val_", "")
    best_score, best_epoch, best_metrics, bad_epochs = -math.inf, -1, {}, 0

    for epoch in range(1, tr.epochs + 1):
        model.train()
        t0, running, n = time.time(), 0.0, 0
        for step, (x, y) in enumerate(train_loader):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=use_amp):
                loss = criterion(model(x).squeeze(1), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running += loss.item() * len(y)
            n += len(y)
            if step % 50 == 0:
                writer.add_scalar(
                    "train/loss_step", loss.item(), (epoch - 1) * len(train_loader) + step
                )

        y_true, y_prob = predict_probs(model, val_loader, device)
        metrics = compute_metrics(y_true, y_prob)
        train_loss = running / max(n, 1)
        writer.add_scalar("train/loss", train_loss, epoch)
        for k in ("accuracy", "auc", "f1", "eer"):
            writer.add_scalar(f"val/{k}", metrics[k], epoch)
        log.info(
            "epoch %d/%d loss=%.4f val_acc=%.4f val_auc=%.4f val_f1=%.4f (%.0fs)",
            epoch,
            tr.epochs,
            train_loss,
            metrics["accuracy"],
            metrics["auc"],
            metrics["f1"],
            time.time() - t0,
        )

        score = metrics[monitor]
        if score > best_score:
            best_score, best_epoch, best_metrics, bad_epochs = score, epoch, metrics, 0
            save_checkpoint(best_path, model, cfg.model, epoch, metrics)
            log.info("new best %s=%.4f -> saved %s", monitor, score, best_path)
        else:
            bad_epochs += 1
            if bad_epochs >= tr.early_stopping_patience:
                log.info("early stopping after epoch %d", epoch)
                break

    writer.close()
    return TrainResult(best_path, best_epoch, best_metrics)
