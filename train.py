"""
train.py — Advanced training pipeline for crowd density estimation
FIXED: Corrected density scaling to prevent 19,000+ MAE.
"""

import argparse
import logging
import os
import sys
import time
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR
from torch.cuda.amp import autocast, GradScaler

import yaml

from dataset import build_dataloaders
from model import build_model
from evaluate import compute_metrics


# ─────────────────────────────────────────────
# Logging & TensorBoard
# ─────────────────────────────────────────────

def setup_logging(cfg):
    log_cfg = cfg.get("logging", {})
    log_file = log_cfg.get("log_file", "./logs/train.log")

    Path(log_file).parent.mkdir(parents=True, exist_ok=True)

    handlers = [
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(log_file)
    ]

    logging.basicConfig(
        level=getattr(logging, log_cfg.get("level", "INFO")),
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=handlers
    )

    return logging.getLogger(__name__)


def build_writer(cfg):
    writer = None
    log_cfg = cfg.get("logging", {})

    if log_cfg.get("tensorboard", False):
        try:
            from torch.utils.tensorboard import SummaryWriter
            writer = SummaryWriter(log_dir=log_cfg.get("tensorboard_dir", "./runs"))
        except:
            pass
    return writer


# ─────────────────────────────────────────────
# Advanced Loss Functions (FIXED FOR CROWDS)
# ─────────────────────────────────────────────

class CrowdMSELoss(nn.Module):
    """
    Standard PyTorch MSELoss averages over pixels, causing gradient collapse.
    This sums over spatial dimensions and averages ONLY over the batch size.
    """
    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss(reduction='sum')
        
    def forward(self, pred, target):
        return self.mse(pred, target) / pred.shape[0]


def build_criterion(cfg):
    loss_name = cfg["training"].get("loss_function", "mse").lower()

    # FIX: Using clean CrowdMSE for counting stability
    mse = CrowdMSELoss() 
    mae = nn.L1Loss(reduction='sum') 

    def precision_loss(pred, target):
        pixel = mse(pred, target)

        grad_x_p = pred[:, :, :, 1:] - pred[:, :, :, :-1]
        grad_x_t = target[:, :, :, 1:] - target[:, :, :, :-1]

        grad_y_p = pred[:, :, 1:, :] - pred[:, :, :-1, :]
        grad_y_t = target[:, :, 1:, :] - target[:, :, :-1, :]

        grad_loss = mse(grad_x_p, grad_x_t) + mse(grad_y_p, grad_y_t)

        mask = (target > target.mean()).float()
        attention_loss = mse(pred * mask, target * mask)

        return pixel + 0.5 * grad_loss + 1.5 * attention_loss

    if loss_name == "mse":
        return mse
    if loss_name == "mae":
        return mae
    if loss_name == "precision":
        return precision_loss

    raise ValueError("Unknown loss")


# ─────────────────────────────────────────────
# Optimizer, Scheduler & Checkpoints
# ─────────────────────────────────────────────

def build_optimizer(model, cfg):
    tc = cfg["training"]
    if tc["optimizer"] == "adam":
        return optim.Adam(model.parameters(), lr=tc["learning_rate"], weight_decay=tc["weight_decay"])
    if tc["optimizer"] == "sgd":
        return optim.SGD(model.parameters(), lr=tc["learning_rate"], momentum=tc.get("momentum", 0.9), weight_decay=tc["weight_decay"])

def build_scheduler(optimizer, cfg):
    tc = cfg["training"]
    sched = tc.get("lr_scheduler", "plateau")
    if sched == "plateau":
        return ReduceLROnPlateau(optimizer, mode="min", patience=tc.get("lr_patience", 10), factor=tc.get("lr_factor", 0.5))
    if sched == "cosine":
        return CosineAnnealingLR(optimizer, T_max=tc["epochs"])
    return None

def save_checkpoint(state, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)

def load_checkpoint(path, model, optimizer=None, device="cpu"):
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    start_epoch = ckpt.get("epoch", 0) + 1
    best_mae = ckpt.get("best_mae", float("inf"))
    if optimizer and "optimizer_state" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state"])
    return start_epoch, best_mae


# ─────────────────────────────────────────────
# Train One Epoch
# ─────────────────────────────────────────────

def train_one_epoch(model, loader, criterion, optimizer, scaler, device, cfg, logger):

    model.train()
    total_loss = 0
    clip = cfg["training"].get("grad_clip", 1.0)

    for batch_idx, batch in enumerate(loader):

        images = batch["image"].to(device, non_blocking=True)
        density = batch["density"].to(device, non_blocking=True)

        optimizer.zero_grad()

        with autocast():
            pred = model(images)

            # FIX: Removed the multiplier ((h_old * w_old) / (h_new * w_new))
            # Resizing density maps for loss calculation should be a standard spatial resize.
            if pred.shape != density.shape:
                pred = torch.nn.functional.interpolate(
                    pred,
                    size=(density.shape[2], density.shape[3]),
                    mode="bilinear",
                    align_corners=False
                )

            loss = criterion(pred, density)

        scaler.scale(loss).backward()

        if clip:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), clip)

        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()

        if (batch_idx + 1) % 20 == 0:
            logger.info(f"Batch {batch_idx+1}/{len(loader)} Loss {loss.item():.6f}")

    return total_loss / len(loader)


# ─────────────────────────────────────────────
# Main Training
# ─────────────────────────────────────────────

def train(cfg):

    logger = setup_logging(cfg)
    writer = build_writer(cfg)
    seed = cfg["system"].get("seed", 42)

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    train_loader, val_loader = build_dataloaders(cfg)
    model = build_model(cfg).to(device)
    criterion = build_criterion(cfg)
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)
    scaler = GradScaler()

    start_epoch = 0
    best_mae = float("inf")
    tc = cfg["training"]

    if tc.get("resume_checkpoint"):
        start_epoch, best_mae = load_checkpoint(tc["resume_checkpoint"], model, optimizer, device)

    epochs = tc["epochs"]
    
    # FIX: Stride scale reset to 1.0. 
    # Your dataset.py already creates density maps that sum to the total person count.
    stride_scale = 1.0 

    for epoch in range(start_epoch, epochs):

        logger.info(f"\nEpoch {epoch+1}/{epochs}")

        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, cfg, logger
        )

        # Validation with correct scaling
        val_mae, val_rmse = compute_metrics(model, val_loader, device, stride_scale)

        logger.info(f"Train Loss {train_loss:.4f} | Val MAE {val_mae:.2f} | Val RMSE {val_rmse:.2f}")

        if scheduler:
            if isinstance(scheduler, ReduceLROnPlateau):
                scheduler.step(val_mae)
            else:
                scheduler.step()

        if writer:
            writer.add_scalar("Loss/train", train_loss, epoch)
            writer.add_scalar("MAE/val", val_mae, epoch)
            writer.add_scalar("RMSE/val", val_rmse, epoch)

        if val_mae < best_mae:
            best_mae = val_mae

            save_checkpoint({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "best_mae": best_mae,
                "config": cfg,
            }, os.path.join(tc["checkpoint_dir"], "best_model.pth"))

            logger.info(f"New best model saved (MAE {best_mae:.2f})")

    logger.info(f"Training finished | Best MAE {best_mae:.2f}")
    if writer:
        writer.close()


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--dataset_path")
    p.add_argument("--epochs", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--resume")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if args.dataset_path:
        cfg["dataset"]["active_root"] = args.dataset_path
    if args.epochs:
        cfg["training"]["epochs"] = args.epochs
    if args.lr:
        cfg["training"]["learning_rate"] = args.lr
    if args.resume:
        cfg["training"]["resume_checkpoint"] = args.resume

    train(cfg)