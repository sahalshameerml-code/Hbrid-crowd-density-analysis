"""
evaluate.py — Evaluation script for trained crowd counting models.
Updated to automatically organize CSV reports into a dedicated folder.
"""

import argparse
import logging
import os
import datetime
import csv
from pathlib import Path

import numpy as np
import torch
import cv2
import yaml
from tqdm import tqdm

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────
# Core Metrics
# ──────────────────────────────────────────────────────────────

def compute_metrics(model, loader, device, stride_scale=1.0):
    """
    Compute MAE and RMSE over an entire dataloader.
    """

    model.eval()
    mae_list = []
    mse_list = []

    with torch.no_grad():
        for batch in tqdm(loader, desc="Calculating Metrics"):

            images = batch['image'].to(device, non_blocking=True)
            
            # Flatten to prevent numpy shape broadcasting errors
            gt_counts = batch['count'].cpu().numpy().flatten()

            pred_maps = model(images)
            # Apply stride_scale to the sum of the density map
            pred_counts = pred_maps.sum(dim=[1, 2, 3]).cpu().numpy() * stride_scale

            for pred, gt in zip(pred_counts, gt_counts):
                err = abs(pred - gt)
                mae_list.append(err)
                mse_list.append((pred - gt) ** 2)

    mae = float(np.mean(mae_list))
    rmse = float(np.sqrt(np.mean(mse_list)))

    return mae, rmse


# ──────────────────────────────────────────────────────────────
# Per-image evaluation with CSV Organization
# ──────────────────────────────────────────────────────────────

def evaluate_and_save(model, loader, device, output_dir: str, stride_scale=1.0):

    model.eval()

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    csv_folder = "csv_reports"
    os.makedirs(csv_folder, exist_ok=True)

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join(csv_folder, f'report_{timestamp}.csv')

    results = []

    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating & Saving"):

            images = batch['image'].to(device)
            paths = batch['path']
            
            gt_counts = batch['count'].cpu().numpy().flatten()

            pred_maps = model(images)
            pred_counts = pred_maps.sum(dim=[1, 2, 3]).cpu().numpy() * stride_scale

            for i, (path, pred, gt) in enumerate(zip(paths, pred_counts, gt_counts)):

                img_name = Path(path).stem
                err = abs(pred - gt)

                density = pred_maps[i, 0].cpu().numpy()

                heatmap_path = os.path.join(output_dir, f'{img_name}_density.png')
                save_density_heatmap(density, heatmap_path)

                results.append({
                    'image': img_name,
                    'gt_count': float(gt),
                    'pred_count': float(pred),
                    'abs_error': float(err),
                })

                logger.info(f"{img_name}: GT={gt:.0f}  Pred={pred:.1f}  Err={err:.1f}")

    with open(csv_path, 'w', newline='') as f:

        writer = csv.DictWriter(
            f,
            fieldnames=['image', 'gt_count', 'pred_count', 'abs_error']
        )

        writer.writeheader()
        writer.writerows(results)

    errors = [r['abs_error'] for r in results]

    mae = np.mean(errors)
    rmse = np.sqrt(np.mean([e ** 2 for e in errors]))

    logger.info(f"\n{'='*40}")
    logger.info(f"FINAL MAE: {mae:.2f}   RMSE: {rmse:.2f}")
    logger.info(f"Heatmaps saved to: {output_dir}")
    logger.info(f"REPORT SAVED TO: {csv_path}")

    return mae, rmse


# ──────────────────────────────────────────────────────────────
# Heatmap Writer
# ──────────────────────────────────────────────────────────────

def save_density_heatmap(density: np.ndarray, path: str, colormap=cv2.COLORMAP_JET):

    density = np.clip(density, a_min=0, a_max=None)
    max_val = density.max()

    if max_val <= 0:
        max_val = 1e-8

    d_norm = density / max_val
    d_uint8 = (d_norm * 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(d_uint8, colormap)

    cv2.imwrite(path, heatmap)


# ──────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────

def parse_args():

    p = argparse.ArgumentParser(description='Evaluate crowd counting model')
    p.add_argument('--config', type=str, default='config.yaml')
    p.add_argument('--checkpoint', type=str, help='Override checkpoint path')
    p.add_argument('--output_dir', type=str, help='Override output directory')

    return p.parse_args()


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────

if __name__ == '__main__':

    args = parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(levelname)s | %(message)s'
    )

    with open(args.config, 'r') as f:
        cfg = yaml.safe_load(f)

    if 'evaluation' not in cfg:
        cfg['evaluation'] = {}

    if args.checkpoint:
        cfg['evaluation']['checkpoint'] = args.checkpoint

    if args.output_dir:
        cfg['evaluation']['prediction_dir'] = args.output_dir

    device_str = cfg.get('system', {}).get('device', 'auto')

    device = torch.device(
        'cuda' if (device_str == 'auto' and torch.cuda.is_available())
        else device_str if device_str != 'auto'
        else 'cpu'
    )

    from dataset import build_dataloaders
    from model import build_model

    _, val_loader = build_dataloaders(cfg)

    model = build_model(cfg).to(device)

    ckpt_path = cfg['evaluation'].get('checkpoint')
    if not ckpt_path or not os.path.exists(ckpt_path):
        logger.error(f"Checkpoint file not found: {ckpt_path}")
        exit(1)

    ckpt = torch.load(ckpt_path, map_location=device)

    if "model_state" in ckpt:
        model.load_state_dict(ckpt["model_state"])
    else:
        model.load_state_dict(ckpt)

    logger.info(f"Loaded checkpoint: {ckpt_path}")

    # FIX: STRIDE SCALE TEST
    # We default this to 1.0 because the total integral of the density map
    # should represent the total count, regardless of the output resolution.
    stride_scale = 1.0 

    # Logic to save predictions or just compute metrics
    if cfg['evaluation'].get('save_predictions', False):
        evaluate_and_save(
            model,
            val_loader,
            device,
            cfg['evaluation'].get('prediction_dir', 'predictions/'),
            stride_scale
        )
    else:
        mae, rmse = compute_metrics(
            model,
            val_loader,
            device,
            stride_scale
        )
        logger.info(f"MAE: {mae:.2f}   RMSE: {rmse:.2f}")