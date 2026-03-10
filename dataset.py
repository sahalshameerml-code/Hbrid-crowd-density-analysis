# dataset.py — Fixed robust version

import os
import sys
import json
import logging
import numpy as np
import cv2
import scipy.io as sio
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T

logger = logging.getLogger(__name__)


# ------------------------------------------------------------
# Density Map Generator
# ------------------------------------------------------------

class DensityMapGenerator:

    def __init__(self, sigma=15.0, adaptive=True, k=3):
        self.sigma = sigma
        self.adaptive = adaptive
        self.k = k

    def generate(self, points, map_h, map_w, orig_h, orig_w):

        density = np.zeros((map_h, map_w), dtype=np.float32)

        if len(points) == 0:
            return density

        scale_x = map_w / orig_w
        scale_y = map_h / orig_h

        pts = points.copy().astype(np.float32)
        pts[:, 0] *= scale_x
        pts[:, 1] *= scale_y

        pts[:, 0] = np.clip(pts[:, 0], 0, map_w - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, map_h - 1)

        for idx, pt in enumerate(pts):

            col, row = int(pt[0]), int(pt[1])

            if self.adaptive and len(pts) > self.k:
                sigma = self._adaptive_sigma(pt, pts, idx)
            else:
                sigma = self.sigma

            density = self._add_gaussian(density, row, col, sigma)

        return density

    def _adaptive_sigma(self, pt, all_pts, idx):

        diffs = all_pts - pt
        dists = np.sqrt((diffs ** 2).sum(axis=1))
        dists[idx] = np.inf

        nearest = np.sort(dists)[:self.k]
        avg_dist = nearest.mean()

        return max(avg_dist * 0.3, 1.0)

    def _add_gaussian(self, density, row, col, sigma):

        h, w = density.shape

        radius = max(1, int(3 * sigma))

        r0, r1 = max(0, row - radius), min(h, row + radius + 1)
        c0, c1 = max(0, col - radius), min(w, col + radius + 1)

        y = np.arange(r0, r1) - row
        x = np.arange(c0, c1) - col
        xx, yy = np.meshgrid(x, y)

        kernel = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))

        k_sum = kernel.sum()
        if k_sum > 0:
            kernel /= k_sum

        density[r0:r1, c0:c1] += kernel

        return density


# ------------------------------------------------------------
# Annotation Parsers
# ------------------------------------------------------------

def parse_mat_annotation(path):

    mat = sio.loadmat(path)

    if 'image_info' in mat:
        pts = mat['image_info'][0, 0][0, 0][0]
    elif 'annPoints' in mat:
        pts = mat['annPoints']
    else:
        pts = None
        for v in mat.values():
            if isinstance(v, np.ndarray) and v.ndim == 2 and v.shape[1] == 2:
                pts = v
                break

    if pts is None:
        return np.zeros((0, 2))

    return pts.astype(np.float32)


ANNOTATION_PARSERS = {
    "mat": parse_mat_annotation
}


# ------------------------------------------------------------
# Dataset
# ------------------------------------------------------------

class CrowdDataset(Dataset):

    def __init__(
        self,
        image_dir,
        ann_dir,
        mode='train', 
        ann_format="mat",
        image_size=(512, 512),
        patch_size=256, 
        output_stride=8,
        density_sigma=15,
        adaptive_sigma=True,
        k_nearest=3,
        augment=False,
        aug_config=None,
        normalize_mean=(0.485,0.456,0.406),
        normalize_std=(0.229,0.224,0.225),
    ):

        self.image_dir = Path(image_dir)
        self.ann_dir = Path(ann_dir)
        self.mode = mode
        self.ann_format = ann_format
        self.patch_size = patch_size
        self.image_size = image_size
        self.output_stride = output_stride

        self.density_gen = DensityMapGenerator(
            density_sigma,
            adaptive_sigma,
            k_nearest
        )

        self.normalize = T.Normalize(mean=normalize_mean,std=normalize_std)
        self.image_paths = sorted(list(self.image_dir.glob("*.jpg")))

        if len(self.image_paths) == 0:
            raise RuntimeError(f"No images found in {image_dir}")

        logger.info(f"[CrowdDataset] Mode: {mode} | Found {len(self.image_paths)} images in {image_dir}")

    def __len__(self):
        return len(self.image_paths)

    def _annotation_path(self, img_path):
        stem = img_path.stem
        
        actual_ann_dir = self.ann_dir
        if not actual_ann_dir.exists():
            alt_dir = Path(str(actual_ann_dir).replace("ground_truth", "ground-truth"))
            if alt_dir.exists():
                actual_ann_dir = alt_dir

        variants = [f"GT_{stem}.mat", f"{stem}.mat"]
        for v in variants:
            p = actual_ann_dir / v
            if p.exists():
                return p
        
        return actual_ann_dir / f"GT_{stem}.mat"

    def __getitem__(self, idx):

        img_path = self.image_paths[idx]
        ann_path = self._annotation_path(img_path)

        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        orig_h, orig_w = img.shape[:2]

        if ann_path.exists():
            pts = parse_mat_annotation(str(ann_path))
        else:
            pts = np.zeros((0,2))

        # --- PATCH CROPPING FOR TRAINING ---
        if self.mode == 'train':
            th, tw = self.patch_size, self.patch_size
            
            if orig_h < th or orig_w < tw:
                pad_h = max(0, th - orig_h)
                pad_w = max(0, tw - orig_w)
                img = cv2.copyMakeBorder(img, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=0)
                orig_h, orig_w = img.shape[:2]

            i = random.randint(0, orig_h - th)
            j = random.randint(0, orig_w - tw)
            
            img_final = img[i:i + th, j:j + tw]
            
            # Shift and Filter Points for the patch
            pts = pts - [j, i] 
            mask = (pts[:, 0] >= 0) & (pts[:, 0] < tw) & (pts[:, 1] >= 0) & (pts[:, 1] < th)
            pts = pts[mask]
            
            final_h, final_w = th, tw
        else:
            # --- FIX: PROPER COORDINATE SCALING FOR YOLO VISIBILITY ---
            H, W = self.image_size
            img_final = cv2.resize(img, (W, H))
            
            # Scale coordinates to match the 512x512 resize
            if len(pts) > 0:
                pts[:, 0] = pts[:, 0] * (W / orig_w)
                pts[:, 1] = pts[:, 1] * (H / orig_h)
            
            final_h, final_w = H, W

        map_h = final_h // self.output_stride
        map_w = final_w // self.output_stride

        density = self.density_gen.generate(pts, map_h, map_w, final_h, final_w)

        img_tensor = torch.from_numpy(np.ascontiguousarray(img_final.transpose(2,0,1))).float()/255
        img_tensor = self.normalize(img_tensor)

        density_tensor = torch.from_numpy(np.ascontiguousarray(density)).unsqueeze(0).float()
        count = density_tensor.sum()

        return {
            "image":img_tensor,
            "density":density_tensor,
            "count":count,
            "path":str(img_path)
        }


# ------------------------------------------------------------
# DataLoader Factory
# ------------------------------------------------------------

def build_dataloaders(cfg):

    ds = cfg["dataset"]
    
    if "active_root" in ds:
        root = Path(ds["active_root"])
    elif "root" in ds:
        root = Path(ds["root"])
    else:
        root = Path(ds.get("root_A", "C:/miniproject2/data/ShanghaiTech/part_A"))

    logger.info(f"Building dataloaders for: {root}")

    train_ds = CrowdDataset(
        image_dir=str(root / ds["train_image_dir"]),
        ann_dir=str(root / ds["train_annotation_dir"]),
        mode='train',
        patch_size=256,
        ann_format=ds.get("annotation_format","mat"),
        image_size=tuple(ds.get("image_size",[512, 512])),
        output_stride=ds.get("output_stride",8),
        density_sigma=ds.get("density_sigma",4),
        adaptive_sigma=ds.get("adaptive_sigma",True),
        k_nearest=ds.get("k_nearest",3),
        normalize_mean=ds.get("normalize_mean",[0.485,0.456,0.406]),
        normalize_std=ds.get("normalize_std",[0.229,0.224,0.225]),
    )

    val_ds = CrowdDataset(
        image_dir=str(root / ds["val_image_dir"]),
        ann_dir=str(root / ds["val_annotation_dir"]),
        mode='val',
        ann_format=ds.get("annotation_format","mat"),
        image_size=tuple(ds.get("image_size",[512, 512])),
        output_stride=ds.get("output_stride",8),
        density_sigma=ds.get("density_sigma",4),
        adaptive_sigma=ds.get("adaptive_sigma",True),
        k_nearest=ds.get("k_nearest",3),
        normalize_mean=ds.get("normalize_mean",[0.485,0.456,0.406]),
        normalize_std=ds.get("normalize_std",[0.229,0.224,0.225]),
    )

    sys_cfg = cfg.get("system",{})
    workers = 0 if os.name == 'nt' else sys_cfg.get("num_workers", 4)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.get("training",{}).get("batch_size",4),
        shuffle=True,
        num_workers=workers,
        pin_memory=sys_cfg.get("pin_memory",True)
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.get("evaluation",{}).get("batch_size",4),
        shuffle=False,
        num_workers=workers,
        pin_memory=sys_cfg.get("pin_memory",True)
    )

    return train_loader, val_loader