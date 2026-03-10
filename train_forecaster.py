"""
train_forecaster.py — Train the GRU/LSTM crowd forecaster.
FIXED: Automatically handles column naming discrepancies in CSV.
"""

import argparse
import logging
import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import yaml

from model import build_forecaster

# Setup logging properly
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s | %(levelname)s | %(message)s')
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────
#  Time-Series Dataset
# ──────────────────────────────────────────────────────────────

class CrowdTimeSeriesDataset(Dataset):
    """
    Sliding-window dataset from a CSV of crowd counts.
    """

    def __init__(self, counts: np.ndarray, seq_len: int, horizon: int, max_val: float = None):
        self.counts = counts.astype(np.float32)
        self.seq_len = seq_len
        self.horizon = horizon
        
        if max_val is None:
            self.max_val = self.counts.max() + 1e-6
        else:
            self.max_val = max_val

    def __len__(self):
        return len(self.counts) - self.seq_len - self.horizon + 1

    def __getitem__(self, idx):
        x = self.counts[idx: idx + self.seq_len] / self.max_val
        y = self.counts[idx + self.seq_len: idx + self.seq_len + self.horizon] / self.max_val
        return (torch.tensor(x).unsqueeze(-1),   # (seq_len, 1)
                torch.tensor(y))                  # (horizon,)


# ──────────────────────────────────────────────────────────────
#  Training Loop
# ──────────────────────────────────────────────────────────────

def train_forecaster(cfg: dict):
    fc = cfg['forecasting']
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load data
    if not os.path.exists(fc['data_path']):
        logger.error(f"Data file not found: {fc['data_path']}")
        return

    df = pd.read_csv(fc['data_path'])
    
    # --- SMART COLUMN FIX START ---
    # Try common names, fallback to the last column if 'count' is missing
    target_col = None
    for col in ['count', 'Pred', 'predicted_count', 'total']:
        if col in df.columns:
            target_col = col
            break
    
    if target_col is None:
        target_col = df.columns[-1] # Grab the last column (usually the values)
    
    counts = df[target_col].values.astype(np.float32)
    logger.info(f"Loaded {len(counts)} time steps using column '{target_col}'")
    # --- SMART COLUMN FIX END ---

    if len(counts) < (fc['sequence_length'] + fc['forecast_horizon']):
        logger.error("Not enough data rows in CSV to create windows. Run more evaluations!")
        return

    # Train/val split (80/20)
    split = int(0.8 * len(counts))
    train_counts = counts[:split]
    val_counts = counts[split:]

    seq_len = fc['sequence_length']
    horizon = fc['forecast_horizon']

    train_ds = CrowdTimeSeriesDataset(train_counts, seq_len, horizon)
    val_ds = CrowdTimeSeriesDataset(val_counts, seq_len, horizon, max_val=train_ds.max_val)

    train_loader = DataLoader(train_ds, batch_size=fc.get('batch_size', 32), shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=fc.get('batch_size', 32), shuffle=False)

    # Model
    model = build_forecaster(cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=fc.get('learning_rate', 0.001))
    criterion = nn.MSELoss()

    best_val_loss = float('inf')
    ckpt_path = fc['checkpoint']
    os.makedirs(os.path.dirname(ckpt_path) if os.path.dirname(ckpt_path) else '.', exist_ok=True)

    epochs = fc.get('epochs', 50)

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            pred = model(x)
            loss = criterion(pred, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                val_loss += criterion(model(x), y).item()

        train_loss /= len(train_loader)
        val_loss   /= len(val_loader)

        if (epoch + 1) % 5 == 0 or epoch == 0:
            logger.info(f"Epoch [{epoch+1}/{epochs}]  Train MSE: {train_loss:.6f}  Val MSE: {val_loss:.6f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'max_val': train_ds.max_val,
                'seq_len': seq_len,
                'horizon': horizon
            }, ckpt_path)

    logger.info(f"Forecaster training complete. Best val loss: {best_val_loss:.6f}")
    logger.info(f"Saved to: {ckpt_path}")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='config.yaml')
    p.add_argument('--data', type=str)
    args = p.parse_args()

    with open(args.config, 'r') as f:
        cfg = yaml.safe_load(f)

    if args.data:
        if 'forecasting' not in cfg:
            cfg['forecasting'] = {}
        cfg['forecasting']['data_path'] = args.data

    train_forecaster(cfg)