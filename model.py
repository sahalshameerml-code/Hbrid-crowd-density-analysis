"""
model.py — Crowd counting and forecasting models.
Updated with Progressive Dilation for high-density accuracy.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from typing import Optional


# ──────────────────────────────────────────────────────────────
# Helper: make_layers (VGG-style)
# ──────────────────────────────────────────────────────────────

def make_layers(cfg, in_channels=3, batch_norm=False, dilation=1):
    """
    Modified to support variable dilation rates per layer.
    'dilation' can be a single int or a list of ints matching the length of cfg.
    """
    layers = []
    
    # Ensure dilation is a list matching the length of the config
    if isinstance(dilation, int):
        dilation = [dilation] * len(cfg)
        
    dilation_idx = 0
    for v in cfg:
        if v == 'M':
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        else:
            # Use the specific dilation rate for this convolutional layer
            d = dilation[dilation_idx]
            conv = nn.Conv2d(in_channels, v, kernel_size=3,
                             padding=d, dilation=d)

            if batch_norm:
                layers += [conv, nn.BatchNorm2d(v), nn.ReLU(inplace=True)]
            else:
                layers += [conv, nn.ReLU(inplace=True)]

            in_channels = v
            dilation_idx += 1

    return nn.Sequential(*layers)


# ──────────────────────────────────────────────────────────────
# CSRNet
# ──────────────────────────────────────────────────────────────

class CSRNet(nn.Module):
    FRONTEND_CONFIG = [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 'M', 512, 512, 512]
    
    # Configuration for the dilated backend
    BACKEND_CONFIG = [512, 512, 512, 256, 128, 64]
    
    # IMPROVED: Progressive dilation (2,2,2,4,4,4) helps capture 
    # different crowd densities more effectively than a fixed rate.
    BACKEND_DILATIONS = [2, 2, 2, 4, 4, 4]

    def __init__(self, pretrained: bool = True, dropout: float = 0.5):
        super().__init__()

        # Frontend: First 10 layers of VGG16
        self.frontend = make_layers(self.FRONTEND_CONFIG)
        
        # Backend: Dilated convolutions to expand receptive field
        self.backend = make_layers(
            self.BACKEND_CONFIG,
            in_channels=512,
            dilation=self.BACKEND_DILATIONS
        )

        self.output = nn.Conv2d(64, 1, kernel_size=1)
        self.dropout = nn.Dropout2d(p=dropout)

        self._init_weights(self.backend)
        self._init_weights(self.output)

        if pretrained:
            self._load_pretrained_frontend()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.frontend(x)
        x = self.dropout(x)
        x = self.backend(x)
        x = self.output(x)
        return x

    def _load_pretrained_frontend(self):
        vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
        pretrained_dict = vgg.features[:23].state_dict()
        model_dict = self.frontend.state_dict()

        pretrained_dict = {
            k: v for k, v in pretrained_dict.items()
            if k in model_dict and v.shape == model_dict[k].shape
        }

        model_dict.update(pretrained_dict)
        self.frontend.load_state_dict(model_dict)

    @staticmethod
    def _init_weights(layer):
        for m in layer.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(
                    m.weight,
                    mode='fan_out',
                    nonlinearity='relu'
                )
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)


# ──────────────────────────────────────────────────────────────
# MCNN (Remains Same)
# ──────────────────────────────────────────────────────────────

class MCNNColumn(nn.Module):
    def __init__(self, filter_size: int, in_channels: int = 1):
        super().__init__()
        p = filter_size // 2
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 16, filter_size, padding=p),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(16, 32, 5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 16, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 8, 3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class MCNN(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.col1 = MCNNColumn(9, 1)
        self.col2 = MCNNColumn(7, 1)
        self.col3 = MCNNColumn(5, 1)
        self.merge = nn.Conv2d(24, 1, kernel_size=1)
        self._init_weights()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gray = (
            0.299 * x[:, 0:1] +
            0.587 * x[:, 1:2] +
            0.114 * x[:, 2:3]
        )

        out1 = self.col1(gray)
        out2 = self.col2(gray)
        out3 = self.col3(gray)

        out = torch.cat([out1, out2, out3], dim=1)
        density = self.merge(out)
        
        target_h, target_w = x.shape[2] // 8, x.shape[3] // 8
        density = upsample_density(density, size=(target_h, target_w))

        return density

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(
                    m.weight,
                    mode='fan_out',
                    nonlinearity='relu'
                )
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)


# ──────────────────────────────────────────────────────────────
# Crowd Forecaster (Remains Same)
# ──────────────────────────────────────────────────────────────

class CrowdForecaster(nn.Module):
    def __init__(
        self,
        input_size: int = 1,
        hidden_size: int = 128,
        num_layers: int = 2,
        forecast_horizon: int = 10,
        rnn_type: str = 'GRU',
        dropout: float = 0.2,
    ):
        super().__init__()
        self.forecast_horizon = forecast_horizon
        RNN = nn.GRU if rnn_type.upper() == 'GRU' else nn.LSTM
        self.rnn = RNN(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, forecast_horizon),
            nn.ReLU()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)
        last_hidden = out[:, -1, :]
        return self.fc(last_hidden)


# ──────────────────────────────────────────────────────────────
# Utility
# ──────────────────────────────────────────────────────────────

def upsample_density(density, size):
    return F.interpolate(
        density,
        size=size,
        mode="bilinear",
        align_corners=False
    )


# ──────────────────────────────────────────────────────────────
# Model Factory (Remains Same)
# ──────────────────────────────────────────────────────────────

MODEL_REGISTRY = {
    'csrnet': CSRNet,
    'mcnn': MCNN,
}

def build_model(cfg: dict) -> nn.Module:
    arch = cfg['model'].get('architecture', 'csrnet').lower()
    if arch not in MODEL_REGISTRY:
        raise ValueError(f"Unknown architecture '{arch}'. Available: {list(MODEL_REGISTRY.keys())}")

    model_cls = MODEL_REGISTRY[arch]
    kwargs = {
        'pretrained': cfg['model'].get('pretrained_backbone', True),
        'dropout': cfg['model'].get('dropout', 0.5)
    }
    return model_cls(**kwargs)

def build_forecaster(cfg: dict) -> CrowdForecaster:
    fc = cfg['forecasting']
    return CrowdForecaster(
        input_size=1,
        hidden_size=fc['hidden_size'],
        num_layers=fc['num_layers'],
        forecast_horizon=fc['forecast_horizon'],
        rnn_type=fc['model'],
        dropout=fc['dropout'],
    )