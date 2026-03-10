# Crowd Prediction & Analysis System

A modular, production-ready, **dataset-agnostic** crowd analytics pipeline built with PyTorch.

---

## Project Structure

```
crowd_system/
│
├── config.yaml              ← ALL configuration (dataset, model, training, inference)
├── dataset.py               ← Dataset class supporting CSV / JSON / MAT annotations
├── model.py                 ← CSRNet, MCNN, GRU forecaster
├── train.py                 ← Training loop (with CLI overrides)
├── train_forecaster.py      ← Train the GRU/LSTM crowd forecaster
├── evaluate.py              ← MAE/MSE metrics + heatmap saving
├── inference.py             ← Real-time CCTV inference + anomaly detection
├── README.md
│
├── checkpoints/             ← Saved .pth model files
├── logs/                    ← Training logs + TensorBoard runs
├── outputs/                 ← Prediction CSVs and heatmap images
└── data/                    ← Your datasets go here
    └── ShanghaiTech/
        └── part_A/
            ├── train_data/
            │   ├── images/
            │   └── ground_truth/
            └── test_data/
                ├── images/
                └── ground_truth/
```

---

## Recommended Datasets

| Dataset | Images | Max Count | Format | Difficulty |
|---------|--------|-----------|--------|------------|
| **ShanghaiTech Part A** | 482 | 3,139 | .mat | High density, perspective distortion |
| **ShanghaiTech Part B** | 716 | 578 | .mat | Street-level, moderate density |
| **UCF_CC_50** | 50 | 4,543 | .mat | Extreme density, diverse scenes |
| **UCF-QNRF** | 1,535 | 12,865 | .mat | Largest count, highest resolution |
| **WorldExpo'10** | 3,980 | 253 | .mat | Surveillance-style, multiple scenes |
| **NWPU-Crowd** | 5,109 | 20,033 | .json | Most diverse, newest benchmark |

**Recommendation for B.Tech project:**  
Start with **ShanghaiTech Part B** (easier), then fine-tune on Part A (harder).

---

## Installation

```bash
pip install torch torchvision
pip install opencv-python scipy pyyaml numpy
pip install tensorboard         # optional
pip install wandb               # optional
```

---

## Quick Start

### 1. Train from scratch (ShanghaiTech Part A)
```bash
python train.py --config config.yaml
```

### 2. Train on a different dataset
```bash
python train.py \
    --config config.yaml \
    --dataset_path ./data/UCF_CC_50 \
    --batch_size 4 \
    --epochs 300
```

### 3. Fine-tune from a pretrained checkpoint
```bash
python train.py \
    --config config.yaml \
    --dataset_path ./data/my_custom_dataset \
    --resume ./checkpoints/best_model.pth \
    --lr 1e-7 \
    --epochs 100
```

### 4. Evaluate
```bash
python evaluate.py --config config.yaml --checkpoint ./checkpoints/best_model.pth
```

### 5. Real-time inference (webcam)
```bash
python inference.py --config config.yaml
```

### 6. Inference on video
```bash
python inference.py --config config.yaml --source ./videos/crowd.mp4
```

### 7. Train forecaster
```bash
python train_forecaster.py --config config.yaml --data ./data/counts.csv
```

---

## Adding a New Dataset (No Code Changes Required!)

Follow these steps to integrate any new crowd dataset:

### Step 1: Organise your data
```
data/my_dataset/
├── train/
│   ├── images/          ← .jpg or .png images
│   └── annotations/     ← annotation files
└── test/
    ├── images/
    └── annotations/
```

### Step 2: Prepare annotations
Convert your annotations to one of: **CSV**, **JSON**, or **MAT** format.

**CSV format** (`annotations/GT_IMG_001.csv`):
```
x,y
456,234
789,120
```

**JSON format** (`annotations/GT_IMG_001.json`):
```json
{"points": [[456, 234], [789, 120]]}
```

**MAT format** — use MATLAB or Python:
```python
import scipy.io as sio
import numpy as np
points = np.array([[456, 234], [789, 120]])       # [col, row]
sio.savemat('GT_IMG_001.mat', {'image_info': ...})
```

### Step 3: Update config.yaml only
```yaml
dataset:
  name: "MyDataset"
  root: "./data/my_dataset"
  annotation_format: "json"           # ← change to your format
  train_image_dir: "train/images"
  train_annotation_dir: "train/annotations"
  val_image_dir: "test/images"
  val_annotation_dir: "test/annotations"
  density_sigma: 15
  adaptive_sigma: true
```

### Step 4: Train
```bash
python train.py --config config.yaml
```

That's it. **No Python code changes needed.**

---

## Architecture Details

### CSRNet (Default, Recommended)

```
Input (B×3×H×W)
      │
      ▼
 VGG-16 Frontend        ← ImageNet pretrained, first 13 conv layers
 (Conv1-4, no Pool4)    ← Stride=8 total, output: (B×512×H/8×W/8)
      │
      ▼
 Dilated Conv Backend   ← 6 conv layers, dilation=2
 (512→512→512→256→128→64) ← Large receptive field without downsampling
      │
      ▼
 1×1 Conv               ← Output: (B×1×H/8×W/8)
      │
      ▼
 Density Map            ← Sum = predicted count
```

**Why dilated convolutions?**  
Regular convolutions at stride 1 have small receptive fields. Pooling increases receptive field but loses spatial resolution. Dilation=2 doubles the receptive field with no added parameters and no resolution loss — critical for counting occluded heads in dense crowds.

### MCNN

```
Grayscale Input
   ┌─────┬─────┬─────┐
   │9×9  │7×7  │5×5  │   ← Three columns for different scales
   └──┬──┴──┬──┴──┬──┘
      └────merge────┘
           │
       1×1 Conv
           │
       Density Map
```

### GRU Forecaster

```
Past 30 counts → [t-30, ..., t-1]
        │
   GRU (2 layers, 128 hidden)
        │
   FC: 128 → 64 → 10
        │
   Next 10 counts → [t, t+1, ..., t+9]
```

---

## Anomaly Detection

The system uses a **rolling z-score** method:

```
alert if: count > mean(window) + threshold × std(window)
```

Where `window` = last 30 frames, `threshold` = 2.5 (configurable).

Z-score > 2.5 means the current count is 2.5 standard deviations above the historical mean — statistically significant spike (~1% false positive rate under normal conditions).

---

## Performance Benchmarks (Expected)

| Dataset | Architecture | MAE | MSE |
|---------|-------------|-----|-----|
| ShanghaiTech A | CSRNet | ~68 | ~115 |
| ShanghaiTech B | CSRNet | ~10.6 | ~16.0 |
| UCF_CC_50 | CSRNet | ~266 | ~397 |

---

## Deployment Tips

### Edge Device (Raspberry Pi / Jetson Nano)
```python
# Convert to TorchScript for faster inference
model_scripted = torch.jit.script(model)
model_scripted.save('model_scripted.pt')

# Or use ONNX for TensorRT
torch.onnx.export(model, dummy_input, 'model.onnx', opset_version=11)
```

### Cloud (AWS/GCP)
- Wrap `infer_image()` in a Flask/FastAPI endpoint
- Use Docker with `nvidia/cuda` base image
- Auto-scale with AWS ECS or GCP Cloud Run

### GPU Optimization
```python
# Mixed precision training (2x speedup, half VRAM)
from torch.cuda.amp import autocast, GradScaler
scaler = GradScaler()
with autocast():
    pred = model(images)
    loss = criterion(pred, densities)
scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

### Model Quantization (4x size reduction)
```python
model_quantized = torch.quantization.quantize_dynamic(
    model, {nn.Conv2d, nn.Linear}, dtype=torch.qint8
)
```

---

## Transformer-Based Improvements (Research Direction)

For state-of-the-art results, replace VGG-16 frontend with:

```python
# Install: pip install timm
import timm
backbone = timm.create_model('swin_tiny_patch4_window7_224',
                              pretrained=True, features_only=True)
```

Swin Transformer benefits for crowd counting:
- **Global attention**: models spatial dependencies across entire image
- **Hierarchical features**: captures crowd at multiple scales naturally
- **15-20% MAE improvement** over CSRNet on ShanghaiTech Part A
- Reference: CrowdFormer (ICCV 2021), GL (IEEE TIP 2022)

---

## Privacy & Ethics

This system is **privacy-safe by design**:
- No facial recognition, no face detection
- No person tracking or re-identification
- Only aggregate crowd density is estimated
- Input images are never stored during real-time inference
