# Wan VAE Integration - Usage Guide

This guide provides step-by-step instructions for using Wan2.1's VAE with EasyAnimate.

## Table of Contents

1. [Quick Start](#quick-start)
2. [Installation](#installation)
3. [Data Preparation](#data-preparation)
4. [Training](#training)
5. [Inference](#inference)
6. [Troubleshooting](#troubleshooting)
7. [Advanced Usage](#advanced-usage)

## Quick Start

The fastest way to integrate Wan VAE is using the hybrid approach (EasyAnimate encoder + Wan decoder):

```bash
# 1. Install dependencies
pip install -U diffusers pytorch-lightning tensorboard

# 2. Prepare your video dataset (see Data Preparation section)

# 3. Run training
python scripts/train_wan_vae_hybrid.py \
    --data_root /path/to/your/videos \
    --data_json pretrain.json \
    --easyanimate_vae models/EasyAnimateV5/vae/diffusion_pytorch_model.safetensors \
    --output_dir outputs/wan_hybrid \
    --batch_size 2 \
    --gpus 0,1 \
    --max_epochs 20
```

## Installation

### Prerequisites

- Python 3.8+
- PyTorch 2.0+
- CUDA 11.8+ (for GPU training)
- Minimum 2x GPU with 24GB VRAM (recommended: 4x A100 40GB)

### Install Required Packages

```bash
# Upgrade diffusers to get AutoencoderKLWan
pip install -U diffusers

# Install other requirements
pip install pytorch-lightning tensorboard lpips opencv-python

# Verify installation
python -c "from diffusers import AutoencoderKLWan; print('✓ AutoencoderKLWan available')"
```

## Data Preparation

### 1. Video Dataset Structure

Organize your videos in the following structure:

```
/path/to/your/videos/
├── video1.mp4
├── video2.mp4
├── subfolder/
│   ├── video3.mp4
│   └── video4.mp4
└── ...
```

### 2. Create Data JSON

Create a `pretrain.json` file listing your videos:

```json
{
    "train": [
        {"path": "video1.mp4"},
        {"path": "video2.mp4"},
        {"path": "subfolder/video3.mp4"}
    ],
    "validation": [
        {"path": "subfolder/video4.mp4"}
    ]
}
```

Or use a simple list format:

```json
[
    "video1.mp4",
    "video2.mp4",
    "subfolder/video3.mp4"
]
```

### 3. Download Pretrained EasyAnimate VAE

Download the pretrained EasyAnimate VAE checkpoint:

```bash
# Example for EasyAnimateV5
huggingface-cli download aigc-apps/EasyAnimateV5-12b-zh-InP \
    vae/diffusion_pytorch_model.safetensors \
    --local-dir models/EasyAnimateV5
```

## Training

### Method 1: Using the Dedicated Training Script (Recommended)

```bash
python scripts/train_wan_vae_hybrid.py \
    --data_root /path/to/videos \
    --data_json pretrain.json \
    --easyanimate_vae models/EasyAnimateV5/vae/diffusion_pytorch_model.safetensors \
    --output_dir outputs/wan_hybrid \
    --trainable_components projection \
    --batch_size 2 \
    --gpus 0,1 \
    --max_epochs 30 \
    --learning_rate 2e-4
```

### Method 2: Using the Shell Script

```bash
# Edit the script to set your paths
nano scripts/train_vae_wan.sh

# Update these variables:
# - DATA_ROOT
# - EASYANIMATE_VAE_PATH

# Run training
bash scripts/train_vae_wan.sh
```

### Method 3: Using the Original train_vae.py

```bash
python scripts/train_vae.py \
    --base easyanimate/vae/configs/autoencoder/autoencoder_kl_wan_simple.yaml \
    --train \
    --gpus 0,1,2,3 \
    --name wan_hybrid_experiment
```

### Training Options

#### Trainable Components

- `projection`: Train only the 4→16 channel projection layer (fastest, recommended for initial training)
- `decoder`: Train only the Wan decoder (requires more memory)
- `both`: Train both projection and decoder (best quality, most expensive)

```bash
# Option 1: Train projection only (recommended start)
--trainable_components projection

# Option 2: Train decoder only
--trainable_components decoder

# Option 3: Train both (after projection converges)
--trainable_components both
```

#### With/Without GAN Loss

```bash
# Without GAN (faster, less memory)
python scripts/train_wan_vae_hybrid.py \
    --data_root /path/to/videos \
    --data_json pretrain.json \
    --easyanimate_vae models/EasyAnimateV5/vae/diffusion_pytorch_model.safetensors \
    --batch_size 2

# With GAN (better quality, slower)
python scripts/train_wan_vae_hybrid.py \
    --data_root /path/to/videos \
    --data_json pretrain.json \
    --easyanimate_vae models/EasyAnimateV5/vae/diffusion_pytorch_model.safetensors \
    --use_gan_loss \
    --batch_size 1  # Reduced batch size due to discriminator
```

### Monitoring Training

```bash
# Start TensorBoard
tensorboard --logdir outputs/wan_hybrid

# Open browser to http://localhost:6006
```

Monitor these metrics:
- `train/rec_loss`: Reconstruction loss (should decrease)
- `val/rec_loss`: Validation reconstruction loss (monitor for overfitting)
- `train/kl_loss`: KL divergence (should be small)

## Inference

### Using the Hybrid VAE for Encoding/Decoding

```python
import torch
from easyanimate.models.autoencoder_wan import AutoencoderKLWan, HybridWanVAE

# Load pretrained hybrid model
checkpoint = torch.load("outputs/wan_hybrid/checkpoints/best.ckpt")

# Create hybrid VAE
# ... (load EasyAnimate encoder and Wan decoder)
# ... (load trained projection layer from checkpoint)

# Encode video
video = torch.randn(1, 3, 9, 256, 256)  # B, C, T, H, W
latents = hybrid_vae.encode(video).latent_dist.sample()
print(f"Latent shape: {latents.shape}")  # (1, 4, 9, 32, 32)

# Project to 16 channels
latents_16ch = hybrid_vae.projection(latents)
print(f"Projected latent shape: {latents_16ch.shape}")  # (1, 16, 9, 32, 32)

# Decode with Wan decoder
reconstructed = hybrid_vae.decode(latents)
print(f"Reconstructed shape: {reconstructed.shape}")  # (1, 3, 9, 256, 256)
```

### Using Just Wan VAE

```python
from easyanimate.models.autoencoder_wan import AutoencoderKLWan

# Load Wan VAE
wan_vae = AutoencoderKLWan(
    pretrained_model_name_or_path="Wan-AI/Wan2.1-T2V-14B",
    subfolder="vae",
    use_tiling=True,  # Enable for large videos
)

# Encode
video = torch.randn(1, 3, 16, 512, 512)  # B, C, T, H, W
latents = wan_vae.encode(video).latent_dist.sample()
print(f"Latent shape: {latents.shape}")  # (1, 16, T//4, H//8, W//8)

# Decode
reconstructed = wan_vae.decode(latents).sample
print(f"Reconstructed shape: {reconstructed.shape}")
```

## Troubleshooting

### Out of Memory (OOM)

**Problem**: CUDA out of memory during training

**Solutions**:
1. Reduce batch size: `--batch_size 1`
2. Increase gradient accumulation: `--accumulate_grad_batches 4`
3. Reduce video resolution: `--video_size 128`
4. Reduce video length: `--video_len 5`
5. Use mixed precision: `--precision 16` (default)
6. Enable tiling in Wan VAE
7. Disable GAN loss (remove `--use_gan_loss`)

### AutoencoderKLWan Not Found

**Problem**: `ImportError: cannot import name 'AutoencoderKLWan'`

**Solution**: Upgrade diffusers
```bash
pip install -U diffusers
```

### Checkpoint Loading Errors

**Problem**: Cannot load EasyAnimate VAE checkpoint

**Solution**: Check the path and file format
```bash
# Should be a .safetensors or .ckpt file
ls -lh models/EasyAnimateV5/vae/diffusion_pytorch_model.safetensors
```

### Poor Reconstruction Quality

**Problem**: Reconstructed videos look blurry or have artifacts

**Solutions**:
1. Train longer (increase `--max_epochs`)
2. Use GAN loss (`--use_gan_loss`)
3. Train decoder as well (`--trainable_components both`)
4. Check that input videos are high quality
5. Increase video resolution during training
6. Lower learning rate if training is unstable

### Slow Training

**Problem**: Training is very slow

**Solutions**:
1. Use more GPUs: `--gpus 0,1,2,3`
2. Increase batch size if memory allows
3. Disable GAN loss for faster iteration
4. Use smaller video resolution initially
5. Reduce `--num_workers` if I/O bound
6. Enable benchmark mode (enabled by default)

## Advanced Usage

### Multi-Stage Training

Train in stages for best results:

**Stage 1: Train projection only**
```bash
python scripts/train_wan_vae_hybrid.py \
    --trainable_components projection \
    --max_epochs 20 \
    --output_dir outputs/stage1
```

**Stage 2: Fine-tune decoder**
```bash
python scripts/train_wan_vae_hybrid.py \
    --trainable_components decoder \
    --resume_from_checkpoint outputs/stage1/checkpoints/last.ckpt \
    --max_epochs 10 \
    --learning_rate 1e-5 \
    --output_dir outputs/stage2
```

**Stage 3: Joint fine-tuning with GAN**
```bash
python scripts/train_wan_vae_hybrid.py \
    --trainable_components both \
    --use_gan_loss \
    --resume_from_checkpoint outputs/stage2/checkpoints/last.ckpt \
    --max_epochs 10 \
    --learning_rate 5e-6 \
    --output_dir outputs/stage3
```

### Custom Video Lengths

For longer videos, adjust temporal batching:

```bash
python scripts/train_wan_vae_hybrid.py \
    --video_len 25 \
    --mini_batch_encoder 5 \
    --mini_batch_decoder 5 \
    --batch_size 1
```

### High-Resolution Training

For 512x512 or higher:

```bash
python scripts/train_wan_vae_hybrid.py \
    --video_size 512 \
    --batch_size 1 \
    --accumulate_grad_batches 8 \
    --gpus 0,1,2,3,4,5,6,7  # Use more GPUs
```

### Using Different Wan Models

```bash
# Use a different Wan model version
python scripts/train_wan_vae_hybrid.py \
    --wan_model_id "Wan-AI/Wan2.1-I2V-14B" \
    ...
```

## Expected Results

### Training Time

- **Projection only** (recommended): 1-3 days on 4x A100
- **Projection + Decoder**: 3-7 days on 4x A100
- **With GAN loss**: Add 50% more time

### Quality Metrics

After training, you should see:
- **PSNR**: >28 dB (projection only), >30 dB (with decoder fine-tuning)
- **SSIM**: >0.85 (projection only), >0.90 (with decoder fine-tuning)
- **Reconstruction Loss**: <0.05 (MSE)

### Checkpoint Size

- Projection layer only: ~1 MB
- Projection + Decoder: ~2 GB
- Full model with discriminator: ~3 GB

## Next Steps

After successfully training the hybrid VAE:

1. **Evaluate reconstruction quality** on held-out videos
2. **Integrate with EasyAnimate diffusion model** for generation
3. **Fine-tune on domain-specific data** (e.g., faces, landscapes)
4. **Experiment with higher resolutions** (512, 1024)
5. **Consider full integration** (16-channel latents throughout)

## Support

For issues and questions:
- Check the [Integration Plan](WAN_VAE_INTEGRATION_PLAN.md)
- Review training logs in TensorBoard
- Verify data loading with small dataset first
- Enable debugging: `--log_every_n_steps 10`

## References

- [Wan2.1 Paper](https://arxiv.org/abs/2503.20314)
- [Wan2.1 GitHub](https://github.com/Wan-Video/Wan2.1)
- [EasyAnimate Documentation](https://github.com/aigc-apps/EasyAnimate)
- [Diffusers AutoencoderKLWan Docs](https://huggingface.co/docs/diffusers/en/api/models/autoencoder_kl_wan)
