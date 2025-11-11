#!/bin/bash
################################################################################
# Training Script for Hybrid Wan VAE Integration
#
# This script trains a hybrid VAE that combines:
# - EasyAnimate's encoder (frozen, pretrained)
# - Learnable projection layer (4 -> 16 channels)
# - Wan2.1's decoder (pretrained, optionally fine-tuned)
#
# Usage:
#   bash scripts/train_vae_wan.sh
#
# Before running:
#   1. Update DATA_ROOT path in the config file
#   2. Update EASYANIMATE_VAE_PATH if different
#   3. Ensure you have enough GPU memory (recommend 4x A100 40GB)
#   4. Install required packages: pip install -U diffusers pytorch-lightning
################################################################################

# Configuration
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

# Training modes - uncomment the one you want to use
# MODE 1: Simple training without discriminator (recommended for quick iteration)
CONFIG="easyanimate/vae/configs/autoencoder/autoencoder_kl_wan_simple.yaml"

# MODE 2: Full training with GAN discriminator (better quality, slower)
# CONFIG="easyanimate/vae/configs/autoencoder/autoencoder_kl_wan_hybrid.yaml"

# Training parameters
NAME="wan_hybrid_$(date +%Y%m%d_%H%M%S)"
LOGDIR="logs/wan_vae"
GPUS="0,1,2,3"  # Adjust based on your GPU availability
NUM_NODES=1

# Data paths - UPDATE THESE!
# DATA_ROOT="/path/to/your/video/dataset"
# EASYANIMATE_VAE_PATH="models/Diffusion_Transformer/EasyAnimateV5-12b-zh-InP/vae/diffusion_pytorch_model.safetensors"

# Optional: Override config parameters via command line
# BATCH_SIZE=2
# LEARNING_RATE=2e-4
# MAX_EPOCHS=50

echo "=========================================="
echo "Hybrid Wan VAE Training"
echo "=========================================="
echo "Config: $CONFIG"
echo "Name: $NAME"
echo "GPUs: $GPUS"
echo "Log directory: $LOGDIR"
echo "=========================================="

# Check if diffusers has AutoencoderKLWan
python -c "from diffusers import AutoencoderKLWan; print('✓ AutoencoderKLWan available')" || {
    echo "ERROR: AutoencoderKLWan not found in diffusers"
    echo "Please upgrade: pip install -U diffusers"
    exit 1
}

# Run training
python scripts/train_vae.py \
    --base "$CONFIG" \
    --name "$NAME" \
    --logdir "$LOGDIR" \
    --train \
    --gpus "$GPUS" \
    --num_nodes "$NUM_NODES" \
    --seed 42

echo "=========================================="
echo "Training completed!"
echo "Checkpoints saved to: $LOGDIR/$NAME"
echo "=========================================="
