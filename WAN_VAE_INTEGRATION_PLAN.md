# Integration Plan: Wan2.1 VAE into EasyAnimate

## Executive Summary

This document outlines the plan to integrate Wan2.1's AutoencoderKLWan into EasyAnimate's training and inference pipeline, replacing or augmenting the existing AutoencoderKLMagvit decoder.

## 1. Architecture Comparison

### Current EasyAnimate VAE (AutoencoderKLMagvit)
- **Base Channels**: 128
- **Channel Multipliers**: [1, 2, 4, 4]
- **Latent Channels**: 4
- **Scaling Factor**: 0.1825 (single scalar)
- **Compression**: Spatial compression with 3D convolutions
- **Architecture**: Omnigen-based encoder/decoder with causal 3D convolutions

### Wan2.1 VAE (AutoencoderKLWan)
- **Base Dimension**: 96
- **Dimension Multipliers**: [1, 2, 4, 4]
- **Latent Channels**: 16 (4x more than EasyAnimate!)
- **Temporal Compression**: 4x
- **Spatial Compression**: 8x
- **Normalization**: Per-channel mean/std normalization (16 values each)
- **Architecture**: 3D causal VAE optimized for unlimited-length video
- **Special Features**: Tiled encoding/decoding, sliced VAE decoding

## 2. Key Differences & Challenges

### 2.1 Latent Space Mismatch
- **Problem**: EasyAnimate expects 4-channel latents, Wan VAE produces 16-channel latents
- **Impact**: The diffusion model (transformer) must be retrained or adapted
- **Solution Options**:
  1. **Full Integration**: Retrain the entire diffusion model with 16-channel latents
  2. **Hybrid Approach**: Train an adapter/projection layer (16→4 channels)
  3. **Decoder-Only**: Use Wan decoder with existing encoder (requires normalization alignment)

### 2.2 Scaling Factor Differences
- **EasyAnimate**: Single scalar (0.1825)
- **Wan VAE**: Separate temporal (4x) and spatial (8x) + per-channel normalization
- **Solution**: Implement proper normalization in the wrapper

### 2.3 Temporal Compression
- **EasyAnimate**: Variable temporal compression based on architecture
- **Wan VAE**: Fixed 4x temporal compression
- **Impact**: Video length handling needs adjustment

## 3. Integration Strategy

### Phase 1: Wrapper Implementation ✓ (To Do)
Create `AutoencoderKLWan` wrapper class in EasyAnimate that:
- Loads Wan2.1 VAE from Hugging Face
- Implements EasyAnimate-compatible encode/decode interface
- Handles normalization conversions
- Supports tiled encoding/decoding for memory efficiency
- Maintains backward compatibility with existing code

**File**: `easyanimate/models/autoencoder_wan.py`

### Phase 2: Configuration Setup ✓ (To Do)
Create configuration files for Wan VAE training:
- VAE config: `easyanimate/vae/configs/autoencoder/autoencoder_kl_wan.yaml`
- Training config with proper hyperparameters
- Data loading configuration

### Phase 3: Training Script ✓ (To Do)
Implement training options:

**Option A: Decoder-Only Fine-tuning** (Recommended for quick start)
- Use EasyAnimate encoder (4 channels)
- Add projection layer: 4→16 channels
- Use Wan decoder (16→RGB)
- Fine-tune on video reconstruction task

**Option B: Full VAE Training**
- Use complete Wan VAE (16 channels)
- Retrain diffusion model for 16-channel latents
- Longer training time but potentially better quality

### Phase 4: Testing & Validation ✓ (To Do)
- Unit tests for encode/decode
- Reconstruction quality metrics (PSNR, SSIM, LPIPS)
- Memory usage profiling
- Temporal consistency validation

## 4. Implementation Details

### 4.1 File Structure
```
easyanimate/
├── models/
│   ├── autoencoder_magvit.py (existing)
│   └── autoencoder_wan.py (NEW - Wan VAE wrapper)
├── vae/
│   ├── configs/autoencoder/
│   │   └── autoencoder_kl_wan.yaml (NEW)
│   └── ldm/models/
│       └── wan_vae_model.py (NEW - Lightning module)
scripts/
├── train_vae.py (existing - will support Wan VAE)
└── train_vae_wan.sh (NEW - training script)
```

### 4.2 Training Approaches

#### Approach 1: Hybrid Encoder-Decoder (RECOMMENDED)
**Rationale**: Fastest path to integration, leverages both architectures

**Architecture**:
```
Input Video (B, C, T, H, W)
    ↓
EasyAnimate Encoder (4-channel latents)
    ↓
Projection Layer (4→16 channels) [TRAINABLE]
    ↓
Wan Decoder (16-channel latents)
    ↓
Output Video (B, C, T, H, W)
```

**Training**:
- Freeze EasyAnimate encoder (pretrained)
- Freeze Wan decoder (pretrained) initially
- Train projection layer (4→16) with reconstruction loss
- Optional: Fine-tune Wan decoder after projection layer converges

**Advantages**:
- Fast training (only projection layer initially)
- Leverages pretrained components
- Compatible with existing EasyAnimate latents

**Training Time**: ~1-3 days on 8xGPU

#### Approach 2: Full Wan VAE Integration
**Rationale**: Maximum quality, full utilization of Wan's capabilities

**Architecture**:
```
Input Video (B, C, T, H, W)
    ↓
Wan Encoder (16-channel latents)
    ↓
[DIFFUSION MODEL MUST BE RETRAINED FOR 16 CHANNELS]
    ↓
Wan Decoder (16-channel latents)
    ↓
Output Video (B, C, T, H, W)
```

**Training**:
- Use pretrained Wan VAE
- Retrain entire diffusion transformer for 16-channel latents
- Requires significantly more compute and time

**Advantages**:
- Full Wan VAE capabilities
- Better temporal consistency (designed for unlimited length)
- Higher quality reconstruction

**Disadvantages**:
- Requires retraining diffusion model (expensive)
- Longer development time

**Training Time**: ~2-4 weeks on 8xGPU

#### Approach 3: Decoder-Only Replacement
**Rationale**: Quick experiment to test Wan decoder quality

**Architecture**:
```
Input Video (B, C, T, H, W)
    ↓
EasyAnimate Encoder (4-channel latents)
    ↓
Upsample/Project (4→16 channels, spatial expansion)
    ↓
Wan Decoder (16-channel latents)
    ↓
Output Video (B, C, T, H, W)
```

**Training**:
- Freeze encoder
- Train upsampling layer + fine-tune decoder
- Focus on reconstruction quality

**Training Time**: ~2-5 days on 8xGPU

## 5. Loss Functions

### Reconstruction Losses
```python
l1_loss = F.l1_loss(reconstructed, target)
l2_loss = F.mse_loss(reconstructed, target)
perceptual_loss = LPIPS(reconstructed, target)
```

### Temporal Consistency Loss
```python
temporal_loss = F.mse_loss(
    reconstructed[:, :, 1:] - reconstructed[:, :, :-1],
    target[:, :, 1:] - target[:, :, :-1]
)
```

### Optional: GAN Loss
```python
disc_loss = discriminator_loss(reconstructed, target)
```

## 6. Dataset Requirements

### Training Data
- **Format**: Video files (MP4, AVI, etc.) or image sequences
- **Resolution**: 256x256 to 1080p
- **Length**: 9-49 frames (adjust based on temporal compression)
- **Size**: 10K-100K videos recommended for fine-tuning

### Data Preprocessing
- Normalize to [-1, 1]
- Temporal sampling with configurable frame intervals
- Random cropping and augmentation

## 7. Evaluation Metrics

### Quantitative
- **PSNR** (Peak Signal-to-Noise Ratio): >30 dB target
- **SSIM** (Structural Similarity): >0.90 target
- **LPIPS** (Learned Perceptual Image Patch Similarity): <0.15 target
- **Temporal Consistency**: Frame-to-frame difference variance

### Qualitative
- Visual inspection of reconstructions
- Motion smoothness
- Detail preservation
- Artifact detection

## 8. Expected Outcomes

### Advantages of Integration
1. **Better Temporal Consistency**: Wan VAE designed for unlimited-length video
2. **Memory Efficiency**: Tiled encoding/decoding for large videos
3. **Higher Quality**: Advanced architecture with superior compression
4. **1080p Support**: Native high-resolution capability

### Potential Challenges
1. **Latent Space Mismatch**: Requires adapter or retraining
2. **Training Time**: Additional training needed for integration
3. **Compatibility**: May require diffusion model adjustments

## 9. Timeline Estimate

### Option A (Hybrid - Recommended):
- Week 1: Implementation + Configuration
- Week 2-3: Training projection layer + fine-tuning
- Week 4: Testing and validation
- **Total**: 3-4 weeks

### Option B (Full Integration):
- Week 1-2: Implementation
- Week 3-8: Retrain diffusion model with 16-channel latents
- Week 9-10: Testing and optimization
- **Total**: 8-10 weeks

### Option C (Decoder-Only):
- Week 1: Implementation
- Week 2: Training upsampling + decoder fine-tuning
- Week 3: Testing
- **Total**: 2-3 weeks

## 10. Recommended Next Steps

1. ✅ **Implement AutoencoderKLWan wrapper** (Day 1-2)
2. ✅ **Create configuration files** (Day 2)
3. ✅ **Write training script for Hybrid approach** (Day 3-4)
4. ⏳ **Prepare dataset** (Day 5-7)
5. ⏳ **Run initial training experiments** (Week 2-3)
6. ⏳ **Evaluate and iterate** (Week 3-4)

## 11. Code Components to Create

### Core Implementation
1. `easyanimate/models/autoencoder_wan.py` - Wan VAE wrapper
2. `easyanimate/vae/ldm/models/wan_vae_hybrid.py` - Hybrid model with projection
3. `easyanimate/vae/configs/autoencoder/autoencoder_kl_wan_hybrid.yaml` - Config
4. `scripts/train_vae_wan.py` - Training script
5. `scripts/train_vae_wan.sh` - Shell script with hyperparameters

### Utilities
6. `easyanimate/utils/wan_vae_utils.py` - Helper functions
7. `scripts/test_wan_vae_reconstruction.py` - Evaluation script

## Conclusion

The **Hybrid Approach (Option A)** is recommended for initial integration as it:
- Provides fastest time-to-results
- Leverages existing pretrained models
- Allows iterative improvement
- Maintains backward compatibility

After validating the hybrid approach, you can optionally pursue full integration (Option B) for maximum quality if results warrant the additional investment.
