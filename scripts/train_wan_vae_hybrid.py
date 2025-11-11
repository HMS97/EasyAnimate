#!/usr/bin/env python
"""
Training script for Hybrid Wan VAE.

This script provides a streamlined interface for training the hybrid VAE
combining EasyAnimate's encoder with Wan's decoder.

Example usage:
    # Simple training (projection layer only)
    python scripts/train_wan_vae_hybrid.py \\
        --data_root /path/to/videos \\
        --data_json pretrain.json \\
        --easyanimate_vae models/EasyAnimateV5/vae/diffusion_pytorch_model.safetensors \\
        --output_dir outputs/wan_hybrid \\
        --batch_size 2 \\
        --gpus 0,1

    # Advanced training (projection + decoder fine-tuning)
    python scripts/train_wan_vae_hybrid.py \\
        --data_root /path/to/videos \\
        --data_json pretrain.json \\
        --easyanimate_vae models/EasyAnimateV5/vae/diffusion_pytorch_model.safetensors \\
        --trainable_components both \\
        --use_gan_loss \\
        --batch_size 1 \\
        --gpus 0,1,2,3
"""

import argparse
import os
import sys
from pathlib import Path

import pytorch_lightning as pl
import torch
from omegaconf import OmegaConf
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from easyanimate.vae.ldm.data.dataset_image_video import (
    CustomSRTrain,
    CustomSRValidation,
)
from easyanimate.vae.ldm.models.wan_vae_hybrid import HybridWanVAE_Lightning
from torch.utils.data import DataLoader


def get_parser():
    parser = argparse.ArgumentParser(description="Train Hybrid Wan VAE")

    # Data arguments
    parser.add_argument("--data_root", type=str, required=True,
                        help="Root directory containing video data")
    parser.add_argument("--data_json", type=str, required=True,
                        help="JSON file listing training data")
    parser.add_argument("--val_data_json", type=str, default=None,
                        help="JSON file for validation data (uses train data if not specified)")

    # Model arguments
    parser.add_argument("--easyanimate_vae", type=str, required=True,
                        help="Path to pretrained EasyAnimate VAE checkpoint")
    parser.add_argument("--wan_model_id", type=str, default="Wan-AI/Wan2.1-T2V-14B",
                        help="HuggingFace model ID for Wan VAE")
    parser.add_argument("--projection_type", type=str, default="conv3d",
                        choices=["conv3d", "linear"],
                        help="Type of projection layer")
    parser.add_argument("--trainable_components", type=str, default="projection",
                        choices=["projection", "decoder", "both"],
                        help="Which components to train")

    # Training arguments
    parser.add_argument("--batch_size", type=int, default=2,
                        help="Batch size per GPU")
    parser.add_argument("--accumulate_grad_batches", type=int, default=2,
                        help="Gradient accumulation steps")
    parser.add_argument("--learning_rate", type=float, default=2e-4,
                        help="Learning rate")
    parser.add_argument("--max_epochs", type=int, default=50,
                        help="Maximum number of epochs")
    parser.add_argument("--num_workers", type=int, default=4,
                        help="Number of data loading workers")
    parser.add_argument("--use_gan_loss", action="store_true",
                        help="Use GAN discriminator loss")
    parser.add_argument("--kl_weight", type=float, default=1e-6,
                        help="Weight for KL divergence loss")

    # Video processing arguments
    parser.add_argument("--video_size", type=int, default=256,
                        help="Video resolution (height and width)")
    parser.add_argument("--video_len", type=int, default=9,
                        help="Number of frames per video")
    parser.add_argument("--mini_batch_encoder", type=int, default=9,
                        help="Frames to encode at once")
    parser.add_argument("--mini_batch_decoder", type=int, default=3,
                        help="Frames to decode at once")

    # Hardware arguments
    parser.add_argument("--gpus", type=str, default="0",
                        help="GPU IDs to use (comma-separated)")
    parser.add_argument("--precision", type=int, default=16,
                        choices=[16, 32],
                        help="Training precision (16 for mixed precision)")
    parser.add_argument("--strategy", type=str, default="ddp",
                        help="Training strategy (ddp, deepspeed, etc.)")

    # Output arguments
    parser.add_argument("--output_dir", type=str, default="outputs/wan_hybrid",
                        help="Output directory for checkpoints and logs")
    parser.add_argument("--name", type=str, default="wan_hybrid",
                        help="Experiment name")
    parser.add_argument("--log_every_n_steps", type=int, default=50,
                        help="Log every N steps")
    parser.add_argument("--val_check_interval", type=float, default=0.5,
                        help="Validation check interval (fraction of epoch)")

    # Misc arguments
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--resume_from_checkpoint", type=str, default=None,
                        help="Path to checkpoint to resume from")

    return parser


def create_easyanimate_vae_config():
    """Create configuration for EasyAnimate VAE encoder."""
    return {
        "in_channels": 3,
        "out_channels": 3,
        "ch": 128,
        "ch_mult": [1, 2, 4, 4],
        "block_out_channels": [128, 256, 512, 512],
        "down_block_types": ("SpatialDownBlock3D", "SpatialTemporalDownBlock3D",
                             "SpatialTemporalDownBlock3D", "SpatialTemporalDownBlock3D"),
        "up_block_types": ("SpatialUpBlock3D", "SpatialTemporalUpBlock3D",
                           "SpatialTemporalUpBlock3D", "SpatialTemporalUpBlock3D"),
        "mid_block_type": "MidBlock3D",
        "mid_block_use_attention": True,
        "mid_block_attention_type": "3d",
        "mid_block_num_attention_heads": 1,
        "layers_per_block": 2,
        "act_fn": "silu",
        "num_attention_heads": 1,
        "latent_channels": 4,
        "norm_num_groups": 32,
        "slice_mag_vae": False,
        "slice_compression_vae": False,
        "cache_compression_vae": False,
        "cache_mag_vae": False,
        "spatial_group_norm": False,
        "mini_batch_encoder": 9,
        "mini_batch_decoder": 3,
    }


def create_loss_config(use_gan_loss: bool, kl_weight: float):
    """Create loss configuration."""
    if not use_gan_loss:
        return None

    return {
        "target": "easyanimate.vae.ldm.modules.losses.LPIPSWithDiscriminator",
        "params": {
            "disc_start": 50001,
            "kl_weight": kl_weight,
            "disc_weight": 0.5,
            "l2_loss_weight": 0.1,
            "l1_loss_weight": 1.0,
            "perceptual_weight": 1.0,
        }
    }


def main():
    parser = get_parser()
    args = parser.parse_args()

    # Set seed
    pl.seed_everything(args.seed)

    # Parse GPU IDs
    gpu_ids = [int(x) for x in args.gpus.split(",")]
    print(f"Using GPUs: {gpu_ids}")

    # Create output directory
    output_dir = Path(args.output_dir) / args.name
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {output_dir}")

    # Save configuration
    config_path = output_dir / "config.yaml"
    OmegaConf.save(OmegaConf.create(vars(args)), config_path)
    print(f"Configuration saved to: {config_path}")

    # Create model
    print("Creating Hybrid Wan VAE model...")
    easyanimate_vae_config = create_easyanimate_vae_config()
    easyanimate_vae_config["mini_batch_encoder"] = args.mini_batch_encoder
    easyanimate_vae_config["mini_batch_decoder"] = args.mini_batch_decoder

    loss_config = create_loss_config(args.use_gan_loss, args.kl_weight)

    model = HybridWanVAE_Lightning(
        easyanimate_vae_config=easyanimate_vae_config,
        easyanimate_ckpt_path=args.easyanimate_vae,
        wan_vae_model_id=args.wan_model_id,
        wan_vae_subfolder="vae",
        projection_type=args.projection_type,
        trainable_components=args.trainable_components,
        learning_rate=args.learning_rate,
        image_key="image",
        monitor="val/rec_loss",
        lossconfig=loss_config,
        kl_weight=args.kl_weight,
        use_gan_loss=args.use_gan_loss,
        mini_batch_encoder=args.mini_batch_encoder,
        mini_batch_decoder=args.mini_batch_decoder,
    )
    print("Model created successfully!")

    # Create datasets
    print("Creating datasets...")
    train_dataset = CustomSRTrain(
        data_json_path=args.data_json,
        data_root=args.data_root,
        size=args.video_size,
        degradation="pil_nearest",
        video_size=args.video_size,
        video_len=args.video_len,
        slice_interval=1,
    )

    val_data_json = args.val_data_json or args.data_json
    val_dataset = CustomSRValidation(
        data_json_path=val_data_json,
        data_root=args.data_root,
        size=args.video_size,
        degradation="pil_nearest",
        video_size=args.video_size,
        video_len=args.video_len,
        slice_interval=1,
    )

    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )

    # Create callbacks
    callbacks = [
        ModelCheckpoint(
            dirpath=output_dir / "checkpoints",
            filename="wan-hybrid-{epoch:02d}-{val_rec_loss:.4f}",
            monitor="val/rec_loss",
            save_top_k=3,
            mode="min",
            save_last=True,
            every_n_epochs=1,
        ),
        LearningRateMonitor(logging_interval="step"),
    ]

    # Create logger
    logger = TensorBoardLogger(
        save_dir=str(output_dir),
        name="logs",
        default_hp_metric=False,
    )

    # Create trainer
    trainer = pl.Trainer(
        max_epochs=args.max_epochs,
        accelerator="gpu",
        devices=gpu_ids,
        strategy=args.strategy if len(gpu_ids) > 1 else "auto",
        precision=args.precision,
        gradient_clip_val=1.0,
        accumulate_grad_batches=args.accumulate_grad_batches,
        log_every_n_steps=args.log_every_n_steps,
        val_check_interval=args.val_check_interval,
        callbacks=callbacks,
        logger=logger,
        benchmark=True,
        enable_model_summary=True,
    )

    # Print training info
    print("\n" + "="*80)
    print("TRAINING CONFIGURATION")
    print("="*80)
    print(f"Experiment name: {args.name}")
    print(f"Trainable components: {args.trainable_components}")
    print(f"Projection type: {args.projection_type}")
    print(f"Use GAN loss: {args.use_gan_loss}")
    print(f"Batch size: {args.batch_size}")
    print(f"Gradient accumulation: {args.accumulate_grad_batches}")
    print(f"Effective batch size: {args.batch_size * args.accumulate_grad_batches * len(gpu_ids)}")
    print(f"Learning rate: {args.learning_rate}")
    print(f"Max epochs: {args.max_epochs}")
    print(f"Video size: {args.video_size}")
    print(f"Video length: {args.video_len} frames")
    print(f"Precision: {args.precision}-bit")
    print("="*80 + "\n")

    # Start training
    print("Starting training...")
    trainer.fit(
        model,
        train_dataloaders=train_loader,
        val_dataloaders=val_loader,
        ckpt_path=args.resume_from_checkpoint,
    )

    print("\n" + "="*80)
    print("TRAINING COMPLETED!")
    print("="*80)
    print(f"Checkpoints saved to: {output_dir / 'checkpoints'}")
    print(f"Logs saved to: {output_dir / 'logs'}")
    print(f"Best checkpoint: {trainer.checkpoint_callback.best_model_path}")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
