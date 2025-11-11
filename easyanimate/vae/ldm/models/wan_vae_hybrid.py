"""
PyTorch Lightning module for training Hybrid Wan VAE.

This module combines EasyAnimate's encoder with Wan's decoder via a learnable
projection layer, enabling gradual transition to Wan's superior decoder.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..util import instantiate_from_config


class DiagonalGaussianDistribution:
    def __init__(
        self,
        mean: torch.Tensor,
        logvar: torch.Tensor,
        deterministic: bool = False,
    ):
        self.mean = mean
        self.logvar = torch.clamp(logvar, -30.0, 20.0)
        self.deterministic = deterministic

        if deterministic:
            self.var = self.std = torch.zeros_like(self.mean)
        else:
            self.std = torch.exp(0.5 * self.logvar)
            self.var = torch.exp(self.logvar)

    def sample(self, generator=None) -> torch.FloatTensor:
        x = torch.randn(
            self.mean.shape,
            generator=generator,
            device=self.mean.device,
            dtype=self.mean.dtype,
        )
        return self.mean + self.std * x

    def mode(self):
        return self.mean

    def kl(self, other: Optional["DiagonalGaussianDistribution"] = None) -> torch.Tensor:
        dims = list(range(1, self.mean.ndim))

        if self.deterministic:
            return torch.Tensor([0.0])
        else:
            if other is None:
                return 0.5 * torch.sum(
                    torch.pow(self.mean, 2) + self.var - 1.0 - self.logvar,
                    dim=dims,
                )
            else:
                return 0.5 * torch.sum(
                    torch.pow(self.mean - other.mean, 2) / other.var
                    + self.var / other.var
                    - 1.0
                    - self.logvar
                    + other.logvar,
                    dim=dims,
                )

    def nll(self, sample: torch.Tensor) -> torch.Tensor:
        dims = list(range(1, self.mean.ndim))

        if self.deterministic:
            return torch.Tensor([0.0])

        logtwopi = np.log(2.0 * np.pi)
        return 0.5 * torch.sum(
            logtwopi + self.logvar + torch.pow(sample - self.mean, 2) / self.var,
            dim=dims,
        )


@dataclass
class EncoderOutput:
    latent_dist: DiagonalGaussianDistribution


@dataclass
class DecoderOutput:
    sample: torch.Tensor


def str_eval(item):
    if type(item) == str:
        return eval(item)
    else:
        return item


class HybridWanVAE_Lightning(pl.LightningModule):
    """
    Lightning module for training Hybrid Wan VAE.

    Architecture:
    - EasyAnimate Encoder (pretrained, frozen) -> 4-channel latents
    - Projection Layer (trainable) -> 16-channel latents
    - Wan Decoder (pretrained, optionally fine-tuned) -> RGB video

    Args:
        easyanimate_vae_config: Config for loading pretrained EasyAnimate VAE
        easyanimate_ckpt_path: Path to pretrained EasyAnimate VAE checkpoint
        wan_vae_model_id: HuggingFace model ID for Wan VAE (default: "Wan-AI/Wan2.1-T2V-14B")
        wan_vae_subfolder: Subfolder for Wan VAE (default: "vae")
        projection_type: Type of projection ("conv3d" or "linear")
        trainable_components: What to train ("projection", "decoder", "both")
        learning_rate: Learning rate for optimizer
        image_key: Key for image data in batch
        monitor: Metric to monitor for checkpointing
        lossconfig: Loss function configuration
        kl_weight: Weight for KL divergence loss
        use_gan_loss: Whether to use GAN discriminator loss
    """

    def __init__(
        self,
        easyanimate_vae_config: dict,
        easyanimate_ckpt_path: str,
        wan_vae_model_id: str = "Wan-AI/Wan2.1-T2V-14B",
        wan_vae_subfolder: str = "vae",
        projection_type: str = "conv3d",
        trainable_components: str = "projection",
        learning_rate: float = 1e-4,
        image_key: str = "image",
        monitor: str = "val/rec_loss",
        lossconfig: Optional[dict] = None,
        kl_weight: float = 1e-6,
        use_gan_loss: bool = True,
        mini_batch_encoder: int = 9,
        mini_batch_decoder: int = 3,
    ):
        super().__init__()
        self.image_key = image_key
        self.learning_rate = learning_rate
        self.kl_weight = kl_weight
        self.use_gan_loss = use_gan_loss
        self.trainable_components = trainable_components
        self.mini_batch_encoder = mini_batch_encoder
        self.mini_batch_decoder = mini_batch_decoder

        # Load pretrained EasyAnimate VAE
        print(f"Loading EasyAnimate VAE from {easyanimate_ckpt_path}")
        from .omnigen_casual3dcnn import AutoencoderKLMagvit_fromOmnigen

        self.easyanimate_vae = AutoencoderKLMagvit_fromOmnigen(**easyanimate_vae_config)
        if easyanimate_ckpt_path:
            self.easyanimate_vae.init_from_ckpt(easyanimate_ckpt_path)

        # Freeze EasyAnimate VAE
        self.easyanimate_vae.requires_grad_(False)
        self.easyanimate_vae.eval()

        # Extract encoder and quant_conv
        self.encoder = self.easyanimate_vae.encoder
        self.quant_conv = self.easyanimate_vae.quant_conv

        # Load Wan VAE decoder
        print(f"Loading Wan VAE from {wan_vae_model_id}/{wan_vae_subfolder}")
        try:
            from diffusers import AutoencoderKLWan
        except ImportError:
            raise ImportError(
                "AutoencoderKLWan not found. Please upgrade diffusers: "
                "pip install -U diffusers"
            )

        self.wan_vae = AutoencoderKLWan.from_pretrained(
            wan_vae_model_id,
            subfolder=wan_vae_subfolder,
            torch_dtype=torch.float32,
        )

        # Create projection layer (4 channels -> 16 channels)
        if projection_type == "conv3d":
            self.projection = nn.Sequential(
                nn.Conv3d(4, 16, kernel_size=1, stride=1, padding=0, bias=True),
                nn.GroupNorm(num_groups=4, num_channels=16),
            )
            # Initialize with identity-like mapping
            with torch.no_grad():
                nn.init.zeros_(self.projection[0].weight)
                for i in range(4):
                    self.projection[0].weight[i, i, 0, 0, 0] = 1.0
                nn.init.zeros_(self.projection[0].bias)
        elif projection_type == "linear":
            self.projection = nn.Linear(4, 16, bias=True)
            with torch.no_grad():
                nn.init.zeros_(self.projection.weight)
                for i in range(4):
                    self.projection.weight[i, i] = 1.0
                nn.init.zeros_(self.projection.bias)
        else:
            raise ValueError(f"Unknown projection_type: {projection_type}")

        self.projection_type = projection_type

        # Configure trainable components
        self._set_trainable_components(trainable_components)

        # Loss function
        if lossconfig is None and use_gan_loss:
            # Default loss with discriminator
            from ..modules.losses import LPIPSWithDiscriminator
            self.loss = LPIPSWithDiscriminator(
                disc_start=50001,
                kl_weight=kl_weight,
                disc_weight=0.5,
                l2_loss_weight=0.1,
                l1_loss_weight=1.0,
                perceptual_weight=1.0,
            )
        elif lossconfig is not None:
            self.loss = instantiate_from_config(lossconfig)
        else:
            # Simple reconstruction loss without discriminator
            self.loss = None
            self.use_gan_loss = False

        self.automatic_optimization = use_gan_loss

    def _set_trainable_components(self, trainable_components: str):
        """Configure which components are trainable."""
        # Freeze everything first
        self.wan_vae.requires_grad_(False)
        self.projection.requires_grad_(False)

        # Enable training for specified components
        if trainable_components == "projection":
            self.projection.requires_grad_(True)
        elif trainable_components == "decoder":
            if hasattr(self.wan_vae, 'decoder'):
                self.wan_vae.decoder.requires_grad_(True)
        elif trainable_components == "both":
            self.projection.requires_grad_(True)
            if hasattr(self.wan_vae, 'decoder'):
                self.wan_vae.decoder.requires_grad_(True)
        else:
            raise ValueError(
                f"Unknown trainable_components: {trainable_components}. "
                "Choose from: 'projection', 'decoder', 'both'"
            )

        # Print trainable parameters
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,} ({100*trainable_params/total_params:.2f}%)")

    def encode(self, x: torch.Tensor) -> DiagonalGaussianDistribution:
        """Encode using EasyAnimate encoder."""
        with torch.no_grad():
            h = self.encoder(x)
            if self.quant_conv is not None:
                moments = self.quant_conv(h)
            else:
                moments = h
            mean, logvar = moments.chunk(2, dim=1)
            posterior = DiagonalGaussianDistribution(mean, logvar)
        return posterior

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode using projection + Wan decoder."""
        # Project from 4 to 16 channels
        if self.projection_type == "conv3d":
            z_projected = self.projection(z)
        else:  # Linear
            # (B, 4, T, H, W) -> (B, T, H, W, 4)
            z = z.permute(0, 2, 3, 4, 1)
            z_projected = self.projection(z)
            # (B, T, H, W, 16) -> (B, 16, T, H, W)
            z_projected = z_projected.permute(0, 4, 1, 2, 3)

        # Decode using Wan VAE decoder
        decoded = self.wan_vae.decode(z_projected).sample
        return decoded

    def forward(self, input, sample_posterior=True):
        """Forward pass through hybrid VAE."""
        if input.ndim == 4:
            input = input.unsqueeze(2)  # Add temporal dimension for images

        posterior = self.encode(input)

        if sample_posterior:
            z = posterior.sample()
        else:
            z = posterior.mode()

        dec = self.decode(z)
        return dec, posterior

    def get_input(self, batch, k):
        """Extract input from batch."""
        x = batch[k]
        if x.ndim == 5:
            x = x.permute(0, 4, 1, 2, 3).to(memory_format=torch.contiguous_format).float()
            return x
        if len(x.shape) == 3:
            x = x[..., None]
        x = x.permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format).float()
        return x

    def training_step(self, batch, batch_idx, optimizer_idx=None):
        """Training step."""
        inputs = self.get_input(batch, self.image_key)
        reconstructions, posterior = self(inputs)

        if self.use_gan_loss:
            # Two-optimizer setup (autoencoder + discriminator)
            if optimizer_idx == 0:
                # Autoencoder loss
                aeloss, log_dict_ae = self.loss(
                    inputs, reconstructions, posterior, optimizer_idx,
                    self.global_step, last_layer=self.get_last_layer(),
                    split="train"
                )
                self.log("aeloss", aeloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
                self.log_dict(log_dict_ae, prog_bar=False, logger=True, on_step=True, on_epoch=False)
                return aeloss

            if optimizer_idx == 1:
                # Discriminator loss
                discloss, log_dict_disc = self.loss(
                    inputs, reconstructions, posterior, optimizer_idx,
                    self.global_step, last_layer=self.get_last_layer(),
                    split="train"
                )
                self.log("discloss", discloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
                self.log_dict(log_dict_disc, prog_bar=False, logger=True, on_step=True, on_epoch=False)
                return discloss
        else:
            # Simple reconstruction loss
            rec_loss = F.mse_loss(reconstructions, inputs)
            l1_loss = F.l1_loss(reconstructions, inputs)
            kl_loss = posterior.kl().mean()

            loss = rec_loss + 0.1 * l1_loss + self.kl_weight * kl_loss

            self.log("train/rec_loss", rec_loss, prog_bar=True, logger=True)
            self.log("train/l1_loss", l1_loss, prog_bar=False, logger=True)
            self.log("train/kl_loss", kl_loss, prog_bar=False, logger=True)
            self.log("train/total_loss", loss, prog_bar=True, logger=True)

            return loss

    def validation_step(self, batch, batch_idx):
        """Validation step."""
        with torch.no_grad():
            inputs = self.get_input(batch, self.image_key)
            reconstructions, posterior = self(inputs)

            if self.use_gan_loss:
                aeloss, log_dict_ae = self.loss(
                    inputs, reconstructions, posterior, 0,
                    self.global_step, last_layer=self.get_last_layer(),
                    split="val"
                )
                discloss, log_dict_disc = self.loss(
                    inputs, reconstructions, posterior, 1,
                    self.global_step, last_layer=self.get_last_layer(),
                    split="val"
                )
                self.log("val/rec_loss", log_dict_ae["val/rec_loss"])
                self.log_dict(log_dict_ae)
                self.log_dict(log_dict_disc)
            else:
                rec_loss = F.mse_loss(reconstructions, inputs)
                l1_loss = F.l1_loss(reconstructions, inputs)
                kl_loss = posterior.kl().mean()

                self.log("val/rec_loss", rec_loss, prog_bar=True, logger=True)
                self.log("val/l1_loss", l1_loss, prog_bar=False, logger=True)
                self.log("val/kl_loss", kl_loss, prog_bar=False, logger=True)

        return self.log_dict

    def configure_optimizers(self):
        """Configure optimizers."""
        lr = self.learning_rate

        # Get trainable parameters
        trainable_params = [p for p in self.parameters() if p.requires_grad]

        opt_ae = torch.optim.AdamW(
            trainable_params,
            lr=lr,
            betas=(0.9, 0.999),
            weight_decay=1e-4
        )

        if self.use_gan_loss and hasattr(self.loss, 'discriminator'):
            # Add discriminator optimizer
            disc_params = []
            if hasattr(self.loss, 'discriminator'):
                disc_params += list(self.loss.discriminator.parameters())
            if hasattr(self.loss, 'discriminator3d'):
                disc_params += list(self.loss.discriminator3d.parameters())

            opt_disc = torch.optim.AdamW(
                disc_params,
                lr=lr,
                betas=(0.9, 0.999),
                weight_decay=1e-4
            )
            return [opt_ae, opt_disc], []
        else:
            return opt_ae

    def get_last_layer(self):
        """Get last layer weight for GAN loss."""
        # Return Wan decoder's last layer
        if hasattr(self.wan_vae, 'decoder') and hasattr(self.wan_vae.decoder, 'conv_out'):
            return self.wan_vae.decoder.conv_out.weight
        # Fallback to projection layer
        if isinstance(self.projection, nn.Sequential):
            return self.projection[0].weight
        return self.projection.weight

    @torch.no_grad()
    def log_images(self, batch, only_inputs=False, **kwargs):
        """Log images for visualization."""
        log = dict()
        x = self.get_input(batch, self.image_key)
        x = x.to(self.device)

        if not only_inputs:
            xrec, posterior = self(x)
            log["reconstructions"] = xrec
            log["samples"] = self.decode(torch.randn_like(posterior.sample()))

        log["inputs"] = x
        return log
