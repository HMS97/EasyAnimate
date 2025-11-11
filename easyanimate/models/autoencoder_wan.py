# Copyright 2024 EasyAnimate Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Wrapper for Wan2.1 VAE (AutoencoderKLWan) to integrate with EasyAnimate.

This module provides compatibility between Wan2.1's VAE architecture and
EasyAnimate's training/inference pipeline.
"""

from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models.autoencoders.vae import DecoderOutput, DiagonalGaussianDistribution
from diffusers.models.modeling_outputs import AutoencoderKLOutput
from diffusers.models.modeling_utils import ModelMixin
from diffusers.utils import logging

logger = logging.get_logger(__name__)


class AutoencoderKLWan(ModelMixin, ConfigMixin):
    """
    Wrapper for Wan2.1's AutoencoderKLWan to work with EasyAnimate pipeline.

    This wrapper loads the Wan VAE from HuggingFace and provides an interface
    compatible with EasyAnimate's existing VAE usage patterns.

    Key differences from EasyAnimate's AutoencoderKLMagvit:
    - 16-channel latents (vs 4-channel)
    - Separate temporal (4x) and spatial (8x) compression
    - Per-channel normalization with mean/std
    - Support for unlimited-length video encoding

    Args:
        pretrained_model_name_or_path: Path or HF model ID for Wan VAE
        subfolder: Subfolder within the model repository (default: "vae")
        scaling_factor: Scaling factor for latents (default: 1.0, Wan uses normalization instead)
        use_tiling: Enable tiled encoding/decoding for memory efficiency
        mini_batch_encoder: Number of frames to encode at once
        mini_batch_decoder: Number of frames to decode at once
    """

    _supports_gradient_checkpointing = True

    @register_to_config
    def __init__(
        self,
        pretrained_model_name_or_path: str = "Wan-AI/Wan2.1-T2V-14B",
        subfolder: str = "vae",
        scaling_factor: float = 1.0,
        use_tiling: bool = False,
        tile_sample_min_size: int = 256,
        tile_overlap_factor: float = 0.25,
        mini_batch_encoder: int = 9,
        mini_batch_decoder: int = 3,
        enable_slicing: bool = False,
        torch_dtype: torch.dtype = torch.float32,
        cache_dir: Optional[str] = None,
    ):
        super().__init__()

        # Import AutoencoderKLWan from diffusers
        try:
            from diffusers import AutoencoderKLWan as DiffusersWanVAE
        except ImportError:
            raise ImportError(
                "AutoencoderKLWan not found in diffusers. "
                "Please upgrade diffusers: pip install -U diffusers"
            )

        # Load pretrained Wan VAE
        logger.info(f"Loading Wan VAE from {pretrained_model_name_or_path}/{subfolder}")
        self.vae = DiffusersWanVAE.from_pretrained(
            pretrained_model_name_or_path,
            subfolder=subfolder,
            torch_dtype=torch_dtype,
            cache_dir=cache_dir,
        )

        # Configure tiling and slicing for memory efficiency
        if use_tiling:
            self.vae.enable_tiling()
            logger.info(f"Enabled tiling with min_size={tile_sample_min_size}")

        if enable_slicing:
            self.vae.enable_slicing()
            logger.info("Enabled sliced VAE decoding")

        # Store Wan VAE properties
        self.latent_channels = 16  # Wan uses 16 latent channels
        self.spatial_compression_factor = 8  # Wan's spatial downsampling
        self.temporal_compression_factor = 4  # Wan's temporal downsampling

        # For compatibility with EasyAnimate (though Wan uses per-channel normalization)
        self.scaling_factor = scaling_factor

        # Mini-batch processing settings
        self.mini_batch_encoder = mini_batch_encoder
        self.mini_batch_decoder = mini_batch_decoder

    def enable_tiling(self, use_tiling: bool = True):
        """Enable or disable tiled VAE encoding/decoding."""
        if use_tiling:
            self.vae.enable_tiling()
        else:
            self.vae.disable_tiling()

    def enable_slicing(self):
        """Enable sliced VAE decoding for memory efficiency."""
        self.vae.enable_slicing()

    def disable_slicing(self):
        """Disable sliced VAE decoding."""
        self.vae.disable_slicing()

    def enable_gradient_checkpointing(self):
        """Enable gradient checkpointing for memory-efficient training."""
        if hasattr(self.vae, 'enable_gradient_checkpointing'):
            self.vae.enable_gradient_checkpointing()

    def _encode_frames(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode video frames in mini-batches to manage memory.

        Args:
            x: Input tensor of shape (B, C, T, H, W)

        Returns:
            Encoded latents of shape (B, 16, T//4, H//8, W//8)
        """
        batch_size, channels, num_frames, height, width = x.shape

        if num_frames <= self.mini_batch_encoder:
            # Encode all frames at once
            latents = self.vae.encode(x).latent_dist
            return latents

        # Encode in mini-batches
        latent_list = []
        for i in range(0, num_frames, self.mini_batch_encoder):
            end_idx = min(i + self.mini_batch_encoder, num_frames)
            frame_batch = x[:, :, i:end_idx]
            latent_batch = self.vae.encode(frame_batch).latent_dist
            latent_list.append(latent_batch)

        # Concatenate along temporal dimension
        # Note: Need to handle DiagonalGaussianDistribution
        if isinstance(latent_list[0], DiagonalGaussianDistribution):
            # Concatenate parameters
            mean_list = [lat.mean for lat in latent_list]
            logvar_list = [lat.logvar for lat in latent_list]

            combined_mean = torch.cat(mean_list, dim=2)
            combined_logvar = torch.cat(logvar_list, dim=2)

            # Create combined distribution
            from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
            combined_dist = DiagonalGaussianDistribution(
                torch.cat([combined_mean, combined_logvar], dim=1)
            )
            return combined_dist
        else:
            return torch.cat(latent_list, dim=2)

    def _decode_frames(self, z: torch.Tensor) -> torch.Tensor:
        """
        Decode latent frames in mini-batches to manage memory.

        Args:
            z: Latent tensor of shape (B, 16, T//4, H//8, W//8)

        Returns:
            Decoded frames of shape (B, C, T, H, W)
        """
        batch_size, channels, num_latent_frames, latent_h, latent_w = z.shape

        if num_latent_frames <= self.mini_batch_decoder:
            # Decode all frames at once
            return self.vae.decode(z).sample

        # Decode in mini-batches
        frame_list = []
        for i in range(0, num_latent_frames, self.mini_batch_decoder):
            end_idx = min(i + self.mini_batch_decoder, num_latent_frames)
            latent_batch = z[:, :, i:end_idx]
            frame_batch = self.vae.decode(latent_batch).sample
            frame_list.append(frame_batch)

        # Concatenate along temporal dimension
        return torch.cat(frame_list, dim=2)

    def encode(
        self,
        x: torch.Tensor,
        return_dict: bool = True
    ) -> Union[AutoencoderKLOutput, Tuple]:
        """
        Encode input video frames to latent representation.

        Args:
            x: Input video tensor of shape (B, C, T, H, W) where:
               - B is batch size
               - C is channels (3 for RGB)
               - T is number of frames
               - H, W are height and width
            return_dict: Whether to return AutoencoderKLOutput or tuple

        Returns:
            AutoencoderKLOutput with latent_dist containing:
            - Latents of shape (B, 16, T//4, H//8, W//8)
        """
        # Ensure input is in the right format
        if x.dim() == 4:
            # Image input (B, C, H, W) -> add temporal dimension
            x = x.unsqueeze(2)

        # Encode with mini-batching
        posterior = self._encode_frames(x)

        if not return_dict:
            return (posterior,)

        return AutoencoderKLOutput(latent_dist=posterior)

    def decode(
        self,
        z: torch.Tensor,
        return_dict: bool = True
    ) -> Union[DecoderOutput, torch.Tensor]:
        """
        Decode latent representation to video frames.

        Args:
            z: Latent tensor of shape (B, 16, T//4, H//8, W//8)
            return_dict: Whether to return DecoderOutput or tensor

        Returns:
            DecoderOutput with sample containing:
            - Reconstructed video of shape (B, C, T, H, W)
        """
        # Ensure latent is in the right format
        if z.dim() == 4:
            # Image latent (B, C, H, W) -> add temporal dimension
            z = z.unsqueeze(2)

        # Decode with mini-batching
        decoded = self._decode_frames(z)

        if not return_dict:
            return (decoded,)

        return DecoderOutput(sample=decoded)

    def forward(
        self,
        sample: torch.Tensor,
        sample_posterior: bool = False,
        return_dict: bool = True,
        generator: Optional[torch.Generator] = None,
    ) -> Union[DecoderOutput, torch.Tensor]:
        """
        Forward pass through the VAE (encode then decode).

        Args:
            sample: Input video tensor (B, C, T, H, W)
            sample_posterior: Whether to sample from the posterior distribution
            return_dict: Whether to return DecoderOutput or tensor
            generator: Random generator for sampling

        Returns:
            Reconstructed video
        """
        # Encode
        posterior = self.encode(sample, return_dict=False)[0]

        # Sample or use mean
        if sample_posterior:
            z = posterior.sample(generator=generator)
        else:
            z = posterior.mode()

        # Decode
        dec = self.decode(z, return_dict=return_dict)

        if not return_dict:
            return (dec,)

        return dec

    @property
    def dtype(self) -> torch.dtype:
        """Return the dtype of the VAE."""
        return self.vae.dtype

    @property
    def device(self) -> torch.device:
        """Return the device of the VAE."""
        return self.vae.device

    def to(self, *args, **kwargs):
        """Move VAE to device/dtype."""
        self.vae = self.vae.to(*args, **kwargs)
        return super().to(*args, **kwargs)


class HybridWanVAE(nn.Module):
    """
    Hybrid VAE combining EasyAnimate encoder with Wan decoder.

    This architecture uses:
    - EasyAnimate's encoder (outputs 4-channel latents)
    - Learnable projection layer (4 -> 16 channels)
    - Wan's decoder (takes 16-channel latents)

    This allows leveraging both architectures while maintaining compatibility
    with existing EasyAnimate latents during transition.

    Args:
        easyanimate_encoder: Pretrained EasyAnimate encoder
        wan_decoder: Pretrained Wan VAE (we'll use only the decoder)
        projection_type: Type of projection layer ("conv3d" or "linear")
        trainable_components: Which components to train ("projection", "decoder", "both", "all")
    """

    def __init__(
        self,
        easyanimate_encoder: nn.Module,
        wan_vae: AutoencoderKLWan,
        projection_type: str = "conv3d",
        trainable_components: str = "projection",
        init_projection_identity: bool = True,
    ):
        super().__init__()

        self.easyanimate_encoder = easyanimate_encoder
        self.wan_vae = wan_vae

        # Create projection layer (4 channels -> 16 channels)
        if projection_type == "conv3d":
            self.projection = nn.Conv3d(
                in_channels=4,
                out_channels=16,
                kernel_size=1,
                stride=1,
                padding=0,
                bias=True
            )

            # Initialize with identity-like mapping if requested
            if init_projection_identity:
                with torch.no_grad():
                    # Initialize first 4 channels to identity, rest to zero
                    nn.init.zeros_(self.projection.weight)
                    for i in range(4):
                        self.projection.weight[i, i, 0, 0, 0] = 1.0
                    nn.init.zeros_(self.projection.bias)
        elif projection_type == "linear":
            # Per-pixel linear projection
            self.projection = nn.Linear(4, 16, bias=True)
            if init_projection_identity:
                with torch.no_grad():
                    nn.init.zeros_(self.projection.weight)
                    for i in range(4):
                        self.projection.weight[i, i] = 1.0
                    nn.init.zeros_(self.projection.bias)
        else:
            raise ValueError(f"Unknown projection_type: {projection_type}")

        # Configure trainable components
        self._set_trainable_components(trainable_components)

    def _set_trainable_components(self, trainable_components: str):
        """Set which components are trainable."""
        # Freeze everything first
        self.easyanimate_encoder.requires_grad_(False)
        self.wan_vae.requires_grad_(False)
        self.projection.requires_grad_(False)

        # Enable training for specified components
        if trainable_components == "projection":
            self.projection.requires_grad_(True)
        elif trainable_components == "decoder":
            self.wan_vae.vae.decoder.requires_grad_(True)
        elif trainable_components == "both":
            self.projection.requires_grad_(True)
            self.wan_vae.vae.decoder.requires_grad_(True)
        elif trainable_components == "all":
            self.easyanimate_encoder.requires_grad_(True)
            self.projection.requires_grad_(True)
            self.wan_vae.requires_grad_(True)
        else:
            raise ValueError(
                f"Unknown trainable_components: {trainable_components}. "
                "Choose from: 'projection', 'decoder', 'both', 'all'"
            )

    def encode(self, x: torch.Tensor) -> DiagonalGaussianDistribution:
        """Encode using EasyAnimate encoder."""
        return self.easyanimate_encoder.encode(x).latent_dist

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode using projection + Wan decoder."""
        # Project from 4 to 16 channels
        if isinstance(self.projection, nn.Conv3d):
            z_projected = self.projection(z)
        else:  # Linear
            # (B, 4, T, H, W) -> (B, T, H, W, 4)
            z = z.permute(0, 2, 3, 4, 1)
            z_projected = self.projection(z)
            # (B, T, H, W, 16) -> (B, 16, T, H, W)
            z_projected = z_projected.permute(0, 4, 1, 2, 3)

        # Decode using Wan VAE
        decoded = self.wan_vae.decode(z_projected, return_dict=False)[0]
        return decoded

    def forward(
        self,
        x: torch.Tensor,
        sample_posterior: bool = False,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Forward pass: encode -> project -> decode."""
        # Encode with EasyAnimate
        posterior = self.encode(x)

        # Sample or use mode
        if sample_posterior:
            z = posterior.sample(generator=generator)
        else:
            z = posterior.mode()

        # Decode with projection + Wan
        reconstructed = self.decode(z)

        return reconstructed
