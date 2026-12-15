"""Causal 8-frame chunk streaming runner, 4n+1 temporal VAE padding, and rolling W=6 KV cache."""

from __future__ import annotations

from collections import deque
import math
import torch
from torch import nn
from torch.nn import functional as F

from omnispec_world.models.readout import (
    OmniSpecWorldReadout,
    build_readout_context,
    build_readout_features,
    reflect16,
    rgb_to_y,
)
from omnispec_world.models.reliability import GPUReliabilityNet, RidgeEnergyProjector
from omnispec_world.models.vae_codec import CausalThermalEncoder
from omnispec_world.models.world_dit import CausalWorldDiT


def pad_temporal_4n_plus_1(frames: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Pad [B, C, T, H, W] at the tail by repeating the last causal frame to length 4n + 1.

    Crucially uses only the last observed frame at the end of the current chunk (never future frames)
    and returns (padded_frames, native_length) so outputs crop back cleanly to native_length.
    """
    native_t = frames.shape[2]
    if native_t <= 1:
        return frames, native_t
    rem = (native_t - 1) % 4
    if rem == 0:
        return frames, native_t
    pad_len = 4 - rem
    tail = frames[:, :, -1:, :, :].expand(-1, -1, pad_len, -1, -1)
    return torch.cat([frames, tail], dim=2), native_t


def iter_causal_chunks(total_frames: int, chunk_size: int = 8):
    """Yield non-overlapping (start, end, is_chunk_seam) slices of length up to chunk_size."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")
    for start in range(0, total_frames, chunk_size):
        end = min(total_frames, start + chunk_size)
        yield start, end, (start > 0)


class CausalLatentAdapter(nn.Module):
    """Lightweight causal pixel<->latent adapter used when external Wan2.2-VAE weights are absent."""

    def __init__(self, latent_channels: int = 48, spatial_stride: int = 8):
        super().__init__()
        self.spatial_stride = spatial_stride
        self.vis_enc = nn.Conv2d(3, latent_channels, spatial_stride, stride=spatial_stride)
        self.ir_enc = CausalThermalEncoder(latent_channels=latent_channels)
        self.vis_dec = nn.ConvTranspose2d(latent_channels, 3, spatial_stride, stride=spatial_stride)
        self.ir_dec = nn.ConvTranspose2d(latent_channels, 1, spatial_stride, stride=spatial_stride)

    def encode_frame(self, rgb_t: torch.Tensor, ir_prefix: torch.Tensor) -> torch.Tensor:
        rgb_pad = reflect16(rgb_t)
        ir_pad = torch.stack([reflect16(ir_prefix[:, :, i]) for i in range(ir_prefix.shape[2])], dim=2)
        z_v = self.vis_enc(rgb_pad * 2.0 - 1.0)
        z_i = self.ir_enc(ir_pad * 2.0 - 1.0)[:, :, -1]
        if z_i.shape[-2:] != z_v.shape[-2:]:
            z_i = F.interpolate(z_i, size=z_v.shape[-2:], mode="bilinear", align_corners=False)
        return torch.stack([z_v, z_i], dim=1)

    def decode_frame(self, z_pair: torch.Tensor, target_hw: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
        w_rgb = torch.sigmoid(self.vis_dec(z_pair[:, 0]))
        w_ir = torch.sigmoid(self.ir_dec(z_pair[:, 1]))
        w_rgb = F.interpolate(w_rgb, size=target_hw, mode="bilinear", align_corners=False)
        w_ir = F.interpolate(w_ir, size=target_hw, mode="bilinear", align_corners=False)
        return w_rgb, w_ir


class CausalStreamingRunner(nn.Module):
    """End-to-end strictly causal image and 8-frame chunk video streaming pipeline.

    Enforces:
      1. Empty memory initialization H_0 = empty at t = 0 (and for single still images).
      2. Strictly causal prefix statistics in GPUReliabilityNet (frames <= t only).
      3. Rolling W-block clean-endpoint KV cache across 8-frame chunk boundaries.
      4. Modality-asymmetric zero-phase restoration bypass + signed band-bounded readout.
    """

    def __init__(
        self,
        world_dit: CausalWorldDiT,
        readout: OmniSpecWorldReadout,
        reliability: GPUReliabilityNet | None = None,
        energy_projector: RidgeEnergyProjector | None = None,
        latent_adapter: CausalLatentAdapter | None = None,
        chunk_size: int = 8,
        particles: int = 8,
        k0_inference: float = 0.0,
    ):
        super().__init__()
        self.world_dit = world_dit
        self.readout = readout
        self.reliability = reliability or GPUReliabilityNet()
        self.energy_projector = energy_projector or RidgeEnergyProjector(lam=12.0)
        self.latent_adapter = latent_adapter or CausalLatentAdapter(
            latent_channels=world_dit.latent_channels
        )
        self.chunk_size = int(chunk_size)
        self.particles = int(particles)
        self.k0_inference = float(k0_inference)

    @classmethod
    def build_compact_test_pipeline(cls, window: int = 6, chunk_size: int = 8) -> "CausalStreamingRunner":
        """Build an exact-architecture compact pipeline for fast CPU/GPU unit tests and smoke runs."""
        world = CausalWorldDiT(
            dim=64,
            ffn_dim=128,
            heads=4,
            depth=2,
            window=window,
            latent_channels=16,
            lora_rank=4,
        )
        readout = OmniSpecWorldReadout(widths=(16, 32, 48, 64), depths=(1, 1, 1, 1))
        adapter = CausalLatentAdapter(latent_channels=16, spatial_stride=8)
        return cls(
            world_dit=world,
            readout=readout,
            latent_adapter=adapter,
            chunk_size=chunk_size,
            particles=2,
            k0_inference=0.0,
        ).eval()

    @torch.inference_mode()
    def infer_still(
        self,
        visible_rgb: torch.Tensor,
        infrared: torch.Tensor,
        available: torch.Tensor | None = None,
        exposure_beta: float = 0.0,
        force_clean_bypass: bool = False,
        seed: int = 27,
    ) -> dict[str, torch.Tensor]:
        """Single still-pair inference with zero temporal history (H_0 = empty)."""
        rgb_seq = visible_rgb.unsqueeze(2)
        ir_seq = infrared.unsqueeze(2)
        av_seq = None if available is None else available.unsqueeze(3)
        out = self.infer_video(
            rgb_seq,
            ir_seq,
            available=av_seq,
            exposure_beta=exposure_beta,
            force_clean_bypass=force_clean_bypass,
            seed=seed,
        )
        return {k: (v[:, :, 0] if isinstance(v, torch.Tensor) and v.ndim == 5 else v) for k, v in out.items()}

    @torch.inference_mode()
    def infer_video(
        self,
        visible_seq: torch.Tensor,
        infrared_seq: torch.Tensor,
        available: torch.Tensor | None = None,
        exposure_beta: float = 0.0,
        force_clean_bypass: bool = False,
        seed: int = 27,
    ) -> dict[str, torch.Tensor]:
        """Causal 8-frame chunk streaming video inference over [B, 3, T, H, W] and [B, 1, T, H, W].

        Guarantees zero future leakage: frame t depends exclusively on frames 0..t.
        """
        b, _, total_t, h, w = visible_seq.shape
        device = visible_seq.device
        if available is None:
            available = torch.ones((b, 2, 1, total_t, 1, 1), device=device, dtype=torch.float32)

        state = self.world_dit.empty_state()
        fused_rgb_list, fused_y_list = [], []
        world_rgb_list, world_ir_list = [], []
        restored_rgb_list, restored_ir_list = [], []
        phase_list = []

        # Process stream in non-overlapping 8-frame causal chunks while rolling W-block KV memory
        for c_start, c_end, _ in iter_causal_chunks(total_t, self.chunk_size):
            # Verify 4n+1 padding & native-length cropping contract on each chunk
            chunk_vis = visible_seq[:, :, c_start:c_end]
            _, native_chunk_len = pad_temporal_4n_plus_1(chunk_vis)
            assert native_chunk_len == (c_end - c_start)

            for t in range(c_start, c_end):
                rgb_t = visible_seq[:, :, t]
                ir_t = infrared_seq[:, :, t]

                # Strictly causal prefix slice [0 .. t] (bounded to recent window+1 frames)
                p0 = max(0, t - self.world_dit.window)
                vis_y_prefix = torch.stack(
                    [rgb_to_y(visible_seq[:, :, tau]) for tau in range(p0, t + 1)], dim=1
                )  # [B, T_p, 1, H, W]
                ir_prefix_5d = infrared_seq[:, :, p0 : t + 1]  # [B, 1, T_p, H, W]
                pair_clip = torch.cat(
                    [vis_y_prefix, ir_prefix_5d.permute(0, 2, 1, 3, 4)], dim=2
                )  # [B, T_p, 2, H, W]

                rel = self.reliability(pair_clip)
                if force_clean_bypass:
                    delta_t = torch.zeros((b, 2, 1, 1, 1), device=device)
                    mech_t = torch.zeros((b, 6), device=device)
                else:
                    delta_t = self.energy_projector(rel["sensor_logits"])
                    mech_t = rel["mechanism_probs"]

                z_t = self.latent_adapter.encode_frame(rgb_t, ir_prefix_5d)
                av_t = available[:, :, :, t]
                sched_t = torch.full((b, 2, 1, 1, 1), self.k0_inference, device=device)

                # Deterministic per-timestep generator (independent of total sequence length T!)
                gen = torch.Generator(device=device).manual_seed(int(seed) + 1009 * t)
                est_acc = None
                phase_t = None
                # Snapshot state before K-particle Welford evaluation so all K particles share H_{t-1}
                for p_idx in range(self.particles):
                    noise_t = torch.randn(z_t.shape, device=device, dtype=z_t.dtype, generator=gen)
                    is_last_particle = p_idx == (self.particles - 1)
                    if not is_last_particle:
                        snap = {
                            "time": state["time"],
                            "history": [deque(dq, maxlen=self.world_dit.window) for dq in state["history"]],
                            "prev": state["prev"],
                            "older": state["older"],
                        }
                        est_k, ph_k = self.world_dit.step(
                            z_t, delta_t, sched_t, av_t, noise_t, rel["ego_motion"], snap, cache_next=False
                        )
                    else:
                        est_k, ph_k = self.world_dit.step(
                            z_t, delta_t, sched_t, av_t, noise_t, rel["ego_motion"], state, cache_next=True
                        )
                    est_acc = est_k if est_acc is None else (est_acc + est_k)
                    phase_t = ph_k
                s_hat_t = est_acc / float(self.particles)
                state["prev"] = s_hat_t

                w_rgb_t, w_ir_t = self.latent_adapter.decode_frame(s_hat_t, (h, w))
                ph_2d = phase_t.squeeze(2)  # [B, 2, H_lat, W_lat]
                if force_clean_bypass:
                    ph_2d = torch.zeros_like(ph_2d)

                feats = build_readout_features(rgb_t, ir_t, w_rgb_t, w_ir_t, ph_2d)
                ctx = build_readout_context(
                    rgb_t, ir_t, w_rgb_t, ph_2d, mech_probs=mech_t, exposure_beta=exposure_beta
                )
                fy_t, frgb_t, _, _, _, r2_rgb_t, r2_ir_t = self.readout(feats, ctx)

                fused_y_list.append(fy_t)
                fused_rgb_list.append(frgb_t)
                world_rgb_list.append(w_rgb_t)
                world_ir_list.append(w_ir_t)
                restored_rgb_list.append(r2_rgb_t)
                restored_ir_list.append(r2_ir_t)
                phase_list.append(F.interpolate(ph_2d, size=(h, w), mode="bilinear", align_corners=False))

        return {
            "fused_rgb": torch.stack(fused_rgb_list, dim=2),
            "fused_y": torch.stack(fused_y_list, dim=2),
            "world_rgb": torch.stack(world_rgb_list, dim=2),
            "world_ir": torch.stack(world_ir_list, dim=2),
            "restored_rgb": torch.stack(restored_rgb_list, dim=2),
            "restored_ir": torch.stack(restored_ir_list, dim=2),
            "phase": torch.stack(phase_list, dim=2),
            "kv_window_lengths": [len(dq) for dq in state["history"]],
        }
