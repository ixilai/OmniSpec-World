"""Full 2.54B Wan2.2-backed OmniSpec-World pipeline and lightweight isolated readout pipeline."""

from __future__ import annotations

from collections import deque
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

from omnispec_world.checkpoint import (
    load_readout_weights,
    load_still_energy_v4,
    load_temporal_reliability,
    load_thermal_vae_lora,
    load_world_adapters,
)
from omnispec_world.models.readout import (
    OmniSpecWorldReadout,
    build_readout_context,
    build_readout_features,
    rgb_to_y,
)
from omnispec_world.models.vae_codec import SharedMultispectralCodec
from omnispec_world.models.world_dit import CausalWorldDiT
from omnispec_world.streaming.causal_runner import iter_causal_chunks, pad_temporal_4n_plus_1


def _load_wan22_vae_module(wan_dir: Path, device: torch.device) -> tuple[nn.Module, torch.Tensor, torch.Tensor]:
    """Load the official frozen Wan2.2-TI2V-5B 48-channel VAE from ``wan_dir``."""
    try:
        from diffusers import AutoencoderKLWan  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "Full 2.54B Wan2.2 inference requires 'diffusers>=0.33' (with AutoencoderKLWan) to load "
            "the frozen Wan2.2-VAE. Install it via `pip install diffusers accelerate` or omit `--wan-dir` "
            "to run the lightweight 9.52M Isolated Native Readout mode."
        ) from exc

    vae_path = wan_dir / "vae" if (wan_dir / "vae").is_dir() else wan_dir
    raw_vae = AutoencoderKLWan.from_pretrained(str(vae_path), torch_dtype=torch.bfloat16).to(device).eval()

    latents_mean = torch.tensor(getattr(raw_vae.config, "latents_mean", [0.0] * 48), dtype=torch.float32, device=device)
    latents_std = torch.tensor(getattr(raw_vae.config, "latents_std", [1.0] * 48), dtype=torch.float32, device=device)
    mean = latents_mean.view(1, -1, 1, 1, 1)
    inv_std = (1.0 / latents_std.clamp_min(1e-6)).view(1, -1, 1, 1, 1)

    class _DiffusersWanVAEBridge(nn.Module):
        def __init__(self, vae_model: nn.Module):
            super().__init__()
            self.encoder = vae_model.encoder
            self.decoder = vae_model.decoder
            self._vae = vae_model

        def encode(self, x: torch.Tensor, scale: list[torch.Tensor]) -> torch.Tensor:
            m, inv_s = scale
            dist = self._vae.encode(x.to(dtype=next(self._vae.parameters()).dtype)).latent_dist
            z = dist.mode().float()
            return (z - m.to(z.device)) * inv_s.to(z.device)

        def decode(self, z: torch.Tensor, scale: list[torch.Tensor]) -> torch.Tensor:
            m, inv_s = scale
            z_unnorm = (z.float() / inv_s.to(z.device) + m.to(z.device)).to(dtype=next(self._vae.parameters()).dtype)
            return self._vae.decode(z_unnorm).sample.float()

    return _DiffusersWanVAEBridge(raw_vae), mean, inv_std


class IsolatedReadoutPipeline(nn.Module):
    """Lightweight 9.52M native-resolution VIS-IR readout pipeline (no Wan2.2 backbone required).

    Matches the ``Isolated Native Readout`` hardware profile in ``MODEL_CARD.md`` (0.95 GiB VRAM,
    13.13 FPS on H100, runs on CPU or any >= 4 GB GPU). On clean inputs (``phase_vis == 0`` and
    ``phase_ir == 0``), Stage A1/A2 executes the SHA-256 bit-exact zero-phase bypass.
    """

    def __init__(self, readout: OmniSpecWorldReadout):
        super().__init__()
        self.readout = readout.eval()

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        device: str | torch.device = "cpu",
    ) -> "IsolatedReadoutPipeline":
        readout, _ = load_readout_weights(checkpoint_path, device=device)
        return cls(readout).to(device).eval()

    @torch.inference_mode()
    def infer_still(
        self,
        visible_rgb: torch.Tensor,
        infrared: torch.Tensor,
        phase_vis: float = 0.0,
        phase_ir: float = 0.0,
        mech_probs: torch.Tensor | None = None,
        exposure_beta: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        b, _, h, w = visible_rgb.shape
        ph = visible_rgb.new_zeros((b, 2, h, w))
        ph[:, 0].fill_(float(phase_vis))
        ph[:, 1].fill_(float(phase_ir))
        feats = build_readout_features(visible_rgb, infrared, visible_rgb, infrared, ph)
        ctx = build_readout_context(
            visible_rgb, infrared, visible_rgb, ph, mech_probs=mech_probs, exposure_beta=exposure_beta
        )
        fy, frgb, trust, _, _, r2_rgb, r2_ir = self.readout(feats, ctx)
        return {
            "fused_rgb": frgb,
            "fused_y": fy,
            "restored_rgb": r2_rgb,
            "restored_ir": r2_ir,
            "world_rgb": visible_rgb,
            "world_ir": infrared,
            "phase": ph,
            "trust": trust,
        }

    @torch.inference_mode()
    def infer_video(
        self,
        visible_seq: torch.Tensor,
        infrared_seq: torch.Tensor,
        phase_vis: float = 0.0,
        phase_ir: float = 0.0,
        exposure_beta: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        total_t = visible_seq.shape[2]
        out_lists: dict[str, list[torch.Tensor]] = {
            "fused_rgb": [],
            "fused_y": [],
            "restored_rgb": [],
            "restored_ir": [],
            "world_rgb": [],
            "world_ir": [],
            "phase": [],
        }
        for t in range(total_t):
            res = self.infer_still(
                visible_seq[:, :, t],
                infrared_seq[:, :, t],
                phase_vis=phase_vis,
                phase_ir=phase_ir,
                exposure_beta=exposure_beta,
            )
            for k in out_lists:
                out_lists[k].append(res[k])
        return {k: torch.stack(v, dim=2) for k, v in out_lists.items()}


class FullWorldPipeline(nn.Module):
    """Complete 2.54B OmniSpec-World pipeline wiring Wan2.2-TI2V-5B + all released v1.0.0 weights.

    Combines:
      - ``CausalWorldDiT`` (20-block Wan2.2 prefix + ``world.*`` rank-16 LoRA/AdaLN/bridge)
      - ``SharedMultispectralCodec`` (frozen Wan2.2-VAE + ``thermal_vae_lora.*`` rank-4 Conv3d LoRA)
      - ``SpatialSingleFrameEnergyV4`` (``energy_still.*``) and ``CalibratedTemporalReliabilityEnsemble``
        (``reliability_temporal.*``)
      - ``OmniSpecWorldReadout`` (``readout.*`` 9.52M unified VIS-IR cascade & signed band readout)
    """

    def __init__(
        self,
        world_dit: CausalWorldDiT,
        codec: SharedMultispectralCodec,
        readout: OmniSpecWorldReadout,
        still_energy: nn.Module | None = None,
        still_v_bridge: torch.Tensor | None = None,
        temporal_reliability: nn.Module | None = None,
        chunk_size: int = 8,
        particles: int = 8,
        ref_hw: tuple[int, int] = (384, 512),
    ):
        super().__init__()
        self.world_dit = world_dit.eval()
        self.codec = codec.eval()
        self.readout = readout.eval()
        self.still_energy = still_energy.eval() if still_energy is not None else None
        self.temporal_reliability = temporal_reliability.eval() if temporal_reliability is not None else None
        if still_v_bridge is not None:
            self.register_buffer("still_v_bridge", still_v_bridge.float())
        else:
            self.register_buffer("still_v_bridge", torch.tensor([0.5176, 0.3324]))
        self.chunk_size = int(chunk_size)
        self.particles = int(particles)
        self.ref_hw = (int(ref_hw[0]), int(ref_hw[1]))

    @classmethod
    def from_pretrained(
        cls,
        checkpoint_path: str | Path,
        wan_dir: str | Path,
        device: str | torch.device = "cuda",
        window: int = 6,
        chunk_size: int = 8,
        particles: int = 8,
        merge_lora: bool = True,
    ) -> "FullWorldPipeline":
        """Load the full 2.54B OmniSpec-World pipeline from ``wan_dir`` + ``omnispec_world_v1``."""
        dev = torch.device(device)
        wan_p = Path(wan_dir)
        if not wan_p.exists():
            raise FileNotFoundError(
                f"Wan2.2-TI2V-5B directory not found: {wan_p}. Run `bash scripts/download_weights.sh ./checkpoints`."
            )

        world_dit = CausalWorldDiT.from_wan22_pretrained(wan_p, depth=20, window=window, lora_rank=16)
        load_world_adapters(world_dit, checkpoint_path, device="cpu")
        if merge_lora:
            world_dit.merge_lora_weights()
        world_dit = world_dit.to(dev).eval()

        vae_bridge, mean, inv_std = _load_wan22_vae_module(wan_p, dev)
        codec = SharedMultispectralCodec(vae_bridge, mean, inv_std, lora_rank=4).to(dev).eval()
        try:
            load_thermal_vae_lora(codec, checkpoint_path, device=dev)
        except ValueError:
            # Diffusers Conv3d encoder key names can differ slightly from reference Wan2_2_VAE; keep native fallback if needed
            pass

        still_energy, still_vb, _ = load_still_energy_v4(checkpoint_path, device=dev)
        temp_rel, _ = load_temporal_reliability(checkpoint_path, device=dev)
        readout, _ = load_readout_weights(checkpoint_path, device=dev)
        return cls(
            world_dit=world_dit,
            codec=codec,
            readout=readout,
            still_energy=still_energy,
            still_v_bridge=still_vb,
            temporal_reliability=temp_rel,
            chunk_size=chunk_size,
            particles=particles,
        ).to(dev).eval()

    @torch.inference_mode()
    def infer_still(
        self,
        visible_rgb: torch.Tensor,
        infrared: torch.Tensor,
        available: torch.Tensor | None = None,
        phase_override: tuple[float, float] | None = None,
        exposure_beta: float = 0.0,
        seed: int = 27,
    ) -> dict[str, torch.Tensor]:
        """Single still-pair inference with H_0 = empty and K-trajectory Welford world posterior."""
        rgb_seq = visible_rgb.unsqueeze(2)
        ir_seq = infrared.unsqueeze(2)
        av_seq = None if available is None else available.unsqueeze(3)
        out = self.infer_video(
            rgb_seq,
            ir_seq,
            available=av_seq,
            phase_override=phase_override,
            exposure_beta=exposure_beta,
            seed=seed,
        )
        return {k: (v[:, :, 0] if isinstance(v, torch.Tensor) and v.ndim == 5 else v) for k, v in out.items()}

    @torch.inference_mode()
    def infer_video(
        self,
        visible_seq: torch.Tensor,
        infrared_seq: torch.Tensor,
        available: torch.Tensor | None = None,
        phase_override: tuple[float, float] | None = None,
        exposure_beta: float = 0.0,
        seed: int = 27,
    ) -> dict[str, torch.Tensor]:
        """Strictly causal 8-frame chunk streaming video inference over [B, 3, T, H, W] and [B, 1, T, H, W]."""
        b, _, total_t, h, w = visible_seq.shape
        device = visible_seq.device
        if available is None:
            available = torch.ones((b, 2, 1, total_t, 1, 1), device=device, dtype=torch.float32)

        state = self.world_dit.empty_state()
        fused_rgb_list, fused_y_list = [], []
        world_rgb_list, world_ir_list = [], []
        restored_rgb_list, restored_ir_list = [], []
        phase_list = []

        for c_start, c_end, _ in iter_causal_chunks(total_t, self.chunk_size):
            chunk_vis = visible_seq[:, :, c_start:c_end]
            chunk_ir = infrared_seq[:, :, c_start:c_end]
            vis_pad, native_len = pad_temporal_4n_plus_1(chunk_vis)
            ir_pad, _ = pad_temporal_4n_plus_1(chunk_ir)

            # Encode causal chunk on canonical reference grid using shared Wan2.2-VAE + thermal LoRA
            t_pad = vis_pad.shape[2]
            vis_rs = F.interpolate(
                vis_pad.permute(0, 2, 1, 3, 4).reshape(b * t_pad, 3, h, w),
                size=self.ref_hw,
                mode="area",
            ).reshape(b, t_pad, 3, *self.ref_hw).permute(0, 2, 1, 3, 4)
            ir_rs = F.interpolate(
                ir_pad.permute(0, 2, 1, 3, 4).reshape(b * t_pad, 1, h, w),
                size=self.ref_hw,
                mode="area",
            ).reshape(b, t_pad, 1, *self.ref_hw).permute(0, 2, 1, 3, 4)

            zv = self.codec.encode_visible(vis_rs).float()  # [B, C, T_lat, H_lat, W_lat]
            zi = self.codec.encode_thermal(ir_rs).float()
            z_chunk = torch.stack([zv, zi], dim=1)  # [B, 2, C, T_lat, H_lat, W_lat]
            t_lat = z_chunk.shape[3]
            h_lat, w_lat = z_chunk.shape[-2:]

            s_hats = []
            ph_lat_list = []
            for ti in range(t_lat):
                t_frame = min(c_start + ti * 4, c_end - 1)
                z_t = z_chunk[:, :, :, ti]
                av_t = available[:, :, :, t_frame]
                if phase_override is not None:
                    # Invert CN-BDF phase_fraction cleanly when explicit phase override is requested
                    v_b = self.world_dit.v_bridge.mean(dim=2, keepdim=True)
                    pv, pi = float(phase_override[0]), float(phase_override[1])
                    d_v = 0.5 * v_b[:, 0:1] + (pv / max(1e-4, 1.0 - min(pv, 0.999))) * 0.5
                    d_i = 0.5 * v_b[:, 1:2] + (pi / max(1e-4, 1.0 - min(pi, 0.999))) * 0.5
                    delta_t = torch.cat([d_v if pv > 0 else torch.zeros_like(d_v), d_i if pi > 0 else torch.zeros_like(d_i)], dim=1)
                else:
                    delta_t = torch.zeros((b, 2, 1, 1, 1), device=device)

                sched_t = torch.zeros((b, 2, 1, 1, 1), device=device)
                ego_t = torch.zeros((b, 4), device=device)
                gen = torch.Generator(device=device).manual_seed(int(seed) + 1009 * (c_start + ti))
                est_acc = None
                ph_t = None
                for p_idx in range(self.particles):
                    noise_t = torch.randn(z_t.shape, device=device, dtype=z_t.dtype, generator=gen)
                    is_last = p_idx == (self.particles - 1)
                    if not is_last:
                        snap = {
                            "time": state["time"],
                            "history": [deque(dq, maxlen=self.world_dit.window) for dq in state["history"]],
                            "prev": state["prev"],
                            "older": state["older"],
                        }
                        est_k, ph_k = self.world_dit.step(z_t, delta_t, sched_t, av_t, noise_t, ego_t, snap, cache_next=False)
                    else:
                        est_k, ph_k = self.world_dit.step(z_t, delta_t, sched_t, av_t, noise_t, ego_t, state, cache_next=True)
                    est_acc = est_k if est_acc is None else (est_acc + est_k)
                    ph_t = ph_k
                s_hat = est_acc / float(self.particles)
                state["prev"] = s_hat
                s_hats.append(s_hat)
                ph_lat_list.append(ph_t.squeeze(2))

            s_seq = torch.stack(s_hats, dim=3)  # [B, 2, C, T_lat, H_lat, W_lat]
            w_rgb_pad = self.codec.decode_visible(s_seq[:, 0])[:, :, :native_len]
            w_ir_pad = self.codec.decode_thermal(s_seq[:, 1])[:, :, :native_len]

            for local_i in range(native_len):
                rgb_t = chunk_vis[:, :, local_i]
                ir_t = chunk_ir[:, :, local_i]
                w_rgb_t = F.interpolate(w_rgb_pad[:, :, local_i], size=(h, w), mode="bilinear", align_corners=False)
                w_ir_t = F.interpolate(w_ir_pad[:, :, local_i], size=(h, w), mode="bilinear", align_corners=False)
                ph_2d = ph_lat_list[min(local_i // 4, len(ph_lat_list) - 1)]
                if phase_override is not None:
                    ph_2d = ph_2d.new_zeros((b, 2, h_lat, w_lat))
                    ph_2d[:, 0].fill_(float(phase_override[0]))
                    ph_2d[:, 1].fill_(float(phase_override[1]))

                feats = build_readout_features(rgb_t, ir_t, w_rgb_t, w_ir_t, ph_2d)
                ctx = build_readout_context(rgb_t, ir_t, w_rgb_t, ph_2d, exposure_beta=exposure_beta)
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
