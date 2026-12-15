"""3D Block-Causal Multispectral World DiT with rolling W=6 clean-endpoint KV cache and K=8 posterior."""

from __future__ import annotations

from collections import defaultdict, deque
import json
from pathlib import Path
import struct
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors import safe_open

from omnispec_world.models.cnbdf import (
    CrossModalBridge,
    RankAdapter,
    cnbdf_noise_level,
    cnbdf_phase_fraction,
    vp_precondition,
)


def rotary_phase(positions: torch.Tensor, head_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """3D rotary positional embeddings splitting head_dim across (time, y, x)."""
    spatial = 2 * (head_dim // 6)
    widths = (head_dim - 2 * spatial, spatial, spatial)
    phase = torch.cat(
        [
            positions[:, i : i + 1].double()
            * (
                10000.0
                ** (
                    -torch.arange(0, max(2, width), 2, device=positions.device, dtype=torch.float64)
                    / max(2, width)
                )
            )
            for i, width in enumerate(widths)
        ],
        dim=1,
    )
    half = head_dim // 2
    phase = phase[:, :half]
    return phase.cos().float(), phase.sin().float()


def apply_rotary(tokens: torch.Tensor, phase: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    a, b = tokens.float().unflatten(-1, (-1, 2)).unbind(-1)
    co, si = phase
    return torch.stack((a * co - b * si, a * si + b * co), dim=-1).flatten(-2).to(tokens.dtype)


class WanSelfAttentionLayer(nn.Module):
    """Single Wan2.2-compatible DiT transformer block with AdaLN-Zero 6-way modulation."""

    def __init__(self, dim: int, ffn_dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.self_attn = nn.ModuleDict({k: nn.Linear(dim, dim) for k in ("q", "k", "v", "o")})
        for k in ("norm_q", "norm_k"):
            self.self_attn[k] = nn.RMSNorm(dim, eps=1e-6)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(ffn_dim, dim),
        )
        self.modulation = nn.Parameter(torch.zeros(1, 6, dim))


def causal_layer_step(
    block: WanSelfAttentionLayer,
    x: torch.Tensor,
    bias: torch.Tensor,
    phase: tuple[torch.Tensor, torch.Tensor],
    memory: tuple[tuple[torch.Tensor, torch.Tensor], ...],
    kv_only: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Execute one causal block step attending strictly to historical clean-endpoint KV memory + current tokens."""
    d = x.size(-1)
    shift, scale, gate, s2, c2, g2 = (bias + block.modulation[:, None]).unbind(2)
    h = F.layer_norm(x, (d,), eps=1e-6) * (1.0 + scale) + shift
    att = block.self_attn

    def split_heads(v: torch.Tensor) -> torch.Tensor:
        return v.unflatten(-1, (block.heads, -1)).transpose(1, 2)

    k = apply_rotary(split_heads(att["norm_k"](att["k"](h))), phase)
    v = split_heads(att["v"](h))
    if kv_only:
        return x, k, v
    q = apply_rotary(split_heads(att["norm_q"](att["q"](h))), phase)
    ks = [pair[0] for pair in memory] + [k]
    vs = [pair[1] for pair in memory] + [v]
    y = F.scaled_dot_product_attention(q, torch.cat(ks, dim=2), torch.cat(vs, dim=2))
    x = x + gate * att["o"](y.transpose(1, 2).flatten(2))
    h = F.layer_norm(x, (d,), eps=1e-6) * (1.0 + c2) + s2
    return x + g2 * block.ffn(h), k, v


class CausalWorldDiT(nn.Module):
    """3D Block-Causal Multispectral World Model (OmniSpec-World).

    Production configuration adapts blocks 0..19 of the 30-block Wan2.2-TI2V-5B backbone
    (2.541B unmerged parameters with 22.59M trainable rank-16 LoRA + CN-BDF weights;
    2.522B active parameters after LoRA folding) with a rolling W=6 clean-endpoint KV cache
    and K=8 Welford trajectory averaging.
    """

    def __init__(
        self,
        dim: int = 3072,
        ffn_dim: int = 14336,
        heads: int = 24,
        depth: int = 20,
        window: int = 6,
        latent_channels: int = 48,
        lora_rank: int = 16,
        bridge_coef: torch.Tensor | None = None,
        data_variance: torch.Tensor | None = None,
        bridge_variance: torch.Tensor | None = None,
        attach_lora: bool = True,
    ):
        super().__init__()
        if window < 1:
            raise ValueError("window W must be >= 1")
        self.dim = dim
        self.depth = depth
        self.window = window
        self.latent_channels = latent_channels

        self.patch_embedding = nn.Conv3d(latent_channels, dim, (1, 2, 2), stride=(1, 2, 2))
        self.blocks = nn.ModuleList(
            WanSelfAttentionLayer(dim, ffn_dim, heads) for _ in range(depth)
        )
        if attach_lora and lora_rank > 0:
            for block in self.blocks:
                for key in ("q", "k", "v", "o"):
                    block.self_attn[key] = RankAdapter(block.self_attn[key], rank=lora_rank)
                for idx in (0, 2):
                    block.ffn[idx] = RankAdapter(block.ffn[idx], rank=lora_rank)

        self.modality = nn.Parameter(torch.randn(2, dim) * 0.005)
        self.condition = nn.Sequential(nn.Linear(5, 64), nn.SiLU(), nn.Linear(64, 6 * dim))
        self.ego = nn.Sequential(nn.Linear(4, 64), nn.SiLU(), nn.Linear(64, 6 * dim))
        self.prior_embedding = nn.Conv2d(latent_channels, dim, 2, stride=2)
        self.readout = nn.Linear(dim, 4 * latent_channels)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

        self.bridge = CrossModalBridge(bridge_coef, channels=latent_channels)
        v_d = torch.ones(1, 2, latent_channels, 1, 1) if data_variance is None else torch.as_tensor(data_variance).float().reshape(1, 2, latent_channels, 1, 1)
        v_b = torch.full((1, 2, latent_channels, 1, 1), 0.15) if bridge_variance is None else torch.as_tensor(bridge_variance).float().reshape(1, 2, latent_channels, 1, 1)
        self.register_buffer("v_data", v_d)
        self.register_buffer("v_bridge", v_b)

    @classmethod
    def from_wan22_pretrained(
        cls,
        wan_dir: str | Path,
        depth: int = 20,
        window: int = 6,
        lora_rank: int = 16,
        bridge_coef: torch.Tensor | None = None,
        data_variance: torch.Tensor | None = None,
        bridge_variance: torch.Tensor | None = None,
    ) -> "CausalWorldDiT":
        """Materialize prefix blocks 0..(depth-1) from an official Wan2.2-TI2V-5B directory."""
        wan_path = Path(wan_dir)
        conf = json.loads((wan_path / "config.json").read_text())
        model = cls(
            dim=conf["dim"],
            ffn_dim=conf["ffn_dim"],
            heads=conf["num_heads"],
            depth=depth,
            window=window,
            latent_channels=conf.get("in_dim", 48),
            lora_rank=0,
            bridge_coef=bridge_coef,
            data_variance=data_variance,
            bridge_variance=bridge_variance,
            attach_lora=False,
        )
        idx = json.loads((wan_path / "diffusion_pytorch_model.safetensors.index.json").read_text())["weight_map"]
        groups: dict[str, list[str]] = defaultdict(list)
        own_keys = set(model.patch_embedding.state_dict().keys())
        for k in idx:
            if k.startswith("patch_embedding.") or any(k.startswith(f"blocks.{b}.") for b in range(depth)):
                groups[idx[k]].append(k)
        loaded: dict[str, torch.Tensor] = {}
        for shard, keys in groups.items():
            shard_path = wan_path / shard
            with shard_path.open("rb") as f:
                size = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(size))
            for k in keys:
                desc = header[k]
                offset = 8 + size + desc["data_offsets"][0]
                dtype = {"F32": "<f4", "F16": "<f2", "BF16": "<u2"}[desc["dtype"]]
                arr = np.memmap(shard_path, mode="c", offset=offset, shape=tuple(desc["shape"]), dtype=dtype)
                t = torch.from_numpy(arr)
                if desc["dtype"] == "BF16":
                    t = t.view(torch.bfloat16)
                loaded[k] = t.to(torch.bfloat16)
        model.load_state_dict(loaded, strict=False)
        for p in model.patch_embedding.parameters():
            p.requires_grad_(False)
        for p in model.blocks.parameters():
            p.requires_grad_(False)
        with torch.no_grad():
            for key in ("weight", "bias"):
                hname = f"head.head.{key}"
                if hname in idx:
                    with safe_open(wan_path / idx[hname], framework="pt") as f:
                        getattr(model.readout, key).copy_(f.get_tensor(hname))
        if lora_rank > 0:
            for block in model.blocks:
                for key in ("q", "k", "v", "o"):
                    block.self_attn[key] = RankAdapter(block.self_attn[key], rank=lora_rank)
                for i in (0, 2):
                    block.ffn[i] = RankAdapter(block.ffn[i], rank=lora_rank)
        return model

    @torch.no_grad()
    def merge_lora_weights(self) -> None:
        """Fold all RankAdapter LoRA weights into base projections (2.541B -> 2.522B active)."""
        for block in self.blocks:
            for key in ("q", "k", "v", "o"):
                if isinstance(block.self_attn[key], RankAdapter):
                    block.self_attn[key] = block.self_attn[key].merge_into_base()
            for i in (0, 2):
                if isinstance(block.ffn[i], RankAdapter):
                    block.ffn[i] = block.ffn[i].merge_into_base()

    def empty_state(self) -> dict:
        """Initialize an empty causal world memory state H_0 = empty."""
        return {
            "time": 0,
            "history": [deque(maxlen=self.window) for _ in self.blocks],
            "prev": None,
            "older": None,
        }

    def _field(
        self,
        z: torch.Tensor,
        prior: torch.Tensor,
        k: torch.Tensor,
        ego: torch.Tensor,
        state: dict,
        write: bool = False,
    ) -> torch.Tensor | None:
        b, m, c, h, w = z.shape
        patch = self.patch_embedding(z.flatten(0, 1).unsqueeze(2)).squeeze(2)
        patch = patch + self.prior_embedding(prior.flatten(0, 1))
        height, width = patch.shape[-2:]
        yy, xx = torch.meshgrid(
            torch.arange(height, device=z.device),
            torch.arange(width, device=z.device),
            indexing="ij",
        )
        pos = torch.stack((torch.full_like(xx, state["time"]), yy, xx), dim=-1).reshape(-1, 3).repeat(m, 1)
        hidden = patch.reshape(b, m, self.dim, height, width).permute(0, 1, 3, 4, 2)
        hidden = (hidden + self.modality[None, :, None, None]).reshape(b, -1, self.dim).to(patch.dtype)

        noise = F.avg_pool2d(k.flatten(0, 1), 2).reshape(b, m, height, width, 1)
        mod = torch.arange(m, device=z.device, dtype=noise.dtype).reshape(1, m, 1, 1, 1).expand_as(noise)
        coords = (
            pos[:, 1:].float() / pos.new_tensor([max(1, height - 1), max(1, width - 1)], dtype=torch.float32)
        ).reshape(1, m, height, width, 2).expand(b, -1, -1, -1, -1)
        cond = torch.cat([noise, coords, mod, torch.ones_like(noise)], dim=-1)
        bias = self.condition(cond).reshape(b, -1, 6, self.dim) + self.ego(ego).reshape(b, 1, 6, self.dim)
        phase = rotary_phase(pos, self.dim // self.blocks[0].heads)

        for i, block in enumerate(self.blocks):
            history = tuple(state["history"][i])
            kv_only = write and i == len(self.blocks) - 1
            hidden, key, val = causal_layer_step(block, hidden, bias, phase, history, kv_only=kv_only)
            if write:
                state["history"][i].append((key, val))
        if write:
            return None
        y = self.readout(F.layer_norm(hidden, (self.dim,), eps=1e-6))
        return y.reshape(b, m, height, width, 2, 2, c).permute(0, 1, 6, 2, 4, 3, 5).reshape_as(z).float()

    def step(
        self,
        z: torch.Tensor,
        delta: torch.Tensor,
        schedule: torch.Tensor,
        available: torch.Tensor,
        noise: torch.Tensor,
        ego: torch.Tensor,
        state: dict,
        arm: str = "cnbdf",
        cache_next: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance one causal latent block t using only <= t inputs and rolling W-block memory."""
        av = available.float().expand(-1, -1, 1, z.size(-2), z.size(-1))
        ego = ego.float() * av.flatten(1).amin(1, keepdim=True)
        obs = z.float() * av
        bridge = self.bridge(obs) * av.flip(1)
        prev = state["prev"]
        if prev is None:
            prior = bridge
            v = self.v_bridge.mean(2, keepdim=True) + delta.float().flip(1) * av.flip(1)
            ego = torch.zeros_like(ego)
        else:
            prior = prev * (1.0 - 0.35 * av.flip(1)) + 0.35 * av.flip(1) * bridge
            v = 0.025 + 0.25 * (prev - state["older"]).square().mean(2, keepdim=True)

        phase = cnbdf_phase_fraction(delta.float() * av, v)
        k_sched = schedule.float().expand_as(phase)
        if arm == "cnbdf":
            k = cnbdf_noise_level(phase, av, k0=k_sched)
        elif arm == "gate":
            r = v / (v + delta.float()).clamp_min(1e-8)
            obs = obs * r + (1.0 - r) * prior
            k = torch.where(av > 0.5, k_sched, torch.ones_like(k_sched))
        elif arm == "df":
            k = torch.where(av > 0.5, k_sched, torch.ones_like(k_sched))
        else:
            raise ValueError(f"Unknown schedule arm: {arm}")

        x = (1.0 - k).sqrt() * obs + k.sqrt() * noise.float()
        skip, out = vp_precondition(k, self.v_data)
        use_bf16 = z.device.type == "cuda"
        with torch.autocast(device_type="cuda" if use_bf16 else "cpu", dtype=torch.bfloat16, enabled=use_bf16):
            field = self._field(x, prior, k, ego, state, write=False)
        estimate = skip * x + out * field

        if cache_next:
            with torch.autocast(device_type="cuda" if use_bf16 else "cpu", dtype=torch.bfloat16, enabled=use_bf16):
                self._field(estimate, prior, torch.zeros_like(k), ego, state, write=True)

        state["older"] = prev if prev is not None else estimate
        state["prev"] = estimate
        state["time"] += 1
        return estimate, phase

    def forward(
        self,
        z: torch.Tensor,
        delta: torch.Tensor,
        schedule: torch.Tensor,
        available: torch.Tensor,
        noise: torch.Tensor,
        ego: torch.Tensor,
        arm: str = "cnbdf",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Causal rollout over [B, 2, C, T, H, W] latent sequence."""
        state = self.empty_state()
        est, phases = [], []
        total_t = z.shape[3]
        for t in range(total_t):
            a, p = self.step(
                z[:, :, :, t],
                delta[:, :, :, t],
                schedule[:, :, :, t],
                available[:, :, :, t],
                noise[:, :, :, t],
                ego[:, t],
                state,
                arm=arm,
                cache_next=(t + 1 < total_t),
            )
            est.append(a)
            phases.append(p)
        return torch.stack(est, dim=3), torch.stack(phases, dim=3)

    @torch.inference_mode()
    def posterior(
        self,
        z: torch.Tensor,
        delta: torch.Tensor,
        schedule: torch.Tensor,
        available: torch.Tensor,
        ego: torch.Tensor,
        seed: int = 27,
        arm: str = "cnbdf",
        particles: int = 8,
        chunk: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute K-trajectory Welford posterior mean and variance under fixed deterministic seed."""
        if particles < 1 or (chunk is not None and chunk < 1):
            raise ValueError("particles and chunk must be >= 1")
        batch = z.size(0)
        generator = torch.Generator(device=z.device).manual_seed(int(seed))
        width = min(chunk or particles, particles)
        total = 0
        mean = m2 = None
        for start in range(0, particles, width):
            count = min(width, particles - start)
            eps = torch.stack(
                [
                    torch.randn(z.shape, device=z.device, dtype=z.dtype, generator=generator)
                    for _ in range(count)
                ],
                dim=1,
            ).flatten(0, 1)

            def expand(t: torch.Tensor) -> torch.Tensor:
                if t.size(0) == 1 and batch > 1:
                    t = t.expand(batch, *t.shape[1:])
                return t.repeat_interleave(count, dim=0)

            pred, _ = self(
                expand(z),
                expand(delta),
                expand(schedule),
                expand(available),
                eps,
                expand(ego),
                arm=arm,
            )
            variance, center = torch.var_mean(
                pred.float().unflatten(0, (batch, count)), dim=1, correction=0
            )
            if total == 0:
                mean, m2 = center, variance * count
            else:
                shift = center - mean
                m2 = m2 + variance * count + shift.square() * (total * count / (total + count))
                mean = mean + shift * (count / (total + count))
            total += count
        return mean, m2 / total
