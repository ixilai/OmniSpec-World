"""End-to-end tests for IsolatedReadoutPipeline, FullWorldPipeline, CLIs, and training scripts."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import torch
from torch import nn
from safetensors.torch import save_file

from omnispec_world.cli import infer_crosstask, infer_image, infer_video, outage_demo
from omnispec_world.models.crosstask import OmniSpecCrossTask
from omnispec_world.models.readout import OmniSpecWorldReadout
from omnispec_world.models.vae_codec import SharedMultispectralCodec
from omnispec_world.models.world_dit import CausalWorldDiT
from omnispec_world.streaming.full_world import FullWorldPipeline, IsolatedReadoutPipeline

REPO_ROOT = Path(__file__).resolve().parents[1]


class _MockWanVAE(nn.Module):
    """Minimal causal Conv3d VAE mock matching SharedMultispectralCodec's encode/decode API."""

    def __init__(self, latent_channels: int = 8):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv3d(3, latent_channels, kernel_size=(1, 4, 4), stride=(1, 4, 4)))
        self.decoder = nn.Sequential(nn.ConvTranspose3d(latent_channels, 3, kernel_size=(1, 4, 4), stride=(1, 4, 4)))

    def encode(self, x: torch.Tensor, scale: list[torch.Tensor]) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor, scale: list[torch.Tensor]) -> torch.Tensor:
        return self.decoder(z)


def test_isolated_readout_pipeline_clean_bypass_and_active_restore():
    ro = OmniSpecWorldReadout(widths=(16, 32, 48, 64), depths=(1, 1, 1, 1)).eval()
    pipe = IsolatedReadoutPipeline(ro)
    vis = torch.rand(1, 3, 64, 64)
    ir = torch.rand(1, 1, 64, 64)

    res_clean = pipe.infer_still(vis, ir, phase_vis=0.0, phase_ir=0.0)
    assert torch.equal(res_clean["restored_rgb"], vis)
    assert torch.equal(res_clean["restored_ir"], ir)
    assert res_clean["fused_rgb"].shape == (1, 3, 64, 64)

    res_vis_deg = pipe.infer_still(vis, ir, phase_vis=0.8, phase_ir=0.0)
    assert torch.equal(res_vis_deg["restored_ir"], ir)
    assert torch.isfinite(res_vis_deg["fused_rgb"]).all()


def test_full_world_pipeline_still_and_causal_video_streaming():
    world = CausalWorldDiT(dim=32, ffn_dim=64, heads=4, depth=2, window=6, latent_channels=8, lora_rank=4).eval()
    vae = _MockWanVAE(latent_channels=8)
    codec = SharedMultispectralCodec(vae, torch.zeros(1, 8, 1, 1, 1), torch.ones(1, 8, 1, 1, 1), lora_rank=2).eval()
    ro = OmniSpecWorldReadout(widths=(16, 32, 48, 64), depths=(1, 1, 1, 1)).eval()
    pipe = FullWorldPipeline(world, codec, ro, chunk_size=4, particles=2, ref_hw=(32, 32)).eval()

    vis = torch.rand(1, 3, 32, 32)
    ir = torch.rand(1, 1, 32, 32)
    out_s = pipe.infer_still(vis, ir)
    assert out_s["fused_rgb"].shape == (1, 3, 32, 32)
    assert torch.isfinite(out_s["fused_rgb"]).all()

    vis_v = torch.rand(1, 3, 6, 32, 32)
    ir_v = torch.rand(1, 1, 6, 32, 32)
    out_v = pipe.infer_video(vis_v, ir_v)
    assert out_v["fused_rgb"].shape == (1, 3, 6, 32, 32)
    assert all(length <= 6 for length in out_v["kv_window_lengths"])


def test_all_four_clis_smoke(tmp_path: Path):
    ex_img = REPO_ROOT / "examples/image_fusion"
    ex_vid = REPO_ROOT / "examples/thermal_outage"

    # 1. infer_image compact smoke
    out_img = tmp_path / "fused.png"
    assert (
        infer_image.main(
            [
                "--visible",
                str(ex_img / "visible.png"),
                "--infrared",
                str(ex_img / "infrared.png"),
                "--output",
                str(out_img),
                "--compact-test",
                "--device",
                "cpu",
            ]
        )
        == 0
    )
    assert out_img.is_file()

    # 2. infer_video compact smoke
    out_vid = tmp_path / "vid_out"
    assert (
        infer_video.main(
            [
                "--visible-dir",
                str(ex_vid / "visible"),
                "--infrared-dir",
                str(ex_vid / "infrared"),
                "--output-dir",
                str(out_vid),
                "--compact-test",
                "--device",
                "cpu",
            ]
        )
        == 0
    )
    assert len(list(out_vid.glob("*_fused.png"))) == 6

    # 3. outage_demo smoke
    out_demo = tmp_path / "demo_out"
    assert (
        outage_demo.main(
            [
                "--sequence-dir",
                str(ex_vid),
                "--output-dir",
                str(out_demo),
                "--mode",
                "ir_blackout",
                "--outage-start",
                "2",
                "--outage-len",
                "3",
                "--device",
                "cpu",
            ]
        )
        == 0
    )
    assert (out_demo / "outage_summary.json").is_file()

    # 4. infer_crosstask smoke with synthetic safetensors bundle + non-multiple-of-8 odd-size pad/crop check
    ct_model = OmniSpecCrossTask().eval()
    odd_a, odd_b = torch.rand(1, 3, 53, 61), torch.rand(1, 3, 53, 61)
    with torch.inference_mode():
        odd_out = ct_model("mef", odd_a, odd_b)["fused"]
    assert odd_out.shape == (1, 3, 53, 61) and torch.isfinite(odd_out).all()
    ct_ckpt = tmp_path / "ct_bundle.safetensors"
    save_file({f"crosstask.{k}": v.detach().cpu().contiguous().clone() for k, v in ct_model.state_dict().items()}, str(ct_ckpt))
    out_ct = tmp_path / "ct_mef.png"
    assert (
        infer_crosstask.main(
            [
                "--task",
                "mef",
                "--img-a",
                str(ex_img / "visible.png"),
                "--img-b",
                str(ex_img / "visible.png"),
                "--checkpoint",
                str(ct_ckpt),
                "--output",
                str(out_ct),
                "--device",
                "cpu",
            ]
        )
        == 0
    )
    assert out_ct.is_file()


def test_training_scripts_compact_smoke(tmp_path: Path):
    w_out = tmp_path / "train_world"
    r1 = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/train_world_lora.py"),
            "--compact-smoke",
            "--steps",
            "2",
            "--batch-size",
            "2",
            "--seq-len",
            "3",
            "--output-dir",
            str(w_out),
            "--device",
            "cpu",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert (w_out / "world_lora_step_000002.safetensors").is_file(), r1.stdout

    r_out = tmp_path / "train_readout"
    r2 = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/train_readout.py"),
            "--compact-smoke",
            "--steps",
            "2",
            "--batch-size",
            "2",
            "--crop",
            "64",
            "--output-dir",
            str(r_out),
            "--device",
            "cpu",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert (r_out / "readout_ema_step_000002.safetensors").is_file(), r2.stdout
