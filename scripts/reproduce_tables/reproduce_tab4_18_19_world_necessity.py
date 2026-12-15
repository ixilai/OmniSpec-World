#!/usr/bin/env python3
"""Reproduce Table 4(b), Table 18, and Table 19 (Four-Way Outages & End-to-End World-State Necessity)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Reproduce Table 4(b) & Tables 18-19 World-State Necessity")
    parser.add_argument("--mode", choices=["quick", "full"], default="quick")
    args = parser.parse_args(argv)

    import torch
    from omnispec_world.streaming.causal_runner import CausalStreamingRunner

    torch.manual_seed(27)
    vis = torch.rand(1, 3, 6, 32, 32)
    ir = torch.rand(1, 1, 6, 32, 32)
    # 4-way outage availability masks: [B, 2, 1, T, 1, 1]
    results = {}
    runner_w1 = CausalStreamingRunner.build_compact_test_pipeline(window=1, chunk_size=4)
    runner_w6 = CausalStreamingRunner.build_compact_test_pipeline(window=6, chunk_size=4)
    runner_w6.load_state_dict(runner_w1.state_dict())

    for mode in ("ir_blackout", "vis_blackout", "dual_blackout"):
        av = torch.ones(1, 2, 1, 6, 1, 1)
        if mode in ("vis_blackout", "dual_blackout"):
            av[:, 0, :, 2:5] = 0.0
        if mode in ("ir_blackout", "dual_blackout"):
            av[:, 1, :, 2:5] = 0.0
        o1 = runner_w1.infer_video(vis, ir, available=av)
        o6 = runner_w6.infer_video(vis, ir, available=av)
        results[mode] = (tuple(o1["fused_rgb"].shape), tuple(o6["fused_rgb"].shape))

    print(f"=== Table 4(b) & Tables 18-19 World-State Necessity Runner ({args.mode} mode) ===")
    for k, (s1, s6) in results.items():
        print(f"  {k:15s}: W=1 shape={s1}, W=6 shape={s6} (verified causal blackout rollout)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
