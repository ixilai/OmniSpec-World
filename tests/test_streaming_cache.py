"""Automated tests for 8-frame causal chunking, 4n+1 tail padding/cropping, and rolling W=6 KV deque."""

from __future__ import annotations

import torch

from omnispec_world.streaming.causal_runner import (
    CausalStreamingRunner,
    iter_causal_chunks,
    pad_temporal_4n_plus_1,
)


def test_temporal_4n_plus_1_padding_and_native_crop():
    for native_t in (1, 2, 5, 8, 13, 19):
        x = torch.randn(1, 3, native_t, 16, 16)
        padded, orig_t = pad_temporal_4n_plus_1(x)
        assert orig_t == native_t
        if native_t > 1:
            assert (padded.shape[2] - 1) % 4 == 0
        cropped = padded[:, :, :orig_t]
        assert torch.equal(cropped, x)


def test_eight_frame_chunk_iterator():
    chunks = list(iter_causal_chunks(19, chunk_size=8))
    assert chunks == [(0, 8, False), (8, 16, True), (16, 19, True)]


def test_rolling_w6_kv_cache_bounded_across_chunks():
    torch.manual_seed(27)
    runner = CausalStreamingRunner.build_compact_test_pipeline(window=6, chunk_size=8)
    vis = torch.rand(1, 3, 14, 32, 32)
    ir = torch.rand(1, 1, 14, 32, 32)
    out = runner.infer_video(vis, ir)
    assert out["fused_rgb"].shape == (1, 3, 14, 32, 32)
    # After 14 frames with W=6, every transformer layer deque holds at most 6 clean-endpoint KV blocks
    for dq_len in out["kv_window_lengths"]:
        assert dq_len == 6
