#!/usr/bin/env python3
"""Public educational illustration of O(1) sliding-window QSA memory and subspace separation."""


def kv_bytes_linear(layers: int, kv_heads: int, head_dim: int, seq_len: int, bytes_per_elem: int = 2) -> int:
    return layers * 2 * kv_heads * head_dim * seq_len * bytes_per_elem


def kv_bytes_bounded_qsa(layers: int, kv_heads: int, head_dim: int, sinks: int, window: int, landmarks: int, bytes_per_elem: int = 2) -> int:
    slots = sinks + window + landmarks
    return layers * 2 * kv_heads * head_dim * slots * bytes_per_elem


if __name__ == "__main__":
    # Illustrative hybrid 10 full-attention layers (30 linear-attention layers are already O(1))
    for seq_len in (65_536, 1_048_576, 10_485_760):
        lin_gib = kv_bytes_linear(10, 2, 256, seq_len) / (1024**3)
        qsa_gib = kv_bytes_bounded_qsa(10, 2, 256, sinks=16, window=8192, landmarks=1024) / (1024**3)
        print(f"seq={seq_len:>10,d} | linear={lin_gib:7.2f} GiB | bounded_qsa={qsa_gib:.4f} GiB | ratio={lin_gib / qsa_gib:7.1f}x")
    assert kv_bytes_bounded_qsa(10, 2, 256, 16, 8192, 1024) < 256 * 1024 * 1024
