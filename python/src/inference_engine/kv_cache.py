"""KV Cache fundamentals — naive implementation for learning.

The KV cache stores past key-value projections so we don't recompute
them for every new token during autoregressive generation.

This module provides a simple, readable cache to build intuition
before looking at production implementations (vLLM PagedAttention, etc.)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import Tensor


@dataclass
class KVCache:
    """A simple key-value cache for a single transformer layer.

    In a real model, every attention layer has its own cache.
    This stores the full (non-paged) cache in contiguous tensors.

    Attributes:
        max_batch_size: Maximum number of sequences that can be batched.
        max_seq_len: Maximum sequence length (pre-allocated).
        n_kv_heads: Number of key-value heads (may differ from query heads in GQA).
        head_dim: Dimension of each attention head.
        dtype: Tensor dtype for storage (default float16 for GPU efficiency).
    """

    max_batch_size: int
    max_seq_len: int
    n_kv_heads: int
    head_dim: int
    dtype: torch.dtype = torch.float16

    k_cache: Tensor | None = field(init=False, default=None)
    v_cache: Tensor | None = field(init=False, default=None)
    current_pos: int = field(init=False, default=0)

    def __post_init__(self):
        shape = (self.max_batch_size, self.max_seq_len, self.n_kv_heads, self.head_dim)
        self.k_cache = torch.zeros(shape, dtype=self.dtype)
        self.v_cache = torch.zeros(shape, dtype=self.dtype)
        self.current_pos = 0

    def update(self, k: Tensor, v: Tensor, start_pos: int = 0) -> tuple[Tensor, Tensor]:
        """Insert new K, V projections and return the full cache up to current position.

        Args:
            k: New key projections, shape (batch, seq_len, n_kv_heads, head_dim)
            v: New value projections, shape (batch, seq_len, n_kv_heads, head_dim)
            start_pos: Position to insert at (for continuous batching / prefix caching).

        Returns:
            (k_full, v_full) — the full cached tensors from position 0 to start_pos + seq_len.
        """
        seq_len = k.shape[1]
        self.k_cache[:, start_pos : start_pos + seq_len] = k
        self.v_cache[:, start_pos : start_pos + seq_len] = v
        self.current_pos = start_pos + seq_len

        return (
            self.k_cache[:, : self.current_pos],
            self.v_cache[:, : self.current_pos],
        )

    def reset(self):
        """Clear the cache for a new sequence."""
        self.k_cache.zero_()
        self.v_cache.zero_()
        self.current_pos = 0

    @property
    def memory_mb(self) -> float:
        """Current cache memory usage in MB."""
        if self.k_cache is None:
            return 0.0
        bytes_per_elem = self.k_cache.element_size()
        total_elements = self.k_cache.numel() + self.v_cache.numel()
        return (total_elements * bytes_per_elem) / (1024 * 1024)


def estimate_cache_memory(
    n_layers: int,
    n_kv_heads: int,
    head_dim: int,
    max_seq_len: int,
    max_batch_size: int = 1,
    dtype: torch.dtype = torch.float16,
) -> float:
    """Estimate total KV cache memory in GB for a model configuration.

    This is the formula you'll see in every inference engine —
    it determines how many requests can fit in GPU memory.

    total = 2 * n_layers * max_batch_size * max_seq_len * n_kv_heads * head_dim * bytes_per_element
    """
    bytes_per_elem = torch.tensor([], dtype=dtype).element_size()
    total_bytes = (
        2  # K + V
        * n_layers
        * max_batch_size
        * max_seq_len
        * n_kv_heads
        * head_dim
        * bytes_per_elem
    )
    return total_bytes / (1024**3)


# ── Example: Llama-2-7B ──────────────────────────────────────────────
if __name__ == "__main__":
    # Llama-2-7B config
    print("=== KV Cache Memory Estimator ===\n")

    configs = [
        ("Llama-2-7B", 32, 32, 128, 4096),
        ("Llama-2-70B", 80, 64, 128, 4096),
        ("Llama-3-8B", 32, 8, 128, 8192),   # GQA: 8 KV heads
        ("Llama-3-70B", 80, 8, 128, 8192),  # GQA: 8 KV heads
    ]

    for name, n_layers, n_kv_heads, head_dim, _ in configs:
        for batch in [1, 8, 32]:
            mem = estimate_cache_memory(n_layers, n_kv_heads, head_dim, 4096, batch)
            print(f"  {name:15s}  batch={batch:2d}  seq=4096  → {mem:6.2f} GB")

    # Live demo with a small cache
    print("\n--- Live cache demo ---")
    cache = KVCache(max_batch_size=1, max_seq_len=64, n_kv_heads=4, head_dim=16, dtype=torch.float16)
    print(f"Cache allocated: {cache.memory_mb:.2f} MB")

    # Simulate prefill (process 10 tokens at once)
    k = torch.randn(1, 10, 4, 16, dtype=torch.float16)
    v = torch.randn(1, 10, 4, 16, dtype=torch.float16)
    k_full, v_full = cache.update(k, v, start_pos=0)
    print(f"After prefill (10 tokens): cached shape = {k_full.shape}")

    # Simulate decode (1 new token)
    k_new = torch.randn(1, 1, 4, 16, dtype=torch.float16)
    v_new = torch.randn(1, 1, 4, 16, dtype=torch.float16)
    k_full, v_full = cache.update(k_new, v_new, start_pos=10)
    print(f"After decode (1 token):    cached shape = {k_full.shape}")