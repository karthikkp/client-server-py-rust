//! KV Cache — simple implementation for learning.
//!
//! In production (vLLM, TensorRT-LLM), the cache uses paged allocation
//! to avoid the contiguous-memory fragmentation problem. Here we start
//! with the naive approach to build intuition.

use anyhow::Result;

/// A simple key-value cache for a single transformer layer.
///
/// Shape: (batch_size, seq_len, n_kv_heads, head_dim)
/// Stored as flat vectors for cache-line friendliness.
pub struct KVCache {
    pub max_batch_size: usize,
    pub max_seq_len: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    /// Key cache: flat buffer [batch, seq, heads, dim]
    k_cache: Vec<f16>,
    /// Value cache: flat buffer [batch, seq, heads, dim]
    v_cache: Vec<f16>,
    /// Current position in the sequence
    current_pos: usize,
}

/// f16 placeholder — in real code you'd use `half::f16` or `nanorand`
/// For learning purposes, we store f16 values as u16 bit patterns.
#[derive(Clone, Copy, Debug, Default)]
pub struct f16(u16);

impl f16 {
    pub fn from_f32(val: f32) -> Self {
        // Simplified: in production use the `half` crate
        // This just truncates to show the concept
        f16(val.to_bits() as u16) // Not correct f16, placeholder
    }

    pub fn zero() -> Self {
        f16(0)
    }
}

impl KVCache {
    pub fn new(max_batch_size: usize, max_seq_len: usize, n_kv_heads: usize, head_dim: usize) -> Self {
        let total_elements = max_batch_size * max_seq_len * n_kv_heads * head_dim;
        Self {
            max_batch_size,
            max_seq_len,
            n_kv_heads,
            head_dim,
            k_cache: vec![f16::zero(); total_elements],
            v_cache: vec![f16::zero(); total_elements],
            current_pos: 0,
        }
    }

    /// Insert K, V at `start_pos` and advance the position.
    pub fn update(&mut self, start_pos: usize, seq_len: usize) {
        self.current_pos = start_pos + seq_len;
    }

    /// Reset for a new sequence.
    pub fn reset(&mut self) {
        self.k_cache.fill(f16::zero());
        self.v_cache.fill(f16::zero());
        self.current_pos = 0;
    }

    /// Estimate memory usage in MB.
    pub fn memory_mb(&self) -> f64 {
        let bytes_per_element = 2; // f16 = 2 bytes
        let total_elements = self.k_cache.len() + self.v_cache.len();
        (total_elements * bytes_per_element) as f64 / (1024.0 * 1024.0)
    }

    /// Current sequence length in the cache.
    pub fn seq_len(&self) -> usize {
        self.current_pos
    }
}

/// Estimate total KV cache memory for a model configuration (in GB).
pub fn estimate_cache_memory_gb(
    n_layers: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_seq_len: usize,
    max_batch_size: usize,
    bytes_per_element: usize,
) -> f64 {
    let total_bytes = 2 * n_layers * max_batch_size * max_seq_len * n_kv_heads * head_dim * bytes_per_element;
    total_bytes as f64 / (1024.0_f64.powi(3))
}

pub fn demo() -> Result<()> {
    println!("=== KV Cache Memory Estimator (Rust) ===\n");

    let configs = [
        ("Llama-2-7B", 32, 32, 128, 2),     // (name, layers, kv_heads, head_dim, bytes)
        ("Llama-2-70B", 80, 64, 128, 2),
        ("Llama-3-8B", 32, 8, 128, 2),      // GQA: 8 KV heads
        ("Llama-3-70B", 80, 8, 128, 2),     // GQA: 8 KV heads
    ];

    for (name, n_layers, kv_heads, head_dim, bpe) in configs {
        for batch in [1, 8, 32] {
            let mem = estimate_cache_memory_gb(n_layers, kv_heads, head_dim, 4096, batch, bpe);
            println!("  {name:15}  batch={batch:2}  seq=4096  → {mem:6.2} GB");
        }
    }

    // Live demo
    println!("\n--- Live cache demo ---");
    let mut cache = KVCache::new(1, 64, 4, 16);
    println!("Cache allocated: {:.2} MB", cache.memory_mb());

    // Simulate prefill (10 tokens)
    cache.update(0, 10);
    println!("After prefill (10 tokens): pos = {}", cache.seq_len());

    // Simulate decode (1 token)
    cache.update(10, 1);
    println!("After decode  (1 token):   pos = {}", cache.seq_len());

    Ok(())
}