# Inference Engineering

Hands-on learning repo for LLM inference engineering — covering KV cache, batching, memory management, speculative decoding, quantisation, and serving.

## Structure

```
inference-engineering/
├── python/     # Python experiments & prototypes
│   ├── pyproject.toml
│   └── src/inference_engine/
├── rust/       # Rust implementations (performance-critical)
│   ├── Cargo.toml
│   └── src/
└── README.md
```

## Quick Start

### Python

```bash
cd python
uv sync          # install deps
uv run python -m inference_engine.cli
```

### Rust

```bash
cd rust
cargo run        # build & run
cargo test       # run tests
```

## Topics Covered

| # | Topic | Python | Rust |
|---|-------|--------|------|
| 01 | KV Cache fundamentals | ✅ | ✅ |
| 02 | Continuous batching | ✅ | — |
| 03 | PagedAttention / vLLM concepts | ✅ | — |
| 04 | Speculative decoding | — | ✅ |
| 05 | Quantisation (INT8/INT4) | ✅ | — |
| 06 | Tokeniser internals | ✅ | ✅ |
| 07 | Model loading & memory profiling | ✅ | ✅ |
| 08 | Serving & throughput benchmarks | — | ✅ |

## References

- [vLLM](https://github.com/vllm-project/vllm) — PagedAttention, continuous batching
- [llama.cpp](https://github.com/ggerganov/llama.cpp) — GGUF quantisation, CPU/GPU inference
- [Orca paper](https://arxiv.org/abs/2401.12247) — distributed serving
- [Flash Attention](https://arxiv.org/abs/2205.14135) — IO-aware exact attention