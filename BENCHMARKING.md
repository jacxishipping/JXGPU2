# JX-VGPU Benchmarking Guide

## 1. Reproducibility Rules

All benchmarks MUST be run in `--release` mode on an otherwise quiet host and capture:
- Host CPU model, core topology, detected SIMD ISA set, cache hierarchy, and RAM capacity (included automatically in `jxvgpu benchmark --json`).
- Compiler & ABI profile (`jxvgpu doctor` confirms `profile=release`).
- Warmup iterations, measured iterations, absolute throughput (`GB/s`, `GFLOP/s`, `tok/s`), speedup over Scalar 1T, and `max_abs_error_vs_ref`.

## 2. Running the Built-in Benchmark Suite

```bash
# Run full suite (Vector + MatMul + Tensor + AI LLM)
cargo run --release -p jxvgpu-cli -- benchmark

# Machine-readable JSON output for historical regression tracking
cargo run --release -p jxvgpu-cli -- benchmark --json > benchmark_results.json

# Targeted workloads with custom dimensions
cargo run --release -p jxvgpu-cli -- benchmark vector --elements 4194304
cargo run --release -p jxvgpu-cli -- benchmark matmul --dim 512
cargo run --release -p jxvgpu-cli -- benchmark tensor --batch 2 --seq 128 --hidden 256
cargo run --release -p jxvgpu-cli -- benchmark ai --layers 2 --hidden 256 --prompt-len 16 --gen-tokens 8
```

## 3. External Baseline Comparisons

To compare JX-VGPU fairly against external engines (OpenBLAS, BLIS, oneDNN, `llama.cpp`):
1. Pin identical thread counts (`--max-threads` / `OPENBLAS_NUM_THREADS` / `llama-bench -t`).
2. Use identical matrix shapes / GGUF quantization (`Q8_0`, `Q4_0`) and context lengths.
3. Verify numerical agreement against the Scalar FP32/FP64 reference before accepting any speedup.

### 3.1 llama.cpp decode comparison protocol

`scripts/compare_llama_bench.ps1` implements the acceptance protocol used for the
K-quant decode work. It requires a release build of `jxvgpu` and a llama.cpp
`llama-cli` binary, and runs both engines against the same GGUF files.

Protocol:
- Fixed prompt `Once upon a time`, `temperature 0`, `seed 42`, 8 threads, 32 generated tokens, EOS ignored.
- One warm-up run per engine, then the median of N measured runs (default 5).
- Model pages are preloaded before every run so mmap page faults are not timed and neither engine benefits from the other's page-cache warming.
- JX-VGPU and llama.cpp runs are interleaved (alternating which engine runs first) so thermal drift and noisy-neighbour effects hit both engines equally.
- Decode gate: `JX tok/s ÷ llama.cpp tok/s ≥ 1.10` on every model. Prefill throughput is reported separately (target ≥ 1.0x, not a gate).
- The paired-ratio median (per-run JX/llama ratios, then median) is printed alongside the ratio-of-medians to expose run-to-run noise.

```powershell
# Full gate run (default models, 5 runs)
pwsh -NoLogo -NoProfile -File scripts/compare_llama_bench.ps1

# Quick measurement without failing the shell on a missed gate
pwsh -NoLogo -NoProfile -File scripts/compare_llama_bench.ps1 -Runs 3 -NoGate

# Single model / custom binaries
pwsh -NoLogo -NoProfile -File scripts/compare_llama_bench.ps1 -Models 'models\qwen2.5-7b-instruct-q3_k_m.gguf' -JxExe target\release\jxvgpu.exe -LlamaExe "$env:TEMP\llama.cpp\build\bin\Release\llama-cli.exe"
```

Because CPU inference on a shared host is bandwidth-bound and noisy, judge results by the interleaved paired medians across repeated invocations rather than a single absolute number.

### 3.2 ARM64 NEON benchmark vs llama.cpp

The `linux-arm64` CI job in `.github/workflows/ci.yml` runs the same
`benchmarks/benchmark_guard.py` protocol on a native `aarch64` runner
(`ubuntu-24.04-arm`) to measure the NEON kernels in
`cpp/kernels/kernels_neon.cpp` against `llama.cpp`:

- It builds the release CLI, downloads the pinned TinyLlama Q4_0 model (SHA-256 verified),
  and tries to download the pinned, SHA-256-verified `llama.cpp b13435` Linux ARM64
  `llama-completion` binary. If that binary is unavailable, only the recorded-baseline
  self-regression floors run.
- It runs `benchmark_guard.py` with the fixed protocol (prompt, 48 tokens, ctx 256,
  2 threads, 5 interleaved runs) and uploads the JSON and Markdown reports as the
  `benchmark-guard-arm64-report` artifact.
- The JSON report records `selected_isa` and host details, so the run shows whether the
  NEON path was selected on the ARM64 runner.

For a manual run on real ARM64 hardware (for example a bare-metal ARM server or
Apple/ARMv8.2+ machine with the `vdotq_s32` fast path), use the same commands:

```bash
cargo build --release -p jxvgpu-cli
python3 benchmarks/benchmark_guard.py \
  --jxvgpu target/release/jxvgpu \
  --model /path/to/tinyllama-q4_0.gguf \
  --llama-completion /path/to/llama-completion \
  --baseline benchmarks/baselines.json \
  --out-json benchmark-guard-arm64.json \
  --out-md benchmark-guard-arm64.md
```

See [PERFORMANCE.md](PERFORMANCE.md) for the measured Phase 3–5 reference numbers recorded on the Xeon Platinum 8259CL host.
