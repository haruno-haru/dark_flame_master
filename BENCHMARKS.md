# Benchmarks

All measurements below were collected on an **Apple Silicon host** (12-core CPU, 12-core GPU, 24 GB unified memory, macOS) using `EMLX 0.6.0` (`libmlx 0.32.4`), `Nx 1.1.0`, `Elixir 1.20.4` / `OTP 29`, and `Mojo 1.4.0.dev2026121305` (`MAX 27.1.0.dev2026121305`).

All GPU timings keep inputs and weights device-resident (`EMLX.Backend` vs `DarkFlameMaster.Backend`) with strict per-iteration synchronization, unless marked `+D2H` (full host `Nx.BinaryBackend` round-trip). Every workload is verified numerically against `EMLX` (`f32` GPU MatMul uses hardware TF32 by default, which accounts for the larger `1.2e-1` max error on the 1024x1024 MatMul row; pass `allow_tf32: false` for strict IEEE-754 `f32`).

## Core Kernels (`benchmarks/vs_emlx.exs`)

| Workload | EMLX CPU | DFM CPU | EMLX GPU | DFM GPU | EMLX + D2H | DFM + D2H | Max Err |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fused GELU (4M f32) | 1.11 ms | 0.44 ms | 0.40 ms | 0.39 ms | 0.78 ms | 0.88 ms | 4.8e-7 |
| Fused 8-op Chain (4M f32) | 1.08 ms | 1.37 ms | 0.78 ms | 0.63 ms | 1.84 ms | 1.25 ms | 1.5e-6 |
| Softmax (512x1024) | 0.35 ms | 1.38 ms | 0.37 ms | 0.17 ms | 0.29 ms | 0.25 ms | 3.4e-8 |
| RMSNorm (512x1024) | 0.31 ms | 0.43 ms | 0.25 ms | 0.21 ms | 0.31 ms | 0.24 ms | 3.3e-6 |
| MatMul (1024x1024) | 0.94 ms | 1.01 ms | 0.29 ms | 0.43 ms | 0.71 ms | 0.56 ms | 1.2e-1 |
| MLP + Softmax (256x1024) | 0.56 ms | 0.86 ms | 0.50 ms | 0.34 ms | 0.54 ms | 0.34 ms | 1.1e-3 |

## Production Workloads (`benchmarks/production_vs_emlx.exs`)

| Production Workload | GFLOPs | EMLX GPU | DFM GPU | EMLX TF/s | DFM TF/s | DFM / EMLX | Mean Err | Max Err |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Llama-3 Block (512x2048, 16h) | 54.8 | 6.03 ms | 7.76 ms | 9.09 | 7.06 | 0.78x | 2.0e-4 | 2.1e-3 |
| 6-Layer Llama Stack (256x1024) | 41.1 | 5.45 ms | 4.72 ms | 7.54 | 8.69 | 1.15x | 1.3e-3 | 8.2e-3 |
| 4-Layer Deep GCN (2048x1024) | 51.5 | 4.95 ms | 6.03 ms | 10.42 | 8.54 | 0.82x | 1.2e-4 | 1.4e-3 |
| 16K Retrieval + Softmax (512x16384) | 25.8 | 4.03 ms | 4.16 ms | 6.40 | 6.19 | 0.97x | 1.5e-11 | 6.5e-9 |
| Causal SDPA (32h x 1024 x 128) | 17.2 | 10.34 ms | 7.41 ms | 1.66 | 2.32 | 1.40x | 7.8e-6 | 8.3e-4 |
| Custom Mojo Q/K RoPE (512x16x128) | - | 0.94 ms | 0.32 ms | - | - | 2.90x | 6.3e-9 | 2.4e-7 |
| Llama-3 + Custom RoPE (512x2048) | 54.8 | 7.53 ms | 7.58 ms | 7.27 | 7.23 | 0.99x | 2.1e-4 | 2.1e-3 |

## Symbolic Dynamic Dimensions & Serving (`benchmarks/dynamic_vs_static_vs_emlx.exs`)

### Llama-3 Block (D=2048, FFN=5632, 16h x 128)

One dynamic compilation (`13.2 s` cold build) serves all sequence lengths with zero recompilations:

| Seq Len | EMLX GPU | DFM Static | DFM Dynamic | DFM JIT | Dyn / EMLX | JIT / EMLX | Dyn / Static | Mean Err | Max Err |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S=1 | 1.719 ms | 1.769 ms | 1.593 ms | 1.605 ms | 1.08x | 1.07x | 1.11x | 3.6e-4 | 1.5e-3 |
| S=17 | 1.892 ms | 1.752 ms | 1.525 ms | 1.545 ms | 1.24x | 1.22x | 1.15x | 3.7e-4 | 2.6e-3 |
| S=64 | 1.868 ms | 1.688 ms | 1.594 ms | 1.595 ms | 1.17x | 1.17x | 1.06x | 3.4e-4 | 2.3e-3 |
| S=129 | 3.162 ms | 2.684 ms | 2.678 ms | 2.707 ms | 1.18x | 1.17x | 1.00x | 3.1e-4 | 2.1e-3 |
| S=512 | 5.874 ms | 7.157 ms | 7.418 ms | 7.387 ms | 0.79x | 0.80x | 0.96x | 2.5e-4 | 2.3e-3 |

### Variable-Length Serving Stream (30 Unseen Sequence Lengths in `[1..512]`)

| Mode | Total Time (30 requests) | Avg / Request | Relative Speed |
| --- | ---: | ---: | --- |
| EMLX (30 unseen shapes, cold Nx trace) | 120.952 ms | 4.032 ms | 1.00x |
| EMLX (30 shapes, warm Nx cache) | 97.907 ms | 3.264 ms | 1.24x |
| DFM Dynamic `compile/3` (0 retraces) | 112.391 ms | 3.746 ms | 1.08x vs cold EMLX (0.87x vs warm) |
| DFM Dynamic `jit/2` (0 retraces) | 106.497 ms | 3.550 ms | 1.14x vs cold EMLX (0.92x vs warm) |

### Llama-3 Block + Custom Mojo `fused_rope_qk` + FlashAttention

| Seq Len | EMLX GPU (fallback) | DFM Dyn + RoPE | Speedup | Mean Err | Max Err |
| --- | ---: | ---: | ---: | ---: | ---: |
| S=1 | 2.798 ms | 1.720 ms | 1.63x | 3.5e-4 | 1.7e-3 |
| S=17 | 1.780 ms | 1.597 ms | 1.11x | 3.7e-4 | 2.3e-3 |
| S=129 | 2.927 ms | 2.752 ms | 1.06x | 3.1e-4 | 2.5e-3 |
| S=512 | 5.971 ms | 8.036 ms | 0.74x | 2.5e-4 | 2.2e-3 |

### Dense GCN Layer (D=1024, Dynamic M & K MatMul + Epilogue + RMSNorm)

| Nodes N | EMLX GPU | DFM Dynamic | DFM JIT | Dyn / EMLX | Mean Err | Max Err |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| N=64 | 0.444 ms | 0.321 ms | 0.259 ms | 1.39x | 1.9e-8 | 4.8e-7 |
| N=257 | 0.587 ms | 0.349 ms | 0.240 ms | 1.68x | 1.7e-8 | 7.2e-7 |
| N=512 | 0.411 ms | 0.312 ms | 0.318 ms | 1.32x | 1.8e-8 | 9.5e-7 |
| N=1024 | 0.653 ms | 0.612 ms | 0.623 ms | 1.07x | 1.6e-8 | 7.2e-7 |
| N=2048 | 1.438 ms | 1.527 ms | 1.536 ms | 0.94x | 1.6e-8 | 9.5e-7 |

## Linux CPU Benchmarks (x86_64 AVX-512 & ARM64)

Measured with `DFM_CPU_SCHEDULING=auto` on Linux (`Mojo 1.2.0` / `MAX 26.7.0`, median wall time including host binary transfer):

| Workload | 16C x86_64 AVX-512 | 12C ARMv9 (8P+4E, auto 8P) | 8C ARMv8.2 (4P+4E) | 4C Cortex-A76 (16 KiB) |
| --- | ---: | ---: | ---: | ---: |
| GELU (4M f32) | 0.277 ms | 1.865 ms | 4.817 ms | 4.108 ms |
| 5-op Fused Chain (64K f32) | 0.074 ms | 0.271 ms | 1.340 ms | 0.391 ms |
| RMSNorm (512x1024 f32) | 0.467 ms | 0.549 ms | 1.616 ms | 0.761 ms |
| Softmax (512x1024 f32) | 0.284 ms | 0.800 ms | 1.925 ms | 1.068 ms |
| MatMul 1024x1024 (f32) | 1.787 ms (1202 GFLOPS) | 14.76 ms (146 GFLOPS) | 38.52 ms (55.8 GFLOPS) | 28.11 ms (76.4 GFLOPS) |
| MatMul 1024x1024 (f16) | 1.830 ms (1174 GFLOPS) | 13.70 ms (157 GFLOPS) | 35.55 ms (60.4 GFLOPS) | 33.04 ms (65.0 GFLOPS) |
| MatMul 1024x1024 (bf16) | 1.949 ms (1102 GFLOPS) | 4.153 ms (517 GFLOPS) | 35.54 ms (60.4 GFLOPS) | 25.41 ms (84.5 GFLOPS) |
| W4A16 Decode (1x2048x2048) | 0.269 ms | 0.948 ms | 1.638 ms | 0.867 ms |
| W4A16 Prefill (32x2048x2048) | 0.560 ms (479 GFLOPS) | 2.769 ms (96.9 GFLOPS) | 5.476 ms (49.0 GFLOPS) | 3.906 ms (68.7 GFLOPS) |
| W8A16 Decode (1x2048x2048) | 0.270 ms | 0.646 ms | 2.118 ms | 0.916 ms |
| W8A16 Prefill (32x2048x2048) | 0.534 ms (503 GFLOPS) | 2.342 ms (115 GFLOPS) | 6.954 ms (38.6 GFLOPS) | 3.996 ms (67.2 GFLOPS) |
| Conv2D 1x64x56x56 3x3 (f32) | 0.642 ms (360 GFLOPS) | 8.531 ms (27.1 GFLOPS) | 11.19 ms (20.7 GFLOPS) | 13.25 ms (17.5 GFLOPS) |
| Conv2D 1x64x56x56 3x3 (f16) | 0.567 ms (408 GFLOPS) | - | - | - |
| Transpose 64x64x1024 -> 0,2,1 | 0.604 ms | - | - | - |
| Reduce Sum All (4M f32) | 0.268 ms | - | - | - |

## NVIDIA CUDA GPU Benchmarks (L4 `sm_89` & RTX PRO 6000 Blackwell `sm_120a`)

Measured on Linux `x86_64` (`Mojo 1.2.0` / `MAX 26.7.0`, NVIDIA Driver `580.82.07`, device-resident `DarkFlameMaster.Backend` inputs with strict per-iteration `DarkFlameMaster.GPU.sync/0`):

| Workload | NVIDIA L4 (`sm_89`, 24 GB GDDR6) | RTX PRO 6000 Blackwell (`sm_120a`, 96 GB GDDR7) |
| --- | ---: | ---: |
| Fused GELU (4M f32) | 0.128 ms (262.1 GB/s) | 0.030 ms (1118.5 GB/s) |
| Fused 8-op Chain (4M f32) | 0.116 ms (289.3 GB/s) | 0.031 ms (1082.4 GB/s) |
| Fused GELU (64M f32, 512 MB RW) | - | 0.430 ms (1248.5 GB/s) |
| Softmax (512x1024 f32) | 0.041 ms (102.3 GB/s) | 0.026 ms (161.3 GB/s) |
| RMSNorm (512x1024 f32) | 0.039 ms (107.5 GB/s) | 0.027 ms (155.3 GB/s) |
| MatMul 2048x2048 (f32 TF32) | 0.657 ms (26.15 TFLOPS) | 0.146 ms (117.67 TFLOPS) |
| MatMul 2048x2048 (f32 strict IEEE) | 1.512 ms (11.36 TFLOPS) | 0.318 ms (54.02 TFLOPS) |
| MatMul 2048x2048 (f16) | 0.409 ms (42.00 TFLOPS) | 0.102 ms (168.43 TFLOPS) |
| MatMul 2048x2048 (bf16) | 0.288 ms (59.65 TFLOPS) | 0.086 ms (199.77 TFLOPS) |
| MatMul 2048x2048 (f8_e4m3fn NN) | 0.232 ms (74.05 TFLOPS) | 0.077 ms (223.12 TFLOPS) |
| MatMul 2048x2048 (f8_e4m3fn NT) | - | 0.075 ms (229.06 TFLOPS) |
| MatMul 2048x2048 (f8 E5M2 NN) | 0.564 ms (30.46 TFLOPS) | 0.129 ms (133.18 TFLOPS) |
| MatMul 4096x4096 (f32 TF32) | - | 0.844 ms (162.84 TFLOPS) |
| MatMul 4096x4096 (f32 strict IEEE) | - | 1.947 ms (70.59 TFLOPS) |
| MatMul 4096x4096 (f16) | 2.451 ms (56.07 TFLOPS) | 0.422 ms (325.68 TFLOPS) |
| MatMul 4096x4096 (bf16) | 1.911 ms (71.92 TFLOPS) | 0.416 ms (330.38 TFLOPS) |
| MatMul 4096x4096 (f8_e4m3fn NN) | 1.370 ms (100.32 TFLOPS) | 0.274 ms (501.60 TFLOPS) |
| MatMul 4096x4096 (f8_e4m3fn NT) | - | 0.255 ms (538.98 TFLOPS) |
| Conv2D 1x64x56x56 3x3 (f32, cuDNN-free) | 0.270 ms (0.86 TFLOPS) | 0.060 ms (3.85 TFLOPS) |
| Conv2D 1x64x56x56 3x3 (f16, cuDNN-free) | 0.212 ms (1.09 TFLOPS) | 0.063 ms (3.67 TFLOPS) |
| Causal SDPA (32h x 1024 x 128 f16) | 0.457 ms (18.80 TFLOPS) | 0.159 ms (54.02 TFLOPS) |
| Split-K FlashDecode (32h x 1 x 2048 x 128 f16) | 0.087 ms (385.7 GB/s) | 0.047 ms (713.9 GB/s) |
| W4A16 Decode (1x4096x4096 f16) | 0.083 ms (113.7 GB/s) | 0.036 ms (262.1 GB/s) |
| W4A16 Prefill (64x4096x4096 f16) | 0.948 ms (2.27 TFLOPS) | 0.261 ms (8.23 TFLOPS) |
| W8A16 Decode (1x4096x4096 f16) | 0.097 ms (183.8 GB/s) | 0.038 ms (469.1 GB/s) |
| W8A16 Prefill (64x4096x4096 f16) | 1.121 ms (1.92 TFLOPS) | 0.309 ms (6.95 TFLOPS) |

## NVIDIA A100-SXM4-80GB (`sm_80`): `DarkFlameMaster` vs `EXLA 1.1.0` (`benchmarks/vs_exla.exs`)

Measured head-to-head on an **NVIDIA A100-SXM4-80GB** (`sm_80`, 80 GB HBM2e, Linux `x86_64`, Driver `580.82.07`, `Mojo 1.2.0` / `MAX 26.7.0`, `EXLA 1.1.0` / `XLA 0.11.0`, `Elixir 1.20.1` / `OTP 28`). Both backends execute on identical device-resident random inputs with pipelined steady-state GPU latency and end-of-batch stream synchronization (EXLA uses a 1-element scalar read to avoid PJRT full-tensor D2H transfer; `strict IEEE` rows compare `allow_tf32: false` against EXLA `precision: :highest`). Every output tensor is compared element-by-element against `EXLA`:

| Workload | EXLA GPU | DFM GPU | DFM / EXLA | DFM Metric | Mean Err | Max Err |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fused GELU (4M f32) | 0.217 ms | 0.037 ms | 5.80x | 897.2 GB/s | 1.2e-6 | 5.6e-6 |
| Fused GELU (64M f32, 512 MB) | 0.655 ms | 0.405 ms | 1.62x | 1,326.3 GB/s | 1.2e-6 | 5.6e-6 |
| Fused 8-op Chain (4M f32) | 0.274 ms | 0.049 ms | 5.61x | 1,031.4 GB/s | 3.2e-7 | 1.7e-5 |
| Softmax (512x1024 f32) | 0.249 ms | 0.024 ms | 10.40x | 174.8 GB/s | 7.1e-11 | 7.5e-9 |
| RMSNorm (512x1024 f32) | 0.220 ms | 0.022 ms | 9.98x | 190.4 GB/s | 1.1e-8 | 9.5e-7 |
| MatMul 2048x2048 (f32 TF32) | 0.534 ms | 0.305 ms | 1.75x | 56.27 TFLOPS | 7.8e-5 | 5.0e-4 |
| MatMul 2048x2048 (f32 strict IEEE) | 1.595 ms | 1.246 ms | 1.28x | 13.79 TFLOPS | 0.0e+0 | 0.0e+0 |
| MatMul 2048x2048 (f16) | 0.422 ms | 0.136 ms | 3.11x | 126.51 TFLOPS | 0.0e+0 | 0.0e+0 |
| MatMul 2048x2048 (bf16) | 0.428 ms | 0.125 ms | 3.43x | 137.66 TFLOPS | 1.1e-4 | 3.9e-3 |
| MatMul 2048x2048 (f8_e4m3fn NN) | 0.519 ms | 0.224 ms | 2.31x | 76.58 TFLOPS | 0.0e+0 | 0.0e+0 |
| MatMul 2048x2048 (f8_e4m3fn NT) | 0.514 ms | 0.223 ms | 2.31x | 77.06 TFLOPS | 0.0e+0 | 0.0e+0 |
| MatMul 4096x4096 (f32 TF32) | 1.373 ms | 1.470 ms | 0.93x | 93.49 TFLOPS | 1.1e-4 | 7.7e-4 |
| MatMul 4096x4096 (f32 strict IEEE) | 7.815 ms | 7.379 ms | 1.06x | 18.63 TFLOPS | 0.0e+0 | 0.0e+0 |
| MatMul 4096x4096 (f16) | 0.910 ms | 0.601 ms | 1.52x | 228.76 TFLOPS | 0.0e+0 | 0.0e+0 |
| MatMul 4096x4096 (bf16) | 0.888 ms | 0.561 ms | 1.58x | 244.99 TFLOPS | 0.0e+0 | 0.0e+0 |
| MatMul 4096x4096 (f8_e4m3fn NN) | 1.259 ms | 0.945 ms | 1.33x | 145.49 TFLOPS | 0.0e+0 | 0.0e+0 |
| MatMul 4096x4096 (f8_e4m3fn NT) | 1.091 ms | 0.789 ms | 1.38x | 174.24 TFLOPS | 1.6e-5 | 6.3e-2 |
| Conv2D 1x64x56x56 3x3 (f32, cuDNN-free) | 0.297 ms | 0.088 ms | 3.37x | 2.62 TFLOPS | 0.0e+0 | 0.0e+0 |
| Conv2D 1x64x56x56 3x3 (f16, cuDNN-free) | 0.275 ms | 0.089 ms | 3.07x | 2.58 TFLOPS | 3.8e-7 | 2.0e-3 |
| Causal SDPA (32h x 1024 x 128 f16) | 0.662 ms | 0.280 ms | 2.36x | 30.69 TFLOPS | 3.7e-6 | 2.4e-4 |
| Split-K FlashDecode (32h x 1 x 2048 x 128 f16) | 0.297 ms | 0.077 ms | 3.86x | 436.3 GB/s | 1.5e-6 | 1.5e-5 |
| MLP + Softmax (256x1024 f32) | 0.324 ms | 0.155 ms | 2.09x | - | 5.4e-6 | 6.5e-4 |

Standalone A100 quantized GEMM timings (device-resident, strict per-iteration sync): W4A16 Decode `1x4096x4096` `0.074 ms` (`127.5 GB/s`), W4A16 Prefill `64x4096x4096` `0.509 ms` (`4.22 TFLOPS`), W8A16 Decode `1x4096x4096` `0.066 ms` (`270.1 GB/s`), W8A16 Prefill `64x4096x4096` `0.589 ms` (`3.65 TFLOPS`).

## NVIDIA RTX PRO 6000 Blackwell (`sm_120a`): `DarkFlameMaster` vs `EXLA 1.1.0` (`benchmarks/vs_exla.exs`)

Measured head-to-head on an **NVIDIA RTX PRO 6000 Blackwell Server Edition** (`sm_120a`, 96 GB GDDR7, Linux `x86_64`, Driver `580.82.07`, CUDA `13.0` / cuDNN `9.29.0`, `Mojo 1.2.0` / `MAX 26.7.0`, `EXLA 1.1.0` / `XLA 0.11.0`, `Elixir 1.18.4` / `OTP 27.3.4`) using the same pipelined steady-state methodology and element-by-element verification against `EXLA`:

| Workload | EXLA GPU | DFM GPU | DFM / EXLA | DFM Metric | Mean Err | Max Err |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fused GELU (4M f32) | 0.075 ms | 0.017 ms | 4.42x | 1,973.8 GB/s | 1.2e-6 | 5.6e-6 |
| Fused GELU (64M f32, 512 MB) | 0.464 ms | 0.398 ms | 1.17x | 1,349.4 GB/s | 1.2e-6 | 5.6e-6 |
| Fused 8-op Chain (4M f32) | 0.076 ms | 0.017 ms | 4.56x | 3,026.0 GB/s | 3.2e-7 | 1.7e-5 |
| Softmax (512x1024 f32) | 0.061 ms | 0.013 ms | 4.64x | 320.8 GB/s | 7.0e-11 | 7.5e-9 |
| RMSNorm (512x1024 f32) | 0.064 ms | 0.015 ms | 4.35x | 286.3 GB/s | 1.1e-8 | 9.5e-7 |
| MatMul 2048x2048 (f32 TF32) | 0.219 ms | 0.132 ms | 1.67x | 130.65 TFLOPS | 7.9e-5 | 5.0e-4 |
| MatMul 2048x2048 (f32 strict IEEE) | 0.367 ms | 0.300 ms | 1.22x | 57.20 TFLOPS | 0.0e+0 | 0.0e+0 |
| MatMul 2048x2048 (f16) | 0.148 ms | 0.092 ms | 1.62x | 187.31 TFLOPS | 0.0e+0 | 0.0e+0 |
| MatMul 2048x2048 (bf16) | 0.146 ms | 0.073 ms | 2.00x | 234.95 TFLOPS | 1.5e-4 | 3.9e-3 |
| MatMul 2048x2048 (f8_e4m3fn NN) | 0.118 ms | 0.067 ms | 1.76x | 256.42 TFLOPS | 3.2e-5 | 3.1e-2 |
| MatMul 2048x2048 (f8_e4m3fn NT) | 0.115 ms | 0.063 ms | 1.83x | 272.48 TFLOPS | 3.1e-5 | 3.1e-2 |
| MatMul 4096x4096 (f32 TF32) | 0.857 ms | 0.828 ms | 1.03x | 165.92 TFLOPS | 1.1e-4 | 7.7e-4 |
| MatMul 4096x4096 (f32 strict IEEE) | 2.024 ms | 1.897 ms | 1.07x | 72.45 TFLOPS | 0.0e+0 | 0.0e+0 |
| MatMul 4096x4096 (f16) | 0.530 ms | 0.403 ms | 1.32x | 341.41 TFLOPS | 0.0e+0 | 0.0e+0 |
| MatMul 4096x4096 (bf16) | 0.469 ms | 0.396 ms | 1.19x | 347.28 TFLOPS | 0.0e+0 | 0.0e+0 |
| MatMul 4096x4096 (f8_e4m3fn NN) | 0.354 ms | 0.260 ms | 1.36x | 528.81 TFLOPS | 4.5e-5 | 6.3e-2 |
| MatMul 4096x4096 (f8_e4m3fn NT) | 0.317 ms | 0.242 ms | 1.31x | 568.40 TFLOPS | 4.5e-5 | 6.3e-2 |
| Conv2D 1x64x56x56 3x3 (f32, cuDNN-free) | 0.107 ms | 0.045 ms | 2.38x | 5.16 TFLOPS | 2.3e-6 | 3.7e-4 |
| Conv2D 1x64x56x56 3x3 (f16, cuDNN-free) | 0.084 ms | 0.048 ms | 1.74x | 4.79 TFLOPS | 0.0e+0 | 0.0e+0 |
| Causal SDPA (32h x 1024 x 128 f16) | 0.231 ms | 0.145 ms | 1.59x | 59.13 TFLOPS | 3.7e-6 | 2.4e-4 |
| Split-K FlashDecode (32h x 1 x 2048 x 128 f16) | 0.083 ms | 0.034 ms | 2.43x | 977.3 GB/s | 1.5e-6 | 1.5e-5 |
| MLP + Softmax (256x1024 f32) | 0.092 ms | 0.103 ms | 0.89x | - | 5.4e-6 | 6.7e-4 |

## Reproducing

```sh
elixir benchmarks/vs_emlx.exs
elixir benchmarks/vs_exla.exs
elixir benchmarks/production_vs_emlx.exs
elixir benchmarks/dynamic_vs_static_vs_emlx.exs
```
