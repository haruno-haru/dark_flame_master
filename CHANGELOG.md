# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-17

### Added

- AOT Mojo 1.2 `Nx.Defn.Compiler` and dual-device `Nx.Backend` (`:cpu` and `:gpu`) with shape-polymorphic cached eager kernels and a minimal C NIF (`c_src/dfm_nif.c`).
- Graph lowering, view-alias elision, multi-output elementwise stage fusion, scalar constant-slice folding, fused MatMul epilogues, shared-memory `RMSNorm`, and 2D/3D/4D/5D masked `Softmax` (including mixed-precision `f32` softmax with fused `f16`/`bf16` output cast).
- Automatic 3D/4D/5D `FlashAttention` fusion with GQA/MQA `repeat_kv` absorption (BHSD and BSHD orderings), zero-transpose `BSHD` dispatch, chunked prefill causal masks, and direct-layout register-resident Split-K `FlashDecoding` with KV-cache valid masks.
- Group-wise W4A16 and W8A16 quantization (`DarkFlameMaster.Quantization`, `DarkFlameMaster.QuantizedWeight` `Nx.Container`) with MLX-compatible LSB-first `u32` packing, automatic `dequantize |> dot` fusion, register-resident width-4 GPU GEMV decode, and N-chunked prefill with hardware MatMul.
- Hardware `f16` and `bf16` fast paths across GPU kernels and parallel multi-core CPU MatMul/BMM, GPU 2D Conv (`im2col` + hardware GEMM), shared-memory tiled GPU Transpose, RHS transpose absorption, and `:allow_tf32` toggle for strict IEEE-754 `f32` MatMul.
- Native FP8 (`:f8_e4m3fn` and `:f8` E5M2) dtype and GEMM support with Float32 accumulation and exact IEEE E5M2 infinity/NaN preservation.
- Complex (`:c64` on CPU/GPU and `:c128` on CPU and non-Metal GPUs) dtype support across elementwise arithmetic, transcendentals, reductions, dot/conv, data movement, control flow, and `Nx.Random.uniform`.
- Native CPU and GPU 1D/2D/real FFT kernels (`Nx.fft`, `Nx.ifft`, `Nx.fft2`, `Nx.ifft2`, `Nx.rfft`, `Nx.irfft`) and native single-kernel `Nx.LinAlg.eigh` and `Nx.LinAlg.svd`.
- Symbolic dynamic dimension engine (`DarkFlameMaster.dyn/3`, `DarkFlameMaster.compile/3`, `DarkFlameMaster.jit/2`, `DarkFlameMaster.jit_apply/3`), including dynamic shapes across `conv`, `fft`, `eigh`/`svd`, and `cond`/`while` control flow.
- Multi-GPU device enumeration (`DarkFlameMaster.GPU.devices/1`, `DarkFlameMaster.GPU.device_count/1`), per-device runtime contexts with configurable `:gpu_memory_mode` / `DFM_GPU_MEMORY_MODE` (`:auto | :discrete | :unified`), explicit `device_id` selection (cross-device validation verified; physical multi-GPU `device_id >= 1` pending multi-GPU hardware testing), reference-counted GPU memory pool, scratch arena, VRAM limits, and BEAM OOM GC recovery (`DarkFlameMaster.GPU`).
- Inline custom Mojo kernels inside `Nx.defn` via `mojo_kernel/2` and the `~MOJO` sigil (`c`/`g` compile-time checks with Elixir `file:line` error mapping, `config :dark_flame_master, mojo_sigils: [...]`, and `DFM_CHECK_MOJO`).
- Portable relative-rpath shared library builds (`@loader_path` / `$ORIGIN` plus staged Mojo runtime libraries), environment-isolated user-private caching with write-once hard-link publishing, process-lifetime Mojo runtime preloading/locking, `mix dfm.compile` AOT precompilation with portable CPU baselines and `manifest.etf` v2 ABI validation, and offline `mix dfm.cache.prune`.
- Apple Silicon fallback accelerator resolution, vectorized fallback `im2col`, NVIDIA CUDA GPU support (Ada Lovelace `sm_89` and Blackwell `sm_120`/`sm_121` cuBLASLt FP8 Tensor Core dispatch with `a`-suffixed target matching, `vendor_blas.matmul[use_tf32=False]` strict IEEE-754 `f32`, and cuDNN-free pure-Mojo vectorized `im2col` + `matmul` Conv2D), and AMD ROCm/HIP GPU support (vendor-prefixed `_accelerator_arch()` dispatch, pure-Mojo vectorized `im2col` + `matmul` Conv2D without `libMIOpen.so`, RDNA 2 `gfx10` `f16`/`bf16`/batched GEMM and `bf16` FlashAttention paths, HIP synchronization and warmup, native KFD memory mode selection, and isolated CPU runtime compilation on Linux ROCm hosts).
- Precompiled NIF distribution configuration via `cc_precompiler` (OTP NIF 2.16 / `glibc 2.31` baseline with 64 KiB `PT_LOAD` alignment verification), GitHub Actions CI/precompile workflows, Apache-2.0 `LICENSE`, and `ex_doc` documentation.
- Persistent dynamic work-stealing CPU worker pool in the C NIF (`DFM_NIF_STATE_ABI` v5), heterogeneous performance-core and cgroup-aware CPU scheduling/affinity via `silico_cpu` (`:cpu_scheduling` / `DFM_CPU_SCHEDULING` with Linux `pthread_setaffinity_np` and macOS `QOS_CLASS_USER_INITIATED`), parallel CPU Conv2D (`im2col` + `matmul` + parallel general fallback), cache-blocked parallel CPU Transpose, parallel CPU reductions/casts and multi-stage SIMD elementwise stages, ARMv8.6+ `bfmmla` `bf16` CPU GEMM, L1-fused 4x4 FMA quantized CPU prefill and 4-row SIMD decode, unified `target_cpu: "native"` normalization, offline AOT CPU ISA feature validation in `manifest.etf` (cold-release safe), zero-wake Linux unified-memory CUDA GPU `:auto` detection via `silico_gpu`, and 64 KiB ELF `PT_LOAD` page-size alignment on Linux `aarch64` for portable 4K/16K/64K kernel execution (rebuilds existing Linux `aarch64` caches).

[0.1.0]: https://github.com/haruno-haru/dark_flame_master/releases/tag/v0.1.0
