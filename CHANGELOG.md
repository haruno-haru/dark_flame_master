# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Multi-GPU device enumeration (`DarkFlameMaster.gpu_devices/0`, `DarkFlameMaster.gpu_device_count/0`), per-device runtime contexts, and explicit `device_id` selection across compiler options, `DarkFlameMaster.Backend`, and `DarkFlameMaster.GPU`.
- Native FP8 (`:f8_e4m3fn` and `:f8` E5M2) dtype support across CPU SIMD and GPU kernels with Float32 accumulation and exact IEEE E5M2 infinity/NaN preservation.
- Complex (`:c64` on CPU/GPU and `:c128` on CPU and non-Metal GPUs) dtype support across elementwise arithmetic, transcendentals, reductions, dot/conv, data movement, control flow, and `Nx.Random.uniform`.
- Native CPU and GPU 1D/2D/real FFT kernels (`Nx.fft`, `Nx.ifft`, `Nx.fft2`, `Nx.ifft2`, `Nx.rfft`, `Nx.irfft`) using shared-memory Radix-2, global-memory Radix-2, Bluestein Chirp-Z, and parallel DFT.
- Native single-kernel CPU and GPU `Nx.LinAlg.eigh` (real symmetric and complex Hermitian) and `Nx.LinAlg.svd` (real rectangular/square, full and reduced), unlocking fast GPU execution for `matrix_rank`, `pinv`, and `least_squares`.
- Apache-2.0 `LICENSE`, `ex_doc` documentation configuration, and `CHANGELOG.md`.
- Precompiled NIF distribution configuration via `cc_precompiler` (OTP NIF 2.16 baseline) and GitHub Actions CI/precompile workflows.
- Apple A-series and unrecognized Apple Silicon GPU fallback accelerator resolution (`Apple A->M` mapping, direct Metal 8x8 matmul, and `mha_gpu_naive` attention dispatch).
- Structured `config :dark_flame_master, mojo_sigils: [...]` compile-time checking configuration (`:check`, `:on_error`, `:on_missing_mojo`, `:prelude`, `:cache`) and `DFM_CHECK_MOJO` override.

### Fixed

- Reject legacy calendar-versioned Mojo releases (such as `25.x` installed under macOS default Python 3.9) with actionable Python 3.10-3.14 install instructions.
- Precompile GPU kernels on AMD ROCm/HIP during `dfm_gpu_init` and synchronize lazy HIP module loads, async mid-flight compilation, and fresh HIP allocations.
- Consolidate in-memory runtime and kernel caches under supervised `:protected` ETS tables owned by the runtime coordinator, link `DarkFlameMaster.GPU.isolated/1` workers via `Task.async/1`, and eliminate process-dictionary and global env mutations.

## [0.1.0] - 2026-12-13

### Added

- AOT Mojo 1.2 `Nx.Defn.Compiler` and dual-device `Nx.Backend` (`:cpu` and `:gpu`) backed by a minimal C NIF (`c_src/dfm_nif.c`).
- Graph lowering, view-alias elision, elementwise fusion, fused MatMul epilogues, shared-memory `RMSNorm` and `Softmax`, and automatic `FlashAttention` fusion.
- Symbolic dynamic dimension engine (`DarkFlameMaster.dyn/3`, `DarkFlameMaster.compile/3`, `DarkFlameMaster.jit/2`, `DarkFlameMaster.jit_apply/3`).
- Inline custom Mojo kernels inside `Nx.defn` via `mojo_kernel/2` and the `~MOJO` sigil (`c`/`g`/`cg` compile-time checks with Elixir `file:line` error mapping).
- Portable relative-rpath shared library builds (`@loader_path` / `$ORIGIN` plus staged Mojo runtime libraries) and `mix dfm.compile` AOT precompilation into `priv/dfm_kernels`.
- Reference-counted GPU memory pool, scratch arena, VRAM limits, and BEAM OOM garbage-collection recovery (`DarkFlameMaster.GPU`).
