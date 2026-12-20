# DarkFlameMaster

An AOT Mojo compiler and CPU/GPU backend for Elixir's Nx.

DarkFlameMaster lowers `Nx.defn` graphs into fused Mojo kernels, compiles them ahead of time into self-contained native shared libraries, and runs them zero-copy through a small C NIF across multi-core CPUs, Apple Silicon Metal, NVIDIA CUDA, and AMD ROCm.

```text
Nx.defn -> Fusion -> Mojo -> Native Shared Lib -> C NIF
```

- Works as a drop-in `Nx.Defn.Compiler` and eager CPU/GPU `Nx.Backend`, with dedicated per-stream GPU worker threads (zero BEAM `DirtyIo` starvation; up to 8 concurrent CUDA streams) and `Nx.donatable/1` zero-allocation GPU buffer donation.
- Automatically fuses elementwise chains, matmul epilogues, RMSNorm, LayerNorm, 1-pass Cross-Entropy, RoPE, Split-SwiGLU/GeGLU/ReGLU, masked softmax, FlashAttention with GQA and single-launch Split-K FlashDecode, W4A16/W8A16 quantized matmuls, and 3D stacked MoE `Quantization.gather_matmul/4`.
- Compiles symbolic dynamic shapes once so variable sequence lengths never recompile, and builds offline AOT releases (`mix dfm.compile`) -- including zero-Modular-runtime standalone pure-CPU libraries (down to `77 KB` on Alpine ARM64 musl).
- Embeds differentiable `~MOJO` GPU/CPU kernels directly inside `Nx.defn` with runtime `:scalars`, opt-in `:in_place` / `:bitcast` donation, `:zero_outputs`, `:custom_grad`, and compile-time checks mapped back to Elixir file and line numbers.
- Supports zero-copy `Nx.to_pointer/2`, `Nx.from_pointer/5`, `DarkFlameMaster.DLPack` (v0.8 & v1.0, verified with PyTorch `kDLCUDA` and NumPy), device-resident `print_value`/`:hooks`/`Nx.runtime_call/3`, `custom_grad`, cuDNN-free `conv2d` forward/backward, FP8, complex numbers, native FFT, `eigh`/`svd`, and `99` Lean 4 formal proofs in CI.

## Performance Snapshot

### 4-Bit LLM Inference: Apple Silicon Metal 4 (`Qwen3-8B / 14B / 32B`, `max_seq=2048`)

Measured end-to-end from Elixir `Nx.defn` on identical 4-bit MLX safetensors (3-run median, zero-allocation buffer donation, Metal unified-memory slab allocator, cached `DeviceFunction` dispatch, and Metal 4 W4A16 MMA prefill):

| Model | Metric | DarkFlameMaster v0.2 | EMLX 0.6 (`jit`) | `llama.cpp -fa 1` | `mlx-lm 0.32.2` |
| --- | --- | ---: | ---: | ---: | ---: |
| **Qwen3-8B** | `pp128` / `pp512` (tok/s) | **2,954** / 3,503 | 2,528 / 3,578 | 1,997 / 2,813 | 3,527 / 3,979 |
| **Qwen3-8B** | `tg128` (tok/s) / Peak VRAM | **105.9** / **4.97 GB** | 86.6 / 6.79 GB | 99.5 / - | 111.7 / 5.27 GB |
| **Qwen3-14B** | `pp128` / `pp512` (tok/s) | **1,593** / 1,875 | 1,541 / 1,946 | 1,119 / 1,611 | 2,133 / 2,238 |
| **Qwen3-14B** | `tg128` (tok/s) / Peak VRAM | **62.6** / **8.94 GB** | 52.8 / 10.68 GB | 59.0 / - | 63.1 / 8.86 GB |
| **Qwen3-32B** | `pp128` / `pp512` (tok/s) | **788** / **837** | 698 / 824 | 483 / 687 | 911 / 955 |
| **Qwen3-32B** | `tg128` (tok/s) / Peak VRAM | **28.8** / **19.42 GB** | 23.3 / 39.32 GB | 27.1 / - | 28.7 / 19.19 GB |

### 4-Bit LLM Inference: NVIDIA A100-SXM4-80GB CUDA (`Qwen3-8B / 14B / 32B`, `max_seq=2048`)

Measured on Linux `x86_64` (`sm_80`, CUDA 13.0, Mojo 1.3.0) with runtime-guarded aligned vector I/O and bit-exact `F16x2` W4 GEMV (`1,491 GB/s` W4 dequantize, `947-1,069 GB/s` W4 GEMV):

| Model | Engine | `pp128` (tok/s) | `pp512` (tok/s) | `tg128` (tok/s) | Peak VRAM |
| --- | --- | ---: | ---: | ---: | ---: |
| **Qwen3-8B** | **DarkFlameMaster v0.2 W4** | **4,818** | **10,704** | **133.8** | **4.97 GB** |
| **Qwen3-8B** | EXLA 1.1.0 W4 / BF16 | 2,824 / 3,784 | 8,017 / 8,487 | 25.5 / 36.7 | 8.45 / 32.45 GiB |
| **Qwen3-8B** | `llama.cpp` CUDA (Q4_K_M) | 3,388 | 4,799 | 152.3 | - |
| **Qwen3-14B** | **DarkFlameMaster v0.2 W4** | **2,570** | **5,614** | **88.4** | **8.94 GB** |
| **Qwen3-14B** | EXLA 1.1.0 W4 / BF16 | 1,922 / 2,949 | 4,944 / 6,361 | 16.6 / 27.6 | 16.45 / 32.45 GiB |
| **Qwen3-32B** | **DarkFlameMaster v0.2 W4** | **1,136** | **2,451** | **42.8** | **19.42 GB** |
| **Qwen3-32B** | EXLA 1.1.0 W4 / BF16 | 953 / 1,522 | 2,286 / 2,944 | 8.1 / 14.5 | 32.45 / 71.77 GiB |

### Sparse MoE: `Qwen3-30B-A3B-4bit` on Apple Silicon Metal 4 (`E=128, top_k=8, bf16`)

Shared bit-identical W4 `g64` affine fixtures (`0.000e+00` bit-exact parity across all 8/8 sorted MMA/NAX prefill cases and `<= 1 ULP` across all 28 cases vs Python `mlx 0.33.0`). EMLX `0.6.0` is benchmarked via its native `EMLX.gather_qmm` `eager` and `hybrid` paths:

| Workload (async / synced, median `us`) | DarkFlameMaster v0.2 | EMLX 0.6 `eager` | EMLX 0.6 `hybrid` | Python `mlx 0.33` |
| --- | ---: | ---: | ---: | ---: |
| Standalone `gate_proj` `M=1` (unsorted) | **22.5** / **143.2** | 29.1 / 186.3 | - | 17.1 / 137.0 |
| Standalone `gate_proj` `M=512` (unsorted) | **551.1** / **777.8** | 4,086.5 / 4,341.4 | - | 4,212.1 / 4,454.7 |
| Standalone `down_proj` `M=512` (unsorted) | **567.2** / **812.5** | 5,614.5 / 5,875.2 | - | 7,894.1 / 8,073.1 |
| Standalone `gate_proj` / `down_proj` `M=512` (sorted) | 568.6 / 564.1 | 470.7 / 435.1 | - | 461.6 / 422.1 |
| Full 1-layer MoE `M=1` | 172.0 / **242.1** | 462.8 / 453.2 | 161.8 / 328.5 | 65.3 / 182.4 |
| Full 1-layer MoE `M=4` | 242.0 / **387.6** | 375.0 / 529.5 | 226.1 / 431.2 | 187.7 / 297.6 |
| Full 1-layer MoE `M=512` | **1,969.2** / 2,186.6 | 2,164.2 / 2,364.9 | 1,915.4 / 2,154.0 | 1,823.5 / 1,935.3 |

On NVIDIA A100-SXM4-40GB CUDA, the same `Qwen3-30B-A3B-4bit` MoE binary runs `M=1` standalone `gate_proj`/`down_proj` in `28.0 / 29.1 us` and a full 1-layer MoE block in `115.3 us` (`M=1`), `260.7 us` (`M=4`), and `12,189 us` (`M=512`).

### ARM64 CPU Roofline (`sdot`/`smmla` Q16 W4) & Zero-Runtime AOT

Exact 2-pass Q16 ARM64 `dotprod` (`sdot`) and `i8mm` (`smmla`) W4/W8 kernels with a lock-free adaptive-spin `DfmCpuPool`:

| ARM64 Hardware Profile | W4 Decode BW (% STREAM) | W4 Prefill (`M=32`) | `Qwen3-0.6B-4bit` (`pp` / `tg23`) |
| --- | ---: | ---: | ---: |
| 18-core Apple Silicon (18T) | 251.4 GB/s (86.0%) | 2,293 GFLOPS (`smmla`) | 1,148 / 155-172 tok/s |
| 12-core ARMv9.2 (8 P-cores, 4 KiB) | 41.8 GB/s (104.6%) | 682 GFLOPS (`smmla`) | 273 / 37.3 tok/s |
| 4-core ARMv8.2 Cortex-A76 (16 KiB, zero-Mojo AOT) | 11.2 GB/s (80-89%) | 108 GFLOPS (`sdot`) | 65.0 / 16.8 tok/s |

See [BENCHMARKS.md](BENCHMARKS.md) for the full NVIDIA Blackwell (`sm_120a`), A100, and L4 dense kernel comparisons against EXLA, Apple Silicon comparisons against EMLX, and Linux `x86_64` / ARM64 CPU tables.

## Installation

Add `dark_flame_master` to your dependencies in `mix.exs`:

```elixir
def deps do
  [
    {:dark_flame_master, "~> 0.2.0"}
  ]
end
```

You also need Mojo 1.3+ and MAX 26.8+ installed on machines that compile kernels (see [Installing Mojo & MAX](#installing-mojo--max) below).

## Usage

### As an `Nx.Defn.Compiler`

```elixir
defmodule MyKernels do
  import Nx.Defn

  defn gelu(x) do
    c = 0.7978845608028654
    0.5 * x * (1.0 + Nx.tanh(c * (x + 0.044715 * Nx.pow(x, 3.0))))
  end
end

x = Nx.linspace(-3.0, 3.0, n: 1_000_000, type: :f32)

# Multi-core CPU SIMD (default)
y_cpu = Nx.Defn.jit_apply(&MyKernels.gelu/1, [x], compiler: DarkFlameMaster)

# GPU (Metal, CUDA, or ROCm; pass device_id: 1 for another GPU)
y_gpu = Nx.Defn.jit_apply(&MyKernels.gelu/1, [x], compiler: DarkFlameMaster, device: :gpu)
```

### Dynamic Dimensions and `DarkFlameMaster.Backend`

Compile once with symbolic dimensions for variable sequence lengths, or use `DarkFlameMaster.jit/2` for automatic caching. To keep tensors resident on CPU or GPU between calls, use `DarkFlameMaster.Backend`:

```elixir
# Compile once for arbitrary runtime sequence lengths (S >= 1)
x_tmpl = DarkFlameMaster.dyn({:seq, 2048}, :f32)
compiled = DarkFlameMaster.compile(&MyKernels.gelu/1, [x_tmpl], device: :gpu)

# Or wrap with automatic shape-keyed ETS caching
jitted = DarkFlameMaster.jit(&MyKernels.gelu/1, device: :gpu, dynamic: [{0, 0, :seq}])

# Eager dual-device Nx.Backend (:cpu default, or :gpu with optional :device_id)
gpu_x = Nx.tensor([[1.0, 2.0]], type: :f32, backend: {DarkFlameMaster.Backend, device: :gpu})
gpu_y = Nx.add(Nx.sin(gpu_x), 1.0)
```

### Group-Wise Quantization (W4A16 / W8A16 & Sparse MoE)

Pack linear or 3D stacked Mixture-of-Experts weights into MLX-compatible 4-bit or 8-bit `QuantizedWeight` structs and run fused dequantized decode (GEMV), chunked prefill (MatMul), or sparse MoE `gather_matmul/4` inside `Nx.defn`:

```elixir
alias DarkFlameMaster.Quantization

qw = Quantization.quantize(w_f16, bits: 4, group_size: 64, mode: :affine)
y = Nx.Defn.jit_apply(&Quantization.matmul/2, [x_f16, qw], compiler: DarkFlameMaster, device: :gpu)

# 3D stacked MoE expert weights {E, N, K} with router expert indices {M, top_k}
y_moe = Quantization.gather_matmul(x_bf16, qw_experts, top_k_indices)
```

### Inspecting Generated Mojo

```elixir
IO.puts(DarkFlameMaster.to_mojo(&MyKernels.gelu/1, [Nx.template({1_000_000}, :f32)], device: :cpu))
```

### Inline Custom Mojo Kernels

You can write hand-tuned Mojo GPU or CPU kernels directly inside `Nx.defn` with `mojo_kernel/2` and the `~MOJO` sigil. Adding the `g` (GPU) or `c` (standalone CPU) sigil modifier runs a fast syntax and type check during `mix compile`, mapping compiler errors back to your Elixir file and line. `mojo_kernel/2` also supports zero-sync runtime `:scalars` (host or device), opt-in `:in_place` donation (strict shape/type or `{out_idx, in_idx, :bitcast}`), `:zero_outputs`, symbolic `:shared_mem_bytes`, and `:custom_grad` for differentiable custom kernels:

```elixir
defmodule MyCustomOps do
  import Nx.Defn
  use DarkFlameMaster

  defn scale_relu(x, bias) do
    n = Nx.size(x)
    cols = Nx.axis_size(x, -1)

    mojo_kernel([x, bias],
      output: Nx.template(Nx.shape(x), :f32),
      grid_dim: {:ceil_div, n, 256},
      block_dim: 256,
      dynamic_args: [n, cols],
      gpu: ~MOJO"""
      def scale_relu_gpu(
          inp: Pointer[Float32, MutAnyOrigin],
          b: Pointer[Float32, MutAnyOrigin],
          dst: Pointer[Float32, MutAnyOrigin],
          n: Int64,
          cols: Int64,
      ):
          var i = Int(block_idx.x * block_dim.x + thread_idx.x)
          if i < Int(n):
              dst[unsafe_offset=i] = max(inp[unsafe_offset=i] + b[unsafe_offset=i % Int(cols)], Float32(0.0))
      """g,
      fallback: fn a, b_in -> Nx.max(Nx.add(a, b_in), 0.0) end
    )
  end
end
```

You can also compile and invoke standalone Mojo functions directly outside `Nx.defn`:

```elixir
import DarkFlameMaster.Sigil

source = ~MOJO"""
from std.ffi import c_int

@export("scale_add")
def scale_add(
    inputs: Pointer[UInt64, MutAnyOrigin],
    outputs: Pointer[UInt64, MutAnyOrigin],
) abi("C") -> c_int:
    var x = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(inputs[unsafe_offset=0]))
    var dst = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(outputs[unsafe_offset=0]))
    for i in range(8):
        dst[unsafe_offset=i] = x[unsafe_offset=i] * Float32(3.0) + Float32(1.5)
    return 0
"""c

x = Nx.iota({8}, type: :f32)
{:ok, kernel} = DarkFlameMaster.compile_mojo(source, symbol: "scale_add")
{:ok, [out]} = DarkFlameMaster.run_mojo(kernel, [x], [{{8}, :f32}])
```

### Zero-Copy Pointers, DLPack & Host Callbacks

Exchange CPU or GPU tensors zero-copy via `Nx.to_pointer/2`, `Nx.from_pointer/5`, or `DarkFlameMaster.DLPack` (v0.8 and v1.0 C ABI across all 16 Nx dtypes including FP8), and inspect or integrate host Elixir code inside `Nx.defn` via device-resident `print_value/2`, `:hooks`, and `Nx.runtime_call/3`:

```elixir
alias DarkFlameMaster.DLPack

{:ok, capsule} = DLPack.to_dlpack(gpu_tensor, version: :v1)
{:ok, imported} = DLPack.from_dlpack(capsule, device: :gpu)
```

### Offline AOT Precompilation

Declare `@dfm_aot` targets in your modules and run `mix dfm.compile` to build portable shared libraries and a validated `manifest.etf` into `priv/dfm_kernels`. Production releases load and run those kernels with zero cold start and without Mojo installed. Pure-CPU kernels without Modular runtime symbols compile via `mojo build --emit object` + `cc -shared` into standalone zero-Modular-runtime libraries (linking only libc/libm/libSystem, including `77 KB` Alpine ARM64 musl `.so` binaries), while GPU and runtime-backed kernels bundle their Modular runtime libraries automatically:

```elixir
defmodule MyModel do
  use DarkFlameMaster
  import Nx.Defn

  @dfm_aot {:forward, [DarkFlameMaster.dyn({:seq, 2048}, :f32)], device: :gpu}

  defn forward(x), do: Nx.sigmoid(x)
end
```

```sh
mix dfm.compile
```

```elixir
# config/runtime.exs or config/prod.exs
config :dark_flame_master, precompiled_dir: {:my_app, "priv/dfm_kernels"}
```

### Configuration

All runtime options work out of the box with `:auto` defaults, and can be tuned in application config (or matching `DFM_*` environment variables):

```elixir
config :dark_flame_master,
  # Override Mojo binary discovery (env: DFM_MOJO_PATH)
  mojo_path: "/path/to/mojo",

  # GPU memory allocation mode: :auto | :discrete | :unified (env: DFM_GPU_MEMORY_MODE)
  # :auto uses zero-copy host-wrapped memory on Metal and unified-memory Linux GPUs,
  # and native device VRAM on discrete CUDA and ROCm GPUs.
  gpu_memory_mode: :auto,

  # CPU worker scheduling: :auto | :performance | :all (env: DFM_CPU_SCHEDULING, DFM_CPU_THREADS)
  # :auto aligns thread count with physical cores and cgroup quotas via silico_cpu.
  cpu_scheduling: :auto,

  # Compile-time ~MOJO sigil checks (env: DFM_CHECK_MOJO=0|cpu|gpu|all)
  mojo_sigils: [
    check: [:cpu, :gpu],
    on_error: :raise,
    on_missing_mojo: :raise
  ]
```

On discrete CUDA/ROCm GPUs, double-buffered pinned host staging defaults to a `32 KiB` threshold and `1 MiB` chunk size and can be tuned at runtime via `DarkFlameMaster.GPU.set_pinned_staging/1` (or `DFM_PINNED_STAGING_THRESHOLD` / `DFM_PINNED_STAGING_CHUNK_BYTES`).

## Installing Mojo & MAX

Requirements:
- Elixir `~> 1.17` and Erlang/OTP 25+
- A C compiler and linker (`cc`, `clang`, or `gcc`)
- Python 3.10 to 3.14 for installing the Mojo and MAX wheels (macOS's system `/usr/bin/python3` is 3.9 and will fall back to legacy Mojo 25.x)
- Mojo 1.3+ and MAX 26.8+ on macOS Apple Silicon or Linux (x86_64 / ARM64, glibc 2.31+ for precompiled NIFs, glibc 2.34+ for Mojo)

Install into `~/.local/share/mojo-venv`, which DarkFlameMaster discovers automatically without touching your `PATH`. Using `uv` is the easiest way since it fetches Python 3.12 automatically:

```sh
uv venv --python 3.12 ~/.local/share/mojo-venv
uv pip install --python ~/.local/share/mojo-venv/bin/python "mojo>=1.3.0" "max>=26.8.0"
```

Or with an existing Python 3.10-3.14 installation:

```sh
python3.12 -m venv ~/.local/share/mojo-venv
~/.local/share/mojo-venv/bin/pip install "mojo>=1.3.0" "max>=26.8.0"
```

Verify that you got Mojo 1.3+ (not legacy 25.x):

```sh
~/.local/share/mojo-venv/bin/mojo --version
```

On Linux, install `build-essential` (or your distro equivalent) plus CUDA or ROCm drivers for GPU targets. On macOS, install Xcode and download the Metal shader compiler once:

```sh
xcodebuild -downloadComponent MetalToolchain
```

If you are on a newer Apple Silicon GPU not yet in Mojo's stable release, you can install Modular's nightly wheels instead:

```sh
uv pip install --python ~/.local/share/mojo-venv/bin/python --prerelease=allow \
  "mojo>=1.4.0.dev0" "max>=27.1.0.dev0" \
  --extra-index-url https://whl.modular.com/nightly/simple/
```

## Caching & Multi-Node Deployment

By default, compiled kernels live in a user-private cache (`~/Library/Caches/dark_flame_master` on macOS, or `~/.cache/dark_flame_master` on Linux), namespaced by OS, architecture, ABI, and Mojo runtime hash.

For multi-node deployments, baking precompiled kernels into your release with `mix dfm.compile` is strongly preferred over sharing a writable cache directory across nodes. By default, `mix dfm.compile` targets a portable CPU baseline (`x86-64-v2` on x86_64, `apple-m1` on macOS, and `generic` on Linux ARM64) and records required ISA features in the manifest so nodes validate compatibility offline before loading.

```sh
# Override the target CPU baseline when precompiling for a homogeneous fleet
mix dfm.compile --target-cpu x86-64-v3

# Clean up old cached kernels offline (never delete live libraries while nodes are running)
mix dfm.cache.prune
```

A few deployment notes to keep in mind:
- Sharing `DFM_CACHE_DIR` across nodes means anyone who can write to that directory controls native code executed by every reading node. In read-only container filesystems, point `DFM_PRIVATE_CACHE_DIR` at a writable executable volume.
- CPU tensors serialize across distributed BEAM nodes normally. GPU tensors hold node-local device handles, so copy or transfer them to `Nx.BinaryBackend` before sending them across nodes.

## Verification

- **Lean 4 formal proofs (`mix formal`)**: 6 proof suites (`99` theorems, `0 sorry`, blocking in CI) verifying `Coordinator` protocols, `SymDim` algebra, `Hardware` ISA gating, `Donation` safety (including custom kernels and segmented hooks), `DfmGpuStream` lock-order DAG / wait-graph acyclicity / causal barriers / retired-list liveness, and 3-state `DfmBackingOrigin` / DLPack capsule single-deleter invariants and 16-dtype bijection.
- **CUDA sanitizers**: Quad NVIDIA `compute-sanitizer` (`memcheck`, `initcheck`, `synccheck`, `racecheck`) verified with `0` errors and `0` hazards on A100 across quantized LLM, MoE, `~MOJO`, `conv2d` backward, DLPack, pinned staging, and 4-stream CUDA execution.
- **C NIF sanitizers**: Clang (macOS) and GCC (Linux `x86_64` and `aarch64` 4K/16K) `-Wall -Wextra -Werror` with ASan, UBSan, LSan, and TSan (`0` errors, `0` leaks, `0` data races).

## Platform Support & Current Scope

Tested on Mojo 1.3+ across:
- macOS Apple Silicon (CPU and Metal GPU, including Metal 4 W4A16 MMA)
- Linux `x86_64` and ARM64 CPUs (glibc and Alpine ARM64 musl standalone AOT, 4 KiB and 16 KiB page kernels)
- NVIDIA Ampere (`sm_80`), Ada Lovelace (`sm_89`), and Blackwell (`sm_120a`) GPUs (including up to 8 concurrent CUDA worker streams, FP8 Tensor Cores on Ada/Blackwell, automatic `f16` upcast on Ampere, strict IEEE `f32`, `f64`/`c128`, FlashAttention, Split-K FlashDecode, W4A16/W8A16, MoE `gather_matmul`, `kDLCUDA` DLPack with PyTorch, and cuDNN-free `conv2d` forward/backward)
- AMD ROCm/HIP (tested on RDNA 2 APU with ROCm 7.1)

Current scope and limitations:
- **Single-GPU in v0.2**: Multi-GPU P2P execution (`device_id >= 1` coordination) is planned for v0.3.
- **GPU stream concurrency**: NVIDIA CUDA supports up to 8 concurrent GPU worker streams (`DarkFlameMaster.GPU.create_stream/1`). Apple Metal and unprobed backends are pinned to 1 stream due to an upstream Mojo runtime thread-safety limitation in concurrent `DeviceContext` buffer tracking.
- **Pending physical hardware testing**: NVIDIA Hopper and Blackwell datacenter GPUs, and AMD CDNA and RDNA 3+ GPUs (cross-compiled only).
- **Not supported**: Sub-byte integer types (`:u2`, `:u4`, `:s2`, `:s4`), `:ipc` pointer mode (use `DarkFlameMaster.DLPack` for in-process interop), and `f64`/`c128` on Metal GPUs (both work on CPU and CUDA).

## Running Tests & Benchmarks

```sh
mix test
mix formal
mix run benchmarks/bench.exs
```

See [BENCHMARKS.md](BENCHMARKS.md) for the full Apple Silicon vs EMLX, NVIDIA CUDA vs EXLA, and Linux CPU results.
