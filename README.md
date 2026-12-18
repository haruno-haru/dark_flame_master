# DarkFlameMaster

An AOT Mojo compiler and CPU/GPU backend for Elixir's Nx.

DarkFlameMaster lowers `Nx.defn` graphs into fused Mojo kernels, compiles them ahead of time into self-contained native shared libraries, and runs them zero-copy through a small C NIF across multi-core CPUs, Apple Silicon Metal, NVIDIA CUDA, and AMD ROCm.

```text
Nx.defn -> Fusion -> Mojo -> Native Shared Lib -> C NIF
```

- Works as a drop-in `Nx.Defn.Compiler` and an eager CPU/GPU `Nx.Backend`.
- Automatically fuses elementwise chains, matmul epilogues, RMSNorm, masked softmax, FlashAttention with GQA and Split-K decode, and W4A16/W8A16 quantized matmuls.
- Compiles symbolic dynamic shapes once so variable sequence lengths do not trigger recompilation on every call, and supports offline AOT builds (`mix dfm.compile`) for releases without Mojo installed.
- Lets you drop inline `~MOJO` GPU or CPU kernels straight into `Nx.defn` with compile-time checks mapped back to Elixir file and line numbers.
- Supports FP8, complex numbers, native FFT, `eigh`/`svd`, and `Nx.Defn.grad` training loops.

## Performance Snapshot

Measured end-to-end from Elixir `Nx.defn` on an NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB GDDR7, Linux x86_64, Mojo 1.2 / MAX 26.7), keeping tensors on GPU with strict per-iteration synchronization:

| Workload | Latency | Throughput |
| --- | ---: | ---: |
| MatMul 4096x4096 (f8_e4m3fn NT / NN) | 0.255 ms / 0.274 ms | 539.0 / 501.6 TFLOPS |
| MatMul 4096x4096 (bf16 / f16) | 0.416 ms / 0.422 ms | 330.4 / 325.7 TFLOPS |
| MatMul 4096x4096 (f32 TF32 / strict IEEE) | 0.844 ms / 1.947 ms | 162.8 / 70.6 TFLOPS |
| Fused GELU (64M f32, 512 MB RW) | 0.430 ms | 1,248.5 GB/s |
| Fused 8-op Chain (4M f32) | 0.031 ms | 1,082.4 GB/s |
| Causal FlashAttention (32h x 1024 x 128 f16) | 0.159 ms | 54.0 TFLOPS |
| Split-K FlashDecoding (32h x 1 x 2048 x 128 f16) | 0.047 ms | 713.9 GB/s |
| W4A16 / W8A16 Decode (1x4096x4096 f16) | 0.036 ms / 0.038 ms | 262.1 / 469.1 GB/s |
| Conv2D 1x64x56x56 3x3 (f32, cuDNN-free) | 0.060 ms | 3.85 TFLOPS |

See [BENCHMARKS.md](BENCHMARKS.md) for the full NVIDIA A100 and Blackwell comparisons against EXLA, NVIDIA L4 numbers, Apple Silicon comparisons against EMLX, and Linux x86_64 / ARM64 CPU tables.

## Installation

Add `dark_flame_master` to your dependencies in `mix.exs`:

```elixir
def deps do
  [
    {:dark_flame_master, "~> 0.1.0"}
  ]
end
```

You also need Mojo 1.2+ and MAX 26.7+ installed on machines that compile kernels (see [Installing Mojo & MAX](#installing-mojo--max) below).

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

### Group-Wise Quantization (W4A16 / W8A16)

Pack linear weights into MLX-compatible 4-bit or 8-bit `QuantizedWeight` structs and run fused dequantized decode (GEMV) or chunked prefill (MatMul) inside `Nx.defn`:

```elixir
alias DarkFlameMaster.Quantization

qw = Quantization.quantize(w_f16, bits: 4, group_size: 64, mode: :affine)
y = Nx.Defn.jit_apply(&Quantization.matmul/2, [x_f16, qw], compiler: DarkFlameMaster, device: :gpu)
```

### Inspecting Generated Mojo

```elixir
IO.puts(DarkFlameMaster.to_mojo(&MyKernels.gelu/1, [Nx.template({1_000_000}, :f32)], device: :cpu))
```

### Inline Custom Mojo Kernels

You can write hand-tuned Mojo GPU or CPU kernels directly inside `Nx.defn` with `mojo_kernel/2` and the `~MOJO` sigil. Adding the `g` (GPU) or `c` (standalone CPU) sigil modifier runs a fast syntax and type check during `mix compile`, mapping compiler errors back to your Elixir file and line:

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

### Offline AOT Precompilation

Declare `@dfm_aot` targets in your modules and run `mix dfm.compile` to build portable shared libraries, bundled Mojo runtime libs, and a manifest into `priv/dfm_kernels`. Production releases can then load and run those kernels with zero cold start and without Mojo installed:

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

  # CPU worker scheduling: :auto | :performance | :all (env: DFM_CPU_SCHEDULING)
  # :auto aligns thread count with physical cores and cgroup quotas via silico_cpu.
  cpu_scheduling: :auto,

  # Compile-time ~MOJO sigil checks (env: DFM_CHECK_MOJO=0|cpu|gpu|all)
  mojo_sigils: [
    check: [:cpu, :gpu],
    on_error: :raise,
    on_missing_mojo: :raise
  ]
```

## Installing Mojo & MAX

Requirements:
- Elixir `~> 1.17` and Erlang/OTP 25+
- A C compiler and linker (`cc`, `clang`, or `gcc`)
- Python 3.10 to 3.14 for installing the Mojo and MAX wheels (macOS's system `/usr/bin/python3` is 3.9 and will fall back to legacy Mojo 25.x)
- Mojo 1.2+ and MAX 26.7+ on macOS Apple Silicon or Linux (x86_64 / ARM64, glibc 2.31+ for precompiled NIFs, glibc 2.34+ for Mojo)

Install into `~/.local/share/mojo-venv`, which DarkFlameMaster discovers automatically without touching your `PATH`. Using `uv` is the easiest way since it fetches Python 3.12 automatically:

```sh
uv venv --python 3.12 ~/.local/share/mojo-venv
uv pip install --python ~/.local/share/mojo-venv/bin/python "mojo>=1.2.0" "max>=26.7.0"
```

Or with an existing Python 3.10-3.14 installation:

```sh
python3.12 -m venv ~/.local/share/mojo-venv
~/.local/share/mojo-venv/bin/pip install "mojo>=1.2.0" "max>=26.7.0"
```

Verify that you got Mojo 1.2+ (not legacy 25.x):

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

## Platform Support & Limitations

Tested on Mojo 1.2 and Mojo 1.3 across:
- macOS Apple Silicon (CPU and Metal GPU)
- Linux x86_64 and ARM64 CPUs (4 KiB and 16 KiB page kernels)
- NVIDIA Ampere, Ada Lovelace, and Blackwell GPUs (including FP8 Tensor Cores on Ada/Blackwell, automatic f16 upcast on Ampere, strict IEEE f32, f64/c128, FlashAttention, Split-K decode, W4A16/W8A16, and cuDNN-free Conv2D)
- AMD ROCm/HIP (tested on RDNA 2 APU with ROCm 7.1)

Cross-compiled, pending physical hardware testing:
- NVIDIA Hopper and Blackwell datacenter GPUs, AMD CDNA and RDNA 3+ GPUs, and multi-GPU (`device_id >= 1`) setups.

Not yet supported:
- `Nx.from_pointer/5`, `Nx.to_pointer/2`, `Nx.runtime_call/3`, `Nx.Defn.Kernel.print_value/2`, sub-byte integer types (`:u2`, `:u4`, `:s2`, `:s4`), and `f64`/`c128` on Metal GPUs (both work on CPU and CUDA).

## Running Tests & Benchmarks

```sh
mix test
mix run benchmarks/bench.exs
```

See [BENCHMARKS.md](BENCHMARKS.md) for the full Apple Silicon vs EMLX, NVIDIA CUDA vs EXLA, and Linux CPU results.
