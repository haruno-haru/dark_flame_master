# DarkFlameMaster

An AOT Mojo 1.2 compiler and `Nx.Defn.Compiler` for Elixir.

`DarkFlameMaster` lowers `Nx.defn` expression DAGs into fused Mojo 1.2 kernels, compiles them AOT into content-addressed native shared libraries (`.dylib` / `.so`), and executes them zero-copy through a minimal C NIF across multi-core CPU SIMD and GPU accelerators (Apple Silicon Metal, NVIDIA CUDA, AMD ROCm).

## Architecture

1. **Graph Lowering & Kernel Fusion (`DarkFlameMaster.Graph`)**: Lowers `%Nx.Defn.Expr{}` into a deterministic SSA IR with explicit broadcast and type-promotion nodes, elides pure `reshape`/`squeeze` copies into zero-cost view aliases, fuses consecutive elementwise chains, folds post-MatMul bias/residual/activation chains into `linalg.matmul` epilogues, and automatically recognizes GPU `RMSNorm`/`L2Norm`, masked/scaled `Softmax`, and causal/bidirectional `FlashAttention` patterns.
2. **Mojo 1.2 Code Generation (`DarkFlameMaster.Codegen.CPU` / `GPU`)**:
   - **CPU**: Emits `std.algorithm.vectorize` SIMD loops, C-driven multi-core POSIX thread fan-out (`dfm_entry_range`), and MAX `linalg.matmul` / `linalg.bmm`.
   - **GPU**: Emits persistent `max.gpu.host.DeviceContext` modules with pre-allocated `_DfmGpuState` scratch buffers, 128-bit `float4` vectorized elementwise & transpose kernels, shared-memory block-parallel reductions / register-cached `RMSNorm` / online `exp2` `Softmax`, hardware-tuned `linalg.matmul` with fused epilogues, and `nn.attention.gpu.mha.flash_attention`.
3. **AOT Compilation & Caching (`DarkFlameMaster.Toolchain` / `Kernel` / `GPU`)**: Invokes `mojo build --emit shared-lib` with SHA-256 disk caching and ETS-cached loaded kernel handles.
4. **Zero-Copy C NIF & Device Backend (`c_src/dfm_nif.c`, `DarkFlameMaster.Backend`)**: Standard `<erl_nif.h>` loader managing persistent GPU contexts, pooled buffers, and device-resident `Nx.Backend` tensors. On Apple Silicon unified memory, page-aligned `wrap_host_memory` buffers enable cached CPU `memcpy` uploads and zero-copy `enif_make_resource_binary` host readbacks, with automatic fallback to `enqueue_copy_from`/`enqueue_copy_to` on discrete GPUs.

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

# Multi-core CPU SIMD
y_cpu = Nx.Defn.jit_apply(&MyKernels.gelu/1, [x], compiler: DarkFlameMaster, target: :cpu)

# GPU (Apple Silicon Metal / NVIDIA CUDA / AMD ROCm)
y_gpu = Nx.Defn.jit_apply(&MyKernels.gelu/1, [x], compiler: DarkFlameMaster, target: :gpu)
```

### Inspect Generated Mojo 1.2 Source

```elixir
IO.puts(DarkFlameMaster.to_mojo(&MyKernels.gelu/1, [Nx.template({1_000_000}, :f32)], target: :cpu))
```

### Inline Custom Mojo Kernels Inside `Nx.defn`

Embed hand-written Mojo 1.2 GPU/CPU kernels directly inside any `Nx.defn` via `DarkFlameMaster.mojo_kernel/2` (powered by `Nx.block/4`). They compile into the same AOT shared library and run on the same GPU stream with zero host transfers, while an optional `:fallback` lets `EMLX` or `Nx.Defn.Evaluator` run the exact same `defn`:

```elixir
defmodule MyCustomOps do
  import Nx.Defn
  import DarkFlameMaster.CustomKernel

  defn scale_relu(x, bias) do
    n = Nx.size(x)
    cols = Nx.axis_size(x, -1)

    mojo_kernel([x, bias],
      output: Nx.template(Nx.shape(x), :f32),
      grid_dim: div(n + 255, 256),
      block_dim: 256,
      gpu: """
      def scale_relu_gpu(
          inp: Pointer[Float32, MutAnyOrigin],
          b: Pointer[Float32, MutAnyOrigin],
          dst: Pointer[Float32, MutAnyOrigin],
      ):
          var i = Int(block_idx.x * block_dim.x + thread_idx.x)
          if i < #{n}:
              dst[unsafe_offset=i] = max(inp[unsafe_offset=i] + b[unsafe_offset=i % #{cols}], Float32(0.0))
      """,
      fallback: fn a, b_in -> Nx.max(Nx.add(a, b_in), 0.0) end
    )
  end
end
```

### Direct Custom Mojo AOT Kernels

```elixir
source = """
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
"""

{:ok, kernel} = DarkFlameMaster.compile_mojo(source, symbol: "scale_add")
{:ok, [out]} = DarkFlameMaster.run_mojo(kernel, [x], [{{8}, :f32}])
```

## Requirements

- Elixir `~> 1.17` / Erlang/OTP (tested on OTP 28)
- C compiler (`cc` / `clang` / `gcc`) for the one-time C NIF loader build
- Mojo `>= 1.2.0` (and `max` for GPU targets; on macOS, Xcode with `MetalToolchain`)

## Running Tests & Benchmarks

```sh
mix test
mix run benchmarks/bench.exs
```

See [BENCHMARKS.md](BENCHMARKS.md) for benchmark results against `EMLX`.
