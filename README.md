# DarkFlameMaster

An AOT Mojo 1.2 compiler and `Nx.Defn.Compiler` for Elixir.

`DarkFlameMaster` lowers `Nx.defn` expression DAGs into fused Mojo 1.2 kernels, compiles them AOT into content-addressed native shared libraries (`.dylib` / `.so`), and executes them zero-copy through a minimal C NIF across multi-core CPU SIMD and GPU accelerators (Apple Silicon Metal, NVIDIA CUDA, AMD ROCm).

## How It Works

```text
Nx.defn -> SSA IR + Fusion -> Mojo Source -> AOT Shared Lib -> C NIF
```

- **Graph Fusion & Dynamic Dimensions**: Lowers `Nx.defn` graphs into SSA IR, elides view copies, fuses multi-output elementwise chains, MatMul epilogues, `RMSNorm`, masked `Softmax`, 3D/4D/5D GQA `FlashAttention` + Split-K `FlashDecoding`, and W4A16/W8A16 quantized MatMul, with symbolic dynamic dimensions via `DarkFlameMaster.compile/3` and `DarkFlameMaster.jit/2`.
- **Native Mojo Codegen & Inline Custom Kernels**: Generates multi-core CPU SIMD and multi-GPU (`device_id`, Apple Silicon Metal, NVIDIA CUDA, AMD ROCm) Mojo code across `f32`/`f16`/`bf16`/integers, FP8 (`:f8_e4m3fn`, `:f8`), complex (`:c64`, `:c128`), GPU Conv/Transpose, native FFT, and single-kernel `eigh`/`svd`, plus inline `~MOJO` kernels inside `Nx.defn` via `mojo_kernel/2` with Elixir `file:line` compiler error mapping.
- **AOT Cache & Always-Portable Runtime**: Builds self-contained, relative-rpath shared libraries (`@loader_path` / `$ORIGIN` plus bundled Mojo runtime libraries) via `mojo build --emit shared-lib`, supports precompilation into `priv/dfm_kernels` via `mix dfm.compile`, and runs through a minimal C NIF with device-resident `DarkFlameMaster.Backend` tensors.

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

# GPU (Apple Silicon Metal / NVIDIA CUDA / AMD ROCm; pass device_id: 1 for multi-GPU)
y_gpu = Nx.Defn.jit_apply(&MyKernels.gelu/1, [x], compiler: DarkFlameMaster, target: :gpu)
```

### Group-Wise Quantization (W4A16 / W8A16)

Pack linear weights into MLX-compatible 4-bit or 8-bit `DarkFlameMaster.QuantizedWeight` (`Nx.Container`) structs and execute fused register-dequantized GEMV (decode) or chunked hardware MatMul (prefill) directly inside `Nx.defn`:

```elixir
alias DarkFlameMaster.Quantization

qw = Quantization.quantize(w_f16, bits: 4, group_size: 64, mode: :affine)
y = Nx.Defn.jit_apply(&Quantization.matmul/2, [x_f16, qw], compiler: DarkFlameMaster, target: :gpu)
```

### Inspect Generated Mojo 1.2 Source

```elixir
IO.puts(DarkFlameMaster.to_mojo(&MyKernels.gelu/1, [Nx.template({1_000_000}, :f32)], target: :cpu))
```

### Inline Custom Mojo Kernels Inside `Nx.defn`

Embed hand-written Mojo GPU/CPU kernels directly inside any `Nx.defn` via `mojo_kernel/2` and the raw `~MOJO` sigil (or `use DarkFlameMaster` to import both). Add the optional `g` modifier (`~MOJO"""..."""g`) for inline GPU kernels or `c` (`~MOJO"""..."""c`) for standalone Mojo blocks to run a fast native build-host syntax and type check at `mix compile` time (no linker or GPU hardware required, SHA-256 cached, errors mapped back to Elixir `file:line`):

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

### Direct Custom Mojo AOT Kernels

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

{:ok, kernel} = DarkFlameMaster.compile_mojo(source, symbol: "scale_add")
{:ok, [out]} = DarkFlameMaster.run_mojo(kernel, [x], [{{8}, :f32}])
```

Compile-time `~MOJO` checks (`c` / `g`) can be scoped or customized in config (overridable via `DFM_CHECK_MOJO=0|cpu|gpu|all`):

```elixir
config :dark_flame_master,
  mojo_sigils: [
    check: [:cpu, :gpu],     # true | :all | [:cpu] | [:gpu] | false
    on_error: :raise,        # :raise | :warn
    on_missing_mojo: :raise  # :raise | :warn | :ignore
  ]
```

### Ahead-of-Time Precompilation (`mix dfm.compile`)

Declare `@dfm_aot` targets in any module using `DarkFlameMaster` (or via `config :dark_flame_master, aot: [...]`), then run `mix dfm.compile` to build portable shared libraries, runtime libraries, and `manifest.etf` into `priv/dfm_kernels` for zero-cold-start releases without requiring `mojo` in production:

```elixir
defmodule MyModel do
  use DarkFlameMaster
  import Nx.Defn

  @dfm_aot {:forward, [DarkFlameMaster.dyn({{:dyn, :seq}, 2048}, :f32)], target: :gpu}

  defn forward(x), do: Nx.sigmoid(x)
end
```

```sh
mix dfm.compile
```

Point production releases at the precompiled directory:

```elixir
config :dark_flame_master, precompiled_dir: {:my_app, "priv/dfm_kernels"}
```

## Requirements & Mojo Setup

- Elixir `~> 1.17` / Erlang/OTP `>= 25` (tested on OTP 28/29)
- C compiler/linker (`cc` / `clang` / `gcc`) for building the NIF from source and linking Mojo shared libraries
- Python `3.10`-`3.14` (only to install the Mojo/MAX wheels; note macOS's built-in `/usr/bin/python3` is `3.9` and will fail or fall back to legacy Mojo `25.x`)
- Mojo `>= 1.2.0` and `max >= 26.7.0` (Linux `x86_64` / `aarch64` with `glibc >= 2.34`, or macOS Apple Silicon)

### Installing Mojo & MAX (Linux and macOS)

Install into `~/.local/share/mojo-venv` (auto-discovered by `DarkFlameMaster` without modifying `PATH`). Using `uv` (recommended, provisions Python 3.12 automatically):

```sh
uv venv --python 3.12 ~/.local/share/mojo-venv
uv pip install --python ~/.local/share/mojo-venv/bin/python "mojo>=1.2.0" "max>=26.7.0"
```

Or with an existing Python `3.10`-`3.14` binary (do not use macOS's built-in `/usr/bin/python3` 3.9):

```sh
python3.12 -m venv ~/.local/share/mojo-venv
~/.local/share/mojo-venv/bin/pip install "mojo>=1.2.0" "max>=26.7.0"
```

Verify the installed version (`Mojo 1.2.x` or `1.4.x`, not legacy `25.x`):

```sh
~/.local/share/mojo-venv/bin/mojo --version
```

- **Linux**: install build tools (`sudo apt-get install build-essential` on Ubuntu/Debian) and NVIDIA CUDA or AMD ROCm drivers for GPU targets.
- **macOS (Apple Silicon)**: install Xcode and the Metal shader compiler once for GPU targets:

```sh
xcodebuild -downloadComponent MetalToolchain
```

- **Newer Apple Silicon GPUs not yet in Mojo's stable release**: install Mojo 1.4 / MAX 27.1+ via Modular's nightly index:

```sh
uv pip install --python ~/.local/share/mojo-venv/bin/python --prerelease=allow \
  "mojo>=1.4.0.dev0" "max>=27.1.0.dev0" \
  --extra-index-url https://whl.modular.com/nightly/simple/
```

To point at another installation instead of auto-discovery (`PATH`, `~/.local/bin/mojo`, `~/.local/share/mojo-venv/bin/mojo`), set `DFM_MOJO_PATH` or `config :dark_flame_master, mojo_path: "/path/to/mojo"`.

## Platform Support & Known Limitations

- **Tested**: macOS (`aarch64` CPU and Metal GPU), Linux (`x86_64` and `aarch64` CPU).
- **Experimental**: NVIDIA CUDA, AMD ROCm, and multi-GPU (`device_id >= 1`) are cross-compiled and not yet runtime-tested on physical hardware.
- **Unsupported**: `Nx.from_pointer/5`, `Nx.to_pointer/2`, `Nx.runtime_call/3`, `Nx.Defn.Kernel.print_value/2`, sub-byte integer dtypes (`:u2`, `:u4`, `:s2`, `:s4`), and `f64`/`c128` on Metal GPUs (supported on CPU).

## Running Tests & Benchmarks

```sh
mix test
mix run benchmarks/bench.exs
```

See [BENCHMARKS.md](BENCHMARKS.md) for benchmark results against `EMLX`.
