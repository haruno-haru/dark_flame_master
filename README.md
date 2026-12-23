# DarkFlameMaster

A native multi-backend GPU/CPU `Nx.Defn.Compiler` and `Nx.Backend` for Elixir's Nx.

Switch an existing Nx or Bumblebee codebase in one line with zero model rewrites -- try it in 10 minutes and switch back anytime. DarkFlameMaster is an optimizing tensor compiler and runtime built from the ground up for the BEAM: it lowers `Nx.defn` graphs through algebraic canonicalization, multi-pattern fusion, liveness-colored `BufferPlan` memory planning, and hardware-specialized native execution across Apple Silicon Metal 4, NVIDIA CUDA, AMD ROCm, and multi-core CPUs (`x86_64`, `ARM64`, `RISC-V64`).

```text
Nx.defn -> Graph Canonicalize & Fusion -> Verified BufferPlan & Donation -> HardwarePolicy(DeviceGeometry)
                                                                                  |
                        +---------------------------------------------------------+-------------------------+
                        v                                                         v                         v
        Native Apple Metal 4 Bridge (101 NAX/FA/W4 kernels)      NVIDIA CUDA / AMD ROCm GPU Backends   Zero-Runtime CPU AOT
                        \_________________________________________________________|_________________________/
                                                                                  v
                                                     Minimal C11 NIF (async worker streams, DLPack, zero-alloc)
```

## Compiler & Runtime Architecture

- **Optimizing Graph IR & Fusion Pipeline**: Bit-safe DAG `Graph.Canonicalize`, O(V+E) dead-code elimination, single-source `Graph.StageSpec` with O(V+E) `Graph.Verify` invariant checks, and automatic fusion for elementwise chains, matmul epilogues, RMSNorm, LayerNorm, 1-pass Cross-Entropy, fused QKV/RoPE/KV-scatter, Split-SwiGLU/GeGLU/ReGLU, masked softmax, FlashAttention with GQA and smaller-mass 1-div `f32` Split-K FlashDecode, residual-fused W4A16/W8A16 quantized matmuls, 3D stacked MoE `Quantization.gather_matmul/4`, and cross-layer kernel deduplication.
- **Verified Memory Planning & Zero-Alloc Execution**: Liveness-colored `BufferPlan` (single CPU workspace arena and unified GPU scratch planner), `Nx.donatable/1` zero-allocation GPU buffer donation, dedicated per-stream GPU worker threads (zero BEAM `DirtyIo` starvation; up to 8 concurrent CUDA streams), and `114` Lean 4 formal proofs in CI verifying Elixir planner, donation, protocol, and algebra invariants.
- **Hardware-Native Backends (`DeviceGeometry` & `HardwarePolicy`)**:
  - **Apple Silicon Metal 4**: Embedded native Metal 4 bridge (`101` compiled `.metal` kernels in `__DATA,__dfm_m4lib`, software-pipelined `staged64` W4A16 NAX, register-resident `reg32` FlashPrefill, exact dequant-first `g64` W4 GEMV, persistent serial command encoding, zero-copy unified slab wrapping, and a pure-C pre-encode POD validator fuzz-tested under ASan/UBSan).
  - **NVIDIA CUDA (`sm_80`..`sm_121a`) & AMD ROCm**: Heap-indexed 128-slot CUDA Graph cache with same-context eviction, Marlin-style W4A16 MMA, native `tcgen05` / `cuBLASLt` FP8 routing, double-buffered pinned host staging, and cuDNN/MIOpen-free `conv2d` forward/backward.
  - **Standalone Zero-Runtime CPU AOT**: Multi-core adaptive-spin `DfmCpuPool`, exact 2-pass Q16 ARM64 `sdot`/`smmla` and `x86_64` AVX-512/AVX-VNNI/AVX2 kernels, ARMv8.6 `bfmmla`, cache-blocked RISC-V64 GEMM/Conv2D, and standalone `libc`-only libraries (`36 KB` FFT/LinAlg, `77 KB` quantized LLM decode on Alpine ARM64 musl).
- **Zero-Copy Interop & Full Nx Coverage**: Dynamic symbolic shapes (`DarkFlameMaster.dyn/3`), `Nx.to_pointer/2`, `Nx.from_pointer/5`, `DarkFlameMaster.DLPack` (v0.8 & v1.0 across all 16 Nx dtypes, verified with PyTorch `kDLCUDA` and NumPy), device-resident `print_value`/`:hooks`/`Nx.runtime_call/3`, FP8, complex numbers, native FFT, `cumulative_scan`, and native `Nx.LinAlg` (`cholesky`/`lu`/`solve`/`qr`/`determinant`/`eigh`/`svd`).

## Performance Highlights

![Apple Silicon Metal 4 4-bit Qwen3 benchmark vs EMLX, llama.cpp, and mlx-lm](benchmarks/results/metal4_qwen3_vs_emlx.png)

*Apple Silicon Metal 4 (`Qwen3-8B / 14B / 32B` 4-bit, `max_seq=2048`): 1.19x-1.24x faster decode than EMLX 0.6 with up to 51% lower peak VRAM, beating `llama.cpp` across all 3 sizes. On current `main`, the native embedded Metal 4 bridge accelerates `Qwen3-8B` further to `65 ms` compile, `pp128 3,508 tok/s` (`36.48 ms` vs `mlx-lm 36.70 ms`), `pp512 3,971 tok/s` (`128.94 ms` vs `mlx-lm 128.97 ms`), and `tg128 111.0 tok/s` (`9.01 ms/tok`, `0` runtime allocations, `4.97 GB` vs `5.27 GB` peak VRAM, `32/32` exact greedy parity).*

![NVIDIA A100-SXM4-80GB CUDA 4-bit Qwen3 benchmark vs EXLA and llama.cpp](benchmarks/results/a100_qwen3_vs_exla.png)

*NVIDIA A100-SXM4-80GB CUDA (`sm_80`, unchanged Elixir `Nx.defn`): beats EXLA 1.1.0 W4 on 9/9 speed and VRAM metrics (up to 5.32x decode, ~45% less VRAM) and beats `llama.cpp` CUDA by 2.23x on 8B `pp512` prefill.*

<details>
<summary>Detailed dense LLM tables (Apple Silicon Metal 4 and NVIDIA A100 CUDA)</summary>

<h4>Apple Silicon Metal 4 (<code>Qwen3-8B / 14B / 32B</code>, <code>max_seq=2048</code>)</h4>
<p>Measured end-to-end from Elixir <code>Nx.defn</code> on identical 4-bit MLX safetensors (3-run median, zero-allocation buffer donation, Metal unified-memory slab allocator, cached <code>DeviceFunction</code> dispatch, and Metal 4 W4A16 MMA prefill):</p>
<table>
  <thead>
    <tr>
      <th>Model</th>
      <th>Metric</th>
      <th align="right">DarkFlameMaster v0.2</th>
      <th align="right">EMLX 0.6 (<code>jit</code>)</th>
      <th align="right"><code>llama.cpp -fa 1</code></th>
      <th align="right"><code>mlx-lm 0.32.2</code></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Qwen3-8B</strong></td>
      <td><code>pp128</code> / <code>pp512</code> (tok/s)</td>
      <td align="right"><strong>2,954</strong> / 3,503</td>
      <td align="right">2,528 / 3,578</td>
      <td align="right">1,997 / 2,813</td>
      <td align="right">3,527 / 3,979</td>
    </tr>
    <tr>
      <td><strong>Qwen3-8B</strong></td>
      <td><code>tg128</code> (tok/s) / Peak VRAM</td>
      <td align="right"><strong>105.9</strong> / <strong>4.97 GB</strong></td>
      <td align="right">86.6 / 6.79 GB</td>
      <td align="right">99.5 / -</td>
      <td align="right">111.7 / 5.27 GB</td>
    </tr>
    <tr>
      <td><strong>Qwen3-14B</strong></td>
      <td><code>pp128</code> / <code>pp512</code> (tok/s)</td>
      <td align="right"><strong>1,593</strong> / 1,875</td>
      <td align="right">1,541 / 1,946</td>
      <td align="right">1,119 / 1,611</td>
      <td align="right">2,133 / 2,238</td>
    </tr>
    <tr>
      <td><strong>Qwen3-14B</strong></td>
      <td><code>tg128</code> (tok/s) / Peak VRAM</td>
      <td align="right"><strong>62.6</strong> / <strong>8.94 GB</strong></td>
      <td align="right">52.8 / 10.68 GB</td>
      <td align="right">59.0 / -</td>
      <td align="right">63.1 / 8.86 GB</td>
    </tr>
    <tr>
      <td><strong>Qwen3-32B</strong></td>
      <td><code>pp128</code> / <code>pp512</code> (tok/s)</td>
      <td align="right"><strong>788</strong> / <strong>837</strong></td>
      <td align="right">698 / 824</td>
      <td align="right">483 / 687</td>
      <td align="right">911 / 955</td>
    </tr>
    <tr>
      <td><strong>Qwen3-32B</strong></td>
      <td><code>tg128</code> (tok/s) / Peak VRAM</td>
      <td align="right"><strong>28.8</strong> / <strong>19.42 GB</strong></td>
      <td align="right">23.3 / 39.32 GB</td>
      <td align="right">27.1 / -</td>
      <td align="right">28.7 / 19.19 GB</td>
    </tr>
  </tbody>
</table>

<h4>NVIDIA A100-SXM4-80GB CUDA (<code>Qwen3-8B / 14B / 32B</code>, <code>max_seq=2048</code>)</h4>
<p>Measured on Linux <code>x86_64</code> (<code>sm_80</code>, CUDA 13.0, Mojo 1.3.0) with runtime-guarded aligned vector I/O and bit-exact <code>F16x2</code> W4 GEMV (<code>1,491 GB/s</code> W4 dequantize, <code>947-1,069 GB/s</code> W4 GEMV):</p>
<table>
  <thead>
    <tr>
      <th>Model</th>
      <th>Engine</th>
      <th align="right"><code>pp128</code> (tok/s)</th>
      <th align="right"><code>pp512</code> (tok/s)</th>
      <th align="right"><code>tg128</code> (tok/s)</th>
      <th align="right">Peak VRAM</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Qwen3-8B</strong></td>
      <td><strong>DarkFlameMaster v0.2 W4</strong></td>
      <td align="right"><strong>4,818</strong></td>
      <td align="right"><strong>10,704</strong></td>
      <td align="right"><strong>133.8</strong></td>
      <td align="right"><strong>4.97 GB</strong></td>
    </tr>
    <tr>
      <td><strong>Qwen3-8B</strong></td>
      <td>EXLA 1.1.0 W4 / BF16</td>
      <td align="right">2,824 / 3,784</td>
      <td align="right">8,017 / 8,487</td>
      <td align="right">25.5 / 36.7</td>
      <td align="right">8.45 / 32.45 GiB</td>
    </tr>
    <tr>
      <td><strong>Qwen3-8B</strong></td>
      <td><code>llama.cpp</code> CUDA (Q4_K_M)</td>
      <td align="right">3,388</td>
      <td align="right">4,799</td>
      <td align="right">152.3</td>
      <td align="right">-</td>
    </tr>
    <tr>
      <td><strong>Qwen3-14B</strong></td>
      <td><strong>DarkFlameMaster v0.2 W4</strong></td>
      <td align="right"><strong>2,570</strong></td>
      <td align="right"><strong>5,614</strong></td>
      <td align="right"><strong>88.4</strong></td>
      <td align="right"><strong>8.94 GB</strong></td>
    </tr>
    <tr>
      <td><strong>Qwen3-14B</strong></td>
      <td>EXLA 1.1.0 W4 / BF16</td>
      <td align="right">1,922 / 2,949</td>
      <td align="right">4,944 / 6,361</td>
      <td align="right">16.6 / 27.6</td>
      <td align="right">16.45 / 32.45 GiB</td>
    </tr>
    <tr>
      <td><strong>Qwen3-32B</strong></td>
      <td><strong>DarkFlameMaster v0.2 W4</strong></td>
      <td align="right"><strong>1,136</strong></td>
      <td align="right"><strong>2,451</strong></td>
      <td align="right"><strong>42.8</strong></td>
      <td align="right"><strong>19.42 GB</strong></td>
    </tr>
    <tr>
      <td><strong>Qwen3-32B</strong></td>
      <td>EXLA 1.1.0 W4 / BF16</td>
      <td align="right">953 / 1,522</td>
      <td align="right">2,286 / 2,944</td>
      <td align="right">8.1 / 14.5</td>
      <td align="right">32.45 / 71.77 GiB</td>
    </tr>
  </tbody>
</table>
</details>

## Installation

Add `dark_flame_master` to your dependencies in `mix.exs`:

```elixir
def deps do
  [
    {:dark_flame_master, "~> 0.2.1"}
  ]
end
```

**Native execution vs. optional lowering toolchain:** On Apple Silicon Metal 4 (macOS 26+, Apple10), supported LLM and tensor graphs execute directly through the embedded native Metal 4 bridge with zero external compiler runtime. For CUDA, ROCm, CPU, offline AOT (`mix dfm.compile`), and fallback graphs, DarkFlameMaster currently uses Mojo 1.3+ / MAX 26.8+ as a build-time lowering toolchain (see [Optional Build Toolchain](#optional-build-toolchain) below). Precompiled production releases (`mix release`) never require any external compiler toolchain or Python installed, and standalone pure-CPU releases link only system libc (down to `77 KB` on Alpine ARM64 musl).

## Usage

### Drop-In 1-Line Switch

Point any existing `Nx.defn` module or eager Nx pipeline at DarkFlameMaster without changing your model code (use `device: :cpu` for multi-core CPU):

```elixir
# Compile all Nx.defn calls with DarkFlameMaster
Nx.Defn.default_options(compiler: DarkFlameMaster, device: :gpu)

# Keep eager Nx tensors resident on DarkFlameMaster.Backend
Nx.default_backend({DarkFlameMaster.Backend, device: :gpu})
```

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

### Zero-Copy Pointers, DLPack & Host Callbacks

Exchange CPU or GPU tensors zero-copy via `Nx.to_pointer/2`, `Nx.from_pointer/5`, or `DarkFlameMaster.DLPack` (v0.8 and v1.0 C ABI across all 16 Nx dtypes including FP8), and inspect or integrate host Elixir code inside `Nx.defn` via device-resident `print_value/2`, `:hooks`, and `Nx.runtime_call/3`:

```elixir
alias DarkFlameMaster.DLPack

{:ok, capsule} = DLPack.to_dlpack(gpu_tensor, version: :v1)
{:ok, imported} = DLPack.from_dlpack(capsule, device: :gpu)
```

### Offline AOT Precompilation

Declare `@dfm_aot` targets in your modules and run `mix dfm.compile` to build portable shared libraries and a validated `manifest.etf` into `priv/dfm_kernels`. Production releases load and run those kernels with zero cold start and without any compiler toolchain installed. Pure-CPU kernels without external runtime symbols compile into standalone libraries linking only libc/libm/libSystem (including `77 KB` Alpine ARM64 musl `.so` binaries), while runtime-backed GPU kernels bundle their required runtime libraries automatically:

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

### Optional Custom Mojo Kernels & Lowering Inspection

When using the optional Mojo lowering backend, you can inspect generated Mojo source via `DarkFlameMaster.to_mojo/3`, embed differentiable custom GPU/CPU kernels directly inside `Nx.defn` via `mojo_kernel/2` and `~MOJO` (`g` GPU / `c` CPU compile-time checking, `:scalars`, `:in_place`/`:bitcast` donation, `:zero_outputs`, `:shared_mem_bytes`, `:custom_grad`), or compile standalone kernels with `compile_mojo/2`:

```elixir
IO.puts(DarkFlameMaster.to_mojo(&MyKernels.gelu/1, [Nx.template({1_000_000}, :f32)], device: :cpu))
```

<details>
<summary>Inline `~MOJO` and standalone `compile_mojo/2` examples</summary>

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

</details>

## Sparse MoE and ARM64 CPU Roofline

### Sparse MoE: `Qwen3-30B-A3B-4bit` (`E=128, top_k=8, bf16`)

![Sparse MoE Qwen3-30B-A3B-4bit benchmark on Apple Silicon Metal 4](benchmarks/results/metal4_moe_qwen3_30b_a3b.png)

*1-CTA shared-memory counting sort + Apple Metal 4 MMA achieves 7.4x-9.9x faster unsorted `M=512` MoE projections than EMLX 0.6 and 1.10x faster full 1-layer MoE (`M=512`), with `0.000e+00` bit-exact parity across all 8/8 sorted MMA cases vs Python `mlx 0.33.0`.*

<details>
<summary>Detailed sparse MoE table (Apple Silicon Metal 4 and NVIDIA A100 CUDA)</summary>

<p>Shared bit-identical W4 <code>g64</code> affine fixtures (<code>0.000e+00</code> bit-exact parity across all 8/8 sorted MMA/NAX prefill cases and <code>&lt;= 1 ULP</code> across all 28 cases vs Python <code>mlx 0.33.0</code>). EMLX <code>0.6.0</code> is benchmarked via its native <code>EMLX.gather_qmm</code> <code>eager</code> and <code>hybrid</code> paths:</p>
<table>
  <thead>
    <tr>
      <th>Workload (async / synced, median <code>us</code>)</th>
      <th align="right">DarkFlameMaster v0.2</th>
      <th align="right">EMLX 0.6 <code>eager</code></th>
      <th align="right">EMLX 0.6 <code>hybrid</code></th>
      <th align="right">Python <code>mlx 0.33</code></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Standalone <code>gate_proj</code> <code>M=1</code> (unsorted)</td>
      <td align="right"><strong>22.5</strong> / <strong>143.2</strong></td>
      <td align="right">29.1 / 186.3</td>
      <td align="right">-</td>
      <td align="right">17.1 / 137.0</td>
    </tr>
    <tr>
      <td>Standalone <code>gate_proj</code> <code>M=512</code> (unsorted)</td>
      <td align="right"><strong>551.1</strong> / <strong>777.8</strong></td>
      <td align="right">4,086.5 / 4,341.4</td>
      <td align="right">-</td>
      <td align="right">4,212.1 / 4,454.7</td>
    </tr>
    <tr>
      <td>Standalone <code>down_proj</code> <code>M=512</code> (unsorted)</td>
      <td align="right"><strong>567.2</strong> / <strong>812.5</strong></td>
      <td align="right">5,614.5 / 5,875.2</td>
      <td align="right">-</td>
      <td align="right">7,894.1 / 8,073.1</td>
    </tr>
    <tr>
      <td>Standalone <code>gate_proj</code> / <code>down_proj</code> <code>M=512</code> (sorted)</td>
      <td align="right">568.6 / 564.1</td>
      <td align="right">470.7 / 435.1</td>
      <td align="right">-</td>
      <td align="right">461.6 / 422.1</td>
    </tr>
    <tr>
      <td>Full 1-layer MoE <code>M=1</code></td>
      <td align="right">172.0 / <strong>242.1</strong></td>
      <td align="right">462.8 / 453.2</td>
      <td align="right">161.8 / 328.5</td>
      <td align="right">65.3 / 182.4</td>
    </tr>
    <tr>
      <td>Full 1-layer MoE <code>M=4</code></td>
      <td align="right">242.0 / <strong>387.6</strong></td>
      <td align="right">375.0 / 529.5</td>
      <td align="right">226.1 / 431.2</td>
      <td align="right">187.7 / 297.6</td>
    </tr>
    <tr>
      <td>Full 1-layer MoE <code>M=512</code></td>
      <td align="right"><strong>1,969.2</strong> / 2,186.6</td>
      <td align="right">2,164.2 / 2,364.9</td>
      <td align="right">1,915.4 / 2,154.0</td>
      <td align="right">1,823.5 / 1,935.3</td>
    </tr>
  </tbody>
</table>
<p>On NVIDIA A100-SXM4-40GB CUDA, the same <code>Qwen3-30B-A3B-4bit</code> MoE binary runs <code>M=1</code> standalone <code>gate_proj</code>/<code>down_proj</code> in <code>28.0 / 29.1 us</code> and a full 1-layer MoE block in <code>115.3 us</code> (<code>M=1</code>), <code>260.7 us</code> (<code>M=4</code>), and <code>12,189 us</code> (<code>M=512</code>).</p>
</details>

### ARM64 CPU Roofline (`sdot`/`smmla` Q16 W4) & Zero-Runtime AOT

![ARM64 CPU roofline benchmark for exact Q16 sdot and smmla W4 kernels](benchmarks/results/arm64_cpu_roofline.png)

*Exact 2-pass Q16 ARM64 `dotprod` (`sdot`) and `i8mm` (`smmla`) kernels saturate 80%-104.6% of LPDDR5 STREAM read bandwidth and compile into self-contained zero-Modular-runtime AOT libraries (down to `77.2 KB` on Alpine ARM64 musl).*

<details>
<summary>Detailed ARM64 CPU roofline table</summary>

<p>Exact 2-pass Q16 ARM64 <code>dotprod</code> (<code>sdot</code>) and <code>i8mm</code> (<code>smmla</code>) W4/W8 kernels with a lock-free adaptive-spin <code>DfmCpuPool</code>:</p>
<table>
  <thead>
    <tr>
      <th>ARM64 Hardware Profile</th>
      <th align="right">W4 Decode BW (% STREAM)</th>
      <th align="right">W4 Prefill (<code>M=32</code>)</th>
      <th align="right"><code>Qwen3-0.6B-4bit</code> (<code>pp</code> / <code>tg23</code>)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>18-core Apple Silicon (18T)</td>
      <td align="right">251.4 GB/s (86.0%)</td>
      <td align="right">2,293 GFLOPS (<code>smmla</code>)</td>
      <td align="right">1,148 / 155-172 tok/s</td>
    </tr>
    <tr>
      <td>12-core ARMv9.2 (8 P-cores, 4 KiB)</td>
      <td align="right">41.8 GB/s (104.6%)</td>
      <td align="right">682 GFLOPS (<code>smmla</code>)</td>
      <td align="right">273 / 37.3 tok/s</td>
    </tr>
    <tr>
      <td>4-core ARMv8.2 Cortex-A76 (16 KiB, zero-Mojo AOT)</td>
      <td align="right">11.2 GB/s (80-89%)</td>
      <td align="right">108 GFLOPS (<code>sdot</code>)</td>
      <td align="right">65.0 / 16.8 tok/s</td>
    </tr>
  </tbody>
</table>
</details>

See [BENCHMARKS.md](BENCHMARKS.md) for the full NVIDIA Blackwell (`sm_120a`), A100, and L4 dense kernel comparisons against EXLA, Apple Silicon comparisons against EMLX, and Linux `x86_64` / ARM64 CPU tables.

## Configuration

All runtime options work out of the box with `:auto` defaults, and can be tuned in application config (or matching `DFM_*` environment variables):

```elixir
config :dark_flame_master,
  # GPU memory allocation mode: :auto | :discrete | :unified (env: DFM_GPU_MEMORY_MODE)
  # :auto uses zero-copy host-wrapped memory on Apple Metal, and native device
  # allocations (with pinned staging) on CUDA (including CUDA UMA) and ROCm GPUs.
  gpu_memory_mode: :auto,

  # CPU worker scheduling: :auto | :performance | :all (env: DFM_CPU_SCHEDULING, DFM_CPU_THREADS)
  # :auto aligns thread count with physical cores and cgroup quotas via silico_cpu.
  cpu_scheduling: :auto,

  # Precompiled AOT kernel directory for zero-toolchain production releases (env: DFM_PRECOMPILED_DIR)
  precompiled_dir: {:my_app, "priv/dfm_kernels"}
```

On discrete CUDA/ROCm GPUs, double-buffered pinned host staging defaults to a `32 KiB` threshold and `1 MiB` chunk size and can be tuned at runtime via `DarkFlameMaster.GPU.set_pinned_staging/1` (or `DFM_PINNED_STAGING_THRESHOLD` / `DFM_PINNED_STAGING_CHUNK_BYTES`).

## Optional Build Toolchain

Basic requirements: Elixir `~> 1.17`, Erlang/OTP `25+`, and a C compiler (`cc`, `clang`, or `gcc`). On macOS with Apple Silicon Metal 4, supported native Metal 4 graphs run directly through the embedded bridge without any external compiler runtime; on Linux/macOS build hosts lowering CUDA, ROCm, CPU, offline AOT, or fallback graphs, DarkFlameMaster currently uses Mojo `>= 1.3.0` and MAX `>= 26.8.0` (never needed in precompiled `mix release` deployments). Run `mix dfm.doctor` (`--strict` in CI) to inspect your NIF, hardware topology, native Metal 4 bridge, and optional toolchain.

<details>
<summary>Optional Mojo/MAX build-host setup and config options</summary>

Install into `~/.local/share/mojo-venv` (auto-discovered without modifying `PATH`; requires Python 3.10-3.14):

```sh
uv venv --python 3.12 ~/.local/share/mojo-venv
uv pip install --python ~/.local/share/mojo-venv/bin/python "mojo>=1.3.0" "max>=26.8.0"
mix dfm.doctor
```

On macOS, install Xcode and download the Metal shader compiler once (`xcodebuild -downloadComponent MetalToolchain`). Optional config overrides:

```elixir
config :dark_flame_master,
  mojo_path: "/path/to/mojo", # env: DFM_MOJO_PATH
  mojo_sigils: [check: [:cpu, :gpu], on_error: :raise, on_missing_mojo: :raise]
```

</details>

## Caching & Multi-Node Deployment

By default, compiled kernels live in a user-private cache (`~/Library/Caches/dark_flame_master` on macOS, or `~/.cache/dark_flame_master` on Linux), namespaced by OS, architecture, ABI, and toolchain fingerprint.

For multi-node deployments, baking precompiled kernels into your release with `mix dfm.compile` is strongly preferred over sharing a writable cache directory across nodes. By default, `mix dfm.compile` targets a portable CPU baseline (`x86-64-v2` on x86_64, `apple-m1` on macOS, `generic` on Linux ARM64, and `generic-rv64` on Linux RISC-V 64-bit) and records required ISA features in the manifest so nodes validate compatibility offline before loading.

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

- **Lean 4 formal proofs on Elixir planner invariants (`mix formal`)**: 7 proof suites (`114` theorems, `0 sorry`, blocking in CI, Core Erlang pin-checked) verifying `Coordinator` protocols, `SymDim` algebra, `Hardware` ISA gating, `Donation` safety (including custom kernels, segmented hooks, and MoE weighted combine), `DfmGpuStream` lock-order DAG / wait-graph acyclicity / causal barriers / retired-list liveness models, 3-state `DfmBackingOrigin` / DLPack capsule single-deleter invariants and 16-dtype bijection, and `BufferPlan` static alignment / `place_one` / `valid_plan?` preservation and integer bounds.
- **Pure-C Metal 4 validator fuzzing & C NIF sanitizers**: 20,000-iteration malformed-POD ASan+UBSan fuzzer with replay oracle on `c_src/dfm_metal4_plan_validate.inc`, plus Clang (macOS) and GCC (Linux `x86_64` and `aarch64` 4K/16K) `-Wall -Wextra -Werror` ASan, UBSan, LSan, TSan, and macOS `leaks` (`0` errors, `0` leaks, `0` data races; `nm -gU` exports only `T _nif_init`).
- **CUDA sanitizers**: Quad NVIDIA `compute-sanitizer` (`memcheck`, `initcheck`, `synccheck`, `racecheck`) verified with `0` errors and `0` hazards on A100 across quantized LLM, MoE, custom kernels, `conv2d` backward, DLPack, pinned staging, and 4-stream CUDA execution.

## Platform Support & Current Scope

Verified on physical hardware across:
- macOS Apple Silicon (CPU, Metal GPU, and native embedded Metal 4 bridge on Apple10 / macOS 26+)
- Linux `x86_64` (AVX-512 VNNI, AVX-VNNI, and AVX2 Q16 W4/W8), ARM64 (dotprod `sdot` / i8mm `smmla`, glibc and Alpine ARM64 musl standalone AOT, 4 KiB and 16 KiB page kernels), and RISC-V 64-bit (`rv64gc` cache-blocked standalone AOT) CPUs
- NVIDIA Ampere (`sm_80`), Ada Lovelace (`sm_89`), Hopper (`sm_90`), and Blackwell (`sm_103a`, `sm_120a`, `sm_121a`) GPUs (including up to 8 concurrent CUDA worker streams, FP8 Tensor Cores on Ada/Hopper/Blackwell, automatic `f16` upcast on Ampere, strict IEEE `f32`, `f64`/`c128`, FlashAttention, Split-K FlashDecode, W4A16/W8A16, MoE `gather_matmul`, `kDLCUDA` DLPack with PyTorch, and cuDNN-free `conv2d` forward/backward)
- AMD ROCm/HIP (tested on RDNA 2 APU with ROCm 7.1)

Current scope and limitations:
- **Single-GPU in v0.2**: Multi-GPU P2P execution (`device_id >= 1` coordination) is planned for v0.3.
- **GPU stream concurrency**: NVIDIA CUDA supports up to 8 concurrent GPU worker streams (`DarkFlameMaster.GPU.create_stream/1`). Apple Metal and unprobed backends are pinned to 1 stream when using the Mojo fallback path due to an upstream runtime thread-safety limitation in concurrent `DeviceContext` buffer tracking.
- **Pending physical hardware testing**: AMD CDNA (`gfx942`) and RDNA 3+ GPUs (cross-compiled only).
- **Not supported**: Sub-byte integer types (`:u2`, `:u4`, `:s2`, `:s4`), `:ipc` pointer mode (use `DarkFlameMaster.DLPack` for in-process interop), and `f64`/`c128` on Metal GPUs (both work on CPU and CUDA).

## Running Tests & Benchmarks

```sh
mix test
mix formal
mix run benchmarks/bench.exs
```

See [BENCHMARKS.md](BENCHMARKS.md) for the full Apple Silicon vs EMLX, NVIDIA CUDA vs EXLA, and Linux CPU results.
