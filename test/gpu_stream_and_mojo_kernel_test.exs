defmodule DarkFlameMaster.GpuStreamAndMojoKernelTest do
  use ExUnit.Case, async: false

  import Nx.Defn
  use DarkFlameMaster

  alias DarkFlameMaster.{Backend, Donation, GPU}

  # ---------------------------------------------------------------------------
  # Custom ~MOJO kernels for :scalars, :in_place, :custom_grad, :zero_outputs,
  # GPU prelude auto-imports, symbolic shared_mem_bytes, and multi-output dyn.
  # ---------------------------------------------------------------------------

  defn affine_scalars_gpu_cpu(x, alpha, beta) do
    n = Nx.size(x)

    mojo_kernel([x],
      scalars: [alpha, beta],
      output: Nx.template(Nx.shape(x), :f32),
      grid_dim: {:ceil_div, n, 256},
      block_dim: 256,
      dynamic_args: [n],
      gpu: ~MOJO"""
      def affine_gpu(
          x: Pointer[Float32, MutAnyOrigin],
          dst: Pointer[Float32, MutAnyOrigin],
          alpha: Float32,
          beta: Float32,
          n: Int64,
      ):
          var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
          if idx < Int(n):
              dst[unsafe_offset=idx] = x[unsafe_offset=idx] * alpha + beta
      """g,
      cpu: ~MOJO"""
      def affine_cpu(
          x: Pointer[Float32, MutAnyOrigin],
          dst: Pointer[Float32, MutAnyOrigin],
          alpha: Float32,
          beta: Float32,
          n: Int64,
      ):
          for i in range(Int(n)):
              dst[unsafe_offset=i] = x[unsafe_offset=i] * alpha + beta
      """,
      fallback: fn x_in, a_in, b_in -> Nx.add(Nx.multiply(x_in, a_in), b_in) end
    )
  end

  defn all_gpu_scalar_dtypes(x, sf32, sf16, sbf16, ss8, ss16, ss32, ss64, su8, su16, su32, su64) do
    n = Nx.size(x)

    mojo_kernel([x],
      scalars: [sf32, sf16, sbf16, ss8, ss16, ss32, ss64, su8, su16, su32, su64],
      output: Nx.template(Nx.shape(x), :f32),
      grid_dim: {:ceil_div, n, 64},
      block_dim: 64,
      dynamic_args: [n],
      gpu: ~MOJO"""
      def multi_dtype_gpu(
          x: Pointer[Float32, MutAnyOrigin],
          dst: Pointer[Float32, MutAnyOrigin],
          sf32: Float32,
          sf16: Float16,
          sbf16: BFloat16,
          ss8: Int8,
          ss16: Int16,
          ss32: Int32,
          ss64: Int64,
          su8: UInt8,
          su16: UInt16,
          su32: UInt32,
          su64: UInt64,
          n: Int64,
      ):
          var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
          if idx < Int(n):
              var acc = (
                  x[unsafe_offset=idx]
                  + sf32
                  + Float32(sf16)
                  + Float32(sbf16)
                  + Float32(ss8)
                  + Float32(ss16)
                  + Float32(ss32)
                  + Float32(ss64)
                  + Float32(su8)
                  + Float32(su16)
                  + Float32(su32)
                  + Float32(su64)
              )
              dst[unsafe_offset=idx] = acc
      """g,
      cpu: ~MOJO"""
      def multi_dtype_cpu(
          x: Pointer[Float32, MutAnyOrigin],
          dst: Pointer[Float32, MutAnyOrigin],
          sf32: Float32,
          sf16: Float16,
          sbf16: BFloat16,
          ss8: Int8,
          ss16: Int16,
          ss32: Int32,
          ss64: Int64,
          su8: UInt8,
          su16: UInt16,
          su32: UInt32,
          su64: UInt64,
          n: Int64,
      ):
          for i in range(Int(n)):
              dst[unsafe_offset=i] = (
                  x[unsafe_offset=i]
                  + sf32
                  + Float32(sf16)
                  + Float32(sbf16)
                  + Float32(ss8)
                  + Float32(ss16)
                  + Float32(ss32)
                  + Float32(ss64)
                  + Float32(su8)
                  + Float32(su16)
                  + Float32(su32)
                  + Float32(su64)
              )
      """
    )
  end

  defn f64_scalar_cpu(x, sf64) do
    n = Nx.size(x)

    mojo_kernel([x],
      scalars: [sf64],
      output: Nx.template(Nx.shape(x), :f64),
      dynamic_args: [n],
      cpu: ~MOJO"""
      def add_f64_cpu(
          x: Pointer[Float64, MutAnyOrigin],
          dst: Pointer[Float64, MutAnyOrigin],
          s: Float64,
          n: Int64,
      ):
          for i in range(Int(n)):
              dst[unsafe_offset=i] = x[unsafe_offset=i] + s
      """
    )
  end

  defn device_computed_scalar_kernel(x) do
    mean_s = Nx.mean(x)
    n = Nx.size(x)

    mojo_kernel([x],
      scalars: [mean_s],
      output: Nx.template(Nx.shape(x), :f32),
      grid_dim: {:ceil_div, n, 64},
      block_dim: 64,
      dynamic_args: [n],
      gpu: ~MOJO"""
      def sub_mean_gpu(
          x: Pointer[Float32, MutAnyOrigin],
          dst: Pointer[Float32, MutAnyOrigin],
          m: Float32,
          n: Int64,
      ):
          var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
          if idx < Int(n):
              dst[unsafe_offset=idx] = x[unsafe_offset=idx] - m
      """g,
      cpu: ~MOJO"""
      def sub_mean_cpu(
          x: Pointer[Float32, MutAnyOrigin],
          dst: Pointer[Float32, MutAnyOrigin],
          m: Float32,
          n: Int64,
      ):
          for i in range(Int(n)):
              dst[unsafe_offset=i] = x[unsafe_offset=i] - m
      """
    )
  end

  defn while_and_cond_scalar_kernel(x, step, flag) do
    n = Nx.size(x)

    {_, out, _, _} =
      while {i = Nx.tensor(0, type: :s32), acc = x, step = step, flag = flag}, i < 3 do
        next_acc =
          if flag > 0 do
            mojo_kernel([acc],
              scalars: [i, step],
              output: Nx.template(Nx.shape(acc), :f32),
              grid_dim: {:ceil_div, n, 64},
              block_dim: 64,
              dynamic_args: [n],
              gpu: ~MOJO"""
              def step_add_gpu(
                  x: Pointer[Float32, MutAnyOrigin],
                  dst: Pointer[Float32, MutAnyOrigin],
                  iter_i: Int32,
                  step_v: Float32,
                  n: Int64,
              ):
                  var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
                  if idx < Int(n):
                      dst[unsafe_offset=idx] = x[unsafe_offset=idx] + Float32(iter_i + 1) * step_v
              """g,
              cpu: ~MOJO"""
              def step_add_cpu(
                  x: Pointer[Float32, MutAnyOrigin],
                  dst: Pointer[Float32, MutAnyOrigin],
                  iter_i: Int32,
                  step_v: Float32,
                  n: Int64,
              ):
                  for j in range(Int(n)):
                      dst[unsafe_offset=j] = x[unsafe_offset=j] + Float32(iter_i + 1) * step_v
              """
            )
          else
            acc
          end

        {i + 1, next_acc, step, flag}
      end

    out
  end

  defn gpu_launch_with_scalars(x, scale) do
    n = Nx.size(x)

    mojo_kernel([x],
      scalars: [scale],
      output: Nx.template(Nx.shape(x), :f32),
      dynamic_args: [n],
      gpu: ~MOJO"""
      def launch_scale_k(
          x: Pointer[Float32, MutAnyOrigin],
          dst: Pointer[Float32, MutAnyOrigin],
          s: Float32,
          n: Int64,
      ):
          var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
          if idx < Int(n):
              dst[unsafe_offset=idx] = x[unsafe_offset=idx] * s
      """g,
      gpu_launch: ~MOJO"""
      var blocks = (Int(dyn_0) + 63) // 64
      ctx[].enqueue_function[launch_scale_k](in_0, out_0, scalar_0, dyn_0, grid_dim=blocks, block_dim=64)
      """
    )
  end

  defn inplace_scale_strict(x, factor) do
    n = Nx.size(x)

    mojo_kernel([x],
      scalars: [factor],
      in_place: true,
      output: Nx.template(Nx.shape(x), :f32),
      grid_dim: {:ceil_div, n, 256},
      block_dim: 256,
      dynamic_args: [n],
      gpu: ~MOJO"""
      def inplace_mul_gpu(
          x: Pointer[Float32, MutAnyOrigin],
          dst: Pointer[Float32, MutAnyOrigin],
          f: Float32,
          n: Int64,
      ):
          var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
          if idx < Int(n):
              dst[unsafe_offset=idx] = x[unsafe_offset=idx] * f
      """g
    )
  end

  defn inplace_bitcast_f32_to_u32(x) do
    n = Nx.size(x)

    mojo_kernel([x],
      in_place: [{0, 0, :bitcast}],
      output: Nx.template(Nx.shape(x), :u32),
      grid_dim: {:ceil_div, n, 256},
      block_dim: 256,
      dynamic_args: [n],
      gpu: ~MOJO"""
      def f32_bits_gpu(
          x: Pointer[Float32, MutAnyOrigin],
          dst: Pointer[UInt32, MutAnyOrigin],
          n: Int64,
      ):
          var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
          if idx < Int(n):
              dst[unsafe_offset=idx] = bitcast[DType.uint32, 1](x[unsafe_offset=idx])
      """g
    )
  end

  defn inplace_aliased_inputs(x) do
    n = Nx.size(x)
    x_view = Nx.reshape(x, {n})

    mojo_kernel([x, x_view],
      in_place: [{0, 0}],
      output: Nx.template(Nx.shape(x), :f32),
      grid_dim: {:ceil_div, n, 64},
      block_dim: 64,
      dynamic_args: [n],
      gpu: ~MOJO"""
      def add_pair_gpu(
          a: Pointer[Float32, MutAnyOrigin],
          b: Pointer[Float32, MutAnyOrigin],
          dst: Pointer[Float32, MutAnyOrigin],
          n: Int64,
      ):
          var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
          if idx < Int(n):
              dst[unsafe_offset=idx] = a[unsafe_offset=idx] + b[unsafe_offset=idx]
      """g
    )
  end

  defn custom_bwd_mul_kernel(ans, g, alpha) do
    n = Nx.size(g)

    mojo_kernel([ans, g],
      scalars: [alpha],
      output: Nx.template(Nx.shape(g), :f32),
      grid_dim: {:ceil_div, n, 256},
      block_dim: 256,
      dynamic_args: [n],
      gpu: ~MOJO"""
      def bwd_k_gpu(
          a: Pointer[Float32, MutAnyOrigin],
          g: Pointer[Float32, MutAnyOrigin],
          dx: Pointer[Float32, MutAnyOrigin],
          alpha: Float32,
          n: Int64,
      ):
          var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
          if idx < Int(n):
              # Forward is y = alpha * x^2 -> dy/dx = 2 * alpha * x, and here we verify ans usage:
              # actually test y = exp_like or y = alpha * x + 1 -> using ans: g * alpha + 0 * a
              dx[unsafe_offset=idx] = g[unsafe_offset=idx] * alpha + a[unsafe_offset=idx] * Float32(0.0)
      """g,
      cpu: ~MOJO"""
      def bwd_k_cpu(
          a: Pointer[Float32, MutAnyOrigin],
          g: Pointer[Float32, MutAnyOrigin],
          dx: Pointer[Float32, MutAnyOrigin],
          alpha: Float32,
          n: Int64,
      ):
          for i in range(Int(n)):
              dx[unsafe_offset=i] = g[unsafe_offset=i] * alpha + a[unsafe_offset=i] * Float32(0.0)
      """
    )
  end

  # Forward y = alpha * x^2 with learnable scalar alpha and Mojo backward kernel
  defn differentiable_square_scale(x, alpha) do
    n = Nx.size(x)

    mojo_kernel([x],
      scalars: [alpha],
      output: Nx.template(Nx.shape(x), :f32),
      grid_dim: {:ceil_div, n, 256},
      block_dim: 256,
      dynamic_args: [n],
      gpu: ~MOJO"""
      def sq_scale_gpu(
          x: Pointer[Float32, MutAnyOrigin],
          dst: Pointer[Float32, MutAnyOrigin],
          alpha: Float32,
          n: Int64,
      ):
          var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
          if idx < Int(n):
              var v = x[unsafe_offset=idx]
              dst[unsafe_offset=idx] = alpha * v * v
      """g,
      cpu: ~MOJO"""
      def sq_scale_cpu(
          x: Pointer[Float32, MutAnyOrigin],
          dst: Pointer[Float32, MutAnyOrigin],
          alpha: Float32,
          n: Int64,
      ):
          for i in range(Int(n)):
              var v = x[unsafe_offset=i]
              dst[unsafe_offset=i] = alpha * v * v
      """,
      custom_grad:
        {[x, alpha],
         fn ans, g ->
           # dy/dx = 2 * alpha * x, dy/dalpha = sum(g * x^2) = sum(g * ans / alpha)
           dx = custom_bwd_mul_kernel(ans, Nx.multiply(2.0, Nx.multiply(g, x)), alpha)
           dalpha = Nx.sum(Nx.multiply(g, Nx.multiply(x, x)))
           [dx, dalpha]
         end}
    )
  end

  # Exclude non-differentiable integer index input via explicit grad_inputs
  defn gather_scale_with_int_idx(x, idx) do
    n = Nx.size(idx)

    mojo_kernel([x, idx],
      output: Nx.template(Nx.shape(idx), :f32),
      grid_dim: {:ceil_div, n, 64},
      block_dim: 64,
      dynamic_args: [n],
      gpu: ~MOJO"""
      def gather_k_gpu(
          x: Pointer[Float32, MutAnyOrigin],
          idx: Pointer[Int32, MutAnyOrigin],
          dst: Pointer[Float32, MutAnyOrigin],
          n: Int64,
      ):
          var i = Int(block_idx.x * block_dim.x + thread_idx.x)
          if i < Int(n):
              dst[unsafe_offset=i] = x[unsafe_offset=Int(idx[unsafe_offset=i])] * Float32(3.0)
      """g,
      cpu: ~MOJO"""
      def gather_k_cpu(
          x: Pointer[Float32, MutAnyOrigin],
          idx: Pointer[Int32, MutAnyOrigin],
          dst: Pointer[Float32, MutAnyOrigin],
          n: Int64,
      ):
          for i in range(Int(n)):
              dst[unsafe_offset=i] = x[unsafe_offset=Int(idx[unsafe_offset=i])] * Float32(3.0)
      """,
      custom_grad:
        {[x],
         fn g ->
           dx =
             Nx.indexed_add(
               Nx.broadcast(0.0, Nx.shape(x)),
               Nx.new_axis(idx, -1),
               Nx.multiply(g, 3.0)
             )

           [dx]
         end}
    )
  end

  # Shorthand custom_grad (arity-1) takes precedence over :fallback
  defn custom_grad_overrides_fallback(x) do
    n = Nx.size(x)

    mojo_kernel([x],
      output: Nx.template(Nx.shape(x), :f32),
      grid_dim: {:ceil_div, n, 64},
      block_dim: 64,
      dynamic_args: [n],
      gpu: ~MOJO"""
      def id_k_gpu(
          x: Pointer[Float32, MutAnyOrigin],
          dst: Pointer[Float32, MutAnyOrigin],
          n: Int64,
      ):
          var i = Int(block_idx.x * block_dim.x + thread_idx.x)
          if i < Int(n):
              dst[unsafe_offset=i] = x[unsafe_offset=i]
      """g,
      cpu: ~MOJO"""
      def id_k_cpu(
          x: Pointer[Float32, MutAnyOrigin],
          dst: Pointer[Float32, MutAnyOrigin],
          n: Int64,
      ):
          for i in range(Int(n)):
              dst[unsafe_offset=i] = x[unsafe_offset=i]
      """,
      fallback: fn t -> t end,
      custom_grad: fn g -> [Nx.multiply(g, 7.0)] end
    )
  end

  # Multi-output custom_grad (arity-2 receives tuple ans and tuple g)
  defn multi_output_custom_grad(x) do
    n = Nx.size(x)

    mojo_kernel([x],
      output: {Nx.template(Nx.shape(x), :f32), Nx.template(Nx.shape(x), :f32)},
      grid_dim: {:ceil_div, n, 64},
      block_dim: 64,
      dynamic_args: [n],
      gpu: ~MOJO"""
      def split_scale_gpu(
          x: Pointer[Float32, MutAnyOrigin],
          o0: Pointer[Float32, MutAnyOrigin],
          o1: Pointer[Float32, MutAnyOrigin],
          n: Int64,
      ):
          var i = Int(block_idx.x * block_dim.x + thread_idx.x)
          if i < Int(n):
              var v = x[unsafe_offset=i]
              o0[unsafe_offset=i] = v * Float32(2.0)
              o1[unsafe_offset=i] = v * Float32(5.0)
      """g,
      cpu: ~MOJO"""
      def split_scale_cpu(
          x: Pointer[Float32, MutAnyOrigin],
          o0: Pointer[Float32, MutAnyOrigin],
          o1: Pointer[Float32, MutAnyOrigin],
          n: Int64,
      ):
          for i in range(Int(n)):
              var v = x[unsafe_offset=i]
              o0[unsafe_offset=i] = v * Float32(2.0)
              o1[unsafe_offset=i] = v * Float32(5.0)
      """,
      custom_grad: fn {a0, a1}, {g0, g1} ->
        [
          Nx.add(
            Nx.multiply(g0, 2.0),
            Nx.add(Nx.multiply(g1, 5.0), Nx.multiply(0.0, Nx.add(a0, a1)))
          )
        ]
      end
    )
  end

  # Atomic histogram using :zero_outputs + ~MOJO"""..."""g prelude (no manual :imports!)
  defn atomic_histogram_kernel(indices) do
    n = Nx.size(indices)

    mojo_kernel([indices],
      output: Nx.template({8}, :u32),
      zero_outputs: true,
      grid_dim: {:ceil_div, n, 64},
      block_dim: 64,
      dynamic_args: [n],
      gpu: ~MOJO"""
      def hist_gpu(
          idx: Pointer[Int32, MutAnyOrigin],
          bins: Pointer[UInt32, MutAnyOrigin],
          n: Int64,
      ):
          var i = Int(block_idx.x * block_dim.x + thread_idx.x)
          if i < Int(n):
              var b = Int(idx[unsafe_offset=i]) & 7
              _ = Atomic[UInt32].fetch_add(bins.unsafe_offset(b), UInt32(1))
      """g,
      cpu: ~MOJO"""
      def hist_cpu(
          idx: Pointer[Int32, MutAnyOrigin],
          bins: Pointer[UInt32, MutAnyOrigin],
          n: Int64,
      ):
          for i in range(Int(n)):
              var b = Int(idx[unsafe_offset=i]) & 7
              bins[unsafe_offset=b] += UInt32(1)
      """
    )
  end

  # Dynamic multi-output kernel with symbolic shared_mem_bytes + grid_dim from output 1 + full GPU prelude
  defn dynamic_smem_multi_output_gpu(x) do
    rows = Nx.axis_size(x, 0)
    cols = Nx.axis_size(x, 1)
    # Output 0 has shape {rows}, Output 1 has shape {rows, cols}.
    # grid_dim uses Output 1's element count (rows * cols) and shared_mem_bytes = cols * 4.
    mojo_kernel([x],
      output: {Nx.template({rows}, :f32), Nx.template({rows, cols}, :f32)},
      grid_dim: {:ceil_div, rows * cols, 32},
      block_dim: 32,
      shared_mem_bytes: cols * 4,
      dynamic_args: [rows, cols],
      gpu: ~MOJO"""
      def prelude_dyn_gpu(
          x: Pointer[Float32, MutAnyOrigin],
          row_out: Pointer[Float32, MutAnyOrigin],
          full_out: Pointer[Float32, MutAnyOrigin],
          rows: Int64,
          cols: Int64,
      ):
          var smem = external_memory[Float32, address_space=AddressSpace.shared, alignment=4]()
          var tid = Int(thread_idx.x)
          var gid = Int(block_idx.x * block_dim.x + thread_idx.x)
          var total = Int(rows * cols)
          var val = Float32(0.0)
          if gid < total:
              val = x[unsafe_offset=gid]
          if tid < Int(cols):
              smem[unsafe_offset=tid] = val
          barrier()
          var wsum = warp_sum(val)
          _ = wsum
          _ = grid_dim.x
          _ = WARP_SIZE
          if gid < total:
              full_out[unsafe_offset=gid] = val + Float32(1.0)
              if gid % Int(cols) == 0:
                  row_out[unsafe_offset=gid // Int(cols)] = val
      """g
    )
  end

  defn heavy_gpu_matmul_work(a, b) do
    # Multiple chained matmuls to keep GPU busy while measuring DirtyIo latency
    c1 = Nx.dot(a, b)
    c2 = Nx.dot(c1, b)
    Nx.add(c1, c2)
  end

  defn inplace_with_custom_grad(x) do
    n = Nx.size(x)

    mojo_kernel([x],
      in_place: true,
      output: Nx.template(Nx.shape(x), :f32),
      grid_dim: {:ceil_div, n, 64},
      block_dim: 64,
      dynamic_args: [n],
      gpu: ~MOJO"""
      def inplace_sq_gpu(
          x: Pointer[Float32, MutAnyOrigin],
          dst: Pointer[Float32, MutAnyOrigin],
          n: Int64,
      ):
          var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
          if idx < Int(n):
              var v = x[unsafe_offset=idx]
              dst[unsafe_offset=idx] = v * v
      """g,
      cpu: ~MOJO"""
      def inplace_sq_cpu(
          x: Pointer[Float32, MutAnyOrigin],
          dst: Pointer[Float32, MutAnyOrigin],
          n: Int64,
      ):
          for i in range(Int(n)):
              var v = x[unsafe_offset=i]
              dst[unsafe_offset=i] = v * v
      """,
      custom_grad: fn g -> [Nx.multiply(2.0, Nx.multiply(g, x))] end
    )
  end

  defn selective_zero_outputs_kernel(x) do
    n = Nx.size(x)

    mojo_kernel([x],
      output: {Nx.template(Nx.shape(x), :f32), Nx.template(Nx.shape(x), :f32)},
      zero_outputs: [1],
      grid_dim: {:ceil_div, n, 64},
      block_dim: 64,
      dynamic_args: [n],
      gpu: ~MOJO"""
      def sel_zero_gpu(
          x: Pointer[Float32, MutAnyOrigin],
          o0: Pointer[Float32, MutAnyOrigin],
          o1: Pointer[Float32, MutAnyOrigin],
          n: Int64,
      ):
          var i = Int(block_idx.x * block_dim.x + thread_idx.x)
          if i < Int(n):
              o0[unsafe_offset=i] = x[unsafe_offset=i] + Float32(10.0)
              if i % 2 == 0:
                  o1[unsafe_offset=i] = o1[unsafe_offset=i] + x[unsafe_offset=i]
      """g,
      cpu: ~MOJO"""
      def sel_zero_cpu(
          x: Pointer[Float32, MutAnyOrigin],
          o0: Pointer[Float32, MutAnyOrigin],
          o1: Pointer[Float32, MutAnyOrigin],
          n: Int64,
      ):
          for i in range(Int(n)):
              o0[unsafe_offset=i] = x[unsafe_offset=i] + Float32(10.0)
              if i % 2 == 0:
                  o1[unsafe_offset=i] = o1[unsafe_offset=i] + x[unsafe_offset=i]
      """
    )
  end

  defn empty_zero_outputs_kernel(x) do
    mojo_kernel([x],
      output: Nx.template({0}, :f32),
      zero_outputs: true,
      grid_dim: 1,
      block_dim: 1,
      gpu: ~MOJO"""
      def empty_zero_gpu(
          _x: Pointer[Float32, MutAnyOrigin],
          _dst: Pointer[Float32, MutAnyOrigin],
      ):
          pass
      """g,
      cpu: ~MOJO"""
      def empty_zero_cpu(
          _x: Pointer[Float32, MutAnyOrigin],
          _dst: Pointer[Float32, MutAnyOrigin],
      ):
          pass
      """
    )
  end

  # ===========================================================================
  # GPU Worker Streams, DirtyIo Isolation, and Crash Safety
  # ===========================================================================

  describe "DfmGpuStream worker threads and DirtyIo isolation" do
    @tag :gpu
    test "16 concurrent heavy GPU callers do not starve :file DirtyIo operations" do
      a = Nx.iota({256, 256}, type: :f32) |> Nx.divide(256.0 * 256.0)
      b = Nx.iota({256, 256}, type: :f32) |> Nx.divide(256.0 * 256.0)
      f = DarkFlameMaster.jit(&heavy_gpu_matmul_work/2, device: :gpu)
      # Warmup compilation so concurrency tests steady-state GPU dispatch
      expected = f.(a, b) |> Nx.backend_transfer(Nx.BinaryBackend)

      tmp_path =
        Path.join(System.tmp_dir!(), "dfm_dirty_io_probe_#{System.unique_integer([:positive])}")

      File.write!(tmp_path, :binary.copy(<<42>>, 65_536))

      try do
        gpu_tasks =
          for _ <- 1..16 do
            Task.async(fn ->
              res = f.(a, b) |> Nx.backend_transfer(Nx.BinaryBackend)
              assert Nx.all_close(res, expected, atol: 1.0e-3) |> Nx.to_number() == 1
            end)
          end

        io_latencies_us =
          for _ <- 1..64 do
            t0 = System.monotonic_time(:microsecond)
            {:ok, data} = :file.read_file(tmp_path)
            t1 = System.monotonic_time(:microsecond)
            assert byte_size(data) == 65_536
            t1 - t0
          end

        Enum.each(gpu_tasks, &Task.await(&1, 60_000))

        max_io_us = Enum.max(io_latencies_us)

        # DirtyIo file reads must complete in well under 250 ms even under 16 concurrent GPU callers
        assert max_io_us < 250_000,
               "DirtyIo :file read appeared starved behind GPU callers: max=#{max_io_us} us"
      after
        File.rm(tmp_path)
      end
    end

    @tag :gpu
    test "abrupt caller Process.exit(:kill) mid-flight leaks 0 bytes VRAM and leaves stream healthy" do
      a = Nx.iota({256, 256}, type: :f32) |> Nx.divide(256.0 * 256.0)
      b = Nx.iota({256, 256}, type: :f32) |> Nx.divide(256.0 * 256.0)
      f = DarkFlameMaster.jit(&heavy_gpu_matmul_work/2, device: :gpu, output_backend: Backend)

      # Warmup and establish steady-state baseline VRAM (ignoring unrelated cached plans from prior tests)
      _ = f.(a, b)
      {:ok, s0} = GPU.stream(0, device_id: 0)
      assert :ok == GPU.sync_stream(s0)
      Enum.each(Process.list(), &:erlang.garbage_collect/1)
      :ok = GPU.free_pooled_memory(device_id: 0)
      assert :ok == GPU.sync_stream(s0)
      {:ok, info_before} = GPU.memory_info(device_id: 0)

      # Spawn 24 caller processes (each producing a 256 KiB output buffer) and kill them abruptly
      pids =
        for i <- 1..24 do
          spawn(fn ->
            res = f.(a, b)
            _ = rem(i, 2) == 0 and Nx.to_binary(res)
          end)
        end

      for {pid, i} <- Enum.with_index(pids) do
        if rem(i, 3) == 0, do: Process.sleep(1)
        Process.exit(pid, :kill)
      end

      # Wait for worker queue to drain and GC dead refs
      assert :ok == GPU.sync_stream(s0)
      Process.sleep(50)
      Enum.each(Process.list(), &:erlang.garbage_collect/1)
      assert :ok == GPU.free_pooled_memory(device_id: 0)
      assert :ok == GPU.sync_stream(s0)

      {:ok, info} = GPU.memory_info(device_id: 0)

      assert info.live_bytes <= info_before.live_bytes,
             "expected 0 leaked VRAM bytes after caller kills (before=#{info_before.live_bytes}, after=#{info.live_bytes}): #{inspect(info)}"

      # Stream remains completely healthy after abrupt caller deaths
      out = f.(a, b) |> Nx.backend_transfer(Nx.BinaryBackend)
      assert Nx.shape(out) == {256, 256}
    end

    @tag :gpu
    test "stream management API respects backend max_streams and large unified >1MB upload works" do
      {:ok, dev_info} = GPU.device_info(device_id: 0)

      {:ok, init_streams} = GPU.stream_count(device_id: 0)
      assert init_streams >= 1
      {:ok, s0} = GPU.stream(0, device_id: 0)
      assert :ok == GPU.sync_stream(s0)
      assert {:error, :invalid_stream} == GPU.stream(99, device_id: 0)

      # Compile & smoke-test ABI v5 kernel on Stream 0 across all GPU backends (Metal, CUDA, HIP).
      ms_src = """
      from std.ffi import c_int
      from std.memory import alloc, Layout
      from max.gpu.host import DeviceContext, DeviceBuffer
      from max.gpu import block_idx, block_dim, thread_idx

      def _ms_add_bias(
          src: Pointer[Float32, MutAnyOrigin],
          dst: Pointer[Float32, MutAnyOrigin],
          n: Int64,
          bias: Float32,
      ):
          var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
          if idx < Int(n):
              dst[unsafe_offset=idx] = src[unsafe_offset=idx] + bias

      struct _MsState(Movable):
          var _fn_0: UInt64

          def __init__(out self, ctx: DeviceContext[]) raises:
              self._fn_0 = 0
              var f = ctx.compile_function[_ms_add_bias]()
              var p = alloc(Layout[type_of(f)](length=1)).unsafe_leak()
              p.unsafe_write(f^)
              self._fn_0 = UInt64(Int(p))

          def __deinit__(deinit self):
              if self._fn_0 != 0:
                  var _d = Pointer[DeviceContext[], MutAnyOrigin](unsafe_from_address=Int(self._fn_0))
                  var _fp = Pointer[type_of(_d[].compile_function[_ms_add_bias]()), MutAnyOrigin](unsafe_from_address=Int(self._fn_0))
                  _fp.unsafe_deinit_pointee()
                  _fp.unsafe_free()
                  self._fn_0 = 0

      @export("dfm_gpu_init")
      def dfm_gpu_init(ctx_addr: UInt64) abi("C") -> UInt64:
          try:
              var ctx = Pointer[DeviceContext[], MutAnyOrigin](unsafe_from_address=Int(ctx_addr))
              var st = _MsState(ctx[])
              var p = alloc(Layout[_MsState](length=1)).unsafe_leak()
              p.unsafe_write(st^)
              return UInt64(Int(p))
          except:
              return UInt64(0)

      @export("dfm_gpu_destroy")
      def dfm_gpu_destroy(st_addr: UInt64) abi("C") -> c_int:
          if st_addr == 0:
              return 0
          var p = Pointer[_MsState, MutAnyOrigin](unsafe_from_address=Int(st_addr))
          p.unsafe_deinit_pointee()
          p.unsafe_free()
          return 0

      @export("dfm_gpu_exec")
      def dfm_gpu_exec(
          ctx_addr: UInt64,
          st_addr: UInt64,
          scratch_addr: UInt64,
          inputs: Pointer[UInt64, MutAnyOrigin],
          outputs: Pointer[UInt64, MutAnyOrigin],
          scalars: Pointer[UInt64, MutAnyOrigin],
          dims: Pointer[Int64, MutAnyOrigin],
          num_dims: Int64,
          do_sync: c_int,
      ) abi("C") -> c_int:
          _ = scratch_addr
          _ = scalars
          _ = num_dims
          try:
              var ctx = Pointer[DeviceContext[], MutAnyOrigin](unsafe_from_address=Int(ctx_addr))
              var st = Pointer[_MsState, MutAnyOrigin](unsafe_from_address=Int(st_addr))
              var fp = Pointer[type_of(ctx[].compile_function[_ms_add_bias]()), MutAnyOrigin](unsafe_from_address=Int(st[]._fn_0))
              var sb = Pointer[DeviceBuffer[DType.uint8], MutAnyOrigin](unsafe_from_address=Int(inputs[unsafe_offset=0]))
              var db = Pointer[DeviceBuffer[DType.uint8], MutAnyOrigin](unsafe_from_address=Int(outputs[unsafe_offset=0]))
              var n = dims[unsafe_offset=0]
              var bias = Float32(dims[unsafe_offset=1])
              ctx[].enqueue_function(
                  fp[],
                  sb[].unsafe_ptr().unsafe_bitcast[Float32]().unsafe_origin_cast[MutUntrackedOrigin](),
                  db[].unsafe_ptr().unsafe_bitcast[Float32]().unsafe_origin_cast[MutUntrackedOrigin](),
                  n,
                  bias,
                  grid_dim=(Int(n) + 127) // 128,
                  block_dim=128,
              )
              if do_sync != 0:
                  ctx[].synchronize()
              return 0
          except:
              return -1
      """

      {:ok, ms_k} = GPU.compile_kernel(ms_src, device_id: 0)
      seed_bin = for i <- 0..255, into: <<>>, do: <<i * 1.0::float-little-32>>
      {:ok, seed_buf} = GPU.from_binary(seed_bin, device_id: 0)

      {:ok, [smoke_out]} =
        GPU.invoke(ms_k.ctx, ms_k.ref, [seed_buf], [1024], 0, {256, 5}, :device, [], 0)

      {:ok, <<sm0::float-little-32, sm1::float-little-32, _::binary>>} = GPU.to_binary(smoke_out)
      assert_in_delta sm0, 5.0, 1.0e-5
      assert_in_delta sm1, 6.0, 1.0e-5
      :ok = GPU.deallocate(smoke_out)

      cond do
        dev_info.api == "metal" ->
          assert init_streams == 1
          assert GPU.max_streams(device_id: 0) == {:ok, 1}
          assert {:error, :single_stream_backend} == GPU.create_stream(device_id: 0)

        dev_info.api == "cuda" ->
          assert GPU.max_streams(device_id: 0) == {:ok, 8}

          {:ok, s1} =
            if init_streams < 2 do
              {:ok, ref1, idx1} = GPU.create_stream(device_id: 0)
              assert idx1 == init_streams
              assert GPU.stream_count(device_id: 0) == {:ok, init_streams + 1}
              {:ok, ref1}
            else
              GPU.stream(1, device_id: 0)
            end

          assert :ok == GPU.sync_stream(s1)

          # Stream 0 -> Stream 1 -> Stream 0 RAW causal chain without manual syncs
          {:ok, [b0]} =
            GPU.invoke(ms_k.ctx, ms_k.ref, [seed_buf], [1024], 0, {256, 10}, :device_async, [], 0)

          {:ok, [b1]} =
            GPU.invoke(ms_k.ctx, ms_k.ref, [b0], [1024], 0, {256, 20}, :device_async, [], 1)

          {:ok, [b2]} =
            GPU.invoke(ms_k.ctx, ms_k.ref, [b1], [1024], 0, {256, 30}, :device_async, [], 0)

          # Unsynced writer_stream == 1 tensor read via Nx.to_binary
          t_s1 = %Nx.Tensor{
            data: %Backend{ref: b1, device: :gpu, device_id: 0},
            type: {:f, 32},
            shape: {256},
            names: [nil]
          }

          assert Nx.to_flat_list(Nx.slice(t_s1, [0], [4])) == [30.0, 31.0, 32.0, 33.0]

          {:ok, <<b2_0::float-little-32, b2_1::float-little-32, _::binary>>} = GPU.to_binary(b2)
          assert_in_delta b2_0, 60.0, 1.0e-5
          assert_in_delta b2_1, 61.0, 1.0e-5

          # Fresh unsynced :device_async on Stream 1 right before Nx.to_pointer
          {:ok, [b1_ptr]} =
            GPU.invoke(ms_k.ctx, ms_k.ref, [b0], [1024], 0, {256, 25}, :device_async, [], 1)

          t_ptr = %Nx.Tensor{
            data: %Backend{ref: b1_ptr, device: :gpu, device_id: 0},
            type: {:f, 32},
            shape: {256},
            names: [nil]
          }

          ptr_s1 = Nx.to_pointer(t_ptr)
          assert ptr_s1.address > 0 and ptr_s1.data_size == 1024
          assert Nx.to_flat_list(Nx.slice(t_ptr, [0], [4])) == [35.0, 36.0, 37.0, 38.0]

          # Fresh unsynced :device_async on Stream 1 right before DLPack.to_dlpack
          {:ok, [b1_dl]} =
            GPU.invoke(ms_k.ctx, ms_k.ref, [b0], [1024], 0, {256, 40}, :device_async, [], 1)

          t_dl = %Nx.Tensor{
            data: %Backend{ref: b1_dl, device: :gpu, device_id: 0},
            type: {:f, 32},
            shape: {256},
            names: [nil]
          }

          {:ok, cap_s1} = DarkFlameMaster.DLPack.to_dlpack(t_dl, version: :v1)
          {:ok, imp_s1} = DarkFlameMaster.DLPack.from_dlpack(cap_s1, device: :gpu)
          assert Nx.to_pointer(imp_s1).address == Nx.to_pointer(t_dl).address
          assert Nx.to_flat_list(Nx.slice(imp_s1, [0], [4])) == [50.0, 51.0, 52.0, 53.0]

          :ok = Nx.backend_deallocate(imp_s1)
          :ok = Nx.backend_deallocate(t_dl)
          :ok = Nx.backend_deallocate(t_ptr)
          :ok = Nx.backend_deallocate(t_s1)
          :ok = GPU.deallocate(b0)
          :ok = GPU.deallocate(b2)
          assert :ok == GPU.free_pooled_memory(device_id: 0)
          {:ok, post_clear} = GPU.memory_info(device_id: 0)
          assert post_clear.retired_bytes == 0
          assert post_clear.pooled_bytes == 0

        true ->
          assert init_streams == 1
          {:ok, max_s} = GPU.max_streams(device_id: 0)
          assert max_s == 1
      end

      :ok = GPU.deallocate(seed_buf)

      # Exercise >1 MB unified DirtyCpu upload path (2 MB = 524,288 f32 elements)
      big_bin = for i <- 0..524_287, into: <<>>, do: <<i * 0.25::float-little-32>>
      assert byte_size(big_bin) == 2 * 1024 * 1024
      {:ok, big_buf} = GPU.from_binary(big_bin, device_id: 0)
      {:ok, roundtrip} = GPU.to_binary(big_buf)
      assert roundtrip == big_bin
    end
  end

  # ===========================================================================
  # Custom Mojo Kernels: :scalars, :in_place, :custom_grad, :zero_outputs
  # ===========================================================================

  describe "mojo_kernel :scalars dual-path ABI" do
    test "CPU supports all 12 scalar dtypes (including f64) and while/cond capture" do
      x = Nx.tensor([1.0, 2.0, 3.0, 4.0], type: :f32)
      f = DarkFlameMaster.jit(&affine_scalars_gpu_cpu/3, device: :cpu)

      assert_all_close(f.(x, Nx.tensor(2.0, type: :f32), Nx.tensor(10.0, type: :f32)), [
        12.0,
        14.0,
        16.0,
        18.0
      ])

      assert_all_close(f.(x, Nx.tensor(-3.0, type: :f32), Nx.tensor(1.5, type: :f32)), [
        -1.5,
        -4.5,
        -7.5,
        -10.5
      ])

      # All 11 non-f64 scalar dtypes on CPU
      f_all = DarkFlameMaster.jit(&all_gpu_scalar_dtypes/12, device: :cpu)

      res =
        f_all.(
          x,
          Nx.tensor(1.5, type: :f32),
          Nx.tensor(0.5, type: :f16),
          Nx.tensor(0.25, type: :bf16),
          Nx.tensor(-2, type: :s8),
          Nx.tensor(3, type: :s16),
          Nx.tensor(-4, type: :s32),
          Nx.tensor(5, type: :s64),
          Nx.tensor(1, type: :u8),
          Nx.tensor(2, type: :u16),
          Nx.tensor(3, type: :u32),
          Nx.tensor(4, type: :u64)
        )

      # sum of scalars = 1.5 + 0.5 + 0.25 - 2 + 3 - 4 + 5 + 1 + 2 + 3 + 4 = 14.25
      assert_all_close(res, [15.25, 16.25, 17.25, 18.25])

      # f64 scalar on CPU
      x64 = Nx.tensor([1.0, 2.0], type: :f64)
      f64 = DarkFlameMaster.jit(&f64_scalar_cpu/2, device: :cpu)
      assert_all_close(f64.(x64, Nx.tensor(0.125, type: :f64)), [1.125, 2.125])

      # Device-computed scalar (Nx.mean) on CPU
      f_mean = DarkFlameMaster.jit(&device_computed_scalar_kernel/1, device: :cpu)
      assert_all_close(f_mean.(x), [-1.5, -0.5, 0.5, 1.5])

      # while/cond scalar capture on CPU (adds 1*step + 2*step + 3*step = 6*step)
      f_wc = DarkFlameMaster.jit(&while_and_cond_scalar_kernel/3, device: :cpu)

      assert_all_close(f_wc.(x, Nx.tensor(0.5, type: :f32), Nx.tensor(1, type: :s32)), [
        4.0,
        5.0,
        6.0,
        7.0
      ])

      assert_all_close(f_wc.(x, Nx.tensor(0.5, type: :f32), Nx.tensor(0, type: :s32)), [
        1.0,
        2.0,
        3.0,
        4.0
      ])

      # Fallback works on Nx.Defn.Evaluator with scalars
      ev =
        Nx.Defn.jit_apply(
          &affine_scalars_gpu_cpu/3,
          [x, Nx.tensor(2.0, type: :f32), Nx.tensor(3.0, type: :f32)],
          compiler: Nx.Defn.Evaluator
        )

      assert_all_close(ev, [5.0, 7.0, 9.0, 11.0])
    end

    @tag :gpu
    test "GPU dual-path :scalars supports host 0-VRAM scalars, device 0-D tensors, all dtypes, while/cond, and :gpu_launch" do
      x = Nx.tensor([1.0, 2.0, 3.0, 4.0], type: :f32)
      f = DarkFlameMaster.jit(&affine_scalars_gpu_cpu/3, device: :gpu)

      # Host 0-D scalars: changing values uses same compiled binary
      assert_all_close(f.(x, Nx.tensor(2.0, type: :f32), Nx.tensor(10.0, type: :f32)), [
        12.0,
        14.0,
        16.0,
        18.0
      ])

      assert_all_close(f.(x, Nx.tensor(-3.0, type: :f32), Nx.tensor(1.5, type: :f32)), [
        -1.5,
        -4.5,
        -7.5,
        -10.5
      ])

      # Same compiled function accepts GPU-resident 0-D scalar tensors with zero GPU->CPU sync!
      x_gpu = Nx.backend_transfer(x, {Backend, device: :gpu})
      a_gpu = Nx.backend_transfer(Nx.tensor(4.0, type: :f32), {Backend, device: :gpu})
      b_gpu = Nx.backend_transfer(Nx.tensor(-1.0, type: :f32), {Backend, device: :gpu})
      out_gpu = f.(x_gpu, a_gpu, b_gpu)
      assert_all_close(out_gpu, [3.0, 7.0, 11.0, 15.0])

      # Eager mode auto-wraps plain numbers onto host without GPU alloc
      eager_out =
        mojo_kernel([x_gpu],
          scalars: [2.5, -0.5],
          output: Nx.template({4}, :f32),
          grid_dim: 1,
          block_dim: 64,
          dynamic_args: [4],
          gpu: ~MOJO"""
          def eager_aff_gpu(
              x: Pointer[Float32, MutAnyOrigin],
              dst: Pointer[Float32, MutAnyOrigin],
              a: Float32,
              b: Float32,
              n: Int64,
          ):
              var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
              if idx < Int(n):
                  dst[unsafe_offset=idx] = x[unsafe_offset=idx] * a + b
          """g
        )

      assert_all_close(eager_out, [2.0, 4.5, 7.0, 9.5])

      # All 11 GPU scalar dtypes
      f_all = DarkFlameMaster.jit(&all_gpu_scalar_dtypes/12, device: :gpu)

      res =
        f_all.(
          x,
          Nx.tensor(1.5, type: :f32),
          Nx.tensor(0.5, type: :f16),
          Nx.tensor(0.25, type: :bf16),
          Nx.tensor(-2, type: :s8),
          Nx.tensor(3, type: :s16),
          Nx.tensor(-4, type: :s32),
          Nx.tensor(5, type: :s64),
          Nx.tensor(1, type: :u8),
          Nx.tensor(2, type: :u16),
          Nx.tensor(3, type: :u32),
          Nx.tensor(4, type: :u64)
        )

      assert_all_close(res, [15.25, 16.25, 17.25, 18.25])

      # Device-computed 0-D scalar (Nx.mean) on GPU
      f_mean = DarkFlameMaster.jit(&device_computed_scalar_kernel/1, device: :gpu)
      assert_all_close(f_mean.(x_gpu), [-1.5, -0.5, 0.5, 1.5])

      # while/cond with loop-varying device scalar + loop-invariant host scalar on GPU
      f_wc = DarkFlameMaster.jit(&while_and_cond_scalar_kernel/3, device: :gpu)

      assert_all_close(f_wc.(x_gpu, Nx.tensor(0.5, type: :f32), Nx.tensor(1, type: :s32)), [
        4.0,
        5.0,
        6.0,
        7.0
      ])

      assert_all_close(f_wc.(x_gpu, Nx.tensor(0.5, type: :f32), Nx.tensor(0, type: :s32)), [
        1.0,
        2.0,
        3.0,
        4.0
      ])

      # :gpu_launch scalar_0 binding (both host and GPU scalar)
      f_launch = DarkFlameMaster.jit(&gpu_launch_with_scalars/2, device: :gpu)
      assert_all_close(f_launch.(x_gpu, Nx.tensor(3.0, type: :f32)), [3.0, 6.0, 9.0, 12.0])
      assert_all_close(f_launch.(x_gpu, a_gpu), [4.0, 8.0, 12.0, 16.0])
    end

    test "validates :scalars shape and dtype strictly" do
      x = Nx.template({4}, :f32)

      assert_raise ArgumentError, ~r/0-D scalar tensor/, fn ->
        DarkFlameMaster.CustomKernel.do_mojo_kernel([x],
          scalars: [Nx.template({2}, :f32)],
          output: x,
          cpu: "def k(): pass"
        )
      end

      assert_raise ArgumentError, ~r/:scalars type .* is not supported/, fn ->
        DarkFlameMaster.CustomKernel.do_mojo_kernel([x],
          scalars: [Nx.template({}, :c64)],
          output: x,
          cpu: "def k(): pass"
        )
      end

      assert_raise ArgumentError, ~r/at most 64 scalar arguments/, fn ->
        too_many = List.duplicate(Nx.template({}, :f32), 65)

        DarkFlameMaster.CustomKernel.do_mojo_kernel([x],
          scalars: too_many,
          output: x,
          cpu: "def k(): pass"
        )
      end

      assert_raise ArgumentError, ~r/flat non-empty tuple/, fn ->
        DarkFlameMaster.CustomKernel.do_mojo_kernel([x],
          output: {{x, x}, x},
          cpu: "def k(): pass"
        )
      end

      assert_raise ArgumentError, ~r/input\[0\] must be an %Nx\.Tensor\{\}/, fn ->
        DarkFlameMaster.CustomKernel.do_mojo_kernel([:not_a_tensor],
          output: x,
          cpu: "def k(): pass"
        )
      end
    end
  end

  describe "mojo_kernel :in_place opt-in buffer donation" do
    test "validates strict shape/type, :bitcast byte equality, bijectivity, and :zero_outputs mutual exclusion" do
      x_f32 = Nx.template({4}, :f32)
      x_u32 = Nx.template({4}, :u32)
      x_f16 = Nx.template({4}, :f16)

      # Strict mismatch hints at :bitcast
      assert_raise ArgumentError, ~r/pass \{0, 0, :bitcast\}/, fn ->
        DarkFlameMaster.CustomKernel.do_mojo_kernel([x_f32],
          in_place: true,
          output: x_u32,
          gpu: "def k(): pass",
          grid_dim: 1,
          block_dim: 4
        )
      end

      # :bitcast rejects mismatched byte size
      assert_raise ArgumentError, ~r/requires equal byte sizes/, fn ->
        DarkFlameMaster.CustomKernel.do_mojo_kernel([x_f32],
          in_place: [{0, 0, :bitcast}],
          output: x_f16,
          gpu: "def k(): pass",
          grid_dim: 1,
          block_dim: 4
        )
      end

      # in_place: true rejects multi-output kernels
      assert_raise ArgumentError, ~r/only valid for single-output/, fn ->
        DarkFlameMaster.CustomKernel.do_mojo_kernel([x_f32],
          in_place: true,
          output: {x_f32, x_f32},
          gpu: "def k(): pass",
          grid_dim: 1,
          block_dim: 4
        )
      end

      # Non-bijective input donation rejected
      assert_raise ArgumentError, ~r/donated to more than one output/, fn ->
        DarkFlameMaster.CustomKernel.do_mojo_kernel([x_f32],
          in_place: [{0, 0}, {1, 0}],
          output: {x_f32, x_f32},
          gpu: "def k(): pass",
          grid_dim: 1,
          block_dim: 4
        )
      end

      # Overlap with :zero_outputs rejected
      assert_raise ArgumentError, ~r/:zero_outputs and :in_place cannot share/, fn ->
        DarkFlameMaster.CustomKernel.do_mojo_kernel([x_f32],
          in_place: true,
          zero_outputs: true,
          output: x_f32,
          gpu: "def k(): pass",
          grid_dim: 1,
          block_dim: 4
        )
      end
    end

    test "Donation.plan enables donation only for declared non-aliased :in_place pairs" do
      don_x = Nx.donatable(Nx.template({16}, :f32))
      s = Nx.template({}, :f32)

      # Undeclared (default) -> rejected
      g_no = DarkFlameMaster.to_graph(&affine_scalars_gpu_cpu/3, [don_x, s, s], device: :gpu)
      assert Donation.plan(g_no) == [-1]

      # Declared strict -> donated (slot 0)
      g_yes = DarkFlameMaster.to_graph(&inplace_scale_strict/2, [don_x, s], device: :gpu)
      assert Donation.plan(g_yes) == [0]

      # Declared bitcast f32 -> u32 -> donated (slot 0)
      g_bc = DarkFlameMaster.to_graph(&inplace_bitcast_f32_to_u32/1, [don_x], device: :gpu)
      assert Donation.plan(g_bc) == [0]

      # Self-aliased via reshape (:view_alias) -> rejected!
      g_alias = DarkFlameMaster.to_graph(&inplace_aliased_inputs/1, [don_x], device: :gpu)
      assert Donation.plan(g_alias) == [-1]
    end

    @tag :gpu
    test "GPU :in_place (defn, eager, and :bitcast) mutates buffer in-place with zero fresh VRAM allocation" do
      f_strict =
        DarkFlameMaster.jit(&inplace_scale_strict/2, device: :gpu, output_backend: Backend)

      f_bc =
        DarkFlameMaster.jit(&inplace_bitcast_f32_to_u32/1, device: :gpu, output_backend: Backend)

      # Warmup
      warm =
        Nx.backend_transfer(Nx.tensor([1.0, 2.0, 3.0, 4.0], type: :f32), {Backend, device: :gpu})

      warm_out1 = f_strict.(Nx.donatable(warm), Nx.tensor(2.0, type: :f32))
      assert :ok = Nx.backend_deallocate(warm_out1)

      warm2 =
        Nx.backend_transfer(Nx.tensor([1.0, -2.0, 0.5, 4.0], type: :f32), {Backend, device: :gpu})

      warm_out2 = f_bc.(Nx.donatable(warm2))
      assert :ok = Nx.backend_deallocate(warm_out2)
      :erlang.garbage_collect()
      assert :ok = GPU.sync()

      # defn strict in-place: zero extra VRAM allocation & input ref deallocated
      x =
        Nx.backend_transfer(Nx.tensor([1.0, 2.0, 3.0, 4.0], type: :f32), {Backend, device: :gpu})

      {:ok, info_before} = GPU.memory_info(device_id: 0)
      y = f_strict.(Nx.donatable(x), Nx.tensor(3.0, type: :f32))
      {:ok, info_after} = GPU.memory_info(device_id: 0)
      assert info_after.live_bytes == info_before.live_bytes
      assert_all_close(y, [3.0, 6.0, 9.0, 12.0])
      assert {:error, :buffer_deallocated} == GPU.to_binary(x.data.ref)

      # defn bitcast in-place f32 -> u32
      xb =
        Nx.backend_transfer(Nx.tensor([1.0, -2.0, 0.5, 0.0], type: :f32), {Backend, device: :gpu})

      {:ok, bc_before} = GPU.memory_info(device_id: 0)
      yb = f_bc.(Nx.donatable(xb))
      {:ok, bc_after} = GPU.memory_info(device_id: 0)
      assert bc_after.live_bytes == bc_before.live_bytes
      assert Nx.to_flat_list(yb) == [0x3F800000, 0xC0000000, 0x3F000000, 0x00000000]
      assert {:error, :buffer_deallocated} == GPU.to_binary(xb.data.ref)
      assert :ok = Nx.backend_deallocate(yb)

      # Eager mode preserves donatable? on declared target input and donates in-place!
      run_eager = fn t ->
        mojo_kernel([t],
          in_place: true,
          output: Nx.template({4}, :f32),
          grid_dim: 1,
          block_dim: 64,
          dynamic_args: [4],
          gpu: ~MOJO"""
          def eager_inc_gpu(
              a: Pointer[Float32, MutAnyOrigin],
              dst: Pointer[Float32, MutAnyOrigin],
              n: Int64,
          ):
              var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
              if idx < Int(n):
                  dst[unsafe_offset=idx] = a[unsafe_offset=idx] + Float32(10.0)
          """g
        )
      end

      # Warmup eager kernel cache
      _ =
        run_eager.(
          Nx.donatable(
            Nx.backend_transfer(
              Nx.tensor([0.0, 0.0, 0.0, 0.0], type: :f32),
              {Backend, device: :gpu}
            )
          )
        )

      :erlang.garbage_collect()
      :ok = GPU.free_pooled_memory(device_id: 0)

      xe =
        Nx.backend_transfer(Nx.tensor([1.0, 2.0, 3.0, 4.0], type: :f32), {Backend, device: :gpu})

      {:ok, e_before} = GPU.memory_info(device_id: 0)
      ye = run_eager.(Nx.donatable(xe))
      {:ok, e_after} = GPU.memory_info(device_id: 0)
      assert e_after.live_bytes == e_before.live_bytes
      assert_all_close(ye, [11.0, 12.0, 13.0, 14.0])
      assert {:error, :buffer_deallocated} == GPU.to_binary(xe.data.ref)

      # Eager :in_place with duplicate inputs [x, x] and reshaped view alias must NOT corrupt input
      run_eager_pair = fn a, b ->
        mojo_kernel([a, b],
          in_place: [{0, 0}],
          output: Nx.template({4}, :f32),
          grid_dim: 1,
          block_dim: 64,
          dynamic_args: [4],
          gpu: ~MOJO"""
          def eager_pair_gpu(
              a: Pointer[Float32, MutAnyOrigin],
              b: Pointer[Float32, MutAnyOrigin],
              dst: Pointer[Float32, MutAnyOrigin],
              n: Int64,
          ):
              var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
              if idx < Int(n):
                  dst[unsafe_offset=idx] = a[unsafe_offset=idx] * Float32(2.0) + b[unsafe_offset=idx]
          """g
        )
      end

      xd =
        Nx.backend_transfer(Nx.tensor([1.0, 2.0, 3.0, 4.0], type: :f32), {Backend, device: :gpu})

      yd = run_eager_pair.(Nx.donatable(xd), xd)
      assert_all_close(yd, [3.0, 6.0, 9.0, 12.0])
      assert_all_close(xd, [1.0, 2.0, 3.0, 4.0])

      xr =
        Nx.backend_transfer(
          Nx.tensor([[1.0, 2.0], [3.0, 4.0]], type: :f32),
          {Backend, device: :gpu}
        )

      xr_flat = Nx.reshape(xr, {4})
      yr = run_eager_pair.(Nx.donatable(xr_flat), xr)
      assert_all_close(yr, [3.0, 6.0, 9.0, 12.0])
      assert_all_close(xr, [[1.0, 2.0], [3.0, 4.0]])
    end

    @tag :gpu
    test "back-to-back pipelined donated invocations under tight memory_limit perform 0 extra allocs and 0 spurious OOMs" do
      # 1 MiB f32 tensor (262,144 elements)
      n = 262_144
      f = DarkFlameMaster.jit(&inplace_scale_strict/2, device: :gpu, output_backend: Backend)

      # Warmup compiled binary before installing tight memory_limit
      warm = Nx.backend_transfer(Nx.broadcast(1.0, {n}), {Backend, device: :gpu})
      _ = f.(Nx.donatable(warm), Nx.tensor(1.0, type: :f32))
      warm = nil
      _ = warm
      :erlang.garbage_collect()
      :ok = GPU.free_pooled_memory(device_id: 0)
      :ok = GPU.sync(device_id: 0)

      {:ok, base_info} = GPU.memory_info(device_id: 0)
      x0 = Nx.backend_transfer(Nx.broadcast(1.0, {n}), {Backend, device: :gpu})
      {:ok, with_x_info} = GPU.memory_info(device_id: 0)
      tensor_alloc = with_x_info.live_bytes - base_info.live_bytes
      assert tensor_alloc >= n * 4

      # Set memory_limit strictly below live_bytes + tensor_alloc (so any missed donation OOMs!)
      tight_limit = with_x_info.live_bytes + div(tensor_alloc, 2)
      prev_limit = with_x_info.memory_limit
      prev_cache = with_x_info.cache_limit

      try do
        :ok = GPU.set_memory_limit(tight_limit, device_id: 0)
        :ok = GPU.set_cache_limit(0, device_id: 0)

        alloc_seq_before = with_x_info.alloc_seq
        scale = Nx.tensor(1.001, type: :f32)

        final =
          Enum.reduce(1..64, x0, fn _, acc ->
            f.(Nx.donatable(acc), scale)
          end)

        {:ok, after_info} = GPU.memory_info(device_id: 0)
        assert after_info.alloc_seq == alloc_seq_before
        assert after_info.live_bytes == with_x_info.live_bytes
        expected = :math.pow(1.001, 64)
        first_elem = final |> Nx.slice([0], [1]) |> Nx.to_flat_list() |> hd()
        assert_in_delta first_elem, expected, 1.0e-3
      after
        :ok = GPU.set_memory_limit(prev_limit, device_id: 0)
        :ok = GPU.set_cache_limit(prev_cache, device_id: 0)
      end
    end
  end

  describe "mojo_kernel :custom_grad reverse-mode differentiation" do
    test "CPU differentiable forward+backward ~MOJO kernels, learnable scalars, int-index exclusion, multi-output, and precedence" do
      x = Nx.tensor([1.0, 2.0, 3.0, 4.0], type: :f32)
      alpha = Nx.tensor(2.5, type: :f32)

      # Forward + backward (Mojo kernel) w.r.t. BOTH x and scalar alpha
      vg =
        DarkFlameMaster.jit(
          fn a, s ->
            Nx.Defn.value_and_grad({a, s}, fn {xx, ss} ->
              Nx.sum(differentiable_square_scale(xx, ss))
            end)
          end,
          device: :cpu
        )

      {val, {dx, dalpha}} = vg.(x, alpha)
      # y = 2.5 * [1, 4, 9, 16] -> sum = 75.0
      # dy/dx = 2 * 2.5 * [1, 2, 3, 4] = [5, 10, 15, 20]
      # dy/dalpha = sum([1, 4, 9, 16]) = 30.0
      assert_in_delta Nx.to_number(val), 75.0, 1.0e-4
      assert_all_close(dx, [5.0, 10.0, 15.0, 20.0])
      assert_in_delta Nx.to_number(dalpha), 30.0, 1.0e-4

      # Non-differentiable integer index excluded cleanly
      idx = Nx.tensor([0, 2, 2, 1], type: :s32)

      g_gather =
        DarkFlameMaster.jit(
          fn a, ii -> Nx.Defn.grad(a, fn xx -> Nx.sum(gather_scale_with_int_idx(xx, ii)) end) end,
          device: :cpu
        )

      assert_all_close(g_gather.(x, idx), [3.0, 3.0, 6.0, 0.0])

      # :custom_grad takes precedence over :fallback (returns 7.0 instead of fallback's 1.0)
      g_prec =
        DarkFlameMaster.jit(
          fn a -> Nx.Defn.grad(a, fn xx -> Nx.sum(custom_grad_overrides_fallback(xx)) end) end,
          device: :cpu
        )

      assert_all_close(g_prec.(x), [7.0, 7.0, 7.0, 7.0])

      # Multi-output custom_grad
      g_multi =
        DarkFlameMaster.jit(
          fn a ->
            Nx.Defn.grad(a, fn xx ->
              {o0, o1} = multi_output_custom_grad(xx)
              Nx.add(Nx.sum(o0), Nx.sum(o1))
            end)
          end,
          device: :cpu
        )

      assert_all_close(g_multi.(x), [7.0, 7.0, 7.0, 7.0])

      # :in_place + :custom_grad: backward reads forward input x, so donation must be suppressed
      # and both forward value and gradient must be exact!
      vg_ip_cpu =
        DarkFlameMaster.jit(
          fn a ->
            Nx.Defn.value_and_grad(a, fn xx -> Nx.sum(inplace_with_custom_grad(xx)) end)
          end,
          device: :cpu
        )

      {val_ip, grad_ip} = vg_ip_cpu.(Nx.donatable(x))
      assert_in_delta Nx.to_number(val_ip), 30.0, 1.0e-4
      assert_all_close(grad_ip, [2.0, 4.0, 6.0, 8.0])
    end

    @tag :gpu
    test "GPU differentiable forward+backward ~MOJO kernels, learnable scalars, int-index exclusion, multi-output, and :in_place + :custom_grad" do
      x = Nx.tensor([1.0, 2.0, 3.0, 4.0], type: :f32)
      alpha = Nx.tensor(2.5, type: :f32)

      vg =
        DarkFlameMaster.jit(
          fn a, s ->
            Nx.Defn.value_and_grad({a, s}, fn {xx, ss} ->
              Nx.sum(differentiable_square_scale(xx, ss))
            end)
          end,
          device: :gpu
        )

      {val, {dx, dalpha}} = vg.(x, alpha)
      assert_in_delta Nx.to_number(val), 75.0, 1.0e-4
      assert_all_close(dx, [5.0, 10.0, 15.0, 20.0])
      assert_in_delta Nx.to_number(dalpha), 30.0, 1.0e-4

      idx = Nx.tensor([0, 2, 2, 1], type: :s32)

      g_gather =
        DarkFlameMaster.jit(
          fn a, ii -> Nx.Defn.grad(a, fn xx -> Nx.sum(gather_scale_with_int_idx(xx, ii)) end) end,
          device: :gpu
        )

      assert_all_close(g_gather.(x, idx), [3.0, 3.0, 6.0, 0.0])

      g_multi =
        DarkFlameMaster.jit(
          fn a ->
            Nx.Defn.grad(a, fn xx ->
              {o0, o1} = multi_output_custom_grad(xx)
              Nx.add(Nx.sum(o0), Nx.sum(o1))
            end)
          end,
          device: :gpu
        )

      assert_all_close(g_multi.(x), [7.0, 7.0, 7.0, 7.0])

      # GPU :in_place + :custom_grad suppresses donation when backward reads forward input
      x_gpu = Nx.backend_transfer(x, {Backend, device: :gpu})

      vg_ip_gpu =
        DarkFlameMaster.jit(
          fn a ->
            Nx.Defn.value_and_grad(a, fn xx -> Nx.sum(inplace_with_custom_grad(xx)) end)
          end,
          device: :gpu
        )

      {val_ip, grad_ip} = vg_ip_gpu.(Nx.donatable(x_gpu))
      assert_in_delta Nx.to_number(val_ip), 30.0, 1.0e-4
      assert_all_close(grad_ip, [2.0, 4.0, 6.0, 8.0])
    end

    test "validates :custom_grad membership and return arity, and catches non-first Expr without fallback" do
      # Two distinct Expr inputs with identical shape: unrelated tensor in grad_inputs must be rejected
      bad_member_fn = fn a, b ->
        mojo_kernel([a],
          output: Nx.template(Nx.shape(a), :f32),
          cpu:
            "def k(x: Pointer[Float32, MutAnyOrigin], y: Pointer[Float32, MutAnyOrigin]): pass",
          custom_grad: {[b], fn g -> [g] end}
        )
      end

      assert_raise ArgumentError, ~r/must belong to inputs \+\+ scalars/, fn ->
        Nx.Defn.jit_apply(
          bad_member_fn,
          [Nx.tensor([1.0, 2.0], type: :f32), Nx.tensor([3.0, 4.0], type: :f32)],
          compiler: DarkFlameMaster,
          device: :cpu
        )
      end

      # Wrong returned gradient list length raises ArgumentError during grad tracing
      bad_grad_fn = fn t ->
        Nx.Defn.grad(t, fn xx ->
          mojo_kernel([xx],
            output: Nx.template(Nx.shape(xx), :f32),
            cpu:
              "def k(x: Pointer[Float32, MutAnyOrigin], y: Pointer[Float32, MutAnyOrigin]): pass",
            custom_grad: fn g -> [g, g] end
          )
          |> Nx.sum()
        end)
      end

      assert_raise ArgumentError, ~r/:custom_grad must return a list of 1 %Nx\.Tensor\{\}/, fn ->
        Nx.Defn.jit_apply(bad_grad_fn, [Nx.tensor([1.0, 2.0], type: :f32)],
          compiler: DarkFlameMaster,
          device: :cpu
        )
      end

      # Non-first input is Expr (first input is concrete constant) without fallback/custom_grad still raises
      non_first_expr = fn s ->
        Nx.Defn.grad(s, fn ss ->
          mojo_kernel([Nx.tensor([1.0, 2.0], type: :f32)],
            scalars: [ss],
            output: Nx.template({2}, :f32),
            cpu:
              "def k(x: Pointer[Float32, MutAnyOrigin], y: Pointer[Float32, MutAnyOrigin], a: Float32): pass"
          )
          |> Nx.sum()
        end)
      end

      assert_raise ArgumentError,
                   ~r/not differentiable without a :fallback or :custom_grad/,
                   fn ->
                     Nx.Defn.jit_apply(non_first_expr, [Nx.tensor(2.0, type: :f32)],
                       compiler: DarkFlameMaster,
                       device: :cpu
                     )
                   end

      # Duplicate grad_inputs raises ArgumentError
      dup_grad_fn = fn a ->
        mojo_kernel([a],
          output: Nx.template(Nx.shape(a), :f32),
          cpu:
            "def k(x: Pointer[Float32, MutAnyOrigin], y: Pointer[Float32, MutAnyOrigin]): pass",
          custom_grad: {[a, a], fn g -> [g, g] end}
        )
      end

      assert_raise ArgumentError, ~r/contains duplicate tensor/, fn ->
        Nx.Defn.jit_apply(dup_grad_fn, [Nx.tensor([1.0, 2.0], type: :f32)],
          compiler: DarkFlameMaster,
          device: :cpu
        )
      end
    end
  end

  describe ":zero_outputs, ~MOJO g prelude completeness, and dynamic multi-output/shared_mem_bytes" do
    test "CPU :zero_outputs initializes buffer before atomic/histogram accumulation, selective multi-output, and 0-size output" do
      f = DarkFlameMaster.jit(&atomic_histogram_kernel/1, device: :cpu)
      idx = Nx.tensor([0, 2, 2, 1, 2, 7, 0, 5], type: :s32)
      assert Nx.to_flat_list(f.(idx)) == [2, 1, 3, 0, 0, 1, 0, 1]
      # Second call with different indices proves zeroing runs on every invocation
      idx2 = Nx.tensor([3, 3, 4], type: :s32)
      assert Nx.to_flat_list(f.(idx2)) == [0, 0, 0, 2, 1, 0, 0, 0]

      f_sel = DarkFlameMaster.jit(&selective_zero_outputs_kernel/1, device: :cpu)
      {o0, o1} = f_sel.(Nx.tensor([1.0, 2.0, 3.0, 4.0], type: :f32))
      assert_all_close(o0, [11.0, 12.0, 13.0, 14.0])
      assert_all_close(o1, [1.0, 0.0, 3.0, 0.0])

      f_empty = DarkFlameMaster.jit(&empty_zero_outputs_kernel/1, device: :cpu)
      out_empty = f_empty.(Nx.tensor([1.0, 2.0], type: :f32))
      assert Nx.shape(out_empty) == {0}
    end

    @tag :gpu
    test "GPU :zero_outputs atomic histogram, selective multi-output, 0-size output, and dynamic symbolic shared_mem_bytes" do
      f_hist = DarkFlameMaster.jit(&atomic_histogram_kernel/1, device: :gpu)
      idx1 = Nx.tensor([0, 2, 2, 1, 2, 7, 0, 5], type: :s32)
      idx2 = Nx.tensor([3, 3, 4], type: :s32)
      assert Nx.to_flat_list(f_hist.(idx1)) == [2, 1, 3, 0, 0, 1, 0, 1]
      assert Nx.to_flat_list(f_hist.(idx2)) == [0, 0, 0, 2, 1, 0, 0, 0]

      f_sel = DarkFlameMaster.jit(&selective_zero_outputs_kernel/1, device: :gpu)
      {o0, o1} = f_sel.(Nx.tensor([1.0, 2.0, 3.0, 4.0], type: :f32))
      assert_all_close(o0, [11.0, 12.0, 13.0, 14.0])
      assert_all_close(o1, [1.0, 0.0, 3.0, 0.0])

      f_empty = DarkFlameMaster.jit(&empty_zero_outputs_kernel/1, device: :gpu)
      out_empty = f_empty.(Nx.tensor([1.0, 2.0], type: :f32))
      assert Nx.shape(out_empty) == {0}

      # Compile dynamic GPU kernel with symbolic shared_mem_bytes (cols * 4),
      # multi-output ceil_candidates (output 1 shape {rows, cols}), and full GPU prelude
      dyn_fn =
        DarkFlameMaster.compile(
          &dynamic_smem_multi_output_gpu/1,
          [DarkFlameMaster.dyn({:rows, :cols}, :f32)],
          device: :gpu
        )

      for {r, c} <- [{3, 8}, {5, 16}, {7, 24}] do
        inp = Nx.iota({r, c}, type: :f32)
        {row_out, full_out} = dyn_fn.(inp)
        assert Nx.shape(row_out) == {r}
        assert Nx.shape(full_out) == {r, c}
        expected_rows = for i <- 0..(r - 1), do: i * c * 1.0
        assert_all_close(row_out, expected_rows)
        assert_all_close(full_out, Nx.add(inp, 1.0))
      end
    end
  end

  defp assert_all_close(actual, expected) when is_list(expected) do
    assert_all_close(actual, Nx.tensor(expected, type: actual.type))
  end

  defp assert_all_close(actual, %Nx.Tensor{} = expected) do
    a = Nx.backend_transfer(actual, Nx.BinaryBackend) |> Nx.as_type(:f32)
    e = Nx.backend_transfer(expected, Nx.BinaryBackend) |> Nx.as_type(:f32)

    assert Nx.all_close(a, e, atol: 1.0e-3, rtol: 1.0e-3) |> Nx.to_number() == 1,
           "expected #{inspect(Nx.to_flat_list(e))}, got #{inspect(Nx.to_flat_list(a))}"
  end
end
