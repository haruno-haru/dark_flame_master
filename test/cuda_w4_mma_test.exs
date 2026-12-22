defmodule DarkFlameMaster.CudaW4MmaTest do
  use ExUnit.Case, async: false

  import Nx.Defn

  alias DarkFlameMaster.{Codegen, Dynamic, GPU, Quantization, QuantizedWeight, Toolchain}

  @gpu_backend {DarkFlameMaster.Backend, device: :gpu}

  defmodule Ops do
    import Nx.Defn

    defn qmm(x, qw) do
      Quantization.matmul(x, qw)
    end

    defn qmm_res(x, qw, res) do
      Nx.add(Quantization.matmul(x, qw), res)
    end

    defn qmm_self_x(x, qw) do
      Nx.add(Quantization.matmul(x, qw), x)
    end

    defn qmm_bias_1d(x, qw, bias) do
      Nx.add(Quantization.matmul(x, qw), bias)
    end

    defn qmm_unaligned_slice(x_flat, qw) do
      x = Nx.slice(x_flat, [3], [33 * 64]) |> Nx.reshape({33, 64})
      Quantization.matmul(x, qw)
    end

    defn qmm_two_layer_chain(x, qw1, qw2, res) do
      h = Quantization.matmul(x, qw1)
      h_act = Nx.multiply(h, Nx.sigmoid(h))
      Nx.add(Quantization.matmul(h_act, qw2), res)
    end

    defn moe_unsorted(x, qw, rhs_idx) do
      Quantization.gather_matmul(x, qw, rhs_idx)
    end

    defn moe_sorted(x, qw, rhs_idx) do
      Quantization.gather_matmul(x, qw, rhs_idx, sorted_indices: true)
    end

    defn moe_with_lhs(x, qw, rhs_idx, lhs_idx) do
      Quantization.gather_matmul(x, qw, rhs_idx, lhs_indices: lhs_idx)
    end

    defn moe_swiglu_block(x, w_gate, w_up, w_down, rhs_idx, weights) do
      g = Quantization.gather_matmul(x, w_gate, rhs_idx)
      u = Quantization.gather_matmul(x, w_up, rhs_idx)
      gf = Nx.as_type(g, :f32)
      act = Nx.as_type(gf * Nx.sigmoid(gf) * Nx.as_type(u, :f32), Nx.type(x))
      d = Quantization.gather_matmul(act, w_down, rhs_idx)
      Nx.as_type(Nx.sum(Nx.as_type(d, :f32) * Nx.new_axis(weights, -1), axes: [1]), Nx.type(x))
    end

    defn moe_swiglu_sorted(x, w_gate, w_up, w_down, rhs_idx, weights) do
      g = Quantization.gather_matmul(x, w_gate, rhs_idx, sorted_indices: true)
      u = Quantization.gather_matmul(x, w_up, rhs_idx, sorted_indices: true)
      gf = Nx.as_type(g, :f32)
      act = Nx.as_type(gf * Nx.sigmoid(gf) * Nx.as_type(u, :f32), Nx.type(x))
      d = Quantization.gather_matmul(act, w_down, rhs_idx, sorted_indices: true)
      Nx.as_type(Nx.sum(Nx.as_type(d, :f32) * Nx.new_axis(weights, -1), axes: [1]), Nx.type(x))
    end
  end

  defp rand_tensor(seed, shape, type, scale \\ 0.25) do
    key = Nx.Random.key(seed)
    {t, _} = Nx.Random.normal(key, 0.0, scale, shape: shape, type: :f32)
    Nx.as_type(t, type)
  end

  defp ref_qmm(x, qw, res \\ nil) do
    w_deq = Quantization.dequantize(qw)
    y = Nx.dot(Nx.as_type(x, :f32), [-1], Nx.as_type(w_deq, :f32), [-1])
    y = if res != nil, do: Nx.add(y, Nx.as_type(res, :f32)), else: y
    Nx.as_type(y, Nx.type(x))
  end

  defp max_abs_diff(a, b) do
    af = a |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.as_type(:f32)
    bf = b |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.as_type(:f32)
    Nx.subtract(af, bf) |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number()
  end

  defp tol_for(:f16), do: 1.0e-3
  defp tol_for(:bf16), do: 1.6e-2
  defp tol_for({:f, 16}), do: 1.0e-3
  defp tol_for({:bf, 16}), do: 1.6e-2

  defp to_gpu(%QuantizedWeight{} = qw) do
    %{
      qw
      | packed: Nx.backend_transfer(qw.packed, @gpu_backend),
        scales: Nx.backend_transfer(qw.scales, @gpu_backend),
        biases: if(qw.biases, do: Nx.backend_transfer(qw.biases, @gpu_backend), else: nil)
    }
  end

  defp to_gpu(t), do: Nx.backend_transfer(t, @gpu_backend)

  defp cuda_sm80_host? do
    Toolchain.cuda_sm80_mma_gpu?()
  end

  describe "CUDA W4A16 MMA target gating and codegen contracts" do
    test "cuda_sm80_mma_gpu? selects sm_80+ vs sm_75, non-NVIDIA targets, explicit opt, and env override" do
      assert Toolchain.cuda_sm80_mma_gpu?(cuda_w4_mma: true)
      refute Toolchain.cuda_sm80_mma_gpu?(cuda_w4_mma: false)

      for arch <- [
            "sm_80",
            "sm_86",
            "sm_89",
            "sm_90a",
            "sm_100",
            "sm_120",
            "sm_120a",
            "nvidia:sm_120a"
          ] do
        assert Toolchain.cuda_sm80_mma_gpu?(target_accelerator: arch, apple_metal4_mma: false),
               "expected #{arch} to enable CUDA W4 MMA"
      end

      for arch <- ["sm_75", "nvidia:sm_75", "gfx942", "gfx1100", "apple-m5"] do
        refute Toolchain.cuda_sm80_mma_gpu?(target_accelerator: arch, apple_metal4_mma: false),
               "expected #{arch} to disable CUDA W4 MMA"
      end

      prev = System.get_env("DFM_CUDA_W4_MMA")

      try do
        System.put_env("DFM_CUDA_W4_MMA", "0")

        refute Toolchain.cuda_sm80_mma_gpu?(
                 target_accelerator: "sm_120a",
                 apple_metal4_mma: false
               )

        assert Toolchain.cuda_sm80_mma_gpu?(cuda_w4_mma: true, target_accelerator: "sm_75")
      after
        if prev == nil,
          do: System.delete_env("DFM_CUDA_W4_MMA"),
          else: System.put_env("DFM_CUDA_W4_MMA", prev)
      end
    end

    test "dense W4A16 MMA emits zero-scratch direct kernel, Split-K reduce for large-K narrow grids, and sm_75 fallback" do
      w_small = rand_tensor(101, {128, 128}, :bf16)
      qw_small = Quantization.quantize(w_small, bits: 4, group_size: 64, mode: :affine)

      g_direct =
        DarkFlameMaster.to_graph(&Ops.qmm/2, [Nx.template({32, 128}, :bf16), qw_small],
          device: :gpu
        )

      assert Codegen.GPU.scratch_bytes(g_direct, cuda_w4_mma: true, apple_metal4_mma: false) == 0

      src_direct =
        Codegen.generate(g_direct, device: :gpu, cuda_w4_mma: true, apple_metal4_mma: false)

      assert src_direct =~ "_dfm_gpu_qmm_gemm_w4_cuda_mma["
      assert src_direct =~ "from max.gpu.compute.mma import mma, ld_matrix"
      assert src_direct =~ "async_copy"
      refute src_direct =~ "_dfm_gpu_quant_dequantize["
      refute src_direct =~ "_dfm_gpu_qmm_splitk_reduce["

      src_sm75 =
        Codegen.generate(g_direct,
          device: :gpu,
          target_accelerator: "sm_75",
          apple_metal4_mma: false
        )

      assert src_sm75 =~ "_dfm_gpu_quant_dequantize["
      refute src_sm75 =~ "_dfm_gpu_qmm_gemm_w4_cuda_mma["

      # Narrow grid + large K triggers Split-K
      qw_sk = %QuantizedWeight{
        packed: Nx.template({128, 512}, :u32),
        scales: Nx.template({128, 64}, :bf16),
        biases: Nx.template({128, 64}, :bf16),
        shape: {128, 4096},
        type: {:bf, 16},
        bits: 4,
        group_size: 64,
        mode: :affine
      }

      g_sk =
        DarkFlameMaster.to_graph(
          &Ops.qmm_res/3,
          [Nx.template({16, 4096}, :bf16), qw_sk, Nx.template({16, 128}, :bf16)],
          device: :gpu
        )

      assert Codegen.GPU.scratch_bytes(g_sk, cuda_w4_mma: true, apple_metal4_mma: false) > 0
      src_sk = Codegen.generate(g_sk, device: :gpu, cuda_w4_mma: true, apple_metal4_mma: false)
      assert src_sk =~ "_dfm_gpu_qmm_gemm_w4_cuda_mma["
      assert src_sk =~ "_dfm_gpu_qmm_splitk_reduce[DType.bfloat16, True]"
      refute src_sk =~ "_dfm_gpu_quant_dequantize["
      refute src_sk =~ "_dfm_gpu_add_buffers["

      # Large-M crossover keeps compute-bound M>=1024 on 2-pass cuBLAS with zero regression
      qw_ffn = %QuantizedWeight{
        packed: Nx.template({12288, 512}, :u32),
        scales: Nx.template({12288, 64}, :bf16),
        biases: Nx.template({12288, 64}, :bf16),
        shape: {12288, 4096},
        type: {:bf, 16},
        bits: 4,
        group_size: 64,
        mode: :affine
      }

      g_512 =
        DarkFlameMaster.to_graph(&Ops.qmm/2, [Nx.template({512, 4096}, :bf16), qw_ffn],
          device: :gpu
        )

      assert Codegen.GPU.scratch_bytes(g_512,
               cuda_w4_mma: true,
               target_accelerator: "sm_120",
               apple_metal4_mma: false
             ) == 0

      assert Codegen.generate(g_512,
               device: :gpu,
               cuda_w4_mma: true,
               target_accelerator: "sm_120",
               apple_metal4_mma: false
             ) =~
               "_dfm_gpu_qmm_gemm_w4_cuda_mma["

      # Hopper sm_90 caps dense W4A16 MMA prefill at M <= 128 so M >= 256 uses WGMMA cuBLAS
      g_128 =
        DarkFlameMaster.to_graph(&Ops.qmm/2, [Nx.template({128, 4096}, :bf16), qw_ffn],
          device: :gpu
        )

      assert Codegen.generate(g_128,
               device: :gpu,
               target_accelerator: "sm_90a",
               apple_metal4_mma: false
             ) =~
               "_dfm_gpu_qmm_gemm_w4_cuda_mma["

      assert Codegen.generate(g_512,
               device: :gpu,
               target_accelerator: "sm_90a",
               apple_metal4_mma: false
             ) =~
               "_dfm_gpu_quant_dequantize["

      # Hopper sm_90 uses NR=2 for M=1 W4 GEMV while sm_120 keeps NR=1
      g_1 =
        DarkFlameMaster.to_graph(&Ops.qmm/2, [Nx.template({1, 4096}, :bf16), qw_ffn],
          device: :gpu
        )

      assert Codegen.generate(g_1,
               device: :gpu,
               target_accelerator: "sm_90a",
               apple_metal4_mma: false
             ) =~
               "_dfm_gpu_qmm_gemv_w4[DType.bfloat16, DType.bfloat16, DType.bfloat16, 64, True, False, 2, 1]"

      assert Codegen.generate(g_1,
               device: :gpu,
               target_accelerator: "sm_120a",
               apple_metal4_mma: false
             ) =~
               "_dfm_gpu_qmm_gemv_w4[DType.bfloat16, DType.bfloat16, DType.bfloat16, 64, True, False, 1, 1]"

      g_1024 =
        DarkFlameMaster.to_graph(&Ops.qmm/2, [Nx.template({1024, 4096}, :bf16), qw_ffn],
          device: :gpu
        )

      assert Codegen.generate(g_1024,
               device: :gpu,
               cuda_w4_mma: true,
               target_accelerator: "sm_120",
               apple_metal4_mma: false
             ) =~
               "_dfm_gpu_quant_dequantize["
    end

    test "grouped MoE W4A16 MMA emits CUDA MMA kernel on sm_80+ and portable fallback on sm_75" do
      qw = %QuantizedWeight{
        packed: Nx.template({8, 128, 32}, :u32),
        scales: Nx.template({8, 128, 4}, :bf16),
        biases: Nx.template({8, 128, 4}, :bf16),
        shape: {8, 128, 256},
        type: {:bf, 16},
        bits: 4,
        group_size: 64,
        mode: :affine
      }

      g =
        DarkFlameMaster.to_graph(
          &Ops.moe_unsorted/3,
          [Nx.template({64, 1, 256}, :bf16), qw, Nx.template({64, 2}, :s32)],
          device: :gpu
        )

      src_cuda = Codegen.generate(g, device: :gpu, cuda_w4_mma: true, apple_metal4_mma: false)
      assert src_cuda =~ "_dfm_gpu_moe_gemm_w4_cuda_mma["
      refute src_cuda =~ "_dfm_gpu_moe_gemm_w4["

      src_sm75 =
        Codegen.generate(g, device: :gpu, target_accelerator: "sm_75", apple_metal4_mma: false)

      assert src_sm75 =~ "_dfm_gpu_moe_gemm_w4["
      refute src_sm75 =~ "_dfm_gpu_moe_gemm_w4_cuda_mma["
    end
  end

  describe "Dense W4A16 CUDA MMA GPU execution" do
    @tag :gpu
    test "matches reference dequant+matmul across f16/bf16, affine/symmetric, group_size 32/64/128, and non-multiple M/N" do
      if cuda_sm80_host?() do
        cases = [
          {:f16, :affine, 32, 9, 16, 64},
          {:f16, :symmetric, 64, 13, 24, 128},
          {:f16, :affine, 128, 17, 72, 256},
          {:bf16, :affine, 32, 33, 48, 96},
          {:bf16, :symmetric, 64, 65, 100, 192},
          {:bf16, :affine, 128, 128, 17, 256}
        ]

        for {{dt, mode, gs, m, n, k}, idx} <- Enum.with_index(cases) do
          x = rand_tensor(1000 + idx, {m, k}, dt, 0.2)
          w = rand_tensor(2000 + idx, {n, k}, dt, 0.2)
          qw = Quantization.quantize(w, bits: 4, group_size: gs, mode: mode)
          ref = ref_qmm(x, qw)

          got =
            Nx.Defn.jit_apply(&Ops.qmm/2, [to_gpu(x), to_gpu(qw)],
              compiler: DarkFlameMaster,
              device: :gpu,
              cuda_w4_mma: true
            )

          diff = max_abs_diff(got, ref)

          assert diff <= tol_for(dt),
                 "Dense W4 MMA mismatch for #{inspect({dt, mode, gs, m, n, k})}: max_diff=#{diff}"
        end
      end
    end

    @tag :gpu
    test "handles Split-K, odd M/N, unaligned slices, fused 2D/donated/self residual, and 1D bias" do
      if cuda_sm80_host?() do
        # Split-K with odd M=13, odd N=17, K=2048 (k_tiles=16 -> SK=2)
        for {dt, mode} <- [{:f16, :affine}, {:bf16, :symmetric}] do
          x = rand_tensor(3101, {13, 2048}, dt, 0.08)
          w = rand_tensor(3102, {17, 2048}, dt, 0.08)
          res = rand_tensor(3103, {13, 17}, dt, 0.2)
          qw = Quantization.quantize(w, bits: 4, group_size: 64, mode: mode)

          ref = ref_qmm(x, qw, res)

          got =
            Nx.Defn.jit_apply(&Ops.qmm_res/3, [to_gpu(x), to_gpu(qw), to_gpu(res)],
              compiler: DarkFlameMaster,
              device: :gpu,
              cuda_w4_mma: true
            )

          assert max_abs_diff(got, ref) <= tol_for(dt) * 2.0

          # Donated in-place residual on Split-K
          got_don =
            Nx.Defn.jit_apply(
              &Ops.qmm_res/3,
              [to_gpu(x), to_gpu(qw), Nx.donatable(to_gpu(res))],
              compiler: DarkFlameMaster,
              device: :gpu,
              cuda_w4_mma: true
            )

          assert max_abs_diff(got_don, ref) <= tol_for(dt) * 2.0
        end

        # Direct (SK=1) donated residual, self-residual, 1D bias, and unaligned slice (offset=3)
        x_dir = rand_tensor(3201, {33, 128}, :f16, 0.2)
        w_dir = rand_tensor(3202, {128, 128}, :f16, 0.2)
        res_dir = rand_tensor(3203, {33, 128}, :f16, 0.2)
        bias_1d = rand_tensor(3204, {128}, :f16, 0.2)
        qw_dir = Quantization.quantize(w_dir, bits: 4, group_size: 64, mode: :affine)

        ref_res = ref_qmm(x_dir, qw_dir, res_dir)

        got_don_dir =
          Nx.Defn.jit_apply(
            &Ops.qmm_res/3,
            [to_gpu(x_dir), to_gpu(qw_dir), Nx.donatable(to_gpu(res_dir))],
            compiler: DarkFlameMaster,
            device: :gpu,
            cuda_w4_mma: true
          )

        assert max_abs_diff(got_don_dir, ref_res) <= tol_for(:f16)

        ref_self = ref_qmm(x_dir, qw_dir, x_dir)

        got_self =
          Nx.Defn.jit_apply(&Ops.qmm_self_x/2, [to_gpu(x_dir), to_gpu(qw_dir)],
            compiler: DarkFlameMaster,
            device: :gpu,
            cuda_w4_mma: true
          )

        assert max_abs_diff(got_self, ref_self) <= tol_for(:f16)

        ref_bias = ref_qmm(x_dir, qw_dir, Nx.broadcast(bias_1d, {33, 128}))

        got_bias =
          Nx.Defn.jit_apply(&Ops.qmm_bias_1d/3, [to_gpu(x_dir), to_gpu(qw_dir), to_gpu(bias_1d)],
            compiler: DarkFlameMaster,
            device: :gpu,
            cuda_w4_mma: true
          )

        assert max_abs_diff(got_bias, ref_bias) <= tol_for(:f16)

        # True non-16-byte-aligned activation pointer (elem_offset=3 -> 6 bytes) exercises sync fallback
        x_flat = rand_tensor(3205, {33 * 64 + 7}, :f16, 0.2)
        w_un = rand_tensor(3206, {48, 64}, :f16, 0.2)
        qw_un = Quantization.quantize(w_un, bits: 4, group_size: 32, mode: :affine)
        ref_un = ref_qmm(Nx.slice(x_flat, [3], [33 * 64]) |> Nx.reshape({33, 64}), qw_un)

        got_un =
          Nx.Defn.jit_apply(&Ops.qmm_unaligned_slice/2, [to_gpu(x_flat), to_gpu(qw_un)],
            compiler: DarkFlameMaster,
            device: :gpu,
            cuda_w4_mma: true
          )

        assert max_abs_diff(got_un, ref_un) <= tol_for(:f16)
      end
    end

    @tag :gpu
    test "guards f16 weight dequant overflow on both direct and Split-K dense W4 MMA" do
      if cuda_sm80_host?() do
        for {k, expected_factor} <- [{128, 128.0}, {2048, 2048.0}] do
          m = 17
          n = 32
          gs = 64
          x = Nx.broadcast(Nx.tensor(1.0e-4, type: :f16), {m, k})
          packed = Nx.broadcast(Nx.tensor(0xFFFFFFFF, type: :u32), {n, div(k, 8)})
          scales = Nx.broadcast(Nx.tensor(16384.0, type: :f16), {n, div(k, gs)})
          biases = Nx.broadcast(Nx.tensor(0.0, type: :f16), {n, div(k, gs)})
          res = Nx.broadcast(Nx.tensor(1.5, type: :f16), {m, n})

          qw = %QuantizedWeight{
            packed: packed,
            scales: scales,
            biases: biases,
            shape: {n, k},
            type: {:f, 16},
            bits: 4,
            group_size: gs,
            mode: :affine
          }

          # Exact FP32 value per element: k * (1e-4_f16) * (15 * 16384) + 1.5
          x_val = Nx.tensor(1.0e-4, type: :f16) |> Nx.as_type(:f32) |> Nx.to_number()
          expected = expected_factor * x_val * (15.0 * 16384.0) + 1.5

          got =
            Nx.Defn.jit_apply(&Ops.qmm_res/3, [to_gpu(x), to_gpu(qw), to_gpu(res)],
              compiler: DarkFlameMaster,
              device: :gpu,
              cuda_w4_mma: true
            )

          got_cpu = Nx.backend_copy(got, Nx.BinaryBackend) |> Nx.as_type(:f32)
          assert Nx.all(Nx.is_nan(got_cpu) |> Nx.logical_not()) |> Nx.to_number() == 1
          assert Nx.all(Nx.is_infinity(got_cpu) |> Nx.logical_not()) |> Nx.to_number() == 1

          ref_t = Nx.broadcast(Nx.tensor(expected, type: :f32), {m, n}) |> Nx.as_type(:f16)
          assert max_abs_diff(got_cpu, ref_t) <= expected * 2.0e-3
        end
      end
    end

    @tag :gpu
    test "dynamic symbolic M crosses GEMV and BM=32/64/128 CUDA MMA in one compiled binary" do
      if cuda_sm80_host?() do
        w = rand_tensor(3301, {96, 128}, :bf16, 0.2)
        qw = Quantization.quantize(w, bits: 4, group_size: 64, mode: :affine)
        qw_g = to_gpu(qw)

        dyn_fn =
          Dynamic.compile(&Ops.qmm/2, [DarkFlameMaster.dyn({:seq, 128}, :bf16), qw],
            device: :gpu,
            cuda_w4_mma: true
          )

        for m <- [1, 4, 17, 65, 193] do
          x = rand_tensor(3310 + m, {m, 128}, :bf16, 0.2)
          ref = ref_qmm(x, qw)
          got = dyn_fn.(to_gpu(x), qw_g)
          assert max_abs_diff(got, ref) <= tol_for(:bf16)
        end
      end
    end

    @tag :gpu
    test "DFM_CUDA_GRAPH=1 vs 0 has exact 0.0e+0 parity on dense W4A16 MMA chains (direct and Split-K)" do
      if cuda_sm80_host?() do
        for {m, k, h, n} <- [{32, 128, 128, 64}, {16, 2048, 64, 64}] do
          x = rand_tensor(3401 + m, {m, k}, :bf16, 0.1)
          w1 = rand_tensor(3402 + m, {h, k}, :bf16, 0.1)
          w2 = rand_tensor(3403 + m, {n, h}, :bf16, 0.1)
          res = rand_tensor(3404 + m, {m, n}, :bf16, 0.2)
          qw1 = Quantization.quantize(w1, bits: 4, group_size: 64, mode: :affine)
          qw2 = Quantization.quantize(w2, bits: 4, group_size: 64, mode: :symmetric)

          args = [to_gpu(x), to_gpu(qw1), to_gpu(qw2), to_gpu(res)]

          f_cg0 =
            Nx.Defn.jit(&Ops.qmm_two_layer_chain/4,
              compiler: DarkFlameMaster,
              device: :gpu,
              cuda_w4_mma: true,
              cuda_graph: false
            )

          f_cg1 =
            Nx.Defn.jit(&Ops.qmm_two_layer_chain/4,
              compiler: DarkFlameMaster,
              device: :gpu,
              cuda_w4_mma: true,
              cuda_graph: true
            )

          out0 = apply(f_cg0, args)
          _warmup = apply(f_cg1, args)
          out1 = apply(f_cg1, args)
          GPU.sync()

          assert max_abs_diff(out0, out1) == 0.0
        end
      end
    end
  end

  describe "Grouped MoE W4A16 CUDA MMA GPU execution" do
    @tag :gpu
    test "matches portable fallback across f16/bf16, affine/symmetric, g32/64/128, BM=16/32/64, odd N, OOB -1, lhs_indices, empty experts" do
      if cuda_sm80_host?() do
        # Cover BM=16 (pairs <= 12*E), BM=32 (12*E < pairs <= 48*E), BM=64 (pairs > 48*E)
        cases = [
          {:f16, :affine, 32, 8, 32, 2, 24, 64, false},
          {:bf16, :symmetric, 64, 4, 64, 2, 72, 128, false},
          {:bf16, :affine, 128, 4, 128, 2, 100, 256, true},
          {:f16, :symmetric, 64, 8, 40, 2, 17, 128, false}
        ]

        for {{dt, mode, gs, e, m, k_top, n, k, sorted?}, idx} <- Enum.with_index(cases) do
          x = rand_tensor(4100 + idx, {m, 1, k}, dt, 0.2)
          w = rand_tensor(4200 + idx, {e, n, k}, dt, 0.2)
          qw = Quantization.quantize(w, bits: 4, group_size: gs, mode: mode)

          # Include empty experts (only route to even experts) and OOB -1 sentinel
          raw_idx =
            for i <- 0..(m * k_top - 1) do
              cond do
                rem(i, 19) == 0 -> -1
                rem(i, 23) == 0 -> e + 2
                true -> rem(i * 2, e)
              end
            end

          raw_idx = if sorted?, do: Enum.sort(raw_idx), else: raw_idx
          rhs_idx = raw_idx |> Nx.tensor(type: :s32) |> Nx.reshape({m, k_top})

          fun = if sorted?, do: &Ops.moe_sorted/3, else: &Ops.moe_unsorted/3

          ref =
            Nx.Defn.jit_apply(fun, [to_gpu(x), to_gpu(qw), to_gpu(rhs_idx)],
              compiler: DarkFlameMaster,
              device: :gpu,
              cuda_w4_mma: false
            )

          got =
            Nx.Defn.jit_apply(fun, [to_gpu(x), to_gpu(qw), to_gpu(rhs_idx)],
              compiler: DarkFlameMaster,
              device: :gpu,
              cuda_w4_mma: true
            )

          diff = max_abs_diff(got, ref)

          assert diff <= tol_for(dt),
                 "MoE W4 MMA mismatch for #{inspect({dt, mode, gs, e, m, n, k, sorted?})}: max_diff=#{diff}"
        end

        # Explicit lhs_indices with OOB -1 in lhs_indices
        e = 8
        m = 48
        k_top = 2
        n = 48
        k = 128
        x = rand_tensor(4301, {m, k}, :bf16, 0.2)
        w = rand_tensor(4302, {e, n, k}, :bf16, 0.2)
        qw = Quantization.quantize(w, bits: 4, group_size: 64, mode: :affine)

        rhs_idx =
          for(i <- 0..(m * k_top - 1), do: rem(i * 3, e))
          |> Nx.tensor(type: :s32)
          |> Nx.reshape({m, k_top})

        lhs_idx =
          for(i <- 0..(m * k_top - 1), do: if(rem(i, 11) == 0, do: -1, else: rem(i * 5, m)))
          |> Nx.tensor(type: :s32)
          |> Nx.reshape({m, k_top})

        ref_lhs =
          Nx.Defn.jit_apply(
            &Ops.moe_with_lhs/4,
            [to_gpu(x), to_gpu(qw), to_gpu(rhs_idx), to_gpu(lhs_idx)],
            compiler: DarkFlameMaster,
            device: :gpu,
            cuda_w4_mma: false
          )

        got_lhs =
          Nx.Defn.jit_apply(
            &Ops.moe_with_lhs/4,
            [to_gpu(x), to_gpu(qw), to_gpu(rhs_idx), to_gpu(lhs_idx)],
            compiler: DarkFlameMaster,
            device: :gpu,
            cuda_w4_mma: true
          )

        assert max_abs_diff(got_lhs, ref_lhs) <= tol_for(:bf16)
      end
    end

    @tag :gpu
    test "DFM_CUDA_GRAPH=1 vs 0 has exact 0.0e+0 parity on MoE SwiGLU block (unsorted and sorted)" do
      if cuda_sm80_host?() do
        e = 16
        m = 64
        k_top = 2
        h = 128
        inter = 128
        x = rand_tensor(4401, {m, 1, h}, :bf16, 0.15)

        wg =
          Quantization.quantize(rand_tensor(4402, {e, inter, h}, :bf16, 0.15),
            bits: 4,
            group_size: 64
          )

        wu =
          Quantization.quantize(rand_tensor(4403, {e, inter, h}, :bf16, 0.15),
            bits: 4,
            group_size: 64
          )

        wd =
          Quantization.quantize(rand_tensor(4404, {e, h, inter}, :bf16, 0.15),
            bits: 4,
            group_size: 64
          )

        raw = for i <- 0..(m * k_top - 1), do: rem(i * 7 + 1, e)
        idx_u = raw |> Nx.tensor(type: :s32) |> Nx.reshape({m, k_top})
        idx_s = raw |> Enum.sort() |> Nx.tensor(type: :s32) |> Nx.reshape({m, k_top})
        wts = Nx.broadcast(Nx.tensor(0.5, type: :f32), {m, k_top})

        for {fun, idx} <- [{&Ops.moe_swiglu_block/6, idx_u}, {&Ops.moe_swiglu_sorted/6, idx_s}] do
          args = [to_gpu(x), to_gpu(wg), to_gpu(wu), to_gpu(wd), to_gpu(idx), to_gpu(wts)]

          f_cg0 =
            Nx.Defn.jit(fun,
              compiler: DarkFlameMaster,
              device: :gpu,
              cuda_w4_mma: true,
              cuda_graph: false
            )

          f_cg1 =
            Nx.Defn.jit(fun,
              compiler: DarkFlameMaster,
              device: :gpu,
              cuda_w4_mma: true,
              cuda_graph: true
            )

          out0 = apply(f_cg0, args)
          _warmup = apply(f_cg1, args)
          out1 = apply(f_cg1, args)
          GPU.sync()

          assert max_abs_diff(out0, out1) == 0.0
        end
      end
    end
  end
end
