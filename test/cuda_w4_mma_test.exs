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

    defn qmm_unaligned_bn128_slice(x_flat, qw) do
      x = Nx.slice(x_flat, [3], [384 * 128]) |> Nx.reshape({384, 128})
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

    defn moe_mixed_w8_w4_shared_routing(x, qw8, qw4, rhs_idx) do
      y8 = Quantization.gather_matmul(x, qw8, rhs_idx)
      y4 = Quantization.gather_matmul(x, qw4, rhs_idx)
      Nx.add(y8, y4)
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

  defp assert_bit_exact(a, b) do
    ab = a |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_binary()
    bb = b |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_binary()
    assert ab == bb, "expected bit-identical outputs (max_abs_diff=#{max_abs_diff(a, b)})"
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

        # Truthy DFM_CUDA_W4_MMA must NOT bypass sm_80+ gating onto sm_75 or ROCm
        System.put_env("DFM_CUDA_W4_MMA", "1")

        refute Toolchain.cuda_sm80_mma_gpu?(
                 target_accelerator: "sm_75",
                 apple_metal4_mma: false
               )

        refute Toolchain.cuda_sm80_mma_gpu?(
                 target_accelerator: "gfx942",
                 apple_metal4_mma: false
               )

        assert Toolchain.cuda_sm80_mma_gpu?(
                 target_accelerator: "sm_120a",
                 apple_metal4_mma: false
               )

        # DFM_CUDA_W4_MMA flips isolate compile_opts_key and nil matches default
        key_en =
          Toolchain.compile_opts_key(
            device: :gpu,
            target_accelerator: "sm_120a",
            apple_metal4_mma: false
          )

        key_nil =
          Toolchain.compile_opts_key(
            device: :gpu,
            target_accelerator: "sm_120a",
            apple_metal4_mma: false,
            cuda_w4_mma: nil
          )

        assert key_en == key_nil

        System.put_env("DFM_CUDA_W4_MMA", "0")

        key_dis =
          Toolchain.compile_opts_key(
            device: :gpu,
            target_accelerator: "sm_120a",
            apple_metal4_mma: false
          )

        assert key_en != key_dis

        # Dynamic.normalize_opts! freezes :cuda_w4_mma once before codegen and scratch planning
        System.put_env("DFM_CUDA_W4_MMA", "1")

        norm_cuda =
          Dynamic.normalize_opts!(
            device: :gpu,
            target_accelerator: "sm_120a",
            apple_metal4_mma: false
          )

        assert Keyword.fetch!(norm_cuda, :cuda_w4_mma) == true

        norm_m5_conflict =
          Dynamic.normalize_opts!(
            device: :gpu,
            target_accelerator: "apple-m5-metal4",
            apple_metal4_mma: true,
            cuda_w4_mma: true
          )

        assert Keyword.fetch!(norm_m5_conflict, :cuda_w4_mma) == false

        System.put_env("DFM_CUDA_W4_MMA", "0")
        assert Toolchain.cuda_sm80_mma_gpu?(norm_cuda) == true

        qw_freeze =
          Quantization.quantize(rand_tensor(109, {128, 128}, :bf16),
            bits: 4,
            group_size: 64,
            mode: :affine
          )

        g_freeze =
          DarkFlameMaster.to_graph(&Ops.qmm/2, [Nx.template({32, 128}, :bf16), qw_freeze],
            device: :gpu
          )

        assert Codegen.GPU.scratch_bytes(g_freeze, norm_cuda) == 0
        assert Codegen.generate(g_freeze, norm_cuda) =~ "_dfm_gpu_qmm_gemm_w4_cuda_mma["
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
      assert src_direct =~ "alignment=16, address_space=AddressSpace.shared"
      assert src_direct =~ "min(((32) + 31) // 32, 65535)"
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
      assert src_cuda =~ "_dfm_moe_w4_overflow_fallback["
      assert src_cuda =~ "alignment=16, address_space=AddressSpace.shared"
      assert src_cuda =~ ", 65535)"
      refute src_cuda =~ "_dfm_gpu_moe_gemm_w4["

      # Apple M5 + explicit cuda_w4_mma: true keeps M5 sort BM=32/64 aligned with M5 launch grid
      g_m5 =
        DarkFlameMaster.to_graph(
          &Ops.moe_unsorted/3,
          [Nx.template({192, 1, 256}, :bf16), qw, Nx.template({192, 2}, :s32)],
          device: :gpu
        )

      src_m5_conflict =
        Codegen.generate(g_m5,
          device: :gpu,
          target_accelerator: "apple-m5-metal4",
          apple_metal4_mma: true,
          cuda_w4_mma: true
        )

      assert src_m5_conflict =~ "_dfm_gpu_moe_gemm_w4_apple_m5["
      assert src_m5_conflict =~ "Int32(64), grid_dim=1, block_dim=256"
      refute src_m5_conflict =~ "_dfm_gpu_moe_gemm_w4_cuda_mma["

      src_sm75 =
        Codegen.generate(g, device: :gpu, target_accelerator: "sm_75", apple_metal4_mma: false)

      assert src_sm75 =~ "_dfm_gpu_moe_gemm_w4["
      refute src_sm75 =~ "_dfm_gpu_moe_gemm_w4_cuda_mma["
    end

    test "mixed W8 leader + W4 bf16 follower shared-routing MoE unifies CUDA tile_sched size and BM" do
      qw8 = %QuantizedWeight{
        packed: Nx.template({4, 64, 32}, :u32),
        scales: Nx.template({4, 64, 2}, :bf16),
        biases: Nx.template({4, 64, 2}, :bf16),
        shape: {4, 64, 128},
        type: {:bf, 16},
        bits: 8,
        group_size: 64,
        mode: :affine
      }

      qw4 = %QuantizedWeight{
        packed: Nx.template({4, 64, 16}, :u32),
        scales: Nx.template({4, 64, 2}, :bf16),
        biases: Nx.template({4, 64, 2}, :bf16),
        shape: {4, 64, 128},
        type: {:bf, 16},
        bits: 4,
        group_size: 64,
        mode: :affine
      }

      # E=4, pairs=40 (<= 12*E=48): follower CUDA MMA uses BM=16 so W8 leader sort must build BM=16
      g_bm16 =
        DarkFlameMaster.to_graph(
          &Ops.moe_mixed_w8_w4_shared_routing/4,
          [Nx.template({20, 1, 128}, :bf16), qw8, qw4, Nx.template({20, 2}, :s32)],
          device: :gpu
        )

      layout_bm16 =
        Codegen.GPU.scratch_layout(g_bm16,
          target_accelerator: "sm_90a",
          apple_metal4_mma: false
        )

      entries_bm16 = Map.values(layout_bm16.moe_sort_plan)
      assert length(entries_bm16) == 2
      assert Enum.all?(entries_bm16, &(&1.needs_tiles? and &1.uses_cuda_tiles?))
      assert length(Enum.uniq(Enum.map(entries_bm16, & &1.leader_id))) == 1

      src_bm16 =
        Codegen.generate(g_bm16,
          device: :gpu,
          target_accelerator: "sm_90a",
          apple_metal4_mma: false
        )

      assert src_bm16 =~ "_dfm_gpu_moe_sort_1cta[DType.int32, DType.int32, False, False, True]"
      assert src_bm16 =~ "Int32(16), grid_dim=1, block_dim=256"

      assert src_bm16 =~
               "_dfm_gpu_moe_gemm_w4_cuda_mma[DType.bfloat16, DType.bfloat16, DType.int32, 64, True, False, False, 16,"

      assert src_bm16 =~ "off += c"
      refute src_bm16 =~ "off += bm"

      # E=4, pairs=80 (12*E < 80 <= 48*E): follower CUDA MMA uses BM=32 so W8 leader sort must build BM=32
      g_bm32 =
        DarkFlameMaster.to_graph(
          &Ops.moe_mixed_w8_w4_shared_routing/4,
          [Nx.template({40, 1, 128}, :bf16), qw8, qw4, Nx.template({40, 2}, :s32)],
          device: :gpu
        )

      src_bm32 =
        Codegen.generate(g_bm32,
          device: :gpu,
          target_accelerator: "sm_90a",
          apple_metal4_mma: false
        )

      assert src_bm32 =~ "Int32(32), grid_dim=1, block_dim=256"

      assert src_bm32 =~
               "_dfm_gpu_moe_gemm_w4_cuda_mma[DType.bfloat16, DType.bfloat16, DType.int32, 64, True, False, False, 32,"

      # E=8, pairs=640: min_bm=16 tile_sched requires 768 B (strictly > 512 B for min_bm=32)
      qw8_e8 = %{
        qw8
        | packed: Nx.template({8, 64, 32}, :u32),
          scales: Nx.template({8, 64, 2}, :bf16),
          biases: Nx.template({8, 64, 2}, :bf16),
          shape: {8, 64, 128}
      }

      qw4_e8 = %{
        qw4
        | packed: Nx.template({8, 64, 16}, :u32),
          scales: Nx.template({8, 64, 2}, :bf16),
          biases: Nx.template({8, 64, 2}, :bf16),
          shape: {8, 64, 128}
      }

      g_sz =
        DarkFlameMaster.to_graph(
          &Ops.moe_mixed_w8_w4_shared_routing/4,
          [Nx.template({320, 1, 128}, :bf16), qw8_e8, qw4_e8, Nx.template({320, 2}, :s32)],
          device: :gpu
        )

      layout_cuda_sz =
        Codegen.GPU.scratch_layout(g_sz,
          target_accelerator: "sm_90a",
          apple_metal4_mma: false
        )

      layout_m5_sz =
        Codegen.GPU.scratch_layout(g_sz,
          target_accelerator: "apple-m5-metal4",
          apple_metal4_mma: true,
          cuda_w4_mma: true
        )

      assert layout_cuda_sz.total_bytes > layout_m5_sz.total_bytes

      assert Enum.all?(
               Map.values(layout_m5_sz.moe_sort_plan),
               &(&1.needs_tiles? and not &1.uses_cuda_tiles?)
             )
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

        # Wide BM=128, BN=128 (256 threads) runtime execution + nthreads=256 unaligned fallback
        x_wide = rand_tensor(3210, {384, 128}, :bf16, 0.15)
        w_wide = rand_tensor(3211, {8192, 128}, :bf16, 0.15)
        qw_wide = Quantization.quantize(w_wide, bits: 4, group_size: 64, mode: :affine)
        x_wide_gpu = to_gpu(x_wide)
        qw_wide_gpu = to_gpu(qw_wide)

        ref_wide =
          Nx.Defn.jit_apply(&Ops.qmm/2, [x_wide_gpu, qw_wide_gpu],
            compiler: DarkFlameMaster,
            device: :gpu,
            cuda_w4_mma: false
          )

        got_wide =
          Nx.Defn.jit_apply(&Ops.qmm/2, [x_wide_gpu, qw_wide_gpu],
            compiler: DarkFlameMaster,
            device: :gpu,
            cuda_w4_mma: true
          )

        assert max_abs_diff(got_wide, ref_wide) <= tol_for(:bf16)

        x_wide_flat = rand_tensor(3212, {384 * 128 + 7}, :bf16, 0.15)
        x_wide_flat_gpu = to_gpu(x_wide_flat)

        ref_wide_un =
          Nx.Defn.jit_apply(
            &Ops.qmm_unaligned_bn128_slice/2,
            [x_wide_flat_gpu, qw_wide_gpu],
            compiler: DarkFlameMaster,
            device: :gpu,
            cuda_w4_mma: false
          )

        got_wide_un =
          Nx.Defn.jit_apply(
            &Ops.qmm_unaligned_bn128_slice/2,
            [x_wide_flat_gpu, qw_wide_gpu],
            compiler: DarkFlameMaster,
            device: :gpu,
            cuda_w4_mma: true
          )

        assert max_abs_diff(got_wide_un, ref_wide_un) <= tol_for(:bf16)
      end
    end

    @tag :gpu
    test "W4 GEMV symmetric centering avoids cancellation on mixed-magnitude activations" do
      # K=32, scale=1024, x[0]=32768 (q=8 -> w=0), x[16]=2^-10 (q=9 -> w=1024) => exact 1.0
      x_list =
        for i <- 0..31 do
          cond do
            i == 0 -> 32768.0
            i == 16 -> :math.pow(2.0, -10)
            true -> 0.0
          end
        end

      x = Nx.tensor([x_list], type: :f32)

      # 4 words for K=32: words 0,1,3 all nibbles=8 (0x88888888); word 2 nibble 0 (idx 16) = 9 (0x88888889)
      packed =
        Nx.tensor(List.duplicate([0x88888888, 0x88888888, 0x88888889, 0x88888888], 16),
          type: :u32
        )

      scales = Nx.broadcast(Nx.tensor(1024.0, type: :f32), {16, 1})

      qw = %QuantizedWeight{
        packed: packed,
        scales: scales,
        biases: nil,
        shape: {16, 32},
        type: {:f, 32},
        bits: 4,
        group_size: 32,
        mode: :symmetric
      }

      got =
        Nx.Defn.jit_apply(&Ops.qmm/2, [to_gpu(x), to_gpu(qw)],
          compiler: DarkFlameMaster,
          device: :gpu
        )
        |> Nx.backend_copy(Nx.BinaryBackend)

      ref = Nx.broadcast(Nx.tensor(1.0, type: :f32), {1, 16})
      assert max_abs_diff(got, ref) <= 1.0e-5
    end

    @tag :gpu
    test "guards bf16 weight dequant overflow on dense and MoE W4 MMA" do
      if cuda_sm80_host?() do
        scale_v = 146.0 * :math.pow(2.0, 118)
        bias_v = :math.pow(2.0, 118)
        x_v = :math.pow(2.0, -123)
        m = 17
        n = 32
        k = 64
        gs = 64

        x = Nx.broadcast(Nx.tensor(x_v, type: :bf16), {m, k})
        packed = Nx.broadcast(Nx.tensor(0x77777777, type: :u32), {n, div(k, 8)})
        scales = Nx.broadcast(Nx.tensor(scale_v, type: :bf16), {n, div(k, gs)})
        biases = Nx.broadcast(Nx.tensor(bias_v, type: :bf16), {n, div(k, gs)})

        qw = %QuantizedWeight{
          packed: packed,
          scales: scales,
          biases: biases,
          shape: {n, k},
          type: {:bf, 16},
          bits: 4,
          group_size: gs,
          mode: :affine
        }

        got =
          Nx.Defn.jit_apply(&Ops.qmm/2, [to_gpu(x), to_gpu(qw)],
            compiler: DarkFlameMaster,
            device: :gpu,
            cuda_w4_mma: true
          )
          |> Nx.backend_copy(Nx.BinaryBackend)
          |> Nx.as_type(:f32)

        assert Nx.all(Nx.is_nan(got) |> Nx.logical_not()) |> Nx.to_number() == 1
        assert Nx.all(Nx.is_infinity(got) |> Nx.logical_not()) |> Nx.to_number() == 1
        expected = k * x_v * (7.0 * scale_v + bias_v)

        assert max_abs_diff(got, Nx.broadcast(Nx.tensor(expected, type: :f32), {m, n})) <=
                 expected * 2.0e-2

        # Exact affine cancellation in big_sb overflow fallback: q=1, sc=2^125, bi=-2^125, x=16 -> 0.0
        cancel_sc = :math.pow(2.0, 125)
        x_cancel = Nx.broadcast(Nx.tensor(16.0, type: :bf16), {m, k})

        qw_cancel = %QuantizedWeight{
          packed: Nx.broadcast(Nx.tensor(0x11111111, type: :u32), {n, div(k, 8)}),
          scales: Nx.broadcast(Nx.tensor(cancel_sc, type: :bf16), {n, div(k, gs)}),
          biases: Nx.broadcast(Nx.tensor(-cancel_sc, type: :bf16), {n, div(k, gs)}),
          shape: {n, k},
          type: {:bf, 16},
          bits: 4,
          group_size: gs,
          mode: :affine
        }

        got_cancel =
          Nx.Defn.jit_apply(&Ops.qmm/2, [to_gpu(x_cancel), to_gpu(qw_cancel)],
            compiler: DarkFlameMaster,
            device: :gpu,
            cuda_w4_mma: true
          )
          |> Nx.backend_copy(Nx.BinaryBackend)
          |> Nx.as_type(:f32)

        assert Nx.all(Nx.is_nan(got_cancel) |> Nx.logical_not()) |> Nx.to_number() == 1
        assert max_abs_diff(got_cancel, Nx.broadcast(Nx.tensor(0.0, type: :f32), {m, n})) == 0.0

        # MoE BF16 dequant overflow guard (m_ovf=24, k_top=2 => pairs=48 > 32 crossover -> grouped MMA)
        e_ovf = 4
        m_ovf = 24
        k_top = 2
        x_moe = Nx.broadcast(Nx.tensor(x_v, type: :bf16), {m_ovf, 1, k})
        p_moe = Nx.broadcast(Nx.tensor(0x77777777, type: :u32), {e_ovf, n, div(k, 8)})
        s_moe = Nx.broadcast(Nx.tensor(scale_v, type: :bf16), {e_ovf, n, div(k, gs)})
        b_moe = Nx.broadcast(Nx.tensor(bias_v, type: :bf16), {e_ovf, n, div(k, gs)})

        qw_moe = %QuantizedWeight{
          packed: p_moe,
          scales: s_moe,
          biases: b_moe,
          shape: {e_ovf, n, k},
          type: {:bf, 16},
          bits: 4,
          group_size: gs,
          mode: :affine
        }

        idx_moe =
          for(i <- 0..(m_ovf * k_top - 1), do: rem(i, e_ovf))
          |> Nx.tensor(type: :s32)
          |> Nx.reshape({m_ovf, k_top})

        g_moe_ovf =
          DarkFlameMaster.to_graph(&Ops.moe_unsorted/3, [x_moe, qw_moe, idx_moe], device: :gpu)

        assert Codegen.generate(g_moe_ovf,
                 device: :gpu,
                 cuda_w4_mma: true,
                 apple_metal4_mma: false
               ) =~ "_dfm_gpu_moe_gemm_w4_cuda_mma["

        got_moe =
          Nx.Defn.jit_apply(&Ops.moe_unsorted/3, [to_gpu(x_moe), to_gpu(qw_moe), to_gpu(idx_moe)],
            compiler: DarkFlameMaster,
            device: :gpu,
            cuda_w4_mma: true
          )
          |> Nx.backend_copy(Nx.BinaryBackend)
          |> Nx.as_type(:f32)

        assert Nx.all(Nx.is_nan(got_moe) |> Nx.logical_not()) |> Nx.to_number() == 1
        assert Nx.all(Nx.is_infinity(got_moe) |> Nx.logical_not()) |> Nx.to_number() == 1

        assert max_abs_diff(
                 got_moe,
                 Nx.broadcast(Nx.tensor(expected, type: :f32), {m_ovf, k_top, n})
               ) <= expected * 2.0e-2

        # Grouped MoE exact affine cancellation in big_sb overflow fallback
        x_moe_cancel = Nx.broadcast(Nx.tensor(16.0, type: :bf16), {m_ovf, 1, k})

        qw_moe_cancel = %{
          qw_moe
          | packed: Nx.broadcast(Nx.tensor(0x11111111, type: :u32), {e_ovf, n, div(k, 8)}),
            scales: Nx.broadcast(Nx.tensor(cancel_sc, type: :bf16), {e_ovf, n, div(k, gs)}),
            biases: Nx.broadcast(Nx.tensor(-cancel_sc, type: :bf16), {e_ovf, n, div(k, gs)})
        }

        got_moe_cancel =
          Nx.Defn.jit_apply(
            &Ops.moe_unsorted/3,
            [to_gpu(x_moe_cancel), to_gpu(qw_moe_cancel), to_gpu(idx_moe)],
            compiler: DarkFlameMaster,
            device: :gpu,
            cuda_w4_mma: true
          )
          |> Nx.backend_copy(Nx.BinaryBackend)
          |> Nx.as_type(:f32)

        assert Nx.all(Nx.is_nan(got_moe_cancel) |> Nx.logical_not()) |> Nx.to_number() == 1

        assert max_abs_diff(
                 got_moe_cancel,
                 Nx.broadcast(Nx.tensor(0.0, type: :f32), {m_ovf, k_top, n})
               ) == 0.0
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

        # Non-FMA f16 double-rounding boundary: s=2192, b=32624, q=15 (15*s+b=65504, fl16(15*s)+b=65520 -> Inf)
        m_b = 17
        n_b = 32
        k_b = 64
        x_b = Nx.broadcast(Nx.tensor(1.0e-4, type: :f16), {m_b, k_b})

        qw_b = %QuantizedWeight{
          packed: Nx.broadcast(Nx.tensor(0xFFFFFFFF, type: :u32), {n_b, div(k_b, 8)}),
          scales: Nx.broadcast(Nx.tensor(2192.0, type: :f16), {n_b, 1}),
          biases: Nx.broadcast(Nx.tensor(32624.0, type: :f16), {n_b, 1}),
          shape: {n_b, k_b},
          type: {:f, 16},
          bits: 4,
          group_size: 64,
          mode: :affine
        }

        got_b =
          Nx.Defn.jit_apply(&Ops.qmm/2, [to_gpu(x_b), to_gpu(qw_b)],
            compiler: DarkFlameMaster,
            device: :gpu,
            cuda_w4_mma: true
          )
          |> Nx.backend_copy(Nx.BinaryBackend)
          |> Nx.as_type(:f32)

        assert Nx.all(Nx.is_nan(got_b) |> Nx.logical_not()) |> Nx.to_number() == 1
        assert Nx.all(Nx.is_infinity(got_b) |> Nx.logical_not()) |> Nx.to_number() == 1
        x_b_val = Nx.tensor(1.0e-4, type: :f16) |> Nx.as_type(:f32) |> Nx.to_number()
        exp_b = k_b * x_b_val * 65504.0

        assert max_abs_diff(got_b, Nx.broadcast(Nx.tensor(exp_b, type: :f32), {m_b, n_b})) <=
                 exp_b * 2.0e-3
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

          assert_bit_exact(out0, out1)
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
    test "moe_sort_1cta handles E=300 (n_bins > 256) and E=512 with OOB sentinels, and M5+cuda_w4_mma: true parity" do
      # 1. Explicit cuda_w4_mma: true on Apple M5 must not mismatch MoE sort vs launch grid
      e_m5 = 8
      m_m5 = 192
      k_top = 2
      n_m5 = 64
      k_m5 = 128
      x_m5 = rand_tensor(4501, {m_m5, 1, k_m5}, :bf16, 0.15)
      w_m5 = rand_tensor(4502, {e_m5, n_m5, k_m5}, :bf16, 0.15)
      qw_m5 = Quantization.quantize(w_m5, bits: 4, group_size: 64, mode: :affine)

      idx_m5 =
        for(i <- 0..(m_m5 * k_top - 1), do: rem(i * 3, e_m5))
        |> Nx.tensor(type: :s32)
        |> Nx.reshape({m_m5, k_top})

      ref_m5 =
        Nx.Defn.jit_apply(&Ops.moe_unsorted/3, [to_gpu(x_m5), to_gpu(qw_m5), to_gpu(idx_m5)],
          compiler: DarkFlameMaster,
          device: :gpu,
          cuda_w4_mma: false
        )

      got_m5 =
        Nx.Defn.jit_apply(&Ops.moe_unsorted/3, [to_gpu(x_m5), to_gpu(qw_m5), to_gpu(idx_m5)],
          compiler: DarkFlameMaster,
          device: :gpu,
          cuda_w4_mma: true
        )

      assert max_abs_diff(got_m5, ref_m5) <= tol_for(:bf16)

      # 2. moe_sort_1cta upper half (E=300, n_bins=301 > 256) and boundary (E=512, ei==512 OOB bin)
      for e_big <- [300, 512] do
        m_big = 64
        n_big = 32
        k_big = 64
        x_big = rand_tensor(4600 + e_big, {m_big, 1, k_big}, :bf16, 0.15)
        w_big = rand_tensor(4700 + e_big, {e_big, n_big, k_big}, :bf16, 0.15)
        qw_big = Quantization.quantize(w_big, bits: 4, group_size: 64, mode: :affine)

        idx_big =
          for i <- 0..(m_big * k_top - 1) do
            cond do
              rem(i, 17) == 0 -> -1
              rem(i, 23) == 0 -> e_big
              true -> rem(i * 37 + 250, e_big)
            end
          end
          |> Nx.tensor(type: :s32)
          |> Nx.reshape({m_big, k_top})

        ref_big =
          Nx.Defn.jit_apply(&Ops.moe_unsorted/3, [to_gpu(x_big), to_gpu(qw_big), to_gpu(idx_big)],
            compiler: DarkFlameMaster,
            device: :gpu,
            cuda_w4_mma: false,
            apple_metal4_mma: false
          )

        got_big =
          Nx.Defn.jit_apply(&Ops.moe_unsorted/3, [to_gpu(x_big), to_gpu(qw_big), to_gpu(idx_big)],
            compiler: DarkFlameMaster,
            device: :gpu
          )

        assert max_abs_diff(got_big, ref_big) <= tol_for(:bf16)
      end

      # 3. Mixed W8 leader + W4 bf16 follower sharing routing indices across BM=16 (pairs=40) and BM=32 (pairs=80)
      for m_mix <- [20, 40] do
        e_mix = 4
        n_mix = 64
        k_mix = 128
        x_mix = rand_tensor(4800 + m_mix, {m_mix, 1, k_mix}, :bf16, 0.15)
        w8_mix = rand_tensor(4810 + m_mix, {e_mix, n_mix, k_mix}, :bf16, 0.15)
        w4_mix = rand_tensor(4820 + m_mix, {e_mix, n_mix, k_mix}, :bf16, 0.15)
        qw8_mix = Quantization.quantize(w8_mix, bits: 8, group_size: 64, mode: :affine)
        qw4_mix = Quantization.quantize(w4_mix, bits: 4, group_size: 64, mode: :affine)

        # Skew routing across 2 of 4 experts so per-expert counts (20 > 16 and 40 > 32)
        # exceed BM=16 and BM=32 and would drop tail rows if sort tiles used BM=32/64.
        idx_mix =
          for(i <- 0..(m_mix * k_top - 1), do: rem(i, 2))
          |> Nx.tensor(type: :s32)
          |> Nx.reshape({m_mix, k_top})

        args_mix = [to_gpu(x_mix), to_gpu(qw8_mix), to_gpu(qw4_mix), to_gpu(idx_mix)]

        ref_mix =
          Nx.Defn.jit_apply(&Ops.moe_mixed_w8_w4_shared_routing/4, args_mix,
            compiler: DarkFlameMaster,
            device: :gpu,
            cuda_w4_mma: false,
            apple_metal4_mma: false
          )

        got_mix =
          Nx.Defn.jit_apply(&Ops.moe_mixed_w8_w4_shared_routing/4, args_mix,
            compiler: DarkFlameMaster,
            device: :gpu
          )

        assert max_abs_diff(got_mix, ref_mix) <= tol_for(:bf16) * 2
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

          assert_bit_exact(out0, out1)
        end
      end
    end
  end
end
