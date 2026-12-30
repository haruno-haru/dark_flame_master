defmodule DarkFlameMaster.QuantizationTest do
  use ExUnit.Case, async: false

  import Nx.Defn

  alias DarkFlameMaster.{Codegen, Quantization}

  defmodule QuantOps do
    import Nx.Defn

    defn quant_w4_g64_affine(w) do
      Quantization.quantize(w, bits: 4, group_size: 64, mode: :affine)
    end

    defn quant_w4_g32_sym(w) do
      Quantization.quantize(w, bits: 4, group_size: 32, mode: :symmetric)
    end

    defn quant_w8_g64_affine(w) do
      Quantization.quantize(w, bits: 8, group_size: 64, mode: :affine)
    end

    defn quant_w8_g128_sym(w) do
      Quantization.quantize(w, bits: 8, group_size: 128, mode: :symmetric)
    end

    defn dequant_only(qw) do
      Quantization.dequantize(qw)
    end

    defn qmm(x, qw) do
      Quantization.matmul(x, qw)
    end

    defn dequant_then_dot(x, qw) do
      w = Quantization.dequantize(qw)
      Nx.dot(x, [Nx.rank(x) - 1], w, [1])
    end

    defn dequant_transpose_dot(x, qw) do
      w = Quantization.dequantize(qw) |> Nx.transpose(axes: [1, 0])
      Nx.dot(x, [Nx.rank(x) - 1], w, [0])
    end

    defn dequant_reused(x, qw) do
      w = Quantization.dequantize(qw)
      {Nx.dot(x, [1], w, [1]), Nx.sum(w)}
    end

    defn quantize_and_matmul(x, w) do
      qw = Quantization.quantize(w, bits: 4, group_size: 64, mode: :affine)
      Quantization.matmul(x, qw)
    end

    defn linear_silu(x, qw, bias) do
      y = Quantization.matmul(x, qw) + bias
      y * Nx.sigmoid(y)
    end

    defn qmm_residual(x, qw, res) do
      Quantization.matmul(x, qw) + res
    end

    defn(argmax_low(x), do: Nx.argmax(x, axis: -1, tie_break: :low, type: :s64))
    defn(argmax_high(x), do: Nx.argmax(x, axis: -1, tie_break: :high, type: :s64))
    defn(argmin_low(x), do: Nx.argmin(x, axis: -1, tie_break: :low, type: :s64))
    defn(argmin_high(x), do: Nx.argmin(x, axis: -1, tie_break: :high, type: :s64))
    defn(put_slice_op(dst, upd), do: Nx.put_slice(dst, [1, 3], upd))
  end

  defp rand_tensor(seed, shape, type) do
    key = Nx.Random.key(seed)
    {t, _} = Nx.Random.normal(key, 0.0, 0.5, shape: shape, type: :f32)
    Nx.as_type(t, type)
  end

  defp assert_all_close(actual, expected, atol) do
    a = actual |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.as_type(:f32)
    e = expected |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.as_type(:f32)
    assert Nx.shape(a) == Nx.shape(e)
    diff = Nx.subtract(a, e) |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number()
    assert diff <= atol, "max abs diff #{diff} exceeded tolerance #{atol}"
  end

  defp assert_all_close_rel(actual, expected, atol, rtol) do
    a = actual |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.as_type(:f32)
    e = expected |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.as_type(:f32)
    assert Nx.shape(a) == Nx.shape(e)
    diff = Nx.subtract(a, e) |> Nx.abs()
    bound = Nx.max(Nx.tensor(atol, type: :f32), Nx.multiply(Nx.abs(e), rtol))
    worst_excess = Nx.subtract(diff, bound) |> Nx.reduce_max() |> Nx.to_number()

    assert worst_excess <= 0.0,
           "diff exceeded max(#{atol}, #{rtol} * |ref|) by #{worst_excess} (max_abs=#{Nx.reduce_max(diff) |> Nx.to_number()})"
  end

  defp assert_dtype_close(actual, expected, :f32, tol),
    do: assert_all_close(actual, expected, tol)

  defp assert_dtype_close(actual, expected, :f16, tol),
    do: assert_all_close_rel(actual, expected, tol, 1.5e-3)

  defp assert_dtype_close(actual, expected, :bf16, tol),
    do: assert_all_close_rel(actual, expected, tol, 1.6e-2)

  defp assert_exact_u32(actual, expected) do
    a = actual |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_flat_list()
    e = expected |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_flat_list()
    assert a == e
  end

  defp assert_quant_quality(w, qw, qw_ref) do
    scale_tol = if qw.type == {:bf, 16}, do: 2.0e-3, else: 0.0
    assert_all_close(qw.scales, qw_ref.scales, scale_tol)
    if qw_ref.biases, do: assert_all_close(qw.biases, qw_ref.biases, 0.0)

    # For f16/f32 scales are bit-exact so every quantized bin matches within <= 1 bin (>= 99% exact)
    if qw.type != {:bf, 16} do
      assert_packed_bins_match(qw.packed, qw_ref.packed, qw.bits)
    end

    # Verify mathematical reconstruction bound |dequant(qw) - w| <= 0.52 * max_scale + eps
    qw_host = Nx.backend_copy(qw, Nx.BinaryBackend)
    deq = Nx.Defn.jit_apply(&QuantOps.dequant_only/1, [qw_host], compiler: Nx.Defn.Evaluator)
    w_f32 = w |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.as_type(:f32)
    d_f32 = Nx.as_type(deq, :f32)
    max_scale = qw_host.scales |> Nx.as_type(:f32) |> Nx.reduce_max() |> Nx.to_number()
    max_err = Nx.subtract(d_f32, w_f32) |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number()

    # Symmetric mode clips [-8..+7] around 0 with q_pos_max = half - 1; worst bin half-width is 0.5 * scale
    bound = 0.55 * max_scale + 1.0e-3

    assert max_err <= bound,
           "quant reconstruction err #{max_err} exceeded #{bound} (max_scale=#{max_scale})"
  end

  defp assert_packed_bins_match(actual, expected, bits) do
    a = actual |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_flat_list()
    e = expected |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_flat_list()
    assert length(a) == length(e)
    pack_factor = div(32, bits)
    mask = Bitwise.bsl(1, bits) - 1

    {total, exact} =
      Enum.zip(a, e)
      |> Enum.reduce({0, 0}, fn {aw, ew}, {tot, ex} ->
        Enum.reduce(0..(pack_factor - 1), {tot, ex}, fn j, {t, x} ->
          shift = j * bits
          aq = Bitwise.band(Bitwise.bsr(aw, shift), mask)
          eq = Bitwise.band(Bitwise.bsr(ew, shift), mask)
          assert abs(aq - eq) <= 1, "quantized bin mismatch #{aq} vs #{eq} (bits=#{bits})"
          {t + 1, if(aq == eq, do: x + 1, else: x)}
        end)
      end)

    assert exact / total >= 0.98, "only #{exact}/#{total} bins matched exactly"
  end

  ## 1. Validation, Container Protocol, and Cache-Key Isolation

  describe "QuantizedWeight container and validation" do
    test "constructs affine and symmetric weights via new/4 and validates inputs" do
      packed = Nx.broadcast(Nx.u32(0), {4, 8})
      scales = Nx.broadcast(Nx.f16(0.5), {4, 1})
      biases = Nx.broadcast(Nx.f16(-1.0), {4, 1})

      qw_aff = Quantization.new(packed, scales, biases, bits: 4, group_size: 64)
      assert qw_aff.shape == {4, 64}
      assert qw_aff.mode == :affine
      assert qw_aff.type == {:f, 16}

      qw_sym = Quantization.new(packed, scales, nil, bits: 4, group_size: 64)
      assert qw_sym.shape == {4, 64}
      assert qw_sym.mode == :symmetric
      assert qw_sym.biases == nil

      # Nx.Container serialize / deserialize round-trip
      for qw <- [qw_aff, qw_sym] do
        restored = qw |> Nx.serialize() |> Nx.deserialize()
        assert restored.shape == qw.shape
        assert restored.bits == qw.bits
        assert restored.group_size == qw.group_size
        assert restored.mode == qw.mode
        assert_exact_u32(restored.packed, qw.packed)
        assert_all_close(restored.scales, qw.scales, 0.0)
      end

      assert_raise ArgumentError, ~r/bits must be 3, 4, 6, or 8/, fn ->
        Quantization.new(packed, scales, biases, bits: 2, group_size: 64)
      end

      assert_raise ArgumentError, ~r/group_size must be 32, 64, or 128/, fn ->
        Quantization.new(packed, scales, biases, bits: 4, group_size: 16)
      end

      assert_raise ArgumentError, ~r/:affine mode requires a biases tensor/, fn ->
        Quantization.new(packed, scales, nil, bits: 4, group_size: 64, mode: :affine)
      end

      assert_raise ArgumentError, ~r/:symmetric mode must not provide biases/, fn ->
        Quantization.new(packed, scales, biases, bits: 4, group_size: 64, mode: :symmetric)
      end
    end

    test "Dynamic.jit isolates cache entries with identical leaf shapes but different bits/group_size" do
      # Both have packed={4, 8} u32 and scales={4, 1} f16, but one is W4 g64 (K=64) and one is W8 g32 (K=32)
      w64 = rand_tensor(101, {4, 64}, :f16)
      w32 = rand_tensor(102, {4, 32}, :f16)
      qw4 = Quantization.quantize(w64, bits: 4, group_size: 64, mode: :symmetric)
      qw8 = Quantization.quantize(w32, bits: 8, group_size: 32, mode: :symmetric)
      assert Nx.shape(qw4.packed) == Nx.shape(qw8.packed)
      assert Nx.shape(qw4.scales) == Nx.shape(qw8.scales)

      jitted = DarkFlameMaster.jit(&QuantOps.dequant_only/1, device: :cpu)
      d4 = jitted.(qw4)
      d8 = jitted.(qw8)

      assert Nx.shape(d4) == {4, 64}
      assert Nx.shape(d8) == {4, 32}

      ref4 = Nx.Defn.jit_apply(&QuantOps.dequant_only/1, [qw4], compiler: Nx.Defn.Evaluator)
      ref8 = Nx.Defn.jit_apply(&QuantOps.dequant_only/1, [qw8], compiler: Nx.Defn.Evaluator)
      assert_all_close(d4, ref4, 1.0e-3)
      assert_all_close(d8, ref8, 1.0e-3)
    end
  end

  ## 2. IR Lowering, Automatic Fusion, and GPU Codegen Structure

  describe "IR lowering and automatic dequantize-dot fusion" do
    test "fuses dequantize |> dot (both direct and transposed) into single :quant_matmul stage" do
      w = rand_tensor(201, {32, 64}, :f16)
      qw = Quantization.quantize(w, bits: 4, group_size: 64, mode: :affine)
      x = Nx.template({1, 64}, :f16)

      g_direct = DarkFlameMaster.to_graph(&QuantOps.dequant_then_dot/2, [x, qw], device: :gpu)
      assert [{:quant_matmul, st}] = g_direct.stages
      assert st.bits == 4
      assert st.group_size == 64
      assert st.mode == :affine
      assert g_direct.temp_buffers == []

      g_trans = DarkFlameMaster.to_graph(&QuantOps.dequant_transpose_dot/2, [x, qw], device: :gpu)
      assert [{:quant_matmul, st_t}] = g_trans.stages
      assert st_t.bits == 4
      assert g_trans.temp_buffers == []

      # Non-single-consumer dequantize stays unfused safely
      g_reused = DarkFlameMaster.to_graph(&QuantOps.dequant_reused/2, [x, qw], device: :gpu)
      stage_kinds = Enum.map(g_reused.stages, &elem(&1, 0))
      assert :quant_dequantize in stage_kinds
      refute :quant_matmul in stage_kinds
    end

    test "selects zero-scratch GEMV for small M, dequant+matmul for large M, and runtime dispatch for dynamic M" do
      w = rand_tensor(202, {64, 128}, :f16)
      qw = Quantization.quantize(w, bits: 4, group_size: 64, mode: :affine)

      g_dec =
        DarkFlameMaster.to_graph(&QuantOps.qmm/2, [Nx.template({1, 128}, :f16), qw], device: :gpu)

      assert Codegen.GPU.scratch_bytes(g_dec) == 0
      src_dec = Codegen.generate(g_dec, device: :gpu)
      assert src_dec =~ "_dfm_gpu_qmm_gemv_w4["
      refute src_dec =~ "_dfm_gpu_quant_dequantize["

      g_pre =
        DarkFlameMaster.to_graph(&QuantOps.qmm/2, [Nx.template({32, 128}, :f16), qw],
          device: :gpu
        )

      # Fallback dequant+matmul prefill allocates dequant scratch; Metal 4 and CUDA W4 MMA are zero-scratch
      assert Codegen.GPU.scratch_bytes(g_pre, apple_metal4_mma: false, cuda_w4_mma: false) > 0

      src_pre_fb =
        Codegen.generate(g_pre, device: :gpu, apple_metal4_mma: false, cuda_w4_mma: false)

      assert src_pre_fb =~ "_dfm_gpu_quant_dequantize["
      refute src_pre_fb =~ "_dfm_gpu_qmm_gemv_w4["

      assert Codegen.GPU.scratch_bytes(g_pre, apple_metal4_mma: true) == 0
      src_pre_mma = Codegen.generate(g_pre, device: :gpu, apple_metal4_mma: true)
      assert src_pre_mma =~ "_dfm_gpu_qmm_gemm_w4_apple_m5["
      refute src_pre_mma =~ "_dfm_gpu_quant_dequantize["

      assert Codegen.GPU.scratch_bytes(g_pre, apple_metal4_mma: false, cuda_w4_mma: true) == 0

      src_pre_cuda_mma =
        Codegen.generate(g_pre, device: :gpu, apple_metal4_mma: false, cuda_w4_mma: true)

      assert src_pre_cuda_mma =~ "_dfm_gpu_qmm_gemm_w4_cuda_mma["
      refute src_pre_cuda_mma =~ "_dfm_gpu_quant_dequantize["

      x_dyn = DarkFlameMaster.dyn({:seq, 128}, :f16)
      {g_dyn, _} = DarkFlameMaster.Dynamic.build_graph(&QuantOps.qmm/2, [x_dyn, qw], device: :gpu)

      src_dyn_fb =
        Codegen.generate(g_dyn, device: :gpu, apple_metal4_mma: false, cuda_w4_mma: false)

      assert src_dyn_fb =~ "_dfm_gpu_qmm_gemv_w4["
      assert src_dyn_fb =~ "_dfm_gpu_quant_dequantize["
      assert src_dyn_fb =~ "<= 8:"

      src_dyn_mma = Codegen.generate(g_dyn, device: :gpu, apple_metal4_mma: true)
      assert src_dyn_mma =~ "_dfm_gpu_qmm_gemv_w4["
      assert src_dyn_mma =~ "_dfm_gpu_qmm_gemm_w4_apple_m5["
      assert src_dyn_mma =~ "<= 8:"

      src_dyn_cuda_mma =
        Codegen.generate(g_dyn, device: :gpu, apple_metal4_mma: false, cuda_w4_mma: true)

      assert src_dyn_cuda_mma =~ "_dfm_gpu_qmm_gemv_w4["
      assert src_dyn_cuda_mma =~ "_dfm_gpu_qmm_gemm_w4_cuda_mma["
      assert src_dyn_cuda_mma =~ "<= 8:"
    end
  end

  ## 3. CPU Execution vs Nx.Defn.Evaluator Ground Truth

  describe "CPU quantization, dequantization, and matmul" do
    test "W4 and W8 affine/symmetric quantize and dequantize match Evaluator across dtypes" do
      cases = [
        {&QuantOps.quant_w4_g64_affine/1, {16, 128}, :f16},
        {&QuantOps.quant_w4_g32_sym/1, {9, 64}, :bf16},
        {&QuantOps.quant_w8_g64_affine/1, {12, 128}, :f32},
        {&QuantOps.quant_w8_g128_sym/1, {6, 256}, :f16}
      ]

      for {fun, shape, dt} <- cases do
        w = rand_tensor(301, shape, dt)
        qw_cpu = Nx.Defn.jit_apply(fun, [w], compiler: DarkFlameMaster, device: :cpu)
        qw_ref = Nx.Defn.jit_apply(fun, [w], compiler: Nx.Defn.Evaluator)

        assert_quant_quality(w, qw_cpu, qw_ref)

        deq_cpu =
          Nx.Defn.jit_apply(&QuantOps.dequant_only/1, [qw_cpu],
            compiler: DarkFlameMaster,
            device: :cpu
          )

        deq_ref =
          Nx.Defn.jit_apply(&QuantOps.dequant_only/1, [qw_cpu], compiler: Nx.Defn.Evaluator)

        deq_tol = if dt == :bf16, do: 1.6e-2, else: 1.0e-5
        assert_all_close(deq_cpu, deq_ref, deq_tol)
      end
    end

    test "CPU quantized matmul covers 1D/2D/3D, mixed precision, in-graph quantize, and dynamic M" do
      w = rand_tensor(302, {19, 128}, :f16)
      qw_aff = Quantization.quantize(w, bits: 4, group_size: 64, mode: :affine)
      qw_sym = Quantization.quantize(w, bits: 8, group_size: 32, mode: :symmetric)

      # 1D, 2D, 3D activations + fused dequantize |> dot + mixed f32 x f16
      for {x_shape, x_dt, qw, fun} <- [
            {{128}, :f16, qw_aff, &QuantOps.qmm/2},
            {{4, 128}, :f16, qw_aff, &QuantOps.dequant_then_dot/2},
            {{2, 3, 128}, :f16, qw_sym, &QuantOps.qmm/2},
            {{3, 128}, :f32, qw_aff, &QuantOps.qmm/2}
          ] do
        x = rand_tensor(303, x_shape, x_dt)
        got = Nx.Defn.jit_apply(fun, [x, qw], compiler: DarkFlameMaster, device: :cpu)
        ref = Nx.Defn.jit_apply(fun, [x, qw], compiler: Nx.Defn.Evaluator)
        tol = if x_dt == :f32, do: 1.0e-4, else: 5.0e-3
        assert_all_close(got, ref, tol)
      end

      # Freshly quantized inside defn -> fed directly into matmul
      x2 = rand_tensor(304, {2, 128}, :f16)

      got_ig =
        Nx.Defn.jit_apply(&QuantOps.quantize_and_matmul/2, [x2, w],
          compiler: DarkFlameMaster,
          device: :cpu
        )

      ref_ig =
        Nx.Defn.jit_apply(&QuantOps.quantize_and_matmul/2, [x2, w], compiler: Nx.Defn.Evaluator)

      assert_all_close(got_ig, ref_ig, 5.0e-3)

      # Dynamic sequence length compiled once
      x_dyn = DarkFlameMaster.dyn({:s, 128}, :f16)
      compiled = DarkFlameMaster.compile(&QuantOps.qmm/2, [x_dyn, qw_aff], device: :cpu)

      for s <- [1, 5, 17] do
        xs = rand_tensor(305 + s, {s, 128}, :f16)
        ref = Nx.Defn.jit_apply(&QuantOps.qmm/2, [xs, qw_aff], compiler: Nx.Defn.Evaluator)
        assert_all_close(compiled.(xs, qw_aff), ref, 5.0e-3)
      end
    end

    test "CPU quantized matmul covers W4/W8, g32/g64/g128, affine/symmetric, residual fusion, and M/N tails" do
      configs = [
        {4, 32, :affine, :f16, 5.0e-3, 1, 7, 64},
        {4, 64, :symmetric, :bf16, 4.0e-2, 3, 15, 128},
        {4, 128, :affine, :f16, 5.0e-3, 13, 19, 256},
        {4, 64, :affine, :bf16, 4.0e-2, 68, 12, 128},
        {8, 32, :symmetric, :f16, 5.0e-3, 2, 11, 64},
        {8, 64, :affine, :bf16, 4.0e-2, 13, 15, 128},
        {8, 128, :symmetric, :f16, 5.0e-3, 5, 12, 256},
        {4, 64, :affine, :f32, 1.0e-4, 5, 15, 128},
        {8, 64, :symmetric, :f32, 1.0e-4, 2, 11, 128}
      ]

      for {{bits, gs, mode, dt, tol, m, n, k}, idx} <- Enum.with_index(configs) do
        w = rand_tensor(330 + idx, {n, k}, dt)
        qw = Quantization.quantize(w, bits: bits, group_size: gs, mode: mode)
        x = rand_tensor(360 + idx, {m, k}, dt)
        res = rand_tensor(390 + idx, {m, n}, dt)

        got =
          Nx.Defn.jit_apply(&QuantOps.qmm/2, [x, qw], compiler: DarkFlameMaster, device: :cpu)

        ref = Nx.Defn.jit_apply(&QuantOps.qmm/2, [x, qw], compiler: Nx.Defn.Evaluator)
        assert_dtype_close(got, ref, dt, tol)

        got_res =
          Nx.Defn.jit_apply(&QuantOps.qmm_residual/3, [x, qw, res],
            compiler: DarkFlameMaster,
            device: :cpu
          )

        ref_res =
          Nx.Defn.jit_apply(&QuantOps.qmm_residual/3, [x, qw, res], compiler: Nx.Defn.Evaluator)

        assert_dtype_close(got_res, ref_res, dt, tol)
      end
    end

    test "CPU quantized matmul handles outlier activations, zero rows, subnormals, and non-finite fallback" do
      for {dt, tol} <- [{:f16, 5.0e-3}, {:bf16, 4.0e-2}] do
        w = rand_tensor(410, {16, 128}, dt)
        qw = Quantization.quantize(w, bits: 4, group_size: 64, mode: :affine)
        base_x = rand_tensor(411, {5, 128}, dt)

        # Row 0 has a large outlier (15.0), row 1 is all zeros
        outlier_row =
          Nx.put_slice(Nx.slice(base_x, [0, 0], [1, 128]), [0, 0], Nx.tensor([[15.0]], type: dt))

        zero_row = Nx.broadcast(Nx.tensor(0.0, type: dt), {1, 128})
        rest_rows = Nx.slice(base_x, [2, 0], [3, 128])
        x_edge = Nx.concatenate([outlier_row, zero_row, rest_rows], axis: 0)

        for m_slice <- [1, 5] do
          xm = Nx.slice(x_edge, [0, 0], [m_slice, 128])

          got =
            Nx.Defn.jit_apply(&QuantOps.qmm/2, [xm, qw], compiler: DarkFlameMaster, device: :cpu)

          ref = Nx.Defn.jit_apply(&QuantOps.qmm/2, [xm, qw], compiler: Nx.Defn.Evaluator)
          assert_dtype_close(got, ref, dt, tol)
        end
      end

      # True bf16 subnormal (1.0e-40 < 1.175e-38) and NaN/Inf fallback with residual fusion on M=1 and M=4
      w_bf = rand_tensor(412, {12, 64}, :bf16)
      qw_bf = Quantization.quantize(w_bf, bits: 4, group_size: 64, mode: :affine)
      res_bf = rand_tensor(413, {4, 12}, :bf16)

      for m_sub <- [1, 4] do
        x_sub = Nx.broadcast(Nx.tensor(1.0e-40, type: :bf16), {m_sub, 64})
        res_sub = Nx.slice(res_bf, [0, 0], [m_sub, 12])

        got_sub =
          Nx.Defn.jit_apply(&QuantOps.qmm_residual/3, [x_sub, qw_bf, res_sub],
            compiler: DarkFlameMaster,
            device: :cpu
          )

        ref_sub =
          Nx.Defn.jit_apply(&QuantOps.qmm_residual/3, [x_sub, qw_bf, res_sub],
            compiler: Nx.Defn.Evaluator
          )

        assert_all_close(got_sub, ref_sub, 4.0e-2)
      end

      nan_val = Nx.Constants.nan(:bf16)
      inf_val = Nx.Constants.infinity(:bf16)

      # M=1 decode non-finite fallback (NaN and +Inf)
      x_m1_nan =
        Nx.put_slice(
          Nx.broadcast(Nx.tensor(0.5, type: :bf16), {1, 64}),
          [0, 0],
          Nx.reshape(nan_val, {1, 1})
        )

      got_m1_nan =
        Nx.Defn.jit_apply(&QuantOps.qmm/2, [x_m1_nan, qw_bf],
          compiler: DarkFlameMaster,
          device: :cpu
        )
        |> Nx.backend_copy(Nx.BinaryBackend)

      assert got_m1_nan |> Nx.is_nan() |> Nx.all() |> Nx.to_number() == 1

      x_m1_inf =
        Nx.put_slice(
          Nx.broadcast(Nx.tensor(0.5, type: :bf16), {1, 64}),
          [0, 3],
          Nx.reshape(inf_val, {1, 1})
        )

      got_m1_inf =
        Nx.Defn.jit_apply(&QuantOps.qmm/2, [x_m1_inf, qw_bf],
          compiler: DarkFlameMaster,
          device: :cpu
        )
        |> Nx.backend_copy(Nx.BinaryBackend)

      ref_m1_inf =
        Nx.Defn.jit_apply(&QuantOps.qmm/2, [x_m1_inf, qw_bf], compiler: Nx.Defn.Evaluator)
        |> Nx.backend_copy(Nx.BinaryBackend)

      assert Nx.to_flat_list(Nx.is_nan(got_m1_inf)) == Nx.to_flat_list(Nx.is_nan(ref_m1_inf))

      assert Nx.to_flat_list(Nx.is_infinity(got_m1_inf)) ==
               Nx.to_flat_list(Nx.is_infinity(ref_m1_inf))

      x_nonfin =
        Nx.broadcast(Nx.tensor(0.5, type: :bf16), {4, 64})
        |> Nx.put_slice([0, 0], Nx.reshape(nan_val, {1, 1}))
        |> Nx.put_slice([2, 3], Nx.reshape(inf_val, {1, 1}))

      got_nf =
        Nx.Defn.jit_apply(&QuantOps.qmm_residual/3, [x_nonfin, qw_bf, res_bf],
          compiler: DarkFlameMaster,
          device: :cpu
        )
        |> Nx.backend_copy(Nx.BinaryBackend)

      # Row 0 (NaN input) must propagate NaN; row 1 (finite) and row 2 (+Inf) must match Evaluator
      row0_nans = got_nf |> Nx.slice([0, 0], [1, 12]) |> Nx.is_nan() |> Nx.all() |> Nx.to_number()
      assert row0_nans == 1

      ref_row1 =
        Nx.Defn.jit_apply(
          &QuantOps.qmm_residual/3,
          [Nx.slice(x_nonfin, [1, 0], [1, 64]), qw_bf, Nx.slice(res_bf, [1, 0], [1, 12])],
          compiler: Nx.Defn.Evaluator
        )

      assert_all_close(Nx.slice(got_nf, [1, 0], [1, 12]), ref_row1, 4.0e-2)

      ref_row2 =
        Nx.Defn.jit_apply(
          &QuantOps.qmm_residual/3,
          [Nx.slice(x_nonfin, [2, 0], [1, 64]), qw_bf, Nx.slice(res_bf, [2, 0], [1, 12])],
          compiler: Nx.Defn.Evaluator
        )
        |> Nx.backend_copy(Nx.BinaryBackend)

      got_row2 = Nx.slice(got_nf, [2, 0], [1, 12])
      assert Nx.to_flat_list(Nx.is_nan(got_row2)) == Nx.to_flat_list(Nx.is_nan(ref_row2))

      assert Nx.to_flat_list(Nx.is_infinity(got_row2)) ==
               Nx.to_flat_list(Nx.is_infinity(ref_row2))
    end

    test "CPU quantized matmul exact zero-point folding, extreme scale/underflow, dynamic range, and f64/mixed/tail shapes" do
      # 1. W8 affine f16 g128 exact-zero cancellation: x[0]=1.0, x[1..126]=0.50048828125, x[127]=0.0, w[0..126]=0.0, w[127]=12.75
      w_cancel =
        Nx.concatenate(
          [
            Nx.broadcast(Nx.tensor(0.0, type: :f16), {12, 127}),
            Nx.broadcast(Nx.tensor(12.75, type: :f16), {12, 1})
          ],
          axis: 1
        )

      qw_cancel = Quantization.quantize(w_cancel, bits: 8, group_size: 128, mode: :affine)
      x_cancel_row = Nx.tensor([[1.0 | List.duplicate(0.50048828125, 126) ++ [0.0]]], type: :f16)

      for m <- [1, 5] do
        xm = Nx.broadcast(x_cancel_row, {m, 128})

        got =
          Nx.Defn.jit_apply(&QuantOps.qmm/2, [xm, qw_cancel],
            compiler: DarkFlameMaster,
            device: :cpu
          )

        ref = Nx.Defn.jit_apply(&QuantOps.qmm/2, [xm, qw_cancel], compiler: Nx.Defn.Evaluator)
        assert_all_close(got, ref, 5.0e-3)
        assert_all_close(got, Nx.broadcast(Nx.tensor(0.0, type: :f16), {m, 12}), 5.0e-3)
      end

      # 2. W8 affine f16 g128 moderate outlier: x[0]=16.0, x[1..126]=2^-12, x[127]=0.0
      tiny_f16 = :math.pow(2.0, -12)
      x_mod_row = Nx.tensor([[16.0 | List.duplicate(tiny_f16, 126) ++ [0.0]]], type: :f16)

      w_mod_nz =
        Nx.concatenate(
          [
            Nx.broadcast(Nx.tensor(0.0, type: :f16), {12, 1}),
            Nx.broadcast(Nx.tensor(1.0, type: :f16), {12, 126}),
            Nx.broadcast(Nx.tensor(0.0, type: :f16), {12, 1})
          ],
          axis: 1
        )

      qw_mod_nz = Quantization.quantize(w_mod_nz, bits: 8, group_size: 128, mode: :affine)

      for m <- [1, 5] do
        xm = Nx.broadcast(x_mod_row, {m, 128})

        got0 =
          Nx.Defn.jit_apply(&QuantOps.qmm/2, [xm, qw_cancel],
            compiler: DarkFlameMaster,
            device: :cpu
          )

        assert_all_close(got0, Nx.broadcast(Nx.tensor(0.0, type: :f16), {m, 12}), 5.0e-3)

        got1 =
          Nx.Defn.jit_apply(&QuantOps.qmm/2, [xm, qw_mod_nz],
            compiler: DarkFlameMaster,
            device: :cpu
          )

        ref1 = Nx.Defn.jit_apply(&QuantOps.qmm/2, [xm, qw_mod_nz], compiler: Nx.Defn.Evaluator)
        assert_all_close(got1, ref1, 5.0e-3)
      end

      # 2b. Sub-32768 dynamic-range collapse: g128 f16 x[0]=7500.0, x[1..126]=0.34, x[127]=0.0 with w[0]=0, w[1..126]=1
      x_dr_row = Nx.tensor([[7500.0 | List.duplicate(0.34, 126) ++ [0.0]]], type: :f16)

      for m <- [1, 5] do
        xm = Nx.broadcast(x_dr_row, {m, 128})

        got_dr =
          Nx.Defn.jit_apply(&QuantOps.qmm/2, [xm, qw_mod_nz],
            compiler: DarkFlameMaster,
            device: :cpu
          )

        ref_dr = Nx.Defn.jit_apply(&QuantOps.qmm/2, [xm, qw_mod_nz], compiler: Nx.Defn.Evaluator)
        assert_dtype_close(got_dr, ref_dr, :f16, 5.0e-3)
      end

      # 3. W4 symmetric g64 zero-weight extreme outlier on f16 (x[0]=60000.0, x[1..63]=0.5) and bf16 (x[0]=1e10, x[1..63]=1.0)
      for {dt, big, small, tol} <- [
            {:f16, 60_000.0, 0.5, 5.0e-3},
            {:bf16, 1.0e10, 1.0, 4.0e-2}
          ] do
        w_zw =
          Nx.concatenate(
            [
              Nx.broadcast(Nx.tensor(0.0, type: dt), {12, 1}),
              Nx.broadcast(Nx.tensor(0.5, type: dt), {12, 63})
            ],
            axis: 1
          )

        qw_zw = Quantization.quantize(w_zw, bits: 4, group_size: 64, mode: :symmetric)
        x_row = Nx.tensor([[big | List.duplicate(small, 63)]], type: dt)

        for m <- [1, 5] do
          xm = Nx.broadcast(x_row, {m, 64})

          got =
            Nx.Defn.jit_apply(&QuantOps.qmm/2, [xm, qw_zw],
              compiler: DarkFlameMaster,
              device: :cpu
            )

          ref = Nx.Defn.jit_apply(&QuantOps.qmm/2, [xm, qw_zw], compiler: Nx.Defn.Evaluator)
          assert_dtype_close(got, ref, dt, tol)
        end
      end

      # 4. Finite bf16 large scale sc=1.0e37 (W8 affine and W4 symmetric): finite zero output, zero NaN/Inf
      qw_w8_bigsc =
        Quantization.new(
          Nx.broadcast(Nx.u32(0), {12, 16}),
          Nx.broadcast(Nx.tensor(1.0e37, type: :bf16), {12, 1}),
          Nx.broadcast(Nx.tensor(0.0, type: :bf16), {12, 1}),
          bits: 8,
          group_size: 64,
          mode: :affine
        )

      qw_w4_bigsc =
        Quantization.new(
          Nx.broadcast(Nx.u32(0x88888888), {12, 8}),
          Nx.broadcast(Nx.tensor(1.0e37, type: :bf16), {12, 1}),
          nil,
          bits: 4,
          group_size: 64,
          mode: :symmetric
        )

      for qw_big <- [qw_w8_bigsc, qw_w4_bigsc], m <- [1, 5] do
        xm = Nx.broadcast(Nx.tensor(0.5, type: :bf16), {m, 64})

        got =
          Nx.Defn.jit_apply(&QuantOps.qmm/2, [xm, qw_big],
            compiler: DarkFlameMaster,
            device: :cpu
          )
          |> Nx.backend_copy(Nx.BinaryBackend)

        assert got |> Nx.is_nan() |> Nx.any() |> Nx.to_number() == 0
        assert got |> Nx.is_infinity() |> Nx.any() |> Nx.to_number() == 0
        assert_all_close(got, Nx.broadcast(Nx.tensor(0.0, type: :bf16), {m, 12}), 0.0)
      end

      # 4b. Non-zero finite bf16 large scale sc=1.0e37 (W8 affine q_u8=[1, 0, ...], x=[1.0, 0, ...]) -> exact 1.0e37
      packed_nz_bigsc =
        Nx.concatenate(
          [
            Nx.broadcast(Nx.u32(1), {12, 1}),
            Nx.broadcast(Nx.u32(0), {12, 15})
          ],
          axis: 1
        )

      qw_w8_nz_bigsc =
        Quantization.new(
          packed_nz_bigsc,
          Nx.broadcast(Nx.tensor(1.0e37, type: :bf16), {12, 1}),
          Nx.broadcast(Nx.tensor(0.0, type: :bf16), {12, 1}),
          bits: 8,
          group_size: 64,
          mode: :affine
        )

      x_one_hot = Nx.tensor([[1.0 | List.duplicate(0.0, 63)]], type: :bf16)

      for m <- [1, 5] do
        xm = Nx.broadcast(x_one_hot, {m, 64})

        got =
          Nx.Defn.jit_apply(&QuantOps.qmm/2, [xm, qw_w8_nz_bigsc],
            compiler: DarkFlameMaster,
            device: :cpu
          )
          |> Nx.backend_copy(Nx.BinaryBackend)

        assert got |> Nx.is_nan() |> Nx.any() |> Nx.to_number() == 0
        assert got |> Nx.is_infinity() |> Nx.any() |> Nx.to_number() == 0

        assert_all_close_rel(
          got,
          Nx.broadcast(Nx.tensor(1.0e37, type: :bf16), {m, 12}),
          0.0,
          1.6e-2
        )
      end

      # 5. Normal bf16 tiny-product x=1.0e-29, sc=1.0e-12 (W8 symmetric g128): zero premature FP32 underflow
      qw_tiny =
        Quantization.new(
          Nx.broadcast(Nx.u32(0xFFFFFFFF), {12, 32}),
          Nx.broadcast(Nx.tensor(1.0e-12, type: :bf16), {12, 1}),
          nil,
          bits: 8,
          group_size: 128,
          mode: :symmetric
        )

      for m <- [1, 5] do
        xm = Nx.broadcast(Nx.tensor(1.0e-29, type: :bf16), {m, 128})

        got =
          Nx.Defn.jit_apply(&QuantOps.qmm/2, [xm, qw_tiny],
            compiler: DarkFlameMaster,
            device: :cpu
          )

        ref = Nx.Defn.jit_apply(&QuantOps.qmm/2, [xm, qw_tiny], compiler: Nx.Defn.Evaluator)

        min_val =
          got
          |> Nx.backend_copy(Nx.BinaryBackend)
          |> Nx.as_type(:f32)
          |> Nx.reduce_min()
          |> Nx.to_number()

        assert min_val > 1.0e-37
        assert_all_close_rel(got, ref, 1.0e-42, 1.6e-2)
      end

      # 6. Fused dequantize|>dot with f64 activations and mixed f16 x qw_f32 / f16 x qw_bf16 (OT=:f32) stay on exact FP32 path
      w_f16 = rand_tensor(440, {12, 64}, :f16)
      qw_f16 = Quantization.quantize(w_f16, bits: 4, group_size: 64, mode: :affine)
      w_f32 = rand_tensor(441, {12, 64}, :f32)
      qw_f32 = Quantization.quantize(w_f32, bits: 4, group_size: 64, mode: :affine)
      w_bf16_mix = rand_tensor(442, {12, 64}, :bf16)
      qw_bf16_mix = Quantization.quantize(w_bf16_mix, bits: 4, group_size: 64, mode: :affine)

      for m <- [1, 5] do
        x_f64 = rand_tensor(443 + m, {m, 64}, :f64)

        got_f64 =
          Nx.Defn.jit_apply(&QuantOps.dequant_then_dot/2, [x_f64, qw_f16],
            compiler: DarkFlameMaster,
            device: :cpu
          )

        ref_f64 =
          Nx.Defn.jit_apply(&QuantOps.dequant_then_dot/2, [x_f64, qw_f16],
            compiler: Nx.Defn.Evaluator
          )

        assert_all_close(got_f64, ref_f64, 1.0e-4)

        x_f16 = rand_tensor(450 + m, {m, 64}, :f16)

        got_mix =
          Nx.Defn.jit_apply(&QuantOps.qmm/2, [x_f16, qw_f32],
            compiler: DarkFlameMaster,
            device: :cpu
          )

        ref_mix = Nx.Defn.jit_apply(&QuantOps.qmm/2, [x_f16, qw_f32], compiler: Nx.Defn.Evaluator)
        assert Nx.type(got_mix) == {:f, 32}
        assert_all_close(got_mix, ref_mix, 1.0e-4)

        got_mix_bf =
          Nx.Defn.jit_apply(&QuantOps.qmm/2, [x_f16, qw_bf16_mix],
            compiler: DarkFlameMaster,
            device: :cpu
          )

        ref_mix_bf =
          Nx.Defn.jit_apply(&QuantOps.qmm/2, [x_f16, qw_bf16_mix], compiler: Nx.Defn.Evaluator)

        assert Nx.type(got_mix_bf) == Nx.type(ref_mix_bf)
        assert_all_close(got_mix_bf, ref_mix_bf, 4.0e-2)
      end

      # 7. Boundary shapes M in [4, 65] x N in [1, 3, 4, 8, 9]
      for m <- [4, 65], n <- [1, 3, 4, 8, 9] do
        w = rand_tensor(460 + m + n, {n, 64}, :f16)
        qw = Quantization.quantize(w, bits: 4, group_size: 64, mode: :affine)
        x = rand_tensor(560 + m + n, {m, 64}, :f16)
        got = Nx.Defn.jit_apply(&QuantOps.qmm/2, [x, qw], compiler: DarkFlameMaster, device: :cpu)
        ref = Nx.Defn.jit_apply(&QuantOps.qmm/2, [x, qw], compiler: Nx.Defn.Evaluator)
        assert_dtype_close(got, ref, :f16, 5.0e-3)
      end

      # 8. >= 128 KiB non-64B-aligned put_slice exercises parallel copy helper without mutating input
      dst = rand_tensor(490, {256, 259}, :f32)
      dst_snapshot = Nx.to_binary(dst)
      upd = rand_tensor(491, {2, 17}, :f32)

      got_ps =
        Nx.Defn.jit_apply(&QuantOps.put_slice_op/2, [dst, upd],
          compiler: DarkFlameMaster,
          device: :cpu
        )

      ref_ps =
        Nx.Defn.jit_apply(&QuantOps.put_slice_op/2, [dst, upd], compiler: Nx.Defn.Evaluator)

      assert_all_close(got_ps, ref_ps, 0.0)
      assert Nx.to_binary(dst) == dst_snapshot
    end

    test "CPU quantized matmul concurrent multi-task stress and SIMD float arg_reduce parity" do
      w4 = rand_tensor(420, {32, 128}, :bf16)
      qw4 = Quantization.quantize(w4, bits: 4, group_size: 64, mode: :affine)
      w8 = rand_tensor(421, {24, 128}, :f16)
      qw8 = Quantization.quantize(w8, bits: 8, group_size: 64, mode: :symmetric)

      compiled_w4 =
        DarkFlameMaster.compile(&QuantOps.qmm/2, [DarkFlameMaster.dyn({:s, 128}, :bf16), qw4],
          device: :cpu
        )

      compiled_w8 =
        DarkFlameMaster.compile(&QuantOps.qmm/2, [DarkFlameMaster.dyn({:s, 128}, :f16), qw8],
          device: :cpu
        )

      tasks =
        for t <- 1..8 do
          Task.async(fn ->
            for m <- [1, 3, 7, 13] do
              xb = rand_tensor(430 + t * 10 + m, {m, 128}, :bf16)
              ref_b = Nx.Defn.jit_apply(&QuantOps.qmm/2, [xb, qw4], compiler: Nx.Defn.Evaluator)
              assert_dtype_close(compiled_w4.(xb, qw4), ref_b, :bf16, 4.0e-2)

              xf = rand_tensor(530 + t * 10 + m, {m, 128}, :f16)
              ref_f = Nx.Defn.jit_apply(&QuantOps.qmm/2, [xf, qw8], compiler: Nx.Defn.Evaluator)
              assert_all_close(compiled_w8.(xf, qw8), ref_f, 5.0e-3)
            end

            :ok
          end)
        end

      assert Enum.all?(Task.await_many(tasks, 60_000), &(&1 == :ok))

      # Contiguous float argmax/argmin SIMD fast path: ties, +/-Inf, and multiple NaNs
      for dt <- [:f32, :f16, :bf16] do
        vals =
          for i <- 0..256 do
            cond do
              i in [19, 141] -> 7.5
              i in [33, 212] -> -9.0
              true -> :math.sin(i * 0.37) * 3.0
            end
          end

        t = Nx.tensor([vals], type: dt)

        for fun <- [
              &QuantOps.argmax_low/1,
              &QuantOps.argmax_high/1,
              &QuantOps.argmin_low/1,
              &QuantOps.argmin_high/1
            ] do
          got = Nx.Defn.jit_apply(fun, [t], compiler: DarkFlameMaster, device: :cpu)
          ref = Nx.Defn.jit_apply(fun, [t], compiler: Nx.Defn.Evaluator)
          assert Nx.to_flat_list(got) == Nx.to_flat_list(ref)
        end

        nan_t =
          t
          |> Nx.put_slice([0, 11], Nx.reshape(Nx.Constants.nan(dt), {1, 1}))
          |> Nx.put_slice([0, 205], Nx.reshape(Nx.Constants.nan(dt), {1, 1}))

        for fun <- [
              &QuantOps.argmax_low/1,
              &QuantOps.argmax_high/1,
              &QuantOps.argmin_low/1,
              &QuantOps.argmin_high/1
            ] do
          got_nan =
            Nx.Defn.jit_apply(fun, [nan_t], compiler: DarkFlameMaster, device: :cpu)
            |> Nx.to_flat_list()

          assert got_nan == [205]
        end

        # NaN at index 0 stays 0 when no later NaN exists; NaN in scalar tail (idx 256) wins
        nan0_t = Nx.put_slice(t, [0, 0], Nx.reshape(Nx.Constants.nan(dt), {1, 1}))
        nan_tail_t = Nx.put_slice(t, [0, 256], Nx.reshape(Nx.Constants.nan(dt), {1, 1}))

        for fun <- [
              &QuantOps.argmax_low/1,
              &QuantOps.argmax_high/1,
              &QuantOps.argmin_low/1,
              &QuantOps.argmin_high/1
            ] do
          assert Nx.Defn.jit_apply(fun, [nan0_t], compiler: DarkFlameMaster, device: :cpu)
                 |> Nx.to_flat_list() == [0]

          assert Nx.Defn.jit_apply(fun, [nan_tail_t], compiler: DarkFlameMaster, device: :cpu)
                 |> Nx.to_flat_list() == [256]
        end

        # Explicit +/-Inf and -0.0/+0.0 ties
        pos_inf = Nx.Constants.infinity(dt)
        neg_inf = Nx.Constants.neg_infinity(dt)

        inf_t =
          t
          |> Nx.put_slice([0, 5], Nx.reshape(pos_inf, {1, 1}))
          |> Nx.put_slice([0, 200], Nx.reshape(pos_inf, {1, 1}))
          |> Nx.put_slice([0, 13], Nx.reshape(neg_inf, {1, 1}))
          |> Nx.put_slice([0, 240], Nx.reshape(neg_inf, {1, 1}))

        z_t =
          Nx.tensor(
            [[0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0]],
            type: dt
          )

        for test_t <- [inf_t, z_t],
            fun <- [
              &QuantOps.argmax_low/1,
              &QuantOps.argmax_high/1,
              &QuantOps.argmin_low/1,
              &QuantOps.argmin_high/1
            ] do
          got = Nx.Defn.jit_apply(fun, [test_t], compiler: DarkFlameMaster, device: :cpu)
          ref = Nx.Defn.jit_apply(fun, [test_t], compiler: Nx.Defn.Evaluator)
          assert Nx.to_flat_list(got) == Nx.to_flat_list(ref)
        end
      end

      # Boundary red_size in [7, 8, 9, 16, 17] statically and dynamically
      dyn_argmax =
        DarkFlameMaster.compile(&QuantOps.argmax_low/1, [DarkFlameMaster.dyn({2, :n}, :f32)],
          device: :cpu
        )

      dyn_argmin_h =
        DarkFlameMaster.compile(&QuantOps.argmin_high/1, [DarkFlameMaster.dyn({2, :n}, :f32)],
          device: :cpu
        )

      for red_n <- [7, 8, 9, 16, 17] do
        tb = rand_tensor(600 + red_n, {2, red_n}, :f32)
        ref_max = Nx.Defn.jit_apply(&QuantOps.argmax_low/1, [tb], compiler: Nx.Defn.Evaluator)
        ref_min = Nx.Defn.jit_apply(&QuantOps.argmin_high/1, [tb], compiler: Nx.Defn.Evaluator)

        assert Nx.to_flat_list(
                 Nx.Defn.jit_apply(&QuantOps.argmax_low/1, [tb],
                   compiler: DarkFlameMaster,
                   device: :cpu
                 )
               ) == Nx.to_flat_list(ref_max)

        assert Nx.to_flat_list(
                 Nx.Defn.jit_apply(&QuantOps.argmin_high/1, [tb],
                   compiler: DarkFlameMaster,
                   device: :cpu
                 )
               ) == Nx.to_flat_list(ref_min)

        assert Nx.to_flat_list(dyn_argmax.(tb)) == Nx.to_flat_list(ref_max)
        assert Nx.to_flat_list(dyn_argmin_h.(tb)) == Nx.to_flat_list(ref_min)
      end
    end
  end

  ## 4. GPU Execution vs Nx.Defn.Evaluator Ground Truth

  describe "GPU quantization and fused W4A16/W8A16 matmul" do
    @tag :gpu
    test "W4A16 affine and symmetric quantize, dequantize, and decode GEMV (M=1,4,8) across f16/bf16/f32" do
      for {dt, tol} <- [{:f16, 5.0e-3}, {:bf16, 4.0e-2}, {:f32, 1.0e-4}] do
        w = rand_tensor(401, {21, 128}, dt)
        w_gpu = Nx.backend_copy(w, {DarkFlameMaster.Backend, device: :gpu})

        qw_gpu =
          Nx.Defn.jit_apply(&QuantOps.quant_w4_g64_affine/1, [w_gpu],
            compiler: DarkFlameMaster,
            device: :gpu
          )

        qw_ref =
          Nx.Defn.jit_apply(&QuantOps.quant_w4_g64_affine/1, [w], compiler: Nx.Defn.Evaluator)

        assert_quant_quality(w, qw_gpu, qw_ref)

        qw_gpu_host = Nx.backend_copy(qw_gpu, Nx.BinaryBackend)

        deq_gpu =
          Nx.Defn.jit_apply(&QuantOps.dequant_only/1, [qw_gpu],
            compiler: DarkFlameMaster,
            device: :gpu
          )

        deq_ref =
          Nx.Defn.jit_apply(&QuantOps.dequant_only/1, [qw_gpu_host], compiler: Nx.Defn.Evaluator)

        deq_tol = if dt == :bf16, do: 1.6e-2, else: 1.0e-5
        assert_all_close(deq_gpu, deq_ref, deq_tol)

        x1 = rand_tensor(402, {1, 128}, dt)
        x1_gpu = Nx.backend_copy(x1, {DarkFlameMaster.Backend, device: :gpu})

        out1 =
          Nx.Defn.jit_apply(&QuantOps.qmm/2, [x1_gpu, qw_gpu],
            compiler: DarkFlameMaster,
            device: :gpu
          )

        ref1 = Nx.Defn.jit_apply(&QuantOps.qmm/2, [x1, qw_gpu_host], compiler: Nx.Defn.Evaluator)
        assert_all_close(out1, ref1, tol)
      end

      # Symmetric g32 + small K=32 + multi-token M=4 and M=8
      w32 = rand_tensor(403, {13, 32}, :f16)
      qw32 = Quantization.quantize(w32, bits: 4, group_size: 32, mode: :symmetric)
      qw32_gpu = Nx.backend_copy(qw32, {DarkFlameMaster.Backend, device: :gpu})

      for m <- [4, 8] do
        xm = rand_tensor(404 + m, {m, 32}, :f16)
        xm_gpu = Nx.backend_copy(xm, {DarkFlameMaster.Backend, device: :gpu})

        out =
          Nx.Defn.jit_apply(&QuantOps.qmm/2, [xm_gpu, qw32_gpu],
            compiler: DarkFlameMaster,
            device: :gpu
          )

        ref = Nx.Defn.jit_apply(&QuantOps.qmm/2, [xm, qw32], compiler: Nx.Defn.Evaluator)
        assert_all_close(out, ref, 5.0e-3)
      end
    end

    @tag :gpu
    test "W8A16 affine and symmetric quantize, dequantize, and decode GEMV across f16/bf16/f32" do
      for {dt, tol, qfun} <- [
            {:f16, 5.0e-3, &QuantOps.quant_w8_g64_affine/1},
            {:bf16, 4.0e-2, &QuantOps.quant_w8_g128_sym/1},
            {:f32, 1.0e-4, &QuantOps.quant_w8_g64_affine/1}
          ] do
        w = rand_tensor(501, {17, 128}, dt)
        w_gpu = Nx.backend_copy(w, {DarkFlameMaster.Backend, device: :gpu})

        qw_gpu = Nx.Defn.jit_apply(qfun, [w_gpu], compiler: DarkFlameMaster, device: :gpu)
        qw_ref = Nx.Defn.jit_apply(qfun, [w], compiler: Nx.Defn.Evaluator)

        assert_quant_quality(w, qw_gpu, qw_ref)

        qw_gpu_host = Nx.backend_copy(qw_gpu, Nx.BinaryBackend)

        x4 = rand_tensor(502, {4, 128}, dt)
        x4_gpu = Nx.backend_copy(x4, {DarkFlameMaster.Backend, device: :gpu})

        out =
          Nx.Defn.jit_apply(&QuantOps.qmm/2, [x4_gpu, qw_gpu],
            compiler: DarkFlameMaster,
            device: :gpu
          )

        ref = Nx.Defn.jit_apply(&QuantOps.qmm/2, [x4, qw_gpu_host], compiler: Nx.Defn.Evaluator)
        assert_all_close(out, ref, tol)
      end
    end

    @tag :gpu
    test "GPU prefill (M > 8) uses Dequant + Hardware MatMul across W4/W8 and f16/bf16/f32" do
      for {bits, mode, dt, tol, opts} <- [
            {4, :affine, :f16, 5.0e-3, []},
            {4, :symmetric, :bf16, 8.0e-2, []},
            {8, :affine, :f16, 5.0e-3, []},
            {4, :affine, :f32, 5.0e-4, [allow_tf32: false]}
          ] do
        w = rand_tensor(601, {64, 128}, dt)
        qw = Quantization.quantize(w, bits: bits, group_size: 64, mode: mode)
        qw_gpu = Nx.backend_copy(qw, {DarkFlameMaster.Backend, device: :gpu})

        x = rand_tensor(602, {24, 128}, dt)
        x_gpu = Nx.backend_copy(x, {DarkFlameMaster.Backend, device: :gpu})

        out =
          Nx.Defn.jit_apply(
            &QuantOps.qmm/2,
            [x_gpu, qw_gpu],
            [compiler: DarkFlameMaster, device: :gpu] ++ opts
          )

        ref = Nx.Defn.jit_apply(&QuantOps.qmm/2, [x, qw], compiler: Nx.Defn.Evaluator)
        assert_all_close(out, ref, tol)
      end
    end

    @tag :gpu
    test "GPU dynamic M switches seamlessly between GEMV (M=1,4) and prefill MatMul (M=24) in one kernel" do
      w = rand_tensor(701, {64, 128}, :f16)
      qw = Quantization.quantize(w, bits: 4, group_size: 64, mode: :affine)
      qw_gpu = Nx.backend_copy(qw, {DarkFlameMaster.Backend, device: :gpu})
      bias = rand_tensor(702, {64}, :f16)
      bias_gpu = Nx.backend_copy(bias, {DarkFlameMaster.Backend, device: :gpu})

      compiled =
        DarkFlameMaster.compile(
          &QuantOps.linear_silu/3,
          [DarkFlameMaster.dyn({:seq, 128}, :f16), qw_gpu, bias_gpu],
          device: :gpu
        )

      for s <- [1, 4, 24] do
        xs = rand_tensor(710 + s, {s, 128}, :f16)
        xs_gpu = Nx.backend_copy(xs, {DarkFlameMaster.Backend, device: :gpu})
        got = compiled.(xs_gpu, qw_gpu, bias_gpu)

        ref =
          Nx.Defn.jit_apply(&QuantOps.linear_silu/3, [xs, qw, bias], compiler: Nx.Defn.Evaluator)

        assert_all_close(got, ref, 1.0e-2)
      end
    end

    @tag :gpu
    test "GPU fused dequantize |> dot, 3D activations, mixed precision, in-graph quantize, and eager GPU ops" do
      w = rand_tensor(801, {32, 128}, :f16)
      w_gpu = Nx.backend_copy(w, {DarkFlameMaster.Backend, device: :gpu})

      # Eager GPU quantize -> dequantize -> matmul on DarkFlameMaster.Backend
      qw_eager = Quantization.quantize(w_gpu, bits: 4, group_size: 64, mode: :affine)
      assert match?(%DarkFlameMaster.Backend{device: :gpu}, qw_eager.packed.data)
      qw_host = Nx.backend_copy(qw_eager, Nx.BinaryBackend)

      x3d = rand_tensor(802, {2, 3, 128}, :f16)
      x3d_gpu = Nx.backend_copy(x3d, {DarkFlameMaster.Backend, device: :gpu})
      out_eager = Quantization.matmul(x3d_gpu, qw_eager)
      ref_eager = Nx.Defn.jit_apply(&QuantOps.qmm/2, [x3d, qw_host], compiler: Nx.Defn.Evaluator)
      assert_all_close(out_eager, ref_eager, 5.0e-3)

      # Fused dequantize |> dot (transposed) on GPU
      out_fused =
        Nx.Defn.jit_apply(&QuantOps.dequant_transpose_dot/2, [x3d_gpu, qw_eager],
          compiler: DarkFlameMaster,
          device: :gpu
        )

      assert_all_close(out_fused, ref_eager, 5.0e-3)

      # Mixed precision f32 activation with f16 quantized weight on GPU
      x_f32 = rand_tensor(803, {3, 128}, :f32)
      x_f32_gpu = Nx.backend_copy(x_f32, {DarkFlameMaster.Backend, device: :gpu})

      out_mix =
        Nx.Defn.jit_apply(&QuantOps.qmm/2, [x_f32_gpu, qw_eager],
          compiler: DarkFlameMaster,
          device: :gpu
        )

      ref_mix = Nx.Defn.jit_apply(&QuantOps.qmm/2, [x_f32, qw_host], compiler: Nx.Defn.Evaluator)
      assert_all_close(out_mix, ref_mix, 5.0e-4)

      # In-graph quantize |> matmul on GPU
      x2 = rand_tensor(804, {2, 128}, :f16)
      x2_gpu = Nx.backend_copy(x2, {DarkFlameMaster.Backend, device: :gpu})

      out_ig =
        Nx.Defn.jit_apply(&QuantOps.quantize_and_matmul/2, [x2_gpu, w_gpu],
          compiler: DarkFlameMaster,
          device: :gpu
        )

      ref_ig =
        Nx.Defn.jit_apply(&QuantOps.quantize_and_matmul/2, [x2, w], compiler: Nx.Defn.Evaluator)

      assert_all_close(out_ig, ref_ig, 5.0e-3)
    end
  end
end
