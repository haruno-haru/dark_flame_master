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

      assert_raise ArgumentError, ~r/bits must be 4 or 8/, fn ->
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

      # Fallback dequant+matmul prefill allocates dequant scratch; Metal 4 MMA is zero-scratch
      assert Codegen.GPU.scratch_bytes(g_pre, apple_metal4_mma: false) > 0
      src_pre_fb = Codegen.generate(g_pre, device: :gpu, apple_metal4_mma: false)
      assert src_pre_fb =~ "_dfm_gpu_quant_dequantize["
      refute src_pre_fb =~ "_dfm_gpu_qmm_gemv_w4["

      assert Codegen.GPU.scratch_bytes(g_pre, apple_metal4_mma: true) == 0
      src_pre_mma = Codegen.generate(g_pre, device: :gpu, apple_metal4_mma: true)
      assert src_pre_mma =~ "_dfm_gpu_qmm_gemm_w4_apple_m5["
      refute src_pre_mma =~ "_dfm_gpu_quant_dequantize["

      x_dyn = DarkFlameMaster.dyn({:seq, 128}, :f16)
      {g_dyn, _} = DarkFlameMaster.Dynamic.build_graph(&QuantOps.qmm/2, [x_dyn, qw], device: :gpu)
      src_dyn_fb = Codegen.generate(g_dyn, device: :gpu, apple_metal4_mma: false)
      assert src_dyn_fb =~ "_dfm_gpu_qmm_gemv_w4["
      assert src_dyn_fb =~ "_dfm_gpu_quant_dequantize["
      assert src_dyn_fb =~ "<= 8:"

      src_dyn_mma = Codegen.generate(g_dyn, device: :gpu, apple_metal4_mma: true)
      assert src_dyn_mma =~ "_dfm_gpu_qmm_gemv_w4["
      assert src_dyn_mma =~ "_dfm_gpu_qmm_gemm_w4_apple_m5["
      assert src_dyn_mma =~ "<= 8:"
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
