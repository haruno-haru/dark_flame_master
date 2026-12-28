defmodule DarkFlameMaster.Mxfp4Test do
  use ExUnit.Case, async: false

  import Bitwise
  import Nx.Defn

  alias DarkFlameMaster.{Backend, Dynamic, GPU, Metal4Plan, Quantization, QuantizedWeight}
  alias DarkFlameMaster.Metal4Plan.ABI
  require ABI

  defmodule Mxfp4Ops do
    import Nx.Defn

    defn quant_mxfp4(w) do
      Quantization.quantize(w, mode: :mxfp4)
    end

    defn dequant_only(qw) do
      Quantization.dequantize(qw)
    end

    defn qmm(x, qw) do
      Quantization.matmul(x, qw)
    end

    defn qmm_residual(x, qw, res) do
      Quantization.matmul(x, qw) + res
    end

    defn dequant_then_dot(x, qw) do
      w = Quantization.dequantize(qw)
      Nx.dot(x, [Nx.rank(x) - 1], w, [1])
    end

    defn gather_qmm(x, qw, rhs_idx) do
      Quantization.gather_matmul(x, qw, rhs_idx)
    end

    defn gather_qmm_lhs(x, qw, rhs_idx, lhs_idx) do
      Quantization.gather_matmul(x, qw, rhs_idx, lhs_indices: lhs_idx)
    end
  end

  defp gpu_available? do
    match?({:ok, _}, GPU.context())
  end

  defp metal4_available? do
    _ = GPU.context()
    info = GPU.metal4_bridge_info()
    Map.get(info, :enabled, false) == true and Map.get(info, :context_ready, false) == true
  end

  defp to_device(t, :cpu), do: Nx.backend_transfer(t, {Backend, device: :cpu})
  defp to_device(t, :gpu), do: Nx.backend_transfer(t, {Backend, device: :gpu})

  defp transfer_qw(%QuantizedWeight{} = qw, dev) do
    %{qw | packed: to_device(qw.packed, dev), scales: to_device(qw.scales, dev)}
  end

  defp rand_tensor(seed, shape, type, scale \\ 0.5) do
    key = Nx.Random.key(seed)
    {t, _} = Nx.Random.normal(key, 0.0, scale, shape: shape, type: :f32)
    Nx.as_type(t, type)
  end

  # Build a {256, 32} MXFP4 weight containing all 4,096 (16 fp4_e2m1 x 256 UE8M0) pairs:
  # row sc (0..255) has UE8M0 scale = sc, and columns 0..15 / 16..31 carry nibbles 0..15 twice.
  defp build_all_4096_pairs_qw(dtype) do
    # Nibbles 0..7 in word0, 8..15 in word1, repeated in word2, word3 (32 elements = 1 group)
    w0 = 0x76543210
    w1 = 0xFEDCBA98

    row_bin =
      <<w0::unsigned-little-32, w1::unsigned-little-32, w0::unsigned-little-32,
        w1::unsigned-little-32>>

    packed_bin = :binary.copy(row_bin, 256)
    packed = Nx.from_binary(packed_bin, {:u, 32}) |> Nx.reshape({256, 4})
    scales = Nx.iota({256, 1}, type: {:u, 8})
    Quantization.new(packed, scales, nil, mode: :mxfp4, type: dtype)
  end

  # Exact IEEE-754 f32 reference bits for (nibble 0..15, ue8m0 sc 0..255).
  defp exact_mxfp4_f32_bits(nib, 255) when nib in 0..15, do: :nan

  defp exact_mxfp4_f32_bits(nib, sc) when nib in 0..15 and sc in 0..254 do
    sign = nib >>> 3 &&& 1
    mag = nib &&& 7

    if mag == 0 do
      sign <<< 31
    else
      # Value = (1 + m_bit/2) * 2^(e_fp4) * 2^(sc - 127)
      # mag 1: 0.5 = 1.0 * 2^-1
      # mag 2: 1.0 = 1.0 * 2^0
      # mag 3: 1.5 = 1.5 * 2^0
      # mag 4: 2.0 = 1.0 * 2^1
      # mag 5: 3.0 = 1.5 * 2^1
      # mag 6: 4.0 = 1.0 * 2^2
      # mag 7: 6.0 = 1.5 * 2^2
      {e_fp4, mant_bit} =
        case mag do
          1 -> {-1, 0}
          2 -> {0, 0}
          3 -> {0, 1}
          4 -> {1, 0}
          5 -> {1, 1}
          6 -> {2, 0}
          7 -> {2, 1}
        end

      exp_unbiased = e_fp4 + (sc - 127)
      biased = exp_unbiased + 127

      cond do
        biased >= 255 ->
          # Overflow to +-Inf
          sign <<< 31 ||| 0xFF <<< 23

        biased >= 1 ->
          # Normal IEEE-754 f32
          sign <<< 31 ||| biased <<< 23 ||| mant_bit <<< 22

        true ->
          # Subnormal IEEE-754 f32: value = (2 + mant_bit) * 2^(exp_unbiased - 1)
          # Unit of subnormal is 2^-149; shift = (exp_unbiased - 1) - (-149) = exp_unbiased + 148
          shift = exp_unbiased + 148
          mant_sub = if shift >= 0, do: (2 + mant_bit) <<< shift, else: 0
          sign <<< 31 ||| mant_sub
      end
    end
  end

  defp f32_bits_to_dtype_bits(:nan, :f32), do: :nan
  defp f32_bits_to_dtype_bits(bits, :f32), do: bits

  defp f32_bits_to_dtype_bits(:nan, dtype) when dtype in [:bf16, :f16], do: :nan

  defp f32_bits_to_dtype_bits(bits, dtype) when dtype in [:bf16, :f16] do
    t = Nx.from_binary(<<bits::unsigned-little-32>>, :f32) |> Nx.as_type(dtype)
    <<out_u16::unsigned-little-16>> = Nx.to_binary(t)
    out_u16
  end

  defp extract_raw_words(tensor, :f32) do
    bin = tensor |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_binary()
    for <<w::unsigned-little-32 <- bin>>, do: w
  end

  defp extract_raw_words(tensor, dtype) when dtype in [:bf16, :f16] do
    bin = tensor |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_binary()
    for <<w::unsigned-little-16 <- bin>>, do: w
  end

  defp is_nan_word?(w, :f32), do: (w &&& 0x7F800000) == 0x7F800000 and (w &&& 0x007FFFFF) != 0
  defp is_nan_word?(w, :bf16), do: (w &&& 0x7F80) == 0x7F80 and (w &&& 0x007F) != 0
  defp is_nan_word?(w, :f16), do: (w &&& 0x7C00) == 0x7C00 and (w &&& 0x03FF) != 0

  defp assert_all_4096_bit_exact(actual_tensor, dtype, opts \\ []) do
    allow_f32_ftz? = Keyword.get(opts, :allow_f32_ftz, false)
    words = extract_raw_words(actual_tensor, dtype)
    assert length(words) == 256 * 32

    mismatches =
      for sc <- 0..255,
          col <- 0..31,
          nib = rem(col, 16),
          idx = sc * 32 + col,
          got = Enum.at(words, idx),
          exp_f32 = exact_mxfp4_f32_bits(nib, sc),
          exp = f32_bits_to_dtype_bits(exp_f32, dtype),
          not match_word?(got, exp, dtype, exp_f32, allow_f32_ftz?) do
        {sc, nib, col, got, exp}
      end

    assert mismatches == [],
           "#{dtype} 4,096-pair mismatches (#{length(mismatches)}): #{inspect(Enum.take(mismatches, 8))}"
  end

  defp match_word?(got, :nan, dtype, _exp_f32, _allow_ftz), do: is_nan_word?(got, dtype)

  defp match_word?(got, exp, dtype, exp_f32, allow_f32_ftz?) do
    if got == exp do
      true
    else
      # On FTZ hardware (e.g., Apple10), FP32 subnormals < 2^-126 flush to signed zero.
      if allow_f32_ftz? and is_integer(exp_f32) and (exp_f32 &&& 0x7F800000) == 0 and
           (exp_f32 &&& 0x007FFFFF) != 0 do
        sign_zero =
          case dtype do
            :f32 -> exp_f32 &&& 0x80000000
            :bf16 -> exp_f32 >>> 16 &&& 0x8000
            :f16 -> exp_f32 >>> 16 &&& 0x8000
          end

        got == sign_zero
      else
        false
      end
    end
  end

  defp assert_all_close_rel(actual, expected, atol, rtol) do
    a = actual |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.as_type(:f32)
    e = expected |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.as_type(:f32)
    assert Nx.shape(a) == Nx.shape(e)

    a_list = Nx.to_flat_list(a)
    e_list = Nx.to_flat_list(e)

    for {{av, ev}, idx} <- Enum.zip(a_list, e_list) |> Enum.with_index() do
      cond do
        ev == :nan ->
          assert av == :nan, "idx #{idx}: expected NaN, got #{inspect(av)}"

        ev in [:infinity, :neg_infinity] ->
          assert av == ev, "idx #{idx}: expected #{ev}, got #{inspect(av)}"

        true ->
          assert is_number(av), "idx #{idx}: expected finite #{ev}, got #{inspect(av)}"
          diff = abs(av - ev)
          bound = max(atol, rtol * abs(ev))

          assert diff <= bound,
                 "idx #{idx}: got #{av}, expected #{ev} (diff=#{diff} > bound=#{bound})"
      end
    end
  end

  describe "Quantization API validation for :mxfp4" do
    test "new/4 infers :mxfp4 mode, group_size 32, and default :bf16 type" do
      packed = Nx.broadcast(Nx.tensor(0, type: {:u, 32}), {8, 8})
      scales = Nx.broadcast(Nx.tensor(127, type: {:u, 8}), {8, 2})

      qw = Quantization.new(packed, scales)
      assert qw.mode == :mxfp4
      assert qw.bits == 4
      assert qw.group_size == 32
      assert qw.type == {:bf, 16}
      assert qw.shape == {8, 64}
      assert qw.biases == nil

      qw_f16 = Quantization.new(packed, scales, nil, type: :f16)
      assert qw_f16.type == {:f, 16}

      qw_f32 = Quantization.new(packed, scales, nil, mode: :mxfp4, type: :f32)
      assert qw_f32.type == {:f, 32}
    end

    test "new/4 and quantize/2 reject invalid :mxfp4 configurations" do
      packed = Nx.broadcast(Nx.tensor(0, type: {:u, 32}), {4, 8})
      scales_u8 = Nx.broadcast(Nx.tensor(127, type: {:u, 8}), {4, 2})
      scales_f16 = Nx.broadcast(Nx.tensor(1.0, type: :f16), {4, 2})
      biases_u8 = Nx.broadcast(Nx.tensor(0, type: {:u, 8}), {4, 2})

      assert_raise ArgumentError, ~r/bits: 4/, fn ->
        Quantization.new(packed, scales_u8, nil, mode: :mxfp4, bits: 8)
      end

      assert_raise ArgumentError, ~r/group_size: 32/, fn ->
        Quantization.new(packed, scales_u8, nil, mode: :mxfp4, group_size: 64)
      end

      assert_raise ArgumentError, ~r/\{:u, 8\}/, fn ->
        Quantization.new(packed, scales_f16, nil, mode: :mxfp4)
      end

      assert_raise ArgumentError, ~r/must not provide biases/, fn ->
        Quantization.new(packed, scales_u8, biases_u8, mode: :mxfp4)
      end

      assert_raise ArgumentError, ~r/:type must be/, fn ->
        Quantization.new(packed, scales_u8, nil, mode: :mxfp4, type: {:s, 32})
      end

      w = rand_tensor(10, {4, 64}, :bf16)

      assert_raise ArgumentError, ~r/group_size: 32/, fn ->
        Quantization.quantize(w, mode: :mxfp4, group_size: 64)
      end

      assert_raise ArgumentError, ~r/bits: 4/, fn ->
        Quantization.quantize(w, mode: :mxfp4, bits: 8)
      end
    end

    test "quantize/2 tie-to-even rounding and special values (zero, -0.0, +Inf, NaN)" do
      # Group 0: exact midpoints at scale=1.0 (max_abs=6.0 -> sc=127)
      # Tie-to-even: 0.25->0.0, 0.75->1.0, 1.25->1.0, 1.75->2.0, 2.5->2.0, 3.5->4.0, 5.0->4.0
      g0 =
        [
          0.0,
          0.25,
          0.26,
          0.74,
          0.75,
          1.25,
          1.26,
          1.75,
          2.5,
          2.51,
          3.5,
          5.0,
          5.01,
          6.0,
          -0.25,
          -0.75,
          -1.25,
          -1.75,
          -2.5,
          -3.5,
          -5.0,
          -6.0,
          0.5,
          1.0,
          1.5,
          2.0,
          3.0,
          4.0,
          -0.5,
          -1.5,
          -3.0,
          -4.0
        ]

      expected_g0 =
        [
          0.0,
          0.0,
          0.5,
          0.5,
          1.0,
          1.0,
          1.5,
          2.0,
          2.0,
          3.0,
          4.0,
          4.0,
          6.0,
          6.0,
          0.0,
          -1.0,
          -1.0,
          -2.0,
          -2.0,
          -4.0,
          -4.0,
          -6.0,
          0.5,
          1.0,
          1.5,
          2.0,
          3.0,
          4.0,
          -0.5,
          -1.5,
          -3.0,
          -4.0
        ]

      # Group 1: all zeros -> sc=0, dequant all 0.0
      g1 = List.duplicate(0.0, 32)
      # Group 2: contains NaN -> sc=255, dequant all NaN
      g2 = [:nan | List.duplicate(1.0, 31)]
      # Group 3: contains +Inf -> sc=254
      g3 = [:infinity | List.duplicate(0.0, 31)]

      w = Nx.tensor([g0, g1, g2, g3], type: :f32)
      qw_ref = Quantization.quantize(w, mode: :mxfp4)
      assert qw_ref.mode == :mxfp4
      assert qw_ref.group_size == 32
      assert qw_ref.scales.type == {:u, 8}
      assert Nx.to_flat_list(qw_ref.scales) == [127, 0, 255, 254]

      deq_ref = Quantization.dequantize(qw_ref)
      got_g0 = deq_ref[0] |> Nx.to_flat_list()
      assert got_g0 == expected_g0
      assert deq_ref[1] |> Nx.to_flat_list() == List.duplicate(0.0, 32)
      assert Enum.all?(deq_ref[2] |> Nx.to_flat_list(), &(&1 == :nan))

      # CPU Mojo quantize must match Pure-Nx bit-for-bit
      qw_cpu = Dynamic.jit_apply(&Mxfp4Ops.quant_mxfp4/1, [to_device(w, :cpu)], device: :cpu)

      assert Nx.to_flat_list(Nx.backend_copy(qw_cpu.scales, Nx.BinaryBackend)) ==
               Nx.to_flat_list(qw_ref.scales)

      assert Nx.to_flat_list(Nx.backend_copy(qw_cpu.packed, Nx.BinaryBackend)) ==
               Nx.to_flat_list(qw_ref.packed)

      if gpu_available?() do
        qw_gpu = Dynamic.jit_apply(&Mxfp4Ops.quant_mxfp4/1, [to_device(w, :gpu)], device: :gpu)

        assert Nx.to_flat_list(Nx.backend_copy(qw_gpu.scales, Nx.BinaryBackend)) ==
                 Nx.to_flat_list(qw_ref.scales)

        assert Nx.to_flat_list(Nx.backend_copy(qw_gpu.packed, Nx.BinaryBackend)) ==
                 Nx.to_flat_list(qw_ref.packed)
      end
    end
  end

  describe "exhaustive 4,096-pair (16 fp4 x 256 UE8M0) bit-exactness" do
    for dtype <- [:f32, :bf16, :f16] do
      test "Pure-Nx and CPU Mojo dequantize are 4,096/4,096 bit-exact for #{dtype}" do
        dtype = unquote(dtype)
        qw = build_all_4096_pairs_qw(dtype)

        deq_nx = Quantization.dequantize(qw)
        assert_all_4096_bit_exact(deq_nx, dtype)

        qw_cpu = transfer_qw(qw, :cpu)
        deq_cpu = Dynamic.jit_apply(&Mxfp4Ops.dequant_only/1, [qw_cpu], device: :cpu)
        assert_all_4096_bit_exact(deq_cpu, dtype)
      end
    end

    for dtype <- [:f32, :bf16, :f16] do
      test "Metal 4 native quant_dequant_mxfp4 is bit-exact across all 4,096 pairs for #{dtype}" do
        dtype = unquote(dtype)

        if metal4_available?() do
          qw = build_all_4096_pairs_qw(dtype)
          qw_gpu = transfer_qw(qw, :gpu)

          # Verify Metal4Plan encodes quant_dequantize :mxfp4 to opcodes 233..235
          {graph, _} = Dynamic.build_graph(&Mxfp4Ops.dequant_only/1, [qw_gpu], device: :gpu)
          assert {:ok, plan} = Metal4Plan.compile(graph)
          assert {:ok, bin, _} = Metal4Plan.encode(plan, {})
          assert Enum.any?(plan_kernel_ids(bin), &(&1 in 233..235))

          before = GPU.metal4_bridge_info().exec_count
          deq_gpu = Dynamic.jit_apply(&Mxfp4Ops.dequant_only/1, [qw_gpu], device: :gpu)
          assert GPU.metal4_bridge_info().exec_count > before

          # Apple10 HW-flushes 8 FP32 subnormals (< 2^-126); Apple11 preserves all 4,096.
          allow_ftz? = not apple11_gpu?()
          assert_all_4096_bit_exact(deq_gpu, dtype, allow_f32_ftz: allow_ftz?)
        end
      end
    end
  end

  describe "MXFP4 matmul, residual, donation, and fusion on CPU and Metal 4" do
    test "Metal4Plan lowers MXFP4 matmul and dequantize+dot to :qmm_mxfp4" do
      for dtype <- [:bf16, :f16, :f32] do
        w = rand_tensor(100, {64, 128}, dtype)
        qw = Quantization.quantize(w, mode: :mxfp4)
        x = rand_tensor(101, {4, 128}, dtype)

        {g1, _} = Dynamic.build_graph(&Mxfp4Ops.qmm/2, [x, qw], device: :gpu)
        assert {:ok, plan1} = Metal4Plan.compile(g1)
        assert {:ok, bin1, _} = Metal4Plan.encode(plan1, {})
        assert Enum.any?(plan_kernel_ids(bin1), &(&1 in 221..232))

        {g2, _} = Dynamic.build_graph(&Mxfp4Ops.dequant_then_dot/2, [x, qw], device: :gpu)
        assert {:ok, plan2} = Metal4Plan.compile(g2)
        assert {:ok, bin2, _} = Metal4Plan.encode(plan2, {})
        assert Enum.any?(plan_kernel_ids(bin2), &(&1 in 221..232))
      end
    end

    test "Metal4Plan enforces Apple11 (M>=8) vs Apple10 (M>=128) cutoffs for hardware tensor_blockwise f16 MXFP4" do
      w = rand_tensor(110, {64, 128}, :f16)
      qw = Quantization.quantize(w, mode: :mxfp4)
      x_dyn = DarkFlameMaster.dyn({:m, 128}, :f16)

      {graph, _} = Dynamic.build_graph(&Mxfp4Ops.qmm/2, [x_dyn, qw], device: :gpu)

      {:ok, plan_a11} =
        Metal4Plan.compile(graph,
          staged_w4_ok: true,
          prefill_nax_ok: true,
          apple11: true,
          metal41_ok: true,
          persistent_tg_128: 96,
          gpu_core_count: 12
        )

      {:ok, plan_a10} =
        Metal4Plan.compile(graph,
          staged_w4_ok: true,
          prefill_nax_ok: true,
          apple11: false,
          metal41_ok: true,
          persistent_tg_128: 0,
          gpu_core_count: 40
        )

      {:ok, plan_m40} =
        Metal4Plan.compile(graph,
          staged_w4_ok: true,
          prefill_nax_ok: true,
          apple11: true,
          metal41_ok: false,
          persistent_tg_128: 0,
          gpu_core_count: 12
        )

      # Apple11: M<=4 -> GEMV, M=5..7 -> Safe Split-Scale NAX, M>=8 -> HW tensor_blockwise
      k_gemv = ABI.k_qmm_mxfp4_gemv_f16()
      k_nax = ABI.k_qmm_mxfp4_nax_f16()
      k_hw = ABI.k_qmm_mxfp4_hw_f16()

      for {m, expected_kid} <- [
            {1, k_gemv},
            {4, k_gemv},
            {5, k_nax},
            {7, k_nax},
            {8, k_hw},
            {64, k_hw},
            {128, k_hw}
          ] do
        {:ok, bin, _} = Metal4Plan.encode(plan_a11, {m})
        assert plan_kernel_ids(bin) == [expected_kid], "apple11 M=#{m}"
      end

      # Apple10: M<=4 -> GEMV, M=5..127 -> Safe Split-Scale NAX, M>=128 -> HW tensor_blockwise
      for {m, expected_kid} <- [
            {1, k_gemv},
            {4, k_gemv},
            {8, k_nax},
            {64, k_nax},
            {127, k_nax},
            {128, k_hw},
            {256, k_hw}
          ] do
        {:ok, bin, _} = Metal4Plan.encode(plan_a10, {m})
        assert plan_kernel_ids(bin) == [expected_kid], "apple10 M=#{m}"
      end

      # Metal 4.0 fallback (metal41_ok: false): never emits hw tensor_blockwise
      for {m, expected_kid} <- [{4, k_gemv}, {8, k_nax}, {128, k_nax}] do
        {:ok, bin, _} = Metal4Plan.encode(plan_m40, {m})
        assert plan_kernel_ids(bin) == [expected_kid], "metal40 M=#{m}"
      end

      # bfloat and f32 stay on Safe Split-Scale NAX even at M=256 on Apple11
      for {dtype, expected_nax} <- [{:bf16, 227}, {:f32, 231}] do
        wt = rand_tensor(111, {64, 128}, dtype)
        qwt = Quantization.quantize(wt, mode: :mxfp4)
        xt = rand_tensor(112, {256, 128}, dtype)
        {gt, _} = Dynamic.build_graph(&Mxfp4Ops.qmm/2, [xt, qwt], device: :gpu)

        {:ok, pt} =
          Metal4Plan.compile(gt,
            staged_w4_ok: true,
            prefill_nax_ok: true,
            apple11: true,
            metal41_ok: true,
            persistent_tg_128: 96,
            gpu_core_count: 12
          )

        {:ok, bt, _} = Metal4Plan.encode(pt, {})
        assert plan_kernel_ids(bt) == [expected_nax]
      end
    end

    test "Metal 4.1 tensor_blockwise f16 live GPU parity across M=8,16,64,128,256 with residual and donation" do
      if metal4_available?() and Map.get(GPU.metal4_bridge_info(), :metal41_ok, false) do
        {atol, rtol} = dtype_tols(:f16)

        for {m, n, k} <- [
              {8, 64, 64},
              {16, 70, 128},
              {64, 96, 128},
              {128, 80, 128},
              {256, 70, 256}
            ] do
          w = rand_tensor(500 + m, {n, k}, :f16)
          qw = Quantization.quantize(w, mode: :mxfp4)
          x = rand_tensor(501 + m, {m, k}, :f16)
          res = rand_tensor(502 + m, {m, n}, :f16)
          expected = Quantization.matmul(x, qw)
          expected_res = Nx.add(expected, res)

          x_g = to_device(x, :gpu)
          qw_g = transfer_qw(qw, :gpu)
          res_g = to_device(res, :gpu)

          if apple11_gpu?() or m >= 128 do
            {g, _} = Dynamic.build_graph(&Mxfp4Ops.qmm/2, [x_g, qw_g], device: :gpu)
            {:ok, plan} = Metal4Plan.compile(g)
            {:ok, bin, _} = Metal4Plan.encode(plan, {})
            assert plan_kernel_ids(bin) == [ABI.k_qmm_mxfp4_hw_f16()]
          end

          b0 = GPU.metal4_bridge_info().exec_count
          y_gpu = Dynamic.jit_apply(&Mxfp4Ops.qmm/2, [x_g, qw_g], device: :gpu)
          assert GPU.metal4_bridge_info().exec_count > b0
          assert_all_close_rel(y_gpu, expected, atol, rtol)

          y_res = Dynamic.jit_apply(&Mxfp4Ops.qmm_residual/3, [x_g, qw_g, res_g], device: :gpu)
          assert_all_close_rel(y_res, expected_res, atol, rtol)

          f_inpl =
            DarkFlameMaster.compile(
              &Mxfp4Ops.qmm_residual/3,
              [x_g, qw_g, Nx.donatable(res_g)],
              device: :gpu,
              metal4_native: true
            )

          res_don = to_device(res, :gpu)
          y_inpl = f_inpl.(x_g, qw_g, Nx.donatable(res_don))
          assert_all_close_rel(y_inpl, expected_res, atol, rtol)
        end
      end
    end

    for dtype <- [:bf16, :f16, :f32] do
      test "CPU and Metal 4 matmul parity across M=1,2,4,8,16,64,135 and K=32,64,128,256 (#{dtype})" do
        dtype = unquote(dtype)
        {atol, rtol} = dtype_tols(dtype)

        shapes = [
          {1, 19, 32},
          {2, 64, 64},
          {4, 70, 128},
          {8, 64, 64},
          {16, 70, 128},
          {64, 64, 256},
          {135, 70, 128}
        ]

        for {{m, n, k}, idx} <- Enum.with_index(shapes) do
          w = rand_tensor(200 + idx * 10, {n, k}, dtype)
          qw_ref = Quantization.quantize(w, mode: :mxfp4)
          x = rand_tensor(201 + idx * 10, {m, k}, dtype)
          expected = Quantization.matmul(x, qw_ref)

          # CPU
          y_cpu =
            Dynamic.jit_apply(&Mxfp4Ops.qmm/2, [to_device(x, :cpu), transfer_qw(qw_ref, :cpu)],
              device: :cpu
            )

          assert_all_close_rel(y_cpu, expected, atol, rtol)

          if metal4_available?() do
            b0 = GPU.metal4_bridge_info().exec_count

            y_gpu =
              Dynamic.jit_apply(&Mxfp4Ops.qmm/2, [to_device(x, :gpu), transfer_qw(qw_ref, :gpu)],
                device: :gpu
              )

            assert GPU.metal4_bridge_info().exec_count > b0
            assert_all_close_rel(y_gpu, expected, atol, rtol)
          end
        end
      end
    end

    test "residual add and in-place donated residual work for GEMV (M<=4) and NAX (M>4)" do
      for dtype <- [:bf16, :f16, :f32],
          {m, n, k} <- [{1, 64, 128}, {4, 70, 128}, {16, 70, 128}, {70, 80, 64}] do
        {atol, rtol} = dtype_tols(dtype)
        w = rand_tensor(300 + m, {n, k}, dtype)
        qw = Quantization.quantize(w, mode: :mxfp4)
        x = rand_tensor(301 + m, {m, k}, dtype)
        res = rand_tensor(302 + m, {m, n}, dtype)
        expected = Nx.add(Quantization.matmul(x, qw), res)

        y_cpu =
          Dynamic.jit_apply(
            &Mxfp4Ops.qmm_residual/3,
            [to_device(x, :cpu), transfer_qw(qw, :cpu), to_device(res, :cpu)],
            device: :cpu
          )

        assert_all_close_rel(y_cpu, expected, atol, rtol)

        if metal4_available?() do
          x_g = to_device(x, :gpu)
          qw_g = transfer_qw(qw, :gpu)
          res_g = to_device(res, :gpu)

          b0 = GPU.metal4_bridge_info().exec_count
          y_oop = Dynamic.jit_apply(&Mxfp4Ops.qmm_residual/3, [x_g, qw_g, res_g], device: :gpu)
          assert GPU.metal4_bridge_info().exec_count > b0
          assert_all_close_rel(y_oop, expected, atol, rtol)

          f_inpl =
            DarkFlameMaster.compile(
              &Mxfp4Ops.qmm_residual/3,
              [x_g, qw_g, Nx.donatable(res_g)],
              device: :gpu,
              metal4_native: true
            )

          res_don = to_device(res, :gpu)
          b1 = GPU.metal4_bridge_info().exec_count
          y_inpl = f_inpl.(x_g, qw_g, Nx.donatable(res_don))
          assert GPU.metal4_bridge_info().exec_count > b1
          assert_all_close_rel(y_inpl, expected, atol, rtol)
        end
      end
    end
  end

  describe "extreme UE8M0 scales in GEMV and NAX (including half FP32 K-tile fallback)" do
    test "extreme UE8M0 scales sc=0,1,103,104,140,141,240,241,254,255 match exact reference" do
      # 10 rows (one per extreme scale), K = 64 (2 groups of 32).
      # Use small nibbles (0..3 -> 0, 0.5, 1.0, 1.5 and negatives) so sc=254 stays finite in f32
      # when scaled by small x, while sc=255 produces NaN everywhere.
      extreme_scales = [0, 1, 103, 104, 140, 141, 240, 241, 254, 255]
      n = length(extreme_scales)
      k = 64

      # Pack nibbles: group 0 has {1,2,3,9,10,11,0,1} repeating; group 1 has {2,10,1,9,3,11,0,2}
      w_g0 = 0x10BA9321
      w_g1 = 0x20B391A2

      row_bin =
        <<w_g0::unsigned-little-32, w_g0::unsigned-little-32, w_g0::unsigned-little-32,
          w_g0::unsigned-little-32, w_g1::unsigned-little-32, w_g1::unsigned-little-32,
          w_g1::unsigned-little-32, w_g1::unsigned-little-32>>

      packed = Nx.from_binary(:binary.copy(row_bin, n), {:u, 32}) |> Nx.reshape({n, 8})

      # Put extreme_scales in group 0 and normal scale 127 in group 1 so NAX mixes extreme + normal K-tiles
      scales_list = Enum.flat_map(extreme_scales, fn sc -> [sc, 127] end)
      scales = Nx.tensor(scales_list, type: {:u, 8}) |> Nx.reshape({n, 2})

      for dtype <- [:bf16, :f16, :f32], m <- [1, 4, 16, 64] do
        qw = Quantization.new(packed, scales, nil, mode: :mxfp4, type: dtype)

        # Keep x tiny so sc=240, 241, 254 products remain well-defined; zero-out extreme cols only where overflow is expected
        # Specifically: x = 2^-10 (~9.76e-4) is exact in f16/bf16/f32.
        # For f16: output saturates to +-Inf at > 65504 (sc >= 141 with x=2^-10: 2^14 * 2^-10 = 16 -> FINITE!).
        # For sc=141: 2^(141-127)=2^14=16384; 16384 * 6 = 98304 > 65504 (overflows half weight staging!),
        # while x * w = 2^-10 * 16384 * w_fp4 = 16 * w_fp4 -> FINITE in f16!
        # This directly proves the half NAX FP32 K-tile fallback is active and lossless!
        x_vals =
          for r <- 0..(m - 1), c <- 0..(k - 1) do
            # Exact power-of-two multiples of 2^-10 to avoid input rounding ambiguity
            sign = if rem(r + c, 3) == 0, do: -1.0, else: 1.0
            sign * :math.pow(2.0, -10) * (1 + rem(r + c, 2))
          end

        x = Nx.tensor(x_vals, type: :f32) |> Nx.reshape({m, k}) |> Nx.as_type(dtype)

        # Compute exact FP32 reference dot product
        w_f32 = Quantization.dequantize(%{qw | type: {:f, 32}})
        ref = Nx.dot(Nx.as_type(x, :f32), [1], w_f32, [1]) |> Nx.as_type(dtype)

        {atol, rtol} = dtype_tols(dtype)

        y_cpu =
          Dynamic.jit_apply(&Mxfp4Ops.qmm/2, [to_device(x, :cpu), transfer_qw(qw, :cpu)],
            device: :cpu
          )

        assert_all_close_rel(y_cpu, ref, atol, rtol)

        if metal4_available?() do
          y_gpu =
            Dynamic.jit_apply(&Mxfp4Ops.qmm/2, [to_device(x, :gpu), transfer_qw(qw, :gpu)],
              device: :gpu
            )

          info = GPU.metal4_bridge_info()
          hw_cut = if apple11_gpu?(), do: 8, else: 128
          uses_hw_tb? = dtype == :f16 and Map.get(info, :metal41_ok, false) and m >= hw_cut

          if uses_hw_tb? do
            # Hardware tensor_blockwise is exact across all 255 finite UE8M0 scales (0..254).
            # For sc=255 (OCP NaN), macOS 27.3.1 metal_fp8_ue8m0_format lowers 0xFF as +Inf
            # (producing +-Inf for nonzero x*w and NaN for 0*Inf).
            assert_all_close_rel(
              Nx.slice(y_gpu, [0, 0], [m, n - 1]),
              Nx.slice(ref, [0, 0], [m, n - 1]),
              atol,
              rtol
            )
          else
            assert_all_close_rel(y_gpu, ref, atol, rtol)
          end

          # Specifically verify sc=141 (row 5) produced a finite non-zero answer in f16 NAX / hw_tb (M=16,64)
          if dtype == :f16 do
            row5 =
              y_gpu
              |> Nx.backend_copy(Nx.BinaryBackend)
              |> Nx.as_type(:f32)
              |> Nx.slice([0, 5], [m, 1])
              |> Nx.to_flat_list()

            assert Enum.all?(row5, &is_number/1)
            assert Enum.any?(row5, &(abs(&1) > 1.0))
          end

          # Verify sc=255 (row 9) behavior
          row9 =
            y_gpu
            |> Nx.backend_copy(Nx.BinaryBackend)
            |> Nx.as_type(:f32)
            |> Nx.slice([0, 9], [m, 1])
            |> Nx.to_flat_list()

          if uses_hw_tb? do
            assert Enum.all?(row9, &(&1 in [:nan, :infinity, :neg_infinity]))
          else
            assert Enum.all?(row9, &(&1 == :nan))
          end
        end
      end
    end
  end

  describe "MXFP4 gather_matmul on Pure-Nx, CPU, and GPU" do
    test "broadcast_t, per_pair, lhs_indexed, and OOB sentinel parity" do
      e = 4
      n = 32
      k = 64
      w = rand_tensor(400, {e, n, k}, :bf16)
      qw = Quantization.quantize(w, mode: :mxfp4)

      # broadcast_t: x {2, 64}, rhs_idx {2, 3} with OOB -1 and 99
      x_b = rand_tensor(401, {2, k}, :bf16)
      rhs_b = Nx.tensor([[0, 2, -1], [3, 99, 1]], type: :s32)
      ref_b = Quantization.gather_matmul(x_b, qw, rhs_b)

      cpu_b =
        Dynamic.jit_apply(
          &Mxfp4Ops.gather_qmm/3,
          [to_device(x_b, :cpu), transfer_qw(qw, :cpu), to_device(rhs_b, :cpu)],
          device: :cpu
        )

      assert_all_close_rel(cpu_b, ref_b, 2.0e-2, 2.0e-2)

      # lhs_indexed: x {3, 64}, rhs_idx {4}, lhs_idx {4} with OOB
      x_l = rand_tensor(402, {3, k}, :bf16)
      rhs_l = Nx.tensor([1, 0, -1, 2], type: :s32)
      lhs_l = Nx.tensor([2, -1, 0, 1], type: :s32)
      ref_l = Quantization.gather_matmul(x_l, qw, rhs_l, lhs_indices: lhs_l)

      cpu_l =
        Dynamic.jit_apply(
          &Mxfp4Ops.gather_qmm_lhs/4,
          [
            to_device(x_l, :cpu),
            transfer_qw(qw, :cpu),
            to_device(rhs_l, :cpu),
            to_device(lhs_l, :cpu)
          ],
          device: :cpu
        )

      assert_all_close_rel(cpu_l, ref_l, 2.0e-2, 2.0e-2)

      if gpu_available?() do
        gpu_b =
          Dynamic.jit_apply(
            &Mxfp4Ops.gather_qmm/3,
            [to_device(x_b, :gpu), transfer_qw(qw, :gpu), to_device(rhs_b, :gpu)],
            device: :gpu
          )

        assert_all_close_rel(gpu_b, ref_b, 2.0e-2, 2.0e-2)

        gpu_l =
          Dynamic.jit_apply(
            &Mxfp4Ops.gather_qmm_lhs/4,
            [
              to_device(x_l, :gpu),
              transfer_qw(qw, :gpu),
              to_device(rhs_l, :gpu),
              to_device(lhs_l, :gpu)
            ],
            device: :gpu
          )

        assert_all_close_rel(gpu_l, ref_l, 2.0e-2, 2.0e-2)
      end
    end
  end

  defp plan_kernel_ids(
         <<_magic::unsigned-little-32, _abi::unsigned-little-32, ncmd::unsigned-little-32,
           _flags::unsigned-little-32, _scr::unsigned-little-64, rest::binary>>
       ) do
    for idx <- 0..(ncmd - 1)//1 do
      <<kid::unsigned-little-16, _::binary>> = binary_part(rest, idx * 504, 504)
      kid
    end
  end

  defp dtype_tols(:f32), do: {1.0e-4, 1.0e-4}
  defp dtype_tols(:f16), do: {5.0e-3, 3.0e-3}
  defp dtype_tols(:bf16), do: {2.0e-2, 2.0e-2}

  defp apple11_gpu? do
    case GPU.metal4_bridge_info() do
      %{device_name: name} when is_binary(name) ->
        String.contains?(name, "M6") or String.contains?(name, "Apple11")

      %{gpu_name: name} when is_binary(name) ->
        String.contains?(name, "M6") or String.contains?(name, "Apple11")

      _ ->
        false
    end
  end
end
