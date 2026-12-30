defmodule DarkFlameMaster.Mlx3Bit6BitQuantTest do
  use ExUnit.Case, async: false

  alias DarkFlameMaster.{Backend, Dynamic, GPU, Metal4Plan, NN, Quantization, QuantizedWeight}
  require DarkFlameMaster.Metal4Plan.ABI, as: ABI

  defp metal4_enabled? do
    _ = GPU.context()
    info = GPU.metal4_bridge_info()

    if System.get_env("DFM_REQUIRE_METAL4") == "1" do
      assert info.compiled == true and info.available == true and info.enabled == true
      assert info.context_ready == true
      true
    else
      Metal4Plan.bridge_enabled?() and Map.get(info, :context_ready, false) == true
    end
  end

  defp to_gpu(t), do: Nx.backend_transfer(t, {Backend, device: :gpu})

  defp to_gpu_qw(%QuantizedWeight{} = qw) do
    %QuantizedWeight{
      qw
      | packed: to_gpu(qw.packed),
        scales: to_gpu(qw.scales),
        biases: if(qw.biases, do: to_gpu(qw.biases), else: nil)
    }
  end

  defp to_host_f32(t) do
    t
    |> Nx.backend_copy(Nx.BinaryBackend)
    |> Nx.as_type(:f32)
    |> Nx.to_flat_list()
  end

  defp aperiodic_tensor(shape, type, seed, scale) do
    n = Tuple.product(shape)

    vals =
      for i <- 0..(n - 1) do
        v = :erlang.phash2({seed, i}, 2003) - 1001
        v / 1001.0 * scale
      end

    Nx.tensor(vals, type: :f32, backend: Nx.BinaryBackend)
    |> Nx.reshape(shape)
    |> Nx.as_type(type)
  end

  defp make_qw(shape, type, bits, group_size, mode, seed, scale) do
    w = aperiodic_tensor(shape, type, seed, scale)
    Quantization.quantize(w, bits: bits, group_size: group_size, mode: mode)
  end

  defp tol_pair({:f, 32}), do: {2.0e-4, 2.0e-4}
  defp tol_pair({:f, 16}), do: {8.0e-3, 8.0e-3}
  defp tol_pair({:bf, 16}), do: {2.5e-2, 2.5e-2}

  defp assert_allclose(actual, expected, type, tol_override \\ nil) do
    al = to_host_f32(actual)
    bl = to_host_f32(expected)
    assert length(al) == length(bl)
    {atol, rtol} = tol_override || tol_pair(type)

    Enum.zip(al, bl)
    |> Enum.each(fn {x, y} ->
      diff = abs(x - y)
      limit = atol + rtol * abs(y)

      assert diff <= limit,
             "mismatch #{x} vs #{y} (diff=#{diff}, limit=#{limit}, type=#{inspect(type)})"
    end)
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

  defp compile_plan_kids(fun, tmpls) do
    {graph, _schema} = Dynamic.build_graph(fun, tmpls, device: :gpu)
    {:ok, plan} = Metal4Plan.compile(graph)
    {:ok, bin, _scr} = Metal4Plan.encode(plan, {})
    plan_kernel_ids(bin)
  end

  defp compile_m4(fun, opts \\ []) do
    Nx.Defn.jit(
      fun,
      Keyword.merge([compiler: DarkFlameMaster, device: :gpu, metal4_native: true], opts)
    )
  end

  defp route_top_k(x, rw, k_top) do
    logits = Nx.dot(Nx.as_type(x, :f32), [1], Nx.as_type(rw, :f32), [1])
    {vals, idx} = Nx.top_k(logits, k: k_top)
    vm = Nx.reduce_max(vals, axes: [-1], keep_axes: true)
    ve = Nx.exp(Nx.subtract(vals, vm))
    {Nx.divide(ve, Nx.sum(ve, axes: [-1], keep_axes: true)), idx}
  end

  defp assert_metal4_exec(fun) do
    before = GPU.metal4_bridge_info()
    res = fun.()
    after_stats = GPU.metal4_bridge_info()

    assert after_stats.exec_count > before.exec_count,
           "expected Metal 4 plan execution, stats before=#{inspect(before)} after=#{inspect(after_stats)}"

    assert after_stats.fallback_count == before.fallback_count,
           "unexpected fallback during Metal 4 plan execution: before=#{inspect(before)} after=#{inspect(after_stats)}"

    res
  end

  describe "MLX 24-bit LE bit-packing contract (3-bit and 6-bit)" do
    test "3-bit exact byte and u32 layout matches MLX quantized.h" do
      # 32 weights = four 8-weight blocks (3 bytes each) = 12 bytes = 3 u32 words.
      qs =
        [
          # block 0: [0,1,2,3,4,5,6,7] -> v24 = 0 + (1<<3) + (2<<6) + (3<<9) + (4<<12) + (5<<15) + (6<<18) + (7<<21)
          0,
          1,
          2,
          3,
          4,
          5,
          6,
          7,
          # block 1: [7,6,5,4,3,2,1,0]
          7,
          6,
          5,
          4,
          3,
          2,
          1,
          0,
          # block 2: [5,2,7,0,3,6,1,4]
          5,
          2,
          7,
          0,
          3,
          6,
          1,
          4,
          # block 3: [1,1,1,1,2,2,2,2]
          1,
          1,
          1,
          1,
          2,
          2,
          2,
          2
        ]

      bytes =
        qs
        |> Enum.chunk_every(8)
        |> Enum.flat_map(fn chunk ->
          v24 =
            chunk
            |> Enum.with_index()
            |> Enum.reduce(0, fn {q, i}, acc -> Bitwise.bor(acc, Bitwise.bsl(q, 3 * i)) end)

          [
            Bitwise.band(v24, 0xFF),
            Bitwise.band(Bitwise.bsr(v24, 8), 0xFF),
            Bitwise.band(Bitwise.bsr(v24, 16), 0xFF)
          ]
        end)

      expected_u32 =
        bytes
        |> Enum.chunk_every(4)
        |> Enum.map(fn [b0, b1, b2, b3] ->
          b0 + Bitwise.bsl(b1, 8) + Bitwise.bsl(b2, 16) + Bitwise.bsl(b3, 24)
        end)

      # Exact integer values -> scale = 1.0, bias = 0.0 -> q == qs exactly
      w = Nx.tensor([qs], type: :f32, backend: Nx.BinaryBackend)
      qw = Quantization.quantize(w, bits: 3, group_size: 32, mode: :affine)
      assert Nx.shape(qw.packed) == {1, 3}
      assert Nx.to_flat_list(qw.packed) == expected_u32
      assert_allclose(Quantization.dequantize(qw), w, {:f, 32}, {1.0e-5, 1.0e-5})

      # Symmetric mode: w = (q - 4) * 1.0 -> q in 0..7 recovers (q - 4)
      w_sym = Nx.subtract(w, 4.0)
      qw_sym = Quantization.quantize(w_sym, bits: 3, group_size: 32, mode: :symmetric)
      assert Nx.shape(qw_sym.packed) == {1, 3}
      # For symmetric 3-bit, max_abs = 4, qmax = 3, scale = 4/3 -> max rounding error <= 2/3
      assert_allclose(Quantization.dequantize(qw_sym), w_sym, {:f, 32}, {0.67, 0.0})

      # Hand-constructed symmetric QuantizedWeight directly tests zero-point = 4
      direct_sym =
        Quantization.new(
          Nx.tensor([expected_u32], type: :u32, backend: Nx.BinaryBackend),
          Nx.tensor([[1.0]], type: :f32, backend: Nx.BinaryBackend),
          nil,
          bits: 3,
          group_size: 32,
          mode: :symmetric
        )

      assert_allclose(Quantization.dequantize(direct_sym), w_sym, {:f, 32}, {1.0e-5, 1.0e-5})
    end

    test "6-bit exact byte and u32 layout matches MLX quantized.h" do
      # 32 weights = eight 4-weight blocks (3 bytes each) = 24 bytes = 6 u32 words.
      qs = for i <- 0..31, do: rem(i * 7 + 3, 64)

      bytes =
        qs
        |> Enum.chunk_every(4)
        |> Enum.flat_map(fn chunk ->
          v24 =
            chunk
            |> Enum.with_index()
            |> Enum.reduce(0, fn {q, i}, acc -> Bitwise.bor(acc, Bitwise.bsl(q, 6 * i)) end)

          [
            Bitwise.band(v24, 0xFF),
            Bitwise.band(Bitwise.bsr(v24, 8), 0xFF),
            Bitwise.band(Bitwise.bsr(v24, 16), 0xFF)
          ]
        end)

      expected_u32 =
        bytes
        |> Enum.chunk_every(4)
        |> Enum.map(fn [b0, b1, b2, b3] ->
          b0 + Bitwise.bsl(b1, 8) + Bitwise.bsl(b2, 16) + Bitwise.bsl(b3, 24)
        end)

      # Ensure min=0 and max=63 are present so scale = 1.0, bias = 0.0
      qs_full = List.replace_at(List.replace_at(qs, 0, 0), 1, 63)

      bytes_full =
        qs_full
        |> Enum.chunk_every(4)
        |> Enum.flat_map(fn chunk ->
          v24 =
            chunk
            |> Enum.with_index()
            |> Enum.reduce(0, fn {q, i}, acc -> Bitwise.bor(acc, Bitwise.bsl(q, 6 * i)) end)

          [
            Bitwise.band(v24, 0xFF),
            Bitwise.band(Bitwise.bsr(v24, 8), 0xFF),
            Bitwise.band(Bitwise.bsr(v24, 16), 0xFF)
          ]
        end)

      expected_full_u32 =
        bytes_full
        |> Enum.chunk_every(4)
        |> Enum.map(fn [b0, b1, b2, b3] ->
          b0 + Bitwise.bsl(b1, 8) + Bitwise.bsl(b2, 16) + Bitwise.bsl(b3, 24)
        end)

      w = Nx.tensor([qs_full], type: :f32, backend: Nx.BinaryBackend)
      qw = Quantization.quantize(w, bits: 6, group_size: 32, mode: :affine)
      assert Nx.shape(qw.packed) == {1, 6}
      assert Nx.to_flat_list(qw.packed) == expected_full_u32
      assert_allclose(Quantization.dequantize(qw), w, {:f, 32}, {1.0e-4, 1.0e-4})

      # Hand-constructed symmetric 6-bit directly tests zero-point = 32
      direct_sym =
        Quantization.new(
          Nx.tensor([expected_u32], type: :u32, backend: Nx.BinaryBackend),
          Nx.tensor([[1.0]], type: :f32, backend: Nx.BinaryBackend),
          nil,
          bits: 6,
          group_size: 32,
          mode: :symmetric
        )

      w_sym = Nx.subtract(Nx.tensor([qs], type: :f32, backend: Nx.BinaryBackend), 32.0)
      assert_allclose(Quantization.dequantize(direct_sym), w_sym, {:f, 32}, {1.0e-5, 1.0e-5})
    end

    test "validates K alignment and packed_words for 3-bit and 6-bit" do
      for bits <- [3, 6] do
        bad_packed = Nx.broadcast(Nx.u32(0), {4, 5})
        scales = Nx.broadcast(Nx.tensor(1.0, type: :bf16), {4, 1})
        biases = Nx.broadcast(Nx.tensor(0.0, type: :bf16), {4, 1})

        assert_raise ArgumentError, fn ->
          Quantization.new(bad_packed, scales, biases, bits: bits, group_size: 32, mode: :affine)
        end
      end
    end
  end

  describe "Metal 4 dequantize, dense GEMV, and dense NAX parity (3-bit and 6-bit)" do
    @tag :gpu
    test "dequantize matches CPU reference across bits, group sizes, modes, and dtypes" do
      if metal4_enabled?() do
        for {bits, gs, mode, dtype} <- [
              {3, 32, :affine, {:bf, 16}},
              {3, 64, :symmetric, {:f, 16}},
              {3, 128, :affine, {:bf, 16}},
              {3, 128, :symmetric, {:f, 32}},
              {6, 32, :symmetric, {:bf, 16}},
              {6, 64, :affine, {:bf, 16}},
              {6, 128, :affine, {:f, 16}},
              {6, 128, :symmetric, {:f, 32}}
            ] do
          qw = make_qw({37, 256}, dtype, bits, gs, mode, bits * 100 + gs, 0.4)
          ref = Quantization.dequantize(qw)

          fun = compile_m4(fn w -> Quantization.dequantize(w) end)
          out = assert_metal4_exec(fn -> fun.(to_gpu_qw(qw)) end)
          assert_allclose(out, ref, dtype)
        end
      end
    end

    @tag :gpu
    test "dense GEMV (M=1,2) and NAX (M=4,16,64) match CPU reference with residual add" do
      if metal4_enabled?() do
        cases = [
          # {bits, gs, mode, dtype, m, n, k, with_res}
          {3, 32, :affine, {:bf, 16}, 1, 67, 128, false},
          {3, 64, :symmetric, {:f, 16}, 2, 131, 256, true},
          {3, 128, :affine, {:bf, 16}, 1, 256, 512, true},
          {3, 128, :affine, {:bf, 16}, 4, 131, 256, false},
          {3, 64, :symmetric, {:f, 16}, 16, 192, 256, true},
          {3, 128, :affine, {:bf, 16}, 64, 128, 256, false},
          {3, 64, :affine, {:f, 32}, 2, 64, 128, true},
          {3, 128, :symmetric, {:f, 32}, 16, 70, 256, false},
          {6, 32, :symmetric, {:bf, 16}, 1, 73, 128, false},
          {6, 64, :affine, {:bf, 16}, 2, 256, 512, true},
          {6, 128, :affine, {:f, 16}, 1, 131, 256, false},
          {6, 64, :affine, {:bf, 16}, 4, 128, 256, true},
          {6, 128, :symmetric, {:f, 16}, 16, 195, 256, false},
          {6, 64, :affine, {:bf, 16}, 64, 128, 256, false},
          {6, 64, :affine, {:f, 32}, 2, 64, 128, false},
          {6, 128, :symmetric, {:f, 32}, 16, 67, 256, true}
        ]

        for {bits, gs, mode, dtype, m, n, k, with_res} <- cases do
          x = aperiodic_tensor({m, k}, dtype, m * 31 + bits * 7 + gs, 0.35)
          qw = make_qw({n, k}, dtype, bits, gs, mode, n * 17 + k + bits, 0.3)

          if with_res do
            res = aperiodic_tensor({m, n}, dtype, m * 11 + n, 0.25)
            ref = Nx.add(Quantization.matmul(x, qw), res)
            fun = compile_m4(fn a, b, r -> Nx.add(Quantization.matmul(a, b), r) end)
            out = assert_metal4_exec(fn -> fun.(to_gpu(x), to_gpu_qw(qw), to_gpu(res)) end)
            assert_allclose(out, ref, dtype)
          else
            ref = Quantization.matmul(x, qw)
            fun = compile_m4(fn a, b -> Quantization.matmul(a, b) end)
            out = assert_metal4_exec(fn -> fun.(to_gpu(x), to_gpu_qw(qw)) end)
            assert_allclose(out, ref, dtype)
          end
        end

        # Verify exact GEMV vs NAX opcodes fire for 3-bit and 6-bit
        qw3 = make_qw({128, 256}, {:bf, 16}, 3, 128, :affine, 901, 0.25)
        qw6 = make_qw({128, 256}, {:bf, 16}, 6, 64, :affine, 902, 0.25)
        qmm_fn = fn a, b -> Quantization.matmul(a, b) end

        assert ABI.k_qmm_w3_gemv_bf16() in compile_plan_kids(qmm_fn, [
                 Nx.template({1, 256}, :bf16),
                 Nx.to_template(qw3)
               ])

        assert ABI.k_qmm_w3_nax_bf16() in compile_plan_kids(qmm_fn, [
                 Nx.template({16, 256}, :bf16),
                 Nx.to_template(qw3)
               ])

        assert ABI.k_qmm_w6_gemv_bf16() in compile_plan_kids(qmm_fn, [
                 Nx.template({1, 256}, :bf16),
                 Nx.to_template(qw6)
               ])

        assert ABI.k_qmm_w6_nax_bf16() in compile_plan_kids(qmm_fn, [
                 Nx.template({16, 256}, :bf16),
                 Nx.to_template(qw6)
               ])
      end
    end
  end

  describe "Metal 4 MoE gather_matmul and fused glu/combine/combine_shared (3-bit and 6-bit)" do
    @tag :gpu
    test "unfused gather_matmul matches CPU reference for 3-bit and 6-bit across decode and prefill + OOB" do
      if metal4_enabled?() do
        cases = [
          # {bits, gs, mode, dtype, m, k_top, e, n, k, oob?, expected_kid}
          {3, 32, :affine, {:bf, 16}, 1, 4, 8, 67, 128, false, ABI.k_gather_qmm_w3_dec_bf16()},
          {3, 64, :symmetric, {:f, 16}, 2, 4, 8, 37, 256, true, ABI.k_gather_qmm_w3_dec_f16()},
          {3, 128, :affine, {:bf, 16}, 1, 8, 16, 128, 512, false, ABI.k_gather_qmm_w3_dec_bf16()},
          # Prefill BM=16 (pairs=320 > 256, pairs < 12*32=384)
          {3, 128, :affine, {:bf, 16}, 40, 8, 32, 128, 256, true,
           ABI.k_gather_qmm_w3_expert_bf16()},
          # Prefill BM=32 (pairs=512 >= 12*16=192)
          {3, 64, :symmetric, {:f, 16}, 64, 8, 16, 70, 256, false,
           ABI.k_gather_qmm_w3_expert_f16()},
          {6, 64, :affine, {:bf, 16}, 1, 4, 8, 64, 256, false, ABI.k_gather_qmm_w6_dec_bf16()},
          {6, 128, :symmetric, {:f, 16}, 2, 4, 8, 37, 256, true, ABI.k_gather_qmm_w6_dec_f16()},
          # Prefill BM=16 & BM=32 for 6-bit
          {6, 64, :affine, {:bf, 16}, 40, 8, 32, 64, 256, true,
           ABI.k_gather_qmm_w6_expert_bf16()},
          {6, 128, :symmetric, {:f, 16}, 64, 8, 16, 67, 256, false,
           ABI.k_gather_qmm_w6_expert_f16()}
        ]

        for {bits, gs, mode, dtype, m, k_top, e, n, k, oob?, expected_kid} <- cases do
          x = aperiodic_tensor({m, k}, dtype, m * 19 + n + bits, 0.35)
          qw = make_qw({e, n, k}, dtype, bits, gs, mode, e * 31 + k + gs, 0.25)

          idx_vals =
            for i <- 0..(m * k_top - 1) do
              cond do
                oob? and rem(i, 7) == 0 -> -1
                oob? and rem(i, 7) == 3 -> e
                true -> rem(i * 5 + 3, e)
              end
            end

          ri =
            Nx.tensor(idx_vals, type: :s32, backend: Nx.BinaryBackend) |> Nx.reshape({m, k_top})

          ref =
            if oob? do
              # Clamp OOB entries to 0 and zero them out in reference
              valid = Nx.logical_and(Nx.greater_equal(ri, 0), Nx.less(ri, e))
              safe_ri = Nx.select(valid, ri, 0)
              raw = Quantization.gather_matmul(x, qw, safe_ri)
              Nx.select(Nx.new_axis(valid, -1), raw, Nx.tensor(0.0, type: dtype))
            else
              Quantization.gather_matmul(x, qw, ri)
            end

          fn_gm = fn a, w, r -> Quantization.gather_matmul(a, w, r) end

          kids =
            compile_plan_kids(fn_gm, [
              Nx.template({m, k}, dtype),
              Nx.to_template(qw),
              Nx.template({m, k_top}, :s32)
            ])

          assert expected_kid in kids, "expected #{expected_kid} in #{inspect(kids)}"

          fun = compile_m4(fn_gm)
          out = assert_metal4_exec(fn -> fun.(to_gpu(x), to_gpu_qw(qw), to_gpu(ri)) end)
          assert_allclose(out, ref, dtype)
        end
      end
    end

    @tag :gpu
    test "fused 3-bit MoE glu, combine, and mixed-bit combine_shared fire native opcodes and match CPU" do
      if metal4_enabled?() do
        {e, h, inter, k_top} = {16, 256, 128, 4}

        for {dtype, gs, sh_bits, sh_gs, mode} <- [
              {{:bf, 16}, 128, 6, 64, :affine},
              {{:f, 16}, 64, 4, 64, :symmetric},
              {{:bf, 16}, 32, 3, 128, :affine}
            ] do
          x = aperiodic_tensor({1, h}, dtype, 101 + gs, 0.35)
          rw = aperiodic_tensor({e, h}, dtype, 102 + gs, 0.25)
          g_qw = make_qw({e, inter, h}, dtype, 3, gs, mode, 201 + gs, 0.25)
          u_qw = make_qw({e, inter, h}, dtype, 3, gs, mode, 202 + gs, 0.25)
          d_qw = make_qw({e, h, inter}, dtype, 3, gs, mode, 203 + gs, 0.25)
          sgu_qw = make_qw({2 * inter, h}, dtype, sh_bits, sh_gs, mode, 204 + sh_bits, 0.25)
          sdw_qw = make_qw({h, inter}, dtype, sh_bits, sh_gs, mode, 205 + sh_bits, 0.25)
          sgw_qw = make_qw({1, h}, dtype, sh_bits, sh_gs, mode, 206 + sh_bits, 0.25)

          moe_fn = fn x_in, r_in, gq, uq, dq, sgu, sdw, sgw ->
            {wts, idx} = route_top_k(x_in, r_in, k_top)

            gu = Quantization.matmul(x_in, sgu)
            sg = Nx.slice_along_axis(gu, 0, inter, axis: -1)
            su = Nx.slice_along_axis(gu, inter, inter, axis: -1)
            sh_mid = Nx.multiply(Nx.multiply(sg, Nx.sigmoid(sg)), su)
            sh_out = Quantization.matmul(sh_mid, sdw)
            sh_gate = Nx.sigmoid(Quantization.matmul(x_in, sgw))
            sh_gated = Nx.multiply(sh_gate, sh_out)

            g = Quantization.gather_matmul(x_in, gq, idx)
            u = Quantization.gather_matmul(x_in, uq, idx)
            mid = Nx.multiply(Nx.multiply(g, Nx.sigmoid(g)), u)
            down = Quantization.gather_matmul(mid, dq, idx)

            comb =
              Nx.sum(Nx.multiply(Nx.as_type(down, :f32), Nx.new_axis(wts, -1)), axes: [1])
              |> Nx.as_type(dtype)

            Nx.add(comb, sh_gated)
          end

          tmpls = [
            Nx.template({1, h}, dtype),
            Nx.template({e, h}, dtype),
            Nx.to_template(g_qw),
            Nx.to_template(u_qw),
            Nx.to_template(d_qw),
            Nx.to_template(sgu_qw),
            Nx.to_template(sdw_qw),
            Nx.to_template(sgw_qw)
          ]

          kids = compile_plan_kids(moe_fn, tmpls)

          expected_glu =
            if dtype == {:bf, 16},
              do: ABI.k_gather_qmm_w3_glu_bf16(),
              else: ABI.k_gather_qmm_w3_glu_f16()

          expected_comb_sh =
            if dtype == {:bf, 16},
              do: ABI.k_gather_qmm_w3_combine_shared_bf16(),
              else: ABI.k_gather_qmm_w3_combine_shared_f16()

          assert expected_glu in kids, "expected #{expected_glu} in #{inspect(kids)}"
          assert expected_comb_sh in kids, "expected #{expected_comb_sh} in #{inspect(kids)}"

          ref = moe_fn.(x, rw, g_qw, u_qw, d_qw, sgu_qw, sdw_qw, sgw_qw)
          compiled = compile_m4(moe_fn)

          out =
            assert_metal4_exec(fn ->
              compiled.(
                to_gpu(x),
                to_gpu(rw),
                to_gpu_qw(g_qw),
                to_gpu_qw(u_qw),
                to_gpu_qw(d_qw),
                to_gpu_qw(sgu_qw),
                to_gpu_qw(sdw_qw),
                to_gpu_qw(sgw_qw)
              )
            end)

          assert_allclose(out, ref, dtype)
        end

        # Also verify standalone fused combine + HC broadcast_gated_add on 3-bit g128
        {g_hc, dtype} = {4, {:bf, 16}}
        x = aperiodic_tensor({1, h}, dtype, 301, 0.35)
        hyper = aperiodic_tensor({1, 1, g_hc * h}, dtype, 302, 0.25)
        inj = aperiodic_tensor({1, 1, 8 + g_hc}, dtype, 303, 0.25)
        rw = aperiodic_tensor({e, h}, dtype, 304, 0.25)
        g_qw = make_qw({e, inter, h}, dtype, 3, 128, :affine, 305, 0.25)
        u_qw = make_qw({e, inter, h}, dtype, 3, 128, :affine, 306, 0.25)
        d_qw = make_qw({e, h, inter}, dtype, 3, 128, :affine, 307, 0.25)

        moe_comb_only = fn x_in, hy, ij, r_in, gq, uq, dq ->
          {wts, idx} = route_top_k(x_in, r_in, k_top)

          g = Quantization.gather_matmul(x_in, gq, idx)
          u = Quantization.gather_matmul(x_in, uq, idx)
          mid = Nx.multiply(Nx.multiply(g, Nx.sigmoid(g)), u)
          down = Quantization.gather_matmul(mid, dq, idx)

          comb =
            Nx.sum(Nx.multiply(Nx.as_type(down, :f32), Nx.new_axis(wts, -1)), axes: [1])
            |> Nx.as_type(dtype)
            |> Nx.reshape({1, 1, h})

          NN.broadcast_gated_add(hy, comb, ij, g_hc,
            offset: 8,
            activation: :sigmoid_scale,
            scale_div: g_hc * 1.0,
            scale_mul: 2.0,
            round_act: true
          )
        end

        tmpls2 = [
          Nx.template({1, h}, dtype),
          Nx.donatable(Nx.template({1, 1, g_hc * h}, dtype)),
          Nx.template({1, 1, 8 + g_hc}, dtype),
          Nx.template({e, h}, dtype),
          Nx.to_template(g_qw),
          Nx.to_template(u_qw),
          Nx.to_template(d_qw)
        ]

        kids2 = compile_plan_kids(moe_comb_only, tmpls2)
        assert ABI.k_gather_qmm_w3_glu_bf16() in kids2
        assert ABI.k_gather_qmm_w3_combine_bf16() in kids2

        ref2 = moe_comb_only.(x, hyper, inj, rw, g_qw, u_qw, d_qw)
        compiled2 = compile_m4(moe_comb_only)

        out2 =
          assert_metal4_exec(fn ->
            compiled2.(
              to_gpu(x),
              to_gpu(hyper),
              to_gpu(inj),
              to_gpu(rw),
              to_gpu_qw(g_qw),
              to_gpu_qw(u_qw),
              to_gpu_qw(d_qw)
            )
          end)

        assert_allclose(out2, ref2, dtype)
      end
    end
  end
end
