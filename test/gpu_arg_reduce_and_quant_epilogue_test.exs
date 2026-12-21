defmodule DarkFlameMaster.GpuArgReduceAndQuantEpilogueTest do
  use ExUnit.Case, async: false

  import Nx.Defn

  alias DarkFlameMaster.{Backend, Codegen, Donation, GPU, Quantization}
  alias DarkFlameMaster.TestSupport.ScaledWeight

  @gpu_backend {Backend, device: :gpu}

  defmodule Ops do
    defn(argmax_last(x), do: Nx.argmax(x, axis: -1))
    defn(argmax_last_s32(x), do: Nx.argmax(x, axis: -1, type: :s32))
    defn(argmax_last_u8(x), do: Nx.argmax(x, axis: -1, type: :u8))
    defn(argmax_last_high(x), do: Nx.argmax(x, axis: -1, tie_break: :high))
    defn(argmin_last(x), do: Nx.argmin(x, axis: -1))
    defn(argmin_last_high(x), do: Nx.argmin(x, axis: -1, tie_break: :high))
    defn(argmax_all(x), do: Nx.argmax(x))
    defn(argmax_axis0(x), do: Nx.argmax(x, axis: 0))

    defn qmm_plus_res(x, qw, res) do
      Nx.add(Quantization.matmul(x, qw), res)
    end

    defn res_plus_qmm(x, qw, res) do
      Nx.add(res, Quantization.matmul(x, qw))
    end

    defn dequant_dot_plus_res(x, qw, res) do
      w = Quantization.dequantize(qw)
      Nx.add(Nx.dot(x, [-1], w, [1]), res)
    end

    defn qmm_plus_self_x(x, qw) do
      Nx.add(Quantization.matmul(x, qw), x)
    end

    defn qmm_plus_self_out(x, qw) do
      y = Quantization.matmul(x, qw)
      Nx.add(y, y)
    end

    defn qmm_reused_and_res(x, qw, res) do
      y = Quantization.matmul(x, qw)
      {y, Nx.add(y, res)}
    end

    defn qmm_plus_bias_1d(x, qw, bias) do
      Nx.add(Quantization.matmul(x, qw), bias)
    end

    defn high_arity_map_32(x, weights, res) do
      a =
        Nx.add(
          x,
          touch_qw(weights.q1) + touch_qw(weights.q2) + touch_qw(weights.q3) +
            touch_qw(weights.q4) + touch_qw(weights.q5)
        )

      b =
        Nx.add(
          res,
          touch_qw(weights.q6) + touch_qw(weights.q7) + touch_qw(weights.q8) +
            touch_qw(weights.q9) + touch_qw(weights.q10)
        )

      Nx.add(Nx.sum(a, axes: [-1], keep_axes: true), b)
    end

    defn container_mix(x, sw, pair, qw) do
      {a, b} = pair

      Nx.add(Nx.add(x, Nx.multiply(sw.weight, sw.scale)), Nx.add(a, b)) +
        Nx.sum(Quantization.matmul(x, qw))
    end

    deftransform container_with_static(x, opts) do
      scale =
        if Keyword.fetch!(opts, :scale) == 2 and Keyword.fetch!(opts, :tag) == :ok,
          do: 2.0,
          else: 3.0

      Nx.multiply(x, scale)
    end

    defnp touch_qw(qw) do
      Nx.as_type(Nx.bitwise_and(qw.packed, 0xFF), :f32) +
        Nx.broadcast(Nx.as_type(qw.scales, :f32), {1, 8}) +
        Nx.broadcast(Nx.as_type(qw.biases, :f32), {1, 8})
    end

    defn high_arity_heap_68(x, g1, g2, g3, g4, res) do
      s1 = Nx.sum(Nx.add(x, sum_5(g1)), axes: [-1], keep_axes: true)
      s2 = Nx.sum(sum_5(g2), axes: [-1], keep_axes: true)
      s3 = Nx.sum(sum_6(g3), axes: [-1], keep_axes: true)
      s4 = Nx.sum(sum_6(g4), axes: [-1], keep_axes: true)
      Nx.add(res, Nx.add(Nx.add(s1, s2), Nx.add(s3, s4)))
    end

    defnp sum_5({q1, q2, q3, q4, q5}) do
      touch_qw(q1) + touch_qw(q2) + touch_qw(q3) + touch_qw(q4) + touch_qw(q5)
    end

    defnp sum_6({q1, q2, q3, q4, q5, q6}) do
      touch_qw(q1) + touch_qw(q2) + touch_qw(q3) + touch_qw(q4) + touch_qw(q5) + touch_qw(q6)
    end

    defn sliced_qmm_and_norm(x_wide, qw, gamma, res) do
      # Static non-16B-aligned slice (offset 3) feeding both RMSNorm and W4 GEMV,
      # plus 32B-aligned slice (offset 16).
      x_odd = Nx.slice(x_wide, [0, 3], [1, 96])
      sq_odd = Nx.sum(x_odd * x_odd, axes: [-1], keep_axes: true) / 96
      x_odd_norm = x_odd * Nx.rsqrt(sq_odd + 1.0e-5) * gamma
      y1 = Nx.add(Quantization.matmul(x_odd, qw), res)
      y1n = Quantization.matmul(x_odd_norm, qw)
      x_aln = Nx.slice(x_wide, [0, 16], [1, 96])
      sq_aln = Nx.sum(x_aln * x_aln, axes: [-1], keep_axes: true) / 96
      x_aln_norm = x_aln * Nx.rsqrt(sq_aln + 1.0e-5) * gamma
      y2 = Quantization.matmul(x_aln_norm, qw)
      Nx.add(Nx.add(y1, y1n), y2)
    end

    defn sliced_m3_qmm(x_wide, qw, res) do
      x_odd = Nx.slice(x_wide, [0, 3], [3, 96])
      Nx.add(Quantization.matmul(x_odd, qw), res)
    end

    defn flash_decode_odd_mask(q, k_cache, v_cache, mask_wide) do
      mask = Nx.slice(mask_wide, [3], [64]) |> Nx.reshape({1, 1, 1, 1, 64})
      {_b, _sq, hq, d} = Nx.shape(q)
      {_b2, _skv, hkv, _d2} = Nx.shape(k_cache)
      g = div(hq, hkv)
      q_bhsd = Nx.transpose(q, axes: [0, 2, 1, 3])
      k_bhsd = Nx.transpose(k_cache, axes: [0, 2, 1, 3])
      v_bhsd = Nx.transpose(v_cache, axes: [0, 2, 1, 3])
      q5 = Nx.reshape(q_bhsd, {1, hkv, g, 1, d})
      scale = Nx.tensor(0.125, type: Nx.type(q))
      scores = Nx.multiply(Nx.dot(q5, [4], [0, 1], k_bhsd, [3], [0, 1]), scale)
      fill = Nx.Constants.neg_infinity(Nx.type(scores))
      masked = Nx.select(Nx.broadcast(mask, Nx.shape(scores)), scores, fill)
      m = Nx.reduce_max(masked, axes: [-1], keep_axes: true)
      ex = Nx.exp(Nx.subtract(masked, m))
      probs = Nx.divide(ex, Nx.sum(ex, axes: [-1], keep_axes: true))

      Nx.dot(probs, [4], [0, 1], v_bhsd, [2], [0, 1])
      |> Nx.reshape({1, hq, 1, d})
      |> Nx.transpose(axes: [0, 2, 1, 3])
    end

    defn(qmm_plain(x, qw), do: Quantization.matmul(x, qw))
  end

  defp to_host(t), do: Nx.backend_copy(t, Nx.BinaryBackend)

  defp rand_tensor(seed, shape, dtype, std \\ 0.4) do
    {t, _} = Nx.Random.normal(Nx.Random.key(seed), 0.0, std, shape: shape, type: :f32)
    Nx.as_type(t, dtype)
  end

  defp assert_all_close(actual, expected, atol) do
    a = to_host(actual) |> Nx.as_type(:f32)
    e = to_host(expected) |> Nx.as_type(:f32)
    assert actual.shape == expected.shape
    max_diff = Nx.subtract(a, e) |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number()
    assert max_diff <= atol, "max_diff=#{max_diff} > atol=#{atol}"
  end

  defp make_qw(n, k, opts) do
    bits = Keyword.get(opts, :bits, 4)
    group_size = Keyword.get(opts, :group_size, 64)
    mode = Keyword.get(opts, :mode, :affine)
    dtype = Keyword.get(opts, :dtype, :bf16)
    seed = Keyword.get(opts, :seed, 101)
    w = rand_tensor(seed, {n, k}, dtype, 0.3)
    Quantization.quantize(w, bits: bits, group_size: group_size, mode: mode)
  end

  describe "block-parallel GPU arg_reduce codegen" do
    test "uses shared-memory block reduction for contiguous suffix >= 64 or dynamic red_size, scalar otherwise" do
      g_par =
        DarkFlameMaster.to_graph(&Ops.argmax_last/1, [Nx.template({4, 256}, :bf16)], device: :gpu)

      src_par = Codegen.generate(g_par, device: :gpu)
      assert src_par =~ "stack_allocation[256, Float32, address_space=AddressSpace.shared]()"
      assert src_par =~ "stack_allocation[256, Int64, address_space=AddressSpace.shared]()"
      assert src_par =~ "grid_dim=4, block_dim=256"

      {g_dyn, _} =
        DarkFlameMaster.Dynamic.build_graph(
          &Ops.argmax_last/1,
          [DarkFlameMaster.dyn({:b, :n}, :f32)],
          device: :gpu
        )

      src_dyn = Codegen.generate(g_dyn, device: :gpu)
      assert src_dyn =~ "stack_allocation[256, Float32, address_space=AddressSpace.shared]()"
      assert src_dyn =~ "block_dim=256"

      g_small =
        DarkFlameMaster.to_graph(&Ops.argmax_last/1, [Nx.template({4, 32}, :f32)], device: :gpu)

      src_small = Codegen.generate(g_small, device: :gpu)
      refute src_small =~ "stack_allocation["

      g_axis0 =
        DarkFlameMaster.to_graph(&Ops.argmax_axis0/1, [Nx.template({128, 8}, :f32)], device: :gpu)

      src_axis0 = Codegen.generate(g_axis0, device: :gpu)
      refute src_axis0 =~ "stack_allocation["
    end
  end

  describe "quant_matmul residual-add fusion and donation planner" do
    test "fuses single-consumer same-shape residual add and plans safe in-place donation" do
      qw = make_qw(64, 128, bits: 4, group_size: 64, mode: :affine, dtype: :bf16)
      x = Nx.template({1, 128}, :bf16)
      res = Nx.template({1, 64}, :bf16) |> Nx.donatable()

      for fun <- [&Ops.qmm_plus_res/3, &Ops.res_plus_qmm/3, &Ops.dequant_dot_plus_res/3] do
        g = DarkFlameMaster.to_graph(fun, [x, qw, res], device: :gpu)
        assert [{:quant_matmul, st}] = g.stages
        assert is_integer(st.residual)
        assert g.temp_buffers == []
        res_slot = g.inputs |> Enum.find(& &1.donatable?) |> Map.fetch!(:slot)
        assert Donation.plan(g) == [res_slot]

        src = Codegen.generate(g, device: :gpu)

        assert src =~
                 "_dfm_gpu_qmm_gemv_w4[DType.bfloat16, DType.bfloat16, DType.bfloat16, 64, True, True, 1, 1]"
      end

      # 128-bit coalesced W4 GEMV (BM=1) selects NR=1 across N regimes
      for n_out <- [4096, 8192] do
        qw_n = make_qw(n_out, 64, dtype: :bf16)

        src_n =
          DarkFlameMaster.to_graph(
            &Ops.qmm_plus_res/3,
            [Nx.template({1, 64}, :bf16), qw_n, Nx.template({1, n_out}, :bf16)],
            device: :gpu
          )
          |> Codegen.generate(device: :gpu)

        assert src_n =~ "True, True, 1, 1]"
      end

      # Prefill with residual: fallback dequant+matmul uses _dfm_gpu_add_buffers;
      # Metal 4 MMA fuses residual directly into _dfm_gpu_qmm_gemm_w4_apple_m5.
      g_pre =
        DarkFlameMaster.to_graph(
          &Ops.qmm_plus_res/3,
          [Nx.template({16, 128}, :bf16), qw, Nx.template({16, 64}, :bf16)],
          device: :gpu
        )

      assert [{:quant_matmul, st_pre}] = g_pre.stages
      assert is_integer(st_pre.residual)

      src_pre_fb =
        Codegen.generate(g_pre, device: :gpu, apple_metal4_mma: false, cuda_w4_mma: false)

      assert src_pre_fb =~ "_dfm_gpu_add_buffers[DType.bfloat16]"
      refute src_pre_fb =~ "_dfm_gpu_qmm_gemm_w4_apple_m5["
      refute src_pre_fb =~ "_dfm_gpu_qmm_gemm_w4_cuda_mma["

      src_pre_mma = Codegen.generate(g_pre, device: :gpu, apple_metal4_mma: true)

      assert src_pre_mma =~
               "_dfm_gpu_qmm_gemm_w4_apple_m5[DType.bfloat16, DType.bfloat16, 64, True, True]"

      refute src_pre_mma =~ "_dfm_gpu_add_buffers["

      src_pre_cuda_mma =
        Codegen.generate(g_pre, device: :gpu, apple_metal4_mma: false, cuda_w4_mma: true)

      assert src_pre_cuda_mma =~
               "_dfm_gpu_qmm_gemm_w4_cuda_mma[DType.bfloat16, DType.bfloat16, 64, True, True,"

      refute src_pre_cuda_mma =~ "_dfm_gpu_add_buffers["
    end

    test "refuses unsafe residual fusion and refuses donating aliased x/packed/scales/biases" do
      qw_sq = make_qw(64, 64, dtype: :bf16)
      x_don = Nx.template({1, 64}, :bf16) |> Nx.donatable()

      # qmm(x, qw) + x fuses residual, but MUST NOT donate x because x is also the matmul input
      g_self_x = DarkFlameMaster.to_graph(&Ops.qmm_plus_self_x/2, [x_don, qw_sq], device: :gpu)
      assert [{:quant_matmul, st_self}] = g_self_x.stages
      assert st_self.residual == st_self.x
      assert Donation.plan(g_self_x) == [-1]

      # qmm + qmm must NOT fuse as residual add
      g_self_out =
        DarkFlameMaster.to_graph(&Ops.qmm_plus_self_out/2, [Nx.template({1, 64}, :bf16), qw_sq],
          device: :gpu
        )

      assert [{:quant_matmul, %{residual: nil}}, {:fused_elem, _}] = g_self_out.stages

      # Reused qmm output must NOT fuse residual add
      g_reused =
        DarkFlameMaster.to_graph(
          &Ops.qmm_reused_and_res/3,
          [Nx.template({1, 64}, :bf16), qw_sq, Nx.template({1, 64}, :bf16)],
          device: :gpu
        )

      assert [{:quant_matmul, %{residual: nil}}, {:fused_elem, _}] = g_reused.stages

      # Broadcast 1D bias {64} onto {4, 64} has mismatched shape -> stays unfused
      g_bcast =
        DarkFlameMaster.to_graph(
          &Ops.qmm_plus_bias_1d/3,
          [Nx.template({4, 64}, :bf16), qw_sq, Nx.template({64}, :bf16)],
          device: :gpu
        )

      assert [{:quant_matmul, %{residual: nil}}, {:fused_elem, _}] = g_bcast.stages
    end
  end

  describe "CPU quant_matmul residual fusion and pre-compiled input skeleton validation" do
    test "CPU quant_matmul + residual matches Evaluator across W4/W8, affine/symmetric, M=1/4/16" do
      for {bits, mode, group_size} <- [
            {4, :affine, 64},
            {4, :symmetric, 32},
            {8, :affine, 64},
            {8, :symmetric, 128}
          ] do
        qw =
          make_qw(21, 128,
            bits: bits,
            group_size: group_size,
            mode: mode,
            dtype: :f32,
            seed: bits * 10 + group_size
          )

        for m <- [1, 4, 11] do
          x = rand_tensor(m + bits, {m, 128}, :f32)
          res = rand_tensor(m * 7 + bits, {m, 21}, :f32)
          ref = Nx.Defn.jit_apply(&Ops.qmm_plus_res/3, [x, qw, res], compiler: Nx.Defn.Evaluator)

          got =
            Nx.Defn.jit_apply(&Ops.qmm_plus_res/3, [x, qw, res],
              compiler: DarkFlameMaster,
              device: :cpu
            )

          assert_all_close(got, ref, 1.0e-4)
        end
      end
    end

    test "pre-compiled input skeleton handles nested containers and preserves exact validation errors" do
      qw_aff = make_qw(8, 64, bits: 4, group_size: 64, mode: :affine, dtype: :bf16)
      qw_sym = make_qw(8, 64, bits: 4, group_size: 64, mode: :symmetric, dtype: :bf16)
      qw_w8 = make_qw(8, 64, bits: 8, group_size: 64, mode: :affine, dtype: :bf16)

      x = rand_tensor(501, {1, 64}, :bf16)
      sw = %ScaledWeight{weight: rand_tensor(502, {1, 64}, :bf16), scale: 0.5}
      pair = {rand_tensor(503, {1, 64}, :bf16), rand_tensor(504, {1, 64}, :bf16)}

      compiled =
        DarkFlameMaster.compile(&Ops.container_mix/4, [x, sw, pair, qw_aff], device: :cpu)

      ref =
        Nx.Defn.jit_apply(&Ops.container_mix/4, [x, sw, pair, qw_aff],
          compiler: Nx.Defn.Evaluator
        )

      assert_all_close(compiled.(x, sw, pair, qw_aff), ref, 0.08)

      # QuantizedWeight metadata mismatch (affine vs symmetric, bits 4 vs 8)
      assert_raise ArgumentError,
                   ~r/struct container metadata mismatch for DarkFlameMaster\.QuantizedWeight/,
                   fn ->
                     compiled.(x, sw, pair, qw_sym)
                   end

      assert_raise ArgumentError,
                   ~r/struct container metadata mismatch for DarkFlameMaster\.QuantizedWeight/,
                   fn ->
                     compiled.(x, sw, pair, qw_w8)
                   end

      # Custom Nx.Container metadata mismatch
      assert_raise ArgumentError,
                   ~r/struct container metadata mismatch for DarkFlameMaster\.TestSupport\.ScaledWeight/,
                   fn ->
                     compiled.(x, %{sw | scale: 1.0}, pair, qw_aff)
                   end

      # Tuple arity mismatch
      assert_raise ArgumentError, ~r/tuple arity mismatch: expected 2, got 1/, fn ->
        compiled.(x, sw, {elem(pair, 0)}, qw_aff)
      end

      # Static list arg mismatch via deftransform
      f_static =
        DarkFlameMaster.compile(&Ops.container_with_static/2, [x, [scale: 2, tag: :ok]],
          device: :cpu
        )

      assert_all_close(f_static.(x, scale: 2, tag: :ok), Nx.multiply(x, 2.0), 0.05)

      assert_raise ArgumentError, ~r/static compile-time argument mismatch/, fn ->
        f_static.(x, scale: 3, tag: :ok)
      end

      assert_raise ArgumentError, ~r/static compile-time argument mismatch/, fn ->
        f_static.(x, scale: 2, tag: :err)
      end

      # Map keys mismatch (missing key & extra key)
      qws = for i <- 1..10, do: make_qw(1, 64, seed: 600 + i)
      wmap = Enum.with_index(qws, 1) |> Map.new(fn {q, i} -> {String.to_atom("q#{i}"), q} end)
      xm = rand_tensor(620, {1, 8}, :f32)
      rm = rand_tensor(621, {1, 8}, :f32)
      f_map = DarkFlameMaster.compile(&Ops.high_arity_map_32/3, [xm, wmap, rm], device: :cpu)

      ref_map =
        Nx.Defn.jit_apply(&Ops.high_arity_map_32/3, [xm, wmap, rm], compiler: Nx.Defn.Evaluator)

      assert_all_close(f_map.(xm, wmap, rm), ref_map, 1.0e-3)

      assert_raise ArgumentError, ~r/map container keys mismatch/, fn ->
        f_map.(xm, Map.delete(wmap, :q10), rm)
      end

      assert_raise ArgumentError, ~r/map container keys mismatch/, fn ->
        f_map.(xm, wmap |> Map.delete(:q10) |> Map.put(:q99, hd(qws)), rm)
      end

      # Same-size map with both an invalid value on an earlier key (:q1) and a missing key (:q10)
      # must still prioritize map container keys mismatch over value mismatch
      assert_raise ArgumentError, ~r/map container keys mismatch/, fn ->
        f_map.(xm, wmap |> Map.put(:q1, :bad) |> Map.delete(:q10) |> Map.put(:q99, hd(qws)), rm)
      end

      # Shape / rank / dtype mismatch on fast static_shape path
      assert_raise ArgumentError, ~r/argument tensor rank mismatch/, fn ->
        f_map.(Nx.reshape(xm, {8}), wmap, rm)
      end

      assert_raise ArgumentError, ~r/static axis 1 mismatch/, fn ->
        f_map.(rand_tensor(622, {1, 4}, :f32), wmap, rm)
      end

      assert_raise ArgumentError, ~r/argument tensor type mismatch/, fn ->
        f_map.(Nx.as_type(xm, :bf16), wmap, rm)
      end
    end
  end

  describe "GPU block-parallel arg_reduce execution" do
    @tag :gpu
    test "matches BinaryBackend across tie_break, NaNs, signed zeros, infinities, unaligned strides, and dynamic red_size" do
      dt = DarkFlameMaster.dyn({:b, :n}, :f32)
      f_max_lo = DarkFlameMaster.compile(&Ops.argmax_last/1, [dt], device: :gpu)
      f_max_hi = DarkFlameMaster.compile(&Ops.argmax_last_high/1, [dt], device: :gpu)
      f_min_lo = DarkFlameMaster.compile(&Ops.argmin_last/1, [dt], device: :gpu)
      f_min_hi = DarkFlameMaster.compile(&Ops.argmin_last_high/1, [dt], device: :gpu)

      nan = Nx.Constants.nan(:f32)
      pinf = Nx.Constants.infinity(:f32)
      ninf = Nx.Constants.neg_infinity(:f32)

      to_row = fn list ->
        list
        |> Enum.map(fn
          :nan -> nan
          :pinf -> pinf
          :ninf -> ninf
          v -> Nx.tensor(v, type: :f32)
        end)
        |> Nx.stack()
      end

      for n <- [1, 3, 4, 7, 17, 64, 65, 127, 255, 256, 257, 600] do
        r_ties = List.duplicate(3.5, n)
        r_nans = for i <- 0..(n - 1), do: if(i == 0 or i == div(n, 2), do: :nan, else: i * 0.25)
        r_all_nan = List.duplicate(:nan, n)

        r_inf =
          for i <- 0..(n - 1),
              do:
                cond(
                  do: (
                    i == div(n, 3) -> :pinf
                    i == div(2 * n, 3) -> :ninf
                    true -> 0.0
                  )
                )

        r_zeros = for i <- 0..(n - 1), do: if(rem(i, 2) == 0, do: -0.0, else: 0.0)

        mat =
          Nx.stack([
            to_row.(r_ties),
            to_row.(r_nans),
            to_row.(r_all_nan),
            to_row.(r_inf),
            to_row.(r_zeros)
          ])

        for {fun, op, tb} <- [
              {f_max_lo, :argmax, :low},
              {f_max_hi, :argmax, :high},
              {f_min_lo, :argmin, :low},
              {f_min_hi, :argmin, :high}
            ] do
          ref = apply(Nx, op, [mat, [axis: -1, tie_break: tb]]) |> Nx.to_flat_list()
          got = fun.(mat) |> to_host() |> Nx.to_flat_list()

          assert got == ref,
                 "mismatch for n=#{n} #{op} #{tb}: got=#{inspect(got)} ref=#{inspect(ref)}"
        end
      end
    end

    @tag :gpu
    test "matches BinaryBackend across all GPU dtypes and large 151936 vocab shapes" do
      # Large vocab shapes (1D bf16 + 2D f32 + full-tensor argmax)
      x_vocab_bf16 = rand_tensor(701, {151_936}, :bf16, 1.0)
      x_vocab_f32 = rand_tensor(702, {4, 151_936}, :f32, 1.0)

      got_1d =
        Nx.Defn.jit_apply(&Ops.argmax_last/1, [x_vocab_bf16],
          compiler: DarkFlameMaster,
          device: :gpu
        )
        |> to_host()

      assert Nx.to_number(got_1d) == Nx.to_number(Nx.argmax(x_vocab_bf16, axis: -1))

      got_2d =
        Nx.Defn.jit_apply(&Ops.argmax_last/1, [x_vocab_f32],
          compiler: DarkFlameMaster,
          device: :gpu
        )
        |> to_host()

      assert Nx.to_flat_list(got_2d) == Nx.to_flat_list(Nx.argmax(x_vocab_f32, axis: -1))

      got_all =
        Nx.Defn.jit_apply(&Ops.argmax_all/1, [x_vocab_f32],
          compiler: DarkFlameMaster,
          device: :gpu
        )
        |> to_host()

      assert Nx.to_number(got_all) == Nx.to_number(Nx.argmax(x_vocab_f32))

      # All supported GPU float & integer dtypes with red_size = 300 (exercises block-parallel + tail)
      for dtype <- [
            :f32,
            :f16,
            :bf16,
            :f8_e4m3fn,
            {:f, 8},
            :s8,
            :s16,
            :s32,
            :s64,
            :u8,
            :u16,
            :u32,
            :u64
          ] do
        raw =
          case dtype do
            d when d in [:u8, :u16, :u32, :u64] ->
              Nx.iota({3, 300}) |> Nx.remainder(47) |> Nx.as_type(dtype)

            d when d in [:s8, :s16, :s32, :s64] ->
              Nx.subtract(Nx.remainder(Nx.iota({3, 300}), 61), 30) |> Nx.as_type(dtype)

            _ ->
              rand_tensor(710, {3, 300}, dtype, 1.0)
          end

        for {fun, op, tb} <- [
              {&Ops.argmax_last/1, :argmax, :low},
              {&Ops.argmin_last_high/1, :argmin, :high}
            ] do
          ref = apply(Nx, op, [raw, [axis: -1, tie_break: tb]]) |> Nx.to_flat_list()

          got =
            Nx.Defn.jit_apply(fun, [raw], compiler: DarkFlameMaster, device: :gpu)
            |> to_host()
            |> Nx.to_flat_list()

          assert got == ref,
                 "dtype=#{inspect(dtype)} #{op} #{tb}: got=#{inspect(got)} ref=#{inspect(ref)}"
        end
      end

      # Non-default integer output types (:s32 and :u8)
      x_out_dt = rand_tensor(715, {3, 200}, :bf16, 1.0)

      got_s32 =
        Nx.Defn.jit_apply(&Ops.argmax_last_s32/1, [x_out_dt],
          compiler: DarkFlameMaster,
          device: :gpu
        )
        |> to_host()

      assert got_s32.type == {:s, 32}

      assert Nx.to_flat_list(got_s32) ==
               Nx.to_flat_list(Nx.argmax(x_out_dt, axis: -1, type: :s32))

      got_u8 =
        Nx.Defn.jit_apply(&Ops.argmax_last_u8/1, [x_out_dt],
          compiler: DarkFlameMaster,
          device: :gpu
        )
        |> to_host()

      assert got_u8.type == {:u, 8}
      assert Nx.to_flat_list(got_u8) == Nx.to_flat_list(Nx.argmax(x_out_dt, axis: -1, type: :u8))

      # Non-contiguous axis=0 still works accurately
      m_ax0 = rand_tensor(720, {128, 7}, :f32, 1.0)

      got_ax0 =
        Nx.Defn.jit_apply(&Ops.argmax_axis0/1, [m_ax0], compiler: DarkFlameMaster, device: :gpu)
        |> to_host()

      assert Nx.to_flat_list(got_ax0) == Nx.to_flat_list(Nx.argmax(m_ax0, axis: 0))
    end
  end

  describe "GPU quant_matmul residual fusion, donation, W4 GEMV, and high-arity NIF dispatch" do
    @tag :gpu
    test "matches Evaluator across W4/W8, affine/symmetric, g=32/64/128, M=1/4/16, dynamic M, and donated residual" do
      for {bits, mode, group_size} <- [
            {4, :affine, 32},
            {4, :affine, 64},
            {4, :symmetric, 128},
            {8, :affine, 64},
            {8, :symmetric, 64}
          ] do
        qw =
          make_qw(37, 256,
            bits: bits,
            group_size: group_size,
            mode: mode,
            dtype: :bf16,
            seed: bits * 100 + group_size
          )

        qw_g = Nx.backend_copy(qw, @gpu_backend)

        x_dyn = DarkFlameMaster.dyn({:m, 256}, :bf16)
        r_dyn = DarkFlameMaster.dyn({:m, 37}, :bf16, donatable?: true)

        compiled_dyn =
          DarkFlameMaster.compile(&Ops.qmm_plus_res/3, [x_dyn, qw_g, r_dyn], device: :gpu)

        for m <- [1, 4, 16] do
          x = rand_tensor(800 + m, {m, 256}, :bf16, 0.4)
          res = rand_tensor(820 + m, {m, 37}, :bf16, 0.4)
          ref = Nx.Defn.jit_apply(&Ops.qmm_plus_res/3, [x, qw, res], compiler: Nx.Defn.Evaluator)

          x_g = Nx.backend_copy(x, @gpu_backend)
          r_g = Nx.backend_copy(res, @gpu_backend) |> Nx.donatable()
          got = compiled_dyn.(x_g, qw_g, r_g)
          assert_all_close(got, ref, 0.08)
        end
      end

      # Strict f32 prefill + donated residual (M=16)
      qw_f32 = make_qw(64, 128, bits: 4, group_size: 64, mode: :affine, dtype: :f32, seed: 850)
      x_f32 = rand_tensor(851, {16, 128}, :f32, 0.4)
      r_f32 = rand_tensor(852, {16, 64}, :f32, 0.4)

      ref_f32 =
        Nx.Defn.jit_apply(&Ops.res_plus_qmm/3, [x_f32, qw_f32, r_f32],
          compiler: Nx.Defn.Evaluator
        )

      f_f32 =
        DarkFlameMaster.compile(&Ops.res_plus_qmm/3, [x_f32, qw_f32, Nx.donatable(r_f32)],
          device: :gpu,
          allow_tf32: false
        )

      got_f32 =
        f_f32.(
          Nx.backend_copy(x_f32, @gpu_backend),
          Nx.backend_copy(qw_f32, @gpu_backend),
          Nx.backend_copy(r_f32, @gpu_backend) |> Nx.donatable()
        )

      assert_all_close(got_f32, ref_f32, 1.0e-4)

      # Square self-residual qmm(x, qw) + x with donatable x must NOT corrupt x
      qw_sq = make_qw(64, 64, bits: 4, group_size: 64, mode: :affine, dtype: :f32, seed: 860)
      x_sq = rand_tensor(861, {1, 64}, :f32, 0.4)

      ref_sq =
        Nx.Defn.jit_apply(&Ops.qmm_plus_self_x/2, [x_sq, qw_sq], compiler: Nx.Defn.Evaluator)

      f_sq =
        DarkFlameMaster.compile(&Ops.qmm_plus_self_x/2, [Nx.donatable(x_sq), qw_sq], device: :gpu)

      got_sq =
        f_sq.(
          Nx.backend_copy(x_sq, @gpu_backend) |> Nx.donatable(),
          Nx.backend_copy(qw_sq, @gpu_backend)
        )

      assert_all_close(got_sq, ref_sq, 1.0e-4)

      # Empty contraction axis k == 0 must write exact zeros (no residual) or exact residual (with residual)
      # on both CPU and GPU (for both M=1 and M=12 prefill size)
      qw_k0 =
        Quantization.new(
          Nx.tensor([], type: :u32) |> Nx.reshape({16, 0}),
          Nx.tensor([], type: :f32) |> Nx.reshape({16, 0}),
          Nx.tensor([], type: :f32) |> Nx.reshape({16, 0}),
          bits: 4,
          group_size: 64,
          mode: :affine
        )

      for m <- [1, 12] do
        x_k0 = Nx.tensor([], type: :f32) |> Nx.reshape({m, 0})
        res_k0 = rand_tensor(870 + m, {m, 16}, :f32, 0.5)
        zeros_k0 = Nx.broadcast(Nx.tensor(0.0, type: :f32), {m, 16})

        for dev <- [:cpu, :gpu] do
          got_res =
            Nx.Defn.jit_apply(&Ops.qmm_plus_res/3, [x_k0, qw_k0, res_k0],
              compiler: DarkFlameMaster,
              device: dev
            )

          assert_all_close(got_res, res_k0, 1.0e-6)

          got_zero =
            Nx.Defn.jit_apply(fn x, qw -> Quantization.matmul(x, qw) end, [x_k0, qw_k0],
              compiler: DarkFlameMaster,
              device: dev
            )

          assert_all_close(got_zero, zeros_k0, 1.0e-6)
        end
      end
    end

    @tag :gpu
    test "zero-allocation donated decode loop and chunked prefill residual add on GPU" do
      # Zero-allocation donated residual decode loop
      qw =
        make_qw(1024, 256, bits: 4, group_size: 64, mode: :affine, dtype: :bf16, seed: 901)
        |> Nx.backend_copy(@gpu_backend)

      x = rand_tensor(902, {1, 256}, :bf16, 0.3) |> Nx.backend_copy(@gpu_backend)
      res0 = rand_tensor(903, {1, 1024}, :bf16, 0.3) |> Nx.backend_copy(@gpu_backend)

      f_don =
        DarkFlameMaster.compile(&Ops.qmm_plus_res/3, [x, qw, Nx.donatable(res0)],
          device: :gpu,
          sync: false
        )

      cur = Enum.reduce(1..5, res0, fn _, r -> f_don.(x, qw, Nx.donatable(r)) end)
      :ok = GPU.sync()
      {:ok, %{alloc_seq: seq0, live_bytes: live0}} = GPU.memory_info()
      cur2 = Enum.reduce(1..30, cur, fn _, r -> f_don.(x, qw, Nx.donatable(r)) end)
      :ok = GPU.sync()
      {:ok, %{alloc_seq: seq1, live_bytes: live1}} = GPU.memory_info()
      assert Nx.size(cur2) == 1024
      assert seq1 == seq0
      assert live1 == live0

      # Chunked prefill (> 134 MiB single dequant threshold) with donated residual
      n_ch = 33_792
      k_ch = 2048
      m_ch = 10

      packed =
        Nx.broadcast(Nx.tensor(0x12345678, type: :u32), {n_ch, div(k_ch, 8)})
        |> Nx.backend_transfer(@gpu_backend)

      scales =
        Nx.broadcast(Nx.tensor(0.01, type: :bf16), {n_ch, div(k_ch, 64)})
        |> Nx.backend_transfer(@gpu_backend)

      biases =
        Nx.broadcast(Nx.tensor(-0.02, type: :bf16), {n_ch, div(k_ch, 64)})
        |> Nx.backend_transfer(@gpu_backend)

      qw_ch = Quantization.new(packed, scales, biases, bits: 4, group_size: 64, mode: :affine)

      x_ch =
        Nx.broadcast(Nx.tensor(0.25, type: :bf16), {m_ch, k_ch})
        |> Nx.backend_transfer(@gpu_backend)

      r_ch =
        Nx.broadcast(Nx.tensor(1.5, type: :bf16), {m_ch, n_ch})
        |> Nx.backend_transfer(@gpu_backend)

      f_ch =
        DarkFlameMaster.compile(&Ops.qmm_plus_res/3, [x_ch, qw_ch, Nx.donatable(r_ch)],
          device: :gpu
        )

      out_ch = f_ch.(x_ch, qw_ch, Nx.donatable(r_ch)) |> to_host()

      # Expected: avg nibble of 0x12345678 is 4.5, w ~ 4.5*0.01 - 0.02 = 0.025, dot ~ 2048*0.25*0.025 = 12.8, + 1.5 = 14.3
      assert_in_delta Nx.to_number(Nx.as_type(out_ch[0][0], :f32)), 14.25, 0.25
      assert_in_delta Nx.to_number(Nx.as_type(out_ch[m_ch - 1][n_ch - 1], :f32)), 14.25, 0.25
    end

    @tag :gpu
    test "32-leaf map dispatch executes cleanly under DFM_STACK_IO_CAP=64 on GPU" do
      qws = for i <- 1..10, do: make_qw(1, 64, seed: 950 + i)

      wmap_host =
        Enum.with_index(qws, 1) |> Map.new(fn {q, i} -> {String.to_atom("q#{i}"), q} end)

      wmap_gpu = Map.new(wmap_host, fn {k, q} -> {k, Nx.backend_copy(q, @gpu_backend)} end)

      x_host = rand_tensor(970, {1, 8}, :f32)
      r_host = rand_tensor(971, {1, 8}, :f32)

      ref =
        Nx.Defn.jit_apply(&Ops.high_arity_map_32/3, [x_host, wmap_host, r_host],
          compiler: Nx.Defn.Evaluator
        )

      x_gpu = Nx.backend_copy(x_host, @gpu_backend)
      r_gpu = Nx.backend_copy(r_host, @gpu_backend)

      f =
        DarkFlameMaster.compile(&Ops.high_arity_map_32/3, [x_gpu, wmap_gpu, Nx.donatable(r_gpu)],
          device: :gpu,
          sync: false
        )

      got = f.(x_gpu, wmap_gpu, Nx.donatable(r_gpu))
      :ok = GPU.sync()
      assert_all_close(got, ref, 1.0e-3)

      # Also exercise > 64 input heap fallback (68 leaves = 22 QWs + x + res)
      qws22 = for i <- 1..22, do: make_qw(1, 64, seed: 980 + i)
      {a5, rest} = Enum.split(qws22, 5)
      {b5, rest} = Enum.split(rest, 5)
      {c6, d6} = Enum.split(rest, 6)
      [g1, g2, g3, g4] = Enum.map([a5, b5, c6, d6], &List.to_tuple/1)

      [g1g, g2g, g3g, g4g] =
        [a5, b5, c6, d6]
        |> Enum.map(fn grp ->
          grp |> Enum.map(&Nx.backend_copy(&1, @gpu_backend)) |> List.to_tuple()
        end)

      r2_gpu = Nx.backend_copy(r_host, @gpu_backend)

      ref68 =
        Nx.Defn.jit_apply(&Ops.high_arity_heap_68/6, [x_host, g1, g2, g3, g4, r_host],
          compiler: Nx.Defn.Evaluator
        )

      f68 =
        DarkFlameMaster.compile(
          &Ops.high_arity_heap_68/6,
          [x_gpu, g1g, g2g, g3g, g4g, Nx.donatable(r2_gpu)],
          device: :gpu,
          sync: false
        )

      got68 = f68.(x_gpu, g1g, g2g, g3g, g4g, Nx.donatable(r2_gpu))
      :ok = GPU.sync()
      assert_all_close(got68, ref68, 1.0e-3)
    end

    @tag :gpu
    test "aligned and unaligned vector loads handle ragged N/K, sliced offsets, W4/W8, f16/bf16/f32 safely" do
      for {bits, mode, gs, dtype, m, n, k, tol} <- [
            {4, :affine, 32, :f32, 1, 17, 96, 1.0e-4},
            {4, :symmetric, 32, :f16, 1, 17, 96, 5.0e-3},
            {4, :affine, 64, :bf16, 3, 17, 128, 0.08},
            {4, :affine, 32, :f32, 13, 17, 96, 2.0e-4},
            {4, :symmetric, 128, :f16, 13, 19, 128, 0.02},
            {8, :affine, 32, :f32, 1, 17, 96, 1.0e-4},
            {8, :symmetric, 64, :bf16, 3, 17, 128, 0.08},
            {8, :affine, 64, :f16, 13, 17, 128, 0.02}
          ] do
        qw =
          make_qw(n, k,
            bits: bits,
            group_size: gs,
            mode: mode,
            dtype: dtype,
            seed: bits * 1000 + gs + m * 17 + n
          )

        x = rand_tensor(1100 + m + bits, {m, k}, dtype, 0.35)
        res = rand_tensor(1200 + m + n, {m, n}, dtype, 0.35)

        ref =
          Nx.Defn.jit_apply(&Ops.qmm_plus_res/3, [x, qw, res], compiler: Nx.Defn.Evaluator)

        got =
          Nx.Defn.jit_apply(
            &Ops.qmm_plus_res/3,
            [
              Nx.backend_copy(x, @gpu_backend),
              Nx.backend_copy(qw, @gpu_backend),
              Nx.backend_copy(res, @gpu_backend) |> Nx.donatable()
            ],
            compiler: DarkFlameMaster,
            device: :gpu,
            allow_tf32: false
          )

        assert_all_close(got, ref, tol)
      end

      # Sliced odd-offset (non-16B aligned) and 32B-aligned view_alias feeding RMSNorm + W4 GEMV
      for dtype <- [:bf16, :f16, :f32] do
        x_wide = rand_tensor(1301, {1, 128}, dtype, 0.4)
        qw = make_qw(17, 96, bits: 4, group_size: 32, mode: :affine, dtype: dtype, seed: 1302)
        gamma = rand_tensor(1303, {96}, dtype, 0.5)
        res = rand_tensor(1304, {1, 17}, dtype, 0.4)

        ref =
          Nx.Defn.jit_apply(&Ops.sliced_qmm_and_norm/4, [x_wide, qw, gamma, res],
            compiler: Nx.Defn.Evaluator
          )

        got =
          Nx.Defn.jit_apply(
            &Ops.sliced_qmm_and_norm/4,
            [
              Nx.backend_copy(x_wide, @gpu_backend),
              Nx.backend_copy(qw, @gpu_backend),
              Nx.backend_copy(gamma, @gpu_backend),
              Nx.backend_copy(res, @gpu_backend)
            ],
            compiler: DarkFlameMaster,
            device: :gpu,
            allow_tf32: false
          )

        tol = if dtype == :f32, do: 2.0e-4, else: 0.12
        assert_all_close(got, ref, tol)
      end

      # Misaligned offset=3 M=3 W4/W8 GEMV (BM=4 warp path)
      for {bits, dtype, tol} <- [{4, :f32, 2.0e-4}, {4, :bf16, 0.08}, {8, :f32, 2.0e-4}] do
        x_wide = rand_tensor(1400 + bits, {3, 128}, dtype, 0.35)

        qw =
          make_qw(17, 96,
            bits: bits,
            group_size: 32,
            mode: :affine,
            dtype: dtype,
            seed: 1410 + bits
          )

        res = rand_tensor(1420 + bits, {3, 17}, dtype, 0.35)

        ref =
          Nx.Defn.jit_apply(&Ops.sliced_m3_qmm/3, [x_wide, qw, res], compiler: Nx.Defn.Evaluator)

        got =
          Nx.Defn.jit_apply(
            &Ops.sliced_m3_qmm/3,
            [
              Nx.backend_copy(x_wide, @gpu_backend),
              Nx.backend_copy(qw, @gpu_backend),
              Nx.backend_copy(res, @gpu_backend)
            ],
            compiler: DarkFlameMaster,
            device: :gpu,
            allow_tf32: false
          )

        assert_all_close(got, ref, tol)
      end

      # Odd-offset (non-8B aligned) FlashDecode mask slice
      q_fd = rand_tensor(1501, {1, 1, 4, 64}, :bf16, 0.3)
      k_fd = rand_tensor(1502, {1, 64, 2, 64}, :bf16, 0.3)
      v_fd = rand_tensor(1503, {1, 64, 2, 64}, :bf16, 0.3)

      mask_wide =
        (List.duplicate(0, 3) ++ List.duplicate(1, 37) ++ List.duplicate(0, 40))
        |> Nx.tensor(type: :u8)

      ref_fd =
        Nx.Defn.jit_apply(&Ops.flash_decode_odd_mask/4, [q_fd, k_fd, v_fd, mask_wide],
          compiler: Nx.Defn.Evaluator
        )

      got_fd =
        Nx.Defn.jit_apply(
          &Ops.flash_decode_odd_mask/4,
          [
            Nx.backend_copy(q_fd, @gpu_backend),
            Nx.backend_copy(k_fd, @gpu_backend),
            Nx.backend_copy(v_fd, @gpu_backend),
            Nx.backend_copy(mask_wide, @gpu_backend)
          ],
          compiler: DarkFlameMaster,
          device: :gpu
        )

      assert_all_close(got_fd, ref_fd, 0.03)

      # f32 M=1 W4 affine cancelling outliers: exact nibble unpack must avoid catastrophic cancellation
      x_cancel =
        Nx.tensor([[1000.0, -1000.0, 0.1] ++ List.duplicate(0.0, 61)], type: :f32)

      x_cancel_big =
        Nx.tensor([[1.0e6, 0.1, -1.0e6] ++ List.duplicate(0.0, 61)], type: :f32)

      packed_c =
        Nx.tensor(
          [
            [0x00000100, 0, 0, 0, 0, 0, 0, 0],
            [0x00000010, 0, 0, 0, 0, 0, 0, 0]
          ],
          type: :u32
        )

      scales_c = Nx.tensor([[1.0], [1.0]], type: :f32)
      biases_c = Nx.tensor([[0.0], [0.0]], type: :f32)

      qw_c =
        Quantization.new(packed_c, scales_c, biases_c, bits: 4, group_size: 64, mode: :affine)

      qw_c_gpu = Nx.backend_copy(qw_c, @gpu_backend)

      got_c1 =
        Nx.Defn.jit_apply(
          &Ops.qmm_plain/2,
          [Nx.backend_copy(x_cancel, @gpu_backend), qw_c_gpu],
          compiler: DarkFlameMaster,
          device: :gpu
        )

      got_c2 =
        Nx.Defn.jit_apply(
          &Ops.qmm_plain/2,
          [Nx.backend_copy(x_cancel_big, @gpu_backend), qw_c_gpu],
          compiler: DarkFlameMaster,
          device: :gpu
        )

      assert_all_close(got_c1, Nx.tensor([[0.1, -1000.0]], type: :f32), 1.0e-4)
      assert_all_close(got_c2, Nx.tensor([[-1.0e6, 0.1]], type: :f32), 1.0e-4)
    end
  end
end
