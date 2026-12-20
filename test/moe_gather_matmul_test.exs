defmodule DarkFlameMaster.MoeGatherMatMulTest do
  use ExUnit.Case, async: false

  import Nx.Defn

  alias DarkFlameMaster.{Backend, Codegen, Dynamic, GPU, Quantization, Toolchain}

  defmodule MoeOps do
    import Nx.Defn

    defn gather_unsorted(x, qw, rhs_idx) do
      Quantization.gather_matmul(x, qw, rhs_idx)
    end

    defn gather_sorted(x, qw, rhs_idx) do
      Quantization.gather_matmul(x, qw, rhs_idx, sorted_indices: true)
    end

    defn gather_with_lhs(x, qw, rhs_idx, lhs_idx) do
      Quantization.gather_matmul(x, qw, rhs_idx, lhs_indices: lhs_idx)
    end

    defn gather_with_lhs_sorted(x, qw, rhs_idx, lhs_idx) do
      Quantization.gather_matmul(x, qw, rhs_idx, lhs_indices: lhs_idx, sorted_indices: true)
    end

    defn moe_block(x, w_router, w_gate, w_up, w_down, opts \\ []) do
      top_k = opts[:top_k]
      logits = Nx.dot(Nx.as_type(x, :f32), [1], Nx.as_type(w_router, :f32), [1])
      {top_vals, top_idx} = Nx.top_k(logits, k: top_k)
      # Stable softmax over selected top-k router logits
      shifted = top_vals - Nx.reduce_max(top_vals, axes: [-1], keep_axes: true)
      exps = Nx.exp(shifted)
      weights = exps / Nx.sum(exps, axes: [-1], keep_axes: true)

      gate = Quantization.gather_matmul(x, w_gate, top_idx)
      up = Quantization.gather_matmul(x, w_up, top_idx)
      gate_f32 = Nx.as_type(gate, :f32)
      act = Nx.as_type(gate_f32 * Nx.sigmoid(gate_f32) * Nx.as_type(up, :f32), Nx.type(x))
      down = Quantization.gather_matmul(act, w_down, top_idx)

      combined =
        Nx.sum(
          Nx.as_type(down, :f32) * Nx.new_axis(weights, -1),
          axes: [1]
        )

      Nx.as_type(Nx.as_type(x, :f32) + combined, Nx.type(x))
    end
  end

  defp rand_tensor(seed, shape, type, scale \\ 0.35) do
    key = Nx.Random.key(seed)
    {t, _} = Nx.Random.normal(key, 0.0, scale, shape: shape, type: :f32)
    Nx.as_type(t, type)
  end

  defp rand_indices(seed, shape, max_excl, type) do
    key = Nx.Random.key(seed)
    {t, _} = Nx.Random.randint(key, 0, max_excl, shape: shape, type: :s32)
    Nx.as_type(t, type)
  end

  defp assert_close(actual, expected, atol, rtol \\ 2.0e-2) do
    a = actual |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.as_type(:f32)
    e = expected |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.as_type(:f32)
    assert Nx.shape(a) == Nx.shape(e)

    if Nx.size(a) > 0 do
      diff = Nx.subtract(a, e) |> Nx.abs()
      bound = Nx.max(Nx.tensor(atol, type: :f32), Nx.multiply(Nx.abs(e), rtol))
      worst_excess = Nx.subtract(diff, bound) |> Nx.reduce_max() |> Nx.to_number()

      assert worst_excess <= 0.0,
             "diff exceeded max(#{atol}, #{rtol} * |ref|) by #{worst_excess} " <>
               "(max_abs=#{Nx.reduce_max(diff) |> Nx.to_number()})"
    end
  end

  defp dtype_tols(:f32), do: {2.0e-4, 1.0e-3}
  defp dtype_tols(:f16), do: {8.0e-3, 1.5e-2}
  defp dtype_tols(:bf16), do: {4.0e-2, 3.0e-2}

  defp to_gpu(term) do
    Nx.Defn.Composite.traverse(term, fn t ->
      Nx.backend_copy(t, {Backend, device: :gpu})
    end)
  end

  defp to_cpu_dfm(term) do
    Nx.Defn.Composite.traverse(term, fn t ->
      Nx.backend_copy(t, {Backend, device: :cpu})
    end)
  end

  defp dirty_gpu_pool!(bytes_hint \\ 262_144) do
    count = max(1024, div(bytes_hint, 4))
    junk = Nx.broadcast(Nx.tensor(999.25, type: :f32), {count})

    for _ <- 1..4 do
      g = Nx.backend_copy(junk, {Backend, device: :gpu})
      %Nx.Tensor{data: %Backend{ref: ref}} = g
      GPU.deallocate(ref)
    end
  end

  describe "argument and shape validation" do
    test "rejects unknown options, bad types, bad ranks, and mismatched shapes" do
      w3 = rand_tensor(1, {4, 16, 64}, :f32)
      qw3 = Quantization.quantize(w3, bits: 4, group_size: 64, mode: :affine)
      qw2 = Quantization.quantize(rand_tensor(2, {16, 64}, :f32), bits: 4, group_size: 64)
      x = rand_tensor(3, {3, 64}, :f32)
      rhs = Nx.tensor([[0, 1], [2, 3], [1, 0]], type: :s32)

      assert_raise ArgumentError, ~r/unknown keys/, fn ->
        Quantization.gather_matmul(x, qw3, rhs, unknown_opt: true)
      end

      assert_raise ArgumentError, ~r/:sorted_indices/, fn ->
        Quantization.gather_matmul(x, qw3, rhs, sorted_indices: :yes)
      end

      assert_raise ArgumentError, ~r/:lhs_indices/, fn ->
        Quantization.gather_matmul(x, qw3, rhs, lhs_indices: [0, 1])
      end

      assert_raise ArgumentError, ~r/rank-3 QuantizedWeight/, fn ->
        Quantization.gather_matmul(x, qw2, rhs)
      end

      assert_raise ArgumentError, ~r/activation of type/, fn ->
        Quantization.gather_matmul(Nx.iota({3, 64}, type: :s32), qw3, rhs)
      end

      assert_raise ArgumentError, ~r/integer rhs_indices/, fn ->
        Quantization.gather_matmul(x, qw3, Nx.as_type(rhs, :f32))
      end

      assert_raise ArgumentError, ~r/integer lhs_indices/, fn ->
        Quantization.gather_matmul(x, qw3, rhs, lhs_indices: Nx.as_type(rhs, :f32))
      end

      assert_raise ArgumentError, ~r/inner dimension mismatch/, fn ->
        Quantization.gather_matmul(rand_tensor(4, {3, 32}, :f32), qw3, rhs)
      end

      assert_raise ArgumentError, ~r/batch dimension mismatch/, fn ->
        Quantization.gather_matmul(rand_tensor(5, {4, 64}, :f32), qw3, rhs)
      end

      assert_raise ArgumentError, ~r/batch dimension mismatch/, fn ->
        Quantization.gather_matmul(rand_tensor(6, {3, 5, 64}, :f32), qw3, rhs)
      end

      assert_raise ArgumentError, ~r/rank >= 2/, fn ->
        Quantization.gather_matmul(
          rand_tensor(7, {64}, :f32),
          qw3,
          Nx.tensor([0, 1], type: :s32),
          lhs_indices: Nx.tensor([0, 0], type: :s32)
        )
      end

      assert_raise ArgumentError, ~r/cannot broadcast lhs_indices/, fn ->
        Quantization.gather_matmul(
          x,
          qw3,
          rhs,
          lhs_indices: Nx.tensor([[0, 1, 2], [0, 1, 2], [0, 1, 2]], type: :s32)
        )
      end
    end
  end

  describe "Pure-Nx fallback (Nx.BinaryBackend and Nx.Defn.Evaluator)" do
    test "matches manual dequantize + per-pair dot across broadcast, per-expert, lhs_indices, and OOB" do
      e = 5
      n = 13
      k = 64
      w = rand_tensor(10, {e, n, k}, :f32)
      qw = Quantization.quantize(w, bits: 4, group_size: 32, mode: :affine)
      w_deq = Quantization.dequantize(qw)

      # Broadcast x {M, K} with rhs {M, T} containing OOB -1 and E
      x = rand_tensor(11, {3, k}, :f32)
      rhs = Nx.tensor([[0, -1, 4], [5, 2, 1], [-99, 3, 2]], type: :s32)

      eager_out = Quantization.gather_matmul(x, qw, rhs)
      eval_fn = Nx.Defn.jit(&MoeOps.gather_unsorted/3, compiler: Nx.Defn.Evaluator)
      eval_out = eval_fn.(x, qw, rhs)

      assert Nx.shape(eager_out) == {3, 3, n}
      assert_close(eager_out, eval_out, 1.0e-5, 1.0e-5)

      for m <- 0..2, t <- 0..2 do
        e_id = rhs[m][t] |> Nx.to_number()
        got = eager_out[m][t]

        if e_id < 0 or e_id >= e do
          assert_close(got, Nx.broadcast(0.0, {n}), 0.0, 0.0)
        else
          expected = Nx.dot(x[m], [0], w_deq[e_id], [1])
          assert_close(got, expected, 1.0e-4, 1.0e-4)
        end
      end

      # Explicit lhs_indices with broadcasting {3, 1} x {3, 2} and OOB lhs index
      lhs_idx = Nx.tensor([[2], [-1], [3]], type: :s32)
      rhs2 = Nx.tensor([[1, 4], [0, 2], [3, 0]], type: :s32)
      out_lhs = Quantization.gather_matmul(x, qw, rhs2, lhs_indices: lhs_idx)
      assert Nx.shape(out_lhs) == {3, 2, n}
      # Row 0 valid (lhs=2), rows 1 and 2 OOB (lhs=-1 and lhs=3 == m_lhs)
      assert_close(out_lhs[0][0], Nx.dot(x[2], [0], w_deq[1], [1]), 1.0e-4, 1.0e-4)
      assert_close(out_lhs[0][1], Nx.dot(x[2], [0], w_deq[4], [1]), 1.0e-4, 1.0e-4)
      assert_close(out_lhs[1], Nx.broadcast(0.0, {2, n}), 0.0, 0.0)
      assert_close(out_lhs[2], Nx.broadcast(0.0, {2, n}), 0.0, 0.0)
    end
  end

  describe "CPU native parallel gather_matmul" do
    test "matches BinaryBackend across W4/W8, group_size 32/64/128, affine/symmetric, f16/bf16/f32, decode and prefill" do
      cases = [
        {4, 32, :affine, :f16, 4, 1, 4, 19, 64, false},
        {4, 64, :affine, :bf16, 8, 4, 4, 65, 128, false},
        {4, 128, :symmetric, :f32, 6, 2, 4, 17, 128, false},
        {8, 32, :affine, :f16, 5, 3, 3, 23, 64, false},
        {8, 64, :symmetric, :bf16, 8, 2, 4, 35, 128, false},
        {8, 128, :affine, :f32, 4, 1, 4, 9, 128, false},
        # Prefill / grouped regime (pairs > 32, exercises parallel expert & smmla/sdot paths)
        {4, 64, :affine, :bf16, 16, 16, 4, 71, 128, false},
        {4, 64, :affine, :f16, 24, 12, 4, 65, 128, true},
        {8, 32, :symmetric, :bf16, 8, 16, 4, 37, 96, false},
        {4, 32, :affine, :f32, 8, 20, 4, 19, 64, true}
      ]

      for {bits, gs, mode, dt, e, m, t, n, k, sorted?} <- cases do
        seed = bits * 1000 + gs * 10 + m + n
        w = rand_tensor(seed, {e, n, k}, dt)
        qw = Quantization.quantize(w, bits: bits, group_size: gs, mode: mode)
        x = rand_tensor(seed + 1, {m, k}, dt)
        raw_idx = rand_indices(seed + 2, {m, t}, e, :s32)

        rhs =
          if sorted? do
            raw_idx |> Nx.reshape({m * t}) |> Nx.sort() |> Nx.reshape({m, t})
          else
            raw_idx
          end

        ref = Quantization.gather_matmul(x, qw, rhs, sorted_indices: sorted?)

        fun = if sorted?, do: &MoeOps.gather_sorted/3, else: &MoeOps.gather_unsorted/3
        jit_cpu = DarkFlameMaster.jit(fun, device: :cpu)
        got = jit_cpu.(x, qw, rhs)

        {atol, rtol} = dtype_tols(dt)
        assert_close(got, ref, atol, rtol)
      end
    end

    test "supports broadcast {M, 1, K}, per-expert {M, T, K}, higher-rank {B, M, T, K}, scalar rhs, lhs_indices, and all integer index dtypes" do
      e = 6
      n = 19
      k = 64
      w = rand_tensor(201, {e, n, k}, :f32)
      qw = Quantization.quantize(w, bits: 4, group_size: 32, mode: :affine)
      jit_cpu = DarkFlameMaster.jit(&MoeOps.gather_unsorted/3, device: :cpu)
      jit_lhs = DarkFlameMaster.jit(&MoeOps.gather_with_lhs/4, device: :cpu)

      # {M, 1, K} broadcast
      x_b = rand_tensor(202, {4, 1, k}, :f32)
      rhs_b = rand_indices(203, {4, 3}, e, :s32)
      assert_close(jit_cpu.(x_b, qw, rhs_b), Quantization.gather_matmul(x_b, qw, rhs_b), 2.0e-4)

      # {M, T, K} per-expert
      x_p = rand_tensor(204, {4, 3, k}, :f32)
      assert_close(jit_cpu.(x_p, qw, rhs_b), Quantization.gather_matmul(x_p, qw, rhs_b), 2.0e-4)

      # {B, M, T, K} higher-rank batch
      x_4d = rand_tensor(205, {2, 3, 4, k}, :f32)
      rhs_3d = rand_indices(206, {2, 3, 4}, e, :s32)

      assert_close(
        jit_cpu.(x_4d, qw, rhs_3d),
        Quantization.gather_matmul(x_4d, qw, rhs_3d),
        2.0e-4
      )

      # {K} with scalar {} rhs_indices
      x_1d = rand_tensor(207, {k}, :f32)
      rhs_0d = Nx.tensor(4, type: :s32)

      assert_close(
        jit_cpu.(x_1d, qw, rhs_0d),
        Quantization.gather_matmul(x_1d, qw, rhs_0d),
        2.0e-4
      )

      # Explicit lhs_indices with broadcast {4, 1} x {4, 3}
      x_2d = rand_tensor(208, {5, k}, :f32)
      lhs_b = Nx.tensor([[4], [0], [2], [1]], type: :s32)

      assert_close(
        jit_lhs.(x_2d, qw, rhs_b, lhs_b),
        Quantization.gather_matmul(x_2d, qw, rhs_b, lhs_indices: lhs_b),
        2.0e-4
      )

      # All integer index dtypes
      x_idx = rand_tensor(209, {3, k}, :f32)

      for idx_type <- [:s8, :s16, :s32, :s64, :u8, :u16, :u32, :u64] do
        r_t = rand_indices(210, {3, 4}, e, idx_type)
        assert_close(jit_cpu.(x_idx, qw, r_t), Quantization.gather_matmul(x_idx, qw, r_t), 2.0e-4)
      end
    end

    test "OOB sentinels, corrupted sorted_indices, extreme activations, and zero-size dims on CPU" do
      e = 6
      n = 19
      k = 64
      w = rand_tensor(301, {e, n, k}, :bf16)
      qw = Quantization.quantize(w, bits: 4, group_size: 64, mode: :affine)
      jit_u = DarkFlameMaster.jit(&MoeOps.gather_unsorted/3, device: :cpu)
      jit_s = DarkFlameMaster.jit(&MoeOps.gather_sorted/3, device: :cpu)
      jit_ls = DarkFlameMaster.jit(&MoeOps.gather_with_lhs_sorted/4, device: :cpu)

      # Decode OOB sentinels in rhs + lhs (incl. INT32_MIN / INT32_MAX / UINT64_MAX)
      x_dec = rand_tensor(302, {4, k}, :bf16)

      rhs_oob =
        Nx.tensor(
          [[-1, 0, 6, 100], [-2_147_483_648, 2, 2_147_483_647, -999]],
          type: :s32
        )

      lhs_oob = Nx.tensor([[0, 1, 2, 3], [-1, 2, 4, 999]], type: :s32)

      assert_close(
        jit_ls.(x_dec, qw, rhs_oob, lhs_oob),
        Quantization.gather_matmul(x_dec, qw, rhs_oob,
          lhs_indices: lhs_oob,
          sorted_indices: true
        ),
        4.0e-2,
        3.0e-2
      )

      # u64 > INT64_MAX sentinel must be treated as OOB -> exact 0.0
      rhs_u64 = Nx.tensor([[0, 18_446_744_073_709_551_615, 6, 3]], type: :u64)
      x_1 = rand_tensor(303, {1, k}, :bf16)
      out_u64 = jit_u.(x_1, qw, rhs_u64)
      ref_u64 = Quantization.gather_matmul(x_1, qw, rhs_u64)
      assert_close(out_u64, ref_u64, 4.0e-2, 3.0e-2)
      assert_close(out_u64[0][1], Nx.broadcast(0.0, {n}), 0.0, 0.0)
      assert_close(out_u64[0][2], Nx.broadcast(0.0, {n}), 0.0, 0.0)

      # Prefill corrupted/unsorted input with sorted_indices: true (pairs = 96)
      x_pre = rand_tensor(304, {24, k}, :bf16)

      corrupted_list =
        for i <- 0..95 do
          case rem(i, 7) do
            0 -> -1
            1 -> e
            2 -> -999
            3 -> e + 50
            _ -> rem(i * 5 + 3, e)
          end
        end

      rhs_corrupt = Nx.tensor(corrupted_list, type: :s32) |> Nx.reshape({24, 4})

      assert_close(
        jit_s.(x_pre, qw, rhs_corrupt),
        Quantization.gather_matmul(x_pre, qw, rhs_corrupt, sorted_indices: true),
        4.0e-2,
        3.0e-2
      )

      # Extreme outlier / non-finite x triggers Q16 -> exact FP32 fallback cleanly
      x_spike =
        x_1
        |> Nx.as_type(:f32)
        |> Nx.put_slice([0, 0], Nx.tensor([[15_000.0]], type: :f32))
        |> Nx.as_type(:bf16)

      rhs_ok = Nx.tensor([[0, 1, 2, 3]], type: :s32)

      assert_close(
        jit_u.(x_spike, qw, rhs_ok),
        Quantization.gather_matmul(x_spike, qw, rhs_ok),
        5.0e-1,
        3.0e-2
      )

      # Zero-size dims: M=0, T=0, E=0, N=0, K=0
      assert Nx.shape(
               jit_u.(
                 Nx.broadcast(0.0, {0, k}) |> Nx.as_type(:bf16),
                 qw,
                 Nx.iota({0, 4}, type: :s32)
               )
             ) ==
               {0, 4, n}

      assert Nx.shape(jit_u.(x_1, qw, Nx.iota({1, 0}, type: :s32))) == {1, 0, n}

      qw_e0 =
        Quantization.new(
          Nx.iota({0, n, div(k, 8)}, type: :u32),
          Nx.broadcast(Nx.tensor(1.0, type: :bf16), {0, n, div(k, 64)}),
          Nx.broadcast(Nx.tensor(0.0, type: :bf16), {0, n, div(k, 64)}),
          bits: 4,
          group_size: 64,
          mode: :affine
        )

      out_e0 = jit_u.(x_1, qw_e0, rhs_ok)
      assert Nx.shape(out_e0) == {1, 4, n}
      assert_close(out_e0, Nx.broadcast(0.0, {1, 4, n}), 0.0, 0.0)

      qw_n0 =
        Quantization.new(
          Nx.iota({e, 0, div(k, 8)}, type: :u32),
          Nx.broadcast(Nx.tensor(1.0, type: :bf16), {e, 0, div(k, 64)}),
          Nx.broadcast(Nx.tensor(0.0, type: :bf16), {e, 0, div(k, 64)}),
          bits: 4,
          group_size: 64,
          mode: :affine
        )

      assert Nx.shape(jit_u.(x_1, qw_n0, rhs_ok)) == {1, 4, 0}

      qw_k0 =
        Quantization.new(
          Nx.iota({e, n, 0}, type: :u32),
          Nx.broadcast(Nx.tensor(1.0, type: :bf16), {e, n, 0}),
          Nx.broadcast(Nx.tensor(0.0, type: :bf16), {e, n, 0}),
          bits: 4,
          group_size: 64,
          mode: :affine
        )

      out_k0 = jit_u.(Nx.broadcast(Nx.tensor(0.0, type: :bf16), {1, 0}), qw_k0, rhs_ok)
      assert Nx.shape(out_k0) == {1, 4, n}
      assert_close(out_k0, Nx.broadcast(0.0, {1, 4, n}), 0.0, 0.0)
    end

    test "dynamic symbolic M compiles once and crosses decode/prefill on CPU, and eager Backend works" do
      e = 8
      n = 32
      k = 64
      w = rand_tensor(401, {e, n, k}, :f16)
      qw = Quantization.quantize(w, bits: 4, group_size: 64, mode: :affine)

      tmp_dir =
        Path.join(System.tmp_dir!(), "dfm_moe_dyn_cpu_#{System.unique_integer([:positive])}")

      try do
        jit_dyn =
          DarkFlameMaster.jit(&MoeOps.gather_unsorted/3,
            device: :cpu,
            cache_dir: tmp_dir,
            dynamic: [{0, 0, :m}, {2, 0, :m}]
          )

        for m <- [1, 4, 16, 24, 2] do
          x = rand_tensor(410 + m, {m, k}, :f16)
          rhs = rand_indices(420 + m, {m, 4}, e, :s32)
          got = jit_dyn.(x, qw, rhs)
          ref = Quantization.gather_matmul(x, qw, rhs)
          assert_close(got, ref, 8.0e-3, 1.5e-2)
        end

        libs = Path.wildcard(Path.join(tmp_dir, "**/*.{dylib,so}"))
        assert length(libs) == 1
      after
        File.rm_rf!(tmp_dir)
      end

      # Eager DarkFlameMaster.Backend CPU execution (with and without lhs_indices)
      x_e = rand_tensor(450, {3, k}, :f16)
      rhs_e = rand_indices(451, {3, 4}, e, :s32)
      lhs_e = Nx.tensor([[2], [0], [1]], type: :s32)

      got_eager = Quantization.gather_matmul(to_cpu_dfm(x_e), to_cpu_dfm(qw), to_cpu_dfm(rhs_e))
      assert %Backend{device: :cpu} = got_eager.data
      assert_close(got_eager, Quantization.gather_matmul(x_e, qw, rhs_e), 8.0e-3, 1.5e-2)

      got_eager_lhs =
        Quantization.gather_matmul(to_cpu_dfm(x_e), to_cpu_dfm(qw), to_cpu_dfm(rhs_e),
          lhs_indices: to_cpu_dfm(lhs_e)
        )

      assert %Backend{device: :cpu} = got_eager_lhs.data

      assert_close(
        got_eager_lhs,
        Quantization.gather_matmul(x_e, qw, rhs_e, lhs_indices: lhs_e),
        8.0e-3,
        1.5e-2
      )
    end

    test "compiles as a standalone zero-Modular-runtime CPU shared library" do
      e = 8
      n = 32
      k = 64
      xt = DarkFlameMaster.dyn({:m, k}, :bf16)
      rt = DarkFlameMaster.dyn({:m, 4}, :s32)

      qw_tmpl =
        Quantization.new(
          Nx.template({e, n, div(k, 8)}, :u32),
          Nx.template({e, n, div(k, 64)}, :bf16),
          Nx.template({e, n, div(k, 64)}, :bf16),
          bits: 4,
          group_size: 64,
          mode: :affine
        )

      {graph, _schema} =
        Dynamic.build_graph(&MoeOps.gather_unsorted/3, [xt, qw_tmpl, rt], device: :cpu)

      source = Codegen.generate(graph, device: :cpu)
      refute source =~ "unsafe_leak"
      assert source =~ "_DfmCpuBuf["
      assert source =~ "_dfm_cpu_gather_quant_matmul["

      tmp_dir =
        Path.join(System.tmp_dir!(), "dfm_moe_standalone_#{System.unique_integer([:positive])}")

      try do
        {:ok, build} =
          Toolchain.compile_shared_lib(source,
            device: :cpu,
            cache_dir: tmp_dir,
            standalone_cpu: true
          )

        assert File.regular?(build.path)
        assert build.standalone == true
        assert Toolchain.standalone_shared_lib?(build.path)

        if :os.type() == {:unix, :darwin} do
          {otool_out, 0} = System.cmd("otool", ["-L", build.path], stderr_to_stdout: true)
          refute otool_out =~ "KGEN"
          refute otool_out =~ "AsyncRT"
        end
      after
        File.rm_rf!(tmp_dir)
      end
    end
  end

  describe "GPU multi-regime gather_matmul" do
    @describetag :gpu

    test "matches BinaryBackend across W4/W8, group_size 32/64/128, affine/symmetric, f16/bf16/f32, decode and prefill (MMA and portable)" do
      has_metal4_mma? = DarkFlameMaster.Toolchain.apple_metal4_mma_gpu?()

      cases =
        [
          # Decode regime (pairs <= 64)
          {4, 32, :affine, :f16, 8, 1, 8, 65, 128, false, has_metal4_mma?},
          {4, 64, :affine, :bf16, 16, 4, 8, 131, 128, false, has_metal4_mma?},
          {4, 128, :symmetric, :f32, 8, 2, 8, 17, 128, false, false},
          {8, 32, :affine, :f16, 6, 3, 4, 23, 64, false, false},
          {8, 64, :symmetric, :bf16, 8, 4, 8, 71, 128, false, false},
          {8, 128, :affine, :f32, 4, 2, 4, 19, 128, false, false},
          # Prefill regime (pairs > 64) - Metal 4 MMA when supported plus portable path
          {4, 32, :affine, :f16, 16, 16, 8, 71, 96, false, has_metal4_mma?},
          {4, 64, :affine, :bf16, 16, 16, 8, 131, 128, false, has_metal4_mma?},
          {4, 64, :affine, :bf16, 16, 16, 8, 131, 128, true, has_metal4_mma?},
          {4, 128, :symmetric, :f16, 12, 16, 8, 65, 256, false, has_metal4_mma?},
          {4, 64, :affine, :bf16, 16, 16, 8, 131, 128, false, false},
          {4, 64, :affine, :bf16, 16, 16, 8, 131, 128, true, false},
          {4, 64, :affine, :f32, 8, 16, 8, 19, 128, false, false},
          {8, 64, :affine, :bf16, 8, 16, 8, 71, 128, false, false},
          {8, 32, :symmetric, :f16, 8, 16, 8, 35, 64, true, false}
        ]
        |> Enum.uniq()

      for {bits, gs, mode, dt, e, m, t, n, k, sorted?, mma?} <- cases do
        seed = bits * 10_000 + gs * 100 + m + n + if(mma?, do: 1, else: 0)
        w = rand_tensor(seed, {e, n, k}, dt)
        qw = Quantization.quantize(w, bits: bits, group_size: gs, mode: mode)
        x = rand_tensor(seed + 1, {m, k}, dt)
        raw_idx = rand_indices(seed + 2, {m, t}, e, :s32)

        rhs =
          if sorted? do
            raw_idx |> Nx.reshape({m * t}) |> Nx.sort() |> Nx.reshape({m, t})
          else
            raw_idx
          end

        ref = Quantization.gather_matmul(x, qw, rhs, sorted_indices: sorted?)
        fun = if sorted?, do: &MoeOps.gather_sorted/3, else: &MoeOps.gather_unsorted/3
        jit_gpu = DarkFlameMaster.jit(fun, device: :gpu, apple_metal4_mma: mma?)
        got = jit_gpu.(x, qw, rhs)

        {atol, rtol} = dtype_tols(dt)
        assert_close(got, ref, atol, rtol)
      end
    end

    test "supports broadcast {M, 1, K}, per-expert {M, T, K}, higher-rank {B, M, T, K}, explicit lhs_indices, skewed routing, and E > 512 multi-CTA partition" do
      e = 8
      n = 67
      k = 128
      w = rand_tensor(501, {e, n, k}, :bf16)
      qw = Quantization.quantize(w, bits: 4, group_size: 64, mode: :affine)
      jit_u = DarkFlameMaster.jit(&MoeOps.gather_unsorted/3, device: :gpu)
      jit_lhs = DarkFlameMaster.jit(&MoeOps.gather_with_lhs/4, device: :gpu)
      jit_lhs_s = DarkFlameMaster.jit(&MoeOps.gather_with_lhs_sorted/4, device: :gpu)

      # Broadcast {M, 1, K} in prefill
      x_b = rand_tensor(502, {16, 1, k}, :bf16)
      rhs_b = rand_indices(503, {16, 8}, e, :s32)

      assert_close(
        jit_u.(x_b, qw, rhs_b),
        Quantization.gather_matmul(x_b, qw, rhs_b),
        4.0e-2,
        3.0e-2
      )

      # Per-expert {M, T, K} in prefill
      x_p = rand_tensor(504, {16, 8, k}, :bf16)

      assert_close(
        jit_u.(x_p, qw, rhs_b),
        Quantization.gather_matmul(x_p, qw, rhs_b),
        4.0e-2,
        3.0e-2
      )

      # Higher-rank {B, M, T, K}
      x_4d = rand_tensor(505, {2, 8, 8, k}, :bf16)
      rhs_3d = rand_indices(506, {2, 8, 8}, e, :s32)

      assert_close(
        jit_u.(x_4d, qw, rhs_3d),
        Quantization.gather_matmul(x_4d, qw, rhs_3d),
        4.0e-2,
        3.0e-2
      )

      # Explicit lhs_indices (sorted dispatch pattern + broadcast {16, 1} x {16, 8})
      x_2d = rand_tensor(507, {16, k}, :bf16)
      lhs_b = Nx.iota({16, 1}, type: :s32)

      assert_close(
        jit_lhs.(x_2d, qw, rhs_b, lhs_b),
        Quantization.gather_matmul(x_2d, qw, rhs_b, lhs_indices: lhs_b),
        4.0e-2,
        3.0e-2
      )

      flat_rhs = Nx.reshape(rhs_b, {128})
      order = Nx.argsort(flat_rhs)
      sorted_rhs = Nx.take(flat_rhs, order)
      sorted_lhs = Nx.quotient(order, 8)

      assert_close(
        jit_lhs_s.(x_2d, qw, sorted_rhs, sorted_lhs),
        Quantization.gather_matmul(x_2d, qw, sorted_rhs,
          lhs_indices: sorted_lhs,
          sorted_indices: true
        ),
        4.0e-2,
        3.0e-2
      )

      # Skewed routing: all 192 pairs routed to a single expert (exercises m_splits > 1 and count > 64)
      x_sk = rand_tensor(508, {24, k}, :bf16)
      rhs_sk = Nx.broadcast(Nx.tensor(3, type: :s32), {24, 8})

      assert_close(
        jit_u.(x_sk, qw, rhs_sk),
        Quantization.gather_matmul(x_sk, qw, rhs_sk),
        4.0e-2,
        3.0e-2
      )

      # Large E > 512 exercising multi-CTA global histogram + scan + scatter (pairs = 320 > 256)
      e_big = 520
      w_big = rand_tensor(509, {e_big, 16, 64}, :f16)
      qw_big = Quantization.quantize(w_big, bits: 4, group_size: 64, mode: :affine)
      x_big = rand_tensor(510, {40, 64}, :f16)
      rhs_big = rand_indices(511, {40, 8}, e_big, :s32)

      assert_close(
        jit_u.(x_big, qw_big, rhs_big),
        Quantization.gather_matmul(x_big, qw_big, rhs_big),
        8.0e-3,
        1.5e-2
      )
    end

    test "OOB sentinels and corrupted sorted_indices write exact 0.0 even with pre-dirtied pooled VRAM" do
      e = 8
      n = 71
      k = 128
      w = rand_tensor(601, {e, n, k}, :bf16)
      qw = Quantization.quantize(w, bits: 4, group_size: 64, mode: :affine)

      mma_modes =
        if DarkFlameMaster.Toolchain.apple_metal4_mma_gpu?(), do: [true, false], else: [false]

      for mma? <- mma_modes do
        jit_u =
          DarkFlameMaster.jit(&MoeOps.gather_unsorted/3, device: :gpu, apple_metal4_mma: mma?)

        jit_s = DarkFlameMaster.jit(&MoeOps.gather_sorted/3, device: :gpu, apple_metal4_mma: mma?)

        jit_ls =
          DarkFlameMaster.jit(&MoeOps.gather_with_lhs_sorted/4,
            device: :gpu,
            apple_metal4_mma: mma?
          )

        # 1. Decode OOB (pairs = 16 <= 64)
        dirty_gpu_pool!()
        x_dec = rand_tensor(602, {4, k}, :bf16)

        rhs_dec =
          Nx.tensor(
            [
              [-1, 0, e, -999],
              [-2_147_483_648, 3, 2_147_483_647, e + 100],
              [1, -1, 5, 7],
              [e, e + 1, -5, -1]
            ],
            type: :s32
          )

        lhs_dec =
          Nx.tensor(
            [
              [0, 1, 2, 3],
              [0, -1, 2, 3],
              [4, 0, 999, 2],
              [0, 1, 2, 3]
            ],
            type: :s32
          )

        got_dec = jit_ls.(x_dec, qw, rhs_dec, lhs_dec)

        ref_dec =
          Quantization.gather_matmul(x_dec, qw, rhs_dec,
            lhs_indices: lhs_dec,
            sorted_indices: true
          )

        assert_close(got_dec, ref_dec, 4.0e-2, 3.0e-2)
        # Spot-check exact 0.0 on OOB entries (no pooled VRAM garbage)
        assert_close(got_dec[0][0], Nx.broadcast(0.0, {n}), 0.0, 0.0)
        assert_close(got_dec[1][1], Nx.broadcast(0.0, {n}), 0.0, 0.0)
        assert_close(got_dec[2][0], Nx.broadcast(0.0, {n}), 0.0, 0.0)
        assert_close(got_dec[2][2], Nx.broadcast(0.0, {n}), 0.0, 0.0)

        # 2. Prefill OOB unsorted (pairs = 128 > 64)
        dirty_gpu_pool!(524_288)
        x_pre = rand_tensor(603, {16, k}, :bf16)

        oob_list =
          for i <- 0..127 do
            case rem(i, 9) do
              0 -> -1
              1 -> e
              2 -> -999
              3 -> e + 100
              4 -> -2_147_483_648
              5 -> 2_147_483_647
              _ -> rem(i * 3 + 1, e)
            end
          end

        rhs_pre = Nx.tensor(oob_list, type: :s32) |> Nx.reshape({16, 8})
        got_pre = jit_u.(x_pre, qw, rhs_pre)
        ref_pre = Quantization.gather_matmul(x_pre, qw, rhs_pre)
        assert_close(got_pre, ref_pre, 4.0e-2, 3.0e-2)

        # 3. Prefill sorted with -1 prefix and >= E suffix + OOB lhs_indices
        dirty_gpu_pool!(524_288)

        sorted_rhs_list =
          List.duplicate(-1, 12) ++ Enum.map(0..103, &div(&1, 13)) ++ List.duplicate(e + 5, 12)

        rhs_s_oob = Nx.tensor(sorted_rhs_list, type: :s32) |> Nx.reshape({16, 8})

        lhs_s_oob =
          for i <- 0..127 do
            if rem(i, 11) == 0, do: -1, else: rem(i, 16)
          end
          |> Nx.tensor(type: :s32)
          |> Nx.reshape({16, 8})

        got_s_oob = jit_ls.(x_pre, qw, rhs_s_oob, lhs_s_oob)

        ref_s_oob =
          Quantization.gather_matmul(x_pre, qw, rhs_s_oob,
            lhs_indices: lhs_s_oob,
            sorted_indices: true
          )

        assert_close(got_s_oob, ref_s_oob, 4.0e-2, 3.0e-2)
        # Verify prefix and suffix OOB are exact 0.0
        assert_close(got_s_oob[0][0], Nx.broadcast(0.0, {n}), 0.0, 0.0)
        assert_close(got_s_oob[15][7], Nx.broadcast(0.0, {n}), 0.0, 0.0)

        # 4. Corrupted / unsorted input passed with sorted_indices: true (pairs = 128)
        dirty_gpu_pool!(524_288)
        got_corrupt = jit_s.(x_pre, qw, rhs_pre)
        ref_corrupt = Quantization.gather_matmul(x_pre, qw, rhs_pre, sorted_indices: true)
        assert_close(got_corrupt, ref_corrupt, 4.0e-2, 3.0e-2)

        # 5. All-OOB tensor (every single entry is -1)
        dirty_gpu_pool!(524_288)
        rhs_all_neg = Nx.broadcast(Nx.tensor(-1, type: :s32), {16, 8})
        got_all_neg = jit_s.(x_pre, qw, rhs_all_neg)
        assert_close(got_all_neg, Nx.broadcast(0.0, {16, 8, n}), 0.0, 0.0)
      end

      # 6. u64 > INT64_MAX sentinel on GPU
      dirty_gpu_pool!()
      jit_u = DarkFlameMaster.jit(&MoeOps.gather_unsorted/3, device: :gpu)
      x_1 = rand_tensor(604, {1, k}, :bf16)
      rhs_u64 = Nx.tensor([[0, 18_446_744_073_709_551_615, e, 2]], type: :u64)
      got_u64 = jit_u.(x_1, qw, rhs_u64)
      assert_close(got_u64, Quantization.gather_matmul(x_1, qw, rhs_u64), 4.0e-2, 3.0e-2)
      assert_close(got_u64[0][1], Nx.broadcast(0.0, {n}), 0.0, 0.0)
      assert_close(got_u64[0][2], Nx.broadcast(0.0, {n}), 0.0, 0.0)
    end

    test "zero-size dims on GPU write exact 0.0 with pre-dirtied pooled VRAM" do
      e = 4
      n = 32
      k = 64
      w = rand_tensor(701, {e, n, k}, :f16)
      qw = Quantization.quantize(w, bits: 4, group_size: 64, mode: :affine)
      jit_u = DarkFlameMaster.jit(&MoeOps.gather_unsorted/3, device: :gpu)
      x_1 = rand_tensor(702, {1, k}, :f16)
      rhs_1 = Nx.tensor([[0, 1, 2, 3]], type: :s32)

      assert Nx.shape(
               jit_u.(
                 Nx.broadcast(Nx.tensor(0.0, type: :f16), {0, k}),
                 qw,
                 Nx.iota({0, 4}, type: :s32)
               )
             ) ==
               {0, 4, n}

      assert Nx.shape(jit_u.(x_1, qw, Nx.iota({1, 0}, type: :s32))) == {1, 0, n}

      # E == 0 with pairs > 0 and N > 0 must memset pooled VRAM to exact 0.0
      dirty_gpu_pool!()

      qw_e0 =
        Quantization.new(
          Nx.iota({0, n, div(k, 8)}, type: :u32),
          Nx.broadcast(Nx.tensor(1.0, type: :f16), {0, n, div(k, 64)}),
          Nx.broadcast(Nx.tensor(0.0, type: :f16), {0, n, div(k, 64)}),
          bits: 4,
          group_size: 64,
          mode: :affine
        )

      out_e0 = jit_u.(x_1, qw_e0, rhs_1)
      assert Nx.shape(out_e0) == {1, 4, n}
      assert_close(out_e0, Nx.broadcast(0.0, {1, 4, n}), 0.0, 0.0)

      # K == 0 with pairs > 0 and N > 0 must memset pooled VRAM to exact 0.0
      dirty_gpu_pool!()

      qw_k0 =
        Quantization.new(
          Nx.iota({e, n, 0}, type: :u32),
          Nx.broadcast(Nx.tensor(1.0, type: :f16), {e, n, 0}),
          Nx.broadcast(Nx.tensor(0.0, type: :f16), {e, n, 0}),
          bits: 4,
          group_size: 64,
          mode: :affine
        )

      out_k0 = jit_u.(Nx.broadcast(Nx.tensor(0.0, type: :f16), {1, 0}), qw_k0, rhs_1)
      assert Nx.shape(out_k0) == {1, 4, n}
      assert_close(out_k0, Nx.broadcast(0.0, {1, 4, n}), 0.0, 0.0)

      # N == 0
      qw_n0 =
        Quantization.new(
          Nx.iota({e, 0, div(k, 8)}, type: :u32),
          Nx.broadcast(Nx.tensor(1.0, type: :f16), {e, 0, div(k, 64)}),
          Nx.broadcast(Nx.tensor(0.0, type: :f16), {e, 0, div(k, 64)}),
          bits: 4,
          group_size: 64,
          mode: :affine
        )

      assert Nx.shape(jit_u.(x_1, qw_n0, rhs_1)) == {1, 4, 0}
    end

    test "dynamic symbolic M crosses decode and prefill in a single compiled GPU binary with zero recompiles and zero VRAM leaks" do
      e = 16
      n = 64
      k = 128
      w = rand_tensor(801, {e, n, k}, :bf16)
      qw = Quantization.quantize(w, bits: 4, group_size: 64, mode: :affine)
      qw_gpu = to_gpu(qw)

      tmp_dir =
        Path.join(System.tmp_dir!(), "dfm_moe_dyn_gpu_#{System.unique_integer([:positive])}")

      try do
        jit_dyn =
          DarkFlameMaster.jit(&MoeOps.gather_unsorted/3,
            device: :gpu,
            cache_dir: tmp_dir,
            dynamic: [{0, 0, :m}, {2, 0, :m}]
          )

        # Warm once, then snapshot live GPU allocations
        x_w = to_gpu(rand_tensor(802, {1, k}, :bf16))
        r_w = to_gpu(rand_indices(803, {1, 8}, e, :s32))
        y_w = jit_dyn.(x_w, qw_gpu, r_w)
        _ = Nx.backend_copy(y_w, Nx.BinaryBackend)
        GPU.free_pooled_memory(device_id: 0)
        libs_after_warm = Path.wildcard(Path.join(tmp_dir, "**/*.{dylib,so}")) |> Enum.sort()
        assert libs_after_warm != []

        for m <- [1, 4, 8, 16, 32, 64, 2] do
          x = rand_tensor(810 + m, {m, k}, :bf16)
          rhs = rand_indices(820 + m, {m, 8}, e, :s32)
          got = jit_dyn.(to_gpu(x), qw_gpu, to_gpu(rhs))
          ref = Quantization.gather_matmul(x, qw, rhs)
          assert_close(got, ref, 4.0e-2, 3.0e-2)
        end

        libs_after_sweep = Path.wildcard(Path.join(tmp_dir, "**/*.{dylib,so}")) |> Enum.sort()
        assert libs_after_sweep == libs_after_warm

        # Eager GPU DarkFlameMaster.Backend execution
        x_eg = rand_tensor(850, {4, k}, :bf16)
        r_eg = rand_indices(851, {4, 8}, e, :s32)
        got_eg = Quantization.gather_matmul(to_gpu(x_eg), qw_gpu, to_gpu(r_eg))
        assert %Backend{device: :gpu} = got_eg.data
        assert_close(got_eg, Quantization.gather_matmul(x_eg, qw, r_eg), 4.0e-2, 3.0e-2)

        # Repeated calls leak check (explicit dealloc of outputs, live_bytes must stay bounded)
        GPU.free_pooled_memory(device_id: 0)
        {:ok, stats_before} = GPU.memory_info(device_id: 0)

        for i <- 1..40 do
          m = if rem(i, 2) == 0, do: 1, else: 16
          xi = to_gpu(rand_tensor(860 + rem(i, 5), {m, k}, :bf16))
          ri = to_gpu(rand_indices(870 + rem(i, 5), {m, 8}, e, :s32))
          yi = jit_dyn.(xi, qw_gpu, ri)
          %Nx.Tensor{data: %Backend{ref: yr}} = yi
          %Nx.Tensor{data: %Backend{ref: xr}} = xi
          %Nx.Tensor{data: %Backend{ref: rr}} = ri
          GPU.deallocate(yr)
          GPU.deallocate(xr)
          GPU.deallocate(rr)
        end

        GPU.free_pooled_memory(device_id: 0)
        {:ok, stats_after} = GPU.memory_info(device_id: 0)
        assert stats_after.live_bytes <= stats_before.live_bytes
      after
        File.rm_rf!(tmp_dir)
      end
    end
  end

  defp fast_random_qw(seed, {e, n, k}, type, bits, gs, mode) do
    pack_factor = div(32, bits)
    k_words = div(k, pack_factor)
    num_groups = div(k, gs)
    {packed_bin, st1} = :rand.bytes_s(e * n * k_words * 4, :rand.seed_s(:exsss, seed))
    packed = Nx.from_binary(packed_bin, :u32) |> Nx.reshape({e, n, k_words})

    {sb_bin, _} = :rand.bytes_s(e * n * num_groups * 2, st1)
    u8s = Nx.from_binary(sb_bin, :u8) |> Nx.reshape({2, e, n, num_groups})
    # Zero-centered realistic 4-bit LLM weights: scales in [0.005, 0.025], biases ~ -half * scale
    half_q = Bitwise.bsl(1, bits - 1) - 0.5

    scales_f32 =
      u8s[0]
      |> Nx.as_type(:f32)
      |> Nx.multiply(0.02 / 255.0)
      |> Nx.add(0.005)

    scales = Nx.as_type(scales_f32, type)

    biases =
      if mode == :affine do
        jitter =
          u8s[1]
          |> Nx.as_type(:f32)
          |> Nx.multiply(0.02 / 255.0)
          |> Nx.subtract(0.01)

        scales_f32
        |> Nx.multiply(-half_q)
        |> Nx.add(jitter)
        |> Nx.as_type(type)
      else
        nil
      end

    Quantization.new(packed, scales, biases, bits: bits, group_size: gs, mode: mode)
  end

  defp qwen3_moe_block_fixture do
    e = 128
    top_k = 8
    hidden = 2048
    inter = 768

    w_router = rand_tensor(901, {e, hidden}, :bf16, 0.1)
    qw_gate = fast_random_qw(902, {e, inter, hidden}, :bf16, 4, 64, :affine)
    qw_up = fast_random_qw(903, {e, inter, hidden}, :bf16, 4, 64, :affine)
    qw_down = fast_random_qw(904, {e, hidden, inter}, :bf16, 4, 64, :affine)
    x1 = rand_tensor(905, {1, hidden}, :bf16, 0.5)
    x36 = rand_tensor(906, {36, hidden}, :bf16, 0.5)
    block_fn = fn x, wr, wg, wu, wd -> MoeOps.moe_block(x, wr, wg, wu, wd, top_k: top_k) end

    {w_router, qw_gate, qw_up, qw_down, x1, x36, block_fn}
  end

  describe "realistic Qwen3-30B-A3B-4bit 1-layer MoE block parity (E=128, top_k=8, hidden=2048, inter=768)" do
    @tag timeout: 300_000
    test "CPU matches Nx.BinaryBackend reference for decode (M=1) and grouped prefill (M=36)" do
      {w_router, qw_gate, qw_up, qw_down, x1, x36, block_fn} = qwen3_moe_block_fixture()

      eval_ref = Nx.Defn.jit(block_fn, compiler: Nx.Defn.Evaluator)
      cpu_dyn = DarkFlameMaster.jit(block_fn, device: :cpu, dynamic: [{0, 0, :m}])

      # M = 1 decode parity (pairs = 8 <= 192 -> decode GEMV regime)
      ref1 = eval_ref.(x1, w_router, qw_gate, qw_up, qw_down)
      cpu1 = cpu_dyn.(x1, w_router, qw_gate, qw_up, qw_down)
      assert_close(cpu1, ref1, 1.3e-1, 5.0e-2)

      # M = 36 prefill parity (pairs = 288 > 192 -> grouped prefill regime)
      cpu36 = cpu_dyn.(x36, w_router, qw_gate, qw_up, qw_down)

      ref36_mid =
        eval_ref.(Nx.slice_along_axis(x36, 17, 1, axis: 0), w_router, qw_gate, qw_up, qw_down)

      assert_close(Nx.slice_along_axis(cpu36, 17, 1, axis: 0), ref36_mid, 1.3e-1, 5.0e-2)
    end

    @tag :gpu
    @tag timeout: 300_000
    test "GPU matches Nx.BinaryBackend and CPU for decode (M=1) and grouped prefill (M=36)" do
      {w_router, qw_gate, qw_up, qw_down, x1, x36, block_fn} = qwen3_moe_block_fixture()

      eval_ref = Nx.Defn.jit(block_fn, compiler: Nx.Defn.Evaluator)
      cpu_dyn = DarkFlameMaster.jit(block_fn, device: :cpu, dynamic: [{0, 0, :m}])
      gpu_dyn = DarkFlameMaster.jit(block_fn, device: :gpu, dynamic: [{0, 0, :m}])

      ref1 = eval_ref.(x1, w_router, qw_gate, qw_up, qw_down)
      cpu36 = cpu_dyn.(x36, w_router, qw_gate, qw_up, qw_down)

      ref36_mid =
        eval_ref.(Nx.slice_along_axis(x36, 17, 1, axis: 0), w_router, qw_gate, qw_up, qw_down)

      wr_g = to_gpu(w_router)
      wg_g = to_gpu(qw_gate)
      wu_g = to_gpu(qw_up)
      wd_g = to_gpu(qw_down)

      gpu1 = gpu_dyn.(to_gpu(x1), wr_g, wg_g, wu_g, wd_g)
      assert_close(gpu1, ref1, 1.3e-1, 5.0e-2)

      gpu36 = gpu_dyn.(to_gpu(x36), wr_g, wg_g, wu_g, wd_g)
      assert_close(Nx.slice_along_axis(gpu36, 17, 1, axis: 0), ref36_mid, 1.3e-1, 5.0e-2)
      assert_close(gpu36, cpu36, 1.3e-1, 5.0e-2)
    end
  end
end
