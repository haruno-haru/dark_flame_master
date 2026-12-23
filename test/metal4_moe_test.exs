defmodule DarkFlameMaster.Metal4MoeTest do
  use ExUnit.Case, async: false

  alias DarkFlameMaster.{Backend, Donation, Dynamic, GPU, Metal4Plan, Quantization}

  defp metal4_enabled? do
    if System.get_env("DFM_REQUIRE_METAL4") == "1" do
      {:ok, _} = GPU.context()
      info = GPU.metal4_bridge_info()
      assert info.compiled == true and info.available == true and info.enabled == true
      assert info.context_ready == true
      true
    else
      Metal4Plan.bridge_enabled?()
    end
  end

  defp to_gpu(t) do
    Nx.backend_transfer(t, {Backend, device: :gpu})
  end

  defp to_host_f32(t) do
    t
    |> Nx.backend_copy(Nx.BinaryBackend)
    |> Nx.as_type(:f32)
    |> Nx.to_flat_list()
  end

  defp max_abs_diff(a, b) do
    al = to_host_f32(a)
    bl = to_host_f32(b)
    assert length(al) == length(bl)

    Enum.zip(al, bl)
    |> Enum.reduce(0.0, fn {x, y}, acc -> max(acc, abs(x - y)) end)
  end

  defp to_host_list(t) do
    t
    |> Nx.backend_copy(Nx.BinaryBackend)
    |> Nx.to_flat_list()
  end

  defp deterministic_tensor(shape, type, seed, scale) do
    n = Tuple.product(shape)

    vals =
      for i <- 0..(n - 1) do
        v = rem((i * 1103 + seed * 7919) * 37, 2003) - 1001
        v / 1001.0 * scale
      end

    Nx.tensor(vals, type: :f32, backend: Nx.BinaryBackend)
    |> Nx.reshape(shape)
    |> Nx.as_type(type)
  end

  defp tol_pair({:f, 32}), do: {1.0e-4, 1.0e-4}
  defp tol_pair({:f, 16}), do: {8.0e-3, 8.0e-3}
  defp tol_pair({:bf, 16}), do: {2.5e-2, 2.5e-2}

  defp assert_allclose(a, b, type, tol_override \\ nil) do
    al = to_host_f32(a)
    bl = to_host_f32(b)
    assert length(al) == length(bl)
    {atol, rtol} = tol_override || tol_pair(type)

    Enum.zip(al, bl)
    |> Enum.each(fn {x, y} ->
      if is_atom(x) or is_atom(y) do
        assert x == y
      else
        diff = abs(x - y)
        limit = atol + rtol * abs(y)

        assert diff <= limit,
               "mismatch #{x} vs #{y} (diff=#{diff}, limit=#{limit}, type=#{inspect(type)})"
      end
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

  defp compile_plan_kids(fun, templates) do
    {graph, _schema} = Dynamic.build_graph(fun, templates, device: :gpu)
    {:ok, plan} = Metal4Plan.compile(graph, staged_w4_ok: true, prefill_nax_ok: true)
    {:ok, bin, _scr} = Metal4Plan.encode(plan, {})
    plan_kernel_ids(bin)
  end

  describe "Metal 4 plan lowering for router GEMV/GEMM, top-k norm, and weighted combine" do
    test "lowers router bf16-to-f32 dot (eliminating weight cast), top-k (k <= 32), and weighted combine" do
      # Router M=1, N=256 (fused by Graph.Fuse.MatMul) -> BF16_GEMV_F32 (139) + TOP_K_NORM_F32 (136)
      router_fun = fn x, w ->
        logits = Nx.dot(x, [1], Nx.as_type(w, :f32), [1])
        {vals, idx} = Nx.top_k(logits, k: 8)
        m = Nx.reduce_max(vals, axes: [-1], keep_axes: true)
        e = Nx.exp(Nx.subtract(vals, m))
        probs = Nx.divide(e, Nx.sum(e, axes: [-1], keep_axes: true))
        {probs, idx}
      end

      kids_m1 =
        compile_plan_kids(router_fun, [
          Nx.template({1, 256}, :f32),
          Nx.template({256, 256}, :bf16)
        ])

      assert kids_m1 == [139, 136]

      # Prefill M=128 -> BF16_GEMM_F32 (140) + TOP_K_NORM_F32 (136)
      kids_m128 =
        compile_plan_kids(router_fun, [
          Nx.template({128, 256}, :bf16),
          Nx.template({256, 256}, :bf16)
        ])

      assert kids_m128 == [140, 136]

      # Large N=640 (> 512) weight cast eliminated by Metal4Plan peephole -> single BF16_GEMV_F32 (139)
      big_n_fun = fn x, w -> Nx.dot(x, [1], Nx.as_type(w, :f32), [1]) end

      kids_big_n =
        compile_plan_kids(big_n_fun, [
          Nx.template({1, 128}, :f32),
          Nx.template({640, 128}, :bf16)
        ])

      assert kids_big_n == [139]

      # Top-k with k=24 (> 16) lowers cleanly to TOP_K_NORM_BF16 (137)
      topk24_fun = fn x -> Nx.top_k(x, k: 24) end
      assert compile_plan_kids(topk24_fun, [Nx.template({4, 300}, :bf16)]) == [137]

      # Weighted combine with donated residual lowers to WEIGHTED_COMBINE_BF16 (141) with donation
      wc_fun = fn x, w, r ->
        summed = Nx.sum(Nx.multiply(Nx.as_type(x, :f32), Nx.new_axis(w, -1)), axes: [1])
        Nx.as_type(Nx.add(summed, Nx.as_type(r, :f32)), :bf16)
      end

      wc_templates = [
        Nx.template({4, 8, 64}, :bf16),
        Nx.template({4, 8}, :f32),
        Nx.donatable(Nx.template({4, 64}, :bf16))
      ]

      {wc_graph, _} = Dynamic.build_graph(wc_fun, wc_templates, device: :gpu)
      assert Donation.plan(wc_graph) == [2]
      assert compile_plan_kids(wc_fun, wc_templates) == [141]

      # Dynamic > INT32_MAX dims on TOP_K_NORM (rows) and WEIGHTED_COMBINE (m_outer, k, d)
      # decline Metal 4 encoding with :unsupported instead of tripping validator BOUNDS
      over_i32 = 2_147_483_648

      {tk_dyn_g, _} =
        Dynamic.build_graph(
          fn x -> Nx.top_k(x, k: 4) end,
          [DarkFlameMaster.dyn({:r, 32}, :f32)],
          device: :gpu
        )

      {:ok, tk_dyn_plan} = Metal4Plan.compile(tk_dyn_g)
      assert :unsupported == Metal4Plan.encode(tk_dyn_plan, {over_i32})

      {wc_dyn_g, _} =
        Dynamic.build_graph(
          fn x, w -> Nx.sum(Nx.multiply(Nx.as_type(x, :f32), Nx.new_axis(w, -1)), axes: [1]) end,
          [
            DarkFlameMaster.dyn({:m, :k, :d}, :bf16),
            DarkFlameMaster.dyn({:m, :k}, :f32)
          ],
          device: :gpu
        )

      {:ok, wc_dyn_plan} = Metal4Plan.compile(wc_dyn_g)
      assert :unsupported == Metal4Plan.encode(wc_dyn_plan, {over_i32, 4, 8})
      assert :unsupported == Metal4Plan.encode(wc_dyn_plan, {2, over_i32, 8})
      assert :unsupported == Metal4Plan.encode(wc_dyn_plan, {2, 4, over_i32})
    end
  end

  describe "GPU execution: TOP_K_NORM differential parity" do
    @tag :gpu
    test "matches Nx.BinaryBackend across dtypes, norm modes, k up to 32, warp & block paths, ties, and NaNs" do
      compile_opts =
        if metal4_enabled?(), do: [device: :gpu, metal4_native: true], else: [device: :gpu]

      # 1) All 3 dtypes x all 3 norm modes x warp (cols<=256) and block (cols>256) paths + k=1,8,24,32
      configs = [
        {1, 256, 8, {:f, 32}, :none},
        {1, 256, 8, {:f, 32}, :softmax},
        {1, 256, 8, {:f, 32}, :sum},
        {4, 128, 1, {:bf, 16}, :none},
        {4, 256, 16, {:bf, 16}, :softmax},
        {128, 256, 8, {:f, 16}, :sum},
        {2, 320, 24, {:f, 32}, :softmax},
        {3, 512, 32, {:bf, 16}, :none},
        {2, 300, 32, {:f, 16}, :sum}
      ]

      for {rows, cols, k, dtype, norm} <- configs do
        base = deterministic_tensor({rows, cols}, dtype, rows * 31 + cols + k, 2.0)
        # Shift positive for :sum mode so denominator is well-conditioned
        x =
          if norm == :sum,
            do: Nx.add(Nx.abs(base), Nx.tensor(0.25, type: dtype, backend: Nx.BinaryBackend)),
            else: base

        fun =
          case norm do
            :none ->
              fn t -> Nx.top_k(t, k: k) end

            :softmax ->
              fn t ->
                {v, idx} = Nx.top_k(t, k: k)
                vf = Nx.as_type(v, :f32)
                m = Nx.reduce_max(vf, axes: [-1], keep_axes: true)
                e = Nx.exp(Nx.subtract(vf, m))
                {Nx.divide(e, Nx.sum(e, axes: [-1], keep_axes: true)), idx}
              end

            :sum ->
              fn t ->
                {v, idx} = Nx.top_k(t, k: k)
                vf = Nx.as_type(v, :f32)
                {Nx.divide(vf, Nx.sum(vf, axes: [-1], keep_axes: true)), idx}
              end
          end

        {ref_v, ref_i} = fun.(x)
        compiled = DarkFlameMaster.compile(fun, [Nx.to_template(x)], compile_opts)
        {gpu_v, gpu_i} = compiled.(to_gpu(x))

        assert to_host_list(gpu_i) == to_host_list(ref_i),
               "top_k index mismatch for #{inspect({rows, cols, k, dtype, norm})}"

        out_type = if norm == :none, do: dtype, else: {:f, 32}
        assert_allclose(gpu_v, ref_v, out_type)
      end

      # 2) Ties (exact duplicates, -0.0 vs +0.0, +/-inf) and NaNs on both warp (cols=16) and block (cols=300)
      for cols <- [16, 300] do
        prefix = [
          1.0,
          :nan,
          5.0,
          5.0,
          :neg_infinity,
          :infinity,
          :nan,
          5.0,
          -0.0,
          0.0,
          :infinity,
          2.0
        ]

        tail = List.duplicate(1.0, cols - length(prefix))
        row_list = prefix ++ tail
        x = Nx.tensor([row_list], type: :f32, backend: Nx.BinaryBackend)

        fun = fn t -> Nx.top_k(t, k: 8) end
        {ref_v, ref_i} = fun.(x)
        compiled = DarkFlameMaster.compile(fun, [Nx.to_template(x)], compile_opts)
        {gpu_v, gpu_i} = compiled.(to_gpu(x))

        # Exact index tie-breaking (NaNs first by smallest index, then +Inf by smallest index, then 5.0 by smallest index)
        assert to_host_list(gpu_i) == to_host_list(ref_i)
        assert to_host_list(gpu_i) == [1, 6, 5, 10, 2, 3, 7, 11]
        assert_allclose(gpu_v, ref_v, {:f, 32})
      end
    end

    @tag :gpu
    test "supports s64 index output in TOP_K_NORM directly on Metal 4" do
      if metal4_enabled?() do
        {:ok, gpu_ctx} = GPU.context()

        x =
          Nx.tensor([[1.0, 4.0, 4.0, -2.0, 7.5, 0.0, 3.0, 7.5]],
            type: :f32,
            backend: Nx.BinaryBackend
          )

        x_g = to_gpu(x)

        arg = fn sp, fl, slot, len ->
          <<sp::unsigned-8, fl::unsigned-8, slot::unsigned-little-16, 0::unsigned-little-32,
            0::unsigned-little-64, len::unsigned-little-64>>
        end

        zero_arg = <<0::size(192)>>

        params =
          <<1::unsigned-little-32, 8::unsigned-little-32, 4::unsigned-little-32,
            0::unsigned-little-32, 2::unsigned-little-32, 1::unsigned-little-32,
            0::unsigned-little-32, 0::unsigned-little-32>>

        args = [arg.(1, 1, 0, 32), arg.(2, 2, 0, 16), arg.(2, 2, 1, 32)]

        cmd =
          IO.iodata_to_binary([
            <<136::unsigned-little-16, 0xFFFF::unsigned-little-16, 3::unsigned-8,
              byte_size(params)::unsigned-8, 0xFF::unsigned-8, 0xFF::unsigned-8,
              0::unsigned-little-32, 0::unsigned-little-32, 1::unsigned-little-32,
              1::unsigned-little-32, 1::unsigned-little-32, 32::unsigned-little-32,
              1::unsigned-little-32, 1::unsigned-little-32>>,
            args,
            :binary.copy(zero_arg, 11),
            params,
            :binary.copy(<<0>>, 128 - byte_size(params))
          ])

        plan =
          <<0x344D4644::unsigned-little-32, 2::unsigned-little-32, 1::unsigned-little-32,
            0::unsigned-little-32, 0::unsigned-little-64, cmd::binary>>

        assert {:ok, [v_bin, i_bin]} =
                 DarkFlameMaster.NIF.gpu_exec_metal4(
                   gpu_ctx,
                   plan,
                   [x_g.data.ref],
                   [16, 32],
                   0,
                   :host,
                   [-1, -1],
                   0
                 )

        assert Nx.from_binary(i_bin, :s64) |> Nx.to_flat_list() == [4, 7, 1, 2]
        assert Nx.from_binary(v_bin, :f32) |> Nx.to_flat_list() == [7.5, 7.5, 4.0, 4.0]
      end
    end
  end

  describe "GPU execution: BF16/F16-weight to F32 GEMV/GEMM differential parity" do
    @tag :gpu
    test "matches Nx.BinaryBackend across M=1,4,8,128, x in {f32,bf16,f16}, NT & NN, aligned & odd K" do
      compile_opts =
        if metal4_enabled?(), do: [device: :gpu, metal4_native: true], else: [device: :gpu]

      cases = [
        # Router decode & prefill: f32/bf16 x @ bf16 W^T -> f32
        {1, 256, 256, {:f, 32}, {:bf, 16}, true},
        {4, 256, 256, {:f, 32}, {:bf, 16}, true},
        {1, 256, 256, {:bf, 16}, {:bf, 16}, true},
        {8, 128, 71, {:f, 32}, {:bf, 16}, true},
        {128, 256, 256, {:bf, 16}, {:bf, 16}, true},
        {128, 256, 128, {:f, 32}, {:bf, 16}, true},
        # Large N (> 512) verifying Metal4Plan cast-into-GEMM peephole
        {1, 640, 128, {:f, 32}, {:bf, 16}, true},
        {16, 640, 128, {:bf, 16}, {:bf, 16}, true},
        # NN layout & f16 weights
        {16, 64, 96, {:f, 32}, {:bf, 16}, false},
        {4, 128, 128, {:f, 32}, {:f, 16}, true},
        {32, 96, 64, {:f, 16}, {:f, 16}, true}
      ]

      for {m, n, k, xt, wt, trans_b?} <- cases do
        x = deterministic_tensor({m, k}, xt, m * 17 + k, 0.35)
        w_shape = if trans_b?, do: {n, k}, else: {k, n}
        w = deterministic_tensor(w_shape, wt, n * 23 + k, 0.35)
        c2 = if trans_b?, do: [1], else: [0]

        fun = fn a, b ->
          Nx.dot(Nx.as_type(a, :f32), [1], Nx.as_type(b, :f32), c2)
        end

        ref = fun.(x, w)

        compiled =
          DarkFlameMaster.compile(fun, [Nx.to_template(x), Nx.to_template(w)], compile_opts)

        got = compiled.(to_gpu(x), to_gpu(w))
        assert_allclose(got, ref, {:f, 32})
      end

      # Also homogeneous bf16 @ bf16^T -> bf16 at M=1 and M=4 (uses BF16_GEMV_F32 out_is_half path)
      for m <- [1, 4] do
        x = deterministic_tensor({m, 256}, {:bf, 16}, 700 + m, 0.3)
        w = deterministic_tensor({256, 256}, {:bf, 16}, 710 + m, 0.3)
        fun = fn a, b -> Nx.dot(a, [1], b, [1]) end
        ref = fun.(x, w)

        compiled =
          DarkFlameMaster.compile(fun, [Nx.to_template(x), Nx.to_template(w)], compile_opts)

        got = compiled.(to_gpu(x), to_gpu(w))
        assert_allclose(got, ref, {:bf, 16})
      end

      # Cast-into-GEMM must NEVER fold as_type(p, :f32) past an intervening donated write to p.
      # Keep p_f32 strictly single-use (LHS of Nx.dot) with M=N=640 (> 512) so no_intervening_writes?
      # directly rejects folding pv across the donated put_slice while RHS x_dep_f32 folds into BF16_GEMM_F32.
      x_bf16 = deterministic_tensor({640, 128}, {:bf, 16}, 721, 0.3)
      p_bf16 = deterministic_tensor({640, 128}, {:bf, 16}, 722, 0.3)

      don_cast_fun = fn xv, pv ->
        p_f32 = Nx.as_type(pv, :f32)
        p_mut = Nx.put_slice(pv, [0, 0], Nx.broadcast(Nx.tensor(5.0, type: :bf16), {1, 128}))
        bias_row = Nx.multiply(Nx.slice(p_mut, [0, 0], [1, 128]), Nx.tensor(0.01, type: :bf16))
        x_dep = Nx.add(xv, bias_row)
        y = Nx.dot(p_f32, [1], Nx.as_type(x_dep, :f32), [1])
        {y, p_mut, x_dep}
      end

      {don_graph, _} =
        Dynamic.build_graph(
          don_cast_fun,
          [Nx.to_template(x_bf16), Nx.donatable(Nx.to_template(p_bf16))],
          device: :gpu
        )

      assert [-1, pv_slot, -1] = Donation.plan(don_graph)
      assert pv_slot >= 0

      if metal4_enabled?() do
        {:ok, don_plan} = Metal4Plan.compile(don_graph)
        {:ok, don_bin, _} = Metal4Plan.encode(don_plan, {})
        <<_::binary-size(24), don_cmds::binary>> = don_bin

        gemm_flags =
          for <<kid::unsigned-little-16, _::binary-size(374),
                params::binary-size(128) <-
                  don_cmds>>,
              kid == 140 do
            <<_m::unsigned-little-32, _n::unsigned-little-32, _k::unsigned-little-32,
              flags::unsigned-little-32, _::binary>> = params

            flags
          end

        # BF16_GEMM_F32(140) folds RHS x_dep_f32 but keeps LHS p_f32 in F32 (bit 0: x_is_f32 == 1)
        assert [fl] = gemm_flags
        assert Bitwise.band(fl, 1) == 1
      end

      {ref_y, ref_pm, ref_xd} = don_cast_fun.(x_bf16, p_bf16)

      don_cast_compiled =
        DarkFlameMaster.compile(
          don_cast_fun,
          [Nx.to_template(x_bf16), Nx.donatable(Nx.to_template(p_bf16))],
          compile_opts
        )

      {got_y, got_pm, got_xd} = don_cast_compiled.(to_gpu(x_bf16), Nx.donatable(to_gpu(p_bf16)))
      assert_allclose(got_pm, ref_pm, {:bf, 16})
      assert_allclose(got_xd, ref_xd, {:bf, 16})
      # Exact F32 dot tolerance against got_xd (pre-mutation p_bf16, NOT +5.0 overwritten p_mut)
      ref_y_from_xd =
        Nx.dot(
          Nx.as_type(p_bf16, :f32),
          [1],
          Nx.as_type(Nx.backend_copy(got_xd, Nx.BinaryBackend), :f32),
          [1]
        )

      assert_allclose(got_y, ref_y_from_xd, {:f, 32}, {2.0e-3, 2.0e-3})
      assert_allclose(got_y, ref_y, {:f, 32}, {2.0e-2, 2.0e-2})
    end

    @tag :gpu
    test "TOP_K_NORM preserves F16 sum overflow semantics for k=17..32 and dynamic k=32 probes" do
      compile_opts =
        if metal4_enabled?(), do: [device: :gpu, metal4_native: true], else: [device: :gpu]

      x_f16 = Nx.broadcast(Nx.tensor(4096.0, type: :f16, backend: Nx.BinaryBackend), {1, 18})

      sum_norm_fun = fn xv ->
        {vals, idx} = Nx.top_k(xv, k: 17)
        s = Nx.sum(vals, axes: [-1], keep_axes: true)
        {Nx.divide(vals, s), idx}
      end

      {ref_w, ref_idx} = sum_norm_fun.(x_f16)
      assert Enum.all?(to_host_f32(ref_w), &(&1 == 0.0))

      compiled = DarkFlameMaster.compile(sum_norm_fun, [Nx.to_template(x_f16)], compile_opts)
      {got_w, got_idx} = compiled.(to_gpu(x_f16))
      assert Enum.all?(to_host_f32(got_w), &(&1 == 0.0))
      assert to_host_list(got_idx) == to_host_list(ref_idx)

      # Dynamic symbolic last-axis {1, :n} with k: 32 compiles past probe width 18 and enforces n >= 32
      dyn_tk32_fun = fn xv -> Nx.top_k(xv, k: 32) end

      dyn_tk32 =
        DarkFlameMaster.compile(
          dyn_tk32_fun,
          [DarkFlameMaster.dyn({1, :n}, :f32)],
          compile_opts
        )

      x_n64 = deterministic_tensor({1, 64}, {:f, 32}, 733, 1.0)
      {ref_v64, ref_i64} = dyn_tk32_fun.(x_n64)
      {got_v64, got_i64} = dyn_tk32.(to_gpu(x_n64))
      assert_allclose(got_v64, ref_v64, {:f, 32})
      assert to_host_list(got_i64) == to_host_list(ref_i64)

      x_n16 = deterministic_tensor({1, 16}, {:f, 32}, 734, 1.0)

      assert_raise ArgumentError, ~r/domain guard failed/, fn ->
        dyn_tk32.(to_gpu(x_n16))
      end

      # Symbolic k varying across probe shapes must be rejected instead of silently locking probe 0
      assert_raise ArgumentError, ~r/attribute :k changed across probe shapes/, fn ->
        DarkFlameMaster.compile(
          fn xv ->
            {m, n} = xv.shape
            Nx.top_k(xv, k: n - m + 16)
          end,
          [DarkFlameMaster.dyn({:m, :n}, :f32)],
          compile_opts
        )
      end
    end

    test "dynamic probe retry retains prior valid DAGs and rejects non-affine max(n, 20) unification" do
      # At start=18, p_base={18, 25} satisfies n + 24 <= 2*m and yields sibling shape {20},
      # while p_var_0={27, 25} violates n + 24 <= 2*m in Nx.put_slice and triggers retry at start=34.
      # Prior probe {18, 25} MUST be checked via verify_prior_probes! so compiling never
      # silently unifies sibling shape as {n} (which would return {18} at runtime for {18, 25}).
      non_affine_fun = fn x, y ->
        n = elem(x.shape, 0)
        tgt = Nx.concatenate([y, y], axis: 0)
        sl = Nx.concatenate([x, Nx.broadcast(Nx.tensor(0.0, type: :f32), {24})], axis: 0)
        updated = Nx.put_slice(tgt, [0], sl)
        sib = Nx.broadcast(Nx.tensor(1.0, type: :f32), {max(n, 20)})
        {updated, sib}
      end

      tmpls = [DarkFlameMaster.dyn({:n}, :f32), DarkFlameMaster.dyn({:m}, :f32)]

      assert_raise ArgumentError, fn ->
        DarkFlameMaster.compile(non_affine_fun, tmpls, device: :cpu)
      end

      # When the prior probe {18, 25} IS consistent with the unified affine shape {n},
      # compilation succeeds, runs cleanly at {18, 25}, and rejects {27, 25} via domain guard.
      affine_fun = fn x, y ->
        n = elem(x.shape, 0)
        tgt = Nx.concatenate([y, y], axis: 0)
        sl = Nx.concatenate([x, Nx.broadcast(Nx.tensor(0.0, type: :f32), {24})], axis: 0)
        updated = Nx.put_slice(tgt, [0], sl)
        sib = Nx.broadcast(Nx.tensor(1.0, type: :f32), {n})
        {updated, sib}
      end

      compiled = DarkFlameMaster.compile(affine_fun, tmpls, device: :cpu)
      x18 = Nx.iota({18}, type: :f32, backend: Nx.BinaryBackend)
      y25 = Nx.iota({25}, type: :f32, backend: Nx.BinaryBackend)
      {out_a, out_sib} = compiled.(x18, y25)
      {ref_a, ref_sib} = affine_fun.(x18, y25)
      assert out_a.shape == {50}
      assert out_sib.shape == {18}
      assert_allclose(out_a, ref_a, {:f, 32})
      assert_allclose(out_sib, ref_sib, {:f, 32})

      x27 = Nx.iota({27}, type: :f32, backend: Nx.BinaryBackend)

      assert_raise ArgumentError, ~r/domain guard failed/, fn ->
        compiled.(x27, y25)
      end
    end
  end

  describe "GPU execution: WEIGHTED_COMBINE differential parity and residual donation" do
    @tag :gpu
    test "matches Nx.BinaryBackend across dtypes, aligned & odd D, with/without residual and donation" do
      compile_opts =
        if metal4_enabled?(), do: [device: :gpu, metal4_native: true], else: [device: :gpu]

      for {m, k, d, x_t, w_t, out_t, with_res?} <- [
            {1, 8, 256, {:bf, 16}, {:f, 32}, {:bf, 16}, false},
            {1, 8, 256, {:bf, 16}, {:f, 32}, {:bf, 16}, true},
            {4, 8, 67, {:bf, 16}, {:bf, 16}, {:bf, 16}, true},
            {128, 8, 256, {:f, 16}, {:f, 32}, {:f, 16}, true},
            {16, 4, 128, {:f, 32}, {:f, 32}, {:f, 32}, false},
            {16, 4, 128, {:f, 32}, {:f, 32}, {:f, 32}, true}
          ] do
        x = deterministic_tensor({m, k, d}, x_t, m * 13 + d, 0.4)
        w = deterministic_tensor({m, k}, w_t, m * 29 + k, 0.5)

        if with_res? do
          res = deterministic_tensor({m, d}, out_t, m * 37 + d, 0.4)

          fun = fn xv, wv, rv ->
            s =
              Nx.sum(Nx.multiply(Nx.as_type(xv, :f32), Nx.new_axis(Nx.as_type(wv, :f32), -1)),
                axes: [1]
              )

            Nx.as_type(Nx.add(s, Nx.as_type(rv, :f32)), out_t)
          end

          ref = fun.(x, w, res)

          compiled =
            DarkFlameMaster.compile(
              fun,
              [Nx.to_template(x), Nx.to_template(w), Nx.donatable(Nx.to_template(res))],
              compile_opts
            )

          # Donated residual -> in-place partner
          got_don = compiled.(to_gpu(x), to_gpu(w), Nx.donatable(to_gpu(res)))
          assert_allclose(got_don, ref, out_t)

          # Refused donation (live alias) -> out-of-place, alias untouched
          res_g = to_gpu(res)
          res_alias = Nx.reshape(res_g, {m * d})
          got_oop = compiled.(to_gpu(x), to_gpu(w), Nx.donatable(res_g))
          assert_allclose(got_oop, ref, out_t)
          assert_allclose(res_alias, res, out_t)
        else
          fun = fn xv, wv ->
            s =
              Nx.sum(Nx.multiply(Nx.as_type(xv, :f32), Nx.new_axis(Nx.as_type(wv, :f32), -1)),
                axes: [1]
              )

            Nx.as_type(s, out_t)
          end

          ref = fun.(x, w)

          compiled =
            DarkFlameMaster.compile(fun, [Nx.to_template(x), Nx.to_template(w)], compile_opts)

          got = compiled.(to_gpu(x), to_gpu(w))
          assert_allclose(got, ref, out_t)
        end
      end

      # Low-precision F16 sum (1.0 + 2^-12) -> cast F32 + (-1.0) must preserve F16 rounding == 0.0
      tiny = :math.pow(2.0, -12)

      x_f16 =
        Nx.tensor([[[1.0, 1.0, 1.0, 1.0], [tiny, tiny, tiny, tiny]]],
          type: :f16,
          backend: Nx.BinaryBackend
        )

      w_f16 = Nx.tensor([[1.0, 1.0]], type: :f16, backend: Nx.BinaryBackend)
      res_f32 = Nx.tensor([[-1.0, -1.0, -1.0, -1.0]], type: :f32, backend: Nx.BinaryBackend)

      f16_sum_fun = fn xv, wv, rv ->
        s_f16 = Nx.sum(Nx.multiply(xv, Nx.new_axis(wv, -1)), axes: [1])
        Nx.add(Nx.as_type(s_f16, :f32), rv)
      end

      ref_f16_sum = f16_sum_fun.(x_f16, w_f16, res_f32)
      assert to_host_list(ref_f16_sum) == [0.0, 0.0, 0.0, 0.0]

      f16_sum_compiled =
        DarkFlameMaster.compile(
          f16_sum_fun,
          [Nx.to_template(x_f16), Nx.to_template(w_f16), Nx.to_template(res_f32)],
          compile_opts
        )

      got_f16_sum = f16_sum_compiled.(to_gpu(x_f16), to_gpu(w_f16), to_gpu(res_f32))
      assert to_host_list(got_f16_sum) == [0.0, 0.0, 0.0, 0.0]
    end
  end

  describe "Metal 4 plan lowering for 2-dispatch W4 g64 MoE decode" do
    test "fuses paired, stacked, and shared-residual MoE decode graphs into 2 W4 MoE dispatches" do
      # Paired gate/up + down/combine with donated residual (M=1 and M=4)
      for m <- [1, 4] do
        paired_moe = fn x, rw, g_qw, u_qw, d_qw, res ->
          logits = Nx.dot(Nx.as_type(x, :f32), [1], Nx.as_type(rw, :f32), [1])
          {vals, idx} = Nx.top_k(logits, k: 4)
          vm = Nx.reduce_max(vals, axes: [-1], keep_axes: true)
          ve = Nx.exp(Nx.subtract(vals, vm))
          wts = Nx.divide(ve, Nx.sum(ve, axes: [-1], keep_axes: true))
          g = Quantization.gather_matmul(x, g_qw, idx)
          u = Quantization.gather_matmul(x, u_qw, idx)
          mid = Nx.multiply(Nx.multiply(g, Nx.sigmoid(g)), u)
          d = Quantization.gather_matmul(mid, d_qw, idx)
          combined = Nx.sum(Nx.multiply(Nx.as_type(d, :f32), Nx.new_axis(wts, -1)), axes: [1])
          Nx.as_type(Nx.add(combined, Nx.as_type(res, :f32)), :bf16)
        end

        g_qw =
          Quantization.quantize(deterministic_tensor({8, 64, 128}, :bf16, 1, 0.2),
            bits: 4,
            group_size: 64
          )

        u_qw =
          Quantization.quantize(deterministic_tensor({8, 64, 128}, :bf16, 2, 0.2),
            bits: 4,
            group_size: 64
          )

        d_qw =
          Quantization.quantize(deterministic_tensor({8, 128, 64}, :bf16, 3, 0.2),
            bits: 4,
            group_size: 64
          )

        templates = [
          Nx.template({m, 128}, :bf16),
          Nx.template({8, 128}, :bf16),
          Nx.to_template(g_qw),
          Nx.to_template(u_qw),
          Nx.to_template(d_qw),
          Nx.donatable(Nx.template({m, 128}, :bf16))
        ]

        # [BF16_GEMV_F32(139), TOP_K_NORM_F32(136), GATHER_QMM_W4G64_GLU_BF16(149), GATHER_QMM_W4G64_COMBINE_BF16(151)]
        assert compile_plan_kids(paired_moe, templates) == [139, 136, 149, 151]
      end

      # Stacked gate_up + split_swiglu + down/combine
      stacked_moe = fn x, rw, gu_qw, d_qw ->
        logits = Nx.dot(Nx.as_type(x, :f32), [1], Nx.as_type(rw, :f32), [1])
        {vals, idx} = Nx.top_k(logits, k: 4)
        vm = Nx.reduce_max(vals, axes: [-1], keep_axes: true)
        ve = Nx.exp(Nx.subtract(vals, vm))
        wts = Nx.divide(ve, Nx.sum(ve, axes: [-1], keep_axes: true))
        gu = Quantization.gather_matmul(x, gu_qw, idx)
        g = Nx.slice_along_axis(gu, 0, 64, axis: -1)
        u = Nx.slice_along_axis(gu, 64, 64, axis: -1)
        mid = Nx.multiply(Nx.multiply(g, Nx.sigmoid(g)), u)
        d = Quantization.gather_matmul(mid, d_qw, idx)

        Nx.as_type(
          Nx.sum(Nx.multiply(Nx.as_type(d, :f32), Nx.new_axis(wts, -1)), axes: [1]),
          :f16
        )
      end

      gu_qw =
        Quantization.quantize(deterministic_tensor({8, 128, 128}, :f16, 4, 0.2),
          bits: 4,
          group_size: 64
        )

      d_f16 =
        Quantization.quantize(deterministic_tensor({8, 128, 64}, :f16, 5, 0.2),
          bits: 4,
          group_size: 64
        )

      assert compile_plan_kids(stacked_moe, [
               Nx.template({1, 128}, :f16),
               Nx.template({8, 128}, :f16),
               Nx.to_template(gu_qw),
               Nx.to_template(d_f16)
             ]) == [139, 136, 150, 153]

      # Non-adjacent down + quantized shared expert residual still fuses down + weighted_combine -> 151
      shared_moe = fn x, rw, g_qw, u_qw, d_qw, s_qw ->
        logits = Nx.dot(Nx.as_type(x, :f32), [1], Nx.as_type(rw, :f32), [1])
        {vals, idx} = Nx.top_k(logits, k: 4)
        vm = Nx.reduce_max(vals, axes: [-1], keep_axes: true)
        ve = Nx.exp(Nx.subtract(vals, vm))
        wts = Nx.divide(ve, Nx.sum(ve, axes: [-1], keep_axes: true))
        g = Quantization.gather_matmul(x, g_qw, idx)
        u = Quantization.gather_matmul(x, u_qw, idx)
        mid = Nx.multiply(Nx.multiply(g, Nx.sigmoid(g)), u)
        d = Quantization.gather_matmul(mid, d_qw, idx)
        shared = Quantization.matmul(x, s_qw)
        combined = Nx.sum(Nx.multiply(Nx.as_type(d, :f32), Nx.new_axis(wts, -1)), axes: [1])
        Nx.as_type(Nx.add(combined, Nx.as_type(shared, :f32)), :bf16)
      end

      g_qw =
        Quantization.quantize(deterministic_tensor({8, 64, 128}, :bf16, 6, 0.2),
          bits: 4,
          group_size: 64
        )

      u_qw =
        Quantization.quantize(deterministic_tensor({8, 64, 128}, :bf16, 7, 0.2),
          bits: 4,
          group_size: 64
        )

      d_qw =
        Quantization.quantize(deterministic_tensor({8, 128, 64}, :bf16, 8, 0.2),
          bits: 4,
          group_size: 64
        )

      s_qw =
        Quantization.quantize(deterministic_tensor({128, 128}, :bf16, 9, 0.2),
          bits: 4,
          group_size: 64
        )

      kids_shared =
        compile_plan_kids(shared_moe, [
          Nx.template({1, 128}, :bf16),
          Nx.template({8, 128}, :bf16),
          Nx.to_template(g_qw),
          Nx.to_template(u_qw),
          Nx.to_template(d_qw),
          Nx.to_template(s_qw)
        ])

      assert kids_shared == [139, 136, 149, 126, 151]
      refute 147 in kids_shared
      refute 141 in kids_shared
    end
  end

  describe "GPU execution: W4 g64 MoE decode differential parity and OOB safety" do
    defp transfer_qw(qw) do
      %{
        qw
        | packed: to_gpu(qw.packed),
          scales: to_gpu(qw.scales),
          biases: if(qw.biases, do: to_gpu(qw.biases), else: nil)
      }
    end

    @tag :gpu
    test "single gather_matmul decode matches Nx.BinaryBackend across dtypes, modes, x_modes, odd N, and index widths" do
      compile_opts =
        if metal4_enabled?(), do: [device: :gpu, metal4_native: true], else: [device: :gpu]

      configs = [
        # {m, k_top, e, n, k, dtype, mode, idx_type, scale}
        {1, 4, 8, 67, 128, {:bf, 16}, :affine, {:s, 32}, 0.3},
        {2, 4, 8, 13, 512, {:bf, 16}, :symmetric, {:s, 64}, 0.3},
        {1, 8, 16, 128, 1024, {:f, 16}, :affine, {:s, 32}, 0.15},
        {4, 2, 6, 37, 256, {:f, 16}, :symmetric, {:s, 64}, 0.2},
        # Extreme scale range (tiny & large) verifying dequantize-first exactness
        {1, 4, 8, 32, 64, {:bf, 16}, :affine, {:s, 32}, 15.0}
      ]

      for {m, k_top, e, n, k, dtype, mode, idx_type, scale} <- configs do
        x = deterministic_tensor({m, k}, dtype, m * 19 + n, 0.35)
        w = deterministic_tensor({e, n, k}, dtype, e * 31 + k, scale)
        qw = Quantization.quantize(w, bits: 4, group_size: 64, mode: mode)

        idx_vals =
          for i <- 0..(m * k_top - 1), do: rem(i * 5 + 3, e)

        rhs_idx =
          Nx.tensor(idx_vals, type: idx_type, backend: Nx.BinaryBackend)
          |> Nx.reshape({m, k_top})

        fun = fn xv, qwv, ri -> Quantization.gather_matmul(xv, qwv, ri) end
        ref = fun.(x, qw, rhs_idx)

        compiled =
          DarkFlameMaster.compile(
            fun,
            [Nx.to_template(x), Nx.to_template(qw), Nx.to_template(rhs_idx)],
            compile_opts
          )

        got = compiled.(to_gpu(x), transfer_qw(qw), to_gpu(rhs_idx))
        assert_allclose(got, ref, dtype)
      end

      # Also test :lhs_indexed x_mode explicitly
      x = deterministic_tensor({5, 128}, {:bf, 16}, 401, 0.3)
      w = deterministic_tensor({6, 35, 128}, {:bf, 16}, 402, 0.3)
      qw = Quantization.quantize(w, bits: 4, group_size: 64, mode: :affine)
      lhs_idx = Nx.tensor([4, 0, 2, 1, 3, 2], type: :s32, backend: Nx.BinaryBackend)
      rhs_idx = Nx.tensor([5, 1, 0, 4, 2, 3], type: :s64, backend: Nx.BinaryBackend)

      fun_lhs = fn xv, qwv, li, ri ->
        Quantization.gather_matmul(xv, qwv, ri, lhs_indices: li)
      end

      ref_lhs = fun_lhs.(x, qw, lhs_idx, rhs_idx)

      compiled_lhs =
        DarkFlameMaster.compile(
          fun_lhs,
          [
            Nx.to_template(x),
            Nx.to_template(qw),
            Nx.to_template(lhs_idx),
            Nx.to_template(rhs_idx)
          ],
          compile_opts
        )

      got_lhs = compiled_lhs.(to_gpu(x), transfer_qw(qw), to_gpu(lhs_idx), to_gpu(rhs_idx))
      assert_allclose(got_lhs, ref_lhs, {:bf, 16})
    end

    @tag :gpu
    test "fused 2-dispatch MoE decode (paired & stacked, residual & donation) matches Nx.BinaryBackend" do
      compile_opts =
        if metal4_enabled?(), do: [device: :gpu, metal4_native: true], else: [device: :gpu]

      # 1) Paired gate/up + down/combine with donated residual across bf16/f16, affine/symmetric, M=1 & M=4, odd N_out
      for {m, k_top, e, h, h_out, inter, dtype, mode} <- [
            {1, 8, 16, 256, 256, 128, {:bf, 16}, :affine},
            {1, 4, 10, 128, 131, 64, {:bf, 16}, :symmetric},
            {4, 4, 12, 192, 192, 64, {:f, 16}, :affine},
            {2, 6, 8, 128, 133, 128, {:f, 16}, :symmetric}
          ] do
        x = deterministic_tensor({m, h}, dtype, m * 41 + h, 0.35)
        rw = deterministic_tensor({e, h}, dtype, e * 13 + h, 0.25)

        g_qw =
          Quantization.quantize(deterministic_tensor({e, inter, h}, dtype, 100 + h, 0.2),
            bits: 4,
            group_size: 64,
            mode: mode
          )

        u_qw =
          Quantization.quantize(deterministic_tensor({e, inter, h}, dtype, 200 + h, 0.2),
            bits: 4,
            group_size: 64,
            mode: mode
          )

        d_qw =
          Quantization.quantize(deterministic_tensor({e, h_out, inter}, dtype, 300 + h_out, 0.2),
            bits: 4,
            group_size: 64,
            mode: mode
          )

        res = deterministic_tensor({m, h_out}, dtype, 400 + m, 0.3)

        fun = fn xv, rwv, gq, uq, dq, rv ->
          logits = Nx.dot(Nx.as_type(xv, :f32), [1], Nx.as_type(rwv, :f32), [1])
          {vals, idx} = Nx.top_k(logits, k: k_top)
          vm = Nx.reduce_max(vals, axes: [-1], keep_axes: true)
          ve = Nx.exp(Nx.subtract(vals, vm))
          wts = Nx.divide(ve, Nx.sum(ve, axes: [-1], keep_axes: true))
          g = Quantization.gather_matmul(xv, gq, idx)
          u = Quantization.gather_matmul(xv, uq, idx)
          mid = Nx.multiply(Nx.multiply(g, Nx.sigmoid(g)), u)
          d = Quantization.gather_matmul(mid, dq, idx)
          comb = Nx.sum(Nx.multiply(Nx.as_type(d, :f32), Nx.new_axis(wts, -1)), axes: [1])
          Nx.as_type(Nx.add(comb, Nx.as_type(rv, :f32)), dtype)
        end

        ref = fun.(x, rw, g_qw, u_qw, d_qw, res)

        compiled =
          DarkFlameMaster.compile(
            fun,
            [
              Nx.to_template(x),
              Nx.to_template(rw),
              Nx.to_template(g_qw),
              Nx.to_template(u_qw),
              Nx.to_template(d_qw),
              Nx.donatable(Nx.to_template(res))
            ],
            compile_opts
          )

        # Donated residual -> COMBINE_*_INPLACE
        got_don =
          compiled.(
            to_gpu(x),
            to_gpu(rw),
            transfer_qw(g_qw),
            transfer_qw(u_qw),
            transfer_qw(d_qw),
            Nx.donatable(to_gpu(res))
          )

        assert_allclose(got_don, ref, dtype)

        # Refused donation (live alias) -> out-of-place, alias untouched
        res_g = to_gpu(res)
        res_alias = Nx.reshape(res_g, {m * h_out})

        got_oop =
          compiled.(
            to_gpu(x),
            to_gpu(rw),
            transfer_qw(g_qw),
            transfer_qw(u_qw),
            transfer_qw(d_qw),
            Nx.donatable(res_g)
          )

        assert_allclose(got_oop, ref, dtype)
        assert_allclose(res_alias, res, dtype)
      end

      # 2) Stacked gate_up + split_swiglu + down/combine (no residual)
      x = deterministic_tensor({1, 256}, {:bf, 16}, 501, 0.3)
      rw = deterministic_tensor({12, 256}, {:bf, 16}, 502, 0.25)

      gu_qw =
        Quantization.quantize(deterministic_tensor({12, 256, 256}, {:bf, 16}, 503, 0.2),
          bits: 4,
          group_size: 64
        )

      d_qw =
        Quantization.quantize(deterministic_tensor({12, 256, 128}, {:bf, 16}, 504, 0.2),
          bits: 4,
          group_size: 64
        )

      stacked_fun = fn xv, rwv, guq, dq ->
        logits = Nx.dot(Nx.as_type(xv, :f32), [1], Nx.as_type(rwv, :f32), [1])
        {vals, idx} = Nx.top_k(logits, k: 4)
        vm = Nx.reduce_max(vals, axes: [-1], keep_axes: true)
        ve = Nx.exp(Nx.subtract(vals, vm))
        wts = Nx.divide(ve, Nx.sum(ve, axes: [-1], keep_axes: true))
        gu = Quantization.gather_matmul(xv, guq, idx)
        g = Nx.slice_along_axis(gu, 0, 128, axis: -1)
        u = Nx.slice_along_axis(gu, 128, 128, axis: -1)
        mid = Nx.multiply(Nx.multiply(g, Nx.sigmoid(g)), u)
        d = Quantization.gather_matmul(mid, dq, idx)

        Nx.as_type(
          Nx.sum(Nx.multiply(Nx.as_type(d, :f32), Nx.new_axis(wts, -1)), axes: [1]),
          :bf16
        )
      end

      ref_st = stacked_fun.(x, rw, gu_qw, d_qw)

      compiled_st =
        DarkFlameMaster.compile(
          stacked_fun,
          [Nx.to_template(x), Nx.to_template(rw), Nx.to_template(gu_qw), Nx.to_template(d_qw)],
          compile_opts
        )

      got_st = compiled_st.(to_gpu(x), to_gpu(rw), transfer_qw(gu_qw), transfer_qw(d_qw))
      assert_allclose(got_st, ref_st, {:bf, 16}, {5.0e-2, 5.0e-2})

      # 3) Non-adjacent down + quantized shared expert residual executes shared kernel and matches reference
      x_sh = deterministic_tensor({1, 128}, {:bf, 16}, 511, 0.4)
      rw_sh = deterministic_tensor({8, 128}, {:bf, 16}, 512, 0.3)

      g_sh =
        Quantization.quantize(deterministic_tensor({8, 64, 128}, {:bf, 16}, 513, 0.25),
          bits: 4,
          group_size: 64
        )

      u_sh =
        Quantization.quantize(deterministic_tensor({8, 64, 128}, {:bf, 16}, 514, 0.25),
          bits: 4,
          group_size: 64
        )

      d_sh =
        Quantization.quantize(deterministic_tensor({8, 128, 64}, {:bf, 16}, 515, 0.25),
          bits: 4,
          group_size: 64
        )

      s_sh =
        Quantization.quantize(deterministic_tensor({128, 128}, {:bf, 16}, 516, 0.35),
          bits: 4,
          group_size: 64
        )

      shared_moe_exec = fn xv, rwv, gq, uq, dq, sq ->
        logits = Nx.dot(Nx.as_type(xv, :f32), [1], Nx.as_type(rwv, :f32), [1])
        {vals, idx} = Nx.top_k(logits, k: 4)
        vm = Nx.reduce_max(vals, axes: [-1], keep_axes: true)
        ve = Nx.exp(Nx.subtract(vals, vm))
        wts = Nx.divide(ve, Nx.sum(ve, axes: [-1], keep_axes: true))
        g = Quantization.gather_matmul(xv, gq, idx)
        u = Quantization.gather_matmul(xv, uq, idx)
        mid = Nx.multiply(Nx.multiply(g, Nx.sigmoid(g)), u)
        d = Quantization.gather_matmul(mid, dq, idx)
        shared = Quantization.matmul(xv, sq)
        combined = Nx.sum(Nx.multiply(Nx.as_type(d, :f32), Nx.new_axis(wts, -1)), axes: [1])
        Nx.as_type(Nx.add(combined, Nx.as_type(shared, :f32)), :bf16)
      end

      ref_sh = shared_moe_exec.(x_sh, rw_sh, g_sh, u_sh, d_sh, s_sh)

      c_sh =
        DarkFlameMaster.compile(
          shared_moe_exec,
          [
            Nx.to_template(x_sh),
            Nx.to_template(rw_sh),
            Nx.to_template(g_sh),
            Nx.to_template(u_sh),
            Nx.to_template(d_sh),
            Nx.to_template(s_sh)
          ],
          compile_opts
        )

      got_sh =
        c_sh.(
          to_gpu(x_sh),
          to_gpu(rw_sh),
          transfer_qw(g_sh),
          transfer_qw(u_sh),
          transfer_qw(d_sh),
          transfer_qw(s_sh)
        )

      assert_allclose(got_sh, ref_sh, {:bf, 16}, {5.0e-2, 5.0e-2})

      # Verify shared expert actually contributed (not silently dropped).
      shared_only = Quantization.matmul(x_sh, s_sh)

      shared_delta =
        Enum.zip(to_host_f32(got_sh), to_host_f32(Nx.subtract(ref_sh, shared_only)))
        |> Enum.reduce(0.0, fn {a, b}, acc -> max(acc, abs(a - b)) end)

      assert shared_delta > 0.1
    end

    @tag :gpu
    test "adversarial OOB expert IDs (-1, E, INT_MAX, INT_MIN) safely produce zeros across DEC, GLU, and COMBINE" do
      compile_opts =
        if metal4_enabled?(), do: [device: :gpu, metal4_native: true], else: [device: :gpu]

      e = 6
      h = 128
      inter = 64
      x = deterministic_tensor({2, h}, {:bf, 16}, 601, 0.35)

      g_qw =
        Quantization.quantize(deterministic_tensor({e, inter, h}, {:bf, 16}, 602, 0.25),
          bits: 4,
          group_size: 64
        )

      u_qw =
        Quantization.quantize(deterministic_tensor({e, inter, h}, {:bf, 16}, 603, 0.25),
          bits: 4,
          group_size: 64
        )

      d_qw =
        Quantization.quantize(deterministic_tensor({e, h, inter}, {:bf, 16}, 604, 0.25),
          bits: 4,
          group_size: 64
        )

      res = deterministic_tensor({2, h}, {:bf, 16}, 605, 0.4)

      wts =
        Nx.tensor([[0.4, 0.3, 0.2, 0.1], [0.25, 0.25, 0.25, 0.25]],
          type: :f32,
          backend: Nx.BinaryBackend
        )

      for {idx_type, bad_rows} <- [
            {{:s, 32}, [[-1, 2, e, 2_147_483_647], [-2_147_483_648, e + 50, -99, e]]},
            {{:s, 64},
             [
               [-1, 3, e, 9_223_372_036_854_775_807],
               [-9_223_372_036_854_775_808, e, 0xFFFF_FFFF, -7]
             ]}
          ] do
        idx = Nx.tensor(bad_rows, type: idx_type, backend: Nx.BinaryBackend)

        # 1) Single DEC kernel OOB safety (row 0 slot 1 valid, all other slots OOB -> exact 0.0)
        dec_fun = fn xv, qwv, ri -> Quantization.gather_matmul(xv, qwv, ri) end
        ref_dec = dec_fun.(x, g_qw, idx)

        c_dec =
          DarkFlameMaster.compile(
            dec_fun,
            [Nx.to_template(x), Nx.to_template(g_qw), Nx.to_template(idx)],
            compile_opts
          )

        got_dec = c_dec.(to_gpu(x), transfer_qw(g_qw), to_gpu(idx))
        assert_allclose(got_dec, ref_dec, {:bf, 16})

        # Verify all-OOB row 1 is strictly all 0.0
        row1 =
          got_dec
          |> Nx.backend_copy(Nx.BinaryBackend)
          |> Nx.slice([1, 0, 0], [1, 4, inter])
          |> to_host_f32()

        assert Enum.all?(row1, &(&1 == 0.0))

        # 1b) Standalone GLU kernel OOB safety (directly checks GLU output without COMBINE masking)
        glu_oob_fun = fn xv, gq, uq, ri ->
          g = Quantization.gather_matmul(xv, gq, ri)
          u = Quantization.gather_matmul(xv, uq, ri)
          Nx.multiply(Nx.multiply(g, Nx.sigmoid(g)), u)
        end

        if metal4_enabled?() do
          assert compile_plan_kids(glu_oob_fun, [
                   Nx.to_template(x),
                   Nx.to_template(g_qw),
                   Nx.to_template(u_qw),
                   Nx.to_template(idx)
                 ]) == [149]
        end

        ref_glu_oob = glu_oob_fun.(x, g_qw, u_qw, idx)

        c_glu_oob =
          DarkFlameMaster.compile(
            glu_oob_fun,
            [
              Nx.to_template(x),
              Nx.to_template(g_qw),
              Nx.to_template(u_qw),
              Nx.to_template(idx)
            ],
            compile_opts
          )

        got_glu_oob =
          c_glu_oob.(to_gpu(x), transfer_qw(g_qw), transfer_qw(u_qw), to_gpu(idx))

        assert_allclose(got_glu_oob, ref_glu_oob, {:bf, 16})

        got_glu_host = Nx.backend_copy(got_glu_oob, Nx.BinaryBackend)

        # Row 0 OOB slots (0, 2, 3) and all of row 1 MUST be strictly 0.0 directly from GLU
        for bad_slot <- [0, 2, 3] do
          slot_vals = got_glu_host |> Nx.slice([0, bad_slot, 0], [1, 1, inter]) |> to_host_f32()
          assert Enum.all?(slot_vals, &(&1 == 0.0))
        end

        glu_row1 = got_glu_host |> Nx.slice([1, 0, 0], [1, 4, inter]) |> to_host_f32()
        assert Enum.all?(glu_row1, &(&1 == 0.0))

        # Row 0 valid slot 1 MUST be non-zero (proving GLU executed live work)
        glu_valid_slot = got_glu_host |> Nx.slice([0, 1, 0], [1, 1, inter]) |> to_host_f32()
        assert Enum.any?(glu_valid_slot, &(&1 != 0.0))

        # 1c) Standalone COMBINE (151) OOB safety with NON-ZERO GLU inputs (so OOB behavior of
        #     COMBINE is exercised directly and cannot be masked by GLU outputting zeros)
        mid_nonzero = deterministic_tensor({2, 4, inter}, {:bf, 16}, 645, 0.9)

        comb_oob_fun = fn mv, dq, ri, wv, rv ->
          d = Quantization.gather_matmul(mv, dq, ri)
          comb = Nx.sum(Nx.multiply(Nx.as_type(d, :f32), Nx.new_axis(wv, -1)), axes: [1])
          Nx.as_type(Nx.add(comb, Nx.as_type(rv, :f32)), :bf16)
        end

        if metal4_enabled?() do
          assert compile_plan_kids(comb_oob_fun, [
                   Nx.to_template(mid_nonzero),
                   Nx.to_template(d_qw),
                   Nx.to_template(idx),
                   Nx.to_template(wts),
                   Nx.to_template(res)
                 ]) == [151]
        end

        ref_comb_oob = comb_oob_fun.(mid_nonzero, d_qw, idx, wts, res)

        c_comb_oob =
          DarkFlameMaster.compile(
            comb_oob_fun,
            [
              Nx.to_template(mid_nonzero),
              Nx.to_template(d_qw),
              Nx.to_template(idx),
              Nx.to_template(wts),
              Nx.to_template(res)
            ],
            compile_opts
          )

        got_comb_oob =
          c_comb_oob.(
            to_gpu(mid_nonzero),
            transfer_qw(d_qw),
            to_gpu(idx),
            to_gpu(wts),
            to_gpu(res)
          )

        assert_allclose(got_comb_oob, ref_comb_oob, {:bf, 16})

        # Row 1 has 100% OOB experts despite non-zero mid_nonzero -> must match res[1] EXACTLY!
        got_comb_r1 = got_comb_oob |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.slice([1, 0], [1, h])
        res_r1_exact = Nx.slice(res, [1, 0], [1, h])
        assert max_abs_diff(got_comb_r1, res_r1_exact) == 0.0

        # Row 0 valid slot 1 MUST contribute non-zero delta over res[0]
        got_comb_r0 = got_comb_oob |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.slice([0, 0], [1, h])
        res_r0_exact = Nx.slice(res, [0, 0], [1, h])
        assert max_abs_diff(got_comb_r0, res_r0_exact) > 0.05

        # 2) Full 2-dispatch GLU + COMBINE (+ residual) OOB safety
        moe_fun = fn xv, gq, uq, dq, ri, wv, rv ->
          g = Quantization.gather_matmul(xv, gq, ri)
          u = Quantization.gather_matmul(xv, uq, ri)
          mid = Nx.multiply(Nx.multiply(g, Nx.sigmoid(g)), u)
          d = Quantization.gather_matmul(mid, dq, ri)
          comb = Nx.sum(Nx.multiply(Nx.as_type(d, :f32), Nx.new_axis(wv, -1)), axes: [1])
          Nx.as_type(Nx.add(comb, Nx.as_type(rv, :f32)), :bf16)
        end

        ref_moe = moe_fun.(x, g_qw, u_qw, d_qw, idx, wts, res)

        c_moe =
          DarkFlameMaster.compile(
            moe_fun,
            [
              Nx.to_template(x),
              Nx.to_template(g_qw),
              Nx.to_template(u_qw),
              Nx.to_template(d_qw),
              Nx.to_template(idx),
              Nx.to_template(wts),
              Nx.to_template(res)
            ],
            compile_opts
          )

        got_moe =
          c_moe.(
            to_gpu(x),
            transfer_qw(g_qw),
            transfer_qw(u_qw),
            transfer_qw(d_qw),
            to_gpu(idx),
            to_gpu(wts),
            to_gpu(res)
          )

        assert_allclose(got_moe, ref_moe, {:bf, 16})

        # Row 1 has 100% OOB experts -> output must equal res[1] bit-for-bit!
        got_r1 = got_moe |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.slice([1, 0], [1, h])
        res_r1 = Nx.slice(res, [1, 0], [1, h])
        assert max_abs_diff(got_r1, res_r1) == 0.0
      end
    end

    @tag :gpu
    test "ELEM_BINARY op 6 matches per-step bf16 rounding natively on gate donation and falls back to JIT safely on donated up" do
      compile_opts =
        if metal4_enabled?(), do: [device: :gpu, metal4_native: true], else: [device: :gpu]

      silu_mul_fun = fn g, u ->
        Nx.multiply(Nx.multiply(g, Nx.sigmoid(g)), u)
      end

      # Exact bf16 rounding vector: silu(1.8203125) * 2.3125 == 3.609375 (3-step bf16 rounding)
      g_exact = Nx.tensor([1.8203125, -1.25, 0.5, 2.0], type: :bf16, backend: Nx.BinaryBackend)
      u_exact = Nx.tensor([2.3125, 1.5, -0.75, 0.25], type: :bf16, backend: Nx.BinaryBackend)
      ref_exact = silu_mul_fun.(g_exact, u_exact)
      assert hd(to_host_f32(ref_exact)) == 3.609375

      if metal4_enabled?() do
        # Non-donated and donated-gate paths MUST lower directly to native ELEM_BINARY_BF16 (74)
        # with op == 6 and 0 JIT kernels; non-commutative donated-up safely falls back to Metal 4 JIT.
        {:ok, gpu_ctx} = GPU.context(device_id: 0)
        dev_info = GPU.metal4_bridge_info()

        inspect_plan = fn fun, tmpls ->
          {g, _} = Dynamic.build_graph(fun, tmpls, Dynamic.normalize_opts!(device: :gpu))
          {:ok, plan} = Metal4Plan.compile(g, compile_jit: true, gpu_ctx: gpu_ctx, device_info: dev_info)
          {:ok, bin, _} = Metal4Plan.encode(plan, {})
          <<_hdr::binary-size(24), cmds::binary>> = bin

          recs =
            for <<kid::unsigned-little-16, _h::binary-size(38), _a::binary-size(336),
                  params::binary-size(128) <- cmds>> do
              {kid, params}
            end

          {recs, length(plan.jit_kernels)}
        end

        for tmpls <- [
              [Nx.to_template(g_exact), Nx.to_template(u_exact)],
              [Nx.donatable(Nx.to_template(g_exact)), Nx.to_template(u_exact)],
              [Nx.donatable(Nx.template({1}, :bf16)), Nx.template({1}, :bf16)]
            ] do
          {[{74, params}], 0} = inspect_plan.(silu_mul_fun, tmpls)
          <<_tot::unsigned-little-32, op_code::unsigned-little-32, _rest::binary>> = params
          assert op_code == 6
        end

        # Non-commutative op 6 with donated up (second operand) must NOT mis-alias; falls back to JIT
        {[{jit_kid, _}], 1} =
          inspect_plan.(silu_mul_fun, [Nx.to_template(g_exact), Nx.donatable(Nx.to_template(u_exact))])

        assert jit_kid >= 32_768

        # Commutative op 0 (add) with donated second operand lowers natively to ELEM_BINARY_BF16 (74)
        {[{74, add_params}], 0} =
          inspect_plan.(fn a, b -> Nx.add(a, b) end, [
            Nx.template({4}, :bf16),
            Nx.donatable(Nx.template({4}, :bf16))
          ])

        <<_tot::unsigned-little-32, add_op::unsigned-little-32, _rest::binary>> = add_params
        assert add_op == 0
      end

      c_exact =
        DarkFlameMaster.compile(
          silu_mul_fun,
          [Nx.to_template(g_exact), Nx.to_template(u_exact)],
          compile_opts
        )

      got_exact = c_exact.(to_gpu(g_exact), to_gpu(u_exact))
      assert to_host_f32(got_exact) == to_host_f32(ref_exact)

      # Donated gate_id (first operand) executes natively via ELEM_BINARY_BF16_INPLACE (op 6)
      c_don_gate =
        DarkFlameMaster.compile(
          silu_mul_fun,
          [Nx.donatable(Nx.to_template(g_exact)), Nx.to_template(u_exact)],
          compile_opts
        )

      got_don_gate = c_don_gate.(Nx.donatable(to_gpu(g_exact)), to_gpu(u_exact))
      assert to_host_f32(got_don_gate) == to_host_f32(ref_exact)

      # Donated up_id (second operand) compiles and executes cleanly via Metal 4 JIT fallback
      c_don_up =
        DarkFlameMaster.compile(
          silu_mul_fun,
          [Nx.to_template(g_exact), Nx.donatable(Nx.to_template(u_exact))],
          compile_opts
        )

      got_don_up = c_don_up.(to_gpu(g_exact), Nx.donatable(to_gpu(u_exact)))
      assert to_host_f32(got_don_up) == to_host_f32(ref_exact)

      # Shape {1} donated gate/up and sibling elem_binary donation sites must pass Metal 4 validation
      g1 = Nx.tensor([1.8203125], type: :bf16, backend: Nx.BinaryBackend)
      u1 = Nx.tensor([2.3125], type: :bf16, backend: Nx.BinaryBackend)
      ref1 = silu_mul_fun.(g1, u1)

      c_s1_gate =
        DarkFlameMaster.compile(
          silu_mul_fun,
          [Nx.donatable(Nx.to_template(g1)), Nx.to_template(u1)],
          compile_opts
        )

      got_s1_gate = c_s1_gate.(Nx.donatable(to_gpu(g1)), to_gpu(u1))
      assert to_host_f32(got_s1_gate) == to_host_f32(ref1)

      c_s1_up =
        DarkFlameMaster.compile(
          silu_mul_fun,
          [Nx.to_template(g1), Nx.donatable(Nx.to_template(u1))],
          compile_opts
        )

      got_s1_up = c_s1_up.(to_gpu(g1), Nx.donatable(to_gpu(u1)))
      assert to_host_f32(got_s1_up) == to_host_f32(ref1)

      add_const_fun = fn a -> Nx.add(a, 1.5) end
      c_s1_const =
        DarkFlameMaster.compile(add_const_fun, [Nx.donatable(Nx.to_template(g1))], compile_opts)

      assert to_host_f32(c_s1_const.(Nx.donatable(to_gpu(g1)))) ==
               to_host_f32(add_const_fun.(g1))

      sub_fun = fn a, b -> Nx.subtract(a, b) end
      c_s1_sub_b =
        DarkFlameMaster.compile(
          sub_fun,
          [Nx.to_template(g1), Nx.donatable(Nx.to_template(u1))],
          compile_opts
        )

      assert to_host_f32(c_s1_sub_b.(to_gpu(g1), Nx.donatable(to_gpu(u1)))) ==
               to_host_f32(sub_fun.(g1, u1))

      add_same_fun = fn x -> Nx.add(x, x) end
      c_add_same =
        DarkFlameMaster.compile(add_same_fun, [Nx.donatable(Nx.to_template(g_exact))], compile_opts)

      assert to_host_f32(c_add_same.(Nx.donatable(to_gpu(g_exact)))) ==
               to_host_f32(add_same_fun.(g_exact))
    end
  end

  describe "Metal 4 plan lowering for GPU-sorted adaptive W4 g64 MoE prefill" do
    test "shares ONE MOE_ROUTE_PLAN across gate, up, and down for M=16, 128, 512 and switches dynamically" do
      moe_prefill = fn x, rw, g_qw, u_qw, d_qw, res ->
        logits = Nx.dot(Nx.as_type(x, :f32), [1], Nx.as_type(rw, :f32), [1])
        {vals, idx} = Nx.top_k(logits, k: 4)
        vm = Nx.reduce_max(vals, axes: [-1], keep_axes: true)
        ve = Nx.exp(Nx.subtract(vals, vm))
        wts = Nx.divide(ve, Nx.sum(ve, axes: [-1], keep_axes: true))
        g = Quantization.gather_matmul(x, g_qw, idx)
        u = Quantization.gather_matmul(x, u_qw, idx)
        mid = Nx.multiply(Nx.multiply(g, Nx.sigmoid(g)), u)
        d = Quantization.gather_matmul(mid, d_qw, idx)
        comb = Nx.sum(Nx.multiply(Nx.as_type(d, :f32), Nx.new_axis(wts, -1)), axes: [1])
        Nx.as_type(Nx.add(comb, Nx.as_type(res, :f32)), :bf16)
      end

      g_qw =
        Quantization.quantize(deterministic_tensor({16, 64, 128}, :bf16, 11, 0.2),
          bits: 4,
          group_size: 64
        )

      u_qw =
        Quantization.quantize(deterministic_tensor({16, 64, 128}, :bf16, 12, 0.2),
          bits: 4,
          group_size: 64
        )

      d_qw =
        Quantization.quantize(deterministic_tensor({16, 128, 64}, :bf16, 13, 0.2),
          bits: 4,
          group_size: 64
        )

      for m <- [16, 128, 512] do
        kids =
          compile_plan_kids(moe_prefill, [
            Nx.template({m, 128}, :bf16),
            Nx.template({16, 128}, :bf16),
            Nx.to_template(g_qw),
            Nx.to_template(u_qw),
            Nx.to_template(d_qw),
            Nx.donatable(Nx.template({m, 128}, :bf16))
          ])

        # Exact pipeline: BF16_GEMM_F32(140), TOP_K_NORM_F32(136), ONE MOE_ROUTE_PLAN(155),
        # EXPERT_BF16(156) x2, ELEM_BINARY(74), EXPERT_BF16(156), WEIGHTED_COMBINE_BF16(141)
        assert kids == [140, 136, 155, 156, 156, 74, 156, 141]
        assert Enum.count(kids, &(&1 == 155)) == 1
        assert Enum.count(kids, &(&1 == 156)) == 3
      end

      # Dynamic M graph switches cleanly between decode (DEC 147, 0 sorts) and prefill (1 sort + 3 EXPERT 156)
      dyn_templates = [
        DarkFlameMaster.dyn({:m, 128}, :bf16),
        Nx.template({16, 128}, :bf16),
        Nx.to_template(g_qw),
        Nx.to_template(u_qw),
        Nx.to_template(d_qw),
        DarkFlameMaster.dyn({:m, 128}, :bf16, donatable?: true)
      ]

      {dyn_graph, _schema} = Dynamic.build_graph(moe_prefill, dyn_templates, device: :gpu)
      {:ok, dyn_plan} = Metal4Plan.compile(dyn_graph, staged_w4_ok: true, prefill_nax_ok: true)

      {:ok, bin_m1, _} = Metal4Plan.encode(dyn_plan, {1})
      kids_m1 = plan_kernel_ids(bin_m1)
      refute 155 in kids_m1
      assert Enum.count(kids_m1, &(&1 == 147)) == 3

      {:ok, bin_m24, _} = Metal4Plan.encode(dyn_plan, {24})
      kids_m24 = plan_kernel_ids(bin_m24)
      assert Enum.count(kids_m24, &(&1 == 155)) == 1
      assert Enum.count(kids_m24, &(&1 == 156)) == 3

      # MoE prefill NAX must be gated on staged_w4_ok (independent of prefill_nax_ok)
      {:ok, no_staged_plan} =
        Metal4Plan.compile(dyn_graph, staged_w4_ok: false, prefill_nax_ok: true)

      assert :unsupported = Metal4Plan.encode(no_staged_plan, {24})
      {:ok, bin_no_staged_m1, _} = Metal4Plan.encode(no_staged_plan, {1})
      kids_no_staged_m1 = plan_kernel_ids(bin_no_staged_m1)
      refute 155 in kids_no_staged_m1
      refute 156 in kids_no_staged_m1
      assert Enum.count(kids_no_staged_m1, &(&1 == 147)) == 3

      {:ok, staged_only_plan} =
        Metal4Plan.compile(dyn_graph, staged_w4_ok: true, prefill_nax_ok: false)

      {:ok, bin_staged_only, _} = Metal4Plan.encode(staged_only_plan, {24})
      kids_staged_only = plan_kernel_ids(bin_staged_only)
      assert Enum.count(kids_staged_only, &(&1 == 155)) == 1
      assert Enum.count(kids_staged_only, &(&1 == 156)) == 3
    end
  end

  describe "GPU execution: GPU-sorted adaptive W4 g64 MoE prefill differential parity and safety" do
    @tag :gpu
    test "uniform prefill MoE matches Nx.BinaryBackend at M=16, 128, 512 across bf16/f16 and affine/symmetric" do
      compile_opts =
        if metal4_enabled?(), do: [device: :gpu, metal4_native: true], else: [device: :gpu]

      # Exercises single-row-SG tiles (count <= 16), dual-row-SG tiles (count in 17..32),
      # and multi-tile experts (count > 32)
      configs = [
        # {m, k_top, e, h, h_out, inter, dtype, mode}
        {16, 4, 16, 128, 131, 64, {:bf, 16}, :affine},
        {32, 4, 10, 128, 128, 64, {:f, 16}, :symmetric},
        {128, 4, 32, 128, 128, 64, {:bf, 16}, :affine},
        {128, 2, 12, 128, 133, 64, {:f, 16}, :affine},
        {512, 4, 16, 64, 64, 64, {:bf, 16}, :symmetric}
      ]

      for {m, k_top, e, h, h_out, inter, dtype, mode} <- configs do
        x = deterministic_tensor({m, h}, dtype, m * 7 + h, 0.35)
        rw = deterministic_tensor({e, h}, dtype, e * 19 + h, 0.25)

        g_qw =
          Quantization.quantize(deterministic_tensor({e, inter, h}, dtype, 701 + m, 0.25),
            bits: 4,
            group_size: 64,
            mode: mode
          )

        u_qw =
          Quantization.quantize(deterministic_tensor({e, inter, h}, dtype, 702 + m, 0.25),
            bits: 4,
            group_size: 64,
            mode: mode
          )

        d_scale = if m == 512 and dtype == {:bf, 16}, do: 0.85, else: 0.25

        d_qw =
          Quantization.quantize(deterministic_tensor({e, h_out, inter}, dtype, 703 + m, d_scale),
            bits: 4,
            group_size: 64,
            mode: mode
          )

        res = deterministic_tensor({m, h_out}, dtype, 704 + m, 0.25)

        fun = fn xv, rwv, gq, uq, dq, rv ->
          logits = Nx.dot(Nx.as_type(xv, :f32), [1], Nx.as_type(rwv, :f32), [1])
          {vals, idx} = Nx.top_k(logits, k: k_top)
          vm = Nx.reduce_max(vals, axes: [-1], keep_axes: true)
          ve = Nx.exp(Nx.subtract(vals, vm))
          wts = Nx.divide(ve, Nx.sum(ve, axes: [-1], keep_axes: true))
          g = Quantization.gather_matmul(xv, gq, idx)
          u = Quantization.gather_matmul(xv, uq, idx)
          mid = Nx.multiply(Nx.multiply(g, Nx.sigmoid(g)), u)
          d = Quantization.gather_matmul(mid, dq, idx)
          comb = Nx.sum(Nx.multiply(Nx.as_type(d, :f32), Nx.new_axis(wts, -1)), axes: [1])
          Nx.as_type(Nx.add(comb, Nx.as_type(rv, :f32)), dtype)
        end

        ref = fun.(x, rw, g_qw, u_qw, d_qw, res)
        tol = if dtype == {:bf, 16}, do: {5.0e-2, 5.0e-2}, else: {1.5e-2, 1.5e-2}

        if m == 512 and dtype == {:bf, 16} do
          # Sensitivity check: dropping expert 2 must exceed tol by >= 5x so multi-tile experts
          # cannot silently drop work beneath the BF16 tolerance floor.
          zero_e2 = Nx.broadcast(Nx.tensor(0.0, type: dtype, backend: Nx.BinaryBackend), {1, h_out, inter})
          d_raw_e2_zero =
            deterministic_tensor({e, h_out, inter}, dtype, 703 + m, d_scale)
            |> Nx.put_slice([2, 0, 0], zero_e2)

          d_qw_no_e2 = Quantization.quantize(d_raw_e2_zero, bits: 4, group_size: 64, mode: mode)
          ref_no_e2 = fun.(x, rw, g_qw, u_qw, d_qw_no_e2, res)
          assert max_abs_diff(ref, ref_no_e2) > elem(tol, 0) * 5.0
        end

        compiled =
          DarkFlameMaster.compile(
            fun,
            [
              Nx.to_template(x),
              Nx.to_template(rw),
              Nx.to_template(g_qw),
              Nx.to_template(u_qw),
              Nx.to_template(d_qw),
              Nx.donatable(Nx.to_template(res))
            ],
            compile_opts
          )

        got =
          compiled.(
            to_gpu(x),
            to_gpu(rw),
            transfer_qw(g_qw),
            transfer_qw(u_qw),
            transfer_qw(d_qw),
            Nx.donatable(to_gpu(res))
          )

        assert_allclose(got, ref, dtype, tol)
      end
    end

    @tag :gpu
    test "heavily skewed routing (all tokens -> 1 expert, multi-tile count > 64, empty experts, lhs_indexed)" do
      compile_opts =
        if metal4_enabled?(), do: [device: :gpu, metal4_native: true], else: [device: :gpu]

      e = 16
      h = 128
      n_out = 131
      m = 48
      k_top = 4
      x = deterministic_tensor({m, h}, {:bf, 16}, 801, 0.3)

      qw =
        Quantization.quantize(deterministic_tensor({e, n_out, h}, {:bf, 16}, 802, 0.25),
          bits: 4,
          group_size: 64,
          mode: :affine
        )

      # Case 1: ALL 192 pairs -> expert 5 (6 full 32-row NAX tiles, 15 empty experts!)
      all_to_one = Nx.broadcast(Nx.tensor(5, type: :s32, backend: Nx.BinaryBackend), {m, k_top})

      # Case 2: Mixed counts covering every tile regime in one dispatch:
      # expert 0: 3 pairs (single-SG <= 16), expert 2: 19 pairs (dual-SG 17..32),
      # expert 7: 45 pairs (2 tiles: 32 + 13), expert 11: 125 pairs (4 tiles: 32*3 + 29), others: 0
      mixed_list =
        List.duplicate(0, 3) ++
          List.duplicate(2, 19) ++
          List.duplicate(7, 45) ++
          List.duplicate(11, 125)

      mixed_s64 =
        Nx.tensor(mixed_list, type: :s64, backend: Nx.BinaryBackend)
        |> Nx.reshape({m, k_top})

      fun = fn xv, qwv, ri -> Quantization.gather_matmul(xv, qwv, ri) end

      for idx <- [all_to_one, mixed_s64] do
        ref = fun.(x, qw, idx)

        compiled =
          DarkFlameMaster.compile(
            fun,
            [Nx.to_template(x), Nx.to_template(qw), Nx.to_template(idx)],
            compile_opts
          )

        got = compiled.(to_gpu(x), transfer_qw(qw), to_gpu(idx))
        assert_allclose(got, ref, {:bf, 16})
      end

      # Case 3: Prefill :lhs_indexed (pairs=96 > 64) with s32 lhs_indices + s64 rhs_indices
      lhs_vals = for i <- 0..95, do: rem(i * 7 + 3, m)
      rhs_vals = for i <- 0..95, do: if(i < 50, do: 3, else: rem(i, 4))
      lhs_idx = Nx.tensor(lhs_vals, type: :s32, backend: Nx.BinaryBackend)
      rhs_idx = Nx.tensor(rhs_vals, type: :s64, backend: Nx.BinaryBackend)

      fun_lhs = fn xv, qwv, li, ri ->
        Quantization.gather_matmul(xv, qwv, ri, lhs_indices: li)
      end

      ref_lhs = fun_lhs.(x, qw, lhs_idx, rhs_idx)

      compiled_lhs =
        DarkFlameMaster.compile(
          fun_lhs,
          [
            Nx.to_template(x),
            Nx.to_template(qw),
            Nx.to_template(lhs_idx),
            Nx.to_template(rhs_idx)
          ],
          compile_opts
        )

      got_lhs = compiled_lhs.(to_gpu(x), transfer_qw(qw), to_gpu(lhs_idx), to_gpu(rhs_idx))
      assert_allclose(got_lhs, ref_lhs, {:bf, 16})
    end

    @tag :gpu
    test "adversarial OOB expert IDs and OOB lhs_indices on prefill produce exact zeros safely" do
      compile_opts =
        if metal4_enabled?(), do: [device: :gpu, metal4_native: true], else: [device: :gpu]

      e = 6
      h = 128
      inter = 64
      m = 20
      k_top = 4
      x = deterministic_tensor({m, h}, {:bf, 16}, 901, 0.3)

      qw =
        Quantization.quantize(deterministic_tensor({e, inter, h}, {:bf, 16}, 902, 0.25),
          bits: 4,
          group_size: 64
        )

      # Mix valid experts (0..5 across single-SG and dual-SG counts) AND adversarial OOB values
      for {idx_type, bad_vals} <- [
            {{:s, 32}, [-1, e, e + 100, 2_147_483_647, -2_147_483_648]},
            {{:s, 64},
             [-1, e, 0xFFFF_FFFF, 9_223_372_036_854_775_807, -9_223_372_036_854_775_808]}
          ] do
        # 16 rows x 4 valid (including 20 hits on expert 1 -> dual-SG, 4 hits on expert 2 -> single-SG)
        # + 4 rows x 4 = 16 OOB slots (hitting sentinel bucket E!)
        valid_flat =
          List.duplicate(1, 20) ++
            List.duplicate(2, 4) ++
            List.duplicate(0, 12) ++
            List.duplicate(3, 12) ++
            List.duplicate(4, 8) ++
            List.duplicate(5, 8)

        oob_flat = for i <- 0..15, do: Enum.at(bad_vals, rem(i, length(bad_vals)))

        rhs_idx =
          Nx.tensor(valid_flat ++ oob_flat, type: idx_type, backend: Nx.BinaryBackend)
          |> Nx.reshape({m, k_top})

        fun = fn xv, qwv, ri -> Quantization.gather_matmul(xv, qwv, ri) end
        ref = fun.(x, qw, rhs_idx)

        compiled =
          DarkFlameMaster.compile(
            fun,
            [Nx.to_template(x), Nx.to_template(qw), Nx.to_template(rhs_idx)],
            compile_opts
          )

        got = compiled.(to_gpu(x), transfer_qw(qw), to_gpu(rhs_idx))
        assert_allclose(got, ref, {:bf, 16})

        # Tail 4 rows (rows 16..19) are 100% OOB -> strictly all 0.0
        oob_slice =
          got
          |> Nx.backend_copy(Nx.BinaryBackend)
          |> Nx.slice([16, 0, 0], [4, k_top, inter])
          |> to_host_f32()

        assert Enum.all?(oob_slice, &(&1 == 0.0))
      end

      # Also OOB lhs_indices hitting both single-SG (expert 0: 4 pairs) and multi-tile (expert 1: 72 pairs)
      lhs_bad_vals =
        [-1, m, 0, 2_147_483_647] ++
          for i <- 0..71 do
            if rem(i, 9) == 0, do: -5, else: if(rem(i, 9) == 1, do: m + 7, else: rem(i, m))
          end

      rhs_lhs_vals = List.duplicate(0, 4) ++ List.duplicate(1, 72)
      lhs_bad = Nx.tensor(lhs_bad_vals, type: :s32, backend: Nx.BinaryBackend)
      rhs_ok = Nx.tensor(rhs_lhs_vals, type: :s32, backend: Nx.BinaryBackend)

      fun_lhs = fn xv, qwv, li, ri ->
        Quantization.gather_matmul(xv, qwv, ri, lhs_indices: li)
      end

      ref_lhs = fun_lhs.(x, qw, lhs_bad, rhs_ok)

      c_lhs =
        DarkFlameMaster.compile(
          fun_lhs,
          [
            Nx.to_template(x),
            Nx.to_template(qw),
            Nx.to_template(lhs_bad),
            Nx.to_template(rhs_ok)
          ],
          compile_opts
        )

      got_lhs = c_lhs.(to_gpu(x), transfer_qw(qw), to_gpu(lhs_bad), to_gpu(rhs_ok))
      assert_allclose(got_lhs, ref_lhs, {:bf, 16})
    end

    @tag :gpu
    test "dynamic M MoE graph executes accurately at both M=1 (decode) and M=24 (prefill)" do
      compile_opts =
        if metal4_enabled?(), do: [device: :gpu, metal4_native: true], else: [device: :gpu]

      e = 12
      h = 128
      inter = 64

      rw = deterministic_tensor({e, h}, {:bf, 16}, 950, 0.25)

      g_qw =
        Quantization.quantize(deterministic_tensor({e, inter, h}, {:bf, 16}, 951, 0.2),
          bits: 4,
          group_size: 64
        )

      u_qw =
        Quantization.quantize(deterministic_tensor({e, inter, h}, {:bf, 16}, 952, 0.2),
          bits: 4,
          group_size: 64
        )

      d_qw =
        Quantization.quantize(deterministic_tensor({e, h, inter}, {:bf, 16}, 953, 0.2),
          bits: 4,
          group_size: 64
        )

      fun = fn xv, rwv, gq, uq, dq ->
        logits = Nx.dot(Nx.as_type(xv, :f32), [1], Nx.as_type(rwv, :f32), [1])
        {vals, idx} = Nx.top_k(logits, k: 4)
        vm = Nx.reduce_max(vals, axes: [-1], keep_axes: true)
        ve = Nx.exp(Nx.subtract(vals, vm))
        wts = Nx.divide(ve, Nx.sum(ve, axes: [-1], keep_axes: true))
        g = Quantization.gather_matmul(xv, gq, idx)
        u = Quantization.gather_matmul(xv, uq, idx)
        mid = Nx.multiply(Nx.multiply(g, Nx.sigmoid(g)), u)
        d = Quantization.gather_matmul(mid, dq, idx)

        Nx.as_type(
          Nx.sum(Nx.multiply(Nx.as_type(d, :f32), Nx.new_axis(wts, -1)), axes: [1]),
          :bf16
        )
      end

      compiled =
        DarkFlameMaster.compile(
          fun,
          [
            DarkFlameMaster.dyn({:m, h}, :bf16),
            Nx.to_template(rw),
            Nx.to_template(g_qw),
            Nx.to_template(u_qw),
            Nx.to_template(d_qw)
          ],
          compile_opts
        )

      rw_g = to_gpu(rw)
      g_g = transfer_qw(g_qw)
      u_g = transfer_qw(u_qw)
      d_g = transfer_qw(d_qw)

      for m <- [1, 24] do
        x = deterministic_tensor({m, h}, {:bf, 16}, 960 + m, 0.3)
        ref = fun.(x, rw, g_qw, u_qw, d_qw)
        got = compiled.(to_gpu(x), rw_g, g_g, u_g, d_g)
        assert_allclose(got, ref, {:bf, 16}, {5.0e-2, 5.0e-2})
      end
    end

    @tag :gpu
    test "shared MoE routing plan combines broadcast_t t_dim requirements across consumers in any order" do
      compile_opts =
        if metal4_enabled?(), do: [device: :gpu, metal4_native: true], else: [device: :gpu]

      e = 8
      h = 64
      inter = 64

      qw1 =
        Quantization.quantize(deterministic_tensor({e, inter, h}, {:bf, 16}, 971, 0.25),
          bits: 4,
          group_size: 64
        )

      qw2 =
        Quantization.quantize(deterministic_tensor({e, inter, h}, {:bf, 16}, 972, 0.25),
          bits: 4,
          group_size: 64
        )

      # pairs = 64: x1 uses t_dim = 8 (ceil_div(64, 8) == 8 <= 8) while x2 uses t_dim = 4
      # (ceil_div(64, 4) == 16 > 8), sharing the same rhs_indices buffer via zero-copy reshape.
      x1 = deterministic_tensor({8, 1, h}, {:bf, 16}, 973, 0.3)
      x2 = deterministic_tensor({16, 1, h}, {:bf, 16}, 974, 0.3)

      rhs_idx =
        Nx.tensor(for(i <- 0..63, do: rem(i * 3 + 1, e)),
          type: :s32,
          backend: Nx.BinaryBackend
        )
        |> Nx.reshape({8, 8})

      fun_8_then_4 = fn xv1, xv2, q1, q2, ri ->
        y1 = Quantization.gather_matmul(xv1, q1, ri)
        y2 = Quantization.gather_matmul(xv2, q2, Nx.reshape(ri, {16, 4}))
        {y1, y2}
      end

      fun_4_then_8 = fn xv1, xv2, q1, q2, ri ->
        y2 = Quantization.gather_matmul(xv2, q2, Nx.reshape(ri, {16, 4}))
        y1 = Quantization.gather_matmul(xv1, q1, ri)
        {y2, y1}
      end

      {ref1, ref2} = fun_8_then_4.(x1, x2, qw1, qw2, rhs_idx)

      tmpls = [
        Nx.to_template(x1),
        Nx.to_template(x2),
        Nx.to_template(qw1),
        Nx.to_template(qw2),
        Nx.to_template(rhs_idx)
      ]

      # Verify graph lowering genuinely visits t_dim=8 before t_dim=4 vs t_dim=4 before t_dim=8
      gather_t_dims = fn fun ->
        {g, _s} = DarkFlameMaster.Dynamic.build_graph(fun, tmpls, device: :gpu)

        g.nodes
        |> Map.values()
        |> Enum.filter(&(&1.op == :gather_quant_matmul))
        |> Enum.sort_by(& &1.id)
        |> Enum.map(& &1.t_dim)
      end

      assert gather_t_dims.(fun_8_then_4) == [8, 4]
      assert gather_t_dims.(fun_4_then_8) == [4, 8]

      x1_g = to_gpu(x1)
      x2_g = to_gpu(x2)
      q1_g = transfer_qw(qw1)
      q2_g = transfer_qw(qw2)
      ri_g = to_gpu(rhs_idx)

      for {fun, swapped?} <- [{fun_8_then_4, false}, {fun_4_then_8, true}] do
        if metal4_enabled?() do
          kids = compile_plan_kids(fun, tmpls)
          assert kids == [155, 156, 156]
          refute 147 in kids
        end

        m4_before = Metal4Plan.bridge_info()
        compiled = DarkFlameMaster.compile(fun, tmpls, compile_opts)
        raw_out = compiled.(x1_g, x2_g, q1_g, q2_g, ri_g)
        {got1, got2} = if swapped?, do: {elem(raw_out, 1), elem(raw_out, 0)}, else: raw_out
        m4_after = Metal4Plan.bridge_info()

        assert Map.get(m4_after, :fallback_count, 0) == Map.get(m4_before, :fallback_count, 0)
        assert_allclose(got1, ref1, {:bf, 16}, {5.0e-2, 5.0e-2})
        assert_allclose(got2, ref2, {:bf, 16}, {5.0e-2, 5.0e-2})
      end
    end
  end
end
