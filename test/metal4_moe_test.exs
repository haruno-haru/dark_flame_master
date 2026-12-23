defmodule DarkFlameMaster.Metal4MoeTest do
  use ExUnit.Case, async: false

  alias DarkFlameMaster.{Backend, Donation, Dynamic, GPU, Metal4Plan}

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

  defp assert_allclose(a, b, type) do
    al = to_host_f32(a)
    bl = to_host_f32(b)
    assert length(al) == length(bl)
    {atol, rtol} = tol_pair(type)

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
end
