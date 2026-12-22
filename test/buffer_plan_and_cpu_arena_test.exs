defmodule DarkFlameMaster.BufferPlanAndCpuArenaTest do
  use ExUnit.Case, async: false

  import Nx.Defn
  import DarkFlameMaster.Sigil

  alias DarkFlameMaster.{AOT, BufferPlan, Codegen, Dynamic, Kernel, Quantization, Toolchain}

  defn cpu_arena_while_swap(a, b, n) do
    {i, x, y, _n} =
      while {i = Nx.tensor(0, type: :s32), x = a, y = b, n}, Nx.less(i, n) do
        {Nx.add(i, 1), Nx.add(y, 1.0), Nx.multiply(x, 2.0), n}
      end

    {i, x, y}
  end

  defn cpu_arena_while_direct_swap(a, b, n) do
    {i, x, y, _n} =
      while {i = Nx.tensor(0, type: :s32), x = a, y = b, n}, Nx.less(i, n) do
        {Nx.add(i, 1), y, x, n}
      end

    {i, x, y}
  end

  defn cpu_arena_while_alias_swap(a, b, n) do
    # Genuine shape-changing :view_alias swap: x is {2, 4}, y is {4, 2}
    {i, x, y, _n} =
      while {i = Nx.tensor(0, type: :s32), x = a, y = b, n}, Nx.less(i, n) do
        {Nx.add(i, 1), Nx.reshape(y, {2, 4}), Nx.reshape(x, {4, 2}), n}
      end

    {i, x, y}
  end

  defn cpu_arena_cond_overlay(flag, x) do
    cond do
      Nx.greater(flag, 0) ->
        a = Nx.sum(Nx.exp(x), axes: [-1], keep_axes: true)
        b = Nx.divide(Nx.exp(x), a)
        Nx.add(b, Nx.sin(x))

      true ->
        c = Nx.reduce_max(Nx.abs(x), axes: [-1], keep_axes: true)
        d = Nx.multiply(x, Nx.rsqrt(Nx.add(c, 1.0)))
        Nx.subtract(d, Nx.cos(x))
    end
  end

  defn cpu_arena_cond_lazy(flag, x) do
    n = Nx.axis_size(x, 0)

    cond do
      Nx.greater(flag, 0) ->
        Nx.sum(Nx.broadcast(Nx.reshape(x, {n, 1, 1, 1}), {n, n, n, n}))

      true ->
        Nx.sum(x)
    end
  end

  defn cpu_arena_while_lazy_cond(flag, x) do
    n = Nx.axis_size(x, 0)

    {i, _side, acc, _flag, _x} =
      while {i = Nx.tensor(0, type: :s32), side = Nx.tensor(0.0, type: :f32),
             acc = Nx.tensor(0.0, type: :f32), flag, x},
            Nx.less(i, 3) do
        # Materialized temp before :cond (forced non-inlined by non-fusible consumer)
        captured = Nx.add(acc, Nx.sum(x))
        next_side = Nx.add(side, Nx.sum(Nx.add(x, captured)))

        val =
          cond do
            Nx.greater(flag, 0) ->
              captured

            true ->
              Nx.sum(Nx.broadcast(Nx.reshape(x, {n, 1, 1, 1}), {n, n, n, n}))
          end

        {Nx.add(i, 1), next_side, val, flag, x}
      end

    {i, acc}
  end

  defp assert_close(actual, expected, tol \\ 1.0e-4) do
    a = actual |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.as_type(:f32)
    e = expected |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.as_type(:f32)
    diff = a |> Nx.subtract(e) |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number()
    assert diff <= tol, "expected max abs diff <= #{tol}, got #{diff}"
  end

  defp eval_ref(fun, args) do
    Nx.Defn.jit_apply(fun, args, compiler: Nx.Defn.Evaluator)
  end

  defp run_poisoned!(fun, args, min_poisons \\ 2) do
    templates = Enum.map(args, &Nx.template(Nx.shape(&1), Nx.type(&1)))

    src =
      Dynamic.to_mojo_internal(fun, templates,
        device: :cpu,
        __poison_cpu_workspace__: true
      )

    poison_hits = length(Regex.scan(~r/c_int\(255\)/, src))

    assert poison_hits >= min_poisons,
           "expected >= #{min_poisons} poisoned CPU workspace memset c_int(255) calls (alloc + per-birth-stage), got #{poison_hits}"

    Dynamic.jit_apply_internal(fun, args,
      device: :cpu,
      __poison_cpu_workspace__: true
    )
  end

  defp compile_poisoned!(fun, template_args, min_poisons \\ 2) do
    src =
      Dynamic.to_mojo_internal(fun, template_args,
        device: :cpu,
        __poison_cpu_workspace__: true
      )

    poison_hits = length(Regex.scan(~r/c_int\(255\)/, src))

    assert poison_hits >= min_poisons,
           "expected >= #{min_poisons} poisoned CPU workspace memset c_int(255) calls (alloc + per-birth-stage), got #{poison_hits}"

    {Dynamic.compile_internal(fun, template_args,
       device: :cpu,
       __poison_cpu_workspace__: true
     ), src}
  end

  describe "CPU single workspace arena, NaN/0xFF poisoning, and standalone AOT" do
    test "multi-layer MLP uses exactly one _DfmCpuBuf[UInt8] workspace and zero _DfmCpuTempArena" do
      mlp = fn x, w1, w2 ->
        Enum.reduce(1..6, x, fn _, h ->
          h1 = Nx.dot(h, w1) |> Nx.sigmoid()
          h2 = Nx.dot(h1, w2)
          Nx.add(h, h2)
        end)
      end

      x = Nx.template({4, 64}, :f32)
      w1 = Nx.template({64, 128}, :f32)
      w2 = Nx.template({128, 64}, :f32)

      graph = DarkFlameMaster.to_graph(mlp, [x, w1, w2], device: :cpu)
      naive_bytes = Enum.reduce(graph.temp_buffers, 0, &(&2 + BufferPlan.align_up(&1.bytes, 64)))
      ws = Codegen.CPU.workspace_layout(graph)
      assert length(graph.temp_buffers) >= 10
      assert ws.total_bytes < div(naive_bytes, 3)

      src = Codegen.CPU.generate(graph)
      refute src =~ "_DfmCpuTempArena"
      refute src =~ "List["
      assert length(Regex.scan(~r/var _dfm_ws_buf = _DfmCpuBuf\[UInt8\]\(/, src)) == 1
    end

    test "0xFF NaN-poisoned CPU workspace matches reference across reductions, scatters, conv, linalg, quant, cond, while, view aliases, empty extents, and custom kernels" do
      key = Nx.Random.key(909)
      {x_mat, key} = Nx.Random.normal(key, 0.0, 0.5, shape: {8, 16}, type: :f32)
      {w_mat, key} = Nx.Random.normal(key, 0.0, 0.3, shape: {16, 16}, type: :f32)

      # 1. Chained reductions + elementwise + view_alias (including complex element offsets)
      f_red_alias = fn x ->
        a = Nx.exp(x)
        b = Nx.sum(a, axes: [-1], keep_axes: true)
        c = Nx.divide(a, b)
        d = Nx.reduce_max(c, axes: [0])
        e = Nx.reduce_min(c, axes: [0])
        p = Nx.product(Nx.add(c, 1.0), axes: [0])
        s = Nx.slice(Nx.reshape(c, {16, 8}), [2, 0], [4, 8]) |> Nx.sum(axes: [0])
        Nx.add(Nx.add(d, e), Nx.add(p, Nx.pad(s, 0.0, [{0, 8, 0}])))
      end

      assert_close(
        run_poisoned!(f_red_alias, [x_mat]),
        eval_ref(f_red_alias, [x_mat])
      )

      # Complex slice view_alias offset inside poisoned workspace
      {cr, key} = Nx.Random.normal(key, 0.0, 0.5, shape: {4, 8}, type: :f32)
      {ci, key} = Nx.Random.normal(key, 0.0, 0.5, shape: {4, 8}, type: :f32)

      f_complex_alias = fn r, i ->
        z = Nx.complex(r, i)
        z2 = Nx.multiply(z, Nx.conjugate(z))
        sl = Nx.slice(z2, [1, 0], [2, 8])
        Nx.real(Nx.fft(sl))
      end

      assert_close(
        run_poisoned!(f_complex_alias, [cr, ci]),
        eval_ref(f_complex_alias, [cr, ci]),
        1.0e-3
      )

      # 2. Scatters: indexed_add, indexed_put, window_scatter_max, window_scatter_min
      f_scatter = fn x ->
        base = Nx.add(x, 0.25)
        idx = Nx.tensor([[0], [3], [3], [7]], type: :s32)
        upd = Nx.broadcast(Nx.tensor(1.5, type: :f32), {4, 16})
        s1 = Nx.indexed_add(base, idx, upd)
        s2 = Nx.indexed_put(s1, Nx.tensor([[1], [6]], type: :s32), Nx.broadcast(2.0, {2, 16}))

        w_in = Nx.reshape(s2, {1, 1, 8, 16})
        w_src = Nx.broadcast(Nx.tensor(0.5, type: :f32), {1, 1, 4, 8})

        ws_max =
          Nx.window_scatter_max(w_in, w_src, 0.0, {1, 1, 2, 2}, strides: [1, 1, 2, 2])

        ws_min =
          Nx.window_scatter_min(w_in, w_src, 0.0, {1, 1, 2, 2}, strides: [1, 1, 2, 2])

        Nx.add(ws_max, ws_min)
      end

      assert_close(
        run_poisoned!(f_scatter, [x_mat]),
        eval_ref(f_scatter, [x_mat])
      )

      # 3. Conv forward + backward (dx and dw)
      {cx, key} = Nx.Random.normal(key, 0.0, 0.4, shape: {2, 4, 8, 8}, type: :f32)
      {ck, key} = Nx.Random.normal(key, 0.0, 0.3, shape: {6, 4, 3, 3}, type: :f32)

      f_conv_grad = fn x, k ->
        Nx.Defn.grad({x, k}, fn {xx, kk} ->
          y = Nx.conv(Nx.sigmoid(xx), kk, strides: [1, 1], padding: :same)
          Nx.sum(Nx.multiply(y, y))
        end)
      end

      {got_dx, got_dw} = run_poisoned!(f_conv_grad, [cx, ck])
      {ref_dx, ref_dw} = eval_ref(f_conv_grad, [cx, ck])
      assert_close(got_dx, ref_dx, 1.0e-3)
      assert_close(got_dw, ref_dw, 1.0e-3)

      # 4. Linalg (cholesky, solve, qr, eigh, svd)
      {m_raw, key} = Nx.Random.normal(key, 0.0, 0.4, shape: {6, 6}, type: :f32)
      {rhs, key} = Nx.Random.normal(key, 0.0, 0.4, shape: {6, 3}, type: :f32)

      f_linalg = fn m, b ->
        spd = Nx.add(Nx.dot(m, [1], m, [1]), Nx.multiply(Nx.eye({6, 6}, type: :f32), 4.0))
        l = Nx.LinAlg.cholesky(spd)
        sol = Nx.LinAlg.solve(spd, b)
        {q, r} = Nx.LinAlg.qr(m)
        {evals, _evecs} = Nx.LinAlg.eigh(spd)
        {_u, s, _vt} = Nx.LinAlg.svd(m)
        {l, sol, Nx.dot(q, r), evals, s}
      end

      {gl, gsol, gqr, gevals, gs} = run_poisoned!(f_linalg, [m_raw, rhs])

      {rl, rsol, rqr, revals, rs} =
        DarkFlameMaster.jit_apply(f_linalg, [m_raw, rhs], device: :cpu)

      assert_close(gl, rl, 1.0e-3)
      assert_close(gsol, rsol, 1.0e-3)
      assert_close(gqr, rqr, 1.0e-3)
      assert_close(gevals, revals, 1.0e-3)
      assert_close(gs, rs, 1.0e-3)

      # 5. Quantization (dense W4 + MoE gather_matmul)
      {qx, key} = Nx.Random.normal(key, 0.0, 0.3, shape: {4, 64}, type: :f32)
      {qw, key} = Nx.Random.normal(key, 0.0, 0.3, shape: {32, 64}, type: :f32)
      qweight = Quantization.quantize(qw, bits: 4, group_size: 32)

      f_quant = fn x, qwt ->
        h = Nx.add(x, 0.1)
        Quantization.matmul(h, qwt) |> Nx.sigmoid()
      end

      src_q =
        Dynamic.to_mojo_internal(f_quant, [qx, qweight],
          device: :cpu,
          __poison_cpu_workspace__: true
        )

      assert length(Regex.scan(~r/c_int\(255\)/, src_q)) >= 2

      got_q =
        Dynamic.jit_apply_internal(f_quant, [qx, qweight],
          device: :cpu,
          __poison_cpu_workspace__: true
        )

      ref_q = DarkFlameMaster.jit_apply(f_quant, [qx, qweight], device: :cpu)
      assert_close(got_q, ref_q, 1.0e-4)

      {moe_w, _key} = Nx.Random.normal(key, 0.0, 0.2, shape: {4, 32, 64}, type: :f32)
      moe_qw = Quantization.quantize(moe_w, bits: 4, group_size: 32)
      rhs_idx = Nx.tensor([[0, 2], [1, 3], [2, 0], [3, 1]], type: :s32)

      f_moe = fn x, qwt, ridx ->
        h = Nx.reshape(Nx.add(x, 0.05), {4, 1, 64})
        Quantization.gather_matmul(h, qwt, ridx) |> Nx.sigmoid()
      end

      src_moe =
        Dynamic.to_mojo_internal(f_moe, [qx, moe_qw, rhs_idx],
          device: :cpu,
          __poison_cpu_workspace__: true
        )

      assert length(Regex.scan(~r/c_int\(255\)/, src_moe)) >= 2

      got_moe =
        Dynamic.jit_apply_internal(f_moe, [qx, moe_qw, rhs_idx],
          device: :cpu,
          __poison_cpu_workspace__: true
        )

      ref_moe = DarkFlameMaster.jit_apply(f_moe, [qx, moe_qw, rhs_idx], device: :cpu)
      assert_close(got_moe, ref_moe, 1.0e-4)

      # 6. :cond overlay & :while (including direct and genuine shape-changing :view_alias swaps)
      for flag_val <- [1.0, -1.0] do
        flag = Nx.tensor(flag_val, type: :f32)

        assert_close(
          run_poisoned!(&cpu_arena_cond_overlay/2, [flag, x_mat]),
          eval_ref(&cpu_arena_cond_overlay/2, [flag, x_mat])
        )
      end

      a0 = Nx.iota({2, 4}, type: :f32)
      b0 = Nx.add(Nx.iota({2, 4}, type: :f32), 100.0)
      b0_42 = Nx.reshape(b0, {4, 2})

      for {fun, args} <- [
            {&cpu_arena_while_swap/3, [a0, b0, Nx.tensor(5, type: :s32)]},
            {&cpu_arena_while_direct_swap/3, [a0, b0, Nx.tensor(3, type: :s32)]},
            {&cpu_arena_while_alias_swap/3, [a0, b0_42, Nx.tensor(3, type: :s32)]}
          ] do
        {gi, gx, gy} = run_poisoned!(fun, args)
        {ri, rx, ry} = eval_ref(fun, args)
        assert Nx.to_number(gi) == Nx.to_number(ri)
        assert_close(gx, rx)
        assert_close(gy, ry)
      end

      # 7. Zero-size tensor and gather from empty indexed axis (must produce 0, never 0xFF poison)
      empty_in = Nx.tensor([], type: :f32) |> Nx.reshape({0, 4})
      g_idx = Nx.tensor([[0], [1]], type: :s32)

      f_empty_gather = fn x, idx ->
        tmp = Nx.add(x, 1.0)
        Nx.gather(tmp, idx, axes: [0])
      end

      got_eg = run_poisoned!(f_empty_gather, [empty_in, g_idx], 1)
      assert Nx.shape(got_eg) == {2, 4}
      assert_close(got_eg, Nx.broadcast(Nx.tensor(0.0, type: :f32), {2, 4}), 0.0)

      # 8. Dynamic empty-extent :any / :all reduction reusing a written arena slot MUST return identity
      f_dyn_empty_any1 = fn a, b ->
        c = Nx.concatenate([Nx.exp(a), Nx.add(a, 3.0), Nx.add(b, 5.0)])
        m = Nx.greater(a[1..-1//1], b[1..-1//1])
        {c, Nx.any(m), Nx.all(m)}
      end

      any1_src =
        Dynamic.to_mojo_internal(
          f_dyn_empty_any1,
          [DarkFlameMaster.dyn({:n}, :f32), DarkFlameMaster.dyn({:n}, :f32)],
          device: :cpu,
          __poison_cpu_workspace__: true
        )

      assert any1_src =~ "c_int(255)"
      assert any1_src =~ "if _rtot_"

      {:ok, k_any1} = Kernel.compile(any1_src, abi: :entry)
      a1_bin = <<2.0::float-little-32>>
      b1_bin = <<1.0::float-little-32>>

      {:ok, [out_c1_bin, out_any1_bin, out_all1_bin]} =
        Kernel.invoke(k_any1, [a1_bin, b1_bin], [12, 1, 1], {1})

      assert byte_size(out_c1_bin) == 12
      assert out_any1_bin == <<0>>
      assert out_all1_bin == <<1>>

      # 9. Cross-entropy (soft and idx) with cols == 0 writes 0, never stale 0xFF poison
      f_ce_soft = fn logits, targets ->
        mx = Nx.reduce_max(logits, axes: [-1], keep_axes: true)
        sh = Nx.subtract(logits, mx)
        lp = Nx.subtract(sh, Nx.log(Nx.sum(Nx.exp(sh), axes: [-1], keep_axes: true)))
        ce = Nx.negate(Nx.sum(Nx.multiply(targets, lp), axes: [-1]))
        Nx.add(ce, 1.0)
      end

      ce_soft_src =
        Dynamic.to_mojo_internal(
          f_ce_soft,
          [DarkFlameMaster.dyn({4, :c}, :f32), DarkFlameMaster.dyn({4, :c}, :f32)],
          device: :cpu,
          __poison_cpu_workspace__: true
        )

      assert ce_soft_src =~ "c_int(255)"
      assert ce_soft_src =~ "elif _rows_"
      {:ok, k_ce_soft} = Kernel.compile(ce_soft_src, abi: :entry)
      {:ok, [ce_soft_out]} = Kernel.invoke(k_ce_soft, [<<0::32>>, <<0::32>>], [16], {0})

      assert ce_soft_out ==
               <<1.0::float-little-32, 1.0::float-little-32, 1.0::float-little-32,
                 1.0::float-little-32>>

      # Direct empty soft cross-entropy with folded outer negation MUST emit -0.0 (0x80000000)
      f_ce_soft_neg0 = fn logits, targets ->
        mx = Nx.reduce_max(logits, axes: [-1], keep_axes: true)
        sh = Nx.subtract(logits, mx)
        lp = Nx.subtract(sh, Nx.log(Nx.sum(Nx.exp(sh), axes: [-1], keep_axes: true)))
        Nx.negate(Nx.sum(Nx.multiply(targets, lp), axes: [-1]))
      end

      ce_neg0_src =
        Dynamic.to_mojo_internal(
          f_ce_soft_neg0,
          [DarkFlameMaster.dyn({4, :c}, :f32), DarkFlameMaster.dyn({4, :c}, :f32)],
          device: :cpu,
          __poison_cpu_workspace__: true
        )

      assert ce_neg0_src =~ "Float32(-0.0)"
      {:ok, k_ce_neg0} = Kernel.compile(ce_neg0_src, abi: :entry)
      {:ok, [ce_neg0_out]} = Kernel.invoke(k_ce_neg0, [<<0::32>>, <<0::32>>], [16], {0})
      neg_zero_word = <<0x80000000::unsigned-little-32>>
      assert ce_neg0_out == :binary.copy(neg_zero_word, 4)

      f_ce_idx = fn logits, indices ->
        mx = Nx.reduce_max(logits, axes: [-1], keep_axes: true)
        sh = Nx.subtract(logits, mx)
        lse = Nx.add(mx, Nx.log(Nx.sum(Nx.exp(sh), axes: [-1], keep_axes: true)))
        picked = Nx.take_along_axis(logits, Nx.reshape(indices, {4, 1}), axis: -1)
        ce = Nx.squeeze(Nx.subtract(lse, picked), axes: [-1])
        Nx.add(ce, 1.0)
      end

      ce_idx_src =
        Dynamic.to_mojo_internal(
          f_ce_idx,
          [DarkFlameMaster.dyn({4, :c}, :f32), Nx.template({4}, :s32)],
          device: :cpu,
          __poison_cpu_workspace__: true
        )

      assert ce_idx_src =~ "c_int(255)"
      assert ce_idx_src =~ "elif _rows_"
      {:ok, k_ce_idx} = Kernel.compile(ce_idx_src, abi: :entry)

      idx4_bin =
        <<0::signed-little-32, 0::signed-little-32, 0::signed-little-32, 0::signed-little-32>>

      {:ok, [ce_idx_out]} = Kernel.invoke(k_ce_idx, [<<0::32>>, idx4_bin], [16], {0})

      assert ce_idx_out ==
               <<1.0::float-little-32, 1.0::float-little-32, 1.0::float-little-32,
                 1.0::float-little-32>>

      # 10. Dynamic shapes with checked signed i64 workspace math, hoisted offsets, and (n-1)^4 overflow check
      dyn_fun = fn x, w ->
        h1 = Nx.dot(x, w) |> Nx.sigmoid()
        h2 = Nx.dot(h1, w) |> Nx.tanh()
        Nx.add(h1, h2)
      end

      {f_dyn, dyn_src} =
        compile_poisoned!(dyn_fun, [
          DarkFlameMaster.dyn({:m, 16}, :f32),
          Nx.template({16, 16}, :f32)
        ])

      assert dyn_src =~ "_dfm_ws_chk_size("
      assert dyn_src =~ "_dfm_ws_off_"

      for m <- [1, 4, 12] do
        xm = Nx.iota({m, 16}, type: :f32) |> Nx.multiply(0.05)
        assert_close(f_dyn.(xm, w_mat), eval_ref(dyn_fun, [xm, w_mat]))
      end

      # Live Mojo execution of (n - 1)^4 workspace overflow at n = 65537 must return error (-1),
      # never wrapping 2^64 to 0 and allocating a 1-byte arena.
      f_quartic = fn x ->
        s = x[1..-1//1]
        m = Nx.axis_size(s, 0)
        a = Nx.reshape(s, {m, 1, 1, 1})
        b = Nx.broadcast(a, {m, m, m, m})
        t = Nx.add(b, 1.0)
        Nx.sum(t)
      end

      q_src = DarkFlameMaster.to_mojo(f_quartic, [DarkFlameMaster.dyn({:n}, :f32)], device: :cpu)
      assert q_src =~ "_dfm_ws_chk_size("
      assert q_src =~ "_dfm_ws_chk_mul("
      {:ok, k_quartic} = Kernel.compile(q_src, abi: :entry)

      # At n = 3, (n - 1)^4 = 16 elements -> succeeds and sums 16 values
      x3 = for v <- [1.0, 2.0, 3.0], into: <<>>, do: <<v::float-little-32>>
      {:ok, [out_q3]} = Kernel.invoke(k_quartic, [x3], [4], {3})
      <<q3_val::float-little-32>> = out_q3
      assert_in_delta q3_val, 56.0, 1.0e-4

      # At n = 65537, (n - 1)^4 = 2^64 overflows Int64 -> dfm_entry returns -1 cleanly!
      x_65537 = :binary.copy(<<1.0::float-little-32>>, 65_537)
      assert {:error, {:kernel_error, -1}} = Kernel.invoke(k_quartic, [x_65537], [4], {65_537})

      # 11. Opaque custom CPU kernel gets targeted zero-init on ALL temp outputs,
      #     including when :zero_outputs only names a subset OR when :in_place is set
      #     (CPU temps never alias inputs via donation), AND user helpers named _dfm_ws_chk_*
      #     do not collide with compiler checked math helpers.
      dual_accum_kernel =
        ~MOJO"""
        def dual_accum(
            x: Pointer[Float32, MutAnyOrigin],
            dst0: Pointer[Float32, MutAnyOrigin],
            dst1: Pointer[Float32, MutAnyOrigin],
            n: Int64,
        ):
            for i in range(Int(n)):
                dst0[unsafe_offset=i] += x[unsafe_offset=i] + Float32(1.0)
                dst1[unsafe_offset=i] += x[unsafe_offset=i] + Float32(2.0)
        """

      f_custom = fn x ->
        {t0, t1} =
          DarkFlameMaster.mojo_kernel(
            [x],
            name: "cpu_arena_dual_accum",
            output: {Nx.template(Nx.shape(x), :f32), Nx.template(Nx.shape(x), :f32)},
            cpu: dual_accum_kernel,
            zero_outputs: [0],
            dynamic_args: [Nx.size(x)]
          )

        Nx.add(t0, t1)
      end

      x_vec = Nx.tensor([1.0, 2.0, 3.0, 4.0], type: :f32)
      got_ck = run_poisoned!(f_custom, [x_vec])
      assert_close(got_ck, Nx.tensor([5.0, 7.0, 9.0, 11.0], type: :f32))

      in_place_accum_kernel =
        ~MOJO"""
        def _dfm_ws_chk_add(a: Int, b: Int) -> Int:
            return a + b

        def ip_accum(
            x: Pointer[Float32, MutAnyOrigin],
            dst: Pointer[Float32, MutAnyOrigin],
            n: Int64,
        ):
            for i in range(_dfm_ws_chk_add(Int(n), 0)):
                dst[unsafe_offset=i] += x[unsafe_offset=i] + Float32(3.0)
        """

      f_ip_custom = fn x ->
        t =
          DarkFlameMaster.mojo_kernel(
            [x],
            name: "cpu_arena_ip_accum",
            output: Nx.template(Nx.shape(x), :f32),
            cpu: in_place_accum_kernel,
            cpu_symbol: "ip_accum",
            in_place: true,
            dynamic_args: [Nx.size(x)]
          )

        Nx.add(t, 1.0)
      end

      {c_ip, ip_src} = compile_poisoned!(f_ip_custom, [DarkFlameMaster.dyn({:n}, :f32)])
      assert ip_src =~ "_dfm_ws_chk_1_size("
      assert_close(c_ip.(x_vec), Nx.tensor([5.0, 6.0, 7.0, 8.0], type: :f32))
    end

    test "CPU :view_alias while WAR swap stages conflicted aliases in workspace arena" do
      t24 = Nx.template({2, 4}, :f32)
      t42 = Nx.template({4, 2}, :f32)
      tn = Nx.template({}, :s32)

      g_shape =
        DarkFlameMaster.to_graph(&cpu_arena_while_alias_swap/3, [t24, t42, tn], device: :cpu)

      [{:while, wst_shape}] = Enum.filter(g_shape.stages, &match?({:while, _}, &1))

      {alias_body_stages, aliased_ids} =
        Enum.map_reduce(wst_shape.body_sub.stages, MapSet.new(), fn
          {:fused_elem, %{nodes: [%{op: :reshape}], inputs: [src_id]} = fst}, acc ->
            va =
              {:view_alias,
               %{
                 id: fst.id,
                 out_node: fst.out_node,
                 src: src_id,
                 shape: fst.shape,
                 type: fst.type,
                 size: fst.size
               }}

            {va, MapSet.put(acc, fst.out_node)}

          other, acc ->
            {other, acc}
        end)

      assert Enum.count(alias_body_stages, &match?({:view_alias, _}, &1)) == 2

      alias_body_sub = %{
        wst_shape.body_sub
        | stages: alias_body_stages,
          local_buffers:
            Enum.reject(
              wst_shape.body_sub.local_buffers,
              &MapSet.member?(aliased_ids, &1.node_id)
            )
      }

      alias_stages =
        Enum.map(g_shape.stages, fn
          {:while, wst} -> {:while, %{wst | body_sub: alias_body_sub}}
          other -> other
        end)

      g_alias = %{g_shape | stages: alias_stages}
      ws = Codegen.CPU.workspace_layout(g_alias)
      assert map_size(ws.wswap_offsets) >= 1

      src = Codegen.CPU.generate(g_alias, __poison_cpu_workspace__: true)
      assert src =~ "_wswap_"
      {:ok, k} = Kernel.compile(src, abi: :entry)

      a0 = Nx.iota({2, 4}, type: :f32)
      b0 = Nx.add(Nx.iota({2, 4}, type: :f32), 100.0) |> Nx.reshape({4, 2})
      n3 = Nx.tensor(3, type: :s32)

      {:ok, [out_i, out_x, out_y]} =
        Kernel.invoke(k, [Nx.to_binary(a0), Nx.to_binary(b0), Nx.to_binary(n3)], [4, 32, 32], {})

      assert out_i == <<3::signed-little-32>>
      assert out_x == Nx.to_binary(b0)
      assert out_y == Nx.to_binary(a0)
    end

    test "public Dynamic.compile handles extreme slice strides, empty derived reductions/soft CE, zero-volume high-degree shapes, and untaken overflowing cond branches" do
      # 1. Extreme slice stride = Int64.MAX (must NOT overflow checked ceiling division)
      max_i64 = 9_223_372_036_854_775_807

      f_big_stride = fn x ->
        s = Nx.slice(x, [0], [Nx.axis_size(x, 0)], strides: [max_i64])
        Nx.add(s, 1.0)
      end

      c_stride =
        DarkFlameMaster.compile(f_big_stride, [DarkFlameMaster.dyn({:n}, :f32)], device: :cpu)

      assert_close(
        c_stride.(Nx.tensor([7.0, 9.0], type: :f32)),
        Nx.tensor([8.0], type: :f32),
        0.0
      )

      # 1b. Non-leading-axis Int64.MAX stride slice, dot, and sort emit 0 wrapping ceil_div lines
      f_2d_stride = fn x ->
        Nx.slice(x, [0, 0], [3, Nx.axis_size(x, 1)], strides: [1, max_i64]) |> Nx.add(1.0)
      end

      src_2d_stride =
        DarkFlameMaster.to_mojo(f_2d_stride, [DarkFlameMaster.dyn({3, :n}, :f32)], device: :cpu)

      refute src_2d_stride =~ "+ 9223372036854775806"

      c_2d_stride =
        DarkFlameMaster.compile(f_2d_stride, [DarkFlameMaster.dyn({3, :n}, :f32)], device: :cpu)

      assert_close(
        c_2d_stride.(Nx.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], type: :f32)),
        Nx.tensor([[2.0], [4.0], [6.0]], type: :f32),
        0.0
      )

      assert_close(
        c_2d_stride.(Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]], type: :f32)),
        Nx.tensor([[2.0], [5.0], [8.0]], type: :f32),
        0.0
      )

      f_stride_dot = fn x ->
        s = Nx.slice(x, [0, 0], [3, Nx.axis_size(x, 1)], strides: [1, max_i64])
        Nx.dot(s, [1], s, [1])
      end

      src_stride_dot =
        DarkFlameMaster.to_mojo(
          f_stride_dot,
          [DarkFlameMaster.dyn({3, :n}, :f32)],
          device: :cpu
        )

      refute src_stride_dot =~ "+ 9223372036854775806"

      f_stride_sort = fn x ->
        s = Nx.slice(x, [0, 0], [3, Nx.axis_size(x, 1)], strides: [1, max_i64])
        Nx.sort(s, axis: 1)
      end

      src_stride_sort =
        DarkFlameMaster.to_mojo(f_stride_sort, [DarkFlameMaster.dyn({3, :n}, :f32)], device: :cpu)

      refute src_stride_sort =~ "+ 9223372036854775806"

      # 1c. Valid INT64_MIN static slice and put_slice starts clamp to 0 without raising
      min_i64 = -9_223_372_036_854_775_808

      f_min_slice = fn x ->
        start = Nx.tensor(min_i64, type: :s64)
        Nx.slice(x, [start], [2])
      end

      c_min_slice =
        DarkFlameMaster.compile(f_min_slice, [Nx.template({6}, :f32)], device: :cpu)

      assert_close(
        c_min_slice.(Nx.tensor([0.0, 1.0, 2.0, 3.0, 4.0, 5.0], type: :f32)),
        Nx.tensor([0.0, 1.0], type: :f32),
        0.0
      )

      f_min_put = fn x, u ->
        start = Nx.tensor(min_i64, type: :s64)
        Nx.put_slice(x, [start], u)
      end

      c_min_put =
        DarkFlameMaster.compile(
          f_min_put,
          [Nx.template({4}, :f32), Nx.template({2}, :f32)],
          device: :cpu
        )

      assert_close(
        c_min_put.(
          Nx.tensor([0.0, 0.0, 0.0, 0.0], type: :f32),
          Nx.tensor([7.0, 8.0], type: :f32)
        ),
        Nx.tensor([7.0, 8.0, 0.0, 0.0], type: :f32),
        0.0
      )

      # 2. Public Dynamic.compile allows derived runtime-empty reductions & soft CE at n = 1
      f_empty_reds = fn x ->
        n = Nx.axis_size(x, 0)
        s = Nx.slice(x, [0], [n - 1])
        m = Nx.greater(s, 0.0)
        {Nx.sum(s), Nx.product(s), Nx.any(m), Nx.all(m)}
      end

      c_empty_reds =
        DarkFlameMaster.compile(f_empty_reds, [DarkFlameMaster.dyn({:n}, :f32)], device: :cpu)

      {e_sum, e_prod, e_any, e_all} = c_empty_reds.(Nx.tensor([7.0], type: :f32))
      assert Nx.to_number(e_sum) == 0.0
      assert Nx.to_number(e_prod) == 1.0
      assert Nx.to_number(e_any) == 0
      assert Nx.to_number(e_all) == 1

      f_empty_ce = fn logits, targets ->
        n = Nx.axis_size(logits, 1)
        l = Nx.slice(logits, [0, 0], [4, n - 1])
        t = Nx.slice(targets, [0, 0], [4, n - 1])
        mx = Nx.reduce_max(l, axes: [-1], keep_axes: true)
        sh = Nx.subtract(l, mx)
        lp = Nx.subtract(sh, Nx.log(Nx.sum(Nx.exp(sh), axes: [-1], keep_axes: true)))
        Nx.negate(Nx.sum(Nx.multiply(t, lp), axes: [-1]))
      end

      c_empty_ce =
        DarkFlameMaster.compile(
          f_empty_ce,
          [DarkFlameMaster.dyn({4, :n}, :f32), DarkFlameMaster.dyn({4, :n}, :f32)],
          device: :cpu
        )

      got_ce0 =
        c_empty_ce.(
          Nx.broadcast(Nx.tensor(1.0, type: :f32), {4, 1}),
          Nx.broadcast(Nx.tensor(1.0, type: :f32), {4, 1})
        )

      assert Nx.to_binary(got_ce0) == :binary.copy(<<0x80000000::unsigned-little-32>>, 4)

      # 3. Factored zero-volume tensor {m, m, m, m, n - 1} at {65536, 1} succeeds without overflow
      f_zero_vol = fn x ->
        {m, n} = Nx.shape(x)
        s = Nx.slice(x, [0, 0], [m, n - 1])
        y = Nx.broadcast(Nx.reshape(s, {m, 1, 1, 1, n - 1}), {m, m, m, m, n - 1})
        Nx.sum(y, axes: [0])
      end

      c_zv =
        DarkFlameMaster.compile(f_zero_vol, [DarkFlameMaster.dyn({:m, :n}, :f32)], device: :cpu)

      got_zv = c_zv.(Nx.broadcast(Nx.tensor(1.0, type: :f32), {65_536, 1}))
      assert Nx.shape(got_zv) == {65_536, 65_536, 65_536, 0}

      # 4. Untaken :cond branch with overflowing symbolic size does NOT abort taken branch
      c_cond =
        DarkFlameMaster.compile(
          &cpu_arena_cond_lazy/2,
          [Nx.template({}, :s32), DarkFlameMaster.dyn({:n}, :f32)],
          device: :cpu,
          standalone_gemm: true
        )

      x_64k = Nx.broadcast(Nx.tensor(1.0, type: :f32), {65_536})
      got_taken = c_cond.(Nx.tensor(0, type: :s32), x_64k)
      assert_in_delta Nx.to_number(got_taken), 65_536.0, 1.0e-2

      # Taken branch with small n = 2 succeeds accurately
      x_2 = Nx.tensor([1.0, 2.0], type: :f32)
      assert_in_delta Nx.to_number(c_cond.(Nx.tensor(1, type: :s32), x_2)), 24.0, 1.0e-4

      # Taken overflowing branch fails cleanly with kernel error -1
      assert_raise RuntimeError, ~r/kernel_error, -1/, fn ->
        c_cond.(Nx.tensor(1, type: :s32), x_64k)
      end

      # 5. Nested :while + lazy symbolic :cond preserves outer temp lifetime under 0xFF poison
      {g_wlc, _} =
        Dynamic.build_graph(
          &cpu_arena_while_lazy_cond/2,
          [Nx.template({}, :s32), DarkFlameMaster.dyn({:n}, :f32)],
          device: :cpu
        )

      src_wlc = Codegen.CPU.generate(g_wlc, __poison_cpu_workspace__: true)
      assert src_wlc =~ "c_int(255)"
      assert src_wlc =~ "_dfm_ws_buf_c"

      {c_wlc, _src_wlc_p} =
        compile_poisoned!(
          &cpu_arena_while_lazy_cond/2,
          [Nx.template({}, :s32), DarkFlameMaster.dyn({:n}, :f32)],
          2
        )

      # At flag = 1, n = 65536: untaken else branch would overflow 2^66B if pre-allocated,
      # and materialized captured (= acc + sum(x)) stays live across all 3 trips -> 3 * 65536.0!
      {wlc_i, wlc_acc} = c_wlc.(Nx.tensor(1, type: :s32), x_64k)
      assert Nx.to_number(wlc_i) == 3
      assert_in_delta Nx.to_number(wlc_acc), 3 * 65_536.0, 1.0

      # At flag = 0, n = 2: takes symbolic broadcast branch across all 3 loop trips -> 24.0
      {wlc_i2, wlc_acc2} = c_wlc.(Nx.tensor(0, type: :s32), x_2)
      assert Nx.to_number(wlc_i2) == 3
      assert_in_delta Nx.to_number(wlc_acc2), 24.0, 1.0e-3

      # Verify captured tensor is genuinely materialized in body_sub.local_buffers and NOT inlined into c0.branch_sub
      [w_stage] = Enum.filter(g_wlc.stages, &match?({:while, _}, &1))
      {:while, wst} = w_stage
      [{:cond, cst_live}] = Enum.filter(wst.body_sub.stages, &match?({:cond, _}, &1))
      [c0_live | _] = cst_live.clauses
      assert c0_live.branch_sub.stages == []
      assert [cap_id] = c0_live.branch_sub.output_ids
      assert Enum.any?(wst.body_sub.local_buffers, &(&1.node_id == cap_id))

      # Also verify directly at the IR/planner level that an enclosing :while preserves the
      # lifetime of an outer temporary captured ONLY in a nested lazy :cond branch's output_ids
      # (so the outer temp NEVER collides with either a :while output temp or :while state buffers).
      outer_temp_id = 100
      post_out_id = 101
      while_out_id = hd(wst.outputs)
      while_out_node = Map.fetch!(g_wlc.nodes, while_out_id)
      outer_node = %{id: outer_temp_id, op: :add, args: [0, 0], shape: {}, type: {:f, 32}}
      outer_buf = %{node_id: outer_temp_id, shape: {}, type: {:f, 32}, size: 1}

      while_out_buf = %{
        node_id: while_out_id,
        shape: while_out_node.shape,
        type: while_out_node.type,
        size: 1
      }

      post_node = %{
        id: post_out_id,
        op: :add,
        args: [while_out_id, while_out_id],
        shape: while_out_node.shape,
        type: while_out_node.type
      }

      new_body_stages =
        Enum.map(wst.body_sub.stages, fn
          {:cond, cst} ->
            [c0 | rest_c] = cst.clauses

            c0_updated = %{
              c0
              | branch_sub: %{stages: [], local_buffers: [], output_ids: [outer_temp_id]}
            }

            {:cond, %{cst | clauses: [c0_updated | rest_c]}}

          other ->
            other
        end)

      outer_stage =
        {:fused_elem,
         %{
           id: 99,
           inputs: [hd(g_wlc.inputs).node_id],
           out_node: outer_temp_id,
           out_nodes: [outer_temp_id],
           nodes: [outer_node],
           shape: {},
           type: {:f, 32},
           size: 1,
           simd?: false
         }}

      post_stage =
        {:fused_elem,
         %{
           id: 102,
           inputs: [while_out_id],
           out_node: post_out_id,
           out_nodes: [post_out_id],
           nodes: [post_node],
           shape: while_out_node.shape,
           type: while_out_node.type,
           size: 1,
           simd?: false
         }}

      new_outputs =
        Enum.map(g_wlc.outputs, fn o ->
          if o.node_id == while_out_id, do: %{o | node_id: post_out_id}, else: o
        end)

      g_nested_outer = %{
        g_wlc
        | nodes:
            g_wlc.nodes
            |> Map.put(outer_temp_id, outer_node)
            |> Map.put(post_out_id, post_node),
          temp_buffers: [outer_buf, while_out_buf | g_wlc.temp_buffers],
          outputs: new_outputs,
          stages: [
            outer_stage,
            {:while, %{wst | body_sub: %{wst.body_sub | stages: new_body_stages}}},
            post_stage
          ]
      }

      src_nested_outer = Codegen.CPU.generate(g_nested_outer, __poison_cpu_workspace__: true)

      extract_ws_off = fn src, nid ->
        case Regex.run(
               ~r/var b_#{nid} = Pointer\[[^\]]+, MutAnyOrigin\]\(unsafe_from_address=_dfm_ws_buf\.addr(?: \+ ([^\)]+))?\)/,
               src
             ) do
          [_full, off_s] -> off_s
          [_full] -> "0"
          nil -> flunk("could not find workspace binding for b_#{nid}")
        end
      end

      outer_off = extract_ws_off.(src_nested_outer, outer_temp_id)
      while_out_off = extract_ws_off.(src_nested_outer, while_out_id)

      assert while_out_off != outer_off,
             "outer temp b_100 collided with :while output temp b_#{while_out_id} at offset #{outer_off}"

      for sb <- wst.state_buffers do
        sb_off = extract_ws_off.(src_nested_outer, sb.node_id)

        assert sb_off != outer_off,
               "outer temp b_100 collided with :while state b_#{sb.node_id} at offset #{outer_off}"
      end

      # 6. Dynamic strided slices with product-bearing SymDim.Max1 compile and execute cleanly on CPU
      f_strided_1 = fn x ->
        n = Nx.axis_size(x, 0)
        Nx.slice(x, [2, 0], [n - 2, 4], strides: [2, 1]) |> Nx.exp() |> Nx.sum(axes: [0])
      end

      c_strided_1 =
        DarkFlameMaster.compile(f_strided_1, [DarkFlameMaster.dyn({:n, 4}, :f32)], device: :cpu)

      for n <- [8, 2] do
        xs = Nx.iota({n, 4}, type: :f32) |> Nx.multiply(0.1)
        assert_close(c_strided_1.(xs), eval_ref(f_strided_1, [xs]), 1.0e-4)
      end

      f_strided_2 = fn x ->
        {m, n} = Nx.shape(x)
        Nx.slice(x, [2, 0], [m - 2, n], strides: [1, 2]) |> Nx.exp() |> Nx.sum(axes: [0])
      end

      c_strided_2 =
        DarkFlameMaster.compile(f_strided_2, [DarkFlameMaster.dyn({:m, :n}, :f32)], device: :cpu)

      for {m, n} <- [{6, 7}, {2, 5}] do
        xs = Nx.iota({m, n}, type: :f32) |> Nx.multiply(0.1)
        assert_close(c_strided_2.(xs), eval_ref(f_strided_2, [xs]), 1.0e-4)
      end
    end

    test "standalone pure-libc CPU AOT bundle with multi-stage workspace compiles with zero Modular runtime" do
      out_dir =
        Path.join(
          System.tmp_dir!(),
          "dfm_ws_standalone_aot_#{System.unique_integer([:positive])}"
        )

      File.rm_rf!(out_dir)

      try do
        specs = [
          {__MODULE__, :cpu_arena_cond_overlay,
           [Nx.template({}, :f32), Nx.template({4, 16}, :f32)],
           [device: :cpu, standalone_gemm: true]},
          {__MODULE__, :cpu_arena_while_swap,
           [Nx.template({2, 4}, :f32), Nx.template({2, 4}, :f32), Nx.template({}, :s32)],
           [device: :cpu, standalone_gemm: true]}
        ]

        {:ok, summary} = AOT.precompile(specs, output_dir: out_dir)
        assert summary.compiled == 2

        manifest = Toolchain.read_manifest(out_dir)
        assert manifest.runtime_required == false
        assert Enum.all?(Map.values(manifest.target_meta), &(&1.standalone == true))
      after
        File.rm_rf!(out_dir)
      end
    end
  end
end
