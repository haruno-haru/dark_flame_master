defmodule DarkFlameMaster.GpuBufferPlanAndWhileSwapTest do
  use ExUnit.Case, async: false

  import Nx.Defn

  alias DarkFlameMaster.{BufferPlan, Codegen, SymDim}

  defn gpu_while_direct_swap(a, b, n) do
    {i, x, y, _n} =
      while {i = Nx.tensor(0, type: :s32), x = a, y = b, n}, Nx.less(i, n) do
        {Nx.add(i, 1), y, x, n}
      end

    {i, x, y}
  end

  defn gpu_while_alias_swap(a, b, n) do
    {i, x, y, _n} =
      while {i = Nx.tensor(0, type: :s32), x = a, y = b, n}, Nx.less(i, n) do
        {Nx.add(i, 1), Nx.reshape(y, {2, 4}), Nx.reshape(x, {4, 2}), n}
      end

    {i, x, y}
  end

  defn gpu_while_rotate3(a, b, c, n) do
    {i, x, y, z, _n} =
      while {i = Nx.tensor(0, type: :s32), x = a, y = b, z = c, n}, Nx.less(i, n) do
        {Nx.add(i, 1), z, x, y, n}
      end

    {i, x, y, z}
  end

  defn gpu_cond_heavy_branches(flag, x, w1, w2) do
    cond do
      Nx.greater(flag, 0) ->
        h1 = Nx.dot(x, w1) |> Nx.sigmoid()
        h2 = Nx.dot(h1, w2) |> Nx.tanh()
        h3 = Nx.dot(h2, w1) |> Nx.sigmoid()
        Nx.dot(h3, w2)

      true ->
        k1 = Nx.dot(x, w1) |> Nx.tanh()
        k2 = Nx.dot(k1, w2) |> Nx.sigmoid()
        k3 = Nx.dot(k2, w1) |> Nx.tanh()
        Nx.dot(k3, w2)
    end
  end

  defn gpu_while_body_reuse(x, w1, w2, n) do
    {i, acc, _w1, _w2, _n} =
      while {i = Nx.tensor(0, type: :s32), acc = x, w1, w2, n}, Nx.less(i, n) do
        h1 = Nx.dot(acc, w1) |> Nx.sigmoid()
        h2 = Nx.dot(h1, w2) |> Nx.tanh()
        h3 = Nx.dot(h2, w1) |> Nx.sigmoid()
        h4 = Nx.dot(h3, w2)
        {Nx.add(i, 1), Nx.add(acc, Nx.multiply(h4, 0.1)), w1, w2, n}
      end

    {i, acc}
  end

  defp assert_close(actual, expected, tol) do
    a = actual |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.as_type(:f32)
    e = expected |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.as_type(:f32)
    diff = a |> Nx.subtract(e) |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number()
    assert diff <= tol, "expected max abs diff <= #{tol}, got #{diff}"
  end

  defp eval_ref(fun, args) do
    Nx.Defn.jit_apply(fun, args, compiler: Nx.Defn.Evaluator)
  end

  describe "GPU BufferPlan layout properties" do
    test "cond branches overlay scratch rather than summing all branch temps" do
      x = Nx.template({16, 64}, :f32)
      w1 = Nx.template({64, 256}, :f32)
      w2 = Nx.template({256, 64}, :f32)
      flag = Nx.template({}, :f32)

      graph =
        DarkFlameMaster.to_graph(&gpu_cond_heavy_branches/4, [flag, x, w1, w2], device: :gpu)

      layout = Codegen.GPU.scratch_layout(graph)

      # Each branch has 2 large {16, 256} (16 KB) + 2 {16, 64} (4 KB) intermediates.
      # Without hierarchical :cond overlay, both branches were flattened at [idx, idx]
      # requiring >= 80 KB; with hierarchical overlay + intra-branch coloring, total is <= 24 KB.
      naive_nested =
        graph.stages
        |> Enum.flat_map(fn
          {:cond, st} ->
            subs =
              Enum.flat_map(st.clauses, fn c -> [c.pred_sub, c.branch_sub] end) ++ [st.else_sub]

            Enum.flat_map(subs, & &1.local_buffers)

          _ ->
            []
        end)
        |> Enum.reduce(0, fn b, acc ->
          acc + BufferPlan.align_up(SymDim.max_one(b.size) * 4, 256)
        end)

      assert naive_nested >= 65_536
      assert layout.total_bytes < div(naive_nested, 2)
    end

    test "while body reuses body-local scratch while keeping state buffers disjoint" do
      x = Nx.template({16, 64}, :f32)
      w1 = Nx.template({64, 256}, :f32)
      w2 = Nx.template({256, 64}, :f32)
      n = Nx.template({}, :s32)

      graph = DarkFlameMaster.to_graph(&gpu_while_body_reuse/4, [x, w1, w2, n], device: :gpu)
      layout = Codegen.GPU.scratch_layout(graph)

      [{:while, wst}] = Enum.filter(graph.stages, &match?({:while, _}, &1))
      state_ids = MapSet.new(wst.state_buffers, & &1.node_id)

      naive_total =
        (graph.temp_buffers ++
           wst.state_buffers ++ wst.cond_sub.local_buffers ++ wst.body_sub.local_buffers)
        |> Enum.uniq_by(& &1.node_id)
        |> Enum.reduce(0, fn b, acc ->
          acc + BufferPlan.align_up(SymDim.max_one(b.size) * 4, 256)
        end)

      assert layout.total_bytes < naive_total

      # Verify body-local temps are colored to roughly half their uncolored sum
      body_only = Enum.reject(wst.body_sub.local_buffers, &MapSet.member?(state_ids, &1.node_id))

      body_raw_sum =
        Enum.reduce(body_only, 0, fn b, acc ->
          acc + BufferPlan.align_up(SymDim.max_one(b.size) * 4, 256)
        end)

      body_min_off =
        body_only |> Enum.map(&Map.fetch!(layout.temp_offsets, &1.node_id)) |> Enum.min()

      body_max_end =
        body_only
        |> Enum.map(fn b ->
          Map.fetch!(layout.temp_offsets, b.node_id) +
            BufferPlan.align_up(SymDim.max_one(b.size) * 4, 256)
        end)
        |> Enum.max()

      assert body_max_end - body_min_off <= div(body_raw_sum, 2) + 256

      # Verify every body-local temp span is strictly disjoint from every state buffer span
      state_spans =
        Enum.map(wst.state_buffers, fn sb ->
          off = Map.fetch!(layout.temp_offsets, sb.node_id)
          sz = BufferPlan.align_up(SymDim.max_one(sb.size) * 4, 256)
          {off, off + sz}
        end)

      for lb <- wst.body_sub.local_buffers, not MapSet.member?(state_ids, lb.node_id) do
        loff = Map.fetch!(layout.temp_offsets, lb.node_id)
        lsz = BufferPlan.align_up(SymDim.max_one(lb.size) * 4, 256)

        for {so, se} <- state_spans do
          assert loff + lsz <= so or loff >= se
        end
      end
    end

    test "mixed static + symbolic dynamic graph packs static region statically below runtime-max symbolic slots" do
      # First op produces static intermediate s1 {64, 64} -> second op consumes s1, produces s2 {64, 64}
      # Third op produces symbolic intermediate a1 {m, 64}, consumed to produce scalar reduction
      # Fourth op produces disjoint symbolic intermediate b1 {n, 64}, sharing a runtime-max slot with a1
      f_mixed = fn x, y, w ->
        s1 = Nx.dot(w, w) |> Nx.sigmoid()
        s2 = Nx.dot(s1, w) |> Nx.tanh()
        a1 = Nx.dot(x, s2) |> Nx.sigmoid()
        r1 = Nx.sum(a1, axes: [0])
        b1 = Nx.dot(y, s2) |> Nx.tanh()
        r2 = Nx.sum(b1, axes: [0])
        Nx.add(r1, r2)
      end

      x_t = DarkFlameMaster.dyn({:m, 64}, :f32)
      y_t = DarkFlameMaster.dyn({:n, 64}, :f32)
      w_t = Nx.template({64, 64}, :f32)

      graph = DarkFlameMaster.to_graph(f_mixed, [x_t, y_t, w_t], device: :gpu)
      layout = Codegen.GPU.scratch_layout(graph)

      static_tmps = Enum.filter(graph.temp_buffers, &is_integer(&1.size))
      sym_tmps = Enum.reject(graph.temp_buffers, &is_integer(&1.size))

      assert length(static_tmps) >= 2
      assert length(sym_tmps) >= 2

      # Every static intermediate gets a concrete integer offset (packed statically, never symbolic)
      for st_tmp <- static_tmps do
        assert is_integer(Map.fetch!(layout.temp_offsets, st_tmp.node_id))
      end

      # Total bytes uses runtime-max slot sharing for disjoint symbolic buffers
      assert BufferPlan.to_mojo_int(layout.total_bytes) =~ "max("
      assert BufferPlan.eval_size(layout.total_bytes, {8, 32}) > 0
      assert BufferPlan.eval_size(layout.total_bytes, {32, 8}) > 0
    end

    test "while WAR swap detection and _wswap_ codegen work for direct, shape-changing view_alias, and 3-way rotations" do
      t24 = Nx.template({2, 4}, :f32)
      t42 = Nx.template({4, 2}, :f32)
      tn = Nx.template({}, :s32)

      # Direct swap: verify exact staging copy sequence INSIDE while True:
      # (stage src -> _wswap_ BEFORE overwriting src, then _wswap_ -> dst)
      g_direct = DarkFlameMaster.to_graph(&gpu_while_direct_swap/3, [t24, t24, tn], device: :gpu)
      assert map_size(Codegen.GPU.scratch_layout(g_direct).while_swap_offsets) >= 1
      src_direct = DarkFlameMaster.to_mojo(&gpu_while_direct_swap/3, [t24, t24, tn], device: :gpu)
      [_, loop_body] = String.split(src_direct, "while True:", parts: 2)

      assert [_, wswap_var, src_var] =
               Regex.run(~r/(_wswap_\d+_\d+)\.enqueue_copy_from\((d_\d+)\)/, loop_body)

      {stage_pos, _} = :binary.match(loop_body, "#{wswap_var}.enqueue_copy_from(#{src_var})")
      {overwrite_pos, _} = :binary.match(loop_body, "#{src_var}.enqueue_copy_from(")
      {restore_pos, _} = :binary.match(loop_body, ".enqueue_copy_from(#{wswap_var})")
      assert stage_pos < overwrite_pos
      assert overwrite_pos < restore_pos

      # Shape-changing view_alias swap ({2, 4} <-> {4, 2}):
      # Convert the body's pure reshape stages into :view_alias stages to exercise
      # BufferPlan.while_war_conflicts and GPU _wswap_ staging through alias chains.
      g_shape = DarkFlameMaster.to_graph(&gpu_while_alias_swap/3, [t24, t42, tn], device: :gpu)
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
      alias_layout = Codegen.GPU.scratch_layout(g_alias)
      assert map_size(alias_layout.while_swap_offsets) >= 1
      src_alias = Codegen.GPU.generate(g_alias)
      assert src_alias =~ "_wswap_"

      # 3-way rotation
      g_rot =
        DarkFlameMaster.to_graph(&gpu_while_rotate3/4, [t24, t24, t24, tn], device: :gpu)

      assert map_size(Codegen.GPU.scratch_layout(g_rot).while_swap_offsets) >= 2

      src_rot =
        DarkFlameMaster.to_mojo(&gpu_while_rotate3/4, [t24, t24, t24, tn], device: :gpu)

      assert src_rot =~ "_wswap_"
    end

    test "GPU gather emits zero-fill for empty static or dynamic input temps without reading b_in" do
      f_empty_gather = fn x, idx ->
        tmp = Nx.add(x, 1.0)
        Nx.gather(tmp, idx, axes: [0])
      end

      src_static =
        DarkFlameMaster.to_mojo(
          f_empty_gather,
          [Nx.template({0, 128}, :f32), Nx.template({4, 1}, :s32)],
          device: :gpu
        )

      assert src_static =~ "b_out[unsafe_offset=_o] = Float32(0.0)"
      refute src_static =~ "b_in[unsafe_offset=_src_flat]"

      src_dyn =
        DarkFlameMaster.to_mojo(
          f_empty_gather,
          [DarkFlameMaster.dyn({:n, 128}, :f32), Nx.template({4, 1}, :s32)],
          device: :gpu
        )

      assert src_dyn =~ "<= 0:"
      assert src_dyn =~ "b_out[unsafe_offset=_o] = Float32(0.0)"
    end

    test "GPU symbolic ceil_div uses overflow-safe quotient form, scalar arg_reduce guards empty axes, and cyclic alias slices raise" do
      # 1. Overflow-safe GPU ceil_div with stride = Int64.MAX (never emits + 9223372036854775806)
      max_i64 = 9_223_372_036_854_775_807

      f_big_stride = fn x, y ->
        n = Nx.axis_size(x, 0)
        a = Nx.reverse(x, axes: [0])
        b = Nx.slice(x, [0, 0], [n, 64], strides: [max_i64, 1])
        c = Nx.reverse(y, axes: [0])
        Nx.concatenate([a, b, c], axis: 0)
      end

      src_stride =
        DarkFlameMaster.to_mojo(
          f_big_stride,
          [DarkFlameMaster.dyn({:n, 64}, :f32), DarkFlameMaster.dyn({:n, 64}, :f32)],
          device: :gpu
        )

      assert src_stride =~ "(((Int(_dim_0) - 1) // 9223372036854775807) + 1)"
      refute src_stride =~ "+ 9223372036854775806"

      # 2. GPU scalar arg_reduce with dynamic reduction axis guards _rtot > 0
      f_arg = fn x -> Nx.argmax(x, axis: 0) end
      src_arg = DarkFlameMaster.to_mojo(f_arg, [DarkFlameMaster.dyn({:n, 8}, :f32)], device: :gpu)
      assert src_arg =~ "if _rtot > 0:"
      assert src_arg =~ "b_out[unsafe_offset=_o] = Int32(0)"

      # 3. Cyclic view_alias map raises ArgumentError in GPU grouped MoE slice resolution
      cyclic_graph = %DarkFlameMaster.Graph{
        target: :gpu,
        inputs: [],
        outputs: [],
        output_template: nil,
        nodes: %{
          1 => %{shape: {64, 2}, type: {:s, 32}},
          2 => %{shape: {64, 2}, type: {:s, 32}},
          3 => %{shape: {64, 2, 32}, type: {:f, 16}}
        },
        stages: [
          {:view_alias, %{id: 0, out_node: 1, src: 2, elem_offset: 0}},
          {:view_alias, %{id: 1, out_node: 2, src: 1, elem_offset: 0}},
          {:gather_quant_matmul,
           %{
             id: 2,
             out_node: 3,
             x: 0,
             w: 0,
             scales: 0,
             biases: nil,
             lhs_indices: nil,
             rhs_indices: 1,
             sorted_indices?: false,
             bits: 4,
             group_size: 32,
             mode: :affine,
             e: 8,
             n: 32,
             k: 64,
             m: 64,
             top_k: 2,
             pairs: 128,
             m_lhs: 64,
             t_dim: 1,
             x_mode: :broadcast,
             type: {:f, 16},
             size: 4096
           }}
        ],
        temp_buffers: [],
        dynamic_dims: [],
        domain_guards: [],
        parallel_range_eligible?: false
      }

      assert_raise ArgumentError, ~r/cyclic view_alias/, fn ->
        Codegen.GPU.scratch_layout(cyclic_graph)
      end
    end
  end

  describe "live GPU execution for while WAR swaps, cond overlay, while reuse, and dynamic mixed scratch" do
    @tag :gpu
    test "simultaneous while-loop state swaps (direct, view_alias, and 3-way rotation) match reference on GPU" do
      a0 = Nx.iota({2, 4}, type: :f32)
      b0 = Nx.add(Nx.iota({2, 4}, type: :f32), 100.0)
      b0_42 = Nx.reshape(b0, {4, 2})
      c0 = Nx.add(Nx.iota({2, 4}, type: :f32), 200.0)

      for steps <- [1, 3, 4] do
        n = Nx.tensor(steps, type: :s32)

        {gi, gx, gy} =
          DarkFlameMaster.jit_apply(&gpu_while_direct_swap/3, [a0, b0, n], device: :gpu)

        {ri, rx, ry} = eval_ref(&gpu_while_direct_swap/3, [a0, b0, n])
        assert Nx.to_number(gi) == Nx.to_number(ri)
        assert_close(gx, rx, 0.0)
        assert_close(gy, ry, 0.0)
      end

      for steps <- [1, 2, 3, 4] do
        n = Nx.tensor(steps, type: :s32)

        {gi, gx, gy} =
          DarkFlameMaster.jit_apply(&gpu_while_alias_swap/3, [a0, b0_42, n], device: :gpu)

        {ri, rx, ry} = eval_ref(&gpu_while_alias_swap/3, [a0, b0_42, n])
        assert Nx.to_number(gi) == Nx.to_number(ri)
        assert Nx.shape(gx) == {2, 4}
        assert Nx.shape(gy) == {4, 2}
        assert_close(gx, rx, 0.0)
        assert_close(gy, ry, 0.0)
      end

      for steps <- [1, 2, 3, 5] do
        n = Nx.tensor(steps, type: :s32)

        {gi, gx, gy, gz} =
          DarkFlameMaster.jit_apply(&gpu_while_rotate3/4, [a0, b0, c0, n], device: :gpu)

        {ri, rx, ry, rz} = eval_ref(&gpu_while_rotate3/4, [a0, b0, c0, n])
        assert Nx.to_number(gi) == Nx.to_number(ri)
        assert_close(gx, rx, 0.0)
        assert_close(gy, ry, 0.0)
        assert_close(gz, rz, 0.0)
      end
    end

    @tag :gpu
    test "cond branch overlay and while body-local reuse execute accurately on GPU" do
      key = Nx.Random.key(4242)
      {x, key} = Nx.Random.normal(key, 0.0, 0.3, shape: {16, 64}, type: :f32)
      {w1, key} = Nx.Random.normal(key, 0.0, 0.2, shape: {64, 256}, type: :f32)
      {w2, _key} = Nx.Random.normal(key, 0.0, 0.2, shape: {256, 64}, type: :f32)

      for flag_val <- [1.0, -1.0] do
        flag = Nx.tensor(flag_val, type: :f32)

        got =
          DarkFlameMaster.jit_apply(&gpu_cond_heavy_branches/4, [flag, x, w1, w2], device: :gpu)

        ref = eval_ref(&gpu_cond_heavy_branches/4, [flag, x, w1, w2])
        assert_close(got, ref, 1.0e-2)
      end

      n = Nx.tensor(3, type: :s32)

      {gi, gacc} =
        DarkFlameMaster.jit_apply(&gpu_while_body_reuse/4, [x, w1, w2, n], device: :gpu)

      {ri, racc} = eval_ref(&gpu_while_body_reuse/4, [x, w1, w2, n])
      assert Nx.to_number(gi) == Nx.to_number(ri)
      assert_close(gacc, racc, 1.0e-2)
    end

    @tag :gpu
    test "dynamic mixed static+symbolic runtime-max scratch executes accurately across varied shapes on GPU" do
      f_mixed = fn x, y, w ->
        s1 = Nx.dot(w, w) |> Nx.sigmoid()
        s2 = Nx.dot(s1, w) |> Nx.tanh()
        a1 = Nx.dot(x, s2) |> Nx.sigmoid()
        r1 = Nx.sum(a1, axes: [0])
        b1 = Nx.dot(y, s2) |> Nx.tanh()
        r2 = Nx.sum(b1, axes: [0])
        Nx.add(r1, r2)
      end

      compiled =
        DarkFlameMaster.compile(
          f_mixed,
          [
            DarkFlameMaster.dyn({:m, 64}, :f32),
            DarkFlameMaster.dyn({:n, 64}, :f32),
            Nx.template({64, 64}, :f32)
          ],
          device: :gpu
        )

      key = Nx.Random.key(777)
      {w, key} = Nx.Random.normal(key, 0.0, 0.15, shape: {64, 64}, type: :f32)

      for {m, n} <- [{4, 24}, {24, 4}, {1, 1}, {13, 19}] do
        {x, key} = Nx.Random.normal(key, 0.0, 0.25, shape: {m, 64}, type: :f32)
        {y, _key} = Nx.Random.normal(key, 0.0, 0.25, shape: {n, 64}, type: :f32)
        got = compiled.(x, y, w)
        ref = eval_ref(f_mixed, [x, y, w])
        assert_close(got, ref, 1.0e-2)
      end
    end

    @tag :gpu
    test "empty-input {0, 128} GPU gather sharing scratch arena with non-zero temp returns zeros" do
      f_empty_gather_arena = fn nz, empty, idx ->
        live_tmp = Nx.add(nz, 100.0)
        empty_tmp = Nx.add(empty, 1.0)
        gathered = Nx.gather(empty_tmp, idx, axes: [0])
        {Nx.multiply(live_tmp, 2.0), gathered}
      end

      nz = Nx.broadcast(Nx.tensor(7.0, type: :f32), {16, 128})
      empty = Nx.tensor([], type: :f32) |> Nx.reshape({0, 128})
      idx = Nx.tensor([[0], [5], [12]], type: :s32)

      {got_nz, got_g} =
        DarkFlameMaster.jit_apply(f_empty_gather_arena, [nz, empty, idx], device: :gpu)

      assert Nx.shape(got_g) == {3, 128}
      assert_close(got_nz, Nx.broadcast(Nx.tensor(214.0, type: :f32), {16, 128}), 0.0)
      assert_close(got_g, Nx.broadcast(Nx.tensor(0.0, type: :f32), {3, 128}), 0.0)
    end

    @tag :gpu
    test "GPU dynamic ceil_div(n, Int64.MAX) does not wrap offsets or overlap live workspace slots" do
      max_i64 = 9_223_372_036_854_775_807

      f_big_stride = fn x, y ->
        n = Nx.axis_size(x, 0)
        a = Nx.reverse(x, axes: [0])
        b = Nx.slice(x, [0, 0], [n, 64], strides: [max_i64, 1])
        c = Nx.reverse(y, axes: [0])
        Nx.concatenate([a, b, c], axis: 0)
      end

      compiled =
        DarkFlameMaster.compile(
          f_big_stride,
          [DarkFlameMaster.dyn({:n, 64}, :f32), DarkFlameMaster.dyn({:n, 64}, :f32)],
          device: :gpu
        )

      x = Nx.iota({3, 64}, type: :f32) |> Nx.add(1.0)
      y = Nx.iota({3, 64}, type: :f32) |> Nx.add(1000.0)

      got = compiled.(x, y)
      ref = eval_ref(f_big_stride, [x, y])
      assert Nx.shape(got) == {7, 64}
      assert_close(got, ref, 0.0)

      # Non-leading-axis Int64.MAX stride slice on GPU: zero wrapping coordinate math
      f_inner_stride = fn t ->
        Nx.slice(t, [0, 0], [2, Nx.axis_size(t, 1)], strides: [1, max_i64])
      end

      c_inner =
        DarkFlameMaster.compile(f_inner_stride, [DarkFlameMaster.dyn({2, :n}, :f32)],
          device: :gpu
        )

      x_23 = Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], type: :f32)
      assert_close(c_inner.(x_23), Nx.tensor([[1.0], [4.0]], type: :f32), 0.0)

      # Ordinary dynamic strided slices with product-bearing SymDim.Max1 compile and run cleanly on GPU
      f_strided_1 = fn x ->
        n = Nx.axis_size(x, 0)
        Nx.slice(x, [2, 0], [n - 2, 4], strides: [2, 1]) |> Nx.exp() |> Nx.sum(axes: [0])
      end

      c_strided_1 =
        DarkFlameMaster.compile(f_strided_1, [DarkFlameMaster.dyn({:n, 4}, :f32)], device: :gpu)

      for n <- [8, 4] do
        xs = Nx.iota({n, 4}, type: :f32) |> Nx.multiply(0.1)
        assert_close(c_strided_1.(xs), eval_ref(f_strided_1, [xs]), 1.0e-4)
      end

      f_strided_2 = fn x ->
        {m, n} = Nx.shape(x)
        Nx.slice(x, [2, 0], [m - 2, n], strides: [1, 2]) |> Nx.exp() |> Nx.sum(axes: [0])
      end

      c_strided_2 =
        DarkFlameMaster.compile(f_strided_2, [DarkFlameMaster.dyn({:m, :n}, :f32)], device: :gpu)

      for {m, n} <- [{6, 7}, {4, 5}] do
        xs = Nx.iota({m, n}, type: :f32) |> Nx.multiply(0.1)
        assert_close(c_strided_2.(xs), eval_ref(f_strided_2, [xs]), 1.0e-4)
      end
    end

    test "GPU codegen emits zero wrapping ceil_div expressions for inner-axis strided slice, dot, and sort" do
      max_i64 = 9_223_372_036_854_775_807

      for fun <- [
            fn x ->
              Nx.slice(x, [0, 0], [3, Nx.axis_size(x, 1)], strides: [1, max_i64]) |> Nx.add(1.0)
            end,
            fn x ->
              s = Nx.slice(x, [0, 0], [3, Nx.axis_size(x, 1)], strides: [1, max_i64])
              Nx.dot(s, [1], s, [1])
            end,
            fn x ->
              s = Nx.slice(x, [0, 0], [3, Nx.axis_size(x, 1)], strides: [1, max_i64])
              Nx.sort(s, axis: 1)
            end
          ] do
        src = DarkFlameMaster.to_mojo(fun, [DarkFlameMaster.dyn({3, :n}, :f32)], device: :gpu)
        refute src =~ "+ 9223372036854775806"
      end
    end
  end
end
