defmodule DarkFlameMaster.CumulativeScanAndKernelDedupTest do
  use ExUnit.Case, async: false

  import Nx.Defn

  alias DarkFlameMaster.{Backend, Graph}

  defmodule ScanOps do
    defn(cumsum_last(x), do: Nx.cumulative_sum(x, axis: -1))
    defn(cumsum_axis0(x), do: Nx.cumulative_sum(x, axis: 0))
    defn(cumsum_mid(x), do: Nx.cumulative_sum(x, axis: 1))
    defn(cumsum_rev(x), do: Nx.cumulative_sum(x, axis: -1, reverse: true))
    defn(cumprod_last(x), do: Nx.cumulative_product(x, axis: -1))
    defn(cumprod_rev(x), do: Nx.cumulative_product(x, axis: 0, reverse: true))
    defn(cummin_last(x), do: Nx.cumulative_min(x, axis: -1))
    defn(cummin_rev(x), do: Nx.cumulative_min(x, axis: -1, reverse: true))
    defn(cummax_last(x), do: Nx.cumulative_max(x, axis: -1))
    defn(cummax_rev(x), do: Nx.cumulative_max(x, axis: 1, reverse: true))
    defn(cumsum_add_const(x), do: Nx.add(Nx.cumulative_sum(x, axis: -1), 1.0))

    defn swap_loop(a, b) do
      {_, out_a, out_b} =
        while {i = 0, x = a, y = b}, i < 3 do
          {i + 1, y, x}
        end

      {out_a, out_b}
    end

    defn custom_launch_while_loop(x) do
      {_, out} =
        while {i = 0, acc = x}, i < 2 do
          next_acc = custom_launch_while_step(acc)
          {i + 1, next_acc}
        end

      out
    end

    deftransformp custom_launch_while_step(acc) do
      DarkFlameMaster.mojo_kernel([acc],
        name: "launch_cr_bt_while",
        output: Nx.template({4}, :f32),
        gpu: """
        def cr_bt_k(
            x: Pointer[Float32, MutAnyOrigin],
            dst: Pointer[Float32, MutAnyOrigin],
            delta: Int32,
        ):
            comptime s = \"\"\"X


        def fake():
        Y\"\"\"
            var tid = Int(thread_idx.x)
            if tid < 4:
                dst[unsafe_offset=tid] = x[unsafe_offset=tid] + Float32(delta) + Float32(s.byte_length())
        """,
        gpu_launch:
          "# cr comment\r" <>
            "var s_cr = \"A\\\rB\"\r" <>
            "var `X\"\"\"Y` = 3\n" <>
            "`X\"\"\"Y` += 1\n" <>
            "var z = 4\n" <>
            "ctx[].enqueue_function[cr_bt_k](in_0.unsafe_ptr(), out_0.unsafe_ptr(), Int32(s_cr.byte_length() + `X\"\"\"Y` + z), grid_dim=1, block_dim=4)",
        fallback: fn t -> t end
      )
    end
  end

  defmodule DedupOps do
    deftransform stack_16_mlp(x, ws) do
      Enum.reduce(Tuple.to_list(ws), x, fn {g, w1, w2, w3}, h ->
        mlp_block(h, g, w1, w2, w3)
      end)
    end

    defn mlp_block(h, g, w1, w2, w3) do
      mean_sq = Nx.mean(Nx.pow(h, 2), axes: [-1], keep_axes: true)
      norm = Nx.multiply(Nx.multiply(h, Nx.rsqrt(Nx.add(mean_sq, 1.0e-5))), g)
      gate = Nx.dot(norm, [-1], w1, [0])
      up = Nx.dot(norm, [-1], w2, [0])
      silu = Nx.multiply(gate, Nx.sigmoid(gate))
      down = Nx.dot(Nx.multiply(silu, up), [-1], w3, [0])
      Nx.add(h, down)
    end

    deftransform stack_4_attn(x, layers) do
      Enum.reduce(Tuple.to_list(layers), x, fn {wq, wk, wv, wo}, h ->
        attn_block(h, wq, wk, wv, wo)
      end)
    end

    defn attn_block(h, wq, wk, wv, wo) do
      {b, s, _d} = h.shape
      q = h |> Nx.dot([-1], wq, [0]) |> Nx.reshape({b, s, 4, 32})
      k = h |> Nx.dot([-1], wk, [0]) |> Nx.reshape({b, s, 2, 32})
      v = h |> Nx.dot([-1], wv, [0]) |> Nx.reshape({b, s, 2, 32})
      k_rep = k |> Nx.new_axis(3) |> Nx.tile([1, 1, 1, 2, 1]) |> Nx.reshape({b, s, 4, 32})
      v_rep = v |> Nx.new_axis(3) |> Nx.tile([1, 1, 1, 2, 1]) |> Nx.reshape({b, s, 4, 32})
      qt = Nx.transpose(q, axes: [0, 2, 1, 3])
      kt = Nx.transpose(k_rep, axes: [0, 2, 1, 3])
      vt = Nx.transpose(v_rep, axes: [0, 2, 1, 3])
      scores = Nx.dot(qt, [3], [0, 1], kt, [3], [0, 1]) |> Nx.divide(Nx.sqrt(32.0))
      causal = Nx.greater_equal(Nx.iota({s, 1}, axis: 0), Nx.iota({1, s}, axis: 1))
      bias = Nx.select(causal, 0.0, Nx.Constants.min_finite(:f32))
      masked = Nx.add(scores, bias)
      mx = Nx.reduce_max(masked, axes: [-1], keep_axes: true)
      ex = Nx.exp(Nx.subtract(masked, mx))
      probs = Nx.multiply(ex, Nx.divide(1.0, Nx.sum(ex, axes: [-1], keep_axes: true)))
      out = Nx.dot(probs, [3], [0, 1], vt, [2], [0, 1]) |> Nx.transpose(axes: [0, 2, 1, 3])
      proj = out |> Nx.reshape({b, s, 128}) |> Nx.dot([-1], wo, [0])
      Nx.add(h, proj)
    end

    defn while_dedup_layers(x, ws) do
      {_, out, _} =
        while {i = 0, h = x, weights = ws}, i < 2 do
          next = stack_16_mlp(h, weights)
          {i + 1, next, weights}
        end

      out
    end
  end

  defp ref_eval(fun, args), do: apply(Nx.Defn.jit(fun, compiler: Nx.Defn.Evaluator), args)

  defp assert_all_close(actual, expected, tol) do
    a = Nx.as_type(actual, :f32)
    e = Nx.as_type(expected, :f32)
    err = Nx.reduce_max(Nx.abs(Nx.subtract(a, e))) |> Nx.to_number()
    assert err <= tol, "max_abs_err=#{err} exceeded tol=#{tol}"
  end

  defp build_mlp_weights(num_layers, hdim, ffn, seed) do
    key = Nx.Random.key(seed)

    {ws_list, _} =
      Enum.map_reduce(1..num_layers, key, fn _, k ->
        {g, k} = Nx.Random.normal(k, 1.0, 0.05, shape: {hdim}, type: :f32)
        {w1, k} = Nx.Random.normal(k, 0.0, 0.03, shape: {hdim, ffn}, type: :f32)
        {w2, k} = Nx.Random.normal(k, 0.0, 0.03, shape: {hdim, ffn}, type: :f32)
        {w3, k} = Nx.Random.normal(k, 0.0, 0.03, shape: {ffn, hdim}, type: :f32)
        {{g, w1, w2, w3}, k}
      end)

    List.to_tuple(ws_list)
  end

  describe "native cumulative scan lowering and CPU execution" do
    test "lowers all four cumulative scan ops to a single native op even at V=151_936" do
      big = Nx.broadcast(0.0, {2, 151_936})
      g = DarkFlameMaster.to_graph(&ScanOps.cumsum_last/1, [big])
      assert [{:cumulative_scan, %{scan_op: :sum, axis: 1, reverse: false}}] = g.stages

      for {fun, expected_op, expected_rev} <- [
            {&ScanOps.cumsum_rev/1, :sum, true},
            {&ScanOps.cumprod_last/1, :product, false},
            {&ScanOps.cummin_last/1, :min, false},
            {&ScanOps.cummax_rev/1, :max, true}
          ] do
        g_op = DarkFlameMaster.to_graph(fun, [Nx.broadcast(1.0, {2, 4, 8})])

        assert [{:cumulative_scan, %{scan_op: ^expected_op, reverse: ^expected_rev}}] =
                 g_op.stages
      end
    end

    test "matches reference across all 4 scan ops, axes, directions, and dtypes on CPU" do
      key = Nx.Random.key(101)
      {x_f32, key} = Nx.Random.uniform(key, -2.0, 2.0, shape: {3, 5, 7}, type: :f32)
      {x_pos, _} = Nx.Random.uniform(key, 0.7, 1.3, shape: {3, 5, 7}, type: :f32)

      for {fun, inp, tol} <- [
            {&ScanOps.cumsum_last/1, x_f32, 1.0e-5},
            {&ScanOps.cumsum_axis0/1, x_f32, 1.0e-5},
            {&ScanOps.cumsum_mid/1, x_f32, 1.0e-5},
            {&ScanOps.cumsum_rev/1, x_f32, 1.0e-5},
            {&ScanOps.cumprod_last/1, x_pos, 1.0e-5},
            {&ScanOps.cumprod_rev/1, x_pos, 1.0e-5},
            {&ScanOps.cummin_last/1, x_f32, 0.0},
            {&ScanOps.cummin_rev/1, x_f32, 0.0},
            {&ScanOps.cummax_last/1, x_f32, 0.0},
            {&ScanOps.cummax_rev/1, x_f32, 0.0}
          ] do
        cpu = Nx.Defn.jit(fun, compiler: DarkFlameMaster, device: :cpu).(inp)
        assert_all_close(cpu, ref_eval(fun, [inp]), tol)
      end

      for {type, vals, tol} <- [
            {:f64, [[1.25, -0.5, 3.0, 0.125]], 1.0e-12},
            {:f16, [[1.0, -0.5, 2.0, 0.25]], 1.0e-2},
            {:bf16, [[1.0, -0.5, 2.0, 0.25]], 2.0e-2},
            {:s32, [[1, -2, 5, 3, -4]], 0.0},
            {:s64, [[10, -20, 50, 30, -40]], 0.0},
            {:u8, [[1, 2, 3, 4, 5]], 0.0}
          ] do
        t = Nx.tensor(vals, type: type)
        cpu = Nx.Defn.jit(&ScanOps.cumsum_last/1, compiler: DarkFlameMaster, device: :cpu).(t)
        assert cpu.type == Nx.Type.normalize!(type)
        assert_all_close(cpu, ref_eval(&ScanOps.cumsum_last/1, [t]), tol)
      end
    end

    test "preserves NaN propagation, 1-element axis, 0-size tensor, dynamic dims, and large N on CPU" do
      nan_t = Nx.tensor([[1.0, :nan, 0.5, 2.0], [3.0, 2.0, :nan, 1.0]], type: :f32)

      for fun <- [&ScanOps.cummin_last/1, &ScanOps.cummax_last/1, &ScanOps.cummin_rev/1] do
        cpu = Nx.Defn.jit(fun, compiler: DarkFlameMaster, device: :cpu).(nan_t)
        ref = ref_eval(fun, [nan_t])
        assert Nx.to_flat_list(Nx.is_nan(cpu)) == Nx.to_flat_list(Nx.is_nan(ref))
        clean_cpu = Nx.select(Nx.is_nan(cpu), 0.0, cpu)
        clean_ref = Nx.select(Nx.is_nan(ref), 0.0, ref)
        assert_all_close(clean_cpu, clean_ref, 0.0)
      end

      # 1-element scan axis
      one = Nx.tensor([[4.0], [-2.0]], type: :f32)

      assert_all_close(
        Nx.Defn.jit(&ScanOps.cumsum_last/1, compiler: DarkFlameMaster, device: :cpu).(one),
        one,
        0.0
      )

      # 0-size scan axis
      empty = Nx.broadcast(Nx.tensor(0.0, type: :f32), {2, 0})

      empty_out =
        Nx.Defn.jit(&ScanOps.cumsum_last/1, compiler: DarkFlameMaster, device: :cpu).(empty)

      assert empty_out.shape == {2, 0}

      # Symbolic dynamic scan dimension (0 recompiles)
      dyn_fn =
        DarkFlameMaster.jit(&ScanOps.cumsum_last/1,
          device: :cpu,
          dynamic: [{0, 1, :n}]
        )

      for n <- [4, 17, 64] do
        inp = Nx.iota({2, n}, type: :f32)
        assert_all_close(dyn_fn.(inp), ref_eval(&ScanOps.cumsum_last/1, [inp]), 1.0e-4)
      end

      # Large N=16384 f32 scan (verifies high-precision accumulator on CPU)
      big = Nx.divide(Nx.iota({2, 16_384}, type: :f32), 16_384.0)
      big_cpu = Nx.Defn.jit(&ScanOps.cumsum_last/1, compiler: DarkFlameMaster, device: :cpu).(big)
      assert_all_close(big_cpu, ref_eval(&ScanOps.cumsum_last/1, [big]), 1.0e-2)

      # Eager Backend dispatch
      eager_t = Nx.tensor([[1.0, 2.0, 3.0, 4.0]], backend: {Backend, device: :cpu})
      eager_out = Nx.cumulative_sum(eager_t, axis: -1)
      assert_all_close(eager_out, Nx.tensor([[1.0, 3.0, 6.0, 10.0]]), 1.0e-6)
    end
  end

  describe "cross-layer kernel deduplication on CPU" do
    test "deduplicates repeated 16-layer Transformer blocks on CPU with exact parity" do
      key = Nx.Random.key(7)
      {x, _} = Nx.Random.normal(key, 0.0, 0.5, shape: {2, 16, 64}, type: :f32)
      ws = build_mlp_weights(16, 64, 128, 17)

      g = DarkFlameMaster.to_graph(&DedupOps.stack_16_mlp/2, [x, ws], device: :cpu)

      exec_count =
        g |> Graph.all_stages() |> Enum.reject(&match?({:view_alias, _}, &1)) |> length()

      cpu_mojo = DarkFlameMaster.to_mojo(&DedupOps.stack_16_mlp/2, [x, ws], device: :cpu)
      dedup_defs = Regex.scan(~r/^def _cpu_stage_dedup_/m, cpu_mojo) |> length()
      dedup_calls = Regex.scan(~r/^\s+(?:if )?_cpu_stage_dedup_/m, cpu_mojo) |> length()

      assert exec_count >= 80
      assert dedup_defs > 0 and dedup_defs <= 10
      assert dedup_calls >= 64

      ref = ref_eval(&DedupOps.stack_16_mlp/2, [x, ws])
      cpu = Nx.Defn.jit(&DedupOps.stack_16_mlp/2, compiler: DarkFlameMaster, device: :cpu).(x, ws)
      assert_all_close(cpu, ref, 1.0e-4)

      # Parallel-pool size (>= 32_768 elements per stage)
      {x_big, _} = Nx.Random.normal(Nx.Random.key(9), 0.0, 0.5, shape: {4, 64, 128}, type: :f32)
      ws_big = build_mlp_weights(4, 128, 256, 29)
      ref_big = ref_eval(&DedupOps.stack_16_mlp/2, [x_big, ws_big])

      cpu_big =
        Nx.Defn.jit(&DedupOps.stack_16_mlp/2, compiler: DarkFlameMaster, device: :cpu).(
          x_big,
          ws_big
        )

      assert_all_close(cpu_big, ref_big, 1.0e-4)

      # Deduplication inside a while loop
      ws4 = build_mlp_weights(4, 64, 128, 31)
      ref_w = ref_eval(&DedupOps.while_dedup_layers/2, [x, ws4])

      cpu_w =
        Nx.Defn.jit(&DedupOps.while_dedup_layers/2, compiler: DarkFlameMaster, device: :cpu).(
          x,
          ws4
        )

      assert_all_close(cpu_w, ref_w, 1.0e-4)
    end
  end

  describe "native cumulative scan on GPU" do
    @describetag :gpu
    test "matches reference across ops, axes, reverse, dtypes, NaN, dynamic dims, and large N=16384" do
      key = Nx.Random.key(202)
      {x_f32, key} = Nx.Random.uniform(key, -2.0, 2.0, shape: {3, 5, 7}, type: :f32)
      {x_pos, _} = Nx.Random.uniform(key, 0.7, 1.3, shape: {3, 5, 7}, type: :f32)

      for {fun, inp, tol} <- [
            {&ScanOps.cumsum_last/1, x_f32, 1.0e-5},
            {&ScanOps.cumsum_axis0/1, x_f32, 1.0e-5},
            {&ScanOps.cumsum_mid/1, x_f32, 1.0e-5},
            {&ScanOps.cumsum_rev/1, x_f32, 1.0e-5},
            {&ScanOps.cumprod_last/1, x_pos, 1.0e-5},
            {&ScanOps.cumprod_rev/1, x_pos, 1.0e-5},
            {&ScanOps.cummin_last/1, x_f32, 0.0},
            {&ScanOps.cummin_rev/1, x_f32, 0.0},
            {&ScanOps.cummax_last/1, x_f32, 0.0},
            {&ScanOps.cummax_rev/1, x_f32, 0.0}
          ] do
        gpu = Nx.Defn.jit(fun, compiler: DarkFlameMaster, device: :gpu).(inp)
        assert_all_close(gpu, ref_eval(fun, [inp]), tol)
      end

      for {type, vals, tol} <- [
            {:f16, [[1.0, -0.5, 2.0, 0.25]], 1.0e-2},
            {:bf16, [[1.0, -0.5, 2.0, 0.25]], 2.0e-2},
            {:s32, [[1, -2, 5, 3, -4]], 0.0},
            {:s64, [[10, -20, 50, 30, -40]], 0.0}
          ] do
        t = Nx.tensor(vals, type: type)
        gpu = Nx.Defn.jit(&ScanOps.cumsum_last/1, compiler: DarkFlameMaster, device: :gpu).(t)
        assert gpu.type == Nx.Type.normalize!(type)
        assert_all_close(gpu, ref_eval(&ScanOps.cumsum_last/1, [t]), tol)
      end

      # NaN propagation on GPU
      nan_t = Nx.tensor([[1.0, :nan, 0.5, 2.0], [3.0, 2.0, :nan, 1.0]], type: :f32)

      gpu_min =
        Nx.Defn.jit(&ScanOps.cummin_last/1, compiler: DarkFlameMaster, device: :gpu).(nan_t)

      ref_min = ref_eval(&ScanOps.cummin_last/1, [nan_t])
      assert Nx.to_flat_list(Nx.is_nan(gpu_min)) == Nx.to_flat_list(Nx.is_nan(ref_min))

      # Large N=16384 triggers block-parallel GPU scan
      big = Nx.divide(Nx.iota({2, 16_384}, type: :f32), 16_384.0)
      gpu_big = Nx.Defn.jit(&ScanOps.cumsum_last/1, compiler: DarkFlameMaster, device: :gpu).(big)
      assert_all_close(gpu_big, ref_eval(&ScanOps.cumsum_last/1, [big]), 1.0e-2)

      # Large reverse scan N=2048
      big_rev = Nx.divide(Nx.iota({4, 2048}, type: :f32), 2048.0)

      gpu_rev =
        Nx.Defn.jit(&ScanOps.cumsum_rev/1, compiler: DarkFlameMaster, device: :gpu).(big_rev)

      assert_all_close(gpu_rev, ref_eval(&ScanOps.cumsum_rev/1, [big_rev]), 1.0e-2)

      # Dynamic symbolic scan length spanning both serial (<256) and block-parallel (>=256) paths
      dyn_gpu =
        DarkFlameMaster.jit(&ScanOps.cumsum_last/1,
          device: :gpu,
          dynamic: [{0, 1, :n}]
        )

      for n <- [16, 512, 2048] do
        inp = Nx.divide(Nx.iota({2, n}, type: :f32), n * 1.0)
        assert_all_close(dyn_gpu.(inp), ref_eval(&ScanOps.cumsum_last/1, [inp]), 1.0e-2)
      end

      # Buffer donation safety on cumulative_scan
      g_don = DarkFlameMaster.to_graph(&ScanOps.cumsum_add_const/1, [big], device: :gpu)
      assert Enum.any?(g_don.stages, &match?({:cumulative_scan, _}, &1))

      gpu_don =
        Nx.Defn.jit(&ScanOps.cumsum_add_const/1, compiler: DarkFlameMaster, device: :gpu).(big)

      assert_all_close(gpu_don, ref_eval(&ScanOps.cumsum_add_const/1, [big]), 1.0e-2)
    end
  end

  describe "cross-layer kernel deduplication on GPU" do
    @describetag :gpu
    test "collapses 16-layer MLP and 4-layer FlashAttention kernels and DeviceFunction cache slots" do
      key = Nx.Random.key(77)
      {x, _} = Nx.Random.normal(key, 0.0, 0.5, shape: {2, 16, 64}, type: :f32)
      ws = build_mlp_weights(16, 64, 128, 79)

      g = DarkFlameMaster.to_graph(&DedupOps.stack_16_mlp/2, [x, ws], device: :gpu)

      exec_count =
        g |> Graph.all_stages() |> Enum.reject(&match?({:view_alias, _}, &1)) |> length()

      gpu_mojo = DarkFlameMaster.to_mojo(&DedupOps.stack_16_mlp/2, [x, ws], device: :gpu)

      gpu_defs = Regex.scan(~r/^def _gpu_stage_/m, gpu_mojo) |> length()
      gpu_cached = Regex.scan(~r/ctx\.compile_function\[/m, gpu_mojo) |> length()

      assert exec_count >= 80
      assert gpu_defs <= 8
      assert gpu_cached <= 8

      ref = ref_eval(&DedupOps.stack_16_mlp/2, [x, ws])

      gpu =
        Nx.Defn.jit(&DedupOps.stack_16_mlp/2,
          compiler: DarkFlameMaster,
          device: :gpu,
          allow_tf32: false
        ).(x, ws)

      assert_all_close(gpu, ref, 1.0e-4)

      # Verify FlashAttention host dispatch deduplication across 4 identical GQA attention blocks
      {x_a, k2} = Nx.Random.normal(Nx.Random.key(83), 0.0, 0.5, shape: {2, 32, 128}, type: :f32)

      {layers_list, _} =
        Enum.map_reduce(1..4, k2, fn _, k ->
          {wq, k} = Nx.Random.normal(k, 0.0, 0.05, shape: {128, 128}, type: :f32)
          {wk, k} = Nx.Random.normal(k, 0.0, 0.05, shape: {128, 64}, type: :f32)
          {wv, k} = Nx.Random.normal(k, 0.0, 0.05, shape: {128, 64}, type: :f32)
          {wo, k} = Nx.Random.normal(k, 0.0, 0.05, shape: {128, 128}, type: :f32)
          {{wq, wk, wv, wo}, k}
        end)

      layers = List.to_tuple(layers_list)
      g_attn = DarkFlameMaster.to_graph(&DedupOps.stack_4_attn/2, [x_a, layers], device: :gpu)
      assert Enum.count(g_attn.stages, &match?({:flash_attention, %{kv_heads: 2}}, &1)) == 4

      attn_mojo = DarkFlameMaster.to_mojo(&DedupOps.stack_4_attn/2, [x_a, layers], device: :gpu)
      assert length(Regex.scan(~r/^def _gpu_dispatch_dedup_/m, attn_mojo)) >= 1
      assert attn_mojo =~ "mut _fa_w: Atomic[Int32]"

      warmed_args =
        Regex.scan(~r/st\[\]\._fa_warmed_(\d+)/, attn_mojo)
        |> Enum.map(fn [_, id] -> id end)
        |> Enum.uniq()

      assert length(warmed_args) == 4

      ref_a = ref_eval(&DedupOps.stack_4_attn/2, [x_a, layers])

      gpu_a =
        Nx.Defn.jit(&DedupOps.stack_4_attn/2,
          compiler: DarkFlameMaster,
          device: :gpu,
          allow_tf32: false
        ).(x_a, layers)

      assert_all_close(gpu_a, ref_a, 2.0e-3)
    end
  end

  describe "GPU Metal device barrier and rewriter hygiene" do
    test "emits device-memory barrier helper across CTA LinAlg kernels" do
      a4 = Nx.template({4, 4}, :f32)
      b4 = Nx.template({4, 2}, :f32)

      for {fun, args} <- [
            {&Nx.LinAlg.cholesky/1, [a4]},
            {&Nx.LinAlg.lu/1, [a4]},
            {&Nx.LinAlg.solve/2, [a4, b4]},
            {&Nx.LinAlg.determinant/1, [a4]},
            {&Nx.LinAlg.qr/1, [a4]},
            {&Nx.LinAlg.svd/1, [a4]},
            {&Nx.LinAlg.eigh/1, [a4]}
          ] do
        src = DarkFlameMaster.to_mojo(fun, args, device: :gpu)
        assert src =~ "def _dfm_gpu_device_barrier():"
        assert src =~ "is_apple_gpu()"
        assert src =~ "fence()"
        # Must actually invoke _dfm_gpu_device_barrier() inside kernel body (not just define it)
        assert length(Regex.scan(~r/_dfm_gpu_device_barrier\(\)/, src)) >= 2
      end

      # Single-quoted Mojo string literals must be preserved by comment/unsafe_offset rewriters
      custom_sq = fn x ->
        DarkFlameMaster.mojo_kernel([x],
          name: "single_quote_literal",
          output: Nx.template({4}, :f32),
          grid_dim: 1,
          block_dim: 4,
          gpu: """
          def sq_kernel(x: Pointer[Float32, MutAnyOrigin], out: Pointer[Float32, MutAnyOrigin]):
              var tag = '# keep unsafe_offset= intact'
              _ = tag
              var tid = Int(thread_idx.x)
              if tid < 4:
                  out[unsafe_offset=tid] = x[unsafe_offset=tid] + 1.0
          """,
          fallback: fn t -> Nx.add(t, 1.0) end
        )
      end

      sq_src = DarkFlameMaster.to_mojo(custom_sq, [Nx.template({4}, :f32)], device: :gpu)
      assert sq_src =~ "'# keep unsafe_offset= intact'"

      # Apostrophes inside Mojo # comments and triple-quoted strings in custom gpu_launch
      # are emitted verbatim without interfering with compiler-emitted buffer elimination,
      # and any d_<id> mentioned inside raw user gpu_launch is conservatively kept as DeviceBuffer.
      custom_comment = fn x ->
        y =
          DarkFlameMaster.mojo_kernel([x],
            name: "launch_comment_quote",
            output: Nx.template({4}, :f32),
            gpu: """
            def comment_quote_k(x: Pointer[Float32, MutAnyOrigin], out: Pointer[Float32, MutAnyOrigin]):
                var tid = Int(thread_idx.x)
                if tid < 4:
                    out[unsafe_offset=tid] = x[unsafe_offset=tid] + 2.0
            """,
            gpu_launch: """
            # don't treat this apostrophe as a string quote around d_1.unsafe_ptr()
            var _doc1 = \"\"\"line1
            var d_999 = DeviceBuffer[DType.float32](ctx[], p, 4, owning=False)
            keep d_1.unsafe_ptr() inside triple quotes\"\"\"
            var _doc2 = '''line1
            var d_998 = DeviceBuffer[DType.float32](ctx[], p, 4, owning=False)
            keep d_1.unsafe_ptr() inside single triple quotes'''
            _ = _doc1
            _ = _doc2
            ctx[].enqueue_function[comment_quote_k](in_0.unsafe_ptr(), out_0.unsafe_ptr(), grid_dim=1, block_dim=4)
            """,
            fallback: fn t -> Nx.add(t, 2.0) end
          )

        Nx.add(y, 1.0)
      end

      cq_src = DarkFlameMaster.to_mojo(custom_comment, [Nx.template({4}, :f32)], device: :gpu)
      assert cq_src =~ "# don't treat this apostrophe as a string quote around d_1.unsafe_ptr()"

      assert cq_src =~
               "var _doc1 = \"\"\"line1\nvar d_999 = DeviceBuffer[DType.float32](ctx[], p, 4, owning=False)\nkeep d_1.unsafe_ptr() inside triple quotes\"\"\""

      assert cq_src =~
               "var _doc2 = '''line1\nvar d_998 = DeviceBuffer[DType.float32](ctx[], p, 4, owning=False)\nkeep d_1.unsafe_ptr() inside single triple quotes'''"

      # d_1 (input x) is mentioned in raw gpu_launch and is conservatively preserved as a DeviceBuffer,
      # while unreferenced d_2 and d_3 still eliminate their DeviceBuffer wrappers cleanly.
      assert cq_src =~ ~r/var d_1 = DeviceBuffer\[DType\.float32\]\(ctx\[\],/

      assert cq_src =~
               "var in_0 = DeviceBuffer[DType.float32](ctx[], d_1.unsafe_ptr(), 4, owning=False)"

      assert cq_src =~
               "var out_0 = DeviceBuffer[DType.float32](ctx[], d_2, 4, owning=False)"

      refute cq_src =~ ~r/var d_[23] = DeviceBuffer\[/

      assert cq_src =~ ~r/enqueue_function\[_dfm_custom_gpu_\d+_comment_quote_k\]/

      assert cq_src =~
               ~r/enqueue_function\(_fp_\d+\[\],\s*d_2\.unsafe_origin_cast\[MutUntrackedOrigin\]\(\),\s*d_3\.unsafe_origin_cast\[MutUntrackedOrigin\]\(\),/

      # When raw gpu_launch does not mention compiler d_<id> names, all compiler DeviceBuffers
      # eliminate cleanly even alongside apostrophes in comments and triple-quoted strings.
      custom_comment_no_dbuf = fn x ->
        y =
          DarkFlameMaster.mojo_kernel([x],
            name: "launch_comment_no_dbuf",
            output: Nx.template({4}, :f32),
            gpu: """
            def comment_no_dbuf_k(x: Pointer[Float32, MutAnyOrigin], dst: Pointer[Float32, MutAnyOrigin]):
                var tid = Int(thread_idx.x)
                if tid < 4:
                    dst[unsafe_offset=tid] = x[unsafe_offset=tid] + 2.0
            """,
            gpu_launch: """
            # don't treat this apostrophe as a string quote around d_999.unsafe_ptr()
            var _doc = \"\"\"line1
            line2\"\"\"
            _ = _doc
            ctx[].enqueue_function[comment_no_dbuf_k](in_0.unsafe_ptr(), out_0.unsafe_ptr(), grid_dim=1, block_dim=4)
            """,
            fallback: fn t -> Nx.add(t, 2.0) end
          )

        Nx.add(y, 1.0)
      end

      cq2_src =
        DarkFlameMaster.to_mojo(custom_comment_no_dbuf, [Nx.template({4}, :f32)], device: :gpu)

      assert cq2_src =~ "var _doc = \"\"\"line1\nline2\"\"\""
      assert cq2_src =~ "var in_0 = DeviceBuffer[DType.float32](ctx[], d_1, 4, owning=False)"
      assert cq2_src =~ "var out_0 = DeviceBuffer[DType.float32](ctx[], d_2, 4, owning=False)"

      assert cq2_src =~
               ~r/enqueue_function\(_fp_\d+\[\],\s*d_2\.unsafe_origin_cast\[MutUntrackedOrigin\]\(\),\s*d_3\.unsafe_origin_cast\[MutUntrackedOrigin\]\(\),/

      refute cq2_src =~ ~r/var d_\d+ = DeviceBuffer\[/

      # Raw user gpu_launch code is never rewritten by DeviceBuffer view elimination: local
      # DeviceBuffer declarations (including shadowed `def max`, trailing comments, CRLF,
      # keyword args, side-effecting counts, reserved words, and duplicate names) are emitted
      # verbatim, and string continuations never receive injected indentation.
      decl_edge_launch =
        Enum.join(
          [
            "var d_996 = DeviceBuffer[DType.float32](ctx[], in_0.unsafe_ptr(), 4, owning=False)   # trailing comment\r",
            "var d_995 = DeviceBuffer[DType.float32](ctx[], in_0.unsafe_ptr(), 4, owning=False)   \r",
            "var d_994 = DeviceBuffer[DType.float32](ctx[], in_0.unsafe_ptr(), 4, owning=True)",
            "var d_993 = DeviceBuffer[DType.float32](ctx[], in_0.unsafe_ptr(), 4) # fake , owning=False)",
            "var d_991 = DeviceBuffer[DType.float32](ctx[], in_0.unsafe_ptr().unsafe_offset(len(\")),\")), 4, owning=False)",
            "var d_990 = DeviceBuffer[DType.float32](ctx[], in_0.unsafe_ptr(), len(\", owning=False)#\"), owning=True)",
            "var d_989 = DeviceBuffer[DType.float32](ctx[], in_0.unsafe_ptr(), 4); _ = len(1, owning=False)",
            "var d_987 = DeviceBuffer[DType.float32](ctx[], ptr=in_0.unsafe_ptr(), size=4, owning=False)",
            "var d_986 = DeviceBuffer[DType.float32](ctx[], size=4, ptr=in_0.unsafe_ptr(), owning=False)",
            "var d_985 = DeviceBuffer[DType.float32](ctx[], in_0.unsafe_ptr(), size=4, owning=False)",
            "var d_984 = DeviceBuffer[DType.float32](ctx[], in_0.unsafe_ptr(), sizes.pop(), owning=False)",
            "var d_983 = DeviceBuffer[DType.float32](ctx[], in_0.unsafe_ptr(), max(sizes.pop(), 1), owning=False)",
            "var d_982 = DeviceBuffer[DType.float32](ctx[], in_0.unsafe_ptr(), max(Int(4) + 0, 1), owning=False)",
            "def max(a: Int, b: Int) -> Int:",
            "    return a if a >= b else b",
            "var d_887 = DeviceBuffer[DType.float32](ctx[], in_0.unsafe_ptr(), max(2, 2), owning=False)",
            "var d_886 = DeviceBuffer[DType.float32](ctx[], in_0.unsafe_ptr(), return, owning=False)",
            "var _ab_dq = \"A\\\nB\"",
            "var _ab_sq = 'A\\\nB'",
            "var _ab_crlf = \"A\\\r\nB\"",
            "var _tq_dq = \"\"\"line1\nline2\"\"\"",
            "var _tq_sq = '''line1\nline2'''",
            "var _tq_esc = \"\"\"a\\\"\\\"\\\"b\nc\"\"\"",
            "var _cont_dq = \"line1 \\\nd_996.unsafe_ptr()\"",
            "var _cont_sq = 'line1 \\\nd_996.unsafe_ptr()'",
            "var _cont_crlf = \"line1 \\\r\nd_996.unsafe_ptr()\"",
            "var _cont_decl = \"line1 \\\n        var d_981 = DeviceBuffer[DType.float32](ctx[], in_0.unsafe_ptr(), 4, owning=False)\"",
            "if True:",
            "    var d_992 = DeviceBuffer[DType.float32](ctx[], in_0.unsafe_ptr(), 4, owning=False)",
            "    _ = d_992.unsafe_ptr()",
            "else:",
            "    var d_992 = DeviceBuffer[DType.float32](ctx[], in_0.unsafe_ptr(), 4, owning=True)",
            "    _ = d_992.unsafe_ptr()",
            "if True:",
            "    var d_988 = DeviceBuffer[DType.float32](ctx[], in_0.unsafe_ptr(), 4, owning=False)",
            "    _ = d_988.unsafe_ptr()",
            "else:",
            "    var d_988 = DeviceBuffer[DType.float32](ctx[], in_0.unsafe_ptr().unsafe_offset(len(\"(\")), 4, owning=False)",
            "    _ = d_988.unsafe_ptr()",
            "_ = d_996.unsafe_ptr()",
            "_ = d_995.unsafe_ptr()",
            "_ = d_994.unsafe_ptr()",
            "_ = d_993.unsafe_ptr()",
            "_ = d_991.unsafe_ptr()",
            "_ = d_990.unsafe_ptr()",
            "_ = d_989.unsafe_ptr()",
            "_ = d_987.unsafe_ptr()",
            "_ = d_986.unsafe_ptr()",
            "_ = d_985.unsafe_ptr()",
            "_ = d_984.unsafe_ptr()",
            "_ = d_983.unsafe_ptr()",
            "_ = d_982.unsafe_ptr()",
            "_ = d_887.unsafe_ptr()",
            "_ = d_886.unsafe_ptr()",
            "ctx[].enqueue_function[decl_edge_k](in_0.unsafe_ptr(), out_0.unsafe_ptr(), grid_dim=1, block_dim=4)"
          ],
          "\n"
        )

      custom_decl_edges = fn x ->
        DarkFlameMaster.mojo_kernel([x],
          name: "launch_decl_edges",
          output: Nx.template({4}, :f32),
          gpu: """
          def decl_edge_k(x: Pointer[Float32, MutAnyOrigin], out: Pointer[Float32, MutAnyOrigin]):
              var tid = Int(thread_idx.x)
              if tid < 4:
                  out[unsafe_offset=tid] = x[unsafe_offset=tid]
          """,
          gpu_launch: decl_edge_launch,
          fallback: fn t -> t end
        )
      end

      de_src = DarkFlameMaster.to_mojo(custom_decl_edges, [Nx.template({4}, :f32)], device: :gpu)

      # Compiler-emitted d_0 / d_1 bindings still optimize while all user gpu_launch lines stay verbatim
      assert de_src =~ "var in_0 = DeviceBuffer[DType.float32](ctx[], d_0, 4, owning=False)"
      assert de_src =~ "var out_0 = DeviceBuffer[DType.float32](ctx[], d_1, 4, owning=False)"
      refute de_src =~ ~r/var d_[01] = DeviceBuffer\[/

      assert de_src =~
               "            var d_996 = DeviceBuffer[DType.float32](ctx[], in_0.unsafe_ptr(), 4, owning=False)   # trailing comment\r\n"

      assert de_src =~
               "            var d_995 = DeviceBuffer[DType.float32](ctx[], in_0.unsafe_ptr(), 4, owning=False)   \r\n"

      assert de_src =~
               "            var d_982 = DeviceBuffer[DType.float32](ctx[], in_0.unsafe_ptr(), max(Int(4) + 0, 1), owning=False)\n"

      assert de_src =~
               "            def max(a: Int, b: Int) -> Int:\n                return a if a >= b else b\n"

      assert de_src =~
               "            var d_887 = DeviceBuffer[DType.float32](ctx[], in_0.unsafe_ptr(), max(2, 2), owning=False)\n"

      assert de_src =~
               "            var d_886 = DeviceBuffer[DType.float32](ctx[], in_0.unsafe_ptr(), return, owning=False)\n"

      # String-aware indenter must NEVER inject 12 spaces into backslash-continued or triple-quoted strings
      assert de_src =~ "            var _ab_dq = \"A\\\nB\"\n"
      assert de_src =~ "            var _ab_sq = 'A\\\nB'\n"
      assert de_src =~ "            var _ab_crlf = \"A\\\r\nB\"\n"
      assert de_src =~ "            var _tq_dq = \"\"\"line1\nline2\"\"\"\n"
      assert de_src =~ "            var _tq_sq = '''line1\nline2'''\n"
      assert de_src =~ "            var _tq_esc = \"\"\"a\\\"\\\"\\\"b\nc\"\"\"\n"
      assert de_src =~ "            var _cont_dq = \"line1 \\\nd_996.unsafe_ptr()\"\n"
      assert de_src =~ "            var _cont_sq = 'line1 \\\nd_996.unsafe_ptr()'\n"
      assert de_src =~ "            var _cont_crlf = \"line1 \\\r\nd_996.unsafe_ptr()\"\n"

      assert de_src =~
               "            var _cont_decl = \"line1 \\\n        var d_981 = DeviceBuffer[DType.float32](ctx[], in_0.unsafe_ptr(), 4, owning=False)\"\n"

      refute de_src =~ "\"A\\\n            B\""
      refute de_src =~ "'A\\\n            B'"
      refute de_src =~ "\"A\\\r\n            B\""
      refute de_src =~ "\"\"\"line1\n            line2\"\"\""
      refute de_src =~ "'''line1\n            line2'''"

      assert de_src =~
               "var d_994 = DeviceBuffer[DType.float32](ctx[], in_0.unsafe_ptr(), 4, owning=True)"

      assert de_src =~
               "var d_993 = DeviceBuffer[DType.float32](ctx[], in_0.unsafe_ptr(), 4) # fake , owning=False)"

      assert de_src =~
               "var d_991 = DeviceBuffer[DType.float32](ctx[], in_0.unsafe_ptr().unsafe_offset(len(\")),\")), 4, owning=False)"

      assert de_src =~
               "var d_990 = DeviceBuffer[DType.float32](ctx[], in_0.unsafe_ptr(), len(\", owning=False)#\"), owning=True)"

      assert de_src =~
               "var d_989 = DeviceBuffer[DType.float32](ctx[], in_0.unsafe_ptr(), 4); _ = len(1, owning=False)"

      assert de_src =~
               "var d_987 = DeviceBuffer[DType.float32](ctx[], ptr=in_0.unsafe_ptr(), size=4, owning=False)"

      assert de_src =~
               "var d_986 = DeviceBuffer[DType.float32](ctx[], size=4, ptr=in_0.unsafe_ptr(), owning=False)"

      assert de_src =~
               "var d_985 = DeviceBuffer[DType.float32](ctx[], in_0.unsafe_ptr(), size=4, owning=False)"

      assert de_src =~
               "var d_984 = DeviceBuffer[DType.float32](ctx[], in_0.unsafe_ptr(), sizes.pop(), owning=False)"

      assert de_src =~
               "var d_983 = DeviceBuffer[DType.float32](ctx[], in_0.unsafe_ptr(), max(sizes.pop(), 1), owning=False)"

      assert de_src =~
               "var d_992 = DeviceBuffer[DType.float32](ctx[], in_0.unsafe_ptr(), 4, owning=False)"

      assert de_src =~
               "var d_992 = DeviceBuffer[DType.float32](ctx[], in_0.unsafe_ptr(), 4, owning=True)"

      assert de_src =~
               "var d_988 = DeviceBuffer[DType.float32](ctx[], in_0.unsafe_ptr(), 4, owning=False)"

      assert de_src =~
               "var d_988 = DeviceBuffer[DType.float32](ctx[], in_0.unsafe_ptr().unsafe_offset(len(\"(\")), 4, owning=False)"

      assert length(Regex.scan(~r/_ = d_992\.unsafe_ptr\(\)/, de_src)) == 2
      assert length(Regex.scan(~r/_ = d_988\.unsafe_ptr\(\)/, de_src)) == 2
      assert de_src =~ "_ = d_996.unsafe_ptr()"
      assert de_src =~ "_ = d_995.unsafe_ptr()"
      assert de_src =~ "_ = d_994.unsafe_ptr()"
      assert de_src =~ "_ = d_993.unsafe_ptr()"
      assert de_src =~ "_ = d_991.unsafe_ptr()"
      assert de_src =~ "_ = d_990.unsafe_ptr()"
      assert de_src =~ "_ = d_989.unsafe_ptr()"
      assert de_src =~ "_ = d_987.unsafe_ptr()"
      assert de_src =~ "_ = d_986.unsafe_ptr()"
      assert de_src =~ "_ = d_985.unsafe_ptr()"
      assert de_src =~ "_ = d_984.unsafe_ptr()"
      assert de_src =~ "_ = d_983.unsafe_ptr()"
      assert de_src =~ "_ = d_982.unsafe_ptr()"
      assert de_src =~ "_ = d_887.unsafe_ptr()"
      assert de_src =~ "_ = d_886.unsafe_ptr()"

      # Direct reference to compiler-emitted d_0 inside custom gpu_launch forces d_0 into
      # needs_dbuf so d_0 stays a DeviceBuffer while unreferenced d_1 still eliminates.
      custom_ref_d0 = fn x ->
        DarkFlameMaster.mojo_kernel([x],
          name: "launch_ref_d0",
          output: Nx.template({4}, :f32),
          gpu: """
          def ref_d0_k(x: Pointer[Float32, MutAnyOrigin], dst: Pointer[Float32, MutAnyOrigin]):
              var tid = Int(thread_idx.x)
              if tid < 4:
                  dst[unsafe_offset=tid] = x[unsafe_offset=tid] + 1.0
          """,
          gpu_launch: """
          ctx[].enqueue_function[ref_d0_k](d_0.unsafe_ptr(), out_0.unsafe_ptr(), grid_dim=1, block_dim=4)
          """,
          fallback: fn t -> Nx.add(t, 1.0) end
        )
      end

      ref_d0_src = DarkFlameMaster.to_mojo(custom_ref_d0, [Nx.template({4}, :f32)], device: :gpu)
      assert ref_d0_src =~ ~r/var d_0 = DeviceBuffer\[DType\.float32\]\(ctx\[\],/

      assert ref_d0_src =~
               "var in_0 = DeviceBuffer[DType.float32](ctx[], d_0.unsafe_ptr(), 4, owning=False)"

      assert ref_d0_src =~ "var out_0 = DeviceBuffer[DType.float32](ctx[], d_1, 4, owning=False)"
      refute ref_d0_src =~ ~r/var d_1 = DeviceBuffer\[/

      # Nested :cond branch with custom gpu_launch preserves multiline string indentation
      # and isolates local DeviceBuffer declarations from view elimination.
      custom_ref_d0_cond = fn pred, x ->
        Nx.Defn.Expr.cond(
          [
            {pred,
             DarkFlameMaster.mojo_kernel([x],
               name: "launch_ref_d0_cond",
               output: Nx.template({4}, :f32),
               gpu: """
               def ref_d0_cond_k(x: Pointer[Float32, MutAnyOrigin], dst: Pointer[Float32, MutAnyOrigin]):
                   var tid = Int(thread_idx.x)
                   if tid < 4:
                       dst[unsafe_offset=tid] = x[unsafe_offset=tid] + 1.0
               """,
               gpu_launch: """
               var _cond_str = "A\\
               B"
               var _cond_tq = \"\"\"line1
               line2\"\"\"
               _ = _cond_str
               _ = _cond_tq
               var d_887 = DeviceBuffer[DType.float32](ctx[], d_1.unsafe_ptr(), 4, owning=False)
               ctx[].enqueue_function[ref_d0_cond_k](d_887.unsafe_ptr(), out_0.unsafe_ptr(), grid_dim=1, block_dim=4)
               """,
               fallback: fn t -> Nx.add(t, 1.0) end
             )}
          ],
          Nx.add(x, 2.0)
        )
      end

      cond_src =
        DarkFlameMaster.to_mojo(
          custom_ref_d0_cond,
          [Nx.template({}, :u8), Nx.template({4}, :f32)],
          device: :gpu
        )

      assert cond_src =~ ~r/var d_1 = DeviceBuffer\[DType\.float32\]\(ctx\[\],/
      assert cond_src =~ "var _cond_str = \"A\\\nB\"\n"
      assert cond_src =~ "var _cond_tq = \"\"\"line1\nline2\"\"\"\n"

      assert cond_src =~
               "var d_887 = DeviceBuffer[DType.float32](ctx[], d_1.unsafe_ptr(), 4, owning=False)"

      # Compiler-only graphs without user gpu_launch still eliminate unneeded DeviceBuffers
      compiler_only_fn = fn x ->
        x |> Nx.multiply(2.0) |> Nx.reshape({2, 2}) |> Nx.add(1.0)
      end

      co_src = DarkFlameMaster.to_mojo(compiler_only_fn, [Nx.template({4}, :f32)], device: :gpu)
      refute co_src =~ ~r/var d_\d+ = DeviceBuffer\[/
      refute co_src =~ ~r/\bd_\d+\.unsafe_ptr\(\)/
    end

    @tag :gpu
    test "custom gpu_launch preserves local DeviceBuffer side effects, d_0 refs, and multiline strings on GPU" do
      launch_body =
        Enum.join(
          [
            "var s_dq = \"A\\\nB\"",
            "var s_sq = 'A\\\nB'",
            "var s_crlf = \"A\\\r\nB\"",
            "var s_tq = \"\"\"line1\nline2\"\"\"",
            "var s_tsq = '''line1\nline2'''",
            "var s_esc = \"A\\\\\\\"\\\nB\"",
            "var eq_ok: Int32 = 1 if (s_dq == \"AB\" and s_sq == \"AB\" and s_crlf == \"AB\" and s_tq == \"line1\\nline2\" and s_tsq == \"line1\\nline2\") else 0",
            "var calls: Int32 = 0",
            "def max(a: Int, b: Int) {mut calls} -> Int:",
            "    calls += 1",
            "    return a if a >= b else b",
            "var d_887 = DeviceBuffer[DType.float32](ctx[], d_0.unsafe_ptr(), max(8, 8), owning=False)",
            "ctx[].enqueue_function[launch_live_k](d_887.unsafe_ptr(), out_0.unsafe_ptr(), Int32(s_dq.byte_length()), Int32(s_sq.byte_length()), Int32(s_crlf.byte_length()), Int32(s_tq.byte_length()), Int32(s_tsq.byte_length()), Int32(s_esc.byte_length()), eq_ok, calls, grid_dim=1, block_dim=8)"
          ],
          "\n"
        )

      live_fn = fn x ->
        DarkFlameMaster.mojo_kernel([x],
          name: "launch_live_verbatim_and_strings",
          output: Nx.template({8}, :f32),
          gpu: """
          def launch_live_k(
              x: Pointer[Float32, MutAnyOrigin],
              dst: Pointer[Float32, MutAnyOrigin],
              l_dq: Int32,
              l_sq: Int32,
              l_crlf: Int32,
              l_tq: Int32,
              l_tsq: Int32,
              l_esc: Int32,
              eq_ok: Int32,
              calls: Int32,
          ):
              var tid = Int(thread_idx.x)
              if tid == 0:
                  dst[unsafe_offset=0] = x[unsafe_offset=0] + Float32(l_dq)
              elif tid == 1:
                  dst[unsafe_offset=1] = x[unsafe_offset=1] + Float32(l_sq)
              elif tid == 2:
                  dst[unsafe_offset=2] = x[unsafe_offset=2] + Float32(l_crlf)
              elif tid == 3:
                  dst[unsafe_offset=3] = x[unsafe_offset=3] + Float32(l_tq)
              elif tid == 4:
                  dst[unsafe_offset=4] = x[unsafe_offset=4] + Float32(l_tsq)
              elif tid == 5:
                  dst[unsafe_offset=5] = x[unsafe_offset=5] + Float32(l_esc)
              elif tid == 6:
                  dst[unsafe_offset=6] = Float32(eq_ok)
              elif tid == 7:
                  dst[unsafe_offset=7] = Float32(calls)
          """,
          gpu_launch: launch_body,
          fallback: fn t -> t end
        )
      end

      x = Nx.tensor([10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 0.0, 0.0], type: :f32)
      got = DarkFlameMaster.jit(live_fn, device: :gpu).(x)
      assert Nx.to_flat_list(got) == [12.0, 22.0, 32.0, 51.0, 61.0, 64.0, 1.0, 1.0]

      # Also verify string continuations and local DeviceBuffer inside a nested :cond branch on GPU
      cond_launch_body =
        Enum.join(
          [
            "var s_dq = \"A\\\nB\"",
            "var s_tq = \"\"\"line1\nline2\"\"\"",
            "ctx[].enqueue_function[cond_str_k](d_1.unsafe_ptr(), out_0.unsafe_ptr(), Int32(s_dq.byte_length()), Int32(s_tq.byte_length()), grid_dim=1, block_dim=2)"
          ],
          "\n"
        )

      cond_live_fn = fn pred, x2 ->
        Nx.Defn.Expr.cond(
          [
            {pred,
             DarkFlameMaster.mojo_kernel([x2],
               name: "launch_cond_live_strings",
               output: Nx.template({2}, :f32),
               gpu: """
               def cond_str_k(
                   x: Pointer[Float32, MutAnyOrigin],
                   dst: Pointer[Float32, MutAnyOrigin],
                   l_dq: Int32,
                   l_tq: Int32,
               ):
                   var tid = Int(thread_idx.x)
                   if tid == 0:
                       dst[unsafe_offset=0] = x[unsafe_offset=0] + Float32(l_dq)
                   elif tid == 1:
                       dst[unsafe_offset=1] = x[unsafe_offset=1] + Float32(l_tq)
               """,
               gpu_launch: cond_launch_body,
               fallback: fn t -> t end
             )}
          ],
          x2
        )
      end

      got_cond =
        DarkFlameMaster.jit(cond_live_fn, device: :gpu).(
          Nx.tensor(1, type: :u8),
          Nx.tensor([100.0, 200.0], type: :f32)
        )

      assert Nx.to_flat_list(got_cond) == [102.0, 211.0]
    end

    test "isolates custom gpu_launch and custom_def from compiler passes, bounds dim loads, and sanitizes names" do
      # 1. comptime if + scoped comptime N + multiline string + split comptime header in gpu_launch
      # must NEVER leak compile_function into _DfmGpuState.__init__
      comptime_launch_fn = fn x ->
        DarkFlameMaster.mojo_kernel([x],
          name: "launch_comptime_scoped_n",
          output: Nx.template({4}, :f32),
          gpu: """
          def copy_k[N: Int](
              x: Pointer[Float32, MutAnyOrigin],
              dst: Pointer[Float32, MutAnyOrigin],
              slen: Int32,
          ):
              var tid = Int(thread_idx.x)
              if tid < 4:
                  dst[unsafe_offset=tid] = x[unsafe_offset=tid] + Float32(N) + Float32(slen)
          """,
          gpu_launch: """
          comptime if True:
              comptime N = 1
              var s = \"\"\"hello
              world\"\"\"
              ctx[].enqueue_function[copy_k[N]](in_0.unsafe_ptr(), out_0.unsafe_ptr(), Int32(s.byte_length()), grid_dim=1, block_dim=4)
          comptime \\
          if False:
              comptime M = 2
              ctx[].enqueue_function[copy_k[M]](in_0.unsafe_ptr(), out_0.unsafe_ptr(), Int32(0), grid_dim=1, block_dim=4)
          # _fa_warmed_0 should never leak into _DfmGpuState
          """,
          fallback: fn t -> t end
        )
      end

      ct_src = DarkFlameMaster.to_mojo(comptime_launch_fn, [Nx.template({4}, :f32)], device: :gpu)
      refute ct_src =~ "compile_function["
      refute ct_src =~ "if ctx.api() == \"hip\":"
      refute ct_src =~ "var _fa_warmed_0:"
      assert ct_src =~ "                var s = \"\"\"hello\n    world\"\"\"\n"

      # Positive control: managed custom kernel (no raw gpu_launch) still gets HIP precompilation
      managed_custom_fn = fn x ->
        DarkFlameMaster.mojo_kernel([x],
          name: "managed_hip_precompile",
          output: Nx.template({4}, :f32),
          gpu: """
          def managed_k(x: Pointer[Float32, MutAnyOrigin], dst: Pointer[Float32, MutAnyOrigin]):
              var tid = Int(thread_idx.x)
              if tid < 4:
                  dst[unsafe_offset=tid] = x[unsafe_offset=tid] + 1.0
          """,
          grid_dim: 1,
          block_dim: 4,
          fallback: fn t -> Nx.add(t, 1.0) end
        )
      end

      managed_src =
        DarkFlameMaster.to_mojo(managed_custom_fn, [Nx.template({4}, :f32)], device: :gpu)

      assert managed_src =~ "if ctx.api() == \"hip\":"
      assert managed_src =~ "_ = ctx.compile_function[_dfm_custom_gpu_0_managed_k]()"

      # 2. Multiline string containing "comptime if True:" in gpu_launch must NOT suppress caching
      # or DeviceBuffer elimination on subsequent compiler stages, and surrounding duplicate stages
      # must still deduplicate cleanly
      fake_comptime_then_add_fn = fn x ->
        a = Nx.add(x, 1.0)

        mid =
          DarkFlameMaster.mojo_kernel([a],
            name: "launch_fake_comptime_str",
            output: Nx.template({4}, :f32),
            gpu: """
            def passthrough_k(
                x: Pointer[Float32, MutAnyOrigin],
                dst: Pointer[Float32, MutAnyOrigin],
                slen: Int32,
            ):
                var tid = Int(thread_idx.x)
                if tid < 4:
                    dst[unsafe_offset=tid] = x[unsafe_offset=tid] + Float32(slen)
            """,
            gpu_launch: """
            var s = \"\"\"sample
            comptime if True:\"\"\"
            ctx[].enqueue_function[passthrough_k](in_0.unsafe_ptr(), out_0.unsafe_ptr(), Int32(s.byte_length()), grid_dim=1, block_dim=4)
            """,
            fallback: fn t -> t end
          )

        Nx.add(mid, 1.0)
      end

      fc_src =
        DarkFlameMaster.to_mojo(fake_comptime_then_add_fn, [Nx.template({4}, :f32)], device: :gpu)

      assert fc_src =~ "var _fn_0: UInt64"
      assert fc_src =~ "var _f_0 = ctx.compile_function[_gpu_stage_"
      refute fc_src =~ ~r/var d_\d+ = DeviceBuffer\[/
      assert length(Regex.scan(~r/^def _gpu_stage_\d+\(/m, fc_src)) == 1
      assert length(Regex.scan(~r/_fp_0\[\]/, fc_src)) == 2
      assert fc_src =~ "            var s = \"\"\"sample\ncomptime if True:\"\"\"\n"

      # Subsequent-only compiler op after fake comptime string (no preceding compiler stage)
      post_only_fake_comptime_fn = fn x ->
        mid =
          DarkFlameMaster.mojo_kernel([x],
            name: "launch_fake_comptime_post_only",
            output: Nx.template({4}, :f32),
            gpu: """
            def passthrough_post_k(
                x: Pointer[Float32, MutAnyOrigin],
                dst: Pointer[Float32, MutAnyOrigin],
                slen: Int32,
            ):
                var tid = Int(thread_idx.x)
                if tid < 4:
                    dst[unsafe_offset=tid] = x[unsafe_offset=tid] + Float32(slen)
            """,
            gpu_launch: """
            var s = \"\"\"sample
            comptime if True:\"\"\"
            ctx[].enqueue_function[passthrough_post_k](in_0.unsafe_ptr(), out_0.unsafe_ptr(), Int32(s.byte_length()), grid_dim=1, block_dim=4)
            """,
            fallback: fn t -> t end
          )

        Nx.multiply(mid, 2.0)
      end

      po_src =
        DarkFlameMaster.to_mojo(
          post_only_fake_comptime_fn,
          [Nx.template({4}, :f32)],
          device: :gpu
        )

      assert po_src =~ "var _fn_0: UInt64"
      assert po_src =~ "var _f_0 = ctx.compile_function[_gpu_stage_"
      refute po_src =~ ~r/var d_\d+ = DeviceBuffer\[/

      # 3. String-valued specialization k["abc"]/k["def"] + fake enqueue_function string literal
      # must NEVER emit corrupted compile_function entries
      str_spec_fn = fn x ->
        DarkFlameMaster.mojo_kernel([x],
          name: "launch_str_spec",
          output: Nx.template({4}, :f32),
          gpu: """
          def copy_k[TAG: StringLiteral](
              x: Pointer[Float32, MutAnyOrigin],
              dst: Pointer[Float32, MutAnyOrigin],
              accum: Int32,
          ):
              var tid = Int(thread_idx.x)
              if tid < 4:
                  if accum == 0:
                      dst[unsafe_offset=tid] = x[unsafe_offset=tid] + Float32(TAG.byte_length())
                  else:
                      dst[unsafe_offset=tid] = dst[unsafe_offset=tid] + Float32(TAG.byte_length())
          """,
          gpu_launch: """
          var fake = "enqueue_function[copy_k[UNBOUND]]("
          _ = fake
          ctx[].enqueue_function[copy_k["abc"]](in_0.unsafe_ptr(), out_0.unsafe_ptr(), Int32(0), grid_dim=1, block_dim=4)
          ctx[].enqueue_function[copy_k["def"]](in_0.unsafe_ptr(), out_0.unsafe_ptr(), Int32(1), grid_dim=1, block_dim=4)
          """,
          fallback: fn t -> t end
        )
      end

      ss_src = DarkFlameMaster.to_mojo(str_spec_fn, [Nx.template({4}, :f32)], device: :gpu)
      refute ss_src =~ "compile_function["
      refute ss_src =~ "UNBOUND]()"
      assert ss_src =~ "enqueue_function[_dfm_custom_gpu_0_copy_k[\"abc\"]]("
      assert ss_src =~ "enqueue_function[_dfm_custom_gpu_0_copy_k[\"def\"]]("

      # 4. Overloaded def k[N: Int] + def k(...) and local def/var bindings do NOT emit comptime alias
      overload_fn = fn x ->
        DarkFlameMaster.mojo_kernel([x],
          name: "launch_overload_no_alias",
          output: Nx.template({4}, :f32),
          gpu: """
          def k[N: Int](
              x: Pointer[Float32, MutAnyOrigin],
              dst: Pointer[Float32, MutAnyOrigin],
              extra: Int32,
          ):
              var tid = Int(thread_idx.x)
              if tid < 4:
                  dst[unsafe_offset=tid] = x[unsafe_offset=tid] + Float32(N) + Float32(extra)

          def k(x: Pointer[Float32, MutAnyOrigin], dst: Pointer[Float32, MutAnyOrigin]):
              var tid = Int(thread_idx.x)
              if tid < 4:
                  dst[unsafe_offset=tid] = x[unsafe_offset=tid] + 10.0
          """,
          gpu_launch: """
          def local(k: Int) -> Int:
              return k
          var g = local(k=1)
          var x = 2
          ctx[].enqueue_function[k[3]](in_0.unsafe_ptr(), out_0.unsafe_ptr(), Int32(g + x), grid_dim=1, block_dim=4)
          """,
          fallback: fn t -> t end
        )
      end

      ov_src = DarkFlameMaster.to_mojo(overload_fn, [Nx.template({4}, :f32)], device: :gpu)
      refute ov_src =~ "comptime k ="
      assert ov_src =~ "def _dfm_custom_gpu_0_k[N: Int]("

      # 5. Custom gpu_src containing """X\n\n\ndef fake():\nY""" bypasses split_top_level_gpu_defs
      # across top-level, :cond, :while, and :scalars thunk paths without losing blank lines
      multiline_def_gpu = """
      def def_str_k(x: Pointer[Float32, MutAnyOrigin], dst: Pointer[Float32, MutAnyOrigin]):
          comptime s = \"\"\"X


      def fake():
      Y\"\"\"
          var tid = Int(thread_idx.x)
          if tid < 4:
              dst[unsafe_offset=tid] = x[unsafe_offset=tid] + Float32(s.byte_length())
      """

      multiline_def_fn = fn x ->
        DarkFlameMaster.mojo_kernel([x],
          name: "custom_def_multiline_str",
          output: Nx.template({4}, :f32),
          gpu: multiline_def_gpu,
          grid_dim: 1,
          block_dim: 4,
          fallback: fn t -> t end
        )
      end

      md_src = DarkFlameMaster.to_mojo(multiline_def_fn, [Nx.template({4}, :f32)], device: :gpu)
      assert md_src =~ "comptime s = \"\"\"X\n\n\ndef fake():\nY\"\"\""
      refute md_src =~ "comptime s = \"\"\"X\n\ndef fake():\nY\"\"\""

      multiline_def_cond_fn = fn pred, x ->
        Nx.Defn.Expr.cond(
          [
            {pred,
             DarkFlameMaster.mojo_kernel([x],
               name: "custom_def_cond_str",
               output: Nx.template({4}, :f32),
               gpu: multiline_def_gpu,
               grid_dim: 1,
               block_dim: 4,
               fallback: fn t -> t end
             )}
          ],
          x
        )
      end

      md_cond_src =
        DarkFlameMaster.to_mojo(
          multiline_def_cond_fn,
          [Nx.template({}, :u8), Nx.template({4}, :f32)],
          device: :gpu
        )

      assert md_cond_src =~ "comptime s = \"\"\"X\n\n\ndef fake():\nY\"\"\""

      multiline_def_scalars_fn = fn x, scale ->
        DarkFlameMaster.mojo_kernel([x],
          name: "custom_def_scalars_str",
          scalars: [scale],
          output: Nx.template({4}, :f32),
          gpu: """
          def def_sc_k(
              x: Pointer[Float32, MutAnyOrigin],
              dst: Pointer[Float32, MutAnyOrigin],
              s_val: Float32,
          ):
              comptime s = \"\"\"X


          def fake():
          Y\"\"\"
              var tid = Int(thread_idx.x)
              if tid < 4:
                  dst[unsafe_offset=tid] = x[unsafe_offset=tid] + s_val + Float32(s.byte_length())
          """,
          grid_dim: 1,
          block_dim: 4,
          fallback: fn t, _s -> t end
        )
      end

      md_sc_src =
        DarkFlameMaster.to_mojo(
          multiline_def_scalars_fn,
          [Nx.template({4}, :f32), Nx.template({}, :f32)],
          device: :gpu
        )

      assert md_sc_src =~ "comptime s = \"\"\"X\n\n\ndef fake():\nY\"\"\""
      assert md_sc_src =~ "_ = ctx.compile_function[_dfm_custom_gpu_thunk_"

      # 6a. Standalone \r, backtick identifier containing triple quotes, and gpu_launch in :while
      cbw_src =
        DarkFlameMaster.to_mojo(
          &ScanOps.custom_launch_while_loop/1,
          [Nx.template({4}, :f32)],
          device: :gpu
        )

      assert cbw_src =~ "comptime s = \"\"\"X\n\n\ndef fake():\nY\"\"\""
      assert cbw_src =~ "                # cr comment\r                var s_cr = \"A\\\rB\"\r"
      assert cbw_src =~ "                var `X\"\"\"Y` = 3\n                `X\"\"\"Y` += 1\n"
      assert cbw_src =~ "                var z = 4\n"

      # Non-vacuous used_fa_ids exclusion: FlashDecode stage does not use _fa_warmed_<id>, so
      # mentioning _fa_warmed_<id> in a custom gpu_launch must NOT emit a spurious field in _DfmGpuState
      fa_decode_plus_launch = fn q, k, v ->
        scores = Nx.multiply(Nx.dot(q, [3], [0, 1], k, [3], [0, 1]), 0.125)
        mx = Nx.reduce_max(scores, axes: [-1], keep_axes: true)
        ex = Nx.exp(Nx.subtract(scores, mx))
        probs = Nx.divide(ex, Nx.sum(ex, axes: [-1], keep_axes: true))
        attn = Nx.dot(probs, [3], [0, 1], v, [2], [0, 1])

        DarkFlameMaster.mojo_kernel([attn],
          name: "fa_warmed_user_launch",
          output: Nx.template({1, 4, 1, 64}, :f32),
          gpu_launch: """
          # fake _fa_warmed_0 _fa_warmed_1 _fa_warmed_2
          out_0.enqueue_copy_from(in_0)
          """,
          fallback: fn y -> y end
        )
      end

      fa_templates = [
        Nx.template({1, 4, 1, 64}, :f32),
        Nx.template({1, 4, 64, 64}, :f32),
        Nx.template({1, 4, 64, 64}, :f32)
      ]

      fa_graph = DarkFlameMaster.to_graph(fa_decode_plus_launch, fa_templates, device: :gpu)
      assert Enum.any?(fa_graph.stages, &match?({:flash_attention, _}, &1))
      fa_src = DarkFlameMaster.Codegen.GPU.generate(fa_graph)
      refute fa_src =~ ~r/var _fa_warmed_\d+: Atomic\[Int32\]/

      # 6b. Bounded _dim_i loads on GPU (static + non-empty 2-dim dynamic) and CPU (static,
      # non-empty 2-dim dynamic multistage, and single-stage dfm_entry_range + dfm_entry)
      static_gpu_dim_fn = fn x ->
        DarkFlameMaster.mojo_kernel([x],
          name: "static_gpu_dim_guard",
          output: Nx.template({4}, :f32),
          gpu_launch: """
          # fake _dim_0 and _dim_999
          var tag = "_dim_998"
          _ = tag
          out_0.enqueue_copy_from(in_0)
          """,
          fallback: fn t -> t end
        )
      end

      sgd_src =
        DarkFlameMaster.to_mojo(static_gpu_dim_fn, [Nx.template({4}, :f32)], device: :gpu)

      refute sgd_src =~ "dims_ptr[unsafe_offset="
      assert sgd_src =~ "_ = dims_ptr"

      dyn2_gpu_fn = fn a, b ->
        DarkFlameMaster.mojo_kernel([a, b],
          name: "dyn2_gpu_dim_guard",
          output: Nx.template(Nx.shape(a), :f32),
          gpu_launch: """
          # out-of-range _dim_2 and _dim_999 must never emit dims_ptr loads
          var tag = "_dim_500"
          _ = tag
          out_0.enqueue_copy_from(in_0)
          """,
          fallback: fn x, _y -> x end
        )
      end

      {dyn2_gpu_graph, _schema} =
        DarkFlameMaster.Dynamic.build_graph(
          dyn2_gpu_fn,
          [DarkFlameMaster.dyn({:n}, :f32), DarkFlameMaster.dyn({:m}, :f32)],
          device: :gpu
        )

      assert length(dyn2_gpu_graph.dynamic_dims) == 2
      dyn2_gpu_src = DarkFlameMaster.Codegen.GPU.generate(dyn2_gpu_graph)
      assert dyn2_gpu_src =~ "var _dim_0 = dims_ptr[unsafe_offset=0]"
      assert dyn2_gpu_src =~ "var _dim_1 = dims_ptr[unsafe_offset=1]"
      refute dyn2_gpu_src =~ "dims_ptr[unsafe_offset=2]"
      refute dyn2_gpu_src =~ "dims_ptr[unsafe_offset=500]"
      refute dyn2_gpu_src =~ "dims_ptr[unsafe_offset=999]"

      static_cpu_dim_fn = fn x ->
        DarkFlameMaster.mojo_kernel([x],
          name: "probe _dim_0 _dim_999",
          output: Nx.template({4}, :f32),
          cpu: """
          def cpu_dim_k(x: Pointer[Float32, MutAnyOrigin], dst: Pointer[Float32, MutAnyOrigin]):
              for i in range(4):
                  dst[unsafe_offset=i] = x[unsafe_offset=i] + 1.0
          """,
          fallback: fn t -> Nx.add(t, 1.0) end
        )
      end

      scd_src = DarkFlameMaster.to_mojo(static_cpu_dim_fn, [Nx.template({4}, :f32)], device: :cpu)
      refute scd_src =~ "dims_ptr[unsafe_offset="
      assert scd_src =~ "_ = dims_ptr"

      dyn2_cpu_fn = fn a, b ->
        DarkFlameMaster.mojo_kernel([a, b],
          name: "probe _dim_2 _dim_999",
          output: Nx.template(Nx.shape(a), :f32),
          dynamic_args: [Nx.axis_size(a, 0), Nx.axis_size(b, 0)],
          cpu: """
          def cpu_dyn2_k(
              a: Pointer[Float32, MutAnyOrigin],
              b: Pointer[Float32, MutAnyOrigin],
              dst: Pointer[Float32, MutAnyOrigin],
              n: Int64,
              m: Int64,
          ):
              _ = b
              _ = m
              for i in range(Int(n)):
                  dst[unsafe_offset=i] = a[unsafe_offset=i] + 1.0
          """,
          fallback: fn x, _y -> Nx.add(x, 1.0) end
        )
      end

      {dyn2_cpu_graph, _schema} =
        DarkFlameMaster.Dynamic.build_graph(
          dyn2_cpu_fn,
          [DarkFlameMaster.dyn({:n}, :f32), DarkFlameMaster.dyn({:m}, :f32)],
          device: :cpu
        )

      assert length(dyn2_cpu_graph.dynamic_dims) == 2
      dyn2_cpu_src = DarkFlameMaster.Codegen.CPU.generate(dyn2_cpu_graph)
      assert dyn2_cpu_src =~ "var _dim_0 = dims_ptr[unsafe_offset=0]"
      assert dyn2_cpu_src =~ "var _dim_1 = dims_ptr[unsafe_offset=1]"
      refute dyn2_cpu_src =~ "dims_ptr[unsafe_offset=2]"
      refute dyn2_cpu_src =~ "dims_ptr[unsafe_offset=999]"

      # Verify dfm_entry_range and single-stage dfm_entry enforce i < length(graph.dynamic_dims)
      {range_graph, _schema} =
        DarkFlameMaster.Dynamic.build_graph(
          fn a, b -> Nx.add(a, b) end,
          [DarkFlameMaster.dyn({:n, 1}, :f32), DarkFlameMaster.dyn({1, :m}, :f32)],
          device: :cpu
        )

      assert length(range_graph.dynamic_dims) == 2
      full_range_src = DarkFlameMaster.Codegen.CPU.generate(range_graph)
      assert full_range_src =~ "@export(\"dfm_entry_range\")"
      assert length(Regex.scan(~r/var _dim_0 = dims_ptr\[unsafe_offset=0\]/, full_range_src)) == 1
      assert length(Regex.scan(~r/var _dim_1 = dims_ptr\[unsafe_offset=1\]/, full_range_src)) == 2

      capped_range_src =
        DarkFlameMaster.Codegen.CPU.generate(%{
          range_graph
          | dynamic_dims: [hd(range_graph.dynamic_dims)]
        })

      assert capped_range_src =~ "@export(\"dfm_entry_range\")"

      assert length(Regex.scan(~r/var _dim_0 = dims_ptr\[unsafe_offset=0\]/, capped_range_src)) ==
               1

      refute capped_range_src =~ "dims_ptr[unsafe_offset=1]"

      empty_range_src = DarkFlameMaster.Codegen.CPU.generate(%{range_graph | dynamic_dims: []})
      assert empty_range_src =~ "@export(\"dfm_entry_range\")"
      refute empty_range_src =~ "dims_ptr[unsafe_offset="

      # 6c. Control-character sanitization (\r, \n, \f, \v, \0, \t, \x7f) in :name (CustomKernel + CPU)
      ctrl_name_fn = fn x ->
        DarkFlameMaster.mojo_kernel([x],
          name: "k\r\ninj\fnext\vtab\tzero\0end\x7fok",
          output: Nx.template({4}, :f32),
          cpu: """
          def ctrl_name_k(x: Pointer[Float32, MutAnyOrigin], dst: Pointer[Float32, MutAnyOrigin]):
              for i in range(4):
                  dst[unsafe_offset=i] = x[unsafe_offset=i] + 5.0
          """,
          fallback: fn t -> Nx.add(t, 5.0) end
        )
      end

      ctrl_src = DarkFlameMaster.to_mojo(ctrl_name_fn, [Nx.template({4}, :f32)], device: :cpu)
      assert ctrl_src =~ "# stage 0: custom Mojo CPU kernel (k inj next tab zero end ok)\n"
      refute Regex.match?(~r/[\r\f\x0b\x00\x7f]/, ctrl_src)

      got_ctrl =
        DarkFlameMaster.jit(ctrl_name_fn, device: :cpu).(
          Nx.tensor([1.0, 2.0, 3.0, 4.0], type: :f32)
        )

      assert Nx.to_flat_list(got_ctrl) == [6.0, 7.0, 8.0, 9.0]

      # Defensive sanitization directly in Codegen.CPU even if spec.name bypasses CustomKernel
      ctrl_graph = DarkFlameMaster.to_graph(ctrl_name_fn, [Nx.template({4}, :f32)], device: :cpu)

      assert [{:custom_kernel, %{spec: %{name: "k inj next tab zero end ok"}}}] =
               ctrl_graph.stages

      raw_ctrl_stages =
        Enum.map(ctrl_graph.stages, fn
          {:custom_kernel, st} ->
            {:custom_kernel, %{st | spec: %{st.spec | name: "raw\r\n\f\v\0break\x7f"}}}

          other ->
            other
        end)

      defensive_cpu_src =
        DarkFlameMaster.Codegen.CPU.generate(%{ctrl_graph | stages: raw_ctrl_stages})

      assert defensive_cpu_src =~ "# stage 0: custom Mojo CPU kernel (raw break)\n"
      refute Regex.match?(~r/[\r\f\x0b\x00\x7f]/, defensive_cpu_src)

      # 6d. Compiler-only import scoping: user gpu_launch, custom :gpu defs, and custom :cpu defs
      # must not trigger conflicting imports or compiler-internal helper definitions
      user_launch_imports_fn = fn x ->
        DarkFlameMaster.mojo_kernel([x],
          name: "user_launch_import_isolation",
          output: Nx.template({4}, :f32),
          imports: ["from std.memory import Layout as TileLayout"],
          gpu_launch: """
          # TileLayout( Atomic[ MaterializedMask( is_apple_gpu() _fa_warmed_0
          # _dfm_gpu_cumscan_serial[ _dfm_gpu_topk_warp[ _dfm_gpu_device_barrier()
          var _layout_check = TileLayout[Float32](length=4)
          _ = _layout_check
          out_0.enqueue_copy_from(in_0)
          """,
          fallback: fn t -> t end
        )
      end

      uli_src =
        DarkFlameMaster.to_mojo(user_launch_imports_fn, [Nx.template({4}, :f32)], device: :gpu)

      assert uli_src =~ "from std.memory import alloc, Layout, Layout as TileLayout"
      refute uli_src =~ "from layout.tile_tensor import Layout as TileLayout"
      refute uli_src =~ "from nn.attention.mha_mask import"
      refute uli_src =~ "from std.atomic import"
      refute uli_src =~ "from std.sys.info import"
      refute uli_src =~ "def _dfm_gpu_cumscan_serial["
      refute uli_src =~ "def _dfm_gpu_topk_warp["
      refute uli_src =~ "def _dfm_gpu_device_barrier():"

      user_gpu_defs_fn = fn x ->
        DarkFlameMaster.mojo_kernel([x],
          name: "user_gpu_def_import_isolation",
          output: Nx.template({4}, :f32),
          gpu: """
          def custom_isolated_k(
              x: Pointer[Float32, MutAnyOrigin],
              dst: Pointer[Float32, MutAnyOrigin],
          ):
              var tid = Int(thread_idx.x)
              if tid < 4:
                  fence()
                  var v = x[unsafe_offset=tid]
                  var w = warp_broadcast(shuffle_xor(shuffle_down(v, UInt32(1)), UInt32(1)))
                  var bonus = Float32(10.0) if (isnan(w) or is_apple_gpu()) else Float32(2.0)
                  dst[unsafe_offset=tid] = w + bonus

          # _dfm_gpu_device_barrier() _dfm_load_vec[ _dfm_unpack_w4_one8( _dfm_moe_idx_valid[
          def isnan(v: Float32) -> Bool:
              return v != v

          def fence():
              pass

          def is_apple_gpu() -> Bool:
              return False

          def shuffle_down(v: Float32, off: UInt32) -> Float32:
              _ = off
              return v

          def shuffle_xor(v: Float32, mask: UInt32) -> Float32:
              _ = mask
              return v

          def warp_broadcast(v: Float32) -> Float32:
              return v
          """,
          grid_dim: 1,
          block_dim: 4,
          fallback: fn t -> Nx.add(t, 99.0) end
        )
      end

      ugd_src = DarkFlameMaster.to_mojo(user_gpu_defs_fn, [Nx.template({4}, :f32)], device: :gpu)
      refute ugd_src =~ "from std.math import"
      refute ugd_src =~ "from std.atomic import"
      refute ugd_src =~ "from std.sys.info import"
      refute ugd_src =~ "from max.gpu.primitives.warp import"
      refute ugd_src =~ "def _dfm_gpu_device_barrier():"
      refute ugd_src =~ "def _dfm_load_vec["
      refute ugd_src =~ "def _dfm_unpack_w4_one8("
      refute ugd_src =~ "def _dfm_moe_idx_valid["

      # Zero-temp custom :cpu kernel mentioning _DfmCpuTempArena( must not pull in arena/size_of
      user_cpu_arena_fn = fn x ->
        DarkFlameMaster.mojo_kernel([x],
          name: "user_cpu_temp_arena_isolation",
          output: Nx.template({4}, :f32),
          cpu: """
          # _DfmCpuTempArena(
          def custom_size_of_k(
              x: Pointer[Float32, MutAnyOrigin],
              dst: Pointer[Float32, MutAnyOrigin],
          ):
              for i in range(4):
                  dst[unsafe_offset=i] = x[unsafe_offset=i] + Float32(size_of())

          def size_of() -> Int:
              return 4
          """,
          fallback: fn t -> Nx.add(t, 99.0) end
        )
      end

      uca_src = DarkFlameMaster.to_mojo(user_cpu_arena_fn, [Nx.template({4}, :f32)], device: :cpu)
      refute uca_src =~ "struct _DfmCpuTempArena"
      refute uca_src =~ "struct _DfmCpuBuf"
      refute uca_src =~ "from std.sys import size_of"

      got_uca =
        DarkFlameMaster.jit(user_cpu_arena_fn, device: :cpu).(
          Nx.tensor([1.0, 2.0, 3.0, 4.0], type: :f32)
        )

      assert Nx.to_flat_list(got_uca) == [5.0, 6.0, 7.0, 8.0]

      # User :name comments and entry symbol suffixes must not trigger Coord or internal CPU helpers
      user_cpu_coord_fn = fn x ->
        DarkFlameMaster.mojo_kernel([x],
          name: "Coord(i) _dfm_cpu_cumulative_scan[ _DfmCpuTempArena(1)",
          output: Nx.template({4}, :f32),
          cpu: """
          def my_Coord(
              x: Pointer[Float32, MutAnyOrigin],
              dst: Pointer[Float32, MutAnyOrigin],
          ):
              for i in range(4):
                  dst[unsafe_offset=i] = x[unsafe_offset=i] + Float32(Coord(i))

          def Coord(x: Int) -> Int:
              return x + 10
          """,
          fallback: fn t -> Nx.add(t, 99.0) end
        )
      end

      ucc_src = DarkFlameMaster.to_mojo(user_cpu_coord_fn, [Nx.template({4}, :f32)], device: :cpu)
      refute ucc_src =~ "from layout import"
      refute ucc_src =~ "def _dfm_cpu_cumulative_scan["
      refute ucc_src =~ "def _dfm_cpu_par_range("
      refute ucc_src =~ "struct _DfmCpuTempArena"

      got_ucc =
        DarkFlameMaster.jit(user_cpu_coord_fn, device: :cpu).(
          Nx.tensor([1.0, 2.0, 3.0, 4.0], type: :f32)
        )

      assert Nx.to_flat_list(got_ucc) == [11.0, 13.0, 15.0, 17.0]

      # Static Nx.dot (TileTensor) + custom :cpu kernel using Coord/Idx without explicit imports
      cpu_tile_coord_fn = fn a, b ->
        dot_out = Nx.dot(a, b)

        DarkFlameMaster.mojo_kernel([dot_out],
          name: "cpu_tile_tensor_coord_idx_compat",
          output: Nx.template({8, 8}, :f32),
          cpu: """
          def copy_with_coord_idx(
              x: Pointer[Float32, MutAnyOrigin],
              dst: Pointer[Float32, MutAnyOrigin],
          ):
              var c = Coord(Idx[8], Idx[8])
              _ = c
              for i in range(64):
                  dst[unsafe_offset=i] = x[unsafe_offset=i] + Float32(3.0)
          """,
          fallback: fn t -> Nx.add(t, 99.0) end
        )
      end

      ctc_src =
        DarkFlameMaster.to_mojo(
          cpu_tile_coord_fn,
          [Nx.template({8, 8}, :f32), Nx.template({8, 8}, :f32)],
          device: :cpu
        )

      assert ctc_src =~ "from layout import TileTensor, row_major, Coord, Idx"

      eye8 = Nx.eye({8, 8}, type: :f32)
      mat8 = Nx.iota({8, 8}, type: :f32)
      got_ctc = DarkFlameMaster.jit(cpu_tile_coord_fn, device: :cpu).(eye8, mat8)
      assert Nx.to_flat_list(got_ctc) == Nx.to_flat_list(Nx.add(mat8, 3.0))

      # GPU :scalars thunks calling _dfm_custom_gpu_<id>_<sym>(...) must use identifier boundaries
      gpu_scalars_suffix_fn = fn x, scale ->
        s1 =
          DarkFlameMaster.mojo_kernel([x],
            name: "gpu_scalars_my_isnan",
            scalars: [scale],
            output: Nx.template({4}, :f32),
            gpu: """
            def my_isnan(
                x: Pointer[Float32, MutAnyOrigin],
                dst: Pointer[Float32, MutAnyOrigin],
                s: Float32,
            ):
                var tid = Int(thread_idx.x)
                if tid < 4:
                    var v = x[unsafe_offset=tid]
                    dst[unsafe_offset=tid] = v + (Float32(10.0) if isnan(v) else s)

            def isnan(v: Float32) -> Bool:
                return v != v
            """,
            grid_dim: 1,
            block_dim: 4,
            fallback: fn t, _s -> Nx.add(t, 99.0) end
          )

        s2 =
          DarkFlameMaster.mojo_kernel([s1],
            name: "gpu_scalars_my_shuffle_down",
            scalars: [scale],
            output: Nx.template({4}, :f32),
            gpu: """
            def my_shuffle_down(
                x: Pointer[Float32, MutAnyOrigin],
                dst: Pointer[Float32, MutAnyOrigin],
                s: Float32,
            ):
                var tid = Int(thread_idx.x)
                if tid < 4:
                    dst[unsafe_offset=tid] = shuffle_down(x[unsafe_offset=tid], UInt32(1)) + s

            def shuffle_down(v: Float32, off: UInt32) -> Float32:
                _ = off
                return v
            """,
            grid_dim: 1,
            block_dim: 4,
            fallback: fn t, _s -> Nx.add(t, 99.0) end
          )

        s3 =
          DarkFlameMaster.mojo_kernel([s2],
            name: "gpu_scalars_my_shuffle_xor",
            scalars: [scale],
            output: Nx.template({4}, :f32),
            gpu: """
            def my_shuffle_xor(
                x: Pointer[Float32, MutAnyOrigin],
                dst: Pointer[Float32, MutAnyOrigin],
                s: Float32,
            ):
                var tid = Int(thread_idx.x)
                if tid < 4:
                    dst[unsafe_offset=tid] = shuffle_xor(x[unsafe_offset=tid], UInt32(1)) + s

            def shuffle_xor(v: Float32, mask: UInt32) -> Float32:
                _ = mask
                return v
            """,
            grid_dim: 1,
            block_dim: 4,
            fallback: fn t, _s -> Nx.add(t, 99.0) end
          )

        DarkFlameMaster.mojo_kernel([s3],
          name: "gpu_scalars_my_warp_broadcast",
          scalars: [scale],
          output: Nx.template({4}, :f32),
          gpu: """
          def my_warp_broadcast(
              x: Pointer[Float32, MutAnyOrigin],
              dst: Pointer[Float32, MutAnyOrigin],
              s: Float32,
          ):
              var tid = Int(thread_idx.x)
              if tid < 4:
                  dst[unsafe_offset=tid] = warp_broadcast(x[unsafe_offset=tid]) + s

          def warp_broadcast(v: Float32) -> Float32:
              return v
          """,
          grid_dim: 1,
          block_dim: 4,
          fallback: fn t, _s -> Nx.add(t, 99.0) end
        )
      end

      gss_src =
        DarkFlameMaster.to_mojo(
          gpu_scalars_suffix_fn,
          [Nx.template({4}, :f32), Nx.template({}, :f32)],
          device: :gpu
        )

      refute gss_src =~ "from std.math import"
      refute gss_src =~ "from max.gpu.primitives.warp import"
    end

    @tag :gpu
    test "executes isolated custom gpu_launch, custom_def, overloads, backtick, CR, and while on GPU" do
      x = Nx.tensor([1.0, 2.0, 3.0, 4.0], type: :f32)

      # 1. comptime if True + comptime N = 1 + multiline string + copy_k[N]
      comptime_live_fn = fn t ->
        DarkFlameMaster.mojo_kernel([t],
          name: "gpu_live_comptime_scoped",
          output: Nx.template({4}, :f32),
          gpu: """
          def copy_k[N: Int](
              x: Pointer[Float32, MutAnyOrigin],
              dst: Pointer[Float32, MutAnyOrigin],
              slen: Int32,
          ):
              var tid = Int(thread_idx.x)
              if tid < 4:
                  dst[unsafe_offset=tid] = x[unsafe_offset=tid] + Float32(N) + Float32(slen)
          """,
          gpu_launch: """
          comptime if True:
              comptime N = 1
              var s = \"\"\"hello
              world\"\"\"
              ctx[].enqueue_function[copy_k[N]](in_0.unsafe_ptr(), out_0.unsafe_ptr(), Int32(s.byte_length()), grid_dim=1, block_dim=4)
          """,
          fallback: fn y -> y end
        )
      end

      # "hello\n    world" = 15 bytes, N = 1 -> +16
      assert Nx.to_flat_list(DarkFlameMaster.jit(comptime_live_fn, device: :gpu).(x)) ==
               [17.0, 18.0, 19.0, 20.0]

      # 2. Fake "comptime if True:" multiline string followed by cached Nx.add
      fake_ct_live_fn = fn t ->
        mid =
          DarkFlameMaster.mojo_kernel([t],
            name: "gpu_live_fake_comptime_add",
            output: Nx.template({4}, :f32),
            gpu: """
            def add_len_k(
                x: Pointer[Float32, MutAnyOrigin],
                dst: Pointer[Float32, MutAnyOrigin],
                slen: Int32,
            ):
                var tid = Int(thread_idx.x)
                if tid < 4:
                    dst[unsafe_offset=tid] = x[unsafe_offset=tid] + Float32(slen)
            """,
            gpu_launch: """
            var s = \"\"\"sample
            comptime if True:\"\"\"
            ctx[].enqueue_function[add_len_k](in_0.unsafe_ptr(), out_0.unsafe_ptr(), Int32(s.byte_length()), grid_dim=1, block_dim=4)
            """,
            fallback: fn y -> y end
          )

        Nx.add(mid, 2.0)
      end

      # "sample\ncomptime if True:" = 24 bytes, +2.0 -> +26
      assert Nx.to_flat_list(DarkFlameMaster.jit(fake_ct_live_fn, device: :gpu).(x)) ==
               [27.0, 28.0, 29.0, 30.0]

      # 3. String-valued specialization k["abc"] & k["def"] + fake enqueue_function string
      str_spec_live_fn = fn t ->
        DarkFlameMaster.mojo_kernel([t],
          name: "gpu_live_str_spec",
          output: Nx.template({4}, :f32),
          gpu: """
          def copy_k[TAG: StringLiteral](
              x: Pointer[Float32, MutAnyOrigin],
              dst: Pointer[Float32, MutAnyOrigin],
              accum: Int32,
          ):
              var tid = Int(thread_idx.x)
              if tid < 4:
                  if accum == 0:
                      dst[unsafe_offset=tid] = x[unsafe_offset=tid] + Float32(TAG.byte_length())
                  else:
                      dst[unsafe_offset=tid] = dst[unsafe_offset=tid] + Float32(TAG.byte_length())
          """,
          gpu_launch: """
          var fake = "enqueue_function[copy_k[UNBOUND]]("
          _ = fake
          ctx[].enqueue_function[copy_k["abc"]](in_0.unsafe_ptr(), out_0.unsafe_ptr(), Int32(0), grid_dim=1, block_dim=4)
          ctx[].enqueue_function[copy_k["def"]](in_0.unsafe_ptr(), out_0.unsafe_ptr(), Int32(1), grid_dim=1, block_dim=4)
          """,
          fallback: fn y -> y end
        )
      end

      assert Nx.to_flat_list(DarkFlameMaster.jit(str_spec_live_fn, device: :gpu).(x)) ==
               [7.0, 8.0, 9.0, 10.0]

      # 4. Overloaded def k[N: Int] + def k(...), def local(k: Int), local def k(), and local var k
      overload_live_fn = fn t ->
        DarkFlameMaster.mojo_kernel([t],
          name: "gpu_live_overload_and_local",
          output: Nx.template({4}, :f32),
          gpu: """
          def k[N: Int](
              x: Pointer[Float32, MutAnyOrigin],
              dst: Pointer[Float32, MutAnyOrigin],
              extra: Int32,
          ):
              var tid = Int(thread_idx.x)
              if tid < 4:
                  dst[unsafe_offset=tid] = x[unsafe_offset=tid] + Float32(N) + Float32(extra)

          def k(x: Pointer[Float32, MutAnyOrigin], dst: Pointer[Float32, MutAnyOrigin]):
              var tid = Int(thread_idx.x)
              if tid < 4:
                  dst[unsafe_offset=tid] = x[unsafe_offset=tid] + 10.0
          """,
          gpu_launch: """
          def local(k: Int) -> Int:
              return k
          var g = local(k=1)
          var x = 2
          ctx[].enqueue_function[k[3]](in_0.unsafe_ptr(), out_0.unsafe_ptr(), Int32(g + x), grid_dim=1, block_dim=4)
          """,
          fallback: fn y -> y end
        )
      end

      assert Nx.to_flat_list(DarkFlameMaster.jit(overload_live_fn, device: :gpu).(x)) ==
               [7.0, 8.0, 9.0, 10.0]

      local_def_k_fn = fn t ->
        DarkFlameMaster.mojo_kernel([t],
          name: "gpu_live_local_def_k",
          output: Nx.template({4}, :f32),
          gpu: "def k():\n    pass",
          gpu_launch: "def k():\n    pass\nk()\nout_0.enqueue_copy_from(in_0)",
          fallback: fn y -> y end
        )
      end

      assert Nx.to_flat_list(DarkFlameMaster.jit(local_def_k_fn, device: :gpu).(x)) ==
               [1.0, 2.0, 3.0, 4.0]

      local_var_k_fn = fn t ->
        DarkFlameMaster.mojo_kernel([t],
          name: "gpu_live_local_var_k",
          output: Nx.template({4}, :f32),
          gpu: "def k():\n    pass",
          gpu_launch: "var k = 1\n_ = k\nout_0.enqueue_copy_from(in_0)",
          fallback: fn y -> y end
        )
      end

      assert Nx.to_flat_list(DarkFlameMaster.jit(local_var_k_fn, device: :gpu).(x)) ==
               [1.0, 2.0, 3.0, 4.0]

      # 5. Custom gpu_src multiline string """X\n\n\ndef fake():\nY""" exact byte_length() == 17
      custom_def_live_fn = fn t ->
        DarkFlameMaster.mojo_kernel([t],
          name: "gpu_live_custom_def_str",
          output: Nx.template({4}, :f32),
          gpu: """
          def def_str_k(x: Pointer[Float32, MutAnyOrigin], dst: Pointer[Float32, MutAnyOrigin]):
              comptime s = \"\"\"X


          def fake():
          Y\"\"\"
              var tid = Int(thread_idx.x)
              if tid < 4:
                  dst[unsafe_offset=tid] = x[unsafe_offset=tid] + Float32(s.byte_length())
          """,
          grid_dim: 1,
          block_dim: 4,
          fallback: fn y -> y end
        )
      end

      assert Nx.to_flat_list(DarkFlameMaster.jit(custom_def_live_fn, device: :gpu).(x)) ==
               [18.0, 19.0, 20.0, 21.0]

      # 6. Standalone \r, backtick identifier `X"""Y`, custom_def multiline string, and gpu_launch inside :while on live GPU
      # Each iteration adds s_cr(2) + `X"""Y`(4) + z(4) + s(17) = 27 -> 2 iterations = +54
      assert Nx.to_flat_list(
               DarkFlameMaster.jit(&ScanOps.custom_launch_while_loop/1, device: :gpu).(x)
             ) == [55.0, 56.0, 57.0, 58.0]

      # 7. Custom gpu_launch with TileLayout alias + commented Atomic[/MaterializedMask(/is_apple_gpu()
      launch_import_live_fn = fn t ->
        DarkFlameMaster.mojo_kernel([t],
          name: "gpu_live_launch_import_isolation",
          output: Nx.template({4}, :f32),
          imports: ["from std.memory import Layout as TileLayout"],
          gpu: """
          def add_launch_val_k(
              x: Pointer[Float32, MutAnyOrigin],
              dst: Pointer[Float32, MutAnyOrigin],
              delta: Int32,
          ):
              var tid = Int(thread_idx.x)
              if tid < 4:
                  dst[unsafe_offset=tid] = x[unsafe_offset=tid] + Float32(delta)
          """,
          gpu_launch: """
          # TileLayout( Atomic[ MaterializedMask( is_apple_gpu()
          def Atomic() -> Int:
              return 2

          def is_apple_gpu() -> Bool:
              return False

          def MaterializedMask(v: Int) -> Int:
              return v + 3

          var _layout_check = TileLayout[Float32](length=4)
          _ = _layout_check
          var total = Atomic() + MaterializedMask(1) + (0 if is_apple_gpu() else 1)
          ctx[].enqueue_function[add_launch_val_k](in_0.unsafe_ptr(), out_0.unsafe_ptr(), Int32(total), grid_dim=1, block_dim=4)
          """,
          fallback: fn y -> Nx.add(y, 99.0) end
        )
      end

      # Atomic()=2 + MaterializedMask(1)=4 + 1 = +7
      assert Nx.to_flat_list(DarkFlameMaster.jit(launch_import_live_fn, device: :gpu).(x)) ==
               [8.0, 9.0, 10.0, 11.0]

      # 8. Custom :gpu kernel defining isnan, fence, is_apple_gpu, shuffle_down, shuffle_xor, warp_broadcast
      gpu_def_import_live_fn = fn t ->
        DarkFlameMaster.mojo_kernel([t],
          name: "gpu_live_def_import_isolation",
          output: Nx.template({4}, :f32),
          gpu: """
          def custom_live_isolated_k(
              x: Pointer[Float32, MutAnyOrigin],
              dst: Pointer[Float32, MutAnyOrigin],
          ):
              var tid = Int(thread_idx.x)
              if tid < 4:
                  fence()
                  var v = x[unsafe_offset=tid]
                  var w = warp_broadcast(shuffle_xor(shuffle_down(v, UInt32(1)), UInt32(1)))
                  var bonus = Float32(10.0) if (isnan(w) or is_apple_gpu()) else Float32(7.0)
                  dst[unsafe_offset=tid] = w + bonus

          # _dfm_gpu_device_barrier() _dfm_load_vec[ _dfm_unpack_w4_one8( _dfm_moe_idx_valid[
          def isnan(v: Float32) -> Bool:
              return v != v

          def fence():
              pass

          def is_apple_gpu() -> Bool:
              return False

          def shuffle_down(v: Float32, off: UInt32) -> Float32:
              _ = off
              return v

          def shuffle_xor(v: Float32, mask: UInt32) -> Float32:
              _ = mask
              return v

          def warp_broadcast(v: Float32) -> Float32:
              return v
          """,
          grid_dim: 1,
          block_dim: 4,
          fallback: fn y -> Nx.add(y, 99.0) end
        )
      end

      assert Nx.to_flat_list(DarkFlameMaster.jit(gpu_def_import_live_fn, device: :gpu).(x)) ==
               [8.0, 9.0, 10.0, 11.0]

      # 9. GPU :scalars custom kernels with entry names ending in isnan/shuffle_down/shuffle_xor/warp_broadcast
      gpu_scalars_suffix_live_fn = fn t, scale ->
        s1 =
          DarkFlameMaster.mojo_kernel([t],
            name: "gpu_live_scalars_my_isnan",
            scalars: [scale],
            output: Nx.template({4}, :f32),
            gpu: """
            def my_isnan(
                x: Pointer[Float32, MutAnyOrigin],
                dst: Pointer[Float32, MutAnyOrigin],
                s: Float32,
            ):
                var tid = Int(thread_idx.x)
                if tid < 4:
                    var v = x[unsafe_offset=tid]
                    dst[unsafe_offset=tid] = v + (Float32(10.0) if isnan(v) else s)

            def isnan(v: Float32) -> Bool:
                return v != v
            """,
            grid_dim: 1,
            block_dim: 4,
            fallback: fn y, _s -> Nx.add(y, 99.0) end
          )

        s2 =
          DarkFlameMaster.mojo_kernel([s1],
            name: "gpu_live_scalars_my_shuffle_down",
            scalars: [scale],
            output: Nx.template({4}, :f32),
            gpu: """
            def my_shuffle_down(
                x: Pointer[Float32, MutAnyOrigin],
                dst: Pointer[Float32, MutAnyOrigin],
                s: Float32,
            ):
                var tid = Int(thread_idx.x)
                if tid < 4:
                    dst[unsafe_offset=tid] = shuffle_down(x[unsafe_offset=tid], UInt32(1)) + s

            def shuffle_down(v: Float32, off: UInt32) -> Float32:
                _ = off
                return v
            """,
            grid_dim: 1,
            block_dim: 4,
            fallback: fn y, _s -> Nx.add(y, 99.0) end
          )

        s3 =
          DarkFlameMaster.mojo_kernel([s2],
            name: "gpu_live_scalars_my_shuffle_xor",
            scalars: [scale],
            output: Nx.template({4}, :f32),
            gpu: """
            def my_shuffle_xor(
                x: Pointer[Float32, MutAnyOrigin],
                dst: Pointer[Float32, MutAnyOrigin],
                s: Float32,
            ):
                var tid = Int(thread_idx.x)
                if tid < 4:
                    dst[unsafe_offset=tid] = shuffle_xor(x[unsafe_offset=tid], UInt32(1)) + s

            def shuffle_xor(v: Float32, mask: UInt32) -> Float32:
                _ = mask
                return v
            """,
            grid_dim: 1,
            block_dim: 4,
            fallback: fn y, _s -> Nx.add(y, 99.0) end
          )

        DarkFlameMaster.mojo_kernel([s3],
          name: "gpu_live_scalars_my_warp_broadcast",
          scalars: [scale],
          output: Nx.template({4}, :f32),
          gpu: """
          def my_warp_broadcast(
              x: Pointer[Float32, MutAnyOrigin],
              dst: Pointer[Float32, MutAnyOrigin],
              s: Float32,
          ):
              var tid = Int(thread_idx.x)
              if tid < 4:
                  dst[unsafe_offset=tid] = warp_broadcast(x[unsafe_offset=tid]) + s

          def warp_broadcast(v: Float32) -> Float32:
              return v
          """,
          grid_dim: 1,
          block_dim: 4,
          fallback: fn y, _s -> Nx.add(y, 99.0) end
        )
      end

      # 4 stages each adding scale=2.0 -> +8.0
      assert Nx.to_flat_list(
               DarkFlameMaster.jit(gpu_scalars_suffix_live_fn, device: :gpu).(
                 x,
                 Nx.tensor(2.0, type: :f32)
               )
             ) == [9.0, 10.0, 11.0, 12.0]
    end
  end

  describe "scan overflow stickiness, standalone tiny dot, zero-K dot_fused, and CPU while swaps" do
    test "cumulative_sum and cumulative_product preserve f16 overflow/underflow stickiness on CPU" do
      x_sum = Nx.tensor([60_000.0, 60_000.0, -60_000.0], type: :f16)
      got_sum = DarkFlameMaster.jit(&ScanOps.cumsum_last/1, device: :cpu).(x_sum)
      ref_sum = ref_eval(&ScanOps.cumsum_last/1, [x_sum])
      assert Nx.to_flat_list(Nx.is_infinity(got_sum)) == Nx.to_flat_list(Nx.is_infinity(ref_sum))
      assert Nx.to_flat_list(Nx.is_infinity(got_sum)) == [0, 1, 1]

      # f16 rounding at every step: 65504 + 8 rounds back to 65504 in f16 (must NOT overflow to Inf)
      x_round = Nx.tensor([65_504.0, 8.0, 8.0], type: :f16)
      got_round = DarkFlameMaster.jit(&ScanOps.cumsum_last/1, device: :cpu).(x_round)
      ref_round = ref_eval(&ScanOps.cumsum_last/1, [x_round])

      assert Nx.to_flat_list(Nx.as_type(got_round, :f32)) ==
               Nx.to_flat_list(Nx.as_type(ref_round, :f32))

      x_prod = Nx.tensor([1.0e-4, 1.0e-4, 1.0e4], type: :f16)
      got_prod = DarkFlameMaster.jit(&ScanOps.cumprod_last/1, device: :cpu).(x_prod)
      ref_prod = ref_eval(&ScanOps.cumprod_last/1, [x_prod])

      assert Nx.to_flat_list(Nx.as_type(got_prod, :f32)) ==
               Nx.to_flat_list(Nx.as_type(ref_prod, :f32))
    end

    @tag :gpu
    test "cumulative_sum and cumulative_product preserve f16 overflow/underflow stickiness on GPU" do
      x_sum = Nx.tensor([60_000.0, 60_000.0, -60_000.0], type: :f16)
      got_sum = DarkFlameMaster.jit(&ScanOps.cumsum_last/1, device: :gpu).(x_sum)
      ref_sum = ref_eval(&ScanOps.cumsum_last/1, [x_sum])
      assert Nx.to_flat_list(Nx.is_infinity(got_sum)) == Nx.to_flat_list(Nx.is_infinity(ref_sum))
      assert Nx.to_flat_list(Nx.is_infinity(got_sum)) == [0, 1, 1]

      # Serial GPU f16 step rounding: [65504, 8, 8] stays finite 65504 matching Nx on both len 3 and len 256
      x_round = Nx.tensor([65_504.0, 8.0, 8.0], type: :f16)
      got_round = DarkFlameMaster.jit(&ScanOps.cumsum_last/1, device: :gpu).(x_round)
      ref_round = ref_eval(&ScanOps.cumsum_last/1, [x_round])

      assert Nx.to_flat_list(Nx.as_type(got_round, :f32)) ==
               Nx.to_flat_list(Nx.as_type(ref_round, :f32))

      x_round_256 = Nx.tensor([65_504.0, 8.0, 8.0] ++ List.duplicate(0.0, 253), type: :f16)
      got_round_256 = DarkFlameMaster.jit(&ScanOps.cumsum_last/1, device: :gpu).(x_round_256)
      cpu_round_256 = DarkFlameMaster.jit(&ScanOps.cumsum_last/1, device: :cpu).(x_round_256)
      ref_round_256 = ref_eval(&ScanOps.cumsum_last/1, [x_round_256])

      assert Nx.to_flat_list(Nx.as_type(got_round_256, :f32)) ==
               Nx.to_flat_list(Nx.as_type(cpu_round_256, :f32))

      assert Nx.to_flat_list(Nx.as_type(got_round_256, :f32)) ==
               Nx.to_flat_list(Nx.as_type(ref_round_256, :f32))

      # Block-scan width-256 GPU f32 overflow stickiness (must not recover back to finite 2^127 at index 8+)
      pow2_127 = :math.pow(2.0, 127)
      f32_ovf_vals = [pow2_127, 0.0, 0.0, 0.0, pow2_127, -pow2_127] ++ List.duplicate(0.0, 250)
      x_f32_ovf = Nx.tensor(f32_ovf_vals, type: :f32)
      f32_scan_src = DarkFlameMaster.to_mojo(&ScanOps.cumsum_last/1, [x_f32_ovf], device: :gpu)
      assert f32_scan_src =~ "compile_function[_dfm_gpu_cumscan_block["
      assert f32_scan_src =~ "var next_c = _dfm_gpu_scan_comb["
      assert f32_scan_src =~ "var do_serial = smem_bad[unsafe_offset=0] != Int32(0)"
      assert f32_scan_src =~ "if do_serial:"
      assert f32_scan_src =~ "smem_a[unsafe_offset=0] = last_s"
      refute f32_scan_src =~ "need_serial[unsafe_offset=0] = Int32(1)"

      got_f32_ovf = DarkFlameMaster.jit(&ScanOps.cumsum_last/1, device: :gpu).(x_f32_ovf)
      cpu_f32_ovf = DarkFlameMaster.jit(&ScanOps.cumsum_last/1, device: :cpu).(x_f32_ovf)

      assert Nx.to_flat_list(Nx.is_infinity(got_f32_ovf)) ==
               Nx.to_flat_list(Nx.is_infinity(cpu_f32_ovf))

      assert Enum.take(Nx.to_flat_list(Nx.is_infinity(got_f32_ovf)), 12) ==
               [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1]

      assert Nx.to_number(Nx.is_infinity(got_f32_ovf[255])) == 1

      # Multi-tile f32 cumsum (len = 1025): tile-to-tile carry must match lane active - 1's actual
      # computed final output (out[1023] == 1.0), so adding 0.0 at index 1024 keeps 1.0 (not 0.0)
      pow2_26 = :math.pow(2.0, 26)

      f32_carry_vals =
        [pow2_26] ++
          List.duplicate(0.0, 1019) ++
          [-pow2_26, 1.0, 0.0, 0.0, 0.0]

      x_f32_carry = Nx.tensor(f32_carry_vals, type: :f32)
      got_f32_carry = DarkFlameMaster.jit(&ScanOps.cumsum_last/1, device: :gpu).(x_f32_carry)
      cpu_f32_carry = DarkFlameMaster.jit(&ScanOps.cumsum_last/1, device: :cpu).(x_f32_carry)

      assert Enum.slice(Nx.to_flat_list(got_f32_carry), 1020..1024) == [0.0, 1.0, 1.0, 1.0, 1.0]

      assert Enum.slice(Nx.to_flat_list(got_f32_carry), 1020..1024) ==
               Enum.slice(Nx.to_flat_list(cpu_f32_carry), 1020..1024)

      # Multi-tile f32 FLT_MAX cross-tile reassociation: next_c check triggers serial replay so
      # index 1028 overflows to +Inf matching CPU instead of reassociating to finite FLT_MAX
      half_ulp_flt_max = :math.pow(2.0, 103)

      f32_fltmax_vals =
        [3.4028235e38] ++
          List.duplicate(0.0, 1023) ++
          [0.0, -3.0 * half_ulp_flt_max, 2.0 * half_ulp_flt_max, 0.0, 2.0 * half_ulp_flt_max]

      x_f32_fltmax = Nx.tensor(f32_fltmax_vals, type: :f32)
      got_f32_fltmax = DarkFlameMaster.jit(&ScanOps.cumsum_last/1, device: :gpu).(x_f32_fltmax)
      cpu_f32_fltmax = DarkFlameMaster.jit(&ScanOps.cumsum_last/1, device: :cpu).(x_f32_fltmax)

      assert Nx.to_flat_list(Nx.is_infinity(got_f32_fltmax)) ==
               Nx.to_flat_list(Nx.is_infinity(cpu_f32_fltmax))

      assert Enum.slice(Nx.to_flat_list(Nx.is_infinity(got_f32_fltmax)), 1024..1028) ==
               [0, 0, 0, 0, 1]

      # Multi-tile f32 cumprod (len = 1033) on _dfm_gpu_cumscan_block: Hillis-Steele underflow of
      # 1e-30 * 1e-30 -> 0.0 in tile 1 must trigger serial replay with tile 0 carry (1e30 -> 1e-30)
      f32_prod_1033_vals =
        [1.0e30] ++
          List.duplicate(1.0, 1023) ++
          [1.0e-30, 1.0, 1.0, 1.0, 1.0e-30, 1.0, 1.0, 1.0, 1.0]

      x_f32_prod_1033 = Nx.tensor(f32_prod_1033_vals, type: :f32)

      f32_prod_src =
        DarkFlameMaster.to_mojo(&ScanOps.cumprod_last/1, [x_f32_prod_1033], device: :gpu)

      assert f32_prod_src =~ "compile_function[_dfm_gpu_cumscan_block["

      got_f32_prod_1033 =
        DarkFlameMaster.jit(&ScanOps.cumprod_last/1, device: :gpu).(x_f32_prod_1033)

      cpu_f32_prod_1033 =
        DarkFlameMaster.jit(&ScanOps.cumprod_last/1, device: :cpu).(x_f32_prod_1033)

      assert abs(Nx.to_number(got_f32_prod_1033[1024]) - 1.0) < 1.0e-5
      assert abs(Nx.to_number(got_f32_prod_1033[1032]) - 1.0e-30) < 1.0e-35
      assert Nx.to_flat_list(got_f32_prod_1033) == Nx.to_flat_list(cpu_f32_prod_1033)

      # Exact f16/bf16 :sum/:product serial GPU routing: CPU/GPU sequential IEEE-754 parity across all lengths
      vals_256 = [60_000.0, 0.0, 0.0, 0.0, 60_000.0, -60_000.0] ++ List.duplicate(0.0, 250)
      x_256 = Nx.tensor(vals_256, type: :f16)
      scan_src = DarkFlameMaster.to_mojo(&ScanOps.cumsum_last/1, [x_256], device: :gpu)
      assert scan_src =~ "compile_function[_dfm_gpu_cumscan_serial["
      refute scan_src =~ "compile_function[_dfm_gpu_cumscan_block["

      got_256 = DarkFlameMaster.jit(&ScanOps.cumsum_last/1, device: :gpu).(x_256)
      got_256_cpu = DarkFlameMaster.jit(&ScanOps.cumsum_last/1, device: :cpu).(x_256)

      assert Nx.to_flat_list(Nx.is_infinity(got_256)) ==
               Nx.to_flat_list(Nx.is_infinity(got_256_cpu))

      assert Enum.take(Nx.to_flat_list(Nx.is_infinity(got_256)), 8) == [0, 0, 0, 0, 1, 1, 1, 1]

      # Exact f16/bf16 per-step rounding parity across CPU, GPU len=255, and GPU len=256 on
      # [2048, 0, 0, 0, 1, 1, 1, 1, ...] and [256, 0, 0, 0, 1, 1, 1, 1, ...], plus strict causality
      mono_f16_vals = [2048.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0] ++ List.duplicate(0.0, 248)
      x_mono_f16 = Nx.tensor(mono_f16_vals, type: :f16)
      got_mono_f16 = DarkFlameMaster.jit(&ScanOps.cumsum_last/1, device: :gpu).(x_mono_f16)
      cpu_mono_f16 = DarkFlameMaster.jit(&ScanOps.cumsum_last/1, device: :cpu).(x_mono_f16)
      x_mono_f16_255 = Nx.tensor(Enum.take(mono_f16_vals, 255), type: :f16)

      got_mono_f16_255 =
        DarkFlameMaster.jit(&ScanOps.cumsum_last/1, device: :gpu).(x_mono_f16_255)

      mono_f16_list = Nx.to_flat_list(Nx.as_type(got_mono_f16, :f32))
      assert mono_f16_list == Nx.to_flat_list(Nx.as_type(cpu_mono_f16, :f32))

      assert Enum.take(mono_f16_list, 255) ==
               Nx.to_flat_list(Nx.as_type(got_mono_f16_255, :f32))

      assert Enum.all?(Enum.zip(mono_f16_list, tl(mono_f16_list)), fn {a, b} -> b >= a end)
      assert Enum.at(mono_f16_list, 7) == 2048.0
      assert Enum.at(mono_f16_list, 8) == 2048.0
      assert Enum.at(mono_f16_list, 255) == 2048.0

      # f16 causality: mutating only x[255] from 0.0 to 65504.0 must not alter earlier prefix out[0..254]
      causal_tail_vals =
        [2048.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0] ++ List.duplicate(0.0, 247) ++ [65_504.0]

      x_causal_tail = Nx.tensor(causal_tail_vals, type: :f16)
      got_causal_tail = DarkFlameMaster.jit(&ScanOps.cumsum_last/1, device: :gpu).(x_causal_tail)
      causal_tail_list = Nx.to_flat_list(Nx.as_type(got_causal_tail, :f32))
      assert Enum.at(causal_tail_list, 7) == 2048.0
      assert Enum.take(causal_tail_list, 255) == Enum.take(mono_f16_list, 255)
      assert Nx.to_number(Nx.is_infinity(got_causal_tail[255])) == 1

      # f16 step-rounding overflow parity: [65472, 17, 17, 0...] -> [65472, 65504, +Inf, ...] matching Nx/CPU
      x_step_ovf = Nx.tensor([65_472.0, 17.0, 17.0] ++ List.duplicate(0.0, 253), type: :f16)
      got_step_ovf = DarkFlameMaster.jit(&ScanOps.cumsum_last/1, device: :gpu).(x_step_ovf)
      cpu_step_ovf = DarkFlameMaster.jit(&ScanOps.cumsum_last/1, device: :cpu).(x_step_ovf)
      ref_step_ovf = ref_eval(&ScanOps.cumsum_last/1, [x_step_ovf])

      assert Nx.to_flat_list(Nx.is_infinity(got_step_ovf)) ==
               Nx.to_flat_list(Nx.is_infinity(cpu_step_ovf))

      assert Nx.to_flat_list(Nx.is_infinity(got_step_ovf)) ==
               Nx.to_flat_list(Nx.is_infinity(ref_step_ovf))

      assert Enum.take(Nx.to_flat_list(Nx.as_type(got_step_ovf, :f32)), 2) == [65_472.0, 65_504.0]
      assert Enum.take(Nx.to_flat_list(Nx.is_infinity(got_step_ovf)), 4) == [0, 0, 1, 1]

      mono_bf16_vals = [256.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0] ++ List.duplicate(0.0, 248)
      x_mono_bf16 = Nx.tensor(mono_bf16_vals, type: :bf16)
      got_mono_bf16 = DarkFlameMaster.jit(&ScanOps.cumsum_last/1, device: :gpu).(x_mono_bf16)
      cpu_mono_bf16 = DarkFlameMaster.jit(&ScanOps.cumsum_last/1, device: :cpu).(x_mono_bf16)
      x_mono_bf16_255 = Nx.tensor(Enum.take(mono_bf16_vals, 255), type: :bf16)

      got_mono_bf16_255 =
        DarkFlameMaster.jit(&ScanOps.cumsum_last/1, device: :gpu).(x_mono_bf16_255)

      mono_bf16_list = Nx.to_flat_list(Nx.as_type(got_mono_bf16, :f32))
      assert mono_bf16_list == Nx.to_flat_list(Nx.as_type(cpu_mono_bf16, :f32))

      assert Enum.take(mono_bf16_list, 255) ==
               Nx.to_flat_list(Nx.as_type(got_mono_bf16_255, :f32))

      assert Enum.all?(Enum.zip(mono_bf16_list, tl(mono_bf16_list)), fn {a, b} -> b >= a end)
      assert Enum.at(mono_bf16_list, 7) == 256.0
      assert Enum.at(mono_bf16_list, 8) == 256.0

      # Block-scan width-256 GPU f16 cumulative_product underflow stickiness
      prod_256_vals = [1.0e-4, 1.0, 1.0, 1.0, 1.0e-4, 1.0e4] ++ List.duplicate(1.0, 250)
      x_prod_256 = Nx.tensor(prod_256_vals, type: :f16)
      got_prod_256 = DarkFlameMaster.jit(&ScanOps.cumprod_last/1, device: :gpu).(x_prod_256)
      prod_256_list = Nx.to_flat_list(Nx.as_type(got_prod_256, :f32))
      assert Enum.at(prod_256_list, 3) > 0.0
      assert Enum.at(prod_256_list, 4) == 0.0
      assert Enum.at(prod_256_list, 5) == 0.0
      assert Enum.at(prod_256_list, 255) == 0.0

      # 1-tile f16 cumprod (sl = 256): Hillis-Steele tree underflow between non-adjacent groups must
      # trigger serial replay rather than zeroing indices 12..255 (true running product stays finite)
      prod_tree_vals =
        [
          1.0e4,
          1.0,
          1.0,
          1.0,
          1.0e-4,
          1.0,
          1.0,
          1.0,
          1.0e-4,
          1.0,
          1.0,
          1.0,
          1.0e4,
          1.0,
          1.0,
          1.0
        ] ++ List.duplicate(1.0, 240)

      x_prod_tree = Nx.tensor(prod_tree_vals, type: :f16)
      got_prod_tree = DarkFlameMaster.jit(&ScanOps.cumprod_last/1, device: :gpu).(x_prod_tree)
      cpu_prod_tree = DarkFlameMaster.jit(&ScanOps.cumprod_last/1, device: :cpu).(x_prod_tree)
      got_tree_list = Nx.to_flat_list(Nx.as_type(got_prod_tree, :f32))
      cpu_tree_list = Nx.to_flat_list(Nx.as_type(cpu_prod_tree, :f32))
      assert got_tree_list == cpu_tree_list
      assert abs(Enum.at(got_tree_list, 12) - 1.0) < 0.02
      assert abs(Enum.at(got_tree_list, 255) - 1.0) < 0.02

      # Multi-tile f16 cumprod (sl = 1033): tile 1 tree underflow must trigger serial replay with tile 0 carry
      pow2_14 = :math.pow(2.0, 14)
      pow2_m13 = :math.pow(2.0, -13)
      pow2_m12 = :math.pow(2.0, -12)

      prod_1033_vals =
        [pow2_14] ++
          List.duplicate(1.0, 1023) ++
          [pow2_m13, 1.0, 1.0, 1.0, pow2_m13, 1.0, 1.0, 1.0, 1.0]

      x_prod_1033 = Nx.tensor(prod_1033_vals, type: :f16)
      got_prod_1033 = DarkFlameMaster.jit(&ScanOps.cumprod_last/1, device: :gpu).(x_prod_1033)
      cpu_prod_1033 = DarkFlameMaster.jit(&ScanOps.cumprod_last/1, device: :cpu).(x_prod_1033)
      assert Nx.to_number(Nx.as_type(got_prod_1033[1032], :f32)) == pow2_m12

      assert Nx.to_flat_list(Nx.as_type(got_prod_1033, :f32)) ==
               Nx.to_flat_list(Nx.as_type(cpu_prod_1033, :f32))

      x_prod = Nx.tensor([1.0e-4, 1.0e-4, 1.0e4], type: :f16)
      got_prod = DarkFlameMaster.jit(&ScanOps.cumprod_last/1, device: :gpu).(x_prod)
      ref_prod = ref_eval(&ScanOps.cumprod_last/1, [x_prod])

      assert Nx.to_flat_list(Nx.as_type(got_prod, :f32)) ==
               Nx.to_flat_list(Nx.as_type(ref_prod, :f32))
    end

    test "tiny CPU dot stays standalone pure-libc AOT with f32 accumulation for f16/bf16, zero-K dot_fused applies epilogue, and while tuple swap avoids WAR aliasing" do
      tiny_dot = fn a, b -> Nx.dot(a, b) end
      a_tiny = Nx.tensor([1.0, 2.0, 3.0], type: :f32)
      b_tiny = Nx.tensor([[4.0, 5.0], [6.0, 7.0], [8.0, 9.0]], type: :f32)

      src_tiny = DarkFlameMaster.to_mojo(tiny_dot, [a_tiny, b_tiny], device: :cpu)
      refute src_tiny =~ "DeviceContext"

      dir =
        Path.join(
          System.tmp_dir!(),
          "dfm_tiny_dot_aot_#{System.unique_integer([:positive, :monotonic])}"
        )

      File.mkdir_p!(dir)
      on_exit(fn -> File.rm_rf(dir) end)

      {:ok, build} =
        DarkFlameMaster.Toolchain.compile_shared_lib(src_tiny,
          device: :cpu,
          cache_dir: dir,
          standalone_cpu: true
        )

      assert build.standalone == true
      assert DarkFlameMaster.Toolchain.standalone_shared_lib?(build.path)

      assert_all_close(
        DarkFlameMaster.jit(tiny_dot, device: :cpu).(a_tiny, b_tiny),
        ref_eval(tiny_dot, [a_tiny, b_tiny]),
        1.0e-5
      )

      # Tiny f16 & bf16 CPU dots accumulate in f32 (no intermediate f16 Inf) AND stay standalone
      a_f16 = Nx.tensor([60_000.0, 60_000.0, -60_000.0], type: :f16)
      b_f16 = Nx.tensor([1.0, 1.0, 1.0], type: :f16)
      src_f16 = DarkFlameMaster.to_mojo(tiny_dot, [a_f16, b_f16], device: :cpu)
      refute src_f16 =~ "DeviceContext"

      {:ok, build_f16} =
        DarkFlameMaster.Toolchain.compile_shared_lib(src_f16,
          device: :cpu,
          cache_dir: dir,
          standalone_cpu: true
        )

      assert build_f16.standalone == true
      assert DarkFlameMaster.Toolchain.standalone_shared_lib?(build_f16.path)

      got_f16_1d = DarkFlameMaster.jit(tiny_dot, device: :cpu).(a_f16, b_f16)
      assert Nx.to_number(Nx.as_type(got_f16_1d, :f32)) == 60_000.0

      a_f16_2d = Nx.reshape(a_f16, {1, 3})
      b_f16_2d = Nx.reshape(b_f16, {3, 1})
      got_f16_2d = DarkFlameMaster.jit(tiny_dot, device: :cpu).(a_f16_2d, b_f16_2d)
      assert Nx.to_number(Nx.as_type(got_f16_2d[0][0], :f32)) == 60_000.0

      batched_tiny = fn x, y -> Nx.dot(x, [2], [0], y, [1], [0]) end
      a_f16_3d = Nx.broadcast(a_f16_2d, {2, 1, 3})
      b_f16_3d = Nx.broadcast(b_f16_2d, {2, 3, 1})
      got_f16_3d = DarkFlameMaster.jit(batched_tiny, device: :cpu).(a_f16_3d, b_f16_3d)
      assert Nx.to_flat_list(Nx.as_type(got_f16_3d, :f32)) == [60_000.0, 60_000.0]

      # Tiny bf16 dots accumulate in f32 (1024 + 8*1 == 1032, not bf16-swallowed 1024) AND stay standalone
      a_bf16 = Nx.tensor([1024.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], type: :bf16)
      b_bf16 = Nx.broadcast(Nx.tensor(1.0, type: :bf16), {9})
      src_bf16 = DarkFlameMaster.to_mojo(tiny_dot, [a_bf16, b_bf16], device: :cpu)
      refute src_bf16 =~ "DeviceContext"

      {:ok, build_bf16} =
        DarkFlameMaster.Toolchain.compile_shared_lib(src_bf16,
          device: :cpu,
          cache_dir: dir,
          standalone_cpu: true
        )

      assert build_bf16.standalone == true
      assert DarkFlameMaster.Toolchain.standalone_shared_lib?(build_bf16.path)

      got_bf16_1d = DarkFlameMaster.jit(tiny_dot, device: :cpu).(a_bf16, b_bf16)
      assert Nx.to_number(Nx.as_type(got_bf16_1d, :f32)) == 1032.0

      a_bf16_2d = Nx.reshape(a_bf16, {1, 9})
      b_bf16_2d = Nx.reshape(b_bf16, {9, 1})
      got_bf16_2d = DarkFlameMaster.jit(tiny_dot, device: :cpu).(a_bf16_2d, b_bf16_2d)
      assert Nx.to_number(Nx.as_type(got_bf16_2d[0][0], :f32)) == 1032.0

      a_bf16_3d = Nx.broadcast(a_bf16_2d, {2, 1, 9})
      b_bf16_3d = Nx.broadcast(b_bf16_2d, {2, 9, 1})
      got_bf16_3d = DarkFlameMaster.jit(batched_tiny, device: :cpu).(a_bf16_3d, b_bf16_3d)
      assert Nx.to_flat_list(Nx.as_type(got_bf16_3d, :f32)) == [1032.0, 1032.0]

      # Zero-K fused dot + bias epilogue lowers to :dot_fused, stays standalone AOT, and writes exact bias
      fused_zero_k = fn a, b, bias -> Nx.add(Nx.dot(a, b), bias) end
      a0 = Nx.broadcast(Nx.tensor(0.0, type: :f32), {3, 0})
      b0 = Nx.broadcast(Nx.tensor(0.0, type: :f32), {0, 2})
      bias0 = Nx.tensor([1.5, -2.25], type: :f32)

      g_z0 =
        DarkFlameMaster.to_graph(fused_zero_k, [a0, b0, bias0],
          device: :cpu,
          fuse_matmul_epilogue: true
        )

      assert Enum.any?(g_z0.stages, &match?({:dot_fused, _}, &1))

      src_z0 =
        DarkFlameMaster.to_mojo(fused_zero_k, [a0, b0, bias0],
          device: :cpu,
          fuse_matmul_epilogue: true
        )

      refute src_z0 =~ "DeviceContext"

      {:ok, build_z0} =
        DarkFlameMaster.Toolchain.compile_shared_lib(src_z0,
          device: :cpu,
          cache_dir: dir,
          standalone_cpu: true
        )

      assert build_z0.standalone == true
      assert DarkFlameMaster.Toolchain.standalone_shared_lib?(build_z0.path)

      assert_all_close(
        DarkFlameMaster.jit(fused_zero_k, device: :cpu, fuse_matmul_epilogue: true).(
          a0,
          b0,
          bias0
        ),
        ref_eval(fused_zero_k, [a0, b0, bias0]),
        1.0e-6
      )

      # CPU while loop swapping state tuple {i + 1, b, a} preserves both values across iterations
      ta = Nx.tensor([1.0, 2.0, 3.0], type: :f32)
      tb = Nx.tensor([10.0, 20.0, 30.0], type: :f32)
      {ga, gb} = DarkFlameMaster.jit(&ScanOps.swap_loop/2, device: :cpu).(ta, tb)
      {ra, rb} = ref_eval(&ScanOps.swap_loop/2, [ta, tb])
      assert_all_close(ga, ra, 1.0e-6)
      assert_all_close(gb, rb, 1.0e-6)
    end
  end
end
