defmodule DarkFlameMaster.DynamicDimsTest do
  use ExUnit.Case, async: false

  import Nx.Defn
  import DarkFlameMaster, only: [mojo_kernel: 2]
  import DarkFlameMaster.Case, only: [default_targets: 0]

  alias DarkFlameMaster.{Backend, GPU, SymDim}

  @boundary_dims [1, 2, 3, 4, 15, 16, 17, 31, 32, 33, 129, 512]

  ## Test defn Workloads

  defn fused_elem_bias_mean(x, bias) do
    shifted = Nx.sin(x) * 0.5 + Nx.broadcast(bias, Nx.shape(x), axes: [1])
    {shifted, Nx.mean(shifted, axes: [0])}
  end

  defn matmul_bias_silu(x, w, b) do
    y = Nx.dot(x, w) + b
    y * Nx.sigmoid(y)
  end

  defn gcn_layer(adj, h, w, b) do
    agg = Nx.dot(adj, h)
    out = Nx.dot(agg, w) + b
    out * Nx.sigmoid(out)
  end

  defn batched_qk(q, k_t) do
    Nx.dot(q, [2], [0], k_t, [1], [0])
  end

  defn kv_cache_concat(past_k, new_k) do
    Nx.concatenate([past_k, new_k], axis: 1)
  end

  defn dynamic_softmax_rows(x) do
    m = Nx.reduce_max(x, axes: [-1], keep_axes: true)
    e = Nx.exp(x - m)
    e / Nx.sum(e, axes: [-1], keep_axes: true)
  end

  defn sdpa_hsd_causal(q, k_t, v) do
    {h, s, d} = Nx.shape(q)
    scores = Nx.dot(q, [2], [0], k_t, [1], [0]) * Nx.rsqrt(Nx.as_type(d, :f32))
    mask = Nx.less_equal(Nx.iota({s, s}, axis: 1), Nx.iota({s, s}, axis: 0))

    masked =
      Nx.select(
        Nx.broadcast(mask, {h, s, s}, axes: [1, 2]),
        scores,
        Nx.Constants.neg_infinity(:f32)
      )

    m = Nx.reduce_max(masked, axes: [-1], keep_axes: true)
    e = Nx.exp(masked - m)
    p = e / Nx.sum(e, axes: [-1], keep_axes: true)
    Nx.dot(p, [2], [0], v, [1], [0])
  end

  defn sdpa_hsd_noncausal(q, k_t, v) do
    {_h, _s, d} = Nx.shape(q)
    scores = Nx.dot(q, [2], [0], k_t, [1], [0]) * Nx.rsqrt(Nx.as_type(d, :f32))
    m = Nx.reduce_max(scores, axes: [-1], keep_axes: true)
    e = Nx.exp(scores - m)
    p = e / Nx.sum(e, axes: [-1], keep_axes: true)
    Nx.dot(p, [2], [0], v, [1], [0])
  end

  defnp rms_norm(x, gamma) do
    {_s, d} = Nx.shape(x)
    sq = x * x
    ms = Nx.sum(sq, axes: [-1], keep_axes: true) / Nx.as_type(d, :f32)
    x * Nx.rsqrt(ms + 1.0e-5) * gamma
  end

  defn llama_block(x, weights) do
    {s, d_model} = Nx.shape(x)
    n_heads = 4
    head_dim = div(d_model, n_heads)

    h1 = rms_norm(x, weights.norm1)
    q = Nx.dot(h1, weights.wq) |> Nx.reshape({s, n_heads, head_dim})
    k = Nx.dot(h1, weights.wk) |> Nx.reshape({s, n_heads, head_dim})
    v = Nx.dot(h1, weights.wv) |> Nx.reshape({s, n_heads, head_dim})

    qh = Nx.transpose(q, axes: [1, 0, 2])
    kt = Nx.transpose(k, axes: [1, 2, 0])
    vh = Nx.transpose(v, axes: [1, 0, 2])

    scores = Nx.dot(qh, [2], [0], kt, [1], [0]) * Nx.rsqrt(Nx.as_type(head_dim, :f32))
    mask = Nx.less_equal(Nx.iota({s, s}, axis: 1), Nx.iota({s, s}, axis: 0))

    masked =
      Nx.select(
        Nx.broadcast(mask, {n_heads, s, s}, axes: [1, 2]),
        scores,
        Nx.Constants.neg_infinity(:f32)
      )

    m = Nx.reduce_max(masked, axes: [-1], keep_axes: true)
    e = Nx.exp(masked - m)
    p = e / Nx.sum(e, axes: [-1], keep_axes: true)
    attn_h = Nx.dot(p, [2], [0], vh, [1], [0])
    attn_shd = Nx.transpose(attn_h, axes: [1, 0, 2])
    attn_flat = Nx.reshape(attn_shd, {s, d_model})

    r1 = x + Nx.dot(attn_flat, weights.wo)
    h2 = rms_norm(r1, weights.norm2)

    gate = Nx.dot(h2, weights.w_gate)
    up = Nx.dot(h2, weights.w_up)
    mlp = gate * Nx.sigmoid(gate) * up
    r1 + Nx.dot(mlp, weights.w_down)
  end

  defn rope_qk_and_attention(q, k, v, cos_table, sin_table) do
    {s, n_heads, head_dim} = Nx.shape(q)
    half_d = div(head_dim, 2)
    total_vecs = s * n_heads

    cos_s = Nx.slice(cos_table, [0, 0], [s, half_d])
    sin_s = Nx.slice(sin_table, [0, 0], [s, half_d])

    {q_rot, k_rot} =
      mojo_kernel([q, k, cos_s, sin_s],
        name: "fused_rope_qk_dyn",
        output:
          {Nx.template({s, n_heads, head_dim}, :f32), Nx.template({s, n_heads, head_dim}, :f32)},
        grid_dim: {:ceil_div, total_vecs, 256},
        block_dim: 256,
        dynamic_args: [total_vecs],
        gpu: """
        def rope_qk_gpu(
            q: Pointer[Float32, MutAnyOrigin],
            k: Pointer[Float32, MutAnyOrigin],
            cos: Pointer[Float32, MutAnyOrigin],
            sin: Pointer[Float32, MutAnyOrigin],
            q_out: Pointer[Float32, MutAnyOrigin],
            k_out: Pointer[Float32, MutAnyOrigin],
            total_vecs: Int64,
        ):
            var vid = Int(block_idx.x * block_dim.x + thread_idx.x)
            if vid < Int(total_vecs):
                var pos = vid // #{n_heads}
                var base = vid * #{head_dim}
                var cbase = pos * #{half_d}
                for j in range(#{half_d}):
                    var c = cos[unsafe_offset=cbase + j]
                    var sn = sin[unsafe_offset=cbase + j]
                    var q0 = q[unsafe_offset=base + j]
                    var q1 = q[unsafe_offset=base + #{half_d} + j]
                    q_out[unsafe_offset=base + j] = q0 * c - q1 * sn
                    q_out[unsafe_offset=base + #{half_d} + j] = q0 * sn + q1 * c
                    var k0 = k[unsafe_offset=base + j]
                    var k1 = k[unsafe_offset=base + #{half_d} + j]
                    k_out[unsafe_offset=base + j] = k0 * c - k1 * sn
                    k_out[unsafe_offset=base + #{half_d} + j] = k0 * sn + k1 * c
        """,
        fallback: fn q_in, k_in, c_in, s_in ->
          c_b = Nx.reshape(c_in, {s, 1, half_d})
          s_b = Nx.reshape(s_in, {s, 1, half_d})
          q0 = Nx.slice(q_in, [0, 0, 0], [s, n_heads, half_d])
          q1 = Nx.slice(q_in, [0, 0, half_d], [s, n_heads, half_d])
          k0 = Nx.slice(k_in, [0, 0, 0], [s, n_heads, half_d])
          k1 = Nx.slice(k_in, [0, 0, half_d], [s, n_heads, half_d])
          qo = Nx.concatenate([q0 * c_b - q1 * s_b, q0 * s_b + q1 * c_b], axis: 2)
          ko = Nx.concatenate([k0 * c_b - k1 * s_b, k0 * s_b + k1 * c_b], axis: 2)
          {qo, ko}
        end
      )

    qh = Nx.transpose(q_rot, axes: [1, 0, 2])
    kt = Nx.transpose(k_rot, axes: [1, 2, 0])
    vh = Nx.transpose(v, axes: [1, 0, 2])
    scores = Nx.dot(qh, [2], [0], kt, [1], [0]) * Nx.rsqrt(Nx.as_type(head_dim, :f32))
    mask = Nx.less_equal(Nx.iota({s, s}, axis: 1), Nx.iota({s, s}, axis: 0))

    masked =
      Nx.select(
        Nx.broadcast(mask, {n_heads, s, s}, axes: [1, 2]),
        scores,
        Nx.Constants.neg_infinity(:f32)
      )

    m = Nx.reduce_max(masked, axes: [-1], keep_axes: true)
    e = Nx.exp(masked - m)
    p = e / Nx.sum(e, axes: [-1], keep_axes: true)
    out_h = Nx.dot(p, [2], [0], vh, [1], [0])
    Nx.transpose(out_h, axes: [1, 0, 2])
  end

  defn slice_table_add(x, table) do
    {seq, d} = Nx.shape(x)
    x + Nx.slice(table, [0, 0], [seq, d])
  end

  defn shift_minus_one(x) do
    {seq, d} = Nx.shape(x)
    Nx.slice(x, [0, 0], [seq - 1, d]) * 2.0
  end

  defn shift_minus_four(x) do
    {seq, d} = Nx.shape(x)
    Nx.slice(x, [0, 0], [seq - 4, d])
  end

  defn container_in_tuple_out(state, delta) do
    y = state.x * 2.0 + delta
    cache = Nx.concatenate([state.past, y], axis: 0)
    {y, cache}
  end

  defn host_branch_on_seq(x) do
    {seq, _d} = Nx.shape(x)

    if seq > 64 do
      Nx.exp(x)
    else
      Nx.sin(x)
    end
  end

  defn bad_interpolated_custom_kernel(x) do
    {seq, cols} = Nx.shape(x)
    n = seq * cols

    mojo_kernel([x],
      output: Nx.template({seq, cols}, :f32),
      grid_dim: {:ceil_div, n, 256},
      block_dim: 256,
      gpu: """
      def bad_interp(
          src: Pointer[Float32, MutAnyOrigin],
          dst: Pointer[Float32, MutAnyOrigin],
      ):
          var i = Int(block_idx.x * block_dim.x + thread_idx.x)
          if i < #{n}:
              dst[unsafe_offset=i] = src[unsafe_offset=i] * Float32(2.0)
      """
    )
  end

  ## Helpers

  defp rand_tensor(shape, seed) do
    key = Nx.Random.key(seed)
    {t, _} = Nx.Random.uniform(key, -0.5, 0.5, shape: shape, type: :f32)
    t
  end

  defp assert_all_close(actual, expected, atol) do
    a = Nx.backend_copy(actual, Nx.BinaryBackend)
    e = Nx.backend_copy(expected, Nx.BinaryBackend)
    assert a.shape == e.shape
    assert a.type == e.type

    if Nx.size(a) > 0 do
      max_diff =
        Nx.subtract(a, e)
        |> Nx.abs()
        |> Nx.reduce_max()
        |> Nx.squeeze()
        |> Nx.to_number()

      assert max_diff <= atol,
             "max_diff=#{max_diff} exceeded tolerance #{atol} for shape #{inspect(a.shape)}"
    end
  end

  defp cache_file_count do
    dir = DarkFlameMaster.Toolchain.cache_root()
    Path.wildcard(Path.join([dir, "**", "libdfm_*.{dylib,so}"])) |> length()
  end

  defp build_llama_weights(d_model, d_ff) do
    %{
      norm1: rand_tensor({d_model}, 101) |> Nx.abs() |> Nx.add(0.5),
      wq: rand_tensor({d_model, d_model}, 102) |> Nx.multiply(0.15),
      wk: rand_tensor({d_model, d_model}, 103) |> Nx.multiply(0.15),
      wv: rand_tensor({d_model, d_model}, 104) |> Nx.multiply(0.15),
      wo: rand_tensor({d_model, d_model}, 105) |> Nx.multiply(0.15),
      norm2: rand_tensor({d_model}, 106) |> Nx.abs() |> Nx.add(0.5),
      w_gate: rand_tensor({d_model, d_ff}, 107) |> Nx.multiply(0.15),
      w_up: rand_tensor({d_model, d_ff}, 108) |> Nx.multiply(0.15),
      w_down: rand_tensor({d_ff, d_model}, 109) |> Nx.multiply(0.15)
    }
  end

  ## 1. Symbolic Algebra & Type-Safe Guards

  test "SymDim canonical polynomial algebra and Erlang term-ordering guard safety" do
    s0 = SymDim.sym(0)
    s1 = SymDim.sym(1)

    assert SymDim.mul(SymDim.mul(s0, s1), 2048) == SymDim.mul(2048, SymDim.mul(s1, s0))
    assert SymDim.add(s0, s1) == SymDim.add(s1, s0)
    assert SymDim.div_exact(SymDim.mul(2048, s0), 64) == {:ok, SymDim.mul(32, s0)}
    assert SymDim.div_exact(SymDim.mul(s0, s1), s0) == {:ok, s1}

    # Erlang orders integers < maps/structs, so typed helpers must reject symbolic values
    assert SymDim.static_int?(s0) == false
    assert SymDim.static_gte?(s0, 16) == false
    assert SymDim.static_gt?(s0, 0) == false
    assert SymDim.static_lte?(s0, 1) == false
    assert SymDim.static_eq?(s0, 1) == false
    assert SymDim.always_positive?(s0) == true
    assert SymDim.always_positive?(SymDim.sub(s0, 1)) == false
    assert SymDim.divisible_by?(SymDim.mul(16, s0), 4) == true
    assert SymDim.divisible_by?(SymDim.mul(17, s0), 4) == false

    # Closure under Sum and Prod with Align/Max1
    a1 = SymDim.align_up(SymDim.max_one(SymDim.mul(SymDim.sub(s0, 1), 4)), 256)
    a2 = SymDim.align_up(SymDim.mul(s1, 68), 256)
    total = SymDim.add(a1, a2)
    assert SymDim.eval(total, {1, 3}) == 256 + 256
    assert SymDim.eval(total, {100, 10}) == 512 + 768
  end

  ## 2. Boundary Sweep Across [1..512] with Zero Recompilation (GPU + CPU)

  test "fused elementwise + broadcast + dynamic Nx.mean matches BinaryBackend across 12 boundary dims with zero recompilation" do
    for target <- default_targets() do
      for cols <- [17, 64] do
        x_tmpl = DarkFlameMaster.dyn({:seq, cols}, :f32)
        b_tmpl = Nx.template({cols}, :f32)

        compiled =
          DarkFlameMaster.compile(&fused_elem_bias_mean/2, [x_tmpl, b_tmpl], device: target)

        bias = rand_tensor({cols}, 200 + cols)

        before_files = cache_file_count()

        for seq <- @boundary_dims do
          x = rand_tensor({seq, cols}, 300 + seq)
          {got_shifted, got_mean} = compiled.(x, bias)
          {exp_shifted, exp_mean} = Nx.Defn.jit_apply(&fused_elem_bias_mean/2, [x, bias])

          assert_all_close(got_shifted, exp_shifted, 1.0e-4)
          assert_all_close(got_mean, exp_mean, 1.0e-4)
        end

        assert cache_file_count() == before_files
      end
    end
  end

  test "dynamic M MatMul + fused bias/SiLU epilogue matches BinaryBackend across [1..512] on CPU and GPU" do
    w = rand_tensor({64, 96}, 401)
    b = rand_tensor({96}, 402)
    x_tmpl = DarkFlameMaster.dyn({:m, 64}, :f32)

    for target <- default_targets() do
      compiled = DarkFlameMaster.compile(&matmul_bias_silu/3, [x_tmpl, w, b], device: target)
      before_files = cache_file_count()

      for m <- @boundary_dims do
        x = rand_tensor({m, 64}, 500 + m)
        got = compiled.(x, w, b)
        exp = Nx.Defn.jit_apply(&matmul_bias_silu/3, [x, w, b])
        assert_all_close(got, exp, 3.0e-3)
      end

      assert cache_file_count() == before_files
    end
  end

  test "GCN dynamic M and K matmul + epilogue matches BinaryBackend on CPU and GPU" do
    w = rand_tensor({48, 32}, 601)
    b = rand_tensor({32}, 602)
    adj_tmpl = DarkFlameMaster.dyn({:n, :n}, :f32)
    h_tmpl = DarkFlameMaster.dyn({:n, 48}, :f32)

    for target <- default_targets() do
      compiled = DarkFlameMaster.compile(&gcn_layer/4, [adj_tmpl, h_tmpl, w, b], device: target)
      before_files = cache_file_count()

      for n <- [1, 2, 3, 17, 32, 65, 129] do
        adj = rand_tensor({n, n}, 700 + n) |> Nx.multiply(0.1)
        h = rand_tensor({n, 48}, 800 + n)
        got = compiled.(adj, h, w, b)
        exp = Nx.Defn.jit_apply(&gcn_layer/4, [adj, h, w, b])
        assert_all_close(got, exp, 3.0e-3)
      end

      assert cache_file_count() == before_files
    end
  end

  test "dynamic batched matmul with dynamic B and S matches BinaryBackend on CPU and GPU" do
    q_tmpl = DarkFlameMaster.dyn({:b, :s, 32}, :f32)
    kt_tmpl = DarkFlameMaster.dyn({:b, 32, :s}, :f32)

    for target <- default_targets() do
      compiled = DarkFlameMaster.compile(&batched_qk/2, [q_tmpl, kt_tmpl], device: target)

      for {b, s} <- [{1, 1}, {2, 17}, {5, 33}, {3, 64}] do
        q = rand_tensor({b, s, 32}, 900 + b * 100 + s)
        kt = rand_tensor({b, 32, s}, 950 + b * 100 + s)
        got = compiled.(q, kt)
        exp = Nx.Defn.jit_apply(&batched_qk/2, [q, kt])
        assert_all_close(got, exp, 3.0e-3)
      end
    end
  end

  ## 3. Real-World Workloads: Llama-3 Block, Custom RoPE+Attention, SDPA :hsd, Dynamic Softmax, KV-Cache

  @tag :gpu
  test "Llama-3 Transformer Block fuses RMSNorm + FlashAttention :shd + MatMul epilogue and matches BinaryBackend across [1..256]" do
    d_model = 128
    d_ff = 256
    weights = build_llama_weights(d_model, d_ff)
    x_tmpl = DarkFlameMaster.dyn({:seq, d_model}, :f32)

    graph = DarkFlameMaster.to_graph(&llama_block/2, [x_tmpl, weights], device: :gpu)
    stage_kinds = Enum.map(graph.stages, &elem(&1, 0))
    assert :rms_norm in stage_kinds
    assert :flash_attention in stage_kinds

    assert Enum.any?(
             graph.stages,
             &match?(
               {:flash_attention,
                %{
                  q_layout: :shd,
                  k_layout: :shd,
                  v_layout: :shd,
                  o_layout: :shd,
                  mask_kind: :causal
                }},
               &1
             )
           )

    compiled = DarkFlameMaster.compile(&llama_block/2, [x_tmpl, weights], device: :gpu)

    gpu_weights =
      Map.new(weights, fn {k, v} -> {k, Nx.backend_copy(v, {Backend, device: :gpu})} end)

    before_files = cache_file_count()

    for seq <- [1, 2, 3, 17, 31, 32, 33, 129, 256] do
      x = rand_tensor({seq, d_model}, 1000 + seq)
      exp = Nx.Defn.jit_apply(&llama_block/2, [x, weights])

      # Host-bridged call
      got_host = compiled.(x, weights)
      assert_all_close(got_host, exp, 5.0e-3)

      # Device-resident zero-copy call
      x_gpu = Nx.backend_copy(x, {Backend, device: :gpu})
      got_gpu = compiled.(x_gpu, gpu_weights)
      assert %Backend{} = got_gpu.data
      assert got_gpu.shape == {seq, d_model}
      assert_all_close(got_gpu, exp, 5.0e-3)
    end

    assert cache_file_count() == before_files
  end

  @tag :gpu
  test "custom Mojo GPU fused_rope_qk with :dynamic_args + {:ceil_div, ...} and FlashAttention matches fallback reference" do
    n_heads = 4
    head_dim = 32
    half_d = div(head_dim, 2)
    max_seq = 256

    cos_table = rand_tensor({max_seq, half_d}, 1201)
    sin_table = rand_tensor({max_seq, half_d}, 1202)
    q_tmpl = DarkFlameMaster.dyn({:seq, n_heads, head_dim}, :f32)

    compiled =
      DarkFlameMaster.compile(
        &rope_qk_and_attention/5,
        [q_tmpl, q_tmpl, q_tmpl, cos_table, sin_table],
        device: :gpu
      )

    before_files = cache_file_count()

    for seq <- [1, 2, 17, 65, 129] do
      q = rand_tensor({seq, n_heads, head_dim}, 1300 + seq)
      k = rand_tensor({seq, n_heads, head_dim}, 1400 + seq)
      v = rand_tensor({seq, n_heads, head_dim}, 1500 + seq)

      got = compiled.(q, k, v, cos_table, sin_table)
      exp = Nx.Defn.jit_apply(&rope_qk_and_attention/5, [q, k, v, cos_table, sin_table])
      assert_all_close(got, exp, 3.0e-3)
    end

    assert cache_file_count() == before_files
  end

  @tag :gpu
  test "SDPA :hsd layout (causal and non-causal) uses dynamic FlashAttention scratch and matches BinaryBackend across [1..129]" do
    h = 4
    d = 32
    q_tmpl = DarkFlameMaster.dyn({h, :s, d}, :f32)
    kt_tmpl = DarkFlameMaster.dyn({h, d, :s}, :f32)
    v_tmpl = DarkFlameMaster.dyn({h, :s, d}, :f32)

    g_causal =
      DarkFlameMaster.to_graph(&sdpa_hsd_causal/3, [q_tmpl, kt_tmpl, v_tmpl], device: :gpu)

    assert Enum.any?(
             g_causal.stages,
             &match?(
               {:flash_attention, %{q_layout: :hsd, o_layout: :hsd, mask_kind: :causal}},
               &1
             )
           )

    c_causal =
      DarkFlameMaster.compile(&sdpa_hsd_causal/3, [q_tmpl, kt_tmpl, v_tmpl], device: :gpu)

    c_noncausal =
      DarkFlameMaster.compile(&sdpa_hsd_noncausal/3, [q_tmpl, kt_tmpl, v_tmpl], device: :gpu)

    for s <- [1, 2, 17, 33, 129] do
      q = rand_tensor({h, s, d}, 1600 + s)
      kt = rand_tensor({h, d, s}, 1700 + s)
      v = rand_tensor({h, s, d}, 1800 + s)

      assert_all_close(
        c_causal.(q, kt, v),
        Nx.Defn.jit_apply(&sdpa_hsd_causal/3, [q, kt, v]),
        3.0e-3
      )

      assert_all_close(
        c_noncausal.(q, kt, v),
        Nx.Defn.jit_apply(&sdpa_hsd_noncausal/3, [q, kt, v]),
        3.0e-3
      )
    end
  end

  @tag :gpu
  test "standalone dynamic-cols GPU softmax matches BinaryBackend across [1..300]" do
    x_tmpl = DarkFlameMaster.dyn({:rows, :cols}, :f32)
    graph = DarkFlameMaster.to_graph(&dynamic_softmax_rows/1, [x_tmpl], device: :gpu)
    assert Enum.any?(graph.stages, &match?({:softmax, _}, &1))

    compiled = DarkFlameMaster.compile(&dynamic_softmax_rows/1, [x_tmpl], device: :gpu)

    for {r, c} <- [{1, 1}, {3, 3}, {5, 17}, {8, 64}, {4, 129}, {2, 300}] do
      x = rand_tensor({r, c}, 1900 + r * 10 + c)
      got = compiled.(x)
      exp = Nx.Defn.jit_apply(&dynamic_softmax_rows/1, [x])
      assert_all_close(got, exp, 2.0e-4)
    end
  end

  test "KV-cache concatenate (past_len + q_len) and Nx.Container map inputs / tuple outputs work on CPU and GPU" do
    past_tmpl = DarkFlameMaster.dyn({4, :past, 32}, :f32)
    new_tmpl = DarkFlameMaster.dyn({4, :q, 32}, :f32)

    for target <- default_targets() do
      compiled =
        DarkFlameMaster.compile(&kv_cache_concat/2, [past_tmpl, new_tmpl], device: target)

      for {past, q} <- [{1, 1}, {17, 1}, {129, 16}, {3, 33}] do
        p = rand_tensor({4, past, 32}, 2000 + past)
        n = rand_tensor({4, q, 32}, 2100 + q)
        got = compiled.(p, n)
        exp = Nx.Defn.jit_apply(&kv_cache_concat/2, [p, n])
        assert got.shape == {4, past + q, 32}
        assert_all_close(got, exp, 1.0e-6)
      end
    end

    state_tmpl = %{
      x: DarkFlameMaster.dyn({:q, 16}, :f32),
      past: DarkFlameMaster.dyn({:past, 16}, :f32)
    }

    delta_tmpl = DarkFlameMaster.dyn({:q, 16}, :f32)

    for target <- default_targets() do
      compiled =
        DarkFlameMaster.compile(&container_in_tuple_out/2, [state_tmpl, delta_tmpl],
          device: target
        )

      for {past, q} <- [{1, 1}, {17, 5}, {64, 13}] do
        state = %{x: rand_tensor({q, 16}, 2200 + q), past: rand_tensor({past, 16}, 2300 + past)}
        delta = rand_tensor({q, 16}, 2400 + q)
        {got_y, got_cache} = compiled.(state, delta)
        {exp_y, exp_cache} = Nx.Defn.jit_apply(&container_in_tuple_out/2, [state, delta])

        assert got_y.shape == {q, 16}
        assert got_cache.shape == {past + q, 16}
        assert_all_close(got_y, exp_y, 1.0e-5)
        assert_all_close(got_cache, exp_cache, 1.0e-5)
      end
    end
  end

  ## 4. Domain Guards, Zero-Size Intermediates & Compile-Time Rejection

  test "static table slice domain guard allows seq <= 256 and rejects seq > 256 before GPU launch" do
    table = rand_tensor({256, 32}, 2500)
    x_tmpl = DarkFlameMaster.dyn({:seq, 32}, :f32)

    for target <- default_targets() do
      compiled = DarkFlameMaster.compile(&slice_table_add/2, [x_tmpl, table], device: target)

      for seq <- [1, 17, 256] do
        x = rand_tensor({seq, 32}, 2600 + seq)

        assert_all_close(
          compiled.(x, table),
          Nx.Defn.jit_apply(&slice_table_add/2, [x, table]),
          1.0e-5
        )
      end

      assert_raise ArgumentError, ~r/domain guard failed.*slice/, fn ->
        compiled.(rand_tensor({257, 32}, 2700), table)
      end

      assert_raise ArgumentError, ~r/domain guard failed.*slice/, fn ->
        compiled.(rand_tensor({4096, 32}, 2701), table)
      end
    end
  end

  test "derived zero-size slice (seq - 1 at seq = 1) succeeds safely and negative slice (seq - 4 at seq = 1) is rejected" do
    x_tmpl = DarkFlameMaster.dyn({:seq, 32}, :f32)

    for target <- default_targets() do
      c_minus_1 = DarkFlameMaster.compile(&shift_minus_one/1, [x_tmpl], device: target)

      # seq = 1 -> derived {0, 32} empty tensor (must not crash Metal with grid_dim=0!)
      out_empty = c_minus_1.(rand_tensor({1, 32}, 2801))
      assert out_empty.shape == {0, 32}

      for seq <- [2, 17, 64] do
        x = rand_tensor({seq, 32}, 2800 + seq)
        assert_all_close(c_minus_1.(x), Nx.Defn.jit_apply(&shift_minus_one/1, [x]), 1.0e-5)
      end

      c_minus_4 = DarkFlameMaster.compile(&shift_minus_four/1, [x_tmpl], device: target)
      assert c_minus_4.(rand_tensor({4, 32}, 2904)).shape == {0, 32}

      x17 = rand_tensor({17, 32}, 2917)
      assert_all_close(c_minus_4.(x17), Nx.Defn.jit_apply(&shift_minus_four/1, [x17]), 1.0e-5)

      assert_raise ArgumentError, ~r/domain guard failed/, fn ->
        c_minus_4.(rand_tensor({1, 32}, 2901))
      end

      assert_raise ArgumentError, ~r/domain guard failed/, fn ->
        c_minus_4.(rand_tensor({3, 32}, 2903))
      end
    end
  end

  test "rejects shared dynamic symbol mismatch, host control flow on dynamic dims, and interpolated custom kernel source" do
    # Shared symbol mismatch at runtime
    q_tmpl = DarkFlameMaster.dyn({4, :s, 32}, :f32)
    kt_tmpl = DarkFlameMaster.dyn({4, 32, :s}, :f32)
    c_bmm = DarkFlameMaster.compile(&batched_qk/2, [q_tmpl, kt_tmpl], device: :cpu)

    assert_raise ArgumentError, ~r/shared dynamic dimension :s mismatch/, fn ->
      c_bmm.(rand_tensor({4, 17, 32}, 3001), rand_tensor({4, 32, 19}, 3002))
    end

    # Host Elixir branch on dynamic dimension caught by P_check = 257
    x_tmpl = DarkFlameMaster.dyn({:seq, 16}, :f32)

    assert_raise ArgumentError, ~r/dynamic compilation failed/, fn ->
      DarkFlameMaster.compile(&host_branch_on_seq/1, [x_tmpl], device: :cpu)
    end

    # Custom kernel string-interpolating dynamic dimension caught clearly
    assert_raise ArgumentError, ~r/:dynamic_args/, fn ->
      DarkFlameMaster.compile(&bad_interpolated_custom_kernel/1, [x_tmpl], device: :gpu)
    end
  end

  ## 5. 16-Process Concurrent Oscillating-Shape Stress Test (sync: true and sync: false)

  @tag :gpu
  test "16 concurrent BEAM tasks hammer one dynamic GPU Llama-3 block with oscillating shapes under sync: true and sync: false" do
    d_model = 128
    d_ff = 256
    weights = build_llama_weights(d_model, d_ff)

    gpu_weights =
      Map.new(weights, fn {k, v} -> {k, Nx.backend_copy(v, {Backend, device: :gpu})} end)

    x_tmpl = DarkFlameMaster.dyn({:seq, d_model}, :f32)

    shapes = [1, 256, 17, 129, 3, 64, 33, 2]

    refs =
      Map.new(shapes, fn seq ->
        x = rand_tensor({seq, d_model}, 4000 + seq)
        exp = Nx.Defn.jit_apply(&llama_block/2, [x, weights])
        {seq, {x, exp}}
      end)

    for sync? <- [true, false] do
      compiled =
        DarkFlameMaster.compile(&llama_block/2, [x_tmpl, weights], device: :gpu, sync: sync?)

      tasks =
        for worker <- 1..16 do
          Task.async(fn ->
            for iter <- 0..7 do
              seq = Enum.at(shapes, rem(worker + iter * 3, length(shapes)))
              {x, exp} = Map.fetch!(refs, seq)
              x_gpu = Nx.backend_copy(x, {Backend, device: :gpu})
              out = compiled.(x_gpu, gpu_weights)
              assert out.shape == {seq, d_model}
              assert_all_close(out, exp, 5.0e-3)
              :ok = Nx.backend_deallocate(out)
              :ok = Nx.backend_deallocate(x_gpu)
            end

            :ok
          end)
        end

      results = Task.await_many(tasks, 60_000)
      assert Enum.all?(results, &(&1 == :ok))
    end

    Enum.each(gpu_weights, fn {_k, t} -> :ok = Nx.backend_deallocate(t) end)
    :ok = GPU.sync()
    :ok = GPU.free_pooled_memory()
  end

  ## 6. Zero-Macro DarkFlameMaster.jit/2 and jit_apply/3

  @tag :gpu
  test "DarkFlameMaster.jit/2 caches polymorphically by static dims and reuses kernels across dynamic dims" do
    forward = DarkFlameMaster.jit(&llama_block/2, device: :gpu, dynamic: [{0, 0, :seq}])

    # Static configuration A: d_model = 128, d_ff = 256
    w128 = build_llama_weights(128, 256)
    x128_a = rand_tensor({17, 128}, 5101)

    assert_all_close(
      forward.(x128_a, w128),
      Nx.Defn.jit_apply(&llama_block/2, [x128_a, w128]),
      5.0e-3
    )

    files_after_128 = cache_file_count()

    for seq <- [1, 33, 129] do
      x = rand_tensor({seq, 128}, 5100 + seq)
      assert_all_close(forward.(x, w128), Nx.Defn.jit_apply(&llama_block/2, [x, w128]), 5.0e-3)
    end

    assert cache_file_count() == files_after_128

    # Static configuration B: d_model = 256, d_ff = 512 (compiles a second polymorphic specialization)
    w256 = build_llama_weights(256, 512)
    x256_a = rand_tensor({3, 256}, 5203)

    assert_all_close(
      forward.(x256_a, w256),
      Nx.Defn.jit_apply(&llama_block/2, [x256_a, w256]),
      5.0e-3
    )

    files_after_256 = cache_file_count()

    for seq <- [1, 33] do
      x = rand_tensor({seq, 256}, 5200 + seq)
      assert_all_close(forward.(x, w256), Nx.Defn.jit_apply(&llama_block/2, [x, w256]), 5.0e-3)
    end

    assert cache_file_count() == files_after_256
  end

  @tag :gpu
  test "DarkFlameMaster.jit_apply/3 supports nested container paths, negative axes, validation, and concurrent single-flight" do
    dyn = [{0, [:x], -2, :q}, {0, [:past], 0, :past}, {1, 0, :q}]

    for {past, q} <- [{1, 1}, {17, 5}, {64, 13}] do
      state = %{x: rand_tensor({q, 16}, 5300 + q), past: rand_tensor({past, 16}, 5400 + past)}
      delta = rand_tensor({q, 16}, 5500 + q)

      {got_y, got_cache} =
        DarkFlameMaster.jit_apply(&container_in_tuple_out/2, [state, delta],
          device: :gpu,
          dynamic: dyn
        )

      {exp_y, exp_cache} = Nx.Defn.jit_apply(&container_in_tuple_out/2, [state, delta])
      assert_all_close(got_y, exp_y, 1.0e-5)
      assert_all_close(got_cache, exp_cache, 1.0e-5)
    end

    # Validation errors on bad :dynamic spec
    assert_raise ArgumentError, ~r/arg_idx/, fn ->
      DarkFlameMaster.jit(&container_in_tuple_out/2, dynamic: [{5, 0, :q}])
    end

    assert_raise ArgumentError, ~r/unmatched :dynamic/, fn ->
      state = %{x: rand_tensor({4, 16}, 5601), past: rand_tensor({4, 16}, 5602)}
      delta = rand_tensor({4, 16}, 5603)

      DarkFlameMaster.jit_apply(&container_in_tuple_out/2, [state, delta],
        device: :cpu,
        dynamic: [{0, [:missing_key], 0, :q}]
      )
    end

    # Concurrent cold-start single-flight across 8 BEAM tasks with varying M
    w = rand_tensor({64, 96}, 5701)
    b = rand_tensor({96}, 5702)
    DarkFlameMaster.clear_cache()

    tasks =
      for m <- [1, 17, 33, 64, 5, 129, 3, 48] do
        Task.async(fn ->
          x = rand_tensor({m, 64}, 5800 + m)

          got =
            DarkFlameMaster.jit_apply(&matmul_bias_silu/3, [x, w, b],
              device: :gpu,
              dynamic: [{0, 0, :m}]
            )

          exp = Nx.Defn.jit_apply(&matmul_bias_silu/3, [x, w, b])
          assert_all_close(got, exp, 3.0e-3)
          :ok
        end)
      end

    assert Enum.all?(Task.await_many(tasks, 60_000), &(&1 == :ok))
  end
end
