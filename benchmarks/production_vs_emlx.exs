Mix.install([
  {:nx, "~> 1.1"},
  {:emlx, "~> 0.6"},
  {:dark_flame_master, path: Path.expand("..", __DIR__)}
])

defmodule ProductionBench do
  import Nx.Defn
  import DarkFlameMaster.CustomKernel

  ## Shared Production Building Blocks (100% Standard Nx.defn)

  defn rms_norm(x, gamma) do
    sq_mean = Nx.sum(x * x, axes: [-1], keep_axes: true) / Nx.axis_size(x, -1)
    x * Nx.rsqrt(sq_mean + 1.0e-5) * gamma
  end

  defn gelu_tanh(x) do
    c = 0.7978845608028654
    0.5 * x * (1.0 + Nx.tanh(c * (x + 0.044715 * Nx.pow(x, 3.0))))
  end

  defn softmax_last(x) do
    m = Nx.reduce_max(x, axes: [-1], keep_axes: true)
    e = Nx.exp(x - m)
    e / Nx.sum(e, axes: [-1], keep_axes: true)
  end

  ## 1 & 2. Llama-3 / Qwen2.5 Transformer Decoder Block (Pre-RMSNorm + Causal MHA + SwiGLU FFN)

  defn llama_block(
         x,
         norm1_g,
         wq,
         wk,
         wv,
         wo,
         norm2_g,
         w_gate,
         w_up,
         w_down,
         opts \\ []
       ) do
    n_heads = opts[:n_heads]
    {seq, d_model} = Nx.shape(x)
    head_dim = div(d_model, n_heads)
    scale = Nx.rsqrt(Nx.as_type(head_dim, :f32))

    # Inline causal mask (standard Nx.defn; identical graph for EMLX & DarkFlameMaster)
    rows = Nx.iota({seq, seq}, axis: 0)
    cols = Nx.iota({seq, seq}, axis: 1)
    causal_mask = Nx.less_equal(cols, rows)

    # Pre-Attention RMSNorm
    h = rms_norm(x, norm1_g)

    # Q, K, V projections: [S, D] -> [H, S, Hd]
    q =
      Nx.dot(h, wq)
      |> Nx.reshape({seq, n_heads, head_dim})
      |> Nx.transpose(axes: [1, 0, 2])

    k =
      Nx.dot(h, wk)
      |> Nx.reshape({seq, n_heads, head_dim})
      |> Nx.transpose(axes: [1, 2, 0])

    v =
      Nx.dot(h, wv)
      |> Nx.reshape({seq, n_heads, head_dim})
      |> Nx.transpose(axes: [1, 0, 2])

    # Causal Scaled Dot-Product Attention: [H, S, Hd] @ [H, Hd, S] -> [H, S, S]
    scores = Nx.dot(q, [2], [0], k, [1], [0]) * scale
    masked = Nx.select(causal_mask, scores, -1.0e9)
    probs = softmax_last(masked)

    # Context: [H, S, S] @ [H, S, Hd] -> [H, S, Hd] -> [S, D]
    ctx =
      Nx.dot(probs, [2], [0], v, [1], [0])
      |> Nx.transpose(axes: [1, 0, 2])
      |> Nx.reshape({seq, d_model})

    # Output projection + residual (fuses MatMul + Residual Add!)
    x1 = Nx.dot(ctx, wo) + x

    # Pre-FFN RMSNorm + SwiGLU FFN (fuses MatMul + SiLU and MatMul + Residual!)
    h2 = rms_norm(x1, norm2_g)
    gate = Nx.dot(h2, w_gate)
    gate = gate * Nx.sigmoid(gate)
    up = Nx.dot(h2, w_up)
    Nx.dot(gate * up, w_down) + x1
  end

  ## 3. Dense Graph Convolutional Network (GCN) Layer: RMSNorm(GELU(A_hat @ (H @ W) + b) + H)

  defn gcn_layer(h, a_hat, w, b, gamma) do
    hw = Nx.dot(h, w)
    agg = Nx.dot(a_hat, hw) + b
    out = gelu_tanh(agg) + h
    rms_norm(out, gamma)
  end

  ## 4. Dense Embedding Retrieval + Temperature Softmax (512 x 1536 @ 1536 x 16384)

  defn retrieval_softmax(q, db_t) do
    q_norm = q * Nx.rsqrt(Nx.sum(q * q, axes: [-1], keep_axes: true) + 1.0e-6)
    logits = Nx.dot(q_norm, db_t) * 14.285714
    softmax_last(logits)
  end

  ## 5. Long-Context Multi-Head Causal Self-Attention (32 heads x 1024 x 128)

  defn sdpa_long(q, k_t, v) do
    {_h, seq, head_dim} = Nx.shape(q)
    scale = Nx.rsqrt(Nx.as_type(head_dim, :f32))
    rows = Nx.iota({seq, seq}, axis: 0)
    cols = Nx.iota({seq, seq}, axis: 1)
    causal_mask = Nx.less_equal(cols, rows)
    scores = Nx.dot(q, [2], [0], k_t, [1], [0]) * scale
    masked = Nx.select(causal_mask, scores, -1.0e9)
    probs = softmax_last(masked)
    Nx.dot(probs, [2], [0], v, [1], [0])
  end

  ## 6. Custom Inline Mojo 1.2 GPU Kernel: Vectorized float4 Joint Q/K RoPE inside Nx.defn

  defn fused_rope_qk(q, k, cos_t, sin_t) do
    {seq, heads, hd} = Nx.shape(q)
    half = div(hd, 2)
    vecs_per_row = div(half, 4)
    total_vecs = seq * heads * vecs_per_row

    mojo_kernel([q, k, cos_t, sin_t],
      name: "joint_rope_qk_vec4",
      output: {Nx.template({seq, heads, hd}, :f32), Nx.template({seq, heads, hd}, :f32)},
      grid_dim: div(total_vecs + 255, 256),
      block_dim: 256,
      gpu: """
      def rope_qk_vec4(
          q_in: Pointer[Float32, MutAnyOrigin],
          k_in: Pointer[Float32, MutAnyOrigin],
          c_in: Pointer[Float32, MutAnyOrigin],
          s_in: Pointer[Float32, MutAnyOrigin],
          q_out: Pointer[Float32, MutAnyOrigin],
          k_out: Pointer[Float32, MutAnyOrigin],
      ):
          var v = Int(block_idx.x * block_dim.x + thread_idx.x)
          if v < #{total_vecs}:
              var j = (v % #{vecs_per_row}) * 4
              var row = v // #{vecs_per_row}
              var s = row // #{heads}
              var off = row * #{hd} + j
              var cs_off = s * #{half} + j
              var c = c_in.unsafe_load[width=4](cs_off)
              var sn = s_in.unsafe_load[width=4](cs_off)
              var q0 = q_in.unsafe_load[width=4](off)
              var q1 = q_in.unsafe_load[width=4](off + #{half})
              q_out.unsafe_store[width=4](off, q0 * c - q1 * sn)
              q_out.unsafe_store[width=4](off + #{half}, q0 * sn + q1 * c)
              var k0 = k_in.unsafe_load[width=4](off)
              var k1 = k_in.unsafe_load[width=4](off + #{half})
              k_out.unsafe_store[width=4](off, k0 * c - k1 * sn)
              k_out.unsafe_store[width=4](off + #{half}, k0 * sn + k1 * c)
      """,
      fallback: fn q_in, k_in, c_in, s_in ->
        c = Nx.reshape(c_in, {seq, 1, half})
        sn = Nx.reshape(s_in, {seq, 1, half})
        q0 = Nx.slice(q_in, [0, 0, 0], [seq, heads, half])
        q1 = Nx.slice(q_in, [0, 0, half], [seq, heads, half])
        k0 = Nx.slice(k_in, [0, 0, 0], [seq, heads, half])
        k1 = Nx.slice(k_in, [0, 0, half], [seq, heads, half])

        qr =
          Nx.concatenate(
            [
              Nx.subtract(Nx.multiply(q0, c), Nx.multiply(q1, sn)),
              Nx.add(Nx.multiply(q0, sn), Nx.multiply(q1, c))
            ],
            axis: 2
          )

        kr =
          Nx.concatenate(
            [
              Nx.subtract(Nx.multiply(k0, c), Nx.multiply(k1, sn)),
              Nx.add(Nx.multiply(k0, sn), Nx.multiply(k1, c))
            ],
            axis: 2
          )

        {qr, kr}
      end
    )
  end

  defn llama_block_rope(
         x,
         norm1_g,
         wq,
         wk,
         wv,
         wo,
         cos_t,
         sin_t,
         norm2_g,
         w_gate,
         w_up,
         w_down,
         opts \\ []
       ) do
    n_heads = opts[:n_heads]
    {seq, d_model} = Nx.shape(x)
    head_dim = div(d_model, n_heads)
    scale = Nx.rsqrt(Nx.as_type(head_dim, :f32))

    rows = Nx.iota({seq, seq}, axis: 0)
    cols = Nx.iota({seq, seq}, axis: 1)
    causal_mask = Nx.less_equal(cols, rows)

    h = rms_norm(x, norm1_g)

    q_raw = Nx.dot(h, wq) |> Nx.reshape({seq, n_heads, head_dim})
    k_raw = Nx.dot(h, wk) |> Nx.reshape({seq, n_heads, head_dim})

    # Inline custom Mojo GPU kernel rotates Q and K jointly in ONE kernel launch;
    # EMLX runs the exact same defn via :fallback!
    {q_rot, k_rot} = fused_rope_qk(q_raw, k_raw, cos_t, sin_t)

    q = Nx.transpose(q_rot, axes: [1, 0, 2])
    k = Nx.transpose(k_rot, axes: [1, 2, 0])

    v =
      Nx.dot(h, wv)
      |> Nx.reshape({seq, n_heads, head_dim})
      |> Nx.transpose(axes: [1, 0, 2])

    scores = Nx.dot(q, [2], [0], k, [1], [0]) * scale
    probs = softmax_last(Nx.select(causal_mask, scores, -1.0e9))

    ctx =
      Nx.dot(probs, [2], [0], v, [1], [0])
      |> Nx.transpose(axes: [1, 0, 2])
      |> Nx.reshape({seq, d_model})

    x1 = Nx.dot(ctx, wo) + x

    h2 = rms_norm(x1, norm2_g)
    gate = Nx.dot(h2, w_gate)
    gate = gate * Nx.sigmoid(gate)
    up = Nx.dot(h2, w_up)
    Nx.dot(gate * up, w_down) + x1
  end

  ## Helpers

  defp rand_normal(key, mean, std, shape) do
    # Generate large weight matrices on EMLX GPU in milliseconds (instead of Nx.BinaryBackend pure Elixir)
    Nx.with_default_backend({EMLX.Backend, device: :gpu}, fn ->
      {t, next_key} = Nx.Random.normal(key, mean, std, shape: shape, type: :f32)
      sync_emlx(t)
      {t, next_key}
    end)
  end

  defp sync_emlx(%Nx.Tensor{data: %EMLX.Backend{}} = t) do
    EMLX.eval(EMLX.Backend.from_nx(t))
    :ok
  end

  defp sync_emlx(t) do
    _ = Nx.to_binary(t)
    :ok
  end

  defp time_ms(fun, warmup, iters) do
    for _ <- 1..warmup, do: fun.()
    t0 = System.monotonic_time(:microsecond)
    for _ <- 1..iters, do: fun.()
    t1 = System.monotonic_time(:microsecond)
    (t1 - t0) / 1000.0 / iters
  end

  defp error_stats(a, b) do
    a_emlx = Nx.backend_copy(a, {EMLX.Backend, device: :gpu})
    b_emlx = Nx.backend_copy(b, {EMLX.Backend, device: :gpu})
    diff = Nx.abs(Nx.subtract(a_emlx, b_emlx))
    max_d = diff |> Nx.reduce_max() |> Nx.to_number()
    mean_d = diff |> Nx.mean() |> Nx.to_number()
    {max_d, mean_d}
  end

  defp make_llama_weights(key, d_model, d_ff) do
    s_d = 1.0 / :math.sqrt(d_model)
    s_f = 1.0 / :math.sqrt(d_ff)
    norm1_g = Nx.broadcast(1.0, {d_model}) |> Nx.as_type(:f32) |> Nx.backend_copy({EMLX.Backend, device: :gpu})
    norm2_g = Nx.broadcast(1.0, {d_model}) |> Nx.as_type(:f32) |> Nx.backend_copy({EMLX.Backend, device: :gpu})
    {wq, key} = rand_normal(key, 0.0, s_d, {d_model, d_model})
    {wk, key} = rand_normal(key, 0.0, s_d, {d_model, d_model})
    {wv, key} = rand_normal(key, 0.0, s_d, {d_model, d_model})
    {wo, key} = rand_normal(key, 0.0, s_d, {d_model, d_model})
    {w_gate, key} = rand_normal(key, 0.0, s_d, {d_model, d_ff})
    {w_up, key} = rand_normal(key, 0.0, s_d, {d_model, d_ff})
    {w_down, key} = rand_normal(key, 0.0, s_f, {d_ff, d_model})
    {[norm1_g, wq, wk, wv, wo, norm2_g, w_gate, w_up, w_down], key}
  end

  defp to_emlx_gpu(list) do
    Enum.map(list, fn
      %Nx.Tensor{data: %EMLX.Backend{}} = t -> t
      t -> Nx.backend_copy(t, {EMLX.Backend, device: :gpu})
    end)
  end

  defp to_dfm_gpu(list),
    do: Enum.map(list, &Nx.backend_copy(&1, {DarkFlameMaster.Backend, device: :gpu}))

  def run do
    {:ok, mojo_ver} = DarkFlameMaster.mojo_version()
    IO.puts("Mojo: #{mojo_ver} | CPUs: #{:erlang.system_info(:logical_processors_available)} | EMLX: #{Application.spec(:emlx, :vsn)}")
    IO.puts(String.duplicate("=", 122))

    IO.puts(
      String.pad_trailing("Production Workload", 36) <>
        String.pad_leading("GFLOPs", 9) <>
        String.pad_leading("EMLX GPU", 12) <>
        String.pad_leading("DFM GPU", 12) <>
        String.pad_leading("EMLX TF/s", 11) <>
        String.pad_leading("DFM TF/s", 11) <>
        String.pad_leading("DFM/EMLX", 10) <>
        String.pad_leading("mean_err", 11) <>
        String.pad_leading("max_err", 10)
    )

    IO.puts(String.duplicate("-", 122))

    key = Nx.Random.key(2026)

    # 1. Llama-3 / Qwen2.5-3B scale Transformer Block (S=512, D=2048, FFN=5632, 16 heads)
    key = bench_llama_single(key, 512, 2048, 5632, 16, 15)

    # 2. 6-Layer Stacked Llama-3 Transformer Forward (6x layers, S=256, D=1024, FFN=2816, 8 heads)
    key = bench_llama_stack(key, 6, 256, 1024, 2816, 8, 12)

    # 3. 4-Layer Deep Dense GCN (N=2048 nodes, D=1024 features)
    key = bench_gcn_stack(key, 4, 2048, 1024, 12)

    # 4. Dense Embedding Retrieval + 16K Softmax (512 queries x 16384 corpus x 1536 dim)
    key = bench_retrieval(key, 512, 1536, 16384, 15)

    # 5. Long-Context Multi-Head Causal SDPA (32 heads x 1024 x 128)
    key = bench_sdpa_long(key, 32, 1024, 128, 12)

    # 6. Inline Custom Mojo GPU Kernel: Joint Q/K RoPE (512 x 16 x 128)
    key = bench_rope_custom(key, 512, 16, 128, 30)

    # 7. Full Llama-3 Block + Custom Mojo RoPE + FlashAttention + SwiGLU (512 x 2048, 16h)
    _key = bench_llama_rope(key, 512, 2048, 5632, 16, 15)

    IO.puts(String.duplicate("=", 122))
    IO.puts("All timings are device-resident GPU (weights + inputs on device, strictly synchronized per iter).")
  end

  defp bench_llama_single(key, seq, d, ff, heads, iters) do
    {x, key} = rand_normal(key, 0.0, 0.5, {seq, d})
    {[n1, wq, wk, wv, wo, n2, wg, wu, wd], key} = make_llama_weights(key, d, ff)
    args_emlx = [x, n1, wq, wk, wv, wo, n2, wg, wu, wd]

    fun = fn a, b, c, dd, e, f, h, i, j, k ->
      llama_block(a, b, c, dd, e, f, h, i, j, k, n_heads: heads)
    end

    gflops =
      (4 * 2 * seq * d * d +
         2 * heads * 2 * seq * seq * div(d, heads) +
         3 * 2 * seq * d * ff) / 1.0e9

    run_single(
      "Llama-3 Block (512x2048, 16h)",
      gflops,
      fun,
      args_emlx,
      iters
    )

    key
  end

  defp bench_llama_stack(key, n_layers, seq, d, ff, heads, iters) do
    {x_emlx, key} = rand_normal(key, 0.0, 0.5, {seq, d})

    {layers_emlx, key} =
      Enum.map_reduce(1..n_layers, key, fn _, k ->
        make_llama_weights(k, d, ff)
      end)

    fun = fn a, b, c, dd, e, f, h, i, j, k ->
      llama_block(a, b, c, dd, e, f, h, i, j, k, n_heads: heads)
    end

    x_dfm = Nx.backend_copy(x_emlx, {DarkFlameMaster.Backend, device: :gpu})
    layers_dfm = Enum.map(layers_emlx, &to_dfm_gpu/1)

    [n1e, wqe, wke, wve, woe, n2e, wge, wue, wde] = hd(layers_emlx)
    emlx_fn = Nx.Defn.compile(fun, [x_emlx, n1e, wqe, wke, wve, woe, n2e, wge, wue, wde], compiler: EMLX)

    [n1d, wqd, wkd, wvd, wod, n2d, wgd, wud, wdd] = hd(layers_dfm)
    # Use sync: false per layer and sync once at the end of the 6-layer stack!
    dfm_fn =
      Nx.Defn.compile(
        fun,
        [x_dfm, n1d, wqd, wkd, wvd, wod, n2d, wgd, wud, wdd],
        compiler: DarkFlameMaster,
        device: :gpu,
        sync: false
      )

    run_emlx = fn ->
      out =
        Enum.reduce(layers_emlx, x_emlx, fn [n1, wq, wk, wv, wo, n2, wg, wu, wd], h ->
          emlx_fn.(h, n1, wq, wk, wv, wo, n2, wg, wu, wd)
        end)

      sync_emlx(out)
      out
    end

    run_dfm = fn ->
      out =
        Enum.reduce(layers_dfm, x_dfm, fn [n1, wq, wk, wv, wo, n2, wg, wu, wd], h ->
          dfm_fn.(h, n1, wq, wk, wv, wo, n2, wg, wu, wd)
        end)

      :ok = DarkFlameMaster.GPU.sync()
      out
    end

    ref = run_emlx.()
    actual = run_dfm.()
    {max_err, mean_err} = error_stats(actual, ref)

    emlx_ms = time_ms(run_emlx, 2, iters)
    dfm_ms = time_ms(run_dfm, 2, iters)

    gflops =
      n_layers *
        (4 * 2 * seq * d * d +
           2 * heads * 2 * seq * seq * div(d, heads) +
           3 * 2 * seq * d * ff) / 1.0e9

    print_row(
      "6-Layer Llama Stack (256x1024)",
      gflops,
      emlx_ms,
      dfm_ms,
      mean_err,
      max_err
    )

    key
  end

  defp bench_gcn_stack(key, n_layers, n_nodes, d_feat, iters) do
    {h_emlx, key} = rand_normal(key, 0.0, 0.5, {n_nodes, d_feat})
    # Normalized dense adjacency matrix A_hat (symmetric spectral filter)
    {a_emlx, key} = rand_normal(key, 0.0, 1.0 / :math.sqrt(n_nodes), {n_nodes, n_nodes})

    {layers_emlx, key} =
      Enum.map_reduce(1..n_layers, key, fn _, k ->
        {w, k} = rand_normal(k, 0.0, 1.0 / :math.sqrt(d_feat), {d_feat, d_feat})
        {b, k} = rand_normal(k, 0.0, 0.05, {d_feat})
        g = Nx.broadcast(1.0, {d_feat}) |> Nx.as_type(:f32) |> Nx.backend_copy({EMLX.Backend, device: :gpu})
        {[w, b, g], k}
      end)

    h_dfm = Nx.backend_copy(h_emlx, {DarkFlameMaster.Backend, device: :gpu})
    a_dfm = Nx.backend_copy(a_emlx, {DarkFlameMaster.Backend, device: :gpu})
    layers_dfm = Enum.map(layers_emlx, &to_dfm_gpu/1)

    [we, be, ge] = hd(layers_emlx)
    emlx_fn = Nx.Defn.compile(&gcn_layer/5, [h_emlx, a_emlx, we, be, ge], compiler: EMLX)

    [wd, bd, gd] = hd(layers_dfm)

    dfm_fn =
      Nx.Defn.compile(&gcn_layer/5, [h_dfm, a_dfm, wd, bd, gd],
        compiler: DarkFlameMaster,
        device: :gpu,
        sync: false
      )

    run_emlx = fn ->
      out = Enum.reduce(layers_emlx, h_emlx, fn [w, b, g], h -> emlx_fn.(h, a_emlx, w, b, g) end)
      sync_emlx(out)
      out
    end

    run_dfm = fn ->
      out = Enum.reduce(layers_dfm, h_dfm, fn [w, b, g], h -> dfm_fn.(h, a_dfm, w, b, g) end)
      :ok = DarkFlameMaster.GPU.sync()
      out
    end

    ref = run_emlx.()
    actual = run_dfm.()
    {max_err, mean_err} = error_stats(actual, ref)

    emlx_ms = time_ms(run_emlx, 2, iters)
    dfm_ms = time_ms(run_dfm, 2, iters)

    gflops =
      n_layers * (2 * n_nodes * d_feat * d_feat + 2 * n_nodes * n_nodes * d_feat) / 1.0e9

    print_row(
      "4-Layer Deep GCN (2048x1024)",
      gflops,
      emlx_ms,
      dfm_ms,
      mean_err,
      max_err
    )

    key
  end

  defp bench_retrieval(key, n_q, dim, n_db, iters) do
    {q, key} = rand_normal(key, 0.0, 1.0, {n_q, dim})
    {db_raw, key} = rand_normal(key, 0.0, 1.0 / :math.sqrt(dim), {dim, n_db})
    gflops = 2 * n_q * dim * n_db / 1.0e9

    run_single(
      "16K Retrieval+Softmax (512x16384)",
      gflops,
      &retrieval_softmax/2,
      [q, db_raw],
      iters
    )

    key
  end

  defp bench_sdpa_long(key, heads, seq, hd, iters) do
    {q, key} = rand_normal(key, 0.0, 0.5, {heads, seq, hd})
    {kt, key} = rand_normal(key, 0.0, 0.5, {heads, hd, seq})
    {v, key} = rand_normal(key, 0.0, 0.5, {heads, seq, hd})
    gflops = 2 * heads * 2 * seq * seq * hd / 1.0e9

    run_single(
      "Causal SDPA (32h x 1024 x 128)",
      gflops,
      &sdpa_long/3,
      [q, kt, v],
      iters
    )

    key
  end

  defp bench_rope_custom(key, seq, heads, hd, iters) do
    half = div(hd, 2)
    {q, key} = rand_normal(key, 0.0, 0.5, {seq, heads, hd})
    {k, key} = rand_normal(key, 0.0, 0.5, {seq, heads, hd})
    {angles, key} = rand_normal(key, 0.0, 1.0, {seq, half})
    cos_t = Nx.cos(angles)
    sin_t = Nx.sin(angles)
    sync_emlx(cos_t)
    sync_emlx(sin_t)

    # 6 flops per complex pair x 2 tensors (Q & K)
    gflops = 2 * 6 * seq * heads * half / 1.0e9

    args_emlx = [q, k, cos_t, sin_t]
    args_dfm = to_dfm_gpu(args_emlx)

    emlx_fn = Nx.Defn.compile(&fused_rope_qk/4, args_emlx, compiler: EMLX)
    dfm_fn = Nx.Defn.compile(&fused_rope_qk/4, args_dfm, compiler: DarkFlameMaster, device: :gpu, sync: true)

    {ref_q, ref_k} = apply(emlx_fn, args_emlx)
    sync_emlx(ref_q)
    sync_emlx(ref_k)
    {act_q, act_k} = apply(dfm_fn, args_dfm)
    {mq, meq} = error_stats(act_q, ref_q)
    {mk, mek} = error_stats(act_k, ref_k)

    emlx_ms =
      time_ms(
        fn ->
          {a, b} = apply(emlx_fn, args_emlx)
          sync_emlx(a)
          sync_emlx(b)
        end,
        3,
        iters
      )

    dfm_ms = time_ms(fn -> apply(dfm_fn, args_dfm) end, 3, iters)

    print_row(
      "Custom Mojo Q/K RoPE (512x16x128)",
      gflops,
      emlx_ms,
      dfm_ms,
      max(meq, mek),
      max(mq, mk)
    )

    key
  end

  defp bench_llama_rope(key, seq, d, ff, heads, iters) do
    hd = div(d, heads)
    half = div(hd, 2)
    {x, key} = rand_normal(key, 0.0, 0.5, {seq, d})
    {[n1, wq, wk, wv, wo, n2, wg, wu, wd], key} = make_llama_weights(key, d, ff)
    {angles, key} = rand_normal(key, 0.0, 1.0, {seq, half})
    cos_t = Nx.cos(angles)
    sin_t = Nx.sin(angles)
    sync_emlx(cos_t)
    sync_emlx(sin_t)

    args_emlx = [x, n1, wq, wk, wv, wo, cos_t, sin_t, n2, wg, wu, wd]

    fun = fn a, b, c, dd, e, f, cs, sn, h, i, j, k ->
      llama_block_rope(a, b, c, dd, e, f, cs, sn, h, i, j, k, n_heads: heads)
    end

    gflops =
      (4 * 2 * seq * d * d +
         2 * heads * 2 * seq * seq * hd +
         3 * 2 * seq * d * ff) / 1.0e9

    run_single(
      "Llama-3+CustomRoPE (512x2048)",
      gflops,
      fun,
      args_emlx,
      iters
    )

    key
  end

  defp run_single(label, gflops, fun, args_bin, iters) do
    args_emlx = to_emlx_gpu(args_bin)
    args_dfm = to_dfm_gpu(args_bin)

    emlx_fn = Nx.Defn.compile(fun, args_emlx, compiler: EMLX)
    dfm_fn = Nx.Defn.compile(fun, args_dfm, compiler: DarkFlameMaster, device: :gpu, sync: true)

    ref = apply(emlx_fn, args_emlx)
    sync_emlx(ref)
    actual = apply(dfm_fn, args_dfm)
    {max_err, mean_err} = error_stats(actual, ref)

    emlx_ms = time_ms(fn -> apply(emlx_fn, args_emlx) |> sync_emlx() end, 2, iters)
    dfm_ms = time_ms(fn -> apply(dfm_fn, args_dfm) end, 2, iters)

    print_row(label, gflops, emlx_ms, dfm_ms, mean_err, max_err)
  end

  defp print_row(label, gflops, emlx_ms, dfm_ms, mean_err, max_err) do
    emlx_tf = gflops / emlx_ms
    dfm_tf = gflops / dfm_ms
    ratio = emlx_ms / dfm_ms

    IO.puts(
      String.pad_trailing(label, 36) <>
        String.pad_leading(fmt_f1(gflops), 9) <>
        String.pad_leading(fmt_ms(emlx_ms), 12) <>
        String.pad_leading(fmt_ms(dfm_ms), 12) <>
        String.pad_leading(fmt_f2(emlx_tf), 11) <>
        String.pad_leading(fmt_f2(dfm_tf), 11) <>
        String.pad_leading(fmt_x(ratio), 10) <>
        String.pad_leading(fmt_err(mean_err), 11) <>
        String.pad_leading(fmt_err(max_err), 10)
    )
  end

  defp fmt_f1(v), do: :io_lib.format("~.1f", [v * 1.0]) |> IO.iodata_to_binary()
  defp fmt_f2(v), do: :io_lib.format("~.2f", [v * 1.0]) |> IO.iodata_to_binary()
  defp fmt_ms(ms), do: :io_lib.format("~.2f ms", [ms * 1.0]) |> IO.iodata_to_binary()
  defp fmt_x(x), do: :io_lib.format("~.2fx", [x * 1.0]) |> IO.iodata_to_binary()
  defp fmt_err(e), do: :io_lib.format("~.2e", [e * 1.0]) |> IO.iodata_to_binary()
end

ProductionBench.run()
