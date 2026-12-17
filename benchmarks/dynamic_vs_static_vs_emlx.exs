Mix.install([
  {:nx, "~> 1.1"},
  {:emlx, "~> 0.6"},
  {:dark_flame_master, path: Path.expand("..", __DIR__)}
])

defmodule DynamicBench do
  import Nx.Defn
  import DarkFlameMaster.CustomKernel

  alias DarkFlameMaster.{Backend, GPU}

  ## Production Workloads (100% Standard Nx.defn + Optional Custom Mojo Escape Hatch)

  defnp rms_norm(x, gamma) do
    sq_mean = Nx.sum(x * x, axes: [-1], keep_axes: true) / Nx.axis_size(x, -1)
    x * Nx.rsqrt(sq_mean + 1.0e-5) * gamma
  end

  defnp gelu_tanh(x) do
    c = 0.7978845608028654
    0.5 * x * (1.0 + Nx.tanh(c * (x + 0.044715 * Nx.pow(x, 3.0))))
  end

  defnp softmax_last(x) do
    m = Nx.reduce_max(x, axes: [-1], keep_axes: true)
    e = Nx.exp(x - m)
    e / Nx.sum(e, axes: [-1], keep_axes: true)
  end

  defn llama_block(x, w, opts \\ []) do
    n_heads = opts[:n_heads]
    {seq, d_model} = Nx.shape(x)
    head_dim = div(d_model, n_heads)
    scale = Nx.rsqrt(Nx.as_type(head_dim, :f32))

    rows = Nx.iota({seq, seq}, axis: 0)
    cols = Nx.iota({seq, seq}, axis: 1)
    causal_mask = Nx.less_equal(cols, rows)

    h = rms_norm(x, w.norm1)

    q = Nx.dot(h, w.wq) |> Nx.reshape({seq, n_heads, head_dim}) |> Nx.transpose(axes: [1, 0, 2])
    k = Nx.dot(h, w.wk) |> Nx.reshape({seq, n_heads, head_dim}) |> Nx.transpose(axes: [1, 2, 0])
    v = Nx.dot(h, w.wv) |> Nx.reshape({seq, n_heads, head_dim}) |> Nx.transpose(axes: [1, 0, 2])

    scores = Nx.dot(q, [2], [0], k, [1], [0]) * scale
    probs = softmax_last(Nx.select(causal_mask, scores, -1.0e9))

    ctx =
      Nx.dot(probs, [2], [0], v, [1], [0])
      |> Nx.transpose(axes: [1, 0, 2])
      |> Nx.reshape({seq, d_model})

    x1 = Nx.dot(ctx, w.wo) + x
    h2 = rms_norm(x1, w.norm2)

    gate = Nx.dot(h2, w.w_gate)
    gate = gate * Nx.sigmoid(gate)
    up = Nx.dot(h2, w.w_up)
    Nx.dot(gate * up, w.w_down) + x1
  end

  defn llama_block_rope(x, w, cos_table, sin_table, opts \\ []) do
    n_heads = opts[:n_heads]
    {seq, d_model} = Nx.shape(x)
    head_dim = div(d_model, n_heads)
    half_d = div(head_dim, 2)
    total_vecs = seq * n_heads
    scale = Nx.rsqrt(Nx.as_type(head_dim, :f32))

    cos_s = Nx.slice(cos_table, [0, 0], [seq, half_d])
    sin_s = Nx.slice(sin_table, [0, 0], [seq, half_d])

    rows = Nx.iota({seq, seq}, axis: 0)
    cols = Nx.iota({seq, seq}, axis: 1)
    causal_mask = Nx.less_equal(cols, rows)

    h = rms_norm(x, w.norm1)
    q_raw = Nx.dot(h, w.wq) |> Nx.reshape({seq, n_heads, head_dim})
    k_raw = Nx.dot(h, w.wk) |> Nx.reshape({seq, n_heads, head_dim})

    {q_rot, k_rot} =
      mojo_kernel([q_raw, k_raw, cos_s, sin_s],
        name: "fused_rope_qk_dyn",
        output:
          {Nx.template({seq, n_heads, head_dim}, :f32),
           Nx.template({seq, n_heads, head_dim}, :f32)},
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
          c_b = Nx.reshape(c_in, {seq, 1, half_d})
          s_b = Nx.reshape(s_in, {seq, 1, half_d})
          q0 = Nx.slice(q_in, [0, 0, 0], [seq, n_heads, half_d])
          q1 = Nx.slice(q_in, [0, 0, half_d], [seq, n_heads, half_d])
          k0 = Nx.slice(k_in, [0, 0, 0], [seq, n_heads, half_d])
          k1 = Nx.slice(k_in, [0, 0, half_d], [seq, n_heads, half_d])
          qo = Nx.concatenate([q0 * c_b - q1 * s_b, q0 * s_b + q1 * c_b], axis: 2)
          ko = Nx.concatenate([k0 * c_b - k1 * s_b, k0 * s_b + k1 * c_b], axis: 2)
          {qo, ko}
        end
      )

    q = Nx.transpose(q_rot, axes: [1, 0, 2])
    k = Nx.transpose(k_rot, axes: [1, 2, 0])
    v = Nx.dot(h, w.wv) |> Nx.reshape({seq, n_heads, head_dim}) |> Nx.transpose(axes: [1, 0, 2])

    scores = Nx.dot(q, [2], [0], k, [1], [0]) * scale
    probs = softmax_last(Nx.select(causal_mask, scores, -1.0e9))

    ctx =
      Nx.dot(probs, [2], [0], v, [1], [0])
      |> Nx.transpose(axes: [1, 0, 2])
      |> Nx.reshape({seq, d_model})

    x1 = Nx.dot(ctx, w.wo) + x
    h2 = rms_norm(x1, w.norm2)

    gate = Nx.dot(h2, w.w_gate)
    gate = gate * Nx.sigmoid(gate)
    up = Nx.dot(h2, w.w_up)
    Nx.dot(gate * up, w.w_down) + x1
  end

  defn gcn_layer(h, a_hat, w, b, gamma) do
    hw = Nx.dot(h, w)
    agg = Nx.dot(a_hat, hw) + b
    out = gelu_tanh(agg) + h
    rms_norm(out, gamma)
  end

  ## Helpers

  defp rand_normal(key, mean, std, shape) do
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

  defp to_dfm_map(map), do: Map.new(map, fn {k, v} -> {k, Nx.backend_copy(v, {Backend, device: :gpu})} end)

  defp dealloc_map(map), do: Enum.each(map, fn {_k, v} -> Nx.backend_deallocate(v) end)

  defp make_llama_weights(key, d_model, d_ff) do
    s_d = 1.0 / :math.sqrt(d_model)
    s_f = 1.0 / :math.sqrt(d_ff)

    norm1 =
      Nx.broadcast(1.0, {d_model})
      |> Nx.as_type(:f32)
      |> Nx.backend_copy({EMLX.Backend, device: :gpu})

    norm2 =
      Nx.broadcast(1.0, {d_model})
      |> Nx.as_type(:f32)
      |> Nx.backend_copy({EMLX.Backend, device: :gpu})

    {wq, key} = rand_normal(key, 0.0, s_d, {d_model, d_model})
    {wk, key} = rand_normal(key, 0.0, s_d, {d_model, d_model})
    {wv, key} = rand_normal(key, 0.0, s_d, {d_model, d_model})
    {wo, key} = rand_normal(key, 0.0, s_d, {d_model, d_model})
    {w_gate, key} = rand_normal(key, 0.0, s_d, {d_model, d_ff})
    {w_up, key} = rand_normal(key, 0.0, s_d, {d_model, d_ff})
    {w_down, key} = rand_normal(key, 0.0, s_f, {d_ff, d_model})

    weights = %{
      norm1: norm1,
      wq: wq,
      wk: wk,
      wv: wv,
      wo: wo,
      norm2: norm2,
      w_gate: w_gate,
      w_up: w_up,
      w_down: w_down
    }

    {weights, key}
  end

  defp time_ms(fun, warmup, iters) do
    for _ <- 1..warmup do
      res = fun.()
      maybe_dealloc(res)
    end

    t0 = System.monotonic_time(:microsecond)

    for _ <- 1..iters do
      res = fun.()
      maybe_dealloc(res)
    end

    t1 = System.monotonic_time(:microsecond)
    (t1 - t0) / 1000.0 / iters
  end

  defp maybe_dealloc(%Nx.Tensor{data: %Backend{}} = t), do: Nx.backend_deallocate(t)
  defp maybe_dealloc(_), do: :ok

  defp error_stats(a, b) do
    a_e = Nx.backend_copy(a, {EMLX.Backend, device: :gpu})
    b_e = Nx.backend_copy(b, {EMLX.Backend, device: :gpu})
    diff = Nx.abs(Nx.subtract(a_e, b_e))
    {diff |> Nx.reduce_max() |> Nx.to_number(), diff |> Nx.mean() |> Nx.to_number()}
  end

  defp fmt_ms(ms), do: :io_lib.format("~.3f ms", [ms]) |> IO.iodata_to_binary()
  defp fmt_x(x), do: :io_lib.format("~.2fx", [x]) |> IO.iodata_to_binary()
  defp fmt_sci(v), do: :io_lib.format("~.2e", [v * 1.0]) |> IO.iodata_to_binary()

  def run do
    {:ok, mojo_ver} = DarkFlameMaster.mojo_version()

    IO.puts(
      "Mojo: #{mojo_ver} | CPUs: #{:erlang.system_info(:logical_processors_available)} | EMLX: #{Application.spec(:emlx, :vsn)}"
    )

    IO.puts(String.duplicate("=", 126))

    key = Nx.Random.key(2026)

    key = bench_llama_steady_state(key)
    key = bench_variable_length_stream(key)
    key = bench_llama_rope(key)
    _key = bench_gcn_dynamic(key)
  end

  ## 1. Llama-3-3B Scale Steady-State: EMLX vs DFM Static vs DFM Dyn compile/3 vs DFM Dyn jit/2

  defp bench_llama_steady_state(key) do
    d_model = 2048
    d_ff = 5632
    n_heads = 16
    {w_emlx, key} = make_llama_weights(key, d_model, d_ff)
    w_dfm = to_dfm_map(w_emlx)

    IO.puts(
      "\n[1] Llama-3-3B Block (D=2048, FFN=5632, 16h x 128) -- Steady-State Latency (1 dynamic compile for ALL seq)"
    )

    x_tmpl = DarkFlameMaster.dyn({:seq, d_model}, :f32)

    t0 = System.monotonic_time(:millisecond)

    dfm_dyn_compiled =
      DarkFlameMaster.compile(&llama_block/3, [x_tmpl, w_dfm, [n_heads: n_heads]], device: :gpu)

    t_dyn_compile = System.monotonic_time(:millisecond) - t0

    dfm_dyn_jit =
      DarkFlameMaster.jit(&llama_block/3, device: :gpu, dynamic: [{0, 0, :seq}])

    emlx_jit = Nx.Defn.jit(&llama_block/3, compiler: EMLX)

    IO.puts(
      "    Dynamic compile/3 one-time build: #{t_dyn_compile} ms (0 recompilations across all shapes below)"
    )

    IO.puts(String.duplicate("-", 126))

    IO.puts(
      String.pad_trailing("Seq Len", 10) <>
        String.pad_leading("EMLX GPU", 13) <>
        String.pad_leading("DFM Static", 13) <>
        String.pad_leading("DFM Dyn", 13) <>
        String.pad_leading("DFM JIT", 13) <>
        String.pad_leading("Dyn/EMLX", 11) <>
        String.pad_leading("JIT/EMLX", 11) <>
        String.pad_leading("Dyn/Static", 12) <>
        String.pad_leading("mean_err", 12) <>
        String.pad_leading("max_err", 12)
    )

    IO.puts(String.duplicate("-", 126))

    {key, _} =
      Enum.reduce([1, 17, 64, 129, 512], {key, 0}, fn seq, {k_acc, _} ->
        {x_emlx, k_acc} = rand_normal(k_acc, 0.0, 0.25, {seq, d_model})
        x_dfm = Nx.backend_copy(x_emlx, {Backend, device: :gpu})

        dfm_static =
          Nx.Defn.compile(
            &llama_block/3,
            [Nx.template({seq, d_model}, :f32), w_dfm, [n_heads: n_heads]],
            compiler: DarkFlameMaster,
            device: :gpu
          )

        # Verify parity
        ref_out = emlx_jit.(x_emlx, w_emlx, n_heads: n_heads)
        sync_emlx(ref_out)
        dyn_out = dfm_dyn_compiled.(x_dfm, w_dfm, n_heads: n_heads)
        jit_out = dfm_dyn_jit.(x_dfm, w_dfm, n_heads: n_heads)
        {max_e, mean_e} = error_stats(dyn_out, ref_out)
        Nx.backend_deallocate(dyn_out)
        Nx.backend_deallocate(jit_out)

        iters = if seq <= 129, do: 25, else: 15

        emlx_ms =
          time_ms(
            fn ->
              out = emlx_jit.(x_emlx, w_emlx, n_heads: n_heads)
              sync_emlx(out)
              out
            end,
            5,
            iters
          )

        static_ms = time_ms(fn -> dfm_static.(x_dfm, w_dfm) end, 5, iters)
        dyn_ms = time_ms(fn -> dfm_dyn_compiled.(x_dfm, w_dfm, n_heads: n_heads) end, 5, iters)
        jit_ms = time_ms(fn -> dfm_dyn_jit.(x_dfm, w_dfm, n_heads: n_heads) end, 5, iters)

        IO.puts(
          String.pad_trailing("S=#{seq}", 10) <>
            String.pad_leading(fmt_ms(emlx_ms), 13) <>
            String.pad_leading(fmt_ms(static_ms), 13) <>
            String.pad_leading(fmt_ms(dyn_ms), 13) <>
            String.pad_leading(fmt_ms(jit_ms), 13) <>
            String.pad_leading(fmt_x(emlx_ms / dyn_ms), 11) <>
            String.pad_leading(fmt_x(emlx_ms / jit_ms), 11) <>
            String.pad_leading(fmt_x(static_ms / dyn_ms), 12) <>
            String.pad_leading(fmt_sci(mean_e), 12) <>
            String.pad_leading(fmt_sci(max_e), 12)
        )

        Nx.backend_deallocate(x_dfm)
        {k_acc, 0}
      end)

    dealloc_map(w_dfm)
    GPU.free_pooled_memory()
    key
  end

  ## 2. Variable-Length Serving Stream (30 distinct unseen seq lengths)

  defp bench_variable_length_stream(key) do
    d_model = 2048
    d_ff = 5632
    n_heads = 16
    {w_emlx, key} = make_llama_weights(key, d_model, d_ff)
    w_dfm = to_dfm_map(w_emlx)

    stream_seqs = [
      1,
      17,
      23,
      31,
      45,
      64,
      77,
      96,
      113,
      129,
      144,
      160,
      179,
      192,
      211,
      224,
      241,
      256,
      273,
      288,
      305,
      320,
      351,
      384,
      417,
      448,
      479,
      512,
      9,
      53
    ]

    {inputs_rev, key} =
      Enum.reduce(stream_seqs, {[], key}, fn seq, {acc, k_acc} ->
        {x_e, k_acc} = rand_normal(k_acc, 0.0, 0.25, {seq, d_model})
        x_d = Nx.backend_copy(x_e, {Backend, device: :gpu})
        {[{seq, x_e, x_d} | acc], k_acc}
      end)

    inputs = Enum.reverse(inputs_rev)

    x_tmpl = DarkFlameMaster.dyn({:seq, d_model}, :f32)

    dfm_dyn =
      DarkFlameMaster.compile(&llama_block/3, [x_tmpl, w_dfm, [n_heads: n_heads]], device: :gpu)

    dfm_jit = DarkFlameMaster.jit(&llama_block/3, device: :gpu, dynamic: [{0, 0, :seq}])
    # Warm up single dynamic specialization for jit/2 once (same as startup warmup)
    {_s0, _xe0, xd0} = hd(inputs)
    Nx.backend_deallocate(dfm_jit.(xd0, w_dfm, n_heads: n_heads))
    Nx.backend_deallocate(dfm_dyn.(xd0, w_dfm, n_heads: n_heads))

    # Fresh EMLX jit (every unseen seq triggers Nx.Defn re-tracing + MLX graph capture!)
    emlx_fresh = Nx.Defn.jit(&llama_block/3, compiler: EMLX)

    IO.puts(
      "\n[2] Variable-Length Serving Stream (30 distinct unseen seq lengths in [1..512], Llama-3-3B Block)"
    )

    IO.puts(String.duplicate("-", 126))

    t0 = System.monotonic_time(:microsecond)

    for {_seq, x_e, _x_d} <- inputs do
      out = emlx_fresh.(x_e, w_emlx, n_heads: n_heads)
      sync_emlx(out)
    end

    emlx_cold_stream_ms = (System.monotonic_time(:microsecond) - t0) / 1000.0

    # Second pass on EMLX (all 30 shapes now cached in Nx.Defn ETS)
    t0 = System.monotonic_time(:microsecond)

    for {_seq, x_e, _x_d} <- inputs do
      out = emlx_fresh.(x_e, w_emlx, n_heads: n_heads)
      sync_emlx(out)
    end

    emlx_warm_stream_ms = (System.monotonic_time(:microsecond) - t0) / 1000.0

    # DFM Dyn compile/3 across all 30 unseen shapes (0 re-tracing, 0 recompilation!)
    t0 = System.monotonic_time(:microsecond)

    for {_seq, _x_e, x_d} <- inputs do
      out = dfm_dyn.(x_d, w_dfm, n_heads: n_heads)
      Nx.backend_deallocate(out)
    end

    dfm_dyn_stream_ms = (System.monotonic_time(:microsecond) - t0) / 1000.0

    # DFM Dyn jit/2 across all 30 unseen shapes (0 re-tracing, 0 recompilation!)
    t0 = System.monotonic_time(:microsecond)

    for {_seq, _x_e, x_d} <- inputs do
      out = dfm_jit.(x_d, w_dfm, n_heads: n_heads)
      Nx.backend_deallocate(out)
    end

    dfm_jit_stream_ms = (System.monotonic_time(:microsecond) - t0) / 1000.0

    IO.puts(
      "    EMLX (30 unseen shapes, cold Nx trace) : #{fmt_ms(emlx_cold_stream_ms)} total (#{fmt_ms(emlx_cold_stream_ms / 30)}/req)"
    )

    IO.puts(
      "    EMLX (30 shapes, warm Nx cache)        : #{fmt_ms(emlx_warm_stream_ms)} total (#{fmt_ms(emlx_warm_stream_ms / 30)}/req)"
    )

    IO.puts(
      "    DFM Dyn compile/3 (0 retraces)         : #{fmt_ms(dfm_dyn_stream_ms)} total (#{fmt_ms(dfm_dyn_stream_ms / 30)}/req)  | #{fmt_x(emlx_cold_stream_ms / dfm_dyn_stream_ms)} vs cold EMLX, #{fmt_x(emlx_warm_stream_ms / dfm_dyn_stream_ms)} vs warm EMLX"
    )

    IO.puts(
      "    DFM Dyn jit/2     (0 retraces)         : #{fmt_ms(dfm_jit_stream_ms)} total (#{fmt_ms(dfm_jit_stream_ms / 30)}/req)  | #{fmt_x(emlx_cold_stream_ms / dfm_jit_stream_ms)} vs cold EMLX, #{fmt_x(emlx_warm_stream_ms / dfm_jit_stream_ms)} vs warm EMLX"
    )

    Enum.each(inputs, fn {_, _, x_d} -> Nx.backend_deallocate(x_d) end)
    dealloc_map(w_dfm)
    GPU.free_pooled_memory()
    key
  end

  ## 3. Llama-3-3B + Dynamic Custom Mojo fused_rope_qk (:dynamic_args + FlashAttention) vs EMLX

  defp bench_llama_rope(key) do
    d_model = 2048
    d_ff = 5632
    n_heads = 16
    half_d = div(div(d_model, n_heads), 2)
    max_seq = 1024

    {w_emlx, key} = make_llama_weights(key, d_model, d_ff)
    w_dfm = to_dfm_map(w_emlx)

    {cos_e, key} = rand_normal(key, 0.0, 0.7, {max_seq, half_d})
    {sin_e, key} = rand_normal(key, 0.0, 0.7, {max_seq, half_d})
    cos_d = Nx.backend_copy(cos_e, {Backend, device: :gpu})
    sin_d = Nx.backend_copy(sin_e, {Backend, device: :gpu})

    x_tmpl = DarkFlameMaster.dyn({:seq, d_model}, :f32)

    dfm_rope_dyn =
      DarkFlameMaster.compile(
        &llama_block_rope/5,
        [x_tmpl, w_dfm, cos_d, sin_d, [n_heads: n_heads]],
        device: :gpu
      )

    emlx_rope = Nx.Defn.jit(&llama_block_rope/5, compiler: EMLX)

    IO.puts(
      "\n[3] Llama-3-3B + Custom Mojo fused_rope_qk (:dynamic_args) + FlashAttention vs EMLX Fallback"
    )

    IO.puts(String.duplicate("-", 126))

    IO.puts(
      String.pad_trailing("Seq Len", 10) <>
        String.pad_leading("EMLX GPU", 14) <>
        String.pad_leading("DFM Dyn+RoPE", 15) <>
        String.pad_leading("Speedup", 11) <>
        String.pad_leading("mean_err", 12) <>
        String.pad_leading("max_err", 12)
    )

    IO.puts(String.duplicate("-", 126))

    {key, _} =
      Enum.reduce([1, 17, 129, 512], {key, 0}, fn seq, {k_acc, _} ->
        {x_e, k_acc} = rand_normal(k_acc, 0.0, 0.25, {seq, d_model})
        x_d = Nx.backend_copy(x_e, {Backend, device: :gpu})

        ref = emlx_rope.(x_e, w_emlx, cos_e, sin_e, n_heads: n_heads)
        sync_emlx(ref)
        got = dfm_rope_dyn.(x_d, w_dfm, cos_d, sin_d, n_heads: n_heads)
        {max_e, mean_e} = error_stats(got, ref)
        Nx.backend_deallocate(got)

        iters = if seq <= 129, do: 25, else: 15

        emlx_ms =
          time_ms(
            fn ->
              out = emlx_rope.(x_e, w_emlx, cos_e, sin_e, n_heads: n_heads)
              sync_emlx(out)
              out
            end,
            5,
            iters
          )

        dfm_ms =
          time_ms(
            fn -> dfm_rope_dyn.(x_d, w_dfm, cos_d, sin_d, n_heads: n_heads) end,
            5,
            iters
          )

        IO.puts(
          String.pad_trailing("S=#{seq}", 10) <>
            String.pad_leading(fmt_ms(emlx_ms), 14) <>
            String.pad_leading(fmt_ms(dfm_ms), 15) <>
            String.pad_leading(fmt_x(emlx_ms / dfm_ms), 11) <>
            String.pad_leading(fmt_sci(mean_e), 12) <>
            String.pad_leading(fmt_sci(max_e), 12)
        )

        Nx.backend_deallocate(x_d)
        {k_acc, 0}
      end)

    Nx.backend_deallocate(cos_d)
    Nx.backend_deallocate(sin_d)
    dealloc_map(w_dfm)
    GPU.free_pooled_memory()
    key
  end

  ## 4. Production Dense GCN Layer (Dynamic M and K MatMul + Epilogue, D=1024)

  defp bench_gcn_dynamic(key) do
    d = 1024
    s_d = 1.0 / :math.sqrt(d)
    {w_e, key} = rand_normal(key, 0.0, s_d, {d, d})
    {b_e, key} = rand_normal(key, 0.0, 0.1, {d})

    g_e =
      Nx.broadcast(1.0, {d})
      |> Nx.as_type(:f32)
      |> Nx.backend_copy({EMLX.Backend, device: :gpu})

    w_d = Nx.backend_copy(w_e, {Backend, device: :gpu})
    b_d = Nx.backend_copy(b_e, {Backend, device: :gpu})
    g_d = Nx.backend_copy(g_e, {Backend, device: :gpu})

    h_tmpl = DarkFlameMaster.dyn({:n, d}, :f32)
    a_tmpl = DarkFlameMaster.dyn({:n, :n}, :f32)

    dfm_gcn =
      DarkFlameMaster.compile(&gcn_layer/5, [h_tmpl, a_tmpl, w_d, b_d, g_d], device: :gpu)

    dfm_gcn_jit =
      DarkFlameMaster.jit(&gcn_layer/5,
        device: :gpu,
        dynamic: [{0, 0, :n}, {1, 0, :n}, {1, 1, :n}]
      )

    emlx_gcn = Nx.Defn.jit(&gcn_layer/5, compiler: EMLX)

    IO.puts("\n[4] Dense GCN Layer (D=1024, Dynamic M & K MatMul + Epilogue + RMSNorm)")
    IO.puts(String.duplicate("-", 126))

    IO.puts(
      String.pad_trailing("Nodes N", 10) <>
        String.pad_leading("EMLX GPU", 13) <>
        String.pad_leading("DFM Dyn", 13) <>
        String.pad_leading("DFM JIT", 13) <>
        String.pad_leading("Dyn/EMLX", 11) <>
        String.pad_leading("mean_err", 12) <>
        String.pad_leading("max_err", 12)
    )

    IO.puts(String.duplicate("-", 126))

    {key, _} =
      Enum.reduce([64, 257, 512, 1024, 2048], {key, 0}, fn n, {k_acc, _} ->
        {h_e, k_acc} = rand_normal(k_acc, 0.0, 0.25, {n, d})
        {a_e, k_acc} = rand_normal(k_acc, 0.0, 1.0 / :math.sqrt(n), {n, n})
        h_d = Nx.backend_copy(h_e, {Backend, device: :gpu})
        a_d = Nx.backend_copy(a_e, {Backend, device: :gpu})

        ref = emlx_gcn.(h_e, a_e, w_e, b_e, g_e)
        sync_emlx(ref)
        got = dfm_gcn.(h_d, a_d, w_d, b_d, g_d)
        got_j = dfm_gcn_jit.(h_d, a_d, w_d, b_d, g_d)
        {max_e, mean_e} = error_stats(got, ref)
        Nx.backend_deallocate(got)
        Nx.backend_deallocate(got_j)

        iters = if n <= 1024, do: 25, else: 15

        emlx_ms =
          time_ms(
            fn ->
              out = emlx_gcn.(h_e, a_e, w_e, b_e, g_e)
              sync_emlx(out)
              out
            end,
            5,
            iters
          )

        dyn_ms = time_ms(fn -> dfm_gcn.(h_d, a_d, w_d, b_d, g_d) end, 5, iters)
        jit_ms = time_ms(fn -> dfm_gcn_jit.(h_d, a_d, w_d, b_d, g_d) end, 5, iters)

        IO.puts(
          String.pad_trailing("N=#{n}", 10) <>
            String.pad_leading(fmt_ms(emlx_ms), 13) <>
            String.pad_leading(fmt_ms(dyn_ms), 13) <>
            String.pad_leading(fmt_ms(jit_ms), 13) <>
            String.pad_leading(fmt_x(emlx_ms / dyn_ms), 11) <>
            String.pad_leading(fmt_sci(mean_e), 12) <>
            String.pad_leading(fmt_sci(max_e), 12)
        )

        Nx.backend_deallocate(h_d)
        Nx.backend_deallocate(a_d)
        {k_acc, 0}
      end)

    Nx.backend_deallocate(w_d)
    Nx.backend_deallocate(b_d)
    Nx.backend_deallocate(g_d)
    GPU.free_pooled_memory()
    key
  end
end

DynamicBench.run()
