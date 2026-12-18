Code.require_file("safetensors.ex", __DIR__)
Code.require_file("qwen3.ex", __DIR__)

defmodule Benchmarks.LLM.Qwen3Bench do
  @moduledoc false

  alias Benchmarks.LLM.{Qwen3, Safetensors}
  alias DarkFlameMaster.{GPU, Quantization}

  import Nx.Defn

  def main(argv) do
    argv =
      case argv do
        ["--" | rest] -> rest
        other -> other
      end

    {opts, _, invalid} =
      OptionParser.parse(argv,
        strict: [
          model: :string,
          model_dir: :string,
          prompt_len: :integer,
          prompt_lens: :string,
          gen_tokens: :integer,
          max_seq: :integer,
          block_layers: :integer,
          runs: :integer,
          parity: :boolean,
          profile: :boolean,
          sync_mode: :string,
          show_all_tokens: :boolean
        ]
      )

    if invalid != [] do
      raise ArgumentError, "unknown options: #{inspect(invalid)}"
    end

    size = Keyword.get(opts, :model, "8b")
    gen_tokens = Keyword.get(opts, :gen_tokens, 128)
    max_seq = Keyword.get(opts, :max_seq, 2048)
    block_layers = Keyword.get(opts, :block_layers, 1)
    runs = Keyword.get(opts, :runs, 3)
    parity? = Keyword.get(opts, :parity, false)
    profile? = Keyword.get(opts, :profile, false)
    sync_mode = Keyword.get(opts, :sync_mode, "both")
    show_all? = Keyword.get(opts, :show_all_tokens, false)

    if gen_tokens < 1, do: raise(ArgumentError, "--gen-tokens must be >= 1, got #{gen_tokens}")
    if runs < 1, do: raise(ArgumentError, "--runs must be >= 1, got #{runs}")
    if max_seq < 2, do: raise(ArgumentError, "--max-seq must be >= 2, got #{max_seq}")

    if sync_mode not in ["streaming", "pipelined", "both"] do
      raise ArgumentError,
            "--sync-mode must be streaming, pipelined, or both, got #{inspect(sync_mode)}"
    end

    prompt_lens =
      cond do
        parity? ->
          [:parity]

        is_binary(opts[:prompt_lens]) ->
          parsed =
            opts[:prompt_lens]
            |> String.split(",", trim: true)
            |> Enum.map(&String.to_integer/1)

          if parsed == [], do: raise(ArgumentError, "--prompt-lens must be non-empty")
          parsed

        is_integer(opts[:prompt_len]) ->
          [opts[:prompt_len]]

        true ->
          [128, 512]
      end

    for plen <- prompt_lens do
      p_len = if plen == :parity, do: length(Safetensors.prompt_token_ids(:parity)), else: plen

      if p_len < 1 or p_len > max_seq do
        raise ArgumentError, "prompt length #{p_len} must be in 1..#{max_seq}"
      end
    end

    dec_plen =
      case hd(prompt_lens) do
        :parity -> length(Safetensors.prompt_token_ids(:parity))
        n -> n
      end

    if not profile? and dec_plen + (gen_tokens - 1) > max_seq do
      raise ArgumentError,
            "prompt_len (#{dec_plen}) + decode_steps (#{gen_tokens - 1}) exceeds --max-seq (#{max_seq})"
    end

    repo_id = Safetensors.repo_id_for(size)
    model_dir = Safetensors.resolve_hf_model_dir!(repo_id, model_dir: opts[:model_dir])
    cfg = Safetensors.read_config!(model_dir)
    decoder = Safetensors.load_decoder!(model_dir)

    IO.puts("======================================================================")
    IO.puts("DarkFlameMaster Qwen3-#{String.upcase(size)} (4-bit affine, g=#{cfg.group_size})")
    IO.puts("======================================================================")
    IO.puts("Model dir     : #{Path.basename(model_dir)} (#{repo_id})")

    IO.puts(
      "Config        : #{cfg.num_hidden_layers}L, hidden=#{cfg.hidden_size}, inter=#{cfg.intermediate_size}, " <>
        "H_q=#{cfg.num_attention_heads}, H_kv=#{cfg.num_key_value_heads}, D=#{cfg.head_dim}, q_dim=#{cfg.q_dim}"
    )

    IO.puts(
      "Block layers  : #{block_layers} | max_seq=#{max_seq} | gen_tokens=#{gen_tokens} | runs=#{runs}"
    )

    # 1. Programmatic fusion & donation audit before loading weights
    audit = Qwen3.audit_fusions_and_donations!(cfg, max_seq, block_layers: block_layers)

    IO.puts(
      "Fusion audit  : PASS (prefill=#{audit.prefill.total_ops} ops, decode=#{audit.decode.total_ops} ops, " <>
        "qmm_res=#{audit.decode.qmm_with_res}, fa=#{inspect(audit.decode.fa_layouts)}, all_donated=true)"
    )

    # 2. Load checkpoint directly onto GPU
    :ok = GPU.reset_peak_memory()
    model = Safetensors.load_qwen3!(model_dir)

    IO.puts(
      "Load time     : #{fmt1(model.load_ms)} ms | " <>
        "weights=#{fmt2(model.weight_bytes / 1.0e9)} GB (decode_read=#{fmt2(model.decode_weight_bytes / 1.0e9)} GB)"
    )

    # 3. Compile Qwen3 engine (cold/cached compile time)
    engine = Qwen3.compile_engine(model, max_seq, block_layers: block_layers)
    IO.puts("Compile time  : #{fmt1(engine.compile_ms)} ms")

    # 4. Runtime zero-allocation verification on one decode call
    verify_zero_alloc_decode!(engine)

    # 5. Warmup every prompt length + short decode to populate Metal PSO caches
    for plen <- prompt_lens do
      warm_prompt = Safetensors.prompt_token_ids(plen)
      _ = Qwen3.generate(engine, warm_prompt, 1, sync_each_token: true)
    end

    warm_dec_prompt = Safetensors.prompt_token_ids(hd(prompt_lens))
    warm_gen = min(4, max(1, max_seq - length(warm_dec_prompt) + 1))
    _ = Qwen3.generate(engine, warm_dec_prompt, warm_gen, sync_each_token: true)
    :ok = GPU.sync()
    :erlang.garbage_collect(self())
    :ok = GPU.free_pooled_memory()
    :ok = GPU.reset_peak_memory()

    cond do
      parity? ->
        run_parity(engine, decoder, gen_tokens)

      profile? ->
        run_profile(engine, max_seq)

      true ->
        run_benchmarks(engine, decoder, prompt_lens, gen_tokens, runs, sync_mode, show_all?)
    end

    {:ok, mem} = GPU.memory_info()

    IO.puts(
      "GPU memory    : live=#{fmt2(mem.live_bytes / 1.0e9)} GB, " <>
        "peak=#{fmt2(mem.peak_bytes / 1.0e9)} GB, " <>
        "pooled=#{fmt2(mem.pooled_bytes / 1.0e9)} GB, " <>
        "device=#{mem.device_name} (#{mem.device_api})"
    )
  end

  defp verify_zero_alloc_decode!(engine) do
    backend = {DarkFlameMaster.Backend, device: :gpu}
    cfg = engine.model.config
    kv = Qwen3.init_kv_caches(cfg, engine.max_seq, backend: backend)
    {ep, es, eb} = engine.model.embed
    tok = Nx.tensor(100, type: :s64) |> Nx.backend_transfer(backend)
    pos_val = min(16, engine.max_seq - 1)
    pos = Nx.tensor(pos_val, type: :s64) |> Nx.backend_transfer(backend)

    {h0, cos, sin, mask} =
      engine.embed_decode_prep_fn.(tok, pos, ep, es, eb, engine.cos_table, engine.sin_table)

    # Warm the compiled decode closure once so any one-time scratch buffer is allocated
    {h1, kv1} = call_one_decode_group(engine, h0, kv, pos, cos, sin, mask)
    :ok = GPU.sync()

    {:ok, m0} = GPU.memory_info()
    {_h2, _kv2} = call_one_decode_group(engine, h1, kv1, pos, cos, sin, mask)
    :ok = GPU.sync()
    {:ok, m1} = GPU.memory_info()

    alloc_delta = m1.alloc_seq - m0.alloc_seq

    if alloc_delta != 0 do
      raise "runtime donation check failed: expected 0 GPU allocs per decode block, got #{alloc_delta}"
    end

    IO.puts(
      "Runtime alloc : PASS (0 GPU buffer allocations per #{engine.block_layers}-layer decode call)"
    )
  end

  defp call_one_decode_group(
         %{block_layers: 1} = engine,
         h,
         [{kc, vc} | rest],
         pos,
         cos,
         sin,
         mask
       ) do
    w = hd(engine.model.layers)

    {h_out, kc_out, vc_out} =
      engine.decode_fn.(
        Nx.donatable(h),
        Nx.donatable(kc),
        Nx.donatable(vc),
        pos,
        cos,
        sin,
        mask,
        w
      )

    {h_out, [{kc_out, vc_out} | rest]}
  end

  defp call_one_decode_group(
         %{block_layers: 4} = engine,
         h,
         [{k0, v0}, {k1, v1}, {k2, v2}, {k3, v3} | rest],
         pos,
         cos,
         sin,
         mask
       ) do
    {w0, w1, w2, w3} = hd(engine.layer_groups)

    {h_out, k0n, v0n, k1n, v1n, k2n, v2n, k3n, v3n} =
      engine.decode_fn.(
        Nx.donatable(h),
        Nx.donatable(k0),
        Nx.donatable(v0),
        Nx.donatable(k1),
        Nx.donatable(v1),
        Nx.donatable(k2),
        Nx.donatable(v2),
        Nx.donatable(k3),
        Nx.donatable(v3),
        pos,
        cos,
        sin,
        mask,
        w0,
        w1,
        w2,
        w3
      )

    {h_out, [{k0n, v0n}, {k1n, v1n}, {k2n, v2n}, {k3n, v3n} | rest]}
  end

  defp run_parity(engine, decoder, gen_tokens) do
    prompt_ids = Safetensors.prompt_token_ids(:parity)
    res = Qwen3.generate(engine, prompt_ids, gen_tokens, sync_each_token: true)

    IO.puts("\n--- Parity Run (prompt_len=#{res.prompt_len}, gen_tokens=#{res.gen_tokens}) ---")
    IO.puts("Prefill       : #{fmt2(res.prefill_ms)} ms (#{fmt1(res.prefill_tok_s)} tok/s)")

    if res.decode_steps > 0 do
      IO.puts("Decode        : #{fmt2(res.decode_ms)} ms (#{fmt2(res.decode_tok_s)} tok/s)")
    end

    IO.puts("Token IDs     : #{inspect(res.token_ids, limit: :infinity)}")
    IO.puts("Decoded text  :\n#{Safetensors.decode_tokens(decoder, res.token_ids)}")
  end

  defp run_benchmarks(engine, decoder, prompt_lens, gen_tokens, runs, sync_mode, show_all?) do
    # Prefill measurements across all requested prompt lengths
    for plen <- prompt_lens do
      prompt_ids = Safetensors.prompt_token_ids(plen)
      actual_len = length(prompt_ids)

      if actual_len != plen do
        raise "prompt_token_ids length mismatch: expected #{plen}, got #{actual_len}"
      end

      pre_runs =
        for _ <- 1..runs do
          :erlang.garbage_collect(self())
          :ok = GPU.free_pooled_memory()
          res = Qwen3.generate(engine, prompt_ids, 1, sync_each_token: true)
          {res.prefill_ms, res.prefill_tok_s, hd(res.token_ids)}
        end

      med_ms = pre_runs |> Enum.map(&elem(&1, 0)) |> median()
      mean_ms = pre_runs |> Enum.map(&elem(&1, 0)) |> mean()
      med_tps = actual_len / (med_ms / 1000.0)
      first_tok = elem(hd(pre_runs), 2)

      IO.puts(
        "Prefill pp#{actual_len} : median=#{fmt2(med_ms)} ms (mean=#{fmt2(mean_ms)} ms) | " <>
          "#{fmt1(med_tps)} tok/s | first_tok=#{first_tok}"
      )
    end

    # Decode measurements (using first prompt length, default 128)
    if gen_tokens > 1 do
      dec_plen = hd(prompt_lens)
      dec_prompt = Safetensors.prompt_token_ids(dec_plen)

      modes =
        case sync_mode do
          "streaming" -> [:streaming]
          "pipelined" -> [:pipelined]
          "both" -> [:streaming, :pipelined]
        end

      mode_tokens =
        for mode <- modes do
          label = if mode == :streaming, do: "streaming/0-step", else: "pipelined/1-step"

          results =
            for _ <- 1..runs do
              :erlang.garbage_collect(self())
              :ok = GPU.free_pooled_memory()
              Qwen3.generate(engine, dec_prompt, gen_tokens, sync_mode: mode)
            end

          dec_ms_list = Enum.map(results, & &1.decode_ms)
          med_ms = median(dec_ms_list)
          mean_ms = mean(dec_ms_list)
          steps = hd(results).decode_steps
          med_tps = steps / (med_ms / 1000.0)
          mean_tps = steps / (mean_ms / 1000.0)
          ms_per_tok = med_ms / steps
          bw_active = engine.model.decode_weight_bytes * med_tps / 1.0e9
          bw_total = engine.model.weight_bytes * med_tps / 1.0e9

          IO.puts(
            "Decode tg#{gen_tokens} (#{label}) : median=#{fmt2(med_tps)} tok/s (mean=#{fmt2(mean_tps)} tok/s, " <>
              "#{fmt2(ms_per_tok)} ms/tok) | eff_bw=#{fmt1(bw_active)} GB/s (total_ckpt=#{fmt1(bw_total)} GB/s)"
          )

          toks = hd(results).token_ids

          if mode == :streaming or sync_mode == "pipelined" do
            preview = if show_all?, do: toks, else: Enum.take(toks, 32)
            IO.puts("Tokens[0..#{length(preview) - 1}] : #{inspect(preview, limit: :infinity)}")
            IO.puts("Decoded text  :\n#{Safetensors.decode_tokens(decoder, Enum.take(toks, 64))}")
          end

          {mode, toks}
        end

      case mode_tokens do
        [{:streaming, s_ids}, {:pipelined, p_ids}] when s_ids != p_ids ->
          raise "decode parity mismatch between streaming/0-step and pipelined/1-step runs"

        _ ->
          :ok
      end
    end
  end

  ## Per-Kernel Profiling Harness (Decode Bottleneck Breakdown)

  defn prof_rms_norm(x, w, opts \\ []) do
    eps = opts[:eps]
    sq_mean = Nx.sum(x * x, axes: [-1], keep_axes: true) / Nx.axis_size(x, -1)
    x * Nx.rsqrt(sq_mean + eps) * w
  end

  defn prof_qmm(x, qw) do
    Quantization.matmul(x, qw)
  end

  defn prof_qmm_res(x, qw, res) do
    Quantization.matmul(x, qw) + res
  end

  defn prof_rope(x, cos, sin) do
    half = div(Nx.axis_size(x, -1), 2)
    x1 = Nx.slice_along_axis(x, 0, half, axis: -1)
    x2 = Nx.slice_along_axis(x, half, half, axis: -1)
    o1 = x1 * cos - x2 * sin
    o2 = x2 * cos + x1 * sin
    Nx.concatenate([o1, o2], axis: -1)
  end

  defn prof_put_slice(cache, item, pos) do
    Nx.put_slice(cache, [0, pos, 0, 0], item)
  end

  defn prof_flash_decode(q, k_cache, v_cache, valid_mask, opts \\ []) do
    n_heads = opts[:num_attention_heads]
    n_kv_heads = opts[:num_key_value_heads]
    head_dim = opts[:head_dim]
    scale = opts[:attn_scale]
    g = div(n_heads, n_kv_heads)

    q_bhsd = Nx.transpose(q, axes: [0, 2, 1, 3])
    k_bhsd = Nx.transpose(k_cache, axes: [0, 2, 1, 3])
    v_bhsd = Nx.transpose(v_cache, axes: [0, 2, 1, 3])
    q5 = Nx.reshape(q_bhsd, {1, n_kv_heads, g, 1, head_dim})
    scores = Nx.multiply(Nx.dot(q5, [4], [0, 1], k_bhsd, [3], [0, 1]), scale)
    fill = Nx.Constants.neg_infinity(Nx.type(scores))
    masked = Nx.select(Nx.broadcast(valid_mask, Nx.shape(scores)), scores, fill)
    m = Nx.reduce_max(masked, axes: [-1], keep_axes: true)
    e = Nx.exp(Nx.subtract(masked, m))
    probs = Nx.divide(e, Nx.sum(e, axes: [-1], keep_axes: true))

    Nx.dot(probs, [4], [0, 1], v_bhsd, [2], [0, 1])
    |> Nx.reshape({1, n_heads, 1, head_dim})
    |> Nx.transpose(axes: [0, 2, 1, 3])
  end

  defn prof_split_swiglu(gate_up) do
    half = div(Nx.axis_size(gate_up, -1), 2)
    g = Nx.slice_along_axis(gate_up, 0, half, axis: -1)
    u = Nx.slice_along_axis(gate_up, half, half, axis: -1)
    g * Nx.sigmoid(g) * u
  end

  defp run_profile(engine, max_seq) do
    cfg = engine.model.config
    backend = {DarkFlameMaster.Backend, device: :gpu}

    {in_norm, w_qkv, q_norm, k_norm, w_o, post_norm, w_gate_up, w_down} =
      hd(engine.model.layers)

    {ep, es, eb} = engine.model.embed

    kv = Qwen3.init_kv_caches(cfg, max_seq, backend: backend)
    {kc, vc} = hd(kv)
    pos_val = min(192, max_seq - 1)
    tok = Nx.tensor(100, type: :s64) |> Nx.backend_transfer(backend)
    pos = Nx.tensor(pos_val, type: :s64) |> Nx.backend_transfer(backend)

    {h, cos, sin, mask} =
      engine.embed_decode_prep_fn.(tok, pos, ep, es, eb, engine.cos_table, engine.sin_table)

    q_bshd =
      Nx.broadcast(Nx.tensor(0.1, type: :bf16), {1, 1, cfg.num_attention_heads, cfg.head_dim})
      |> Nx.backend_transfer(backend)

    k_bshd =
      Nx.broadcast(Nx.tensor(0.1, type: :bf16), {1, 1, cfg.num_key_value_heads, cfg.head_dim})
      |> Nx.backend_transfer(backend)

    attn_flat =
      Nx.broadcast(Nx.tensor(0.1, type: :bf16), {1, 1, cfg.q_dim})
      |> Nx.backend_transfer(backend)

    gate_up =
      Nx.broadcast(Nx.tensor(0.1, type: :bf16), {1, 1, 2 * cfg.intermediate_size})
      |> Nx.backend_transfer(backend)

    mlp_mid =
      Nx.broadcast(Nx.tensor(0.1, type: :bf16), {1, 1, cfg.intermediate_size})
      |> Nx.backend_transfer(backend)

    opts_async = [device: :gpu, sync: false]
    norm_opts = [eps: cfg.rms_norm_eps]

    fa_opts = [
      num_attention_heads: cfg.num_attention_heads,
      num_key_value_heads: cfg.num_key_value_heads,
      head_dim: cfg.head_dim,
      attn_scale: 1.0 / :math.sqrt(cfg.head_dim)
    ]

    f_norm_h =
      DarkFlameMaster.compile(
        fn x, w -> prof_rms_norm(x, w, norm_opts) end,
        [h, in_norm],
        opts_async
      )

    f_qkv = DarkFlameMaster.compile(&prof_qmm/2, [h, w_qkv], opts_async)

    f_norm_rope_q =
      DarkFlameMaster.compile(
        fn x, w, c, s -> prof_rms_norm(x, w, norm_opts) |> prof_rope(c, s) end,
        [q_bshd, q_norm, cos, sin],
        opts_async
      )

    f_norm_rope_k =
      DarkFlameMaster.compile(
        fn x, w, c, s -> prof_rms_norm(x, w, norm_opts) |> prof_rope(c, s) end,
        [k_bshd, k_norm, cos, sin],
        opts_async
      )

    f_put =
      DarkFlameMaster.compile(&prof_put_slice/3, [Nx.donatable(kc), k_bshd, pos], opts_async)

    f_fa =
      DarkFlameMaster.compile(
        fn q, k, v, m -> prof_flash_decode(q, k, v, m, fa_opts) end,
        [q_bshd, kc, vc, mask],
        opts_async
      )

    f_o = DarkFlameMaster.compile(&prof_qmm_res/3, [attn_flat, w_o, Nx.donatable(h)], opts_async)
    f_gu = DarkFlameMaster.compile(&prof_qmm/2, [h, w_gate_up], opts_async)
    f_swiglu = DarkFlameMaster.compile(&prof_split_swiglu/1, [gate_up], opts_async)

    f_down =
      DarkFlameMaster.compile(&prof_qmm_res/3, [mlp_mid, w_down, Nx.donatable(h)], opts_async)

    iters = 80
    n_l = cfg.num_hidden_layers

    bench_op = fn name, fun ->
      :erlang.garbage_collect(self())
      :ok = GPU.free_pooled_memory()
      for _ <- 1..10, do: fun.()
      :ok = GPU.sync()
      t0 = System.monotonic_time(:microsecond)
      for _ <- 1..iters, do: fun.()
      t_enq = System.monotonic_time(:microsecond)
      :ok = GPU.sync()
      t1 = System.monotonic_time(:microsecond)
      {name, (t1 - t0) / iters, (t_enq - t0) / iters}
    end

    bench_state = fn name, init, fun ->
      :erlang.garbage_collect(self())
      :ok = GPU.free_pooled_memory()
      s = Enum.reduce(1..10, init, fn _, acc -> fun.(acc) end)
      :ok = GPU.sync()
      t0 = System.monotonic_time(:microsecond)
      s2 = Enum.reduce(1..iters, s, fn _, acc -> fun.(acc) end)
      t_enq = System.monotonic_time(:microsecond)
      :ok = GPU.sync()
      t1 = System.monotonic_time(:microsecond)
      {{name, (t1 - t0) / iters, (t_enq - t0) / iters}, s2}
    end

    IO.puts(
      "\n--- Per-Kernel Decode Micro-Profile (async queued x#{iters}, pos=#{pos_val}, max_seq=#{max_seq}) ---"
    )

    r_in_norm = bench_op.("input_rms_norm", fn -> f_norm_h.(h, in_norm) end)
    r_qkv = bench_op.("qkv_proj", fn -> f_qkv.(h, w_qkv) end)
    r_nrq = bench_op.("q_norm + rope_q", fn -> f_norm_rope_q.(q_bshd, q_norm, cos, sin) end)
    r_nrk = bench_op.("k_norm + rope_k", fn -> f_norm_rope_k.(k_bshd, k_norm, cos, sin) end)

    {r_put, {kc, vc}} =
      bench_state.("kv_put_slice (x2)", {kc, vc}, fn {k_acc, v_acc} ->
        {f_put.(Nx.donatable(k_acc), k_bshd, pos), f_put.(Nx.donatable(v_acc), k_bshd, pos)}
      end)

    r_fa = bench_op.("flash_decode (skv=#{max_seq})", fn -> f_fa.(q_bshd, kc, vc, mask) end)

    {r_o, h} =
      bench_state.("o_proj + res", h, fn h_acc ->
        f_o.(attn_flat, w_o, Nx.donatable(h_acc))
      end)

    r_post = bench_op.("post_rms_norm", fn -> f_norm_h.(h, post_norm) end)
    r_gu = bench_op.("gate_up_proj", fn -> f_gu.(h, w_gate_up) end)
    r_sw = bench_op.("split_swiglu", fn -> f_swiglu.(gate_up) end)

    {r_down, h} =
      bench_state.("down_proj + res", h, fn h_acc ->
        f_down.(mlp_mid, w_down, Nx.donatable(h_acc))
      end)

    rows = [
      r_in_norm,
      r_qkv,
      r_nrq,
      r_nrk,
      r_put,
      r_fa,
      r_o,
      r_post,
      r_gu,
      r_sw,
      r_down
    ]

    sum_layer_us = Enum.reduce(rows, 0.0, fn {_n, us, _enq}, acc -> acc + us end)
    sum_enq_us = Enum.reduce(rows, 0.0, fn {_n, _us, enq}, acc -> acc + enq end)

    for {name, us, enq} <- rows do
      total_ms = us * n_l / 1000.0
      pct = 100.0 * us / sum_layer_us

      IO.puts(
        "  #{String.pad_trailing(name, 26)} #{fmt1(us)} us/L (cpu_enq=#{fmt1(enq)} us) | " <>
          "#{fmt2(total_ms)} ms/tok (#{fmt1(pct)}%)"
      )
    end

    kv_cur = [{kc, vc} | tl(kv)]

    {{_, group_us, group_enq_us}, {h, kv_cur}} =
      bench_state.("compiled decode block", {h, kv_cur}, fn {h_a, kv_a} ->
        call_one_decode_group(engine, h_a, kv_a, pos, cos, sin, mask)
      end)

    layer_actual_us = group_us / engine.block_layers
    layer_enq_us = group_enq_us / engine.block_layers

    {_, prep_us, prep_enq_us} =
      bench_op.("embed_decode_prep", fn ->
        engine.embed_decode_prep_fn.(tok, pos, ep, es, eb, engine.cos_table, engine.sin_table)
      end)

    {_, lm_us, lm_enq_us} =
      bench_op.("lm_head + argmax", fn ->
        engine.lm_head_decode_fn.(h, engine.model.final_norm, engine.model.lm_head)
      end)

    IO.puts("  ---")

    IO.puts(
      "  Sum of isolated kernels    : #{fmt1(sum_layer_us)} us/L (cpu_enq=#{fmt1(sum_enq_us)} us) " <>
        "[#{fmt2(sum_layer_us * n_l / 1000.0)} ms for #{n_l}L]"
    )

    IO.puts(
      "  Compiled #{engine.block_layers}-layer call      : #{fmt1(layer_actual_us)} us/L (cpu_enq=#{fmt1(layer_enq_us)} us) " <>
        "[#{fmt2(layer_actual_us * n_l / 1000.0)} ms for #{n_l}L]"
    )

    IO.puts(
      "  embed_decode_prep          : #{fmt1(prep_us)} us/tok (cpu_enq=#{fmt1(prep_enq_us)} us)"
    )

    IO.puts(
      "  lm_head + GPU argmax       : #{fmt1(lm_us)} us/tok (cpu_enq=#{fmt1(lm_enq_us)} us)"
    )

    # Measure full multi-layer pass (cold DRAM across all L layers)
    :erlang.garbage_collect(self())
    :ok = GPU.free_pooled_memory()

    kv_full =
      Enum.reduce(1..3, kv_cur, fn _, c -> elem(Qwen3.run_decode_step(engine, tok, pos, c), 1) end)

    :ok = GPU.sync()
    t0 = System.monotonic_time(:microsecond)

    _kv_full =
      Enum.reduce(1..20, kv_full, fn _, c ->
        elem(Qwen3.run_decode_step(engine, tok, pos, c), 1)
      end)

    t_enq = System.monotonic_time(:microsecond)
    :ok = GPU.sync()
    t1 = System.monotonic_time(:microsecond)
    full_step_ms = (t1 - t0) / 20_000.0
    full_enq_ms = (t_enq - t0) / 20_000.0

    IO.puts(
      "  Full #{n_l}L decode step (DRAM): #{fmt2(full_step_ms)} ms/tok (cpu_enq=#{fmt2(full_enq_ms)} ms) " <>
        "(#{fmt2(1000.0 / full_step_ms)} tok/s)"
    )
  end

  defp median(list) do
    sorted = Enum.sort(list)
    n = length(sorted)
    mid = div(n, 2)

    if rem(n, 2) == 1,
      do: Enum.at(sorted, mid),
      else: (Enum.at(sorted, mid - 1) + Enum.at(sorted, mid)) / 2.0
  end

  defp mean(list), do: Enum.sum(list) / length(list)
  defp fmt1(x), do: :erlang.float_to_binary(x * 1.0, decimals: 1)
  defp fmt2(x), do: :erlang.float_to_binary(x * 1.0, decimals: 2)
end

Benchmarks.LLM.Qwen3Bench.main(System.argv())
