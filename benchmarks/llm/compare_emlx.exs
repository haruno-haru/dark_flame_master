Mix.install([
  {:nx, "~> 1.1"},
  {:emlx, "~> 0.6"}
])

Code.require_file("safetensors.ex", __DIR__)

defmodule Benchmarks.LLM.CompareEMLX do
  @moduledoc """
  Standalone full-strength EMLX 0.6.0 Qwen3 4-bit benchmark on identical HF safetensors.

  Supports both:
    * `--mode jit` (default): `Nx.Defn.jit(..., compiler: EMLX)` using native `Nx.dot`
      lowering to C++ `quantized_matmul`, `EMLX.Fast.rms_norm`, `EMLX.Fast.rope`,
      `EMLX.Fast.rope_with_positions`, `EMLX.Fast.scaled_dot_product_attention_causal`,
      `EMLX.Fast.kv_cache_sdpa_update`, `EMLX.Fast.swiglu`, and 1-step `EMLX.async_eval/1`.
    * `--mode eager`: native EMLX Metal NIF lazy-graph pipeline using
      `EMLX.fast_rms_norm`, `EMLX.quantized_matmul`, `EMLX.fast_rope`,
      `EMLX.kv_cache_sdpa_update/7`, `EMLX.fast_swiglu`, and `EMLX.async_eval/1`.
  """

  import Nx.Defn

  alias Benchmarks.LLM.Safetensors

  ## Compiled JIT Path (native Nx.dot -> C++ quantized_matmul, zero Nx.runtime_call)

  defn prefill_layer(
         x,
         k_cache,
         v_cache,
         in_norm,
         w_q,
         w_k,
         w_v,
         q_norm,
         k_norm,
         w_o,
         post_norm,
         w_gate,
         w_up,
         w_down,
         opts \\ []
       ) do
    n_heads = opts[:num_attention_heads]
    n_kv_heads = opts[:num_key_value_heads]
    head_dim = opts[:head_dim]
    eps = opts[:rms_norm_eps]
    rope_theta = opts[:rope_theta]
    scale = opts[:attn_scale]
    {_b, seq, _d} = Nx.shape(x)

    h = EMLX.Fast.rms_norm(x, in_norm, eps)

    q =
      Nx.dot(h, [2], w_q, [1])
      |> Nx.reshape({1, seq, n_heads, head_dim})
      |> EMLX.Fast.rms_norm(q_norm, eps)
      |> Nx.transpose(axes: [0, 2, 1, 3])
      |> EMLX.Fast.rope(head_dim, false, rope_theta, 1.0, 0)

    k =
      Nx.dot(h, [2], w_k, [1])
      |> Nx.reshape({1, seq, n_kv_heads, head_dim})
      |> EMLX.Fast.rms_norm(k_norm, eps)
      |> Nx.transpose(axes: [0, 2, 1, 3])
      |> EMLX.Fast.rope(head_dim, false, rope_theta, 1.0, 0)

    v =
      Nx.dot(h, [2], w_v, [1])
      |> Nx.reshape({1, seq, n_kv_heads, head_dim})
      |> Nx.transpose(axes: [0, 2, 1, 3])

    k_bshd = Nx.transpose(k, axes: [0, 2, 1, 3])
    v_bshd = Nx.transpose(v, axes: [0, 2, 1, 3])
    k_cache_new = Nx.put_slice(k_cache, [0, 0, 0, 0], k_bshd)
    v_cache_new = Nx.put_slice(v_cache, [0, 0, 0, 0], v_bshd)

    attn =
      EMLX.Fast.scaled_dot_product_attention_causal(q, k, v, scale)
      |> Nx.transpose(axes: [0, 2, 1, 3])
      |> Nx.reshape({1, seq, n_heads * head_dim})

    x1 = x + Nx.dot(attn, [2], w_o, [1])
    h2 = EMLX.Fast.rms_norm(x1, post_norm, eps)
    gate = Nx.dot(h2, [2], w_gate, [1])
    up = Nx.dot(h2, [2], w_up, [1])
    mlp_mid = EMLX.Fast.swiglu(gate, up)
    x_out = x1 + Nx.dot(mlp_mid, [2], w_down, [1])

    {x_out, k_cache_new, v_cache_new}
  end

  defn decode_layer(
         x,
         k_cache,
         v_cache,
         pos,
         pos_2d,
         key_mask,
         in_norm,
         w_q,
         w_k,
         w_v,
         q_norm,
         k_norm,
         w_o,
         post_norm,
         w_gate,
         w_up,
         w_down,
         opts \\ []
       ) do
    n_heads = opts[:num_attention_heads]
    n_kv_heads = opts[:num_key_value_heads]
    head_dim = opts[:head_dim]
    eps = opts[:rms_norm_eps]
    rope_theta = opts[:rope_theta]
    scale = opts[:attn_scale]

    h = EMLX.Fast.rms_norm(x, in_norm, eps)

    q =
      Nx.dot(h, [2], w_q, [1])
      |> Nx.reshape({1, 1, n_heads, head_dim})
      |> EMLX.Fast.rms_norm(q_norm, eps)
      |> EMLX.Fast.rope_with_positions(pos_2d, head_dim, false, rope_theta, 1.0)

    k =
      Nx.dot(h, [2], w_k, [1])
      |> Nx.reshape({1, 1, n_kv_heads, head_dim})
      |> EMLX.Fast.rms_norm(k_norm, eps)
      |> EMLX.Fast.rope_with_positions(pos_2d, head_dim, false, rope_theta, 1.0)

    v =
      Nx.dot(h, [2], w_v, [1])
      |> Nx.reshape({1, 1, n_kv_heads, head_dim})

    {attn, k_cache_new, v_cache_new} =
      EMLX.Fast.kv_cache_sdpa_update(q, k, v, k_cache, v_cache, pos, key_mask, scale)

    attn_flat =
      attn
      |> Nx.transpose(axes: [0, 2, 1, 3])
      |> Nx.reshape({1, 1, n_heads * head_dim})

    x1 = x + Nx.dot(attn_flat, [2], w_o, [1])
    h2 = EMLX.Fast.rms_norm(x1, post_norm, eps)
    gate = Nx.dot(h2, [2], w_gate, [1])
    up = Nx.dot(h2, [2], w_up, [1])
    mlp_mid = EMLX.Fast.swiglu(gate, up)
    x_out = x1 + Nx.dot(mlp_mid, [2], w_down, [1])

    {x_out, k_cache_new, v_cache_new}
  end

  defn lm_head_argmax(h, final_norm, lm_head, opts \\ []) do
    {_b, seq, hidden} = Nx.shape(h)
    last_h = Nx.slice(h, [0, seq - 1, 0], [1, 1, hidden]) |> Nx.reshape({1, hidden})
    normed = EMLX.Fast.rms_norm(last_h, final_norm, opts[:rms_norm_eps])
    logits = Nx.dot(normed, [1], lm_head, [1]) |> Nx.reshape({:auto})
    Nx.argmax(logits, axis: -1)
  end

  defn make_key_mask(pos, opts \\ []) do
    max_seq = opts[:max_seq]
    Nx.less_equal(Nx.iota({1, max_seq}, axis: 1, type: :s32), pos) |> Nx.as_type(:u8)
  end

  ## Eager Native-NIF Path (uses move-extracted donation in EMLX.kv_cache_sdpa_update/7)

  defp eager_embed_rows({ep_ref, es_ref, eb_ref}, token_ids, cfg) do
    ids_ref = token_ids |> Nx.tensor(type: :s32) |> EMLX.Backend.from_nx()
    p = EMLX.take(ep_ref, ids_ref, 0)
    s = EMLX.take(es_ref, ids_ref, 0)
    b = EMLX.take(eb_ref, ids_ref, 0)
    rows = EMLX.dequantize(p, s, b, cfg.group_size, cfg.bits)
    EMLX.reshape(rows, {1, length(token_ids), cfg.hidden_size})
  end

  defp eager_embed_one({ep_ref, es_ref, eb_ref}, tok_ref, cfg) do
    ids_ref = EMLX.reshape(tok_ref, {1})
    p = EMLX.take(ep_ref, ids_ref, 0)
    s = EMLX.take(es_ref, ids_ref, 0)
    b = EMLX.take(eb_ref, ids_ref, 0)
    row = EMLX.dequantize(p, s, b, cfg.group_size, cfg.bits)
    EMLX.reshape(row, {1, 1, cfg.hidden_size})
  end

  defp eager_qmm(x_ref, {w_ref, s_ref, b_ref}, cfg) do
    EMLX.quantized_matmul(x_ref, w_ref, s_ref, b_ref, true, cfg.group_size, cfg.bits)
  end

  defp init_eager_kv_caches(cfg, max_seq) do
    shape = {1, cfg.num_key_value_heads, max_seq, cfg.head_dim}
    zero_bin = :binary.copy(<<0, 0>>, Tuple.product(shape))

    caches =
      for _ <- 1..cfg.num_hidden_layers do
        k =
          zero_bin
          |> Nx.from_binary(:bf16, backend: {EMLX.Backend, device: :gpu})
          |> Nx.reshape(shape)
          |> EMLX.Backend.from_nx()

        v =
          zero_bin
          |> Nx.from_binary(:bf16, backend: {EMLX.Backend, device: :gpu})
          |> Nx.reshape(shape)
          |> EMLX.Backend.from_nx()

        {k, v}
      end

    all_refs = Enum.flat_map(caches, fn {k, v} -> [k, v] end)
    EMLX.async_eval(all_refs)
    EMLX.eval(List.last(all_refs))
    caches
  end

  defp run_eager_prefill(model, prompt_ids, caches) do
    cfg = model.config
    eps = cfg.rms_norm_eps
    scale = 1.0 / :math.sqrt(cfg.head_dim)
    seq = length(prompt_ids)

    h0 = eager_embed_rows(model.embed_refs, prompt_ids, cfg)

    {h_final, caches_rev} =
      Enum.zip(model.eager_layers, caches)
      |> Enum.reduce({h0, []}, fn {l, {kc0, vc0}}, {x, acc} ->
        h = EMLX.fast_rms_norm(x, l.in_norm, eps)

        q =
          eager_qmm(h, l.w_q, cfg)
          |> EMLX.reshape({1, seq, cfg.num_attention_heads, cfg.head_dim})
          |> EMLX.fast_rms_norm(l.q_norm, eps)
          |> EMLX.transpose([0, 2, 1, 3])
          |> EMLX.fast_rope(cfg.head_dim, false, cfg.rope_theta, 1.0, 0)

        k =
          eager_qmm(h, l.w_k, cfg)
          |> EMLX.reshape({1, seq, cfg.num_key_value_heads, cfg.head_dim})
          |> EMLX.fast_rms_norm(l.k_norm, eps)
          |> EMLX.transpose([0, 2, 1, 3])
          |> EMLX.fast_rope(cfg.head_dim, false, cfg.rope_theta, 1.0, 0)

        v =
          eager_qmm(h, l.w_v, cfg)
          |> EMLX.reshape({1, seq, cfg.num_key_value_heads, cfg.head_dim})
          |> EMLX.transpose([0, 2, 1, 3])

        # Move-extracts kc0/vc0 for in-place donation and wires cache writes into attn -> tok_ref.
        {attn_bnhd, kc, vc} = EMLX.kv_cache_sdpa_update(q, k, v, kc0, vc0, 0, scale)

        attn =
          attn_bnhd
          |> EMLX.transpose([0, 2, 1, 3])
          |> EMLX.reshape({1, seq, cfg.q_dim})

        x1 = EMLX.add(x, eager_qmm(attn, l.w_o, cfg))
        h2 = EMLX.fast_rms_norm(x1, l.post_norm, eps)
        gate = eager_qmm(h2, l.w_gate, cfg)
        up = eager_qmm(h2, l.w_up, cfg)
        mid = EMLX.fast_swiglu(gate, up)
        x_out = EMLX.add(x1, eager_qmm(mid, l.w_down, cfg))
        {x_out, [{kc, vc} | acc]}
      end)

    last_h =
      h_final
      |> EMLX.slice([0, seq - 1, 0], [1, seq, cfg.hidden_size], [1, 1, 1])
      |> EMLX.reshape({1, cfg.hidden_size})

    normed = EMLX.fast_rms_norm(last_h, model.final_norm_ref, eps)
    logits = eager_qmm(normed, model.lm_head_ref, cfg) |> EMLX.reshape({cfg.vocab_size})
    tok_ref = EMLX.argmax(logits, -1, false)
    caches_out = Enum.reverse(caches_rev)
    EMLX.eval(tok_ref)
    {tok_ref, caches_out}
  end

  defp run_eager_decode_step(model, tok_ref, offset, caches) do
    cfg = model.config
    eps = cfg.rms_norm_eps
    scale = 1.0 / :math.sqrt(cfg.head_dim)
    h0 = eager_embed_one(model.embed_refs, tok_ref, cfg)

    {h_final, caches_rev} =
      Enum.zip(model.eager_layers, caches)
      |> Enum.reduce({h0, []}, fn {l, {kc, vc}}, {x, acc} ->
        h = EMLX.fast_rms_norm(x, l.in_norm, eps)

        q =
          eager_qmm(h, l.w_q, cfg)
          |> EMLX.reshape({1, 1, cfg.num_attention_heads, cfg.head_dim})
          |> EMLX.fast_rms_norm(l.q_norm, eps)
          |> EMLX.transpose([0, 2, 1, 3])
          |> EMLX.fast_rope(cfg.head_dim, false, cfg.rope_theta, 1.0, offset)

        k =
          eager_qmm(h, l.w_k, cfg)
          |> EMLX.reshape({1, 1, cfg.num_key_value_heads, cfg.head_dim})
          |> EMLX.fast_rms_norm(l.k_norm, eps)
          |> EMLX.transpose([0, 2, 1, 3])
          |> EMLX.fast_rope(cfg.head_dim, false, cfg.rope_theta, 1.0, offset)

        v =
          eager_qmm(h, l.w_v, cfg)
          |> EMLX.reshape({1, 1, cfg.num_key_value_heads, cfg.head_dim})
          |> EMLX.transpose([0, 2, 1, 3])

        {attn, kc_new, vc_new} = EMLX.kv_cache_sdpa_update(q, k, v, kc, vc, offset, scale)

        attn_flat =
          attn
          |> EMLX.transpose([0, 2, 1, 3])
          |> EMLX.reshape({1, 1, cfg.q_dim})

        x1 = EMLX.add(x, eager_qmm(attn_flat, l.w_o, cfg))
        h2 = EMLX.fast_rms_norm(x1, l.post_norm, eps)
        gate = eager_qmm(h2, l.w_gate, cfg)
        up = eager_qmm(h2, l.w_up, cfg)
        mid = EMLX.fast_swiglu(gate, up)
        x_out = EMLX.add(x1, eager_qmm(mid, l.w_down, cfg))
        {x_out, [{kc_new, vc_new} | acc]}
      end)

    last_h = EMLX.reshape(h_final, {1, cfg.hidden_size})
    normed = EMLX.fast_rms_norm(last_h, model.final_norm_ref, eps)
    logits = eager_qmm(normed, model.lm_head_ref, cfg) |> EMLX.reshape({cfg.vocab_size})
    next_tok_ref = EMLX.argmax(logits, -1, false)
    {next_tok_ref, Enum.reverse(caches_rev)}
  end

  defp generate_eager(model, prompt_ids, gen_tokens, max_seq) do
    prompt_len = length(prompt_ids)
    validate_generation_bounds!(prompt_len, gen_tokens, max_seq)
    decode_steps = gen_tokens - 1

    caches = init_eager_kv_caches(model.config, max_seq)
    t_pre_0 = System.monotonic_time(:microsecond)
    {first_tok_ref, caches} = run_eager_prefill(model, prompt_ids, caches)
    first_id = EMLX.item(first_tok_ref)
    t_pre_1 = System.monotonic_time(:microsecond)
    prefill_ms = (t_pre_1 - t_pre_0) / 1000.0

    t_dec_0 = System.monotonic_time(:microsecond)

    rev_ids =
      if decode_steps == 0 do
        [first_id]
      else
        # 1-step pipelining via EMLX.async_eval/1 (matches mlx_lm.generate_step)
        {next_tok_ref, caches} = run_eager_decode_step(model, first_tok_ref, prompt_len, caches)
        EMLX.async_eval(next_tok_ref)

        {ids_acc, last_ref, _caches} =
          Enum.reduce(1..(decode_steps - 1)//1, {[first_id], next_tok_ref, caches}, fn step,
                                                                                       {ids,
                                                                                        prev_ref,
                                                                                        c} ->
            {cur_ref, c_next} = run_eager_decode_step(model, prev_ref, prompt_len + step, c)
            EMLX.async_eval(cur_ref)
            prev_id = EMLX.item(prev_ref)
            {[prev_id | ids], cur_ref, c_next}
          end)

        last_id = EMLX.item(last_ref)
        [last_id | ids_acc]
      end

    t_dec_1 = System.monotonic_time(:microsecond)
    decode_ms = (t_dec_1 - t_dec_0) / 1000.0

    %{
      prompt_len: prompt_len,
      gen_tokens: gen_tokens,
      decode_steps: decode_steps,
      prefill_ms: prefill_ms,
      prefill_tok_s: prompt_len / (prefill_ms / 1000.0),
      decode_ms: decode_ms,
      decode_tok_s:
        if(decode_steps > 0 and decode_ms > 0.0,
          do: decode_steps / (decode_ms / 1000.0),
          else: 0.0
        ),
      token_ids: Enum.reverse(rev_ids)
    }
  end

  ## Compiled JIT Path Helpers

  defp compile_jit_fns(cfg, max_seq) do
    l_opts = [
      num_attention_heads: cfg.num_attention_heads,
      num_key_value_heads: cfg.num_key_value_heads,
      head_dim: cfg.head_dim,
      rms_norm_eps: cfg.rms_norm_eps,
      rope_theta: cfg.rope_theta,
      attn_scale: 1.0 / :math.sqrt(cfg.head_dim)
    ]

    lm_opts = [rms_norm_eps: cfg.rms_norm_eps]
    mask_opts = [max_seq: max_seq]

    %{
      prefill_fn:
        Nx.Defn.jit(
          fn x, kc, vc, in_n, wq, wk, wv, qn, kn, wo, pn, wg, wu, wd ->
            prefill_layer(x, kc, vc, in_n, wq, wk, wv, qn, kn, wo, pn, wg, wu, wd, l_opts)
          end,
          compiler: EMLX
        ),
      decode_fn:
        Nx.Defn.jit(
          fn x, kc, vc, pos, pos2, km, in_n, wq, wk, wv, qn, kn, wo, pn, wg, wu, wd ->
            decode_layer(
              x,
              kc,
              vc,
              pos,
              pos2,
              km,
              in_n,
              wq,
              wk,
              wv,
              qn,
              kn,
              wo,
              pn,
              wg,
              wu,
              wd,
              l_opts
            )
          end,
          compiler: EMLX
        ),
      lm_fn:
        Nx.Defn.jit(fn h, fn_w, head -> lm_head_argmax(h, fn_w, head, lm_opts) end,
          compiler: EMLX
        ),
      mask_fn: Nx.Defn.jit(fn pos -> make_key_mask(pos, mask_opts) end, compiler: EMLX)
    }
  end

  defp init_jit_kv_caches(cfg, max_seq) do
    shape = {1, max_seq, cfg.num_key_value_heads, cfg.head_dim}
    zero_bin = :binary.copy(<<0, 0>>, Tuple.product(shape))

    caches =
      for _ <- 1..cfg.num_hidden_layers do
        k =
          zero_bin
          |> Nx.from_binary(:bf16, backend: {EMLX.Backend, device: :gpu})
          |> Nx.reshape(shape)

        v =
          zero_bin
          |> Nx.from_binary(:bf16, backend: {EMLX.Backend, device: :gpu})
          |> Nx.reshape(shape)

        {k, v}
      end

    all_refs =
      Enum.flat_map(caches, fn {k, v} -> [EMLX.Backend.from_nx(k), EMLX.Backend.from_nx(v)] end)

    EMLX.async_eval(all_refs)
    EMLX.eval(List.last(all_refs))
    caches
  end

  defp generate_jit(model, jit_fns, prompt_ids, gen_tokens, max_seq) do
    cfg = model.config
    prompt_len = length(prompt_ids)
    validate_generation_bounds!(prompt_len, gen_tokens, max_seq)
    decode_steps = gen_tokens - 1

    caches = init_jit_kv_caches(cfg, max_seq)

    pos_pairs =
      if decode_steps > 0 do
        for step <- 0..(decode_steps - 1) do
          p = Nx.tensor(prompt_len + step, type: :s32)
          p2 = Nx.tensor([[prompt_len + step]], type: :s32)
          EMLX.eval(EMLX.Backend.from_nx(p))
          EMLX.eval(EMLX.Backend.from_nx(p2))
          {p, p2}
        end
      else
        []
      end

    t_pre_0 = System.monotonic_time(:microsecond)
    h0 = eager_embed_rows(model.embed_refs, prompt_ids, cfg) |> EMLX.to_nx()

    {h_final, caches_rev} =
      Enum.zip(model.jit_layers, caches)
      |> Enum.reduce({h0, []}, fn {l, {kc, vc}}, {x, acc} ->
        {x_next, kc_next, vc_next} =
          jit_fns.prefill_fn.(
            x,
            kc,
            vc,
            l.in_norm,
            l.w_q,
            l.w_k,
            l.w_v,
            l.q_norm,
            l.k_norm,
            l.w_o,
            l.post_norm,
            l.w_gate,
            l.w_up,
            l.w_down
          )

        {x_next, [{kc_next, vc_next} | acc]}
      end)

    first_tok = jit_fns.lm_fn.(h_final, model.final_norm, model.lm_head)
    caches_out = Enum.reverse(caches_rev)

    # Explicitly materialize both first_tok AND all updated KV caches inside the prefill timer.
    pre_refs =
      [
        EMLX.Backend.from_nx(first_tok)
        | Enum.flat_map(caches_out, fn {kc, vc} ->
            [EMLX.Backend.from_nx(kc), EMLX.Backend.from_nx(vc)]
          end)
      ]

    EMLX.async_eval(pre_refs)
    first_id = Nx.to_number(first_tok)
    EMLX.eval(List.last(pre_refs))
    t_pre_1 = System.monotonic_time(:microsecond)
    prefill_ms = (t_pre_1 - t_pre_0) / 1000.0

    t_dec_0 = System.monotonic_time(:microsecond)

    step_fn = fn tok_nx, {pos, pos_2d}, cur_caches ->
      tok_ref = EMLX.Backend.from_nx(tok_nx)
      h = eager_embed_one(model.embed_refs, tok_ref, cfg) |> EMLX.to_nx()
      km = jit_fns.mask_fn.(pos)

      {hf, crev} =
        Enum.zip(model.jit_layers, cur_caches)
        |> Enum.reduce({h, []}, fn {l, {kc, vc}}, {x, acc} ->
          {x_next, kc_next, vc_next} =
            jit_fns.decode_fn.(
              x,
              kc,
              vc,
              pos,
              pos_2d,
              km,
              l.in_norm,
              l.w_q,
              l.w_k,
              l.w_v,
              l.q_norm,
              l.k_norm,
              l.w_o,
              l.post_norm,
              l.w_gate,
              l.w_up,
              l.w_down
            )

          {x_next, [{kc_next, vc_next} | acc]}
        end)

      next_tok = jit_fns.lm_fn.(hf, model.final_norm, model.lm_head)
      {next_tok, Enum.reverse(crev)}
    end

    rev_ids =
      if decode_steps == 0 do
        [first_id]
      else
        [first_pos | rest_pos] = pos_pairs
        {next_tok, caches_cur} = step_fn.(first_tok, first_pos, caches_out)
        EMLX.async_eval(EMLX.Backend.from_nx(next_tok))

        {ids_acc, last_tok, _caches} =
          Enum.reduce(rest_pos, {[first_id], next_tok, caches_cur}, fn pos_pair,
                                                                       {ids, prev_tok, c} ->
            {cur_tok, c_next} = step_fn.(prev_tok, pos_pair, c)
            EMLX.async_eval(EMLX.Backend.from_nx(cur_tok))
            prev_id = Nx.to_number(prev_tok)
            {[prev_id | ids], cur_tok, c_next}
          end)

        [Nx.to_number(last_tok) | ids_acc]
      end

    t_dec_1 = System.monotonic_time(:microsecond)
    decode_ms = (t_dec_1 - t_dec_0) / 1000.0

    %{
      prompt_len: prompt_len,
      gen_tokens: gen_tokens,
      decode_steps: decode_steps,
      prefill_ms: prefill_ms,
      prefill_tok_s: prompt_len / (prefill_ms / 1000.0),
      decode_ms: decode_ms,
      decode_tok_s:
        if(decode_steps > 0 and decode_ms > 0.0,
          do: decode_steps / (decode_ms / 1000.0),
          else: 0.0
        ),
      token_ids: Enum.reverse(rev_ids)
    }
  end

  defp validate_generation_bounds!(prompt_len, gen_tokens, max_seq) do
    if prompt_len < 1 do
      raise ArgumentError, "prompt_ids must be non-empty"
    end

    if not is_integer(gen_tokens) or gen_tokens < 1 do
      raise ArgumentError, "gen_tokens must be >= 1, got #{inspect(gen_tokens)}"
    end

    if prompt_len + (gen_tokens - 1) > max_seq do
      raise ArgumentError,
            "prompt_len (#{prompt_len}) + decode_steps (#{gen_tokens - 1}) exceeds max_seq (#{max_seq})"
    end
  end

  ## Model Loader (Shared Safetensors Reader)

  defp load_emlx_model!(model_dir, mode) do
    t0 = System.monotonic_time(:microsecond)
    cfg = Safetensors.read_config!(model_dir)
    store = Safetensors.open!(model_dir)
    build_jit? = mode in ["jit", "both"]
    backend = {EMLX.Backend, device: :gpu}

    embed_bytes =
      ["model.embed_tokens.weight", "model.embed_tokens.scales", "model.embed_tokens.biases"]
      |> Enum.reduce(0, fn k, acc ->
        case Map.get(store.entries, k) do
          nil -> acc
          meta -> acc + meta.byte_len
        end
      end)

    embed_row_bytes = div(embed_bytes, cfg.vocab_size)

    decode_weight_bytes =
      if cfg.tie_word_embeddings do
        store.total_bytes + embed_row_bytes
      else
        store.total_bytes - embed_bytes + embed_row_bytes
      end

    Safetensors.with_reader(store, fn reader ->
      load_nx = fn key -> Safetensors.load_tensor_direct!(reader, key, backend) end

      load_qw = fn prefix ->
        w_nx = load_nx.(prefix <> ".weight")
        s_nx = load_nx.(prefix <> ".scales")
        b_nx = load_nx.(prefix <> ".biases")
        w_ref = EMLX.Backend.from_nx(w_nx)
        s_ref = EMLX.Backend.from_nx(s_nx)
        b_ref = EMLX.Backend.from_nx(b_nx)

        qt =
          if build_jit? do
            {n, k_words} = w_nx.shape
            orig_shape = {n, k_words * div(32, cfg.bits)}

            EMLX.Quantization.quantized_tensor(w_ref, s_ref, b_ref, orig_shape,
              type: {:s, cfg.bits},
              group_size: cfg.group_size
            )
          else
            nil
          end

        {qt, {w_ref, s_ref, b_ref}}
      end

      ep = load_nx.("model.embed_tokens.weight") |> EMLX.Backend.from_nx()
      es = load_nx.("model.embed_tokens.scales") |> EMLX.Backend.from_nx()
      eb = load_nx.("model.embed_tokens.biases") |> EMLX.Backend.from_nx()

      {jit_layers, eager_layers, layer_refs} =
        0..(cfg.num_hidden_layers - 1)
        |> Enum.reduce({[], [], [ep, es, eb]}, fn idx, {jl_acc, el_acc, ref_acc} ->
          p = "model.layers.#{idx}"
          in_n = load_nx.("#{p}.input_layernorm.weight")
          {wq_j, wq_e} = load_qw.("#{p}.self_attn.q_proj")
          {wk_j, wk_e} = load_qw.("#{p}.self_attn.k_proj")
          {wv_j, wv_e} = load_qw.("#{p}.self_attn.v_proj")
          qn = load_nx.("#{p}.self_attn.q_norm.weight")
          kn = load_nx.("#{p}.self_attn.k_norm.weight")
          {wo_j, wo_e} = load_qw.("#{p}.self_attn.o_proj")
          pn = load_nx.("#{p}.post_attention_layernorm.weight")
          {wg_j, wg_e} = load_qw.("#{p}.mlp.gate_proj")
          {wu_j, wu_e} = load_qw.("#{p}.mlp.up_proj")
          {wd_j, wd_e} = load_qw.("#{p}.mlp.down_proj")

          in_ref = EMLX.Backend.from_nx(in_n)
          qn_ref = EMLX.Backend.from_nx(qn)
          kn_ref = EMLX.Backend.from_nx(kn)
          pn_ref = EMLX.Backend.from_nx(pn)

          jit_l =
            if build_jit? do
              %{
                in_norm: in_n,
                w_q: wq_j,
                w_k: wk_j,
                w_v: wv_j,
                q_norm: qn,
                k_norm: kn,
                w_o: wo_j,
                post_norm: pn,
                w_gate: wg_j,
                w_up: wu_j,
                w_down: wd_j
              }
            else
              nil
            end

          eager_l = %{
            in_norm: in_ref,
            w_q: wq_e,
            w_k: wk_e,
            w_v: wv_e,
            q_norm: qn_ref,
            k_norm: kn_ref,
            w_o: wo_e,
            post_norm: pn_ref,
            w_gate: wg_e,
            w_up: wu_e,
            w_down: wd_e
          }

          new_refs =
            [in_ref, qn_ref, kn_ref, pn_ref] ++
              Enum.flat_map([wq_e, wk_e, wv_e, wo_e, wg_e, wu_e, wd_e], &Tuple.to_list/1)

          {[jit_l | jl_acc], [eager_l | el_acc], new_refs ++ ref_acc}
        end)

      final_norm = load_nx.("model.norm.weight")
      final_norm_ref = EMLX.Backend.from_nx(final_norm)

      {lm_head_j, lm_head_e} =
        if cfg.tie_word_embeddings do
          qt =
            if build_jit? do
              EMLX.Quantization.quantized_tensor(ep, es, eb, {cfg.vocab_size, cfg.hidden_size},
                type: {:s, cfg.bits},
                group_size: cfg.group_size
              )
            else
              nil
            end

          {qt, {ep, es, eb}}
        else
          load_qw.("lm_head")
        end

      all_weight_refs = [final_norm_ref | Tuple.to_list(lm_head_e)] ++ layer_refs
      EMLX.async_eval(all_weight_refs)
      EMLX.eval(List.last(all_weight_refs))
      t1 = System.monotonic_time(:microsecond)

      %{
        config: cfg,
        embed_refs: {ep, es, eb},
        jit_layers: Enum.reverse(jit_layers),
        eager_layers: Enum.reverse(eager_layers),
        final_norm: final_norm,
        final_norm_ref: final_norm_ref,
        lm_head: lm_head_j,
        lm_head_ref: lm_head_e,
        weight_bytes: store.total_bytes,
        decode_weight_bytes: decode_weight_bytes,
        load_ms: (t1 - t0) / 1000.0
      }
    end)
  end

  def main(argv) do
    Nx.default_backend({EMLX.Backend, device: :gpu})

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
          runs: :integer,
          parity: :boolean,
          mode: :string
        ]
      )

    if invalid != [], do: raise(ArgumentError, "unknown options: #{inspect(invalid)}")

    size = Keyword.get(opts, :model, "8b")
    gen_tokens = Keyword.get(opts, :gen_tokens, 128)
    max_seq = Keyword.get(opts, :max_seq, 2048)
    runs = Keyword.get(opts, :runs, 3)
    parity? = Keyword.get(opts, :parity, false)
    mode = Keyword.get(opts, :mode, "jit")

    if mode not in ["eager", "jit", "both"] do
      raise ArgumentError, "--mode must be eager, jit, or both, got #{inspect(mode)}"
    end

    if gen_tokens < 1, do: raise(ArgumentError, "--gen-tokens must be >= 1, got #{gen_tokens}")
    if runs < 1, do: raise(ArgumentError, "--runs must be >= 1, got #{runs}")
    if max_seq < 2, do: raise(ArgumentError, "--max-seq must be >= 2, got #{max_seq}")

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

    if dec_plen + (gen_tokens - 1) > max_seq do
      raise ArgumentError,
            "prompt_len (#{dec_plen}) + decode_steps (#{gen_tokens - 1}) exceeds --max-seq (#{max_seq})"
    end

    repo_id = Safetensors.repo_id_for(size)
    model_dir = Safetensors.resolve_hf_model_dir!(repo_id, model_dir: opts[:model_dir])
    decoder = Safetensors.load_decoder!(model_dir)

    IO.puts("======================================================================")

    IO.puts(
      "EMLX #{Application.spec(:emlx, :vsn)} (mode=#{mode}) Qwen3-#{String.upcase(size)} (4-bit)"
    )

    IO.puts("======================================================================")
    IO.puts("Model dir     : #{Path.basename(model_dir)} (#{repo_id})")

    EMLX.reset_peak_memory()
    model = load_emlx_model!(model_dir, mode)
    cfg = model.config

    IO.puts(
      "Load time     : #{fmt1(model.load_ms)} ms | " <>
        "weights=#{fmt2(model.weight_bytes / 1.0e9)} GB (decode_read=#{fmt2(model.decode_weight_bytes / 1.0e9)} GB)"
    )

    jit_fns = if mode in ["jit", "both"], do: compile_jit_fns(cfg, max_seq), else: nil

    run_gen = fn m, p_ids, g_tok ->
      case m do
        "jit" -> generate_jit(model, jit_fns, p_ids, g_tok, max_seq)
        "eager" -> generate_eager(model, p_ids, g_tok, max_seq)
      end
    end

    modes_to_run = if mode == "both", do: ["eager", "jit"], else: [mode]

    for m <- modes_to_run do
      # Warm up every prompt length + short decode before timing
      for plen <- prompt_lens do
        _ = run_gen.(m, Safetensors.prompt_token_ids(plen), 1)
      end

      warm_dec_p = Safetensors.prompt_token_ids(hd(prompt_lens))
      warm_g = min(4, max(1, max_seq - length(warm_dec_p) + 1))
      _ = run_gen.(m, warm_dec_p, warm_g)
      :erlang.garbage_collect(self())
      EMLX.reset_peak_memory()

      if parity? do
        res = run_gen.(m, Safetensors.prompt_token_ids(:parity), gen_tokens)

        IO.puts(
          "\n--- EMLX (#{m}) Parity Run (prompt_len=#{res.prompt_len}, gen_tokens=#{res.gen_tokens}) ---"
        )

        IO.puts("Prefill       : #{fmt2(res.prefill_ms)} ms (#{fmt1(res.prefill_tok_s)} tok/s)")

        if res.decode_steps > 0 do
          IO.puts("Decode        : #{fmt2(res.decode_ms)} ms (#{fmt2(res.decode_tok_s)} tok/s)")
        end

        IO.puts("Token IDs     : #{inspect(res.token_ids, limit: :infinity)}")
        IO.puts("Decoded text  :\n#{Safetensors.decode_tokens(decoder, res.token_ids)}")
      else
        IO.puts("\n--- EMLX (#{m}) Benchmark ---")

        for plen <- prompt_lens do
          p_ids = Safetensors.prompt_token_ids(plen)
          actual_len = length(p_ids)

          if actual_len != plen do
            raise "prompt_token_ids length mismatch: expected #{plen}, got #{actual_len}"
          end

          pre_runs =
            for _ <- 1..runs do
              r = run_gen.(m, p_ids, 1)
              {r.prefill_ms, hd(r.token_ids)}
            end

          med_ms = pre_runs |> Enum.map(&elem(&1, 0)) |> median()
          mean_ms = pre_runs |> Enum.map(&elem(&1, 0)) |> mean()

          IO.puts(
            "Prefill pp#{actual_len} : median=#{fmt2(med_ms)} ms (mean=#{fmt2(mean_ms)} ms) | " <>
              "#{fmt1(actual_len / (med_ms / 1000.0))} tok/s | first_tok=#{elem(hd(pre_runs), 1)}"
          )
        end

        if gen_tokens > 1 do
          dec_p = Safetensors.prompt_token_ids(hd(prompt_lens))
          dec_runs = for _ <- 1..runs, do: run_gen.(m, dec_p, gen_tokens)
          med_ms = dec_runs |> Enum.map(& &1.decode_ms) |> median()
          mean_ms = dec_runs |> Enum.map(& &1.decode_ms) |> mean()
          steps = hd(dec_runs).decode_steps
          med_tps = steps / (med_ms / 1000.0)
          mean_tps = steps / (mean_ms / 1000.0)
          bw = model.decode_weight_bytes * med_tps / 1.0e9

          IO.puts(
            "Decode tg#{gen_tokens} : median=#{fmt2(med_tps)} tok/s (mean=#{fmt2(mean_tps)} tok/s, " <>
              "#{fmt2(med_ms / steps)} ms/tok) | eff_bw=#{fmt1(bw)} GB/s"
          )

          toks = hd(dec_runs).token_ids
          IO.puts("Tokens[0..31] : #{inspect(Enum.take(toks, 32), limit: :infinity)}")
        end
      end
    end

    mem = EMLX.memory_info()

    IO.puts(
      "EMLX memory   : active=#{fmt2(mem.active_memory / 1.0e9)} GB, " <>
        "peak=#{fmt2(mem.peak_memory / 1.0e9)} GB, cache=#{fmt2(mem.cache_memory / 1.0e9)} GB"
    )
  end

  defp median(list) do
    s = Enum.sort(list)
    n = length(s)
    m = div(n, 2)
    if rem(n, 2) == 1, do: Enum.at(s, m), else: (Enum.at(s, m - 1) + Enum.at(s, m)) / 2.0
  end

  defp mean(list), do: Enum.sum(list) / length(list)
  defp fmt1(x), do: :erlang.float_to_binary(x * 1.0, decimals: 1)
  defp fmt2(x), do: :erlang.float_to_binary(x * 1.0, decimals: 2)
end

Benchmarks.LLM.CompareEMLX.main(System.argv())
