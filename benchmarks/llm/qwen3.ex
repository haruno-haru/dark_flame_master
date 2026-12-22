defmodule Benchmarks.LLM.Qwen3 do
  @moduledoc """
  Portable `Nx.defn` Qwen3 4-bit inference implementation for DarkFlameMaster.

  Uses standard `Nx` operations structured to trigger every automatic DFM fusion:
  `:rms_norm` (including QK-Norm), `:rope` (half-split), zero-transpose BSHD 5D
  native GQA `:flash_attention` / Split-K FlashDecode, `:quant_matmul` with fused
  residual-add epilogue, `:split_elem` Split-SwiGLU, block-parallel GPU `argmax`,
  and zero-allocation `{h, k_cache, v_cache}` buffer donation.
  """

  import Nx.Defn

  alias DarkFlameMaster.{Donation, Dynamic, GPU, Quantization}

  ## Core Building Blocks (Standard Nx.defn)

  defnp rms_norm(x, weight, opts \\ []) do
    eps = opts[:eps]
    sq_mean = Nx.sum(x * x, axes: [-1], keep_axes: true) / Nx.axis_size(x, -1)
    x * Nx.rsqrt(sq_mean + eps) * weight
  end

  defnp softmax_last(x) do
    m = Nx.reduce_max(x, axes: [-1], keep_axes: true)
    e = Nx.exp(Nx.subtract(x, m))
    Nx.divide(e, Nx.sum(e, axes: [-1], keep_axes: true))
  end

  defnp rope_half_split(x, cos, sin) do
    half = div(Nx.axis_size(x, -1), 2)
    x1 = Nx.slice_along_axis(x, 0, half, axis: -1)
    x2 = Nx.slice_along_axis(x, half, half, axis: -1)
    o1 = x1 * cos - x2 * sin
    o2 = x2 * cos + x1 * sin
    Nx.concatenate([o1, o2], axis: -1)
  end

  defnp split_swiglu(gate_up) do
    half = div(Nx.axis_size(gate_up, -1), 2)
    g = Nx.slice_along_axis(gate_up, 0, half, axis: -1)
    u = Nx.slice_along_axis(gate_up, half, half, axis: -1)
    g * Nx.sigmoid(g) * u
  end

  deftransformp dequantize_rows(packed, scales, biases, opts) do
    bits = Keyword.fetch!(opts, :bits)
    group_size = Keyword.fetch!(opts, :group_size)

    qw =
      Quantization.new(packed, scales, biases, bits: bits, group_size: group_size, mode: :affine)

    Quantization.dequantize(qw)
  end

  ## Embedding & Decode Prep

  @doc """
  Gathers only the prompt token rows from the 4-bit embedding table, dequantizes them,
  and slices the matching prefill RoPE `cos`/`sin` tables.
  """
  defn embed_prefill(
         token_ids,
         embed_packed,
         embed_scales,
         embed_biases,
         cos_table,
         sin_table,
         opts \\ []
       ) do
    {seq} = Nx.shape(token_ids)
    half = Nx.axis_size(cos_table, 1)

    p = Nx.take(embed_packed, token_ids, axis: 0)
    s = Nx.take(embed_scales, token_ids, axis: 0)
    b = Nx.take(embed_biases, token_ids, axis: 0)

    h = dequantize_rows(p, s, b, opts) |> Nx.reshape({1, seq, :auto})

    pos_idx = Nx.iota({seq}, type: :s64)
    cos = Nx.take(cos_table, pos_idx, axis: 0) |> Nx.reshape({1, seq, 1, half})
    sin = Nx.take(sin_table, pos_idx, axis: 0) |> Nx.reshape({1, seq, 1, half})

    {h, cos, sin}
  end

  @doc """
  Gathers one decode token embedding row, slices RoPE `cos`/`sin` for `pos`, and
  computes the 5D KV-cache valid mask `{1, 1, 1, 1, max_seq}` once per decode token.
  """
  defn embed_decode_prep(
         token_id,
         pos,
         embed_packed,
         embed_scales,
         embed_biases,
         cos_table,
         sin_table,
         opts \\ []
       ) do
    max_seq = opts[:max_seq]
    half = Nx.axis_size(cos_table, 1)

    tok_1d = Nx.reshape(token_id, {1})
    p = Nx.take(embed_packed, tok_1d, axis: 0)
    s = Nx.take(embed_scales, tok_1d, axis: 0)
    b = Nx.take(embed_biases, tok_1d, axis: 0)
    h = dequantize_rows(p, s, b, opts) |> Nx.reshape({1, 1, :auto})

    pos_1d = Nx.reshape(pos, {1})
    cos = Nx.take(cos_table, pos_1d, axis: 0) |> Nx.reshape({1, 1, 1, half})
    sin = Nx.take(sin_table, pos_1d, axis: 0) |> Nx.reshape({1, 1, 1, half})

    valid_mask = Nx.less_equal(Nx.iota({1, 1, 1, 1, max_seq}, axis: 4, type: :s64), pos)

    {h, cos, sin, valid_mask}
  end

  ## Prefill & Decode Transformer Layers

  defnp qwen3_prefill_body(
          h,
          k_cache,
          v_cache,
          cos,
          sin,
          {input_norm, w_qkv, q_norm, k_norm, w_o, post_norm, w_gate_up, w_down},
          opts
        ) do
    n_heads = opts[:num_attention_heads]
    n_kv_heads = opts[:num_key_value_heads]
    head_dim = opts[:head_dim]
    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim
    eps = opts[:rms_norm_eps]
    scale = opts[:attn_scale]
    g = div(n_heads, n_kv_heads)
    {_b, seq, _d} = Nx.shape(h)

    x_norm = rms_norm(h, input_norm, eps: eps)
    qkv = Quantization.matmul(x_norm, w_qkv)

    q =
      Nx.slice_along_axis(qkv, 0, q_dim, axis: -1)
      |> Nx.reshape({1, seq, n_heads, head_dim})
      |> rms_norm(q_norm, eps: eps)
      |> rope_half_split(cos, sin)

    k =
      Nx.slice_along_axis(qkv, q_dim, kv_dim, axis: -1)
      |> Nx.reshape({1, seq, n_kv_heads, head_dim})
      |> rms_norm(k_norm, eps: eps)
      |> rope_half_split(cos, sin)

    v =
      Nx.slice_along_axis(qkv, q_dim + kv_dim, kv_dim, axis: -1)
      |> Nx.reshape({1, seq, n_kv_heads, head_dim})

    k_cache_new = Nx.put_slice(k_cache, [0, 0, 0, 0], k)
    v_cache_new = Nx.put_slice(v_cache, [0, 0, 0, 0], v)

    # 5D native GQA causal FlashAttention (transposes absorbed into BSHD kernel)
    q_bhsd = Nx.transpose(q, axes: [0, 2, 1, 3])
    k_bhsd = Nx.transpose(k, axes: [0, 2, 1, 3])
    v_bhsd = Nx.transpose(v, axes: [0, 2, 1, 3])

    q5 = Nx.reshape(q_bhsd, {1, n_kv_heads, g, seq, head_dim})
    scores = Nx.multiply(Nx.dot(q5, [4], [0, 1], k_bhsd, [3], [0, 1]), scale)

    rows = Nx.iota({seq, seq}, axis: 0)
    cols = Nx.iota({seq, seq}, axis: 1)
    causal = Nx.less_equal(cols, rows)
    fill = Nx.Constants.neg_infinity(Nx.type(scores))
    masked = Nx.select(Nx.broadcast(causal, Nx.shape(scores), axes: [3, 4]), scores, fill)
    probs = softmax_last(masked)

    attn_bhsd =
      Nx.dot(probs, [4], [0, 1], v_bhsd, [2], [0, 1])
      |> Nx.reshape({1, n_heads, seq, head_dim})

    attn_out =
      attn_bhsd
      |> Nx.transpose(axes: [0, 2, 1, 3])
      |> Nx.reshape({1, seq, n_heads * head_dim})

    x1 = Quantization.matmul(attn_out, w_o) + h
    h2 = rms_norm(x1, post_norm, eps: eps)
    mlp_mid = Quantization.matmul(h2, w_gate_up) |> split_swiglu()
    h_out = Quantization.matmul(mlp_mid, w_down) + x1

    {h_out, k_cache_new, v_cache_new}
  end

  defn prefill_layer(h, k_cache, v_cache, cos, sin, layer_weights, opts \\ []) do
    qwen3_prefill_body(h, k_cache, v_cache, cos, sin, layer_weights, opts)
  end

  defnp qwen3_decode_body(
          h,
          k_cache,
          v_cache,
          pos,
          cos,
          sin,
          valid_mask,
          {input_norm, w_qkv, q_norm, k_norm, w_o, post_norm, w_gate_up, w_down},
          opts
        ) do
    n_heads = opts[:num_attention_heads]
    n_kv_heads = opts[:num_key_value_heads]
    head_dim = opts[:head_dim]
    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim
    eps = opts[:rms_norm_eps]
    scale = opts[:attn_scale]
    g = div(n_heads, n_kv_heads)

    x_norm = rms_norm(h, input_norm, eps: eps)
    qkv = Quantization.matmul(x_norm, w_qkv)

    q =
      Nx.slice_along_axis(qkv, 0, q_dim, axis: -1)
      |> Nx.reshape({1, 1, n_heads, head_dim})
      |> rms_norm(q_norm, eps: eps)
      |> rope_half_split(cos, sin)

    k =
      Nx.slice_along_axis(qkv, q_dim, kv_dim, axis: -1)
      |> Nx.reshape({1, 1, n_kv_heads, head_dim})
      |> rms_norm(k_norm, eps: eps)
      |> rope_half_split(cos, sin)

    v =
      Nx.slice_along_axis(qkv, q_dim + kv_dim, kv_dim, axis: -1)
      |> Nx.reshape({1, 1, n_kv_heads, head_dim})

    k_cache_new = Nx.put_slice(k_cache, [0, pos, 0, 0], k)
    v_cache_new = Nx.put_slice(v_cache, [0, pos, 0, 0], v)

    # 5D native GQA Split-K FlashDecode (transposes absorbed into BSHD kernel)
    q_bhsd = Nx.transpose(q, axes: [0, 2, 1, 3])
    k_bhsd = Nx.transpose(k_cache_new, axes: [0, 2, 1, 3])
    v_bhsd = Nx.transpose(v_cache_new, axes: [0, 2, 1, 3])

    q5 = Nx.reshape(q_bhsd, {1, n_kv_heads, g, 1, head_dim})
    scores = Nx.multiply(Nx.dot(q5, [4], [0, 1], k_bhsd, [3], [0, 1]), scale)

    fill = Nx.Constants.neg_infinity(Nx.type(scores))
    masked = Nx.select(Nx.broadcast(valid_mask, Nx.shape(scores)), scores, fill)
    probs = softmax_last(masked)

    attn_bhsd =
      Nx.dot(probs, [4], [0, 1], v_bhsd, [2], [0, 1])
      |> Nx.reshape({1, n_heads, 1, head_dim})

    attn_out =
      attn_bhsd
      |> Nx.transpose(axes: [0, 2, 1, 3])
      |> Nx.reshape({1, 1, n_heads * head_dim})

    x1 = Quantization.matmul(attn_out, w_o) + h
    h2 = rms_norm(x1, post_norm, eps: eps)
    mlp_mid = Quantization.matmul(h2, w_gate_up) |> split_swiglu()
    h_out = Quantization.matmul(mlp_mid, w_down) + x1

    {h_out, k_cache_new, v_cache_new}
  end

  defn decode_layer(h, k_cache, v_cache, pos, cos, sin, valid_mask, layer_weights, opts \\ []) do
    qwen3_decode_body(h, k_cache, v_cache, pos, cos, sin, valid_mask, layer_weights, opts)
  end

  defn decode_block4(
         h,
         k0,
         v0,
         k1,
         v1,
         k2,
         v2,
         k3,
         v3,
         pos,
         cos,
         sin,
         valid_mask,
         w0,
         w1,
         w2,
         w3,
         opts \\ []
       ) do
    {h1, k0_out, v0_out} = qwen3_decode_body(h, k0, v0, pos, cos, sin, valid_mask, w0, opts)
    {h2, k1_out, v1_out} = qwen3_decode_body(h1, k1, v1, pos, cos, sin, valid_mask, w1, opts)
    {h3, k2_out, v2_out} = qwen3_decode_body(h2, k2, v2, pos, cos, sin, valid_mask, w2, opts)
    {h4, k3_out, v3_out} = qwen3_decode_body(h3, k3, v3, pos, cos, sin, valid_mask, w3, opts)
    {h4, k0_out, v0_out, k1_out, v1_out, k2_out, v2_out, k3_out, v3_out}
  end

  ## Final Norm + LM Head + Parallel GPU Argmax

  @doc """
  Slices the last token hidden state (`M = 1`), applies final RMSNorm, projects
  through the 4-bit `lm_head`, and computes greedy argmax on GPU.
  """
  defn lm_head_argmax(h, final_norm, lm_head, opts \\ []) do
    {_b, seq, hidden} = Nx.shape(h)
    last_h = Nx.slice(h, [0, seq - 1, 0], [1, 1, hidden]) |> Nx.reshape({1, hidden})
    normed = rms_norm(last_h, final_norm, eps: opts[:rms_norm_eps])
    logits = Quantization.matmul(normed, lm_head) |> Nx.reshape({:auto})
    Nx.argmax(logits, axis: -1, type: :s64)
  end

  defn lm_head_decode_argmax(h, final_norm, lm_head, opts \\ []) do
    {_b, _seq, hidden} = Nx.shape(h)
    last_h = Nx.reshape(h, {1, hidden})
    normed = rms_norm(last_h, final_norm, eps: opts[:rms_norm_eps])
    logits = Quantization.matmul(normed, lm_head) |> Nx.reshape({:auto})
    Nx.argmax(logits, axis: -1, type: :s64)
  end

  ## Host Helpers: RoPE Tables, KV-Cache, Compilation, Fusion Audit & Generation

  @doc """
  Precomputes RoPE `cos`/`sin` tables of shape `{max_seq, head_dim / 2}` in `:f32`
  cast to `:bf16` on the target backend.
  """
  def build_rope_tables(cfg, max_seq, opts \\ []) do
    backend = Keyword.get(opts, :backend, {DarkFlameMaster.Backend, device: :gpu})
    half = div(cfg.head_dim, 2)

    exponents = Nx.divide(Nx.multiply(Nx.iota({half}, type: :f32), 2.0), cfg.head_dim * 1.0)
    inv_freq = Nx.pow(cfg.rope_theta * 1.0, Nx.negate(exponents))
    positions = Nx.iota({max_seq, 1}, type: :f32)
    angles = Nx.multiply(positions, Nx.reshape(inv_freq, {1, half}))

    cos_table = angles |> Nx.cos() |> Nx.as_type(:bf16) |> Nx.backend_transfer(backend)
    sin_table = angles |> Nx.sin() |> Nx.as_type(:bf16) |> Nx.backend_transfer(backend)
    {cos_table, sin_table}
  end

  @doc """
  Allocates pre-sized zeroed BSHD KV caches `{1, max_seq, n_kv_heads, head_dim}` on GPU.
  """
  def init_kv_caches(cfg, max_seq, opts \\ []) do
    backend = Keyword.get(opts, :backend, {DarkFlameMaster.Backend, device: :gpu})
    shape = {1, max_seq, cfg.num_key_value_heads, cfg.head_dim}
    zero_bin = :binary.copy(<<0, 0>>, Tuple.product(shape))

    for _ <- 1..cfg.num_hidden_layers do
      k = zero_bin |> Nx.from_binary(:bf16) |> Nx.reshape(shape) |> Nx.backend_transfer(backend)
      v = zero_bin |> Nx.from_binary(:bf16) |> Nx.reshape(shape) |> Nx.backend_transfer(backend)
      {k, v}
    end
  end

  defp layer_opts(cfg) do
    [
      num_attention_heads: cfg.num_attention_heads,
      num_key_value_heads: cfg.num_key_value_heads,
      head_dim: cfg.head_dim,
      rms_norm_eps: cfg.rms_norm_eps,
      attn_scale: 1.0 / :math.sqrt(cfg.head_dim)
    ]
  end

  defp quant_opts(cfg), do: [bits: cfg.bits, group_size: cfg.group_size]

  defp validate_block_layers!(cfg, block_layers) do
    if block_layers not in [1, 4] or rem(cfg.num_hidden_layers, block_layers) != 0 do
      raise ArgumentError,
            "block_layers must be 1 or 4 dividing num_hidden_layers (#{cfg.num_hidden_layers}), got #{inspect(block_layers)}"
    end
  end

  defp qw_template(n, k, cfg) do
    pack_factor = div(32, cfg.bits)
    packed = Nx.template({n, div(k, pack_factor)}, {:u, 32})
    scales = Nx.template({n, div(k, cfg.group_size)}, :bf16)
    biases = Nx.template({n, div(k, cfg.group_size)}, :bf16)

    Quantization.new(packed, scales, biases,
      bits: cfg.bits,
      group_size: cfg.group_size,
      mode: :affine
    )
  end

  defp layer_weight_templates(cfg) do
    h = cfg.hidden_size
    q_dim = cfg.q_dim
    kv_dim = cfg.kv_dim
    inter = cfg.intermediate_size

    {
      Nx.template({h}, :bf16),
      qw_template(q_dim + 2 * kv_dim, h, cfg),
      Nx.template({cfg.head_dim}, :bf16),
      Nx.template({cfg.head_dim}, :bf16),
      qw_template(h, q_dim, cfg),
      Nx.template({h}, :bf16),
      qw_template(2 * inter, h, cfg),
      qw_template(h, inter, cfg)
    }
  end

  @doc """
  Audits compiled graphs for `prefill_layer`, `decode_layer` (and optionally `decode_block4`),
  and `lm_head` functions using `Dynamic.build_graph/3` and `Donation.plan/1`. Raises on any
  missing fusion or missed donation.
  """
  def audit_fusions_and_donations!(cfg, max_seq, opts \\ []) do
    block_layers = Keyword.get(opts, :block_layers, 1)
    validate_block_layers!(cfg, block_layers)

    l_opts = layer_opts(cfg)
    lm_opts = [rms_norm_eps: cfg.rms_norm_eps]
    half = div(cfg.head_dim, 2)
    w_tmpl = layer_weight_templates(cfg)

    kv_tmpl =
      Nx.template({1, max_seq, cfg.num_key_value_heads, cfg.head_dim}, :bf16) |> Nx.donatable()

    # 1. Prefill layer (dynamic :seq)
    {g_pre, _} =
      Dynamic.build_graph(
        fn h, kc, vc, cos, sin, w -> prefill_layer(h, kc, vc, cos, sin, w, l_opts) end,
        [
          DarkFlameMaster.dyn({1, :seq, cfg.hidden_size}, :bf16, donatable?: true),
          kv_tmpl,
          kv_tmpl,
          DarkFlameMaster.dyn({1, :seq, 1, half}, :bf16),
          DarkFlameMaster.dyn({1, :seq, 1, half}, :bf16),
          w_tmpl
        ],
        device: :gpu
      )

    pre_summary = summarize_layer_graph(g_pre, 1)
    assert_layer_invariants!(:prefill_layer, pre_summary, 1)

    # 2. Decode layer (static s_q = 1)
    {g_dec, _} =
      Dynamic.build_graph(
        fn h, kc, vc, pos, cos, sin, mask, w ->
          decode_layer(h, kc, vc, pos, cos, sin, mask, w, l_opts)
        end,
        [
          Nx.template({1, 1, cfg.hidden_size}, :bf16) |> Nx.donatable(),
          kv_tmpl,
          kv_tmpl,
          Nx.template({}, :s64),
          Nx.template({1, 1, 1, half}, :bf16),
          Nx.template({1, 1, 1, half}, :bf16),
          Nx.template({1, 1, 1, 1, max_seq}, :u8),
          w_tmpl
        ],
        device: :gpu
      )

    dec_summary = summarize_layer_graph(g_dec, 1)
    assert_layer_invariants!(:decode_layer, dec_summary, 1)

    # 3. LM Head + GPU argmax
    norm_tmpl = Nx.template({cfg.hidden_size}, :bf16)
    lm_head_tmpl = qw_template(cfg.vocab_size, cfg.hidden_size, cfg)

    {g_lm_dec, _} =
      Dynamic.build_graph(
        fn h, fn_w, head -> lm_head_decode_argmax(h, fn_w, head, lm_opts) end,
        [Nx.template({1, 1, cfg.hidden_size}, :bf16), norm_tmpl, lm_head_tmpl],
        device: :gpu
      )

    lm_kinds = Enum.map(g_lm_dec.stages, &elem(&1, 0))

    unless :quant_matmul in lm_kinds and :arg_reduce in lm_kinds do
      raise "lm_head_decode_argmax fusion audit failed: got #{inspect(lm_kinds)}"
    end

    # 4. Optional 4-layer decode super-block
    block4_summary =
      if block_layers == 4 do
        {g_b4, _} =
          Dynamic.build_graph(
            fn h, k0, v0, k1, v1, k2, v2, k3, v3, pos, cos, sin, mask, w0, w1, w2, w3 ->
              decode_block4(
                h,
                k0,
                v0,
                k1,
                v1,
                k2,
                v2,
                k3,
                v3,
                pos,
                cos,
                sin,
                mask,
                w0,
                w1,
                w2,
                w3,
                l_opts
              )
            end,
            [
              Nx.template({1, 1, cfg.hidden_size}, :bf16) |> Nx.donatable(),
              kv_tmpl,
              kv_tmpl,
              kv_tmpl,
              kv_tmpl,
              kv_tmpl,
              kv_tmpl,
              kv_tmpl,
              kv_tmpl,
              Nx.template({}, :s64),
              Nx.template({1, 1, 1, half}, :bf16),
              Nx.template({1, 1, 1, half}, :bf16),
              Nx.template({1, 1, 1, 1, max_seq}, :u8),
              w_tmpl,
              w_tmpl,
              w_tmpl,
              w_tmpl
            ],
            device: :gpu
          )

        s4 = summarize_layer_graph(g_b4, 4)
        assert_layer_invariants!(:decode_block4, s4, 4)
        s4
      else
        nil
      end

    %{prefill: pre_summary, decode: dec_summary, decode_block4: block4_summary, lm_head: lm_kinds}
  end

  defp summarize_layer_graph(graph, n_layers) do
    counts =
      Enum.reduce(graph.stages, %{}, fn {kind, _}, acc ->
        Map.update(acc, kind, 1, &(&1 + 1))
      end)

    qmm_with_res =
      Enum.count(graph.stages, fn
        {:quant_matmul, %{residual: res}} when not is_nil(res) -> true
        _ -> false
      end)

    fa_layouts =
      for {:flash_attention, st} <- graph.stages do
        {{st.q_layout, st.k_layout, st.v_layout, st.o_layout}, st.mask_kind, st.heads,
         st.kv_heads}
      end

    plan = Donation.plan(graph)

    %{
      n_layers: n_layers,
      total_ops: length(graph.stages),
      counts: counts,
      qmm_with_res: qmm_with_res,
      fa_layouts: fa_layouts,
      donation_plan: plan,
      all_donated?: Enum.all?(plan, &(&1 >= 0))
    }
  end

  defp assert_layer_invariants!(name, summary, n_layers) do
    decode? = name != :prefill_layer

    expected_counts =
      if decode? do
        %{
          rms_norm: 2 * n_layers,
          qkv_post: 1 * n_layers,
          rope: 0,
          flash_attention: 1 * n_layers,
          quant_matmul: 4 * n_layers,
          split_elem: 1 * n_layers,
          put_slice: 0,
          view_alias: 1 * n_layers
        }
      else
        %{
          rms_norm: 2 * n_layers,
          qkv_post: 1 * n_layers,
          rope: 0,
          flash_attention: 1 * n_layers,
          quant_matmul: 4 * n_layers,
          split_elem: 1 * n_layers,
          put_slice: 0,
          slice: 0,
          view_alias: 3 * n_layers
        }
      end

    expected_total = if(decode?, do: 10 * n_layers, else: 12 * n_layers)

    for {kind, want} <- expected_counts do
      got = Map.get(summary.counts, kind, 0)

      if got != want do
        raise "#{name} fusion audit failed: expected #{want} #{inspect(kind)}, got #{got} (all: #{inspect(summary.counts)})"
      end
    end

    if summary.total_ops != expected_total do
      raise "#{name} fusion audit failed: expected #{expected_total} total ops (no stray unfused kernels), got #{summary.total_ops} (#{inspect(summary.counts)})"
    end

    if summary.qmm_with_res != 2 * n_layers do
      raise "#{name} fusion audit failed: expected #{2 * n_layers} residual-fused :quant_matmul, got #{summary.qmm_with_res}"
    end

    unless Enum.all?(summary.fa_layouts, fn {layouts, _, _, _} ->
             layouts == {:bshd, :bshd, :bshd, :bshd}
           end) do
      raise "#{name} fusion audit failed: expected {:bshd, :bshd, :bshd, :bshd} FlashAttention layout, got #{inspect(summary.fa_layouts)}"
    end

    unless summary.all_donated? do
      raise "#{name} donation audit failed: expected all outputs donated, got plan #{inspect(summary.donation_plan)}"
    end
  end

  @doc """
  Compiles all Qwen3 execution functions (`embed_prefill`, `embed_decode_prep`,
  `prefill_layer`, `decode_layer` or `decode_block4`, `lm_head_prefill`, `lm_head_decode`)
  with `device: :gpu, sync: false`.
  """
  def compile_engine(model, max_seq, opts \\ []) do
    cfg = model.config
    block_layers = Keyword.get(opts, :block_layers, 1)
    validate_block_layers!(cfg, block_layers)

    t0 = System.monotonic_time(:microsecond)

    l_opts = layer_opts(cfg)
    q_opts = quant_opts(cfg)
    half = div(cfg.head_dim, 2)
    pack_factor = div(32, cfg.bits)
    w_tmpl = layer_weight_templates(cfg)

    kv_tmpl =
      Nx.template({1, max_seq, cfg.num_key_value_heads, cfg.head_dim}, :bf16) |> Nx.donatable()

    embed_p_tmpl = Nx.template({cfg.vocab_size, div(cfg.hidden_size, pack_factor)}, {:u, 32})
    embed_s_tmpl = Nx.template({cfg.vocab_size, div(cfg.hidden_size, cfg.group_size)}, :bf16)
    embed_b_tmpl = Nx.template({cfg.vocab_size, div(cfg.hidden_size, cfg.group_size)}, :bf16)
    rope_tmpl = Nx.template({max_seq, half}, :bf16)

    compile_opts = [device: :gpu, sync: false]

    embed_prefill_fn =
      DarkFlameMaster.compile(
        fn ids, ep, es, eb, ct, st -> embed_prefill(ids, ep, es, eb, ct, st, q_opts) end,
        [
          DarkFlameMaster.dyn({:seq}, :s64),
          embed_p_tmpl,
          embed_s_tmpl,
          embed_b_tmpl,
          rope_tmpl,
          rope_tmpl
        ],
        compile_opts
      )

    decode_prep_opts = Keyword.put(q_opts, :max_seq, max_seq)

    embed_decode_prep_fn =
      DarkFlameMaster.compile(
        fn tok, pos, ep, es, eb, ct, st ->
          embed_decode_prep(tok, pos, ep, es, eb, ct, st, decode_prep_opts)
        end,
        [
          Nx.template({}, :s64),
          Nx.template({}, :s64),
          embed_p_tmpl,
          embed_s_tmpl,
          embed_b_tmpl,
          rope_tmpl,
          rope_tmpl
        ],
        compile_opts
      )

    prefill_layer_fn =
      DarkFlameMaster.compile(
        fn h, kc, vc, cos, sin, w -> prefill_layer(h, kc, vc, cos, sin, w, l_opts) end,
        [
          DarkFlameMaster.dyn({1, :seq, cfg.hidden_size}, :bf16, donatable?: true),
          kv_tmpl,
          kv_tmpl,
          DarkFlameMaster.dyn({1, :seq, 1, half}, :bf16),
          DarkFlameMaster.dyn({1, :seq, 1, half}, :bf16),
          w_tmpl
        ],
        compile_opts
      )

    decode_fn =
      if block_layers == 4 do
        DarkFlameMaster.compile(
          fn h, k0, v0, k1, v1, k2, v2, k3, v3, pos, cos, sin, mask, w0, w1, w2, w3 ->
            decode_block4(
              h,
              k0,
              v0,
              k1,
              v1,
              k2,
              v2,
              k3,
              v3,
              pos,
              cos,
              sin,
              mask,
              w0,
              w1,
              w2,
              w3,
              l_opts
            )
          end,
          [
            Nx.template({1, 1, cfg.hidden_size}, :bf16) |> Nx.donatable(),
            kv_tmpl,
            kv_tmpl,
            kv_tmpl,
            kv_tmpl,
            kv_tmpl,
            kv_tmpl,
            kv_tmpl,
            kv_tmpl,
            Nx.template({}, :s64),
            Nx.template({1, 1, 1, half}, :bf16),
            Nx.template({1, 1, 1, half}, :bf16),
            Nx.template({1, 1, 1, 1, max_seq}, :u8),
            w_tmpl,
            w_tmpl,
            w_tmpl,
            w_tmpl
          ],
          compile_opts
        )
      else
        DarkFlameMaster.compile(
          fn h, kc, vc, pos, cos, sin, mask, w ->
            decode_layer(h, kc, vc, pos, cos, sin, mask, w, l_opts)
          end,
          [
            Nx.template({1, 1, cfg.hidden_size}, :bf16) |> Nx.donatable(),
            kv_tmpl,
            kv_tmpl,
            Nx.template({}, :s64),
            Nx.template({1, 1, 1, half}, :bf16),
            Nx.template({1, 1, 1, half}, :bf16),
            Nx.template({1, 1, 1, 1, max_seq}, :u8),
            w_tmpl
          ],
          compile_opts
        )
      end

    lm_opts = [rms_norm_eps: cfg.rms_norm_eps]
    norm_tmpl = Nx.template({cfg.hidden_size}, :bf16)
    lm_head_tmpl = qw_template(cfg.vocab_size, cfg.hidden_size, cfg)

    lm_head_prefill_fn =
      DarkFlameMaster.compile(
        fn h, fn_w, head -> lm_head_argmax(h, fn_w, head, lm_opts) end,
        [DarkFlameMaster.dyn({1, :seq, cfg.hidden_size}, :bf16), norm_tmpl, lm_head_tmpl],
        compile_opts
      )

    lm_head_decode_fn =
      DarkFlameMaster.compile(
        fn h, fn_w, head -> lm_head_decode_argmax(h, fn_w, head, lm_opts) end,
        [Nx.template({1, 1, cfg.hidden_size}, :bf16), norm_tmpl, lm_head_tmpl],
        compile_opts
      )

    {cos_table, sin_table} = build_rope_tables(cfg, max_seq)

    layer_groups =
      if block_layers == 4 do
        model.layers |> Enum.chunk_every(4) |> Enum.map(&List.to_tuple/1)
      else
        model.layers
      end

    t1 = System.monotonic_time(:microsecond)

    %{
      model: model,
      max_seq: max_seq,
      block_layers: block_layers,
      layer_groups: layer_groups,
      cos_table: cos_table,
      sin_table: sin_table,
      embed_prefill_fn: embed_prefill_fn,
      embed_decode_prep_fn: embed_decode_prep_fn,
      prefill_layer_fn: prefill_layer_fn,
      decode_fn: decode_fn,
      lm_head_prefill_fn: lm_head_prefill_fn,
      lm_head_decode_fn: lm_head_decode_fn,
      compile_ms: (t1 - t0) / 1000.0
    }
  end

  @doc """
  Runs prefill for `prompt_ids` (non-empty list of integers) against `kv_caches`, returning
  `{first_token_tensor, updated_kv_caches, prompt_len}` after GPU synchronization.
  """
  def run_prefill(engine, prompt_ids, kv_caches) when is_list(prompt_ids) do
    seq = length(prompt_ids)

    if seq < 1 or seq > engine.max_seq do
      raise ArgumentError,
            "prompt_len (#{seq}) must be in 1..#{engine.max_seq}"
    end

    backend = {DarkFlameMaster.Backend, device: :gpu}
    {ep, es, eb} = engine.model.embed
    ids_gpu = Nx.tensor(prompt_ids, type: :s64) |> Nx.backend_transfer(backend)

    {h0, cos, sin} =
      engine.embed_prefill_fn.(ids_gpu, ep, es, eb, engine.cos_table, engine.sin_table)

    {h_final, new_caches_rev} =
      Enum.zip(engine.model.layers, kv_caches)
      |> Enum.reduce({h0, []}, fn {w, {kc, vc}}, {h, acc} ->
        {h_next, kc_next, vc_next} =
          engine.prefill_layer_fn.(
            Nx.donatable(h),
            Nx.donatable(kc),
            Nx.donatable(vc),
            cos,
            sin,
            w
          )

        {h_next, [{kc_next, vc_next} | acc]}
      end)

    tok = engine.lm_head_prefill_fn.(h_final, engine.model.final_norm, engine.model.lm_head)
    :ok = GPU.sync()

    {tok, Enum.reverse(new_caches_rev), seq}
  end

  @doc """
  Runs one decode step for `token_tensor` at integer position `pos` (passed as a pre-uploaded
  scalar GPU tensor `pos_gpu`), returning `{next_token_tensor, updated_kv_caches}`.
  """
  def run_decode_step(engine, token_tensor, pos_gpu, kv_caches) do
    {ep, es, eb} = engine.model.embed

    {h0, cos, sin, valid_mask} =
      engine.embed_decode_prep_fn.(
        token_tensor,
        pos_gpu,
        ep,
        es,
        eb,
        engine.cos_table,
        engine.sin_table
      )

    {h_final, new_caches} =
      if engine.block_layers == 4 do
        run_decode_block4_layers(engine, h0, kv_caches, pos_gpu, cos, sin, valid_mask)
      else
        run_decode_1layer(engine, h0, kv_caches, pos_gpu, cos, sin, valid_mask)
      end

    next_tok = engine.lm_head_decode_fn.(h_final, engine.model.final_norm, engine.model.lm_head)
    {next_tok, new_caches}
  end

  defp run_decode_1layer(engine, h0, kv_caches, pos_gpu, cos, sin, valid_mask) do
    {h_final, acc_rev} =
      Enum.zip(engine.model.layers, kv_caches)
      |> Enum.reduce({h0, []}, fn {w, {kc, vc}}, {h, acc} ->
        {h_next, kc_next, vc_next} =
          engine.decode_fn.(
            Nx.donatable(h),
            Nx.donatable(kc),
            Nx.donatable(vc),
            pos_gpu,
            cos,
            sin,
            valid_mask,
            w
          )

        {h_next, [{kc_next, vc_next} | acc]}
      end)

    {h_final, Enum.reverse(acc_rev)}
  end

  defp run_decode_block4_layers(engine, h0, kv_caches, pos_gpu, cos, sin, valid_mask) do
    cache_groups = Enum.chunk_every(kv_caches, 4)

    {h_final, acc_rev} =
      Enum.zip(engine.layer_groups, cache_groups)
      |> Enum.reduce({h0, []}, fn {{w0, w1, w2, w3}, [{k0, v0}, {k1, v1}, {k2, v2}, {k3, v3}]},
                                  {h, acc} ->
        {h_next, k0n, v0n, k1n, v1n, k2n, v2n, k3n, v3n} =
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
            pos_gpu,
            cos,
            sin,
            valid_mask,
            w0,
            w1,
            w2,
            w3
          )

        {h_next, [{k3n, v3n}, {k2n, v2n}, {k1n, v1n}, {k0n, v0n} | acc]}
      end)

    {h_final, Enum.reverse(acc_rev)}
  end

  @doc """
  Runs greedy generation for `gen_tokens` tokens (`>= 1`) following `prompt_ids`.

  Options:
    * `:sync_mode` - one of `:streaming`, `:pipelined`, or `:batch`.
      * `:streaming` reads back each generated token ID to host immediately after each step
        (0-step synchronous streaming).
      * `:pipelined` keeps 1 decode step in flight on GPU while reading back the previous token
        ID (1-step async pipelining, allowing EOS stop checks with 1-token latency).
      * `:batch` queues all decode tokens on GPU and reads back token IDs after a single
        `GPU.sync/0`.
    * `:sync_each_token` - shorthand used when `:sync_mode` is omitted: `true` (default)
      selects `:streaming`; `false` selects `:pipelined`.
  """
  def generate(engine, prompt_ids, gen_tokens, opts \\ []) do
    prompt_len = length(prompt_ids)

    if prompt_len < 1 do
      raise ArgumentError, "prompt_ids must be non-empty"
    end

    if not is_integer(gen_tokens) or gen_tokens < 1 do
      raise ArgumentError, "gen_tokens must be an integer >= 1, got #{inspect(gen_tokens)}"
    end

    decode_steps = gen_tokens - 1

    if prompt_len + decode_steps > engine.max_seq do
      raise ArgumentError,
            "prompt_len (#{prompt_len}) + decode_steps (#{decode_steps}) exceeds max_seq (#{engine.max_seq})"
    end

    sync_mode =
      case Keyword.get(opts, :sync_mode) do
        mode when mode in [:streaming, :pipelined, :batch] -> mode
        nil -> if(Keyword.get(opts, :sync_each_token, true), do: :streaming, else: :pipelined)
      end

    backend = {DarkFlameMaster.Backend, device: :gpu}
    kv_caches = init_kv_caches(engine.model.config, engine.max_seq, backend: backend)

    pos_tensors =
      if decode_steps > 0 do
        for idx <- 0..(decode_steps - 1) do
          Nx.tensor(prompt_len + idx, type: :s64) |> Nx.backend_transfer(backend)
        end
      else
        []
      end

    :ok = GPU.sync()
    t_pre_0 = System.monotonic_time(:microsecond)
    {first_tok, kv_caches, ^prompt_len} = run_prefill(engine, prompt_ids, kv_caches)
    first_id = Nx.to_number(first_tok)
    t_pre_1 = System.monotonic_time(:microsecond)
    prefill_ms = (t_pre_1 - t_pre_0) / 1000.0

    t_dec_0 = System.monotonic_time(:microsecond)

    {rev_ids, _kv_final} =
      cond do
        decode_steps == 0 ->
          {[first_id], kv_caches}

        sync_mode == :streaming ->
          Enum.reduce(pos_tensors, {[first_id], first_tok, kv_caches}, fn pos_gpu,
                                                                          {ids, tok_gpu, caches} ->
            {next_tok, next_caches} = run_decode_step(engine, tok_gpu, pos_gpu, caches)
            next_id = Nx.to_number(next_tok)
            {[next_id | ids], next_tok, next_caches}
          end)
          |> then(fn {ids, _tok, caches} -> {ids, caches} end)

        sync_mode == :pipelined ->
          # 1-step async pipelining: enqueue step t+1 before reading back token t,
          # matching mlx-lm / EMLX streaming async_eval semantics.
          [first_pos | rest_pos] = pos_tensors
          {next_tok, caches_cur} = run_decode_step(engine, first_tok, first_pos, kv_caches)

          {ids_acc, last_tok, caches_final} =
            Enum.reduce(rest_pos, {[first_id], next_tok, caches_cur}, fn pos_gpu,
                                                                         {ids, prev_tok, caches} ->
              {cur_tok, next_caches} = run_decode_step(engine, prev_tok, pos_gpu, caches)
              prev_id = Nx.to_number(prev_tok)
              {[prev_id | ids], cur_tok, next_caches}
            end)

          {[Nx.to_number(last_tok) | ids_acc], caches_final}

        true ->
          {tok_tensors_rev, _last_tok, caches_final} =
            Enum.reduce(pos_tensors, {[], first_tok, kv_caches}, fn pos_gpu,
                                                                    {toks, tok_gpu, caches} ->
              {next_tok, next_caches} = run_decode_step(engine, tok_gpu, pos_gpu, caches)
              {[next_tok | toks], next_tok, next_caches}
            end)

          :ok = GPU.sync()
          rest_rev = Enum.map(tok_tensors_rev, &Nx.to_number/1)
          {rest_rev ++ [first_id], caches_final}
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
end
