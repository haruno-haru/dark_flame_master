defmodule DarkFlameMaster.Attention do
  @moduledoc """
  Parameterized attention and QKV post-processing primitives with native Metal 4 kernels
  and pure `Nx` fallbacks.
  """

  import Nx.Defn, only: [deftransform: 2]

  alias DarkFlameMaster.CustomKernel.Builtin

  @float_types [{:bf, 16}, {:f, 16}, {:f, 32}]
  @pos_types [{:s, 32}, {:s, 64}]
  @sel_types [{:u, 32}, {:s, 32}]

  @doc """
  Fused QKV post-processing with optional strided slicing, per-head Q/K RMSNorm,
  partial rotary embeddings, interleaved output-gate splitting, and rolling KV cache append.

  ## Shapes

    * `q_in`, `k_in`, `v_in` - `{B, T, P}` (packed or separate projections) or rank-4
      `{B, T, H_q, q_head_stride}` / `{B, T, H_kv, D}` tensors of matching dtype
      (`:bf16`, `:f16`, or `:f32`)
    * `k_cache`, `v_cache` - `{B, H_kv, C, D}` (`kv_layout: :bhsd`, default) or
      `{B, C, H_kv, D}` (`kv_layout: :bshd`), donated in-place when unique

  ## Options

    * `:num_heads` - number of query heads `H_q` (inferred when `q_in` is rank-4)
    * `:rotary_dim` - rotary channels `0 <= rotary_dim <= D` (even, default `0`)
    * `:rope_theta` - rotary base `> 0.0` (default `10_000.0`)
    * `:rope_scale` - rotary position scale (default `1.0`)
    * `:traditional` - adjacent-pair RoPE when `true`, split-half when `false` (default `false`)
    * `:pos` - token start offset: non-negative integer, scalar `:s64`/`:s32` tensor, or
      1D `{1 + T}` `:s64`/`:s32` tensor `[base_pos, depth_0, ..., depth_{T-1}]` (default `0`)
    * `:token_depths` - optional 1D `{T}` `:s64`/`:s32` per-token RoPE depth offsets relative
      to `:pos` (mutually exclusive with a 1D `{1 + T}` `:pos` tensor)
    * `:q_norm`, `:k_norm` - enable per-head RMSNorm (default `true` when corresponding gamma is given, else `false`)
    * `:q_gamma`, `:k_gamma` - optional `{D}` RMSNorm weights matching `q_in.type`
    * `:eps`, `:q_eps`, `:k_eps` - non-negative RMSNorm epsilons (default `1.0e-6`)
    * `:cast_before_gamma`, `:q_cast_before_gamma`, `:k_cast_before_gamma` - round normalized
      values to input dtype before multiplying gamma (default `true`)
    * `:q_gamma_shift`, `:k_gamma_shift` - additive shift applied to gamma (default `0.0`)
    * `:round_shift` - round shifted gamma to input dtype before multiplying (default `false`)
    * `:interleaved_gate` - split interleaved `(q: D, gate: D)` per head (default `false`)
    * `:q_head_stride` - per-head element stride in `q_in` (default `2 * D` if gated else `D`)
    * `:q_off`, `:k_off`, `:v_off` - per-token starting element offsets in `q_in`/`k_in`/`v_in` (default `0`)
    * `:q_layout` - output layout for `q_out` (and `gate_out`): `:bhsd` (default) or `:bshd`
    * `:kv_layout` - cache layout for `k_cache`/`v_cache`: `:bhsd` (default) or `:bshd`

  Returns `{q_out, k_cache_out, v_cache_out}` when `:interleaved_gate` is `false`, or
  `{q_out, gate_out, k_cache_out, v_cache_out}` when `:interleaved_gate` is `true`.
  """
  deftransform qkv_post_ex(q_in, k_in, v_in, k_cache, v_cache, opts \\ []) do
    do_qkv_post_ex(q_in, k_in, v_in, k_cache, v_cache, opts)
  end

  @doc """
  General grouped-query FlashAttention (`D <= 256`, `H_q / H_kv <= 16`) supporting
  dense causal/full attention, block-sparse token-index lists, dynamic positions,
  and optional fused output gating.

  ## Shapes

    * `q` - `{B, H_q, S_q, D}` (`q_layout: :bhsd`, default) or `{B, S_q, H_q, D}` (`:bshd`)
    * `k_cache`, `v_cache` - `{B, H_kv, C, D}` (`kv_layout: :bhsd`, default) or
      `{B, C, H_kv, D}` (`:bshd`)
    * `pos` - `nil`, non-negative integer, or scalar `:s64`/`:s32` tensor giving the starting
      cache position of `q[0]`
    * `sel_idx` - `nil` for dense attention, or `{B, S_q, M_sel}` `:u32`/`:s32` tensor of
      selected key positions (`0xFFFFFFFF` or out-of-range entries are masked)

  ## Options

    * `:scale` - attention logit scale (default `D ** -0.5`)
    * `:causal` - causal upper bound `pos + sq` per query (default `true`)
    * `:q_layout` - `:bhsd` (default) or `:bshd`
    * `:kv_layout` - `:bhsd` (default) or `:bshd`
    * `:mask` - optional `{C}` or `{B, C}` `:u8` key validity mask (mutually exclusive with `sel_idx` and `:tree_mask`)
    * `:tree_mask` - optional `{S_q}` `:u32` tree ancestor bitmask (`S_q <= 32`, requires `pos != nil`, mutually exclusive with `sel_idx` and `:mask`); committed prefix keys `0..pos-1` are always visible and draft key `pos + j` is visible to query `sq` iff bit `j` of `tree_mask[sq]` is set
    * `:gate` - optional output gate matching `q.shape` (or `{B, S_q, H_q * D}` when `q_layout: :bshd`)
    * `:gate_activation` - `:sigmoid_native` (default) or `:sigmoid`
    * `:zero_on_empty` - emit `0.0` instead of `NaN` when a query has no valid keys (default `true`)
  """
  deftransform flash_gqa(q, k_cache, v_cache, pos, sel_idx \\ nil, opts \\ []) do
    do_flash_gqa(q, k_cache, v_cache, pos, sel_idx, opts)
  end

  @doc false
  def do_qkv_post_ex(
        %Nx.Tensor{} = q_in,
        %Nx.Tensor{} = k_in,
        %Nx.Tensor{} = v_in,
        %Nx.Tensor{} = k_cache,
        %Nx.Tensor{} = v_cache,
        opts
      )
      when is_list(opts) do
    opts =
      Keyword.validate!(opts,
        num_heads: nil,
        rotary_dim: 0,
        rope_theta: 10_000.0,
        rope_scale: 1.0,
        traditional: false,
        pos: 0,
        token_depths: nil,
        q_norm: nil,
        k_norm: nil,
        q_gamma: nil,
        k_gamma: nil,
        eps: 1.0e-6,
        q_eps: nil,
        k_eps: nil,
        cast_before_gamma: true,
        q_cast_before_gamma: nil,
        k_cast_before_gamma: nil,
        q_gamma_shift: 0.0,
        k_gamma_shift: 0.0,
        round_shift: false,
        interleaved_gate: false,
        q_head_stride: nil,
        q_off: 0,
        k_off: 0,
        v_off: 0,
        q_layout: :bhsd,
        kv_layout: :bhsd
      )

    dtype = q_in.type

    unless dtype in @float_types and k_in.type == dtype and v_in.type == dtype and
             k_cache.type == dtype and v_cache.type == dtype do
      raise ArgumentError,
            "Attention.qkv_post_ex/6 requires matching :bf16, :f16, or :f32 tensors"
    end

    q_layout = Keyword.fetch!(opts, :q_layout)
    kv_layout = Keyword.fetch!(opts, :kv_layout)

    unless q_layout in [:bhsd, :bshd] and kv_layout in [:bhsd, :bshd] do
      raise ArgumentError,
            "Attention.qkv_post_ex/6 :q_layout and :kv_layout must be :bhsd or :bshd"
    end

    unless tuple_size(k_cache.shape) == 4 and v_cache.shape == k_cache.shape do
      raise ArgumentError,
            "Attention.qkv_post_ex/6 requires matching rank-4 k_cache and v_cache, got #{inspect(k_cache.shape)} and #{inspect(v_cache.shape)}"
    end

    {b, h_kv, cap, d} =
      case kv_layout do
        :bhsd ->
          k_cache.shape

        :bshd ->
          {elem(k_cache.shape, 0), elem(k_cache.shape, 2), elem(k_cache.shape, 1),
           elem(k_cache.shape, 3)}
      end

    if b <= 0 or h_kv <= 0 or cap <= 0 or d <= 0 or d > 512 do
      raise ArgumentError,
            "Attention.qkv_post_ex/6 invalid cache dimensions B=#{b}, H_kv=#{h_kv}, C=#{cap}, D=#{d}"
    end

    has_gate? = Keyword.fetch!(opts, :interleaved_gate)

    unless is_boolean(has_gate?) do
      raise ArgumentError, "Attention.qkv_post_ex/6 :interleaved_gate must be a boolean"
    end

    min_q_hs = if has_gate?, do: 2 * d, else: d
    q_head_stride = Keyword.get(opts, :q_head_stride) || min_q_hs

    unless is_integer(q_head_stride) and q_head_stride >= min_q_hs do
      raise ArgumentError,
            "Attention.qkv_post_ex/6 :q_head_stride must be >= #{min_q_hs}, got #{inspect(q_head_stride)}"
    end

    {b_q, t, h_q, q_tok_stride} =
      parse_q_input_shape!(q_in.shape, Keyword.get(opts, :num_heads), q_head_stride)

    if b_q != b or t <= 0 do
      raise ArgumentError,
            "Attention.qkv_post_ex/6 q_in batch/seq mismatch with cache batch #{b}, got #{inspect(q_in.shape)}"
    end

    k_tok_stride = parse_kv_input_shape!(k_in.shape, b, t, h_kv, d, :k_in)
    v_tok_stride = parse_kv_input_shape!(v_in.shape, b, t, h_kv, d, :v_in)

    q_off = Keyword.fetch!(opts, :q_off)
    k_off = Keyword.fetch!(opts, :k_off)
    v_off = Keyword.fetch!(opts, :v_off)

    unless is_integer(q_off) and q_off >= 0 and q_off + h_q * q_head_stride <= q_tok_stride and
             is_integer(k_off) and k_off >= 0 and k_off + h_kv * d <= k_tok_stride and
             is_integer(v_off) and v_off >= 0 and v_off + h_kv * d <= v_tok_stride do
      raise ArgumentError,
            "Attention.qkv_post_ex/6 offsets out of bounds for projection strides"
    end

    rotary_dim = Keyword.fetch!(opts, :rotary_dim)
    rope_theta = Keyword.fetch!(opts, :rope_theta)
    rope_scale = Keyword.fetch!(opts, :rope_scale)
    traditional? = Keyword.fetch!(opts, :traditional)

    unless is_integer(rotary_dim) and rotary_dim >= 0 and rotary_dim <= d and
             rem(rotary_dim, 2) == 0 do
      raise ArgumentError,
            "Attention.qkv_post_ex/6 :rotary_dim must be an even integer in 0..#{d}, got #{inspect(rotary_dim)}"
    end

    unless is_number(rope_theta) and rope_theta > 0 and is_number(rope_scale) and
             is_boolean(traditional?) do
      raise ArgumentError,
            "Attention.qkv_post_ex/6 invalid RoPE parameters theta=#{inspect(rope_theta)}, scale=#{inspect(rope_scale)}"
    end

    q_gamma = Keyword.fetch!(opts, :q_gamma)
    k_gamma = Keyword.fetch!(opts, :k_gamma)

    q_norm? =
      case Keyword.fetch!(opts, :q_norm) do
        nil ->
          q_gamma != nil

        val when is_boolean(val) ->
          val

        other ->
          raise ArgumentError,
                "Attention.qkv_post_ex/6 :q_norm must be boolean, got #{inspect(other)}"
      end

    k_norm? =
      case Keyword.fetch!(opts, :k_norm) do
        nil ->
          k_gamma != nil

        val when is_boolean(val) ->
          val

        other ->
          raise ArgumentError,
                "Attention.qkv_post_ex/6 :k_norm must be boolean, got #{inspect(other)}"
      end

    if q_gamma != nil do
      unless q_norm? and match?(%Nx.Tensor{}, q_gamma) and q_gamma.shape == {d} and
               q_gamma.type == dtype do
        raise ArgumentError,
              "Attention.qkv_post_ex/6 :q_gamma must be {#{d}} #{inspect(dtype)} with :q_norm enabled"
      end
    end

    if k_gamma != nil do
      unless k_norm? and match?(%Nx.Tensor{}, k_gamma) and k_gamma.shape == {d} and
               k_gamma.type == dtype do
        raise ArgumentError,
              "Attention.qkv_post_ex/6 :k_gamma must be {#{d}} #{inspect(dtype)} with :k_norm enabled"
      end
    end

    eps_default = Keyword.fetch!(opts, :eps)
    q_eps = (Keyword.get(opts, :q_eps) || eps_default) * 1.0
    k_eps = (Keyword.get(opts, :k_eps) || eps_default) * 1.0
    cbg_default = Keyword.fetch!(opts, :cast_before_gamma)

    q_cbg? =
      if(is_nil(Keyword.get(opts, :q_cast_before_gamma)),
        do: cbg_default,
        else: Keyword.get(opts, :q_cast_before_gamma)
      ) and q_gamma != nil and dtype in [{:bf, 16}, {:f, 16}]

    k_cbg? =
      if(is_nil(Keyword.get(opts, :k_cast_before_gamma)),
        do: cbg_default,
        else: Keyword.get(opts, :k_cast_before_gamma)
      ) and k_gamma != nil and dtype in [{:bf, 16}, {:f, 16}]

    q_gshift = Keyword.fetch!(opts, :q_gamma_shift) * 1.0
    k_gshift = Keyword.fetch!(opts, :k_gamma_shift) * 1.0
    round_shift? = Keyword.fetch!(opts, :round_shift)

    unless q_eps >= 0.0 and k_eps >= 0.0 and is_boolean(round_shift?) do
      raise ArgumentError, "Attention.qkv_post_ex/6 invalid norm options"
    end

    probe_tracing? =
      match?(%Nx.Defn.Expr{}, q_in.data) and
        Process.get(:dfm_dynamic_probe_tracing, false) == true

    {pos_static, pos_tensor, pos_tree_depths?} =
      parse_pos_and_depths_opt!(
        Keyword.fetch!(opts, :pos),
        Keyword.fetch!(opts, :token_depths),
        cap,
        t,
        :qkv_post_ex,
        probe_tracing?
      )

    args =
      [q_in, k_in, v_in, k_cache, v_cache] ++
        if(q_gamma != nil, do: [q_gamma], else: []) ++
        if(k_gamma != nil, do: [k_gamma], else: []) ++
        if(pos_tensor != nil, do: [pos_tensor], else: [])

    q_out_shape = if q_layout == :bshd, do: {b, t, h_q, d}, else: {b, h_q, t, d}
    q_tmpl = Nx.template(q_out_shape, dtype)
    k_tmpl = Nx.to_template(k_cache)
    v_tmpl = Nx.to_template(v_cache)

    {out_tmpl, in_place} =
      if has_gate? do
        {{q_tmpl, q_tmpl, k_tmpl, v_tmpl}, [{2, 3, :strict}, {3, 4, :strict}]}
      else
        {{q_tmpl, k_tmpl, v_tmpl}, [{1, 3, :strict}, {2, 4, :strict}]}
      end

    attrs = %{
      h_q: h_q,
      h_kv: h_kv,
      d: d,
      rotary_dim: rotary_dim,
      rope_theta: rope_theta * 1.0,
      rope_scale: rope_scale * 1.0,
      traditional?: traditional?,
      pos_static: pos_static,
      has_pos_buf?: pos_tensor != nil,
      pos_tree_depths?: pos_tree_depths?,
      q_tok_stride: q_tok_stride,
      q_off: q_off,
      q_head_stride: q_head_stride,
      k_tok_stride: k_tok_stride,
      k_off: k_off,
      v_tok_stride: v_tok_stride,
      v_off: v_off,
      q_norm?: q_norm?,
      k_norm?: k_norm?,
      has_q_gamma?: q_gamma != nil,
      has_k_gamma?: k_gamma != nil,
      q_cbg?: q_cbg?,
      k_cbg?: k_cbg?,
      q_eps: q_eps,
      k_eps: k_eps,
      q_gamma_shift: q_gshift,
      k_gamma_shift: k_gshift,
      round_shift?: round_shift?,
      has_gate?: has_gate?,
      q_bshd?: q_layout == :bshd,
      kv_bshd?: kv_layout == :bshd
    }

    fallback = build_qkv_post_ex_fallback(attrs)

    Builtin.invoke(
      :qkv_post_ex,
      args,
      out_tmpl,
      attrs,
      fallback: fallback,
      in_place: in_place
    )
  end

  @doc false
  def do_flash_gqa(
        %Nx.Tensor{} = q,
        %Nx.Tensor{} = k_cache,
        %Nx.Tensor{} = v_cache,
        pos,
        sel_idx,
        opts
      )
      when is_list(opts) do
    opts =
      Keyword.validate!(opts,
        scale: nil,
        causal: true,
        q_layout: :bhsd,
        kv_layout: :bhsd,
        mask: nil,
        tree_mask: nil,
        gate: nil,
        gate_activation: :sigmoid_native,
        zero_on_empty: true
      )

    dtype = q.type
    q_layout = Keyword.fetch!(opts, :q_layout)
    kv_layout = Keyword.fetch!(opts, :kv_layout)
    causal? = Keyword.fetch!(opts, :causal)
    mask = Keyword.fetch!(opts, :mask)
    tree_mask = Keyword.fetch!(opts, :tree_mask)
    gate = Keyword.fetch!(opts, :gate)
    gate_act = Keyword.fetch!(opts, :gate_activation)
    zero_on_empty? = Keyword.fetch!(opts, :zero_on_empty)

    unless dtype in @float_types and k_cache.type == dtype and v_cache.type == dtype do
      raise ArgumentError,
            "Attention.flash_gqa/6 requires matching :bf16, :f16, or :f32 q/k_cache/v_cache"
    end

    unless q_layout in [:bhsd, :bshd] and kv_layout in [:bhsd, :bshd] and
             is_boolean(causal?) and is_boolean(zero_on_empty?) and
             gate_act in [:sigmoid_native, :sigmoid] do
      raise ArgumentError, "Attention.flash_gqa/6 invalid layout or boolean/gate options"
    end

    unless tuple_size(q.shape) == 4 and tuple_size(k_cache.shape) == 4 and
             v_cache.shape == k_cache.shape do
      raise ArgumentError,
            "Attention.flash_gqa/6 requires rank-4 q, k_cache, and matching v_cache"
    end

    {b, h_q, s_q, d} =
      case q_layout do
        :bhsd -> q.shape
        :bshd -> {elem(q.shape, 0), elem(q.shape, 2), elem(q.shape, 1), elem(q.shape, 3)}
      end

    {b_kv, h_kv, cap, d_kv} =
      case kv_layout do
        :bhsd ->
          k_cache.shape

        :bshd ->
          {elem(k_cache.shape, 0), elem(k_cache.shape, 2), elem(k_cache.shape, 1),
           elem(k_cache.shape, 3)}
      end

    if b != b_kv or d != d_kv or b <= 0 or h_q <= 0 or h_kv <= 0 or s_q <= 0 or cap <= 0 or
         d <= 0 or d > 256 or rem(h_q, h_kv) != 0 or div(h_q, h_kv) > 16 do
      raise ArgumentError,
            "Attention.flash_gqa/6 invalid dimensions B=#{b}, H_q=#{h_q}, H_kv=#{h_kv}, S_q=#{s_q}, C=#{cap}, D=#{d}"
    end

    scale = (Keyword.get(opts, :scale) || :math.pow(d * 1.0, -0.5)) * 1.0

    if (sel_idx != nil and mask != nil) or (tree_mask != nil and (sel_idx != nil or mask != nil)) do
      raise ArgumentError,
            "Attention.flash_gqa/6 cannot specify both sel_idx, :mask, or :tree_mask together"
    end

    if sel_idx != nil do
      unless match?(%Nx.Tensor{}, sel_idx) and sel_idx.type in @sel_types and
               tuple_size(sel_idx.shape) == 3 and
               elem(sel_idx.shape, 0) == b and elem(sel_idx.shape, 1) == s_q and
               elem(sel_idx.shape, 2) > 0 do
        raise ArgumentError,
              "Attention.flash_gqa/6 sel_idx must be {#{b}, #{s_q}, M_sel} :u32/:s32, got #{inspect(sel_idx.shape)} #{inspect(sel_idx.type)}"
      end
    end

    mask_batched? =
      if mask != nil do
        unless match?(%Nx.Tensor{}, mask) and mask.type == {:u, 8} and
                 mask.shape in [{cap}, {b, cap}] do
          raise ArgumentError,
                "Attention.flash_gqa/6 :mask must be {#{cap}} or {#{b}, #{cap}} :u8"
        end

        tuple_size(mask.shape) == 2
      else
        false
      end

    gate_tensor =
      if gate != nil do
        cond do
          match?(%Nx.Tensor{}, gate) and gate.type == dtype and gate.shape == q.shape ->
            gate

          q_layout == :bshd and match?(%Nx.Tensor{}, gate) and gate.type == dtype and
              gate.shape == {b, s_q, h_q * d} ->
            Nx.reshape(gate, q.shape)

          true ->
            raise ArgumentError,
                  "Attention.flash_gqa/6 :gate must match q shape #{inspect(q.shape)} and type #{inspect(dtype)}"
        end
      else
        nil
      end

    {pos_static, pos_tensor, has_vis_pos?} = parse_flash_pos!(pos)

    if tree_mask != nil do
      unless (pos_tensor != nil or has_vis_pos?) and s_q <= 32 and
               match?(%Nx.Tensor{shape: {^s_q}, type: {:u, 32}}, tree_mask) do
        raise ArgumentError,
              "Attention.flash_gqa/6 :tree_mask requires non-nil pos, S_q <= 32, and {#{s_q}} :u32 tensor, got S_q=#{s_q}, pos=#{inspect(pos)}, tree_mask=#{inspect(tree_mask)}"
      end
    end

    args =
      [q, k_cache, v_cache] ++
        if(pos_tensor != nil, do: [pos_tensor], else: []) ++
        if(sel_idx != nil, do: [sel_idx], else: []) ++
        if(mask != nil, do: [mask], else: []) ++
        if(tree_mask != nil, do: [tree_mask], else: []) ++
        if(gate_tensor != nil, do: [gate_tensor], else: [])

    attrs = %{
      h_q: h_q,
      h_kv: h_kv,
      d: d,
      scale: scale,
      q_bshd?: q_layout == :bshd,
      kv_bshd?: kv_layout == :bshd,
      causal?: causal?,
      pos_static: pos_static,
      has_pos_buf?: pos_tensor != nil,
      has_vis_pos?: has_vis_pos?,
      sparse?: sel_idx != nil,
      has_mask?: mask != nil,
      mask_batched?: mask_batched?,
      tree_mask?: tree_mask != nil,
      has_gate?: gate_tensor != nil,
      gate_native?: gate_tensor != nil and gate_act == :sigmoid_native,
      zero_on_empty?: zero_on_empty?
    }

    out_tmpl = Nx.to_template(q)
    fallback = build_flash_gqa_fallback(attrs)

    Builtin.invoke(
      :flash_gqa,
      args,
      out_tmpl,
      attrs,
      fallback: fallback
    )
  end

  @doc """
  Appends raw indexer keys into a rolling raw cache and updates the corresponding
  block-compressed key cache (`mean` over `compress_ratio` rows, optional `RMSNorm`,
  and optional partial RoPE at block-start positions `pos + t - (compress_ratio - 1)`).

  Returns `{raw_cache_out, block_cache_out}` with strict in-place donation of both caches.
  """
  deftransform key_compress_append(raw_k, raw_cache, block_cache, pos, opts \\ []) do
    do_key_compress_append(raw_k, raw_cache, block_cache, pos, opts)
  end

  @doc false
  def do_key_compress_append(raw_k, raw_cache, block_cache, pos, opts)
      when is_list(opts) do
    unless match?(%Nx.Tensor{}, raw_k) and match?(%Nx.Tensor{}, raw_cache) and
             match?(%Nx.Tensor{}, block_cache) do
      raise ArgumentError,
            "Attention.key_compress_append/5 requires tensor raw_k, raw_cache, and block_cache"
    end

    dtype = raw_k.type

    unless dtype in @float_types and raw_cache.type == dtype and block_cache.type == dtype do
      raise ArgumentError,
            "Attention.key_compress_append/5 requires matching :bf16/:f16/:f32 inputs, got #{inspect({dtype, raw_cache.type, block_cache.type})}"
    end

    unless tuple_size(raw_cache.shape) == 3 and block_cache.shape == raw_cache.shape do
      raise ArgumentError,
            "Attention.key_compress_append/5 requires matching rank-3 {B, C, D} caches, got #{inspect({raw_cache.shape, block_cache.shape})}"
    end

    {b, cap, d} = raw_cache.shape

    unless d >= 1 and d <= 512 and cap >= 1 do
      raise ArgumentError,
            "Attention.key_compress_append/5 requires 1 <= D <= 512 and C >= 1, got D=#{d}, C=#{cap}"
    end

    opts =
      Keyword.validate!(opts,
        raw_off: 0,
        compress_ratio: 4,
        rotary_dim: 0,
        rope_theta: 10_000.0,
        rope_scale: 1.0,
        traditional: false,
        k_gamma: nil,
        k_norm: nil,
        eps: 1.0e-6,
        cast_before_gamma: true,
        gamma_shift: 0.0,
        round_shift: false,
        token_depths: nil
      )

    raw_off = Keyword.fetch!(opts, :raw_off)

    unless is_integer(raw_off) and raw_off >= 0 do
      raise ArgumentError,
            "Attention.key_compress_append/5 :raw_off must be a non-negative integer"
    end

    {t, raw_tok_stride} = parse_key_compress_raw_shape!(raw_k.shape, b, d, raw_off)

    compress_ratio = Keyword.fetch!(opts, :compress_ratio)

    unless is_integer(compress_ratio) and compress_ratio >= 1 and compress_ratio <= 64 do
      raise ArgumentError,
            "Attention.key_compress_append/5 :compress_ratio must be in 1..64, got #{inspect(compress_ratio)}"
    end

    rotary_dim = Keyword.fetch!(opts, :rotary_dim)

    unless is_integer(rotary_dim) and rotary_dim >= 0 and rotary_dim <= d and
             rem(rotary_dim, 2) == 0 do
      raise ArgumentError,
            "Attention.key_compress_append/5 :rotary_dim must be even in 0..#{d}, got #{inspect(rotary_dim)}"
    end

    rope_theta = Keyword.fetch!(opts, :rope_theta)
    rope_scale = Keyword.fetch!(opts, :rope_scale)
    traditional? = Keyword.fetch!(opts, :traditional)

    unless is_number(rope_theta) and rope_theta > 0 and is_number(rope_scale) and
             is_boolean(traditional?) do
      raise ArgumentError, "Attention.key_compress_append/5 invalid RoPE options"
    end

    k_gamma = Keyword.fetch!(opts, :k_gamma)

    k_norm? =
      if is_nil(Keyword.fetch!(opts, :k_norm)),
        do: k_gamma != nil,
        else: Keyword.fetch!(opts, :k_norm)

    eps = Keyword.fetch!(opts, :eps)
    cbg? = Keyword.fetch!(opts, :cast_before_gamma)
    gamma_shift = Keyword.fetch!(opts, :gamma_shift)
    round_shift? = Keyword.fetch!(opts, :round_shift)

    if k_gamma != nil do
      unless k_norm? and match?(%Nx.Tensor{shape: {^d}, type: ^dtype}, k_gamma) do
        raise ArgumentError,
              "Attention.key_compress_append/5 :k_gamma must be {#{d}} #{inspect(dtype)} with :k_norm true"
      end
    end

    unless is_boolean(k_norm?) and is_number(eps) and eps >= 0 and is_boolean(cbg?) and
             is_number(gamma_shift) and is_boolean(round_shift?) do
      raise ArgumentError, "Attention.key_compress_append/5 invalid norm options"
    end

    probe_tracing? =
      match?(%Nx.Defn.Expr{}, raw_k.data) and
        Process.get(:dfm_dynamic_probe_tracing, false) == true

    {pos_static, pos_tensor, pos_tree_depths?} =
      parse_pos_and_depths_opt!(
        pos,
        Keyword.fetch!(opts, :token_depths),
        cap,
        t,
        :key_compress_append,
        probe_tracing?
      )

    args =
      [raw_k, raw_cache, block_cache] ++
        if(k_gamma != nil, do: [k_gamma], else: []) ++
        if(pos_tensor != nil, do: [pos_tensor], else: [])

    attrs = %{
      d: d,
      compress_ratio: compress_ratio,
      rotary_dim: rotary_dim,
      rope_theta: rope_theta * 1.0,
      rope_scale: rope_scale * 1.0,
      traditional?: traditional?,
      pos_static: pos_static,
      has_pos_buf?: pos_tensor != nil,
      pos_tree_depths?: pos_tree_depths?,
      raw_tok_stride: raw_tok_stride,
      raw_off: raw_off,
      k_norm?: k_norm?,
      has_k_gamma?: k_gamma != nil,
      cbg?: cbg? and k_gamma != nil,
      eps: eps * 1.0,
      gamma_shift: gamma_shift * 1.0,
      round_shift?: round_shift?
    }

    out_tmpl = {Nx.to_template(raw_cache), Nx.to_template(block_cache)}
    fallback = build_key_compress_append_fallback(attrs)

    Builtin.invoke(
      :key_compress_append,
      args,
      out_tmpl,
      attrs,
      in_place: [{0, 1, :strict}, {1, 2, :strict}],
      fallback: fallback
    )
  end

  @doc """
  Scores compressed key blocks using `sum_h relu(q_h . k_blk) / sqrt(D_idx)` (after optional
  `RMSNorm` and partial RoPE on `q_idx_raw`), selects the top `block_topk` complete blocks
  with deterministic smallest-index tie-breaking in ascending block order, and expands them
  plus the query's own partial tail block into a `:u32` token index table of shape
  `{B, T, (block_topk + 1) * compress_ratio}` (with `0xFFFFFFFF` sentinels for masked slots).
  """
  deftransform block_sparse_select(q_idx_raw, q_gamma, block_cache, pos, opts \\ []) do
    do_block_sparse_select(q_idx_raw, q_gamma, block_cache, pos, opts)
  end

  @doc false
  def do_block_sparse_select(q_idx_raw, q_gamma, block_cache, pos, opts)
      when is_list(opts) do
    unless match?(%Nx.Tensor{}, q_idx_raw) and match?(%Nx.Tensor{}, block_cache) do
      raise ArgumentError,
            "Attention.block_sparse_select/5 requires tensor q_idx_raw and block_cache"
    end

    dtype = q_idx_raw.type

    unless dtype in @float_types and block_cache.type == dtype do
      raise ArgumentError,
            "Attention.block_sparse_select/5 requires matching :bf16/:f16/:f32 inputs, got #{inspect({dtype, block_cache.type})}"
    end

    unless tuple_size(block_cache.shape) == 3 do
      raise ArgumentError,
            "Attention.block_sparse_select/5 requires rank-3 {B, C, D_idx} block_cache, got #{inspect(block_cache.shape)}"
    end

    {b, cap, d_idx} = block_cache.shape

    unless d_idx >= 1 and d_idx <= 256 do
      raise ArgumentError,
            "Attention.block_sparse_select/5 requires 1 <= D_idx <= 256, got #{d_idx}"
    end

    opts =
      Keyword.validate!(opts,
        num_heads: nil,
        q_off: 0,
        compress_ratio: 4,
        block_topk: nil,
        budget: nil,
        rotary_dim: 0,
        rope_theta: 10_000.0,
        rope_scale: 1.0,
        traditional: false,
        q_norm: nil,
        eps: 1.0e-6,
        cast_before_gamma: true,
        gamma_shift: 0.0,
        round_shift: false
      )

    num_heads = Keyword.fetch!(opts, :num_heads)
    q_off = Keyword.fetch!(opts, :q_off)

    unless is_integer(q_off) and q_off >= 0 do
      raise ArgumentError, "Attention.block_sparse_select/5 :q_off must be a non-negative integer"
    end

    {t, h_idx, q_tok_stride} =
      parse_block_sparse_q_shape!(q_idx_raw.shape, b, d_idx, num_heads, q_off)

    unless h_idx >= 1 and h_idx <= 16 do
      raise ArgumentError,
            "Attention.block_sparse_select/5 requires 1 <= H_idx <= 16, got #{h_idx}"
    end

    compress_ratio = Keyword.fetch!(opts, :compress_ratio)

    unless is_integer(compress_ratio) and compress_ratio >= 1 and compress_ratio <= 64 and
             cap >= compress_ratio do
      raise ArgumentError,
            "Attention.block_sparse_select/5 requires 1 <= :compress_ratio <= 64 and C >= compress_ratio"
    end

    block_topk =
      case Keyword.fetch!(opts, :block_topk) do
        nil -> raise KeyError, key: :block_topk, term: opts
        val -> val
      end

    unless is_integer(block_topk) and block_topk >= 1 and
             (block_topk + 1) * compress_ratio <= 0xFFFFFFFF do
      raise ArgumentError,
            "Attention.block_sparse_select/5 requires positive integer :block_topk, got #{inspect(block_topk)}"
    end

    budget =
      case Keyword.fetch!(opts, :budget) do
        nil -> block_topk * compress_ratio
        val -> val
      end

    unless is_integer(budget) and budget >= 0 do
      raise ArgumentError,
            "Attention.block_sparse_select/5 :budget must be a non-negative integer, got #{inspect(budget)}"
    end

    rotary_dim = Keyword.fetch!(opts, :rotary_dim)

    unless is_integer(rotary_dim) and rotary_dim >= 0 and rotary_dim <= d_idx and
             rem(rotary_dim, 2) == 0 do
      raise ArgumentError,
            "Attention.block_sparse_select/5 :rotary_dim must be even in 0..#{d_idx}, got #{inspect(rotary_dim)}"
    end

    rope_theta = Keyword.fetch!(opts, :rope_theta)
    rope_scale = Keyword.fetch!(opts, :rope_scale)
    traditional? = Keyword.fetch!(opts, :traditional)

    unless is_number(rope_theta) and rope_theta > 0 and is_number(rope_scale) and
             is_boolean(traditional?) do
      raise ArgumentError, "Attention.block_sparse_select/5 invalid RoPE options"
    end

    q_norm? =
      if is_nil(Keyword.fetch!(opts, :q_norm)),
        do: q_gamma != nil,
        else: Keyword.fetch!(opts, :q_norm)

    eps = Keyword.fetch!(opts, :eps)
    cbg? = Keyword.fetch!(opts, :cast_before_gamma)
    gamma_shift = Keyword.fetch!(opts, :gamma_shift)
    round_shift? = Keyword.fetch!(opts, :round_shift)

    if q_gamma != nil do
      unless q_norm? and match?(%Nx.Tensor{shape: {^d_idx}, type: ^dtype}, q_gamma) do
        raise ArgumentError,
              "Attention.block_sparse_select/5 q_gamma must be {#{d_idx}} #{inspect(dtype)} with :q_norm true"
      end
    end

    unless is_boolean(q_norm?) and is_number(eps) and eps >= 0 and is_boolean(cbg?) and
             is_number(gamma_shift) and is_boolean(round_shift?) do
      raise ArgumentError, "Attention.block_sparse_select/5 invalid norm options"
    end

    {pos_static, pos_tensor} = parse_select_pos!(pos)

    args =
      [q_idx_raw, block_cache] ++
        if(q_gamma != nil, do: [q_gamma], else: []) ++
        if(pos_tensor != nil, do: [pos_tensor], else: [])

    sel_len = (block_topk + 1) * compress_ratio

    attrs = %{
      h_idx: h_idx,
      d_idx: d_idx,
      compress_ratio: compress_ratio,
      block_topk: block_topk,
      budget: budget,
      rotary_dim: rotary_dim,
      rope_theta: rope_theta * 1.0,
      rope_scale: rope_scale * 1.0,
      traditional?: traditional?,
      pos_static: pos_static,
      has_pos_buf?: pos_tensor != nil,
      q_tok_stride: q_tok_stride,
      q_off: q_off,
      q_norm?: q_norm?,
      has_q_gamma?: q_gamma != nil,
      cbg?: cbg? and q_gamma != nil,
      eps: eps * 1.0,
      gamma_shift: gamma_shift * 1.0,
      round_shift?: round_shift?
    }

    out_tmpl = Nx.template({b, t, sel_len}, :u32)
    fallback = build_block_sparse_select_fallback(attrs)

    Builtin.invoke(
      :block_sparse_select,
      args,
      out_tmpl,
      attrs,
      fallback: fallback
    )
  end

  @doc """
  Compacts an accepted speculative tree branch `path_indices[0..accept_len-1]` in place inside
  `k_cache` (and optional `v_cache`) starting at `base_pos`:
  `cache[b, base_pos + j, h, d] = cache[b, base_pos + path[j], h, d]` for `0 <= j < accept_len`.

  All moved source entries are buffered before writing any destination slot so arbitrary index
  permutations (non-monotonic, reversing, or overlapping) are alias-safe without temporary
  global buffer allocations. Out-of-bounds `base_pos`, `path_indices[j]`, or `base_pos + j`
  entries safely no-op.

  Supports rank-4 `{B, H_kv, C, D}` (`:bhsd`, default) or `{B, C, H_kv, D}` (`:bshd`) caches,
  and rank-3 `{B, C, D}` caches (for single-tensor raw key caches with `v_cache = nil`).
  Returns `{k_cache_out, v_cache_out}` when `v_cache` is a tensor, or `k_cache_out` when `v_cache` is `nil`.

  ## Options

    * `:kv_layout` - `:bhsd` (default) or `:bshd` for rank-4 caches
  """
  deftransform compact_kv_path(k_cache, v_cache, base_pos, path_indices, accept_len, opts \\ []) do
    do_compact_kv_path(k_cache, v_cache, base_pos, path_indices, accept_len, opts)
  end

  @doc false
  def do_compact_kv_path(k_cache, v_cache, base_pos, path_indices, accept_len, opts)
      when is_list(opts) do
    unless match?(%Nx.Tensor{}, k_cache) and match?(%Nx.Tensor{}, path_indices) do
      raise ArgumentError,
            "Attention.compact_kv_path/6 requires tensor k_cache and path_indices"
    end

    dtype = k_cache.type

    unless dtype in @float_types do
      raise ArgumentError,
            "Attention.compact_kv_path/6 requires :bf16, :f16, or :f32 k_cache, got #{inspect(dtype)}"
    end

    has_v? = v_cache != nil

    if has_v? do
      unless match?(%Nx.Tensor{}, v_cache) and v_cache.type == dtype and
               v_cache.shape == k_cache.shape do
        raise ArgumentError,
              "Attention.compact_kv_path/6 v_cache must be nil or match k_cache shape #{inspect(k_cache.shape)} and type #{inspect(dtype)}"
      end
    end

    opts = Keyword.validate!(opts, kv_layout: :bhsd)
    kv_layout = Keyword.fetch!(opts, :kv_layout)

    unless kv_layout in [:bhsd, :bshd] do
      raise ArgumentError,
            "Attention.compact_kv_path/6 :kv_layout must be :bhsd or :bshd, got #{inspect(kv_layout)}"
    end

    {kv_bshd?, seq_axis} =
      case k_cache.shape do
        {_b, _s1, _s2, _d} ->
          if kv_layout == :bshd, do: {true, 1}, else: {false, 2}

        {_b, _cap, _d} ->
          {true, 1}

        other ->
          raise ArgumentError,
                "Attention.compact_kv_path/6 requires rank-3 or rank-4 k_cache, got #{inspect(other)}"
      end

    unless path_indices.type in [{:s, 32}, {:u, 32}, {:s, 64}] and
             tuple_size(path_indices.shape) == 1 do
      raise ArgumentError,
            "Attention.compact_kv_path/6 path_indices must be 1D :s32/:u32/:s64 tensor, got #{inspect({path_indices.shape, path_indices.type})}"
    end

    {max_tree} = path_indices.shape

    unless is_integer(max_tree) and max_tree >= 1 and max_tree <= 32 do
      raise ArgumentError,
            "Attention.compact_kv_path/6 requires 1 <= max_tree <= 32, got #{inspect(max_tree)}"
    end

    {pos_static, pos_tensor} = parse_compact_scalar!(base_pos, :base_pos)
    {accept_static, len_tensor} = parse_compact_accept_len!(accept_len, max_tree)

    args =
      [k_cache] ++
        if(has_v?, do: [v_cache], else: []) ++
        [path_indices] ++
        if(pos_tensor != nil, do: [pos_tensor], else: []) ++
        if(len_tensor != nil, do: [len_tensor], else: [])

    attrs = %{
      kv_bshd?: kv_bshd?,
      seq_axis: seq_axis,
      has_v?: has_v?,
      pos_static: pos_static,
      has_pos_buf?: pos_tensor != nil,
      accept_static: accept_static,
      has_len_buf?: len_tensor != nil
    }

    {out_tmpl, in_place} =
      if has_v? do
        {{Nx.to_template(k_cache), Nx.to_template(v_cache)}, [{0, 0, :strict}, {1, 1, :strict}]}
      else
        {Nx.to_template(k_cache), [{0, 0, :strict}]}
      end

    fallback = build_compact_kv_path_fallback(attrs)

    Builtin.invoke(
      :kv_compact_path,
      args,
      out_tmpl,
      attrs,
      in_place: in_place,
      fallback: fallback
    )
  end

  ## Argument Validation Helpers

  defp parse_q_input_shape!({b, t, p}, num_heads, q_head_stride) do
    unless is_integer(num_heads) and num_heads > 0 do
      raise ArgumentError,
            "Attention.qkv_post_ex/6 requires positive :num_heads when q_in is rank-3"
    end

    if p < num_heads * q_head_stride do
      raise ArgumentError,
            "Attention.qkv_post_ex/6 q_in last dim #{p} < num_heads * q_head_stride (#{num_heads * q_head_stride})"
    end

    {b, t, num_heads, p}
  end

  defp parse_q_input_shape!({b, t, h_q, hs}, num_heads, q_head_stride) do
    if num_heads != nil and num_heads != h_q do
      raise ArgumentError,
            "Attention.qkv_post_ex/6 :num_heads #{num_heads} disagrees with rank-4 q_in shape {#{b}, #{t}, #{h_q}, #{hs}}"
    end

    if hs != q_head_stride do
      raise ArgumentError,
            "Attention.qkv_post_ex/6 rank-4 q_in last dim #{hs} != q_head_stride #{q_head_stride}"
    end

    {b, t, h_q, h_q * hs}
  end

  defp parse_q_input_shape!(shape, _num_heads, _q_head_stride) do
    raise ArgumentError,
          "Attention.qkv_post_ex/6 requires rank-3 or rank-4 q_in, got #{inspect(shape)}"
  end

  defp parse_kv_input_shape!({b, t, p}, b, t, h_kv, d, _label) when p >= h_kv * d, do: p

  defp parse_kv_input_shape!({b, t, h_kv, d}, b, t, h_kv, d, _label), do: h_kv * d

  defp parse_kv_input_shape!(shape, b, t, h_kv, d, label) do
    raise ArgumentError,
          "Attention.qkv_post_ex/6 invalid #{label} shape #{inspect(shape)} for B=#{b}, T=#{t}, H_kv=#{h_kv}, D=#{d}"
  end

  defp parse_pos_and_depths_opt!(
         %Nx.Tensor{shape: {len}, type: type} = pos,
         nil,
         _cap,
         t,
         _op,
         _tracing?
       )
       when type in @pos_types and len == t + 1 do
    {0, pos, true}
  end

  defp parse_pos_and_depths_opt!(pos, nil, cap, t, op, tracing?) do
    {pos_static, pos_tensor} = parse_pos_opt!(pos, cap, t, op, tracing?)
    {pos_static, pos_tensor, false}
  end

  defp parse_pos_and_depths_opt!(pos, token_depths, cap, t, op, tracing?) do
    unless match?(%Nx.Tensor{shape: {^t}, type: d_type} when d_type in @pos_types, token_depths) do
      raise ArgumentError,
            "Attention.#{op} :token_depths must be a {#{t}} :s64/:s32 tensor, got #{inspect(token_depths)}"
    end

    {pos_static, pos_tensor} = parse_pos_opt!(pos, cap, t, op, tracing?)

    pos_buf =
      if pos_tensor != nil do
        buf_type =
          if pos_tensor.type == {:s, 32} and token_depths.type == {:s, 32}, do: :s32, else: :s64

        Nx.concatenate([
          Nx.reshape(Nx.as_type(pos_tensor, buf_type), {1}),
          Nx.as_type(token_depths, buf_type)
        ])
      else
        buf_type =
          if token_depths.type == {:s, 32} and pos_static <= 0x7FFFFFFF, do: :s32, else: :s64

        depths_cast = Nx.as_type(token_depths, buf_type)

        pos_1d =
          case depths_cast.data do
            %Nx.Defn.Expr{} ->
              Nx.tensor([pos_static], type: buf_type)

            %DarkFlameMaster.Backend{} ->
              Nx.add(Nx.multiply(Nx.slice(depths_cast, [0], [1]), 0), pos_static)

            _ ->
              Nx.tensor([pos_static], type: buf_type)
          end

        Nx.concatenate([pos_1d, depths_cast])
      end

    {0, pos_buf, true}
  end

  defp parse_pos_opt!(pos, _cap, _t, _op, true) when is_integer(pos) and pos >= 0 do
    {pos, nil}
  end

  defp parse_pos_opt!(pos, cap, t, _op, false)
       when is_integer(pos) and pos >= 0 and pos + t <= cap do
    {pos, nil}
  end

  defp parse_pos_opt!(%Nx.Tensor{shape: {}, type: type} = pos, _cap, _t, _op, _tracing?)
       when type in @pos_types do
    {0, pos}
  end

  defp parse_pos_opt!(pos, cap, t, op, _tracing?) do
    raise ArgumentError,
          "Attention.#{op} :pos must be an integer in 0..#{max(cap - t, 0)} or a scalar :s64/:s32 tensor, got #{inspect(pos)}"
  end

  defp parse_flash_pos!(nil), do: {0, nil, false}

  defp parse_flash_pos!(pos) when is_integer(pos) and pos >= 0 do
    {pos, nil, true}
  end

  defp parse_flash_pos!(%Nx.Tensor{shape: {}, type: type} = pos) when type in @pos_types do
    {0, pos, true}
  end

  defp parse_flash_pos!(pos) do
    raise ArgumentError,
          "Attention.flash_gqa/6 pos must be nil, a non-negative integer, or a scalar :s64/:s32 tensor, got #{inspect(pos)}"
  end

  defp parse_key_compress_raw_shape!({b, t, p}, b, d, raw_off) when p >= raw_off + d do
    {t, p}
  end

  defp parse_key_compress_raw_shape!({b, t, 1, d}, b, d, 0) do
    {t, d}
  end

  defp parse_key_compress_raw_shape!(shape, b, d, raw_off) do
    raise ArgumentError,
          "Attention.key_compress_append/5 invalid raw_k shape #{inspect(shape)} for B=#{b}, D=#{d}, raw_off=#{raw_off}"
  end

  defp parse_block_sparse_q_shape!({b, t, p}, b, d_idx, num_heads, q_off) do
    unless is_integer(num_heads) and num_heads > 0 do
      raise ArgumentError,
            "Attention.block_sparse_select/5 requires positive :num_heads when q_idx_raw is rank-3"
    end

    if q_off + num_heads * d_idx > p do
      raise ArgumentError,
            "Attention.block_sparse_select/5 q_idx_raw last dim #{p} < q_off + H_idx * D_idx (#{q_off + num_heads * d_idx})"
    end

    {t, num_heads, p}
  end

  defp parse_block_sparse_q_shape!({b, t, h_idx, d_idx}, b, d_idx, num_heads, 0) do
    if num_heads != nil and num_heads != h_idx do
      raise ArgumentError,
            "Attention.block_sparse_select/5 :num_heads #{num_heads} disagrees with rank-4 q_idx_raw shape {#{b}, #{t}, #{h_idx}, #{d_idx}}"
    end

    {t, h_idx, h_idx * d_idx}
  end

  defp parse_block_sparse_q_shape!(shape, b, d_idx, _num_heads, q_off) do
    raise ArgumentError,
          "Attention.block_sparse_select/5 invalid q_idx_raw shape #{inspect(shape)} for B=#{b}, D_idx=#{d_idx}, q_off=#{q_off}"
  end

  defp parse_select_pos!(pos) when is_integer(pos) and pos >= 0, do: {pos, nil}

  defp parse_select_pos!(%Nx.Tensor{shape: {}, type: type} = pos) when type in @pos_types,
    do: {0, pos}

  defp parse_select_pos!(pos) do
    raise ArgumentError,
          "Attention.block_sparse_select/5 pos must be a non-negative integer or a scalar :s64/:s32 tensor, got #{inspect(pos)}"
  end

  defp parse_compact_scalar!(val, _name) when is_integer(val) and val >= 0, do: {val, nil}

  defp parse_compact_scalar!(%Nx.Tensor{shape: {}, type: type} = val, _name)
       when type in @pos_types,
       do: {0, val}

  defp parse_compact_scalar!(val, name) do
    raise ArgumentError,
          "Attention.compact_kv_path/6 #{name} must be a non-negative integer or a scalar :s64/:s32 tensor, got #{inspect(val)}"
  end

  defp parse_compact_accept_len!(val, max_tree)
       when is_integer(val) and val >= 0 and val <= max_tree,
       do: {val, nil}

  defp parse_compact_accept_len!(%Nx.Tensor{shape: {}, type: type} = val, _max_tree)
       when type in @pos_types,
       do: {0, val}

  defp parse_compact_accept_len!(val, max_tree) do
    raise ArgumentError,
          "Attention.compact_kv_path/6 accept_len must be an integer in 0..#{max_tree} or a scalar :s64/:s32 tensor, got #{inspect(val)}"
  end

  ## Pure-Nx Fallbacks

  defp build_qkv_post_ex_fallback(a) do
    arity =
      5 + if(a.has_q_gamma?, do: 1, else: 0) + if(a.has_k_gamma?, do: 1, else: 0) +
        if(a.has_pos_buf?, do: 1, else: 0)

    make_variadic_fn(arity, fn all_args ->
      [q_in, k_in, v_in, k_cache, v_cache | rest] = all_args
      {q_gamma, rest} = if a.has_q_gamma?, do: {hd(rest), tl(rest)}, else: {nil, rest}
      {k_gamma, rest} = if a.has_k_gamma?, do: {hd(rest), tl(rest)}, else: {nil, rest}
      pos_t = if a.has_pos_buf?, do: hd(rest), else: nil

      qkv_post_ex_fallback(q_in, k_in, v_in, k_cache, v_cache, q_gamma, k_gamma, pos_t, a)
    end)
  end

  defp qkv_post_ex_fallback(q_in, k_in, v_in, k_cache, v_cache, q_gamma, k_gamma, pos_t, a) do
    dtype = q_in.type
    b = elem(k_cache.shape, 0)
    t = elem(q_in.shape, 1)
    h_q = a.h_q
    h_kv = a.h_kv
    d = a.d
    cap = if a.kv_bshd?, do: elem(k_cache.shape, 1), else: elem(k_cache.shape, 2)

    q_flat = Nx.reshape(q_in, {b, t, a.q_tok_stride})
    k_flat = Nx.reshape(k_in, {b, t, a.k_tok_stride})
    v_flat = Nx.reshape(v_in, {b, t, a.v_tok_stride})

    q_blk =
      q_flat
      |> Nx.slice([0, 0, a.q_off], [b, t, h_q * a.q_head_stride])
      |> Nx.reshape({b, t, h_q, a.q_head_stride})

    q_raw = Nx.slice(q_blk, [0, 0, 0, 0], [b, t, h_q, d])

    gate_raw =
      if a.has_gate? do
        Nx.slice(q_blk, [0, 0, 0, d], [b, t, h_q, d])
      else
        nil
      end

    k_raw =
      k_flat
      |> Nx.slice([0, 0, a.k_off], [b, t, h_kv * d])
      |> Nx.reshape({b, t, h_kv, d})

    v_raw =
      v_flat
      |> Nx.slice([0, 0, a.v_off], [b, t, h_kv * d])
      |> Nx.reshape({b, t, h_kv, d})

    q_normed =
      if a.q_norm? do
        rms_norm_last(q_raw, q_gamma, a.q_eps, a.q_cbg?, a.q_gamma_shift, a.round_shift?, dtype)
      else
        q_raw
      end

    k_normed =
      if a.k_norm? do
        rms_norm_last(k_raw, k_gamma, a.k_eps, a.k_cbg?, a.k_gamma_shift, a.round_shift?, dtype)
      else
        k_raw
      end

    {base_pos, positions} =
      cond do
        pos_t != nil and Map.get(a, :pos_tree_depths?, false) ->
          pos_s64 = Nx.as_type(pos_t, :s64)
          bp = Nx.squeeze(Nx.slice(pos_s64, [0], [1]), axes: [0])
          depths = Nx.max(Nx.slice(pos_s64, [1], [t]), 0)
          {bp, Nx.add(bp, depths)}

        pos_t != nil ->
          bp = Nx.as_type(pos_t, :s64)
          {bp, Nx.add(bp, Nx.iota({t}, type: :s64))}

        true ->
          bp = Nx.tensor(a.pos_static, type: :s64)
          {bp, Nx.add(bp, Nx.iota({t}, type: :s64))}
      end

    q_rot =
      apply_partial_rope(
        q_normed,
        positions,
        a.rotary_dim,
        a.rope_theta,
        a.rope_scale,
        a.traditional?,
        dtype
      )

    k_rot =
      apply_partial_rope(
        k_normed,
        positions,
        a.rotary_dim,
        a.rope_theta,
        a.rope_scale,
        a.traditional?,
        dtype
      )

    q_out = if a.q_bshd?, do: q_rot, else: Nx.transpose(q_rot, axes: [0, 2, 1, 3])

    {k_new_lay, v_new_lay, seq_axis} =
      if a.kv_bshd? do
        {k_rot, v_raw, 1}
      else
        {Nx.transpose(k_rot, axes: [0, 2, 1, 3]), Nx.transpose(v_raw, axes: [0, 2, 1, 3]), 2}
      end

    k_cache_out = scatter_kv_cache(k_cache, k_new_lay, base_pos, t, cap, seq_axis)
    v_cache_out = scatter_kv_cache(v_cache, v_new_lay, base_pos, t, cap, seq_axis)

    if a.has_gate? do
      gate_out = if a.q_bshd?, do: gate_raw, else: Nx.transpose(gate_raw, axes: [0, 2, 1, 3])
      {q_out, gate_out, k_cache_out, v_cache_out}
    else
      {q_out, k_cache_out, v_cache_out}
    end
  end

  defp rms_norm_last(x, gamma, eps, cbg?, gamma_shift, round_shift?, dtype) do
    xf = Nx.as_type(x, :f32)
    mean_sq = Nx.mean(Nx.multiply(xf, xf), axes: [-1], keep_axes: true)
    nv = Nx.multiply(xf, Nx.rsqrt(Nx.add(mean_sq, Nx.tensor(eps, type: :f32))))

    nv =
      if gamma != nil do
        nv = if cbg?, do: nv |> Nx.as_type(dtype) |> Nx.as_type(:f32), else: nv
        gf = Nx.as_type(gamma, :f32)

        gf =
          if gamma_shift != 0.0 do
            s = Nx.add(gf, Nx.tensor(gamma_shift, type: :f32))
            if round_shift?, do: s |> Nx.as_type(dtype) |> Nx.as_type(:f32), else: s
          else
            gf
          end

        Nx.multiply(nv, gf)
      else
        nv
      end

    Nx.as_type(nv, dtype)
  end

  defp apply_partial_rope(x, _positions, 0, _theta, _scale, _traditional?, _dtype), do: x

  defp apply_partial_rope(x, positions, rotary_dim, theta, scale, traditional?, dtype) do
    {b, t, h, d} = x.shape
    half = div(rotary_dim, 2)
    x_rot = Nx.slice(x, [0, 0, 0, 0], [b, t, h, rotary_dim]) |> Nx.as_type(:f32)

    # inv_freq[i] = theta^(-2*i / rotary_dim) = 2^(-log2(theta) * 2*i / rotary_dim)
    log2_theta = :math.log2(theta)
    i_vec = Nx.iota({half}, type: :f32)

    inv_freq =
      Nx.exp(
        Nx.multiply(
          Nx.tensor(-log2_theta * :math.log(2.0) * 2.0 / rotary_dim, type: :f32),
          i_vec
        )
      )

    pos_f = Nx.multiply(Nx.as_type(positions, :f32), Nx.tensor(scale, type: :f32))
    angles = Nx.multiply(Nx.reshape(pos_f, {1, t, 1, 1}), Nx.reshape(inv_freq, {1, 1, 1, half}))
    cos_a = Nx.cos(angles)
    sin_a = Nx.sin(angles)

    rot_out =
      if traditional? do
        pairs = Nx.reshape(x_rot, {b, t, h, half, 2})
        x1 = Nx.squeeze(Nx.slice_along_axis(pairs, 0, 1, axis: 4), axes: [4])
        x2 = Nx.squeeze(Nx.slice_along_axis(pairs, 1, 1, axis: 4), axes: [4])
        y1 = Nx.subtract(Nx.multiply(x1, cos_a), Nx.multiply(x2, sin_a))
        y2 = Nx.add(Nx.multiply(x2, cos_a), Nx.multiply(x1, sin_a))

        Nx.stack([y1, y2], axis: 4)
        |> Nx.reshape({b, t, h, rotary_dim})
        |> Nx.as_type(dtype)
      else
        x1 = Nx.slice(x_rot, [0, 0, 0, 0], [b, t, h, half])
        x2 = Nx.slice(x_rot, [0, 0, 0, half], [b, t, h, half])
        y1 = Nx.subtract(Nx.multiply(x1, cos_a), Nx.multiply(x2, sin_a))
        y2 = Nx.add(Nx.multiply(x2, cos_a), Nx.multiply(x1, sin_a))
        Nx.concatenate([y1, y2], axis: 3) |> Nx.as_type(dtype)
      end

    if rotary_dim == d do
      rot_out
    else
      x_pass = Nx.slice(x, [0, 0, 0, rotary_dim], [b, t, h, d - rotary_dim])
      Nx.concatenate([rot_out, x_pass], axis: 3)
    end
  end

  defp scatter_kv_cache(cache, _slice, _base_pos, 0, _cap, _seq_axis), do: cache

  defp scatter_kv_cache(cache, slice, base_pos, t, cap, seq_axis) do
    c_idx = Nx.iota({cap}, type: :s64)
    rel = Nx.subtract(c_idx, base_pos)
    in_range = Nx.logical_and(Nx.greater_equal(rel, 0), Nx.less(rel, t))
    clamped = Nx.clip(rel, 0, max(t - 1, 0))
    gathered = Nx.take(slice, clamped, axis: seq_axis)

    mask_shape =
      if seq_axis == 1 do
        {1, cap, 1, 1}
      else
        {1, 1, cap, 1}
      end

    Nx.select(Nx.broadcast(Nx.reshape(in_range, mask_shape), cache.shape), gathered, cache)
  end

  defp build_flash_gqa_fallback(a) do
    tree_mask? = Map.get(a, :tree_mask?, false)

    arity =
      3 + if(a.has_pos_buf?, do: 1, else: 0) + if(a.sparse?, do: 1, else: 0) +
        if(a.has_mask?, do: 1, else: 0) + if(tree_mask?, do: 1, else: 0) +
        if(a.has_gate?, do: 1, else: 0)

    make_variadic_fn(arity, fn all_args ->
      [q, k_cache, v_cache | rest] = all_args
      {pos_t, rest} = if a.has_pos_buf?, do: {hd(rest), tl(rest)}, else: {nil, rest}
      {sel_idx, rest} = if a.sparse?, do: {hd(rest), tl(rest)}, else: {nil, rest}
      {mask, rest} = if a.has_mask?, do: {hd(rest), tl(rest)}, else: {nil, rest}
      {tree_mask, rest} = if tree_mask?, do: {hd(rest), tl(rest)}, else: {nil, rest}
      gate = if a.has_gate?, do: hd(rest), else: nil

      flash_gqa_fallback(q, k_cache, v_cache, pos_t, sel_idx, mask, tree_mask, gate, a)
    end)
  end

  defp flash_gqa_fallback(q, k_cache, v_cache, pos_t, sel_idx, mask, tree_mask, gate, a) do
    dtype = q.type
    b = elem(q.shape, 0)
    h_q = a.h_q
    h_kv = a.h_kv
    g = div(h_q, h_kv)
    s_q = if a.q_bshd?, do: elem(q.shape, 1), else: elem(q.shape, 2)
    cap = if a.kv_bshd?, do: elem(k_cache.shape, 1), else: elem(k_cache.shape, 2)
    d = a.d
    sel_len = if sel_idx != nil, do: elem(sel_idx.shape, 2), else: 0

    q_bhsd = if(a.q_bshd?, do: Nx.transpose(q, axes: [0, 2, 1, 3]), else: q) |> Nx.as_type(:f32)

    k_bhsd =
      if(a.kv_bshd?, do: Nx.transpose(k_cache, axes: [0, 2, 1, 3]), else: k_cache)
      |> Nx.as_type(:f32)

    v_bhsd =
      if(a.kv_bshd?, do: Nx.transpose(v_cache, axes: [0, 2, 1, 3]), else: v_cache)
      |> Nx.as_type(:f32)

    base_pos =
      if pos_t != nil do
        Nx.as_type(pos_t, :s64)
      else
        Nx.tensor(a.pos_static, type: :s64)
      end

    base_pos_clamped = Nx.clip(base_pos, -(s_q + 1), cap)

    vis_per_q =
      cond do
        Map.get(a, :tree_mask?, false) ->
          lim = Nx.clip(Nx.add(base_pos_clamped, s_q), 0, cap)
          Nx.broadcast(lim, {s_q})

        a.causal? ->
          lim = Nx.add(Nx.add(base_pos_clamped, Nx.iota({s_q}, type: :s64)), 1)
          Nx.clip(lim, 0, cap)

        a.has_pos_buf? or a.has_vis_pos? ->
          lim = Nx.clip(Nx.add(base_pos_clamped, s_q), 0, cap)
          Nx.broadcast(lim, {s_q})

        true ->
          Nx.broadcast(Nx.tensor(cap, type: :s64), {s_q})
      end

    scale_t = Nx.tensor(a.scale, type: :f32)

    out_bhsd_f32 =
      if a.sparse? do
        # Cast to :u32 then :s64 so 0xFFFFFFFF and negative s32 map to large positive >= cap
        raw_u32 = Nx.as_type(sel_idx, :u32) |> Nx.as_type(:s64)
        vis_b = Nx.reshape(vis_per_q, {1, s_q, 1})

        valid_sel =
          Nx.logical_and(
            Nx.not_equal(raw_u32, Nx.tensor(0xFFFFFFFF, type: :s64)),
            Nx.logical_and(Nx.less(raw_u32, vis_b), Nx.less(raw_u32, cap))
          )

        safe_idx = Nx.select(valid_sel, raw_u32, 0)

        # Vectorized batched gather without host B-unrolling (dynamic :b safe)
        b_offs = Nx.multiply(Nx.iota({b, 1, 1}, type: :s64), cap)
        flat_idx = Nx.add(safe_idx, b_offs)

        k_flat =
          k_bhsd
          |> Nx.transpose(axes: [0, 2, 1, 3])
          |> Nx.reshape({b * cap, h_kv, d})

        v_flat =
          v_bhsd
          |> Nx.transpose(axes: [0, 2, 1, 3])
          |> Nx.reshape({b * cap, h_kv, d})

        k_sel_kv =
          Nx.take(k_flat, flat_idx, axis: 0)
          |> Nx.transpose(axes: [0, 3, 1, 2, 4])

        v_sel_kv =
          Nx.take(v_flat, flat_idx, axis: 0)
          |> Nx.transpose(axes: [0, 3, 1, 2, 4])

        k_sel = repeat_kv_heads_5d(k_sel_kv, b, h_kv, g, s_q, sel_len, d)
        v_sel = repeat_kv_heads_5d(v_sel_kv, b, h_kv, g, s_q, sel_len, d)

        scores =
          Nx.sum(
            Nx.multiply(Nx.reshape(q_bhsd, {b, h_q, s_q, 1, d}), k_sel),
            axes: [-1]
          )
          |> Nx.multiply(scale_t)

        valid_4d =
          Nx.broadcast(Nx.reshape(valid_sel, {b, 1, s_q, sel_len}), {b, h_q, s_q, sel_len})

        probs = masked_softmax_last(scores, valid_4d, a.zero_on_empty?)
        v_masked = Nx.select(Nx.broadcast(Nx.new_axis(valid_4d, -1), v_sel.shape), v_sel, 0.0)
        Nx.sum(Nx.multiply(Nx.new_axis(probs, -1), v_masked), axes: [-2])
      else
        k_idx = Nx.reshape(Nx.iota({cap}, type: :s64), {1, 1, 1, cap})
        vis_4d = Nx.reshape(vis_per_q, {1, 1, s_q, 1})
        valid = Nx.less(k_idx, vis_4d)

        valid =
          cond do
            a.has_mask? ->
              m_shape = if a.mask_batched?, do: {b, 1, 1, cap}, else: {1, 1, 1, cap}
              Nx.logical_and(valid, Nx.not_equal(Nx.reshape(mask, m_shape), 0))

            Map.get(a, :tree_mask?, false) ->
              is_prefix = Nx.less(k_idx, base_pos_clamped)
              rel = Nx.subtract(k_idx, base_pos_clamped)
              rel_clamped = rel |> Nx.clip(0, 31) |> Nx.as_type(:u32)
              tm_4d = Nx.reshape(tree_mask, {1, 1, s_q, 1})

              bit_set =
                tm_4d
                |> Nx.right_shift(rel_clamped)
                |> Nx.bitwise_and(Nx.tensor(1, type: :u32))
                |> Nx.not_equal(0)

              in_draft_ok = Nx.logical_and(Nx.less(rel, 32), bit_set)
              Nx.logical_and(valid, Nx.logical_or(is_prefix, in_draft_ok))

            true ->
              valid
          end

        b_m = elem(valid.shape, 0)
        any_valid_kv = valid |> Nx.any(axes: [2]) |> Nx.reshape({b_m, 1, cap, 1})
        k_safe = Nx.select(Nx.broadcast(any_valid_kv, k_bhsd.shape), k_bhsd, 0.0)
        k_exp = repeat_kv_heads_4d(k_safe, b, h_kv, g, cap, d)
        v_exp = repeat_kv_heads_4d(v_bhsd, b, h_kv, g, cap, d)

        scores =
          Nx.dot(q_bhsd, [3], [0, 1], k_exp, [3], [0, 1])
          |> Nx.multiply(scale_t)

        valid_4d = Nx.broadcast(valid, {b, h_q, s_q, cap})
        probs = masked_softmax_last(scores, valid_4d, a.zero_on_empty?)

        # Exact per-query V masking in 4D so masked/causal future NaN/Inf V rows never poison earlier queries
        v_is_nan = Nx.is_nan(v_exp)
        v_is_inf = Nx.is_infinity(v_exp)
        v_finite = Nx.select(Nx.logical_or(v_is_nan, v_is_inf), 0.0, v_exp)
        probs_clean = Nx.select(Nx.is_nan(probs), 0.0, probs)
        out_finite = Nx.dot(probs_clean, [3], [0, 1], v_finite, [2], [0, 1])

        valid_f = Nx.as_type(valid_4d, :f32)
        vis_pos_p = Nx.as_type(Nx.logical_and(valid_4d, Nx.greater(probs_clean, 0.0)), :f32)
        vis_zero_p = Nx.as_type(Nx.logical_and(valid_4d, Nx.equal(probs_clean, 0.0)), :f32)

        has_vis_nan =
          Nx.dot(valid_f, [3], [0, 1], Nx.as_type(v_is_nan, :f32), [2], [0, 1])
          |> Nx.greater(0.0)

        pos_inf_v = Nx.logical_and(v_is_inf, Nx.greater(v_exp, 0.0))
        neg_inf_v = Nx.logical_and(v_is_inf, Nx.less(v_exp, 0.0))

        vis_pos_inf =
          Nx.dot(vis_pos_p, [3], [0, 1], Nx.as_type(pos_inf_v, :f32), [2], [0, 1])
          |> Nx.greater(0.0)

        vis_neg_inf =
          Nx.dot(vis_pos_p, [3], [0, 1], Nx.as_type(neg_inf_v, :f32), [2], [0, 1])
          |> Nx.greater(0.0)

        vis_zero_times_inf =
          Nx.dot(vis_zero_p, [3], [0, 1], Nx.as_type(v_is_inf, :f32), [2], [0, 1])
          |> Nx.greater(0.0)

        row_p_nan =
          Nx.any(Nx.is_nan(probs), axes: [-1], keep_axes: true)
          |> Nx.broadcast(out_finite.shape)

        out_is_nan =
          has_vis_nan
          |> Nx.logical_or(vis_zero_times_inf)
          |> Nx.logical_or(row_p_nan)
          |> Nx.logical_or(Nx.logical_and(vis_pos_inf, vis_neg_inf))

        out_dense =
          Nx.select(
            out_is_nan,
            Nx.Constants.nan(:f32),
            Nx.select(
              vis_pos_inf,
              Nx.Constants.infinity(:f32),
              Nx.select(vis_neg_inf, Nx.Constants.neg_infinity(:f32), out_finite)
            )
          )

        if a.zero_on_empty? do
          has_any_valid_q = Nx.any(valid_4d, axes: [-1], keep_axes: true)
          Nx.select(Nx.broadcast(has_any_valid_q, out_dense.shape), out_dense, 0.0)
        else
          out_dense
        end
      end

    out_lay =
      if a.q_bshd? do
        Nx.transpose(out_bhsd_f32, axes: [0, 2, 1, 3])
      else
        out_bhsd_f32
      end
      |> Nx.as_type(dtype)

    if a.has_gate? do
      apply_attn_gate_fallback(out_lay, gate, a.gate_native?, dtype)
    else
      out_lay
    end
  end

  defp repeat_kv_heads_4d(x, _b, _h_kv, 1, _c, _d), do: x

  defp repeat_kv_heads_4d(x, b, h_kv, g, c, d) do
    x
    |> Nx.reshape({b, h_kv, 1, c, d})
    |> Nx.broadcast({b, h_kv, g, c, d})
    |> Nx.reshape({b, h_kv * g, c, d})
  end

  defp repeat_kv_heads_5d(x, _b, _h_kv, 1, _sq, _msel, _d), do: x

  defp repeat_kv_heads_5d(x, b, h_kv, g, sq, msel, d) do
    x
    |> Nx.reshape({b, h_kv, 1, sq, msel, d})
    |> Nx.broadcast({b, h_kv, g, sq, msel, d})
    |> Nx.reshape({b, h_kv * g, sq, msel, d})
  end

  defp masked_softmax_last(scores, valid, zero_on_empty?) do
    neg_inf = Nx.Constants.neg_infinity(:f32)
    masked = Nx.select(valid, scores, neg_inf)
    any_valid = Nx.any(valid, axes: [-1], keep_axes: true)
    row_max = Nx.reduce_max(masked, axes: [-1], keep_axes: true)
    safe_max = Nx.select(any_valid, row_max, 0.0)
    exps = Nx.select(valid, Nx.exp(Nx.subtract(masked, safe_max)), 0.0)
    denom = Nx.sum(exps, axes: [-1], keep_axes: true)
    safe_denom = Nx.select(any_valid, denom, 1.0)
    probs = Nx.divide(exps, safe_denom)

    if zero_on_empty? do
      Nx.select(Nx.broadcast(any_valid, probs.shape), probs, 0.0)
    else
      Nx.select(Nx.broadcast(any_valid, probs.shape), probs, Nx.Constants.nan(:f32))
    end
  end

  defp apply_attn_gate_fallback(out, gate, true, dtype) when dtype in [{:bf, 16}, {:f, 16}] do
    gf = Nx.as_type(gate, :f32)
    en = Nx.exp(Nx.negate(Nx.abs(gf)))
    denom = Nx.add(1.0, en)
    pos_sig = Nx.divide(1.0, denom)
    neg_sig = Nx.divide(en, denom)

    gs =
      Nx.select(Nx.greater_equal(gf, 0.0), pos_sig, neg_sig)
      |> Nx.as_type(dtype)
      |> Nx.as_type(:f32)

    Nx.multiply(Nx.as_type(out, :f32), gs) |> Nx.as_type(dtype)
  end

  defp apply_attn_gate_fallback(out, gate, _native?, dtype) do
    gs = Nx.sigmoid(Nx.as_type(gate, :f32))
    Nx.multiply(Nx.as_type(out, :f32), gs) |> Nx.as_type(dtype)
  end

  defp scatter_3d_cache(cache, _slice, _base_pos, 0, _cap), do: cache

  defp scatter_3d_cache(cache, slice, base_pos, t, cap) do
    c_idx = Nx.iota({cap}, type: :s64)
    rel = Nx.subtract(c_idx, base_pos)
    in_range = Nx.logical_and(Nx.greater_equal(rel, 0), Nx.less(rel, t))
    clamped = Nx.clip(rel, 0, max(t - 1, 0))
    gathered = Nx.take(slice, clamped, axis: 1)
    Nx.select(Nx.broadcast(Nx.reshape(in_range, {1, cap, 1}), cache.shape), gathered, cache)
  end

  defp build_key_compress_append_fallback(a) do
    arity = 3 + if(a.has_k_gamma?, do: 1, else: 0) + if(a.has_pos_buf?, do: 1, else: 0)

    make_variadic_fn(arity, fn all_args ->
      [raw_k, raw_cache, block_cache | rest] = all_args
      {k_gamma, rest} = if a.has_k_gamma?, do: {hd(rest), tl(rest)}, else: {nil, rest}
      pos_t = if a.has_pos_buf?, do: hd(rest), else: nil
      key_compress_append_fallback(raw_k, raw_cache, block_cache, k_gamma, pos_t, a)
    end)
  end

  defp key_compress_append_fallback(raw_k, raw_cache, block_cache, k_gamma, pos_t, a) do
    dtype = raw_k.type
    {b, cap, _d} = raw_cache.shape
    t = elem(raw_k.shape, 1)
    d = a.d
    r = a.compress_ratio

    if t == 0 do
      {raw_cache, block_cache}
    else
      raw_slice =
        raw_k
        |> Nx.reshape({b, t, a.raw_tok_stride})
        |> Nx.slice([0, 0, a.raw_off], [b, t, d])

      {base_pos, rope_base_t} =
        cond do
          pos_t != nil and Map.get(a, :pos_tree_depths?, false) ->
            pos_s64 = Nx.as_type(pos_t, :s64)
            bp = Nx.squeeze(Nx.slice(pos_s64, [0], [1]), axes: [0])
            depths = Nx.max(Nx.slice(pos_s64, [1], [t]), 0)
            {bp, Nx.add(bp, depths)}

          pos_t != nil ->
            bp = Nx.as_type(pos_t, :s64)
            {bp, Nx.add(bp, Nx.iota({t}, type: :s64))}

          true ->
            bp = Nx.tensor(a.pos_static, type: :s64)
            {bp, Nx.add(bp, Nx.iota({t}, type: :s64))}
        end

      raw_cache_out = scatter_3d_cache(raw_cache, raw_slice, base_pos, t, cap)

      abs_t = Nx.add(base_pos, Nx.iota({t}, type: :s64))
      j_off = Nx.subtract(Nx.iota({r}, type: :s64), r - 1)
      src_t = Nx.add(Nx.reshape(abs_t, {t, 1}), Nx.reshape(j_off, {1, r}))
      valid_src = Nx.logical_and(Nx.greater_equal(src_t, 0), Nx.less(src_t, cap))
      safe_src = Nx.clip(src_t, 0, max(cap - 1, 0))

      win = Nx.take(raw_cache_out, safe_src, axis: 1) |> Nx.as_type(:f32)
      win_m = Nx.select(Nx.broadcast(Nx.reshape(valid_src, {1, t, r, 1}), win.shape), win, 0.0)

      pooled =
        Nx.divide(Nx.sum(win_m, axes: [2]), Nx.tensor(r * 1.0, type: :f32)) |> Nx.as_type(dtype)

      normed =
        if a.k_norm? do
          rms_norm_last(pooled, k_gamma, a.eps, a.cbg?, a.gamma_shift, a.round_shift?, dtype)
        else
          pooled
        end

      rope_pos = Nx.subtract(rope_base_t, r - 1)

      rot =
        normed
        |> Nx.reshape({b, t, 1, d})
        |> apply_partial_rope(
          rope_pos,
          a.rotary_dim,
          a.rope_theta,
          a.rope_scale,
          a.traditional?,
          dtype
        )
        |> Nx.reshape({b, t, d})

      block_cache_out = scatter_3d_cache(block_cache, rot, base_pos, t, cap)
      {raw_cache_out, block_cache_out}
    end
  end

  defp build_block_sparse_select_fallback(a) do
    arity = 2 + if(a.has_q_gamma?, do: 1, else: 0) + if(a.has_pos_buf?, do: 1, else: 0)

    make_variadic_fn(arity, fn all_args ->
      [q_idx_raw, block_cache | rest] = all_args
      {q_gamma, rest} = if a.has_q_gamma?, do: {hd(rest), tl(rest)}, else: {nil, rest}
      pos_t = if a.has_pos_buf?, do: hd(rest), else: nil
      block_sparse_select_fallback(q_idx_raw, q_gamma, block_cache, pos_t, a)
    end)
  end

  defp block_sparse_select_fallback(q_idx_raw, q_gamma, block_cache, pos_t, a) do
    dtype = q_idx_raw.type
    {b, cap, _d_idx} = block_cache.shape
    t = elem(q_idx_raw.shape, 1)
    h_idx = a.h_idx
    d_idx = a.d_idx
    r = a.compress_ratio
    k = a.block_topk
    sel_len = (k + 1) * r
    sentinel = Nx.tensor(0xFFFFFFFF, type: :u32)

    if t == 0 do
      Nx.broadcast(sentinel, {b, 0, sel_len})
    else
      base_pos =
        if pos_t != nil do
          Nx.as_type(pos_t, :s64)
        else
          Nx.tensor(a.pos_static, type: :s64)
        end

      base_pos_clamped = Nx.clip(base_pos, -(t + 1), cap)
      vis = Nx.clip(Nx.add(Nx.add(base_pos_clamped, Nx.iota({t}, type: :s64)), 1), 0, cap)
      n_complete = Nx.quotient(vis, r)

      # Zero-eviction fast path: blocks 0..n_complete-1 + padding + tail block n_complete
      slots = Nx.iota({sel_len}, type: :s64)
      blk_pos = Nx.quotient(slots, r)
      off = Nx.remainder(slots, r)
      nc_2d = Nx.reshape(n_complete, {t, 1})
      vis_2d = Nx.reshape(vis, {t, 1})
      bp_2d = Nx.reshape(blk_pos, {1, sel_len})
      off_2d = Nx.reshape(off, {1, sel_len})

      in_complete = Nx.less(bp_2d, nc_2d)
      in_tail = Nx.logical_and(Nx.logical_not(in_complete), Nx.equal(bp_2d, k))
      tok_c = Nx.add(Nx.multiply(bp_2d, r), off_2d)
      tok_tail = Nx.add(Nx.multiply(nc_2d, r), off_2d)
      tok_cand = Nx.select(in_complete, tok_c, tok_tail)

      valid_fast =
        Nx.logical_and(
          Nx.logical_or(in_complete, in_tail),
          Nx.logical_and(Nx.less(tok_cand, vis_2d), Nx.less(tok_cand, cap))
        )

      fast_idx =
        Nx.select(valid_fast, Nx.as_type(tok_cand, :u32), sentinel)
        |> Nx.reshape({1, t, sel_len})
        |> Nx.broadcast({b, t, sel_len})

      # Unified affine-shape scoring path (cap + k >= k for all cap >= 0, no div(cap, r) shape)
      q_raw =
        q_idx_raw
        |> Nx.reshape({b, t, a.q_tok_stride})
        |> Nx.slice([0, 0, a.q_off], [b, t, h_idx * d_idx])
        |> Nx.reshape({b, t, h_idx, d_idx})

      q_normed =
        if a.q_norm? do
          rms_norm_last(q_raw, q_gamma, a.eps, a.cbg?, a.gamma_shift, a.round_shift?, dtype)
        else
          q_raw
        end

      positions = Nx.add(base_pos, Nx.iota({t}, type: :s64))

      q_f32 =
        apply_partial_rope(
          q_normed,
          positions,
          a.rotary_dim,
          a.rope_theta,
          a.rope_scale,
          a.traditional?,
          dtype
        )
        |> Nx.as_type(:f32)

      bk_f32 = Nx.as_type(block_cache, :f32)
      dots = Nx.dot(q_f32, [3], [0], bk_f32, [2], [0])

      scores =
        dots
        |> Nx.max(0.0)
        |> Nx.sum(axes: [2])
        |> Nx.multiply(Nx.tensor(1.0 / :math.sqrt(d_idx), type: :f32))

      pos_ids = Nx.reshape(Nx.iota({cap}, type: :s64), {1, 1, cap})
      is_blk_end = Nx.equal(Nx.remainder(pos_ids, r), r - 1)
      blk_ids = Nx.quotient(pos_ids, r)
      valid_blk = Nx.logical_and(is_blk_end, Nx.less(blk_ids, Nx.reshape(n_complete, {1, t, 1})))
      # Rank NaN strictly below all valid ReLU scores (>= 0.0) and above invalid slots (-Inf)
      scores_clean = Nx.select(Nx.is_nan(scores), -1.0, scores)
      neg_inf = Nx.Constants.neg_infinity(:f32)

      masked_scores =
        Nx.select(
          Nx.broadcast(valid_blk, {b, t, cap}),
          scores_clean,
          neg_inf
        )

      padded_scores =
        Nx.concatenate([masked_scores, Nx.broadcast(neg_inf, {b, t, k})], axis: 2)

      order = Nx.argsort(padded_scores, axis: -1, direction: :desc)

      top_blks =
        order
        |> Nx.slice([0, 0, 0], [b, t, k])
        |> Nx.quotient(r)
        |> Nx.sort(axis: -1)
        |> Nx.as_type(:s64)

      r_offs = Nx.reshape(Nx.iota({r}, type: :s64), {1, 1, 1, r})

      top_toks =
        Nx.add(Nx.multiply(Nx.reshape(top_blks, {b, t, k, 1}), r), r_offs)
        |> Nx.reshape({b, t, k * r})

      vis_3d = Nx.reshape(vis, {1, t, 1})

      top_valid =
        Nx.logical_and(
          Nx.less(top_toks, vis_3d),
          Nx.less(top_toks, cap)
        )

      top_u32 = Nx.select(top_valid, Nx.as_type(top_toks, :u32), sentinel)

      tail_toks =
        Nx.add(
          Nx.multiply(Nx.reshape(n_complete, {1, t, 1}), r),
          Nx.reshape(Nx.iota({r}, type: :s64), {1, 1, r})
        )

      tail_valid = Nx.logical_and(Nx.less(tail_toks, vis_3d), Nx.less(tail_toks, cap))

      tail_u32 =
        Nx.select(tail_valid, Nx.as_type(tail_toks, :u32), sentinel)
        |> Nx.broadcast({b, t, r})

      sparse_idx = Nx.concatenate([top_u32, tail_u32], axis: 2)

      in_budget =
        if a.budget > 0 do
          Nx.logical_and(Nx.less_equal(vis, a.budget), Nx.less_equal(vis, sel_len))
        else
          Nx.broadcast(Nx.tensor(0, type: :u8), {t})
        end

      zero_evict = Nx.logical_or(Nx.less_equal(n_complete, k), in_budget)

      Nx.select(
        Nx.broadcast(Nx.reshape(zero_evict, {1, t, 1}), {b, t, sel_len}),
        fast_idx,
        sparse_idx
      )
    end
  end

  defp build_compact_kv_path_fallback(a) do
    arity =
      1 + if(a.has_v?, do: 1, else: 0) + 1 + if(a.has_pos_buf?, do: 1, else: 0) +
        if(a.has_len_buf?, do: 1, else: 0)

    make_variadic_fn(arity, fn all_args ->
      [k_cache | rest] = all_args
      {v_cache, rest} = if a.has_v?, do: {hd(rest), tl(rest)}, else: {nil, rest}
      [path_indices | rest] = rest
      {pos_t, rest} = if a.has_pos_buf?, do: {hd(rest), tl(rest)}, else: {nil, rest}
      len_t = if a.has_len_buf?, do: hd(rest), else: nil

      compact_kv_path_fallback(k_cache, v_cache, path_indices, pos_t, len_t, a)
    end)
  end

  defp compact_kv_path_fallback(k_cache, v_cache, path_indices, pos_t, len_t, a) do
    cap = elem(k_cache.shape, a.seq_axis)
    {max_tree} = path_indices.shape

    bp =
      if pos_t != nil,
        do: Nx.as_type(pos_t, :s64),
        else: Nx.tensor(a.pos_static, type: :s64)

    acc =
      if len_t != nil,
        do: Nx.clip(Nx.as_type(len_t, :s64), 0, max_tree),
        else: Nx.clip(Nx.tensor(a.accept_static, type: :s64), 0, max_tree)

    t_grid = Nx.iota({cap}, type: :s64)
    bp_ok = Nx.logical_and(Nx.greater_equal(bp, 0), Nx.less(bp, cap))
    bp_safe = Nx.clip(bp, 0, max(cap - 1, 0))
    j = Nx.subtract(t_grid, bp_safe)

    in_dst_window =
      Nx.logical_and(
        bp_ok,
        Nx.logical_and(Nx.greater_equal(j, 0), Nx.less(j, acc))
      )

    j_safe = Nx.clip(j, 0, max_tree - 1)
    p_s64 = Nx.as_type(path_indices, :s64)
    idx_for_t = Nx.take(p_s64, j_safe)
    idx_valid = Nx.logical_and(Nx.greater_equal(idx_for_t, 0), Nx.less(idx_for_t, max_tree))
    idx_safe = Nx.clip(idx_for_t, 0, max_tree - 1)
    src_raw = Nx.add(bp_safe, idx_safe)
    src_valid = Nx.logical_and(Nx.greater_equal(src_raw, 0), Nx.less(src_raw, cap))
    take_move = Nx.logical_and(in_dst_window, Nx.logical_and(idx_valid, src_valid))
    final_src = Nx.select(take_move, src_raw, t_grid)

    k_out = Nx.take(k_cache, final_src, axis: a.seq_axis)

    if a.has_v? do
      v_out = Nx.take(v_cache, final_src, axis: a.seq_axis)
      {k_out, v_out}
    else
      k_out
    end
  end

  defp make_variadic_fn(2, f), do: fn a, b -> f.([a, b]) end
  defp make_variadic_fn(3, f), do: fn a, b, c -> f.([a, b, c]) end
  defp make_variadic_fn(4, f), do: fn a, b, c, d -> f.([a, b, c, d]) end
  defp make_variadic_fn(5, f), do: fn a, b, c, d, e -> f.([a, b, c, d, e]) end
  defp make_variadic_fn(6, f), do: fn a, b, c, d, e, g -> f.([a, b, c, d, e, g]) end
  defp make_variadic_fn(7, f), do: fn a, b, c, d, e, g, h -> f.([a, b, c, d, e, g, h]) end
  defp make_variadic_fn(8, f), do: fn a, b, c, d, e, g, h, i -> f.([a, b, c, d, e, g, h, i]) end
end
