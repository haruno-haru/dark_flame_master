defmodule DarkFlameMaster.Benchmarks.LLM.Qwen4.Layout do
  @moduledoc """
  Single source of truth for Qwen4 model configuration, checkpoint key
  normalization, per-tensor quantization specs, GDN/QSA/PLE projection
  grouping, active-byte accounting, and normalized per-layer compile signatures.
  """

  import Bitwise

  alias DarkFlameMaster.QuantizedWeight

  # splitmix64 constants matching reference NGramEmbedding
  @mask64 0xFFFFFFFFFFFFFFFF
  @gamma64 0x9E3779B97F4A7C15
  @m1_64 0xBF58476D1CE4E5B9
  @m2_64 0x94D049BB133111EB
  @prime_1 10_007

  @doc false
  def json_get(map, key, default \\ nil) when is_map(map) do
    case Map.get(map, key) do
      nil -> default
      :null -> default
      val -> val
    end
  end

  @doc """
  Reads and normalizes `config.json` from a converted Qwen4 snapshot.
  """
  def read_config!(model_dir) do
    raw = model_dir |> Path.join("config.json") |> File.read!() |> :json.decode()

    unless is_map(raw) do
      raise ArgumentError, "config.json must decode to a JSON object"
    end

    text = json_get(raw, "text_config", raw)

    unless is_map(text) do
      raise ArgumentError, "config.json text_config must be a JSON object"
    end

    hidden_size = Map.fetch!(text, "hidden_size")
    num_layers = Map.fetch!(text, "num_hidden_layers")
    full_interval = json_get(text, "full_attention_interval", 4)

    unless is_integer(num_layers) and num_layers >= 1 do
      raise ArgumentError, "invalid num_hidden_layers #{inspect(num_layers)}"
    end

    layer_types =
      case json_get(text, "layer_types", nil) do
        raw_types when raw_types in [nil, []] ->
          unless is_integer(full_interval) and full_interval >= 1 do
            raise ArgumentError,
                  "invalid full_attention_interval #{inspect(full_interval)} (must be >= 1)"
          end

          for i <- 0..(num_layers - 1) do
            if rem(i + 1, full_interval) == 0, do: :full_attention, else: :linear_attention
          end

        list when is_list(list) and length(list) == num_layers ->
          Enum.map(list, fn
            "full_attention" -> :full_attention
            "linear_attention" -> :linear_attention
            other -> raise ArgumentError, "unsupported Qwen4 layer_type #{inspect(other)}"
          end)

        other ->
          raise ArgumentError,
                "invalid layer_types: expected a list of length #{num_layers}, got #{inspect(other)}"
      end

    rope_params =
      case json_get(text, "rope_parameters") do
        m when is_map(m) -> m
        _ -> %{}
      end

    head_dim = Map.fetch!(text, "head_dim")

    unless is_integer(head_dim) and head_dim >= 1 do
      raise ArgumentError, "invalid head_dim #{inspect(head_dim)}"
    end

    raw_prf =
      json_get(rope_params, "partial_rotary_factor") ||
        json_get(text, "partial_rotary_factor", 1.0)

    unless is_number(raw_prf) and raw_prf >= 0.0 and raw_prf <= 1.0 do
      raise ArgumentError, "invalid partial_rotary_factor #{inspect(raw_prf)}"
    end

    partial_rotary_factor = raw_prf * 1.0
    rotary_float = head_dim * partial_rotary_factor
    rotary_dim = round(rotary_float)

    if abs(rotary_float - rotary_dim) > 1.0e-6 or rotary_dim < 0 or rotary_dim > head_dim or
         rem(rotary_dim, 2) != 0 do
      raise ArgumentError,
            "invalid rotary_dim derived from head_dim=#{head_dim} and partial_rotary_factor=#{partial_rotary_factor}"
    end

    raw_rope_theta = json_get(rope_params, "rope_theta") || json_get(text, "rope_theta", 1.0e7)

    unless is_number(raw_rope_theta) and raw_rope_theta > 0.0 do
      raise ArgumentError, "invalid rope_theta #{inspect(raw_rope_theta)}"
    end

    rope_theta = raw_rope_theta * 1.0

    raw_eps = json_get(text, "rms_norm_eps", 1.0e-6)

    unless is_number(raw_eps) and raw_eps > 0.0 do
      raise ArgumentError, "invalid rms_norm_eps #{inspect(raw_eps)}"
    end

    rms_norm_eps = raw_eps * 1.0

    quant =
      case json_get(raw, "quantization") || json_get(raw, "quantization_config") do
        m when is_map(m) -> m
        _ -> %{}
      end

    raw_text_eos = json_get(text, "eos_token_id", json_get(raw, "eos_token_id", 248_044))

    eos_token_id =
      case raw_text_eos do
        [first | _] when is_integer(first) -> first
        id when is_integer(id) -> id
        other -> raise ArgumentError, "invalid eos_token_id #{inspect(other)}"
      end

    stop_token_ids =
      case json_get(raw, "eos_token_id", eos_token_id) do
        ids when is_list(ids) -> ids
        id when is_integer(id) -> [id]
        other -> raise ArgumentError, "invalid stop_token_ids #{inspect(other)}"
      end

    hc_count = Map.fetch!(text, "hc_count")
    hc_lowrank = Map.fetch!(text, "hc_lowrank")

    output_gate_type =
      case json_get(text, "output_gate_type") || json_get(text, "hidden_act", "sigmoid") do
        "sigmoid" -> :sigmoid
        "silu" -> :silu
        other -> raise ArgumentError, "unsupported output_gate_type #{inspect(other)}"
      end

    ngram_size = Map.fetch!(text, "ngram_size")
    heads_per_ngram = Map.fetch!(text, "heads_per_ngram")
    ple_embed_dim = Map.fetch!(text, "ple_embed_dim")
    ple_conv_kernel_size = json_get(text, "ple_conv_kernel_size", 4)
    ple_layer_ids = json_get(text, "ple_layer_ids", [])
    ple_storage = json_get(text, "ple_storage")
    seed = json_get(text, "seed", 1234)
    ngram_vocab_size_base = Map.fetch!(text, "ngram_vocab_size_base")
    vocab_size = Map.fetch!(text, "vocab_size")
    num_experts = Map.fetch!(text, "num_experts")
    num_experts_per_tok = Map.fetch!(text, "num_experts_per_tok")
    indexer_budget = Map.fetch!(text, "indexer_budget")
    indexer_compress_ratio = Map.fetch!(text, "indexer_compress_ratio")
    indexer_kv_heads = Map.fetch!(text, "indexer_kv_heads")
    bits = json_get(quant, "bits", 4)
    group_size = json_get(quant, "group_size", 64)
    quant_mode = parse_quant_mode!(json_get(quant, "mode", "affine"))
    quant_overrides = parse_quant_overrides!(quant, bits, group_size, quant_mode)

    cfg = %{
      model_type: json_get(raw, "model_type", "qwen4_moe"),
      hidden_size: hidden_size,
      num_hidden_layers: num_layers,
      layer_types: layer_types,
      hc_count: hc_count,
      hc_lowrank: hc_lowrank,
      rms_norm_eps: rms_norm_eps,
      vocab_size: vocab_size,
      tie_word_embeddings: json_get(text, "tie_word_embeddings", false) == true,
      eos_token_id: eos_token_id,
      stop_token_ids: stop_token_ids,
      output_gate_type: output_gate_type,
      linear_num_key_heads: Map.fetch!(text, "linear_num_key_heads"),
      linear_num_value_heads: Map.fetch!(text, "linear_num_value_heads"),
      linear_key_head_dim: Map.fetch!(text, "linear_key_head_dim"),
      linear_value_head_dim: Map.fetch!(text, "linear_value_head_dim"),
      linear_conv_kernel_dim: Map.fetch!(text, "linear_conv_kernel_dim"),
      num_attention_heads: Map.fetch!(text, "num_attention_heads"),
      num_key_value_heads: Map.fetch!(text, "num_key_value_heads"),
      head_dim: head_dim,
      partial_rotary_factor: partial_rotary_factor,
      rotary_dim: rotary_dim,
      rope_theta: rope_theta,
      indexer_n_heads: Map.fetch!(text, "indexer_n_heads"),
      indexer_kv_heads: indexer_kv_heads,
      indexer_head_dim: Map.fetch!(text, "indexer_head_dim"),
      indexer_budget: indexer_budget,
      indexer_compress_ratio: indexer_compress_ratio,
      num_experts: num_experts,
      num_experts_per_tok: num_experts_per_tok,
      moe_intermediate_size: Map.fetch!(text, "moe_intermediate_size"),
      shared_expert_intermediate_size: Map.fetch!(text, "shared_expert_intermediate_size"),
      ple_layer_ids: ple_layer_ids,
      ple_storage: ple_storage,
      ple_embed_dim: ple_embed_dim,
      ple_conv_kernel_size: ple_conv_kernel_size,
      ngram_size: ngram_size,
      heads_per_ngram: heads_per_ngram,
      ngram_vocab_size_base: ngram_vocab_size_base,
      seed: seed,
      bits: bits,
      group_size: group_size,
      quant_mode: quant_mode,
      quant_overrides: quant_overrides
    }

    validate_config!(cfg)
  end

  @doc false
  def parse_quant_mode!("affine"), do: :affine
  def parse_quant_mode!(:affine), do: :affine
  def parse_quant_mode!("symmetric"), do: :symmetric
  def parse_quant_mode!(:symmetric), do: :symmetric

  def parse_quant_mode!(other) do
    raise ArgumentError, "unsupported quantization mode #{inspect(other)}"
  end

  defp parse_quant_overrides!(quant, default_bits, default_group_size, default_mode)
       when is_map(quant) do
    Enum.reduce(quant, %{}, fn
      {k, v}, acc when is_binary(k) and is_map(v) ->
        case normalize_checkpoint_key(k) do
          :ignore ->
            acc

          {:ok, norm_key} ->
            spec = %{
              bits: json_get(v, "bits", default_bits),
              group_size: json_get(v, "group_size", default_group_size),
              mode: parse_quant_mode!(json_get(v, "mode", default_mode))
            }

            Map.put(acc, norm_key, spec)
        end

      _, acc ->
        acc
    end)
  end

  @doc false
  def normalize_checkpoint_key(key) when is_binary(key) do
    cond do
      String.starts_with?(key, "vision_tower.") or
        String.starts_with?(key, "visual.") or
        String.starts_with?(key, "model.visual.") or
        String.starts_with?(key, "model.vision_tower.") or
        String.starts_with?(key, "mtp.") or
          String.starts_with?(key, "language_model.mtp.") ->
        :ignore

      String.starts_with?(key, "model.language_model.") ->
        {:ok, "model." <> String.replace_prefix(key, "model.language_model.", "")}

      String.starts_with?(key, "language_model.") ->
        {:ok, String.replace_prefix(key, "language_model.", "")}

      true ->
        {:ok, key}
    end
  end

  @doc false
  def tensor_quant_spec(cfg, prefix) when is_map(cfg) and is_binary(prefix) do
    overrides = Map.get(cfg, :quant_overrides, %{})

    case Map.get(overrides, prefix) do
      %{bits: _, group_size: _, mode: _} = spec ->
        spec

      nil ->
        %{
          bits: Map.get(cfg, :bits, 4),
          group_size: Map.get(cfg, :group_size, 64),
          mode: Map.get(cfg, :quant_mode, :affine)
        }
    end
  end

  @doc false
  def validate_config!(cfg) when is_map(cfg) do
    unless cfg.indexer_kv_heads == 1 do
      raise ArgumentError,
            "unsupported indexer_kv_heads #{inspect(cfg.indexer_kv_heads)} (requires indexer_kv_heads == 1)"
    end

    for {field, min_val} <- [
          {:hidden_size, 1},
          {:num_hidden_layers, 1},
          {:hc_count, 1},
          {:hc_lowrank, 1},
          {:vocab_size, 1},
          {:linear_num_key_heads, 1},
          {:linear_num_value_heads, 1},
          {:linear_key_head_dim, 1},
          {:linear_value_head_dim, 1},
          {:linear_conv_kernel_dim, 2},
          {:num_attention_heads, 1},
          {:num_key_value_heads, 1},
          {:head_dim, 1},
          {:indexer_n_heads, 1},
          {:indexer_head_dim, 1},
          {:indexer_compress_ratio, 1},
          {:indexer_budget, 1},
          {:num_experts, 1},
          {:num_experts_per_tok, 1},
          {:moe_intermediate_size, 1},
          {:shared_expert_intermediate_size, 1},
          {:ple_embed_dim, 1},
          {:ple_conv_kernel_size, 2},
          {:ngram_size, 2},
          {:heads_per_ngram, 1},
          {:ngram_vocab_size_base, 2}
        ] do
      val = Map.get(cfg, field)

      unless is_integer(val) and val >= min_val do
        raise ArgumentError, "invalid #{field} #{inspect(val)} (expected integer >= #{min_val})"
      end
    end

    unless is_integer(cfg.seed) do
      raise ArgumentError, "invalid seed #{inspect(cfg.seed)} (expected integer)"
    end

    unless cfg.bits in [3, 4, 6, 8] do
      raise ArgumentError,
            "unsupported quantization bits #{inspect(cfg.bits)} (expected 3, 4, 6, or 8)"
    end

    unless cfg.group_size in [32, 64, 128] do
      raise ArgumentError,
            "unsupported quantization group_size #{inspect(cfg.group_size)} (expected 32, 64, or 128)"
    end

    for {mod_key, spec} <- Map.get(cfg, :quant_overrides, %{}) do
      unless spec.bits in [3, 4, 6, 8] do
        raise ArgumentError,
              "unsupported quantization bits #{inspect(spec.bits)} for #{mod_key} (expected 3, 4, 6, or 8)"
      end

      unless spec.group_size in [32, 64, 128] do
        raise ArgumentError,
              "unsupported quantization group_size #{inspect(spec.group_size)} for #{mod_key} (expected 32, 64, or 128)"
      end

      unless spec.mode in [:affine, :symmetric] do
        raise ArgumentError,
              "unsupported quantization mode #{inspect(spec.mode)} for #{mod_key}"
      end
    end

    unless rem(cfg.linear_num_value_heads, cfg.linear_num_key_heads) == 0 do
      raise ArgumentError,
            "linear_num_value_heads (#{cfg.linear_num_value_heads}) must be divisible by linear_num_key_heads (#{cfg.linear_num_key_heads})"
    end

    unless rem(cfg.num_attention_heads, cfg.num_key_value_heads) == 0 do
      raise ArgumentError,
            "num_attention_heads (#{cfg.num_attention_heads}) must be divisible by num_key_value_heads (#{cfg.num_key_value_heads})"
    end

    if cfg.indexer_budget < cfg.indexer_compress_ratio or
         rem(cfg.indexer_budget, cfg.indexer_compress_ratio) != 0 do
      raise ArgumentError,
            "invalid indexer_budget #{cfg.indexer_budget} for indexer_compress_ratio #{cfg.indexer_compress_ratio}"
    end

    if cfg.num_experts_per_tok > cfg.num_experts do
      raise ArgumentError,
            "invalid num_experts_per_tok #{inspect(cfg.num_experts_per_tok)} for num_experts=#{cfg.num_experts}"
    end

    unless is_integer(cfg.eos_token_id) and cfg.eos_token_id >= 0 and
             cfg.eos_token_id < cfg.vocab_size do
      raise ArgumentError,
            "invalid eos_token_id #{inspect(cfg.eos_token_id)} for vocab_size=#{cfg.vocab_size}"
    end

    unless is_list(cfg.stop_token_ids) and
             Enum.all?(cfg.stop_token_ids, &(is_integer(&1) and &1 >= 0 and &1 < cfg.vocab_size)) do
      raise ArgumentError,
            "invalid stop_token_ids #{inspect(cfg.stop_token_ids)} for vocab_size=#{cfg.vocab_size}"
    end

    unless is_list(cfg.ple_layer_ids) and
             Enum.all?(
               cfg.ple_layer_ids,
               &(is_integer(&1) and &1 >= 1 and &1 <= cfg.num_hidden_layers)
             ) and
             length(Enum.uniq(cfg.ple_layer_ids)) == length(cfg.ple_layer_ids) do
      raise ArgumentError,
            "invalid ple_layer_ids #{inspect(cfg.ple_layer_ids)} for num_hidden_layers=#{cfg.num_hidden_layers} (must be unique 1-based layer IDs)"
    end

    if cfg.ple_layer_ids != [] and cfg.ngram_size != 3 do
      raise ArgumentError,
            "unsupported ngram_size #{inspect(cfg.ngram_size)} (PLE requires ngram_size == 3)"
    end

    if cfg.heads_per_ngram > 16 do
      raise ArgumentError,
            "invalid heads_per_ngram #{inspect(cfg.heads_per_ngram)} (expected 1..16)"
    end

    ngram_heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram

    if ngram_heads < 1 or ngram_heads > 16 do
      raise ArgumentError,
            "invalid ngram_heads #{ngram_heads} derived from ngram_size=#{cfg.ngram_size}, heads_per_ngram=#{cfg.heads_per_ngram} (expected 1..16)"
    end

    if rem(cfg.ple_embed_dim, ngram_heads) != 0 do
      raise ArgumentError,
            "invalid ple_embed_dim #{cfg.ple_embed_dim}: must be divisible by ngram_heads (#{ngram_heads})"
    end

    ple_head_dim = div(cfg.ple_embed_dim, ngram_heads)

    if cfg.ple_layer_ids != [] and rem(ple_head_dim, 32) != 0 do
      raise ArgumentError,
            "invalid ple_head_dim #{ple_head_dim}: PLE requires divisibility by 32"
    end

    ple_layers =
      cfg.ple_layer_ids
      |> Enum.with_index()
      |> Map.new(fn {one_based_id, ple_idx} -> {one_based_id - 1, ple_idx} end)

    Map.merge(cfg, %{
      hc_dim: cfg.hc_count * cfg.hidden_size,
      indexer_block_topk: div(cfg.indexer_budget, cfg.indexer_compress_ratio),
      ple_layers: ple_layers,
      ple_head_dim: ple_head_dim,
      ple_short_conv_state_len: (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size,
      ngram_heads: ngram_heads
    })
  end

  ## Projection Grouping (Single Source of Truth for Validation & Loading)

  @doc false
  def gdn_in_proj_groups(lp, cfg) do
    key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim
    val_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim
    c_rows = 2 * key_dim + val_dim
    z_rows = val_dim
    a_rows = cfg.linear_num_value_heads
    b_rows = cfg.linear_num_value_heads
    h = cfg.hidden_size

    p_qkv = "#{lp}.in_proj_qkv"
    p_z = "#{lp}.in_proj_z"
    p_a = "#{lp}.in_proj_a"
    p_b = "#{lp}.in_proj_b"
    s_qkv = tensor_quant_spec(cfg, p_qkv)
    s_z = tensor_quant_spec(cfg, p_z)
    s_a = tensor_quant_spec(cfg, p_a)
    s_b = tensor_quant_spec(cfg, p_b)

    cond do
      s_qkv == s_z and s_z == s_a and s_a == s_b ->
        {:fused1, {[p_qkv, p_z, p_a, p_b], [c_rows, z_rows, a_rows, b_rows], h}}

      s_qkv == s_z and s_a == s_b ->
        {:fused2, {[p_qkv, p_z], [c_rows, z_rows], h}, {[p_a, p_b], [a_rows, b_rows], h}}

      true ->
        {:split4, [{p_qkv, {c_rows, h}}, {p_z, {z_rows, h}}, {p_a, {a_rows, h}}, {p_b, {b_rows, h}}]}
    end
  end

  @doc false
  def qsa_in_proj_groups(ap, cfg) do
    q_rows = cfg.num_attention_heads * 2 * cfg.head_dim
    kv_rows = cfg.num_key_value_heads * cfg.head_dim
    idx_rows = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim
    h = cfg.hidden_size

    p_q = "#{ap}.q_proj"
    p_k = "#{ap}.k_proj"
    p_v = "#{ap}.v_proj"
    p_idx = "#{ap}.indexer.index_qk_proj"
    s_q = tensor_quant_spec(cfg, p_q)
    s_k = tensor_quant_spec(cfg, p_k)
    s_v = tensor_quant_spec(cfg, p_v)
    s_idx = tensor_quant_spec(cfg, p_idx)

    cond do
      s_q == s_k and s_k == s_v and s_v == s_idx ->
        {:fused1, {[p_q, p_k, p_v, p_idx], [q_rows, kv_rows, kv_rows, idx_rows], h}}

      s_q == s_k and s_k == s_v ->
        {:fused2, {[p_q, p_k, p_v], [q_rows, kv_rows, kv_rows], h}, {p_idx, {idx_rows, h}}}

      true ->
        {:split4,
         [{p_q, {q_rows, h}}, {p_k, {kv_rows, h}}, {p_v, {kv_rows, h}}, {p_idx, {idx_rows, h}}]}
    end
  end

  @doc false
  def ple_kv_proj_group(pp, cfg) do
    p_k = "#{pp}.key_proj"
    p_v = "#{pp}.value_proj"

    if tensor_quant_spec(cfg, p_k) == tensor_quant_spec(cfg, p_v) do
      {:fused, [p_k, p_v], [cfg.hc_dim, cfg.hidden_size], cfg.ple_embed_dim}
    else
      {:split, {p_k, {cfg.hc_dim, cfg.ple_embed_dim}},
       {p_v, {cfg.hidden_size, cfg.ple_embed_dim}}}
    end
  end

  ## N-Gram Math Helpers

  @doc """
  Computes exact `splitmix64`-derived odd N-gram hash multipliers for `ple_layer_index`.
  """
  def ngram_multipliers(cfg, ple_layer_index \\ 0) do
    unless is_integer(cfg.ngram_size) and cfg.ngram_size >= 2 and
             is_integer(cfg.vocab_size) and cfg.vocab_size >= 1 and
             is_integer(cfg.seed) and is_integer(ple_layer_index) and ple_layer_index >= 0 do
      raise ArgumentError, "invalid ngram_multipliers config or ple_layer_index"
    end

    half = max(1, div(div(0x7FFFFFFFFFFFFFFF, max(cfg.vocab_size, 1)), 2))
    seed = cfg.seed + @prime_1 * ple_layer_index

    for i <- 0..(cfg.ngram_size - 1) do
      v = band(seed + @gamma64 * (i + 1), @mask64)
      2 * rem(splitmix64(v), half) + 1
    end
  end

  @doc """
  Computes the exact per-head prime N-gram table row counts for `ple_layer_index`.
  """
  def ngram_head_vocab_sizes(cfg, ple_layer_index \\ 0) do
    unless is_integer(cfg.ngram_heads) and cfg.ngram_heads >= 1 and cfg.ngram_heads <= 16 and
             is_integer(cfg.ngram_vocab_size_base) and cfg.ngram_vocab_size_base >= 2 and
             is_integer(ple_layer_index) and ple_layer_index >= 0 do
      raise ArgumentError, "invalid ngram_head_vocab_sizes config or ple_layer_index"
    end

    for h <- 0..(cfg.ngram_heads - 1) do
      g = ple_layer_index * cfg.ngram_heads + h
      nth_prime_after(cfg.ngram_vocab_size_base - 1, g + 1)
    end
  end

  defp splitmix64(v) do
    v = band(v + @gamma64, @mask64)
    v = band(bxor(v, bsr(v, 30)) * @m1_64, @mask64)
    v = band(bxor(v, bsr(v, 27)) * @m2_64, @mask64)
    band(bxor(v, bsr(v, 31)), @mask64)
  end

  defp nth_prime_after(start, count)
       when is_integer(start) and is_integer(count) and count >= 0 do
    do_nth_prime(start, count)
  end

  defp do_nth_prime(p, 0), do: p

  defp do_nth_prime(p, remaining) when is_integer(remaining) and remaining > 0 do
    nxt = next_prime(p + 1)
    do_nth_prime(nxt, remaining - 1)
  end

  defp next_prime(n) do
    if prime?(n), do: n, else: next_prime(n + 1)
  end

  defp prime?(n) when n < 2, do: false
  defp prime?(2), do: true
  defp prime?(n) when rem(n, 2) == 0, do: false

  defp prime?(n) do
    limit = trunc(:math.sqrt(n))
    check_odd_divisors(n, 3, limit)
  end

  defp check_odd_divisors(_n, d, limit) when d > limit, do: true
  defp check_odd_divisors(n, d, _limit) when rem(n, d) == 0, do: false
  defp check_odd_divisors(n, d, limit), do: check_odd_divisors(n, d + 2, limit)

  ## Active-Byte Accounting

  @doc false
  def compute_active_decode_bytes(store, cfg, ple_store \\ :legacy_tables) do
    entries = store.entries

    {embed_bytes, ple_ngram_bytes, switch_bytes} =
      Enum.reduce(entries, {0, 0, 0}, fn {k, meta}, {eb, pb, sb} ->
        cond do
          String.starts_with?(k, "model.embed_tokens.") ->
            {eb + meta.byte_len, pb, sb}

          String.contains?(k, ".ngram_embedding.") ->
            {eb, pb + meta.byte_len, sb}

          String.contains?(k, ".switch_mlp.") ->
            {eb, pb, sb + meta.byte_len}

          true ->
            {eb, pb, sb}
        end
      end)

    non_sparse = store.total_bytes - embed_bytes - ple_ngram_bytes - switch_bytes
    tied_lm_head_bytes = if Map.get(cfg, :tie_word_embeddings, false), do: embed_bytes, else: 0
    active_switch = div(switch_bytes * cfg.num_experts_per_tok, cfg.num_experts)
    embed_row = div(embed_bytes, cfg.vocab_size)
    ple_row = compute_ple_active_row_bytes(cfg, ple_store, ple_ngram_bytes)

    {non_sparse + tied_lm_head_bytes + active_switch + embed_row + ple_row, ple_ngram_bytes}
  end

  defp compute_ple_active_row_bytes(cfg, {:ple_store, m}, ple_ngram_bytes) do
    ple_count = ple_layer_count(cfg, ple_ngram_bytes)
    ple_count * cfg.ngram_heads * ple_single_row_bytes(cfg.ple_head_dim, m.bits, m.group_size, m.mode)
  end

  defp compute_ple_active_row_bytes(cfg, _legacy, ple_ngram_bytes) do
    case Map.fetch(cfg, :ple_layer_ids) do
      {:ok, ids} when is_list(ids) ->
        Enum.reduce(ids, 0, fn one_based_id, acc ->
          layer_idx = one_based_id - 1
          pp = "model.layers.#{layer_idx}.ple"

          Enum.reduce(0..(cfg.ngram_heads - 1), acc, fn head_i, h_acc ->
            spec = tensor_quant_spec(cfg, "#{pp}.ple_embedding.ngram_embedding.#{head_i}")
            h_acc + ple_single_row_bytes(cfg.ple_head_dim, spec.bits, spec.group_size, spec.mode)
          end)
        end)

      _ ->
        ple_count = ple_layer_count(cfg, ple_ngram_bytes)
        bits = Map.get(cfg, :bits, 4)
        gs = Map.get(cfg, :group_size, 64)
        mode = Map.get(cfg, :quant_mode, :affine)
        ple_count * cfg.ngram_heads * ple_single_row_bytes(cfg.ple_head_dim, bits, gs, mode)
    end
  end

  defp ple_layer_count(cfg, ple_ngram_bytes) do
    case Map.fetch(cfg, :ple_layer_ids) do
      {:ok, ids} when is_list(ids) -> length(ids)
      _ -> if(ple_ngram_bytes > 0, do: 1, else: 0)
    end
  end

  defp ple_single_row_bytes(head_dim, bits, group_size, mode) do
    meta_bytes_per_group = if mode == :symmetric, do: 2, else: 4
    div(head_dim * bits, 8) + div(head_dim, group_size) * meta_bytes_per_group
  end

  ## Normalized Compile Signatures & Options

  @doc """
  Returns a normalized, structurally comparable compile signature for a layer's
  weights, attention type, and optional PLE entry.

  Two layers with equal signatures share an identical `Dynamic.Schema` and can
  reuse the same compiled Metal 4 closure safely.
  """
  def layer_signature(layer_weights, layer_type, ple_entry \\ nil) do
    base = {layer_type, tensor_signature(layer_weights)}

    case ple_entry do
      nil -> base
      entry -> {base, ple_signature(entry)}
    end
  end

  @doc false
  def ple_signature(nil), do: nil

  def ple_signature(ple_entry) when is_map(ple_entry) do
    {
      Map.get(ple_entry, :offloaded?, false) == true,
      Map.get(ple_entry, :ple_quant),
      tensor_signature(Map.get(ple_entry, :weights))
    }
  end

  @doc false
  def tensor_signature(%QuantizedWeight{
        packed: p,
        scales: s,
        biases: b,
        bits: bits,
        group_size: gs,
        mode: mode
      }) do
    {:qw, bits, gs, mode, tensor_signature(p), tensor_signature(s), tensor_signature(b)}
  end

  def tensor_signature(%Nx.Tensor{shape: shape, type: type}), do: {:t, shape, type}
  def tensor_signature(nil), do: nil

  def tensor_signature(tuple) when is_tuple(tuple) do
    tuple |> Tuple.to_list() |> Enum.map(&tensor_signature/1) |> List.to_tuple()
  end

  def tensor_signature(list) when is_list(list) do
    Enum.map(list, &tensor_signature/1)
  end

  def tensor_signature(%{spec_sig: spec_sig}), do: {:offloaded_moe_meta, spec_sig}
  def tensor_signature(_opaque), do: :opaque

  @doc false
  def base_opts(cfg) do
    [
      hidden_size: cfg.hidden_size,
      hc_count: cfg.hc_count,
      hc_lowrank: cfg.hc_lowrank,
      rms_norm_eps: cfg.rms_norm_eps,
      eos_token_id: cfg.eos_token_id,
      output_gate_type: cfg.output_gate_type,
      linear_num_key_heads: cfg.linear_num_key_heads,
      linear_num_value_heads: cfg.linear_num_value_heads,
      linear_key_head_dim: cfg.linear_key_head_dim,
      linear_value_head_dim: cfg.linear_value_head_dim,
      num_attention_heads: cfg.num_attention_heads,
      num_key_value_heads: cfg.num_key_value_heads,
      head_dim: cfg.head_dim,
      rotary_dim: cfg.rotary_dim,
      rope_theta: cfg.rope_theta,
      indexer_n_heads: cfg.indexer_n_heads,
      indexer_head_dim: cfg.indexer_head_dim,
      indexer_compress_ratio: cfg.indexer_compress_ratio,
      indexer_block_topk: cfg.indexer_block_topk,
      indexer_budget: cfg.indexer_budget,
      num_experts_per_tok: cfg.num_experts_per_tok,
      ngram_size: cfg.ngram_size,
      heads_per_ngram: cfg.heads_per_ngram,
      ngram_heads: cfg.ngram_heads,
      ple_embed_dim: cfg.ple_embed_dim,
      ple_head_dim: cfg.ple_head_dim,
      group_size: cfg.group_size,
      quant_mode: cfg.quant_mode,
      last_token_only?: false
    ]
  end

  @doc false
  def ple_opts_for(cfg, ple_entry) do
    if cfg.ngram_size != 3 or not is_list(ple_entry.multipliers) or
         length(ple_entry.multipliers) != 3 do
      raise ArgumentError,
            "PLE requires ngram_size == 3 and 3 multipliers, got ngram_size=#{inspect(cfg.ngram_size)}, multipliers=#{inspect(ple_entry.multipliers)}"
    end

    opts =
      base_opts(cfg)
      |> Keyword.put(:ple_table_rows, ple_entry.table_rows)
      |> Keyword.put(:ple_multipliers, ple_entry.multipliers)

    case Map.get(ple_entry, :ple_quant) do
      %{group_size: gs, mode: mode} ->
        opts
        |> Keyword.put(:group_size, gs)
        |> Keyword.put(:quant_mode, mode)

      _ ->
        opts
    end
  end

  @doc false
  def check_ple_ngram_opts!(opts) do
    ngram_size = Keyword.get(opts, :ngram_size, 3)
    mults = Keyword.fetch!(opts, :ple_multipliers)

    unless ngram_size == 3 and is_list(mults) and length(mults) == 3 do
      raise ArgumentError,
            "ple_sublayer requires ngram_size == 3 and 3 multipliers, got ngram_size=#{inspect(ngram_size)}, multipliers=#{inspect(mults)}"
    end

    mults
  end

  @doc false
  def layer_state_templates(cfg, max_seq) do
    conv_dim =
      cfg.linear_num_key_heads * cfg.linear_key_head_dim * 2 +
        cfg.linear_num_value_heads * cfg.linear_value_head_dim

    %{
      gdn_conv:
        Nx.template({1, cfg.linear_conv_kernel_dim - 1, conv_dim}, :bf16) |> Nx.donatable(),
      gdn_rec:
        Nx.template(
          {1, cfg.linear_num_value_heads, cfg.linear_value_head_dim, cfg.linear_key_head_dim},
          :f32
        )
        |> Nx.donatable(),
      qsa_kv:
        Nx.template({1, cfg.num_key_value_heads, max_seq, cfg.head_dim}, :bf16) |> Nx.donatable(),
      idx_k: Nx.template({1, max_seq, cfg.indexer_head_dim}, :bf16) |> Nx.donatable(),
      ple_conv:
        Nx.template({1, cfg.ple_short_conv_state_len, cfg.hc_dim}, :bf16) |> Nx.donatable(),
      ple_hist: Nx.template({1, 2}, :s64) |> Nx.donatable()
    }
  end
end
