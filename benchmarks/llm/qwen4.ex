defmodule DarkFlameMaster.Benchmarks.LLM.Qwen4 do
  @moduledoc """
  End-to-end 40-layer Qwen4 hybrid MoE (GatedDeltaNet + QSA + PLE + GatedResidual)
  inference harness built strictly on parameterized DarkFlameMaster Metal 4 primitives.

  All model-specific dimensions, checkpoint layout, N-gram PLE hashing, and
  superblock assembly live exclusively in this benchmark harness.
  """

  import Bitwise
  import Nx.Defn

  alias Benchmarks.LLM.Safetensors

  alias DarkFlameMaster.{
    Attention,
    Backend,
    Donation,
    Dynamic,
    GPU,
    Metal4Plan,
    NN,
    Quantization,
    Recurrence,
    Speculative,
    TieredTable
  }

  alias DarkFlameMaster.Speculative.{
    DraftAhead,
    NeuralDrafter,
    PromptLookup,
    VerifyBudget,
    VerifyTree
  }

  @default_repo_id "mlx-community/Qwen4-35B-A3B-4bit-text"
  @default_gpu_memory_limit 36_000_000_000

  @doc false
  def default_gpu_memory_limit, do: @default_gpu_memory_limit

  # splitmix64 constants matching reference NGramEmbedding
  @mask64 0xFFFFFFFFFFFFFFFF
  @gamma64 0x9E3779B97F4A7C15
  @m1_64 0xBF58476D1CE4E5B9
  @m2_64 0x94D049BB133111EB
  @prime_1 10_007
  @m4_noop_plan <<0x344D4644::unsigned-little-32, 2::unsigned-little-32, 0::unsigned-little-32,
                  0::unsigned-little-32, 0::unsigned-little-64>>

  @doc """
  Returns the default HuggingFace repository ID for `Qwen4-35B-A3B-4bit-text`.
  """
  def default_repo_id, do: @default_repo_id

  ## Config & N-Gram Math Helpers

  defp json_get(map, key, default \\ nil) when is_map(map) do
    case Map.get(map, key) do
      nil -> default
      :null -> default
      val -> val
    end
  end

  @doc """
  Reads and normalizes `config.json` from a converted `Qwen4-35B-A3B-4bit-text` snapshot.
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

  defp parse_quant_mode!("affine"), do: :affine
  defp parse_quant_mode!(:affine), do: :affine
  defp parse_quant_mode!("symmetric"), do: :symmetric
  defp parse_quant_mode!(:symmetric), do: :symmetric

  defp parse_quant_mode!(other) do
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

  ## Direct Streaming Multi-Shard Loader (Zero BEAM Double-Copy, Page-Aligned GPU Weights)

  @doc """
  Streams the entire 40-layer `Qwen4-35B-A3B-4bit-text` checkpoint directly from safetensors
  shards into exact page-aligned `DFM_ALLOC_PERSISTENT_WEIGHT` GPU buffers.

  Configures GPU memory/cache limits before allocating weights so unified-memory systems
  with a 70% default soft cap do not reject the 31.26 GB checkpoint.
  """
  def load_model!(model_dir, opts \\ []) do
    t0 = System.monotonic_time(:microsecond)
    device_id = Keyword.get(opts, :device_id, 0)
    gpu_memory_limit = Keyword.get(opts, :gpu_memory_limit, @default_gpu_memory_limit)
    gpu_cache_limit = Keyword.get(opts, :gpu_cache_limit, 0)
    io_concurrency = Keyword.get(opts, :io_concurrency, 4)

    cfg = read_config!(model_dir)
    store = model_dir |> Safetensors.open!() |> normalize_store()
    ple_store = read_ple_store_manifest!(store.model_dir, cfg)

    gpu_limit_opts = [
      device_id: device_id,
      gpu_memory_limit: gpu_memory_limit,
      gpu_cache_limit: gpu_cache_limit
    ]

    {orig_limits, device_total} =
      case GPU.memory_info(gpu_limit_opts) do
        {:ok, info} ->
          {{info.memory_limit, info.cache_limit}, Map.get(info, :device_total, 0)}

        {:error, reason} ->
          raise RuntimeError,
                "failed to query GPU memory info before loading model: #{inspect(reason)}"
      end

    {ple_offload?, ple_cache_mib} =
      resolve_effective_ple_offload!(
        opts,
        cfg,
        store,
        ple_store,
        device_total
      )

    validate_converted_checkpoint!(store, cfg, ple_store)

    :ok =
      Safetensors.configure_gpu_memory_limits!(
        Keyword.put(gpu_limit_opts, :free_pooled_memory, true)
      )

    gpu_opts = [device_id: device_id, alloc_mode: :persistent_weight]

    {embed_qw, final_hc, lm_head_qw, ple_by_layer, layers} =
      try do
        embed_qw = load_qw_gpu!(store, "model.embed_tokens", cfg, gpu_opts)

        try do
          final_hc = load_hc_gpu!(store, "model.hyper_connection_mixer", cfg, gpu_opts, true)

          try do
            lm_head_qw =
              if cfg.tie_word_embeddings do
                embed_qw
              else
                load_qw_gpu!(store, "lm_head", cfg, gpu_opts)
              end

            try do
              # Load PLE paired arenas on GPU or open storage-backed TieredTable handles
              ple_by_layer =
                cfg.ple_layers
                |> Enum.sort_by(&elem(&1, 0))
                |> Enum.reduce(%{}, fn {layer_idx, ple_idx}, acc ->
                  try do
                    entry =
                      cond do
                        ple_offload? and match?({:ple_store, _}, ple_store) ->
                          {:ple_store, manifest} = ple_store

                          load_ple_store_tiered!(
                            store,
                            layer_idx,
                            ple_idx,
                            cfg,
                            manifest,
                            gpu_opts,
                            ple_cache_mib
                          )

                        ple_offload? ->
                          load_ple_tiered!(
                            store,
                            layer_idx,
                            ple_idx,
                            cfg,
                            gpu_opts,
                            ple_cache_mib
                          )

                        true ->
                          load_ple_gpu!(store, layer_idx, ple_idx, cfg, gpu_opts, io_concurrency)
                      end

                    Map.put(acc, layer_idx, entry)
                  rescue
                    e ->
                      deallocate_loaded_tensors(acc)
                      reraise e, __STACKTRACE__
                  catch
                    kind, reason ->
                      deallocate_loaded_tensors(acc)
                      :erlang.raise(kind, reason, __STACKTRACE__)
                  end
                end)

              try do
                # Stream all layers directly via DirtyIO pread (parallelized across shards)
                layers =
                  run_parallel_load!(0..(cfg.num_hidden_layers - 1), io_concurrency, fn idx ->
                    layer_type = Enum.at(cfg.layer_types, idx)
                    load_layer_gpu!(store, idx, layer_type, cfg, gpu_opts)
                  end)

                {embed_qw, final_hc, lm_head_qw, ple_by_layer, layers}
              rescue
                e ->
                  deallocate_loaded_tensors(ple_by_layer)
                  reraise e, __STACKTRACE__
              catch
                kind, reason ->
                  deallocate_loaded_tensors(ple_by_layer)
                  :erlang.raise(kind, reason, __STACKTRACE__)
              end
            rescue
              e ->
                if not cfg.tie_word_embeddings, do: deallocate_loaded_tensors(lm_head_qw)
                reraise e, __STACKTRACE__
            catch
              kind, reason ->
                if not cfg.tie_word_embeddings, do: deallocate_loaded_tensors(lm_head_qw)
                :erlang.raise(kind, reason, __STACKTRACE__)
            end
          rescue
            e ->
              deallocate_loaded_tensors(final_hc)
              reraise e, __STACKTRACE__
          catch
            kind, reason ->
              deallocate_loaded_tensors(final_hc)
              :erlang.raise(kind, reason, __STACKTRACE__)
          end
        rescue
          e ->
            deallocate_loaded_tensors(embed_qw)
            reraise e, __STACKTRACE__
        catch
          kind, reason ->
            deallocate_loaded_tensors(embed_qw)
            :erlang.raise(kind, reason, __STACKTRACE__)
        end
      rescue
        e ->
          restore_gpu_limits(orig_limits, device_id)
          reraise e, __STACKTRACE__
      catch
        kind, reason ->
          restore_gpu_limits(orig_limits, device_id)
          :erlang.raise(kind, reason, __STACKTRACE__)
      end

    {decode_weight_bytes, ple_bytes} = compute_active_decode_bytes(store, cfg, ple_store)
    t1 = System.monotonic_time(:microsecond)

    %{
      config: cfg,
      device_id: device_id,
      gpu_limit_opts: gpu_limit_opts,
      embed: embed_qw,
      ple: ple_by_layer,
      ple_offload: ple_offload?,
      ple_cache_mib: ple_cache_mib,
      layers: layers,
      final_hc: final_hc,
      lm_head: lm_head_qw,
      weight_bytes: store.total_bytes,
      ple_bytes: ple_bytes,
      decode_weight_bytes: decode_weight_bytes,
      load_ms: (t1 - t0) / 1000.0
    }
  end

  defp normalize_store(%{entries: entries} = store) do
    has_vlm_prefix? =
      Enum.any?(Map.keys(entries), fn k ->
        String.starts_with?(k, "language_model.") or
          String.starts_with?(k, "model.language_model.")
      end)

    needs_norm? =
      Enum.any?(Map.keys(entries), fn k ->
        normalize_checkpoint_key(k) != {:ok, k}
      end)

    store =
      if needs_norm? do
        {norm_entries, total_bytes} =
          Enum.reduce(entries, {%{}, 0}, fn {k, meta}, {acc, bytes} ->
            case normalize_checkpoint_key(k) do
              :ignore ->
                {acc, bytes}

              {:ok, norm_k} ->
                if Map.has_key?(acc, norm_k) do
                  raise ArgumentError,
                        "checkpoint prefix normalization collision on #{inspect(norm_k)} (from #{inspect(k)})"
                end

                {Map.put(acc, norm_k, meta), bytes + meta.byte_len}
            end
          end)

        %{store | entries: norm_entries, total_bytes: total_bytes}
      else
        store
      end

    has_sep_block_inject? =
      Enum.any?(Map.keys(store.entries), &String.ends_with?(&1, ".block_inject_weight.weight"))

    Map.put(store, :fold_one?, has_vlm_prefix? or has_sep_block_inject?)
  end

  @doc false
  def read_ple_store_manifest!(model_dir, cfg) do
    manifest_rel =
      case Map.get(cfg, :ple_storage) do
        %{"manifest" => m} when is_binary(m) and m != "" -> m
        _ -> "ple-store.json"
      end

    validate_relative_file_path!(manifest_rel, "ple_storage.manifest")
    manifest_path = Path.join(model_dir, manifest_rel)

    if File.regular?(manifest_path) do
      raw = manifest_path |> File.read!() |> :json.decode()

      unless is_map(raw) do
        raise ArgumentError, "ple-store manifest #{manifest_path} must decode to a JSON object"
      end

      layout = json_get(raw, "layout", "safetensors_ranges")

      unless layout == "safetensors_ranges" do
        raise ArgumentError,
              "unsupported ple-store layout #{inspect(layout)} in #{manifest_path}"
      end

      source_root = json_get(raw, "source_root", ".")
      validate_relative_dir_path!(source_root, "ple-store.source_root")
      base_dir = Path.expand(source_root, model_dir)

      row_width = Map.fetch!(raw, "row_width")
      row_count = Map.fetch!(raw, "row_count")
      q = Map.fetch!(raw, "quantization")
      bits = Map.fetch!(q, "bits")
      group_size = Map.fetch!(q, "group_size")
      mode = parse_quant_mode!(Map.fetch!(q, "mode"))

      unless bits in [4, 8] and group_size in [32, 64, 128] do
        raise ArgumentError,
              "unsupported ple-store quantization bits=#{inspect(bits)} group_size=#{inspect(group_size)}"
      end

      unless is_integer(row_width) and row_width > 0 and rem(row_width, group_size) == 0 do
        raise ArgumentError,
              "invalid ple-store row_width=#{inspect(row_width)} for group_size=#{group_size}"
      end

      unless is_integer(row_count) and row_count > 0 do
        raise ArgumentError, "invalid ple-store row_count=#{inspect(row_count)}"
      end

      raw_shards = Map.fetch!(raw, "shards")

      unless is_list(raw_shards) and raw_shards != [] do
        raise ArgumentError, "ple-store shards must be a non-empty list"
      end

      {shards_rev, cursor} =
        Enum.reduce(raw_shards, {[], 0}, fn sh, {acc, exp_start} ->
          rs = Map.fetch!(sh, "row_start")
          rc = Map.fetch!(sh, "row_count")

          unless is_integer(rs) and is_integer(rc) and rs == exp_start and rc > 0 do
            raise ArgumentError,
                  "non-contiguous ple-store shard row_start=#{inspect(rs)} row_count=#{inspect(rc)} (expected start #{exp_start})"
          end

          w_info = Map.fetch!(sh, "weight")
          s_info = Map.fetch!(sh, "scales")
          b_info = Map.get(sh, "biases")

          w_path = resolve_manifest_shard_path!(base_dir, Map.fetch!(w_info, "file"))
          s_path = resolve_manifest_shard_path!(base_dir, Map.fetch!(s_info, "file"))
          w_off = Map.fetch!(w_info, "offset")
          s_off = Map.fetch!(s_info, "offset")

          {b_path, b_off} =
            if mode == :affine do
              unless is_map(b_info) do
                raise ArgumentError, "missing biases in :affine ple-store shard at row #{rs}"
              end

              {resolve_manifest_shard_path!(base_dir, Map.fetch!(b_info, "file")),
               Map.fetch!(b_info, "offset")}
            else
              {nil, nil}
            end

          parsed = %{
            row_start: rs,
            row_end: rs + rc,
            row_count: rc,
            w_path: w_path,
            w_offset: w_off,
            s_path: s_path,
            s_offset: s_off,
            b_path: b_path,
            b_offset: b_off
          }

          {[parsed | acc], rs + rc}
        end)

      if cursor != row_count do
        raise ArgumentError,
              "ple-store shard coverage #{cursor} does not match row_count #{row_count}"
      end

      {:ple_store,
       %{
         manifest_path: manifest_path,
         row_width: row_width,
         row_count: row_count,
         bits: bits,
         group_size: group_size,
         mode: mode,
         shards: Enum.reverse(shards_rev)
       }}
    else
      :legacy_tables
    end
  end

  defp validate_relative_file_path!(rel, label) do
    if not is_binary(rel) or rel == "" or Path.type(rel) != :relative or
         String.contains?(rel, <<0>>) or String.contains?(rel, "\\") or
         Enum.any?(Path.split(rel), &(&1 in ["..", "."])) do
      raise ArgumentError, "unsafe #{label} path #{inspect(rel)}"
    end
  end

  defp validate_relative_dir_path!(".", _label), do: :ok

  defp validate_relative_dir_path!(rel, label) do
    if not is_binary(rel) or rel == "" or Path.type(rel) != :relative or
         String.contains?(rel, <<0>>) or String.contains?(rel, "\\") or
         Enum.any?(Path.split(rel), &(&1 == "..")) do
      raise ArgumentError, "unsafe #{label} path #{inspect(rel)}"
    end
  end

  defp resolve_manifest_shard_path!(base_dir, rel) do
    validate_relative_file_path!(rel, "ple-store shard")
    full = Path.join(base_dir, rel)

    unless File.regular?(full) do
      raise ArgumentError, "ple-store shard file does not exist: #{full}"
    end

    full
  end

  defp resolve_effective_ple_offload!(opts, cfg, store, ple_store, device_total) do
    ple_mode = Keyword.get(opts, :ple_mode)
    ple_offload_opt = Keyword.get(opts, :ple_offload)
    ple_cache_opt = Keyword.get(opts, :ple_cache_mib)
    has_ple? = map_size(cfg.ple_layers) > 0

    {offload?, cache_mib} =
      case ple_mode do
        :offload ->
          resolve_ple_offload_opts!(true, ple_cache_opt)

        :gpu ->
          resolve_ple_offload_opts!(false, ple_cache_opt)

        :auto ->
          auto_select_ple_offload!(
            has_ple?,
            ple_store,
            store.total_bytes,
            device_total,
            ple_cache_opt
          )

        nil ->
          if ple_offload_opt == nil and ple_cache_opt == nil do
            auto_select_ple_offload!(has_ple?, ple_store, store.total_bytes, device_total, nil)
          else
            resolve_ple_offload_opts!(ple_offload_opt, ple_cache_opt)
          end

        other ->
          raise ArgumentError,
                "invalid :ple_mode #{inspect(other)} (expected :auto, :offload, or :gpu)"
      end

    if has_ple? and ple_store != :legacy_tables and not offload? do
      raise ArgumentError,
            "checkpoint uses ple-store.json super-shard layout which requires ple_offload: true or ple_mode: :auto / :offload"
    end

    {offload?, cache_mib}
  end

  defp auto_select_ple_offload!(false, _ple_store, _total_bytes, _device_total, _cache_opt),
    do: {false, 0}

  defp auto_select_ple_offload!(true, ple_store, total_bytes, device_total, cache_opt) do
    exceeds_working_set? =
      is_integer(device_total) and device_total > 0 and
        total_bytes > trunc(device_total * 0.80)

    if ple_store != :legacy_tables or exceeds_working_set? do
      resolve_ple_offload_opts!(true, cache_opt)
    else
      {false, 0}
    end
  end

  defp restore_gpu_limits({orig_mem, orig_cache}, device_id) do
    if is_integer(orig_mem) do
      try do
        _ = GPU.set_memory_limit(orig_mem, device_id: device_id)
      rescue
        _ -> :ok
      catch
        _, _ -> :ok
      end
    end

    if is_integer(orig_cache) do
      try do
        _ = GPU.set_cache_limit(orig_cache, device_id: device_id)
      rescue
        _ -> :ok
      catch
        _, _ -> :ok
      end
    end

    :ok
  end

  defp validate_converted_checkpoint!(store, cfg, ple_store) do
    entries = store.entries

    unless Map.has_key?(entries, "model.embed_tokens.weight") do
      raise ArgumentError, "missing model.embed_tokens.weight in checkpoint"
    end

    validate_fused_qw_metas!(
      entries,
      ["model.embed_tokens"],
      cfg,
      [cfg.vocab_size],
      cfg.hidden_size
    )

    if not cfg.tie_word_embeddings do
      validate_fused_qw_metas!(entries, ["lm_head"], cfg, [cfg.vocab_size], cfg.hidden_size)
    end

    validate_hc_metas!(entries, "model.hyper_connection_mixer", cfg, true)

    key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim
    val_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim
    expected_c = key_dim * 2 + val_dim
    q_rows = cfg.num_attention_heads * 2 * cfg.head_dim
    kv_rows = cfg.num_key_value_heads * cfg.head_dim
    idx_qk_rows = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim
    exp = cfg.num_experts
    h = cfg.hidden_size
    moe_inter = cfg.moe_intermediate_size
    sh_inter = cfg.shared_expert_intermediate_size

    Enum.reduce(Enum.with_index(cfg.layer_types), {nil, nil}, fn {layer_type, idx},
                                                                 {router_dtype, alog_dtype} ->
      p = "model.layers.#{idx}"
      validate_hc_metas!(entries, "#{p}.attn_hyper_connection", cfg, false)
      validate_hc_metas!(entries, "#{p}.mlp_hyper_connection", cfg, false)

      mp = "#{p}.mlp"

      router_type =
        if Map.has_key?(entries, "#{mp}.gate.scales") do
          validate_qw_meta!(entries, "#{mp}.gate", cfg, {exp, h})
          {:bf, 16}
        else
          validate_dense_meta!(
            entries,
            "#{mp}.gate.weight",
            {exp, h},
            if(router_dtype, do: [router_dtype], else: [{:bf, 16}, {:f, 32}])
          )
        end

      validate_qw_meta!(entries, "#{mp}.switch_mlp.gate_proj", cfg, {exp, moe_inter, h})
      validate_qw_meta!(entries, "#{mp}.switch_mlp.up_proj", cfg, {exp, moe_inter, h})
      validate_qw_meta!(entries, "#{mp}.switch_mlp.down_proj", cfg, {exp, h, moe_inter})

      validate_fused_qw_metas!(
        entries,
        ["#{mp}.shared_expert.gate_proj", "#{mp}.shared_expert.up_proj"],
        cfg,
        [sh_inter, sh_inter],
        h
      )

      validate_qw_meta!(entries, "#{mp}.shared_expert.down_proj", cfg, {h, sh_inter})

      if Map.has_key?(entries, "#{mp}.shared_expert_gate.scales") do
        validate_qw_meta!(entries, "#{mp}.shared_expert_gate", cfg, {1, h})
      else
        validate_dense_meta!(entries, "#{mp}.shared_expert_gate.weight", {1, h}, [{:bf, 16}])
      end

      next_alog_dtype =
        case layer_type do
          :linear_attention ->
            lp = "#{p}.linear_attn"

            validate_gdn_in_proj_metas!(
              entries,
              lp,
              cfg,
              [expected_c, val_dim, cfg.linear_num_value_heads, cfg.linear_num_value_heads],
              h
            )

            validate_dense_meta!(
              entries,
              "#{lp}.conv1d.weight",
              {expected_c, cfg.linear_conv_kernel_dim, 1},
              [{:bf, 16}]
            )

            t_alog =
              validate_dense_meta!(
                entries,
                "#{lp}.A_log",
                {cfg.linear_num_value_heads},
                if(alog_dtype, do: [alog_dtype], else: [{:bf, 16}, {:f, 32}])
              )

            validate_dense_meta!(entries, "#{lp}.dt_bias", {cfg.linear_num_value_heads}, [
              {:bf, 16}
            ])

            validate_dense_meta!(entries, "#{lp}.norm.weight", {cfg.linear_value_head_dim}, [
              {:bf, 16}
            ])

            validate_qw_meta!(entries, "#{lp}.out_proj", cfg, {h, val_dim})
            alog_dtype || t_alog

          :full_attention ->
            ap = "#{p}.self_attn"

            validate_qsa_in_proj_metas!(
              entries,
              ap,
              cfg,
              [q_rows, kv_rows, kv_rows, idx_qk_rows],
              h
            )

            validate_dense_meta!(entries, "#{ap}.q_norm.weight", {cfg.head_dim}, [{:bf, 16}])
            validate_dense_meta!(entries, "#{ap}.k_norm.weight", {cfg.head_dim}, [{:bf, 16}])

            validate_dense_meta!(
              entries,
              "#{ap}.indexer.q_layernorm.weight",
              {cfg.indexer_head_dim},
              [{:bf, 16}]
            )

            validate_dense_meta!(
              entries,
              "#{ap}.indexer.k_layernorm.weight",
              {cfg.indexer_head_dim},
              [{:bf, 16}]
            )

            validate_qw_meta!(
              entries,
              "#{ap}.o_proj",
              cfg,
              {h, cfg.num_attention_heads * cfg.head_dim}
            )

            alog_dtype
        end

      {router_dtype || router_type, next_alog_dtype}
    end)

    for {layer_idx, ple_idx} <- cfg.ple_layers do
      pp = "model.layers.#{layer_idx}.ple"

      if tensor_quant_spec(cfg, "#{pp}.key_proj") == tensor_quant_spec(cfg, "#{pp}.value_proj") do
        validate_fused_qw_metas!(
          entries,
          ["#{pp}.key_proj", "#{pp}.value_proj"],
          cfg,
          [cfg.hc_dim, h],
          cfg.ple_embed_dim
        )
      else
        validate_qw_meta!(entries, "#{pp}.key_proj", cfg, {cfg.hc_dim, cfg.ple_embed_dim})
        validate_qw_meta!(entries, "#{pp}.value_proj", cfg, {h, cfg.ple_embed_dim})
      end

      validate_dense_meta!(entries, "#{pp}.norm_key.weight", {cfg.hc_dim}, [{:bf, 16}])
      validate_dense_meta!(entries, "#{pp}.norm_query.weight", {cfg.hc_dim}, [{:bf, 16}])
      validate_dense_meta!(entries, "#{pp}.norm_conv.weight", {cfg.hc_dim}, [{:bf, 16}])

      validate_dense_meta!(
        entries,
        "#{pp}.conv1d.weight",
        {cfg.hc_dim, cfg.ple_conv_kernel_size, 1},
        [{:bf, 16}]
      )

      expected_sizes = ngram_head_vocab_sizes(cfg, ple_idx)
      head_dim = cfg.ple_head_dim

      case ple_store do
        {:ple_store, manifest} ->
          if manifest.row_width != head_dim do
            raise ArgumentError,
                  "ple-store row_width #{manifest.row_width} does not match ple_head_dim #{head_dim}"
          end

          total_head_rows = Enum.sum(expected_sizes)

          if total_head_rows > manifest.row_count do
            raise ArgumentError,
                  "ple-store row_count #{manifest.row_count} is smaller than total N-gram head rows #{total_head_rows}"
          end

          if ple_idx > 0 do
            raise ArgumentError,
                  "ple-store.json single manifest supports a single PLE layer; got ple_idx=#{ple_idx}"
          end

        :legacy_tables ->
          for {expected_rows, head_i} <- Enum.with_index(expected_sizes) do
            base = "#{pp}.ple_embedding.ngram_embedding.#{head_i}"
            spec = tensor_quant_spec(cfg, base)

            validate_ple_table_meta!(
              entries,
              base,
              expected_rows,
              head_dim,
              spec.group_size,
              spec.mode
            )
          end
      end
    end

    :ok
  end

  defp validate_gdn_in_proj_metas!(entries, lp, cfg, [c_rows, z_rows, a_rows, b_rows], h) do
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
        validate_fused_qw_metas!(
          entries,
          [p_qkv, p_z, p_a, p_b],
          cfg,
          [c_rows, z_rows, a_rows, b_rows],
          h
        )

      s_qkv == s_z and s_a == s_b ->
        validate_fused_qw_metas!(entries, [p_qkv, p_z], cfg, [c_rows, z_rows], h)
        validate_fused_qw_metas!(entries, [p_a, p_b], cfg, [a_rows, b_rows], h)

      true ->
        validate_qw_meta!(entries, p_qkv, cfg, {c_rows, h})
        validate_qw_meta!(entries, p_z, cfg, {z_rows, h})
        validate_qw_meta!(entries, p_a, cfg, {a_rows, h})
        validate_qw_meta!(entries, p_b, cfg, {b_rows, h})
    end
  end

  defp validate_qsa_in_proj_metas!(entries, ap, cfg, [q_rows, k_rows, v_rows, idx_rows], h) do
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
        validate_fused_qw_metas!(
          entries,
          [p_q, p_k, p_v, p_idx],
          cfg,
          [q_rows, k_rows, v_rows, idx_rows],
          h
        )

      s_q == s_k and s_k == s_v ->
        validate_fused_qw_metas!(entries, [p_q, p_k, p_v], cfg, [q_rows, k_rows, v_rows], h)
        validate_qw_meta!(entries, p_idx, cfg, {idx_rows, h})

      true ->
        validate_qw_meta!(entries, p_q, cfg, {q_rows, h})
        validate_qw_meta!(entries, p_k, cfg, {k_rows, h})
        validate_qw_meta!(entries, p_v, cfg, {v_rows, h})
        validate_qw_meta!(entries, p_idx, cfg, {idx_rows, h})
    end
  end

  defp validate_dense_meta!(entries, key, expected_shape, allowed_types) do
    meta =
      case Map.fetch(entries, key) do
        {:ok, m} -> m
        :error -> raise ArgumentError, "missing #{key} in checkpoint"
      end

    if meta.shape != expected_shape or meta.nx_type not in allowed_types do
      expected_type_str =
        case allowed_types do
          [single] -> inspect(single)
          many -> inspect(many)
        end

      raise ArgumentError,
            "unexpected #{key} (#{inspect(meta.shape)} #{inspect(meta.nx_type)}), " <>
              "expected #{inspect(expected_shape)} #{expected_type_str}"
    end

    meta.nx_type
  end

  defp validate_qw_meta!(entries, prefix, cfg, expected_shape) do
    spec = tensor_quant_spec(cfg, prefix)
    w_key = prefix <> ".weight"
    s_key = prefix <> ".scales"

    w_meta =
      case Map.fetch(entries, w_key) do
        {:ok, m} -> m
        :error -> raise ArgumentError, "missing #{w_key} in checkpoint"
      end

    s_meta =
      case Map.fetch(entries, s_key) do
        {:ok, m} -> m
        :error -> raise ArgumentError, "missing #{s_key} in checkpoint"
      end

    if w_meta.nx_type != {:u, 32} do
      raise ArgumentError,
            "quantized weight #{w_key} must have dtype {:u, 32}, got #{inspect(w_meta.nx_type)}"
    end

    if s_meta.nx_type != {:bf, 16} do
      raise ArgumentError,
            "quantized weight #{s_key} must have dtype {:bf, 16}, got #{inspect(s_meta.nx_type)}"
    end

    exp_rank = tuple_size(expected_shape)

    unless tuple_size(w_meta.shape) == exp_rank and tuple_size(s_meta.shape) == exp_rank do
      raise ArgumentError,
            "#{prefix} shape mismatch: got .weight #{inspect(w_meta.shape)} and .scales #{inspect(s_meta.shape)}, " <>
              "expected #{inspect(expected_shape)}"
    end

    w_dims = Tuple.to_list(w_meta.shape)
    s_dims = Tuple.to_list(s_meta.shape)
    w_cols = List.last(w_dims)
    s_cols = List.last(s_dims)
    logical_k = Quantization.k_from_packed_words!(w_cols, spec.bits)
    logical_shape = (Enum.drop(w_dims, -1) ++ [logical_k]) |> List.to_tuple()

    if logical_shape != expected_shape or Enum.drop(s_dims, -1) != Enum.drop(w_dims, -1) or
         s_cols <= 0 or logical_k != s_cols * spec.group_size do
      raise ArgumentError,
            "#{prefix} shape mismatch: got #{inspect(logical_shape)} (bits=#{spec.bits}, g=#{spec.group_size}), expected #{inspect(expected_shape)}"
    end

    b_key = prefix <> ".biases"

    if spec.mode == :affine do
      b_meta =
        case Map.fetch(entries, b_key) do
          {:ok, m} -> m
          :error -> raise ArgumentError, "missing #{b_key} in checkpoint"
        end

      if b_meta.shape != s_meta.shape or b_meta.nx_type != s_meta.nx_type do
        raise ArgumentError,
              "quantized weight #{prefix} mismatch between .biases " <>
                "(#{inspect(b_meta.shape)} #{inspect(b_meta.nx_type)}) and .scales " <>
                "(#{inspect(s_meta.shape)} #{inspect(s_meta.nx_type)})"
      end
    else
      if Map.has_key?(entries, b_key) do
        raise ArgumentError,
              "unexpected #{b_key} tensor in #{inspect(spec.mode)} quantized checkpoint"
      end
    end

    :ok
  end

  defp validate_hc_metas!(entries, prefix, cfg, final?) do
    norm_key = prefix <> ".hc_norm.weight"
    norm_meta = Map.fetch!(entries, norm_key)

    if norm_meta.shape != {cfg.hc_dim} or norm_meta.nx_type != {:bf, 16} do
      raise ArgumentError,
            "unexpected #{norm_key} (#{inspect(norm_meta.shape)} #{inspect(norm_meta.nx_type)}), " <>
              "expected {#{cfg.hc_dim}} {:bf, 16}"
    end

    down_prefix = prefix <> ".input_mix_weight_down"
    inj_prefix = prefix <> ".block_inject_weight"
    has_sep_inj? = not final? and Map.has_key?(entries, inj_prefix <> ".weight")

    if has_sep_inj? do
      validate_qw_meta!(entries, down_prefix, cfg, {cfg.hc_lowrank, cfg.hc_dim})

      if Map.has_key?(entries, inj_prefix <> ".scales") do
        validate_qw_meta!(entries, inj_prefix, cfg, {cfg.hc_count, cfg.hc_dim})
      else
        validate_dense_meta!(entries, inj_prefix <> ".weight", {cfg.hc_count, cfg.hc_dim}, [
          {:bf, 16}
        ])
      end
    else
      down_meta = Map.fetch!(entries, down_prefix <> ".weight")
      expected_down_rows = cfg.hc_lowrank + cfg.hc_count

      allowed_down_rows =
        if final?, do: [cfg.hc_lowrank, expected_down_rows], else: [expected_down_rows]

      unless tuple_size(down_meta.shape) == 2 and elem(down_meta.shape, 0) in allowed_down_rows do
        raise ArgumentError,
              "unexpected #{down_prefix}.weight rows #{inspect(down_meta.shape)}, " <>
                "expected #{inspect(allowed_down_rows)}"
      end

      validate_fused_qw_metas!(
        entries,
        [down_prefix],
        cfg,
        [elem(down_meta.shape, 0)],
        cfg.hc_dim
      )
    end

    validate_fused_qw_metas!(
      entries,
      [prefix <> ".input_mix_weight_up"],
      cfg,
      [cfg.hc_dim],
      cfg.hc_lowrank
    )
  end

  @doc false
  def validate_ple_table_meta!(
        entries,
        base,
        expected_rows,
        head_dim,
        group_size,
        quant_mode,
        seg \\ nil
      ) do
    w_cols = div(head_dim, 8)
    s_cols = div(head_dim, group_size)
    exp_w_len = if seg, do: seg.w_len, else: expected_rows * w_cols * 4
    exp_s_len = if seg, do: seg.s_len, else: expected_rows * s_cols * 2

    mw = Map.fetch!(entries, base <> ".weight")

    if mw.nx_type != {:u, 32} or mw.shape != {expected_rows, w_cols} or mw.byte_len != exp_w_len do
      raise ArgumentError,
            "PLE weight #{base}.weight mismatch: got type=#{inspect(mw.nx_type)} shape=#{inspect(mw.shape)} byte_len=#{mw.byte_len}, " <>
              "expected {:u, 32} {#{expected_rows}, #{w_cols}} (#{exp_w_len} bytes)"
    end

    ms = Map.fetch!(entries, base <> ".scales")

    if ms.nx_type != {:bf, 16} or ms.shape != {expected_rows, s_cols} or ms.byte_len != exp_s_len do
      raise ArgumentError,
            "PLE scales #{base}.scales mismatch: got type=#{inspect(ms.nx_type)} shape=#{inspect(ms.shape)} byte_len=#{ms.byte_len}, " <>
              "expected {:bf, 16} {#{expected_rows}, #{s_cols}} (#{exp_s_len} bytes)"
    end

    mb =
      if quant_mode == :affine do
        exp_b_len = if seg, do: seg.b_len, else: expected_rows * s_cols * 2
        b_meta = Map.fetch!(entries, base <> ".biases")

        if b_meta.nx_type != {:bf, 16} or b_meta.shape != {expected_rows, s_cols} or
             b_meta.byte_len != exp_b_len do
          raise ArgumentError,
                "PLE biases #{base}.biases mismatch: got type=#{inspect(b_meta.nx_type)} shape=#{inspect(b_meta.shape)} byte_len=#{b_meta.byte_len}, " <>
                  "expected {:bf, 16} {#{expected_rows}, #{s_cols}} (#{exp_b_len} bytes)"
        end

        b_meta
      else
        if Map.has_key?(entries, base <> ".biases") do
          raise ArgumentError,
                "unexpected PLE biases #{base}.biases in #{inspect(quant_mode)} quantized checkpoint"
        end

        nil
      end

    {mw, ms, mb}
  end

  defp load_qw_gpu!(store, prefix, cfg, gpu_opts) do
    spec = tensor_quant_spec(cfg, prefix)

    if spec.mode != :affine and Map.has_key?(store.entries, prefix <> ".biases") do
      raise ArgumentError,
            "unexpected #{prefix}.biases tensor in #{inspect(spec.mode)} quantized checkpoint"
    end

    s_meta = Map.fetch!(store.entries, prefix <> ".scales")

    if s_meta.nx_type != {:bf, 16} do
      raise ArgumentError,
            "quantized weight #{prefix}.scales must have dtype {:bf, 16}, got #{inspect(s_meta.nx_type)}"
    end

    packed = Safetensors.load_tensor_to_gpu!(store, prefix <> ".weight", gpu_opts)

    try do
      scales = Safetensors.load_tensor_to_gpu!(store, prefix <> ".scales", gpu_opts)

      try do
        biases =
          if spec.mode == :affine do
            Safetensors.load_tensor_to_gpu!(store, prefix <> ".biases", gpu_opts)
          else
            nil
          end

        try do
          Quantization.new(packed, scales, biases,
            bits: spec.bits,
            group_size: spec.group_size,
            mode: spec.mode
          )
        rescue
          e ->
            deallocate_loaded_tensors(biases)
            reraise e, __STACKTRACE__
        catch
          kind, reason ->
            deallocate_loaded_tensors(biases)
            :erlang.raise(kind, reason, __STACKTRACE__)
        end
      rescue
        e ->
          deallocate_loaded_tensors(scales)
          reraise e, __STACKTRACE__
      catch
        kind, reason ->
          deallocate_loaded_tensors(scales)
          :erlang.raise(kind, reason, __STACKTRACE__)
      end
    rescue
      e ->
        deallocate_loaded_tensors(packed)
        reraise e, __STACKTRACE__
    catch
      kind, reason ->
        deallocate_loaded_tensors(packed)
        :erlang.raise(kind, reason, __STACKTRACE__)
    end
  end

  defp load_dense_or_dequant_gpu!(store, prefix, cfg, gpu_opts) do
    if Map.has_key?(store.entries, prefix <> ".scales") do
      qw = load_qw_gpu!(store, prefix, cfg, gpu_opts)

      try do
        Quantization.dequantize(qw)
      after
        deallocate_loaded_tensors(qw)
      end
    else
      Safetensors.load_tensor_to_gpu!(store, prefix <> ".weight", gpu_opts)
    end
  end

  @doc false
  def validate_fused_qw_metas!(
        entries,
        prefixes,
        cfg,
        expected_rows \\ nil,
        expected_k \\ nil
      )
      when is_map(entries) and is_list(prefixes) and prefixes != [] do
    if expected_rows != nil and
         (not is_list(expected_rows) or length(expected_rows) != length(prefixes)) do
      raise ArgumentError,
            "expected_rows must be nil or a list matching prefixes length #{length(prefixes)}, got #{inspect(expected_rows)}"
    end

    spec0 = tensor_quant_spec(cfg, hd(prefixes))

    Enum.each(tl(prefixes), fn p ->
      sp = tensor_quant_spec(cfg, p)

      if sp != spec0 do
        raise ArgumentError,
              "fused quantized projection #{p} quant spec #{inspect(sp)} does not match #{hd(prefixes)} #{inspect(spec0)}"
      end
    end)

    row_specs = expected_rows || Enum.map(prefixes, &infer_expected_proj_rows(&1, cfg))

    Enum.zip(prefixes, row_specs)
    |> Enum.reduce({nil, nil, nil, nil}, fn {prefix, exp_rows},
                                            {_, exp_s_type, exp_w_tail, exp_s_tail} ->
      w_key = prefix <> ".weight"
      s_key = prefix <> ".scales"
      w_meta = Map.fetch!(entries, w_key)
      s_meta = Map.fetch!(entries, s_key)

      if w_meta.nx_type != {:u, 32} do
        raise ArgumentError,
              "fused quantized weight #{w_key} must have dtype {:u, 32}, got #{inspect(w_meta.nx_type)}"
      end

      if s_meta.nx_type != {:bf, 16} do
        raise ArgumentError,
              "fused quantized weight #{s_key} must have dtype {:bf, 16}, got #{inspect(s_meta.nx_type)}"
      end

      w_rank = tuple_size(w_meta.shape)
      s_rank = tuple_size(s_meta.shape)

      if w_rank != 2 or s_rank != 2 do
        raise ArgumentError,
              "fused quantized weight #{prefix} must be rank-2 for .weight #{inspect(w_meta.shape)} and .scales #{inspect(s_meta.shape)}"
      end

      {w_rows, w_cols} = w_meta.shape
      {s_rows, s_cols} = s_meta.shape

      if exp_rows != nil and w_rows != exp_rows do
        raise ArgumentError,
              "fused quantized projection #{prefix} axis-0 row mismatch: got #{w_rows}, expected #{exp_rows}"
      end

      actual_k = Quantization.k_from_packed_words!(w_cols, spec0.bits)

      if w_rows != s_rows or s_cols <= 0 or actual_k != s_cols * spec0.group_size do
        raise ArgumentError,
              "fused quantized projection #{prefix} shape mismatch between .weight #{inspect(w_meta.shape)} and .scales #{inspect(s_meta.shape)} " <>
                "for bits=#{spec0.bits}, group_size=#{spec0.group_size}"
      end

      exp_k = expected_k || infer_expected_proj_k(prefix, cfg)

      if exp_k != nil and actual_k != exp_k do
        raise ArgumentError,
              "fused quantized projection #{prefix} input width K mismatch: got #{actual_k}, expected #{exp_k}"
      end

      w_tail = [w_cols]
      s_tail = [s_cols]

      if exp_s_type != nil and
           (s_meta.nx_type != exp_s_type or w_tail != exp_w_tail or s_tail != exp_s_tail) do
        raise ArgumentError,
              "fused quantized projection #{prefix} incompatible with prior projections " <>
                "(got scales #{inspect(s_meta.nx_type)} tail #{inspect(s_tail)}, weight tail #{inspect(w_tail)})"
      end

      if spec0.mode == :affine do
        b_key = prefix <> ".biases"
        b_meta = Map.fetch!(entries, b_key)

        if b_meta.shape != s_meta.shape or b_meta.nx_type != s_meta.nx_type do
          raise ArgumentError,
                "fused quantized projection #{prefix} mismatch between .biases " <>
                  "(#{inspect(b_meta.shape)} #{inspect(b_meta.nx_type)}) and .scales " <>
                  "(#{inspect(s_meta.shape)} #{inspect(s_meta.nx_type)})"
        end
      else
        b_key = prefix <> ".biases"

        if Map.has_key?(entries, b_key) do
          raise ArgumentError,
                "unexpected #{b_key} tensor in #{inspect(spec0.mode)} quantized checkpoint"
        end
      end

      {:ok, exp_s_type || s_meta.nx_type, exp_w_tail || w_tail, exp_s_tail || s_tail}
    end)

    :ok
  end

  defp infer_expected_proj_k(prefix, cfg) when is_binary(prefix) and is_map(cfg) do
    cond do
      String.ends_with?(prefix, ".key_proj") or String.ends_with?(prefix, ".value_proj") ->
        Map.get(cfg, :ple_embed_dim)

      String.ends_with?(prefix, ".shared_expert.gate_proj") or
        String.ends_with?(prefix, ".shared_expert.up_proj") or
        String.ends_with?(prefix, ".in_proj_qkv") or
        String.ends_with?(prefix, ".in_proj_z") or
        String.ends_with?(prefix, ".in_proj_a") or
        String.ends_with?(prefix, ".in_proj_b") or
        String.ends_with?(prefix, ".q_proj") or
        String.ends_with?(prefix, ".k_proj") or
        String.ends_with?(prefix, ".v_proj") or
        String.ends_with?(prefix, ".indexer.index_qk_proj") or
          prefix in ["model.embed_tokens", "lm_head"] ->
        Map.get(cfg, :hidden_size)

      true ->
        nil
    end
  end

  defp infer_expected_proj_rows(prefix, cfg) when is_binary(prefix) and is_map(cfg) do
    cond do
      String.ends_with?(prefix, ".shared_expert.gate_proj") or
          String.ends_with?(prefix, ".shared_expert.up_proj") ->
        Map.get(cfg, :shared_expert_intermediate_size)

      String.ends_with?(prefix, ".in_proj_qkv") ->
        with nk when is_integer(nk) <- Map.get(cfg, :linear_num_key_heads),
             dk when is_integer(dk) <- Map.get(cfg, :linear_key_head_dim),
             nv when is_integer(nv) <- Map.get(cfg, :linear_num_value_heads),
             dv when is_integer(dv) <- Map.get(cfg, :linear_value_head_dim) do
          2 * nk * dk + nv * dv
        else
          _ -> nil
        end

      String.ends_with?(prefix, ".in_proj_z") ->
        with nv when is_integer(nv) <- Map.get(cfg, :linear_num_value_heads),
             dv when is_integer(dv) <- Map.get(cfg, :linear_value_head_dim) do
          nv * dv
        else
          _ -> nil
        end

      String.ends_with?(prefix, ".in_proj_a") or String.ends_with?(prefix, ".in_proj_b") ->
        Map.get(cfg, :linear_num_value_heads)

      String.ends_with?(prefix, ".q_proj") ->
        with hq when is_integer(hq) <- Map.get(cfg, :num_attention_heads),
             hd when is_integer(hd) <- Map.get(cfg, :head_dim) do
          hq * 2 * hd
        else
          _ -> nil
        end

      String.ends_with?(prefix, ".k_proj") or String.ends_with?(prefix, ".v_proj") ->
        with hkv when is_integer(hkv) <- Map.get(cfg, :num_key_value_heads),
             hd when is_integer(hd) <- Map.get(cfg, :head_dim) do
          hkv * hd
        else
          _ -> nil
        end

      String.ends_with?(prefix, ".indexer.index_qk_proj") ->
        with ih when is_integer(ih) <- Map.get(cfg, :indexer_n_heads),
             ikv when is_integer(ikv) <- Map.get(cfg, :indexer_kv_heads),
             id when is_integer(id) <- Map.get(cfg, :indexer_head_dim) do
          (ih + ikv) * id
        else
          _ -> nil
        end

      String.ends_with?(prefix, ".key_proj") ->
        Map.get(cfg, :hc_dim)

      String.ends_with?(prefix, ".value_proj") ->
        Map.get(cfg, :hidden_size)

      true ->
        nil
    end
  end

  defp load_fused_qw_gpu!(store, prefixes, cfg, gpu_opts, expected_rows, expected_k) do
    spec = tensor_quant_spec(cfg, hd(prefixes))

    validate_fused_qw_metas!(
      Map.fetch!(store, :entries),
      prefixes,
      cfg,
      expected_rows,
      expected_k
    )

    packed =
      Safetensors.load_axis0_concat_to_gpu!(
        store,
        Enum.map(prefixes, &(&1 <> ".weight")),
        gpu_opts
      )

    try do
      scales =
        Safetensors.load_axis0_concat_to_gpu!(
          store,
          Enum.map(prefixes, &(&1 <> ".scales")),
          gpu_opts
        )

      try do
        biases =
          if spec.mode == :affine do
            Safetensors.load_axis0_concat_to_gpu!(
              store,
              Enum.map(prefixes, &(&1 <> ".biases")),
              gpu_opts
            )
          else
            nil
          end

        try do
          Quantization.new(packed, scales, biases,
            bits: spec.bits,
            group_size: spec.group_size,
            mode: spec.mode
          )
        rescue
          e ->
            deallocate_loaded_tensors(biases)
            reraise e, __STACKTRACE__
        catch
          kind, reason ->
            deallocate_loaded_tensors(biases)
            :erlang.raise(kind, reason, __STACKTRACE__)
        end
      rescue
        e ->
          deallocate_loaded_tensors(scales)
          reraise e, __STACKTRACE__
      catch
        kind, reason ->
          deallocate_loaded_tensors(scales)
          :erlang.raise(kind, reason, __STACKTRACE__)
      end
    rescue
      e ->
        deallocate_loaded_tensors(packed)
        reraise e, __STACKTRACE__
    catch
      kind, reason ->
        deallocate_loaded_tensors(packed)
        :erlang.raise(kind, reason, __STACKTRACE__)
    end
  end

  defp load_norm_gpu!(store, key, gpu_opts) do
    if Map.get(store, :fold_one?, false) do
      meta = Map.fetch!(store.entries, key)
      real_path = Map.get(meta, :real_path, meta.shard)
      {:ok, fd} = :file.open(real_path, [:read, :raw, :binary])

      bin =
        try do
          {:ok, data} = :file.pread(fd, meta.offset, meta.byte_len)
          data
        after
          :file.close(fd)
        end

      backend = {Backend, device: :gpu, device_id: Keyword.get(gpu_opts, :device_id, 0)}

      bin
      |> Nx.from_binary(meta.nx_type, backend: Nx.BinaryBackend)
      |> Nx.reshape(meta.shape)
      |> Nx.as_type(:f32)
      |> Nx.add(1.0)
      |> Nx.as_type(meta.nx_type)
      |> Nx.backend_transfer(backend)
    else
      Safetensors.load_tensor_to_gpu!(store, key, gpu_opts)
    end
  end

  defp load_hc_gpu!(store, prefix, cfg, gpu_opts, final? \\ false) do
    down_prefix = prefix <> ".input_mix_weight_down"
    inj_prefix = prefix <> ".block_inject_weight"
    has_sep_inj? = not final? and Map.has_key?(store.entries, inj_prefix <> ".weight")

    fuse_inj? =
      has_sep_inj? and Map.has_key?(store.entries, inj_prefix <> ".scales") and
        tensor_quant_spec(cfg, down_prefix) == tensor_quant_spec(cfg, inj_prefix)

    loaders = [
      fn -> load_norm_gpu!(store, prefix <> ".hc_norm.weight", gpu_opts) end,
      fn ->
        if fuse_inj? do
          load_fused_qw_gpu!(
            store,
            [down_prefix, inj_prefix],
            cfg,
            gpu_opts,
            [cfg.hc_lowrank, cfg.hc_count],
            cfg.hc_dim
          )
        else
          load_qw_gpu!(store, down_prefix, cfg, gpu_opts)
        end
      end,
      fn -> load_qw_gpu!(store, prefix <> ".input_mix_weight_up", cfg, gpu_opts) end
    ]

    if has_sep_inj? and not fuse_inj? do
      [hc_norm, w_down, w_up, w_inj] =
        load_seq_with_rollback!(
          loaders ++ [fn -> load_dense_or_dequant_gpu!(store, inj_prefix, cfg, gpu_opts) end]
        )

      {hc_norm, w_down, w_up, w_inj}
    else
      [hc_norm, w_down, w_up] = load_seq_with_rollback!(loaders)
      {hc_norm, w_down, w_up}
    end
  end

  defp load_moe_gpu!(store, prefix, cfg, gpu_opts) do
    [router_w, gate_qw, up_qw, down_qw, shared_gate_up_qw, shared_down_qw, shared_gate_qw] =
      loaded =
      load_seq_with_rollback!([
        fn -> load_dense_or_dequant_gpu!(store, prefix <> ".gate", cfg, gpu_opts) end,
        fn -> load_qw_gpu!(store, prefix <> ".switch_mlp.gate_proj", cfg, gpu_opts) end,
        fn -> load_qw_gpu!(store, prefix <> ".switch_mlp.up_proj", cfg, gpu_opts) end,
        fn -> load_qw_gpu!(store, prefix <> ".switch_mlp.down_proj", cfg, gpu_opts) end,
        fn ->
          load_fused_qw_gpu!(
            store,
            [prefix <> ".shared_expert.gate_proj", prefix <> ".shared_expert.up_proj"],
            cfg,
            gpu_opts,
            [cfg.shared_expert_intermediate_size, cfg.shared_expert_intermediate_size],
            cfg.hidden_size
          )
        end,
        fn -> load_qw_gpu!(store, prefix <> ".shared_expert.down_proj", cfg, gpu_opts) end,
        fn ->
          if Map.has_key?(store.entries, prefix <> ".shared_expert_gate.scales") do
            load_qw_gpu!(store, prefix <> ".shared_expert_gate", cfg, gpu_opts)
          else
            Safetensors.load_tensor_to_gpu!(
              store,
              prefix <> ".shared_expert_gate.weight",
              gpu_opts
            )
          end
        end
      ])

    try do
      validate_moe_experts!(
        prefix,
        router_w,
        gate_qw,
        up_qw,
        down_qw,
        shared_gate_up_qw,
        shared_down_qw,
        shared_gate_qw,
        cfg
      )

      {router_w, gate_qw, up_qw, down_qw, shared_gate_up_qw, shared_down_qw, shared_gate_qw}
    rescue
      e ->
        deallocate_loaded_tensors(loaded)
        reraise e, __STACKTRACE__
    catch
      kind, reason ->
        deallocate_loaded_tensors(loaded)
        :erlang.raise(kind, reason, __STACKTRACE__)
    end
  end

  defp validate_moe_experts!(
         prefix,
         router_w,
         gate_qw,
         up_qw,
         down_qw,
         shared_gate_up_qw,
         shared_down_qw,
         shared_gate_qw,
         cfg
       ) do
    exp = cfg.num_experts
    h = cfg.hidden_size
    moe_inter = cfg.moe_intermediate_size
    sh_inter = cfg.shared_expert_intermediate_size

    if router_w.shape != {exp, h} do
      raise ArgumentError,
            "#{prefix}.gate.weight shape mismatch: got #{inspect(router_w.shape)}, expected {#{exp}, #{h}}"
    end

    for {name, qw, expected_shape} <- [
          {"switch_mlp.gate_proj", gate_qw, {exp, moe_inter, h}},
          {"switch_mlp.up_proj", up_qw, {exp, moe_inter, h}},
          {"switch_mlp.down_proj", down_qw, {exp, h, moe_inter}},
          {"shared_expert.gate_up_proj", shared_gate_up_qw, {2 * sh_inter, h}},
          {"shared_expert.down_proj", shared_down_qw, {h, sh_inter}},
          {"shared_expert_gate", shared_gate_qw, {1, h}}
        ] do
      if qw.shape != expected_shape do
        raise ArgumentError,
              "#{prefix}.#{name} shape mismatch: got #{inspect(qw.shape)}, expected #{inspect(expected_shape)}"
      end
    end

    :ok
  end

  defp load_layer_gpu!(store, idx, :linear_attention, cfg, gpu_opts) do
    p = "model.layers.#{idx}"
    lp = "#{p}.linear_attn"
    key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim
    val_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim
    conv_dim = 2 * key_dim + val_dim

    load_seq_with_rollback!([
      fn -> load_hc_gpu!(store, "#{p}.attn_hyper_connection", cfg, gpu_opts) end,
      fn -> load_hc_gpu!(store, "#{p}.mlp_hyper_connection", cfg, gpu_opts) end,
      fn -> load_moe_gpu!(store, "#{p}.mlp", cfg, gpu_opts) end,
      fn ->
        load_gdn_in_proj_gpu!(
          store,
          lp,
          cfg,
          gpu_opts,
          [conv_dim, val_dim, cfg.linear_num_value_heads, cfg.linear_num_value_heads],
          cfg.hidden_size
        )
      end,
      fn -> Safetensors.load_tensor_to_gpu!(store, "#{lp}.conv1d.weight", gpu_opts) end,
      fn -> Safetensors.load_tensor_to_gpu!(store, "#{lp}.A_log", gpu_opts) end,
      fn -> Safetensors.load_tensor_to_gpu!(store, "#{lp}.dt_bias", gpu_opts) end,
      fn -> Safetensors.load_tensor_to_gpu!(store, "#{lp}.norm.weight", gpu_opts) end,
      fn -> load_qw_gpu!(store, "#{lp}.out_proj", cfg, gpu_opts) end
    ])
    |> then(fn [attn_hc, mlp_hc, moe, in_proj_qw, conv1d_w, a_log, dt_bias, norm_w, out_proj_qw] ->
      {attn_hc, {in_proj_qw, conv1d_w, a_log, dt_bias, norm_w, out_proj_qw}, mlp_hc, moe}
    end)
  end

  defp load_layer_gpu!(store, idx, :full_attention, cfg, gpu_opts) do
    p = "model.layers.#{idx}"
    ap = "#{p}.self_attn"
    q_rows = cfg.num_attention_heads * 2 * cfg.head_dim
    kv_rows = cfg.num_key_value_heads * cfg.head_dim
    idx_qk_rows = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim

    load_seq_with_rollback!([
      fn -> load_hc_gpu!(store, "#{p}.attn_hyper_connection", cfg, gpu_opts) end,
      fn -> load_hc_gpu!(store, "#{p}.mlp_hyper_connection", cfg, gpu_opts) end,
      fn -> load_moe_gpu!(store, "#{p}.mlp", cfg, gpu_opts) end,
      fn ->
        load_qsa_in_proj_gpu!(
          store,
          ap,
          cfg,
          gpu_opts,
          [q_rows, kv_rows, kv_rows, idx_qk_rows],
          cfg.hidden_size
        )
      end,
      fn -> load_norm_gpu!(store, "#{ap}.q_norm.weight", gpu_opts) end,
      fn -> load_norm_gpu!(store, "#{ap}.k_norm.weight", gpu_opts) end,
      fn -> load_norm_gpu!(store, "#{ap}.indexer.q_layernorm.weight", gpu_opts) end,
      fn -> load_norm_gpu!(store, "#{ap}.indexer.k_layernorm.weight", gpu_opts) end,
      fn -> load_qw_gpu!(store, "#{ap}.o_proj", cfg, gpu_opts) end
    ])
    |> then(fn [
                 attn_hc,
                 mlp_hc,
                 moe,
                 qkv_idx_qw,
                 q_norm,
                 k_norm,
                 idx_q_norm,
                 idx_k_norm,
                 o_proj_qw
               ] ->
      {attn_hc, {qkv_idx_qw, q_norm, k_norm, idx_q_norm, idx_k_norm, o_proj_qw}, mlp_hc, moe}
    end)
  end

  defp load_gdn_in_proj_gpu!(store, lp, cfg, gpu_opts, [c_rows, z_rows, a_rows, b_rows], h) do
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
        load_fused_qw_gpu!(
          store,
          [p_qkv, p_z, p_a, p_b],
          cfg,
          gpu_opts,
          [c_rows, z_rows, a_rows, b_rows],
          h
        )

      s_qkv == s_z and s_a == s_b ->
        [qkvz_qw, ab_qw] =
          load_seq_with_rollback!([
            fn -> load_fused_qw_gpu!(store, [p_qkv, p_z], cfg, gpu_opts, [c_rows, z_rows], h) end,
            fn -> load_fused_qw_gpu!(store, [p_a, p_b], cfg, gpu_opts, [a_rows, b_rows], h) end
          ])

        {qkvz_qw, ab_qw}

      true ->
        [qkv_qw, z_qw, a_qw, b_qw] =
          load_seq_with_rollback!([
            fn -> load_qw_gpu!(store, p_qkv, cfg, gpu_opts) end,
            fn -> load_qw_gpu!(store, p_z, cfg, gpu_opts) end,
            fn -> load_qw_gpu!(store, p_a, cfg, gpu_opts) end,
            fn -> load_qw_gpu!(store, p_b, cfg, gpu_opts) end
          ])

        {qkv_qw, z_qw, a_qw, b_qw}
    end
  end

  defp load_qsa_in_proj_gpu!(store, ap, cfg, gpu_opts, [q_rows, k_rows, v_rows, idx_rows], h) do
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
        load_fused_qw_gpu!(
          store,
          [p_q, p_k, p_v, p_idx],
          cfg,
          gpu_opts,
          [q_rows, k_rows, v_rows, idx_rows],
          h
        )

      s_q == s_k and s_k == s_v ->
        [qkv_qw, idx_qw] =
          load_seq_with_rollback!([
            fn ->
              load_fused_qw_gpu!(
                store,
                [p_q, p_k, p_v],
                cfg,
                gpu_opts,
                [q_rows, k_rows, v_rows],
                h
              )
            end,
            fn -> load_qw_gpu!(store, p_idx, cfg, gpu_opts) end
          ])

        {qkv_qw, idx_qw}

      true ->
        [q_qw, k_qw, v_qw, idx_qw] =
          load_seq_with_rollback!([
            fn -> load_qw_gpu!(store, p_q, cfg, gpu_opts) end,
            fn -> load_qw_gpu!(store, p_k, cfg, gpu_opts) end,
            fn -> load_qw_gpu!(store, p_v, cfg, gpu_opts) end,
            fn -> load_qw_gpu!(store, p_idx, cfg, gpu_opts) end
          ])

        {q_qw, k_qw, v_qw, idx_qw}
    end
  end

  defp load_ple_kv_proj_gpu!(store, pp, cfg, gpu_opts) do
    p_k = "#{pp}.key_proj"
    p_v = "#{pp}.value_proj"

    if tensor_quant_spec(cfg, p_k) == tensor_quant_spec(cfg, p_v) do
      load_fused_qw_gpu!(
        store,
        [p_k, p_v],
        cfg,
        gpu_opts,
        [cfg.hc_dim, cfg.hidden_size],
        cfg.ple_embed_dim
      )
    else
      [k_qw, v_qw] =
        load_seq_with_rollback!([
          fn -> load_qw_gpu!(store, p_k, cfg, gpu_opts) end,
          fn -> load_qw_gpu!(store, p_v, cfg, gpu_opts) end
        ])

      {k_qw, v_qw}
    end
  end

  @doc false
  def load_ple_gpu!(store, layer_idx, ple_idx, cfg, gpu_opts, io_concurrency) do
    pp = "model.layers.#{layer_idx}.ple"
    table_rows = ngram_head_vocab_sizes(cfg, ple_idx)
    mults = ngram_multipliers(cfg, ple_idx)
    head_dim = cfg.ple_head_dim
    ple_spec = tensor_quant_spec(cfg, "#{pp}.ple_embedding.ngram_embedding.0")

    unless ple_spec.bits == 4 and rem(head_dim, ple_spec.group_size) == 0 do
      raise ArgumentError,
            "GPU-resident PLE requires 4-bit tables with ple_head_dim (#{head_dim}) divisible by group_size (#{ple_spec.group_size}), got #{inspect(ple_spec)}"
    end

    # Pack 16 tables in exact numeric order 0..15 into 8 contiguous 16B-aligned :u8 arenas
    # directly from safetensors shards via DirtyIO pread.
    pair_chunks = 0..(cfg.ngram_heads - 1) |> Enum.chunk_every(2)

    load_pair = fn pair_ids ->
      pair_rows = Enum.map(pair_ids, &Enum.at(table_rows, &1))

      layout =
        Quantization.arena_layout(pair_rows, head_dim,
          type: :bf16,
          group_size: ple_spec.group_size,
          mode: ple_spec.mode
        )

      {ranges_rev, metas_rev} =
        Enum.zip([pair_ids, pair_rows, layout.tables])
        |> Enum.reduce({[], []}, fn {h, expected_rows, seg}, {r_acc, m_acc} ->
          base = "#{pp}.ple_embedding.ngram_embedding.#{h}"
          h_spec = tensor_quant_spec(cfg, base)

          if h_spec != ple_spec do
            raise ArgumentError,
                  "GPU-resident PLE table #{base} spec #{inspect(h_spec)} does not match table 0 #{inspect(ple_spec)}"
          end

          {mw, ms, mb} =
            validate_ple_table_meta!(
              store.entries,
              base,
              expected_rows,
              head_dim,
              ple_spec.group_size,
              ple_spec.mode,
              seg
            )

          r_w = {Map.get(mw, :real_path, mw.shard), mw.offset, seg.w_off, seg.w_len}
          r_s = {Map.get(ms, :real_path, ms.shard), ms.offset, seg.s_off, seg.s_len}

          if ple_spec.mode == :affine do
            r_b = {Map.get(mb, :real_path, mb.shard), mb.offset, seg.b_off, seg.b_len}
            {[r_b, r_s, r_w | r_acc], [mb, ms, mw | m_acc]}
          else
            {[r_s, r_w | r_acc], [ms, mw | m_acc]}
          end
        end)

      Safetensors.load_ranges_verified_to_gpu!(
        {:u, 8},
        {layout.total_bytes},
        Enum.reverse(ranges_rev),
        metas_rev,
        gpu_opts
      )
    end

    arenas = run_parallel_load!(pair_chunks, io_concurrency, load_pair)

    [kv_proj_qw, norm_key, norm_query, norm_conv, conv1d_w] =
      try do
        load_seq_with_rollback!([
          fn -> load_ple_kv_proj_gpu!(store, pp, cfg, gpu_opts) end,
          fn -> load_norm_gpu!(store, "#{pp}.norm_key.weight", gpu_opts) end,
          fn -> load_norm_gpu!(store, "#{pp}.norm_query.weight", gpu_opts) end,
          fn -> load_norm_gpu!(store, "#{pp}.norm_conv.weight", gpu_opts) end,
          fn -> Safetensors.load_tensor_to_gpu!(store, "#{pp}.conv1d.weight", gpu_opts) end
        ])
      rescue
        e ->
          deallocate_loaded_tensors(arenas)
          reraise e, __STACKTRACE__
      catch
        kind, reason ->
          deallocate_loaded_tensors(arenas)
          :erlang.raise(kind, reason, __STACKTRACE__)
      end

    %{
      ple_idx: ple_idx,
      offloaded?: false,
      ple_format: :legacy_tables,
      ple_quant: ple_spec,
      table_rows: table_rows,
      multipliers: mults,
      weights: {List.to_tuple(arenas), kv_proj_qw, norm_key, norm_query, norm_conv, conv1d_w}
    }
  end

  @doc false
  def load_ple_tiered!(store, layer_idx, ple_idx, cfg, gpu_opts, cache_mib) do
    pp = "model.layers.#{layer_idx}.ple"
    table_rows = ngram_head_vocab_sizes(cfg, ple_idx)
    mults = ngram_multipliers(cfg, ple_idx)
    head_dim = cfg.ple_head_dim

    table_specs =
      table_rows
      |> Enum.with_index()
      |> Enum.map(fn {expected_rows, head_i} ->
        base = "#{pp}.ple_embedding.ngram_embedding.#{head_i}"
        spec = tensor_quant_spec(cfg, base)

        {mw, ms, mb} =
          validate_ple_table_meta!(
            store.entries,
            base,
            expected_rows,
            head_dim,
            spec.group_size,
            spec.mode
          )

        w_path = Map.get(mw, :real_path, mw.shard)
        s_path = Map.get(ms, :real_path, ms.shard)
        b_path = if mb != nil, do: Map.get(mb, :real_path, mb.shard), else: nil

        %{
          path: w_path,
          w_path: w_path,
          w_offset: mw.offset,
          s_path: s_path,
          s_offset: ms.offset,
          b_path: b_path,
          b_offset: if(mb != nil, do: mb.offset, else: nil),
          rows: expected_rows,
          dim: head_dim,
          bits: spec.bits,
          group_size: spec.group_size,
          mode: spec.mode,
          type: :bf16
        }
      end)

    tiered_table = TieredTable.open!(table_specs, cache_mib: cache_mib, nocache: true)

    [kv_proj_qw, norm_key, norm_query, norm_conv, conv1d_w] =
      try do
        load_seq_with_rollback!([
          fn -> load_ple_kv_proj_gpu!(store, pp, cfg, gpu_opts) end,
          fn -> load_norm_gpu!(store, "#{pp}.norm_key.weight", gpu_opts) end,
          fn -> load_norm_gpu!(store, "#{pp}.norm_query.weight", gpu_opts) end,
          fn -> load_norm_gpu!(store, "#{pp}.norm_conv.weight", gpu_opts) end,
          fn -> Safetensors.load_tensor_to_gpu!(store, "#{pp}.conv1d.weight", gpu_opts) end
        ])
      rescue
        e ->
          TieredTable.close(tiered_table)
          reraise e, __STACKTRACE__
      catch
        kind, reason ->
          TieredTable.close(tiered_table)
          :erlang.raise(kind, reason, __STACKTRACE__)
      end

    %{
      ple_idx: ple_idx,
      offloaded?: true,
      ple_format: :legacy_tables,
      tiered_table: tiered_table,
      tiered_tables: [tiered_table],
      table_rows: table_rows,
      multipliers: mults,
      weights: {kv_proj_qw, norm_key, norm_query, norm_conv, conv1d_w}
    }
  end

  @doc false
  def load_ple_store_tiered!(store, layer_idx, ple_idx, cfg, manifest, gpu_opts, cache_mib) do
    pp = "model.layers.#{layer_idx}.ple"
    table_rows = ngram_head_vocab_sizes(cfg, ple_idx)
    mults = ngram_multipliers(cfg, ple_idx)

    {head_offsets, _total} =
      Enum.map_reduce(table_rows, 0, fn sz, off -> {off, off + sz} end)

    shard_mibs = split_cache_mib(cache_mib, length(manifest.shards))

    opened_shards =
      Enum.zip(manifest.shards, shard_mibs)
      |> Enum.reduce([], fn {sh, sh_mib}, acc ->
        spec = %{
          w_path: sh.w_path,
          w_offset: sh.w_offset,
          s_path: sh.s_path,
          s_offset: sh.s_offset,
          b_path: sh.b_path,
          b_offset: sh.b_offset,
          rows: sh.row_count,
          dim: manifest.row_width,
          bits: manifest.bits,
          group_size: manifest.group_size,
          mode: manifest.mode,
          type: :bf16
        }

        try do
          tt = TieredTable.open!([spec], cache_mib: sh_mib, nocache: true, io_threads: 4)

          [
            %{
              row_start: sh.row_start,
              row_end: sh.row_end,
              row_count: sh.row_count,
              tiered_table: tt
            }
            | acc
          ]
        rescue
          e ->
            Enum.each(acc, &TieredTable.close(&1.tiered_table))
            reraise e, __STACKTRACE__
        catch
          kind, reason ->
            Enum.each(acc, &TieredTable.close(&1.tiered_table))
            :erlang.raise(kind, reason, __STACKTRACE__)
        end
      end)
      |> Enum.reverse()

    tiered_tables = Enum.map(opened_shards, & &1.tiered_table)

    [kv_proj_qw, norm_key, norm_query, norm_conv, conv1d_w] =
      try do
        load_seq_with_rollback!([
          fn -> load_ple_kv_proj_gpu!(store, pp, cfg, gpu_opts) end,
          fn -> load_norm_gpu!(store, "#{pp}.norm_key.weight", gpu_opts) end,
          fn -> load_norm_gpu!(store, "#{pp}.norm_query.weight", gpu_opts) end,
          fn -> load_norm_gpu!(store, "#{pp}.norm_conv.weight", gpu_opts) end,
          fn -> Safetensors.load_tensor_to_gpu!(store, "#{pp}.conv1d.weight", gpu_opts) end
        ])
      rescue
        e ->
          Enum.each(tiered_tables, &TieredTable.close/1)
          reraise e, __STACKTRACE__
      catch
        kind, reason ->
          Enum.each(tiered_tables, &TieredTable.close/1)
          :erlang.raise(kind, reason, __STACKTRACE__)
      end

    %{
      ple_idx: ple_idx,
      offloaded?: true,
      ple_format: :ple_store,
      tiered_table: nil,
      tiered_tables: tiered_tables,
      ple_shards: List.to_tuple(opened_shards),
      head_offsets: List.to_tuple(head_offsets),
      ple_quant: %{bits: manifest.bits, group_size: manifest.group_size, mode: manifest.mode},
      table_rows: table_rows,
      multipliers: mults,
      weights: {kv_proj_qw, norm_key, norm_query, norm_conv, conv1d_w}
    }
  end

  defp split_cache_mib(0, n), do: List.duplicate(0, n)

  defp split_cache_mib(total_mib, n) when is_integer(total_mib) and total_mib > 0 and n >= 1 do
    base = div(total_mib, n)
    rem_m = rem(total_mib, n)
    for i <- 0..(n - 1), do: base + if(i < rem_m, do: 1, else: 0)
  end

  @doc """
  Returns aggregated `TieredTable.stats/1` across all backing tables of an offloaded PLE entry.
  """
  def ple_tiered_stats(ple_entry) when is_map(ple_entry) do
    tables =
      case Map.get(ple_entry, :tiered_tables) do
        list when is_list(list) and list != [] ->
          list

        _ ->
          case Map.get(ple_entry, :tiered_table) do
            %TieredTable{} = tt -> [tt]
            _ -> []
          end
      end

    init = %{
      cache_bytes: 0,
      capacity_bytes: 0,
      hits: 0,
      misses: 0,
      disk_read_bytes: 0,
      open_fds: 0,
      prefetches: 0,
      protected_bytes: 0,
      probationary_bytes: 0,
      io_uring_enabled: false,
      io_uring_reads: 0
    }

    Enum.reduce(tables, init, fn tt, acc ->
      st = TieredTable.stats(tt)

      %{
        cache_bytes: acc.cache_bytes + st.cache_bytes,
        capacity_bytes: acc.capacity_bytes + st.capacity_bytes,
        hits: acc.hits + st.hits,
        misses: acc.misses + st.misses,
        disk_read_bytes: acc.disk_read_bytes + st.disk_read_bytes,
        open_fds: acc.open_fds + st.open_fds,
        prefetches: acc.prefetches + st.prefetches,
        protected_bytes: acc.protected_bytes + st.protected_bytes,
        probationary_bytes: acc.probationary_bytes + st.probationary_bytes,
        io_uring_enabled: acc.io_uring_enabled or st.io_uring_enabled,
        io_uring_reads: acc.io_uring_reads + st.io_uring_reads
      }
    end)
  end

  @doc false
  def resolve_ple_offload_opts!(nil, nil), do: {false, 0}
  def resolve_ple_offload_opts!(false, nil), do: {false, 0}
  def resolve_ple_offload_opts!(false, 0), do: {false, 0}

  def resolve_ple_offload_opts!(false, m) when is_integer(m) and m > 0 do
    raise ArgumentError, "cannot set :ple_cache_mib (#{m}) when :ple_offload is false"
  end

  def resolve_ple_offload_opts!(nil, 0), do: {false, 0}
  def resolve_ple_offload_opts!(nil, m) when is_integer(m) and m > 0, do: {true, m}
  def resolve_ple_offload_opts!(true, nil), do: {true, 256}
  def resolve_ple_offload_opts!(true, m) when is_integer(m) and m >= 0, do: {true, m}

  def resolve_ple_offload_opts!(offload, cache_mib) do
    raise ArgumentError,
          "invalid PLE offload options ple_offload=#{inspect(offload)}, ple_cache_mib=#{inspect(cache_mib)}"
  end

  @doc """
  Closes any storage-backed PLE `TieredTable` handles held by `model`.
  """
  def close_model(model) when is_map(model) do
    model
    |> Map.get(:ple, %{})
    |> Enum.each(fn {_idx, entry} ->
      tables =
        case Map.get(entry, :tiered_tables) do
          list when is_list(list) and list != [] ->
            list

          _ ->
            case Map.get(entry, :tiered_table) do
              %TieredTable{} = tt -> [tt]
              _ -> []
            end
        end

      Enum.each(tables, fn
        %TieredTable{} = tt -> TieredTable.close(tt)
        _ -> :ok
      end)
    end)

    :ok
  end

  defp load_seq_with_rollback!(loaders) do
    loaders
    |> Enum.reduce([], fn loader, acc ->
      try do
        [loader.() | acc]
      rescue
        e ->
          deallocate_loaded_tensors(acc)
          reraise e, __STACKTRACE__
      catch
        kind, reason ->
          deallocate_loaded_tensors(acc)
          :erlang.raise(kind, reason, __STACKTRACE__)
      end
    end)
    |> Enum.reverse()
  end

  defp deallocate_loaded_tensors(%TieredTable{} = tt) do
    TieredTable.close(tt)
  end

  defp deallocate_loaded_tensors(%Nx.Tensor{data: %Backend{device: :gpu}} = t) do
    _ = Nx.backend_deallocate(t)
    :ok
  end

  defp deallocate_loaded_tensors(%Nx.Tensor{}), do: :ok

  defp deallocate_loaded_tensors(%DarkFlameMaster.QuantizedWeight{
         packed: p,
         scales: s,
         biases: b
       }) do
    deallocate_loaded_tensors(p)
    deallocate_loaded_tensors(s)
    deallocate_loaded_tensors(b)
  end

  defp deallocate_loaded_tensors(tuple) when is_tuple(tuple) do
    tuple |> Tuple.to_list() |> Enum.each(&deallocate_loaded_tensors/1)
  end

  defp deallocate_loaded_tensors(list) when is_list(list) do
    Enum.each(list, &deallocate_loaded_tensors/1)
  end

  defp deallocate_loaded_tensors(map) when is_map(map) and not is_struct(map) do
    Enum.each(map, fn {_k, v} -> deallocate_loaded_tensors(v) end)
  end

  defp deallocate_loaded_tensors(_), do: :ok

  defp run_parallel_load!(enum, concurrency, fun) do
    if concurrency <= 1 do
      enum
      |> Enum.reduce([], fn item, acc ->
        try do
          [fun.(item) | acc]
        rescue
          e ->
            deallocate_loaded_tensors(acc)
            reraise e, __STACKTRACE__
        catch
          kind, reason ->
            deallocate_loaded_tensors(acc)
            :erlang.raise(kind, reason, __STACKTRACE__)
        end
      end)
      |> Enum.reverse()
    else
      {ok_rev, first_err} =
        enum
        |> Task.async_stream(
          fn item ->
            try do
              {:ok, fun.(item)}
            rescue
              e -> {:raise, e, __STACKTRACE__}
            catch
              kind, reason -> {:throw, kind, reason, __STACKTRACE__}
            end
          end,
          max_concurrency: concurrency,
          ordered: true,
          timeout: :infinity,
          on_timeout: :kill_task
        )
        |> Enum.reduce({[], nil}, fn
          {:ok, {:ok, val}}, {acc, err} ->
            {[val | acc], err}

          {:ok, {:raise, e, st}}, {acc, nil} ->
            {acc, {:raise, e, st}}

          {:ok, {:throw, kind, reason, st}}, {acc, nil} ->
            {acc, {:throw, kind, reason, st}}

          {:exit, reason}, {acc, nil} ->
            {acc, {:exit, reason}}

          _other_err, {acc, err} ->
            {acc, err}
        end)

      case first_err do
        nil ->
          Enum.reverse(ok_rev)

        {:raise, e, st} ->
          deallocate_loaded_tensors(ok_rev)
          reraise e, st

        {:throw, kind, reason, st} ->
          deallocate_loaded_tensors(ok_rev)
          :erlang.raise(kind, reason, st)

        {:exit, reason} ->
          deallocate_loaded_tensors(ok_rev)
          raise RuntimeError, "parallel weight load task exited: #{inspect(reason)}"
      end
    end
  end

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

    {ple_bits, ple_gs, ple_mode} =
      case ple_store do
        {:ple_store, m} ->
          {m.bits, m.group_size, m.mode}

        _ ->
          {Map.get(cfg, :bits, 4), Map.get(cfg, :group_size, 64),
           Map.get(cfg, :quant_mode, :affine)}
      end

    meta_bytes_per_group = if ple_mode == :symmetric, do: 2, else: 4

    ple_count =
      case Map.fetch(cfg, :ple_layer_ids) do
        {:ok, ids} when is_list(ids) -> length(ids)
        _ -> if(ple_ngram_bytes > 0, do: 1, else: 0)
      end

    ple_weight_bytes_per_row = div(cfg.ple_head_dim * ple_bits, 8)

    ple_row =
      ple_count * cfg.ngram_heads *
        (ple_weight_bytes_per_row + div(cfg.ple_head_dim, ple_gs) * meta_bytes_per_group)

    {non_sparse + tied_lm_head_bytes + active_switch + embed_row + ple_row, ple_ngram_bytes}
  end

  ## Core Nx.defn Building Blocks (100% Native Metal 4)

  deftransformp const_tensor(val, type) do
    Nx.tensor(val, type: type)
  end

  deftransformp sqrt_const_tensor(val, type) do
    Nx.tensor(:math.sqrt(val * 1.0), type: type)
  end

  deftransformp const_slice_tensor(list, start, count, type, shape) do
    list |> Enum.slice(start, count) |> Nx.tensor(type: type) |> Nx.reshape(shape)
  end

  deftransformp validate_ple_ngram_opts!(opts) do
    check_ple_ngram_opts!(opts)
  end

  defp check_ple_ngram_opts!(opts) do
    ngram_size = Keyword.get(opts, :ngram_size, 3)
    mults = Keyword.fetch!(opts, :ple_multipliers)

    unless ngram_size == 3 and is_list(mults) and length(mults) == 3 do
      raise ArgumentError,
            "ple_sublayer requires ngram_size == 3 and 3 multipliers, got ngram_size=#{inspect(ngram_size)}, multipliers=#{inspect(mults)}"
    end

    mults
  end

  defnp split_swiglu(gate_up) do
    half = div(Nx.axis_size(gate_up, -1), 2)
    g = Nx.slice_along_axis(gate_up, 0, half, axis: -1)
    u = Nx.slice_along_axis(gate_up, half, half, axis: -1)
    g * Nx.sigmoid(g) * u
  end

  deftransformp(hc_norm_weight({hc_norm_w, _w_down, _w_up}), do: hc_norm_w)
  deftransformp(hc_norm_weight({hc_norm_w, _w_down, _w_up, _w_inj}), do: hc_norm_w)

  deftransformp(hc_up_weight({_hc_norm_w, _w_down, w_up}), do: w_up)
  deftransformp(hc_up_weight({_hc_norm_w, _w_down, w_up, _w_inj}), do: w_up)

  deftransformp project_hc_down(normed, {_hc_norm_w, w_down, _w_up}) do
    Quantization.matmul(normed, w_down)
  end

  deftransformp project_hc_down(normed, {_hc_norm_w, w_down, _w_up, w_inj}) do
    down_low = Quantization.matmul(normed, w_down)
    inj = Nx.dot(normed, [-1], w_inj, [-1])
    Nx.concatenate([down_low, inj], axis: -1)
  end

  deftransformp project_shared_gate(x2d, %DarkFlameMaster.QuantizedWeight{} = qw) do
    Quantization.matmul(x2d, qw)
  end

  deftransformp project_shared_gate(x2d, %Nx.Tensor{} = w) do
    Nx.dot(x2d, [-1], w, [-1])
  end

  deftransformp split_gdn_projs(
                  x,
                  %DarkFlameMaster.QuantizedWeight{} = in_proj_qw,
                  conv_dim,
                  val_dim,
                  n_v,
                  dv,
                  b,
                  t
                ) do
    proj = Quantization.matmul(x, in_proj_qw)
    mixed_qkv = Nx.slice_along_axis(proj, 0, conv_dim, axis: -1)
    z = Nx.slice_along_axis(proj, conv_dim, val_dim, axis: -1) |> Nx.reshape({b, t, n_v, dv})
    a = Nx.slice_along_axis(proj, conv_dim + val_dim, n_v, axis: -1)
    b_in = Nx.slice_along_axis(proj, conv_dim + val_dim + n_v, n_v, axis: -1)
    {mixed_qkv, z, a, b_in}
  end

  deftransformp split_gdn_projs(x, {qkvz_qw, ab_qw}, conv_dim, val_dim, n_v, dv, b, t) do
    proj_qkvz = Quantization.matmul(x, qkvz_qw)
    mixed_qkv = Nx.slice_along_axis(proj_qkvz, 0, conv_dim, axis: -1)
    z = Nx.slice_along_axis(proj_qkvz, conv_dim, val_dim, axis: -1) |> Nx.reshape({b, t, n_v, dv})
    proj_ab = Quantization.matmul(x, ab_qw)
    a = Nx.slice_along_axis(proj_ab, 0, n_v, axis: -1)
    b_in = Nx.slice_along_axis(proj_ab, n_v, n_v, axis: -1)
    {mixed_qkv, z, a, b_in}
  end

  deftransformp split_gdn_projs(x, {qkv_qw, z_qw, a_qw, b_qw}, _conv_dim, _val_dim, n_v, dv, b, t) do
    mixed_qkv = Quantization.matmul(x, qkv_qw)
    z = Quantization.matmul(x, z_qw) |> Nx.reshape({b, t, n_v, dv})
    a = Quantization.matmul(x, a_qw)
    b_in = Quantization.matmul(x, b_qw)
    {mixed_qkv, z, a, b_in}
  end

  deftransformp split_qsa_projs(
                  x,
                  %DarkFlameMaster.QuantizedWeight{} = qkv_idx_qw,
                  h_q,
                  h_kv,
                  d,
                  idx_heads,
                  idx_dim
                ) do
    q_elems = h_q * 2 * d
    kv_elems = h_kv * d
    k_off = q_elems
    v_off = k_off + kv_elems
    idx_q_off = v_off + kv_elems
    idx_k_off = idx_q_off + idx_heads * idx_dim
    proj = Quantization.matmul(x, qkv_idx_qw)
    {proj, k_off, v_off, proj, idx_q_off, idx_k_off}
  end

  deftransformp split_qsa_projs(x, {qkv_qw, idx_qk_qw}, h_q, h_kv, d, idx_heads, idx_dim) do
    q_elems = h_q * 2 * d
    kv_elems = h_kv * d
    k_off = q_elems
    v_off = k_off + kv_elems
    proj_qkv = Quantization.matmul(x, qkv_qw)
    proj_idx = Quantization.matmul(x, idx_qk_qw)
    {proj_qkv, k_off, v_off, proj_idx, 0, idx_heads * idx_dim}
  end

  deftransformp split_qsa_projs(
                  x,
                  {q_qw, k_qw, v_qw, idx_qk_qw},
                  h_q,
                  h_kv,
                  d,
                  idx_heads,
                  idx_dim
                ) do
    q_elems = h_q * 2 * d
    kv_elems = h_kv * d
    k_off = q_elems
    v_off = k_off + kv_elems
    proj_q = Quantization.matmul(x, q_qw)
    proj_k = Quantization.matmul(x, k_qw)
    proj_v = Quantization.matmul(x, v_qw)
    proj_qkv = Nx.concatenate([proj_q, proj_k, proj_v], axis: -1)
    proj_idx = Quantization.matmul(x, idx_qk_qw)
    {proj_qkv, k_off, v_off, proj_idx, 0, idx_heads * idx_dim}
  end

  deftransformp project_ple_kv(emb, %DarkFlameMaster.QuantizedWeight{} = kv_proj_qw, hc_dim, d) do
    kv = Quantization.matmul(emb, kv_proj_qw)
    key_raw = Nx.slice_along_axis(kv, 0, hc_dim, axis: -1)
    value = Nx.slice_along_axis(kv, hc_dim, d, axis: -1)
    {key_raw, value}
  end

  deftransformp project_ple_kv(emb, {key_proj_qw, value_proj_qw}, _hc_dim, _d) do
    {Quantization.matmul(emb, key_proj_qw), Quantization.matmul(emb, value_proj_qw)}
  end

  defnp gated_residual_combine(hyper, hc_w, opts) do
    hc = opts[:hc_count]
    d = opts[:hidden_size]
    lowrank = opts[:hc_lowrank]
    eps = opts[:rms_norm_eps]

    normed =
      NN.grouped_rms_norm(hyper, hc_norm_weight(hc_w), d, eps: eps, cast_before_gamma: true)

    down = project_hc_down(normed, hc_w)

    down_low = Nx.slice_along_axis(down, 0, lowrank, axis: -1)
    hc_bf16 = const_tensor(hc * 1.0, :bf16)
    scaled = Nx.divide(down_low, hc_bf16)
    act = Nx.multiply(scaled, Nx.sigmoid(scaled))

    up = Quantization.matmul(act, hc_up_weight(hc_w))
    mixed = NN.gated_group_mix(up, normed, hc, reduce: :mean, round_intermediate: true)
    {mixed, down}
  end

  defnp gated_residual_mix(hyper, {hc_norm_w, w_down, w_up}, opts) do
    hc = opts[:hc_count]
    d = opts[:hidden_size]
    lowrank = opts[:hc_lowrank]
    eps = opts[:rms_norm_eps]

    normed = NN.grouped_rms_norm(hyper, hc_norm_w, d, eps: eps, cast_before_gamma: true)
    down = Quantization.matmul(normed, w_down)

    down_low = Nx.slice_along_axis(down, 0, lowrank, axis: -1)
    scaled = Nx.divide(down_low, const_tensor(hc * 1.0, :bf16))
    act = Nx.multiply(scaled, Nx.sigmoid(scaled))

    up = Quantization.matmul(act, w_up)
    NN.gated_group_mix(up, normed, hc, reduce: :mean, round_intermediate: true)
  end

  defnp hc_inject(hyper, sub_out, down, opts) do
    hc = opts[:hc_count]
    lowrank = opts[:hc_lowrank]

    NN.broadcast_gated_add(hyper, sub_out, down, hc,
      offset: lowrank,
      activation: :sigmoid_scale,
      scale_div: hc * 1.0,
      scale_mul: 2.0,
      round_act: true
    )
  end

  defnp sparse_moe_block(
          x,
          {router_w, gate_qw, up_qw, down_qw, shared_gate_up_qw, shared_down_qw, shared_gate_qw},
          opts
        ) do
    d = opts[:hidden_size]
    top_k = opts[:num_experts_per_tok]
    {b, t, _} = Nx.shape(x)
    x2d = Nx.reshape(x, {b * t, d})

    # Router in f32 (BF16_GEMV_F32 / BF16_GEMM_F32 + TOP_K_NORM_F32)
    logits = Nx.dot(Nx.as_type(x2d, :f32), [1], Nx.as_type(router_w, :f32), [1])
    {vals, idx} = Nx.top_k(logits, k: top_k)
    vm = Nx.reduce_max(vals, axes: [-1], keep_axes: true)
    ve = Nx.exp(Nx.subtract(vals, vm))
    wts = Nx.divide(ve, Nx.sum(ve, axes: [-1], keep_axes: true))

    # Shared expert: merged gate+up hits fused SwiGLU GEMV at M=1
    sh_mid = Quantization.matmul(x2d, shared_gate_up_qw) |> split_swiglu()
    sh_out = Quantization.matmul(sh_mid, shared_down_qw)
    sh_gate = Nx.sigmoid(project_shared_gate(x2d, shared_gate_qw))
    sh_gated = Nx.multiply(sh_gate, sh_out)

    # Routed experts: M<=8 fuses into 2-dispatch GLU + COMBINE (with sh_gated residual);
    # M>8 uses shared MOE_ROUTE_PLAN + GATHER_QMM_EXPERT + WEIGHTED_COMBINE.
    g = Quantization.gather_matmul(x2d, gate_qw, idx)
    u = Quantization.gather_matmul(x2d, up_qw, idx)
    mid = Nx.multiply(Nx.multiply(g, Nx.sigmoid(g)), u)
    down = Quantization.gather_matmul(mid, down_qw, idx)

    combined =
      Nx.sum(Nx.multiply(Nx.as_type(down, :f32), Nx.new_axis(wts, -1)), axes: [1])
      |> Nx.as_type(:bf16)

    out2d = Nx.add(combined, sh_gated)
    Nx.reshape(out2d, {b, t, d})
  end

  defnp deltanet_sublayer(
          x,
          conv_state,
          rec_state,
          {in_proj_qw, conv1d_w, a_log, dt_bias, norm_w, out_proj_qw},
          opts
        ) do
    n_k = opts[:linear_num_key_heads]
    n_v = opts[:linear_num_value_heads]
    dk = opts[:linear_key_head_dim]
    dv = opts[:linear_value_head_dim]
    key_dim = n_k * dk
    val_dim = n_v * dv
    conv_dim = 2 * key_dim + val_dim
    eps = opts[:rms_norm_eps]
    gate_act = opts[:output_gate_type]
    {b, t, _} = Nx.shape(x)

    {mixed_qkv, z, a, b_in} = split_gdn_projs(x, in_proj_qw, conv_dim, val_dim, n_v, dv, b, t)

    {conv_out, conv_state_new} =
      NN.causal_depthwise_conv1d(mixed_qkv, conv1d_w, conv_state,
        dilation: 1,
        activation: :silu,
        round_conv: true
      )

    q = Nx.slice_along_axis(conv_out, 0, key_dim, axis: -1) |> Nx.reshape({b, t, n_k, dk})
    k = Nx.slice_along_axis(conv_out, key_dim, key_dim, axis: -1) |> Nx.reshape({b, t, n_k, dk})

    v =
      Nx.slice_along_axis(conv_out, 2 * key_dim, val_dim, axis: -1) |> Nx.reshape({b, t, n_v, dv})

    {gdn_out, rec_state_new} =
      Recurrence.gated_delta_from_ab(q, k, v, a, b_in, a_log, dt_bias, rec_state,
        normalize_qk: true,
        eps: eps
      )

    if opts[:last_token_only?] do
      gdn_last = NN.slice_last_token(gdn_out, axis: 1)
      z_last = NN.slice_last_token(z, axis: 1)

      normed =
        NN.gated_rms_norm(gdn_last, norm_w, z_last,
          eps: eps,
          cast_before_gamma: true,
          gate_activation: gate_act,
          round_before_gate: true
        )

      out = Quantization.matmul(Nx.reshape(normed, {b, 1, val_dim}), out_proj_qw)
      {out, conv_state_new, rec_state_new}
    else
      normed =
        NN.gated_rms_norm(gdn_out, norm_w, z,
          eps: eps,
          cast_before_gamma: true,
          gate_activation: gate_act,
          round_before_gate: true
        )

      out = Quantization.matmul(Nx.reshape(normed, {b, t, val_dim}), out_proj_qw)
      {out, conv_state_new, rec_state_new}
    end
  end

  defnp qsa_sublayer(
          x,
          k_cache,
          v_cache,
          raw_k_cache,
          blk_k_cache,
          pos,
          {qkv_idx_qw, q_norm, k_norm, idx_q_norm, idx_k_norm, o_proj_qw},
          opts
        ) do
    h_q = opts[:num_attention_heads]
    h_kv = opts[:num_key_value_heads]
    d = opts[:head_dim]
    rot_dim = opts[:rotary_dim]
    rope_theta = opts[:rope_theta]
    eps = opts[:rms_norm_eps]
    idx_heads = opts[:indexer_n_heads]
    idx_dim = opts[:indexer_head_dim]
    comp_r = opts[:indexer_compress_ratio]
    blk_topk = opts[:indexer_block_topk]
    budget = opts[:indexer_budget]
    sparse? = opts[:sparse?]
    {b, t, _} = Nx.shape(x)

    {proj_qkv, k_off, v_off, proj_idx, idx_q_off, idx_k_off} =
      split_qsa_projs(x, qkv_idx_qw, h_q, h_kv, d, idx_heads, idx_dim)

    {q, gate, k_cache_new, v_cache_new} =
      Attention.qkv_post_ex(proj_qkv, proj_qkv, proj_qkv, k_cache, v_cache,
        num_heads: h_q,
        rotary_dim: rot_dim,
        rope_theta: rope_theta,
        traditional: false,
        pos: pos,
        q_gamma: q_norm,
        k_gamma: k_norm,
        eps: eps,
        cast_before_gamma: true,
        interleaved_gate: true,
        q_head_stride: 2 * d,
        q_off: 0,
        k_off: k_off,
        v_off: v_off,
        q_layout: :bshd,
        kv_layout: :bhsd
      )

    {raw_k_new, blk_k_new} =
      qsa_key_compress_append(proj_idx, raw_k_cache, blk_k_cache, pos,
        raw_off: idx_k_off,
        compress_ratio: comp_r,
        rotary_dim: rot_dim,
        rope_theta: rope_theta,
        traditional: false,
        k_gamma: idx_k_norm,
        eps: eps,
        cast_before_gamma: true
      )

    attn_out =
      if sparse? do
        sel_idx =
          qsa_block_sparse_select(proj_idx, idx_q_norm, blk_k_new, pos,
            num_heads: idx_heads,
            q_off: idx_q_off,
            compress_ratio: comp_r,
            block_topk: blk_topk,
            budget: budget,
            rotary_dim: rot_dim,
            rope_theta: rope_theta,
            traditional: false,
            eps: eps,
            cast_before_gamma: true
          )

        Attention.flash_gqa(q, k_cache_new, v_cache_new, pos, sel_idx,
          q_layout: :bshd,
          kv_layout: :bhsd,
          gate: gate,
          gate_activation: :sigmoid_native
        )
      else
        Attention.flash_gqa(q, k_cache_new, v_cache_new, pos, nil,
          q_layout: :bshd,
          kv_layout: :bhsd,
          gate: gate,
          gate_activation: :sigmoid_native
        )
      end

    out =
      if opts[:last_token_only?] do
        attn_last = NN.slice_last_token(attn_out, axis: 1)
        Quantization.matmul(Nx.reshape(attn_last, {b, 1, h_q * d}), o_proj_qw)
      else
        Quantization.matmul(Nx.reshape(attn_out, {b, t, h_q * d}), o_proj_qw)
      end

    {out, k_cache_new, v_cache_new, raw_k_new, blk_k_new}
  end

  @doc false
  defn ple_ngram_rows(ids, ple_hist, opts \\ []) do
    eos = opts[:eos_token_id]
    h_per = opts[:heads_per_ngram]
    table_rows = opts[:ple_table_rows]
    [m0, m1, m2] = validate_ple_ngram_opts!(opts)
    {b, t} = Nx.shape(ids)

    # Update 2-token history ring and compute EOS-clamped [t0, t1, t2]
    history = Nx.concatenate([ple_hist, ids], axis: 1)
    hist_new = Nx.slice(history, [0, t], [b, 2])

    t0 = ids
    t1 = Nx.slice(history, [0, 1], [b, t])
    t2_raw = Nx.slice(history, [0, 0], [b, t])
    eos_t = const_tensor(eos, :s64)
    t2 = Nx.select(Nx.equal(t1, eos_t), eos_t, t2_raw)

    # Exact splitmix64 N-gram hash in s64 (max product 5.886e18 < 2^63-1, bit 63 stays 0)
    h2 =
      Nx.bitwise_xor(
        Nx.multiply(t0, const_tensor(m0, :s64)),
        Nx.multiply(t1, const_tensor(m1, :s64))
      )
      |> Nx.reshape({b, t, 1})

    h3 =
      Nx.bitwise_xor(h2, Nx.multiply(t2, const_tensor(m2, :s64)) |> Nx.reshape({b, t, 1}))

    sizes_2 = const_slice_tensor(table_rows, 0, h_per, :s64, {1, 1, h_per})
    sizes_3 = const_slice_tensor(table_rows, h_per, h_per, :s64, {1, 1, h_per})

    rows =
      Nx.concatenate([Nx.remainder(h2, sizes_2), Nx.remainder(h3, sizes_3)], axis: -1)
      |> Nx.as_type(:s32)

    {rows, hist_new}
  end

  @doc false
  defn ple_ngram_rows_tree(ids, ple_hist, parents, opts \\ []) do
    eos = opts[:eos_token_id]
    h_per = opts[:heads_per_ngram]
    table_rows = opts[:ple_table_rows]
    [m0, m1, m2] = validate_ple_ngram_opts!(opts)
    {b, m} = Nx.shape(ids)

    pool = Nx.concatenate([ple_hist, ids], axis: 1) |> Nx.reshape({2 + m})
    idx_node = Nx.iota({m}, type: :s32)
    valid_p = Nx.logical_and(Nx.greater_equal(parents, 0), Nx.less(parents, idx_node))
    p1 = Nx.select(valid_p, parents, -1)
    p1_clamped = Nx.max(p1, 0)
    p2_raw = Nx.take(p1, p1_clamped, axis: 0)

    idx1 = Nx.add(p1, 2)
    idx2 = Nx.select(Nx.less(p1, 0), 0, Nx.add(p2_raw, 2))

    t0 = ids
    t1 = pool |> Nx.take(idx1, axis: 0) |> Nx.reshape({b, m})
    t2_raw = pool |> Nx.take(idx2, axis: 0) |> Nx.reshape({b, m})
    eos_t = const_tensor(eos, :s64)
    t2 = Nx.select(Nx.equal(t1, eos_t), eos_t, t2_raw)

    h2 =
      Nx.bitwise_xor(
        Nx.multiply(t0, const_tensor(m0, :s64)),
        Nx.multiply(t1, const_tensor(m1, :s64))
      )
      |> Nx.reshape({b, m, 1})

    h3 =
      Nx.bitwise_xor(h2, Nx.multiply(t2, const_tensor(m2, :s64)) |> Nx.reshape({b, m, 1}))

    sizes_2 = const_slice_tensor(table_rows, 0, h_per, :s64, {1, 1, h_per})
    sizes_3 = const_slice_tensor(table_rows, h_per, h_per, :s64, {1, 1, h_per})

    Nx.concatenate([Nx.remainder(h2, sizes_2), Nx.remainder(h3, sizes_3)], axis: -1)
    |> Nx.as_type(:s32)
  end

  @doc false
  def ple_ngram_rows_tree_cpu(token_ids, parents, {prev2, prev1}, opts)
      when is_list(token_ids) and is_list(parents) and is_integer(prev2) and is_integer(prev1) do
    eos = Keyword.fetch!(opts, :eos_token_id)
    h_per = Keyword.fetch!(opts, :heads_per_ngram)
    table_rows = Keyword.fetch!(opts, :ple_table_rows)
    [m0, m1, m2] = check_ple_ngram_opts!(opts)
    sizes_2 = Enum.slice(table_rows, 0, h_per)
    sizes_3 = Enum.slice(table_rows, h_per, h_per)
    toks = List.to_tuple(token_ids)
    pars = List.to_tuple(parents)
    m = tuple_size(toks)

    for i <- 0..(m - 1), into: <<>> do
      t0 = elem(toks, i)
      raw_p1 = elem(pars, i)
      p1 = if raw_p1 >= 0 and raw_p1 < i, do: raw_p1, else: -1

      {t1, t2_raw} =
        if p1 < 0 do
          {prev1, prev2}
        else
          raw_p2 = elem(pars, p1)
          p2 = if raw_p2 >= 0 and raw_p2 < p1, do: raw_p2, else: -1
          {elem(toks, p1), if(p2 < 0, do: prev1, else: elem(toks, p2))}
        end

      t2 = if t1 == eos, do: eos, else: t2_raw
      h2 = bxor(t0 * m0, t1 * m1)
      h3 = bxor(h2, t2 * m2)

      for(s <- sizes_2, into: <<>>, do: <<rem(h2, s)::little-signed-32>>) <>
        for(s <- sizes_3, into: <<>>, do: <<rem(h3, s)::little-signed-32>>)
    end
  end

  defp gather_ple_emb_tree_cpu(cfg, ple_entry, tokens_list, parents_list, ph, ple_hist_cpu, idx) do
    ph_key = ple_hist_key(ph)

    hist_pair =
      case Map.get(ple_hist_cpu, idx) do
        {^ph_key, pair} ->
          pair

        _ ->
          [p2, p1] = read_tensor_flat_list_unpinned!(ph)
          {p2, p1}
      end

    rows_bin =
      ple_ngram_rows_tree_cpu(tokens_list, parents_list, hist_pair, ple_opts_for(cfg, ple_entry))

    emb_bin = gather_ple_rows_tiered!(ple_entry, rows_bin, cfg)

    emb_bin
    |> Nx.from_binary({:bf, 16}, backend: Nx.BinaryBackend)
    |> Nx.reshape({1, length(tokens_list), cfg.ple_embed_dim})
  end

  defnp ple_hist_commit(ids, ple_hist, path_with_len) do
    {m_plus_1} = Nx.shape(path_with_len)
    m = m_plus_1 - 1

    a =
      path_with_len
      |> Nx.slice([0], [1])
      |> Nx.reshape({})
      |> Nx.max(0)
      |> Nx.min(m)

    path_idx =
      path_with_len
      |> Nx.slice([1], [m])
      |> Nx.max(0)
      |> Nx.min(m - 1)

    ids_1d = Nx.reshape(ids, {m})
    accepted_ids = Nx.take(ids_1d, path_idx, axis: 0)
    hist_1d = Nx.reshape(ple_hist, {2})
    pool = Nx.concatenate([hist_1d, accepted_ids], axis: 0)
    out_idx = Nx.add(Nx.iota({2}, type: :s32), a)
    pool |> Nx.take(out_idx, axis: 0) |> Nx.reshape({1, 2})
  end

  @doc false
  def ple_ngram_rows_cpu(token_ids, {prev2, prev1}, opts)
      when is_list(token_ids) and is_integer(prev2) and is_integer(prev1) do
    eos = Keyword.fetch!(opts, :eos_token_id)
    h_per = Keyword.fetch!(opts, :heads_per_ngram)
    table_rows = Keyword.fetch!(opts, :ple_table_rows)
    [m0, m1, m2] = check_ple_ngram_opts!(opts)
    sizes_2 = Enum.slice(table_rows, 0, h_per)
    sizes_3 = Enum.slice(table_rows, h_per, h_per)

    {chunks_rev, next_hist} =
      Enum.reduce(token_ids, {[], {prev2, prev1}}, fn t0, {acc, {p2, p1}} ->
        t1 = p1
        t2 = if t1 == eos, do: eos, else: p2
        h2 = bxor(t0 * m0, t1 * m1)
        h3 = bxor(h2, t2 * m2)

        row_bin =
          for(s <- sizes_2, into: <<>>, do: <<rem(h2, s)::little-signed-32>>) <>
            for(s <- sizes_3, into: <<>>, do: <<rem(h3, s)::little-signed-32>>)

        {[row_bin | acc], {p1, t0}}
      end)

    {chunks_rev |> Enum.reverse() |> IO.iodata_to_binary(), next_hist}
  end

  defp ple_entry_offloaded?(ple_entry) when is_map(ple_entry) do
    Map.get(ple_entry, :offloaded?, false) == true
  end

  defp ple_hist_key(%Nx.Tensor{data: %Backend{ref: ref}}), do: ref
  defp ple_hist_key(%Nx.Tensor{data: %Nx.BinaryBackend{state: bin}}), do: bin
  defp ple_hist_key(other), do: other

  @doc false
  def gather_ple_emb_cpu(cfg, ple_entry, ids_host, ids_gpu, ph, ple_hist_cpu, layer_idx) do
    token_ids =
      if is_list(ids_host) do
        ids_host
      else
        read_tensor_flat_list_unpinned!(ids_gpu)
      end

    ph_key = ple_hist_key(ph)

    hist_pair =
      case Map.get(ple_hist_cpu, layer_idx) do
        {^ph_key, pair} ->
          pair

        _ ->
          [p2, p1] = read_tensor_flat_list_unpinned!(ph)
          {p2, p1}
      end

    {rows_bin, next_hist} =
      ple_ngram_rows_cpu(token_ids, hist_pair, ple_opts_for(cfg, ple_entry))

    emb_bin = gather_ple_rows_tiered!(ple_entry, rows_bin, cfg)

    emb =
      emb_bin
      |> Nx.from_binary({:bf, 16}, backend: Nx.BinaryBackend)
      |> Nx.reshape({1, length(token_ids), cfg.ple_embed_dim})

    {emb, Map.put(ple_hist_cpu, layer_idx, {ph_key, next_hist})}
  end

  defp gather_ple_rows_tiered!(%{ple_format: :ple_store} = ple_entry, rows_bin, cfg) do
    shards = ple_entry.ple_shards
    num_shards = tuple_size(shards)
    head_offsets = ple_entry.head_offsets
    ngram_heads = cfg.ngram_heads
    row_bytes = cfg.ple_head_dim * 2

    {shard_lists, shard_counts, slot_map_rev} =
      partition_ple_store_rows(
        rows_bin,
        0,
        ngram_heads,
        head_offsets,
        shards,
        num_shards,
        Map.new(0..(num_shards - 1), &{&1, []}),
        Map.new(0..(num_shards - 1), &{&1, 0}),
        []
      )

    shard_bins =
      Enum.reduce(0..(num_shards - 1), %{}, fn s_idx, acc ->
        case Map.fetch!(shard_counts, s_idx) do
          0 ->
            acc

          _count ->
            idx_bin =
              shard_lists
              |> Map.fetch!(s_idx)
              |> Enum.reverse()
              |> IO.iodata_to_binary()

            sh = elem(shards, s_idx)

            out_bin =
              TieredTable.gather_rows!(sh.tiered_table, idx_bin,
                index_type: :s32,
                zero_oob: true
              )

            Map.put(acc, s_idx, out_bin)
        end
      end)

    zero_row = :binary.copy(<<0>>, row_bytes)

    slot_map_rev
    |> Enum.reverse()
    |> Enum.map(fn
      :oob ->
        zero_row

      {s_idx, pos} ->
        :binary.part(Map.fetch!(shard_bins, s_idx), pos * row_bytes, row_bytes)
    end)
    |> IO.iodata_to_binary()
  end

  defp gather_ple_rows_tiered!(ple_entry, rows_bin, _cfg) do
    TieredTable.gather_rows!(ple_entry.tiered_table, rows_bin,
      index_type: :s32,
      zero_oob: true
    )
  end

  defp partition_ple_store_rows(
         <<>>,
         _slot_idx,
         _ngram_heads,
         _head_offsets,
         _shards,
         _num_shards,
         lists,
         counts,
         slot_map_rev
       ) do
    {lists, counts, slot_map_rev}
  end

  defp partition_ple_store_rows(
         <<local_row::little-signed-32, rest::binary>>,
         slot_idx,
         ngram_heads,
         head_offsets,
         shards,
         num_shards,
         lists,
         counts,
         slot_map_rev
       ) do
    head_i = rem(slot_idx, ngram_heads)

    {lists, counts, slot_entry} =
      if local_row < 0 do
        {lists, counts, :oob}
      else
        global_row = elem(head_offsets, head_i) + local_row

        case find_ple_shard(shards, 0, num_shards, global_row) do
          {s_idx, shard_local} ->
            pos = Map.fetch!(counts, s_idx)

            {Map.update!(lists, s_idx, &[<<shard_local::little-signed-32>> | &1]),
             Map.put(counts, s_idx, pos + 1), {s_idx, pos}}

          :oob ->
            {lists, counts, :oob}
        end
      end

    partition_ple_store_rows(
      rest,
      slot_idx + 1,
      ngram_heads,
      head_offsets,
      shards,
      num_shards,
      lists,
      counts,
      [slot_entry | slot_map_rev]
    )
  end

  defp find_ple_shard(_shards, idx, num_shards, _global_row) when idx >= num_shards, do: :oob

  defp find_ple_shard(shards, idx, num_shards, global_row) do
    sh = elem(shards, idx)

    if global_row >= sh.row_start and global_row < sh.row_end do
      {idx, global_row - sh.row_start}
    else
      find_ple_shard(shards, idx + 1, num_shards, global_row)
    end
  end

  defnp ple_sublayer_from_emb(
          h,
          emb,
          ple_conv_state,
          {kv_proj_qw, norm_key, norm_query, norm_conv, conv1d_w},
          opts
        ) do
    hc = opts[:hc_count]
    d = opts[:hidden_size]
    hc_dim = hc * d
    eps = opts[:rms_norm_eps]
    {b, t, _} = Nx.shape(emb)

    {key_raw, value} = project_ple_kv(emb, kv_proj_qw, hc_dim, d)

    key =
      NN.grouped_rms_norm(key_raw, norm_key, d, eps: eps, cast_before_gamma: true)
      |> Nx.reshape({b, t, hc, d})

    query =
      NN.grouped_rms_norm(h, norm_query, d, eps: eps, cast_before_gamma: true)
      |> Nx.reshape({b, t, hc, d})

    # Exact PLE gate: sum(key * query) / sqrt(d), sqrt(max(|g|, 1e-6)) * sign(g)
    sqrt_d = sqrt_const_tensor(d, :bf16)
    dot = Nx.sum(Nx.multiply(key, query), axes: [-1], keep_axes: true)
    raw_gate = Nx.divide(dot, sqrt_d)
    abs_clamped = Nx.max(Nx.abs(raw_gate), Nx.tensor(1.0e-6, type: :bf16))
    signed_gate = Nx.multiply(Nx.sqrt(abs_clamped), Nx.sign(raw_gate))

    gated =
      Nx.multiply(Nx.sigmoid(signed_gate), Nx.reshape(value, {b, t, 1, d}))
      |> Nx.reshape({b, t, hc_dim})

    conv_in = NN.grouped_rms_norm(gated, norm_conv, d, eps: eps, cast_before_gamma: true)

    {conv_out, ple_conv_new} =
      NN.causal_depthwise_conv1d(conv_in, conv1d_w, ple_conv_state,
        dilation: opts[:ngram_size],
        activation: :silu,
        round_conv: true
      )

    # h + (gated + conv_out)
    ple_delta = Nx.add(gated, conv_out)
    h_out = Nx.add(h, ple_delta)
    {h_out, ple_conv_new}
  end

  defnp ple_sublayer(
          h,
          ids,
          ple_conv_state,
          ple_hist,
          {arenas_tuple, kv_proj_qw, norm_key, norm_query, norm_conv, conv1d_w},
          opts
        ) do
    ple_head_dim = opts[:ple_head_dim]
    ple_embed_dim = opts[:ple_embed_dim]
    group_size = opts[:group_size]
    quant_mode = opts[:quant_mode]
    table_rows = opts[:ple_table_rows]
    {b, t} = Nx.shape(ids)

    {rows, hist_new} = ple_ngram_rows(ids, ple_hist, opts)

    emb =
      ple_gather_arenas(
        arenas_tuple,
        table_rows,
        rows,
        dim: ple_head_dim,
        group_size: group_size,
        mode: quant_mode
      )
      |> Nx.reshape({b, t, ple_embed_dim})

    {h_out, ple_conv_new} =
      ple_sublayer_from_emb(
        h,
        emb,
        ple_conv_state,
        {kv_proj_qw, norm_key, norm_query, norm_conv, conv1d_w},
        opts
      )

    {h_out, ple_conv_new, hist_new}
  end

  defnp ple_sublayer_verify_from_emb(
          h,
          emb,
          ple_conv_state,
          parents,
          {kv_proj_qw, norm_key, norm_query, norm_conv, conv1d_w},
          opts
        ) do
    hc = opts[:hc_count]
    d = opts[:hidden_size]
    hc_dim = hc * d
    eps = opts[:rms_norm_eps]
    {b, m, _} = Nx.shape(emb)

    {key_raw, value} = project_ple_kv(emb, kv_proj_qw, hc_dim, d)

    key =
      NN.grouped_rms_norm(key_raw, norm_key, d, eps: eps, cast_before_gamma: true)
      |> Nx.reshape({b, m, hc, d})

    query =
      NN.grouped_rms_norm(h, norm_query, d, eps: eps, cast_before_gamma: true)
      |> Nx.reshape({b, m, hc, d})

    sqrt_d = sqrt_const_tensor(d, :bf16)
    dot = Nx.sum(Nx.multiply(key, query), axes: [-1], keep_axes: true)
    raw_gate = Nx.divide(dot, sqrt_d)
    abs_clamped = Nx.max(Nx.abs(raw_gate), Nx.tensor(1.0e-6, type: :bf16))
    signed_gate = Nx.multiply(Nx.sqrt(abs_clamped), Nx.sign(raw_gate))

    gated =
      Nx.multiply(Nx.sigmoid(signed_gate), Nx.reshape(value, {b, m, 1, d}))
      |> Nx.reshape({b, m, hc_dim})

    conv_in = NN.grouped_rms_norm(gated, norm_conv, d, eps: eps, cast_before_gamma: true)

    conv_out =
      NN.causal_depthwise_conv1d(conv_in, conv1d_w, ple_conv_state,
        dilation: opts[:ngram_size],
        activation: :silu,
        round_conv: true,
        tree_parents: parents
      )

    ple_delta = Nx.add(gated, conv_out)
    h_out = Nx.add(h, ple_delta)
    {h_out, conv_in}
  end

  defnp ple_sublayer_verify(
          h,
          ids,
          ple_conv_state,
          ple_hist,
          parents,
          {arenas_tuple, kv_proj_qw, norm_key, norm_query, norm_conv, conv1d_w},
          opts
        ) do
    ple_head_dim = opts[:ple_head_dim]
    ple_embed_dim = opts[:ple_embed_dim]
    group_size = opts[:group_size]
    quant_mode = opts[:quant_mode]
    table_rows = opts[:ple_table_rows]
    {b, m} = Nx.shape(ids)

    rows = ple_ngram_rows_tree(ids, ple_hist, parents, opts)

    emb =
      ple_gather_arenas(
        arenas_tuple,
        table_rows,
        rows,
        dim: ple_head_dim,
        group_size: group_size,
        mode: quant_mode
      )
      |> Nx.reshape({b, m, ple_embed_dim})

    ple_sublayer_verify_from_emb(
      h,
      emb,
      ple_conv_state,
      parents,
      {kv_proj_qw, norm_key, norm_query, norm_conv, conv1d_w},
      opts
    )
  end

  defnp deltanet_verify_sublayer(
          x,
          conv_state,
          rec_state,
          parents,
          {in_proj_qw, conv1d_w, a_log, dt_bias, norm_w, out_proj_qw},
          opts
        ) do
    n_k = opts[:linear_num_key_heads]
    n_v = opts[:linear_num_value_heads]
    dk = opts[:linear_key_head_dim]
    dv = opts[:linear_value_head_dim]
    key_dim = n_k * dk
    val_dim = n_v * dv
    conv_dim = 2 * key_dim + val_dim
    eps = opts[:rms_norm_eps]
    gate_act = opts[:output_gate_type]
    {b, m, _} = Nx.shape(x)

    {mixed_qkv, z, a, b_in} = split_gdn_projs(x, in_proj_qw, conv_dim, val_dim, n_v, dv, b, m)

    conv_out =
      NN.causal_depthwise_conv1d(mixed_qkv, conv1d_w, conv_state,
        dilation: 1,
        activation: :silu,
        round_conv: true,
        tree_parents: parents
      )

    q = Nx.slice_along_axis(conv_out, 0, key_dim, axis: -1) |> Nx.reshape({b, m, n_k, dk})
    k = Nx.slice_along_axis(conv_out, key_dim, key_dim, axis: -1) |> Nx.reshape({b, m, n_k, dk})

    v =
      Nx.slice_along_axis(conv_out, 2 * key_dim, val_dim, axis: -1) |> Nx.reshape({b, m, n_v, dv})

    {gdn_out, delta_tape, k_tape, g_tape} =
      Recurrence.gated_delta_from_ab_verify_tree(
        q,
        k,
        v,
        a,
        b_in,
        a_log,
        dt_bias,
        rec_state,
        parents,
        normalize_qk: true,
        eps: eps
      )

    normed =
      NN.gated_rms_norm(gdn_out, norm_w, z,
        eps: eps,
        cast_before_gamma: true,
        gate_activation: gate_act,
        round_before_gate: true
      )

    out = Quantization.matmul(Nx.reshape(normed, {b, m, val_dim}), out_proj_qw)
    {out, mixed_qkv, delta_tape, k_tape, g_tape}
  end

  defnp qsa_verify_sublayer(
          x,
          k_cache,
          v_cache,
          pos_and_depths,
          tree_mask,
          {qkv_idx_qw, q_norm, k_norm, _idx_q_norm, _idx_k_norm, o_proj_qw},
          opts
        ) do
    h_q = opts[:num_attention_heads]
    h_kv = opts[:num_key_value_heads]
    d = opts[:head_dim]
    rot_dim = opts[:rotary_dim]
    rope_theta = opts[:rope_theta]
    eps = opts[:rms_norm_eps]
    idx_heads = opts[:indexer_n_heads]
    idx_dim = opts[:indexer_head_dim]
    {b, m, _} = Nx.shape(x)

    {proj_qkv, k_off, v_off, proj_idx, _idx_q_off, idx_k_off} =
      split_qsa_projs(x, qkv_idx_qw, h_q, h_kv, d, idx_heads, idx_dim)

    {q, gate, k_cache_new, v_cache_new} =
      Attention.qkv_post_ex(proj_qkv, proj_qkv, proj_qkv, k_cache, v_cache,
        num_heads: h_q,
        rotary_dim: rot_dim,
        rope_theta: rope_theta,
        traditional: false,
        pos: pos_and_depths,
        q_gamma: q_norm,
        k_gamma: k_norm,
        eps: eps,
        cast_before_gamma: true,
        interleaved_gate: true,
        q_head_stride: 2 * d,
        q_off: 0,
        k_off: k_off,
        v_off: v_off,
        q_layout: :bshd,
        kv_layout: :bhsd
      )

    raw_k_nodes = Nx.slice_along_axis(proj_idx, idx_k_off, idx_dim, axis: -1)
    pos_scalar = pos_and_depths |> Nx.slice([0], [1]) |> Nx.reshape({})

    attn_out =
      Attention.flash_gqa(q, k_cache_new, v_cache_new, pos_scalar, nil,
        q_layout: :bshd,
        kv_layout: :bhsd,
        tree_mask: tree_mask,
        gate: gate,
        gate_activation: :sigmoid_native
      )

    out = Quantization.matmul(Nx.reshape(attn_out, {b, m, h_q * d}), o_proj_qw)
    {out, k_cache_new, v_cache_new, raw_k_nodes}
  end

  deftransformp qsa_key_compress_append(raw_k, raw_cache, block_cache, pos, opts) do
    Attention.key_compress_append(raw_k, raw_cache, block_cache, pos, opts)
  end

  deftransformp qsa_block_sparse_select(q_idx_raw, q_gamma, block_cache, pos, opts) do
    Attention.block_sparse_select(q_idx_raw, q_gamma, block_cache, pos, opts)
  end

  deftransformp ple_gather_arenas(arenas_tuple, table_rows, rows, opts) do
    Quantization.gather_paired_tables(
      Tuple.to_list(arenas_tuple),
      table_rows,
      rows,
      dim: Keyword.fetch!(opts, :dim),
      type: :bf16,
      group_size: Keyword.fetch!(opts, :group_size),
      mode: Keyword.fetch!(opts, :mode)
    )
  end

  defnp deltanet_layer_body(h, conv_st, rec_st, {attn_hc, gdn_w, mlp_hc, moe_w}, opts) do
    {x_attn, inj_attn} = gated_residual_combine(h, attn_hc, opts)
    {attn_out, conv_new, rec_new} = deltanet_sublayer(x_attn, conv_st, rec_st, gdn_w, opts)
    h1 = hc_inject(h, attn_out, inj_attn, opts)

    {x_mlp, inj_mlp} = gated_residual_combine(h1, mlp_hc, opts)
    mlp_out = sparse_moe_block(x_mlp, moe_w, opts)
    h2 = hc_inject(h1, mlp_out, inj_mlp, opts)

    {h2, conv_new, rec_new}
  end

  defnp deltanet_layer_last_body(h, conv_st, rec_st, {attn_hc, gdn_w, mlp_hc, moe_w}, opts) do
    {x_attn, inj_attn} = gated_residual_combine(h, attn_hc, opts)
    {attn_out, conv_new, rec_new} = deltanet_sublayer(x_attn, conv_st, rec_st, gdn_w, opts)
    h_last = NN.slice_last_token(h, axis: 1)
    inj_attn_last = NN.slice_last_token(inj_attn, axis: 1)
    h1 = hc_inject(h_last, attn_out, inj_attn_last, opts)

    {x_mlp, inj_mlp} = gated_residual_combine(h1, mlp_hc, opts)
    mlp_out = sparse_moe_block(x_mlp, moe_w, opts)
    h2 = hc_inject(h1, mlp_out, inj_mlp, opts)

    {h2, conv_new, rec_new}
  end

  defnp qsa_layer_body(
          h,
          k_c,
          v_c,
          raw_k_c,
          blk_k_c,
          pos,
          {attn_hc, qsa_w, mlp_hc, moe_w},
          opts
        ) do
    {x_attn, inj_attn} = gated_residual_combine(h, attn_hc, opts)

    {attn_out, k_new, v_new, raw_new, blk_new} =
      qsa_sublayer(x_attn, k_c, v_c, raw_k_c, blk_k_c, pos, qsa_w, opts)

    h1 = hc_inject(h, attn_out, inj_attn, opts)

    {x_mlp, inj_mlp} = gated_residual_combine(h1, mlp_hc, opts)
    mlp_out = sparse_moe_block(x_mlp, moe_w, opts)
    h2 = hc_inject(h1, mlp_out, inj_mlp, opts)

    {h2, k_new, v_new, raw_new, blk_new}
  end

  defnp qsa_layer_last_body(
          h,
          k_c,
          v_c,
          raw_k_c,
          blk_k_c,
          pos,
          {attn_hc, qsa_w, mlp_hc, moe_w},
          opts
        ) do
    {x_attn, inj_attn} = gated_residual_combine(h, attn_hc, opts)

    {attn_out, k_new, v_new, raw_new, blk_new} =
      qsa_sublayer(x_attn, k_c, v_c, raw_k_c, blk_k_c, pos, qsa_w, opts)

    h_last = NN.slice_last_token(h, axis: 1)
    inj_attn_last = NN.slice_last_token(inj_attn, axis: 1)
    h1 = hc_inject(h_last, attn_out, inj_attn_last, opts)

    {x_mlp, inj_mlp} = gated_residual_combine(h1, mlp_hc, opts)
    mlp_out = sparse_moe_block(x_mlp, moe_w, opts)
    h2 = hc_inject(h1, mlp_out, inj_mlp, opts)

    {h2, k_new, v_new, raw_new, blk_new}
  end

  ## Public Compiled Entrypoints (`Embed`, `PLE`, `L=1`, `L=4`, `FinalMixer + LMHead`)

  defn embed_tile(ids, embed_qw, opts \\ []) do
    hc = opts[:hc_count]
    d = opts[:hidden_size]
    {b, t} = Nx.shape(ids)
    emb = Quantization.gather_rows(embed_qw, ids)
    emb |> Nx.reshape({b, t, 1, d}) |> Nx.broadcast({b, t, hc, d}) |> Nx.reshape({b, t, hc * d})
  end

  defn ple_block(h, ids, ple_conv_state, ple_hist, ple_weights, opts \\ []) do
    ple_sublayer(h, ids, ple_conv_state, ple_hist, ple_weights, opts)
  end

  defn ple_block_from_emb(h, emb, ple_conv_state, ple_weights, opts \\ []) do
    ple_sublayer_from_emb(h, emb, ple_conv_state, ple_weights, opts)
  end

  defn deltanet_layer(h, conv_state, rec_state, layer_weights, opts \\ []) do
    deltanet_layer_body(h, conv_state, rec_state, layer_weights, opts)
  end

  defn deltanet_layer_last(h, conv_state, rec_state, layer_weights, opts \\ []) do
    deltanet_layer_last_body(h, conv_state, rec_state, layer_weights, opts)
  end

  defn qsa_layer(h, k_cache, v_cache, raw_k_cache, blk_k_cache, pos, layer_weights, opts \\ []) do
    qsa_layer_body(h, k_cache, v_cache, raw_k_cache, blk_k_cache, pos, layer_weights, opts)
  end

  defn qsa_layer_last(
         h,
         k_cache,
         v_cache,
         raw_k_cache,
         blk_k_cache,
         pos,
         layer_weights,
         opts \\ []
       ) do
    qsa_layer_last_body(h, k_cache, v_cache, raw_k_cache, blk_k_cache, pos, layer_weights, opts)
  end

  defn first4_block(
         h,
         ids,
         {c0, r0, ple_conv, ple_hist, c1, r1, c2, r2, k3, v3, rk3, bk3},
         pos,
         {w0, ple_w, w1, w2, w3},
         opts \\ []
       ) do
    {h0, c0n, r0n} = deltanet_layer_body(h, c0, r0, w0, opts)
    {hp, ple_conv_n, ple_hist_n} = ple_sublayer(h0, ids, ple_conv, ple_hist, ple_w, opts)
    {h1, c1n, r1n} = deltanet_layer_body(hp, c1, r1, w1, opts)
    {h2, c2n, r2n} = deltanet_layer_body(h1, c2, r2, w2, opts)
    {h3, k3n, v3n, rk3n, bk3n} = qsa_layer_body(h2, k3, v3, rk3, bk3, pos, w3, opts)
    {h3, {c0n, r0n, ple_conv_n, ple_hist_n, c1n, r1n, c2n, r2n, k3n, v3n, rk3n, bk3n}}
  end

  defn first4_block_from_emb(
         h,
         emb,
         {c0, r0, ple_conv, c1, r1, c2, r2, k3, v3, rk3, bk3},
         pos,
         {w0, ple_w, w1, w2, w3},
         opts \\ []
       ) do
    {h0, c0n, r0n} = deltanet_layer_body(h, c0, r0, w0, opts)
    {hp, ple_conv_n} = ple_sublayer_from_emb(h0, emb, ple_conv, ple_w, opts)
    {h1, c1n, r1n} = deltanet_layer_body(hp, c1, r1, w1, opts)
    {h2, c2n, r2n} = deltanet_layer_body(h1, c2, r2, w2, opts)
    {h3, k3n, v3n, rk3n, bk3n} = qsa_layer_body(h2, k3, v3, rk3, bk3, pos, w3, opts)
    {h3, {c0n, r0n, ple_conv_n, c1n, r1n, c2n, r2n, k3n, v3n, rk3n, bk3n}}
  end

  defn regular4_block(
         h,
         {c0, r0, c1, r1, c2, r2, k3, v3, rk3, bk3},
         pos,
         {w0, w1, w2, w3},
         opts \\ []
       ) do
    {h0, c0n, r0n} = deltanet_layer_body(h, c0, r0, w0, opts)
    {h1, c1n, r1n} = deltanet_layer_body(h0, c1, r1, w1, opts)
    {h2, c2n, r2n} = deltanet_layer_body(h1, c2, r2, w2, opts)
    {h3, k3n, v3n, rk3n, bk3n} = qsa_layer_body(h2, k3, v3, rk3, bk3, pos, w3, opts)
    {h3, {c0n, r0n, c1n, r1n, c2n, r2n, k3n, v3n, rk3n, bk3n}}
  end

  defn final_mixer_argmax(h, final_hc, lm_head, opts \\ []) do
    last_h = NN.slice_last_token(h, axis: 1)
    mixed = gated_residual_mix(last_h, final_hc, opts)

    logits =
      Quantization.matmul(Nx.reshape(mixed, {1, opts[:hidden_size]}), lm_head)
      |> Nx.reshape({:auto})

    Nx.argmax(logits, axis: -1, type: :s64)
  end

  defn final_mixer_decode_argmax(h, final_hc, lm_head, opts \\ []) do
    mixed = gated_residual_mix(h, final_hc, opts)

    logits =
      Quantization.matmul(Nx.reshape(mixed, {1, opts[:hidden_size]}), lm_head)
      |> Nx.reshape({:auto})

    Nx.argmax(logits, axis: -1, type: :s64)
  end

  defn final_mixer_logits(h, final_hc, lm_head, opts \\ []) do
    last_h = NN.slice_last_token(h, axis: 1)
    mixed = gated_residual_mix(last_h, final_hc, opts)

    logits =
      Quantization.matmul(Nx.reshape(mixed, {1, opts[:hidden_size]}), lm_head)
      |> Nx.reshape({:auto})

    {mixed, logits}
  end

  @doc false
  defn embed_tile_donated(ids, h_buf, embed_qw, opts \\ []) do
    Nx.put_slice(h_buf, [0, 0, 0], embed_tile(ids, embed_qw, opts))
  end

  @doc false
  defn ple_verify_block(
         h,
         ids,
         ple_conv_state,
         ple_hist,
         parents,
         conv_in_buf,
         ple_weights,
         opts \\ []
       ) do
    {h_out, conv_in} =
      ple_sublayer_verify(h, ids, ple_conv_state, ple_hist, parents, ple_weights, opts)

    {h_out, Nx.put_slice(conv_in_buf, [0, 0, 0], conv_in)}
  end

  @doc false
  defn ple_verify_block_from_emb(
         h,
         emb,
         ple_conv_state,
         parents,
         conv_in_buf,
         ple_weights,
         opts \\ []
       ) do
    {h_out, conv_in} =
      ple_sublayer_verify_from_emb(h, emb, ple_conv_state, parents, ple_weights, opts)

    {h_out, Nx.put_slice(conv_in_buf, [0, 0, 0], conv_in)}
  end

  @doc false
  defn ple_commit_block(conv_in, ple_conv_state, ids, ple_hist, path_with_len) do
    pc_new = NN.commit_conv1d_path(conv_in, ple_conv_state, path_with_len)
    ph_new = ple_hist_commit(ids, ple_hist, path_with_len)
    {pc_new, ph_new}
  end

  @doc false
  defn ple_commit_conv_only(conv_in, ple_conv_state, path_with_len) do
    NN.commit_conv1d_path(conv_in, ple_conv_state, path_with_len)
  end

  @doc false
  defn deltanet_verify_layer(
         h,
         conv_state,
         rec_state,
         parents,
         conv_in_buf,
         dt_buf,
         kt_buf,
         gt_buf,
         {attn_hc, gdn_w, mlp_hc, moe_w},
         opts \\ []
       ) do
    {x_attn, inj_attn} = gated_residual_combine(h, attn_hc, opts)

    {attn_out, conv_in, delta_tape, k_tape, g_tape} =
      deltanet_verify_sublayer(x_attn, conv_state, rec_state, parents, gdn_w, opts)

    h1 = hc_inject(h, attn_out, inj_attn, opts)
    {x_mlp, inj_mlp} = gated_residual_combine(h1, mlp_hc, opts)
    mlp_out = sparse_moe_block(x_mlp, moe_w, opts)
    h2 = hc_inject(h1, mlp_out, inj_mlp, opts)

    {h2, Nx.put_slice(conv_in_buf, [0, 0, 0], conv_in),
     Nx.put_slice(dt_buf, [0, 0, 0, 0], delta_tape), Nx.put_slice(kt_buf, [0, 0, 0, 0], k_tape),
     Nx.put_slice(gt_buf, [0, 0, 0], g_tape)}
  end

  @doc false
  defn deltanet_commit_layer(
         conv_in,
         conv_state,
         k_tape,
         delta_tape,
         g_tape,
         path_with_len,
         rec_state
       ) do
    cs_new = NN.commit_conv1d_path(conv_in, conv_state, path_with_len)

    rs_new =
      Recurrence.gated_delta_commit_path(k_tape, delta_tape, g_tape, path_with_len, rec_state)

    {cs_new, rs_new}
  end

  @doc false
  defn qsa_verify_layer(
         h,
         k_cache,
         v_cache,
         pos_and_depths,
         tree_mask,
         raw_k_buf,
         {attn_hc, qsa_w, mlp_hc, moe_w},
         opts \\ []
       ) do
    {x_attn, inj_attn} = gated_residual_combine(h, attn_hc, opts)

    {attn_out, k_new, v_new, raw_k_nodes} =
      qsa_verify_sublayer(x_attn, k_cache, v_cache, pos_and_depths, tree_mask, qsa_w, opts)

    h1 = hc_inject(h, attn_out, inj_attn, opts)
    {x_mlp, inj_mlp} = gated_residual_combine(h1, mlp_hc, opts)
    mlp_out = sparse_moe_block(x_mlp, moe_w, opts)
    h2 = hc_inject(h1, mlp_out, inj_mlp, opts)
    {h2, k_new, v_new, Nx.put_slice(raw_k_buf, [0, 0, 0], raw_k_nodes)}
  end

  @doc false
  defn qsa_commit_layer(
         k_cache,
         v_cache,
         raw_k_cache,
         blk_k_cache,
         raw_k_nodes,
         pos_and_depths,
         path_with_len,
         idx_k_norm,
         opts \\ []
       ) do
    rot_dim = opts[:rotary_dim]
    rope_theta = opts[:rope_theta]
    eps = opts[:rms_norm_eps]
    comp_r = opts[:indexer_compress_ratio]
    idx_dim = opts[:indexer_head_dim]

    {m_plus_1} = Nx.shape(path_with_len)
    m = m_plus_1 - 1
    pos_scalar = pos_and_depths |> Nx.slice([0], [1]) |> Nx.reshape({})
    accept_len = path_with_len |> Nx.slice([0], [1]) |> Nx.reshape({})
    path_only = Nx.slice(path_with_len, [1], [m])

    {kc_new, vc_new} =
      Attention.compact_kv_path(k_cache, v_cache, pos_scalar, path_only, accept_len,
        kv_layout: :bhsd
      )

    path_clamped = path_only |> Nx.max(0) |> Nx.min(m - 1)

    accepted_raw_k =
      raw_k_nodes
      |> Nx.reshape({m, idx_dim})
      |> Nx.take(path_clamped, axis: 0)
      |> Nx.reshape({1, m, idx_dim})

    {rk_new, bk_new} =
      qsa_key_compress_append(accepted_raw_k, raw_k_cache, blk_k_cache, pos_scalar,
        raw_off: 0,
        compress_ratio: comp_r,
        rotary_dim: rot_dim,
        rope_theta: rope_theta,
        traditional: false,
        k_gamma: idx_k_norm,
        eps: eps,
        cast_before_gamma: true
      )

    {kc_new, vc_new, rk_new, bk_new}
  end

  @doc false
  defn final_mixer_verify_argmax(h, out_buf, final_hc, lm_head, opts \\ []) do
    {_b, m, _hc_dim} = Nx.shape(h)
    mixed = gated_residual_mix(h, final_hc, opts)
    logits = Quantization.matmul(Nx.reshape(mixed, {m, opts[:hidden_size]}), lm_head)
    Nx.put_slice(out_buf, [0], Nx.argmax(logits, axis: -1, type: :s64))
  end

  @doc false
  defn profile_hc_call(h, hc_w, opts \\ []) do
    gated_residual_combine(h, hc_w, opts)
  end

  @doc false
  defn profile_hc_inject(h, x, inj, opts \\ []) do
    hc_inject(h, x, inj, opts)
  end

  @doc false
  defn profile_gdn_call(x, conv_state, rec_state, gdn_w, opts \\ []) do
    deltanet_sublayer(x, conv_state, rec_state, gdn_w, opts)
  end

  @doc false
  defn profile_qsa_call(x, k_cache, v_cache, raw_k_cache, blk_k_cache, pos, qsa_w, opts \\ []) do
    qsa_sublayer(x, k_cache, v_cache, raw_k_cache, blk_k_cache, pos, qsa_w, opts)
  end

  @doc false
  defn profile_moe_call(x, moe_w, opts \\ []) do
    sparse_moe_block(x, moe_w, opts)
  end

  ## State Initialization (Zero-Alloc Donatable GPU Caches)

  @doc """
  Allocates all persistent mutable states for a 40-layer Qwen4 session on GPU:
  - `30` GDN layers: `{conv_state {1, 3, 8192} bf16, rec_state {1, 32, 128, 128} f32}`
  - `10` QSA layers: `{k_cache {1, 2, max_seq, 256} bf16, v_cache {1, 2, max_seq, 256} bf16,
                      raw_k {1, max_seq, 128} bf16, blk_k {1, max_seq, 128} bf16}`
  - Layer-1 PLE: `{ple_conv_state {1, 9, 8192} bf16, ple_hist {1, 2} s64 (filled with eos)}`
  """
  def init_caches(cfg, max_seq, opts \\ []) do
    backend = Keyword.get(opts, :backend, {DarkFlameMaster.Backend, device: :gpu})

    conv_dim =
      cfg.linear_num_key_heads * cfg.linear_key_head_dim * 2 +
        cfg.linear_num_value_heads * cfg.linear_value_head_dim

    conv_rows = cfg.linear_conv_kernel_dim - 1

    gdn_conv_shape = {1, conv_rows, conv_dim}

    gdn_rec_shape =
      {1, cfg.linear_num_value_heads, cfg.linear_value_head_dim, cfg.linear_key_head_dim}

    qsa_kv_shape = {1, cfg.num_key_value_heads, max_seq, cfg.head_dim}
    idx_k_shape = {1, max_seq, cfg.indexer_head_dim}

    gdn_conv_bin = :binary.copy(<<0, 0>>, Tuple.product(gdn_conv_shape))
    gdn_rec_bin = :binary.copy(<<0, 0, 0, 0>>, Tuple.product(gdn_rec_shape))
    qsa_kv_bin = :binary.copy(<<0, 0>>, Tuple.product(qsa_kv_shape))
    idx_k_bin = :binary.copy(<<0, 0>>, Tuple.product(idx_k_shape))

    layer_states =
      Enum.map(cfg.layer_types, fn
        :linear_attention ->
          c =
            gdn_conv_bin
            |> Nx.from_binary(:bf16)
            |> Nx.reshape(gdn_conv_shape)
            |> Nx.backend_transfer(backend)

          r =
            gdn_rec_bin
            |> Nx.from_binary(:f32)
            |> Nx.reshape(gdn_rec_shape)
            |> Nx.backend_transfer(backend)

          {:linear, c, r}

        :full_attention ->
          k =
            qsa_kv_bin
            |> Nx.from_binary(:bf16)
            |> Nx.reshape(qsa_kv_shape)
            |> Nx.backend_transfer(backend)

          v =
            qsa_kv_bin
            |> Nx.from_binary(:bf16)
            |> Nx.reshape(qsa_kv_shape)
            |> Nx.backend_transfer(backend)

          rk =
            idx_k_bin
            |> Nx.from_binary(:bf16)
            |> Nx.reshape(idx_k_shape)
            |> Nx.backend_transfer(backend)

          bk =
            idx_k_bin
            |> Nx.from_binary(:bf16)
            |> Nx.reshape(idx_k_shape)
            |> Nx.backend_transfer(backend)

          {:attn, k, v, rk, bk}
      end)

    ple_conv_shape = {1, cfg.ple_short_conv_state_len, cfg.hc_dim}
    ple_conv_bin = :binary.copy(<<0, 0>>, Tuple.product(ple_conv_shape))

    vocab_size = Map.get(cfg, :vocab_size)

    if map_size(cfg.ple_layers) > 0 and is_integer(vocab_size) and vocab_size > 0 do
      unless is_integer(cfg.eos_token_id) and cfg.eos_token_id >= 0 and
               cfg.eos_token_id < vocab_size do
        raise ArgumentError,
              "invalid eos_token_id #{inspect(cfg.eos_token_id)} for vocab_size=#{vocab_size}"
      end
    end

    ple_states =
      Map.new(cfg.ple_layers, fn {layer_idx, _ple_idx} ->
        pc =
          ple_conv_bin
          |> Nx.from_binary(:bf16)
          |> Nx.reshape(ple_conv_shape)
          |> Nx.backend_transfer(backend)

        ph =
          Nx.tensor([[cfg.eos_token_id, cfg.eos_token_id]], type: :s64)
          |> Nx.backend_transfer(backend)

        {layer_idx, {pc, ph}}
      end)

    ple_hist_cpu =
      Map.new(ple_states, fn {layer_idx, {_pc, ph}} ->
        {layer_idx, {ple_hist_key(ph), {cfg.eos_token_id, cfg.eos_token_id}}}
      end)

    %{
      layers: layer_states,
      ple: ple_states,
      ple_hist_cpu: ple_hist_cpu,
      pos: 0,
      max_seq: max_seq
    }
  end

  defp validate_prompt_ids!(prompt_ids, vocab_size) when is_list(prompt_ids) do
    if prompt_ids == [] do
      raise ArgumentError, "prompt_ids must be non-empty"
    end

    if not is_integer(vocab_size) or vocab_size < 1 do
      raise ArgumentError, "invalid vocab_size #{inspect(vocab_size)}"
    end

    Enum.each(prompt_ids, fn id ->
      unless is_integer(id) and id >= 0 and id < vocab_size do
        raise ArgumentError,
              "prompt token id #{inspect(id)} out of bounds for vocab_size=#{vocab_size}"
      end
    end)

    :ok
  end

  defp validate_prompt_ids!(other, _vocab_size) do
    raise ArgumentError, "prompt_ids must be a non-empty list of integers, got #{inspect(other)}"
  end

  defp engine_cache_val_opts(engine) do
    [
      device_id: Map.get(engine, :device_id, 0),
      require_gpu?: Map.get(engine, :gpu?, false)
    ]
  end

  defp validate_caches_structure!(caches, cfg, max_seq, ple_map, opts) do
    unless is_map(caches) and is_list(Map.get(caches, :layers)) and is_map(Map.get(caches, :ple)) do
      raise ArgumentError,
            "caches must be a map with :layers list and :ple map; allocate with Qwen4.init_caches/3"
    end

    expected_layers = cfg.num_hidden_layers
    actual_layers = length(caches.layers)

    if actual_layers != expected_layers do
      raise ArgumentError,
            "caches.layers length mismatch: expected #{expected_layers}, got #{actual_layers}"
    end

    if Map.has_key?(caches, :max_seq) and is_integer(max_seq) and caches.max_seq != max_seq do
      raise ArgumentError,
            "caches.max_seq mismatch: expected #{max_seq}, got #{inspect(caches.max_seq)}"
    end

    eff_max_seq = if is_integer(max_seq), do: max_seq, else: Map.get(caches, :max_seq)

    conv_dim =
      cfg.linear_num_key_heads * cfg.linear_key_head_dim * 2 +
        cfg.linear_num_value_heads * cfg.linear_value_head_dim

    gdn_conv_shape = {1, cfg.linear_conv_kernel_dim - 1, conv_dim}

    gdn_rec_shape =
      {1, cfg.linear_num_value_heads, cfg.linear_value_head_dim, cfg.linear_key_head_dim}

    init_seen = %{refs: %{}, addrs: %{}, gpu_refs: []}

    seen_state =
      Enum.zip([0..(expected_layers - 1)//1, cfg.layer_types, caches.layers])
      |> Enum.reduce(init_seen, fn
        {idx, :linear_attention, {:linear, cs, rs}}, acc ->
          acc =
            validate_cache_tensor!(
              cs,
              gdn_conv_shape,
              {:bf, 16},
              "caches layer #{idx} conv_state",
              acc,
              opts
            )

          validate_cache_tensor!(
            rs,
            gdn_rec_shape,
            {:f, 32},
            "caches layer #{idx} rec_state",
            acc,
            opts
          )

        {idx, :full_attention, {:attn, kc, vc, rk, bk}}, acc ->
          cap =
            cond do
              is_integer(eff_max_seq) ->
                eff_max_seq

              is_struct(kc, Nx.Tensor) and tuple_size(kc.shape) == 4 ->
                elem(kc.shape, 2)

              true ->
                raise ArgumentError,
                      "caches layer #{idx} k_cache must be a rank-4 BF16 Nx.Tensor, got #{inspect(kc)}"
            end

          qsa_kv_shape = {1, cfg.num_key_value_heads, cap, cfg.head_dim}
          idx_k_shape = {1, cap, cfg.indexer_head_dim}

          acc =
            validate_cache_tensor!(
              kc,
              qsa_kv_shape,
              {:bf, 16},
              "caches layer #{idx} k_cache",
              acc,
              opts
            )

          acc =
            validate_cache_tensor!(
              vc,
              qsa_kv_shape,
              {:bf, 16},
              "caches layer #{idx} v_cache",
              acc,
              opts
            )

          acc =
            validate_cache_tensor!(
              rk,
              idx_k_shape,
              {:bf, 16},
              "caches layer #{idx} raw_k_cache",
              acc,
              opts
            )

          validate_cache_tensor!(
            bk,
            idx_k_shape,
            {:bf, 16},
            "caches layer #{idx} blk_k_cache",
            acc,
            opts
          )

        {idx, expected_type, other}, _acc ->
          raise ArgumentError,
                "caches layer #{idx} state mismatch for #{inspect(expected_type)}, got #{inspect(other)}"
      end)

    extra_ple_keys = Map.keys(caches.ple) -- Map.keys(ple_map)

    if extra_ple_keys != [] do
      raise ArgumentError,
            "caches.ple contains unexpected layer keys #{inspect(Enum.sort(extra_ple_keys))}; " <>
              "expected #{inspect(Enum.sort(Map.keys(ple_map)))}"
    end

    ple_conv_shape = {1, cfg.ple_short_conv_state_len, cfg.hc_dim}
    ple_hist_shape = {1, 2}
    check_ple_hist? = Keyword.get(opts, :check_ple_hist?, true)
    vocab_size = Map.get(cfg, :vocab_size)

    final_seen =
      Enum.reduce(Map.keys(ple_map), seen_state, fn layer_idx, acc ->
        case Map.fetch(caches.ple, layer_idx) do
          {:ok, {pc, ph}} ->
            acc =
              validate_cache_tensor!(
                pc,
                ple_conv_shape,
                {:bf, 16},
                "caches.ple layer #{layer_idx} conv_state",
                acc,
                opts
              )

            acc =
              validate_cache_tensor!(
                ph,
                ple_hist_shape,
                {:s, 64},
                "caches.ple layer #{layer_idx} hist",
                acc,
                opts
              )

            if check_ple_hist? do
              validate_ple_hist_values!(ph, layer_idx, vocab_size)
            end

            acc

          _ ->
            raise ArgumentError,
                  "caches.ple is missing valid {conv, hist} state for PLE layer #{layer_idx}"
        end
      end)

    if Keyword.get(opts, :check_metal4_owned?, true) and final_seen.gpu_refs != [] do
      validate_gpu_refs_metal4_owned!(
        Enum.reverse(final_seen.gpu_refs),
        Keyword.get(opts, :device_id, 0)
      )
    end

    :ok
  end

  defp validate_ple_hist_values!(ph, layer_idx, vocab_size) do
    ids = read_tensor_flat_list_unpinned!(ph)

    Enum.each(ids, fn id ->
      valid? =
        if is_integer(vocab_size) and vocab_size > 0 do
          is_integer(id) and id >= 0 and id < vocab_size
        else
          is_integer(id) and id >= 0
        end

      unless valid? do
        raise ArgumentError,
              "caches.ple layer #{layer_idx} hist token id #{inspect(id)} out of bounds for vocab_size=#{inspect(vocab_size)}"
      end
    end)
  end

  # Reads a small GPU tensor without leaving a zero-copy NIF resource binary pinned on the
  # caller's process heap, which would hold refcount > 1 and prevent immediate buffer donation.
  defp read_tensor_flat_list_unpinned!(%Nx.Tensor{data: %Backend{device: :gpu}} = tensor) do
    parent = self()
    tag = make_ref()

    {pid, mon} =
      spawn_monitor(fn ->
        res =
          try do
            {:ok, Nx.to_flat_list(tensor)}
          catch
            kind, reason -> {:err, kind, reason, __STACKTRACE__}
          end

        send(parent, {tag, res})
      end)

    res =
      receive do
        {^tag, out} ->
          receive do
            {:DOWN, ^mon, :process, ^pid, _} -> out
          end

        {:DOWN, ^mon, :process, ^pid, reason} ->
          {:down, reason}
      end

    case res do
      {:ok, vals} -> vals
      {:err, kind, reason, stack} -> :erlang.raise(kind, reason, stack)
      {:down, reason} -> exit(reason)
    end
  end

  defp read_tensor_flat_list_unpinned!(tensor), do: Nx.to_flat_list(tensor)

  defp validate_cache_tensor!(
         %Nx.Tensor{shape: shape, type: type, names: names, vectorized_axes: [], data: data},
         expected_shape,
         expected_type,
         label,
         seen,
         opts
       ) do
    expected_names = List.duplicate(nil, tuple_size(expected_shape))

    if shape != expected_shape or type != expected_type or names != expected_names do
      raise ArgumentError,
            "#{label} spec mismatch: expected shape=#{inspect(expected_shape)} type=#{inspect(expected_type)} " <>
              "names=#{inspect(expected_names)}, got shape=#{inspect(shape)} type=#{inspect(type)} names=#{inspect(names)}"
    end

    expected_device_id = Keyword.get(opts, :device_id, 0)
    require_gpu? = Keyword.get(opts, :require_gpu?, false)
    expected_bytes = Tuple.product(expected_shape) * div(elem(expected_type, 1), 8)
    check_ptr? = Keyword.get(opts, :check_metal4_owned?, true)

    case data do
      %DarkFlameMaster.Backend{device: :gpu, device_id: ^expected_device_id, ref: ref}
      when is_reference(ref) ->
        validate_gpu_ref_live!(ref, label)

        case Map.fetch(seen.refs, ref) do
          {:ok, prev_label} ->
            raise ArgumentError,
                  "duplicate GPU buffer handle in caches: #{label} aliases #{prev_label}"

          :error ->
            :ok
        end

        next_addrs =
          if check_ptr? and expected_bytes > 0 do
            validate_gpu_ref_ptr!(ref, expected_bytes, label, seen.addrs)
          else
            seen.addrs
          end

        %{
          seen
          | refs: Map.put(seen.refs, ref, label),
            addrs: next_addrs,
            gpu_refs: [ref | seen.gpu_refs]
        }

      %DarkFlameMaster.Backend{device: :gpu, device_id: other_id} ->
        raise ArgumentError,
              "#{label} is on GPU device #{other_id}, expected GPU device #{expected_device_id}"

      %Nx.BinaryBackend{} when not require_gpu? ->
        seen

      %Nx.TemplateBackend{} ->
        raise ArgumentError, "#{label} cannot be an unmaterialized Nx.TemplateBackend tensor"

      other ->
        raise ArgumentError,
              "#{label} must reside on GPU device #{expected_device_id}, got backend #{inspect(other)}"
    end
  end

  defp validate_cache_tensor!(other, expected_shape, expected_type, label, _seen, _opts) do
    raise ArgumentError,
          "#{label} must be an unvectorized Nx.Tensor with shape=#{inspect(expected_shape)} type=#{inspect(expected_type)}, got #{inspect(other)}"
  end

  defp validate_pos_gpu!(pos_gpu, opts, expected_pos \\ nil)

  defp validate_pos_gpu!(
         %Nx.Tensor{shape: {}, type: {:s, 64}, names: names, vectorized_axes: [], data: data} =
           pos_gpu,
         opts,
         expected_pos
       ) do
    if names != [] do
      raise ArgumentError,
            "pos_gpu names mismatch: expected [], got #{inspect(names)}"
    end

    if Map.get(pos_gpu, :donatable?) != false do
      raise ArgumentError,
            "pos_gpu must have donatable?: false (got #{inspect(Map.get(pos_gpu, :donatable?))})"
    end

    expected_device_id = Keyword.get(opts, :device_id, 0)
    require_gpu? = Keyword.get(opts, :require_gpu?, false)

    case data do
      %DarkFlameMaster.Backend{device: :gpu, device_id: ^expected_device_id, ref: ref}
      when is_reference(ref) ->
        validate_gpu_ref_live!(ref, "pos_gpu")

        if Keyword.get(opts, :check_metal4_owned?, true) do
          _ = validate_gpu_ref_ptr!(ref, 8, "pos_gpu", %{})
          validate_gpu_refs_metal4_owned!([ref], expected_device_id)
        end

        if is_integer(expected_pos) do
          validate_pos_gpu_value!(pos_gpu, expected_pos)
        end

        :ok

      %DarkFlameMaster.Backend{device: :gpu, device_id: other_id} ->
        raise ArgumentError,
              "pos_gpu is on GPU device #{other_id}, expected GPU device #{expected_device_id}"

      %Nx.BinaryBackend{} when not require_gpu? ->
        if is_integer(expected_pos) do
          validate_pos_gpu_value!(pos_gpu, expected_pos)
        end

        :ok

      %Nx.TemplateBackend{} ->
        raise ArgumentError, "pos_gpu cannot be an unmaterialized Nx.TemplateBackend tensor"

      other ->
        raise ArgumentError,
              "pos_gpu must reside on GPU device #{expected_device_id}, got backend #{inspect(other)}"
    end
  end

  defp validate_pos_gpu!(other, _opts, _expected_pos) do
    raise ArgumentError,
          "pos_gpu must be a scalar {} :s64 GPU tensor, got #{inspect(other)}"
  end

  defp validate_pos_gpu_value!(pos_gpu, expected_pos) do
    pos_val = Nx.to_number(pos_gpu)

    if pos_val != expected_pos do
      raise ArgumentError,
            "pos_gpu value mismatch: expected #{expected_pos}, got #{inspect(pos_val)}"
    end
  end

  defp validate_gpu_ref_ptr!(ref, expected_bytes, label, seen_addrs) do
    case GPU.to_pointer(ref, sync: false) do
      {:ok, addr, nbytes} ->
        if nbytes != expected_bytes do
          raise ArgumentError,
                "#{label} GPU buffer byte size mismatch: expected #{expected_bytes}, got #{nbytes}"
        end

        case Map.fetch(seen_addrs, addr) do
          {:ok, prev_label} ->
            raise ArgumentError,
                  "duplicate GPU buffer handle in caches: #{label} aliases #{prev_label}"

          :error ->
            Map.put(seen_addrs, addr, label)
        end

      {:error, :metal_discrete_pointer_unsupported} ->
        seen_addrs

      {:error, :buffer_deallocated} ->
        raise ArgumentError, "#{label} references a deallocated GPU buffer"

      {:error, {:kernel_error, _}} ->
        raise ArgumentError, "#{label} references a faulted GPU buffer"

      {:error, reason} ->
        raise ArgumentError, "#{label} GPU buffer is invalid: #{inspect(reason)}"
    end
  end

  defp validate_gpu_refs_metal4_owned!(refs, device_id) do
    info = Metal4Plan.bridge_info()

    if Map.get(info, :enabled, false) == true and Map.get(info, :context_ready, false) == true do
      case GPU.context(device_id: device_id) do
        {:ok, ctx} ->
          case GPU.exec_metal4(ctx, @m4_noop_plan, refs, [], 0, :device_async) do
            {:ok, []} ->
              :ok

            {:error, :metal4_unsupported} ->
              raise ArgumentError,
                    "GPU cache or input tensor uses non-owned external storage (e.g. from_pointer or DLPack), which is unsupported by Metal 4 in-place cache donation"

            {:error, :buffer_deallocated} ->
              raise ArgumentError, "GPU cache or input tensor references a deallocated GPU buffer"

            {:error, :device_mismatch} ->
              raise ArgumentError,
                    "GPU cache or input tensor does not belong to GPU device #{device_id}"

            {:error, {:kernel_error, _}} ->
              raise ArgumentError, "GPU cache or input tensor references a faulted GPU buffer"

            {:error, reason} ->
              raise ArgumentError,
                    "GPU cache or input tensor failed Metal 4 validation: #{inspect(reason)}"
          end

        _ ->
          :ok
      end
    else
      :ok
    end
  end

  defp validate_gpu_ref_live!(ref, label) do
    alias_res =
      try do
        GPU.alias(ref)
      rescue
        ArgumentError -> {:error, :invalid_buffer_ref}
      end

    case alias_res do
      {:ok, alias_ref} ->
        _ = GPU.deallocate(alias_ref)
        :ok

      {:error, :buffer_deallocated} ->
        raise ArgumentError, "#{label} references a deallocated GPU buffer"

      {:error, :invalid_buffer_ref} ->
        raise ArgumentError, "#{label} does not reference a valid live GPU buffer"

      {:error, reason} ->
        raise ArgumentError, "#{label} GPU buffer is invalid: #{inspect(reason)}"
    end
  end

  defp validate_caches!(caches, cfg, max_seq, ple_map, expected_pos, opts) do
    validate_caches_structure!(caches, cfg, max_seq, ple_map, opts)
    cache_pos = Map.get(caches, :pos)

    unless is_integer(cache_pos) and cache_pos >= 0 do
      raise ArgumentError,
            "caches must track non-negative integer :pos (got #{inspect(cache_pos)}); allocate with Qwen4.init_caches/3"
    end

    if cache_pos != expected_pos do
      raise ArgumentError,
            "caches position mismatch: cache is at pos=#{cache_pos} but operation starts at pos=#{expected_pos}"
    end

    :ok
  end

  ## Compilation Helpers & Templates

  defp base_opts(cfg) do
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

  defp ple_opts_for(cfg, ple_entry) do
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

  defp layer_state_templates(cfg, max_seq) do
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

  @doc """
  Compiles the Metal 4 native Qwen4 decode engine (and prefill template cache) with
  `metal4_native: true, gpu_jit: :auto, sync: false`.

  Options:
    * `:block_layers` - `1` (per-layer) or `4` (heterogeneous 4-layer superblocks, default `4`)
    * `:prefill_lens` - list of prompt lengths to precompile up front (default `[]`)
    * `:compile_sparse` - compile sparse decode templates for `kv_len > 2048` (default `max_seq > 2048`)
  """
  def compile_engine(model, max_seq, opts \\ []) do
    cfg = model.config
    device_id = Keyword.get(opts, :device_id, Map.get(model, :device_id, 0))
    block_layers = Keyword.get(opts, :block_layers, 4)
    prefill_lens = Keyword.get(opts, :prefill_lens, [])
    compile_sparse? = Keyword.get(opts, :compile_sparse, max_seq > cfg.indexer_budget)

    unless block_layers in [1, 4] do
      raise ArgumentError, "block_layers must be 1 or 4, got #{inspect(block_layers)}"
    end

    t0 = System.monotonic_time(:microsecond)

    compile_opts =
      Keyword.merge(
        Map.get(model, :gpu_limit_opts, []),
        device: :gpu,
        device_id: device_id,
        sync: false,
        metal4_native: true,
        gpu_jit: :auto
      )

    st = layer_state_templates(cfg, max_seq)
    b_opts = base_opts(cfg)
    dense_opts = Keyword.put(b_opts, :sparse?, false)
    sparse_opts = Keyword.put(b_opts, :sparse?, true)

    h1_tmpl = Nx.template({1, 1, cfg.hc_dim}, :bf16) |> Nx.donatable()
    ids1_tmpl = Nx.template({1, 1}, :s64)
    emb1_tmpl = Nx.template({1, 1, cfg.ple_embed_dim}, :bf16)
    pos_tmpl = Nx.template({}, :s64)

    dn_idx = Enum.find_index(cfg.layer_types, &(&1 == :linear_attention))
    qsa_idx = Enum.find_index(cfg.layer_types, &(&1 == :full_attention))
    w_dn_tmpl = if dn_idx != nil, do: Nx.to_template(Enum.at(model.layers, dn_idx)), else: nil
    w_qsa_tmpl = if qsa_idx != nil, do: Nx.to_template(Enum.at(model.layers, qsa_idx)), else: nil
    embed_tmpl = Nx.to_template(model.embed)
    final_hc_tmpl = Nx.to_template(model.final_hc)
    lm_head_tmpl = Nx.to_template(model.lm_head)

    embed_dec_fn =
      DarkFlameMaster.compile(
        fn ids, eqw -> embed_tile(ids, eqw, b_opts) end,
        [ids1_tmpl, embed_tmpl],
        compile_opts
      )

    # Always compile L=1 decode templates (used both for block_layers=1 and profiling/probing)
    ple_dec_fns =
      Map.new(model.ple, fn {layer_idx, ple_entry} ->
        p_opts = ple_opts_for(cfg, ple_entry)
        w_ple_tmpl = Nx.to_template(ple_entry.weights)

        compiled =
          if ple_entry_offloaded?(ple_entry) do
            DarkFlameMaster.compile(
              fn h, emb, pc, pw -> ple_block_from_emb(h, emb, pc, pw, p_opts) end,
              [h1_tmpl, emb1_tmpl, st.ple_conv, w_ple_tmpl],
              compile_opts
            )
          else
            DarkFlameMaster.compile(
              fn h, ids, pc, ph, pw -> ple_block(h, ids, pc, ph, pw, p_opts) end,
              [h1_tmpl, ids1_tmpl, st.ple_conv, st.ple_hist, w_ple_tmpl],
              compile_opts
            )
          end

        {layer_idx, compiled}
      end)

    ple_dec_fn = Map.get(ple_dec_fns, 1) || ple_dec_fns |> Map.values() |> List.first()

    dn_dec_fn =
      if w_dn_tmpl != nil do
        DarkFlameMaster.compile(
          fn h, cs, rs, w -> deltanet_layer(h, cs, rs, w, b_opts) end,
          [h1_tmpl, st.gdn_conv, st.gdn_rec, w_dn_tmpl],
          compile_opts
        )
      end

    qsa_dec_dense_fn =
      if w_qsa_tmpl != nil do
        DarkFlameMaster.compile(
          fn h, kc, vc, rk, bk, pos, w -> qsa_layer(h, kc, vc, rk, bk, pos, w, dense_opts) end,
          [h1_tmpl, st.qsa_kv, st.qsa_kv, st.idx_k, st.idx_k, pos_tmpl, w_qsa_tmpl],
          compile_opts
        )
      end

    qsa_dec_sparse_fn =
      if compile_sparse? and w_qsa_tmpl != nil do
        DarkFlameMaster.compile(
          fn h, kc, vc, rk, bk, pos, w -> qsa_layer(h, kc, vc, rk, bk, pos, w, sparse_opts) end,
          [h1_tmpl, st.qsa_kv, st.qsa_kv, st.idx_k, st.idx_k, pos_tmpl, w_qsa_tmpl],
          compile_opts
        )
      else
        nil
      end

    block4_schedule = build_block4_schedule(model)

    {ple1_block4_dense_fns, regular4_dense_fn, ple1_block4_sparse_fns, regular4_sparse_fn} =
      if block_layers == 4 do
        r4_st_tmpl =
          {st.gdn_conv, st.gdn_rec, st.gdn_conv, st.gdn_rec, st.gdn_conv, st.gdn_rec, st.qsa_kv,
           st.qsa_kv, st.idx_k, st.idx_k}

        r4_w_tmpl =
          if w_dn_tmpl != nil and w_qsa_tmpl != nil,
            do: {w_dn_tmpl, w_dn_tmpl, w_dn_tmpl, w_qsa_tmpl},
            else: nil

        need_regular4? = Enum.any?(block4_schedule, &match?({:regular4, _}, &1))

        r4_d =
          if need_regular4? and r4_w_tmpl != nil do
            DarkFlameMaster.compile(
              fn h, s, pos, w -> regular4_block(h, s, pos, w, dense_opts) end,
              [h1_tmpl, r4_st_tmpl, pos_tmpl, r4_w_tmpl],
              compile_opts
            )
          end

        r4_s =
          if compile_sparse? and need_regular4? and r4_w_tmpl != nil do
            DarkFlameMaster.compile(
              fn h, s, pos, w -> regular4_block(h, s, pos, w, sparse_opts) end,
              [h1_tmpl, r4_st_tmpl, pos_tmpl, r4_w_tmpl],
              compile_opts
            )
          end

        f4_st_tmpl =
          {st.gdn_conv, st.gdn_rec, st.ple_conv, st.ple_hist, st.gdn_conv, st.gdn_rec,
           st.gdn_conv, st.gdn_rec, st.qsa_kv, st.qsa_kv, st.idx_k, st.idx_k}

        f4_offload_st_tmpl =
          {st.gdn_conv, st.gdn_rec, st.ple_conv, st.gdn_conv, st.gdn_rec, st.gdn_conv, st.gdn_rec,
           st.qsa_kv, st.qsa_kv, st.idx_k, st.idx_k}

        ple1_indices =
          for {:ple1_4, ple_idx, _w_grp} <- block4_schedule, uniq: true, do: ple_idx

        {f4_d_map, f4_s_map} =
          Enum.reduce(ple1_indices, {%{}, %{}}, fn ple_idx, {d_acc, s_acc} ->
            ple_entry = Map.fetch!(model.ple, ple_idx)
            p_opts = ple_opts_for(cfg, ple_entry)
            p_dense_opts = Keyword.put(p_opts, :sparse?, false)
            p_sparse_opts = Keyword.put(p_opts, :sparse?, true)
            w_ple_tmpl = Nx.to_template(ple_entry.weights)
            f4_w_tmpl = {w_dn_tmpl, w_ple_tmpl, w_dn_tmpl, w_dn_tmpl, w_qsa_tmpl}

            {f4_d, f4_s} =
              if ple_entry_offloaded?(ple_entry) do
                fd =
                  DarkFlameMaster.compile(
                    fn h, emb, s, pos, w ->
                      first4_block_from_emb(h, emb, s, pos, w, p_dense_opts)
                    end,
                    [h1_tmpl, emb1_tmpl, f4_offload_st_tmpl, pos_tmpl, f4_w_tmpl],
                    compile_opts
                  )

                fs =
                  if compile_sparse? do
                    DarkFlameMaster.compile(
                      fn h, emb, s, pos, w ->
                        first4_block_from_emb(h, emb, s, pos, w, p_sparse_opts)
                      end,
                      [h1_tmpl, emb1_tmpl, f4_offload_st_tmpl, pos_tmpl, f4_w_tmpl],
                      compile_opts
                    )
                  else
                    nil
                  end

                {fd, fs}
              else
                fd =
                  DarkFlameMaster.compile(
                    fn h, ids, s, pos, w -> first4_block(h, ids, s, pos, w, p_dense_opts) end,
                    [h1_tmpl, ids1_tmpl, f4_st_tmpl, pos_tmpl, f4_w_tmpl],
                    compile_opts
                  )

                fs =
                  if compile_sparse? do
                    DarkFlameMaster.compile(
                      fn h, ids, s, pos, w -> first4_block(h, ids, s, pos, w, p_sparse_opts) end,
                      [h1_tmpl, ids1_tmpl, f4_st_tmpl, pos_tmpl, f4_w_tmpl],
                      compile_opts
                    )
                  else
                    nil
                  end

                {fd, fs}
              end

            {Map.put(d_acc, ple_idx, f4_d), Map.put(s_acc, ple_idx, f4_s)}
          end)

        {f4_d_map, r4_d, f4_s_map, r4_s}
      else
        {%{}, nil, %{}, nil}
      end

    h1_ro_tmpl = Nx.template({1, 1, cfg.hc_dim}, :bf16)

    lm_dec_fn =
      DarkFlameMaster.compile(
        fn h, fhc, lmh -> final_mixer_decode_argmax(h, fhc, lmh, b_opts) end,
        [h1_ro_tmpl, final_hc_tmpl, lm_head_tmpl],
        compile_opts
      )

    base_engine = %{
      model: model,
      max_seq: max_seq,
      device_id: device_id,
      gpu?: true,
      block_layers: block_layers,
      compile_sparse?: compile_sparse?,
      block4_schedule: block4_schedule,
      embed_dec_fn: embed_dec_fn,
      ple_dec_fn: ple_dec_fn,
      ple_dec_fns: ple_dec_fns,
      dn_dec_fn: dn_dec_fn,
      qsa_dec_dense_fn: qsa_dec_dense_fn,
      qsa_dec_sparse_fn: qsa_dec_sparse_fn,
      ple1_block4_dense_fns: ple1_block4_dense_fns,
      ple1_block4_sparse_fns: ple1_block4_sparse_fns,
      first4_dense_fn: Map.get(ple1_block4_dense_fns, 1),
      regular4_dense_fn: regular4_dense_fn,
      first4_sparse_fn: Map.get(ple1_block4_sparse_fns, 1),
      regular4_sparse_fn: regular4_sparse_fn,
      lm_dec_fn: lm_dec_fn,
      prefill_cache: %{},
      spec_cache: %{}
    }

    engine =
      Enum.reduce(Enum.uniq(prefill_lens), base_engine, fn seq, eng ->
        elem(ensure_prefill_compiled(eng, seq, seq > cfg.indexer_budget), 1)
      end)

    t1 = System.monotonic_time(:microsecond)
    Map.put(engine, :compile_ms, (t1 - t0) / 1000.0)
  end

  @doc """
  Compiles (or retrieves from `engine.prefill_cache`) static-`seq` prefill functions for `seq`.

  When `seq > 1` and `:prune_last_layer?` is `true` (default), also compiles a pruned
  final-layer prefill entrypoint that updates all `seq` KV/recurrent cache slots before
  slicing post-attention residual, FFN/MoE, and `lm_head` inputs to the final token `{1, 1, H}`.
  """
  def ensure_prefill_compiled(engine, seq, sparse? \\ false, opts \\ [])
      when is_integer(seq) and seq >= 1 and is_list(opts) do
    prune_last? = Keyword.get(opts, :prune_last_layer?, true) and seq > 1
    key = {seq, sparse?, prune_last?}

    case Map.fetch(engine.prefill_cache, key) do
      {:ok, fns} ->
        {fns, engine}

      :error ->
        cfg = engine.model.config
        st = layer_state_templates(cfg, engine.max_seq)
        b_opts = base_opts(cfg)
        qsa_opts = Keyword.put(b_opts, :sparse?, sparse?)
        last_dn_opts = Keyword.put(b_opts, :last_token_only?, true)
        last_qsa_opts = Keyword.put(qsa_opts, :last_token_only?, true)
        last_layer_type = List.last(cfg.layer_types)

        compile_opts =
          Keyword.merge(
            Map.get(engine.model, :gpu_limit_opts, []),
            device: :gpu,
            device_id: Map.get(engine, :device_id, 0),
            sync: false,
            metal4_native: true,
            gpu_jit: :auto
          )

        h_tmpl = Nx.template({1, seq, cfg.hc_dim}, :bf16) |> Nx.donatable()
        h_ro_tmpl = Nx.template({1, seq, cfg.hc_dim}, :bf16)
        h_last_tmpl = Nx.template({1, 1, cfg.hc_dim}, :bf16)
        ids_tmpl = Nx.template({1, seq}, :s64)
        emb_tmpl = Nx.template({1, seq, cfg.ple_embed_dim}, :bf16)
        pos_tmpl = Nx.template({}, :s64)

        dn_idx = Enum.find_index(cfg.layer_types, &(&1 == :linear_attention))
        qsa_idx = Enum.find_index(cfg.layer_types, &(&1 == :full_attention))

        w_dn_tmpl =
          if dn_idx != nil, do: Nx.to_template(Enum.at(engine.model.layers, dn_idx)), else: nil

        w_qsa_tmpl =
          if qsa_idx != nil, do: Nx.to_template(Enum.at(engine.model.layers, qsa_idx)), else: nil

        embed_tmpl = Nx.to_template(engine.model.embed)
        final_hc_tmpl = Nx.to_template(engine.model.final_hc)
        lm_head_tmpl = Nx.to_template(engine.model.lm_head)

        embed_fn =
          DarkFlameMaster.compile(
            fn ids, eqw -> embed_tile(ids, eqw, b_opts) end,
            [ids_tmpl, embed_tmpl],
            compile_opts
          )

        ple_fns =
          Map.new(engine.model.ple, fn {layer_idx, ple_entry} ->
            p_opts = ple_opts_for(cfg, ple_entry)
            w_ple_tmpl = Nx.to_template(ple_entry.weights)

            compiled =
              if ple_entry_offloaded?(ple_entry) do
                DarkFlameMaster.compile(
                  fn h, emb, pc, pw -> ple_block_from_emb(h, emb, pc, pw, p_opts) end,
                  [h_tmpl, emb_tmpl, st.ple_conv, w_ple_tmpl],
                  compile_opts
                )
              else
                DarkFlameMaster.compile(
                  fn h, ids, pc, ph, pw -> ple_block(h, ids, pc, ph, pw, p_opts) end,
                  [h_tmpl, ids_tmpl, st.ple_conv, st.ple_hist, w_ple_tmpl],
                  compile_opts
                )
              end

            {layer_idx, compiled}
          end)

        ple_fn = Map.get(ple_fns, 1) || ple_fns |> Map.values() |> List.first()

        dn_fn =
          if w_dn_tmpl != nil do
            DarkFlameMaster.compile(
              fn h, cs, rs, w -> deltanet_layer(h, cs, rs, w, b_opts) end,
              [h_tmpl, st.gdn_conv, st.gdn_rec, w_dn_tmpl],
              compile_opts
            )
          end

        qsa_fn =
          if w_qsa_tmpl != nil do
            DarkFlameMaster.compile(
              fn h, kc, vc, rk, bk, pos, w -> qsa_layer(h, kc, vc, rk, bk, pos, w, qsa_opts) end,
              [h_tmpl, st.qsa_kv, st.qsa_kv, st.idx_k, st.idx_k, pos_tmpl, w_qsa_tmpl],
              compile_opts
            )
          end

        last_dn_fn =
          if prune_last? and last_layer_type == :linear_attention and w_dn_tmpl != nil do
            DarkFlameMaster.compile(
              fn h, cs, rs, w -> deltanet_layer_last(h, cs, rs, w, last_dn_opts) end,
              [h_ro_tmpl, st.gdn_conv, st.gdn_rec, w_dn_tmpl],
              compile_opts
            )
          end

        last_qsa_fn =
          if prune_last? and last_layer_type == :full_attention and w_qsa_tmpl != nil do
            DarkFlameMaster.compile(
              fn h, kc, vc, rk, bk, pos, w ->
                qsa_layer_last(h, kc, vc, rk, bk, pos, w, last_qsa_opts)
              end,
              [h_ro_tmpl, st.qsa_kv, st.qsa_kv, st.idx_k, st.idx_k, pos_tmpl, w_qsa_tmpl],
              compile_opts
            )
          end

        lm_h_tmpl = if prune_last?, do: h_last_tmpl, else: h_ro_tmpl

        lm_fn =
          DarkFlameMaster.compile(
            fn h, fhc, lmh -> final_mixer_argmax(h, fhc, lmh, b_opts) end,
            [lm_h_tmpl, final_hc_tmpl, lm_head_tmpl],
            compile_opts
          )

        logits_fn =
          DarkFlameMaster.compile(
            fn h, fhc, lmh -> final_mixer_logits(h, fhc, lmh, b_opts) end,
            [lm_h_tmpl, final_hc_tmpl, lm_head_tmpl],
            compile_opts
          )

        fns = %{
          embed_fn: embed_fn,
          ple_fn: ple_fn,
          ple_fns: ple_fns,
          dn_fn: dn_fn,
          qsa_fn: qsa_fn,
          last_dn_fn: last_dn_fn,
          last_qsa_fn: last_qsa_fn,
          prune_last?: prune_last?,
          lm_fn: lm_fn,
          logits_fn: logits_fn
        }

        {fns, %{engine | prefill_cache: Map.put(engine.prefill_cache, key, fns)}}
    end
  end

  ## Speculative Tree Verification & Zero-Copy Commit

  @doc """
  Pre-allocates reusable fixed-`M` tape buffers on GPU so speculative verify and commit
  passes run with 0 runtime GPU buffer allocations across all layers.
  """
  def init_spec_tapes(cfg, m, opts \\ []) when is_integer(m) and m >= 2 and m <= 32 do
    backend = Keyword.get(opts, :backend, {DarkFlameMaster.Backend, device: :gpu})

    conv_dim =
      cfg.linear_num_key_heads * cfg.linear_key_head_dim * 2 +
        cfg.linear_num_value_heads * cfg.linear_value_head_dim

    h_shape = {1, m, cfg.hc_dim}
    conv_in_shape = {1, m, conv_dim}
    dt_shape = {1, m, cfg.linear_num_value_heads, cfg.linear_value_head_dim}
    kt_shape = {1, m, cfg.linear_num_key_heads, cfg.linear_key_head_dim}
    gt_shape = {1, m, cfg.linear_num_value_heads}
    raw_k_shape = {1, m, cfg.indexer_head_dim}

    h_bin = :binary.copy(<<0, 0>>, Tuple.product(h_shape))
    conv_in_bin = :binary.copy(<<0, 0>>, Tuple.product(conv_in_shape))
    dt_bin = :binary.copy(<<0, 0, 0, 0>>, Tuple.product(dt_shape))
    kt_bin = :binary.copy(<<0, 0>>, Tuple.product(kt_shape))
    gt_bin = :binary.copy(<<0, 0, 0, 0>>, Tuple.product(gt_shape))
    raw_k_bin = :binary.copy(<<0, 0>>, Tuple.product(raw_k_shape))

    h_buf =
      h_bin |> Nx.from_binary(:bf16) |> Nx.reshape(h_shape) |> Nx.backend_transfer(backend)

    target_toks_buf =
      Nx.broadcast(Nx.tensor(0, type: :s64), {m}) |> Nx.backend_transfer(backend)

    layers =
      Enum.map(cfg.layer_types, fn
        :linear_attention ->
          ci =
            conv_in_bin
            |> Nx.from_binary(:bf16)
            |> Nx.reshape(conv_in_shape)
            |> Nx.backend_transfer(backend)

          dt =
            dt_bin
            |> Nx.from_binary(:f32)
            |> Nx.reshape(dt_shape)
            |> Nx.backend_transfer(backend)

          kt =
            kt_bin
            |> Nx.from_binary(:bf16)
            |> Nx.reshape(kt_shape)
            |> Nx.backend_transfer(backend)

          gt =
            gt_bin
            |> Nx.from_binary(:f32)
            |> Nx.reshape(gt_shape)
            |> Nx.backend_transfer(backend)

          {:linear, ci, dt, kt, gt}

        :full_attention ->
          rk =
            raw_k_bin
            |> Nx.from_binary(:bf16)
            |> Nx.reshape(raw_k_shape)
            |> Nx.backend_transfer(backend)

          {:attn, rk}
      end)

    ple =
      Map.new(cfg.ple_layers, fn {layer_idx, _ple_idx} ->
        pci =
          h_bin |> Nx.from_binary(:bf16) |> Nx.reshape(h_shape) |> Nx.backend_transfer(backend)

        {layer_idx, pci}
      end)

    %{
      m: m,
      h_buf: h_buf,
      target_toks_buf: target_toks_buf,
      layers: layers,
      ple: ple
    }
  end

  @doc """
  Compiles (or retrieves from `engine.spec_cache`) static-`m` speculative verify and
  zero-copy commit plans for `2 <= m <= 32`.
  """
  def ensure_speculative_compiled(engine, m) when is_integer(m) and m >= 2 and m <= 32 do
    spec_cache = Map.get(engine, :spec_cache, %{})

    case Map.fetch(spec_cache, m) do
      {:ok, fns} ->
        {fns, engine}

      :error ->
        cfg = engine.model.config
        st = layer_state_templates(cfg, engine.max_seq)
        b_opts = base_opts(cfg)
        dense_opts = Keyword.put(b_opts, :sparse?, false)

        compile_opts =
          Keyword.merge(
            Map.get(engine.model, :gpu_limit_opts, []),
            device: :gpu,
            device_id: Map.get(engine, :device_id, 0),
            sync: false,
            metal4_native: true,
            gpu_jit: :auto
          )

        conv_dim =
          cfg.linear_num_key_heads * cfg.linear_key_head_dim * 2 +
            cfg.linear_num_value_heads * cfg.linear_value_head_dim

        h_don_tmpl = Nx.template({1, m, cfg.hc_dim}, :bf16) |> Nx.donatable()
        h_ro_tmpl = Nx.template({1, m, cfg.hc_dim}, :bf16)
        ids_tmpl = Nx.template({1, m}, :s64)
        emb_tmpl = Nx.template({1, m, cfg.ple_embed_dim}, :bf16)
        parents_tmpl = Nx.template({m}, :s32)
        pos_depths_tmpl = Nx.template({1 + m}, :s32)
        tree_mask_tmpl = Nx.template({m}, :u32)
        path_len_tmpl = Nx.template({1 + m}, :s32)
        target_out_tmpl = Nx.template({m}, :s64) |> Nx.donatable()

        conv_in_don = Nx.template({1, m, conv_dim}, :bf16) |> Nx.donatable()
        conv_in_ro = Nx.template({1, m, conv_dim}, :bf16)

        dt_don =
          Nx.template({1, m, cfg.linear_num_value_heads, cfg.linear_value_head_dim}, :f32)
          |> Nx.donatable()

        dt_ro = Nx.template({1, m, cfg.linear_num_value_heads, cfg.linear_value_head_dim}, :f32)

        kt_don =
          Nx.template({1, m, cfg.linear_num_key_heads, cfg.linear_key_head_dim}, :bf16)
          |> Nx.donatable()

        kt_ro = Nx.template({1, m, cfg.linear_num_key_heads, cfg.linear_key_head_dim}, :bf16)
        gt_don = Nx.template({1, m, cfg.linear_num_value_heads}, :f32) |> Nx.donatable()
        gt_ro = Nx.template({1, m, cfg.linear_num_value_heads}, :f32)
        raw_k_don = Nx.template({1, m, cfg.indexer_head_dim}, :bf16) |> Nx.donatable()
        raw_k_ro = Nx.template({1, m, cfg.indexer_head_dim}, :bf16)

        gdn_conv_ro = Nx.template({1, cfg.linear_conv_kernel_dim - 1, conv_dim}, :bf16)

        gdn_rec_ro =
          Nx.template(
            {1, cfg.linear_num_value_heads, cfg.linear_value_head_dim, cfg.linear_key_head_dim},
            :f32
          )

        ple_conv_ro = Nx.template({1, cfg.ple_short_conv_state_len, cfg.hc_dim}, :bf16)
        ple_hist_ro = Nx.template({1, 2}, :s64)

        dn_idx = Enum.find_index(cfg.layer_types, &(&1 == :linear_attention))
        qsa_idx = Enum.find_index(cfg.layer_types, &(&1 == :full_attention))

        w_dn_tmpl =
          if dn_idx != nil, do: Nx.to_template(Enum.at(engine.model.layers, dn_idx)), else: nil

        w_qsa_tmpl =
          if qsa_idx != nil, do: Nx.to_template(Enum.at(engine.model.layers, qsa_idx)), else: nil

        idx_k_norm_tmpl = Nx.template({cfg.indexer_head_dim}, :bf16)
        embed_tmpl = Nx.to_template(engine.model.embed)
        final_hc_tmpl = Nx.to_template(engine.model.final_hc)
        lm_head_tmpl = Nx.to_template(engine.model.lm_head)

        embed_ver_fn =
          DarkFlameMaster.compile(
            fn ids, h_buf, eqw -> embed_tile_donated(ids, h_buf, eqw, b_opts) end,
            [ids_tmpl, h_don_tmpl, embed_tmpl],
            compile_opts
          )

        ple_ver_fns =
          Map.new(engine.model.ple, fn {layer_idx, ple_entry} ->
            p_opts = ple_opts_for(cfg, ple_entry)
            w_ple_tmpl = Nx.to_template(ple_entry.weights)

            compiled =
              if ple_entry_offloaded?(ple_entry) do
                DarkFlameMaster.compile(
                  fn h, emb, pc, par, cib, pw ->
                    ple_verify_block_from_emb(h, emb, pc, par, cib, pw, p_opts)
                  end,
                  [h_don_tmpl, emb_tmpl, ple_conv_ro, parents_tmpl, h_don_tmpl, w_ple_tmpl],
                  compile_opts
                )
              else
                DarkFlameMaster.compile(
                  fn h, ids, pc, ph, par, cib, pw ->
                    ple_verify_block(h, ids, pc, ph, par, cib, pw, p_opts)
                  end,
                  [
                    h_don_tmpl,
                    ids_tmpl,
                    ple_conv_ro,
                    ple_hist_ro,
                    parents_tmpl,
                    h_don_tmpl,
                    w_ple_tmpl
                  ],
                  compile_opts
                )
              end

            {layer_idx, compiled}
          end)

        has_ple? = map_size(engine.model.ple) > 0

        ple_commit_fn =
          if has_ple? do
            DarkFlameMaster.compile(
              fn ci, pc, ids, ph, pl -> ple_commit_block(ci, pc, ids, ph, pl) end,
              [h_ro_tmpl, st.ple_conv, ids_tmpl, st.ple_hist, path_len_tmpl],
              compile_opts
            )
          end

        ple_commit_offload_fn =
          if has_ple? do
            DarkFlameMaster.compile(
              fn ci, pc, pl -> ple_commit_conv_only(ci, pc, pl) end,
              [h_ro_tmpl, st.ple_conv, path_len_tmpl],
              compile_opts
            )
          end

        dn_ver_fn =
          if w_dn_tmpl != nil do
            DarkFlameMaster.compile(
              fn h, cs, rs, par, ci, dt, kt, gt, w ->
                deltanet_verify_layer(h, cs, rs, par, ci, dt, kt, gt, w, b_opts)
              end,
              [
                h_don_tmpl,
                gdn_conv_ro,
                gdn_rec_ro,
                parents_tmpl,
                conv_in_don,
                dt_don,
                kt_don,
                gt_don,
                w_dn_tmpl
              ],
              compile_opts
            )
          end

        dn_commit_fn =
          if w_dn_tmpl != nil do
            DarkFlameMaster.compile(
              fn ci, cs, kt, dt, gt, pl, rs ->
                deltanet_commit_layer(ci, cs, kt, dt, gt, pl, rs)
              end,
              [conv_in_ro, st.gdn_conv, kt_ro, dt_ro, gt_ro, path_len_tmpl, st.gdn_rec],
              compile_opts
            )
          end

        qsa_ver_fn =
          if w_qsa_tmpl != nil do
            DarkFlameMaster.compile(
              fn h, kc, vc, pd, tm, rkb, w ->
                qsa_verify_layer(h, kc, vc, pd, tm, rkb, w, dense_opts)
              end,
              [
                h_don_tmpl,
                st.qsa_kv,
                st.qsa_kv,
                pos_depths_tmpl,
                tree_mask_tmpl,
                raw_k_don,
                w_qsa_tmpl
              ],
              compile_opts
            )
          end

        qsa_commit_fn =
          if w_qsa_tmpl != nil do
            DarkFlameMaster.compile(
              fn kc, vc, rk, bk, rkn, pd, pl, ikn ->
                qsa_commit_layer(kc, vc, rk, bk, rkn, pd, pl, ikn, dense_opts)
              end,
              [
                st.qsa_kv,
                st.qsa_kv,
                st.idx_k,
                st.idx_k,
                raw_k_ro,
                pos_depths_tmpl,
                path_len_tmpl,
                idx_k_norm_tmpl
              ],
              compile_opts
            )
          end

        lm_ver_fn =
          DarkFlameMaster.compile(
            fn h, out_buf, fhc, lmh ->
              final_mixer_verify_argmax(h, out_buf, fhc, lmh, b_opts)
            end,
            [h_ro_tmpl, target_out_tmpl, final_hc_tmpl, lm_head_tmpl],
            compile_opts
          )

        fns = %{
          m: m,
          embed_ver_fn: embed_ver_fn,
          ple_ver_fns: ple_ver_fns,
          ple_commit_fn: ple_commit_fn,
          ple_commit_offload_fn: ple_commit_offload_fn,
          dn_ver_fn: dn_ver_fn,
          dn_commit_fn: dn_commit_fn,
          qsa_ver_fn: qsa_ver_fn,
          qsa_commit_fn: qsa_commit_fn,
          lm_ver_fn: lm_ver_fn
        }

        {fns, Map.put(engine, :spec_cache, Map.put(spec_cache, m, fns))}
    end
  end

  defp pad_tree_for_m(%VerifyTree{size: k} = tree, m) when k >= 1 and k <= m do
    if k == m do
      {tree.tokens, tree.parents, tree.depths, tree.tree_mask}
    else
      pad = m - k
      pad_masks = for j <- k..(m - 1), do: bor(1, bsl(1, j))

      {
        tree.tokens ++ List.duplicate(0, pad),
        tree.parents ++ List.duplicate(0, pad),
        tree.depths ++ List.duplicate(1, pad),
        tree.tree_mask ++ pad_masks
      }
    end
  end

  @doc false
  def run_verify_layers(
        engine,
        sp,
        h0,
        ids_gpu,
        parents_gpu,
        pos_and_depths_gpu,
        tree_mask_gpu,
        caches,
        spec_tapes,
        tokens_host,
        parents_host
      ) do
    cfg = engine.model.config
    ple_hist_cpu = Map.get(caches, :ple_hist_cpu, %{})

    {h_final, new_layers_rev, new_tapes_rev, new_ple_tapes} =
      Enum.zip([
        0..(cfg.num_hidden_layers - 1),
        engine.model.layers,
        caches.layers,
        spec_tapes.layers
      ])
      |> Enum.reduce(
        {h0, [], [], spec_tapes.ple},
        fn {idx, lw, lstate, ltape}, {h, l_acc, t_acc, ple_t_acc} ->
          {h, ple_t_acc} =
            case Map.fetch(engine.model.ple, idx) do
              {:ok, ple_entry} ->
                {pc, ph} = Map.fetch!(caches.ple, idx)
                ple_fn = Map.fetch!(sp.ple_ver_fns, idx)
                pci_buf = Map.fetch!(ple_t_acc, idx)

                {h_p, pci_n} =
                  if ple_entry_offloaded?(ple_entry) do
                    emb =
                      gather_ple_emb_tree_cpu(
                        cfg,
                        ple_entry,
                        tokens_host,
                        parents_host,
                        ph,
                        ple_hist_cpu,
                        idx
                      )

                    ple_fn.(
                      Nx.donatable(h),
                      emb,
                      pc,
                      parents_gpu,
                      Nx.donatable(pci_buf),
                      ple_entry.weights
                    )
                  else
                    ple_fn.(
                      Nx.donatable(h),
                      ids_gpu,
                      pc,
                      ph,
                      parents_gpu,
                      Nx.donatable(pci_buf),
                      ple_entry.weights
                    )
                  end

                {h_p, Map.put(ple_t_acc, idx, pci_n)}

              :error ->
                {h, ple_t_acc}
            end

          case {lstate, ltape} do
            {{:linear, cs, rs}, {:linear, ci_b, dt_b, kt_b, gt_b}} ->
              {h_n, ci_n, dt_n, kt_n, gt_n} =
                sp.dn_ver_fn.(
                  Nx.donatable(h),
                  cs,
                  rs,
                  parents_gpu,
                  Nx.donatable(ci_b),
                  Nx.donatable(dt_b),
                  Nx.donatable(kt_b),
                  Nx.donatable(gt_b),
                  lw
                )

              {h_n, [{:linear, cs, rs} | l_acc], [{:linear, ci_n, dt_n, kt_n, gt_n} | t_acc],
               ple_t_acc}

            {{:attn, kc, vc, rk, bk}, {:attn, rk_b}} ->
              {h_n, kc_n, vc_n, rkn} =
                sp.qsa_ver_fn.(
                  Nx.donatable(h),
                  Nx.donatable(kc),
                  Nx.donatable(vc),
                  pos_and_depths_gpu,
                  tree_mask_gpu,
                  Nx.donatable(rk_b),
                  lw
                )

              {h_n, [{:attn, kc_n, vc_n, rk, bk} | l_acc], [{:attn, rkn} | t_acc], ple_t_acc}
          end
        end
      )

    new_caches = %{caches | layers: Enum.reverse(new_layers_rev)}

    new_tapes = %{
      spec_tapes
      | h_buf: h_final,
        layers: Enum.reverse(new_tapes_rev),
        ple: new_ple_tapes
    }

    {h_final, new_caches, new_tapes}
  end

  @doc false
  def run_commit_layers(
        engine,
        sp,
        ids_gpu,
        pos_and_depths_gpu,
        path_with_len_gpu,
        caches,
        spec_tapes,
        accepted_tokens_host
      ) do
    cfg = engine.model.config

    {new_layers_rev, new_ple, new_ple_hist_cpu} =
      Enum.zip([
        0..(cfg.num_hidden_layers - 1),
        engine.model.layers,
        caches.layers,
        spec_tapes.layers
      ])
      |> Enum.reduce(
        {[], caches.ple, Map.get(caches, :ple_hist_cpu, %{})},
        fn {idx, lw, lstate, ltape}, {l_acc, ple_acc, ple_hist_acc} ->
          {ple_acc, ple_hist_acc} =
            case Map.fetch(engine.model.ple, idx) do
              {:ok, ple_entry} ->
                {pc, ph} = Map.fetch!(ple_acc, idx)
                pci = Map.fetch!(spec_tapes.ple, idx)

                if ple_entry_offloaded?(ple_entry) do
                  pc_n = sp.ple_commit_offload_fn.(pci, Nx.donatable(pc), path_with_len_gpu)
                  ph_key = ple_hist_key(ph)

                  {p2, p1} =
                    case Map.get(ple_hist_acc, idx) do
                      {^ph_key, pair} ->
                        pair

                      _ ->
                        [hp2, hp1] = read_tensor_flat_list_unpinned!(ph)
                        {hp2, hp1}
                    end

                  next_pair =
                    Enum.reduce(accepted_tokens_host, {p2, p1}, fn tok, {_old2, old1} ->
                      {old1, tok}
                    end)

                  {Map.put(ple_acc, idx, {pc_n, ph}),
                   Map.put(ple_hist_acc, idx, {ph_key, next_pair})}
                else
                  {pc_n, ph_n} =
                    sp.ple_commit_fn.(
                      pci,
                      Nx.donatable(pc),
                      ids_gpu,
                      Nx.donatable(ph),
                      path_with_len_gpu
                    )

                  {Map.put(ple_acc, idx, {pc_n, ph_n}), ple_hist_acc}
                end

              :error ->
                {ple_acc, ple_hist_acc}
            end

          case {lstate, ltape} do
            {{:linear, cs, rs}, {:linear, ci, dt, kt, gt}} ->
              {cs_n, rs_n} =
                sp.dn_commit_fn.(
                  ci,
                  Nx.donatable(cs),
                  kt,
                  dt,
                  gt,
                  path_with_len_gpu,
                  Nx.donatable(rs)
                )

              {[{:linear, cs_n, rs_n} | l_acc], ple_acc, ple_hist_acc}

            {{:attn, kc, vc, rk, bk}, {:attn, rkn}} ->
              {_attn_hc, {_qkv, _qn, _kn, _iqn, idx_k_norm, _op}, _mhc, _mw} = lw

              {kc_n, vc_n, rk_n, bk_n} =
                sp.qsa_commit_fn.(
                  Nx.donatable(kc),
                  Nx.donatable(vc),
                  Nx.donatable(rk),
                  Nx.donatable(bk),
                  rkn,
                  pos_and_depths_gpu,
                  path_with_len_gpu,
                  idx_k_norm
                )

              {[{:attn, kc_n, vc_n, rk_n, bk_n} | l_acc], ple_acc, ple_hist_acc}
          end
        end
      )

    %{
      caches
      | layers: Enum.reverse(new_layers_rev),
        ple: new_ple,
        ple_hist_cpu: new_ple_hist_cpu
    }
  end

  @doc """
  Launches batched GPU tree verification asynchronously (without syncing) for `tree`
  starting at `pos_int`, returning a pending handle that can be completed with
  `await_speculative_verify/1` and committed via `commit_speculative_verify/3`.
  """
  def launch_speculative_verify(engine, %VerifyTree{} = tree, pos_int, caches, spec_tapes) do
    m = spec_tapes.m
    cfg = engine.model.config

    if tree.size > m do
      raise ArgumentError,
            "VerifyTree size #{tree.size} exceeds compiled speculative node count #{m}"
    end

    if pos_int < 0 or pos_int + m > caches.max_seq or pos_int + m > cfg.indexer_budget do
      raise ArgumentError,
            "speculative verify range [#{pos_int}, #{pos_int + m}) exceeds max_seq=#{caches.max_seq} or indexer_budget=#{cfg.indexer_budget}"
    end

    {sp, engine} = ensure_speculative_compiled(engine, m)
    backend = {DarkFlameMaster.Backend, device: :gpu, device_id: Map.get(engine, :device_id, 0)}

    {tokens_m, parents_m, depths_m, masks_m} = pad_tree_for_m(tree, m)

    ids_gpu = Nx.tensor([tokens_m], type: :s64) |> Nx.backend_transfer(backend)
    parents_gpu = Nx.tensor(parents_m, type: :s32) |> Nx.backend_transfer(backend)

    pos_and_depths_gpu =
      Nx.tensor([pos_int | depths_m], type: :s32) |> Nx.backend_transfer(backend)

    tree_mask_gpu = Nx.tensor(masks_m, type: :u32) |> Nx.backend_transfer(backend)

    caches =
      if Map.get(engine.model, :ple_offload, false),
        do: ensure_ple_hist_cpu_seeded(caches, engine.model.ple),
        else: caches

    {:ok, mv0} = GPU.memory_info()
    h0 = sp.embed_ver_fn.(ids_gpu, Nx.donatable(spec_tapes.h_buf), engine.model.embed)

    {h_final, caches_ver, tapes_ver} =
      run_verify_layers(
        engine,
        sp,
        h0,
        ids_gpu,
        parents_gpu,
        pos_and_depths_gpu,
        tree_mask_gpu,
        caches,
        spec_tapes,
        tokens_m,
        parents_m
      )

    target_toks_gpu =
      sp.lm_ver_fn.(
        h_final,
        Nx.donatable(tapes_ver.target_toks_buf),
        engine.model.final_hc,
        engine.model.lm_head
      )

    # Defer mv1 read to await_speculative_verify/1 so launch_speculative_verify/5
    # does not serialize behind stream 0 before Part 2 draft-ahead executes.
    %{
      engine: engine,
      sp: sp,
      backend: backend,
      tree: tree,
      m: m,
      pos_int: pos_int,
      ids_gpu: ids_gpu,
      pos_and_depths_gpu: pos_and_depths_gpu,
      caches_ver: caches_ver,
      tapes_ver: tapes_ver,
      target_toks_gpu: target_toks_gpu,
      mv0_alloc_seq: mv0.alloc_seq
    }
  end

  @doc """
  Reads target next-token predictions from an in-flight `launch_speculative_verify/5`
  handle.
  """
  def await_speculative_verify(%{target_toks_gpu: target_toks_gpu, tree: tree} = pending) do
    target_next_tokens = read_tensor_flat_list_unpinned!(target_toks_gpu)
    {:ok, mv1} = GPU.memory_info()

    %{
      next_tokens: Enum.take(target_next_tokens, tree.size),
      alloc_delta: mv1.alloc_seq - pending.mv0_alloc_seq
    }
  end

  @doc """
  Commits `accept_path` in place across all Qwen4 KV, GDN, conv1d, and PLE states
  from a completed `launch_speculative_verify/5` handle.
  """
  def commit_speculative_verify(pending, accept_path, accepted_tokens_host) do
    accept_len = length(accept_path)
    padded_path = accept_path ++ List.duplicate(0, pending.m - accept_len)

    path_with_len_gpu =
      Nx.tensor([accept_len | padded_path], type: :s32) |> Nx.backend_transfer(pending.backend)

    {:ok, mc0} = GPU.memory_info()

    caches_committed =
      run_commit_layers(
        pending.engine,
        pending.sp,
        pending.ids_gpu,
        pending.pos_and_depths_gpu,
        path_with_len_gpu,
        pending.caches_ver,
        pending.tapes_ver,
        accepted_tokens_host
      )

    {:ok, mc1} = GPU.memory_info()
    commit_alloc_delta = mc1.alloc_seq - mc0.alloc_seq

    tapes_next = %{pending.tapes_ver | target_toks_buf: pending.target_toks_gpu}

    caches_next =
      Map.merge(caches_committed, %{
        pos: pending.pos_int + accept_len,
        max_seq: pending.engine.max_seq
      })

    {caches_next, tapes_next, pending.engine, commit_alloc_delta}
  end

  @doc """
  Executes one end-to-end speculative tree verify + lossless greedy accept + zero-copy
  commit step on `tree` starting at `pos_int`.
  """
  def run_speculative_step(engine, %VerifyTree{} = tree, pos_int, caches, spec_tapes) do
    pending = launch_speculative_verify(engine, tree, pos_int, caches, spec_tapes)

    %{next_tokens: next_tokens, alloc_delta: verify_alloc_delta} =
      await_speculative_verify(pending)

    greedy = Speculative.verify_greedy(tree, next_tokens)
    accepted_tokens_host = VerifyTree.path_tokens(tree, greedy.accept_path)

    {caches_next, tapes_next, engine_next, commit_alloc_delta} =
      commit_speculative_verify(pending, greedy.accept_path, accepted_tokens_host)

    {greedy, caches_next, tapes_next, engine_next, verify_alloc_delta + commit_alloc_delta}
  end

  ## Prefill, Decode, Teacher-Forced Probes & Generation

  @doc """
  Runs one-shot prefill for `prompt_ids` starting at `pos_offset` (default `0`).
  Returns `{first_tok_gpu, updated_caches, updated_engine}` after `GPU.sync/0`.
  """
  def run_prefill(engine, prompt_ids, caches, opts \\ []) when is_list(prompt_ids) do
    seq = length(prompt_ids)
    pos_offset = Keyword.get(opts, :pos_offset, 0)
    sync? = Keyword.get(opts, :sync, true)
    prune_last? = Keyword.get(opts, :prune_last_layer?, true)
    skip_lm_head? = Keyword.get(opts, :skip_lm_head?, false)
    cfg = engine.model.config

    if not is_integer(pos_offset) or pos_offset < 0 or seq < 1 or
         pos_offset + seq > engine.max_seq do
      raise ArgumentError,
            "invalid prefill range pos_offset=#{inspect(pos_offset)}, seq=#{seq} for max_seq=#{engine.max_seq}"
    end

    last_idx = cfg.num_hidden_layers - 1
    validate_prompt_ids!(prompt_ids, cfg.vocab_size)

    unless Keyword.get(opts, :skip_cache_validation?, false) do
      validate_caches!(
        caches,
        cfg,
        engine.max_seq,
        engine.model.ple,
        pos_offset,
        engine_cache_val_opts(engine)
      )
    end

    sparse? = pos_offset + seq > cfg.indexer_budget

    {pf, engine} =
      ensure_prefill_compiled(engine, seq, sparse?, prune_last_layer?: prune_last?)

    backend = {DarkFlameMaster.Backend, device: :gpu, device_id: Map.get(engine, :device_id, 0)}

    ids_gpu = Nx.tensor([prompt_ids], type: :s64) |> Nx.backend_transfer(backend)
    pos_gpu = Nx.tensor(pos_offset, type: :s64) |> Nx.backend_transfer(backend)

    h0 = pf.embed_fn.(ids_gpu, engine.model.embed)

    {h_final, new_layers_rev, new_ple, new_ple_hist_cpu} =
      Enum.zip([0..last_idx, engine.model.layers, caches.layers])
      |> Enum.reduce(
        {h0, [], caches.ple, Map.get(caches, :ple_hist_cpu, %{})},
        fn {idx, lw, lstate}, {h, acc, ple_acc, ple_hist_acc} ->
          {h, ple_acc, ple_hist_acc} =
            case Map.fetch(engine.model.ple, idx) do
              {:ok, ple_entry} ->
                {pc, ph} = Map.fetch!(ple_acc, idx)
                ple_fn = Map.fetch!(pf.ple_fns, idx)

                if ple_entry_offloaded?(ple_entry) do
                  {emb, ple_hist_next} =
                    gather_ple_emb_cpu(
                      cfg,
                      ple_entry,
                      prompt_ids,
                      ids_gpu,
                      ph,
                      ple_hist_acc,
                      idx
                    )

                  {h_p, pc_n} =
                    ple_fn.(
                      Nx.donatable(h),
                      emb,
                      Nx.donatable(pc),
                      ple_entry.weights
                    )

                  {h_p, Map.put(ple_acc, idx, {pc_n, ph}), ple_hist_next}
                else
                  {h_p, pc_n, ph_n} =
                    ple_fn.(
                      Nx.donatable(h),
                      ids_gpu,
                      Nx.donatable(pc),
                      Nx.donatable(ph),
                      ple_entry.weights
                    )

                  {h_p, Map.put(ple_acc, idx, {pc_n, ph_n}), ple_hist_acc}
                end

              :error ->
                {h, ple_acc, ple_hist_acc}
            end

          prune_this_layer? = pf.prune_last? and idx == last_idx

          case lstate do
            {:linear, cs, rs} ->
              {h_n, cs_n, rs_n} =
                if prune_this_layer? do
                  pf.last_dn_fn.(h, Nx.donatable(cs), Nx.donatable(rs), lw)
                else
                  pf.dn_fn.(Nx.donatable(h), Nx.donatable(cs), Nx.donatable(rs), lw)
                end

              {h_n, [{:linear, cs_n, rs_n} | acc], ple_acc, ple_hist_acc}

            {:attn, kc, vc, rk, bk} ->
              {h_n, kc_n, vc_n, rk_n, bk_n} =
                if prune_this_layer? do
                  pf.last_qsa_fn.(
                    h,
                    Nx.donatable(kc),
                    Nx.donatable(vc),
                    Nx.donatable(rk),
                    Nx.donatable(bk),
                    pos_gpu,
                    lw
                  )
                else
                  pf.qsa_fn.(
                    Nx.donatable(h),
                    Nx.donatable(kc),
                    Nx.donatable(vc),
                    Nx.donatable(rk),
                    Nx.donatable(bk),
                    pos_gpu,
                    lw
                  )
                end

              {h_n, [{:attn, kc_n, vc_n, rk_n, bk_n} | acc], ple_acc, ple_hist_acc}
          end
        end
      )

    tok =
      if skip_lm_head?,
        do: nil,
        else: pf.lm_fn.(h_final, engine.model.final_hc, engine.model.lm_head)

    if sync?, do: :ok = GPU.sync()

    {tok,
     %{
       layers: Enum.reverse(new_layers_rev),
       ple: new_ple,
       ple_hist_cpu: new_ple_hist_cpu,
       pos: pos_offset + seq,
       max_seq: engine.max_seq
     }, engine}
  end

  @doc """
  Runs teacher-forced prefill and captures layer activations (`embed`, `layer_0`, `after_ple`,
  `layer_1`, `layer_2`, `layer_3`, `layer_39`, `final_mixed`, `logits`) for numerical parity
  auditing against `mlx-lm`.
  """
  def run_teacher_forced_probes(engine, prompt_ids, opts \\ [])
      when is_list(prompt_ids) and is_list(opts) do
    seq = length(prompt_ids)
    prune_last? = Keyword.get(opts, :prune_last_layer?, true)

    if seq < 1 or seq > engine.max_seq do
      raise ArgumentError,
            "teacher-forced probe length #{seq} out of bounds for max_seq=#{engine.max_seq}"
    end

    cfg = engine.model.config
    last_idx = cfg.num_hidden_layers - 1
    validate_prompt_ids!(prompt_ids, cfg.vocab_size)
    caches = init_caches(cfg, engine.max_seq)
    sparse? = seq > cfg.indexer_budget

    {pf, engine} =
      ensure_prefill_compiled(engine, seq, sparse?, prune_last_layer?: prune_last?)

    backend = {DarkFlameMaster.Backend, device: :gpu}

    ids_gpu = Nx.tensor([prompt_ids], type: :s64) |> Nx.backend_transfer(backend)
    pos_gpu = Nx.tensor(0, type: :s64) |> Nx.backend_transfer(backend)

    h0 = pf.embed_fn.(ids_gpu, engine.model.embed)
    :ok = GPU.sync()
    embed_probe = probe_last_slice(h0, cfg.hidden_size)

    {h_final, _layers_rev, _ple, _ple_hist_cpu, probes} =
      Enum.zip([0..last_idx, engine.model.layers, caches.layers])
      |> Enum.reduce(
        {h0, [], caches.ple, Map.get(caches, :ple_hist_cpu, %{}), %{"embed" => embed_probe}},
        fn {idx, lw, lstate}, {h, acc, ple_acc, ple_hist_acc, p_acc} ->
          {h, ple_acc, ple_hist_acc, p_acc} =
            case Map.fetch(engine.model.ple, idx) do
              {:ok, ple_entry} ->
                {pc, ph} = Map.fetch!(ple_acc, idx)
                ple_fn = Map.fetch!(pf.ple_fns, idx)

                {h_p, ple_acc_next, ple_hist_next} =
                  if ple_entry_offloaded?(ple_entry) do
                    {emb, ph_cpu_n} =
                      gather_ple_emb_cpu(
                        cfg,
                        ple_entry,
                        prompt_ids,
                        ids_gpu,
                        ph,
                        ple_hist_acc,
                        idx
                      )

                    {hp, pc_n} =
                      ple_fn.(
                        Nx.donatable(h),
                        emb,
                        Nx.donatable(pc),
                        ple_entry.weights
                      )

                    {hp, Map.put(ple_acc, idx, {pc_n, ph}), ph_cpu_n}
                  else
                    {hp, pc_n, ph_n} =
                      ple_fn.(
                        Nx.donatable(h),
                        ids_gpu,
                        Nx.donatable(pc),
                        Nx.donatable(ph),
                        ple_entry.weights
                      )

                    {hp, Map.put(ple_acc, idx, {pc_n, ph_n}), ple_hist_acc}
                  end

                :ok = GPU.sync()

                {h_p, ple_acc_next, ple_hist_next,
                 Map.put(p_acc, "after_ple", probe_last_slice(h_p, cfg.hc_dim))}

              :error ->
                {h, ple_acc, ple_hist_acc, p_acc}
            end

          prune_this_layer? = pf.prune_last? and idx == last_idx

          {h_n, st_n} =
            case lstate do
              {:linear, cs, rs} ->
                {hn, csn, rsn} =
                  if prune_this_layer? do
                    pf.last_dn_fn.(h, Nx.donatable(cs), Nx.donatable(rs), lw)
                  else
                    pf.dn_fn.(Nx.donatable(h), Nx.donatable(cs), Nx.donatable(rs), lw)
                  end

                {hn, {:linear, csn, rsn}}

              {:attn, kc, vc, rk, bk} ->
                {hn, kcn, vcn, rkn, bkn} =
                  if prune_this_layer? do
                    pf.last_qsa_fn.(
                      h,
                      Nx.donatable(kc),
                      Nx.donatable(vc),
                      Nx.donatable(rk),
                      Nx.donatable(bk),
                      pos_gpu,
                      lw
                    )
                  else
                    pf.qsa_fn.(
                      Nx.donatable(h),
                      Nx.donatable(kc),
                      Nx.donatable(vc),
                      Nx.donatable(rk),
                      Nx.donatable(bk),
                      pos_gpu,
                      lw
                    )
                  end

                {hn, {:attn, kcn, vcn, rkn, bkn}}
            end

          p_acc =
            if idx in [0, 1, 2, 3, last_idx] do
              :ok = GPU.sync()
              Map.put(p_acc, "layer_#{idx}", probe_last_slice(h_n, cfg.hc_dim))
            else
              p_acc
            end

          {h_n, [st_n | acc], ple_acc, ple_hist_acc, p_acc}
        end
      )

    {mixed_final, logits} = pf.logits_fn.(h_final, engine.model.final_hc, engine.model.lm_head)
    :ok = GPU.sync()

    logits_host = logits |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.as_type(:f32)
    {top_vals, top_ids} = Nx.top_k(logits_host, k: 5)
    vals_list = Nx.to_flat_list(top_vals)
    ids_list = Nx.to_flat_list(top_ids)

    probes =
      probes
      |> Map.put("final_mixed", probe_last_slice(mixed_final, cfg.hidden_size))
      |> Map.put("final_logits_top5", %{
        ids: ids_list,
        vals: vals_list,
        margin: Enum.at(vals_list, 0) - Enum.at(vals_list, 1)
      })

    {probes, engine}
  end

  defp probe_last_slice(t, width) do
    {_b, seq, _d} = t.shape

    last =
      t
      |> Nx.backend_copy(Nx.BinaryBackend)
      |> Nx.slice([0, seq - 1, 0], [1, 1, width])
      |> Nx.reshape({width})
      |> Nx.as_type(:f32)
      |> Nx.to_flat_list()

    l2 =
      Enum.reduce_while(last, 0.0, fn
        x, acc when is_number(x) -> {:cont, acc + x * x}
        _, _acc -> {:halt, :non_finite}
      end)
      |> case do
        :non_finite -> :non_finite
        sum_sq -> :math.sqrt(sum_sq)
      end

    %{last_first16: Enum.take(last, 16), last_l2: l2}
  end

  @doc """
  Runs a single autoregressive decode step (`T = 1`) for scalar `:s64` GPU tensor `token_gpu`
  at integer position `pos_int` (with pre-uploaded scalar `:s64` GPU tensor `pos_gpu`).

  Automatically selects dense causal QSA for `pos_int < indexer_budget` (`kv_len <= 2048`)
  and sparse block-indexed QSA for `pos_int >= indexer_budget` (`kv_len > 2048`).
  """
  def run_decode_step(engine, token_gpu, pos_gpu, pos_int, caches) do
    do_run_decode_step(engine, token_gpu, pos_gpu, pos_int, caches, true, nil)
  end

  @doc false
  def run_decode_step_unchecked(engine, token_gpu, pos_gpu, pos_int, caches) do
    do_run_decode_step(engine, token_gpu, pos_gpu, pos_int, caches, false, nil)
  end

  defp ensure_ple_hist_cpu_seeded(caches, ple_map) do
    ple_hist_cpu = Map.get(caches, :ple_hist_cpu, %{})

    seeded =
      Enum.reduce(ple_map, ple_hist_cpu, fn {layer_idx, ple_entry}, acc ->
        if ple_entry_offloaded?(ple_entry) do
          {_pc, ph} = Map.fetch!(caches.ple, layer_idx)
          ph_key = ple_hist_key(ph)

          case Map.get(acc, layer_idx) do
            {^ph_key, _pair} ->
              acc

            _ ->
              [p2, p1] = read_tensor_flat_list_unpinned!(ph)
              Map.put(acc, layer_idx, {ph_key, {p2, p1}})
          end
        else
          acc
        end
      end)

    Map.put(caches, :ple_hist_cpu, seeded)
  end

  defp do_run_decode_step(
         engine,
         token_gpu,
         pos_gpu,
         pos_int,
         caches,
         check_caller_inputs?,
         ids_host
       ) do
    if not is_integer(pos_int) or pos_int < 0 or pos_int >= engine.max_seq do
      raise ArgumentError,
            "decode position #{inspect(pos_int)} out of bounds for max_seq=#{engine.max_seq}"
    end

    cfg = engine.model.config

    val_opts =
      engine_cache_val_opts(engine)
      |> Keyword.put(:check_ple_hist?, check_caller_inputs?)
      |> Keyword.put(:check_metal4_owned?, check_caller_inputs?)

    validate_caches!(caches, cfg, engine.max_seq, engine.model.ple, pos_int, val_opts)

    validate_pos_gpu!(
      pos_gpu,
      val_opts,
      if(check_caller_inputs?, do: pos_int, else: nil)
    )

    validate_token_gpu!(token_gpu, cfg.vocab_size, val_opts, check_caller_inputs?)
    sparse? = pos_int >= cfg.indexer_budget
    ids_gpu = Nx.reshape(token_gpu, {1, 1})

    {ids_host, caches} =
      if Map.get(engine.model, :ple_offload, false) do
        resolved_ids =
          if is_list(ids_host), do: ids_host, else: read_tensor_flat_list_unpinned!(token_gpu)

        {resolved_ids, ensure_ple_hist_cpu_seeded(caches, engine.model.ple)}
      else
        {ids_host, caches}
      end

    h0 = engine.embed_dec_fn.(ids_gpu, engine.model.embed)

    {h_final, new_caches} =
      do_run_decode_layers(engine, h0, ids_gpu, pos_gpu, sparse?, caches, false, ids_host)

    next_tok = engine.lm_dec_fn.(h_final, engine.model.final_hc, engine.model.lm_head)
    {next_tok, Map.merge(new_caches, %{pos: pos_int + 1, max_seq: engine.max_seq})}
  end

  defp validate_token_gpu!(
         %Nx.Tensor{shape: shape, type: {:s, 64}, names: names, vectorized_axes: [], data: data} =
           token_gpu,
         vocab_size,
         opts,
         check_value?
       )
       when shape in [{}, {1}, {1, 1}] do
    expected_names = List.duplicate(nil, tuple_size(shape))

    if names != expected_names do
      raise ArgumentError,
            "token_gpu names mismatch: expected #{inspect(expected_names)}, got #{inspect(names)}"
    end

    if not is_integer(vocab_size) or vocab_size < 1 do
      raise ArgumentError, "invalid vocab_size #{inspect(vocab_size)}"
    end

    expected_device_id = Keyword.get(opts, :device_id, 0)
    require_gpu? = Keyword.get(opts, :require_gpu?, false)

    case data do
      %Backend{device: :gpu, device_id: ^expected_device_id, ref: ref} ->
        validate_gpu_ref_live!(ref, "token_gpu")

        if check_value? do
          _ = validate_gpu_ref_ptr!(ref, 8, "token_gpu", %{})
          validate_gpu_refs_metal4_owned!([ref], expected_device_id)
          tok = token_gpu |> Nx.squeeze() |> Nx.to_number()
          validate_token_id_range!(tok, vocab_size)
        end

      %Backend{device: :gpu, device_id: other_id} ->
        raise ArgumentError,
              "token_gpu is on GPU device #{other_id}, expected GPU device #{expected_device_id}"

      %Backend{device: :cpu} when not require_gpu? ->
        tok = token_gpu |> Nx.squeeze() |> Nx.to_number()
        validate_token_id_range!(tok, vocab_size)

      %Nx.BinaryBackend{} when not require_gpu? ->
        tok = token_gpu |> Nx.squeeze() |> Nx.to_number()
        validate_token_id_range!(tok, vocab_size)

      %Nx.TemplateBackend{} ->
        raise ArgumentError, "token_gpu cannot be an unmaterialized Nx.TemplateBackend tensor"

      other ->
        raise ArgumentError,
              "token_gpu must reside on GPU device #{expected_device_id}, got backend #{inspect(other)}"
    end

    :ok
  end

  defp validate_token_gpu!(other, _vocab_size, _opts, _check_value?) do
    raise ArgumentError,
          "token_gpu must be a scalar {}, {1}, or {1, 1} :s64 tensor, got #{inspect(other)}"
  end

  defp validate_token_id_range!(tok, vocab_size) do
    unless is_integer(tok) and tok >= 0 and tok < vocab_size do
      raise ArgumentError,
            "decode token id #{inspect(tok)} out of bounds for vocab_size=#{vocab_size}"
    end
  end

  @doc false
  def run_decode_layers(engine, h0, ids_gpu, pos_gpu, sparse?, caches, ids_host \\ nil) do
    do_run_decode_layers(engine, h0, ids_gpu, pos_gpu, sparse?, caches, true, ids_host)
  end

  defp do_run_decode_layers(engine, h0, ids_gpu, pos_gpu, sparse?, caches, validate?, ids_host) do
    if validate? do
      val_opts = engine_cache_val_opts(engine)

      validate_caches_structure!(
        caches,
        engine.model.config,
        engine.max_seq,
        engine.model.ple,
        val_opts
      )

      if Keyword.get(val_opts, :require_gpu?, false) do
        validate_pos_gpu!(pos_gpu, val_opts)
      end
    end

    ids_host =
      if ids_host == nil and Map.get(engine.model, :ple_offload, false) do
        read_tensor_flat_list_unpinned!(ids_gpu)
      else
        ids_host
      end

    if engine.block_layers == 4 do
      do_run_decode_block4(engine, h0, ids_gpu, pos_gpu, sparse?, caches, false, ids_host)
    else
      run_decode_1layer(engine, h0, ids_gpu, pos_gpu, sparse?, caches, ids_host)
    end
  end

  defp run_decode_1layer(engine, h0, ids_gpu, pos_gpu, sparse?, caches, ids_host) do
    cfg = engine.model.config
    qsa_fn = if sparse?, do: engine.qsa_dec_sparse_fn, else: engine.qsa_dec_dense_fn
    has_attn? = Enum.any?(caches.layers, &match?({:attn, _, _, _, _}, &1))
    has_linear? = Enum.any?(caches.layers, &match?({:linear, _, _}, &1))

    if has_attn? and qsa_fn == nil do
      raise ArgumentError,
            if(sparse?,
              do:
                "sparse decode requested at kv_len > #{cfg.indexer_budget} but engine was compiled with compile_sparse: false",
              else: "missing compiled QSA decode template"
            )
    end

    if has_linear? and engine.dn_dec_fn == nil do
      raise ArgumentError, "missing compiled linear attention decode template"
    end

    {h_final, layers_rev, new_ple, new_ple_hist_cpu} =
      Enum.zip([0..(cfg.num_hidden_layers - 1), engine.model.layers, caches.layers])
      |> Enum.reduce(
        {h0, [], caches.ple, Map.get(caches, :ple_hist_cpu, %{})},
        fn {idx, lw, lstate}, {h, acc, ple_acc, ple_hist_acc} ->
          {h, ple_acc, ple_hist_acc} =
            case Map.fetch(engine.model.ple, idx) do
              {:ok, ple_entry} ->
                {pc, ph} = Map.fetch!(ple_acc, idx)
                ple_fn = Map.fetch!(engine.ple_dec_fns, idx)

                if ple_entry_offloaded?(ple_entry) do
                  {emb, ple_hist_next} =
                    gather_ple_emb_cpu(
                      cfg,
                      ple_entry,
                      ids_host,
                      ids_gpu,
                      ph,
                      ple_hist_acc,
                      idx
                    )

                  {h_p, pc_n} =
                    ple_fn.(
                      Nx.donatable(h),
                      emb,
                      Nx.donatable(pc),
                      ple_entry.weights
                    )

                  {h_p, Map.put(ple_acc, idx, {pc_n, ph}), ple_hist_next}
                else
                  {h_p, pc_n, ph_n} =
                    ple_fn.(
                      Nx.donatable(h),
                      ids_gpu,
                      Nx.donatable(pc),
                      Nx.donatable(ph),
                      ple_entry.weights
                    )

                  {h_p, Map.put(ple_acc, idx, {pc_n, ph_n}), ple_hist_acc}
                end

              :error ->
                {h, ple_acc, ple_hist_acc}
            end

          case lstate do
            {:linear, cs, rs} ->
              {h_n, cs_n, rs_n} =
                engine.dn_dec_fn.(Nx.donatable(h), Nx.donatable(cs), Nx.donatable(rs), lw)

              {h_n, [{:linear, cs_n, rs_n} | acc], ple_acc, ple_hist_acc}

            {:attn, kc, vc, rk, bk} ->
              {h_n, kc_n, vc_n, rk_n, bk_n} =
                qsa_fn.(
                  Nx.donatable(h),
                  Nx.donatable(kc),
                  Nx.donatable(vc),
                  Nx.donatable(rk),
                  Nx.donatable(bk),
                  pos_gpu,
                  lw
                )

              {h_n, [{:attn, kc_n, vc_n, rk_n, bk_n} | acc], ple_acc, ple_hist_acc}
          end
        end
      )

    {h_final,
     Map.merge(Map.take(caches, [:pos, :max_seq]), %{
       layers: Enum.reverse(layers_rev),
       ple: new_ple,
       ple_hist_cpu: new_ple_hist_cpu
     })}
  end

  @doc false
  def build_block4_schedule(model) do
    cfg = model.config
    ple_map = Map.get(model, :ple, %{})

    Enum.zip([0..(cfg.num_hidden_layers - 1)//1, cfg.layer_types, model.layers])
    |> Enum.chunk_every(4)
    |> Enum.map(fn chunk ->
      types = Enum.map(chunk, &elem(&1, 1))
      ple_ids = for {idx, _, _} <- chunk, Map.has_key?(ple_map, idx), do: idx

      case {chunk, types, ple_ids} do
        {[{_, _, w0}, {_, _, w1}, {_, _, w2}, {_, _, w3}],
         [:linear_attention, :linear_attention, :linear_attention, :full_attention], []} ->
          {:regular4, {w0, w1, w2, w3}}

        {[{_, _, w0}, {i1, _, w1}, {_, _, w2}, {_, _, w3}],
         [:linear_attention, :linear_attention, :linear_attention, :full_attention], [i1]} ->
          {:ple1_4, i1, {w0, Map.fetch!(ple_map, i1).weights, w1, w2, w3}}

        _ ->
          {:per_layer, Enum.map(chunk, fn {idx, _lt, lw} -> {idx, lw} end)}
      end
    end)
  end

  @doc false
  def run_decode_block4(engine, h0, ids_gpu, pos_gpu, sparse?, caches, ids_host \\ nil) do
    do_run_decode_block4(engine, h0, ids_gpu, pos_gpu, sparse?, caches, true, ids_host)
  end

  defp do_run_decode_block4(engine, h0, ids_gpu, pos_gpu, sparse?, caches, validate?, ids_host) do
    cfg = engine.model.config

    if validate? do
      val_opts = engine_cache_val_opts(engine)

      validate_caches_structure!(
        caches,
        cfg,
        Map.get(engine, :max_seq),
        engine.model.ple,
        val_opts
      )

      if Keyword.get(val_opts, :require_gpu?, false) do
        validate_pos_gpu!(pos_gpu, val_opts)
      end
    end

    ids_host =
      if ids_host == nil and Map.get(engine.model, :ple_offload, false) do
        read_tensor_flat_list_unpinned!(ids_gpu)
      else
        ids_host
      end

    r4_fn = if sparse?, do: engine.regular4_sparse_fn, else: engine.regular4_dense_fn
    f4_map = if sparse?, do: engine.ple1_block4_sparse_fns, else: engine.ple1_block4_dense_fns
    qsa_fn = if sparse?, do: engine.qsa_dec_sparse_fn, else: engine.qsa_dec_dense_fn
    state_chunks = Enum.chunk_every(caches.layers, 4)

    validate_block4_templates!(engine, state_chunks, sparse?, r4_fn, f4_map, qsa_fn)

    {h_final, layers_rev, new_ple, new_ple_hist_cpu} =
      Enum.zip(engine.block4_schedule, state_chunks)
      |> Enum.reduce(
        {h0, [], caches.ple, Map.get(caches, :ple_hist_cpu, %{})},
        fn
          {{:ple1_4, ple_idx, w_grp},
           [
             {:linear, c0, r0},
             {:linear, c1, r1},
             {:linear, c2, r2},
             {:attn, k3, v3, rk3, bk3}
           ]},
          {h, acc, ple_acc, ple_hist_acc} ->
            f4_fn = Map.get(f4_map, ple_idx)

            if f4_fn == nil do
              raise ArgumentError,
                    "sparse decode requested at kv_len > #{cfg.indexer_budget} but engine was compiled with compile_sparse: false"
            end

            {pc, ph} = Map.fetch!(ple_acc, ple_idx)
            ple_entry = Map.fetch!(engine.model.ple, ple_idx)

            if ple_entry_offloaded?(ple_entry) do
              {emb, ple_hist_next} =
                gather_ple_emb_cpu(
                  cfg,
                  ple_entry,
                  ids_host,
                  ids_gpu,
                  ph,
                  ple_hist_acc,
                  ple_idx
                )

              f4_states_in =
                {Nx.donatable(c0), Nx.donatable(r0), Nx.donatable(pc), Nx.donatable(c1),
                 Nx.donatable(r1), Nx.donatable(c2), Nx.donatable(r2), Nx.donatable(k3),
                 Nx.donatable(v3), Nx.donatable(rk3), Nx.donatable(bk3)}

              {h_n, {c0n, r0n, pcn, c1n, r1n, c2n, r2n, k3n, v3n, rk3n, bk3n}} =
                f4_fn.(Nx.donatable(h), emb, f4_states_in, pos_gpu, w_grp)

              {h_n,
               [
                 {:attn, k3n, v3n, rk3n, bk3n},
                 {:linear, c2n, r2n},
                 {:linear, c1n, r1n},
                 {:linear, c0n, r0n}
                 | acc
               ], Map.put(ple_acc, ple_idx, {pcn, ph}), ple_hist_next}
            else
              f4_states_in =
                {Nx.donatable(c0), Nx.donatable(r0), Nx.donatable(pc), Nx.donatable(ph),
                 Nx.donatable(c1), Nx.donatable(r1), Nx.donatable(c2), Nx.donatable(r2),
                 Nx.donatable(k3), Nx.donatable(v3), Nx.donatable(rk3), Nx.donatable(bk3)}

              {h_n, {c0n, r0n, pcn, phn, c1n, r1n, c2n, r2n, k3n, v3n, rk3n, bk3n}} =
                f4_fn.(Nx.donatable(h), ids_gpu, f4_states_in, pos_gpu, w_grp)

              {h_n,
               [
                 {:attn, k3n, v3n, rk3n, bk3n},
                 {:linear, c2n, r2n},
                 {:linear, c1n, r1n},
                 {:linear, c0n, r0n}
                 | acc
               ], Map.put(ple_acc, ple_idx, {pcn, phn}), ple_hist_acc}
            end

          {{:regular4, w_grp},
           [
             {:linear, ca, ra},
             {:linear, cb, rb},
             {:linear, cc, rc},
             {:attn, ka, va, rka, bka}
           ]},
          {h, acc, ple_acc, ple_hist_acc} ->
            if r4_fn == nil do
              raise ArgumentError,
                    "sparse decode requested at kv_len > #{cfg.indexer_budget} but engine was compiled with compile_sparse: false"
            end

            st_in =
              {Nx.donatable(ca), Nx.donatable(ra), Nx.donatable(cb), Nx.donatable(rb),
               Nx.donatable(cc), Nx.donatable(rc), Nx.donatable(ka), Nx.donatable(va),
               Nx.donatable(rka), Nx.donatable(bka)}

            {h_n, {can, ran, cbn, rbn, ccn, rcn, kan, van, rkan, bkan}} =
              r4_fn.(Nx.donatable(h), st_in, pos_gpu, w_grp)

            {h_n,
             [
               {:attn, kan, van, rkan, bkan},
               {:linear, ccn, rcn},
               {:linear, cbn, rbn},
               {:linear, can, ran}
               | acc
             ], ple_acc, ple_hist_acc}

          {{:per_layer, layer_pairs}, chunk_states}, {h, acc, ple_acc, ple_hist_acc} ->
            Enum.zip(layer_pairs, chunk_states)
            |> Enum.reduce(
              {h, acc, ple_acc, ple_hist_acc},
              fn {{idx, lw}, lstate}, {h_i, acc_i, ple_i, ple_hist_i} ->
                {h_i, ple_i, ple_hist_i} =
                  case Map.fetch(engine.model.ple, idx) do
                    {:ok, ple_entry} ->
                      {pc, ph} = Map.fetch!(ple_i, idx)
                      ple_fn = Map.fetch!(engine.ple_dec_fns, idx)

                      if ple_entry_offloaded?(ple_entry) do
                        {emb, ple_hist_next} =
                          gather_ple_emb_cpu(
                            cfg,
                            ple_entry,
                            ids_host,
                            ids_gpu,
                            ph,
                            ple_hist_i,
                            idx
                          )

                        {h_p, pc_n} =
                          ple_fn.(
                            Nx.donatable(h_i),
                            emb,
                            Nx.donatable(pc),
                            ple_entry.weights
                          )

                        {h_p, Map.put(ple_i, idx, {pc_n, ph}), ple_hist_next}
                      else
                        {h_p, pc_n, ph_n} =
                          ple_fn.(
                            Nx.donatable(h_i),
                            ids_gpu,
                            Nx.donatable(pc),
                            Nx.donatable(ph),
                            ple_entry.weights
                          )

                        {h_p, Map.put(ple_i, idx, {pc_n, ph_n}), ple_hist_i}
                      end

                    :error ->
                      {h_i, ple_i, ple_hist_i}
                  end

                case lstate do
                  {:linear, cs, rs} ->
                    {h_n, cs_n, rs_n} =
                      engine.dn_dec_fn.(
                        Nx.donatable(h_i),
                        Nx.donatable(cs),
                        Nx.donatable(rs),
                        lw
                      )

                    {h_n, [{:linear, cs_n, rs_n} | acc_i], ple_i, ple_hist_i}

                  {:attn, kc, vc, rk, bk} ->
                    if qsa_fn == nil do
                      raise ArgumentError,
                            "sparse decode requested at kv_len > #{cfg.indexer_budget} but engine was compiled with compile_sparse: false"
                    end

                    {h_n, kc_n, vc_n, rk_n, bk_n} =
                      qsa_fn.(
                        Nx.donatable(h_i),
                        Nx.donatable(kc),
                        Nx.donatable(vc),
                        Nx.donatable(rk),
                        Nx.donatable(bk),
                        pos_gpu,
                        lw
                      )

                    {h_n, [{:attn, kc_n, vc_n, rk_n, bk_n} | acc_i], ple_i, ple_hist_i}
                end
              end
            )
        end
      )

    {h_final,
     Map.merge(Map.take(caches, [:pos, :max_seq]), %{
       layers: Enum.reverse(layers_rev),
       ple: new_ple,
       ple_hist_cpu: new_ple_hist_cpu
     })}
  end

  defp validate_decode_templates!(engine, caches, sparse?) do
    if engine.block_layers == 4 do
      r4_fn = if sparse?, do: engine.regular4_sparse_fn, else: engine.regular4_dense_fn
      f4_map = if sparse?, do: engine.ple1_block4_sparse_fns, else: engine.ple1_block4_dense_fns
      qsa_fn = if sparse?, do: engine.qsa_dec_sparse_fn, else: engine.qsa_dec_dense_fn
      state_chunks = Enum.chunk_every(caches.layers, 4)
      validate_block4_templates!(engine, state_chunks, sparse?, r4_fn, f4_map, qsa_fn)
    else
      qsa_fn = if sparse?, do: engine.qsa_dec_sparse_fn, else: engine.qsa_dec_dense_fn

      if qsa_fn == nil and Enum.any?(caches.layers, &match?({:attn, _, _, _, _}, &1)) do
        raise ArgumentError,
              if(sparse?,
                do:
                  "sparse decode requested at kv_len > #{engine.model.config.indexer_budget} but engine was compiled with compile_sparse: false",
                else: "missing compiled QSA decode template"
              )
      end

      if engine.dn_dec_fn == nil and Enum.any?(caches.layers, &match?({:linear, _, _}, &1)) do
        raise ArgumentError, "missing compiled linear attention decode template"
      end

      Enum.each(engine.model.ple, fn {idx, _} ->
        if Map.get(engine.ple_dec_fns, idx) == nil do
          raise ArgumentError, "missing compiled PLE decode template for layer #{idx}"
        end
      end)
    end
  end

  defp validate_block4_templates!(engine, state_chunks, sparse?, r4_fn, f4_map, qsa_fn) do
    sparse_msg =
      "sparse decode requested at kv_len > #{engine.model.config.indexer_budget} but engine was compiled with compile_sparse: false"

    Enum.zip(engine.block4_schedule, state_chunks)
    |> Enum.each(fn
      {{:ple1_4, ple_idx, _w_grp}, _chunk_states} ->
        if Map.get(f4_map, ple_idx) == nil do
          raise ArgumentError,
                if(sparse?,
                  do: sparse_msg,
                  else: "missing compiled ple1_block4 decode template for layer #{ple_idx}"
                )
        end

      {{:regular4, _w_grp}, _chunk_states} ->
        if r4_fn == nil do
          raise ArgumentError,
                if(sparse?, do: sparse_msg, else: "missing compiled regular4 decode template")
        end

      {{:per_layer, layer_pairs}, chunk_states} ->
        Enum.zip(layer_pairs, chunk_states)
        |> Enum.each(fn {{idx, _lw}, lstate} ->
          if Map.has_key?(engine.model.ple, idx) and Map.get(engine.ple_dec_fns, idx) == nil do
            raise ArgumentError, "missing compiled PLE decode template for layer #{idx}"
          end

          case lstate do
            {:linear, _, _} ->
              if engine.dn_dec_fn == nil do
                raise ArgumentError, "missing compiled linear attention decode template"
              end

            {:attn, _, _, _, _} ->
              if qsa_fn == nil do
                raise ArgumentError,
                      if(sparse?, do: sparse_msg, else: "missing compiled QSA decode template")
              end
          end
        end)
    end)
  end

  @doc """
  Runs greedy generation for `gen_tokens` tokens following `prompt_ids`.

  Options:
    * `:sync_mode` - `:streaming` (0-step host sync per token), `:pipelined` (1-step async
      pipelining matching `mlx-lm` `generate_step`), or `:batch` (sync once at end).
    * `:prefill_mode` - `:oneshot` (default, runs full `prompt_ids` in one pass) or
      `:split_last` (runs `prompt[:-1]` then `prompt[-1:]`, matching `mlx-lm` `generate_step`).
    * `:caches` - optional pre-allocated caches map (reused if passed).
  """
  def generate(engine, prompt_ids, gen_tokens, opts \\ []) do
    validate_prompt_ids!(prompt_ids, engine.model.config.vocab_size)
    prompt_len = length(prompt_ids)

    if not is_integer(gen_tokens) or gen_tokens < 1 do
      raise ArgumentError, "gen_tokens must be >= 1, got #{inspect(gen_tokens)}"
    end

    decode_steps = gen_tokens - 1

    if prompt_len + decode_steps > engine.max_seq do
      raise ArgumentError,
            "prompt_len (#{prompt_len}) + decode_steps (#{decode_steps}) exceeds max_seq (#{engine.max_seq})"
    end

    sync_mode = Keyword.get(opts, :sync_mode, :streaming)
    prefill_mode = Keyword.get(opts, :prefill_mode, :oneshot)
    prune_last? = Keyword.get(opts, :prune_last_layer?, true)
    speculative_mode = Keyword.get(opts, :speculative_mode, :none)
    draft_len = Keyword.get(opts, :draft_len, 7)
    tree_nodes = Keyword.get(opts, :tree_nodes, 12)
    custom_drafter = Keyword.get(opts, :speculative_drafter)
    verify_budget = Keyword.get(opts, :verify_budget)
    draft_ahead_opts = Keyword.get(opts, :draft_ahead_opts, [])

    unless sync_mode in [:streaming, :pipelined, :batch] do
      raise ArgumentError,
            "invalid :sync_mode #{inspect(sync_mode)}; expected :streaming, :pipelined, or :batch"
    end

    unless prefill_mode in [:oneshot, :split_last] do
      raise ArgumentError,
            "invalid :prefill_mode #{inspect(prefill_mode)}; expected :oneshot or :split_last"
    end

    unless speculative_mode in [:none, :prompt_lookup, :tree_lookup, :draft_ahead] do
      raise ArgumentError,
            "invalid :speculative_mode #{inspect(speculative_mode)}; expected :none, :prompt_lookup, :tree_lookup, or :draft_ahead"
    end

    unless is_integer(draft_len) and draft_len >= 1 and draft_len <= 15 do
      raise ArgumentError, "invalid :draft_len #{inspect(draft_len)}; expected integer in 1..15"
    end

    unless is_integer(tree_nodes) and tree_nodes >= 2 and tree_nodes <= 16 do
      raise ArgumentError, "invalid :tree_nodes #{inspect(tree_nodes)}; expected integer in 2..16"
    end

    backend = {DarkFlameMaster.Backend, device: :gpu, device_id: Map.get(engine, :device_id, 0)}

    caches =
      case Keyword.get(opts, :caches) do
        nil ->
          init_caches(engine.model.config, engine.max_seq, backend: backend)

        existing ->
          validate_caches!(
            existing,
            engine.model.config,
            engine.max_seq,
            engine.model.ple,
            0,
            engine_cache_val_opts(engine)
          )

          existing
      end

    # Validate required dense/sparse decode templates BEFORE prefill mutates or donates caches.
    cfg = engine.model.config
    needs_decode? = decode_steps > 0 or (prefill_mode == :split_last and prompt_len > 1)

    if needs_decode? do
      min_decode_pos =
        if prefill_mode == :split_last and prompt_len > 1, do: prompt_len - 1, else: prompt_len

      max_decode_pos =
        if decode_steps > 0, do: prompt_len + decode_steps - 1, else: prompt_len - 1

      if min_decode_pos < cfg.indexer_budget do
        validate_decode_templates!(engine, caches, false)
      end

      if max_decode_pos >= cfg.indexer_budget do
        validate_decode_templates!(engine, caches, true)
      end
    end

    # Precompile prefill shape(s) outside the timed region so prefill_ms measures execution only
    engine =
      case {prefill_mode, prompt_len} do
        {:split_last, n} when n > 1 ->
          {_pf, eng} =
            ensure_prefill_compiled(
              engine,
              n - 1,
              n - 1 > engine.model.config.indexer_budget,
              prune_last_layer?: prune_last?
            )

          eng

        _ ->
          {_pf, eng} =
            ensure_prefill_compiled(
              engine,
              prompt_len,
              prompt_len > engine.model.config.indexer_budget,
              prune_last_layer?: prune_last?
            )

          eng
      end

    {spec_m, spec_tapes, engine} =
      if speculative_mode != :none and decode_steps > 0 do
        m = if speculative_mode == :prompt_lookup, do: draft_len + 1, else: tree_nodes
        {_sp, eng} = ensure_speculative_compiled(engine, m)
        tapes = init_spec_tapes(cfg, m, backend: backend)
        {m, tapes, eng}
      else
        {nil, nil, engine}
      end

    pos_pairs =
      if decode_steps > 0 do
        for idx <- 0..(decode_steps - 1) do
          p = prompt_len + idx
          {p, Nx.tensor(p, type: :s64) |> Nx.backend_transfer(backend)}
        end
      else
        []
      end

    last_prompt_pos_gpu =
      if prefill_mode == :split_last and prompt_len > 1 do
        Nx.tensor(prompt_len - 1, type: :s64) |> Nx.backend_transfer(backend)
      else
        nil
      end

    last_prompt_tok_gpu =
      if prefill_mode == :split_last and prompt_len > 1 do
        Nx.tensor(List.last(prompt_ids), type: :s64) |> Nx.backend_transfer(backend)
      else
        nil
      end

    :ok = GPU.sync()
    t_pre_0 = System.monotonic_time(:microsecond)

    {first_tok, caches, engine} =
      case {prefill_mode, prompt_len} do
        {:split_last, n} when n > 1 ->
          prefix = Enum.slice(prompt_ids, 0, n - 1)

          {_ignored, caches1, eng1} =
            run_prefill(engine, prefix, caches,
              sync: false,
              skip_cache_validation?: true,
              prune_last_layer?: prune_last?,
              skip_lm_head?: true
            )

          {tok, caches2} =
            do_run_decode_step(
              eng1,
              last_prompt_tok_gpu,
              last_prompt_pos_gpu,
              n - 1,
              caches1,
              false,
              [List.last(prompt_ids)]
            )

          :ok = GPU.sync()
          {tok, caches2, eng1}

        _ ->
          run_prefill(engine, prompt_ids, caches,
            sync: true,
            skip_cache_validation?: true,
            prune_last_layer?: prune_last?
          )
      end

    first_id = Nx.to_number(first_tok)
    t_pre_1 = System.monotonic_time(:microsecond)
    prefill_ms = (t_pre_1 - t_pre_0) / 1000.0

    {:ok, mem_before_dec} = GPU.memory_info()
    t_dec_0 = System.monotonic_time(:microsecond)

    ple_offload? = Map.get(engine.model, :ple_offload, false) == true

    cond do
      speculative_mode == :draft_ahead and decode_steps > 0 ->
        pos_gpu_by_pos = Map.new(pos_pairs)

        drafter_pair =
          case custom_drafter do
            {mod, state} when is_atom(mod) ->
              {mod, state}

            nil ->
              NeuralDrafter.from_prompt_lookup(prompt_ids,
                mode: :tree,
                draft_ahead_branches: Keyword.get(draft_ahead_opts, :draft_ahead_branches, 1)
              )

            other ->
              raise ArgumentError,
                    "speculative_mode: :draft_ahead requires :speculative_drafter as {mod, state} or nil, got #{inspect(other)}"
          end

        budget =
          verify_budget ||
            VerifyBudget.new(
              alpha: 0.75,
              max_draft_len: min(draft_len, spec_m - 1),
              probe_interval: 16
            )

        session =
          DraftAhead.new(
            drafter_pair,
            Keyword.merge(
              [budget: budget, max_nodes: spec_m, mode: :greedy, draft_ahead?: true],
              draft_ahead_opts
            )
          )

        {emitted_ids, final_session, engine_final} =
          run_draft_ahead_generate_loop(
            engine,
            session,
            spec_m,
            first_id,
            prompt_len,
            decode_steps,
            caches,
            spec_tapes,
            pos_gpu_by_pos,
            backend
          )

        :ok = GPU.sync()
        t_dec_1 = System.monotonic_time(:microsecond)
        {:ok, mem_after_dec} = GPU.memory_info()
        decode_ms = (t_dec_1 - t_dec_0) / 1000.0
        st = final_session.stats
        total_steps = st.spec_steps + st.fallback_steps

        {%{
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
           decode_alloc_delta: mem_after_dec.alloc_seq - mem_before_dec.alloc_seq,
           speculative_mode: :draft_ahead,
           spec_steps: st.spec_steps,
           fallback_decode_steps: st.fallback_steps,
           total_steps: total_steps,
           avg_accepted: decode_steps / max(total_steps, 1),
           spec_avg_accepted:
             if(st.spec_steps > 0, do: st.spec_emitted / st.spec_steps, else: 0.0),
           accept_rate:
             if(st.proposed_depth > 0, do: st.accepted_drafts / st.proposed_depth, else: 0.0),
           ms_per_step: decode_ms / max(total_steps, 1),
           spec_layer_alloc_delta: st.alloc_delta_total,
           draft_ahead_attempts: st.draft_ahead_attempts,
           draft_ahead_hits: st.draft_ahead_hits,
           draft_ahead_misses: st.draft_ahead_misses,
           budget_disabled_steps: st.budget_disabled_steps,
           budget_probe_steps: st.budget_probe_steps,
           token_ids: [first_id | emitted_ids]
         }, engine_final}

      speculative_mode != :none and decode_steps > 0 ->
        pos_gpu_by_pos = Map.new(pos_pairs)

        {rev_ids, spec_stats, engine} =
          run_speculative_generate_loop(
            engine,
            speculative_mode,
            spec_m,
            draft_len,
            custom_drafter,
            prompt_ids ++ [first_id],
            [first_id],
            first_tok,
            first_id,
            prompt_len,
            decode_steps,
            caches,
            spec_tapes,
            pos_gpu_by_pos,
            backend,
            %{
              spec_steps: 0,
              fallback_decode_steps: 0,
              spec_emitted: 0,
              spec_accepted_drafts: 0,
              spec_proposed_depth: 0,
              spec_layer_alloc_delta: 0
            }
          )

        :ok = GPU.sync()
        t_dec_1 = System.monotonic_time(:microsecond)
        {:ok, mem_after_dec} = GPU.memory_info()
        decode_ms = (t_dec_1 - t_dec_0) / 1000.0
        total_steps = spec_stats.spec_steps + spec_stats.fallback_decode_steps

        {%{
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
           decode_alloc_delta: mem_after_dec.alloc_seq - mem_before_dec.alloc_seq,
           speculative_mode: speculative_mode,
           spec_steps: spec_stats.spec_steps,
           fallback_decode_steps: spec_stats.fallback_decode_steps,
           total_steps: total_steps,
           avg_accepted: decode_steps / max(total_steps, 1),
           spec_avg_accepted:
             if(spec_stats.spec_steps > 0,
               do: spec_stats.spec_emitted / spec_stats.spec_steps,
               else: 0.0
             ),
           accept_rate:
             if(spec_stats.spec_proposed_depth > 0,
               do: spec_stats.spec_accepted_drafts / spec_stats.spec_proposed_depth,
               else: 0.0
             ),
           ms_per_step: decode_ms / max(total_steps, 1),
           spec_layer_alloc_delta: spec_stats.spec_layer_alloc_delta,
           token_ids: Enum.reverse(rev_ids)
         }, engine}

      true ->
        {rev_ids, _caches_final} =
          cond do
            decode_steps == 0 ->
              {[first_id], caches}

            sync_mode == :streaming ->
              Enum.reduce(pos_pairs, {[first_id], first_tok, first_id, caches}, fn {p_int, p_gpu},
                                                                                   {ids, tok_gpu,
                                                                                    tok_id, c} ->
                {next_tok, c_next} =
                  do_run_decode_step(engine, tok_gpu, p_gpu, p_int, c, false, [tok_id])

                next_id = Nx.to_number(next_tok)
                {[next_id | ids], next_tok, next_id, c_next}
              end)
              |> then(fn {ids, _tok, _id, c} -> {ids, c} end)

            sync_mode == :pipelined and ple_offload? ->
              [{p0_int, p0_gpu} | rest_pairs] = pos_pairs

              {next_tok, c_cur} =
                do_run_decode_step(engine, first_tok, p0_gpu, p0_int, caches, false, [first_id])

              {ids_acc, last_tok, c_final} =
                Enum.reduce(rest_pairs, {[first_id], next_tok, c_cur}, fn {p_int, p_gpu},
                                                                          {ids, prev_tok, c} ->
                  prev_id = Nx.to_number(prev_tok)

                  {cur_tok, c_next} =
                    do_run_decode_step(engine, prev_tok, p_gpu, p_int, c, false, [prev_id])

                  {[prev_id | ids], cur_tok, c_next}
                end)

              {[Nx.to_number(last_tok) | ids_acc], c_final}

            sync_mode == :pipelined ->
              [{p0_int, p0_gpu} | rest_pairs] = pos_pairs

              {next_tok, c_cur} =
                do_run_decode_step(engine, first_tok, p0_gpu, p0_int, caches, false, nil)

              {ids_acc, last_tok, c_final} =
                Enum.reduce(rest_pairs, {[first_id], next_tok, c_cur}, fn {p_int, p_gpu},
                                                                          {ids, prev_tok, c} ->
                  {cur_tok, c_next} =
                    do_run_decode_step(engine, prev_tok, p_gpu, p_int, c, false, nil)

                  prev_id = Nx.to_number(prev_tok)
                  {[prev_id | ids], cur_tok, c_next}
                end)

              {[Nx.to_number(last_tok) | ids_acc], c_final}

            sync_mode == :batch ->
              {tok_tensors_rev, _last_tok, _last_id, c_final} =
                Enum.reduce(pos_pairs, {[], first_tok, first_id, caches}, fn {p_int, p_gpu},
                                                                             {toks, tok_gpu,
                                                                              tok_id, c} ->
                  step_ids_host = if is_integer(tok_id), do: [tok_id], else: nil

                  {next_tok, c_next} =
                    do_run_decode_step(engine, tok_gpu, p_gpu, p_int, c, false, step_ids_host)

                  {[next_tok | toks], next_tok, nil, c_next}
                end)

              :ok = GPU.sync()
              rest_rev = Enum.map(tok_tensors_rev, &Nx.to_number/1)
              {rest_rev ++ [first_id], c_final}
          end

        t_dec_1 = System.monotonic_time(:microsecond)
        {:ok, mem_after_dec} = GPU.memory_info()
        decode_ms = (t_dec_1 - t_dec_0) / 1000.0

        {%{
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
           decode_alloc_delta: mem_after_dec.alloc_seq - mem_before_dec.alloc_seq,
           token_ids: Enum.reverse(rev_ids)
         }, engine}
    end
  end

  defp run_draft_ahead_generate_loop(
         engine,
         session,
         spec_m,
         first_id,
         prompt_len,
         decode_steps,
         caches,
         spec_tapes,
         pos_gpu_by_pos,
         backend
       ) do
    cfg = engine.model.config

    target = %{
      launch_verify: fn state, tree ->
        pending =
          launch_speculative_verify(
            state.engine,
            tree,
            state.pos_int,
            state.caches,
            state.tapes
          )

        {pending, Map.put(state, :pending, pending)}
      end,
      await_verify: fn pending ->
        await_speculative_verify(pending)
      end,
      commit_path: fn state, accept_path, accepted_tokens ->
        {caches_next, tapes_next, engine_next, commit_alloc_delta} =
          commit_speculative_verify(state.pending, accept_path, accepted_tokens)

        next_state = %{
          state
          | engine: engine_next,
            caches: caches_next,
            tapes: tapes_next,
            pos_int: caches_next.pos,
            pending: nil
        }

        {:ok, next_state, commit_alloc_delta}
      end,
      decode_one: fn state, tok_id ->
        t_gpu = Nx.tensor(tok_id, type: :s64) |> Nx.backend_transfer(backend)

        p_gpu =
          Map.get(pos_gpu_by_pos, state.pos_int) ||
            Nx.tensor(state.pos_int, type: :s64) |> Nx.backend_transfer(backend)

        {next_tok_gpu, caches_next} =
          do_run_decode_step(state.engine, t_gpu, p_gpu, state.pos_int, state.caches, false, [
            tok_id
          ])

        next_id = Nx.to_number(next_tok_gpu)

        {%{next_token: next_id, alloc_delta: 0},
         %{state | caches: caches_next, pos_int: state.pos_int + 1}}
      end
    }

    init_state = %{
      engine: engine,
      caches: caches,
      tapes: spec_tapes,
      pos_int: prompt_len,
      pending: nil
    }

    do_draft_ahead_qwen4_loop(
      session,
      target,
      init_state,
      first_id,
      decode_steps,
      spec_m,
      cfg.indexer_budget,
      []
    )
  end

  defp do_draft_ahead_qwen4_loop(
         session,
         _target,
         state,
         _root,
         remaining,
         _spec_m,
         _indexer_budget,
         rev_emitted
       )
       when remaining <= 0 do
    {Enum.reverse(rev_emitted), session, state.engine}
  end

  defp do_draft_ahead_qwen4_loop(
         session,
         target,
         state,
         root_tok,
         remaining,
         spec_m,
         indexer_budget,
         rev_emitted
       ) do
    can_verify? =
      remaining >= 2 and state.pos_int + spec_m <= state.caches.max_seq and
        state.pos_int + spec_m <= indexer_budget

    step_opts =
      if can_verify? do
        [remaining: remaining]
      else
        # Force single-token decode cleanly once crossing sparse indexer_budget or cache tail.
        [remaining: 1]
      end

    {step_res, next_session, next_state} =
      DraftAhead.step(session, target, state, root_tok, step_opts)

    emitted = Enum.take(step_res.committed_tokens, remaining)
    n_emitted = length(emitted)

    do_draft_ahead_qwen4_loop(
      next_session,
      target,
      next_state,
      step_res.bonus_token,
      remaining - n_emitted,
      spec_m,
      indexer_budget,
      Enum.reverse(emitted) ++ rev_emitted
    )
  end

  defp run_speculative_generate_loop(
         engine,
         _mode,
         _m,
         _draft_len,
         _drafter,
         _ctx_tokens,
         rev_ids,
         _tok_gpu,
         _tok_id,
         _pos_int,
         remaining,
         _caches,
         _tapes,
         _pos_gpu_by_pos,
         _backend,
         stats
       )
       when remaining <= 0 do
    {rev_ids, stats, engine}
  end

  defp run_speculative_generate_loop(
         engine,
         mode,
         m,
         draft_len,
         custom_drafter,
         ctx_tokens,
         rev_ids,
         tok_gpu,
         tok_id,
         pos_int,
         remaining,
         caches,
         tapes,
         pos_gpu_by_pos,
         backend,
         stats
       ) do
    cfg = engine.model.config

    can_verify? =
      remaining >= 2 and pos_int + m <= caches.max_seq and pos_int + m <= cfg.indexer_budget

    tree =
      if can_verify? do
        cond do
          is_function(custom_drafter, 2) ->
            custom_drafter.(ctx_tokens, tok_id)

          mode == :prompt_lookup ->
            drafts =
              PromptLookup.draft_chain(ctx_tokens, draft_len: min(draft_len, remaining - 1))

            VerifyTree.from_chain(tok_id, drafts)

          mode == :tree_lookup ->
            PromptLookup.draft_tree(ctx_tokens,
              draft_len: min(draft_len, remaining - 1),
              max_nodes: m
            )
        end
      else
        nil
      end

    if tree != nil and tree.size >= 2 do
      {greedy, caches_next, tapes_next, engine_next, layer_alloc_delta} =
        run_speculative_step(engine, tree, pos_int, caches, tapes)

      emitted = Enum.take(greedy.committed_tokens, remaining)
      n_emitted = length(emitted)
      next_tok_id = greedy.bonus_token
      next_rem = remaining - n_emitted

      next_stats = %{
        stats
        | spec_steps: stats.spec_steps + 1,
          spec_emitted: stats.spec_emitted + n_emitted,
          spec_accepted_drafts:
            stats.spec_accepted_drafts + min(greedy.accepted_drafts, max(n_emitted - 1, 0)),
          spec_proposed_depth: stats.spec_proposed_depth + tree.max_depth,
          spec_layer_alloc_delta: stats.spec_layer_alloc_delta + layer_alloc_delta
      }

      run_speculative_generate_loop(
        engine_next,
        mode,
        m,
        draft_len,
        custom_drafter,
        ctx_tokens ++ emitted,
        Enum.reverse(emitted) ++ rev_ids,
        nil,
        next_tok_id,
        caches_next.pos,
        next_rem,
        caches_next,
        tapes_next,
        pos_gpu_by_pos,
        backend,
        next_stats
      )
    else
      t_gpu = tok_gpu || Nx.tensor(tok_id, type: :s64) |> Nx.backend_transfer(backend)

      p_gpu =
        Map.get(pos_gpu_by_pos, pos_int) ||
          Nx.tensor(pos_int, type: :s64) |> Nx.backend_transfer(backend)

      {next_tok_gpu, caches_next} =
        do_run_decode_step(engine, t_gpu, p_gpu, pos_int, caches, false, [tok_id])

      next_tok_id = Nx.to_number(next_tok_gpu)
      next_stats = %{stats | fallback_decode_steps: stats.fallback_decode_steps + 1}

      run_speculative_generate_loop(
        engine,
        mode,
        m,
        draft_len,
        custom_drafter,
        ctx_tokens ++ [next_tok_id],
        [next_tok_id | rev_ids],
        next_tok_gpu,
        next_tok_id,
        pos_int + 1,
        remaining - 1,
        caches_next,
        tapes,
        pos_gpu_by_pos,
        backend,
        next_stats
      )
    end
  end

  @doc """
  Audits Metal 4 native plan lowering and strict buffer donation across the compiled
  Qwen4 templates, returning kernel-ID and donation summaries.
  """
  def audit_plans!(model, max_seq, opts \\ []) do
    cfg = model.config
    st = layer_state_templates(cfg, max_seq)
    b_opts = base_opts(cfg)
    dense_opts = Keyword.put(b_opts, :sparse?, false)
    ple_first = model.ple |> Enum.sort_by(&elem(&1, 0)) |> List.first()

    h1_tmpl = Nx.template({1, 1, cfg.hc_dim}, :bf16) |> Nx.donatable()
    ids1_tmpl = Nx.template({1, 1}, :s64)
    emb1_tmpl = Nx.template({1, 1, cfg.ple_embed_dim}, :bf16)
    pos_tmpl = Nx.template({}, :s64)

    dn_idx = Enum.find_index(cfg.layer_types, &(&1 == :linear_attention))
    qsa_idx = Enum.find_index(cfg.layer_types, &(&1 == :full_attention))
    w_dn_tmpl = if dn_idx != nil, do: Nx.to_template(Enum.at(model.layers, dn_idx)), else: nil
    w_qsa_tmpl = if qsa_idx != nil, do: Nx.to_template(Enum.at(model.layers, qsa_idx)), else: nil
    final_hc_tmpl = Nx.to_template(model.final_hc)
    lm_head_tmpl = Nx.to_template(model.lm_head)

    device_id = Keyword.get(opts, :device_id, Map.get(model, :device_id, 0))
    limit_opts = Map.get(model, :gpu_limit_opts, [])
    {:ok, ctx} = GPU.context(Keyword.put(limit_opts, :device_id, device_id))
    info = Metal4Plan.bridge_info()

    compile_plan = fn name, fun, tmpls ->
      build_opts = Keyword.merge(limit_opts, device: :gpu, device_id: device_id)
      {graph, _schema} = Dynamic.build_graph(fun, tmpls, build_opts)

      m4_opts = [
        compile_jit: true,
        gpu_ctx: ctx,
        device_info: info,
        staged_w4_ok: Map.get(info, :staged_w4_ok, true),
        prefill_nax_ok: Map.get(info, :prefill_nax_ok, true),
        gpu_jit: :auto
      ]

      case Metal4Plan.compile(graph, m4_opts) do
        {:ok, plan} ->
          {:ok, bin, scr} = Metal4Plan.encode(plan, {})
          kids = decode_plan_kernel_ids(bin)
          don = Donation.plan(graph)

          %{
            name: name,
            cmds: length(kids),
            kids: kids,
            jit_count: length(plan.jit_kernels),
            scratch_bytes: scr,
            donation: don
          }

        other ->
          raise "Metal4Plan.compile failed for #{name}: #{inspect(other)}"
      end
    end

    dn_audit =
      if w_dn_tmpl != nil do
        audit =
          compile_plan.(
            :deltanet_decode,
            fn h, cs, rs, w -> deltanet_layer(h, cs, rs, w, b_opts) end,
            [h1_tmpl, st.gdn_conv, st.gdn_rec, w_dn_tmpl]
          )

        # DeltaNet outputs: {h_out, conv_new, rec_new} -> conv donates slot 1, rec donates slot 2
        unless donated_slot?(Enum.at(audit.donation, 1)) and
                 donated_slot?(Enum.at(audit.donation, 2)) do
          raise "DeltaNet state donation audit failed: #{inspect(audit.donation)}"
        end

        audit
      end

    qsa_audit =
      if w_qsa_tmpl != nil do
        audit =
          compile_plan.(
            :qsa_decode_dense,
            fn h, kc, vc, rk, bk, pos, w -> qsa_layer(h, kc, vc, rk, bk, pos, w, dense_opts) end,
            [h1_tmpl, st.qsa_kv, st.qsa_kv, st.idx_k, st.idx_k, pos_tmpl, w_qsa_tmpl]
          )

        # QSA outputs: {h_out, k_new, v_new, rk_new, bk_new} -> slots 1..4 all donated
        qsa_slots = Enum.slice(audit.donation, 1, 4)

        unless length(qsa_slots) == 4 and Enum.all?(qsa_slots, &donated_slot?/1) do
          raise "QSA state donation audit failed: #{inspect(audit.donation)}"
        end

        audit
      end

    ple_audit =
      case ple_first do
        {_idx, ple_entry} ->
          p_opts = ple_opts_for(cfg, ple_entry)
          w_ple_tmpl = Nx.to_template(ple_entry.weights)

          audit =
            if ple_entry_offloaded?(ple_entry) do
              compile_plan.(
                :ple_decode_offload,
                fn h, emb, pc, pw -> ple_block_from_emb(h, emb, pc, pw, p_opts) end,
                [h1_tmpl, emb1_tmpl, st.ple_conv, w_ple_tmpl]
              )
            else
              compile_plan.(
                :ple_decode,
                fn h, ids, pc, ph, pw -> ple_block(h, ids, pc, ph, pw, p_opts) end,
                [h1_tmpl, ids1_tmpl, st.ple_conv, st.ple_hist, w_ple_tmpl]
              )
            end

          unless donated_slot?(Enum.at(audit.donation, 1)) do
            raise "PLE conv state donation audit failed: #{inspect(audit.donation)}"
          end

          audit

        nil ->
          nil
      end

    lm_audit =
      compile_plan.(
        :final_mixer_decode_argmax,
        fn h, fhc, lmh -> final_mixer_decode_argmax(h, fhc, lmh, b_opts) end,
        [h1_tmpl, final_hc_tmpl, lm_head_tmpl]
      )

    _ = opts
    %{deltanet: dn_audit, qsa: qsa_audit, ple: ple_audit, lm_head: lm_audit}
  end

  defp donated_slot?(d), do: is_integer(d) and d >= 0

  defp decode_plan_kernel_ids(
         <<_magic::unsigned-little-32, _abi::unsigned-little-32, ncmd::unsigned-little-32,
           _flags::unsigned-little-32, _scr::unsigned-little-64, rest::binary>>
       ) do
    for idx <- 0..(ncmd - 1)//1 do
      <<kid::unsigned-little-16, _::binary>> = binary_part(rest, idx * 504, 504)
      kid
    end
  end
end
