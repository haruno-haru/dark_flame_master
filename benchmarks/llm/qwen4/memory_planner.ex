defmodule DarkFlameMaster.Benchmarks.LLM.Qwen4.MemoryPlanner do
  @moduledoc """
  Header-only Qwen4 memory footprint estimator and `DarkFlameMaster.MemoryPolicy`
  adapter.

  Builds `%ModelFootprint{}` exclusively from `config.json`, safetensors headers,
  and optional `ple-store.json` manifests with zero tensor payload I/O, then
  maps `%ExecutionPlan{}` decisions to `Qwen4.load_model!/2` options.
  """

  alias Benchmarks.LLM.Safetensors
  alias DarkFlameMaster.{MemoryPolicy, Metal4Plan}

  alias DarkFlameMaster.MemoryPolicy.{
    ExecutionPlan,
    FitError,
    FitPlanner,
    HostCaps,
    ModelFootprint
  }

  alias DarkFlameMaster.Benchmarks.LLM.Qwen4.{Checkpoint, Layout}

  @doc """
  Inspects `model_dir` headers only (zero weight I/O) and returns a
  `%ModelFootprint{}` describing Qwen4 weights, PLE tables, per-layer MoE
  weights, superblock groups, `ExpertSlots` pool overhead, KV/state, and
  prefill scratch.
  """
  @spec footprint(String.t(), keyword()) :: ModelFootprint.t()
  def footprint(model_dir, opts \\ []) when is_binary(model_dir) and is_list(opts) do
    cfg = Layout.read_config!(model_dir)
    store = model_dir |> Safetensors.open!() |> Checkpoint.normalize_store()
    ple_store = Checkpoint.read_ple_store_manifest!(store.model_dir, cfg)

    footprint_from_metadata(
      cfg,
      store,
      ple_store,
      Keyword.put_new(opts, :model_name, Path.basename(store.model_dir))
    )
  end

  @doc """
  Builds a `%ModelFootprint{}` from already-parsed `cfg`, normalized safetensors
  `store`, and `ple_store` manifest (zero weight I/O).
  """
  @spec footprint_from_metadata(map(), map(), :legacy_tables | {:ple_store, map()}, keyword()) ::
          ModelFootprint.t()
  def footprint_from_metadata(cfg, store, ple_store, opts \\ [])
      when is_map(cfg) and is_map(store) and is_list(opts) do
    entries = store.entries

    {ple_ngram_in_store, moe_layer_bytes} =
      Enum.reduce(entries, {0, %{}}, fn {k, meta}, {ple_acc, moe_acc} ->
        cond do
          String.contains?(k, ".ngram_embedding.") ->
            {ple_acc + meta.byte_len, moe_acc}

          true ->
            case Regex.run(~r/^model\.layers\.(\d+)\.mlp\.switch_mlp\./, k) do
              [_, idx_str] ->
                idx = String.to_integer(idx_str)
                {ple_acc, Map.update(moe_acc, idx, meta.byte_len, &(&1 + meta.byte_len))}

              _ ->
                {ple_acc, moe_acc}
            end
        end
      end)

    ple_requires_offload? = match?({:ple_store, _}, ple_store)

    ple_weight_bytes =
      case ple_store do
        {:ple_store, m} ->
          meta_b = if m.mode == :symmetric, do: 2, else: 4
          row_b = div(m.row_width * m.bits, 8) + div(m.row_width, m.group_size) * meta_b
          m.row_count * row_b

        :legacy_tables ->
          ple_ngram_in_store
      end

    total_moe_bytes = Enum.sum(Map.values(moe_layer_bytes))
    non_expert_weight_bytes = max(0, store.total_bytes - ple_ngram_in_store - total_moe_bytes)

    superblock_groups =
      0..(cfg.num_hidden_layers - 1)
      |> Enum.chunk_every(4)

    moe_slot_overhead_fn = build_moe_slot_overhead_fn(cfg, moe_layer_bytes)

    {shortlist_supported?, shortlist_bytes} = compute_shortlist_footprint(cfg, opts)

    fixed_state_bytes = compute_fixed_state_bytes(cfg)
    kv_bytes_per_token_fn = build_kv_bytes_per_token_fn(cfg)
    speculative_tape_bytes = compute_speculative_tape_bytes(cfg, opts)
    prefill_scratch_fn = build_prefill_scratch_fn(cfg)

    default_max_seq = Keyword.get(opts, :max_seq, 2048)
    model_name = Keyword.get(opts, :model_name, "Qwen4 (#{cfg.num_hidden_layers}L)")

    ModelFootprint.new(
      model_name: model_name,
      num_layers: cfg.num_hidden_layers,
      non_expert_weight_bytes: non_expert_weight_bytes,
      ple_weight_bytes: ple_weight_bytes,
      ple_requires_offload?: ple_requires_offload?,
      moe_layer_bytes: moe_layer_bytes,
      superblock_groups: superblock_groups,
      moe_slot_overhead_fn: moe_slot_overhead_fn,
      shortlist_bytes: shortlist_bytes,
      shortlist_supported?: shortlist_supported?,
      fixed_state_bytes: fixed_state_bytes,
      kv_bytes_per_token_fn: kv_bytes_per_token_fn,
      speculative_tape_bytes: speculative_tape_bytes,
      prefill_scratch_fn: prefill_scratch_fn,
      default_max_seq: default_max_seq,
      default_kv_dtype: :bf16,
      min_max_seq: min(128, default_max_seq)
    )
  end

  @doc """
  Computes a pre-flight `%ExecutionPlan{}` (or `%FitError{}`) for `model_dir`
  using zero weight I/O.
  """
  @spec plan(String.t(), MemoryPolicy.t() | keyword(), keyword()) ::
          {:ok, ExecutionPlan.t()} | {:error, FitError.t()}
  def plan(model_dir, policy_or_opts \\ [], opts \\ [])

  def plan(model_dir, %MemoryPolicy{} = policy, opts)
      when is_binary(model_dir) and is_list(opts) do
    host_caps = Keyword.get(opts, :host_caps)
    fp_opts = maybe_set_metal4_opt(opts, host_caps)
    fp = footprint(model_dir, fp_opts)
    FitPlanner.plan(fp, policy, host_caps: host_caps)
  end

  def plan(model_dir, policy_opts, opts)
      when is_binary(model_dir) and is_list(policy_opts) and is_list(opts) do
    host_caps =
      case Keyword.get(opts, :host_caps) do
        %HostCaps{} = hc -> hc
        nil -> HostCaps.detect!(device_id: Keyword.get(policy_opts, :device_id, 0))
      end

    resolve_ctx = Keyword.take(opts, [:env_fn, :app_env_fn])
    policy = MemoryPolicy.resolve!(policy_opts, host_caps, resolve_ctx)
    plan(model_dir, policy, Keyword.put(opts, :host_caps, host_caps))
  end

  @doc """
  Converts a resolved `%ExecutionPlan{}` into `Qwen4.load_model!/2` options.
  """
  @spec plan_to_load_opts(ExecutionPlan.t()) :: keyword()
  def plan_to_load_opts(%ExecutionPlan{} = plan) do
    expert_offload =
      case plan.expert_offload_layers do
        [] -> false
        layers -> layers
      end

    [
      device_id: plan.policy.device_id,
      execution_plan: plan,
      memory_policy: plan.policy,
      gpu_memory_limit: plan.gpu_memory_limit_bytes,
      gpu_cache_limit: plan.gpu_cache_limit_bytes,
      ple_offload: plan.ple_offload?,
      ple_cache_mib: if(plan.ple_offload?, do: plan.ple_cache_mib, else: 0),
      expert_offload: expert_offload,
      expert_cache_mib: if(expert_offload == false, do: 0, else: plan.expert_cache_mib),
      expert_io_threads: plan.expert_io_threads,
      lm_head_shortlist:
        if(plan.lm_head_shortlist == :off, do: false, else: plan.lm_head_shortlist),
      prefault: plan.prefault_weights?
    ]
  end

  ## Private Byte-Accounting Helpers

  defp maybe_set_metal4_opt(opts, %HostCaps{api: api}) do
    Keyword.put_new(opts, :metal4_available, api == :metal)
  end

  defp maybe_set_metal4_opt(opts, _), do: opts

  defp build_moe_slot_overhead_fn(cfg, moe_layer_bytes) do
    # Group layers by MoE routed-expert quant spec signature (matching ExpertOffload.allocate_slot_pools!/3)
    per_sig_expert_bytes =
      moe_layer_bytes
      |> Enum.reduce(%{}, fn {idx, layer_bytes}, acc ->
        p = "model.layers.#{idx}.mlp.switch_mlp"

        sig = {
          Layout.tensor_quant_spec(cfg, p <> ".gate_proj"),
          Layout.tensor_quant_spec(cfg, p <> ".up_proj"),
          Layout.tensor_quant_spec(cfg, p <> ".down_proj")
        }

        per_exp = div(layer_bytes, max(cfg.num_experts, 1))
        Map.update(acc, sig, per_exp, &max(&1, per_exp))
      end)
      |> Map.values()

    slot_count = 2
    slot_cap_dec = min(cfg.num_experts_per_tok, cfg.num_experts)

    fn chunk ->
      slot_cap_pre = min(chunk * cfg.num_experts_per_tok, cfg.num_experts)

      Enum.reduce(per_sig_expert_bytes, 0, fn per_exp, acc ->
        dec_bytes = slot_count * slot_cap_dec * per_exp

        pre_bytes =
          if slot_cap_pre > slot_cap_dec do
            slot_count * slot_cap_pre * per_exp
          else
            0
          end

        acc + dec_bytes + pre_bytes
      end)
    end
  end

  defp compute_shortlist_footprint(cfg, opts) do
    lm_prefix = if cfg.tie_word_embeddings, do: "model.embed_tokens", else: "lm_head"
    lm_spec = Layout.tensor_quant_spec(cfg, lm_prefix)
    shortlist_force? = Keyword.get(opts, :shortlist_force, false) == true

    metal4_ok? =
      case Keyword.fetch(opts, :metal4_available) do
        {:ok, v} -> v == true
        :error -> Metal4Plan.bridge_enabled?()
      end

    h = cfg.hidden_size
    v = cfg.vocab_size

    supported? =
      metal4_ok? and lm_spec.bits in [4, 6] and lm_spec.group_size == 64 and
        lm_spec.mode == :affine and rem(h, 64) == 0 and h >= 64 and
        (shortlist_force? or v >= 65_536)

    bytes =
      if rem(h, 64) == 0 and h >= 64 do
        # w2: {V, H / 16} u32 (4 B) + sb2: {V, H / 64, 2} bf16 (2 B each = 4 B/group)
        v * div(h, 16) * 4 + v * div(h, 64) * 4
      else
        0
      end

    {supported?, bytes}
  end

  defp compute_fixed_state_bytes(cfg) do
    conv_dim =
      cfg.linear_num_key_heads * cfg.linear_key_head_dim * 2 +
        cfg.linear_num_value_heads * cfg.linear_value_head_dim

    gdn_count = Enum.count(cfg.layer_types, &(&1 == :linear_attention))
    gdn_conv = (cfg.linear_conv_kernel_dim - 1) * conv_dim * 2
    gdn_rec = cfg.linear_num_value_heads * cfg.linear_value_head_dim * cfg.linear_key_head_dim * 4

    ple_count = map_size(cfg.ple_layers)
    ple_conv = cfg.ple_short_conv_state_len * cfg.hc_dim * 2
    ple_hist = 2 * 8

    gdn_count * (gdn_conv + gdn_rec) + ple_count * (ple_conv + ple_hist)
  end

  defp build_kv_bytes_per_token_fn(cfg) do
    qsa_count = Enum.count(cfg.layer_types, &(&1 == :full_attention))

    fn kv_dtype ->
      elem_bytes = if kv_dtype in [:bf16, :f16], do: 2, else: 4
      # K + V cache plus raw_k + block_k indexer caches (bf16)
      kv_per_layer = 2 * cfg.num_key_value_heads * cfg.head_dim * elem_bytes
      idx_per_layer = 2 * cfg.indexer_head_dim * 2
      qsa_count * (kv_per_layer + idx_per_layer)
    end
  end

  defp compute_speculative_tape_bytes(cfg, opts) do
    spec_mode = Keyword.get(opts, :speculative_mode, :none)

    if spec_mode in [nil, :none] do
      0
    else
      m =
        case spec_mode do
          :prompt_lookup -> Keyword.get(opts, :draft_len, 7) + 1
          _ -> Keyword.get(opts, :tree_nodes, 12)
        end

      conv_dim =
        cfg.linear_num_key_heads * cfg.linear_key_head_dim * 2 +
          cfg.linear_num_value_heads * cfg.linear_value_head_dim

      gdn_count = Enum.count(cfg.layer_types, &(&1 == :linear_attention))
      qsa_count = Enum.count(cfg.layer_types, &(&1 == :full_attention))
      ple_count = map_size(cfg.ple_layers)

      h_buf = m * cfg.hc_dim * 2
      toks_buf = m * 8

      gdn_tape =
        m * conv_dim * 2 +
          m * cfg.linear_num_value_heads * cfg.linear_value_head_dim * 4 +
          m * cfg.linear_num_key_heads * cfg.linear_key_head_dim * 2 +
          m * cfg.linear_num_value_heads * 4

      qsa_tape = m * cfg.indexer_head_dim * 2
      ple_tape = m * cfg.hc_dim * 2

      h_buf + toks_buf + gdn_count * gdn_tape + qsa_count * qsa_tape + ple_count * ple_tape
    end
  end

  defp build_prefill_scratch_fn(cfg) do
    conv_dim =
      cfg.linear_num_key_heads * cfg.linear_key_head_dim * 2 +
        cfg.linear_num_value_heads * cfg.linear_value_head_dim

    attn_act =
      max(
        2 * conv_dim,
        (cfg.num_attention_heads * 2 + 2 * cfg.num_key_value_heads) * cfg.head_dim
      ) * 2

    hc_act = 2 * cfg.hc_dim * 2

    moe_act =
      cfg.num_experts * 4 +
        cfg.num_experts_per_tok * cfg.moe_intermediate_size * 4 +
        cfg.num_experts_per_tok * cfg.hidden_size * 2 +
        cfg.shared_expert_intermediate_size * 4

    per_tok_bytes = hc_act + attn_act + moe_act
    final_logits_bytes = cfg.vocab_size * 4

    fn chunk ->
      chunk * per_tok_bytes + final_logits_bytes
    end
  end
end
