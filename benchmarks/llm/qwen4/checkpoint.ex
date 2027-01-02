defmodule DarkFlameMaster.Benchmarks.LLM.Qwen4.Checkpoint do
  @moduledoc """
  Direct streaming safetensors checkpoint validation, prefix normalization,
  `_FOLD_ONE` RMSNorm weight folding, GPU weight loading, and transactional
  rollback helpers for Qwen4 checkpoints.
  """

  alias Benchmarks.LLM.Safetensors

  alias DarkFlameMaster.{
    Backend,
    GPU,
    MemoryPolicy,
    Metal4Plan,
    Quantization,
    QuantizedWeight,
    TieredTable
  }

  alias DarkFlameMaster.MemoryPolicy.{ExecutionPlan, FitPlanner, HostCaps}
  alias DarkFlameMaster.Quantization.Q2Shortlist
  alias DarkFlameMaster.Benchmarks.LLM.Qwen4.Layout

  @doc false
  def default_gpu_memory_limit(opts \\ []) do
    case MemoryPolicy.resolve(Keyword.take(opts, [:device_id])) do
      {:ok, policy} -> MemoryPolicy.effective_gpu_limit_bytes(policy)
      {:error, _} -> 0
    end
  end

  @doc """
  Streams the entire Qwen4 checkpoint directly from safetensors shards into
  exact page-aligned `DFM_ALLOC_PERSISTENT_WEIGHT` GPU buffers.
  """
  def load_model!(model_dir, opts \\ []) do
    t0 = System.monotonic_time(:microsecond)
    device_id = Keyword.get(opts, :device_id, 0)
    io_concurrency = Keyword.get(opts, :io_concurrency, 4)
    ple_mod = Keyword.fetch!(opts, :ple_mod)
    expert_offload_mod = Keyword.get(opts, :expert_offload_mod)
    memory_planner_mod = Keyword.get(opts, :memory_planner_mod)
    shortlist_force? = Keyword.get(opts, :shortlist_force, false) == true

    cfg = Layout.read_config!(model_dir)
    store = model_dir |> Safetensors.open!() |> normalize_store()
    ple_store = read_ple_store_manifest!(store.model_dir, cfg)

    {exec_plan, mem_policy, resolved_opts} =
      resolve_load_policy!(
        opts,
        cfg,
        store,
        ple_store,
        device_id,
        memory_planner_mod,
        shortlist_force?
      )

    prefault? = Keyword.get(resolved_opts, :prefault, true)
    shortlist_opt = Keyword.get(resolved_opts, :lm_head_shortlist, false)

    unless is_boolean(prefault?) do
      raise ArgumentError, "prefault must be a boolean, got #{inspect(prefault?)}"
    end

    shortlist_spec = resolve_lm_head_shortlist_opt!(shortlist_opt)

    expert_offload_cfg =
      if expert_offload_mod != nil do
        expert_offload_mod.resolve_offload_opts!(resolved_opts, cfg.num_hidden_layers)
      else
        %{enabled?: false, layers: [], layer_cache_mib: %{}, cache_mib: 0}
      end

    gpu_memory_limit =
      cond do
        match?(%ExecutionPlan{}, exec_plan) ->
          exec_plan.gpu_memory_limit_bytes

        Keyword.has_key?(resolved_opts, :gpu_memory_limit) ->
          Keyword.fetch!(resolved_opts, :gpu_memory_limit)

        match?(%MemoryPolicy{}, mem_policy) ->
          MemoryPolicy.effective_gpu_limit_bytes(mem_policy)

        true ->
          default_gpu_memory_limit(device_id: device_id)
      end

    gpu_cache_limit =
      cond do
        match?(%ExecutionPlan{}, exec_plan) ->
          exec_plan.gpu_cache_limit_bytes

        Keyword.has_key?(resolved_opts, :gpu_cache_limit) ->
          Keyword.fetch!(resolved_opts, :gpu_cache_limit)

        match?(%MemoryPolicy{}, mem_policy) ->
          mem_policy.gpu_cache_limit_bytes

        true ->
          0
      end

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
      ple_mod.resolve_effective_ple_offload!(resolved_opts, cfg, store, ple_store, device_total)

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
              ple_by_layer =
                cfg.ple_layers
                |> Enum.sort_by(&elem(&1, 0))
                |> Enum.reduce(%{}, fn {layer_idx, ple_idx}, acc ->
                  try do
                    entry =
                      cond do
                        ple_offload? and match?({:ple_store, _}, ple_store) ->
                          {:ple_store, manifest} = ple_store

                          ple_mod.load_ple_store_tiered!(
                            store,
                            layer_idx,
                            ple_idx,
                            cfg,
                            manifest,
                            gpu_opts,
                            ple_cache_mib
                          )

                        ple_offload? ->
                          ple_mod.load_ple_tiered!(
                            store,
                            layer_idx,
                            ple_idx,
                            cfg,
                            gpu_opts,
                            ple_cache_mib
                          )

                        true ->
                          ple_mod.load_ple_gpu!(
                            store,
                            layer_idx,
                            ple_idx,
                            cfg,
                            gpu_opts,
                            io_concurrency
                          )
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
                layers =
                  run_parallel_load!(0..(cfg.num_hidden_layers - 1), io_concurrency, fn idx ->
                    layer_type = Enum.at(cfg.layer_types, idx)

                    load_layer_gpu!(
                      store,
                      idx,
                      layer_type,
                      cfg,
                      gpu_opts,
                      expert_offload_mod,
                      expert_offload_cfg
                    )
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

    {lm_head_shortlist, shortlist_mode, shortlist_top_k, shortlist_ms, prefault_ms,
     prefault_stats} =
      try do
        {shortlist, mode, top_k, sl_ms} =
          maybe_build_lm_head_shortlist!(
            lm_head_qw,
            shortlist_spec,
            shortlist_force?,
            device_id
          )

        try do
          {pf_ms, pf_stats} =
            if prefault? do
              t_pf0 = System.monotonic_time(:microsecond)

              {:ok, stats} =
                GPU.prefault_buffers(
                  [embed_qw, final_hc, lm_head_qw, shortlist, ple_by_layer, layers],
                  device_id: device_id
                )

              {(System.monotonic_time(:microsecond) - t_pf0) / 1000.0, stats}
            else
              {0.0, nil}
            end

          {shortlist, mode, top_k, sl_ms, pf_ms, pf_stats}
        rescue
          e ->
            deallocate_loaded_tensors(shortlist)
            reraise e, __STACKTRACE__
        catch
          kind, reason ->
            deallocate_loaded_tensors(shortlist)
            :erlang.raise(kind, reason, __STACKTRACE__)
        end
      rescue
        e ->
          deallocate_loaded_tensors(layers)
          deallocate_loaded_tensors(ple_by_layer)
          if not cfg.tie_word_embeddings, do: deallocate_loaded_tensors(lm_head_qw)
          deallocate_loaded_tensors(final_hc)
          deallocate_loaded_tensors(embed_qw)
          restore_gpu_limits(orig_limits, device_id)
          reraise e, __STACKTRACE__
      catch
        kind, reason ->
          deallocate_loaded_tensors(layers)
          deallocate_loaded_tensors(ple_by_layer)
          if not cfg.tie_word_embeddings, do: deallocate_loaded_tensors(lm_head_qw)
          deallocate_loaded_tensors(final_hc)
          deallocate_loaded_tensors(embed_qw)
          restore_gpu_limits(orig_limits, device_id)
          :erlang.raise(kind, reason, __STACKTRACE__)
      end

    {decode_weight_bytes, ple_bytes} = Layout.compute_active_decode_bytes(store, cfg, ple_store)
    t1 = System.monotonic_time(:microsecond)

    %{
      config: cfg,
      device_id: device_id,
      gpu_limit_opts: gpu_limit_opts,
      embed: embed_qw,
      ple: ple_by_layer,
      ple_offload: ple_offload?,
      ple_cache_mib: ple_cache_mib,
      expert_offload: expert_offload_cfg.enabled?,
      expert_offload_layers: expert_offload_cfg.layers,
      expert_cache_mib: expert_offload_cfg.cache_mib,
      layers: layers,
      final_hc: final_hc,
      lm_head: lm_head_qw,
      lm_head_shortlist: lm_head_shortlist,
      lm_head_shortlist_mode: shortlist_mode,
      lm_head_shortlist_top_k: shortlist_top_k,
      lm_head_shortlist_force?: shortlist_force?,
      lm_head_shortlist_ms: shortlist_ms,
      prefault: prefault?,
      prefault_ms: prefault_ms,
      prefault_stats: prefault_stats,
      weight_bytes: store.total_bytes,
      ple_bytes: ple_bytes,
      decode_weight_bytes: decode_weight_bytes,
      execution_plan: exec_plan,
      memory_policy: mem_policy,
      load_ms: (t1 - t0) / 1000.0
    }
  end

  defp resolve_load_policy!(
         opts,
         cfg,
         store,
         ple_store,
         device_id,
         memory_planner_mod,
         shortlist_force?
       ) do
    exec_plan = Keyword.get(opts, :execution_plan)
    mem_policy = Keyword.get(opts, :memory_policy)

    has_budget_opts? =
      Enum.any?(
        [:memory_budget, :vram_budget, :host_ram_budget, :memory_profile],
        &(Keyword.get(opts, &1) != nil)
      )

    cond do
      match?(%ExecutionPlan{}, exec_plan) ->
        plan_opts =
          if memory_planner_mod != nil do
            memory_planner_mod.plan_to_load_opts(exec_plan)
          else
            []
          end

        merged =
          plan_opts
          |> Keyword.merge(opts)
          |> Keyword.put(:execution_plan, exec_plan)
          |> Keyword.put(:memory_policy, exec_plan.policy)

        {exec_plan, exec_plan.policy, merged}

      match?(%MemoryPolicy{}, mem_policy) or has_budget_opts? ->
        host_caps = HostCaps.detect!(device_id: device_id)

        policy =
          if match?(%MemoryPolicy{}, mem_policy) and not has_budget_opts? do
            mem_policy
          else
            policy_opts =
              [device_id: device_id]
              |> maybe_put_policy_opt(:policy, mem_policy)
              |> maybe_put_policy_opt(:memory_budget, Keyword.get(opts, :memory_budget))
              |> maybe_put_policy_opt(:vram_budget, Keyword.get(opts, :vram_budget))
              |> maybe_put_policy_opt(:host_ram_budget, Keyword.get(opts, :host_ram_budget))
              |> maybe_put_policy_opt(:profile, Keyword.get(opts, :memory_profile))
              |> maybe_put_policy_opt(:ple_offload, ple_override_from_load_opts(opts))
              |> maybe_put_policy_opt(:ple_cache_mib, Keyword.get(opts, :ple_cache_mib))
              |> maybe_put_policy_opt(:expert_offload, Keyword.get(opts, :expert_offload))
              |> maybe_put_policy_opt(:expert_cache_mib, Keyword.get(opts, :expert_cache_mib))
              |> maybe_put_policy_opt(:expert_io_threads, Keyword.get(opts, :expert_io_threads))
              |> maybe_put_policy_opt(:lm_head_shortlist, Keyword.get(opts, :lm_head_shortlist))
              |> maybe_put_policy_opt(:prefault_weights, Keyword.get(opts, :prefault))

            MemoryPolicy.resolve!(policy_opts, host_caps)
          end

        if memory_planner_mod != nil do
          fp =
            memory_planner_mod.footprint_from_metadata(
              cfg,
              store,
              ple_store,
              shortlist_force: shortlist_force?,
              metal4_available: host_caps.api == :metal and Metal4Plan.bridge_enabled?()
            )

          plan = FitPlanner.plan!(fp, policy, host_caps: host_caps)
          plan_opts = memory_planner_mod.plan_to_load_opts(plan)
          merged = Keyword.merge(opts, plan_opts)
          {plan, policy, merged}
        else
          {nil, policy, Keyword.put(opts, :memory_policy, policy)}
        end

      true ->
        {nil, nil, opts}
    end
  end

  defp maybe_put_policy_opt(acc, _key, nil), do: acc
  defp maybe_put_policy_opt(acc, key, val), do: Keyword.put(acc, key, val)

  defp ple_override_from_load_opts(opts) do
    case Keyword.get(opts, :ple_mode) do
      :offload -> true
      :gpu -> false
      :auto -> :auto
      nil -> Keyword.get(opts, :ple_offload)
      _ -> nil
    end
  end

  defp resolve_lm_head_shortlist_opt!(false), do: :off
  defp resolve_lm_head_shortlist_opt!(nil), do: :off
  defp resolve_lm_head_shortlist_opt!(:off), do: :off
  defp resolve_lm_head_shortlist_opt!(:q2_top64), do: {:q2, 64}
  defp resolve_lm_head_shortlist_opt!(:q2_top32), do: {:q2, 32}
  defp resolve_lm_head_shortlist_opt!(:auto), do: :auto

  defp resolve_lm_head_shortlist_opt!(other) do
    raise ArgumentError,
          "lm_head_shortlist must be false, :q2_top64, :q2_top32, or :auto, got #{inspect(other)}"
  end

  defp lm_head_shortlist_eligible?(%QuantizedWeight{} = qw, force?) do
    {vocab, k} = qw.shape

    qw.bits in [4, 6] and qw.group_size == 64 and qw.mode == :affine and
      qw.type in [{:bf, 16}, {:f, 16}] and rem(k, 64) == 0 and k >= 64 and
      (force? or vocab >= 65_536) and Metal4Plan.bridge_enabled?()
  end

  defp lm_head_shortlist_eligible?(_, _), do: false

  defp maybe_build_lm_head_shortlist!(_lm_head_qw, :off, _force?, _device_id) do
    {nil, :off, nil, 0.0}
  end

  defp maybe_build_lm_head_shortlist!(lm_head_qw, :auto, force?, device_id) do
    if lm_head_shortlist_eligible?(lm_head_qw, force?) do
      build_lm_head_shortlist!(lm_head_qw, 64, :q2_top64, device_id)
    else
      {nil, :off, nil, 0.0}
    end
  end

  defp maybe_build_lm_head_shortlist!(lm_head_qw, {:q2, top_k}, force?, device_id) do
    unless lm_head_shortlist_eligible?(lm_head_qw, force?) do
      raise ArgumentError,
            "lm_head_shortlist requires Metal 4 and an affine 4-bit/6-bit group_size=64 :bf16/:f16 lm_head with V >= 65536 (or shortlist_force: true), got #{inspect(lm_head_qw.shape)} bits=#{inspect(lm_head_qw.bits)} g=#{inspect(lm_head_qw.group_size)} mode=#{inspect(lm_head_qw.mode)} type=#{inspect(lm_head_qw.type)}"
    end

    mode = if top_k == 32, do: :q2_top32, else: :q2_top64
    build_lm_head_shortlist!(lm_head_qw, top_k, mode, device_id)
  end

  defp build_lm_head_shortlist!(lm_head_qw, top_k, mode, device_id) do
    t0 = System.monotonic_time(:microsecond)
    shortlist = Quantization.quantize_lm_head_q2_mse!(lm_head_qw, device_id: device_id)
    ms = (System.monotonic_time(:microsecond) - t0) / 1000.0
    {shortlist, mode, top_k, ms}
  end

  @doc false
  def normalize_store(%{entries: entries} = store) do
    has_vlm_prefix? =
      Enum.any?(Map.keys(entries), fn k ->
        String.starts_with?(k, "language_model.") or
          String.starts_with?(k, "model.language_model.")
      end)

    needs_norm? =
      Enum.any?(Map.keys(entries), fn k ->
        Layout.normalize_checkpoint_key(k) != {:ok, k}
      end)

    store =
      if needs_norm? do
        {norm_entries, total_bytes} =
          Enum.reduce(entries, {%{}, 0}, fn {k, meta}, {acc, bytes} ->
            case Layout.normalize_checkpoint_key(k) do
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

      layout = Layout.json_get(raw, "layout", "safetensors_ranges")

      unless layout == "safetensors_ranges" do
        raise ArgumentError,
              "unsupported ple-store layout #{inspect(layout)} in #{manifest_path}"
      end

      source_root = Layout.json_get(raw, "source_root", ".")
      validate_relative_dir_path!(source_root, "ple-store.source_root")
      base_dir = Path.expand(source_root, model_dir)

      row_width = Map.fetch!(raw, "row_width")
      row_count = Map.fetch!(raw, "row_count")
      q = Map.fetch!(raw, "quantization")
      bits = Map.fetch!(q, "bits")
      group_size = Map.fetch!(q, "group_size")
      mode = Layout.parse_quant_mode!(Map.fetch!(q, "mode"))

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

  ## Checkpoint Metadata Validation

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
            validate_proj_groups!(entries, Layout.gdn_in_proj_groups(lp, cfg), cfg)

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
            validate_proj_groups!(entries, Layout.qsa_in_proj_groups(ap, cfg), cfg)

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

      case Layout.ple_kv_proj_group(pp, cfg) do
        {:fused, prefixes, rows, k_dim} ->
          validate_fused_qw_metas!(entries, prefixes, cfg, rows, k_dim)

        {:split, {p_k, sh_k}, {p_v, sh_v}} ->
          validate_qw_meta!(entries, p_k, cfg, sh_k)
          validate_qw_meta!(entries, p_v, cfg, sh_v)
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

      expected_sizes = Layout.ngram_head_vocab_sizes(cfg, ple_idx)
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
            spec = Layout.tensor_quant_spec(cfg, base)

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

  defp validate_proj_groups!(entries, {:fused1, {prefixes, rows, k_dim}}, cfg) do
    validate_fused_qw_metas!(entries, prefixes, cfg, rows, k_dim)
  end

  defp validate_proj_groups!(entries, {:fused2, {p1, r1, k1}, {p2, r2, k2}}, cfg)
       when is_list(p2) do
    validate_fused_qw_metas!(entries, p1, cfg, r1, k1)
    validate_fused_qw_metas!(entries, p2, cfg, r2, k2)
  end

  defp validate_proj_groups!(entries, {:fused2, {p1, r1, k1}, {p2, sh2}}, cfg)
       when is_binary(p2) do
    validate_fused_qw_metas!(entries, p1, cfg, r1, k1)
    validate_qw_meta!(entries, p2, cfg, sh2)
  end

  defp validate_proj_groups!(entries, {:split4, items}, cfg) do
    Enum.each(items, fn {prefix, shape} ->
      validate_qw_meta!(entries, prefix, cfg, shape)
    end)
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
    spec = Layout.tensor_quant_spec(cfg, prefix)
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

    spec0 = Layout.tensor_quant_spec(cfg, hd(prefixes))

    Enum.each(tl(prefixes), fn p ->
      sp = Layout.tensor_quant_spec(cfg, p)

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

  ## Weight Loading & Rollback Helpers

  @doc false
  def load_qw_gpu!(store, prefix, cfg, gpu_opts) do
    spec = Layout.tensor_quant_spec(cfg, prefix)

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

  @doc false
  def load_dense_or_dequant_gpu!(store, prefix, cfg, gpu_opts) do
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
  def load_fused_qw_gpu!(store, prefixes, cfg, gpu_opts, expected_rows, expected_k) do
    spec = Layout.tensor_quant_spec(cfg, hd(prefixes))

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

  @doc false
  def load_norm_gpu!(store, key, gpu_opts) do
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

  @doc false
  def load_ple_kv_proj_gpu!(store, pp, cfg, gpu_opts) do
    case Layout.ple_kv_proj_group(pp, cfg) do
      {:fused, prefixes, rows, k_dim} ->
        load_fused_qw_gpu!(store, prefixes, cfg, gpu_opts, rows, k_dim)

      {:split, {p_k, _sh_k}, {p_v, _sh_v}} ->
        [k_qw, v_qw] =
          load_seq_with_rollback!([
            fn -> load_qw_gpu!(store, p_k, cfg, gpu_opts) end,
            fn -> load_qw_gpu!(store, p_v, cfg, gpu_opts) end
          ])

        {k_qw, v_qw}
    end
  end

  defp load_hc_gpu!(store, prefix, cfg, gpu_opts, final? \\ false) do
    down_prefix = prefix <> ".input_mix_weight_down"
    inj_prefix = prefix <> ".block_inject_weight"
    has_sep_inj? = not final? and Map.has_key?(store.entries, inj_prefix <> ".weight")

    fuse_inj? =
      has_sep_inj? and Map.has_key?(store.entries, inj_prefix <> ".scales") and
        Layout.tensor_quant_spec(cfg, down_prefix) == Layout.tensor_quant_spec(cfg, inj_prefix)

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

  defp load_layer_moe_or_offload!(
         store,
         idx,
         prefix,
         cfg,
         gpu_opts,
         expert_offload_mod,
         expert_offload_cfg
       ) do
    if expert_offload_cfg.enabled? and Map.has_key?(expert_offload_cfg.layer_cache_mib, idx) do
      expert_offload_mod.load_layer_moe!(store, idx, prefix, cfg, gpu_opts, expert_offload_cfg)
    else
      load_moe_gpu!(store, prefix, cfg, gpu_opts)
    end
  end

  defp load_layer_gpu!(
         store,
         idx,
         :linear_attention,
         cfg,
         gpu_opts,
         expert_offload_mod,
         expert_offload_cfg
       ) do
    p = "model.layers.#{idx}"
    lp = "#{p}.linear_attn"

    load_seq_with_rollback!([
      fn -> load_hc_gpu!(store, "#{p}.attn_hyper_connection", cfg, gpu_opts) end,
      fn -> load_hc_gpu!(store, "#{p}.mlp_hyper_connection", cfg, gpu_opts) end,
      fn ->
        load_layer_moe_or_offload!(
          store,
          idx,
          "#{p}.mlp",
          cfg,
          gpu_opts,
          expert_offload_mod,
          expert_offload_cfg
        )
      end,
      fn -> load_proj_groups_gpu!(store, Layout.gdn_in_proj_groups(lp, cfg), cfg, gpu_opts) end,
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

  defp load_layer_gpu!(
         store,
         idx,
         :full_attention,
         cfg,
         gpu_opts,
         expert_offload_mod,
         expert_offload_cfg
       ) do
    p = "model.layers.#{idx}"
    ap = "#{p}.self_attn"

    load_seq_with_rollback!([
      fn -> load_hc_gpu!(store, "#{p}.attn_hyper_connection", cfg, gpu_opts) end,
      fn -> load_hc_gpu!(store, "#{p}.mlp_hyper_connection", cfg, gpu_opts) end,
      fn ->
        load_layer_moe_or_offload!(
          store,
          idx,
          "#{p}.mlp",
          cfg,
          gpu_opts,
          expert_offload_mod,
          expert_offload_cfg
        )
      end,
      fn -> load_proj_groups_gpu!(store, Layout.qsa_in_proj_groups(ap, cfg), cfg, gpu_opts) end,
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

  defp load_proj_groups_gpu!(store, {:fused1, {prefixes, rows, k_dim}}, cfg, gpu_opts) do
    load_fused_qw_gpu!(store, prefixes, cfg, gpu_opts, rows, k_dim)
  end

  defp load_proj_groups_gpu!(store, {:fused2, {p1, r1, k1}, {p2, r2, k2}}, cfg, gpu_opts)
       when is_list(p2) do
    [g1, g2] =
      load_seq_with_rollback!([
        fn -> load_fused_qw_gpu!(store, p1, cfg, gpu_opts, r1, k1) end,
        fn -> load_fused_qw_gpu!(store, p2, cfg, gpu_opts, r2, k2) end
      ])

    {g1, g2}
  end

  defp load_proj_groups_gpu!(store, {:fused2, {p1, r1, k1}, {p2, _sh2}}, cfg, gpu_opts)
       when is_binary(p2) do
    [g1, g2] =
      load_seq_with_rollback!([
        fn -> load_fused_qw_gpu!(store, p1, cfg, gpu_opts, r1, k1) end,
        fn -> load_qw_gpu!(store, p2, cfg, gpu_opts) end
      ])

    {g1, g2}
  end

  defp load_proj_groups_gpu!(store, {:split4, items}, cfg, gpu_opts) do
    items
    |> Enum.map(fn {prefix, _shape} -> fn -> load_qw_gpu!(store, prefix, cfg, gpu_opts) end end)
    |> load_seq_with_rollback!()
    |> List.to_tuple()
  end

  @doc false
  def load_seq_with_rollback!(loaders) do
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

  @doc false
  def deallocate_loaded_tensors(%TieredTable{} = tt) do
    TieredTable.close(tt)
  end

  def deallocate_loaded_tensors(%Nx.Tensor{data: %Backend{device: :gpu}} = t) do
    _ = Nx.backend_deallocate(t)
    :ok
  end

  def deallocate_loaded_tensors(%Nx.Tensor{}), do: :ok

  def deallocate_loaded_tensors(%QuantizedWeight{packed: p, scales: s, biases: b}) do
    deallocate_loaded_tensors(p)
    deallocate_loaded_tensors(s)
    deallocate_loaded_tensors(b)
  end

  def deallocate_loaded_tensors(%Q2Shortlist{w2: w2, sb2: sb2}) do
    deallocate_loaded_tensors(w2)
    deallocate_loaded_tensors(sb2)
  end

  def deallocate_loaded_tensors(tuple) when is_tuple(tuple) do
    tuple |> Tuple.to_list() |> Enum.each(&deallocate_loaded_tensors/1)
  end

  def deallocate_loaded_tensors(list) when is_list(list) do
    Enum.each(list, &deallocate_loaded_tensors/1)
  end

  def deallocate_loaded_tensors(map) when is_map(map) and not is_struct(map) do
    Enum.each(map, fn {_k, v} -> deallocate_loaded_tensors(v) end)
  end

  def deallocate_loaded_tensors(_), do: :ok

  @doc false
  def run_parallel_load!(enum, concurrency, fun) do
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
end
