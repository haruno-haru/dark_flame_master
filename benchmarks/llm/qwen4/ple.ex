defmodule DarkFlameMaster.Benchmarks.LLM.Qwen4.PLE do
  @moduledoc """
  Consolidated PLE (Per-Layer N-gram Embedding) loading, storage-backed
  `TieredTable` / `ple-store.json` offload, host history tracking, and unified
  execution helpers for Qwen4 prefill, decode, and speculative verify/commit.
  """

  import Bitwise

  alias Benchmarks.LLM.Safetensors
  alias DarkFlameMaster.{Backend, MemoryPolicy, Quantization, TieredTable}
  alias DarkFlameMaster.GPU.BufferChecks
  alias DarkFlameMaster.MemoryPolicy.ExecutionPlan
  alias DarkFlameMaster.Benchmarks.LLM.Qwen4.{Checkpoint, Layout}

  @trace_collector_key :dfm_qwen4_ple_trace_spans

  ## Offload Option Resolution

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

  @doc false
  def resolve_effective_ple_offload!(opts, cfg, store, ple_store, device_total) do
    ple_mode = Keyword.get(opts, :ple_mode)
    ple_offload_opt = Keyword.get(opts, :ple_offload)
    ple_cache_opt = Keyword.get(opts, :ple_cache_mib)
    exec_plan = Keyword.get(opts, :execution_plan)
    mem_policy = Keyword.get(opts, :memory_policy)
    has_ple? = map_size(cfg.ple_layers) > 0

    {offload?, cache_mib} =
      cond do
        match?(%ExecutionPlan{}, exec_plan) and ple_mode == nil and ple_offload_opt == nil and
            ple_cache_opt == nil ->
          {exec_plan.ple_offload? and has_ple?,
           if(exec_plan.ple_offload? and has_ple?, do: exec_plan.ple_cache_mib, else: 0)}

        ple_mode != nil ->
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
                working_budget_bytes(mem_policy, device_total),
                ple_cache_opt
              )

            other ->
              raise ArgumentError,
                    "invalid :ple_mode #{inspect(other)} (expected :auto, :offload, or :gpu)"
          end

        ple_offload_opt != nil or ple_cache_opt != nil ->
          resolve_ple_offload_opts!(ple_offload_opt, ple_cache_opt)

        match?(%MemoryPolicy{}, mem_policy) ->
          policy_select_ple_offload!(
            has_ple?,
            ple_store,
            store.total_bytes,
            mem_policy,
            device_total
          )

        true ->
          auto_select_ple_offload!(has_ple?, ple_store, store.total_bytes, device_total, nil)
      end

    if has_ple? and ple_store != :legacy_tables and not offload? do
      raise ArgumentError,
            "checkpoint uses ple-store.json super-shard layout which requires ple_offload: true or ple_mode: :auto / :offload"
    end

    {offload?, cache_mib}
  end

  defp policy_select_ple_offload!(false, _ple_store, _total_bytes, _policy, _device_total),
    do: {false, 0}

  defp policy_select_ple_offload!(
         true,
         ple_store,
         total_bytes,
         %MemoryPolicy{} = policy,
         device_total
       ) do
    cache_opt =
      case policy.overrides.ple_cache_mib do
        :auto -> nil
        m -> m
      end

    case policy.overrides.ple_offload do
      true ->
        resolve_ple_offload_opts!(true, cache_opt)

      false ->
        resolve_ple_offload_opts!(false, cache_opt)

      :auto ->
        budget = working_budget_bytes(policy, device_total)

        exceeds_budget? =
          budget > 0 and total_bytes > budget

        if ple_store != :legacy_tables or exceeds_budget? do
          resolve_ple_offload_opts!(true, cache_opt)
        else
          {false, 0}
        end
    end
  end

  defp working_budget_bytes(%MemoryPolicy{} = policy, _device_total) do
    case MemoryPolicy.effective_gpu_limit_bytes(policy) do
      0 -> 0
      n when is_integer(n) and n > 0 -> n
    end
  end

  defp working_budget_bytes(_nil, device_total) do
    if is_integer(device_total) and device_total > 0, do: trunc(device_total * 0.80), else: 0
  end

  defp auto_select_ple_offload!(false, _ple_store, _total_bytes, _budget_bytes, _cache_opt),
    do: {false, 0}

  defp auto_select_ple_offload!(true, ple_store, total_bytes, budget_bytes, cache_opt) do
    exceeds_working_set? =
      is_integer(budget_bytes) and budget_bytes > 0 and total_bytes > budget_bytes

    if ple_store != :legacy_tables or exceeds_working_set? do
      resolve_ple_offload_opts!(true, cache_opt)
    else
      {false, 0}
    end
  end

  ## Loading & Lifecycle

  @doc false
  def load_ple_gpu!(store, layer_idx, ple_idx, cfg, gpu_opts, io_concurrency) do
    pp = "model.layers.#{layer_idx}.ple"
    table_rows = Layout.ngram_head_vocab_sizes(cfg, ple_idx)
    mults = Layout.ngram_multipliers(cfg, ple_idx)
    head_dim = cfg.ple_head_dim
    ple_spec = Layout.tensor_quant_spec(cfg, "#{pp}.ple_embedding.ngram_embedding.0")

    unless ple_spec.bits == 4 and rem(head_dim, ple_spec.group_size) == 0 do
      raise ArgumentError,
            "GPU-resident PLE requires 4-bit tables with ple_head_dim (#{head_dim}) divisible by group_size (#{ple_spec.group_size}), got #{inspect(ple_spec)}"
    end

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
          h_spec = Layout.tensor_quant_spec(cfg, base)

          if h_spec != ple_spec do
            raise ArgumentError,
                  "GPU-resident PLE table #{base} spec #{inspect(h_spec)} does not match table 0 #{inspect(ple_spec)}"
          end

          {mw, ms, mb} =
            Checkpoint.validate_ple_table_meta!(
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

    arenas = Checkpoint.run_parallel_load!(pair_chunks, io_concurrency, load_pair)

    [kv_proj_qw, norm_key, norm_query, norm_conv, conv1d_w] =
      try do
        load_ple_proj_and_norms!(store, pp, cfg, gpu_opts)
      rescue
        e ->
          Checkpoint.deallocate_loaded_tensors(arenas)
          reraise e, __STACKTRACE__
      catch
        kind, reason ->
          Checkpoint.deallocate_loaded_tensors(arenas)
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
    table_rows = Layout.ngram_head_vocab_sizes(cfg, ple_idx)
    mults = Layout.ngram_multipliers(cfg, ple_idx)
    head_dim = cfg.ple_head_dim

    table_specs =
      table_rows
      |> Enum.with_index()
      |> Enum.map(fn {expected_rows, head_i} ->
        base = "#{pp}.ple_embedding.ngram_embedding.#{head_i}"
        spec = Layout.tensor_quant_spec(cfg, base)

        {mw, ms, mb} =
          Checkpoint.validate_ple_table_meta!(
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
        load_ple_proj_and_norms!(store, pp, cfg, gpu_opts)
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
    table_rows = Layout.ngram_head_vocab_sizes(cfg, ple_idx)
    mults = Layout.ngram_multipliers(cfg, ple_idx)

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
        load_ple_proj_and_norms!(store, pp, cfg, gpu_opts)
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

  defp load_ple_proj_and_norms!(store, pp, cfg, gpu_opts) do
    Checkpoint.load_seq_with_rollback!([
      fn -> Checkpoint.load_ple_kv_proj_gpu!(store, pp, cfg, gpu_opts) end,
      fn -> Checkpoint.load_norm_gpu!(store, "#{pp}.norm_key.weight", gpu_opts) end,
      fn -> Checkpoint.load_norm_gpu!(store, "#{pp}.norm_query.weight", gpu_opts) end,
      fn -> Checkpoint.load_norm_gpu!(store, "#{pp}.norm_conv.weight", gpu_opts) end,
      fn -> Safetensors.load_tensor_to_gpu!(store, "#{pp}.conv1d.weight", gpu_opts) end
    ])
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
  def tiered_stats(ple_entry) when is_map(ple_entry) do
    tables = entry_tables(ple_entry)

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

  @doc """
  Closes all storage-backed `TieredTable` handles held by `ple_map`.
  """
  def close_entries(ple_map) when is_map(ple_map) do
    Enum.each(ple_map, fn {_idx, entry} ->
      Enum.each(entry_tables(entry), fn
        %TieredTable{} = tt -> TieredTable.close(tt)
        _ -> :ok
      end)
    end)

    :ok
  end

  defp entry_tables(entry) when is_map(entry) do
    case Map.get(entry, :tiered_tables) do
      list when is_list(list) and list != [] ->
        list

      _ ->
        case Map.get(entry, :tiered_table) do
          %TieredTable{} = tt -> [tt]
          _ -> []
        end
    end
  end

  @doc false
  def offloaded?(ple_entry) when is_map(ple_entry) do
    Map.get(ple_entry, :offloaded?, false) == true
  end

  ## Host History & Opt-In Gather Span Collection

  @doc false
  def hist_key(%Nx.Tensor{data: %Backend{ref: ref}}), do: ref
  def hist_key(%Nx.Tensor{data: %Nx.BinaryBackend{state: bin}}), do: bin
  def hist_key(other), do: other

  @doc false
  def ensure_hist_cpu_seeded(caches, ple_map) do
    ple_hist_cpu = Map.get(caches, :ple_hist_cpu, %{})

    seeded =
      Enum.reduce(ple_map, ple_hist_cpu, fn {layer_idx, ple_entry}, acc ->
        if offloaded?(ple_entry) do
          {_pc, ph} = Map.fetch!(caches.ple, layer_idx)
          ph_key = hist_key(ph)

          case Map.get(acc, layer_idx) do
            {^ph_key, _pair} ->
              acc

            _ ->
              [p2, p1] = BufferChecks.read_tensor_flat_list_unpinned!(ph)
              Map.put(acc, layer_idx, {ph_key, {p2, p1}})
          end
        else
          acc
        end
      end)

    Map.put(caches, :ple_hist_cpu, seeded)
  end

  @doc """
  Runs `fun` with opt-in PLE storage gather timing collection enabled on the
  current process, returning `{result, spans}` where each span is
  `{t0_mono_ns, t1_mono_ns, before_stats, after_stats}` in chronological order.
  """
  def collect_gather_spans(fun) when is_function(fun, 0) do
    prev = Process.get(@trace_collector_key)
    Process.put(@trace_collector_key, [])

    try do
      res = fun.()
      spans = Process.get(@trace_collector_key, []) |> Enum.reverse()
      {res, spans}
    after
      if prev == nil do
        Process.delete(@trace_collector_key)
      else
        Process.put(@trace_collector_key, prev)
      end
    end
  end

  ## CPU N-Gram Hashing & Tiered Gather

  @doc false
  def ngram_rows_cpu(token_ids, {prev2, prev1}, opts)
      when is_list(token_ids) and is_integer(prev2) and is_integer(prev1) do
    eos = Keyword.fetch!(opts, :eos_token_id)
    h_per = Keyword.fetch!(opts, :heads_per_ngram)
    table_rows = Keyword.fetch!(opts, :ple_table_rows)
    [m0, m1, m2] = Layout.check_ple_ngram_opts!(opts)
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

  @doc false
  def ngram_rows_tree_cpu(token_ids, parents, {prev2, prev1}, opts)
      when is_list(token_ids) and is_list(parents) and is_integer(prev2) and is_integer(prev1) do
    eos = Keyword.fetch!(opts, :eos_token_id)
    h_per = Keyword.fetch!(opts, :heads_per_ngram)
    table_rows = Keyword.fetch!(opts, :ple_table_rows)
    [m0, m1, m2] = Layout.check_ple_ngram_opts!(opts)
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

  @doc false
  def gather_emb_cpu(cfg, ple_entry, ids_host, ids_gpu, ph, ple_hist_cpu, layer_idx) do
    token_ids =
      if is_list(ids_host) do
        ids_host
      else
        BufferChecks.read_tensor_flat_list_unpinned!(ids_gpu)
      end

    ph_key = hist_key(ph)
    hist_pair = resolve_hist_pair(ple_hist_cpu, layer_idx, ph, ph_key)

    {rows_bin, next_hist} =
      ngram_rows_cpu(token_ids, hist_pair, Layout.ple_opts_for(cfg, ple_entry))

    emb_bin = gather_rows_tiered!(ple_entry, rows_bin, cfg)

    emb =
      emb_bin
      |> Nx.from_binary({:bf, 16}, backend: Nx.BinaryBackend)
      |> Nx.reshape({1, length(token_ids), cfg.ple_embed_dim})

    {emb, Map.put(ple_hist_cpu, layer_idx, {ph_key, next_hist})}
  end

  @doc false
  def gather_emb_tree_cpu(cfg, ple_entry, tokens_list, parents_list, ph, ple_hist_cpu, idx) do
    ph_key = hist_key(ph)
    hist_pair = resolve_hist_pair(ple_hist_cpu, idx, ph, ph_key)

    rows_bin =
      ngram_rows_tree_cpu(
        tokens_list,
        parents_list,
        hist_pair,
        Layout.ple_opts_for(cfg, ple_entry)
      )

    emb_bin = gather_rows_tiered!(ple_entry, rows_bin, cfg)

    emb_bin
    |> Nx.from_binary({:bf, 16}, backend: Nx.BinaryBackend)
    |> Nx.reshape({1, length(tokens_list), cfg.ple_embed_dim})
  end

  defp resolve_hist_pair(ple_hist_cpu, idx, ph, ph_key) do
    case Map.get(ple_hist_cpu, idx) do
      {^ph_key, pair} ->
        pair

      _ ->
        [p2, p1] = BufferChecks.read_tensor_flat_list_unpinned!(ph)
        {p2, p1}
    end
  end

  ## Unified Layer Execution Helpers

  @doc false
  def apply_step(h, idx, cfg, ple_map, ple_fns, ids_host, ids_gpu, ple_acc, ple_hist_acc) do
    case Map.fetch(ple_map, idx) do
      {:ok, ple_entry} ->
        {pc, ph} = Map.fetch!(ple_acc, idx)
        ple_fn = Map.fetch!(ple_fns, idx)

        if offloaded?(ple_entry) do
          {emb, ple_hist_next} =
            gather_emb_cpu(cfg, ple_entry, ids_host, ids_gpu, ph, ple_hist_acc, idx)

          {h_p, pc_n} =
            ple_fn.(Nx.donatable(h), emb, Nx.donatable(pc), ple_entry.weights)

          {h_p, Map.put(ple_acc, idx, {pc_n, ph}), ple_hist_next, true}
        else
          {h_p, pc_n, ph_n} =
            ple_fn.(
              Nx.donatable(h),
              ids_gpu,
              Nx.donatable(pc),
              Nx.donatable(ph),
              ple_entry.weights
            )

          {h_p, Map.put(ple_acc, idx, {pc_n, ph_n}), ple_hist_acc, true}
        end

      :error ->
        {h, ple_acc, ple_hist_acc, false}
    end
  end

  @doc false
  def apply_verify_step(
        h,
        idx,
        cfg,
        ple_map,
        ple_ver_fns,
        tokens_host,
        parents_host,
        ids_gpu,
        parents_gpu,
        caches_ple,
        ple_hist_cpu,
        ple_t_acc
      ) do
    case Map.fetch(ple_map, idx) do
      {:ok, ple_entry} ->
        {pc, ph} = Map.fetch!(caches_ple, idx)
        ple_fn = Map.fetch!(ple_ver_fns, idx)
        pci_buf = Map.fetch!(ple_t_acc, idx)

        {h_p, pci_n} =
          if offloaded?(ple_entry) do
            emb =
              gather_emb_tree_cpu(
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
  end

  @doc false
  def apply_commit_step(
        idx,
        ple_map,
        sp,
        ids_gpu,
        path_with_len_gpu,
        accepted_tokens_host,
        spec_tapes_ple,
        ple_acc,
        ple_hist_acc
      ) do
    case Map.fetch(ple_map, idx) do
      {:ok, ple_entry} ->
        {pc, ph} = Map.fetch!(ple_acc, idx)
        pci = Map.fetch!(spec_tapes_ple, idx)

        if offloaded?(ple_entry) do
          pc_n = sp.ple_commit_offload_fn.(pci, Nx.donatable(pc), path_with_len_gpu)
          ph_key = hist_key(ph)
          {p2, p1} = resolve_hist_pair(ple_hist_acc, idx, ph, ph_key)

          next_pair =
            Enum.reduce(accepted_tokens_host, {p2, p1}, fn tok, {_old2, old1} ->
              {old1, tok}
            end)

          {Map.put(ple_acc, idx, {pc_n, ph}), Map.put(ple_hist_acc, idx, {ph_key, next_pair})}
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
  end

  ## TieredTable Row Gathering

  defp gather_rows_tiered!(ple_entry, rows_bin, cfg) do
    case Process.get(@trace_collector_key) do
      nil ->
        do_gather_rows_tiered!(ple_entry, rows_bin, cfg)

      acc when is_list(acc) ->
        st0 = tiered_stats(ple_entry)
        t0 = System.monotonic_time(:nanosecond)
        out = do_gather_rows_tiered!(ple_entry, rows_bin, cfg)
        t1 = max(t0, System.monotonic_time(:nanosecond))
        st1 = tiered_stats(ple_entry)
        Process.put(@trace_collector_key, [{t0, t1, st0, st1} | acc])
        out
    end
  end

  defp do_gather_rows_tiered!(%{ple_format: :ple_store} = ple_entry, rows_bin, cfg) do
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

  defp do_gather_rows_tiered!(ple_entry, rows_bin, _cfg) do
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
end
