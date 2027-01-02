defmodule DarkFlameMaster.Benchmarks.LLM.Qwen4.ExpertOffload do
  @moduledoc """
  Separated storage-backed Mixture-of-Experts execution path for Qwen4 built on
  `DarkFlameMaster.TieredTable.ExpertSelection` and
  `DarkFlameMaster.TieredTable.ExpertSlots`.

  Offloaded MoE layers keep attention, hyper-connections, router, and shared
  expert weights resident on GPU while streaming packed `W3`, `W4`, `W6`, or
  `W8` routed expert slabs directly from storage (`F_NOCACHE=1`, `16 KiB`
  aligned reads) into reusable per-signature `ExpertSlots` GPU buffers.

  Each offloaded layer runs an overlapped execution contract:

    1. Attention, hyper-connections, and router produce top-k expert IDs and
       normalized routing weights without mutating caller KV or GDN state.
    2. `ExpertSelection.prepare/3` classifies SLRU-resident vs cold experts in
       one pass with zero redundant host deduplication or index allocations.
    3. `ExpertSlots` launches an asynchronous direct-to-GPU cold slab gather on
       a dedicated per-slot `MTLSharedEvent` and monotonic generation while the
       GPU executes resident experts and the shared expert in parallel.
    4. An explicit I/O failure boundary (`ExpertSlots.await_slot_ready/3`)
       verifies cold slab completion before dispatching cold expert matmuls or
       the single ordered combine and hyper-connection inject, aborting cleanly
       on storage errors without consuming uninitialized weights or mutating
       caller KV/GDN/PLE state.
    5. An explicit GPU stream completion fence (`ExpertSlots.release_slot/3`)
       synchronizes the consuming GPU stream before releasing any slot back to
       `:idle` for reuse.
  """

  import Nx.Defn

  alias Benchmarks.LLM.Safetensors
  alias DarkFlameMaster.{Backend, GPU, NN, Quantization, QuantizedWeight, TieredTable}
  alias DarkFlameMaster.TieredTable.{ExpertSelection, ExpertSlots}
  alias DarkFlameMaster.Benchmarks.LLM.Qwen4.{Checkpoint, Layout, PLE}

  @default_cache_mib 256
  @default_io_threads 2
  @default_slot_count 2

  ## Option Resolution & Introspection

  @doc """
  Resolves and validates opt-in expert offload options for `Qwen4.load_model!/2`.

  Supported options:

    * `:expert_offload` - `false` (default), `true` / `:all` (offload all layers),
      or a list of unique 0-based layer indices
    * `:expert_cache_mib` - total host SLRU cache MiB shared across offloaded
      layers (default `256` when enabled, `0` disables host caching)
    * `:expert_io_threads` - bounded worker thread count per offloaded handle
      (default `2`, range `0..16`)
    * `:expert_nocache` - enable `F_NOCACHE=1` direct aligned storage reads on
      macOS (default `true`)
    * `:expert_eviction_policy` - `:slru` (default) or `:lru`
  """
  def resolve_offload_opts!(opts, num_layers)
      when is_list(opts) and is_integer(num_layers) and num_layers >= 1 do
    raw_offload = Keyword.get(opts, :expert_offload, false)
    raw_cache_mib = Keyword.get(opts, :expert_cache_mib)
    raw_io_threads = Keyword.get(opts, :expert_io_threads, @default_io_threads)
    nocache? = Keyword.get(opts, :expert_nocache, true)
    policy = Keyword.get(opts, :expert_eviction_policy, :slru)

    unless is_boolean(nocache?) do
      raise ArgumentError, ":expert_nocache must be a boolean, got #{inspect(nocache?)}"
    end

    unless policy in [:slru, :lru] do
      raise ArgumentError,
            ":expert_eviction_policy must be :slru or :lru, got #{inspect(policy)}"
    end

    unless is_integer(raw_io_threads) and raw_io_threads >= 0 and raw_io_threads <= 16 do
      raise ArgumentError,
            ":expert_io_threads must be an integer in 0..16, got #{inspect(raw_io_threads)}"
    end

    layer_ids =
      case raw_offload do
        false ->
          []

        nil ->
          []

        true ->
          Enum.to_list(0..(num_layers - 1))

        :all ->
          Enum.to_list(0..(num_layers - 1))

        [] ->
          []

        list when is_list(list) ->
          Enum.each(list, fn idx ->
            unless is_integer(idx) and idx >= 0 and idx < num_layers do
              raise ArgumentError,
                    ":expert_offload layer index #{inspect(idx)} out of bounds for num_hidden_layers=#{num_layers}"
            end
          end)

          if length(Enum.uniq(list)) != length(list) do
            raise ArgumentError,
                  ":expert_offload layer indices must be unique, got #{inspect(list)}"
          end

          Enum.sort(list)

        other ->
          raise ArgumentError,
                "invalid :expert_offload #{inspect(other)} (expected false, true, :all, or list of 0-based layer indices)"
      end

    if layer_ids == [] do
      if is_integer(raw_cache_mib) and raw_cache_mib > 0 do
        raise ArgumentError,
              "cannot set :expert_cache_mib (#{raw_cache_mib}) when :expert_offload is disabled"
      end

      %{
        enabled?: false,
        layers: [],
        layer_cache_mib: %{},
        cache_mib: 0,
        io_threads: raw_io_threads,
        nocache: nocache?,
        eviction_policy: policy
      }
    else
      total_mib =
        case raw_cache_mib do
          nil -> @default_cache_mib
          m when is_integer(m) and m >= 0 -> m
          other -> raise ArgumentError, "invalid :expert_cache_mib #{inspect(other)}"
        end

      per_layer_mibs = split_cache_mib(total_mib, length(layer_ids))

      layer_cache_mib =
        Enum.zip(layer_ids, per_layer_mibs)
        |> Map.new()

      %{
        enabled?: true,
        layers: layer_ids,
        layer_cache_mib: layer_cache_mib,
        cache_mib: total_mib,
        io_threads: raw_io_threads,
        nocache: nocache?,
        eviction_policy: policy
      }
    end
  end

  @doc """
  Returns `true` if `layer_weights` represents an offloaded MoE layer.
  """
  def offloaded_layer?({_attn_hc, _attn_w, _mlp_hc, {:offloaded_moe, _rw, _meta, _sw}}), do: true
  def offloaded_layer?(_), do: false

  @doc """
  Returns `true` if `model` has one or more offloaded MoE layers.
  """
  def any_offloaded?(%{layers: layers}) when is_list(layers) do
    Enum.any?(layers, &offloaded_layer?/1)
  end

  def any_offloaded?(_), do: false

  @doc """
  Returns the sorted list of 0-based offloaded MoE layer indices in `model`.
  """
  def offloaded_layer_indices(%{layers: layers}) when is_list(layers) do
    layers
    |> Enum.with_index()
    |> Enum.flat_map(fn {lw, idx} -> if offloaded_layer?(lw), do: [idx], else: [] end)
  end

  def offloaded_layer_indices(_), do: []

  @doc """
  Returns the `TieredTable` handle backing offloaded layer `layer_idx`, or `nil`
  if that layer is GPU-resident.
  """
  def layer_table(%{layers: layers}, layer_idx)
      when is_list(layers) and is_integer(layer_idx) and layer_idx >= 0 do
    case Enum.at(layers, layer_idx) do
      {_attn_hc, _attn_w, _mlp_hc, {:offloaded_moe, _rw, %{table: %TieredTable{} = tt}, _sw}} ->
        tt

      _ ->
        nil
    end
  end

  def layer_table(_, _), do: nil

  @doc """
  Closes all storage-backed MoE `TieredTable` handles held by `model`.
  """
  def close_model(%{layers: layers}) when is_list(layers) do
    Enum.each(layers, fn
      {_attn_hc, _attn_w, _mlp_hc, {:offloaded_moe, _rw, %{table: %TieredTable{} = tt}, _sw}} ->
        TieredTable.close(tt)

      _ ->
        :ok
    end)

    :ok
  end

  def close_model(_), do: :ok

  @doc """
  Returns aggregated `TieredTable.stats/1` across all offloaded MoE layers in `model`.
  """
  def tiered_stats(%{layers: layers}) when is_list(layers) do
    init = %{
      layers: 0,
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

    Enum.reduce(layers, init, fn
      {_attn_hc, _attn_w, _mlp_hc, {:offloaded_moe, _rw, %{table: %TieredTable{} = tt}, _sw}},
      acc ->
        st = TieredTable.stats(tt)

        %{
          layers: acc.layers + 1,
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

      _, acc ->
        acc
    end)
  end

  def tiered_stats(_), do: nil

  ## Checkpoint Loading for Offloaded MoE Layers

  @doc false
  def load_layer_moe!(store, layer_idx, prefix, cfg, gpu_opts, offload_cfg) do
    cache_mib = Map.fetch!(offload_cfg.layer_cache_mib, layer_idx)
    {expert_specs, spec_sig} = build_expert_specs!(store, prefix, cfg)

    [router_w, shared_gate_up_qw, shared_down_qw, shared_gate_qw, table] =
      loaded =
      Checkpoint.load_seq_with_rollback!([
        fn -> Checkpoint.load_dense_or_dequant_gpu!(store, prefix <> ".gate", cfg, gpu_opts) end,
        fn ->
          Checkpoint.load_fused_qw_gpu!(
            store,
            [prefix <> ".shared_expert.gate_proj", prefix <> ".shared_expert.up_proj"],
            cfg,
            gpu_opts,
            [cfg.shared_expert_intermediate_size, cfg.shared_expert_intermediate_size],
            cfg.hidden_size
          )
        end,
        fn ->
          Checkpoint.load_qw_gpu!(store, prefix <> ".shared_expert.down_proj", cfg, gpu_opts)
        end,
        fn ->
          if Map.has_key?(store.entries, prefix <> ".shared_expert_gate.scales") do
            Checkpoint.load_qw_gpu!(store, prefix <> ".shared_expert_gate", cfg, gpu_opts)
          else
            Safetensors.load_tensor_to_gpu!(
              store,
              prefix <> ".shared_expert_gate.weight",
              gpu_opts
            )
          end
        end,
        fn ->
          TieredTable.open_experts!(expert_specs,
            cache_mib: cache_mib,
            nocache: offload_cfg.nocache,
            io_threads: offload_cfg.io_threads,
            eviction_policy: offload_cfg.eviction_policy
          )
        end
      ])

    try do
      validate_offloaded_moe_shapes!(
        prefix,
        router_w,
        shared_gate_up_qw,
        shared_down_qw,
        shared_gate_qw,
        cfg
      )

      {:offloaded_moe, router_w, %{table: table, layer_idx: layer_idx, spec_sig: spec_sig},
       {shared_gate_up_qw, shared_down_qw, shared_gate_qw}}
    rescue
      e ->
        Checkpoint.deallocate_loaded_tensors(loaded)
        reraise e, __STACKTRACE__
    catch
      kind, reason ->
        Checkpoint.deallocate_loaded_tensors(loaded)
        :erlang.raise(kind, reason, __STACKTRACE__)
    end
  end

  @doc false
  def build_expert_specs!(store, prefix, cfg) do
    entries = store.entries
    exp = cfg.num_experts
    h = cfg.hidden_size
    moe_inter = cfg.moe_intermediate_size

    defs = [
      {prefix <> ".switch_mlp.gate_proj", moe_inter, h},
      {prefix <> ".switch_mlp.up_proj", moe_inter, h},
      {prefix <> ".switch_mlp.down_proj", h, moe_inter}
    ]

    {specs_rev, qspecs_rev} =
      Enum.reduce(defs, {[], []}, fn {proj_prefix, out_f, in_f}, {s_acc, q_acc} ->
        qspec = Layout.tensor_quant_spec(cfg, proj_prefix)
        mw = Map.fetch!(entries, proj_prefix <> ".weight")
        ms = Map.fetch!(entries, proj_prefix <> ".scales")

        mb =
          if qspec.mode == :affine, do: Map.fetch!(entries, proj_prefix <> ".biases"), else: nil

        w_path = Map.get(mw, :real_path, mw.shard)
        s_path = Map.get(ms, :real_path, ms.shard)
        b_path = if mb != nil, do: Map.get(mb, :real_path, mb.shard), else: nil

        spec = %{
          w_path: w_path,
          w_offset: mw.offset,
          s_path: s_path,
          s_offset: ms.offset,
          b_path: b_path,
          b_offset: if(mb != nil, do: mb.offset, else: nil),
          experts: exp,
          out_features: out_f,
          in_features: in_f,
          bits: qspec.bits,
          group_size: qspec.group_size,
          mode: qspec.mode,
          type: ms.nx_type
        }

        {[spec | s_acc], [{qspec.bits, qspec.group_size, qspec.mode, ms.nx_type} | q_acc]}
      end)

    specs = Enum.reverse(specs_rev)
    spec_sig = {exp, moe_inter, h, Enum.reverse(qspecs_rev)}
    {specs, spec_sig}
  end

  defp validate_offloaded_moe_shapes!(
         prefix,
         router_w,
         shared_gate_up_qw,
         shared_down_qw,
         shared_gate_qw,
         cfg
       ) do
    exp = cfg.num_experts
    h = cfg.hidden_size
    sh_inter = cfg.shared_expert_intermediate_size

    if router_w.shape != {exp, h} do
      raise ArgumentError,
            "#{prefix}.gate.weight shape mismatch: got #{inspect(router_w.shape)}, expected {#{exp}, #{h}}"
    end

    for {name, qw, expected_shape} <- [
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

  defp split_cache_mib(0, n), do: List.duplicate(0, n)

  defp split_cache_mib(total_mib, n) when is_integer(total_mib) and total_mib > 0 and n >= 1 do
    base = div(total_mib, n)
    rem_m = rem(total_mib, n)
    for i <- 0..(n - 1), do: base + if(i < rem_m, do: 1, else: 0)
  end

  ## Core Offloaded MoE Nx.defn Primitives

  defnp split_swiglu(gate_up) do
    half = div(Nx.axis_size(gate_up, -1), 2)
    g = Nx.slice_along_axis(gate_up, 0, half, axis: -1)
    u = Nx.slice_along_axis(gate_up, half, half, axis: -1)
    g * Nx.sigmoid(g) * u
  end

  deftransformp project_shared_gate(x2d, %QuantizedWeight{} = qw) do
    Quantization.matmul(x2d, qw)
  end

  deftransformp project_shared_gate(x2d, %Nx.Tensor{} = w) do
    Nx.dot(x2d, [-1], w, [-1])
  end

  defnp shared_expert_gated(x2d, {shared_gate_up_qw, shared_down_qw, shared_gate_qw}) do
    sh_mid = Quantization.matmul(x2d, shared_gate_up_qw) |> split_swiglu()
    sh_out = Quantization.matmul(sh_mid, shared_down_qw)
    sh_gate = Nx.sigmoid(project_shared_gate(x2d, shared_gate_qw))
    Nx.multiply(sh_gate, sh_out)
  end

  defnp hc_inject_op(hyper, sub_out, down, opts) do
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

  @doc false
  defn moe_route(x_mlp, router_w, opts \\ []) do
    d = opts[:hidden_size]
    top_k = opts[:num_experts_per_tok]
    {b, t, _} = Nx.shape(x_mlp)
    x2d = Nx.reshape(x_mlp, {b * t, d})

    logits = Nx.dot(Nx.as_type(x2d, :f32), [1], Nx.as_type(router_w, :f32), [1])
    {vals, idx} = Nx.top_k(logits, k: top_k)
    vm = Nx.reduce_max(vals, axes: [-1], keep_axes: true)
    ve = Nx.exp(Nx.subtract(vals, vm))
    wts = Nx.divide(ve, Nx.sum(ve, axes: [-1], keep_axes: true))
    {idx, wts}
  end

  @doc false
  defn moe_all_resident_combine(
         h1,
         x_mlp,
         inj_mlp,
         local_all,
         wts,
         slot_gate,
         slot_up,
         slot_down,
         shared_w,
         opts \\ []
       ) do
    d = opts[:hidden_size]
    {b, t, _} = Nx.shape(x_mlp)
    x2d = Nx.reshape(x_mlp, {b * t, d})
    sh_gated = shared_expert_gated(x2d, shared_w)

    g = Quantization.gather_matmul(x2d, slot_gate, local_all)
    u = Quantization.gather_matmul(x2d, slot_up, local_all)
    mid = Nx.multiply(Nx.multiply(g, Nx.sigmoid(g)), u)
    down = Quantization.gather_matmul(mid, slot_down, local_all)

    combined =
      Nx.sum(Nx.multiply(Nx.as_type(down, :f32), Nx.new_axis(wts, -1)), axes: [1])
      |> Nx.as_type(:bf16)

    out2d = Nx.add(combined, sh_gated)
    hc_inject_op(h1, Nx.reshape(out2d, {b, t, d}), inj_mlp, opts)
  end

  @doc false
  defn moe_shared_only(x_mlp, shared_w, opts \\ []) do
    d = opts[:hidden_size]
    {b, t, _} = Nx.shape(x_mlp)
    x2d = Nx.reshape(x_mlp, {b * t, d})
    shared_expert_gated(x2d, shared_w)
  end

  @doc false
  defn moe_cold_from_shared_combine(
         h1,
         x_mlp,
         inj_mlp,
         sh_gated,
         local_miss,
         wts,
         slot_gate,
         slot_up,
         slot_down,
         opts \\ []
       ) do
    d = opts[:hidden_size]
    {b, t, _} = Nx.shape(x_mlp)
    x2d = Nx.reshape(x_mlp, {b * t, d})

    g = Quantization.gather_matmul(x2d, slot_gate, local_miss)
    u = Quantization.gather_matmul(x2d, slot_up, local_miss)
    mid = Nx.multiply(Nx.multiply(g, Nx.sigmoid(g)), u)
    down = Quantization.gather_matmul(mid, slot_down, local_miss)

    combined =
      Nx.sum(Nx.multiply(Nx.as_type(down, :f32), Nx.new_axis(wts, -1)), axes: [1])
      |> Nx.as_type(:bf16)

    out2d = Nx.add(combined, sh_gated)
    hc_inject_op(h1, Nx.reshape(out2d, {b, t, d}), inj_mlp, opts)
  end

  @doc false
  defn moe_resident_and_shared(
         x_mlp,
         local_res,
         res_gate,
         res_up,
         res_down,
         shared_w,
         opts \\ []
       ) do
    d = opts[:hidden_size]
    {b, t, _} = Nx.shape(x_mlp)
    x2d = Nx.reshape(x_mlp, {b * t, d})
    sh_gated = shared_expert_gated(x2d, shared_w)

    g = Quantization.gather_matmul(x2d, res_gate, local_res)
    u = Quantization.gather_matmul(x2d, res_up, local_res)
    mid = Nx.multiply(Nx.multiply(g, Nx.sigmoid(g)), u)
    down_res = Quantization.gather_matmul(mid, res_down, local_res)
    {down_res, sh_gated}
  end

  @doc false
  defn moe_cold_merge_combine(
         h1,
         x_mlp,
         inj_mlp,
         down_res,
         sh_gated,
         local_res,
         local_miss,
         wts,
         cold_gate,
         cold_up,
         cold_down,
         opts \\ []
       ) do
    d = opts[:hidden_size]
    {b, t, _} = Nx.shape(x_mlp)
    x2d = Nx.reshape(x_mlp, {b * t, d})

    g = Quantization.gather_matmul(x2d, cold_gate, local_miss)
    u = Quantization.gather_matmul(x2d, cold_up, local_miss)
    mid = Nx.multiply(Nx.multiply(g, Nx.sigmoid(g)), u)
    down_cold = Quantization.gather_matmul(mid, cold_down, local_miss)

    is_res =
      local_res
      |> Nx.greater_equal(0)
      |> Nx.new_axis(-1)
      |> Nx.broadcast(Nx.shape(down_res))

    down = Nx.select(is_res, down_res, down_cold)

    combined =
      Nx.sum(Nx.multiply(Nx.as_type(down, :f32), Nx.new_axis(wts, -1)), axes: [1])
      |> Nx.as_type(:bf16)

    out2d = Nx.add(combined, sh_gated)
    hc_inject_op(h1, Nx.reshape(out2d, {b, t, d}), inj_mlp, opts)
  end

  @doc false
  defn moe_shared_inject(h1, x_mlp, inj_mlp, shared_w, opts \\ []) do
    d = opts[:hidden_size]
    {b, t, _} = Nx.shape(x_mlp)
    x2d = Nx.reshape(x_mlp, {b * t, d})
    sh_gated = shared_expert_gated(x2d, shared_w)
    hc_inject_op(h1, Nx.reshape(sh_gated, {b, t, d}), inj_mlp, opts)
  end

  ## Signature-Grouped Compilation & Slot Pool Allocation

  @doc false
  def compile_decode(model, max_seq, compile_opts, compile_sparse?, kernels) do
    if not any_offloaded?(model) do
      nil
    else
      cfg = model.config
      device_id = Keyword.fetch!(compile_opts, :device_id)
      slot_cap = min(cfg.num_experts_per_tok, cfg.num_experts)
      slots_by_sig = allocate_slot_pools!(model, slot_cap, device_id)

      ro_st = ro_layer_state_templates(cfg, max_seq)
      b_opts = Layout.base_opts(cfg)
      dense_opts = Keyword.put(b_opts, :sparse?, false)
      sparse_opts = Keyword.put(b_opts, :sparse?, true)

      ple_dec_fns = compile_ro_ple_fns(model, 1, ro_st, compile_opts, kernels)

      dense_by_layer =
        compile_layers_for_seq(
          model,
          1,
          false,
          false,
          ro_st,
          b_opts,
          dense_opts,
          slots_by_sig,
          compile_opts,
          kernels
        )

      sparse_by_layer =
        if compile_sparse? do
          compile_layers_for_seq(
            model,
            1,
            true,
            false,
            ro_st,
            b_opts,
            sparse_opts,
            slots_by_sig,
            compile_opts,
            kernels
          )
        else
          nil
        end

      %{
        slot_cap: slot_cap,
        slots_by_sig: slots_by_sig,
        dense_by_layer: dense_by_layer,
        sparse_by_layer: sparse_by_layer,
        ple_dec_fns: ple_dec_fns
      }
    end
  end

  @doc false
  def compile_prefill(
        model,
        max_seq,
        seq,
        sparse?,
        prune_last?,
        decode_offload,
        compile_opts,
        kernels
      ) do
    if not any_offloaded?(model) do
      nil
    else
      cfg = model.config
      device_id = Keyword.fetch!(compile_opts, :device_id)
      slot_cap = min(seq * cfg.num_experts_per_tok, cfg.num_experts)

      slots_by_sig =
        if decode_offload != nil and decode_offload.slot_cap >= slot_cap do
          decode_offload.slots_by_sig
        else
          allocate_slot_pools!(model, slot_cap, device_id)
        end

      ro_st = ro_layer_state_templates(cfg, max_seq)
      b_opts = Layout.base_opts(cfg)
      qsa_opts = Keyword.put(b_opts, :sparse?, sparse?)

      ple_fns = compile_ro_ple_fns(model, seq, ro_st, compile_opts, kernels)

      layer_fns =
        compile_layers_for_seq(
          model,
          seq,
          sparse?,
          false,
          ro_st,
          b_opts,
          qsa_opts,
          slots_by_sig,
          compile_opts,
          kernels
        )

      last_idx = cfg.num_hidden_layers - 1

      last_layer_fn =
        if prune_last? do
          last_lt = Enum.at(cfg.layer_types, last_idx)
          last_lw = Enum.at(model.layers, last_idx)
          last_b_opts = Keyword.put(b_opts, :last_token_only?, true)
          last_qsa_opts = Keyword.put(qsa_opts, :last_token_only?, true)

          compile_single_layer(
            last_lt,
            last_lw,
            seq,
            1,
            ro_st,
            last_b_opts,
            last_qsa_opts,
            slots_by_sig,
            compile_opts,
            kernels
          )
        else
          nil
        end

      %{
        slot_cap: slot_cap,
        slots_by_sig: slots_by_sig,
        layer_fns: layer_fns,
        last_layer_fn: last_layer_fn,
        ple_fns: ple_fns,
        prune_last?: prune_last?
      }
    end
  end

  defp allocate_slot_pools!(model, slot_cap, device_id) do
    Enum.reduce(model.layers, %{}, fn
      {_attn_hc, _attn_w, _mlp_hc, {:offloaded_moe, _rw, %{table: table, spec_sig: sig}, _sw}},
      acc ->
        if Map.has_key?(acc, sig) do
          acc
        else
          pool =
            ExpertSlots.new!(table, slot_cap,
              count: @default_slot_count,
              table: :all,
              device_id: device_id
            )

          Map.put(acc, sig, pool)
        end

      _, acc ->
        acc
    end)
  end

  defp ro_layer_state_templates(cfg, max_seq) do
    conv_dim =
      cfg.linear_num_key_heads * cfg.linear_key_head_dim * 2 +
        cfg.linear_num_value_heads * cfg.linear_value_head_dim

    %{
      gdn_conv: Nx.template({1, cfg.linear_conv_kernel_dim - 1, conv_dim}, :bf16),
      gdn_rec:
        Nx.template(
          {1, cfg.linear_num_value_heads, cfg.linear_value_head_dim, cfg.linear_key_head_dim},
          :f32
        ),
      qsa_kv: Nx.template({1, cfg.num_key_value_heads, max_seq, cfg.head_dim}, :bf16),
      idx_k: Nx.template({1, max_seq, cfg.indexer_head_dim}, :bf16),
      ple_conv: Nx.template({1, cfg.ple_short_conv_state_len, cfg.hc_dim}, :bf16),
      ple_hist: Nx.template({1, 2}, :s64)
    }
  end

  defp compile_ro_ple_fns(model, seq, ro_st, compile_opts, kernels) do
    cfg = model.config
    h_tmpl = Nx.template({1, seq, cfg.hc_dim}, :bf16)
    ids_tmpl = Nx.template({1, seq}, :s64)
    emb_tmpl = Nx.template({1, seq, cfg.ple_embed_dim}, :bf16)

    Map.new(model.ple, fn {layer_idx, ple_entry} ->
      p_opts = Layout.ple_opts_for(cfg, ple_entry)
      w_ple_tmpl = Nx.to_template(ple_entry.weights)

      compiled =
        if PLE.offloaded?(ple_entry) do
          DarkFlameMaster.compile(
            fn h, emb, pc, pw -> kernels.ple_block_from_emb.(h, emb, pc, pw, p_opts) end,
            [h_tmpl, emb_tmpl, ro_st.ple_conv, w_ple_tmpl],
            compile_opts
          )
        else
          DarkFlameMaster.compile(
            fn h, ids, pc, ph, pw -> kernels.ple_block.(h, ids, pc, ph, pw, p_opts) end,
            [h_tmpl, ids_tmpl, ro_st.ple_conv, ro_st.ple_hist, w_ple_tmpl],
            compile_opts
          )
        end

      {layer_idx, compiled}
    end)
  end

  defp compile_layers_for_seq(
         model,
         seq,
         _sparse?,
         prune_last?,
         ro_st,
         b_opts,
         qsa_opts,
         slots_by_sig,
         compile_opts,
         kernels
       ) do
    t_eff = if prune_last?, do: 1, else: seq

    entries =
      Enum.zip([model.config.layer_types, model.layers])
      |> Enum.map(fn {lt, lw} -> {lt, Layout.layer_signature(lw, lt), lw} end)

    fns_by_sig =
      Enum.reduce(entries, %{}, fn {lt, sig, lw}, acc ->
        if Map.has_key?(acc, sig) do
          acc
        else
          compiled =
            compile_single_layer(
              lt,
              lw,
              seq,
              t_eff,
              ro_st,
              b_opts,
              qsa_opts,
              slots_by_sig,
              compile_opts,
              kernels
            )

          Map.put(acc, sig, compiled)
        end
      end)

    entries
    |> Enum.map(fn {_lt, sig, _lw} -> Map.fetch!(fns_by_sig, sig) end)
    |> List.to_tuple()
  end

  defp compile_single_layer(
         lt,
         {attn_hc, attn_w, mlp_hc, {:offloaded_moe, router_w, %{spec_sig: spec_sig}, shared_w}},
         seq,
         t_eff,
         ro_st,
         b_opts,
         qsa_opts,
         slots_by_sig,
         compile_opts,
         kernels
       ) do
    d = Keyword.fetch!(b_opts, :hidden_size)
    hc_dim = Keyword.fetch!(b_opts, :hc_count) * d
    hc_lowrank = Keyword.fetch!(b_opts, :hc_lowrank)
    hc_count = Keyword.fetch!(b_opts, :hc_count)
    top_k = Keyword.fetch!(b_opts, :num_experts_per_tok)
    last_only? = Keyword.get(b_opts, :last_token_only?, false)

    h_in_tmpl = Nx.template({1, seq, hc_dim}, :bf16)
    h1_tmpl = Nx.template({1, t_eff, hc_dim}, :bf16)
    x_mlp_tmpl = Nx.template({1, t_eff, d}, :bf16)
    inj_mlp_tmpl = Nx.template({1, t_eff, hc_lowrank + hc_count}, :bf16)
    pos_tmpl = Nx.template({}, :s64)
    local_idx_tmpl = Nx.template({t_eff, top_k}, :s32)
    wts_tmpl = Nx.template({t_eff, top_k}, :f32)
    down_res_tmpl = Nx.template({t_eff, top_k, d}, :bf16)
    sh_gated_tmpl = Nx.template({t_eff, d}, :bf16)

    attn_router_w_tmpl = Nx.to_template({attn_hc, attn_w, mlp_hc, router_w})
    shared_w_tmpl = Nx.to_template(shared_w)
    pool = Map.fetch!(slots_by_sig, spec_sig)
    [sg, su, sd] = ExpertSlots.slot_weights(pool, 0)
    sg_tmpl = Nx.to_template(sg)
    su_tmpl = Nx.to_template(su)
    sd_tmpl = Nx.to_template(sd)

    attn_router_fun = build_attn_router_fun(lt, kernels, b_opts, qsa_opts, last_only?)

    attn_router_fn =
      case lt do
        :linear_attention ->
          DarkFlameMaster.compile(
            attn_router_fun,
            [h_in_tmpl, ro_st.gdn_conv, ro_st.gdn_rec, attn_router_w_tmpl],
            compile_opts
          )

        :full_attention ->
          DarkFlameMaster.compile(
            attn_router_fun,
            [
              h_in_tmpl,
              ro_st.qsa_kv,
              ro_st.qsa_kv,
              ro_st.idx_k,
              ro_st.idx_k,
              pos_tmpl,
              attn_router_w_tmpl
            ],
            compile_opts
          )
      end

    all_resident_fn =
      DarkFlameMaster.compile(
        fn h1, xm, im, l_all, wts, g_qw, u_qw, d_qw, sw ->
          moe_all_resident_combine(h1, xm, im, l_all, wts, g_qw, u_qw, d_qw, sw, b_opts)
        end,
        [
          h1_tmpl,
          x_mlp_tmpl,
          inj_mlp_tmpl,
          local_idx_tmpl,
          wts_tmpl,
          sg_tmpl,
          su_tmpl,
          sd_tmpl,
          shared_w_tmpl
        ],
        compile_opts
      )

    shared_only_fn =
      DarkFlameMaster.compile(
        fn xm, sw -> moe_shared_only(xm, sw, b_opts) end,
        [x_mlp_tmpl, shared_w_tmpl],
        compile_opts
      )

    cold_from_shared_fn =
      DarkFlameMaster.compile(
        fn h1, xm, im, sh_g, l_miss, wts, g_qw, u_qw, d_qw ->
          moe_cold_from_shared_combine(h1, xm, im, sh_g, l_miss, wts, g_qw, u_qw, d_qw, b_opts)
        end,
        [
          h1_tmpl,
          x_mlp_tmpl,
          inj_mlp_tmpl,
          sh_gated_tmpl,
          local_idx_tmpl,
          wts_tmpl,
          sg_tmpl,
          su_tmpl,
          sd_tmpl
        ],
        compile_opts
      )

    resident_and_shared_fn =
      DarkFlameMaster.compile(
        fn xm, l_res, g_qw, u_qw, d_qw, sw ->
          moe_resident_and_shared(xm, l_res, g_qw, u_qw, d_qw, sw, b_opts)
        end,
        [x_mlp_tmpl, local_idx_tmpl, sg_tmpl, su_tmpl, sd_tmpl, shared_w_tmpl],
        compile_opts
      )

    cold_merge_combine_fn =
      DarkFlameMaster.compile(
        fn h1, xm, im, d_res, sh_g, l_res, l_miss, wts, g_qw, u_qw, d_qw ->
          moe_cold_merge_combine(
            h1,
            xm,
            im,
            d_res,
            sh_g,
            l_res,
            l_miss,
            wts,
            g_qw,
            u_qw,
            d_qw,
            b_opts
          )
        end,
        [
          h1_tmpl,
          x_mlp_tmpl,
          inj_mlp_tmpl,
          down_res_tmpl,
          sh_gated_tmpl,
          local_idx_tmpl,
          local_idx_tmpl,
          wts_tmpl,
          sg_tmpl,
          su_tmpl,
          sd_tmpl
        ],
        compile_opts
      )

    shared_inject_fn =
      DarkFlameMaster.compile(
        fn h1, xm, im, sw -> moe_shared_inject(h1, xm, im, sw, b_opts) end,
        [h1_tmpl, x_mlp_tmpl, inj_mlp_tmpl, shared_w_tmpl],
        compile_opts
      )

    {:offloaded,
     %{
       spec_sig: spec_sig,
       attn_router_fn: attn_router_fn,
       all_resident_fn: all_resident_fn,
       shared_only_fn: shared_only_fn,
       cold_from_shared_fn: cold_from_shared_fn,
       resident_and_shared_fn: resident_and_shared_fn,
       cold_merge_combine_fn: cold_merge_combine_fn,
       shared_inject_fn: shared_inject_fn
     }}
  end

  defp compile_single_layer(
         :linear_attention,
         lw,
         seq,
         _t_eff,
         ro_st,
         b_opts,
         _qsa_opts,
         _slots_by_sig,
         compile_opts,
         kernels
       ) do
    hc_dim = Keyword.fetch!(b_opts, :hc_count) * Keyword.fetch!(b_opts, :hidden_size)
    h_tmpl = Nx.template({1, seq, hc_dim}, :bf16)
    w_tmpl = Nx.to_template(lw)
    last_only? = Keyword.get(b_opts, :last_token_only?, false)

    fun =
      if last_only? do
        DarkFlameMaster.compile(
          fn h, cs, rs, w -> kernels.deltanet_layer_last.(h, cs, rs, w, b_opts) end,
          [h_tmpl, ro_st.gdn_conv, ro_st.gdn_rec, w_tmpl],
          compile_opts
        )
      else
        DarkFlameMaster.compile(
          fn h, cs, rs, w -> kernels.deltanet_layer.(h, cs, rs, w, b_opts) end,
          [h_tmpl, ro_st.gdn_conv, ro_st.gdn_rec, w_tmpl],
          compile_opts
        )
      end

    {:resident, fun}
  end

  defp compile_single_layer(
         :full_attention,
         lw,
         seq,
         _t_eff,
         ro_st,
         _b_opts,
         qsa_opts,
         _slots_by_sig,
         compile_opts,
         kernels
       ) do
    hc_dim = Keyword.fetch!(qsa_opts, :hc_count) * Keyword.fetch!(qsa_opts, :hidden_size)
    h_tmpl = Nx.template({1, seq, hc_dim}, :bf16)
    pos_tmpl = Nx.template({}, :s64)
    w_tmpl = Nx.to_template(lw)
    last_only? = Keyword.get(qsa_opts, :last_token_only?, false)

    fun =
      if last_only? do
        DarkFlameMaster.compile(
          fn h, kc, vc, rk, bk, pos, w ->
            kernels.qsa_layer_last.(h, kc, vc, rk, bk, pos, w, qsa_opts)
          end,
          [h_tmpl, ro_st.qsa_kv, ro_st.qsa_kv, ro_st.idx_k, ro_st.idx_k, pos_tmpl, w_tmpl],
          compile_opts
        )
      else
        DarkFlameMaster.compile(
          fn h, kc, vc, rk, bk, pos, w ->
            kernels.qsa_layer.(h, kc, vc, rk, bk, pos, w, qsa_opts)
          end,
          [h_tmpl, ro_st.qsa_kv, ro_st.qsa_kv, ro_st.idx_k, ro_st.idx_k, pos_tmpl, w_tmpl],
          compile_opts
        )
      end

    {:resident, fun}
  end

  defp build_attn_router_fun(:linear_attention, kernels, b_opts, _qsa_opts, last_only?) do
    fn h, cs, rs, {ahc, gw, mhc, rw} ->
      {x_attn, inj_attn} = kernels.hc_combine.(h, ahc, b_opts)
      {attn_out, cs_n, rs_n} = kernels.gdn_sublayer.(x_attn, cs, rs, gw, b_opts)

      h1 =
        if last_only? do
          h_last = NN.slice_last_token(h, axis: 1)
          inj_last = NN.slice_last_token(inj_attn, axis: 1)
          kernels.hc_inject.(h_last, attn_out, inj_last, b_opts)
        else
          kernels.hc_inject.(h, attn_out, inj_attn, b_opts)
        end

      {x_mlp, inj_mlp} = kernels.hc_combine.(h1, mhc, b_opts)
      {idx, wts} = moe_route(x_mlp, rw, b_opts)
      {h1, x_mlp, inj_mlp, idx, wts, cs_n, rs_n}
    end
  end

  defp build_attn_router_fun(:full_attention, kernels, _b_opts, qsa_opts, last_only?) do
    fn h, kc, vc, rk, bk, pos, {ahc, qw, mhc, rw} ->
      {x_attn, inj_attn} = kernels.hc_combine.(h, ahc, qsa_opts)

      {attn_out, kc_n, vc_n, rk_n, bk_n} =
        kernels.qsa_sublayer.(x_attn, kc, vc, rk, bk, pos, qw, qsa_opts)

      h1 =
        if last_only? do
          h_last = NN.slice_last_token(h, axis: 1)
          inj_last = NN.slice_last_token(inj_attn, axis: 1)
          kernels.hc_inject.(h_last, attn_out, inj_last, qsa_opts)
        else
          kernels.hc_inject.(h, attn_out, inj_attn, qsa_opts)
        end

      {x_mlp, inj_mlp} = kernels.hc_combine.(h1, mhc, qsa_opts)
      {idx, wts} = moe_route(x_mlp, rw, qsa_opts)
      {h1, x_mlp, inj_mlp, idx, wts, kc_n, vc_n, rk_n, bk_n}
    end
  end

  ## Metal 4 Plan Audit for Offloaded Layers

  @doc false
  def audit_layer_variant(lt, lw, cfg, max_seq, device_id, compile_plan, kernels) do
    {attn_hc, attn_w, mlp_hc, {:offloaded_moe, router_w, %{table: table}, shared_w}} = lw
    ro_st = ro_layer_state_templates(cfg, max_seq)
    b_opts = Layout.base_opts(cfg)
    dense_opts = Keyword.put(b_opts, :sparse?, false)
    slot_cap = min(cfg.num_experts_per_tok, cfg.num_experts)
    pool = ExpertSlots.new!(table, slot_cap, count: 1, table: :all, device_id: device_id)
    [sg, su, sd] = ExpertSlots.slot_weights(pool, 0)

    h1_tmpl = Nx.template({1, 1, cfg.hc_dim}, :bf16)
    x_mlp_tmpl = Nx.template({1, 1, cfg.hidden_size}, :bf16)
    inj_mlp_tmpl = Nx.template({1, 1, cfg.hc_lowrank + cfg.hc_count}, :bf16)
    pos_tmpl = Nx.template({}, :s64)
    local_idx_tmpl = Nx.template({1, cfg.num_experts_per_tok}, :s32)
    wts_tmpl = Nx.template({1, cfg.num_experts_per_tok}, :f32)
    down_res_tmpl = Nx.template({1, cfg.num_experts_per_tok, cfg.hidden_size}, :bf16)
    sh_gated_tmpl = Nx.template({1, cfg.hidden_size}, :bf16)
    attn_router_w_tmpl = Nx.to_template({attn_hc, attn_w, mlp_hc, router_w})
    shared_w_tmpl = Nx.to_template(shared_w)
    sg_tmpl = Nx.to_template(sg)
    su_tmpl = Nx.to_template(su)
    sd_tmpl = Nx.to_template(sd)

    attn_router_fun = build_attn_router_fun(lt, kernels, b_opts, dense_opts, false)

    attn_audit =
      case lt do
        :linear_attention ->
          compile_plan.(
            :deltanet_offload_attn_router,
            attn_router_fun,
            [h1_tmpl, ro_st.gdn_conv, ro_st.gdn_rec, attn_router_w_tmpl]
          )

        :full_attention ->
          compile_plan.(
            :qsa_offload_attn_router,
            attn_router_fun,
            [
              h1_tmpl,
              ro_st.qsa_kv,
              ro_st.qsa_kv,
              ro_st.idx_k,
              ro_st.idx_k,
              pos_tmpl,
              attn_router_w_tmpl
            ]
          )
      end

    merge_audit =
      compile_plan.(
        :moe_offload_cold_merge_combine,
        fn h1, xm, im, d_res, sh_g, l_res, l_miss, wts, g_qw, u_qw, d_qw ->
          moe_cold_merge_combine(
            h1,
            xm,
            im,
            d_res,
            sh_g,
            l_res,
            l_miss,
            wts,
            g_qw,
            u_qw,
            d_qw,
            b_opts
          )
        end,
        [
          h1_tmpl,
          x_mlp_tmpl,
          inj_mlp_tmpl,
          down_res_tmpl,
          sh_gated_tmpl,
          local_idx_tmpl,
          local_idx_tmpl,
          wts_tmpl,
          sg_tmpl,
          su_tmpl,
          sd_tmpl
        ]
      )

    res_audit =
      compile_plan.(
        :moe_offload_all_resident,
        fn h1, xm, im, l_all, wts, g_qw, u_qw, d_qw, sw ->
          moe_all_resident_combine(h1, xm, im, l_all, wts, g_qw, u_qw, d_qw, sw, b_opts)
        end,
        [
          h1_tmpl,
          x_mlp_tmpl,
          inj_mlp_tmpl,
          local_idx_tmpl,
          wts_tmpl,
          sg_tmpl,
          su_tmpl,
          sd_tmpl,
          shared_w_tmpl
        ]
      )

    %{
      name: attn_audit.name,
      cmds: attn_audit.cmds + merge_audit.cmds,
      kids: attn_audit.kids ++ merge_audit.kids,
      jit_count: attn_audit.jit_count + merge_audit.jit_count + res_audit.jit_count,
      scratch_bytes:
        max(attn_audit.scratch_bytes, max(merge_audit.scratch_bytes, res_audit.scratch_bytes)),
      donation: attn_audit.donation,
      subplans: %{
        attn_router: attn_audit,
        cold_merge_combine: merge_audit,
        all_resident: res_audit
      }
    }
  end

  ## Overlapped Runtime Execution

  @doc """
  Executes one offloaded MoE layer following the overlapped execution contract:

    1. Attention + Router (non-donated KV/GDN state)
    2. Single-pass `ExpertSelection.prepare/3`
    3. Async cold slab gather on dedicated per-slot event overlapped with GPU
       resident + shared expert compute
    4. Explicit I/O failure boundary (`ExpertSlots.await_slot_ready/3`) before
       cold expert compute and single ordered combine + HC inject
    5. Explicit GPU stream fence (`ExpertSlots.release_slot/3`) before slot reuse

  Returns `{:ok, h_next, next_lstate, updated_pool}` on success, or
  `{:error, reason, updated_pool}` on storage failure (with caller `lstate`
  untouched and all acquired slots cleanly reset to `:idle`).
  """
  def run_layer(
        fns,
        lstate,
        h,
        pos_gpu,
        {attn_hc, attn_w, mlp_hc, {:offloaded_moe, router_w, %{table: table}, shared_w}},
        %ExpertSlots{} = pool
      ) do
    pool = sync_pool_generations(pool)
    gpu_backend = {Backend, device: :gpu, device_id: pool.device_id}

    {h1, x_mlp, inj_mlp, idx_gpu, wts_gpu, next_lstate} =
      case lstate do
        {:linear, cs, rs} ->
          {h1, xm, im, idx_g, wts_g, cs_n, rs_n} =
            fns.attn_router_fn.(h, cs, rs, {attn_hc, attn_w, mlp_hc, router_w})

          {h1, xm, im, idx_g, wts_g, {:linear, cs_n, rs_n}}

        {:attn, kc, vc, rk, bk} ->
          {h1, xm, im, idx_g, wts_g, kc_n, vc_n, rk_n, bk_n} =
            fns.attn_router_fn.(h, kc, vc, rk, bk, pos_gpu, {attn_hc, attn_w, mlp_hc, router_w})

          {h1, xm, im, idx_g, wts_g, {:attn, kc_n, vc_n, rk_n, bk_n}}
      end

    case ExpertSelection.prepare(table, idx_gpu, table: :all, backend: gpu_backend) do
      {:ok, %ExpertSelection{} = sel} ->
        execute_selected_moe(
          fns,
          table,
          sel,
          h1,
          x_mlp,
          inj_mlp,
          wts_gpu,
          shared_w,
          next_lstate,
          pool
        )

      {:error, reason} ->
        {:error, reason, pool}
    end
  end

  defp execute_selected_moe(
         fns,
         table,
         %ExpertSelection{} = sel,
         h1,
         x_mlp,
         inj_mlp,
         wts_gpu,
         shared_w,
         next_lstate,
         pool
       ) do
    cond do
      ExpertSelection.empty?(sel) ->
        h2 = fns.shared_inject_fn.(h1, x_mlp, inj_mlp, shared_w)
        {:ok, h2, next_lstate, pool}

      ExpertSelection.all_resident?(sel) ->
        execute_all_resident(
          fns,
          table,
          sel,
          h1,
          x_mlp,
          inj_mlp,
          wts_gpu,
          shared_w,
          next_lstate,
          pool
        )

      ExpertSelection.all_missing?(sel) ->
        execute_all_cold(
          fns,
          table,
          sel,
          h1,
          x_mlp,
          inj_mlp,
          wts_gpu,
          shared_w,
          next_lstate,
          pool
        )

      true ->
        execute_mixed_overlapped(
          fns,
          table,
          sel,
          h1,
          x_mlp,
          inj_mlp,
          wts_gpu,
          shared_w,
          next_lstate,
          pool
        )
    end
  end

  defp execute_all_resident(
         fns,
         table,
         sel,
         h1,
         x_mlp,
         inj_mlp,
         wts_gpu,
         shared_w,
         next_lstate,
         pool
       ) do
    case ExpertSlots.start_gather(pool, table, sel, subset: :all) do
      {:ok, pool, slot_id, local_all} ->
        case ExpertSlots.await_slot_ready(pool, slot_id) do
          {:ok, pool} ->
            [sg, su, sd] = ExpertSlots.slot_weights(pool, slot_id)

            h2 =
              fns.all_resident_fn.(
                h1,
                x_mlp,
                inj_mlp,
                local_all,
                wts_gpu,
                sg,
                su,
                sd,
                shared_w
              )

            case ExpertSlots.release_slot(pool, slot_id) do
              {:ok, pool} -> {:ok, h2, next_lstate, pool}
              {:error, reason} -> {:error, reason, pool}
            end

          {:error, reason} ->
            {:ok, pool_clean} = ExpertSlots.reset_slot(pool, slot_id)
            {:error, reason, pool_clean}
        end

      {:error, reason} ->
        {:error, reason, pool}
    end
  end

  defp execute_all_cold(
         fns,
         table,
         sel,
         h1,
         x_mlp,
         inj_mlp,
         wts_gpu,
         shared_w,
         next_lstate,
         pool
       ) do
    case ExpertSlots.start_gather(pool, table, sel, subset: :missing) do
      {:ok, pool, slot_cold, local_miss} ->
        # Overlap shared expert compute on GPU while cold slabs stream from storage.
        sh_gated = fns.shared_only_fn.(x_mlp, shared_w)

        # Explicit I/O failure boundary before consuming cold expert weights.
        case ExpertSlots.await_slot_ready(pool, slot_cold) do
          {:ok, pool} ->
            [cg, cu, cd] = ExpertSlots.slot_weights(pool, slot_cold)

            h2 =
              fns.cold_from_shared_fn.(
                h1,
                x_mlp,
                inj_mlp,
                sh_gated,
                local_miss,
                wts_gpu,
                cg,
                cu,
                cd
              )

            # Explicit GPU completion fence before releasing the slot for reuse.
            case ExpertSlots.release_slot(pool, slot_cold) do
              {:ok, pool} -> {:ok, h2, next_lstate, pool}
              {:error, reason} -> {:error, reason, pool}
            end

          {:error, reason} ->
            _ = GPU.sync(device_id: pool.device_id)
            {:ok, pool_clean} = ExpertSlots.reset_slot(pool, slot_cold)
            {:error, reason, pool_clean}
        end

      {:error, reason} ->
        {:error, reason, pool}
    end
  end

  defp execute_mixed_overlapped(
         fns,
         table,
         sel,
         h1,
         x_mlp,
         inj_mlp,
         wts_gpu,
         shared_w,
         next_lstate,
         pool
       ) do
    # Launch async direct-to-GPU cold gather first on its own dedicated slot/event.
    case ExpertSlots.start_gather(pool, table, sel, subset: :missing) do
      {:ok, pool, slot_cold, local_miss} ->
        case ExpertSlots.start_gather(pool, table, sel, subset: :resident) do
          {:ok, pool, slot_res, local_res} ->
            case ExpertSlots.await_slot_ready(pool, slot_res) do
              {:ok, pool} ->
                # GPU computes resident experts + shared expert in parallel with cold I/O.
                [rg, ru, rd] = ExpertSlots.slot_weights(pool, slot_res)

                {down_res, sh_gated} =
                  fns.resident_and_shared_fn.(x_mlp, local_res, rg, ru, rd, shared_w)

                # Explicit I/O failure boundary before dispatching cold experts or ordered combine.
                case ExpertSlots.await_slot_ready(pool, slot_cold) do
                  {:ok, pool} ->
                    [cg, cu, cd] = ExpertSlots.slot_weights(pool, slot_cold)

                    h2 =
                      fns.cold_merge_combine_fn.(
                        h1,
                        x_mlp,
                        inj_mlp,
                        down_res,
                        sh_gated,
                        local_res,
                        local_miss,
                        wts_gpu,
                        cg,
                        cu,
                        cd
                      )

                    # Explicit GPU completion fence before releasing either slot.
                    with {:ok, pool} <- ExpertSlots.release_slot(pool, slot_cold),
                         {:ok, pool} <- ExpertSlots.release_slot(pool, slot_res, fence: :synced) do
                      {:ok, h2, next_lstate, pool}
                    else
                      {:error, reason} -> {:error, reason, pool}
                    end

                  {:error, reason} ->
                    {:ok, pool} = ExpertSlots.release_slot(pool, slot_res)
                    {:ok, pool} = ExpertSlots.reset_slot(pool, slot_cold)
                    {:error, reason, pool}
                end

              {:error, reason} ->
                {:ok, pool} = ExpertSlots.reset_slot(pool, slot_res)
                {:ok, pool} = ExpertSlots.reset_slot(pool, slot_cold)
                {:error, reason, pool}
            end

          {:error, reason} ->
            {:ok, pool} = ExpertSlots.reset_slot(pool, slot_cold)
            {:error, reason, pool}
        end

      {:error, reason} ->
        {:error, reason, pool}
    end
  end

  ## Multi-Layer Decode & Prefill Drivers (Non-Mutating on Error)

  @doc """
  Runs all layers for a single decode pass (`T = 1`) with offloaded MoE layers.

  Returns `{:ok, h_final, updated_caches}` or `{:error, reason}`. On storage
  failure, caller `caches` (KV, GDN, and PLE states) remain completely unmutated
  and all `ExpertSlots` pools remain cleanly in `:idle`.
  """
  def run_decode_layers(engine, h0, ids_gpu, pos_gpu, sparse?, caches, ids_host \\ nil) do
    off = Map.fetch!(engine, :expert_offload)
    cfg = engine.model.config

    layer_fns =
      if sparse? do
        off.sparse_by_layer ||
          raise(
            ArgumentError,
            "sparse decode requested at kv_len > #{cfg.indexer_budget} but engine was compiled with compile_sparse: false"
          )
      else
        off.dense_by_layer
      end

    slots_by_sig = resolve_slots_map(caches, off.slots_by_sig, :expert_slots)

    run_layer_sequence(
      engine.model,
      layer_fns,
      nil,
      off.ple_dec_fns,
      h0,
      ids_host,
      ids_gpu,
      pos_gpu,
      caches,
      slots_by_sig,
      :expert_slots
    )
  end

  @doc """
  Runs a single offloaded decode pass (`embed -> layers -> lm_head`) returning
  `{:ok, next_tok_gpu, updated_caches} | {:error, reason}` without raising on
  storage I/O failures and without mutating caller `caches` on error.
  """
  def run_decode_step(engine, token_gpu, pos_gpu, pos_int, caches, opts \\ []) do
    cfg = engine.model.config

    if not is_integer(pos_int) or pos_int < 0 or pos_int >= engine.max_seq do
      raise ArgumentError,
            "decode position #{inspect(pos_int)} out of bounds for max_seq=#{engine.max_seq}"
    end

    ids_gpu = Nx.reshape(token_gpu, {1, 1})
    ids_host = Keyword.get(opts, :ids_host)
    sparse? = pos_int >= cfg.indexer_budget

    {ids_host, caches_seeded} =
      if Map.get(engine.model, :ple_offload, false) do
        resolved =
          if is_list(ids_host),
            do: ids_host,
            else: DarkFlameMaster.GPU.BufferChecks.read_tensor_flat_list_unpinned!(token_gpu)

        {resolved, PLE.ensure_hist_cpu_seeded(caches, engine.model.ple)}
      else
        {ids_host, caches}
      end

    h0 = engine.embed_dec_fn.(ids_gpu, engine.model.embed)

    case run_decode_layers(engine, h0, ids_gpu, pos_gpu, sparse?, caches_seeded, ids_host) do
      {:ok, h_final, new_caches} ->
        next_tok = engine.lm_dec_fn.(h_final, engine.model.final_hc, engine.model.lm_head)
        {:ok, next_tok, Map.merge(new_caches, %{pos: pos_int + 1, max_seq: engine.max_seq})}

      {:error, _reason} = err ->
        err
    end
  end

  @doc false
  def run_prefill_layers(engine, pf, h0, prompt_ids, ids_gpu, pos_gpu, caches) do
    off = Map.fetch!(pf, :expert_offload)

    slots_key =
      if off.slot_cap == engine.expert_offload.slot_cap,
        do: :expert_slots,
        else: {:expert_slots_cap, off.slot_cap}

    slots_by_sig = resolve_slots_map(caches, off.slots_by_sig, slots_key)

    run_layer_sequence(
      engine.model,
      off.layer_fns,
      if(off.prune_last?, do: off.last_layer_fn, else: nil),
      off.ple_fns,
      h0,
      prompt_ids,
      ids_gpu,
      pos_gpu,
      caches,
      slots_by_sig,
      slots_key
    )
  end

  @doc false
  def run_probe_layers(engine, pf, h0, prompt_ids, ids_gpu, pos_gpu, caches, probe_fn) do
    off = Map.fetch!(pf, :expert_offload)
    cfg = engine.model.config
    last_idx = cfg.num_hidden_layers - 1

    slots_key =
      if off.slot_cap == engine.expert_offload.slot_cap,
        do: :expert_slots,
        else: {:expert_slots_cap, off.slot_cap}

    slots_by_sig = resolve_slots_map(caches, off.slots_by_sig, slots_key)

    Enum.zip([0..last_idx, engine.model.layers, caches.layers])
    |> Enum.reduce_while(
      {:ok, h0, [], caches.ple, Map.get(caches, :ple_hist_cpu, %{}), slots_by_sig, %{}},
      fn {idx, lw, lstate}, {:ok, h, acc, ple_acc, ple_hist_acc, s_acc, p_acc} ->
        {h, ple_acc, ple_hist_acc, ran_ple?} =
          apply_ple_ro(
            h,
            idx,
            cfg,
            engine.model.ple,
            off.ple_fns,
            prompt_ids,
            ids_gpu,
            ple_acc,
            ple_hist_acc
          )

        p_acc =
          if ran_ple? do
            :ok = GPU.sync(device_id: Map.get(engine, :device_id, 0))
            Map.put(p_acc, "after_ple", probe_fn.(h, cfg.hc_dim))
          else
            p_acc
          end

        layer_entry =
          if off.prune_last? and idx == last_idx and off.last_layer_fn != nil do
            off.last_layer_fn
          else
            elem(off.layer_fns, idx)
          end

        case execute_layer_entry(layer_entry, lstate, h, pos_gpu, lw, s_acc) do
          {:ok, h_n, st_n, s_next} ->
            p_acc =
              if idx in [0, 1, 2, 3, last_idx] do
                :ok = GPU.sync(device_id: Map.get(engine, :device_id, 0))
                Map.put(p_acc, "layer_#{idx}", probe_fn.(h_n, cfg.hc_dim))
              else
                p_acc
              end

            {:cont, {:ok, h_n, [st_n | acc], ple_acc, ple_hist_acc, s_next, p_acc}}

          {:error, reason} ->
            {:halt, {:error, reason}}
        end
      end
    )
    |> case do
      {:ok, h_final, layers_rev, new_ple, new_ple_hist_cpu, final_slots, probes} ->
        {:ok, h_final, Enum.reverse(layers_rev), new_ple, new_ple_hist_cpu, final_slots, probes}

      {:error, _reason} = err ->
        err
    end
  end

  defp run_layer_sequence(
         model,
         layer_fns,
         last_layer_fn,
         ple_fns,
         h0,
         ids_host,
         ids_gpu,
         pos_gpu,
         caches,
         slots_by_sig,
         slots_key
       ) do
    cfg = model.config
    last_idx = cfg.num_hidden_layers - 1

    Enum.zip([0..last_idx, model.layers, caches.layers])
    |> Enum.reduce_while(
      {:ok, h0, [], caches.ple, Map.get(caches, :ple_hist_cpu, %{}), slots_by_sig},
      fn {idx, lw, lstate}, {:ok, h, acc, ple_acc, ple_hist_acc, s_acc} ->
        {h, ple_acc, ple_hist_acc, _ran_ple?} =
          apply_ple_ro(h, idx, cfg, model.ple, ple_fns, ids_host, ids_gpu, ple_acc, ple_hist_acc)

        layer_entry =
          if idx == last_idx and last_layer_fn != nil do
            last_layer_fn
          else
            elem(layer_fns, idx)
          end

        case execute_layer_entry(layer_entry, lstate, h, pos_gpu, lw, s_acc) do
          {:ok, h_n, st_n, s_next} ->
            {:cont, {:ok, h_n, [st_n | acc], ple_acc, ple_hist_acc, s_next}}

          {:error, reason} ->
            {:halt, {:error, reason}}
        end
      end
    )
    |> case do
      {:ok, h_final, layers_rev, new_ple, new_ple_hist_cpu, final_slots} ->
        updated_caches =
          caches
          |> Map.merge(%{
            layers: Enum.reverse(layers_rev),
            ple: new_ple,
            ple_hist_cpu: new_ple_hist_cpu
          })
          |> Map.put(slots_key, final_slots)

        {:ok, h_final, updated_caches}

      {:error, _reason} = err ->
        err
    end
  end

  defp execute_layer_entry({:offloaded, fns}, lstate, h, pos_gpu, lw, slots_by_sig) do
    pool = Map.fetch!(slots_by_sig, fns.spec_sig)

    case run_layer(fns, lstate, h, pos_gpu, lw, pool) do
      {:ok, h_n, st_n, next_pool} ->
        {:ok, h_n, st_n, Map.put(slots_by_sig, fns.spec_sig, next_pool)}

      {:error, reason, _clean_pool} ->
        {:error, reason}
    end
  end

  defp execute_layer_entry({:resident, fun}, {:linear, cs, rs}, h, _pos_gpu, lw, slots_by_sig) do
    {h_n, cs_n, rs_n} = fun.(h, cs, rs, lw)
    {:ok, h_n, {:linear, cs_n, rs_n}, slots_by_sig}
  end

  defp execute_layer_entry(
         {:resident, fun},
         {:attn, kc, vc, rk, bk},
         h,
         pos_gpu,
         lw,
         slots_by_sig
       ) do
    {h_n, kc_n, vc_n, rk_n, bk_n} = fun.(h, kc, vc, rk, bk, pos_gpu, lw)
    {:ok, h_n, {:attn, kc_n, vc_n, rk_n, bk_n}, slots_by_sig}
  end

  defp apply_ple_ro(h, idx, cfg, ple_map, ple_fns, ids_host, ids_gpu, ple_acc, ple_hist_acc) do
    case Map.fetch(ple_map, idx) do
      {:ok, ple_entry} ->
        {pc, ph} = Map.fetch!(ple_acc, idx)
        ple_fn = Map.fetch!(ple_fns, idx)

        if PLE.offloaded?(ple_entry) do
          {emb, ple_hist_next} =
            PLE.gather_emb_cpu(cfg, ple_entry, ids_host, ids_gpu, ph, ple_hist_acc, idx)

          {h_p, pc_n} = ple_fn.(h, emb, pc, ple_entry.weights)
          {h_p, Map.put(ple_acc, idx, {pc_n, ph}), ple_hist_next, true}
        else
          {h_p, pc_n, ph_n} = ple_fn.(h, ids_gpu, pc, ph, ple_entry.weights)
          {h_p, Map.put(ple_acc, idx, {pc_n, ph_n}), ple_hist_acc, true}
        end

      :error ->
        {h, ple_acc, ple_hist_acc, false}
    end
  end

  defp resolve_slots_map(caches, default_slots, key) do
    base =
      case Map.get(caches, key) do
        map when is_map(map) and map_size(map) == map_size(default_slots) -> map
        _ -> default_slots
      end

    Map.new(base, fn {sig, pool} -> {sig, sync_pool_generations(pool)} end)
  end

  @doc """
  Fast-forwards idle slot generation counters to at least each slot's live
  `MTLSharedEvent` value so monotonic generation invariants hold even across
  aborted steps or fresh `caches` maps sharing an engine's slot pool.
  """
  def sync_pool_generations(%ExpertSlots{slots: slots_tuple, count: count} = pool) do
    updated_slots =
      Enum.reduce(0..(count - 1), slots_tuple, fn id, acc ->
        slot = elem(acc, id)

        if slot.state == :idle do
          ev_val = GPU.event_value(slot.event)
          if ev_val > slot.gen, do: put_elem(acc, id, %{slot | gen: ev_val}), else: acc
        else
          acc
        end
      end)

    %{pool | slots: updated_slots}
  end

  @doc """
  Returns a map of `%{slot_id => %{gen: gen, event_value: ev_val, state: state}}`
  for a given `ExpertSlots` pool.
  """
  def slot_generations(%ExpertSlots{count: count} = pool) do
    Map.new(0..(count - 1), fn id ->
      {id,
       %{
         gen: ExpertSlots.slot_gen(pool, id),
         event_value: GPU.event_value(ExpertSlots.slot_event(pool, id)),
         state: ExpertSlots.slot_state(pool, id)
       }}
    end)
  end
end
