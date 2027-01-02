for {mod, rel} <- [
      {DarkFlameMaster.Benchmarks.LLM.Qwen4.Layout, "qwen4/layout.ex"},
      {DarkFlameMaster.Benchmarks.LLM.Qwen4.Checkpoint, "qwen4/checkpoint.ex"},
      {DarkFlameMaster.Benchmarks.LLM.Qwen4.PLE, "qwen4/ple.ex"},
      {DarkFlameMaster.Benchmarks.LLM.Qwen4.ExpertOffload, "qwen4/expert_offload.ex"},
      {DarkFlameMaster.Benchmarks.LLM.Qwen4.MemoryPlanner, "qwen4/memory_planner.ex"},
      {DarkFlameMaster.Benchmarks.LLM.Qwen4.Schedule, "qwen4/schedule.ex"},
      {DarkFlameMaster.Benchmarks.LLM.Qwen4.SpeculativeTarget, "qwen4/speculative_target.ex"}
    ] do
  unless Code.ensure_loaded?(mod) do
    Code.require_file(rel, __DIR__)
  end
end

defmodule DarkFlameMaster.Benchmarks.LLM.Qwen4 do
  @moduledoc """
  End-to-end 40-layer Qwen4 hybrid MoE (GatedDeltaNet + QSA + PLE + GatedResidual)
  inference harness built strictly on parameterized DarkFlameMaster Metal 4 primitives.

  All model-specific dimensions, checkpoint layout, N-gram PLE hashing, and
  superblock assembly live exclusively in this benchmark harness and its
  `Qwen4.{Layout,Checkpoint,PLE,Schedule,SpeculativeTarget}` submodules.
  """

  import Nx.Defn

  alias DarkFlameMaster.{
    Attention,
    Backend,
    GPU,
    NN,
    Quantization,
    Recurrence
  }

  alias DarkFlameMaster.GPU.BufferChecks

  alias DarkFlameMaster.Speculative.{
    DraftAhead,
    NeuralDrafter,
    VerifyBudget
  }

  alias DarkFlameMaster.Benchmarks.LLM.Qwen4.{
    Checkpoint,
    ExpertOffload,
    Layout,
    MemoryPlanner,
    PLE,
    Schedule,
    SpeculativeTarget
  }

  @default_repo_id "mlx-community/Qwen4-35B-A3B-4bit-text"

  @doc false
  def default_gpu_memory_limit, do: Checkpoint.default_gpu_memory_limit()

  @doc """
  Returns the default HuggingFace repository ID for `Qwen4-35B-A3B-4bit-text`.
  """
  def default_repo_id, do: @default_repo_id

  ## Public Facade Delegates (Layout, Checkpoint, PLE, Schedule, Speculative)

  @doc """
  Reads and normalizes `config.json` from a converted `Qwen4-35B-A3B-4bit-text` snapshot.
  """
  defdelegate read_config!(model_dir), to: Layout

  @doc false
  defdelegate normalize_checkpoint_key(key), to: Layout

  @doc false
  defdelegate tensor_quant_spec(cfg, prefix), to: Layout

  @doc false
  defdelegate validate_config!(cfg), to: Layout

  @doc """
  Computes exact `splitmix64`-derived odd N-gram hash multipliers for `ple_layer_index`.
  """
  def ngram_multipliers(cfg, ple_layer_index \\ 0),
    do: Layout.ngram_multipliers(cfg, ple_layer_index)

  @doc """
  Computes the exact per-head prime N-gram table row counts for `ple_layer_index`.
  """
  def ngram_head_vocab_sizes(cfg, ple_layer_index \\ 0),
    do: Layout.ngram_head_vocab_sizes(cfg, ple_layer_index)

  @doc """
  Inspects `model_dir` headers only (zero weight I/O) and returns a `%ModelFootprint{}`.
  """
  defdelegate footprint(model_dir, opts \\ []), to: MemoryPlanner

  @doc """
  Computes a pre-flight `%ExecutionPlan{}` (or `%FitError{}`) for `model_dir`
  with zero weight I/O.
  """
  defdelegate plan_memory(model_dir, policy_or_opts \\ [], opts \\ []),
    to: MemoryPlanner,
    as: :plan

  @doc """
  Streams the entire 40-layer `Qwen4-35B-A3B-4bit-text` checkpoint directly from safetensors
  shards into exact page-aligned `DFM_ALLOC_PERSISTENT_WEIGHT` GPU buffers.
  """
  def load_model!(model_dir, opts \\ []) do
    opts =
      opts
      |> Keyword.put_new(:ple_mod, PLE)
      |> Keyword.put_new(:expert_offload_mod, ExpertOffload)
      |> Keyword.put_new(:memory_planner_mod, MemoryPlanner)

    Checkpoint.load_model!(model_dir, opts)
  end

  @doc false
  defdelegate read_ple_store_manifest!(model_dir, cfg), to: Checkpoint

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
    Checkpoint.validate_ple_table_meta!(
      entries,
      base,
      expected_rows,
      head_dim,
      group_size,
      quant_mode,
      seg
    )
  end

  @doc false
  def validate_fused_qw_metas!(
        entries,
        prefixes,
        cfg,
        expected_rows \\ nil,
        expected_k \\ nil
      ) do
    Checkpoint.validate_fused_qw_metas!(entries, prefixes, cfg, expected_rows, expected_k)
  end

  @doc false
  defdelegate load_ple_gpu!(store, layer_idx, ple_idx, cfg, gpu_opts, io_concurrency), to: PLE

  @doc false
  defdelegate load_ple_tiered!(store, layer_idx, ple_idx, cfg, gpu_opts, cache_mib), to: PLE

  @doc false
  defdelegate load_ple_store_tiered!(
                store,
                layer_idx,
                ple_idx,
                cfg,
                manifest,
                gpu_opts,
                cache_mib
              ),
              to: PLE

  @doc """
  Returns aggregated `TieredTable.stats/1` across all backing tables of an offloaded PLE entry.
  """
  defdelegate ple_tiered_stats(ple_entry), to: PLE, as: :tiered_stats

  @doc false
  defdelegate resolve_ple_offload_opts!(offload, cache_mib), to: PLE

  @doc """
  Returns aggregated `TieredTable.stats/1` across all offloaded MoE layers in `model`.
  """
  defdelegate expert_offload_stats(model), to: ExpertOffload, as: :tiered_stats

  @doc """
  Closes any storage-backed PLE and MoE `TieredTable` handles held by `model`.
  """
  def close_model(model) when is_map(model) do
    PLE.close_entries(Map.get(model, :ple, %{}))
    ExpertOffload.close_model(model)
  end

  @doc false
  def compute_active_decode_bytes(store, cfg, ple_store \\ :legacy_tables),
    do: Layout.compute_active_decode_bytes(store, cfg, ple_store)

  @doc false
  defdelegate ple_ngram_rows_tree_cpu(token_ids, parents, hist_pair, opts),
    to: PLE,
    as: :ngram_rows_tree_cpu

  @doc false
  defdelegate ple_ngram_rows_cpu(token_ids, hist_pair, opts), to: PLE, as: :ngram_rows_cpu

  @doc false
  defdelegate gather_ple_emb_cpu(cfg, ple_entry, ids_host, ids_gpu, ph, ple_hist_cpu, layer_idx),
    to: PLE,
    as: :gather_emb_cpu

  @doc """
  Compiles the Metal 4 native Qwen4 decode engine (and prefill template cache) with
  `metal4_native: true, gpu_jit: :auto, sync: false`.
  """
  def compile_engine(model, max_seq, opts \\ []),
    do:
      Schedule.compile_engine(
        model,
        max_seq,
        Keyword.put_new(opts, :kernels, kernel_entrypoints())
      )

  @doc """
  Compiles (or retrieves from `engine.prefill_cache`) static-`seq` prefill functions for `seq`.
  """
  def ensure_prefill_compiled(engine, seq, sparse? \\ false, opts \\ []),
    do: Schedule.ensure_prefill_compiled(engine, seq, sparse?, opts)

  @doc """
  Pre-allocates reusable fixed-`M` tape buffers on GPU so speculative verify and commit
  passes run with 0 runtime GPU buffer allocations across all layers.
  """
  def init_spec_tapes(cfg, m, opts \\ []), do: SpeculativeTarget.init_spec_tapes(cfg, m, opts)

  @doc """
  Compiles (or retrieves from `engine.spec_cache`) static-`m` speculative verify and
  zero-copy commit plans for `2 <= m <= 32`.
  """
  defdelegate ensure_speculative_compiled(engine, m), to: Schedule

  @doc false
  defdelegate run_verify_layers(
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
              ),
              to: SpeculativeTarget

  @doc false
  defdelegate run_commit_layers(
                engine,
                sp,
                ids_gpu,
                pos_and_depths_gpu,
                path_with_len_gpu,
                caches,
                spec_tapes,
                accepted_tokens_host
              ),
              to: SpeculativeTarget

  @doc """
  Launches batched GPU tree verification asynchronously (without syncing) for `tree`
  starting at `pos_int`.
  """
  defdelegate launch_speculative_verify(engine, tree, pos_int, caches, spec_tapes),
    to: SpeculativeTarget

  @doc """
  Reads target next-token predictions from an in-flight `launch_speculative_verify/5`
  handle.
  """
  defdelegate await_speculative_verify(pending), to: SpeculativeTarget

  @doc """
  Commits `accept_path` in place across all Qwen4 KV, GDN, conv1d, and PLE states
  from a completed `launch_speculative_verify/5` handle.
  """
  defdelegate commit_speculative_verify(pending, accept_path, accepted_tokens_host),
    to: SpeculativeTarget

  @doc """
  Executes one end-to-end speculative tree verify + lossless greedy accept + zero-copy
  commit step on `tree` starting at `pos_int`.
  """
  defdelegate run_speculative_step(engine, tree, pos_int, caches, spec_tapes),
    to: SpeculativeTarget

  @doc false
  defdelegate build_block4_schedule(model), to: Schedule

  @doc """
  Audits Metal 4 native plan lowering and strict buffer donation across the compiled
  Qwen4 templates, returning kernel-ID and donation summaries.
  """
  def audit_plans!(model, max_seq, opts \\ []),
    do:
      Schedule.audit_plans!(model, max_seq, Keyword.put_new(opts, :kernels, kernel_entrypoints()))

  defp kernel_entrypoints do
    %{
      embed_tile: &embed_tile/3,
      embed_tile_donated: &embed_tile_donated/4,
      ple_block: &ple_block/6,
      ple_block_from_emb: &ple_block_from_emb/5,
      ple_verify_block: &ple_verify_block/8,
      ple_verify_block_from_emb: &ple_verify_block_from_emb/7,
      ple_commit_block: &ple_commit_block/5,
      ple_commit_conv_only: &ple_commit_conv_only/3,
      deltanet_layer: &deltanet_layer/5,
      deltanet_layer_last: &deltanet_layer_last/5,
      deltanet_verify_layer: &deltanet_verify_layer/10,
      deltanet_commit_layer: &deltanet_commit_layer/7,
      qsa_layer: &qsa_layer/8,
      qsa_layer_last: &qsa_layer_last/8,
      qsa_verify_layer: &qsa_verify_layer/8,
      qsa_commit_layer: &qsa_commit_layer/9,
      first4_block: &first4_block/6,
      first4_block_from_emb: &first4_block_from_emb/6,
      regular4_block: &regular4_block/5,
      hc_combine: &profile_hc_call/3,
      hc_inject: &profile_hc_inject/4,
      gdn_sublayer: &profile_gdn_call/5,
      qsa_sublayer: &profile_qsa_call/8,
      final_mixer_argmax: &final_mixer_argmax/4,
      final_mixer_decode_argmax: &final_mixer_decode_argmax/4,
      final_mixer_decode_argmax_shortlist: &final_mixer_decode_argmax_shortlist/5,
      final_mixer_logits: &final_mixer_logits/4,
      final_mixer_verify_argmax: &final_mixer_verify_argmax/5
    }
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
    Layout.check_ple_ngram_opts!(opts)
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

  defn final_mixer_decode_argmax_shortlist(h, final_hc, lm_head, shortlist, opts \\ []) do
    mixed = gated_residual_mix(h, final_hc, opts)

    Quantization.lm_head_shortlist_argmax(
      Nx.reshape(mixed, {1, opts[:hidden_size]}),
      lm_head,
      shortlist,
      top_k: opts[:shortlist_top_k],
      force: opts[:shortlist_force?],
      type: :s64
    )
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
        {layer_idx, {PLE.hist_key(ph), {cfg.eos_token_id, cfg.eos_token_id}}}
      end)

    if Keyword.get(opts, :prefault, true) do
      case backend do
        {DarkFlameMaster.Backend, b_opts} ->
          if Keyword.get(b_opts, :device) == :gpu do
            device_id = Keyword.get(b_opts, :device_id, 0)
            _ = GPU.prefault_buffers([layer_states, ple_states], device_id: device_id)
          end

        _ ->
          :ok
      end
    end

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

    seen_state =
      Enum.zip([0..(expected_layers - 1)//1, cfg.layer_types, caches.layers])
      |> Enum.reduce(BufferChecks.new_seen(), fn
        {idx, :linear_attention, {:linear, cs, rs}}, acc ->
          acc =
            BufferChecks.validate_cache_tensor!(
              cs,
              gdn_conv_shape,
              {:bf, 16},
              "caches layer #{idx} conv_state",
              acc,
              opts
            )

          BufferChecks.validate_cache_tensor!(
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
            BufferChecks.validate_cache_tensor!(
              kc,
              qsa_kv_shape,
              {:bf, 16},
              "caches layer #{idx} k_cache",
              acc,
              opts
            )

          acc =
            BufferChecks.validate_cache_tensor!(
              vc,
              qsa_kv_shape,
              {:bf, 16},
              "caches layer #{idx} v_cache",
              acc,
              opts
            )

          acc =
            BufferChecks.validate_cache_tensor!(
              rk,
              idx_k_shape,
              {:bf, 16},
              "caches layer #{idx} raw_k_cache",
              acc,
              opts
            )

          BufferChecks.validate_cache_tensor!(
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
              BufferChecks.validate_cache_tensor!(
                pc,
                ple_conv_shape,
                {:bf, 16},
                "caches.ple layer #{layer_idx} conv_state",
                acc,
                opts
              )

            acc =
              BufferChecks.validate_cache_tensor!(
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
      BufferChecks.validate_metal4_owned!(
        Enum.reverse(final_seen.gpu_refs),
        Keyword.get(opts, :device_id, 0)
      )
    end

    :ok
  end

  defp validate_ple_hist_values!(ph, layer_idx, vocab_size) do
    ids = BufferChecks.read_tensor_flat_list_unpinned!(ph)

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
      %Backend{device: :gpu, device_id: ^expected_device_id, ref: ref}
      when is_reference(ref) ->
        BufferChecks.validate_live!(ref, "pos_gpu")

        if Keyword.get(opts, :check_metal4_owned?, true) do
          _ = BufferChecks.validate_pointer!(ref, 8, "pos_gpu", %{})
          BufferChecks.validate_metal4_owned!([ref], expected_device_id)
        end

        if is_integer(expected_pos) do
          validate_pos_gpu_value!(pos_gpu, expected_pos)
        end

        :ok

      %Backend{device: :gpu, device_id: other_id} ->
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

    backend = {Backend, device: :gpu, device_id: Map.get(engine, :device_id, 0)}

    ids_gpu = Nx.tensor([prompt_ids], type: :s64) |> Nx.backend_transfer(backend)
    pos_gpu = Nx.tensor(pos_offset, type: :s64) |> Nx.backend_transfer(backend)

    h0 = pf.embed_fn.(ids_gpu, engine.model.embed)

    {h_final, updated_caches} =
      if ExpertOffload.any_offloaded?(engine.model) do
        case ExpertOffload.run_prefill_layers(
               engine,
               pf,
               h0,
               prompt_ids,
               ids_gpu,
               pos_gpu,
               caches
             ) do
          {:ok, hf, c_next} ->
            {hf, Map.merge(c_next, %{pos: pos_offset + seq, max_seq: engine.max_seq})}

          {:error, reason} ->
            raise RuntimeError, "Qwen4 offloaded prefill storage I/O failed: #{inspect(reason)}"
        end
      else
        {hf, new_layers_rev, new_ple, new_ple_hist_cpu} =
          Enum.zip([0..last_idx, engine.model.layers, caches.layers])
          |> Enum.reduce(
            {h0, [], caches.ple, Map.get(caches, :ple_hist_cpu, %{})},
            fn {idx, lw, lstate}, {h, acc, ple_acc, ple_hist_acc} ->
              {h, ple_acc, ple_hist_acc, _} =
                PLE.apply_step(
                  h,
                  idx,
                  cfg,
                  engine.model.ple,
                  pf.ple_fns,
                  prompt_ids,
                  ids_gpu,
                  ple_acc,
                  ple_hist_acc
                )

              prune_this_layer? = pf.prune_last? and idx == last_idx

              case lstate do
                {:linear, cs, rs} ->
                  {h_n, cs_n, rs_n} =
                    if prune_this_layer? do
                      pf.last_dn_fn.(h, Nx.donatable(cs), Nx.donatable(rs), lw)
                    else
                      dn_fn = elem(pf.layer_fns, idx)
                      dn_fn.(Nx.donatable(h), Nx.donatable(cs), Nx.donatable(rs), lw)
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
                      qsa_fn = elem(pf.layer_fns, idx)

                      qsa_fn.(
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

        {hf,
         %{
           layers: Enum.reverse(new_layers_rev),
           ple: new_ple,
           ple_hist_cpu: new_ple_hist_cpu,
           pos: pos_offset + seq,
           max_seq: engine.max_seq
         }}
      end

    tok =
      if skip_lm_head?,
        do: nil,
        else: pf.lm_fn.(h_final, engine.model.final_hc, engine.model.lm_head)

    if sync?, do: :ok = GPU.sync()

    {tok, updated_caches, engine}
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

    backend = {Backend, device: :gpu}

    ids_gpu = Nx.tensor([prompt_ids], type: :s64) |> Nx.backend_transfer(backend)
    pos_gpu = Nx.tensor(0, type: :s64) |> Nx.backend_transfer(backend)

    h0 = pf.embed_fn.(ids_gpu, engine.model.embed)
    :ok = GPU.sync()
    embed_probe = probe_last_slice(h0, cfg.hidden_size)

    {h_final, probes} =
      if ExpertOffload.any_offloaded?(engine.model) do
        case ExpertOffload.run_probe_layers(
               engine,
               pf,
               h0,
               prompt_ids,
               ids_gpu,
               pos_gpu,
               caches,
               &probe_last_slice/2
             ) do
          {:ok, hf, _layers, _ple, _ple_hist, _slots, layer_probes} ->
            {hf, Map.put(layer_probes, "embed", embed_probe)}

          {:error, reason} ->
            raise RuntimeError, "Qwen4 offloaded probe storage I/O failed: #{inspect(reason)}"
        end
      else
        {hf, _layers_rev, _ple, _ple_hist_cpu, p_map} =
          Enum.zip([0..last_idx, engine.model.layers, caches.layers])
          |> Enum.reduce(
            {h0, [], caches.ple, Map.get(caches, :ple_hist_cpu, %{}), %{"embed" => embed_probe}},
            fn {idx, lw, lstate}, {h, acc, ple_acc, ple_hist_acc, p_acc} ->
              {h, ple_acc, ple_hist_acc, ran_ple?} =
                PLE.apply_step(
                  h,
                  idx,
                  cfg,
                  engine.model.ple,
                  pf.ple_fns,
                  prompt_ids,
                  ids_gpu,
                  ple_acc,
                  ple_hist_acc
                )

              p_acc =
                if ran_ple? do
                  :ok = GPU.sync()
                  Map.put(p_acc, "after_ple", probe_last_slice(h, cfg.hc_dim))
                else
                  p_acc
                end

              prune_this_layer? = pf.prune_last? and idx == last_idx

              {h_n, st_n} =
                case lstate do
                  {:linear, cs, rs} ->
                    {hn, csn, rsn} =
                      if prune_this_layer? do
                        pf.last_dn_fn.(h, Nx.donatable(cs), Nx.donatable(rs), lw)
                      else
                        dn_fn = elem(pf.layer_fns, idx)
                        dn_fn.(Nx.donatable(h), Nx.donatable(cs), Nx.donatable(rs), lw)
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
                        qsa_fn = elem(pf.layer_fns, idx)

                        qsa_fn.(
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

        {hf, p_map}
      end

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

  defp do_run_decode_step(
         engine,
         token_gpu,
         pos_gpu,
         pos_int,
         caches,
         check_caller_inputs?,
         ids_host
       ) do
    {next_tok, caches_next, _layer_alloc_delta} =
      do_run_decode_step_measured(
        engine,
        token_gpu,
        pos_gpu,
        pos_int,
        caches,
        check_caller_inputs?,
        ids_host
      )

    {next_tok, caches_next}
  end

  defp do_run_decode_step_measured(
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
          if is_list(ids_host),
            do: ids_host,
            else: BufferChecks.read_tensor_flat_list_unpinned!(token_gpu)

        {resolved_ids, PLE.ensure_hist_cpu_seeded(caches, engine.model.ple)}
      else
        {ids_host, caches}
      end

    h0 = engine.embed_dec_fn.(ids_gpu, engine.model.embed)

    {:ok, m0} = GPU.memory_info()

    {h_final, new_caches} =
      do_run_decode_layers(engine, h0, ids_gpu, pos_gpu, sparse?, caches, false, ids_host)

    {:ok, m1} = GPU.memory_info()
    layer_alloc_delta = m1.alloc_seq - m0.alloc_seq

    next_tok = engine.lm_dec_fn.(h_final, engine.model.final_hc, engine.model.lm_head)

    {next_tok, Map.merge(new_caches, %{pos: pos_int + 1, max_seq: engine.max_seq}),
     layer_alloc_delta}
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
        BufferChecks.validate_live!(ref, "token_gpu")

        if check_value? do
          _ = BufferChecks.validate_pointer!(ref, 8, "token_gpu", %{})
          BufferChecks.validate_metal4_owned!([ref], expected_device_id)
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
        BufferChecks.read_tensor_flat_list_unpinned!(ids_gpu)
      else
        ids_host
      end

    cond do
      ExpertOffload.any_offloaded?(engine.model) ->
        case ExpertOffload.run_decode_layers(
               engine,
               h0,
               ids_gpu,
               pos_gpu,
               sparse?,
               caches,
               ids_host
             ) do
          {:ok, h_final, new_caches} ->
            {h_final, new_caches}

          {:error, reason} ->
            raise RuntimeError, "Qwen4 offloaded decode storage I/O failed: #{inspect(reason)}"
        end

      engine.block_layers == 4 ->
        Schedule.do_run_decode_block4(engine, h0, ids_gpu, pos_gpu, sparse?, caches, ids_host)

      true ->
        Schedule.run_decode_1layer(engine, h0, ids_gpu, pos_gpu, sparse?, caches, ids_host)
    end
  end

  @doc false
  def run_decode_block4(engine, h0, ids_gpu, pos_gpu, sparse?, caches, ids_host \\ nil) do
    val_opts = engine_cache_val_opts(engine)

    validate_caches_structure!(
      caches,
      engine.model.config,
      Map.get(engine, :max_seq),
      engine.model.ple,
      val_opts
    )

    if Keyword.get(val_opts, :require_gpu?, false) do
      validate_pos_gpu!(pos_gpu, val_opts)
    end

    Schedule.do_run_decode_block4(engine, h0, ids_gpu, pos_gpu, sparse?, caches, ids_host)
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

    if speculative_mode != :none and ExpertOffload.any_offloaded?(engine.model) do
      raise ArgumentError,
            "speculative_mode #{inspect(speculative_mode)} is not supported with :expert_offload enabled"
    end

    unless is_integer(draft_len) and draft_len >= 1 and draft_len <= 15 do
      raise ArgumentError, "invalid :draft_len #{inspect(draft_len)}; expected integer in 1..15"
    end

    unless is_integer(tree_nodes) and tree_nodes >= 2 and tree_nodes <= 16 do
      raise ArgumentError, "invalid :tree_nodes #{inspect(tree_nodes)}; expected integer in 2..16"
    end

    backend = {Backend, device: :gpu, device_id: Map.get(engine, :device_id, 0)}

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
        Schedule.validate_decode_templates!(engine, caches, false)
      end

      if max_decode_pos >= cfg.indexer_budget do
        Schedule.validate_decode_templates!(engine, caches, true)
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

    decode_step_cb = fn eng, t_gpu, p_gpu, p_int, c, ids_host ->
      do_run_decode_step_measured(eng, t_gpu, p_gpu, p_int, c, false, ids_host)
    end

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
          SpeculativeTarget.run_draft_ahead_generate_loop(
            engine,
            session,
            spec_m,
            first_id,
            prompt_len,
            decode_steps,
            caches,
            spec_tapes,
            pos_gpu_by_pos,
            backend,
            decode_step_cb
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
           target_alloc_delta: st.target_alloc_delta_total,
           drafter_alloc_delta: st.drafter_alloc_delta_total,
           target_verify_ms: st.verify_ms_total,
           target_launch_ms: st.target_launch_ms_total,
           target_await_ms: st.target_await_ms_total,
           target_commit_ms: st.commit_ms_total,
           drafter_ms: st.draft_ms_total + st.draft_ahead_ms_total + st.drafter_commit_ms_total,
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
          SpeculativeTarget.run_speculative_generate_loop(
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
            decode_step_cb,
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
end
