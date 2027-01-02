defmodule DarkFlameMaster.Metal4Plan.Liveness do
  @moduledoc false

  import Bitwise
  import DarkFlameMaster.Metal4Plan.ABI

  alias DarkFlameMaster.Metal4Plan
  alias DarkFlameMaster.Metal4Plan.Encode.{Attention, Dispatch}
  alias DarkFlameMaster.Metal4Plan.Lower

  ## Liveness & Scratch Interval Analysis

  # Table-driven op metadata keeps Elixir's set-theoretic type checker from
  # materializing and intersecting 50-branch unions of distinct open-map shapes.
  @op_def_specs %{
    rms_norm: {[:out_id], false},
    qmm: {[:out_id], false},
    qmm_mxfp4: {[:out_id], false},
    qmm_fused: {[:out_id], false},
    qmm_swiglu_aux: {[:out_id, :aux_out_id], false},
    qmm_shortk8_gmix: {[:out_id], false},
    qmm_nax_gmix: {[:out_id], false},
    gated_group_mean: {[:out_id], false},
    bcast_gated_add: {[:out_id], false},
    bcast_gated_add_rms_norm: {[:h_out_id, :norm_out_id], false},
    quant_dequant: {[:out_id], false},
    quant_dequant_mxfp4: {[:out_id], false},
    hadamard32: {[:out_id], false},
    gemm: {[:out_id], false},
    gemm_mixed: {[:out_id], false},
    gemm_v2: {[:out_id], false},
    top_k_norm: {[:val_id, :idx_id], false},
    weighted_combine: {[:out_id], false},
    gather_qmm: {[:out_id], false},
    gather_qmm_glu: {[:out_id], false},
    gather_qmm_combine: {[:out_id], false},
    gather_qmm_combine_shared: {[:out_id], false},
    moe_route_plan: {[], false},
    qkv_post: {[:q_out, :k_out, :v_out, :k_slice_out, :v_slice_out], true},
    qkv_post_ex: {[:q_out_id, :gate_out_id, :k_cache_out_id, :v_cache_out_id], true},
    flash_attention: {[:out_id], false},
    flash_gqa: {[:out_id], false},
    key_compress_append: {[:raw_cache_out_id, :block_cache_out_id], false},
    block_sparse_select: {[:out_id], false},
    kv_compact_path: {[:k_cache_out_id, :v_cache_out_id], true},
    split_swiglu: {[:out_id], false},
    gather_1d: {[:out_id], false},
    slice_nd: {[:out_id], false},
    put_slice_nd: {[:out_id], false},
    arg_reduce: {[:out_id], false},
    iota_s64: {[:out_id], false},
    iota_le_mask: {[:out_id], false},
    cast: {[:out_id], false},
    elem_binary: {[:out_id], false},
    elem_unary: {[:out_id], false},
    causal_depthwise_conv1d: {[:y_id, :state_out_id], true},
    rms_norm_ex: {[:out_id], false},
    gated_delta_step: {[:y_id, :state_out_id], false},
    gated_delta_step_norm: {[:out_id, :state_out_id], false},
    gated_delta_verify_tree: {[:y_id, :delta_tape_id, :k_tape_id, :g_tape_id], false},
    gated_delta_commit_path: {[:state_out_id], false},
    quant_gather_w4: {[:out_id], false},
    q2_lm_head_argmax: {[:out_id], false}
  }

  @op_use_specs %{
    rms_norm: {[:in_id, :gamma_id], [], true},
    qmm: {[:x_id, :w_id, :s_id, :b_id, :res_id], [], true},
    qmm_mxfp4: {[:x_id, :w_id, :s_id, :res_id], [], true},
    qmm_fused: {[:x_id, :gamma_id, :w_id, :s_id, :b_id], [], true},
    qmm_swiglu_aux:
      {[:x_id, :w_main_id, :s_main_id, :b_main_id, :w_aux_id, :s_aux_id, :b_aux_id], [], true},
    qmm_shortk8_gmix: {[:x_id, :w_id, :s_id, :b_id, :aux_id], [], true},
    qmm_nax_gmix: {[:x_id, :w_id, :s_id, :b_id, :aux_id], [], true},
    gated_group_mean: {[:w_id, :x_id], [], false},
    bcast_gated_add: {[:base_id, :src_id, :scale_id], [], false},
    bcast_gated_add_rms_norm: {[:base_id, :src_id, :scale_id, :gamma_id], [], true},
    quant_dequant: {[:w_id, :s_id, :b_id], [], true},
    quant_dequant_mxfp4: {[:w_id, :s_id], [], false},
    hadamard32: {[:in_id], [], false},
    gemm: {[:a_id, :b_id, :res_id], [], true},
    gemm_mixed: {[:a_id, :b_id, :res_id], [], true},
    gemm_v2: {[:a_id, :b_id, :res_id], [], true},
    top_k_norm: {[:in_id], [], false},
    weighted_combine: {[:x_id, :w_id, :res_id], [:res_gate_id], true},
    gather_qmm: {[:x_id, :w_id, :s_id, :b_id, :rhs_idx_id, :lhs_idx_id], [], true},
    gather_qmm_glu:
      {[:x_id, :gate_w_id, :gate_s_id, :gate_b_id, :up_w_id, :up_s_id, :up_b_id, :rhs_idx_id], [],
       true},
    gather_qmm_combine:
      {[:mid_id, :w_id, :s_id, :b_id, :rhs_idx_id, :w_route_id, :res_id], [:res_gate_id], true},
    gather_qmm_combine_shared:
      {[
         :mid_id,
         :w_id,
         :s_id,
         :b_id,
         :rhs_idx_id,
         :w_route_id,
         :sh_x_id,
         :sh_w_id,
         :sh_s_id,
         :sh_b_id
       ], [:res_gate_id, :hc_base_id, :hc_scale_id], true},
    moe_route_plan: {[:rhs_idx_id], [], false},
    qkv_post_ex:
      {[
         :q_in_id,
         :k_in_id,
         :v_in_id,
         :k_cache_in_id,
         :v_cache_in_id,
         :q_gam_id,
         :k_gam_id,
         :pos_id
       ], [], true},
    flash_attention: {[:q_id, :k_id, :v_id, :mask_id], [], true},
    flash_gqa:
      {[:q_id, :k_id, :v_id, :pos_id, :sel_id, :mask_id, :tree_mask_id, :gate_id], [], true},
    key_compress_append:
      {[:raw_k_id, :k_gam_id, :pos_id, :raw_cache_in_id, :block_cache_in_id], [], true},
    block_sparse_select: {[:q_id, :q_gam_id, :block_cache_id, :pos_id], [], true},
    kv_compact_path: {[:k_cache_in_id, :v_cache_in_id, :path_id, :pos_id, :len_id], [], true},
    split_swiglu: {[:src_id], [], false},
    gather_1d: {[:table_id, :indices_id], [], false},
    slice_nd: {[:src_id], [], false},
    put_slice_nd: {[:target_id, :slice_id, :dyn_id], [], true},
    arg_reduce: {[:in_id], [], false},
    iota_s64: {[], [], false},
    iota_le_mask: {[:pos_id], [], false},
    cast: {[:in_id], [], false},
    elem_binary: {[:a_id, :b_id], [], true},
    elem_unary: {[:in_id], [], false},
    causal_depthwise_conv1d: {[:x_id, :w_id, :bias_id, :mask_id, :state_in_id], [], true},
    rms_norm_ex: {[:in_id, :gamma_id, :gate_id, :res_id], [], true},
    gated_delta_step:
      {[
         :q_id,
         :k_id,
         :v_id,
         :g_or_a_id,
         :beta_or_b_id,
         :a_log_id,
         :dt_bias_id,
         :mask_id,
         :state_in_id
       ], [], true},
    gated_delta_step_norm:
      {[
         :q_id,
         :k_id,
         :v_id,
         :g_or_a_id,
         :beta_or_b_id,
         :a_log_id,
         :dt_bias_id,
         :gamma_id,
         :gate_id,
         :state_in_id
       ], [], true},
    gated_delta_verify_tree:
      {[
         :q_id,
         :k_id,
         :v_id,
         :g_or_a_id,
         :beta_or_b_id,
         :a_log_id,
         :dt_bias_id,
         :parents_id,
         :state_in_id
       ], [], true},
    gated_delta_commit_path:
      {[:k_tape_id, :delta_tape_id, :g_tape_id, :path_id, :state_in_id], [], false},
    q2_lm_head_argmax: {[:x_id, :w_id, :s_id, :b_id, :w2_id, :sb2_id], [], false}
  }

  def op_defs({:copy_node, _src, dst, _b}), do: [dst]
  def op_defs({:copy_to_out, _src, _slot, _b}), do: []
  def op_defs({:copy_out_to_out, _s1, _s2, _b}), do: []

  def op_defs({:inplace_elem_binary_group, s}) when is_map(s) do
    Enum.map(Map.fetch!(s, :entries), &Map.fetch!(&1, :out_id))
  end

  def op_defs({:jit, s}) when is_map(s), do: Map.fetch!(s, :out_ids)

  def op_defs({tag, s}) when is_atom(tag) and is_map(s) do
    {req_keys, reject_nil?} = Map.fetch!(@op_def_specs, tag)
    collect_map_ids(s, req_keys, [], reject_nil?)
  end

  def op_uses({:copy_node, src, _dst, _b}), do: [src]
  def op_uses({:copy_to_out, src, _slot, _b}), do: [src]
  def op_uses({:copy_out_to_out, _s1, _s2, _b}), do: []

  def op_uses({:qkv_post, s}) when is_map(s) do
    scatter = Map.fetch!(s, :scatter)
    dyn = Map.fetch!(scatter, :dyn)
    dyn_id = if dyn, do: Map.fetch!(dyn, :id), else: nil

    [
      Map.fetch!(s, :q_input),
      Map.fetch!(s, :k_input),
      Map.fetch!(s, :v_input),
      Map.fetch!(s, :cos),
      Map.fetch!(s, :sin),
      Map.fetch!(s, :k_target),
      Map.fetch!(s, :v_target),
      Map.fetch!(s, :q_norm_gamma),
      Map.fetch!(s, :k_norm_gamma),
      dyn_id
    ]
    |> Enum.reject(&is_nil/1)
  end

  def op_uses({:inplace_elem_binary_group, s}) when is_map(s) do
    Enum.flat_map(Map.fetch!(s, :entries), fn e ->
      [Map.fetch!(e, :state_in_id), Map.fetch!(e, :rhs_id)]
    end)
  end

  def op_uses({:quant_gather_w4, s}) when is_map(s) do
    [Map.fetch!(s, :ids_id) | Map.fetch!(s, :data_ids)]
  end

  def op_uses({:jit, s}) when is_map(s), do: Map.fetch!(s, :in_ids)

  def op_uses({tag, s}) when is_atom(tag) and is_map(s) do
    {req_keys, opt_keys, reject_nil?} = Map.fetch!(@op_use_specs, tag)
    collect_map_ids(s, req_keys, opt_keys, reject_nil?)
  end

  defp collect_map_ids(s, req_keys, opt_keys, reject_nil?) do
    ids =
      Enum.map(req_keys, &Map.fetch!(s, &1)) ++
        Enum.map(opt_keys, &Map.get(s, &1))

    if reject_nil?, do: Enum.reject(ids, &is_nil/1), else: ids
  end

  defp op_ephemeral_def({:flash_attention, s}) when is_map(s),
    do: {:ok, {:fd_tmp, Map.fetch!(s, :id)}}

  defp op_ephemeral_def({:flash_gqa, s}) when is_map(s),
    do: {:ok, {:fd_gqa_tmp, Map.fetch!(s, :out_id)}}

  defp op_ephemeral_def({:block_sparse_select, s}) when is_map(s),
    do: {:ok, {:block_score_tmp, Map.fetch!(s, :out_id)}}

  defp op_ephemeral_def({:arg_reduce, s}) when is_map(s),
    do: {:ok, {:arg_tmp, Map.fetch!(s, :id)}}

  defp op_ephemeral_def({:moe_route_plan, s}) when is_map(s),
    do: {:ok, {:moe_route_tmp, Map.fetch!(s, :id)}}

  defp op_ephemeral_def({:qmm, s}) when is_map(s),
    do: {:ok, {:qmm_splitk_tmp, Map.fetch!(s, :out_id)}}

  defp op_ephemeral_def({:gemm, s}) when is_map(s),
    do: {:ok, {:gemm_splitk_tmp, Map.fetch!(s, :out_id)}}

  defp op_ephemeral_def({:gemm_mixed, s}) when is_map(s),
    do: {:ok, {:gemm_mixed_splitk_tmp, Map.fetch!(s, :out_id)}}

  defp op_ephemeral_def({:top_k_norm, s}) when is_map(s),
    do: {:ok, {:topk_radix_tmp, Map.fetch!(s, :val_id)}}

  defp op_ephemeral_def({:q2_lm_head_argmax, s}) when is_map(s),
    do: {:ok, {:q2_shortlist_tmp, Map.fetch!(s, :out_id)}}

  defp op_ephemeral_def({:gated_delta_step, s}) when is_map(s),
    do: {:ok, {:gdn_chunk_tmp, Map.fetch!(s, :y_id)}}

  defp op_ephemeral_def({:gather_qmm_glu, s}) when is_map(s),
    do: {:ok, {:moe_glu_split_tmp, Map.fetch!(s, :id)}}

  defp op_ephemeral_def(_op), do: :none

  defp op_ephemeral_use({tag, s}) when tag in [:gather_qmm, :gather_qmm_glu] and is_map(s) do
    case Map.get(s, :route_id) do
      nil -> :none
      rid -> {:ok, {:moe_route_tmp, rid}}
    end
  end

  defp op_ephemeral_use(_op), do: :none

  def compute_scratch_intervals(ops, input_slots, output_primary, aliases) do
    indexed = Enum.with_index(ops)

    # Record first definition index and last use index for every non-input, non-output, non-alias node
    {defs, uses} =
      Enum.reduce(indexed, {%{}, %{}}, fn {op, idx}, {d_acc, u_acc} ->
        d_acc =
          Enum.reduce(op_defs(op), d_acc, fn nid, acc ->
            if Map.has_key?(input_slots, nid) or Map.has_key?(output_primary, nid) or
                 Map.has_key?(aliases, nid) do
              acc
            else
              Map.put_new(acc, nid, idx)
            end
          end)

        u_acc =
          Enum.reduce(op_uses(op), u_acc, fn raw_nid, acc ->
            {root, _} = Lower.resolve_alias_chain(raw_nid, aliases)
            Map.update(acc, root, idx, &max(&1, idx))
          end)

        # Also reserve ephemeral split/routing scratch for flash_attention, flash_gqa, parallel arg_reduce, moe_route_plan, split-K qmm, and radix top_k
        d_acc =
          case op_ephemeral_def(op) do
            {:ok, key} -> Map.put(d_acc, key, idx)
            :none -> d_acc
          end

        u_acc =
          case op_ephemeral_use(op) do
            {:ok, key} -> Map.update(u_acc, key, idx, &max(&1, idx))
            :none -> u_acc
          end

        {d_acc, u_acc}
      end)

    defs
    |> Enum.map(fn {key, def_idx} ->
      last_use =
        case key do
          {:fd_tmp, _} -> def_idx
          {:fd_gqa_tmp, _} -> def_idx
          {:block_score_tmp, _} -> def_idx
          {:arg_tmp, _} -> def_idx
          {:qmm_splitk_tmp, _} -> def_idx
          {:gemm_splitk_tmp, _} -> def_idx
          {:gemm_mixed_splitk_tmp, _} -> def_idx
          {:topk_radix_tmp, _} -> def_idx
          {:q2_shortlist_tmp, _} -> def_idx
          {:gdn_chunk_tmp, _} -> def_idx
          {:moe_glu_split_tmp, _} -> def_idx
          {:moe_route_tmp, _} -> max(def_idx, Map.get(uses, key, def_idx))
          nid -> max(def_idx, Map.get(uses, nid, def_idx))
        end

      {key, def_idx, last_use}
    end)
    |> Enum.sort_by(fn {_k, def_idx, _lu} -> def_idx end)
  end

  ## Concrete Per-Call Encoding -> Binary POD Buffer

  def do_encode(%Metal4Plan{} = plan, dims_tuple) do
    try do
      do_encode_checked(plan, dims_tuple)
    catch
      :throw, :metal4_encode_unsupported -> :unsupported
    end
  end

  defp do_encode_checked(%Metal4Plan{} = plan, dims_tuple) do
    staged_w4_ok? = Map.get(plan, :staged_w4_ok?, Map.get(plan, :fast_nax_ok?, true))
    prefill_nax_ok? = Map.get(plan, :prefill_nax_ok?, Map.get(plan, :fast_nax_ok?, true))
    apple11? = Map.get(plan, :apple11?, false) == true
    metal41_ok? = Map.get(plan, :metal41_ok?, false) == true
    persistent_tg_128 = Map.get(plan, :persistent_tg_128, 0) || 0
    gpu_core_count = Map.get(plan, :gpu_core_count, 0) || 0

    # 1. Pre-evaluate dynamic sizes for all scratch keys + FlashDecode/ArgReduce/MoE/Indexer/SplitK/TopK plans
    q2_shortlist = compute_q2_shortlist_meta(plan.ops, dims_tuple)
    gdn_chunk = compute_gdn_chunk_meta(plan.ops, dims_tuple)

    {qmm_splitk, gemm_splitk, gemm_mixed_splitk} =
      compute_splitk_meta(plan.ops, dims_tuple, plan.aliases, staged_w4_ok?, gpu_core_count)

    moe_routes = compute_moe_route_meta(plan.ops, dims_tuple, staged_w4_ok?)
    topk_radix = compute_topk_radix_meta(plan.ops, dims_tuple)

    {fa_splits, fd_gqa_splits, arg_splits, block_scores} =
      compute_attn_arg_meta(plan.ops, dims_tuple, prefill_nax_ok?)

    moe_glu_split =
      compute_moe_glu_split_meta(plan.ops, dims_tuple, moe_routes, gpu_core_count)

    # 2. Greedy first-fit liveness scratch packing (256-byte aligned)
    {scratch_map, total_scratch} =
      Enum.reduce(plan.scratch_intervals, {%{}, [], 0}, fn {key, def_i, last_i},
                                                           {smap, active, peak} ->
        sz =
          case key do
            {:fd_tmp, fid} ->
              {_, _, {_, _, _, tot}} = Map.fetch!(fa_splits, fid)
              tot

            {:fd_gqa_tmp, oid} ->
              {_, _, {_, _, _, tot}} = Map.fetch!(fd_gqa_splits, oid)
              tot

            {:block_score_tmp, oid} ->
              {_mb, sc_len} = Map.fetch!(block_scores, oid)
              sc_len

            {:arg_tmp, aid} ->
              {_, _, _, _, tot} = Map.fetch!(arg_splits, aid)
              tot

            {:moe_route_tmp, rid} ->
              Map.fetch!(moe_routes, rid).total_bytes

            {:qmm_splitk_tmp, oid} ->
              {_sk, tot} = Map.fetch!(qmm_splitk, oid)
              tot

            {:gemm_splitk_tmp, oid} ->
              {_sk, tot} = Map.fetch!(gemm_splitk, oid)
              tot

            {:gemm_mixed_splitk_tmp, oid} ->
              {_sk, tot} = Map.fetch!(gemm_mixed_splitk, oid)
              tot

            {:topk_radix_tmp, oid} ->
              Map.fetch!(topk_radix, oid).total_bytes

            {:q2_shortlist_tmp, oid} ->
              {_, _, _, _, tot} = Map.fetch!(q2_shortlist, oid)
              tot

            {:gdn_chunk_tmp, oid} ->
              {_, _, _, _, tot} = Map.fetch!(gdn_chunk, oid)
              tot

            {:moe_glu_split_tmp, gid} ->
              {_, _, _, tot} = Map.fetch!(moe_glu_split, gid)
              tot

            nid ->
              eval_dim(Map.fetch!(plan.node_bytes, nid), dims_tuple)
          end

        if sz < 0, do: throw(:metal4_encode_unsupported)
        aligned_sz = align256(sz)

        if aligned_sz == 0 do
          {Map.put(smap, key, {0, 0}), active, peak}
        else
          live = Enum.filter(active, fn {_off, _end, end_i} -> end_i >= def_i end)
          off = find_free_gap(live, aligned_sz)
          new_end = off + aligned_sz
          new_active = Enum.sort_by([{off, new_end, last_i} | live], &elem(&1, 0))
          {Map.put(smap, key, {off, sz}), new_active, max(peak, new_end)}
        end
      end)
      |> then(fn {smap, _active, peak} -> {smap, u64!(peak)} end)

    ctx = %{
      plan: plan,
      dims: dims_tuple,
      scratch: scratch_map,
      fa_splits: fa_splits,
      fd_gqa_splits: fd_gqa_splits,
      arg_splits: arg_splits,
      moe_routes: moe_routes,
      block_scores: block_scores,
      qmm_splitk: qmm_splitk,
      gemm_splitk: gemm_splitk,
      gemm_mixed_splitk: gemm_mixed_splitk,
      topk_radix: topk_radix,
      q2_shortlist: q2_shortlist,
      gdn_chunk: gdn_chunk,
      moe_glu_split: moe_glu_split,
      staged_w4_ok?: staged_w4_ok?,
      prefill_nax_ok?: prefill_nax_ok?,
      apple11?: apple11?,
      metal41_ok?: metal41_ok?,
      persistent_tg_128: persistent_tg_128,
      gpu_core_count: gpu_core_count
    }

    cmds =
      plan.ops
      |> Enum.flat_map(&Dispatch.encode_op(&1, ctx))

    ncmd = length(cmds)

    any_nonempty_output? =
      Enum.any?(plan.output_bytes || [], fn bytes_expr -> eval_dim(bytes_expr, dims_tuple) > 0 end)

    if ncmd > max_cmds() or (ncmd == 0 and any_nonempty_output?) do
      throw(:metal4_encode_unsupported)
    end

    hdr_flags =
      if(plan_requires_flush?(plan.ops), do: plan_flag_flush(), else: 0) |||
        if(plan_prefers_concurrent?(plan.ops, dims_tuple), do: plan_flag_concurrent(), else: 0)

    hdr =
      <<plan_magic()::unsigned-little-32, plan_abi()::unsigned-little-32,
        u32!(ncmd)::unsigned-little-32, u32!(hdr_flags)::unsigned-little-32,
        u64!(total_scratch)::unsigned-little-64>>

    {:ok, IO.iodata_to_binary([hdr | cmds]), total_scratch}
  end

  defp plan_prefers_concurrent?(ops, dims_tuple) do
    if length(ops) < 4 do
      false
    else
      # MTL4ComputeCommandEncoder (API=4) is natively concurrent and injects an explicit
      # barrierAfterEncoderStages before every dispatch when serial, so decode plans (M <= 8)
      # with independent projections/MoE branches benefit from hazard-tracked concurrency.
      # Metal 3 (API=3) keeps the M > 8 cutoff to avoid memoryBarrierWithResources overhead.
      api_v4? =
        case Map.get(Metal4Plan.bridge_info(), :api_version, 0) do
          v when is_integer(v) and v >= 4 -> true
          v when is_integer(v) and v > 0 -> false
          _ -> System.get_env("DFM_M4_API") == "4"
        end

      Enum.any?(ops, fn
        {:qmm, s} -> api_v4? or eval_dim(s.m, dims_tuple) > 8
        {:qmm_nax_gmix, s} -> api_v4? or eval_dim(s.m, dims_tuple) > 8
        {:qmm_mxfp4, s} -> api_v4? or eval_dim(s.m, dims_tuple) > 8
        {:qmm_fused, _s} -> api_v4?
        {:qmm_swiglu_aux, _s} -> api_v4?
        {:gemm, s} -> api_v4? or eval_dim(s.m, dims_tuple) > 8
        {:gemm_mixed, s} -> api_v4? or eval_dim(s.m, dims_tuple) > 8
        {:gemm_v2, s} -> api_v4? or eval_dim(s.m, dims_tuple) > 8
        {:gather_qmm, s} -> api_v4? or eval_dim(s.pairs, dims_tuple) > 8
        {:gather_qmm_glu, s} -> api_v4? or eval_dim(s.m, dims_tuple) > 8
        {:gather_qmm_combine, _s} -> api_v4?
        {:gather_qmm_combine_shared, _s} -> api_v4?
        {:flash_attention, s} -> api_v4? or eval_dim(s.s_q, dims_tuple) > 8
        {:flash_gqa, s} -> api_v4? or eval_dim(s.s_q, dims_tuple) > 8
        {:gated_delta_step, s} -> api_v4? or eval_dim(s.t, dims_tuple) > 8
        {:gated_delta_verify_tree, s} -> api_v4? or eval_dim(s.m, dims_tuple) > 8
        _ -> false
      end)
    end
  end

  @disabled_moe_route %{
    enabled?: false,
    bm: 0,
    max_tiles: 0,
    sp_off: 0,
    sp_len: 0,
    td_off: 0,
    td_len: 0,
    nt_off: 0,
    total_bytes: 0
  }

  @disabled_topk_radix %{
    enabled?: false,
    splits: 0,
    cand_cap: 0,
    hist_off: 0,
    hist_len: 0,
    cnt_off: 0,
    cnt_len: 0,
    cv_off: 0,
    ci_off: 0,
    cand_len: 0,
    total_bytes: 0
  }

  defp compute_attn_arg_meta(ops, dims_tuple, prefill_nax_ok?) do
    Enum.reduce(ops, {%{}, %{}, %{}, %{}}, fn
      {:flash_attention, s}, {fa_acc, gqa_acc, arg_acc, bs_acc} ->
        s_q = eval_dim(s.s_q, dims_tuple)
        s_kv = eval_dim(s.s_kv, dims_tuple)
        b = eval_dim(s.b, dims_tuple)

        can_prefill_d256? =
          s.d == 256 and s.type in [{:bf, 16}, {:f, 16}] and prefill_nax_ok? and
            (not s.causal? or s_kv >= s_q) and s_q <= max_i32() and s_kv <= max_i32()

        use_decode? =
          s_q <= 8 or
            not (s.d in [64, 128] or can_prefill_d256?) or
            (s.type in [{:bf, 16}, {:f, 16}] and not prefill_nax_ok?)

        splits = if use_decode?, do: Attention.choose_fd_splits(s, s_kv), else: 0

        tmp_bytes =
          if splits > 1 and b > 0 and s_q > 0 and s_kv > 0 do
            rows = b * s.h_q * s_q
            po_len = rows * splits * s.d * 4
            pml_len = rows * splits * 2 * 4
            po_stride = align256(po_len)
            pml_stride = align256(pml_len)
            {po_len, po_stride, pml_len, po_stride + pml_stride}
          else
            {0, 0, 0, 0}
          end

        {Map.put(fa_acc, s.id, {use_decode?, splits, tmp_bytes}), gqa_acc, arg_acc, bs_acc}

      {:flash_gqa, s}, {fa_acc, gqa_acc, arg_acc, bs_acc} ->
        b = eval_dim(s.b, dims_tuple)
        s_q = eval_dim(s.s_q, dims_tuple)
        cap = eval_dim(s.capacity, dims_tuple)
        sel_len = eval_dim(s.sel_len, dims_tuple)

        use_prefill_d256? =
          s.d == 256 and s.type in [{:bf, 16}, {:f, 16}] and prefill_nax_ok? and
            not Map.get(s, :tree_mask?, false) and
            not (s.has_mask? and not s.sparse?) and
            s_q > 8 and s_q <= max_i32() and cap <= max_i32()

        pos_static = eval_dim(s.pos_static, dims_tuple)

        splits =
          if use_prefill_d256?,
            do: 0,
            else: Attention.choose_fd_gqa_splits(s, b, s_q, cap, sel_len, pos_static)

        tmp_bytes =
          if splits > 1 and b > 0 and s_q > 0 and cap > 0 do
            rows = b * s.h_q * s_q
            po_len = rows * splits * s.d * 4
            pml_len = rows * splits * 2 * 4
            po_stride = align256(po_len)
            pml_stride = align256(pml_len)
            {po_len, po_stride, pml_len, po_stride + pml_stride}
          else
            {0, 0, 0, 0}
          end

        {fa_acc, Map.put(gqa_acc, s.out_id, {use_prefill_d256?, splits, tmp_bytes}), arg_acc,
         bs_acc}

      {:block_sparse_select, s}, {fa_acc, gqa_acc, arg_acc, bs_acc} ->
        b = eval_dim(s.b, dims_tuple)
        t = eval_dim(s.t, dims_tuple)
        cap = eval_dim(s.capacity, dims_tuple)
        max_blocks = if cap >= s.compress_ratio, do: div(cap, s.compress_ratio), else: 0
        sc_len = if b > 0 and t > 0 and max_blocks > 0, do: b * t * max_blocks * 4, else: 0

        {fa_acc, gqa_acc, arg_acc, Map.put(bs_acc, s.out_id, {max_blocks, sc_len})}

      {:arg_reduce, s}, {fa_acc, gqa_acc, arg_acc, bs_acc} ->
        outer = eval_dim(s.outer_size, dims_tuple)
        red = eval_dim(s.red_size, dims_tuple)

        entry =
          if outer > 0 and outer <= 16 and red >= 8192 do
            splits = min(64, max(2, ceil_div(red, 2048)))
            pv_len = outer * splits * 8
            pi_len = outer * splits * 8
            pv_stride = align256(pv_len)
            pi_stride = align256(pi_len)
            {splits, pv_len, pv_stride, pi_len, pv_stride + pi_stride}
          else
            {1, 0, 0, 0, 0}
          end

        {fa_acc, gqa_acc, Map.put(arg_acc, s.id, entry), bs_acc}

      _, acc ->
        acc
    end)
  end

  defp compute_moe_route_meta(ops, dims_tuple, staged_w4_ok?) do
    Enum.reduce(ops, %{}, fn
      {:moe_route_plan, s}, acc ->
        pairs = eval_dim(s.pairs, dims_tuple)
        e = eval_dim(s.e, dims_tuple)

        eval_t_dims =
          s.t_dims
          |> Enum.map(&eval_dim(&1, dims_tuple))
          |> Enum.filter(&(&1 > 0))

        use_prefill? =
          staged_w4_ok? and e > 0 and e <= 1024 and pairs > 0 and
            if eval_t_dims != [] do
              pairs > 256 or Enum.any?(eval_t_dims, &(ceil_div(pairs, &1) > 8))
            else
              pairs > 64
            end

        entry =
          if use_prefill? do
            bm = if pairs < 12 * e, do: 16, else: 32
            max_tiles = div(pairs, bm) + e + 1
            sp_len = pairs * 4
            sp_stride = align256(sp_len)
            td_len = max_tiles * 16
            td_stride = align256(td_len)
            nt_off = sp_stride + td_stride

            %{
              enabled?: true,
              bm: bm,
              max_tiles: max_tiles,
              sp_off: 0,
              sp_len: sp_len,
              td_off: sp_stride,
              td_len: td_len,
              nt_off: nt_off,
              total_bytes: nt_off + 256
            }
          else
            @disabled_moe_route
          end

        Map.put(acc, s.id, entry)

      _, acc ->
        acc
    end)
  end

  defp compute_topk_radix_meta(ops, dims_tuple) do
    Enum.reduce(ops, %{}, fn
      {:top_k_norm, s}, acc ->
        rows = eval_dim(s.rows, dims_tuple)
        cols = eval_dim(s.cols, dims_tuple)
        k = eval_dim(s.k, dims_tuple)

        entry =
          if rows > 0 and rows <= 4096 and cols >= k and k >= 1 and k <= 64 and
               (cols >= 2048 or k > 32) do
            splits =
              cond do
                cols < 4096 -> 1
                rows == 1 -> 64
                rows <= 4 -> 32
                rows <= 8 -> 16
                rows <= 32 -> 8
                true -> 1
              end

            cand_cap = max(512, splits * k)
            hist_len = rows * 2048 * 4
            hist_stride = align256(hist_len)
            cnt_len = rows * 4
            cnt_stride = align256(cnt_len)
            cand_len = rows * cand_cap * 4
            cand_stride = align256(cand_len)
            cnt_off = hist_stride
            cv_off = cnt_off + cnt_stride
            ci_off = cv_off + cand_stride

            %{
              enabled?: true,
              splits: splits,
              cand_cap: cand_cap,
              hist_off: 0,
              hist_len: hist_len,
              cnt_off: cnt_off,
              cnt_len: cnt_len,
              cv_off: cv_off,
              ci_off: ci_off,
              cand_len: cand_len,
              total_bytes: ci_off + cand_stride
            }
          else
            @disabled_topk_radix
          end

        Map.put(acc, s.val_id, entry)

      _, acc ->
        acc
    end)
  end

  defp compute_splitk_meta(ops, dims_tuple, aliases, staged_w4_ok?, gpu_core_count) do
    target_tgs = max(gpu_core_count * 4, 48)

    Enum.reduce(ops, {%{}, %{}, %{}}, fn
      {:qmm, s}, {q_acc, g_acc, gm_acc} ->
        m = eval_dim(s.m, dims_tuple)
        n = eval_dim(s.n, dims_tuple)
        k = eval_dim(s.k, dims_tuple)
        {_xr, x_off_expr} = Lower.resolve_alias_chain(s.x_id, aliases)
        {_wr, w_off_expr} = Lower.resolve_alias_chain(s.w_id, aliases)
        x_off = eval_dim(x_off_expr, dims_tuple)
        w_off = eval_dim(w_off_expr, dims_tuple)

        entry =
          if staged_w4_ok? and s.bits == 4 and s.type in [{:bf, 16}, {:f, 16}] and
               s.group_size == 64 and s.has_bias? and m > 8 and n >= 1 and k >= 2048 and
               rem(k, 64) == 0 and rem(x_off, 8) == 0 and rem(w_off, 16) == 0 and
               m <= max_i32() and n <= max_i32() and k <= max_i32() and m * n <= 262_144 do
            pick_splitk_budget(m, n, k, 64, 64, 64, target_tgs)
          else
            {1, 0}
          end

        {Map.put(q_acc, s.out_id, entry), g_acc, gm_acc}

      {:gemm, s}, {q_acc, g_acc, gm_acc} ->
        m = eval_dim(s.m, dims_tuple)
        n = eval_dim(s.n, dims_tuple)
        k = eval_dim(s.k, dims_tuple)
        batch = eval_dim(s.batch, dims_tuple)

        delegates_gemv? =
          s.type in [{:bf, 16}, {:f, 16}] and s.trans_b? and m <= 8 and s.res_id == nil

        entry =
          if s.type in [{:bf, 16}, {:f, 16}] and not delegates_gemv? and batch == 1 and
               m > 0 and n > 0 and n <= 256 and k >= 2048 and
               m <= max_i32() and n <= max_i32() and k <= max_i32() and m * n <= 262_144 do
            pick_splitk_budget(m, n, k, 64, 64, 64, target_tgs)
          else
            {1, 0}
          end

        {q_acc, Map.put(g_acc, s.out_id, entry), gm_acc}

      {:gemm_mixed, s}, {q_acc, g_acc, gm_acc} ->
        m = eval_dim(s.m, dims_tuple)
        n = eval_dim(s.n, dims_tuple)
        k = eval_dim(s.k, dims_tuple)
        batch = eval_dim(s.batch, dims_tuple)
        use_gemv? = m <= 8 and s.trans_b?

        entry =
          if not use_gemv? and batch == 1 and m > 0 and n > 0 and n <= 256 and k >= 2048 and
               m <= max_i32() and n <= max_i32() and k <= max_i32() and m * n <= 262_144 do
            {bm, bn, bk} = if s.lhs_type == {:f, 32}, do: {32, 32, 32}, else: {64, 64, 64}
            pick_splitk_budget(m, n, k, bm, bn, bk, target_tgs)
          else
            {1, 0}
          end

        {q_acc, g_acc, Map.put(gm_acc, s.out_id, entry)}

      _, acc ->
        acc
    end)
  end

  defp pick_splitk_budget(m, n, k, bm, bn, bk, target_tgs) do
    base_tgs = ceil_div(n, bn) * ceil_div(m, bm)

    if base_tgs < target_tgs do
      k_chunks = ceil_div(k, bk)
      target_sk = ceil_div(target_tgs, max(base_tgs, 1))
      max_sk_k = div(k_chunks, 8)
      max_sk_mem = div(8_388_608, max(m * n * 4, 1))
      sk = min(min(target_sk, 16), min(max_sk_k, max_sk_mem))
      if sk >= 2, do: {sk, sk * m * n * 4}, else: {1, 0}
    else
      {1, 0}
    end
  end

  defp compute_gdn_chunk_meta(ops, dims_tuple) do
    enabled? = System.get_env("DFM_M4_GDN_2PASS") != "0"

    Enum.reduce(ops, %{}, fn
      {:gated_delta_step, s}, acc ->
        b = eval_dim(s.b, dims_tuple)
        t = eval_dim(s.t, dims_tuple)
        hk = eval_dim(s.hk, dims_tuple)
        hv = eval_dim(s.hv, dims_tuple)
        dk = eval_dim(s.dk, dims_tuple)
        dv = eval_dim(s.dv, dims_tuple)

        entry =
          if enabled? and s.type in [{:bf, 16}, {:f, 16}] and s.mask_id == nil and
               b > 0 and t >= 32 and hk > 0 and hv > 0 and rem(hv, hk) == 0 and
               dk == 128 and dv > 0 and rem(dv, 16) == 0 do
            nc = ceil_div(t, 16)
            kq_bytes = b * hk * nc * 8192
            tm_bytes = b * hv * nc * 2560
            tot = kq_bytes + tm_bytes

            if tot <= 134_217_728 do
              {true, nc, kq_bytes, tm_bytes, tot}
            else
              {false, 0, 0, 0, 0}
            end
          else
            {false, 0, 0, 0, 0}
          end

        Map.put(acc, s.y_id, entry)

      _, acc ->
        acc
    end)
  end

  defp compute_q2_shortlist_meta(ops, dims_tuple) do
    Enum.reduce(ops, %{}, fn
      {:q2_lm_head_argmax, s}, acc ->
        n = eval_dim(s.n, dims_tuple)

        entry =
          if n > 0 and s.rows_per_sg >= 1 and s.rows_per_sg <= 128 do
            gx = ceil_div(n, 4 * s.rows_per_sg)
            num_cands = gx * 8
            cand_len = num_cands * 4
            cand_stride = align256(cand_len)
            {gx, num_cands, cand_len, cand_stride, cand_stride * 2}
          else
            {0, 0, 0, 0, 0}
          end

        Map.put(acc, s.out_id, entry)

      _, acc ->
        acc
    end)
  end

  defp compute_moe_glu_split_meta(ops, dims_tuple, moe_routes, gpu_core_count) do
    wide_die? = DarkFlameMaster.Metal4Plan.MoePeephole.wide_gpu_die?(gpu_core_count)
    forced_glu? = DarkFlameMaster.Metal4Plan.MoePeephole.moe_expert_glu_forced?()

    Enum.reduce(ops, %{}, fn
      {:gather_qmm_glu, s}, acc ->
        bits = Map.get(s, :bits, 4)
        route_entry = if bits == 4, do: Map.get(moe_routes, Map.get(s, :route_id)), else: nil

        entry =
          case route_entry do
            %{enabled?: true, bm: 16}
            when wide_die? and not forced_glu? and s.paired? ->
              m = eval_dim(s.m, dims_tuple)
              k_top = eval_dim(s.k_top, dims_tuple)
              n = eval_dim(s.n, dims_tuple)
              round_step? = Map.get(s, :round_step?, false)

              if round_step? and m > 0 and k_top > 0 and n > 0 and m * k_top * n <= max_u32() do
                buf_len = m * k_top * n * 2
                buf_stride = align256(buf_len)
                {true, buf_len, buf_stride, buf_stride * 2}
              else
                {false, 0, 0, 0}
              end

            _ ->
              {false, 0, 0, 0}
          end

        Map.put(acc, s.id, entry)

      _, acc ->
        acc
    end)
  end

  defp plan_requires_flush?(ops) do
    Enum.any?(ops, fn
      {:arg_reduce, _} -> true
      {:q2_lm_head_argmax, _} -> true
      _ -> false
    end)
  end

  defp find_free_gap(sorted_live, needed) do
    find_free_gap(sorted_live, 0, needed)
  end

  defp find_free_gap([], cur, _needed), do: cur

  defp find_free_gap([{s, e, _} | rest], cur, needed) do
    if cur + needed <= s do
      cur
    else
      find_free_gap(rest, max(cur, e), needed)
    end
  end

  def resolve_buf(nid, flags, %{plan: plan, dims: dims, scratch: scratch}) do
    {root, alias_off_expr} = Lower.resolve_alias_chain(nid, plan.aliases)
    alias_off = eval_dim(alias_off_expr, dims)
    len = eval_dim(Map.fetch!(plan.node_bytes, nid), dims)

    if len == 0 do
      null_arg()
    else
      cond do
        Map.has_key?(plan.input_slots, root) ->
          slot = Map.fetch!(plan.input_slots, root)
          make_arg(space_in(), flags, slot, alias_off, len)

        Map.has_key?(plan.output_primary, root) ->
          slot = Map.fetch!(plan.output_primary, root)
          make_arg(space_out(), flags, slot, alias_off, len)

        true ->
          {base_off, _cap} = Map.fetch!(scratch, root)
          make_arg(space_scratch(), flags, 0, base_off + alias_off, len)
      end
    end
  end

  # Multi-state MSL Section 5.2 in-place helper: emits one SKIP_IF_SAME_BUF COPY_BYTES
  # per mutable state output before the stateful op binds each state output once as RW.
  def encode_state_init_copies(state_pairs, ctx) when is_list(state_pairs) do
    Enum.flat_map(state_pairs, fn {in_id, out_id, bytes_expr} ->
      nb = eval_dim(bytes_expr, ctx.dims)

      if nb <= 0 do
        []
      else
        [
          encode_copy_cmd(
            resolve_buf(in_id, arg_read(), ctx),
            resolve_buf(out_id, arg_write(), ctx),
            nb
          )
        ]
      end
    end)
  end

  def resolve_state_rw_arg(out_id, ctx) do
    resolve_buf(out_id, arg_rw(), ctx)
  end

  def encode_copy_cmd(src_arg, dst_arg, nbytes) do
    items =
      cond do
        rem(nbytes, 16) == 0 -> div(nbytes, 16)
        rem(nbytes, 4) == 0 -> div(nbytes, 4)
        true -> nbytes
      end

    gx = min(ceil_div(items, 256), 65_535)
    params = <<nbytes::unsigned-little-64>>

    pack_cmd(
      k_copy_bytes(),
      no_inplace(),
      0,
      1,
      flag_skip_if_same_buf(),
      {gx, 1, 1},
      {256, 1, 1},
      [src_arg, dst_arg],
      params
    )
  end
end
