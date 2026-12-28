defmodule DarkFlameMaster.Metal4Plan.Liveness do
  @moduledoc false

  import Bitwise
  import DarkFlameMaster.Metal4Plan.ABI

  alias DarkFlameMaster.Metal4Plan
  alias DarkFlameMaster.Metal4Plan.Encode.{Attention, Dispatch}
  alias DarkFlameMaster.Metal4Plan.Lower

  ## Liveness & Scratch Interval Analysis

  def op_defs({:rms_norm, s}), do: [s.out_id]
  def op_defs({:qmm, s}), do: [s.out_id]
  def op_defs({:qmm_mxfp4, s}), do: [s.out_id]
  def op_defs({:qmm_fused, s}), do: [s.out_id]
  def op_defs({:qmm_swiglu_aux, s}), do: [s.out_id, s.aux_out_id]
  def op_defs({:qmm_shortk8_gmix, s}), do: [s.out_id]
  def op_defs({:gated_group_mean, s}), do: [s.out_id]
  def op_defs({:bcast_gated_add, s}), do: [s.out_id]
  def op_defs({:bcast_gated_add_rms_norm, s}), do: [s.h_out_id, s.norm_out_id]
  def op_defs({:quant_dequant, s}), do: [s.out_id]
  def op_defs({:quant_dequant_mxfp4, s}), do: [s.out_id]
  def op_defs({:gemm, s}), do: [s.out_id]
  def op_defs({:gemm_mixed, s}), do: [s.out_id]
  def op_defs({:gemm_v2, s}), do: [s.out_id]
  def op_defs({:top_k_norm, s}), do: [s.val_id, s.idx_id]
  def op_defs({:weighted_combine, s}), do: [s.out_id]
  def op_defs({:gather_qmm, s}), do: [s.out_id]
  def op_defs({:gather_qmm_glu, s}), do: [s.out_id]
  def op_defs({:gather_qmm_combine, s}), do: [s.out_id]
  def op_defs({:gather_qmm_combine_shared, s}), do: [s.out_id]
  def op_defs({:moe_route_plan, _s}), do: []

  def op_defs({:qkv_post, s}) do
    [s.q_out, s.k_out, s.v_out, s.k_slice_out, s.v_slice_out] |> Enum.reject(&is_nil/1)
  end

  def op_defs({:qkv_post_ex, s}) do
    [s.q_out_id, s.gate_out_id, s.k_cache_out_id, s.v_cache_out_id] |> Enum.reject(&is_nil/1)
  end

  def op_defs({:flash_attention, s}), do: [s.out_id]
  def op_defs({:flash_gqa, s}), do: [s.out_id]
  def op_defs({:key_compress_append, s}), do: [s.raw_cache_out_id, s.block_cache_out_id]
  def op_defs({:block_sparse_select, s}), do: [s.out_id]

  def op_defs({:kv_compact_path, s}),
    do: Enum.reject([s.k_cache_out_id, s.v_cache_out_id], &is_nil/1)

  def op_defs({:split_swiglu, s}), do: [s.out_id]
  def op_defs({:gather_1d, s}), do: [s.out_id]
  def op_defs({:slice_nd, s}), do: [s.out_id]
  def op_defs({:put_slice_nd, s}), do: [s.out_id]
  def op_defs({:arg_reduce, s}), do: [s.out_id]
  def op_defs({:copy_node, _src, dst, _b}), do: [dst]
  def op_defs({:iota_s64, s}), do: [s.out_id]
  def op_defs({:iota_le_mask, s}), do: [s.out_id]
  def op_defs({:cast, s}), do: [s.out_id]
  def op_defs({:elem_binary, s}), do: [s.out_id]
  def op_defs({:elem_unary, s}), do: [s.out_id]
  def op_defs({:inplace_elem_binary_group, s}), do: Enum.map(s.entries, & &1.out_id)

  def op_defs({:causal_depthwise_conv1d, s}),
    do: Enum.reject([s.y_id, s.state_out_id], &is_nil/1)

  def op_defs({:rms_norm_ex, s}), do: [s.out_id]
  def op_defs({:gated_delta_step, s}), do: [s.y_id, s.state_out_id]
  def op_defs({:gated_delta_step_norm, s}), do: [s.out_id, s.state_out_id]

  def op_defs({:gated_delta_verify_tree, s}),
    do: [s.y_id, s.delta_tape_id, s.k_tape_id, s.g_tape_id]

  def op_defs({:gated_delta_commit_path, s}), do: [s.state_out_id]
  def op_defs({:quant_gather_w4, s}), do: [s.out_id]
  def op_defs({:jit, s}), do: s.out_ids
  def op_defs({:copy_to_out, _src, _slot, _b}), do: []
  def op_defs({:copy_out_to_out, _s1, _s2, _b}), do: []

  def op_uses({:rms_norm, s}), do: Enum.reject([s.in_id, s.gamma_id], &is_nil/1)
  def op_uses({:qmm, s}), do: Enum.reject([s.x_id, s.w_id, s.s_id, s.b_id, s.res_id], &is_nil/1)
  def op_uses({:qmm_mxfp4, s}), do: Enum.reject([s.x_id, s.w_id, s.s_id, s.res_id], &is_nil/1)

  def op_uses({:qmm_fused, s}),
    do: Enum.reject([s.x_id, s.gamma_id, s.w_id, s.s_id, s.b_id], &is_nil/1)

  def op_uses({:qmm_swiglu_aux, s}) do
    Enum.reject(
      [s.x_id, s.w_main_id, s.s_main_id, s.b_main_id, s.w_aux_id, s.s_aux_id, s.b_aux_id],
      &is_nil/1
    )
  end

  def op_uses({:qmm_shortk8_gmix, s}),
    do: Enum.reject([s.x_id, s.w_id, s.s_id, s.b_id, s.aux_id], &is_nil/1)

  def op_uses({:gated_group_mean, s}), do: [s.w_id, s.x_id]
  def op_uses({:bcast_gated_add, s}), do: [s.base_id, s.src_id, s.scale_id]

  def op_uses({:bcast_gated_add_rms_norm, s}),
    do: Enum.reject([s.base_id, s.src_id, s.scale_id, s.gamma_id], &is_nil/1)

  def op_uses({:quant_dequant, s}), do: Enum.reject([s.w_id, s.s_id, s.b_id], &is_nil/1)
  def op_uses({:quant_dequant_mxfp4, s}), do: [s.w_id, s.s_id]
  def op_uses({:gemm, s}), do: Enum.reject([s.a_id, s.b_id, s.res_id], &is_nil/1)
  def op_uses({:gemm_mixed, s}), do: Enum.reject([s.a_id, s.b_id, s.res_id], &is_nil/1)
  def op_uses({:gemm_v2, s}), do: Enum.reject([s.a_id, s.b_id, s.res_id], &is_nil/1)
  def op_uses({:top_k_norm, s}), do: [s.in_id]

  def op_uses({:weighted_combine, s}),
    do: Enum.reject([s.x_id, s.w_id, s.res_id, Map.get(s, :res_gate_id)], &is_nil/1)

  def op_uses({:gather_qmm, s}),
    do: Enum.reject([s.x_id, s.w_id, s.s_id, s.b_id, s.rhs_idx_id, s.lhs_idx_id], &is_nil/1)

  def op_uses({:gather_qmm_glu, s}) do
    Enum.reject(
      [
        s.x_id,
        s.gate_w_id,
        s.gate_s_id,
        s.gate_b_id,
        s.up_w_id,
        s.up_s_id,
        s.up_b_id,
        s.rhs_idx_id
      ],
      &is_nil/1
    )
  end

  def op_uses({:gather_qmm_combine, s}) do
    Enum.reject(
      [
        s.mid_id,
        s.w_id,
        s.s_id,
        s.b_id,
        s.rhs_idx_id,
        s.w_route_id,
        s.res_id,
        Map.get(s, :res_gate_id)
      ],
      &is_nil/1
    )
  end

  def op_uses({:gather_qmm_combine_shared, s}) do
    Enum.reject(
      [
        s.mid_id,
        s.w_id,
        s.s_id,
        s.b_id,
        s.rhs_idx_id,
        s.w_route_id,
        s.sh_x_id,
        s.sh_w_id,
        s.sh_s_id,
        s.sh_b_id,
        Map.get(s, :res_gate_id),
        Map.get(s, :hc_base_id),
        Map.get(s, :hc_scale_id)
      ],
      &is_nil/1
    )
  end

  def op_uses({:moe_route_plan, s}), do: [s.rhs_idx_id]

  def op_uses({:qkv_post, s}) do
    dyn_id = if s.scatter.dyn, do: s.scatter.dyn.id, else: nil

    [
      s.q_input,
      s.k_input,
      s.v_input,
      s.cos,
      s.sin,
      s.k_target,
      s.v_target,
      s.q_norm_gamma,
      s.k_norm_gamma,
      dyn_id
    ]
    |> Enum.reject(&is_nil/1)
  end

  def op_uses({:qkv_post_ex, s}) do
    [
      s.q_in_id,
      s.k_in_id,
      s.v_in_id,
      s.k_cache_in_id,
      s.v_cache_in_id,
      s.q_gam_id,
      s.k_gam_id,
      s.pos_id
    ]
    |> Enum.reject(&is_nil/1)
  end

  def op_uses({:flash_attention, s}),
    do: Enum.reject([s.q_id, s.k_id, s.v_id, s.mask_id], &is_nil/1)

  def op_uses({:flash_gqa, s}),
    do:
      Enum.reject(
        [s.q_id, s.k_id, s.v_id, s.pos_id, s.sel_id, s.mask_id, s.tree_mask_id, s.gate_id],
        &is_nil/1
      )

  def op_uses({:key_compress_append, s}) do
    [s.raw_k_id, s.k_gam_id, s.pos_id, s.raw_cache_in_id, s.block_cache_in_id]
    |> Enum.reject(&is_nil/1)
  end

  def op_uses({:block_sparse_select, s}) do
    [s.q_id, s.q_gam_id, s.block_cache_id, s.pos_id]
    |> Enum.reject(&is_nil/1)
  end

  def op_uses({:kv_compact_path, s}) do
    [s.k_cache_in_id, s.v_cache_in_id, s.path_id, s.pos_id, s.len_id]
    |> Enum.reject(&is_nil/1)
  end

  def op_uses({:split_swiglu, s}), do: [s.src_id]
  def op_uses({:gather_1d, s}), do: [s.table_id, s.indices_id]
  def op_uses({:slice_nd, s}), do: [s.src_id]

  def op_uses({:put_slice_nd, s}),
    do: Enum.reject([s.target_id, s.slice_id, s.dyn_id], &is_nil/1)

  def op_uses({:arg_reduce, s}), do: [s.in_id]
  def op_uses({:copy_node, src, _dst, _b}), do: [src]
  def op_uses({:iota_s64, _s}), do: []
  def op_uses({:iota_le_mask, s}), do: [s.pos_id]
  def op_uses({:cast, s}), do: [s.in_id]
  def op_uses({:elem_binary, s}), do: Enum.reject([s.a_id, s.b_id], &is_nil/1)
  def op_uses({:elem_unary, s}), do: [s.in_id]

  def op_uses({:inplace_elem_binary_group, s}),
    do: Enum.flat_map(s.entries, fn e -> [e.state_in_id, e.rhs_id] end)

  def op_uses({:causal_depthwise_conv1d, s}),
    do: Enum.reject([s.x_id, s.w_id, s.bias_id, s.mask_id, s.state_in_id], &is_nil/1)

  def op_uses({:rms_norm_ex, s}),
    do: Enum.reject([s.in_id, s.gamma_id, s.gate_id, s.res_id], &is_nil/1)

  def op_uses({:gated_delta_step, s}),
    do:
      Enum.reject(
        [
          s.q_id,
          s.k_id,
          s.v_id,
          s.g_or_a_id,
          s.beta_or_b_id,
          s.a_log_id,
          s.dt_bias_id,
          s.mask_id,
          s.state_in_id
        ],
        &is_nil/1
      )

  def op_uses({:gated_delta_step_norm, s}),
    do:
      Enum.reject(
        [
          s.q_id,
          s.k_id,
          s.v_id,
          s.g_or_a_id,
          s.beta_or_b_id,
          s.a_log_id,
          s.dt_bias_id,
          s.gamma_id,
          s.gate_id,
          s.state_in_id
        ],
        &is_nil/1
      )

  def op_uses({:gated_delta_verify_tree, s}),
    do:
      Enum.reject(
        [
          s.q_id,
          s.k_id,
          s.v_id,
          s.g_or_a_id,
          s.beta_or_b_id,
          s.a_log_id,
          s.dt_bias_id,
          s.parents_id,
          s.state_in_id
        ],
        &is_nil/1
      )

  def op_uses({:gated_delta_commit_path, s}),
    do: [s.k_tape_id, s.delta_tape_id, s.g_tape_id, s.path_id, s.state_in_id]

  def op_uses({:quant_gather_w4, s}), do: [s.ids_id | s.data_ids]

  def op_uses({:jit, s}), do: s.in_ids
  def op_uses({:copy_to_out, src, _slot, _b}), do: [src]
  def op_uses({:copy_out_to_out, _s1, _s2, _b}), do: []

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
          case op do
            {:flash_attention, s} -> Map.put(d_acc, {:fd_tmp, s.id}, idx)
            {:flash_gqa, s} -> Map.put(d_acc, {:fd_gqa_tmp, s.out_id}, idx)
            {:block_sparse_select, s} -> Map.put(d_acc, {:block_score_tmp, s.out_id}, idx)
            {:arg_reduce, s} -> Map.put(d_acc, {:arg_tmp, s.id}, idx)
            {:moe_route_plan, s} -> Map.put(d_acc, {:moe_route_tmp, s.id}, idx)
            {:qmm, s} -> Map.put(d_acc, {:qmm_splitk_tmp, s.out_id}, idx)
            {:top_k_norm, s} -> Map.put(d_acc, {:topk_radix_tmp, s.val_id}, idx)
            _ -> d_acc
          end

        u_acc =
          case op do
            {:gather_qmm, %{route_id: rid}} when rid != nil ->
              Map.update(u_acc, {:moe_route_tmp, rid}, idx, &max(&1, idx))

            {:gather_qmm_glu, %{route_id: rid}} when rid != nil ->
              Map.update(u_acc, {:moe_route_tmp, rid}, idx, &max(&1, idx))

            _ ->
              u_acc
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
          {:topk_radix_tmp, _} -> def_idx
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
    {fa_splits, fd_gqa_splits, arg_splits, moe_routes, block_scores, qmm_splitk, topk_radix} =
      Enum.reduce(plan.ops, {%{}, %{}, %{}, %{}, %{}, %{}, %{}}, fn
        {:qmm, s}, {fa_acc, gqa_acc, arg_acc, moe_acc, bs_acc, sk_acc, tk_acc} ->
          m = eval_dim(s.m, dims_tuple)
          n = eval_dim(s.n, dims_tuple)
          k = eval_dim(s.k, dims_tuple)
          {_xr, x_off_expr} = Lower.resolve_alias_chain(s.x_id, plan.aliases)
          {_wr, w_off_expr} = Lower.resolve_alias_chain(s.w_id, plan.aliases)
          x_off = eval_dim(x_off_expr, dims_tuple)
          w_off = eval_dim(w_off_expr, dims_tuple)

          sk_entry =
            if staged_w4_ok? and s.bits == 4 and s.type in [{:bf, 16}, {:f, 16}] and
                 s.group_size == 64 and s.has_bias? and m > 8 and n >= 1 and k >= 2048 and
                 rem(k, 64) == 0 and rem(x_off, 8) == 0 and rem(w_off, 16) == 0 and
                 m <= max_i32() and n <= max_i32() and k <= max_i32() and m * n <= 262_144 do
              base_tgs = ceil_div(n, 64) * ceil_div(m, 64)

              if base_tgs < 32 do
                k_tiles = div(k, 64)
                target_sk = ceil_div(40, max(base_tgs, 1))
                max_sk_k = div(k_tiles, 8)
                max_sk_mem = div(8_388_608, max(m * n * 4, 1))
                sk = min(min(target_sk, 16), min(max_sk_k, max_sk_mem))
                if sk >= 2, do: {sk, sk * m * n * 4}, else: {1, 0}
              else
                {1, 0}
              end
            else
              {1, 0}
            end

          {fa_acc, gqa_acc, arg_acc, moe_acc, bs_acc, Map.put(sk_acc, s.out_id, sk_entry), tk_acc}

        {:flash_attention, s}, {fa_acc, gqa_acc, arg_acc, moe_acc, bs_acc, sk_acc, tk_acc} ->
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

          {Map.put(fa_acc, s.id, {use_decode?, splits, tmp_bytes}), gqa_acc, arg_acc, moe_acc,
           bs_acc, sk_acc, tk_acc}

        {:flash_gqa, s}, {fa_acc, gqa_acc, arg_acc, moe_acc, bs_acc, sk_acc, tk_acc} ->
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
           moe_acc, bs_acc, sk_acc, tk_acc}

        {:block_sparse_select, s}, {fa_acc, gqa_acc, arg_acc, moe_acc, bs_acc, sk_acc, tk_acc} ->
          b = eval_dim(s.b, dims_tuple)
          t = eval_dim(s.t, dims_tuple)
          cap = eval_dim(s.capacity, dims_tuple)
          max_blocks = if cap >= s.compress_ratio, do: div(cap, s.compress_ratio), else: 0
          sc_len = if b > 0 and t > 0 and max_blocks > 0, do: b * t * max_blocks * 4, else: 0

          {fa_acc, gqa_acc, arg_acc, moe_acc, Map.put(bs_acc, s.out_id, {max_blocks, sc_len}),
           sk_acc, tk_acc}

        {:arg_reduce, s}, {fa_acc, gqa_acc, arg_acc, moe_acc, bs_acc, sk_acc, tk_acc} ->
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

          {fa_acc, gqa_acc, Map.put(arg_acc, s.id, entry), moe_acc, bs_acc, sk_acc, tk_acc}

        {:moe_route_plan, s}, {fa_acc, gqa_acc, arg_acc, moe_acc, bs_acc, sk_acc, tk_acc} ->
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
              tot = sp_stride + td_stride + 256
              {true, bm, max_tiles, sp_len, sp_stride, td_len, td_stride, tot}
            else
              {false, 0, 0, 0, 0, 0, 0, 0}
            end

          {fa_acc, gqa_acc, arg_acc, Map.put(moe_acc, s.id, entry), bs_acc, sk_acc, tk_acc}

        {:top_k_norm, s}, {fa_acc, gqa_acc, arg_acc, moe_acc, bs_acc, sk_acc, tk_acc} ->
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
              tot = hist_stride + cnt_stride + cand_stride * 2

              {true, splits, cand_cap, hist_len, hist_stride, cnt_len, cnt_stride, cand_len,
               cand_stride, tot}
            else
              {false, 0, 0, 0, 0, 0, 0, 0, 0, 0}
            end

          {fa_acc, gqa_acc, arg_acc, moe_acc, bs_acc, sk_acc, Map.put(tk_acc, s.val_id, entry)}

        _, acc ->
          acc
      end)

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
              {_, _, _, _, _, _, _, tot} = Map.fetch!(moe_routes, rid)
              tot

            {:qmm_splitk_tmp, oid} ->
              {_sk, tot} = Map.fetch!(qmm_splitk, oid)
              tot

            {:topk_radix_tmp, oid} ->
              {_, _, _, _, _, _, _, _, _, tot} = Map.fetch!(topk_radix, oid)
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
      topk_radix: topk_radix,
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
      if(Enum.any?(plan.ops, &match?({:arg_reduce, _}, &1)), do: plan_flag_flush(), else: 0) |||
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
