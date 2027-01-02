defmodule DarkFlameMaster.Metal4Plan.MoePeephole do
  @moduledoc false

  import DarkFlameMaster.Metal4Plan.ABI, only: [cast_type_code: 1]

  alias DarkFlameMaster.Metal4Plan.{Liveness, Lower, Peephole}
  alias DarkFlameMaster.Metal4Plan
  alias DarkFlameMaster.SymDim

  ## General MoE Decode Peephole Fusion (2-Dispatch Zero-SMEM Gate/Up GLU + Down/Combine)

  def fuse_moe_decode_ops(ops, input_slots, output_primary, aliases, donated_by_out) do
    ops
    |> fuse_moe_glu_ops(input_slots, output_primary, aliases, donated_by_out)
    |> fuse_moe_combine_ops(input_slots, output_primary, aliases, donated_by_out)
    |> fuse_moe_combine_shared_ops(input_slots, output_primary, aliases, donated_by_out)
  end

  defp fuse_moe_glu_ops(ops, input_slots, output_primary, aliases, donated_by_out) do
    fctx = Peephole.build_fuse_ctx(ops, input_slots, output_primary, aliases, donated_by_out)

    # Index eligible decode broadcast_t gather_qmm producers by out_id -> {idx, spec}
    gqmms =
      ops
      |> Enum.with_index()
      |> Enum.reduce(%{}, fn
        {{:gather_qmm, q}, idx}, acc ->
          if eligible_moe_glu_gather?(q, fctx) do
            Map.put(acc, q.out_id, {idx, q})
          else
            acc
          end

        _, acc ->
          acc
      end)

    if map_size(gqmms) == 0 do
      ops
    else
      # Also index single-use SiLU unary ops for separated silu(g) * u graphs
      silus =
        ops
        |> Enum.with_index()
        |> Enum.reduce(%{}, fn
          {{:elem_unary, %{op: 2} = u}, idx}, acc ->
            if Peephole.scratch_single_use?(u.out_id, fctx) do
              Map.put(acc, u.out_id, {idx, u})
            else
              acc
            end

          _, acc ->
            acc
        end)

      {rewritten_rev, dropped} =
        ops
        |> Enum.with_index()
        |> Enum.reduce({[], MapSet.new()}, fn {op, c_idx}, {acc, drop} ->
          case match_moe_glu_consumer(op, c_idx, ops, gqmms, silus, drop, fctx) do
            {:ok, fused, drop_indices} ->
              new_drop = Enum.reduce(drop_indices, drop, &MapSet.put(&2, &1))
              {[fused | acc], new_drop}

            :nomatch ->
              {[op | acc], drop}
          end
        end)

      if MapSet.size(dropped) == 0 do
        ops
      else
        rewritten_rev
        |> Enum.reverse()
        |> Enum.with_index()
        |> Enum.reject(fn {_op, idx} -> MapSet.member?(dropped, idx) end)
        |> Enum.map(&elem(&1, 0))
      end
    end
  end

  @doc false
  def moe_expert_glu_enabled? do
    case System.get_env("DFM_M4_MOE_EXPERT_GLU") do
      v when v in ["0", "false", "FALSE", "no", "off"] -> false
      _ -> true
    end
  end

  @doc false
  def moe_expert_glu_forced? do
    System.get_env("DFM_M4_MOE_EXPERT_GLU") in ["1", "true", "TRUE", "yes", "on"]
  end

  @doc false
  def wide_gpu_die?(gpu_core_count) when is_integer(gpu_core_count) and gpu_core_count > 0 do
    gpu_core_count >= 24
  end

  def wide_gpu_die?(_gpu_core_count) do
    info = Metal4Plan.bridge_info()
    cores = Map.get(info, :gpu_core_count, 0) || 0

    if cores > 0 do
      cores >= 24
    else
      dev_name = info |> Map.get(:device_name, "") |> to_string()
      gpu_arch = info |> Map.get(:gpu_arch, "") |> to_string()

      String.ends_with?(gpu_arch, "s") or String.ends_with?(gpu_arch, "d") or
        String.contains?(dev_name, "Max") or String.contains?(dev_name, "Ultra")
    end
  end

  defp eligible_moe_glu_gather?(q, fctx) do
    bits = Map.get(q, :bits, 4)
    gs = Map.get(q, :group_size, 64)
    allow_mid_batch_glu? = moe_expert_glu_enabled?()

    {bits_ok?, m_ok?, k_ok?} =
      case bits do
        4 ->
          m_ok =
            if SymDim.static_int?(q.m_lhs) do
              q.m_lhs >= 1 and
                (q.m_lhs <= 8 or
                   (allow_mid_batch_glu? and SymDim.static_int?(q.e) and q.e <= 1024))
            else
              allow_mid_batch_glu? and SymDim.static_int?(q.e) and q.e <= 1024
            end

          {gs == 64, m_ok, SymDim.static_int?(q.k) and q.k > 0 and rem(q.k, 64) == 0}

        3 ->
          m_ok =
            SymDim.static_int?(q.m_lhs) and q.m_lhs >= 1 and q.m_lhs <= 8 and
              SymDim.static_int?(q.t_dim) and q.m_lhs * q.t_dim <= 256

          k_ok =
            SymDim.static_int?(q.k) and q.k > 0 and rem(q.k, 32) == 0 and rem(q.k, gs) == 0

          {gs in [32, 64, 128], m_ok, k_ok}

        _ ->
          {false, false, false}
      end

    bits_ok? and
      q.x_mode == :broadcast_t and
      q.type in [{:bf, 16}, {:f, 16}] and
      m_ok? and
      SymDim.static_int?(q.t_dim) and q.t_dim >= 1 and
      q.pairs == SymDim.mul(q.m_lhs, q.t_dim) and
      SymDim.static_int?(q.e) and q.e > 0 and
      SymDim.static_int?(q.n) and q.n > 0 and
      k_ok? and
      Peephole.scratch_single_use?(q.out_id, fctx)
  end

  defp match_moe_glu_consumer({:split_swiglu, sw}, c_idx, ops, gqmms, _silus, drop, fctx) do
    {src_root, src_off} = Lower.resolve_alias_chain(sw.src_id, fctx.aliases)

    with true <- SymDim.static_eq?(src_off, 0),
         {p_idx, q} <- Map.get(gqmms, src_root),
         true <- p_idx < c_idx and not MapSet.member?(drop, p_idx),
         true <- sw.type == q.type,
         true <- sw.rows == q.pairs,
         true <- SymDim.static_int?(sw.src_last) and sw.src_last == q.n,
         true <- SymDim.static_int?(sw.dst_last) and sw.dst_last > 0,
         true <-
           SymDim.static_int?(sw.gate_off) and sw.gate_off >= 0 and
             sw.gate_off + sw.dst_last <= q.n,
         true <-
           SymDim.static_int?(sw.up_off) and sw.up_off >= 0 and sw.up_off + sw.dst_last <= q.n,
         read_ids <- [q.x_id, q.w_id, q.s_id, q.b_id, q.rhs_idx_id],
         true <- not Peephole.donation_conflicts?(sw.out_id, read_ids, fctx),
         true <- Peephole.no_intervening_writes?(ops, p_idx, c_idx, read_ids, fctx) do
      fused =
        {:gather_qmm_glu,
         %{
           id: q.id,
           type: q.type,
           bits: Map.get(q, :bits, 4),
           group_size: Map.get(q, :group_size, 64),
           x_id: q.x_id,
           gate_w_id: q.w_id,
           gate_s_id: q.s_id,
           gate_b_id: q.b_id,
           up_w_id: nil,
           up_s_id: nil,
           up_b_id: nil,
           rhs_idx_id: q.rhs_idx_id,
           out_id: sw.out_id,
           m: q.m_lhs,
           k_top: q.t_dim,
           pairs: q.pairs,
           e: q.e,
           n: sw.dst_last,
           k: q.k,
           w_rows: q.n,
           gate_off: sw.gate_off,
           up_off: sw.up_off,
           has_bias?: q.has_bias?,
           paired?: false,
           idx_is_s32?: q.rhs_idx_is_s32?,
           silu_on_up?: sw.silu_on_up?,
           round_step?: true
         }}

      {:ok, fused, [p_idx]}
    else
      _ -> :nomatch
    end
  end

  defp match_moe_glu_consumer(
         {:elem_binary,
          %{op: 6, a_is_scalar?: false, b_is_scalar?: false, const_b_bits: nil} = eb},
         c_idx,
         ops,
         gqmms,
         _silus,
         drop,
         fctx
       ) do
    match_paired_glu_operands(
      eb.a_id,
      eb.b_id,
      eb.out_id,
      eb.type,
      eb.total_elems,
      false,
      true,
      [],
      c_idx,
      ops,
      gqmms,
      drop,
      fctx
    )
  end

  defp match_moe_glu_consumer(
         {:elem_binary,
          %{op: 2, a_is_scalar?: false, b_is_scalar?: false, const_b_bits: nil} = eb},
         c_idx,
         ops,
         gqmms,
         silus,
         drop,
         fctx
       ) do
    {a_root, a_off} = Lower.resolve_alias_chain(eb.a_id, fctx.aliases)
    {b_root, b_off} = Lower.resolve_alias_chain(eb.b_id, fctx.aliases)

    cond do
      SymDim.static_eq?(a_off, 0) and Map.has_key?(silus, a_root) ->
        {s_idx, su} = Map.fetch!(silus, a_root)

        if s_idx < c_idx and not MapSet.member?(drop, s_idx) and su.type == eb.type do
          match_paired_glu_operands(
            su.in_id,
            eb.b_id,
            eb.out_id,
            eb.type,
            eb.total_elems,
            false,
            true,
            [s_idx],
            c_idx,
            ops,
            gqmms,
            drop,
            fctx
          )
        else
          :nomatch
        end

      SymDim.static_eq?(b_off, 0) and Map.has_key?(silus, b_root) ->
        {s_idx, su} = Map.fetch!(silus, b_root)

        if s_idx < c_idx and not MapSet.member?(drop, s_idx) and su.type == eb.type do
          match_paired_glu_operands(
            eb.a_id,
            su.in_id,
            eb.out_id,
            eb.type,
            eb.total_elems,
            true,
            true,
            [s_idx],
            c_idx,
            ops,
            gqmms,
            drop,
            fctx
          )
        else
          :nomatch
        end

      true ->
        :nomatch
    end
  end

  defp match_moe_glu_consumer(_op, _c_idx, _ops, _gqmms, _silus, _drop, _fctx), do: :nomatch

  defp match_paired_glu_operands(
         gate_src,
         up_src,
         out_id,
         dtype,
         total_elems,
         silu_on_up?,
         round_step?,
         extra_drops,
         c_idx,
         ops,
         gqmms,
         drop,
         fctx
       ) do
    {g_root, g_off} = Lower.resolve_alias_chain(gate_src, fctx.aliases)
    {u_root, u_off} = Lower.resolve_alias_chain(up_src, fctx.aliases)

    with true <- SymDim.static_eq?(g_off, 0) and SymDim.static_eq?(u_off, 0) and g_root != u_root,
         {g_idx, gq} <- Map.get(gqmms, g_root),
         {u_idx, uq} <- Map.get(gqmms, u_root),
         true <- g_idx < c_idx and u_idx < c_idx,
         true <- not MapSet.member?(drop, g_idx) and not MapSet.member?(drop, u_idx),
         true <- gq.type == dtype and uq.type == dtype,
         true <-
           Map.get(gq, :bits, 4) == Map.get(uq, :bits, 4) and
             Map.get(gq, :group_size, 64) == Map.get(uq, :group_size, 64),
         true <- gq.has_bias? == uq.has_bias? and gq.rhs_idx_is_s32? == uq.rhs_idx_is_s32?,
         true <- gq.e == uq.e and gq.n == uq.n and gq.k == uq.k,
         true <- gq.m_lhs == uq.m_lhs and gq.t_dim == uq.t_dim and gq.pairs == uq.pairs,
         true <-
           Lower.resolve_alias_chain(gq.x_id, fctx.aliases) ==
             Lower.resolve_alias_chain(uq.x_id, fctx.aliases),
         true <-
           Lower.resolve_alias_chain(gq.rhs_idx_id, fctx.aliases) ==
             Lower.resolve_alias_chain(uq.rhs_idx_id, fctx.aliases),
         true <- total_elems == SymDim.mul(gq.pairs, gq.n),
         read_ids <- [
           gq.x_id,
           gq.w_id,
           gq.s_id,
           gq.b_id,
           uq.w_id,
           uq.s_id,
           uq.b_id,
           gq.rhs_idx_id
         ],
         true <- not Peephole.donation_conflicts?(out_id, read_ids, fctx),
         true <- Peephole.no_intervening_writes?(ops, min(g_idx, u_idx), c_idx, read_ids, fctx) do
      fused =
        {:gather_qmm_glu,
         %{
           id: gq.id,
           type: gq.type,
           bits: Map.get(gq, :bits, 4),
           group_size: Map.get(gq, :group_size, 64),
           x_id: gq.x_id,
           gate_w_id: gq.w_id,
           gate_s_id: gq.s_id,
           gate_b_id: gq.b_id,
           up_w_id: uq.w_id,
           up_s_id: uq.s_id,
           up_b_id: uq.b_id,
           rhs_idx_id: gq.rhs_idx_id,
           out_id: out_id,
           m: gq.m_lhs,
           k_top: gq.t_dim,
           pairs: gq.pairs,
           e: gq.e,
           n: gq.n,
           k: gq.k,
           w_rows: gq.n,
           gate_off: 0,
           up_off: 0,
           has_bias?: gq.has_bias?,
           paired?: true,
           idx_is_s32?: gq.rhs_idx_is_s32?,
           silu_on_up?: silu_on_up?,
           round_step?: round_step?
         }}

      {:ok, fused, [g_idx, u_idx | extra_drops]}
    else
      _ -> :nomatch
    end
  end

  defp fuse_moe_combine_ops(ops, input_slots, output_primary, aliases, donated_by_out) do
    fctx = Peephole.build_fuse_ctx(ops, input_slots, output_primary, aliases, donated_by_out)

    downs =
      ops
      |> Enum.with_index()
      |> Enum.reduce(%{}, fn
        {{:gather_qmm, q}, idx}, acc ->
          bits = Map.get(q, :bits, 4)
          gs = Map.get(q, :group_size, 64)

          bits_k_ok? =
            (bits == 4 and gs == 64 and SymDim.static_int?(q.k) and q.k > 0 and rem(q.k, 64) == 0) or
              (bits == 3 and gs in [32, 64, 128] and SymDim.static_int?(q.k) and q.k > 0 and
                 rem(q.k, 32) == 0 and rem(q.k, gs) == 0)

          if bits_k_ok? and q.x_mode == :per_pair and q.type in [{:bf, 16}, {:f, 16}] and
               SymDim.static_int?(q.e) and q.e > 0 and
               SymDim.static_int?(q.n) and q.n > 0 and
               SymDim.static_int?(q.pairs) and q.pairs > 0 and
               SymDim.static_eq?(q.m_lhs, q.pairs) and
               Peephole.scratch_single_use?(q.out_id, fctx) do
            Map.put(acc, q.out_id, {idx, q})
          else
            acc
          end

        _, acc ->
          acc
      end)

    if map_size(downs) == 0 do
      ops
    else
      {rewritten_rev, dropped} =
        ops
        |> Enum.with_index()
        |> Enum.reduce({[], MapSet.new()}, fn
          {{:weighted_combine, wc} = op, c_idx}, {acc, drop} ->
            {x_root, x_off} = Lower.resolve_alias_chain(wc.x_id, fctx.aliases)

            with true <- SymDim.static_eq?(x_off, 0),
                 {p_idx, dq} <- Map.get(downs, x_root),
                 true <- p_idx < c_idx and not MapSet.member?(drop, p_idx),
                 true <- wc.type == dq.type and wc.x_dtype == cast_type_code(dq.type),
                 true <- SymDim.static_int?(wc.m_outer) and wc.m_outer >= 1 and wc.m_outer <= 8,
                 true <- SymDim.static_int?(wc.k) and wc.k >= 1,
                 true <- SymDim.static_eq?(dq.pairs, wc.m_outer * wc.k),
                 true <- SymDim.static_eq?(wc.d, dq.n),
                 dq_read_ids <-
                   Enum.reject(
                     [dq.x_id, dq.w_id, dq.s_id, dq.b_id, dq.rhs_idx_id],
                     &is_nil/1
                   ),
                 read_ids <-
                   Enum.reject(
                     dq_read_ids ++ [wc.w_id, Map.get(wc, :res_gate_id)],
                     &is_nil/1
                   ),
                 conflict_ids <-
                   if(wc.res_id != nil and wc.res_type != wc.type,
                     do: [wc.res_id | read_ids],
                     else: read_ids
                   ),
                 true <- not Peephole.donation_conflicts?(wc.out_id, conflict_ids, fctx),
                 true <- Peephole.no_intervening_writes?(ops, p_idx, c_idx, dq_read_ids, fctx) do
              fused =
                {:gather_qmm_combine,
                 %{
                   type: dq.type,
                   bits: Map.get(dq, :bits, 4),
                   group_size: Map.get(dq, :group_size, 64),
                   mid_id: dq.x_id,
                   w_id: dq.w_id,
                   s_id: dq.s_id,
                   b_id: dq.b_id,
                   rhs_idx_id: dq.rhs_idx_id,
                   w_route_id: wc.w_id,
                   w_dtype: wc.w_dtype,
                   res_id: wc.res_id,
                   res_type: wc.res_type,
                   res_gate_id: Map.get(wc, :res_gate_id),
                   res_gate_type: Map.get(wc, :res_gate_type),
                   res_gate_mode: Map.get(wc, :res_gate_mode, :none),
                   res_gate_bcast?: Map.get(wc, :res_gate_bcast?, false),
                   res_gate_round?: Map.get(wc, :res_gate_round?, false),
                   res_round_acc?: Map.get(wc, :res_round_acc?, false),
                   out_id: wc.out_id,
                   m: wc.m_outer,
                   k_top: wc.k,
                   e: dq.e,
                   n: dq.n,
                   k: dq.k,
                   has_bias?: dq.has_bias?,
                   idx_is_s32?: dq.rhs_idx_is_s32?
                 }}

              {[fused | acc], MapSet.put(drop, p_idx)}
            else
              _ -> {[op | acc], drop}
            end

          {op, _c_idx}, {acc, drop} ->
            {[op | acc], drop}
        end)

      if MapSet.size(dropped) == 0 do
        ops
      else
        rewritten_rev
        |> Enum.reverse()
        |> Enum.with_index()
        |> Enum.reject(fn {_op, idx} -> MapSet.member?(dropped, idx) end)
        |> Enum.map(&elem(&1, 0))
      end
    end
  end

  defp fuse_moe_combine_shared_ops(ops, input_slots, output_primary, aliases, donated_by_out) do
    has_comb? = Enum.any?(ops, &match?({:gather_qmm_combine, _}, &1))
    has_qmm? = Enum.any?(ops, &match?({:qmm, _}, &1))

    if not (has_comb? and has_qmm?) do
      ops
    else
      fctx = Peephole.build_fuse_ctx(ops, input_slots, output_primary, aliases, donated_by_out)

      sh_qmms =
        ops
        |> Enum.with_index()
        |> Enum.reduce(%{}, fn
          {{:qmm, q}, idx}, acc ->
            if q.type in [{:bf, 16}, {:f, 16}] and q.bits in [3, 4, 6, 8] and
                 q.group_size in [32, 64, 128] and
                 is_nil(q.res_id) and
                 SymDim.static_int?(q.m) and q.m >= 1 and q.m <= 8 and
                 SymDim.static_int?(q.n) and q.n > 0 and
                 SymDim.static_int?(q.k) and q.k >= 32 and
                 rem(q.k, 32) == 0 and rem(q.k, q.group_size) == 0 and
                 Peephole.scratch_single_use?(q.out_id, fctx) do
              Map.put(acc, q.out_id, {idx, q})
            else
              acc
            end

          _, acc ->
            acc
        end)

      if map_size(sh_qmms) == 0 do
        ops
      else
        {rewritten_rev, dropped} =
          ops
          |> Enum.with_index()
          |> Enum.reduce({[], MapSet.new()}, fn
            {{:gather_qmm_combine, c} = op, c_idx}, {acc, drop} when c.res_id != nil ->
              {res_root, res_off} = Lower.resolve_alias_chain(c.res_id, fctx.aliases)
              c_bits = Map.get(c, :bits, 4)

              with true <- SymDim.static_eq?(res_off, 0),
                   {p_idx, q} <- Map.get(sh_qmms, res_root),
                   true <- p_idx < c_idx and not MapSet.member?(drop, p_idx),
                   true <-
                     (c_bits == 4 and q.bits == 4 and q.group_size == 64 and
                        rem(q.k, 64) == 0 and Peephole.aligned16_static?(q.w_id, fctx.aliases)) or
                       c_bits == 3,
                   true <- q.type == c.type and c.res_type == c.type,
                   true <- SymDim.static_eq?(q.m, c.m) and SymDim.static_eq?(q.n, c.n),
                   sh_reads <- Enum.reject([q.x_id, q.w_id, q.s_id, q.b_id], &is_nil/1),
                   all_reads <-
                     Enum.reject(
                       [
                         c.mid_id,
                         c.w_id,
                         c.s_id,
                         c.b_id,
                         c.rhs_idx_id,
                         c.w_route_id,
                         Map.get(c, :res_gate_id)
                       ] ++ sh_reads,
                       &is_nil/1
                     ),
                   true <- not Peephole.donation_conflicts?(c.out_id, all_reads, fctx),
                   true <- Peephole.no_intervening_writes?(ops, p_idx, c_idx, sh_reads, fctx) do
                fused =
                  {:gather_qmm_combine_shared,
                   %{
                     type: c.type,
                     bits: c_bits,
                     group_size: Map.get(c, :group_size, 64),
                     sh_bits: q.bits,
                     sh_group_size: q.group_size,
                     mid_id: c.mid_id,
                     w_id: c.w_id,
                     s_id: c.s_id,
                     b_id: c.b_id,
                     rhs_idx_id: c.rhs_idx_id,
                     w_route_id: c.w_route_id,
                     w_dtype: c.w_dtype,
                     sh_x_id: q.x_id,
                     sh_w_id: q.w_id,
                     sh_s_id: q.s_id,
                     sh_b_id: q.b_id,
                     sh_has_bias?: q.has_bias?,
                     res_gate_id: Map.get(c, :res_gate_id),
                     res_gate_type: Map.get(c, :res_gate_type),
                     res_gate_mode: Map.get(c, :res_gate_mode, :none),
                     res_gate_bcast?: Map.get(c, :res_gate_bcast?, false),
                     res_gate_round?: Map.get(c, :res_gate_round?, false),
                     res_round_acc?: Map.get(c, :res_round_acc?, false),
                     has_hc?: false,
                     hc_base_id: nil,
                     hc_scale_id: nil,
                     hc_g: 0,
                     hc_s_stride: 0,
                     hc_s_off: 0,
                     hc_act_mode: 0,
                     hc_scale_div: 1.0,
                     hc_scale_mul: 1.0,
                     hc_round_act?: false,
                     out_id: c.out_id,
                     m: c.m,
                     k_top: c.k_top,
                     e: c.e,
                     n: c.n,
                     k: c.k,
                     k_sh: q.k,
                     has_bias?: c.has_bias?,
                     idx_is_s32?: c.idx_is_s32?
                   }}

                {[fused | acc], MapSet.put(drop, p_idx)}
              else
                _ -> {[op | acc], drop}
              end

            {op, _c_idx}, {acc, drop} ->
              {[op | acc], drop}
          end)

        if MapSet.size(dropped) == 0 do
          ops
        else
          rewritten_rev
          |> Enum.reverse()
          |> Enum.with_index()
          |> Enum.reject(fn {_op, idx} -> MapSet.member?(dropped, idx) end)
          |> Enum.map(&elem(&1, 0))
        end
      end
    end
  end

  def fuse_moe_combine_shared_hc_ops(ops, input_slots, output_primary, aliases, donated_by_out) do
    has_cs? = Enum.any?(ops, &match?({:gather_qmm_combine_shared, %{has_hc?: false}}, &1))
    has_bga? = Enum.any?(ops, &match?({:bcast_gated_add, _}, &1))

    if not (has_cs? and has_bga?) do
      ops
    else
      fctx = Peephole.build_fuse_ctx(ops, input_slots, output_primary, aliases, donated_by_out)

      producers =
        ops
        |> Enum.with_index()
        |> Enum.reduce(%{}, fn
          {{:gather_qmm_combine_shared, %{has_hc?: false} = cs}, idx}, acc ->
            if Peephole.scratch_single_use?(cs.out_id, fctx) do
              Map.put(acc, cs.out_id, {idx, cs})
            else
              acc
            end

          _, acc ->
            acc
        end)

      if map_size(producers) == 0 do
        ops
      else
        {rewritten_rev, dropped} =
          ops
          |> Enum.with_index()
          |> Enum.reduce({[], MapSet.new()}, fn
            {{:bcast_gated_add, b} = op, c_idx}, {acc, drop} ->
              {src_root, src_off} = Lower.resolve_alias_chain(b.src_id, fctx.aliases)

              with true <- SymDim.static_eq?(src_off, 0),
                   {p_idx, cs} <- Map.get(producers, src_root),
                   true <- p_idx < c_idx and not MapSet.member?(drop, p_idx),
                   true <- b.type == cs.type,
                   true <- SymDim.static_eq?(b.m, cs.m) and SymDim.static_eq?(b.d, cs.n),
                   true <- SymDim.static_int?(b.g) and b.g >= 1 and b.g <= 64,
                   true <- b.act_mode in [0, 1],
                   true <- not Map.has_key?(fctx.aliases, b.out_id),
                   cs_reads <-
                     Enum.reject(
                       [
                         cs.mid_id,
                         cs.w_id,
                         cs.s_id,
                         cs.b_id,
                         cs.rhs_idx_id,
                         cs.w_route_id,
                         cs.sh_x_id,
                         cs.sh_w_id,
                         cs.sh_s_id,
                         cs.sh_b_id,
                         Map.get(cs, :res_gate_id)
                       ],
                       &is_nil/1
                     ),
                   conflict_reads <- [b.scale_id | cs_reads],
                   true <- not Peephole.donation_conflicts?(b.out_id, conflict_reads, fctx),
                   true <- Peephole.no_intervening_writes?(ops, p_idx, c_idx, cs_reads, fctx) do
                fused =
                  {:gather_qmm_combine_shared,
                   %{
                     cs
                     | has_hc?: true,
                       hc_base_id: b.base_id,
                       hc_scale_id: b.scale_id,
                       hc_g: b.g,
                       hc_s_stride: b.s_stride,
                       hc_s_off: b.s_off,
                       hc_act_mode: b.act_mode,
                       hc_scale_div: b.scale_div,
                       hc_scale_mul: b.scale_mul,
                       hc_round_act?: b.round_act?,
                       out_id: b.out_id
                   }}

                {[fused | acc], MapSet.put(drop, p_idx)}
              else
                _ -> {[op | acc], drop}
              end

            {op, _c_idx}, {acc, drop} ->
              {[op | acc], drop}
          end)

        if MapSet.size(dropped) == 0 do
          ops
        else
          rewritten_rev
          |> Enum.reverse()
          |> Enum.with_index()
          |> Enum.reject(fn {_op, idx} -> MapSet.member?(dropped, idx) end)
          |> Enum.map(&elem(&1, 0))
        end
      end
    end
  end

  ## Dependency-Safe Decode top_k_norm Sibling Co-Scheduling (Hides 1-Warp top_k Behind Shared GLU)

  def co_schedule_topk_siblings(ops, aliases, donated_by_out) do
    has_tk? = Enum.any?(ops, &match?({:top_k_norm, _}, &1))

    has_sib? =
      Enum.any?(ops, fn op ->
        match?({:qmm_swiglu_aux, _}, op) or match?({:qmm_fused, _}, op)
      end)

    if not (has_tk? and has_sib?) do
      ops
    else
      do_co_schedule_topk(ops, 0, aliases, donated_by_out)
    end
  end

  defp do_co_schedule_topk(ops, idx, aliases, donated_by_out) do
    n = length(ops)

    if idx >= n - 2 do
      ops
    else
      case Enum.at(ops, idx) do
        {:top_k_norm, _} ->
          max_look = min(n - 1, idx + 6)

          case find_hoistable_sibling(ops, idx, max_look, aliases, donated_by_out) do
            nil ->
              do_co_schedule_topk(ops, idx + 1, aliases, donated_by_out)

            s_idx ->
              {sib, without_sib} = List.pop_at(ops, s_idx)
              reordered = List.insert_at(without_sib, idx + 1, sib)
              do_co_schedule_topk(reordered, idx + 2, aliases, donated_by_out)
          end

        _ ->
          do_co_schedule_topk(ops, idx + 1, aliases, donated_by_out)
      end
    end
  end

  defp find_hoistable_sibling(ops, t_idx, max_look, aliases, donated_by_out) do
    Enum.find((t_idx + 2)..max_look//1, fn s_idx ->
      s_op = Enum.at(ops, s_idx)

      if match?({:qmm_swiglu_aux, _}, s_op) or match?({:qmm_fused, _}, s_op) do
        {s_r, s_w} = op_rw_roots(s_op, aliases, donated_by_out)

        Enum.all?(t_idx..(s_idx - 1), fn m_idx ->
          {m_r, m_w} = op_rw_roots(Enum.at(ops, m_idx), aliases, donated_by_out)

          MapSet.disjoint?(s_r, m_w) and MapSet.disjoint?(s_w, m_r) and
            MapSet.disjoint?(s_w, m_w)
        end)
      else
        false
      end
    end)
  end

  defp op_rw_roots(op, aliases, donated_by_out) do
    reads =
      op
      |> Liveness.op_uses()
      |> Enum.flat_map(&expand_root_and_donation(&1, aliases, donated_by_out))
      |> MapSet.new()

    writes =
      op
      |> Liveness.op_defs()
      |> Enum.flat_map(&expand_root_and_donation(&1, aliases, donated_by_out))
      |> MapSet.new()

    {reads, writes}
  end

  defp expand_root_and_donation(nid, aliases, donated_by_out) do
    {root, _} = Lower.resolve_alias_chain(nid, aliases)

    case Map.get(donated_by_out, root) do
      nil -> [root]
      don_in -> [root, don_in]
    end
  end

  ## Shared GPU Routing Plan Attachment for MoE Prefill (1 Sort Reused Across Gate/Up/Down)

  def attach_moe_route_plans(ops, input_slots, output_primary, aliases, donated_by_out) do
    has_gather? =
      Enum.any?(ops, fn op ->
        match?({:gather_qmm, _}, op) or match?({:gather_qmm_glu, _}, op)
      end)

    if not has_gather? do
      ops
    else
      fctx = Peephole.build_fuse_ctx(ops, input_slots, output_primary, aliases, donated_by_out)

      # Group gather_qmm and gather_qmm_glu ops sharing the same rhs_indices root/offset,
      # dtype, E, and pairs whenever no intervening op overwrites the rhs_indices buffer.
      {groups_rev, _active_by_key} =
        ops
        |> Enum.with_index()
        |> Enum.reduce({[], %{}}, fn {op, idx}, {groups, active} ->
          route_info =
            case op do
              {:gather_qmm, q} ->
                {:ok, q.id, q.rhs_idx_id, q.rhs_idx_is_s32?, q.e, q.pairs,
                 if(q.x_mode == :broadcast_t, do: q.t_dim, else: nil)}

              {:gather_qmm_glu, g} ->
                if Map.get(g, :bits, 4) == 4 do
                  {:ok, g.id, g.rhs_idx_id, g.idx_is_s32?, g.e, g.pairs, g.k_top}
                else
                  :none
                end

              _ ->
                :none
            end

          case route_info do
            {:ok, op_id, rhs_idx_id, idx_is_s32?, e, pairs, t_dim} ->
              {rhs_root, rhs_off} = Lower.resolve_alias_chain(rhs_idx_id, aliases)
              key = {rhs_root, rhs_off, idx_is_s32?, e, pairs}

              case Map.get(active, key) do
                {g_idx, last_op_idx} ->
                  if Peephole.no_intervening_writes?(ops, last_op_idx, idx, [rhs_idx_id], fctx) do
                    updated =
                      List.update_at(groups, length(groups) - 1 - g_idx, fn g ->
                        %{
                          g
                          | indices: g.indices ++ [idx],
                            t_dims:
                              if(t_dim != nil and t_dim not in g.t_dims,
                                do: g.t_dims ++ [t_dim],
                                else: g.t_dims
                              )
                        }
                      end)

                    {updated, Map.put(active, key, {g_idx, idx})}
                  else
                    g_new = %{
                      route_id: op_id,
                      first_idx: idx,
                      indices: [idx],
                      rhs_idx_id: rhs_idx_id,
                      rhs_idx_is_s32?: idx_is_s32?,
                      e: e,
                      pairs: pairs,
                      t_dims: if(t_dim != nil, do: [t_dim], else: []),
                      bm: 32
                    }

                    new_g_idx = length(groups)
                    {[g_new | groups], Map.put(active, key, {new_g_idx, idx})}
                  end

                nil ->
                  g_new = %{
                    route_id: op_id,
                    first_idx: idx,
                    indices: [idx],
                    rhs_idx_id: rhs_idx_id,
                    rhs_idx_is_s32?: idx_is_s32?,
                    e: e,
                    pairs: pairs,
                    t_dims: if(t_dim != nil, do: [t_dim], else: []),
                    bm: 32
                  }

                  new_g_idx = length(groups)
                  {[g_new | groups], Map.put(active, key, {new_g_idx, idx})}
              end

            :none ->
              {groups, active}
          end
        end)

      groups = Enum.reverse(groups_rev)

      plan_before =
        Map.new(groups, fn g ->
          {g.first_idx,
           {:moe_route_plan,
            %{
              id: g.route_id,
              rhs_idx_id: g.rhs_idx_id,
              rhs_idx_is_s32?: g.rhs_idx_is_s32?,
              e: g.e,
              pairs: g.pairs,
              t_dims: g.t_dims,
              bm: g.bm
            }}}
        end)

      route_id_by_idx =
        Enum.reduce(groups, %{}, fn g, acc ->
          Enum.reduce(g.indices, acc, fn idx, iacc -> Map.put(iacc, idx, g.route_id) end)
        end)

      ops
      |> Enum.with_index()
      |> Enum.flat_map(fn {op, idx} ->
        op2 =
          case {op, Map.get(route_id_by_idx, idx)} do
            {{:gather_qmm, q}, rid} when rid != nil ->
              {:gather_qmm, Map.put(q, :route_id, rid)}

            {{:gather_qmm_glu, g}, rid} when rid != nil ->
              {:gather_qmm_glu, Map.put(g, :route_id, rid)}

            _ ->
              op
          end

        case Map.get(plan_before, idx) do
          nil -> [op2]
          rp -> [rp, op2]
        end
      end)
    end
  end
end
