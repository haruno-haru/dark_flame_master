defmodule DarkFlameMaster.Metal4Plan.Peephole do
  @moduledoc false

  import DarkFlameMaster.Metal4Plan.ABI

  alias DarkFlameMaster.Metal4Plan.{Liveness, Lower}
  alias DarkFlameMaster.SymDim

  ## General Cast-Into-GEMM Peephole (Eliminates Half-to-F32 Weight/Input Casts)

  def fuse_cast_gemm_ops(ops, input_slots, output_primary, aliases, donated_by_out) do
    fctx = build_fuse_ctx(ops, input_slots, output_primary, aliases, donated_by_out)

    half_casts =
      ops
      |> Enum.with_index()
      |> Enum.reduce(%{}, fn
        {{:cast, %{src_code: sc, dst_code: 2} = c}, idx}, acc when sc in [0, 1] ->
          if scratch_single_use?(c.out_id, fctx) do
            Map.put(acc, c.out_id, {idx, c.in_id, if(sc == 0, do: {:bf, 16}, else: {:f, 16})})
          else
            acc
          end

        _, acc ->
          acc
      end)

    if map_size(half_casts) == 0 do
      ops
    else
      {rewritten_rev, dropped} =
        ops
        |> Enum.with_index()
        |> Enum.reduce({[], MapSet.new()}, fn
          {{:gemm, %{type: {:f, 32}} = g} = op, g_idx}, {acc, drop} ->
            {b_root, b_off} = Lower.resolve_alias_chain(g.b_id, aliases)

            case SymDim.static_eq?(b_off, 0) and Map.get(half_casts, b_root) do
              {b_idx, orig_b, rhs_type} when b_idx < g_idx ->
                {a_root, a_off} = Lower.resolve_alias_chain(g.a_id, aliases)

                {new_a, lhs_type, drop_a} =
                  case SymDim.static_eq?(a_off, 0) and Map.get(half_casts, a_root) do
                    {a_idx, orig_a, ^rhs_type} when a_idx < g_idx and a_root != b_root ->
                      if no_intervening_writes?(ops, a_idx, g_idx, [orig_a], fctx) do
                        {orig_a, rhs_type, [a_root]}
                      else
                        {g.a_id, {:f, 32}, []}
                      end

                    {a_idx, orig_a, ^rhs_type} when a_idx < g_idx and a_root == b_root ->
                      {orig_a, rhs_type, []}

                    _ ->
                      {g.a_id, {:f, 32}, []}
                  end

                b_ok? = no_intervening_writes?(ops, b_idx, g_idx, [orig_b], fctx)

                if not b_ok? or
                     donation_conflicts?(g.out_id, [new_a, orig_b, g.res_id], fctx) do
                  {[op | acc], drop}
                else
                  mixed =
                    {:gemm_mixed,
                     %{
                       a_id: new_a,
                       b_id: orig_b,
                       res_id: g.res_id,
                       out_id: g.out_id,
                       lhs_type: lhs_type,
                       rhs_type: rhs_type,
                       type: {:f, 32},
                       m: g.m,
                       n: g.n,
                       k: g.k,
                       trans_b?: g.trans_b?,
                       batch: g.batch
                     }}

                  new_drop = Enum.reduce([b_root | drop_a], drop, &MapSet.put(&2, &1))
                  {[mixed | acc], new_drop}
                end

              _ ->
                {[op | acc], drop}
            end

          {op, _idx}, {acc, drop} ->
            {[op | acc], drop}
        end)

      if MapSet.size(dropped) == 0 do
        ops
      else
        rewritten_rev
        |> Enum.reverse()
        |> Enum.reject(fn
          {:cast, %{out_id: oid}} -> MapSet.member?(dropped, oid)
          _ -> false
        end)
      end
    end
  end

  def build_fuse_ctx(ops, input_slots, output_primary, aliases, donated_by_out) do
    output_roots =
      output_primary
      |> Map.keys()
      |> MapSet.new(fn nid -> elem(Lower.resolve_alias_chain(nid, aliases), 0) end)

    root_uses =
      Enum.reduce(ops, %{}, fn op, acc ->
        Enum.reduce(Liveness.op_uses(op), acc, fn raw_nid, uacc ->
          {root, _} = Lower.resolve_alias_chain(raw_nid, aliases)
          Map.update(uacc, root, 1, &(&1 + 1))
        end)
      end)

    donated_by_out_root =
      Map.new(donated_by_out, fn {out_nid, in_root} ->
        {out_root, _} = Lower.resolve_alias_chain(out_nid, aliases)
        {out_root, in_root}
      end)

    %{
      input_slots: input_slots,
      output_primary: output_primary,
      output_roots: output_roots,
      root_uses: root_uses,
      aliases: aliases,
      donated_by_out: donated_by_out_root
    }
  end

  ## General Decode GEMV Peephole Fusion (RMSNorm Prologue & Split-SwiGLU Epilogue)

  def fuse_gemv_ops(ops, input_slots, output_primary, aliases, donated_by_out) do
    fctx = build_fuse_ctx(ops, input_slots, output_primary, aliases, donated_by_out)
    do_fuse_gemv_ops(ops, fctx, [])
  end

  defp do_fuse_gemv_ops([], _fctx, acc), do: Enum.reverse(acc)

  defp do_fuse_gemv_ops([{:rms_norm, r}, {:qmm, q}, {:split_swiglu, sw} | rest], fctx, acc) do
    if eligible_qmm_g64_decode?(q) and
         eligible_rms_prologue?(r, q, fctx) and
         eligible_swiglu_epilogue?(q, sw, fctx) and
         not donation_conflicts?(sw.out_id, [r.in_id, r.gamma_id, q.w_id, q.s_id, q.b_id], fctx) do
      fused =
        {:qmm_fused,
         %{
           mode: :rms_swiglu,
           type: q.type,
           x_id: r.in_id,
           gamma_id: r.gamma_id,
           w_id: q.w_id,
           s_id: q.s_id,
           b_id: q.b_id,
           out_id: sw.out_id,
           n: sw.dst_last,
           k: q.k,
           w_rows: q.n,
           has_bias?: q.has_bias?,
           gate_off: sw.gate_off,
           up_off: sw.up_off,
           silu_on_up?: sw.silu_on_up?,
           cast_before_gamma?: r.cast_before_gamma?,
           round_shift?: r.round_shift?,
           eps: r.eps,
           denom: r.denom,
           gamma_shift: r.gamma_shift
         }}

      do_fuse_gemv_ops(rest, fctx, [fused | acc])
    else
      do_fuse_gemv_ops_pair_or_step(
        {:rms_norm, r},
        [{:qmm, q}, {:split_swiglu, sw} | rest],
        fctx,
        acc
      )
    end
  end

  defp do_fuse_gemv_ops([{:rms_norm, r}, {:qmm, q} | rest], fctx, acc) do
    do_fuse_gemv_ops_pair_or_step({:rms_norm, r}, [{:qmm, q} | rest], fctx, acc)
  end

  defp do_fuse_gemv_ops([{:qmm, q}, {:split_swiglu, sw} | rest], fctx, acc) do
    if eligible_qmm_g64_decode?(q) and
         eligible_swiglu_epilogue?(q, sw, fctx) and
         aligned8_static?(q.x_id, fctx.aliases) and
         not donation_conflicts?(sw.out_id, [q.x_id, q.w_id, q.s_id, q.b_id], fctx) do
      fused =
        {:qmm_fused,
         %{
           mode: :swiglu,
           type: q.type,
           x_id: q.x_id,
           gamma_id: nil,
           w_id: q.w_id,
           s_id: q.s_id,
           b_id: q.b_id,
           out_id: sw.out_id,
           n: sw.dst_last,
           k: q.k,
           w_rows: q.n,
           has_bias?: q.has_bias?,
           gate_off: sw.gate_off,
           up_off: sw.up_off,
           silu_on_up?: sw.silu_on_up?,
           cast_before_gamma?: false,
           round_shift?: false,
           eps: 0.0,
           denom: 0.0,
           gamma_shift: 0.0
         }}

      do_fuse_gemv_ops(rest, fctx, [fused | acc])
    else
      do_fuse_gemv_ops([{:split_swiglu, sw} | rest], fctx, [{:qmm, q} | acc])
    end
  end

  defp do_fuse_gemv_ops(
         [{:elem_unary, %{op: 10} = u}, {:qmm, q}, {:gated_group_mean, gm} | rest],
         fctx,
         acc
       ) do
    if eligible_shortk8_gmix?(q, gm, fctx) and
         u.type == q.type and
         SymDim.static_eq?(u.total_elems, q.k) and
         scratch_single_use?(u.out_id, fctx) and
         same_root_zero_off?(q.x_id, u.out_id, fctx.aliases) and
         not donation_conflicts?(gm.out_id, [u.in_id, q.w_id, q.s_id, q.b_id, gm.x_id], fctx) do
      fused =
        {:qmm_shortk8_gmix,
         %{
           type: q.type,
           x_id: u.in_id,
           x_off: 0,
           w_id: q.w_id,
           s_id: q.s_id,
           b_id: q.b_id,
           aux_id: gm.x_id,
           out_id: gm.out_id,
           n_out: gm.d,
           k: q.k,
           g: gm.g,
           has_bias?: q.has_bias?,
           pro_silu?: true,
           pro_div_bits: u.div_bits,
           out_mean?: gm.out_mean?,
           round_inter?: gm.round_inter?
         }}

      do_fuse_gemv_ops(rest, fctx, [fused | acc])
    else
      do_fuse_gemv_ops([{:qmm, q}, {:gated_group_mean, gm} | rest], fctx, [{:elem_unary, u} | acc])
    end
  end

  defp do_fuse_gemv_ops([{:qmm, q}, {:gated_group_mean, gm} | rest], fctx, acc) do
    if eligible_shortk8_gmix?(q, gm, fctx) and
         not donation_conflicts?(gm.out_id, [q.x_id, q.w_id, q.s_id, q.b_id, gm.x_id], fctx) do
      fused =
        {:qmm_shortk8_gmix,
         %{
           type: q.type,
           x_id: q.x_id,
           x_off: 0,
           w_id: q.w_id,
           s_id: q.s_id,
           b_id: q.b_id,
           aux_id: gm.x_id,
           out_id: gm.out_id,
           n_out: gm.d,
           k: q.k,
           g: gm.g,
           has_bias?: q.has_bias?,
           pro_silu?: false,
           pro_div_bits: 0,
           out_mean?: gm.out_mean?,
           round_inter?: gm.round_inter?
         }}

      do_fuse_gemv_ops(rest, fctx, [fused | acc])
    else
      do_fuse_gemv_ops([{:gated_group_mean, gm} | rest], fctx, [{:qmm, q} | acc])
    end
  end

  defp do_fuse_gemv_ops([op | rest], fctx, acc) do
    do_fuse_gemv_ops(rest, fctx, [op | acc])
  end

  defp do_fuse_gemv_ops_pair_or_step({:rms_norm, r}, [{:qmm, q} | rest], fctx, acc) do
    if eligible_qmm_g64_decode?(q) and
         ceil_div(q.n, 2) * 128 <= max_u32() and
         eligible_rms_prologue?(r, q, fctx) and
         not donation_conflicts?(q.out_id, [r.in_id, r.gamma_id, q.w_id, q.s_id, q.b_id], fctx) do
      fused =
        {:qmm_fused,
         %{
           mode: :rms,
           type: q.type,
           x_id: r.in_id,
           gamma_id: r.gamma_id,
           w_id: q.w_id,
           s_id: q.s_id,
           b_id: q.b_id,
           out_id: q.out_id,
           n: q.n,
           k: q.k,
           w_rows: q.n,
           has_bias?: q.has_bias?,
           gate_off: 0,
           up_off: 0,
           silu_on_up?: false,
           cast_before_gamma?: r.cast_before_gamma?,
           round_shift?: r.round_shift?,
           eps: r.eps,
           denom: r.denom,
           gamma_shift: r.gamma_shift
         }}

      do_fuse_gemv_ops(rest, fctx, [fused | acc])
    else
      do_fuse_gemv_ops([{:qmm, q} | rest], fctx, [{:rms_norm, r} | acc])
    end
  end

  defp eligible_qmm_g64_decode?(q) do
    q.type in [{:bf, 16}, {:f, 16}] and
      q.bits == 4 and
      q.group_size == 64 and
      is_nil(q.res_id) and
      SymDim.static_eq?(q.m, 1) and
      SymDim.static_int?(q.k) and q.k > 0 and rem(q.k, 64) == 0 and
      SymDim.static_int?(q.n) and q.n > 0
  end

  defp eligible_rms_prologue?(r, q, fctx) do
    q.has_bias? and
      r.type == q.type and
      not is_nil(r.gamma_id) and
      not r.cast_before_gamma? and
      not r.round_shift? and
      is_number(r.gamma_shift) and
      r.gamma_shift == 0 and
      <<r.gamma_shift * 1.0::float-little-64>> == <<0::64>> and
      SymDim.static_eq?(r.rows, 1) and
      SymDim.static_int?(r.cols) and r.cols == q.k and r.cols <= 4096 and
      f32_pos_normal?(r.denom) and
      f32_nonneg_finite?(r.eps) and
      scratch_single_use?(r.out_id, fctx) and
      same_root_zero_off?(q.x_id, r.out_id, fctx.aliases) and
      aligned8_static?(r.in_id, fctx.aliases) and
      aligned8_static?(r.gamma_id, fctx.aliases)
  end

  defp eligible_swiglu_epilogue?(q, sw, fctx) do
    sw.type == q.type and
      SymDim.static_eq?(sw.rows, 1) and
      SymDim.static_int?(sw.src_last) and sw.src_last == q.n and
      SymDim.static_int?(sw.dst_last) and sw.dst_last > 0 and sw.dst_last * 128 <= max_u32() and
      SymDim.static_int?(sw.gate_off) and sw.gate_off >= 0 and sw.gate_off + sw.dst_last <= q.n and
      SymDim.static_int?(sw.up_off) and sw.up_off >= 0 and sw.up_off + sw.dst_last <= q.n and
      scratch_single_use?(q.out_id, fctx) and
      same_root_zero_off?(sw.src_id, q.out_id, fctx.aliases)
  end

  def scratch_single_use?(nid, fctx) do
    not Map.has_key?(fctx.input_slots, nid) and
      not Map.has_key?(fctx.output_primary, nid) and
      not MapSet.member?(fctx.output_roots, nid) and
      not Map.has_key?(fctx.aliases, nid) and
      Map.get(fctx.root_uses, nid, 0) == 1
  end

  def same_root_zero_off?(consumer_nid, producer_out_id, aliases) do
    {root, off} = Lower.resolve_alias_chain(consumer_nid, aliases)
    root == producer_out_id and SymDim.static_eq?(off, 0)
  end

  def aligned8_static?(nid, aliases) do
    {_root, off} = Lower.resolve_alias_chain(nid, aliases)
    SymDim.static_int?(off) and rem(off, 8) == 0
  end

  def aligned16_static?(nid, aliases) do
    {_root, off} = Lower.resolve_alias_chain(nid, aliases)
    SymDim.static_int?(off) and rem(off, 16) == 0
  end

  defp eligible_shortk8_gmix?(q, gm, fctx) do
    q.type in [{:bf, 16}, {:f, 16}] and
      q.bits == 4 and
      q.group_size == 64 and
      is_nil(q.res_id) and
      SymDim.static_eq?(q.m, 1) and
      SymDim.static_int?(q.k) and q.k >= 64 and q.k <= 256 and rem(q.k, 64) == 0 and
      SymDim.static_int?(q.n) and q.n > 0 and
      gm.type == q.type and
      SymDim.static_eq?(gm.m, 1) and
      SymDim.static_int?(gm.g) and gm.g >= 1 and gm.g <= 8 and
      SymDim.static_int?(gm.d) and gm.d > 0 and gm.g * gm.d == q.n and
      aligned16_static?(q.w_id, fctx.aliases) and
      scratch_single_use?(q.out_id, fctx) and
      same_root_zero_off?(gm.w_id, q.out_id, fctx.aliases)
  end

  ## Fused Prefill W4/W8 g64 NAX Projection + Sigmoid-Gated Group Mix

  def fuse_qmm_nax_gmix_ops(ops, input_slots, output_primary, aliases, donated_by_out) do
    has_qmm? = Enum.any?(ops, &match?({:qmm, _}, &1))
    has_gm? = Enum.any?(ops, &match?({:gated_group_mean, _}, &1))

    if not (has_qmm? and has_gm?) do
      ops
    else
      fctx = build_fuse_ctx(ops, input_slots, output_primary, aliases, donated_by_out)
      indexed = Enum.with_index(ops)

      gms_by_w_root =
        Enum.reduce(indexed, %{}, fn
          {{:gated_group_mean, gm}, c_idx}, acc ->
            {w_root, w_off} = Lower.resolve_alias_chain(gm.w_id, fctx.aliases)

            if SymDim.static_eq?(w_off, 0) do
              Map.put_new(acc, w_root, {c_idx, gm})
            else
              acc
            end

          _, acc ->
            acc
        end)

      if map_size(gms_by_w_root) == 0 do
        ops
      else
        {rewritten_rev, dropped} =
          Enum.reduce(indexed, {[], MapSet.new()}, fn
            {{:qmm, q} = op, p_idx}, {acc, drop} ->
              case match_qmm_nax_gmix(q, p_idx, ops, gms_by_w_root, drop, fctx) do
                {:ok, fused, c_idx} -> {[fused | acc], MapSet.put(drop, c_idx)}
                :nomatch -> {[op | acc], drop}
              end

            {op, _idx}, {acc, drop} ->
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

  defp match_qmm_nax_gmix(q, p_idx, ops, gms_by_w_root, drop, fctx) do
    m_ok? = not SymDim.static_int?(q.m) or q.m >= 16

    with {c_idx, gm} <- Map.get(gms_by_w_root, q.out_id),
         true <- p_idx < c_idx and not MapSet.member?(drop, c_idx),
         true <- m_ok?,
         true <- q.type in [{:bf, 16}, {:f, 16}],
         true <- q.bits in [4, 8] and q.group_size == 64 and is_nil(q.res_id),
         true <- SymDim.static_int?(q.k) and q.k >= 64 and rem(q.k, 64) == 0,
         true <- SymDim.static_int?(q.n) and q.n > 0,
         true <- gm.type == q.type and SymDim.sub(q.m, gm.m) == 0,
         true <- SymDim.static_int?(gm.g) and gm.g >= 1 and gm.g <= 8,
         true <- SymDim.static_int?(gm.d) and gm.d > 0 and gm.g * gm.d == q.n,
         true <- aligned8_static?(q.x_id, fctx.aliases),
         true <- aligned16_static?(q.w_id, fctx.aliases),
         true <- scratch_single_use?(q.out_id, fctx),
         true <- not Map.has_key?(fctx.aliases, gm.out_id),
         {out_root, _} <- Lower.resolve_alias_chain(gm.out_id, fctx.aliases),
         don_out <- Map.get(fctx.donated_by_out, out_root),
         true <-
           not donation_conflicts?(gm.out_id, [q.x_id, q.w_id, q.s_id, q.b_id, gm.x_id], fctx),
         true <- no_intervening_writes?(ops, p_idx - 1, c_idx, [gm.x_id], fctx),
         true <- no_intervening_touches?(ops, p_idx, c_idx, [gm.out_id, don_out], fctx) do
      fused =
        {:qmm_nax_gmix,
         %{
           type: q.type,
           bits: q.bits,
           x_id: q.x_id,
           w_id: q.w_id,
           s_id: q.s_id,
           b_id: q.b_id,
           aux_id: gm.x_id,
           out_id: gm.out_id,
           m: q.m,
           d: gm.d,
           k: q.k,
           g: gm.g,
           has_bias?: q.has_bias?,
           out_mean?: gm.out_mean?,
           round_inter?: gm.round_inter?
         }}

      {:ok, fused, c_idx}
    else
      _ -> :nomatch
    end
  end

  def donation_conflicts?(out_id, read_ids, fctx) do
    {out_root, _} = Lower.resolve_alias_chain(out_id, fctx.aliases)

    case Map.get(fctx.donated_by_out, out_root) do
      nil ->
        false

      donated_in_root ->
        Enum.any?(read_ids, fn rid ->
          if is_nil(rid) do
            false
          else
            {rroot, _} = Lower.resolve_alias_chain(rid, fctx.aliases)
            rroot == donated_in_root
          end
        end)
    end
  end

  def no_intervening_writes?(ops, from_idx, to_idx, read_ids, fctx) do
    if from_idx + 1 >= to_idx do
      true
    else
      read_roots =
        read_ids
        |> Enum.reject(&is_nil/1)
        |> MapSet.new(fn nid -> elem(Lower.resolve_alias_chain(nid, fctx.aliases), 0) end)

      ops
      |> Enum.slice((from_idx + 1)..(to_idx - 1)//1)
      |> Enum.all?(fn mid_op ->
        mid_defs =
          Liveness.op_defs(mid_op)
          |> Enum.flat_map(fn oid ->
            {oroot, _} = Lower.resolve_alias_chain(oid, fctx.aliases)

            case Map.get(fctx.donated_by_out, oroot) do
              nil -> [oroot]
              don_in -> [oroot, don_in]
            end
          end)

        not Enum.any?(mid_defs, &MapSet.member?(read_roots, &1))
      end)
    end
  end

  ## Fused Broadcast Gated Residual Add + Grouped RMSNorm (Single Pass Over h)

  def fuse_bcast_gated_add_rms_norm_ops(
        ops,
        input_slots,
        output_primary,
        aliases,
        donated_by_out
      ) do
    has_bga? = Enum.any?(ops, &match?({:bcast_gated_add, _}, &1))
    has_rne? = Enum.any?(ops, &match?({:rms_norm_ex, _}, &1))

    if not (has_bga? and has_rne?) do
      ops
    else
      fctx = build_fuse_ctx(ops, input_slots, output_primary, aliases, donated_by_out)
      indexed = Enum.with_index(ops)

      rne_list =
        for {{:rms_norm_ex, r}, j} <- indexed do
          {j, r}
        end

      {rewritten_rev, dropped} =
        Enum.reduce(indexed, {[], MapSet.new()}, fn
          {{:bcast_gated_add, b} = op, i}, {acc, drop} ->
            case match_bga_rms_norm_consumer(b, i, ops, rne_list, drop, fctx) do
              {:ok, fused, r_idx} ->
                {[fused | acc], MapSet.put(drop, r_idx)}

              :nomatch ->
                {[op | acc], drop}
            end

          {op, _i}, {acc, drop} ->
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

  defp match_bga_rms_norm_consumer(b, i, ops, rne_list, drop, fctx) do
    if b.type in [{:bf, 16}, {:f, 16}, {:f, 32}] and
         SymDim.static_int?(b.g) and b.g >= 1 and b.g <= 64 and
         SymDim.static_int?(b.d) and b.d > 0 and
         not Map.has_key?(fctx.aliases, b.out_id) do
      Enum.find_value(rne_list, :nomatch, fn {j, r} ->
        if j > i and not MapSet.member?(drop, j) do
          match_bga_rms_norm_pair(b, i, r, j, ops, fctx)
        else
          nil
        end
      end)
    else
      :nomatch
    end
  end

  defp match_bga_rms_norm_pair(b, i, r, j, ops, fctx) do
    {in_root, in_off} = Lower.resolve_alias_chain(r.in_id, fctx.aliases)

    gamma_mode =
      cond do
        SymDim.sub(r.rows, b.m) == 0 and
          SymDim.static_eq?(r.cols, b.g * b.d) and
            SymDim.static_eq?(r.group_size, b.d) ->
          r.gamma_mode

        SymDim.sub(r.rows, SymDim.mul(b.m, b.g)) == 0 and
          SymDim.static_eq?(r.cols, b.d) and
            SymDim.static_eq?(r.group_size, b.d) ->
          if(r.gamma_mode == :none, do: :none, else: :per_group)

        true ->
          nil
      end

    with true <- in_root == b.out_id and SymDim.static_eq?(in_off, 0),
         true <- gamma_mode in [:none, :per_group, :full],
         true <- r.type == b.type,
         true <- r.gate_act == 0 and not r.has_preadd?,
         true <- r.out_id != b.out_id and not Map.has_key?(fctx.aliases, r.out_id),
         true <- not Map.has_key?(fctx.donated_by_out, r.out_id),
         true <- not donation_conflicts?(b.out_id, [b.src_id, b.scale_id, r.gamma_id], fctx),
         true <- no_intervening_writes?(ops, i, j, [b.out_id], fctx),
         true <-
           is_nil(r.gamma_id) or no_intervening_writes?(ops, i - 1, j, [r.gamma_id], fctx) do
      fused =
        {:bcast_gated_add_rms_norm,
         %{
           base_id: b.base_id,
           src_id: b.src_id,
           scale_id: b.scale_id,
           gamma_id: r.gamma_id,
           h_out_id: b.out_id,
           norm_out_id: r.out_id,
           type: b.type,
           m: b.m,
           g: b.g,
           d: b.d,
           s_stride: b.s_stride,
           s_off: b.s_off,
           act_mode: b.act_mode,
           scale_div: b.scale_div,
           scale_mul: b.scale_mul,
           round_act?: b.round_act?,
           gamma_mode: gamma_mode,
           eps: r.eps,
           gamma_shift: r.gamma_shift,
           cast_before_gamma?: r.cast_before_gamma?,
           round_shift?: r.round_shift?,
           orig_bga: b,
           orig_rne: r
         }}

      {:ok, fused, j}
    else
      _ -> nil
    end
  end

  ## Zero-Copy Last-Dim Slice Folding into Conv1d / GatedDelta / Gated RMSNorm

  def fold_last_dim_slices(ops, input_slots, output_primary, aliases, donated_by_out) do
    has_slice? = Enum.any?(ops, &match?({:slice_nd, _}, &1))

    has_consumer? =
      Enum.any?(ops, fn
        {:causal_depthwise_conv1d, _} -> true
        {:gated_delta_step, _} -> true
        {:gated_delta_verify_tree, _} -> true
        {:rms_norm_ex, %{gate_act: ga}} when ga != 0 -> true
        _ -> false
      end)

    if not (has_slice? and has_consumer?) do
      ops
    else
      fctx = build_fuse_ctx(ops, input_slots, output_primary, aliases, donated_by_out)
      indexed = Enum.with_index(ops)

      slices =
        Enum.reduce(indexed, %{}, fn
          {{:slice_nd, sl}, idx}, acc ->
            case parse_last_dim_slice(sl, idx, fctx) do
              {:ok, info} -> Map.put(acc, sl.out_id, info)
              :nomatch -> acc
            end

          _, acc ->
            acc
        end)

      if map_size(slices) == 0 do
        ops
      else
        # Tentatively fold each consumer slot referencing a candidate slice,
        # recording how many uses of each slice root were folded.
        {tentative_rev, folded_counts} =
          Enum.reduce(indexed, {[], %{}}, fn {op, c_idx}, {acc, fcnt} ->
            {new_op, newly_folded} =
              try_fold_consumer_slices(op, c_idx, ops, slices, fctx)

            fcnt =
              Enum.reduce(newly_folded, fcnt, fn sl_out_id, m ->
                Map.update(m, sl_out_id, 1, &(&1 + 1))
              end)

            {[new_op | acc], fcnt}
          end)

        # Only commit folds for slices where ALL uses were folded so every committed
        # rewrite strictly eliminates a slice_nd dispatch and its scratch buffer.
        eliminated =
          Enum.reduce(folded_counts, MapSet.new(), fn {sl_out_id, cnt}, acc ->
            if cnt == Map.get(fctx.root_uses, sl_out_id, 0) do
              MapSet.put(acc, sl_out_id)
            else
              acc
            end
          end)

        if MapSet.size(eliminated) == 0 do
          ops
        else
          # If every folded slice was fully eliminated, use the tentative rewrite directly;
          # otherwise re-run restricted strictly to the eliminated slice set.
          final_ops =
            if MapSet.size(eliminated) == map_size(folded_counts) do
              Enum.reverse(tentative_rev)
            else
              elim_slices = Map.take(slices, MapSet.to_list(eliminated))

              Enum.map(indexed, fn {op, c_idx} ->
                {new_op, _} = try_fold_consumer_slices(op, c_idx, ops, elim_slices, fctx)
                new_op
              end)
            end

          Enum.reject(final_ops, fn
            {:slice_nd, %{out_id: oid}} -> MapSet.member?(eliminated, oid)
            _ -> false
          end)
        end
      end
    end
  end

  defp parse_last_dim_slice(sl, idx, fctx) do
    rank = tuple_size(sl.in_shape)

    with true <- rank >= 2 and tuple_size(sl.out_shape) == rank,
         true <- not Map.has_key?(fctx.input_slots, sl.out_id),
         true <- not Map.has_key?(fctx.output_primary, sl.out_id),
         true <- not MapSet.member?(fctx.output_roots, sl.out_id),
         true <- not Map.has_key?(fctx.aliases, sl.out_id),
         true <- Map.get(fctx.root_uses, sl.out_id, 0) >= 1,
         src_stride <- elem(sl.in_shape, rank - 1),
         out_width <- elem(sl.out_shape, rank - 1),
         off <- List.last(sl.starts),
         true <- SymDim.static_int?(src_stride) and src_stride > 0,
         true <- SymDim.static_int?(out_width) and out_width > 0,
         true <- SymDim.static_int?(off) and off >= 0 and off + out_width <= src_stride,
         true <-
           Enum.all?(0..(rank - 2)//1, fn ax ->
             elem(sl.out_shape, ax) == elem(sl.in_shape, ax) and
               SymDim.static_eq?(Enum.at(sl.starts, ax), 0)
           end) do
      outer =
        0..(rank - 2)//1
        |> Enum.map(&elem(sl.in_shape, &1))
        |> Enum.reduce(1, &SymDim.mul(&2, &1))

      {:ok,
       %{
         idx: idx,
         src_id: sl.src_id,
         out_id: sl.out_id,
         elem_bytes: sl.elem_bytes,
         outer: outer,
         src_stride: src_stride,
         out_width: out_width,
         off: off
       }}
    else
      _ -> :nomatch
    end
  end

  defp match_slice_slot(
         nid,
         expected_outer,
         expected_width,
         expected_eb,
         c_idx,
         out_ids,
         ops,
         slices,
         fctx
       ) do
    if is_nil(nid) do
      :nomatch
    else
      {root, alias_off} = Lower.resolve_alias_chain(nid, fctx.aliases)

      with true <- SymDim.static_eq?(alias_off, 0),
           %{idx: sl_idx} = sl <- Map.get(slices, root),
           true <- sl_idx < c_idx,
           true <- sl.elem_bytes == expected_eb,
           true <- SymDim.sub(sl.outer, expected_outer) == 0,
           true <- SymDim.static_eq?(expected_width, sl.out_width),
           true <- no_intervening_writes?(ops, sl_idx, c_idx, [sl.src_id], fctx),
           true <-
             Enum.all?(out_ids, fn oid ->
               is_nil(oid) or not donation_conflicts?(oid, [sl.src_id], fctx)
             end) do
        {:ok, sl}
      else
        _ -> :nomatch
      end
    end
  end

  defp try_fold_consumer_slices({:causal_depthwise_conv1d, s} = op, c_idx, ops, slices, fctx) do
    if Map.get(s, :x_tok_stride, 0) != 0 do
      {op, []}
    else
      expected_outer = SymDim.mul(s.b, s.t)
      eb = elem_bytes(s.type)

      case match_slice_slot(
             s.x_id,
             expected_outer,
             s.c,
             eb,
             c_idx,
             [s.y_id, s.state_out_id],
             ops,
             slices,
             fctx
           ) do
        {:ok, sl} ->
          new_s =
            s
            |> Map.put(:x_id, sl.src_id)
            |> Map.put(:x_tok_stride, sl.src_stride)
            |> Map.put(:x_off, sl.off)

          {{:causal_depthwise_conv1d, new_s}, [sl.out_id]}

        :nomatch ->
          {op, []}
      end
    end
  end

  defp try_fold_consumer_slices({:gated_delta_step, s}, c_idx, ops, slices, fctx) do
    eb = elem_bytes(s.type)
    g_eb = if s.decay_from_a?, do: eb, else: 4
    b_eb = if s.beta_is_f32?, do: 4, else: eb
    outer = SymDim.mul(s.b, s.t)
    out_ids = [s.y_id, s.state_out_id]

    slots = [
      {:q_id, :q_tok_stride, :q_off, SymDim.mul(s.hk, s.dk), eb},
      {:k_id, :k_tok_stride, :k_off, SymDim.mul(s.hk, s.dk), eb},
      {:v_id, :v_tok_stride, :v_off, SymDim.mul(s.hv, s.dv), eb},
      {:g_or_a_id, :g_tok_stride, :g_off, s.hv, g_eb},
      {:beta_or_b_id, :beta_tok_stride, :beta_off, s.hv, b_eb}
    ]

    {new_s, folded} = fold_gd_slots(s, slots, outer, out_ids, c_idx, ops, slices, fctx)
    {{:gated_delta_step, new_s}, folded}
  end

  defp try_fold_consumer_slices({:gated_delta_verify_tree, s}, c_idx, ops, slices, fctx) do
    eb = elem_bytes(s.type)
    g_eb = if s.decay_from_a?, do: eb, else: 4
    b_eb = if s.beta_is_f32?, do: 4, else: eb
    outer = SymDim.mul(s.b, s.m)
    out_ids = [s.y_id, s.delta_tape_id, s.k_tape_id, s.g_tape_id]

    slots = [
      {:q_id, :q_tok_stride, :q_off, SymDim.mul(s.hk, s.dk), eb},
      {:k_id, :k_tok_stride, :k_off, SymDim.mul(s.hk, s.dk), eb},
      {:v_id, :v_tok_stride, :v_off, SymDim.mul(s.hv, s.dv), eb},
      {:g_or_a_id, :g_tok_stride, :g_off, s.hv, g_eb},
      {:beta_or_b_id, :beta_tok_stride, :beta_off, s.hv, b_eb}
    ]

    {new_s, folded} = fold_gd_slots(s, slots, outer, out_ids, c_idx, ops, slices, fctx)
    {{:gated_delta_verify_tree, new_s}, folded}
  end

  defp try_fold_consumer_slices(
         {:rms_norm_ex, %{gate_act: ga} = s} = op,
         c_idx,
         ops,
         slices,
         fctx
       )
       when ga != 0 do
    if Map.get(s, :gate_row_stride, 0) != 0 or is_nil(s.gate_id) do
      {op, []}
    else
      {root, alias_off} = Lower.resolve_alias_chain(s.gate_id, fctx.aliases)
      eb = elem_bytes(s.type)

      with true <- SymDim.static_eq?(alias_off, 0),
           %{idx: sl_idx} = sl <- Map.get(slices, root),
           true <- sl_idx < c_idx,
           true <- sl.elem_bytes == eb,
           true <- no_intervening_writes?(ops, sl_idx, c_idx, [sl.src_id], fctx),
           true <- not donation_conflicts?(s.out_id, [sl.src_id], fctx) do
        cond do
          SymDim.sub(s.rows, sl.outer) == 0 and SymDim.static_eq?(s.cols, sl.out_width) ->
            new_s =
              s
              |> Map.put(:gate_id, sl.src_id)
              |> Map.put(:gate_row_stride, sl.src_stride)
              |> Map.put(:gate_off, sl.off)

            {{:rms_norm_ex, new_s}, [sl.out_id]}

          SymDim.static_int?(s.cols) and SymDim.static_int?(s.group_size) and
            s.cols == s.group_size and rem(sl.out_width, s.group_size) == 0 and
              SymDim.sub(s.rows, SymDim.mul(sl.outer, div(sl.out_width, s.group_size))) == 0 ->
            new_gamma_mode = if s.gamma_mode == :none, do: :none, else: :per_group

            new_s =
              s
              |> Map.put(:rows, sl.outer)
              |> Map.put(:cols, sl.out_width)
              |> Map.put(:gamma_mode, new_gamma_mode)
              |> Map.put(:gate_id, sl.src_id)
              |> Map.put(:gate_row_stride, sl.src_stride)
              |> Map.put(:gate_off, sl.off)

            {{:rms_norm_ex, new_s}, [sl.out_id]}

          true ->
            {op, []}
        end
      else
        _ -> {op, []}
      end
    end
  end

  defp try_fold_consumer_slices(op, _c_idx, _ops, _slices, _fctx), do: {op, []}

  defp fold_gd_slots(s, slots, outer, out_ids, c_idx, ops, slices, fctx) do
    Enum.reduce(slots, {s, []}, fn {id_key, stride_key, off_key, width, eb}, {acc_s, folded} ->
      if Map.get(acc_s, stride_key, 0) != 0 do
        {acc_s, folded}
      else
        case match_slice_slot(
               Map.fetch!(acc_s, id_key),
               outer,
               width,
               eb,
               c_idx,
               out_ids,
               ops,
               slices,
               fctx
             ) do
          {:ok, sl} ->
            next_s =
              acc_s
              |> Map.put(id_key, sl.src_id)
              |> Map.put(stride_key, sl.src_stride)
              |> Map.put(off_key, sl.off)

            {next_s, [sl.out_id | folded]}

          :nomatch ->
            {acc_s, folded}
        end
      end
    end)
  end

  ## Fused T=1 Gated Delta Step + Grouped/Gated RMSNorm

  def fuse_gated_delta_norm_ops(ops, input_slots, output_primary, aliases, donated_by_out) do
    ops = fold_last_dim_slices(ops, input_slots, output_primary, aliases, donated_by_out)
    has_gd? = Enum.any?(ops, &match?({:gated_delta_step, _}, &1))
    has_rne? = Enum.any?(ops, &match?({:rms_norm_ex, _}, &1))

    if not (has_gd? and has_rne?) do
      ops
    else
      fctx = build_fuse_ctx(ops, input_slots, output_primary, aliases, donated_by_out)

      gds =
        ops
        |> Enum.with_index()
        |> Enum.reduce(%{}, fn
          {{:gated_delta_step, gd}, idx}, acc ->
            if eligible_gated_delta_norm_producer?(gd, fctx) do
              Map.put(acc, gd.y_id, {idx, gd})
            else
              acc
            end

          _, acc ->
            acc
        end)

      if map_size(gds) == 0 do
        ops
      else
        indexed = Enum.with_index(ops)

        rnes_by_root =
          Enum.reduce(indexed, %{}, fn
            {{:rms_norm_ex, r}, c_idx}, acc ->
              {in_root, in_off} = Lower.resolve_alias_chain(r.in_id, fctx.aliases)

              if SymDim.static_eq?(in_off, 0) and Map.has_key?(gds, in_root) do
                Map.put_new(acc, in_root, {c_idx, r})
              else
                acc
              end

            _, acc ->
              acc
          end)

        if map_size(rnes_by_root) == 0 do
          ops
        else
          {rewritten_rev, dropped} =
            Enum.reduce(indexed, {[], MapSet.new()}, fn
              {{:gated_delta_step, gd} = op, p_idx}, {acc, drop} ->
                case match_gated_delta_norm_at_producer(gd, p_idx, ops, rnes_by_root, drop, fctx) do
                  {:ok, fused, c_idx} -> {[fused | acc], MapSet.put(drop, c_idx)}
                  :nomatch -> {[op | acc], drop}
                end

              {op, _idx}, {acc, drop} ->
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
  end

  defp eligible_gated_delta_norm_producer?(gd, fctx) do
    gd.type in [{:bf, 16}, {:f, 16}, {:f, 32}] and
      SymDim.static_eq?(gd.t, 1) and
      is_nil(gd.mask_id) and
      SymDim.static_int?(gd.hk) and gd.hk > 0 and
      SymDim.static_int?(gd.hv) and gd.hv > 0 and rem(gd.hv, gd.hk) == 0 and
      SymDim.static_int?(gd.dk) and gd.dk >= 32 and gd.dk <= 256 and rem(gd.dk, 32) == 0 and
      SymDim.static_int?(gd.dv) and gd.dv >= 1 and gd.dv <= 256 and
      (not gd.normalize_qk? or f32_nonneg_finite?(gd.eps)) and
      scratch_single_use?(gd.y_id, fctx)
  end

  defp match_gated_delta_norm_at_producer(gd, p_idx, ops, rnes_by_root, drop, fctx) do
    with {c_idx, r} <- Map.get(rnes_by_root, gd.y_id),
         true <- p_idx < c_idx and not MapSet.member?(drop, c_idx),
         true <- r.type == gd.type and not r.has_preadd? and r.gate_act in 0..3,
         true <- f32_nonneg_finite?(r.eps) and is_number(r.gamma_shift),
         gamma_mode when gamma_mode in [:none, :per_group, :full] <-
           match_gd_norm_gamma_mode(gd, r),
         true <-
           Map.get(r, :gate_row_stride, 0) == 0 or
             (SymDim.sub(r.rows, gd.b) == 0 and SymDim.static_eq?(r.cols, gd.hv * gd.dv)),
         true <- not Map.has_key?(fctx.aliases, r.out_id),
         {out_root, _} <- Lower.resolve_alias_chain(r.out_id, fctx.aliases),
         {st_out_root, _} <- Lower.resolve_alias_chain(gd.state_out_id, fctx.aliases),
         true <- out_root != st_out_root,
         don_out <- Map.get(fctx.donated_by_out, out_root),
         don_st <- Map.get(fctx.donated_by_out, st_out_root),
         true <- is_nil(don_out) or don_out != don_st,
         gd_reads <-
           Enum.reject(
             [
               gd.q_id,
               gd.k_id,
               gd.v_id,
               gd.g_or_a_id,
               gd.beta_or_b_id,
               gd.a_log_id,
               gd.dt_bias_id
             ],
             &is_nil/1
           ),
         r_reads <- Enum.reject([r.gamma_id, r.gate_id], &is_nil/1),
         true <- not donation_conflicts?(r.out_id, [gd.state_in_id | gd_reads ++ r_reads], fctx),
         true <- not donation_conflicts?(gd.state_out_id, gd_reads ++ r_reads, fctx),
         true <- no_intervening_writes?(ops, p_idx - 1, c_idx, r_reads, fctx),
         true <- no_intervening_touches?(ops, p_idx, c_idx, [r.out_id, don_out], fctx) do
      fused =
        {:gated_delta_step_norm,
         %{
           q_id: gd.q_id,
           k_id: gd.k_id,
           v_id: gd.v_id,
           g_or_a_id: gd.g_or_a_id,
           beta_or_b_id: gd.beta_or_b_id,
           a_log_id: gd.a_log_id,
           dt_bias_id: gd.dt_bias_id,
           gamma_id: r.gamma_id,
           gate_id: r.gate_id,
           state_in_id: gd.state_in_id,
           state_out_id: gd.state_out_id,
           out_id: r.out_id,
           type: gd.type,
           b: gd.b,
           hk: gd.hk,
           hv: gd.hv,
           dk: gd.dk,
           dv: gd.dv,
           state_bytes: gd.state_bytes,
           normalize_qk?: gd.normalize_qk?,
           gd_eps: gd.eps,
           decay_from_a?: gd.decay_from_a?,
           beta_from_b?: gd.beta_from_b?,
           beta_is_f32?: gd.beta_is_f32?,
           alog_is_f32?: gd.alog_is_f32?,
           gamma_mode: gamma_mode,
           norm_eps: r.eps,
           gamma_shift: r.gamma_shift,
           cast_before_gamma?: r.cast_before_gamma?,
           round_shift?: r.round_shift?,
           gate_act: r.gate_act,
           round_before_gate?: r.round_before_gate?,
           q_tok_stride: Map.get(gd, :q_tok_stride, 0),
           q_off: Map.get(gd, :q_off, 0),
           k_tok_stride: Map.get(gd, :k_tok_stride, 0),
           k_off: Map.get(gd, :k_off, 0),
           v_tok_stride: Map.get(gd, :v_tok_stride, 0),
           v_off: Map.get(gd, :v_off, 0),
           g_tok_stride: Map.get(gd, :g_tok_stride, 0),
           g_off: Map.get(gd, :g_off, 0),
           beta_tok_stride: Map.get(gd, :beta_tok_stride, 0),
           beta_off: Map.get(gd, :beta_off, 0),
           gate_tok_stride: Map.get(r, :gate_row_stride, 0),
           gate_off: Map.get(r, :gate_off, 0)
         }}

      {:ok, fused, c_idx}
    else
      _ -> :nomatch
    end
  end

  defp match_gd_norm_gamma_mode(gd, r) do
    cond do
      SymDim.sub(r.rows, SymDim.mul(gd.b, gd.hv)) == 0 and
        SymDim.static_eq?(r.cols, gd.dv) and
          SymDim.static_eq?(r.group_size, gd.dv) ->
        if(r.gamma_mode == :none, do: :none, else: :per_group)

      SymDim.sub(r.rows, gd.b) == 0 and
        SymDim.static_eq?(r.cols, gd.hv * gd.dv) and
          SymDim.static_eq?(r.group_size, gd.dv) ->
        r.gamma_mode

      true ->
        nil
    end
  end

  def no_intervening_touches?(ops, from_idx, to_idx, node_ids, fctx) do
    if from_idx + 1 >= to_idx do
      true
    else
      roots =
        node_ids
        |> Enum.reject(&is_nil/1)
        |> MapSet.new(fn nid -> elem(Lower.resolve_alias_chain(nid, fctx.aliases), 0) end)

      ops
      |> Enum.slice((from_idx + 1)..(to_idx - 1)//1)
      |> Enum.all?(fn mid_op ->
        mid_roots =
          (Liveness.op_defs(mid_op) ++ Liveness.op_uses(mid_op))
          |> Enum.flat_map(fn nid ->
            {root, _} = Lower.resolve_alias_chain(nid, fctx.aliases)

            case Map.get(fctx.donated_by_out, root) do
              nil -> [root]
              don_in -> [root, don_in]
            end
          end)

        not Enum.any?(mid_roots, &MapSet.member?(roots, &1))
      end)
    end
  end
end
