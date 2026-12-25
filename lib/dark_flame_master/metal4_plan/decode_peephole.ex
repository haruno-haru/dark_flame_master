defmodule DarkFlameMaster.Metal4Plan.DecodePeephole do
  @moduledoc false

  import DarkFlameMaster.Metal4Plan.ABI

  alias DarkFlameMaster.Metal4Plan.{Lower, Peephole}
  alias DarkFlameMaster.SymDim

  ## Fused W4 g64 SwiGLU GEMV + Independent Narrow Sibling GEMV (Shared Input)

  def fuse_swiglu_aux_ops(ops, input_slots, output_primary, aliases, donated_by_out) do
    has_sw? = Enum.any?(ops, &match?({:qmm_fused, %{mode: :swiglu}}, &1))
    has_qmm? = Enum.any?(ops, &match?({:qmm, _}, &1))

    if not (has_sw? and has_qmm?) do
      ops
    else
      fctx = Peephole.build_fuse_ctx(ops, input_slots, output_primary, aliases, donated_by_out)
      indexed = Enum.with_index(ops)

      aux_cands =
        for {{:qmm, q}, j} <- indexed, eligible_swiglu_aux?(q, fctx) do
          {j, q}
        end

      if aux_cands == [] do
        ops
      else
        {rewritten_rev, dropped} =
          Enum.reduce(indexed, {[], MapSet.new()}, fn
            {{:qmm_fused, %{mode: :swiglu} = sw} = op, i}, {acc, drop} ->
              case match_swiglu_aux(sw, i, ops, aux_cands, drop, fctx) do
                {:ok, fused, j} -> {[fused | acc], MapSet.put(drop, j)}
                :nomatch -> {[op | acc], drop}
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
  end

  defp eligible_swiglu_aux?(q, fctx) do
    q.type in [{:bf, 16}, {:f, 16}] and
      q.bits == 4 and
      q.group_size == 64 and
      is_nil(q.res_id) and
      SymDim.static_eq?(q.m, 1) and
      SymDim.static_int?(q.n) and q.n >= 1 and q.n <= 16 and
      SymDim.static_int?(q.k) and q.k >= 64 and rem(q.k, 64) == 0 and
      Peephole.aligned8_static?(q.x_id, fctx.aliases) and
      Peephole.aligned16_static?(q.w_id, fctx.aliases) and
      not Map.has_key?(fctx.aliases, q.out_id)
  end

  defp match_swiglu_aux(sw, i, ops, aux_cands, drop, fctx) do
    if sw.type in [{:bf, 16}, {:f, 16}] and
         SymDim.static_int?(sw.n) and sw.n > 0 and
         SymDim.static_int?(sw.k) and sw.k >= 64 and rem(sw.k, 64) == 0 and
         Peephole.aligned8_static?(sw.x_id, fctx.aliases) and
         Peephole.aligned16_static?(sw.w_id, fctx.aliases) and
         not Map.has_key?(fctx.aliases, sw.out_id) do
      Enum.find_value(aux_cands, :nomatch, fn {j, aux} ->
        if j != i and not MapSet.member?(drop, j) do
          match_swiglu_aux_pair(sw, i, aux, j, ops, fctx)
        else
          nil
        end
      end)
    else
      :nomatch
    end
  end

  defp match_swiglu_aux_pair(sw, i, aux, j, ops, fctx) do
    {sw_x_root, sw_x_off} = Lower.resolve_alias_chain(sw.x_id, fctx.aliases)
    {aux_x_root, aux_x_off} = Lower.resolve_alias_chain(aux.x_id, fctx.aliases)
    {sw_out_root, _} = Lower.resolve_alias_chain(sw.out_id, fctx.aliases)
    {aux_out_root, _} = Lower.resolve_alias_chain(aux.out_id, fctx.aliases)
    don_sw = Map.get(fctx.donated_by_out, sw_out_root)
    don_aux = Map.get(fctx.donated_by_out, aux_out_root)

    sw_reads = Enum.reject([sw.x_id, sw.w_id, sw.s_id, sw.b_id], &is_nil/1)
    aux_reads = Enum.reject([aux.x_id, aux.w_id, aux.s_id, aux.b_id], &is_nil/1)
    all_reads = sw_reads ++ aux_reads

    sw_read_roots =
      MapSet.new(sw_reads, fn nid -> elem(Lower.resolve_alias_chain(nid, fctx.aliases), 0) end)

    aux_read_roots =
      MapSet.new(aux_reads, fn nid -> elem(Lower.resolve_alias_chain(nid, fctx.aliases), 0) end)

    {lo, hi} = if i < j, do: {i, j}, else: {j, i}

    with true <- aux.type == sw.type and aux.k == sw.k,
         true <- aux_x_root == sw_x_root and SymDim.sub(aux_x_off, sw_x_off) == 0,
         true <- (sw.n + aux.n) * 128 <= max_u32(),
         true <- sw_out_root != aux_out_root,
         true <- is_nil(don_sw) or don_sw != don_aux,
         true <- not MapSet.member?(aux_read_roots, sw_out_root),
         true <- not MapSet.member?(sw_read_roots, aux_out_root),
         true <- not Peephole.donation_conflicts?(sw.out_id, all_reads, fctx),
         true <- not Peephole.donation_conflicts?(aux.out_id, all_reads, fctx),
         true <- Peephole.no_intervening_writes?(ops, lo, hi, aux_reads, fctx),
         true <- Peephole.no_intervening_touches?(ops, lo, hi, [aux.out_id, don_aux], fctx) do
      fused =
        {:qmm_swiglu_aux,
         %{
           type: sw.type,
           x_id: sw.x_id,
           w_main_id: sw.w_id,
           s_main_id: sw.s_id,
           b_main_id: sw.b_id,
           w_aux_id: aux.w_id,
           s_aux_id: aux.s_id,
           b_aux_id: aux.b_id,
           out_id: sw.out_id,
           aux_out_id: aux.out_id,
           n_main: sw.n,
           n_aux: aux.n,
           k: sw.k,
           w_rows: sw.w_rows,
           gate_off: sw.gate_off,
           up_off: sw.up_off,
           silu_on_up?: sw.silu_on_up?,
           main_has_bias?: sw.has_bias?,
           aux_has_bias?: aux.has_bias?
         }}

      {:ok, fused, j}
    else
      _ -> nil
    end
  end
end
