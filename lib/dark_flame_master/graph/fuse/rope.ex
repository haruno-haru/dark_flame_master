defmodule DarkFlameMaster.Graph.Fuse.Rope do
  @moduledoc false

  alias DarkFlameMaster.Graph.Ops, as: GraphOps
  alias DarkFlameMaster.Graph.Stage
  alias DarkFlameMaster.{SymDim, Types}

  import DarkFlameMaster.Graph.Fuse.Match

  @fast_float_types GraphOps.fast_float_types()

  @doc false
  def fuse_rope_stages(stages, nodes, output_ids, elim) do
    consumers = Stage.count_stage_consumers(stages)

    case find_rope_match(stages, nodes, output_ids, consumers) do
      nil ->
        {stages, elim}

      %{indices: drop_indices, replace_idx: rep_idx, stage: fused, drop_temps: drop_temps} = match ->
        tail_stage = Map.get(match, :tail_stage)
        repl = if tail_stage, do: [fused, tail_stage], else: [fused]
        drop_set = MapSet.new(drop_indices)

        new_stages =
          stages
          |> Enum.with_index()
          |> Enum.flat_map(fn {stage, idx} ->
            cond do
              idx == rep_idx -> repl
              MapSet.member?(drop_set, idx) -> []
              true -> [stage]
            end
          end)

        new_elim = Enum.reduce(drop_temps, elim, &MapSet.put(&2, &1))
        fuse_rope_stages(new_stages, nodes, output_ids, new_elim)
    end
  end

  @doc false
  def fuse_rms_norm_rope_stages(stages, _output_ids, elim, target) when target != :gpu do
    {stages, elim}
  end

  def fuse_rms_norm_rope_stages(stages, output_ids, elim, :gpu) do
    consumers = Stage.count_stage_consumers(stages)
    indexed = Enum.with_index(stages)

    match =
      Enum.find_value(indexed, fn
        {{:rope, %{mode: :half_split} = rp}, rp_idx} ->
          if Map.get(rp, :norm_denom) == nil and
               rp.input != rp.cos and rp.input != rp.sin and
               rp.input != Map.get(rp, :scatter_target) and
               rp.input not in Map.get(rp, :scatter_dyn_start_ids, []) and
               SymDim.static_int?(rp.half) and rp.half >= 8 and rp.half <= 128 and
               not MapSet.member?(output_ids, rp.input) and
               Map.get(consumers, rp.input, 0) == 1 do
            case find_stage_producing_any(indexed, rp.input) do
              {{:rms_norm, rn}, rn_idx}
              when rn_idx < rp_idx and rn.out_node == rp.input and rn.type == rp.type ->
                if Map.get(rn, :input_type, rn.type) == rn.type and
                     Map.get(rn, :gamma_type, rn.type) == rn.type and
                     Map.get(rn, :gamma_shift, 0.0) == 0.0 and
                     SymDim.static_eq?(rn.cols, 2 * rp.half) and
                     (rn.rows == rp.rows or SymDim.static_eq?(rn.rows, rp.rows)) do
                  fused_map =
                    rp
                    |> Map.put(:input, rn.input)
                    |> Map.put(:norm_denom, rn.denom)
                    |> Map.put(:norm_eps, rn.eps)
                    |> Map.put(:norm_cast_before_gamma?, Map.get(rn, :cast_before_gamma?, false))
                    |> then(fn m ->
                      if rn.gamma != nil, do: Map.put(m, :norm_gamma, rn.gamma), else: m
                    end)

                  %{
                    drop_idx: rn_idx,
                    replace_idx: rp_idx,
                    stage: {:rope, fused_map},
                    drop_temp: rn.out_node
                  }
                end

              _ ->
                nil
            end
          end

        _ ->
          nil
      end)

    case match do
      nil ->
        {stages, elim}

      %{drop_idx: drop_idx, replace_idx: rep_idx, stage: fused, drop_temp: drop_temp} ->
        new_stages =
          stages
          |> Enum.with_index()
          |> Enum.flat_map(fn {stage, idx} ->
            cond do
              idx == rep_idx -> [fused]
              idx == drop_idx -> []
              true -> [stage]
            end
          end)

        fuse_rms_norm_rope_stages(new_stages, output_ids, MapSet.put(elim, drop_temp), :gpu)
    end
  end

  @doc false
  def fuse_rope_put_slice_stages(stages, _output_ids, elim, target) when target != :gpu do
    {stages, elim}
  end

  def fuse_rope_put_slice_stages(stages, output_ids, elim, :gpu) do
    consumers = Stage.count_stage_consumers(stages)
    indexed = Enum.with_index(stages)

    match =
      Enum.find_value(indexed, fn
        {{:put_slice, ps}, ps_idx} ->
          if not MapSet.member?(output_ids, ps.slice) and
               Map.get(consumers, ps.slice, 0) == 1 and
               contiguous_inner_put_slice?(ps) do
            case find_stage_producing_any(indexed, ps.slice) do
              {{:rope, %{mode: :half_split, norm_denom: nd} = rp}, rp_idx}
              when nd != nil and rp_idx < ps_idx and rp.out_node == ps.slice and
                     rp.type == ps.type and rp.out_shape == ps.slice_shape ->
                if Map.get(rp, :scatter_target) == nil do
                  fused_map =
                    rp
                    |> Map.put(:id, ps.id)
                    |> Map.put(:out_node, ps.out_node)
                    |> Map.put(:out_shape, ps.out_shape)
                    |> Map.put(:size, ps.size)
                    |> Map.put(:scatter_target, ps.target)
                    |> Map.put(:scatter_starts, ps.starts)
                    |> Map.put(:scatter_dyn_start_ids, ps.dyn_start_ids)
                    |> Map.put(:scatter_dyn_start_types, ps.dyn_start_types)
                    |> Map.put(:scatter_slice_shape, ps.slice_shape)

                  %{
                    drop_idx: rp_idx,
                    replace_idx: ps_idx,
                    stage: {:rope, fused_map},
                    drop_temp: rp.out_node
                  }
                end

              _ ->
                nil
            end
          end

        _ ->
          nil
      end)

    case match do
      nil ->
        {stages, elim}

      %{drop_idx: drop_idx, replace_idx: rep_idx, stage: fused, drop_temp: drop_temp} ->
        new_stages =
          stages
          |> Enum.with_index()
          |> Enum.flat_map(fn {stage, idx} ->
            cond do
              idx == rep_idx -> [fused]
              idx == drop_idx -> []
              true -> [stage]
            end
          end)

        fuse_rope_put_slice_stages(new_stages, output_ids, MapSet.put(elim, drop_temp), :gpu)
    end
  end

  @doc false
  def fuse_qkv_post_stages(stages, _output_ids, elim, target) when target != :gpu do
    {stages, elim}
  end

  def fuse_qkv_post_stages(stages, output_ids, elim, :gpu) do
    indexed = Enum.with_index(stages)
    consumers = Stage.count_stage_consumers(stages)

    match =
      Enum.find_value(indexed, fn
        {{:rope, %{mode: :half_split, scatter_target: kt} = kr}, k_idx} when kt != nil ->
          match_qkv_post_candidate(
            indexed,
            consumers,
            output_ids,
            %{
              kr: kr,
              k_indices: [k_idx],
              k_out: kr.out_node,
              k_target: kt,
              k_slice_id: nil,
              kv_out_shape: kr.out_shape,
              kv_size: kr.size,
              scatter_starts: kr.scatter_starts,
              scatter_dyn_start_ids: kr.scatter_dyn_start_ids,
              scatter_dyn_start_types: kr.scatter_dyn_start_types,
              scatter_slice_shape: kr.scatter_slice_shape
            }
          )

        {{:put_slice, kp}, kp_idx} ->
          if contiguous_inner_put_slice?(kp) do
            case find_stage_producing_any(indexed, kp.slice) do
              {{:rope, %{mode: :half_split} = kr}, kr_idx}
              when kr_idx < kp_idx and kr.out_node == kp.slice and kr.type == kp.type and
                     kr.out_shape == kp.slice_shape ->
                if Map.get(kr, :scatter_target) == nil and
                     SymDim.static_int?(kr.half) and kr.half >= 8 and kr.half <= 128 do
                  match_qkv_post_candidate(
                    indexed,
                    consumers,
                    output_ids,
                    %{
                      kr: kr,
                      k_indices: [kr_idx, kp_idx],
                      k_out: kp.out_node,
                      k_target: kp.target,
                      k_slice_id: kp.slice,
                      kv_out_shape: kp.out_shape,
                      kv_size: kp.size,
                      scatter_starts: kp.starts,
                      scatter_dyn_start_ids: kp.dyn_start_ids,
                      scatter_dyn_start_types: kp.dyn_start_types,
                      scatter_slice_shape: kp.slice_shape
                    }
                  )
                end

              _ ->
                nil
            end
          end

        _ ->
          nil
      end)

    case match do
      nil ->
        {stages, elim}

      %{
        replace_idx: rep_idx,
        drop_set: drop_set,
        replacement: replacement,
        drop_temps: drop_temps
      } ->
        new_stages =
          stages
          |> Enum.with_index()
          |> Enum.flat_map(fn {stage, idx} ->
            cond do
              idx == rep_idx -> replacement
              MapSet.member?(drop_set, idx) -> []
              true -> [stage]
            end
          end)

        new_elim = Enum.reduce(drop_temps, elim, &MapSet.put(&2, &1))
        fuse_qkv_post_stages(new_stages, output_ids, new_elim, :gpu)
    end
  end

  defp match_qkv_post_candidate(indexed, consumers, output_ids, k_info) do
    %{
      kr: kr,
      k_indices: k_indices,
      k_out: k_out,
      k_target: kt,
      k_slice_id: k_slice_id,
      kv_out_shape: kv_out_shape,
      kv_size: kv_size,
      scatter_starts: scatter_starts,
      scatter_dyn_start_ids: scatter_dyn_start_ids,
      scatter_dyn_start_types: scatter_dyn_start_types,
      scatter_slice_shape: scatter_slice_shape
    } = k_info

    v_match =
      Enum.find(indexed, fn
        {{:put_slice, vp}, v_idx} ->
          v_idx not in k_indices and
            contiguous_inner_put_slice?(vp) and
            vp.type == kr.type and
            vp.out_shape == kv_out_shape and
            vp.slice_shape == scatter_slice_shape and
            vp.starts == scatter_starts and
            vp.dyn_start_ids == scatter_dyn_start_ids and
            vp.dyn_start_types == scatter_dyn_start_types and
            vp.target != kt

        _ ->
          false
      end)

    with {{:put_slice, vp}, v_idx} <- v_match,
         {{:rope, qr}, q_idx} <-
           Enum.find(indexed, fn
             {{:rope, %{mode: :half_split} = qr}, q_idx} ->
               q_idx not in k_indices and q_idx != v_idx and
                 Map.get(qr, :scatter_target) == nil and
                 qr.type == kr.type and
                 qr.half == kr.half and
                 length(qr.outer_dims) == length(kr.outer_dims) and
                 qr.cos == kr.cos and
                 qr.sin == kr.sin and
                 qr.cs_full? == kr.cs_full? and
                 qr.cos_shape == kr.cos_shape and
                 qr.cos_axes == kr.cos_axes and
                 qr.sin_shape == kr.sin_shape and
                 qr.sin_axes == kr.sin_axes

             _ ->
               false
           end) do
      core_indices = [q_idx, v_idx | k_indices]
      row_dim = 2 * qr.half

      all_zero_starts? =
        scatter_dyn_start_ids == [] and Enum.all?(scatter_starts, &(&1 == {:static, 0}))

      slice_elem_size = Types.shape_size(scatter_slice_shape)

      k_extra? =
        k_slice_id != nil and
          (Map.get(consumers, k_slice_id, 0) > 1 or MapSet.member?(output_ids, k_slice_id))

      {k_slice_out, k_post_aliases, k_drop_temps} =
        cond do
          k_slice_id == nil ->
            {nil, [], []}

          not k_extra? ->
            {nil, [], [k_slice_id]}

          all_zero_starts? and not MapSet.member?(output_ids, k_slice_id) ->
            va =
              {:view_alias,
               %{
                 id: 0,
                 out_node: k_slice_id,
                 src: k_out,
                 shape: scatter_slice_shape,
                 type: kr.type,
                 size: slice_elem_size,
                 elem_offset: 0
               }}

            {nil, [va], [k_slice_id]}

          true ->
            {k_slice_id, [], []}
        end

      v_extra? =
        Map.get(consumers, vp.slice, 0) > 1 or MapSet.member?(output_ids, vp.slice)

      q_sl =
        trace_qkv_last_axis_slice(
          indexed,
          consumers,
          output_ids,
          qr.input,
          row_dim,
          qr.rows,
          false
        )

      k_sl =
        trace_qkv_last_axis_slice(
          indexed,
          consumers,
          output_ids,
          kr.input,
          row_dim,
          kr.rows,
          false
        )

      v_sl =
        trace_qkv_last_axis_slice(
          indexed,
          consumers,
          output_ids,
          vp.slice,
          row_dim,
          kr.rows,
          v_extra?
        )

      {v_input, v_stride, v_off, v_heads, v_sl_indices, v_slice_out, v_post_aliases, v_drop_temps} =
        case v_sl do
          {:ok, vs} ->
            cond do
              not v_extra? ->
                {vs.input, vs.stride, vs.off, vs.heads, vs.drop_indices, nil, [], vs.drop_temps}

              all_zero_starts? and not MapSet.member?(output_ids, vp.slice) ->
                va =
                  {:view_alias,
                   %{
                     id: 0,
                     out_node: vp.slice,
                     src: vp.out_node,
                     shape: scatter_slice_shape,
                     type: vp.type,
                     size: slice_elem_size,
                     elem_offset: 0
                   }}

                {vs.input, vs.stride, vs.off, vs.heads, vs.drop_indices, nil, [va], vs.drop_temps}

              true ->
                dt = Enum.reject(vs.drop_temps, &(&1 == vp.slice))
                {vs.input, vs.stride, vs.off, vs.heads, vs.drop_indices, vp.slice, [], dt}
            end

          :none ->
            {vp.slice, nil, nil, nil, [], nil, [], []}
        end

      {q_input, q_stride, q_off, q_heads, q_sl_indices, q_drop_temps} =
        case q_sl do
          {:ok, qs} -> {qs.input, qs.stride, qs.off, qs.heads, qs.drop_indices, qs.drop_temps}
          :none -> {qr.input, nil, nil, nil, [], []}
        end

      {k_input, k_stride, k_off, k_heads, k_sl_indices, k_sl_drop_temps} =
        case k_sl do
          {:ok, ks} -> {ks.input, ks.stride, ks.off, ks.heads, ks.drop_indices, ks.drop_temps}
          :none -> {kr.input, nil, nil, nil, [], []}
        end

      all_indices = core_indices ++ q_sl_indices ++ k_sl_indices ++ v_sl_indices
      unique_indices? = length(all_indices) == length(Enum.uniq(all_indices))

      if unique_indices? do
        all_idx_set = MapSet.new(all_indices)

        outputs =
          [qr.out_node, k_out, vp.out_node] ++
            if(k_slice_out != nil, do: [k_slice_out], else: []) ++
            if(v_slice_out != nil, do: [v_slice_out], else: [])

        fused =
          {:qkv_post,
           %{
             id: vp.id,
             type: qr.type,
             half: qr.half,
             cos: qr.cos,
             sin: qr.sin,
             cs_full?: qr.cs_full?,
             cos_shape: qr.cos_shape,
             cos_axes: qr.cos_axes,
             sin_shape: qr.sin_shape,
             sin_axes: qr.sin_axes,
             q_input: q_input,
             q_out: qr.out_node,
             q_rows: qr.rows,
             q_outer_dims: qr.outer_dims,
             q_norm_denom: Map.get(qr, :norm_denom),
             q_norm_eps: Map.get(qr, :norm_eps),
             q_norm_gamma: Map.get(qr, :norm_gamma),
             q_norm_cast_before_gamma?: Map.get(qr, :norm_cast_before_gamma?, false),
             q_slice_stride: q_stride,
             q_slice_off: q_off,
             q_slice_heads: q_heads,
             k_input: k_input,
             k_out: k_out,
             k_rows: kr.rows,
             k_outer_dims: kr.outer_dims,
             k_norm_denom: Map.get(kr, :norm_denom),
             k_norm_eps: Map.get(kr, :norm_eps),
             k_norm_gamma: Map.get(kr, :norm_gamma),
             k_norm_cast_before_gamma?: Map.get(kr, :norm_cast_before_gamma?, false),
             k_target: kt,
             k_slice_stride: k_stride,
             k_slice_off: k_off,
             k_slice_heads: k_heads,
             k_slice_out: k_slice_out,
             v_input: v_input,
             v_out: vp.out_node,
             v_target: vp.target,
             v_slice_stride: v_stride,
             v_slice_off: v_off,
             v_slice_heads: v_heads,
             v_slice_out: v_slice_out,
             kv_out_shape: kv_out_shape,
             kv_size: kv_size,
             scatter_starts: scatter_starts,
             scatter_dyn_start_ids: scatter_dyn_start_ids,
             scatter_dyn_start_types: scatter_dyn_start_types,
             scatter_slice_shape: scatter_slice_shape,
             outputs: outputs
           }}

        produced_outs =
          indexed
          |> Enum.filter(fn {_st, idx} -> MapSet.member?(all_idx_set, idx) end)
          |> Enum.flat_map(fn {st, _idx} -> Stage.stage_output_ids(st) end)
          |> MapSet.new()

        fused_inputs = Stage.stage_input_ids(fused) |> MapSet.new()
        self_dep? = not MapSet.disjoint?(fused_inputs, produced_outs)

        latest_in_prod =
          indexed
          |> Enum.reduce(-1, fn {st, idx}, acc ->
            if not MapSet.member?(all_idx_set, idx) and
                 Enum.any?(Stage.stage_output_ids(st), &MapSet.member?(fused_inputs, &1)) do
              max(acc, idx)
            else
              acc
            end
          end)

        first_ext_cons =
          indexed
          |> Enum.reduce(:infinity, fn {st, idx}, acc ->
            if not MapSet.member?(all_idx_set, idx) and
                 Enum.any?(Stage.stage_input_ids(st), &MapSet.member?(produced_outs, &1)) do
              min(acc, idx)
            else
              acc
            end
          end)

        max_idx = Enum.max(all_indices)

        place_idx =
          cond do
            first_ext_cons == :infinity or max_idx < first_ext_cons ->
              if latest_in_prod < max_idx, do: max_idx, else: nil

            true ->
              cand =
                all_indices
                |> Enum.filter(&(&1 > latest_in_prod and &1 < first_ext_cons))
                |> Enum.max(fn -> nil end)

              if cand != nil do
                kv_tgts = MapSet.new([kt, vp.target])

                reads_kv_between? =
                  Enum.any?(indexed, fn {st, idx} ->
                    idx > cand and idx < max_idx and not MapSet.member?(all_idx_set, idx) and
                      Enum.any?(Stage.stage_input_ids(st), &MapSet.member?(kv_tgts, &1))
                  end)

                if reads_kv_between?, do: nil, else: cand
              else
                nil
              end
          end

        if not self_dep? and place_idx != nil do
          drop_set = MapSet.delete(all_idx_set, place_idx)
          replacement = [fused | k_post_aliases ++ v_post_aliases]
          drop_temps = k_drop_temps ++ q_drop_temps ++ k_sl_drop_temps ++ v_drop_temps

          %{
            replace_idx: place_idx,
            drop_set: drop_set,
            replacement: replacement,
            drop_temps: drop_temps
          }
        end
      end
    else
      _ -> nil
    end
  end

  defp trace_qkv_last_axis_slice(
         indexed,
         consumers,
         output_ids,
         id,
         row_dim,
         branch_rows,
         allow_root_extra?
       ) do
    do_trace_qkv_slice(
      indexed,
      consumers,
      output_ids,
      id,
      row_dim,
      branch_rows,
      allow_root_extra?,
      []
    )
  end

  defp do_trace_qkv_slice(
         indexed,
         consumers,
         output_ids,
         id,
         row_dim,
         branch_rows,
         allow_extra?,
         va_indices
       ) do
    root_ok? =
      allow_extra? or (not MapSet.member?(output_ids, id) and Map.get(consumers, id, 0) == 1)

    if root_ok? do
      case find_stage_producing_any(indexed, id) do
        {{:view_alias, va}, va_idx} ->
          if zero_offset_view_alias?(va) do
            do_trace_qkv_slice(
              indexed,
              consumers,
              output_ids,
              va.src,
              row_dim,
              branch_rows,
              false,
              [va_idx | va_indices]
            )
          else
            :none
          end

        {{:slice, sl}, sl_idx} ->
          with true <- sl.dyn_start_ids == [],
               true <- Enum.all?(sl.strides, &SymDim.static_eq?(&1, 1)),
               rank = tuple_size(sl.input_shape),
               true <- rank >= 2,
               last_ax = rank - 1,
               true <-
                 Enum.all?(0..(last_ax - 1)//1, fn ax ->
                   Enum.at(sl.starts, ax) == {:static, 0} and
                     Enum.at(sl.lengths, ax) == elem(sl.input_shape, ax)
                 end),
               src_last = elem(sl.input_shape, last_ax),
               slice_width = elem(sl.out_shape, last_ax),
               true <-
                 SymDim.static_int?(slice_width) and slice_width > 0 and
                   rem(slice_width, row_dim) == 0,
               {:ok, off} <-
                 resolve_slice_start(Enum.at(sl.starts, last_ax), src_last, slice_width),
               true <- Types.shape_size(sl.out_shape) == SymDim.mul(branch_rows, row_dim) do
            {:ok,
             %{
               input: sl.input,
               stride: src_last,
               off: off,
               heads: div(slice_width, row_dim),
               drop_indices: [sl_idx | va_indices],
               drop_temps: [sl.out_node]
             }}
          else
            _ -> :none
          end

        _ ->
          :none
      end
    else
      :none
    end
  end

  defp contiguous_inner_put_slice?(ps) do
    out_dims = Tuple.to_list(ps.out_shape)
    slice_dims = Tuple.to_list(ps.slice_shape)
    starts = ps.starts

    if length(out_dims) >= 2 and length(out_dims) == length(slice_dims) do
      check_put_slice_inner_contig(out_dims, slice_dims, starts, :prefix)
    else
      false
    end
  end

  defp check_put_slice_inner_contig([], [], [], state), do: state == :suffix

  defp check_put_slice_inner_contig([_od | ods], [sd | sds], [_st | sts], :prefix) do
    if SymDim.static_eq?(sd, 1) do
      check_put_slice_inner_contig(ods, sds, sts, :prefix)
    else
      check_put_slice_inner_contig(ods, sds, sts, :suffix)
    end
  end

  defp check_put_slice_inner_contig([od | ods], [sd | sds], [st | sts], :suffix) do
    if sd == od and st == {:static, 0} do
      check_put_slice_inner_contig(ods, sds, sts, :suffix)
    else
      false
    end
  end

  defp find_rope_match(stages, nodes, output_ids, consumers) do
    indexed = Enum.with_index(stages)

    Enum.find_value(indexed, fn {stage, idx} ->
      case stage do
        {:concatenate, cat_st} ->
          match_rope_half_split_a(indexed, cat_st, idx, nodes, output_ids, consumers)

        {:fused_elem, out_st} ->
          match_rope_half_split_b(indexed, out_st, idx, nodes, output_ids, consumers) ||
            match_rope_interleaved(indexed, out_st, idx, nodes, output_ids, consumers)

        {:view_alias, va_st} ->
          match_rope_interleaved_view(indexed, va_st, idx, nodes, output_ids, consumers)

        _ ->
          nil
      end
    end)
  end

  defp match_half_slice(
         indexed,
         nid,
         expected_half,
         part,
         output_ids,
         consumers,
         inside_uses \\ 1
       ) do
    with true <- can_drop_node?(nid, inside_uses, output_ids, consumers),
         {{:slice, sl}, sl_idx} <- find_stage_producing_any(indexed, nid),
         true <- sl.dyn_start_ids == [],
         true <- Enum.all?(sl.strides, &(&1 == 1)),
         rank = tuple_size(sl.input_shape),
         true <- rank >= 1,
         last_ax = rank - 1,
         src_last = elem(sl.input_shape, last_ax),
         true <- src_last == SymDim.mul(2, expected_half),
         true <- elem(sl.out_shape, last_ax) == expected_half,
         true <-
           Enum.all?(0..(last_ax - 1)//1, fn ax ->
             Enum.at(sl.starts, ax) == {:static, 0} and
               Enum.at(sl.lengths, ax) == elem(sl.input_shape, ax)
           end),
         {:ok, off} <- resolve_slice_start(Enum.at(sl.starts, last_ax), src_last, expected_half),
         true <- (part == :first and off == 0) or (part == :second and off == expected_half) do
      {:ok, sl.input, sl_idx}
    else
      _ -> :error
    end
  end

  defp rope_cs_last_axis_contiguous?(cs_shape, cs_axes, last_ax) do
    case Enum.find_index(cs_axes, &(&1 == last_ax)) do
      nil ->
        true

      src_ax ->
        dim = elem(cs_shape, src_ax)
        stride = Enum.at(Types.row_major_strides(cs_shape), src_ax)
        SymDim.static_eq?(dim, 1) or SymDim.static_eq?(stride, 1)
    end
  end

  defp match_rope_bcast_arg(id, smap, dtype, last_ax, all_nodes) do
    case Map.get(smap, id) do
      %{op: :broadcast, args: [cid], axes: axes} ->
        cnode = Map.fetch!(all_nodes, cid)

        if not Map.has_key?(smap, cid) and
             cnode.op not in [:constant, :sym_constant] and
             cnode.type == dtype and
             rope_cs_last_axis_contiguous?(cnode.shape, axes, last_ax) do
          {:ok, cid, cnode.shape, axes}
        else
          :error
        end

      nil ->
        cnode = Map.fetch!(all_nodes, id)

        if cnode.op not in [:constant, :sym_constant] and cnode.type == dtype do
          {:ok, id, cnode.shape, Enum.to_list(0..(tuple_size(cnode.shape) - 1)//1)}
        else
          :error
        end

      _ ->
        :error
    end
  end

  defp match_rope_mul_pair(mul_id, smap, dtype, last_ax, all_nodes) do
    case Map.get(smap, mul_id) do
      %{op: :multiply, args: [a, b]} ->
        cond do
          not Map.has_key?(smap, a) ->
            case match_rope_bcast_arg(b, smap, dtype, last_ax, all_nodes) do
              {:ok, cid, csh, cax} -> {:ok, a, cid, csh, cax}
              :error -> :error
            end

          not Map.has_key?(smap, b) ->
            case match_rope_bcast_arg(a, smap, dtype, last_ax, all_nodes) do
              {:ok, cid, csh, cax} -> {:ok, b, cid, csh, cax}
              :error -> :error
            end

          true ->
            :error
        end

      _ ->
        :error
    end
  end

  defp match_rope_half_split_a(indexed, cat_st, cat_idx, all_nodes, output_ids, consumers) do
    rank = tuple_size(cat_st.out_shape)
    last_ax = rank - 1
    t = cat_st.type
    outer_dims = cat_st.out_shape |> Tuple.to_list() |> Enum.take(last_ax)
    rows = Enum.reduce(outer_dims, 1, &SymDim.mul(&2, &1))

    with true <- rank >= 1 and t in @fast_float_types and cat_st.axis == last_ax,
         true <- not SymDim.static_eq?(rows, 0),
         [%{id: o1_id, shape: sh1}, %{id: o2_id, shape: sh2}] <- cat_st.inputs,
         true <- sh1 == sh2 and o1_id != o2_id,
         half = elem(sh1, last_ax),
         true <- not SymDim.static_eq?(half, 0),
         true <- can_drop_node?(o1_id, 1, output_ids, consumers),
         true <- can_drop_node?(o2_id, 1, output_ids, consumers),
         {{:fused_elem, %{type: ^t} = fe1}, fe1_idx} <- find_stage_producing_any(indexed, o1_id),
         {{:fused_elem, %{type: ^t} = fe2}, fe2_idx} <- find_stage_producing_any(indexed, o2_id),
         true <-
           (fe1_idx == fe2_idx and
              Enum.sort(Stage.stage_output_ids({:fused_elem, fe1})) == Enum.sort([o1_id, o2_id])) or
             (fe1_idx != fe2_idx and
                single_output_stage?({:fused_elem, fe1}) and
                single_output_stage?({:fused_elem, fe2})),
         smap1 = Map.new(fe1.nodes, &{&1.id, &1}),
         smap2 = Map.new(fe2.nodes, &{&1.id, &1}),
         %{op: :subtract, args: [m11, m12]} <- Map.get(smap1, o1_id),
         {:ok, x1_id, cos_id, cos_shape, cos_axes} <-
           match_rope_mul_pair(m11, smap1, t, last_ax, all_nodes),
         {:ok, x2_id, sin_id, sin_shape, sin_axes} <-
           match_rope_mul_pair(m12, smap1, t, last_ax, all_nodes),
         %{op: :add, args: [m21, m22]} <- Map.get(smap2, o2_id),
         true <-
           match_rope_o2_add?(
             m21,
             m22,
             smap2,
             x1_id,
             x2_id,
             cos_id,
             cos_shape,
             cos_axes,
             sin_id,
             sin_shape,
             sin_axes,
             t,
             last_ax,
             all_nodes
           ),
         slice_uses = if(fe1_idx == fe2_idx, do: 1, else: 2),
         {:ok, x_id, sl1_idx} <-
           match_half_slice(indexed, x1_id, half, :first, output_ids, consumers, slice_uses),
         {:ok, ^x_id, sl2_idx} <-
           match_half_slice(indexed, x2_id, half, :second, output_ids, consumers, slice_uses),
         drop_temps = Enum.uniq([x1_id, x2_id, o1_id, o2_id]),
         true <- x_id not in drop_temps and cos_id not in drop_temps and sin_id not in drop_temps do
      fused =
        {:rope,
         %{
           id: cat_st.id,
           out_node: cat_st.out_node,
           input: x_id,
           cos: cos_id,
           sin: sin_id,
           mode: :half_split,
           cs_full?: false,
           cos_shape: cos_shape,
           cos_axes: cos_axes,
           sin_shape: sin_shape,
           sin_axes: sin_axes,
           outer_dims: outer_dims,
           rows: rows,
           half: half,
           out_shape: cat_st.out_shape,
           type: t,
           size: cat_st.size
         }}

      %{
        indices: Enum.uniq([sl1_idx, sl2_idx, fe1_idx, fe2_idx]),
        replace_idx: cat_idx,
        stage: fused,
        drop_temps: drop_temps
      }
    else
      _ -> nil
    end
  end

  defp match_rope_o2_add?(
         m21,
         m22,
         smap,
         x1_id,
         x2_id,
         cos_id,
         cos_shape,
         cos_axes,
         sin_id,
         sin_shape,
         sin_axes,
         t,
         last_ax,
         all_nodes
       ) do
    check = fn a, b ->
      with {:ok, ^x2_id, ^cos_id, ^cos_shape, ^cos_axes} <-
             match_rope_mul_pair(a, smap, t, last_ax, all_nodes),
           {:ok, ^x1_id, ^sin_id, ^sin_shape, ^sin_axes} <-
             match_rope_mul_pair(b, smap, t, last_ax, all_nodes) do
        true
      else
        _ -> false
      end
    end

    check.(m21, m22) or check.(m22, m21)
  end

  defp match_rope_half_split_b(indexed, out_st, out_idx, all_nodes, output_ids, consumers) do
    t = out_st.type

    with true <- t in @fast_float_types and single_output_stage?({:fused_elem, out_st}),
         smap = Map.new(out_st.nodes, &{&1.id, &1}),
         add_id = unwrap_trailing_reshapes(out_st.out_node, smap, out_st.size),
         %{op: :add, args: [a, b], shape: add_shape, type: ^t} <- Map.get(smap, add_id),
         rank = tuple_size(add_shape),
         true <- rank >= 1,
         last_ax = rank - 1,
         outer_dims = add_shape |> Tuple.to_list() |> Enum.take(last_ax),
         rows = Enum.reduce(outer_dims, 1, &SymDim.mul(&2, &1)),
         true <- not SymDim.static_eq?(rows, 0),
         {:ok, p1_x, p1_c, p1_csh, p1_cax} <-
           match_rope_mul_pair(a, smap, t, last_ax, all_nodes),
         {:ok, p2_x, p2_c, p2_csh, p2_cax} <-
           match_rope_mul_pair(b, smap, t, last_ax, all_nodes),
         {:ok, x_id, cos_id, cos_shape, cos_axes, sin_id, sin_shape, sin_axes, half, drop_idxs,
          drop_temps} <-
           try_rope_b_order(
             indexed,
             p1_x,
             p1_c,
             p1_csh,
             p1_cax,
             p2_x,
             p2_c,
             p2_csh,
             p2_cax,
             last_ax,
             t,
             output_ids,
             consumers
           ) ||
             try_rope_b_order(
               indexed,
               p2_x,
               p2_c,
               p2_csh,
               p2_cax,
               p1_x,
               p1_c,
               p1_csh,
               p1_cax,
               last_ax,
               t,
               output_ids,
               consumers
             ) do
      emit_alias? = add_id != out_st.out_node and not MapSet.member?(output_ids, out_st.out_node)
      rope_out_node = if emit_alias?, do: add_id, else: out_st.out_node
      rope_out_shape = if emit_alias?, do: add_shape, else: out_st.shape

      fused =
        {:rope,
         %{
           id: out_st.id,
           out_node: rope_out_node,
           input: x_id,
           cos: cos_id,
           sin: sin_id,
           mode: :half_split,
           cs_full?: true,
           cos_shape: cos_shape,
           cos_axes: cos_axes,
           sin_shape: sin_shape,
           sin_axes: sin_axes,
           outer_dims: outer_dims,
           rows: rows,
           half: half,
           out_shape: rope_out_shape,
           type: t,
           size: out_st.size
         }}

      tail_stage =
        if emit_alias? do
          {:view_alias,
           %{
             id: out_st.id,
             out_node: out_st.out_node,
             src: add_id,
             shape: out_st.shape,
             type: t,
             size: out_st.size
           }}
        else
          nil
        end

      extra_drops = if emit_alias?, do: [out_st.out_node], else: []

      %{
        indices: Enum.uniq(drop_idxs),
        replace_idx: out_idx,
        stage: fused,
        tail_stage: tail_stage,
        drop_temps: Enum.uniq(extra_drops ++ drop_temps)
      }
    else
      _ -> nil
    end
  end

  defp try_rope_b_order(
         indexed,
         x_id,
         cos_id,
         cos_shape,
         cos_axes,
         rot_id,
         sin_id,
         sin_shape,
         sin_axes,
         last_ax,
         t,
         output_ids,
         consumers
       ) do
    with true <- can_drop_node?(rot_id, 1, output_ids, consumers),
         {{:concatenate,
           %{
             axis: ^last_ax,
             type: ^t,
             inputs: [%{id: neg_x2_id, shape: sh1}, %{id: x1_id, shape: sh2}]
           }}, cat_idx} <- find_stage_producing_any(indexed, rot_id),
         true <- sh1 == sh2,
         half = elem(sh1, last_ax),
         true <- not SymDim.static_eq?(half, 0),
         true <- can_drop_node?(neg_x2_id, 1, output_ids, consumers),
         {{:fused_elem, %{type: ^t, nodes: [%{op: :negate, args: [x2_id]}]} = neg_st} = neg_stage,
          neg_idx} <- find_stage_producing_any(indexed, neg_x2_id),
         true <- single_output_stage?(neg_stage),
         {:ok, ^x_id, sl1_idx} <-
           match_half_slice(indexed, x1_id, half, :first, output_ids, consumers),
         {:ok, ^x_id, sl2_idx} <-
           match_half_slice(indexed, x2_id, half, :second, output_ids, consumers),
         drop_temps = [x1_id, x2_id, neg_st.out_node, rot_id],
         true <- x_id not in drop_temps and cos_id not in drop_temps and sin_id not in drop_temps do
      {:ok, x_id, cos_id, cos_shape, cos_axes, sin_id, sin_shape, sin_axes, half,
       [sl1_idx, sl2_idx, neg_idx, cat_idx], drop_temps}
    else
      _ -> nil
    end
  end

  defp match_rope_interleaved_view(indexed, va_st, out_idx, all_nodes, output_ids, consumers) do
    if zero_offset_view_alias?(va_st) do
      match_rope_interleaved_core(
        indexed,
        va_st.id,
        va_st.out_node,
        va_st.src,
        va_st.shape,
        va_st.type,
        va_st.size,
        out_idx,
        all_nodes,
        output_ids,
        consumers,
        true
      )
    else
      nil
    end
  end

  defp match_rope_interleaved(indexed, out_st, out_idx, all_nodes, output_ids, consumers) do
    if not single_output_stage?({:fused_elem, out_st}) do
      nil
    else
      cond do
        Enum.all?(out_st.nodes, &(&1.op in [:reshape, :squeeze])) and
            match?([_], out_st.inputs) ->
          [cat_id] = out_st.inputs

          expanded? =
            case out_st.nodes do
              [%{op: :reshape, args: [^cat_id]} = rn] -> Map.get(rn, :composed_view?, false)
              _ -> true
            end

          match_rope_interleaved_core(
            indexed,
            out_st.id,
            out_st.out_node,
            cat_id,
            out_st.shape,
            out_st.type,
            out_st.size,
            out_idx,
            all_nodes,
            output_ids,
            consumers,
            expanded?
          )

        true ->
          smap = Map.new(out_st.nodes, &{&1.id, &1})

          Enum.find_value(out_st.nodes, fn
            %{op: op, id: cut_id, args: [cat_id], shape: cut_shape, type: cut_type}
            when op in [:reshape, :squeeze] ->
              if not Map.has_key?(smap, cat_id) do
                with %{} = m <-
                       match_rope_interleaved_core(
                         indexed,
                         out_st.id,
                         cut_id,
                         cat_id,
                         cut_shape,
                         cut_type,
                         Types.shape_size(cut_shape),
                         out_idx,
                         all_nodes,
                         output_ids,
                         consumers,
                         true
                       ),
                     {:ok, tail_stage} <-
                       split_fused_elem_stage(out_st, cut_id, m.drop_temps, all_nodes) do
                  if tail_stage, do: Map.put(m, :tail_stage, tail_stage), else: m
                else
                  _ -> nil
                end
              else
                nil
              end

            _ ->
              nil
          end)
      end
    end
  end

  defp match_rope_interleaved_core(
         indexed,
         stage_id,
         out_node,
         cat_id,
         out_shape,
         t,
         out_size,
         out_idx,
         all_nodes,
         output_ids,
         consumers,
         expanded?
       ) do
    with true <- t in @fast_float_types,
         true <- not expanded? or t == {:f, 32},
         true <- can_drop_node?(cat_id, 1, output_ids, consumers),
         {{:concatenate,
           %{
             axis: cat_axis,
             type: ^t,
             inputs: [%{id: oe_r, shape: sh1}, %{id: oo_r, shape: sh2}]
           }}, cat_idx} <- find_stage_producing_any(indexed, cat_id),
         rope_rank = tuple_size(sh1) - 1,
         true <- rope_rank >= 1 and cat_axis == rope_rank,
         true <- sh1 == sh2 and oe_r != oo_r,
         true <- elem(sh1, rope_rank) == 1,
         last_ax = rope_rank - 1,
         outer_dims = sh1 |> Tuple.to_list() |> Enum.take(last_ax),
         rows = Enum.reduce(outer_dims, 1, &SymDim.mul(&2, &1)),
         true <- not SymDim.static_eq?(rows, 0),
         half = elem(sh1, last_ax),
         true <- not SymDim.static_eq?(half, 0),
         rope_shape = List.to_tuple(outer_dims ++ [SymDim.mul(2, half)]),
         true <- Types.shape_size(rope_shape) == out_size,
         true <- out_shape == rope_shape or t == {:f, 32},
         expected_half_shape = List.to_tuple(outer_dims ++ [half]),
         expected_stack_in_shape = List.to_tuple(outer_dims ++ [half, 1]),
         expected_pair_shape = List.to_tuple(outer_dims ++ [half, 2]),
         true <- sh1 == expected_stack_in_shape,
         true <- can_drop_node?(oe_r, 1, output_ids, consumers),
         true <- can_drop_node?(oo_r, 1, output_ids, consumers),
         {{:fused_elem, %{type: ^t} = fe1}, fe1_idx} <- find_stage_producing_any(indexed, oe_r),
         {{:fused_elem, %{type: ^t} = fe2}, fe2_idx} <- find_stage_producing_any(indexed, oo_r),
         true <-
           (fe1_idx == fe2_idx and
              Enum.sort(Stage.stage_output_ids({:fused_elem, fe1})) == Enum.sort([oe_r, oo_r])) or
             (fe1_idx != fe2_idx and
                single_output_stage?({:fused_elem, fe1}) and
                single_output_stage?({:fused_elem, fe2})),
         smap1 = Map.new(fe1.nodes, &{&1.id, &1}),
         smap2 = Map.new(fe2.nodes, &{&1.id, &1}),
         %{op: :reshape, args: [oe_id]} <- Map.get(smap1, oe_r),
         %{op: :reshape, args: [oo_id]} <- Map.get(smap2, oo_r),
         true <- Map.fetch!(all_nodes, oe_id).shape == expected_half_shape,
         true <- Map.fetch!(all_nodes, oo_id).shape == expected_half_shape,
         %{op: :subtract, args: [m11, m12]} <- Map.get(smap1, oe_id),
         {:ok, xe_id, cos_id, cos_shape, cos_axes} <-
           match_rope_mul_pair(m11, smap1, t, last_ax, all_nodes),
         {:ok, xo_id, sin_id, sin_shape, sin_axes} <-
           match_rope_mul_pair(m12, smap1, t, last_ax, all_nodes),
         true <- Map.fetch!(all_nodes, xe_id).shape == expected_half_shape,
         true <- Map.fetch!(all_nodes, xo_id).shape == expected_half_shape,
         %{op: :add, args: [m21, m22]} <- Map.get(smap2, oo_id),
         true <-
           match_rope_o2_add?(
             m21,
             m22,
             smap2,
             xe_id,
             xo_id,
             cos_id,
             cos_shape,
             cos_axes,
             sin_id,
             sin_shape,
             sin_axes,
             t,
             last_ax,
             all_nodes
           ),
         slice_uses = if(fe1_idx == fe2_idx, do: 1, else: 2),
         {:ok, xr_id, xe_idxs, xe_temps} <-
           match_interleaved_pair_slice(
             indexed,
             xe_id,
             rope_rank,
             0,
             expected_pair_shape,
             expected_stack_in_shape,
             output_ids,
             consumers,
             slice_uses
           ),
         {:ok, ^xr_id, xo_idxs, xo_temps} <-
           match_interleaved_pair_slice(
             indexed,
             xo_id,
             rope_rank,
             1,
             expected_pair_shape,
             expected_stack_in_shape,
             output_ids,
             consumers,
             slice_uses
           ),
         true <- can_drop_node?(xr_id, 2, output_ids, consumers),
         {{:view_alias, %{src: x_id} = xr_va}, xr_idx} <- find_stage_producing_any(indexed, xr_id),
         true <- zero_offset_view_alias?(xr_va),
         x_node = Map.fetch!(all_nodes, x_id),
         true <- x_node.shape == rope_shape,
         drop_temps = Enum.uniq([xr_id | xe_temps ++ xo_temps ++ [oe_r, oo_r, cat_id]]),
         true <- x_id not in drop_temps and cos_id not in drop_temps and sin_id not in drop_temps do
      fused =
        {:rope,
         %{
           id: stage_id,
           out_node: out_node,
           input: x_id,
           cos: cos_id,
           sin: sin_id,
           mode: :interleaved,
           cs_full?: false,
           cos_shape: cos_shape,
           cos_axes: cos_axes,
           sin_shape: sin_shape,
           sin_axes: sin_axes,
           outer_dims: outer_dims,
           rows: rows,
           half: half,
           out_shape: out_shape,
           type: t,
           size: out_size
         }}

      %{
        indices: Enum.uniq([xr_idx | xe_idxs ++ xo_idxs ++ [fe1_idx, fe2_idx, cat_idx]]),
        replace_idx: out_idx,
        stage: fused,
        drop_temps: drop_temps
      }
    else
      _ -> nil
    end
  end

  defp match_interleaved_pair_slice(
         indexed,
         nid,
         rank,
         which,
         expected_pair_shape,
         expected_out_shape,
         output_ids,
         consumers,
         inside_uses
       ) do
    with true <- can_drop_node?(nid, inside_uses, output_ids, consumers),
         {{:view_alias, %{src: sl_out} = va}, va_idx} <- find_stage_producing_any(indexed, nid),
         true <- zero_offset_view_alias?(va),
         true <- can_drop_node?(sl_out, 1, output_ids, consumers),
         {{:slice, sl}, sl_idx} <- find_stage_producing_any(indexed, sl_out),
         true <- sl.dyn_start_ids == [],
         true <- Enum.all?(sl.strides, &(&1 == 1)),
         true <- sl.input_shape == expected_pair_shape,
         true <- sl.out_shape == expected_out_shape,
         true <-
           Enum.all?(0..(rank - 1)//1, fn ax ->
             Enum.at(sl.starts, ax) == {:static, 0} and
               Enum.at(sl.lengths, ax) == elem(sl.input_shape, ax)
           end),
         {:ok, ^which} <- resolve_slice_start(Enum.at(sl.starts, rank), 2, 1) do
      {:ok, sl.input, [sl_idx, va_idx], [sl_out, nid]}
    else
      _ -> :error
    end
  end
end
