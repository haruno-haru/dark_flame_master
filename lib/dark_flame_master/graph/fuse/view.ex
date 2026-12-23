defmodule DarkFlameMaster.Graph.Fuse.View do
  @moduledoc false

  alias DarkFlameMaster.{SymDim, Types}

  @doc false
  def elide_view_stages(stages, nodes, temp_buffers, outputs) do
    output_ids = MapSet.new(outputs, & &1.node_id)

    {new_stages, eliminated} =
      Enum.map_reduce(stages, MapSet.new(), fn
        {:fused_elem, st} = stage, elim ->
          case pure_view_source(st, nodes, output_ids) do
            {:ok, src_id} ->
              alias_stage =
                {:view_alias,
                 %{
                   id: st.id,
                   out_node: st.out_node,
                   src: src_id,
                   shape: st.shape,
                   type: st.type,
                   size: st.size
                 }}

              {alias_stage, MapSet.put(elim, st.out_node)}

            :error ->
              {stage, elim}
          end

        stage, elim ->
          {stage, elim}
      end)

    remaining_temps =
      Enum.reject(temp_buffers, fn tmp -> MapSet.member?(eliminated, tmp.node_id) end)

    {new_stages, remaining_temps}
  end

  defp pure_view_source(st, nodes, output_ids) do
    if MapSet.member?(output_ids, st.out_node) or st.nodes == [] do
      :error
    else
      if Enum.all?(st.nodes, &(&1.op in [:reshape, :squeeze])) do
        case st.inputs do
          [src_id] ->
            src = Map.fetch!(nodes, src_id)

            if src.type == st.type and Types.shape_size(src.shape) == st.size do
              {:ok, src_id}
            else
              :error
            end

          _ ->
            :error
        end
      else
        :error
      end
    end
  end

  @doc false
  def elide_contiguous_slice_views(stages, _nodes, temp_buffers, outputs, target) do
    output_ids = MapSet.new(outputs, & &1.node_id)

    {new_stages, eliminated} =
      Enum.map_reduce(stages, MapSet.new(), fn
        {:slice, st} = stage, elim ->
          case contiguous_slice_offset(st, output_ids, target) do
            {:ok, elem_offset} ->
              alias_stage =
                {:view_alias,
                 %{
                   id: st.id,
                   out_node: st.out_node,
                   src: st.input,
                   elem_offset: elem_offset,
                   shape: st.out_shape,
                   type: st.type,
                   size: st.size
                 }}

              {alias_stage, MapSet.put(elim, st.out_node)}

            :error ->
              {stage, elim}
          end

        stage, elim ->
          {stage, elim}
      end)

    remaining_temps =
      Enum.reject(temp_buffers, fn tmp -> MapSet.member?(eliminated, tmp.node_id) end)

    {new_stages, remaining_temps}
  end

  defp contiguous_slice_offset(st, output_ids, target) do
    cond do
      MapSet.member?(output_ids, st.out_node) ->
        :error

      st.dyn_start_ids != [] ->
        :error

      not Enum.all?(st.strides, &(&1 == 1)) ->
        :error

      SymDim.static_eq?(st.size, 0) ->
        :error

      true ->
        in_dims = Tuple.to_list(st.input_shape)

        with {:ok, starts} <- normalize_static_slice_starts(st.starts, in_dims, st.lengths),
             {:ok, elem_offset} <-
               check_contiguous_slice_axes(in_dims, starts, st.lengths, :prefix, nil),
             true <- gpu_view_offset_aligned?(target, elem_offset, st.type) do
          {:ok, elem_offset}
        else
          _ -> :error
        end
    end
  end

  defp gpu_view_offset_aligned?(:gpu, elem_offset, type) do
    SymDim.static_eq?(elem_offset, 0) or
      (is_integer(elem_offset) and rem(elem_offset * Types.byte_width(type), 32) == 0)
  end

  defp gpu_view_offset_aligned?(_target, _elem_offset, _type), do: true

  defp normalize_static_slice_starts(starts, in_dims, lengths) do
    Enum.zip([starts, in_dims, lengths])
    |> Enum.reduce_while([], fn
      {{:static, 0}, _d, _l}, acc ->
        {:cont, [0 | acc]}

      {0, _d, _l}, acc ->
        {:cont, [0 | acc]}

      {{tag, v}, d, l}, acc when tag in [:static, :clamped_static] and is_integer(v) ->
        if is_integer(d) and is_integer(l) do
          {:cont, [min(max(v, 0), max(0, d - l)) | acc]}
        else
          {:halt, :error}
        end

      {v, d, l}, acc when is_integer(v) ->
        if is_integer(d) and is_integer(l) do
          {:cont, [min(max(v, 0), max(0, d - l)) | acc]}
        else
          {:halt, :error}
        end

      _, _acc ->
        {:halt, :error}
    end)
    |> case do
      :error -> :error
      rev -> {:ok, Enum.reverse(rev)}
    end
  end

  defp check_contiguous_slice_axes([], [], [], _state, nil), do: {:ok, 0}

  defp check_contiguous_slice_axes([], [], [], _state, {split_start, suffix_stride}),
    do: {:ok, SymDim.mul(split_start, suffix_stride)}

  defp check_contiguous_slice_axes([d | ds], [s | ss], [l | ls], :prefix, nil) do
    full? = s == 0 and SymDim.static_eq?(l, d)

    cond do
      full? and SymDim.static_eq?(d, 1) ->
        check_contiguous_slice_axes(ds, ss, ls, :prefix, nil)

      full? ->
        check_contiguous_slice_axes(ds, ss, ls, :suffix, nil)

      true ->
        suffix_stride = Enum.reduce(ds, 1, &SymDim.mul(&2, &1))
        check_contiguous_slice_axes(ds, ss, ls, :suffix, {s, suffix_stride})
    end
  end

  defp check_contiguous_slice_axes([d | ds], [s | ss], [l | ls], :suffix, split_info) do
    if s == 0 and SymDim.static_eq?(l, d) do
      check_contiguous_slice_axes(ds, ss, ls, :suffix, split_info)
    else
      :error
    end
  end
end
