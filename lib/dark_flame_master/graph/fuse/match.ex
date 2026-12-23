defmodule DarkFlameMaster.Graph.Fuse.Match do
  @moduledoc false

  alias DarkFlameMaster.Graph.Ops, as: GraphOps
  alias DarkFlameMaster.Graph.Stage
  alias DarkFlameMaster.{SymDim, Types}

  @doc false
  def lossless_float_widening_cast?(src_t, dst_t) do
    src_t == dst_t or
      (src_t in [{:f, 16}, {:bf, 16}] and dst_t in [{:f, 32}, {:f, 64}]) or
      (src_t == {:f, 32} and dst_t == {:f, 64})
  end

  @doc false
  def unwrap_trailing_reshapes(id, smap, expected_size) do
    case Map.get(smap, id) do
      %{op: :reshape, args: [inner_id], shape: sh} ->
        if Types.shape_size(sh) == expected_size do
          unwrap_trailing_reshapes(inner_id, smap, expected_size)
        else
          id
        end

      _ ->
        id
    end
  end

  @doc false
  def match_exp_sub_max_stage?(
        %{nodes: st_nodes, out_node: out_id, shape: shape},
        src_id,
        max_id
      ) do
    smap = Map.new(st_nodes, &{&1.id, &1})

    with %{op: :exp, args: [sub_id]} <- Map.get(smap, out_id),
         %{op: :subtract, args: [^src_id, mb_id]} <- Map.get(smap, sub_id),
         true <-
           mb_id == max_id or identity_bcast?(Map.get(smap, mb_id), max_id, tuple_size(shape)) do
      true
    else
      _ -> false
    end
  end

  @doc false
  def match_div_sum_stage?(
        %{nodes: st_nodes, out_node: out_id, inputs: inputs, size: size},
        exp_id,
        sum_id,
        has_cast?
      ) do
    if Enum.sort(inputs) != Enum.sort([exp_id, sum_id]) do
      false
    else
      smap = Map.new(st_nodes, &{&1.id, &1})
      core_id = unwrap_trailing_reshapes(out_id, smap, size)

      div_id =
        if has_cast? do
          case Map.get(smap, core_id) do
            %{op: :as_type, args: [inner_id]} -> unwrap_trailing_reshapes(inner_id, smap, size)
            _ -> nil
          end
        else
          core_id
        end

      with %{op: :divide, args: [^exp_id, sb_id], shape: div_shape} <- Map.get(smap, div_id),
           true <-
             sb_id == sum_id or
               identity_bcast?(Map.get(smap, sb_id), sum_id, tuple_size(div_shape)) do
        true
      else
        _ -> false
      end
    end
  end

  @doc false
  def find_stage_producing(indexed, node_id) do
    Enum.find(indexed, fn {{_k, st}, _idx} -> Map.get(st, :out_node) == node_id end)
  end

  @doc false
  def find_sole_consumer_stage(indexed, node_id, after_idx) do
    Enum.find(indexed, fn {stage, idx} ->
      idx > after_idx and node_id in Stage.stage_input_ids(stage)
    end)
  end

  @doc false
  def find_reduce_consumer(indexed, node_id, op, axis, dtype, after_idx) do
    Enum.find(indexed, fn
      {{:reduce, %{op: ^op, input: ^node_id, axes: [^axis], keep_axes: true, type: ^dtype}}, idx}
      when idx > after_idx ->
        true

      _ ->
        false
    end)
  end

  @max_exact_f64_int 9_007_199_254_740_992

  @doc false
  def eval_const_node(id, smap) do
    case eval_const_node_memo(id, smap, %{}) do
      {{:ok, v}, _memo} when is_integer(v) ->
        if abs(v) <= @max_exact_f64_int, do: {:ok, v * 1.0}, else: :error

      {res, _memo} ->
        res
    end
  end

  defp eval_const_node_memo(id, smap, memo) do
    case Map.fetch(memo, id) do
      {:ok, cached} ->
        {cached, memo}

      :error ->
        {res, memo1} = do_eval_const_node(id, smap, memo)
        {res, Map.put(memo1, id, res)}
    end
  end

  defp do_eval_const_node(id, smap, memo) do
    case Map.get(smap, id) do
      %{op: :constant, value: v, type: t} when is_number(v) ->
        res =
          cond do
            Types.complex_type?(t) or Types.fp8_type?(t) ->
              :error

            match?({sign, _} when sign in [:s, :u], t) ->
              if is_integer(v) and GraphOps.int_fits_type?(v, t), do: {:ok, v}, else: :error

            t in [{:f, 16}, {:bf, 16}, {:f, 32}] ->
              case check_eval_op_result(v, t) do
                {:ok, r} when r == 0.0 -> {:ok, 0.0}
                {:ok, _rounded} -> {:ok, v * 1.0}
                :error -> :error
              end

            true ->
              check_eval_op_result(v, t)
          end

        {res, memo}

      %{op: :constant, value: :neg_infinity, type: t} ->
        res =
          if t in [{:f, 16}, {:bf, 16}, {:f, 32}, {:f, 64}],
            do: {:ok, :neg_infinity},
            else: :error

        {res, memo}

      %{op: :as_type, args: [c], type: dst_t} ->
        case eval_const_node_memo(c, smap, memo) do
          {{:ok, v}, m1} ->
            src_t =
              case Map.get(smap, c) do
                %{type: st} -> st
                _ -> nil
              end

            {cast_eval_const(v, src_t, dst_t), m1}

          {:error, m1} ->
            {:error, m1}
        end

      %{op: :broadcast, args: [c]} ->
        eval_const_node_memo(c, smap, memo)

      %{op: :reshape, args: [c]} ->
        eval_const_node_memo(c, smap, memo)

      %{op: :logical_and, args: [a, b]} ->
        eval_const_binop(a, b, smap, memo, fn va, vb ->
          {:ok, if(va != 0 and vb != 0, do: 1, else: 0)}
        end)

      %{op: :logical_or, args: [a, b]} ->
        eval_const_binop(a, b, smap, memo, fn va, vb ->
          {:ok, if(va != 0 or vb != 0, do: 1, else: 0)}
        end)

      %{op: :select, args: [p, t_id, f_id]} ->
        case eval_const_node_memo(p, smap, memo) do
          {{:ok, vp}, m1} when is_number(vp) ->
            if vp != 0,
              do: eval_const_node_memo(t_id, smap, m1),
              else: eval_const_node_memo(f_id, smap, m1)

          {_, m1} ->
            {:error, m1}
        end

      %{op: :negate, args: [c], type: t} ->
        case eval_const_node_memo(c, smap, memo) do
          {{:ok, v}, m1} when is_number(v) ->
            {eval_unary_typed(:negate, v, t), m1}

          {_, m1} ->
            {:error, m1}
        end

      %{op: :sqrt, args: [c], type: t} when t in [{:f, 16}, {:bf, 16}, {:f, 32}, {:f, 64}] ->
        case eval_const_node_memo(c, smap, memo) do
          {{:ok, v}, m1} when is_number(v) ->
            {eval_unary_typed(:sqrt, v, t), m1}

          {_, m1} ->
            {:error, m1}
        end

      %{op: :rsqrt, args: [c], type: t} when t in [{:f, 16}, {:bf, 16}, {:f, 32}, {:f, 64}] ->
        case eval_const_node_memo(c, smap, memo) do
          {{:ok, v}, m1} when is_number(v) ->
            {eval_unary_typed(:rsqrt, v, t), m1}

          {_, m1} ->
            {:error, m1}
        end

      %{op: op, args: [a, b], type: t} when op in [:add, :subtract, :multiply] ->
        eval_const_binop(a, b, smap, memo, fn va, vb -> eval_binary_typed(op, va, vb, t) end)

      %{op: :divide, args: [a, b], type: t}
      when t in [{:f, 16}, {:bf, 16}, {:f, 32}, {:f, 64}] ->
        eval_const_binop(a, b, smap, memo, fn va, vb -> eval_binary_typed(:divide, va, vb, t) end)

      _ ->
        {:error, memo}
    end
  end

  defp eval_const_binop(a, b, smap, memo, fun) do
    case eval_const_node_memo(a, smap, memo) do
      {{:ok, va}, m1} when is_number(va) ->
        case eval_const_node_memo(b, smap, m1) do
          {{:ok, vb}, m2} when is_number(vb) -> {fun.(va, vb), m2}
          {_, m2} -> {:error, m2}
        end

      {_, m1} ->
        {:error, m1}
    end
  end

  defp eval_unary_typed(:negate, v, {sign, _} = t) when sign in [:s, :u] do
    if is_integer(v) and GraphOps.int_fits_type?(-v, t), do: {:ok, -v}, else: :error
  end

  defp eval_unary_typed(:negate, v, t) do
    with {:ok, rv} <- round_float_val(v, t), do: check_eval_op_result(-rv, t)
  end

  defp eval_unary_typed(:sqrt, v, t) do
    with {:ok, rv} <- round_float_val(v, t),
         true <- rv >= 0.0 do
      check_eval_op_result(:math.sqrt(rv), t)
    else
      _ -> :error
    end
  end

  defp eval_unary_typed(:rsqrt, v, t) do
    with {:ok, rv} <- round_float_val(v, t),
         true <- rv > 0.0 do
      try do
        check_eval_op_result(1.0 / :math.sqrt(rv), t)
      rescue
        ArithmeticError -> :error
      end
    else
      _ -> :error
    end
  end

  defp eval_binary_typed(op, va, vb, {sign, _} = t)
       when sign in [:s, :u] and op in [:add, :subtract, :multiply] do
    if is_integer(va) and is_integer(vb) do
      res =
        case op do
          :add -> va + vb
          :subtract -> va - vb
          :multiply -> va * vb
        end

      if GraphOps.int_fits_type?(res, t), do: {:ok, res}, else: :error
    else
      :error
    end
  end

  defp eval_binary_typed(op, va, vb, t) when t in [{:f, 16}, {:bf, 16}, {:f, 32}, {:f, 64}] do
    with {:ok, rva} <- round_float_val(va, t),
         {:ok, rvb} <- round_float_val(vb, t) do
      try do
        case op do
          :add -> check_eval_op_result(rva + rvb, t)
          :subtract -> check_eval_op_result(rva - rvb, t)
          :multiply -> check_eval_op_result(rva * rvb, t)
          :divide when rvb != 0.0 -> check_eval_op_result(rva / rvb, t)
          _ -> :error
        end
      rescue
        ArithmeticError -> :error
      end
    end
  end

  defp eval_binary_typed(_, _, _, _), do: :error

  defp round_float_val(v, t) when is_integer(v) do
    if abs(v) <= @max_exact_f64_int, do: check_eval_op_result(v * 1.0, t), else: :error
  end

  defp round_float_val(v, t) when is_float(v), do: check_eval_op_result(v, t)
  defp round_float_val(_, _), do: :error

  defp cast_eval_const(v, t, t), do: {:ok, v}

  defp cast_eval_const(:neg_infinity, _src_t, dst_t)
       when dst_t in [{:f, 16}, {:bf, 16}, {:f, 32}, {:f, 64}],
       do: {:ok, :neg_infinity}

  defp cast_eval_const(v, src_t, dst_t) when is_number(v) do
    with {:ok, norm_v} <-
           (if src_t in [{:f, 16}, {:bf, 16}, {:f, 32}] do
              round_float_val(v, src_t)
            else
              {:ok, v}
            end) do
      case dst_t do
        {:s, _bits} ->
          iv = if is_integer(norm_v), do: norm_v, else: trunc(norm_v)
          if GraphOps.int_fits_type?(iv, dst_t), do: {:ok, iv}, else: :error

        {:u, _bits} when norm_v >= 0 ->
          iv = if is_integer(norm_v), do: norm_v, else: trunc(norm_v)
          if GraphOps.int_fits_type?(iv, dst_t), do: {:ok, iv}, else: :error

        dt when dt in [{:f, 16}, {:bf, 16}, {:f, 32}, {:f, 64}] ->
          round_float_val(norm_v, dt)

        _ ->
          :error
      end
    end
  end

  defp cast_eval_const(_, _, _), do: :error

  defp check_eval_op_result(v, {:f, 64}) when is_number(v) do
    if is_integer(v) and abs(v) > @max_exact_f64_int do
      :error
    else
      try do
        <<_::float-64-big>> = <<v * 1.0::float-64-big>>
        {:ok, v * 1.0}
      rescue
        _ -> :error
      end
    end
  end

  defp check_eval_op_result(v, {:f, 32}) when is_number(v) do
    if is_integer(v) and abs(v) > @max_exact_f64_int do
      :error
    else
      fv = v * 1.0

      if abs(fv) > 3.4028234663852886e38 do
        :error
      else
        <<u::unsigned-32-big>> = <<fv::float-32-big>>

        if Bitwise.band(u, 0x7F800000) == 0x7F800000 do
          :error
        else
          <<r::float-32-big>> = <<u::unsigned-32-big>>
          {:ok, r}
        end
      end
    end
  end

  defp check_eval_op_result(v, {:f, 16}) when is_number(v) do
    if is_integer(v) and abs(v) > @max_exact_f64_int do
      :error
    else
      fv = v * 1.0

      if abs(fv) <= 65_504.0 do
        <<u::unsigned-16-big>> = <<fv::float-16-big>>

        if Bitwise.band(u, 0x7C00) == 0x7C00 do
          :error
        else
          <<r::float-16-big>> = <<u::unsigned-16-big>>
          {:ok, r}
        end
      else
        :error
      end
    end
  end

  defp check_eval_op_result(v, {:bf, 16}) when is_number(v) do
    if is_integer(v) and abs(v) > @max_exact_f64_int do
      :error
    else
      fv = v * 1.0

      if abs(fv) <= 3.3895313892515355e38 do
        <<u::unsigned-32-big>> = <<fv::float-32-big>>
        round_bias = 0x7FFF + Bitwise.band(Bitwise.bsr(u, 16), 1)
        u_bf = Bitwise.band(u + round_bias, 0xFFFF0000)

        if Bitwise.band(u_bf, 0x7F800000) == 0x7F800000 do
          :error
        else
          <<r::float-32-big>> = <<u_bf::unsigned-32-big>>
          {:ok, r}
        end
      else
        :error
      end
    end
  end

  defp check_eval_op_result(v, {sign, _} = t) when sign in [:s, :u] and is_integer(v) do
    if GraphOps.int_fits_type?(v, t), do: {:ok, v}, else: :error
  end

  defp check_eval_op_result(_, _), do: :error

  @doc false
  def single_output_stage?({:fused_elem, st}) do
    length(Map.get(st, :out_nodes, [st.out_node])) == 1
  end

  @doc false
  def find_stage_producing_any(indexed, node_id) do
    Enum.find(indexed, fn {stage, _idx} -> node_id in Stage.stage_output_ids(stage) end)
  end

  @doc false
  def can_drop_node?(nid, inside_uses, output_ids, consumers) do
    not MapSet.member?(output_ids, nid) and Map.get(consumers, nid, 0) == inside_uses
  end

  @doc false
  def eval_denom_node(id, smap) do
    case Map.get(smap, id) do
      %{op: :constant, value: v} when is_number(v) and v > 0 ->
        {:ok, {:static, v * 1.0}}

      %{op: :sym_constant, const_spec: {:poly, expr}} ->
        {:ok, {:sym, expr}}

      _ ->
        :error
    end
  end

  @doc false
  def match_div_or_inv_mul_denom(expr_id, src_id, smap) do
    case Map.get(smap, expr_id) do
      %{op: :divide, args: [^src_id, d_id]} ->
        eval_denom_node(d_id, smap)

      %{op: :multiply, args: [m1, m2]} ->
        other =
          cond do
            m1 == src_id -> m2
            m2 == src_id -> m1
            true -> nil
          end

        case other && Map.get(smap, other) do
          %{op: :constant, value: c} when is_number(c) and c > 0 ->
            {:ok, {:static, 1.0 / c}}

          %{op: :sym_constant, const_spec: {:inv, num, den}} when is_number(num) and num == 1.0 ->
            {:ok, {:sym, den}}

          _ ->
            :error
        end

      _ ->
        :error
    end
  end

  @doc false
  def match_scaled_plus_eps_denom(eps_id, expr_id, sum_id, smap) do
    with {:ok, eps} when is_number(eps) and eps >= 0 <- eval_const_node(eps_id, smap) do
      cond do
        expr_id == sum_id ->
          {:ok, {:static, 1.0}, eps * 1.0}

        true ->
          case match_div_or_inv_mul_denom(expr_id, sum_id, smap) do
            {:ok, denom} -> {:ok, denom, eps * 1.0}
            :error -> nil
          end
      end
    else
      _ -> nil
    end
  end

  @doc false
  def match_mean_stage(
        indexed,
        mean_id,
        x_id,
        last_ax,
        dtype,
        output_ids,
        consumers,
        inside_uses
      ) do
    with {{:fused_elem, %{type: ^dtype} = mean_st} = mean_stage, mean_idx} <-
           find_stage_producing_any(indexed, mean_id),
         true <- single_output_stage?(mean_stage),
         true <- can_drop_node?(mean_id, inside_uses, output_ids, consumers),
         smap = Map.new(mean_st.nodes, &{&1.id, &1}),
         [sum_id] <- mean_st.inputs,
         {:ok, denom} <- match_div_or_inv_mul_denom(mean_st.out_node, sum_id, smap),
         {{:reduce,
           %{
             op: :sum,
             input: ^x_id,
             axes: [^last_ax],
             keep_axes: true,
             type: ^dtype,
             input_type: ^dtype
           }}, sum_idx} <- find_stage_producing_any(indexed, sum_id),
         true <- can_drop_node?(sum_id, 1, output_ids, consumers) do
      {:ok, denom, [sum_idx, mean_idx], [sum_id, mean_id]}
    else
      _ -> :error
    end
  end

  @doc false
  def identity_bcast?(%{op: :broadcast, args: [arg], axes: axes}, expected_arg, rank) do
    arg == expected_arg and axes == Enum.to_list(0..(rank - 1)//1)
  end

  def identity_bcast?(_, _, _), do: false

  @doc false
  def identity_bcast_arg(%{op: :broadcast, args: [arg], axes: axes}, rank) do
    if axes == Enum.to_list(0..(rank - 1)//1), do: {:ok, arg}, else: :error
  end

  def identity_bcast_arg(_, _), do: :error

  @doc false
  def split_fused_elem_stage(elem_st, cut_id, drop_temps, all_nodes) do
    orig_out_id = elem_st.out_node

    if cut_id == orig_out_id do
      {:ok, nil}
    else
      cut_node = Map.fetch!(all_nodes, cut_id)

      if Types.shape_size(cut_node.shape) != elem_st.size do
        :error
      else
        scope_map = Map.new(elem_st.nodes, &{&1.id, &1})
        tail_ids = collect_tail_scope(orig_out_id, cut_id, scope_map, MapSet.new())

        tail_nodes =
          tail_ids
          |> MapSet.to_list()
          |> Enum.sort()
          |> Enum.map(&Map.fetch!(all_nodes, &1))

        tail_inputs =
          tail_nodes
          |> Enum.flat_map(& &1.args)
          |> Enum.reject(&MapSet.member?(tail_ids, &1))
          |> Enum.uniq()
          |> Enum.sort()

        drop_set = MapSet.new(drop_temps)

        if cut_id in tail_inputs and
             Enum.all?(tail_inputs, &(not MapSet.member?(drop_set, &1))) do
          tail_st = %{
            id: elem_st.id,
            out_node: orig_out_id,
            shape: elem_st.shape,
            type: elem_st.type,
            size: elem_st.size,
            simd?: Stage.simd_compatible?(tail_nodes, all_nodes, elem_st.size),
            nodes: tail_nodes,
            inputs: tail_inputs
          }

          {:ok, {:fused_elem, tail_st}}
        else
          :error
        end
      end
    end
  end

  defp collect_tail_scope(nid, cut_id, scope_map, acc) do
    cond do
      nid == cut_id ->
        acc

      MapSet.member?(acc, nid) ->
        acc

      true ->
        case Map.get(scope_map, nid) do
          nil ->
            acc

          node ->
            acc = MapSet.put(acc, nid)
            Enum.reduce(node.args, acc, &collect_tail_scope(&1, cut_id, scope_map, &2))
        end
    end
  end

  @doc false
  def extract_1d_param_bcast(id, smap, cols, dtype, last_ax, all_nodes) do
    case Map.get(smap, id) do
      %{op: :broadcast, args: [pid], axes: axes} when is_list(axes) and axes != [] ->
        pnode = Map.fetch!(all_nodes, pid)
        prank = tuple_size(pnode.shape)

        if not Map.has_key?(smap, pid) and
             pnode.op not in [:constant, :sym_constant] and
             pnode.type == dtype and
             prank >= 1 and
             length(axes) == prank and
             List.last(axes) == last_ax and
             Types.shape_size(pnode.shape) == cols and
             elem(pnode.shape, prank - 1) == cols do
          {:ok, pid}
        else
          :error
        end

      %{op: :reshape, args: [pid], shape: rshape} ->
        pnode = Map.fetch!(all_nodes, pid)
        prank = tuple_size(pnode.shape)
        rrank = tuple_size(rshape)

        if not Map.has_key?(smap, pid) and
             pnode.op not in [:constant, :sym_constant] and
             pnode.type == dtype and
             prank >= 1 and rrank >= 1 and
             rrank - 1 == last_ax and
             Types.shape_size(pnode.shape) == cols and
             elem(pnode.shape, prank - 1) == cols and
             Types.shape_size(rshape) == cols and
             elem(rshape, rrank - 1) == cols do
          {:ok, pid}
        else
          :error
        end

      nil ->
        pnode = Map.fetch!(all_nodes, id)

        if last_ax == 0 and
             pnode.op not in [:constant, :sym_constant] and
             pnode.type == dtype and
             pnode.shape == {cols} do
          {:ok, id}
        else
          :error
        end

      _ ->
        :error
    end
  end

  @doc false
  def maybe_fold_ln_input_cast(
        indexed,
        x_id,
        dtype,
        matched_idxs,
        output_ids,
        consumers,
        all_nodes,
        tail_inputs \\ []
      )

  def maybe_fold_ln_input_cast(
        indexed,
        x_id,
        {:f, 32},
        matched_idxs,
        output_ids,
        consumers,
        all_nodes,
        tail_inputs
      ) do
    if x_id in tail_inputs do
      {x_id, {:f, 32}, [], []}
    else
      matched_set = MapSet.new(matched_idxs)

      inside_uses =
        Enum.count(indexed, fn {stage, idx} ->
          MapSet.member?(matched_set, idx) and x_id in Stage.stage_input_ids(stage)
        end)

      with true <- can_drop_node?(x_id, inside_uses, output_ids, consumers),
           {{:fused_elem, %{nodes: [%{op: :as_type, args: [orig_id]}]} = cast_st} = cast_stage,
            cast_idx} <- find_stage_producing_any(indexed, x_id),
           true <- single_output_stage?(cast_stage),
           orig_node = Map.fetch!(all_nodes, orig_id),
           true <- orig_node.type in [{:f, 16}, {:bf, 16}] do
        {orig_id, orig_node.type, [cast_idx], [cast_st.out_node]}
      else
        _ -> {x_id, {:f, 32}, [], []}
      end
    end
  end

  def maybe_fold_ln_input_cast(
        _indexed,
        x_id,
        dtype,
        _matched_idxs,
        _output_ids,
        _consumers,
        _all_nodes,
        _tail_inputs
      ) do
    {x_id, dtype, [], []}
  end

  @doc false
  def zero_offset_view_alias?(st), do: SymDim.static_eq?(Map.get(st, :elem_offset, 0), 0)

  @doc false
  def resolve_slice_start({:static, 0}, _in_d, _len), do: {:ok, 0}

  def resolve_slice_start({:static, v}, in_d, len)
      when is_integer(v) and is_integer(in_d) and is_integer(len) and v >= 0 and v + len <= in_d do
    {:ok, v}
  end

  def resolve_slice_start({:clamped_static, v}, in_d, len) do
    cond do
      is_integer(v) and is_integer(in_d) and is_integer(len) ->
        {:ok, min(max(v, 0), max(0, in_d - len))}

      v == len and in_d == SymDim.mul(2, len) ->
        {:ok, len}

      true ->
        :error
    end
  end

  def resolve_slice_start(_, _, _), do: :error
end
