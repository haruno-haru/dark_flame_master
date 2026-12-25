defmodule DarkFlameMaster.Codegen.CPU.Reduce do
  @moduledoc false

  alias DarkFlameMaster.{BufferPlan, SymDim, Types}
  alias DarkFlameMaster.Codegen.Ops
  import DarkFlameMaster.Codegen.CPU.Emit, only: [emit_inline_par_dispatch: 9]

  @doc false
  def cpu_reduce_parallel_eligible?(st) do
    in_dims = Tuple.to_list(st.input_shape)
    red_dims = Enum.map(st.axes, &Enum.at(in_dims, &1))
    red_size = Enum.reduce(red_dims, 1, &SymDim.mul(&2, &1))
    total = SymDim.mul(st.size, red_size)
    prologue = Map.get(st, :prologue)
    red_in_type = if(prologue, do: prologue.out_type, else: st.input_type)
    red_type = Map.get(st, :reduce_type, st.type)

    not SymDim.static_eq?(red_size, 0) and
      st.op in [:sum, :product, :reduce_max, :reduce_min] and
      not Types.complex_type?(red_in_type) and
      not Types.complex_type?(red_type) and
      (not SymDim.static_int?(total) or total >= 32_768)
  end

  ## Reductions

  @doc false
  def emit_reduce(st, all_nodes) do
    in_dims = Tuple.to_list(st.input_shape)
    rank = length(in_dims)
    in_strides = Types.row_major_strides(st.input_shape)
    red_axes = st.axes
    kept_axes = Enum.to_list(0..(rank - 1)//1) -- red_axes

    kept_dims = Enum.map(kept_axes, &Enum.at(in_dims, &1))
    kept_strides = Types.row_major_strides(List.to_tuple(kept_dims))
    red_dims = Enum.map(red_axes, &Enum.at(in_dims, &1))
    red_strides = Types.row_major_strides(List.to_tuple(red_dims))
    red_size = Enum.reduce(red_dims, 1, &SymDim.mul(&2, &1))

    prologue = Map.get(st, :prologue)
    epilogue = Map.get(st, :epilogue)
    red_type = Map.get(st, :reduce_type, st.type)
    red_in_type = if(prologue, do: prologue.out_type, else: st.input_type)

    acc_type =
      if st.op in [:sum, :product] and red_type in [{:f, 16}, {:bf, 16}],
        do: {:f, 32},
        else: Types.compute_type(red_type)

    in_ct = Types.compute_type(red_in_type)

    cast_elem = fn expr ->
      cond do
        st.op in [:all, :any] and Types.complex_type?(red_in_type) ->
          z = Types.format_literal(0.0, Types.complex_component_type(red_in_type))
          "(UInt8(1) if ((#{expr}).re != #{z} or (#{expr}).im != #{z}) else UInt8(0))"

        st.op in [:all, :any] ->
          zero_in = Types.format_literal(0, in_ct)
          "(UInt8(1) if (#{Types.to_compute(expr, red_in_type)}) != #{zero_in} else UInt8(0))"

        true ->
          Types.cast_expr(expr, red_in_type, acc_type)
      end
    end

    emit_prologue = fn raw_expr, var_prefix, indent ->
      if prologue do
        {stmts, out_var} =
          Ops.emit_unary_chain_stmts(prologue, all_nodes, raw_expr, var_prefix, indent)

        {stmts <> "\n", cast_elem.(out_var)}
      else
        {"", cast_elem.(raw_expr)}
      end
    end

    emit_epilogue_store = fn raw_val, dst_idx, indent ->
      if epilogue do
        {stmts, out_var} =
          Ops.emit_unary_chain_stmts(epilogue, all_nodes, raw_val, "_re_", indent)

        "#{stmts}\n#{indent}b_#{st.out_node}[unsafe_offset=#{dst_idx}] = #{out_var}"
      else
        "#{indent}b_#{st.out_node}[unsafe_offset=#{dst_idx}] = #{raw_val}"
      end
    end

    contiguous_suffix? =
      red_axes == Enum.to_list((rank - length(red_axes))..(rank - 1)//1)

    header = "    # stage #{st.id}: reduce #{st.op} axes=#{inspect(red_axes)}"

    if SymDim.static_eq?(red_size, 0) do
      init = reduce_identity(st.op, red_type)
      store_init = emit_epilogue_store.(init, "_o", "        ")

      """
      #{header}
          for _o in range(#{BufferPlan.to_mojo_int(st.size)}):
      #{store_init}
      """
      |> String.trim_trailing()
    else
      {base_expr, elem_idx_expr} =
        if contiguous_suffix? do
          {"_o * #{BufferPlan.to_mojo_int(red_size)}", "_base + _r"}
        else
          base_terms =
            kept_axes
            |> Enum.with_index()
            |> Enum.map(fn {ax, k_pos} ->
              c = Ops.coord_expr("_o", k_pos, kept_dims, kept_strides)
              s = Enum.at(in_strides, ax)
              if SymDim.static_eq?(s, 1), do: c, else: "(#{c}) * #{BufferPlan.to_mojo_int(s)}"
            end)

          base = if base_terms == [], do: "0", else: Enum.join(base_terms, " + ")

          red_terms =
            red_axes
            |> Enum.with_index()
            |> Enum.map(fn {ax, r_pos} ->
              c = Ops.coord_expr("_r", r_pos, red_dims, red_strides)
              s = Enum.at(in_strides, ax)
              if SymDim.static_eq?(s, 1), do: c, else: "(#{c}) * #{BufferPlan.to_mojo_int(s)}"
            end)

          red_off = if red_terms == [], do: "0", else: Enum.join(red_terms, " + ")
          {base, "_base + #{red_off}"}
        end

      raw_out_val = Types.cast_expr("_acc", acc_type, red_type)
      out_sz_e = BufferPlan.to_mojo_int(st.size)
      red_sz_e = BufferPlan.to_mojo_int(red_size)

      cond do
        cpu_reduce_parallel_eligible?(st) and contiguous_suffix? and SymDim.static_eq?(st.size, 1) ->
          acc_sc = Types.mojo_scalar(acc_type)
          acc_dt = Types.mojo_dtype(acc_type)

          combine_up =
            reduce_update(st.op, "_acc", "_parts_#{st.id}[unsafe_offset=_pi]", acc_type)

          simd_prologue_ok? =
            prologue == nil or Map.get(prologue, :simd?, false)

          simd_sum_fast? =
            simd_prologue_ok? and st.op == :sum and red_in_type == acc_type and
              acc_type in [{:f, 32}, {:f, 64}]

          worker_inner =
            if simd_sum_fast? do
              {vp_prep, vp_val} =
                if prologue do
                  {stmts, out_var} =
                    Ops.emit_unary_chain_stmts(
                      prologue,
                      all_nodes,
                      "b_#{st.input}.unsafe_load[width=_RW_#{st.id}](_ri)",
                      "_rpv_",
                      "            ",
                      "_RW_#{st.id}"
                    )

                  {stmts <> "\n", out_var}
                else
                  {"", "b_#{st.input}.unsafe_load[width=_RW_#{st.id}](_ri)"}
                end

              {tp_prep, tp_val} =
                if prologue do
                  {stmts, out_var} =
                    Ops.emit_unary_chain_stmts(
                      prologue,
                      all_nodes,
                      "b_#{st.input}[unsafe_offset=_ri]",
                      "_rps_",
                      "            "
                    )

                  {stmts <> "\n", out_var}
                else
                  {"", "b_#{st.input}[unsafe_offset=_ri]"}
                end

              """
                      comptime _RW_#{st.id} = simd_width_of[#{acc_dt}]() * 2
                      var _vsum = SIMD[#{acc_dt}, _RW_#{st.id}](0)
                      var _ri = _ws
                      while _ri + _RW_#{st.id} <= _we:
              #{vp_prep}            _vsum = _vsum + #{vp_val}
                          _ri += _RW_#{st.id}
                      var _acc = _vsum.reduce_add()
                      while _ri < _we:
              #{tp_prep}            _acc = _acc + #{tp_val}
                          _ri += 1
              """
              |> String.trim_trailing()
            else
              {w0_prep, first_w} =
                emit_prologue.("b_#{st.input}[unsafe_offset=_ws]", "_rp0_", "        ")

              {w1_prep, next_w} =
                emit_prologue.("b_#{st.input}[unsafe_offset=_ri]", "_rp1_", "            ")

              up_w = reduce_update(st.op, "_acc", next_w, acc_type)

              """
              #{w0_prep}        var _acc = #{first_w}
                      for _ri in range(_ws + 1, _we):
              #{w1_prep}            #{up_w}
              """
              |> String.trim_trailing()
            end

          init_val = reduce_identity(st.op, red_type)

          worker_inner_clean =
            worker_inner
            |> String.split("\n")
            |> Enum.map_join("\n", fn line ->
              "    " <> String.replace_prefix(line, "        ", "")
            end)

          full_par_body =
            """
            for _t in range(_rs, _re):
                var _ws = (_t * _rtot_#{st.id}) // _rnw_#{st.id}
                var _we = ((_t + 1) * _rtot_#{st.id}) // _rnw_#{st.id}
            #{worker_inner_clean}
                _parts_#{st.id}[unsafe_offset=_t] = _acc
            """
            |> String.trim_trailing()

          full_par_block =
            emit_inline_par_dispatch(
              "rf_#{st.id}",
              all_nodes,
              [
                {"_parts_#{st.id}", {:ptr, acc_sc}},
                {"_rtot_#{st.id}", :int},
                {"_rnw_#{st.id}", :int}
              ],
              full_par_body,
              "_rnw_#{st.id}",
              "1",
              "_rnw_#{st.id}",
              nil,
              "        "
            )

          {s0_prep, s0_val} =
            emit_prologue.("b_#{st.input}[unsafe_offset=_base]", "_rp0_", "        ")

          {s1_prep, s1_val} =
            emit_prologue.(
              "b_#{st.input}[unsafe_offset=#{elem_idx_expr}]",
              "_rp1_",
              "            "
            )

          s_update = reduce_update(st.op, "_acc", s1_val, acc_type)
          store_out = emit_epilogue_store.(raw_out_val, "0", "        ")
          store_empty_out = emit_epilogue_store.(init_val, "0", "        ")

          """
          #{header}
              var _rtot_#{st.id} = #{red_sz_e}
              if _rtot_#{st.id} >= 32768:
                  var _rnw_#{st.id} = min(_dfm_nw, max(1, _rtot_#{st.id} // 8192))
                  var _parts_buf_#{st.id} = _DfmCpuBuf[#{acc_sc}](_rnw_#{st.id}, False)
                  if _parts_buf_#{st.id}.addr == 0:
                      return -1
                  var _parts_#{st.id} = _parts_buf_#{st.id}.ptr()
          #{full_par_block}
                  var _acc = _parts_#{st.id}[unsafe_offset=0]
                  for _pi in range(1, _rnw_#{st.id}):
                      #{combine_up}
          #{store_out}
                  _ = _parts_buf_#{st.id}^
              elif _rtot_#{st.id} > 0:
                  var _base = 0
          #{s0_prep}        var _acc = #{s0_val}
                  for _r in range(1, _rtot_#{st.id}):
          #{s1_prep}            #{s_update}
          #{store_out}
              else:
          #{store_empty_out}
          """
          |> String.trim_trailing()

        cpu_reduce_parallel_eligible?(st) ->
          simd_prologue_ok? =
            prologue == nil or Map.get(prologue, :simd?, false)

          simd_row_sum? =
            simd_prologue_ok? and contiguous_suffix? and st.op == :sum and
              red_in_type == acc_type and acc_type in [{:f, 32}, {:f, 64}]

          acc_dt = Types.mojo_dtype(acc_type)
          store_row_out = emit_epilogue_store.(raw_out_val, "_o", "        ")

          row_reduce_body =
            if simd_row_sum? do
              {vp_prep, vp_val} =
                if prologue do
                  {stmts, out_var} =
                    Ops.emit_unary_chain_stmts(
                      prologue,
                      all_nodes,
                      "b_#{st.input}.unsafe_load[width=_RW_#{st.id}](_base + _ri)",
                      "_rpv_",
                      "            ",
                      "_RW_#{st.id}"
                    )

                  {stmts <> "\n", out_var}
                else
                  {"", "b_#{st.input}.unsafe_load[width=_RW_#{st.id}](_base + _ri)"}
                end

              {tp_prep, tp_val} =
                if prologue do
                  {stmts, out_var} =
                    Ops.emit_unary_chain_stmts(
                      prologue,
                      all_nodes,
                      "b_#{st.input}[unsafe_offset=_base + _ri]",
                      "_rps_",
                      "            "
                    )

                  {stmts <> "\n", out_var}
                else
                  {"", "b_#{st.input}[unsafe_offset=_base + _ri]"}
                end

              """
                      var _base = _o * _rtot_#{st.id}
                      comptime _RW_#{st.id} = simd_width_of[#{acc_dt}]() * 2
                      var _vsum = SIMD[#{acc_dt}, _RW_#{st.id}](0)
                      var _ri = 0
                      while _ri + _RW_#{st.id} <= _rtot_#{st.id}:
              #{vp_prep}            _vsum = _vsum + #{vp_val}
                          _ri += _RW_#{st.id}
                      var _acc = _vsum.reduce_add()
                      while _ri < _rtot_#{st.id}:
              #{tp_prep}            _acc = _acc + #{tp_val}
                          _ri += 1
              #{store_row_out}
              """
              |> String.trim_trailing()
            else
              {r0_prep, r0_val} =
                emit_prologue.("b_#{st.input}[unsafe_offset=_base]", "_rp0_", "        ")

              {r1_prep, r1_val} =
                emit_prologue.(
                  "b_#{st.input}[unsafe_offset=#{elem_idx_expr}]",
                  "_rp1_",
                  "            "
                )

              r_update = reduce_update(st.op, "_acc", r1_val, acc_type)

              """
                      var _base = #{base_expr}
              #{r0_prep}        var _acc = #{r0_val}
                      for _r in range(1, _rtot_#{st.id}):
              #{r1_prep}            #{r_update}
              #{store_row_out}
              """
              |> String.trim_trailing()
            end

          init_val = reduce_identity(st.op, red_type)
          store_row_init = emit_epilogue_store.(init_val, "_o", "            ")

          row_red_clean =
            row_reduce_body
            |> String.split("\n")
            |> Enum.map_join("\n", fn line ->
              "    " <> String.replace_prefix(line, "        ", "")
            end)

          row_par_body =
            """
            for _o in range(_rs, _re):
            #{row_red_clean}
            """
            |> String.trim_trailing()

          {row_chunk_e, row_nw_e, row_cond_e} =
            if prologue != nil do
              {
                "max(1, _osz_#{st.id} // (_nw_rr_#{st.id} * 4))",
                "min(_dfm_nw, _osz_#{st.id})",
                "_osz_#{st.id} >= 2 and _osz_#{st.id} * _rtot_#{st.id} >= 32768"
              }
            else
              {
                "max(4, _osz_#{st.id} // (_nw_rr_#{st.id} * 8))",
                "min(_dfm_nw, max(1, _osz_#{st.id} // 4))",
                "_osz_#{st.id} >= 64 and _osz_#{st.id} * _rtot_#{st.id} >= 32768"
              }
            end

          row_par_block =
            emit_inline_par_dispatch(
              "rr_#{st.id}",
              all_nodes,
              [{"_rtot_#{st.id}", :int}],
              row_par_body,
              "_osz_#{st.id}",
              row_chunk_e,
              row_nw_e,
              row_cond_e,
              "        "
            )

          """
          #{header}
              var _osz_#{st.id} = #{out_sz_e}
              var _rtot_#{st.id} = #{red_sz_e}
              if _osz_#{st.id} > 0 and _rtot_#{st.id} > 0:
          #{row_par_block}
              elif _osz_#{st.id} > 0:
                  for _o in range(_osz_#{st.id}):
          #{store_row_init}
          """
          |> String.trim_trailing()

        true ->
          if SymDim.static_gt?(red_size, 0) do
            {f0_prep, f0_val} =
              emit_prologue.("b_#{st.input}[unsafe_offset=_base]", "_rp0_", "        ")

            {f1_prep, f1_val} =
              emit_prologue.(
                "b_#{st.input}[unsafe_offset=#{elem_idx_expr}]",
                "_rp1_",
                "            "
              )

            f_update = reduce_update(st.op, "_acc", f1_val, acc_type)
            store_ser = emit_epilogue_store.(raw_out_val, "_o", "        ")

            """
            #{header}
                for _o in range(#{out_sz_e}):
                    var _base = #{base_expr}
            #{f0_prep}        var _acc = #{f0_val}
                    for _r in range(1, #{red_sz_e}):
            #{f1_prep}            #{f_update}
            #{store_ser}
            """
            |> String.trim_trailing()
          else
            {f0_prep, f0_val} =
              emit_prologue.("b_#{st.input}[unsafe_offset=_base]", "_rp0_", "            ")

            {f1_prep, f1_val} =
              emit_prologue.(
                "b_#{st.input}[unsafe_offset=#{elem_idx_expr}]",
                "_rp1_",
                "                "
              )

            f_update = reduce_update(st.op, "_acc", f1_val, acc_type)
            store_ser = emit_epilogue_store.(raw_out_val, "_o", "            ")
            init_val = reduce_identity(st.op, red_type)
            store_empty = emit_epilogue_store.(init_val, "_o", "            ")

            """
            #{header}
                var _rtot_#{st.id} = #{red_sz_e}
                if _rtot_#{st.id} > 0:
                    for _o in range(#{out_sz_e}):
                        var _base = #{base_expr}
            #{f0_prep}            var _acc = #{f0_val}
                        for _r in range(1, _rtot_#{st.id}):
            #{f1_prep}                #{f_update}
            #{store_ser}
                else:
                    for _o in range(#{out_sz_e}):
            #{store_empty}
            """
            |> String.trim_trailing()
          end
      end
    end
  end

  defp reduce_identity(:sum, type), do: Types.format_literal(0, type)
  defp reduce_identity(:product, type), do: Types.format_literal(1, type)
  defp reduce_identity(:all, _type), do: "UInt8(1)"
  defp reduce_identity(:any, _type), do: "UInt8(0)"

  defp reduce_identity(:reduce_max, {kind, _} = type) when kind in [:f, :bf, :f8_e4m3fn],
    do: Types.format_literal(:neg_infinity, type)

  defp reduce_identity(:reduce_max, {:u, bits}), do: Types.format_literal(0, {:u, bits})
  defp reduce_identity(:reduce_max, {:s, 8}), do: "Int8(-128)"
  defp reduce_identity(:reduce_max, {:s, 16}), do: "Int16(-32768)"
  defp reduce_identity(:reduce_max, {:s, 32}), do: "Int32(-2147483648)"
  defp reduce_identity(:reduce_max, {:s, 64}), do: "Int64(-9223372036854775808)"

  defp reduce_identity(:reduce_min, {kind, _} = type) when kind in [:f, :bf, :f8_e4m3fn],
    do: Types.format_literal(:infinity, type)

  defp reduce_identity(:reduce_min, {:u, 8}), do: "UInt8(255)"
  defp reduce_identity(:reduce_min, {:u, 16}), do: "UInt16(65535)"
  defp reduce_identity(:reduce_min, {:u, 32}), do: "UInt32(4294967295)"
  defp reduce_identity(:reduce_min, {:u, 64}), do: "UInt64(18446744073709551615)"
  defp reduce_identity(:reduce_min, {:s, 8}), do: "Int8(127)"
  defp reduce_identity(:reduce_min, {:s, 16}), do: "Int16(32767)"
  defp reduce_identity(:reduce_min, {:s, 32}), do: "Int32(2147483647)"
  defp reduce_identity(:reduce_min, {:s, 64}), do: "Int64(9223372036854775807)"

  defp reduce_update(:sum, acc, v, _type), do: "#{acc} = #{acc} + #{v}"
  defp reduce_update(:product, acc, v, _type), do: "#{acc} = #{acc} * #{v}"
  defp reduce_update(:all, acc, v, _type), do: "#{acc} = #{acc} & #{v}"
  defp reduce_update(:any, acc, v, _type), do: "#{acc} = #{acc} | #{v}"

  defp reduce_update(:reduce_max, acc, v, type) do
    if Types.float_type?(type),
      do: "#{acc} = _dfm_fmax(#{acc}, #{v})",
      else: "#{acc} = max(#{acc}, #{v})"
  end

  defp reduce_update(:reduce_min, acc, v, type) do
    if Types.float_type?(type),
      do: "#{acc} = _dfm_fmin(#{acc}, #{v})",
      else: "#{acc} = min(#{acc}, #{v})"
  end

  @doc false
  def emit_arg_reduce(st) do
    in_dims = Tuple.to_list(st.input_shape)
    rank = length(in_dims)
    in_strides = Types.row_major_strides(st.input_shape)
    red_axes = st.axes
    kept_axes = Enum.to_list(0..(rank - 1)//1) -- red_axes

    kept_dims = Enum.map(kept_axes, &Enum.at(in_dims, &1))
    kept_strides = Types.row_major_strides(List.to_tuple(kept_dims))
    red_dims = Enum.map(red_axes, &Enum.at(in_dims, &1))
    red_strides = Types.row_major_strides(List.to_tuple(red_dims))
    red_size = Enum.reduce(red_dims, 1, &SymDim.mul(&2, &1))
    out_sc = Types.mojo_scalar(st.type)

    header = "    # stage #{st.id}: #{st.op} axes=#{inspect(red_axes)} tie_break=#{st.tie_break}"

    if SymDim.static_eq?(red_size, 0) do
      """
      #{header}
          for _o in range(#{BufferPlan.to_mojo_int(st.size)}):
              b_#{st.out_node}[unsafe_offset=_o] = #{out_sc}(0)
      """
      |> String.trim_trailing()
    else
      contiguous_suffix? =
        red_axes == Enum.to_list((rank - length(red_axes))..(rank - 1)//1)

      {base_expr, elem_idx_expr} =
        if contiguous_suffix? do
          {"_o * #{BufferPlan.to_mojo_int(red_size)}", "_base + _r"}
        else
          base_terms =
            kept_axes
            |> Enum.with_index()
            |> Enum.map(fn {ax, k_pos} ->
              c = Ops.coord_expr("_o", k_pos, kept_dims, kept_strides)
              s = Enum.at(in_strides, ax)
              if SymDim.static_eq?(s, 1), do: c, else: "(#{c}) * #{BufferPlan.to_mojo_int(s)}"
            end)

          base = if base_terms == [], do: "0", else: Enum.join(base_terms, " + ")

          red_terms =
            red_axes
            |> Enum.with_index()
            |> Enum.map(fn {ax, r_pos} ->
              c = Ops.coord_expr("_r", r_pos, red_dims, red_strides)
              s = Enum.at(in_strides, ax)
              if SymDim.static_eq?(s, 1), do: c, else: "(#{c}) * #{BufferPlan.to_mojo_int(s)}"
            end)

          red_off = if red_terms == [], do: "0", else: Enum.join(red_terms, " + ")
          {base, "_base + #{red_off}"}
        end

      cmp_cond = arg_reduce_cmp(st.op, st.tie_break, st.input_type, "_v", "_best_val")
      first_arg = Types.to_compute("b_#{st.input}[unsafe_offset=_base]", st.input_type)
      next_arg = Types.to_compute("b_#{st.input}[unsafe_offset=#{elem_idx_expr}]", st.input_type)

      red_size_e = BufferPlan.to_mojo_int(red_size)
      dyn_red? = not is_integer(red_size)

      simd_arg_ok? =
        contiguous_suffix? and
          st.input_type in [{:f, 32}, {:f, 16}, {:bf, 16}] and
          (dyn_red? or red_size >= 9)

      if simd_arg_ok? do
        red_op = if st.op == :argmax, do: "reduce_max()", else: "reduce_min()"

        vec_rel =
          case {st.op, st.tie_break} do
            {:argmax, :low} -> ">"
            {:argmax, :high} -> ">="
            {:argmin, :low} -> "<"
            {:argmin, :high} -> "<="
          end

        zero_guard =
          if dyn_red? do
            "\n        if _arg_n <= 0:\n            b_#{st.out_node}[unsafe_offset=_o] = #{out_sc}(0)\n            continue"
          else
            ""
          end

        """
        #{header}
            for _o in range(#{BufferPlan.to_mojo_int(st.size)}):
                var _arg_n = #{red_size_e}#{zero_guard}
                var _base = _o * _arg_n
                var _best_val = Float32(b_#{st.input}[unsafe_offset=_base])
                var _best_idx = 0
                var _r = 1
                while _r + 8 <= _arg_n:
                    var _v8 = b_#{st.input}.unsafe_load[width=8](_base + _r).cast[DType.float32]()
                    if isnan(_v8).reduce_or() or (not isnan(_best_val) and (_v8.#{red_op} #{vec_rel} _best_val)):
                        for _k in range(8):
                            var _v = _v8[_k]
                            if #{cmp_cond}:
                                _best_val = _v
                                _best_idx = _r + _k
                    _r += 8
                while _r < _arg_n:
                    var _v = Float32(b_#{st.input}[unsafe_offset=_base + _r])
                    if #{cmp_cond}:
                        _best_val = _v
                        _best_idx = _r
                    _r += 1
                b_#{st.out_node}[unsafe_offset=_o] = #{out_sc}(_best_idx)
        """
        |> String.trim_trailing()
      else
        if dyn_red? do
          """
          #{header}
              for _o in range(#{BufferPlan.to_mojo_int(st.size)}):
                  var _arg_n = #{red_size_e}
                  if _arg_n <= 0:
                      b_#{st.out_node}[unsafe_offset=_o] = #{out_sc}(0)
                      continue
                  var _base = #{base_expr}
                  var _best_val = #{first_arg}
                  var _best_idx = 0
                  for _r in range(1, _arg_n):
                      var _v = #{next_arg}
                      if #{cmp_cond}:
                          _best_val = _v
                          _best_idx = _r
                  b_#{st.out_node}[unsafe_offset=_o] = #{out_sc}(_best_idx)
          """
          |> String.trim_trailing()
        else
          """
          #{header}
              for _o in range(#{BufferPlan.to_mojo_int(st.size)}):
                  var _base = #{base_expr}
                  var _best_val = #{first_arg}
                  var _best_idx = 0
                  for _r in range(1, #{red_size_e}):
                      var _v = #{next_arg}
                      if #{cmp_cond}:
                          _best_val = _v
                          _best_idx = _r
                  b_#{st.out_node}[unsafe_offset=_o] = #{out_sc}(_best_idx)
          """
          |> String.trim_trailing()
        end
      end
    end
  end

  defp arg_reduce_cmp(op, tie_break, input_type, v, best) do
    rel =
      case {op, tie_break} do
        {:argmax, :low} -> "#{v} > #{best}"
        {:argmax, :high} -> "#{v} >= #{best}"
        {:argmin, :low} -> "#{v} < #{best}"
        {:argmin, :high} -> "#{v} <= #{best}"
      end

    if Types.float_type?(input_type) do
      "isnan(#{v}) or (not isnan(#{best}) and #{rel})"
    else
      rel
    end
  end

  @doc false
  def emit_custom_reduce(st) do
    in_dims = Tuple.to_list(st.input_shape)
    rank = length(in_dims)
    in_strides = Types.row_major_strides(st.input_shape)
    red_axes = st.axes
    kept_axes = Enum.to_list(0..(rank - 1)//1) -- red_axes

    kept_dims = Enum.map(kept_axes, &Enum.at(in_dims, &1))
    kept_strides = Types.row_major_strides(List.to_tuple(kept_dims))
    red_dims = Enum.map(red_axes, &Enum.at(in_dims, &1))
    red_strides = Types.row_major_strides(List.to_tuple(red_dims))
    red_size = Enum.reduce(red_dims, 1, &SymDim.mul(&2, &1))

    contiguous_suffix? =
      red_axes == Enum.to_list((rank - length(red_axes))..(rank - 1)//1)

    {base_expr, elem_idx_expr} =
      if contiguous_suffix? do
        {"_o * #{BufferPlan.to_mojo_int(red_size)}", "_base + _r"}
      else
        base_terms =
          kept_axes
          |> Enum.with_index()
          |> Enum.map(fn {ax, k_pos} ->
            c = Ops.coord_expr("_o", k_pos, kept_dims, kept_strides)
            s = Enum.at(in_strides, ax)
            if SymDim.static_eq?(s, 1), do: c, else: "(#{c}) * #{BufferPlan.to_mojo_int(s)}"
          end)

        base = if base_terms == [], do: "0", else: Enum.join(base_terms, " + ")

        red_terms =
          red_axes
          |> Enum.with_index()
          |> Enum.map(fn {ax, r_pos} ->
            c = Ops.coord_expr("_r", r_pos, red_dims, red_strides)
            s = Enum.at(in_strides, ax)
            if SymDim.static_eq?(s, 1), do: c, else: "(#{c}) * #{BufferPlan.to_mojo_int(s)}"
          end)

        red_off = if red_terms == [], do: "0", else: Enum.join(red_terms, " + ")
        {base, "_base + #{red_off}"}
      end

    {red_stmts, out_var} = Ops.emit_reducer_stmts(st.reducer, "_elem", "_acc", "            ")

    """
        # stage #{st.id}: custom reduce axes=#{inspect(red_axes)}
        var _init_#{st.id} = b_#{st.acc}[unsafe_offset=0]
        for _o in range(#{BufferPlan.to_mojo_int(st.size)}):
            var _base = #{base_expr}
            var _acc = _init_#{st.id}
            for _r in range(#{BufferPlan.to_mojo_int(red_size)}):
                var _elem = b_#{st.input}[unsafe_offset=#{elem_idx_expr}]
    #{red_stmts}
                _acc = #{out_var}
            b_#{st.out_node}[unsafe_offset=_o] = _acc
    """
    |> String.trim_trailing()
  end

  @doc false
  def emit_window_reduce(st) do
    in_dims = Tuple.to_list(st.input_shape)
    out_dims = Tuple.to_list(st.out_shape)
    in_strides = Types.row_major_strides(st.input_shape)
    out_strides = Types.row_major_strides(st.out_shape)
    win_dims = st.window_dims
    win_strides = Types.row_major_strides(List.to_tuple(win_dims))
    win_size = Enum.reduce(win_dims, 1, &(&1 * &2))
    rank = length(out_dims)
    acc_type = Types.compute_type(st.type)

    base_op =
      case st.op do
        :window_sum -> :sum
        :window_product -> :product
        :window_max -> :reduce_max
        :window_min -> :reduce_min
      end

    init = reduce_identity(base_op, acc_type)

    coord_decls =
      Enum.map(0..(rank - 1)//1, fn ax ->
        c = Ops.coord_expr("_o", ax, out_dims, out_strides)
        stride = Enum.at(st.strides, ax)
        {pad_lo, _pad_hi} = Enum.at(st.padding, ax)
        "        var _wb_#{ax} = (#{c}) * #{stride} - (#{pad_lo})"
      end)

    win_lines =
      Enum.flat_map(0..(rank - 1)//1, fn ax ->
        wc = Ops.coord_expr("_w", ax, win_dims, win_strides)
        dil = Enum.at(st.window_dilations, ax)
        in_d = BufferPlan.to_mojo_int(Enum.at(in_dims, ax))
        in_s = BufferPlan.to_mojo_int(Enum.at(in_strides, ax))
        pos_expr = if dil == 1, do: "_wb_#{ax} + (#{wc})", else: "_wb_#{ax} + (#{wc}) * #{dil}"

        [
          "            var _ip_#{ax} = #{pos_expr}",
          "            if _ip_#{ax} < 0 or _ip_#{ax} >= #{in_d}:",
          "                _in_b = False",
          "            else:",
          "                _src += _ip_#{ax} * #{in_s}"
        ]
      end)

    val_expr = Types.cast_expr("b_#{st.input}[unsafe_offset=_src]", st.input_type, acc_type)
    update_stmt = reduce_update(base_op, "_acc", "_wval", acc_type)
    out_val = Types.from_compute("_acc", st.type)

    ([
       "    # stage #{st.id}: #{st.op}",
       "    for _o in range(#{BufferPlan.to_mojo_int(st.size)}):"
     ] ++
       coord_decls ++
       [
         "        var _acc = #{init}",
         "        for _w in range(#{win_size}):",
         "            var _in_b = True",
         "            var _src = 0"
       ] ++
       win_lines ++
       [
         "            var _wval = #{val_expr} if _in_b else #{init}",
         "            #{update_stmt}",
         "        b_#{st.out_node}[unsafe_offset=_o] = #{out_val}"
       ])
    |> Enum.join("\n")
  end

  @doc false
  def emit_custom_window_reduce(st) do
    in_dims = Tuple.to_list(st.input_shape)
    out_dims = Tuple.to_list(st.out_shape)
    in_strides = Types.row_major_strides(st.input_shape)
    out_strides = Types.row_major_strides(st.out_shape)
    win_dims = st.window_dims
    win_strides = Types.row_major_strides(List.to_tuple(win_dims))
    win_size = Enum.reduce(win_dims, 1, &(&1 * &2))
    rank = length(out_dims)

    coord_decls =
      Enum.map(0..(rank - 1)//1, fn ax ->
        c = Ops.coord_expr("_o", ax, out_dims, out_strides)
        stride = Enum.at(st.strides, ax)
        {pad_lo, _pad_hi} = Enum.at(st.padding, ax)
        "        var _wb_#{ax} = (#{c}) * #{stride} - (#{pad_lo})"
      end)

    win_lines =
      Enum.flat_map(0..(rank - 1)//1, fn ax ->
        wc = Ops.coord_expr("_w", ax, win_dims, win_strides)
        dil = Enum.at(st.window_dilations, ax)
        in_d = BufferPlan.to_mojo_int(Enum.at(in_dims, ax))
        in_s = BufferPlan.to_mojo_int(Enum.at(in_strides, ax))
        pos_expr = if dil == 1, do: "_wb_#{ax} + (#{wc})", else: "_wb_#{ax} + (#{wc}) * #{dil}"

        [
          "            var _ip_#{ax} = #{pos_expr}",
          "            if _ip_#{ax} < 0 or _ip_#{ax} >= #{in_d}:",
          "                _in_b = False",
          "            else:",
          "                _src += _ip_#{ax} * #{in_s}"
        ]
      end)

    {red_stmts, out_var} = Ops.emit_reducer_stmts(st.reducer, "_elem", "_acc", "            ")

    ([
       "    # stage #{st.id}: custom window_reduce",
       "    var _init_#{st.id} = b_#{st.acc}[unsafe_offset=0]",
       "    for _o in range(#{BufferPlan.to_mojo_int(st.size)}):"
     ] ++
       coord_decls ++
       [
         "        var _acc = _init_#{st.id}",
         "        for _w in range(#{win_size}):",
         "            var _in_b = True",
         "            var _src = 0"
       ] ++
       win_lines ++
       [
         "            var _elem = b_#{st.input}[unsafe_offset=_src] if _in_b else _init_#{st.id}",
         red_stmts,
         "            _acc = #{out_var}",
         "        b_#{st.out_node}[unsafe_offset=_o] = _acc"
       ])
    |> Enum.join("\n")
  end

  @doc false
  def emit_window_scatter(st) do
    out_dims = Tuple.to_list(st.out_shape)
    src_dims = Tuple.to_list(st.source_shape)
    out_strides = Types.row_major_strides(st.out_shape)
    src_strides = Types.row_major_strides(st.source_shape)
    src_size = Types.shape_size(st.source_shape)
    win_dims = st.window_dims
    win_strides = Types.row_major_strides(List.to_tuple(win_dims))
    win_size = Enum.reduce(win_dims, 1, &(&1 * &2))
    rank = length(out_dims)
    in_ct = Types.compute_type(st.input_type)
    init_as_in = Types.cast_expr("_init_#{st.id}", st.type, in_ct)
    in_elem = Types.to_compute("b_#{st.input}[unsafe_offset=_flat]", st.input_type)

    wscat_add =
      if Types.fp8_type?(st.type) do
        sum_e =
          "(#{Types.to_compute("b_#{st.out_node}[unsafe_offset=_best_flat]", st.type)} + #{Types.to_compute("b_#{st.source}[unsafe_offset=_s]", st.type)})"

        "            b_#{st.out_node}[unsafe_offset=_best_flat] = #{Types.from_compute(sum_e, st.type)}"
      else
        "            b_#{st.out_node}[unsafe_offset=_best_flat] += b_#{st.source}[unsafe_offset=_s]"
      end

    anchor_decls =
      Enum.map(0..(rank - 1)//1, fn ax ->
        c = Ops.coord_expr("_s", ax, src_dims, src_strides)
        stride = Enum.at(st.strides, ax)
        {pad_lo, _pad_hi} = Enum.at(st.padding, ax)
        "        var _wb_#{ax} = (#{c}) * #{stride} - (#{pad_lo})"
      end)

    win_lines =
      Enum.flat_map(0..(rank - 1)//1, fn ax ->
        wc = Ops.coord_expr("_w", ax, win_dims, win_strides)
        out_d = BufferPlan.to_mojo_int(Enum.at(out_dims, ax))
        out_s = BufferPlan.to_mojo_int(Enum.at(out_strides, ax))

        [
          "            var _ip_#{ax} = _wb_#{ax} + (#{wc})",
          "            if _ip_#{ax} < 0 or _ip_#{ax} >= #{out_d}:",
          "                _in_b = False",
          "            else:",
          "                _flat += _ip_#{ax} * #{out_s}"
        ]
      end)

    cmp_op = if st.op == :window_scatter_max, do: ">=", else: "<="

    ([
       "    # stage #{st.id}: #{st.op}",
       "    var _init_#{st.id} = b_#{st.init_value}[unsafe_offset=0]",
       "    var _init_in_#{st.id} = #{init_as_in}",
       "    for _i in range(#{BufferPlan.to_mojo_int(st.size)}):",
       "        b_#{st.out_node}[unsafe_offset=_i] = _init_#{st.id}",
       "    for _s in range(#{BufferPlan.to_mojo_int(src_size)}):"
     ] ++
       anchor_decls ++
       [
         "        var _best_val = _init_in_#{st.id}",
         "        var _best_flat = 0",
         "        var _best_in_b = False",
         "        for _w in range(#{win_size}):",
         "            var _in_b = True",
         "            var _flat = 0"
       ] ++
       win_lines ++
       [
         "            if _in_b:",
         "                var _v = #{in_elem}",
         "                if not _best_in_b or _v #{cmp_op} _best_val:",
         "                    _best_val = _v",
         "                    _best_flat = _flat",
         "                    _best_in_b = True",
         "        if _best_in_b:",
         wscat_add
       ])
    |> Enum.join("\n")
  end

  @doc false
  def emit_sort(st) do
    dims = Tuple.to_list(st.input_shape)
    strides = Types.row_major_strides(st.input_shape)
    rank = length(dims)
    axis = st.axis
    axis_len = Enum.at(dims, axis)
    axis_stride = Enum.at(strides, axis)

    other_axes = Enum.to_list(0..(rank - 1)//1) -- [axis]
    other_dims = Enum.map(other_axes, &Enum.at(dims, &1))
    other_strides = Types.row_major_strides(List.to_tuple(other_dims))
    outer_size = Types.shape_size(List.to_tuple(other_dims))

    base_terms =
      other_axes
      |> Enum.with_index()
      |> Enum.map(fn {ax, pos} ->
        c = Ops.coord_expr("_s", pos, other_dims, other_strides)
        s = Enum.at(strides, ax)
        if SymDim.static_eq?(s, 1), do: c, else: "(#{c}) * #{BufferPlan.to_mojo_int(s)}"
      end)

    base_expr = if base_terms == [], do: "0", else: Enum.join(base_terms, " + ")

    body =
      Ops.emit_heapsort_body(
        st,
        "b_#{st.input}",
        "b_#{st.out_node}",
        base_expr,
        axis_stride,
        axis_len,
        "        "
      )

    """
        # stage #{st.id}: #{st.op} axis=#{axis} dir=#{st.direction}
        for _s in range(#{BufferPlan.to_mojo_int(outer_size)}):
    #{body}
    """
    |> String.trim_trailing()
  end

  defp scan_op_code(:sum), do: 0
  defp scan_op_code(:product), do: 1
  defp scan_op_code(:min), do: 2
  defp scan_op_code(:max), do: 3

  @doc false
  def emit_cumulative_scan(st) do
    dims = Tuple.to_list(st.input_shape)
    axis = st.axis
    outer = dims |> Enum.take(axis) |> Enum.reduce(1, &SymDim.mul(&2, &1))
    scan_len = Enum.at(dims, axis)
    inner = dims |> Enum.drop(axis + 1) |> Enum.reduce(1, &SymDim.mul(&2, &1))
    dt = Types.mojo_dtype(st.type)
    op_code = scan_op_code(st.scan_op)
    rev_str = if st.reverse, do: "True", else: "False"

    """
        # stage #{st.id}: cumulative_scan op=#{st.scan_op} axis=#{axis} reverse=#{st.reverse}
        _dfm_cpu_cumulative_scan[#{dt}, #{op_code}, #{rev_str}](b_#{st.input}, b_#{st.out_node}, #{BufferPlan.to_mojo_int(outer)}, #{BufferPlan.to_mojo_int(scan_len)}, #{BufferPlan.to_mojo_int(inner)}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx)
    """
    |> String.trim_trailing()
  end
end
