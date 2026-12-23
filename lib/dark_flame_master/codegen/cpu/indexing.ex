defmodule DarkFlameMaster.Codegen.CPU.Indexing do
  @moduledoc false

  alias DarkFlameMaster.{BufferPlan, SymDim, Types}
  alias DarkFlameMaster.Codegen.Ops

  import DarkFlameMaster.Codegen.CPU.Emit,
    only: [emit_inline_par_dispatch: 9, indent_cpu_lines: 2, indent_block: 2, term_for_coord: 5]

  ## Transpose, Slice, Concatenate

  @doc false
  def emit_transpose(st, all_nodes) do
    in_dims = Tuple.to_list(st.input_shape)
    out_dims = Tuple.to_list(st.out_shape)
    out_strides = Types.row_major_strides(st.out_shape)
    in_strides = Types.row_major_strides(st.input_shape)
    rank = length(out_dims)
    size_e = BufferPlan.to_mojo_int(st.size)

    last_two_swap? =
      rank >= 2 and st.axes == Enum.to_list(0..(rank - 3)//1) ++ [rank - 1, rank - 2]

    cond do
      last_two_swap? ->
        batch = in_dims |> Enum.take(rank - 2) |> Enum.reduce(1, &SymDim.mul(&2, &1))
        m = Enum.at(in_dims, rank - 2)
        n = Enum.at(in_dims, rank - 1)
        b_e = BufferPlan.to_mojo_int(batch)
        m_e = BufferPlan.to_mojo_int(m)
        n_e = BufferPlan.to_mojo_int(n)

        tile_loop =
          """
          for _ti in range(_rs, _re):
              var _b = _ti // _bt_#{st.id}
              var _rem = _ti % _bt_#{st.id}
              var _i0 = (_rem // _nt_#{st.id}) * 16
              var _j0 = (_rem % _nt_#{st.id}) * 16
              var _ie = min(_i0 + 16, _tm_#{st.id})
              var _je = min(_j0 + 16, _tn_#{st.id})
              var _base = _b * _tmn_#{st.id}
              for _ii in range(_i0, _ie):
                  var _src_row = _base + _ii * _tn_#{st.id}
                  for _jj in range(_j0, _je):
                      b_#{st.out_node}[unsafe_offset=_base + _jj * _tm_#{st.id} + _ii] = b_#{st.input}[unsafe_offset=_src_row + _jj]
          """
          |> String.trim_trailing()

        if SymDim.static_int?(st.size) and st.size < 16_384 do
          inline_loop =
            String.replace(
              tile_loop,
              "for _ti in range(_rs, _re):",
              "for _ti in range(_tot_t_#{st.id}):"
            )

          """
              # stage #{st.id}: tiled CPU transpose axes=#{inspect(st.axes)}
              var _tb_#{st.id} = #{b_e}
              var _tm_#{st.id} = #{m_e}
              var _tn_#{st.id} = #{n_e}
              var _tmn_#{st.id} = _tm_#{st.id} * _tn_#{st.id}
              if _tb_#{st.id} > 0 and _tmn_#{st.id} > 0:
                  var _mt_#{st.id} = (_tm_#{st.id} + 15) // 16
                  var _nt_#{st.id} = (_tn_#{st.id} + 15) // 16
                  var _bt_#{st.id} = _mt_#{st.id} * _nt_#{st.id}
                  var _tot_t_#{st.id} = _tb_#{st.id} * _bt_#{st.id}
          #{indent_cpu_lines(inline_loop, "        ")}
          """
          |> String.trim_trailing()
        else
          tr_par_block =
            emit_inline_par_dispatch(
              "tr_#{st.id}",
              all_nodes,
              [
                {"_bt_#{st.id}", :int},
                {"_nt_#{st.id}", :int},
                {"_tm_#{st.id}", :int},
                {"_tn_#{st.id}", :int},
                {"_tmn_#{st.id}", :int}
              ],
              tile_loop,
              "_tot_t_#{st.id}",
              "max(2, _tot_t_#{st.id} // (_nw_tr_#{st.id} * 8))",
              "min(_dfm_nw, max(1, _tot_t_#{st.id} // 2))",
              "_tb_#{st.id} * _tmn_#{st.id} >= 16384 and _tot_t_#{st.id} >= 4",
              "        "
            )

          """
              # stage #{st.id}: tiled CPU transpose axes=#{inspect(st.axes)}
              var _tb_#{st.id} = #{b_e}
              var _tm_#{st.id} = #{m_e}
              var _tn_#{st.id} = #{n_e}
              var _tmn_#{st.id} = _tm_#{st.id} * _tn_#{st.id}
              if _tb_#{st.id} > 0 and _tmn_#{st.id} > 0:
                  var _mt_#{st.id} = (_tm_#{st.id} + 15) // 16
                  var _nt_#{st.id} = (_tn_#{st.id} + 15) // 16
                  var _bt_#{st.id} = _mt_#{st.id} * _nt_#{st.id}
                  var _tot_t_#{st.id} = _tb_#{st.id} * _bt_#{st.id}
          #{tr_par_block}
          """
          |> String.trim_trailing()
        end

      SymDim.static_int?(st.size) and st.size < 16_384 ->
        src_terms =
          st.axes
          |> Enum.with_index()
          |> Enum.map(fn {in_ax, out_ax} ->
            term_for_coord("_o", out_ax, out_dims, out_strides, Enum.at(in_strides, in_ax))
          end)

        src_expr = if src_terms == [], do: "0", else: Enum.join(src_terms, " + ")

        """
            # stage #{st.id}: transpose axes=#{inspect(st.axes)}
            for _o in range(#{size_e}):
                b_#{st.out_node}[unsafe_offset=_o] = b_#{st.input}[unsafe_offset=#{src_expr}]
        """
        |> String.trim_trailing()

      true ->
        src_terms =
          st.axes
          |> Enum.with_index()
          |> Enum.map(fn {in_ax, out_ax} ->
            term_for_coord("_o", out_ax, out_dims, out_strides, Enum.at(in_strides, in_ax))
          end)

        src_expr = if src_terms == [], do: "0", else: Enum.join(src_terms, " + ")

        gen_loop =
          """
          for _o in range(_rs, _re):
              b_#{st.out_node}[unsafe_offset=_o] = b_#{st.input}[unsafe_offset=#{src_expr}]
          """
          |> String.trim_trailing()

        tr_gen_block =
          emit_inline_par_dispatch(
            "trg_#{st.id}",
            all_nodes,
            [],
            gen_loop,
            "_tsz_#{st.id}",
            "max(4096, _tsz_#{st.id} // (_nw_trg_#{st.id} * 8))",
            "min(_dfm_nw, max(1, _tsz_#{st.id} // 4096))",
            "_tsz_#{st.id} >= 16384",
            "        "
          )

        """
            # stage #{st.id}: parallel CPU transpose axes=#{inspect(st.axes)}
            var _tsz_#{st.id} = #{size_e}
            if _tsz_#{st.id} > 0:
        #{tr_gen_block}
        """
        |> String.trim_trailing()
    end
  end

  @doc false
  def emit_slice(st) do
    out_dims = Tuple.to_list(st.out_shape)
    in_dims = Tuple.to_list(st.input_shape)
    out_strides = Types.row_major_strides(st.out_shape)
    in_strides = Types.row_major_strides(st.input_shape)

    {start_preambles, start_exprs} =
      st.starts
      |> Enum.with_index()
      |> Enum.map(fn {spec, ax} ->
        in_d = BufferPlan.to_mojo_int(Enum.at(in_dims, ax))
        len = BufferPlan.to_mojo_int(Enum.at(st.lengths, ax))
        max_s = "max(0, #{in_d} - #{len})"

        case spec do
          {:static, s} ->
            {nil, {:static, s}}

          {:clamped_static, v} ->
            var = "_sl_#{st.id}_#{ax}"
            {"    var #{var} = min(max(#{BufferPlan.to_mojo_int(v)}, 0), #{max_s})", {:var, var}}

          {:dynamic, sid} ->
            var = "_sl_#{st.id}_#{ax}"
            st_type = Map.fetch!(st.dyn_start_types, sid)
            clamped = Ops.emit_clamped_index("b_#{sid}[unsafe_offset=0]", st_type, max_s)
            {"    var #{var} = #{clamped}", {:var, var}}
        end
      end)
      |> Enum.unzip()

    src_terms =
      Enum.with_index(out_dims, fn _dim, ax ->
        c = Ops.coord_expr("_o", ax, out_dims, out_strides)
        step = Enum.at(st.strides, ax)
        in_stride = Enum.at(in_strides, ax)

        coord =
          case Enum.at(start_exprs, ax) do
            {:static, s} ->
              cond do
                SymDim.static_eq?(s, 0) and SymDim.static_eq?(step, 1) ->
                  c

                SymDim.static_eq?(s, 0) ->
                  "(#{c}) * #{BufferPlan.to_mojo_int(step)}"

                SymDim.static_eq?(step, 1) ->
                  "(#{BufferPlan.to_mojo_int(s)} + (#{c}))"

                true ->
                  "(#{BufferPlan.to_mojo_int(s)} + (#{c}) * #{BufferPlan.to_mojo_int(step)})"
              end

            {:var, var} ->
              if SymDim.static_eq?(step, 1),
                do: "(#{var} + (#{c}))",
                else: "(#{var} + (#{c}) * #{BufferPlan.to_mojo_int(step)})"
          end

        if SymDim.static_eq?(in_stride, 1),
          do: coord,
          else: "(#{coord}) * #{BufferPlan.to_mojo_int(in_stride)}"
      end)

    src_expr = if src_terms == [], do: "0", else: Enum.join(src_terms, " + ")
    preamble = start_preambles |> Enum.reject(&is_nil/1) |> Enum.join("\n")

    lines =
      [
        "    # stage #{st.id}: slice",
        if(preamble != "", do: preamble),
        "    for _o in range(#{BufferPlan.to_mojo_int(st.size)}):",
        "        b_#{st.out_node}[unsafe_offset=_o] = b_#{st.input}[unsafe_offset=#{src_expr}]"
      ]
      |> Enum.reject(&is_nil/1)

    Enum.join(lines, "\n")
  end

  @doc false
  def emit_put_slice(st) do
    out_dims = Tuple.to_list(st.out_shape)
    slice_dims = Tuple.to_list(st.slice_shape)
    out_strides = Types.row_major_strides(st.out_shape)
    slice_strides = Types.row_major_strides(st.slice_shape)
    rank = length(out_dims)
    bw = Types.byte_width(st.type)

    if rank == 0 do
      """
          # stage #{st.id}: put_slice (scalar)
          b_#{st.out_node}[unsafe_offset=0] = b_#{st.slice}[unsafe_offset=0]
      """
      |> String.trim_trailing()
    else
      size_e = BufferPlan.to_mojo_int(st.size)
      slice_size = Types.shape_size(st.slice_shape)
      slice_size_e = BufferPlan.to_mojo_int(slice_size)

      start_decls =
        st.starts
        |> Enum.with_index()
        |> Enum.map(fn {spec, ax} ->
          td = BufferPlan.to_mojo_int(Enum.at(out_dims, ax))
          sd = BufferPlan.to_mojo_int(Enum.at(slice_dims, ax))
          max_s = "max(0, #{td} - #{sd})"

          case spec do
            {:static, v} ->
              "    var _ps_#{st.id}_#{ax} = min(max(#{BufferPlan.to_mojo_int(v)}, 0), #{max_s})"

            {:dynamic, sid} ->
              st_type = Map.fetch!(st.dyn_start_types, sid)
              clamped = Ops.emit_clamped_index("b_#{sid}[unsafe_offset=0]", st_type, max_s)
              "    var _ps_#{st.id}_#{ax} = #{clamped}"
          end
        end)

      # Check if the slice occupies one contiguous byte span in the target buffer:
      # all leading axes before the first split axis have slice_dim == 1,
      # and all trailing axes after that split axis match out_dim exactly.
      contiguous_slice? =
        case Enum.find_index(Enum.zip(slice_dims, out_dims), fn {sd, td} -> sd != td end) do
          nil ->
            true

          diff_ax ->
            Enum.all?(0..(diff_ax - 1)//1, fn ax ->
              SymDim.static_eq?(Enum.at(slice_dims, ax), 1)
            end) and
              Enum.all?((diff_ax + 1)..(rank - 1)//1, fn ax ->
                Enum.at(slice_dims, ax) == Enum.at(out_dims, ax)
              end)
        end

      base_copy_lines = [
        "    var _ptot_#{st.id} = #{size_e}",
        "    if _ptot_#{st.id} > 0 and Int(b_#{st.out_node}) != Int(b_#{st.target}):",
        "        _dfm_cpu_par_copy(b_#{st.out_node}.unsafe_bitcast[UInt8](), b_#{st.target}.unsafe_bitcast[UInt8](), _ptot_#{st.id} * #{bw}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx)"
      ]

      slice_write_lines =
        if contiguous_slice? do
          off_terms =
            Enum.map(0..(rank - 1)//1, fn ax ->
              os = Enum.at(out_strides, ax)

              if SymDim.static_eq?(os, 1),
                do: "_ps_#{st.id}_#{ax}",
                else: "_ps_#{st.id}_#{ax} * #{BufferPlan.to_mojo_int(os)}"
            end)

          off_expr = Enum.join(off_terms, " + ")

          [
            "    var _pssz_#{st.id} = #{slice_size_e}",
            "    if _pssz_#{st.id} > 0:",
            "        var _poff_#{st.id} = #{off_expr}",
            "        _ = external_call[\"memmove\", Int](Int(b_#{st.out_node}) + _poff_#{st.id} * #{bw}, Int(b_#{st.slice}), _pssz_#{st.id} * #{bw})"
          ]
        else
          dst_terms =
            Enum.map(0..(rank - 1)//1, fn ax ->
              c = Ops.coord_expr("_si", ax, slice_dims, slice_strides)
              os = Enum.at(out_strides, ax)
              coord = "(_ps_#{st.id}_#{ax} + (#{c}))"

              if SymDim.static_eq?(os, 1),
                do: coord,
                else: "#{coord} * #{BufferPlan.to_mojo_int(os)}"
            end)

          dst_expr = Enum.join(dst_terms, " + ")

          [
            "    for _si in range(#{slice_size_e}):",
            "        b_#{st.out_node}[unsafe_offset=#{dst_expr}] = b_#{st.slice}[unsafe_offset=_si]"
          ]
        end

      (["    # stage #{st.id}: put_slice"] ++
         start_decls ++ base_copy_lines ++ slice_write_lines)
      |> Enum.join("\n")
    end
  end

  @doc false
  def emit_reverse(st) do
    dims = Tuple.to_list(st.out_shape)
    strides = Types.row_major_strides(st.out_shape)
    rev_set = MapSet.new(st.axes)

    src_terms =
      dims
      |> Enum.with_index()
      |> Enum.map(fn {d, ax} ->
        c = Ops.coord_expr("_o", ax, dims, strides)

        coord =
          if MapSet.member?(rev_set, ax),
            do: "(#{BufferPlan.to_mojo_int(d)} - 1 - (#{c}))",
            else: c

        s = Enum.at(strides, ax)
        if SymDim.static_eq?(s, 1), do: coord, else: "(#{coord}) * #{BufferPlan.to_mojo_int(s)}"
      end)

    src_expr = if src_terms == [], do: "0", else: Enum.join(src_terms, " + ")

    """
        # stage #{st.id}: reverse axes=#{inspect(st.axes)}
        for _o in range(#{BufferPlan.to_mojo_int(st.size)}):
            b_#{st.out_node}[unsafe_offset=_o] = b_#{st.input}[unsafe_offset=#{src_expr}]
    """
    |> String.trim_trailing()
  end

  @doc false
  def emit_pad(st) do
    out_dims = Tuple.to_list(st.out_shape)
    in_dims = Tuple.to_list(st.input_shape)
    out_strides = Types.row_major_strides(st.out_shape)
    in_strides = Types.row_major_strides(st.input_shape)
    rank = length(out_dims)

    if rank == 0 do
      """
          # stage #{st.id}: pad (scalar)
          b_#{st.out_node}[unsafe_offset=0] = b_#{st.input}[unsafe_offset=0]
      """
      |> String.trim_trailing()
    else
      axis_lines =
        st.padding_config
        |> Enum.with_index()
        |> Enum.flat_map(fn {{low, _high, interior}, ax} ->
          c = Ops.coord_expr("_o", ax, out_dims, out_strides)
          in_d = BufferPlan.to_mojo_int(Enum.at(in_dims, ax))
          in_s = BufferPlan.to_mojo_int(Enum.at(in_strides, ax))

          if interior == 0 do
            [
              "        var _pd_#{ax} = (#{c}) - (#{low})",
              "        if _pd_#{ax} < 0 or _pd_#{ax} >= #{in_d}:",
              "            _in_bounds = False",
              "        else:",
              "            _src_flat += _pd_#{ax} * #{in_s}"
            ]
          else
            step = interior + 1

            [
              "        var _pd_#{ax} = (#{c}) - (#{low})",
              "        if _pd_#{ax} < 0 or (_pd_#{ax} % #{step}) != 0 or (_pd_#{ax} // #{step}) >= #{in_d}:",
              "            _in_bounds = False",
              "        else:",
              "            _src_flat += (_pd_#{ax} // #{step}) * #{in_s}"
            ]
          end
        end)

      ([
         "    # stage #{st.id}: pad",
         "    var _pv_#{st.id} = b_#{st.pad_value}[unsafe_offset=0]",
         "    for _o in range(#{BufferPlan.to_mojo_int(st.size)}):",
         "        var _in_bounds = True",
         "        var _src_flat = 0"
       ] ++
         axis_lines ++
         [
           "        if _in_bounds:",
           "            b_#{st.out_node}[unsafe_offset=_o] = b_#{st.input}[unsafe_offset=_src_flat]",
           "        else:",
           "            b_#{st.out_node}[unsafe_offset=_o] = _pv_#{st.id}"
         ])
      |> Enum.join("\n")
    end
  end

  @doc false
  def emit_gather(st) do
    in_size = Types.shape_size(st.input_shape)

    cond do
      SymDim.static_eq?(st.size, 0) ->
        "    # stage #{st.id}: empty gather axes=#{inspect(st.axes)}"

      SymDim.static_eq?(in_size, 0) ->
        zero_lit = Types.format_literal(0, st.type)

        """
            # stage #{st.id}: gather from empty input axes=#{inspect(st.axes)}
            for _o in range(#{BufferPlan.to_mojo_int(st.size)}):
                b_#{st.out_node}[unsafe_offset=_o] = #{zero_lit}
        """
        |> String.trim_trailing()

      true ->
        in_dims = Tuple.to_list(st.input_shape)
        in_strides = Types.row_major_strides(st.input_shape)
        k = length(st.axes)
        rem_axes = Enum.to_list(0..(length(in_dims) - 1)//1) -- st.axes
        rem_dims = Enum.map(rem_axes, &Enum.at(in_dims, &1))
        rem_strides = Types.row_major_strides(List.to_tuple(rem_dims))
        slice_elems = Types.shape_size(List.to_tuple(rem_dims))

        batch_expr =
          if SymDim.static_eq?(slice_elems, 1),
            do: "_o",
            else: "_o // #{BufferPlan.to_mojo_int(slice_elems)}"

        rem_expr =
          if rem_axes == [],
            do: nil,
            else: "_o % #{BufferPlan.to_mojo_int(slice_elems)}"

        idx_lines =
          st.axes
          |> Enum.with_index()
          |> Enum.map(fn {ax, j} ->
            in_d = BufferPlan.to_mojo_int(Enum.at(in_dims, ax))
            in_s = BufferPlan.to_mojo_int(Enum.at(in_strides, ax))

            clamped =
              Ops.emit_clamped_index(
                "b_#{st.indices}[unsafe_offset=_batch * #{k} + #{j}]",
                st.indices_type,
                "max(0, #{in_d} - 1)"
              )

            "        var _gi_#{j} = #{clamped}\n        _src_flat += _gi_#{j} * #{in_s}"
          end)

        rem_lines =
          rem_axes
          |> Enum.with_index()
          |> Enum.map(fn {ax, r_pos} ->
            c = Ops.coord_expr("_rem", r_pos, rem_dims, rem_strides)
            in_s = Enum.at(in_strides, ax)

            if SymDim.static_eq?(in_s, 1),
              do: "        _src_flat += #{c}",
              else: "        _src_flat += (#{c}) * #{BufferPlan.to_mojo_int(in_s)}"
          end)

        gather_loop =
          ([
             "    for _o in range(#{BufferPlan.to_mojo_int(st.size)}):",
             "        var _batch = #{batch_expr}",
             if(rem_expr, do: "        var _rem = #{rem_expr}"),
             "        var _src_flat = 0"
           ] ++
             idx_lines ++
             rem_lines ++
             [
               "        b_#{st.out_node}[unsafe_offset=_o] = b_#{st.input}[unsafe_offset=_src_flat]"
             ])
          |> Enum.reject(&is_nil/1)
          |> Enum.join("\n")

        if SymDim.static_gt?(in_size, 0) do
          "    # stage #{st.id}: gather axes=#{inspect(st.axes)}\n" <> gather_loop
        else
          zero_lit = Types.format_literal(0, st.type)

          """
              # stage #{st.id}: gather axes=#{inspect(st.axes)}
              if #{BufferPlan.to_mojo_int(in_size)} <= 0:
                  for _o in range(#{BufferPlan.to_mojo_int(st.size)}):
                      b_#{st.out_node}[unsafe_offset=_o] = #{zero_lit}
              else:
          #{indent_block(gather_loop, "    ")}
          """
          |> String.trim_trailing()
        end
    end
  end

  @doc false
  def emit_indexed_scatter(st) do
    out_dims = Tuple.to_list(st.out_shape)
    out_strides = Types.row_major_strides(st.out_shape)
    k = length(st.axes)
    n_updates = elem(st.indices_shape, 0)
    rem_axes = Enum.to_list(0..(length(out_dims) - 1)//1) -- st.axes
    rem_dims = Enum.map(rem_axes, &Enum.at(out_dims, &1))
    rem_strides = Types.row_major_strides(List.to_tuple(rem_dims))
    slice_elems = Types.shape_size(List.to_tuple(rem_dims))

    idx_lines =
      st.axes
      |> Enum.with_index()
      |> Enum.flat_map(fn {ax, j} ->
        out_d = BufferPlan.to_mojo_int(Enum.at(out_dims, ax))
        out_s = BufferPlan.to_mojo_int(Enum.at(out_strides, ax))

        {decl, oob_cond} =
          Ops.emit_scatter_index_guard(
            "b_#{st.indices}[unsafe_offset=_u * #{k} + #{j}]",
            st.indices_type,
            out_d,
            "_si_#{j}",
            "        "
          )

        [
          "        #{decl}",
          "        if #{oob_cond}:",
          "            _ok = False",
          "        else:",
          "            _base += _si_#{j} * #{out_s}"
        ]
      end)

    rem_terms =
      rem_axes
      |> Enum.with_index()
      |> Enum.map(fn {ax, r_pos} ->
        c = Ops.coord_expr("_r", r_pos, rem_dims, rem_strides)
        s = Enum.at(out_strides, ax)
        if SymDim.static_eq?(s, 1), do: c, else: "(#{c}) * #{BufferPlan.to_mojo_int(s)}"
      end)

    rem_off = if rem_terms == [], do: "0", else: Enum.join(rem_terms, " + ")

    upd_idx =
      if SymDim.static_eq?(slice_elems, 1),
        do: "_u",
        else: "_u * #{BufferPlan.to_mojo_int(slice_elems)} + _r"

    write_stmt =
      case st.op do
        :indexed_add ->
          if Types.fp8_type?(st.type) do
            sum_e =
              "(#{Types.to_compute("b_#{st.out_node}[unsafe_offset=_base + #{rem_off}]", st.type)} + #{Types.to_compute("b_#{st.updates}[unsafe_offset=#{upd_idx}]", st.type)})"

            "                b_#{st.out_node}[unsafe_offset=_base + #{rem_off}] = #{Types.from_compute(sum_e, st.type)}"
          else
            "                b_#{st.out_node}[unsafe_offset=_base + #{rem_off}] = b_#{st.out_node}[unsafe_offset=_base + #{rem_off}] + b_#{st.updates}[unsafe_offset=#{upd_idx}]"
          end

        :indexed_put ->
          "                b_#{st.out_node}[unsafe_offset=_base + #{rem_off}] = b_#{st.updates}[unsafe_offset=#{upd_idx}]"
      end

    ([
       "    # stage #{st.id}: #{st.op} axes=#{inspect(st.axes)}",
       "    for _i in range(#{BufferPlan.to_mojo_int(st.size)}):",
       "        b_#{st.out_node}[unsafe_offset=_i] = b_#{st.target}[unsafe_offset=_i]",
       "    for _u in range(#{BufferPlan.to_mojo_int(n_updates)}):",
       "        var _ok = True",
       "        var _base = 0"
     ] ++
       idx_lines ++
       [
         "        if _ok:",
         "            for _r in range(#{BufferPlan.to_mojo_int(slice_elems)}):",
         write_stmt
       ])
    |> Enum.join("\n")
  end

  @doc false
  def emit_concatenate(st) do
    out_strides = Types.row_major_strides(st.out_shape)
    axis = st.axis

    {blocks, _offset} =
      Enum.map_reduce(st.inputs, 0, fn inp, axis_offset ->
        in_dims = Tuple.to_list(inp.shape)
        in_strides = Types.row_major_strides(inp.shape)
        in_size = Types.shape_size(inp.shape)
        axis_len = Enum.at(in_dims, axis)

        dst_terms =
          Enum.with_index(in_dims, fn _d, ax ->
            c = Ops.coord_expr("_i", ax, in_dims, in_strides)

            shifted =
              if ax == axis and not SymDim.static_eq?(axis_offset, 0),
                do: "(#{c} + #{BufferPlan.to_mojo_int(axis_offset)})",
                else: c

            os = Enum.at(out_strides, ax)

            if SymDim.static_eq?(os, 1),
              do: shifted,
              else: "(#{shifted}) * #{BufferPlan.to_mojo_int(os)}"
          end)

        dst_expr = if dst_terms == [], do: "0", else: Enum.join(dst_terms, " + ")
        val_expr = Types.cast_expr("b_#{inp.id}[unsafe_offset=_i]", inp.type, st.type)

        block =
          """
              for _i in range(#{BufferPlan.to_mojo_int(in_size)}):
                  b_#{st.out_node}[unsafe_offset=#{dst_expr}] = #{val_expr}
          """
          |> String.trim_trailing()

        {block, SymDim.add(axis_offset, axis_len)}
      end)

    "    # stage #{st.id}: concatenate axis=#{axis}\n" <> Enum.join(blocks, "\n")
  end
end
