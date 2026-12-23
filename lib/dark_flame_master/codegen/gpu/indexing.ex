defmodule DarkFlameMaster.Codegen.GPU.Indexing do
  @moduledoc false

  alias DarkFlameMaster.{BufferPlan, SymDim, Types}
  alias DarkFlameMaster.Codegen.Ops

  import DarkFlameMaster.Codegen.GPU.Common

  @block_1d 256
  @vec_width 4

  @doc false
  def collect_stage_scatter_intervals({:window_scatter, st}, idx) do
    if not SymDim.static_eq?(st.size, 0) and scatter_f32_atomic?(st.type) do
      bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(st.size), 4), 256)
      [{{:scatter, st.id, :acc}, idx, idx, bytes}]
    else
      []
    end
  end

  def collect_stage_scatter_intervals({:indexed_scatter, st}, idx) do
    if not SymDim.static_eq?(st.size, 0) and st.op == :indexed_add and
         scatter_f32_atomic?(st.type) do
      bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(st.size), 4), 256)
      [{{:scatter, st.id, :acc}, idx, idx, bytes}]
    else
      []
    end
  end

  def collect_stage_scatter_intervals(_stage, _idx), do: []

  defp collapse_transpose(input_shape, axes) do
    in_dims = Tuple.to_list(input_shape)

    non_one =
      in_dims
      |> Enum.with_index()
      |> Enum.reject(fn {d, _i} -> SymDim.static_eq?(d, 1) end)

    old_to_new =
      non_one
      |> Enum.with_index()
      |> Map.new(fn {{_d, old_i}, new_i} -> {old_i, new_i} end)

    dims1 = Enum.map(non_one, &elem(&1, 0))
    axes1 = for a <- axes, Map.has_key?(old_to_new, a), do: Map.fetch!(old_to_new, a)

    runs =
      Enum.reduce(axes1, [], fn ax, acc ->
        case acc do
          [[prev | _] = run | rest] when ax == prev + 1 -> [[ax | run] | rest]
          _ -> [[ax] | acc]
        end
      end)
      |> Enum.map(&Enum.reverse/1)
      |> Enum.reverse()

    sorted_runs = Enum.sort_by(runs, &hd/1)
    run_to_id = sorted_runs |> Enum.with_index() |> Map.new()

    merged_dims =
      Enum.map(sorted_runs, fn run ->
        Enum.reduce(run, 1, fn ax, prod -> SymDim.mul(prod, Enum.at(dims1, ax)) end)
      end)

    merged_axes = Enum.map(runs, &Map.fetch!(run_to_id, &1))
    {merged_dims, merged_axes}
  end

  @doc false
  def emit_gpu_transpose(st) do
    kname = "_gpu_stage_#{st.id}"
    sc = Types.mojo_scalar(st.type)
    {c_in_dims, c_axes} = collapse_transpose(st.input_shape, st.axes)
    c_rank = length(c_axes)

    cond do
      SymDim.static_eq?(st.size, 0) ->
        {"", ""}

      not Types.complex_type?(st.type) and c_axes in [[1, 0], [0, 2, 1]] ->
        {b_dim, r_dim, c_dim} =
          case c_axes do
            [1, 0] -> {1, Enum.at(c_in_dims, 0), Enum.at(c_in_dims, 1)}
            [0, 2, 1] -> {Enum.at(c_in_dims, 0), Enum.at(c_in_dims, 1), Enum.at(c_in_dims, 2)}
          end

        launch =
          emit_tiled_transpose_launch(
            st.type,
            "d_#{st.input}",
            "d_#{st.out_node}",
            b_dim,
            r_dim,
            c_dim
          )
          |> guard_launch([b_dim, r_dim, c_dim])

        {"", launch}

      true ->
        out_dims = Tuple.to_list(st.out_shape)
        out_strides = Types.row_major_strides(st.out_shape)
        in_strides = Types.row_major_strides(st.input_shape)

        src_terms =
          st.axes
          |> Enum.with_index()
          |> Enum.map(fn {in_ax, out_ax} ->
            c = Ops.coord_expr("_o", out_ax, out_dims, out_strides)
            s = Enum.at(in_strides, in_ax)
            if SymDim.static_eq?(s, 1), do: c, else: "(#{c}) * #{BufferPlan.to_mojo_int(s)}"
          end)

        src_expr = if src_terms == [], do: "0", else: Enum.join(src_terms, " + ")

        # Vectorize 128-bit copy whenever the collapsed innermost axis stays contiguous and divisible.
        last_inner = if c_rank >= 1, do: Enum.at(c_in_dims, c_rank - 1), else: 1
        max_w = max(1, div(16, Types.byte_width(st.type)))

        vec_w =
          if not Types.complex_type?(st.type) and c_rank >= 1 and
               List.last(c_axes) == c_rank - 1 and SymDim.static_int?(last_inner) do
            [max_w, 8, 4, 2]
            |> Enum.uniq()
            |> Enum.filter(&(&1 <= max_w and &1 >= 2))
            |> Enum.find(fn w ->
              rem(last_inner, w) == 0 and SymDim.divisible_by?(st.size, w)
            end)
          else
            nil
          end

        if vec_w do
          {:ok, n_vecs} = SymDim.div_exact(st.size, vec_w)
          grid = BufferPlan.to_mojo_int(SymDim.ceil_div(n_vecs, @block_1d))

          body =
            """
                var _o = Int(block_idx.x * block_dim.x + thread_idx.x) * #{vec_w}
                if _o < #{BufferPlan.to_mojo_int(st.size)}:
                    b_out.unsafe_store[width=#{vec_w}](_o, b_in.unsafe_load[width=#{vec_w}](#{src_expr}))
            """
            |> String.trim_trailing()

          {params, call_args} =
            with_dim_params(
              [
                "    b_in: Pointer[#{sc}, MutAnyOrigin],",
                "    b_out: Pointer[#{sc}, MutAnyOrigin],"
              ],
              ["d_#{st.input}", "d_#{st.out_node}"],
              body
            )

          kernel =
            """
            def #{kname}(
            #{Enum.join(params, "\n")}
            ):
            #{body}
            """
            |> String.trim_trailing()

          launch =
            "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=#{@block_1d})"
            |> guard_launch([st.size])

          {kernel, launch}
        else
          body =
            """
                var _o = Int(block_idx.x * block_dim.x + thread_idx.x)
                if _o < #{BufferPlan.to_mojo_int(st.size)}:
                    b_out[unsafe_offset=_o] = b_in[unsafe_offset=#{src_expr}]
            """
            |> String.trim_trailing()

          {params, call_args} =
            with_dim_params(
              [
                "    b_in: Pointer[#{sc}, MutAnyOrigin],",
                "    b_out: Pointer[#{sc}, MutAnyOrigin],"
              ],
              [dev_arg(st.input, st.type), dev_arg(st.out_node, st.type)],
              body
            )

          kernel =
            """
            def #{kname}(
            #{Enum.join(params, "\n")}
            ):
            #{body}
            """
            |> String.trim_trailing()

          grid = BufferPlan.to_mojo_int(SymDim.ceil_div(st.size, @block_1d))

          launch =
            "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=#{@block_1d})"
            |> guard_launch([st.size])

          {kernel, launch}
        end
    end
  end

  @doc false
  def emit_gpu_slice(st) do
    kname = "_gpu_stage_#{st.id}"
    sc = Types.mojo_scalar(st.type)
    out_dims = Tuple.to_list(st.out_shape)
    in_dims = Tuple.to_list(st.input_shape)
    out_strides = Types.row_major_strides(st.out_shape)
    in_strides = Types.row_major_strides(st.input_shape)
    rank = length(out_dims)

    unit_stride? = rank >= 1 and Enum.all?(st.strides, &SymDim.static_eq?(&1, 1))

    slab_info =
      if unit_stride? do
        split_ax =
          0..(rank - 1)//1
          |> Enum.reverse()
          |> Enum.find(0, fn ax ->
            not (Enum.at(st.starts, ax) == {:static, 0} and
                   Enum.at(st.lengths, ax) == Enum.at(in_dims, ax))
          end)

        inner_dims = Enum.drop(out_dims, split_ax)
        outer_dims = Enum.take(out_dims, split_ax)
        inner_size = Enum.reduce(inner_dims, 1, &SymDim.mul(&2, &1))
        outer_rows = Enum.reduce(outer_dims, 1, &SymDim.mul(&2, &1))

        vec4_cols =
          if not Types.complex_type?(st.type) and SymDim.divisible_by?(inner_size, @vec_width) do
            case SymDim.div_exact(inner_size, @vec_width) do
              {:ok, n_vecs} -> n_vecs
              :error -> nil
            end
          else
            nil
          end

        use_slab? =
          SymDim.static_eq?(outer_rows, 1) or
            vec4_cols != nil or
            not SymDim.static_int?(inner_size) or
            inner_size >= 16

        if use_slab? do
          {split_ax, outer_dims, outer_rows, inner_size, vec4_cols}
        else
          nil
        end
      else
        nil
      end

    {body, grid, tpb, launch_guards} =
      case slab_info do
        {split_ax, outer_dims, outer_rows, inner_size, vec4_cols} ->
          col_items = if vec4_cols != nil, do: vec4_cols, else: inner_size

          tpb =
            if SymDim.static_int?(col_items) and col_items > 0 do
              min(@block_1d, max(32, next_pow2(col_items)))
            else
              @block_1d
            end

          grid_x = BufferPlan.to_mojo_int(SymDim.ceil_div(col_items, tpb))
          inner_e = BufferPlan.to_mojo_int(inner_size)

          col_decl =
            if vec4_cols != nil,
              do: "    var _col = Int(block_idx.x * block_dim.x + thread_idx.x) * #{@vec_width}",
              else: "    var _col = Int(block_idx.x * block_dim.x + thread_idx.x)"

          {start_decls, start_vals} =
            0..split_ax//1
            |> Enum.map(fn ax ->
              in_d = BufferPlan.to_mojo_int(Enum.at(in_dims, ax))
              len = BufferPlan.to_mojo_int(Enum.at(st.lengths, ax))
              max_s = "max(0, #{in_d} - #{len})"

              case Enum.at(st.starts, ax) do
                {:static, s} ->
                  {nil, {:static, s}}

                {:clamped_static, v} ->
                  var = "_sl_#{ax}"

                  {"        var #{var} = min(max(#{BufferPlan.to_mojo_int(v)}, 0), #{max_s})",
                   {:var, var}}

                {:dynamic, sid} ->
                  var = "_sl_#{ax}"
                  st_type = Map.fetch!(st.dyn_start_types, sid)
                  clamped = Ops.emit_clamped_index("b_s_#{sid}[unsafe_offset=0]", st_type, max_s)
                  {"        var #{var} = #{clamped}", {:var, var}}
              end
            end)
            |> Enum.unzip()

          decls = Enum.reject(start_decls, &is_nil/1)

          emit_copy = fn dst_off, src_off, ind ->
            if vec4_cols != nil do
              load_e = emit_vec_load("b_in", src_off, st.type, @vec_width)
              "#{ind}#{emit_vec_store("b_out", dst_off, load_e, st.type, @vec_width)}"
            else
              "#{ind}b_out[unsafe_offset=#{dst_off}] = b_in[unsafe_offset=#{src_off}]"
            end
          end

          if SymDim.static_eq?(outer_rows, 1) do
            base_terms =
              0..split_ax//1
              |> Enum.flat_map(fn ax ->
                in_st = Enum.at(in_strides, ax)

                case Enum.at(start_vals, ax) do
                  {:static, s} ->
                    cond do
                      SymDim.static_eq?(s, 0) ->
                        []

                      SymDim.static_eq?(in_st, 1) ->
                        [BufferPlan.to_mojo_int(s)]

                      true ->
                        ["(#{BufferPlan.to_mojo_int(s)}) * #{BufferPlan.to_mojo_int(in_st)}"]
                    end

                  {:var, var} ->
                    if SymDim.static_eq?(in_st, 1),
                      do: [var],
                      else: ["(#{var}) * #{BufferPlan.to_mojo_int(in_st)}"]
                end
              end)

            {base_lines, src_off} =
              case base_terms do
                [] -> {[], "_col"}
                terms -> {["        var _sbase = #{Enum.join(terms, " + ")}"], "_sbase + _col"}
              end

            b =
              ([col_decl, "    if _col < #{inner_e}:"] ++
                 decls ++ base_lines ++ [emit_copy.("_col", src_off, "        ")])
              |> Enum.join("\n")

            {b, grid_x, tpb, [inner_size]}
          else
            outer_strides_out = Types.row_major_strides(List.to_tuple(outer_dims))
            rows_e = BufferPlan.to_mojo_int(outer_rows)
            split_in_st = Enum.at(in_strides, split_ax)

            split_off_expr =
              case Enum.at(start_vals, split_ax) do
                {:static, s} ->
                  cond do
                    SymDim.static_eq?(s, 0) ->
                      nil

                    SymDim.static_eq?(split_in_st, 1) ->
                      BufferPlan.to_mojo_int(s)

                    true ->
                      "(#{BufferPlan.to_mojo_int(s)}) * #{BufferPlan.to_mojo_int(split_in_st)}"
                  end

                {:var, var} ->
                  if SymDim.static_eq?(split_in_st, 1),
                    do: var,
                    else: "(#{var}) * #{BufferPlan.to_mojo_int(split_in_st)}"
              end

            split_decl =
              if split_off_expr != nil,
                do: ["        var _koff = #{split_off_expr}"],
                else: []

            row_in_terms =
              0..(split_ax - 1)//1
              |> Enum.flat_map(fn ax ->
                c = Ops.coord_expr("_row", ax, outer_dims, outer_strides_out)
                in_st = Enum.at(in_strides, ax)

                coord =
                  case Enum.at(start_vals, ax) do
                    {:static, s} ->
                      cond do
                        SymDim.static_eq?(s, 0) and c == "0" -> nil
                        SymDim.static_eq?(s, 0) -> c
                        c == "0" -> BufferPlan.to_mojo_int(s)
                        true -> "(#{BufferPlan.to_mojo_int(s)} + (#{c}))"
                      end

                    {:var, var} ->
                      if c == "0", do: var, else: "(#{var} + (#{c}))"
                  end

                case coord do
                  nil ->
                    []

                  expr ->
                    if SymDim.static_eq?(in_st, 1),
                      do: [expr],
                      else: ["(#{expr}) * #{BufferPlan.to_mojo_int(in_st)}"]
                end
              end)

            row_in_expr =
              case row_in_terms do
                [] -> "0"
                terms -> Enum.join(terms, " + ")
              end

            src_off =
              if split_off_expr != nil,
                do: "_rin + _koff + _col",
                else: "_rin + _col"

            if SymDim.static_int?(outer_rows) and outer_rows <= 65_535 do
              b =
                ([col_decl, "    if _col < #{inner_e}:"] ++
                   decls ++
                   split_decl ++
                   [
                     "        var _row = Int(block_idx.y)",
                     "        var _rin = #{row_in_expr}",
                     emit_copy.("_row * #{inner_e} + _col", src_off, "        ")
                   ])
                |> Enum.join("\n")

              {b, "(#{grid_x}, #{outer_rows})", tpb, [outer_rows, inner_size]}
            else
              grid_y =
                if SymDim.static_int?(outer_rows),
                  do: "65535",
                  else: "min(#{rows_e}, 65535)"

              b =
                ([col_decl, "    if _col < #{inner_e}:"] ++
                   decls ++
                   split_decl ++
                   [
                     "        var _row = Int(block_idx.y)",
                     "        var _ystride = Int(grid_dim.y)",
                     "        while _row < #{rows_e}:",
                     "            var _rin = #{row_in_expr}",
                     emit_copy.("_row * #{inner_e} + _col", src_off, "            "),
                     "            _row += _ystride"
                   ])
                |> Enum.join("\n")

              {b, "(#{grid_x}, #{grid_y})", tpb, [outer_rows, inner_size]}
            end
          end

        nil ->
          {start_decls, start_exprs} =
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
                  var = "_sl_#{ax}"

                  {"        var #{var} = min(max(#{BufferPlan.to_mojo_int(v)}, 0), #{max_s})",
                   {:var, var}}

                {:dynamic, sid} ->
                  var = "_sl_#{ax}"
                  st_type = Map.fetch!(st.dyn_start_types, sid)
                  clamped = Ops.emit_clamped_index("b_s_#{sid}[unsafe_offset=0]", st_type, max_s)
                  {"        var #{var} = #{clamped}", {:var, var}}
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
          decls = Enum.reject(start_decls, &is_nil/1)

          b =
            ([
               "    var _o = Int(block_idx.x * block_dim.x + thread_idx.x)",
               "    if _o < #{BufferPlan.to_mojo_int(st.size)}:"
             ] ++
               decls ++
               ["        b_out[unsafe_offset=_o] = b_in[unsafe_offset=#{src_expr}]"])
            |> Enum.join("\n")

          {b, BufferPlan.to_mojo_int(SymDim.ceil_div(st.size, @block_1d)), @block_1d, [st.size]}
      end

    dyn_params =
      Enum.map(st.dyn_start_ids, fn sid ->
        ssc = Types.mojo_scalar(Map.fetch!(st.dyn_start_types, sid))
        "    b_s_#{sid}: Pointer[#{ssc}, MutAnyOrigin],"
      end)

    dyn_args = Enum.map(st.dyn_start_ids, &"d_#{&1}")

    {params, call_args} =
      with_dim_params(
        [
          "    b_in: Pointer[#{sc}, MutAnyOrigin],",
          "    b_out: Pointer[#{sc}, MutAnyOrigin],"
        ] ++ dyn_params,
        [dev_arg(st.input, st.type), dev_arg(st.out_node, st.type)] ++ dyn_args,
        body
      )

    kernel =
      """
      def #{kname}(
      #{Enum.join(params, "\n")}
      ):
      #{body}
      """
      |> String.trim_trailing()

    launch =
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=#{tpb})"
      |> guard_launch(launch_guards)

    {kernel, launch}
  end

  @doc false
  def emit_gpu_put_slice(st) do
    kname = "_gpu_stage_#{st.id}"
    sc = Types.mojo_scalar(st.type)
    out_dims = Tuple.to_list(st.out_shape)
    slice_dims = Tuple.to_list(st.slice_shape)
    out_strides = Types.row_major_strides(st.out_shape)
    slice_strides = Types.row_major_strides(st.slice_shape)
    rank = length(out_dims)

    body =
      if rank == 0 do
        """
            var _o = Int(block_idx.x * block_dim.x + thread_idx.x)
            if _o == 0:
                b_out[unsafe_offset=0] = b_slice[unsafe_offset=0]
        """
        |> String.trim_trailing()
      else
        start_decls =
          st.starts
          |> Enum.with_index()
          |> Enum.map(fn {spec, ax} ->
            td = BufferPlan.to_mojo_int(Enum.at(out_dims, ax))
            sd = BufferPlan.to_mojo_int(Enum.at(slice_dims, ax))
            max_s = "max(0, #{td} - #{sd})"

            case spec do
              {:static, v} ->
                "        var _ps_#{ax} = min(max(#{BufferPlan.to_mojo_int(v)}, 0), #{max_s})"

              {:dynamic, sid} ->
                st_type = Map.fetch!(st.dyn_start_types, sid)
                clamped = Ops.emit_clamped_index("b_s_#{sid}[unsafe_offset=0]", st_type, max_s)
                "        var _ps_#{ax} = #{clamped}"
            end
          end)

        coord_decls =
          Enum.map(0..(rank - 1)//1, fn ax ->
            c = Ops.coord_expr("_o", ax, out_dims, out_strides)
            "        var _c_#{ax} = #{c}"
          end)

        in_cond =
          Enum.map_join(0..(rank - 1)//1, " and ", fn ax ->
            sd = BufferPlan.to_mojo_int(Enum.at(slice_dims, ax))
            "(_c_#{ax} >= _ps_#{ax} and _c_#{ax} < _ps_#{ax} + #{sd})"
          end)

        sl_terms =
          Enum.map(0..(rank - 1)//1, fn ax ->
            ss = Enum.at(slice_strides, ax)
            diff = "(_c_#{ax} - _ps_#{ax})"
            if SymDim.static_eq?(ss, 1), do: diff, else: "#{diff} * #{BufferPlan.to_mojo_int(ss)}"
          end)

        sl_expr = Enum.join(sl_terms, " + ")

        ([
           "    var _o = Int(block_idx.x * block_dim.x + thread_idx.x)",
           "    if _o < #{BufferPlan.to_mojo_int(st.size)}:"
         ] ++
           start_decls ++
           coord_decls ++
           [
             "        if #{in_cond}:",
             "            b_out[unsafe_offset=_o] = b_slice[unsafe_offset=#{sl_expr}]",
             "        else:",
             "            b_out[unsafe_offset=_o] = b_target[unsafe_offset=_o]"
           ])
        |> Enum.join("\n")
      end

    dyn_params =
      Enum.map(st.dyn_start_ids, fn sid ->
        ssc = Types.mojo_scalar(Map.fetch!(st.dyn_start_types, sid))
        "    b_s_#{sid}: Pointer[#{ssc}, MutAnyOrigin],"
      end)

    dyn_args = Enum.map(st.dyn_start_ids, &"d_#{&1}")

    {params, call_args} =
      with_dim_params(
        [
          "    b_target: Pointer[#{sc}, MutAnyOrigin],",
          "    b_slice: Pointer[#{sc}, MutAnyOrigin],",
          "    b_out: Pointer[#{sc}, MutAnyOrigin],"
        ] ++ dyn_params,
        [
          dev_arg(st.target, st.type),
          dev_arg(st.slice, st.type),
          dev_arg(st.out_node, st.type)
        ] ++ dyn_args,
        body
      )

    kernel =
      """
      def #{kname}(
      #{Enum.join(params, "\n")}
      ):
      #{body}
      """
      |> String.trim_trailing()

    grid = BufferPlan.to_mojo_int(SymDim.ceil_div(st.size, @block_1d))

    out_of_place_launch =
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=#{@block_1d})"
      |> guard_launch([st.size])

    slice_size = Types.shape_size(st.slice_shape)

    {inplace_kernel, launch} =
      cond do
        rank == 0 ->
          {nil, out_of_place_launch}

        SymDim.static_eq?(slice_size, 0) ->
          guarded =
            "        if Int(d_#{st.out_node}.unsafe_ptr()) != Int(d_#{st.target}.unsafe_ptr()):\n" <>
              indent_gpu_block(out_of_place_launch, "    ")

          {nil, guarded}

        true ->
          ip_kname = "_gpu_stage_#{st.id}_inplace"

          split_ax =
            0..(rank - 1)//1
            |> Enum.reverse()
            |> Enum.find(0, fn ax ->
              Enum.at(slice_dims, ax) != Enum.at(out_dims, ax)
            end)

          inner_dims = Enum.drop(slice_dims, split_ax)
          outer_dims = Enum.take(slice_dims, split_ax)
          inner_size = Enum.reduce(inner_dims, 1, &SymDim.mul(&2, &1))
          outer_rows = Enum.reduce(outer_dims, 1, &SymDim.mul(&2, &1))

          slab_vec4_cols =
            if not Types.complex_type?(st.type) and SymDim.divisible_by?(inner_size, @vec_width) do
              case SymDim.div_exact(inner_size, @vec_width) do
                {:ok, n_vecs} -> n_vecs
                :error -> nil
              end
            else
              nil
            end

          use_slab? =
            SymDim.static_eq?(outer_rows, 1) or
              slab_vec4_cols != nil or
              not SymDim.static_int?(inner_size) or
              inner_size >= 16

          {ip_body, ip_grid, ip_tpb, ip_guards} =
            if use_slab? do
              col_items = if slab_vec4_cols != nil, do: slab_vec4_cols, else: inner_size

              tpb =
                if SymDim.static_int?(col_items) and col_items > 0 do
                  min(@block_1d, max(32, next_pow2(col_items)))
                else
                  @block_1d
                end

              grid_x = BufferPlan.to_mojo_int(SymDim.ceil_div(col_items, tpb))
              inner_e = BufferPlan.to_mojo_int(inner_size)

              col_decl =
                if slab_vec4_cols != nil,
                  do:
                    "    var _col = Int(block_idx.x * block_dim.x + thread_idx.x) * #{@vec_width}",
                  else: "    var _col = Int(block_idx.x * block_dim.x + thread_idx.x)"

              {ip_sdecls, ip_svals} =
                0..split_ax//1
                |> Enum.map(fn ax ->
                  od = Enum.at(out_dims, ax)
                  sd = Enum.at(slice_dims, ax)
                  spec = Enum.at(st.starts, ax)

                  cond do
                    sd == od or spec == {:static, 0} ->
                      {nil, :zero}

                    true ->
                      td_e = BufferPlan.to_mojo_int(od)
                      sd_e = BufferPlan.to_mojo_int(sd)
                      max_s = "max(0, #{td_e} - #{sd_e})"
                      var = "_ps_#{ax}"

                      decl =
                        case spec do
                          {:static, v} ->
                            "        var #{var} = min(max(#{BufferPlan.to_mojo_int(v)}, 0), #{max_s})"

                          {:dynamic, sid} ->
                            st_type = Map.fetch!(st.dyn_start_types, sid)

                            clamped =
                              Ops.emit_clamped_index(
                                "b_s_#{sid}[unsafe_offset=0]",
                                st_type,
                                max_s
                              )

                            "        var #{var} = #{clamped}"
                        end

                      {decl, {:var, var}}
                  end
                end)
                |> Enum.unzip()

              decls = Enum.reject(ip_sdecls, &is_nil/1)

              dst_aligned_vec4? =
                slab_vec4_cols != nil and
                  Enum.all?(0..split_ax//1, fn ax ->
                    os = Enum.at(out_strides, ax)
                    val = Enum.at(ip_svals, ax)
                    sd = Enum.at(slice_dims, ax)

                    SymDim.divisible_by?(os, @vec_width) or
                      (val == :zero and (ax == split_ax or SymDim.static_eq?(sd, 1)))
                  end)

              emit_ip_copy = fn dst_off, src_off, ind ->
                cond do
                  dst_aligned_vec4? ->
                    "#{ind}b_out.unsafe_store[width=#{@vec_width}](#{dst_off}, b_slice.unsafe_load[width=#{@vec_width}](#{src_off}))"

                  slab_vec4_cols != nil ->
                    load_e = emit_vec_load("b_slice", src_off, st.type, @vec_width)
                    "#{ind}#{emit_vec_store("b_out", dst_off, load_e, st.type, @vec_width)}"

                  true ->
                    "#{ind}b_out[unsafe_offset=#{dst_off}] = b_slice[unsafe_offset=#{src_off}]"
                end
              end

              if SymDim.static_eq?(outer_rows, 1) do
                base_terms =
                  0..split_ax//1
                  |> Enum.flat_map(fn ax ->
                    os = Enum.at(out_strides, ax)

                    case Enum.at(ip_svals, ax) do
                      :zero ->
                        []

                      {:var, var} ->
                        if SymDim.static_eq?(os, 1),
                          do: [var],
                          else: ["(#{var}) * #{BufferPlan.to_mojo_int(os)}"]
                    end
                  end)

                {base_lines, dst_off} =
                  case base_terms do
                    [] ->
                      {[], "_col"}

                    terms ->
                      {["        var _tbase = #{Enum.join(terms, " + ")}"], "_tbase + _col"}
                  end

                b =
                  ([col_decl, "    if _col < #{inner_e}:"] ++
                     decls ++ base_lines ++ [emit_ip_copy.(dst_off, "_col", "        ")])
                  |> Enum.join("\n")

                {b, grid_x, tpb, [inner_size]}
              else
                outer_strides_sl = Types.row_major_strides(List.to_tuple(outer_dims))
                rows_e = BufferPlan.to_mojo_int(outer_rows)
                split_os = Enum.at(out_strides, split_ax)

                split_off_expr =
                  case Enum.at(ip_svals, split_ax) do
                    :zero ->
                      nil

                    {:var, var} ->
                      if SymDim.static_eq?(split_os, 1),
                        do: var,
                        else: "(#{var}) * #{BufferPlan.to_mojo_int(split_os)}"
                  end

                split_decl =
                  if split_off_expr != nil,
                    do: ["        var _koff = #{split_off_expr}"],
                    else: []

                row_dst_terms =
                  0..(split_ax - 1)//1
                  |> Enum.flat_map(fn ax ->
                    c = Ops.coord_expr("_row", ax, outer_dims, outer_strides_sl)
                    os = Enum.at(out_strides, ax)

                    coord =
                      case Enum.at(ip_svals, ax) do
                        :zero ->
                          if c == "0", do: nil, else: c

                        {:var, var} ->
                          if c == "0", do: var, else: "(#{var} + (#{c}))"
                      end

                    case coord do
                      nil ->
                        []

                      expr ->
                        if SymDim.static_eq?(os, 1),
                          do: [expr],
                          else: ["(#{expr}) * #{BufferPlan.to_mojo_int(os)}"]
                    end
                  end)

                row_dst_expr =
                  case row_dst_terms do
                    [] -> "0"
                    terms -> Enum.join(terms, " + ")
                  end

                dst_off =
                  if split_off_expr != nil,
                    do: "_rdst + _koff + _col",
                    else: "_rdst + _col"

                if SymDim.static_int?(outer_rows) and outer_rows <= 65_535 do
                  b =
                    ([col_decl, "    if _col < #{inner_e}:"] ++
                       decls ++
                       split_decl ++
                       [
                         "        var _row = Int(block_idx.y)",
                         "        var _rdst = #{row_dst_expr}",
                         emit_ip_copy.(dst_off, "_row * #{inner_e} + _col", "        ")
                       ])
                    |> Enum.join("\n")

                  {b, "(#{grid_x}, #{outer_rows})", tpb, [outer_rows, inner_size]}
                else
                  grid_y =
                    if SymDim.static_int?(outer_rows),
                      do: "65535",
                      else: "min(#{rows_e}, 65535)"

                  b =
                    ([col_decl, "    if _col < #{inner_e}:"] ++
                       decls ++
                       split_decl ++
                       [
                         "        var _row = Int(block_idx.y)",
                         "        var _ystride = Int(grid_dim.y)",
                         "        while _row < #{rows_e}:",
                         "            var _rdst = #{row_dst_expr}",
                         emit_ip_copy.(dst_off, "_row * #{inner_e} + _col", "            "),
                         "            _row += _ystride"
                       ])
                    |> Enum.join("\n")

                  {b, "(#{grid_x}, #{grid_y})", tpb, [outer_rows, inner_size]}
                end
              end
            else
              last_ax = rank - 1
              last_sl_dim = Enum.at(slice_dims, last_ax)
              last_out_dim = Enum.at(out_dims, last_ax)

              last_start_zero? =
                Enum.at(st.starts, last_ax) == {:static, 0} or last_sl_dim == last_out_dim

              ip_vec4_vecs =
                if not Types.complex_type?(st.type) and
                     last_start_zero? and
                     SymDim.divisible_by?(last_sl_dim, @vec_width) and
                     SymDim.divisible_by?(last_out_dim, @vec_width) do
                  case SymDim.div_exact(slice_size, @vec_width) do
                    {:ok, n_vecs} -> n_vecs
                    :error -> nil
                  end
                else
                  nil
                end

              ip_start_decls =
                st.starts
                |> Enum.with_index()
                |> Enum.map(fn {spec, ax} ->
                  td = BufferPlan.to_mojo_int(Enum.at(out_dims, ax))
                  sd = BufferPlan.to_mojo_int(Enum.at(slice_dims, ax))
                  max_s = "max(0, #{td} - #{sd})"

                  case spec do
                    {:static, v} ->
                      "        var _ps_#{ax} = min(max(#{BufferPlan.to_mojo_int(v)}, 0), #{max_s})"

                    {:dynamic, sid} ->
                      st_type = Map.fetch!(st.dyn_start_types, sid)

                      clamped =
                        Ops.emit_clamped_index("b_s_#{sid}[unsafe_offset=0]", st_type, max_s)

                      "        var _ps_#{ax} = #{clamped}"
                  end
                end)

              ip_coord_decls =
                Enum.map(0..(rank - 1)//1, fn ax ->
                  c = Ops.coord_expr("_s", ax, slice_dims, slice_strides)
                  "        var _sc_#{ax} = #{c}"
                end)

              dst_terms =
                Enum.map(0..(rank - 1)//1, fn ax ->
                  os = Enum.at(out_strides, ax)
                  coord = "(_ps_#{ax} + _sc_#{ax})"

                  if SymDim.static_eq?(os, 1),
                    do: coord,
                    else: "#{coord} * #{BufferPlan.to_mojo_int(os)}"
                end)

              dst_expr = Enum.join(dst_terms, " + ")

              {ip_idx_stmt, ip_copy_stmt, ip_work_items} =
                if ip_vec4_vecs != nil do
                  {
                    "    var _s = Int(block_idx.x * block_dim.x + thread_idx.x) * #{@vec_width}",
                    "        b_out.unsafe_store[width=#{@vec_width}](#{dst_expr}, b_slice.unsafe_load[width=#{@vec_width}](_s))",
                    ip_vec4_vecs
                  }
                else
                  {
                    "    var _s = Int(block_idx.x * block_dim.x + thread_idx.x)",
                    "        b_out[unsafe_offset=#{dst_expr}] = b_slice[unsafe_offset=_s]",
                    slice_size
                  }
                end

              b =
                ([
                   ip_idx_stmt,
                   "    if _s < #{BufferPlan.to_mojo_int(slice_size)}:"
                 ] ++
                   ip_start_decls ++
                   ip_coord_decls ++
                   [ip_copy_stmt])
                |> Enum.join("\n")

              {b, BufferPlan.to_mojo_int(SymDim.ceil_div(ip_work_items, @block_1d)), @block_1d,
               [slice_size]}
            end

          {ip_params, ip_call_args} =
            with_dim_params(
              [
                "    b_slice: Pointer[#{sc}, MutAnyOrigin],",
                "    b_out: Pointer[#{sc}, MutAnyOrigin],"
              ] ++ dyn_params,
              [
                dev_arg(st.slice, st.type),
                dev_arg(st.out_node, st.type)
              ] ++ dyn_args,
              ip_body
            )

          ip_kernel =
            """
            def #{ip_kname}(
            #{Enum.join(ip_params, "\n")}
            ):
            #{ip_body}
            """
            |> String.trim_trailing()

          ip_launch =
            "        ctx[].enqueue_function[#{ip_kname}](#{Enum.join(ip_call_args, ", ")}, grid_dim=#{ip_grid}, block_dim=#{ip_tpb})"
            |> guard_launch(ip_guards)

          branched =
            """
                    if Int(d_#{st.out_node}.unsafe_ptr()) == Int(d_#{st.target}.unsafe_ptr()):
            #{indent_gpu_block(ip_launch, "    ")}
                    else:
            #{indent_gpu_block(out_of_place_launch, "    ")}
            """
            |> String.trim_trailing()

          {ip_kernel, branched}
      end

    kernels =
      [kernel, inplace_kernel]
      |> Enum.reject(&is_nil/1)
      |> Enum.join("\n\n")

    {kernels, launch}
  end

  @doc false
  def emit_gpu_reverse(st) do
    kname = "_gpu_stage_#{st.id}"
    sc = Types.mojo_scalar(st.type)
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

    body =
      """
          var _o = Int(block_idx.x * block_dim.x + thread_idx.x)
          if _o < #{BufferPlan.to_mojo_int(st.size)}:
              b_out[unsafe_offset=_o] = b_in[unsafe_offset=#{src_expr}]
      """
      |> String.trim_trailing()

    {params, call_args} =
      with_dim_params(
        [
          "    b_in: Pointer[#{sc}, MutAnyOrigin],",
          "    b_out: Pointer[#{sc}, MutAnyOrigin],"
        ],
        [dev_arg(st.input, st.type), dev_arg(st.out_node, st.type)],
        body
      )

    kernel =
      """
      def #{kname}(
      #{Enum.join(params, "\n")}
      ):
      #{body}
      """
      |> String.trim_trailing()

    grid = BufferPlan.to_mojo_int(SymDim.ceil_div(st.size, @block_1d))

    launch =
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=#{@block_1d})"
      |> guard_launch([st.size])

    {kernel, launch}
  end

  @doc false
  def emit_gpu_pad(st) do
    kname = "_gpu_stage_#{st.id}"
    sc = Types.mojo_scalar(st.type)
    out_dims = Tuple.to_list(st.out_shape)
    in_dims = Tuple.to_list(st.input_shape)
    out_strides = Types.row_major_strides(st.out_shape)
    in_strides = Types.row_major_strides(st.input_shape)
    rank = length(out_dims)

    body =
      if rank == 0 do
        """
            var _o = Int(block_idx.x * block_dim.x + thread_idx.x)
            if _o == 0:
                b_out[unsafe_offset=0] = b_in[unsafe_offset=0]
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
           "    var _o = Int(block_idx.x * block_dim.x + thread_idx.x)",
           "    if _o < #{BufferPlan.to_mojo_int(st.size)}:",
           "        var _in_bounds = True",
           "        var _src_flat = 0"
         ] ++
           axis_lines ++
           [
             "        if _in_bounds:",
             "            b_out[unsafe_offset=_o] = b_in[unsafe_offset=_src_flat]",
             "        else:",
             "            b_out[unsafe_offset=_o] = b_pad[unsafe_offset=0]"
           ])
        |> Enum.join("\n")
      end

    {params, call_args} =
      with_dim_params(
        [
          "    b_in: Pointer[#{sc}, MutAnyOrigin],",
          "    b_pad: Pointer[#{sc}, MutAnyOrigin],",
          "    b_out: Pointer[#{sc}, MutAnyOrigin],"
        ],
        [
          dev_arg(st.input, st.type),
          dev_arg(st.pad_value, st.type),
          dev_arg(st.out_node, st.type)
        ],
        body
      )

    kernel =
      """
      def #{kname}(
      #{Enum.join(params, "\n")}
      ):
      #{body}
      """
      |> String.trim_trailing()

    grid = BufferPlan.to_mojo_int(SymDim.ceil_div(st.size, @block_1d))

    launch =
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=#{@block_1d})"
      |> guard_launch([st.size])

    {kernel, launch}
  end

  @doc false
  def emit_gpu_gather(st) do
    kname = "_gpu_stage_#{st.id}"
    sc = Types.mojo_scalar(st.type)
    idx_sc = Types.mojo_scalar(st.indices_type)
    in_size = Types.shape_size(st.input_shape)
    zero_lit = Types.format_literal(0, st.type)

    {body, params, call_args} =
      if SymDim.static_eq?(in_size, 0) do
        empty_body =
          """
              var _o = Int(block_idx.x * block_dim.x + thread_idx.x)
              if _o < #{BufferPlan.to_mojo_int(st.size)}:
                  b_out[unsafe_offset=_o] = #{zero_lit}
          """
          |> String.trim_trailing()

        {p, a} =
          with_dim_params(
            ["    b_out: Pointer[#{sc}, MutAnyOrigin],"],
            [dev_arg(st.out_node, st.type)],
            empty_body
          )

        {empty_body, p, a}
      else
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

        indent_inner = if SymDim.static_gt?(in_size, 0), do: "        ", else: "            "

        idx_lines =
          st.axes
          |> Enum.with_index()
          |> Enum.map(fn {ax, j} ->
            in_d = BufferPlan.to_mojo_int(Enum.at(in_dims, ax))
            in_s = BufferPlan.to_mojo_int(Enum.at(in_strides, ax))

            clamped =
              Ops.emit_clamped_index(
                "b_idx[unsafe_offset=_batch * #{k} + #{j}]",
                st.indices_type,
                "max(0, #{in_d} - 1)"
              )

            "#{indent_inner}var _gi_#{j} = #{clamped}\n#{indent_inner}_src_flat += _gi_#{j} * #{in_s}"
          end)

        rem_lines =
          rem_axes
          |> Enum.with_index()
          |> Enum.map(fn {ax, r_pos} ->
            c = Ops.coord_expr("_rem", r_pos, rem_dims, rem_strides)
            in_s = Enum.at(in_strides, ax)

            if SymDim.static_eq?(in_s, 1),
              do: "#{indent_inner}_src_flat += #{c}",
              else: "#{indent_inner}_src_flat += (#{c}) * #{BufferPlan.to_mojo_int(in_s)}"
          end)

        gather_body =
          if SymDim.static_gt?(in_size, 0) do
            ([
               "    var _o = Int(block_idx.x * block_dim.x + thread_idx.x)",
               "    if _o < #{BufferPlan.to_mojo_int(st.size)}:",
               "        var _batch = #{batch_expr}",
               if(rem_expr, do: "        var _rem = #{rem_expr}"),
               "        var _src_flat = 0"
             ] ++
               idx_lines ++
               rem_lines ++
               ["        b_out[unsafe_offset=_o] = b_in[unsafe_offset=_src_flat]"])
            |> Enum.reject(&is_nil/1)
            |> Enum.join("\n")
          else
            ([
               "    var _o = Int(block_idx.x * block_dim.x + thread_idx.x)",
               "    if _o < #{BufferPlan.to_mojo_int(st.size)}:",
               "        if #{BufferPlan.to_mojo_int(in_size)} <= 0:",
               "            b_out[unsafe_offset=_o] = #{zero_lit}",
               "        else:",
               "            var _batch = #{batch_expr}",
               if(rem_expr, do: "            var _rem = #{rem_expr}"),
               "            var _src_flat = 0"
             ] ++
               idx_lines ++
               rem_lines ++
               ["            b_out[unsafe_offset=_o] = b_in[unsafe_offset=_src_flat]"])
            |> Enum.reject(&is_nil/1)
            |> Enum.join("\n")
          end

        {p, a} =
          with_dim_params(
            [
              "    b_in: Pointer[#{sc}, MutAnyOrigin],",
              "    b_idx: Pointer[#{idx_sc}, MutAnyOrigin],",
              "    b_out: Pointer[#{sc}, MutAnyOrigin],"
            ],
            [dev_arg(st.input, st.type), "d_#{st.indices}", dev_arg(st.out_node, st.type)],
            gather_body
          )

        {gather_body, p, a}
      end

    kernel =
      """
      def #{kname}(
      #{Enum.join(params, "\n")}
      ):
      #{body}
      """
      |> String.trim_trailing()

    grid = BufferPlan.to_mojo_int(SymDim.ceil_div(st.size, @block_1d))

    launch =
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=#{@block_1d})"
      |> guard_launch([st.size])

    {kernel, launch}
  end

  @doc false
  def emit_gpu_indexed_scatter(st, scratch) do
    copy_kname = "_gpu_stage_#{st.id}_copy"
    scat_kname = "_gpu_stage_#{st.id}_scat"
    sc = Types.mojo_scalar(st.type)
    idx_sc = Types.mojo_scalar(st.indices_type)
    out_dims = Tuple.to_list(st.out_shape)
    out_strides = Types.row_major_strides(st.out_shape)
    k = length(st.axes)
    n_updates = elem(st.indices_shape, 0)
    rem_axes = Enum.to_list(0..(length(out_dims) - 1)//1) -- st.axes
    rem_dims = Enum.map(rem_axes, &Enum.at(out_dims, &1))
    rem_strides = Types.row_major_strides(List.to_tuple(rem_dims))
    slice_elems = Types.shape_size(List.to_tuple(rem_dims))
    total_updates = SymDim.mul(n_updates, slice_elems)

    f32_atomic? = st.op == :indexed_add and scatter_f32_atomic?(st.type)
    c64_atomic? = st.op == :indexed_add and st.type == {:c, 64}
    acc_sc = if f32_atomic?, do: "Float32", else: sc
    acc_buf = if f32_atomic?, do: "_sacc_#{st.id}", else: dev_arg(st.out_node, st.type)

    acc_bind =
      if f32_atomic? do
        acc_off = BufferPlan.to_mojo_int(Map.fetch!(scratch.scatter_offsets, st.id))
        cnt = BufferPlan.to_mojo_int(SymDim.max_one(st.size))

        "        var #{acc_buf} = DeviceBuffer[DType.float32](ctx[], _sptr.unsafe_offset(#{acc_off}).unsafe_bitcast[Float32](), #{cnt}, owning=False)"
      else
        nil
      end

    copy_val =
      if f32_atomic?,
        do: "Float32(b_target[unsafe_offset=_o])",
        else: "b_target[unsafe_offset=_o]"

    copy_body =
      """
          var _o = Int(block_idx.x * block_dim.x + thread_idx.x)
          if _o < #{BufferPlan.to_mojo_int(st.size)}:
              b_out[unsafe_offset=_o] = #{copy_val}
      """
      |> String.trim_trailing()

    {copy_params, copy_args} =
      with_dim_params(
        [
          "    b_target: Pointer[#{sc}, MutAnyOrigin],",
          "    b_out: Pointer[#{acc_sc}, MutAnyOrigin],"
        ],
        [dev_arg(st.target, st.type), acc_buf],
        copy_body
      )

    copy_kernel =
      """
      def #{copy_kname}(
      #{Enum.join(copy_params, "\n")}
      ):
      #{copy_body}
      """
      |> String.trim_trailing()

    copy_grid = BufferPlan.to_mojo_int(SymDim.ceil_div(st.size, @block_1d))

    copy_launch_raw =
      "        ctx[].enqueue_function[#{copy_kname}](#{Enum.join(copy_args, ", ")}, grid_dim=#{copy_grid}, block_dim=#{@block_1d})"
      |> guard_launch([st.size])

    copy_launch =
      if f32_atomic? do
        copy_launch_raw
      else
        "        if Int(d_#{st.out_node}.unsafe_ptr()) != Int(d_#{st.target}.unsafe_ptr()):\n" <>
          indent_gpu_block(copy_launch_raw, "    ")
      end

    rem_terms =
      rem_axes
      |> Enum.with_index()
      |> Enum.map(fn {ax, r_pos} ->
        c = Ops.coord_expr("_r", r_pos, rem_dims, rem_strides)
        s = Enum.at(out_strides, ax)
        if SymDim.static_eq?(s, 1), do: c, else: "(#{c}) * #{BufferPlan.to_mojo_int(s)}"
      end)

    rem_off = if rem_terms == [], do: "0", else: Enum.join(rem_terms, " + ")

    use_atomic? =
      st.op == :indexed_add and
        (st.type in [{:f, 32}, {:s, 32}, {:u, 32}] or f32_atomic? or c64_atomic?)

    atomic_upd_val =
      if f32_atomic?, do: "Float32(b_upd[unsafe_offset=_t])", else: "b_upd[unsafe_offset=_t]"

    {scat_body, scat_grid, scat_guards} =
      if use_atomic? do
        u_expr =
          if SymDim.static_eq?(slice_elems, 1),
            do: "_t",
            else: "_t // #{BufferPlan.to_mojo_int(slice_elems)}"

        r_expr =
          if SymDim.static_eq?(slice_elems, 1),
            do: "0",
            else: "_t % #{BufferPlan.to_mojo_int(slice_elems)}"

        idx_lines =
          st.axes
          |> Enum.with_index()
          |> Enum.flat_map(fn {ax, j} ->
            out_d = BufferPlan.to_mojo_int(Enum.at(out_dims, ax))
            out_s = BufferPlan.to_mojo_int(Enum.at(out_strides, ax))

            {decl, oob_cond} =
              Ops.emit_scatter_index_guard(
                "b_idx[unsafe_offset=_u * #{k} + #{j}]",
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

        atomic_lines =
          if c64_atomic? do
            [
              "        if _ok:",
              "            var _dst = _base + #{rem_off}",
              "            var _uv = b_upd[unsafe_offset=_t]",
              "            _ = Atomic.fetch_add(b_out.unsafe_offset(_dst * 2), _uv.re)",
              "            _ = Atomic.fetch_add(b_out.unsafe_offset(_dst * 2 + 1), _uv.im)"
            ]
          else
            [
              "        if _ok:",
              "            var _dst = _base + #{rem_off}",
              "            _ = Atomic.fetch_add(b_out.unsafe_offset(_dst), #{atomic_upd_val})"
            ]
          end

        body =
          ([
             "    var _t = Int(block_idx.x * block_dim.x + thread_idx.x)",
             "    if _t < #{BufferPlan.to_mojo_int(total_updates)}:",
             "        var _u = #{u_expr}",
             "        var _r = #{r_expr}",
             "        var _ok = True",
             "        var _base = 0"
           ] ++
             idx_lines ++
             atomic_lines)
          |> Enum.join("\n")

        {body, BufferPlan.to_mojo_int(SymDim.ceil_div(total_updates, @block_1d)), [total_updates]}
      else
        idx_lines =
          st.axes
          |> Enum.with_index()
          |> Enum.flat_map(fn {ax, j} ->
            out_d = BufferPlan.to_mojo_int(Enum.at(out_dims, ax))
            out_s = BufferPlan.to_mojo_int(Enum.at(out_strides, ax))

            {decl, oob_cond} =
              Ops.emit_scatter_index_guard(
                "b_idx[unsafe_offset=_u * #{k} + #{j}]",
                st.indices_type,
                out_d,
                "_si_#{j}",
                "            "
              )

            [
              "            #{decl}",
              "            if #{oob_cond}:",
              "                _ok = False",
              "            else:",
              "                _base += _si_#{j} * #{out_s}"
            ]
          end)

        upd_idx =
          if SymDim.static_eq?(slice_elems, 1),
            do: "_u",
            else: "_u * #{BufferPlan.to_mojo_int(slice_elems)} + _r"

        write_stmt =
          case st.op do
            :indexed_add ->
              if Types.fp8_type?(st.type) do
                sum_e =
                  "(#{Types.to_compute("b_out[unsafe_offset=_base + _rem_off]", st.type)} + #{Types.to_compute("b_upd[unsafe_offset=#{upd_idx}]", st.type)})"

                "                b_out[unsafe_offset=_base + _rem_off] = #{Types.from_compute(sum_e, st.type)}"
              else
                "                b_out[unsafe_offset=_base + _rem_off] = b_out[unsafe_offset=_base + _rem_off] + b_upd[unsafe_offset=#{upd_idx}]"
              end

            :indexed_put ->
              "                b_out[unsafe_offset=_base + _rem_off] = b_upd[unsafe_offset=#{upd_idx}]"
          end

        body =
          ([
             "    var _r = Int(block_idx.x * block_dim.x + thread_idx.x)",
             "    if _r < #{BufferPlan.to_mojo_int(slice_elems)}:",
             "        var _rem_off = #{rem_off}",
             "        for _u in range(#{BufferPlan.to_mojo_int(n_updates)}):",
             "            var _ok = True",
             "            var _base = 0"
           ] ++
             idx_lines ++
             [
               "            if _ok:",
               write_stmt
             ])
          |> Enum.join("\n")

        {body, BufferPlan.to_mojo_int(SymDim.ceil_div(slice_elems, @block_1d)),
         [n_updates, slice_elems]}
      end

    scat_out_sc = if c64_atomic?, do: "Float32", else: acc_sc
    scat_out_arg = if c64_atomic?, do: "d_#{st.out_node}", else: acc_buf

    {scat_params, scat_args} =
      with_dim_params(
        [
          "    b_idx: Pointer[#{idx_sc}, MutAnyOrigin],",
          "    b_upd: Pointer[#{sc}, MutAnyOrigin],",
          "    b_out: Pointer[#{scat_out_sc}, MutAnyOrigin],"
        ],
        ["d_#{st.indices}", dev_arg(st.updates, st.type), scat_out_arg],
        scat_body
      )

    scat_kernel =
      """
      def #{scat_kname}(
      #{Enum.join(scat_params, "\n")}
      ):
      #{scat_body}
      """
      |> String.trim_trailing()

    scat_launch =
      "        ctx[].enqueue_function[#{scat_kname}](#{Enum.join(scat_args, ", ")}, grid_dim=#{scat_grid}, block_dim=#{@block_1d})"
      |> guard_launch(scat_guards)

    {cast_kernel, cast_launch} =
      if f32_atomic? do
        emit_gpu_scatter_f32_cast_back(st.id, st.size, sc, acc_buf, dev_arg(st.out_node, st.type))
      else
        {nil, nil}
      end

    kernels =
      [copy_kernel, scat_kernel, cast_kernel] |> Enum.reject(&is_nil/1) |> Enum.join("\n\n")

    launches =
      [acc_bind, copy_launch, scat_launch, cast_launch]
      |> Enum.reject(&is_nil/1)
      |> Enum.join("\n")

    {kernels, launches}
  end

  @doc false
  def emit_gpu_concatenate(st) do
    out_strides = Types.row_major_strides(st.out_shape)
    axis = st.axis
    out_sc = Types.mojo_scalar(st.type)

    {pairs, _} =
      st.inputs
      |> Enum.with_index()
      |> Enum.map_reduce(0, fn {inp, part_idx}, axis_offset ->
        kname = "_gpu_stage_#{st.id}_p#{part_idx}"
        in_dims = Tuple.to_list(inp.shape)
        in_strides = Types.row_major_strides(inp.shape)
        in_size = Types.shape_size(inp.shape)
        axis_len = Enum.at(in_dims, axis)
        in_sc = Types.mojo_scalar(inp.type)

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
        val_expr = Types.cast_expr("b_in[unsafe_offset=_i]", inp.type, st.type)

        body =
          """
              var _i = Int(block_idx.x * block_dim.x + thread_idx.x)
              if _i < #{BufferPlan.to_mojo_int(in_size)}:
                  b_out[unsafe_offset=#{dst_expr}] = #{val_expr}
          """
          |> String.trim_trailing()

        {params, call_args} =
          with_dim_params(
            [
              "    b_in: Pointer[#{in_sc}, MutAnyOrigin],",
              "    b_out: Pointer[#{out_sc}, MutAnyOrigin],"
            ],
            [dev_arg(inp.id, inp.type), dev_arg(st.out_node, st.type)],
            body
          )

        kernel =
          """
          def #{kname}(
          #{Enum.join(params, "\n")}
          ):
          #{body}
          """
          |> String.trim_trailing()

        grid = BufferPlan.to_mojo_int(SymDim.ceil_div(in_size, @block_1d))

        launch =
          "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=#{@block_1d})"
          |> guard_launch([in_size])

        {{kernel, launch}, SymDim.add(axis_offset, axis_len)}
      end)

    {ks, ls} = Enum.unzip(pairs)
    {Enum.join(ks, "\n\n"), Enum.join(ls, "\n")}
  end
end
