defmodule DarkFlameMaster.Codegen.GPU.Elementwise do
  @moduledoc false

  alias DarkFlameMaster.{BufferPlan, SymDim, Types}
  alias DarkFlameMaster.Codegen.Ops

  import DarkFlameMaster.Codegen.GPU.Common

  @block_1d 256
  @vec_width 4

  @doc false
  def emit_gpu_split_elem(st, all_nodes) do
    kname = "_gpu_stage_#{st.id}"
    out_nodes = Map.get(st, :out_nodes, [st.out_node])
    in_ids = [st.src | order_inputs_by_appearance(st.nodes, st.extra_inputs)]
    dims = Tuple.to_list(st.shape)
    rows = dims |> Enum.drop(-1) |> Enum.reduce(1, &SymDim.mul(&2, &1))
    rows_e = BufferPlan.to_mojo_int(rows)
    dst_last_e = BufferPlan.to_mojo_int(st.dst_last)
    src_last_e = BufferPlan.to_mojo_int(st.src_last)

    vec4_cols =
      if st.simd? and
           SymDim.divisible_by?(st.dst_last, @vec_width) and
           SymDim.divisible_by?(st.src_last, @vec_width) and
           Enum.all?(Map.values(st.slice_inputs), &SymDim.divisible_by?(&1, @vec_width)) do
        case SymDim.div_exact(st.dst_last, @vec_width) do
          {:ok, n_vecs} -> n_vecs
          :error -> nil
        end
      else
        nil
      end

    w_str = if vec4_cols != nil, do: Integer.to_string(@vec_width), else: nil
    col_items = if vec4_cols != nil, do: vec4_cols, else: st.dst_last

    tpb =
      if SymDim.static_int?(col_items) and col_items > 0 do
        min(@block_1d, max(32, next_pow2(col_items)))
      else
        @block_1d
      end

    grid_x = BufferPlan.to_mojo_int(SymDim.ceil_div(col_items, tpb))

    base_params =
      Enum.map(in_ids ++ out_nodes, fn id ->
        sc = Types.mojo_scalar(Map.fetch!(all_nodes, id).type)
        "    b_#{id}: Pointer[#{sc}, MutAnyOrigin],"
      end)

    scope_ids = MapSet.new(st.nodes, & &1.id)
    buf_fn = fn id -> "b_#{id}" end
    ref_fn = fn id -> "v_#{id}" end

    direct_ext =
      st.nodes
      |> Enum.flat_map(fn node ->
        if node.op == :broadcast, do: [], else: node.args
      end)
      |> Enum.filter(&(not MapSet.member?(scope_ids, &1)))
      |> Enum.uniq()

    need_row_loop? = not (SymDim.static_int?(rows) and rows <= 65_535)
    inner_ind = if need_row_loop?, do: "            ", else: "        "

    ext_loads =
      Enum.map(direct_ext, fn eid ->
        case Map.fetch(st.slice_inputs, eid) do
          {:ok, off} ->
            off_expr =
              if SymDim.static_eq?(off, 0),
                do: "_sbase",
                else: "_sbase + #{BufferPlan.to_mojo_int(off)}"

            if w_str != nil do
              src_type = Map.fetch!(all_nodes, st.src).type

              "#{inner_ind}var v_#{eid} = #{emit_vec_load("b_#{st.src}", off_expr, src_type, @vec_width)}"
            else
              "#{inner_ind}var v_#{eid} = b_#{st.src}[unsafe_offset=#{off_expr}]"
            end

          :error ->
            node = Map.fetch!(all_nodes, eid)

            expr =
              cond do
                w_str != nil and SymDim.static_eq?(Types.shape_size(node.shape), 1) ->
                  "SIMD[#{Types.mojo_dtype(node.type)}, #{w_str}](b_#{eid}[unsafe_offset=0])"

                w_str != nil ->
                  emit_vec_load("b_#{eid}", "idx", node.type, @vec_width)

                SymDim.static_eq?(Types.shape_size(node.shape), 1) ->
                  "b_#{eid}[unsafe_offset=0]"

                true ->
                  "b_#{eid}[unsafe_offset=idx]"
              end

            "#{inner_ind}var v_#{eid} = #{expr}"
        end
      end)

    node_stmts =
      Enum.map(st.nodes, fn node ->
        expr = Ops.emit_node_expr(node, all_nodes, w_str, "idx", ref_fn, buf_fn)
        "#{inner_ind}var v_#{node.id} = #{expr}"
      end)

    store_stmts =
      Enum.map(out_nodes, fn oid ->
        if w_str != nil do
          out_type = Map.fetch!(all_nodes, oid).type
          "#{inner_ind}#{emit_vec_store("b_#{oid}", "idx", "v_#{oid}", out_type, @vec_width)}"
        else
          "#{inner_ind}b_#{oid}[unsafe_offset=idx] = v_#{oid}"
        end
      end)

    col_line =
      if vec4_cols != nil,
        do: "    var _scol = Int(block_idx.x * block_dim.x + thread_idx.x) * #{@vec_width}",
        else: "    var _scol = Int(block_idx.x * block_dim.x + thread_idx.x)"

    {grid, row_header, row_footer} =
      cond do
        SymDim.static_eq?(rows, 1) ->
          {
            grid_x,
            [
              "        var idx = _scol",
              "        var _sbase = _scol"
            ],
            []
          }

        not need_row_loop? ->
          {
            "(#{grid_x}, #{rows})",
            [
              "        var _srow = Int(block_idx.y)",
              "        var idx = _srow * #{dst_last_e} + _scol",
              "        var _sbase = _srow * #{src_last_e} + _scol"
            ],
            []
          }

        true ->
          grid_y = if SymDim.static_int?(rows), do: "65535", else: "min(#{rows_e}, 65535)"

          {
            "(#{grid_x}, #{grid_y})",
            [
              "        var _srow = Int(block_idx.y)",
              "        var _ystride = Int(grid_dim.y)",
              "        while _srow < #{rows_e}:",
              "            var idx = _srow * #{dst_last_e} + _scol",
              "            var _sbase = _srow * #{src_last_e} + _scol"
            ],
            ["            _srow += _ystride"]
          }
      end

    body =
      ([
         col_line,
         "    if _scol < #{dst_last_e}:"
       ] ++ row_header ++ ext_loads ++ node_stmts ++ store_stmts ++ row_footer)
      |> Enum.join("\n")

    {params, call_args} =
      with_dim_params(
        base_params,
        Enum.map(in_ids ++ out_nodes, &dev_arg(&1, Map.fetch!(all_nodes, &1).type)),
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
      |> guard_launch([rows, st.dst_last])

    {kernel, launch}
  end

  @doc false
  def emit_fused_elem_vec4(st, all_nodes) do
    kname = "_gpu_stage_#{st.id}"
    w_str = Integer.to_string(@vec_width)
    out_nodes = Map.get(st, :out_nodes, [st.out_node])
    ordered_inputs = order_inputs_by_appearance(st.nodes, st.inputs)

    base_params =
      Enum.map(ordered_inputs ++ out_nodes, fn id ->
        sc = Types.mojo_scalar(Map.fetch!(all_nodes, id).type)
        "    b_#{id}: Pointer[#{sc}, MutAnyOrigin],"
      end)

    scope_ids = MapSet.new(st.nodes, & &1.id)
    buf_fn = fn id -> "b_#{id}" end
    ref_fn = fn id -> "v_#{id}" end

    direct_ext =
      st.nodes
      |> Enum.flat_map(fn node ->
        if node.op == :broadcast, do: [], else: node.args
      end)
      |> Enum.filter(&(not MapSet.member?(scope_ids, &1)))
      |> Enum.uniq()

    ext_loads =
      Enum.map(direct_ext, fn eid ->
        node = Map.fetch!(all_nodes, eid)

        expr =
          if SymDim.static_eq?(Types.shape_size(node.shape), 1) do
            "SIMD[#{Types.mojo_dtype(node.type)}, #{w_str}](b_#{eid}[unsafe_offset=0])"
          else
            emit_vec_load("b_#{eid}", "idx", node.type, @vec_width)
          end

        "        var v_#{eid} = #{expr}"
      end)

    node_stmts =
      Enum.map(st.nodes, fn node ->
        expr = Ops.emit_node_expr(node, all_nodes, w_str, "idx", ref_fn, buf_fn)
        "        var v_#{node.id} = #{expr}"
      end)

    store_stmts =
      Enum.map(out_nodes, fn oid ->
        out_type = Map.fetch!(all_nodes, oid).type
        "        #{emit_vec_store("b_#{oid}", "idx", "v_#{oid}", out_type, @vec_width)}"
      end)

    {:ok, n_vecs} = SymDim.div_exact(st.size, @vec_width)
    grid = BufferPlan.to_mojo_int(SymDim.ceil_div(n_vecs, @block_1d))

    body =
      """
          var idx = Int(block_idx.x * block_dim.x + thread_idx.x) * #{@vec_width}
          if idx < #{BufferPlan.to_mojo_int(st.size)}:
      #{Enum.join(ext_loads ++ node_stmts ++ store_stmts, "\n")}
      """
      |> String.trim_trailing()

    {params, call_args} =
      with_dim_params(base_params, Enum.map(ordered_inputs ++ out_nodes, &"d_#{&1}"), body)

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
  end

  @doc false
  def emit_fused_elem_scalar(st, all_nodes) do
    kname = "_gpu_stage_#{st.id}"
    out_nodes = Map.get(st, :out_nodes, [st.out_node])
    ordered_inputs = order_inputs_by_appearance(st.nodes, st.inputs)

    base_params =
      Enum.map(ordered_inputs ++ out_nodes, fn id ->
        sc = Types.mojo_scalar(Map.fetch!(all_nodes, id).type)
        "    b_#{id}: Pointer[#{sc}, MutAnyOrigin],"
      end)

    scope_ids = MapSet.new(st.nodes, & &1.id)
    buf_fn = fn id -> "b_#{id}" end
    ref_fn = fn id -> "v_#{id}" end

    direct_ext =
      st.nodes
      |> Enum.flat_map(fn node ->
        if node.op == :broadcast, do: [], else: node.args
      end)
      |> Enum.filter(&(not MapSet.member?(scope_ids, &1)))
      |> Enum.uniq()

    ext_loads =
      Enum.map(direct_ext, fn eid ->
        node = Map.fetch!(all_nodes, eid)

        expr =
          if SymDim.static_eq?(Types.shape_size(node.shape), 1) do
            "b_#{eid}[unsafe_offset=0]"
          else
            "b_#{eid}[unsafe_offset=idx]"
          end

        "        var v_#{eid} = #{expr}"
      end)

    node_stmts =
      Enum.map(st.nodes, fn node ->
        expr = Ops.emit_node_expr(node, all_nodes, nil, "idx", ref_fn, buf_fn)
        "        var v_#{node.id} = #{expr}"
      end)

    store_stmts =
      Enum.map(out_nodes, fn oid ->
        "        b_#{oid}[unsafe_offset=idx] = v_#{oid}"
      end)

    grid = BufferPlan.to_mojo_int(SymDim.ceil_div(st.size, @block_1d))

    body =
      """
          var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
          if idx < #{BufferPlan.to_mojo_int(st.size)}:
      #{Enum.join(ext_loads ++ node_stmts ++ store_stmts, "\n")}
      """
      |> String.trim_trailing()

    {params, call_args} =
      with_dim_params(
        base_params,
        Enum.map(ordered_inputs ++ out_nodes, &dev_arg(&1, Map.fetch!(all_nodes, &1).type)),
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
  end
end
