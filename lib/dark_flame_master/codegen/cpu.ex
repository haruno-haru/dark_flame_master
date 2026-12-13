defmodule DarkFlameMaster.Codegen.CPU do
  @moduledoc """
  Generates Mojo 1.2 CPU kernels using `std.algorithm.vectorize` SIMD and optional C-driven
  multi-core range partitioning (`dfm_entry_range`).
  """

  alias DarkFlameMaster.{Graph, SymDim, Types}
  alias DarkFlameMaster.Codegen.Ops

  @spec generate(Graph.t()) :: String.t()
  def generate(%Graph{} = graph) do
    math_imports = Ops.required_math_imports(graph)
    needs_vectorize? = needs_vectorize?(graph)
    uses_matmul? = uses_linalg_matmul?(graph)
    uses_fused_matmul? = uses_fused_matmul?(graph)
    uses_bmm? = uses_linalg_bmm?(graph)
    uses_tile_tensor? = uses_matmul? or uses_bmm?

    body_code =
      if graph.parallel_range_eligible? do
        emit_parallel_range_body(graph)
      else
        emit_multistage_body(graph)
      end

    uses_coord? = uses_fused_matmul? or String.contains?(body_code, "Coord(")
    uses_idx? = String.contains?(body_code, "Idx[")

    layout_import =
      cond do
        uses_tile_tensor? and uses_coord? and uses_idx? ->
          "from layout import TileTensor, row_major, Coord, Idx"

        uses_tile_tensor? and uses_coord? ->
          "from layout import TileTensor, row_major, Coord"

        uses_tile_tensor? ->
          "from layout import TileTensor, row_major"

        true ->
          nil
      end

    custom_imports =
      graph.stages
      |> Enum.flat_map(fn
        {:custom_kernel, %{spec: spec}} -> spec.imports
        _ -> []
      end)

    needs_cpu_ctx? = needs_cpu_ctx?(graph)

    imports =
      Ops.merge_mojo_imports(
        [
          "from std.ffi import c_int",
          if(needs_cpu_ctx?, do: "from max.gpu.host import DeviceContext"),
          if(needs_vectorize?, do: "from std.sys.info import simd_width_of"),
          if(needs_vectorize?, do: "from std.algorithm import vectorize"),
          layout_import,
          if(uses_matmul?, do: "from linalg.matmul import matmul"),
          if(uses_bmm?, do: "from linalg.bmm import batched_matmul"),
          if(math_imports != [], do: "from std.math import #{Enum.join(math_imports, ", ")}")
        ] ++ custom_imports
      )

    imports <> "\n\n" <> body_code
  end

  defp needs_vectorize?(graph) do
    Enum.any?(graph.stages, fn
      {:fused_elem, st} ->
        st.simd?

      {:dot, st} ->
        (simple_gemm?(st) and not simple_float_gemm?(st)) or
          (batched_gemm?(st) and not batched_float_gemm?(st))

      _ ->
        false
    end)
  end

  @doc """
  Returns true when the compiled CPU module requires a persistent `DeviceContext(api="cpu")`
  handle (used by `linalg.matmul` and `linalg.bmm.batched_matmul`).
  """
  @spec needs_cpu_ctx?(Graph.t()) :: boolean()
  def needs_cpu_ctx?(%Graph{} = graph) do
    uses_linalg_matmul?(graph) or uses_linalg_bmm?(graph)
  end

  defp uses_linalg_matmul?(graph) do
    Enum.any?(graph.stages, fn
      {:dot, st} -> simple_float_gemm?(st)
      {:dot_fused, _} -> true
      _ -> false
    end)
  end

  defp uses_fused_matmul?(graph) do
    Enum.any?(graph.stages, fn
      {:dot_fused, _} -> true
      _ -> false
    end)
  end

  defp uses_linalg_bmm?(graph) do
    Enum.any?(graph.stages, fn
      {:dot, st} -> batched_float_gemm?(st)
      _ -> false
    end)
  end

  ## Single-stage parallel range fast path (multi-core pthread fan-out + per-core SIMD)

  defp emit_parallel_range_body(graph) do
    [{:fused_elem, st}] = graph.stages
    [out] = graph.outputs
    out_scalar = Types.mojo_scalar(st.type)
    out_dtype = Types.mojo_dtype(st.type)

    input_bindings =
      Enum.map_join(graph.inputs, "\n", fn inp ->
        sc = Types.mojo_scalar(inp.type)

        "    var b_#{inp.node_id} = Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(inputs[unsafe_offset=#{inp.slot}]))"
      end)

    out_binding =
      "    var b_#{out.node_id} = Pointer[#{out_scalar}, MutAnyOrigin](unsafe_from_address=Int(outputs[unsafe_offset=#{out.slot}]))"

    body =
      if st.simd? do
        emit_fused_simd_range(st, graph.nodes, out_dtype, "start_idx", "end_idx")
      else
        emit_fused_scalar_range(st, graph.nodes, "start_idx", "end_idx")
      end

    range_dim_header =
      case Ops.used_dim_indices(body) do
        [] ->
          "    _ = dims_ptr\n    _ = num_dims"

        idxs ->
          (["    _ = num_dims"] ++
             Enum.map(idxs, fn i -> "    var _dim_#{i} = dims_ptr[unsafe_offset=#{i}]" end))
          |> Enum.join("\n")
      end

    size_expr = SymDim.to_mojo_int(st.size)

    entry_dim_header =
      case Ops.used_dim_indices(size_expr) do
        [] ->
          ""

        idxs ->
          Enum.map_join(idxs, "\n", fn i ->
            "    var _dim_#{i} = dims_ptr[unsafe_offset=#{i}]"
          end) <> "\n"
      end

    """
    @export("dfm_entry_range")
    def dfm_entry_range(
        inputs: Pointer[UInt64, MutAnyOrigin],
        outputs: Pointer[UInt64, MutAnyOrigin],
        start_idx: Int64,
        end_idx: Int64,
        cpu_ctx_addr: UInt64,
        dims_ptr: Pointer[Int64, MutAnyOrigin],
        num_dims: Int64,
    ) abi("C") -> c_int:
        _ = cpu_ctx_addr
    #{range_dim_header}
    #{input_bindings}
    #{out_binding}
        var s = Int(start_idx)
        var e = Int(end_idx)
    #{body}
        return 0

    @export("dfm_entry")
    def dfm_entry(
        inputs: Pointer[UInt64, MutAnyOrigin],
        outputs: Pointer[UInt64, MutAnyOrigin],
        cpu_ctx_addr: UInt64,
        dims_ptr: Pointer[Int64, MutAnyOrigin],
        num_dims: Int64,
    ) abi("C") -> c_int:
    #{entry_dim_header}    return dfm_entry_range(inputs, outputs, Int64(0), Int64(#{size_expr}), cpu_ctx_addr, dims_ptr, num_dims)
    """
  end

  ## General multi-stage CPU module

  defp emit_multistage_body(graph) do
    buf_map = build_buffer_map(graph)

    input_bindings =
      Enum.map_join(graph.inputs, "\n", fn inp ->
        sc = Types.mojo_scalar(inp.type)

        "    var b_#{inp.node_id} = Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(inputs[unsafe_offset=#{inp.slot}]))"
      end)

    output_bindings =
      Enum.map_join(graph.outputs, "\n", fn out ->
        sc = Types.mojo_scalar(out.type)

        "    var out_#{out.slot} = Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(outputs[unsafe_offset=#{out.slot}]))"
      end)

    # Map primary output node_id to its output slot pointer directly to avoid extra copy
    primary_out_aliases =
      graph.outputs
      |> Enum.uniq_by(& &1.node_id)
      |> Enum.reject(fn out -> Enum.any?(graph.inputs, &(&1.node_id == out.node_id)) end)
      |> Enum.map_join("\n", fn out ->
        "    var b_#{out.node_id} = out_#{out.slot}"
      end)

    temp_allocs =
      Enum.map_join(graph.temp_buffers, "\n", fn tmp ->
        sc = Types.mojo_scalar(tmp.type)
        fill = Types.format_literal(0, tmp.type)
        cnt = SymDim.to_mojo_int(SymDim.max_one(tmp.size))

        """
            var _tmp_list_#{tmp.node_id} = List[#{sc}](length=#{cnt}, fill=#{fill})
            var b_#{tmp.node_id} = Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(_tmp_list_#{tmp.node_id}.unsafe_ptr()))
        """
        |> String.trim_trailing()
      end)

    stage_blocks =
      Enum.map_join(graph.stages, "\n\n", fn stage ->
        emit_stage(stage, graph.nodes, buf_map)
      end)

    # Copy any output that directly aliases an input or duplicates an earlier output
    extra_copies =
      graph.outputs
      |> Enum.with_index()
      |> Enum.flat_map(fn {out, idx} ->
        is_input? = Enum.any?(graph.inputs, &(&1.node_id == out.node_id))
        earlier_same? = Enum.any?(Enum.take(graph.outputs, idx), &(&1.node_id == out.node_id))

        if is_input? or earlier_same? do
          [
            """
                for _i in range(#{SymDim.to_mojo_int(out.size)}):
                    out_#{out.slot}[unsafe_offset=_i] = b_#{out.node_id}[unsafe_offset=_i]
            """
            |> String.trim_trailing()
          ]
        else
          []
        end
      end)
      |> Enum.join("\n")

    # Keep owning temp Lists alive past all stages so ASAP destruction never frees a live unsafe_ptr.
    temp_keepalives =
      Enum.map_join(graph.temp_buffers, "\n", fn tmp ->
        "    _ = _tmp_list_#{tmp.node_id}^"
      end)

    cpu_ctx_binding =
      if needs_cpu_ctx?(graph) do
        "    var _cpu_ctx = Pointer[DeviceContext, MutAnyOrigin](unsafe_from_address=Int(cpu_ctx_addr))"
      else
        "    _ = cpu_ctx_addr"
      end

    body_sections =
      [
        input_bindings,
        output_bindings,
        primary_out_aliases,
        temp_allocs,
        stage_blocks,
        extra_copies,
        temp_keepalives
      ]
      |> Enum.reject(&(&1 == ""))

    dim_header =
      case body_sections |> Enum.join("\n") |> Ops.used_dim_indices() do
        [] ->
          ["    _ = dims_ptr", "    _ = num_dims"]

        idxs ->
          ["    _ = num_dims"] ++
            Enum.map(idxs, fn i -> "    var _dim_#{i} = dims_ptr[unsafe_offset=#{i}]" end)
      end

    sections =
      ([cpu_ctx_binding] ++ dim_header ++ body_sections)
      |> Enum.join("\n")

    custom_defs =
      graph.stages
      |> Enum.flat_map(fn
        {:custom_kernel, %{id: id, spec: %{cpu: cpu_src, cpu_symbol: sym}}}
        when is_binary(cpu_src) ->
          kname = "_dfm_custom_cpu_#{id}_#{sym}"
          [Ops.rename_mojo_def(cpu_src, sym, kname)]

        _ ->
          []
      end)
      |> Enum.join("\n\n")

    uses_raising? =
      uses_linalg_matmul?(graph) or uses_linalg_bmm?(graph) or
        Enum.any?(graph.stages, fn
          {:custom_kernel, %{spec: %{cpu_raises?: true}}} -> true
          _ -> false
        end)

    entry_fn =
      if uses_raising? do
        indented =
          sections
          |> String.split("\n")
          |> Enum.map_join("\n", &("    " <> &1))

        """
        @export("dfm_entry")
        def dfm_entry(
            inputs: Pointer[UInt64, MutAnyOrigin],
            outputs: Pointer[UInt64, MutAnyOrigin],
            cpu_ctx_addr: UInt64,
            dims_ptr: Pointer[Int64, MutAnyOrigin],
            num_dims: Int64,
        ) abi("C") -> c_int:
            try:
        #{indented}
                return 0
            except:
                return -1
        """
      else
        """
        @export("dfm_entry")
        def dfm_entry(
            inputs: Pointer[UInt64, MutAnyOrigin],
            outputs: Pointer[UInt64, MutAnyOrigin],
            cpu_ctx_addr: UInt64,
            dims_ptr: Pointer[Int64, MutAnyOrigin],
            num_dims: Int64,
        ) abi("C") -> c_int:
        #{sections}
            return 0
        """
      end

    [custom_defs, entry_fn]
    |> Enum.reject(&(&1 == ""))
    |> Enum.join("\n\n")
  end

  defp build_buffer_map(graph) do
    ids =
      Enum.map(graph.inputs, & &1.node_id) ++
        Enum.map(graph.temp_buffers, & &1.node_id) ++
        Enum.map(graph.outputs, & &1.node_id)

    Map.new(ids, fn id -> {id, "b_#{id}"} end)
  end

  ## Stage Emitters

  defp emit_stage({:fused_elem, st}, all_nodes, _buf_map) do
    out_dtype = Types.mojo_dtype(st.type)

    if SymDim.static_eq?(st.size, 0) do
      "    # stage #{st.id}: empty fused elementwise"
    else
      header = "    # stage #{st.id}: fused elementwise (simd=#{st.simd?})"

      body =
        if st.simd? do
          emit_fused_simd_fixed(st, all_nodes, out_dtype)
        else
          emit_fused_scalar_fixed(st, all_nodes)
        end

      header <> "\n" <> body
    end
  end

  defp emit_stage({:view_alias, st}, _all_nodes, _buf_map) do
    "    # stage #{st.id}: zero-copy view alias -> b_#{st.src}\n    var b_#{st.out_node} = b_#{st.src}"
  end

  defp emit_stage({:reduce, st}, _all_nodes, _buf_map) do
    emit_reduce(st)
  end

  defp emit_stage({:dot, st}, _all_nodes, _buf_map) do
    cond do
      simple_float_gemm?(st) -> emit_linalg_gemm_2d(st)
      batched_float_gemm?(st) -> emit_linalg_batched_gemm(st)
      simple_gemm?(st) -> emit_gemm_2d(st)
      batched_gemm?(st) -> emit_batched_gemm(st)
      true -> emit_general_dot(st)
    end
  end

  defp emit_stage({:dot_fused, st}, all_nodes, _buf_map) do
    emit_linalg_gemm_2d_fused(st, all_nodes)
  end

  defp emit_stage({:transpose, st}, _all_nodes, _buf_map) do
    emit_transpose(st)
  end

  defp emit_stage({:slice, st}, _all_nodes, _buf_map) do
    emit_slice(st)
  end

  defp emit_stage({:concatenate, st}, _all_nodes, _buf_map) do
    emit_concatenate(st)
  end

  defp emit_stage({:custom_kernel, st}, _all_nodes, _buf_map) do
    kname = "_dfm_custom_cpu_#{st.id}_#{st.spec.cpu_symbol}"
    dyn_args = Enum.map(st.spec.dynamic_args, &SymDim.to_mojo_i64/1)
    call_args = Enum.join(Enum.map(st.inputs ++ st.outputs, &"b_#{&1}") ++ dyn_args, ", ")
    label = st.spec.name || st.spec.cpu_symbol
    "    # stage #{st.id}: custom Mojo CPU kernel (#{label})\n    #{kname}(#{call_args})"
  end

  ## Fused Elementwise (SIMD & Scalar)

  defp emit_fused_simd_range(st, all_nodes, out_dtype, _start_var, _end_var) do
    {stmts, out_var} = emit_fused_body_stmts(st, all_nodes, "width", "idx", "        ")

    """
        comptime nelts_#{st.id} = simd_width_of[#{out_dtype}]()
        var count_#{st.id} = e - s
        def _stage_#{st.id}[width: Int](_off: Int) {imm}:
            var idx = s + _off
    #{stmts}
            b_#{st.out_node}.unsafe_store[width=width](idx, #{out_var})
        vectorize[nelts_#{st.id}](count_#{st.id}, _stage_#{st.id})
    """
    |> String.trim_trailing()
  end

  defp emit_fused_scalar_range(st, all_nodes, _start_var, _end_var) do
    {stmts, out_var} = emit_fused_body_stmts(st, all_nodes, nil, "idx", "        ")

    """
        for idx in range(s, e):
    #{stmts}
            b_#{st.out_node}[unsafe_offset=idx] = #{out_var}
    """
    |> String.trim_trailing()
  end

  defp emit_fused_simd_fixed(st, all_nodes, out_dtype) do
    {stmts, out_var} = emit_fused_body_stmts(st, all_nodes, "width", "idx", "        ")
    size_e = SymDim.to_mojo_int(st.size)

    """
        comptime nelts_#{st.id} = simd_width_of[#{out_dtype}]()
        def _stage_#{st.id}[width: Int](idx: Int) {imm}:
    #{stmts}
            b_#{st.out_node}.unsafe_store[width=width](idx, #{out_var})
        if #{size_e} > 0:
            vectorize[nelts_#{st.id}](#{size_e}, _stage_#{st.id})
    """
    |> String.trim_trailing()
  end

  defp emit_fused_scalar_fixed(st, all_nodes) do
    {stmts, out_var} = emit_fused_body_stmts(st, all_nodes, nil, "idx", "        ")

    """
        for idx in range(#{SymDim.to_mojo_int(st.size)}):
    #{stmts}
            b_#{st.out_node}[unsafe_offset=idx] = #{out_var}
    """
    |> String.trim_trailing()
  end

  defp emit_fused_body_stmts(st, all_nodes, width, idx_var, indent) do
    scope_ids = MapSet.new(st.nodes, & &1.id)
    buf_fn = fn id -> "b_#{id}" end

    # Pre-load any external materialized inputs used directly (not solely via :broadcast)
    direct_ext =
      st.nodes
      |> Enum.flat_map(fn node ->
        if node.op == :broadcast, do: [], else: node.args
      end)
      |> Enum.filter(&(not MapSet.member?(scope_ids, &1)))
      |> Enum.uniq()
      |> Enum.sort()

    ext_loads =
      Enum.map(direct_ext, fn eid ->
        node = Map.fetch!(all_nodes, eid)

        expr =
          cond do
            SymDim.static_eq?(Types.shape_size(node.shape), 1) ->
              v = "b_#{eid}[unsafe_offset=0]"
              if width, do: "SIMD[#{Types.mojo_dtype(node.type)}, #{width}](#{v})", else: v

            width != nil ->
              "b_#{eid}.unsafe_load[width=#{width}](#{idx_var})"

            true ->
              "b_#{eid}[unsafe_offset=#{idx_var}]"
          end

        "#{indent}var v_#{eid} = #{expr}"
      end)

    ref_fn = fn id -> "v_#{id}" end

    node_stmts =
      Enum.map(st.nodes, fn node ->
        expr = Ops.emit_node_expr(node, all_nodes, width, idx_var, ref_fn, buf_fn)
        "#{indent}var v_#{node.id} = #{expr}"
      end)

    {Enum.join(ext_loads ++ node_stmts, "\n"), "v_#{st.out_node}"}
  end

  ## Reductions

  defp emit_reduce(st) do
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

    out_dtype = Types.mojo_dtype(st.type)

    cast_elem = fn expr ->
      if st.input_type == st.type, do: expr, else: "(#{expr}).cast[#{out_dtype}]()"
    end

    contiguous_suffix? =
      red_axes == Enum.to_list((rank - length(red_axes))..(rank - 1)//1)

    header = "    # stage #{st.id}: reduce #{st.op} axes=#{inspect(red_axes)}"

    if SymDim.static_eq?(red_size, 0) do
      init = reduce_identity(st.op, st.type)

      """
      #{header}
          for _o in range(#{SymDim.to_mojo_int(st.size)}):
              b_#{st.out_node}[unsafe_offset=_o] = #{init}
      """
      |> String.trim_trailing()
    else
      {base_expr, elem_idx_expr} =
        if contiguous_suffix? do
          {"_o * #{SymDim.to_mojo_int(red_size)}", "_base + _r"}
        else
          base_terms =
            kept_axes
            |> Enum.with_index()
            |> Enum.map(fn {ax, k_pos} ->
              c = Ops.coord_expr("_o", k_pos, kept_dims, kept_strides)
              s = Enum.at(in_strides, ax)
              if SymDim.static_eq?(s, 1), do: c, else: "(#{c}) * #{SymDim.to_mojo_int(s)}"
            end)

          base = if base_terms == [], do: "0", else: Enum.join(base_terms, " + ")

          red_terms =
            red_axes
            |> Enum.with_index()
            |> Enum.map(fn {ax, r_pos} ->
              c = Ops.coord_expr("_r", r_pos, red_dims, red_strides)
              s = Enum.at(in_strides, ax)
              if SymDim.static_eq?(s, 1), do: c, else: "(#{c}) * #{SymDim.to_mojo_int(s)}"
            end)

          red_off = if red_terms == [], do: "0", else: Enum.join(red_terms, " + ")
          {base, "_base + #{red_off}"}
        end

      first_val = cast_elem.("b_#{st.input}[unsafe_offset=_base]")
      next_val = cast_elem.("b_#{st.input}[unsafe_offset=#{elem_idx_expr}]")
      update = reduce_update(st.op, "_acc", next_val)

      """
      #{header}
          for _o in range(#{SymDim.to_mojo_int(st.size)}):
              var _base = #{base_expr}
              var _acc = #{first_val}
              for _r in range(1, #{SymDim.to_mojo_int(red_size)}):
                  #{update}
              b_#{st.out_node}[unsafe_offset=_o] = _acc
      """
      |> String.trim_trailing()
    end
  end

  defp reduce_identity(:sum, type), do: Types.format_literal(0, type)
  defp reduce_identity(:product, type), do: Types.format_literal(1, type)

  defp reduce_identity(:reduce_max, {:f, bits}) do
    sc = Types.mojo_scalar({:f, bits})
    "#{sc}(-1.0e38)"
  end

  defp reduce_identity(:reduce_max, {:bf, 16}), do: "BFloat16(-3.0e38)"
  defp reduce_identity(:reduce_max, {:u, bits}), do: Types.format_literal(0, {:u, bits})
  defp reduce_identity(:reduce_max, {:s, 8}), do: "Int8(-128)"
  defp reduce_identity(:reduce_max, {:s, 16}), do: "Int16(-32768)"
  defp reduce_identity(:reduce_max, {:s, 32}), do: "Int32(-2147483648)"
  defp reduce_identity(:reduce_max, {:s, 64}), do: "Int64(-9223372036854775807)"

  defp reduce_identity(:reduce_min, {:f, bits}) do
    sc = Types.mojo_scalar({:f, bits})
    "#{sc}(1.0e38)"
  end

  defp reduce_identity(:reduce_min, {:bf, 16}), do: "BFloat16(3.0e38)"
  defp reduce_identity(:reduce_min, {:u, 8}), do: "UInt8(255)"
  defp reduce_identity(:reduce_min, {:u, 16}), do: "UInt16(65535)"
  defp reduce_identity(:reduce_min, {:u, 32}), do: "UInt32(4294967295)"
  defp reduce_identity(:reduce_min, {:u, 64}), do: "UInt64(18446744073709551615)"
  defp reduce_identity(:reduce_min, {:s, 8}), do: "Int8(127)"
  defp reduce_identity(:reduce_min, {:s, 16}), do: "Int16(32767)"
  defp reduce_identity(:reduce_min, {:s, 32}), do: "Int32(2147483647)"
  defp reduce_identity(:reduce_min, {:s, 64}), do: "Int64(9223372036854775807)"

  defp reduce_update(:sum, acc, v), do: "#{acc} += #{v}"
  defp reduce_update(:product, acc, v), do: "#{acc} *= #{v}"
  defp reduce_update(:reduce_max, acc, v), do: "#{acc} = max(#{acc}, #{v})"
  defp reduce_update(:reduce_min, acc, v), do: "#{acc} = min(#{acc}, #{v})"

  ## Dot / MatMul

  defp simple_gemm?(st) do
    tuple_size(st.lhs_shape) == 2 and tuple_size(st.rhs_shape) == 2 and
      st.c1 == [1] and st.b1 == [] and st.c2 == [0] and st.b2 == [] and
      st.lhs_type == st.type and st.rhs_type == st.type
  end

  defp simple_float_gemm?(st), do: simple_gemm?(st) and st.type in [{:f, 32}, {:f, 64}]

  defp batched_gemm?(st) do
    r1 = tuple_size(st.lhs_shape)
    r2 = tuple_size(st.rhs_shape)
    nb = length(st.b1)

    r1 >= 3 and r1 == r2 and nb == r1 - 2 and
      st.b1 == Enum.to_list(0..(nb - 1)//1) and
      st.b2 == st.b1 and
      st.c1 == [r1 - 1] and st.c2 == [r2 - 2] and
      st.lhs_type == st.type and st.rhs_type == st.type
  end

  defp batched_float_gemm?(st), do: batched_gemm?(st) and st.type in [{:f, 32}, {:f, 64}]

  defp guard_cpu_block(block, exprs) do
    needed =
      exprs
      |> Enum.reject(&SymDim.always_positive?/1)
      |> Enum.uniq()

    case needed do
      [] ->
        block

      list ->
        cond_str = Enum.map_join(list, " and ", fn e -> "#{SymDim.to_mojo_int(e)} > 0" end)

        indented =
          block
          |> String.split("\n")
          |> Enum.map_join("\n", &("    " <> &1))

        "    if #{cond_str}:\n#{indented}"
    end
  end

  defp emit_linalg_gemm_2d(st) do
    {m, k} = st.lhs_shape
    {_k, n} = st.rhs_shape

    block =
      """
          var _ta_#{st.id} = TileTensor(b_#{st.lhs}, #{SymDim.to_mojo_row_major([m, k])})
          var _tb_#{st.id} = TileTensor(b_#{st.rhs}, #{SymDim.to_mojo_row_major([k, n])})
          var _tc_#{st.id} = TileTensor(b_#{st.out_node}, #{SymDim.to_mojo_row_major([m, n])})
          matmul[target="cpu"](_tc_#{st.id}, _ta_#{st.id}, _tb_#{st.id}, _cpu_ctx[])
      """
      |> String.trim_trailing()
      |> guard_cpu_block([m, k, n])

    "    # stage #{st.id}: MAX linalg.matmul CPU\n" <> block
  end

  defp emit_linalg_gemm_2d_fused(st, all_nodes) do
    dot = st.dot
    {m, k} = dot.lhs_shape
    {_k, n} = dot.rhs_shape

    ptr_fn = fn id -> "b_#{id}" end
    {_captured_ids, ep_fn_code} = Ops.emit_matmul_epilogue_fn(st, all_nodes, ptr_fn, "    ")

    header = "    # stage #{st.id}: MAX linalg.matmul + fused epilogue CPU"

    call_block =
      """
          var _ta_#{st.id} = TileTensor(b_#{dot.lhs}, #{SymDim.to_mojo_row_major([m, k])})
          var _tb_#{st.id} = TileTensor(b_#{dot.rhs}, #{SymDim.to_mojo_row_major([k, n])})
          var _tc_#{st.id} = TileTensor(b_#{st.out_node}, #{SymDim.to_mojo_row_major([m, n])})
          matmul[target="cpu", elementwise_compute_lambda_fn=_ep_#{st.id}](_tc_#{st.id}, _ta_#{st.id}, _tb_#{st.id}, _cpu_ctx[])
      """
      |> String.trim_trailing()
      |> guard_cpu_block([m, k, n])

    Enum.join([header, ep_fn_code, call_block], "\n")
  end

  defp emit_linalg_batched_gemm(st) do
    dims1 = Tuple.to_list(st.lhs_shape)
    dims2 = Tuple.to_list(st.rhs_shape)
    nb = length(st.b1)
    batch_total = dims1 |> Enum.take(nb) |> Enum.reduce(1, &SymDim.mul(&2, &1))
    m = Enum.at(dims1, nb)
    k = Enum.at(dims1, nb + 1)
    n = Enum.at(dims2, nb + 1)

    block =
      """
          var _ta_#{st.id} = TileTensor(b_#{st.lhs}, #{SymDim.to_mojo_row_major([batch_total, m, k])})
          var _tb_#{st.id} = TileTensor(b_#{st.rhs}, #{SymDim.to_mojo_row_major([batch_total, k, n])})
          var _tc_#{st.id} = TileTensor(b_#{st.out_node}, #{SymDim.to_mojo_row_major([batch_total, m, n])})
          batched_matmul[target="cpu"](_tc_#{st.id}, _ta_#{st.id}, _tb_#{st.id}, context=_cpu_ctx[])
      """
      |> String.trim_trailing()
      |> guard_cpu_block([batch_total, m, k, n])

    "    # stage #{st.id}: MAX linalg.bmm CPU\n" <> block
  end

  defp emit_gemm_2d(st) do
    {m, k} = st.lhs_shape
    {_k, n} = st.rhs_shape
    dtype = Types.mojo_dtype(st.type)
    zero = Types.format_literal(0, st.type)
    m_e = SymDim.to_mojo_int(m)
    k_e = SymDim.to_mojo_int(k)
    n_e = SymDim.to_mojo_int(n)
    mn_e = SymDim.to_mojo_int(SymDim.mul(m, n))

    """
        # stage #{st.id}: 2D SIMD GEMM
        comptime nelts_#{st.id} = simd_width_of[#{dtype}]()
        for _idx in range(#{mn_e}):
            b_#{st.out_node}[unsafe_offset=_idx] = #{zero}
        if #{n_e} > 0:
            for _i in range(#{m_e}):
                var _c_row = _i * #{n_e}
                var _a_row = _i * #{k_e}
                for _k in range(#{k_e}):
                    var _a_ik = b_#{st.lhs}[unsafe_offset=_a_row + _k]
                    var _b_row = _k * #{n_e}
                    def _gemm_#{st.id}[width: Int](_j: Int) {imm}:
                        var _c = b_#{st.out_node}.unsafe_load[width=width](_c_row + _j)
                        var _b = b_#{st.rhs}.unsafe_load[width=width](_b_row + _j)
                        b_#{st.out_node}.unsafe_store[width=width](_c_row + _j, _c + _a_ik * _b)
                    vectorize[nelts_#{st.id}](#{n_e}, _gemm_#{st.id})
    """
    |> String.trim_trailing()
  end

  defp emit_batched_gemm(st) do
    dims1 = Tuple.to_list(st.lhs_shape)
    dims2 = Tuple.to_list(st.rhs_shape)
    nb = length(st.b1)
    batch_total = dims1 |> Enum.take(nb) |> Enum.reduce(1, &SymDim.mul(&2, &1))
    m = Enum.at(dims1, nb)
    k = Enum.at(dims1, nb + 1)
    n = Enum.at(dims2, nb + 1)
    dtype = Types.mojo_dtype(st.type)
    zero = Types.format_literal(0, st.type)
    b_e = SymDim.to_mojo_int(batch_total)
    m_e = SymDim.to_mojo_int(m)
    k_e = SymDim.to_mojo_int(k)
    n_e = SymDim.to_mojo_int(n)
    mk_e = SymDim.to_mojo_int(SymDim.mul(m, k))
    kn_e = SymDim.to_mojo_int(SymDim.mul(k, n))
    mn_e = SymDim.to_mojo_int(SymDim.mul(m, n))
    bmn_e = SymDim.to_mojo_int(SymDim.mul(batch_total, SymDim.mul(m, n)))

    """
        # stage #{st.id}: Batched SIMD GEMM
        comptime nelts_#{st.id} = simd_width_of[#{dtype}]()
        for _idx in range(#{bmn_e}):
            b_#{st.out_node}[unsafe_offset=_idx] = #{zero}
        if #{n_e} > 0:
            for _b in range(#{b_e}):
                var _a_base = _b * #{mk_e}
                var _b_base = _b * #{kn_e}
                var _c_base = _b * #{mn_e}
                for _i in range(#{m_e}):
                    var _c_row = _c_base + _i * #{n_e}
                    var _a_row = _a_base + _i * #{k_e}
                    for _k in range(#{k_e}):
                        var _a_ik = b_#{st.lhs}[unsafe_offset=_a_row + _k]
                        var _b_row = _b_base + _k * #{n_e}
                        def _bgemm_#{st.id}[width: Int](_j: Int) {imm}:
                            var _c = b_#{st.out_node}.unsafe_load[width=width](_c_row + _j)
                            var _bv = b_#{st.rhs}.unsafe_load[width=width](_b_row + _j)
                            b_#{st.out_node}.unsafe_store[width=width](_c_row + _j, _c + _a_ik * _bv)
                        vectorize[nelts_#{st.id}](#{n_e}, _bgemm_#{st.id})
    """
    |> String.trim_trailing()
  end

  defp emit_general_dot(st) do
    dims1 = Tuple.to_list(st.lhs_shape)
    dims2 = Tuple.to_list(st.rhs_shape)
    strides1 = Types.row_major_strides(st.lhs_shape)
    strides2 = Types.row_major_strides(st.rhs_shape)
    out_dims = Tuple.to_list(st.out_shape)
    out_strides = Types.row_major_strides(st.out_shape)

    free1 = Enum.to_list(0..(length(dims1) - 1)//1) -- (st.b1 ++ st.c1)
    free2 = Enum.to_list(0..(length(dims2) - 1)//1) -- (st.b2 ++ st.c2)

    nb = length(st.b1)
    nf1 = length(free1)

    c_dims = Enum.map(st.c1, &Enum.at(dims1, &1))
    c_strides = Types.row_major_strides(List.to_tuple(c_dims))
    c_size = Enum.reduce(c_dims, 1, &SymDim.mul(&2, &1))

    lhs_base_terms =
      Enum.with_index(st.b1, fn ax, out_ax ->
        term_for_coord("_o", out_ax, out_dims, out_strides, Enum.at(strides1, ax))
      end) ++
        Enum.with_index(free1, fn ax, idx ->
          term_for_coord("_o", nb + idx, out_dims, out_strides, Enum.at(strides1, ax))
        end)

    rhs_base_terms =
      Enum.with_index(st.b2, fn ax, out_ax ->
        term_for_coord("_o", out_ax, out_dims, out_strides, Enum.at(strides2, ax))
      end) ++
        Enum.with_index(free2, fn ax, idx ->
          term_for_coord("_o", nb + nf1 + idx, out_dims, out_strides, Enum.at(strides2, ax))
        end)

    lhs_k_terms =
      Enum.with_index(st.c1, fn ax, k_pos ->
        term_for_coord("_k", k_pos, c_dims, c_strides, Enum.at(strides1, ax))
      end)

    rhs_k_terms =
      Enum.with_index(st.c2, fn ax, k_pos ->
        term_for_coord("_k", k_pos, c_dims, c_strides, Enum.at(strides2, ax))
      end)

    join_terms = fn
      [] -> "0"
      list -> Enum.join(list, " + ")
    end

    out_dtype = Types.mojo_dtype(st.type)
    zero = Types.format_literal(0, st.type)

    lhs_val =
      if st.lhs_type == st.type,
        do: "b_#{st.lhs}[unsafe_offset=_l_base + #{join_terms.(lhs_k_terms)}]",
        else:
          "(b_#{st.lhs}[unsafe_offset=_l_base + #{join_terms.(lhs_k_terms)}]).cast[#{out_dtype}]()"

    rhs_val =
      if st.rhs_type == st.type,
        do: "b_#{st.rhs}[unsafe_offset=_r_base + #{join_terms.(rhs_k_terms)}]",
        else:
          "(b_#{st.rhs}[unsafe_offset=_r_base + #{join_terms.(rhs_k_terms)}]).cast[#{out_dtype}]()"

    """
        # stage #{st.id}: General dot contraction
        for _o in range(#{SymDim.to_mojo_int(st.size)}):
            var _l_base = #{join_terms.(lhs_base_terms)}
            var _r_base = #{join_terms.(rhs_base_terms)}
            var _acc = #{zero}
            for _k in range(#{SymDim.to_mojo_int(c_size)}):
                _acc += #{lhs_val} * #{rhs_val}
            b_#{st.out_node}[unsafe_offset=_o] = _acc
    """
    |> String.trim_trailing()
  end

  ## Transpose, Slice, Concatenate

  defp emit_transpose(st) do
    out_dims = Tuple.to_list(st.out_shape)
    out_strides = Types.row_major_strides(st.out_shape)
    in_strides = Types.row_major_strides(st.input_shape)

    # out[i_0, ..., i_{r-1}] = in[coord where in_axis = axes[out_ax]]
    src_terms =
      st.axes
      |> Enum.with_index()
      |> Enum.map(fn {in_ax, out_ax} ->
        term_for_coord("_o", out_ax, out_dims, out_strides, Enum.at(in_strides, in_ax))
      end)

    src_expr = if src_terms == [], do: "0", else: Enum.join(src_terms, " + ")

    """
        # stage #{st.id}: transpose axes=#{inspect(st.axes)}
        for _o in range(#{SymDim.to_mojo_int(st.size)}):
            b_#{st.out_node}[unsafe_offset=_o] = b_#{st.input}[unsafe_offset=#{src_expr}]
    """
    |> String.trim_trailing()
  end

  defp emit_slice(st) do
    out_dims = Tuple.to_list(st.out_shape)
    out_strides = Types.row_major_strides(st.out_shape)
    in_strides = Types.row_major_strides(st.input_shape)

    src_terms =
      Enum.with_index(out_dims, fn _dim, ax ->
        c = Ops.coord_expr("_o", ax, out_dims, out_strides)
        start = Enum.at(st.starts, ax)
        step = Enum.at(st.strides, ax)
        in_stride = Enum.at(in_strides, ax)

        coord =
          cond do
            SymDim.static_eq?(start, 0) and SymDim.static_eq?(step, 1) ->
              c

            SymDim.static_eq?(start, 0) ->
              "(#{c}) * #{SymDim.to_mojo_int(step)}"

            SymDim.static_eq?(step, 1) ->
              "(#{SymDim.to_mojo_int(start)} + (#{c}))"

            true ->
              "(#{SymDim.to_mojo_int(start)} + (#{c}) * #{SymDim.to_mojo_int(step)})"
          end

        if SymDim.static_eq?(in_stride, 1),
          do: coord,
          else: "(#{coord}) * #{SymDim.to_mojo_int(in_stride)}"
      end)

    src_expr = if src_terms == [], do: "0", else: Enum.join(src_terms, " + ")

    """
        # stage #{st.id}: slice
        for _o in range(#{SymDim.to_mojo_int(st.size)}):
            b_#{st.out_node}[unsafe_offset=_o] = b_#{st.input}[unsafe_offset=#{src_expr}]
    """
    |> String.trim_trailing()
  end

  defp emit_concatenate(st) do
    out_strides = Types.row_major_strides(st.out_shape)
    axis = st.axis
    out_dtype = Types.mojo_dtype(st.type)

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
                do: "(#{c} + #{SymDim.to_mojo_int(axis_offset)})",
                else: c

            os = Enum.at(out_strides, ax)

            if SymDim.static_eq?(os, 1),
              do: shifted,
              else: "(#{shifted}) * #{SymDim.to_mojo_int(os)}"
          end)

        dst_expr = if dst_terms == [], do: "0", else: Enum.join(dst_terms, " + ")

        val_expr =
          if inp.type == st.type,
            do: "b_#{inp.id}[unsafe_offset=_i]",
            else: "(b_#{inp.id}[unsafe_offset=_i]).cast[#{out_dtype}]()"

        block =
          """
              for _i in range(#{SymDim.to_mojo_int(in_size)}):
                  b_#{st.out_node}[unsafe_offset=#{dst_expr}] = #{val_expr}
          """
          |> String.trim_trailing()

        {block, SymDim.add(axis_offset, axis_len)}
      end)

    "    # stage #{st.id}: concatenate axis=#{axis}\n" <> Enum.join(blocks, "\n")
  end

  defp term_for_coord(idx_var, ax, dims, strides, target_stride) do
    c = Ops.coord_expr(idx_var, ax, dims, strides)

    if SymDim.static_eq?(target_stride, 1),
      do: c,
      else: "(#{c}) * #{SymDim.to_mojo_int(target_stride)}"
  end
end
