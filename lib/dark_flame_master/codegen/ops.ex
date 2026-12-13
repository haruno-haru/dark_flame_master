defmodule DarkFlameMaster.Codegen.Ops do
  @moduledoc """
  Shared Mojo 1.2 expression and indexing emitters used by both CPU and GPU backends.
  """

  alias DarkFlameMaster.{SymDim, Types}

  @math_import_map %{
    exp: "exp",
    expm1: "expm1",
    log: "log",
    log1p: "log1p",
    sqrt: "sqrt",
    rsqrt: "rsqrt",
    cbrt: "cbrt",
    sin: "sin",
    cos: "cos",
    tan: "tan",
    sinh: "sinh",
    cosh: "cosh",
    tanh: "tanh",
    sigmoid: "exp",
    erf: "erf",
    ceil: "ceil",
    floor: "floor",
    round: "round"
  }

  @doc """
  Collects the sorted list of `std.math` symbols needed by all stages in a graph.
  """
  @spec required_math_imports(DarkFlameMaster.Graph.t()) :: [String.t()]
  def required_math_imports(graph) do
    graph.stages
    |> Enum.flat_map(fn
      {:fused_elem, st} ->
        Enum.flat_map(st.nodes, fn node ->
          case Map.fetch(@math_import_map, node.op) do
            {:ok, sym} -> [sym]
            :error -> []
          end
        end)

      {:dot_fused, st} ->
        Enum.flat_map(st.epilogue.nodes, fn node ->
          case Map.fetch(@math_import_map, node.op) do
            {:ok, sym} -> [sym]
            :error -> []
          end
        end)

      {:softmax, _st} ->
        ["exp2"]

      {:rms_norm, _st} ->
        ["rsqrt"]

      _ ->
        []
    end)
    |> Enum.uniq()
    |> Enum.sort()
  end

  @doc """
  Merges Mojo import lines, deduplicating symbols imported from the same module so user-supplied
  custom kernel imports never trigger duplicate-import compiler warnings.
  """
  @spec merge_mojo_imports([String.t() | nil]) :: String.t()
  def merge_mojo_imports(lines) do
    {from_order, from_syms, raw_lines} =
      lines
      |> Enum.reject(&(is_nil(&1) or String.trim(&1) == ""))
      |> Enum.reduce({[], %{}, []}, fn line, {order, map, raw} ->
        trimmed = String.trim(line)

        case Regex.run(~r/^from\s+([A-Za-z0-9_.]+)\s+import\s+(.+)$/, trimmed) do
          [_, mod, syms_str] ->
            syms =
              syms_str
              |> String.split(",")
              |> Enum.map(&String.trim/1)
              |> Enum.reject(&(&1 == ""))

            order = if Map.has_key?(map, mod), do: order, else: [mod | order]
            existing = Map.get(map, mod, [])
            merged = existing ++ Enum.reject(syms, &(&1 in existing))
            {order, Map.put(map, mod, merged), raw}

          nil ->
            raw = if trimmed in raw, do: raw, else: [trimmed | raw]
            {order, map, raw}
        end
      end)

    merged_froms =
      from_order
      |> Enum.reverse()
      |> Enum.map(fn mod ->
        "from #{mod} import #{Enum.join(Map.fetch!(from_syms, mod), ", ")}"
      end)

    Enum.join(merged_froms ++ Enum.reverse(raw_lines), "\n")
  end

  @doc """
  Rewrites the entry `def <symbol>` name in a custom Mojo kernel source string so multiple
  custom kernels in the same compiled module never collide.
  """
  @spec rename_mojo_def(String.t(), String.t(), String.t()) :: String.t()
  def rename_mojo_def(source, old_sym, new_sym) do
    Regex.replace(
      ~r/^(\s*def\s+)#{Regex.escape(old_sym)}(\s*[\(\[])/m,
      String.trim(source),
      "\\1#{new_sym}\\2",
      global: false
    )
  end

  @doc """
  Extracts sorted unique dynamic dimension indices (`_dim_0`, `_dim_1`, ...) referenced in a
  generated Mojo code snippet.
  """
  @spec used_dim_indices(String.t()) :: [non_neg_integer()]
  def used_dim_indices(code) when is_binary(code) do
    Regex.scan(~r/\b_dim_(\d+)\b/, code)
    |> Enum.map(fn [_, digits] -> String.to_integer(digits) end)
    |> Enum.uniq()
    |> Enum.sort()
  end

  @doc """
  Emits a Mojo 1.2 `elementwise_compute_lambda_fn` closure for a fused `:dot_fused` stage.

  `ptr_fn.(node_id)` returns the raw `Pointer` variable name captured by the epilogue.
  """
  def emit_matmul_epilogue_fn(st, all_nodes, ptr_fn, indent) do
    dot = st.dot
    ep = st.epilogue
    {m, n} = dot.out_shape
    dot_out = dot.out_node
    dot_dtype = Types.mojo_dtype(dot.type)
    scope_ids = MapSet.new(ep.nodes, & &1.id)
    ref_fn = fn id -> "v_#{id}" end

    captured_ids =
      ep.inputs
      |> Enum.reject(&(&1 == dot_out))
      |> Enum.uniq()
      |> Enum.sort()

    direct_ext =
      ep.nodes
      |> Enum.flat_map(fn node ->
        if node.op == :broadcast, do: [], else: node.args
      end)
      |> Enum.filter(&(not MapSet.member?(scope_ids, &1) and &1 != dot_out))
      |> Enum.uniq()
      |> Enum.sort()

    body_indent = indent <> "    "

    ext_loads =
      Enum.map(direct_ext, fn eid ->
        node = Map.fetch!(all_nodes, eid)

        expr =
          if SymDim.static_eq?(Types.shape_size(node.shape), 1) do
            "SIMD[#{Types.mojo_dtype(node.type)}, width](#{ptr_fn.(eid)}[unsafe_offset=0])"
          else
            "#{ptr_fn.(eid)}.unsafe_load[width=width](_flat)"
          end

        "#{body_indent}var v_#{eid} = #{expr}"
      end)

    node_stmts =
      Enum.map(ep.nodes, fn node ->
        expr =
          case node.op do
            :broadcast ->
              [cid] = node.args
              child = Map.fetch!(all_nodes, cid)
              cdt = Types.mojo_dtype(child.type)

              cond do
                child.op == :constant ->
                  Types.format_simd_literal(child.value, node.type, "width")

                child.op == :sym_constant ->
                  emit_sym_constant(child.const_spec, node.type, "width")

                cid == dot_out or MapSet.member?(scope_ids, cid) ->
                  "v_#{cid}"

                SymDim.static_eq?(Types.shape_size(child.shape), 1) ->
                  "SIMD[#{cdt}, width](#{ptr_fn.(cid)}[unsafe_offset=0])"

                child.shape == {m, n} ->
                  "#{ptr_fn.(cid)}.unsafe_load[width=width](_flat)"

                (child.shape == {n} and node.axes == [1]) or
                    (child.shape == {1, n} and node.axes == [0, 1]) ->
                  "#{ptr_fn.(cid)}.unsafe_load[width=width](_col)"

                (child.shape == {m} and node.axes == [0]) or
                    (child.shape == {m, 1} and node.axes == [0, 1]) ->
                  "SIMD[#{cdt}, width](#{ptr_fn.(cid)}[unsafe_offset=_row])"
              end

            _ ->
              emit_node_expr(node, all_nodes, "width", "_flat", ref_fn, ptr_fn)
          end

        "#{body_indent}var v_#{node.id} = #{expr}"
      end)

    compute_lines =
      ["#{body_indent}var v_#{dot_out} = val.cast[#{dot_dtype}]()"] ++ ext_loads ++ node_stmts

    body_text = Enum.join(compute_lines, "\n")
    uses_flat? = String.contains?(body_text, "_flat")
    uses_row? = uses_flat? or String.contains?(body_text, "_row")
    uses_col? = uses_flat? or String.contains?(body_text, "_col")

    coord_lines =
      [
        if(uses_row?, do: "#{body_indent}var _row = Int(idx[0].value())"),
        if(uses_col?, do: "#{body_indent}var _col = Int(idx[1].value())"),
        if(uses_flat?, do: "#{body_indent}var _flat = _row * #{SymDim.to_mojo_int(n)} + _col")
      ]
      |> Enum.reject(&is_nil/1)

    full_body = Enum.join(coord_lines ++ compute_lines, "\n")
    captured_dims = used_dim_indices(full_body)

    capture_names =
      Enum.map(captured_ids, ptr_fn) ++ Enum.map(captured_dims, &"_dim_#{&1}")

    capture_decorator =
      case capture_names do
        [] ->
          nil

        names ->
          "#{indent}@__copy_capture(#{Enum.join(names, ", ")})"
      end

    fn_lines =
      [
        "#{indent}@__parameter",
        "#{indent}@inline(.always)",
        capture_decorator,
        "#{indent}def _ep_#{st.id}[_dtype: DType, width: SIMDLength, *, alignment: Int = 1](",
        "#{body_indent}idx: Coord, val: SIMD[_dtype, width]",
        "#{indent}) capturing -> SIMD[_dtype, width]:"
      ]
      |> Enum.reject(&is_nil/1)

    return_line = "#{body_indent}return (v_#{ep.out_node}).cast[_dtype]()"

    {captured_ids, Enum.join(fn_lines ++ coord_lines ++ compute_lines ++ [return_line], "\n")}
  end

  @doc """
  Emits a Mojo expression for an elementwise node inside a fused stage.

  * `width` is `nil` for scalar code (GPU threads or scalar CPU loops) or `"width"` for SIMD `vectorize`.
  * `idx_var` is the flat index variable name (e.g., `"idx"`).
  * `ref_fn.(node_id)` returns the Mojo variable expression for a child node.
  * `buf_fn.(node_id)` returns the Mojo pointer variable name for a materialized buffer.
  """
  def emit_node_expr(node, all_nodes, width, idx_var, ref_fn, buf_fn) do
    dtype = Types.mojo_dtype(node.type)
    scalar = Types.mojo_scalar(node.type)

    case node.op do
      :constant ->
        lit(node.value, node.type, width)

      :sym_constant ->
        emit_sym_constant(node.const_spec, node.type, width)

      :iota ->
        emit_iota(node.shape, node.axis, node.type, idx_var)

      :eye ->
        emit_eye(node.shape, node.type, idx_var)

      op when op in [:reshape, :squeeze] ->
        [cid] = node.args
        ref_fn.(cid)

      :broadcast ->
        [cid] = node.args
        child = Map.fetch!(all_nodes, cid)

        cond do
          child.op == :constant ->
            lit(child.value, node.type, width)

          child.op == :sym_constant ->
            emit_sym_constant(child.const_spec, node.type, width)

          SymDim.static_eq?(Types.shape_size(child.shape), 1) ->
            val = "#{buf_fn.(cid)}[unsafe_offset=0]"
            if width, do: "SIMD[#{dtype}, #{width}](#{val})", else: val

          child.shape == node.shape ->
            if width do
              "#{buf_fn.(cid)}.unsafe_load[width=#{width}](#{idx_var})"
            else
              "#{buf_fn.(cid)}[unsafe_offset=#{idx_var}]"
            end

          true ->
            src_idx = emit_broadcast_index(idx_var, node.shape, child.shape, node.axes)
            "#{buf_fn.(cid)}[unsafe_offset=#{src_idx}]"
        end

      :as_type ->
        [cid] = node.args
        child = Map.fetch!(all_nodes, cid)
        val = ref_fn.(cid)

        if child.type == node.type do
          val
        else
          "(#{val}).cast[#{dtype}]()"
        end

      :negate ->
        [cid] = node.args
        "-(#{ref_fn.(cid)})"

      :abs ->
        [cid] = node.args
        "abs(#{ref_fn.(cid)})"

      :sigmoid ->
        [cid] = node.args
        one = lit(1.0, node.type, width)
        "(#{one} / (#{one} + exp(-(#{ref_fn.(cid)}))))"

      :sign ->
        [cid] = node.args
        v = ref_fn.(cid)
        zero = lit(0, node.type, width)
        "((#{v}).gt(#{zero}).cast[#{dtype}]() - (#{v}).lt(#{zero}).cast[#{dtype}]())"

      op
      when op in [
             :exp,
             :expm1,
             :log,
             :log1p,
             :sqrt,
             :rsqrt,
             :cbrt,
             :sin,
             :cos,
             :tan,
             :sinh,
             :cosh,
             :tanh,
             :erf,
             :ceil,
             :floor,
             :round
           ] ->
        [cid] = node.args
        "#{op}(#{ref_fn.(cid)})"

      :add ->
        [l, r] = node.args
        "((#{ref_fn.(l)}) + (#{ref_fn.(r)}))"

      :subtract ->
        [l, r] = node.args
        "((#{ref_fn.(l)}) - (#{ref_fn.(r)}))"

      :multiply ->
        [l, r] = node.args
        "((#{ref_fn.(l)}) * (#{ref_fn.(r)}))"

      :divide ->
        [l, r] = node.args
        "((#{ref_fn.(l)}) / (#{ref_fn.(r)}))"

      :pow ->
        [l, r] = node.args
        lv = ref_fn.(l)

        case Map.fetch!(all_nodes, r) do
          %{op: :constant, value: v} when v == 2 or v == 2.0 ->
            "((#{lv}) * (#{lv}))"

          %{op: :constant, value: v} when v == 3 or v == 3.0 ->
            "((#{lv}) * (#{lv}) * (#{lv}))"

          _ ->
            "((#{lv}) ** (#{ref_fn.(r)}))"
        end

      :max ->
        [l, r] = node.args
        "max(#{ref_fn.(l)}, #{ref_fn.(r)})"

      :min ->
        [l, r] = node.args
        "min(#{ref_fn.(l)}, #{ref_fn.(r)})"

      :remainder ->
        [l, r] = node.args
        "((#{ref_fn.(l)}) % (#{ref_fn.(r)}))"

      :quotient ->
        [l, r] = node.args
        "((#{ref_fn.(l)}) // (#{ref_fn.(r)}))"

      :equal ->
        [l, r] = node.args
        "(#{ref_fn.(l)}).eq(#{ref_fn.(r)}).cast[DType.uint8]()"

      :not_equal ->
        [l, r] = node.args
        "(#{ref_fn.(l)}).ne(#{ref_fn.(r)}).cast[DType.uint8]()"

      :greater ->
        [l, r] = node.args
        "(#{ref_fn.(l)}).gt(#{ref_fn.(r)}).cast[DType.uint8]()"

      :less ->
        [l, r] = node.args
        "(#{ref_fn.(l)}).lt(#{ref_fn.(r)}).cast[DType.uint8]()"

      :greater_equal ->
        [l, r] = node.args
        "(#{ref_fn.(l)}).ge(#{ref_fn.(r)}).cast[DType.uint8]()"

      :less_equal ->
        [l, r] = node.args
        "(#{ref_fn.(l)}).le(#{ref_fn.(r)}).cast[DType.uint8]()"

      :logical_and ->
        [l, r] = node.args
        zl = lit(0, Map.fetch!(all_nodes, l).type, width)
        zr = lit(0, Map.fetch!(all_nodes, r).type, width)
        "(((#{ref_fn.(l)}).ne(#{zl})) & ((#{ref_fn.(r)}).ne(#{zr}))).cast[DType.uint8]()"

      :logical_or ->
        [l, r] = node.args
        zl = lit(0, Map.fetch!(all_nodes, l).type, width)
        zr = lit(0, Map.fetch!(all_nodes, r).type, width)
        "(((#{ref_fn.(l)}).ne(#{zl})) | ((#{ref_fn.(r)}).ne(#{zr}))).cast[DType.uint8]()"

      :logical_xor ->
        [l, r] = node.args
        zl = lit(0, Map.fetch!(all_nodes, l).type, width)
        zr = lit(0, Map.fetch!(all_nodes, r).type, width)
        "(((#{ref_fn.(l)}).ne(#{zl})) ^ ((#{ref_fn.(r)}).ne(#{zr}))).cast[DType.uint8]()"

      :select ->
        [p, t, f] = node.args
        zp = lit(0, Map.fetch!(all_nodes, p).type, width)
        "(#{ref_fn.(p)}).ne(#{zp}).select(#{ref_fn.(t)}, #{ref_fn.(f)})"

      :clip ->
        [x, lo, hi] = node.args
        "min(max(#{ref_fn.(x)}, #{ref_fn.(lo)}), #{ref_fn.(hi)})"

      other ->
        raise ArgumentError, "unsupported fused op in Mojo codegen: #{inspect(other)} (#{scalar})"
    end
  end

  @doc """
  Generates flat source index expression for broadcasting `src_shape` into `out_shape` along `axes`.
  """
  @spec emit_broadcast_index(String.t(), tuple(), tuple(), [non_neg_integer()]) :: String.t()
  def emit_broadcast_index(idx_var, out_shape, src_shape, axes) do
    out_dims = Tuple.to_list(out_shape)
    out_strides = Types.row_major_strides(out_shape)
    src_dims = Tuple.to_list(src_shape)
    src_strides = Types.row_major_strides(src_shape)

    terms =
      axes
      |> Enum.with_index()
      |> Enum.flat_map(fn {out_ax, src_ax} ->
        src_dim = Enum.at(src_dims, src_ax)

        if SymDim.static_lte?(src_dim, 1) do
          []
        else
          coord = coord_expr(idx_var, out_ax, out_dims, out_strides)
          src_stride = Enum.at(src_strides, src_ax)

          term =
            if SymDim.static_eq?(src_stride, 1) do
              coord
            else
              "(#{coord}) * #{SymDim.to_mojo_int(src_stride)}"
            end

          [term]
        end
      end)

    case terms do
      [] -> "0"
      list -> Enum.join(list, " + ")
    end
  end

  @doc """
  Generates coordinate expression `(idx // stride[ax]) % dim[ax]` for flat index `idx_var`.
  """
  @spec coord_expr(String.t(), non_neg_integer(), [SymDim.t()], [SymDim.t()]) :: String.t()
  def coord_expr(idx_var, ax, dims, strides) do
    dim = Enum.at(dims, ax)
    stride = Enum.at(strides, ax)

    shifted =
      if SymDim.static_eq?(stride, 1) do
        idx_var
      else
        "(#{idx_var} // #{SymDim.to_mojo_int(stride)})"
      end

    if ax == 0 do
      shifted
    else
      "(#{shifted} % #{SymDim.to_mojo_int(dim)})"
    end
  end

  defp emit_sym_constant({:poly, expr}, type, width) do
    scalar = "#{Types.mojo_scalar(type)}(#{SymDim.to_mojo_int(expr)})"
    if width, do: "SIMD[#{Types.mojo_dtype(type)}, #{width}](#{scalar})", else: scalar
  end

  defp emit_sym_constant({:inv, num, den_sym}, type, width) do
    num_lit = Types.format_literal(num, type)
    den_expr = "#{Types.mojo_scalar(type)}(#{SymDim.to_mojo_int(den_sym)})"
    scalar = "(#{num_lit} / #{den_expr})"
    if width, do: "SIMD[#{Types.mojo_dtype(type)}, #{width}](#{scalar})", else: scalar
  end

  defp emit_iota(shape, nil, type, idx_var) do
    _ = shape
    "#{Types.mojo_scalar(type)}(#{idx_var})"
  end

  defp emit_iota(shape, axis, type, idx_var) do
    dims = Tuple.to_list(shape)
    strides = Types.row_major_strides(shape)
    coord = coord_expr(idx_var, axis, dims, strides)
    "#{Types.mojo_scalar(type)}(#{coord})"
  end

  defp emit_eye(shape, type, idx_var) do
    dims = Tuple.to_list(shape)
    strides = Types.row_major_strides(shape)
    rank = length(dims)
    r_coord = coord_expr(idx_var, rank - 2, dims, strides)
    c_coord = coord_expr(idx_var, rank - 1, dims, strides)
    one = Types.format_literal(1, type)
    zero = Types.format_literal(0, type)
    "(#{one} if (#{r_coord}) == (#{c_coord}) else #{zero})"
  end

  defp lit(val, type, nil), do: Types.format_literal(val, type)
  defp lit(val, type, width), do: Types.format_simd_literal(val, type, width)
end
