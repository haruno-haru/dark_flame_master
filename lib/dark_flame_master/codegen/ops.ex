defmodule DarkFlameMaster.Codegen.Ops do
  @moduledoc """
  Shared Mojo 1.2 expression and indexing emitters used by both CPU and GPU backends.
  """

  alias DarkFlameMaster.{SymDim, Types}

  @math_import_map %{
    exp: ["exp"],
    expm1: ["expm1"],
    log: ["log"],
    log1p: ["log1p"],
    sqrt: ["sqrt"],
    rsqrt: ["rsqrt"],
    cbrt: ["cbrt"],
    sin: ["sin"],
    cos: ["cos"],
    tan: ["tan"],
    asin: ["asin"],
    acos: ["acos"],
    atan: ["atan"],
    atan2: ["atan2"],
    sinh: ["sinh"],
    cosh: ["cosh"],
    tanh: ["tanh"],
    asinh: ["asinh"],
    acosh: ["acosh"],
    atanh: ["atanh"],
    sigmoid: ["exp"],
    erf: ["erf"],
    erfc: ["erfc"],
    erf_inv: ["log", "sqrt", "erf", "exp", "isnan"],
    ceil: ["ceil"],
    floor: ["floor"],
    round: ["trunc", "isnan", "isinf"],
    is_nan: ["isnan"],
    is_infinity: ["isinf"]
  }

  @bit_import_map %{
    count_leading_zeros: "count_leading_zeros",
    population_count: "pop_count"
  }

  @doc """
  Collects the sorted list of `std.math` symbols needed by all stages in a graph.
  """
  @spec required_math_imports(DarkFlameMaster.Graph.t()) :: [String.t()]
  def required_math_imports(graph) do
    all_nodes = graph.nodes

    e5m2_imports = if graph_uses_e5m2?(graph), do: ["isnan"], else: []

    (e5m2_imports ++
       Enum.flat_map(DarkFlameMaster.Graph.all_stages(graph), fn
         {:fused_elem, st} ->
           Enum.flat_map(st.nodes, &node_math_imports(&1, all_nodes))

         {:dot_fused, st} ->
           Enum.flat_map(st.epilogue.nodes, &node_math_imports(&1, all_nodes))

         {:reduce, %{op: op, type: type}} when op in [:reduce_max, :reduce_min] ->
           if Types.float_type?(type), do: ["isnan"], else: []

         {:arg_reduce, %{input_type: type}} ->
           if Types.float_type?(type), do: ["isnan"], else: []

         {:window_reduce, %{op: op, type: type}} when op in [:window_max, :window_min] ->
           if Types.float_type?(type), do: ["isnan"], else: []

         {:sort, %{input_type: type}} ->
           if Types.float_type?(type), do: ["isnan"], else: []

         {:custom_reduce, %{reducer: red}} ->
           Enum.flat_map(red.nodes, &node_math_imports(&1, red.all_nodes))

         {:custom_window_reduce, %{reducer: red}} ->
           Enum.flat_map(red.nodes, &node_math_imports(&1, red.all_nodes))

         {:softmax, _st} ->
           ["exp2"]

         {:rms_norm, _st} ->
           ["rsqrt"]

         _ ->
           []
       end))
    |> Enum.uniq()
    |> Enum.sort()
  end

  defp node_math_imports(%{op: :is_nan, args: [cid]}, all_nodes) do
    if Types.float_type?(Map.fetch!(all_nodes, cid).type), do: ["isnan"], else: []
  end

  defp node_math_imports(%{op: :is_infinity, args: [cid]}, all_nodes) do
    if Types.float_type?(Map.fetch!(all_nodes, cid).type), do: ["isinf"], else: []
  end

  defp node_math_imports(%{op: op, type: type}, _all_nodes) when op in [:max, :min, :sign] do
    if Types.float_type?(type), do: ["isnan"], else: []
  end

  defp node_math_imports(%{op: :remainder, type: type}, _all_nodes) do
    if Types.float_type?(type), do: ["trunc", "isnan", "isinf"], else: []
  end

  defp node_math_imports(%{op: :round, type: type}, _all_nodes) do
    if Types.float_type?(type), do: ["trunc", "isnan", "isinf"], else: []
  end

  defp node_math_imports(%{op: op}, _all_nodes) do
    Map.get(@math_import_map, op, [])
  end

  @doc """
  Collects the sorted list of `std.bit` symbols needed by all stages in a graph.
  """
  @spec required_bit_imports(DarkFlameMaster.Graph.t()) :: [String.t()]
  def required_bit_imports(graph) do
    DarkFlameMaster.Graph.all_stages(graph)
    |> Enum.flat_map(fn
      {:fused_elem, st} ->
        Enum.flat_map(st.nodes, fn n ->
          case Map.fetch(@bit_import_map, n.op) do
            {:ok, sym} -> [sym]
            :error -> []
          end
        end)

      {:dot_fused, st} ->
        Enum.flat_map(st.epilogue.nodes, fn n ->
          case Map.fetch(@bit_import_map, n.op) do
            {:ok, sym} -> [sym]
            :error -> []
          end
        end)

      {kind, %{reducer: red}} when kind in [:custom_reduce, :custom_window_reduce] ->
        Enum.flat_map(red.nodes, fn n ->
          case Map.fetch(@bit_import_map, n.op) do
            {:ok, sym} -> [sym]
            :error -> []
          end
        end)

      _ ->
        []
    end)
    |> Enum.uniq()
    |> Enum.sort()
  end

  @doc """
  Returns true when any stage in `graph` uses `std.memory.bitcast`.
  """
  @spec uses_bitcast?(DarkFlameMaster.Graph.t()) :: boolean()
  def uses_bitcast?(graph) do
    graph_uses_e5m2?(graph) or
      Enum.any?(DarkFlameMaster.Graph.all_stages(graph), fn
        {:fused_elem, st} ->
          Enum.any?(st.nodes, &(&1.op == :bitcast))

        {:dot_fused, st} ->
          Enum.any?(st.epilogue.nodes, &(&1.op == :bitcast))

        {kind, %{reducer: red}} when kind in [:custom_reduce, :custom_window_reduce] ->
          Enum.any?(red.nodes, &(&1.op == :bitcast))

        _ ->
          false
      end)
  end

  defp graph_uses_e5m2?(graph) do
    Enum.any?(Map.values(graph.nodes), &(&1.type == {:f, 8})) or
      Enum.any?(DarkFlameMaster.Graph.all_stages(graph), fn
        {kind, %{reducer: red}} when kind in [:custom_reduce, :custom_window_reduce] ->
          Enum.any?(Map.values(red.all_nodes), &(&1.type == {:f, 8}))

        _ ->
          false
      end)
  end

  @doc """
  Emits shared Mojo helper functions required by ops in `graph` (only emitting helpers actually
  referenced by the graph).
  """
  @spec helper_definitions(DarkFlameMaster.Graph.t()) :: String.t()
  def helper_definitions(graph) do
    needed = collect_needed_helpers(graph)

    [
      if(:f32_to_e5m2 in needed, do: f32_to_e5m2_helper_def()),
      if(:erfinv in needed, do: erfinv_helper_def()),
      if(:round in needed, do: round_helper_def()),
      if(:sdiv in needed, do: sdiv_helper_def()),
      if(:srem in needed, do: srem_helper_def()),
      if(:frem in needed, do: frem_helper_def()),
      if(:fmax in needed, do: fmax_helper_def()),
      if(:fmin in needed, do: fmin_helper_def()),
      if(:fsign in needed, do: fsign_helper_def())
    ]
    |> Enum.reject(&is_nil/1)
    |> Enum.join("\n\n")
  end

  defp collect_needed_helpers(graph) do
    e5m2_helpers = if graph_uses_e5m2?(graph), do: [:f32_to_e5m2], else: []

    (e5m2_helpers ++
       Enum.flat_map(DarkFlameMaster.Graph.all_stages(graph), fn
         {:fused_elem, st} ->
           Enum.flat_map(st.nodes, &node_helpers/1)

         {:dot_fused, st} ->
           Enum.flat_map(st.epilogue.nodes, &node_helpers/1)

         {:reduce, %{op: :reduce_max, type: type}} ->
           if Types.float_type?(type), do: [:fmax], else: []

         {:reduce, %{op: :reduce_min, type: type}} ->
           if Types.float_type?(type), do: [:fmin], else: []

         {:window_reduce, %{op: :window_max, type: type}} ->
           if Types.float_type?(type), do: [:fmax], else: []

         {:window_reduce, %{op: :window_min, type: type}} ->
           if Types.float_type?(type), do: [:fmin], else: []

         {kind, %{reducer: red}} when kind in [:custom_reduce, :custom_window_reduce] ->
           Enum.flat_map(red.nodes, &node_helpers/1)

         _ ->
           []
       end))
    |> Enum.uniq()
  end

  defp node_helpers(%{op: :erf_inv}), do: [:erfinv]
  defp node_helpers(%{op: :round, type: t}), do: if(Types.float_type?(t), do: [:round], else: [])

  defp node_helpers(%{op: :quotient, type: t}),
    do: if(Types.signed_int_type?(t), do: [:sdiv], else: [])

  defp node_helpers(%{op: :remainder, type: t}) do
    cond do
      Types.float_type?(t) -> [:frem]
      Types.signed_int_type?(t) -> [:srem]
      true -> []
    end
  end

  defp node_helpers(%{op: :max, type: t}), do: if(Types.float_type?(t), do: [:fmax], else: [])
  defp node_helpers(%{op: :min, type: t}), do: if(Types.float_type?(t), do: [:fmin], else: [])
  defp node_helpers(%{op: :sign, type: t}), do: if(Types.float_type?(t), do: [:fsign], else: [])
  defp node_helpers(_), do: []

  defp f32_to_e5m2_helper_def do
    """
    @inline(.always)
    def _dfm_f32_to_e5m2[W: SIMDLength](x: SIMD[DType.float32, W]) -> SIMD[DType.float8_e5m2, W]:
        var base = bitcast[DType.uint8, W](x.cast[DType.float8_e5m2]())
        var pinf = x.ge(Scalar[DType.float32](61440.0)).select(SIMD[DType.uint8, W](0x7C), base)
        var ninf = x.le(Scalar[DType.float32](-61440.0)).select(SIMD[DType.uint8, W](0xFC), pinf)
        var res = isnan(x).select(SIMD[DType.uint8, W](0x7E), ninf)
        return bitcast[DType.float8_e5m2, W](res)
    """
    |> String.trim_trailing()
  end

  defp erfinv_helper_def do
    """
    @inline(.always)
    def _dfm_erfinv_core[work_dt: DType, W: SIMDLength](xf: SIMD[work_dt, W]) -> SIMD[work_dt, W] where work_dt.is_floating_point():
        var ax = abs(xf)
        var safe_one_minus = max((Scalar[work_dt](1.0) - xf) * (Scalar[work_dt](1.0) + xf), Scalar[work_dt](1.0e-37))
        var w = -log(safe_one_minus)
        var small = w.lt(Scalar[work_dt](5.0))
        var ws = w - Scalar[work_dt](2.5)
        var p_small = SIMD[work_dt, W](2.81022636e-08)
        p_small = p_small * ws + Scalar[work_dt](3.43273939e-07)
        p_small = p_small * ws - Scalar[work_dt](3.5233877e-06)
        p_small = p_small * ws - Scalar[work_dt](4.39150654e-06)
        p_small = p_small * ws + Scalar[work_dt](0.00021858087)
        p_small = p_small * ws - Scalar[work_dt](0.00125372503)
        p_small = p_small * ws - Scalar[work_dt](0.00417768164)
        p_small = p_small * ws + Scalar[work_dt](0.246640727)
        p_small = p_small * ws + Scalar[work_dt](1.50140941)
        var wl = sqrt(max(w, Scalar[work_dt](1.0))) - Scalar[work_dt](3.0)
        var p_large = SIMD[work_dt, W](-0.000200214257)
        p_large = p_large * wl + Scalar[work_dt](0.000100950558)
        p_large = p_large * wl + Scalar[work_dt](0.00134934322)
        p_large = p_large * wl - Scalar[work_dt](0.00367342844)
        p_large = p_large * wl + Scalar[work_dt](0.00573950773)
        p_large = p_large * wl - Scalar[work_dt](0.0076224613)
        p_large = p_large * wl + Scalar[work_dt](0.00943887047)
        p_large = p_large * wl + Scalar[work_dt](1.00167406)
        p_large = p_large * wl + Scalar[work_dt](2.83297682)
        var y = xf * small.select(p_small, p_large)
        comptime inv_sqrt_pi = Scalar[work_dt](0.886226925452758013649)
        comptime if work_dt == DType.float64:
            for _ in range(2):
                var err = erf(y) - xf
                y = y - err * inv_sqrt_pi * exp(y * y)
        else:
            var err = erf(y) - xf
            y = y - err * inv_sqrt_pi * exp(y * y)
        var inf = SIMD[work_dt, W](1.0) / SIMD[work_dt, W](0.0)
        var nan = SIMD[work_dt, W](0.0) / SIMD[work_dt, W](0.0)
        var res = ax.gt(Scalar[work_dt](1.0)).select(nan, ax.eq(Scalar[work_dt](1.0)).select(xf * inf, y))
        return isnan(xf).select(nan, res)

    @inline(.always)
    def _dfm_erfinv[dt: DType, W: SIMDLength](x: SIMD[dt, W]) -> SIMD[dt, W] where dt.is_floating_point():
        comptime if dt == DType.float64:
            return _dfm_erfinv_core(x.cast[DType.float64]()).cast[dt]()
        else:
            return _dfm_erfinv_core(x.cast[DType.float32]()).cast[dt]()
    """
    |> String.trim_trailing()
  end

  defp round_helper_def do
    """
    @inline(.always)
    def _dfm_round[dt: DType, W: SIMDLength](x: SIMD[dt, W]) -> SIMD[dt, W] where dt.is_floating_point():
        var t = trunc(x)
        var frac = abs(x - t)
        var inc = frac.ge(Scalar[dt](0.5)).select(
            x.lt(Scalar[dt](0.0)).select(SIMD[dt, W](-1.0), SIMD[dt, W](1.0)),
            SIMD[dt, W](0.0),
        )
        return isnan(x).select(x, isinf(x).select(x, t + inc))
    """
    |> String.trim_trailing()
  end

  defp sdiv_helper_def do
    """
    @inline(.always)
    def _dfm_sdiv[dt: DType, W: SIMDLength](a: SIMD[dt, W], b: SIMD[dt, W]) -> SIMD[dt, W] where dt.is_signed():
        var q = a // b
        var r = a % b
        var adj = (r.ne(SIMD[dt, W](0)) & ((a ^ b).lt(SIMD[dt, W](0)))).cast[dt]()
        return q + adj
    """
    |> String.trim_trailing()
  end

  defp srem_helper_def do
    """
    @inline(.always)
    def _dfm_srem[dt: DType, W: SIMDLength](a: SIMD[dt, W], b: SIMD[dt, W]) -> SIMD[dt, W] where dt.is_signed():
        var r = a % b
        var fix = r.ne(SIMD[dt, W](0)) & ((a ^ b).lt(SIMD[dt, W](0)))
        return r - fix.select(b, SIMD[dt, W](0))
    """
    |> String.trim_trailing()
  end

  defp frem_helper_def do
    """
    @inline(.always)
    def _dfm_frem[dt: DType, W: SIMDLength](a: SIMD[dt, W], b: SIMD[dt, W]) -> SIMD[dt, W] where dt.is_floating_point():
        var inf_res = isnan(a).select(a, isinf(a).select(a - a, a))
        return isinf(b).select(inf_res, a - trunc(a / b) * b)
    """
    |> String.trim_trailing()
  end

  defp fmax_helper_def do
    """
    @inline(.always)
    def _dfm_fmax[dt: DType, W: SIMDLength](a: SIMD[dt, W], b: SIMD[dt, W]) -> SIMD[dt, W] where dt.is_floating_point():
        return (isnan(a) | isnan(b)).select(a + b, max(a, b))
    """
    |> String.trim_trailing()
  end

  defp fmin_helper_def do
    """
    @inline(.always)
    def _dfm_fmin[dt: DType, W: SIMDLength](a: SIMD[dt, W], b: SIMD[dt, W]) -> SIMD[dt, W] where dt.is_floating_point():
        return (isnan(a) | isnan(b)).select(a + b, min(a, b))
    """
    |> String.trim_trailing()
  end

  defp fsign_helper_def do
    """
    @inline(.always)
    def _dfm_fsign[dt: DType, W: SIMDLength](x: SIMD[dt, W]) -> SIMD[dt, W] where dt.is_floating_point():
        var z = SIMD[dt, W](0.0)
        var s = x.gt(z).cast[dt]() - x.lt(z).cast[dt]()
        return isnan(x).select(x, x.eq(z).select(x, s))
    """
    |> String.trim_trailing()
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
  def emit_matmul_epilogue_fn(st, all_nodes, ptr_fn, indent, v14? \\ nil) do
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

    v14? = if is_boolean(v14?), do: v14?, else: DarkFlameMaster.Toolchain.mojo_v14?()

    fn_lines =
      if v14? do
        [
          "#{indent}@__allow_legacy_any_origin_fields",
          "#{indent}@inline(.always)",
          "#{indent}def _ep_#{st.id}[_dtype: DType, width: SIMDLength, *, alignment: Int = 1](",
          "#{body_indent}idx: Coord, val: SIMD[_dtype, width]",
          "#{indent}) {imm} -> SIMD[_dtype, width]:"
        ]
      else
        [
          "#{indent}@__parameter",
          "#{indent}@inline(.always)",
          capture_decorator,
          "#{indent}def _ep_#{st.id}[_dtype: DType, width: SIMDLength, *, alignment: Int = 1](",
          "#{body_indent}idx: Coord, val: SIMD[_dtype, width]",
          "#{indent}) capturing -> SIMD[_dtype, width]:"
        ]
      end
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
    ct = Types.compute_type(node.type)
    c_ref = fn id -> Types.to_compute(ref_fn.(id), Map.fetch!(all_nodes, id).type) end
    wrap_out = fn expr -> Types.from_compute(expr, node.type) end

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
        Types.cast_expr(ref_fn.(cid), child.type, node.type)

      :bitcast ->
        [cid] = node.args
        child = Map.fetch!(all_nodes, cid)
        val = ref_fn.(cid)

        if child.type == node.type do
          val
        else
          w = width || "1"
          "bitcast[#{dtype}, #{w}](#{val})"
        end

      :negate ->
        [cid] = node.args
        wrap_out.("-(#{c_ref.(cid)})")

      :abs ->
        [cid] = node.args
        wrap_out.("abs(#{c_ref.(cid)})")

      :bitwise_not ->
        [cid] = node.args
        "~(#{ref_fn.(cid)})"

      :count_leading_zeros ->
        [cid] = node.args
        "count_leading_zeros(#{ref_fn.(cid)})"

      :population_count ->
        [cid] = node.args
        "pop_count(#{ref_fn.(cid)})"

      :is_nan ->
        [cid] = node.args
        child = Map.fetch!(all_nodes, cid)

        if Types.float_type?(child.type) do
          "isnan(#{c_ref.(cid)}).cast[DType.uint8]()"
        else
          lit(0, {:u, 8}, width)
        end

      :is_infinity ->
        [cid] = node.args
        child = Map.fetch!(all_nodes, cid)

        if Types.float_type?(child.type) do
          "isinf(#{c_ref.(cid)}).cast[DType.uint8]()"
        else
          lit(0, {:u, 8}, width)
        end

      :sigmoid ->
        [cid] = node.args
        one = lit(1.0, ct, width)
        wrap_out.("(#{one} / (#{one} + exp(-(#{c_ref.(cid)}))))")

      :erf_inv ->
        [cid] = node.args
        wrap_out.("_dfm_erfinv(#{c_ref.(cid)})")

      :round ->
        [cid] = node.args

        if Types.float_type?(node.type) do
          wrap_out.("_dfm_round(#{c_ref.(cid)})")
        else
          ref_fn.(cid)
        end

      :sign ->
        [cid] = node.args
        v = c_ref.(cid)

        cond do
          Types.float_type?(node.type) ->
            wrap_out.("_dfm_fsign(#{v})")

          Types.signed_int_type?(node.type) ->
            zero = lit(0, node.type, width)
            "((#{v}).gt(#{zero}).cast[#{dtype}]() - (#{v}).lt(#{zero}).cast[#{dtype}]())"

          true ->
            zero = lit(0, node.type, width)
            "(#{v}).gt(#{zero}).cast[#{dtype}]()"
        end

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
             :asin,
             :acos,
             :atan,
             :sinh,
             :cosh,
             :tanh,
             :asinh,
             :acosh,
             :atanh,
             :erf,
             :erfc,
             :ceil,
             :floor
           ] ->
        [cid] = node.args
        wrap_out.("#{op}(#{c_ref.(cid)})")

      :add ->
        [l, r] = node.args
        wrap_out.("((#{c_ref.(l)}) + (#{c_ref.(r)}))")

      :subtract ->
        [l, r] = node.args
        wrap_out.("((#{c_ref.(l)}) - (#{c_ref.(r)}))")

      :multiply ->
        [l, r] = node.args
        wrap_out.("((#{c_ref.(l)}) * (#{c_ref.(r)}))")

      :divide ->
        [l, r] = node.args
        wrap_out.("((#{c_ref.(l)}) / (#{c_ref.(r)}))")

      :pow ->
        [l, r] = node.args
        lv = c_ref.(l)

        expr =
          case Map.fetch!(all_nodes, r) do
            %{op: :constant, value: v} when v == 2 or v == 2.0 ->
              "((#{lv}) * (#{lv}))"

            %{op: :constant, value: v} when v == 3 or v == 3.0 ->
              "((#{lv}) * (#{lv}) * (#{lv}))"

            _ ->
              "((#{lv}) ** (#{c_ref.(r)}))"
          end

        wrap_out.(expr)

      :atan2 ->
        [l, r] = node.args
        wrap_out.("atan2(#{c_ref.(l)}, #{c_ref.(r)})")

      :max ->
        [l, r] = node.args

        if Types.float_type?(node.type) do
          wrap_out.("_dfm_fmax(#{c_ref.(l)}, #{c_ref.(r)})")
        else
          "max(#{ref_fn.(l)}, #{ref_fn.(r)})"
        end

      :min ->
        [l, r] = node.args

        if Types.float_type?(node.type) do
          wrap_out.("_dfm_fmin(#{c_ref.(l)}, #{c_ref.(r)})")
        else
          "min(#{ref_fn.(l)}, #{ref_fn.(r)})"
        end

      :remainder ->
        [l, r] = node.args

        cond do
          Types.float_type?(node.type) ->
            wrap_out.("_dfm_frem(#{c_ref.(l)}, #{c_ref.(r)})")

          Types.signed_int_type?(node.type) ->
            "_dfm_srem(#{ref_fn.(l)}, #{ref_fn.(r)})"

          true ->
            "((#{ref_fn.(l)}) % (#{ref_fn.(r)}))"
        end

      :quotient ->
        [l, r] = node.args

        if Types.signed_int_type?(node.type) do
          "_dfm_sdiv(#{ref_fn.(l)}, #{ref_fn.(r)})"
        else
          "((#{ref_fn.(l)}) // (#{ref_fn.(r)}))"
        end

      :bitwise_and ->
        [l, r] = node.args
        "((#{ref_fn.(l)}) & (#{ref_fn.(r)}))"

      :bitwise_or ->
        [l, r] = node.args
        "((#{ref_fn.(l)}) | (#{ref_fn.(r)}))"

      :bitwise_xor ->
        [l, r] = node.args
        "((#{ref_fn.(l)}) ^ (#{ref_fn.(r)}))"

      :left_shift ->
        [l, r] = node.args
        "((#{ref_fn.(l)}) << (#{ref_fn.(r)}))"

      :right_shift ->
        [l, r] = node.args
        "((#{ref_fn.(l)}) >> (#{ref_fn.(r)}))"

      :equal ->
        [l, r] = node.args
        "(#{c_ref.(l)}).eq(#{c_ref.(r)}).cast[DType.uint8]()"

      :not_equal ->
        [l, r] = node.args
        "(~((#{c_ref.(l)}).eq(#{c_ref.(r)}))).cast[DType.uint8]()"

      :greater ->
        [l, r] = node.args
        "(#{c_ref.(l)}).gt(#{c_ref.(r)}).cast[DType.uint8]()"

      :less ->
        [l, r] = node.args
        "(#{c_ref.(l)}).lt(#{c_ref.(r)}).cast[DType.uint8]()"

      :greater_equal ->
        [l, r] = node.args
        "(#{c_ref.(l)}).ge(#{c_ref.(r)}).cast[DType.uint8]()"

      :less_equal ->
        [l, r] = node.args
        "(#{c_ref.(l)}).le(#{c_ref.(r)}).cast[DType.uint8]()"

      :logical_and ->
        [l, r] = node.args
        zl = lit(0, Types.compute_type(Map.fetch!(all_nodes, l).type), width)
        zr = lit(0, Types.compute_type(Map.fetch!(all_nodes, r).type), width)
        "(((#{c_ref.(l)}).ne(#{zl})) & ((#{c_ref.(r)}).ne(#{zr}))).cast[DType.uint8]()"

      :logical_or ->
        [l, r] = node.args
        zl = lit(0, Types.compute_type(Map.fetch!(all_nodes, l).type), width)
        zr = lit(0, Types.compute_type(Map.fetch!(all_nodes, r).type), width)
        "(((#{c_ref.(l)}).ne(#{zl})) | ((#{c_ref.(r)}).ne(#{zr}))).cast[DType.uint8]()"

      :logical_xor ->
        [l, r] = node.args
        zl = lit(0, Types.compute_type(Map.fetch!(all_nodes, l).type), width)
        zr = lit(0, Types.compute_type(Map.fetch!(all_nodes, r).type), width)
        "(((#{c_ref.(l)}).ne(#{zl})) ^ ((#{c_ref.(r)}).ne(#{zr}))).cast[DType.uint8]()"

      :select ->
        [p, t, f] = node.args
        zp = lit(0, Types.compute_type(Map.fetch!(all_nodes, p).type), width)
        wrap_out.("(#{c_ref.(p)}).ne(#{zp}).select(#{c_ref.(t)}, #{c_ref.(f)})")

      :clip ->
        [x, lo, hi] = node.args
        wrap_out.("min(max(#{c_ref.(x)}, #{c_ref.(lo)}), #{c_ref.(hi)})")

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
    ct = Types.compute_type(type)
    scalar = Types.from_compute("#{Types.mojo_scalar(ct)}(#{SymDim.to_mojo_int(expr)})", type)
    if width, do: "SIMD[#{Types.mojo_dtype(type)}, #{width}](#{scalar})", else: scalar
  end

  defp emit_sym_constant({:inv, num, den_sym}, type, width) do
    ct = Types.compute_type(type)
    num_lit = Types.format_literal(num, ct)
    den_expr = "#{Types.mojo_scalar(ct)}(#{SymDim.to_mojo_int(den_sym)})"
    scalar = Types.from_compute("(#{num_lit} / #{den_expr})", type)
    if width, do: "SIMD[#{Types.mojo_dtype(type)}, #{width}](#{scalar})", else: scalar
  end

  defp emit_iota(shape, nil, type, idx_var) do
    _ = shape
    ct = Types.compute_type(type)
    Types.from_compute("#{Types.mojo_scalar(ct)}(#{idx_var})", type)
  end

  defp emit_iota(shape, axis, type, idx_var) do
    dims = Tuple.to_list(shape)
    strides = Types.row_major_strides(shape)
    coord = coord_expr(idx_var, axis, dims, strides)
    ct = Types.compute_type(type)
    Types.from_compute("#{Types.mojo_scalar(ct)}(#{coord})", type)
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

  @doc """
  Emits inline scalar Mojo statements evaluating a lowered `:fun` reducer body with arguments
  `elem_var` (parameter 0) and `acc_var` (parameter 1), returning `{stmts_str, out_var}`.
  """
  @spec emit_reducer_stmts(map(), String.t(), String.t(), String.t()) :: {String.t(), String.t()}
  def emit_reducer_stmts(reducer, elem_var, acc_var, indent) do
    ref_fn = fn
      0 -> elem_var
      1 -> acc_var
      id -> "_rf_#{id}"
    end

    buf_fn = fn id -> "_rf_#{id}" end

    stmts =
      Enum.map(reducer.nodes, fn node ->
        expr = emit_node_expr(node, reducer.all_nodes, nil, "0", ref_fn, buf_fn)
        "#{indent}var _rf_#{node.id} = #{expr}"
      end)

    out_var =
      case reducer.out_node do
        0 -> elem_var
        1 -> acc_var
        id -> "_rf_#{id}"
      end

    {Enum.join(stmts, "\n"), out_var}
  end

  @doc """
  Emits an O(L log L), O(1)-memory in-place heapsort along a 1D slice starting at `base_expr`
  with element stride `axis_stride` and length `axis_len`.

  For `:argsort`, tie-breaking on the original index guarantees 100% stable sorting (including
  across multiple NaNs) with zero auxiliary memory allocation on both CPU and GPU.
  """
  def emit_heapsort_body(st, in_buf, out_buf, base_expr, axis_stride, axis_len, indent) do
    stride_s = "(#{SymDim.to_mojo_int(axis_stride)})"
    len_s = SymDim.to_mojo_int(axis_len)
    out_sc = Types.mojo_scalar(st.type)
    is_float? = Types.float_type?(st.input_type)

    val_lt = fn a, b ->
      case {is_float?, st.direction} do
        {true, :asc} ->
          "((not isnan(#{a})) and (isnan(#{b}) or (#{a} < #{b})))"

        {true, :desc} ->
          "((isnan(#{a}) and (not isnan(#{b}))) or ((not isnan(#{a})) and (not isnan(#{b})) and (#{a} > #{b})))"

        {false, :asc} ->
          "(#{a} < #{b})"

        {false, :desc} ->
          "(#{a} > #{b})"
      end
    end

    val_eq = fn a, b ->
      if is_float?,
        do: "((isnan(#{a}) and isnan(#{b})) or (#{a} == #{b}))",
        else: "(#{a} == #{b})"
    end

    init_stmt =
      case st.op do
        :sort ->
          """
          #{indent}for _k in range(#{len_s}):
          #{indent}    #{out_buf}[unsafe_offset=_base + _k * #{stride_s}] = #{in_buf}[unsafe_offset=_base + _k * #{stride_s}]
          """
          |> String.trim_trailing()

        :argsort ->
          """
          #{indent}for _k in range(#{len_s}):
          #{indent}    #{out_buf}[unsafe_offset=_base + _k * #{stride_s}] = #{out_sc}(_k)
          """
          |> String.trim_trailing()
      end

    cmp_block = fn idx_a, idx_b, res_var, ind ->
      case st.op do
        :sort ->
          va_expr =
            Types.to_compute(
              "#{out_buf}[unsafe_offset=_base + (#{idx_a}) * #{stride_s}]",
              st.input_type
            )

          vb_expr =
            Types.to_compute(
              "#{out_buf}[unsafe_offset=_base + (#{idx_b}) * #{stride_s}]",
              st.input_type
            )

          """
          #{ind}var _va_#{res_var} = #{va_expr}
          #{ind}var _vb_#{res_var} = #{vb_expr}
          #{ind}var #{res_var} = #{val_lt.("_va_#{res_var}", "_vb_#{res_var}")}
          """
          |> String.trim_trailing()

        :argsort ->
          va_expr =
            Types.to_compute(
              "#{in_buf}[unsafe_offset=_base + _ia_#{res_var} * #{stride_s}]",
              st.input_type
            )

          vb_expr =
            Types.to_compute(
              "#{in_buf}[unsafe_offset=_base + _ib_#{res_var} * #{stride_s}]",
              st.input_type
            )

          """
          #{ind}var _ia_#{res_var} = Int(#{out_buf}[unsafe_offset=_base + (#{idx_a}) * #{stride_s}])
          #{ind}var _ib_#{res_var} = Int(#{out_buf}[unsafe_offset=_base + (#{idx_b}) * #{stride_s}])
          #{ind}var _va_#{res_var} = #{va_expr}
          #{ind}var _vb_#{res_var} = #{vb_expr}
          #{ind}var #{res_var} = #{val_lt.("_va_#{res_var}", "_vb_#{res_var}")} or (#{val_eq.("_va_#{res_var}", "_vb_#{res_var}")} and (_ia_#{res_var} < _ib_#{res_var}))
          """
          |> String.trim_trailing()
      end
    end

    sift_lines = fn root_init, bound_expr, ind ->
      ind2 = ind <> "    "
      ind3 = ind2 <> "    "

      """
      #{ind}var _root = #{root_init}
      #{ind}while True:
      #{ind2}var _child = 2 * _root + 1
      #{ind2}if _child >= #{bound_expr}:
      #{ind3}break
      #{ind2}var _swap = _root
      #{cmp_block.("_swap", "_child", "_c1", ind2)}
      #{ind2}if _c1:
      #{ind3}_swap = _child
      #{ind2}if _child + 1 < #{bound_expr}:
      #{cmp_block.("_swap", "_child + 1", "_c2", ind3)}
      #{ind3}if _c2:
      #{ind3}    _swap = _child + 1
      #{ind2}if _swap == _root:
      #{ind3}break
      #{ind2}var _tmp = #{out_buf}[unsafe_offset=_base + _root * #{stride_s}]
      #{ind2}#{out_buf}[unsafe_offset=_base + _root * #{stride_s}] = #{out_buf}[unsafe_offset=_base + _swap * #{stride_s}]
      #{ind2}#{out_buf}[unsafe_offset=_base + _swap * #{stride_s}] = _tmp
      #{ind2}_root = _swap
      """
      |> String.trim_trailing()
    end

    """
    #{indent}var _base = #{base_expr}
    #{indent}var _len = #{len_s}
    #{init_stmt}
    #{indent}if _len > 1:
    #{indent}    var _start = (_len // 2) - 1
    #{indent}    while _start >= 0:
    #{sift_lines.("_start", "_len", indent <> "        ")}
    #{indent}        _start -= 1
    #{indent}    var _end = _len - 1
    #{indent}    while _end > 0:
    #{indent}        var _swp = #{out_buf}[unsafe_offset=_base]
    #{indent}        #{out_buf}[unsafe_offset=_base] = #{out_buf}[unsafe_offset=_base + _end * #{stride_s}]
    #{indent}        #{out_buf}[unsafe_offset=_base + _end * #{stride_s}] = _swp
    #{sift_lines.("0", "_end", indent <> "        ")}
    #{indent}        _end -= 1
    """
    |> String.trim_trailing()
  end
end
