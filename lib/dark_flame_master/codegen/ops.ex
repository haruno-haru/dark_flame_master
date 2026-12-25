defmodule DarkFlameMaster.Codegen.Ops do
  @moduledoc false

  alias DarkFlameMaster.{BufferPlan, SymDim, Types}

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

  @helper_deps %{
    cnorm: [],
    cdiv: [],
    cexp: [:exp],
    clog: [:cnorm],
    csqrt: [:cnorm],
    ccbrt: [:cnorm],
    cpow: [:cexp, :clog],
    csin: [:cosh],
    ccos: [:cosh],
    ctan: [:cdiv, :tanh],
    csinh: [:cosh],
    ccosh: [:cosh],
    ctanh: [:cdiv, :tanh],
    casin: [:clog, :csqrt],
    cacos: [:clog, :csqrt],
    catan: [:clog],
    casinh: [:clog, :csqrt],
    cacosh: [:clog, :csqrt],
    catanh: [:clog, :cdiv],
    csigmoid: [:cexp, :cdiv],
    cexpm1: [:cexp],
    clog1p: [:clog],
    crsqrt: [:csqrt, :cdiv],
    csign: [:cnorm],
    sigmoid: [:exp]
  }

  @complex_helper_math %{
    cnorm: ["sqrt", "isinf", "isnan"],
    cdiv: ["isinf"],
    cexp: ["exp", "cos", "sin"],
    clog: ["log", "atan2"],
    csqrt: ["sqrt", "isinf", "copysign"],
    ccbrt: ["cbrt", "atan2", "cos", "sin"],
    cpow: [],
    csin: ["sin", "cos", "sinh", "cosh"],
    ccos: ["sin", "cos", "sinh", "cosh"],
    ctan: ["sin", "cos", "tanh"],
    csinh: ["sinh", "cosh", "sin", "cos"],
    ccosh: ["sinh", "cosh", "sin", "cos"],
    ctanh: ["tanh", "sin", "cos"],
    casin: [],
    cacos: [],
    catan: [],
    casinh: [],
    cacosh: [],
    catanh: [],
    csigmoid: [],
    cexpm1: [],
    clog1p: [],
    crsqrt: [],
    csign: []
  }

  @complex_helper_order [
    :cnorm,
    :cdiv,
    :cexp,
    :clog,
    :csqrt,
    :ccbrt,
    :cpow,
    :csin,
    :ccos,
    :ctan,
    :csinh,
    :ccosh,
    :ctanh,
    :casin,
    :cacos,
    :catan,
    :casinh,
    :cacosh,
    :catanh,
    :csigmoid,
    :cexpm1,
    :clog1p,
    :crsqrt,
    :csign
  ]

  @doc """
  Collects the sorted list of `std.complex` symbols required by all stages in `graph`.
  """
  @spec required_complex_imports(DarkFlameMaster.Graph.t()) :: [String.t()]
  def required_complex_imports(graph) do
    types =
      (Map.values(graph.nodes) ++
         Enum.flat_map(DarkFlameMaster.Graph.all_stages(graph), fn
           {kind, %{reducer: red}} when kind in [:custom_reduce, :custom_window_reduce] ->
             Map.values(red.all_nodes)

           _ ->
             []
         end))
      |> Enum.map(& &1.type)

    needed = collect_needed_helpers(graph)
    uses_simd? = Enum.any?(needed, &(&1 in @complex_helper_order))

    cpu_fft_uses_c128? =
      graph.target == :cpu and
        Enum.any?(DarkFlameMaster.Graph.all_stages(graph), fn
          {:fft, _} -> true
          {:eigh, st} -> Types.complex_type?(st.evecs_type)
          _ -> false
        end)

    [
      if({:c, 64} in types, do: "ComplexFloat32"),
      if({:c, 128} in types or cpu_fft_uses_c128?, do: "ComplexFloat64"),
      if(uses_simd?, do: "ComplexSIMD")
    ]
    |> Enum.reject(&is_nil/1)
  end

  @doc """
  Collects the sorted list of `std.math` symbols needed by all stages in a graph.
  """
  @spec required_math_imports(DarkFlameMaster.Graph.t()) :: [String.t()]
  def required_math_imports(graph) do
    all_nodes = graph.nodes

    fp8_imports = if graph_uses_fp8?(graph), do: ["isnan"], else: []
    ftoi_imports = if graph_uses_ftoi?(graph), do: ["isnan"], else: []

    complex_helper_math_imports =
      graph
      |> collect_needed_helpers()
      |> Enum.flat_map(&Map.get(@complex_helper_math, &1, []))

    target = graph.target

    (fp8_imports ++
       ftoi_imports ++
       complex_helper_math_imports ++
       Enum.flat_map(DarkFlameMaster.Graph.all_stages(graph), fn
         {:fused_elem, st} ->
           Enum.flat_map(st.nodes, &node_math_imports(&1, all_nodes, target))

         {:dot_fused, st} ->
           Enum.flat_map(st.epilogue.nodes, &node_math_imports(&1, all_nodes, target))

         {:reduce, st} ->
           red_type = Map.get(st, :reduce_type, st.type)

           base =
             if st.op in [:reduce_max, :reduce_min] and Types.float_type?(red_type),
               do: ["isnan"],
               else: []

           extra_nodes =
             case Map.get(st, :prologue) do
               %{nodes: pnodes} -> pnodes
               _ -> []
             end ++
               case Map.get(st, :epilogue) do
                 %{nodes: enodes} -> enodes
                 _ -> []
               end

           base ++ Enum.flat_map(extra_nodes, &node_math_imports(&1, all_nodes, target))

         {:arg_reduce, %{input_type: type}} ->
           if Types.float_type?(type), do: ["isnan"], else: []

         {:window_reduce, %{op: op, type: type}} when op in [:window_max, :window_min] ->
           if Types.float_type?(type), do: ["isnan"], else: []

         {:sort, %{input_type: type}} ->
           if Types.float_type?(type), do: ["isnan"], else: []

         {:cumulative_scan, _st} ->
           ["isnan"]

         {:custom_reduce, %{reducer: red}} ->
           Enum.flat_map(red.nodes, &node_math_imports(&1, red.all_nodes, target))

         {:custom_window_reduce, %{reducer: red}} ->
           Enum.flat_map(red.nodes, &node_math_imports(&1, red.all_nodes, target))

         {:softmax, _st} ->
           ["exp2"]

         {:rms_norm, _st} ->
           ["rsqrt"]

         {:layer_norm, _st} ->
           ["rsqrt"]

         {:cross_entropy_soft, _st} ->
           ["exp", "log"]

         {:cross_entropy_idx, _st} ->
           ["exp", "log"]

         {:rope, _st} ->
           []

         {:split_elem, st} ->
           Enum.flat_map(st.nodes, &node_math_imports(&1, all_nodes, target))

         {:fft, _st} ->
           ["sin", "cos"]

         {:eigh, _st} ->
           ["sqrt"]

         {:svd, _st} ->
           ["sqrt"]

         {:cholesky, _st} ->
           ["sqrt"]

         {:qr, _st} ->
           ["sqrt"]

         {:determinant, _st} ->
           ["isnan"]

         _ ->
           []
       end))
    |> Enum.uniq()
    |> Enum.sort()
  end

  defp node_math_imports(%{op: :is_nan, args: [cid]}, all_nodes, _target) do
    t = Map.fetch!(all_nodes, cid).type
    if Types.float_type?(t) or Types.complex_type?(t), do: ["isnan"], else: []
  end

  defp node_math_imports(%{op: :is_infinity, args: [cid]}, all_nodes, _target) do
    t = Map.fetch!(all_nodes, cid).type
    if Types.float_type?(t) or Types.complex_type?(t), do: ["isinf"], else: []
  end

  defp node_math_imports(%{op: op, type: type}, _all_nodes, _target)
       when op in [:max, :min, :clip, :sign] do
    if Types.float_type?(type), do: ["isnan"], else: []
  end

  defp node_math_imports(%{op: :remainder, type: type}, _all_nodes, _target) do
    if Types.float_type?(type), do: ["isnan", "isinf"], else: []
  end

  defp node_math_imports(%{op: :round, type: type}, _all_nodes, _target) do
    if Types.float_type?(type), do: ["trunc", "isnan", "isinf"], else: []
  end

  defp node_math_imports(%{op: _op, type: {:c, _}}, _all_nodes, _target), do: []

  defp node_math_imports(%{op: :acos}, _all_nodes, :gpu), do: ["acos", "atan2", "sqrt"]
  defp node_math_imports(%{op: :asin, type: {:f, 64}}, _all_nodes, :gpu), do: ["atan2", "sqrt"]

  defp node_math_imports(%{op: op}, _all_nodes, _target) do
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

      {:split_elem, st} ->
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

      {:reduce, st} ->
        reduce_chain_nodes(st)
        |> Enum.flat_map(fn n ->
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
    graph_uses_fp8?(graph) or
      Enum.any?(DarkFlameMaster.Graph.all_stages(graph), fn
        {:fused_elem, st} ->
          Enum.any?(st.nodes, fn n ->
            n.op == :bitcast or (n.op == :remainder and Types.float_type?(n.type))
          end)

        {:split_elem, st} ->
          Enum.any?(st.nodes, fn n ->
            n.op == :bitcast or (n.op == :remainder and Types.float_type?(n.type))
          end)

        {:dot_fused, st} ->
          Enum.any?(st.epilogue.nodes, fn n ->
            n.op == :bitcast or (n.op == :remainder and Types.float_type?(n.type))
          end)

        {:reduce, st} ->
          Enum.any?(reduce_chain_nodes(st), fn n ->
            n.op == :bitcast or (n.op == :remainder and Types.float_type?(n.type))
          end)

        {kind, %{reducer: red}} when kind in [:custom_reduce, :custom_window_reduce] ->
          Enum.any?(red.nodes, fn n ->
            n.op == :bitcast or (n.op == :remainder and Types.float_type?(n.type))
          end)

        _ ->
          false
      end)
  end

  defp graph_uses_ftoi?(graph) do
    Enum.any?(DarkFlameMaster.Graph.all_stages(graph), fn
      {:fused_elem, st} ->
        Enum.any?(st.nodes, &ftoi_node?(&1, graph.nodes))

      {:split_elem, st} ->
        Enum.any?(st.nodes, &ftoi_node?(&1, graph.nodes))

      {:dot_fused, st} ->
        Enum.any?(st.epilogue.nodes, &ftoi_node?(&1, graph.nodes))

      {:reduce, st} ->
        Enum.any?(reduce_chain_nodes(st), &ftoi_node?(&1, graph.nodes))

      {kind, %{reducer: red}} when kind in [:custom_reduce, :custom_window_reduce] ->
        Enum.any?(red.nodes, &ftoi_node?(&1, red.all_nodes))

      {:concatenate, st} ->
        Types.int_type?(st.type) and
          Enum.any?(st.inputs, fn inp ->
            Types.float_type?(inp.type) or Types.complex_type?(inp.type)
          end)

      _ ->
        false
    end)
  end

  defp ftoi_node?(%{op: :as_type, args: [cid], type: dst_t}, all_nodes) do
    if Types.int_type?(dst_t) do
      src_t = Map.fetch!(all_nodes, cid).type
      Types.float_type?(src_t) or Types.complex_type?(src_t)
    else
      false
    end
  end

  defp ftoi_node?(_, _all_nodes), do: false

  defp graph_uses_fp8?(graph) do
    Enum.any?(Map.values(graph.nodes), &Types.fp8_type?(&1.type)) or
      Enum.any?(DarkFlameMaster.Graph.all_stages(graph), fn
        {kind, %{reducer: red}} when kind in [:custom_reduce, :custom_window_reduce] ->
          Enum.any?(Map.values(red.all_nodes), &Types.fp8_type?(&1.type))

        _ ->
          false
      end)
  end

  @doc """
  Emits shared Mojo helper functions required by ops in `graph` (only emitting helpers actually
  referenced by the graph).
  """
  @spec helper_definitions(DarkFlameMaster.Graph.t(), keyword()) :: String.t()
  def helper_definitions(graph, opts \\ []) do
    gpu? = Keyword.get(opts, :device, :cpu) == :gpu
    needed = collect_needed_helpers(graph)
    needed_set = MapSet.new(needed)

    base_defs = [
      if(MapSet.member?(needed_set, :fp8_to_f32), do: fp8_to_f32_helper_def(gpu?)),
      if(MapSet.member?(needed_set, :f32_to_e4m3), do: f32_to_e4m3_helper_def(gpu?)),
      if(MapSet.member?(needed_set, :f32_to_e5m2), do: f32_to_e5m2_helper_def(gpu?)),
      if(MapSet.member?(needed_set, :erfinv), do: erfinv_helper_def()),
      if(MapSet.member?(needed_set, :round), do: round_helper_def(gpu?)),
      if(MapSet.member?(needed_set, :ceil_bf16), do: ceil_bf16_helper_def(gpu?)),
      if(MapSet.member?(needed_set, :floor_bf16), do: floor_bf16_helper_def(gpu?)),
      if(MapSet.member?(needed_set, :acos), do: acos_helper_def(gpu?)),
      if(MapSet.member?(needed_set, :asin_f64), do: asin_f64_helper_def(gpu?)),
      if(MapSet.member?(needed_set, :exp), do: exp_helper_def()),
      if(MapSet.member?(needed_set, :sigmoid), do: sigmoid_helper_def()),
      if(MapSet.member?(needed_set, :cosh), do: cosh_helper_def()),
      if(MapSet.member?(needed_set, :tanh), do: tanh_helper_def()),
      if(MapSet.member?(needed_set, :pow), do: pow_helper_def()),
      if(MapSet.member?(needed_set, :sdiv), do: sdiv_helper_def()),
      if(MapSet.member?(needed_set, :srem), do: srem_helper_def()),
      if(MapSet.member?(needed_set, :udiv), do: udiv_helper_def()),
      if(MapSet.member?(needed_set, :urem), do: urem_helper_def()),
      if(MapSet.member?(needed_set, :frem_f32), do: frem_f32_helper_def()),
      if(MapSet.member?(needed_set, :frem_f64), do: frem_f64_helper_def()),
      if(MapSet.member?(needed_set, :ftoi), do: ftoi_helper_def()),
      if(MapSet.member?(needed_set, :fmax), do: fmax_helper_def()),
      if(MapSet.member?(needed_set, :fmin), do: fmin_helper_def()),
      if(MapSet.member?(needed_set, :fsign), do: fsign_helper_def())
    ]

    complex_defs =
      for h <- @complex_helper_order, MapSet.member?(needed_set, h) do
        complex_helper_def(h)
      end

    (base_defs ++ complex_defs)
    |> Enum.reject(&is_nil/1)
    |> Enum.join("\n\n")
  end

  defp collect_needed_helpers(graph) do
    fp8_helpers =
      if graph_uses_fp8?(graph), do: [:fp8_to_f32, :f32_to_e4m3, :f32_to_e5m2], else: []

    ftoi_helpers = if graph_uses_ftoi?(graph), do: [:ftoi], else: []

    direct =
      (fp8_helpers ++
         ftoi_helpers ++
         Enum.flat_map(DarkFlameMaster.Graph.all_stages(graph), fn
           {:fused_elem, st} ->
             Enum.flat_map(st.nodes, &node_helpers(&1, graph.nodes))

           {:split_elem, st} ->
             Enum.flat_map(st.nodes, &node_helpers(&1, graph.nodes))

           {:dot_fused, st} ->
             Enum.flat_map(st.epilogue.nodes, &node_helpers(&1, graph.nodes))

           {:reduce, st} ->
             red_type = Map.get(st, :reduce_type, st.type)

             base =
               case st.op do
                 :reduce_max -> if Types.float_type?(red_type), do: [:fmax], else: []
                 :reduce_min -> if Types.float_type?(red_type), do: [:fmin], else: []
                 _ -> []
               end

             base ++ Enum.flat_map(reduce_chain_nodes(st), &node_helpers(&1, graph.nodes))

           {:window_reduce, %{op: :window_max, type: type}} ->
             if Types.float_type?(type), do: [:fmax], else: []

           {:window_reduce, %{op: :window_min, type: type}} ->
             if Types.float_type?(type), do: [:fmin], else: []

           {kind, %{reducer: red}} when kind in [:custom_reduce, :custom_window_reduce] ->
             Enum.flat_map(red.nodes, &node_helpers(&1, red.all_nodes))

           _ ->
             []
         end))
      |> Enum.uniq()

    expand_helper_deps(direct, MapSet.new())
    |> MapSet.to_list()
  end

  defp expand_helper_deps([], acc), do: acc

  defp expand_helper_deps([h | rest], acc) do
    if MapSet.member?(acc, h) do
      expand_helper_deps(rest, acc)
    else
      deps = Map.get(@helper_deps, h, [])
      expand_helper_deps(deps ++ rest, MapSet.put(acc, h))
    end
  end

  defp node_helpers(%{op: :exp, type: {:c, _}}, _all_nodes), do: [:cexp]
  defp node_helpers(%{op: :expm1, type: {:c, _}}, _all_nodes), do: [:cexpm1]
  defp node_helpers(%{op: :log, type: {:c, _}}, _all_nodes), do: [:clog]
  defp node_helpers(%{op: :log1p, type: {:c, _}}, _all_nodes), do: [:clog1p]
  defp node_helpers(%{op: :sqrt, type: {:c, _}}, _all_nodes), do: [:csqrt]
  defp node_helpers(%{op: :rsqrt, type: {:c, _}}, _all_nodes), do: [:crsqrt]
  defp node_helpers(%{op: :cbrt, type: {:c, _}}, _all_nodes), do: [:ccbrt]
  defp node_helpers(%{op: :pow, type: {:c, _}}, _all_nodes), do: [:cpow]
  defp node_helpers(%{op: :sin, type: {:c, _}}, _all_nodes), do: [:csin]
  defp node_helpers(%{op: :cos, type: {:c, _}}, _all_nodes), do: [:ccos]
  defp node_helpers(%{op: :tan, type: {:c, _}}, _all_nodes), do: [:ctan]
  defp node_helpers(%{op: :sinh, type: {:c, _}}, _all_nodes), do: [:csinh]
  defp node_helpers(%{op: :cosh, type: {:c, _}}, _all_nodes), do: [:ccosh]
  defp node_helpers(%{op: :tanh, type: {:c, _}}, _all_nodes), do: [:ctanh]
  defp node_helpers(%{op: :asin, type: {:c, _}}, _all_nodes), do: [:casin]
  defp node_helpers(%{op: :acos, type: {:c, _}}, _all_nodes), do: [:cacos]
  defp node_helpers(%{op: :atan, type: {:c, _}}, _all_nodes), do: [:catan]
  defp node_helpers(%{op: :asinh, type: {:c, _}}, _all_nodes), do: [:casinh]
  defp node_helpers(%{op: :acosh, type: {:c, _}}, _all_nodes), do: [:cacosh]
  defp node_helpers(%{op: :atanh, type: {:c, _}}, _all_nodes), do: [:catanh]
  defp node_helpers(%{op: :sigmoid, type: {:c, _}}, _all_nodes), do: [:csigmoid]
  defp node_helpers(%{op: :sign, type: {:c, _}}, _all_nodes), do: [:csign]
  defp node_helpers(%{op: :divide, type: {:c, _}}, _all_nodes), do: [:cdiv]

  defp node_helpers(%{op: :abs, args: [cid]}, all_nodes) do
    if Types.complex_type?(Map.fetch!(all_nodes, cid).type), do: [:cnorm], else: []
  end

  defp node_helpers(%{op: :erf_inv}, _all_nodes), do: [:erfinv]

  defp node_helpers(%{op: :round, type: t}, _all_nodes),
    do: if(Types.float_type?(t), do: [:round], else: [])

  defp node_helpers(%{op: :ceil, type: {:bf, 16}}, _all_nodes), do: [:ceil_bf16]
  defp node_helpers(%{op: :floor, type: {:bf, 16}}, _all_nodes), do: [:floor_bf16]

  defp node_helpers(%{op: :acos, type: t}, _all_nodes),
    do: if(Types.float_type?(t), do: [:acos], else: [])

  defp node_helpers(%{op: :asin, type: {:f, 64}}, _all_nodes), do: [:asin_f64]

  defp node_helpers(%{op: :exp, type: t}, _all_nodes),
    do: if(Types.float_type?(t), do: [:exp], else: [])

  defp node_helpers(%{op: :sigmoid, type: t}, _all_nodes),
    do: if(Types.float_type?(t), do: [:sigmoid], else: [])

  defp node_helpers(%{op: :cosh, type: t}, _all_nodes),
    do: if(Types.float_type?(t), do: [:cosh], else: [])

  defp node_helpers(%{op: :tanh, type: t}, _all_nodes),
    do: if(Types.float_type?(t), do: [:tanh], else: [])

  defp node_helpers(%{op: :pow, args: [_l, r], type: t}, all_nodes) do
    if Types.float_type?(t) do
      case Map.fetch!(all_nodes, r) do
        %{op: :constant, value: v} when v == 2 or v == 2.0 or v == 3 or v == 3.0 -> []
        _ -> [:pow]
      end
    else
      []
    end
  end

  defp node_helpers(%{op: :quotient, type: t}, _all_nodes),
    do: if(Types.signed_int_type?(t), do: [:sdiv], else: [:udiv])

  defp node_helpers(%{op: :remainder, type: {:f, 64}}, _all_nodes), do: [:frem_f64]

  defp node_helpers(%{op: :remainder, type: t}, _all_nodes) do
    cond do
      Types.float_type?(t) -> [:frem_f32]
      Types.signed_int_type?(t) -> [:srem]
      true -> [:urem]
    end
  end

  defp node_helpers(%{op: :max, type: t}, _all_nodes),
    do: if(Types.float_type?(t), do: [:fmax], else: [])

  defp node_helpers(%{op: :min, type: t}, _all_nodes),
    do: if(Types.float_type?(t), do: [:fmin], else: [])

  defp node_helpers(%{op: :clip, type: t}, _all_nodes),
    do: if(Types.float_type?(t), do: [:fmax, :fmin], else: [])

  defp node_helpers(%{op: :sign, type: t}, _all_nodes),
    do: if(Types.float_type?(t), do: [:fsign], else: [])

  defp node_helpers(_, _all_nodes), do: []

  defp fp8_to_f32_helper_def(false) do
    """
    @inline(.always)
    def _dfm_fp8_to_f32[T: DType, W: SIMDLength](x: SIMD[T, W]) -> SIMD[DType.float32, W]:
        return x.cast[DType.float32]()
    """
    |> String.trim_trailing()
  end

  defp fp8_to_f32_helper_def(true) do
    """
    @inline(.always)
    def _dfm_fp8_to_f32[T: DType, W: SIMDLength](x: SIMD[T, W]) -> SIMD[DType.float32, W]:
        comptime if _accelerator_arch().startswith("metal") or _accelerator_arch().startswith("apple"):
            comptime if T == DType.float8_e5m2:
                var u16 = bitcast[DType.uint8, W](x).cast[DType.uint16]() << 8
                return bitcast[DType.float16, W](u16).cast[DType.float32]()
            elif T == DType.float8_e4m3fn:
                var u = bitcast[DType.uint8, W](x).cast[DType.uint32]()
                var sign = (u & 0x80) << 24
                var abs_u = u & 0x7F
                var exp = (u >> 3) & 0x0F
                var man = u & 0x07
                var norm_bits = sign | ((exp + 120) << 23) | (man << 20)
                var sub_f = man.cast[DType.float32]() * Float32(1.0 / 512.0)
                var sub_bits = sign | bitcast[DType.uint32, W](sub_f)
                var nan_bits = sign | 0x7FC00000
                var bits = exp.eq(0).select(sub_bits, norm_bits)
                bits = abs_u.eq(0x7F).select(nan_bits, bits)
                return bitcast[DType.float32, W](bits)
            else:
                return x.cast[DType.float32]()
        else:
            return x.cast[DType.float32]()
    """
    |> String.trim_trailing()
  end

  defp f32_to_e4m3_helper_def(false) do
    """
    @inline(.always)
    def _dfm_f32_to_e4m3[W: SIMDLength](x: SIMD[DType.float32, W]) -> SIMD[DType.float8_e4m3fn, W]:
        var fbits = bitcast[DType.uint32, W](x)
        var is_inf = (fbits & 0x7FFFFFFF).eq(0x7F800000)
        var clamped = is_inf.select(bitcast[DType.float32, W]((fbits & 0x80000000) | 0x43E00000), x)
        return clamped.cast[DType.float8_e4m3fn]()
    """
    |> String.trim_trailing()
  end

  defp f32_to_e4m3_helper_def(true) do
    """
    @inline(.always)
    def _dfm_f32_to_e4m3[W: SIMDLength](x: SIMD[DType.float32, W]) -> SIMD[DType.float8_e4m3fn, W]:
        comptime if _accelerator_arch().startswith("metal") or _accelerator_arch().startswith("apple"):
            var fbits = bitcast[DType.uint32, W](x)
            var sign = ((fbits >> 24) & 0x80).cast[DType.uint8]()
            var abs_bits = fbits & 0x7FFFFFFF
            var abs_f = bitcast[DType.float32, W](abs_bits)
            var sub_u = (bitcast[DType.uint32, W](abs_f + Float32(16384.0)) - 0x46800000).cast[DType.uint8]()
            var rebiased = abs_bits - (120 << 23)
            var lsb = (rebiased >> 20) & 1
            var norm_u = ((rebiased + (0x7FFFF + lsb)) >> 20).cast[DType.uint8]()
            var res = abs_bits.lt(0x3C800000).select(sub_u, norm_u)
            res = abs_bits.ge(0x43E00000).select(SIMD[DType.uint8, W](0x7E), res)
            res = sign | res
            res = abs_bits.gt(0x7F800000).select(sign | SIMD[DType.uint8, W](0x7F), res)
            return bitcast[DType.float8_e4m3fn, W](res)
        else:
            var fbits = bitcast[DType.uint32, W](x)
            var is_inf = (fbits & 0x7FFFFFFF).eq(0x7F800000)
            var clamped = is_inf.select(bitcast[DType.float32, W]((fbits & 0x80000000) | 0x43E00000), x)
            return clamped.cast[DType.float8_e4m3fn]()
    """
    |> String.trim_trailing()
  end

  defp f32_to_e5m2_helper_def(false) do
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

  defp f32_to_e5m2_helper_def(true) do
    """
    @inline(.always)
    def _dfm_f32_to_e5m2[W: SIMDLength](x: SIMD[DType.float32, W]) -> SIMD[DType.float8_e5m2, W]:
        comptime if _accelerator_arch().startswith("metal") or _accelerator_arch().startswith("apple"):
            var fbits = bitcast[DType.uint32, W](x)
            var sign = ((fbits >> 24) & 0x80).cast[DType.uint8]()
            var abs_bits = fbits & 0x7FFFFFFF
            var abs_f = bitcast[DType.float32, W](abs_bits)
            var sub_u = (bitcast[DType.uint32, W](abs_f + Float32(128.0)) - 0x43000000).cast[DType.uint8]()
            var rebiased = abs_bits - (112 << 23)
            var lsb = (rebiased >> 21) & 1
            var norm_u = ((rebiased + (0xFFFFF + lsb)) >> 21).cast[DType.uint8]()
            var res = abs_bits.lt(0x38800000).select(sub_u, norm_u)
            res = abs_bits.ge(0x47700000).select(SIMD[DType.uint8, W](0x7C), res)
            res = sign | res
            res = abs_bits.gt(0x7F800000).select(SIMD[DType.uint8, W](0x7E), res)
            return bitcast[DType.float8_e5m2, W](res)
        else:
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

  defp round_helper_def(false) do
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

  # Workaround for Metal AIR rejecting bfloat16 ceil/floor/round/trunc ops:
  # https://github.com/modular/modular/issues/7472
  defp round_helper_def(true) do
    """
    @inline(.always)
    def _dfm_round_core[dt: DType, W: SIMDLength](x: SIMD[dt, W]) -> SIMD[dt, W] where dt.is_floating_point():
        var t = trunc(x)
        var frac = abs(x - t)
        var inc = frac.ge(Scalar[dt](0.5)).select(
            x.lt(Scalar[dt](0.0)).select(SIMD[dt, W](-1.0), SIMD[dt, W](1.0)),
            SIMD[dt, W](0.0),
        )
        return isnan(x).select(x, isinf(x).select(x, t + inc))

    @inline(.always)
    def _dfm_round[dt: DType, W: SIMDLength](x: SIMD[dt, W]) -> SIMD[dt, W] where dt.is_floating_point():
        comptime if dt == DType.bfloat16 and (_accelerator_arch().startswith("metal") or _accelerator_arch().startswith("apple")):
            return _dfm_round_core(x.cast[DType.float32]()).cast[dt]()
        else:
            return _dfm_round_core(x)
    """
    |> String.trim_trailing()
  end

  defp ceil_bf16_helper_def(false) do
    """
    @inline(.always)
    def _dfm_ceil_bf16[W: SIMDLength](x: SIMD[DType.bfloat16, W]) -> SIMD[DType.bfloat16, W]:
        return ceil(x)
    """
    |> String.trim_trailing()
  end

  # Workaround for Metal AIR rejecting bfloat16 ceil:
  # https://github.com/modular/modular/issues/7472
  defp ceil_bf16_helper_def(true) do
    """
    @inline(.always)
    def _dfm_ceil_bf16[W: SIMDLength](x: SIMD[DType.bfloat16, W]) -> SIMD[DType.bfloat16, W]:
        comptime if _accelerator_arch().startswith("metal") or _accelerator_arch().startswith("apple"):
            return ceil(x.cast[DType.float32]()).cast[DType.bfloat16]()
        else:
            return ceil(x)
    """
    |> String.trim_trailing()
  end

  defp floor_bf16_helper_def(false) do
    """
    @inline(.always)
    def _dfm_floor_bf16[W: SIMDLength](x: SIMD[DType.bfloat16, W]) -> SIMD[DType.bfloat16, W]:
        return floor(x)
    """
    |> String.trim_trailing()
  end

  # Workaround for Metal AIR rejecting bfloat16 floor:
  # https://github.com/modular/modular/issues/7472
  defp floor_bf16_helper_def(true) do
    """
    @inline(.always)
    def _dfm_floor_bf16[W: SIMDLength](x: SIMD[DType.bfloat16, W]) -> SIMD[DType.bfloat16, W]:
        comptime if _accelerator_arch().startswith("metal") or _accelerator_arch().startswith("apple"):
            return floor(x.cast[DType.float32]()).cast[DType.bfloat16]()
        else:
            return floor(x)
    """
    |> String.trim_trailing()
  end

  # Workaround for Mojo <= 1.3.0 acos returning 0.0/pi outside [-1, 1] on f32/f16/bf16:
  # https://github.com/modular/modular/issues/7742
  defp acos_helper_def(false) do
    """
    @inline(.always)
    def _dfm_acos[dt: DType, W: SIMDLength](x: SIMD[dt, W]) -> SIMD[dt, W] where dt.is_floating_point():
        comptime if dt == DType.float64:
            return acos(x)
        else:
            var in_dom = abs(x).le(Scalar[dt](1.0))
            var sx = in_dom.select(x, SIMD[dt, W](0.0))
            var nan = SIMD[dt, W](0.0) / SIMD[dt, W](0.0)
            return in_dom.select(acos(sx), nan)
    """
    |> String.trim_trailing()
  end

  # Workaround for Mojo <= 1.3.0 acos out-of-domain clamp (#7742) and GPU f64 acos NVPTX crash / AMD empty s_endpgm (#7879):
  # https://github.com/modular/modular/issues/7742
  # https://github.com/modular/modular/issues/7879
  defp acos_helper_def(true) do
    """
    @inline(.always)
    def _dfm_acos[dt: DType, W: SIMDLength](x: SIMD[dt, W]) -> SIMD[dt, W] where dt.is_floating_point():
        var in_dom = abs(x).le(Scalar[dt](1.0))
        var sx = in_dom.select(x, SIMD[dt, W](0.0))
        var nan = SIMD[dt, W](0.0) / SIMD[dt, W](0.0)
        comptime if dt == DType.float64:
            var rem = sqrt(max((Scalar[dt](1.0) - sx) * (Scalar[dt](1.0) + sx), Scalar[dt](0.0)))
            return in_dom.select(atan2(rem, sx), nan)
        else:
            return in_dom.select(acos(sx), nan)
    """
    |> String.trim_trailing()
  end

  defp asin_f64_helper_def(false) do
    """
    @inline(.always)
    def _dfm_asin_f64[W: SIMDLength](x: SIMD[DType.float64, W]) -> SIMD[DType.float64, W]:
        return asin(x)
    """
    |> String.trim_trailing()
  end

  # Workaround for GPU Float64 asin NVPTX crash and AMD empty s_endpgm:
  # https://github.com/modular/modular/issues/7879
  defp asin_f64_helper_def(true) do
    """
    @inline(.always)
    def _dfm_asin_f64[W: SIMDLength](x: SIMD[DType.float64, W]) -> SIMD[DType.float64, W]:
        var in_dom = abs(x).le(Scalar[DType.float64](1.0))
        var sx = in_dom.select(x, SIMD[DType.float64, W](0.0))
        var rem = sqrt(max((Scalar[DType.float64](1.0) - sx) * (Scalar[DType.float64](1.0) + sx), Scalar[DType.float64](0.0)))
        var nan = SIMD[DType.float64, W](0.0) / SIMD[DType.float64, W](0.0)
        return in_dom.select(atan2(sx, rem), nan)
    """
    |> String.trim_trailing()
  end

  # Workaround for Mojo CPU exp(NaN) returning +Inf:
  # https://github.com/modular/modular/issues/7646
  # https://github.com/modular/modular/issues/7098
  defp exp_helper_def do
    """
    @inline(.always)
    def _dfm_exp[dt: DType, W: SIMDLength](x: SIMD[dt, W]) -> SIMD[dt, W] where dt.is_floating_point():
        var valid = x.eq(x)
        var sx = valid.select(x, SIMD[dt, W](0.0))
        return valid.select(exp(sx), x)
    """
    |> String.trim_trailing()
  end

  # Workaround for Mojo CPU sigmoid(NaN) returning 0.0 via exp(NaN) == +Inf:
  # https://github.com/modular/modular/issues/7646
  defp sigmoid_helper_def do
    """
    @inline(.always)
    def _dfm_sigmoid[dt: DType, W: SIMDLength](x: SIMD[dt, W]) -> SIMD[dt, W] where dt.is_floating_point():
        var one = SIMD[dt, W](1.0)
        return one / (one + _dfm_exp(-x))
    """
    |> String.trim_trailing()
  end

  # Workaround for Mojo CPU cosh(NaN) returning +Inf via _exp_impl clamp:
  # https://github.com/modular/modular/issues/7646
  defp cosh_helper_def do
    """
    @inline(.always)
    def _dfm_cosh[dt: DType, W: SIMDLength](x: SIMD[dt, W]) -> SIMD[dt, W] where dt.is_floating_point():
        var valid = x.eq(x)
        var sx = valid.select(x, SIMD[dt, W](0.0))
        return valid.select(cosh(sx), x)
    """
    |> String.trim_trailing()
  end

  # Workaround for Mojo tanh(NaN) == 1.0 (#7772) and f32 tanh > 1.0 / tiny-|x| ULP loss (#8051):
  # https://github.com/modular/modular/issues/7772
  # https://github.com/modular/modular/issues/8051
  defp tanh_helper_def do
    """
    @inline(.always)
    def _dfm_tanh[dt: DType, W: SIMDLength](x: SIMD[dt, W]) -> SIMD[dt, W] where dt.is_floating_point():
        var valid = x.eq(x)
        var sx = valid.select(x, SIMD[dt, W](0.0))
        var t = tanh(sx)
        comptime if dt == DType.float32:
            t = min(max(t, SIMD[dt, W](-1.0)), SIMD[dt, W](1.0))
            t = abs(sx).lt(Scalar[dt](1.0e-4)).select(sx, t)
        elif dt == DType.float64:
            t = min(max(t, SIMD[dt, W](-1.0)), SIMD[dt, W](1.0))
            t = abs(sx).lt(Scalar[dt](1.0e-8)).select(sx, t)
        return valid.select(t, x)
    """
    |> String.trim_trailing()
  end

  # Workaround for Mojo CPU pow(x, NaN) / pow(NaN, y) returning +Inf via _exp_impl clamp:
  # https://github.com/modular/modular/issues/7646
  defp pow_helper_def do
    """
    @inline(.always)
    def _dfm_pow[dt: DType, W: SIMDLength](a: SIMD[dt, W], b: SIMD[dt, W]) -> SIMD[dt, W] where dt.is_floating_point():
        var valid = a.eq(a) & b.eq(b)
        var sa = valid.select(a, SIMD[dt, W](1.0))
        var sb = valid.select(b, SIMD[dt, W](1.0))
        var nan = SIMD[dt, W](0.0) / SIMD[dt, W](0.0)
        return valid.select(sa ** sb, nan)
    """
    |> String.trim_trailing()
  end

  defp sdiv_helper_def do
    """
    @inline(.always)
    def _dfm_sdiv[dt: DType, W: SIMDLength](a: SIMD[dt, W], b: SIMD[dt, W]) -> SIMD[dt, W] where dt.is_signed():
        var zero = SIMD[dt, W](0)
        var one = SIMD[dt, W](1)
        var neg1 = SIMD[dt, W](-1)
        var is_zero = b.eq(zero)
        var is_ovf = a.eq(SIMD[dt, W](Scalar[dt].min)) & b.eq(neg1)
        var safe_b = (is_zero | is_ovf).select(one, b)
        var q = a // safe_b
        var r = a % safe_b
        var adj = (r.ne(zero) & ((a ^ safe_b).lt(zero))).cast[dt]()
        return is_zero.select(zero, is_ovf.select(a, q + adj))
    """
    |> String.trim_trailing()
  end

  defp srem_helper_def do
    """
    @inline(.always)
    def _dfm_srem[dt: DType, W: SIMDLength](a: SIMD[dt, W], b: SIMD[dt, W]) -> SIMD[dt, W] where dt.is_signed():
        var zero = SIMD[dt, W](0)
        var one = SIMD[dt, W](1)
        var neg1 = SIMD[dt, W](-1)
        var is_zero = b.eq(zero)
        var is_ovf = a.eq(SIMD[dt, W](Scalar[dt].min)) & b.eq(neg1)
        var safe_b = (is_zero | is_ovf).select(one, b)
        var r = a % safe_b
        var fix = r.ne(zero) & ((a ^ safe_b).lt(zero))
        return (is_zero | is_ovf).select(zero, r - fix.select(safe_b, zero))
    """
    |> String.trim_trailing()
  end

  defp udiv_helper_def do
    """
    @inline(.always)
    def _dfm_udiv[dt: DType, W: SIMDLength](a: SIMD[dt, W], b: SIMD[dt, W]) -> SIMD[dt, W] where dt.is_unsigned():
        var zero = SIMD[dt, W](0)
        var one = SIMD[dt, W](1)
        var is_zero = b.eq(zero)
        var safe_b = is_zero.select(one, b)
        return is_zero.select(zero, a // safe_b)
    """
    |> String.trim_trailing()
  end

  defp urem_helper_def do
    """
    @inline(.always)
    def _dfm_urem[dt: DType, W: SIMDLength](a: SIMD[dt, W], b: SIMD[dt, W]) -> SIMD[dt, W] where dt.is_unsigned():
        var zero = SIMD[dt, W](0)
        var one = SIMD[dt, W](1)
        var is_zero = b.eq(zero)
        var safe_b = is_zero.select(one, b)
        return is_zero.select(zero, a % safe_b)
    """
    |> String.trim_trailing()
  end

  defp frem_f32_helper_def do
    """
    @inline(.always)
    def _dfm_frem_f32_scalar(a: Float32, b: Float32) -> Float32:
        if isnan(a) or isnan(b) or isinf(a) or b == Float32(0.0):
            return Float32(0.0) / Float32(0.0)
        if isinf(b):
            return a
        var ua = bitcast[DType.uint32, 1](a)
        var ub = bitcast[DType.uint32, 1](b)
        var sign = ua & UInt32(0x80000000)
        ua &= UInt32(0x7FFFFFFF)
        ub &= UInt32(0x7FFFFFFF)
        if ua < ub:
            return a
        if ua == ub:
            return bitcast[DType.float32, 1](sign)
        var ea = Int(ua >> 23)
        var eb = Int(ub >> 23)
        var ma: UInt32
        var mb: UInt32
        if ea == 0:
            ma = ua
            ea = 1
            while (ma & UInt32(0x00800000)) == 0:
                ma <<= 1
                ea -= 1
        else:
            ma = (ua & UInt32(0x007FFFFF)) | UInt32(0x00800000)
        if eb == 0:
            mb = ub
            eb = 1
            while (mb & UInt32(0x00800000)) == 0:
                mb <<= 1
                eb -= 1
        else:
            mb = (ub & UInt32(0x007FFFFF)) | UInt32(0x00800000)
        var n = ea - eb
        while n > 0:
            if ma >= mb:
                ma -= mb
                if ma == 0:
                    return bitcast[DType.float32, 1](sign)
            ma <<= 1
            n -= 1
        if ma >= mb:
            ma -= mb
            if ma == 0:
                return bitcast[DType.float32, 1](sign)
        var e = eb
        while (ma & UInt32(0x00800000)) == 0:
            ma <<= 1
            e -= 1
        if e <= 0:
            ma >>= UInt32(1 - e)
            e = 0
        else:
            ma &= UInt32(0x007FFFFF)
        return bitcast[DType.float32, 1](sign | (UInt32(e) << 23) | ma)

    @inline(.always)
    def _dfm_frem_f32[dt: DType, W: SIMDLength](a: SIMD[dt, W], b: SIMD[dt, W]) -> SIMD[dt, W] where dt.is_floating_point():
        var out = SIMD[dt, W]()
        comptime for i in range(W):
            out[i] = _dfm_frem_f32_scalar(a[i].cast[DType.float32](), b[i].cast[DType.float32]()).cast[dt]()
        return out
    """
    |> String.trim_trailing()
  end

  defp frem_f64_helper_def do
    """
    @inline(.always)
    def _dfm_frem_f64_scalar(a: Float64, b: Float64) -> Float64:
        if isnan(a) or isnan(b) or isinf(a) or b == Float64(0.0):
            return Float64(0.0) / Float64(0.0)
        if isinf(b):
            return a
        var ua = bitcast[DType.uint64, 1](a)
        var ub = bitcast[DType.uint64, 1](b)
        var sign = ua & UInt64(0x8000000000000000)
        ua &= UInt64(0x7FFFFFFFFFFFFFFF)
        ub &= UInt64(0x7FFFFFFFFFFFFFFF)
        if ua < ub:
            return a
        if ua == ub:
            return bitcast[DType.float64, 1](sign)
        var ea = Int(ua >> 52)
        var eb = Int(ub >> 52)
        var ma: UInt64
        var mb: UInt64
        if ea == 0:
            ma = ua
            ea = 1
            while (ma & UInt64(0x0010000000000000)) == 0:
                ma <<= 1
                ea -= 1
        else:
            ma = (ua & UInt64(0x000FFFFFFFFFFFFF)) | UInt64(0x0010000000000000)
        if eb == 0:
            mb = ub
            eb = 1
            while (mb & UInt64(0x0010000000000000)) == 0:
                mb <<= 1
                eb -= 1
        else:
            mb = (ub & UInt64(0x000FFFFFFFFFFFFF)) | UInt64(0x0010000000000000)
        var n = ea - eb
        while n > 0:
            if ma >= mb:
                ma -= mb
                if ma == 0:
                    return bitcast[DType.float64, 1](sign)
            ma <<= 1
            n -= 1
        if ma >= mb:
            ma -= mb
            if ma == 0:
                return bitcast[DType.float64, 1](sign)
        var e = eb
        while (ma & UInt64(0x0010000000000000)) == 0:
            ma <<= 1
            e -= 1
        if e <= 0:
            ma >>= UInt64(1 - e)
            e = 0
        else:
            ma &= UInt64(0x000FFFFFFFFFFFFF)
        return bitcast[DType.float64, 1](sign | (UInt64(e) << 52) | ma)

    @inline(.always)
    def _dfm_frem_f64[W: SIMDLength](a: SIMD[DType.float64, W], b: SIMD[DType.float64, W]) -> SIMD[DType.float64, W]:
        var out = SIMD[DType.float64, W]()
        comptime for i in range(W):
            out[i] = _dfm_frem_f64_scalar(a[i], b[i])
        return out
    """
    |> String.trim_trailing()
  end

  # Workaround for finite out-of-range float-to-int .cast[]() lowering to LLVM fptosi/fptoui poison:
  # https://github.com/modular/modular/issues/6771
  defp ftoi_helper_def do
    """
    @inline(.always)
    def _dfm_ftoi[dst_dt: DType, src_dt: DType, W: SIMDLength](x: SIMD[src_dt, W]) -> SIMD[dst_dt, W] where src_dt.is_floating_point() and dst_dt.is_integral():
        comptime work_dt = DType.float64 if src_dt == DType.float64 else DType.float32
        var xf = x.cast[work_dt]()
        var z = SIMD[dst_dt, W](0)
        var lo = SIMD[dst_dt, W](Scalar[dst_dt].min)
        var hi = SIMD[dst_dt, W](Scalar[dst_dt].max)
        comptime lo_f = Scalar[work_dt](
            -128.0 if dst_dt == DType.int8 else (
                -32768.0 if dst_dt == DType.int16 else (
                    -2147483648.0 if dst_dt == DType.int32 else (
                        -9223372036854775808.0 if dst_dt == DType.int64 else 0.0
                    )
                )
            )
        )
        comptime hi_f = Scalar[work_dt](
            128.0 if dst_dt == DType.int8 else (
                32768.0 if dst_dt == DType.int16 else (
                    2147483648.0 if dst_dt == DType.int32 else (
                        9223372036854775808.0 if dst_dt == DType.int64 else (
                            256.0 if dst_dt == DType.uint8 else (
                                65536.0 if dst_dt == DType.uint16 else (
                                    4294967296.0 if dst_dt == DType.uint32 else 18446744073709551616.0
                                )
                            )
                        )
                    )
                )
            )
        )
        var is_nan = isnan(xf)
        var is_lo = xf.le(SIMD[work_dt, W](lo_f))
        var is_hi = xf.ge(SIMD[work_dt, W](hi_f))
        var safe = (is_nan | is_lo | is_hi).select(SIMD[work_dt, W](0.0), xf)
        var raw = safe.cast[dst_dt]()
        return is_nan.select(z, is_lo.select(lo, is_hi.select(hi, raw)))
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

  # Workaround for Mojo ComplexSIMD.norm() overflowing/underflowing raw re^2 + im^2:
  # https://github.com/modular/modular/issues/7939
  defp complex_helper_def(:cnorm) do
    """
    @inline(.always)
    def _dfm_cnorm[dt: DType](z: ComplexSIMD[dt, 1]) -> Scalar[dt] where dt.is_floating_point():
        var a = abs(z.re)
        var b = abs(z.im)
        if isinf(a) or isinf(b):
            return Scalar[dt](1.0) / Scalar[dt](0.0)
        if isnan(a) or isnan(b):
            return Scalar[dt](0.0) / Scalar[dt](0.0)
        var hi = max(a, b)
        var lo = min(a, b)
        if hi == Scalar[dt](0.0):
            return Scalar[dt](0.0)
        var r = lo / hi
        return hi * sqrt(Scalar[dt](1.0) + r * r)
    """
    |> String.trim_trailing()
  end

  # Workaround for Mojo ComplexSIMD.__truediv__ overflowing squared_norm() to NaN (Smith's algorithm):
  # https://github.com/modular/modular/issues/7953
  defp complex_helper_def(:cdiv) do
    """
    @inline(.always)
    def _dfm_cdiv[dt: DType](a: ComplexSIMD[dt, 1], b: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1] where dt.is_floating_point():
        comptime HI_THRESH = (
            Scalar[dt](4.0e307)
            if dt == DType.float64
            else (Scalar[dt](16384.0) if dt == DType.float16 else Scalar[dt](8.0e37))
        )
        var ar = a.re
        var ai = a.im
        var br = b.re
        var bi = b.im
        var abs_br = abs(br)
        var abs_bi = abs(bi)
        var out_scale = Scalar[dt](1.0)
        if (abs_br > HI_THRESH or abs_bi > HI_THRESH) and not isinf(abs_br) and not isinf(abs_bi):
            ar *= Scalar[dt](0.25)
            ai *= Scalar[dt](0.25)
            br *= Scalar[dt](0.25)
            bi *= Scalar[dt](0.25)
            abs_br *= Scalar[dt](0.25)
            abs_bi *= Scalar[dt](0.25)
        elif (abs(ar) > HI_THRESH or abs(ai) > HI_THRESH) and not isinf(ar) and not isinf(ai):
            ar *= Scalar[dt](0.25)
            ai *= Scalar[dt](0.25)
            out_scale = Scalar[dt](4.0)
        var re: Scalar[dt]
        var im: Scalar[dt]
        if abs_br >= abs_bi:
            if abs_br == Scalar[dt](0.0):
                var nan = Scalar[dt](0.0) / Scalar[dt](0.0)
                return ComplexSIMD[dt, 1](nan, nan)
            var r = bi / br
            var denom = br + bi * r
            re = (ar + ai * r) / denom
            im = (ai - ar * r) / denom
        else:
            var r = br / bi
            var denom = bi + br * r
            re = (ar * r + ai) / denom
            im = (ai * r - ar) / denom
        if out_scale != Scalar[dt](1.0):
            re *= out_scale
            im *= out_scale
        return ComplexSIMD[dt, 1](re, im)
    """
    |> String.trim_trailing()
  end

  defp complex_helper_def(:cexp) do
    """
    @inline(.always)
    def _dfm_cexp[dt: DType](z: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1] where dt.is_floating_point():
        var e = _dfm_exp(z.re)
        return ComplexSIMD[dt, 1](e * cos(z.im), e * sin(z.im))
    """
    |> String.trim_trailing()
  end

  defp complex_helper_def(:clog) do
    """
    @inline(.always)
    def _dfm_clog[dt: DType](z: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1] where dt.is_floating_point():
        return ComplexSIMD[dt, 1](log(_dfm_cnorm(z)), atan2(z.im, z.re))
    """
    |> String.trim_trailing()
  end

  defp complex_helper_def(:csqrt) do
    """
    @inline(.always)
    def _dfm_csqrt[dt: DType](z: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1] where dt.is_floating_point():
        if isinf(z.im):
            return ComplexSIMD[dt, 1](abs(z.im), z.im)
        if z.re != z.re or z.im != z.im:
            return ComplexSIMD[dt, 1](z.re + z.im, z.re + z.im)
        comptime HI_THRESH = (
            Scalar[dt](4.0e307)
            if dt == DType.float64
            else (Scalar[dt](16384.0) if dt == DType.float16 else Scalar[dt](8.0e37))
        )
        var ax = abs(z.re)
        var ay = abs(z.im)
        var w: Scalar[dt]
        if (ax > HI_THRESH or ay > HI_THRESH) and not isinf(ax) and not isinf(ay):
            var zr = z.re * Scalar[dt](0.25)
            var zi = z.im * Scalar[dt](0.25)
            var rs = _dfm_cnorm(ComplexSIMD[dt, 1](zr, zi))
            w = sqrt(max((rs + abs(zr)) * Scalar[dt](0.5), Scalar[dt](0.0))) * Scalar[dt](2.0)
        else:
            var r = _dfm_cnorm(z)
            w = sqrt(max((r + ax) * Scalar[dt](0.5), Scalar[dt](0.0)))
        if w == Scalar[dt](0.0):
            return ComplexSIMD[dt, 1](Scalar[dt](0.0), copysign(Scalar[dt](0.0), z.im))
        if z.re >= Scalar[dt](0.0):
            return ComplexSIMD[dt, 1](w, (Scalar[dt](0.5) * z.im) / w)
        var re = (Scalar[dt](0.5) * ay) / w
        var im = copysign(w, z.im)
        return ComplexSIMD[dt, 1](re, im)
    """
    |> String.trim_trailing()
  end

  defp complex_helper_def(:ccbrt) do
    """
    @inline(.always)
    def _dfm_ccbrt[dt: DType](z: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1] where dt.is_floating_point():
        var r = cbrt(_dfm_cnorm(z))
        var th = atan2(z.im, z.re) / Scalar[dt](3.0)
        return ComplexSIMD[dt, 1](r * cos(th), r * sin(th))
    """
    |> String.trim_trailing()
  end

  defp complex_helper_def(:cpow) do
    """
    @inline(.always)
    def _dfm_cpow[dt: DType](z: ComplexSIMD[dt, 1], w: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1] where dt.is_floating_point():
        if z.re == Scalar[dt](0.0) and z.im == Scalar[dt](0.0):
            if w.re == Scalar[dt](0.0) and w.im == Scalar[dt](0.0):
                return ComplexSIMD[dt, 1](1.0, 0.0)
            return ComplexSIMD[dt, 1](0.0, 0.0)
        return _dfm_cexp(w * _dfm_clog(z))
    """
    |> String.trim_trailing()
  end

  defp complex_helper_def(:csin) do
    """
    @inline(.always)
    def _dfm_csin[dt: DType](z: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1] where dt.is_floating_point():
        return ComplexSIMD[dt, 1](sin(z.re) * _dfm_cosh(z.im), cos(z.re) * sinh(z.im))
    """
    |> String.trim_trailing()
  end

  defp complex_helper_def(:ccos) do
    """
    @inline(.always)
    def _dfm_ccos[dt: DType](z: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1] where dt.is_floating_point():
        return ComplexSIMD[dt, 1](cos(z.re) * _dfm_cosh(z.im), -sin(z.re) * sinh(z.im))
    """
    |> String.trim_trailing()
  end

  defp complex_helper_def(:ctan) do
    """
    @inline(.always)
    def _dfm_ctan[dt: DType](z: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1] where dt.is_floating_point():
        var ty = _dfm_tanh(z.im)
        var num = ComplexSIMD[dt, 1](sin(z.re), cos(z.re) * ty)
        var den = ComplexSIMD[dt, 1](cos(z.re), -sin(z.re) * ty)
        return _dfm_cdiv(num, den)
    """
    |> String.trim_trailing()
  end

  defp complex_helper_def(:csinh) do
    """
    @inline(.always)
    def _dfm_csinh[dt: DType](z: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1] where dt.is_floating_point():
        return ComplexSIMD[dt, 1](sinh(z.re) * cos(z.im), _dfm_cosh(z.re) * sin(z.im))
    """
    |> String.trim_trailing()
  end

  defp complex_helper_def(:ccosh) do
    """
    @inline(.always)
    def _dfm_ccosh[dt: DType](z: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1] where dt.is_floating_point():
        return ComplexSIMD[dt, 1](_dfm_cosh(z.re) * cos(z.im), sinh(z.re) * sin(z.im))
    """
    |> String.trim_trailing()
  end

  defp complex_helper_def(:ctanh) do
    """
    @inline(.always)
    def _dfm_ctanh[dt: DType](z: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1] where dt.is_floating_point():
        var tx = _dfm_tanh(z.re)
        var num = ComplexSIMD[dt, 1](tx * cos(z.im), sin(z.im))
        var den = ComplexSIMD[dt, 1](cos(z.im), tx * sin(z.im))
        return _dfm_cdiv(num, den)
    """
    |> String.trim_trailing()
  end

  defp complex_helper_def(:casin) do
    """
    @inline(.always)
    def _dfm_casin[dt: DType](z: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1] where dt.is_floating_point():
        var ii = ComplexSIMD[dt, 1](0.0, 1.0)
        return (-ii) * _dfm_clog(ii * z + _dfm_csqrt(ComplexSIMD[dt, 1](1.0, 0.0) - z * z))
    """
    |> String.trim_trailing()
  end

  defp complex_helper_def(:cacos) do
    """
    @inline(.always)
    def _dfm_cacos[dt: DType](z: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1] where dt.is_floating_point():
        var ii = ComplexSIMD[dt, 1](0.0, 1.0)
        return (-ii) * _dfm_clog(z + _dfm_csqrt(z * z - ComplexSIMD[dt, 1](1.0, 0.0)))
    """
    |> String.trim_trailing()
  end

  defp complex_helper_def(:catan) do
    """
    @inline(.always)
    def _dfm_catan[dt: DType](z: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1] where dt.is_floating_point():
        var ii = ComplexSIMD[dt, 1](0.0, 1.0)
        var one = ComplexSIMD[dt, 1](1.0, 0.0)
        return ComplexSIMD[dt, 1](0.0, 0.5) * (_dfm_clog(one - ii * z) - _dfm_clog(one + ii * z))
    """
    |> String.trim_trailing()
  end

  defp complex_helper_def(:casinh) do
    """
    @inline(.always)
    def _dfm_casinh[dt: DType](z: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1] where dt.is_floating_point():
        return _dfm_clog(z + _dfm_csqrt(z * z + ComplexSIMD[dt, 1](1.0, 0.0)))
    """
    |> String.trim_trailing()
  end

  defp complex_helper_def(:cacosh) do
    """
    @inline(.always)
    def _dfm_cacosh[dt: DType](z: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1] where dt.is_floating_point():
        return _dfm_clog(z + _dfm_csqrt(z * z - ComplexSIMD[dt, 1](1.0, 0.0)))
    """
    |> String.trim_trailing()
  end

  defp complex_helper_def(:catanh) do
    """
    @inline(.always)
    def _dfm_catanh[dt: DType](z: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1] where dt.is_floating_point():
        var one = ComplexSIMD[dt, 1](1.0, 0.0)
        return ComplexSIMD[dt, 1](0.5, 0.0) * _dfm_clog(_dfm_cdiv(one + z, one - z))
    """
    |> String.trim_trailing()
  end

  defp complex_helper_def(:csigmoid) do
    """
    @inline(.always)
    def _dfm_csigmoid[dt: DType](z: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1] where dt.is_floating_point():
        var one = ComplexSIMD[dt, 1](1.0, 0.0)
        return _dfm_cdiv(one, one + _dfm_cexp(-z))
    """
    |> String.trim_trailing()
  end

  defp complex_helper_def(:cexpm1) do
    """
    @inline(.always)
    def _dfm_cexpm1[dt: DType](z: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1] where dt.is_floating_point():
        return _dfm_cexp(z) - ComplexSIMD[dt, 1](1.0, 0.0)
    """
    |> String.trim_trailing()
  end

  defp complex_helper_def(:clog1p) do
    """
    @inline(.always)
    def _dfm_clog1p[dt: DType](z: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1] where dt.is_floating_point():
        return _dfm_clog(ComplexSIMD[dt, 1](1.0, 0.0) + z)
    """
    |> String.trim_trailing()
  end

  defp complex_helper_def(:crsqrt) do
    """
    @inline(.always)
    def _dfm_crsqrt[dt: DType](z: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1] where dt.is_floating_point():
        return _dfm_cdiv(ComplexSIMD[dt, 1](1.0, 0.0), _dfm_csqrt(z))
    """
    |> String.trim_trailing()
  end

  defp complex_helper_def(:csign) do
    """
    @inline(.always)
    def _dfm_csign[dt: DType](z: ComplexSIMD[dt, 1]) -> ComplexSIMD[dt, 1] where dt.is_floating_point():
        var r = _dfm_cnorm(z)
        if r == Scalar[dt](0.0):
            return ComplexSIMD[dt, 1](0.0, 0.0)
        return ComplexSIMD[dt, 1](z.re / r, z.im / r)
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
  Emits a Mojo `elementwise_compute_lambda_fn` closure for a fused `:dot_fused` stage.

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

                child.shape == {m, n} and node.axes == [0, 1] ->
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
        if(uses_flat?, do: "#{body_indent}var _flat = _row * #{BufferPlan.to_mojo_int(n)} + _col")
      ]
      |> Enum.reject(&is_nil/1)

    full_body = Enum.join(coord_lines ++ compute_lines, "\n")
    captured_dims = used_dim_indices(full_body)

    capture_names =
      Enum.map(captured_ids, ptr_fn) ++ Enum.map(captured_dims, &"_dim_#{&1}")

    capture_clause =
      case capture_names do
        [] -> ""
        names -> " {" <> Enum.map_join(names, ", ", &"var #{&1}") <> "}"
      end

    fn_lines =
      [
        if(captured_ids != [], do: "#{indent}@__allow_legacy_any_origin_fields"),
        "#{indent}@inline(.always)",
        "#{indent}def _ep_#{st.id}[_dtype: DType, width: SIMDLength, *, alignment: Int = 1](",
        "#{body_indent}idx: Coord, val: SIMD[_dtype, width]",
        "#{indent})#{capture_clause} -> SIMD[_dtype, width]:"
      ]
      |> Enum.reject(&is_nil/1)

    return_line = "#{body_indent}return (v_#{ep.out_node}).cast[_dtype]()"

    {captured_ids, Enum.join(fn_lines ++ coord_lines ++ compute_lines ++ [return_line], "\n")}
  end

  @doc """
  Emits scalar or SIMD Mojo statements for a single-input unary prologue or epilogue chain fused
  into a `:reduce` stage. Returns `{stmts_string, out_var_name}`.
  """
  def emit_unary_chain_stmts(chain, all_nodes, in_expr, var_prefix, indent, width \\ nil) do
    scope_ids = MapSet.new(chain.nodes, & &1.id)
    in_id = chain.in_node
    ref_fn = fn id -> "#{var_prefix}#{id}" end
    buf_fn = fn _id -> raise ArgumentError, "unexpected buffer load in unary reduce chain" end

    in_stmt = "#{indent}var #{var_prefix}#{in_id} = #{in_expr}"

    node_stmts =
      Enum.map(chain.nodes, fn node ->
        expr =
          case node.op do
            :broadcast ->
              [cid] = node.args
              child = Map.fetch!(all_nodes, cid)

              cond do
                child.op == :constant ->
                  lit(child.value, node.type, width)

                cid == in_id or MapSet.member?(scope_ids, cid) ->
                  ref_fn.(cid)

                true ->
                  raise ArgumentError, "unsupported broadcast in unary reduce chain"
              end

            _ ->
              emit_node_expr(node, all_nodes, width, "0", ref_fn, buf_fn)
          end

        "#{indent}var #{var_prefix}#{node.id} = #{expr}"
      end)

    {Enum.join([in_stmt | node_stmts], "\n"), ref_fn.(chain.out_node)}
  end

  defp reduce_chain_nodes(st) do
    p =
      case Map.get(st, :prologue) do
        %{nodes: nodes} -> nodes
        _ -> []
      end

    e =
      case Map.get(st, :epilogue) do
        %{nodes: nodes} -> nodes
        _ -> []
      end

    p ++ e
  end

  @doc """
  Emits a Mojo expression for an elementwise node inside a fused stage.

  * `width` is `nil` for scalar code (GPU threads or scalar CPU loops) or `"width"` for SIMD `vectorize`.
  * `idx_var` is the flat index variable name (e.g., `"idx"`).
  * `ref_fn.(node_id)` returns the Mojo variable expression for a child node.
  * `buf_fn.(node_id)` returns the Mojo pointer variable name for a materialized buffer.
  """
  def emit_node_expr(node, all_nodes, width, idx_var, ref_fn, buf_fn) do
    scalar = Types.mojo_scalar(node.type)
    complex? = Types.complex_type?(node.type)
    dtype = if complex?, do: nil, else: Types.mojo_dtype(node.type)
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

          contiguous_identity_broadcast?(child.shape, node.shape, node.axes) ->
            if width do
              "#{buf_fn.(cid)}.unsafe_load[width=#{width}](#{idx_var})"
            else
              "#{buf_fn.(cid)}[unsafe_offset=#{idx_var}]"
            end

          width != nil ->
            raise ArgumentError,
                  "non-contiguous broadcast #{inspect(child.shape)} -> #{inspect(node.shape)} (axes=#{inspect(node.axes)}) cannot be emitted in SIMD mode"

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

      :conjugate ->
        [cid] = node.args
        "(#{ref_fn.(cid)}).conj()"

      :real ->
        [cid] = node.args
        "(#{ref_fn.(cid)}).re"

      :imag ->
        [cid] = node.args
        "(#{ref_fn.(cid)}).im"

      :negate ->
        [cid] = node.args
        wrap_out.("-(#{c_ref.(cid)})")

      :abs ->
        [cid] = node.args
        child = Map.fetch!(all_nodes, cid)

        if Types.complex_type?(child.type) do
          "_dfm_cnorm(#{ref_fn.(cid)})"
        else
          wrap_out.("abs(#{c_ref.(cid)})")
        end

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

        cond do
          Types.complex_type?(child.type) ->
            v = ref_fn.(cid)
            "(UInt8(1) if (isnan((#{v}).re) or isnan((#{v}).im)) else UInt8(0))"

          Types.float_type?(child.type) ->
            "isnan(#{c_ref.(cid)}).cast[DType.uint8]()"

          true ->
            lit(0, {:u, 8}, width)
        end

      :is_infinity ->
        [cid] = node.args
        child = Map.fetch!(all_nodes, cid)

        cond do
          Types.complex_type?(child.type) ->
            v = ref_fn.(cid)
            "(UInt8(1) if (isinf((#{v}).re) or isinf((#{v}).im)) else UInt8(0))"

          Types.float_type?(child.type) ->
            "isinf(#{c_ref.(cid)}).cast[DType.uint8]()"

          true ->
            lit(0, {:u, 8}, width)
        end

      :sigmoid ->
        [cid] = node.args

        if complex? do
          "_dfm_csigmoid(#{ref_fn.(cid)})"
        else
          if ct in [{:f, 16}, {:bf, 16}] do
            "_dfm_sigmoid((#{c_ref.(cid)}).cast[DType.float32]()).cast[#{dtype}]()"
          else
            wrap_out.("_dfm_sigmoid(#{c_ref.(cid)})")
          end
        end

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
          complex? ->
            "_dfm_csign(#{v})"

          Types.float_type?(node.type) ->
            wrap_out.("_dfm_fsign(#{v})")

          Types.signed_int_type?(node.type) ->
            zero = lit(0, node.type, width)
            "((#{v}).gt(#{zero}).cast[#{dtype}]() - (#{v}).lt(#{zero}).cast[#{dtype}]())"

          true ->
            zero = lit(0, node.type, width)
            "(#{v}).gt(#{zero}).cast[#{dtype}]()"
        end

      op when op in [:cosh, :tanh] ->
        [cid] = node.args

        cond do
          complex? ->
            "_dfm_c#{op}(#{ref_fn.(cid)})"

          ct in [{:f, 16}, {:bf, 16}] ->
            "_dfm_#{op}((#{c_ref.(cid)}).cast[DType.float32]()).cast[#{dtype}]()"

          true ->
            wrap_out.("_dfm_#{op}(#{c_ref.(cid)})")
        end

      op
      when op in [
             :expm1,
             :log1p,
             :sinh,
             :asinh,
             :acosh,
             :atanh,
             :erf,
             :erfc
           ] ->
        [cid] = node.args

        cond do
          complex? ->
            "_dfm_c#{op}(#{ref_fn.(cid)})"

          ct in [{:f, 16}, {:bf, 16}] ->
            "#{op}((#{c_ref.(cid)}).cast[DType.float32]()).cast[#{dtype}]()"

          true ->
            wrap_out.("#{op}(#{c_ref.(cid)})")
        end

      :exp ->
        [cid] = node.args

        if complex? do
          "_dfm_cexp(#{ref_fn.(cid)})"
        else
          wrap_out.("_dfm_exp(#{c_ref.(cid)})")
        end

      :acos ->
        [cid] = node.args

        if complex? do
          "_dfm_cacos(#{ref_fn.(cid)})"
        else
          wrap_out.("_dfm_acos(#{c_ref.(cid)})")
        end

      :asin ->
        [cid] = node.args

        cond do
          complex? ->
            "_dfm_casin(#{ref_fn.(cid)})"

          ct == {:f, 64} ->
            "_dfm_asin_f64(#{c_ref.(cid)})"

          true ->
            wrap_out.("asin(#{c_ref.(cid)})")
        end

      op when op in [:ceil, :floor] ->
        [cid] = node.args

        if ct == {:bf, 16} do
          "_dfm_#{op}_bf16(#{c_ref.(cid)})"
        else
          wrap_out.("#{op}(#{c_ref.(cid)})")
        end

      op
      when op in [
             :log,
             :sqrt,
             :rsqrt,
             :cbrt,
             :sin,
             :cos,
             :tan,
             :atan
           ] ->
        [cid] = node.args

        if complex? do
          "_dfm_c#{op}(#{ref_fn.(cid)})"
        else
          wrap_out.("#{op}(#{c_ref.(cid)})")
        end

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

        if complex? do
          "_dfm_cdiv(#{c_ref.(l)}, #{c_ref.(r)})"
        else
          wrap_out.("((#{c_ref.(l)}) / (#{c_ref.(r)}))")
        end

      :pow ->
        [l, r] = node.args
        lv = c_ref.(l)

        expr =
          case Map.fetch!(all_nodes, r) do
            %{op: :constant, value: v} when v == 2 or v == 2.0 ->
              "((#{lv}) * (#{lv}))"

            %{op: :constant, value: v} when v == 3 or v == 3.0 ->
              "((#{lv}) * (#{lv}) * (#{lv}))"

            _ when complex? ->
              "_dfm_cpow(#{lv}, #{c_ref.(r)})"

            _ ->
              if Types.float_type?(node.type) do
                "_dfm_pow(#{lv}, #{c_ref.(r)})"
              else
                "((#{lv}) ** (#{c_ref.(r)}))"
              end
          end

        wrap_out.(expr)

      :atan2 ->
        [l, r] = node.args

        # Workaround for Mojo <= 1.3.0 calling 32/64-bit libm with 16-bit args:
        # https://github.com/modular/modular/issues/7115
        if ct in [{:f, 16}, {:bf, 16}] do
          "atan2((#{c_ref.(l)}).cast[DType.float32](), (#{c_ref.(r)}).cast[DType.float32]()).cast[#{dtype}]()"
        else
          wrap_out.("atan2(#{c_ref.(l)}, #{c_ref.(r)})")
        end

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
          node.type == {:f, 64} ->
            wrap_out.("_dfm_frem_f64(#{c_ref.(l)}, #{c_ref.(r)})")

          Types.float_type?(node.type) ->
            wrap_out.("_dfm_frem_f32(#{c_ref.(l)}, #{c_ref.(r)})")

          Types.signed_int_type?(node.type) ->
            "_dfm_srem(#{ref_fn.(l)}, #{ref_fn.(r)})"

          true ->
            "_dfm_urem(#{ref_fn.(l)}, #{ref_fn.(r)})"
        end

      :quotient ->
        [l, r] = node.args

        if Types.signed_int_type?(node.type) do
          "_dfm_sdiv(#{ref_fn.(l)}, #{ref_fn.(r)})"
        else
          "_dfm_udiv(#{ref_fn.(l)}, #{ref_fn.(r)})"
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
        lt = Map.fetch!(all_nodes, l).type

        if Types.complex_type?(lt) do
          lv = ref_fn.(l)
          rv = ref_fn.(r)
          "(UInt8(1) if ((#{lv}).re == (#{rv}).re and (#{lv}).im == (#{rv}).im) else UInt8(0))"
        else
          "(#{c_ref.(l)}).eq(#{c_ref.(r)}).cast[DType.uint8]()"
        end

      :not_equal ->
        [l, r] = node.args
        lt = Map.fetch!(all_nodes, l).type

        if Types.complex_type?(lt) do
          lv = ref_fn.(l)
          rv = ref_fn.(r)
          "(UInt8(1) if ((#{lv}).re != (#{rv}).re or (#{lv}).im != (#{rv}).im) else UInt8(0))"
        else
          "(~((#{c_ref.(l)}).eq(#{c_ref.(r)}))).cast[DType.uint8]()"
        end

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
        emit_logical_binop(:and, l, r, all_nodes, width, c_ref)

      :logical_or ->
        [l, r] = node.args
        emit_logical_binop(:or, l, r, all_nodes, width, c_ref)

      :logical_xor ->
        [l, r] = node.args
        emit_logical_binop(:xor, l, r, all_nodes, width, c_ref)

      :select ->
        [p, t, f] = node.args
        pt = Map.fetch!(all_nodes, p).type

        cond do
          complex? ->
            "(#{ref_fn.(t)} if #{nonzero_bool_expr(c_ref.(p), pt)} else #{ref_fn.(f)})"

          Types.complex_type?(pt) ->
            wrap_out.("(#{c_ref.(t)} if #{nonzero_bool_expr(c_ref.(p), pt)} else #{c_ref.(f)})")

          true ->
            zp = lit(0, Types.compute_type(pt), width)
            wrap_out.("(#{c_ref.(p)}).ne(#{zp}).select(#{c_ref.(t)}, #{c_ref.(f)})")
        end

      :clip ->
        [x, lo, hi] = node.args

        if Types.float_type?(node.type) do
          wrap_out.("_dfm_fmin(_dfm_fmax(#{c_ref.(x)}, #{c_ref.(lo)}), #{c_ref.(hi)})")
        else
          wrap_out.("min(max(#{c_ref.(x)}, #{c_ref.(lo)}), #{c_ref.(hi)})")
        end

      other ->
        raise ArgumentError, "unsupported fused op in Mojo codegen: #{inspect(other)} (#{scalar})"
    end
  end

  defp nonzero_bool_expr(expr, {:c, _} = type) do
    z = Types.format_literal(0.0, Types.complex_component_type(type))
    "((#{expr}).re != #{z} or (#{expr}).im != #{z})"
  end

  defp nonzero_bool_expr(expr, type) do
    z = Types.format_literal(0, Types.compute_type(type))
    "((#{expr}) != #{z})"
  end

  defp emit_logical_binop(op, l, r, all_nodes, width, c_ref) do
    lt = Map.fetch!(all_nodes, l).type
    rt = Map.fetch!(all_nodes, r).type

    if Types.complex_type?(lt) or Types.complex_type?(rt) do
      lb = nonzero_bool_expr(c_ref.(l), lt)
      rb = nonzero_bool_expr(c_ref.(r), rt)

      cond_expr =
        case op do
          :and -> "(#{lb} and #{rb})"
          :or -> "(#{lb} or #{rb})"
          :xor -> "(#{lb} != #{rb})"
        end

      "(UInt8(1) if #{cond_expr} else UInt8(0))"
    else
      zl = lit(0, Types.compute_type(lt), width)
      zr = lit(0, Types.compute_type(rt), width)

      sym =
        case op do
          :and -> "&"
          :or -> "|"
          :xor -> "^"
        end

      "(((#{c_ref.(l)}).ne(#{zl})) #{sym} ((#{c_ref.(r)}).ne(#{zr}))).cast[DType.uint8]()"
    end
  end

  @doc """
  Returns true when broadcasting `src_shape` into `out_shape` along `axes` is a contiguous
  row-major identity (same total element count and all non-unit axes mapped in strictly
  ascending order without permutation).
  """
  @spec contiguous_identity_broadcast?(tuple(), tuple(), [non_neg_integer()]) :: boolean()
  def contiguous_identity_broadcast?(src_shape, out_shape, axes) do
    if Types.shape_size(src_shape) == Types.shape_size(out_shape) do
      src_dims = Tuple.to_list(src_shape)
      out_dims = Tuple.to_list(out_shape)

      non_unit_axes =
        src_dims
        |> Enum.zip(axes)
        |> Enum.flat_map(fn {d, ax} ->
          if SymDim.static_eq?(d, 1) do
            []
          else
            [{d, ax}]
          end
        end)

      {ok?, _prev} =
        Enum.reduce(non_unit_axes, {true, -1}, fn {d, ax}, {acc, prev} ->
          out_d = Enum.at(out_dims, ax)
          {acc and ax > prev and out_d == d, ax}
        end)

      ok?
    else
      false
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
              "(#{coord}) * #{BufferPlan.to_mojo_int(src_stride)}"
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

    if SymDim.static_eq?(dim, 1) do
      "0"
    else
      shifted =
        cond do
          SymDim.static_eq?(stride, 1) ->
            idx_var

          SymDim.static_int?(stride) and stride > 0 and Bitwise.band(stride, stride - 1) == 0 ->
            sh = trunc(:math.log2(stride))
            "(#{idx_var} >> #{sh})"

          true ->
            "(#{idx_var} // #{BufferPlan.to_mojo_int(stride)})"
        end

      if ax == 0 or Enum.all?(Enum.take(dims, ax), &SymDim.static_eq?(&1, 1)) do
        shifted
      else
        if SymDim.static_int?(dim) and dim > 0 and Bitwise.band(dim, dim - 1) == 0 do
          "(#{shifted} & #{dim - 1})"
        else
          "(#{shifted} % #{BufferPlan.to_mojo_int(dim)})"
        end
      end
    end
  end

  defp emit_sym_constant({:poly, expr}, {:c, _} = type, _width) do
    comp = Types.complex_component_type(type)

    "#{Types.mojo_scalar(type)}(#{Types.mojo_scalar(comp)}(#{BufferPlan.to_mojo_int(expr)}), #{Types.format_literal(0.0, comp)})"
  end

  defp emit_sym_constant({:poly, expr}, type, width) do
    ct = Types.compute_type(type)
    scalar = Types.from_compute("#{Types.mojo_scalar(ct)}(#{BufferPlan.to_mojo_int(expr)})", type)
    if width, do: "SIMD[#{Types.mojo_dtype(type)}, #{width}](#{scalar})", else: scalar
  end

  defp emit_sym_constant({:inv, num, den_sym}, {:c, _} = type, _width) do
    comp = Types.complex_component_type(type)
    num_lit = Types.format_literal(num, comp)
    den_expr = "#{Types.mojo_scalar(comp)}(#{BufferPlan.to_mojo_int(den_sym)})"
    "#{Types.mojo_scalar(type)}((#{num_lit} / #{den_expr}), #{Types.format_literal(0.0, comp)})"
  end

  defp emit_sym_constant({:inv, num, den_sym}, type, width) do
    ct = Types.compute_type(type)
    num_lit = Types.format_literal(num, ct)
    den_expr = "#{Types.mojo_scalar(ct)}(#{BufferPlan.to_mojo_int(den_sym)})"
    scalar = Types.from_compute("(#{num_lit} / #{den_expr})", type)
    if width, do: "SIMD[#{Types.mojo_dtype(type)}, #{width}](#{scalar})", else: scalar
  end

  defp emit_iota(shape, nil, {:c, _} = type, idx_var) do
    _ = shape
    comp = Types.complex_component_type(type)

    "#{Types.mojo_scalar(type)}(#{Types.mojo_scalar(comp)}(#{idx_var}), #{Types.format_literal(0.0, comp)})"
  end

  defp emit_iota(shape, nil, type, idx_var) do
    _ = shape
    ct = Types.compute_type(type)
    Types.from_compute("#{Types.mojo_scalar(ct)}(#{idx_var})", type)
  end

  defp emit_iota(shape, axis, {:c, _} = type, idx_var) do
    dims = Tuple.to_list(shape)
    strides = Types.row_major_strides(shape)
    coord = coord_expr(idx_var, axis, dims, strides)
    comp = Types.complex_component_type(type)

    "#{Types.mojo_scalar(type)}(#{Types.mojo_scalar(comp)}(#{coord}), #{Types.format_literal(0.0, comp)})"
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
  Emits a clamped Int index expression in `[0, max_expr]` that handles `u64` values >= 2^63
  without signed 64-bit wraparound.
  """
  @spec emit_clamped_index(String.t(), Types.nx_type(), String.t()) :: String.t()
  def emit_clamped_index(val_expr, {:u, 64}, max_expr) do
    "Int(min(#{val_expr}, UInt64(#{max_expr})))"
  end

  def emit_clamped_index(val_expr, _type, max_expr) do
    "min(max(Int(#{val_expr}), 0), #{max_expr})"
  end

  @doc """
  Emits bounds-checked Int index lines for scatter ops (`indexed_add` / `indexed_put`) where
  out-of-range indices (including `u64` >= 2^63) are skipped rather than clamped.
  """
  @spec emit_scatter_index_guard(String.t(), Types.nx_type(), String.t(), String.t(), String.t()) ::
          {String.t(), String.t()}
  def emit_scatter_index_guard(val_expr, {:u, 64}, bound_expr, var_name, indent) do
    raw_var = "#{var_name}_u64"

    {"var #{raw_var} = #{val_expr}\n#{indent}var #{var_name} = Int(#{raw_var})",
     "#{raw_var} >= UInt64(#{bound_expr})"}
  end

  def emit_scatter_index_guard(val_expr, _type, bound_expr, var_name, _indent) do
    {"var #{var_name} = Int(#{val_expr})", "#{var_name} < 0 or #{var_name} >= #{bound_expr}"}
  end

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
    stride_s = "(#{BufferPlan.to_mojo_int(axis_stride)})"
    len_s = BufferPlan.to_mojo_int(axis_len)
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
