defmodule DarkFlameMaster.Codegen.CPU do
  @moduledoc false

  alias DarkFlameMaster.{BufferPlan, Graph, SymDim, Toolchain, Types}
  alias DarkFlameMaster.Codegen.CPU.{LibLinalg, LibQuant, Workspace}
  alias DarkFlameMaster.Codegen.Ops
  alias DarkFlameMaster.Graph.StageSpec

  import DarkFlameMaster.Codegen.CPU.Conv
  import DarkFlameMaster.Codegen.CPU.Dedup
  import DarkFlameMaster.Codegen.CPU.Emit
  import DarkFlameMaster.Codegen.CPU.FusedNN
  import DarkFlameMaster.Codegen.CPU.Indexing
  import DarkFlameMaster.Codegen.CPU.LibCore
  import DarkFlameMaster.Codegen.CPU.Linalg
  import DarkFlameMaster.Codegen.CPU.MatMul
  import DarkFlameMaster.Codegen.CPU.Reduce

  import DarkFlameMaster.Codegen.CPU.Workspace,
    only: [emit_cpu_workspace_alloc: 4, emit_cpu_workspace_slices: 2, emit_cpu_ws_ptr_binding: 4]

  @doc false
  @spec standalone_gemm?(keyword()) :: boolean()
  def standalone_gemm?(opts \\ []) when is_list(opts) do
    case Keyword.fetch(opts, :standalone_gemm) do
      {:ok, true} -> true
      {:ok, false} -> false
      _ -> Toolchain.target_arch_for_opts(opts) == :riscv64 or Toolchain.cross_target?(opts)
    end
  end

  @spec generate(Graph.t(), keyword()) :: String.t()
  def generate(%Graph{} = graph, opts \\ []) do
    standalone_gemm? = standalone_gemm?(opts)
    math_imports = Ops.required_math_imports(graph)

    math_imports =
      if uses_flash_attention?(graph), do: Enum.uniq(["exp2" | math_imports]), else: math_imports

    bit_imports = Ops.required_bit_imports(graph)
    complex_imports = Ops.required_complex_imports(graph)
    uses_bitcast? = Ops.uses_bitcast?(graph)
    helper_defs = Ops.helper_definitions(graph)
    needs_vectorize? = needs_vectorize?(graph)
    uses_matmul? = not standalone_gemm? and uses_linalg_matmul?(graph)
    uses_fused_matmul? = uses_fused_matmul?(graph)
    uses_bmm? = not standalone_gemm? and uses_linalg_bmm?(graph)
    uses_tile_tensor? = uses_matmul? or uses_bmm?

    chk_prefix = pick_chk_prefix(graph)

    {compiler_body_code, body_code} =
      if graph.parallel_range_eligible? do
        code = emit_parallel_range_body(graph)
        {code, code}
      else
        emit_multistage_body(graph, opts, chk_prefix)
      end

    compiler_scan_body = Regex.replace(~r/^[ \t]*#[^\n]*/m, compiler_body_code, "")

    uses_cast_helpers? =
      Regex.match?(
        ~r/(?<![A-Za-z0-9_])_dfm_cpu_cast_(?:pair_to_f32|from_f32|to_f32_serial|from_f32_serial)\[/,
        compiler_scan_body
      )

    cast_helpers = if uses_cast_helpers?, do: emit_cpu_f16_cast_helpers(), else: ""

    tr3d_helper =
      if Regex.match?(~r/(?<![A-Za-z0-9_])_dfm_cpu_transpose_3d\[/, compiler_scan_body),
        do: emit_cpu_transpose_3d_helper(),
        else: ""

    bfmmla_helper =
      if Regex.match?(~r/(?<![A-Za-z0-9_])_dfm_cpu_bf16_mmla_matmul\[/, compiler_scan_body),
        do: LibLinalg.emit_cpu_bf16_mmla_helper(),
        else: ""

    standalone_gemm_helper =
      if Regex.match?(
           ~r/(?<![A-Za-z0-9_])_dfm_cpu_standalone_(?:gemm|bmm)\[/,
           compiler_scan_body
         ),
         do: emit_cpu_standalone_gemm_helper(),
         else: ""

    quant_helpers = emit_cpu_quant_helpers(graph)
    fa_helper = if uses_flash_attention?(graph), do: emit_cpu_flash_attention_helper(), else: ""
    fft_helpers = if uses_fft?(graph), do: LibLinalg.emit_cpu_fft_helpers(), else: ""
    linalg_helpers = emit_cpu_linalg_helpers(graph)

    cumscan_helper =
      if Regex.match?(~r/(?<![A-Za-z0-9_])_dfm_cpu_cumulative_scan\[/, compiler_scan_body),
        do: emit_cpu_cumulative_scan_helper(),
        else: ""

    compiler_helpers_code =
      cast_helpers <>
        "\n" <>
        tr3d_helper <>
        "\n" <>
        bfmmla_helper <>
        "\n" <>
        standalone_gemm_helper <>
        "\n" <>
        quant_helpers <>
        "\n" <>
        fa_helper <>
        "\n" <>
        cumscan_helper <>
        "\n" <>
        fft_helpers <>
        "\n" <>
        linalg_helpers

    all_cpu_code = compiler_helpers_code <> "\n" <> body_code

    uses_par_copy? = String.contains?(all_cpu_code, "_dfm_cpu_par_copy(")
    par_copy_helper = if uses_par_copy?, do: emit_cpu_par_copy_helper(), else: ""
    all_cpu_code = par_copy_helper <> "\n" <> all_cpu_code

    uses_par_range? = String.contains?(all_cpu_code, "_dfm_cpu_par_range(")
    par_helper = if uses_par_range?, do: emit_cpu_par_range_helper(), else: ""
    all_cpu_code = par_helper <> "\n" <> all_cpu_code

    uses_cpu_buf? =
      String.contains?(compiler_helpers_code, "_DfmCpuBuf[") or
        Regex.match?(~r/(?<![A-Za-z0-9_])_DfmCpuBuf\[/, compiler_scan_body)

    uses_cpu_chk? = String.contains?(compiler_scan_body, chk_prefix)

    buf_helper =
      cond do
        uses_cpu_buf? and uses_cpu_chk? ->
          emit_cpu_buf_helper() <> "\n\n" <> emit_cpu_checked_math_helpers(chk_prefix)

        uses_cpu_buf? ->
          emit_cpu_buf_helper()

        true ->
          ""
      end

    all_cpu_code = buf_helper <> "\n" <> all_cpu_code

    needs_cpu_ctx? = needs_cpu_ctx?(graph, opts)

    uses_coord? =
      uses_fused_matmul? or
        Regex.match?(~r/(?<![A-Za-z0-9_])Coord\(/, compiler_helpers_code) or
        Regex.match?(~r/(?<![A-Za-z0-9_])Coord\(/, compiler_scan_body) or
        (uses_tile_tensor? and Regex.match?(~r/(?<![A-Za-z0-9_])Coord\(/, all_cpu_code))

    uses_idx? = String.contains?(all_cpu_code, "Idx[")

    uses_atomic? =
      String.contains?(all_cpu_code, "Atomic[") or String.contains?(all_cpu_code, "Atomic.")

    uses_llvm_intrinsic? = String.contains?(all_cpu_code, "llvm_intrinsic[")
    uses_size_of? = String.contains?(all_cpu_code, "size_of[")
    uses_bitcast? = uses_bitcast? or Regex.match?(~r/(?<!_)\bbitcast\[/, all_cpu_code)
    uses_stack_alloc? = String.contains?(all_cpu_code, "stack_allocation[")
    uses_ext_call? = String.contains?(all_cpu_code, "external_call[")

    uses_compilation_target? =
      needs_cpu_ctx? or String.contains?(all_cpu_code, "CompilationTarget.")

    needs_vectorize? = needs_vectorize? or String.contains?(all_cpu_code, "vectorize[")
    needs_simd_width? = needs_vectorize? or String.contains?(all_cpu_code, "simd_width_of[")

    layout_import =
      cond do
        uses_tile_tensor? and uses_coord? and uses_idx? ->
          "from layout import TileTensor, row_major, Coord, Idx"

        uses_tile_tensor? and uses_coord? ->
          "from layout import TileTensor, row_major, Coord"

        uses_tile_tensor? ->
          "from layout import TileTensor, row_major"

        uses_coord? ->
          "from layout import Coord"

        true ->
          nil
      end

    custom_imports =
      Graph.all_stages(graph)
      |> Enum.flat_map(fn
        {:custom_kernel, %{spec: spec}} -> spec.imports
        _ -> []
      end)

    uses_alloc? = String.contains?(all_cpu_code, "alloc(Layout[")

    ffi_imports =
      ["c_int", if(uses_ext_call?, do: "external_call")]
      |> Enum.reject(&is_nil/1)
      |> Enum.join(", ")

    memory_imports =
      [
        if(uses_alloc?, do: "alloc"),
        if(uses_alloc?, do: "Layout"),
        if(uses_stack_alloc?, do: "stack_allocation"),
        if(uses_bitcast?, do: "bitcast")
      ]
      |> Enum.reject(&is_nil/1)
      |> Enum.join(", ")

    imports =
      Ops.merge_mojo_imports(
        [
          "from std.ffi import #{ffi_imports}",
          if(needs_cpu_ctx?, do: "from max.gpu.host import DeviceContext"),
          if(memory_imports != "", do: "from std.memory import #{memory_imports}"),
          if(uses_atomic?, do: "from std.atomic import Atomic"),
          if(uses_compilation_target?, do: "from std.sys import CompilationTarget"),
          if(uses_llvm_intrinsic?, do: "from std.sys import llvm_intrinsic"),
          if(uses_size_of?, do: "from std.sys import size_of"),
          if(needs_cpu_ctx?, do: "from std.sys.info import _current_target"),
          if(needs_simd_width?, do: "from std.sys.info import simd_width_of"),
          if(needs_vectorize?, do: "from std.algorithm import vectorize"),
          layout_import,
          if(uses_matmul?, do: "from linalg.matmul import matmul"),
          if(uses_bmm?, do: "from linalg.bmm import batched_matmul"),
          if(bit_imports != [], do: "from std.bit import #{Enum.join(bit_imports, ", ")}"),
          if(complex_imports != [],
            do: "from std.complex import #{Enum.join(complex_imports, ", ")}"
          ),
          if(math_imports != [], do: "from std.math import #{Enum.join(math_imports, ", ")}")
        ] ++ custom_imports
      )

    cpu_ctx_alias =
      if needs_cpu_ctx? do
        "comptime _DfmCpuCtx = DeviceContext[CompilationTarget[_mlir_value=_current_target()]()]"
      else
        ""
      end

    [
      imports,
      cpu_ctx_alias,
      buf_helper,
      par_helper,
      par_copy_helper,
      helper_defs,
      cast_helpers,
      tr3d_helper,
      bfmmla_helper,
      standalone_gemm_helper,
      quant_helpers,
      fa_helper,
      cumscan_helper,
      fft_helpers,
      linalg_helpers,
      body_code
    ]
    |> Enum.reject(&(&1 == ""))
    |> Enum.join("\n\n")
  end

  defp needs_vectorize?(graph) do
    Enum.any?(Graph.all_stages(graph), fn
      {:fused_elem, st} ->
        st.simd?

      {:split_elem, st} ->
        st.simd?

      {:dot, st} ->
        not SymDim.static_eq?(st.size, 0) and
          classify_float_dot(st) == :general and
          (simple_gemm?(st) or batched_gemm?(st))

      _ ->
        false
    end)
  end

  @doc """
  Returns true when the compiled CPU module requires a persistent `DeviceContext(api="cpu")`
  handle (used by `linalg.matmul` and `linalg.bmm.batched_matmul`).
  """
  @spec needs_cpu_ctx?(Graph.t(), keyword()) :: boolean()
  def needs_cpu_ctx?(%Graph{} = graph, opts \\ []) do
    if standalone_gemm?(opts) do
      false
    else
      uses_linalg_matmul?(graph) or uses_linalg_bmm?(graph)
    end
  end

  defp uses_flash_attention?(graph) do
    Enum.any?(Graph.all_stages(graph), &match?({:flash_attention, _}, &1))
  end

  @doc false
  @spec workspace_layout(Graph.t(), String.t()) :: map()
  defdelegate workspace_layout(graph, chk_prefix \\ "_dfm_ws_chk_"), to: Workspace

  defp uses_linalg_matmul?(graph) do
    Enum.any?(Graph.all_stages(graph), fn
      {:dot, st} ->
        if SymDim.static_eq?(st.size, 0) do
          false
        else
          case classify_float_dot(st) do
            {:gemm_2d, plan} ->
              not SymDim.static_eq?(plan.k, 0)

            {:gemm_batched, plan} ->
              not SymDim.static_eq?(plan.k, 0) and st.type in [{:f, 16}, {:bf, 16}]

            :general ->
              false
          end
        end

      {:dot_fused, st} ->
        {m, k} = st.dot.lhs_shape
        transpose_b? = st.dot.c2 == [1]
        n = if transpose_b?, do: elem(st.dot.rhs_shape, 0), else: elem(st.dot.rhs_shape, 1)
        not (SymDim.static_eq?(m, 0) or SymDim.static_eq?(n, 0) or SymDim.static_eq?(k, 0))

      {:conv, st} ->
        cpu_conv_uses_matmul?(st)

      _ ->
        false
    end)
  end

  defp uses_fused_matmul?(graph) do
    Enum.any?(Graph.all_stages(graph), fn
      {:dot_fused, _} -> true
      _ -> false
    end)
  end

  defp uses_linalg_bmm?(graph) do
    Enum.any?(Graph.all_stages(graph), fn
      {:dot, st} ->
        if SymDim.static_eq?(st.size, 0) do
          false
        else
          case classify_float_dot(st) do
            {:gemm_batched, plan} -> not SymDim.static_eq?(plan.k, 0)
            _ -> false
          end
        end

      _ ->
        false
    end)
  end

  defp uses_fft?(graph) do
    Enum.any?(Graph.all_stages(graph), &match?({:fft, _}, &1))
  end

  ## Single-stage parallel range fast path (multi-core pthread fan-out + per-core SIMD)

  defp emit_parallel_range_body(graph) do
    [{:fused_elem, st}] = graph.stages
    [out] = graph.outputs
    out_scalar = Types.mojo_scalar(st.type)

    input_bindings =
      Enum.map_join(graph.inputs, "\n", fn inp ->
        sc = Types.mojo_scalar(inp.type)

        "    var b_#{inp.node_id} = Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(inputs[unsafe_offset=#{inp.slot}]))"
      end)

    out_binding =
      "    var b_#{out.node_id} = Pointer[#{out_scalar}, MutAnyOrigin](unsafe_from_address=Int(outputs[unsafe_offset=#{out.slot}]))"

    body =
      if st.simd? do
        emit_fused_simd_range(st, graph.nodes, Types.mojo_dtype(st.type), "start_idx", "end_idx")
      else
        emit_fused_scalar_range(st, graph.nodes, "start_idx", "end_idx")
      end

    max_dims = length(graph.dynamic_dims)

    range_dim_header =
      case body |> Ops.used_dim_indices() |> Enum.filter(&(&1 < max_dims)) do
        [] ->
          "    _ = dims_ptr\n    _ = num_dims"

        idxs ->
          "    _ = num_dims\n" <>
            Enum.map_join(idxs, "\n", fn i ->
              "    var _dim_#{i} = dims_ptr[unsafe_offset=#{i}]"
            end)
      end

    size_expr = BufferPlan.to_mojo_int(st.size)

    entry_dim_header =
      case size_expr |> Ops.used_dim_indices() |> Enum.filter(&(&1 < max_dims)) do
        [] ->
          ""

        idxs ->
          Enum.map_join(idxs, "\n", fn i ->
            "    var _dim_#{i} = dims_ptr[unsafe_offset=#{i}]"
          end) <> "\n"
      end

    """
    @__allow_legacy_any_origin_fields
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

  defp emit_multistage_body(graph, opts, chk_prefix) do
    standalone_gemm? = standalone_gemm?(opts)
    poison_ws? = Keyword.get(opts, :__poison_cpu_workspace__, false)

    ws_plan = workspace_layout(graph, chk_prefix)
    alias_map = ws_plan.alias_map

    buf_map =
      graph
      |> build_buffer_map()
      |> Map.put(:__ws_plan__, ws_plan)
      |> Map.put(:__alias_map__, alias_map)
      |> Map.put(:__poison_ws__, poison_ws?)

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

    needs_ws? = map_size(ws_plan.temp_offsets) > 0 or map_size(ws_plan.wswap_offsets) > 0

    temp_allocs =
      emit_cpu_workspace_alloc(ws_plan, graph.temp_buffers, needs_ws?, poison_ws?)

    stage_tree =
      emit_stage_trees_with_poison(graph.stages, graph.nodes, buf_map, standalone_gemm?)

    {stage_blocks_list, dedup_defs} = deduplicate_cpu_stage_trees(stage_tree, graph.nodes)
    stage_blocks = Enum.join(stage_blocks_list, "\n\n")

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
                for _i in range(#{BufferPlan.to_mojo_int(out.size)}):
                    out_#{out.slot}[unsafe_offset=_i] = b_#{out.node_id}[unsafe_offset=_i]
            """
            |> String.trim_trailing()
          ]
        else
          []
        end
      end)
      |> Enum.join("\n")

    # Keep owning temp workspace alive past all stages so ASAP destruction never frees a live pointer.
    temp_keepalives = if needs_ws?, do: "    _ = _dfm_ws_buf^", else: ""

    needs_ctx? = needs_cpu_ctx?(graph, opts)

    cpu_ctx_binding =
      if needs_ctx? do
        "    var _cpu_ctx = Pointer[_DfmCpuCtx, MutAnyOrigin](unsafe_from_address=Int(cpu_ctx_addr))"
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

    joined_body = Enum.join(body_sections, "\n")

    uses_par_vars? =
      String.contains?(joined_body, "_dfm_nw") or
        String.contains?(joined_body, "_dfm_par_fn") or
        String.contains?(joined_body, "_dfm_par_ctx")

    par_bindings =
      if uses_par_vars? do
        [
          "    var _dfm_has_par = Int(dims_ptr) != 0",
          "    var _dfm_nw = max(1, Int(dims_ptr[unsafe_offset=Int(num_dims)])) if _dfm_has_par else 1",
          "    var _dfm_par_fn = Int(dims_ptr[unsafe_offset=Int(num_dims) + 1]) if _dfm_has_par else 0",
          "    var _dfm_par_ctx = Int(dims_ptr[unsafe_offset=Int(num_dims) + 2]) if _dfm_has_par else 0"
        ]
      else
        []
      end

    max_dims = length(graph.dynamic_dims)

    dim_header =
      case joined_body |> Ops.used_dim_indices() |> Enum.filter(&(&1 < max_dims)) do
        [] ->
          if uses_par_vars? do
            par_bindings
          else
            ["    _ = dims_ptr", "    _ = num_dims"]
          end

        idxs ->
          dim_vars =
            Enum.map(idxs, fn i -> "    var _dim_#{i} = dims_ptr[unsafe_offset=#{i}]" end)

          if uses_par_vars? do
            dim_vars ++ par_bindings
          else
            ["    _ = num_dims"] ++ dim_vars
          end
      end

    sections =
      ([cpu_ctx_binding] ++ dim_header ++ body_sections)
      |> Enum.join("\n")

    custom_defs =
      Graph.all_stages(graph)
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
      (not standalone_gemm? and (uses_linalg_matmul?(graph) or uses_linalg_bmm?(graph))) or
        Enum.any?(Graph.all_stages(graph), fn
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
        @__allow_legacy_any_origin_fields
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
        @__allow_legacy_any_origin_fields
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

    compiler_body =
      [dedup_defs, entry_fn]
      |> Enum.reject(&(&1 == ""))
      |> Enum.join("\n\n")

    body_code =
      [dedup_defs, custom_defs, entry_fn]
      |> Enum.reject(&(&1 == ""))
      |> Enum.join("\n\n")

    {compiler_body, body_code}
  end

  defp emit_stage_tree({:cond, st}, all_nodes, buf_map, standalone_gemm?) do
    emit_cond_tree(st, all_nodes, buf_map, standalone_gemm?)
  end

  defp emit_stage_tree({:while, st}, all_nodes, buf_map, standalone_gemm?) do
    emit_while_tree(st, all_nodes, buf_map, standalone_gemm?)
  end

  defp emit_stage_tree(stage, all_nodes, buf_map, standalone_gemm?) do
    raw = emit_stage_with_opts(stage, all_nodes, buf_map, standalone_gemm?)

    if cpu_dedup_eligible_stage?(stage) do
      case analyze_cpu_stage_dedup(raw, all_nodes) do
        {:ok, info} -> {:cand, raw, info}
        :skip -> {:raw, raw}
      end
    else
      {:raw, raw}
    end
  end

  defp emit_stage_with_opts({:conv, st}, all_nodes, _buf_map, standalone_gemm?) do
    emit_conv(st, all_nodes, standalone_gemm?)
  end

  defp emit_stage_with_opts({:dot, st}, all_nodes, _buf_map, standalone_gemm?) do
    if SymDim.static_eq?(st.size, 0) do
      "    # stage #{st.id}: empty dot"
    else
      case classify_float_dot(st) do
        {:gemm_2d, plan} ->
          emit_linalg_gemm_2d(st, plan, standalone_gemm?)

        {:gemm_batched, plan} ->
          emit_linalg_batched_gemm(st, plan, standalone_gemm?)

        :general ->
          cond do
            simple_gemm?(st) -> emit_gemm_2d(st)
            batched_gemm?(st) -> emit_batched_gemm(st)
            true -> emit_general_dot(st, all_nodes)
          end
      end
    end
  end

  defp emit_stage_with_opts({:dot_fused, st}, all_nodes, _buf_map, standalone_gemm?) do
    emit_linalg_gemm_2d_fused(st, all_nodes, standalone_gemm?)
  end

  defp emit_stage_with_opts(stage, all_nodes, buf_map, _standalone_gemm?) do
    emit_stage(stage, all_nodes, buf_map)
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
    if SymDim.static_eq?(st.size, 0) do
      "    # stage #{st.id}: empty fused elementwise"
    else
      header = "    # stage #{st.id}: fused elementwise (simd=#{st.simd?})"

      body =
        if st.simd? do
          emit_fused_simd_fixed(st, all_nodes, Types.mojo_dtype(st.type))
        else
          emit_fused_scalar_fixed(st, all_nodes)
        end

      header <> "\n" <> body
    end
  end

  defp emit_stage({:view_alias, st}, _all_nodes, _buf_map) do
    elem_off = Map.get(st, :elem_offset, 0)

    if SymDim.static_eq?(elem_off, 0) do
      "    # stage #{st.id}: zero-copy view alias -> b_#{st.src}\n    var b_#{st.out_node} = b_#{st.src}"
    else
      # CPU complex buffers are already typed Pointer[ComplexFloat32/64], so elem_off
      # indexes directly in logical tensor elements.
      ptr_off = BufferPlan.to_mojo_int(elem_off)

      "    # stage #{st.id}: zero-copy offset view alias -> b_#{st.src} + #{ptr_off}\n    var b_#{st.out_node} = b_#{st.src}.unsafe_offset(#{ptr_off})"
    end
  end

  defp emit_stage({:reduce, st}, all_nodes, _buf_map) do
    emit_reduce(st, all_nodes)
  end

  defp emit_stage({:arg_reduce, st}, _all_nodes, _buf_map) do
    emit_arg_reduce(st)
  end

  defp emit_stage({:custom_reduce, st}, _all_nodes, _buf_map) do
    emit_custom_reduce(st)
  end

  defp emit_stage({:window_reduce, st}, _all_nodes, _buf_map) do
    emit_window_reduce(st)
  end

  defp emit_stage({:custom_window_reduce, st}, _all_nodes, _buf_map) do
    emit_custom_window_reduce(st)
  end

  defp emit_stage({:window_scatter, st}, _all_nodes, _buf_map) do
    emit_window_scatter(st)
  end

  defp emit_stage({:sort, st}, _all_nodes, _buf_map) do
    emit_sort(st)
  end

  defp emit_stage({:cumulative_scan, st}, _all_nodes, _buf_map) do
    if SymDim.static_eq?(st.size, 0),
      do: "    # stage #{st.id}: empty cumulative_scan",
      else: emit_cumulative_scan(st)
  end

  defp emit_stage({:triangular_solve, st}, _all_nodes, _buf_map) do
    emit_triangular_solve(st)
  end

  defp emit_stage({:fft, st}, all_nodes, _buf_map) do
    emit_fft(st, all_nodes)
  end

  defp emit_stage({:eigh, st}, _all_nodes, _buf_map) do
    emit_eigh(st)
  end

  defp emit_stage({:svd, st}, all_nodes, _buf_map) do
    emit_svd(st, all_nodes)
  end

  defp emit_stage({:cholesky, st}, all_nodes, _buf_map) do
    emit_cholesky(st, all_nodes)
  end

  defp emit_stage({:lu, st}, all_nodes, _buf_map) do
    emit_lu(st, all_nodes)
  end

  defp emit_stage({:solve, st}, all_nodes, _buf_map) do
    emit_solve(st, all_nodes)
  end

  defp emit_stage({:determinant, st}, all_nodes, _buf_map) do
    emit_determinant(st, all_nodes)
  end

  defp emit_stage({:qr, st}, all_nodes, _buf_map) do
    emit_qr(st, all_nodes)
  end

  defp emit_stage({:quant_quantize, st}, _all_nodes, _buf_map) do
    emit_cpu_quant_quantize(st)
  end

  defp emit_stage({:quant_dequantize, st}, _all_nodes, _buf_map) do
    emit_cpu_quant_dequantize(st)
  end

  defp emit_stage({:quant_matmul, st}, _all_nodes, _buf_map) do
    emit_cpu_quant_matmul(st)
  end

  defp emit_stage({:gather_quant_matmul, st}, _all_nodes, _buf_map) do
    emit_cpu_gather_quant_matmul(st)
  end

  defp emit_stage({:rms_norm, st}, all_nodes, _buf_map) do
    emit_cpu_rms_norm(st, all_nodes)
  end

  defp emit_stage({:layer_norm, st}, all_nodes, _buf_map) do
    emit_cpu_layer_norm(st, all_nodes)
  end

  defp emit_stage({:cross_entropy_soft, st}, all_nodes, _buf_map) do
    emit_cpu_cross_entropy_soft(st, all_nodes)
  end

  defp emit_stage({:cross_entropy_idx, st}, all_nodes, _buf_map) do
    emit_cpu_cross_entropy_idx(st, all_nodes)
  end

  defp emit_stage({:rope, st}, all_nodes, _buf_map) do
    emit_cpu_rope(st, all_nodes)
  end

  defp emit_stage({:split_elem, st}, all_nodes, _buf_map) do
    emit_cpu_split_elem(st, all_nodes)
  end

  defp emit_stage({:softmax, st}, all_nodes, _buf_map) do
    emit_cpu_softmax(st, all_nodes)
  end

  defp emit_stage({:flash_attention, st}, _all_nodes, _buf_map) do
    emit_cpu_flash_attention(st)
  end

  defp emit_stage({:transpose, st}, all_nodes, _buf_map) do
    emit_transpose(st, all_nodes)
  end

  defp emit_stage({:slice, st}, _all_nodes, _buf_map) do
    emit_slice(st)
  end

  defp emit_stage({:put_slice, st}, _all_nodes, _buf_map) do
    emit_put_slice(st)
  end

  defp emit_stage({:reverse, st}, _all_nodes, _buf_map) do
    emit_reverse(st)
  end

  defp emit_stage({:pad, st}, _all_nodes, _buf_map) do
    emit_pad(st)
  end

  defp emit_stage({:gather, st}, _all_nodes, _buf_map) do
    emit_gather(st)
  end

  defp emit_stage({:indexed_scatter, st}, _all_nodes, _buf_map) do
    emit_indexed_scatter(st)
  end

  defp emit_stage({:concatenate, st}, _all_nodes, _buf_map) do
    emit_concatenate(st)
  end

  defp emit_stage({:custom_kernel, st}, all_nodes, buf_map) do
    kname = "_dfm_custom_cpu_#{st.id}_#{st.spec.cpu_symbol}"
    scalar_args = Enum.map(Map.get(st, :scalar_inputs, []), &"b_#{&1}[unsafe_offset=0]")
    dyn_args = Enum.map(st.spec.dynamic_args, &BufferPlan.to_mojo_i64/1)

    call_args =
      Enum.join(Enum.map(st.inputs ++ st.outputs, &"b_#{&1}") ++ scalar_args ++ dyn_args, ", ")

    ws_plan = Map.get(buf_map, :__ws_plan__)
    explicit_zeros = Map.get(st.spec, :zero_outputs, [])

    # On CPU, workspace temp slots are never aliased to inputs via buffer donation, so
    # every temp output slot must be zeroed regardless of :in_place donation eligibility.
    default_temp_zeros =
      st.outputs
      |> Enum.with_index()
      |> Enum.flat_map(fn {oid, out_idx} ->
        if ws_plan != nil and Map.has_key?(ws_plan.temp_offsets, oid) do
          [out_idx]
        else
          []
        end
      end)

    zero_indices = Enum.uniq(explicit_zeros ++ default_temp_zeros)

    zero_stmts =
      zero_indices
      |> Enum.flat_map(fn out_idx ->
        oid = Enum.at(st.outputs, out_idx)
        out_node = Map.fetch!(all_nodes, oid)
        nbytes = Types.byte_size(out_node.shape, out_node.type)

        cond do
          SymDim.static_eq?(nbytes, 0) ->
            []

          SymDim.static_gt?(nbytes, 0) ->
            [
              "    _ = external_call[\"memset\", Pointer[UInt8, MutAnyOrigin]](b_#{oid}.unsafe_bitcast[UInt8](), c_int(0), #{BufferPlan.to_mojo_int(nbytes)})"
            ]

          true ->
            [
              "    if #{BufferPlan.to_mojo_int(nbytes)} > 0:\n        _ = external_call[\"memset\", Pointer[UInt8, MutAnyOrigin]](b_#{oid}.unsafe_bitcast[UInt8](), c_int(0), #{BufferPlan.to_mojo_int(nbytes)})"
            ]
        end
      end)

    label =
      (st.spec.name || st.spec.cpu_symbol)
      |> String.replace(~r/[\x00-\x1f\x7f]+/, " ")
      |> String.trim()

    (["    # stage #{st.id}: custom Mojo CPU kernel (#{label})"] ++
       zero_stmts ++ ["    #{kname}(#{call_args})"])
    |> Enum.join("\n")
  end

  ## Fused Elementwise (SIMD & Scalar)

  defp emit_fused_simd_range(st, all_nodes, _out_dtype, _start_var, _end_var) do
    {stmts, _out_var} = emit_fused_body_stmts(st, all_nodes, "width", "idx", "        ")
    simd_dtype = Types.mojo_dtype(Types.compute_type(st.type))

    stores =
      st
      |> Map.get(:out_nodes, [st.out_node])
      |> Enum.map_join("\n", fn oid ->
        "        b_#{oid}.unsafe_store[width=width](idx, v_#{oid})"
      end)

    """
        comptime nelts_#{st.id} = simd_width_of[#{simd_dtype}]()
        var count_#{st.id} = e - s
        def _stage_#{st.id}[width: Int](_off: Int) {imm}:
            var idx = s + _off
    #{stmts}
    #{stores}
        vectorize[nelts_#{st.id}](count_#{st.id}, _stage_#{st.id})
    """
    |> String.trim_trailing()
  end

  defp emit_fused_scalar_range(st, all_nodes, _start_var, _end_var) do
    {stmts, _out_var} = emit_fused_body_stmts(st, all_nodes, nil, "idx", "        ")

    stores =
      st
      |> Map.get(:out_nodes, [st.out_node])
      |> Enum.map_join("\n", fn oid ->
        "        b_#{oid}[unsafe_offset=idx] = v_#{oid}"
      end)

    """
        for idx in range(s, e):
    #{stmts}
    #{stores}
    """
    |> String.trim_trailing()
  end

  defp emit_fused_simd_fixed(st, all_nodes, _out_dtype) do
    size_e = BufferPlan.to_mojo_int(st.size)
    simd_dtype = Types.mojo_dtype(Types.compute_type(st.type))

    if SymDim.static_int?(st.size) and st.size < 32_768 do
      {stmts_s, _} = emit_fused_body_stmts(st, all_nodes, "width", "idx", "        ")

      stores_s =
        st
        |> Map.get(:out_nodes, [st.out_node])
        |> Enum.map_join("\n", fn oid ->
          "        b_#{oid}.unsafe_store[width=width](idx, v_#{oid})"
        end)

      """
          comptime nelts_#{st.id} = simd_width_of[#{simd_dtype}]()
          def _stage_#{st.id}[width: Int](idx: Int) {imm}:
      #{stmts_s}
      #{stores_s}
          if #{size_e} > 0:
              vectorize[nelts_#{st.id}](#{size_e}, _stage_#{st.id})
      """
      |> String.trim_trailing()
    else
      {stmts_p, _} = emit_fused_body_stmts(st, all_nodes, "width", "idx", "    ")

      stores_p =
        st
        |> Map.get(:out_nodes, [st.out_node])
        |> Enum.map_join("\n", fn oid ->
          "    b_#{oid}.unsafe_store[width=width](idx, v_#{oid})"
        end)

      par_body =
        """
        comptime nelts_#{st.id} = simd_width_of[#{simd_dtype}]()
        def _stage_#{st.id}[width: Int](_off: Int) {imm}:
            var idx = _rs + _off
        #{stmts_p}
        #{stores_p}
        vectorize[nelts_#{st.id}](_re - _rs, _stage_#{st.id})
        """
        |> String.trim_trailing()

      par_block =
        emit_inline_par_dispatch(
          "fe_#{st.id}",
          all_nodes,
          [],
          par_body,
          "_fsz_#{st.id}",
          "max(4096, _fsz_#{st.id} // (_nw_fe_#{st.id} * 8))",
          "min(_dfm_nw, max(1, _fsz_#{st.id} // 4096))",
          "_fsz_#{st.id} >= 32768",
          "        "
        )

      """
          var _fsz_#{st.id} = #{size_e}
          if _fsz_#{st.id} > 0:
      #{par_block}
      """
      |> String.trim_trailing()
    end
  end

  defp emit_fused_scalar_fixed(st, all_nodes) do
    size_e = BufferPlan.to_mojo_int(st.size)

    if SymDim.static_int?(st.size) and st.size < 32_768 do
      {stmts, _out_var} = emit_fused_body_stmts(st, all_nodes, nil, "idx", "        ")

      stores =
        st
        |> Map.get(:out_nodes, [st.out_node])
        |> Enum.map_join("\n", fn oid ->
          "        b_#{oid}[unsafe_offset=idx] = v_#{oid}"
        end)

      """
          for idx in range(#{size_e}):
      #{stmts}
      #{stores}
      """
      |> String.trim_trailing()
    else
      {stmts_p, _out_var} = emit_fused_body_stmts(st, all_nodes, nil, "idx", "    ")

      stores_p =
        st
        |> Map.get(:out_nodes, [st.out_node])
        |> Enum.map_join("\n", fn oid ->
          "    b_#{oid}[unsafe_offset=idx] = v_#{oid}"
        end)

      par_body =
        """
        for idx in range(_rs, _re):
        #{stmts_p}
        #{stores_p}
        """
        |> String.trim_trailing()

      par_block =
        emit_inline_par_dispatch(
          "fes_#{st.id}",
          all_nodes,
          [],
          par_body,
          "_fsz_#{st.id}",
          "max(4096, _fsz_#{st.id} // (_nw_fes_#{st.id} * 8))",
          "min(_dfm_nw, max(1, _fsz_#{st.id} // 4096))",
          "_fsz_#{st.id} >= 32768",
          "        "
        )

      """
          var _fsz_#{st.id} = #{size_e}
          if _fsz_#{st.id} > 0:
      #{par_block}
      """
      |> String.trim_trailing()
    end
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

  ## Control Flow (:cond and :while)

  defp emit_cond_tree(st, all_nodes, buf_map, standalone_gemm?) do
    header = {:raw, "    # stage #{st.id}: cond (#{length(st.clauses)} clause(s))"}

    body =
      emit_cond_chain_tree(
        st.id,
        st.clauses,
        st.else_sub,
        st.outputs,
        all_nodes,
        buf_map,
        0,
        standalone_gemm?
      )

    {:join, "\n", [header, body]}
  end

  defp emit_cond_chain_tree(
         cond_id,
         [],
         else_sub,
         out_ids,
         all_nodes,
         buf_map,
         depth,
         standalone_gemm?
       ) do
    pad = String.duplicate("    ", depth)
    ws_plan = Map.fetch!(buf_map, :__ws_plan__)
    sub_plan = Map.get(ws_plan.cond_sub_plans, {:else, cond_id})

    branch_tree =
      emit_cpu_subgraph_tree(else_sub, out_ids, all_nodes, buf_map, standalone_gemm?, sub_plan)

    {:indent, pad, branch_tree}
  end

  defp emit_cond_chain_tree(
         cond_id,
         [clause | rest],
         else_sub,
         out_ids,
         all_nodes,
         buf_map,
         depth,
         standalone_gemm?
       ) do
    pad = String.duplicate("    ", depth)
    [pred_id] = clause.pred_sub.output_ids
    pred_node = Map.fetch!(all_nodes, pred_id)

    pred_expr =
      if Types.complex_type?(pred_node.type) do
        z = Types.format_literal(0.0, Types.complex_component_type(pred_node.type))
        "(b_#{pred_id}[unsafe_offset=0].re != #{z} or b_#{pred_id}[unsafe_offset=0].im != #{z})"
      else
        pred_ct = Types.compute_type(pred_node.type)
        pred_zero = Types.format_literal(0, pred_ct)
        pred_val = Types.to_compute("b_#{pred_id}[unsafe_offset=0]", pred_node.type)
        "#{pred_val} != #{pred_zero}"
      end

    ws_plan = Map.fetch!(buf_map, :__ws_plan__)
    poison_ws? = Map.get(buf_map, :__poison_ws__, false)
    pred_plan = Map.get(ws_plan.cond_sub_plans, {:pred, cond_id, depth})
    branch_plan = Map.get(ws_plan.cond_sub_plans, {:branch, cond_id, depth})

    pred_tree =
      if pred_plan == nil do
        pred_allocs = {:raw, emit_cpu_workspace_slices(clause.pred_sub.local_buffers, ws_plan)}

        pred_stages =
          emit_cpu_stage_list_tree(clause.pred_sub.stages, all_nodes, buf_map, standalone_gemm?)

        {:join, "\n",
         [
           pred_allocs,
           pred_stages,
           {:raw, "    var _cpred_#{pred_id} = #{pred_expr}"}
         ]}
      else
        needs_sub_ws? =
          map_size(pred_plan.temp_offsets) > 0 or map_size(pred_plan.wswap_offsets) > 0

        pred_buf_map = Map.put(buf_map, :__ws_plan__, pred_plan)

        pred_allocs =
          {:raw,
           emit_cpu_workspace_alloc(
             pred_plan,
             clause.pred_sub.local_buffers,
             needs_sub_ws?,
             poison_ws?
           )}

        pred_stages =
          emit_cpu_stage_list_tree(
            clause.pred_sub.stages,
            all_nodes,
            pred_buf_map,
            standalone_gemm?
          )

        pred_keepalive = if needs_sub_ws?, do: "    _ = #{pred_plan.buf_var}^", else: ""

        {:join, "\n",
         [
           pred_allocs,
           pred_stages,
           {:raw, "    var _cpred_#{pred_id} = #{pred_expr}"},
           {:raw, pred_keepalive}
         ]}
      end

    then_tree =
      emit_cpu_subgraph_tree(
        clause.branch_sub,
        out_ids,
        all_nodes,
        buf_map,
        standalone_gemm?,
        branch_plan
      )

    else_tree =
      emit_cond_chain_tree(
        cond_id,
        rest,
        else_sub,
        out_ids,
        all_nodes,
        buf_map,
        depth + 1,
        standalone_gemm?
      )

    {:join, "\n",
     [
       {:indent, pad, pred_tree},
       {:raw, "#{pad}    if _cpred_#{pred_id}:"},
       {:indent, pad <> "    ", then_tree},
       {:raw, "#{pad}    else:"},
       else_tree
     ]}
  end

  defp emit_while_tree(st, all_nodes, buf_map, standalone_gemm?) do
    [cond_out_id] = st.cond_sub.output_ids
    cond_node = Map.fetch!(all_nodes, cond_out_id)

    cond_break_expr =
      if Types.complex_type?(cond_node.type) do
        z = Types.format_literal(0.0, Types.complex_component_type(cond_node.type))

        "(b_#{cond_out_id}[unsafe_offset=0].re == #{z} and b_#{cond_out_id}[unsafe_offset=0].im == #{z})"
      else
        cond_ct = Types.compute_type(cond_node.type)
        cond_zero = Types.format_literal(0, cond_ct)
        cond_val = Types.to_compute("b_#{cond_out_id}[unsafe_offset=0]", cond_node.type)
        "#{cond_val} == #{cond_zero}"
      end

    ws_plan = Map.fetch!(buf_map, :__ws_plan__)
    alias_map = Map.fetch!(buf_map, :__alias_map__)

    all_bufs =
      (st.state_buffers ++ st.cond_sub.local_buffers ++ st.body_sub.local_buffers)
      |> Enum.uniq_by(& &1.node_id)

    allocs = {:raw, emit_cpu_workspace_slices(all_bufs, ws_plan)}

    init_copies =
      Enum.zip(st.init_ids, st.state_ids)
      |> Enum.map(fn {init_id, sid} ->
        node = Map.fetch!(all_nodes, sid)
        emit_cpu_buf_copy(init_id, sid, Types.shape_size(node.shape))
      end)
      |> Enum.reject(&(&1 == ""))
      |> Enum.join("\n")

    cond_stages =
      emit_cpu_stage_list_tree(st.cond_sub.stages, all_nodes, buf_map, standalone_gemm?)

    body_stages =
      emit_cpu_stage_list_tree(st.body_sub.stages, all_nodes, buf_map, standalone_gemm?)

    step_pairs = Enum.zip(st.body_sub.output_ids, st.state_ids)
    war_list = BufferPlan.while_war_conflicts(st, alias_map)
    war_srcs = MapSet.new(war_list)

    {swap_allocs, swap_stage_copies} =
      if war_list == [] do
        {"", ""}
      else
        alloc_lines =
          Enum.map_join(war_list, "\n", fn src_id ->
            node = Map.fetch!(all_nodes, src_id)
            sc = Types.mojo_scalar(node.type)
            off = Map.fetch!(ws_plan.wswap_offsets, {st.id, src_id})
            emit_cpu_ws_ptr_binding("_wswap_#{st.id}_#{src_id}", sc, off, ws_plan)
          end)

        stage_lines =
          war_list
          |> Enum.map(fn src_id ->
            node = Map.fetch!(all_nodes, src_id)

            emit_cpu_buf_copy_ptrs(
              "b_#{src_id}",
              "_wswap_#{st.id}_#{src_id}",
              Types.shape_size(node.shape)
            )
          end)
          |> Enum.reject(&(&1 == ""))
          |> Enum.join("\n")

        {alloc_lines, stage_lines}
      end

    step_copies =
      ([swap_stage_copies] ++
         Enum.map(step_pairs, fn {bout_id, sid} ->
           node = Map.fetch!(all_nodes, sid)

           src_ptr =
             if MapSet.member?(war_srcs, bout_id),
               do: "_wswap_#{st.id}_#{bout_id}",
               else: "b_#{bout_id}"

           if bout_id == sid do
             ""
           else
             emit_cpu_buf_copy_ptrs(src_ptr, "b_#{sid}", Types.shape_size(node.shape))
           end
         end))
      |> Enum.reject(&(&1 == ""))
      |> Enum.join("\n")

    out_copies =
      Enum.zip(st.state_ids, st.outputs)
      |> Enum.map(fn {sid, oid} ->
        node = Map.fetch!(all_nodes, oid)
        emit_cpu_buf_copy(sid, oid, Types.shape_size(node.shape))
      end)
      |> Enum.reject(&(&1 == ""))
      |> Enum.join("\n")

    loop_body =
      {:join, "\n",
       [
         {:indent, "    ", cond_stages},
         {:raw, "        if #{cond_break_expr}:"},
         {:raw, "            break"},
         {:indent, "    ", body_stages},
         {:raw, indent_block(step_copies, "    ")}
       ]}

    {:join, "\n",
     [
       {:raw, "    # stage #{st.id}: while (#{length(st.state_ids)} state tensor(s))"},
       allocs,
       {:raw, swap_allocs},
       {:raw, init_copies},
       {:raw, "    while True:"},
       loop_body,
       {:raw, out_copies}
     ]}
  end

  defp emit_cpu_subgraph_tree(
         sub,
         target_out_ids,
         all_nodes,
         buf_map,
         standalone_gemm?,
         sub_ws_plan
       ) do
    {allocs, stage_buf_map, keepalive} =
      if sub_ws_plan == nil do
        ws_plan = Map.fetch!(buf_map, :__ws_plan__)
        {emit_cpu_workspace_slices(sub.local_buffers, ws_plan), buf_map, ""}
      else
        poison_ws? = Map.get(buf_map, :__poison_ws__, false)

        needs_sub_ws? =
          map_size(sub_ws_plan.temp_offsets) > 0 or map_size(sub_ws_plan.wswap_offsets) > 0

        a =
          emit_cpu_workspace_alloc(
            sub_ws_plan,
            sub.local_buffers,
            needs_sub_ws?,
            poison_ws?
          )

        ka = if needs_sub_ws?, do: "    _ = #{sub_ws_plan.buf_var}^", else: ""
        {a, Map.put(buf_map, :__ws_plan__, sub_ws_plan), ka}
      end

    stages = emit_cpu_stage_list_tree(sub.stages, all_nodes, stage_buf_map, standalone_gemm?)

    copies =
      Enum.zip(sub.output_ids, target_out_ids)
      |> Enum.map(fn {src_id, dst_id} ->
        node = Map.fetch!(all_nodes, dst_id)
        emit_cpu_buf_copy(src_id, dst_id, Types.shape_size(node.shape))
      end)
      |> Enum.reject(&(&1 == ""))
      |> Enum.join("\n")

    parts = [
      {:raw, allocs},
      stages,
      {:raw, copies},
      {:raw, keepalive}
    ]

    if allocs == "" and sub.stages == [] and copies == "" and keepalive == "" do
      {:raw, "    pass"}
    else
      {:join, "\n", parts}
    end
  end

  defp emit_cpu_stage_list_tree(stages, all_nodes, buf_map, standalone_gemm?) do
    {:join, "\n", emit_stage_trees_with_poison(stages, all_nodes, buf_map, standalone_gemm?)}
  end

  defp emit_stage_trees_with_poison(stages, all_nodes, buf_map, standalone_gemm?) do
    poison_ws? = Map.get(buf_map, :__poison_ws__, false)

    if not poison_ws? do
      Enum.map(stages, &emit_stage_tree(&1, all_nodes, buf_map, standalone_gemm?))
    else
      ws_plan = Map.fetch!(buf_map, :__ws_plan__)

      {trees, _seen} =
        Enum.map_reduce(stages, MapSet.new(), fn stage, seen ->
          writes =
            stage
            |> StageSpec.writes()
            |> Enum.filter(
              &(Map.has_key?(ws_plan.temp_offsets, &1) and not MapSet.member?(seen, &1))
            )
            |> Enum.uniq()

          poison_lines =
            Enum.flat_map(writes, fn nid ->
              node = Map.fetch!(all_nodes, nid)
              nbytes = Types.byte_size(node.shape, node.type)

              cond do
                SymDim.static_eq?(nbytes, 0) ->
                  []

                SymDim.static_gt?(nbytes, 0) ->
                  [
                    "    _ = external_call[\"memset\", Pointer[UInt8, MutAnyOrigin]](b_#{nid}.unsafe_bitcast[UInt8](), c_int(255), #{BufferPlan.to_mojo_int(nbytes)})"
                  ]

                true ->
                  [
                    "    if #{BufferPlan.to_mojo_int(nbytes)} > 0:\n        _ = external_call[\"memset\", Pointer[UInt8, MutAnyOrigin]](b_#{nid}.unsafe_bitcast[UInt8](), c_int(255), #{BufferPlan.to_mojo_int(nbytes)})"
                  ]
              end
            end)

          stage_tree = emit_stage_tree(stage, all_nodes, buf_map, standalone_gemm?)

          wrapped =
            if poison_lines == [] do
              stage_tree
            else
              {:join, "\n", [{:raw, Enum.join(poison_lines, "\n")}, stage_tree]}
            end

          {wrapped, Enum.reduce(writes, seen, &MapSet.put(&2, &1))}
        end)

      trees
    end
  end

  ## Group-Wise W4A16 / W8A16 Quantization Helpers & Stages

  defp emit_cpu_quant_helpers(graph) do
    stages = Graph.all_stages(graph)

    uses_std_q? =
      Enum.any?(stages, fn
        {:quant_quantize, st} -> st.mode != :mxfp4
        _ -> false
      end)

    uses_std_dq? =
      Enum.any?(stages, fn
        {:quant_dequantize, st} -> st.mode != :mxfp4
        _ -> false
      end)

    uses_std_qmm? =
      Enum.any?(stages, fn
        {:quant_matmul, st} -> st.mode != :mxfp4
        _ -> false
      end)

    uses_std_gqmm? =
      Enum.any?(stages, fn
        {:gather_quant_matmul, st} -> st.mode != :mxfp4
        _ -> false
      end)

    uses_mx_q? = Enum.any?(stages, &match?({:quant_quantize, %{mode: :mxfp4}}, &1))
    uses_mx_dq? = Enum.any?(stages, &match?({:quant_dequantize, %{mode: :mxfp4}}, &1))
    uses_mx_qmm? = Enum.any?(stages, &match?({:quant_matmul, %{mode: :mxfp4}}, &1))
    uses_mx_gqmm? = Enum.any?(stages, &match?({:gather_quant_matmul, %{mode: :mxfp4}}, &1))
    uses_mx_any? = uses_mx_q? or uses_mx_dq? or uses_mx_qmm? or uses_mx_gqmm?

    [
      if(uses_std_q?, do: LibQuant.emit_cpu_quant_quantize_helper()),
      if(uses_std_dq?, do: LibQuant.emit_cpu_quant_dequantize_helper()),
      if(uses_std_qmm? or uses_std_gqmm?, do: LibQuant.emit_cpu_quant_matmul_helper()),
      if(uses_std_gqmm?, do: LibQuant.emit_cpu_gather_quant_matmul_helper()),
      if(uses_mx_any?, do: LibQuant.emit_cpu_mxfp4_common_helpers()),
      if(uses_mx_q?, do: LibQuant.emit_cpu_quant_quantize_mxfp4_helper()),
      if(uses_mx_dq?, do: LibQuant.emit_cpu_quant_dequantize_mxfp4_helper()),
      if(uses_mx_qmm? or uses_mx_gqmm?, do: LibQuant.emit_cpu_quant_matmul_mxfp4_helper()),
      if(uses_mx_gqmm?, do: LibQuant.emit_cpu_gather_quant_matmul_mxfp4_helper())
    ]
    |> Enum.reject(&is_nil/1)
    |> Enum.join("\n\n")
  end

  defp emit_cpu_quant_quantize(st) do
    dt = Types.mojo_dtype(st.type)
    rows_e = BufferPlan.to_mojo_int(st.rows)
    k_e = BufferPlan.to_mojo_int(st.k)

    if st.mode == :mxfp4 do
      """
          # stage #{st.id}: quant_quantize MXFP4 g32
          _dfm_cpu_quant_quantize_mxfp4[#{dt}](b_#{st.input}, b_#{st.packed_node}, b_#{st.scales_node}, #{rows_e}, #{k_e}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx)
      """
      |> String.trim_trailing()
    else
      has_bias = if st.mode == :affine, do: "True", else: "False"
      b_buf = if st.biases_node, do: "b_#{st.biases_node}", else: "b_#{st.scales_node}"

      """
          # stage #{st.id}: quant_quantize W#{st.bits} g#{st.group_size} #{st.mode}
          _dfm_cpu_quant_quantize[#{dt}, #{st.bits}, #{st.group_size}, #{has_bias}](b_#{st.input}, b_#{st.packed_node}, b_#{st.scales_node}, #{b_buf}, #{rows_e}, #{k_e}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx)
      """
      |> String.trim_trailing()
    end
  end

  defp emit_cpu_quant_dequantize(st) do
    if st.bits not in [4, 8] do
      raise ArgumentError,
            "Mojo CPU codegen quant_dequantize requires bits in [4, 8], got #{inspect(st.bits)}"
    end

    dt = Types.mojo_dtype(st.type)
    rows_e = BufferPlan.to_mojo_int(st.rows)
    k_e = BufferPlan.to_mojo_int(st.k)

    if st.mode == :mxfp4 do
      """
          # stage #{st.id}: quant_dequantize MXFP4 g32
          _dfm_cpu_quant_dequantize_mxfp4[#{dt}](b_#{st.packed}, b_#{st.scales}, b_#{st.out_node}, #{rows_e}, #{k_e}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx)
      """
      |> String.trim_trailing()
    else
      has_bias = if st.mode == :affine, do: "True", else: "False"
      b_buf = if st.biases, do: "b_#{st.biases}", else: "b_#{st.scales}"

      """
          # stage #{st.id}: quant_dequantize W#{st.bits} g#{st.group_size} #{st.mode}
          _dfm_cpu_quant_dequantize[#{dt}, #{st.bits}, #{st.group_size}, #{has_bias}](b_#{st.packed}, b_#{st.scales}, #{b_buf}, b_#{st.out_node}, #{rows_e}, #{k_e}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx)
      """
      |> String.trim_trailing()
    end
  end

  defp emit_cpu_quant_matmul(st) do
    if st.bits not in [4, 8] do
      raise ArgumentError,
            "Mojo CPU codegen quant_matmul requires bits in [4, 8], got #{inspect(st.bits)}"
    end

    xt = Types.mojo_dtype(st.x_type)
    ot = Types.mojo_dtype(st.type)
    res_id = Map.get(st, :residual)
    has_res = if res_id, do: "True", else: "False"
    res_buf = if res_id, do: "b_#{res_id}", else: "b_#{st.out_node}"
    m_e = BufferPlan.to_mojo_int(st.m)
    n_e = BufferPlan.to_mojo_int(st.n)
    k_e = BufferPlan.to_mojo_int(st.k)

    if st.mode == :mxfp4 do
      """
          # stage #{st.id}: quant_matmul MXFP4 g32
          if _dfm_cpu_quant_matmul_mxfp4[#{xt}, #{ot}, #{has_res}](b_#{st.x}, b_#{st.packed}, b_#{st.scales}, #{res_buf}, b_#{st.out_node}, #{m_e}, #{n_e}, #{k_e}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx) != 0:
              return -1
      """
      |> String.trim_trailing()
    else
      sct = Types.mojo_dtype(st.scale_type)
      has_bias = if st.mode == :affine, do: "True", else: "False"
      b_buf = if st.biases, do: "b_#{st.biases}", else: "b_#{st.scales}"

      """
          # stage #{st.id}: quant_matmul W#{st.bits} g#{st.group_size} #{st.mode}
          if _dfm_cpu_quant_matmul[#{xt}, #{sct}, #{ot}, #{st.bits}, #{st.group_size}, #{has_bias}, #{has_res}](b_#{st.x}, b_#{st.packed}, b_#{st.scales}, #{b_buf}, #{res_buf}, b_#{st.out_node}, #{m_e}, #{n_e}, #{k_e}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx) != 0:
              return -1
      """
      |> String.trim_trailing()
    end
  end

  defp emit_cpu_gather_quant_matmul(st) do
    if st.bits not in [4, 8] do
      raise ArgumentError,
            "Mojo CPU codegen gather_quant_matmul requires bits in [4, 8], got #{inspect(st.bits)}"
    end

    xt = Types.mojo_dtype(st.x_type)
    ot = Types.mojo_dtype(st.type)
    rit = Types.mojo_dtype(st.rhs_idx_type)
    has_lhs_idx = if st.lhs_indices, do: "True", else: "False"
    lit = if st.lhs_indices, do: Types.mojo_dtype(st.lhs_idx_type), else: rit
    x_div_one = if st.x_mode == :per_pair, do: "True", else: "False"
    l_buf = if st.lhs_indices, do: "b_#{st.lhs_indices}", else: "b_#{st.rhs_indices}"
    pairs_e = BufferPlan.to_mojo_int(st.pairs)
    e_e = BufferPlan.to_mojo_int(st.e)
    n_e = BufferPlan.to_mojo_int(st.n)
    k_e = BufferPlan.to_mojo_int(st.k)
    m_lhs_e = BufferPlan.to_mojo_int(st.m_lhs)
    t_dim_e = BufferPlan.to_mojo_int(st.t_dim)

    if st.mode == :mxfp4 do
      """
          # stage #{st.id}: gather_quant_matmul MXFP4 g32
          if _dfm_cpu_gather_quant_matmul_mxfp4[#{xt}, #{ot}, #{rit}, #{lit}, #{has_lhs_idx}, #{x_div_one}](b_#{st.x}, b_#{st.packed}, b_#{st.scales}, b_#{st.rhs_indices}, #{l_buf}, b_#{st.out_node}, #{pairs_e}, #{e_e}, #{n_e}, #{k_e}, #{m_lhs_e}, #{t_dim_e}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx) != 0:
              return -1
      """
      |> String.trim_trailing()
    else
      sct = Types.mojo_dtype(st.scale_type)
      has_bias = if st.mode == :affine, do: "True", else: "False"
      b_buf = if st.biases, do: "b_#{st.biases}", else: "b_#{st.scales}"

      """
          # stage #{st.id}: gather_quant_matmul W#{st.bits} g#{st.group_size} #{st.mode}
          if _dfm_cpu_gather_quant_matmul[#{xt}, #{sct}, #{ot}, #{rit}, #{lit}, #{st.bits}, #{st.group_size}, #{has_bias}, #{has_lhs_idx}, #{x_div_one}](b_#{st.x}, b_#{st.packed}, b_#{st.scales}, #{b_buf}, b_#{st.rhs_indices}, #{l_buf}, b_#{st.out_node}, #{pairs_e}, #{e_e}, #{n_e}, #{k_e}, #{m_lhs_e}, #{t_dim_e}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx) != 0:
              return -1
      """
      |> String.trim_trailing()
    end
  end
end
