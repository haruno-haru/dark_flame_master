defmodule DarkFlameMaster.Codegen.CPU do
  @moduledoc false

  alias DarkFlameMaster.{BufferPlan, Graph, SymDim, Toolchain, Types}
  alias DarkFlameMaster.Codegen.CPU.{LibLinalg, LibQuant}
  alias DarkFlameMaster.Codegen.Ops
  alias DarkFlameMaster.Graph.StageSpec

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

  defp emit_cpu_buf_helper do
    """
    def _dfm_cpu_alloc_addr(nbytes: Int, zero_init: Bool = False) -> Int:
        if nbytes < 0:
            return 0
        var sz = nbytes if nbytes > 0 else 1
        var out_ptr = stack_allocation[1, Int]()
        out_ptr[unsafe_offset=0] = 0
        var rc = external_call["posix_memalign", c_int](out_ptr, Int(64), sz)
        if rc != 0:
            return 0
        var addr = out_ptr[unsafe_offset=0]
        if addr == 0:
            return 0
        if zero_init:
            _ = external_call["memset", Pointer[UInt8, MutAnyOrigin]](Pointer[UInt8, MutAnyOrigin](unsafe_from_address=addr), c_int(0), sz)
        return addr

    def _dfm_cpu_alloc_elems[T: AnyType](count: Int, zero_init: Bool = False) -> Int:
        if count < 0:
            return 0
        var n = count if count > 0 else 1
        comptime elem_bytes = size_of[T]()
        if elem_bytes > 0 and n > Int.max // elem_bytes:
            return 0
        return _dfm_cpu_alloc_addr(n * elem_bytes, zero_init)

    def _dfm_cpu_free_addr(addr: Int):
        if addr != 0:
            external_call["free", NoneType](Pointer[UInt8, MutAnyOrigin](unsafe_from_address=addr))

    struct _DfmCpuBuf[T: AnyType](Movable):
        var addr: Int

        def __init__(out self):
            self.addr = 0

        def __init__(out self, count: Int, zero_init: Bool = False):
            self.addr = _dfm_cpu_alloc_elems[Self.T](count, zero_init)

        def __init__(out self, *, deinit move: Self):
            self.addr = move.addr

        def __deinit__(deinit self):
            _dfm_cpu_free_addr(self.addr)

        def ptr(self) -> Pointer[Self.T, MutAnyOrigin]:
            return Pointer[Self.T, MutAnyOrigin](unsafe_from_address=self.addr)
    """
    |> String.trim_trailing()
  end

  defp pick_chk_prefix(graph) do
    custom_sources =
      Graph.all_stages(graph)
      |> Enum.flat_map(fn
        {:custom_kernel, %{spec: %{cpu: cpu_src}}} when is_binary(cpu_src) -> [cpu_src]
        _ -> []
      end)

    pick_free_prefix("_dfm_ws_chk_", custom_sources, 0)
  end

  defp pick_free_prefix(base, custom_sources, idx) do
    cand = if idx == 0, do: base, else: "#{base}#{idx}_"

    if Enum.any?(custom_sources, &String.contains?(&1, cand)) do
      pick_free_prefix(base, custom_sources, idx + 1)
    else
      cand
    end
  end

  defp emit_cpu_checked_math_helpers(p) do
    """
    @always_inline
    def #{p}add(a: Int, b: Int) -> Int:
        if a == Int.min or b == Int.min:
            return Int.min
        if b > 0 and a > Int.max - b:
            return Int.min
        if b < 0 and a <= Int.min - b:
            return Int.min
        return a + b

    @always_inline
    def #{p}mul(a: Int, b: Int) -> Int:
        if a == Int.min or b == Int.min:
            return Int.min
        if a == 0 or b == 0:
            return 0
        var aa = -a if a < 0 else a
        var ab = -b if b < 0 else b
        if aa > Int.max // ab:
            return Int.min
        var prod = aa * ab
        return -prod if ((a < 0) != (b < 0)) else prod

    @always_inline
    def #{p}prod(*dims: Int) -> Int:
        var has_zero = False
        for i in range(len(dims)):
            var d = dims[i]
            if d == Int.min or d < 0:
                return Int.min
            if d == 0:
                has_zero = True
        if has_zero:
            return 0
        var acc = 1
        for i in range(len(dims)):
            acc = #{p}mul(acc, dims[i])
        return acc

    @always_inline
    def #{p}div(n: Int, den: Int) -> Int:
        if n == Int.min or den <= 0:
            return Int.min
        return n // den

    @always_inline
    def #{p}cdiv(n: Int, den: Int) -> Int:
        if n == Int.min or den <= 0:
            return Int.min
        var q = n // den
        return q + 1 if (n % den) != 0 else q

    @always_inline
    def #{p}align(n: Int, align: Int) -> Int:
        if n == Int.min or align <= 0:
            return Int.min
        if n <= 0:
            return 0
        var q = n // align
        var c = q + 1 if (n % align) != 0 else q
        if c > Int.max // align:
            return Int.min
        return c * align

    @always_inline
    def #{p}max(a: Int, b: Int) -> Int:
        if a == Int.min or b == Int.min:
            return Int.min
        return max(a, b)

    @always_inline
    def #{p}size(x: Int) -> Int:
        if x == Int.min or x < 0:
            return -1
        return x
    """
    |> String.trim_trailing()
  end

  @doc false
  @spec workspace_layout(Graph.t(), String.t()) :: map()
  def workspace_layout(%Graph{} = graph, chk_prefix \\ "_dfm_ws_chk_") do
    alias_map = BufferPlan.collect_alias_map(graph.stages)

    plan_cpu_scope(
      graph.stages,
      graph.temp_buffers,
      Enum.map(graph.outputs, & &1.node_id),
      graph.nodes,
      alias_map,
      "",
      chk_prefix
    )
  end

  defp plan_cpu_scope(stages, buffers, output_ids, all_nodes, alias_map, tag, chk_prefix) do
    {spec_stages, cond_sub_plans} =
      extract_lazy_symbolic_conds(stages, all_nodes, alias_map, chk_prefix)

    extra_while_fn = fn st, _idx ->
      st
      |> BufferPlan.while_war_conflicts(alias_map)
      |> Enum.map(fn src_id ->
        node = Map.fetch!(all_nodes, src_id)
        raw_bytes = BufferPlan.factored_raw_bytes(node.shape, node.type)
        bytes = BufferPlan.size_align(raw_bytes, 64)
        {{:wswap, st.id, src_id}, 0, 0, bytes}
      end)
    end

    spec =
      BufferPlan.build_region_spec(
        spec_stages,
        buffers,
        output_ids,
        64,
        alias_map: alias_map,
        extra_while_state_fn: extra_while_fn
      )

    {offsets, total_bytes} = BufferPlan.plan_hierarchical(spec, 64)

    temp_offsets =
      for {{:temp, nid}, off} <- offsets, into: %{} do
        {nid, off}
      end

    wswap_offsets =
      for {{:wswap, sid, src_id}, off} <- offsets, into: %{} do
        {{sid, src_id}, off}
      end

    off_prefix = if tag == "", do: "_dfm_ws_off_", else: "_dfm_ws_off_#{tag}_"
    buf_var = if tag == "", do: "_dfm_ws_buf", else: "_dfm_ws_buf_#{tag}"
    bytes_var = if tag == "", do: "_dfm_ws_bytes", else: "_dfm_ws_bytes_#{tag}"

    hoisted_offsets =
      (Map.values(temp_offsets) ++ Map.values(wswap_offsets))
      |> Enum.reject(&is_integer/1)
      |> Enum.uniq()
      |> Enum.sort_by(&BufferPlan.to_mojo_checked_i64(&1, chk_prefix))
      |> Enum.with_index()
      |> Enum.map(fn {expr, idx} -> {expr, "#{off_prefix}#{idx}"} end)

    offset_vars = Map.new(hoisted_offsets)

    %{
      temp_offsets: temp_offsets,
      wswap_offsets: wswap_offsets,
      hoisted_offsets: hoisted_offsets,
      offset_vars: offset_vars,
      alias_map: alias_map,
      total_bytes: total_bytes,
      cond_sub_plans: cond_sub_plans,
      buf_var: buf_var,
      bytes_var: bytes_var,
      chk_prefix: chk_prefix
    }
  end

  defp extract_lazy_symbolic_conds(stages, all_nodes, alias_map, chk_prefix) do
    {rev_stages, sub_plans} =
      Enum.reduce(stages, {[], %{}}, fn stage, {st_acc, plan_acc} ->
        case stage do
          {:cond, st} ->
            clause_plans =
              st.clauses
              |> Enum.with_index()
              |> Enum.map(fn {c, ci} ->
                p_plan =
                  plan_cpu_scope(
                    c.pred_sub.stages,
                    c.pred_sub.local_buffers,
                    c.pred_sub.output_ids,
                    all_nodes,
                    alias_map,
                    "c#{st.id}_p#{ci}",
                    chk_prefix
                  )

                b_plan =
                  plan_cpu_scope(
                    c.branch_sub.stages,
                    c.branch_sub.local_buffers,
                    c.branch_sub.output_ids,
                    all_nodes,
                    alias_map,
                    "c#{st.id}_b#{ci}",
                    chk_prefix
                  )

                {ci, p_plan, b_plan}
              end)

            else_plan =
              plan_cpu_scope(
                st.else_sub.stages,
                st.else_sub.local_buffers,
                st.else_sub.output_ids,
                all_nodes,
                alias_map,
                "c#{st.id}_e",
                chk_prefix
              )

            all_branch_plans =
              Enum.flat_map(clause_plans, fn {_ci, p, b} -> [p, b] end) ++ [else_plan]

            lazy? =
              Enum.any?(all_branch_plans, fn p ->
                not is_integer(p.total_bytes) or map_size(p.cond_sub_plans) > 0
              end)

            if lazy? do
              orig_reads = stage |> StageSpec.deep_reads() |> Enum.uniq()
              empty_sub = %{stages: [], local_buffers: [], output_ids: []}

              stub =
                {:cond,
                 st
                 |> Map.put(:clauses, [])
                 |> Map.put(:else_sub, empty_sub)
                 |> Map.put(:lazy_reads, orig_reads)}

              new_plans =
                clause_plans
                |> Enum.reduce(plan_acc, fn {ci, p, b}, acc ->
                  acc
                  |> Map.put({:pred, st.id, ci}, p)
                  |> Map.put({:branch, st.id, ci}, b)
                end)
                |> Map.put({:else, st.id}, else_plan)

              {[stub | st_acc], new_plans}
            else
              {[stage | st_acc], plan_acc}
            end

          {:while, wst} ->
            {cond_stages, cond_plans} =
              extract_lazy_symbolic_conds(wst.cond_sub.stages, all_nodes, alias_map, chk_prefix)

            {body_stages, body_plans} =
              extract_lazy_symbolic_conds(wst.body_sub.stages, all_nodes, alias_map, chk_prefix)

            if map_size(cond_plans) == 0 and map_size(body_plans) == 0 do
              {[stage | st_acc], plan_acc}
            else
              updated =
                {:while,
                 %{
                   wst
                   | cond_sub: %{wst.cond_sub | stages: cond_stages},
                     body_sub: %{wst.body_sub | stages: body_stages}
                 }}

              new_plans = plan_acc |> Map.merge(cond_plans) |> Map.merge(body_plans)
              {[updated | st_acc], new_plans}
            end

          other ->
            {[other | st_acc], plan_acc}
        end
      end)

    {Enum.reverse(rev_stages), sub_plans}
  end

  defp emit_cpu_par_range_helper do
    """
    comptime _DfmParCb = def(Int64, Int64, Pointer[Int64, MutAnyOrigin]) thin -> None
    comptime _DfmParRangeFn = def(Int64, Int64, Int64, Int64, Int64, Pointer[Int64, MutAnyOrigin]) thin -> None

    def _dfm_cpu_par_range(
        par_fn_addr: Int,
        par_ctx_addr: Int,
        total_items: Int,
        chunk_size: Int,
        nthreads: Int,
        cb: _DfmParCb,
        arg: Pointer[Int64, MutAnyOrigin],
    ):
        if total_items <= 0:
            return
        if nthreads <= 1 or total_items <= chunk_size or par_fn_addr == 0:
            cb(0, Int64(total_items), arg)
            return
        var slot = par_fn_addr
        var pf = Pointer(to=slot).unsafe_bitcast[_DfmParRangeFn]()[]
        var cb_slot = cb
        var cb_addr = Pointer(to=cb_slot).unsafe_bitcast[Int]()[]
        pf(Int64(par_ctx_addr), Int64(total_items), Int64(chunk_size), Int64(nthreads), Int64(cb_addr), arg)
        _ = slot
        _ = cb_slot
    """
    |> String.trim_trailing()
  end

  defp emit_cpu_par_copy_helper do
    """
    @no_inline
    def _dfm_cpu_par_copy(
        dst: Pointer[UInt8, MutAnyOrigin],
        src: Pointer[UInt8, MutAnyOrigin],
        nbytes: Int,
        max_nw: Int,
        par_fn: Int,
        par_ctx: Int,
    ):
        var dst_addr = Int(dst)
        var src_addr = Int(src)
        if nbytes <= 0 or dst_addr == src_addr:
            return
        var du = UInt64(dst_addr)
        var su = UInt64(src_addr)
        var nu = UInt64(nbytes)
        var disjoint = (du - su >= nu) if du > su else (su - du >= nu)
        if disjoint and nbytes >= 131072 and max_nw > 1 and par_fn != 0:
            var active_nw = min(max_nw, max(1, nbytes // 32768))
            var chunk = max(32768, ((nbytes // active_nw) + 63) & ~63)
            var ca = stack_allocation[2, Int64]()
            ca[unsafe_offset=0] = Int64(dst_addr)
            ca[unsafe_offset=1] = Int64(src_addr)
            var ca_p = ca.unsafe_origin_cast[MutAnyOrigin]()

            def _copy_cb(s64: Int64, e64: Int64, ua: Pointer[Int64, MutAnyOrigin]):
                var d = Int(ua[unsafe_offset=0])
                var s = Int(ua[unsafe_offset=1])
                var off = Int(s64)
                var len_b = Int(e64 - s64)
                if len_b > 0:
                    _ = external_call["memmove", Int](d + off, s + off, len_b)

            _dfm_cpu_par_range(par_fn, par_ctx, nbytes, chunk, active_nw, _copy_cb, ca_p)
        else:
            _ = external_call["memmove", Int](dst_addr, src_addr, nbytes)
    """
    |> String.trim_trailing()
  end

  # Builds a stack-allocated Int64 argument array + non-capturing thin worker callback
  # so any inline CPU stage dispatches directly over the persistent adaptive-spin C DfmCpuPool.
  defp emit_inline_par_dispatch(
         tag,
         all_nodes,
         extra_vars,
         loop_body,
         total_expr,
         chunk_expr,
         nw_expr,
         cond_expr,
         indent
       ) do
    buf_ids =
      Regex.scan(~r/\bb_(\d+)\b/, loop_body)
      |> Enum.map(fn [_, id_str] -> String.to_integer(id_str) end)
      |> Enum.uniq()

    dim_ids =
      Regex.scan(~r/\b_dim_(\d+)\b/, loop_body)
      |> Enum.map(fn [_, id_str] -> String.to_integer(id_str) end)
      |> Enum.uniq()

    buf_specs =
      Enum.map(buf_ids, fn id ->
        sc = Types.mojo_scalar(Map.fetch!(all_nodes, id).type)
        {"b_#{id}", {:ptr, sc}}
      end)

    dim_specs = Enum.map(dim_ids, fn id -> {"_dim_#{id}", :i64} end)
    all_specs = buf_specs ++ dim_specs ++ extra_vars
    k = max(1, length(all_specs))

    pack_lines =
      if all_specs == [] do
        [
          "#{indent}var _pa_#{tag} = stack_allocation[1, Int64]()",
          "#{indent}_pa_#{tag}[unsafe_offset=0] = 0",
          "#{indent}var _pap_#{tag} = Pointer[Int64, MutAnyOrigin](unsafe_from_address=Int(_pa_#{tag}))"
        ]
      else
        ["#{indent}var _pa_#{tag} = stack_allocation[#{k}, Int64]()"] ++
          Enum.with_index(all_specs, fn {name, kind}, idx ->
            val_expr =
              case kind do
                {:ptr, _} -> "Int64(Int(#{name}))"
                :int -> "Int64(#{name})"
                :i64 -> name
              end

            "#{indent}_pa_#{tag}[unsafe_offset=#{idx}] = #{val_expr}"
          end) ++
          [
            "#{indent}var _pap_#{tag} = Pointer[Int64, MutAnyOrigin](unsafe_from_address=Int(_pa_#{tag}))"
          ]
      end

    unpack_lines =
      if all_specs == [] do
        ["#{indent}    _ = _ua_#{tag}"]
      else
        Enum.with_index(all_specs, fn {name, kind}, idx ->
          rhs =
            case kind do
              {:ptr, sc} ->
                "Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(_ua_#{tag}[unsafe_offset=#{idx}]))"

              :int ->
                "Int(_ua_#{tag}[unsafe_offset=#{idx}])"

              :i64 ->
                "_ua_#{tag}[unsafe_offset=#{idx}]"
            end

          "#{indent}    var #{name} = #{rhs}"
        end)
      end

    dispatch_lines =
      if cond_expr do
        [
          "#{indent}if #{cond_expr}:",
          "#{indent}    var _nw_#{tag} = #{nw_expr}",
          "#{indent}    var _csize_#{tag} = #{chunk_expr}",
          "#{indent}    _dfm_cpu_par_range(_dfm_par_fn, _dfm_par_ctx, #{total_expr}, _csize_#{tag}, _nw_#{tag}, _pw_#{tag}, _pap_#{tag})",
          "#{indent}else:",
          "#{indent}    _pw_#{tag}(0, Int64(#{total_expr}), _pap_#{tag})"
        ]
      else
        [
          "#{indent}var _nw_#{tag} = #{nw_expr}",
          "#{indent}var _csize_#{tag} = #{chunk_expr}",
          "#{indent}_dfm_cpu_par_range(_dfm_par_fn, _dfm_par_ctx, #{total_expr}, _csize_#{tag}, _nw_#{tag}, _pw_#{tag}, _pap_#{tag})"
        ]
      end

    (pack_lines ++
       [
         "#{indent}def _pw_#{tag}(_rs64_#{tag}: Int64, _re64_#{tag}: Int64, _ua_#{tag}: Pointer[Int64, MutAnyOrigin]):",
         "#{indent}    var _rs = Int(_rs64_#{tag})",
         "#{indent}    var _re = Int(_re64_#{tag})"
       ] ++
       unpack_lines ++
       [indent_cpu_lines(loop_body, indent <> "    ")] ++
       dispatch_lines)
    |> Enum.join("\n")
  end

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

  defp cpu_conv_uses_matmul?(st) do
    case cpu_conv_strategy(st) do
      {kind, _} when kind in [:im2col_matmul, :dw_gemm, :dx_col2im] -> true
      _ -> false
    end
  end

  defp cpu_conv_strategy(st) do
    if st.type in [{:f, 32}, {:f, 16}, {:bf, 16}] and
         st.input_type == st.type and
         st.kernel_type == st.type and
         tuple_size(st.out_shape) == 4 and
         not SymDim.static_eq?(st.size, 0) do
      in_dims = Tuple.to_list(st.input_shape)
      ker_dims = Tuple.to_list(st.kernel_shape)
      out_dims = Tuple.to_list(st.out_shape)

      [_in_n_ax, in_c_ax | in_sp_axes] = st.input_permutation
      [ker_o_ax, ker_i_ax | ker_sp_axes] = st.kernel_permutation
      [out_n_ax, _out_c_ax | out_sp_axes] = st.output_permutation

      n_out = Enum.at(out_dims, out_n_ax)
      c_in_total = Enum.at(in_dims, in_c_ax)
      c_out = Enum.at(ker_dims, ker_o_ax)
      c_in_g = Enum.at(ker_dims, ker_i_ax)
      in_sp_dims = Enum.map(in_sp_axes, &Enum.at(in_dims, &1))
      ker_sp_dims = Enum.map(ker_sp_axes, &Enum.at(ker_dims, &1))
      out_sp_dims = Enum.map(out_sp_axes, &Enum.at(out_dims, &1))

      fg = st.feature_group_size
      bg = st.batch_group_size

      in_nchw? = st.input_permutation == [0, 1, 2, 3]
      in_nhwc? = st.input_permutation == [0, 3, 1, 2]
      in_iohw? = st.input_permutation == [1, 0, 2, 3]
      in_ihwo? = st.input_permutation == [3, 0, 1, 2]

      out_nchw? = st.output_permutation == [0, 1, 2, 3]
      out_nhwc? = st.output_permutation == [0, 3, 1, 2]
      out_iohw? = st.output_permutation == [1, 0, 2, 3]
      out_hwoi? = st.output_permutation == [2, 3, 0, 1]
      out_ihwo? = st.output_permutation == [3, 0, 1, 2]

      ker_layout =
        case st.kernel_permutation do
          [0, 1, 2, 3] -> :oihw
          [1, 0, 2, 3] -> :iohw
          [0, 3, 1, 2] -> :ohwi
          [3, 0, 1, 2] -> :ihwo
          [3, 2, 0, 1] -> :hwio
          [2, 3, 0, 1] -> :hwoi
          _ -> nil
        end

      depthwise_2d? =
        fg > 1 and bg == 1 and
          SymDim.static_eq?(c_in_g, 1) and SymDim.static_eq?(c_out, fg) and
          SymDim.static_eq?(c_in_total, fg) and
          ((in_nchw? and out_nchw?) or (in_nhwc? and out_nhwc?)) and
          ker_layout != nil

      depthwise_dw_2d? =
        fg == 1 and bg > 1 and
          SymDim.static_eq?(n_out, 1) and SymDim.static_eq?(c_out, bg) and
          st.input_dilation == [1, 1] and
          ((in_iohw? and ker_layout == :iohw and out_iohw?) or
             (in_ihwo? and ker_layout == :ihwo and (out_hwoi? or out_ihwo?)))

      dw_gemm? =
        fg == 1 and bg >= 1 and not depthwise_dw_2d? and
          st.input_dilation == [1, 1] and
          SymDim.static_int?(n_out) and n_out > 0 and
          SymDim.static_int?(c_out) and c_out > 0 and rem(c_out, bg) == 0 and
          ((in_iohw? and ker_layout == :iohw and out_iohw?) or
             (in_ihwo? and ker_layout == :ihwo and (out_hwoi? or out_ihwo?)))

      dx_col2im? =
        fg >= 1 and bg == 1 and not depthwise_2d? and
          st.strides == [1, 1] and st.input_dilation != [1, 1] and
          SymDim.static_int?(c_in_total) and c_in_total > 0 and
          SymDim.static_int?(c_out) and c_out > 0 and
          SymDim.static_int?(c_in_g) and c_in_g > 0 and
          rem(c_out, fg) == 0 and
          ((in_nchw? and out_nchw?) or (in_nhwc? and out_nhwc?)) and
          ker_layout != nil

      im2col_matmul? =
        fg >= 1 and bg == 1 and not depthwise_2d? and
          st.input_dilation == [1, 1] and
          (fg == 1 or
             (SymDim.static_int?(c_out) and c_out > 0 and rem(c_out, fg) == 0 and
                SymDim.static_int?(c_in_g) and c_in_g > 0)) and
          ((in_nchw? and out_nchw?) or (in_nhwc? and out_nhwc?)) and
          ker_layout != nil

      cond do
        depthwise_2d? ->
          [h_in, w_in] = in_sp_dims
          [r, s] = ker_sp_dims
          [oh, ow] = out_sp_dims
          [sh, sw] = st.strides
          [dh, dw] = st.kernel_dilation
          [id_h, id_w] = st.input_dilation
          [{ph, _}, {pw, _}] = st.padding

          {:depthwise_2d,
           %{
             n: n_out,
             c: c_out,
             h_in: h_in,
             w_in: w_in,
             r: r,
             s: s,
             oh: oh,
             ow: ow,
             sh: sh,
             sw: sw,
             dh: dh,
             dw: dw,
             id_h: id_h,
             id_w: id_w,
             ph: ph,
             pw: pw,
             in_nchw?: in_nchw?,
             ker_rs_c?: ker_layout in [:hwio, :hwoi, :ihwo]
           }}

        depthwise_dw_2d? ->
          [h_in, w_in] = in_sp_dims
          [h_g, w_g] = ker_sp_dims
          [r, s] = out_sp_dims
          [sh, sw] = st.strides
          [dh, dw] = st.kernel_dilation
          [{ph, _}, {pw, _}] = st.padding

          {:depthwise_dw_2d,
           %{
             n_batch: c_in_g,
             c: c_out,
             h_in: h_in,
             w_in: w_in,
             h_g: h_g,
             w_g: w_g,
             r: r,
             s: s,
             sh: sh,
             sw: sw,
             dh: dh,
             dw: dw,
             ph: ph,
             pw: pw,
             nhwc?: in_ihwo?,
             out_hwoi?: out_hwoi?
           }}

        dw_gemm? ->
          [h_in, w_in] = in_sp_dims
          [h_g, w_g] = ker_sp_dims
          [r, s] = out_sp_dims
          [sh, sw] = st.strides
          [dh, dw] = st.kernel_dilation
          [{ph, _}, {pw, _}] = st.padding
          g_cnt = bg
          c_in_g_w = n_out
          c_in_tot = g_cnt * c_in_g_w
          c_out_g = div(c_out, g_cnt)
          p_hw = SymDim.mul(h_g, w_g)
          k_col = SymDim.mul(c_in_g_w, SymDim.mul(r, s))

          is_1x1_direct? =
            SymDim.static_eq?(r, 1) and SymDim.static_eq?(s, 1) and dh == 1 and dw == 1 and
              ph == 0 and pw == 0 and h_in == h_g and w_in == w_g

          {:dw_gemm,
           %{
             n_batch: c_in_g,
             g_cnt: g_cnt,
             c_in_g_w: c_in_g_w,
             c_in_total: c_in_tot,
             c_out_total: c_out,
             c_out_g: c_out_g,
             h_in: h_in,
             w_in: w_in,
             h_g: h_g,
             w_g: w_g,
             p_hw: p_hw,
             r: r,
             s: s,
             k_col: k_col,
             sh: sh,
             sw: sw,
             dh: dh,
             dw: dw,
             ph: ph,
             pw: pw,
             nhwc?: in_ihwo?,
             out_hwoi?: out_hwoi?,
             is_1x1_direct?: is_1x1_direct?
           }}

        dx_col2im? ->
          [h_g, w_g] = in_sp_dims
          [r, s] = ker_sp_dims
          [oh, ow] = out_sp_dims
          [dh, dw] = st.kernel_dilation
          [id_h, id_w] = st.input_dilation
          [{ph, _}, {pw, _}] = st.padding
          c_out_g = div(c_out, fg)

          {:dx_col2im,
           %{
             n: n_out,
             fg: fg,
             c_in_total: c_in_total,
             c_in_g: c_in_g,
             c_out_total: c_out,
             c_out_g: c_out_g,
             h_g: h_g,
             w_g: w_g,
             r: r,
             s: s,
             oh: oh,
             ow: ow,
             dh: dh,
             dw: dw,
             id_h: id_h,
             id_w: id_w,
             ph: ph,
             pw: pw,
             nhwc?: in_nhwc?,
             ker_layout: ker_layout
           }}

        im2col_matmul? ->
          [h_in, w_in] = in_sp_dims
          [r, s] = ker_sp_dims
          [oh, ow] = out_sp_dims
          [sh, sw] = st.strides
          [dh, dw] = st.kernel_dilation
          [{ph, _}, {pw, _}] = st.padding
          c_out_g = if fg == 1, do: c_out, else: div(c_out, fg)

          is_1x1_direct? =
            SymDim.static_eq?(r, 1) and SymDim.static_eq?(s, 1) and sh == 1 and sw == 1 and
              dh == 1 and dw == 1 and ph == 0 and pw == 0 and h_in == oh and w_in == ow

          {:im2col_matmul,
           %{
             n: n_out,
             fg: fg,
             c_in_total: c_in_total,
             c_in_g: c_in_g,
             c_out_total: c_out,
             c_out_g: c_out_g,
             h_in: h_in,
             w_in: w_in,
             r: r,
             s: s,
             oh: oh,
             ow: ow,
             sh: sh,
             sw: sw,
             dh: dh,
             dw: dw,
             ph: ph,
             pw: pw,
             nhwc?: in_nhwc?,
             ker_layout: ker_layout,
             is_1x1_direct?: is_1x1_direct?
           }}

        true ->
          :general
      end
    else
      :general
    end
  end

  defp cpu_reduce_parallel_eligible?(st) do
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

  defp emit_cpu_linalg_helpers(graph) do
    stages = Graph.all_stages(graph)

    uses_eigh_real? =
      Enum.any?(stages, fn
        {:eigh, st} -> not Types.complex_type?(st.evecs_type)
        _ -> false
      end)

    uses_eigh_complex? =
      Enum.any?(stages, fn
        {:eigh, st} -> Types.complex_type?(st.evecs_type)
        _ -> false
      end)

    uses_svd? = Enum.any?(stages, &match?({:svd, _}, &1))
    uses_chol? = Enum.any?(stages, &match?({:cholesky, _}, &1))
    uses_lu? = Enum.any?(stages, &match?({:lu, _}, &1))
    uses_solve? = Enum.any?(stages, &match?({:solve, _}, &1))
    uses_det? = Enum.any?(stages, &match?({:determinant, _}, &1))
    uses_qr? = Enum.any?(stages, &match?({:qr, _}, &1))
    uses_lu_factor? = uses_lu? or uses_solve? or uses_det?

    [
      if(uses_eigh_real?, do: LibLinalg.emit_cpu_eigh_real_helper()),
      if(uses_eigh_complex?, do: LibLinalg.emit_cpu_eigh_complex_helper()),
      if(uses_svd?, do: LibLinalg.emit_cpu_svd_real_helper()),
      if(uses_chol?, do: LibLinalg.emit_cpu_cholesky_helper()),
      if(uses_lu_factor?, do: LibLinalg.emit_cpu_lu_factor_helper()),
      if(uses_solve?, do: LibLinalg.emit_cpu_solve_lu_helper()),
      if(uses_det?, do: LibLinalg.emit_cpu_det_helper()),
      if(uses_qr?, do: LibLinalg.emit_cpu_qr_helper())
    ]
    |> Enum.reject(&is_nil/1)
    |> Enum.join("\n\n")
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

  defp cpu_dedup_eligible_stage?({tag, _st})
       when tag in [
              :view_alias,
              :cond,
              :while,
              :custom_kernel,
              :flash_attention,
              :cumulative_scan
            ],
       do: false

  defp cpu_dedup_eligible_stage?(_), do: true

  defp analyze_cpu_stage_dedup(raw, all_nodes) do
    stripped =
      raw
      |> String.replace(~r/^\s*#.*$/m, "")
      |> String.split("\n")
      |> Enum.reject(&(String.trim(&1) == ""))
      |> Enum.join("\n")

    line_count = if stripped == "", do: 0, else: length(String.split(stripped, "\n"))

    unsafe_ref? =
      Regex.match?(
        ~r/(?<![A-Za-z0-9_.])(?:inputs|outputs|dims_ptr|num_dims|cpu_ctx_addr|out_\d+|_tmp_buf_\d+|_dfm_ws_buf(?:_[A-Za-z0-9_]+)?|_dfm_ws_bytes(?:_[A-Za-z0-9_]+)?|_dfm_arena(?:_\d+)?)(?![A-Za-z0-9_])/,
        stripped
      ) or Regex.match?(~r/^    var\s+b_\d+\b/m, stripped)

    if line_count < 4 or unsafe_ref? do
      :skip
    else
      buf_ids =
        Regex.scan(~r/(?<![A-Za-z0-9_.])b_(\d+)(?![A-Za-z0-9_])/, stripped)
        |> Enum.map(fn [_, id_str] -> String.to_integer(id_str) end)
        |> Enum.uniq()

      if Enum.all?(buf_ids, &Map.has_key?(all_nodes, &1)) do
        dim_ids =
          Regex.scan(~r/(?<![A-Za-z0-9_.])_dim_(\d+)(?![A-Za-z0-9_])/, stripped)
          |> Enum.map(fn [_, id_str] -> String.to_integer(id_str) end)
          |> Enum.uniq()

        uses_par? =
          String.contains?(stripped, "_dfm_nw") or
            String.contains?(stripped, "_dfm_par_fn") or
            String.contains?(stripped, "_dfm_par_ctx")

        uses_ctx? = String.contains?(stripped, "_cpu_ctx")
        returns_err? = Regex.match?(~r/^\s+return\s+(?:-1|c_int\(-1\))\s*$/m, stripped)

        raises? =
          Regex.match?(~r/(?<![A-Za-z0-9_.])(?:matmul|batched_matmul)[\[(]|\braise\b/, stripped)

        buf_map_ren =
          buf_ids
          |> Enum.with_index()
          |> Map.new(fn {id, idx} -> {"b_#{id}", "_p#{idx}"} end)

        dim_map_ren =
          dim_ids
          |> Enum.with_index()
          |> Map.new(fn {id, idx} -> {"_dim_#{id}", "_d#{idx}"} end)

        ext_map = Map.merge(buf_map_ren, dim_map_ren)

        kwarg_names =
          Regex.scan(~r/[(\[,]\s*([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)/, stripped)
          |> MapSet.new(fn [_, k] -> k end)

        decl_locals =
          Regex.scan(
            ~r/\b(?:var|comptime|def|for)\s+(?!if\b|for\b)([A-Za-z_][A-Za-z0-9_]*)\b/,
            stripped
          )
          |> Enum.map(fn [_, lname] -> lname end)

        reserved =
          MapSet.new(["_", "_dfm_nw", "_dfm_par_fn", "_dfm_par_ctx", "_cpu_ctx", "width"])

        local_names =
          decl_locals
          |> Enum.uniq()
          |> Enum.reject(fn name ->
            Map.has_key?(ext_map, name) or
              MapSet.member?(kwarg_names, name) or
              MapSet.member?(reserved, name)
          end)

        local_map =
          local_names
          |> Enum.with_index()
          |> Map.new(fn {lname, idx} -> {lname, "_l#{idx}"} end)

        outer_map = Map.merge(local_map, ext_map)

        {canon_lines, _scopes} =
          stripped
          |> String.split("\n")
          |> Enum.map_reduce([], fn line, scopes ->
            indent = byte_size(line) - byte_size(String.trim_leading(line))
            scopes = Enum.drop_while(scopes, fn {def_ind, _pmap} -> indent <= def_ind end)

            scopes =
              case Regex.run(
                     ~r/^\s*def\s+[A-Za-z_][A-Za-z0-9_]*(?:\[[^\]]*\])?\(([^)]*)\)/,
                     line
                   ) do
                [_, pstr] ->
                  pmap =
                    Regex.scan(
                      ~r/(?:^|,)\s*(?:mut\s+|read\s+|var\s+|deinit\s+|out\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*:/,
                      pstr
                    )
                    |> Enum.map(fn [_, pname] -> pname end)
                    |> Enum.uniq()
                    |> Enum.reject(fn name ->
                      Map.has_key?(ext_map, name) or
                        MapSet.member?(kwarg_names, name) or
                        MapSet.member?(reserved, name)
                    end)
                    |> Enum.with_index()
                    |> Map.new(fn {pname, pidx} -> {pname, "_np#{pidx}"} end)

                  if map_size(pmap) > 0, do: [{indent, pmap} | scopes], else: scopes

                _ ->
                  scopes
              end

            line_map =
              scopes
              |> Enum.reverse()
              |> Enum.reduce(outer_map, fn {_ind, pmap}, acc -> Map.merge(acc, pmap) end)

            replaced =
              Regex.replace(
                ~r/"(?:\\.|[^"\\])*"|(?<![A-Za-z0-9_.])([A-Za-z_][A-Za-z0-9_]*)(?![A-Za-z0-9_])/,
                line,
                fn
                  full, "" -> full
                  full, ident -> Map.get(line_map, ident, full)
                end
              )

            {replaced, scopes}
          end)

        canon_body = Enum.join(canon_lines, "\n")

        buf_params =
          buf_ids
          |> Enum.with_index()
          |> Enum.map(fn {id, idx} ->
            sc = Types.mojo_scalar(Map.fetch!(all_nodes, id).type)
            "    _p#{idx}: Pointer[#{sc}, MutAnyOrigin],"
          end)

        dim_params =
          dim_ids
          |> Enum.with_index()
          |> Enum.map(fn {_id, idx} -> "    _d#{idx}: Int64," end)

        par_params =
          if uses_par? do
            [
              "    _dfm_nw: Int,",
              "    _dfm_par_fn: Int,",
              "    _dfm_par_ctx: Int,"
            ]
          else
            []
          end

        ctx_params =
          if uses_ctx?, do: ["    _cpu_ctx: Pointer[_DfmCpuCtx, MutAnyOrigin],"], else: []

        params = buf_params ++ dim_params ++ par_params ++ ctx_params

        call_args =
          Enum.map(buf_ids, &"b_#{&1}") ++
            Enum.map(dim_ids, &"_dim_#{&1}") ++
            if(uses_par?, do: ["_dfm_nw", "_dfm_par_fn", "_dfm_par_ctx"], else: []) ++
            if(uses_ctx?, do: ["_cpu_ctx"], else: [])

        sig =
          Enum.join(params, "\n") <>
            "\n--err:#{returns_err?}--raises:#{raises?}--\n" <> canon_body

        {:ok,
         %{
           hash: :crypto.hash(:sha256, sig),
           params: params,
           call_args: call_args,
           canon_body: canon_body,
           returns_err?: returns_err?,
           raises?: raises?
         }}
      else
        :skip
      end
    end
  end

  defp deduplicate_cpu_stage_trees(stage_trees, _all_nodes) do
    counts = count_cpu_dedup_hashes(stage_trees, %{})

    {rendered_list, {helpers_rev, _assigned}} =
      Enum.map_reduce(stage_trees, {[], %{}}, fn tree, acc ->
        render_cpu_dedup_node(tree, counts, acc)
      end)

    dedup_defs =
      helpers_rev
      |> Enum.reverse()
      |> Enum.join("\n\n")

    {rendered_list, dedup_defs}
  end

  defp count_cpu_dedup_hashes(nodes, acc) when is_list(nodes) do
    Enum.reduce(nodes, acc, &count_cpu_dedup_hashes/2)
  end

  defp count_cpu_dedup_hashes({:cand, _raw, %{hash: h}}, acc) do
    Map.update(acc, h, 1, &(&1 + 1))
  end

  defp count_cpu_dedup_hashes({:indent, _pad, sub}, acc) do
    count_cpu_dedup_hashes(sub, acc)
  end

  defp count_cpu_dedup_hashes({:join, _sep, subs}, acc) do
    count_cpu_dedup_hashes(subs, acc)
  end

  defp count_cpu_dedup_hashes(_, acc), do: acc

  defp render_cpu_dedup_node({:raw, text}, _counts, acc), do: {text, acc}

  defp render_cpu_dedup_node({:indent, pad, sub}, counts, acc) do
    {rendered, acc} = render_cpu_dedup_node(sub, counts, acc)
    {indent_block(rendered, pad), acc}
  end

  defp render_cpu_dedup_node({:join, sep, subs}, counts, acc) do
    {parts, acc} =
      Enum.map_reduce(subs, acc, fn sub, a -> render_cpu_dedup_node(sub, counts, a) end)

    joined =
      parts
      |> Enum.reject(&(&1 == ""))
      |> Enum.join(sep)

    {joined, acc}
  end

  defp render_cpu_dedup_node({:cand, raw, info}, counts, {helpers, assigned} = acc) do
    if Map.get(counts, info.hash, 0) < 2 do
      {raw, acc}
    else
      {fn_name, new_acc} =
        case Map.fetch(assigned, info.hash) do
          {:ok, existing} ->
            {existing, acc}

          :error ->
            idx = map_size(assigned)
            name = "_cpu_stage_dedup_#{idx}"
            helper = emit_cpu_dedup_helper(name, info)
            {name, {[helper | helpers], Map.put(assigned, info.hash, name)}}
        end

      call = "#{fn_name}(#{Enum.join(info.call_args, ", ")})"

      stmt =
        if info.returns_err? do
          "    if #{call} != 0:\n        return -1"
        else
          "    #{call}"
        end

      {stmt, new_acc}
    end
  end

  defp emit_cpu_dedup_helper(name, info) do
    raises_str = if info.raises?, do: " raises", else: ""
    ret_str = if info.returns_err?, do: " -> c_int", else: ""
    tail = if info.returns_err?, do: "\n    return 0", else: ""

    """
    @__allow_legacy_any_origin_fields
    @no_inline
    def #{name}(
    #{Enum.join(info.params, "\n")}
    )#{raises_str}#{ret_str}:
    #{info.canon_body}#{tail}
    """
    |> String.trim_trailing()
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

  ## Reductions

  defp emit_reduce(st, all_nodes) do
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

  defp emit_arg_reduce(st) do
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

  defp emit_custom_reduce(st) do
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

  defp emit_window_reduce(st) do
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

  defp emit_custom_window_reduce(st) do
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

  defp emit_window_scatter(st) do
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
         "            var _v = #{in_elem} if _in_b else _init_in_#{st.id}",
         "            if _w == 0 or _v #{cmp_op} _best_val:",
         "                _best_val = _v",
         "                _best_flat = _flat",
         "                _best_in_b = _in_b",
         "        if _best_in_b:",
         wscat_add
       ])
    |> Enum.join("\n")
  end

  defp emit_sort(st) do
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

  defp emit_cumulative_scan(st) do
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

  defp emit_cpu_cumulative_scan_helper do
    """
    @inline(.always)
    def _dfm_cpu_scan_comb[dt: DType, out_dt: DType, W: SIMDLength, scan_op: Int](
        a: SIMD[dt, W],
        b: SIMD[dt, W],
    ) -> SIMD[dt, W]:
        comptime if scan_op == 0:
            var r = a + b
            comptime if dt != out_dt and (out_dt == DType.float16 or out_dt == DType.bfloat16):
                return r.cast[out_dt]().cast[dt]()
            elif dt != out_dt and out_dt.is_floating_point():
                var ov = r.cast[out_dt]()
                return (ov - ov).ne(SIMD[out_dt, W](0)).select(ov.cast[dt](), r)
            return r
        elif scan_op == 1:
            var r = a * b
            comptime if dt != out_dt and (out_dt == DType.float16 or out_dt == DType.bfloat16):
                return r.cast[out_dt]().cast[dt]()
            elif dt != out_dt and out_dt.is_floating_point():
                var ov = r.cast[out_dt]()
                var snap = (ov - ov).ne(SIMD[out_dt, W](0)) | ov.eq(SIMD[out_dt, W](0))
                return snap.select(ov.cast[dt](), r)
            return r
        elif scan_op == 2:
            comptime if dt.is_floating_point():
                return (isnan(a) | isnan(b)).select(a + b, min(a, b))
            else:
                return min(a, b)
        else:
            comptime if dt.is_floating_point():
                return (isnan(a) | isnan(b)).select(a + b, max(a, b))
            else:
                return max(a, b)

    @no_inline
    def _dfm_cpu_cumulative_scan[dtype: DType, scan_op: Int, reverse: Bool](
        in_ptr: Pointer[Scalar[dtype], MutAnyOrigin],
        out_ptr: Pointer[Scalar[dtype], MutAnyOrigin],
        outer: Int,
        scan_len: Int,
        inner: Int,
        max_nw: Int,
        par_fn: Int,
        par_ctx: Int,
    ):
        if outer <= 0 or scan_len <= 0 or inner <= 0:
            return
        comptime acc_dt = DType.float64 if (dtype == DType.float32 and scan_op == 0) else (DType.float32 if (dtype == DType.float16 or dtype == DType.bfloat16) else dtype)
        comptime W = simd_width_of[acc_dt]() * 2
        var total_elems = outer * scan_len * inner
        if inner == 1:
            def _scan_outer_cb(s64: Int64, e64: Int64, ua: Pointer[Int64, MutAnyOrigin]):
                var inp = Pointer[Scalar[dtype], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=0]))
                var outp = Pointer[Scalar[dtype], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=1]))
                var sl = Int(ua[unsafe_offset=2])
                for o in range(Int(s64), Int(e64)):
                    var base = o * sl
                    comptime if reverse:
                        var idx = base + sl - 1
                        var acc = inp[unsafe_offset=idx].cast[acc_dt]()
                        outp[unsafe_offset=idx] = acc.cast[dtype]()
                        for step in range(1, sl):
                            idx = base + sl - 1 - step
                            var v = inp[unsafe_offset=idx].cast[acc_dt]()
                            acc = _dfm_cpu_scan_comb[acc_dt, dtype, 1, scan_op](acc, v)
                            outp[unsafe_offset=idx] = acc.cast[dtype]()
                    else:
                        var acc = inp[unsafe_offset=base].cast[acc_dt]()
                        outp[unsafe_offset=base] = acc.cast[dtype]()
                        for step in range(1, sl):
                            var v = inp[unsafe_offset=base + step].cast[acc_dt]()
                            acc = _dfm_cpu_scan_comb[acc_dt, dtype, 1, scan_op](acc, v)
                            outp[unsafe_offset=base + step] = acc.cast[dtype]()

            var ca = stack_allocation[3, Int64]()
            ca[unsafe_offset=0] = Int64(Int(in_ptr))
            ca[unsafe_offset=1] = Int64(Int(out_ptr))
            ca[unsafe_offset=2] = Int64(scan_len)
            var ca_p = ca.unsafe_origin_cast[MutAnyOrigin]()
            if outer >= 4 and total_elems >= 4096 and max_nw > 1 and par_fn != 0:
                var nw = min(max_nw, outer)
                var chunk = max(1, outer // (nw * 4))
                _dfm_cpu_par_range(par_fn, par_ctx, outer, chunk, nw, _scan_outer_cb, ca_p)
            else:
                _scan_outer_cb(0, Int64(outer), ca_p)
        else:
            def _scan_strided_cb(s64: Int64, e64: Int64, ua: Pointer[Int64, MutAnyOrigin]):
                var inp = Pointer[Scalar[dtype], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=0]))
                var outp = Pointer[Scalar[dtype], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=1]))
                var sl = Int(ua[unsafe_offset=2])
                var inn = Int(ua[unsafe_offset=3])
                var n_chunks = (inn + W - 1) // W
                for task_id in range(Int(s64), Int(e64)):
                    var o = task_id // n_chunks
                    var ch = task_id % n_chunks
                    var j = ch * W
                    var obase = o * sl * inn
                    if j + W <= inn:
                        comptime if reverse:
                            var first = obase + (sl - 1) * inn + j
                            var acc_v = inp.unsafe_load[width=W](first).cast[acc_dt]()
                            outp.unsafe_store[width=W](first, acc_v.cast[dtype]())
                            for step in range(1, sl):
                                var pos = obase + (sl - 1 - step) * inn + j
                                var vv = inp.unsafe_load[width=W](pos).cast[acc_dt]()
                                acc_v = _dfm_cpu_scan_comb[acc_dt, dtype, W, scan_op](acc_v, vv)
                                outp.unsafe_store[width=W](pos, acc_v.cast[dtype]())
                        else:
                            var first = obase + j
                            var acc_v = inp.unsafe_load[width=W](first).cast[acc_dt]()
                            outp.unsafe_store[width=W](first, acc_v.cast[dtype]())
                            for step in range(1, sl):
                                var pos = obase + step * inn + j
                                var vv = inp.unsafe_load[width=W](pos).cast[acc_dt]()
                                acc_v = _dfm_cpu_scan_comb[acc_dt, dtype, W, scan_op](acc_v, vv)
                                outp.unsafe_store[width=W](pos, acc_v.cast[dtype]())
                    else:
                        for jj in range(j, inn):
                            comptime if reverse:
                                var first = obase + (sl - 1) * inn + jj
                                var acc = inp[unsafe_offset=first].cast[acc_dt]()
                                outp[unsafe_offset=first] = acc.cast[dtype]()
                                for step in range(1, sl):
                                    var pos = obase + (sl - 1 - step) * inn + jj
                                    var v = inp[unsafe_offset=pos].cast[acc_dt]()
                                    acc = _dfm_cpu_scan_comb[acc_dt, dtype, 1, scan_op](acc, v)
                                    outp[unsafe_offset=pos] = acc.cast[dtype]()
                            else:
                                var first = obase + jj
                                var acc = inp[unsafe_offset=first].cast[acc_dt]()
                                outp[unsafe_offset=first] = acc.cast[dtype]()
                                for step in range(1, sl):
                                    var pos = obase + step * inn + jj
                                    var v = inp[unsafe_offset=pos].cast[acc_dt]()
                                    acc = _dfm_cpu_scan_comb[acc_dt, dtype, 1, scan_op](acc, v)
                                    outp[unsafe_offset=pos] = acc.cast[dtype]()

            var n_chunks = (inner + W - 1) // W
            var total_tasks = outer * n_chunks
            var ca = stack_allocation[4, Int64]()
            ca[unsafe_offset=0] = Int64(Int(in_ptr))
            ca[unsafe_offset=1] = Int64(Int(out_ptr))
            ca[unsafe_offset=2] = Int64(scan_len)
            ca[unsafe_offset=3] = Int64(inner)
            var ca_p = ca.unsafe_origin_cast[MutAnyOrigin]()
            if total_tasks >= 4 and total_elems >= 4096 and max_nw > 1 and par_fn != 0:
                var nw = min(max_nw, total_tasks)
                var chunk = max(1, total_tasks // (nw * 4))
                _dfm_cpu_par_range(par_fn, par_ctx, total_tasks, chunk, nw, _scan_strided_cb, ca_p)
            else:
                _scan_strided_cb(0, Int64(total_tasks), ca_p)
    """
    |> String.trim_trailing()
  end

  defp emit_conv(st, all_nodes, standalone_gemm?) do
    in_dims = Tuple.to_list(st.input_shape)
    ker_dims = Tuple.to_list(st.kernel_shape)
    out_dims = Tuple.to_list(st.out_shape)
    in_strides = Types.row_major_strides(st.input_shape)
    ker_strides = Types.row_major_strides(st.kernel_shape)
    out_strides = Types.row_major_strides(st.out_shape)
    rank = length(out_dims)
    spatial = rank - 2
    acc_type = Types.compute_type(st.type)
    zero = Types.format_literal(0, acc_type)

    [in_n_ax, in_c_ax | in_sp_axes] = st.input_permutation
    [ker_o_ax, ker_i_ax | ker_sp_axes] = st.kernel_permutation
    [out_n_ax, out_c_ax | out_sp_axes] = st.output_permutation

    c_out = Enum.at(ker_dims, ker_o_ax)
    c_in_g = Enum.at(ker_dims, ker_i_ax)
    n_out = Enum.at(out_dims, out_n_ax)
    ker_sp_dims = Enum.map(ker_sp_axes, &Enum.at(ker_dims, &1))
    ker_sp_strides = Types.row_major_strides(List.to_tuple(ker_sp_dims))
    ker_sp_size = Enum.reduce(ker_sp_dims, 1, &SymDim.mul(&2, &1))

    fg = st.feature_group_size
    bg = st.batch_group_size

    n_out_coord = Ops.coord_expr("_o", out_n_ax, out_dims, out_strides)
    co_coord = Ops.coord_expr("_o", out_c_ax, out_dims, out_strides)

    group_lines =
      cond do
        bg > 1 ->
          [
            "        var _co_per_bg = #{BufferPlan.to_mojo_int(c_out)} // #{bg}",
            "        var _bg_idx = _co // _co_per_bg",
            "        var _n_in = _bg_idx * #{BufferPlan.to_mojo_int(n_out)} + _n_out",
            "        var _ci_base = 0"
          ]

        fg > 1 ->
          [
            "        var _co_per_fg = #{BufferPlan.to_mojo_int(c_out)} // #{fg}",
            "        var _fg_idx = _co // _co_per_fg",
            "        var _n_in = _n_out",
            "        var _ci_base = _fg_idx * #{BufferPlan.to_mojo_int(c_in_g)}"
          ]

        true ->
          [
            "        var _n_in = _n_out",
            "        var _ci_base = 0"
          ]
      end

    out_sp_decls =
      Enum.map(0..(spatial - 1)//1, fn d ->
        c = Ops.coord_expr("_o", Enum.at(out_sp_axes, d), out_dims, out_strides)
        stride = Enum.at(st.strides, d)
        {pad_lo, _pad_hi} = Enum.at(st.padding, d)
        "        var _ob_#{d} = (#{c}) * #{stride} - (#{pad_lo})"
      end)

    in_n_s = BufferPlan.to_mojo_int(Enum.at(in_strides, in_n_ax))
    in_c_s = BufferPlan.to_mojo_int(Enum.at(in_strides, in_c_ax))
    ker_o_s = BufferPlan.to_mojo_int(Enum.at(ker_strides, ker_o_ax))
    ker_i_s = BufferPlan.to_mojo_int(Enum.at(ker_strides, ker_i_ax))

    sp_loop_lines =
      Enum.flat_map(0..(spatial - 1)//1, fn d ->
        kc = Ops.coord_expr("_ks", d, ker_sp_dims, ker_sp_strides)
        kdil = Enum.at(st.kernel_dilation, d)
        idil = Enum.at(st.input_dilation, d)
        in_ax = Enum.at(in_sp_axes, d)
        ker_ax = Enum.at(ker_sp_axes, d)
        in_d = BufferPlan.to_mojo_int(Enum.at(in_dims, in_ax))
        in_s = BufferPlan.to_mojo_int(Enum.at(in_strides, in_ax))
        ker_s = BufferPlan.to_mojo_int(Enum.at(ker_strides, ker_ax))
        pos = if kdil == 1, do: "_ob_#{d} + _kc_#{d}", else: "_ob_#{d} + _kc_#{d} * #{kdil}"

        k_line = "            var _kc_#{d} = #{kc}"
        k_off = "            _k_sp += _kc_#{d} * #{ker_s}"

        if idil == 1 do
          [
            k_line,
            k_off,
            "            var _ip_#{d} = #{pos}",
            "            if _ip_#{d} < 0 or _ip_#{d} >= #{in_d}:",
            "                _in_b = False",
            "            else:",
            "                _i_sp += _ip_#{d} * #{in_s}"
          ]
        else
          [
            k_line,
            k_off,
            "            var _ip_#{d} = #{pos}",
            "            if _ip_#{d} < 0 or (_ip_#{d} % #{idil}) != 0 or (_ip_#{d} // #{idil}) >= #{in_d}:",
            "                _in_b = False",
            "            else:",
            "                _i_sp += (_ip_#{d} // #{idil}) * #{in_s}"
          ]
        end
      end)

    in_val =
      Types.cast_expr(
        "b_#{st.input}[unsafe_offset=_i_base + _i_sp + _ci * #{in_c_s}]",
        st.input_type,
        acc_type
      )

    ker_val =
      Types.cast_expr(
        "b_#{st.kernel}[unsafe_offset=_k_base + _k_sp + _ci_g * #{ker_i_s}]",
        st.kernel_type,
        acc_type
      )

    out_val = Types.from_compute("_acc", st.type)

    elem_body =
      ([
         "        var _n_out = #{n_out_coord}",
         "        var _co = #{co_coord}"
       ] ++
         group_lines ++
         out_sp_decls ++
         [
           "        var _i_base = _n_in * #{in_n_s} + _ci_base * #{in_c_s}",
           "        var _k_base = _co * #{ker_o_s}",
           "        var _acc = #{zero}",
           "        for _ks in range(#{BufferPlan.to_mojo_int(ker_sp_size)}):",
           "            var _in_b = True",
           "            var _i_sp = 0",
           "            var _k_sp = 0"
         ] ++
         sp_loop_lines ++
         [
           "            if _in_b:",
           "                for _ci_g in range(#{BufferPlan.to_mojo_int(c_in_g)}):",
           "                    var _ci = _ci_g",
           "                    _acc = _acc + #{in_val} * #{ker_val}",
           "        b_#{st.out_node}[unsafe_offset=_o] = #{out_val}"
         ])
      |> Enum.join("\n")

    size_e = BufferPlan.to_mojo_int(st.size)
    total_macs = SymDim.mul(st.size, SymDim.mul(c_in_g, ker_sp_size))

    general_conv =
      if SymDim.static_int?(st.size) and st.size < 16 do
        """
            for _o in range(#{size_e}):
        #{elem_body}
        """
        |> String.trim_trailing()
      else
        par_cond =
          if SymDim.static_int?(total_macs) and total_macs >= 32_768 do
            "_csz_#{st.id} >= 16"
          else
            "_csz_#{st.id} >= 1024"
          end

        conv_elem_clean =
          elem_body
          |> String.split("\n")
          |> Enum.map_join("\n", fn line ->
            "    " <> String.replace_prefix(line, "        ", "")
          end)

        conv_par_body =
          """
          for _o in range(_rs, _re):
          #{conv_elem_clean}
          """
          |> String.trim_trailing()

        conv_par_block =
          emit_inline_par_dispatch(
            "cv_#{st.id}",
            all_nodes,
            [],
            conv_par_body,
            "_csz_#{st.id}",
            "max(4, _csz_#{st.id} // (_nw_cv_#{st.id} * 8))",
            "min(_dfm_nw, max(1, _csz_#{st.id} // 4))",
            par_cond,
            "        "
          )

        """
            var _csz_#{st.id} = #{size_e}
            if _csz_#{st.id} > 0:
        #{conv_par_block}
        """
        |> String.trim_trailing()
      end

    case cpu_conv_strategy(st) do
      {:depthwise_2d, info} ->
        emit_cpu_conv_depthwise_2d(st, info, all_nodes)

      {:depthwise_dw_2d, info} ->
        emit_cpu_conv_depthwise_dw_2d(st, info, all_nodes)

      {:dw_gemm, info} ->
        emit_cpu_conv_dw_gemm(st, info, all_nodes, general_conv, standalone_gemm?)

      {:dx_col2im, info} ->
        emit_cpu_conv_dx_col2im(st, info, all_nodes, general_conv, standalone_gemm?)

      {:im2col_matmul, info} ->
        emit_cpu_conv_im2col_matmul(st, info, all_nodes, general_conv, standalone_gemm?)

      :general ->
        "    # stage #{st.id}: conv\n" <> general_conv
    end
  end

  defp emit_cpu_conv_matmul_block(
         tag,
         type,
         transpose_b?,
         a_ptr,
         b_ptr,
         c_ptr,
         m_var,
         n_var,
         k_var,
         m_dim,
         n_dim,
         k_dim,
         ind,
         standalone_gemm?
       ) do
    dt = Types.mojo_dtype(type)
    tb_flag = if transpose_b?, do: "True", else: "False"

    if standalone_gemm? do
      "#{ind}_dfm_cpu_standalone_gemm[#{dt}, #{tb_flag}](#{a_ptr}, #{b_ptr}, #{c_ptr}, #{m_var}, #{n_var}, #{k_var}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx)"
    else
      b_dims = if transpose_b?, do: [n_dim, k_dim], else: [k_dim, n_dim]
      mm_direct = cpu_matmul_call(transpose_b?, "_ctc_#{tag}", "_cta_#{tag}", "_ctb_#{tag}")

      direct_mm_lines = fn inner_ind ->
        """
        #{inner_ind}var _cta_#{tag} = TileTensor(#{a_ptr}, #{BufferPlan.to_mojo_row_major([m_dim, k_dim])})
        #{inner_ind}var _ctb_#{tag} = TileTensor(#{b_ptr}, #{BufferPlan.to_mojo_row_major(b_dims)})
        #{inner_ind}var _ctc_#{tag} = TileTensor(#{c_ptr}, #{BufferPlan.to_mojo_row_major([m_dim, n_dim])})
        #{inner_ind}#{mm_direct}
        """
        |> String.trim_trailing()
      end

      case type do
        {:bf, 16} ->
          f32_call = cpu_matmul_call(transpose_b?, "_ctcf_#{tag}", "_ctaf_#{tag}", "_ctbf_#{tag}")

          """
          #{ind}comptime if CompilationTarget.is_macos() and CompilationTarget.is_apple_silicon():
          #{ind}    var _caf_#{tag} = _DfmCpuBuf[Float32](#{m_var} * #{k_var}, False)
          #{ind}    if _caf_#{tag}.addr == 0:
          #{ind}        return -1
          #{ind}    var _cbf_#{tag} = _DfmCpuBuf[Float32](#{k_var} * #{n_var}, False)
          #{ind}    if _cbf_#{tag}.addr == 0:
          #{ind}        return -1
          #{ind}    var _ccf_#{tag} = _DfmCpuBuf[Float32](#{m_var} * #{n_var}, False)
          #{ind}    if _ccf_#{tag}.addr == 0:
          #{ind}        return -1
          #{ind}    var _cap_#{tag} = _caf_#{tag}.ptr()
          #{ind}    var _cbp_#{tag} = _cbf_#{tag}.ptr()
          #{ind}    var _ccp_#{tag} = _ccf_#{tag}.ptr()
          #{ind}    _dfm_cpu_cast_pair_to_f32[#{dt}](#{a_ptr}, _cap_#{tag}, #{m_var} * #{k_var}, #{b_ptr}, _cbp_#{tag}, #{k_var} * #{n_var}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx)
          #{ind}    var _ctaf_#{tag} = TileTensor(_cap_#{tag}, #{BufferPlan.to_mojo_row_major([m_dim, k_dim])})
          #{ind}    var _ctbf_#{tag} = TileTensor(_cbp_#{tag}, #{BufferPlan.to_mojo_row_major(b_dims)})
          #{ind}    var _ctcf_#{tag} = TileTensor(_ccp_#{tag}, #{BufferPlan.to_mojo_row_major([m_dim, n_dim])})
          #{ind}    #{f32_call}
          #{ind}    _dfm_cpu_cast_from_f32[#{dt}](_ccp_#{tag}, #{c_ptr}, #{m_var} * #{n_var}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx)
          #{ind}    _ = _caf_#{tag}^
          #{ind}    _ = _cbf_#{tag}^
          #{ind}    _ = _ccf_#{tag}^
          #{ind}elif CompilationTarget.has_neon() and not CompilationTarget.is_macos():
          #{ind}    comptime if CompilationTarget._has_feature["bf16"]():
          #{ind}        if #{m_var} >= 4:
          #{ind}            _dfm_cpu_bf16_mmla_matmul[#{tb_flag}](#{a_ptr}, #{b_ptr}, #{c_ptr}, #{m_var}, #{n_var}, #{k_var}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx)
          #{ind}        else:
          #{direct_mm_lines.(ind <> "            ")}
          #{ind}    else:
          #{direct_mm_lines.(ind <> "        ")}
          #{ind}else:
          #{direct_mm_lines.(ind <> "    ")}
          """
          |> String.trim_trailing()

        {:f, 16} ->
          f32_call = cpu_matmul_call(transpose_b?, "_ctcf_#{tag}", "_ctaf_#{tag}", "_ctbf_#{tag}")

          """
          #{ind}comptime if CompilationTarget.is_macos() and CompilationTarget.is_apple_silicon():
          #{ind}    var _caf_#{tag} = _DfmCpuBuf[Float32](#{m_var} * #{k_var}, False)
          #{ind}    if _caf_#{tag}.addr == 0:
          #{ind}        return -1
          #{ind}    var _cbf_#{tag} = _DfmCpuBuf[Float32](#{k_var} * #{n_var}, False)
          #{ind}    if _cbf_#{tag}.addr == 0:
          #{ind}        return -1
          #{ind}    var _ccf_#{tag} = _DfmCpuBuf[Float32](#{m_var} * #{n_var}, False)
          #{ind}    if _ccf_#{tag}.addr == 0:
          #{ind}        return -1
          #{ind}    var _cap_#{tag} = _caf_#{tag}.ptr()
          #{ind}    var _cbp_#{tag} = _cbf_#{tag}.ptr()
          #{ind}    var _ccp_#{tag} = _ccf_#{tag}.ptr()
          #{ind}    _dfm_cpu_cast_pair_to_f32[#{dt}](#{a_ptr}, _cap_#{tag}, #{m_var} * #{k_var}, #{b_ptr}, _cbp_#{tag}, #{k_var} * #{n_var}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx)
          #{ind}    var _ctaf_#{tag} = TileTensor(_cap_#{tag}, #{BufferPlan.to_mojo_row_major([m_dim, k_dim])})
          #{ind}    var _ctbf_#{tag} = TileTensor(_cbp_#{tag}, #{BufferPlan.to_mojo_row_major(b_dims)})
          #{ind}    var _ctcf_#{tag} = TileTensor(_ccp_#{tag}, #{BufferPlan.to_mojo_row_major([m_dim, n_dim])})
          #{ind}    #{f32_call}
          #{ind}    _dfm_cpu_cast_from_f32[#{dt}](_ccp_#{tag}, #{c_ptr}, #{m_var} * #{n_var}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx)
          #{ind}    _ = _caf_#{tag}^
          #{ind}    _ = _cbf_#{tag}^
          #{ind}    _ = _ccf_#{tag}^
          #{ind}else:
          #{direct_mm_lines.(ind <> "    ")}
          """
          |> String.trim_trailing()

        {:f, 32} ->
          direct_mm_lines.(ind)
      end
    end
  end

  defp emit_cpu_ker_repack(src_ptr, dst_ptr, ker_layout, target_layout, co_v, ci_v, r_v, s_v, ind) do
    src_off =
      case ker_layout do
        :oihw -> "((_co_i * #{ci_v} + _ci_i) * #{r_v} + _kr_i) * #{s_v} + _ks_i"
        :iohw -> "((_ci_i * #{co_v} + _co_i) * #{r_v} + _kr_i) * #{s_v} + _ks_i"
        :ohwi -> "((_co_i * #{r_v} + _kr_i) * #{s_v} + _ks_i) * #{ci_v} + _ci_i"
        :ihwo -> "((_ci_i * #{r_v} + _kr_i) * #{s_v} + _ks_i) * #{co_v} + _co_i"
        :hwio -> "((_kr_i * #{s_v} + _ks_i) * #{ci_v} + _ci_i) * #{co_v} + _co_i"
        :hwoi -> "((_kr_i * #{s_v} + _ks_i) * #{co_v} + _co_i) * #{ci_v} + _ci_i"
      end

    dst_off =
      case target_layout do
        :oihw -> "((_co_i * #{ci_v} + _ci_i) * #{r_v} + _kr_i) * #{s_v} + _ks_i"
        :ohwi -> "((_co_i * #{r_v} + _kr_i) * #{s_v} + _ks_i) * #{ci_v} + _ci_i"
        :hwio -> "((_kr_i * #{s_v} + _ks_i) * #{ci_v} + _ci_i) * #{co_v} + _co_i"
      end

    """
    #{ind}for _co_i in range(#{co_v}):
    #{ind}    for _ci_i in range(#{ci_v}):
    #{ind}        for _kr_i in range(#{r_v}):
    #{ind}            for _ks_i in range(#{s_v}):
    #{ind}                #{dst_ptr}[unsafe_offset=#{dst_off}] = #{src_ptr}[unsafe_offset=#{src_off}]
    """
    |> String.trim_trailing()
  end

  defp emit_cpu_nhwc_nchw_slice_par(
         tag,
         all_nodes,
         sc,
         src_ptr,
         dst_ptr,
         c_v,
         hw_v,
         to_nchw?,
         ind
       ) do
    {body, par_dim, min_chunk} =
      if to_nchw? do
        # Contiguous write along spatial p for each channel c in [rs, re)
        {
          """
          for _c in range(_rs, _re):
              var _db = _c * _thw_#{tag}
              for _p in range(_thw_#{tag}):
                  _tdst_#{tag}[unsafe_offset=_db + _p] = _tsrc_#{tag}[unsafe_offset=_p * _tc_#{tag} + _c]
          """
          |> String.trim_trailing(),
          "_tc_#{tag}",
          "2"
        }
      else
        # Contiguous write along channel c for each spatial position p in [rs, re)
        {
          """
          for _p in range(_rs, _re):
              var _dp = _p * _tc_#{tag}
              for _c in range(_tc_#{tag}):
                  _tdst_#{tag}[unsafe_offset=_dp + _c] = _tsrc_#{tag}[unsafe_offset=_c * _thw_#{tag} + _p]
          """
          |> String.trim_trailing(),
          "_thw_#{tag}",
          "16"
        }
      end

    emit_inline_par_dispatch(
      tag,
      all_nodes,
      [
        {"_tsrc_#{tag}", {:ptr, sc}},
        {"_tdst_#{tag}", {:ptr, sc}},
        {"_tc_#{tag}", :int},
        {"_thw_#{tag}", :int}
      ],
      body,
      par_dim,
      "max(#{min_chunk}, #{par_dim} // (_nw_#{tag} * 4))",
      "min(_dfm_nw, max(1, #{par_dim} // #{min_chunk}))",
      "#{par_dim} >= #{min_chunk} * 2 and _tc_#{tag} * _thw_#{tag} >= 16384",
      ind
    )
    |> then(fn par ->
      """
      #{ind}var _tsrc_#{tag} = #{src_ptr}
      #{ind}var _tdst_#{tag} = #{dst_ptr}
      #{ind}var _tc_#{tag} = #{c_v}
      #{ind}var _thw_#{tag} = #{hw_v}
      #{par}
      """
      |> String.trim_trailing()
    end)
  end

  defp emit_cpu_conv_depthwise_2d(st, info, all_nodes) do
    dt = Types.mojo_dtype(st.type)
    n_e = BufferPlan.to_mojo_int(info.n)
    c_e = BufferPlan.to_mojo_int(info.c)
    hin_e = BufferPlan.to_mojo_int(info.h_in)
    win_e = BufferPlan.to_mojo_int(info.w_in)
    r_e = BufferPlan.to_mojo_int(info.r)
    s_e = BufferPlan.to_mojo_int(info.s)
    oh_e = BufferPlan.to_mojo_int(info.oh)
    ow_e = BufferPlan.to_mojo_int(info.ow)

    ker_val = fn krs_expr ->
      off =
        if info.ker_rs_c?,
          do: "(#{krs_expr}) * _dwc_#{st.id} + _c",
          else: "_c * _dwrs_#{st.id} + (#{krs_expr})"

      Types.cast_expr("b_#{st.kernel}[unsafe_offset=#{off}]", st.type, {:f, 32})
    end

    if info.in_nchw? do
      inner_w =
        if info.sw == 1 and info.id_w == 1 do
          """
          var _iw0 = _ks * #{info.dw} - (#{info.pw})
          var _ow_lo = max(0, -_iw0)
          var _ow_hi = min(_dwow_#{st.id}, _dwwin_#{st.id} - _iw0)
          if _ow_lo < _ow_hi:
              var _w_f = #{ker_val.("_kr * _dws_#{st.id} + _ks")}
              var _w_v = SIMD[DType.float32, _VW](_w_f)
              var _in_row = _in_plane + _iy * _dwwin_#{st.id} + _iw0
              var _ox = _ow_lo
              while _ox + _VW <= _ow_hi:
                  var _iv = b_#{st.input}.unsafe_load[width=_VW](_in_row + _ox).cast[DType.float32]()
                  var _ov = _row_acc.unsafe_load[width=_VW](_ox)
                  _row_acc.unsafe_store[width=_VW](_ox, _ov + _iv * _w_v)
                  _ox += _VW
              while _ox < _ow_hi:
                  _row_acc[unsafe_offset=_ox] = _row_acc[unsafe_offset=_ox] + #{Types.cast_expr("b_#{st.input}[unsafe_offset=_in_row + _ox]", st.type, {:f, 32})} * _w_f
                  _ox += 1
          """
          |> String.trim_trailing()
        else
          w_cond =
            if info.id_w == 1 do
              """
              var _ix = _ox * #{info.sw} - (#{info.pw}) + _ks * #{info.dw}
              if _ix >= 0 and _ix < _dwwin_#{st.id}:
                  _row_acc[unsafe_offset=_ox] = _row_acc[unsafe_offset=_ox] + #{Types.cast_expr("b_#{st.input}[unsafe_offset=_in_row + _ix]", st.type, {:f, 32})} * _w_f
              """
              |> String.trim_trailing()
            else
              """
              var _pos_w = _ox * #{info.sw} - (#{info.pw}) + _ks * #{info.dw}
              if _pos_w >= 0 and (_pos_w % #{info.id_w}) == 0:
                  var _ix = _pos_w // #{info.id_w}
                  if _ix < _dwwin_#{st.id}:
                      _row_acc[unsafe_offset=_ox] = _row_acc[unsafe_offset=_ox] + #{Types.cast_expr("b_#{st.input}[unsafe_offset=_in_row + _ix]", st.type, {:f, 32})} * _w_f
              """
              |> String.trim_trailing()
            end

          """
          var _w_f = #{ker_val.("_kr * _dws_#{st.id} + _ks")}
          var _in_row = _in_plane + _iy * _dwwin_#{st.id}
          for _ox in range(_dwow_#{st.id}):
          #{indent_cpu_lines(w_cond, "    ")}
          """
          |> String.trim_trailing()
        end

      h_body =
        if info.id_h == 1 do
          """
          for _kr in range(_dwr_#{st.id}):
              var _iy = _oy * #{info.sh} - (#{info.ph}) + _kr * #{info.dh}
              if _iy >= 0 and _iy < _dwhin_#{st.id}:
                  for _ks in range(_dws_#{st.id}):
          #{indent_cpu_lines(inner_w, "            ")}
          """
          |> String.trim_trailing()
        else
          """
          for _kr in range(_dwr_#{st.id}):
              var _pos_h = _oy * #{info.sh} - (#{info.ph}) + _kr * #{info.dh}
              if _pos_h >= 0 and (_pos_h % #{info.id_h}) == 0:
                  var _iy = _pos_h // #{info.id_h}
                  if _iy < _dwhin_#{st.id}:
                      for _ks in range(_dws_#{st.id}):
          #{indent_cpu_lines(inner_w, "                ")}
          """
          |> String.trim_trailing()
        end

      par_body =
        """
        comptime _VW = simd_width_of[DType.float32]()
        var _acc_stk = stack_allocation[256, Float32]()
        var _acc_heap = _DfmCpuBuf[Float32]()
        var _row_acc = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(_acc_stk))
        if _dwow_#{st.id} > 256:
            _acc_heap = _DfmCpuBuf[Float32](_dwow_#{st.id}, False)
            if _acc_heap.addr == 0:
                _dwerr_p_#{st.id}[].store(Int64(1))
                return
            _row_acc = _acc_heap.ptr()
        for _nc in range(_rs, _re):
            var _c = _nc % _dwc_#{st.id}
            var _in_plane = _nc * _dwin_hw_#{st.id}
            var _out_plane = _nc * _dwout_hw_#{st.id}
            for _oy in range(_dwoh_#{st.id}):
                for _ox in range(_dwow_#{st.id}):
                    _row_acc[unsafe_offset=_ox] = Float32(0.0)
        #{indent_cpu_lines(h_body, "        ")}
                var _out_row = _out_plane + _oy * _dwow_#{st.id}
                var _ox = 0
                while _ox + _VW <= _dwow_#{st.id}:
                    b_#{st.out_node}.unsafe_store[width=_VW](_out_row + _ox, _row_acc.unsafe_load[width=_VW](_ox).cast[#{dt}]())
                    _ox += _VW
                while _ox < _dwow_#{st.id}:
                    b_#{st.out_node}[unsafe_offset=_out_row + _ox] = #{Types.cast_expr("_row_acc[unsafe_offset=_ox]", {:f, 32}, st.type)}
                    _ox += 1
        _ = _acc_heap^
        """
        |> String.trim_trailing()

      par_block =
        emit_inline_par_dispatch(
          "dw2d_#{st.id}",
          all_nodes,
          [
            {"_dwerr_p_#{st.id}", {:ptr, "Atomic[Int64]"}},
            {"_dwc_#{st.id}", :int},
            {"_dwhin_#{st.id}", :int},
            {"_dwwin_#{st.id}", :int},
            {"_dwr_#{st.id}", :int},
            {"_dws_#{st.id}", :int},
            {"_dwrs_#{st.id}", :int},
            {"_dwoh_#{st.id}", :int},
            {"_dwow_#{st.id}", :int},
            {"_dwin_hw_#{st.id}", :int},
            {"_dwout_hw_#{st.id}", :int}
          ],
          par_body,
          "_dwnc_#{st.id}",
          "max(1, _dwnc_#{st.id} // (_nw_dw2d_#{st.id} * 4))",
          "min(_dfm_nw, max(1, _dwnc_#{st.id}))",
          "_dwnc_#{st.id} >= 4 and _dwnc_#{st.id} * _dwout_hw_#{st.id} * _dwrs_#{st.id} >= 16384",
          "        "
        )

      """
          # stage #{st.id}: conv2d depthwise (parallel SIMD NCHW)
          var _dwn_#{st.id} = #{n_e}
          var _dwc_#{st.id} = #{c_e}
          var _dwhin_#{st.id} = #{hin_e}
          var _dwwin_#{st.id} = #{win_e}
          var _dwr_#{st.id} = #{r_e}
          var _dws_#{st.id} = #{s_e}
          var _dwrs_#{st.id} = _dwr_#{st.id} * _dws_#{st.id}
          var _dwoh_#{st.id} = #{oh_e}
          var _dwow_#{st.id} = #{ow_e}
          var _dwin_hw_#{st.id} = _dwhin_#{st.id} * _dwwin_#{st.id}
          var _dwout_hw_#{st.id} = _dwoh_#{st.id} * _dwow_#{st.id}
          var _dwnc_#{st.id} = _dwn_#{st.id} * _dwc_#{st.id}
          if _dwnc_#{st.id} > 0 and _dwout_hw_#{st.id} > 0:
              var _dwerr_#{st.id} = Atomic[Int64](0)
              var _dwerr_p_#{st.id} = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=Int(Pointer(to=_dwerr_#{st.id})))
      #{par_block}
              if _dwerr_#{st.id}.load() != 0:
                  return -1
      """
      |> String.trim_trailing()
    else
      # NHWC depthwise: parallel over N * OH * OW with FP32 accum across C
      w_loop =
        if info.id_w == 1 do
          """
          for _ks in range(_dws_#{st.id}):
              var _ix = _ox * #{info.sw} - (#{info.pw}) + _ks * #{info.dw}
              if _ix >= 0 and _ix < _dwwin_#{st.id}:
                  var _in_off = ((_n_i * _dwhin_#{st.id} + _iy) * _dwwin_#{st.id} + _ix) * _dwc_#{st.id}
                  var _krs = _kr * _dws_#{st.id} + _ks
                  for _c in range(_dwc_#{st.id}):
                      _c_acc[unsafe_offset=_c] = _c_acc[unsafe_offset=_c] + #{Types.cast_expr("b_#{st.input}[unsafe_offset=_in_off + _c]", st.type, {:f, 32})} * #{ker_val.("_krs")}
          """
          |> String.trim_trailing()
        else
          """
          for _ks in range(_dws_#{st.id}):
              var _pos_w = _ox * #{info.sw} - (#{info.pw}) + _ks * #{info.dw}
              if _pos_w >= 0 and (_pos_w % #{info.id_w}) == 0:
                  var _ix = _pos_w // #{info.id_w}
                  if _ix < _dwwin_#{st.id}:
                      var _in_off = ((_n_i * _dwhin_#{st.id} + _iy) * _dwwin_#{st.id} + _ix) * _dwc_#{st.id}
                      var _krs = _kr * _dws_#{st.id} + _ks
                      for _c in range(_dwc_#{st.id}):
                          _c_acc[unsafe_offset=_c] = _c_acc[unsafe_offset=_c] + #{Types.cast_expr("b_#{st.input}[unsafe_offset=_in_off + _c]", st.type, {:f, 32})} * #{ker_val.("_krs")}
          """
          |> String.trim_trailing()
        end

      h_body =
        if info.id_h == 1 do
          """
          for _kr in range(_dwr_#{st.id}):
              var _iy = _oy * #{info.sh} - (#{info.ph}) + _kr * #{info.dh}
              if _iy >= 0 and _iy < _dwhin_#{st.id}:
          #{indent_cpu_lines(w_loop, "        ")}
          """
          |> String.trim_trailing()
        else
          """
          for _kr in range(_dwr_#{st.id}):
              var _pos_h = _oy * #{info.sh} - (#{info.ph}) + _kr * #{info.dh}
              if _pos_h >= 0 and (_pos_h % #{info.id_h}) == 0:
                  var _iy = _pos_h // #{info.id_h}
                  if _iy < _dwhin_#{st.id}:
          #{indent_cpu_lines(w_loop, "            ")}
          """
          |> String.trim_trailing()
        end

      par_body =
        """
        var _acc_stk = stack_allocation[256, Float32]()
        var _acc_heap = _DfmCpuBuf[Float32]()
        var _c_acc = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(_acc_stk))
        if _dwc_#{st.id} > 256:
            _acc_heap = _DfmCpuBuf[Float32](_dwc_#{st.id}, False)
            if _acc_heap.addr == 0:
                _dwerr_p_#{st.id}[].store(Int64(1))
                return
            _c_acc = _acc_heap.ptr()
        for _nhw in range(_rs, _re):
            var _ox = _nhw % _dwow_#{st.id}
            var _t1 = _nhw // _dwow_#{st.id}
            var _oy = _t1 % _dwoh_#{st.id}
            var _n_i = _t1 // _dwoh_#{st.id}
            for _c in range(_dwc_#{st.id}):
                _c_acc[unsafe_offset=_c] = Float32(0.0)
        #{indent_cpu_lines(h_body, "    ")}
            var _out_off = _nhw * _dwc_#{st.id}
            for _c in range(_dwc_#{st.id}):
                b_#{st.out_node}[unsafe_offset=_out_off + _c] = #{Types.cast_expr("_c_acc[unsafe_offset=_c]", {:f, 32}, st.type)}
        _ = _acc_heap^
        """
        |> String.trim_trailing()

      par_block =
        emit_inline_par_dispatch(
          "dw2d_#{st.id}",
          all_nodes,
          [
            {"_dwerr_p_#{st.id}", {:ptr, "Atomic[Int64]"}},
            {"_dwc_#{st.id}", :int},
            {"_dwhin_#{st.id}", :int},
            {"_dwwin_#{st.id}", :int},
            {"_dwr_#{st.id}", :int},
            {"_dws_#{st.id}", :int},
            {"_dwrs_#{st.id}", :int},
            {"_dwoh_#{st.id}", :int},
            {"_dwow_#{st.id}", :int}
          ],
          par_body,
          "_dwnhw_#{st.id}",
          "max(8, _dwnhw_#{st.id} // (_nw_dw2d_#{st.id} * 8))",
          "min(_dfm_nw, max(1, _dwnhw_#{st.id} // 8))",
          "_dwnhw_#{st.id} >= 16 and _dwnhw_#{st.id} * _dwc_#{st.id} * _dwrs_#{st.id} >= 16384",
          "        "
        )

      """
          # stage #{st.id}: conv2d depthwise (parallel NHWC)
          var _dwn_#{st.id} = #{n_e}
          var _dwc_#{st.id} = #{c_e}
          var _dwhin_#{st.id} = #{hin_e}
          var _dwwin_#{st.id} = #{win_e}
          var _dwr_#{st.id} = #{r_e}
          var _dws_#{st.id} = #{s_e}
          var _dwrs_#{st.id} = _dwr_#{st.id} * _dws_#{st.id}
          var _dwoh_#{st.id} = #{oh_e}
          var _dwow_#{st.id} = #{ow_e}
          var _dwnhw_#{st.id} = _dwn_#{st.id} * _dwoh_#{st.id} * _dwow_#{st.id}
          if _dwnhw_#{st.id} > 0 and _dwc_#{st.id} > 0:
              var _dwerr_#{st.id} = Atomic[Int64](0)
              var _dwerr_p_#{st.id} = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=Int(Pointer(to=_dwerr_#{st.id})))
      #{par_block}
              if _dwerr_#{st.id}.load() != 0:
                  return -1
      """
      |> String.trim_trailing()
    end
  end

  defp emit_cpu_conv_depthwise_dw_2d(st, info, all_nodes) do
    n_e = BufferPlan.to_mojo_int(info.n_batch)
    c_e = BufferPlan.to_mojo_int(info.c)
    hin_e = BufferPlan.to_mojo_int(info.h_in)
    win_e = BufferPlan.to_mojo_int(info.w_in)
    hg_e = BufferPlan.to_mojo_int(info.h_g)
    wg_e = BufferPlan.to_mojo_int(info.w_g)
    r_e = BufferPlan.to_mojo_int(info.r)
    s_e = BufferPlan.to_mojo_int(info.s)

    out_off_expr =
      if info.out_hwoi?,
        do: "_krs * _dwdw_c_#{st.id} + _c",
        else: "_c * _dwdw_rs_#{st.id} + _krs"

    inner_dot =
      cond do
        not info.nhwc? and info.dw == 1 ->
          """
          var _in_row = (_n_i * _dwdw_c_#{st.id} + _c) * _dwdw_inhw_#{st.id} + _ih * _dwdw_win_#{st.id} + _base_w
          var _g_row = (_n_i * _dwdw_c_#{st.id} + _c) * _dwdw_ghw_#{st.id} + _gh * _dwdw_wg_#{st.id}
          var _gw = _gw_lo
          while _gw + _VW <= _gw_hi:
              var _xv = b_#{st.input}.unsafe_load[width=_VW](_in_row + _gw).cast[DType.float32]()
              var _gv = b_#{st.kernel}.unsafe_load[width=_VW](_g_row + _gw).cast[DType.float32]()
              _vacc = _vacc + _xv * _gv
              _gw += _VW
          while _gw < _gw_hi:
              _acc += #{Types.cast_expr("b_#{st.input}[unsafe_offset=_in_row + _gw]", st.type, {:f, 32})} * #{Types.cast_expr("b_#{st.kernel}[unsafe_offset=_g_row + _gw]", st.type, {:f, 32})}
              _gw += 1
          """
          |> String.trim_trailing()

        not info.nhwc? ->
          """
          var _in_row = (_n_i * _dwdw_c_#{st.id} + _c) * _dwdw_inhw_#{st.id} + _ih * _dwdw_win_#{st.id}
          var _g_row = (_n_i * _dwdw_c_#{st.id} + _c) * _dwdw_ghw_#{st.id} + _gh * _dwdw_wg_#{st.id}
          for _gw in range(_gw_lo, _gw_hi):
              var _iw = _base_w + _gw * #{info.dw}
              _acc += #{Types.cast_expr("b_#{st.input}[unsafe_offset=_in_row + _iw]", st.type, {:f, 32})} * #{Types.cast_expr("b_#{st.kernel}[unsafe_offset=_g_row + _gw]", st.type, {:f, 32})}
          """
          |> String.trim_trailing()

        true ->
          """
          var _in_row = (_n_i * _dwdw_hin_#{st.id} + _ih) * _dwdw_win_#{st.id} * _dwdw_c_#{st.id} + _c
          var _g_row = (_n_i * _dwdw_hg_#{st.id} + _gh) * _dwdw_wg_#{st.id} * _dwdw_c_#{st.id} + _c
          for _gw in range(_gw_lo, _gw_hi):
              var _iw = _base_w + _gw * #{info.dw}
              _acc += #{Types.cast_expr("b_#{st.input}[unsafe_offset=_in_row + _iw * _dwdw_c_#{st.id}]", st.type, {:f, 32})} * #{Types.cast_expr("b_#{st.kernel}[unsafe_offset=_g_row + _gw * _dwdw_c_#{st.id}]", st.type, {:f, 32})}
          """
          |> String.trim_trailing()
      end

    par_body =
      """
      comptime _VW = simd_width_of[DType.float32]()
      for _idx in range(_rs, _re):
          var _c = _idx // _dwdw_rs_#{st.id}
          var _krs = _idx % _dwdw_rs_#{st.id}
          var _kr = _krs // _dwdw_s_#{st.id}
          var _ks = _krs % _dwdw_s_#{st.id}
          var _base_h = _kr * #{info.sh} - (#{info.ph})
          var _base_w = _ks * #{info.sw} - (#{info.pw})
          var _gh_lo = 0
          if _base_h < 0:
              _gh_lo = (-_base_h + #{info.dh} - 1) // #{info.dh}
          var _gh_hi = _dwdw_hg_#{st.id}
          var _h_rem = _dwdw_hin_#{st.id} - _base_h
          if _h_rem <= 0:
              _gh_hi = 0
          else:
              var _h_cap = (_h_rem + #{info.dh} - 1) // #{info.dh}
              if _h_cap < _gh_hi:
                  _gh_hi = _h_cap
          var _gw_lo = 0
          if _base_w < 0:
              _gw_lo = (-_base_w + #{info.dw} - 1) // #{info.dw}
          var _gw_hi = _dwdw_wg_#{st.id}
          var _w_rem = _dwdw_win_#{st.id} - _base_w
          if _w_rem <= 0:
              _gw_hi = 0
          else:
              var _w_cap = (_w_rem + #{info.dw} - 1) // #{info.dw}
              if _w_cap < _gw_hi:
                  _gw_hi = _w_cap
          var _acc = Float32(0.0)
          var _vacc = SIMD[DType.float32, _VW](0.0)
          if _gh_hi > _gh_lo and _gw_hi > _gw_lo:
              for _n_i in range(_dwdw_n_#{st.id}):
                  for _gh in range(_gh_lo, _gh_hi):
                      var _ih = _base_h + _gh * #{info.dh}
      #{indent_cpu_lines(inner_dot, "                ")}
          _acc += _vacc.reduce_add()
          b_#{st.out_node}[unsafe_offset=#{out_off_expr}] = #{Types.cast_expr("_acc", {:f, 32}, st.type)}
      """
      |> String.trim_trailing()

    par_block =
      emit_inline_par_dispatch(
        "dwdw_#{st.id}",
        all_nodes,
        [
          {"_dwdw_n_#{st.id}", :int},
          {"_dwdw_c_#{st.id}", :int},
          {"_dwdw_hin_#{st.id}", :int},
          {"_dwdw_win_#{st.id}", :int},
          {"_dwdw_hg_#{st.id}", :int},
          {"_dwdw_wg_#{st.id}", :int},
          {"_dwdw_s_#{st.id}", :int},
          {"_dwdw_rs_#{st.id}", :int},
          {"_dwdw_inhw_#{st.id}", :int},
          {"_dwdw_ghw_#{st.id}", :int}
        ],
        par_body,
        "_dwdw_tot_#{st.id}",
        "max(1, _dwdw_tot_#{st.id} // (_nw_dwdw_#{st.id} * 4))",
        "min(_dfm_nw, max(1, _dwdw_tot_#{st.id}))",
        "_dwdw_tot_#{st.id} >= 8 and _dwdw_n_#{st.id} * _dwdw_ghw_#{st.id} >= 256",
        "        "
      )

    """
        # stage #{st.id}: conv2d depthwise dw (parallel SIMD)
        var _dwdw_n_#{st.id} = #{n_e}
        var _dwdw_c_#{st.id} = #{c_e}
        var _dwdw_hin_#{st.id} = #{hin_e}
        var _dwdw_win_#{st.id} = #{win_e}
        var _dwdw_hg_#{st.id} = #{hg_e}
        var _dwdw_wg_#{st.id} = #{wg_e}
        var _dwdw_r_#{st.id} = #{r_e}
        var _dwdw_s_#{st.id} = #{s_e}
        var _dwdw_rs_#{st.id} = _dwdw_r_#{st.id} * _dwdw_s_#{st.id}
        var _dwdw_inhw_#{st.id} = _dwdw_hin_#{st.id} * _dwdw_win_#{st.id}
        var _dwdw_ghw_#{st.id} = _dwdw_hg_#{st.id} * _dwdw_wg_#{st.id}
        var _dwdw_tot_#{st.id} = _dwdw_c_#{st.id} * _dwdw_rs_#{st.id}
        if _dwdw_tot_#{st.id} > 0:
    #{par_block}
    """
    |> String.trim_trailing()
  end

  defp emit_cpu_conv_dw_gemm(st, info, all_nodes, general_conv, standalone_gemm?) do
    sc = Types.mojo_scalar(st.type)
    dt = Types.mojo_dtype(st.type)
    bw = Types.byte_width(st.type)
    zero_sc = Types.format_literal(0, st.type)

    n_e = BufferPlan.to_mojo_int(info.n_batch)
    g_cnt = info.g_cnt
    ci_g_w = info.c_in_g_w
    ci_tot = info.c_in_total
    co_tot = info.c_out_total
    co_g = info.c_out_g
    hin_e = BufferPlan.to_mojo_int(info.h_in)
    win_e = BufferPlan.to_mojo_int(info.w_in)
    hg_e = BufferPlan.to_mojo_int(info.h_g)
    wg_e = BufferPlan.to_mojo_int(info.w_g)
    r_e = BufferPlan.to_mojo_int(info.r)
    s_e = BufferPlan.to_mojo_int(info.s)
    p_e = BufferPlan.to_mojo_int(info.p_hw)
    kcol_e = BufferPlan.to_mojo_int(info.k_col)

    x_ptr_var = if info.nhwc?, do: "_dwx_nchw_#{st.id}", else: "b_#{st.input}"
    g_ptr_var = if info.nhwc?, do: "_dwg_nchw_#{st.id}", else: "b_#{st.kernel}"
    out_oihw_var = if info.nhwc?, do: "_dwo_oihw_#{st.id}", else: "b_#{st.out_node}"

    im2col_block =
      if info.is_1x1_direct? do
        ""
      else
        gw_inner =
          if info.dw == 1 do
            """
            var _iw0 = _ks_i * #{info.sw} - (#{info.pw})
            var _gw_lo = max(0, -_iw0)
            var _gw_hi = min(_dwwg_#{st.id}, _dwwin_#{st.id} - _iw0)
            if _gw_lo > _dwwg_#{st.id}:
                _gw_lo = _dwwg_#{st.id}
            if _gw_hi < _gw_lo:
                _gw_hi = _gw_lo
            for _gw_i in range(0, _gw_lo):
                _dwcol_#{st.id}[unsafe_offset=_cdst + _gw_i] = #{zero_sc}
            var _src_base = _in_ch_base + _ih * _dwwin_#{st.id} + _iw0
            var _cnt_mid = _gw_hi - _gw_lo
            var _j = 0
            while _j + _VW_#{st.id} <= _cnt_mid:
                var _vv = _dwx_src_#{st.id}.unsafe_load[width=_VW_#{st.id}](_src_base + _gw_lo + _j)
                _dwcol_#{st.id}.unsafe_store[width=_VW_#{st.id}](_cdst + _gw_lo + _j, _vv)
                _j += _VW_#{st.id}
            while _j < _cnt_mid:
                _dwcol_#{st.id}[unsafe_offset=_cdst + _gw_lo + _j] = _dwx_src_#{st.id}[unsafe_offset=_src_base + _gw_lo + _j]
                _j += 1
            for _gw_i in range(_gw_hi, _dwwg_#{st.id}):
                _dwcol_#{st.id}[unsafe_offset=_cdst + _gw_i] = #{zero_sc}
            """
            |> String.trim_trailing()
          else
            """
            var _in_row = _in_ch_base + _ih * _dwwin_#{st.id}
            for _gw_i in range(_dwwg_#{st.id}):
                var _iw = _ks_i * #{info.sw} - (#{info.pw}) + _gw_i * #{info.dw}
                if _iw >= 0 and _iw < _dwwin_#{st.id}:
                    _dwcol_#{st.id}[unsafe_offset=_cdst + _gw_i] = _dwx_src_#{st.id}[unsafe_offset=_in_row + _iw]
                else:
                    _dwcol_#{st.id}[unsafe_offset=_cdst + _gw_i] = #{zero_sc}
            """
            |> String.trim_trailing()
          end

        im2col_par_body =
          """
          comptime _VW_#{st.id} = simd_width_of[#{dt}]()
          for _row in range(_rs, _re):
              var _ci_i = _row // _dwrs_#{st.id}
              var _krem = _row % _dwrs_#{st.id}
              var _kr_i = _krem // _dws_#{st.id}
              var _ks_i = _krem % _dws_#{st.id}
              var _in_ch_base = _bn_in_#{st.id} + _ci_i * _dwin_hw_#{st.id}
              var _col_row_base = _row * _dwp_#{st.id}
              for _gh_i in range(_dwhg_#{st.id}):
                  var _ih = _kr_i * #{info.sh} - (#{info.ph}) + _gh_i * #{info.dh}
                  var _cdst = _col_row_base + _gh_i * _dwwg_#{st.id}
                  if _ih < 0 or _ih >= _dwhin_#{st.id}:
                      for _gw_i in range(_dwwg_#{st.id}):
                          _dwcol_#{st.id}[unsafe_offset=_cdst + _gw_i] = #{zero_sc}
                  else:
          #{indent_cpu_lines(gw_inner, "            ")}
          """
          |> String.trim_trailing()

        emit_inline_par_dispatch(
          "dwic_#{st.id}",
          all_nodes,
          [
            {"_dwx_src_#{st.id}", {:ptr, sc}},
            {"_dwcol_#{st.id}", {:ptr, sc}},
            {"_bn_in_#{st.id}", :int},
            {"_dwrs_#{st.id}", :int},
            {"_dws_#{st.id}", :int},
            {"_dwin_hw_#{st.id}", :int},
            {"_dwp_#{st.id}", :int},
            {"_dwhg_#{st.id}", :int},
            {"_dwwg_#{st.id}", :int},
            {"_dwhin_#{st.id}", :int},
            {"_dwwin_#{st.id}", :int}
          ],
          im2col_par_body,
          "_dwrows_#{st.id}",
          "max(2, _dwrows_#{st.id} // (_nw_dwic_#{st.id} * 4))",
          "min(_dfm_nw, max(1, _dwrows_#{st.id} // 2))",
          "_dwrows_#{st.id} >= 8 and _dwrows_#{st.id} * _dwp_#{st.id} >= 16384",
          "            "
        )
      end

    mm_block =
      emit_cpu_conv_matmul_block(
        "dw_#{st.id}",
        st.type,
        true,
        "_dwg_ptr_#{st.id}",
        "_dwcol_g_#{st.id}",
        "_dwpart_g_#{st.id}",
        "_dwcog_#{st.id}",
        "_dwkcol_#{st.id}",
        "_dwp_#{st.id}",
        co_g,
        info.k_col,
        info.p_hw,
        "                ",
        standalone_gemm?
      )

    {nhwc_alloc, nhwc_per_batch, nhwc_post} =
      if info.nhwc? do
        post_perm =
          if info.out_hwoi? do
            emit_cpu_ker_repack(
              out_oihw_var,
              "b_#{st.out_node}",
              :oihw,
              :hwio,
              "#{co_tot}",
              "#{ci_g_w}",
              "_dwr_#{st.id}",
              "_dws_#{st.id}",
              "        "
            )
          else
            emit_cpu_ker_repack(
              out_oihw_var,
              "b_#{st.out_node}",
              :oihw,
              :ohwi,
              "#{co_tot}",
              "#{ci_g_w}",
              "_dwr_#{st.id}",
              "_dws_#{st.id}",
              "        "
            )
          end

        {
          """
                  var _dwx_buf_#{st.id} = _DfmCpuBuf[#{sc}](#{ci_tot} * _dwin_hw_#{st.id}, False)
                  if _dwx_buf_#{st.id}.addr == 0:
                      return -1
                  var _dwg_buf_#{st.id} = _DfmCpuBuf[#{sc}](#{co_tot} * _dwp_#{st.id}, False)
                  if _dwg_buf_#{st.id}.addr == 0:
                      return -1
                  var _dwo_buf_#{st.id} = _DfmCpuBuf[#{sc}](_dwelems_#{st.id}, False)
                  if _dwo_buf_#{st.id}.addr == 0:
                      return -1
                  var _dwx_nchw_#{st.id} = _dwx_buf_#{st.id}.ptr()
                  var _dwg_nchw_#{st.id} = _dwg_buf_#{st.id}.ptr()
                  var _dwo_oihw_#{st.id} = _dwo_buf_#{st.id}.ptr()
          """
          |> String.trim_trailing(),
          """
                      var _dwx_sl_in_#{st.id} = Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(b_#{st.input}) + _bn_#{st.id} * #{ci_tot} * _dwin_hw_#{st.id} * #{bw})
                      var _dwg_sl_in_#{st.id} = Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(b_#{st.kernel}) + _bn_#{st.id} * #{co_tot} * _dwp_#{st.id} * #{bw})
          """ <>
            emit_cpu_nhwc_nchw_slice_par(
              "dwxtr_#{st.id}",
              all_nodes,
              sc,
              "_dwx_sl_in_#{st.id}",
              "_dwx_nchw_#{st.id}",
              "#{ci_tot}",
              "_dwin_hw_#{st.id}",
              true,
              "            "
            ) <>
            "\n" <>
            emit_cpu_nhwc_nchw_slice_par(
              "dwgtr_#{st.id}",
              all_nodes,
              sc,
              "_dwg_sl_in_#{st.id}",
              "_dwg_nchw_#{st.id}",
              "#{co_tot}",
              "_dwp_#{st.id}",
              true,
              "            "
            ),
          post_perm
        }
      else
        {"", "", ""}
      end

    {col_alloc, col_ptr_setup} =
      if info.is_1x1_direct? do
        col_ptr_line =
          if info.nhwc? do
            "            var _dwcol_#{st.id} = #{x_ptr_var}"
          else
            "            var _dwcol_#{st.id} = Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(#{x_ptr_var}) + _bn_#{st.id} * #{ci_tot} * _dwp_#{st.id} * #{bw})"
          end

        {"", col_ptr_line}
      else
        bn_in_expr = if info.nhwc?, do: "0", else: "_bn_#{st.id} * #{ci_tot} * _dwin_hw_#{st.id}"

        {
          """
                  var _dwcol_buf_#{st.id} = _DfmCpuBuf[#{sc}](_dwrows_#{st.id} * _dwp_#{st.id}, False)
                  if _dwcol_buf_#{st.id}.addr == 0:
                      return -1
                  var _dwcol_#{st.id} = _dwcol_buf_#{st.id}.ptr()
          """
          |> String.trim_trailing(),
          "            var _bn_in_#{st.id} = #{bn_in_expr}\n" <> im2col_block
        }
      end

    g_ptr_off =
      if info.nhwc?,
        do: "_grp_#{st.id} * #{co_g} * _dwp_#{st.id} * #{bw}",
        else: "(_bn_#{st.id} * #{co_tot} + _grp_#{st.id} * #{co_g}) * _dwp_#{st.id} * #{bw}"

    """
        # stage #{st.id}: conv2d dw (parallel im2col + matmul[transpose_b=True] + FP32 batch accum)
        var _dwn_#{st.id} = #{n_e}
        var _dwhin_#{st.id} = #{hin_e}
        var _dwwin_#{st.id} = #{win_e}
        var _dwhg_#{st.id} = #{hg_e}
        var _dwwg_#{st.id} = #{wg_e}
        var _dwr_#{st.id} = #{r_e}
        var _dws_#{st.id} = #{s_e}
        var _dwrs_#{st.id} = _dwr_#{st.id} * _dws_#{st.id}
        var _dwin_hw_#{st.id} = _dwhin_#{st.id} * _dwwin_#{st.id}
        var _dwp_#{st.id} = #{p_e}
        var _dwkcol_#{st.id} = #{kcol_e}
        var _dwcog_#{st.id} = #{co_g}
        var _dwrows_#{st.id} = #{ci_tot} * _dwrs_#{st.id}
        var _dwelems_#{st.id} = #{co_tot} * _dwkcol_#{st.id}
        if _dwn_#{st.id} > 0 and _dwin_hw_#{st.id} > 0 and _dwp_#{st.id} > 0 and _dwelems_#{st.id} > 0 and (_dwrows_#{st.id} * _dwp_#{st.id} <= 8388608 or #{if info.is_1x1_direct?, do: "True", else: "False"}) and _dwn_#{st.id} * _dwelems_#{st.id} * _dwp_#{st.id} >= 32768:
            var _dwacc_buf_#{st.id} = _DfmCpuBuf[Float32](_dwelems_#{st.id}, True)
            if _dwacc_buf_#{st.id}.addr == 0:
                return -1
            var _dwacc_#{st.id} = _dwacc_buf_#{st.id}.ptr()
            var _dwpart_buf_#{st.id} = _DfmCpuBuf[#{sc}](_dwelems_#{st.id}, False)
            if _dwpart_buf_#{st.id}.addr == 0:
                return -1
            var _dwpart_#{st.id} = _dwpart_buf_#{st.id}.ptr()
    #{if nhwc_alloc != "", do: nhwc_alloc <> "\n", else: ""}#{if col_alloc != "", do: col_alloc <> "\n", else: ""}        var _dwx_src_#{st.id} = #{x_ptr_var}
            for _bn_#{st.id} in range(_dwn_#{st.id}):
    #{if nhwc_per_batch != "", do: nhwc_per_batch <> "\n", else: ""}#{col_ptr_setup}
                for _grp_#{st.id} in range(#{g_cnt}):
                    var _dwg_ptr_#{st.id} = Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(#{g_ptr_var}) + #{g_ptr_off})
                    var _dwcol_g_#{st.id} = Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(_dwcol_#{st.id}) + _grp_#{st.id} * _dwkcol_#{st.id} * _dwp_#{st.id} * #{bw})
                    var _dwpart_g_#{st.id} = Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(_dwpart_#{st.id}) + _grp_#{st.id} * #{co_g} * _dwkcol_#{st.id} * #{bw})
    #{mm_block}
                for _ai in range(_dwelems_#{st.id}):
                    _dwacc_#{st.id}[unsafe_offset=_ai] = _dwacc_#{st.id}[unsafe_offset=_ai] + #{Types.cast_expr("_dwpart_#{st.id}[unsafe_offset=_ai]", st.type, {:f, 32})}
            for _oi in range(_dwelems_#{st.id}):
                #{out_oihw_var}[unsafe_offset=_oi] = #{Types.cast_expr("_dwacc_#{st.id}[unsafe_offset=_oi]", {:f, 32}, st.type)}
    #{if nhwc_post != "", do: nhwc_post <> "\n", else: ""}        _ = _dwacc_buf_#{st.id}^
            _ = _dwpart_buf_#{st.id}^
    #{if info.nhwc?, do: "        _ = _dwx_buf_#{st.id}^\n        _ = _dwg_buf_#{st.id}^\n        _ = _dwo_buf_#{st.id}^\n", else: ""}#{if not info.is_1x1_direct?, do: "        _ = _dwcol_buf_#{st.id}^\n", else: ""}    else:
    #{indent_cpu_lines(general_conv, "    ")}
    """
    |> String.trim_trailing()
  end

  defp emit_cpu_conv_dx_col2im(st, info, all_nodes, general_conv, standalone_gemm?) do
    sc = Types.mojo_scalar(st.type)
    bw = Types.byte_width(st.type)
    n_e = BufferPlan.to_mojo_int(info.n)
    fg = info.fg
    ci_tot = info.c_in_total
    ci_g = info.c_in_g
    co_tot = info.c_out_total
    co_g = info.c_out_g
    hg_e = BufferPlan.to_mojo_int(info.h_g)
    wg_e = BufferPlan.to_mojo_int(info.w_g)
    r_e = BufferPlan.to_mojo_int(info.r)
    s_e = BufferPlan.to_mojo_int(info.s)
    oh_e = BufferPlan.to_mojo_int(info.oh)
    ow_e = BufferPlan.to_mojo_int(info.ow)
    in_hw = SymDim.mul(info.h_g, info.w_g)
    co_g_rs = SymDim.mul(co_g, SymDim.mul(info.r, info.s))

    x_ptr_var = if info.nhwc?, do: "_dxx_nchw_#{st.id}", else: "b_#{st.input}"
    y_ptr_var = if info.nhwc?, do: "_dxy_nchw_#{st.id}", else: "b_#{st.out_node}"
    k_ptr_var = if info.ker_layout == :ohwi, do: "b_#{st.kernel}", else: "_dxk_ohwi_#{st.id}"

    {k_alloc, k_prep} =
      if info.ker_layout == :ohwi do
        {"", ""}
      else
        {
          """
                  var _dxk_buf_#{st.id} = _DfmCpuBuf[#{sc}](#{co_tot} * #{ci_g} * _dxrs_#{st.id}, False)
                  if _dxk_buf_#{st.id}.addr == 0:
                      return -1
                  var _dxk_ohwi_#{st.id} = _dxk_buf_#{st.id}.ptr()
          """
          |> String.trim_trailing(),
          emit_cpu_ker_repack(
            "b_#{st.kernel}",
            "_dxk_ohwi_#{st.id}",
            info.ker_layout,
            :ohwi,
            "#{co_tot}",
            "#{ci_g}",
            "_dxr_#{st.id}",
            "_dxs_#{st.id}",
            "        "
          )
        }
      end

    {nhwc_alloc, nhwc_in_slice, nhwc_out_slice} =
      if info.nhwc? do
        {
          """
                  var _dxx_buf_#{st.id} = _DfmCpuBuf[#{sc}](#{ci_tot} * _dxin_hw_#{st.id}, False)
                  if _dxx_buf_#{st.id}.addr == 0:
                      return -1
                  var _dxy_buf_#{st.id} = _DfmCpuBuf[#{sc}](#{co_tot} * _dxout_hw_#{st.id}, False)
                  if _dxy_buf_#{st.id}.addr == 0:
                      return -1
                  var _dxx_nchw_#{st.id} = _dxx_buf_#{st.id}.ptr()
                  var _dxy_nchw_#{st.id} = _dxy_buf_#{st.id}.ptr()
          """
          |> String.trim_trailing(),
          """
                      var _dxx_sl_in_#{st.id} = Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(b_#{st.input}) + _bn_#{st.id} * #{ci_tot} * _dxin_hw_#{st.id} * #{bw})
          """ <>
            emit_cpu_nhwc_nchw_slice_par(
              "dxxtr_#{st.id}",
              all_nodes,
              sc,
              "_dxx_sl_in_#{st.id}",
              "_dxx_nchw_#{st.id}",
              "#{ci_tot}",
              "_dxin_hw_#{st.id}",
              true,
              "            "
            ),
          """
                      var _dxy_sl_out_#{st.id} = Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(b_#{st.out_node}) + _bn_#{st.id} * #{co_tot} * _dxout_hw_#{st.id} * #{bw})
          """ <>
            emit_cpu_nhwc_nchw_slice_par(
              "dxytr_#{st.id}",
              all_nodes,
              sc,
              "_dxy_nchw_#{st.id}",
              "_dxy_sl_out_#{st.id}",
              "#{co_tot}",
              "_dxout_hw_#{st.id}",
              false,
              "            "
            )
        }
      else
        {"", "", ""}
      end

    mm_block =
      emit_cpu_conv_matmul_block(
        "dx_#{st.id}",
        st.type,
        false,
        "_dxk_g_#{st.id}",
        "_dxx_g_#{st.id}",
        "_dxcol_g_#{st.id}",
        "_dxcogrs_#{st.id}",
        "_dxin_hw_#{st.id}",
        "_dxcig_#{st.id}",
        co_g_rs,
        in_hw,
        ci_g,
        "                ",
        standalone_gemm?
      )

    col2im_par_body =
      """
      for _coh in range(_rs, _re):
          var _co_i = _coh // _dxoh_#{st.id}
          var _oy = _coh % _dxoh_#{st.id}
          var _col_co_base = _co_i * _dxrs_#{st.id} * _dxin_hw_#{st.id}
          var _dst_row = _dx_out_bn_#{st.id} + (_co_i * _dxoh_#{st.id} + _oy) * _dxow_#{st.id}
          for _ox in range(_dxow_#{st.id}):
              var _acc = Float32(0.0)
              for _kr in range(_dxr_#{st.id}):
                  var _pos_h = _oy - (#{info.ph}) + _kr * #{info.dh}
                  if _pos_h >= 0 and (_pos_h % #{info.id_h}) == 0:
                      var _ih = _pos_h // #{info.id_h}
                      if _ih < _dxhg_#{st.id}:
                          var _row_base = _col_co_base + _ih * _dxwg_#{st.id}
                          var _kr_s = _kr * _dxs_#{st.id}
                          for _ks in range(_dxs_#{st.id}):
                              var _pos_w = _ox - (#{info.pw}) + _ks * #{info.dw}
                              if _pos_w >= 0 and (_pos_w % #{info.id_w}) == 0:
                                  var _iw = _pos_w // #{info.id_w}
                                  if _iw < _dxwg_#{st.id}:
                                      _acc += #{Types.cast_expr("_dxcol_#{st.id}[unsafe_offset=_row_base + (_kr_s + _ks) * _dxin_hw_#{st.id} + _iw]", st.type, {:f, 32})}
              _dxy_dst_#{st.id}[unsafe_offset=_dst_row + _ox] = #{Types.cast_expr("_acc", {:f, 32}, st.type)}
      """
      |> String.trim_trailing()

    col2im_par_block =
      emit_inline_par_dispatch(
        "dxc2_#{st.id}",
        all_nodes,
        [
          {"_dxcol_#{st.id}", {:ptr, sc}},
          {"_dxy_dst_#{st.id}", {:ptr, sc}},
          {"_dx_out_bn_#{st.id}", :int},
          {"_dxoh_#{st.id}", :int},
          {"_dxow_#{st.id}", :int},
          {"_dxr_#{st.id}", :int},
          {"_dxs_#{st.id}", :int},
          {"_dxrs_#{st.id}", :int},
          {"_dxhg_#{st.id}", :int},
          {"_dxwg_#{st.id}", :int},
          {"_dxin_hw_#{st.id}", :int}
        ],
        col2im_par_body,
        "_dxcoh_tot_#{st.id}",
        "max(4, _dxcoh_tot_#{st.id} // (_nw_dxc2_#{st.id} * 8))",
        "min(_dfm_nw, max(1, _dxcoh_tot_#{st.id} // 4))",
        "_dxcoh_tot_#{st.id} >= 16 and _dxcoh_tot_#{st.id} * _dxow_#{st.id} >= 4096",
        "            "
      )

    dxx_g_off =
      if info.nhwc?,
        do: "_grp_#{st.id} * #{ci_g} * _dxin_hw_#{st.id} * #{bw}",
        else: "(_bn_#{st.id} * #{ci_tot} + _grp_#{st.id} * #{ci_g}) * _dxin_hw_#{st.id} * #{bw}"

    dx_out_bn_expr = if info.nhwc?, do: "0", else: "_bn_#{st.id} * #{co_tot} * _dxout_hw_#{st.id}"

    """
        # stage #{st.id}: conv2d strided dx (matmul + parallel gather-col2im)
        var _dxn_#{st.id} = #{n_e}
        var _dxhg_#{st.id} = #{hg_e}
        var _dxwg_#{st.id} = #{wg_e}
        var _dxr_#{st.id} = #{r_e}
        var _dxs_#{st.id} = #{s_e}
        var _dxrs_#{st.id} = _dxr_#{st.id} * _dxs_#{st.id}
        var _dxoh_#{st.id} = #{oh_e}
        var _dxow_#{st.id} = #{ow_e}
        var _dxin_hw_#{st.id} = _dxhg_#{st.id} * _dxwg_#{st.id}
        var _dxout_hw_#{st.id} = _dxoh_#{st.id} * _dxow_#{st.id}
        var _dxcig_#{st.id} = #{ci_g}
        var _dxcogrs_#{st.id} = #{co_g} * _dxrs_#{st.id}
        var _dxcol_elems_#{st.id} = #{co_tot} * _dxrs_#{st.id} * _dxin_hw_#{st.id}
        var _dxcoh_tot_#{st.id} = #{co_tot} * _dxoh_#{st.id}
        if _dxn_#{st.id} > 0 and _dxin_hw_#{st.id} > 0 and _dxout_hw_#{st.id} > 0 and _dxcol_elems_#{st.id} <= 8388608 and _dxn_#{st.id} * _dxcol_elems_#{st.id} * #{ci_g} >= 32768:
            var _dxcol_buf_#{st.id} = _DfmCpuBuf[#{sc}](_dxcol_elems_#{st.id}, False)
            if _dxcol_buf_#{st.id}.addr == 0:
                return -1
            var _dxcol_#{st.id} = _dxcol_buf_#{st.id}.ptr()
    #{if k_alloc != "", do: k_alloc <> "\n", else: ""}#{if nhwc_alloc != "", do: nhwc_alloc <> "\n", else: ""}#{if k_prep != "", do: k_prep <> "\n", else: ""}        var _dxy_dst_#{st.id} = #{y_ptr_var}
            for _bn_#{st.id} in range(_dxn_#{st.id}):
    #{if nhwc_in_slice != "", do: nhwc_in_slice <> "\n", else: ""}            for _grp_#{st.id} in range(#{fg}):
                    var _dxk_g_#{st.id} = Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(#{k_ptr_var}) + _grp_#{st.id} * _dxcogrs_#{st.id} * #{ci_g} * #{bw})
                    var _dxx_g_#{st.id} = Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(#{x_ptr_var}) + #{dxx_g_off})
                    var _dxcol_g_#{st.id} = Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(_dxcol_#{st.id}) + _grp_#{st.id} * _dxcogrs_#{st.id} * _dxin_hw_#{st.id} * #{bw})
    #{mm_block}
                var _dx_out_bn_#{st.id} = #{dx_out_bn_expr}
    #{col2im_par_block}
    #{if nhwc_out_slice != "", do: nhwc_out_slice <> "\n", else: ""}        _ = _dxcol_buf_#{st.id}^
    #{if info.ker_layout != :ohwi, do: "        _ = _dxk_buf_#{st.id}^\n", else: ""}#{if info.nhwc?, do: "        _ = _dxx_buf_#{st.id}^\n        _ = _dxy_buf_#{st.id}^\n", else: ""}    else:
    #{indent_cpu_lines(general_conv, "    ")}
    """
    |> String.trim_trailing()
  end

  defp emit_cpu_conv_im2col_matmul(st, info, all_nodes, general_conv, standalone_gemm?) do
    sc = Types.mojo_scalar(st.type)
    dt = Types.mojo_dtype(st.type)
    bw = Types.byte_width(st.type)
    zero_sc = Types.format_literal(0, st.type)

    fg = info.fg
    k_dim_g = SymDim.mul(info.c_in_g, SymDim.mul(info.r, info.s))
    p_dim = SymDim.mul(info.oh, info.ow)

    n_e = BufferPlan.to_mojo_int(info.n)
    ci_e = BufferPlan.to_mojo_int(info.c_in_total)
    cig_e = BufferPlan.to_mojo_int(info.c_in_g)
    co_e = BufferPlan.to_mojo_int(info.c_out_total)
    cog_e = BufferPlan.to_mojo_int(info.c_out_g)
    hin_e = BufferPlan.to_mojo_int(info.h_in)
    win_e = BufferPlan.to_mojo_int(info.w_in)
    kh_e = BufferPlan.to_mojo_int(info.r)
    kw_e = BufferPlan.to_mojo_int(info.s)
    oh_e = BufferPlan.to_mojo_int(info.oh)
    ow_e = BufferPlan.to_mojo_int(info.ow)
    kd_e = BufferPlan.to_mojo_int(k_dim_g)
    p_e = BufferPlan.to_mojo_int(p_dim)

    x_ptr_var = if info.nhwc?, do: "_cx_nchw_#{st.id}", else: "b_#{st.input}"
    y_ptr_var = if info.nhwc?, do: "_cy_nchw_#{st.id}", else: "b_#{st.out_node}"
    k_ptr_var = if info.ker_layout == :oihw, do: "b_#{st.kernel}", else: "_ck_oihw_#{st.id}"

    {k_alloc, k_prep} =
      if info.ker_layout == :oihw do
        {"", ""}
      else
        {
          """
                  var _ck_buf_#{st.id} = _DfmCpuBuf[#{sc}](_co_#{st.id} * _kd_#{st.id}, False)
                  if _ck_buf_#{st.id}.addr == 0:
                      return -1
                  var _ck_oihw_#{st.id} = _ck_buf_#{st.id}.ptr()
          """
          |> String.trim_trailing(),
          emit_cpu_ker_repack(
            "b_#{st.kernel}",
            "_ck_oihw_#{st.id}",
            info.ker_layout,
            :oihw,
            "_co_#{st.id}",
            "_cig_#{st.id}",
            "_kh_#{st.id}",
            "_kw_#{st.id}",
            "        "
          )
        }
      end

    {nhwc_alloc, nhwc_in_slice, nhwc_out_slice} =
      if info.nhwc? do
        {
          """
                  var _cx_buf_#{st.id} = _DfmCpuBuf[#{sc}](_ci_#{st.id} * _in_hw_#{st.id}, False)
                  if _cx_buf_#{st.id}.addr == 0:
                      return -1
                  var _cy_buf_#{st.id} = _DfmCpuBuf[#{sc}](_co_#{st.id} * _p_#{st.id}, False)
                  if _cy_buf_#{st.id}.addr == 0:
                      return -1
                  var _cx_nchw_#{st.id} = _cx_buf_#{st.id}.ptr()
                  var _cy_nchw_#{st.id} = _cy_buf_#{st.id}.ptr()
          """
          |> String.trim_trailing(),
          """
                      var _cx_sl_in_#{st.id} = Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(b_#{st.input}) + _bn_#{st.id} * _in_chw_#{st.id} * #{bw})
          """ <>
            emit_cpu_nhwc_nchw_slice_par(
              "cxtr_#{st.id}",
              all_nodes,
              sc,
              "_cx_sl_in_#{st.id}",
              "_cx_nchw_#{st.id}",
              "_ci_#{st.id}",
              "_in_hw_#{st.id}",
              true,
              "            "
            ),
          """
                      var _cy_sl_out_#{st.id} = Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(b_#{st.out_node}) + _bn_#{st.id} * _out_cp_#{st.id} * #{bw})
          """ <>
            emit_cpu_nhwc_nchw_slice_par(
              "cytr_#{st.id}",
              all_nodes,
              sc,
              "_cy_nchw_#{st.id}",
              "_cy_sl_out_#{st.id}",
              "_co_#{st.id}",
              "_p_#{st.id}",
              false,
              "            "
            )
        }
      else
        {"", "", ""}
      end

    mm_block =
      emit_cpu_conv_matmul_block(
        "#{st.id}",
        st.type,
        false,
        "_ck_g_#{st.id}",
        "_col_g_#{st.id}",
        "_out_bg_#{st.id}",
        "_cog_#{st.id}",
        "_p_#{st.id}",
        "_kd_#{st.id}",
        info.c_out_g,
        p_dim,
        k_dim_g,
        "                ",
        standalone_gemm?
      )

    {col_alloc, col_per_batch} =
      if info.is_1x1_direct? do
        col_line =
          if info.nhwc?,
            do: "            var _col_#{st.id} = #{x_ptr_var}",
            else:
              "            var _col_#{st.id} = Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(#{x_ptr_var}) + _bn_#{st.id} * _in_chw_#{st.id} * #{bw})"

        {"", col_line}
      else
        im2col_ow_body =
          if info.sw == 1 do
            """
                        var _iw0 = _kw_i * #{info.dw} - (#{info.pw})
                        var _ow_lo = max(0, -_iw0)
                        var _ow_hi = min(_ow_#{st.id}, _win_#{st.id} - _iw0)
                        if _ow_lo > _ow_#{st.id}:
                            _ow_lo = _ow_#{st.id}
                        if _ow_hi < _ow_lo:
                            _ow_hi = _ow_lo
                        for _ow_i in range(0, _ow_lo):
                            _col_#{st.id}[unsafe_offset=_cdst + _ow_i] = #{zero_sc}
                        var _src_base = _in_ch_base + _ih * _win_#{st.id} + _iw0
                        var _cnt_mid = _ow_hi - _ow_lo
                        var _j = 0
                        while _j + _VW_#{st.id} <= _cnt_mid:
                            var _vv = _cx_src_#{st.id}.unsafe_load[width=_VW_#{st.id}](_src_base + _ow_lo + _j)
                            _col_#{st.id}.unsafe_store[width=_VW_#{st.id}](_cdst + _ow_lo + _j, _vv)
                            _j += _VW_#{st.id}
                        while _j < _cnt_mid:
                            _col_#{st.id}[unsafe_offset=_cdst + _ow_lo + _j] = _cx_src_#{st.id}[unsafe_offset=_src_base + _ow_lo + _j]
                            _j += 1
                        for _ow_i in range(_ow_hi, _ow_#{st.id}):
                            _col_#{st.id}[unsafe_offset=_cdst + _ow_i] = #{zero_sc}
            """
            |> String.trim_trailing()
          else
            """
                        var _in_row = _in_ch_base + _ih * _win_#{st.id}
                        for _ow_i in range(_ow_#{st.id}):
                            var _iw = _ow_i * #{info.sw} - (#{info.pw}) + _kw_i * #{info.dw}
                            if _iw >= 0 and _iw < _win_#{st.id}:
                                _col_#{st.id}[unsafe_offset=_cdst + _ow_i] = _cx_src_#{st.id}[unsafe_offset=_in_row + _iw]
                            else:
                                _col_#{st.id}[unsafe_offset=_cdst + _ow_i] = #{zero_sc}
            """
            |> String.trim_trailing()
          end

        im2col_par_body =
          """
          comptime _VW_#{st.id} = simd_width_of[#{dt}]()
          for _kr in range(_rs, _re):
              var _ci_i = _kr // _khw_#{st.id}
              var _krem = _kr % _khw_#{st.id}
              var _kh_i = _krem // _kw_#{st.id}
              var _kw_i = _krem % _kw_#{st.id}
              var _in_ch_base = _bn_in_#{st.id} + _ci_i * _in_hw_#{st.id}
              var _col_row_base = _kr * _p_#{st.id}
              for _oh_i in range(_oh_#{st.id}):
                  var _ih = _oh_i * #{info.sh} - (#{info.ph}) + _kh_i * #{info.dh}
                  var _cdst = _col_row_base + _oh_i * _ow_#{st.id}
                  if _ih < 0 or _ih >= _hin_#{st.id}:
                      for _ow_i in range(_ow_#{st.id}):
                          _col_#{st.id}[unsafe_offset=_cdst + _ow_i] = #{zero_sc}
                  else:
          #{im2col_ow_body}
          """
          |> String.trim_trailing()

        im2col_par_block =
          emit_inline_par_dispatch(
            "im2c_#{st.id}",
            all_nodes,
            [
              {"_cx_src_#{st.id}", {:ptr, sc}},
              {"_col_#{st.id}", {:ptr, sc}},
              {"_bn_in_#{st.id}", :int},
              {"_khw_#{st.id}", :int},
              {"_kw_#{st.id}", :int},
              {"_in_hw_#{st.id}", :int},
              {"_p_#{st.id}", :int},
              {"_oh_#{st.id}", :int},
              {"_ow_#{st.id}", :int},
              {"_hin_#{st.id}", :int},
              {"_win_#{st.id}", :int}
            ],
            im2col_par_body,
            "_kdtot_#{st.id}",
            "max(2, _kdtot_#{st.id} // (_nw_im2c_#{st.id} * 4))",
            "min(_dfm_nw, max(1, _kdtot_#{st.id} // 2))",
            "_kdtot_#{st.id} >= 8 and _kdtot_#{st.id} * _p_#{st.id} >= 16384",
            "            "
          )

        bn_in_expr = if info.nhwc?, do: "0", else: "_bn_#{st.id} * _in_chw_#{st.id}"

        {
          """
                  var _col_buf_#{st.id} = _DfmCpuBuf[#{sc}](_kdtot_#{st.id} * _p_#{st.id}, False)
                  if _col_buf_#{st.id}.addr == 0:
                      return -1
                  var _col_#{st.id} = _col_buf_#{st.id}.ptr()
          """
          |> String.trim_trailing(),
          "            var _bn_in_#{st.id} = #{bn_in_expr}\n" <> im2col_par_block
        }
      end

    out_bg_off =
      if info.nhwc?,
        do: "_grp_#{st.id} * _cog_#{st.id} * _p_#{st.id} * #{bw}",
        else:
          "(_bn_#{st.id} * _out_cp_#{st.id} + _grp_#{st.id} * _cog_#{st.id} * _p_#{st.id}) * #{bw}"

    """
        # stage #{st.id}: conv2d (parallel im2col + matmul with general fallback)
        var _n_#{st.id} = #{n_e}
        var _ci_#{st.id} = #{ci_e}
        var _cig_#{st.id} = #{cig_e}
        var _co_#{st.id} = #{co_e}
        var _cog_#{st.id} = #{cog_e}
        var _hin_#{st.id} = #{hin_e}
        var _win_#{st.id} = #{win_e}
        var _kh_#{st.id} = #{kh_e}
        var _kw_#{st.id} = #{kw_e}
        var _oh_#{st.id} = #{oh_e}
        var _ow_#{st.id} = #{ow_e}
        var _kd_#{st.id} = #{kd_e}
        var _kdtot_#{st.id} = _ci_#{st.id} * _kh_#{st.id} * _kw_#{st.id}
        var _in_hw_#{st.id} = _hin_#{st.id} * _win_#{st.id}
        var _p_#{st.id} = #{p_e}
        if _n_#{st.id} > 0 and _in_hw_#{st.id} > 0 and _co_#{st.id} > 0 and _p_#{st.id} > 0 and _kd_#{st.id} > 0 and (_kdtot_#{st.id} * _p_#{st.id} <= 8388608 or #{if info.is_1x1_direct?, do: "True", else: "False"}) and _co_#{st.id} * _kd_#{st.id} * _p_#{st.id} >= 32768:
            var _khw_#{st.id} = _kh_#{st.id} * _kw_#{st.id}
            var _in_chw_#{st.id} = _ci_#{st.id} * _in_hw_#{st.id}
            var _out_cp_#{st.id} = _co_#{st.id} * _p_#{st.id}
    #{if k_alloc != "", do: k_alloc <> "\n", else: ""}#{if nhwc_alloc != "", do: nhwc_alloc <> "\n", else: ""}#{if col_alloc != "", do: col_alloc <> "\n", else: ""}#{if k_prep != "", do: k_prep <> "\n", else: ""}        var _cx_src_#{st.id} = #{x_ptr_var}
            for _bn_#{st.id} in range(_n_#{st.id}):
    #{if nhwc_in_slice != "", do: nhwc_in_slice <> "\n", else: ""}#{col_per_batch}
                for _grp_#{st.id} in range(#{fg}):
                    var _ck_g_#{st.id} = Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(#{k_ptr_var}) + _grp_#{st.id} * _cog_#{st.id} * _kd_#{st.id} * #{bw})
                    var _col_g_#{st.id} = Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(_col_#{st.id}) + _grp_#{st.id} * _kd_#{st.id} * _p_#{st.id} * #{bw})
                    var _out_bg_#{st.id} = Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(#{y_ptr_var}) + #{out_bg_off})
    #{mm_block}
    #{if nhwc_out_slice != "", do: nhwc_out_slice <> "\n", else: ""}#{if info.ker_layout != :oihw, do: "        _ = _ck_buf_#{st.id}^\n", else: ""}#{if info.nhwc?, do: "        _ = _cx_buf_#{st.id}^\n        _ = _cy_buf_#{st.id}^\n", else: ""}#{if not info.is_1x1_direct?, do: "        _ = _col_buf_#{st.id}^\n", else: ""}    else:
    #{indent_cpu_lines(general_conv, "    ")}
    """
    |> String.trim_trailing()
  end

  defp emit_triangular_solve(st) do
    a_dims = Tuple.to_list(st.a_shape)
    b_dims = Tuple.to_list(st.b_shape)
    a_rank = length(a_dims)
    b_rank = length(b_dims)
    m = List.last(a_dims)
    batch_dims = Enum.take(a_dims, a_rank - 2)
    num_batches = Types.shape_size(List.to_tuple(batch_dims))
    b_is_2d? = b_rank == a_rank

    opt_left = st.left_side
    opt_lower = st.lower
    opt_trans_a = st.transform_a == :transpose

    transpose_a? = opt_left == opt_trans_a
    reverse_a? = opt_left == (opt_lower == opt_trans_a)
    transpose_b? = not opt_left and b_is_2d?
    reverse_b? = reverse_a?

    n_cols =
      cond do
        not b_is_2d? -> 1
        opt_left -> List.last(b_dims)
        true -> Enum.at(b_dims, b_rank - 2)
      end

    total_cols = SymDim.mul(num_batches, n_cols)
    m_s = BufferPlan.to_mojo_int(m)
    n_s = BufferPlan.to_mojo_int(n_cols)

    ri = fn var -> if reverse_a?, do: "(#{m_s} - 1 - #{var})", else: var end

    a_off = fn i_var, j_var ->
      if transpose_a?,
        do: "_a_base + #{ri.(j_var)} * #{m_s} + #{ri.(i_var)}",
        else: "_a_base + #{ri.(i_var)} * #{m_s} + #{ri.(j_var)}"
    end

    ri_b = fn var -> if reverse_b?, do: "(#{m_s} - 1 - #{var})", else: var end

    bx_off = fn i_var ->
      cond do
        not b_is_2d? -> "_b_base + #{ri_b.(i_var)}"
        transpose_b? -> "_b_base + _col * #{m_s} + #{ri_b.(i_var)}"
        true -> "_b_base + #{ri_b.(i_var)} * #{n_s} + _col"
      end
    end

    b_batch_stride =
      if b_is_2d?, do: BufferPlan.to_mojo_int(SymDim.mul(m, n_cols)), else: m_s

    b_load = Types.to_compute("b_#{st.b}[unsafe_offset=#{bx_off.("_i")}]", st.type)
    a_ij = Types.to_compute("b_#{st.a}[unsafe_offset=#{a_off.("_i", "_j")}]", st.type)
    x_j = Types.to_compute("b_#{st.out_node}[unsafe_offset=#{bx_off.("_j")}]", st.type)
    a_ii = Types.to_compute("b_#{st.a}[unsafe_offset=#{a_off.("_i", "_i")}]", st.type)
    x_i = Types.from_compute("_sum / #{a_ii}", st.type)

    """
        # stage #{st.id}: triangular_solve
        for _bc in range(#{BufferPlan.to_mojo_int(total_cols)}):
            var _batch = _bc // #{n_s}
            var _col = _bc % #{n_s}
            var _a_base = _batch * #{m_s} * #{m_s}
            var _b_base = _batch * #{b_batch_stride}
            for _i in range(#{m_s}):
                var _sum = #{b_load}
                for _j in range(_i):
                    _sum = _sum - #{a_ij} * #{x_j}
                b_#{st.out_node}[unsafe_offset=#{bx_off.("_i")}] = #{x_i}
    """
    |> String.trim_trailing()
  end

  defp emit_fft(st, all_nodes) do
    if SymDim.static_eq?(st.size, 0) do
      "    # stage #{st.id}: #{st.op} (empty)"
    else
      in_dims = Tuple.to_list(st.input_shape)
      out_dims = Tuple.to_list(st.out_shape)
      in_strides = Types.row_major_strides(st.input_shape)
      out_strides = Types.row_major_strides(st.out_shape)
      rank = length(in_dims)
      axis = st.axis

      in_axis_len = Enum.at(in_dims, axis)
      in_axis_stride = Enum.at(in_strides, axis)
      out_axis_stride = Enum.at(out_strides, axis)

      other_axes = Enum.to_list(0..(rank - 1)//1) -- [axis]
      other_dims = Enum.map(other_axes, &Enum.at(out_dims, &1))
      other_strides = Types.row_major_strides(List.to_tuple(other_dims))
      outer_size = Types.shape_size(List.to_tuple(other_dims))

      in_base_terms =
        other_axes
        |> Enum.with_index()
        |> Enum.map(fn {ax, pos} ->
          c = Ops.coord_expr("_s", pos, other_dims, other_strides)
          s = Enum.at(in_strides, ax)
          if SymDim.static_eq?(s, 1), do: c, else: "(#{c}) * #{BufferPlan.to_mojo_int(s)}"
        end)

      out_base_terms =
        other_axes
        |> Enum.with_index()
        |> Enum.map(fn {ax, pos} ->
          c = Ops.coord_expr("_s", pos, other_dims, other_strides)
          s = Enum.at(out_strides, ax)
          if SymDim.static_eq?(s, 1), do: c, else: "(#{c}) * #{BufferPlan.to_mojo_int(s)}"
        end)

      in_base_expr = if in_base_terms == [], do: "0", else: Enum.join(in_base_terms, " + ")
      out_base_expr = if out_base_terms == [], do: "0", else: Enum.join(out_base_terms, " + ")

      n_e = BufferPlan.to_mojo_int(st.fft_length)
      in_len_e = BufferPlan.to_mojo_int(in_axis_len)
      in_stride_e = BufferPlan.to_mojo_int(in_axis_stride)
      out_stride_e = BufferPlan.to_mojo_int(out_axis_stride)
      outer_e = BufferPlan.to_mojo_int(outer_size)

      in_elem =
        Types.cast_expr(
          "b_#{st.input}[unsafe_offset=_in_base + _k * #{in_stride_e}]",
          st.input_type,
          {:c, 128}
        )

      out_elem = Types.cast_expr("_fft_out_#{st.id}[unsafe_offset=_k]", {:c, 128}, st.type)
      is_inv = if st.op == :ifft, do: "True", else: "False"
      eps_lit = Types.format_literal(st.eps, {:f, 64})

      if SymDim.static_int?(outer_size) and outer_size < 8 do
        """
            # stage #{st.id}: #{st.op}
            var _fft_n_#{st.id} = #{n_e}
            var _fft_outer_#{st.id} = #{outer_e}
            if _fft_n_#{st.id} > 0 and _fft_outer_#{st.id} > 0:
                var _bl_m_#{st.id} = _dfm_cpu_fft_bluestein_m(_fft_n_#{st.id})
                var _fft_in_buf_#{st.id} = _DfmCpuBuf[ComplexFloat64](_fft_n_#{st.id}, False)
                var _fft_out_buf_#{st.id} = _DfmCpuBuf[ComplexFloat64](_fft_n_#{st.id}, False)
                var _bl_w_buf_#{st.id} = _DfmCpuBuf[ComplexFloat64]()
                var _bl_b_buf_#{st.id} = _DfmCpuBuf[ComplexFloat64]()
                var _bl_a_buf_#{st.id} = _DfmCpuBuf[ComplexFloat64]()
                if _bl_m_#{st.id} > 0:
                    _bl_w_buf_#{st.id} = _DfmCpuBuf[ComplexFloat64](_fft_n_#{st.id}, False)
                    _bl_b_buf_#{st.id} = _DfmCpuBuf[ComplexFloat64](_bl_m_#{st.id}, False)
                    _bl_a_buf_#{st.id} = _DfmCpuBuf[ComplexFloat64](_bl_m_#{st.id}, False)
                if _fft_in_buf_#{st.id}.addr == 0 or _fft_out_buf_#{st.id}.addr == 0 or (_bl_m_#{st.id} > 0 and (_bl_w_buf_#{st.id}.addr == 0 or _bl_b_buf_#{st.id}.addr == 0 or _bl_a_buf_#{st.id}.addr == 0)):
                    return c_int(-1)
                var _fft_in_#{st.id} = _fft_in_buf_#{st.id}.ptr()
                var _fft_out_#{st.id} = _fft_out_buf_#{st.id}.ptr()
                var _bl_w_addr_#{st.id} = _bl_w_buf_#{st.id}.addr
                var _bl_b_addr_#{st.id} = _bl_b_buf_#{st.id}.addr
                var _bl_a_addr_#{st.id} = _bl_a_buf_#{st.id}.addr
                if _bl_m_#{st.id} > 0:
                    _dfm_cpu_fft_bluestein_prep(_bl_w_buf_#{st.id}.ptr(), _bl_b_buf_#{st.id}.ptr(), _fft_n_#{st.id}, _bl_m_#{st.id}, #{is_inv})
                var _copy_len_#{st.id} = min(_fft_n_#{st.id}, #{in_len_e})
                for _s in range(_fft_outer_#{st.id}):
                    var _in_base = #{in_base_expr}
                    var _out_base = #{out_base_expr}
                    for _k in range(_copy_len_#{st.id}):
                        _fft_in_#{st.id}[unsafe_offset=_k] = #{in_elem}
                    for _k in range(_copy_len_#{st.id}, _fft_n_#{st.id}):
                        _fft_in_#{st.id}[unsafe_offset=_k] = ComplexFloat64(Float64(0.0), Float64(0.0))
                    _dfm_cpu_fft_1d(_fft_in_#{st.id}, _fft_out_#{st.id}, _fft_n_#{st.id}, #{is_inv}, #{eps_lit}, _bl_m_#{st.id}, _bl_w_addr_#{st.id}, _bl_b_addr_#{st.id}, _bl_a_addr_#{st.id})
                    for _k in range(_fft_n_#{st.id}):
                        b_#{st.out_node}[unsafe_offset=_out_base + _k * #{out_stride_e}] = #{out_elem}
                _ = _fft_in_buf_#{st.id}^
                _ = _fft_out_buf_#{st.id}^
                _ = _bl_w_buf_#{st.id}^
                _ = _bl_b_buf_#{st.id}^
                _ = _bl_a_buf_#{st.id}^
        """
        |> String.trim_trailing()
      else
        fft_worker_body =
          """
          var _fft_in_buf_#{st.id} = _DfmCpuBuf[ComplexFloat64](_fft_n_#{st.id}, False)
          var _fft_out_buf_#{st.id} = _DfmCpuBuf[ComplexFloat64](_fft_n_#{st.id}, False)
          var _bl_a_buf_#{st.id} = _DfmCpuBuf[ComplexFloat64]()
          if _bl_m_#{st.id} > 0:
              _bl_a_buf_#{st.id} = _DfmCpuBuf[ComplexFloat64](_bl_m_#{st.id}, False)
          if _fft_in_buf_#{st.id}.addr == 0 or _fft_out_buf_#{st.id}.addr == 0 or (_bl_m_#{st.id} > 0 and _bl_a_buf_#{st.id}.addr == 0):
              _fft_err_p_#{st.id}[].store(Int64(1))
              return
          var _fft_in_#{st.id} = _fft_in_buf_#{st.id}.ptr()
          var _fft_out_#{st.id} = _fft_out_buf_#{st.id}.ptr()
          var _bl_a_addr_#{st.id} = _bl_a_buf_#{st.id}.addr
          for _s in range(_rs, _re):
              var _in_base = #{in_base_expr}
              var _out_base = #{out_base_expr}
              for _k in range(_copy_len_#{st.id}):
                  _fft_in_#{st.id}[unsafe_offset=_k] = #{in_elem}
              for _k in range(_copy_len_#{st.id}, _fft_n_#{st.id}):
                  _fft_in_#{st.id}[unsafe_offset=_k] = ComplexFloat64(Float64(0.0), Float64(0.0))
              _dfm_cpu_fft_1d(_fft_in_#{st.id}, _fft_out_#{st.id}, _fft_n_#{st.id}, #{is_inv}, #{eps_lit}, _bl_m_#{st.id}, _bl_w_addr_#{st.id}, _bl_b_addr_#{st.id}, _bl_a_addr_#{st.id})
              for _k in range(_fft_n_#{st.id}):
                  b_#{st.out_node}[unsafe_offset=_out_base + _k * #{out_stride_e}] = #{out_elem}
          _ = _fft_in_buf_#{st.id}^
          _ = _fft_out_buf_#{st.id}^
          _ = _bl_a_buf_#{st.id}^
          """
          |> String.trim_trailing()

        fft_par_block =
          emit_inline_par_dispatch(
            "fft_#{st.id}",
            all_nodes,
            [
              {"_fft_n_#{st.id}", :int},
              {"_copy_len_#{st.id}", :int},
              {"_bl_m_#{st.id}", :int},
              {"_bl_w_addr_#{st.id}", :int},
              {"_bl_b_addr_#{st.id}", :int},
              {"_fft_err_p_#{st.id}", {:ptr, "Atomic[Int64]"}}
            ],
            fft_worker_body,
            "_fft_outer_#{st.id}",
            "max(1, (_fft_outer_#{st.id} + _nw_fft_#{st.id} - 1) // _nw_fft_#{st.id})",
            "min(_dfm_nw, _fft_outer_#{st.id})",
            "_fft_outer_#{st.id} >= 8",
            "        "
          )

        """
            # stage #{st.id}: #{st.op} (parallel outer frames)
            var _fft_n_#{st.id} = #{n_e}
            var _fft_outer_#{st.id} = #{outer_e}
            if _fft_n_#{st.id} > 0 and _fft_outer_#{st.id} > 0:
                var _bl_m_#{st.id} = _dfm_cpu_fft_bluestein_m(_fft_n_#{st.id})
                var _bl_w_buf_#{st.id} = _DfmCpuBuf[ComplexFloat64]()
                var _bl_b_buf_#{st.id} = _DfmCpuBuf[ComplexFloat64]()
                if _bl_m_#{st.id} > 0:
                    _bl_w_buf_#{st.id} = _DfmCpuBuf[ComplexFloat64](_fft_n_#{st.id}, False)
                    _bl_b_buf_#{st.id} = _DfmCpuBuf[ComplexFloat64](_bl_m_#{st.id}, False)
                    if _bl_w_buf_#{st.id}.addr == 0 or _bl_b_buf_#{st.id}.addr == 0:
                        return c_int(-1)
                    _dfm_cpu_fft_bluestein_prep(_bl_w_buf_#{st.id}.ptr(), _bl_b_buf_#{st.id}.ptr(), _fft_n_#{st.id}, _bl_m_#{st.id}, #{is_inv})
                var _bl_w_addr_#{st.id} = _bl_w_buf_#{st.id}.addr
                var _bl_b_addr_#{st.id} = _bl_b_buf_#{st.id}.addr
                var _copy_len_#{st.id} = min(_fft_n_#{st.id}, #{in_len_e})
                var _fft_err_#{st.id} = stack_allocation[1, Atomic[Int64]]()
                _fft_err_#{st.id}.unsafe_write(Atomic[Int64](0))
                var _fft_err_p_#{st.id} = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=Int(_fft_err_#{st.id}))
        #{fft_par_block}
                var _fft_oom_#{st.id} = Int(_fft_err_p_#{st.id}[].load())
                _ = _bl_w_buf_#{st.id}^
                _ = _bl_b_buf_#{st.id}^
                if _fft_oom_#{st.id} != 0:
                    return c_int(-1)
        """
        |> String.trim_trailing()
      end
    end
  end

  defp emit_eigh(st) do
    if SymDim.static_eq?(st.size, 0) do
      "    # stage #{st.id}: eigh (empty)"
    else
      dims = Tuple.to_list(st.input_shape)
      rank = length(dims)
      n = List.last(dims)
      batch_dims = Enum.take(dims, rank - 2)
      num_batches = Types.shape_size(List.to_tuple(batch_dims))
      n_e = BufferPlan.to_mojo_int(n)
      batches_e = BufferPlan.to_mojo_int(num_batches)
      max_sweeps = min(max(st.max_iter, 1), 64)
      complex? = Types.complex_type?(st.evecs_type)
      work_type = if complex?, do: {:c, 128}, else: {:f, 64}
      work_sc = Types.mojo_scalar(work_type)
      helper = if complex?, do: "_dfm_cpu_eigh_complex", else: "_dfm_cpu_eigh_real"

      in_elem =
        Types.cast_expr("b_#{st.input}[unsafe_offset=_a_base + _idx]", st.input_type, work_type)

      w_store = Types.cast_expr("_ew_#{st.id}[unsafe_offset=_i]", {:f, 64}, st.evals_type)
      v_store = Types.cast_expr("_ev_#{st.id}[unsafe_offset=_idx]", work_type, st.evecs_type)

      """
          # stage #{st.id}: eigh
          var _en_#{st.id} = #{n_e}
          var _eb_#{st.id} = #{batches_e}
          if _en_#{st.id} > 0 and _eb_#{st.id} > 0:
              var _enn_#{st.id} = _en_#{st.id} * _en_#{st.id}
              var _ea_buf_#{st.id} = _DfmCpuBuf[#{work_sc}](_enn_#{st.id}, True)
              var _ew_buf_#{st.id} = _DfmCpuBuf[Float64](_en_#{st.id}, True)
              var _ev_buf_#{st.id} = _DfmCpuBuf[#{work_sc}](_enn_#{st.id}, True)
              if _ea_buf_#{st.id}.addr == 0 or _ew_buf_#{st.id}.addr == 0 or _ev_buf_#{st.id}.addr == 0:
                  return c_int(-1)
              var _ea_#{st.id} = _ea_buf_#{st.id}.ptr()
              var _ew_#{st.id} = _ew_buf_#{st.id}.ptr()
              var _ev_#{st.id} = _ev_buf_#{st.id}.ptr()
              for _b in range(_eb_#{st.id}):
                  var _a_base = _b * _enn_#{st.id}
                  var _w_base = _b * _en_#{st.id}
                  for _idx in range(_enn_#{st.id}):
                      _ea_#{st.id}[unsafe_offset=_idx] = #{in_elem}
                  #{helper}(_ea_#{st.id}, _ew_#{st.id}, _ev_#{st.id}, _en_#{st.id}, #{max_sweeps})
                  for _i in range(_en_#{st.id}):
                      b_#{st.evals_node}[unsafe_offset=_w_base + _i] = #{w_store}
                  for _idx in range(_enn_#{st.id}):
                      b_#{st.evecs_node}[unsafe_offset=_a_base + _idx] = #{v_store}
              _ = _ea_buf_#{st.id}^
              _ = _ew_buf_#{st.id}^
              _ = _ev_buf_#{st.id}^
      """
      |> String.trim_trailing()
    end
  end

  defp emit_svd(st, all_nodes) do
    if SymDim.static_eq?(st.size, 0) do
      "    # stage #{st.id}: svd (empty)"
    else
      dims = Tuple.to_list(st.input_shape)
      rank = length(dims)
      m = Enum.at(dims, rank - 2)
      n = Enum.at(dims, rank - 1)
      batch_dims = Enum.take(dims, rank - 2)
      num_batches = Types.shape_size(List.to_tuple(batch_dims))

      m_e = BufferPlan.to_mojo_int(m)
      n_e = BufferPlan.to_mojo_int(n)
      batches_e = BufferPlan.to_mojo_int(num_batches)
      max_sweeps = min(max(st.max_iter, 1), 64)
      full_str = if st.full_matrices?, do: "True", else: "False"

      in_elem =
        Types.cast_expr(
          "b_#{st.input}[unsafe_offset=_a_base + _r * _sn_#{st.id} + _c]",
          st.input_type,
          {:f, 64}
        )

      in_elem_t =
        Types.cast_expr(
          "b_#{st.input}[unsafe_offset=_a_base + _c * _sn_#{st.id} + _r]",
          st.input_type,
          {:f, 64}
        )

      s_store = Types.cast_expr("_ssp[unsafe_offset=_i]", {:f, 64}, st.type)

      u_store_nt =
        Types.cast_expr("_sup[unsafe_offset=_r * _uc_#{st.id} + _c]", {:f, 64}, st.type)

      vt_store_nt =
        Types.cast_expr("_svp[unsafe_offset=_c * _cols_#{st.id} + _r]", {:f, 64}, st.type)

      u_store_t =
        Types.cast_expr("_svp[unsafe_offset=_r * _cols_#{st.id} + _c]", {:f, 64}, st.type)

      vt_store_t =
        Types.cast_expr("_sup[unsafe_offset=_c * _uc_#{st.id} + _r]", {:f, 64}, st.type)

      batch_loop_inner =
        """
            var _a_base = _b * _sm_#{st.id} * _sn_#{st.id}
            var _u_base = _b * _sm_#{st.id} * _u_out_cols_#{st.id}
            var _s_base = _b * _cols_#{st.id}
            var _vt_base = _b * _vt_out_rows_#{st.id} * _sn_#{st.id}
            if not _trans_#{st.id}:
                for _r in range(_rows_#{st.id}):
                    for _c in range(_cols_#{st.id}):
                        _sup[unsafe_offset=_r * _uc_#{st.id} + _c] = #{in_elem}
            else:
                for _r in range(_rows_#{st.id}):
                    for _c in range(_cols_#{st.id}):
                        _sup[unsafe_offset=_r * _uc_#{st.id} + _c] = #{in_elem_t}
            _dfm_cpu_svd_real(_sup, _ssp, _svp, _shwp, _shtp, _shdp, _rows_#{st.id}, _cols_#{st.id}, _uc_#{st.id}, #{max_sweeps})
            for _i in range(_cols_#{st.id}):
                b_#{st.s_node}[unsafe_offset=_s_base + _i] = #{s_store}
            if not _trans_#{st.id}:
                for _r in range(_sm_#{st.id}):
                    for _c in range(_u_out_cols_#{st.id}):
                        b_#{st.u_node}[unsafe_offset=_u_base + _r * _u_out_cols_#{st.id} + _c] = #{u_store_nt}
                for _r in range(_vt_out_rows_#{st.id}):
                    for _c in range(_sn_#{st.id}):
                        b_#{st.vt_node}[unsafe_offset=_vt_base + _r * _sn_#{st.id} + _c] = #{vt_store_nt}
            else:
                for _r in range(_sm_#{st.id}):
                    for _c in range(_u_out_cols_#{st.id}):
                        b_#{st.u_node}[unsafe_offset=_u_base + _r * _u_out_cols_#{st.id} + _c] = #{u_store_t}
                for _r in range(_vt_out_rows_#{st.id}):
                    for _c in range(_sn_#{st.id}):
                        b_#{st.vt_node}[unsafe_offset=_vt_base + _r * _sn_#{st.id} + _c] = #{vt_store_t}
        """
        |> String.trim_trailing()

      out_one = Types.format_literal(1.0, st.type)
      out_zero = Types.format_literal(0.0, st.type)

      if SymDim.static_eq?(num_batches, 1) do
        """
            # stage #{st.id}: svd
            var _sm_#{st.id} = #{m_e}
            var _sn_#{st.id} = #{n_e}
            if _sm_#{st.id} > 0 and _sn_#{st.id} > 0:
                var _trans_#{st.id} = _sm_#{st.id} < _sn_#{st.id}
                var _rows_#{st.id} = _sn_#{st.id} if _trans_#{st.id} else _sm_#{st.id}
                var _cols_#{st.id} = _sm_#{st.id} if _trans_#{st.id} else _sn_#{st.id}
                var _uc_#{st.id} = _rows_#{st.id} if #{full_str} else _cols_#{st.id}
                var _u_out_cols_#{st.id} = _sm_#{st.id} if #{full_str} else _cols_#{st.id}
                var _vt_out_rows_#{st.id} = _sn_#{st.id} if #{full_str} else _cols_#{st.id}
                var _su_buf_#{st.id} = _DfmCpuBuf[Float64](_rows_#{st.id} * _uc_#{st.id}, True)
                var _ss_buf_#{st.id} = _DfmCpuBuf[Float64](_cols_#{st.id}, False)
                var _sv_buf_#{st.id} = _DfmCpuBuf[Float64](_cols_#{st.id} * _cols_#{st.id}, False)
                var _shw_buf_#{st.id} = _DfmCpuBuf[Float64](_rows_#{st.id} * _cols_#{st.id}, False)
                var _sht_buf_#{st.id} = _DfmCpuBuf[Float64](_cols_#{st.id}, False)
                var _shd_buf_#{st.id} = _DfmCpuBuf[Float64](_uc_#{st.id}, False)
                if _su_buf_#{st.id}.addr == 0 or _ss_buf_#{st.id}.addr == 0 or _sv_buf_#{st.id}.addr == 0 or _shw_buf_#{st.id}.addr == 0 or _sht_buf_#{st.id}.addr == 0 or _shd_buf_#{st.id}.addr == 0:
                    return -1
                var _sup = _su_buf_#{st.id}.ptr()
                var _ssp = _ss_buf_#{st.id}.ptr()
                var _svp = _sv_buf_#{st.id}.ptr()
                var _shwp = _shw_buf_#{st.id}.ptr()
                var _shtp = _sht_buf_#{st.id}.ptr()
                var _shdp = _shd_buf_#{st.id}.ptr()
                var _b = 0
        #{indent_cpu_lines(batch_loop_inner, "    ")}
                _ = _su_buf_#{st.id}^
                _ = _ss_buf_#{st.id}^
                _ = _sv_buf_#{st.id}^
                _ = _shw_buf_#{st.id}^
                _ = _sht_buf_#{st.id}^
                _ = _shd_buf_#{st.id}^
            elif #{full_str}:
                for _r in range(_sm_#{st.id}):
                    for _c in range(_sm_#{st.id}):
                        b_#{st.u_node}[unsafe_offset=_r * _sm_#{st.id} + _c] = #{out_one} if _r == _c else #{out_zero}
                for _r in range(_sn_#{st.id}):
                    for _c in range(_sn_#{st.id}):
                        b_#{st.vt_node}[unsafe_offset=_r * _sn_#{st.id} + _c] = #{out_one} if _r == _c else #{out_zero}
        """
        |> String.trim_trailing()
      else
        par_body =
          """
          var _trans_#{st.id} = _sm_#{st.id} < _sn_#{st.id}
          var _rows_#{st.id} = _sn_#{st.id} if _trans_#{st.id} else _sm_#{st.id}
          var _cols_#{st.id} = _sm_#{st.id} if _trans_#{st.id} else _sn_#{st.id}
          var _uc_#{st.id} = _rows_#{st.id} if #{full_str} else _cols_#{st.id}
          var _u_out_cols_#{st.id} = _sm_#{st.id} if #{full_str} else _cols_#{st.id}
          var _vt_out_rows_#{st.id} = _sn_#{st.id} if #{full_str} else _cols_#{st.id}
          var _su_buf = _DfmCpuBuf[Float64](_rows_#{st.id} * _uc_#{st.id}, True)
          var _ss_buf = _DfmCpuBuf[Float64](_cols_#{st.id}, False)
          var _sv_buf = _DfmCpuBuf[Float64](_cols_#{st.id} * _cols_#{st.id}, False)
          var _shw_buf = _DfmCpuBuf[Float64](_rows_#{st.id} * _cols_#{st.id}, False)
          var _sht_buf = _DfmCpuBuf[Float64](_cols_#{st.id}, False)
          var _shd_buf = _DfmCpuBuf[Float64](_uc_#{st.id}, False)
          if _su_buf.addr == 0 or _ss_buf.addr == 0 or _sv_buf.addr == 0 or _shw_buf.addr == 0 or _sht_buf.addr == 0 or _shd_buf.addr == 0:
              _ep_#{st.id}[].store(Int64(1))
              return
          var _sup = _su_buf.ptr()
          var _ssp = _ss_buf.ptr()
          var _svp = _sv_buf.ptr()
          var _shwp = _shw_buf.ptr()
          var _shtp = _sht_buf.ptr()
          var _shdp = _shd_buf.ptr()
          for _b in range(_rs, _re):
          #{batch_loop_inner}
          _ = _su_buf^
          _ = _ss_buf^
          _ = _sv_buf^
          _ = _shw_buf^
          _ = _sht_buf^
          _ = _shd_buf^
          """
          |> String.trim_trailing()

        par_block =
          emit_inline_par_dispatch(
            "svd_#{st.id}",
            all_nodes,
            [
              {"_sm_#{st.id}", :int},
              {"_sn_#{st.id}", :int},
              {"_ep_#{st.id}", {:ptr, "Atomic[Int64]"}}
            ],
            par_body,
            "_sb_#{st.id}",
            "max(1, _sb_#{st.id} // (_nw_svd_#{st.id} * 2))",
            "min(_dfm_nw, _sb_#{st.id})",
            "_sb_#{st.id} >= 2 and _dfm_nw > 1",
            "        "
          )

        """
            # stage #{st.id}: svd
            var _sm_#{st.id} = #{m_e}
            var _sn_#{st.id} = #{n_e}
            var _sb_#{st.id} = #{batches_e}
            if _sb_#{st.id} > 0 and _sm_#{st.id} > 0 and _sn_#{st.id} > 0:
                var _ef_#{st.id} = stack_allocation[1, Atomic[Int64]]()
                _ef_#{st.id}.unsafe_write(Atomic[Int64](0))
                var _ep_#{st.id} = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=Int(_ef_#{st.id}))
        #{par_block}
                if _ep_#{st.id}[].load() != 0:
                    return -1
            elif _sb_#{st.id} > 0 and #{full_str}:
                for _b in range(_sb_#{st.id}):
                    var _u_base = _b * _sm_#{st.id} * _sm_#{st.id}
                    for _r in range(_sm_#{st.id}):
                        for _c in range(_sm_#{st.id}):
                            b_#{st.u_node}[unsafe_offset=_u_base + _r * _sm_#{st.id} + _c] = #{out_one} if _r == _c else #{out_zero}
                    var _vt_base = _b * _sn_#{st.id} * _sn_#{st.id}
                    for _r in range(_sn_#{st.id}):
                        for _c in range(_sn_#{st.id}):
                            b_#{st.vt_node}[unsafe_offset=_vt_base + _r * _sn_#{st.id} + _c] = #{out_one} if _r == _c else #{out_zero}
        """
        |> String.trim_trailing()
      end
    end
  end

  defp emit_cholesky(st, all_nodes) do
    if SymDim.static_eq?(st.size, 0) do
      "    # stage #{st.id}: cholesky (empty)"
    else
      dims = Tuple.to_list(st.input_shape)
      rank = length(dims)
      n = List.last(dims)
      batch_dims = Enum.take(dims, rank - 2)
      num_batches = Types.shape_size(List.to_tuple(batch_dims))
      n_e = BufferPlan.to_mojo_int(n)
      batches_e = BufferPlan.to_mojo_int(num_batches)

      in_elem =
        Types.cast_expr("b_#{st.input}[unsafe_offset=_m_base + _idx]", st.input_type, {:f, 64})

      out_elem = Types.cast_expr("_lp[unsafe_offset=_idx]", {:f, 64}, st.type)

      inner =
        """
            var _m_base = _b * _cnn_#{st.id}
            for _idx in range(_cnn_#{st.id}):
                _lp[unsafe_offset=_idx] = #{in_elem}
            _dfm_cpu_cholesky_matrix(_lp, _cn_#{st.id})
            for _idx in range(_cnn_#{st.id}):
                b_#{st.out_node}[unsafe_offset=_m_base + _idx] = #{out_elem}
        """
        |> String.trim_trailing()

      if SymDim.static_eq?(num_batches, 1) do
        """
            # stage #{st.id}: cholesky
            var _cn_#{st.id} = #{n_e}
            if _cn_#{st.id} > 0:
                var _cnn_#{st.id} = _cn_#{st.id} * _cn_#{st.id}
                var _cl_buf_#{st.id} = _DfmCpuBuf[Float64](_cnn_#{st.id}, False)
                if _cl_buf_#{st.id}.addr == 0:
                    return -1
                var _lp = _cl_buf_#{st.id}.ptr()
                var _b = 0
        #{indent_cpu_lines(inner, "    ")}
                _ = _cl_buf_#{st.id}^
        """
        |> String.trim_trailing()
      else
        par_body =
          """
          var _cnn_#{st.id} = _cn_#{st.id} * _cn_#{st.id}
          var _cl_buf = _DfmCpuBuf[Float64](_cnn_#{st.id}, False)
          if _cl_buf.addr == 0:
              _ep_#{st.id}[].store(Int64(1))
              return
          var _lp = _cl_buf.ptr()
          for _b in range(_rs, _re):
          #{inner}
          _ = _cl_buf^
          """
          |> String.trim_trailing()

        par_block =
          emit_inline_par_dispatch(
            "chol_#{st.id}",
            all_nodes,
            [{"_cn_#{st.id}", :int}, {"_ep_#{st.id}", {:ptr, "Atomic[Int64]"}}],
            par_body,
            "_cb_#{st.id}",
            "max(1, _cb_#{st.id} // (_nw_chol_#{st.id} * 2))",
            "min(_dfm_nw, _cb_#{st.id})",
            "_cb_#{st.id} >= 2 and _dfm_nw > 1",
            "        "
          )

        """
            # stage #{st.id}: cholesky
            var _cn_#{st.id} = #{n_e}
            var _cb_#{st.id} = #{batches_e}
            if _cb_#{st.id} > 0 and _cn_#{st.id} > 0:
                var _ef_#{st.id} = stack_allocation[1, Atomic[Int64]]()
                _ef_#{st.id}.unsafe_write(Atomic[Int64](0))
                var _ep_#{st.id} = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=Int(_ef_#{st.id}))
        #{par_block}
                if _ep_#{st.id}[].load() != 0:
                    return -1
        """
        |> String.trim_trailing()
      end
    end
  end

  defp emit_lu(st, all_nodes) do
    if SymDim.static_eq?(st.size, 0) do
      "    # stage #{st.id}: lu (empty)"
    else
      dims = Tuple.to_list(st.input_shape)
      rank = length(dims)
      n = List.last(dims)
      batch_dims = Enum.take(dims, rank - 2)
      num_batches = Types.shape_size(List.to_tuple(batch_dims))
      n_e = BufferPlan.to_mojo_int(n)
      batches_e = BufferPlan.to_mojo_int(num_batches)

      in_elem =
        Types.cast_expr("b_#{st.input}[unsafe_offset=_m_base + _idx]", st.input_type, {:f, 64})

      p_one = Types.format_literal(1, st.p_type)
      p_zero = Types.format_literal(0, st.p_type)
      lu_one = Types.format_literal(1.0, st.type)
      lu_zero = Types.format_literal(0.0, st.type)
      w_cast = Types.cast_expr("_wp[unsafe_offset=_r * _ln_#{st.id} + _c]", {:f, 64}, st.type)

      inner =
        """
            var _m_base = _b * _lnn_#{st.id}
            for _idx in range(_lnn_#{st.id}):
                _wp[unsafe_offset=_idx] = #{in_elem}
            _ = _dfm_cpu_lu_factor(_wp, _pp, _ln_#{st.id})
            for _r in range(_ln_#{st.id}):
                var _ro = _m_base + _r * _ln_#{st.id}
                for _c in range(_ln_#{st.id}):
                    b_#{st.p_node}[unsafe_offset=_ro + _c] = #{p_one} if _r == Int(_pp[unsafe_offset=_c]) else #{p_zero}
                    if _r == _c:
                        b_#{st.l_node}[unsafe_offset=_ro + _c] = #{lu_one}
                        b_#{st.u_node}[unsafe_offset=_ro + _c] = #{w_cast}
                    elif _r > _c:
                        b_#{st.l_node}[unsafe_offset=_ro + _c] = #{w_cast}
                        b_#{st.u_node}[unsafe_offset=_ro + _c] = #{lu_zero}
                    else:
                        b_#{st.l_node}[unsafe_offset=_ro + _c] = #{lu_zero}
                        b_#{st.u_node}[unsafe_offset=_ro + _c] = #{w_cast}
        """
        |> String.trim_trailing()

      if SymDim.static_eq?(num_batches, 1) do
        """
            # stage #{st.id}: lu
            var _ln_#{st.id} = #{n_e}
            if _ln_#{st.id} > 0:
                var _lnn_#{st.id} = _ln_#{st.id} * _ln_#{st.id}
                var _lw_buf_#{st.id} = _DfmCpuBuf[Float64](_lnn_#{st.id}, False)
                var _lp_buf_#{st.id} = _DfmCpuBuf[Int32](_ln_#{st.id}, False)
                if _lw_buf_#{st.id}.addr == 0 or _lp_buf_#{st.id}.addr == 0:
                    return -1
                var _wp = _lw_buf_#{st.id}.ptr()
                var _pp = _lp_buf_#{st.id}.ptr()
                var _b = 0
        #{indent_cpu_lines(inner, "    ")}
                _ = _lw_buf_#{st.id}^
                _ = _lp_buf_#{st.id}^
        """
        |> String.trim_trailing()
      else
        par_body =
          """
          var _lnn_#{st.id} = _ln_#{st.id} * _ln_#{st.id}
          var _lw_buf = _DfmCpuBuf[Float64](_lnn_#{st.id}, False)
          var _lp_buf = _DfmCpuBuf[Int32](_ln_#{st.id}, False)
          if _lw_buf.addr == 0 or _lp_buf.addr == 0:
              _ep_#{st.id}[].store(Int64(1))
              return
          var _wp = _lw_buf.ptr()
          var _pp = _lp_buf.ptr()
          for _b in range(_rs, _re):
          #{inner}
          _ = _lw_buf^
          _ = _lp_buf^
          """
          |> String.trim_trailing()

        par_block =
          emit_inline_par_dispatch(
            "lu_#{st.id}",
            all_nodes,
            [{"_ln_#{st.id}", :int}, {"_ep_#{st.id}", {:ptr, "Atomic[Int64]"}}],
            par_body,
            "_lb_#{st.id}",
            "max(1, _lb_#{st.id} // (_nw_lu_#{st.id} * 2))",
            "min(_dfm_nw, _lb_#{st.id})",
            "_lb_#{st.id} >= 2 and _dfm_nw > 1",
            "        "
          )

        """
            # stage #{st.id}: lu
            var _ln_#{st.id} = #{n_e}
            var _lb_#{st.id} = #{batches_e}
            if _lb_#{st.id} > 0 and _ln_#{st.id} > 0:
                var _ef_#{st.id} = stack_allocation[1, Atomic[Int64]]()
                _ef_#{st.id}.unsafe_write(Atomic[Int64](0))
                var _ep_#{st.id} = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=Int(_ef_#{st.id}))
        #{par_block}
                if _ep_#{st.id}[].load() != 0:
                    return -1
        """
        |> String.trim_trailing()
      end
    end
  end

  defp emit_solve(st, all_nodes) do
    if SymDim.static_eq?(st.size, 0) do
      "    # stage #{st.id}: solve (empty)"
    else
      a_dims = Tuple.to_list(st.a_shape)
      b_dims = Tuple.to_list(st.b_shape)
      a_rank = length(a_dims)
      b_rank = length(b_dims)
      n = List.last(a_dims)
      batch_dims = Enum.take(a_dims, a_rank - 2)
      num_batches = Types.shape_size(List.to_tuple(batch_dims))
      k_cols = if b_rank == a_rank, do: List.last(b_dims), else: 1

      n_e = BufferPlan.to_mojo_int(n)
      k_e = BufferPlan.to_mojo_int(k_cols)
      batches_e = BufferPlan.to_mojo_int(num_batches)

      a_elem = Types.cast_expr("b_#{st.a}[unsafe_offset=_a_base + _idx]", st.a_type, {:f, 64})

      b_elem =
        Types.cast_expr(
          "b_#{st.b}[unsafe_offset=_b_base + _pr * _sk_#{st.id} + _col]",
          st.b_type,
          {:f, 64}
        )

      x_store = Types.cast_expr("_xp[unsafe_offset=_idx]", {:f, 64}, st.type)

      inner =
        """
            var _a_base = _b * _snn_#{st.id}
            var _b_base = _b * _snk_#{st.id}
            for _idx in range(_snn_#{st.id}):
                _wp[unsafe_offset=_idx] = #{a_elem}
            _ = _dfm_cpu_lu_factor(_wp, _pp, _sn_#{st.id})
            for _i in range(_sn_#{st.id}):
                var _pr = Int(_pp[unsafe_offset=_i])
                var _xi = _i * _sk_#{st.id}
                for _col in range(_sk_#{st.id}):
                    _xp[unsafe_offset=_xi + _col] = #{b_elem}
            _dfm_cpu_solve_lu(_wp, _xp, _sn_#{st.id}, _sk_#{st.id})
            for _idx in range(_snk_#{st.id}):
                b_#{st.out_node}[unsafe_offset=_b_base + _idx] = #{x_store}
        """
        |> String.trim_trailing()

      if SymDim.static_eq?(num_batches, 1) do
        """
            # stage #{st.id}: solve
            var _sn_#{st.id} = #{n_e}
            var _sk_#{st.id} = #{k_e}
            if _sn_#{st.id} > 0 and _sk_#{st.id} > 0:
                var _snn_#{st.id} = _sn_#{st.id} * _sn_#{st.id}
                var _snk_#{st.id} = _sn_#{st.id} * _sk_#{st.id}
                var _sw_buf_#{st.id} = _DfmCpuBuf[Float64](_snn_#{st.id}, False)
                var _sp_buf_#{st.id} = _DfmCpuBuf[Int32](_sn_#{st.id}, False)
                var _sx_buf_#{st.id} = _DfmCpuBuf[Float64](_snk_#{st.id}, False)
                if _sw_buf_#{st.id}.addr == 0 or _sp_buf_#{st.id}.addr == 0 or _sx_buf_#{st.id}.addr == 0:
                    return -1
                var _wp = _sw_buf_#{st.id}.ptr()
                var _pp = _sp_buf_#{st.id}.ptr()
                var _xp = _sx_buf_#{st.id}.ptr()
                var _b = 0
        #{indent_cpu_lines(inner, "    ")}
                _ = _sw_buf_#{st.id}^
                _ = _sp_buf_#{st.id}^
                _ = _sx_buf_#{st.id}^
        """
        |> String.trim_trailing()
      else
        par_body =
          """
          var _snn_#{st.id} = _sn_#{st.id} * _sn_#{st.id}
          var _snk_#{st.id} = _sn_#{st.id} * _sk_#{st.id}
          var _sw_buf = _DfmCpuBuf[Float64](_snn_#{st.id}, False)
          var _sp_buf = _DfmCpuBuf[Int32](_sn_#{st.id}, False)
          var _sx_buf = _DfmCpuBuf[Float64](_snk_#{st.id}, False)
          if _sw_buf.addr == 0 or _sp_buf.addr == 0 or _sx_buf.addr == 0:
              _ep_#{st.id}[].store(Int64(1))
              return
          var _wp = _sw_buf.ptr()
          var _pp = _sp_buf.ptr()
          var _xp = _sx_buf.ptr()
          for _b in range(_rs, _re):
          #{inner}
          _ = _sw_buf^
          _ = _sp_buf^
          _ = _sx_buf^
          """
          |> String.trim_trailing()

        par_block =
          emit_inline_par_dispatch(
            "solve_#{st.id}",
            all_nodes,
            [
              {"_sn_#{st.id}", :int},
              {"_sk_#{st.id}", :int},
              {"_ep_#{st.id}", {:ptr, "Atomic[Int64]"}}
            ],
            par_body,
            "_sb_#{st.id}",
            "max(1, _sb_#{st.id} // (_nw_solve_#{st.id} * 2))",
            "min(_dfm_nw, _sb_#{st.id})",
            "_sb_#{st.id} >= 2 and _dfm_nw > 1",
            "        "
          )

        """
            # stage #{st.id}: solve
            var _sn_#{st.id} = #{n_e}
            var _sk_#{st.id} = #{k_e}
            var _sb_#{st.id} = #{batches_e}
            if _sb_#{st.id} > 0 and _sn_#{st.id} > 0 and _sk_#{st.id} > 0:
                var _ef_#{st.id} = stack_allocation[1, Atomic[Int64]]()
                _ef_#{st.id}.unsafe_write(Atomic[Int64](0))
                var _ep_#{st.id} = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=Int(_ef_#{st.id}))
        #{par_block}
                if _ep_#{st.id}[].load() != 0:
                    return -1
        """
        |> String.trim_trailing()
      end
    end
  end

  defp emit_determinant(st, all_nodes) do
    if SymDim.static_eq?(st.size, 0) do
      "    # stage #{st.id}: determinant (empty)"
    else
      dims = Tuple.to_list(st.input_shape)
      rank = length(dims)
      n = List.last(dims)
      batch_dims = Enum.take(dims, rank - 2)
      num_batches = Types.shape_size(List.to_tuple(batch_dims))
      n_e = BufferPlan.to_mojo_int(n)
      batches_e = BufferPlan.to_mojo_int(num_batches)

      in_elem =
        Types.cast_expr("b_#{st.input}[unsafe_offset=_m_base + _idx]", st.input_type, {:f, 64})

      det_store = Types.cast_expr("_dv", {:f, 64}, st.type)

      inner =
        """
            var _m_base = _b * _dnn_#{st.id}
            for _idx in range(_dnn_#{st.id}):
                _wp[unsafe_offset=_idx] = #{in_elem}
            var _dv = _dfm_cpu_det_matrix(_wp, _pp, _dn_#{st.id})
            b_#{st.out_node}[unsafe_offset=_b] = #{det_store}
        """
        |> String.trim_trailing()

      if SymDim.static_eq?(num_batches, 1) do
        """
            # stage #{st.id}: determinant
            var _dn_#{st.id} = #{n_e}
            if _dn_#{st.id} >= 0:
                var _dnn_#{st.id} = _dn_#{st.id} * _dn_#{st.id}
                var _dw_buf_#{st.id} = _DfmCpuBuf[Float64](max(1, _dnn_#{st.id}), False)
                var _dp_buf_#{st.id} = _DfmCpuBuf[Int32](max(1, _dn_#{st.id}), False)
                if _dw_buf_#{st.id}.addr == 0 or _dp_buf_#{st.id}.addr == 0:
                    return -1
                var _wp = _dw_buf_#{st.id}.ptr()
                var _pp = _dp_buf_#{st.id}.ptr()
                var _b = 0
        #{indent_cpu_lines(inner, "    ")}
                _ = _dw_buf_#{st.id}^
                _ = _dp_buf_#{st.id}^
        """
        |> String.trim_trailing()
      else
        par_body =
          """
          var _dnn_#{st.id} = _dn_#{st.id} * _dn_#{st.id}
          var _dw_buf = _DfmCpuBuf[Float64](max(1, _dnn_#{st.id}), False)
          var _dp_buf = _DfmCpuBuf[Int32](max(1, _dn_#{st.id}), False)
          if _dw_buf.addr == 0 or _dp_buf.addr == 0:
              _ep_#{st.id}[].store(Int64(1))
              return
          var _wp = _dw_buf.ptr()
          var _pp = _dp_buf.ptr()
          for _b in range(_rs, _re):
          #{inner}
          _ = _dw_buf^
          _ = _dp_buf^
          """
          |> String.trim_trailing()

        par_block =
          emit_inline_par_dispatch(
            "det_#{st.id}",
            all_nodes,
            [{"_dn_#{st.id}", :int}, {"_ep_#{st.id}", {:ptr, "Atomic[Int64]"}}],
            par_body,
            "_db_#{st.id}",
            "max(1, _db_#{st.id} // (_nw_det_#{st.id} * 2))",
            "min(_dfm_nw, _db_#{st.id})",
            "_db_#{st.id} >= 2 and _dfm_nw > 1",
            "        "
          )

        """
            # stage #{st.id}: determinant
            var _dn_#{st.id} = #{n_e}
            var _db_#{st.id} = #{batches_e}
            if _db_#{st.id} > 0:
                var _ef_#{st.id} = stack_allocation[1, Atomic[Int64]]()
                _ef_#{st.id}.unsafe_write(Atomic[Int64](0))
                var _ep_#{st.id} = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=Int(_ef_#{st.id}))
        #{par_block}
                if _ep_#{st.id}[].load() != 0:
                    return -1
        """
        |> String.trim_trailing()
      end
    end
  end

  defp emit_qr(st, all_nodes) do
    if SymDim.static_eq?(st.size, 0) do
      "    # stage #{st.id}: qr (empty)"
    else
      dims = Tuple.to_list(st.input_shape)
      rank = length(dims)
      m = Enum.at(dims, rank - 2)
      n = Enum.at(dims, rank - 1)
      batch_dims = Enum.take(dims, rank - 2)
      num_batches = Types.shape_size(List.to_tuple(batch_dims))
      m_e = BufferPlan.to_mojo_int(m)
      n_e = BufferPlan.to_mojo_int(n)
      batches_e = BufferPlan.to_mojo_int(num_batches)
      complete_str = if st.mode == :complete, do: "True", else: "False"

      min_normal =
        case st.type do
          {:f, 16} -> 6.103515625e-5
          {:f, 64} -> 2.2250738585072014e-308
          _ -> 1.1754943508222875e-38
        end

      raw_eps = Map.get(st, :eps, 1.0e-10) * 1.0
      explicit_eps_str = if raw_eps != 1.0e-10, do: "True", else: "False"
      eff_eps = max(raw_eps, min_normal)
      sqrt_eps = :math.sqrt(eff_eps)
      eps_lit = Types.format_literal(eff_eps, {:f, 64})
      sqrt_eps_lit = Types.format_literal(sqrt_eps, {:f, 64})

      in_elem =
        Types.cast_expr("b_#{st.input}[unsafe_offset=_a_base + _idx]", st.input_type, {:f, 64})

      q_store = Types.cast_expr("_qp[unsafe_offset=_idx]", {:f, 64}, st.type)
      r_store = Types.cast_expr("_rp[unsafe_offset=_r * _qn_#{st.id} + _c]", {:f, 64}, st.type)

      inner =
        """
            var _a_base = _b * _qm_#{st.id} * _qn_#{st.id}
            var _q_base = _b * _qm_#{st.id} * _qcols_#{st.id}
            var _r_base = _b * _rrows_#{st.id} * _qn_#{st.id}
            for _idx in range(_qm_#{st.id} * _qn_#{st.id}):
                _rp[unsafe_offset=_idx] = #{in_elem}
            _dfm_cpu_qr_matrix(_rp, _qp, _tp, _dp, _qm_#{st.id}, _qn_#{st.id}, _qcols_#{st.id}, #{eps_lit}, #{sqrt_eps_lit}, #{explicit_eps_str})
            for _idx in range(_qm_#{st.id} * _qcols_#{st.id}):
                b_#{st.q_node}[unsafe_offset=_q_base + _idx] = #{q_store}
            for _r in range(_rrows_#{st.id}):
                var _ro = _r_base + _r * _qn_#{st.id}
                for _c in range(_qn_#{st.id}):
                    b_#{st.r_node}[unsafe_offset=_ro + _c] = #{r_store}
        """
        |> String.trim_trailing()

      if SymDim.static_eq?(num_batches, 1) do
        """
            # stage #{st.id}: qr
            var _qm_#{st.id} = #{m_e}
            var _qn_#{st.id} = #{n_e}
            if _qm_#{st.id} > 0:
                var _qk_#{st.id} = min(_qm_#{st.id}, _qn_#{st.id})
                var _qcols_#{st.id} = _qm_#{st.id} if #{complete_str} else _qk_#{st.id}
                var _rrows_#{st.id} = _qm_#{st.id} if #{complete_str} else _qk_#{st.id}
                var _qr_buf_#{st.id} = _DfmCpuBuf[Float64](max(1, _qm_#{st.id} * _qn_#{st.id}), False)
                var _qq_buf_#{st.id} = _DfmCpuBuf[Float64](max(1, _qm_#{st.id} * _qcols_#{st.id}), False)
                var _qt_buf_#{st.id} = _DfmCpuBuf[Float64](max(1, _qk_#{st.id}), False)
                var _qd_buf_#{st.id} = _DfmCpuBuf[Float64](max(1, max(_qn_#{st.id}, _qcols_#{st.id})), False)
                if _qr_buf_#{st.id}.addr == 0 or _qq_buf_#{st.id}.addr == 0 or _qt_buf_#{st.id}.addr == 0 or _qd_buf_#{st.id}.addr == 0:
                    return -1
                var _rp = _qr_buf_#{st.id}.ptr()
                var _qp = _qq_buf_#{st.id}.ptr()
                var _tp = _qt_buf_#{st.id}.ptr()
                var _dp = _qd_buf_#{st.id}.ptr()
                var _b = 0
        #{indent_cpu_lines(inner, "    ")}
                _ = _qr_buf_#{st.id}^
                _ = _qq_buf_#{st.id}^
                _ = _qt_buf_#{st.id}^
                _ = _qd_buf_#{st.id}^
        """
        |> String.trim_trailing()
      else
        par_body =
          """
          var _qk_#{st.id} = min(_qm_#{st.id}, _qn_#{st.id})
          var _qcols_#{st.id} = _qm_#{st.id} if #{complete_str} else _qk_#{st.id}
          var _rrows_#{st.id} = _qm_#{st.id} if #{complete_str} else _qk_#{st.id}
          var _qr_buf = _DfmCpuBuf[Float64](max(1, _qm_#{st.id} * _qn_#{st.id}), False)
          var _qq_buf = _DfmCpuBuf[Float64](max(1, _qm_#{st.id} * _qcols_#{st.id}), False)
          var _qt_buf = _DfmCpuBuf[Float64](max(1, _qk_#{st.id}), False)
          var _qd_buf = _DfmCpuBuf[Float64](max(1, max(_qn_#{st.id}, _qcols_#{st.id})), False)
          if _qr_buf.addr == 0 or _qq_buf.addr == 0 or _qt_buf.addr == 0 or _qd_buf.addr == 0:
              _ep_#{st.id}[].store(Int64(1))
              return
          var _rp = _qr_buf.ptr()
          var _qp = _qq_buf.ptr()
          var _tp = _qt_buf.ptr()
          var _dp = _qd_buf.ptr()
          for _b in range(_rs, _re):
          #{inner}
          _ = _qr_buf^
          _ = _qq_buf^
          _ = _qt_buf^
          _ = _qd_buf^
          """
          |> String.trim_trailing()

        par_block =
          emit_inline_par_dispatch(
            "qr_#{st.id}",
            all_nodes,
            [
              {"_qm_#{st.id}", :int},
              {"_qn_#{st.id}", :int},
              {"_ep_#{st.id}", {:ptr, "Atomic[Int64]"}}
            ],
            par_body,
            "_qb_#{st.id}",
            "max(1, _qb_#{st.id} // (_nw_qr_#{st.id} * 2))",
            "min(_dfm_nw, _qb_#{st.id})",
            "_qb_#{st.id} >= 2 and _dfm_nw > 1",
            "        "
          )

        """
            # stage #{st.id}: qr
            var _qm_#{st.id} = #{m_e}
            var _qn_#{st.id} = #{n_e}
            var _qb_#{st.id} = #{batches_e}
            if _qb_#{st.id} > 0 and _qm_#{st.id} > 0:
                var _ef_#{st.id} = stack_allocation[1, Atomic[Int64]]()
                _ef_#{st.id}.unsafe_write(Atomic[Int64](0))
                var _ep_#{st.id} = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=Int(_ef_#{st.id}))
        #{par_block}
                if _ep_#{st.id}[].load() != 0:
                    return -1
        """
        |> String.trim_trailing()
      end
    end
  end

  ## Fused Multi-Core SIMD CPU RMSNorm & Softmax

  defp cpu_f32_load_vec(ptr, off, w_expr, {:f, 32}),
    do: "#{ptr}.unsafe_load[width=#{w_expr}](#{off})"

  defp cpu_f32_load_vec(ptr, off, w_expr, _type),
    do: "#{ptr}.unsafe_load[width=#{w_expr}](#{off}).cast[DType.float32]()"

  defp cpu_f32_load_scalar(ptr, off, {:f, 32}),
    do: "#{ptr}[unsafe_offset=#{off}]"

  defp cpu_f32_load_scalar(ptr, off, _type),
    do: "#{ptr}[unsafe_offset=#{off}].cast[DType.float32]()"

  defp cpu_f32_to_out(expr, {:f, 32}), do: expr
  defp cpu_f32_to_out(expr, type), do: "(#{expr}).cast[#{Types.mojo_dtype(type)}]()"

  defp emit_cpu_rms_norm(st, all_nodes) do
    rows_e = BufferPlan.to_mojo_int(st.rows)
    cols_e = BufferPlan.to_mojo_int(st.cols)
    denom_lit = Types.format_literal(st.denom, {:f, 32})
    eps_lit = Types.format_literal(st.eps, {:f, 32})
    in_t = Map.get(st, :input_type, st.type)
    gamma_t = Map.get(st, :gamma_type, st.type)
    gamma_shift = Map.get(st, :gamma_shift, 0.0)
    t = st.type

    cast_before_gamma? = Map.get(st, :cast_before_gamma?, false) and t in [{:f, 16}, {:bf, 16}]
    gamma_shift_type = Map.get(st, :gamma_shift_type, t)
    round_shift? = gamma_shift != 0.0 and gamma_shift_type in [{:f, 16}, {:bf, 16}]

    gamma_vec_expr =
      if st.gamma do
        raw = cpu_f32_load_vec("b_#{st.gamma}", "_c", "_W_#{st.id}", gamma_t)

        shifted =
          if gamma_shift != 0.0,
            do: "(#{raw} + #{Types.format_literal(gamma_shift, {:f, 32})})",
            else: raw

        if round_shift? do
          "(#{cpu_f32_to_out(shifted, gamma_shift_type)}).cast[DType.float32]()"
        else
          shifted
        end
      end

    gamma_scalar_expr =
      if st.gamma do
        raw = cpu_f32_load_scalar("b_#{st.gamma}", "_c", gamma_t)

        shifted =
          if gamma_shift != 0.0,
            do: "(#{raw} + #{Types.format_literal(gamma_shift, {:f, 32})})",
            else: raw

        if round_shift? do
          "(#{cpu_f32_to_out(shifted, gamma_shift_type)}).cast[DType.float32]()"
        else
          shifted
        end
      end

    scale_vec =
      if st.gamma do
        norm_expr =
          if cast_before_gamma?,
            do: "(#{cpu_f32_to_out("_v * _inv", t)}).cast[DType.float32]()",
            else: "(_v * _inv)"

        cpu_f32_to_out("#{norm_expr} * #{gamma_vec_expr}", t)
      else
        cpu_f32_to_out("_v * _inv", t)
      end

    scale_scalar =
      if st.gamma do
        norm_expr =
          if cast_before_gamma?,
            do: "(#{cpu_f32_to_out("_v * _inv", t)}).cast[DType.float32]()",
            else: "(_v * _inv)"

        cpu_f32_to_out("#{norm_expr} * #{gamma_scalar_expr}", t)
      else
        cpu_f32_to_out("_v * _inv", t)
      end

    row_body =
      """
              var _base = _r * _cols_#{st.id}
              var _sq_v = SIMD[DType.float32, _W_#{st.id}](0.0)
              var _c = 0
              while _c + _W_#{st.id} <= _cols_#{st.id}:
                  var _v = #{cpu_f32_load_vec("b_#{st.input}", "_base + _c", "_W_#{st.id}", in_t)}
                  _sq_v += _v * _v
                  _c += _W_#{st.id}
              var _sq = _sq_v.reduce_add()
              while _c < _cols_#{st.id}:
                  var _v = #{cpu_f32_load_scalar("b_#{st.input}", "_base + _c", in_t)}
                  _sq += _v * _v
                  _c += 1
              var _inv = rsqrt(_sq / #{denom_lit} + #{eps_lit})
              _c = 0
              while _c + _W_#{st.id} <= _cols_#{st.id}:
                  var _v = #{cpu_f32_load_vec("b_#{st.input}", "_base + _c", "_W_#{st.id}", in_t)}
                  b_#{st.out_node}.unsafe_store[width=_W_#{st.id}](_base + _c, #{scale_vec})
                  _c += _W_#{st.id}
              while _c < _cols_#{st.id}:
                  var _v = #{cpu_f32_load_scalar("b_#{st.input}", "_base + _c", in_t)}
                  b_#{st.out_node}[unsafe_offset=_base + _c] = #{scale_scalar}
                  _c += 1
      """
      |> String.trim_trailing()

    if SymDim.static_int?(st.rows) and st.rows < 32 do
      """
          # stage #{st.id}: fused CPU RMSNorm
          var _rows_#{st.id} = #{rows_e}
          var _cols_#{st.id} = #{cols_e}
          if _rows_#{st.id} > 0 and _cols_#{st.id} > 0:
              comptime _W_#{st.id} = simd_width_of[DType.float32]() * 2
              for _r in range(_rows_#{st.id}):
      #{indent_cpu_lines(row_body, "    ")}
      """
      |> String.trim_trailing()
    else
      rms_clean =
        row_body
        |> String.split("\n")
        |> Enum.map_join("\n", fn line ->
          "    " <> String.replace_prefix(line, "        ", "")
        end)

      rms_par_body =
        """
        comptime _W_#{st.id} = simd_width_of[DType.float32]() * 2
        for _r in range(_rs, _re):
        #{rms_clean}
        """
        |> String.trim_trailing()

      rms_par_block =
        emit_inline_par_dispatch(
          "rms_#{st.id}",
          all_nodes,
          [{"_cols_#{st.id}", :int}],
          rms_par_body,
          "_rows_#{st.id}",
          "max(4, _rows_#{st.id} // (_nw_rms_#{st.id} * 8))",
          "min(_dfm_nw, max(1, _rows_#{st.id} // 4))",
          "_rows_#{st.id} >= 32",
          "        "
        )

      """
          # stage #{st.id}: fused CPU RMSNorm
          var _rows_#{st.id} = #{rows_e}
          var _cols_#{st.id} = #{cols_e}
          if _rows_#{st.id} > 0 and _cols_#{st.id} > 0:
      #{rms_par_block}
      """
      |> String.trim_trailing()
    end
  end

  defp cpu_ln_denom_f32_expr({:static, v}), do: Types.format_literal(v, {:f, 32})
  defp cpu_ln_denom_f32_expr({:sym, expr}), do: "Float32(#{BufferPlan.to_mojo_int(expr)})"

  defp emit_cpu_layer_norm(st, all_nodes) do
    rows_e = BufferPlan.to_mojo_int(st.rows)
    cols_e = BufferPlan.to_mojo_int(st.cols)
    denom_mean_e = cpu_ln_denom_f32_expr(st.denom_mean)
    denom_var_e = cpu_ln_denom_f32_expr(st.denom_var)
    eps_lit = Types.format_literal(st.eps, {:f, 32})
    in_t = Map.get(st, :input_type, st.type)
    t = st.type
    gamma_t = if st.gamma, do: Map.fetch!(all_nodes, st.gamma).type, else: nil
    beta_t = if st.beta, do: Map.fetch!(all_nodes, st.beta).type, else: nil

    affine_vec =
      "_d * _inv"
      |> then(fn expr ->
        if st.gamma,
          do: "(#{expr}) * #{cpu_f32_load_vec("b_#{st.gamma}", "_c", "_W_#{st.id}", gamma_t)}",
          else: expr
      end)
      |> then(fn expr ->
        if st.beta,
          do: "(#{expr}) + #{cpu_f32_load_vec("b_#{st.beta}", "_c", "_W_#{st.id}", beta_t)}",
          else: expr
      end)
      |> cpu_f32_to_out(t)

    affine_scalar =
      "_d * _inv"
      |> then(fn expr ->
        if st.gamma,
          do: "(#{expr}) * #{cpu_f32_load_scalar("b_#{st.gamma}", "_c", gamma_t)}",
          else: expr
      end)
      |> then(fn expr ->
        if st.beta,
          do: "(#{expr}) + #{cpu_f32_load_scalar("b_#{st.beta}", "_c", beta_t)}",
          else: expr
      end)
      |> cpu_f32_to_out(t)

    row_body =
      """
              var _base = _r * _cols_#{st.id}
              var _sum_v = SIMD[DType.float32, _W_#{st.id}](0.0)
              var _c = 0
              while _c + _W_#{st.id} <= _cols_#{st.id}:
                  _sum_v += #{cpu_f32_load_vec("b_#{st.input}", "_base + _c", "_W_#{st.id}", in_t)}
                  _c += _W_#{st.id}
              var _sum = _sum_v.reduce_add()
              while _c < _cols_#{st.id}:
                  _sum += #{cpu_f32_load_scalar("b_#{st.input}", "_base + _c", in_t)}
                  _c += 1
              var _mean = _sum / #{denom_mean_e}
              var _sq_v = SIMD[DType.float32, _W_#{st.id}](0.0)
              _c = 0
              while _c + _W_#{st.id} <= _cols_#{st.id}:
                  var _d = #{cpu_f32_load_vec("b_#{st.input}", "_base + _c", "_W_#{st.id}", in_t)} - _mean
                  _sq_v += _d * _d
                  _c += _W_#{st.id}
              var _sq = _sq_v.reduce_add()
              while _c < _cols_#{st.id}:
                  var _d = #{cpu_f32_load_scalar("b_#{st.input}", "_base + _c", in_t)} - _mean
                  _sq += _d * _d
                  _c += 1
              var _inv = rsqrt(_sq / #{denom_var_e} + #{eps_lit})
              _c = 0
              while _c + _W_#{st.id} <= _cols_#{st.id}:
                  var _d = #{cpu_f32_load_vec("b_#{st.input}", "_base + _c", "_W_#{st.id}", in_t)} - _mean
                  b_#{st.out_node}.unsafe_store[width=_W_#{st.id}](_base + _c, #{affine_vec})
                  _c += _W_#{st.id}
              while _c < _cols_#{st.id}:
                  var _d = #{cpu_f32_load_scalar("b_#{st.input}", "_base + _c", in_t)} - _mean
                  b_#{st.out_node}[unsafe_offset=_base + _c] = #{affine_scalar}
                  _c += 1
      """
      |> String.trim_trailing()

    if SymDim.static_int?(st.rows) and st.rows < 32 do
      """
          # stage #{st.id}: fused CPU LayerNorm
          var _rows_#{st.id} = #{rows_e}
          var _cols_#{st.id} = #{cols_e}
          if _rows_#{st.id} > 0 and _cols_#{st.id} > 0:
              comptime _W_#{st.id} = simd_width_of[DType.float32]() * 2
              for _r in range(_rows_#{st.id}):
      #{indent_cpu_lines(row_body, "    ")}
      """
      |> String.trim_trailing()
    else
      ln_clean =
        row_body
        |> String.split("\n")
        |> Enum.map_join("\n", fn line ->
          "    " <> String.replace_prefix(line, "        ", "")
        end)

      ln_par_body =
        """
        comptime _W_#{st.id} = simd_width_of[DType.float32]() * 2
        for _r in range(_rs, _re):
        #{ln_clean}
        """
        |> String.trim_trailing()

      ln_par_block =
        emit_inline_par_dispatch(
          "ln_#{st.id}",
          all_nodes,
          [{"_cols_#{st.id}", :int}],
          ln_par_body,
          "_rows_#{st.id}",
          "max(4, _rows_#{st.id} // (_nw_ln_#{st.id} * 8))",
          "min(_dfm_nw, max(1, _rows_#{st.id} // 4))",
          "_rows_#{st.id} >= 32",
          "        "
        )

      """
          # stage #{st.id}: fused CPU LayerNorm
          var _rows_#{st.id} = #{rows_e}
          var _cols_#{st.id} = #{cols_e}
          if _rows_#{st.id} > 0 and _cols_#{st.id} > 0:
      #{ln_par_block}
      """
      |> String.trim_trailing()
    end
  end

  defp emit_cpu_cross_entropy_soft(st, all_nodes) do
    rows_e = BufferPlan.to_mojo_int(st.rows)
    cols_e = BufferPlan.to_mojo_int(st.cols)
    in_t = st.input_type
    tgt_t = st.target_type
    t = st.type

    final_expr =
      if st.negate? do
        "(_st * log(_s) - _dot) if not (_st == Float32(0.0)) else (-_dot)"
      else
        "(_dot - _st * log(_s)) if not (_st == Float32(0.0)) else _dot"
      end

    row_body =
      """
              var _base = _r * _cols_#{st.id}
              var _neginf = Float32(-1.0) / Float32(0.0)
              var _posinf = Float32(1.0) / Float32(0.0)
              var _m = Float32(-3.4028234e38)
              var _s = Float32(0.0)
              var _st = Float32(0.0)
              var _dot = Float32(0.0)
              var _has = False
              var _all_ord = SIMD[DType.bool, _W_#{st.id}](fill=True)
              var _all_ord_s = True
              var _c = 0
              while _c + _W_#{st.id} <= _cols_#{st.id}:
                  var _x = #{cpu_f32_load_vec("b_#{st.logits}", "_base + _c", "_W_#{st.id}", in_t)}
                  var _t = #{cpu_f32_load_vec("b_#{st.targets}", "_base + _c", "_W_#{st.id}", tgt_t)}
                  _all_ord &= _x.lt(_posinf)
                  if not _x.eq(_neginf).reduce_and():
                      var _cm = _x.reduce_max()
                      if not _has:
                          _m = _cm
                          _has = True
                      elif _cm > _m:
                          _s = _s * exp(_m - _cm)
                          if not (_st == Float32(0.0)):
                              _dot = _dot + _st * (_m - _cm)
                          _m = _cm
                      var _dx = _x - _m
                      _s = _s + exp(_dx).reduce_add()
                      _st = _st + _t.reduce_add()
                      _dot = _dot + (~_t.eq(Float32(0.0))).select(_t * _dx, SIMD[DType.float32, _W_#{st.id}](0.0)).reduce_add()
                  else:
                      _st = _st + _t.reduce_add()
                      _dot = _dot + (~_t.eq(Float32(0.0))).select(_t * _x, SIMD[DType.float32, _W_#{st.id}](0.0)).reduce_add()
                  _c += _W_#{st.id}
              while _c < _cols_#{st.id}:
                  var _x = #{cpu_f32_load_scalar("b_#{st.logits}", "_base + _c", in_t)}
                  var _t = #{cpu_f32_load_scalar("b_#{st.targets}", "_base + _c", tgt_t)}
                  _all_ord_s = _all_ord_s and (_x < _posinf)
                  if not (_x == _neginf):
                      if not _has:
                          _m = _x
                          _has = True
                      elif _x > _m:
                          _s = _s * exp(_m - _x)
                          if not (_st == Float32(0.0)):
                              _dot = _dot + _st * (_m - _x)
                          _m = _x
                      var _dx = _x - _m
                      _s = _s + exp(_dx)
                      _st = _st + _t
                      if not (_t == Float32(0.0)):
                          _dot = _dot + _t * _dx
                  else:
                      _st = _st + _t
                      if not (_t == Float32(0.0)):
                          _dot = _dot + _t * _x
                  _c += 1
              var _res = Float32(0.0) / Float32(0.0)
              if _has and _all_ord.reduce_and() and _all_ord_s:
                  _res = #{final_expr}
              b_#{st.out_node}[unsafe_offset=_r] = #{cpu_f32_to_out("_res", t)}
      """
      |> String.trim_trailing()

    ces_clean =
      row_body
      |> String.split("\n")
      |> Enum.map_join("\n", fn line -> "    " <> String.replace_prefix(line, "        ", "") end)

    ces_par_body =
      """
      comptime _W_#{st.id} = simd_width_of[DType.float32]() * 2
      for _r in range(_rs, _re):
      #{ces_clean}
      """
      |> String.trim_trailing()

    ces_par_block =
      emit_inline_par_dispatch(
        "ces_#{st.id}",
        all_nodes,
        [{"_cols_#{st.id}", :int}],
        ces_par_body,
        "_rows_#{st.id}",
        "max(1, _rows_#{st.id} // (_nw_ces_#{st.id} * 4))",
        "min(_dfm_nw, max(1, _rows_#{st.id} // 2))",
        "_rows_#{st.id} >= 8",
        "        "
      )

    empty_lit =
      if Map.get(st, :outer_negate?, false) and Types.float_type?(t),
        do: Types.format_literal(-0.0, t),
        else: Types.format_literal(0, t)

    """
        # stage #{st.id}: fused CPU online soft Cross-Entropy
        var _rows_#{st.id} = #{rows_e}
        var _cols_#{st.id} = #{cols_e}
        if _rows_#{st.id} > 0 and _cols_#{st.id} > 0:
    #{ces_par_block}
        elif _rows_#{st.id} > 0:
            for _r in range(_rows_#{st.id}):
                b_#{st.out_node}[unsafe_offset=_r] = #{empty_lit}
    """
    |> String.trim_trailing()
  end

  defp emit_cpu_cross_entropy_idx(st, all_nodes) do
    rows_e = BufferPlan.to_mojo_int(st.rows)
    cols_e = BufferPlan.to_mojo_int(st.cols)
    in_t = st.input_type
    t = st.type

    clamped_idx =
      Ops.emit_clamped_index(
        "b_#{st.indices}[unsafe_offset=_r]",
        st.indices_type,
        "max(0, _cols_#{st.id} - 1)"
      )

    final_expr = if st.negate?, do: "_lse - _tl", else: "_tl - _lse"

    row_body =
      """
              var _base = _r * _cols_#{st.id}
              var _neginf = Float32(-1.0) / Float32(0.0)
              var _posinf = Float32(1.0) / Float32(0.0)
              var _m = Float32(-3.4028234e38)
              var _s = Float32(0.0)
              var _has = False
              var _all_ord = SIMD[DType.bool, _W_#{st.id}](fill=True)
              var _all_ord_s = True
              var _c = 0
              while _c + _W_#{st.id} <= _cols_#{st.id}:
                  var _x = #{cpu_f32_load_vec("b_#{st.logits}", "_base + _c", "_W_#{st.id}", in_t)}
                  _all_ord &= _x.lt(_posinf)
                  if not _x.eq(_neginf).reduce_and():
                      var _cm = _x.reduce_max()
                      if not _has:
                          _m = _cm
                          _has = True
                      elif _cm > _m:
                          _s = _s * exp(_m - _cm)
                          _m = _cm
                      _s = _s + exp(_x - _m).reduce_add()
                  _c += _W_#{st.id}
              while _c < _cols_#{st.id}:
                  var _x = #{cpu_f32_load_scalar("b_#{st.logits}", "_base + _c", in_t)}
                  _all_ord_s = _all_ord_s and (_x < _posinf)
                  if not (_x == _neginf):
                      if not _has:
                          _m = _x
                          _has = True
                      elif _x > _m:
                          _s = _s * exp(_m - _x)
                          _m = _x
                      _s = _s + exp(_x - _m)
                  _c += 1
              var _res = Float32(0.0) / Float32(0.0)
              if _has and _all_ord.reduce_and() and _all_ord_s:
                  var _ti = #{clamped_idx}
                  var _tl = #{cpu_f32_load_scalar("b_#{st.logits}", "_base + _ti", in_t)}
                  var _lse = _m + log(_s)
                  _res = #{final_expr}
              b_#{st.out_node}[unsafe_offset=_r] = #{cpu_f32_to_out("_res", t)}
      """
      |> String.trim_trailing()

    cei_clean =
      row_body
      |> String.split("\n")
      |> Enum.map_join("\n", fn line -> "    " <> String.replace_prefix(line, "        ", "") end)

    cei_par_body =
      """
      comptime _W_#{st.id} = simd_width_of[DType.float32]() * 2
      for _r in range(_rs, _re):
      #{cei_clean}
      """
      |> String.trim_trailing()

    cei_par_block =
      emit_inline_par_dispatch(
        "cei_#{st.id}",
        all_nodes,
        [{"_cols_#{st.id}", :int}],
        cei_par_body,
        "_rows_#{st.id}",
        "max(1, _rows_#{st.id} // (_nw_cei_#{st.id} * 4))",
        "min(_dfm_nw, max(1, _rows_#{st.id} // 2))",
        "_rows_#{st.id} >= 8",
        "        "
      )

    """
        # stage #{st.id}: fused CPU online index Cross-Entropy
        var _rows_#{st.id} = #{rows_e}
        var _cols_#{st.id} = #{cols_e}
        if _rows_#{st.id} > 0 and _cols_#{st.id} > 0:
    #{cei_par_block}
        elif _rows_#{st.id} > 0:
            for _r in range(_rows_#{st.id}):
                b_#{st.out_node}[unsafe_offset=_r] = #{Types.format_literal(0, t)}
    """
    |> String.trim_trailing()
  end

  defp cpu_rope_cs_index_spec(outer_dims, cs_shape, cs_axes, row_var) do
    rank = length(outer_dims) + 1
    last_ax = rank - 1
    outer_strides = Types.row_major_strides(List.to_tuple(outer_dims))
    cs_dims = Tuple.to_list(cs_shape)
    cs_strides = Types.row_major_strides(cs_shape)
    axis_to_src = cs_axes |> Enum.with_index() |> Map.new()

    base_terms =
      outer_dims
      |> Enum.with_index()
      |> Enum.flat_map(fn {_od, ax} ->
        case Map.get(axis_to_src, ax) do
          nil ->
            []

          src_ax ->
            cd = Enum.at(cs_dims, src_ax)

            if SymDim.static_eq?(cd, 1) do
              []
            else
              coord = Ops.coord_expr(row_var, ax, outer_dims, outer_strides)
              cs_st = Enum.at(cs_strides, src_ax)

              if SymDim.static_eq?(cs_st, 1),
                do: ["(#{coord})"],
                else: ["((#{coord}) * #{BufferPlan.to_mojo_int(cs_st)})"]
            end
        end
      end)

    base_expr = if base_terms == [], do: "0", else: Enum.join(base_terms, " + ")

    last_unit? =
      case Map.get(axis_to_src, last_ax) do
        nil -> true
        src_ax -> SymDim.static_eq?(Enum.at(cs_dims, src_ax), 1)
      end

    {base_expr, last_unit?}
  end

  defp emit_cpu_rope(st, all_nodes) do
    rows_e = BufferPlan.to_mojo_int(st.rows)
    half_e = BufferPlan.to_mojo_int(st.half)
    t = st.type

    {cos_base_e, cos_last_unit?} =
      cpu_rope_cs_index_spec(st.outer_dims, st.cos_shape, st.cos_axes, "_r")

    {sin_base_e, sin_last_unit?} =
      cpu_rope_cs_index_spec(st.outer_dims, st.sin_shape, st.sin_axes, "_r")

    row_body =
      if st.mode == :half_split do
        c1_v =
          if cos_last_unit?,
            do:
              "SIMD[DType.float32, _W_#{st.id}](#{cpu_f32_load_scalar("b_#{st.cos}", "_cbase", t)})",
            else: cpu_f32_load_vec("b_#{st.cos}", "_cbase + _c", "_W_#{st.id}", t)

        s1_v =
          if sin_last_unit?,
            do:
              "SIMD[DType.float32, _W_#{st.id}](#{cpu_f32_load_scalar("b_#{st.sin}", "_sbase", t)})",
            else: cpu_f32_load_vec("b_#{st.sin}", "_sbase + _c", "_W_#{st.id}", t)

        c2_v =
          if st.cs_full? and not cos_last_unit?,
            do: cpu_f32_load_vec("b_#{st.cos}", "_cbase + _half_#{st.id} + _c", "_W_#{st.id}", t),
            else: "_c1"

        s2_v =
          if st.cs_full? and not sin_last_unit?,
            do: cpu_f32_load_vec("b_#{st.sin}", "_sbase + _half_#{st.id} + _c", "_W_#{st.id}", t),
            else: "_s1"

        c1_s =
          if cos_last_unit?,
            do: cpu_f32_load_scalar("b_#{st.cos}", "_cbase", t),
            else: cpu_f32_load_scalar("b_#{st.cos}", "_cbase + _c", t)

        s1_s =
          if sin_last_unit?,
            do: cpu_f32_load_scalar("b_#{st.sin}", "_sbase", t),
            else: cpu_f32_load_scalar("b_#{st.sin}", "_sbase + _c", t)

        c2_s =
          if st.cs_full? and not cos_last_unit?,
            do: cpu_f32_load_scalar("b_#{st.cos}", "_cbase + _half_#{st.id} + _c", t),
            else: "_c1"

        s2_s =
          if st.cs_full? and not sin_last_unit?,
            do: cpu_f32_load_scalar("b_#{st.sin}", "_sbase + _half_#{st.id} + _c", t),
            else: "_s1"

        """
                var _xbase = _r * (_half_#{st.id} * 2)
                var _cbase = #{cos_base_e}
                var _sbase = #{sin_base_e}
                var _c = 0
                while _c + _W_#{st.id} <= _half_#{st.id}:
                    var _x1 = #{cpu_f32_load_vec("b_#{st.input}", "_xbase + _c", "_W_#{st.id}", t)}
                    var _x2 = #{cpu_f32_load_vec("b_#{st.input}", "_xbase + _half_#{st.id} + _c", "_W_#{st.id}", t)}
                    var _c1 = #{c1_v}
                    var _s1 = #{s1_v}
                    var _c2 = #{c2_v}
                    var _s2 = #{s2_v}
                    b_#{st.out_node}.unsafe_store[width=_W_#{st.id}](_xbase + _c, #{cpu_f32_to_out("_x1 * _c1 - _x2 * _s1", t)})
                    b_#{st.out_node}.unsafe_store[width=_W_#{st.id}](_xbase + _half_#{st.id} + _c, #{cpu_f32_to_out("_x2 * _c2 + _x1 * _s2", t)})
                    _c += _W_#{st.id}
                while _c < _half_#{st.id}:
                    var _x1 = #{cpu_f32_load_scalar("b_#{st.input}", "_xbase + _c", t)}
                    var _x2 = #{cpu_f32_load_scalar("b_#{st.input}", "_xbase + _half_#{st.id} + _c", t)}
                    var _c1 = #{c1_s}
                    var _s1 = #{s1_s}
                    var _c2 = #{c2_s}
                    var _s2 = #{s2_s}
                    b_#{st.out_node}[unsafe_offset=_xbase + _c] = #{cpu_f32_to_out("_x1 * _c1 - _x2 * _s1", t)}
                    b_#{st.out_node}[unsafe_offset=_xbase + _half_#{st.id} + _c] = #{cpu_f32_to_out("_x2 * _c2 + _x1 * _s2", t)}
                    _c += 1
        """
        |> String.trim_trailing()
      else
        c1_s =
          if cos_last_unit?,
            do: cpu_f32_load_scalar("b_#{st.cos}", "_cbase", t),
            else: cpu_f32_load_scalar("b_#{st.cos}", "_cbase + _c", t)

        s1_s =
          if sin_last_unit?,
            do: cpu_f32_load_scalar("b_#{st.sin}", "_sbase", t),
            else: cpu_f32_load_scalar("b_#{st.sin}", "_sbase + _c", t)

        """
                var _xbase = _r * (_half_#{st.id} * 2)
                var _cbase = #{cos_base_e}
                var _sbase = #{sin_base_e}
                var _c = 0
                while _c < _half_#{st.id}:
                    var _x1 = #{cpu_f32_load_scalar("b_#{st.input}", "_xbase + _c * 2", t)}
                    var _x2 = #{cpu_f32_load_scalar("b_#{st.input}", "_xbase + _c * 2 + 1", t)}
                    var _c1 = #{c1_s}
                    var _s1 = #{s1_s}
                    b_#{st.out_node}[unsafe_offset=_xbase + _c * 2] = #{cpu_f32_to_out("_x1 * _c1 - _x2 * _s1", t)}
                    b_#{st.out_node}[unsafe_offset=_xbase + _c * 2 + 1] = #{cpu_f32_to_out("_x2 * _c1 + _x1 * _s1", t)}
                    _c += 1
        """
        |> String.trim_trailing()
      end

    w_decl =
      if st.mode == :half_split do
        "comptime _W_#{st.id} = simd_width_of[DType.float32]()\n"
      else
        ""
      end

    if SymDim.static_int?(st.rows) and st.rows < 64 do
      w_decl_in = if w_decl != "", do: "        " <> w_decl, else: ""

      """
          # stage #{st.id}: fused CPU RoPE (#{st.mode})
          var _rows_#{st.id} = #{rows_e}
          var _half_#{st.id} = #{half_e}
          if _rows_#{st.id} > 0 and _half_#{st.id} > 0:
      #{w_decl_in}        for _r in range(_rows_#{st.id}):
      #{indent_cpu_lines(row_body, "    ")}
      """
      |> String.trim_trailing()
    else
      rope_clean =
        row_body
        |> String.split("\n")
        |> Enum.map_join("\n", fn line ->
          "    " <> String.replace_prefix(line, "        ", "")
        end)

      rope_par_body =
        """
        #{w_decl}for _r in range(_rs, _re):
        #{rope_clean}
        """
        |> String.trim_trailing()

      rope_par_block =
        emit_inline_par_dispatch(
          "rp_#{st.id}",
          all_nodes,
          [{"_half_#{st.id}", :int}],
          rope_par_body,
          "_rows_#{st.id}",
          "max(8, _rows_#{st.id} // (_nw_rp_#{st.id} * 8))",
          "min(_dfm_nw, max(1, _rows_#{st.id} // 8))",
          "_rows_#{st.id} >= 64",
          "        "
        )

      """
          # stage #{st.id}: fused CPU RoPE (#{st.mode})
          var _rows_#{st.id} = #{rows_e}
          var _half_#{st.id} = #{half_e}
          if _rows_#{st.id} > 0 and _half_#{st.id} > 0:
      #{rope_par_block}
      """
      |> String.trim_trailing()
    end
  end

  defp emit_cpu_split_elem(st, all_nodes) do
    dst_last_e = BufferPlan.to_mojo_int(st.dst_last)
    src_last_e = BufferPlan.to_mojo_int(st.src_last)

    rows =
      st.shape
      |> Tuple.to_list()
      |> List.delete_at(tuple_size(st.shape) - 1)
      |> Enum.reduce(1, &SymDim.mul(&2, &1))

    rows_e = BufferPlan.to_mojo_int(rows)
    out_nodes = Map.get(st, :out_nodes, [st.out_node])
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
      |> Enum.sort()

    emit_body = fn width, indent ->
      ext_loads =
        Enum.map(direct_ext, fn eid ->
          case Map.fetch(st.slice_inputs, eid) do
            {:ok, off} ->
              off_e =
                if SymDim.static_eq?(off, 0),
                  do: "_sbase + _c",
                  else: "_sbase + #{BufferPlan.to_mojo_int(off)} + _c"

              if width do
                "#{indent}var v_#{eid} = b_#{st.src}.unsafe_load[width=#{width}](#{off_e})"
              else
                "#{indent}var v_#{eid} = b_#{st.src}[unsafe_offset=#{off_e}]"
              end

            :error ->
              node = Map.fetch!(all_nodes, eid)

              expr =
                cond do
                  width != nil and SymDim.static_eq?(Types.shape_size(node.shape), 1) ->
                    "SIMD[#{Types.mojo_dtype(node.type)}, #{width}](b_#{eid}[unsafe_offset=0])"

                  width != nil ->
                    "b_#{eid}.unsafe_load[width=#{width}](idx)"

                  SymDim.static_eq?(Types.shape_size(node.shape), 1) ->
                    "b_#{eid}[unsafe_offset=0]"

                  true ->
                    "b_#{eid}[unsafe_offset=idx]"
                end

              "#{indent}var v_#{eid} = #{expr}"
          end
        end)

      node_stmts =
        Enum.map(st.nodes, fn node ->
          expr = Ops.emit_node_expr(node, all_nodes, width, "idx", ref_fn, buf_fn)
          "#{indent}var v_#{node.id} = #{expr}"
        end)

      stores =
        Enum.map(out_nodes, fn oid ->
          if width do
            "#{indent}b_#{oid}.unsafe_store[width=#{width}](idx, v_#{oid})"
          else
            "#{indent}b_#{oid}[unsafe_offset=idx] = v_#{oid}"
          end
        end)

      Enum.join(ext_loads ++ node_stmts ++ stores, "\n")
    end

    inner_row =
      if st.simd? do
        simd_dtype = Types.mojo_dtype(Types.compute_type(st.type))
        stmts = emit_body.("width", "        ")

        """
        comptime nelts_#{st.id} = simd_width_of[#{simd_dtype}]()
        for _r in range(_rs, _re):
            var _sbase = _r * _src_last_#{st.id}
            var _dbase = _r * _dst_last_#{st.id}
            def _sp_row_#{st.id}[width: Int](_c: Int) {imm}:
                var idx = _dbase + _c
        #{stmts}
            vectorize[nelts_#{st.id}](_dst_last_#{st.id}, _sp_row_#{st.id})
        """
        |> String.trim_trailing()
      else
        stmts = emit_body.(nil, "        ")

        """
        for _r in range(_rs, _re):
            var _sbase = _r * _src_last_#{st.id}
            var _dbase = _r * _dst_last_#{st.id}
            for _c in range(_dst_last_#{st.id}):
                var idx = _dbase + _c
        #{stmts}
        """
        |> String.trim_trailing()
      end

    if SymDim.static_int?(rows) and rows < 32 do
      inline_row =
        inner_row
        |> String.replace("for _r in range(_rs, _re):", "for _r in range(_rows_#{st.id}):")

      """
          # stage #{st.id}: fused CPU split-slice elementwise (simd=#{st.simd?})
          var _rows_#{st.id} = #{rows_e}
          var _dst_last_#{st.id} = #{dst_last_e}
          var _src_last_#{st.id} = #{src_last_e}
          if _rows_#{st.id} > 0 and _dst_last_#{st.id} > 0:
      #{indent_cpu_lines(inline_row, "        ")}
      """
      |> String.trim_trailing()
    else
      sp_par_block =
        emit_inline_par_dispatch(
          "sp_#{st.id}",
          all_nodes,
          [{"_dst_last_#{st.id}", :int}, {"_src_last_#{st.id}", :int}],
          inner_row,
          "_rows_#{st.id}",
          "max(4, _rows_#{st.id} // (_nw_sp_#{st.id} * 8))",
          "min(_dfm_nw, max(1, _rows_#{st.id} // 4))",
          "_rows_#{st.id} >= 32",
          "        "
        )

      """
          # stage #{st.id}: fused CPU split-slice elementwise (simd=#{st.simd?})
          var _rows_#{st.id} = #{rows_e}
          var _dst_last_#{st.id} = #{dst_last_e}
          var _src_last_#{st.id} = #{src_last_e}
          if _rows_#{st.id} > 0 and _dst_last_#{st.id} > 0:
      #{sp_par_block}
      """
      |> String.trim_trailing()
    end
  end

  defp emit_cpu_softmax(st, all_nodes) do
    rows_e = BufferPlan.to_mojo_int(st.rows)
    cols_e = BufferPlan.to_mojo_int(st.cols)
    in_shape = Map.get(st, :in_shape, st.out_shape)
    in_t = Map.get(st, :input_type, st.type)
    t = st.type
    is_bias? = st.mask != nil and st.mask_fill in [:bias_binary, :bias_general]
    mask_type = Map.get(st, :mask_type) || if(is_bias?, do: in_t, else: {:u, 8})

    mask_base_line =
      if st.mask do
        case Map.get(st, :mask_mode) do
          :full ->
            "        var _mbase = _base"

          :col ->
            "        var _mbase = 0"

          :batch_col ->
            b = elem(in_shape, 0)
            {:ok, per_batch} = SymDim.div_exact(st.rows, b)
            "        var _mbase = (_r // #{BufferPlan.to_mojo_int(per_batch)}) * _cols_#{st.id}"

          :batch_seq_col ->
            b = elem(in_shape, 0)
            seq_rows = elem(in_shape, tuple_size(in_shape) - 2)
            {:ok, per_batch} = SymDim.div_exact(st.rows, b)

            "        var _mbase = ((_r // #{BufferPlan.to_mojo_int(per_batch)}) * #{BufferPlan.to_mojo_int(seq_rows)} + (_r % #{BufferPlan.to_mojo_int(seq_rows)})) * _cols_#{st.id}"

          :head_seq_col ->
            b = elem(in_shape, 0)
            {:ok, per_batch} = SymDim.div_exact(st.rows, b)
            "        var _mbase = (_r % #{BufferPlan.to_mojo_int(per_batch)}) * _cols_#{st.id}"

          _ ->
            if st.mask_shape == in_shape do
              "        var _mbase = _base"
            else
              seq_rows = elem(in_shape, tuple_size(in_shape) - 2)
              "        var _mbase = (_r % #{BufferPlan.to_mojo_int(seq_rows)}) * _cols_#{st.id}"
            end
        end
      else
        nil
      end

    mask_additive? = Map.get(st, :mask_additive?, false)

    load_vec = fn off_expr ->
      loaded = cpu_f32_load_vec("b_#{st.input}", "_base + #{off_expr}", "_W_#{st.id}", in_t)

      raw =
        if st.scale do
          "(#{loaded} * #{Types.format_literal(st.scale, {:f, 32})})"
        else
          loaded
        end

      cond do
        is_bias? ->
          "(#{raw} + #{cpu_f32_load_vec("b_#{st.mask}", "_mbase + #{off_expr}", "_W_#{st.id}", mask_type)})"

        st.mask != nil and mask_additive? ->
          fill = Types.format_simd_literal(st.mask_fill, {:f, 32}, "_W_#{st.id}")

          "(#{raw} + b_#{st.mask}.unsafe_load[width=_W_#{st.id}](_mbase + #{off_expr}).ne(UInt8(0)).select(SIMD[DType.float32, _W_#{st.id}](0.0), #{fill}))"

        st.mask != nil ->
          fill = Types.format_simd_literal(st.mask_fill, {:f, 32}, "_W_#{st.id}")

          "b_#{st.mask}.unsafe_load[width=_W_#{st.id}](_mbase + #{off_expr}).ne(UInt8(0)).select(#{raw}, #{fill})"

        true ->
          raw
      end
    end

    load_scalar = fn off_expr ->
      loaded = cpu_f32_load_scalar("b_#{st.input}", "_base + #{off_expr}", in_t)

      raw =
        if st.scale do
          "(#{loaded} * #{Types.format_literal(st.scale, {:f, 32})})"
        else
          loaded
        end

      cond do
        is_bias? ->
          "(#{raw} + #{cpu_f32_load_scalar("b_#{st.mask}", "_mbase + #{off_expr}", mask_type)})"

        st.mask != nil and mask_additive? ->
          fill = Types.format_literal(st.mask_fill, {:f, 32})

          "(#{raw} + (Float32(0.0) if b_#{st.mask}[unsafe_offset=_mbase + #{off_expr}] != UInt8(0) else #{fill}))"

        st.mask != nil ->
          fill = Types.format_literal(st.mask_fill, {:f, 32})
          "(#{raw} if b_#{st.mask}[unsafe_offset=_mbase + #{off_expr}] != UInt8(0) else #{fill})"

        true ->
          raw
      end
    end

    row_lines =
      [
        "        var _base = _r * _cols_#{st.id}",
        mask_base_line,
        "        var _mx_v = SIMD[DType.float32, _W_#{st.id}](Float32(-1.0) / Float32(0.0))",
        "        var _nan_v = SIMD[DType.bool, _W_#{st.id}](fill=False)",
        "        var _has_nan = False",
        "        var _c = 0",
        "        while _c + _W_#{st.id} <= _cols_#{st.id}:",
        "            var _lv = #{load_vec.("_c")}",
        "            _nan_v = _nan_v | _lv.ne(_lv)",
        "            _mx_v = max(_mx_v, _lv)",
        "            _c += _W_#{st.id}",
        "        var _mx = _mx_v.reduce_max()",
        "        while _c < _cols_#{st.id}:",
        "            var _lv = #{load_scalar.("_c")}",
        "            if _lv != _lv:",
        "                _has_nan = True",
        "            _mx = max(_mx, _lv)",
        "            _c += 1",
        "        if _has_nan or _nan_v.reduce_or() or (_mx - _mx) != Float32(0.0):",
        "            var _nan_out = #{Types.format_literal(:nan, t)}",
        "            for _ni in range(_cols_#{st.id}):",
        "                b_#{st.out_node}[unsafe_offset=_base + _ni] = _nan_out",
        "            continue",
        "        var _s_v = SIMD[DType.float32, _W_#{st.id}](0.0)",
        "        _c = 0",
        "        while _c + _W_#{st.id} <= _cols_#{st.id}:",
        "            var _e = exp2((#{load_vec.("_c")} - _mx) * _LOG2E_#{st.id})",
        "            _s_v += _e",
        "            b_#{st.out_node}.unsafe_store[width=_W_#{st.id}](_base + _c, #{cpu_f32_to_out("_e", t)})",
        "            _c += _W_#{st.id}",
        "        var _s = _s_v.reduce_add()",
        "        while _c < _cols_#{st.id}:",
        "            var _e = exp2((#{load_scalar.("_c")} - _mx) * _LOG2E_#{st.id})",
        "            _s += _e",
        "            b_#{st.out_node}[unsafe_offset=_base + _c] = #{cpu_f32_to_out("_e", t)}",
        "            _c += 1",
        "        var _inv = Float32(1.0) / _s",
        "        _c = 0",
        "        while _c + _W_#{st.id} <= _cols_#{st.id}:",
        "            var _e = #{cpu_f32_load_vec("b_#{st.out_node}", "_base + _c", "_W_#{st.id}", t)}",
        "            b_#{st.out_node}.unsafe_store[width=_W_#{st.id}](_base + _c, #{cpu_f32_to_out("_e * _inv", t)})",
        "            _c += _W_#{st.id}",
        "        while _c < _cols_#{st.id}:",
        "            var _e = #{cpu_f32_load_scalar("b_#{st.out_node}", "_base + _c", t)}",
        "            b_#{st.out_node}[unsafe_offset=_base + _c] = #{cpu_f32_to_out("_e * _inv", t)}",
        "            _c += 1"
      ]
      |> Enum.reject(&is_nil/1)
      |> Enum.join("\n")

    if SymDim.static_int?(st.rows) and st.rows < 32 do
      """
          # stage #{st.id}: fused CPU Softmax
          var _rows_#{st.id} = #{rows_e}
          var _cols_#{st.id} = #{cols_e}
          if _rows_#{st.id} > 0 and _cols_#{st.id} > 0:
              comptime _W_#{st.id} = simd_width_of[DType.float32]() * 2
              comptime _LOG2E_#{st.id} = Float32(1.4426950408889634)
              for _r in range(_rows_#{st.id}):
      #{indent_cpu_lines(row_lines, "    ")}
      """
      |> String.trim_trailing()
    else
      sm_clean =
        row_lines
        |> String.split("\n")
        |> Enum.map_join("\n", fn line ->
          "    " <> String.replace_prefix(line, "        ", "")
        end)

      sm_par_body =
        """
        comptime _W_#{st.id} = simd_width_of[DType.float32]() * 2
        comptime _LOG2E_#{st.id} = Float32(1.4426950408889634)
        for _r in range(_rs, _re):
        #{sm_clean}
        """
        |> String.trim_trailing()

      sm_par_block =
        emit_inline_par_dispatch(
          "sm_#{st.id}",
          all_nodes,
          [{"_cols_#{st.id}", :int}],
          sm_par_body,
          "_rows_#{st.id}",
          "max(4, _rows_#{st.id} // (_nw_sm_#{st.id} * 8))",
          "min(_dfm_nw, max(1, _rows_#{st.id} // 4))",
          "_rows_#{st.id} >= 32",
          "        "
        )

      """
          # stage #{st.id}: fused CPU Softmax
          var _rows_#{st.id} = #{rows_e}
          var _cols_#{st.id} = #{cols_e}
          if _rows_#{st.id} > 0 and _cols_#{st.id} > 0:
      #{sm_par_block}
      """
      |> String.trim_trailing()
    end
  end

  defp cpu_fa_bias_strides(mask_mode, h_q, s_q, s_kv) do
    sq_skv = SymDim.mul(s_q, s_kv)

    case mask_mode do
      :full -> {SymDim.mul(h_q, sq_skv), sq_skv, s_kv}
      :col -> {0, 0, 0}
      :head_col -> {0, s_kv, 0}
      :seq_col -> {0, 0, s_kv}
      :batch_col -> {s_kv, 0, 0}
      :batch_seq_col -> {sq_skv, 0, s_kv}
      :head_seq_col -> {0, sq_skv, s_kv}
      _ -> {SymDim.mul(h_q, sq_skv), sq_skv, s_kv}
    end
  end

  defp emit_cpu_flash_attention(st) do
    dt = Types.mojo_dtype(st.type)
    scale_lit = Types.format_literal(st.scale, {:f, 32})
    b_e = BufferPlan.to_mojo_int(Map.get(st, :batch, 1))
    hq_e = BufferPlan.to_mojo_int(st.heads)
    hkv_e = BufferPlan.to_mojo_int(Map.get(st, :kv_heads, st.heads))
    s_q = st.seq
    s_kv = Map.get(st, :kv_seq, s_q)
    sq_e = BufferPlan.to_mojo_int(s_q)
    skv_e = BufferPlan.to_mojo_int(s_kv)
    d_e = BufferPlan.to_mojo_int(st.head_dim)
    q_bshd_str = if st.q_layout in [:shd, :bshd], do: "True", else: "False"
    k_bshd_str = if st.k_layout in [:shd, :bshd], do: "True", else: "False"
    v_bshd_str = if st.v_layout in [:shd, :bshd], do: "True", else: "False"
    o_bshd_str = if st.o_layout in [:shd, :bshd], do: "True", else: "False"
    k_tr_str = if st.k_layout in [:hds, :bhds], do: "True", else: "False"
    causal_str = if st.mask_kind == :causal, do: "True", else: "False"
    has_mask? = st.mask_kind == :kv_mask and not is_nil(Map.get(st, :mask))
    has_bias? = st.mask_kind == :bias_mask and not is_nil(Map.get(st, :mask))
    has_mask_str = if has_mask?, do: "True", else: "False"
    has_bias_str = if has_bias?, do: "True", else: "False"
    bias_type = if has_bias?, do: Map.get(st, :mask_type) || st.type, else: {:f, 32}
    bias_dt_str = Types.mojo_dtype(bias_type)
    bias_sc = Types.mojo_scalar(bias_type)

    mask_batched_str =
      if has_mask? and Map.get(st, :mask_batched?, false), do: "True", else: "False"

    mask_arg =
      if has_mask?,
        do: "b_#{st.mask}",
        else: "Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(b_#{st.q}))"

    bias_arg =
      if has_bias?,
        do: "b_#{st.mask}",
        else: "Pointer[#{bias_sc}, MutAnyOrigin](unsafe_from_address=Int(b_#{st.q}))"

    {mb_s, mh_s, mq_s} =
      if has_bias? do
        {sb, sh, sqs} = cpu_fa_bias_strides(Map.get(st, :mask_mode, :full), st.heads, s_q, s_kv)
        {BufferPlan.to_mojo_int(sb), BufferPlan.to_mojo_int(sh), BufferPlan.to_mojo_int(sqs)}
      else
        {"0", "0", "0"}
      end

    """
        # stage #{st.id}: fused CPU FlashAttention (q=#{st.q_layout}, k=#{st.k_layout}, v=#{st.v_layout}, o=#{st.o_layout}, mask=#{st.mask_kind})
        if _dfm_cpu_flash_attention[#{dt}, #{q_bshd_str}, #{k_bshd_str}, #{v_bshd_str}, #{o_bshd_str}, #{k_tr_str}, #{causal_str}, #{has_mask_str}, #{mask_batched_str}, #{has_bias_str}, #{bias_dt_str}](b_#{st.q}, b_#{st.k}, b_#{st.v}, #{mask_arg}, #{bias_arg}, b_#{st.out_node}, #{b_e}, #{hq_e}, #{hkv_e}, #{sq_e}, #{skv_e}, #{d_e}, #{scale_lit}, #{mb_s}, #{mh_s}, #{mq_s}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx) != 0:
            return -1
    """
    |> String.trim_trailing()
  end

  defp emit_cpu_flash_attention_helper do
    """
    def _dfm_cpu_flash_attention[
        DT: DType,
        Q_BSHD: Bool,
        K_BSHD: Bool,
        V_BSHD: Bool,
        O_BSHD: Bool,
        K_TR: Bool,
        CAUSAL: Bool,
        HAS_MASK: Bool,
        MASK_BATCHED: Bool,
        HAS_BIAS: Bool = False,
        BIAS_DT: DType = DType.float32,
    ](
        q_ptr: Pointer[Scalar[DT], MutAnyOrigin],
        k_ptr: Pointer[Scalar[DT], MutAnyOrigin],
        v_ptr: Pointer[Scalar[DT], MutAnyOrigin],
        mask_ptr: Pointer[UInt8, MutAnyOrigin],
        bias_ptr: Pointer[Scalar[BIAS_DT], MutAnyOrigin],
        out_ptr: Pointer[Scalar[DT], MutAnyOrigin],
        b_sz: Int,
        h_q: Int,
        h_kv: Int,
        s_q: Int,
        s_kv: Int,
        d_dim: Int,
        scale: Float32,
        mb_s: Int,
        mh_s: Int,
        mq_s: Int,
        nw: Int,
        par_fn: Int,
        par_ctx: Int,
    ) -> c_int:
        var total_rows = b_sz * h_q * s_q
        if total_rows <= 0 or d_dim <= 0:
            return 0
        if s_kv <= 0:
            var total_out = total_rows * d_dim
            for idx in range(total_out):
                out_ptr[unsafe_offset=idx] = Scalar[DT](0)
            return 0

        var err_flag = stack_allocation[1, Atomic[Int64]]()
        err_flag.unsafe_write(Atomic[Int64](0))
        var args = stack_allocation[17, Int64]()
        args[unsafe_offset=0] = Int64(Int(q_ptr))
        args[unsafe_offset=1] = Int64(Int(k_ptr))
        args[unsafe_offset=2] = Int64(Int(v_ptr))
        args[unsafe_offset=3] = Int64(Int(mask_ptr))
        args[unsafe_offset=4] = Int64(Int(out_ptr))
        args[unsafe_offset=5] = Int64(h_q)
        args[unsafe_offset=6] = Int64(h_kv)
        args[unsafe_offset=7] = Int64(s_q)
        args[unsafe_offset=8] = Int64(s_kv)
        args[unsafe_offset=9] = Int64(d_dim)
        var sc_bits = Float32(scale)
        args[unsafe_offset=10] = Int64(Pointer(to=sc_bits).unsafe_bitcast[Int32]()[])
        args[unsafe_offset=11] = Int64(h_q // max(1, h_kv))
        args[unsafe_offset=12] = Int64(Int(err_flag))
        args[unsafe_offset=13] = Int64(Int(bias_ptr))
        args[unsafe_offset=14] = Int64(mb_s)
        args[unsafe_offset=15] = Int64(mh_s)
        args[unsafe_offset=16] = Int64(mq_s)
        var args_p = Pointer[Int64, MutAnyOrigin](unsafe_from_address=Int(args))

        def _fa_worker(rs64: Int64, re64: Int64, a: Pointer[Int64, MutAnyOrigin]):
            comptime W = 8
            comptime LOG2E = Float32(1.4426950408889634)
            var qp = Pointer[Scalar[DT], MutAnyOrigin](unsafe_from_address=Int(a[unsafe_offset=0]))
            var kp = Pointer[Scalar[DT], MutAnyOrigin](unsafe_from_address=Int(a[unsafe_offset=1]))
            var vp = Pointer[Scalar[DT], MutAnyOrigin](unsafe_from_address=Int(a[unsafe_offset=2]))
            var mp = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(a[unsafe_offset=3]))
            var op = Pointer[Scalar[DT], MutAnyOrigin](unsafe_from_address=Int(a[unsafe_offset=4]))
            var l_hq = Int(a[unsafe_offset=5])
            var l_hkv = Int(a[unsafe_offset=6])
            var l_sq = Int(a[unsafe_offset=7])
            var l_skv = Int(a[unsafe_offset=8])
            var l_d = Int(a[unsafe_offset=9])
            var sc_i32 = Int32(a[unsafe_offset=10])
            var l_scale = Pointer(to=sc_i32).unsafe_bitcast[Float32]()[]
            var l_group = Int(a[unsafe_offset=11])
            var err_p = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=Int(a[unsafe_offset=12]))
            var bp = Pointer[Scalar[BIAS_DT], MutAnyOrigin](unsafe_from_address=Int(a[unsafe_offset=13]))
            var l_mbs = Int(a[unsafe_offset=14])
            var l_mhs = Int(a[unsafe_offset=15])
            var l_mqs = Int(a[unsafe_offset=16])

            var q_stk = stack_allocation[256, Float32]()
            var o_stk = stack_allocation[256, Float32]()
            var heap_qo = _DfmCpuBuf[Float32]()
            var q_buf = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(q_stk))
            var o_buf = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(o_stk))
            if l_d > 256:
                heap_qo = _DfmCpuBuf[Float32](l_d * 2, True)
                if heap_qo.addr == 0:
                    err_p[].store(Int64(1))
                    return
                q_buf = Pointer[Float32, MutAnyOrigin](unsafe_from_address=heap_qo.addr)
                o_buf = Pointer[Float32, MutAnyOrigin](unsafe_from_address=heap_qo.addr + l_d * 4)

            for row_id in range(Int(rs64), Int(re64)):
                var bi = row_id // (l_hq * l_sq)
                var rem = row_id % (l_hq * l_sq)
                var hi = rem // l_sq
                var qi = rem % l_sq
                var kv_hi = hi // l_group

                var q_off: Int
                comptime if Q_BSHD:
                    q_off = ((bi * l_sq + qi) * l_hq + hi) * l_d
                else:
                    q_off = ((bi * l_hq + hi) * l_sq + qi) * l_d

                var o_off: Int
                comptime if O_BSHD:
                    o_off = ((bi * l_sq + qi) * l_hq + hi) * l_d
                else:
                    o_off = ((bi * l_hq + hi) * l_sq + qi) * l_d

                # Pre-load & scale Q row into L1 Float32 buffer and zero output accumulator
                var j = 0
                while j + W <= l_d:
                    q_buf.unsafe_store[width=W](j, qp.unsafe_load[width=W](q_off + j).cast[DType.float32]() * l_scale)
                    o_buf.unsafe_store[width=W](j, SIMD[DType.float32, W](0.0))
                    j += W
                while j < l_d:
                    q_buf[unsafe_offset=j] = Float32(qp[unsafe_offset=q_off + j]) * l_scale
                    o_buf[unsafe_offset=j] = Float32(0.0)
                    j += 1

                var kv_end = l_skv
                comptime if CAUSAL:
                    var lim = qi + (l_skv - l_sq) + 1
                    if lim < kv_end:
                        kv_end = lim

                var has_valid = False
                var has_nan = False
                var nan_val = Float32(0.0)
                var m_val = Float32(0.0)
                var l_sum = Float32(0.0)
                var mask_base = bi * l_skv if MASK_BATCHED else 0
                var bias_base = bi * l_mbs + hi * l_mhs + qi * l_mqs
                var bh_kv_base = (bi * l_hkv + kv_hi) * l_skv * l_d

                for ki in range(kv_end):
                    comptime if HAS_MASK:
                        if mp[unsafe_offset=mask_base + ki] == 0:
                            continue

                    var k_off: Int
                    comptime if K_BSHD:
                        k_off = ((bi * l_skv + ki) * l_hkv + kv_hi) * l_d
                    else:
                        k_off = bh_kv_base + ki * l_d

                    var v_off: Int
                    comptime if V_BSHD:
                        v_off = ((bi * l_skv + ki) * l_hkv + kv_hi) * l_d
                    else:
                        v_off = bh_kv_base + ki * l_d

                    var score = Float32(0.0)
                    comptime if K_TR and not K_BSHD:
                        var k_head_base = bh_kv_base + ki
                        for dj in range(l_d):
                            score += q_buf[unsafe_offset=dj] * Float32(kp[unsafe_offset=k_head_base + dj * l_skv])
                    else:
                        var dv = SIMD[DType.float32, W](0.0)
                        var dj = 0
                        while dj + W <= l_d:
                            dv += q_buf.unsafe_load[width=W](dj) * kp.unsafe_load[width=W](k_off + dj).cast[DType.float32]()
                            dj += W
                        score = dv.reduce_add()
                        while dj < l_d:
                            score += q_buf[unsafe_offset=dj] * Float32(kp[unsafe_offset=k_off + dj])
                            dj += 1

                    comptime if HAS_BIAS:
                        score += Float32(bp[unsafe_offset=bias_base + ki])

                    if score == Float32(-1.0) / Float32(0.0):
                        continue

                    if (score - score) != Float32(0.0):
                        has_nan = True
                        nan_val = Float32(0.0) / Float32(0.0)
                        break

                    var m_new: Float32
                    var alpha: Float32
                    var p_w: Float32
                    if not has_valid:
                        m_new = score
                        alpha = Float32(0.0)
                        p_w = Float32(1.0)
                        has_valid = True
                    else:
                        m_new = score if score > m_val else m_val
                        alpha = exp2((m_val - m_new) * LOG2E)
                        p_w = exp2((score - m_new) * LOG2E)
                    l_sum = l_sum * alpha + p_w
                    m_val = m_new

                    var vj = 0
                    while vj + W <= l_d:
                        var ov = o_buf.unsafe_load[width=W](vj) * alpha + vp.unsafe_load[width=W](v_off + vj).cast[DType.float32]() * p_w
                        o_buf.unsafe_store[width=W](vj, ov)
                        vj += W
                    while vj < l_d:
                        o_buf[unsafe_offset=vj] = o_buf[unsafe_offset=vj] * alpha + Float32(vp[unsafe_offset=v_off + vj]) * p_w
                        vj += 1

                if has_nan or not has_valid:
                    var nan_dt = Scalar[DT](nan_val if has_nan else (Float32(0.0) / Float32(0.0)))
                    for oj in range(l_d):
                        op[unsafe_offset=o_off + oj] = nan_dt
                else:
                    var inv_l = Float32(1.0) / l_sum
                    var oj = 0
                    while oj + W <= l_d:
                        op.unsafe_store[width=W](o_off + oj, (o_buf.unsafe_load[width=W](oj) * inv_l).cast[DT]())
                        oj += W
                    while oj < l_d:
                        op[unsafe_offset=o_off + oj] = Scalar[DT](o_buf[unsafe_offset=oj] * inv_l)
                        oj += 1

            _ = heap_qo^

        if total_rows >= 2 and total_rows * s_kv * d_dim >= 32768 and nw > 1:
            var chunk = max(1, total_rows // (nw * 4))
            _dfm_cpu_par_range(par_fn, par_ctx, total_rows, chunk, min(nw, total_rows), _fa_worker, args_p)
        else:
            _fa_worker(0, Int64(total_rows), args_p)
        if err_flag[].load() != 0:
            return -1
        return 0
    """
    |> String.trim_trailing()
  end

  defp indent_cpu_lines(block, prefix) do
    block
    |> String.split("\n")
    |> Enum.map_join("\n", fn
      "" -> ""
      line -> prefix <> line
    end)
  end

  defp emit_cpu_f16_cast_helpers do
    """
    def _dfm_cpu_cast_pair_to_f32[dt: DType](
        src_a: Pointer[Scalar[dt], MutAnyOrigin],
        dst_a: Pointer[Float32, MutAnyOrigin],
        na: Int,
        src_b: Pointer[Scalar[dt], MutAnyOrigin],
        dst_b: Pointer[Float32, MutAnyOrigin],
        nb: Int,
        max_nw: Int,
        par_fn: Int,
        par_ctx: Int,
    ):
        comptime W = simd_width_of[DType.float32]() * 2
        var total = na + nb
        var nw = min(max(1, max_nw), max(1, total // 8192))
        if nw > 1:
            var raw_csz = max(4096, total // (nw * 8))
            var csz = ((raw_csz + W - 1) // W) * W
            var args = stack_allocation[6, Int64]()
            args[unsafe_offset=0] = Int64(Int(src_a))
            args[unsafe_offset=1] = Int64(Int(dst_a))
            args[unsafe_offset=2] = Int64(na)
            args[unsafe_offset=3] = Int64(Int(src_b))
            args[unsafe_offset=4] = Int64(Int(dst_b))
            args[unsafe_offset=5] = Int64(nb)
            var args_p = Pointer[Int64, MutAnyOrigin](unsafe_from_address=Int(args))
            def worker(s64: Int64, e64: Int64, a: Pointer[Int64, MutAnyOrigin]):
                var sa = Pointer[Scalar[dt], MutAnyOrigin](unsafe_from_address=Int(a[unsafe_offset=0]))
                var da = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(a[unsafe_offset=1]))
                var l_na = Int(a[unsafe_offset=2])
                var sb = Pointer[Scalar[dt], MutAnyOrigin](unsafe_from_address=Int(a[unsafe_offset=3]))
                var db = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(a[unsafe_offset=4]))
                var s = Int(s64)
                var e = Int(e64)
                if s < l_na:
                    var ae = min(l_na, e)
                    var i = s
                    while i + W <= ae:
                        da.unsafe_store[width=W](i, sa.unsafe_load[width=W](i).cast[DType.float32]())
                        i += W
                    while i < ae:
                        da[unsafe_offset=i] = sa[unsafe_offset=i].cast[DType.float32]()
                        i += 1
                if e > l_na:
                    var bs = max(0, s - l_na)
                    var be = e - l_na
                    var i = bs
                    while i + W <= be:
                        db.unsafe_store[width=W](i, sb.unsafe_load[width=W](i).cast[DType.float32]())
                        i += W
                    while i < be:
                        db[unsafe_offset=i] = sb[unsafe_offset=i].cast[DType.float32]()
                        i += 1
            _dfm_cpu_par_range(par_fn, par_ctx, total, csz, nw, worker, args_p)
        else:
            var i = 0
            while i + W <= na:
                dst_a.unsafe_store[width=W](i, src_a.unsafe_load[width=W](i).cast[DType.float32]())
                i += W
            while i < na:
                dst_a[unsafe_offset=i] = src_a[unsafe_offset=i].cast[DType.float32]()
                i += 1
            var j = 0
            while j + W <= nb:
                dst_b.unsafe_store[width=W](j, src_b.unsafe_load[width=W](j).cast[DType.float32]())
                j += W
            while j < nb:
                dst_b[unsafe_offset=j] = src_b[unsafe_offset=j].cast[DType.float32]()
                j += 1

    def _dfm_cpu_cast_from_f32[dt: DType](
        src: Pointer[Float32, MutAnyOrigin],
        dst: Pointer[Scalar[dt], MutAnyOrigin],
        n: Int,
        max_nw: Int,
        par_fn: Int,
        par_ctx: Int,
    ):
        comptime W = simd_width_of[DType.float32]() * 2
        var nw = min(max(1, max_nw), max(1, n // 8192))
        if nw > 1:
            var raw_csz = max(4096, n // (nw * 8))
            var csz = ((raw_csz + W - 1) // W) * W
            var args = stack_allocation[2, Int64]()
            args[unsafe_offset=0] = Int64(Int(src))
            args[unsafe_offset=1] = Int64(Int(dst))
            var args_p = Pointer[Int64, MutAnyOrigin](unsafe_from_address=Int(args))
            def worker(s64: Int64, e64: Int64, a: Pointer[Int64, MutAnyOrigin]):
                var sp = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(a[unsafe_offset=0]))
                var dp = Pointer[Scalar[dt], MutAnyOrigin](unsafe_from_address=Int(a[unsafe_offset=1]))
                var i = Int(s64)
                var e = Int(e64)
                while i + W <= e:
                    dp.unsafe_store[width=W](i, sp.unsafe_load[width=W](i).cast[dt]())
                    i += W
                while i < e:
                    dp[unsafe_offset=i] = sp[unsafe_offset=i].cast[dt]()
                    i += 1
            _dfm_cpu_par_range(par_fn, par_ctx, n, csz, nw, worker, args_p)
        else:
            var i = 0
            while i + W <= n:
                dst.unsafe_store[width=W](i, src.unsafe_load[width=W](i).cast[dt]())
                i += W
            while i < n:
                dst[unsafe_offset=i] = src[unsafe_offset=i].cast[dt]()
                i += 1

    def _dfm_cpu_cast_to_f32_serial[dt: DType](
        src: Pointer[Scalar[dt], MutAnyOrigin],
        dst: Pointer[Float32, MutAnyOrigin],
        n: Int,
    ):
        comptime W = simd_width_of[DType.float32]() * 2
        var i = 0
        while i + W <= n:
            dst.unsafe_store[width=W](i, src.unsafe_load[width=W](i).cast[DType.float32]())
            i += W
        while i < n:
            dst[unsafe_offset=i] = src[unsafe_offset=i].cast[DType.float32]()
            i += 1

    def _dfm_cpu_cast_from_f32_serial[dt: DType](
        src: Pointer[Float32, MutAnyOrigin],
        dst: Pointer[Scalar[dt], MutAnyOrigin],
        n: Int,
    ):
        comptime W = simd_width_of[DType.float32]() * 2
        var i = 0
        while i + W <= n:
            dst.unsafe_store[width=W](i, src.unsafe_load[width=W](i).cast[dt]())
            i += W
        while i < n:
            dst[unsafe_offset=i] = src[unsafe_offset=i].cast[dt]()
            i += 1
    """
    |> String.trim_trailing()
  end

  defp emit_cpu_transpose_3d_helper do
    """
    def _dfm_cpu_transpose_3d[dt: DType](
        src: Pointer[Scalar[dt], MutAnyOrigin],
        dst: Pointer[Scalar[dt], MutAnyOrigin],
        b_sz: Int,
        rows: Int,
        cols: Int,
        nw: Int,
        par_fn: Int,
        par_ctx: Int,
    ):
        var mn = rows * cols
        var total_elems = b_sz * mn
        if total_elems <= 0:
            return
        var mt = (rows + 15) // 16
        var nt = (cols + 15) // 16
        var bt = mt * nt
        var tot_tiles = b_sz * bt
        if total_elems >= 16384 and tot_tiles >= 4 and nw > 1 and par_fn != 0:
            var pa = stack_allocation[7, Int64]()
            pa[unsafe_offset=0] = Int64(Int(src))
            pa[unsafe_offset=1] = Int64(Int(dst))
            pa[unsafe_offset=2] = Int64(rows)
            pa[unsafe_offset=3] = Int64(cols)
            pa[unsafe_offset=4] = Int64(mn)
            pa[unsafe_offset=5] = Int64(nt)
            pa[unsafe_offset=6] = Int64(bt)
            var pap = Pointer[Int64, MutAnyOrigin](unsafe_from_address=Int(pa))

            def _tr_cb(rs64: Int64, re64: Int64, ua: Pointer[Int64, MutAnyOrigin]):
                var sp = Pointer[Scalar[dt], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=0]))
                var dp = Pointer[Scalar[dt], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=1]))
                var r_lim = Int(ua[unsafe_offset=2])
                var c_lim = Int(ua[unsafe_offset=3])
                var l_mn = Int(ua[unsafe_offset=4])
                var l_nt = Int(ua[unsafe_offset=5])
                var l_bt = Int(ua[unsafe_offset=6])
                for ti in range(Int(rs64), Int(re64)):
                    var b = ti // l_bt
                    var rem = ti % l_bt
                    var i0 = (rem // l_nt) * 16
                    var j0 = (rem % l_nt) * 16
                    var ie = min(i0 + 16, r_lim)
                    var je = min(j0 + 16, c_lim)
                    var base = b * l_mn
                    for ii in range(i0, ie):
                        var srow = base + ii * c_lim
                        for jj in range(j0, je):
                            dp[unsafe_offset=base + jj * r_lim + ii] = sp[unsafe_offset=srow + jj]

            var active_nw = min(nw, tot_tiles)
            var chunk = max(1, tot_tiles // (active_nw * 4))
            _dfm_cpu_par_range(par_fn, par_ctx, tot_tiles, chunk, active_nw, _tr_cb, pap)
        else:
            for b in range(b_sz):
                var base = b * mn
                for i0 in range(0, rows, 16):
                    var ie = min(i0 + 16, rows)
                    for j0 in range(0, cols, 16):
                        var je = min(j0 + 16, cols)
                        for ii in range(i0, ie):
                            var srow = base + ii * cols
                            for jj in range(j0, je):
                                dst[unsafe_offset=base + jj * rows + ii] = src[unsafe_offset=srow + jj]
    """
    |> String.trim_trailing()
  end

  ## Dot / MatMul

  defp contiguous_asc?([first | _] = list) do
    list == Enum.to_list(first..(first + length(list) - 1)//1)
  end

  defp contiguous_asc?(_), do: false

  defp classify_float_dot(st) do
    if st.lhs_type == st.type and st.rhs_type == st.type and
         st.type in [{:f, 32}, {:f, 64}, {:f, 16}, {:bf, 16}] and
         length(st.c1) == length(st.c2) and
         length(st.b1) == length(st.b2) and
         contiguous_asc?(st.c1) and contiguous_asc?(st.c2) do
      dims1 = Tuple.to_list(st.lhs_shape)
      dims2 = Tuple.to_list(st.rhs_shape)
      r1 = length(dims1)
      r2 = length(dims2)
      nb = length(st.b1)
      c1_start = hd(st.c1)
      c1_end = List.last(st.c1)
      c2_start = hd(st.c2)
      c2_end = List.last(st.c2)
      free1_empty? = nb + length(st.c1) == r1
      free2_empty? = nb + length(st.c2) == r2

      cond do
        free1_empty? and free2_empty? ->
          :general

        nb == 0 ->
          l1 = dims1 |> Enum.take(c1_start) |> Enum.reduce(1, &SymDim.mul(&2, &1))
          k = st.c1 |> Enum.map(&Enum.at(dims1, &1)) |> Enum.reduce(1, &SymDim.mul(&2, &1))
          r1_sz = dims1 |> Enum.drop(c1_end + 1) |> Enum.reduce(1, &SymDim.mul(&2, &1))
          l2 = dims2 |> Enum.take(c2_start) |> Enum.reduce(1, &SymDim.mul(&2, &1))
          r2_sz = dims2 |> Enum.drop(c2_end + 1) |> Enum.reduce(1, &SymDim.mul(&2, &1))
          m = SymDim.mul(l1, r1_sz)
          n = SymDim.mul(l2, r2_sz)

          tiny_static? =
            SymDim.static_int?(m) and SymDim.static_int?(n) and SymDim.static_int?(k) and
              m * n * k < 512

          if tiny_static? do
            :general
          else
            swap_ab? =
              SymDim.static_eq?(l1, 1) and not SymDim.static_eq?(r1_sz, 1) and
                SymDim.static_eq?(r2_sz, 1) and
                (SymDim.static_eq?(n, 1) or
                   (SymDim.static_int?(n) and SymDim.static_int?(k) and n < k))

            if swap_ab? do
              out_trans = if SymDim.static_eq?(n, 1), do: nil, else: {1, n, m}

              {:gemm_2d,
               %{
                 m: m,
                 n: n,
                 k: k,
                 swap_ab?: true,
                 a_trans: nil,
                 b_trans: nil,
                 transpose_b?: false,
                 out_trans: out_trans
               }}
            else
              a_trans = if SymDim.static_eq?(r1_sz, 1), do: nil, else: {l1, k, r1_sz}

              {b_trans, transpose_b?} =
                cond do
                  SymDim.static_eq?(l2, 1) -> {nil, false}
                  SymDim.static_eq?(r2_sz, 1) -> {nil, true}
                  true -> {{l2, k, r2_sz}, true}
                end

              {:gemm_2d,
               %{
                 m: m,
                 n: n,
                 k: k,
                 swap_ab?: false,
                 a_trans: a_trans,
                 b_trans: b_trans,
                 transpose_b?: transpose_b?,
                 out_trans: nil
               }}
            end
          end

        st.b1 == Enum.to_list(0..(nb - 1)//1) and st.b2 == st.b1 and
          c1_start >= nb and c2_start >= nb ->
          batch = dims1 |> Enum.take(nb) |> Enum.reduce(1, &SymDim.mul(&2, &1))
          l1 = dims1 |> Enum.slice(nb, c1_start - nb) |> Enum.reduce(1, &SymDim.mul(&2, &1))
          k = st.c1 |> Enum.map(&Enum.at(dims1, &1)) |> Enum.reduce(1, &SymDim.mul(&2, &1))
          r1_sz = dims1 |> Enum.drop(c1_end + 1) |> Enum.reduce(1, &SymDim.mul(&2, &1))
          l2 = dims2 |> Enum.slice(nb, c2_start - nb) |> Enum.reduce(1, &SymDim.mul(&2, &1))
          r2_sz = dims2 |> Enum.drop(c2_end + 1) |> Enum.reduce(1, &SymDim.mul(&2, &1))
          m = SymDim.mul(l1, r1_sz)
          n = SymDim.mul(l2, r2_sz)

          tiny_static? =
            SymDim.static_int?(batch) and SymDim.static_int?(m) and SymDim.static_int?(n) and
              SymDim.static_int?(k) and batch * m * n * k < 512

          if tiny_static? do
            :general
          else
            a_trans =
              if SymDim.static_eq?(r1_sz, 1), do: nil, else: {SymDim.mul(batch, l1), k, r1_sz}

            {b_trans, transpose_b?} =
              cond do
                SymDim.static_eq?(l2, 1) -> {nil, false}
                SymDim.static_eq?(r2_sz, 1) -> {nil, true}
                true -> {{SymDim.mul(batch, l2), k, r2_sz}, true}
              end

            {:gemm_batched,
             %{
               batch: batch,
               m: m,
               n: n,
               k: k,
               a_trans: a_trans,
               b_trans: b_trans,
               transpose_b?: transpose_b?
             }}
          end

        true ->
          :general
      end
    else
      :general
    end
  end

  defp simple_gemm?(st) do
    tuple_size(st.lhs_shape) == 2 and tuple_size(st.rhs_shape) == 2 and
      st.c1 == [1] and st.b1 == [] and st.c2 == [0] and st.b2 == [] and
      st.lhs_type == st.type and st.rhs_type == st.type and
      not Types.fp8_type?(st.type) and not Types.complex_type?(st.type)
  end

  defp simple_transpose_b?(st), do: st.c2 == [1]

  defp batched_gemm?(st) do
    r1 = tuple_size(st.lhs_shape)
    r2 = tuple_size(st.rhs_shape)
    nb = length(st.b1)

    r1 >= 3 and r1 == r2 and nb == r1 - 2 and
      st.b1 == Enum.to_list(0..(nb - 1)//1) and
      st.b2 == st.b1 and
      st.c1 == [r1 - 1] and st.c2 == [r2 - 2] and
      st.lhs_type == st.type and st.rhs_type == st.type and
      not Types.fp8_type?(st.type) and not Types.complex_type?(st.type)
  end

  defp guard_cpu_block(block, exprs) do
    needed =
      exprs
      |> Enum.reject(&SymDim.static_gt?(&1, 0))
      |> Enum.uniq()

    case needed do
      [] ->
        block

      list ->
        cond_str = Enum.map_join(list, " and ", fn e -> "#{BufferPlan.to_mojo_int(e)} > 0" end)

        indented =
          block
          |> String.split("\n")
          |> Enum.map_join("\n", &("    " <> &1))

        "    if #{cond_str}:\n#{indented}"
    end
  end

  defp guard_cpu_block_or_zero(block, out_dims, red_dims, out_node, out_size, out_type) do
    if Enum.any?(out_dims, &SymDim.static_eq?(&1, 0)) do
      "    pass"
    else
      red_needed =
        red_dims
        |> Enum.reject(&SymDim.static_gt?(&1, 0))
        |> Enum.uniq()

      nbytes = SymDim.mul(out_size, Types.byte_width(out_type))

      memset_line =
        "_ = external_call[\"memset\", Pointer[UInt8, MutAnyOrigin]](b_#{out_node}.unsafe_bitcast[UInt8](), c_int(0), #{BufferPlan.to_mojo_int(nbytes)})"

      inner =
        cond do
          Enum.any?(red_needed, &SymDim.static_eq?(&1, 0)) ->
            "    " <> memset_line

          red_needed == [] ->
            block

          true ->
            cond_str =
              Enum.map_join(red_needed, " and ", fn e -> "#{BufferPlan.to_mojo_int(e)} > 0" end)

            indented = indent_cpu_lines(block, "    ")
            "    if #{cond_str}:\n#{indented}\n    else:\n        #{memset_line}"
        end

      guard_cpu_block(inner, out_dims)
    end
  end

  defp cpu_matmul_call(transpose_b?, tc, ta, tb, ep_fn \\ nil) do
    cond do
      transpose_b? and ep_fn ->
        "matmul[transpose_b=True](#{tc}, #{ta}, #{tb}, #{ep_fn}, _cpu_ctx[])"

      ep_fn ->
        "matmul(#{tc}, #{ta}, #{tb}, #{ep_fn}, _cpu_ctx[])"

      transpose_b? ->
        "matmul[transpose_b=True](#{tc}, #{ta}, #{tb}, _cpu_ctx[])"

      true ->
        "matmul(#{tc}, #{ta}, #{tb}, _cpu_ctx[])"
    end
  end

  defp static_apple_amx_choice(dims) do
    if Enum.all?(dims, &is_integer/1) do
      macs = Enum.reduce(dims, 1, &(&1 * &2))
      if macs >= 262_144, do: :amx_only, else: :direct_only
    else
      :runtime_dispatch
    end
  end

  defp emit_linalg_gemm_2d(st, plan, standalone_gemm?) do
    if SymDim.static_eq?(plan.k, 0) do
      header =
        if standalone_gemm?,
          do: "    # stage #{st.id}: standalone blocked GEMM CPU (zero-K)\n",
          else: "    # stage #{st.id}: MAX linalg.matmul CPU (zero-K)\n"

      header <>
        guard_cpu_block_or_zero("", [plan.m, plan.n], [0], st.out_node, st.size, st.type)
    else
      dt = Types.mojo_dtype(st.type)
      sc = Types.mojo_scalar(st.type)

      {eff_m, eff_n, eff_k, transpose_b?, a_ptr, b_ptr, c_ptr, prep_lines, post_lines} =
        if plan.swap_ab? do
          {c_prep, c_ptr, c_post} =
            case plan.out_trans do
              {1, tr, tc} ->
                mn_e = BufferPlan.to_mojo_int(SymDim.max_one(st.size))
                tr_e = BufferPlan.to_mojo_int(tr)
                tc_e = BufferPlan.to_mojo_int(tc)

                {
                  [
                    "    var _dc_buf_#{st.id} = _DfmCpuBuf[#{sc}](#{mn_e}, False)",
                    "    if _dc_buf_#{st.id}.addr == 0:",
                    "        return c_int(-1)",
                    "    var _dc_#{st.id} = _dc_buf_#{st.id}.ptr()"
                  ],
                  "_dc_#{st.id}",
                  [
                    "    _dfm_cpu_transpose_3d[#{dt}](_dc_#{st.id}, b_#{st.out_node}, 1, #{tr_e}, #{tc_e}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx)",
                    "    _ = _dc_buf_#{st.id}^"
                  ]
                }

              nil ->
                {[], "b_#{st.out_node}", []}
            end

          {plan.n, plan.m, plan.k, false, "b_#{st.rhs}", "b_#{st.lhs}", c_ptr, c_prep, c_post}
        else
          {a_prep, a_ptr, a_post} =
            case plan.a_trans do
              {tb, tr, tc} ->
                a_sz_e = BufferPlan.to_mojo_int(SymDim.max_one(Types.shape_size(st.lhs_shape)))
                tb_e = BufferPlan.to_mojo_int(tb)
                tr_e = BufferPlan.to_mojo_int(tr)
                tc_e = BufferPlan.to_mojo_int(tc)

                {
                  [
                    "    var _da_buf_#{st.id} = _DfmCpuBuf[#{sc}](#{a_sz_e}, False)",
                    "    if _da_buf_#{st.id}.addr == 0:",
                    "        return c_int(-1)",
                    "    var _da_#{st.id} = _da_buf_#{st.id}.ptr()",
                    "    _dfm_cpu_transpose_3d[#{dt}](b_#{st.lhs}, _da_#{st.id}, #{tb_e}, #{tr_e}, #{tc_e}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx)"
                  ],
                  "_da_#{st.id}",
                  ["    _ = _da_buf_#{st.id}^"]
                }

              nil ->
                {[], "b_#{st.lhs}", []}
            end

          {b_prep, b_ptr, b_post} =
            case plan.b_trans do
              {tb, tr, tc} ->
                b_sz_e = BufferPlan.to_mojo_int(SymDim.max_one(Types.shape_size(st.rhs_shape)))
                tb_e = BufferPlan.to_mojo_int(tb)
                tr_e = BufferPlan.to_mojo_int(tr)
                tc_e = BufferPlan.to_mojo_int(tc)

                {
                  [
                    "    var _db_buf_#{st.id} = _DfmCpuBuf[#{sc}](#{b_sz_e}, False)",
                    "    if _db_buf_#{st.id}.addr == 0:",
                    "        return c_int(-1)",
                    "    var _db_#{st.id} = _db_buf_#{st.id}.ptr()",
                    "    _dfm_cpu_transpose_3d[#{dt}](b_#{st.rhs}, _db_#{st.id}, #{tb_e}, #{tr_e}, #{tc_e}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx)"
                  ],
                  "_db_#{st.id}",
                  ["    _ = _db_buf_#{st.id}^"]
                }

              nil ->
                {[], "b_#{st.rhs}", []}
            end

          {plan.m, plan.n, plan.k, plan.transpose_b?, a_ptr, b_ptr, "b_#{st.out_node}",
           a_prep ++ b_prep, a_post ++ b_post}
        end

      m = eff_m
      n = eff_n
      k = eff_k
      b_dims = if transpose_b?, do: [n, k], else: [k, n]

      direct_call =
        cpu_matmul_call(transpose_b?, "_tc_#{st.id}", "_ta_#{st.id}", "_tb_#{st.id}")

      direct_body = fn ind ->
        """
        #{ind}var _ta_#{st.id} = TileTensor(#{a_ptr}, #{BufferPlan.to_mojo_row_major([m, k])})
        #{ind}var _tb_#{st.id} = TileTensor(#{b_ptr}, #{BufferPlan.to_mojo_row_major(b_dims)})
        #{ind}var _tc_#{st.id} = TileTensor(#{c_ptr}, #{BufferPlan.to_mojo_row_major([m, n])})
        #{ind}#{direct_call}
        """
        |> String.trim_trailing()
      end

      core_block =
        if standalone_gemm? do
          tb_flag = if transpose_b?, do: "True", else: "False"
          m_e = BufferPlan.to_mojo_int(m)
          n_e = BufferPlan.to_mojo_int(n)
          k_e = BufferPlan.to_mojo_int(k)

          "    _dfm_cpu_standalone_gemm[#{dt}, #{tb_flag}](#{a_ptr}, #{b_ptr}, #{c_ptr}, #{m_e}, #{n_e}, #{k_e}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx)"
        else
          if st.type in [{:f, 16}, {:bf, 16}] do
            m_e = BufferPlan.to_mojo_int(m)
            n_e = BufferPlan.to_mojo_int(n)
            k_e = BufferPlan.to_mojo_int(k)
            mk_e = BufferPlan.to_mojo_int(SymDim.mul(m, k))
            kn_e = BufferPlan.to_mojo_int(SymDim.mul(k, n))
            mn_e = BufferPlan.to_mojo_int(SymDim.mul(m, n))

            f32_call =
              cpu_matmul_call(transpose_b?, "_tcf_#{st.id}", "_taf_#{st.id}", "_tbf_#{st.id}")

            amx_body = fn ind ->
              """
              #{ind}var _af_#{st.id} = alloc(Layout[Float32](length=#{mk_e})).unsafe_leak()
              #{ind}var _bf_#{st.id} = alloc(Layout[Float32](length=#{kn_e})).unsafe_leak()
              #{ind}var _cf_#{st.id} = alloc(Layout[Float32](length=#{mn_e})).unsafe_leak()
              #{ind}try:
              #{ind}    var _ap_#{st.id} = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(_af_#{st.id}))
              #{ind}    var _bp_#{st.id} = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(_bf_#{st.id}))
              #{ind}    var _cp_#{st.id} = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(_cf_#{st.id}))
              #{ind}    _dfm_cpu_cast_pair_to_f32[#{dt}](#{a_ptr}, _ap_#{st.id}, #{mk_e}, #{b_ptr}, _bp_#{st.id}, #{kn_e}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx)
              #{ind}    var _taf_#{st.id} = TileTensor(_ap_#{st.id}, #{BufferPlan.to_mojo_row_major([m, k])})
              #{ind}    var _tbf_#{st.id} = TileTensor(_bp_#{st.id}, #{BufferPlan.to_mojo_row_major(b_dims)})
              #{ind}    var _tcf_#{st.id} = TileTensor(_cp_#{st.id}, #{BufferPlan.to_mojo_row_major([m, n])})
              #{ind}    #{f32_call}
              #{ind}    _dfm_cpu_cast_from_f32[#{dt}](_cp_#{st.id}, #{c_ptr}, #{mn_e}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx)
              #{ind}finally:
              #{ind}    _af_#{st.id}.unsafe_free()
              #{ind}    _bf_#{st.id}.unsafe_free()
              #{ind}    _cf_#{st.id}.unsafe_free()
              """
              |> String.trim_trailing()
            end

            tb_flag = if transpose_b?, do: "True", else: "False"

            bf16_dispatch = fn ind ->
              """
              #{ind}comptime if CompilationTarget.is_macos() and CompilationTarget.is_apple_silicon():
              #{amx_body.(ind <> "    ")}
              #{ind}elif CompilationTarget.has_neon() and not CompilationTarget.is_macos():
              #{ind}    comptime if CompilationTarget._has_feature["bf16"]():
              #{ind}        if (#{m_e}) >= 4:
              #{ind}            _dfm_cpu_bf16_mmla_matmul[#{tb_flag}](#{a_ptr}, #{b_ptr}, #{c_ptr}, #{m_e}, #{n_e}, #{k_e}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx)
              #{ind}        else:
              #{direct_body.(ind <> "            ")}
              #{ind}    else:
              #{direct_body.(ind <> "        ")}
              #{ind}else:
              #{direct_body.(ind <> "    ")}
              """
              |> String.trim_trailing()
            end

            f16_dispatch = fn ind ->
              """
              #{ind}comptime if CompilationTarget.is_macos() and CompilationTarget.is_apple_silicon():
              #{amx_body.(ind <> "    ")}
              #{ind}else:
              #{direct_body.(ind <> "    ")}
              """
              |> String.trim_trailing()
            end

            dispatch_body = if st.type == {:bf, 16}, do: bf16_dispatch, else: f16_dispatch

            case static_apple_amx_choice([m, n, k]) do
              :direct_only ->
                direct_body.("    ")

              :amx_only ->
                dispatch_body.("    ")

              :runtime_dispatch ->
                """
                    if (#{m_e}) * (#{n_e}) * (#{k_e}) >= 262144:
                #{dispatch_body.("        ")}
                    else:
                #{direct_body.("        ")}
                """
                |> String.trim_trailing()
            end
          else
            direct_body.("    ")
          end
        end

      full_block =
        (prep_lines ++ [core_block] ++ post_lines)
        |> Enum.join("\n")
        |> guard_cpu_block_or_zero([plan.m, plan.n], [plan.k], st.out_node, st.size, st.type)

      header =
        if standalone_gemm?,
          do: "    # stage #{st.id}: standalone blocked GEMM CPU\n",
          else: "    # stage #{st.id}: MAX linalg.matmul CPU\n"

      header <> full_block
    end
  end

  defp emit_linalg_gemm_2d_fused(st, all_nodes, standalone_gemm?) do
    dot = st.dot
    {m, k} = dot.lhs_shape
    transpose_b? = simple_transpose_b?(dot)
    n = if transpose_b?, do: elem(dot.rhs_shape, 0), else: elem(dot.rhs_shape, 1)
    b_dims = if transpose_b?, do: [n, k], else: [k, n]

    ptr_fn = fn id -> "b_#{id}" end
    {_captured_ids, ep_fn_code} = Ops.emit_matmul_epilogue_fn(st, all_nodes, ptr_fn, "    ")

    direct_call =
      cpu_matmul_call(
        transpose_b?,
        "_tc_#{st.id}",
        "_ta_#{st.id}",
        "_tb_#{st.id}",
        "_ep_#{st.id}"
      )

    direct_body = fn ind ->
      """
      #{ind}var _ta_#{st.id} = TileTensor(b_#{dot.lhs}, #{BufferPlan.to_mojo_row_major([m, k])})
      #{ind}var _tb_#{st.id} = TileTensor(b_#{dot.rhs}, #{BufferPlan.to_mojo_row_major(b_dims)})
      #{ind}var _tc_#{st.id} = TileTensor(b_#{st.out_node}, #{BufferPlan.to_mojo_row_major([m, n])})
      #{ind}#{direct_call}
      """
      |> String.trim_trailing()
    end

    header =
      if standalone_gemm?,
        do: "    # stage #{st.id}: standalone blocked GEMM + fused epilogue CPU",
        else: "    # stage #{st.id}: MAX linalg.matmul + fused epilogue CPU"

    dt_out = Types.mojo_dtype(dot.type)
    m_e0 = BufferPlan.to_mojo_int(m)
    n_e0 = BufferPlan.to_mojo_int(n)
    k_e0 = BufferPlan.to_mojo_int(k)

    zero_k_ep_block =
      """
          var _zm_#{st.id} = #{m_e0}
          var _zn_#{st.id} = #{n_e0}
          for _zr in range(_zm_#{st.id}):
              for _zc in range(_zn_#{st.id}):
                  b_#{st.out_node}[unsafe_offset=_zr * _zn_#{st.id} + _zc] = _ep_#{st.id}[#{dt_out}, 1](Coord(_zr, _zc), SIMD[#{dt_out}, 1](0.0))[0]
      """
      |> String.trim_trailing()

    core_call =
      if standalone_gemm? do
        tb_flag = if transpose_b?, do: "True", else: "False"

        ep_width =
          if dot.type in [{:f, 16}, {:bf, 16}],
            do: "simd_width_of[DType.float32]()",
            else: "simd_width_of[#{dt_out}]()"

        """
            _dfm_cpu_standalone_gemm[#{dt_out}, #{tb_flag}](b_#{dot.lhs}, b_#{dot.rhs}, b_#{st.out_node}, #{m_e0}, #{n_e0}, #{k_e0}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx)
            comptime _ep_nelts_#{st.id} = #{ep_width}
            var _ep_m_#{st.id} = #{m_e0}
            var _ep_n_#{st.id} = #{n_e0}
            for _er_#{st.id} in range(_ep_m_#{st.id}):
                var _er_off_#{st.id} = _er_#{st.id} * _ep_n_#{st.id}
                def _ep_apply_#{st.id}[width: Int](_ec: Int) {imm}:
                    var _v = b_#{st.out_node}.unsafe_load[width=width](_er_off_#{st.id} + _ec)
                    b_#{st.out_node}.unsafe_store[width=width](_er_off_#{st.id} + _ec, _ep_#{st.id}[#{dt_out}, width](Coord(_er_#{st.id}, _ec), _v))
                vectorize[_ep_nelts_#{st.id}](_ep_n_#{st.id}, _ep_apply_#{st.id})
        """
        |> String.trim_trailing()
      else
        if dot.type in [{:f, 16}, {:bf, 16}] do
          dt = Types.mojo_dtype(dot.type)
          m_e = m_e0
          n_e = n_e0
          k_e = k_e0
          mk_e = BufferPlan.to_mojo_int(SymDim.mul(m, k))
          kn_e = BufferPlan.to_mojo_int(SymDim.mul(k, n))
          mn_e = BufferPlan.to_mojo_int(SymDim.mul(m, n))

          f32_call =
            cpu_matmul_call(
              transpose_b?,
              "_tcf_#{st.id}",
              "_taf_#{st.id}",
              "_tbf_#{st.id}",
              "_ep_#{st.id}"
            )

          amx_body = fn ind ->
            """
            #{ind}var _af_#{st.id} = alloc(Layout[Float32](length=#{mk_e})).unsafe_leak()
            #{ind}var _bf_#{st.id} = alloc(Layout[Float32](length=#{kn_e})).unsafe_leak()
            #{ind}var _cf_#{st.id} = alloc(Layout[Float32](length=#{mn_e})).unsafe_leak()
            #{ind}try:
            #{ind}    var _ap_#{st.id} = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(_af_#{st.id}))
            #{ind}    var _bp_#{st.id} = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(_bf_#{st.id}))
            #{ind}    var _cp_#{st.id} = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(_cf_#{st.id}))
            #{ind}    _dfm_cpu_cast_pair_to_f32[#{dt}](b_#{dot.lhs}, _ap_#{st.id}, #{mk_e}, b_#{dot.rhs}, _bp_#{st.id}, #{kn_e}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx)
            #{ind}    var _taf_#{st.id} = TileTensor(_ap_#{st.id}, #{BufferPlan.to_mojo_row_major([m, k])})
            #{ind}    var _tbf_#{st.id} = TileTensor(_bp_#{st.id}, #{BufferPlan.to_mojo_row_major(b_dims)})
            #{ind}    var _tcf_#{st.id} = TileTensor(_cp_#{st.id}, #{BufferPlan.to_mojo_row_major([m, n])})
            #{ind}    #{f32_call}
            #{ind}    _dfm_cpu_cast_from_f32[#{dt}](_cp_#{st.id}, b_#{st.out_node}, #{mn_e}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx)
            #{ind}finally:
            #{ind}    _af_#{st.id}.unsafe_free()
            #{ind}    _bf_#{st.id}.unsafe_free()
            #{ind}    _cf_#{st.id}.unsafe_free()
            """
            |> String.trim_trailing()
          end

          fused_cond = "CompilationTarget.is_macos() and CompilationTarget.is_apple_silicon()"

          case static_apple_amx_choice([m, n, k]) do
            :direct_only ->
              direct_body.("    ")

            :amx_only ->
              """
                  comptime if #{fused_cond}:
              #{amx_body.("        ")}
                  else:
              #{direct_body.("        ")}
              """
              |> String.trim_trailing()

            :runtime_dispatch ->
              """
                  comptime if #{fused_cond}:
                      if (#{m_e}) * (#{n_e}) * (#{k_e}) >= 262144:
              #{amx_body.("            ")}
                      else:
              #{direct_body.("            ")}
                  else:
              #{direct_body.("        ")}
              """
              |> String.trim_trailing()
          end
        else
          direct_body.("    ")
        end
      end

    call_block =
      cond do
        SymDim.static_eq?(m, 0) or SymDim.static_eq?(n, 0) ->
          "    pass"

        SymDim.static_eq?(k, 0) ->
          zero_k_ep_block
          |> guard_cpu_block([m, n])

        SymDim.static_gt?(k, 0) ->
          core_call
          |> guard_cpu_block([m, n])

        true ->
          """
              if #{k_e0} > 0:
          #{indent_cpu_lines(core_call, "    ")}
              else:
          #{indent_cpu_lines(zero_k_ep_block, "    ")}
          """
          |> String.trim_trailing()
          |> guard_cpu_block([m, n])
      end

    Enum.join([header, ep_fn_code, call_block], "\n")
  end

  defp emit_linalg_batched_gemm(st, plan, standalone_gemm?) do
    if SymDim.static_eq?(plan.k, 0) do
      header =
        if standalone_gemm?,
          do: "    # stage #{st.id}: standalone blocked BMM CPU (zero-K)\n",
          else: "    # stage #{st.id}: MAX linalg.bmm CPU (zero-K)\n"

      header <>
        guard_cpu_block_or_zero(
          "",
          [plan.batch, plan.m, plan.n],
          [0],
          st.out_node,
          st.size,
          st.type
        )
    else
      batch_total = plan.batch
      m = plan.m
      n = plan.n
      k = plan.k
      transpose_b? = plan.transpose_b?
      b_dims = if transpose_b?, do: [batch_total, n, k], else: [batch_total, k, n]
      dt = Types.mojo_dtype(st.type)
      sc = Types.mojo_scalar(st.type)

      {a_prep, a_ptr, a_post} =
        case plan.a_trans do
          {tb, tr, tc} ->
            a_sz_e = BufferPlan.to_mojo_int(SymDim.max_one(Types.shape_size(st.lhs_shape)))
            tb_e = BufferPlan.to_mojo_int(tb)
            tr_e = BufferPlan.to_mojo_int(tr)
            tc_e = BufferPlan.to_mojo_int(tc)

            {
              [
                "    var _da_buf_#{st.id} = _DfmCpuBuf[#{sc}](#{a_sz_e}, False)",
                "    if _da_buf_#{st.id}.addr == 0:",
                "        return c_int(-1)",
                "    var _da_#{st.id} = _da_buf_#{st.id}.ptr()",
                "    _dfm_cpu_transpose_3d[#{dt}](b_#{st.lhs}, _da_#{st.id}, #{tb_e}, #{tr_e}, #{tc_e}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx)"
              ],
              "_da_#{st.id}",
              ["    _ = _da_buf_#{st.id}^"]
            }

          nil ->
            {[], "b_#{st.lhs}", []}
        end

      {b_prep, b_ptr, b_post} =
        case plan.b_trans do
          {tb, tr, tc} ->
            b_sz_e = BufferPlan.to_mojo_int(SymDim.max_one(Types.shape_size(st.rhs_shape)))
            tb_e = BufferPlan.to_mojo_int(tb)
            tr_e = BufferPlan.to_mojo_int(tr)
            tc_e = BufferPlan.to_mojo_int(tc)

            {
              [
                "    var _db_buf_#{st.id} = _DfmCpuBuf[#{sc}](#{b_sz_e}, False)",
                "    if _db_buf_#{st.id}.addr == 0:",
                "        return c_int(-1)",
                "    var _db_#{st.id} = _db_buf_#{st.id}.ptr()",
                "    _dfm_cpu_transpose_3d[#{dt}](b_#{st.rhs}, _db_#{st.id}, #{tb_e}, #{tr_e}, #{tc_e}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx)"
              ],
              "_db_#{st.id}",
              ["    _ = _db_buf_#{st.id}^"]
            }

          nil ->
            {[], "b_#{st.rhs}", []}
        end

      bmm_call =
        if transpose_b?,
          do:
            "batched_matmul[transpose_b=True](_tc_#{st.id}, _ta_#{st.id}, _tb_#{st.id}, context=_cpu_ctx[])",
          else: "batched_matmul(_tc_#{st.id}, _ta_#{st.id}, _tb_#{st.id}, context=_cpu_ctx[])"

      direct_body = fn ind ->
        """
        #{ind}var _ta_#{st.id} = TileTensor(#{a_ptr}, #{BufferPlan.to_mojo_row_major([batch_total, m, k])})
        #{ind}var _tb_#{st.id} = TileTensor(#{b_ptr}, #{BufferPlan.to_mojo_row_major(b_dims)})
        #{ind}var _tc_#{st.id} = TileTensor(b_#{st.out_node}, #{BufferPlan.to_mojo_row_major([batch_total, m, n])})
        #{ind}#{bmm_call}
        """
        |> String.trim_trailing()
      end

      core_block =
        if standalone_gemm? do
          tb_flag = if transpose_b?, do: "True", else: "False"
          b_e = BufferPlan.to_mojo_int(batch_total)
          m_e = BufferPlan.to_mojo_int(m)
          n_e = BufferPlan.to_mojo_int(n)
          k_e = BufferPlan.to_mojo_int(k)

          "    _dfm_cpu_standalone_bmm[#{dt}, #{tb_flag}](#{a_ptr}, #{b_ptr}, b_#{st.out_node}, #{b_e}, #{m_e}, #{n_e}, #{k_e}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx)"
        else
          if st.type in [{:f, 16}, {:bf, 16}] do
            b_e = BufferPlan.to_mojo_int(batch_total)
            m_e = BufferPlan.to_mojo_int(m)
            n_e = BufferPlan.to_mojo_int(n)
            k_e = BufferPlan.to_mojo_int(k)
            mk_e = BufferPlan.to_mojo_int(SymDim.mul(m, k))
            kn_e = BufferPlan.to_mojo_int(SymDim.mul(k, n))
            mn_e = BufferPlan.to_mojo_int(SymDim.mul(m, n))
            b_dims_2d = if transpose_b?, do: [n, k], else: [k, n]

            mm_no_ctx =
              if transpose_b?,
                do: "matmul[transpose_b=True](_tcf, _taf, _tbf)",
                else: "matmul(_tcf, _taf, _tbf)"

            mm_with_ctx =
              cpu_matmul_call(transpose_b?, "_tcf_#{st.id}", "_taf_#{st.id}", "_tbf_#{st.id}")

            amx_par_body = fn ind ->
              bmm_worker_body =
                """
                var _af = alloc(Layout[Float32](length=#{mk_e})).unsafe_leak()
                var _bf = alloc(Layout[Float32](length=#{kn_e})).unsafe_leak()
                var _cf = alloc(Layout[Float32](length=#{mn_e})).unsafe_leak()
                var _ap = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(_af))
                var _bp = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(_bf))
                var _cp = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(_cf))
                for _bi in range(_rs, _re):
                    _dfm_cpu_cast_to_f32_serial[#{dt}](Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_pa_#{st.id} + _bi * (#{mk_e}) * 2), _ap, #{mk_e})
                    _dfm_cpu_cast_to_f32_serial[#{dt}](Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_pb_#{st.id} + _bi * (#{kn_e}) * 2), _bp, #{kn_e})
                    var _taf = TileTensor(_ap, #{BufferPlan.to_mojo_row_major([m, k])})
                    var _tbf = TileTensor(_bp, #{BufferPlan.to_mojo_row_major(b_dims_2d)})
                    var _tcf = TileTensor(_cp, #{BufferPlan.to_mojo_row_major([m, n])})
                    var _bmm_ok = True
                    try:
                        #{mm_no_ctx}
                    except:
                        _ = _err_#{st.id}[].fetch_add(1)
                        _bmm_ok = False
                    if _bmm_ok:
                        _dfm_cpu_cast_from_f32_serial[#{dt}](_cp, Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_pc_#{st.id} + _bi * (#{mn_e}) * 2), #{mn_e})
                _af.unsafe_free()
                _bf.unsafe_free()
                _cf.unsafe_free()
                """
                |> String.trim_trailing()

              bmm_par_block =
                emit_inline_par_dispatch(
                  "bmm_#{st.id}",
                  %{},
                  [
                    {"_pa_#{st.id}", :int},
                    {"_pb_#{st.id}", :int},
                    {"_pc_#{st.id}", :int},
                    {"_err_#{st.id}", {:ptr, "Atomic[Int64]"}}
                  ],
                  bmm_worker_body,
                  "#{b_e}",
                  "max(1, (#{b_e}) // _nw_bmm_#{st.id})",
                  "min(_dfm_nw, min(#{b_e}, 8))",
                  nil,
                  ind
                )

              """
              #{ind}var _pa_#{st.id} = Int(#{a_ptr})
              #{ind}var _pb_#{st.id} = Int(#{b_ptr})
              #{ind}var _pc_#{st.id} = Int(b_#{st.out_node})
              #{ind}var _err_raw_#{st.id} = alloc(Layout[Atomic[Int64]](length=1)).unsafe_leak()
              #{ind}_err_raw_#{st.id}.unsafe_write(Atomic[Int64](0))
              #{ind}var _err_#{st.id} = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=Int(_err_raw_#{st.id}))
              #{bmm_par_block}
              #{ind}var _failed_#{st.id} = Int(_err_#{st.id}[].load())
              #{ind}_err_raw_#{st.id}.unsafe_free()
              #{ind}if _failed_#{st.id} != 0:
              #{ind}    raise Error("CPU batched matmul failed")
              """
              |> String.trim_trailing()
            end

            amx_seq_body = fn ind ->
              """
              #{ind}var _pa_#{st.id} = Int(#{a_ptr})
              #{ind}var _pb_#{st.id} = Int(#{b_ptr})
              #{ind}var _pc_#{st.id} = Int(b_#{st.out_node})
              #{ind}var _af_#{st.id} = alloc(Layout[Float32](length=#{mk_e})).unsafe_leak()
              #{ind}var _bf_#{st.id} = alloc(Layout[Float32](length=#{kn_e})).unsafe_leak()
              #{ind}var _cf_#{st.id} = alloc(Layout[Float32](length=#{mn_e})).unsafe_leak()
              #{ind}try:
              #{ind}    var _ap_#{st.id} = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(_af_#{st.id}))
              #{ind}    var _bp_#{st.id} = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(_bf_#{st.id}))
              #{ind}    var _cp_#{st.id} = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(_cf_#{st.id}))
              #{ind}    var _taf_#{st.id} = TileTensor(_ap_#{st.id}, #{BufferPlan.to_mojo_row_major([m, k])})
              #{ind}    var _tbf_#{st.id} = TileTensor(_bp_#{st.id}, #{BufferPlan.to_mojo_row_major(b_dims_2d)})
              #{ind}    var _tcf_#{st.id} = TileTensor(_cp_#{st.id}, #{BufferPlan.to_mojo_row_major([m, n])})
              #{ind}    for _bi_#{st.id} in range(#{b_e}):
              #{ind}        _dfm_cpu_cast_pair_to_f32[#{dt}](Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_pa_#{st.id} + _bi_#{st.id} * (#{mk_e}) * 2), _ap_#{st.id}, #{mk_e}, Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_pb_#{st.id} + _bi_#{st.id} * (#{kn_e}) * 2), _bp_#{st.id}, #{kn_e}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx)
              #{ind}        #{mm_with_ctx}
              #{ind}        _dfm_cpu_cast_from_f32[#{dt}](_cp_#{st.id}, Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_pc_#{st.id} + _bi_#{st.id} * (#{mn_e}) * 2), #{mn_e}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx)
              #{ind}finally:
              #{ind}    _af_#{st.id}.unsafe_free()
              #{ind}    _bf_#{st.id}.unsafe_free()
              #{ind}    _cf_#{st.id}.unsafe_free()
              """
              |> String.trim_trailing()
            end

            amx_body = fn ind ->
              cond do
                is_integer(batch_total) and batch_total >= 4 ->
                  amx_par_body.(ind)

                is_integer(batch_total) ->
                  amx_seq_body.(ind)

                true ->
                  """
                  #{ind}if (#{b_e}) >= 4:
                  #{amx_par_body.(ind <> "    ")}
                  #{ind}else:
                  #{amx_seq_body.(ind <> "    ")}
                  """
                  |> String.trim_trailing()
              end
            end

            case static_apple_amx_choice([batch_total, m, n, k]) do
              :direct_only ->
                direct_body.("    ")

              :amx_only ->
                """
                    comptime if CompilationTarget.is_macos() and CompilationTarget.is_apple_silicon():
                #{amx_body.("        ")}
                    else:
                #{direct_body.("        ")}
                """
                |> String.trim_trailing()

              :runtime_dispatch ->
                """
                    comptime if CompilationTarget.is_macos() and CompilationTarget.is_apple_silicon():
                        if (#{b_e}) * (#{m_e}) * (#{n_e}) * (#{k_e}) >= 262144:
                #{amx_body.("            ")}
                        else:
                #{direct_body.("            ")}
                    else:
                #{direct_body.("        ")}
                """
                |> String.trim_trailing()
            end
          else
            direct_body.("    ")
          end
        end

      full_block =
        (a_prep ++ b_prep ++ [core_block] ++ a_post ++ b_post)
        |> Enum.join("\n")
        |> guard_cpu_block_or_zero(
          [batch_total, m, n],
          [k],
          st.out_node,
          st.size,
          st.type
        )

      header =
        if standalone_gemm?,
          do: "    # stage #{st.id}: standalone blocked BMM CPU\n",
          else: "    # stage #{st.id}: MAX linalg.bmm CPU\n"

      header <> full_block
    end
  end

  defp emit_gemm_2d(st) do
    {m, k} = st.lhs_shape
    {_k, n} = st.rhs_shape
    dtype = Types.mojo_dtype(st.type)
    zero = Types.format_literal(0, st.type)
    m_e = BufferPlan.to_mojo_int(m)
    k_e = BufferPlan.to_mojo_int(k)
    n_e = BufferPlan.to_mojo_int(n)
    mn_e = BufferPlan.to_mojo_int(SymDim.mul(m, n))

    if st.type in [{:f, 16}, {:bf, 16}] do
      """
          # stage #{st.id}: 2D SIMD GEMM (f32 accum)
          comptime nelts_#{st.id} = simd_width_of[DType.float32]()
          if #{m_e} > 0 and #{n_e} > 0:
              for _i in range(#{m_e}):
                  var _c_row = _i * #{n_e}
                  var _a_row = _i * #{k_e}
                  def _gemm_#{st.id}[width: Int](_j: Int) {imm}:
                      var _acc = SIMD[DType.float32, width](0.0)
                      for _k in range(#{k_e}):
                          var _a_ik = Float32(b_#{st.lhs}[unsafe_offset=_a_row + _k])
                          var _b = b_#{st.rhs}.unsafe_load[width=width](_k * #{n_e} + _j).cast[DType.float32]()
                          _acc += _a_ik * _b
                      b_#{st.out_node}.unsafe_store[width=width](_c_row + _j, _acc.cast[#{dtype}]())
                  vectorize[nelts_#{st.id}](#{n_e}, _gemm_#{st.id})
      """
      |> String.trim_trailing()
    else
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
    b_e = BufferPlan.to_mojo_int(batch_total)
    m_e = BufferPlan.to_mojo_int(m)
    k_e = BufferPlan.to_mojo_int(k)
    n_e = BufferPlan.to_mojo_int(n)
    mk_e = BufferPlan.to_mojo_int(SymDim.mul(m, k))
    kn_e = BufferPlan.to_mojo_int(SymDim.mul(k, n))
    mn_e = BufferPlan.to_mojo_int(SymDim.mul(m, n))
    bmn_e = BufferPlan.to_mojo_int(SymDim.mul(batch_total, SymDim.mul(m, n)))

    if st.type in [{:f, 16}, {:bf, 16}] do
      """
          # stage #{st.id}: Batched SIMD GEMM (f32 accum)
          comptime nelts_#{st.id} = simd_width_of[DType.float32]()
          if #{b_e} > 0 and #{m_e} > 0 and #{n_e} > 0:
              for _b in range(#{b_e}):
                  var _a_base = _b * #{mk_e}
                  var _b_base = _b * #{kn_e}
                  var _c_base = _b * #{mn_e}
                  for _i in range(#{m_e}):
                      var _c_row = _c_base + _i * #{n_e}
                      var _a_row = _a_base + _i * #{k_e}
                      def _bgemm_#{st.id}[width: Int](_j: Int) {imm}:
                          var _acc = SIMD[DType.float32, width](0.0)
                          for _k in range(#{k_e}):
                              var _a_ik = Float32(b_#{st.lhs}[unsafe_offset=_a_row + _k])
                              var _bv = b_#{st.rhs}.unsafe_load[width=width](_b_base + _k * #{n_e} + _j).cast[DType.float32]()
                              _acc += _a_ik * _bv
                          b_#{st.out_node}.unsafe_store[width=width](_c_row + _j, _acc.cast[#{dtype}]())
                      vectorize[nelts_#{st.id}](#{n_e}, _bgemm_#{st.id})
      """
      |> String.trim_trailing()
    else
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
  end

  defp emit_general_dot(st, all_nodes) do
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

    acc_type =
      if st.type in [{:f, 16}, {:bf, 16}], do: {:f, 32}, else: Types.compute_type(st.type)

    zero = Types.format_literal(0, acc_type)

    lhs_val =
      Types.cast_expr(
        "b_#{st.lhs}[unsafe_offset=_l_base + #{join_terms.(lhs_k_terms)}]",
        st.lhs_type,
        acc_type
      )

    rhs_val =
      Types.cast_expr(
        "b_#{st.rhs}[unsafe_offset=_r_base + #{join_terms.(rhs_k_terms)}]",
        st.rhs_type,
        acc_type
      )

    out_val =
      if st.type in [{:f, 16}, {:bf, 16}] do
        Types.cast_expr("_acc", acc_type, st.type)
      else
        Types.from_compute("_acc", st.type)
      end

    size_e = BufferPlan.to_mojo_int(st.size)
    c_size_e = BufferPlan.to_mojo_int(c_size)

    static_small? =
      SymDim.static_int?(st.size) and SymDim.static_int?(c_size) and
        (st.size < 8 or st.size * max(1, c_size) < 16_384)

    if static_small? do
      """
          # stage #{st.id}: General dot contraction
          for _o in range(#{size_e}):
              var _l_base = #{join_terms.(lhs_base_terms)}
              var _r_base = #{join_terms.(rhs_base_terms)}
              var _acc = #{zero}
              for _k in range(#{c_size_e}):
                  _acc = _acc + #{lhs_val} * #{rhs_val}
              b_#{st.out_node}[unsafe_offset=_o] = #{out_val}
      """
      |> String.trim_trailing()
    else
      par_body =
        """
        for _o in range(_rs, _re):
            var _l_base = #{join_terms.(lhs_base_terms)}
            var _r_base = #{join_terms.(rhs_base_terms)}
            var _acc = #{zero}
            for _k in range(_gk_#{st.id}):
                _acc = _acc + #{lhs_val} * #{rhs_val}
            b_#{st.out_node}[unsafe_offset=_o] = #{out_val}
        """
        |> String.trim_trailing()

      par_block =
        emit_inline_par_dispatch(
          "gdot_#{st.id}",
          all_nodes,
          [{"_gk_#{st.id}", :int}],
          par_body,
          "_go_#{st.id}",
          "max(1, _go_#{st.id} // (_nw_gdot_#{st.id} * 4))",
          "min(_dfm_nw, max(1, _go_#{st.id} // 4))",
          "_go_#{st.id} >= 8 and _go_#{st.id} * max(1, _gk_#{st.id}) >= 16384",
          "        "
        )

      """
          # stage #{st.id}: Parallel general dot contraction
          var _go_#{st.id} = #{size_e}
          var _gk_#{st.id} = #{c_size_e}
          if _go_#{st.id} > 0:
      #{par_block}
      """
      |> String.trim_trailing()
    end
  end

  ## Transpose, Slice, Concatenate

  defp emit_transpose(st, all_nodes) do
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

  defp emit_slice(st) do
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

  defp emit_put_slice(st) do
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

  defp emit_reverse(st) do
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

  defp emit_pad(st) do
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

  defp emit_gather(st) do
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

  defp emit_indexed_scatter(st) do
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

  defp emit_concatenate(st) do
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

  defp emit_cpu_workspace_alloc(_ws_plan, _top_buffers, false, _poison_ws?), do: ""

  defp emit_cpu_workspace_alloc(ws_plan, top_buffers, true, poison_ws?) do
    total = ws_plan.total_bytes
    buf_var = ws_plan.buf_var
    bytes_var = ws_plan.bytes_var
    chk_prefix = ws_plan.chk_prefix

    alloc_header =
      if is_integer(total) do
        sz_lit = BufferPlan.to_mojo_checked_i64(total, chk_prefix)

        poison_line =
          if poison_ws? do
            psz = max(total, 1)

            [
              "    _ = external_call[\"memset\", Pointer[UInt8, MutAnyOrigin]](#{buf_var}.ptr(), c_int(255), #{psz})"
            ]
          else
            []
          end

        [
          "    var #{buf_var} = _DfmCpuBuf[UInt8](#{sz_lit}, False)",
          "    if #{buf_var}.addr == 0:",
          "        return -1"
        ] ++ poison_line
      else
        sz_expr = BufferPlan.to_mojo_checked_i64(total, chk_prefix)
        hoisted_exprs = Enum.map(ws_plan.hoisted_offsets, &elem(&1, 0))

        ws_dim_idxs =
          [sz_expr | Enum.map(hoisted_exprs, &BufferPlan.to_mojo_checked_i64(&1, chk_prefix))]
          |> Enum.flat_map(&Ops.used_dim_indices/1)
          |> Enum.uniq()
          |> Enum.sort()

        dim_guard_lines =
          if ws_dim_idxs == [] do
            []
          else
            cond_expr = Enum.map_join(ws_dim_idxs, " or ", &"_dim_#{&1} < 0")
            ["    if #{cond_expr}:", "        return -1"]
          end

        hoisted_lines =
          Enum.flat_map(ws_plan.hoisted_offsets, fn {expr, var_name} ->
            off_expr = BufferPlan.to_mojo_checked_i64(expr, chk_prefix)

            [
              "    var #{var_name} = #{off_expr}",
              "    if #{var_name} < 0 or #{var_name} > #{bytes_var}:",
              "        return -1"
            ]
          end)

        poison_line =
          if poison_ws? do
            [
              "    _ = external_call[\"memset\", Pointer[UInt8, MutAnyOrigin]](#{buf_var}.ptr(), c_int(255), #{bytes_var} if #{bytes_var} > 0 else 1)"
            ]
          else
            []
          end

        dim_guard_lines ++
          [
            "    var #{bytes_var} = #{sz_expr}",
            "    if #{bytes_var} < 0:",
            "        return -1",
            "    var #{buf_var} = _DfmCpuBuf[UInt8](#{bytes_var}, False)",
            "    if #{buf_var}.addr == 0:",
            "        return -1"
          ] ++ poison_line ++ hoisted_lines
      end

    slices = emit_cpu_workspace_slices(top_buffers, ws_plan)

    (alloc_header ++ if(slices == "", do: [], else: [slices]))
    |> Enum.join("\n")
  end

  defp emit_cpu_workspace_slices([], _ws_plan), do: ""

  defp emit_cpu_workspace_slices(buffers, ws_plan) do
    Enum.map_join(buffers, "\n", fn tmp ->
      sc = Types.mojo_scalar(tmp.type)
      off = Map.fetch!(ws_plan.temp_offsets, tmp.node_id)
      emit_cpu_ws_ptr_binding("b_#{tmp.node_id}", sc, off, ws_plan)
    end)
  end

  defp emit_cpu_ws_ptr_binding(var_name, sc, 0, ws_plan) do
    "    var #{var_name} = Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=#{ws_plan.buf_var}.addr)"
  end

  defp emit_cpu_ws_ptr_binding(var_name, sc, off, ws_plan) when is_integer(off) do
    "    var #{var_name} = Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=#{ws_plan.buf_var}.addr + #{off})"
  end

  defp emit_cpu_ws_ptr_binding(var_name, sc, off, ws_plan) do
    off_var = Map.fetch!(ws_plan.offset_vars, off)

    "    var #{var_name} = Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=#{ws_plan.buf_var}.addr + #{off_var})"
  end

  defp emit_cpu_buf_copy(same_id, same_id, _size), do: ""

  defp emit_cpu_buf_copy(src_id, dst_id, size) do
    emit_cpu_buf_copy_ptrs("b_#{src_id}", "b_#{dst_id}", size)
  end

  defp emit_cpu_buf_copy_ptrs(src_ptr, dst_ptr, size) do
    if SymDim.static_eq?(size, 0) do
      ""
    else
      """
          for _cp in range(#{BufferPlan.to_mojo_int(size)}):
              #{dst_ptr}[unsafe_offset=_cp] = #{src_ptr}[unsafe_offset=_cp]
      """
      |> String.trim_trailing()
    end
  end

  defp indent_block("", _prefix), do: ""

  defp indent_block(code, ""), do: code

  defp indent_block(code, prefix) do
    code
    |> String.split("\n")
    |> Enum.map_join("\n", fn
      "" -> ""
      line -> prefix <> line
    end)
  end

  defp term_for_coord(idx_var, ax, dims, strides, target_stride) do
    c = Ops.coord_expr(idx_var, ax, dims, strides)

    if SymDim.static_eq?(target_stride, 1),
      do: c,
      else: "(#{c}) * #{BufferPlan.to_mojo_int(target_stride)}"
  end

  defp emit_cpu_standalone_gemm_helper do
    """
    @no_inline
    def _dfm_cpu_standalone_gemm_tile[dtype: DType, transpose_b: Bool](
        a: Pointer[Scalar[dtype], MutAnyOrigin],
        b: Pointer[Scalar[dtype], MutAnyOrigin],
        c: Pointer[Scalar[dtype], MutAnyOrigin],
        m: Int,
        n: Int,
        k: Int,
        i0: Int,
        j0: Int,
    ):
        comptime ACC_DT = DType.float64 if dtype == DType.float64 else DType.float32
        comptime ACC_SC = Scalar[ACC_DT]
        comptime W = simd_width_of[ACC_DT]()
        comptime NV = 2 if W <= 2 else 1
        comptime NR = NV * W
        comptime MC = 32
        comptime NC_BASE = 32 if ACC_DT == DType.float64 else 64
        comptime NC_CAP = NC_BASE if NC_BASE >= NR else NR
        comptime KC = 32 if ACC_DT == DType.float64 else 64

        var mc = min(MC, m - i0)
        var nc = min(NC_CAP, n - j0)
        if mc <= 0 or nc <= 0:
            return
        var nc_pad = ((nc + NR - 1) // NR) * NR

        var bp = stack_allocation[KC * NC_CAP, ACC_SC]()
        var ap = stack_allocation[4 * KC, ACC_SC]()
        var ct = stack_allocation[MC * NC_CAP, ACC_SC]()

        var ct_len = mc * nc_pad
        var z0 = 0
        while z0 + W <= ct_len:
            ct.unsafe_store[width=W](z0, SIMD[ACC_DT, W](0.0))
            z0 += W
        while z0 < ct_len:
            ct[unsafe_offset=z0] = ACC_SC(0.0)
            z0 += 1

        var k0 = 0
        while k0 < k:
            var kc = min(KC, k - k0)
            comptime if transpose_b:
                for jj in range(nc):
                    var b_row = (j0 + jj) * k + k0
                    for kk in range(kc):
                        bp[unsafe_offset=kk * nc_pad + jj] = ACC_SC(b[unsafe_offset=b_row + kk])
                if nc < nc_pad:
                    for kk in range(kc):
                        var dst_row = kk * nc_pad
                        for jj in range(nc, nc_pad):
                            bp[unsafe_offset=dst_row + jj] = ACC_SC(0.0)
            else:
                for kk in range(kc):
                    var b_row = (k0 + kk) * n + j0
                    var dst_row = kk * nc_pad
                    var jj = 0
                    while jj + W <= nc:
                        bp.unsafe_store[width=W](dst_row + jj, b.unsafe_load[width=W](b_row + jj).cast[ACC_DT]())
                        jj += W
                    while jj < nc:
                        bp[unsafe_offset=dst_row + jj] = ACC_SC(b[unsafe_offset=b_row + jj])
                        jj += 1
                    while jj < nc_pad:
                        bp[unsafe_offset=dst_row + jj] = ACC_SC(0.0)
                        jj += 1

            var ii = 0
            while ii + 4 <= mc:
                for r in range(4):
                    var a_row = (i0 + ii + r) * k + k0
                    var dst_a = r * kc
                    var kk = 0
                    while kk + W <= kc:
                        ap.unsafe_store[width=W](dst_a + kk, a.unsafe_load[width=W](a_row + kk).cast[ACC_DT]())
                        kk += W
                    while kk < kc:
                        ap[unsafe_offset=dst_a + kk] = ACC_SC(a[unsafe_offset=a_row + kk])
                        kk += 1

                var j = 0
                while j < nc_pad:
                    var ct0_off = (ii + 0) * nc_pad + j
                    var ct1_off = (ii + 1) * nc_pad + j
                    var ct2_off = (ii + 2) * nc_pad + j
                    var ct3_off = (ii + 3) * nc_pad + j
                    comptime if NV == 2:
                        var c00 = ct.unsafe_load[width=W](ct0_off)
                        var c01 = ct.unsafe_load[width=W](ct0_off + W)
                        var c10 = ct.unsafe_load[width=W](ct1_off)
                        var c11 = ct.unsafe_load[width=W](ct1_off + W)
                        var c20 = ct.unsafe_load[width=W](ct2_off)
                        var c21 = ct.unsafe_load[width=W](ct2_off + W)
                        var c30 = ct.unsafe_load[width=W](ct3_off)
                        var c31 = ct.unsafe_load[width=W](ct3_off + W)
                        for kk in range(kc):
                            var b_off = kk * nc_pad + j
                            var bv0 = bp.unsafe_load[width=W](b_off)
                            var bv1 = bp.unsafe_load[width=W](b_off + W)
                            var a0 = SIMD[ACC_DT, W](ap[unsafe_offset=kk])
                            var a1 = SIMD[ACC_DT, W](ap[unsafe_offset=kc + kk])
                            var a2 = SIMD[ACC_DT, W](ap[unsafe_offset=2 * kc + kk])
                            var a3 = SIMD[ACC_DT, W](ap[unsafe_offset=3 * kc + kk])
                            c00 = a0.fma(bv0, c00)
                            c01 = a0.fma(bv1, c01)
                            c10 = a1.fma(bv0, c10)
                            c11 = a1.fma(bv1, c11)
                            c20 = a2.fma(bv0, c20)
                            c21 = a2.fma(bv1, c21)
                            c30 = a3.fma(bv0, c30)
                            c31 = a3.fma(bv1, c31)
                        ct.unsafe_store[width=W](ct0_off, c00)
                        ct.unsafe_store[width=W](ct0_off + W, c01)
                        ct.unsafe_store[width=W](ct1_off, c10)
                        ct.unsafe_store[width=W](ct1_off + W, c11)
                        ct.unsafe_store[width=W](ct2_off, c20)
                        ct.unsafe_store[width=W](ct2_off + W, c21)
                        ct.unsafe_store[width=W](ct3_off, c30)
                        ct.unsafe_store[width=W](ct3_off + W, c31)
                    else:
                        var c0 = ct.unsafe_load[width=W](ct0_off)
                        var c1 = ct.unsafe_load[width=W](ct1_off)
                        var c2 = ct.unsafe_load[width=W](ct2_off)
                        var c3 = ct.unsafe_load[width=W](ct3_off)
                        for kk in range(kc):
                            var bv = bp.unsafe_load[width=W](kk * nc_pad + j)
                            var a0 = SIMD[ACC_DT, W](ap[unsafe_offset=kk])
                            var a1 = SIMD[ACC_DT, W](ap[unsafe_offset=kc + kk])
                            var a2 = SIMD[ACC_DT, W](ap[unsafe_offset=2 * kc + kk])
                            var a3 = SIMD[ACC_DT, W](ap[unsafe_offset=3 * kc + kk])
                            c0 = a0.fma(bv, c0)
                            c1 = a1.fma(bv, c1)
                            c2 = a2.fma(bv, c2)
                            c3 = a3.fma(bv, c3)
                        ct.unsafe_store[width=W](ct0_off, c0)
                        ct.unsafe_store[width=W](ct1_off, c1)
                        ct.unsafe_store[width=W](ct2_off, c2)
                        ct.unsafe_store[width=W](ct3_off, c3)
                    j += NR
                ii += 4

            while ii < mc:
                var a_row = (i0 + ii) * k + k0
                var kk0 = 0
                while kk0 + W <= kc:
                    ap.unsafe_store[width=W](kk0, a.unsafe_load[width=W](a_row + kk0).cast[ACC_DT]())
                    kk0 += W
                while kk0 < kc:
                    ap[unsafe_offset=kk0] = ACC_SC(a[unsafe_offset=a_row + kk0])
                    kk0 += 1

                var j = 0
                while j < nc_pad:
                    var ct_off = ii * nc_pad + j
                    comptime if NV == 2:
                        var c0 = ct.unsafe_load[width=W](ct_off)
                        var c1 = ct.unsafe_load[width=W](ct_off + W)
                        for kk in range(kc):
                            var b_off = kk * nc_pad + j
                            var bv0 = bp.unsafe_load[width=W](b_off)
                            var bv1 = bp.unsafe_load[width=W](b_off + W)
                            var av = SIMD[ACC_DT, W](ap[unsafe_offset=kk])
                            c0 = av.fma(bv0, c0)
                            c1 = av.fma(bv1, c1)
                        ct.unsafe_store[width=W](ct_off, c0)
                        ct.unsafe_store[width=W](ct_off + W, c1)
                    else:
                        var c0 = ct.unsafe_load[width=W](ct_off)
                        for kk in range(kc):
                            var bv = bp.unsafe_load[width=W](kk * nc_pad + j)
                            var av = SIMD[ACC_DT, W](ap[unsafe_offset=kk])
                            c0 = av.fma(bv, c0)
                        ct.unsafe_store[width=W](ct_off, c0)
                    j += NR
                ii += 1

            k0 += KC

        for r in range(mc):
            var src_row = r * nc_pad
            var dst_row = (i0 + r) * n + j0
            var jj = 0
            while jj + W <= nc:
                c.unsafe_store[width=W](dst_row + jj, ct.unsafe_load[width=W](src_row + jj).cast[dtype]())
                jj += W
            while jj < nc:
                c[unsafe_offset=dst_row + jj] = Scalar[dtype](ct[unsafe_offset=src_row + jj])
                jj += 1

    @no_inline
    def _dfm_cpu_standalone_gemm[dtype: DType, transpose_b: Bool](
        a: Pointer[Scalar[dtype], MutAnyOrigin],
        b: Pointer[Scalar[dtype], MutAnyOrigin],
        c: Pointer[Scalar[dtype], MutAnyOrigin],
        m: Int,
        n: Int,
        k: Int,
        max_nw: Int,
        par_fn: Int,
        par_ctx: Int,
    ):
        if m <= 0 or n <= 0:
            return
        if k <= 0:
            var mn = m * n
            for z in range(mn):
                c[unsafe_offset=z] = Scalar[dtype](0.0)
            return
        comptime ACC_DT = DType.float64 if dtype == DType.float64 else DType.float32
        comptime W = simd_width_of[ACC_DT]()
        comptime NV = 2 if W <= 2 else 1
        comptime NR = NV * W
        comptime MC = 32
        comptime NC_BASE = 32 if ACC_DT == DType.float64 else 64
        comptime NC_CAP = NC_BASE if NC_BASE >= NR else NR

        var m_tiles = (m + MC - 1) // MC
        var n_tiles = (n + NC_CAP - 1) // NC_CAP
        var total_tiles = m_tiles * n_tiles

        if max_nw <= 1 or par_fn == 0 or total_tiles <= 1 or (m <= 8192 and n <= 8192 and k <= 8192 and m * n * k < 8192):
            for mt in range(m_tiles):
                for nt in range(n_tiles):
                    _dfm_cpu_standalone_gemm_tile[dtype, transpose_b](a, b, c, m, n, k, mt * MC, nt * NC_CAP)
            return

        var ca = stack_allocation[7, Int64]()
        ca[unsafe_offset=0] = Int64(Int(a))
        ca[unsafe_offset=1] = Int64(Int(b))
        ca[unsafe_offset=2] = Int64(Int(c))
        ca[unsafe_offset=3] = Int64(m)
        ca[unsafe_offset=4] = Int64(n)
        ca[unsafe_offset=5] = Int64(k)
        ca[unsafe_offset=6] = Int64(n_tiles)
        var ca_p = ca.unsafe_origin_cast[MutAnyOrigin]()

        def _gemm_cb(s64: Int64, e64: Int64, ua: Pointer[Int64, MutAnyOrigin]):
            var ap = Pointer[Scalar[dtype], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=0]))
            var bp = Pointer[Scalar[dtype], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=1]))
            var cp = Pointer[Scalar[dtype], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=2]))
            var mm = Int(ua[unsafe_offset=3])
            var nn = Int(ua[unsafe_offset=4])
            var kk = Int(ua[unsafe_offset=5])
            var nt_cnt = Int(ua[unsafe_offset=6])
            for tidx in range(Int(s64), Int(e64)):
                var mt = tidx // nt_cnt
                var nt = tidx % nt_cnt
                _dfm_cpu_standalone_gemm_tile[dtype, transpose_b](ap, bp, cp, mm, nn, kk, mt * MC, nt * NC_CAP)

        var nw = min(max_nw, total_tiles)
        _dfm_cpu_par_range(par_fn, par_ctx, total_tiles, 1, nw, _gemm_cb, ca_p)

    @no_inline
    def _dfm_cpu_standalone_bmm[dtype: DType, transpose_b: Bool](
        a: Pointer[Scalar[dtype], MutAnyOrigin],
        b: Pointer[Scalar[dtype], MutAnyOrigin],
        c: Pointer[Scalar[dtype], MutAnyOrigin],
        batch: Int,
        m: Int,
        n: Int,
        k: Int,
        max_nw: Int,
        par_fn: Int,
        par_ctx: Int,
    ):
        if batch <= 0 or m <= 0 or n <= 0:
            return
        if k <= 0:
            var bmn = batch * m * n
            for z in range(bmn):
                c[unsafe_offset=z] = Scalar[dtype](0.0)
            return
        comptime ACC_DT = DType.float64 if dtype == DType.float64 else DType.float32
        comptime W = simd_width_of[ACC_DT]()
        comptime NV = 2 if W <= 2 else 1
        comptime NR = NV * W
        comptime MC = 32
        comptime NC_BASE = 32 if ACC_DT == DType.float64 else 64
        comptime NC_CAP = NC_BASE if NC_BASE >= NR else NR
        comptime EB = size_of[Scalar[dtype]]()

        var m_tiles = (m + MC - 1) // MC
        var n_tiles = (n + NC_CAP - 1) // NC_CAP
        var mn_tiles = m_tiles * n_tiles
        var total_tiles = batch * mn_tiles

        if max_nw <= 1 or par_fn == 0 or total_tiles <= 1 or (batch <= 64 and m <= 8192 and n <= 8192 and k <= 8192 and batch * m * n * k < 8192):
            var a_base = Int(a)
            var b_base = Int(b)
            var c_base = Int(c)
            var a_stride = m * k * EB
            var b_stride = k * n * EB
            var c_stride = m * n * EB
            for bi in range(batch):
                var ap = Pointer[Scalar[dtype], MutAnyOrigin](unsafe_from_address=a_base + bi * a_stride)
                var bp = Pointer[Scalar[dtype], MutAnyOrigin](unsafe_from_address=b_base + bi * b_stride)
                var cp = Pointer[Scalar[dtype], MutAnyOrigin](unsafe_from_address=c_base + bi * c_stride)
                for mt in range(m_tiles):
                    for nt in range(n_tiles):
                        _dfm_cpu_standalone_gemm_tile[dtype, transpose_b](ap, bp, cp, m, n, k, mt * MC, nt * NC_CAP)
            return

        var ca = stack_allocation[8, Int64]()
        ca[unsafe_offset=0] = Int64(Int(a))
        ca[unsafe_offset=1] = Int64(Int(b))
        ca[unsafe_offset=2] = Int64(Int(c))
        ca[unsafe_offset=3] = Int64(m)
        ca[unsafe_offset=4] = Int64(n)
        ca[unsafe_offset=5] = Int64(k)
        ca[unsafe_offset=6] = Int64(n_tiles)
        ca[unsafe_offset=7] = Int64(mn_tiles)
        var ca_p = ca.unsafe_origin_cast[MutAnyOrigin]()

        def _bmm_cb(s64: Int64, e64: Int64, ua: Pointer[Int64, MutAnyOrigin]):
            var a_base = Int(ua[unsafe_offset=0])
            var b_base = Int(ua[unsafe_offset=1])
            var c_base = Int(ua[unsafe_offset=2])
            var mm = Int(ua[unsafe_offset=3])
            var nn = Int(ua[unsafe_offset=4])
            var kk = Int(ua[unsafe_offset=5])
            var nt_cnt = Int(ua[unsafe_offset=6])
            var mn_cnt = Int(ua[unsafe_offset=7])
            var a_stride = mm * kk * EB
            var b_stride = kk * nn * EB
            var c_stride = mm * nn * EB
            for tidx in range(Int(s64), Int(e64)):
                var bi = tidx // mn_cnt
                var rem = tidx % mn_cnt
                var mt = rem // nt_cnt
                var nt = rem % nt_cnt
                var ap = Pointer[Scalar[dtype], MutAnyOrigin](unsafe_from_address=a_base + bi * a_stride)
                var bp = Pointer[Scalar[dtype], MutAnyOrigin](unsafe_from_address=b_base + bi * b_stride)
                var cp = Pointer[Scalar[dtype], MutAnyOrigin](unsafe_from_address=c_base + bi * c_stride)
                _dfm_cpu_standalone_gemm_tile[dtype, transpose_b](ap, bp, cp, mm, nn, kk, mt * MC, nt * NC_CAP)

        var nw = min(max_nw, total_tiles)
        _dfm_cpu_par_range(par_fn, par_ctx, total_tiles, 1, nw, _bmm_cb, ca_p)
    """
    |> String.trim_trailing()
  end

  ## Group-Wise W4A16 / W8A16 Quantization Helpers & Stages

  defp emit_cpu_quant_helpers(graph) do
    stages = Graph.all_stages(graph)
    uses_q? = Enum.any?(stages, &match?({:quant_quantize, _}, &1))
    uses_dq? = Enum.any?(stages, &match?({:quant_dequantize, _}, &1))
    uses_qmm? = Enum.any?(stages, &match?({:quant_matmul, _}, &1))
    uses_gqmm? = Enum.any?(stages, &match?({:gather_quant_matmul, _}, &1))

    [
      if(uses_q?, do: LibQuant.emit_cpu_quant_quantize_helper()),
      if(uses_dq?, do: LibQuant.emit_cpu_quant_dequantize_helper()),
      if(uses_qmm? or uses_gqmm?, do: LibQuant.emit_cpu_quant_matmul_helper()),
      if(uses_gqmm?, do: LibQuant.emit_cpu_gather_quant_matmul_helper())
    ]
    |> Enum.reject(&is_nil/1)
    |> Enum.join("\n\n")
  end

  defp emit_cpu_quant_quantize(st) do
    dt = Types.mojo_dtype(st.type)
    has_bias = if st.mode == :affine, do: "True", else: "False"
    b_buf = if st.biases_node, do: "b_#{st.biases_node}", else: "b_#{st.scales_node}"
    rows_e = BufferPlan.to_mojo_int(st.rows)
    k_e = BufferPlan.to_mojo_int(st.k)

    """
        # stage #{st.id}: quant_quantize W#{st.bits} g#{st.group_size} #{st.mode}
        _dfm_cpu_quant_quantize[#{dt}, #{st.bits}, #{st.group_size}, #{has_bias}](b_#{st.input}, b_#{st.packed_node}, b_#{st.scales_node}, #{b_buf}, #{rows_e}, #{k_e}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx)
    """
    |> String.trim_trailing()
  end

  defp emit_cpu_quant_dequantize(st) do
    dt = Types.mojo_dtype(st.type)
    has_bias = if st.mode == :affine, do: "True", else: "False"
    b_buf = if st.biases, do: "b_#{st.biases}", else: "b_#{st.scales}"
    rows_e = BufferPlan.to_mojo_int(st.rows)
    k_e = BufferPlan.to_mojo_int(st.k)

    """
        # stage #{st.id}: quant_dequantize W#{st.bits} g#{st.group_size} #{st.mode}
        _dfm_cpu_quant_dequantize[#{dt}, #{st.bits}, #{st.group_size}, #{has_bias}](b_#{st.packed}, b_#{st.scales}, #{b_buf}, b_#{st.out_node}, #{rows_e}, #{k_e}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx)
    """
    |> String.trim_trailing()
  end

  defp emit_cpu_quant_matmul(st) do
    xt = Types.mojo_dtype(st.x_type)
    sct = Types.mojo_dtype(st.scale_type)
    ot = Types.mojo_dtype(st.type)
    has_bias = if st.mode == :affine, do: "True", else: "False"
    b_buf = if st.biases, do: "b_#{st.biases}", else: "b_#{st.scales}"
    res_id = Map.get(st, :residual)
    has_res = if res_id, do: "True", else: "False"
    res_buf = if res_id, do: "b_#{res_id}", else: "b_#{st.out_node}"
    m_e = BufferPlan.to_mojo_int(st.m)
    n_e = BufferPlan.to_mojo_int(st.n)
    k_e = BufferPlan.to_mojo_int(st.k)

    """
        # stage #{st.id}: quant_matmul W#{st.bits} g#{st.group_size} #{st.mode}
        if _dfm_cpu_quant_matmul[#{xt}, #{sct}, #{ot}, #{st.bits}, #{st.group_size}, #{has_bias}, #{has_res}](b_#{st.x}, b_#{st.packed}, b_#{st.scales}, #{b_buf}, #{res_buf}, b_#{st.out_node}, #{m_e}, #{n_e}, #{k_e}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx) != 0:
            return -1
    """
    |> String.trim_trailing()
  end

  defp emit_cpu_gather_quant_matmul(st) do
    xt = Types.mojo_dtype(st.x_type)
    sct = Types.mojo_dtype(st.scale_type)
    ot = Types.mojo_dtype(st.type)
    rit = Types.mojo_dtype(st.rhs_idx_type)
    has_lhs_idx = if st.lhs_indices, do: "True", else: "False"
    lit = if st.lhs_indices, do: Types.mojo_dtype(st.lhs_idx_type), else: rit
    has_bias = if st.mode == :affine, do: "True", else: "False"
    x_div_one = if st.x_mode == :per_pair, do: "True", else: "False"
    b_buf = if st.biases, do: "b_#{st.biases}", else: "b_#{st.scales}"
    l_buf = if st.lhs_indices, do: "b_#{st.lhs_indices}", else: "b_#{st.rhs_indices}"
    pairs_e = BufferPlan.to_mojo_int(st.pairs)
    e_e = BufferPlan.to_mojo_int(st.e)
    n_e = BufferPlan.to_mojo_int(st.n)
    k_e = BufferPlan.to_mojo_int(st.k)
    m_lhs_e = BufferPlan.to_mojo_int(st.m_lhs)
    t_dim_e = BufferPlan.to_mojo_int(st.t_dim)

    """
        # stage #{st.id}: gather_quant_matmul W#{st.bits} g#{st.group_size} #{st.mode}
        if _dfm_cpu_gather_quant_matmul[#{xt}, #{sct}, #{ot}, #{rit}, #{lit}, #{st.bits}, #{st.group_size}, #{has_bias}, #{has_lhs_idx}, #{x_div_one}](b_#{st.x}, b_#{st.packed}, b_#{st.scales}, #{b_buf}, b_#{st.rhs_indices}, #{l_buf}, b_#{st.out_node}, #{pairs_e}, #{e_e}, #{n_e}, #{k_e}, #{m_lhs_e}, #{t_dim_e}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx) != 0:
            return -1
    """
    |> String.trim_trailing()
  end
end
