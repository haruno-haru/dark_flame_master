defmodule DarkFlameMaster.Codegen.CPU do
  @moduledoc false

  alias DarkFlameMaster.{Graph, SymDim, Types}
  alias DarkFlameMaster.Codegen.Ops

  @spec generate(Graph.t(), keyword()) :: String.t()
  def generate(%Graph{} = graph, _opts \\ []) do
    math_imports = Ops.required_math_imports(graph)

    math_imports =
      if uses_flash_attention?(graph), do: Enum.uniq(["exp2" | math_imports]), else: math_imports

    bit_imports = Ops.required_bit_imports(graph)
    complex_imports = Ops.required_complex_imports(graph)
    uses_bitcast? = Ops.uses_bitcast?(graph)
    helper_defs = Ops.helper_definitions(graph)
    needs_vectorize? = needs_vectorize?(graph)
    uses_matmul? = uses_linalg_matmul?(graph)
    uses_fused_matmul? = uses_fused_matmul?(graph)
    uses_bmm? = uses_linalg_bmm?(graph)
    uses_tile_tensor? = uses_matmul? or uses_bmm?

    {compiler_body_code, body_code} =
      if graph.parallel_range_eligible? do
        code = emit_parallel_range_body(graph)
        {code, code}
      else
        emit_multistage_body(graph)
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
        do: emit_cpu_bf16_mmla_helper(),
        else: ""

    quant_helpers = emit_cpu_quant_helpers(graph)
    fa_helper = if uses_flash_attention?(graph), do: emit_cpu_flash_attention_helper(), else: ""
    fft_helpers = if uses_fft?(graph), do: emit_cpu_fft_helpers(), else: ""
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
      String.contains?(all_cpu_code, "_DfmCpuBuf[") or
        Regex.match?(~r/(?<![A-Za-z0-9_])_DfmCpuTempArena\(/, compiler_scan_body)

    buf_helper = if uses_cpu_buf?, do: emit_cpu_buf_helper(), else: ""
    all_cpu_code = buf_helper <> "\n" <> all_cpu_code

    needs_cpu_ctx? = needs_cpu_ctx?(graph)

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
  @spec needs_cpu_ctx?(Graph.t()) :: boolean()
  def needs_cpu_ctx?(%Graph{} = graph) do
    uses_linalg_matmul?(graph) or uses_linalg_bmm?(graph)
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

        def __init__(out self, count: Int, zero_init: Bool = True):
            self.addr = _dfm_cpu_alloc_elems[Self.T](count, zero_init)

        def __init__(out self, *, deinit move: Self):
            self.addr = move.addr

        def __deinit__(deinit self):
            _dfm_cpu_free_addr(self.addr)

        def ptr(self) -> Pointer[Self.T, MutAnyOrigin]:
            return Pointer[Self.T, MutAnyOrigin](unsafe_from_address=self.addr)

    struct _DfmCpuTempArena(Movable):
        var addrs_addr: Int
        var count: Int
        var failed: Bool

        def __init__(out self, count: Int):
            self.count = count
            var a = _dfm_cpu_alloc_elems[Int](count, True)
            self.addrs_addr = a
            self.failed = count > 0 and a == 0

        def __init__(out self, *, deinit move: Self):
            self.addrs_addr = move.addrs_addr
            self.count = move.count
            self.failed = move.failed

        def __deinit__(deinit self):
            if self.addrs_addr != 0:
                var p = Pointer[Int, MutAnyOrigin](unsafe_from_address=self.addrs_addr)
                for i in range(self.count):
                    _dfm_cpu_free_addr(p[unsafe_offset=i])
                _dfm_cpu_free_addr(self.addrs_addr)

        def alloc[T: AnyType](mut self, slot: Int, count: Int) -> Pointer[T, MutAnyOrigin]:
            if self.failed:
                return Pointer[T, MutAnyOrigin](unsafe_from_address=1)
            var a = _dfm_cpu_alloc_elems[T](count, True)
            if a == 0:
                self.failed = True
                return Pointer[T, MutAnyOrigin](unsafe_from_address=1)
            var p = Pointer[Int, MutAnyOrigin](unsafe_from_address=self.addrs_addr)
            p[unsafe_offset=slot] = a
            return Pointer[T, MutAnyOrigin](unsafe_from_address=a)
    """
    |> String.trim_trailing()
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

    not SymDim.static_eq?(red_size, 0) and
      st.op in [:sum, :product, :reduce_max, :reduce_min] and
      not Types.complex_type?(st.input_type) and
      not Types.complex_type?(st.type) and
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
      if(uses_eigh_real?, do: emit_cpu_eigh_real_helper()),
      if(uses_eigh_complex?, do: emit_cpu_eigh_complex_helper()),
      if(uses_svd?, do: emit_cpu_svd_real_helper()),
      if(uses_chol?, do: emit_cpu_cholesky_helper()),
      if(uses_lu_factor?, do: emit_cpu_lu_factor_helper()),
      if(uses_solve?, do: emit_cpu_solve_lu_helper()),
      if(uses_det?, do: emit_cpu_det_helper()),
      if(uses_qr?, do: emit_cpu_qr_helper())
    ]
    |> Enum.reject(&is_nil/1)
    |> Enum.join("\n\n")
  end

  defp emit_cpu_eigh_real_helper do
    """
    def _dfm_cpu_eigh_real(
        a: Pointer[Float64, MutAnyOrigin],
        w: Pointer[Float64, MutAnyOrigin],
        v: Pointer[Float64, MutAnyOrigin],
        n: Int,
        max_sweeps: Int,
    ):
        for i in range(n):
            for j in range(n):
                v[unsafe_offset=i * n + j] = Float64(1.0) if i == j else Float64(0.0)
        comptime _TINY = Float64(1.0e-15)
        for _sweep in range(max_sweeps):
            var changed = False
            for p in range(n):
                for q in range(p + 1, n):
                    var apq = a[unsafe_offset=p * n + q]
                    var abs_apq = abs(apq)
                    var app = a[unsafe_offset=p * n + p]
                    var aqq = a[unsafe_offset=q * n + q]
                    var scale = abs(app) + abs(aqq)
                    if abs_apq <= _TINY * (scale if scale > Float64(1.0) else Float64(1.0)):
                        continue
                    changed = True
                    var tau = (aqq - app) / (Float64(2.0) * apq)
                    var t = (
                        Float64(1.0) / (tau + sqrt(Float64(1.0) + tau * tau))
                        if tau >= Float64(0.0)
                        else Float64(-1.0) / (-tau + sqrt(Float64(1.0) + tau * tau))
                    )
                    var c = Float64(1.0) / sqrt(Float64(1.0) + t * t)
                    var s = t * c
                    for k in range(n):
                        if k != p and k != q:
                            var akp = a[unsafe_offset=k * n + p]
                            var akq = a[unsafe_offset=k * n + q]
                            var nkp = c * akp - s * akq
                            var nkq = s * akp + c * akq
                            a[unsafe_offset=k * n + p] = nkp
                            a[unsafe_offset=p * n + k] = nkp
                            a[unsafe_offset=k * n + q] = nkq
                            a[unsafe_offset=q * n + k] = nkq
                        var vkp = v[unsafe_offset=k * n + p]
                        var vkq = v[unsafe_offset=k * n + q]
                        v[unsafe_offset=k * n + p] = c * vkp - s * vkq
                        v[unsafe_offset=k * n + q] = s * vkp + c * vkq
                    a[unsafe_offset=p * n + p] = app - t * apq
                    a[unsafe_offset=q * n + q] = aqq + t * apq
                    a[unsafe_offset=p * n + q] = Float64(0.0)
                    a[unsafe_offset=q * n + p] = Float64(0.0)
            if not changed:
                break
        for i in range(n):
            w[unsafe_offset=i] = a[unsafe_offset=i * n + i]
        for i in range(n):
            var best = i
            var best_abs = abs(w[unsafe_offset=i])
            var best_val = w[unsafe_offset=i]
            for j in range(i + 1, n):
                var cur_abs = abs(w[unsafe_offset=j])
                var cur_val = w[unsafe_offset=j]
                if cur_abs > best_abs or (cur_abs == best_abs and cur_val > best_val):
                    best = j
                    best_abs = cur_abs
                    best_val = cur_val
            if best != i:
                var tw = w[unsafe_offset=i]
                w[unsafe_offset=i] = w[unsafe_offset=best]
                w[unsafe_offset=best] = tw
                for k in range(n):
                    var tv = v[unsafe_offset=k * n + i]
                    v[unsafe_offset=k * n + i] = v[unsafe_offset=k * n + best]
                    v[unsafe_offset=k * n + best] = tv
    """
    |> String.trim_trailing()
  end

  defp emit_cpu_eigh_complex_helper do
    """
    def _dfm_cpu_eigh_complex(
        a: Pointer[ComplexFloat64, MutAnyOrigin],
        w: Pointer[Float64, MutAnyOrigin],
        v: Pointer[ComplexFloat64, MutAnyOrigin],
        n: Int,
        max_sweeps: Int,
    ):
        for i in range(n):
            for j in range(n):
                v[unsafe_offset=i * n + j] = (
                    ComplexFloat64(Float64(1.0), Float64(0.0))
                    if i == j
                    else ComplexFloat64(Float64(0.0), Float64(0.0))
                )
        comptime _TINY = Float64(1.0e-15)
        for _sweep in range(max_sweeps):
            var changed = False
            for p in range(n):
                for q in range(p + 1, n):
                    var apq = a[unsafe_offset=p * n + q]
                    var r = apq.norm()
                    var app = a[unsafe_offset=p * n + p].re
                    var aqq = a[unsafe_offset=q * n + q].re
                    var scale = abs(app) + abs(aqq)
                    if r <= _TINY * (scale if scale > Float64(1.0) else Float64(1.0)):
                        continue
                    changed = True
                    var u_re = apq.re / r
                    var u_im = apq.im / r
                    var tau = (aqq - app) / (Float64(2.0) * r)
                    var t = (
                        Float64(1.0) / (tau + sqrt(Float64(1.0) + tau * tau))
                        if tau >= Float64(0.0)
                        else Float64(-1.0) / (-tau + sqrt(Float64(1.0) + tau * tau))
                    )
                    var c = Float64(1.0) / sqrt(Float64(1.0) + t * t)
                    var s = t * c
                    var cc = ComplexFloat64(c, Float64(0.0))
                    var su = ComplexFloat64(s * u_re, s * u_im)
                    var suc = ComplexFloat64(s * u_re, -s * u_im)
                    for k in range(n):
                        if k != p and k != q:
                            var akp = a[unsafe_offset=k * n + p]
                            var akq = a[unsafe_offset=k * n + q]
                            var nkp = cc * akp - suc * akq
                            var nkq = su * akp + cc * akq
                            a[unsafe_offset=k * n + p] = nkp
                            a[unsafe_offset=p * n + k] = nkp.conj()
                            a[unsafe_offset=k * n + q] = nkq
                            a[unsafe_offset=q * n + k] = nkq.conj()
                        var vkp = v[unsafe_offset=k * n + p]
                        var vkq = v[unsafe_offset=k * n + q]
                        v[unsafe_offset=k * n + p] = cc * vkp - suc * vkq
                        v[unsafe_offset=k * n + q] = su * vkp + cc * vkq
                    a[unsafe_offset=p * n + p] = ComplexFloat64(app - t * r, Float64(0.0))
                    a[unsafe_offset=q * n + q] = ComplexFloat64(aqq + t * r, Float64(0.0))
                    a[unsafe_offset=p * n + q] = ComplexFloat64(Float64(0.0), Float64(0.0))
                    a[unsafe_offset=q * n + p] = ComplexFloat64(Float64(0.0), Float64(0.0))
            if not changed:
                break
        for i in range(n):
            w[unsafe_offset=i] = a[unsafe_offset=i * n + i].re
        for i in range(n):
            var best = i
            var best_abs = abs(w[unsafe_offset=i])
            var best_val = w[unsafe_offset=i]
            for j in range(i + 1, n):
                var cur_abs = abs(w[unsafe_offset=j])
                var cur_val = w[unsafe_offset=j]
                if cur_abs > best_abs or (cur_abs == best_abs and cur_val > best_val):
                    best = j
                    best_abs = cur_abs
                    best_val = cur_val
            if best != i:
                var tw = w[unsafe_offset=i]
                w[unsafe_offset=i] = w[unsafe_offset=best]
                w[unsafe_offset=best] = tw
                for k in range(n):
                    var tv = v[unsafe_offset=k * n + i]
                    v[unsafe_offset=k * n + i] = v[unsafe_offset=k * n + best]
                    v[unsafe_offset=k * n + best] = tv
    """
    |> String.trim_trailing()
  end

  defp emit_cpu_svd_real_helper do
    """
    def _dfm_cpu_svd_real(
        u_work: Pointer[Float64, MutAnyOrigin],
        s_out: Pointer[Float64, MutAnyOrigin],
        v_work: Pointer[Float64, MutAnyOrigin],
        h_w: Pointer[Float64, MutAnyOrigin],
        h_tau: Pointer[Float64, MutAnyOrigin],
        h_dots: Pointer[Float64, MutAnyOrigin],
        rows: Int,
        cols: Int,
        u_cols: Int,
        max_sweeps: Int,
    ):
        for i in range(cols):
            for j in range(cols):
                v_work[unsafe_offset=i * cols + j] = Float64(1.0) if i == j else Float64(0.0)
        comptime _TOL = Float64(1.0e-14)
        for _sweep in range(max_sweeps):
            var changed = False
            for p in range(cols):
                for q in range(p + 1, cols):
                    var alpha = Float64(0.0)
                    var beta = Float64(0.0)
                    var gamma = Float64(0.0)
                    for r in range(rows):
                        var wp = u_work[unsafe_offset=r * u_cols + p]
                        var wq = u_work[unsafe_offset=r * u_cols + q]
                        alpha += wp * wp
                        beta += wq * wq
                        gamma += wp * wq
                    if alpha == Float64(0.0) or beta == Float64(0.0):
                        continue
                    if abs(gamma) <= _TOL * sqrt(alpha * beta):
                        continue
                    changed = True
                    var zeta = (beta - alpha) / (Float64(2.0) * gamma)
                    var t = (
                        Float64(1.0) / (zeta + sqrt(Float64(1.0) + zeta * zeta))
                        if zeta >= Float64(0.0)
                        else Float64(-1.0) / (-zeta + sqrt(Float64(1.0) + zeta * zeta))
                    )
                    var c = Float64(1.0) / sqrt(Float64(1.0) + t * t)
                    var s = t * c
                    for r in range(rows):
                        var wp = u_work[unsafe_offset=r * u_cols + p]
                        var wq = u_work[unsafe_offset=r * u_cols + q]
                        u_work[unsafe_offset=r * u_cols + p] = c * wp - s * wq
                        u_work[unsafe_offset=r * u_cols + q] = s * wp + c * wq
                    for r in range(cols):
                        var vp = v_work[unsafe_offset=r * cols + p]
                        var vq = v_work[unsafe_offset=r * cols + q]
                        v_work[unsafe_offset=r * cols + p] = c * vp - s * vq
                        v_work[unsafe_offset=r * cols + q] = s * vp + c * vq
            if not changed:
                break
        for c in range(cols):
            var sq = Float64(0.0)
            for r in range(rows):
                var v = u_work[unsafe_offset=r * u_cols + c]
                sq += v * v
            s_out[unsafe_offset=c] = sqrt(sq)
        for i in range(cols):
            var best = i
            var best_s = s_out[unsafe_offset=i]
            for j in range(i + 1, cols):
                if s_out[unsafe_offset=j] > best_s:
                    best = j
                    best_s = s_out[unsafe_offset=j]
            if best != i:
                var ts = s_out[unsafe_offset=i]
                s_out[unsafe_offset=i] = s_out[unsafe_offset=best]
                s_out[unsafe_offset=best] = ts
                for r in range(rows):
                    var tu = u_work[unsafe_offset=r * u_cols + i]
                    u_work[unsafe_offset=r * u_cols + i] = u_work[unsafe_offset=r * u_cols + best]
                    u_work[unsafe_offset=r * u_cols + best] = tu
                for r in range(cols):
                    var tv = v_work[unsafe_offset=r * cols + i]
                    v_work[unsafe_offset=r * cols + i] = v_work[unsafe_offset=r * cols + best]
                    v_work[unsafe_offset=r * cols + best] = tv
        var r_rank = 0
        for c in range(cols):
            if s_out[unsafe_offset=c] > Float64(1.0e-30):
                var inv_s = Float64(1.0) / s_out[unsafe_offset=c]
                for r in range(rows):
                    u_work[unsafe_offset=r * u_cols + c] = u_work[unsafe_offset=r * u_cols + c] * inv_s
                r_rank += 1
            else:
                s_out[unsafe_offset=c] = Float64(0.0)
        if r_rank < u_cols:
            if r_rank == 0:
                for r in range(rows):
                    var ru = r * u_cols
                    for c in range(u_cols):
                        u_work[unsafe_offset=ru + c] = Float64(1.0) if r == c else Float64(0.0)
            else:
                for r in range(rows):
                    var ru = r * u_cols
                    var rw = r * r_rank
                    for c in range(r_rank):
                        h_w[unsafe_offset=rw + c] = u_work[unsafe_offset=ru + c]
                for k in range(r_rank):
                    var x0 = h_w[unsafe_offset=k * r_rank + k]
                    var sigma = Float64(0.0)
                    for r in range(k + 1, rows):
                        var vr = h_w[unsafe_offset=r * r_rank + k]
                        sigma += vr * vr
                    if sigma <= Float64(1.0e-30):
                        h_tau[unsafe_offset=k] = Float64(0.0)
                    else:
                        var norm_x = sqrt(x0 * x0 + sigma)
                        var beta = -norm_x if x0 >= Float64(0.0) else norm_x
                        var v0 = x0 - beta
                        var tau = -v0 / beta
                        h_tau[unsafe_offset=k] = tau
                        h_w[unsafe_offset=k * r_rank + k] = beta
                        var inv_v0 = Float64(1.0) / v0
                        for r in range(k + 1, rows):
                            h_w[unsafe_offset=r * r_rank + k] = h_w[unsafe_offset=r * r_rank + k] * inv_v0
                        if k + 1 < r_rank:
                            var rk = k * r_rank
                            for c in range(k + 1, r_rank):
                                h_dots[unsafe_offset=c] = h_w[unsafe_offset=rk + c]
                            for r in range(k + 1, rows):
                                var vr = h_w[unsafe_offset=r * r_rank + k]
                                var rr = r * r_rank
                                for c in range(k + 1, r_rank):
                                    h_dots[unsafe_offset=c] = h_dots[unsafe_offset=c] + vr * h_w[unsafe_offset=rr + c]
                            for c in range(k + 1, r_rank):
                                var sc = tau * h_dots[unsafe_offset=c]
                                h_dots[unsafe_offset=c] = sc
                                h_w[unsafe_offset=rk + c] = h_w[unsafe_offset=rk + c] - sc
                            for r in range(k + 1, rows):
                                var vr = h_w[unsafe_offset=r * r_rank + k]
                                var rr = r * r_rank
                                for c in range(k + 1, r_rank):
                                    h_w[unsafe_offset=rr + c] = h_w[unsafe_offset=rr + c] - h_dots[unsafe_offset=c] * vr
                for r in range(rows):
                    var ru = r * u_cols
                    for c in range(r_rank, u_cols):
                        u_work[unsafe_offset=ru + c] = Float64(1.0) if r == c else Float64(0.0)
                var k = r_rank - 1
                while k >= 0:
                    var tau = h_tau[unsafe_offset=k]
                    if tau != Float64(0.0):
                        var uk = k * u_cols
                        for c in range(r_rank, u_cols):
                            h_dots[unsafe_offset=c] = u_work[unsafe_offset=uk + c]
                        for r in range(k + 1, rows):
                            var vr = h_w[unsafe_offset=r * r_rank + k]
                            var ur = r * u_cols
                            for c in range(r_rank, u_cols):
                                h_dots[unsafe_offset=c] = h_dots[unsafe_offset=c] + vr * u_work[unsafe_offset=ur + c]
                        for c in range(r_rank, u_cols):
                            var sc = tau * h_dots[unsafe_offset=c]
                            h_dots[unsafe_offset=c] = sc
                            u_work[unsafe_offset=uk + c] = u_work[unsafe_offset=uk + c] - sc
                        for r in range(k + 1, rows):
                            var vr = h_w[unsafe_offset=r * r_rank + k]
                            var ur = r * u_cols
                            for c in range(r_rank, u_cols):
                                u_work[unsafe_offset=ur + c] = u_work[unsafe_offset=ur + c] - h_dots[unsafe_offset=c] * vr
                    k -= 1
    """
    |> String.trim_trailing()
  end

  defp emit_cpu_cholesky_helper do
    """
    def _dfm_cpu_cholesky_matrix(l_ptr: Pointer[Float64, MutAnyOrigin], n: Int):
        for i in range(n):
            var ri = i * n
            for j in range(i):
                var rj = j * n
                var acc = Float64(0.0)
                for k in range(j):
                    acc += l_ptr[unsafe_offset=ri + k] * l_ptr[unsafe_offset=rj + k]
                var num = l_ptr[unsafe_offset=ri + j] - acc
                var ljj = l_ptr[unsafe_offset=rj + j]
                if ljj == Float64(0.0) and num == Float64(0.0):
                    l_ptr[unsafe_offset=ri + j] = Float64(0.0)
                else:
                    l_ptr[unsafe_offset=ri + j] = num / ljj
            var dsum = Float64(0.0)
            for k in range(i):
                var lik = l_ptr[unsafe_offset=ri + k]
                dsum += lik * lik
            l_ptr[unsafe_offset=ri + i] = sqrt(l_ptr[unsafe_offset=ri + i] - dsum)
            for j in range(i + 1, n):
                l_ptr[unsafe_offset=ri + j] = Float64(0.0)
    """
    |> String.trim_trailing()
  end

  defp emit_cpu_lu_factor_helper do
    """
    def _dfm_cpu_lu_factor(
        w: Pointer[Float64, MutAnyOrigin],
        perm: Pointer[Int32, MutAnyOrigin],
        n: Int,
    ) -> Float64:
        for i in range(n):
            perm[unsafe_offset=i] = Int32(i)
        var sign = Float64(1.0)
        for k in range(n):
            var piv = k
            var max_v = Float64(-1.0)
            for r in range(k, n):
                var av = abs(w[unsafe_offset=r * n + k])
                if av > max_v:
                    max_v = av
                    piv = r
            if piv != k:
                sign = -sign
                var tp = perm[unsafe_offset=k]
                perm[unsafe_offset=k] = perm[unsafe_offset=piv]
                perm[unsafe_offset=piv] = tp
                var rk = k * n
                var rp = piv * n
                for c in range(n):
                    var tv = w[unsafe_offset=rk + c]
                    w[unsafe_offset=rk + c] = w[unsafe_offset=rp + c]
                    w[unsafe_offset=rp + c] = tv
            var diag = w[unsafe_offset=k * n + k]
            if diag != Float64(0.0):
                var rk = k * n
                for r in range(k + 1, n):
                    var rr = r * n
                    var mult = w[unsafe_offset=rr + k] / diag
                    w[unsafe_offset=rr + k] = mult
                    for c in range(k + 1, n):
                        w[unsafe_offset=rr + c] = w[unsafe_offset=rr + c] - mult * w[unsafe_offset=rk + c]
        return sign
    """
    |> String.trim_trailing()
  end

  defp emit_cpu_solve_lu_helper do
    """
    def _dfm_cpu_solve_lu(
        w: Pointer[Float64, MutAnyOrigin],
        x_work: Pointer[Float64, MutAnyOrigin],
        n: Int,
        k_cols: Int,
    ):
        for k in range(n):
            var ud = w[unsafe_offset=k * n + k]
            if ud == Float64(0.0) or ud != ud:
                var nan_v = Float64(0.0) / Float64(0.0)
                for idx in range(n * k_cols):
                    x_work[unsafe_offset=idx] = nan_v
                return
        for i in range(n):
            var ri = i * n
            var xi = i * k_cols
            for j in range(i):
                var lij = w[unsafe_offset=ri + j]
                var xj = j * k_cols
                for col in range(k_cols):
                    x_work[unsafe_offset=xi + col] = x_work[unsafe_offset=xi + col] - lij * x_work[unsafe_offset=xj + col]
        var i = n - 1
        while i >= 0:
            var ri = i * n
            var xi = i * k_cols
            for j in range(i + 1, n):
                var uij = w[unsafe_offset=ri + j]
                var xj = j * k_cols
                for col in range(k_cols):
                    x_work[unsafe_offset=xi + col] = x_work[unsafe_offset=xi + col] - uij * x_work[unsafe_offset=xj + col]
            var uii = w[unsafe_offset=ri + i]
            for col in range(k_cols):
                x_work[unsafe_offset=xi + col] = x_work[unsafe_offset=xi + col] / uii
            i -= 1
    """
    |> String.trim_trailing()
  end

  defp emit_cpu_det_helper do
    """
    def _dfm_cpu_det_matrix(
        w: Pointer[Float64, MutAnyOrigin],
        perm: Pointer[Int32, MutAnyOrigin],
        n: Int,
    ) -> Float64:
        if n == 0:
            return Float64(1.0)
        if n == 1:
            return w[unsafe_offset=0]
        if n == 2:
            return w[unsafe_offset=0] * w[unsafe_offset=3] - w[unsafe_offset=1] * w[unsafe_offset=2]
        var sign = _dfm_cpu_lu_factor(w, perm, n)
        var s2 = Float64(4294967296.0)
        var s64 = s2 * s2
        var s128 = s64 * s64
        var big = s128 * s128
        var inv_big = Float64(1.0) / big
        var mant = sign
        var exp_2 = 0
        var has_zero = False
        var has_nan = False
        var has_inf = False
        for i in range(n):
            var d = w[unsafe_offset=i * n + i]
            if d != d:
                has_nan = True
            elif d == Float64(0.0):
                has_zero = True
            elif (d - d) != Float64(0.0):
                has_inf = True
                if d < Float64(0.0):
                    mant = -mant
            else:
                while abs(d) >= big:
                    d = d * inv_big
                    exp_2 += 256
                while abs(d) < inv_big:
                    d = d * big
                    exp_2 -= 256
                mant = mant * d
                while abs(mant) >= big:
                    mant = mant * inv_big
                    exp_2 += 256
                while abs(mant) < inv_big and mant != Float64(0.0):
                    mant = mant * big
                    exp_2 -= 256
        if has_nan or (has_inf and has_zero):
            return Float64(0.0) / Float64(0.0)
        if has_zero:
            return Float64(0.0)
        if has_inf:
            return mant * (Float64(1.0) / Float64(0.0))
        var prod = mant
        while exp_2 >= 256 and prod != Float64(0.0) and (prod - prod) == Float64(0.0):
            prod = prod * big
            exp_2 -= 256
        while exp_2 <= -256 and prod != Float64(0.0):
            prod = prod * inv_big
            exp_2 += 256
        return prod
    """
    |> String.trim_trailing()
  end

  defp emit_cpu_qr_helper do
    """
    def _dfm_cpu_qr_matrix(
        r_ptr: Pointer[Float64, MutAnyOrigin],
        q_ptr: Pointer[Float64, MutAnyOrigin],
        tau_ptr: Pointer[Float64, MutAnyOrigin],
        dots_ptr: Pointer[Float64, MutAnyOrigin],
        m: Int,
        n: Int,
        q_cols: Int,
        eps: Float64,
        sqrt_eps: Float64,
        explicit_eps: Bool,
    ):
        var a_max = Float64(0.0)
        for idx in range(m * n):
            var av = abs(r_ptr[unsafe_offset=idx])
            if av > a_max:
                a_max = av
        var steps = n if m > n else (m - 1 if m > 1 else 0)
        var has_skipped = False
        for k in range(steps):
            var sub_max = Float64(0.0)
            for r in range(k + 1, m):
                var av = abs(r_ptr[unsafe_offset=r * n + k])
                if av > sub_max:
                    sub_max = av
            if sub_max < Float64(2.2250738585072014e-308):
                tau_ptr[unsafe_offset=k] = Float64(0.0)
                has_skipped = True
                continue
            var inv_sub = Float64(1.0) / sub_max
            var sub_sigma = Float64(0.0)
            for r in range(k + 1, m):
                var xs = r_ptr[unsafe_offset=r * n + k] * inv_sub
                sub_sigma += xs * xs
            var sqrt_sub_sig = sqrt(sub_sigma)
            var x0 = r_ptr[unsafe_offset=k * n + k]
            var ax0 = abs(x0)
            var s_max = ax0 if ax0 > sub_max else sub_max
            var ref_gate = sqrt_eps if explicit_eps else (sqrt_eps * (s_max if s_max < Float64(1.0) else Float64(1.0)))
            if sub_max < ref_gate and sub_max * sqrt_sub_sig < ref_gate:
                tau_ptr[unsafe_offset=k] = Float64(0.0)
                has_skipped = True
                continue
            var inv_smax = Float64(1.0) / s_max
            var x0_s = x0 * inv_smax
            var sub_s = (sub_max * inv_smax) * sqrt_sub_sig
            var norm_s = sqrt(x0_s * x0_s + sub_s * sub_s)
            var u0 = Float64(0.0)
            var u_scale = Float64(0.0)
            if x0_s <= Float64(0.0):
                var v0_s = x0_s - norm_s
                var t = sub_s / (-v0_s)
                var inv_vn = Float64(1.0) / sqrt(Float64(1.0) + t * t)
                u0 = -inv_vn
                u_scale = (t * inv_vn) / sqrt_sub_sig
            else:
                var ratio = -sub_s / (x0_s + norm_s)
                var inv_vn = Float64(1.0) / sqrt(ratio * ratio + Float64(1.0))
                u0 = ratio * inv_vn
                u_scale = inv_vn / sqrt_sub_sig
            if u0 == Float64(0.0):
                tau_ptr[unsafe_offset=k] = Float64(0.0)
                has_skipped = True
                continue
            tau_ptr[unsafe_offset=k] = u0
            r_ptr[unsafe_offset=k * n + k] = norm_s * s_max
            for r in range(k + 1, m):
                r_ptr[unsafe_offset=r * n + k] = (r_ptr[unsafe_offset=r * n + k] * inv_sub) * u_scale
            var rk = k * n
            if has_skipped:
                for c in range(k):
                    if tau_ptr[unsafe_offset=c] == Float64(0.0):
                        if a_max > Float64(1.0e140):
                            var c_max = abs(u0) * abs(r_ptr[unsafe_offset=rk + c])
                            for r in range(k + 1, m):
                                var avc = abs(r_ptr[unsafe_offset=r * n + k]) * abs(r_ptr[unsafe_offset=r * n + c])
                                if avc > c_max:
                                    c_max = avc
                            if c_max > Float64(1.0e140) and (c_max - c_max) == Float64(0.0):
                                var inv_cm = Float64(1.0) / c_max
                                var dot_s = u0 * (r_ptr[unsafe_offset=rk + c] * inv_cm)
                                for r in range(k + 1, m):
                                    dot_s += r_ptr[unsafe_offset=r * n + k] * (r_ptr[unsafe_offset=r * n + c] * inv_cm)
                                var du0 = (dot_s * u0) * c_max
                                r_ptr[unsafe_offset=rk + c] = (r_ptr[unsafe_offset=rk + c] - du0) - du0
                                for r in range(k + 1, m):
                                    var dur = (dot_s * r_ptr[unsafe_offset=r * n + k]) * c_max
                                    r_ptr[unsafe_offset=r * n + c] = (r_ptr[unsafe_offset=r * n + c] - dur) - dur
                            else:
                                var dot_c = u0 * r_ptr[unsafe_offset=rk + c]
                                for r in range(k + 1, m):
                                    dot_c += r_ptr[unsafe_offset=r * n + k] * r_ptr[unsafe_offset=r * n + c]
                                var du0_c = dot_c * u0
                                r_ptr[unsafe_offset=rk + c] = (r_ptr[unsafe_offset=rk + c] - du0_c) - du0_c
                                for r in range(k + 1, m):
                                    var dur_c = dot_c * r_ptr[unsafe_offset=r * n + k]
                                    r_ptr[unsafe_offset=r * n + c] = (r_ptr[unsafe_offset=r * n + c] - dur_c) - dur_c
                        else:
                            var dot_c = u0 * r_ptr[unsafe_offset=rk + c]
                            for r in range(k + 1, m):
                                dot_c += r_ptr[unsafe_offset=r * n + k] * r_ptr[unsafe_offset=r * n + c]
                            var du0_c = dot_c * u0
                            r_ptr[unsafe_offset=rk + c] = (r_ptr[unsafe_offset=rk + c] - du0_c) - du0_c
                            for r in range(k + 1, m):
                                var dur_c = dot_c * r_ptr[unsafe_offset=r * n + k]
                                r_ptr[unsafe_offset=r * n + c] = (r_ptr[unsafe_offset=r * n + c] - dur_c) - dur_c
            if k + 1 < n:
                if a_max > Float64(1.0e140):
                    for c in range(k + 1, n):
                        var c_max = abs(u0) * abs(r_ptr[unsafe_offset=rk + c])
                        for r in range(k + 1, m):
                            var avc = abs(r_ptr[unsafe_offset=r * n + k]) * abs(r_ptr[unsafe_offset=r * n + c])
                            if avc > c_max:
                                c_max = avc
                        if c_max > Float64(1.0e140) and (c_max - c_max) == Float64(0.0):
                            var inv_cm = Float64(1.0) / c_max
                            var dot_s = u0 * (r_ptr[unsafe_offset=rk + c] * inv_cm)
                            for r in range(k + 1, m):
                                dot_s += r_ptr[unsafe_offset=r * n + k] * (r_ptr[unsafe_offset=r * n + c] * inv_cm)
                            var du0 = (dot_s * u0) * c_max
                            r_ptr[unsafe_offset=rk + c] = (r_ptr[unsafe_offset=rk + c] - du0) - du0
                            for r in range(k + 1, m):
                                var dur = (dot_s * r_ptr[unsafe_offset=r * n + k]) * c_max
                                r_ptr[unsafe_offset=r * n + c] = (r_ptr[unsafe_offset=r * n + c] - dur) - dur
                        else:
                            var dot_c = u0 * r_ptr[unsafe_offset=rk + c]
                            for r in range(k + 1, m):
                                dot_c += r_ptr[unsafe_offset=r * n + k] * r_ptr[unsafe_offset=r * n + c]
                            var du0_c = dot_c * u0
                            r_ptr[unsafe_offset=rk + c] = (r_ptr[unsafe_offset=rk + c] - du0_c) - du0_c
                            for r in range(k + 1, m):
                                var dur_c = dot_c * r_ptr[unsafe_offset=r * n + k]
                                r_ptr[unsafe_offset=r * n + c] = (r_ptr[unsafe_offset=r * n + c] - dur_c) - dur_c
                else:
                    for c in range(k + 1, n):
                        dots_ptr[unsafe_offset=c] = u0 * r_ptr[unsafe_offset=rk + c]
                    for r in range(k + 1, m):
                        var ur = r_ptr[unsafe_offset=r * n + k]
                        var rr = r * n
                        for c in range(k + 1, n):
                            dots_ptr[unsafe_offset=c] = dots_ptr[unsafe_offset=c] + ur * r_ptr[unsafe_offset=rr + c]
                    for c in range(k + 1, n):
                        var du0 = dots_ptr[unsafe_offset=c] * u0
                        r_ptr[unsafe_offset=rk + c] = (r_ptr[unsafe_offset=rk + c] - du0) - du0
                    for r in range(k + 1, m):
                        var ur = r_ptr[unsafe_offset=r * n + k]
                        var rr = r * n
                        for c in range(k + 1, n):
                            var dur = dots_ptr[unsafe_offset=c] * ur
                            r_ptr[unsafe_offset=rr + c] = (r_ptr[unsafe_offset=rr + c] - dur) - dur
        for r in range(m):
            var qr = r * q_cols
            for c in range(q_cols):
                q_ptr[unsafe_offset=qr + c] = Float64(1.0) if r == c else Float64(0.0)
        var k = steps - 1
        while k >= 0:
            var u0 = tau_ptr[unsafe_offset=k]
            if u0 != Float64(0.0) and k < q_cols:
                var qk = k * q_cols
                for c in range(k, q_cols):
                    dots_ptr[unsafe_offset=c] = u0 * q_ptr[unsafe_offset=qk + c]
                for r in range(k + 1, m):
                    var ur = r_ptr[unsafe_offset=r * n + k]
                    var qr = r * q_cols
                    for c in range(k, q_cols):
                        dots_ptr[unsafe_offset=c] = dots_ptr[unsafe_offset=c] + ur * q_ptr[unsafe_offset=qr + c]
                for c in range(k, q_cols):
                    var du0 = dots_ptr[unsafe_offset=c] * u0
                    q_ptr[unsafe_offset=qk + c] = (q_ptr[unsafe_offset=qk + c] - du0) - du0
                for r in range(k + 1, m):
                    var ur = r_ptr[unsafe_offset=r * n + k]
                    var qr = r * q_cols
                    for c in range(k, q_cols):
                        var dur = dots_ptr[unsafe_offset=c] * ur
                        q_ptr[unsafe_offset=qr + c] = (q_ptr[unsafe_offset=qr + c] - dur) - dur
            k -= 1
        var r_eps = eps if explicit_eps else (eps * a_max if a_max < Float64(1.0) else eps)
        for idx in range(m * q_cols):
            if abs(q_ptr[unsafe_offset=idx]) <= eps:
                q_ptr[unsafe_offset=idx] = Float64(0.0)
        for r in range(m):
            var ro = r * n
            for c in range(n):
                if r > c:
                    if c < steps and tau_ptr[unsafe_offset=c] != Float64(0.0):
                        r_ptr[unsafe_offset=ro + c] = Float64(0.0)
                    elif abs(r_ptr[unsafe_offset=ro + c]) <= r_eps:
                        r_ptr[unsafe_offset=ro + c] = Float64(0.0)
                else:
                    if abs(r_ptr[unsafe_offset=ro + c]) <= r_eps:
                        r_ptr[unsafe_offset=ro + c] = Float64(0.0)
    """
    |> String.trim_trailing()
  end

  defp emit_cpu_fft_helpers do
    """
    def _dfm_cpu_fft_radix2(buf: Pointer[ComplexFloat64, MutAnyOrigin], n: Int, sign: Float64):
        comptime _TWO_PI = Float64(6.283185307179586476925286766559)
        var j = 0
        for i in range(1, n):
            var bit = n >> 1
            while (j & bit) != 0:
                j ^= bit
                bit >>= 1
            j ^= bit
            if i < j:
                var tmp = buf[unsafe_offset=i]
                buf[unsafe_offset=i] = buf[unsafe_offset=j]
                buf[unsafe_offset=j] = tmp
        var half = 1
        while half < n:
            var step = half << 1
            var ang_step = (sign * _TWO_PI) / Float64(step)
            for k in range(half):
                var w = ComplexFloat64(Float64(1.0), Float64(0.0))
                if half == 2 and k == 1:
                    w = ComplexFloat64(Float64(0.0), sign)
                elif k != 0:
                    var a = ang_step * Float64(k)
                    w = ComplexFloat64(cos(a), sin(a))
                var blk = 0
                while blk < n:
                    var u = buf[unsafe_offset=blk + k]
                    var v = w * buf[unsafe_offset=blk + k + half]
                    buf[unsafe_offset=blk + k] = u + v
                    buf[unsafe_offset=blk + k + half] = u - v
                    blk += step
            half = step

    def _dfm_cpu_fft_bluestein_m(n: Int) -> Int:
        if n <= 64 or (n & (n - 1)) == 0:
            return 0
        var m = 1
        while m < 2 * n - 1:
            m <<= 1
        return m

    def _dfm_cpu_fft_bluestein_prep(
        w_buf: Pointer[ComplexFloat64, MutAnyOrigin],
        b_buf: Pointer[ComplexFloat64, MutAnyOrigin],
        n: Int,
        m: Int,
        is_inv: Bool,
    ):
        comptime _PI = Float64(3.1415926535897932384626433832795)
        var sign = Float64(1.0) if is_inv else Float64(-1.0)
        for i in range(m):
            b_buf[unsafe_offset=i] = ComplexFloat64(Float64(0.0), Float64(0.0))
        var two_n = 2 * n
        for k in range(n):
            var k2 = (k * k) % two_n
            var ang = (sign * _PI * Float64(k2)) / Float64(n)
            var wk = ComplexFloat64(cos(ang), sin(ang))
            w_buf[unsafe_offset=k] = wk
            var wkc = wk.conj()
            b_buf[unsafe_offset=k] = wkc
            if k > 0:
                b_buf[unsafe_offset=m - k] = wkc
        _dfm_cpu_fft_radix2(b_buf, m, Float64(-1.0))

    def _dfm_cpu_fft_1d(
        in_buf: Pointer[ComplexFloat64, MutAnyOrigin],
        out_buf: Pointer[ComplexFloat64, MutAnyOrigin],
        n: Int,
        is_inv: Bool,
        eps: Float64,
        bl_m: Int,
        bl_w_addr: Int,
        bl_b_addr: Int,
        bl_a_addr: Int,
    ):
        comptime _TWO_PI = Float64(6.283185307179586476925286766559)
        var sign = Float64(1.0) if is_inv else Float64(-1.0)
        if n <= 1:
            if n == 1:
                out_buf[unsafe_offset=0] = in_buf[unsafe_offset=0]
        elif (n & (n - 1)) == 0:
            for i in range(n):
                out_buf[unsafe_offset=i] = in_buf[unsafe_offset=i]
            _dfm_cpu_fft_radix2(out_buf, n, sign)
        elif n <= 64:
            var ang_base = (sign * _TWO_PI) / Float64(n)
            for k in range(n):
                var acc = ComplexFloat64(Float64(0.0), Float64(0.0))
                for j in range(n):
                    var jk = (j * k) % n
                    if jk == 0:
                        acc = acc + in_buf[unsafe_offset=j]
                    else:
                        var a = ang_base * Float64(jk)
                        acc = acc + in_buf[unsafe_offset=j] * ComplexFloat64(cos(a), sin(a))
                out_buf[unsafe_offset=k] = acc
        else:
            var bl_w = Pointer[ComplexFloat64, MutAnyOrigin](unsafe_from_address=bl_w_addr)
            var bl_b = Pointer[ComplexFloat64, MutAnyOrigin](unsafe_from_address=bl_b_addr)
            var bl_a = Pointer[ComplexFloat64, MutAnyOrigin](unsafe_from_address=bl_a_addr)
            for k in range(n):
                bl_a[unsafe_offset=k] = in_buf[unsafe_offset=k] * bl_w[unsafe_offset=k]
            for k in range(n, bl_m):
                bl_a[unsafe_offset=k] = ComplexFloat64(Float64(0.0), Float64(0.0))
            _dfm_cpu_fft_radix2(bl_a, bl_m, Float64(-1.0))
            for i in range(bl_m):
                bl_a[unsafe_offset=i] = bl_a[unsafe_offset=i] * bl_b[unsafe_offset=i]
            _dfm_cpu_fft_radix2(bl_a, bl_m, Float64(1.0))
            var inv_m = Float64(1.0) / Float64(bl_m)
            for k in range(n):
                var c = bl_a[unsafe_offset=k] * bl_w[unsafe_offset=k]
                out_buf[unsafe_offset=k] = ComplexFloat64(c.re * inv_m, c.im * inv_m)
        if is_inv and n > 0:
            var inv_n = Float64(1.0) / Float64(n)
            for k in range(n):
                var cur = out_buf[unsafe_offset=k]
                out_buf[unsafe_offset=k] = ComplexFloat64(cur.re * inv_n, cur.im * inv_n)
        for k in range(n):
            var v = out_buf[unsafe_offset=k]
            if abs(v.re) <= eps:
                v.re = Float64(0.0)
            if abs(v.im) <= eps:
                v.im = Float64(0.0)
            out_buf[unsafe_offset=k] = v
    """
    |> String.trim_trailing()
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

    size_expr = SymDim.to_mojo_int(st.size)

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

    temp_allocs = emit_cpu_arena_allocs(graph.temp_buffers, "_dfm_arena")

    stage_tree =
      Enum.map(graph.stages, fn stage ->
        emit_stage_tree(stage, graph.nodes, buf_map)
      end)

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

    # Keep owning temp arena alive past all stages so ASAP destruction never frees a live pointer.
    temp_keepalives = emit_cpu_arena_keepalive(graph.temp_buffers, "_dfm_arena")

    cpu_ctx_binding =
      if needs_cpu_ctx?(graph) do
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
      uses_linalg_matmul?(graph) or uses_linalg_bmm?(graph) or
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

  defp emit_stage_tree({:cond, st}, all_nodes, buf_map) do
    emit_cond_tree(st, all_nodes, buf_map)
  end

  defp emit_stage_tree({:while, st}, all_nodes, buf_map) do
    emit_while_tree(st, all_nodes, buf_map)
  end

  defp emit_stage_tree(stage, all_nodes, buf_map) do
    raw = emit_stage(stage, all_nodes, buf_map)

    if cpu_dedup_eligible_stage?(stage) do
      case analyze_cpu_stage_dedup(raw, all_nodes) do
        {:ok, info} -> {:cand, raw, info}
        :skip -> {:raw, raw}
      end
    else
      {:raw, raw}
    end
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
        ~r/(?<![A-Za-z0-9_.])(?:inputs|outputs|dims_ptr|num_dims|cpu_ctx_addr|out_\d+|_tmp_buf_\d+|_dfm_arena(?:_\d+)?)(?![A-Za-z0-9_])/,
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
      ptr_off = SymDim.to_mojo_int(elem_off)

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

  defp emit_stage({:conv, st}, all_nodes, _buf_map) do
    emit_conv(st, all_nodes)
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

  defp emit_stage({:dot, st}, all_nodes, _buf_map) do
    if SymDim.static_eq?(st.size, 0) do
      "    # stage #{st.id}: empty dot"
    else
      case classify_float_dot(st) do
        {:gemm_2d, plan} ->
          emit_linalg_gemm_2d(st, plan)

        {:gemm_batched, plan} ->
          emit_linalg_batched_gemm(st, plan)

        :general ->
          cond do
            simple_gemm?(st) -> emit_gemm_2d(st)
            batched_gemm?(st) -> emit_batched_gemm(st)
            true -> emit_general_dot(st, all_nodes)
          end
      end
    end
  end

  defp emit_stage({:dot_fused, st}, all_nodes, _buf_map) do
    emit_linalg_gemm_2d_fused(st, all_nodes)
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

  defp emit_stage({:cond, st}, all_nodes, buf_map) do
    emit_cond(st, all_nodes, buf_map)
  end

  defp emit_stage({:while, st}, all_nodes, buf_map) do
    emit_while(st, all_nodes, buf_map)
  end

  defp emit_stage({:custom_kernel, st}, all_nodes, _buf_map) do
    kname = "_dfm_custom_cpu_#{st.id}_#{st.spec.cpu_symbol}"
    scalar_args = Enum.map(Map.get(st, :scalar_inputs, []), &"b_#{&1}[unsafe_offset=0]")
    dyn_args = Enum.map(st.spec.dynamic_args, &SymDim.to_mojo_i64/1)

    call_args =
      Enum.join(Enum.map(st.inputs ++ st.outputs, &"b_#{&1}") ++ scalar_args ++ dyn_args, ", ")

    zero_stmts =
      Map.get(st.spec, :zero_outputs, [])
      |> Enum.flat_map(fn out_idx ->
        oid = Enum.at(st.outputs, out_idx)
        out_node = Map.fetch!(all_nodes, oid)
        nbytes = Types.byte_size(out_node.shape, out_node.type)

        cond do
          SymDim.static_eq?(nbytes, 0) ->
            []

          SymDim.always_positive?(nbytes) ->
            [
              "    _ = external_call[\"memset\", Pointer[UInt8, MutAnyOrigin]](b_#{oid}.unsafe_bitcast[UInt8](), c_int(0), #{SymDim.to_mojo_int(nbytes)})"
            ]

          true ->
            [
              "    if #{SymDim.to_mojo_int(nbytes)} > 0:\n        _ = external_call[\"memset\", Pointer[UInt8, MutAnyOrigin]](b_#{oid}.unsafe_bitcast[UInt8](), c_int(0), #{SymDim.to_mojo_int(nbytes)})"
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
    size_e = SymDim.to_mojo_int(st.size)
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
    size_e = SymDim.to_mojo_int(st.size)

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

    acc_type =
      if st.op in [:sum, :product] and st.type in [{:f, 16}, {:bf, 16}],
        do: {:f, 32},
        else: Types.compute_type(st.type)

    in_ct = Types.compute_type(st.input_type)

    cast_elem = fn expr ->
      cond do
        st.op in [:all, :any] and Types.complex_type?(st.input_type) ->
          z = Types.format_literal(0.0, Types.complex_component_type(st.input_type))
          "(UInt8(1) if ((#{expr}).re != #{z} or (#{expr}).im != #{z}) else UInt8(0))"

        st.op in [:all, :any] ->
          zero_in = Types.format_literal(0, in_ct)
          "(UInt8(1) if (#{Types.to_compute(expr, st.input_type)}) != #{zero_in} else UInt8(0))"

        true ->
          Types.cast_expr(expr, st.input_type, acc_type)
      end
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
      update = reduce_update(st.op, "_acc", next_val, acc_type)
      out_val = Types.cast_expr("_acc", acc_type, st.type)
      out_sz_e = SymDim.to_mojo_int(st.size)
      red_sz_e = SymDim.to_mojo_int(red_size)

      cond do
        cpu_reduce_parallel_eligible?(st) and contiguous_suffix? and SymDim.static_eq?(st.size, 1) ->
          acc_sc = Types.mojo_scalar(acc_type)
          acc_dt = Types.mojo_dtype(acc_type)

          combine_up =
            reduce_update(st.op, "_acc", "_parts_#{st.id}[unsafe_offset=_pi]", acc_type)

          simd_sum_fast? =
            st.op == :sum and st.input_type == acc_type and acc_type in [{:f, 32}, {:f, 64}]

          worker_inner =
            if simd_sum_fast? do
              """
                      comptime _RW_#{st.id} = simd_width_of[#{acc_dt}]() * 2
                      var _vsum = SIMD[#{acc_dt}, _RW_#{st.id}](0)
                      var _ri = _rs
                      while _ri + _RW_#{st.id} <= _re:
                          _vsum = _vsum + b_#{st.input}.unsafe_load[width=_RW_#{st.id}](_ri)
                          _ri += _RW_#{st.id}
                      var _acc = _vsum.reduce_add()
                      while _ri < _re:
                          _acc = _acc + b_#{st.input}[unsafe_offset=_ri]
                          _ri += 1
              """
              |> String.trim_trailing()
            else
              first_w = cast_elem.("b_#{st.input}[unsafe_offset=_rs]")
              next_w = cast_elem.("b_#{st.input}[unsafe_offset=_ri]")
              up_w = reduce_update(st.op, "_acc", next_w, acc_type)

              """
                      var _acc = #{first_w}
                      for _ri in range(_rs + 1, _re):
                          #{up_w}
              """
              |> String.trim_trailing()
            end

          init_val = reduce_identity(st.op, st.type)

          worker_inner_clean =
            worker_inner
            |> String.split("\n")
            |> Enum.map_join("\n", fn line ->
              trimmed = String.replace_prefix(line, "        ", "")
              "    " <> (trimmed |> String.replace("_rs", "_ws") |> String.replace("_re", "_we"))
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
                  b_#{st.out_node}[unsafe_offset=0] = #{out_val}
                  _ = _parts_buf_#{st.id}^
              elif _rtot_#{st.id} > 0:
                  var _base = 0
                  var _acc = #{first_val}
                  for _r in range(1, _rtot_#{st.id}):
                      #{update}
                  b_#{st.out_node}[unsafe_offset=0] = #{out_val}
              else:
                  b_#{st.out_node}[unsafe_offset=0] = #{init_val}
          """
          |> String.trim_trailing()

        cpu_reduce_parallel_eligible?(st) ->
          simd_row_sum? =
            contiguous_suffix? and st.op == :sum and st.input_type == acc_type and
              acc_type in [{:f, 32}, {:f, 64}]

          acc_dt = Types.mojo_dtype(acc_type)

          row_reduce_body =
            if simd_row_sum? do
              """
                      var _base = _o * _rtot_#{st.id}
                      comptime _RW_#{st.id} = simd_width_of[#{acc_dt}]() * 2
                      var _vsum = SIMD[#{acc_dt}, _RW_#{st.id}](0)
                      var _ri = 0
                      while _ri + _RW_#{st.id} <= _rtot_#{st.id}:
                          _vsum = _vsum + b_#{st.input}.unsafe_load[width=_RW_#{st.id}](_base + _ri)
                          _ri += _RW_#{st.id}
                      var _acc = _vsum.reduce_add()
                      while _ri < _rtot_#{st.id}:
                          _acc = _acc + b_#{st.input}[unsafe_offset=_base + _ri]
                          _ri += 1
                      b_#{st.out_node}[unsafe_offset=_o] = #{out_val}
              """
              |> String.trim_trailing()
            else
              """
                      var _base = #{base_expr}
                      var _acc = #{first_val}
                      for _r in range(1, _rtot_#{st.id}):
                          #{update}
                      b_#{st.out_node}[unsafe_offset=_o] = #{out_val}
              """
              |> String.trim_trailing()
            end

          init_val = reduce_identity(st.op, st.type)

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

          row_par_block =
            emit_inline_par_dispatch(
              "rr_#{st.id}",
              all_nodes,
              [{"_rtot_#{st.id}", :int}],
              row_par_body,
              "_osz_#{st.id}",
              "max(4, _osz_#{st.id} // (_nw_rr_#{st.id} * 8))",
              "min(_dfm_nw, max(1, _osz_#{st.id} // 4))",
              "_osz_#{st.id} >= 64 and _osz_#{st.id} * _rtot_#{st.id} >= 32768",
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
                      b_#{st.out_node}[unsafe_offset=_o] = #{init_val}
          """
          |> String.trim_trailing()

        true ->
          """
          #{header}
              for _o in range(#{out_sz_e}):
                  var _base = #{base_expr}
                  var _acc = #{first_val}
                  for _r in range(1, #{red_sz_e}):
                      #{update}
                  b_#{st.out_node}[unsafe_offset=_o] = #{out_val}
          """
          |> String.trim_trailing()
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
  defp reduce_identity(:reduce_max, {:s, 64}), do: "Int64(-9223372036854775807)"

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
          for _o in range(#{SymDim.to_mojo_int(st.size)}):
              b_#{st.out_node}[unsafe_offset=_o] = #{out_sc}(0)
      """
      |> String.trim_trailing()
    else
      contiguous_suffix? =
        red_axes == Enum.to_list((rank - length(red_axes))..(rank - 1)//1)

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

      cmp_cond = arg_reduce_cmp(st.op, st.tie_break, st.input_type, "_v", "_best_val")
      first_arg = Types.to_compute("b_#{st.input}[unsafe_offset=_base]", st.input_type)
      next_arg = Types.to_compute("b_#{st.input}[unsafe_offset=#{elem_idx_expr}]", st.input_type)

      red_size_e = SymDim.to_mojo_int(red_size)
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
            for _o in range(#{SymDim.to_mojo_int(st.size)}):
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
              for _o in range(#{SymDim.to_mojo_int(st.size)}):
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
              for _o in range(#{SymDim.to_mojo_int(st.size)}):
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

    {red_stmts, out_var} = Ops.emit_reducer_stmts(st.reducer, "_elem", "_acc", "            ")

    """
        # stage #{st.id}: custom reduce axes=#{inspect(red_axes)}
        var _init_#{st.id} = b_#{st.acc}[unsafe_offset=0]
        for _o in range(#{SymDim.to_mojo_int(st.size)}):
            var _base = #{base_expr}
            var _acc = _init_#{st.id}
            for _r in range(#{SymDim.to_mojo_int(red_size)}):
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
        in_d = SymDim.to_mojo_int(Enum.at(in_dims, ax))
        in_s = SymDim.to_mojo_int(Enum.at(in_strides, ax))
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
       "    for _o in range(#{SymDim.to_mojo_int(st.size)}):"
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
        in_d = SymDim.to_mojo_int(Enum.at(in_dims, ax))
        in_s = SymDim.to_mojo_int(Enum.at(in_strides, ax))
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
       "    for _o in range(#{SymDim.to_mojo_int(st.size)}):"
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
        out_d = SymDim.to_mojo_int(Enum.at(out_dims, ax))
        out_s = SymDim.to_mojo_int(Enum.at(out_strides, ax))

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
       "    for _i in range(#{SymDim.to_mojo_int(st.size)}):",
       "        b_#{st.out_node}[unsafe_offset=_i] = _init_#{st.id}",
       "    for _s in range(#{SymDim.to_mojo_int(src_size)}):"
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
        if SymDim.static_eq?(s, 1), do: c, else: "(#{c}) * #{SymDim.to_mojo_int(s)}"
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
        for _s in range(#{SymDim.to_mojo_int(outer_size)}):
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
        _dfm_cpu_cumulative_scan[#{dt}, #{op_code}, #{rev_str}](b_#{st.input}, b_#{st.out_node}, #{SymDim.to_mojo_int(outer)}, #{SymDim.to_mojo_int(scan_len)}, #{SymDim.to_mojo_int(inner)}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx)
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

  defp emit_conv(st, all_nodes) do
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
            "        var _co_per_bg = #{SymDim.to_mojo_int(c_out)} // #{bg}",
            "        var _bg_idx = _co // _co_per_bg",
            "        var _n_in = _bg_idx * #{SymDim.to_mojo_int(n_out)} + _n_out",
            "        var _ci_base = 0"
          ]

        fg > 1 ->
          [
            "        var _co_per_fg = #{SymDim.to_mojo_int(c_out)} // #{fg}",
            "        var _fg_idx = _co // _co_per_fg",
            "        var _n_in = _n_out",
            "        var _ci_base = _fg_idx * #{SymDim.to_mojo_int(c_in_g)}"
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

    in_n_s = SymDim.to_mojo_int(Enum.at(in_strides, in_n_ax))
    in_c_s = SymDim.to_mojo_int(Enum.at(in_strides, in_c_ax))
    ker_o_s = SymDim.to_mojo_int(Enum.at(ker_strides, ker_o_ax))
    ker_i_s = SymDim.to_mojo_int(Enum.at(ker_strides, ker_i_ax))

    sp_loop_lines =
      Enum.flat_map(0..(spatial - 1)//1, fn d ->
        kc = Ops.coord_expr("_ks", d, ker_sp_dims, ker_sp_strides)
        kdil = Enum.at(st.kernel_dilation, d)
        idil = Enum.at(st.input_dilation, d)
        in_ax = Enum.at(in_sp_axes, d)
        ker_ax = Enum.at(ker_sp_axes, d)
        in_d = SymDim.to_mojo_int(Enum.at(in_dims, in_ax))
        in_s = SymDim.to_mojo_int(Enum.at(in_strides, in_ax))
        ker_s = SymDim.to_mojo_int(Enum.at(ker_strides, ker_ax))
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
           "        for _ks in range(#{SymDim.to_mojo_int(ker_sp_size)}):",
           "            var _in_b = True",
           "            var _i_sp = 0",
           "            var _k_sp = 0"
         ] ++
         sp_loop_lines ++
         [
           "            if _in_b:",
           "                for _ci_g in range(#{SymDim.to_mojo_int(c_in_g)}):",
           "                    var _ci = _ci_g",
           "                    _acc = _acc + #{in_val} * #{ker_val}",
           "        b_#{st.out_node}[unsafe_offset=_o] = #{out_val}"
         ])
      |> Enum.join("\n")

    size_e = SymDim.to_mojo_int(st.size)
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
        emit_cpu_conv_dw_gemm(st, info, all_nodes, general_conv)

      {:dx_col2im, info} ->
        emit_cpu_conv_dx_col2im(st, info, all_nodes, general_conv)

      {:im2col_matmul, info} ->
        emit_cpu_conv_im2col_matmul(st, info, all_nodes, general_conv)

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
         ind
       ) do
    dt = Types.mojo_dtype(type)
    b_dims = if transpose_b?, do: [n_dim, k_dim], else: [k_dim, n_dim]
    tb_flag = if transpose_b?, do: "True", else: "False"
    mm_direct = cpu_matmul_call(transpose_b?, "_ctc_#{tag}", "_cta_#{tag}", "_ctb_#{tag}")

    direct_mm_lines = fn inner_ind ->
      """
      #{inner_ind}var _cta_#{tag} = TileTensor(#{a_ptr}, #{SymDim.to_mojo_row_major([m_dim, k_dim])})
      #{inner_ind}var _ctb_#{tag} = TileTensor(#{b_ptr}, #{SymDim.to_mojo_row_major(b_dims)})
      #{inner_ind}var _ctc_#{tag} = TileTensor(#{c_ptr}, #{SymDim.to_mojo_row_major([m_dim, n_dim])})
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
        #{ind}    var _ctaf_#{tag} = TileTensor(_cap_#{tag}, #{SymDim.to_mojo_row_major([m_dim, k_dim])})
        #{ind}    var _ctbf_#{tag} = TileTensor(_cbp_#{tag}, #{SymDim.to_mojo_row_major(b_dims)})
        #{ind}    var _ctcf_#{tag} = TileTensor(_ccp_#{tag}, #{SymDim.to_mojo_row_major([m_dim, n_dim])})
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
        #{ind}    var _ctaf_#{tag} = TileTensor(_cap_#{tag}, #{SymDim.to_mojo_row_major([m_dim, k_dim])})
        #{ind}    var _ctbf_#{tag} = TileTensor(_cbp_#{tag}, #{SymDim.to_mojo_row_major(b_dims)})
        #{ind}    var _ctcf_#{tag} = TileTensor(_ccp_#{tag}, #{SymDim.to_mojo_row_major([m_dim, n_dim])})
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
    n_e = SymDim.to_mojo_int(info.n)
    c_e = SymDim.to_mojo_int(info.c)
    hin_e = SymDim.to_mojo_int(info.h_in)
    win_e = SymDim.to_mojo_int(info.w_in)
    r_e = SymDim.to_mojo_int(info.r)
    s_e = SymDim.to_mojo_int(info.s)
    oh_e = SymDim.to_mojo_int(info.oh)
    ow_e = SymDim.to_mojo_int(info.ow)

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
    n_e = SymDim.to_mojo_int(info.n_batch)
    c_e = SymDim.to_mojo_int(info.c)
    hin_e = SymDim.to_mojo_int(info.h_in)
    win_e = SymDim.to_mojo_int(info.w_in)
    hg_e = SymDim.to_mojo_int(info.h_g)
    wg_e = SymDim.to_mojo_int(info.w_g)
    r_e = SymDim.to_mojo_int(info.r)
    s_e = SymDim.to_mojo_int(info.s)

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

  defp emit_cpu_conv_dw_gemm(st, info, all_nodes, general_conv) do
    sc = Types.mojo_scalar(st.type)
    dt = Types.mojo_dtype(st.type)
    bw = Types.byte_width(st.type)
    zero_sc = Types.format_literal(0, st.type)

    n_e = SymDim.to_mojo_int(info.n_batch)
    g_cnt = info.g_cnt
    ci_g_w = info.c_in_g_w
    ci_tot = info.c_in_total
    co_tot = info.c_out_total
    co_g = info.c_out_g
    hin_e = SymDim.to_mojo_int(info.h_in)
    win_e = SymDim.to_mojo_int(info.w_in)
    hg_e = SymDim.to_mojo_int(info.h_g)
    wg_e = SymDim.to_mojo_int(info.w_g)
    r_e = SymDim.to_mojo_int(info.r)
    s_e = SymDim.to_mojo_int(info.s)
    p_e = SymDim.to_mojo_int(info.p_hw)
    kcol_e = SymDim.to_mojo_int(info.k_col)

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
        "                "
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

  defp emit_cpu_conv_dx_col2im(st, info, all_nodes, general_conv) do
    sc = Types.mojo_scalar(st.type)
    bw = Types.byte_width(st.type)
    n_e = SymDim.to_mojo_int(info.n)
    fg = info.fg
    ci_tot = info.c_in_total
    ci_g = info.c_in_g
    co_tot = info.c_out_total
    co_g = info.c_out_g
    hg_e = SymDim.to_mojo_int(info.h_g)
    wg_e = SymDim.to_mojo_int(info.w_g)
    r_e = SymDim.to_mojo_int(info.r)
    s_e = SymDim.to_mojo_int(info.s)
    oh_e = SymDim.to_mojo_int(info.oh)
    ow_e = SymDim.to_mojo_int(info.ow)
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
        "                "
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

  defp emit_cpu_conv_im2col_matmul(st, info, all_nodes, general_conv) do
    sc = Types.mojo_scalar(st.type)
    dt = Types.mojo_dtype(st.type)
    bw = Types.byte_width(st.type)
    zero_sc = Types.format_literal(0, st.type)

    fg = info.fg
    k_dim_g = SymDim.mul(info.c_in_g, SymDim.mul(info.r, info.s))
    p_dim = SymDim.mul(info.oh, info.ow)

    n_e = SymDim.to_mojo_int(info.n)
    ci_e = SymDim.to_mojo_int(info.c_in_total)
    cig_e = SymDim.to_mojo_int(info.c_in_g)
    co_e = SymDim.to_mojo_int(info.c_out_total)
    cog_e = SymDim.to_mojo_int(info.c_out_g)
    hin_e = SymDim.to_mojo_int(info.h_in)
    win_e = SymDim.to_mojo_int(info.w_in)
    kh_e = SymDim.to_mojo_int(info.r)
    kw_e = SymDim.to_mojo_int(info.s)
    oh_e = SymDim.to_mojo_int(info.oh)
    ow_e = SymDim.to_mojo_int(info.ow)
    kd_e = SymDim.to_mojo_int(k_dim_g)
    p_e = SymDim.to_mojo_int(p_dim)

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
        "                "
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
    m_s = SymDim.to_mojo_int(m)
    n_s = SymDim.to_mojo_int(n_cols)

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
      if b_is_2d?, do: SymDim.to_mojo_int(SymDim.mul(m, n_cols)), else: m_s

    b_load = Types.to_compute("b_#{st.b}[unsafe_offset=#{bx_off.("_i")}]", st.type)
    a_ij = Types.to_compute("b_#{st.a}[unsafe_offset=#{a_off.("_i", "_j")}]", st.type)
    x_j = Types.to_compute("b_#{st.out_node}[unsafe_offset=#{bx_off.("_j")}]", st.type)
    a_ii = Types.to_compute("b_#{st.a}[unsafe_offset=#{a_off.("_i", "_i")}]", st.type)
    x_i = Types.from_compute("_sum / #{a_ii}", st.type)

    """
        # stage #{st.id}: triangular_solve
        for _bc in range(#{SymDim.to_mojo_int(total_cols)}):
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
          if SymDim.static_eq?(s, 1), do: c, else: "(#{c}) * #{SymDim.to_mojo_int(s)}"
        end)

      out_base_terms =
        other_axes
        |> Enum.with_index()
        |> Enum.map(fn {ax, pos} ->
          c = Ops.coord_expr("_s", pos, other_dims, other_strides)
          s = Enum.at(out_strides, ax)
          if SymDim.static_eq?(s, 1), do: c, else: "(#{c}) * #{SymDim.to_mojo_int(s)}"
        end)

      in_base_expr = if in_base_terms == [], do: "0", else: Enum.join(in_base_terms, " + ")
      out_base_expr = if out_base_terms == [], do: "0", else: Enum.join(out_base_terms, " + ")

      n_e = SymDim.to_mojo_int(st.fft_length)
      in_len_e = SymDim.to_mojo_int(in_axis_len)
      in_stride_e = SymDim.to_mojo_int(in_axis_stride)
      out_stride_e = SymDim.to_mojo_int(out_axis_stride)
      outer_e = SymDim.to_mojo_int(outer_size)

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
      n_e = SymDim.to_mojo_int(n)
      batches_e = SymDim.to_mojo_int(num_batches)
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

      m_e = SymDim.to_mojo_int(m)
      n_e = SymDim.to_mojo_int(n)
      batches_e = SymDim.to_mojo_int(num_batches)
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
      n_e = SymDim.to_mojo_int(n)
      batches_e = SymDim.to_mojo_int(num_batches)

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
      n_e = SymDim.to_mojo_int(n)
      batches_e = SymDim.to_mojo_int(num_batches)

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

      n_e = SymDim.to_mojo_int(n)
      k_e = SymDim.to_mojo_int(k_cols)
      batches_e = SymDim.to_mojo_int(num_batches)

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
      n_e = SymDim.to_mojo_int(n)
      batches_e = SymDim.to_mojo_int(num_batches)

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
      m_e = SymDim.to_mojo_int(m)
      n_e = SymDim.to_mojo_int(n)
      batches_e = SymDim.to_mojo_int(num_batches)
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
    rows_e = SymDim.to_mojo_int(st.rows)
    cols_e = SymDim.to_mojo_int(st.cols)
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
  defp cpu_ln_denom_f32_expr({:sym, expr}), do: "Float32(#{SymDim.to_mojo_int(expr)})"

  defp emit_cpu_layer_norm(st, all_nodes) do
    rows_e = SymDim.to_mojo_int(st.rows)
    cols_e = SymDim.to_mojo_int(st.cols)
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
    rows_e = SymDim.to_mojo_int(st.rows)
    cols_e = SymDim.to_mojo_int(st.cols)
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

    """
        # stage #{st.id}: fused CPU online soft Cross-Entropy
        var _rows_#{st.id} = #{rows_e}
        var _cols_#{st.id} = #{cols_e}
        if _rows_#{st.id} > 0 and _cols_#{st.id} > 0:
    #{ces_par_block}
    """
    |> String.trim_trailing()
  end

  defp emit_cpu_cross_entropy_idx(st, all_nodes) do
    rows_e = SymDim.to_mojo_int(st.rows)
    cols_e = SymDim.to_mojo_int(st.cols)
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
                else: ["((#{coord}) * #{SymDim.to_mojo_int(cs_st)})"]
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
    rows_e = SymDim.to_mojo_int(st.rows)
    half_e = SymDim.to_mojo_int(st.half)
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
    dst_last_e = SymDim.to_mojo_int(st.dst_last)
    src_last_e = SymDim.to_mojo_int(st.src_last)

    rows =
      st.shape
      |> Tuple.to_list()
      |> List.delete_at(tuple_size(st.shape) - 1)
      |> Enum.reduce(1, &SymDim.mul(&2, &1))

    rows_e = SymDim.to_mojo_int(rows)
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
                  else: "_sbase + #{SymDim.to_mojo_int(off)} + _c"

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
    rows_e = SymDim.to_mojo_int(st.rows)
    cols_e = SymDim.to_mojo_int(st.cols)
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
            "        var _mbase = (_r // #{SymDim.to_mojo_int(per_batch)}) * _cols_#{st.id}"

          :batch_seq_col ->
            b = elem(in_shape, 0)
            seq_rows = elem(in_shape, tuple_size(in_shape) - 2)
            {:ok, per_batch} = SymDim.div_exact(st.rows, b)

            "        var _mbase = ((_r // #{SymDim.to_mojo_int(per_batch)}) * #{SymDim.to_mojo_int(seq_rows)} + (_r % #{SymDim.to_mojo_int(seq_rows)})) * _cols_#{st.id}"

          :head_seq_col ->
            b = elem(in_shape, 0)
            {:ok, per_batch} = SymDim.div_exact(st.rows, b)
            "        var _mbase = (_r % #{SymDim.to_mojo_int(per_batch)}) * _cols_#{st.id}"

          _ ->
            if st.mask_shape == in_shape do
              "        var _mbase = _base"
            else
              seq_rows = elem(in_shape, tuple_size(in_shape) - 2)
              "        var _mbase = (_r % #{SymDim.to_mojo_int(seq_rows)}) * _cols_#{st.id}"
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
    b_e = SymDim.to_mojo_int(Map.get(st, :batch, 1))
    hq_e = SymDim.to_mojo_int(st.heads)
    hkv_e = SymDim.to_mojo_int(Map.get(st, :kv_heads, st.heads))
    s_q = st.seq
    s_kv = Map.get(st, :kv_seq, s_q)
    sq_e = SymDim.to_mojo_int(s_q)
    skv_e = SymDim.to_mojo_int(s_kv)
    d_e = SymDim.to_mojo_int(st.head_dim)
    bshd_str = if st.layout in [:shd, :bshd], do: "True", else: "False"
    k_tr_str = if Map.get(st, :k_layout) in [:hds, :bhds], do: "True", else: "False"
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
        {SymDim.to_mojo_int(sb), SymDim.to_mojo_int(sh), SymDim.to_mojo_int(sqs)}
      else
        {"0", "0", "0"}
      end

    """
        # stage #{st.id}: fused CPU FlashAttention (#{st.layout}, mask=#{st.mask_kind})
        if _dfm_cpu_flash_attention[#{dt}, #{bshd_str}, #{k_tr_str}, #{causal_str}, #{has_mask_str}, #{mask_batched_str}, #{has_bias_str}, #{bias_dt_str}](b_#{st.q}, b_#{st.k}, b_#{st.v}, #{mask_arg}, #{bias_arg}, b_#{st.out_node}, #{b_e}, #{hq_e}, #{hkv_e}, #{sq_e}, #{skv_e}, #{d_e}, #{scale_lit}, #{mb_s}, #{mh_s}, #{mq_s}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx) != 0:
            return -1
    """
    |> String.trim_trailing()
  end

  defp emit_cpu_flash_attention_helper do
    """
    def _dfm_cpu_flash_attention[
        DT: DType,
        BSHD: Bool,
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
                comptime if BSHD:
                    q_off = ((bi * l_sq + qi) * l_hq + hi) * l_d
                else:
                    q_off = ((bi * l_hq + hi) * l_sq + qi) * l_d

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
                    var v_off: Int
                    comptime if BSHD:
                        var kv_off = ((bi * l_skv + ki) * l_hkv + kv_hi) * l_d
                        k_off = kv_off
                        v_off = kv_off
                    else:
                        v_off = bh_kv_base + ki * l_d
                        k_off = v_off

                    var score = Float32(0.0)
                    comptime if K_TR and not BSHD:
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
                        op[unsafe_offset=q_off + oj] = nan_dt
                else:
                    var inv_l = Float32(1.0) / l_sum
                    var oj = 0
                    while oj + W <= l_d:
                        op.unsafe_store[width=W](q_off + oj, (o_buf.unsafe_load[width=W](oj) * inv_l).cast[DT]())
                        oj += W
                    while oj < l_d:
                        op[unsafe_offset=q_off + oj] = Scalar[DT](o_buf[unsafe_offset=oj] * inv_l)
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

  defp guard_cpu_block_or_zero(block, out_dims, red_dims, out_node, out_size, out_type) do
    if Enum.any?(out_dims, &SymDim.static_eq?(&1, 0)) do
      "    pass"
    else
      red_needed =
        red_dims
        |> Enum.reject(&SymDim.always_positive?/1)
        |> Enum.uniq()

      nbytes = SymDim.mul(out_size, Types.byte_width(out_type))

      memset_line =
        "_ = external_call[\"memset\", Pointer[UInt8, MutAnyOrigin]](b_#{out_node}.unsafe_bitcast[UInt8](), c_int(0), #{SymDim.to_mojo_int(nbytes)})"

      inner =
        cond do
          Enum.any?(red_needed, &SymDim.static_eq?(&1, 0)) ->
            "    " <> memset_line

          red_needed == [] ->
            block

          true ->
            cond_str =
              Enum.map_join(red_needed, " and ", fn e -> "#{SymDim.to_mojo_int(e)} > 0" end)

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

  defp emit_linalg_gemm_2d(st, plan) do
    if SymDim.static_eq?(plan.k, 0) do
      "    # stage #{st.id}: MAX linalg.matmul CPU (zero-K)\n" <>
        guard_cpu_block_or_zero("", [plan.m, plan.n], [0], st.out_node, st.size, st.type)
    else
      dt = Types.mojo_dtype(st.type)
      sc = Types.mojo_scalar(st.type)

      {eff_m, eff_n, eff_k, transpose_b?, a_ptr, b_ptr, c_ptr, prep_lines, post_lines} =
        if plan.swap_ab? do
          {c_prep, c_ptr, c_post} =
            case plan.out_trans do
              {1, tr, tc} ->
                mn_e = SymDim.to_mojo_int(SymDim.max_one(st.size))
                tr_e = SymDim.to_mojo_int(tr)
                tc_e = SymDim.to_mojo_int(tc)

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
                a_sz_e = SymDim.to_mojo_int(SymDim.max_one(Types.shape_size(st.lhs_shape)))
                tb_e = SymDim.to_mojo_int(tb)
                tr_e = SymDim.to_mojo_int(tr)
                tc_e = SymDim.to_mojo_int(tc)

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
                b_sz_e = SymDim.to_mojo_int(SymDim.max_one(Types.shape_size(st.rhs_shape)))
                tb_e = SymDim.to_mojo_int(tb)
                tr_e = SymDim.to_mojo_int(tr)
                tc_e = SymDim.to_mojo_int(tc)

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
        #{ind}var _ta_#{st.id} = TileTensor(#{a_ptr}, #{SymDim.to_mojo_row_major([m, k])})
        #{ind}var _tb_#{st.id} = TileTensor(#{b_ptr}, #{SymDim.to_mojo_row_major(b_dims)})
        #{ind}var _tc_#{st.id} = TileTensor(#{c_ptr}, #{SymDim.to_mojo_row_major([m, n])})
        #{ind}#{direct_call}
        """
        |> String.trim_trailing()
      end

      core_block =
        if st.type in [{:f, 16}, {:bf, 16}] do
          m_e = SymDim.to_mojo_int(m)
          n_e = SymDim.to_mojo_int(n)
          k_e = SymDim.to_mojo_int(k)
          mk_e = SymDim.to_mojo_int(SymDim.mul(m, k))
          kn_e = SymDim.to_mojo_int(SymDim.mul(k, n))
          mn_e = SymDim.to_mojo_int(SymDim.mul(m, n))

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
            #{ind}    var _taf_#{st.id} = TileTensor(_ap_#{st.id}, #{SymDim.to_mojo_row_major([m, k])})
            #{ind}    var _tbf_#{st.id} = TileTensor(_bp_#{st.id}, #{SymDim.to_mojo_row_major(b_dims)})
            #{ind}    var _tcf_#{st.id} = TileTensor(_cp_#{st.id}, #{SymDim.to_mojo_row_major([m, n])})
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

      full_block =
        (prep_lines ++ [core_block] ++ post_lines)
        |> Enum.join("\n")
        |> guard_cpu_block_or_zero([plan.m, plan.n], [plan.k], st.out_node, st.size, st.type)

      "    # stage #{st.id}: MAX linalg.matmul CPU\n" <> full_block
    end
  end

  defp emit_linalg_gemm_2d_fused(st, all_nodes) do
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
      #{ind}var _ta_#{st.id} = TileTensor(b_#{dot.lhs}, #{SymDim.to_mojo_row_major([m, k])})
      #{ind}var _tb_#{st.id} = TileTensor(b_#{dot.rhs}, #{SymDim.to_mojo_row_major(b_dims)})
      #{ind}var _tc_#{st.id} = TileTensor(b_#{st.out_node}, #{SymDim.to_mojo_row_major([m, n])})
      #{ind}#{direct_call}
      """
      |> String.trim_trailing()
    end

    header = "    # stage #{st.id}: MAX linalg.matmul + fused epilogue CPU"

    dt_out = Types.mojo_dtype(dot.type)
    m_e0 = SymDim.to_mojo_int(m)
    n_e0 = SymDim.to_mojo_int(n)
    k_e0 = SymDim.to_mojo_int(k)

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
      if dot.type in [{:f, 16}, {:bf, 16}] do
        dt = Types.mojo_dtype(dot.type)
        m_e = m_e0
        n_e = n_e0
        k_e = k_e0
        mk_e = SymDim.to_mojo_int(SymDim.mul(m, k))
        kn_e = SymDim.to_mojo_int(SymDim.mul(k, n))
        mn_e = SymDim.to_mojo_int(SymDim.mul(m, n))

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
          #{ind}    var _taf_#{st.id} = TileTensor(_ap_#{st.id}, #{SymDim.to_mojo_row_major([m, k])})
          #{ind}    var _tbf_#{st.id} = TileTensor(_bp_#{st.id}, #{SymDim.to_mojo_row_major(b_dims)})
          #{ind}    var _tcf_#{st.id} = TileTensor(_cp_#{st.id}, #{SymDim.to_mojo_row_major([m, n])})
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

    call_block =
      cond do
        SymDim.static_eq?(m, 0) or SymDim.static_eq?(n, 0) ->
          "    pass"

        SymDim.static_eq?(k, 0) ->
          zero_k_ep_block
          |> guard_cpu_block([m, n])

        SymDim.always_positive?(k) ->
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

  defp emit_linalg_batched_gemm(st, plan) do
    if SymDim.static_eq?(plan.k, 0) do
      "    # stage #{st.id}: MAX linalg.bmm CPU (zero-K)\n" <>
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
            a_sz_e = SymDim.to_mojo_int(SymDim.max_one(Types.shape_size(st.lhs_shape)))
            tb_e = SymDim.to_mojo_int(tb)
            tr_e = SymDim.to_mojo_int(tr)
            tc_e = SymDim.to_mojo_int(tc)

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
            b_sz_e = SymDim.to_mojo_int(SymDim.max_one(Types.shape_size(st.rhs_shape)))
            tb_e = SymDim.to_mojo_int(tb)
            tr_e = SymDim.to_mojo_int(tr)
            tc_e = SymDim.to_mojo_int(tc)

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
        #{ind}var _ta_#{st.id} = TileTensor(#{a_ptr}, #{SymDim.to_mojo_row_major([batch_total, m, k])})
        #{ind}var _tb_#{st.id} = TileTensor(#{b_ptr}, #{SymDim.to_mojo_row_major(b_dims)})
        #{ind}var _tc_#{st.id} = TileTensor(b_#{st.out_node}, #{SymDim.to_mojo_row_major([batch_total, m, n])})
        #{ind}#{bmm_call}
        """
        |> String.trim_trailing()
      end

      core_block =
        if st.type in [{:f, 16}, {:bf, 16}] do
          b_e = SymDim.to_mojo_int(batch_total)
          m_e = SymDim.to_mojo_int(m)
          n_e = SymDim.to_mojo_int(n)
          k_e = SymDim.to_mojo_int(k)
          mk_e = SymDim.to_mojo_int(SymDim.mul(m, k))
          kn_e = SymDim.to_mojo_int(SymDim.mul(k, n))
          mn_e = SymDim.to_mojo_int(SymDim.mul(m, n))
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
                  var _taf = TileTensor(_ap, #{SymDim.to_mojo_row_major([m, k])})
                  var _tbf = TileTensor(_bp, #{SymDim.to_mojo_row_major(b_dims_2d)})
                  var _tcf = TileTensor(_cp, #{SymDim.to_mojo_row_major([m, n])})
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
            #{ind}    var _taf_#{st.id} = TileTensor(_ap_#{st.id}, #{SymDim.to_mojo_row_major([m, k])})
            #{ind}    var _tbf_#{st.id} = TileTensor(_bp_#{st.id}, #{SymDim.to_mojo_row_major(b_dims_2d)})
            #{ind}    var _tcf_#{st.id} = TileTensor(_cp_#{st.id}, #{SymDim.to_mojo_row_major([m, n])})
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

      "    # stage #{st.id}: MAX linalg.bmm CPU\n" <> full_block
    end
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
    b_e = SymDim.to_mojo_int(batch_total)
    m_e = SymDim.to_mojo_int(m)
    k_e = SymDim.to_mojo_int(k)
    n_e = SymDim.to_mojo_int(n)
    mk_e = SymDim.to_mojo_int(SymDim.mul(m, k))
    kn_e = SymDim.to_mojo_int(SymDim.mul(k, n))
    mn_e = SymDim.to_mojo_int(SymDim.mul(m, n))
    bmn_e = SymDim.to_mojo_int(SymDim.mul(batch_total, SymDim.mul(m, n)))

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

    size_e = SymDim.to_mojo_int(st.size)
    c_size_e = SymDim.to_mojo_int(c_size)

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
    size_e = SymDim.to_mojo_int(st.size)

    last_two_swap? =
      rank >= 2 and st.axes == Enum.to_list(0..(rank - 3)//1) ++ [rank - 1, rank - 2]

    cond do
      last_two_swap? ->
        batch = in_dims |> Enum.take(rank - 2) |> Enum.reduce(1, &SymDim.mul(&2, &1))
        m = Enum.at(in_dims, rank - 2)
        n = Enum.at(in_dims, rank - 1)
        b_e = SymDim.to_mojo_int(batch)
        m_e = SymDim.to_mojo_int(m)
        n_e = SymDim.to_mojo_int(n)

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
        in_d = SymDim.to_mojo_int(Enum.at(in_dims, ax))
        len = SymDim.to_mojo_int(Enum.at(st.lengths, ax))
        max_s = "max(0, #{in_d} - #{len})"

        case spec do
          {:static, s} ->
            {nil, {:static, s}}

          {:clamped_static, v} ->
            var = "_sl_#{st.id}_#{ax}"
            {"    var #{var} = min(max(#{SymDim.to_mojo_int(v)}, 0), #{max_s})", {:var, var}}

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
                SymDim.static_eq?(s, 0) and SymDim.static_eq?(step, 1) -> c
                SymDim.static_eq?(s, 0) -> "(#{c}) * #{SymDim.to_mojo_int(step)}"
                SymDim.static_eq?(step, 1) -> "(#{SymDim.to_mojo_int(s)} + (#{c}))"
                true -> "(#{SymDim.to_mojo_int(s)} + (#{c}) * #{SymDim.to_mojo_int(step)})"
              end

            {:var, var} ->
              if SymDim.static_eq?(step, 1),
                do: "(#{var} + (#{c}))",
                else: "(#{var} + (#{c}) * #{SymDim.to_mojo_int(step)})"
          end

        if SymDim.static_eq?(in_stride, 1),
          do: coord,
          else: "(#{coord}) * #{SymDim.to_mojo_int(in_stride)}"
      end)

    src_expr = if src_terms == [], do: "0", else: Enum.join(src_terms, " + ")
    preamble = start_preambles |> Enum.reject(&is_nil/1) |> Enum.join("\n")

    lines =
      [
        "    # stage #{st.id}: slice",
        if(preamble != "", do: preamble),
        "    for _o in range(#{SymDim.to_mojo_int(st.size)}):",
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
      size_e = SymDim.to_mojo_int(st.size)
      slice_size = Types.shape_size(st.slice_shape)
      slice_size_e = SymDim.to_mojo_int(slice_size)

      start_decls =
        st.starts
        |> Enum.with_index()
        |> Enum.map(fn {spec, ax} ->
          td = SymDim.to_mojo_int(Enum.at(out_dims, ax))
          sd = SymDim.to_mojo_int(Enum.at(slice_dims, ax))
          max_s = "max(0, #{td} - #{sd})"

          case spec do
            {:static, v} ->
              "    var _ps_#{st.id}_#{ax} = min(max(#{SymDim.to_mojo_int(v)}, 0), #{max_s})"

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
                else: "_ps_#{st.id}_#{ax} * #{SymDim.to_mojo_int(os)}"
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
              if SymDim.static_eq?(os, 1), do: coord, else: "#{coord} * #{SymDim.to_mojo_int(os)}"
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
          if MapSet.member?(rev_set, ax), do: "(#{SymDim.to_mojo_int(d)} - 1 - (#{c}))", else: c

        s = Enum.at(strides, ax)
        if SymDim.static_eq?(s, 1), do: coord, else: "(#{coord}) * #{SymDim.to_mojo_int(s)}"
      end)

    src_expr = if src_terms == [], do: "0", else: Enum.join(src_terms, " + ")

    """
        # stage #{st.id}: reverse axes=#{inspect(st.axes)}
        for _o in range(#{SymDim.to_mojo_int(st.size)}):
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
          in_d = SymDim.to_mojo_int(Enum.at(in_dims, ax))
          in_s = SymDim.to_mojo_int(Enum.at(in_strides, ax))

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
         "    for _o in range(#{SymDim.to_mojo_int(st.size)}):",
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
        else: "_o // #{SymDim.to_mojo_int(slice_elems)}"

    rem_expr =
      if rem_axes == [],
        do: nil,
        else: "_o % #{SymDim.to_mojo_int(slice_elems)}"

    idx_lines =
      st.axes
      |> Enum.with_index()
      |> Enum.map(fn {ax, j} ->
        in_d = SymDim.to_mojo_int(Enum.at(in_dims, ax))
        in_s = SymDim.to_mojo_int(Enum.at(in_strides, ax))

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
          else: "        _src_flat += (#{c}) * #{SymDim.to_mojo_int(in_s)}"
      end)

    ([
       "    # stage #{st.id}: gather axes=#{inspect(st.axes)}",
       "    for _o in range(#{SymDim.to_mojo_int(st.size)}):",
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
        out_d = SymDim.to_mojo_int(Enum.at(out_dims, ax))
        out_s = SymDim.to_mojo_int(Enum.at(out_strides, ax))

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
        if SymDim.static_eq?(s, 1), do: c, else: "(#{c}) * #{SymDim.to_mojo_int(s)}"
      end)

    rem_off = if rem_terms == [], do: "0", else: Enum.join(rem_terms, " + ")

    upd_idx =
      if SymDim.static_eq?(slice_elems, 1),
        do: "_u",
        else: "_u * #{SymDim.to_mojo_int(slice_elems)} + _r"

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
       "    for _i in range(#{SymDim.to_mojo_int(st.size)}):",
       "        b_#{st.out_node}[unsafe_offset=_i] = b_#{st.target}[unsafe_offset=_i]",
       "    for _u in range(#{SymDim.to_mojo_int(n_updates)}):",
       "        var _ok = True",
       "        var _base = 0"
     ] ++
       idx_lines ++
       [
         "        if _ok:",
         "            for _r in range(#{SymDim.to_mojo_int(slice_elems)}):",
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
                do: "(#{c} + #{SymDim.to_mojo_int(axis_offset)})",
                else: c

            os = Enum.at(out_strides, ax)

            if SymDim.static_eq?(os, 1),
              do: shifted,
              else: "(#{shifted}) * #{SymDim.to_mojo_int(os)}"
          end)

        dst_expr = if dst_terms == [], do: "0", else: Enum.join(dst_terms, " + ")
        val_expr = Types.cast_expr("b_#{inp.id}[unsafe_offset=_i]", inp.type, st.type)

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

  ## Control Flow (:cond and :while)

  defp emit_cond_tree(st, all_nodes, buf_map) do
    header = {:raw, "    # stage #{st.id}: cond (#{length(st.clauses)} clause(s))"}
    body = emit_cond_chain_tree(st.clauses, st.else_sub, st.outputs, all_nodes, buf_map, 0)
    {:join, "\n", [header, body]}
  end

  defp emit_cond_chain_tree([], else_sub, out_ids, all_nodes, buf_map, depth) do
    pad = String.duplicate("    ", depth)
    branch_tree = emit_cpu_subgraph_tree(else_sub, out_ids, all_nodes, buf_map)
    {:indent, pad, branch_tree}
  end

  defp emit_cond_chain_tree([clause | rest], else_sub, out_ids, all_nodes, buf_map, depth) do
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

    pred_allocs = {:raw, emit_cpu_local_allocs(clause.pred_sub.local_buffers)}
    pred_stages = emit_cpu_stage_list_tree(clause.pred_sub.stages, all_nodes, buf_map)
    pred_keepalives = {:raw, emit_cpu_local_keepalives(clause.pred_sub.local_buffers)}

    pred_tree =
      {:join, "\n",
       [
         pred_allocs,
         pred_stages,
         {:raw, "    var _cpred_#{pred_id} = #{pred_expr}"},
         pred_keepalives
       ]}

    then_tree = emit_cpu_subgraph_tree(clause.branch_sub, out_ids, all_nodes, buf_map)
    else_tree = emit_cond_chain_tree(rest, else_sub, out_ids, all_nodes, buf_map, depth + 1)

    {:join, "\n",
     [
       {:indent, pad, pred_tree},
       {:raw, "#{pad}    if _cpred_#{pred_id}:"},
       {:indent, pad <> "    ", then_tree},
       {:raw, "#{pad}    else:"},
       else_tree
     ]}
  end

  defp emit_while_tree(st, all_nodes, buf_map) do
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

    all_bufs =
      (st.state_buffers ++ st.cond_sub.local_buffers ++ st.body_sub.local_buffers)
      |> Enum.uniq_by(& &1.node_id)

    allocs = {:raw, emit_cpu_local_allocs(all_bufs)}
    keepalives = {:raw, emit_cpu_local_keepalives(all_bufs)}

    init_copies =
      Enum.zip(st.init_ids, st.state_ids)
      |> Enum.map(fn {init_id, sid} ->
        node = Map.fetch!(all_nodes, sid)
        emit_cpu_buf_copy(init_id, sid, Types.shape_size(node.shape))
      end)
      |> Enum.reject(&(&1 == ""))
      |> Enum.join("\n")

    cond_stages = emit_cpu_stage_list_tree(st.cond_sub.stages, all_nodes, buf_map)
    body_stages = emit_cpu_stage_list_tree(st.body_sub.stages, all_nodes, buf_map)

    step_pairs = Enum.zip(st.body_sub.output_ids, st.state_ids)

    {_written, war_srcs} =
      Enum.reduce(step_pairs, {MapSet.new(), MapSet.new()}, fn {bout_id, sid}, {written, conf} ->
        conf =
          if bout_id != sid and MapSet.member?(written, bout_id),
            do: MapSet.put(conf, bout_id),
            else: conf

        written = if bout_id != sid, do: MapSet.put(written, sid), else: written
        {written, conf}
      end)

    war_list = war_srcs |> MapSet.to_list() |> Enum.sort()

    {swap_allocs, swap_stage_copies, swap_keepalives} =
      if war_list == [] do
        {"", "", ""}
      else
        alloc_lines =
          Enum.flat_map(war_list, fn src_id ->
            node = Map.fetch!(all_nodes, src_id)
            sc = Types.mojo_scalar(node.type)
            cnt = SymDim.to_mojo_int(SymDim.max_one(Types.shape_size(node.shape)))

            [
              "    var _wswap_buf_#{st.id}_#{src_id} = _DfmCpuBuf[#{sc}](#{cnt}, False)",
              "    if _wswap_buf_#{st.id}_#{src_id}.addr == 0:",
              "        return -1",
              "    var _wswap_#{st.id}_#{src_id} = _wswap_buf_#{st.id}_#{src_id}.ptr()"
            ]
          end)
          |> Enum.join("\n")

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

        keep_lines =
          war_list
          |> Enum.map_join("\n", fn src_id -> "    _ = _wswap_buf_#{st.id}_#{src_id}^" end)

        {alloc_lines, stage_lines, keep_lines}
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
       {:raw, out_copies},
       {:raw, swap_keepalives},
       keepalives
     ]}
  end

  defp emit_cpu_subgraph_tree(sub, target_out_ids, all_nodes, buf_map) do
    allocs = emit_cpu_local_allocs(sub.local_buffers)
    stages = emit_cpu_stage_list_tree(sub.stages, all_nodes, buf_map)

    copies =
      Enum.zip(sub.output_ids, target_out_ids)
      |> Enum.map(fn {src_id, dst_id} ->
        node = Map.fetch!(all_nodes, dst_id)
        emit_cpu_buf_copy(src_id, dst_id, Types.shape_size(node.shape))
      end)
      |> Enum.reject(&(&1 == ""))
      |> Enum.join("\n")

    keepalives = emit_cpu_local_keepalives(sub.local_buffers)

    parts = [
      {:raw, allocs},
      stages,
      {:raw, copies},
      {:raw, keepalives}
    ]

    if allocs == "" and sub.stages == [] and copies == "" and keepalives == "" do
      {:raw, "    pass"}
    else
      {:join, "\n", parts}
    end
  end

  defp emit_cpu_stage_list_tree(stages, all_nodes, buf_map) do
    {:join, "\n", Enum.map(stages, &emit_stage_tree(&1, all_nodes, buf_map))}
  end

  defp emit_cond(st, all_nodes, buf_map) do
    header = "    # stage #{st.id}: cond (#{length(st.clauses)} clause(s))"
    body = emit_cond_chain(st.clauses, st.else_sub, st.outputs, all_nodes, buf_map, 0)
    header <> "\n" <> body
  end

  defp emit_cond_chain([], else_sub, out_ids, all_nodes, buf_map, depth) do
    pad = String.duplicate("    ", depth)
    branch_code = emit_cpu_subgraph(else_sub, out_ids, all_nodes, buf_map)
    indent_block(branch_code, pad)
  end

  defp emit_cond_chain([clause | rest], else_sub, out_ids, all_nodes, buf_map, depth) do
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

    pred_allocs = emit_cpu_local_allocs(clause.pred_sub.local_buffers)
    pred_stages = emit_cpu_stage_list(clause.pred_sub.stages, all_nodes, buf_map)
    pred_keepalives = emit_cpu_local_keepalives(clause.pred_sub.local_buffers)

    pred_code =
      [
        pred_allocs,
        pred_stages,
        "    var _cpred_#{pred_id} = #{pred_expr}",
        pred_keepalives
      ]
      |> Enum.reject(&(&1 == ""))
      |> Enum.join("\n")

    then_code = emit_cpu_subgraph(clause.branch_sub, out_ids, all_nodes, buf_map)
    else_code = emit_cond_chain(rest, else_sub, out_ids, all_nodes, buf_map, depth + 1)

    [
      indent_block(pred_code, pad),
      "#{pad}    if _cpred_#{pred_id}:",
      indent_block(then_code, pad <> "    "),
      "#{pad}    else:",
      else_code
    ]
    |> Enum.reject(&(&1 == ""))
    |> Enum.join("\n")
  end

  defp emit_while(st, all_nodes, buf_map) do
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

    all_bufs =
      (st.state_buffers ++ st.cond_sub.local_buffers ++ st.body_sub.local_buffers)
      |> Enum.uniq_by(& &1.node_id)

    allocs = emit_cpu_local_allocs(all_bufs)
    keepalives = emit_cpu_local_keepalives(all_bufs)

    init_copies =
      Enum.zip(st.init_ids, st.state_ids)
      |> Enum.map(fn {init_id, sid} ->
        node = Map.fetch!(all_nodes, sid)
        emit_cpu_buf_copy(init_id, sid, Types.shape_size(node.shape))
      end)
      |> Enum.reject(&(&1 == ""))
      |> Enum.join("\n")

    cond_stages = emit_cpu_stage_list(st.cond_sub.stages, all_nodes, buf_map)
    body_stages = emit_cpu_stage_list(st.body_sub.stages, all_nodes, buf_map)

    step_copies =
      Enum.zip(st.body_sub.output_ids, st.state_ids)
      |> Enum.map(fn {bout_id, sid} ->
        node = Map.fetch!(all_nodes, sid)
        emit_cpu_buf_copy(bout_id, sid, Types.shape_size(node.shape))
      end)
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
      [
        indent_block(cond_stages, "    "),
        "        if #{cond_break_expr}:",
        "            break",
        indent_block(body_stages, "    "),
        indent_block(step_copies, "    ")
      ]
      |> Enum.reject(&(&1 == ""))
      |> Enum.join("\n")

    [
      "    # stage #{st.id}: while (#{length(st.state_ids)} state tensor(s))",
      allocs,
      init_copies,
      "    while True:",
      loop_body,
      out_copies,
      keepalives
    ]
    |> Enum.reject(&(&1 == ""))
    |> Enum.join("\n")
  end

  defp emit_cpu_subgraph(sub, target_out_ids, all_nodes, buf_map) do
    allocs = emit_cpu_local_allocs(sub.local_buffers)
    stages = emit_cpu_stage_list(sub.stages, all_nodes, buf_map)

    copies =
      Enum.zip(sub.output_ids, target_out_ids)
      |> Enum.map(fn {src_id, dst_id} ->
        node = Map.fetch!(all_nodes, dst_id)
        emit_cpu_buf_copy(src_id, dst_id, Types.shape_size(node.shape))
      end)
      |> Enum.reject(&(&1 == ""))
      |> Enum.join("\n")

    keepalives = emit_cpu_local_keepalives(sub.local_buffers)

    [allocs, stages, copies, keepalives]
    |> Enum.reject(&(&1 == ""))
    |> Enum.join("\n")
    |> case do
      "" -> "    pass"
      code -> code
    end
  end

  defp emit_cpu_stage_list(stages, all_nodes, buf_map) do
    Enum.map_join(stages, "\n", &emit_stage(&1, all_nodes, buf_map))
  end

  defp emit_cpu_local_allocs([]), do: ""

  defp emit_cpu_local_allocs([first | _] = buffers) do
    emit_cpu_arena_allocs(buffers, "_dfm_arena_#{first.node_id}")
  end

  defp emit_cpu_local_keepalives([]), do: ""

  defp emit_cpu_local_keepalives([first | _] = buffers) do
    emit_cpu_arena_keepalive(buffers, "_dfm_arena_#{first.node_id}")
  end

  defp emit_cpu_arena_allocs([], _arena_name), do: ""

  defp emit_cpu_arena_allocs(buffers, arena_name) do
    n = length(buffers)

    alloc_lines =
      buffers
      |> Enum.with_index()
      |> Enum.map(fn {tmp, slot} ->
        sc = Types.mojo_scalar(tmp.type)
        cnt = SymDim.to_mojo_int(SymDim.max_one(tmp.size))
        "    var b_#{tmp.node_id} = #{arena_name}.alloc[#{sc}](#{slot}, #{cnt})"
      end)

    (["    var #{arena_name} = _DfmCpuTempArena(#{n})"] ++
       alloc_lines ++
       ["    if #{arena_name}.failed:", "        return -1"])
    |> Enum.join("\n")
  end

  defp emit_cpu_arena_keepalive([], _arena_name), do: ""

  defp emit_cpu_arena_keepalive(_buffers, arena_name) do
    "    _ = #{arena_name}^"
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
          for _cp in range(#{SymDim.to_mojo_int(size)}):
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
      else: "(#{c}) * #{SymDim.to_mojo_int(target_stride)}"
  end

  defp emit_cpu_bf16_mmla_helper do
    """
    def _dfm_cpu_bf16_mmla_matmul[transpose_b: Bool](
        a: Pointer[BFloat16, MutAnyOrigin],
        b: Pointer[BFloat16, MutAnyOrigin],
        c: Pointer[BFloat16, MutAnyOrigin],
        m: Int,
        n: Int,
        k: Int,
        max_nw: Int,
        par_fn: Int,
        par_ctx: Int,
    ) raises:
        comptime if CompilationTarget.has_neon() and not CompilationTarget.is_macos():
            comptime if CompilationTarget._has_feature["bf16"]():
                if m <= 0 or n <= 0 or k <= 0:
                    return
                var k_pad = (k + 3) & ~3
                var k_steps = k_pad >> 2
                var n_blocks = (n + 7) >> 3
                var m_blocks = (m + 3) >> 2
                var nw = max(1, max_nw)

                var bp_raw = alloc(Layout[BFloat16](length=n_blocks * k_steps * 32)).unsafe_leak()
                var bp = Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=Int(bp_raw))
                var ap_raw = alloc(Layout[BFloat16](length=m_blocks * k_steps * 16)).unsafe_leak()
                var ap = Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=Int(ap_raw))

                var total_pack = n_blocks + m_blocks
                var pack_args = stack_allocation[9, Int64]()
                pack_args[unsafe_offset=0] = Int64(Int(a))
                pack_args[unsafe_offset=1] = Int64(Int(b))
                pack_args[unsafe_offset=2] = Int64(Int(ap))
                pack_args[unsafe_offset=3] = Int64(Int(bp))
                pack_args[unsafe_offset=4] = Int64(m)
                pack_args[unsafe_offset=5] = Int64(n)
                pack_args[unsafe_offset=6] = Int64(k)
                pack_args[unsafe_offset=7] = Int64(k_steps)
                pack_args[unsafe_offset=8] = Int64(n_blocks)
                var pack_args_p = Pointer[Int64, MutAnyOrigin](unsafe_from_address=Int(pack_args))

                def _pack_cb(ps64: Int64, pe64: Int64, ua: Pointer[Int64, MutAnyOrigin]):
                    var a_p = Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=0]))
                    var b_p = Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=1]))
                    var ap_p = Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=2]))
                    var bp_p = Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=3]))
                    var mm = Int(ua[unsafe_offset=4])
                    var nn = Int(ua[unsafe_offset=5])
                    var kk_tot = Int(ua[unsafe_offset=6])
                    var ks_tot = Int(ua[unsafe_offset=7])
                    var nb_tot = Int(ua[unsafe_offset=8])
                    for idx in range(Int(ps64), Int(pe64)):
                        if idx < nb_tot:
                            var nb = idx
                            var n0 = nb * 8
                            var dst_block = nb * ks_tot * 32
                            for ks in range(ks_tot):
                                var k0 = ks * 4
                                var dst = dst_block + ks * 32
                                comptime if transpose_b:
                                    for p in range(4):
                                        var c0 = n0 + p * 2
                                        var c1 = c0 + 1
                                        var d = dst + p * 8
                                        if c1 < nn and k0 + 3 < kk_tot:
                                            bp_p.unsafe_store[width=4](d, b_p.unsafe_load[width=4](c0 * kk_tot + k0))
                                            bp_p.unsafe_store[width=4](d + 4, b_p.unsafe_load[width=4](c1 * kk_tot + k0))
                                        else:
                                            for t in range(4):
                                                var kk = k0 + t
                                                bp_p[unsafe_offset=d + t] = b_p[unsafe_offset=c0 * kk_tot + kk] if (c0 < nn and kk < kk_tot) else BFloat16(0.0)
                                                bp_p[unsafe_offset=d + 4 + t] = b_p[unsafe_offset=c1 * kk_tot + kk] if (c1 < nn and kk < kk_tot) else BFloat16(0.0)
                                else:
                                    if n0 + 7 < nn and k0 + 3 < kk_tot:
                                        var r0 = b_p.unsafe_load[width=8]((k0 + 0) * nn + n0)
                                        var r1 = b_p.unsafe_load[width=8]((k0 + 1) * nn + n0)
                                        var r2 = b_p.unsafe_load[width=8]((k0 + 2) * nn + n0)
                                        var r3 = b_p.unsafe_load[width=8]((k0 + 3) * nn + n0)
                                        for p in range(4):
                                            var d = dst + p * 8
                                            var j0 = p * 2
                                            var j1 = j0 + 1
                                            bp_p.unsafe_store[width=8](
                                                d,
                                                SIMD[DType.bfloat16, 8](
                                                    r0[j0], r1[j0], r2[j0], r3[j0],
                                                    r0[j1], r1[j1], r2[j1], r3[j1],
                                                ),
                                            )
                                    else:
                                        for p in range(4):
                                            var c0 = n0 + p * 2
                                            var c1 = c0 + 1
                                            var d = dst + p * 8
                                            for t in range(4):
                                                var kk = k0 + t
                                                var row = kk * nn
                                                bp_p[unsafe_offset=d + t] = b_p[unsafe_offset=row + c0] if (c0 < nn and kk < kk_tot) else BFloat16(0.0)
                                                bp_p[unsafe_offset=d + 4 + t] = b_p[unsafe_offset=row + c1] if (c1 < nn and kk < kk_tot) else BFloat16(0.0)
                        else:
                            var mb = idx - nb_tot
                            var r0 = mb * 4
                            var dst_block = mb * ks_tot * 16
                            for ks in range(ks_tot):
                                var k0 = ks * 4
                                var d = dst_block + ks * 16
                                if r0 + 3 < mm and k0 + 3 < kk_tot:
                                    ap_p.unsafe_store[width=4](d, a_p.unsafe_load[width=4](r0 * kk_tot + k0))
                                    ap_p.unsafe_store[width=4](d + 4, a_p.unsafe_load[width=4]((r0 + 1) * kk_tot + k0))
                                    ap_p.unsafe_store[width=4](d + 8, a_p.unsafe_load[width=4]((r0 + 2) * kk_tot + k0))
                                    ap_p.unsafe_store[width=4](d + 12, a_p.unsafe_load[width=4]((r0 + 3) * kk_tot + k0))
                                else:
                                    for rr in range(4):
                                        var r = r0 + rr
                                        for t in range(4):
                                            var kk = k0 + t
                                            ap_p[unsafe_offset=d + rr * 4 + t] = a_p[unsafe_offset=r * kk_tot + kk] if (r < mm and kk < kk_tot) else BFloat16(0.0)

                _dfm_cpu_par_range(par_fn, par_ctx, total_pack, 1, min(nw, total_pack), _pack_cb, pack_args_p)

                var m_tiles = (m_blocks + 1) >> 1
                var n_tiles = (n_blocks + 3) >> 2
                var total_tiles = m_tiles * n_tiles

                var gemm_args = stack_allocation[9, Int64]()
                gemm_args[unsafe_offset=0] = Int64(Int(ap))
                gemm_args[unsafe_offset=1] = Int64(Int(bp))
                gemm_args[unsafe_offset=2] = Int64(Int(c))
                gemm_args[unsafe_offset=3] = Int64(m)
                gemm_args[unsafe_offset=4] = Int64(n)
                gemm_args[unsafe_offset=5] = Int64(k_steps)
                gemm_args[unsafe_offset=6] = Int64(m_blocks)
                gemm_args[unsafe_offset=7] = Int64(n_blocks)
                gemm_args[unsafe_offset=8] = Int64(n_tiles)
                var gemm_args_p = Pointer[Int64, MutAnyOrigin](unsafe_from_address=Int(gemm_args))

                def _gemm_cb(ts64: Int64, te64: Int64, ua: Pointer[Int64, MutAnyOrigin]):
                    var ap_p = Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=0]))
                    var bp_p = Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=1]))
                    var c_p = Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=2]))
                    var mm = Int(ua[unsafe_offset=3])
                    var nn = Int(ua[unsafe_offset=4])
                    var ks_tot = Int(ua[unsafe_offset=5])
                    var mb_tot = Int(ua[unsafe_offset=6])
                    var nb_tot = Int(ua[unsafe_offset=7])
                    var nt_tot = Int(ua[unsafe_offset=8])
                    for tid in range(Int(ts64), Int(te64)):
                        var mt = tid // nt_tot
                        var nt = tid % nt_tot
                        var mb_s = mt * 2
                        var mb_e = min(mb_tot, mb_s + 2)
                        var nb_s = nt * 4
                        var nb_e = min(nb_tot, nb_s + 4)

                        for mb in range(mb_s, mb_e):
                            var a_base = mb * ks_tot * 16
                            var r0 = mb * 4
                            for nb in range(nb_s, nb_e):
                                var b_base = nb * ks_tot * 32
                                var c0 = nb * 8
                                var c00 = SIMD[DType.float32, 4](0.0)
                                var c01 = SIMD[DType.float32, 4](0.0)
                                var c02 = SIMD[DType.float32, 4](0.0)
                                var c03 = SIMD[DType.float32, 4](0.0)
                                var c10 = SIMD[DType.float32, 4](0.0)
                                var c11 = SIMD[DType.float32, 4](0.0)
                                var c12 = SIMD[DType.float32, 4](0.0)
                                var c13 = SIMD[DType.float32, 4](0.0)

                                var ao = a_base
                                var bo = b_base
                                for _ in range(ks_tot):
                                    var a0 = ap_p.unsafe_load[width=8](ao)
                                    var a1 = ap_p.unsafe_load[width=8](ao + 8)
                                    var b0 = bp_p.unsafe_load[width=8](bo)
                                    var b1 = bp_p.unsafe_load[width=8](bo + 8)
                                    var b2 = bp_p.unsafe_load[width=8](bo + 16)
                                    var b3 = bp_p.unsafe_load[width=8](bo + 24)
                                    c00 = llvm_intrinsic["llvm.aarch64.neon.bfmmla", SIMD[DType.float32, 4]](c00, a0, b0)
                                    c01 = llvm_intrinsic["llvm.aarch64.neon.bfmmla", SIMD[DType.float32, 4]](c01, a0, b1)
                                    c02 = llvm_intrinsic["llvm.aarch64.neon.bfmmla", SIMD[DType.float32, 4]](c02, a0, b2)
                                    c03 = llvm_intrinsic["llvm.aarch64.neon.bfmmla", SIMD[DType.float32, 4]](c03, a0, b3)
                                    c10 = llvm_intrinsic["llvm.aarch64.neon.bfmmla", SIMD[DType.float32, 4]](c10, a1, b0)
                                    c11 = llvm_intrinsic["llvm.aarch64.neon.bfmmla", SIMD[DType.float32, 4]](c11, a1, b1)
                                    c12 = llvm_intrinsic["llvm.aarch64.neon.bfmmla", SIMD[DType.float32, 4]](c12, a1, b2)
                                    c13 = llvm_intrinsic["llvm.aarch64.neon.bfmmla", SIMD[DType.float32, 4]](c13, a1, b3)
                                    ao += 16
                                    bo += 32

                                if r0 + 3 < mm and c0 + 7 < nn:
                                    var row0 = r0 * nn + c0
                                    c_p.unsafe_store[width=8](row0, SIMD[DType.float32, 8](c00[0], c00[1], c01[0], c01[1], c02[0], c02[1], c03[0], c03[1]).cast[DType.bfloat16]())
                                    c_p.unsafe_store[width=8](row0 + nn, SIMD[DType.float32, 8](c00[2], c00[3], c01[2], c01[3], c02[2], c02[3], c03[2], c03[3]).cast[DType.bfloat16]())
                                    c_p.unsafe_store[width=8](row0 + 2 * nn, SIMD[DType.float32, 8](c10[0], c10[1], c11[0], c11[1], c12[0], c12[1], c13[0], c13[1]).cast[DType.bfloat16]())
                                    c_p.unsafe_store[width=8](row0 + 3 * nn, SIMD[DType.float32, 8](c10[2], c10[3], c11[2], c11[3], c12[2], c12[3], c13[2], c13[3]).cast[DType.bfloat16]())
                                else:
                                    for rr in range(4):
                                        var r = r0 + rr
                                        if r < mm:
                                            var top = rr < 2
                                            var lo_idx = (rr & 1) * 2
                                            var v0 = c00 if top else c10
                                            var v1 = c01 if top else c11
                                            var v2 = c02 if top else c12
                                            var v3 = c03 if top else c13
                                            var rbase = r * nn + c0
                                            if c0 + 0 < nn: c_p[unsafe_offset=rbase + 0] = BFloat16(v0[lo_idx])
                                            if c0 + 1 < nn: c_p[unsafe_offset=rbase + 1] = BFloat16(v0[lo_idx + 1])
                                            if c0 + 2 < nn: c_p[unsafe_offset=rbase + 2] = BFloat16(v1[lo_idx])
                                            if c0 + 3 < nn: c_p[unsafe_offset=rbase + 3] = BFloat16(v1[lo_idx + 1])
                                            if c0 + 4 < nn: c_p[unsafe_offset=rbase + 4] = BFloat16(v2[lo_idx])
                                            if c0 + 5 < nn: c_p[unsafe_offset=rbase + 5] = BFloat16(v2[lo_idx + 1])
                                            if c0 + 6 < nn: c_p[unsafe_offset=rbase + 6] = BFloat16(v3[lo_idx])
                                            if c0 + 7 < nn: c_p[unsafe_offset=rbase + 7] = BFloat16(v3[lo_idx + 1])

                _dfm_cpu_par_range(par_fn, par_ctx, total_tiles, 1, min(nw, total_tiles), _gemm_cb, gemm_args_p)
                bp_raw.unsafe_free()
                ap_raw.unsafe_free()
            else:
                raise Error("_dfm_cpu_bf16_mmla_matmul requires ARM64 bf16 feature")
        else:
            raise Error("_dfm_cpu_bf16_mmla_matmul requires non-macOS ARM64 NEON target")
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
      if(uses_q?, do: emit_cpu_quant_quantize_helper()),
      if(uses_dq?, do: emit_cpu_quant_dequantize_helper()),
      if(uses_qmm? or uses_gqmm?, do: emit_cpu_quant_matmul_helper()),
      if(uses_gqmm?, do: emit_cpu_gather_quant_matmul_helper())
    ]
    |> Enum.reject(&is_nil/1)
    |> Enum.join("\n\n")
  end

  defp emit_cpu_quant_quantize_helper do
    """
    def _dfm_cpu_quant_quantize[
        T: DType,
        BITS: Int,
        GROUP_SIZE: Int,
        HAS_BIAS: Bool,
    ](
        w_ptr: Pointer[Scalar[T], MutAnyOrigin],
        packed_ptr: Pointer[UInt32, MutAnyOrigin],
        s_ptr: Pointer[Scalar[T], MutAnyOrigin],
        b_ptr: Pointer[Scalar[T], MutAnyOrigin],
        rows: Int,
        k: Int,
        max_nw: Int,
        par_fn: Int,
        par_ctx: Int,
    ):
        var nw = max(1, max_nw)
        var pa = stack_allocation[5, Int64]()
        pa[unsafe_offset=0] = Int64(Int(w_ptr))
        pa[unsafe_offset=1] = Int64(Int(packed_ptr))
        pa[unsafe_offset=2] = Int64(Int(s_ptr))
        pa[unsafe_offset=3] = Int64(Int(b_ptr))
        pa[unsafe_offset=4] = Int64(k)
        var pa_p = Pointer[Int64, MutAnyOrigin](unsafe_from_address=Int(pa))

        def _q_cb(rs64: Int64, re64: Int64, ua: Pointer[Int64, MutAnyOrigin]):
            comptime PACK_FACTOR = 32 // BITS
            comptime Q_MAX = (1 << BITS) - 1
            comptime HALF = 1 << (BITS - 1)
            comptime Q_POS_MAX = HALF - 1
            var wp = Pointer[Scalar[T], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=0]))
            var pp = Pointer[UInt32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=1]))
            var sp = Pointer[Scalar[T], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=2]))
            var bp = Pointer[Scalar[T], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=3]))
            var kk = Int(ua[unsafe_offset=4])
            var num_groups = kk // GROUP_SIZE
            var k_words = kk // PACK_FACTOR
            var words_per_group = GROUP_SIZE // PACK_FACTOR
            for r in range(Int(rs64), Int(re64)):
                var row_w_base = r * kk
                var row_g_base = r * num_groups
                var row_p_base = r * k_words
                for g in range(num_groups):
                    var g_start = row_w_base + g * GROUP_SIZE
                    var g_off = row_g_base + g
                    var sc_eff = Float32(1.0)
                    var bi_eff = Float32(0.0)

                    comptime if HAS_BIAS:
                        var w_min = Float32(wp[unsafe_offset=g_start])
                        var w_max = w_min
                        for i in range(1, GROUP_SIZE):
                            var v = Float32(wp[unsafe_offset=g_start + i])
                            if v < w_min:
                                w_min = v
                            if v > w_max:
                                w_max = v
                        var raw_s = (w_max - w_min) / Float32(Q_MAX)
                        var sc_t = Scalar[T](Float32(1.0) if raw_s == Float32(0.0) else raw_s)
                        var bi_t = Scalar[T](w_min)
                        sp[unsafe_offset=g_off] = sc_t
                        bp[unsafe_offset=g_off] = bi_t
                        var sc_f = Float32(sc_t)
                        sc_eff = Float32(1.0) if sc_f == Float32(0.0) else sc_f
                        bi_eff = Float32(bi_t)
                    else:
                        var max_abs = Float32(0.0)
                        for i in range(GROUP_SIZE):
                            var av = abs(Float32(wp[unsafe_offset=g_start + i]))
                            if av > max_abs:
                                max_abs = av
                        var raw_s = max_abs / Float32(Q_POS_MAX)
                        var sc_t = Scalar[T](Float32(1.0) if raw_s == Float32(0.0) else raw_s)
                        sp[unsafe_offset=g_off] = sc_t
                        var sc_f = Float32(sc_t)
                        sc_eff = Float32(1.0) if sc_f == Float32(0.0) else sc_f

                    var p_base = row_p_base + g * words_per_group
                    for w_i in range(words_per_group):
                        var word = UInt32(0)
                        var elem_base = g_start + w_i * PACK_FACTOR
                        for j in range(PACK_FACTOR):
                            var fv = Float32(wp[unsafe_offset=elem_base + j])
                            var q_int: Int
                            comptime if HAS_BIAS:
                                var scaled = (fv - bi_eff) / sc_eff
                                q_int = Int(scaled + Float32(0.5)) if scaled >= Float32(0.0) else -Int(-scaled + Float32(0.5))
                            else:
                                var scaled = fv / sc_eff
                                var r_int = Int(scaled + Float32(0.5)) if scaled >= Float32(0.0) else -Int(-scaled + Float32(0.5))
                                q_int = r_int + HALF
                            if q_int < 0:
                                q_int = 0
                            elif q_int > Q_MAX:
                                q_int = Q_MAX
                            word |= UInt32(q_int) << UInt32(j * BITS)
                        pp[unsafe_offset=p_base + w_i] = word

        if rows >= 32 and nw > 1:
            var csize = max(4, (rows + nw * 4 - 1) // (nw * 4))
            _dfm_cpu_par_range(par_fn, par_ctx, rows, csize, min(nw, (rows + csize - 1) // csize), _q_cb, pa_p)
        else:
            _q_cb(0, Int64(rows), pa_p)
    """
    |> String.trim_trailing()
  end

  defp emit_cpu_quant_dequantize_helper do
    """
    def _dfm_cpu_quant_dequantize[
        T: DType,
        BITS: Int,
        GROUP_SIZE: Int,
        HAS_BIAS: Bool,
    ](
        packed_ptr: Pointer[UInt32, MutAnyOrigin],
        s_ptr: Pointer[Scalar[T], MutAnyOrigin],
        b_ptr: Pointer[Scalar[T], MutAnyOrigin],
        dst_ptr: Pointer[Scalar[T], MutAnyOrigin],
        rows: Int,
        k: Int,
        max_nw: Int,
        par_fn: Int,
        par_ctx: Int,
    ):
        var nw = max(1, max_nw)
        var pa = stack_allocation[5, Int64]()
        pa[unsafe_offset=0] = Int64(Int(packed_ptr))
        pa[unsafe_offset=1] = Int64(Int(s_ptr))
        pa[unsafe_offset=2] = Int64(Int(b_ptr))
        pa[unsafe_offset=3] = Int64(Int(dst_ptr))
        pa[unsafe_offset=4] = Int64(k)
        var pa_p = Pointer[Int64, MutAnyOrigin](unsafe_from_address=Int(pa))

        def _dq_cb(rs64: Int64, re64: Int64, ua: Pointer[Int64, MutAnyOrigin]):
            comptime HALF = Float32(1 << (BITS - 1))
            var wb_ptr = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=0]))
            var sp = Pointer[Scalar[T], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=1]))
            var bp = Pointer[Scalar[T], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=2]))
            var dp = Pointer[Scalar[T], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=3]))
            var kk = Int(ua[unsafe_offset=4])
            var num_groups = kk // GROUP_SIZE
            for r in range(Int(rs64), Int(re64)):
                var row_g_base = r * num_groups
                var row_d_base = r * kk
                comptime if BITS == 4:
                    var row_b_base = r * (kk >> 1)
                    for g in range(num_groups):
                        var g_off = row_g_base + g
                        var sc = Float32(sp[unsafe_offset=g_off])
                        var bi = Float32(bp[unsafe_offset=g_off]) if HAS_BIAS else Float32(0.0)
                        var g_k = g * GROUP_SIZE
                        var i = 0
                        while i < GROUP_SIZE:
                            var b0 = wb_ptr.unsafe_load[width=8](row_b_base + ((g_k + i) >> 1))
                            var lo_f = (b0 & SIMD[DType.uint8, 8](0x0F)).cast[DType.float32]()
                            var hi_f = (b0 >> SIMD[DType.uint8, 8](4)).cast[DType.float32]()
                            var lo_t: SIMD[T, 8]
                            var hi_t: SIMD[T, 8]
                            comptime if HAS_BIAS:
                                lo_t = (lo_f * sc + bi).cast[T]()
                                hi_t = (hi_f * sc + bi).cast[T]()
                            else:
                                lo_t = ((lo_f - HALF) * sc).cast[T]()
                                hi_t = ((hi_f - HALF) * sc).cast[T]()
                            dp.unsafe_store[width=16](row_d_base + g_k + i, lo_t.interleave(hi_t))
                            i += 16
                else:
                    var row_b_base = r * kk
                    for g in range(num_groups):
                        var g_off = row_g_base + g
                        var sc = Float32(sp[unsafe_offset=g_off])
                        var bi = Float32(bp[unsafe_offset=g_off]) if HAS_BIAS else Float32(0.0)
                        var g_k = g * GROUP_SIZE
                        var i = 0
                        while i < GROUP_SIZE:
                            var qf = wb_ptr.unsafe_load[width=8](row_b_base + g_k + i).cast[DType.float32]()
                            var out_t: SIMD[T, 8]
                            comptime if HAS_BIAS:
                                out_t = (qf * sc + bi).cast[T]()
                            else:
                                out_t = ((qf - HALF) * sc).cast[T]()
                            dp.unsafe_store[width=8](row_d_base + g_k + i, out_t)
                            i += 8

        if rows >= 32 and nw > 1:
            var csize = max(4, (rows + nw * 4 - 1) // (nw * 4))
            _dfm_cpu_par_range(par_fn, par_ctx, rows, csize, min(nw, (rows + csize - 1) // csize), _dq_cb, pa_p)
        else:
            _dq_cb(0, Int64(rows), pa_p)
    """
    |> String.trim_trailing()
  end

  defp emit_cpu_quant_matmul_helper do
    """
    @always_inline
    def _dfm_arm64_sdot(
        acc: SIMD[DType.int32, 4],
        a: SIMD[DType.int8, 16],
        b: SIMD[DType.int8, 16],
    ) -> SIMD[DType.int32, 4]:
        comptime if CompilationTarget.has_neon():
            comptime if CompilationTarget._has_feature["dotprod"]():
                return llvm_intrinsic["llvm.aarch64.neon.sdot.v4i32.v16i8", SIMD[DType.int32, 4]](acc, a, b)
            else:
                return acc
        else:
            return acc

    @always_inline
    def _dfm_arm64_smmla(
        acc: SIMD[DType.int32, 4],
        a: SIMD[DType.int8, 16],
        b: SIMD[DType.int8, 16],
    ) -> SIMD[DType.int32, 4]:
        comptime if CompilationTarget.has_neon():
            comptime if CompilationTarget._has_feature["i8mm"]():
                return llvm_intrinsic["llvm.aarch64.neon.smmla.v4i32.v16i8", SIMD[DType.int32, 4]](acc, a, b)
            else:
                return acc
        else:
            return acc

    @always_inline
    def _dfm_qmm_combine_q16_vec[
        BITS: Int, HAS_BIAS: Bool
    ](
        h: SIMD[DType.int32, 4],
        l: SIMD[DType.int32, 4],
        vs: SIMD[DType.int32, 4],
    ) -> SIMD[DType.float32, 4]:
        var qi = (h << SIMD[DType.int32, 4](8)) + l
        comptime if BITS == 4:
            comptime if not HAS_BIAS:
                qi -= vs << SIMD[DType.int32, 4](3)
        else:
            comptime if HAS_BIAS:
                qi += vs << SIMD[DType.int32, 4](7)
        return qi.cast[DType.float32]()

    @always_inline
    def _dfm_qmm_combine_q16_scalar[
        BITS: Int, HAS_BIAS: Bool
    ](
        h: SIMD[DType.int32, 4],
        l: SIMD[DType.int32, 4],
        vis: Int32,
    ) -> Float32:
        var qi = (h.reduce_add() << 8) + l.reduce_add()
        comptime if BITS == 4:
            comptime if not HAS_BIAS:
                qi -= vis << 3
        else:
            comptime if HAS_BIAS:
                qi += vis << 7
        return Float32(qi)

    @always_inline
    def _dfm_x86_vpdpbusd_512(
        acc: SIMD[DType.int32, 16],
        a: SIMD[DType.uint8, 64],
        b: SIMD[DType.int8, 64],
    ) -> SIMD[DType.int32, 16]:
        comptime if CompilationTarget.is_x86() and CompilationTarget.has_avx512f():
            comptime if CompilationTarget._has_feature["avx512vnni"]():
                return llvm_intrinsic["llvm.x86.avx512.vpdpbusd.512", SIMD[DType.int32, 16]](acc, a, b)
            else:
                return acc
        else:
            return acc

    @always_inline
    def _dfm_x86_vpdpbusd_256(
        acc: SIMD[DType.int32, 8],
        a: SIMD[DType.uint8, 32],
        b: SIMD[DType.int8, 32],
    ) -> SIMD[DType.int32, 8]:
        comptime if CompilationTarget.is_x86():
            comptime if CompilationTarget._has_feature["avxvnni"]() or (
                CompilationTarget._has_feature["avx512vnni"]()
                and CompilationTarget._has_feature["avx512vl"]()
            ):
                return llvm_intrinsic["llvm.x86.avx512.vpdpbusd.256", SIMD[DType.int32, 8]](acc, a, b)
            elif CompilationTarget.has_avx512f() and CompilationTarget._has_feature["avx512vnni"]():
                var a64 = a.join(SIMD[DType.uint8, 32](0))
                var b64 = b.join(SIMD[DType.int8, 32](0))
                var acc16 = acc.join(SIMD[DType.int32, 8](0))
                return llvm_intrinsic["llvm.x86.avx512.vpdpbusd.512", SIMD[DType.int32, 16]](acc16, a64, b64).slice[8, offset=0]()
            else:
                return acc
        else:
            return acc

    @always_inline
    def _dfm_x86_pmaddubsw_256(
        a: SIMD[DType.uint8, 32],
        b: SIMD[DType.int8, 32],
    ) -> SIMD[DType.int16, 16]:
        comptime if CompilationTarget.is_x86() and CompilationTarget.has_avx2():
            return llvm_intrinsic["llvm.x86.avx2.pmadd.ub.sw", SIMD[DType.int16, 16]](a, b)
        else:
            return SIMD[DType.int16, 16](0)

    @always_inline
    def _dfm_x86_pmaddwd_256(
        a: SIMD[DType.int16, 16],
        b: SIMD[DType.int16, 16],
    ) -> SIMD[DType.int32, 8]:
        comptime if CompilationTarget.is_x86() and CompilationTarget.has_avx2():
            return llvm_intrinsic["llvm.x86.avx2.pmadd.wd", SIMD[DType.int32, 8]](a, b)
        else:
            return SIMD[DType.int32, 8](0)

    @always_inline
    def _dfm_x86_phaddd_128(
        a: SIMD[DType.int32, 4],
        b: SIMD[DType.int32, 4],
    ) -> SIMD[DType.int32, 4]:
        comptime if CompilationTarget.is_x86() and CompilationTarget.has_avx2():
            return llvm_intrinsic["llvm.x86.ssse3.phadd.d.128", SIMD[DType.int32, 4]](a, b)
        else:
            return SIMD[DType.int32, 4](a[0] + a[1], a[2] + a[3], b[0] + b[1], b[2] + b[3])

    @always_inline
    def _dfm_x86_hsum4_i32_to_f32[
        BITS: Int, HAS_BIAS: Bool
    ](
        a0: SIMD[DType.int32, 8],
        a1: SIMD[DType.int32, 8],
        a2: SIMD[DType.int32, 8],
        a3: SIMD[DType.int32, 8],
        vis: Int32,
    ) -> SIMD[DType.float32, 4]:
        var s0 = a0.slice[4, offset=0]() + a0.slice[4, offset=4]()
        var s1 = a1.slice[4, offset=0]() + a1.slice[4, offset=4]()
        var s2 = a2.slice[4, offset=0]() + a2.slice[4, offset=4]()
        var s3 = a3.slice[4, offset=0]() + a3.slice[4, offset=4]()
        var p01 = _dfm_x86_phaddd_128(s0, s1)
        var p23 = _dfm_x86_phaddd_128(s2, s3)
        var q = _dfm_x86_phaddd_128(p01, p23)
        comptime if not HAS_BIAS:
            comptime if BITS == 4:
                q -= SIMD[DType.int32, 4](vis << 3)
            else:
                q -= SIMD[DType.int32, 4](vis << 7)
        return q.cast[DType.float32]()

    @always_inline
    def _dfm_x86_hsum4_i32_512_to_f32[
        BITS: Int, HAS_BIAS: Bool
    ](
        a0: SIMD[DType.int32, 16],
        a1: SIMD[DType.int32, 16],
        a2: SIMD[DType.int32, 16],
        a3: SIMD[DType.int32, 16],
        vis: Int32,
    ) -> SIMD[DType.float32, 4]:
        return _dfm_x86_hsum4_i32_to_f32[BITS, HAS_BIAS](
            a0.slice[8, offset=0]() + a0.slice[8, offset=8](),
            a1.slice[8, offset=0]() + a1.slice[8, offset=8](),
            a2.slice[8, offset=0]() + a2.slice[8, offset=8](),
            a3.slice[8, offset=0]() + a3.slice[8, offset=8](),
            vis,
        )

    @always_inline
    def _dfm_x86_hsum1_i32_to_f32[
        BITS: Int, HAS_BIAS: Bool
    ](
        a: SIMD[DType.int32, 8],
        vis: Int32,
    ) -> Float32:
        var qi = a.reduce_add()
        comptime if not HAS_BIAS:
            comptime if BITS == 4:
                qi -= vis << 3
            else:
                qi -= vis << 7
        return Float32(qi)

    @always_inline
    def _dfm_qmm_pack_smmla_pair[BITS: Int, GROUP_SIZE: Int](
        wbp: Pointer[UInt8, MutAnyOrigin],
        r0: Int,
        r1: Int,
        wb_stride: Int,
        g_off: Int,
        wp: Pointer[Int8, MutAnyOrigin],
        base: Int,
    ):
        comptime if BITS == 4:
            comptime MASK0F = SIMD[DType.uint8, 16](0x0F)
            comptime SH4 = SIMD[DType.uint8, 16](4)
            comptime BLKS = GROUP_SIZE >> 5
            var row0_off = r0 * wb_stride + g_off
            var row1_off = r1 * wb_stride + g_off
            for c_blk in range(BLKS):
                var bo = c_blk << 4
                var dst_e = base + (c_blk << 5)
                var dst_o = base + GROUP_SIZE + (c_blk << 5)
                var b0 = wbp.unsafe_load[width=16](row0_off + bo)
                var b1 = wbp.unsafe_load[width=16](row1_off + bo)
                var e0 = (b0 & MASK0F).cast[DType.int8]()
                var o0 = (b0 >> SH4).cast[DType.int8]()
                var e1 = (b1 & MASK0F).cast[DType.int8]()
                var o1 = (b1 >> SH4).cast[DType.int8]()
                wp.unsafe_store[width=8](dst_e + 0, e0.slice[8, offset=0]())
                wp.unsafe_store[width=8](dst_e + 8, e1.slice[8, offset=0]())
                wp.unsafe_store[width=8](dst_e + 16, e0.slice[8, offset=8]())
                wp.unsafe_store[width=8](dst_e + 24, e1.slice[8, offset=8]())
                wp.unsafe_store[width=8](dst_o + 0, o0.slice[8, offset=0]())
                wp.unsafe_store[width=8](dst_o + 8, o1.slice[8, offset=0]())
                wp.unsafe_store[width=8](dst_o + 16, o0.slice[8, offset=8]())
                wp.unsafe_store[width=8](dst_o + 24, o1.slice[8, offset=8]())
        else:
            comptime X80 = SIMD[DType.uint8, 16](0x80)
            comptime BLKS = GROUP_SIZE >> 4
            var row0_off = r0 * wb_stride + g_off
            var row1_off = r1 * wb_stride + g_off
            for c_blk in range(BLKS):
                var bo = c_blk << 4
                var dst = base + (c_blk << 5)
                var q0 = bitcast[DType.int8, 16](wbp.unsafe_load[width=16](row0_off + bo) ^ X80)
                var q1 = bitcast[DType.int8, 16](wbp.unsafe_load[width=16](row1_off + bo) ^ X80)
                wp.unsafe_store[width=8](dst + 0, q0.slice[8, offset=0]())
                wp.unsafe_store[width=8](dst + 8, q1.slice[8, offset=0]())
                wp.unsafe_store[width=8](dst + 16, q0.slice[8, offset=8]())
                wp.unsafe_store[width=8](dst + 24, q1.slice[8, offset=8]())

    @no_inline
    def _dfm_cpu_qmm_q16_decode[
        XT: DType,
        ST: DType,
        OT: DType,
        BITS: Int,
        GROUP_SIZE: Int,
        HAS_BIAS: Bool,
        HAS_RES: Bool,
    ](
        x_ptr: Pointer[Scalar[XT], MutAnyOrigin],
        wb_ptr: Pointer[UInt8, MutAnyOrigin],
        s_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        b_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        res_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        out_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        m_total: Int,
        n_out: Int,
        k_in: Int,
        num_groups: Int,
        nw: Int,
        par_fn: Int,
        par_ctx: Int,
    ) -> Bool:
        comptime if CompilationTarget.has_neon():
            comptime if CompilationTarget._has_feature["dotprod"]() and (XT == DType.float16 or XT == DType.bfloat16) and (OT == DType.float16 or OT == DType.bfloat16) and (BITS == 4 or BITS == 8) and GROUP_SIZE >= 32 and (GROUP_SIZE % 32) == 0 and GROUP_SIZE <= 256:
                comptime Q16_MAX = Float32(32639.0)
                comptime Q16_LO = SIMD[DType.int32, 8](-32639)
                comptime Q16_HI = SIMD[DType.int32, 8](32639)
                comptime Q16_HALF = SIMD[DType.int32, 8](128)
                comptime Q16_SH = SIMD[DType.int32, 8](8)
                comptime DR_LIMIT = Float32(64.0) if (XT == DType.float16 or OT == DType.float16) else Float32(256.0)
                comptime NEED_VIS = (BITS == 4 and not HAS_BIAS) or (BITS == 8 and HAS_BIAS)
                var half_k = k_in >> 1
                var x_elems = m_total * k_in
                var total_grp = m_total * num_groups
                var q_stk = stack_allocation[8192, Int8]()
                var xs_stk = stack_allocation[256, Float32]()
                var vis_stk = stack_allocation[128, Int32]()
                var use_stk = (x_elems <= 4096) and (total_grp <= 128)
                var heap_q = _DfmCpuBuf[Int8]()
                var heap_xs = _DfmCpuBuf[Float32]()
                var heap_vis = _DfmCpuBuf[Int32]()
                var q_base = q_stk.unsafe_origin_cast[MutAnyOrigin]()
                var xs_base = xs_stk.unsafe_origin_cast[MutAnyOrigin]()
                var vis_ptr = vis_stk.unsafe_origin_cast[MutAnyOrigin]()
                if not use_stk:
                    heap_q = _DfmCpuBuf[Int8](2 * x_elems, False)
                    heap_xs = _DfmCpuBuf[Float32](2 * total_grp, False)
                    if heap_q.addr == 0 or heap_xs.addr == 0:
                        return False
                    q_base = heap_q.ptr()
                    xs_base = heap_xs.ptr()
                    comptime if NEED_VIS:
                        heap_vis = _DfmCpuBuf[Int32](total_grp, False)
                        if heap_vis.addr == 0:
                            return False
                        vis_ptr = heap_vis.ptr()

                var xeh_ptr = q_base
                var xoh_ptr = q_base.unsafe_offset(m_total * half_k) if BITS == 4 else q_base
                var xel_ptr = q_base.unsafe_offset(2 * m_total * half_k) if BITS == 4 else q_base.unsafe_offset(x_elems)
                var xol_ptr = q_base.unsafe_offset(3 * m_total * half_k) if BITS == 4 else q_base.unsafe_offset(x_elems)
                var xsc_ptr = xs_base
                var xsum_ptr = xs_base.unsafe_offset(total_grp)

                for m in range(m_total):
                    var x_base = m * k_in
                    var xm_half = m * half_k
                    var xm_grp = m * num_groups
                    for g in range(num_groups):
                        var g_k = g * GROUP_SIZE
                        var amax_v = SIMD[DType.float32, 8](0.0)
                        var xsum_v = SIMD[DType.float32, 8](0.0)
                        var asum_v = SIMD[DType.float32, 8](0.0)
                        var i = 0
                        while i < GROUP_SIZE:
                            var xv = x_ptr.unsafe_load[width=8](x_base + g_k + i).cast[DType.float32]()
                            xsum_v += xv
                            var axv = abs(xv)
                            asum_v += axv
                            amax_v = max(amax_v, axv)
                            i += 8
                        var amax = amax_v.reduce_max()
                        var x_sum = xsum_v.reduce_add()
                        var sum_abs = asum_v.reduce_add()
                        var sum_other = sum_abs - amax
                        var dr_bad = sum_other > Float32(0.0) and Float32(GROUP_SIZE - 1) * amax > DR_LIMIT * sum_other
                        if not dr_bad and amax > Float32(0.0):
                            var qtr_amax = Float32(0.25) * amax
                            var tiny_thresh = amax * Float32(6.103515625e-5)
                            var small_v = SIMD[DType.float32, 8](0.0)
                            var cnt_v = SIMD[DType.float32, 8](0.0)
                            var tiny_any = False
                            var si = 0
                            while si < GROUP_SIZE:
                                var axv = abs(x_ptr.unsafe_load[width=8](x_base + g_k + si).cast[DType.float32]())
                                var pos = axv.gt(SIMD[DType.float32, 8](0.0))
                                var is_sm = pos & axv.lt(qtr_amax)
                                small_v += is_sm.select(axv, SIMD[DType.float32, 8](0.0))
                                cnt_v += is_sm.select(SIMD[DType.float32, 8](1.0), SIMD[DType.float32, 8](0.0))
                                if (pos & axv.lt(tiny_thresh)).reduce_or():
                                    tiny_any = True
                                si += 8
                            var sum_small = small_v.reduce_add()
                            var cnt_small = cnt_v.reduce_add()
                            if tiny_any or (cnt_small > Float32(0.0) and cnt_small * amax > DR_LIMIT * sum_small):
                                dr_bad = True
                        if (
                            not (x_sum == x_sum)
                            or not (amax == amax)
                            or not (sum_abs == sum_abs)
                            or amax > Float32(32768.0)
                            or (amax > Float32(0.0) and amax < Float32(1.0e-30))
                            or dr_bad
                        ):
                            _ = heap_q^
                            _ = heap_xs^
                            _ = heap_vis^
                            return False
                        var x_sc = amax / Q16_MAX if amax > Float32(0.0) else Float32(0.0)
                        var inv = Q16_MAX / amax if amax > Float32(0.0) else Float32(0.0)
                        xsc_ptr[unsafe_offset=xm_grp + g] = x_sc
                        xsum_ptr[unsafe_offset=xm_grp + g] = x_sum

                        comptime if BITS == 4:
                            var vis_v = SIMD[DType.int32, 8](0)
                            var j = 0
                            while j < GROUP_SIZE:
                                var v0 = x_ptr.unsafe_load[width=8](x_base + g_k + j).cast[DType.float32]()
                                var v1 = x_ptr.unsafe_load[width=8](x_base + g_k + j + 8).cast[DType.float32]()
                                var dd0 = v0.deinterleave()
                                var dd1 = v1.deinterleave()
                                var ve = dd0[0].join(dd1[0]) * inv
                                var vo = dd0[1].join(dd1[1]) * inv
                                var ae = ve.ge(Float32(0.0)).select(SIMD[DType.float32, 8](0.5), SIMD[DType.float32, 8](-0.5))
                                var ao = vo.ge(Float32(0.0)).select(SIMD[DType.float32, 8](0.5), SIMD[DType.float32, 8](-0.5))
                                var vie = min(max((ve + ae).cast[DType.int32](), Q16_LO), Q16_HI)
                                var vio = min(max((vo + ao).cast[DType.int32](), Q16_LO), Q16_HI)
                                comptime if NEED_VIS:
                                    vis_v += vie + vio
                                var he = (vie + Q16_HALF) >> Q16_SH
                                var le = vie - (he << Q16_SH)
                                var ho = (vio + Q16_HALF) >> Q16_SH
                                var lo = vio - (ho << Q16_SH)
                                var boff = (g_k + j) >> 1
                                xeh_ptr.unsafe_store[width=8](xm_half + boff, he.cast[DType.int8]())
                                xel_ptr.unsafe_store[width=8](xm_half + boff, le.cast[DType.int8]())
                                xoh_ptr.unsafe_store[width=8](xm_half + boff, ho.cast[DType.int8]())
                                xol_ptr.unsafe_store[width=8](xm_half + boff, lo.cast[DType.int8]())
                                j += 16
                            comptime if NEED_VIS:
                                vis_ptr[unsafe_offset=xm_grp + g] = vis_v.reduce_add()
                        else:
                            var vis_v = SIMD[DType.int32, 8](0)
                            var j = 0
                            while j < GROUP_SIZE:
                                var vf = x_ptr.unsafe_load[width=8](x_base + g_k + j).cast[DType.float32]() * inv
                                var af = vf.ge(Float32(0.0)).select(SIMD[DType.float32, 8](0.5), SIMD[DType.float32, 8](-0.5))
                                var vi = min(max((vf + af).cast[DType.int32](), Q16_LO), Q16_HI)
                                comptime if NEED_VIS:
                                    vis_v += vi
                                var hi = (vi + Q16_HALF) >> Q16_SH
                                var lo = vi - (hi << Q16_SH)
                                xeh_ptr.unsafe_store[width=8](x_base + g_k + j, hi.cast[DType.int8]())
                                xel_ptr.unsafe_store[width=8](x_base + g_k + j, lo.cast[DType.int8]())
                                j += 8
                            comptime if NEED_VIS:
                                vis_ptr[unsafe_offset=xm_grp + g] = vis_v.reduce_add()

                var da = stack_allocation[16, Int64]()
                da[unsafe_offset=0] = Int64(Int(xeh_ptr))
                da[unsafe_offset=1] = Int64(Int(xoh_ptr))
                da[unsafe_offset=2] = Int64(Int(xel_ptr))
                da[unsafe_offset=3] = Int64(Int(xol_ptr))
                da[unsafe_offset=4] = Int64(Int(xsc_ptr))
                da[unsafe_offset=5] = Int64(Int(xsum_ptr))
                da[unsafe_offset=6] = Int64(Int(wb_ptr))
                da[unsafe_offset=7] = Int64(Int(s_ptr))
                da[unsafe_offset=8] = Int64(Int(b_ptr))
                da[unsafe_offset=9] = Int64(Int(res_ptr))
                da[unsafe_offset=10] = Int64(Int(out_ptr))
                da[unsafe_offset=11] = Int64(m_total)
                da[unsafe_offset=12] = Int64(n_out)
                da[unsafe_offset=13] = Int64(k_in)
                da[unsafe_offset=14] = Int64(num_groups)
                da[unsafe_offset=15] = Int64(Int(vis_ptr))
                var da_p = da.unsafe_origin_cast[MutAnyOrigin]()

                def _decode_q16_cb(ns64: Int64, ne64: Int64, ua: Pointer[Int64, MutAnyOrigin]):
                    comptime MASK0F = SIMD[DType.uint8, 16](0x0F)
                    comptime SH4 = SIMD[DType.uint8, 16](4)
                    comptime X80 = SIMD[DType.uint8, 16](0x80)
                    var xeh_p = Pointer[Int8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=0]))
                    var xoh_p = Pointer[Int8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=1]))
                    var xel_p = Pointer[Int8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=2]))
                    var xol_p = Pointer[Int8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=3]))
                    var xsc_p = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=4]))
                    var xs_p = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=5]))
                    var wbp = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=6]))
                    var sp = Pointer[Scalar[ST], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=7]))
                    var bp = Pointer[Scalar[ST], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=8]))
                    var rp = Pointer[Scalar[OT], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=9]))
                    var op = Pointer[Scalar[OT], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=10]))
                    var mt = Int(ua[unsafe_offset=11])
                    var no = Int(ua[unsafe_offset=12])
                    var ki = Int(ua[unsafe_offset=13])
                    var ng = Int(ua[unsafe_offset=14])
                    var vis_p = Pointer[Int32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=15]))
                    var hk = ki >> 1
                    var n = Int(ns64)
                    var ne = Int(ne64)

                    while n + 4 <= ne:
                        var g0 = n * ng
                        var g1 = (n + 1) * ng
                        var g2 = (n + 2) * ng
                        var g3 = (n + 3) * ng
                        comptime if BITS == 4:
                            var wb0 = n * hk
                            var wb1 = (n + 1) * hk
                            var wb2 = (n + 2) * hk
                            var wb3 = (n + 3) * hk
                            for m in range(mt):
                                var xm_half = m * hk
                                var xm_grp = m * ng
                                var acc0 = Float32(0.0)
                                var acc1 = Float32(0.0)
                                var acc2 = Float32(0.0)
                                var acc3 = Float32(0.0)
                                for g in range(ng):
                                    var g_boff = g * (GROUP_SIZE >> 1)
                                    var h00 = SIMD[DType.int32, 4](0); var h01 = SIMD[DType.int32, 4](0)
                                    var l00 = SIMD[DType.int32, 4](0); var l01 = SIMD[DType.int32, 4](0)
                                    var h10 = SIMD[DType.int32, 4](0); var h11 = SIMD[DType.int32, 4](0)
                                    var l10 = SIMD[DType.int32, 4](0); var l11 = SIMD[DType.int32, 4](0)
                                    var h20 = SIMD[DType.int32, 4](0); var h21 = SIMD[DType.int32, 4](0)
                                    var l20 = SIMD[DType.int32, 4](0); var l21 = SIMD[DType.int32, 4](0)
                                    var h30 = SIMD[DType.int32, 4](0); var h31 = SIMD[DType.int32, 4](0)
                                    var l30 = SIMD[DType.int32, 4](0); var l31 = SIMD[DType.int32, 4](0)
                                    var i = 0
                                    while i < (GROUP_SIZE >> 1):
                                        var boff = g_boff + i
                                        var xeh = xeh_p.unsafe_load[width=16](xm_half + boff)
                                        var xoh = xoh_p.unsafe_load[width=16](xm_half + boff)
                                        var xel = xel_p.unsafe_load[width=16](xm_half + boff)
                                        var xol = xol_p.unsafe_load[width=16](xm_half + boff)

                                        var b0 = wbp.unsafe_load[width=16](wb0 + boff)
                                        var q0e = (b0 & MASK0F).cast[DType.int8]()
                                        var q0o = (b0 >> SH4).cast[DType.int8]()
                                        h00 = _dfm_arm64_sdot(h00, xeh, q0e); h01 = _dfm_arm64_sdot(h01, xoh, q0o)
                                        l00 = _dfm_arm64_sdot(l00, xel, q0e); l01 = _dfm_arm64_sdot(l01, xol, q0o)

                                        var b1 = wbp.unsafe_load[width=16](wb1 + boff)
                                        var q1e = (b1 & MASK0F).cast[DType.int8]()
                                        var q1o = (b1 >> SH4).cast[DType.int8]()
                                        h10 = _dfm_arm64_sdot(h10, xeh, q1e); h11 = _dfm_arm64_sdot(h11, xoh, q1o)
                                        l10 = _dfm_arm64_sdot(l10, xel, q1e); l11 = _dfm_arm64_sdot(l11, xol, q1o)

                                        var b2 = wbp.unsafe_load[width=16](wb2 + boff)
                                        var q2e = (b2 & MASK0F).cast[DType.int8]()
                                        var q2o = (b2 >> SH4).cast[DType.int8]()
                                        h20 = _dfm_arm64_sdot(h20, xeh, q2e); h21 = _dfm_arm64_sdot(h21, xoh, q2o)
                                        l20 = _dfm_arm64_sdot(l20, xel, q2e); l21 = _dfm_arm64_sdot(l21, xol, q2o)

                                        var b3 = wbp.unsafe_load[width=16](wb3 + boff)
                                        var q3e = (b3 & MASK0F).cast[DType.int8]()
                                        var q3o = (b3 >> SH4).cast[DType.int8]()
                                        h30 = _dfm_arm64_sdot(h30, xeh, q3e); h31 = _dfm_arm64_sdot(h31, xoh, q3o)
                                        l30 = _dfm_arm64_sdot(l30, xel, q3e); l31 = _dfm_arm64_sdot(l31, xol, q3o)
                                        i += 16

                                    var vis = Int32(0)
                                    comptime if NEED_VIS:
                                        vis = vis_p[unsafe_offset=xm_grp + g]
                                    var q0 = _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h00 + h01, l00 + l01, vis)
                                    var q1 = _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h10 + h11, l10 + l11, vis)
                                    var q2 = _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h20 + h21, l20 + l21, vis)
                                    var q3 = _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h30 + h31, l30 + l31, vis)
                                    var x_sc = xsc_p[unsafe_offset=xm_grp + g]
                                    var sc0 = Float32(sp[unsafe_offset=g0 + g])
                                    var sc1 = Float32(sp[unsafe_offset=g1 + g])
                                    var sc2 = Float32(sp[unsafe_offset=g2 + g])
                                    var sc3 = Float32(sp[unsafe_offset=g3 + g])
                                    comptime if HAS_BIAS:
                                        var x_sum = xs_p[unsafe_offset=xm_grp + g]
                                        acc0 += sc0 * (x_sc * q0) + Float32(bp[unsafe_offset=g0 + g]) * x_sum
                                        acc1 += sc1 * (x_sc * q1) + Float32(bp[unsafe_offset=g1 + g]) * x_sum
                                        acc2 += sc2 * (x_sc * q2) + Float32(bp[unsafe_offset=g2 + g]) * x_sum
                                        acc3 += sc3 * (x_sc * q3) + Float32(bp[unsafe_offset=g3 + g]) * x_sum
                                    else:
                                        acc0 += sc0 * (x_sc * q0)
                                        acc1 += sc1 * (x_sc * q1)
                                        acc2 += sc2 * (x_sc * q2)
                                        acc3 += sc3 * (x_sc * q3)
                                var ob = m * no + n
                                comptime if HAS_RES:
                                    op[unsafe_offset=ob + 0] = Scalar[OT](acc0 + Float32(rp[unsafe_offset=ob + 0]))
                                    op[unsafe_offset=ob + 1] = Scalar[OT](acc1 + Float32(rp[unsafe_offset=ob + 1]))
                                    op[unsafe_offset=ob + 2] = Scalar[OT](acc2 + Float32(rp[unsafe_offset=ob + 2]))
                                    op[unsafe_offset=ob + 3] = Scalar[OT](acc3 + Float32(rp[unsafe_offset=ob + 3]))
                                else:
                                    op[unsafe_offset=ob + 0] = Scalar[OT](acc0)
                                    op[unsafe_offset=ob + 1] = Scalar[OT](acc1)
                                    op[unsafe_offset=ob + 2] = Scalar[OT](acc2)
                                    op[unsafe_offset=ob + 3] = Scalar[OT](acc3)
                        else:
                            var wb0 = n * ki
                            var wb1 = (n + 1) * ki
                            var wb2 = (n + 2) * ki
                            var wb3 = (n + 3) * ki
                            for m in range(mt):
                                var x_base = m * ki
                                var xm_grp = m * ng
                                var acc0 = Float32(0.0)
                                var acc1 = Float32(0.0)
                                var acc2 = Float32(0.0)
                                var acc3 = Float32(0.0)
                                for g in range(ng):
                                    var g_k = g * GROUP_SIZE
                                    var h00 = SIMD[DType.int32, 4](0); var h01 = SIMD[DType.int32, 4](0)
                                    var l00 = SIMD[DType.int32, 4](0); var l01 = SIMD[DType.int32, 4](0)
                                    var h10 = SIMD[DType.int32, 4](0); var h11 = SIMD[DType.int32, 4](0)
                                    var l10 = SIMD[DType.int32, 4](0); var l11 = SIMD[DType.int32, 4](0)
                                    var h20 = SIMD[DType.int32, 4](0); var h21 = SIMD[DType.int32, 4](0)
                                    var l20 = SIMD[DType.int32, 4](0); var l21 = SIMD[DType.int32, 4](0)
                                    var h30 = SIMD[DType.int32, 4](0); var h31 = SIMD[DType.int32, 4](0)
                                    var l30 = SIMD[DType.int32, 4](0); var l31 = SIMD[DType.int32, 4](0)
                                    var i = 0
                                    while i < GROUP_SIZE:
                                        var xh0 = xeh_p.unsafe_load[width=16](x_base + g_k + i)
                                        var xh1 = xeh_p.unsafe_load[width=16](x_base + g_k + i + 16)
                                        var xl0 = xel_p.unsafe_load[width=16](x_base + g_k + i)
                                        var xl1 = xel_p.unsafe_load[width=16](x_base + g_k + i + 16)

                                        var q0a = bitcast[DType.int8, 16](wbp.unsafe_load[width=16](wb0 + g_k + i) ^ X80)
                                        var q0b = bitcast[DType.int8, 16](wbp.unsafe_load[width=16](wb0 + g_k + i + 16) ^ X80)
                                        h00 = _dfm_arm64_sdot(h00, xh0, q0a); h01 = _dfm_arm64_sdot(h01, xh1, q0b)
                                        l00 = _dfm_arm64_sdot(l00, xl0, q0a); l01 = _dfm_arm64_sdot(l01, xl1, q0b)

                                        var q1a = bitcast[DType.int8, 16](wbp.unsafe_load[width=16](wb1 + g_k + i) ^ X80)
                                        var q1b = bitcast[DType.int8, 16](wbp.unsafe_load[width=16](wb1 + g_k + i + 16) ^ X80)
                                        h10 = _dfm_arm64_sdot(h10, xh0, q1a); h11 = _dfm_arm64_sdot(h11, xh1, q1b)
                                        l10 = _dfm_arm64_sdot(l10, xl0, q1a); l11 = _dfm_arm64_sdot(l11, xl1, q1b)

                                        var q2a = bitcast[DType.int8, 16](wbp.unsafe_load[width=16](wb2 + g_k + i) ^ X80)
                                        var q2b = bitcast[DType.int8, 16](wbp.unsafe_load[width=16](wb2 + g_k + i + 16) ^ X80)
                                        h20 = _dfm_arm64_sdot(h20, xh0, q2a); h21 = _dfm_arm64_sdot(h21, xh1, q2b)
                                        l20 = _dfm_arm64_sdot(l20, xl0, q2a); l21 = _dfm_arm64_sdot(l21, xl1, q2b)

                                        var q3a = bitcast[DType.int8, 16](wbp.unsafe_load[width=16](wb3 + g_k + i) ^ X80)
                                        var q3b = bitcast[DType.int8, 16](wbp.unsafe_load[width=16](wb3 + g_k + i + 16) ^ X80)
                                        h30 = _dfm_arm64_sdot(h30, xh0, q3a); h31 = _dfm_arm64_sdot(h31, xh1, q3b)
                                        l30 = _dfm_arm64_sdot(l30, xl0, q3a); l31 = _dfm_arm64_sdot(l31, xl1, q3b)
                                        i += 32

                                    var vis = Int32(0)
                                    comptime if NEED_VIS:
                                        vis = vis_p[unsafe_offset=xm_grp + g]
                                    var q0 = _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h00 + h01, l00 + l01, vis)
                                    var q1 = _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h10 + h11, l10 + l11, vis)
                                    var q2 = _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h20 + h21, l20 + l21, vis)
                                    var q3 = _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h30 + h31, l30 + l31, vis)
                                    var x_sc = xsc_p[unsafe_offset=xm_grp + g]
                                    var sc0 = Float32(sp[unsafe_offset=g0 + g])
                                    var sc1 = Float32(sp[unsafe_offset=g1 + g])
                                    var sc2 = Float32(sp[unsafe_offset=g2 + g])
                                    var sc3 = Float32(sp[unsafe_offset=g3 + g])
                                    comptime if HAS_BIAS:
                                        var x_sum = xs_p[unsafe_offset=xm_grp + g]
                                        acc0 += sc0 * (x_sc * q0) + Float32(bp[unsafe_offset=g0 + g]) * x_sum
                                        acc1 += sc1 * (x_sc * q1) + Float32(bp[unsafe_offset=g1 + g]) * x_sum
                                        acc2 += sc2 * (x_sc * q2) + Float32(bp[unsafe_offset=g2 + g]) * x_sum
                                        acc3 += sc3 * (x_sc * q3) + Float32(bp[unsafe_offset=g3 + g]) * x_sum
                                    else:
                                        acc0 += sc0 * (x_sc * q0)
                                        acc1 += sc1 * (x_sc * q1)
                                        acc2 += sc2 * (x_sc * q2)
                                        acc3 += sc3 * (x_sc * q3)
                                var ob = m * no + n
                                comptime if HAS_RES:
                                    op[unsafe_offset=ob + 0] = Scalar[OT](acc0 + Float32(rp[unsafe_offset=ob + 0]))
                                    op[unsafe_offset=ob + 1] = Scalar[OT](acc1 + Float32(rp[unsafe_offset=ob + 1]))
                                    op[unsafe_offset=ob + 2] = Scalar[OT](acc2 + Float32(rp[unsafe_offset=ob + 2]))
                                    op[unsafe_offset=ob + 3] = Scalar[OT](acc3 + Float32(rp[unsafe_offset=ob + 3]))
                                else:
                                    op[unsafe_offset=ob + 0] = Scalar[OT](acc0)
                                    op[unsafe_offset=ob + 1] = Scalar[OT](acc1)
                                    op[unsafe_offset=ob + 2] = Scalar[OT](acc2)
                                    op[unsafe_offset=ob + 3] = Scalar[OT](acc3)
                        n += 4

                    while n < ne:
                        var w_g_base = n * ng
                        comptime if BITS == 4:
                            var w_b_base = n * hk
                            for m in range(mt):
                                var xm_half = m * hk
                                var xm_grp = m * ng
                                var acc = Float32(0.0)
                                for g in range(ng):
                                    var g_boff = g * (GROUP_SIZE >> 1)
                                    var h0 = SIMD[DType.int32, 4](0); var h1 = SIMD[DType.int32, 4](0)
                                    var l0 = SIMD[DType.int32, 4](0); var l1 = SIMD[DType.int32, 4](0)
                                    var i = 0
                                    while i < (GROUP_SIZE >> 1):
                                        var boff = g_boff + i
                                        var b = wbp.unsafe_load[width=16](w_b_base + boff)
                                        var qe = (b & MASK0F).cast[DType.int8]()
                                        var qo = (b >> SH4).cast[DType.int8]()
                                        h0 = _dfm_arm64_sdot(h0, xeh_p.unsafe_load[width=16](xm_half + boff), qe)
                                        h1 = _dfm_arm64_sdot(h1, xoh_p.unsafe_load[width=16](xm_half + boff), qo)
                                        l0 = _dfm_arm64_sdot(l0, xel_p.unsafe_load[width=16](xm_half + boff), qe)
                                        l1 = _dfm_arm64_sdot(l1, xol_p.unsafe_load[width=16](xm_half + boff), qo)
                                        i += 16
                                    var vis = Int32(0)
                                    comptime if NEED_VIS:
                                        vis = vis_p[unsafe_offset=xm_grp + g]
                                    var qv = _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h0 + h1, l0 + l1, vis)
                                    var x_sc = xsc_p[unsafe_offset=xm_grp + g]
                                    var sc = Float32(sp[unsafe_offset=w_g_base + g])
                                    comptime if HAS_BIAS:
                                        acc += sc * (x_sc * qv) + Float32(bp[unsafe_offset=w_g_base + g]) * xs_p[unsafe_offset=xm_grp + g]
                                    else:
                                        acc += sc * (x_sc * qv)
                                var ob = m * no + n
                                comptime if HAS_RES:
                                    op[unsafe_offset=ob] = Scalar[OT](acc + Float32(rp[unsafe_offset=ob]))
                                else:
                                    op[unsafe_offset=ob] = Scalar[OT](acc)
                        else:
                            var w_b_base = n * ki
                            for m in range(mt):
                                var x_base = m * ki
                                var xm_grp = m * ng
                                var acc = Float32(0.0)
                                for g in range(ng):
                                    var g_k = g * GROUP_SIZE
                                    var h0 = SIMD[DType.int32, 4](0); var h1 = SIMD[DType.int32, 4](0)
                                    var l0 = SIMD[DType.int32, 4](0); var l1 = SIMD[DType.int32, 4](0)
                                    var i = 0
                                    while i < GROUP_SIZE:
                                        var qa = bitcast[DType.int8, 16](wbp.unsafe_load[width=16](w_b_base + g_k + i) ^ X80)
                                        var qb = bitcast[DType.int8, 16](wbp.unsafe_load[width=16](w_b_base + g_k + i + 16) ^ X80)
                                        h0 = _dfm_arm64_sdot(h0, xeh_p.unsafe_load[width=16](x_base + g_k + i), qa)
                                        h1 = _dfm_arm64_sdot(h1, xeh_p.unsafe_load[width=16](x_base + g_k + i + 16), qb)
                                        l0 = _dfm_arm64_sdot(l0, xel_p.unsafe_load[width=16](x_base + g_k + i), qa)
                                        l1 = _dfm_arm64_sdot(l1, xel_p.unsafe_load[width=16](x_base + g_k + i + 16), qb)
                                        i += 32
                                    var vis = Int32(0)
                                    comptime if NEED_VIS:
                                        vis = vis_p[unsafe_offset=xm_grp + g]
                                    var qv = _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h0 + h1, l0 + l1, vis)
                                    var x_sc = xsc_p[unsafe_offset=xm_grp + g]
                                    var sc = Float32(sp[unsafe_offset=w_g_base + g])
                                    comptime if HAS_BIAS:
                                        acc += sc * (x_sc * qv) + Float32(bp[unsafe_offset=w_g_base + g]) * xs_p[unsafe_offset=xm_grp + g]
                                    else:
                                        acc += sc * (x_sc * qv)
                                var ob = m * no + n
                                comptime if HAS_RES:
                                    op[unsafe_offset=ob] = Scalar[OT](acc + Float32(rp[unsafe_offset=ob]))
                                else:
                                    op[unsafe_offset=ob] = Scalar[OT](acc)
                        n += 1

                if n_out >= 16 and nw > 1:
                    var chunk_rows = max(16, (((n_out // (nw * 4)) + 3) // 4) * 4)
                    _dfm_cpu_par_range(par_fn, par_ctx, n_out, chunk_rows, min(nw, max(1, (n_out + chunk_rows - 1) // chunk_rows)), _decode_q16_cb, da_p)
                else:
                    _decode_q16_cb(0, Int64(n_out), da_p)
                _ = heap_q^
                _ = heap_xs^
                _ = heap_vis^
                return True
            else:
                return False
        elif CompilationTarget.is_x86() and CompilationTarget.has_avx2():
            comptime if (XT == DType.float16 or XT == DType.bfloat16) and (OT == DType.float16 or OT == DType.bfloat16) and (BITS == 4 or BITS == 8) and (GROUP_SIZE == 32 or GROUP_SIZE == 64 or GROUP_SIZE == 128 or GROUP_SIZE == 256):
                comptime HAS_VNNI_512 = CompilationTarget.has_avx512f() and CompilationTarget._has_feature["avx512vnni"]()
                comptime HAS_VNNI_256 = CompilationTarget._has_feature["avxvnni"]() or (
                    CompilationTarget._has_feature["avx512vnni"]()
                    and CompilationTarget._has_feature["avx512vl"]()
                )
                comptime HAS_VNNI = HAS_VNNI_512 or HAS_VNNI_256
                comptime USE_VNNI_512 = HAS_VNNI_512 and (
                    (BITS == 8 and GROUP_SIZE >= 64)
                    or (BITS == 4 and GROUP_SIZE >= 128)
                )
                comptime USE_W8_I16_AVX2 = (BITS == 8) and (not HAS_VNNI)
                comptime Q16_MAX = Float32(32639.0)
                comptime Q16_LO = SIMD[DType.int32, 8](-32639)
                comptime Q16_HI = SIMD[DType.int32, 8](32639)
                comptime Q16_HALF = SIMD[DType.int32, 8](128)
                comptime Q16_SH = SIMD[DType.int32, 8](8)
                comptime DR_LIMIT = Float32(64.0) if (XT == DType.float16 or OT == DType.float16) else Float32(256.0)
                comptime NEED_VIS = not HAS_BIAS
                var half_k = k_in >> 1
                var x_elems = m_total * k_in
                var total_grp = m_total * num_groups
                var q_stk = stack_allocation[2048, Int32]()
                var xs_stk = stack_allocation[256, Float32]()
                var vis_stk = stack_allocation[128, Int32]()
                var use_stk = (x_elems <= 4096) and (total_grp <= 128)
                var heap_q = _DfmCpuBuf[Int8]()
                var heap_xs = _DfmCpuBuf[Float32]()
                var heap_vis = _DfmCpuBuf[Int32]()
                var q_base = q_stk.unsafe_origin_cast[MutAnyOrigin]().unsafe_bitcast[Int8]()
                var xs_base = xs_stk.unsafe_origin_cast[MutAnyOrigin]()
                var vis_ptr = vis_stk.unsafe_origin_cast[MutAnyOrigin]()
                if not use_stk:
                    heap_q = _DfmCpuBuf[Int8](2 * x_elems, False)
                    heap_xs = _DfmCpuBuf[Float32](2 * total_grp, False)
                    if heap_q.addr == 0 or heap_xs.addr == 0:
                        _ = heap_q^
                        _ = heap_xs^
                        _ = heap_vis^
                        return False
                    q_base = heap_q.ptr()
                    xs_base = heap_xs.ptr()
                    comptime if NEED_VIS:
                        heap_vis = _DfmCpuBuf[Int32](total_grp, False)
                        if heap_vis.addr == 0:
                            _ = heap_q^
                            _ = heap_xs^
                            _ = heap_vis^
                            return False
                        vis_ptr = heap_vis.ptr()

                var xeh_ptr = q_base
                var xoh_ptr = q_base.unsafe_offset(m_total * half_k) if BITS == 4 else q_base
                var xel_ptr = q_base.unsafe_offset(2 * m_total * half_k) if BITS == 4 else q_base.unsafe_offset(x_elems)
                var xol_ptr = q_base.unsafe_offset(3 * m_total * half_k) if BITS == 4 else q_base.unsafe_offset(x_elems)
                var x16_ptr = q_base.unsafe_bitcast[Int16]()
                var xsc_ptr = xs_base
                var xsum_ptr = xs_base.unsafe_offset(total_grp)

                for m in range(m_total):
                    var x_base = m * k_in
                    var xm_half = m * half_k
                    var xm_grp = m * num_groups
                    for g in range(num_groups):
                        var g_k = g * GROUP_SIZE
                        var amax_v = SIMD[DType.float32, 8](0.0)
                        var xsum_v = SIMD[DType.float32, 8](0.0)
                        var asum_v = SIMD[DType.float32, 8](0.0)
                        var i = 0
                        while i < GROUP_SIZE:
                            var xv = x_ptr.unsafe_load[width=8](x_base + g_k + i).cast[DType.float32]()
                            xsum_v += xv
                            var axv = abs(xv)
                            asum_v += axv
                            amax_v = max(amax_v, axv)
                            i += 8
                        var amax = amax_v.reduce_max()
                        var x_sum = xsum_v.reduce_add()
                        var sum_abs = asum_v.reduce_add()
                        var sum_other = sum_abs - amax
                        var dr_bad = sum_other > Float32(0.0) and Float32(GROUP_SIZE - 1) * amax > DR_LIMIT * sum_other
                        if not dr_bad and amax > Float32(0.0):
                            var qtr_amax = Float32(0.25) * amax
                            var tiny_thresh = amax * Float32(6.103515625e-5)
                            var small_v = SIMD[DType.float32, 8](0.0)
                            var cnt_v = SIMD[DType.float32, 8](0.0)
                            var tiny_any = False
                            var si = 0
                            while si < GROUP_SIZE:
                                var axv = abs(x_ptr.unsafe_load[width=8](x_base + g_k + si).cast[DType.float32]())
                                var pos = axv.gt(SIMD[DType.float32, 8](0.0))
                                var is_sm = pos & axv.lt(qtr_amax)
                                small_v += is_sm.select(axv, SIMD[DType.float32, 8](0.0))
                                cnt_v += is_sm.select(SIMD[DType.float32, 8](1.0), SIMD[DType.float32, 8](0.0))
                                if (pos & axv.lt(tiny_thresh)).reduce_or():
                                    tiny_any = True
                                si += 8
                            var sum_small = small_v.reduce_add()
                            var cnt_small = cnt_v.reduce_add()
                            if tiny_any or (cnt_small > Float32(0.0) and cnt_small * amax > DR_LIMIT * sum_small):
                                dr_bad = True
                        if (
                            not (x_sum == x_sum)
                            or not (amax == amax)
                            or not (sum_abs == sum_abs)
                            or amax > Float32(32768.0)
                            or (amax > Float32(0.0) and amax < Float32(1.0e-30))
                            or dr_bad
                        ):
                            _ = heap_q^
                            _ = heap_xs^
                            _ = heap_vis^
                            return False
                        var x_sc = amax / Q16_MAX if amax > Float32(0.0) else Float32(0.0)
                        var inv = Q16_MAX / amax if amax > Float32(0.0) else Float32(0.0)
                        xsc_ptr[unsafe_offset=xm_grp + g] = x_sc
                        xsum_ptr[unsafe_offset=xm_grp + g] = x_sum

                        comptime if BITS == 4:
                            var vis_v = SIMD[DType.int32, 8](0)
                            var j = 0
                            while j < GROUP_SIZE:
                                var v0 = x_ptr.unsafe_load[width=8](x_base + g_k + j).cast[DType.float32]()
                                var v1 = x_ptr.unsafe_load[width=8](x_base + g_k + j + 8).cast[DType.float32]()
                                var dd0 = v0.deinterleave()
                                var dd1 = v1.deinterleave()
                                var ve = dd0[0].join(dd1[0]) * inv
                                var vo = dd0[1].join(dd1[1]) * inv
                                var ae = ve.ge(Float32(0.0)).select(SIMD[DType.float32, 8](0.5), SIMD[DType.float32, 8](-0.5))
                                var ao = vo.ge(Float32(0.0)).select(SIMD[DType.float32, 8](0.5), SIMD[DType.float32, 8](-0.5))
                                var vie = min(max((ve + ae).cast[DType.int32](), Q16_LO), Q16_HI)
                                var vio = min(max((vo + ao).cast[DType.int32](), Q16_LO), Q16_HI)
                                comptime if NEED_VIS:
                                    vis_v += vie + vio
                                var he = (vie + Q16_HALF) >> Q16_SH
                                var le = vie - (he << Q16_SH)
                                var ho = (vio + Q16_HALF) >> Q16_SH
                                var lo = vio - (ho << Q16_SH)
                                var boff = (g_k + j) >> 1
                                xeh_ptr.unsafe_store[width=8](xm_half + boff, he.cast[DType.int8]())
                                xel_ptr.unsafe_store[width=8](xm_half + boff, le.cast[DType.int8]())
                                xoh_ptr.unsafe_store[width=8](xm_half + boff, ho.cast[DType.int8]())
                                xol_ptr.unsafe_store[width=8](xm_half + boff, lo.cast[DType.int8]())
                                j += 16
                            comptime if NEED_VIS:
                                vis_ptr[unsafe_offset=xm_grp + g] = vis_v.reduce_add()
                        elif USE_W8_I16_AVX2:
                            var vis_v = SIMD[DType.int32, 8](0)
                            var j = 0
                            while j < GROUP_SIZE:
                                var vf = x_ptr.unsafe_load[width=8](x_base + g_k + j).cast[DType.float32]() * inv
                                var af = vf.ge(Float32(0.0)).select(SIMD[DType.float32, 8](0.5), SIMD[DType.float32, 8](-0.5))
                                var vi = min(max((vf + af).cast[DType.int32](), Q16_LO), Q16_HI)
                                comptime if NEED_VIS:
                                    vis_v += vi
                                x16_ptr.unsafe_store[width=8](x_base + g_k + j, vi.cast[DType.int16]())
                                j += 8
                            comptime if NEED_VIS:
                                vis_ptr[unsafe_offset=xm_grp + g] = vis_v.reduce_add()
                        else:
                            var vis_v = SIMD[DType.int32, 8](0)
                            var j = 0
                            while j < GROUP_SIZE:
                                var vf = x_ptr.unsafe_load[width=8](x_base + g_k + j).cast[DType.float32]() * inv
                                var af = vf.ge(Float32(0.0)).select(SIMD[DType.float32, 8](0.5), SIMD[DType.float32, 8](-0.5))
                                var vi = min(max((vf + af).cast[DType.int32](), Q16_LO), Q16_HI)
                                comptime if NEED_VIS:
                                    vis_v += vi
                                var hi = (vi + Q16_HALF) >> Q16_SH
                                var lo = vi - (hi << Q16_SH)
                                xeh_ptr.unsafe_store[width=8](x_base + g_k + j, hi.cast[DType.int8]())
                                xel_ptr.unsafe_store[width=8](x_base + g_k + j, lo.cast[DType.int8]())
                                j += 8
                            comptime if NEED_VIS:
                                vis_ptr[unsafe_offset=xm_grp + g] = vis_v.reduce_add()

                var da = stack_allocation[16, Int64]()
                da[unsafe_offset=0] = Int64(Int(xeh_ptr))
                da[unsafe_offset=1] = Int64(Int(xoh_ptr))
                da[unsafe_offset=2] = Int64(Int(xel_ptr))
                da[unsafe_offset=3] = Int64(Int(xol_ptr))
                da[unsafe_offset=4] = Int64(Int(xsc_ptr))
                da[unsafe_offset=5] = Int64(Int(xsum_ptr))
                da[unsafe_offset=6] = Int64(Int(wb_ptr))
                da[unsafe_offset=7] = Int64(Int(s_ptr))
                da[unsafe_offset=8] = Int64(Int(b_ptr))
                da[unsafe_offset=9] = Int64(Int(res_ptr))
                da[unsafe_offset=10] = Int64(Int(out_ptr))
                da[unsafe_offset=11] = Int64(m_total)
                da[unsafe_offset=12] = Int64(n_out)
                da[unsafe_offset=13] = Int64(k_in)
                da[unsafe_offset=14] = Int64(num_groups)
                da[unsafe_offset=15] = Int64(Int(vis_ptr))
                var da_p = da.unsafe_origin_cast[MutAnyOrigin]()

                def _decode_q16_x86_cb(ns64: Int64, ne64: Int64, ua: Pointer[Int64, MutAnyOrigin]):
                    comptime MASK0F_16 = SIMD[DType.uint8, 16](0x0F)
                    comptime SH4_16 = SIMD[DType.uint8, 16](4)
                    comptime MASK0F_32 = SIMD[DType.uint8, 32](0x0F)
                    comptime SH4_32 = SIMD[DType.uint8, 32](4)
                    comptime MASK0F_64 = SIMD[DType.uint8, 64](0x0F)
                    comptime SH4_64 = SIMD[DType.uint8, 64](4)
                    comptime Z8 = SIMD[DType.int32, 8](0)
                    comptime Z16 = SIMD[DType.int32, 16](0)
                    comptime SH8 = SIMD[DType.int32, 8](8)
                    comptime SH8_16 = SIMD[DType.int32, 16](8)
                    comptime ONES16 = SIMD[DType.int16, 16](1)
                    var xeh_p = Pointer[Int8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=0]))
                    var xoh_p = Pointer[Int8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=1]))
                    var xel_p = Pointer[Int8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=2]))
                    var xol_p = Pointer[Int8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=3]))
                    var x16_p = xeh_p.unsafe_bitcast[Int16]()
                    var xsc_p = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=4]))
                    var xs_p = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=5]))
                    var wbp = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=6]))
                    var sp = Pointer[Scalar[ST], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=7]))
                    var bp = Pointer[Scalar[ST], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=8]))
                    var rp = Pointer[Scalar[OT], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=9]))
                    var op = Pointer[Scalar[OT], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=10]))
                    var mt = Int(ua[unsafe_offset=11])
                    var no = Int(ua[unsafe_offset=12])
                    var ki = Int(ua[unsafe_offset=13])
                    var ng = Int(ua[unsafe_offset=14])
                    var vis_p = Pointer[Int32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=15]))
                    var hk = ki >> 1
                    var n = Int(ns64)
                    var ne = Int(ne64)

                    while n + 4 <= ne:
                        var g0 = n * ng
                        var g1 = (n + 1) * ng
                        var g2 = (n + 2) * ng
                        var g3 = (n + 3) * ng
                        comptime if BITS == 4:
                            var wb0 = n * hk
                            var wb1 = (n + 1) * hk
                            var wb2 = (n + 2) * hk
                            var wb3 = (n + 3) * hk
                            for m in range(mt):
                                var xm_half = m * hk
                                var xm_grp = m * ng
                                var acc_v = SIMD[DType.float32, 4](0.0)
                                for g in range(ng):
                                    var g_boff = g * (GROUP_SIZE >> 1)
                                    var vis = Int32(0)
                                    comptime if NEED_VIS:
                                        vis = vis_p[unsafe_offset=xm_grp + g]
                                    var qv: SIMD[DType.float32, 4]
                                    comptime if GROUP_SIZE == 32:
                                        var xh32 = xeh_p.unsafe_load[width=16](xm_half + g_boff).join(xoh_p.unsafe_load[width=16](xm_half + g_boff))
                                        var xl32 = xel_p.unsafe_load[width=16](xm_half + g_boff).join(xol_p.unsafe_load[width=16](xm_half + g_boff))
                                        var b0 = wbp.unsafe_load[width=16](wb0 + g_boff)
                                        var b1 = wbp.unsafe_load[width=16](wb1 + g_boff)
                                        var b2 = wbp.unsafe_load[width=16](wb2 + g_boff)
                                        var b3 = wbp.unsafe_load[width=16](wb3 + g_boff)
                                        var q0 = (b0 & MASK0F_16).join(b0 >> SH4_16)
                                        var q1 = (b1 & MASK0F_16).join(b1 >> SH4_16)
                                        var q2 = (b2 & MASK0F_16).join(b2 >> SH4_16)
                                        var q3 = (b3 & MASK0F_16).join(b3 >> SH4_16)
                                        var a0: SIMD[DType.int32, 8]
                                        var a1: SIMD[DType.int32, 8]
                                        var a2: SIMD[DType.int32, 8]
                                        var a3: SIMD[DType.int32, 8]
                                        comptime if HAS_VNNI:
                                            a0 = _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(Z8, q0, xh32) << SH8, q0, xl32)
                                            a1 = _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(Z8, q1, xh32) << SH8, q1, xl32)
                                            a2 = _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(Z8, q2, xh32) << SH8, q2, xl32)
                                            a3 = _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(Z8, q3, xh32) << SH8, q3, xl32)
                                        else:
                                            a0 = (_dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(q0, xh32), ONES16) << SH8) + _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(q0, xl32), ONES16)
                                            a1 = (_dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(q1, xh32), ONES16) << SH8) + _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(q1, xl32), ONES16)
                                            a2 = (_dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(q2, xh32), ONES16) << SH8) + _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(q2, xl32), ONES16)
                                            a3 = (_dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(q3, xh32), ONES16) << SH8) + _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(q3, xl32), ONES16)
                                        qv = _dfm_x86_hsum4_i32_to_f32[BITS, HAS_BIAS](a0, a1, a2, a3, vis)
                                    elif USE_VNNI_512:
                                        var h0 = Z16; var l0 = Z16
                                        var h1 = Z16; var l1 = Z16
                                        var h2 = Z16; var l2 = Z16
                                        var h3 = Z16; var l3 = Z16
                                        var i = 0
                                        while i < (GROUP_SIZE >> 1):
                                            var boff = g_boff + i
                                            var xeh = xeh_p.unsafe_load[width=64](xm_half + boff)
                                            var xoh = xoh_p.unsafe_load[width=64](xm_half + boff)
                                            var xel = xel_p.unsafe_load[width=64](xm_half + boff)
                                            var xol = xol_p.unsafe_load[width=64](xm_half + boff)
                                            var b0 = wbp.unsafe_load[width=64](wb0 + boff)
                                            var q0e = b0 & MASK0F_64; var q0o = b0 >> SH4_64
                                            h0 = _dfm_x86_vpdpbusd_512(_dfm_x86_vpdpbusd_512(h0, q0e, xeh), q0o, xoh)
                                            l0 = _dfm_x86_vpdpbusd_512(_dfm_x86_vpdpbusd_512(l0, q0e, xel), q0o, xol)
                                            var b1 = wbp.unsafe_load[width=64](wb1 + boff)
                                            var q1e = b1 & MASK0F_64; var q1o = b1 >> SH4_64
                                            h1 = _dfm_x86_vpdpbusd_512(_dfm_x86_vpdpbusd_512(h1, q1e, xeh), q1o, xoh)
                                            l1 = _dfm_x86_vpdpbusd_512(_dfm_x86_vpdpbusd_512(l1, q1e, xel), q1o, xol)
                                            var b2 = wbp.unsafe_load[width=64](wb2 + boff)
                                            var q2e = b2 & MASK0F_64; var q2o = b2 >> SH4_64
                                            h2 = _dfm_x86_vpdpbusd_512(_dfm_x86_vpdpbusd_512(h2, q2e, xeh), q2o, xoh)
                                            l2 = _dfm_x86_vpdpbusd_512(_dfm_x86_vpdpbusd_512(l2, q2e, xel), q2o, xol)
                                            var b3 = wbp.unsafe_load[width=64](wb3 + boff)
                                            var q3e = b3 & MASK0F_64; var q3o = b3 >> SH4_64
                                            h3 = _dfm_x86_vpdpbusd_512(_dfm_x86_vpdpbusd_512(h3, q3e, xeh), q3o, xoh)
                                            l3 = _dfm_x86_vpdpbusd_512(_dfm_x86_vpdpbusd_512(l3, q3e, xel), q3o, xol)
                                            i += 64
                                        qv = _dfm_x86_hsum4_i32_512_to_f32[BITS, HAS_BIAS](
                                            (h0 << SH8_16) + l0, (h1 << SH8_16) + l1, (h2 << SH8_16) + l2, (h3 << SH8_16) + l3, vis
                                        )
                                    else:
                                        var a0 = Z8; var a1 = Z8; var a2 = Z8; var a3 = Z8
                                        var i = 0
                                        while i < (GROUP_SIZE >> 1):
                                            var boff = g_boff + i
                                            var xeh = xeh_p.unsafe_load[width=32](xm_half + boff)
                                            var xoh = xoh_p.unsafe_load[width=32](xm_half + boff)
                                            var xel = xel_p.unsafe_load[width=32](xm_half + boff)
                                            var xol = xol_p.unsafe_load[width=32](xm_half + boff)
                                            comptime if HAS_VNNI:
                                                var b0 = wbp.unsafe_load[width=32](wb0 + boff)
                                                var q0e = b0 & MASK0F_32; var q0o = b0 >> SH4_32
                                                var t0 = _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(Z8, q0e, xeh), q0o, xoh) << SH8
                                                t0 = _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(t0, q0e, xel), q0o, xol)
                                                a0 += t0
                                                var b1 = wbp.unsafe_load[width=32](wb1 + boff)
                                                var q1e = b1 & MASK0F_32; var q1o = b1 >> SH4_32
                                                var t1 = _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(Z8, q1e, xeh), q1o, xoh) << SH8
                                                t1 = _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(t1, q1e, xel), q1o, xol)
                                                a1 += t1
                                                var b2 = wbp.unsafe_load[width=32](wb2 + boff)
                                                var q2e = b2 & MASK0F_32; var q2o = b2 >> SH4_32
                                                var t2 = _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(Z8, q2e, xeh), q2o, xoh) << SH8
                                                t2 = _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(t2, q2e, xel), q2o, xol)
                                                a2 += t2
                                                var b3 = wbp.unsafe_load[width=32](wb3 + boff)
                                                var q3e = b3 & MASK0F_32; var q3o = b3 >> SH4_32
                                                var t3 = _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(Z8, q3e, xeh), q3o, xoh) << SH8
                                                t3 = _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(t3, q3e, xel), q3o, xol)
                                                a3 += t3
                                            else:
                                                var b0 = wbp.unsafe_load[width=32](wb0 + boff)
                                                var q0e = b0 & MASK0F_32; var q0o = b0 >> SH4_32
                                                var ph0 = _dfm_x86_pmaddubsw_256(q0e, xeh) + _dfm_x86_pmaddubsw_256(q0o, xoh)
                                                var pl0 = _dfm_x86_pmaddubsw_256(q0e, xel) + _dfm_x86_pmaddubsw_256(q0o, xol)
                                                a0 += (_dfm_x86_pmaddwd_256(ph0, ONES16) << SH8) + _dfm_x86_pmaddwd_256(pl0, ONES16)
                                                var b1 = wbp.unsafe_load[width=32](wb1 + boff)
                                                var q1e = b1 & MASK0F_32; var q1o = b1 >> SH4_32
                                                var ph1 = _dfm_x86_pmaddubsw_256(q1e, xeh) + _dfm_x86_pmaddubsw_256(q1o, xoh)
                                                var pl1 = _dfm_x86_pmaddubsw_256(q1e, xel) + _dfm_x86_pmaddubsw_256(q1o, xol)
                                                a1 += (_dfm_x86_pmaddwd_256(ph1, ONES16) << SH8) + _dfm_x86_pmaddwd_256(pl1, ONES16)
                                                var b2 = wbp.unsafe_load[width=32](wb2 + boff)
                                                var q2e = b2 & MASK0F_32; var q2o = b2 >> SH4_32
                                                var ph2 = _dfm_x86_pmaddubsw_256(q2e, xeh) + _dfm_x86_pmaddubsw_256(q2o, xoh)
                                                var pl2 = _dfm_x86_pmaddubsw_256(q2e, xel) + _dfm_x86_pmaddubsw_256(q2o, xol)
                                                a2 += (_dfm_x86_pmaddwd_256(ph2, ONES16) << SH8) + _dfm_x86_pmaddwd_256(pl2, ONES16)
                                                var b3 = wbp.unsafe_load[width=32](wb3 + boff)
                                                var q3e = b3 & MASK0F_32; var q3o = b3 >> SH4_32
                                                var ph3 = _dfm_x86_pmaddubsw_256(q3e, xeh) + _dfm_x86_pmaddubsw_256(q3o, xoh)
                                                var pl3 = _dfm_x86_pmaddubsw_256(q3e, xel) + _dfm_x86_pmaddubsw_256(q3o, xol)
                                                a3 += (_dfm_x86_pmaddwd_256(ph3, ONES16) << SH8) + _dfm_x86_pmaddwd_256(pl3, ONES16)
                                            i += 32
                                        qv = _dfm_x86_hsum4_i32_to_f32[BITS, HAS_BIAS](a0, a1, a2, a3, vis)
                                    var x_sc = SIMD[DType.float32, 4](xsc_p[unsafe_offset=xm_grp + g])
                                    var scv = SIMD[DType.float32, 4](
                                        Float32(sp[unsafe_offset=g0 + g]),
                                        Float32(sp[unsafe_offset=g1 + g]),
                                        Float32(sp[unsafe_offset=g2 + g]),
                                        Float32(sp[unsafe_offset=g3 + g]),
                                    )
                                    comptime if HAS_BIAS:
                                        var x_sum = SIMD[DType.float32, 4](xs_p[unsafe_offset=xm_grp + g])
                                        var biv = SIMD[DType.float32, 4](
                                            Float32(bp[unsafe_offset=g0 + g]),
                                            Float32(bp[unsafe_offset=g1 + g]),
                                            Float32(bp[unsafe_offset=g2 + g]),
                                            Float32(bp[unsafe_offset=g3 + g]),
                                        )
                                        acc_v += scv * (x_sc * qv) + biv * x_sum
                                    else:
                                        acc_v += scv * (x_sc * qv)
                                var ob = m * no + n
                                comptime if HAS_RES:
                                    op.unsafe_store[width=4](ob, (acc_v + rp.unsafe_load[width=4](ob).cast[DType.float32]()).cast[OT]())
                                else:
                                    op.unsafe_store[width=4](ob, acc_v.cast[OT]())
                        else:
                            var wb0 = n * ki
                            var wb1 = (n + 1) * ki
                            var wb2 = (n + 2) * ki
                            var wb3 = (n + 3) * ki
                            for m in range(mt):
                                var x_base = m * ki
                                var xm_grp = m * ng
                                var acc_v = SIMD[DType.float32, 4](0.0)
                                for g in range(ng):
                                    var g_k = g * GROUP_SIZE
                                    var vis = Int32(0)
                                    comptime if NEED_VIS:
                                        vis = vis_p[unsafe_offset=xm_grp + g]
                                    var qv: SIMD[DType.float32, 4]
                                    comptime if USE_W8_I16_AVX2:
                                        var a0 = Z8; var a1 = Z8; var a2 = Z8; var a3 = Z8
                                        var i = 0
                                        while i < GROUP_SIZE:
                                            var xv = x16_p.unsafe_load[width=16](x_base + g_k + i)
                                            a0 += _dfm_x86_pmaddwd_256(wbp.unsafe_load[width=16](wb0 + g_k + i).cast[DType.int16](), xv)
                                            a1 += _dfm_x86_pmaddwd_256(wbp.unsafe_load[width=16](wb1 + g_k + i).cast[DType.int16](), xv)
                                            a2 += _dfm_x86_pmaddwd_256(wbp.unsafe_load[width=16](wb2 + g_k + i).cast[DType.int16](), xv)
                                            a3 += _dfm_x86_pmaddwd_256(wbp.unsafe_load[width=16](wb3 + g_k + i).cast[DType.int16](), xv)
                                            i += 16
                                        qv = _dfm_x86_hsum4_i32_to_f32[BITS, HAS_BIAS](a0, a1, a2, a3, vis)
                                    elif USE_VNNI_512:
                                        var h0 = Z16; var l0 = Z16
                                        var h1 = Z16; var l1 = Z16
                                        var h2 = Z16; var l2 = Z16
                                        var h3 = Z16; var l3 = Z16
                                        var i = 0
                                        while i < GROUP_SIZE:
                                            var xh = xeh_p.unsafe_load[width=64](x_base + g_k + i)
                                            var xl = xel_p.unsafe_load[width=64](x_base + g_k + i)
                                            var q0 = wbp.unsafe_load[width=64](wb0 + g_k + i)
                                            h0 = _dfm_x86_vpdpbusd_512(h0, q0, xh); l0 = _dfm_x86_vpdpbusd_512(l0, q0, xl)
                                            var q1 = wbp.unsafe_load[width=64](wb1 + g_k + i)
                                            h1 = _dfm_x86_vpdpbusd_512(h1, q1, xh); l1 = _dfm_x86_vpdpbusd_512(l1, q1, xl)
                                            var q2 = wbp.unsafe_load[width=64](wb2 + g_k + i)
                                            h2 = _dfm_x86_vpdpbusd_512(h2, q2, xh); l2 = _dfm_x86_vpdpbusd_512(l2, q2, xl)
                                            var q3 = wbp.unsafe_load[width=64](wb3 + g_k + i)
                                            h3 = _dfm_x86_vpdpbusd_512(h3, q3, xh); l3 = _dfm_x86_vpdpbusd_512(l3, q3, xl)
                                            i += 64
                                        qv = _dfm_x86_hsum4_i32_512_to_f32[BITS, HAS_BIAS](
                                            (h0 << SH8_16) + l0, (h1 << SH8_16) + l1, (h2 << SH8_16) + l2, (h3 << SH8_16) + l3, vis
                                        )
                                    else:
                                        var h0 = Z8; var l0 = Z8
                                        var h1 = Z8; var l1 = Z8
                                        var h2 = Z8; var l2 = Z8
                                        var h3 = Z8; var l3 = Z8
                                        var i = 0
                                        while i < GROUP_SIZE:
                                            var xh = xeh_p.unsafe_load[width=32](x_base + g_k + i)
                                            var xl = xel_p.unsafe_load[width=32](x_base + g_k + i)
                                            var q0 = wbp.unsafe_load[width=32](wb0 + g_k + i)
                                            h0 = _dfm_x86_vpdpbusd_256(h0, q0, xh); l0 = _dfm_x86_vpdpbusd_256(l0, q0, xl)
                                            var q1 = wbp.unsafe_load[width=32](wb1 + g_k + i)
                                            h1 = _dfm_x86_vpdpbusd_256(h1, q1, xh); l1 = _dfm_x86_vpdpbusd_256(l1, q1, xl)
                                            var q2 = wbp.unsafe_load[width=32](wb2 + g_k + i)
                                            h2 = _dfm_x86_vpdpbusd_256(h2, q2, xh); l2 = _dfm_x86_vpdpbusd_256(l2, q2, xl)
                                            var q3 = wbp.unsafe_load[width=32](wb3 + g_k + i)
                                            h3 = _dfm_x86_vpdpbusd_256(h3, q3, xh); l3 = _dfm_x86_vpdpbusd_256(l3, q3, xl)
                                            i += 32
                                        qv = _dfm_x86_hsum4_i32_to_f32[BITS, HAS_BIAS](
                                            (h0 << SH8) + l0, (h1 << SH8) + l1, (h2 << SH8) + l2, (h3 << SH8) + l3, vis
                                        )
                                    var x_sc = SIMD[DType.float32, 4](xsc_p[unsafe_offset=xm_grp + g])
                                    var scv = SIMD[DType.float32, 4](
                                        Float32(sp[unsafe_offset=g0 + g]),
                                        Float32(sp[unsafe_offset=g1 + g]),
                                        Float32(sp[unsafe_offset=g2 + g]),
                                        Float32(sp[unsafe_offset=g3 + g]),
                                    )
                                    comptime if HAS_BIAS:
                                        var x_sum = SIMD[DType.float32, 4](xs_p[unsafe_offset=xm_grp + g])
                                        var biv = SIMD[DType.float32, 4](
                                            Float32(bp[unsafe_offset=g0 + g]),
                                            Float32(bp[unsafe_offset=g1 + g]),
                                            Float32(bp[unsafe_offset=g2 + g]),
                                            Float32(bp[unsafe_offset=g3 + g]),
                                        )
                                        acc_v += scv * (x_sc * qv) + biv * x_sum
                                    else:
                                        acc_v += scv * (x_sc * qv)
                                var ob = m * no + n
                                comptime if HAS_RES:
                                    op.unsafe_store[width=4](ob, (acc_v + rp.unsafe_load[width=4](ob).cast[DType.float32]()).cast[OT]())
                                else:
                                    op.unsafe_store[width=4](ob, acc_v.cast[OT]())
                        n += 4

                    while n < ne:
                        var w_g_base = n * ng
                        comptime if BITS == 4:
                            var w_b_base = n * hk
                            for m in range(mt):
                                var xm_half = m * hk
                                var xm_grp = m * ng
                                var acc = Float32(0.0)
                                for g in range(ng):
                                    var g_boff = g * (GROUP_SIZE >> 1)
                                    var vis = Int32(0)
                                    comptime if NEED_VIS:
                                        vis = vis_p[unsafe_offset=xm_grp + g]
                                    var qv: Float32
                                    comptime if GROUP_SIZE == 32:
                                        var xh32 = xeh_p.unsafe_load[width=16](xm_half + g_boff).join(xoh_p.unsafe_load[width=16](xm_half + g_boff))
                                        var xl32 = xel_p.unsafe_load[width=16](xm_half + g_boff).join(xol_p.unsafe_load[width=16](xm_half + g_boff))
                                        var b = wbp.unsafe_load[width=16](w_b_base + g_boff)
                                        var q = (b & MASK0F_16).join(b >> SH4_16)
                                        var a: SIMD[DType.int32, 8]
                                        comptime if HAS_VNNI:
                                            a = _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(Z8, q, xh32) << SH8, q, xl32)
                                        else:
                                            a = (_dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(q, xh32), ONES16) << SH8) + _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(q, xl32), ONES16)
                                        qv = _dfm_x86_hsum1_i32_to_f32[BITS, HAS_BIAS](a, vis)
                                    elif USE_VNNI_512:
                                        var h = Z16; var l = Z16
                                        var i = 0
                                        while i < (GROUP_SIZE >> 1):
                                            var boff = g_boff + i
                                            var b = wbp.unsafe_load[width=64](w_b_base + boff)
                                            var qe = b & MASK0F_64; var qo = b >> SH4_64
                                            h = _dfm_x86_vpdpbusd_512(_dfm_x86_vpdpbusd_512(h, qe, xeh_p.unsafe_load[width=64](xm_half + boff)), qo, xoh_p.unsafe_load[width=64](xm_half + boff))
                                            l = _dfm_x86_vpdpbusd_512(_dfm_x86_vpdpbusd_512(l, qe, xel_p.unsafe_load[width=64](xm_half + boff)), qo, xol_p.unsafe_load[width=64](xm_half + boff))
                                            i += 64
                                        var a16 = (h << SH8_16) + l
                                        qv = _dfm_x86_hsum1_i32_to_f32[BITS, HAS_BIAS](a16.slice[8, offset=0]() + a16.slice[8, offset=8](), vis)
                                    else:
                                        var a = Z8
                                        var i = 0
                                        while i < (GROUP_SIZE >> 1):
                                            var boff = g_boff + i
                                            var xeh = xeh_p.unsafe_load[width=32](xm_half + boff)
                                            var xoh = xoh_p.unsafe_load[width=32](xm_half + boff)
                                            var xel = xel_p.unsafe_load[width=32](xm_half + boff)
                                            var xol = xol_p.unsafe_load[width=32](xm_half + boff)
                                            var b = wbp.unsafe_load[width=32](w_b_base + boff)
                                            var qe = b & MASK0F_32; var qo = b >> SH4_32
                                            comptime if HAS_VNNI:
                                                var t = _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(Z8, qe, xeh), qo, xoh) << SH8
                                                a += _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(t, qe, xel), qo, xol)
                                            else:
                                                var ph = _dfm_x86_pmaddubsw_256(qe, xeh) + _dfm_x86_pmaddubsw_256(qo, xoh)
                                                var pl = _dfm_x86_pmaddubsw_256(qe, xel) + _dfm_x86_pmaddubsw_256(qo, xol)
                                                a += (_dfm_x86_pmaddwd_256(ph, ONES16) << SH8) + _dfm_x86_pmaddwd_256(pl, ONES16)
                                            i += 32
                                        qv = _dfm_x86_hsum1_i32_to_f32[BITS, HAS_BIAS](a, vis)
                                    var x_sc = xsc_p[unsafe_offset=xm_grp + g]
                                    var sc = Float32(sp[unsafe_offset=w_g_base + g])
                                    comptime if HAS_BIAS:
                                        acc += sc * (x_sc * qv) + Float32(bp[unsafe_offset=w_g_base + g]) * xs_p[unsafe_offset=xm_grp + g]
                                    else:
                                        acc += sc * (x_sc * qv)
                                var ob = m * no + n
                                comptime if HAS_RES:
                                    op[unsafe_offset=ob] = Scalar[OT](acc + Float32(rp[unsafe_offset=ob]))
                                else:
                                    op[unsafe_offset=ob] = Scalar[OT](acc)
                        else:
                            var w_b_base = n * ki
                            for m in range(mt):
                                var x_base = m * ki
                                var xm_grp = m * ng
                                var acc = Float32(0.0)
                                for g in range(ng):
                                    var g_k = g * GROUP_SIZE
                                    var vis = Int32(0)
                                    comptime if NEED_VIS:
                                        vis = vis_p[unsafe_offset=xm_grp + g]
                                    var qv: Float32
                                    comptime if USE_W8_I16_AVX2:
                                        var a = Z8
                                        var i = 0
                                        while i < GROUP_SIZE:
                                            a += _dfm_x86_pmaddwd_256(
                                                wbp.unsafe_load[width=16](w_b_base + g_k + i).cast[DType.int16](),
                                                x16_p.unsafe_load[width=16](x_base + g_k + i),
                                            )
                                            i += 16
                                        qv = _dfm_x86_hsum1_i32_to_f32[BITS, HAS_BIAS](a, vis)
                                    elif USE_VNNI_512:
                                        var h = Z16; var l = Z16
                                        var i = 0
                                        while i < GROUP_SIZE:
                                            var q = wbp.unsafe_load[width=64](w_b_base + g_k + i)
                                            h = _dfm_x86_vpdpbusd_512(h, q, xeh_p.unsafe_load[width=64](x_base + g_k + i))
                                            l = _dfm_x86_vpdpbusd_512(l, q, xel_p.unsafe_load[width=64](x_base + g_k + i))
                                            i += 64
                                        var a16 = (h << SH8_16) + l
                                        qv = _dfm_x86_hsum1_i32_to_f32[BITS, HAS_BIAS](a16.slice[8, offset=0]() + a16.slice[8, offset=8](), vis)
                                    else:
                                        var h = Z8; var l = Z8
                                        var i = 0
                                        while i < GROUP_SIZE:
                                            var q = wbp.unsafe_load[width=32](w_b_base + g_k + i)
                                            h = _dfm_x86_vpdpbusd_256(h, q, xeh_p.unsafe_load[width=32](x_base + g_k + i))
                                            l = _dfm_x86_vpdpbusd_256(l, q, xel_p.unsafe_load[width=32](x_base + g_k + i))
                                            i += 32
                                        qv = _dfm_x86_hsum1_i32_to_f32[BITS, HAS_BIAS]((h << SH8) + l, vis)
                                    var x_sc = xsc_p[unsafe_offset=xm_grp + g]
                                    var sc = Float32(sp[unsafe_offset=w_g_base + g])
                                    comptime if HAS_BIAS:
                                        acc += sc * (x_sc * qv) + Float32(bp[unsafe_offset=w_g_base + g]) * xs_p[unsafe_offset=xm_grp + g]
                                    else:
                                        acc += sc * (x_sc * qv)
                                var ob = m * no + n
                                comptime if HAS_RES:
                                    op[unsafe_offset=ob] = Scalar[OT](acc + Float32(rp[unsafe_offset=ob]))
                                else:
                                    op[unsafe_offset=ob] = Scalar[OT](acc)
                        n += 1

                if n_out >= 16 and nw > 1:
                    var chunk_rows = max(16, (((n_out // (nw * 4)) + 3) // 4) * 4)
                    _dfm_cpu_par_range(par_fn, par_ctx, n_out, chunk_rows, min(nw, max(1, (n_out + chunk_rows - 1) // chunk_rows)), _decode_q16_x86_cb, da_p)
                else:
                    _decode_q16_x86_cb(0, Int64(n_out), da_p)
                _ = heap_q^
                _ = heap_xs^
                _ = heap_vis^
                return True
            else:
                return False
        else:
            return False

    @no_inline
    def _dfm_cpu_qmm_q16_prefill[
        XT: DType,
        ST: DType,
        OT: DType,
        BITS: Int,
        GROUP_SIZE: Int,
        HAS_BIAS: Bool,
        HAS_RES: Bool,
    ](
        x_ptr: Pointer[Scalar[XT], MutAnyOrigin],
        wb_ptr: Pointer[UInt8, MutAnyOrigin],
        s_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        b_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        res_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        out_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        m_total: Int,
        n_out: Int,
        k_in: Int,
        num_groups: Int,
        nw: Int,
        par_fn: Int,
        par_ctx: Int,
    ) -> Bool:
        comptime if CompilationTarget.has_neon():
            comptime if CompilationTarget._has_feature["dotprod"]() and (XT == DType.float16 or XT == DType.bfloat16) and (OT == DType.float16 or OT == DType.bfloat16) and (BITS == 4 or BITS == 8) and GROUP_SIZE >= 32 and (GROUP_SIZE % 32) == 0 and GROUP_SIZE <= 256:
                comptime Q16_MAX = Float32(32639.0)
                comptime Q16_LO = SIMD[DType.int32, 8](-32639)
                comptime Q16_HI = SIMD[DType.int32, 8](32639)
                comptime Q16_HALF = SIMD[DType.int32, 8](128)
                comptime Q16_SH = SIMD[DType.int32, 8](8)
                comptime DR_LIMIT = Float32(64.0) if (XT == DType.float16 or OT == DType.float16) else Float32(256.0)
                comptime NEED_VIS = (BITS == 4 and not HAS_BIAS) or (BITS == 8 and HAS_BIAS)

                # Upfront per-group scale/sum and finiteness validation before writing any output
                # (guarantees exact fallback safety even when HAS_RES aliases out_ptr in-place).
                var total_grp = m_total * num_groups
                var xsc_buf = _DfmCpuBuf[Float32](total_grp, False)
                var xsum_buf = _DfmCpuBuf[Float32](total_grp, False)
                var xinv_buf = _DfmCpuBuf[Float32](total_grp, False)
                if xsc_buf.addr == 0 or xsum_buf.addr == 0 or xinv_buf.addr == 0:
                    return False
                var xsc_all = xsc_buf.ptr()
                var xsum_all = xsum_buf.ptr()
                var xinv_all = xinv_buf.ptr()

                for m in range(m_total):
                    var x_base = m * k_in
                    var xm_grp = m * num_groups
                    for g in range(num_groups):
                        var g_k = g * GROUP_SIZE
                        var amax_v = SIMD[DType.float32, 8](0.0)
                        var xsum_v = SIMD[DType.float32, 8](0.0)
                        var asum_v = SIMD[DType.float32, 8](0.0)
                        var i = 0
                        while i < GROUP_SIZE:
                            var xv = x_ptr.unsafe_load[width=8](x_base + g_k + i).cast[DType.float32]()
                            xsum_v += xv
                            var axv = abs(xv)
                            asum_v += axv
                            amax_v = max(amax_v, axv)
                            i += 8
                        var amax = amax_v.reduce_max()
                        var x_sum = xsum_v.reduce_add()
                        var sum_abs = asum_v.reduce_add()
                        var sum_other = sum_abs - amax
                        var dr_bad = sum_other > Float32(0.0) and Float32(GROUP_SIZE - 1) * amax > DR_LIMIT * sum_other
                        if not dr_bad and amax > Float32(0.0):
                            var qtr_amax = Float32(0.25) * amax
                            var tiny_thresh = amax * Float32(6.103515625e-5)
                            var small_v = SIMD[DType.float32, 8](0.0)
                            var cnt_v = SIMD[DType.float32, 8](0.0)
                            var tiny_any = False
                            var si = 0
                            while si < GROUP_SIZE:
                                var axv = abs(x_ptr.unsafe_load[width=8](x_base + g_k + si).cast[DType.float32]())
                                var pos = axv.gt(SIMD[DType.float32, 8](0.0))
                                var is_sm = pos & axv.lt(qtr_amax)
                                small_v += is_sm.select(axv, SIMD[DType.float32, 8](0.0))
                                cnt_v += is_sm.select(SIMD[DType.float32, 8](1.0), SIMD[DType.float32, 8](0.0))
                                if (pos & axv.lt(tiny_thresh)).reduce_or():
                                    tiny_any = True
                                si += 8
                            var sum_small = small_v.reduce_add()
                            var cnt_small = cnt_v.reduce_add()
                            if tiny_any or (cnt_small > Float32(0.0) and cnt_small * amax > DR_LIMIT * sum_small):
                                dr_bad = True
                        if (
                            not (x_sum == x_sum)
                            or not (amax == amax)
                            or not (sum_abs == sum_abs)
                            or amax > Float32(32768.0)
                            or (amax > Float32(0.0) and amax < Float32(1.0e-30))
                            or dr_bad
                        ):
                            _ = xsc_buf^
                            _ = xsum_buf^
                            _ = xinv_buf^
                            return False
                        xsc_all[unsafe_offset=xm_grp + g] = amax / Q16_MAX if amax > Float32(0.0) else Float32(0.0)
                        xinv_all[unsafe_offset=xm_grp + g] = Q16_MAX / amax if amax > Float32(0.0) else Float32(0.0)
                        xsum_all[unsafe_offset=xm_grp + g] = x_sum

                var m_blk = min(m_total, 64)
                var vis_buf = _DfmCpuBuf[Int32]()
                var vis_blk = Pointer[Int32, MutAnyOrigin](unsafe_from_address=Int(xsc_all))
                comptime if NEED_VIS:
                    vis_buf = _DfmCpuBuf[Int32](m_blk * num_groups, False)
                    if vis_buf.addr == 0:
                        return False
                    vis_blk = vis_buf.ptr()

                comptime if CompilationTarget._has_feature["i8mm"]():
                    var m_pairs_max = (m_blk + 1) >> 1
                    var xp_len = m_pairs_max * num_groups * (GROUP_SIZE * 2)
                    var xp_hi_buf = _DfmCpuBuf[Int8](xp_len, True)
                    var xp_lo_buf = _DfmCpuBuf[Int8](xp_len, True)
                    if xp_hi_buf.addr == 0 or xp_lo_buf.addr == 0:
                        return False
                    var xp_hi_p = xp_hi_buf.ptr()
                    var xp_lo_p = xp_lo_buf.ptr()
                    var n_panels8 = n_out >> 3
                    var has_n4 = (n_out & 4) != 0
                    var total_panels = n_panels8 + (1 if has_n4 else 0)
                    var p_step = 2 if total_panels >= nw * 4 else 1

                    var pa = stack_allocation[16, Int64]()
                    pa[unsafe_offset=0] = Int64(Int(xp_hi_p))
                    pa[unsafe_offset=1] = Int64(Int(xp_lo_p))
                    pa[unsafe_offset=2] = Int64(Int(xsc_all))
                    pa[unsafe_offset=3] = Int64(Int(xsum_all))
                    pa[unsafe_offset=4] = Int64(Int(wb_ptr))
                    pa[unsafe_offset=5] = Int64(Int(s_ptr))
                    pa[unsafe_offset=6] = Int64(Int(b_ptr))
                    pa[unsafe_offset=7] = Int64(Int(res_ptr))
                    pa[unsafe_offset=8] = Int64(Int(out_ptr))
                    pa[unsafe_offset=11] = Int64(n_out)
                    pa[unsafe_offset=12] = Int64(k_in)
                    pa[unsafe_offset=13] = Int64(num_groups)
                    pa[unsafe_offset=14] = Int64(n_panels8)
                    pa[unsafe_offset=15] = Int64(Int(vis_blk))
                    var pa_p = pa.unsafe_origin_cast[MutAnyOrigin]()

                    def _prefill_smmla_cb(ps64: Int64, pe64: Int64, ua: Pointer[Int64, MutAnyOrigin]):
                        comptime SMMLA_CH = GROUP_SIZE >> 3
                        comptime PAIR_BYTES = GROUP_SIZE * 2
                        var xph = Pointer[Int8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=0]))
                        var xpl = Pointer[Int8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=1]))
                        var xsc_p = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=2]))
                        var xs_p = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=3]))
                        var wbp = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=4]))
                        var sp = Pointer[Scalar[ST], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=5]))
                        var bp = Pointer[Scalar[ST], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=6]))
                        var rp = Pointer[Scalar[OT], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=7]))
                        var op = Pointer[Scalar[OT], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=8]))
                        var mb = Int(ua[unsafe_offset=9])
                        var mc = Int(ua[unsafe_offset=10])
                        var no = Int(ua[unsafe_offset=11])
                        var ki = Int(ua[unsafe_offset=12])
                        var ng = Int(ua[unsafe_offset=13])
                        var np8 = Int(ua[unsafe_offset=14])
                        var vis_p = Pointer[Int32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=15]))
                        var wb_stride = (ki >> 1) if BITS == 4 else ki
                        var acc = stack_allocation[64 * 8, Float32]()
                        var wp = stack_allocation[4 * PAIR_BYTES, Int8]().unsafe_origin_cast[MutAnyOrigin]()

                        for np in range(Int(ps64), Int(pe64)):
                            if np < np8:
                                var n = np << 3
                                for idx in range(mc * 8):
                                    acc[unsafe_offset=idx] = Float32(0.0)
                                for g in range(ng):
                                    var g_off = g * (GROUP_SIZE >> 1) if BITS == 4 else g * GROUP_SIZE
                                    var scv0 = SIMD[DType.float32, 4](
                                        Float32(sp[unsafe_offset=(n + 0) * ng + g]),
                                        Float32(sp[unsafe_offset=(n + 1) * ng + g]),
                                        Float32(sp[unsafe_offset=(n + 2) * ng + g]),
                                        Float32(sp[unsafe_offset=(n + 3) * ng + g]),
                                    )
                                    var scv1 = SIMD[DType.float32, 4](
                                        Float32(sp[unsafe_offset=(n + 4) * ng + g]),
                                        Float32(sp[unsafe_offset=(n + 5) * ng + g]),
                                        Float32(sp[unsafe_offset=(n + 6) * ng + g]),
                                        Float32(sp[unsafe_offset=(n + 7) * ng + g]),
                                    )
                                    var biv0 = SIMD[DType.float32, 4](0.0)
                                    var biv1 = SIMD[DType.float32, 4](0.0)
                                    comptime if HAS_BIAS:
                                        biv0 = SIMD[DType.float32, 4](
                                            Float32(bp[unsafe_offset=(n + 0) * ng + g]),
                                            Float32(bp[unsafe_offset=(n + 1) * ng + g]),
                                            Float32(bp[unsafe_offset=(n + 2) * ng + g]),
                                            Float32(bp[unsafe_offset=(n + 3) * ng + g]),
                                        )
                                        biv1 = SIMD[DType.float32, 4](
                                            Float32(bp[unsafe_offset=(n + 4) * ng + g]),
                                            Float32(bp[unsafe_offset=(n + 5) * ng + g]),
                                            Float32(bp[unsafe_offset=(n + 6) * ng + g]),
                                            Float32(bp[unsafe_offset=(n + 7) * ng + g]),
                                        )

                                    _dfm_qmm_pack_smmla_pair[BITS, GROUP_SIZE](wbp, n + 0, n + 1, wb_stride, g_off, wp, 0)
                                    _dfm_qmm_pack_smmla_pair[BITS, GROUP_SIZE](wbp, n + 2, n + 3, wb_stride, g_off, wp, PAIR_BYTES)
                                    _dfm_qmm_pack_smmla_pair[BITS, GROUP_SIZE](wbp, n + 4, n + 5, wb_stride, g_off, wp, 2 * PAIR_BYTES)
                                    _dfm_qmm_pack_smmla_pair[BITS, GROUP_SIZE](wbp, n + 6, n + 7, wb_stride, g_off, wp, 3 * PAIR_BYTES)

                                    var m = 0
                                    while m + 4 <= mc:
                                        var mp0 = ((m >> 1) * ng + g) * PAIR_BYTES
                                        var mp1 = (((m >> 1) + 1) * ng + g) * PAIR_BYTES
                                        var h00 = SIMD[DType.int32, 4](0); var h01 = SIMD[DType.int32, 4](0)
                                        var h02 = SIMD[DType.int32, 4](0); var h03 = SIMD[DType.int32, 4](0)
                                        var h10 = SIMD[DType.int32, 4](0); var h11 = SIMD[DType.int32, 4](0)
                                        var h12 = SIMD[DType.int32, 4](0); var h13 = SIMD[DType.int32, 4](0)
                                        var l00 = SIMD[DType.int32, 4](0); var l01 = SIMD[DType.int32, 4](0)
                                        var l02 = SIMD[DType.int32, 4](0); var l03 = SIMD[DType.int32, 4](0)
                                        var l10 = SIMD[DType.int32, 4](0); var l11 = SIMD[DType.int32, 4](0)
                                        var l12 = SIMD[DType.int32, 4](0); var l13 = SIMD[DType.int32, 4](0)
                                        for ch in range(SMMLA_CH):
                                            var off = ch << 4
                                            var b0 = wp.unsafe_load[width=16](off)
                                            var b1 = wp.unsafe_load[width=16](PAIR_BYTES + off)
                                            var b2 = wp.unsafe_load[width=16](2 * PAIR_BYTES + off)
                                            var b3 = wp.unsafe_load[width=16](3 * PAIR_BYTES + off)
                                            var ah0 = xph.unsafe_load[width=16](mp0 + off)
                                            var ah1 = xph.unsafe_load[width=16](mp1 + off)
                                            h00 = _dfm_arm64_smmla(h00, ah0, b0); h01 = _dfm_arm64_smmla(h01, ah0, b1)
                                            h02 = _dfm_arm64_smmla(h02, ah0, b2); h03 = _dfm_arm64_smmla(h03, ah0, b3)
                                            h10 = _dfm_arm64_smmla(h10, ah1, b0); h11 = _dfm_arm64_smmla(h11, ah1, b1)
                                            h12 = _dfm_arm64_smmla(h12, ah1, b2); h13 = _dfm_arm64_smmla(h13, ah1, b3)
                                            var al0 = xpl.unsafe_load[width=16](mp0 + off)
                                            var al1 = xpl.unsafe_load[width=16](mp1 + off)
                                            l00 = _dfm_arm64_smmla(l00, al0, b0); l01 = _dfm_arm64_smmla(l01, al0, b1)
                                            l02 = _dfm_arm64_smmla(l02, al0, b2); l03 = _dfm_arm64_smmla(l03, al0, b3)
                                            l10 = _dfm_arm64_smmla(l10, al1, b0); l11 = _dfm_arm64_smmla(l11, al1, b1)
                                            l12 = _dfm_arm64_smmla(l12, al1, b2); l13 = _dfm_arm64_smmla(l13, al1, b3)
                                        var vs0 = SIMD[DType.int32, 4](0)
                                        var vs1 = SIMD[DType.int32, 4](0)
                                        comptime if NEED_VIS:
                                            var v0 = vis_p[unsafe_offset=(m + 0) * ng + g]
                                            var v1 = vis_p[unsafe_offset=(m + 1) * ng + g]
                                            var v2 = vis_p[unsafe_offset=(m + 2) * ng + g]
                                            var v3 = vis_p[unsafe_offset=(m + 3) * ng + g]
                                            vs0 = SIMD[DType.int32, 4](v0, v0, v1, v1)
                                            vs1 = SIMD[DType.int32, 4](v2, v2, v3, v3)
                                        var c00 = _dfm_qmm_combine_q16_vec[BITS, HAS_BIAS](h00, l00, vs0)
                                        var c01 = _dfm_qmm_combine_q16_vec[BITS, HAS_BIAS](h01, l01, vs0)
                                        var c02 = _dfm_qmm_combine_q16_vec[BITS, HAS_BIAS](h02, l02, vs0)
                                        var c03 = _dfm_qmm_combine_q16_vec[BITS, HAS_BIAS](h03, l03, vs0)
                                        var c10 = _dfm_qmm_combine_q16_vec[BITS, HAS_BIAS](h10, l10, vs1)
                                        var c11 = _dfm_qmm_combine_q16_vec[BITS, HAS_BIAS](h11, l11, vs1)
                                        var c12 = _dfm_qmm_combine_q16_vec[BITS, HAS_BIAS](h12, l12, vs1)
                                        var c13 = _dfm_qmm_combine_q16_vec[BITS, HAS_BIAS](h13, l13, vs1)
                                        var xs0 = xsc_p[unsafe_offset=(mb + m + 0) * ng + g]
                                        var xs1 = xsc_p[unsafe_offset=(mb + m + 1) * ng + g]
                                        var xs2 = xsc_p[unsafe_offset=(mb + m + 2) * ng + g]
                                        var xs3 = xsc_p[unsafe_offset=(mb + m + 3) * ng + g]
                                        comptime if HAS_BIAS:
                                            var xm0 = xs_p[unsafe_offset=(mb + m + 0) * ng + g]
                                            var xm1 = xs_p[unsafe_offset=(mb + m + 1) * ng + g]
                                            var xm2 = xs_p[unsafe_offset=(mb + m + 2) * ng + g]
                                            var xm3 = xs_p[unsafe_offset=(mb + m + 3) * ng + g]
                                            acc.unsafe_store[width=4]((m + 0) * 8 + 0, acc.unsafe_load[width=4]((m + 0) * 8 + 0) + scv0 * (xs0 * SIMD[DType.float32, 4](c00[0], c00[1], c01[0], c01[1])) + biv0 * xm0)
                                            acc.unsafe_store[width=4]((m + 0) * 8 + 4, acc.unsafe_load[width=4]((m + 0) * 8 + 4) + scv1 * (xs0 * SIMD[DType.float32, 4](c02[0], c02[1], c03[0], c03[1])) + biv1 * xm0)
                                            acc.unsafe_store[width=4]((m + 1) * 8 + 0, acc.unsafe_load[width=4]((m + 1) * 8 + 0) + scv0 * (xs1 * SIMD[DType.float32, 4](c00[2], c00[3], c01[2], c01[3])) + biv0 * xm1)
                                            acc.unsafe_store[width=4]((m + 1) * 8 + 4, acc.unsafe_load[width=4]((m + 1) * 8 + 4) + scv1 * (xs1 * SIMD[DType.float32, 4](c02[2], c02[3], c03[2], c03[3])) + biv1 * xm1)
                                            acc.unsafe_store[width=4]((m + 2) * 8 + 0, acc.unsafe_load[width=4]((m + 2) * 8 + 0) + scv0 * (xs2 * SIMD[DType.float32, 4](c10[0], c10[1], c11[0], c11[1])) + biv0 * xm2)
                                            acc.unsafe_store[width=4]((m + 2) * 8 + 4, acc.unsafe_load[width=4]((m + 2) * 8 + 4) + scv1 * (xs2 * SIMD[DType.float32, 4](c12[0], c12[1], c13[0], c13[1])) + biv1 * xm2)
                                            acc.unsafe_store[width=4]((m + 3) * 8 + 0, acc.unsafe_load[width=4]((m + 3) * 8 + 0) + scv0 * (xs3 * SIMD[DType.float32, 4](c10[2], c10[3], c11[2], c11[3])) + biv0 * xm3)
                                            acc.unsafe_store[width=4]((m + 3) * 8 + 4, acc.unsafe_load[width=4]((m + 3) * 8 + 4) + scv1 * (xs3 * SIMD[DType.float32, 4](c12[2], c12[3], c13[2], c13[3])) + biv1 * xm3)
                                        else:
                                            acc.unsafe_store[width=4]((m + 0) * 8 + 0, acc.unsafe_load[width=4]((m + 0) * 8 + 0) + scv0 * (xs0 * SIMD[DType.float32, 4](c00[0], c00[1], c01[0], c01[1])))
                                            acc.unsafe_store[width=4]((m + 0) * 8 + 4, acc.unsafe_load[width=4]((m + 0) * 8 + 4) + scv1 * (xs0 * SIMD[DType.float32, 4](c02[0], c02[1], c03[0], c03[1])))
                                            acc.unsafe_store[width=4]((m + 1) * 8 + 0, acc.unsafe_load[width=4]((m + 1) * 8 + 0) + scv0 * (xs1 * SIMD[DType.float32, 4](c00[2], c00[3], c01[2], c01[3])))
                                            acc.unsafe_store[width=4]((m + 1) * 8 + 4, acc.unsafe_load[width=4]((m + 1) * 8 + 4) + scv1 * (xs1 * SIMD[DType.float32, 4](c02[2], c02[3], c03[2], c03[3])))
                                            acc.unsafe_store[width=4]((m + 2) * 8 + 0, acc.unsafe_load[width=4]((m + 2) * 8 + 0) + scv0 * (xs2 * SIMD[DType.float32, 4](c10[0], c10[1], c11[0], c11[1])))
                                            acc.unsafe_store[width=4]((m + 2) * 8 + 4, acc.unsafe_load[width=4]((m + 2) * 8 + 4) + scv1 * (xs2 * SIMD[DType.float32, 4](c12[0], c12[1], c13[0], c13[1])))
                                            acc.unsafe_store[width=4]((m + 3) * 8 + 0, acc.unsafe_load[width=4]((m + 3) * 8 + 0) + scv0 * (xs3 * SIMD[DType.float32, 4](c10[2], c10[3], c11[2], c11[3])))
                                            acc.unsafe_store[width=4]((m + 3) * 8 + 4, acc.unsafe_load[width=4]((m + 3) * 8 + 4) + scv1 * (xs3 * SIMD[DType.float32, 4](c12[2], c12[3], c13[2], c13[3])))
                                        m += 4
                                    while m < mc:
                                        var mp0 = ((m >> 1) * ng + g) * PAIR_BYTES
                                        var h00 = SIMD[DType.int32, 4](0); var h01 = SIMD[DType.int32, 4](0)
                                        var h02 = SIMD[DType.int32, 4](0); var h03 = SIMD[DType.int32, 4](0)
                                        var l00 = SIMD[DType.int32, 4](0); var l01 = SIMD[DType.int32, 4](0)
                                        var l02 = SIMD[DType.int32, 4](0); var l03 = SIMD[DType.int32, 4](0)
                                        for ch in range(SMMLA_CH):
                                            var off = ch << 4
                                            var b0 = wp.unsafe_load[width=16](off)
                                            var b1 = wp.unsafe_load[width=16](PAIR_BYTES + off)
                                            var b2 = wp.unsafe_load[width=16](2 * PAIR_BYTES + off)
                                            var b3 = wp.unsafe_load[width=16](3 * PAIR_BYTES + off)
                                            var ah0 = xph.unsafe_load[width=16](mp0 + off)
                                            h00 = _dfm_arm64_smmla(h00, ah0, b0); h01 = _dfm_arm64_smmla(h01, ah0, b1)
                                            h02 = _dfm_arm64_smmla(h02, ah0, b2); h03 = _dfm_arm64_smmla(h03, ah0, b3)
                                            var al0 = xpl.unsafe_load[width=16](mp0 + off)
                                            l00 = _dfm_arm64_smmla(l00, al0, b0); l01 = _dfm_arm64_smmla(l01, al0, b1)
                                            l02 = _dfm_arm64_smmla(l02, al0, b2); l03 = _dfm_arm64_smmla(l03, al0, b3)
                                        var vs0 = SIMD[DType.int32, 4](0)
                                        comptime if NEED_VIS:
                                            var v0 = vis_p[unsafe_offset=m * ng + g]
                                            var v1 = vis_p[unsafe_offset=(m + 1) * ng + g] if (m + 1 < mc) else Int32(0)
                                            vs0 = SIMD[DType.int32, 4](v0, v0, v1, v1)
                                        var c00 = _dfm_qmm_combine_q16_vec[BITS, HAS_BIAS](h00, l00, vs0)
                                        var c01 = _dfm_qmm_combine_q16_vec[BITS, HAS_BIAS](h01, l01, vs0)
                                        var c02 = _dfm_qmm_combine_q16_vec[BITS, HAS_BIAS](h02, l02, vs0)
                                        var c03 = _dfm_qmm_combine_q16_vec[BITS, HAS_BIAS](h03, l03, vs0)
                                        var xs0 = xsc_p[unsafe_offset=(mb + m) * ng + g]
                                        comptime if HAS_BIAS:
                                            var xm0 = xs_p[unsafe_offset=(mb + m) * ng + g]
                                            acc.unsafe_store[width=4](m * 8 + 0, acc.unsafe_load[width=4](m * 8 + 0) + scv0 * (xs0 * SIMD[DType.float32, 4](c00[0], c00[1], c01[0], c01[1])) + biv0 * xm0)
                                            acc.unsafe_store[width=4](m * 8 + 4, acc.unsafe_load[width=4](m * 8 + 4) + scv1 * (xs0 * SIMD[DType.float32, 4](c02[0], c02[1], c03[0], c03[1])) + biv1 * xm0)
                                            if m + 1 < mc:
                                                var xs1 = xsc_p[unsafe_offset=(mb + m + 1) * ng + g]
                                                var xm1 = xs_p[unsafe_offset=(mb + m + 1) * ng + g]
                                                acc.unsafe_store[width=4]((m + 1) * 8 + 0, acc.unsafe_load[width=4]((m + 1) * 8 + 0) + scv0 * (xs1 * SIMD[DType.float32, 4](c00[2], c00[3], c01[2], c01[3])) + biv0 * xm1)
                                                acc.unsafe_store[width=4]((m + 1) * 8 + 4, acc.unsafe_load[width=4]((m + 1) * 8 + 4) + scv1 * (xs1 * SIMD[DType.float32, 4](c02[2], c02[3], c03[2], c03[3])) + biv1 * xm1)
                                        else:
                                            acc.unsafe_store[width=4](m * 8 + 0, acc.unsafe_load[width=4](m * 8 + 0) + scv0 * (xs0 * SIMD[DType.float32, 4](c00[0], c00[1], c01[0], c01[1])))
                                            acc.unsafe_store[width=4](m * 8 + 4, acc.unsafe_load[width=4](m * 8 + 4) + scv1 * (xs0 * SIMD[DType.float32, 4](c02[0], c02[1], c03[0], c03[1])))
                                            if m + 1 < mc:
                                                var xs1 = xsc_p[unsafe_offset=(mb + m + 1) * ng + g]
                                                acc.unsafe_store[width=4]((m + 1) * 8 + 0, acc.unsafe_load[width=4]((m + 1) * 8 + 0) + scv0 * (xs1 * SIMD[DType.float32, 4](c00[2], c00[3], c01[2], c01[3])))
                                                acc.unsafe_store[width=4]((m + 1) * 8 + 4, acc.unsafe_load[width=4]((m + 1) * 8 + 4) + scv1 * (xs1 * SIMD[DType.float32, 4](c02[2], c02[3], c03[2], c03[3])))
                                        m += 2

                                for m in range(mc):
                                    var ob = (mb + m) * no + n
                                    comptime if HAS_RES:
                                        op.unsafe_store[width=8](ob, (acc.unsafe_load[width=8](m * 8) + rp.unsafe_load[width=8](ob).cast[DType.float32]()).cast[OT]())
                                    else:
                                        op.unsafe_store[width=8](ob, acc.unsafe_load[width=8](m * 8).cast[OT]())
                            else:
                                var n = np8 << 3
                                for idx in range(mc * 4):
                                    acc[unsafe_offset=idx] = Float32(0.0)
                                for g in range(ng):
                                    var g_off = g * (GROUP_SIZE >> 1) if BITS == 4 else g * GROUP_SIZE
                                    var scv0 = SIMD[DType.float32, 4](
                                        Float32(sp[unsafe_offset=(n + 0) * ng + g]),
                                        Float32(sp[unsafe_offset=(n + 1) * ng + g]),
                                        Float32(sp[unsafe_offset=(n + 2) * ng + g]),
                                        Float32(sp[unsafe_offset=(n + 3) * ng + g]),
                                    )
                                    var biv0 = SIMD[DType.float32, 4](0.0)
                                    comptime if HAS_BIAS:
                                        biv0 = SIMD[DType.float32, 4](
                                            Float32(bp[unsafe_offset=(n + 0) * ng + g]),
                                            Float32(bp[unsafe_offset=(n + 1) * ng + g]),
                                            Float32(bp[unsafe_offset=(n + 2) * ng + g]),
                                            Float32(bp[unsafe_offset=(n + 3) * ng + g]),
                                        )
                                    _dfm_qmm_pack_smmla_pair[BITS, GROUP_SIZE](wbp, n + 0, n + 1, wb_stride, g_off, wp, 0)
                                    _dfm_qmm_pack_smmla_pair[BITS, GROUP_SIZE](wbp, n + 2, n + 3, wb_stride, g_off, wp, PAIR_BYTES)
                                    var m = 0
                                    while m + 4 <= mc:
                                        var mp0 = ((m >> 1) * ng + g) * PAIR_BYTES
                                        var mp1 = (((m >> 1) + 1) * ng + g) * PAIR_BYTES
                                        var h00 = SIMD[DType.int32, 4](0); var h01 = SIMD[DType.int32, 4](0)
                                        var h10 = SIMD[DType.int32, 4](0); var h11 = SIMD[DType.int32, 4](0)
                                        var l00 = SIMD[DType.int32, 4](0); var l01 = SIMD[DType.int32, 4](0)
                                        var l10 = SIMD[DType.int32, 4](0); var l11 = SIMD[DType.int32, 4](0)
                                        for ch in range(SMMLA_CH):
                                            var off = ch << 4
                                            var b0 = wp.unsafe_load[width=16](off)
                                            var b1 = wp.unsafe_load[width=16](PAIR_BYTES + off)
                                            var ah0 = xph.unsafe_load[width=16](mp0 + off)
                                            var ah1 = xph.unsafe_load[width=16](mp1 + off)
                                            h00 = _dfm_arm64_smmla(h00, ah0, b0); h01 = _dfm_arm64_smmla(h01, ah0, b1)
                                            h10 = _dfm_arm64_smmla(h10, ah1, b0); h11 = _dfm_arm64_smmla(h11, ah1, b1)
                                            var al0 = xpl.unsafe_load[width=16](mp0 + off)
                                            var al1 = xpl.unsafe_load[width=16](mp1 + off)
                                            l00 = _dfm_arm64_smmla(l00, al0, b0); l01 = _dfm_arm64_smmla(l01, al0, b1)
                                            l10 = _dfm_arm64_smmla(l10, al1, b0); l11 = _dfm_arm64_smmla(l11, al1, b1)
                                        var vs0 = SIMD[DType.int32, 4](0)
                                        var vs1 = SIMD[DType.int32, 4](0)
                                        comptime if NEED_VIS:
                                            var v0 = vis_p[unsafe_offset=(m + 0) * ng + g]
                                            var v1 = vis_p[unsafe_offset=(m + 1) * ng + g]
                                            var v2 = vis_p[unsafe_offset=(m + 2) * ng + g]
                                            var v3 = vis_p[unsafe_offset=(m + 3) * ng + g]
                                            vs0 = SIMD[DType.int32, 4](v0, v0, v1, v1)
                                            vs1 = SIMD[DType.int32, 4](v2, v2, v3, v3)
                                        var c00 = _dfm_qmm_combine_q16_vec[BITS, HAS_BIAS](h00, l00, vs0)
                                        var c01 = _dfm_qmm_combine_q16_vec[BITS, HAS_BIAS](h01, l01, vs0)
                                        var c10 = _dfm_qmm_combine_q16_vec[BITS, HAS_BIAS](h10, l10, vs1)
                                        var c11 = _dfm_qmm_combine_q16_vec[BITS, HAS_BIAS](h11, l11, vs1)
                                        var xs0 = xsc_p[unsafe_offset=(mb + m + 0) * ng + g]
                                        var xs1 = xsc_p[unsafe_offset=(mb + m + 1) * ng + g]
                                        var xs2 = xsc_p[unsafe_offset=(mb + m + 2) * ng + g]
                                        var xs3 = xsc_p[unsafe_offset=(mb + m + 3) * ng + g]
                                        comptime if HAS_BIAS:
                                            var xm0 = xs_p[unsafe_offset=(mb + m + 0) * ng + g]
                                            var xm1 = xs_p[unsafe_offset=(mb + m + 1) * ng + g]
                                            var xm2 = xs_p[unsafe_offset=(mb + m + 2) * ng + g]
                                            var xm3 = xs_p[unsafe_offset=(mb + m + 3) * ng + g]
                                            acc.unsafe_store[width=4]((m + 0) * 4, acc.unsafe_load[width=4]((m + 0) * 4) + scv0 * (xs0 * SIMD[DType.float32, 4](c00[0], c00[1], c01[0], c01[1])) + biv0 * xm0)
                                            acc.unsafe_store[width=4]((m + 1) * 4, acc.unsafe_load[width=4]((m + 1) * 4) + scv0 * (xs1 * SIMD[DType.float32, 4](c00[2], c00[3], c01[2], c01[3])) + biv0 * xm1)
                                            acc.unsafe_store[width=4]((m + 2) * 4, acc.unsafe_load[width=4]((m + 2) * 4) + scv0 * (xs2 * SIMD[DType.float32, 4](c10[0], c10[1], c11[0], c11[1])) + biv0 * xm2)
                                            acc.unsafe_store[width=4]((m + 3) * 4, acc.unsafe_load[width=4]((m + 3) * 4) + scv0 * (xs3 * SIMD[DType.float32, 4](c10[2], c10[3], c11[2], c11[3])) + biv0 * xm3)
                                        else:
                                            acc.unsafe_store[width=4]((m + 0) * 4, acc.unsafe_load[width=4]((m + 0) * 4) + scv0 * (xs0 * SIMD[DType.float32, 4](c00[0], c00[1], c01[0], c01[1])))
                                            acc.unsafe_store[width=4]((m + 1) * 4, acc.unsafe_load[width=4]((m + 1) * 4) + scv0 * (xs1 * SIMD[DType.float32, 4](c00[2], c00[3], c01[2], c01[3])))
                                            acc.unsafe_store[width=4]((m + 2) * 4, acc.unsafe_load[width=4]((m + 2) * 4) + scv0 * (xs2 * SIMD[DType.float32, 4](c10[0], c10[1], c11[0], c11[1])))
                                            acc.unsafe_store[width=4]((m + 3) * 4, acc.unsafe_load[width=4]((m + 3) * 4) + scv0 * (xs3 * SIMD[DType.float32, 4](c10[2], c10[3], c11[2], c11[3])))
                                        m += 4
                                    while m < mc:
                                        var mp0 = ((m >> 1) * ng + g) * PAIR_BYTES
                                        var h00 = SIMD[DType.int32, 4](0); var h01 = SIMD[DType.int32, 4](0)
                                        var l00 = SIMD[DType.int32, 4](0); var l01 = SIMD[DType.int32, 4](0)
                                        for ch in range(SMMLA_CH):
                                            var off = ch << 4
                                            var b0 = wp.unsafe_load[width=16](off)
                                            var b1 = wp.unsafe_load[width=16](PAIR_BYTES + off)
                                            var ah0 = xph.unsafe_load[width=16](mp0 + off)
                                            h00 = _dfm_arm64_smmla(h00, ah0, b0); h01 = _dfm_arm64_smmla(h01, ah0, b1)
                                            var al0 = xpl.unsafe_load[width=16](mp0 + off)
                                            l00 = _dfm_arm64_smmla(l00, al0, b0); l01 = _dfm_arm64_smmla(l01, al0, b1)
                                        var vs0 = SIMD[DType.int32, 4](0)
                                        comptime if NEED_VIS:
                                            var v0 = vis_p[unsafe_offset=m * ng + g]
                                            var v1 = vis_p[unsafe_offset=(m + 1) * ng + g] if (m + 1 < mc) else Int32(0)
                                            vs0 = SIMD[DType.int32, 4](v0, v0, v1, v1)
                                        var c00 = _dfm_qmm_combine_q16_vec[BITS, HAS_BIAS](h00, l00, vs0)
                                        var c01 = _dfm_qmm_combine_q16_vec[BITS, HAS_BIAS](h01, l01, vs0)
                                        var xs0 = xsc_p[unsafe_offset=(mb + m) * ng + g]
                                        comptime if HAS_BIAS:
                                            var xm0 = xs_p[unsafe_offset=(mb + m) * ng + g]
                                            acc.unsafe_store[width=4](m * 4, acc.unsafe_load[width=4](m * 4) + scv0 * (xs0 * SIMD[DType.float32, 4](c00[0], c00[1], c01[0], c01[1])) + biv0 * xm0)
                                            if m + 1 < mc:
                                                var xs1 = xsc_p[unsafe_offset=(mb + m + 1) * ng + g]
                                                var xm1 = xs_p[unsafe_offset=(mb + m + 1) * ng + g]
                                                acc.unsafe_store[width=4]((m + 1) * 4, acc.unsafe_load[width=4]((m + 1) * 4) + scv0 * (xs1 * SIMD[DType.float32, 4](c00[2], c00[3], c01[2], c01[3])) + biv0 * xm1)
                                        else:
                                            acc.unsafe_store[width=4](m * 4, acc.unsafe_load[width=4](m * 4) + scv0 * (xs0 * SIMD[DType.float32, 4](c00[0], c00[1], c01[0], c01[1])))
                                            if m + 1 < mc:
                                                var xs1 = xsc_p[unsafe_offset=(mb + m + 1) * ng + g]
                                                acc.unsafe_store[width=4]((m + 1) * 4, acc.unsafe_load[width=4]((m + 1) * 4) + scv0 * (xs1 * SIMD[DType.float32, 4](c00[2], c00[3], c01[2], c01[3])))
                                        m += 2
                                for m in range(mc):
                                    var ob = (mb + m) * no + n
                                    comptime if HAS_RES:
                                        op.unsafe_store[width=4](ob, (acc.unsafe_load[width=4](m * 4) + rp.unsafe_load[width=4](ob).cast[DType.float32]()).cast[OT]())
                                    else:
                                        op.unsafe_store[width=4](ob, acc.unsafe_load[width=4](m * 4).cast[OT]())

                    var m_base = 0
                    while m_base < m_total:
                        var m_cur = min(m_blk, m_total - m_base)
                        var m_pairs = (m_cur + 1) >> 1
                        comptime PAIR_BYTES = GROUP_SIZE * 2
                        for mp in range(m_pairs):
                            var m0_loc = mp << 1
                            var m1_loc = m0_loc + 1
                            var m0 = m_base + m0_loc
                            var m1 = m0 + 1
                            var has_m1 = m1_loc < m_cur
                            for g in range(num_groups):
                                var g_k = g * GROUP_SIZE
                                var inv0 = xinv_all[unsafe_offset=m0 * num_groups + g]
                                var inv1 = xinv_all[unsafe_offset=m1 * num_groups + g] if has_m1 else Float32(0.0)
                                var dst_base = (mp * num_groups + g) * PAIR_BYTES
                                var vis0_v = SIMD[DType.int32, 8](0)
                                var vis1_v = SIMD[DType.int32, 8](0)
                                comptime if BITS == 4:
                                    var c = 0
                                    while c < (GROUP_SIZE >> 4):
                                        var k0 = g_k + (c << 4)
                                        var a0 = x_ptr.unsafe_load[width=8](m0 * k_in + k0).cast[DType.float32]()
                                        var a1 = x_ptr.unsafe_load[width=8](m0 * k_in + k0 + 8).cast[DType.float32]()
                                        var d0 = a0.deinterleave(); var d1 = a1.deinterleave()
                                        var ve0 = d0[0].join(d1[0]) * inv0
                                        var vo0 = d0[1].join(d1[1]) * inv0
                                        var ae0 = ve0.ge(Float32(0.0)).select(SIMD[DType.float32, 8](0.5), SIMD[DType.float32, 8](-0.5))
                                        var ao0 = vo0.ge(Float32(0.0)).select(SIMD[DType.float32, 8](0.5), SIMD[DType.float32, 8](-0.5))
                                        var vie0 = min(max((ve0 + ae0).cast[DType.int32](), Q16_LO), Q16_HI)
                                        var vio0 = min(max((vo0 + ao0).cast[DType.int32](), Q16_LO), Q16_HI)
                                        vis0_v += vie0 + vio0
                                        var he0 = (vie0 + Q16_HALF) >> Q16_SH; var le0 = vie0 - (he0 << Q16_SH)
                                        var ho0 = (vio0 + Q16_HALF) >> Q16_SH; var lo0 = vio0 - (ho0 << Q16_SH)
                                        var eo = dst_base + (c << 4)
                                        var oo = dst_base + GROUP_SIZE + (c << 4)
                                        xp_hi_p.unsafe_store[width=8](eo, he0.cast[DType.int8]())
                                        xp_lo_p.unsafe_store[width=8](eo, le0.cast[DType.int8]())
                                        xp_hi_p.unsafe_store[width=8](oo, ho0.cast[DType.int8]())
                                        xp_lo_p.unsafe_store[width=8](oo, lo0.cast[DType.int8]())
                                        if has_m1:
                                            var b0 = x_ptr.unsafe_load[width=8](m1 * k_in + k0).cast[DType.float32]()
                                            var b1 = x_ptr.unsafe_load[width=8](m1 * k_in + k0 + 8).cast[DType.float32]()
                                            var bd0 = b0.deinterleave(); var bd1 = b1.deinterleave()
                                            var ve1 = bd0[0].join(bd1[0]) * inv1
                                            var vo1 = bd0[1].join(bd1[1]) * inv1
                                            var ae1 = ve1.ge(Float32(0.0)).select(SIMD[DType.float32, 8](0.5), SIMD[DType.float32, 8](-0.5))
                                            var ao1 = vo1.ge(Float32(0.0)).select(SIMD[DType.float32, 8](0.5), SIMD[DType.float32, 8](-0.5))
                                            var vie1 = min(max((ve1 + ae1).cast[DType.int32](), Q16_LO), Q16_HI)
                                            var vio1 = min(max((vo1 + ao1).cast[DType.int32](), Q16_LO), Q16_HI)
                                            vis1_v += vie1 + vio1
                                            var he1 = (vie1 + Q16_HALF) >> Q16_SH; var le1 = vie1 - (he1 << Q16_SH)
                                            var ho1 = (vio1 + Q16_HALF) >> Q16_SH; var lo1 = vio1 - (ho1 << Q16_SH)
                                            xp_hi_p.unsafe_store[width=8](eo + 8, he1.cast[DType.int8]())
                                            xp_lo_p.unsafe_store[width=8](eo + 8, le1.cast[DType.int8]())
                                            xp_hi_p.unsafe_store[width=8](oo + 8, ho1.cast[DType.int8]())
                                            xp_lo_p.unsafe_store[width=8](oo + 8, lo1.cast[DType.int8]())
                                        else:
                                            xp_hi_p.unsafe_store[width=8](eo + 8, SIMD[DType.int8, 8](0))
                                            xp_lo_p.unsafe_store[width=8](eo + 8, SIMD[DType.int8, 8](0))
                                            xp_hi_p.unsafe_store[width=8](oo + 8, SIMD[DType.int8, 8](0))
                                            xp_lo_p.unsafe_store[width=8](oo + 8, SIMD[DType.int8, 8](0))
                                        c += 1
                                else:
                                    var c = 0
                                    while c < (GROUP_SIZE >> 3):
                                        var k0 = g_k + (c << 3)
                                        var vf0 = x_ptr.unsafe_load[width=8](m0 * k_in + k0).cast[DType.float32]() * inv0
                                        var af0 = vf0.ge(Float32(0.0)).select(SIMD[DType.float32, 8](0.5), SIMD[DType.float32, 8](-0.5))
                                        var vi0 = min(max((vf0 + af0).cast[DType.int32](), Q16_LO), Q16_HI)
                                        vis0_v += vi0
                                        var h0 = (vi0 + Q16_HALF) >> Q16_SH; var l0 = vi0 - (h0 << Q16_SH)
                                        var dst = dst_base + (c << 4)
                                        xp_hi_p.unsafe_store[width=8](dst, h0.cast[DType.int8]())
                                        xp_lo_p.unsafe_store[width=8](dst, l0.cast[DType.int8]())
                                        if has_m1:
                                            var vf1 = x_ptr.unsafe_load[width=8](m1 * k_in + k0).cast[DType.float32]() * inv1
                                            var af1 = vf1.ge(Float32(0.0)).select(SIMD[DType.float32, 8](0.5), SIMD[DType.float32, 8](-0.5))
                                            var vi1 = min(max((vf1 + af1).cast[DType.int32](), Q16_LO), Q16_HI)
                                            vis1_v += vi1
                                            var h1 = (vi1 + Q16_HALF) >> Q16_SH; var l1 = vi1 - (h1 << Q16_SH)
                                            xp_hi_p.unsafe_store[width=8](dst + 8, h1.cast[DType.int8]())
                                            xp_lo_p.unsafe_store[width=8](dst + 8, l1.cast[DType.int8]())
                                        else:
                                            xp_hi_p.unsafe_store[width=8](dst + 8, SIMD[DType.int8, 8](0))
                                            xp_lo_p.unsafe_store[width=8](dst + 8, SIMD[DType.int8, 8](0))
                                        c += 1
                                comptime if NEED_VIS:
                                    vis_blk[unsafe_offset=m0_loc * num_groups + g] = vis0_v.reduce_add()
                                    if has_m1:
                                        vis_blk[unsafe_offset=m1_loc * num_groups + g] = vis1_v.reduce_add()

                        pa[unsafe_offset=9] = Int64(m_base)
                        pa[unsafe_offset=10] = Int64(m_cur)
                        if total_panels > 1 and nw > 1:
                            _dfm_cpu_par_range(par_fn, par_ctx, total_panels, p_step, min(nw, max(1, (total_panels + p_step - 1) // p_step)), _prefill_smmla_cb, pa_p)
                        else:
                            _prefill_smmla_cb(0, Int64(total_panels), pa_p)
                        m_base += m_cur

                    _ = xp_hi_buf^
                    _ = xp_lo_buf^
                else:
                    # ARMv8.2 dotprod (no i8mm): register-clean 2x4 Q16 sdot prefill
                    var x_blk_len = m_blk * k_in
                    var xh_buf = _DfmCpuBuf[Int8](x_blk_len, False)
                    var xl_buf = _DfmCpuBuf[Int8](x_blk_len, False)
                    if xh_buf.addr == 0 or xl_buf.addr == 0:
                        return False
                    var xh_p = xh_buf.ptr()
                    var xl_p = xl_buf.ptr()
                    var n_panels = n_out >> 2
                    var p_step = 2 if n_panels >= nw * 4 else 1

                    var pa = stack_allocation[15, Int64]()
                    pa[unsafe_offset=0] = Int64(Int(xh_p))
                    pa[unsafe_offset=1] = Int64(Int(xl_p))
                    pa[unsafe_offset=2] = Int64(Int(xsc_all))
                    pa[unsafe_offset=3] = Int64(Int(xsum_all))
                    pa[unsafe_offset=4] = Int64(Int(wb_ptr))
                    pa[unsafe_offset=5] = Int64(Int(s_ptr))
                    pa[unsafe_offset=6] = Int64(Int(b_ptr))
                    pa[unsafe_offset=7] = Int64(Int(res_ptr))
                    pa[unsafe_offset=8] = Int64(Int(out_ptr))
                    pa[unsafe_offset=11] = Int64(n_out)
                    pa[unsafe_offset=12] = Int64(k_in)
                    pa[unsafe_offset=13] = Int64(num_groups)
                    pa[unsafe_offset=14] = Int64(Int(vis_blk))
                    var pa_p = pa.unsafe_origin_cast[MutAnyOrigin]()

                    def _prefill_sdot_cb(ps64: Int64, pe64: Int64, ua: Pointer[Int64, MutAnyOrigin]):
                        comptime MASK0F = SIMD[DType.uint8, 16](0x0F)
                        comptime SH4 = SIMD[DType.uint8, 16](4)
                        comptime X80 = SIMD[DType.uint8, 16](0x80)
                        comptime STEPS16 = GROUP_SIZE >> 4
                        var xhp = Pointer[Int8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=0]))
                        var xlp = Pointer[Int8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=1]))
                        var xsc_p = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=2]))
                        var xs_p = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=3]))
                        var wbp = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=4]))
                        var sp = Pointer[Scalar[ST], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=5]))
                        var bp = Pointer[Scalar[ST], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=6]))
                        var rp = Pointer[Scalar[OT], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=7]))
                        var op = Pointer[Scalar[OT], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=8]))
                        var mb = Int(ua[unsafe_offset=9])
                        var mc = Int(ua[unsafe_offset=10])
                        var no = Int(ua[unsafe_offset=11])
                        var ki = Int(ua[unsafe_offset=12])
                        var ng = Int(ua[unsafe_offset=13])
                        var vis_p = Pointer[Int32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=14]))
                        var wb_stride = (ki >> 1) if BITS == 4 else ki
                        var acc = stack_allocation[64 * 4, Float32]()
                        var wp = stack_allocation[4 * GROUP_SIZE, Int8]()

                        for np in range(Int(ps64), Int(pe64)):
                            var n = np << 2
                            for idx in range(mc * 4):
                                acc[unsafe_offset=idx] = Float32(0.0)
                            for g in range(ng):
                                var g_k = g * GROUP_SIZE
                                var g_off = (g_k >> 1) if BITS == 4 else g_k
                                var sc0 = Float32(sp[unsafe_offset=(n + 0) * ng + g])
                                var sc1 = Float32(sp[unsafe_offset=(n + 1) * ng + g])
                                var sc2 = Float32(sp[unsafe_offset=(n + 2) * ng + g])
                                var sc3 = Float32(sp[unsafe_offset=(n + 3) * ng + g])
                                var bi0 = Float32(0.0); var bi1 = Float32(0.0)
                                var bi2 = Float32(0.0); var bi3 = Float32(0.0)
                                comptime if HAS_BIAS:
                                    bi0 = Float32(bp[unsafe_offset=(n + 0) * ng + g])
                                    bi1 = Float32(bp[unsafe_offset=(n + 1) * ng + g])
                                    bi2 = Float32(bp[unsafe_offset=(n + 2) * ng + g])
                                    bi3 = Float32(bp[unsafe_offset=(n + 3) * ng + g])
                                for r in range(4):
                                    var r_base = (n + r) * wb_stride + g_off
                                    var d_base = r * GROUP_SIZE
                                    comptime if BITS == 4:
                                        var i = 0
                                        while i < (GROUP_SIZE >> 1):
                                            var b = wbp.unsafe_load[width=16](r_base + i)
                                            wp.unsafe_store[width=16](d_base + (i << 1), (b & MASK0F).cast[DType.int8]())
                                            wp.unsafe_store[width=16](d_base + (i << 1) + 16, (b >> SH4).cast[DType.int8]())
                                            i += 16
                                    else:
                                        var i = 0
                                        while i < GROUP_SIZE:
                                            wp.unsafe_store[width=16](d_base + i, bitcast[DType.int8, 16](wbp.unsafe_load[width=16](r_base + i) ^ X80))
                                            i += 16

                                var m = 0
                                while m + 2 <= mc:
                                    var m0 = m * ki + g_k
                                    var m1 = (m + 1) * ki + g_k
                                    var h00 = SIMD[DType.int32, 4](0); var h01 = SIMD[DType.int32, 4](0)
                                    var h02 = SIMD[DType.int32, 4](0); var h03 = SIMD[DType.int32, 4](0)
                                    var h10 = SIMD[DType.int32, 4](0); var h11 = SIMD[DType.int32, 4](0)
                                    var h12 = SIMD[DType.int32, 4](0); var h13 = SIMD[DType.int32, 4](0)
                                    var l00 = SIMD[DType.int32, 4](0); var l01 = SIMD[DType.int32, 4](0)
                                    var l02 = SIMD[DType.int32, 4](0); var l03 = SIMD[DType.int32, 4](0)
                                    var l10 = SIMD[DType.int32, 4](0); var l11 = SIMD[DType.int32, 4](0)
                                    var l12 = SIMD[DType.int32, 4](0); var l13 = SIMD[DType.int32, 4](0)
                                    for stp in range(STEPS16):
                                        var off = stp << 4
                                        var x0h = xhp.unsafe_load[width=16](m0 + off)
                                        var x1h = xhp.unsafe_load[width=16](m1 + off)
                                        var x0l = xlp.unsafe_load[width=16](m0 + off)
                                        var x1l = xlp.unsafe_load[width=16](m1 + off)
                                        var w0 = wp.unsafe_load[width=16](0 * GROUP_SIZE + off)
                                        var w1 = wp.unsafe_load[width=16](1 * GROUP_SIZE + off)
                                        var w2 = wp.unsafe_load[width=16](2 * GROUP_SIZE + off)
                                        var w3 = wp.unsafe_load[width=16](3 * GROUP_SIZE + off)
                                        h00 = _dfm_arm64_sdot(h00, x0h, w0); h01 = _dfm_arm64_sdot(h01, x0h, w1)
                                        h02 = _dfm_arm64_sdot(h02, x0h, w2); h03 = _dfm_arm64_sdot(h03, x0h, w3)
                                        h10 = _dfm_arm64_sdot(h10, x1h, w0); h11 = _dfm_arm64_sdot(h11, x1h, w1)
                                        h12 = _dfm_arm64_sdot(h12, x1h, w2); h13 = _dfm_arm64_sdot(h13, x1h, w3)
                                        l00 = _dfm_arm64_sdot(l00, x0l, w0); l01 = _dfm_arm64_sdot(l01, x0l, w1)
                                        l02 = _dfm_arm64_sdot(l02, x0l, w2); l03 = _dfm_arm64_sdot(l03, x0l, w3)
                                        l10 = _dfm_arm64_sdot(l10, x1l, w0); l11 = _dfm_arm64_sdot(l11, x1l, w1)
                                        l12 = _dfm_arm64_sdot(l12, x1l, w2); l13 = _dfm_arm64_sdot(l13, x1l, w3)
                                    var xs0 = xsc_p[unsafe_offset=(mb + m + 0) * ng + g]
                                    var xs1 = xsc_p[unsafe_offset=(mb + m + 1) * ng + g]
                                    var v0 = Int32(0); var v1 = Int32(0)
                                    comptime if NEED_VIS:
                                        v0 = vis_p[unsafe_offset=(m + 0) * ng + g]
                                        v1 = vis_p[unsafe_offset=(m + 1) * ng + g]
                                    comptime if HAS_BIAS:
                                        var xm0 = xs_p[unsafe_offset=(mb + m + 0) * ng + g]
                                        var xm1 = xs_p[unsafe_offset=(mb + m + 1) * ng + g]
                                        acc[unsafe_offset=(m + 0) * 4 + 0] += sc0 * (xs0 * _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h00, l00, v0)) + bi0 * xm0
                                        acc[unsafe_offset=(m + 0) * 4 + 1] += sc1 * (xs0 * _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h01, l01, v0)) + bi1 * xm0
                                        acc[unsafe_offset=(m + 0) * 4 + 2] += sc2 * (xs0 * _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h02, l02, v0)) + bi2 * xm0
                                        acc[unsafe_offset=(m + 0) * 4 + 3] += sc3 * (xs0 * _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h03, l03, v0)) + bi3 * xm0
                                        acc[unsafe_offset=(m + 1) * 4 + 0] += sc0 * (xs1 * _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h10, l10, v1)) + bi0 * xm1
                                        acc[unsafe_offset=(m + 1) * 4 + 1] += sc1 * (xs1 * _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h11, l11, v1)) + bi1 * xm1
                                        acc[unsafe_offset=(m + 1) * 4 + 2] += sc2 * (xs1 * _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h12, l12, v1)) + bi2 * xm1
                                        acc[unsafe_offset=(m + 1) * 4 + 3] += sc3 * (xs1 * _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h13, l13, v1)) + bi3 * xm1
                                    else:
                                        acc[unsafe_offset=(m + 0) * 4 + 0] += sc0 * (xs0 * _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h00, l00, v0))
                                        acc[unsafe_offset=(m + 0) * 4 + 1] += sc1 * (xs0 * _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h01, l01, v0))
                                        acc[unsafe_offset=(m + 0) * 4 + 2] += sc2 * (xs0 * _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h02, l02, v0))
                                        acc[unsafe_offset=(m + 0) * 4 + 3] += sc3 * (xs0 * _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h03, l03, v0))
                                        acc[unsafe_offset=(m + 1) * 4 + 0] += sc0 * (xs1 * _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h10, l10, v1))
                                        acc[unsafe_offset=(m + 1) * 4 + 1] += sc1 * (xs1 * _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h11, l11, v1))
                                        acc[unsafe_offset=(m + 1) * 4 + 2] += sc2 * (xs1 * _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h12, l12, v1))
                                        acc[unsafe_offset=(m + 1) * 4 + 3] += sc3 * (xs1 * _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h13, l13, v1))
                                    m += 2
                                if m < mc:
                                    var m0 = m * ki + g_k
                                    var h0 = SIMD[DType.int32, 4](0); var h1 = SIMD[DType.int32, 4](0)
                                    var h2 = SIMD[DType.int32, 4](0); var h3 = SIMD[DType.int32, 4](0)
                                    var l0 = SIMD[DType.int32, 4](0); var l1 = SIMD[DType.int32, 4](0)
                                    var l2 = SIMD[DType.int32, 4](0); var l3 = SIMD[DType.int32, 4](0)
                                    for stp in range(STEPS16):
                                        var off = stp << 4
                                        var x0h = xhp.unsafe_load[width=16](m0 + off)
                                        var x0l = xlp.unsafe_load[width=16](m0 + off)
                                        var w0 = wp.unsafe_load[width=16](0 * GROUP_SIZE + off)
                                        var w1 = wp.unsafe_load[width=16](1 * GROUP_SIZE + off)
                                        var w2 = wp.unsafe_load[width=16](2 * GROUP_SIZE + off)
                                        var w3 = wp.unsafe_load[width=16](3 * GROUP_SIZE + off)
                                        h0 = _dfm_arm64_sdot(h0, x0h, w0); h1 = _dfm_arm64_sdot(h1, x0h, w1)
                                        h2 = _dfm_arm64_sdot(h2, x0h, w2); h3 = _dfm_arm64_sdot(h3, x0h, w3)
                                        l0 = _dfm_arm64_sdot(l0, x0l, w0); l1 = _dfm_arm64_sdot(l1, x0l, w1)
                                        l2 = _dfm_arm64_sdot(l2, x0l, w2); l3 = _dfm_arm64_sdot(l3, x0l, w3)
                                    var xs0 = xsc_p[unsafe_offset=(mb + m) * ng + g]
                                    var v0 = Int32(0)
                                    comptime if NEED_VIS:
                                        v0 = vis_p[unsafe_offset=m * ng + g]
                                    comptime if HAS_BIAS:
                                        var xm0 = xs_p[unsafe_offset=(mb + m) * ng + g]
                                        acc[unsafe_offset=m * 4 + 0] += sc0 * (xs0 * _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h0, l0, v0)) + bi0 * xm0
                                        acc[unsafe_offset=m * 4 + 1] += sc1 * (xs0 * _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h1, l1, v0)) + bi1 * xm0
                                        acc[unsafe_offset=m * 4 + 2] += sc2 * (xs0 * _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h2, l2, v0)) + bi2 * xm0
                                        acc[unsafe_offset=m * 4 + 3] += sc3 * (xs0 * _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h3, l3, v0)) + bi3 * xm0
                                    else:
                                        acc[unsafe_offset=m * 4 + 0] += sc0 * (xs0 * _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h0, l0, v0))
                                        acc[unsafe_offset=m * 4 + 1] += sc1 * (xs0 * _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h1, l1, v0))
                                        acc[unsafe_offset=m * 4 + 2] += sc2 * (xs0 * _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h2, l2, v0))
                                        acc[unsafe_offset=m * 4 + 3] += sc3 * (xs0 * _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h3, l3, v0))
                            for m in range(mc):
                                var ob = (mb + m) * no + n
                                comptime if HAS_RES:
                                    op.unsafe_store[width=4](ob, (acc.unsafe_load[width=4](m * 4) + rp.unsafe_load[width=4](ob).cast[DType.float32]()).cast[OT]())
                                else:
                                    op.unsafe_store[width=4](ob, acc.unsafe_load[width=4](m * 4).cast[OT]())

                    var m_base = 0
                    while m_base < m_total:
                        var m_cur = min(m_blk, m_total - m_base)
                        for m in range(m_cur):
                            var m_abs = m_base + m
                            var x_src = m_abs * k_in
                            var x_dst = m * k_in
                            for g in range(num_groups):
                                var g_k = g * GROUP_SIZE
                                var inv = xinv_all[unsafe_offset=m_abs * num_groups + g]
                                var vis_v = SIMD[DType.int32, 8](0)
                                comptime if BITS == 4:
                                    var i = 0
                                    while i < GROUP_SIZE:
                                        var v0 = x_ptr.unsafe_load[width=8](x_src + g_k + i).cast[DType.float32]()
                                        var v1 = x_ptr.unsafe_load[width=8](x_src + g_k + i + 8).cast[DType.float32]()
                                        var v2 = x_ptr.unsafe_load[width=8](x_src + g_k + i + 16).cast[DType.float32]()
                                        var v3 = x_ptr.unsafe_load[width=8](x_src + g_k + i + 24).cast[DType.float32]()
                                        var d0 = v0.deinterleave(); var d1 = v1.deinterleave()
                                        var d2 = v2.deinterleave(); var d3 = v3.deinterleave()
                                        var ve0 = d0[0].join(d1[0]) * inv; var vo0 = d0[1].join(d1[1]) * inv
                                        var ve1 = d2[0].join(d3[0]) * inv; var vo1 = d2[1].join(d3[1]) * inv
                                        var ae0 = ve0.ge(Float32(0.0)).select(SIMD[DType.float32, 8](0.5), SIMD[DType.float32, 8](-0.5))
                                        var ao0 = vo0.ge(Float32(0.0)).select(SIMD[DType.float32, 8](0.5), SIMD[DType.float32, 8](-0.5))
                                        var ae1 = ve1.ge(Float32(0.0)).select(SIMD[DType.float32, 8](0.5), SIMD[DType.float32, 8](-0.5))
                                        var ao1 = vo1.ge(Float32(0.0)).select(SIMD[DType.float32, 8](0.5), SIMD[DType.float32, 8](-0.5))
                                        var ie0 = min(max((ve0 + ae0).cast[DType.int32](), Q16_LO), Q16_HI)
                                        var io0 = min(max((vo0 + ao0).cast[DType.int32](), Q16_LO), Q16_HI)
                                        var ie1 = min(max((ve1 + ae1).cast[DType.int32](), Q16_LO), Q16_HI)
                                        var io1 = min(max((vo1 + ao1).cast[DType.int32](), Q16_LO), Q16_HI)
                                        vis_v += ie0 + io0 + ie1 + io1
                                        var he0 = (ie0 + Q16_HALF) >> Q16_SH; var le0 = ie0 - (he0 << Q16_SH)
                                        var ho0 = (io0 + Q16_HALF) >> Q16_SH; var lo0 = io0 - (ho0 << Q16_SH)
                                        var he1 = (ie1 + Q16_HALF) >> Q16_SH; var le1 = ie1 - (he1 << Q16_SH)
                                        var ho1 = (io1 + Q16_HALF) >> Q16_SH; var lo1 = io1 - (ho1 << Q16_SH)
                                        # Layout matches wp: [even(16), odd(16)] per 32-element block
                                        xh_p.unsafe_store[width=8](x_dst + g_k + i + 0, he0.cast[DType.int8]())
                                        xh_p.unsafe_store[width=8](x_dst + g_k + i + 8, he1.cast[DType.int8]())
                                        xh_p.unsafe_store[width=8](x_dst + g_k + i + 16, ho0.cast[DType.int8]())
                                        xh_p.unsafe_store[width=8](x_dst + g_k + i + 24, ho1.cast[DType.int8]())
                                        xl_p.unsafe_store[width=8](x_dst + g_k + i + 0, le0.cast[DType.int8]())
                                        xl_p.unsafe_store[width=8](x_dst + g_k + i + 8, le1.cast[DType.int8]())
                                        xl_p.unsafe_store[width=8](x_dst + g_k + i + 16, lo0.cast[DType.int8]())
                                        xl_p.unsafe_store[width=8](x_dst + g_k + i + 24, lo1.cast[DType.int8]())
                                        i += 32
                                else:
                                    var i = 0
                                    while i < GROUP_SIZE:
                                        var vf = x_ptr.unsafe_load[width=8](x_src + g_k + i).cast[DType.float32]() * inv
                                        var af = vf.ge(Float32(0.0)).select(SIMD[DType.float32, 8](0.5), SIMD[DType.float32, 8](-0.5))
                                        var vi = min(max((vf + af).cast[DType.int32](), Q16_LO), Q16_HI)
                                        vis_v += vi
                                        var hi = (vi + Q16_HALF) >> Q16_SH; var lo = vi - (hi << Q16_SH)
                                        xh_p.unsafe_store[width=8](x_dst + g_k + i, hi.cast[DType.int8]())
                                        xl_p.unsafe_store[width=8](x_dst + g_k + i, lo.cast[DType.int8]())
                                        i += 8
                                comptime if NEED_VIS:
                                    vis_blk[unsafe_offset=m * num_groups + g] = vis_v.reduce_add()
                        pa[unsafe_offset=9] = Int64(m_base)
                        pa[unsafe_offset=10] = Int64(m_cur)
                        if n_panels > 1 and nw > 1:
                            _dfm_cpu_par_range(par_fn, par_ctx, n_panels, p_step, min(nw, max(1, (n_panels + p_step - 1) // p_step)), _prefill_sdot_cb, pa_p)
                        else:
                            _prefill_sdot_cb(0, Int64(n_panels), pa_p)
                        m_base += m_cur

                    _ = xh_buf^
                    _ = xl_buf^

                _ = vis_buf^
                _ = xsc_buf^
                _ = xsum_buf^
                _ = xinv_buf^
                return True
            else:
                return False
        elif CompilationTarget.is_x86() and CompilationTarget.has_avx2():
            comptime if (XT == DType.float16 or XT == DType.bfloat16) and (OT == DType.float16 or OT == DType.bfloat16) and (BITS == 4 or BITS == 8) and (GROUP_SIZE == 32 or GROUP_SIZE == 64 or GROUP_SIZE == 128 or GROUP_SIZE == 256):
                comptime HAS_VNNI_512 = CompilationTarget.has_avx512f() and CompilationTarget._has_feature["avx512vnni"]()
                comptime HAS_VNNI_256 = CompilationTarget._has_feature["avxvnni"]() or (
                    CompilationTarget._has_feature["avx512vnni"]()
                    and CompilationTarget._has_feature["avx512vl"]()
                )
                comptime HAS_VNNI = HAS_VNNI_512 or HAS_VNNI_256
                comptime USE_VNNI_512 = HAS_VNNI_512 and GROUP_SIZE >= 64
                comptime USE_W8_I16_AVX2 = (BITS == 8) and (not HAS_VNNI)
                comptime Q16_MAX = Float32(32639.0)
                comptime Q16_LO = SIMD[DType.int32, 8](-32639)
                comptime Q16_HI = SIMD[DType.int32, 8](32639)
                comptime Q16_HALF = SIMD[DType.int32, 8](128)
                comptime Q16_SH = SIMD[DType.int32, 8](8)
                comptime DR_LIMIT = Float32(64.0) if (XT == DType.float16 or OT == DType.float16) else Float32(256.0)
                comptime NEED_VIS = not HAS_BIAS

                # Upfront per-group scale/sum and finiteness validation before writing any output
                var total_grp = m_total * num_groups
                var xsc_buf = _DfmCpuBuf[Float32](total_grp, False)
                var xsum_buf = _DfmCpuBuf[Float32](total_grp, False)
                var xinv_buf = _DfmCpuBuf[Float32](total_grp, False)
                if xsc_buf.addr == 0 or xsum_buf.addr == 0 or xinv_buf.addr == 0:
                    _ = xsc_buf^
                    _ = xsum_buf^
                    _ = xinv_buf^
                    return False
                var xsc_all = xsc_buf.ptr()
                var xsum_all = xsum_buf.ptr()
                var xinv_all = xinv_buf.ptr()

                for m in range(m_total):
                    var x_base = m * k_in
                    var xm_grp = m * num_groups
                    for g in range(num_groups):
                        var g_k = g * GROUP_SIZE
                        var amax_v = SIMD[DType.float32, 8](0.0)
                        var xsum_v = SIMD[DType.float32, 8](0.0)
                        var asum_v = SIMD[DType.float32, 8](0.0)
                        var i = 0
                        while i < GROUP_SIZE:
                            var xv = x_ptr.unsafe_load[width=8](x_base + g_k + i).cast[DType.float32]()
                            xsum_v += xv
                            var axv = abs(xv)
                            asum_v += axv
                            amax_v = max(amax_v, axv)
                            i += 8
                        var amax = amax_v.reduce_max()
                        var x_sum = xsum_v.reduce_add()
                        var sum_abs = asum_v.reduce_add()
                        var sum_other = sum_abs - amax
                        var dr_bad = sum_other > Float32(0.0) and Float32(GROUP_SIZE - 1) * amax > DR_LIMIT * sum_other
                        if not dr_bad and amax > Float32(0.0):
                            var qtr_amax = Float32(0.25) * amax
                            var tiny_thresh = amax * Float32(6.103515625e-5)
                            var small_v = SIMD[DType.float32, 8](0.0)
                            var cnt_v = SIMD[DType.float32, 8](0.0)
                            var tiny_any = False
                            var si = 0
                            while si < GROUP_SIZE:
                                var axv = abs(x_ptr.unsafe_load[width=8](x_base + g_k + si).cast[DType.float32]())
                                var pos = axv.gt(SIMD[DType.float32, 8](0.0))
                                var is_sm = pos & axv.lt(qtr_amax)
                                small_v += is_sm.select(axv, SIMD[DType.float32, 8](0.0))
                                cnt_v += is_sm.select(SIMD[DType.float32, 8](1.0), SIMD[DType.float32, 8](0.0))
                                if (pos & axv.lt(tiny_thresh)).reduce_or():
                                    tiny_any = True
                                si += 8
                            var sum_small = small_v.reduce_add()
                            var cnt_small = cnt_v.reduce_add()
                            if tiny_any or (cnt_small > Float32(0.0) and cnt_small * amax > DR_LIMIT * sum_small):
                                dr_bad = True
                        if (
                            not (x_sum == x_sum)
                            or not (amax == amax)
                            or not (sum_abs == sum_abs)
                            or amax > Float32(32768.0)
                            or (amax > Float32(0.0) and amax < Float32(1.0e-30))
                            or dr_bad
                        ):
                            _ = xsc_buf^
                            _ = xsum_buf^
                            _ = xinv_buf^
                            return False
                        xsc_all[unsafe_offset=xm_grp + g] = amax / Q16_MAX if amax > Float32(0.0) else Float32(0.0)
                        xinv_all[unsafe_offset=xm_grp + g] = Q16_MAX / amax if amax > Float32(0.0) else Float32(0.0)
                        xsum_all[unsafe_offset=xm_grp + g] = x_sum

                var m_blk = min(m_total, 64)
                var vis_buf = _DfmCpuBuf[Int32]()
                var vis_blk = Pointer[Int32, MutAnyOrigin](unsafe_from_address=Int(xsc_all))
                comptime if NEED_VIS:
                    vis_buf = _DfmCpuBuf[Int32](m_blk * num_groups, False)
                    if vis_buf.addr == 0:
                        _ = vis_buf^
                        _ = xsc_buf^
                        _ = xsum_buf^
                        _ = xinv_buf^
                        return False
                    vis_blk = vis_buf.ptr()

                var x_blk_len = m_blk * k_in
                var x_q_buf = _DfmCpuBuf[Int8](2 * x_blk_len, False)
                if x_q_buf.addr == 0:
                    _ = x_q_buf^
                    _ = vis_buf^
                    _ = xsc_buf^
                    _ = xsum_buf^
                    _ = xinv_buf^
                    return False
                var xh_p = x_q_buf.ptr()
                var xl_p = x_q_buf.ptr().unsafe_offset(x_blk_len)
                var x16_p = x_q_buf.ptr().unsafe_bitcast[Int16]()
                var n_panels = n_out >> 2
                var p_step = 2 if n_panels >= nw * 4 else 1

                var pa = stack_allocation[15, Int64]()
                pa[unsafe_offset=0] = Int64(Int(xh_p))
                pa[unsafe_offset=1] = Int64(Int(xl_p))
                pa[unsafe_offset=2] = Int64(Int(xsc_all))
                pa[unsafe_offset=3] = Int64(Int(xsum_all))
                pa[unsafe_offset=4] = Int64(Int(wb_ptr))
                pa[unsafe_offset=5] = Int64(Int(s_ptr))
                pa[unsafe_offset=6] = Int64(Int(b_ptr))
                pa[unsafe_offset=7] = Int64(Int(res_ptr))
                pa[unsafe_offset=8] = Int64(Int(out_ptr))
                pa[unsafe_offset=11] = Int64(n_out)
                pa[unsafe_offset=12] = Int64(k_in)
                pa[unsafe_offset=13] = Int64(num_groups)
                pa[unsafe_offset=14] = Int64(Int(vis_blk))
                var pa_p = pa.unsafe_origin_cast[MutAnyOrigin]()

                def _prefill_q16_x86_cb(ps64: Int64, pe64: Int64, ua: Pointer[Int64, MutAnyOrigin]):
                    comptime MASK0F_16 = SIMD[DType.uint8, 16](0x0F)
                    comptime SH4_16 = SIMD[DType.uint8, 16](4)
                    comptime MASK0F_32 = SIMD[DType.uint8, 32](0x0F)
                    comptime SH4_32 = SIMD[DType.uint8, 32](4)
                    comptime Z8 = SIMD[DType.int32, 8](0)
                    comptime Z16 = SIMD[DType.int32, 16](0)
                    comptime SH8 = SIMD[DType.int32, 8](8)
                    comptime SH8_16 = SIMD[DType.int32, 16](8)
                    comptime ONES16 = SIMD[DType.int16, 16](1)
                    comptime STEPS32 = GROUP_SIZE >> 5
                    comptime STEPS64 = GROUP_SIZE >> 6
                    var xhp = Pointer[Int8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=0]))
                    var xlp = Pointer[Int8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=1]))
                    var x16p = xhp.unsafe_bitcast[Int16]()
                    var xsc_p = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=2]))
                    var xs_p = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=3]))
                    var wbp = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=4]))
                    var sp = Pointer[Scalar[ST], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=5]))
                    var bp = Pointer[Scalar[ST], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=6]))
                    var rp = Pointer[Scalar[OT], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=7]))
                    var op = Pointer[Scalar[OT], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=8]))
                    var mb = Int(ua[unsafe_offset=9])
                    var mc = Int(ua[unsafe_offset=10])
                    var no = Int(ua[unsafe_offset=11])
                    var ki = Int(ua[unsafe_offset=12])
                    var ng = Int(ua[unsafe_offset=13])
                    var vis_p = Pointer[Int32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=14]))
                    var wb_stride = (ki >> 1) if BITS == 4 else ki
                    var acc = stack_allocation[64 * 4, Float32]()
                    var wp_raw = stack_allocation[(4 * GROUP_SIZE) if USE_W8_I16_AVX2 else (2 * GROUP_SIZE), Int16]()
                    var wp = wp_raw.unsafe_origin_cast[MutAnyOrigin]().unsafe_bitcast[UInt8]()
                    var wp16 = wp_raw.unsafe_origin_cast[MutAnyOrigin]()

                    for np in range(Int(ps64), Int(pe64)):
                        var n = np << 2
                        for idx in range(mc * 4):
                            acc[unsafe_offset=idx] = Float32(0.0)
                        for g in range(ng):
                            var g_k = g * GROUP_SIZE
                            var g_off = (g_k >> 1) if BITS == 4 else g_k
                            var scv = SIMD[DType.float32, 4](
                                Float32(sp[unsafe_offset=(n + 0) * ng + g]),
                                Float32(sp[unsafe_offset=(n + 1) * ng + g]),
                                Float32(sp[unsafe_offset=(n + 2) * ng + g]),
                                Float32(sp[unsafe_offset=(n + 3) * ng + g]),
                            )
                            var biv = SIMD[DType.float32, 4](0.0)
                            comptime if HAS_BIAS:
                                biv = SIMD[DType.float32, 4](
                                    Float32(bp[unsafe_offset=(n + 0) * ng + g]),
                                    Float32(bp[unsafe_offset=(n + 1) * ng + g]),
                                    Float32(bp[unsafe_offset=(n + 2) * ng + g]),
                                    Float32(bp[unsafe_offset=(n + 3) * ng + g]),
                                )
                            # Unpack 4 rows of group g into L1-resident wp
                            for r in range(4):
                                var r_base = (n + r) * wb_stride + g_off
                                var d_base = r * GROUP_SIZE
                                comptime if BITS == 4:
                                    comptime if GROUP_SIZE == 32:
                                        var b = wbp.unsafe_load[width=16](r_base)
                                        wp.unsafe_store[width=16](d_base + 0, b & MASK0F_16)
                                        wp.unsafe_store[width=16](d_base + 16, b >> SH4_16)
                                    else:
                                        var bi = 0
                                        while bi < (GROUP_SIZE >> 1):
                                            var b = wbp.unsafe_load[width=32](r_base + bi)
                                            wp.unsafe_store[width=32](d_base + (bi << 1) + 0, b & MASK0F_32)
                                            wp.unsafe_store[width=32](d_base + (bi << 1) + 32, b >> SH4_32)
                                            bi += 32
                                elif USE_W8_I16_AVX2:
                                    var i = 0
                                    while i < GROUP_SIZE:
                                        wp16.unsafe_store[width=16](d_base + i, wbp.unsafe_load[width=16](r_base + i).cast[DType.int16]())
                                        i += 16
                                else:
                                    var i = 0
                                    while i < GROUP_SIZE:
                                        wp.unsafe_store[width=32](d_base + i, wbp.unsafe_load[width=32](r_base + i))
                                        i += 32

                            var m = 0
                            while m + 2 <= mc:
                                var m0 = m * ki + g_k
                                var m1 = (m + 1) * ki + g_k
                                var v0 = Int32(0); var v1 = Int32(0)
                                comptime if NEED_VIS:
                                    v0 = vis_p[unsafe_offset=(m + 0) * ng + g]
                                    v1 = vis_p[unsafe_offset=(m + 1) * ng + g]
                                var q0v: SIMD[DType.float32, 4]
                                var q1v: SIMD[DType.float32, 4]
                                comptime if USE_W8_I16_AVX2:
                                    var a00 = Z8; var a01 = Z8; var a02 = Z8; var a03 = Z8
                                    var a10 = Z8; var a11 = Z8; var a12 = Z8; var a13 = Z8
                                    var kk = 0
                                    while kk < GROUP_SIZE:
                                        var x0 = x16p.unsafe_load[width=16](m0 + kk)
                                        var x1 = x16p.unsafe_load[width=16](m1 + kk)
                                        var w0 = wp16.unsafe_load[width=16](0 * GROUP_SIZE + kk)
                                        a00 += _dfm_x86_pmaddwd_256(w0, x0); a10 += _dfm_x86_pmaddwd_256(w0, x1)
                                        var w1 = wp16.unsafe_load[width=16](1 * GROUP_SIZE + kk)
                                        a01 += _dfm_x86_pmaddwd_256(w1, x0); a11 += _dfm_x86_pmaddwd_256(w1, x1)
                                        var w2 = wp16.unsafe_load[width=16](2 * GROUP_SIZE + kk)
                                        a02 += _dfm_x86_pmaddwd_256(w2, x0); a12 += _dfm_x86_pmaddwd_256(w2, x1)
                                        var w3 = wp16.unsafe_load[width=16](3 * GROUP_SIZE + kk)
                                        a03 += _dfm_x86_pmaddwd_256(w3, x0); a13 += _dfm_x86_pmaddwd_256(w3, x1)
                                        kk += 16
                                    q0v = _dfm_x86_hsum4_i32_to_f32[BITS, HAS_BIAS](a00, a01, a02, a03, v0)
                                    q1v = _dfm_x86_hsum4_i32_to_f32[BITS, HAS_BIAS](a10, a11, a12, a13, v1)
                                elif USE_VNNI_512:
                                    var a00 = Z16; var a01 = Z16; var a02 = Z16; var a03 = Z16
                                    var a10 = Z16; var a11 = Z16; var a12 = Z16; var a13 = Z16
                                    for c in range(STEPS64):
                                        var off = c << 6
                                        var x0h = xhp.unsafe_load[width=64](m0 + off)
                                        var x1h = xhp.unsafe_load[width=64](m1 + off)
                                        var w0 = wp.unsafe_load[width=64](0 * GROUP_SIZE + off)
                                        a00 = _dfm_x86_vpdpbusd_512(a00, w0, x0h); a10 = _dfm_x86_vpdpbusd_512(a10, w0, x1h)
                                        var w1 = wp.unsafe_load[width=64](1 * GROUP_SIZE + off)
                                        a01 = _dfm_x86_vpdpbusd_512(a01, w1, x0h); a11 = _dfm_x86_vpdpbusd_512(a11, w1, x1h)
                                        var w2 = wp.unsafe_load[width=64](2 * GROUP_SIZE + off)
                                        a02 = _dfm_x86_vpdpbusd_512(a02, w2, x0h); a12 = _dfm_x86_vpdpbusd_512(a12, w2, x1h)
                                        var w3 = wp.unsafe_load[width=64](3 * GROUP_SIZE + off)
                                        a03 = _dfm_x86_vpdpbusd_512(a03, w3, x0h); a13 = _dfm_x86_vpdpbusd_512(a13, w3, x1h)
                                    a00 <<= SH8_16; a01 <<= SH8_16; a02 <<= SH8_16; a03 <<= SH8_16
                                    a10 <<= SH8_16; a11 <<= SH8_16; a12 <<= SH8_16; a13 <<= SH8_16
                                    for c in range(STEPS64):
                                        var off = c << 6
                                        var x0l = xlp.unsafe_load[width=64](m0 + off)
                                        var x1l = xlp.unsafe_load[width=64](m1 + off)
                                        var w0 = wp.unsafe_load[width=64](0 * GROUP_SIZE + off)
                                        a00 = _dfm_x86_vpdpbusd_512(a00, w0, x0l); a10 = _dfm_x86_vpdpbusd_512(a10, w0, x1l)
                                        var w1 = wp.unsafe_load[width=64](1 * GROUP_SIZE + off)
                                        a01 = _dfm_x86_vpdpbusd_512(a01, w1, x0l); a11 = _dfm_x86_vpdpbusd_512(a11, w1, x1l)
                                        var w2 = wp.unsafe_load[width=64](2 * GROUP_SIZE + off)
                                        a02 = _dfm_x86_vpdpbusd_512(a02, w2, x0l); a12 = _dfm_x86_vpdpbusd_512(a12, w2, x1l)
                                        var w3 = wp.unsafe_load[width=64](3 * GROUP_SIZE + off)
                                        a03 = _dfm_x86_vpdpbusd_512(a03, w3, x0l); a13 = _dfm_x86_vpdpbusd_512(a13, w3, x1l)
                                    q0v = _dfm_x86_hsum4_i32_512_to_f32[BITS, HAS_BIAS](a00, a01, a02, a03, v0)
                                    q1v = _dfm_x86_hsum4_i32_512_to_f32[BITS, HAS_BIAS](a10, a11, a12, a13, v1)
                                elif HAS_VNNI:
                                    var a00 = Z8; var a01 = Z8; var a02 = Z8; var a03 = Z8
                                    var a10 = Z8; var a11 = Z8; var a12 = Z8; var a13 = Z8
                                    for c in range(STEPS32):
                                        var off = c << 5
                                        var x0h = xhp.unsafe_load[width=32](m0 + off)
                                        var x1h = xhp.unsafe_load[width=32](m1 + off)
                                        var w0 = wp.unsafe_load[width=32](0 * GROUP_SIZE + off)
                                        a00 = _dfm_x86_vpdpbusd_256(a00, w0, x0h); a10 = _dfm_x86_vpdpbusd_256(a10, w0, x1h)
                                        var w1 = wp.unsafe_load[width=32](1 * GROUP_SIZE + off)
                                        a01 = _dfm_x86_vpdpbusd_256(a01, w1, x0h); a11 = _dfm_x86_vpdpbusd_256(a11, w1, x1h)
                                        var w2 = wp.unsafe_load[width=32](2 * GROUP_SIZE + off)
                                        a02 = _dfm_x86_vpdpbusd_256(a02, w2, x0h); a12 = _dfm_x86_vpdpbusd_256(a12, w2, x1h)
                                        var w3 = wp.unsafe_load[width=32](3 * GROUP_SIZE + off)
                                        a03 = _dfm_x86_vpdpbusd_256(a03, w3, x0h); a13 = _dfm_x86_vpdpbusd_256(a13, w3, x1h)
                                    a00 <<= SH8; a01 <<= SH8; a02 <<= SH8; a03 <<= SH8
                                    a10 <<= SH8; a11 <<= SH8; a12 <<= SH8; a13 <<= SH8
                                    for c in range(STEPS32):
                                        var off = c << 5
                                        var x0l = xlp.unsafe_load[width=32](m0 + off)
                                        var x1l = xlp.unsafe_load[width=32](m1 + off)
                                        var w0 = wp.unsafe_load[width=32](0 * GROUP_SIZE + off)
                                        a00 = _dfm_x86_vpdpbusd_256(a00, w0, x0l); a10 = _dfm_x86_vpdpbusd_256(a10, w0, x1l)
                                        var w1 = wp.unsafe_load[width=32](1 * GROUP_SIZE + off)
                                        a01 = _dfm_x86_vpdpbusd_256(a01, w1, x0l); a11 = _dfm_x86_vpdpbusd_256(a11, w1, x1l)
                                        var w2 = wp.unsafe_load[width=32](2 * GROUP_SIZE + off)
                                        a02 = _dfm_x86_vpdpbusd_256(a02, w2, x0l); a12 = _dfm_x86_vpdpbusd_256(a12, w2, x1l)
                                        var w3 = wp.unsafe_load[width=32](3 * GROUP_SIZE + off)
                                        a03 = _dfm_x86_vpdpbusd_256(a03, w3, x0l); a13 = _dfm_x86_vpdpbusd_256(a13, w3, x1l)
                                    q0v = _dfm_x86_hsum4_i32_to_f32[BITS, HAS_BIAS](a00, a01, a02, a03, v0)
                                    q1v = _dfm_x86_hsum4_i32_to_f32[BITS, HAS_BIAS](a10, a11, a12, a13, v1)
                                else:
                                    # AVX2 W4 (no VNNI): saturation-free pmadd.ub.sw + vpaddw + pmadd.wd
                                    var a00 = Z8; var a01 = Z8; var a02 = Z8; var a03 = Z8
                                    var a10 = Z8; var a11 = Z8; var a12 = Z8; var a13 = Z8
                                    comptime if GROUP_SIZE == 32:
                                        var x0h = xhp.unsafe_load[width=32](m0)
                                        var x1h = xhp.unsafe_load[width=32](m1)
                                        var x0l = xlp.unsafe_load[width=32](m0)
                                        var x1l = xlp.unsafe_load[width=32](m1)
                                        var w0 = wp.unsafe_load[width=32](0 * GROUP_SIZE)
                                        a00 = (_dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(w0, x0h), ONES16) << SH8) + _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(w0, x0l), ONES16)
                                        a10 = (_dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(w0, x1h), ONES16) << SH8) + _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(w0, x1l), ONES16)
                                        var w1 = wp.unsafe_load[width=32](1 * GROUP_SIZE)
                                        a01 = (_dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(w1, x0h), ONES16) << SH8) + _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(w1, x0l), ONES16)
                                        a11 = (_dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(w1, x1h), ONES16) << SH8) + _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(w1, x1l), ONES16)
                                        var w2 = wp.unsafe_load[width=32](2 * GROUP_SIZE)
                                        a02 = (_dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(w2, x0h), ONES16) << SH8) + _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(w2, x0l), ONES16)
                                        a12 = (_dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(w2, x1h), ONES16) << SH8) + _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(w2, x1l), ONES16)
                                        var w3 = wp.unsafe_load[width=32](3 * GROUP_SIZE)
                                        a03 = (_dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(w3, x0h), ONES16) << SH8) + _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(w3, x0l), ONES16)
                                        a13 = (_dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(w3, x1h), ONES16) << SH8) + _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(w3, x1l), ONES16)
                                    else:
                                        for cp in range(STEPS64):
                                            var off_a = cp << 6
                                            var off_b = off_a + 32
                                            var x0a = xhp.unsafe_load[width=32](m0 + off_a)
                                            var x0b = xhp.unsafe_load[width=32](m0 + off_b)
                                            var x1a = xhp.unsafe_load[width=32](m1 + off_a)
                                            var x1b = xhp.unsafe_load[width=32](m1 + off_b)
                                            var wa0 = wp.unsafe_load[width=32](0 * GROUP_SIZE + off_a)
                                            var p0 = _dfm_x86_pmaddubsw_256(wa0, x0a); var p1 = _dfm_x86_pmaddubsw_256(wa0, x1a)
                                            var wb0_v = wp.unsafe_load[width=32](0 * GROUP_SIZE + off_b)
                                            a00 += _dfm_x86_pmaddwd_256(p0 + _dfm_x86_pmaddubsw_256(wb0_v, x0b), ONES16)
                                            a10 += _dfm_x86_pmaddwd_256(p1 + _dfm_x86_pmaddubsw_256(wb0_v, x1b), ONES16)
                                            var wa1 = wp.unsafe_load[width=32](1 * GROUP_SIZE + off_a)
                                            p0 = _dfm_x86_pmaddubsw_256(wa1, x0a); p1 = _dfm_x86_pmaddubsw_256(wa1, x1a)
                                            var wb1_v = wp.unsafe_load[width=32](1 * GROUP_SIZE + off_b)
                                            a01 += _dfm_x86_pmaddwd_256(p0 + _dfm_x86_pmaddubsw_256(wb1_v, x0b), ONES16)
                                            a11 += _dfm_x86_pmaddwd_256(p1 + _dfm_x86_pmaddubsw_256(wb1_v, x1b), ONES16)
                                            var wa2 = wp.unsafe_load[width=32](2 * GROUP_SIZE + off_a)
                                            p0 = _dfm_x86_pmaddubsw_256(wa2, x0a); p1 = _dfm_x86_pmaddubsw_256(wa2, x1a)
                                            var wb2_v = wp.unsafe_load[width=32](2 * GROUP_SIZE + off_b)
                                            a02 += _dfm_x86_pmaddwd_256(p0 + _dfm_x86_pmaddubsw_256(wb2_v, x0b), ONES16)
                                            a12 += _dfm_x86_pmaddwd_256(p1 + _dfm_x86_pmaddubsw_256(wb2_v, x1b), ONES16)
                                            var wa3 = wp.unsafe_load[width=32](3 * GROUP_SIZE + off_a)
                                            p0 = _dfm_x86_pmaddubsw_256(wa3, x0a); p1 = _dfm_x86_pmaddubsw_256(wa3, x1a)
                                            var wb3_v = wp.unsafe_load[width=32](3 * GROUP_SIZE + off_b)
                                            a03 += _dfm_x86_pmaddwd_256(p0 + _dfm_x86_pmaddubsw_256(wb3_v, x0b), ONES16)
                                            a13 += _dfm_x86_pmaddwd_256(p1 + _dfm_x86_pmaddubsw_256(wb3_v, x1b), ONES16)
                                        a00 <<= SH8; a01 <<= SH8; a02 <<= SH8; a03 <<= SH8
                                        a10 <<= SH8; a11 <<= SH8; a12 <<= SH8; a13 <<= SH8
                                        for cp in range(STEPS64):
                                            var off_a = cp << 6
                                            var off_b = off_a + 32
                                            var x0a = xlp.unsafe_load[width=32](m0 + off_a)
                                            var x0b = xlp.unsafe_load[width=32](m0 + off_b)
                                            var x1a = xlp.unsafe_load[width=32](m1 + off_a)
                                            var x1b = xlp.unsafe_load[width=32](m1 + off_b)
                                            var wa0 = wp.unsafe_load[width=32](0 * GROUP_SIZE + off_a)
                                            var p0 = _dfm_x86_pmaddubsw_256(wa0, x0a); var p1 = _dfm_x86_pmaddubsw_256(wa0, x1a)
                                            var wb0_v = wp.unsafe_load[width=32](0 * GROUP_SIZE + off_b)
                                            a00 += _dfm_x86_pmaddwd_256(p0 + _dfm_x86_pmaddubsw_256(wb0_v, x0b), ONES16)
                                            a10 += _dfm_x86_pmaddwd_256(p1 + _dfm_x86_pmaddubsw_256(wb0_v, x1b), ONES16)
                                            var wa1 = wp.unsafe_load[width=32](1 * GROUP_SIZE + off_a)
                                            p0 = _dfm_x86_pmaddubsw_256(wa1, x0a); p1 = _dfm_x86_pmaddubsw_256(wa1, x1a)
                                            var wb1_v = wp.unsafe_load[width=32](1 * GROUP_SIZE + off_b)
                                            a01 += _dfm_x86_pmaddwd_256(p0 + _dfm_x86_pmaddubsw_256(wb1_v, x0b), ONES16)
                                            a11 += _dfm_x86_pmaddwd_256(p1 + _dfm_x86_pmaddubsw_256(wb1_v, x1b), ONES16)
                                            var wa2 = wp.unsafe_load[width=32](2 * GROUP_SIZE + off_a)
                                            p0 = _dfm_x86_pmaddubsw_256(wa2, x0a); p1 = _dfm_x86_pmaddubsw_256(wa2, x1a)
                                            var wb2_v = wp.unsafe_load[width=32](2 * GROUP_SIZE + off_b)
                                            a02 += _dfm_x86_pmaddwd_256(p0 + _dfm_x86_pmaddubsw_256(wb2_v, x0b), ONES16)
                                            a12 += _dfm_x86_pmaddwd_256(p1 + _dfm_x86_pmaddubsw_256(wb2_v, x1b), ONES16)
                                            var wa3 = wp.unsafe_load[width=32](3 * GROUP_SIZE + off_a)
                                            p0 = _dfm_x86_pmaddubsw_256(wa3, x0a); p1 = _dfm_x86_pmaddubsw_256(wa3, x1a)
                                            var wb3_v = wp.unsafe_load[width=32](3 * GROUP_SIZE + off_b)
                                            a03 += _dfm_x86_pmaddwd_256(p0 + _dfm_x86_pmaddubsw_256(wb3_v, x0b), ONES16)
                                            a13 += _dfm_x86_pmaddwd_256(p1 + _dfm_x86_pmaddubsw_256(wb3_v, x1b), ONES16)
                                    q0v = _dfm_x86_hsum4_i32_to_f32[BITS, HAS_BIAS](a00, a01, a02, a03, v0)
                                    q1v = _dfm_x86_hsum4_i32_to_f32[BITS, HAS_BIAS](a10, a11, a12, a13, v1)

                                var xs0 = SIMD[DType.float32, 4](xsc_p[unsafe_offset=(mb + m + 0) * ng + g])
                                var xs1 = SIMD[DType.float32, 4](xsc_p[unsafe_offset=(mb + m + 1) * ng + g])
                                comptime if HAS_BIAS:
                                    var xm0 = SIMD[DType.float32, 4](xs_p[unsafe_offset=(mb + m + 0) * ng + g])
                                    var xm1 = SIMD[DType.float32, 4](xs_p[unsafe_offset=(mb + m + 1) * ng + g])
                                    acc.unsafe_store[width=4]((m + 0) * 4, acc.unsafe_load[width=4]((m + 0) * 4) + scv * (xs0 * q0v) + biv * xm0)
                                    acc.unsafe_store[width=4]((m + 1) * 4, acc.unsafe_load[width=4]((m + 1) * 4) + scv * (xs1 * q1v) + biv * xm1)
                                else:
                                    acc.unsafe_store[width=4]((m + 0) * 4, acc.unsafe_load[width=4]((m + 0) * 4) + scv * (xs0 * q0v))
                                    acc.unsafe_store[width=4]((m + 1) * 4, acc.unsafe_load[width=4]((m + 1) * 4) + scv * (xs1 * q1v))
                                m += 2

                            if m < mc:
                                var m0 = m * ki + g_k
                                var v0 = Int32(0)
                                comptime if NEED_VIS:
                                    v0 = vis_p[unsafe_offset=m * ng + g]
                                var q0v: SIMD[DType.float32, 4]
                                comptime if USE_W8_I16_AVX2:
                                    var a0 = Z8; var a1 = Z8; var a2 = Z8; var a3 = Z8
                                    var kk = 0
                                    while kk < GROUP_SIZE:
                                        var x0 = x16p.unsafe_load[width=16](m0 + kk)
                                        a0 += _dfm_x86_pmaddwd_256(wp16.unsafe_load[width=16](0 * GROUP_SIZE + kk), x0)
                                        a1 += _dfm_x86_pmaddwd_256(wp16.unsafe_load[width=16](1 * GROUP_SIZE + kk), x0)
                                        a2 += _dfm_x86_pmaddwd_256(wp16.unsafe_load[width=16](2 * GROUP_SIZE + kk), x0)
                                        a3 += _dfm_x86_pmaddwd_256(wp16.unsafe_load[width=16](3 * GROUP_SIZE + kk), x0)
                                        kk += 16
                                    q0v = _dfm_x86_hsum4_i32_to_f32[BITS, HAS_BIAS](a0, a1, a2, a3, v0)
                                elif USE_VNNI_512:
                                    var a0 = Z16; var a1 = Z16; var a2 = Z16; var a3 = Z16
                                    for c in range(STEPS64):
                                        var off = c << 6
                                        var x0h = xhp.unsafe_load[width=64](m0 + off)
                                        a0 = _dfm_x86_vpdpbusd_512(a0, wp.unsafe_load[width=64](0 * GROUP_SIZE + off), x0h)
                                        a1 = _dfm_x86_vpdpbusd_512(a1, wp.unsafe_load[width=64](1 * GROUP_SIZE + off), x0h)
                                        a2 = _dfm_x86_vpdpbusd_512(a2, wp.unsafe_load[width=64](2 * GROUP_SIZE + off), x0h)
                                        a3 = _dfm_x86_vpdpbusd_512(a3, wp.unsafe_load[width=64](3 * GROUP_SIZE + off), x0h)
                                    a0 <<= SH8_16; a1 <<= SH8_16; a2 <<= SH8_16; a3 <<= SH8_16
                                    for c in range(STEPS64):
                                        var off = c << 6
                                        var x0l = xlp.unsafe_load[width=64](m0 + off)
                                        a0 = _dfm_x86_vpdpbusd_512(a0, wp.unsafe_load[width=64](0 * GROUP_SIZE + off), x0l)
                                        a1 = _dfm_x86_vpdpbusd_512(a1, wp.unsafe_load[width=64](1 * GROUP_SIZE + off), x0l)
                                        a2 = _dfm_x86_vpdpbusd_512(a2, wp.unsafe_load[width=64](2 * GROUP_SIZE + off), x0l)
                                        a3 = _dfm_x86_vpdpbusd_512(a3, wp.unsafe_load[width=64](3 * GROUP_SIZE + off), x0l)
                                    q0v = _dfm_x86_hsum4_i32_512_to_f32[BITS, HAS_BIAS](a0, a1, a2, a3, v0)
                                elif HAS_VNNI:
                                    var a0 = Z8; var a1 = Z8; var a2 = Z8; var a3 = Z8
                                    for c in range(STEPS32):
                                        var off = c << 5
                                        var x0h = xhp.unsafe_load[width=32](m0 + off)
                                        a0 = _dfm_x86_vpdpbusd_256(a0, wp.unsafe_load[width=32](0 * GROUP_SIZE + off), x0h)
                                        a1 = _dfm_x86_vpdpbusd_256(a1, wp.unsafe_load[width=32](1 * GROUP_SIZE + off), x0h)
                                        a2 = _dfm_x86_vpdpbusd_256(a2, wp.unsafe_load[width=32](2 * GROUP_SIZE + off), x0h)
                                        a3 = _dfm_x86_vpdpbusd_256(a3, wp.unsafe_load[width=32](3 * GROUP_SIZE + off), x0h)
                                    a0 <<= SH8; a1 <<= SH8; a2 <<= SH8; a3 <<= SH8
                                    for c in range(STEPS32):
                                        var off = c << 5
                                        var x0l = xlp.unsafe_load[width=32](m0 + off)
                                        a0 = _dfm_x86_vpdpbusd_256(a0, wp.unsafe_load[width=32](0 * GROUP_SIZE + off), x0l)
                                        a1 = _dfm_x86_vpdpbusd_256(a1, wp.unsafe_load[width=32](1 * GROUP_SIZE + off), x0l)
                                        a2 = _dfm_x86_vpdpbusd_256(a2, wp.unsafe_load[width=32](2 * GROUP_SIZE + off), x0l)
                                        a3 = _dfm_x86_vpdpbusd_256(a3, wp.unsafe_load[width=32](3 * GROUP_SIZE + off), x0l)
                                    q0v = _dfm_x86_hsum4_i32_to_f32[BITS, HAS_BIAS](a0, a1, a2, a3, v0)
                                else:
                                    var a0 = Z8; var a1 = Z8; var a2 = Z8; var a3 = Z8
                                    comptime if GROUP_SIZE == 32:
                                        var x0h = xhp.unsafe_load[width=32](m0)
                                        var x0l = xlp.unsafe_load[width=32](m0)
                                        var w0 = wp.unsafe_load[width=32](0 * GROUP_SIZE)
                                        var w1 = wp.unsafe_load[width=32](1 * GROUP_SIZE)
                                        var w2 = wp.unsafe_load[width=32](2 * GROUP_SIZE)
                                        var w3 = wp.unsafe_load[width=32](3 * GROUP_SIZE)
                                        a0 = (_dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(w0, x0h), ONES16) << SH8) + _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(w0, x0l), ONES16)
                                        a1 = (_dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(w1, x0h), ONES16) << SH8) + _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(w1, x0l), ONES16)
                                        a2 = (_dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(w2, x0h), ONES16) << SH8) + _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(w2, x0l), ONES16)
                                        a3 = (_dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(w3, x0h), ONES16) << SH8) + _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(w3, x0l), ONES16)
                                    else:
                                        for cp in range(STEPS64):
                                            var off_a = cp << 6
                                            var off_b = off_a + 32
                                            var x0a = xhp.unsafe_load[width=32](m0 + off_a)
                                            var x0b = xhp.unsafe_load[width=32](m0 + off_b)
                                            a0 += _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(wp.unsafe_load[width=32](0 * GROUP_SIZE + off_a), x0a) + _dfm_x86_pmaddubsw_256(wp.unsafe_load[width=32](0 * GROUP_SIZE + off_b), x0b), ONES16)
                                            a1 += _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(wp.unsafe_load[width=32](1 * GROUP_SIZE + off_a), x0a) + _dfm_x86_pmaddubsw_256(wp.unsafe_load[width=32](1 * GROUP_SIZE + off_b), x0b), ONES16)
                                            a2 += _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(wp.unsafe_load[width=32](2 * GROUP_SIZE + off_a), x0a) + _dfm_x86_pmaddubsw_256(wp.unsafe_load[width=32](2 * GROUP_SIZE + off_b), x0b), ONES16)
                                            a3 += _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(wp.unsafe_load[width=32](3 * GROUP_SIZE + off_a), x0a) + _dfm_x86_pmaddubsw_256(wp.unsafe_load[width=32](3 * GROUP_SIZE + off_b), x0b), ONES16)
                                        a0 <<= SH8; a1 <<= SH8; a2 <<= SH8; a3 <<= SH8
                                        for cp in range(STEPS64):
                                            var off_a = cp << 6
                                            var off_b = off_a + 32
                                            var x0a = xlp.unsafe_load[width=32](m0 + off_a)
                                            var x0b = xlp.unsafe_load[width=32](m0 + off_b)
                                            a0 += _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(wp.unsafe_load[width=32](0 * GROUP_SIZE + off_a), x0a) + _dfm_x86_pmaddubsw_256(wp.unsafe_load[width=32](0 * GROUP_SIZE + off_b), x0b), ONES16)
                                            a1 += _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(wp.unsafe_load[width=32](1 * GROUP_SIZE + off_a), x0a) + _dfm_x86_pmaddubsw_256(wp.unsafe_load[width=32](1 * GROUP_SIZE + off_b), x0b), ONES16)
                                            a2 += _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(wp.unsafe_load[width=32](2 * GROUP_SIZE + off_a), x0a) + _dfm_x86_pmaddubsw_256(wp.unsafe_load[width=32](2 * GROUP_SIZE + off_b), x0b), ONES16)
                                            a3 += _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(wp.unsafe_load[width=32](3 * GROUP_SIZE + off_a), x0a) + _dfm_x86_pmaddubsw_256(wp.unsafe_load[width=32](3 * GROUP_SIZE + off_b), x0b), ONES16)
                                    q0v = _dfm_x86_hsum4_i32_to_f32[BITS, HAS_BIAS](a0, a1, a2, a3, v0)
                                var xs0 = SIMD[DType.float32, 4](xsc_p[unsafe_offset=(mb + m) * ng + g])
                                comptime if HAS_BIAS:
                                    var xm0 = SIMD[DType.float32, 4](xs_p[unsafe_offset=(mb + m) * ng + g])
                                    acc.unsafe_store[width=4](m * 4, acc.unsafe_load[width=4](m * 4) + scv * (xs0 * q0v) + biv * xm0)
                                else:
                                    acc.unsafe_store[width=4](m * 4, acc.unsafe_load[width=4](m * 4) + scv * (xs0 * q0v))
                        for m in range(mc):
                            var ob = (mb + m) * no + n
                            comptime if HAS_RES:
                                op.unsafe_store[width=4](ob, (acc.unsafe_load[width=4](m * 4) + rp.unsafe_load[width=4](ob).cast[DType.float32]()).cast[OT]())
                            else:
                                op.unsafe_store[width=4](ob, acc.unsafe_load[width=4](m * 4).cast[OT]())

                var m_base = 0
                while m_base < m_total:
                    var m_cur = min(m_blk, m_total - m_base)
                    for m in range(m_cur):
                        var m_abs = m_base + m
                        var x_src = m_abs * k_in
                        var x_dst = m * k_in
                        for g in range(num_groups):
                            var g_k = g * GROUP_SIZE
                            var inv = xinv_all[unsafe_offset=m_abs * num_groups + g]
                            var vis_v = SIMD[DType.int32, 8](0)
                            comptime if BITS == 4:
                                comptime BLK = 32 if GROUP_SIZE == 32 else 64
                                comptime HALF_BLK = BLK >> 1
                                comptime SUB = BLK >> 4
                                var i = 0
                                while i < GROUP_SIZE:
                                    for s in range(SUB):
                                        var k0 = g_k + i + (s << 4)
                                        var v0 = x_ptr.unsafe_load[width=8](x_src + k0).cast[DType.float32]()
                                        var v1 = x_ptr.unsafe_load[width=8](x_src + k0 + 8).cast[DType.float32]()
                                        var d0 = v0.deinterleave(); var d1 = v1.deinterleave()
                                        var ve = d0[0].join(d1[0]) * inv
                                        var vo = d0[1].join(d1[1]) * inv
                                        var ae = ve.ge(Float32(0.0)).select(SIMD[DType.float32, 8](0.5), SIMD[DType.float32, 8](-0.5))
                                        var ao = vo.ge(Float32(0.0)).select(SIMD[DType.float32, 8](0.5), SIMD[DType.float32, 8](-0.5))
                                        var ie = min(max((ve + ae).cast[DType.int32](), Q16_LO), Q16_HI)
                                        var io = min(max((vo + ao).cast[DType.int32](), Q16_LO), Q16_HI)
                                        comptime if NEED_VIS:
                                            vis_v += ie + io
                                        var he = (ie + Q16_HALF) >> Q16_SH; var le = ie - (he << Q16_SH)
                                        var ho = (io + Q16_HALF) >> Q16_SH; var lo = io - (ho << Q16_SH)
                                        var eo = x_dst + g_k + i + (s << 3)
                                        var oo = eo + HALF_BLK
                                        xh_p.unsafe_store[width=8](eo, he.cast[DType.int8]())
                                        xl_p.unsafe_store[width=8](eo, le.cast[DType.int8]())
                                        xh_p.unsafe_store[width=8](oo, ho.cast[DType.int8]())
                                        xl_p.unsafe_store[width=8](oo, lo.cast[DType.int8]())
                                    i += BLK
                            elif USE_W8_I16_AVX2:
                                var i = 0
                                while i < GROUP_SIZE:
                                    var vf = x_ptr.unsafe_load[width=8](x_src + g_k + i).cast[DType.float32]() * inv
                                    var af = vf.ge(Float32(0.0)).select(SIMD[DType.float32, 8](0.5), SIMD[DType.float32, 8](-0.5))
                                    var vi = min(max((vf + af).cast[DType.int32](), Q16_LO), Q16_HI)
                                    comptime if NEED_VIS:
                                        vis_v += vi
                                    x16_p.unsafe_store[width=8](x_dst + g_k + i, vi.cast[DType.int16]())
                                    i += 8
                            else:
                                var i = 0
                                while i < GROUP_SIZE:
                                    var vf = x_ptr.unsafe_load[width=8](x_src + g_k + i).cast[DType.float32]() * inv
                                    var af = vf.ge(Float32(0.0)).select(SIMD[DType.float32, 8](0.5), SIMD[DType.float32, 8](-0.5))
                                    var vi = min(max((vf + af).cast[DType.int32](), Q16_LO), Q16_HI)
                                    comptime if NEED_VIS:
                                        vis_v += vi
                                    var hi = (vi + Q16_HALF) >> Q16_SH; var lo = vi - (hi << Q16_SH)
                                    xh_p.unsafe_store[width=8](x_dst + g_k + i, hi.cast[DType.int8]())
                                    xl_p.unsafe_store[width=8](x_dst + g_k + i, lo.cast[DType.int8]())
                                    i += 8
                            comptime if NEED_VIS:
                                vis_blk[unsafe_offset=m * num_groups + g] = vis_v.reduce_add()
                    pa[unsafe_offset=9] = Int64(m_base)
                    pa[unsafe_offset=10] = Int64(m_cur)
                    if n_panels > 1 and nw > 1:
                        _dfm_cpu_par_range(par_fn, par_ctx, n_panels, p_step, min(nw, max(1, (n_panels + p_step - 1) // p_step)), _prefill_q16_x86_cb, pa_p)
                    else:
                        _prefill_q16_x86_cb(0, Int64(n_panels), pa_p)
                    m_base += m_cur

                _ = x_q_buf^
                _ = vis_buf^
                _ = xsc_buf^
                _ = xsum_buf^
                _ = xinv_buf^
                return True
            else:
                return False
        else:
            return False

    @no_inline
    def _dfm_cpu_quant_matmul[
        XT: DType,
        ST: DType,
        OT: DType,
        BITS: Int,
        GROUP_SIZE: Int,
        HAS_BIAS: Bool,
        HAS_RES: Bool,
    ](
        x_ptr: Pointer[Scalar[XT], MutAnyOrigin],
        packed_ptr: Pointer[UInt32, MutAnyOrigin],
        s_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        b_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        res_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        out_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        m_total: Int,
        n_out: Int,
        k_in: Int,
        max_nw: Int,
        par_fn: Int,
        par_ctx: Int,
    ) -> c_int:
        if m_total <= 0 or n_out <= 0:
            return 0
        if k_in <= 0:
            for idx in range(m_total * n_out):
                comptime if HAS_RES:
                    out_ptr[unsafe_offset=idx] = res_ptr[unsafe_offset=idx]
                else:
                    out_ptr[unsafe_offset=idx] = Scalar[OT](0)
            return 0
        comptime HALF = Float32(1 << (BITS - 1))
        comptime MASK0F = SIMD[DType.uint8, 8](0x0F)
        comptime SH4 = SIMD[DType.uint8, 8](4)
        var num_groups = k_in // GROUP_SIZE
        var wb_ptr = packed_ptr.unsafe_bitcast[UInt8]()
        var nw = max(1, max_nw)

        # Prefill / batched fast path (M >= 4, N >= 4)
        if m_total >= 4 and n_out >= 4:
            var n_panels = n_out >> 2
            var n_full = n_panels << 2
            var handled_q16 = False
            comptime if CompilationTarget.has_neon():
                comptime if CompilationTarget._has_feature["dotprod"]() and (XT == DType.float16 or XT == DType.bfloat16) and (OT == DType.float16 or OT == DType.bfloat16) and (BITS == 4 or BITS == 8) and GROUP_SIZE >= 32 and (GROUP_SIZE % 32) == 0 and GROUP_SIZE <= 256:
                    handled_q16 = _dfm_cpu_qmm_q16_prefill[XT, ST, OT, BITS, GROUP_SIZE, HAS_BIAS, HAS_RES](
                        x_ptr, wb_ptr, s_ptr, b_ptr, res_ptr, out_ptr, m_total, n_out, k_in, num_groups, nw, par_fn, par_ctx
                    )
            elif CompilationTarget.is_x86() and CompilationTarget.has_avx2():
                comptime if (XT == DType.float16 or XT == DType.bfloat16) and (OT == DType.float16 or OT == DType.bfloat16) and (BITS == 4 or BITS == 8) and (GROUP_SIZE == 32 or GROUP_SIZE == 64 or GROUP_SIZE == 128 or GROUP_SIZE == 256):
                    handled_q16 = _dfm_cpu_qmm_q16_prefill[XT, ST, OT, BITS, GROUP_SIZE, HAS_BIAS, HAS_RES](
                        x_ptr, wb_ptr, s_ptr, b_ptr, res_ptr, out_ptr, m_total, n_out, k_in, num_groups, nw, par_fn, par_ctx
                    )
            if not handled_q16:
                var m_blk = min(m_total, 256)
                var p_step = 2 if n_panels >= nw * 4 else 1

                var x_buf = _DfmCpuBuf[Float32]()
                comptime if XT != DType.float32:
                    x_buf = _DfmCpuBuf[Float32](m_blk * k_in, False)
                    if x_buf.addr == 0:
                        return -1

                var pa = stack_allocation[12, Int64]()
                pa[unsafe_offset=1] = Int64(Int(wb_ptr))
                pa[unsafe_offset=2] = Int64(Int(s_ptr))
                pa[unsafe_offset=3] = Int64(Int(b_ptr))
                pa[unsafe_offset=4] = Int64(Int(res_ptr))
                pa[unsafe_offset=5] = Int64(Int(out_ptr))
                pa[unsafe_offset=9] = Int64(n_out)
                pa[unsafe_offset=10] = Int64(k_in)
                pa[unsafe_offset=11] = Int64(num_groups)
                var pa_p = pa.unsafe_origin_cast[MutAnyOrigin]()

                def _prefill_cb(ps64: Int64, pe64: Int64, ua: Pointer[Int64, MutAnyOrigin]):
                    var x_f32 = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=0]))
                    var wbp = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=1]))
                    var sp = Pointer[Scalar[ST], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=2]))
                    var bp = Pointer[Scalar[ST], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=3]))
                    var rp = Pointer[Scalar[OT], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=4]))
                    var op = Pointer[Scalar[OT], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=5]))
                    var mb = Int(ua[unsafe_offset=6])
                    var mc = Int(ua[unsafe_offset=7])
                    var xro = Int(ua[unsafe_offset=8])
                    var no = Int(ua[unsafe_offset=9])
                    var ki = Int(ua[unsafe_offset=10])
                    var ng = Int(ua[unsafe_offset=11])
                    var wtmp = stack_allocation[4 * GROUP_SIZE, Float32]()
                    var acc = stack_allocation[256 * 4, Float32]()
                    var wb_stride = (ki >> 1) if BITS == 4 else ki
                    for np in range(Int(ps64), Int(pe64)):
                        var n = np << 2
                        var g0 = n * ng
                        var g1 = (n + 1) * ng
                        var g2 = (n + 2) * ng
                        var g3 = (n + 3) * ng
                        var wb0 = n * wb_stride
                        var wb1 = (n + 1) * wb_stride
                        var wb2 = (n + 2) * wb_stride
                        var wb3 = (n + 3) * wb_stride

                        for idx in range(mc * 4):
                            acc[unsafe_offset=idx] = Float32(0.0)

                        for g in range(ng):
                            var g_k = g * GROUP_SIZE
                            var sc0 = Float32(sp[unsafe_offset=g0 + g])
                            var sc1 = Float32(sp[unsafe_offset=g1 + g])
                            var sc2 = Float32(sp[unsafe_offset=g2 + g])
                            var sc3 = Float32(sp[unsafe_offset=g3 + g])
                            var bi0 = Float32(bp[unsafe_offset=g0 + g]) if HAS_BIAS else Float32(0.0)
                            var bi1 = Float32(bp[unsafe_offset=g1 + g]) if HAS_BIAS else Float32(0.0)
                            var bi2 = Float32(bp[unsafe_offset=g2 + g]) if HAS_BIAS else Float32(0.0)
                            var bi3 = Float32(bp[unsafe_offset=g3 + g]) if HAS_BIAS else Float32(0.0)

                            comptime if BITS == 4:
                                var i = 0
                                while i < GROUP_SIZE:
                                    var boff = (g_k + i) >> 1
                                    var b0 = wbp.unsafe_load[width=8](wb0 + boff)
                                    var b1 = wbp.unsafe_load[width=8](wb1 + boff)
                                    var b2 = wbp.unsafe_load[width=8](wb2 + boff)
                                    var b3 = wbp.unsafe_load[width=8](wb3 + boff)
                                    comptime if HAS_BIAS:
                                        wtmp.unsafe_store[width=16](0 * GROUP_SIZE + i, ((b0 & MASK0F).cast[DType.float32]() * sc0 + bi0).interleave((b0 >> SH4).cast[DType.float32]() * sc0 + bi0))
                                        wtmp.unsafe_store[width=16](1 * GROUP_SIZE + i, ((b1 & MASK0F).cast[DType.float32]() * sc1 + bi1).interleave((b1 >> SH4).cast[DType.float32]() * sc1 + bi1))
                                        wtmp.unsafe_store[width=16](2 * GROUP_SIZE + i, ((b2 & MASK0F).cast[DType.float32]() * sc2 + bi2).interleave((b2 >> SH4).cast[DType.float32]() * sc2 + bi2))
                                        wtmp.unsafe_store[width=16](3 * GROUP_SIZE + i, ((b3 & MASK0F).cast[DType.float32]() * sc3 + bi3).interleave((b3 >> SH4).cast[DType.float32]() * sc3 + bi3))
                                    else:
                                        wtmp.unsafe_store[width=16](0 * GROUP_SIZE + i, (((b0 & MASK0F).cast[DType.float32]() - HALF) * sc0).interleave(((b0 >> SH4).cast[DType.float32]() - HALF) * sc0))
                                        wtmp.unsafe_store[width=16](1 * GROUP_SIZE + i, (((b1 & MASK0F).cast[DType.float32]() - HALF) * sc1).interleave(((b1 >> SH4).cast[DType.float32]() - HALF) * sc1))
                                        wtmp.unsafe_store[width=16](2 * GROUP_SIZE + i, (((b2 & MASK0F).cast[DType.float32]() - HALF) * sc2).interleave(((b2 >> SH4).cast[DType.float32]() - HALF) * sc2))
                                        wtmp.unsafe_store[width=16](3 * GROUP_SIZE + i, (((b3 & MASK0F).cast[DType.float32]() - HALF) * sc3).interleave(((b3 >> SH4).cast[DType.float32]() - HALF) * sc3))
                                    i += 16
                            else:
                                var i = 0
                                while i < GROUP_SIZE:
                                    var q0 = wbp.unsafe_load[width=8](wb0 + g_k + i).cast[DType.float32]()
                                    var q1 = wbp.unsafe_load[width=8](wb1 + g_k + i).cast[DType.float32]()
                                    var q2 = wbp.unsafe_load[width=8](wb2 + g_k + i).cast[DType.float32]()
                                    var q3 = wbp.unsafe_load[width=8](wb3 + g_k + i).cast[DType.float32]()
                                    comptime if HAS_BIAS:
                                        wtmp.unsafe_store[width=8](0 * GROUP_SIZE + i, q0 * sc0 + bi0)
                                        wtmp.unsafe_store[width=8](1 * GROUP_SIZE + i, q1 * sc1 + bi1)
                                        wtmp.unsafe_store[width=8](2 * GROUP_SIZE + i, q2 * sc2 + bi2)
                                        wtmp.unsafe_store[width=8](3 * GROUP_SIZE + i, q3 * sc3 + bi3)
                                    else:
                                        wtmp.unsafe_store[width=8](0 * GROUP_SIZE + i, (q0 - HALF) * sc0)
                                        wtmp.unsafe_store[width=8](1 * GROUP_SIZE + i, (q1 - HALF) * sc1)
                                        wtmp.unsafe_store[width=8](2 * GROUP_SIZE + i, (q2 - HALF) * sc2)
                                        wtmp.unsafe_store[width=8](3 * GROUP_SIZE + i, (q3 - HALF) * sc3)
                                    i += 8

                            comptime F32_W = 16 if (CompilationTarget.is_x86() and CompilationTarget.has_avx512f() and (GROUP_SIZE % 16) == 0) else (8 if (CompilationTarget.is_x86() and CompilationTarget.has_avx2() and (GROUP_SIZE % 8) == 0) else 4)
                            var m = 0
                            comptime if F32_W == 8:
                                while m + 2 <= mc:
                                    var a00 = SIMD[DType.float32, 8](0.0)
                                    var a01 = SIMD[DType.float32, 8](0.0)
                                    var a02 = SIMD[DType.float32, 8](0.0)
                                    var a03 = SIMD[DType.float32, 8](0.0)
                                    var a10 = SIMD[DType.float32, 8](0.0)
                                    var a11 = SIMD[DType.float32, 8](0.0)
                                    var a12 = SIMD[DType.float32, 8](0.0)
                                    var a13 = SIMD[DType.float32, 8](0.0)
                                    var xb0 = (xro + m + 0) * ki + g_k
                                    var xb1 = (xro + m + 1) * ki + g_k
                                    var kk = 0
                                    while kk < GROUP_SIZE:
                                        var x0 = x_f32.unsafe_load[width=8](xb0 + kk)
                                        var x1 = x_f32.unsafe_load[width=8](xb1 + kk)
                                        var w0 = wtmp.unsafe_load[width=8](0 * GROUP_SIZE + kk)
                                        a00 += x0 * w0; a10 += x1 * w0
                                        var w1 = wtmp.unsafe_load[width=8](1 * GROUP_SIZE + kk)
                                        a01 += x0 * w1; a11 += x1 * w1
                                        var w2 = wtmp.unsafe_load[width=8](2 * GROUP_SIZE + kk)
                                        a02 += x0 * w2; a12 += x1 * w2
                                        var w3 = wtmp.unsafe_load[width=8](3 * GROUP_SIZE + kk)
                                        a03 += x0 * w3; a13 += x1 * w3
                                        kk += 8
                                    acc[unsafe_offset=(m + 0) * 4 + 0] += a00.reduce_add()
                                    acc[unsafe_offset=(m + 0) * 4 + 1] += a01.reduce_add()
                                    acc[unsafe_offset=(m + 0) * 4 + 2] += a02.reduce_add()
                                    acc[unsafe_offset=(m + 0) * 4 + 3] += a03.reduce_add()
                                    acc[unsafe_offset=(m + 1) * 4 + 0] += a10.reduce_add()
                                    acc[unsafe_offset=(m + 1) * 4 + 1] += a11.reduce_add()
                                    acc[unsafe_offset=(m + 1) * 4 + 2] += a12.reduce_add()
                                    acc[unsafe_offset=(m + 1) * 4 + 3] += a13.reduce_add()
                                    m += 2
                            else:
                                while m + 4 <= mc:
                                    var a00 = SIMD[DType.float32, F32_W](0.0)
                                    var a01 = SIMD[DType.float32, F32_W](0.0)
                                    var a02 = SIMD[DType.float32, F32_W](0.0)
                                    var a03 = SIMD[DType.float32, F32_W](0.0)
                                    var a10 = SIMD[DType.float32, F32_W](0.0)
                                    var a11 = SIMD[DType.float32, F32_W](0.0)
                                    var a12 = SIMD[DType.float32, F32_W](0.0)
                                    var a13 = SIMD[DType.float32, F32_W](0.0)
                                    var a20 = SIMD[DType.float32, F32_W](0.0)
                                    var a21 = SIMD[DType.float32, F32_W](0.0)
                                    var a22 = SIMD[DType.float32, F32_W](0.0)
                                    var a23 = SIMD[DType.float32, F32_W](0.0)
                                    var a30 = SIMD[DType.float32, F32_W](0.0)
                                    var a31 = SIMD[DType.float32, F32_W](0.0)
                                    var a32 = SIMD[DType.float32, F32_W](0.0)
                                    var a33 = SIMD[DType.float32, F32_W](0.0)
                                    var xb0 = (xro + m + 0) * ki + g_k
                                    var xb1 = (xro + m + 1) * ki + g_k
                                    var xb2 = (xro + m + 2) * ki + g_k
                                    var xb3 = (xro + m + 3) * ki + g_k
                                    var kk = 0
                                    while kk < GROUP_SIZE:
                                        var w0 = wtmp.unsafe_load[width=F32_W](0 * GROUP_SIZE + kk)
                                        var w1 = wtmp.unsafe_load[width=F32_W](1 * GROUP_SIZE + kk)
                                        var w2 = wtmp.unsafe_load[width=F32_W](2 * GROUP_SIZE + kk)
                                        var w3 = wtmp.unsafe_load[width=F32_W](3 * GROUP_SIZE + kk)
                                        var x0 = x_f32.unsafe_load[width=F32_W](xb0 + kk)
                                        var x1 = x_f32.unsafe_load[width=F32_W](xb1 + kk)
                                        var x2 = x_f32.unsafe_load[width=F32_W](xb2 + kk)
                                        var x3 = x_f32.unsafe_load[width=F32_W](xb3 + kk)
                                        a00 += x0 * w0
                                        a01 += x0 * w1
                                        a02 += x0 * w2
                                        a03 += x0 * w3
                                        a10 += x1 * w0
                                        a11 += x1 * w1
                                        a12 += x1 * w2
                                        a13 += x1 * w3
                                        a20 += x2 * w0
                                        a21 += x2 * w1
                                        a22 += x2 * w2
                                        a23 += x2 * w3
                                        a30 += x3 * w0
                                        a31 += x3 * w1
                                        a32 += x3 * w2
                                        a33 += x3 * w3
                                        kk += F32_W
                                    acc[unsafe_offset=(m + 0) * 4 + 0] += a00.reduce_add()
                                    acc[unsafe_offset=(m + 0) * 4 + 1] += a01.reduce_add()
                                    acc[unsafe_offset=(m + 0) * 4 + 2] += a02.reduce_add()
                                    acc[unsafe_offset=(m + 0) * 4 + 3] += a03.reduce_add()
                                    acc[unsafe_offset=(m + 1) * 4 + 0] += a10.reduce_add()
                                    acc[unsafe_offset=(m + 1) * 4 + 1] += a11.reduce_add()
                                    acc[unsafe_offset=(m + 1) * 4 + 2] += a12.reduce_add()
                                    acc[unsafe_offset=(m + 1) * 4 + 3] += a13.reduce_add()
                                    acc[unsafe_offset=(m + 2) * 4 + 0] += a20.reduce_add()
                                    acc[unsafe_offset=(m + 2) * 4 + 1] += a21.reduce_add()
                                    acc[unsafe_offset=(m + 2) * 4 + 2] += a22.reduce_add()
                                    acc[unsafe_offset=(m + 2) * 4 + 3] += a23.reduce_add()
                                    acc[unsafe_offset=(m + 3) * 4 + 0] += a30.reduce_add()
                                    acc[unsafe_offset=(m + 3) * 4 + 1] += a31.reduce_add()
                                    acc[unsafe_offset=(m + 3) * 4 + 2] += a32.reduce_add()
                                    acc[unsafe_offset=(m + 3) * 4 + 3] += a33.reduce_add()
                                    m += 4
                            while m < mc:
                                var a0 = SIMD[DType.float32, F32_W](0.0)
                                var a1 = SIMD[DType.float32, F32_W](0.0)
                                var a2 = SIMD[DType.float32, F32_W](0.0)
                                var a3 = SIMD[DType.float32, F32_W](0.0)
                                var xb = (xro + m) * ki + g_k
                                var kk = 0
                                while kk < GROUP_SIZE:
                                    var xv = x_f32.unsafe_load[width=F32_W](xb + kk)
                                    a0 += xv * wtmp.unsafe_load[width=F32_W](0 * GROUP_SIZE + kk)
                                    a1 += xv * wtmp.unsafe_load[width=F32_W](1 * GROUP_SIZE + kk)
                                    a2 += xv * wtmp.unsafe_load[width=F32_W](2 * GROUP_SIZE + kk)
                                    a3 += xv * wtmp.unsafe_load[width=F32_W](3 * GROUP_SIZE + kk)
                                    kk += F32_W
                                acc[unsafe_offset=m * 4 + 0] += a0.reduce_add()
                                acc[unsafe_offset=m * 4 + 1] += a1.reduce_add()
                                acc[unsafe_offset=m * 4 + 2] += a2.reduce_add()
                                acc[unsafe_offset=m * 4 + 3] += a3.reduce_add()
                                m += 1

                        for m in range(mc):
                            var ob = (mb + m) * no + n
                            comptime if HAS_RES:
                                op.unsafe_store[width=4](ob, (acc.unsafe_load[width=4](m * 4) + rp.unsafe_load[width=4](ob).cast[DType.float32]()).cast[OT]())
                            else:
                                op.unsafe_store[width=4](ob, acc.unsafe_load[width=4](m * 4).cast[OT]())

                var m_base = 0
                while m_base < m_total:
                    var m_cur = min(m_blk, m_total - m_base)
                    var x_f32_addr: Int
                    var x_row_off = 0
                    comptime if XT == DType.float32:
                        x_f32_addr = Int(x_ptr)
                        x_row_off = m_base
                    else:
                        var xf_p = x_buf.ptr()
                        x_f32_addr = Int(xf_p)
                        var src_off = m_base * k_in
                        var total_x = m_cur * k_in
                        var xi = 0
                        while xi + 8 <= total_x:
                            xf_p.unsafe_store[width=8](xi, x_ptr.unsafe_load[width=8](src_off + xi).cast[DType.float32]())
                            xi += 8
                        while xi < total_x:
                            xf_p[unsafe_offset=xi] = Float32(x_ptr[unsafe_offset=src_off + xi])
                            xi += 1

                    pa[unsafe_offset=0] = Int64(x_f32_addr)
                    pa[unsafe_offset=6] = Int64(m_base)
                    pa[unsafe_offset=7] = Int64(m_cur)
                    pa[unsafe_offset=8] = Int64(x_row_off)
                    _dfm_cpu_par_range(par_fn, par_ctx, n_panels, p_step, min(nw, max(1, (n_panels + p_step - 1) // p_step)), _prefill_cb, pa_p)
                    m_base += m_cur

                _ = x_buf^

            # Handle residual 1..3 tail columns when n_out is not divisible by 4
            var nt = n_full
            while nt < n_out:
                var w_g_base = nt * num_groups
                comptime if BITS == 4:
                    var w_b_base = nt * (k_in >> 1)
                    for m in range(m_total):
                        var x_base = m * k_in
                        var acc = Float32(0.0)
                        for g in range(num_groups):
                            var g_off = w_g_base + g
                            var sc = Float32(s_ptr[unsafe_offset=g_off])
                            var bi = Float32(b_ptr[unsafe_offset=g_off]) if HAS_BIAS else Float32(0.0)
                            var g_k = g * GROUP_SIZE
                            var de = SIMD[DType.float32, 8](0.0)
                            var do_ = SIMD[DType.float32, 8](0.0)
                            var i = 0
                            while i < GROUP_SIZE:
                                var v0 = x_ptr.unsafe_load[width=8](x_base + g_k + i).cast[DType.float32]()
                                var v1 = x_ptr.unsafe_load[width=8](x_base + g_k + i + 8).cast[DType.float32]()
                                var dd0 = v0.deinterleave()
                                var dd1 = v1.deinterleave()
                                var xe = dd0[0].join(dd1[0])
                                var xo = dd0[1].join(dd1[1])
                                var bw = wb_ptr.unsafe_load[width=8](w_b_base + ((g_k + i) >> 1))
                                comptime if HAS_BIAS:
                                    de += xe * ((bw & MASK0F).cast[DType.float32]() * sc + bi)
                                    do_ += xo * ((bw >> SH4).cast[DType.float32]() * sc + bi)
                                else:
                                    de += xe * (((bw & MASK0F).cast[DType.float32]() - HALF) * sc)
                                    do_ += xo * (((bw >> SH4).cast[DType.float32]() - HALF) * sc)
                                i += 16
                            acc += (de + do_).reduce_add()
                        var ob = m * n_out + nt
                        comptime if HAS_RES:
                            out_ptr[unsafe_offset=ob] = Scalar[OT](acc + Float32(res_ptr[unsafe_offset=ob]))
                        else:
                            out_ptr[unsafe_offset=ob] = Scalar[OT](acc)
                else:
                    var w_b_base = nt * k_in
                    for m in range(m_total):
                        var x_base = m * k_in
                        var acc = Float32(0.0)
                        for g in range(num_groups):
                            var g_off = w_g_base + g
                            var sc = Float32(s_ptr[unsafe_offset=g_off])
                            var bi = Float32(b_ptr[unsafe_offset=g_off]) if HAS_BIAS else Float32(0.0)
                            var g_k = g * GROUP_SIZE
                            var dv = SIMD[DType.float32, 8](0.0)
                            var i = 0
                            while i < GROUP_SIZE:
                                var xv = x_ptr.unsafe_load[width=8](x_base + g_k + i).cast[DType.float32]()
                                var qw = wb_ptr.unsafe_load[width=8](w_b_base + g_k + i).cast[DType.float32]()
                                comptime if HAS_BIAS:
                                    dv += xv * (qw * sc + bi)
                                else:
                                    dv += xv * ((qw - HALF) * sc)
                                i += 8
                            acc += dv.reduce_add()
                        var ob = m * n_out + nt
                        comptime if HAS_RES:
                            out_ptr[unsafe_offset=ob] = Scalar[OT](acc + Float32(res_ptr[unsafe_offset=ob]))
                        else:
                            out_ptr[unsafe_offset=ob] = Scalar[OT](acc)
                nt += 1
            return 0

        # Decode / small-M path: ARM64 dotprod or x86_64 VNNI/AVX2 Q16 fast path for f16/bf16, with exact FP32 fallback
        comptime if CompilationTarget.has_neon():
            comptime if CompilationTarget._has_feature["dotprod"]() and (XT == DType.float16 or XT == DType.bfloat16) and (OT == DType.float16 or OT == DType.bfloat16) and (BITS == 4 or BITS == 8) and GROUP_SIZE >= 32 and (GROUP_SIZE % 32) == 0 and GROUP_SIZE <= 256:
                if _dfm_cpu_qmm_q16_decode[XT, ST, OT, BITS, GROUP_SIZE, HAS_BIAS, HAS_RES](
                    x_ptr, wb_ptr, s_ptr, b_ptr, res_ptr, out_ptr, m_total, n_out, k_in, num_groups, nw, par_fn, par_ctx
                ):
                    return 0
        elif CompilationTarget.is_x86() and CompilationTarget.has_avx2():
            comptime if (XT == DType.float16 or XT == DType.bfloat16) and (OT == DType.float16 or OT == DType.bfloat16) and (BITS == 4 or BITS == 8) and (GROUP_SIZE == 32 or GROUP_SIZE == 64 or GROUP_SIZE == 128 or GROUP_SIZE == 256):
                if _dfm_cpu_qmm_q16_decode[XT, ST, OT, BITS, GROUP_SIZE, HAS_BIAS, HAS_RES](
                    x_ptr, wb_ptr, s_ptr, b_ptr, res_ptr, out_ptr, m_total, n_out, k_in, num_groups, nw, par_fn, par_ctx
                ):
                    return 0

        var half_k = k_in >> 1
        var x_elems = m_total * k_in
        var x_stk = stack_allocation[4096, Float32]()
        var use_stk = x_elems <= 4096
        var heap_x = _DfmCpuBuf[Float32]()
        var x0_ptr = x_stk.unsafe_origin_cast[MutAnyOrigin]()
        var x1_ptr = x0_ptr.unsafe_offset(m_total * half_k)
        if not use_stk:
            heap_x = _DfmCpuBuf[Float32](x_elems, False)
            if heap_x.addr == 0:
                return -1
            var base_addr = heap_x.addr
            x0_ptr = Pointer[Float32, MutAnyOrigin](unsafe_from_address=base_addr)
            x1_ptr = Pointer[Float32, MutAnyOrigin](unsafe_from_address=base_addr + (m_total * half_k) * 4)

        for m in range(m_total):
            var x_base = m * k_in
            var xm_half = m * half_k
            for g in range(num_groups):
                var g_k = g * GROUP_SIZE
                comptime if BITS == 4:
                    var i = 0
                    while i < GROUP_SIZE:
                        var v0 = x_ptr.unsafe_load[width=8](x_base + g_k + i).cast[DType.float32]()
                        var v1 = x_ptr.unsafe_load[width=8](x_base + g_k + i + 8).cast[DType.float32]()
                        var dd0 = v0.deinterleave()
                        var dd1 = v1.deinterleave()
                        var boff = (g_k + i) >> 1
                        x0_ptr.unsafe_store[width=8](xm_half + boff, dd0[0].join(dd1[0]))
                        x1_ptr.unsafe_store[width=8](xm_half + boff, dd0[1].join(dd1[1]))
                        i += 16
                else:
                    var i = 0
                    while i < GROUP_SIZE:
                        var xv = x_ptr.unsafe_load[width=8](x_base + g_k + i).cast[DType.float32]()
                        x0_ptr.unsafe_store[width=8](x_base + g_k + i, xv)
                        i += 8

        var da = stack_allocation[11, Int64]()
        da[unsafe_offset=0] = Int64(Int(x0_ptr))
        da[unsafe_offset=1] = Int64(Int(x1_ptr))
        da[unsafe_offset=2] = Int64(Int(wb_ptr))
        da[unsafe_offset=3] = Int64(Int(s_ptr))
        da[unsafe_offset=4] = Int64(Int(b_ptr))
        da[unsafe_offset=5] = Int64(Int(res_ptr))
        da[unsafe_offset=6] = Int64(Int(out_ptr))
        da[unsafe_offset=7] = Int64(m_total)
        da[unsafe_offset=8] = Int64(n_out)
        da[unsafe_offset=9] = Int64(k_in)
        da[unsafe_offset=10] = Int64(num_groups)
        var da_p = da.unsafe_origin_cast[MutAnyOrigin]()

        def _decode_cb(ns64: Int64, ne64: Int64, ua: Pointer[Int64, MutAnyOrigin]):
            var xe_p = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=0]))
            var xo_p = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=1]))
            var wbp = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=2]))
            var sp = Pointer[Scalar[ST], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=3]))
            var bp = Pointer[Scalar[ST], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=4]))
            var rp = Pointer[Scalar[OT], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=5]))
            var op = Pointer[Scalar[OT], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=6]))
            var mt = Int(ua[unsafe_offset=7])
            var no = Int(ua[unsafe_offset=8])
            var ki = Int(ua[unsafe_offset=9])
            var ng = Int(ua[unsafe_offset=10])
            var hk = ki >> 1
            var n = Int(ns64)
            var ne = Int(ne64)

            while n + 4 <= ne:
                var g0 = n * ng
                var g1 = (n + 1) * ng
                var g2 = (n + 2) * ng
                var g3 = (n + 3) * ng
                comptime if BITS == 4:
                    var wb0 = n * hk
                    var wb1 = (n + 1) * hk
                    var wb2 = (n + 2) * hk
                    var wb3 = (n + 3) * hk
                    for m in range(mt):
                        var xm_half = m * hk
                        var acc0 = Float32(0.0)
                        var acc1 = Float32(0.0)
                        var acc2 = Float32(0.0)
                        var acc3 = Float32(0.0)
                        for g in range(ng):
                            var g_k = g * GROUP_SIZE
                            var sc0 = Float32(sp[unsafe_offset=g0 + g])
                            var sc1 = Float32(sp[unsafe_offset=g1 + g])
                            var sc2 = Float32(sp[unsafe_offset=g2 + g])
                            var sc3 = Float32(sp[unsafe_offset=g3 + g])
                            var bi0 = Float32(bp[unsafe_offset=g0 + g]) if HAS_BIAS else Float32(0.0)
                            var bi1 = Float32(bp[unsafe_offset=g1 + g]) if HAS_BIAS else Float32(0.0)
                            var bi2 = Float32(bp[unsafe_offset=g2 + g]) if HAS_BIAS else Float32(0.0)
                            var bi3 = Float32(bp[unsafe_offset=g3 + g]) if HAS_BIAS else Float32(0.0)
                            var d0e = SIMD[DType.float32, 8](0.0)
                            var d0o = SIMD[DType.float32, 8](0.0)
                            var d1e = SIMD[DType.float32, 8](0.0)
                            var d1o = SIMD[DType.float32, 8](0.0)
                            var d2e = SIMD[DType.float32, 8](0.0)
                            var d2o = SIMD[DType.float32, 8](0.0)
                            var d3e = SIMD[DType.float32, 8](0.0)
                            var d3o = SIMD[DType.float32, 8](0.0)
                            var i = 0
                            while i < GROUP_SIZE:
                                var boff = (g_k + i) >> 1
                                var xe = xe_p.unsafe_load[width=8](xm_half + boff)
                                var xo = xo_p.unsafe_load[width=8](xm_half + boff)
                                var b0 = wbp.unsafe_load[width=8](wb0 + boff)
                                var b1 = wbp.unsafe_load[width=8](wb1 + boff)
                                var b2 = wbp.unsafe_load[width=8](wb2 + boff)
                                var b3 = wbp.unsafe_load[width=8](wb3 + boff)
                                comptime if HAS_BIAS:
                                    d0e += xe * ((b0 & MASK0F).cast[DType.float32]() * sc0 + bi0)
                                    d0o += xo * ((b0 >> SH4).cast[DType.float32]() * sc0 + bi0)
                                    d1e += xe * ((b1 & MASK0F).cast[DType.float32]() * sc1 + bi1)
                                    d1o += xo * ((b1 >> SH4).cast[DType.float32]() * sc1 + bi1)
                                    d2e += xe * ((b2 & MASK0F).cast[DType.float32]() * sc2 + bi2)
                                    d2o += xo * ((b2 >> SH4).cast[DType.float32]() * sc2 + bi2)
                                    d3e += xe * ((b3 & MASK0F).cast[DType.float32]() * sc3 + bi3)
                                    d3o += xo * ((b3 >> SH4).cast[DType.float32]() * sc3 + bi3)
                                else:
                                    d0e += xe * (((b0 & MASK0F).cast[DType.float32]() - HALF) * sc0)
                                    d0o += xo * (((b0 >> SH4).cast[DType.float32]() - HALF) * sc0)
                                    d1e += xe * (((b1 & MASK0F).cast[DType.float32]() - HALF) * sc1)
                                    d1o += xo * (((b1 >> SH4).cast[DType.float32]() - HALF) * sc1)
                                    d2e += xe * (((b2 & MASK0F).cast[DType.float32]() - HALF) * sc2)
                                    d2o += xo * (((b2 >> SH4).cast[DType.float32]() - HALF) * sc2)
                                    d3e += xe * (((b3 & MASK0F).cast[DType.float32]() - HALF) * sc3)
                                    d3o += xo * (((b3 >> SH4).cast[DType.float32]() - HALF) * sc3)
                                i += 16
                            acc0 += (d0e + d0o).reduce_add()
                            acc1 += (d1e + d1o).reduce_add()
                            acc2 += (d2e + d2o).reduce_add()
                            acc3 += (d3e + d3o).reduce_add()
                        var ob = m * no + n
                        comptime if HAS_RES:
                            op[unsafe_offset=ob + 0] = Scalar[OT](acc0 + Float32(rp[unsafe_offset=ob + 0]))
                            op[unsafe_offset=ob + 1] = Scalar[OT](acc1 + Float32(rp[unsafe_offset=ob + 1]))
                            op[unsafe_offset=ob + 2] = Scalar[OT](acc2 + Float32(rp[unsafe_offset=ob + 2]))
                            op[unsafe_offset=ob + 3] = Scalar[OT](acc3 + Float32(rp[unsafe_offset=ob + 3]))
                        else:
                            op[unsafe_offset=ob + 0] = Scalar[OT](acc0)
                            op[unsafe_offset=ob + 1] = Scalar[OT](acc1)
                            op[unsafe_offset=ob + 2] = Scalar[OT](acc2)
                            op[unsafe_offset=ob + 3] = Scalar[OT](acc3)
                else:
                    var wb0 = n * ki
                    var wb1 = (n + 1) * ki
                    var wb2 = (n + 2) * ki
                    var wb3 = (n + 3) * ki
                    for m in range(mt):
                        var x_base = m * ki
                        var acc0 = Float32(0.0)
                        var acc1 = Float32(0.0)
                        var acc2 = Float32(0.0)
                        var acc3 = Float32(0.0)
                        for g in range(ng):
                            var g_k = g * GROUP_SIZE
                            var sc0 = Float32(sp[unsafe_offset=g0 + g])
                            var sc1 = Float32(sp[unsafe_offset=g1 + g])
                            var sc2 = Float32(sp[unsafe_offset=g2 + g])
                            var sc3 = Float32(sp[unsafe_offset=g3 + g])
                            var bi0 = Float32(bp[unsafe_offset=g0 + g]) if HAS_BIAS else Float32(0.0)
                            var bi1 = Float32(bp[unsafe_offset=g1 + g]) if HAS_BIAS else Float32(0.0)
                            var bi2 = Float32(bp[unsafe_offset=g2 + g]) if HAS_BIAS else Float32(0.0)
                            var bi3 = Float32(bp[unsafe_offset=g3 + g]) if HAS_BIAS else Float32(0.0)
                            var d0v = SIMD[DType.float32, 8](0.0)
                            var d1v = SIMD[DType.float32, 8](0.0)
                            var d2v = SIMD[DType.float32, 8](0.0)
                            var d3v = SIMD[DType.float32, 8](0.0)
                            var i = 0
                            while i < GROUP_SIZE:
                                var xv = xe_p.unsafe_load[width=8](x_base + g_k + i)
                                var q0 = wbp.unsafe_load[width=8](wb0 + g_k + i).cast[DType.float32]()
                                var q1 = wbp.unsafe_load[width=8](wb1 + g_k + i).cast[DType.float32]()
                                var q2 = wbp.unsafe_load[width=8](wb2 + g_k + i).cast[DType.float32]()
                                var q3 = wbp.unsafe_load[width=8](wb3 + g_k + i).cast[DType.float32]()
                                comptime if HAS_BIAS:
                                    d0v += xv * (q0 * sc0 + bi0)
                                    d1v += xv * (q1 * sc1 + bi1)
                                    d2v += xv * (q2 * sc2 + bi2)
                                    d3v += xv * (q3 * sc3 + bi3)
                                else:
                                    d0v += xv * ((q0 - HALF) * sc0)
                                    d1v += xv * ((q1 - HALF) * sc1)
                                    d2v += xv * ((q2 - HALF) * sc2)
                                    d3v += xv * ((q3 - HALF) * sc3)
                                i += 8
                            acc0 += d0v.reduce_add()
                            acc1 += d1v.reduce_add()
                            acc2 += d2v.reduce_add()
                            acc3 += d3v.reduce_add()
                        var ob = m * no + n
                        comptime if HAS_RES:
                            op[unsafe_offset=ob + 0] = Scalar[OT](acc0 + Float32(rp[unsafe_offset=ob + 0]))
                            op[unsafe_offset=ob + 1] = Scalar[OT](acc1 + Float32(rp[unsafe_offset=ob + 1]))
                            op[unsafe_offset=ob + 2] = Scalar[OT](acc2 + Float32(rp[unsafe_offset=ob + 2]))
                            op[unsafe_offset=ob + 3] = Scalar[OT](acc3 + Float32(rp[unsafe_offset=ob + 3]))
                        else:
                            op[unsafe_offset=ob + 0] = Scalar[OT](acc0)
                            op[unsafe_offset=ob + 1] = Scalar[OT](acc1)
                            op[unsafe_offset=ob + 2] = Scalar[OT](acc2)
                            op[unsafe_offset=ob + 3] = Scalar[OT](acc3)
                n += 4

            while n < ne:
                var w_g_base = n * ng
                comptime if BITS == 4:
                    var w_b_base = n * hk
                    for m in range(mt):
                        var xm_half = m * hk
                        var acc = Float32(0.0)
                        for g in range(ng):
                            var g_off = w_g_base + g
                            var sc = Float32(sp[unsafe_offset=g_off])
                            var bi = Float32(bp[unsafe_offset=g_off]) if HAS_BIAS else Float32(0.0)
                            var g_k = g * GROUP_SIZE
                            var de = SIMD[DType.float32, 8](0.0)
                            var do_ = SIMD[DType.float32, 8](0.0)
                            var i = 0
                            while i < GROUP_SIZE:
                                var boff = (g_k + i) >> 1
                                var xe = xe_p.unsafe_load[width=8](xm_half + boff)
                                var xo = xo_p.unsafe_load[width=8](xm_half + boff)
                                var bw = wbp.unsafe_load[width=8](w_b_base + boff)
                                comptime if HAS_BIAS:
                                    de += xe * ((bw & MASK0F).cast[DType.float32]() * sc + bi)
                                    do_ += xo * ((bw >> SH4).cast[DType.float32]() * sc + bi)
                                else:
                                    de += xe * (((bw & MASK0F).cast[DType.float32]() - HALF) * sc)
                                    do_ += xo * (((bw >> SH4).cast[DType.float32]() - HALF) * sc)
                                i += 16
                            acc += (de + do_).reduce_add()
                        var ob = m * no + n
                        comptime if HAS_RES:
                            op[unsafe_offset=ob] = Scalar[OT](acc + Float32(rp[unsafe_offset=ob]))
                        else:
                            op[unsafe_offset=ob] = Scalar[OT](acc)
                else:
                    var w_b_base = n * ki
                    for m in range(mt):
                        var x_base = m * ki
                        var acc = Float32(0.0)
                        for g in range(ng):
                            var g_off = w_g_base + g
                            var sc = Float32(sp[unsafe_offset=g_off])
                            var bi = Float32(bp[unsafe_offset=g_off]) if HAS_BIAS else Float32(0.0)
                            var g_k = g * GROUP_SIZE
                            var dv = SIMD[DType.float32, 8](0.0)
                            var i = 0
                            while i < GROUP_SIZE:
                                var xv = xe_p.unsafe_load[width=8](x_base + g_k + i)
                                var qw = wbp.unsafe_load[width=8](w_b_base + g_k + i).cast[DType.float32]()
                                comptime if HAS_BIAS:
                                    dv += xv * (qw * sc + bi)
                                else:
                                    dv += xv * ((qw - HALF) * sc)
                                i += 8
                            acc += dv.reduce_add()
                        var ob = m * no + n
                        comptime if HAS_RES:
                            op[unsafe_offset=ob] = Scalar[OT](acc + Float32(rp[unsafe_offset=ob]))
                        else:
                            op[unsafe_offset=ob] = Scalar[OT](acc)
                n += 1

        if n_out >= 16 and nw > 1:
            var chunk_rows = max(8, (((n_out // (nw * 8)) + 3) // 4) * 4)
            _dfm_cpu_par_range(par_fn, par_ctx, n_out, chunk_rows, min(nw, max(1, (n_out + chunk_rows - 1) // chunk_rows)), _decode_cb, da_p)
        else:
            _decode_cb(0, Int64(n_out), da_p)
        _ = heap_x^
        return 0
    """
    |> String.trim_trailing()
  end

  defp emit_cpu_quant_quantize(st) do
    dt = Types.mojo_dtype(st.type)
    has_bias = if st.mode == :affine, do: "True", else: "False"
    b_buf = if st.biases_node, do: "b_#{st.biases_node}", else: "b_#{st.scales_node}"
    rows_e = SymDim.to_mojo_int(st.rows)
    k_e = SymDim.to_mojo_int(st.k)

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
    rows_e = SymDim.to_mojo_int(st.rows)
    k_e = SymDim.to_mojo_int(st.k)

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
    m_e = SymDim.to_mojo_int(st.m)
    n_e = SymDim.to_mojo_int(st.n)
    k_e = SymDim.to_mojo_int(st.k)

    """
        # stage #{st.id}: quant_matmul W#{st.bits} g#{st.group_size} #{st.mode}
        if _dfm_cpu_quant_matmul[#{xt}, #{sct}, #{ot}, #{st.bits}, #{st.group_size}, #{has_bias}, #{has_res}](b_#{st.x}, b_#{st.packed}, b_#{st.scales}, #{b_buf}, #{res_buf}, b_#{st.out_node}, #{m_e}, #{n_e}, #{k_e}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx) != 0:
            return -1
    """
    |> String.trim_trailing()
  end

  defp emit_cpu_gather_quant_matmul_helper do
    """
    @always_inline
    def _dfm_cpu_moe_idx_valid[IT: DType](raw: Scalar[IT], limit: Int) -> Int:
        comptime if IT == DType.uint64:
            if limit <= 0 or UInt64(raw) >= UInt64(limit):
                return -1
            return Int(UInt64(raw))
        else:
            var v = Int64(raw)
            if v < Int64(0) or v >= Int64(limit):
                return -1
            return Int(v)

    @always_inline
    def _dfm_cpu_moe_x_row[
        LIT: DType,
        HAS_LHS_IDX: Bool,
        X_DIV_ONE: Bool,
    ](
        lhs_idx_ptr: Pointer[Scalar[LIT], MutAnyOrigin],
        p: Int,
        t_dim: Int,
        m_lhs: Int,
    ) -> Int:
        comptime if HAS_LHS_IDX:
            return _dfm_cpu_moe_idx_valid[LIT](lhs_idx_ptr[unsafe_offset=p], m_lhs)
        elif X_DIV_ONE:
            return p if (p >= 0 and p < m_lhs) else -1
        else:
            var r = p // t_dim
            return r if (r >= 0 and r < m_lhs) else -1

    @always_inline
    def _dfm_cpu_zero_row[OT: DType](out_ptr: Pointer[Scalar[OT], MutAnyOrigin], p: Int, n_out: Int):
        var ob = p * n_out
        var j = 0
        while j + 8 <= n_out:
            out_ptr.unsafe_store[width=8](ob + j, SIMD[OT, 8](0))
            j += 8
        while j < n_out:
            out_ptr[unsafe_offset=ob + j] = Scalar[OT](0)
            j += 1

    @no_inline
    def _dfm_cpu_moe_q16_decode[
        XT: DType,
        ST: DType,
        OT: DType,
        BITS: Int,
        GROUP_SIZE: Int,
        HAS_BIAS: Bool,
    ](
        x_ptr: Pointer[Scalar[XT], MutAnyOrigin],
        wb_ptr: Pointer[UInt8, MutAnyOrigin],
        s_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        b_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        out_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        meta_ptr: Pointer[Int64, MutAnyOrigin],
        nv: Int,
        nu: Int,
        n_out: Int,
        k_in: Int,
        num_groups: Int,
        nw: Int,
        par_fn: Int,
        par_ctx: Int,
    ) -> Bool:
        comptime if CompilationTarget.has_neon():
            comptime if CompilationTarget._has_feature["dotprod"]() and (XT == DType.float16 or XT == DType.bfloat16) and (OT == DType.float16 or OT == DType.bfloat16) and (BITS == 4 or BITS == 8) and GROUP_SIZE >= 32 and (GROUP_SIZE % 32) == 0 and GROUP_SIZE <= 256:
                comptime Q16_MAX = Float32(32639.0)
                comptime Q16_LO = SIMD[DType.int32, 8](-32639)
                comptime Q16_HI = SIMD[DType.int32, 8](32639)
                comptime Q16_HALF = SIMD[DType.int32, 8](128)
                comptime Q16_SH = SIMD[DType.int32, 8](8)
                comptime DR_LIMIT = Float32(64.0) if (XT == DType.float16 or OT == DType.float16) else Float32(256.0)
                comptime NEED_VIS = (BITS == 4 and not HAS_BIAS) or (BITS == 8 and HAS_BIAS)
                var half_k = k_in >> 1
                var x_elems = nu * k_in
                var total_grp = nu * num_groups

                var heap_q = _DfmCpuBuf[Int8](2 * x_elems, False)
                var heap_xs = _DfmCpuBuf[Float32](2 * total_grp, False)
                var heap_vis = _DfmCpuBuf[Int32]()
                if heap_q.addr == 0 or heap_xs.addr == 0:
                    _ = heap_q^
                    _ = heap_xs^
                    _ = heap_vis^
                    return False
                var q_base = heap_q.ptr()
                var xs_base = heap_xs.ptr()
                var vis_ptr = xs_base.unsafe_bitcast[Int32]()
                comptime if NEED_VIS:
                    heap_vis = _DfmCpuBuf[Int32](total_grp, False)
                    if heap_vis.addr == 0:
                        _ = heap_q^
                        _ = heap_xs^
                        _ = heap_vis^
                        return False
                    vis_ptr = heap_vis.ptr()

                var xeh_ptr = q_base
                var xoh_ptr = q_base.unsafe_offset(nu * half_k) if BITS == 4 else q_base
                var xel_ptr = q_base.unsafe_offset(2 * nu * half_k) if BITS == 4 else q_base.unsafe_offset(x_elems)
                var xol_ptr = q_base.unsafe_offset(3 * nu * half_k) if BITS == 4 else q_base.unsafe_offset(x_elems)
                var xsc_ptr = xs_base
                var xsum_ptr = xs_base.unsafe_offset(total_grp)

                # meta_ptr layout: [0..31]=valid_p, [32..63]=valid_e, [64..95]=valid_ux, [96..127]=unique_xr
                for u in range(nu):
                    var xr = Int(meta_ptr[unsafe_offset=96 + u])
                    var x_base = xr * k_in
                    var xm_half = u * half_k
                    var xm_grp = u * num_groups
                    for g in range(num_groups):
                        var g_k = g * GROUP_SIZE
                        var amax_v = SIMD[DType.float32, 8](0.0)
                        var xsum_v = SIMD[DType.float32, 8](0.0)
                        var asum_v = SIMD[DType.float32, 8](0.0)
                        var i = 0
                        while i < GROUP_SIZE:
                            var xv = x_ptr.unsafe_load[width=8](x_base + g_k + i).cast[DType.float32]()
                            xsum_v += xv
                            var axv = abs(xv)
                            asum_v += axv
                            amax_v = max(amax_v, axv)
                            i += 8
                        var amax = amax_v.reduce_max()
                        var x_sum = xsum_v.reduce_add()
                        var sum_abs = asum_v.reduce_add()
                        var sum_other = sum_abs - amax
                        var dr_bad = sum_other > Float32(0.0) and Float32(GROUP_SIZE - 1) * amax > DR_LIMIT * sum_other
                        if not dr_bad and amax > Float32(0.0):
                            var qtr_amax = Float32(0.25) * amax
                            var tiny_thresh = amax * Float32(6.103515625e-5)
                            var small_v = SIMD[DType.float32, 8](0.0)
                            var cnt_v = SIMD[DType.float32, 8](0.0)
                            var tiny_any = False
                            var si = 0
                            while si < GROUP_SIZE:
                                var axv = abs(x_ptr.unsafe_load[width=8](x_base + g_k + si).cast[DType.float32]())
                                var pos = axv.gt(SIMD[DType.float32, 8](0.0))
                                var is_sm = pos & axv.lt(qtr_amax)
                                small_v += is_sm.select(axv, SIMD[DType.float32, 8](0.0))
                                cnt_v += is_sm.select(SIMD[DType.float32, 8](1.0), SIMD[DType.float32, 8](0.0))
                                if (pos & axv.lt(tiny_thresh)).reduce_or():
                                    tiny_any = True
                                si += 8
                            var sum_small = small_v.reduce_add()
                            var cnt_small = cnt_v.reduce_add()
                            if tiny_any or (cnt_small > Float32(0.0) and cnt_small * amax > DR_LIMIT * sum_small):
                                dr_bad = True
                        if (
                            not (x_sum == x_sum)
                            or not (amax == amax)
                            or not (sum_abs == sum_abs)
                            or amax > Float32(32768.0)
                            or (amax > Float32(0.0) and amax < Float32(1.0e-30))
                            or dr_bad
                        ):
                            _ = heap_q^
                            _ = heap_xs^
                            _ = heap_vis^
                            return False
                        var x_sc = amax / Q16_MAX if amax > Float32(0.0) else Float32(0.0)
                        var inv = Q16_MAX / amax if amax > Float32(0.0) else Float32(0.0)
                        xsc_ptr[unsafe_offset=xm_grp + g] = x_sc
                        xsum_ptr[unsafe_offset=xm_grp + g] = x_sum

                        comptime if BITS == 4:
                            var vis_v = SIMD[DType.int32, 8](0)
                            var j = 0
                            while j < GROUP_SIZE:
                                var v0 = x_ptr.unsafe_load[width=8](x_base + g_k + j).cast[DType.float32]()
                                var v1 = x_ptr.unsafe_load[width=8](x_base + g_k + j + 8).cast[DType.float32]()
                                var dd0 = v0.deinterleave()
                                var dd1 = v1.deinterleave()
                                var ve = dd0[0].join(dd1[0]) * inv
                                var vo = dd0[1].join(dd1[1]) * inv
                                var ae = ve.ge(Float32(0.0)).select(SIMD[DType.float32, 8](0.5), SIMD[DType.float32, 8](-0.5))
                                var ao = vo.ge(Float32(0.0)).select(SIMD[DType.float32, 8](0.5), SIMD[DType.float32, 8](-0.5))
                                var vie = min(max((ve + ae).cast[DType.int32](), Q16_LO), Q16_HI)
                                var vio = min(max((vo + ao).cast[DType.int32](), Q16_LO), Q16_HI)
                                comptime if NEED_VIS:
                                    vis_v += vie + vio
                                var he = (vie + Q16_HALF) >> Q16_SH
                                var le = vie - (he << Q16_SH)
                                var ho = (vio + Q16_HALF) >> Q16_SH
                                var lo = vio - (ho << Q16_SH)
                                var boff = (g_k + j) >> 1
                                xeh_ptr.unsafe_store[width=8](xm_half + boff, he.cast[DType.int8]())
                                xel_ptr.unsafe_store[width=8](xm_half + boff, le.cast[DType.int8]())
                                xoh_ptr.unsafe_store[width=8](xm_half + boff, ho.cast[DType.int8]())
                                xol_ptr.unsafe_store[width=8](xm_half + boff, lo.cast[DType.int8]())
                                j += 16
                            comptime if NEED_VIS:
                                vis_ptr[unsafe_offset=xm_grp + g] = vis_v.reduce_add()
                        else:
                            var vis_v = SIMD[DType.int32, 8](0)
                            var j = 0
                            while j < GROUP_SIZE:
                                var vf = x_ptr.unsafe_load[width=8](x_base + g_k + j).cast[DType.float32]() * inv
                                var af = vf.ge(Float32(0.0)).select(SIMD[DType.float32, 8](0.5), SIMD[DType.float32, 8](-0.5))
                                var vi = min(max((vf + af).cast[DType.int32](), Q16_LO), Q16_HI)
                                comptime if NEED_VIS:
                                    vis_v += vi
                                var hi = (vi + Q16_HALF) >> Q16_SH
                                var lo = vi - (hi << Q16_SH)
                                xeh_ptr.unsafe_store[width=8](u * k_in + g_k + j, hi.cast[DType.int8]())
                                xel_ptr.unsafe_store[width=8](u * k_in + g_k + j, lo.cast[DType.int8]())
                                j += 8
                            comptime if NEED_VIS:
                                vis_ptr[unsafe_offset=xm_grp + g] = vis_v.reduce_add()

                var n_blks = (n_out + 15) >> 4
                var total_tasks = nv * n_blks
                var da = stack_allocation[17, Int64]()
                da[unsafe_offset=0] = Int64(Int(xeh_ptr))
                da[unsafe_offset=1] = Int64(Int(xoh_ptr))
                da[unsafe_offset=2] = Int64(Int(xel_ptr))
                da[unsafe_offset=3] = Int64(Int(xol_ptr))
                da[unsafe_offset=4] = Int64(Int(xsc_ptr))
                da[unsafe_offset=5] = Int64(Int(xsum_ptr))
                da[unsafe_offset=6] = Int64(Int(wb_ptr))
                da[unsafe_offset=7] = Int64(Int(s_ptr))
                da[unsafe_offset=8] = Int64(Int(b_ptr))
                da[unsafe_offset=9] = Int64(Int(out_ptr))
                da[unsafe_offset=10] = Int64(Int(meta_ptr))
                da[unsafe_offset=11] = Int64(n_out)
                da[unsafe_offset=12] = Int64(k_in)
                da[unsafe_offset=13] = Int64(num_groups)
                da[unsafe_offset=14] = Int64(n_blks)
                da[unsafe_offset=15] = Int64(Int(vis_ptr))
                da[unsafe_offset=16] = Int64(0)
                var da_p = da.unsafe_origin_cast[MutAnyOrigin]()

                def _moe_q16_dec_cb(ts64: Int64, te64: Int64, ua: Pointer[Int64, MutAnyOrigin]):
                    comptime MASK0F = SIMD[DType.uint8, 16](0x0F)
                    comptime SH4 = SIMD[DType.uint8, 16](4)
                    comptime X80 = SIMD[DType.uint8, 16](0x80)
                    var xeh_p = Pointer[Int8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=0]))
                    var xoh_p = Pointer[Int8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=1]))
                    var xel_p = Pointer[Int8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=2]))
                    var xol_p = Pointer[Int8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=3]))
                    var xsc_p = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=4]))
                    var xs_p = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=5]))
                    var wbp = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=6]))
                    var sp = Pointer[Scalar[ST], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=7]))
                    var bp = Pointer[Scalar[ST], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=8]))
                    var op = Pointer[Scalar[OT], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=9]))
                    var mp = Pointer[Int64, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=10]))
                    var no = Int(ua[unsafe_offset=11])
                    var ki = Int(ua[unsafe_offset=12])
                    var ng = Int(ua[unsafe_offset=13])
                    var nb = Int(ua[unsafe_offset=14])
                    var vis_p = Pointer[Int32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=15]))
                    var hk = ki >> 1
                    var wb_exp_stride = no * (hk if BITS == 4 else ki)
                    var s_exp_stride = no * ng

                    for task in range(Int(ts64), Int(te64)):
                        var vi = task // nb
                        var blk = task - vi * nb
                        var n_start = blk << 4
                        var n_end = min(no, n_start + 16)
                        var p_id = Int(mp[unsafe_offset=vi])
                        var e_id = Int(mp[unsafe_offset=32 + vi])
                        var u_id = Int(mp[unsafe_offset=64 + vi])
                        var wb_e = e_id * wb_exp_stride
                        var s_e = e_id * s_exp_stride
                        var xm_half = u_id * hk
                        var xm_k = u_id * ki
                        var xm_grp = u_id * ng
                        var n = n_start

                        while n + 4 <= n_end:
                            var g0 = s_e + n * ng
                            var g1 = s_e + (n + 1) * ng
                            var g2 = s_e + (n + 2) * ng
                            var g3 = s_e + (n + 3) * ng
                            var acc0 = Float32(0.0)
                            var acc1 = Float32(0.0)
                            var acc2 = Float32(0.0)
                            var acc3 = Float32(0.0)
                            comptime if BITS == 4:
                                var wb0 = wb_e + n * hk
                                var wb1 = wb_e + (n + 1) * hk
                                var wb2 = wb_e + (n + 2) * hk
                                var wb3 = wb_e + (n + 3) * hk
                                for g in range(ng):
                                    var g_boff = g * (GROUP_SIZE >> 1)
                                    var h00 = SIMD[DType.int32, 4](0); var h01 = SIMD[DType.int32, 4](0)
                                    var l00 = SIMD[DType.int32, 4](0); var l01 = SIMD[DType.int32, 4](0)
                                    var h10 = SIMD[DType.int32, 4](0); var h11 = SIMD[DType.int32, 4](0)
                                    var l10 = SIMD[DType.int32, 4](0); var l11 = SIMD[DType.int32, 4](0)
                                    var h20 = SIMD[DType.int32, 4](0); var h21 = SIMD[DType.int32, 4](0)
                                    var l20 = SIMD[DType.int32, 4](0); var l21 = SIMD[DType.int32, 4](0)
                                    var h30 = SIMD[DType.int32, 4](0); var h31 = SIMD[DType.int32, 4](0)
                                    var l30 = SIMD[DType.int32, 4](0); var l31 = SIMD[DType.int32, 4](0)
                                    var i = 0
                                    while i < (GROUP_SIZE >> 1):
                                        var boff = g_boff + i
                                        var xeh = xeh_p.unsafe_load[width=16](xm_half + boff)
                                        var xoh = xoh_p.unsafe_load[width=16](xm_half + boff)
                                        var xel = xel_p.unsafe_load[width=16](xm_half + boff)
                                        var xol = xol_p.unsafe_load[width=16](xm_half + boff)

                                        var b0 = wbp.unsafe_load[width=16](wb0 + boff)
                                        var q0e = (b0 & MASK0F).cast[DType.int8]()
                                        var q0o = (b0 >> SH4).cast[DType.int8]()
                                        h00 = _dfm_arm64_sdot(h00, xeh, q0e); h01 = _dfm_arm64_sdot(h01, xoh, q0o)
                                        l00 = _dfm_arm64_sdot(l00, xel, q0e); l01 = _dfm_arm64_sdot(l01, xol, q0o)

                                        var b1 = wbp.unsafe_load[width=16](wb1 + boff)
                                        var q1e = (b1 & MASK0F).cast[DType.int8]()
                                        var q1o = (b1 >> SH4).cast[DType.int8]()
                                        h10 = _dfm_arm64_sdot(h10, xeh, q1e); h11 = _dfm_arm64_sdot(h11, xoh, q1o)
                                        l10 = _dfm_arm64_sdot(l10, xel, q1e); l11 = _dfm_arm64_sdot(l11, xol, q1o)

                                        var b2 = wbp.unsafe_load[width=16](wb2 + boff)
                                        var q2e = (b2 & MASK0F).cast[DType.int8]()
                                        var q2o = (b2 >> SH4).cast[DType.int8]()
                                        h20 = _dfm_arm64_sdot(h20, xeh, q2e); h21 = _dfm_arm64_sdot(h21, xoh, q2o)
                                        l20 = _dfm_arm64_sdot(l20, xel, q2e); l21 = _dfm_arm64_sdot(l21, xol, q2o)

                                        var b3 = wbp.unsafe_load[width=16](wb3 + boff)
                                        var q3e = (b3 & MASK0F).cast[DType.int8]()
                                        var q3o = (b3 >> SH4).cast[DType.int8]()
                                        h30 = _dfm_arm64_sdot(h30, xeh, q3e); h31 = _dfm_arm64_sdot(h31, xoh, q3o)
                                        l30 = _dfm_arm64_sdot(l30, xel, q3e); l31 = _dfm_arm64_sdot(l31, xol, q3o)
                                        i += 16

                                    var vis = Int32(0)
                                    comptime if NEED_VIS:
                                        vis = vis_p[unsafe_offset=xm_grp + g]
                                    var q0 = _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h00 + h01, l00 + l01, vis)
                                    var q1 = _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h10 + h11, l10 + l11, vis)
                                    var q2 = _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h20 + h21, l20 + l21, vis)
                                    var q3 = _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h30 + h31, l30 + l31, vis)
                                    var x_sc = xsc_p[unsafe_offset=xm_grp + g]
                                    var sc0 = Float32(sp[unsafe_offset=g0 + g])
                                    var sc1 = Float32(sp[unsafe_offset=g1 + g])
                                    var sc2 = Float32(sp[unsafe_offset=g2 + g])
                                    var sc3 = Float32(sp[unsafe_offset=g3 + g])
                                    comptime if HAS_BIAS:
                                        var x_sum = xs_p[unsafe_offset=xm_grp + g]
                                        acc0 += sc0 * (x_sc * q0) + Float32(bp[unsafe_offset=g0 + g]) * x_sum
                                        acc1 += sc1 * (x_sc * q1) + Float32(bp[unsafe_offset=g1 + g]) * x_sum
                                        acc2 += sc2 * (x_sc * q2) + Float32(bp[unsafe_offset=g2 + g]) * x_sum
                                        acc3 += sc3 * (x_sc * q3) + Float32(bp[unsafe_offset=g3 + g]) * x_sum
                                    else:
                                        acc0 += sc0 * (x_sc * q0)
                                        acc1 += sc1 * (x_sc * q1)
                                        acc2 += sc2 * (x_sc * q2)
                                        acc3 += sc3 * (x_sc * q3)
                            else:
                                var wb0 = wb_e + n * ki
                                var wb1 = wb_e + (n + 1) * ki
                                var wb2 = wb_e + (n + 2) * ki
                                var wb3 = wb_e + (n + 3) * ki
                                for g in range(ng):
                                    var g_k = g * GROUP_SIZE
                                    var h00 = SIMD[DType.int32, 4](0); var h01 = SIMD[DType.int32, 4](0)
                                    var l00 = SIMD[DType.int32, 4](0); var l01 = SIMD[DType.int32, 4](0)
                                    var h10 = SIMD[DType.int32, 4](0); var h11 = SIMD[DType.int32, 4](0)
                                    var l10 = SIMD[DType.int32, 4](0); var l11 = SIMD[DType.int32, 4](0)
                                    var h20 = SIMD[DType.int32, 4](0); var h21 = SIMD[DType.int32, 4](0)
                                    var l20 = SIMD[DType.int32, 4](0); var l21 = SIMD[DType.int32, 4](0)
                                    var h30 = SIMD[DType.int32, 4](0); var h31 = SIMD[DType.int32, 4](0)
                                    var l30 = SIMD[DType.int32, 4](0); var l31 = SIMD[DType.int32, 4](0)
                                    var i = 0
                                    while i < GROUP_SIZE:
                                        var xh0 = xeh_p.unsafe_load[width=16](xm_k + g_k + i)
                                        var xh1 = xeh_p.unsafe_load[width=16](xm_k + g_k + i + 16)
                                        var xl0 = xel_p.unsafe_load[width=16](xm_k + g_k + i)
                                        var xl1 = xel_p.unsafe_load[width=16](xm_k + g_k + i + 16)

                                        var q0a = bitcast[DType.int8, 16](wbp.unsafe_load[width=16](wb0 + g_k + i) ^ X80)
                                        var q0b = bitcast[DType.int8, 16](wbp.unsafe_load[width=16](wb0 + g_k + i + 16) ^ X80)
                                        h00 = _dfm_arm64_sdot(h00, xh0, q0a); h01 = _dfm_arm64_sdot(h01, xh1, q0b)
                                        l00 = _dfm_arm64_sdot(l00, xl0, q0a); l01 = _dfm_arm64_sdot(l01, xl1, q0b)

                                        var q1a = bitcast[DType.int8, 16](wbp.unsafe_load[width=16](wb1 + g_k + i) ^ X80)
                                        var q1b = bitcast[DType.int8, 16](wbp.unsafe_load[width=16](wb1 + g_k + i + 16) ^ X80)
                                        h10 = _dfm_arm64_sdot(h10, xh0, q1a); h11 = _dfm_arm64_sdot(h11, xh1, q1b)
                                        l10 = _dfm_arm64_sdot(l10, xl0, q1a); l11 = _dfm_arm64_sdot(l11, xl1, q1b)

                                        var q2a = bitcast[DType.int8, 16](wbp.unsafe_load[width=16](wb2 + g_k + i) ^ X80)
                                        var q2b = bitcast[DType.int8, 16](wbp.unsafe_load[width=16](wb2 + g_k + i + 16) ^ X80)
                                        h20 = _dfm_arm64_sdot(h20, xh0, q2a); h21 = _dfm_arm64_sdot(h21, xh1, q2b)
                                        l20 = _dfm_arm64_sdot(l20, xl0, q2a); l21 = _dfm_arm64_sdot(l21, xl1, q2b)

                                        var q3a = bitcast[DType.int8, 16](wbp.unsafe_load[width=16](wb3 + g_k + i) ^ X80)
                                        var q3b = bitcast[DType.int8, 16](wbp.unsafe_load[width=16](wb3 + g_k + i + 16) ^ X80)
                                        h30 = _dfm_arm64_sdot(h30, xh0, q3a); h31 = _dfm_arm64_sdot(h31, xh1, q3b)
                                        l30 = _dfm_arm64_sdot(l30, xl0, q3a); l31 = _dfm_arm64_sdot(l31, xl1, q3b)
                                        i += 32

                                    var vis = Int32(0)
                                    comptime if NEED_VIS:
                                        vis = vis_p[unsafe_offset=xm_grp + g]
                                    var q0 = _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h00 + h01, l00 + l01, vis)
                                    var q1 = _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h10 + h11, l10 + l11, vis)
                                    var q2 = _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h20 + h21, l20 + l21, vis)
                                    var q3 = _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h30 + h31, l30 + l31, vis)
                                    var x_sc = xsc_p[unsafe_offset=xm_grp + g]
                                    var sc0 = Float32(sp[unsafe_offset=g0 + g])
                                    var sc1 = Float32(sp[unsafe_offset=g1 + g])
                                    var sc2 = Float32(sp[unsafe_offset=g2 + g])
                                    var sc3 = Float32(sp[unsafe_offset=g3 + g])
                                    comptime if HAS_BIAS:
                                        var x_sum = xs_p[unsafe_offset=xm_grp + g]
                                        acc0 += sc0 * (x_sc * q0) + Float32(bp[unsafe_offset=g0 + g]) * x_sum
                                        acc1 += sc1 * (x_sc * q1) + Float32(bp[unsafe_offset=g1 + g]) * x_sum
                                        acc2 += sc2 * (x_sc * q2) + Float32(bp[unsafe_offset=g2 + g]) * x_sum
                                        acc3 += sc3 * (x_sc * q3) + Float32(bp[unsafe_offset=g3 + g]) * x_sum
                                    else:
                                        acc0 += sc0 * (x_sc * q0)
                                        acc1 += sc1 * (x_sc * q1)
                                        acc2 += sc2 * (x_sc * q2)
                                        acc3 += sc3 * (x_sc * q3)
                            var ob = p_id * no + n
                            op[unsafe_offset=ob + 0] = Scalar[OT](acc0)
                            op[unsafe_offset=ob + 1] = Scalar[OT](acc1)
                            op[unsafe_offset=ob + 2] = Scalar[OT](acc2)
                            op[unsafe_offset=ob + 3] = Scalar[OT](acc3)
                            n += 4

                        while n < n_end:
                            var w_g_base = s_e + n * ng
                            var acc = Float32(0.0)
                            comptime if BITS == 4:
                                var w_b_base = wb_e + n * hk
                                for g in range(ng):
                                    var g_boff = g * (GROUP_SIZE >> 1)
                                    var h0 = SIMD[DType.int32, 4](0); var h1 = SIMD[DType.int32, 4](0)
                                    var l0 = SIMD[DType.int32, 4](0); var l1 = SIMD[DType.int32, 4](0)
                                    var i = 0
                                    while i < (GROUP_SIZE >> 1):
                                        var boff = g_boff + i
                                        var b = wbp.unsafe_load[width=16](w_b_base + boff)
                                        var qe = (b & MASK0F).cast[DType.int8]()
                                        var qo = (b >> SH4).cast[DType.int8]()
                                        h0 = _dfm_arm64_sdot(h0, xeh_p.unsafe_load[width=16](xm_half + boff), qe)
                                        h1 = _dfm_arm64_sdot(h1, xoh_p.unsafe_load[width=16](xm_half + boff), qo)
                                        l0 = _dfm_arm64_sdot(l0, xel_p.unsafe_load[width=16](xm_half + boff), qe)
                                        l1 = _dfm_arm64_sdot(l1, xol_p.unsafe_load[width=16](xm_half + boff), qo)
                                        i += 16
                                    var vis = Int32(0)
                                    comptime if NEED_VIS:
                                        vis = vis_p[unsafe_offset=xm_grp + g]
                                    var qv = _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h0 + h1, l0 + l1, vis)
                                    var x_sc = xsc_p[unsafe_offset=xm_grp + g]
                                    var sc = Float32(sp[unsafe_offset=w_g_base + g])
                                    comptime if HAS_BIAS:
                                        acc += sc * (x_sc * qv) + Float32(bp[unsafe_offset=w_g_base + g]) * xs_p[unsafe_offset=xm_grp + g]
                                    else:
                                        acc += sc * (x_sc * qv)
                            else:
                                var w_b_base = wb_e + n * ki
                                for g in range(ng):
                                    var g_k = g * GROUP_SIZE
                                    var h0 = SIMD[DType.int32, 4](0); var h1 = SIMD[DType.int32, 4](0)
                                    var l0 = SIMD[DType.int32, 4](0); var l1 = SIMD[DType.int32, 4](0)
                                    var i = 0
                                    while i < GROUP_SIZE:
                                        var qa = bitcast[DType.int8, 16](wbp.unsafe_load[width=16](w_b_base + g_k + i) ^ X80)
                                        var qb = bitcast[DType.int8, 16](wbp.unsafe_load[width=16](w_b_base + g_k + i + 16) ^ X80)
                                        h0 = _dfm_arm64_sdot(h0, xeh_p.unsafe_load[width=16](xm_k + g_k + i), qa)
                                        h1 = _dfm_arm64_sdot(h1, xeh_p.unsafe_load[width=16](xm_k + g_k + i + 16), qb)
                                        l0 = _dfm_arm64_sdot(l0, xel_p.unsafe_load[width=16](xm_k + g_k + i), qa)
                                        l1 = _dfm_arm64_sdot(l1, xel_p.unsafe_load[width=16](xm_k + g_k + i + 16), qb)
                                        i += 32
                                    var vis = Int32(0)
                                    comptime if NEED_VIS:
                                        vis = vis_p[unsafe_offset=xm_grp + g]
                                    var qv = _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h0 + h1, l0 + l1, vis)
                                    var x_sc = xsc_p[unsafe_offset=xm_grp + g]
                                    var sc = Float32(sp[unsafe_offset=w_g_base + g])
                                    comptime if HAS_BIAS:
                                        acc += sc * (x_sc * qv) + Float32(bp[unsafe_offset=w_g_base + g]) * xs_p[unsafe_offset=xm_grp + g]
                                    else:
                                        acc += sc * (x_sc * qv)
                            op[unsafe_offset=p_id * no + n] = Scalar[OT](acc)
                            n += 1

                if total_tasks >= 2 and nw > 1:
                    var chunk = max(1, total_tasks // (nw * 4))
                    _dfm_cpu_par_range(par_fn, par_ctx, total_tasks, chunk, min(nw, max(1, (total_tasks + chunk - 1) // chunk)), _moe_q16_dec_cb, da_p)
                else:
                    _moe_q16_dec_cb(0, Int64(total_tasks), da_p)

                _ = heap_q^
                _ = heap_xs^
                _ = heap_vis^
                return True
            else:
                return False
        elif CompilationTarget.is_x86() and CompilationTarget.has_avx2():
            comptime if (XT == DType.float16 or XT == DType.bfloat16) and (OT == DType.float16 or OT == DType.bfloat16) and (BITS == 4 or BITS == 8) and (GROUP_SIZE == 32 or GROUP_SIZE == 64 or GROUP_SIZE == 128 or GROUP_SIZE == 256):
                comptime HAS_VNNI_512 = CompilationTarget.has_avx512f() and CompilationTarget._has_feature["avx512vnni"]()
                comptime HAS_VNNI_256 = CompilationTarget._has_feature["avxvnni"]() or (
                    CompilationTarget._has_feature["avx512vnni"]()
                    and CompilationTarget._has_feature["avx512vl"]()
                )
                comptime HAS_VNNI = HAS_VNNI_512 or HAS_VNNI_256
                comptime USE_VNNI_512 = HAS_VNNI_512 and (
                    (BITS == 8 and GROUP_SIZE >= 64)
                    or (BITS == 4 and GROUP_SIZE >= 128)
                )
                comptime USE_W8_I16_AVX2 = (BITS == 8) and (not HAS_VNNI)
                comptime Q16_MAX = Float32(32639.0)
                comptime Q16_LO = SIMD[DType.int32, 8](-32639)
                comptime Q16_HI = SIMD[DType.int32, 8](32639)
                comptime Q16_HALF = SIMD[DType.int32, 8](128)
                comptime Q16_SH = SIMD[DType.int32, 8](8)
                comptime DR_LIMIT = Float32(64.0) if (XT == DType.float16 or OT == DType.float16) else Float32(256.0)
                comptime NEED_VIS = not HAS_BIAS
                var half_k = k_in >> 1
                var x_elems = nu * k_in
                var total_grp = nu * num_groups

                var heap_q = _DfmCpuBuf[Int8](2 * x_elems, False)
                var heap_xs = _DfmCpuBuf[Float32](2 * total_grp, False)
                var heap_vis = _DfmCpuBuf[Int32]()
                if heap_q.addr == 0 or heap_xs.addr == 0:
                    _ = heap_q^
                    _ = heap_xs^
                    _ = heap_vis^
                    return False
                var q_base = heap_q.ptr()
                var xs_base = heap_xs.ptr()
                var vis_ptr = xs_base.unsafe_bitcast[Int32]()
                comptime if NEED_VIS:
                    heap_vis = _DfmCpuBuf[Int32](total_grp, False)
                    if heap_vis.addr == 0:
                        _ = heap_q^
                        _ = heap_xs^
                        _ = heap_vis^
                        return False
                    vis_ptr = heap_vis.ptr()

                var xeh_ptr = q_base
                var xoh_ptr = q_base.unsafe_offset(nu * half_k) if BITS == 4 else q_base
                var xel_ptr = q_base.unsafe_offset(2 * nu * half_k) if BITS == 4 else q_base.unsafe_offset(x_elems)
                var xol_ptr = q_base.unsafe_offset(3 * nu * half_k) if BITS == 4 else q_base.unsafe_offset(x_elems)
                var x16_ptr = q_base.unsafe_bitcast[Int16]()
                var xsc_ptr = xs_base
                var xsum_ptr = xs_base.unsafe_offset(total_grp)

                # meta_ptr layout: [0..31]=valid_p, [32..63]=valid_e, [64..95]=valid_ux, [96..127]=unique_xr
                for u in range(nu):
                    var xr = Int(meta_ptr[unsafe_offset=96 + u])
                    var x_base = xr * k_in
                    var xm_half = u * half_k
                    var xm_grp = u * num_groups
                    for g in range(num_groups):
                        var g_k = g * GROUP_SIZE
                        var amax_v = SIMD[DType.float32, 8](0.0)
                        var xsum_v = SIMD[DType.float32, 8](0.0)
                        var asum_v = SIMD[DType.float32, 8](0.0)
                        var i = 0
                        while i < GROUP_SIZE:
                            var xv = x_ptr.unsafe_load[width=8](x_base + g_k + i).cast[DType.float32]()
                            xsum_v += xv
                            var axv = abs(xv)
                            asum_v += axv
                            amax_v = max(amax_v, axv)
                            i += 8
                        var amax = amax_v.reduce_max()
                        var x_sum = xsum_v.reduce_add()
                        var sum_abs = asum_v.reduce_add()
                        var sum_other = sum_abs - amax
                        var dr_bad = sum_other > Float32(0.0) and Float32(GROUP_SIZE - 1) * amax > DR_LIMIT * sum_other
                        if not dr_bad and amax > Float32(0.0):
                            var qtr_amax = Float32(0.25) * amax
                            var tiny_thresh = amax * Float32(6.103515625e-5)
                            var small_v = SIMD[DType.float32, 8](0.0)
                            var cnt_v = SIMD[DType.float32, 8](0.0)
                            var tiny_any = False
                            var si = 0
                            while si < GROUP_SIZE:
                                var axv = abs(x_ptr.unsafe_load[width=8](x_base + g_k + si).cast[DType.float32]())
                                var pos = axv.gt(SIMD[DType.float32, 8](0.0))
                                var is_sm = pos & axv.lt(qtr_amax)
                                small_v += is_sm.select(axv, SIMD[DType.float32, 8](0.0))
                                cnt_v += is_sm.select(SIMD[DType.float32, 8](1.0), SIMD[DType.float32, 8](0.0))
                                if (pos & axv.lt(tiny_thresh)).reduce_or():
                                    tiny_any = True
                                si += 8
                            var sum_small = small_v.reduce_add()
                            var cnt_small = cnt_v.reduce_add()
                            if tiny_any or (cnt_small > Float32(0.0) and cnt_small * amax > DR_LIMIT * sum_small):
                                dr_bad = True
                        if (
                            not (x_sum == x_sum)
                            or not (amax == amax)
                            or not (sum_abs == sum_abs)
                            or amax > Float32(32768.0)
                            or (amax > Float32(0.0) and amax < Float32(1.0e-30))
                            or dr_bad
                        ):
                            _ = heap_q^
                            _ = heap_xs^
                            _ = heap_vis^
                            return False
                        var x_sc = amax / Q16_MAX if amax > Float32(0.0) else Float32(0.0)
                        var inv = Q16_MAX / amax if amax > Float32(0.0) else Float32(0.0)
                        xsc_ptr[unsafe_offset=xm_grp + g] = x_sc
                        xsum_ptr[unsafe_offset=xm_grp + g] = x_sum

                        comptime if BITS == 4:
                            var vis_v = SIMD[DType.int32, 8](0)
                            var j = 0
                            while j < GROUP_SIZE:
                                var v0 = x_ptr.unsafe_load[width=8](x_base + g_k + j).cast[DType.float32]()
                                var v1 = x_ptr.unsafe_load[width=8](x_base + g_k + j + 8).cast[DType.float32]()
                                var dd0 = v0.deinterleave()
                                var dd1 = v1.deinterleave()
                                var ve = dd0[0].join(dd1[0]) * inv
                                var vo = dd0[1].join(dd1[1]) * inv
                                var ae = ve.ge(Float32(0.0)).select(SIMD[DType.float32, 8](0.5), SIMD[DType.float32, 8](-0.5))
                                var ao = vo.ge(Float32(0.0)).select(SIMD[DType.float32, 8](0.5), SIMD[DType.float32, 8](-0.5))
                                var vie = min(max((ve + ae).cast[DType.int32](), Q16_LO), Q16_HI)
                                var vio = min(max((vo + ao).cast[DType.int32](), Q16_LO), Q16_HI)
                                comptime if NEED_VIS:
                                    vis_v += vie + vio
                                var he = (vie + Q16_HALF) >> Q16_SH
                                var le = vie - (he << Q16_SH)
                                var ho = (vio + Q16_HALF) >> Q16_SH
                                var lo = vio - (ho << Q16_SH)
                                var boff = (g_k + j) >> 1
                                xeh_ptr.unsafe_store[width=8](xm_half + boff, he.cast[DType.int8]())
                                xel_ptr.unsafe_store[width=8](xm_half + boff, le.cast[DType.int8]())
                                xoh_ptr.unsafe_store[width=8](xm_half + boff, ho.cast[DType.int8]())
                                xol_ptr.unsafe_store[width=8](xm_half + boff, lo.cast[DType.int8]())
                                j += 16
                            comptime if NEED_VIS:
                                vis_ptr[unsafe_offset=xm_grp + g] = vis_v.reduce_add()
                        elif USE_W8_I16_AVX2:
                            var vis_v = SIMD[DType.int32, 8](0)
                            var j = 0
                            while j < GROUP_SIZE:
                                var vf = x_ptr.unsafe_load[width=8](x_base + g_k + j).cast[DType.float32]() * inv
                                var af = vf.ge(Float32(0.0)).select(SIMD[DType.float32, 8](0.5), SIMD[DType.float32, 8](-0.5))
                                var vi = min(max((vf + af).cast[DType.int32](), Q16_LO), Q16_HI)
                                comptime if NEED_VIS:
                                    vis_v += vi
                                x16_ptr.unsafe_store[width=8](u * k_in + g_k + j, vi.cast[DType.int16]())
                                j += 8
                            comptime if NEED_VIS:
                                vis_ptr[unsafe_offset=xm_grp + g] = vis_v.reduce_add()
                        else:
                            var vis_v = SIMD[DType.int32, 8](0)
                            var j = 0
                            while j < GROUP_SIZE:
                                var vf = x_ptr.unsafe_load[width=8](x_base + g_k + j).cast[DType.float32]() * inv
                                var af = vf.ge(Float32(0.0)).select(SIMD[DType.float32, 8](0.5), SIMD[DType.float32, 8](-0.5))
                                var vi = min(max((vf + af).cast[DType.int32](), Q16_LO), Q16_HI)
                                comptime if NEED_VIS:
                                    vis_v += vi
                                var hi = (vi + Q16_HALF) >> Q16_SH
                                var lo = vi - (hi << Q16_SH)
                                xeh_ptr.unsafe_store[width=8](u * k_in + g_k + j, hi.cast[DType.int8]())
                                xel_ptr.unsafe_store[width=8](u * k_in + g_k + j, lo.cast[DType.int8]())
                                j += 8
                            comptime if NEED_VIS:
                                vis_ptr[unsafe_offset=xm_grp + g] = vis_v.reduce_add()

                var n_blks = (n_out + 15) >> 4
                var total_tasks = nv * n_blks
                var da = stack_allocation[17, Int64]()
                da[unsafe_offset=0] = Int64(Int(xeh_ptr))
                da[unsafe_offset=1] = Int64(Int(xoh_ptr))
                da[unsafe_offset=2] = Int64(Int(xel_ptr))
                da[unsafe_offset=3] = Int64(Int(xol_ptr))
                da[unsafe_offset=4] = Int64(Int(xsc_ptr))
                da[unsafe_offset=5] = Int64(Int(xsum_ptr))
                da[unsafe_offset=6] = Int64(Int(wb_ptr))
                da[unsafe_offset=7] = Int64(Int(s_ptr))
                da[unsafe_offset=8] = Int64(Int(b_ptr))
                da[unsafe_offset=9] = Int64(Int(out_ptr))
                da[unsafe_offset=10] = Int64(Int(meta_ptr))
                da[unsafe_offset=11] = Int64(n_out)
                da[unsafe_offset=12] = Int64(k_in)
                da[unsafe_offset=13] = Int64(num_groups)
                da[unsafe_offset=14] = Int64(n_blks)
                da[unsafe_offset=15] = Int64(Int(vis_ptr))
                da[unsafe_offset=16] = Int64(0)
                var da_p = da.unsafe_origin_cast[MutAnyOrigin]()

                def _moe_q16_x86_dec_cb(ts64: Int64, te64: Int64, ua: Pointer[Int64, MutAnyOrigin]):
                    comptime MASK0F_16 = SIMD[DType.uint8, 16](0x0F)
                    comptime SH4_16 = SIMD[DType.uint8, 16](4)
                    comptime MASK0F_32 = SIMD[DType.uint8, 32](0x0F)
                    comptime SH4_32 = SIMD[DType.uint8, 32](4)
                    comptime MASK0F_64 = SIMD[DType.uint8, 64](0x0F)
                    comptime SH4_64 = SIMD[DType.uint8, 64](4)
                    comptime Z8 = SIMD[DType.int32, 8](0)
                    comptime Z16 = SIMD[DType.int32, 16](0)
                    comptime SH8 = SIMD[DType.int32, 8](8)
                    comptime SH8_16 = SIMD[DType.int32, 16](8)
                    comptime ONES16 = SIMD[DType.int16, 16](1)
                    var xeh_p = Pointer[Int8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=0]))
                    var xoh_p = Pointer[Int8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=1]))
                    var xel_p = Pointer[Int8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=2]))
                    var xol_p = Pointer[Int8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=3]))
                    var x16_p = xeh_p.unsafe_bitcast[Int16]()
                    var xsc_p = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=4]))
                    var xs_p = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=5]))
                    var wbp = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=6]))
                    var sp = Pointer[Scalar[ST], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=7]))
                    var bp = Pointer[Scalar[ST], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=8]))
                    var op = Pointer[Scalar[OT], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=9]))
                    var mp = Pointer[Int64, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=10]))
                    var no = Int(ua[unsafe_offset=11])
                    var ki = Int(ua[unsafe_offset=12])
                    var ng = Int(ua[unsafe_offset=13])
                    var nb = Int(ua[unsafe_offset=14])
                    var vis_p = Pointer[Int32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=15]))
                    var hk = ki >> 1
                    var wb_exp_stride = no * (hk if BITS == 4 else ki)
                    var s_exp_stride = no * ng

                    for task in range(Int(ts64), Int(te64)):
                        var vi = task // nb
                        var blk = task - vi * nb
                        var n_start = blk << 4
                        var n_end = min(no, n_start + 16)
                        var p_id = Int(mp[unsafe_offset=vi])
                        var e_id = Int(mp[unsafe_offset=32 + vi])
                        var u_id = Int(mp[unsafe_offset=64 + vi])
                        var wb_e = e_id * wb_exp_stride
                        var s_e = e_id * s_exp_stride
                        var xm_half = u_id * hk
                        var xm_k = u_id * ki
                        var xm_grp = u_id * ng
                        var n = n_start

                        while n + 4 <= n_end:
                            var g0 = s_e + n * ng
                            var g1 = s_e + (n + 1) * ng
                            var g2 = s_e + (n + 2) * ng
                            var g3 = s_e + (n + 3) * ng
                            var acc_v = SIMD[DType.float32, 4](0.0)
                            comptime if BITS == 4:
                                var wb0 = wb_e + n * hk
                                var wb1 = wb_e + (n + 1) * hk
                                var wb2 = wb_e + (n + 2) * hk
                                var wb3 = wb_e + (n + 3) * hk
                                for g in range(ng):
                                    var g_boff = g * (GROUP_SIZE >> 1)
                                    var vis = Int32(0)
                                    comptime if NEED_VIS:
                                        vis = vis_p[unsafe_offset=xm_grp + g]
                                    var qv: SIMD[DType.float32, 4]
                                    comptime if GROUP_SIZE == 32:
                                        var xh32 = xeh_p.unsafe_load[width=16](xm_half + g_boff).join(xoh_p.unsafe_load[width=16](xm_half + g_boff))
                                        var xl32 = xel_p.unsafe_load[width=16](xm_half + g_boff).join(xol_p.unsafe_load[width=16](xm_half + g_boff))
                                        var b0 = wbp.unsafe_load[width=16](wb0 + g_boff)
                                        var b1 = wbp.unsafe_load[width=16](wb1 + g_boff)
                                        var b2 = wbp.unsafe_load[width=16](wb2 + g_boff)
                                        var b3 = wbp.unsafe_load[width=16](wb3 + g_boff)
                                        var q0 = (b0 & MASK0F_16).join(b0 >> SH4_16)
                                        var q1 = (b1 & MASK0F_16).join(b1 >> SH4_16)
                                        var q2 = (b2 & MASK0F_16).join(b2 >> SH4_16)
                                        var q3 = (b3 & MASK0F_16).join(b3 >> SH4_16)
                                        var a0: SIMD[DType.int32, 8]
                                        var a1: SIMD[DType.int32, 8]
                                        var a2: SIMD[DType.int32, 8]
                                        var a3: SIMD[DType.int32, 8]
                                        comptime if HAS_VNNI:
                                            a0 = _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(Z8, q0, xh32) << SH8, q0, xl32)
                                            a1 = _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(Z8, q1, xh32) << SH8, q1, xl32)
                                            a2 = _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(Z8, q2, xh32) << SH8, q2, xl32)
                                            a3 = _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(Z8, q3, xh32) << SH8, q3, xl32)
                                        else:
                                            a0 = (_dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(q0, xh32), ONES16) << SH8) + _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(q0, xl32), ONES16)
                                            a1 = (_dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(q1, xh32), ONES16) << SH8) + _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(q1, xl32), ONES16)
                                            a2 = (_dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(q2, xh32), ONES16) << SH8) + _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(q2, xl32), ONES16)
                                            a3 = (_dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(q3, xh32), ONES16) << SH8) + _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(q3, xl32), ONES16)
                                        qv = _dfm_x86_hsum4_i32_to_f32[BITS, HAS_BIAS](a0, a1, a2, a3, vis)
                                    elif USE_VNNI_512:
                                        var h0 = Z16; var l0 = Z16
                                        var h1 = Z16; var l1 = Z16
                                        var h2 = Z16; var l2 = Z16
                                        var h3 = Z16; var l3 = Z16
                                        var i = 0
                                        while i < (GROUP_SIZE >> 1):
                                            var boff = g_boff + i
                                            var xeh = xeh_p.unsafe_load[width=64](xm_half + boff)
                                            var xoh = xoh_p.unsafe_load[width=64](xm_half + boff)
                                            var xel = xel_p.unsafe_load[width=64](xm_half + boff)
                                            var xol = xol_p.unsafe_load[width=64](xm_half + boff)
                                            var b0 = wbp.unsafe_load[width=64](wb0 + boff)
                                            var q0e = b0 & MASK0F_64; var q0o = b0 >> SH4_64
                                            h0 = _dfm_x86_vpdpbusd_512(_dfm_x86_vpdpbusd_512(h0, q0e, xeh), q0o, xoh)
                                            l0 = _dfm_x86_vpdpbusd_512(_dfm_x86_vpdpbusd_512(l0, q0e, xel), q0o, xol)
                                            var b1 = wbp.unsafe_load[width=64](wb1 + boff)
                                            var q1e = b1 & MASK0F_64; var q1o = b1 >> SH4_64
                                            h1 = _dfm_x86_vpdpbusd_512(_dfm_x86_vpdpbusd_512(h1, q1e, xeh), q1o, xoh)
                                            l1 = _dfm_x86_vpdpbusd_512(_dfm_x86_vpdpbusd_512(l1, q1e, xel), q1o, xol)
                                            var b2 = wbp.unsafe_load[width=64](wb2 + boff)
                                            var q2e = b2 & MASK0F_64; var q2o = b2 >> SH4_64
                                            h2 = _dfm_x86_vpdpbusd_512(_dfm_x86_vpdpbusd_512(h2, q2e, xeh), q2o, xoh)
                                            l2 = _dfm_x86_vpdpbusd_512(_dfm_x86_vpdpbusd_512(l2, q2e, xel), q2o, xol)
                                            var b3 = wbp.unsafe_load[width=64](wb3 + boff)
                                            var q3e = b3 & MASK0F_64; var q3o = b3 >> SH4_64
                                            h3 = _dfm_x86_vpdpbusd_512(_dfm_x86_vpdpbusd_512(h3, q3e, xeh), q3o, xoh)
                                            l3 = _dfm_x86_vpdpbusd_512(_dfm_x86_vpdpbusd_512(l3, q3e, xel), q3o, xol)
                                            i += 64
                                        qv = _dfm_x86_hsum4_i32_512_to_f32[BITS, HAS_BIAS](
                                            (h0 << SH8_16) + l0, (h1 << SH8_16) + l1, (h2 << SH8_16) + l2, (h3 << SH8_16) + l3, vis
                                        )
                                    else:
                                        var a0 = Z8; var a1 = Z8; var a2 = Z8; var a3 = Z8
                                        var i = 0
                                        while i < (GROUP_SIZE >> 1):
                                            var boff = g_boff + i
                                            var xeh = xeh_p.unsafe_load[width=32](xm_half + boff)
                                            var xoh = xoh_p.unsafe_load[width=32](xm_half + boff)
                                            var xel = xel_p.unsafe_load[width=32](xm_half + boff)
                                            var xol = xol_p.unsafe_load[width=32](xm_half + boff)
                                            comptime if HAS_VNNI:
                                                var b0 = wbp.unsafe_load[width=32](wb0 + boff)
                                                var q0e = b0 & MASK0F_32; var q0o = b0 >> SH4_32
                                                var t0 = _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(Z8, q0e, xeh), q0o, xoh) << SH8
                                                a0 += _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(t0, q0e, xel), q0o, xol)
                                                var b1 = wbp.unsafe_load[width=32](wb1 + boff)
                                                var q1e = b1 & MASK0F_32; var q1o = b1 >> SH4_32
                                                var t1 = _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(Z8, q1e, xeh), q1o, xoh) << SH8
                                                a1 += _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(t1, q1e, xel), q1o, xol)
                                                var b2 = wbp.unsafe_load[width=32](wb2 + boff)
                                                var q2e = b2 & MASK0F_32; var q2o = b2 >> SH4_32
                                                var t2 = _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(Z8, q2e, xeh), q2o, xoh) << SH8
                                                a2 += _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(t2, q2e, xel), q2o, xol)
                                                var b3 = wbp.unsafe_load[width=32](wb3 + boff)
                                                var q3e = b3 & MASK0F_32; var q3o = b3 >> SH4_32
                                                var t3 = _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(Z8, q3e, xeh), q3o, xoh) << SH8
                                                a3 += _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(t3, q3e, xel), q3o, xol)
                                            else:
                                                var b0 = wbp.unsafe_load[width=32](wb0 + boff)
                                                var q0e = b0 & MASK0F_32; var q0o = b0 >> SH4_32
                                                var ph0 = _dfm_x86_pmaddubsw_256(q0e, xeh) + _dfm_x86_pmaddubsw_256(q0o, xoh)
                                                var pl0 = _dfm_x86_pmaddubsw_256(q0e, xel) + _dfm_x86_pmaddubsw_256(q0o, xol)
                                                a0 += (_dfm_x86_pmaddwd_256(ph0, ONES16) << SH8) + _dfm_x86_pmaddwd_256(pl0, ONES16)
                                                var b1 = wbp.unsafe_load[width=32](wb1 + boff)
                                                var q1e = b1 & MASK0F_32; var q1o = b1 >> SH4_32
                                                var ph1 = _dfm_x86_pmaddubsw_256(q1e, xeh) + _dfm_x86_pmaddubsw_256(q1o, xoh)
                                                var pl1 = _dfm_x86_pmaddubsw_256(q1e, xel) + _dfm_x86_pmaddubsw_256(q1o, xol)
                                                a1 += (_dfm_x86_pmaddwd_256(ph1, ONES16) << SH8) + _dfm_x86_pmaddwd_256(pl1, ONES16)
                                                var b2 = wbp.unsafe_load[width=32](wb2 + boff)
                                                var q2e = b2 & MASK0F_32; var q2o = b2 >> SH4_32
                                                var ph2 = _dfm_x86_pmaddubsw_256(q2e, xeh) + _dfm_x86_pmaddubsw_256(q2o, xoh)
                                                var pl2 = _dfm_x86_pmaddubsw_256(q2e, xel) + _dfm_x86_pmaddubsw_256(q2o, xol)
                                                a2 += (_dfm_x86_pmaddwd_256(ph2, ONES16) << SH8) + _dfm_x86_pmaddwd_256(pl2, ONES16)
                                                var b3 = wbp.unsafe_load[width=32](wb3 + boff)
                                                var q3e = b3 & MASK0F_32; var q3o = b3 >> SH4_32
                                                var ph3 = _dfm_x86_pmaddubsw_256(q3e, xeh) + _dfm_x86_pmaddubsw_256(q3o, xoh)
                                                var pl3 = _dfm_x86_pmaddubsw_256(q3e, xel) + _dfm_x86_pmaddubsw_256(q3o, xol)
                                                a3 += (_dfm_x86_pmaddwd_256(ph3, ONES16) << SH8) + _dfm_x86_pmaddwd_256(pl3, ONES16)
                                            i += 32
                                        qv = _dfm_x86_hsum4_i32_to_f32[BITS, HAS_BIAS](a0, a1, a2, a3, vis)
                                    var x_sc = SIMD[DType.float32, 4](xsc_p[unsafe_offset=xm_grp + g])
                                    var scv = SIMD[DType.float32, 4](
                                        Float32(sp[unsafe_offset=g0 + g]),
                                        Float32(sp[unsafe_offset=g1 + g]),
                                        Float32(sp[unsafe_offset=g2 + g]),
                                        Float32(sp[unsafe_offset=g3 + g]),
                                    )
                                    comptime if HAS_BIAS:
                                        var x_sum = SIMD[DType.float32, 4](xs_p[unsafe_offset=xm_grp + g])
                                        var biv = SIMD[DType.float32, 4](
                                            Float32(bp[unsafe_offset=g0 + g]),
                                            Float32(bp[unsafe_offset=g1 + g]),
                                            Float32(bp[unsafe_offset=g2 + g]),
                                            Float32(bp[unsafe_offset=g3 + g]),
                                        )
                                        acc_v += scv * (x_sc * qv) + biv * x_sum
                                    else:
                                        acc_v += scv * (x_sc * qv)
                            else:
                                var wb0 = wb_e + n * ki
                                var wb1 = wb_e + (n + 1) * ki
                                var wb2 = wb_e + (n + 2) * ki
                                var wb3 = wb_e + (n + 3) * ki
                                for g in range(ng):
                                    var g_k = g * GROUP_SIZE
                                    var vis = Int32(0)
                                    comptime if NEED_VIS:
                                        vis = vis_p[unsafe_offset=xm_grp + g]
                                    var qv: SIMD[DType.float32, 4]
                                    comptime if USE_W8_I16_AVX2:
                                        var a0 = Z8; var a1 = Z8; var a2 = Z8; var a3 = Z8
                                        var i = 0
                                        while i < GROUP_SIZE:
                                            var xv = x16_p.unsafe_load[width=16](xm_k + g_k + i)
                                            a0 += _dfm_x86_pmaddwd_256(wbp.unsafe_load[width=16](wb0 + g_k + i).cast[DType.int16](), xv)
                                            a1 += _dfm_x86_pmaddwd_256(wbp.unsafe_load[width=16](wb1 + g_k + i).cast[DType.int16](), xv)
                                            a2 += _dfm_x86_pmaddwd_256(wbp.unsafe_load[width=16](wb2 + g_k + i).cast[DType.int16](), xv)
                                            a3 += _dfm_x86_pmaddwd_256(wbp.unsafe_load[width=16](wb3 + g_k + i).cast[DType.int16](), xv)
                                            i += 16
                                        qv = _dfm_x86_hsum4_i32_to_f32[BITS, HAS_BIAS](a0, a1, a2, a3, vis)
                                    elif USE_VNNI_512:
                                        var h0 = Z16; var l0 = Z16
                                        var h1 = Z16; var l1 = Z16
                                        var h2 = Z16; var l2 = Z16
                                        var h3 = Z16; var l3 = Z16
                                        var i = 0
                                        while i < GROUP_SIZE:
                                            var xh = xeh_p.unsafe_load[width=64](xm_k + g_k + i)
                                            var xl = xel_p.unsafe_load[width=64](xm_k + g_k + i)
                                            var q0 = wbp.unsafe_load[width=64](wb0 + g_k + i)
                                            h0 = _dfm_x86_vpdpbusd_512(h0, q0, xh); l0 = _dfm_x86_vpdpbusd_512(l0, q0, xl)
                                            var q1 = wbp.unsafe_load[width=64](wb1 + g_k + i)
                                            h1 = _dfm_x86_vpdpbusd_512(h1, q1, xh); l1 = _dfm_x86_vpdpbusd_512(l1, q1, xl)
                                            var q2 = wbp.unsafe_load[width=64](wb2 + g_k + i)
                                            h2 = _dfm_x86_vpdpbusd_512(h2, q2, xh); l2 = _dfm_x86_vpdpbusd_512(l2, q2, xl)
                                            var q3 = wbp.unsafe_load[width=64](wb3 + g_k + i)
                                            h3 = _dfm_x86_vpdpbusd_512(h3, q3, xh); l3 = _dfm_x86_vpdpbusd_512(l3, q3, xl)
                                            i += 64
                                        qv = _dfm_x86_hsum4_i32_512_to_f32[BITS, HAS_BIAS](
                                            (h0 << SH8_16) + l0, (h1 << SH8_16) + l1, (h2 << SH8_16) + l2, (h3 << SH8_16) + l3, vis
                                        )
                                    else:
                                        var h0 = Z8; var l0 = Z8
                                        var h1 = Z8; var l1 = Z8
                                        var h2 = Z8; var l2 = Z8
                                        var h3 = Z8; var l3 = Z8
                                        var i = 0
                                        while i < GROUP_SIZE:
                                            var xh = xeh_p.unsafe_load[width=32](xm_k + g_k + i)
                                            var xl = xel_p.unsafe_load[width=32](xm_k + g_k + i)
                                            var q0 = wbp.unsafe_load[width=32](wb0 + g_k + i)
                                            h0 = _dfm_x86_vpdpbusd_256(h0, q0, xh); l0 = _dfm_x86_vpdpbusd_256(l0, q0, xl)
                                            var q1 = wbp.unsafe_load[width=32](wb1 + g_k + i)
                                            h1 = _dfm_x86_vpdpbusd_256(h1, q1, xh); l1 = _dfm_x86_vpdpbusd_256(l1, q1, xl)
                                            var q2 = wbp.unsafe_load[width=32](wb2 + g_k + i)
                                            h2 = _dfm_x86_vpdpbusd_256(h2, q2, xh); l2 = _dfm_x86_vpdpbusd_256(l2, q2, xl)
                                            var q3 = wbp.unsafe_load[width=32](wb3 + g_k + i)
                                            h3 = _dfm_x86_vpdpbusd_256(h3, q3, xh); l3 = _dfm_x86_vpdpbusd_256(l3, q3, xl)
                                            i += 32
                                        qv = _dfm_x86_hsum4_i32_to_f32[BITS, HAS_BIAS](
                                            (h0 << SH8) + l0, (h1 << SH8) + l1, (h2 << SH8) + l2, (h3 << SH8) + l3, vis
                                        )
                                    var x_sc = SIMD[DType.float32, 4](xsc_p[unsafe_offset=xm_grp + g])
                                    var scv = SIMD[DType.float32, 4](
                                        Float32(sp[unsafe_offset=g0 + g]),
                                        Float32(sp[unsafe_offset=g1 + g]),
                                        Float32(sp[unsafe_offset=g2 + g]),
                                        Float32(sp[unsafe_offset=g3 + g]),
                                    )
                                    comptime if HAS_BIAS:
                                        var x_sum = SIMD[DType.float32, 4](xs_p[unsafe_offset=xm_grp + g])
                                        var biv = SIMD[DType.float32, 4](
                                            Float32(bp[unsafe_offset=g0 + g]),
                                            Float32(bp[unsafe_offset=g1 + g]),
                                            Float32(bp[unsafe_offset=g2 + g]),
                                            Float32(bp[unsafe_offset=g3 + g]),
                                        )
                                        acc_v += scv * (x_sc * qv) + biv * x_sum
                                    else:
                                        acc_v += scv * (x_sc * qv)
                            op.unsafe_store[width=4](p_id * no + n, acc_v.cast[OT]())
                            n += 4

                        while n < n_end:
                            var w_g_base = s_e + n * ng
                            var acc = Float32(0.0)
                            comptime if BITS == 4:
                                var w_b_base = wb_e + n * hk
                                for g in range(ng):
                                    var g_boff = g * (GROUP_SIZE >> 1)
                                    var vis = Int32(0)
                                    comptime if NEED_VIS:
                                        vis = vis_p[unsafe_offset=xm_grp + g]
                                    var qv: Float32
                                    comptime if GROUP_SIZE == 32:
                                        var xh32 = xeh_p.unsafe_load[width=16](xm_half + g_boff).join(xoh_p.unsafe_load[width=16](xm_half + g_boff))
                                        var xl32 = xel_p.unsafe_load[width=16](xm_half + g_boff).join(xol_p.unsafe_load[width=16](xm_half + g_boff))
                                        var b = wbp.unsafe_load[width=16](w_b_base + g_boff)
                                        var q = (b & MASK0F_16).join(b >> SH4_16)
                                        var a: SIMD[DType.int32, 8]
                                        comptime if HAS_VNNI:
                                            a = _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(Z8, q, xh32) << SH8, q, xl32)
                                        else:
                                            a = (_dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(q, xh32), ONES16) << SH8) + _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(q, xl32), ONES16)
                                        qv = _dfm_x86_hsum1_i32_to_f32[BITS, HAS_BIAS](a, vis)
                                    elif USE_VNNI_512:
                                        var h = Z16; var l = Z16
                                        var i = 0
                                        while i < (GROUP_SIZE >> 1):
                                            var boff = g_boff + i
                                            var b = wbp.unsafe_load[width=64](w_b_base + boff)
                                            var qe = b & MASK0F_64; var qo = b >> SH4_64
                                            h = _dfm_x86_vpdpbusd_512(_dfm_x86_vpdpbusd_512(h, qe, xeh_p.unsafe_load[width=64](xm_half + boff)), qo, xoh_p.unsafe_load[width=64](xm_half + boff))
                                            l = _dfm_x86_vpdpbusd_512(_dfm_x86_vpdpbusd_512(l, qe, xel_p.unsafe_load[width=64](xm_half + boff)), qo, xol_p.unsafe_load[width=64](xm_half + boff))
                                            i += 64
                                        var a16 = (h << SH8_16) + l
                                        qv = _dfm_x86_hsum1_i32_to_f32[BITS, HAS_BIAS](a16.slice[8, offset=0]() + a16.slice[8, offset=8](), vis)
                                    else:
                                        var a = Z8
                                        var i = 0
                                        while i < (GROUP_SIZE >> 1):
                                            var boff = g_boff + i
                                            var xeh = xeh_p.unsafe_load[width=32](xm_half + boff)
                                            var xoh = xoh_p.unsafe_load[width=32](xm_half + boff)
                                            var xel = xel_p.unsafe_load[width=32](xm_half + boff)
                                            var xol = xol_p.unsafe_load[width=32](xm_half + boff)
                                            var b = wbp.unsafe_load[width=32](w_b_base + boff)
                                            var qe = b & MASK0F_32; var qo = b >> SH4_32
                                            comptime if HAS_VNNI:
                                                var t = _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(Z8, qe, xeh), qo, xoh) << SH8
                                                a += _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(t, qe, xel), qo, xol)
                                            else:
                                                var ph = _dfm_x86_pmaddubsw_256(qe, xeh) + _dfm_x86_pmaddubsw_256(qo, xoh)
                                                var pl = _dfm_x86_pmaddubsw_256(qe, xel) + _dfm_x86_pmaddubsw_256(qo, xol)
                                                a += (_dfm_x86_pmaddwd_256(ph, ONES16) << SH8) + _dfm_x86_pmaddwd_256(pl, ONES16)
                                            i += 32
                                        qv = _dfm_x86_hsum1_i32_to_f32[BITS, HAS_BIAS](a, vis)
                                    var x_sc = xsc_p[unsafe_offset=xm_grp + g]
                                    var sc = Float32(sp[unsafe_offset=w_g_base + g])
                                    comptime if HAS_BIAS:
                                        acc += sc * (x_sc * qv) + Float32(bp[unsafe_offset=w_g_base + g]) * xs_p[unsafe_offset=xm_grp + g]
                                    else:
                                        acc += sc * (x_sc * qv)
                            else:
                                var w_b_base = wb_e + n * ki
                                for g in range(ng):
                                    var g_k = g * GROUP_SIZE
                                    var vis = Int32(0)
                                    comptime if NEED_VIS:
                                        vis = vis_p[unsafe_offset=xm_grp + g]
                                    var qv: Float32
                                    comptime if USE_W8_I16_AVX2:
                                        var a = Z8
                                        var i = 0
                                        while i < GROUP_SIZE:
                                            a += _dfm_x86_pmaddwd_256(
                                                wbp.unsafe_load[width=16](w_b_base + g_k + i).cast[DType.int16](),
                                                x16_p.unsafe_load[width=16](xm_k + g_k + i),
                                            )
                                            i += 16
                                        qv = _dfm_x86_hsum1_i32_to_f32[BITS, HAS_BIAS](a, vis)
                                    elif USE_VNNI_512:
                                        var h = Z16; var l = Z16
                                        var i = 0
                                        while i < GROUP_SIZE:
                                            var q = wbp.unsafe_load[width=64](w_b_base + g_k + i)
                                            h = _dfm_x86_vpdpbusd_512(h, q, xeh_p.unsafe_load[width=64](xm_k + g_k + i))
                                            l = _dfm_x86_vpdpbusd_512(l, q, xel_p.unsafe_load[width=64](xm_k + g_k + i))
                                            i += 64
                                        var a16 = (h << SH8_16) + l
                                        qv = _dfm_x86_hsum1_i32_to_f32[BITS, HAS_BIAS](a16.slice[8, offset=0]() + a16.slice[8, offset=8](), vis)
                                    else:
                                        var h = Z8; var l = Z8
                                        var i = 0
                                        while i < GROUP_SIZE:
                                            var q = wbp.unsafe_load[width=32](w_b_base + g_k + i)
                                            h = _dfm_x86_vpdpbusd_256(h, q, xeh_p.unsafe_load[width=32](xm_k + g_k + i))
                                            l = _dfm_x86_vpdpbusd_256(l, q, xel_p.unsafe_load[width=32](xm_k + g_k + i))
                                            i += 32
                                        qv = _dfm_x86_hsum1_i32_to_f32[BITS, HAS_BIAS]((h << SH8) + l, vis)
                                    var x_sc = xsc_p[unsafe_offset=xm_grp + g]
                                    var sc = Float32(sp[unsafe_offset=w_g_base + g])
                                    comptime if HAS_BIAS:
                                        acc += sc * (x_sc * qv) + Float32(bp[unsafe_offset=w_g_base + g]) * xs_p[unsafe_offset=xm_grp + g]
                                    else:
                                        acc += sc * (x_sc * qv)
                            op[unsafe_offset=p_id * no + n] = Scalar[OT](acc)
                            n += 1

                if total_tasks >= 2 and nw > 1:
                    var chunk = max(1, total_tasks // (nw * 4))
                    _dfm_cpu_par_range(par_fn, par_ctx, total_tasks, chunk, min(nw, max(1, (total_tasks + chunk - 1) // chunk)), _moe_q16_x86_dec_cb, da_p)
                else:
                    _moe_q16_x86_dec_cb(0, Int64(total_tasks), da_p)

                _ = heap_q^
                _ = heap_xs^
                _ = heap_vis^
                return True
            else:
                return False
        else:
            return False

    @no_inline
    def _dfm_cpu_moe_fp32_decode[
        XT: DType,
        ST: DType,
        OT: DType,
        BITS: Int,
        GROUP_SIZE: Int,
        HAS_BIAS: Bool,
    ](
        x_ptr: Pointer[Scalar[XT], MutAnyOrigin],
        wb_ptr: Pointer[UInt8, MutAnyOrigin],
        s_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        b_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        out_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        meta_ptr: Pointer[Int64, MutAnyOrigin],
        nv: Int,
        nu: Int,
        n_out: Int,
        k_in: Int,
        num_groups: Int,
        nw: Int,
        par_fn: Int,
        par_ctx: Int,
    ) -> c_int:
        var half_k = k_in >> 1
        var x_elems = nu * k_in
        var heap_x = _DfmCpuBuf[Float32](x_elems, False)
        if heap_x.addr == 0:
            _ = heap_x^
            return -1
        var x0_ptr = heap_x.ptr()
        var x1_ptr = x0_ptr.unsafe_offset(nu * half_k)

        for u in range(nu):
            var xr = Int(meta_ptr[unsafe_offset=96 + u])
            var x_base = xr * k_in
            var xm_half = u * half_k
            for g in range(num_groups):
                var g_k = g * GROUP_SIZE
                comptime if BITS == 4:
                    var i = 0
                    while i < GROUP_SIZE:
                        var v0 = x_ptr.unsafe_load[width=8](x_base + g_k + i).cast[DType.float32]()
                        var v1 = x_ptr.unsafe_load[width=8](x_base + g_k + i + 8).cast[DType.float32]()
                        var dd0 = v0.deinterleave()
                        var dd1 = v1.deinterleave()
                        var boff = (g_k + i) >> 1
                        x0_ptr.unsafe_store[width=8](xm_half + boff, dd0[0].join(dd1[0]))
                        x1_ptr.unsafe_store[width=8](xm_half + boff, dd0[1].join(dd1[1]))
                        i += 16
                else:
                    var i = 0
                    while i < GROUP_SIZE:
                        var xv = x_ptr.unsafe_load[width=8](x_base + g_k + i).cast[DType.float32]()
                        x0_ptr.unsafe_store[width=8](u * k_in + g_k + i, xv)
                        i += 8

        var n_blks = (n_out + 15) >> 4
        var total_tasks = nv * n_blks
        var da = stack_allocation[12, Int64]()
        da[unsafe_offset=0] = Int64(Int(x0_ptr))
        da[unsafe_offset=1] = Int64(Int(x1_ptr))
        da[unsafe_offset=2] = Int64(Int(wb_ptr))
        da[unsafe_offset=3] = Int64(Int(s_ptr))
        da[unsafe_offset=4] = Int64(Int(b_ptr))
        da[unsafe_offset=5] = Int64(Int(out_ptr))
        da[unsafe_offset=6] = Int64(Int(meta_ptr))
        da[unsafe_offset=7] = Int64(n_out)
        da[unsafe_offset=8] = Int64(k_in)
        da[unsafe_offset=9] = Int64(num_groups)
        da[unsafe_offset=10] = Int64(n_blks)
        da[unsafe_offset=11] = Int64(0)
        var da_p = da.unsafe_origin_cast[MutAnyOrigin]()

        def _moe_fp32_dec_cb(ts64: Int64, te64: Int64, ua: Pointer[Int64, MutAnyOrigin]):
            comptime HALF = Float32(1 << (BITS - 1))
            comptime MASK0F = SIMD[DType.uint8, 8](0x0F)
            comptime SH4 = SIMD[DType.uint8, 8](4)
            var xe_p = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=0]))
            var xo_p = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=1]))
            var wbp = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=2]))
            var sp = Pointer[Scalar[ST], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=3]))
            var bp = Pointer[Scalar[ST], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=4]))
            var op = Pointer[Scalar[OT], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=5]))
            var mp = Pointer[Int64, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=6]))
            var no = Int(ua[unsafe_offset=7])
            var ki = Int(ua[unsafe_offset=8])
            var ng = Int(ua[unsafe_offset=9])
            var nb = Int(ua[unsafe_offset=10])
            var hk = ki >> 1
            var wb_exp_stride = no * (hk if BITS == 4 else ki)
            var s_exp_stride = no * ng

            for task in range(Int(ts64), Int(te64)):
                var vi = task // nb
                var blk = task - vi * nb
                var n_start = blk << 4
                var n_end = min(no, n_start + 16)
                var p_id = Int(mp[unsafe_offset=vi])
                var e_id = Int(mp[unsafe_offset=32 + vi])
                var u_id = Int(mp[unsafe_offset=64 + vi])
                var wb_e = e_id * wb_exp_stride
                var s_e = e_id * s_exp_stride
                var xm_half = u_id * hk
                var xm_k = u_id * ki
                var n = n_start

                while n + 4 <= n_end:
                    var g0 = s_e + n * ng
                    var g1 = s_e + (n + 1) * ng
                    var g2 = s_e + (n + 2) * ng
                    var g3 = s_e + (n + 3) * ng
                    var acc0 = Float32(0.0)
                    var acc1 = Float32(0.0)
                    var acc2 = Float32(0.0)
                    var acc3 = Float32(0.0)
                    comptime if BITS == 4:
                        var wb0 = wb_e + n * hk
                        var wb1 = wb_e + (n + 1) * hk
                        var wb2 = wb_e + (n + 2) * hk
                        var wb3 = wb_e + (n + 3) * hk
                        for g in range(ng):
                            var g_k = g * GROUP_SIZE
                            var sc0 = Float32(sp[unsafe_offset=g0 + g])
                            var sc1 = Float32(sp[unsafe_offset=g1 + g])
                            var sc2 = Float32(sp[unsafe_offset=g2 + g])
                            var sc3 = Float32(sp[unsafe_offset=g3 + g])
                            var bi0 = Float32(bp[unsafe_offset=g0 + g]) if HAS_BIAS else Float32(0.0)
                            var bi1 = Float32(bp[unsafe_offset=g1 + g]) if HAS_BIAS else Float32(0.0)
                            var bi2 = Float32(bp[unsafe_offset=g2 + g]) if HAS_BIAS else Float32(0.0)
                            var bi3 = Float32(bp[unsafe_offset=g3 + g]) if HAS_BIAS else Float32(0.0)
                            var d0e = SIMD[DType.float32, 8](0.0); var d0o = SIMD[DType.float32, 8](0.0)
                            var d1e = SIMD[DType.float32, 8](0.0); var d1o = SIMD[DType.float32, 8](0.0)
                            var d2e = SIMD[DType.float32, 8](0.0); var d2o = SIMD[DType.float32, 8](0.0)
                            var d3e = SIMD[DType.float32, 8](0.0); var d3o = SIMD[DType.float32, 8](0.0)
                            var i = 0
                            while i < GROUP_SIZE:
                                var boff = (g_k + i) >> 1
                                var xe = xe_p.unsafe_load[width=8](xm_half + boff)
                                var xo = xo_p.unsafe_load[width=8](xm_half + boff)
                                var b0 = wbp.unsafe_load[width=8](wb0 + boff)
                                var b1 = wbp.unsafe_load[width=8](wb1 + boff)
                                var b2 = wbp.unsafe_load[width=8](wb2 + boff)
                                var b3 = wbp.unsafe_load[width=8](wb3 + boff)
                                comptime if HAS_BIAS:
                                    d0e += xe * ((b0 & MASK0F).cast[DType.float32]() * sc0 + bi0)
                                    d0o += xo * ((b0 >> SH4).cast[DType.float32]() * sc0 + bi0)
                                    d1e += xe * ((b1 & MASK0F).cast[DType.float32]() * sc1 + bi1)
                                    d1o += xo * ((b1 >> SH4).cast[DType.float32]() * sc1 + bi1)
                                    d2e += xe * ((b2 & MASK0F).cast[DType.float32]() * sc2 + bi2)
                                    d2o += xo * ((b2 >> SH4).cast[DType.float32]() * sc2 + bi2)
                                    d3e += xe * ((b3 & MASK0F).cast[DType.float32]() * sc3 + bi3)
                                    d3o += xo * ((b3 >> SH4).cast[DType.float32]() * sc3 + bi3)
                                else:
                                    d0e += xe * (((b0 & MASK0F).cast[DType.float32]() - HALF) * sc0)
                                    d0o += xo * (((b0 >> SH4).cast[DType.float32]() - HALF) * sc0)
                                    d1e += xe * (((b1 & MASK0F).cast[DType.float32]() - HALF) * sc1)
                                    d1o += xo * (((b1 >> SH4).cast[DType.float32]() - HALF) * sc1)
                                    d2e += xe * (((b2 & MASK0F).cast[DType.float32]() - HALF) * sc2)
                                    d2o += xo * (((b2 >> SH4).cast[DType.float32]() - HALF) * sc2)
                                    d3e += xe * (((b3 & MASK0F).cast[DType.float32]() - HALF) * sc3)
                                    d3o += xo * (((b3 >> SH4).cast[DType.float32]() - HALF) * sc3)
                                i += 16
                            acc0 += (d0e + d0o).reduce_add()
                            acc1 += (d1e + d1o).reduce_add()
                            acc2 += (d2e + d2o).reduce_add()
                            acc3 += (d3e + d3o).reduce_add()
                    else:
                        var wb0 = wb_e + n * ki
                        var wb1 = wb_e + (n + 1) * ki
                        var wb2 = wb_e + (n + 2) * ki
                        var wb3 = wb_e + (n + 3) * ki
                        for g in range(ng):
                            var g_k = g * GROUP_SIZE
                            var sc0 = Float32(sp[unsafe_offset=g0 + g])
                            var sc1 = Float32(sp[unsafe_offset=g1 + g])
                            var sc2 = Float32(sp[unsafe_offset=g2 + g])
                            var sc3 = Float32(sp[unsafe_offset=g3 + g])
                            var bi0 = Float32(bp[unsafe_offset=g0 + g]) if HAS_BIAS else Float32(0.0)
                            var bi1 = Float32(bp[unsafe_offset=g1 + g]) if HAS_BIAS else Float32(0.0)
                            var bi2 = Float32(bp[unsafe_offset=g2 + g]) if HAS_BIAS else Float32(0.0)
                            var bi3 = Float32(bp[unsafe_offset=g3 + g]) if HAS_BIAS else Float32(0.0)
                            var d0v = SIMD[DType.float32, 8](0.0)
                            var d1v = SIMD[DType.float32, 8](0.0)
                            var d2v = SIMD[DType.float32, 8](0.0)
                            var d3v = SIMD[DType.float32, 8](0.0)
                            var i = 0
                            while i < GROUP_SIZE:
                                var xv = xe_p.unsafe_load[width=8](xm_k + g_k + i)
                                var q0 = wbp.unsafe_load[width=8](wb0 + g_k + i).cast[DType.float32]()
                                var q1 = wbp.unsafe_load[width=8](wb1 + g_k + i).cast[DType.float32]()
                                var q2 = wbp.unsafe_load[width=8](wb2 + g_k + i).cast[DType.float32]()
                                var q3 = wbp.unsafe_load[width=8](wb3 + g_k + i).cast[DType.float32]()
                                comptime if HAS_BIAS:
                                    d0v += xv * (q0 * sc0 + bi0)
                                    d1v += xv * (q1 * sc1 + bi1)
                                    d2v += xv * (q2 * sc2 + bi2)
                                    d3v += xv * (q3 * sc3 + bi3)
                                else:
                                    d0v += xv * ((q0 - HALF) * sc0)
                                    d1v += xv * ((q1 - HALF) * sc1)
                                    d2v += xv * ((q2 - HALF) * sc2)
                                    d3v += xv * ((q3 - HALF) * sc3)
                                i += 8
                            acc0 += d0v.reduce_add()
                            acc1 += d1v.reduce_add()
                            acc2 += d2v.reduce_add()
                            acc3 += d3v.reduce_add()
                    var ob = p_id * no + n
                    op[unsafe_offset=ob + 0] = Scalar[OT](acc0)
                    op[unsafe_offset=ob + 1] = Scalar[OT](acc1)
                    op[unsafe_offset=ob + 2] = Scalar[OT](acc2)
                    op[unsafe_offset=ob + 3] = Scalar[OT](acc3)
                    n += 4

                while n < n_end:
                    var w_g_base = s_e + n * ng
                    var acc = Float32(0.0)
                    comptime if BITS == 4:
                        var w_b_base = wb_e + n * hk
                        for g in range(ng):
                            var g_k = g * GROUP_SIZE
                            var sc = Float32(sp[unsafe_offset=w_g_base + g])
                            var bi = Float32(bp[unsafe_offset=w_g_base + g]) if HAS_BIAS else Float32(0.0)
                            var de = SIMD[DType.float32, 8](0.0)
                            var do_ = SIMD[DType.float32, 8](0.0)
                            var i = 0
                            while i < GROUP_SIZE:
                                var boff = (g_k + i) >> 1
                                var xe = xe_p.unsafe_load[width=8](xm_half + boff)
                                var xo = xo_p.unsafe_load[width=8](xm_half + boff)
                                var bw = wbp.unsafe_load[width=8](w_b_base + boff)
                                comptime if HAS_BIAS:
                                    de += xe * ((bw & MASK0F).cast[DType.float32]() * sc + bi)
                                    do_ += xo * ((bw >> SH4).cast[DType.float32]() * sc + bi)
                                else:
                                    de += xe * (((bw & MASK0F).cast[DType.float32]() - HALF) * sc)
                                    do_ += xo * (((bw >> SH4).cast[DType.float32]() - HALF) * sc)
                                i += 16
                            acc += (de + do_).reduce_add()
                    else:
                        var w_b_base = wb_e + n * ki
                        for g in range(ng):
                            var g_k = g * GROUP_SIZE
                            var sc = Float32(sp[unsafe_offset=w_g_base + g])
                            var bi = Float32(bp[unsafe_offset=w_g_base + g]) if HAS_BIAS else Float32(0.0)
                            var dv = SIMD[DType.float32, 8](0.0)
                            var i = 0
                            while i < GROUP_SIZE:
                                var xv = xe_p.unsafe_load[width=8](xm_k + g_k + i)
                                var qw = wbp.unsafe_load[width=8](w_b_base + g_k + i).cast[DType.float32]()
                                comptime if HAS_BIAS:
                                    dv += xv * (qw * sc + bi)
                                else:
                                    dv += xv * ((qw - HALF) * sc)
                                i += 8
                            acc += dv.reduce_add()
                    op[unsafe_offset=p_id * no + n] = Scalar[OT](acc)
                    n += 1

        if total_tasks >= 2 and nw > 1:
            var chunk = max(1, total_tasks // (nw * 4))
            _dfm_cpu_par_range(par_fn, par_ctx, total_tasks, chunk, min(nw, max(1, (total_tasks + chunk - 1) // chunk)), _moe_fp32_dec_cb, da_p)
        else:
            _moe_fp32_dec_cb(0, Int64(total_tasks), da_p)

        _ = heap_x^
        return 0

    @no_inline
    def _dfm_cpu_gather_quant_matmul[
        XT: DType,
        ST: DType,
        OT: DType,
        RIT: DType,
        LIT: DType,
        BITS: Int,
        GROUP_SIZE: Int,
        HAS_BIAS: Bool,
        HAS_LHS_IDX: Bool,
        X_DIV_ONE: Bool,
    ](
        x_ptr: Pointer[Scalar[XT], MutAnyOrigin],
        packed_ptr: Pointer[UInt32, MutAnyOrigin],
        s_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        b_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        rhs_idx_ptr: Pointer[Scalar[RIT], MutAnyOrigin],
        lhs_idx_ptr: Pointer[Scalar[LIT], MutAnyOrigin],
        out_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        pairs: Int,
        e_total: Int,
        n_out: Int,
        k_in: Int,
        m_lhs: Int,
        t_dim: Int,
        max_nw: Int,
        par_fn: Int,
        par_ctx: Int,
    ) -> c_int:
        if pairs <= 0 or n_out <= 0:
            return 0
        if e_total <= 0 or k_in <= 0 or m_lhs <= 0 or ((not HAS_LHS_IDX) and (not X_DIV_ONE) and t_dim <= 0):
            for p in range(pairs):
                _dfm_cpu_zero_row[OT](out_ptr, p, n_out)
            return 0

        var num_groups = k_in // GROUP_SIZE
        var k_words = k_in // (32 // BITS)
        var wb_ptr = packed_ptr.unsafe_bitcast[UInt8]()
        var nw = max(1, max_nw)

        # Decode / small-batch fast path (pairs <= 32): single-barrier parallel decode with X deduplication
        if pairs <= 32:
            var meta_buf = _DfmCpuBuf[Int64](128, False)
            if meta_buf.addr == 0:
                _ = meta_buf^
                return -1
            var mp = meta_buf.ptr()
            var nv = 0
            var nu = 0
            var max_per_e = 0
            for p in range(pairs):
                var e_idx = _dfm_cpu_moe_idx_valid[RIT](rhs_idx_ptr[unsafe_offset=p], e_total)
                var x_row = _dfm_cpu_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, p, t_dim, m_lhs)
                if e_idx < 0 or x_row < 0:
                    _dfm_cpu_zero_row[OT](out_ptr, p, n_out)
                else:
                    var u_idx = -1
                    for u in range(nu):
                        if Int(mp[unsafe_offset=96 + u]) == x_row:
                            u_idx = u
                            break
                    if u_idx < 0:
                        u_idx = nu
                        mp[unsafe_offset=96 + nu] = Int64(x_row)
                        nu += 1
                    mp[unsafe_offset=nv] = Int64(p)
                    mp[unsafe_offset=32 + nv] = Int64(e_idx)
                    mp[unsafe_offset=64 + nv] = Int64(u_idx)
                    nv += 1
                    var same_c = 0
                    for j in range(nv):
                        if Int(mp[unsafe_offset=32 + j]) == e_idx:
                            same_c += 1
                    if same_c > max_per_e:
                        max_per_e = same_c

            if nv == 0:
                _ = meta_buf^
                return 0

            if max_per_e < 4 or n_out < 4:
                var handled_q16 = False
                comptime if CompilationTarget.has_neon():
                    comptime if CompilationTarget._has_feature["dotprod"]() and (XT == DType.float16 or XT == DType.bfloat16) and (OT == DType.float16 or OT == DType.bfloat16) and (BITS == 4 or BITS == 8) and GROUP_SIZE >= 32 and (GROUP_SIZE % 32) == 0 and GROUP_SIZE <= 256:
                        handled_q16 = _dfm_cpu_moe_q16_decode[XT, ST, OT, BITS, GROUP_SIZE, HAS_BIAS](
                            x_ptr, wb_ptr, s_ptr, b_ptr, out_ptr, mp, nv, nu, n_out, k_in, num_groups, nw, par_fn, par_ctx
                        )
                elif CompilationTarget.is_x86() and CompilationTarget.has_avx2():
                    comptime if (XT == DType.float16 or XT == DType.bfloat16) and (OT == DType.float16 or OT == DType.bfloat16) and (BITS == 4 or BITS == 8) and (GROUP_SIZE == 32 or GROUP_SIZE == 64 or GROUP_SIZE == 128 or GROUP_SIZE == 256):
                        handled_q16 = _dfm_cpu_moe_q16_decode[XT, ST, OT, BITS, GROUP_SIZE, HAS_BIAS](
                            x_ptr, wb_ptr, s_ptr, b_ptr, out_ptr, mp, nv, nu, n_out, k_in, num_groups, nw, par_fn, par_ctx
                        )
                if handled_q16:
                    _ = meta_buf^
                    return 0
                var rc = _dfm_cpu_moe_fp32_decode[XT, ST, OT, BITS, GROUP_SIZE, HAS_BIAS](
                    x_ptr, wb_ptr, s_ptr, b_ptr, out_ptr, mp, nv, nu, n_out, k_in, num_groups, nw, par_fn, par_ctx
                )
                _ = meta_buf^
                return rc
            _ = meta_buf^

        # Prefill / grouped path: group pairs by expert, reuse quantized _dfm_cpu_quant_matmul
        var off_buf = _DfmCpuBuf[Int32](e_total + 2, True)
        var cur_buf = _DfmCpuBuf[Int32](e_total + 1, False)
        var sp_buf = _DfmCpuBuf[Int32](pairs, False)
        var sx_buf = _DfmCpuBuf[Int64](pairs, False)
        var act_buf = _DfmCpuBuf[Int32](e_total, False)
        if off_buf.addr == 0 or cur_buf.addr == 0 or sp_buf.addr == 0 or sx_buf.addr == 0 or act_buf.addr == 0:
            _ = off_buf^
            _ = cur_buf^
            _ = sp_buf^
            _ = sx_buf^
            _ = act_buf^
            return -1

        var off_p = off_buf.ptr()
        var cur_p = cur_buf.ptr()
        var sp_p = sp_buf.ptr()
        var sx_p = sx_buf.ptr()
        var act_p = act_buf.ptr()
        var err_p = off_p.unsafe_offset(e_total + 1)
        err_p[unsafe_offset=0] = Int32(0)

        var valid_cnt = 0
        for p in range(pairs):
            var e_idx = _dfm_cpu_moe_idx_valid[RIT](rhs_idx_ptr[unsafe_offset=p], e_total)
            var x_row = _dfm_cpu_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, p, t_dim, m_lhs)
            if e_idx < 0 or x_row < 0:
                _dfm_cpu_zero_row[OT](out_ptr, p, n_out)
            else:
                off_p[unsafe_offset=e_idx] = off_p[unsafe_offset=e_idx] + Int32(1)
                valid_cnt += 1

        if valid_cnt == 0:
            _ = off_buf^
            _ = cur_buf^
            _ = sp_buf^
            _ = sx_buf^
            _ = act_buf^
            return 0

        var acc = Int32(0)
        var num_active = 0
        for e in range(e_total):
            var c = off_p[unsafe_offset=e]
            off_p[unsafe_offset=e] = acc
            cur_p[unsafe_offset=e] = acc
            if c > Int32(0):
                act_p[unsafe_offset=num_active] = Int32(e)
                num_active += 1
            acc += c
        off_p[unsafe_offset=e_total] = acc

        for p in range(pairs):
            var e_idx = _dfm_cpu_moe_idx_valid[RIT](rhs_idx_ptr[unsafe_offset=p], e_total)
            var x_row = _dfm_cpu_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, p, t_dim, m_lhs)
            if e_idx >= 0 and x_row >= 0:
                var pos = Int(cur_p[unsafe_offset=e_idx])
                cur_p[unsafe_offset=e_idx] = Int32(pos + 1)
                sp_p[unsafe_offset=pos] = Int32(p)
                sx_p[unsafe_offset=pos] = Int64(x_row)

        var xg_buf = _DfmCpuBuf[Scalar[XT]](valid_cnt * k_in, False)
        var yg_buf = _DfmCpuBuf[Scalar[OT]](valid_cnt * n_out, False)
        if xg_buf.addr == 0 or yg_buf.addr == 0:
            _ = xg_buf^
            _ = yg_buf^
            _ = off_buf^
            _ = cur_buf^
            _ = sp_buf^
            _ = sx_buf^
            _ = act_buf^
            return -1

        var xg_p = xg_buf.ptr()
        var yg_p = yg_buf.ptr()
        var p_exp_stride = n_out * k_words
        var s_exp_stride = n_out * num_groups

        if num_active >= nw and nw > 1:
            var pa = stack_allocation[16, Int64]()
            pa[unsafe_offset=0] = Int64(Int(x_ptr))
            pa[unsafe_offset=1] = Int64(Int(packed_ptr))
            pa[unsafe_offset=2] = Int64(Int(s_ptr))
            pa[unsafe_offset=3] = Int64(Int(b_ptr))
            pa[unsafe_offset=4] = Int64(Int(out_ptr))
            pa[unsafe_offset=5] = Int64(Int(off_p))
            pa[unsafe_offset=6] = Int64(Int(sp_p))
            pa[unsafe_offset=7] = Int64(Int(sx_p))
            pa[unsafe_offset=8] = Int64(Int(act_p))
            pa[unsafe_offset=9] = Int64(Int(xg_p))
            pa[unsafe_offset=10] = Int64(Int(yg_p))
            pa[unsafe_offset=11] = Int64(Int(err_p))
            pa[unsafe_offset=12] = Int64(n_out)
            pa[unsafe_offset=13] = Int64(k_in)
            pa[unsafe_offset=14] = Int64(p_exp_stride)
            pa[unsafe_offset=15] = Int64(s_exp_stride)
            var pa_p = pa.unsafe_origin_cast[MutAnyOrigin]()

            def _moe_exp_cb(as64: Int64, ae64: Int64, ua: Pointer[Int64, MutAnyOrigin]):
                var xp = Pointer[Scalar[XT], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=0]))
                var pp = Pointer[UInt32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=1]))
                var sp = Pointer[Scalar[ST], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=2]))
                var bp = Pointer[Scalar[ST], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=3]))
                var op = Pointer[Scalar[OT], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=4]))
                var ofp = Pointer[Int32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=5]))
                var spp = Pointer[Int32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=6]))
                var sxp = Pointer[Int64, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=7]))
                var acp = Pointer[Int32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=8]))
                var xgp = Pointer[Scalar[XT], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=9]))
                var ygp = Pointer[Scalar[OT], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=10]))
                var erp = Pointer[Int32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=11]))
                var no = Int(ua[unsafe_offset=12])
                var ki = Int(ua[unsafe_offset=13])
                var pes = Int(ua[unsafe_offset=14])
                var ses = Int(ua[unsafe_offset=15])

                for ai in range(Int(as64), Int(ae64)):
                    var e_id = Int(acp[unsafe_offset=ai])
                    var start = Int(ofp[unsafe_offset=e_id])
                    var end = Int(ofp[unsafe_offset=e_id + 1])
                    var cnt = end - start
                    var xe = xgp.unsafe_offset(start * ki)
                    var ye = ygp.unsafe_offset(start * no)
                    for r in range(cnt):
                        var src_off = Int(sxp[unsafe_offset=start + r]) * ki
                        var dst_off = r * ki
                        var j = 0
                        while j + 8 <= ki:
                            xe.unsafe_store[width=8](dst_off + j, xp.unsafe_load[width=8](src_off + j))
                            j += 8
                        while j < ki:
                            xe[unsafe_offset=dst_off + j] = xp[unsafe_offset=src_off + j]
                            j += 1
                    var pe = pp.unsafe_offset(e_id * pes)
                    var se = sp.unsafe_offset(e_id * ses)
                    var be = bp.unsafe_offset(e_id * ses)
                    if _dfm_cpu_quant_matmul[XT, ST, OT, BITS, GROUP_SIZE, HAS_BIAS, False](
                        xe, pe, se, be, ye, ye, cnt, no, ki, 1, 0, 0
                    ) != 0:
                        _ = Atomic.fetch_add(erp, Int32(1))
                        continue
                    for r in range(cnt):
                        var dst_off = Int(spp[unsafe_offset=start + r]) * no
                        var src_off = r * no
                        var j = 0
                        while j + 8 <= no:
                            op.unsafe_store[width=8](dst_off + j, ye.unsafe_load[width=8](src_off + j))
                            j += 8
                        while j < no:
                            op[unsafe_offset=dst_off + j] = ye[unsafe_offset=src_off + j]
                            j += 1

            _dfm_cpu_par_range(par_fn, par_ctx, num_active, 1, min(nw, num_active), _moe_exp_cb, pa_p)
            var rc = Int32(-1) if err_p[unsafe_offset=0] != Int32(0) else Int32(0)
            _ = xg_buf^
            _ = yg_buf^
            _ = off_buf^
            _ = cur_buf^
            _ = sp_buf^
            _ = sx_buf^
            _ = act_buf^
            return c_int(rc)

        for ai in range(num_active):
            var e_id = Int(act_p[unsafe_offset=ai])
            var start = Int(off_p[unsafe_offset=e_id])
            var end = Int(off_p[unsafe_offset=e_id + 1])
            var cnt = end - start
            var xe = xg_p.unsafe_offset(start * k_in)
            var ye = yg_p.unsafe_offset(start * n_out)
            for r in range(cnt):
                var src_off = Int(sx_p[unsafe_offset=start + r]) * k_in
                var dst_off = r * k_in
                var j = 0
                while j + 8 <= k_in:
                    xe.unsafe_store[width=8](dst_off + j, x_ptr.unsafe_load[width=8](src_off + j))
                    j += 8
                while j < k_in:
                    xe[unsafe_offset=dst_off + j] = x_ptr[unsafe_offset=src_off + j]
                    j += 1
            var pe = packed_ptr.unsafe_offset(e_id * p_exp_stride)
            var se = s_ptr.unsafe_offset(e_id * s_exp_stride)
            var be = b_ptr.unsafe_offset(e_id * s_exp_stride)
            if _dfm_cpu_quant_matmul[XT, ST, OT, BITS, GROUP_SIZE, HAS_BIAS, False](
                xe, pe, se, be, ye, ye, cnt, n_out, k_in, nw, par_fn, par_ctx
            ) != 0:
                _ = xg_buf^
                _ = yg_buf^
                _ = off_buf^
                _ = cur_buf^
                _ = sp_buf^
                _ = sx_buf^
                _ = act_buf^
                return -1
            for r in range(cnt):
                var dst_off = Int(sp_p[unsafe_offset=start + r]) * n_out
                var src_off = r * n_out
                var j = 0
                while j + 8 <= n_out:
                    out_ptr.unsafe_store[width=8](dst_off + j, ye.unsafe_load[width=8](src_off + j))
                    j += 8
                while j < n_out:
                    out_ptr[unsafe_offset=dst_off + j] = ye[unsafe_offset=src_off + j]
                    j += 1

        _ = xg_buf^
        _ = yg_buf^
        _ = off_buf^
        _ = cur_buf^
        _ = sp_buf^
        _ = sx_buf^
        _ = act_buf^
        return 0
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
    pairs_e = SymDim.to_mojo_int(st.pairs)
    e_e = SymDim.to_mojo_int(st.e)
    n_e = SymDim.to_mojo_int(st.n)
    k_e = SymDim.to_mojo_int(st.k)
    m_lhs_e = SymDim.to_mojo_int(st.m_lhs)
    t_dim_e = SymDim.to_mojo_int(st.t_dim)

    """
        # stage #{st.id}: gather_quant_matmul W#{st.bits} g#{st.group_size} #{st.mode}
        if _dfm_cpu_gather_quant_matmul[#{xt}, #{sct}, #{ot}, #{rit}, #{lit}, #{st.bits}, #{st.group_size}, #{has_bias}, #{has_lhs_idx}, #{x_div_one}](b_#{st.x}, b_#{st.packed}, b_#{st.scales}, #{b_buf}, b_#{st.rhs_indices}, #{l_buf}, b_#{st.out_node}, #{pairs_e}, #{e_e}, #{n_e}, #{k_e}, #{m_lhs_e}, #{t_dim_e}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx) != 0:
            return -1
    """
    |> String.trim_trailing()
  end
end
