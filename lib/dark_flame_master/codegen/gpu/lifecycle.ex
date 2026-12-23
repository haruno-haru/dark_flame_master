defmodule DarkFlameMaster.Codegen.GPU.Lifecycle do
  @moduledoc false

  alias DarkFlameMaster.{BufferPlan, SymDim, Types}
  alias DarkFlameMaster.Codegen.GPU.CudaGraph
  alias DarkFlameMaster.Codegen.Ops

  import DarkFlameMaster.Codegen.GPU.Common,
    only: [join_launch_docs: 2, launch_chunks: 1]

  import DarkFlameMaster.Codegen.GPU.LibCore,
    only: [arch_is_nvidia_expr: 0]

  defp collect_stage_nested_buffers({:cond, st}) do
    subs =
      Enum.flat_map(st.clauses, fn c -> [c.pred_sub, c.branch_sub] end) ++ [st.else_sub]

    subs
    |> Enum.flat_map(&collect_sub_buffers/1)
    |> Enum.uniq_by(& &1.node_id)
  end

  defp collect_stage_nested_buffers({:while, st}) do
    (st.state_buffers ++ collect_sub_buffers(st.cond_sub) ++ collect_sub_buffers(st.body_sub))
    |> Enum.uniq_by(& &1.node_id)
  end

  defp collect_stage_nested_buffers(_), do: []

  defp collect_sub_buffers(sub) do
    sub.local_buffers ++ Enum.flat_map(sub.stages, &collect_stage_nested_buffers/1)
  end

  @doc false
  def emit_state_struct(
        cached_kernels,
        hip_custom_kernels,
        fa_stage_ids,
        cuda_graph?,
        graph,
        scalar_only_ids
      ) do
    fn_fields =
      cached_kernels
      |> Enum.with_index()
      |> Enum.map_join("\n", fn {_k, idx} -> "    var _fn_#{idx}: UInt64" end)

    fn_zero_inits =
      cached_kernels
      |> Enum.with_index()
      |> Enum.map_join("\n", fn {_k, idx} -> "        self._fn_#{idx} = 0" end)

    fn_compile_inits =
      cached_kernels
      |> Enum.with_index()
      |> Enum.map_join("\n", fn {k, idx} ->
        """
                    var _f_#{idx} = ctx.compile_function[#{k}]()
                    var _p_#{idx} = alloc(Layout[type_of(_f_#{idx})](length=1)).unsafe_leak()
                    _p_#{idx}.unsafe_write(_f_#{idx}^)
                    self._fn_#{idx} = UInt64(Int(_p_#{idx}))
        """
        |> String.trim_trailing()
      end)

    hip_precompile_lines =
      case hip_custom_kernels do
        [] ->
          ""

        kernels ->
          indent = if cached_kernels == [], do: "        ", else: "            "

          "#{indent}if ctx.api() == \"hip\":\n" <>
            Enum.map_join(kernels, "\n", fn k ->
              "#{indent}    _ = ctx.compile_function[#{k}]()"
            end)
      end

    ctx_touch =
      if cached_kernels == [] and hip_custom_kernels == [], do: "        _ = ctx", else: ""

    fa_fields =
      Enum.map_join(fa_stage_ids, "\n", fn id ->
        "    var _fa_warmed_#{id}: Atomic[Int32]"
      end)

    fa_inits =
      Enum.map_join(fa_stage_ids, "\n", fn id ->
        "        self._fa_warmed_#{id} = Atomic[Int32](Int32(0))"
      end)

    cg_field = if cuda_graph?, do: "    var _cg_addr: UInt64", else: ""
    cg_zero_init = if cuda_graph?, do: "        self._cg_addr = UInt64(0)", else: ""

    cg_alloc_lines =
      if cuda_graph? do
        indent = if cached_kernels == [], do: "        ", else: "            "

        """
        #{indent}comptime if #{arch_is_nvidia_expr()}:
        #{indent}    var _cg_val = _DfmCgCache()
        #{indent}    var _cg_p = alloc(Layout[_DfmCgCache](length=1)).unsafe_leak()
        #{indent}    _cg_p.unsafe_write(_cg_val^)
        #{indent}    self._cg_addr = UInt64(Int(_cg_p))
        """
        |> String.trim_trailing()
      else
        ""
      end

    fields_block =
      ["    var _dummy: Int64", fn_fields, fa_fields, cg_field]
      |> Enum.reject(&(&1 == ""))
      |> Enum.join("\n")

    compile_body =
      [fn_compile_inits, hip_precompile_lines, cg_alloc_lines]
      |> Enum.reject(&(&1 == ""))
      |> Enum.join("\n")

    guarded_compile =
      cond do
        cached_kernels != [] and compile_body != "" ->
          """
                  try:
          #{compile_body}
                  except e:
                      self._free_fns()
                      raise e^
          """
          |> String.trim_trailing()

        compile_body != "" ->
          compile_body

        true ->
          ""
      end

    init_block =
      [
        ctx_touch,
        "        self._dummy = 0",
        fn_zero_inits,
        fa_inits,
        cg_zero_init,
        guarded_compile
      ]
      |> Enum.reject(&(&1 == ""))
      |> Enum.join("\n")

    cg_free_block =
      if cuda_graph? do
        """
                comptime if #{arch_is_nvidia_expr()}:
                    if self._cg_addr != 0:
                        var _cgp = Pointer[_DfmCgCache, MutAnyOrigin](unsafe_from_address=Int(self._cg_addr))
                        _cgp.unsafe_deinit_pointee()
                        _cgp.unsafe_free()
        """
        |> String.trim_trailing()
      else
        ""
      end

    deinit_block =
      cond do
        cached_kernels == [] and not cuda_graph? ->
          ""

        cached_kernels == [] and cuda_graph? ->
          "\n\n    def __deinit__(deinit self):\n#{cg_free_block}"

        true ->
          free_stmts =
            cached_kernels
            |> Enum.with_index()
            |> Enum.map_join("\n", fn {k, idx} ->
              """
                      if self._fn_#{idx} != 0:
                          var _d_#{idx} = Pointer[DeviceContext[], MutAnyOrigin](unsafe_from_address=Int(self._fn_#{idx}))
                          var _fp_#{idx} = Pointer[type_of(_d_#{idx}[].compile_function[#{k}]()), MutAnyOrigin](unsafe_from_address=Int(self._fn_#{idx}))
                          _fp_#{idx}.unsafe_deinit_pointee()
                          _fp_#{idx}.unsafe_free()
                          self._fn_#{idx} = 0
              """
              |> String.trim_trailing()
            end)

          deinit_body =
            ["        self._free_fns()", cg_free_block]
            |> Enum.reject(&(&1 == ""))
            |> Enum.join("\n")

          "\n\n    def _free_fns(mut self):\n#{free_stmts}\n\n    def __deinit__(deinit self):\n#{deinit_body}"
      end

    state_src =
      """
      struct _DfmGpuState(Movable):
      #{fields_block}

          def __init__(out self, ctx: DeviceContext[]) raises:
      #{init_block}#{deinit_block}
      """
      |> String.trim_trailing()

    if cuda_graph? do
      CudaGraph.emit_cuda_graph_cache_structs(graph, scalar_only_ids) <> "\n\n" <> state_src
    else
      state_src
    end
  end

  @doc false
  def emit_lifecycle_entry(
        graph,
        launch_stmts,
        scratch,
        cached_kernels,
        scalar_only_ids,
        cuda_graph?
      ) do
    needs_sptr? =
      not SymDim.static_eq?(scratch.total_bytes, 0) or MapSet.size(scalar_only_ids) > 0

    scratch_bind =
      if needs_sptr? do
        """
                var _raw_scratch = Pointer[DeviceBuffer[DType.uint8], MutAnyOrigin](unsafe_from_address=Int(scratch_addr))
                var _sptr = _raw_scratch[].unsafe_ptr()
        """
        |> String.trim_trailing()
      else
        "        _ = scratch_addr"
      end

    in_views =
      Enum.map_join(graph.inputs, "\n", fn inp ->
        if MapSet.member?(scalar_only_ids, inp.node_id) do
          sc = Types.mojo_scalar(inp.type)

          """
                  var _sc_on_dev_#{inp.node_id}: UInt64 = UInt64(0)
                  var _sc_bits_#{inp.node_id}: UInt64 = scalars_ptr[unsafe_offset=#{inp.slot}]
                  var _sc_ptr_#{inp.node_id} = Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(_sptr))
                  if dev_ins[unsafe_offset=#{inp.slot}] != 0:
                      var _raw_in_#{inp.node_id} = Pointer[DeviceBuffer[DType.uint8], MutAnyOrigin](unsafe_from_address=Int(dev_ins[unsafe_offset=#{inp.slot}]))
                      _sc_on_dev_#{inp.node_id} = UInt64(1)
                      _sc_ptr_#{inp.node_id} = Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(_raw_in_#{inp.node_id}[].unsafe_ptr()))
          """
          |> String.trim_trailing()
        else
          dt = Types.buffer_dtype(inp.type)
          sc = Types.buffer_scalar(inp.type)

          cnt =
            BufferPlan.to_mojo_int(Types.buffer_elem_count(SymDim.max_one(inp.size), inp.type))

          """
                  var _raw_in_#{inp.node_id} = Pointer[DeviceBuffer[DType.uint8], MutAnyOrigin](unsafe_from_address=Int(dev_ins[unsafe_offset=#{inp.slot}]))
                  var d_#{inp.node_id} = DeviceBuffer[#{dt}](ctx[], _raw_in_#{inp.node_id}[].unsafe_ptr().unsafe_bitcast[#{sc}](), #{cnt}, owning=False)
          """
          |> String.trim_trailing()
        end
      end)

    out_views =
      Enum.map_join(graph.outputs, "\n", fn out ->
        dt = Types.buffer_dtype(out.type)
        sc = Types.buffer_scalar(out.type)
        cnt = BufferPlan.to_mojo_int(Types.buffer_elem_count(SymDim.max_one(out.size), out.type))

        """
                var _raw_out_#{out.slot} = Pointer[DeviceBuffer[DType.uint8], MutAnyOrigin](unsafe_from_address=Int(dev_outs[unsafe_offset=#{out.slot}]))
                var out_#{out.slot} = DeviceBuffer[#{dt}](ctx[], _raw_out_#{out.slot}[].unsafe_ptr().unsafe_bitcast[#{sc}](), #{cnt}, owning=False)
        """
        |> String.trim_trailing()
      end)

    primary_out_aliases =
      graph.outputs
      |> Enum.uniq_by(& &1.node_id)
      |> Enum.reject(fn out -> Enum.any?(graph.inputs, &(&1.node_id == out.node_id)) end)
      |> Enum.map_join("\n", fn out ->
        dt = Types.buffer_dtype(out.type)
        sc = Types.buffer_scalar(out.type)
        cnt = BufferPlan.to_mojo_int(Types.buffer_elem_count(SymDim.max_one(out.size), out.type))

        "        var d_#{out.node_id} = DeviceBuffer[#{dt}](ctx[], _raw_out_#{out.slot}[].unsafe_ptr().unsafe_bitcast[#{sc}](), #{cnt}, owning=False)"
      end)

    all_scratch_bufs =
      (graph.temp_buffers ++ Enum.flat_map(graph.stages, &collect_stage_nested_buffers/1))
      |> Enum.uniq_by(& &1.node_id)

    temp_views =
      Enum.map_join(all_scratch_bufs, "\n", fn tmp ->
        dt = Types.buffer_dtype(tmp.type)
        sc = Types.buffer_scalar(tmp.type)
        cnt = BufferPlan.to_mojo_int(Types.buffer_elem_count(SymDim.max_one(tmp.size), tmp.type))
        off = BufferPlan.to_mojo_int(Map.fetch!(scratch.temp_offsets, tmp.node_id))

        "        var d_#{tmp.node_id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{off}).unsafe_bitcast[#{sc}](), #{cnt}, owning=False)"
      end)

    raw_launch_chunks =
      launch_stmts
      |> join_launch_docs("\n")
      |> launch_chunks()

    compiler_launch_blob =
      raw_launch_chunks
      |> Enum.flat_map(fn
        {:compiler, text} -> [text]
        {:user_launch, _} -> []
      end)
      |> Enum.join("\n")

    buf_decl_blob =
      [in_views, out_views, primary_out_aliases, temp_views, compiler_launch_blob]
      |> Enum.join("\n")

    device_buf_vars =
      Regex.scan(~r/\bvar\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*DeviceBuffer\[/, buf_decl_blob)
      |> MapSet.new(fn [_, name] -> name end)

    fn_binds =
      cached_kernels
      |> Enum.with_index()
      |> Enum.map_join("\n", fn {k, idx} ->
        "        var _fp_#{idx} = Pointer[type_of(ctx[].compile_function[#{k}]()), MutAnyOrigin](unsafe_from_address=Int(st[]._fn_#{idx}))"
      end)

    launch_chunks_rewritten =
      Enum.map(raw_launch_chunks, fn
        {:compiler, text} ->
          {:compiler, rewrite_cached_launches(text, cached_kernels, device_buf_vars)}

        {:user_launch, raw} ->
          {:user_launch, raw}
      end)

    extra_d2d_copies =
      graph.outputs
      |> Enum.with_index()
      |> Enum.flat_map(fn {out, idx} ->
        is_input? = Enum.any?(graph.inputs, &(&1.node_id == out.node_id))
        earlier_same? = Enum.any?(Enum.take(graph.outputs, idx), &(&1.node_id == out.node_id))

        cond do
          not (is_input? or earlier_same?) or SymDim.static_eq?(out.size, 0) ->
            []

          SymDim.always_positive?(out.size) ->
            [
              "        if Int(out_#{out.slot}.unsafe_ptr()) != Int(d_#{out.node_id}.unsafe_ptr()):\n            out_#{out.slot}.enqueue_copy_from(d_#{out.node_id})"
            ]

          true ->
            [
              "        if #{BufferPlan.to_mojo_int(out.size)} > 0 and Int(out_#{out.slot}.unsafe_ptr()) != Int(d_#{out.node_id}.unsafe_ptr()):\n            out_#{out.slot}.enqueue_copy_from(d_#{out.node_id})"
            ]
        end
      end)
      |> Enum.join("\n")

    {in_views, primary_out_aliases, temp_views, launches} =
      eliminate_unneeded_device_buffers(
        in_views,
        primary_out_aliases,
        temp_views,
        launch_chunks_rewritten,
        extra_d2d_copies
      )

    body_sections_no_sync =
      [
        scratch_bind,
        in_views,
        out_views,
        primary_out_aliases,
        temp_views,
        fn_binds,
        launches,
        extra_d2d_copies
      ]
      |> Enum.reject(&(&1 == ""))

    body_sections =
      body_sections_no_sync ++
        ["        if do_sync != 0:\n            ctx[].synchronize()"]

    max_dims = length(graph.dynamic_dims)

    used_dims =
      body_sections
      |> Enum.join("\n")
      |> Ops.used_dim_indices()
      |> Enum.filter(&(&1 < max_dims))

    dim_header =
      case used_dims do
        [] ->
          ["        _ = dims_ptr", "        _ = num_dims"]

        idxs ->
          ["        _ = num_dims"] ++
            Enum.map(idxs, fn i -> "        var _dim_#{i} = dims_ptr[unsafe_offset=#{i}]" end)
      end

    if cuda_graph? do
      exec_body_no_sync =
        (["        _ = st", "        _ = scalars_ptr"] ++ dim_header ++ body_sections_no_sync)
        |> Enum.join("\n")
        |> String.split("\n")
        |> Enum.map_join("\n", fn
          "" -> ""
          <<"    ", rest::binary>> -> rest
          other -> other
        end)

      sptr_expr_lines =
        if needs_sptr? do
          [
            "                                var _cg_sptr = UInt64(0)",
            "                                if scratch_addr != 0:",
            "                                    var _cg_rs = Pointer[DeviceBuffer[DType.uint8], MutAnyOrigin](unsafe_from_address=Int(scratch_addr))",
            "                                    _cg_sptr = UInt64(Int(_cg_rs[].unsafe_ptr()))"
          ]
          |> Enum.join("\n")
        else
          "                                var _cg_sptr = UInt64(0)"
        end

      """
      @export("dfm_gpu_init")
      def dfm_gpu_init(ctx_addr: UInt64) abi("C") -> UInt64:
          try:
              var ctx = Pointer[DeviceContext[], MutAnyOrigin](unsafe_from_address=Int(ctx_addr))
              var state = _DfmGpuState(ctx[])
              var p = alloc(Layout[_DfmGpuState](length=1)).unsafe_leak()
              p.unsafe_write(state^)
              return UInt64(Int(p))
          except:
              return UInt64(0)

      @export("dfm_gpu_exec")
      def dfm_gpu_exec(
          ctx_addr: UInt64,
          state_addr: UInt64,
          scratch_addr: UInt64,
          dev_ins: Pointer[UInt64, MutAnyOrigin],
          dev_outs: Pointer[UInt64, MutAnyOrigin],
          scalars_ptr: Pointer[UInt64, MutAnyOrigin],
          dims_ptr: Pointer[Int64, MutAnyOrigin],
          num_dims: Int64,
          do_sync: c_int,
      ) abi("C") -> c_int:
          try:
              var ctx = Pointer[DeviceContext[], MutAnyOrigin](unsafe_from_address=Int(ctx_addr))
              var st = Pointer[_DfmGpuState, MutAnyOrigin](unsafe_from_address=Int(state_addr))
              comptime if #{arch_is_nvidia_expr()}:
                  var _cg_handled = False
                  if st[]._cg_addr != 0:
                      var _cg = Pointer[_DfmCgCache, MutAnyOrigin](unsafe_from_address=Int(st[]._cg_addr))
                      if _cg[].enabled.load() != Int32(0):
                          var _lk_exp = Int32(0)
                          if _cg[].lock.compare_exchange(_lk_exp, Int32(1)):
                              try:
                                  if _cg[].enabled.load() != Int32(0):
      #{sptr_expr_lines}
                                      var _cg_hash = _cg[].compute_hash(ctx_addr, _cg_sptr, dev_ins, dev_outs, scalars_ptr, dims_ptr)
                                      if not _cg[].is_warmed(ctx_addr):
                                          _dfm_gpu_exec_body(ctx, st, scratch_addr, dev_ins, dev_outs, scalars_ptr, dims_ptr, num_dims)
                                          _cg[].mark_warmed(ctx_addr)
                                          _ = _cg[].admit_hash(_cg_hash, False)
                                          _cg_handled = True
                                      else:
                                          var _rep_rc = _cg[].try_replay(_cg_hash, ctx_addr, _cg_sptr, dev_ins, dev_outs, scalars_ptr, dims_ptr)
                                          if _rep_rc == Int32(1):
                                              _cg_handled = True
                                          elif _rep_rc == Int32(0) and _cg[].admit_hash(_cg_hash, True):
                                              var _vic = _cg[].pick_victim(ctx_addr)
                                              if _vic >= 0:
                                                  var _dev_ins_addr = UInt64(Int(dev_ins))
                                                  var _dev_outs_addr = UInt64(Int(dev_outs))
                                                  var _scalars_addr = UInt64(Int(scalars_ptr))
                                                  var _dims_addr = UInt64(Int(dims_ptr))
                                                  def _dfm_cg_build(mut builder: DeviceGraphBuilder) raises {imm}:
                                                      var rctx = builder.recording_context()
                                                      var _st_cap = Pointer[_DfmGpuState, MutAnyOrigin](unsafe_from_address=Int(state_addr))
                                                      _dfm_gpu_exec_body(
                                                          Pointer(to=rctx),
                                                          _st_cap,
                                                          scratch_addr,
                                                          Pointer[UInt64, MutAnyOrigin](unsafe_from_address=Int(_dev_ins_addr)),
                                                          Pointer[UInt64, MutAnyOrigin](unsafe_from_address=Int(_dev_outs_addr)),
                                                          Pointer[UInt64, MutAnyOrigin](unsafe_from_address=Int(_scalars_addr)),
                                                          Pointer[Int64, MutAnyOrigin](unsafe_from_address=Int(_dims_addr)),
                                                          num_dims,
                                                      )
                                                      _ = rctx
                                                  ctx[].synchronize()
                                                  var _cap_ok = False
                                                  try:
                                                      var _g = DeviceGraph.create(ctx[], _dfm_cg_build)
                                                      _cg[].store_and_replay(_vic, _g^, _cg_hash, ctx_addr, _cg_sptr, dev_ins, dev_outs, scalars_ptr, dims_ptr)
                                                      _cap_ok = True
                                                  except:
                                                      _cg[].record_failure()
                                                  if _cap_ok:
                                                      _cg_handled = True
                                              else:
                                                  _cg[].no_victim += Int64(1)
                              finally:
                                  _cg[].lock.store(Int32(0))
                          else:
                              if _cg[].stats_enabled:
                                  _ = _cg[].lock_contended.fetch_add(Int64(1))
                  if not _cg_handled:
                      _dfm_gpu_exec_body(ctx, st, scratch_addr, dev_ins, dev_outs, scalars_ptr, dims_ptr, num_dims)
              else:
                  _dfm_gpu_exec_body(ctx, st, scratch_addr, dev_ins, dev_outs, scalars_ptr, dims_ptr, num_dims)
              if do_sync != 0:
                  ctx[].synchronize()
              return 0
          except:
              return -1

      @export("dfm_gpu_destroy")
      def dfm_gpu_destroy(state_addr: UInt64) abi("C") -> c_int:
          if state_addr == 0:
              return 0
          var p = Pointer[_DfmGpuState, MutAnyOrigin](unsafe_from_address=Int(state_addr))
          p.unsafe_deinit_pointee()
          p.unsafe_free()
          return 0

      def _dfm_gpu_exec_body(
          ctx: Pointer[DeviceContext[], MutAnyOrigin],
          st: Pointer[_DfmGpuState, MutAnyOrigin],
          scratch_addr: UInt64,
          dev_ins: Pointer[UInt64, MutAnyOrigin],
          dev_outs: Pointer[UInt64, MutAnyOrigin],
          scalars_ptr: Pointer[UInt64, MutAnyOrigin],
          dims_ptr: Pointer[Int64, MutAnyOrigin],
          num_dims: Int64,
      ) raises:
      #{exec_body_no_sync}
      """
    else
      exec_body =
        (["        _ = st", "        _ = scalars_ptr"] ++ dim_header ++ body_sections)
        |> Enum.join("\n")

      """
      @export("dfm_gpu_init")
      def dfm_gpu_init(ctx_addr: UInt64) abi("C") -> UInt64:
          try:
              var ctx = Pointer[DeviceContext[], MutAnyOrigin](unsafe_from_address=Int(ctx_addr))
              var state = _DfmGpuState(ctx[])
              var p = alloc(Layout[_DfmGpuState](length=1)).unsafe_leak()
              p.unsafe_write(state^)
              return UInt64(Int(p))
          except:
              return UInt64(0)

      @export("dfm_gpu_exec")
      def dfm_gpu_exec(
          ctx_addr: UInt64,
          state_addr: UInt64,
          scratch_addr: UInt64,
          dev_ins: Pointer[UInt64, MutAnyOrigin],
          dev_outs: Pointer[UInt64, MutAnyOrigin],
          scalars_ptr: Pointer[UInt64, MutAnyOrigin],
          dims_ptr: Pointer[Int64, MutAnyOrigin],
          num_dims: Int64,
          do_sync: c_int,
      ) abi("C") -> c_int:
          try:
              var ctx = Pointer[DeviceContext[], MutAnyOrigin](unsafe_from_address=Int(ctx_addr))
              var st = Pointer[_DfmGpuState, MutAnyOrigin](unsafe_from_address=Int(state_addr))
      #{exec_body}
              return 0
          except:
              return -1

      @export("dfm_gpu_destroy")
      def dfm_gpu_destroy(state_addr: UInt64) abi("C") -> c_int:
          if state_addr == 0:
              return 0
          var p = Pointer[_DfmGpuState, MutAnyOrigin](unsafe_from_address=Int(state_addr))
          p.unsafe_deinit_pointee()
          p.unsafe_free()
          return 0
      """
    end
  end

  defp eliminate_unneeded_device_buffers(
         in_views,
         primary_out_aliases,
         temp_views,
         launch_chunks,
         extra_d2d_copies
       ) do
    # Match only compiler-emitted `var d_<id> = DeviceBuffer[...](ctx[], ptr, cnt, owning=False)`
    # lines. Raw user `gpu_launch` chunks (`{:user_launch, raw}`) are never rewritten and instead
    # conservatively pin every `d_<id>` identifier they reference in `needs_dbuf`.
    decl_re =
      ~r/"""(?:\\[\s\S]|(?!""")[^\\])*"""|'''(?:\\[\s\S]|(?!''')[^\\])*'''|"(?:\\(?:\r\n|[\s\S])|[^"\\\n])*"|'(?:\\(?:\r\n|[\s\S])|[^'\\\n])*'|#[^\n]*|^([ \t]*var[ \t]+)(d_\d+)[ \t]*=[ \t]*DeviceBuffer\[[^\]]+\]\(ctx\[\],[ \t]*([^\n\r#"']+?),[ \t]*owning=False\)([ \t]*(?:#[^\n\r]*)?\r?)$/m

    strip_decl_lhs = fn src ->
      matches = Regex.scan(decl_re, src, return: :index)

      {chunks, pos} =
        Enum.reduce(matches, {[], 0}, fn
          [{full_s, full_l}, {p_s, _p_l}, {n_s, n_l}, {a_s, a_l}, {_t_s, _t_l}], {acc, pos}
          when p_s >= 0 and n_s >= 0 and a_s >= 0 ->
            args_str = binary_part(src, a_s, a_l)

            case split_first_top_level_arg(args_str) do
              {:ok, _ptr_expr} ->
                before = binary_part(src, pos, n_s - pos)
                after_name = binary_part(src, n_s + n_l, full_s + full_l - (n_s + n_l))
                {[after_name, "__DECL__", before | acc], full_s + full_l}

              :error ->
                {acc, pos}
            end

          _non_decl, state ->
            state
        end)

      if chunks == [] do
        src
      else
        tail = binary_part(src, pos, byte_size(src) - pos)
        [tail | chunks] |> Enum.reverse() |> IO.iodata_to_binary()
      end
    end

    compiler_launch_parts =
      for {:compiler, text} <- launch_chunks, do: text

    user_launch_dbufs =
      launch_chunks
      |> Enum.flat_map(fn
        {:user_launch, raw} ->
          Regex.scan(~r/\bd_\d+\b/, raw) |> Enum.map(fn [name] -> name end)

        {:compiler, _} ->
          []
      end)
      |> MapSet.new()

    use_blob =
      ([
         strip_decl_lhs.(in_views),
         strip_decl_lhs.(primary_out_aliases),
         strip_decl_lhs.(temp_views)
       ] ++
         Enum.map(compiler_launch_parts, strip_decl_lhs) ++
         [extra_d2d_copies])
      |> Enum.join("\n")

    compiler_launch_blob = Enum.join(compiler_launch_parts, "\n")

    needs_dbuf =
      Regex.scan(~r/(?<![A-Za-z0-9_.])(d_\d+)\b(?!\.unsafe_ptr\(\))/, use_blob)
      |> MapSet.new(fn [_, name] -> name end)
      |> MapSet.union(user_launch_dbufs)
      |> MapSet.union(
        Regex.scan(
          ~r/Int\((d_\d+)\.unsafe_ptr\(\)\)\s*(?:==|!=)\s*Int\((d_\d+)\.unsafe_ptr\(\)\)/,
          compiler_launch_blob
        )
        |> Enum.flat_map(fn [_, a, b] -> [a, b] end)
        |> MapSet.new()
      )

    rewrite_decl = fn src, converted_acc, unconverted_acc ->
      matches = Regex.scan(decl_re, src, return: :index)

      {chunks, pos, converted, unconverted} =
        Enum.reduce(matches, {[], 0, converted_acc, unconverted_acc}, fn
          [{full_s, full_l}, {p_s, p_l}, {n_s, n_l}, {a_s, a_l}, {t_s, t_l}],
          {acc, pos, conv, unconv}
          when p_s >= 0 and n_s >= 0 and a_s >= 0 ->
            name = binary_part(src, n_s, n_l)

            if MapSet.member?(needs_dbuf, name) do
              {acc, pos, conv, MapSet.put(unconv, name)}
            else
              args_str = binary_part(src, a_s, a_l)

              case split_first_top_level_arg(args_str) do
                {:ok, ptr_expr} ->
                  prefix = binary_part(src, p_s, p_l)
                  trailing = if t_s >= 0 and t_l > 0, do: binary_part(src, t_s, t_l), else: ""
                  before = binary_part(src, pos, full_s - pos)
                  repl = "#{prefix}#{name} = #{ptr_expr}#{trailing}"
                  {[repl, before | acc], full_s + full_l, MapSet.put(conv, name), unconv}

                :error ->
                  {acc, pos, conv, MapSet.put(unconv, name)}
              end
            end

          _non_decl, state ->
            state
        end)

      if chunks == [] do
        {src, converted, unconverted}
      else
        tail = binary_part(src, pos, byte_size(src) - pos)
        {[tail | chunks] |> Enum.reverse() |> IO.iodata_to_binary(), converted, unconverted}
      end
    end

    strip_unsafe_ptr = fn src, safe_converted ->
      Regex.replace(
        ~r/"""(?:\\[\s\S]|(?!""")[^\\])*"""|'''(?:\\[\s\S]|(?!''')[^\\])*'''|"(?:\\(?:\r\n|[\s\S])|[^"\\\n])*"|'(?:\\(?:\r\n|[\s\S])|[^'\\\n])*'|#[^\n]*|(?<![A-Za-z0-9_.])(d_\d+)\.unsafe_ptr\(\)/,
        src,
        fn
          full, "" -> full
          full, name -> if MapSet.member?(safe_converted, name), do: name, else: full
        end
      )
    end

    {in_views, converted, unconverted} = rewrite_decl.(in_views, MapSet.new(), MapSet.new())

    {primary_out_aliases, converted, unconverted} =
      rewrite_decl.(primary_out_aliases, converted, unconverted)

    {temp_views, converted, unconverted} = rewrite_decl.(temp_views, converted, unconverted)

    {launch_chunks, {converted, unconverted}} =
      Enum.map_reduce(launch_chunks, {converted, unconverted}, fn
        {:compiler, text}, {conv, unconv} ->
          {rewritten, conv2, unconv2} = rewrite_decl.(text, conv, unconv)
          {{:compiler, rewritten}, {conv2, unconv2}}

        {:user_launch, raw}, acc ->
          {{:user_launch, raw}, acc}
      end)

    safe_converted = MapSet.difference(converted, unconverted)

    in_views = strip_unsafe_ptr.(in_views, safe_converted)
    primary_out_aliases = strip_unsafe_ptr.(primary_out_aliases, safe_converted)
    temp_views = strip_unsafe_ptr.(temp_views, safe_converted)

    launches =
      launch_chunks
      |> Enum.map(fn
        {:compiler, text} -> strip_unsafe_ptr.(text, safe_converted)
        {:user_launch, raw} -> raw
      end)
      |> IO.iodata_to_binary()

    {in_views, primary_out_aliases, temp_views, launches}
  end

  defp split_first_top_level_arg(str) do
    do_split_first_arg(str, 0, 0, 0, nil, [])
  end

  defp do_split_first_arg(<<>>, 0, 0, 0, first, acc) when is_binary(first) do
    second = acc |> Enum.reverse() |> IO.iodata_to_binary() |> String.trim()

    if first != "" and second != "" do
      {:ok, first}
    else
      :error
    end
  end

  defp do_split_first_arg(<<>>, _p, _b, _br, _first, _acc), do: :error

  defp do_split_first_arg(<<",", rest::binary>>, 0, 0, 0, nil, acc) do
    first = acc |> Enum.reverse() |> IO.iodata_to_binary() |> String.trim()
    do_split_first_arg(rest, 0, 0, 0, first, [])
  end

  defp do_split_first_arg(<<",", _rest::binary>>, 0, 0, 0, _first, _acc), do: :error
  defp do_split_first_arg(<<";", _rest::binary>>, 0, 0, 0, _first, _acc), do: :error
  defp do_split_first_arg(<<"=", _rest::binary>>, 0, 0, 0, _first, _acc), do: :error

  defp do_split_first_arg(<<"(", rest::binary>>, p, b, br, first, acc),
    do: do_split_first_arg(rest, p + 1, b, br, first, ["(" | acc])

  defp do_split_first_arg(<<")", rest::binary>>, p, b, br, first, acc) when p > 0,
    do: do_split_first_arg(rest, p - 1, b, br, first, [")" | acc])

  defp do_split_first_arg(<<")", _rest::binary>>, 0, _b, _br, _first, _acc), do: :error

  defp do_split_first_arg(<<"[", rest::binary>>, p, b, br, first, acc),
    do: do_split_first_arg(rest, p, b + 1, br, first, ["[" | acc])

  defp do_split_first_arg(<<"]", rest::binary>>, p, b, br, first, acc) when b > 0,
    do: do_split_first_arg(rest, p, b - 1, br, first, ["]" | acc])

  defp do_split_first_arg(<<"]", _rest::binary>>, _p, 0, _br, _first, _acc), do: :error

  defp do_split_first_arg(<<"{", rest::binary>>, p, b, br, first, acc),
    do: do_split_first_arg(rest, p, b, br + 1, first, ["{" | acc])

  defp do_split_first_arg(<<"}", rest::binary>>, p, b, br, first, acc) when br > 0,
    do: do_split_first_arg(rest, p, b, br - 1, first, ["}" | acc])

  defp do_split_first_arg(<<"}", _rest::binary>>, _p, _b, 0, _first, _acc), do: :error

  defp do_split_first_arg(<<c::utf8, rest::binary>>, p, b, br, first, acc),
    do: do_split_first_arg(rest, p, b, br, first, [<<c::utf8>> | acc])

  defp rewrite_cached_launches(launches, [], _device_buf_vars), do: launches

  defp rewrite_cached_launches(launches, cached_kernels, device_buf_vars) do
    fn_index = cached_kernels |> Enum.with_index() |> Map.new()
    do_rewrite_launches(launches, fn_index, device_buf_vars, [])
  end

  defp do_rewrite_launches(bin, fn_index, buf_vars, acc) do
    case :binary.match(bin, "ctx[].enqueue_function[") do
      :nomatch ->
        IO.iodata_to_binary(Enum.reverse([bin | acc]))

      {pos, len} ->
        prefix = binary_part(bin, 0, pos)
        rest = binary_part(bin, pos + len, byte_size(bin) - pos - len)

        case extract_bracket_and_call(rest) do
          {:ok, k_expr, raw_args, tail} ->
            case Map.fetch(fn_index, k_expr) do
              {:ok, idx} ->
                new_args = rewrite_call_args(raw_args, buf_vars)
                rewritten = "ctx[].enqueue_function(_fp_#{idx}[], #{new_args})"
                do_rewrite_launches(tail, fn_index, buf_vars, [rewritten, prefix | acc])

              :error ->
                orig = binary_part(bin, pos, len)
                do_rewrite_launches(rest, fn_index, buf_vars, [orig, prefix | acc])
            end

          :error ->
            orig = binary_part(bin, pos, len)
            do_rewrite_launches(rest, fn_index, buf_vars, [orig, prefix | acc])
        end
    end
  end

  defp extract_bracket_and_call(bin) do
    with {:ok, k_expr, after_bracket} <- scan_until_balanced(bin, ?[, ?], 1, 0),
         <<"(", args_rest::binary>> <- after_bracket,
         {:ok, raw_args, tail} <- scan_until_balanced(args_rest, ?(, ?), 1, 0) do
      {:ok, k_expr, raw_args, tail}
    else
      _ -> :error
    end
  end

  defp scan_until_balanced(bin, _open, _close, _depth, idx) when idx >= byte_size(bin),
    do: :error

  defp scan_until_balanced(bin, open, close, depth, idx) do
    ch = :binary.at(bin, idx)

    cond do
      ch == open ->
        scan_until_balanced(bin, open, close, depth + 1, idx + 1)

      ch == close and depth == 1 ->
        {:ok, binary_part(bin, 0, idx), binary_part(bin, idx + 1, byte_size(bin) - idx - 1)}

      ch == close ->
        scan_until_balanced(bin, open, close, depth - 1, idx + 1)

      true ->
        scan_until_balanced(bin, open, close, depth, idx + 1)
    end
  end

  defp rewrite_call_args(raw_args, buf_vars) do
    raw_args
    |> split_top_level_commas(0, 0, 0, 0, [])
    |> Enum.map_join(", ", fn arg ->
      trimmed = String.trim(arg)

      if not String.contains?(trimmed, "=") and MapSet.member?(buf_vars, trimmed) do
        "#{trimmed}.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()"
      else
        trimmed
      end
    end)
  end

  defp split_top_level_commas(bin, start, idx, _p, _b, acc) when idx >= byte_size(bin) do
    Enum.reverse([binary_part(bin, start, byte_size(bin) - start) | acc])
  end

  defp split_top_level_commas(bin, start, idx, p, b, acc) do
    case :binary.at(bin, idx) do
      ?( ->
        split_top_level_commas(bin, start, idx + 1, p + 1, b, acc)

      ?) ->
        split_top_level_commas(bin, start, idx + 1, max(p - 1, 0), b, acc)

      ?[ ->
        split_top_level_commas(bin, start, idx + 1, p, b + 1, acc)

      ?] ->
        split_top_level_commas(bin, start, idx + 1, p, max(b - 1, 0), acc)

      ?, when p == 0 and b == 0 ->
        piece = binary_part(bin, start, idx - start)
        split_top_level_commas(bin, idx + 1, idx + 1, 0, 0, [piece | acc])

      _ ->
        split_top_level_commas(bin, start, idx + 1, p, b, acc)
    end
  end
end
