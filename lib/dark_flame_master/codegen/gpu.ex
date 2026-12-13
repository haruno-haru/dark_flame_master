defmodule DarkFlameMaster.Codegen.GPU do
  @moduledoc """
  Generates persistent Mojo 1.2 GPU modules using `max.gpu.host.DeviceContext` (Apple Silicon
  Metal, NVIDIA CUDA, AMD ROCm).

  Optimizations:
    * Persistent `DeviceContext` + pre-allocated `_DfmGpuState` intermediate `DeviceBuffer`s
    * Hardware-tuned `linalg.matmul` and `linalg.bmm.batched_matmul` via `TileTensor`
    * 128-bit vectorized (`width=4`) loads/stores for contiguous fused elementwise stages
  """

  alias DarkFlameMaster.{Graph, SymDim, Types}
  alias DarkFlameMaster.Codegen.Ops

  @block_1d 256
  @tile_2d 16
  @vec_width 4

  @spec generate(Graph.t()) :: String.t()
  def generate(%Graph{} = graph) do
    math_imports = Ops.required_math_imports(graph)
    uses_matmul? = uses_linalg_matmul?(graph)
    uses_fused_matmul? = uses_fused_matmul?(graph)
    uses_bmm? = uses_linalg_bmm?(graph)
    uses_fa? = uses_flash_attention?(graph)
    fa_masks = flash_attention_masks(graph)
    uses_tile_tensor? = uses_matmul? or uses_bmm? or uses_fa?
    uses_smem? = uses_shared_memory?(graph)

    scratch = scratch_layout(graph)

    {kernel_defs, launch_stmts} =
      graph.stages
      |> Enum.map(&emit_stage_kernel(&1, graph.nodes, scratch))
      |> Enum.unzip()

    launches_blob = Enum.join(launch_stmts, "\n")
    uses_coord? = uses_fused_matmul? or String.contains?(launches_blob, "Coord(")
    uses_idx? = String.contains?(launches_blob, "Idx[")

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

    memory_import =
      if uses_smem?,
        do: "from std.memory import alloc, Layout, stack_allocation",
        else: "from std.memory import alloc, Layout"

    gpu_import =
      if uses_smem?,
        do: "from max.gpu import block_idx, block_dim, thread_idx, barrier",
        else: "from max.gpu import block_idx, block_dim, thread_idx"

    custom_imports =
      graph.stages
      |> Enum.flat_map(fn
        {:custom_kernel, %{spec: spec}} -> spec.imports
        _ -> []
      end)

    imports =
      Ops.merge_mojo_imports(
        [
          "from std.ffi import c_int",
          memory_import,
          "from max.gpu.host import DeviceContext, DeviceBuffer",
          gpu_import,
          if(uses_smem?, do: "from max.gpu.memory import AddressSpace"),
          layout_import,
          if(uses_matmul?, do: "from linalg.matmul import matmul"),
          if(uses_bmm?, do: "from linalg.bmm import batched_matmul"),
          if(uses_fa?, do: "from nn.attention.gpu.mha import flash_attention"),
          if(fa_masks != [],
            do: "from nn.attention.mha_mask import #{Enum.join(fa_masks, ", ")}"
          ),
          if(math_imports != [], do: "from std.math import #{Enum.join(math_imports, ", ")}")
        ] ++ custom_imports
      )

    kernels_code =
      kernel_defs
      |> Enum.reject(&(&1 == ""))
      |> Enum.join("\n\n")

    state_struct = emit_state_struct()
    lifecycle_fns = emit_lifecycle_entry(graph, launch_stmts, scratch)

    [imports, kernels_code, state_struct, lifecycle_fns]
    |> Enum.reject(&(&1 == ""))
    |> Enum.join("\n\n")
  end

  @doc """
  Computes the minimum 256-byte-aligned scratch arena byte size (integer or `SymDim.t()`)
  required to execute `graph` using stage-level liveness aliasing across intermediate temp
  buffers and FlashAttention scratch.
  """
  @spec scratch_bytes(Graph.t()) :: SymDim.t()
  def scratch_bytes(%Graph{} = graph) do
    scratch_layout(graph).total_bytes
  end

  @doc false
  @spec scratch_layout(Graph.t()) :: %{
          temp_offsets: %{optional(integer()) => SymDim.t()},
          fa_offsets: %{optional(integer()) => {SymDim.t(), SymDim.t(), SymDim.t(), SymDim.t()}},
          total_bytes: SymDim.t()
        }
  def scratch_layout(%Graph{} = graph) do
    alias_map =
      for {:view_alias, st} <- graph.stages, into: %{} do
        {st.out_node, st.src}
      end

    root_of = fn id -> resolve_alias_root(id, alias_map) end
    temp_ids = MapSet.new(graph.temp_buffers, & &1.node_id)
    num_stages = length(graph.stages)

    {births, deaths} =
      graph.stages
      |> Enum.with_index()
      |> Enum.reduce({%{}, %{}}, fn {stage, idx}, {b_acc, d_acc} ->
        writes = stage_writes(stage)
        reads = stage_reads(stage)

        b_acc =
          Enum.reduce(writes, b_acc, fn nid, acc ->
            if MapSet.member?(temp_ids, nid),
              do: Map.update(acc, nid, idx, &min(&1, idx)),
              else: acc
          end)

        d_acc =
          Enum.reduce(reads ++ writes, d_acc, fn nid, acc ->
            root = root_of.(nid)

            if MapSet.member?(temp_ids, root),
              do: Map.update(acc, root, idx, &max(&1, idx)),
              else: acc
          end)

        {b_acc, d_acc}
      end)

    deaths =
      Enum.reduce(graph.outputs, deaths, fn out, acc ->
        root = root_of.(out.node_id)
        if MapSet.member?(temp_ids, root), do: Map.put(acc, root, num_stages), else: acc
      end)

    temp_intervals =
      Enum.map(graph.temp_buffers, fn tmp ->
        b = Map.get(births, tmp.node_id, 0)
        d = Map.get(deaths, tmp.node_id, b)
        raw_bytes = SymDim.mul(SymDim.max_one(tmp.size), Types.byte_width(tmp.type))
        bytes = SymDim.align_up(raw_bytes, 256)
        {{:temp, tmp.node_id}, b, max(b, d), bytes}
      end)

    fa_intervals =
      graph.stages
      |> Enum.with_index()
      |> Enum.flat_map(fn
        {{:flash_attention, %{layout: :hsd} = st}, idx} ->
          bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(st.size), 4), 256)

          for tag <- [:q, :k, :v, :o] do
            {{:fa, st.id, tag}, idx, idx, bytes}
          end

        _ ->
          []
      end)

    all_intervals = temp_intervals ++ fa_intervals

    all_static? =
      Enum.all?(all_intervals, fn {_k, _b, _d, bytes} -> SymDim.static_int?(bytes) end)

    {placed, total_bytes} =
      if all_static? do
        intervals = Enum.sort_by(all_intervals, fn {_key, b, _d, bytes} -> {b, -bytes} end)

        Enum.reduce(intervals, {[], 0}, fn {key, b, d, bytes}, {acc, peak} ->
          active =
            acc
            |> Enum.filter(fn {_k, ob, od, _off, _sz} -> ob <= d and od >= b end)
            |> Enum.map(fn {_k, _ob, _od, off, sz} -> {off, off + sz} end)
            |> Enum.sort()

          off = find_free_offset(active, 0, bytes)
          {[{key, b, d, off, bytes} | acc], max(peak, off + bytes)}
        end)
      else
        pack_symbolic_intervals(all_intervals)
      end

    temp_offsets =
      for {{:temp, nid}, _b, _d, off, _sz} <- placed, into: %{} do
        {nid, off}
      end

    fa_map =
      for {{:fa, sid, tag}, _b, _d, off, _sz} <- placed, into: %{} do
        {{sid, tag}, off}
      end

    fa_offsets =
      graph.stages
      |> Enum.flat_map(fn
        {:flash_attention, %{layout: :hsd, id: sid}} ->
          [
            {sid,
             {
               Map.fetch!(fa_map, {sid, :q}),
               Map.fetch!(fa_map, {sid, :k}),
               Map.fetch!(fa_map, {sid, :v}),
               Map.fetch!(fa_map, {sid, :o})
             }}
          ]

        _ ->
          []
      end)
      |> Map.new()

    %{temp_offsets: temp_offsets, fa_offsets: fa_offsets, total_bytes: total_bytes}
  end

  # Exact-size liveness slot reuse for symbolic scratch buffers: two intervals share a slot iff
  # their lifetimes [b, d] are disjoint AND their canonical SymDim byte sizes are identical.
  defp pack_symbolic_intervals(intervals) do
    sorted = Enum.sort_by(intervals, fn {_key, b, d, _bytes} -> {b, d} end)

    {placed, _slots, total_bytes} =
      Enum.reduce(sorted, {[], [], 0}, fn {key, b, d, bytes}, {placed_acc, slots, cursor} ->
        case find_reusable_slot(slots, b, d, bytes) do
          {:ok, slot_idx} ->
            slot = Enum.at(slots, slot_idx)
            updated_slot = %{slot | busy: [{b, d} | slot.busy]}
            new_slots = List.replace_at(slots, slot_idx, updated_slot)
            {[{key, b, d, slot.offset, bytes} | placed_acc], new_slots, cursor}

          :none ->
            new_slot = %{offset: cursor, size: bytes, busy: [{b, d}]}
            new_cursor = SymDim.add(cursor, bytes)
            {[{key, b, d, cursor, bytes} | placed_acc], slots ++ [new_slot], new_cursor}
        end
      end)

    {placed, total_bytes}
  end

  defp find_reusable_slot(slots, b, d, bytes) do
    slots
    |> Enum.with_index()
    |> Enum.find_value(:none, fn {slot, idx} ->
      if slot.size == bytes and
           not Enum.any?(slot.busy, fn {ob, od} -> ob <= d and od >= b end) do
        {:ok, idx}
      end
    end)
  end

  defp resolve_alias_root(id, alias_map) do
    case Map.get(alias_map, id) do
      nil -> id
      src -> resolve_alias_root(src, alias_map)
    end
  end

  defp find_free_offset([], cursor, _bytes), do: cursor

  defp find_free_offset([{s, e} | rest], cursor, bytes) do
    if cursor + bytes <= s do
      cursor
    else
      find_free_offset(rest, max(cursor, e), bytes)
    end
  end

  defp stage_writes({:fused_elem, st}), do: [st.out_node]
  defp stage_writes({:view_alias, _st}), do: []
  defp stage_writes({:rms_norm, st}), do: [st.out_node]
  defp stage_writes({:softmax, st}), do: [st.out_node]
  defp stage_writes({:flash_attention, st}), do: [st.out_node]
  defp stage_writes({:reduce, st}), do: [st.out_node]
  defp stage_writes({:dot, st}), do: [st.out_node]
  defp stage_writes({:dot_fused, st}), do: [st.out_node]
  defp stage_writes({:transpose, st}), do: [st.out_node]
  defp stage_writes({:slice, st}), do: [st.out_node]
  defp stage_writes({:concatenate, st}), do: [st.out_node]
  defp stage_writes({:custom_kernel, st}), do: st.outputs

  defp stage_reads({:fused_elem, st}), do: st.inputs
  defp stage_reads({:view_alias, st}), do: [st.src]
  defp stage_reads({:rms_norm, st}), do: [st.input | if(st.gamma, do: [st.gamma], else: [])]
  defp stage_reads({:softmax, st}), do: [st.input | if(st.mask, do: [st.mask], else: [])]
  defp stage_reads({:flash_attention, st}), do: [st.q, st.k, st.v]
  defp stage_reads({:reduce, st}), do: [st.input]
  defp stage_reads({:dot, st}), do: [st.lhs, st.rhs]

  defp stage_reads({:dot_fused, st}) do
    extra = Enum.reject(st.epilogue.inputs, &(&1 == st.dot.out_node))
    [st.dot.lhs, st.dot.rhs | extra]
  end

  defp stage_reads({:transpose, st}), do: [st.input]
  defp stage_reads({:slice, st}), do: [st.input]
  defp stage_reads({:concatenate, st}), do: Enum.map(st.inputs, & &1.id)
  defp stage_reads({:custom_kernel, st}), do: st.inputs

  defp uses_linalg_matmul?(graph) do
    Enum.any?(graph.stages, fn
      {:dot, st} ->
        simple_float_gemm?(st) or fast_loop_batched_gemm?(st) or dynamic_batch_float_gemm?(st)

      {:dot_fused, _} ->
        true

      _ ->
        false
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
      {:dot, st} ->
        batched_float_gemm?(st) and
          (not fast_loop_batched_gemm?(st) or dynamic_batch_float_gemm?(st))

      _ ->
        false
    end)
  end

  defp uses_flash_attention?(graph) do
    Enum.any?(graph.stages, &match?({:flash_attention, _}, &1))
  end

  defp flash_attention_masks(graph) do
    graph.stages
    |> Enum.flat_map(fn
      {:flash_attention, %{mask_kind: :causal}} -> ["CausalMask"]
      {:flash_attention, %{mask_kind: :none}} -> ["NullMask"]
      _ -> []
    end)
    |> Enum.uniq()
    |> Enum.sort()
  end

  defp dynamic_batch_float_gemm?(st) do
    if batched_float_gemm?(st) do
      dims1 = Tuple.to_list(st.lhs_shape)
      nb = length(st.b1)
      batch_total = dims1 |> Enum.take(nb) |> Enum.reduce(1, &SymDim.mul(&2, &1))
      not SymDim.static_int?(batch_total)
    else
      false
    end
  end

  defp fast_loop_batched_gemm?(st) do
    if batched_float_gemm?(st) do
      dims1 = Tuple.to_list(st.lhs_shape)
      dims2 = Tuple.to_list(st.rhs_shape)
      nb = length(st.b1)
      batch_total = dims1 |> Enum.take(nb) |> Enum.reduce(1, &SymDim.mul(&2, &1))
      m = Enum.at(dims1, nb)
      n = Enum.at(dims2, nb + 1)
      mn = SymDim.mul(m, n)

      SymDim.static_int?(batch_total) and batch_total <= 64 and
        (not SymDim.static_int?(mn) or SymDim.static_gte?(mn, 16_384))
    else
      false
    end
  end

  defp uses_shared_memory?(graph) do
    Enum.any?(graph.stages, fn
      {:softmax, _} -> true
      {:rms_norm, _} -> true
      {:reduce, st} -> block_parallel_reduce?(st)
      _ -> false
    end)
  end

  defp block_parallel_reduce?(st) do
    in_dims = Tuple.to_list(st.input_shape)
    rank = length(in_dims)
    red_axes = st.axes
    contiguous_suffix? = red_axes == Enum.to_list((rank - length(red_axes))..(rank - 1)//1)
    red_size = red_axes |> Enum.map(&Enum.at(in_dims, &1)) |> Enum.reduce(1, &SymDim.mul(&2, &1))
    not SymDim.static_eq?(st.size, 0) and contiguous_suffix? and SymDim.static_gte?(red_size, 32)
  end

  defp emit_state_struct do
    """
    struct _DfmGpuState(Movable):
        var _dummy: Int64

        def __init__(out self, ctx: DeviceContext) raises:
            _ = ctx
            self._dummy = 0
    """
    |> String.trim_trailing()
  end

  defp emit_lifecycle_entry(graph, launch_stmts, scratch) do
    in_views =
      Enum.map_join(graph.inputs, "\n", fn inp ->
        dt = Types.mojo_dtype(inp.type)
        sc = Types.mojo_scalar(inp.type)
        cnt = SymDim.to_mojo_int(SymDim.max_one(inp.size))

        """
                var _raw_in_#{inp.node_id} = Pointer[DeviceBuffer[DType.uint8], MutAnyOrigin](unsafe_from_address=Int(dev_ins[unsafe_offset=#{inp.slot}]))
                var d_#{inp.node_id} = DeviceBuffer[#{dt}](ctx[], _raw_in_#{inp.node_id}[].unsafe_ptr().unsafe_bitcast[#{sc}](), #{cnt}, owning=False)
        """
        |> String.trim_trailing()
      end)

    out_views =
      Enum.map_join(graph.outputs, "\n", fn out ->
        dt = Types.mojo_dtype(out.type)
        sc = Types.mojo_scalar(out.type)
        cnt = SymDim.to_mojo_int(SymDim.max_one(out.size))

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
        dt = Types.mojo_dtype(out.type)
        sc = Types.mojo_scalar(out.type)
        cnt = SymDim.to_mojo_int(SymDim.max_one(out.size))

        "        var d_#{out.node_id} = DeviceBuffer[#{dt}](ctx[], _raw_out_#{out.slot}[].unsafe_ptr().unsafe_bitcast[#{sc}](), #{cnt}, owning=False)"
      end)

    scratch_bind =
      if not SymDim.static_eq?(scratch.total_bytes, 0) do
        """
                var _raw_scratch = Pointer[DeviceBuffer[DType.uint8], MutAnyOrigin](unsafe_from_address=Int(scratch_addr))
                var _sptr = _raw_scratch[].unsafe_ptr()
        """
        |> String.trim_trailing()
      else
        "        _ = scratch_addr"
      end

    temp_views =
      Enum.map_join(graph.temp_buffers, "\n", fn tmp ->
        dt = Types.mojo_dtype(tmp.type)
        sc = Types.mojo_scalar(tmp.type)
        cnt = SymDim.to_mojo_int(SymDim.max_one(tmp.size))
        off = SymDim.to_mojo_int(Map.fetch!(scratch.temp_offsets, tmp.node_id))

        "        var d_#{tmp.node_id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{off}).unsafe_bitcast[#{sc}](), #{cnt}, owning=False)"
      end)

    launches =
      launch_stmts
      |> Enum.reject(&(&1 == ""))
      |> Enum.join("\n")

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
            ["        out_#{out.slot}.enqueue_copy_from(d_#{out.node_id})"]

          true ->
            [
              "        if #{SymDim.to_mojo_int(out.size)} > 0:\n            out_#{out.slot}.enqueue_copy_from(d_#{out.node_id})"
            ]
        end
      end)
      |> Enum.join("\n")

    body_sections =
      [
        in_views,
        out_views,
        primary_out_aliases,
        scratch_bind,
        temp_views,
        launches,
        extra_d2d_copies,
        "        if do_sync != 0:\n            ctx[].synchronize()"
      ]
      |> Enum.reject(&(&1 == ""))

    used_dims = body_sections |> Enum.join("\n") |> Ops.used_dim_indices()

    dim_header =
      case used_dims do
        [] ->
          ["        _ = dims_ptr", "        _ = num_dims"]

        idxs ->
          ["        _ = num_dims"] ++
            Enum.map(idxs, fn i -> "        var _dim_#{i} = dims_ptr[unsafe_offset=#{i}]" end)
      end

    exec_body =
      (["        _ = st"] ++ dim_header ++ body_sections)
      |> Enum.join("\n")

    """
    @export("dfm_gpu_init")
    def dfm_gpu_init(ctx_addr: UInt64) abi("C") -> UInt64:
        try:
            var ctx = Pointer[DeviceContext, MutAnyOrigin](unsafe_from_address=Int(ctx_addr))
            var p = alloc(Layout[_DfmGpuState](count=1)).unsafe_leak()
            p.unsafe_write(_DfmGpuState(ctx[]))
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
        dims_ptr: Pointer[Int64, MutAnyOrigin],
        num_dims: Int64,
        do_sync: c_int,
    ) abi("C") -> c_int:
        try:
            var ctx = Pointer[DeviceContext, MutAnyOrigin](unsafe_from_address=Int(ctx_addr))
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

  ## Stage Kernel Emitters

  defp emit_stage_kernel({:fused_elem, st}, all_nodes, _scratch) do
    cond do
      SymDim.static_eq?(st.size, 0) ->
        {"", ""}

      st.simd? and SymDim.divisible_by?(st.size, @vec_width) and
          (not SymDim.static_int?(st.size) or SymDim.static_gte?(st.size, @vec_width)) ->
        emit_fused_elem_vec4(st, all_nodes)

      true ->
        emit_fused_elem_scalar(st, all_nodes)
    end
  end

  defp emit_stage_kernel({:view_alias, st}, _all_nodes, _scratch) do
    dt = Types.mojo_dtype(st.type)
    cnt = SymDim.to_mojo_int(SymDim.max_one(st.size))

    launch =
      "        var d_#{st.out_node} = DeviceBuffer[#{dt}](ctx[], d_#{st.src}.unsafe_ptr(), #{cnt}, owning=False)"

    {"", launch}
  end

  defp emit_stage_kernel({:rms_norm, st}, _all_nodes, _scratch) do
    emit_gpu_rms_norm(st)
  end

  defp emit_stage_kernel({:softmax, st}, _all_nodes, _scratch) do
    emit_gpu_softmax(st)
  end

  defp emit_stage_kernel({:flash_attention, st}, _all_nodes, scratch) do
    emit_gpu_flash_attention(st, scratch)
  end

  defp emit_stage_kernel({:reduce, st}, _all_nodes, _scratch) do
    cond do
      SymDim.static_eq?(st.size, 0) ->
        {"", ""}

      block_parallel_reduce?(st) ->
        emit_gpu_reduce_block(st)

      true ->
        emit_gpu_reduce_scalar(st)
    end
  end

  defp emit_stage_kernel({:dot, st}, _all_nodes, _scratch) do
    cond do
      simple_float_gemm?(st) -> emit_linalg_gemm_2d(st)
      batched_float_gemm?(st) -> emit_linalg_batched_gemm(st)
      simple_gemm?(st) -> emit_gpu_gemm_2d_fallback(st)
      batched_gemm?(st) -> emit_gpu_batched_gemm_fallback(st)
      true -> emit_gpu_general_dot(st)
    end
  end

  defp emit_stage_kernel({:dot_fused, st}, all_nodes, _scratch) do
    emit_linalg_gemm_2d_fused(st, all_nodes)
  end

  defp emit_stage_kernel({:transpose, st}, _all_nodes, _scratch) do
    emit_gpu_transpose(st)
  end

  defp emit_stage_kernel({:slice, st}, _all_nodes, _scratch) do
    emit_gpu_slice(st)
  end

  defp emit_stage_kernel({:concatenate, st}, _all_nodes, _scratch) do
    emit_gpu_concatenate(st)
  end

  defp emit_stage_kernel({:custom_kernel, st}, all_nodes, _scratch) do
    emit_gpu_custom_kernel(st, all_nodes)
  end

  defp with_dim_params(base_params, base_args, body_code) do
    dims = Ops.used_dim_indices(body_code)
    dim_params = Enum.map(dims, fn i -> "    _dim_#{i}: Int64," end)
    dim_args = Enum.map(dims, fn i -> "_dim_#{i}" end)
    {base_params ++ dim_params, base_args ++ dim_args}
  end

  defp guard_launch(launch, exprs) when is_list(exprs) do
    needed =
      exprs
      |> Enum.reject(&SymDim.always_positive?/1)
      |> Enum.uniq()

    case needed do
      [] ->
        launch

      list ->
        cond_str = Enum.map_join(list, " and ", fn e -> "#{SymDim.to_mojo_int(e)} > 0" end)

        indented =
          launch
          |> String.split("\n")
          |> Enum.map_join("\n", &("    " <> &1))

        "        if #{cond_str}:\n#{indented}"
    end
  end

  defp emit_gpu_reduce_block(st) do
    kname = "_gpu_stage_#{st.id}"
    in_dims = Tuple.to_list(st.input_shape)
    red_size = st.axes |> Enum.map(&Enum.at(in_dims, &1)) |> Enum.reduce(1, &SymDim.mul(&2, &1))
    tpb = prev_pow2(min(256, red_size))

    out_dtype = Types.mojo_dtype(st.type)
    in_sc = Types.mojo_scalar(st.input_type)
    out_sc = Types.mojo_scalar(st.type)

    cast_elem = fn expr ->
      if st.input_type == st.type, do: expr, else: "(#{expr}).cast[#{out_dtype}]()"
    end

    first_val = cast_elem.("b_in[unsafe_offset=_base + _tid]")
    next_val = cast_elem.("b_in[unsafe_offset=_base + _r]")

    update =
      case st.op do
        :sum -> "_acc += #{next_val}"
        :product -> "_acc *= #{next_val}"
        :reduce_max -> "_acc = max(_acc, #{next_val})"
        :reduce_min -> "_acc = min(_acc, #{next_val})"
      end

    combine =
      case st.op do
        :sum ->
          "_smem[unsafe_offset=_tid] = _smem[unsafe_offset=_tid] + _smem[unsafe_offset=_tid + _s]"

        :product ->
          "_smem[unsafe_offset=_tid] = _smem[unsafe_offset=_tid] * _smem[unsafe_offset=_tid + _s]"

        :reduce_max ->
          "_smem[unsafe_offset=_tid] = max(_smem[unsafe_offset=_tid], _smem[unsafe_offset=_tid + _s])"

        :reduce_min ->
          "_smem[unsafe_offset=_tid] = min(_smem[unsafe_offset=_tid], _smem[unsafe_offset=_tid + _s])"
      end

    kernel =
      """
      def #{kname}(
          b_in: Pointer[#{in_sc}, MutAnyOrigin],
          b_out: Pointer[#{out_sc}, MutAnyOrigin],
      ):
          var _o = Int(block_idx.x)
          var _tid = Int(thread_idx.x)
          var _base = _o * #{red_size}
          var _smem = stack_allocation[#{tpb}, #{out_sc}, address_space=AddressSpace.SHARED]()
          var _acc = #{first_val}
          var _r = _tid + #{tpb}
          while _r < #{red_size}:
              #{update}
              _r += #{tpb}
          _smem[unsafe_offset=_tid] = _acc
          barrier()
          var _s = #{div(tpb, 2)}
          while _s > 0:
              if _tid < _s:
                  #{combine}
              barrier()
              _s //= 2
          if _tid == 0:
              b_out[unsafe_offset=_o] = _smem[unsafe_offset=0]
      """
      |> String.trim_trailing()

    launch =
      "        ctx[].enqueue_function[#{kname}](d_#{st.input}, d_#{st.out_node}, grid_dim=#{SymDim.to_mojo_int(st.size)}, block_dim=#{tpb})"
      |> guard_launch([st.size])

    {kernel, launch}
  end

  defp emit_gpu_reduce_scalar(st) do
    kname = "_gpu_stage_#{st.id}"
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
    in_sc = Types.mojo_scalar(st.input_type)
    out_sc = Types.mojo_scalar(st.type)

    cast_elem = fn expr ->
      if st.input_type == st.type, do: expr, else: "(#{expr}).cast[#{out_dtype}]()"
    end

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

    first_val = cast_elem.("b_in[unsafe_offset=_base]")
    next_val = cast_elem.("b_in[unsafe_offset=#{elem_idx_expr}]")

    update =
      case st.op do
        :sum -> "_acc += #{next_val}"
        :product -> "_acc *= #{next_val}"
        :reduce_max -> "_acc = max(_acc, #{next_val})"
        :reduce_min -> "_acc = min(_acc, #{next_val})"
      end

    body =
      """
          var _o = Int(block_idx.x * block_dim.x + thread_idx.x)
          if _o < #{SymDim.to_mojo_int(st.size)}:
              var _base = #{base_expr}
              var _acc = #{first_val}
              for _r in range(1, #{SymDim.to_mojo_int(red_size)}):
                  #{update}
              b_out[unsafe_offset=_o] = _acc
      """
      |> String.trim_trailing()

    {params, call_args} =
      with_dim_params(
        [
          "    b_in: Pointer[#{in_sc}, MutAnyOrigin],",
          "    b_out: Pointer[#{out_sc}, MutAnyOrigin],"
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

    grid = SymDim.to_mojo_int(SymDim.ceil_div(st.size, @block_1d))

    launch =
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=#{@block_1d})"
      |> guard_launch([st.size])

    {kernel, launch}
  end

  defp emit_gpu_transpose(st) do
    kname = "_gpu_stage_#{st.id}"
    sc = Types.mojo_scalar(st.type)
    out_dims = Tuple.to_list(st.out_shape)
    rank = length(out_dims)
    out_strides = Types.row_major_strides(st.out_shape)
    in_strides = Types.row_major_strides(st.input_shape)

    src_terms =
      st.axes
      |> Enum.with_index()
      |> Enum.map(fn {in_ax, out_ax} ->
        c = Ops.coord_expr("_o", out_ax, out_dims, out_strides)
        s = Enum.at(in_strides, in_ax)
        if SymDim.static_eq?(s, 1), do: c, else: "(#{c}) * #{SymDim.to_mojo_int(s)}"
      end)

    src_expr = if src_terms == [], do: "0", else: Enum.join(src_terms, " + ")

    # Vectorize 128-bit float4 copy whenever the innermost axis stays contiguous, static, and divisible by 4.
    last_out = List.last(out_dims)

    vec4_inner? =
      rank >= 2 and List.last(st.axes) == rank - 1 and
        SymDim.static_int?(last_out) and rem(last_out, @vec_width) == 0 and
        SymDim.divisible_by?(st.size, @vec_width) and not SymDim.static_eq?(st.size, 0)

    if vec4_inner? do
      {:ok, n_vecs} = SymDim.div_exact(st.size, @vec_width)
      grid = SymDim.to_mojo_int(SymDim.ceil_div(n_vecs, @block_1d))

      body =
        """
            var _o = Int(block_idx.x * block_dim.x + thread_idx.x) * #{@vec_width}
            if _o < #{SymDim.to_mojo_int(st.size)}:
                b_out.unsafe_store[width=#{@vec_width}](_o, b_in.unsafe_load[width=#{@vec_width}](#{src_expr}))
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
            if _o < #{SymDim.to_mojo_int(st.size)}:
                b_out[unsafe_offset=_o] = b_in[unsafe_offset=#{src_expr}]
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

      grid = SymDim.to_mojo_int(SymDim.ceil_div(st.size, @block_1d))

      launch =
        "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=#{@block_1d})"
        |> guard_launch([st.size])

      {kernel, launch}
    end
  end

  defp emit_gpu_slice(st) do
    kname = "_gpu_stage_#{st.id}"
    sc = Types.mojo_scalar(st.type)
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

    body =
      """
          var _o = Int(block_idx.x * block_dim.x + thread_idx.x)
          if _o < #{SymDim.to_mojo_int(st.size)}:
              b_out[unsafe_offset=_o] = b_in[unsafe_offset=#{src_expr}]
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

    grid = SymDim.to_mojo_int(SymDim.ceil_div(st.size, @block_1d))

    launch =
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=#{@block_1d})"
      |> guard_launch([st.size])

    {kernel, launch}
  end

  defp emit_gpu_concatenate(st) do
    out_strides = Types.row_major_strides(st.out_shape)
    axis = st.axis
    out_dtype = Types.mojo_dtype(st.type)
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
            do: "b_in[unsafe_offset=_i]",
            else: "(b_in[unsafe_offset=_i]).cast[#{out_dtype}]()"

        body =
          """
              var _i = Int(block_idx.x * block_dim.x + thread_idx.x)
              if _i < #{SymDim.to_mojo_int(in_size)}:
                  b_out[unsafe_offset=#{dst_expr}] = #{val_expr}
          """
          |> String.trim_trailing()

        {params, call_args} =
          with_dim_params(
            [
              "    b_in: Pointer[#{in_sc}, MutAnyOrigin],",
              "    b_out: Pointer[#{out_sc}, MutAnyOrigin],"
            ],
            ["d_#{inp.id}", "d_#{st.out_node}"],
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

        grid = SymDim.to_mojo_int(SymDim.ceil_div(in_size, @block_1d))

        launch =
          "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=#{@block_1d})"
          |> guard_launch([in_size])

        {{kernel, launch}, SymDim.add(axis_offset, axis_len)}
      end)

    {ks, ls} = Enum.unzip(pairs)
    {Enum.join(ks, "\n\n"), Enum.join(ls, "\n")}
  end

  ## Fused Block-Parallel GPU RMSNorm / L2Norm & Masked Softmax Kernels

  defp emit_gpu_rms_norm(st) do
    kname = "_gpu_stage_#{st.id}"
    rows = st.rows
    cols = st.cols
    denom_lit = Types.format_literal(st.denom, {:f, 32})
    eps_lit = Types.format_literal(st.eps, {:f, 32})

    {params, dev_args} =
      if st.gamma do
        {"""
             b_in: Pointer[Float32, MutAnyOrigin],
             b_gamma: Pointer[Float32, MutAnyOrigin],
             b_out: Pointer[Float32, MutAnyOrigin],
         """
         |> String.trim_trailing(), "d_#{st.input}, d_#{st.gamma}, d_#{st.out_node}"}
      else
        {"""
             b_in: Pointer[Float32, MutAnyOrigin],
             b_out: Pointer[Float32, MutAnyOrigin],
         """
         |> String.trim_trailing(), "d_#{st.input}, d_#{st.out_node}"}
      end

    scale_vec4 = fn v_expr, col_expr ->
      if st.gamma do
        "(#{v_expr}) * _inv_rms * b_gamma.unsafe_load[width=4](#{col_expr})"
      else
        "(#{v_expr}) * _inv_rms"
      end
    end

    scale_scalar = fn v_expr, col_expr ->
      if st.gamma do
        "(#{v_expr}) * _inv_rms * b_gamma[unsafe_offset=#{col_expr}]"
      else
        "(#{v_expr}) * _inv_rms"
      end
    end

    cond do
      rem(cols, 4) == 0 and cols <= 1024 ->
        tpb = max(32, next_pow2(div(cols, 4)))

        kernel =
          """
          def #{kname}(
          #{params}
          ):
              var _row = Int(block_idx.x)
              var _tid = Int(thread_idx.x)
              var _base = _row * #{cols}
              var _col = _tid * 4
              var _smem = stack_allocation[#{tpb}, Float32, address_space=AddressSpace.SHARED]()
              var _v = SIMD[DType.float32, 4](0.0)
              var _sq = Float32(0.0)
              if _col < #{cols}:
                  _v = b_in.unsafe_load[width=4](_base + _col)
                  _sq = (_v * _v).reduce_add()
              _smem[unsafe_offset=_tid] = _sq
              barrier()
              var _s = #{div(tpb, 2)}
              while _s > 0:
                  if _tid < _s:
                      _smem[unsafe_offset=_tid] = _smem[unsafe_offset=_tid] + _smem[unsafe_offset=_tid + _s]
                  barrier()
                  _s //= 2
              var _inv_rms = rsqrt(_smem[unsafe_offset=0] / #{denom_lit} + #{eps_lit})
              if _col < #{cols}:
                  b_out.unsafe_store[width=4](_base + _col, #{scale_vec4.("_v", "_col")})
          """
          |> String.trim_trailing()

        launch =
          "        ctx[].enqueue_function[#{kname}](#{dev_args}, grid_dim=#{SymDim.to_mojo_int(rows)}, block_dim=#{tpb})"
          |> guard_launch([rows])

        {kernel, launch}

      rem(cols, 4) == 0 and cols <= 2048 ->
        tpb = 256

        kernel =
          """
          def #{kname}(
          #{params}
          ):
              var _row = Int(block_idx.x)
              var _tid = Int(thread_idx.x)
              var _base = _row * #{cols}
              var _c0 = _tid * 4
              var _c1 = _c0 + #{tpb * 4}
              var _smem = stack_allocation[#{tpb}, Float32, address_space=AddressSpace.SHARED]()
              var _v0 = SIMD[DType.float32, 4](0.0)
              var _v1 = SIMD[DType.float32, 4](0.0)
              var _sq = Float32(0.0)
              if _c0 < #{cols}:
                  _v0 = b_in.unsafe_load[width=4](_base + _c0)
                  _sq += (_v0 * _v0).reduce_add()
              if _c1 < #{cols}:
                  _v1 = b_in.unsafe_load[width=4](_base + _c1)
                  _sq += (_v1 * _v1).reduce_add()
              _smem[unsafe_offset=_tid] = _sq
              barrier()
              var _s = #{div(tpb, 2)}
              while _s > 0:
                  if _tid < _s:
                      _smem[unsafe_offset=_tid] = _smem[unsafe_offset=_tid] + _smem[unsafe_offset=_tid + _s]
                  barrier()
                  _s //= 2
              var _inv_rms = rsqrt(_smem[unsafe_offset=0] / #{denom_lit} + #{eps_lit})
              if _c0 < #{cols}:
                  b_out.unsafe_store[width=4](_base + _c0, #{scale_vec4.("_v0", "_c0")})
              if _c1 < #{cols}:
                  b_out.unsafe_store[width=4](_base + _c1, #{scale_vec4.("_v1", "_c1")})
          """
          |> String.trim_trailing()

        launch =
          "        ctx[].enqueue_function[#{kname}](#{dev_args}, grid_dim=#{SymDim.to_mojo_int(rows)}, block_dim=#{tpb})"
          |> guard_launch([rows])

        {kernel, launch}

      rem(cols, 4) == 0 ->
        tpb = 256

        kernel =
          """
          def #{kname}(
          #{params}
          ):
              var _row = Int(block_idx.x)
              var _tid = Int(thread_idx.x)
              var _base = _row * #{cols}
              var _smem = stack_allocation[#{tpb}, Float32, address_space=AddressSpace.SHARED]()
              var _sq = Float32(0.0)
              var _c = _tid * 4
              while _c < #{cols}:
                  var _v = b_in.unsafe_load[width=4](_base + _c)
                  _sq += (_v * _v).reduce_add()
                  _c += #{tpb * 4}
              _smem[unsafe_offset=_tid] = _sq
              barrier()
              var _s = #{div(tpb, 2)}
              while _s > 0:
                  if _tid < _s:
                      _smem[unsafe_offset=_tid] = _smem[unsafe_offset=_tid] + _smem[unsafe_offset=_tid + _s]
                  barrier()
                  _s //= 2
              var _inv_rms = rsqrt(_smem[unsafe_offset=0] / #{denom_lit} + #{eps_lit})
              _c = _tid * 4
              while _c < #{cols}:
                  var _v = b_in.unsafe_load[width=4](_base + _c)
                  b_out.unsafe_store[width=4](_base + _c, #{scale_vec4.("_v", "_c")})
                  _c += #{tpb * 4}
          """
          |> String.trim_trailing()

        launch =
          "        ctx[].enqueue_function[#{kname}](#{dev_args}, grid_dim=#{SymDim.to_mojo_int(rows)}, block_dim=#{tpb})"
          |> guard_launch([rows])

        {kernel, launch}

      true ->
        tpb = 256

        kernel =
          """
          def #{kname}(
          #{params}
          ):
              var _row = Int(block_idx.x)
              var _tid = Int(thread_idx.x)
              var _base = _row * #{cols}
              var _smem = stack_allocation[#{tpb}, Float32, address_space=AddressSpace.SHARED]()
              var _sq = Float32(0.0)
              var _c = _tid
              while _c < #{cols}:
                  var _v = b_in[unsafe_offset=_base + _c]
                  _sq += _v * _v
                  _c += #{tpb}
              _smem[unsafe_offset=_tid] = _sq
              barrier()
              var _s = #{div(tpb, 2)}
              while _s > 0:
                  if _tid < _s:
                      _smem[unsafe_offset=_tid] = _smem[unsafe_offset=_tid] + _smem[unsafe_offset=_tid + _s]
                  barrier()
                  _s //= 2
              var _inv_rms = rsqrt(_smem[unsafe_offset=0] / #{denom_lit} + #{eps_lit})
              _c = _tid
              while _c < #{cols}:
                  var _v = b_in[unsafe_offset=_base + _c]
                  b_out[unsafe_offset=_base + _c] = #{scale_scalar.("_v", "_c")}
                  _c += #{tpb}
          """
          |> String.trim_trailing()

        launch =
          "        ctx[].enqueue_function[#{kname}](#{dev_args}, grid_dim=#{SymDim.to_mojo_int(rows)}, block_dim=#{tpb})"
          |> guard_launch([rows])

        {kernel, launch}
    end
  end

  defp emit_gpu_softmax(st) do
    kname = "_gpu_stage_#{st.id}"
    rows = st.rows
    cols = st.cols
    cols_e = SymDim.to_mojo_int(cols)

    {base_params, base_args} =
      if st.mask do
        {[
           "    b_in: Pointer[Float32, MutAnyOrigin],",
           "    b_mask: Pointer[UInt8, MutAnyOrigin],",
           "    b_out: Pointer[Float32, MutAnyOrigin],"
         ], ["d_#{st.input}", "d_#{st.mask}", "d_#{st.out_node}"]}
      else
        {[
           "    b_in: Pointer[Float32, MutAnyOrigin],",
           "    b_out: Pointer[Float32, MutAnyOrigin],"
         ], ["d_#{st.input}", "d_#{st.out_node}"]}
      end

    mask_base_line =
      if st.mask do
        if st.mask_shape == st.out_shape do
          "    var _mbase = _base"
        else
          seq_rows = elem(st.out_shape, tuple_size(st.out_shape) - 2)
          "    var _mbase = (_row % #{SymDim.to_mojo_int(seq_rows)}) * #{cols_e}"
        end
      else
        nil
      end

    load_vec4 = fn col_expr ->
      raw =
        if st.scale do
          "(b_in.unsafe_load[width=4](_base + #{col_expr}) * #{Types.format_literal(st.scale, {:f, 32})})"
        else
          "b_in.unsafe_load[width=4](_base + #{col_expr})"
        end

      if st.mask do
        fill = Types.format_simd_literal(st.mask_fill, {:f, 32}, "4")
        "b_mask.unsafe_load[width=4](_mbase + #{col_expr}).ne(UInt8(0)).select(#{raw}, #{fill})"
      else
        raw
      end
    end

    load_scalar = fn col_expr ->
      raw =
        if st.scale do
          "(b_in[unsafe_offset=_base + #{col_expr}] * #{Types.format_literal(st.scale, {:f, 32})})"
        else
          "b_in[unsafe_offset=_base + #{col_expr}]"
        end

      if st.mask do
        fill = Types.format_literal(st.mask_fill, {:f, 32})
        "(#{raw} if b_mask[unsafe_offset=_mbase + #{col_expr}] != UInt8(0) else #{fill})"
      else
        raw
      end
    end

    cond do
      SymDim.static_int?(cols) and rem(cols, 4) == 0 and cols <= 1024 ->
        # Single-read register-cached softmax: reads global memory ONCE and writes ONCE!
        tpb = max(32, next_pow2(div(cols, 4)))

        header_lines =
          [
            "    comptime _LOG2E = Float32(1.4426950408889634)",
            "    var _row = Int(block_idx.x)",
            "    var _tid = Int(thread_idx.x)",
            "    var _base = _row * #{cols}",
            mask_base_line,
            "    var _col = _tid * 4"
          ]
          |> Enum.reject(&is_nil/1)
          |> Enum.join("\n")

        body =
          """
          #{header_lines}
              var _smem = stack_allocation[#{tpb}, Float32, address_space=AddressSpace.SHARED]()
              var _v = SIMD[DType.float32, 4](-3.4028234e38)
              var _lmax = Float32(-3.4028234e38)
              if _col < #{cols}:
                  _v = #{load_vec4.("_col")}
                  _lmax = _v.reduce_max()
              _smem[unsafe_offset=_tid] = _lmax
              barrier()
              var _s = #{div(tpb, 2)}
              while _s > 0:
                  if _tid < _s:
                      _smem[unsafe_offset=_tid] = max(_smem[unsafe_offset=_tid], _smem[unsafe_offset=_tid + _s])
                  barrier()
                  _s //= 2
              var _row_max = _smem[unsafe_offset=0]
              barrier()
              var _ev = SIMD[DType.float32, 4](0.0)
              var _lsum = Float32(0.0)
              if _col < #{cols}:
                  _ev = exp2((_v - _row_max) * _LOG2E)
                  _lsum = _ev.reduce_add()
              _smem[unsafe_offset=_tid] = _lsum
              barrier()
              _s = #{div(tpb, 2)}
              while _s > 0:
                  if _tid < _s:
                      _smem[unsafe_offset=_tid] = _smem[unsafe_offset=_tid] + _smem[unsafe_offset=_tid + _s]
                  barrier()
                  _s //= 2
              var _inv_sum = Float32(1.0) / _smem[unsafe_offset=0]
              if _col < #{cols}:
                  b_out.unsafe_store[width=4](_base + _col, _ev * _inv_sum)
          """
          |> String.trim_trailing()

        {params, call_args} = with_dim_params(base_params, base_args, body)

        kernel =
          """
          def #{kname}(
          #{Enum.join(params, "\n")}
          ):
          #{body}
          """
          |> String.trim_trailing()

        launch =
          "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{SymDim.to_mojo_int(rows)}, block_dim=#{tpb})"
          |> guard_launch([rows])

        {kernel, launch}

      SymDim.static_int?(cols) and rem(cols, 4) == 0 ->
        # Coalesced float4 Online Softmax with hardware exp2 for wide vocab / retrieval rows!
        tpb = if cols >= 8192, do: 512, else: 256

        header_lines =
          [
            "    comptime _LOG2E = Float32(1.4426950408889634)",
            "    var _row = Int(block_idx.x)",
            "    var _tid = Int(thread_idx.x)",
            "    var _base = _row * #{cols}",
            mask_base_line
          ]
          |> Enum.reject(&is_nil/1)
          |> Enum.join("\n")

        body =
          """
          #{header_lines}
              var _smem_max = stack_allocation[#{tpb}, Float32, address_space=AddressSpace.SHARED]()
              var _smem_sum = stack_allocation[#{tpb}, Float32, address_space=AddressSpace.SHARED]()
              var _lmax = Float32(-3.4028234e38)
              var _lsum = Float32(0.0)
              var _c = _tid * 4
              while _c < #{cols}:
                  var _v = #{load_vec4.("_c")}
                  var _vmax = _v.reduce_max()
                  if _vmax > _lmax:
                      _lsum = _lsum * exp2((_lmax - _vmax) * _LOG2E) + exp2((_v - _vmax) * _LOG2E).reduce_add()
                      _lmax = _vmax
                  else:
                      _lsum += exp2((_v - _lmax) * _LOG2E).reduce_add()
                  _c += #{tpb * 4}
              _smem_max[unsafe_offset=_tid] = _lmax
              _smem_sum[unsafe_offset=_tid] = _lsum
              barrier()
              var _s = #{div(tpb, 2)}
              while _s > 0:
                  if _tid < _s:
                      var _m1 = _smem_max[unsafe_offset=_tid]
                      var _s1 = _smem_sum[unsafe_offset=_tid]
                      var _m2 = _smem_max[unsafe_offset=_tid + _s]
                      var _s2 = _smem_sum[unsafe_offset=_tid + _s]
                      var _m = max(_m1, _m2)
                      _smem_max[unsafe_offset=_tid] = _m
                      _smem_sum[unsafe_offset=_tid] = _s1 * exp2((_m1 - _m) * _LOG2E) + _s2 * exp2((_m2 - _m) * _LOG2E)
                  barrier()
                  _s //= 2
              var _row_max = _smem_max[unsafe_offset=0]
              var _inv_sum = Float32(1.0) / _smem_sum[unsafe_offset=0]
              _c = _tid * 4
              while _c < #{cols}:
                  var _v = #{load_vec4.("_c")}
                  b_out.unsafe_store[width=4](_base + _c, exp2((_v - _row_max) * _LOG2E) * _inv_sum)
                  _c += #{tpb * 4}
          """
          |> String.trim_trailing()

        {params, call_args} = with_dim_params(base_params, base_args, body)

        kernel =
          """
          def #{kname}(
          #{Enum.join(params, "\n")}
          ):
          #{body}
          """
          |> String.trim_trailing()

        launch =
          "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{SymDim.to_mojo_int(rows)}, block_dim=#{tpb})"
          |> guard_launch([rows])

        {kernel, launch}

      true ->
        # General coalesced scalar Online Softmax for dynamic or non-multiple-of-4 row widths
        tpb = 256

        header_lines =
          [
            "    comptime _LOG2E = Float32(1.4426950408889634)",
            "    var _row = Int(block_idx.x)",
            "    var _tid = Int(thread_idx.x)",
            "    var _base = _row * #{cols_e}",
            mask_base_line
          ]
          |> Enum.reject(&is_nil/1)
          |> Enum.join("\n")

        body =
          """
          #{header_lines}
              var _smem_max = stack_allocation[#{tpb}, Float32, address_space=AddressSpace.SHARED]()
              var _smem_sum = stack_allocation[#{tpb}, Float32, address_space=AddressSpace.SHARED]()
              var _lmax = Float32(-3.4028234e38)
              var _lsum = Float32(0.0)
              var _c = _tid
              while _c < #{cols_e}:
                  var _v = #{load_scalar.("_c")}
                  if _v > _lmax:
                      _lsum = _lsum * exp2((_lmax - _v) * _LOG2E) + Float32(1.0)
                      _lmax = _v
                  else:
                      _lsum += exp2((_v - _lmax) * _LOG2E)
                  _c += #{tpb}
              _smem_max[unsafe_offset=_tid] = _lmax
              _smem_sum[unsafe_offset=_tid] = _lsum
              barrier()
              var _s = #{div(tpb, 2)}
              while _s > 0:
                  if _tid < _s:
                      var _m1 = _smem_max[unsafe_offset=_tid]
                      var _s1 = _smem_sum[unsafe_offset=_tid]
                      var _m2 = _smem_max[unsafe_offset=_tid + _s]
                      var _s2 = _smem_sum[unsafe_offset=_tid + _s]
                      var _m = max(_m1, _m2)
                      _smem_max[unsafe_offset=_tid] = _m
                      _smem_sum[unsafe_offset=_tid] = _s1 * exp2((_m1 - _m) * _LOG2E) + _s2 * exp2((_m2 - _m) * _LOG2E)
                  barrier()
                  _s //= 2
              var _row_max = _smem_max[unsafe_offset=0]
              var _inv_sum = Float32(1.0) / _smem_sum[unsafe_offset=0]
              _c = _tid
              while _c < #{cols_e}:
                  var _v = #{load_scalar.("_c")}
                  b_out[unsafe_offset=_base + _c] = exp2((_v - _row_max) * _LOG2E) * _inv_sum
                  _c += #{tpb}
          """
          |> String.trim_trailing()

        {params, call_args} = with_dim_params(base_params, base_args, body)

        kernel =
          """
          def #{kname}(
          #{Enum.join(params, "\n")}
          ):
          #{body}
          """
          |> String.trim_trailing()

        launch =
          "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{SymDim.to_mojo_int(rows)}, block_dim=#{tpb})"
          |> guard_launch([rows, cols])

        {kernel, launch}
    end
  end

  defp emit_gpu_flash_attention(%{layout: :shd} = st, _scratch) do
    mask_ctor = if st.mask_kind == :causal, do: "CausalMask()", else: "NullMask()"
    scale_lit = Types.format_literal(st.scale, {:f, 32})
    layout = SymDim.to_mojo_row_major([1, st.seq, st.heads, st.head_dim])

    launch =
      """
              var _faq_#{st.id} = TileTensor(d_#{st.q}, #{layout})
              var _fak_#{st.id} = TileTensor(d_#{st.k}, #{layout})
              var _fav_#{st.id} = TileTensor(d_#{st.v}, #{layout})
              var _fao_#{st.id} = TileTensor(d_#{st.out_node}, #{layout})
              flash_attention(_fao_#{st.id}, _faq_#{st.id}, _fak_#{st.id}, _fav_#{st.id}, #{mask_ctor}, #{scale_lit}, ctx[])
      """
      |> String.trim_trailing()
      |> guard_launch([st.seq])

    {"", launch}
  end

  defp emit_gpu_flash_attention(%{layout: :hsd} = st, scratch) do
    # Input layout: q [H, S, D], k_t [H, D, S], v [H, S, D] -> out [H, S, D]
    {q_off, k_off, v_off, o_off} = Map.fetch!(scratch.fa_offsets, st.id)
    mask_ctor = if st.mask_kind == :causal, do: "CausalMask()", else: "NullMask()"
    scale_lit = Types.format_literal(st.scale, {:f, 32})
    s = st.seq
    h = st.heads
    d = st.head_dim
    total = st.size
    {:ok, n_vecs} = SymDim.div_exact(total, 4)
    grid_vec = SymDim.to_mojo_int(SymDim.ceil_div(n_vecs, @block_1d))
    grid_sc = SymDim.to_mojo_int(SymDim.ceil_div(total, @block_1d))
    total_e = SymDim.to_mojo_int(total)
    s_e = SymDim.to_mojo_int(s)
    sd_e = SymDim.to_mojo_int(SymDim.mul(s, d))
    layout = SymDim.to_mojo_row_major([1, s, h, d])

    k_hsd_to_shd = "_gpu_fa_hsd2shd_#{st.id}"
    k_hds_to_shd = "_gpu_fa_hds2shd_#{st.id}"
    k_shd_to_hsd = "_gpu_fa_shd2hsd_#{st.id}"

    ptr_params = [
      "    src: Pointer[Float32, MutAnyOrigin],",
      "    dst: Pointer[Float32, MutAnyOrigin],"
    ]

    b1 =
      """
          var _o = Int(block_idx.x * block_dim.x + thread_idx.x) * 4
          if _o < #{total_e}:
              var _si = _o // #{h * d}
              var _rem = _o % #{h * d}
              var _hi = _rem // #{d}
              var _di = _rem % #{d}
              dst.unsafe_store[width=4](_o, src.unsafe_load[width=4]((_hi * #{s_e} + _si) * #{d} + _di))
      """
      |> String.trim_trailing()

    {p1, a1_q} = with_dim_params(ptr_params, ["d_#{st.q}", "_dfaq_#{st.id}"], b1)
    {_, a1_v} = with_dim_params(ptr_params, ["d_#{st.v}", "_dfav_#{st.id}"], b1)

    b2 =
      """
          var _o = Int(block_idx.x * block_dim.x + thread_idx.x)
          if _o < #{total_e}:
              var _si = _o // #{h * d}
              var _rem = _o % #{h * d}
              var _hi = _rem // #{d}
              var _di = _rem % #{d}
              dst[unsafe_offset=_o] = src[unsafe_offset=(_hi * #{d} + _di) * #{s_e} + _si]
      """
      |> String.trim_trailing()

    {p2, a2} = with_dim_params(ptr_params, ["d_#{st.k}", "_dfak_#{st.id}"], b2)

    b3 =
      """
          var _o = Int(block_idx.x * block_dim.x + thread_idx.x) * 4
          if _o < #{total_e}:
              var _hi = _o // #{sd_e}
              var _rem = _o % #{sd_e}
              var _si = _rem // #{d}
              var _di = _rem % #{d}
              dst.unsafe_store[width=4](_o, src.unsafe_load[width=4]((_si * #{h} + _hi) * #{d} + _di))
      """
      |> String.trim_trailing()

    {p3, a3} = with_dim_params(ptr_params, ["_dfao_#{st.id}", "d_#{st.out_node}"], b3)

    kernels =
      """
      def #{k_hsd_to_shd}(
      #{Enum.join(p1, "\n")}
      ):
      #{b1}

      def #{k_hds_to_shd}(
      #{Enum.join(p2, "\n")}
      ):
      #{b2}

      def #{k_shd_to_hsd}(
      #{Enum.join(p3, "\n")}
      ):
      #{b3}
      """
      |> String.trim_trailing()

    total_cnt = SymDim.to_mojo_int(SymDim.max_one(total))

    launch =
      """
              var _dfaq_#{st.id} = DeviceBuffer[DType.float32](ctx[], _sptr.unsafe_offset(#{SymDim.to_mojo_int(q_off)}).unsafe_bitcast[Float32](), #{total_cnt}, owning=False)
              var _dfak_#{st.id} = DeviceBuffer[DType.float32](ctx[], _sptr.unsafe_offset(#{SymDim.to_mojo_int(k_off)}).unsafe_bitcast[Float32](), #{total_cnt}, owning=False)
              var _dfav_#{st.id} = DeviceBuffer[DType.float32](ctx[], _sptr.unsafe_offset(#{SymDim.to_mojo_int(v_off)}).unsafe_bitcast[Float32](), #{total_cnt}, owning=False)
              var _dfao_#{st.id} = DeviceBuffer[DType.float32](ctx[], _sptr.unsafe_offset(#{SymDim.to_mojo_int(o_off)}).unsafe_bitcast[Float32](), #{total_cnt}, owning=False)
              ctx[].enqueue_function[#{k_hsd_to_shd}](#{Enum.join(a1_q, ", ")}, grid_dim=#{grid_vec}, block_dim=#{@block_1d})
              ctx[].enqueue_function[#{k_hds_to_shd}](#{Enum.join(a2, ", ")}, grid_dim=#{grid_sc}, block_dim=#{@block_1d})
              ctx[].enqueue_function[#{k_hsd_to_shd}](#{Enum.join(a1_v, ", ")}, grid_dim=#{grid_vec}, block_dim=#{@block_1d})
              var _faq_#{st.id} = TileTensor(_dfaq_#{st.id}, #{layout})
              var _fak_#{st.id} = TileTensor(_dfak_#{st.id}, #{layout})
              var _fav_#{st.id} = TileTensor(_dfav_#{st.id}, #{layout})
              var _fao_#{st.id} = TileTensor(_dfao_#{st.id}, #{layout})
              flash_attention(_fao_#{st.id}, _faq_#{st.id}, _fak_#{st.id}, _fav_#{st.id}, #{mask_ctor}, #{scale_lit}, ctx[])
              ctx[].enqueue_function[#{k_shd_to_hsd}](#{Enum.join(a3, ", ")}, grid_dim=#{grid_vec}, block_dim=#{@block_1d})
      """
      |> String.trim_trailing()
      |> guard_launch([s])

    {kernels, launch}
  end

  defp emit_gpu_custom_kernel(st, all_nodes) do
    spec = st.spec

    {kernel_def, kname} =
      if is_binary(spec.gpu) do
        kn = "_dfm_custom_gpu_#{st.id}_#{spec.gpu_symbol}"
        {Ops.rename_mojo_def(spec.gpu, spec.gpu_symbol, kn), kn}
      else
        {"", nil}
      end

    launch =
      if is_binary(spec.gpu_launch) do
        view_bind = fn var_name, nid ->
          node = Map.fetch!(all_nodes, nid)
          dt = Types.mojo_dtype(node.type)
          cnt = SymDim.to_mojo_int(SymDim.max_one(Types.shape_size(node.shape)))

          "            var #{var_name} = DeviceBuffer[#{dt}](ctx[], d_#{nid}.unsafe_ptr(), #{cnt}, owning=False)"
        end

        in_binds =
          st.inputs
          |> Enum.with_index()
          |> Enum.map(fn {nid, idx} -> view_bind.("in_#{idx}", nid) end)

        out_binds =
          st.outputs
          |> Enum.with_index()
          |> Enum.map(fn {nid, idx} -> view_bind.("out_#{idx}", nid) end)

        dyn_binds =
          spec.dynamic_args
          |> Enum.with_index()
          |> Enum.map(fn {arg, idx} ->
            "            var dyn_#{idx}: Int64 = #{SymDim.to_mojo_i64(arg)}"
          end)

        raw_launch =
          if is_binary(kname) do
            String.replace(spec.gpu_launch, spec.gpu_symbol, kname)
          else
            spec.gpu_launch
          end

        launch_lines =
          raw_launch
          |> String.trim()
          |> String.split("\n")
          |> Enum.map(&("            " <> &1))

        Enum.join(
          ["        if True:"] ++ in_binds ++ out_binds ++ dyn_binds ++ launch_lines,
          "\n"
        )
      else
        dyn_args = Enum.map(spec.dynamic_args, &SymDim.to_mojo_i64/1)
        dev_args = Enum.join(Enum.map(st.inputs ++ st.outputs, &"d_#{&1}") ++ dyn_args, ", ")
        {grid_str, grid_exprs} = format_gpu_dim(spec.grid_dim)
        {block_str, _block_exprs} = format_gpu_dim(spec.block_dim)

        smem_opt =
          if is_integer(spec.shared_mem_bytes) and spec.shared_mem_bytes > 0 do
            ", shared_mem_bytes=#{spec.shared_mem_bytes}"
          else
            ""
          end

        "        ctx[].enqueue_function[#{kname}](#{dev_args}, grid_dim=#{grid_str}, block_dim=#{block_str}#{smem_opt})"
        |> guard_launch(grid_exprs)
      end

    {kernel_def, launch}
  end

  defp format_gpu_dim({:ceil_div, n, d}) do
    expr = SymDim.ceil_div(n, d)
    {SymDim.to_mojo_int(expr), [expr]}
  end

  defp format_gpu_dim({x, y}) do
    ex = normalize_gpu_dim_elem(x)
    ey = normalize_gpu_dim_elem(y)
    {"(#{SymDim.to_mojo_int(ex)}, #{SymDim.to_mojo_int(ey)})", [ex, ey]}
  end

  defp format_gpu_dim({x, y, z}) do
    ex = normalize_gpu_dim_elem(x)
    ey = normalize_gpu_dim_elem(y)
    ez = normalize_gpu_dim_elem(z)

    {"(#{SymDim.to_mojo_int(ex)}, #{SymDim.to_mojo_int(ey)}, #{SymDim.to_mojo_int(ez)})",
     [ex, ey, ez]}
  end

  defp format_gpu_dim(elem) do
    ex = normalize_gpu_dim_elem(elem)
    {SymDim.to_mojo_int(ex), [ex]}
  end

  defp normalize_gpu_dim_elem({:ceil_div, n, d}), do: SymDim.ceil_div(n, d)
  defp normalize_gpu_dim_elem(other), do: other

  defp next_pow2(n) when n <= 1, do: 1
  defp next_pow2(n), do: do_next_pow2(1, n)
  defp do_next_pow2(p, n) when p >= n, do: p
  defp do_next_pow2(p, n), do: do_next_pow2(p * 2, n)

  defp prev_pow2(n) when n <= 1, do: 1
  defp prev_pow2(n), do: do_prev_pow2(1, n)
  defp do_prev_pow2(p, n) when p * 2 > n, do: p
  defp do_prev_pow2(p, n), do: do_prev_pow2(p * 2, n)

  ## Fused Elementwise GPU Kernels (Vectorized float4 & Scalar)

  defp emit_fused_elem_vec4(st, all_nodes) do
    kname = "_gpu_stage_#{st.id}"
    w_str = Integer.to_string(@vec_width)

    base_params =
      Enum.map(st.inputs, fn id ->
        sc = Types.mojo_scalar(Map.fetch!(all_nodes, id).type)
        "    b_#{id}: Pointer[#{sc}, MutAnyOrigin],"
      end) ++
        ["    b_#{st.out_node}: Pointer[#{Types.mojo_scalar(st.type)}, MutAnyOrigin],"]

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

    ext_loads =
      Enum.map(direct_ext, fn eid ->
        node = Map.fetch!(all_nodes, eid)

        expr =
          if SymDim.static_eq?(Types.shape_size(node.shape), 1) do
            "SIMD[#{Types.mojo_dtype(node.type)}, #{w_str}](b_#{eid}[unsafe_offset=0])"
          else
            "b_#{eid}.unsafe_load[width=#{w_str}](idx)"
          end

        "        var v_#{eid} = #{expr}"
      end)

    node_stmts =
      Enum.map(st.nodes, fn node ->
        expr = Ops.emit_node_expr(node, all_nodes, w_str, "idx", ref_fn, buf_fn)
        "        var v_#{node.id} = #{expr}"
      end)

    {:ok, n_vecs} = SymDim.div_exact(st.size, @vec_width)
    grid = SymDim.to_mojo_int(SymDim.ceil_div(n_vecs, @block_1d))

    body =
      """
          var idx = Int(block_idx.x * block_dim.x + thread_idx.x) * #{@vec_width}
          if idx < #{SymDim.to_mojo_int(st.size)}:
      #{Enum.join(ext_loads ++ node_stmts, "\n")}
              b_#{st.out_node}.unsafe_store[width=#{w_str}](idx, v_#{st.out_node})
      """
      |> String.trim_trailing()

    {params, call_args} =
      with_dim_params(base_params, Enum.map(st.inputs ++ [st.out_node], &"d_#{&1}"), body)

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

  defp emit_fused_elem_scalar(st, all_nodes) do
    kname = "_gpu_stage_#{st.id}"

    base_params =
      Enum.map(st.inputs, fn id ->
        sc = Types.mojo_scalar(Map.fetch!(all_nodes, id).type)
        "    b_#{id}: Pointer[#{sc}, MutAnyOrigin],"
      end) ++
        ["    b_#{st.out_node}: Pointer[#{Types.mojo_scalar(st.type)}, MutAnyOrigin],"]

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

    grid = SymDim.to_mojo_int(SymDim.ceil_div(st.size, @block_1d))

    body =
      """
          var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
          if idx < #{SymDim.to_mojo_int(st.size)}:
      #{Enum.join(ext_loads ++ node_stmts, "\n")}
              b_#{st.out_node}[unsafe_offset=idx] = v_#{st.out_node}
      """
      |> String.trim_trailing()

    {params, call_args} =
      with_dim_params(base_params, Enum.map(st.inputs ++ [st.out_node], &"d_#{&1}"), body)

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

  ## GPU MatMul / Dot (Hardware-tuned MAX linalg.matmul + Fallbacks)

  defp simple_gemm?(st) do
    tuple_size(st.lhs_shape) == 2 and tuple_size(st.rhs_shape) == 2 and
      st.c1 == [1] and st.b1 == [] and st.c2 == [0] and st.b2 == [] and
      st.lhs_type == st.type and st.rhs_type == st.type
  end

  defp simple_float_gemm?(st), do: simple_gemm?(st) and Types.float_type?(st.type)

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

  defp batched_float_gemm?(st), do: batched_gemm?(st) and Types.float_type?(st.type)

  defp emit_linalg_gemm_2d(st) do
    {m, k} = st.lhs_shape
    {_k, n} = st.rhs_shape

    launch =
      """
              var _ta_#{st.id} = TileTensor(d_#{st.lhs}, #{SymDim.to_mojo_row_major([m, k])})
              var _tb_#{st.id} = TileTensor(d_#{st.rhs}, #{SymDim.to_mojo_row_major([k, n])})
              var _tc_#{st.id} = TileTensor(d_#{st.out_node}, #{SymDim.to_mojo_row_major([m, n])})
              matmul[target="gpu"](_tc_#{st.id}, _ta_#{st.id}, _tb_#{st.id}, ctx[])
      """
      |> String.trim_trailing()
      |> guard_launch([m, k, n])

    {"", launch}
  end

  defp emit_linalg_gemm_2d_fused(st, all_nodes) do
    dot = st.dot
    {m, k} = dot.lhs_shape
    {_k, n} = dot.rhs_shape

    ptr_fn = fn id -> "_ep#{st.id}_p_#{id}" end
    {captured_ids, ep_fn_code} = Ops.emit_matmul_epilogue_fn(st, all_nodes, ptr_fn, "        ")

    ptr_binds =
      Enum.map_join(captured_ids, "\n", fn id ->
        "        var #{ptr_fn.(id)} = d_#{id}.unsafe_ptr()"
      end)

    call_block =
      """
              var _ta_#{st.id} = TileTensor(d_#{dot.lhs}, #{SymDim.to_mojo_row_major([m, k])})
              var _tb_#{st.id} = TileTensor(d_#{dot.rhs}, #{SymDim.to_mojo_row_major([k, n])})
              var _tc_#{st.id} = TileTensor(d_#{st.out_node}, #{SymDim.to_mojo_row_major([m, n])})
              matmul[target="gpu", elementwise_compute_lambda_fn=_ep_#{st.id}](_tc_#{st.id}, _ta_#{st.id}, _tb_#{st.id}, ctx[])
      """
      |> String.trim_trailing()

    launch =
      [ptr_binds, ep_fn_code, call_block]
      |> Enum.reject(&(&1 == ""))
      |> Enum.join("\n")
      |> guard_launch([m, k, n])

    {"", launch}
  end

  defp emit_linalg_batched_gemm(st) do
    dims1 = Tuple.to_list(st.lhs_shape)
    dims2 = Tuple.to_list(st.rhs_shape)
    nb = length(st.b1)
    batch_total = dims1 |> Enum.take(nb) |> Enum.reduce(1, &SymDim.mul(&2, &1))
    m = Enum.at(dims1, nb)
    k = Enum.at(dims1, nb + 1)
    n = Enum.at(dims2, nb + 1)
    dt = Types.mojo_dtype(st.type)
    sc = Types.mojo_scalar(st.type)
    bw = Types.byte_width(st.type)

    mk = SymDim.mul(m, k)
    kn = SymDim.mul(k, n)
    mn = SymDim.mul(m, n)
    mk_bytes = SymDim.to_mojo_int(SymDim.mul(mk, bw))
    kn_bytes = SymDim.to_mojo_int(SymDim.mul(kn, bw))
    mn_bytes = SymDim.to_mojo_int(SymDim.mul(mn, bw))
    mk_cnt = SymDim.to_mojo_int(SymDim.max_one(mk))
    kn_cnt = SymDim.to_mojo_int(SymDim.max_one(kn))
    mn_cnt = SymDim.to_mojo_int(SymDim.max_one(mn))
    b_e = SymDim.to_mojo_int(batch_total)

    loop_block = fn indent ->
      """
      #{indent}var _ba_#{st.id} = Int(d_#{st.lhs}.unsafe_ptr())
      #{indent}var _bb_#{st.id} = Int(d_#{st.rhs}.unsafe_ptr())
      #{indent}var _bc_#{st.id} = Int(d_#{st.out_node}.unsafe_ptr())
      #{indent}for _bi_#{st.id} in range(#{b_e}):
      #{indent}    var _va_#{st.id} = DeviceBuffer[#{dt}](ctx[], Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_ba_#{st.id} + _bi_#{st.id} * #{mk_bytes}), #{mk_cnt}, owning=False)
      #{indent}    var _vb_#{st.id} = DeviceBuffer[#{dt}](ctx[], Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_bb_#{st.id} + _bi_#{st.id} * #{kn_bytes}), #{kn_cnt}, owning=False)
      #{indent}    var _vc_#{st.id} = DeviceBuffer[#{dt}](ctx[], Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_bc_#{st.id} + _bi_#{st.id} * #{mn_bytes}), #{mn_cnt}, owning=False)
      #{indent}    matmul[target="gpu"](TileTensor(_vc_#{st.id}, #{SymDim.to_mojo_row_major([m, n])}), TileTensor(_va_#{st.id}, #{SymDim.to_mojo_row_major([m, k])}), TileTensor(_vb_#{st.id}, #{SymDim.to_mojo_row_major([k, n])}), ctx[])
      """
      |> String.trim_trailing()
    end

    bmm_block = fn indent ->
      """
      #{indent}var _ta_#{st.id} = TileTensor(d_#{st.lhs}, #{SymDim.to_mojo_row_major([batch_total, m, k])})
      #{indent}var _tb_#{st.id} = TileTensor(d_#{st.rhs}, #{SymDim.to_mojo_row_major([batch_total, k, n])})
      #{indent}var _tc_#{st.id} = TileTensor(d_#{st.out_node}, #{SymDim.to_mojo_row_major([batch_total, m, n])})
      #{indent}batched_matmul[target="gpu"](_tc_#{st.id}, _ta_#{st.id}, _tb_#{st.id}, context=ctx[])
      """
      |> String.trim_trailing()
    end

    launch =
      cond do
        dynamic_batch_float_gemm?(st) ->
          """
                  if #{b_e} <= 64:
          #{loop_block.("            ")}
                  else:
          #{bmm_block.("            ")}
          """
          |> String.trim_trailing()

        fast_loop_batched_gemm?(st) ->
          loop_block.("        ")

        true ->
          bmm_block.("        ")
      end
      |> guard_launch([batch_total, m, k, n])

    {"", launch}
  end

  defp emit_gpu_gemm_2d_fallback(st) do
    {m, k} = st.lhs_shape
    {_k, n} = st.rhs_shape
    kname = "_gpu_stage_#{st.id}"
    sc = Types.mojo_scalar(st.type)
    zero = Types.format_literal(0, st.type)
    m_e = SymDim.to_mojo_int(m)
    k_e = SymDim.to_mojo_int(k)
    n_e = SymDim.to_mojo_int(n)

    body =
      """
          var col = Int(block_idx.x * block_dim.x + thread_idx.x)
          var row = Int(block_idx.y * block_dim.y + thread_idx.y)
          if row < #{m_e} and col < #{n_e}:
              var acc = #{zero}
              var a_row = row * #{k_e}
              for kk in range(#{k_e}):
                  acc += a[unsafe_offset=a_row + kk] * b[unsafe_offset=kk * #{n_e} + col]
              c[unsafe_offset=row * #{n_e} + col] = acc
      """
      |> String.trim_trailing()

    {params, call_args} =
      with_dim_params(
        [
          "    a: Pointer[#{sc}, MutAnyOrigin],",
          "    b: Pointer[#{sc}, MutAnyOrigin],",
          "    c: Pointer[#{sc}, MutAnyOrigin],"
        ],
        ["d_#{st.lhs}", "d_#{st.rhs}", "d_#{st.out_node}"],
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

    gx = SymDim.to_mojo_int(SymDim.ceil_div(n, @tile_2d))
    gy = SymDim.to_mojo_int(SymDim.ceil_div(m, @tile_2d))

    launch =
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=(#{gx}, #{gy}), block_dim=(#{@tile_2d}, #{@tile_2d}))"
      |> guard_launch([m, n])

    {kernel, launch}
  end

  defp emit_gpu_batched_gemm_fallback(st) do
    dims1 = Tuple.to_list(st.lhs_shape)
    dims2 = Tuple.to_list(st.rhs_shape)
    nb = length(st.b1)
    batch_total = dims1 |> Enum.take(nb) |> Enum.reduce(1, &SymDim.mul(&2, &1))
    m = Enum.at(dims1, nb)
    k = Enum.at(dims1, nb + 1)
    n = Enum.at(dims2, nb + 1)
    kname = "_gpu_stage_#{st.id}"
    sc = Types.mojo_scalar(st.type)
    zero = Types.format_literal(0, st.type)
    b_e = SymDim.to_mojo_int(batch_total)
    m_e = SymDim.to_mojo_int(m)
    k_e = SymDim.to_mojo_int(k)
    n_e = SymDim.to_mojo_int(n)
    mk_e = SymDim.to_mojo_int(SymDim.mul(m, k))
    kn_e = SymDim.to_mojo_int(SymDim.mul(k, n))
    mn_e = SymDim.to_mojo_int(SymDim.mul(m, n))

    body =
      """
          var col = Int(block_idx.x * block_dim.x + thread_idx.x)
          var row = Int(block_idx.y * block_dim.y + thread_idx.y)
          var batch = Int(block_idx.z)
          if batch < #{b_e} and row < #{m_e} and col < #{n_e}:
              var acc = #{zero}
              var a_row = batch * #{mk_e} + row * #{k_e}
              var b_base = batch * #{kn_e}
              for kk in range(#{k_e}):
                  acc += a[unsafe_offset=a_row + kk] * b[unsafe_offset=b_base + kk * #{n_e} + col]
              c[unsafe_offset=batch * #{mn_e} + row * #{n_e} + col] = acc
      """
      |> String.trim_trailing()

    {params, call_args} =
      with_dim_params(
        [
          "    a: Pointer[#{sc}, MutAnyOrigin],",
          "    b: Pointer[#{sc}, MutAnyOrigin],",
          "    c: Pointer[#{sc}, MutAnyOrigin],"
        ],
        ["d_#{st.lhs}", "d_#{st.rhs}", "d_#{st.out_node}"],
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

    gx = SymDim.to_mojo_int(SymDim.ceil_div(n, @tile_2d))
    gy = SymDim.to_mojo_int(SymDim.ceil_div(m, @tile_2d))

    launch =
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=(#{gx}, #{gy}, #{b_e}), block_dim=(#{@tile_2d}, #{@tile_2d}, 1))"
      |> guard_launch([batch_total, m, n])

    {kernel, launch}
  end

  defp emit_gpu_general_dot(st) do
    kname = "_gpu_stage_#{st.id}"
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

    term = fn idx_var, ax, dims, strides, ts ->
      c = Ops.coord_expr(idx_var, ax, dims, strides)
      if SymDim.static_eq?(ts, 1), do: c, else: "(#{c}) * #{SymDim.to_mojo_int(ts)}"
    end

    lhs_base_terms =
      Enum.with_index(st.b1, &term.("_o", &2, out_dims, out_strides, Enum.at(strides1, &1))) ++
        Enum.with_index(
          free1,
          &term.("_o", nb + &2, out_dims, out_strides, Enum.at(strides1, &1))
        )

    rhs_base_terms =
      Enum.with_index(st.b2, &term.("_o", &2, out_dims, out_strides, Enum.at(strides2, &1))) ++
        Enum.with_index(
          free2,
          &term.("_o", nb + nf1 + &2, out_dims, out_strides, Enum.at(strides2, &1))
        )

    lhs_k_terms =
      Enum.with_index(st.c1, &term.("_k", &2, c_dims, c_strides, Enum.at(strides1, &1)))

    rhs_k_terms =
      Enum.with_index(st.c2, &term.("_k", &2, c_dims, c_strides, Enum.at(strides2, &1)))

    join = fn
      [] -> "0"
      l -> Enum.join(l, " + ")
    end

    out_dtype = Types.mojo_dtype(st.type)
    zero = Types.format_literal(0, st.type)
    l_sc = Types.mojo_scalar(st.lhs_type)
    r_sc = Types.mojo_scalar(st.rhs_type)
    o_sc = Types.mojo_scalar(st.type)

    l_val =
      if st.lhs_type == st.type,
        do: "a[unsafe_offset=_l_base + #{join.(lhs_k_terms)}]",
        else: "(a[unsafe_offset=_l_base + #{join.(lhs_k_terms)}]).cast[#{out_dtype}]()"

    r_val =
      if st.rhs_type == st.type,
        do: "b[unsafe_offset=_r_base + #{join.(rhs_k_terms)}]",
        else: "(b[unsafe_offset=_r_base + #{join.(rhs_k_terms)}]).cast[#{out_dtype}]()"

    body =
      """
          var _o = Int(block_idx.x * block_dim.x + thread_idx.x)
          if _o < #{SymDim.to_mojo_int(st.size)}:
              var _l_base = #{join.(lhs_base_terms)}
              var _r_base = #{join.(rhs_base_terms)}
              var _acc = #{zero}
              for _k in range(#{SymDim.to_mojo_int(c_size)}):
                  _acc += #{l_val} * #{r_val}
              c[unsafe_offset=_o] = _acc
      """
      |> String.trim_trailing()

    {params, call_args} =
      with_dim_params(
        [
          "    a: Pointer[#{l_sc}, MutAnyOrigin],",
          "    b: Pointer[#{r_sc}, MutAnyOrigin],",
          "    c: Pointer[#{o_sc}, MutAnyOrigin],"
        ],
        ["d_#{st.lhs}", "d_#{st.rhs}", "d_#{st.out_node}"],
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

    grid = SymDim.to_mojo_int(SymDim.ceil_div(st.size, @block_1d))

    launch =
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=#{@block_1d})"
      |> guard_launch([st.size])

    {kernel, launch}
  end
end
