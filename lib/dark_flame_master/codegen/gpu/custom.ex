defmodule DarkFlameMaster.Codegen.GPU.Custom do
  @moduledoc false

  alias DarkFlameMaster.{BufferPlan, SymDim, Types}
  alias DarkFlameMaster.Codegen.Ops

  import DarkFlameMaster.Codegen.GPU.Common

  defp decode_scalar_bits(bits_expr, {:f, 32}),
    do: "bitcast[DType.float32, 1](UInt32(#{bits_expr}))"

  defp decode_scalar_bits(bits_expr, {:f, 64}), do: "bitcast[DType.float64, 1](#{bits_expr})"

  defp decode_scalar_bits(bits_expr, {:f, 16}),
    do: "bitcast[DType.float16, 1](UInt16(#{bits_expr}))"

  defp decode_scalar_bits(bits_expr, {:bf, 16}),
    do: "bitcast[DType.bfloat16, 1](UInt16(#{bits_expr}))"

  defp decode_scalar_bits(bits_expr, {:s, 8}), do: "bitcast[DType.int8, 1](UInt8(#{bits_expr}))"

  defp decode_scalar_bits(bits_expr, {:s, 16}),
    do: "bitcast[DType.int16, 1](UInt16(#{bits_expr}))"

  defp decode_scalar_bits(bits_expr, {:s, 32}),
    do: "bitcast[DType.int32, 1](UInt32(#{bits_expr}))"

  defp decode_scalar_bits(bits_expr, {:s, 64}), do: "bitcast[DType.int64, 1](#{bits_expr})"
  defp decode_scalar_bits(bits_expr, {:u, 8}), do: "UInt8(#{bits_expr})"
  defp decode_scalar_bits(bits_expr, {:u, 16}), do: "UInt16(#{bits_expr})"
  defp decode_scalar_bits(bits_expr, {:u, 32}), do: "UInt32(#{bits_expr})"
  defp decode_scalar_bits(bits_expr, {:u, 64}), do: bits_expr

  @doc false
  def emit_gpu_custom_kernel(st, all_nodes, cg_ctx) do
    spec = st.spec

    case Map.get(spec, :builtin) do
      {kind, _attrs} when is_atom(kind) ->
        raise ArgumentError,
              "builtin custom kernel #{inspect(kind)} cannot be emitted by Mojo GPU codegen; re-lower with inline_builtins: true"

      _ ->
        :ok
    end

    scalar_inputs = Map.get(st, :scalar_inputs, [])
    scalar_only_ids = Map.get(cg_ctx, :scalar_only_ids, MapSet.new())

    {kernel_def, kname} =
      if is_binary(spec.gpu) do
        kn = "_dfm_custom_gpu_#{st.id}_#{spec.gpu_symbol}"
        {{:custom_def, Ops.rename_mojo_def(spec.gpu, spec.gpu_symbol, kn)}, kn}
      else
        {"", nil}
      end

    zero_stmts =
      Map.get(spec, :zero_outputs, [])
      |> Enum.flat_map(fn out_idx ->
        oid = Enum.at(st.outputs, out_idx)
        out_node = Map.fetch!(all_nodes, oid)
        nbytes = Types.byte_size(out_node.shape, out_node.type)

        cond do
          SymDim.static_eq?(nbytes, 0) ->
            []

          SymDim.always_positive?(nbytes) ->
            [
              "        ctx[].enqueue_memset(DeviceBuffer[DType.uint8](ctx[], d_#{oid}.unsafe_ptr().unsafe_bitcast[UInt8](), #{BufferPlan.to_mojo_int(nbytes)}, owning=False), UInt8(0))"
            ]

          true ->
            [
              "        if #{BufferPlan.to_mojo_int(nbytes)} > 0:\n            ctx[].enqueue_memset(DeviceBuffer[DType.uint8](ctx[], d_#{oid}.unsafe_ptr().unsafe_bitcast[UInt8](), #{BufferPlan.to_mojo_int(nbytes)}, owning=False), UInt8(0))"
            ]
        end
      end)

    {full_kernel_def, launch_core} =
      if is_binary(spec.gpu_launch) do
        view_bind = fn var_name, nid ->
          node = Map.fetch!(all_nodes, nid)
          dt = Types.buffer_dtype(node.type)

          cnt =
            BufferPlan.to_mojo_int(
              Types.buffer_elem_count(SymDim.max_one(Types.shape_size(node.shape)), node.type)
            )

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

        scalar_binds =
          scalar_inputs
          |> Enum.with_index()
          |> Enum.map(fn {sid, idx} ->
            snode = Map.fetch!(all_nodes, sid)
            sc = Types.mojo_scalar(snode.type)
            dt = Types.buffer_dtype(snode.type)

            if MapSet.member?(scalar_only_ids, sid) do
              decoded = decode_scalar_bits("_sc_bits_#{sid}", snode.type)

              """
                          var scalar_#{idx}: #{sc} = #{decoded}
                          if _sc_on_dev_#{sid} != 0:
                              var _h_sc_#{st.id}_#{idx} = alloc(Layout[#{sc}](length=1)).unsafe_leak()
                              try:
                                  ctx[].enqueue_copy(_h_sc_#{st.id}_#{idx}, DeviceBuffer[#{dt}](ctx[], _sc_ptr_#{sid}.unsafe_mut_cast[True](), 1, owning=False))
                                  ctx[].synchronize()
                                  scalar_#{idx} = _h_sc_#{st.id}_#{idx}[unsafe_offset=0]
                              finally:
                                  _h_sc_#{st.id}_#{idx}.unsafe_free()
              """
              |> String.trim_trailing()
            else
              """
                          var scalar_#{idx}: #{sc} = #{sc}(0)
                          var _h_sc_#{st.id}_#{idx} = alloc(Layout[#{sc}](length=1)).unsafe_leak()
                          try:
                              ctx[].enqueue_copy(_h_sc_#{st.id}_#{idx}, d_#{sid})
                              ctx[].synchronize()
                              scalar_#{idx} = _h_sc_#{st.id}_#{idx}[unsafe_offset=0]
                          finally:
                              _h_sc_#{st.id}_#{idx}.unsafe_free()
              """
              |> String.trim_trailing()
            end
          end)

        dyn_binds =
          spec.dynamic_args
          |> Enum.with_index()
          |> Enum.map(fn {arg, idx} ->
            "            var dyn_#{idx}: Int64 = #{BufferPlan.to_mojo_i64(arg)}"
          end)

        raw_launch =
          if is_binary(kname) do
            Regex.replace(~r/\b#{Regex.escape(spec.gpu_symbol)}\b/, spec.gpu_launch, kname)
          else
            spec.gpu_launch
          end

        header =
          Enum.join(
            ["        if True:"] ++ in_binds ++ out_binds ++ scalar_binds ++ dyn_binds,
            "\n"
          )

        indented_user = raw_launch |> String.trim() |> indent_mojo_block("            ")

        body =
          if indented_user == "" do
            header
          else
            [{:compiler, header <> "\n"}, {:user_launch, indented_user}]
          end

        {kernel_def, body}
      else
        dyn_args = Enum.map(spec.dynamic_args, &BufferPlan.to_mojo_i64/1)

        buf_args =
          Enum.map(st.inputs ++ st.outputs, fn nid ->
            dev_arg(nid, Map.fetch!(all_nodes, nid).type)
          end)

        {grid_str, grid_exprs} = format_gpu_dim(spec.grid_dim)
        {block_str, block_exprs} = format_gpu_dim(spec.block_dim)
        launch_dim_exprs = grid_exprs ++ block_exprs

        smem_opt =
          cond do
            is_nil(spec.shared_mem_bytes) or SymDim.static_eq?(spec.shared_mem_bytes, 0) ->
              ""

            true ->
              ", shared_mem_bytes=#{BufferPlan.to_mojo_int(spec.shared_mem_bytes)}"
          end

        if scalar_inputs == [] do
          dev_args = Enum.join(buf_args ++ dyn_args, ", ")

          launch_line =
            "        ctx[].enqueue_function[#{kname}](#{dev_args}, grid_dim=#{grid_str}, block_dim=#{block_str}#{smem_opt})"
            |> guard_launch(launch_dim_exprs)

          {kernel_def, launch_line}
        else
          thunk_name = "_dfm_custom_gpu_thunk_#{st.id}"
          num_scalars = length(scalar_inputs)
          pack_size = num_scalars + 1

          in_params =
            st.inputs
            |> Enum.with_index()
            |> Enum.map(fn {nid, idx} ->
              sc = Types.mojo_scalar(Map.fetch!(all_nodes, nid).type)
              "    _in_#{idx}: Pointer[#{sc}, MutAnyOrigin],"
            end)

          out_params =
            st.outputs
            |> Enum.with_index()
            |> Enum.map(fn {nid, idx} ->
              sc = Types.mojo_scalar(Map.fetch!(all_nodes, nid).type)
              "    _out_#{idx}: Pointer[#{sc}, MutAnyOrigin],"
            end)

          pack_param = ["    _sc_pack: StaticTuple[UInt64, #{pack_size}],"]

          scalar_ptr_params =
            scalar_inputs
            |> Enum.with_index()
            |> Enum.map(fn {sid, idx} ->
              sc = Types.mojo_scalar(Map.fetch!(all_nodes, sid).type)
              "    _sc_ptr_#{idx}: Pointer[#{sc}, ImmAnyOrigin],"
            end)

          dyn_params =
            spec.dynamic_args
            |> Enum.with_index()
            |> Enum.map(fn {_arg, idx} -> "    _dyn_#{idx}: Int64," end)

          scalar_selects =
            scalar_inputs
            |> Enum.with_index()
            |> Enum.map(fn {sid, idx} ->
              snode = Map.fetch!(all_nodes, sid)
              bit = Bitwise.bsl(1, idx)
              decoded = decode_scalar_bits("_sc_pack[#{idx + 1}]", snode.type)

              "    var _s_#{idx} = _sc_ptr_#{idx}[unsafe_offset=0] if (_sc_pack[0] & UInt64(#{bit})) != 0 else #{decoded}"
            end)

          fwd_args =
            Enum.map(0..(length(st.inputs) - 1)//1, &"_in_#{&1}") ++
              Enum.map(0..(length(st.outputs) - 1)//1, &"_out_#{&1}") ++
              Enum.map(0..(num_scalars - 1)//1, &"_s_#{&1}") ++
              Enum.map(0..(length(spec.dynamic_args) - 1)//1, &"_dyn_#{&1}")

          thunk_def =
            """
            def #{thunk_name}(
            #{Enum.join(in_params ++ out_params ++ pack_param ++ scalar_ptr_params ++ dyn_params, "\n")}
            ):
            #{Enum.join(scalar_selects, "\n")}
                #{kname}(#{Enum.join(fwd_args, ", ")})
            """
            |> String.trim_trailing()

          mask_terms =
            scalar_inputs
            |> Enum.with_index()
            |> Enum.map(fn {sid, idx} ->
              if MapSet.member?(scalar_only_ids, sid) do
                "(_sc_on_dev_#{sid} << UInt64(#{idx}))"
              else
                "UInt64(#{Bitwise.bsl(1, idx)})"
              end
            end)

          mask_expr = Enum.join(mask_terms, " | ")

          bits_elems =
            Enum.map(scalar_inputs, fn sid ->
              if MapSet.member?(scalar_only_ids, sid), do: "_sc_bits_#{sid}", else: "UInt64(0)"
            end)

          pack_var = "_sc_pack_#{st.id}"

          pack_init =
            "        var #{pack_var} = StaticTuple[UInt64, #{pack_size}](#{Enum.join([mask_expr | bits_elems], ", ")})"

          scalar_ptr_args =
            Enum.map(scalar_inputs, fn sid ->
              snode = Map.fetch!(all_nodes, sid)
              sc = Types.mojo_scalar(snode.type)

              if MapSet.member?(scalar_only_ids, sid) do
                "_sc_ptr_#{sid}"
              else
                "Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(d_#{sid}.unsafe_ptr()))"
              end
            end)

          dev_args = Enum.join(buf_args ++ [pack_var] ++ scalar_ptr_args ++ dyn_args, ", ")

          launch_line =
            pack_init <>
              "\n" <>
              ("        ctx[].enqueue_function[#{thunk_name}](#{dev_args}, grid_dim=#{grid_str}, block_dim=#{block_str}#{smem_opt})"
               |> guard_launch(launch_dim_exprs))

          {[kernel_def, thunk_def], launch_line}
        end
      end

    launch = join_launch_docs(zero_stmts ++ [launch_core], "\n")

    {full_kernel_def, launch}
  end
end
