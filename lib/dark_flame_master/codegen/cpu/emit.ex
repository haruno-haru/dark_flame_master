defmodule DarkFlameMaster.Codegen.CPU.Emit do
  @moduledoc false

  alias DarkFlameMaster.{BufferPlan, SymDim, Types}
  alias DarkFlameMaster.Codegen.Ops

  # Builds a stack-allocated Int64 argument array + non-capturing thin worker callback
  # so any inline CPU stage dispatches directly over the persistent adaptive-spin C DfmCpuPool.
  @doc false
  def emit_inline_par_dispatch(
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

  @doc false
  def indent_cpu_lines(block, prefix) do
    block
    |> String.split("\n")
    |> Enum.map_join("\n", fn
      "" -> ""
      line -> prefix <> line
    end)
  end

  @doc false
  def emit_cpu_buf_copy(same_id, same_id, _size), do: ""

  def emit_cpu_buf_copy(src_id, dst_id, size) do
    emit_cpu_buf_copy_ptrs("b_#{src_id}", "b_#{dst_id}", size)
  end

  @doc false
  def emit_cpu_buf_copy_ptrs(src_ptr, dst_ptr, size) do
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

  @doc false
  def indent_block("", _prefix), do: ""

  def indent_block(code, ""), do: code

  def indent_block(code, prefix) do
    code
    |> String.split("\n")
    |> Enum.map_join("\n", fn
      "" -> ""
      line -> prefix <> line
    end)
  end

  @doc false
  def term_for_coord(idx_var, ax, dims, strides, target_stride) do
    c = Ops.coord_expr(idx_var, ax, dims, strides)

    if SymDim.static_eq?(target_stride, 1),
      do: c,
      else: "(#{c}) * #{BufferPlan.to_mojo_int(target_stride)}"
  end
end
