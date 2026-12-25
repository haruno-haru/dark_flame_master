defmodule DarkFlameMaster.Codegen.GPU.Reduce do
  @moduledoc false

  alias DarkFlameMaster.{BufferPlan, SymDim, Types}
  alias DarkFlameMaster.Codegen.Ops

  import DarkFlameMaster.Codegen.GPU.Common

  @block_1d 256

  @doc false
  def block_parallel_reduce?(st) do
    in_dims = Tuple.to_list(st.input_shape)
    rank = length(in_dims)
    red_axes = st.axes
    contiguous_suffix? = red_axes == Enum.to_list((rank - length(red_axes))..(rank - 1)//1)
    red_size = red_axes |> Enum.map(&Enum.at(in_dims, &1)) |> Enum.reduce(1, &SymDim.mul(&2, &1))
    not SymDim.static_eq?(st.size, 0) and contiguous_suffix? and SymDim.static_gte?(red_size, 32)
  end

  @doc false
  def block_parallel_arg_reduce?(st) do
    in_dims = Tuple.to_list(st.input_shape)
    rank = length(in_dims)
    red_axes = st.axes

    contiguous_suffix? =
      red_axes != [] and red_axes == Enum.to_list((rank - length(red_axes))..(rank - 1)//1)

    red_size = red_axes |> Enum.map(&Enum.at(in_dims, &1)) |> Enum.reduce(1, &SymDim.mul(&2, &1))

    not SymDim.static_eq?(st.size, 0) and
      not SymDim.static_eq?(red_size, 0) and
      contiguous_suffix? and
      (not SymDim.static_int?(red_size) or red_size >= 64)
  end

  defp reduce_acc_type(op, type)
       when op in [:sum, :product] and type in [{:f, 16}, {:bf, 16}],
       do: {:f, 32}

  defp reduce_acc_type(_op, type), do: Types.compute_type(type)

  @doc false
  def emit_gpu_reduce_block(st, all_nodes) do
    kname = "_gpu_stage_#{st.id}"
    in_dims = Tuple.to_list(st.input_shape)
    red_size = st.axes |> Enum.map(&Enum.at(in_dims, &1)) |> Enum.reduce(1, &SymDim.mul(&2, &1))
    tpb = prev_pow2(min(256, red_size))

    prologue = Map.get(st, :prologue)
    epilogue = Map.get(st, :epilogue)
    red_type = Map.get(st, :reduce_type, st.type)
    red_in_type = if(prologue, do: prologue.out_type, else: st.input_type)

    acc_type = reduce_acc_type(st.op, red_type)
    in_ct = Types.compute_type(red_in_type)
    in_sc = Types.mojo_scalar(st.input_type)
    out_sc = Types.mojo_scalar(st.type)
    acc_sc = Types.mojo_scalar(acc_type)
    zero_in = Types.format_literal(0, in_ct)

    cast_elem = fn expr ->
      cond do
        st.op in [:all, :any] and Types.complex_type?(red_in_type) ->
          cz = Types.format_literal(0, Types.complex_component_type(red_in_type))
          "(UInt8(1) if ((#{expr}).re != #{cz} or (#{expr}).im != #{cz}) else UInt8(0))"

        st.op in [:all, :any] ->
          "(UInt8(1) if (#{Types.to_compute(expr, red_in_type)}) != #{zero_in} else UInt8(0))"

        true ->
          Types.cast_expr(expr, red_in_type, acc_type)
      end
    end

    {first_prep, first_raw} =
      if prologue do
        {stmts, out_var} =
          Ops.emit_unary_chain_stmts(
            prologue,
            all_nodes,
            "b_in[unsafe_offset=_base + _tid]",
            "_rp0_",
            "    "
          )

        {stmts <> "\n", out_var}
      else
        {"", "b_in[unsafe_offset=_base + _tid]"}
      end

    {next_prep, next_raw} =
      if prologue do
        {stmts, out_var} =
          Ops.emit_unary_chain_stmts(
            prologue,
            all_nodes,
            "b_in[unsafe_offset=_base + _r]",
            "_rp1_",
            "        "
          )

        {stmts <> "\n", out_var}
      else
        {"", "b_in[unsafe_offset=_base + _r]"}
      end

    first_val = cast_elem.(first_raw)
    next_val = cast_elem.(next_raw)
    raw_out = Types.cast_expr("_smem[unsafe_offset=0]", acc_type, red_type)

    {out_prep, out_val} =
      if epilogue do
        {stmts, out_var} =
          Ops.emit_unary_chain_stmts(epilogue, all_nodes, raw_out, "_re_", "        ")

        {stmts <> "\n", out_var}
      else
        {"", raw_out}
      end

    update =
      case st.op do
        :sum ->
          "_acc = _acc + #{next_val}"

        :product ->
          "_acc = _acc * #{next_val}"

        :all ->
          "_acc = _acc & #{next_val}"

        :any ->
          "_acc = _acc | #{next_val}"

        :reduce_max ->
          if Types.float_type?(red_type),
            do: "_acc = _dfm_fmax(_acc, #{next_val})",
            else: "_acc = max(_acc, #{next_val})"

        :reduce_min ->
          if Types.float_type?(red_type),
            do: "_acc = _dfm_fmin(_acc, #{next_val})",
            else: "_acc = min(_acc, #{next_val})"
      end

    combine =
      case st.op do
        :sum ->
          "_smem[unsafe_offset=_tid] = _smem[unsafe_offset=_tid] + _smem[unsafe_offset=_tid + _s]"

        :product ->
          "_smem[unsafe_offset=_tid] = _smem[unsafe_offset=_tid] * _smem[unsafe_offset=_tid + _s]"

        :all ->
          "_smem[unsafe_offset=_tid] = _smem[unsafe_offset=_tid] & _smem[unsafe_offset=_tid + _s]"

        :any ->
          "_smem[unsafe_offset=_tid] = _smem[unsafe_offset=_tid] | _smem[unsafe_offset=_tid + _s]"

        :reduce_max ->
          if Types.float_type?(red_type) do
            "_smem[unsafe_offset=_tid] = _dfm_fmax(_smem[unsafe_offset=_tid], _smem[unsafe_offset=_tid + _s])"
          else
            "_smem[unsafe_offset=_tid] = max(_smem[unsafe_offset=_tid], _smem[unsafe_offset=_tid + _s])"
          end

        :reduce_min ->
          if Types.float_type?(red_type) do
            "_smem[unsafe_offset=_tid] = _dfm_fmin(_smem[unsafe_offset=_tid], _smem[unsafe_offset=_tid + _s])"
          else
            "_smem[unsafe_offset=_tid] = min(_smem[unsafe_offset=_tid], _smem[unsafe_offset=_tid + _s])"
          end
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
          var _smem = stack_allocation[#{tpb}, #{acc_sc}, address_space=AddressSpace.shared]()
      #{first_prep}    var _acc = #{first_val}
          var _r = _tid + #{tpb}
          while _r < #{red_size}:
      #{next_prep}        #{update}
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
      #{out_prep}        b_out[unsafe_offset=_o] = #{out_val}
      """
      |> String.trim_trailing()

    launch =
      "        ctx[].enqueue_function[#{kname}](#{dev_arg(st.input, st.input_type)}, #{dev_arg(st.out_node, st.type)}, grid_dim=#{BufferPlan.to_mojo_int(st.size)}, block_dim=#{tpb})"
      |> guard_launch([st.size])

    {kernel, launch}
  end

  @doc false
  def emit_gpu_reduce_scalar(st, all_nodes) do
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

    prologue = Map.get(st, :prologue)
    epilogue = Map.get(st, :epilogue)
    red_type = Map.get(st, :reduce_type, st.type)
    red_in_type = if(prologue, do: prologue.out_type, else: st.input_type)

    acc_type = reduce_acc_type(st.op, red_type)
    in_ct = Types.compute_type(red_in_type)
    in_sc = Types.mojo_scalar(st.input_type)
    out_sc = Types.mojo_scalar(st.type)
    zero_in = Types.format_literal(0, in_ct)

    cast_elem = fn expr ->
      cond do
        st.op in [:all, :any] and Types.complex_type?(red_in_type) ->
          cz = Types.format_literal(0, Types.complex_component_type(red_in_type))
          "(UInt8(1) if ((#{expr}).re != #{cz} or (#{expr}).im != #{cz}) else UInt8(0))"

        st.op in [:all, :any] ->
          "(UInt8(1) if (#{Types.to_compute(expr, red_in_type)}) != #{zero_in} else UInt8(0))"

        true ->
          Types.cast_expr(expr, red_in_type, acc_type)
      end
    end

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

    static_nonempty? = SymDim.static_gt?(red_size, 0)
    first_indent = if static_nonempty?, do: "        ", else: "            "
    next_indent = if static_nonempty?, do: "            ", else: "                "

    {first_prep, first_raw} =
      if prologue do
        {stmts, out_var} =
          Ops.emit_unary_chain_stmts(
            prologue,
            all_nodes,
            "b_in[unsafe_offset=_base]",
            "_rp0_",
            first_indent
          )

        {stmts <> "\n", out_var}
      else
        {"", "b_in[unsafe_offset=_base]"}
      end

    {next_prep, next_raw} =
      if prologue do
        {stmts, out_var} =
          Ops.emit_unary_chain_stmts(
            prologue,
            all_nodes,
            "b_in[unsafe_offset=#{elem_idx_expr}]",
            "_rp1_",
            next_indent
          )

        {stmts <> "\n", out_var}
      else
        {"", "b_in[unsafe_offset=#{elem_idx_expr}]"}
      end

    first_val = cast_elem.(first_raw)
    next_val = cast_elem.(next_raw)

    update =
      case st.op do
        :sum ->
          "_acc = _acc + #{next_val}"

        :product ->
          "_acc = _acc * #{next_val}"

        :all ->
          "_acc = _acc & #{next_val}"

        :any ->
          "_acc = _acc | #{next_val}"

        :reduce_max ->
          if Types.float_type?(red_type),
            do: "_acc = _dfm_fmax(_acc, #{next_val})",
            else: "_acc = max(_acc, #{next_val})"

        :reduce_min ->
          if Types.float_type?(red_type),
            do: "_acc = _dfm_fmin(_acc, #{next_val})",
            else: "_acc = min(_acc, #{next_val})"
      end

    raw_out = Types.cast_expr("_acc", acc_type, red_type)
    epilogue_in = if static_nonempty?, do: raw_out, else: "_raw_out"

    {out_prep, out_val} =
      if epilogue do
        {stmts, out_var} =
          Ops.emit_unary_chain_stmts(epilogue, all_nodes, epilogue_in, "_re_", "        ")

        {stmts <> "\n", out_var}
      else
        {"", epilogue_in}
      end

    body =
      if static_nonempty? do
        """
            var _o = Int(block_idx.x * block_dim.x + thread_idx.x)
            if _o < #{BufferPlan.to_mojo_int(st.size)}:
                var _base = #{base_expr}
        #{first_prep}        var _acc = #{first_val}
                for _r in range(1, #{BufferPlan.to_mojo_int(red_size)}):
        #{next_prep}            #{update}
        #{out_prep}        b_out[unsafe_offset=_o] = #{out_val}
        """
      else
        init_val = gpu_reduce_identity(st.op, red_type)

        """
            var _o = Int(block_idx.x * block_dim.x + thread_idx.x)
            if _o < #{BufferPlan.to_mojo_int(st.size)}:
                var _rtot = #{BufferPlan.to_mojo_int(red_size)}
                var _raw_out = #{init_val}
                if _rtot > 0:
                    var _base = #{base_expr}
        #{first_prep}            var _acc = #{first_val}
                    for _r in range(1, _rtot):
        #{next_prep}                #{update}
                    _raw_out = #{raw_out}
        #{out_prep}        b_out[unsafe_offset=_o] = #{out_val}
        """
      end
      |> String.trim_trailing()

    {params, call_args} =
      with_dim_params(
        [
          "    b_in: Pointer[#{in_sc}, MutAnyOrigin],",
          "    b_out: Pointer[#{out_sc}, MutAnyOrigin],"
        ],
        [dev_arg(st.input, st.input_type), dev_arg(st.out_node, st.type)],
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

    grid = BufferPlan.to_mojo_int(SymDim.ceil_div(st.size, @block_1d))

    launch =
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=#{@block_1d})"
      |> guard_launch([st.size])

    {kernel, launch}
  end

  @doc false
  def emit_gpu_reduce_empty(st, all_nodes) do
    kname = "_gpu_stage_#{st.id}"
    out_sc = Types.mojo_scalar(st.type)
    red_type = Map.get(st, :reduce_type, st.type)
    epilogue = Map.get(st, :epilogue)
    init = gpu_reduce_identity(st.op, red_type)

    {out_prep, out_val} =
      if epilogue do
        {stmts, out_var} =
          Ops.emit_unary_chain_stmts(epilogue, all_nodes, init, "_re_", "        ")

        {stmts <> "\n", out_var}
      else
        {"", init}
      end

    body =
      """
          var _o = Int(block_idx.x * block_dim.x + thread_idx.x)
          if _o < #{BufferPlan.to_mojo_int(st.size)}:
      #{out_prep}        b_out[unsafe_offset=_o] = #{out_val}
      """
      |> String.trim_trailing()

    {params, call_args} =
      with_dim_params(
        ["    b_out: Pointer[#{out_sc}, MutAnyOrigin],"],
        [dev_arg(st.out_node, st.type)],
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

    grid = BufferPlan.to_mojo_int(SymDim.ceil_div(st.size, @block_1d))

    launch =
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=#{@block_1d})"
      |> guard_launch([st.size])

    {kernel, launch}
  end

  defp gpu_reduce_identity(:sum, type), do: Types.format_literal(0, type)
  defp gpu_reduce_identity(:product, type), do: Types.format_literal(1, type)
  defp gpu_reduce_identity(:all, _type), do: "UInt8(1)"
  defp gpu_reduce_identity(:any, _type), do: "UInt8(0)"

  defp gpu_reduce_identity(:reduce_max, {kind, _} = type) when kind in [:f, :bf, :f8_e4m3fn],
    do: Types.format_literal(:neg_infinity, type)

  defp gpu_reduce_identity(:reduce_max, {:u, bits}), do: Types.format_literal(0, {:u, bits})
  defp gpu_reduce_identity(:reduce_max, {:s, 8}), do: "Int8(-128)"
  defp gpu_reduce_identity(:reduce_max, {:s, 16}), do: "Int16(-32768)"
  defp gpu_reduce_identity(:reduce_max, {:s, 32}), do: "Int32(-2147483648)"
  defp gpu_reduce_identity(:reduce_max, {:s, 64}), do: "Int64(-9223372036854775808)"

  defp gpu_reduce_identity(:reduce_min, {kind, _} = type) when kind in [:f, :bf, :f8_e4m3fn],
    do: Types.format_literal(:infinity, type)

  defp gpu_reduce_identity(:reduce_min, {:u, 8}), do: "UInt8(255)"
  defp gpu_reduce_identity(:reduce_min, {:u, 16}), do: "UInt16(65535)"
  defp gpu_reduce_identity(:reduce_min, {:u, 32}), do: "UInt32(4294967295)"
  defp gpu_reduce_identity(:reduce_min, {:u, 64}), do: "UInt64(18446744073709551615)"
  defp gpu_reduce_identity(:reduce_min, {:s, 8}), do: "Int8(127)"
  defp gpu_reduce_identity(:reduce_min, {:s, 16}), do: "Int16(32767)"
  defp gpu_reduce_identity(:reduce_min, {:s, 32}), do: "Int32(2147483647)"
  defp gpu_reduce_identity(:reduce_min, {:s, 64}), do: "Int64(9223372036854775807)"

  @doc false
  def emit_gpu_arg_reduce(st) do
    if block_parallel_arg_reduce?(st) do
      emit_gpu_arg_reduce_block(st)
    else
      emit_gpu_arg_reduce_scalar(st)
    end
  end

  defp emit_gpu_arg_reduce_block(st) do
    kname = "_gpu_stage_#{st.id}"
    tpb = 256
    in_dims = Tuple.to_list(st.input_shape)
    red_size = st.axes |> Enum.map(&Enum.at(in_dims, &1)) |> Enum.reduce(1, &SymDim.mul(&2, &1))

    val_type =
      case st.input_type do
        t when t in [{:f, 16}, {:bf, 16}, {:f, 8}, {:f8_e4m3fn, 8}] -> {:f, 32}
        t -> Types.compute_type(t)
      end

    in_sc = Types.mojo_scalar(st.input_type)
    val_sc = Types.mojo_scalar(val_type)
    out_sc = Types.mojo_scalar(st.type)
    val_zero = Types.format_literal(0, val_type)
    is_float? = Types.float_type?(st.input_type)
    vec4_ok? = st.input_type in [{:f, 16}, {:bf, 16}, {:f, 32}, {:s, 32}, {:u, 32}]
    vec4_aln = vec_align(st.input_type, 4)

    load_val = fn offset_expr ->
      Types.cast_expr("b_in[unsafe_offset=#{offset_expr}]", st.input_type, val_type)
    end

    load_vec4 =
      if val_type == st.input_type do
        "b_in.unsafe_load[width=4, alignment=#{vec4_aln}](_base + _r)"
      else
        "b_in.unsafe_load[width=4, alignment=#{vec4_aln}](_base + _r).cast[#{Types.mojo_dtype(val_type)}]()"
      end

    scan_rel =
      case {st.op, st.tie_break} do
        {:argmax, :low} -> "_v > _best_val"
        {:argmax, :high} -> "_v >= _best_val"
        {:argmin, :low} -> "_v < _best_val"
        {:argmin, :high} -> "_v <= _best_val"
      end

    update_best_lines = fn indent, v_expr, idx_expr ->
      if is_float? do
        """
        #{indent}var _v = #{v_expr}
        #{indent}var _vn = isnan(_v)
        #{indent}if _vn or (not _best_nan and #{scan_rel}):
        #{indent}    _best_val = _v
        #{indent}    _best_idx = #{idx_expr}
        #{indent}    _best_nan = _vn
        """
        |> String.trim_trailing()
      else
        """
        #{indent}var _v = #{v_expr}
        #{indent}if #{scan_rel}:
        #{indent}    _best_val = _v
        #{indent}    _best_idx = #{idx_expr}
        """
        |> String.trim_trailing()
      end
    end

    init_nan_decl = if is_float?, do: "\n    var _best_nan = False", else: ""

    init_nan_set = fn indent ->
      if is_float?, do: "\n#{indent}_best_nan = isnan(_best_val)", else: ""
    end

    scan_body =
      if vec4_ok? do
        """
            if (_base & 3) == 0 and (Int(b_in) & #{vec4_aln - 1}) == 0 and _red_size >= 4:
                var _vec_end = (_red_size // 4) * 4
                var _r = _tid * 4
                if _r < _vec_end:
                    var _v0 = #{load_vec4}
                    _best_val = _v0[0]
                    _best_idx = Int64(_r)#{init_nan_set.("            ")}
                    comptime for _j in range(1, 4):
        #{update_best_lines.("                ", "_v0[_j]", "Int64(_r + _j)")}
                    _r += #{tpb * 4}
                    while _r < _vec_end:
                        var _vec = #{load_vec4}
                        comptime for _j in range(4):
        #{update_best_lines.("                    ", "_vec[_j]", "Int64(_r + _j)")}
                        _r += #{tpb * 4}
                var _tr = _vec_end + _tid
                if _tr < _red_size:
                    var _tv = #{load_val.("_base + _tr")}
                    if _best_idx < 0:
                        _best_val = _tv
                        _best_idx = Int64(_tr)#{init_nan_set.("                ")}
                    else:
        #{update_best_lines.("                ", "_tv", "Int64(_tr)")}
            else:
                if _tid < _red_size:
                    _best_val = #{load_val.("_base + _tid")}
                    _best_idx = Int64(_tid)#{init_nan_set.("            ")}
                    var _r = _tid + #{tpb}
                    while _r < _red_size:
        #{update_best_lines.("                ", load_val.("_base + _r"), "Int64(_r)")}
                        _r += #{tpb}
        """
        |> String.trim_trailing()
      else
        """
            if _tid < _red_size:
                _best_val = #{load_val.("_base + _tid")}
                _best_idx = Int64(_tid)#{init_nan_set.("        ")}
                var _r = _tid + #{tpb}
                while _r < _red_size:
        #{update_best_lines.("            ", load_val.("_base + _r"), "Int64(_r)")}
                    _r += #{tpb}
        """
        |> String.trim_trailing()
      end

    strict_rel = if st.op == :argmax, do: "_rv > _lv", else: "_rv < _lv"
    idx_tie_rel = if st.tie_break == :low, do: "_ri < _li", else: "_ri > _li"

    tree_cmp_lines =
      if is_float? do
        """
                            var _rnan = isnan(_rv)
                            var _lnan = isnan(_lv)
                            if (_rnan and ((not _lnan) or (_ri > _li))) or ((not _rnan) and (not _lnan) and ((#{strict_rel}) or (_rv == _lv and #{idx_tie_rel}))):
                                _sval[unsafe_offset=_tid] = _rv
                                _sidx[unsafe_offset=_tid] = _ri
        """
        |> String.trim_trailing()
      else
        """
                            if (#{strict_rel}) or (_rv == _lv and #{idx_tie_rel}):
                                _sval[unsafe_offset=_tid] = _rv
                                _sidx[unsafe_offset=_tid] = _ri
        """
        |> String.trim_trailing()
      end

    body =
      """
          var _o = Int(block_idx.x)
          var _tid = Int(thread_idx.x)
          var _red_size = #{BufferPlan.to_mojo_int(red_size)}
          var _base = _o * _red_size
          var _sval = stack_allocation[#{tpb}, #{val_sc}, address_space=AddressSpace.shared]()
          var _sidx = stack_allocation[#{tpb}, Int64, address_space=AddressSpace.shared]()
          var _best_val = #{val_zero}
          var _best_idx = Int64(-1)#{init_nan_decl}
      #{scan_body}
          _sval[unsafe_offset=_tid] = _best_val
          _sidx[unsafe_offset=_tid] = _best_idx
          barrier()
          var _s = #{div(tpb, 2)}
          while _s > 0:
              if _tid < _s:
                  var _ri = _sidx[unsafe_offset=_tid + _s]
                  if _ri >= 0:
                      var _rv = _sval[unsafe_offset=_tid + _s]
                      var _li = _sidx[unsafe_offset=_tid]
                      if _li < 0:
                          _sval[unsafe_offset=_tid] = _rv
                          _sidx[unsafe_offset=_tid] = _ri
                      else:
                          var _lv = _sval[unsafe_offset=_tid]
      #{tree_cmp_lines}
              barrier()
              _s //= 2
          if _tid == 0:
              var _ans = _sidx[unsafe_offset=0]
              b_out[unsafe_offset=_o] = #{Types.cast_expr("(_ans if _ans >= 0 else Int64(0))", {:s, 64}, st.type)}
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

    launch =
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{BufferPlan.to_mojo_int(st.size)}, block_dim=#{tpb})"
      |> guard_launch([st.size])

    {kernel, launch}
  end

  defp emit_gpu_arg_reduce_scalar(st) do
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

    in_sc = Types.mojo_scalar(st.input_type)
    out_sc = Types.mojo_scalar(st.type)

    body =
      if SymDim.static_eq?(red_size, 0) do
        """
            var _o = Int(block_idx.x * block_dim.x + thread_idx.x)
            if _o < #{BufferPlan.to_mojo_int(st.size)}:
                b_out[unsafe_offset=_o] = #{out_sc}(0)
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

        rel =
          case {st.op, st.tie_break} do
            {:argmax, :low} -> "_v > _best_val"
            {:argmax, :high} -> "_v >= _best_val"
            {:argmin, :low} -> "_v < _best_val"
            {:argmin, :high} -> "_v <= _best_val"
          end

        cmp_cond =
          if Types.float_type?(st.input_type),
            do: "isnan(_v) or (not isnan(_best_val) and #{rel})",
            else: rel

        first_arg = Types.to_compute("b_in[unsafe_offset=_base]", st.input_type)
        next_arg = Types.to_compute("b_in[unsafe_offset=#{elem_idx_expr}]", st.input_type)

        if SymDim.static_gt?(red_size, 0) do
          """
              var _o = Int(block_idx.x * block_dim.x + thread_idx.x)
              if _o < #{BufferPlan.to_mojo_int(st.size)}:
                  var _base = #{base_expr}
                  var _best_val = #{first_arg}
                  var _best_idx = 0
                  for _r in range(1, #{BufferPlan.to_mojo_int(red_size)}):
                      var _v = #{next_arg}
                      if #{cmp_cond}:
                          _best_val = _v
                          _best_idx = _r
                  b_out[unsafe_offset=_o] = #{out_sc}(_best_idx)
          """
          |> String.trim_trailing()
        else
          """
              var _o = Int(block_idx.x * block_dim.x + thread_idx.x)
              var _rtot = #{BufferPlan.to_mojo_int(red_size)}
              if _o < #{BufferPlan.to_mojo_int(st.size)}:
                  if _rtot > 0:
                      var _base = #{base_expr}
                      var _best_val = #{first_arg}
                      var _best_idx = 0
                      for _r in range(1, _rtot):
                          var _v = #{next_arg}
                          if #{cmp_cond}:
                              _best_val = _v
                              _best_idx = _r
                      b_out[unsafe_offset=_o] = #{out_sc}(_best_idx)
                  else:
                      b_out[unsafe_offset=_o] = #{out_sc}(0)
          """
          |> String.trim_trailing()
        end
      end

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

    grid = BufferPlan.to_mojo_int(SymDim.ceil_div(st.size, @block_1d))

    launch =
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=#{@block_1d})"
      |> guard_launch([st.size])

    {kernel, launch}
  end

  @doc false
  def emit_gpu_custom_reduce(st) do
    kname = "_gpu_stage_#{st.id}"
    sc = Types.mojo_scalar(st.type)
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

    body =
      """
          var _o = Int(block_idx.x * block_dim.x + thread_idx.x)
          if _o < #{BufferPlan.to_mojo_int(st.size)}:
              var _base = #{base_expr}
              var _acc = b_acc[unsafe_offset=0]
              for _r in range(#{BufferPlan.to_mojo_int(red_size)}):
                  var _elem = b_in[unsafe_offset=#{elem_idx_expr}]
      #{red_stmts}
                  _acc = #{out_var}
              b_out[unsafe_offset=_o] = _acc
      """
      |> String.trim_trailing()

    {params, call_args} =
      with_dim_params(
        [
          "    b_in: Pointer[#{sc}, MutAnyOrigin],",
          "    b_acc: Pointer[#{sc}, MutAnyOrigin],",
          "    b_out: Pointer[#{sc}, MutAnyOrigin],"
        ],
        [dev_arg(st.input, st.type), dev_arg(st.acc, st.type), dev_arg(st.out_node, st.type)],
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

    grid = BufferPlan.to_mojo_int(SymDim.ceil_div(st.size, @block_1d))

    launch =
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=#{@block_1d})"
      |> guard_launch([st.size])

    {kernel, launch}
  end

  @doc false
  def emit_gpu_window_reduce(st) do
    kname = "_gpu_stage_#{st.id}"
    in_sc = Types.mojo_scalar(st.input_type)
    out_sc = Types.mojo_scalar(st.type)
    acc_type = Types.compute_type(st.type)
    in_dims = Tuple.to_list(st.input_shape)
    out_dims = Tuple.to_list(st.out_shape)
    in_strides = Types.row_major_strides(st.input_shape)
    out_strides = Types.row_major_strides(st.out_shape)
    win_dims = st.window_dims
    win_strides = Types.row_major_strides(List.to_tuple(win_dims))
    win_size = Enum.reduce(win_dims, 1, &(&1 * &2))
    rank = length(out_dims)

    base_op =
      case st.op do
        :window_sum -> :sum
        :window_product -> :product
        :window_max -> :reduce_max
        :window_min -> :reduce_min
      end

    init = gpu_reduce_identity(base_op, acc_type)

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

    val_expr = Types.cast_expr("b_in[unsafe_offset=_src]", st.input_type, acc_type)
    out_val = Types.cast_expr("_acc", acc_type, st.type)

    update_stmt =
      case base_op do
        :sum ->
          "_acc = _acc + _wval"

        :product ->
          "_acc = _acc * _wval"

        :reduce_max ->
          if(Types.float_type?(acc_type),
            do: "_acc = _dfm_fmax(_acc, _wval)",
            else: "_acc = max(_acc, _wval)"
          )

        :reduce_min ->
          if(Types.float_type?(acc_type),
            do: "_acc = _dfm_fmin(_acc, _wval)",
            else: "_acc = min(_acc, _wval)"
          )
      end

    body =
      ([
         "    var _o = Int(block_idx.x * block_dim.x + thread_idx.x)",
         "    if _o < #{BufferPlan.to_mojo_int(st.size)}:"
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
           "        b_out[unsafe_offset=_o] = #{out_val}"
         ])
      |> Enum.join("\n")

    {params, call_args} =
      with_dim_params(
        [
          "    b_in: Pointer[#{in_sc}, MutAnyOrigin],",
          "    b_out: Pointer[#{out_sc}, MutAnyOrigin],"
        ],
        [dev_arg(st.input, st.input_type), dev_arg(st.out_node, st.type)],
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

    grid = BufferPlan.to_mojo_int(SymDim.ceil_div(st.size, @block_1d))

    launch =
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=#{@block_1d})"
      |> guard_launch([st.size])

    {kernel, launch}
  end

  @doc false
  def emit_gpu_custom_window_reduce(st) do
    kname = "_gpu_stage_#{st.id}"
    sc = Types.mojo_scalar(st.type)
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

    body =
      ([
         "    var _o = Int(block_idx.x * block_dim.x + thread_idx.x)",
         "    if _o < #{BufferPlan.to_mojo_int(st.size)}:",
         "        var _init = b_acc[unsafe_offset=0]"
       ] ++
         coord_decls ++
         [
           "        var _acc = _init",
           "        for _w in range(#{win_size}):",
           "            var _in_b = True",
           "            var _src = 0"
         ] ++
         win_lines ++
         [
           "            var _elem = b_in[unsafe_offset=_src] if _in_b else _init",
           red_stmts,
           "            _acc = #{out_var}",
           "        b_out[unsafe_offset=_o] = _acc"
         ])
      |> Enum.join("\n")

    {params, call_args} =
      with_dim_params(
        [
          "    b_in: Pointer[#{sc}, MutAnyOrigin],",
          "    b_acc: Pointer[#{sc}, MutAnyOrigin],",
          "    b_out: Pointer[#{sc}, MutAnyOrigin],"
        ],
        [dev_arg(st.input, st.type), dev_arg(st.acc, st.type), dev_arg(st.out_node, st.type)],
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

    grid = BufferPlan.to_mojo_int(SymDim.ceil_div(st.size, @block_1d))

    launch =
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=#{@block_1d})"
      |> guard_launch([st.size])

    {kernel, launch}
  end

  @doc false
  def emit_gpu_window_scatter(st, scratch) do
    fill_kname = "_gpu_stage_#{st.id}_fill"
    scat_kname = "_gpu_stage_#{st.id}_wscat"
    in_sc = Types.mojo_scalar(st.input_type)
    out_sc = Types.mojo_scalar(st.type)
    in_ct = Types.compute_type(st.input_type)
    out_dims = Tuple.to_list(st.out_shape)
    src_dims = Tuple.to_list(st.source_shape)
    out_strides = Types.row_major_strides(st.out_shape)
    src_strides = Types.row_major_strides(st.source_shape)
    src_size = Types.shape_size(st.source_shape)
    win_dims = st.window_dims
    win_strides = Types.row_major_strides(List.to_tuple(win_dims))
    win_size = Enum.reduce(win_dims, 1, &(&1 * &2))
    rank = length(out_dims)

    f32_atomic? = scatter_f32_atomic?(st.type)
    acc_sc = if f32_atomic?, do: "Float32", else: out_sc
    acc_buf = if f32_atomic?, do: "_sacc_#{st.id}", else: dev_arg(st.out_node, st.type)

    acc_bind =
      if f32_atomic? do
        acc_off = BufferPlan.to_mojo_int(Map.fetch!(scratch.scatter_offsets, st.id))
        cnt = BufferPlan.to_mojo_int(SymDim.max_one(st.size))

        "        var #{acc_buf} = DeviceBuffer[DType.float32](ctx[], _sptr.unsafe_offset(#{acc_off}).unsafe_bitcast[Float32](), #{cnt}, owning=False)"
      else
        nil
      end

    fill_val =
      if f32_atomic?, do: "Float32(b_init[unsafe_offset=0])", else: "b_init[unsafe_offset=0]"

    fill_body =
      """
          var _o = Int(block_idx.x * block_dim.x + thread_idx.x)
          if _o < #{BufferPlan.to_mojo_int(st.size)}:
              b_out[unsafe_offset=_o] = #{fill_val}
      """
      |> String.trim_trailing()

    {fill_params, fill_args} =
      with_dim_params(
        [
          "    b_init: Pointer[#{out_sc}, MutAnyOrigin],",
          "    b_out: Pointer[#{acc_sc}, MutAnyOrigin],"
        ],
        [dev_arg(st.init_value, st.type), acc_buf],
        fill_body
      )

    fill_kernel =
      """
      def #{fill_kname}(
      #{Enum.join(fill_params, "\n")}
      ):
      #{fill_body}
      """
      |> String.trim_trailing()

    fill_grid = BufferPlan.to_mojo_int(SymDim.ceil_div(st.size, @block_1d))

    fill_launch =
      "        ctx[].enqueue_function[#{fill_kname}](#{Enum.join(fill_args, ", ")}, grid_dim=#{fill_grid}, block_dim=#{@block_1d})"
      |> guard_launch([st.size])

    init_as_in = Types.cast_expr("b_init[unsafe_offset=0]", st.type, in_ct)
    in_elem = Types.to_compute("b_in[unsafe_offset=_flat]", st.input_type)

    wscat_add =
      if Types.fp8_type?(st.type) do
        sum_e =
          "(#{Types.to_compute("b_out[unsafe_offset=_best_flat]", st.type)} + #{Types.to_compute("b_src[unsafe_offset=_s]", st.type)})"

        "                b_out[unsafe_offset=_best_flat] = #{Types.from_compute(sum_e, st.type)}"
      else
        "                b_out[unsafe_offset=_best_flat] = b_out[unsafe_offset=_best_flat] + b_src[unsafe_offset=_s]"
      end

    cmp_op = if st.op == :window_scatter_max, do: ">=", else: "<="
    use_atomic? = st.type in [{:f, 32}, {:s, 32}, {:u, 32}] or f32_atomic?

    atomic_src_val =
      if f32_atomic?, do: "Float32(b_src[unsafe_offset=_s])", else: "b_src[unsafe_offset=_s]"

    {scat_body, scat_grid, scat_block, scat_guards} =
      if use_atomic? do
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

        body =
          ([
             "    var _s = Int(block_idx.x * block_dim.x + thread_idx.x)",
             "    if _s < #{BufferPlan.to_mojo_int(src_size)}:",
             "        var _init_in = #{init_as_in}"
           ] ++
             anchor_decls ++
             [
               "        var _best_val = _init_in",
               "        var _best_flat = 0",
               "        var _best_in_b = False",
               "        for _w in range(#{win_size}):",
               "            var _in_b = True",
               "            var _flat = 0"
             ] ++
             win_lines ++
             [
               "            if _in_b:",
               "                var _v = #{in_elem}",
               "                if not _best_in_b or _v #{cmp_op} _best_val:",
               "                    _best_val = _v",
               "                    _best_flat = _flat",
               "                    _best_in_b = True",
               "        if _best_in_b:",
               "            _ = Atomic.fetch_add(b_out.unsafe_offset(_best_flat), #{atomic_src_val})"
             ])
          |> Enum.join("\n")

        {body, BufferPlan.to_mojo_int(SymDim.ceil_div(src_size, @block_1d)), @block_1d,
         [src_size]}
      else
        anchor_decls =
          Enum.map(0..(rank - 1)//1, fn ax ->
            c = Ops.coord_expr("_s", ax, src_dims, src_strides)
            stride = Enum.at(st.strides, ax)
            {pad_lo, _pad_hi} = Enum.at(st.padding, ax)
            "            var _wb_#{ax} = (#{c}) * #{stride} - (#{pad_lo})"
          end)

        win_lines =
          Enum.flat_map(0..(rank - 1)//1, fn ax ->
            wc = Ops.coord_expr("_w", ax, win_dims, win_strides)
            out_d = BufferPlan.to_mojo_int(Enum.at(out_dims, ax))
            out_s = BufferPlan.to_mojo_int(Enum.at(out_strides, ax))

            [
              "                var _ip_#{ax} = _wb_#{ax} + (#{wc})",
              "                if _ip_#{ax} < 0 or _ip_#{ax} >= #{out_d}:",
              "                    _in_b = False",
              "                else:",
              "                    _flat += _ip_#{ax} * #{out_s}"
            ]
          end)

        body =
          ([
             "    if Int(block_idx.x * block_dim.x + thread_idx.x) == 0:",
             "        var _init_in = #{init_as_in}",
             "        for _s in range(#{BufferPlan.to_mojo_int(src_size)}):"
           ] ++
             anchor_decls ++
             [
               "            var _best_val = _init_in",
               "            var _best_flat = 0",
               "            var _best_in_b = False",
               "            for _w in range(#{win_size}):",
               "                var _in_b = True",
               "                var _flat = 0"
             ] ++
             win_lines ++
             [
               "                if _in_b:",
               "                    var _v = #{in_elem}",
               "                    if not _best_in_b or _v #{cmp_op} _best_val:",
               "                        _best_val = _v",
               "                        _best_flat = _flat",
               "                        _best_in_b = True",
               "            if _best_in_b:",
               wscat_add
             ])
          |> Enum.join("\n")

        {body, "1", 1, [src_size]}
      end

    {scat_params, scat_args} =
      with_dim_params(
        [
          "    b_in: Pointer[#{in_sc}, MutAnyOrigin],",
          "    b_src: Pointer[#{out_sc}, MutAnyOrigin],",
          "    b_init: Pointer[#{out_sc}, MutAnyOrigin],",
          "    b_out: Pointer[#{acc_sc}, MutAnyOrigin],"
        ],
        [
          dev_arg(st.input, st.input_type),
          dev_arg(st.source, st.type),
          dev_arg(st.init_value, st.type),
          acc_buf
        ],
        scat_body
      )

    scat_kernel =
      """
      def #{scat_kname}(
      #{Enum.join(scat_params, "\n")}
      ):
      #{scat_body}
      """
      |> String.trim_trailing()

    scat_launch =
      "        ctx[].enqueue_function[#{scat_kname}](#{Enum.join(scat_args, ", ")}, grid_dim=#{scat_grid}, block_dim=#{scat_block})"
      |> guard_launch(scat_guards)

    {cast_kernel, cast_launch} =
      if f32_atomic? do
        emit_gpu_scatter_f32_cast_back(
          st.id,
          st.size,
          out_sc,
          acc_buf,
          dev_arg(st.out_node, st.type)
        )
      else
        {nil, nil}
      end

    kernels =
      [fill_kernel, scat_kernel, cast_kernel] |> Enum.reject(&is_nil/1) |> Enum.join("\n\n")

    launches =
      [acc_bind, fill_launch, scat_launch, cast_launch]
      |> Enum.reject(&is_nil/1)
      |> Enum.join("\n")

    {kernels, launches}
  end
end
