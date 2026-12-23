defmodule DarkFlameMaster.Codegen.GPU.Sort do
  @moduledoc false

  alias DarkFlameMaster.{BufferPlan, SymDim, Types}
  alias DarkFlameMaster.Codegen.Ops

  import DarkFlameMaster.Codegen.GPU.Common

  @block_1d 256

  defp sort_dims_info(st) do
    dims = Tuple.to_list(st.input_shape)
    axis_len = Enum.at(dims, st.axis)
    other_axes = Enum.to_list(0..(length(dims) - 1)//1) -- [st.axis]
    other_dims = Enum.map(other_axes, &Enum.at(dims, &1))
    outer_size = Types.shape_size(List.to_tuple(other_dims))
    {dims, axis_len, other_axes, other_dims, outer_size}
  end

  @doc false
  def gpu_sort_strategy(st) do
    {_dims, axis_len, _other_axes, _other_dims, outer_size} = sort_dims_info(st)

    cond do
      SymDim.static_int?(axis_len) and axis_len <= 1 ->
        :trivial

      SymDim.static_int?(axis_len) and axis_len <= 1024 and
          (axis_len > 32 or (SymDim.static_int?(outer_size) and outer_size < 64)) ->
        {:smem_bitonic, next_pow2(axis_len)}

      SymDim.static_int?(axis_len) and axis_len > 1024 ->
        {:global_bitonic, next_pow2(axis_len)}

      true ->
        :serial
    end
  end

  @doc false
  def collect_stage_sort_intervals({:sort, st}, idx) do
    if SymDim.static_eq?(st.size, 0) do
      []
    else
      case gpu_sort_strategy(st) do
        {:global_bitonic, p} ->
          {_dims, _axis_len, _other_axes, _other_dims, outer_size} = sort_dims_info(st)
          total_p = SymDim.mul(SymDim.max_one(outer_size), p)
          val_bytes = SymDim.align_up(SymDim.mul(total_p, Types.byte_width(st.input_type)), 256)
          idx_bytes = SymDim.align_up(SymDim.mul(total_p, 4), 256)

          [
            {{:sort, st.id, :vals}, idx, idx, val_bytes},
            {{:sort, st.id, :idxs}, idx, idx, idx_bytes}
          ]

        _ ->
          []
      end
    end
  end

  def collect_stage_sort_intervals(_stage, _idx), do: []

  @doc false
  def emit_gpu_sort(st, scratch) do
    case gpu_sort_strategy(st) do
      :trivial -> emit_gpu_sort_trivial(st)
      {:smem_bitonic, p} -> emit_gpu_sort_smem_bitonic(st, p)
      {:global_bitonic, p} -> emit_gpu_sort_global_bitonic(st, p, scratch)
      :serial -> emit_gpu_sort_serial(st)
    end
  end

  defp sort_zero_val_expr(input_type) do
    if Types.fp8_type?(input_type) do
      Types.format_literal(0.0, input_type)
    else
      "#{Types.mojo_scalar(input_type)}(0)"
    end
  end

  defp sort_base_expr(st) do
    {dims, axis_len, other_axes, other_dims, outer_size} = sort_dims_info(st)
    strides = Types.row_major_strides(st.input_shape)
    axis_stride = Enum.at(strides, st.axis)
    other_strides = Types.row_major_strides(List.to_tuple(other_dims))

    base_terms =
      other_axes
      |> Enum.with_index()
      |> Enum.map(fn {ax, pos} ->
        c = Ops.coord_expr("_s", pos, other_dims, other_strides)
        s = Enum.at(strides, ax)
        if SymDim.static_eq?(s, 1), do: c, else: "(#{c}) * #{BufferPlan.to_mojo_int(s)}"
      end)

    base_expr = if base_terms == [], do: "0", else: Enum.join(base_terms, " + ")
    {dims, axis_len, axis_stride, outer_size, base_expr}
  end

  defp emit_bitonic_swap_lines(st, axis_len, val_buf, idx_buf, lo_var, hi_var, asc_expr, indent) do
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

    va_cmp = Types.to_compute("_vlo", st.input_type)
    vb_cmp = Types.to_compute("_vhi", st.input_type)

    """
    #{indent}var _vlo = #{val_buf}[unsafe_offset=#{lo_var}]
    #{indent}var _vhi = #{val_buf}[unsafe_offset=#{hi_var}]
    #{indent}var _ilo = #{idx_buf}[unsafe_offset=#{lo_var}]
    #{indent}var _ihi = #{idx_buf}[unsafe_offset=#{hi_var}]
    #{indent}var _lo_pad = _ilo >= Int32(#{axis_len})
    #{indent}var _hi_pad = _ihi >= Int32(#{axis_len})
    #{indent}var _swap = False
    #{indent}if not (_lo_pad and _hi_pad):
    #{indent}    var _clo = #{va_cmp}
    #{indent}    var _chi = #{vb_cmp}
    #{indent}    var _lo_before_hi = (not _lo_pad) and (_hi_pad or (#{val_lt.("_clo", "_chi")} or (#{val_eq.("_clo", "_chi")} and (_ilo < _ihi))))
    #{indent}    _swap = (not _lo_before_hi) if (#{asc_expr}) else _lo_before_hi
    #{indent}if _swap:
    #{indent}    #{val_buf}[unsafe_offset=#{lo_var}] = _vhi
    #{indent}    #{val_buf}[unsafe_offset=#{hi_var}] = _vlo
    #{indent}    #{idx_buf}[unsafe_offset=#{lo_var}] = _ihi
    #{indent}    #{idx_buf}[unsafe_offset=#{hi_var}] = _ilo
    """
    |> String.trim_trailing()
  end

  defp emit_gpu_sort_trivial(st) do
    kname = "_gpu_stage_#{st.id}"
    in_sc = Types.mojo_scalar(st.input_type)
    out_sc = Types.mojo_scalar(st.type)
    {_dims, _axis_len, _axis_stride, outer_size, base_expr} = sort_base_expr(st)

    write_line =
      case st.op do
        :sort -> "        b_out[unsafe_offset=_base] = b_in[unsafe_offset=_base]"
        :argsort -> "        b_out[unsafe_offset=_base] = #{out_sc}(0)"
      end

    body =
      """
          var _s = Int(block_idx.x * block_dim.x + thread_idx.x)
          if _s < #{BufferPlan.to_mojo_int(outer_size)}:
              var _base = #{base_expr}
      #{write_line}
      """
      |> String.trim_trailing()

    {params, call_args} =
      case st.op do
        :sort ->
          with_dim_params(
            [
              "    b_in: Pointer[#{in_sc}, MutAnyOrigin],",
              "    b_out: Pointer[#{out_sc}, MutAnyOrigin],"
            ],
            ["d_#{st.input}", "d_#{st.out_node}"],
            body
          )

        :argsort ->
          with_dim_params(
            ["    b_out: Pointer[#{out_sc}, MutAnyOrigin],"],
            ["d_#{st.out_node}"],
            body
          )
      end

    kernel =
      """
      def #{kname}(
      #{Enum.join(params, "\n")}
      ):
      #{body}
      """
      |> String.trim_trailing()

    grid = BufferPlan.to_mojo_int(SymDim.ceil_div(outer_size, @block_1d))

    launch =
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=#{@block_1d})"
      |> guard_launch([outer_size])

    {kernel, launch}
  end

  defp emit_gpu_sort_smem_bitonic(st, p) do
    kname = "_gpu_stage_#{st.id}"
    in_sc = Types.mojo_scalar(st.input_type)
    out_sc = Types.mojo_scalar(st.type)
    zero_val = sort_zero_val_expr(st.input_type)
    {_dims, axis_len, axis_stride, outer_size, base_expr} = sort_base_expr(st)
    stride_s = "(#{BufferPlan.to_mojo_int(axis_stride)})"
    half_p = div(p, 2)

    swap_lines =
      emit_bitonic_swap_lines(
        st,
        axis_len,
        "_sval",
        "_sidx",
        "_lo",
        "_hi",
        "(_lo & _k) == 0",
        "            "
      )

    write0 =
      case st.op do
        :sort ->
          "        b_out[unsafe_offset=_base + _t * #{stride_s}] = _sval[unsafe_offset=_t]"

        :argsort ->
          "        b_out[unsafe_offset=_base + _t * #{stride_s}] = #{out_sc}(_sidx[unsafe_offset=_t])"
      end

    write1 =
      case st.op do
        :sort ->
          "        b_out[unsafe_offset=_base + _t1 * #{stride_s}] = _sval[unsafe_offset=_t1]"

        :argsort ->
          "        b_out[unsafe_offset=_base + _t1 * #{stride_s}] = #{out_sc}(_sidx[unsafe_offset=_t1])"
      end

    body =
      """
          var _s = Int(block_idx.x)
          var _t = Int(thread_idx.x)
          var _t1 = _t + #{half_p}
          var _base = #{base_expr}
          var _sval = stack_allocation[#{p}, #{in_sc}, address_space=AddressSpace.shared]()
          var _sidx = stack_allocation[#{p}, Int32, address_space=AddressSpace.shared]()
          if _t < #{axis_len}:
              _sval[unsafe_offset=_t] = b_in[unsafe_offset=_base + _t * #{stride_s}]
              _sidx[unsafe_offset=_t] = Int32(_t)
          else:
              _sval[unsafe_offset=_t] = #{zero_val}
              _sidx[unsafe_offset=_t] = Int32(#{axis_len})
          if _t1 < #{axis_len}:
              _sval[unsafe_offset=_t1] = b_in[unsafe_offset=_base + _t1 * #{stride_s}]
              _sidx[unsafe_offset=_t1] = Int32(_t1)
          else:
              _sval[unsafe_offset=_t1] = #{zero_val}
              _sidx[unsafe_offset=_t1] = Int32(#{axis_len})
          barrier()
          var _k = 2
          while _k <= #{p}:
              var _j = _k // 2
              while _j >= 1:
                  var _lo = ((_t & (-_j)) << 1) | (_t & (_j - 1))
                  var _hi = _lo | _j
      #{swap_lines}
                  barrier()
                  _j = _j // 2
              _k = _k * 2
          if _t < #{axis_len}:
      #{write0}
          if _t1 < #{axis_len}:
      #{write1}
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

    grid = BufferPlan.to_mojo_int(outer_size)

    launch =
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=#{half_p})"
      |> guard_launch([outer_size])

    {kernel, launch}
  end

  defp emit_gpu_sort_global_bitonic(st, p, scratch) do
    init_kname = "_gpu_stage_#{st.id}_sinit"
    gstep_kname = "_gpu_stage_#{st.id}_sgstep"
    lmerge_kname = "_gpu_stage_#{st.id}_slmerge"
    wb_kname = "_gpu_stage_#{st.id}_swb"

    in_dt = Types.mojo_dtype(st.input_type)
    in_sc = Types.mojo_scalar(st.input_type)
    out_sc = Types.mojo_scalar(st.type)
    zero_val = sort_zero_val_expr(st.input_type)
    {_dims, axis_len, axis_stride, outer_size, base_expr} = sort_base_expr(st)
    stride_s = "(#{BufferPlan.to_mojo_int(axis_stride)})"

    block_n = 1024
    half_b = 512
    chunks_per_row = div(p, block_n)
    half_p = div(p, 2)

    so = Map.fetch!(scratch.sort_offsets, st.id)
    vals_off = BufferPlan.to_mojo_int(Map.fetch!(so, :vals))
    idxs_off = BufferPlan.to_mojo_int(Map.fetch!(so, :idxs))
    total_p = SymDim.mul(SymDim.max_one(outer_size), p)
    total_p_s = BufferPlan.to_mojo_int(total_p)
    vals_buf = "_svals_#{st.id}"
    idxs_buf = "_sidxs_#{st.id}"

    init_swap_lines =
      emit_bitonic_swap_lines(
        st,
        axis_len,
        "_sval",
        "_sidx",
        "_lo",
        "_hi",
        "((_chunk & 1) == 0) if _k == #{block_n} else ((_lo & _k) == 0)",
        "            "
      )

    init_body =
      """
          var _blk = Int(block_idx.x)
          var _s = _blk // #{chunks_per_row}
          var _chunk = _blk % #{chunks_per_row}
          var _t = Int(thread_idx.x)
          var _t1 = _t + #{half_b}
          var _col0 = _chunk * #{block_n} + _t
          var _col1 = _col0 + #{half_b}
          var _base = #{base_expr}
          var _sval = stack_allocation[#{block_n}, #{in_sc}, address_space=AddressSpace.shared]()
          var _sidx = stack_allocation[#{block_n}, Int32, address_space=AddressSpace.shared]()
          if _col0 < #{axis_len}:
              _sval[unsafe_offset=_t] = b_in[unsafe_offset=_base + _col0 * #{stride_s}]
              _sidx[unsafe_offset=_t] = Int32(_col0)
          else:
              _sval[unsafe_offset=_t] = #{zero_val}
              _sidx[unsafe_offset=_t] = Int32(#{axis_len})
          if _col1 < #{axis_len}:
              _sval[unsafe_offset=_t1] = b_in[unsafe_offset=_base + _col1 * #{stride_s}]
              _sidx[unsafe_offset=_t1] = Int32(_col1)
          else:
              _sval[unsafe_offset=_t1] = #{zero_val}
              _sidx[unsafe_offset=_t1] = Int32(#{axis_len})
          barrier()
          var _k = 2
          while _k <= #{block_n}:
              var _j = _k // 2
              while _j >= 1:
                  var _lo = ((_t & (-_j)) << 1) | (_t & (_j - 1))
                  var _hi = _lo | _j
      #{init_swap_lines}
                  barrier()
                  _j = _j // 2
              _k = _k * 2
          var _gbase = _s * #{p} + _chunk * #{block_n}
          b_vals[unsafe_offset=_gbase + _t] = _sval[unsafe_offset=_t]
          b_idxs[unsafe_offset=_gbase + _t] = _sidx[unsafe_offset=_t]
          b_vals[unsafe_offset=_gbase + _t1] = _sval[unsafe_offset=_t1]
          b_idxs[unsafe_offset=_gbase + _t1] = _sidx[unsafe_offset=_t1]
      """
      |> String.trim_trailing()

    {init_params, init_args} =
      with_dim_params(
        [
          "    b_in: Pointer[#{in_sc}, MutAnyOrigin],",
          "    b_vals: Pointer[#{in_sc}, MutAnyOrigin],",
          "    b_idxs: Pointer[Int32, MutAnyOrigin],"
        ],
        ["d_#{st.input}", vals_buf, idxs_buf],
        init_body
      )

    init_kernel =
      """
      def #{init_kname}(
      #{Enum.join(init_params, "\n")}
      ):
      #{init_body}
      """
      |> String.trim_trailing()

    total_pairs = SymDim.mul(outer_size, half_p)

    gstep_swap_lines =
      emit_bitonic_swap_lines(
        st,
        axis_len,
        "b_vals",
        "b_idxs",
        "_glo",
        "_ghi",
        "(_lo & _k) == 0",
        "        "
      )

    gstep_body =
      """
          var _tid = Int(block_idx.x * block_dim.x + thread_idx.x)
          if _tid < #{BufferPlan.to_mojo_int(total_pairs)}:
              var _k = Int(k_b)
              var _j = Int(j_b)
              var _s = _tid // #{half_p}
              var _pair = _tid % #{half_p}
              var _lo = ((_pair & (-_j)) << 1) | (_pair & (_j - 1))
              var _hi = _lo | _j
              var _glo = _s * #{p} + _lo
              var _ghi = _s * #{p} + _hi
      #{gstep_swap_lines}
      """
      |> String.trim_trailing()

    {gstep_params, gstep_args} =
      with_dim_params(
        [
          "    b_vals: Pointer[#{in_sc}, MutAnyOrigin],",
          "    b_idxs: Pointer[Int32, MutAnyOrigin],",
          "    k_b: Int64,",
          "    j_b: Int64,"
        ],
        [vals_buf, idxs_buf, "Int64(_k_b_#{st.id})", "Int64(_j_b_#{st.id})"],
        gstep_body
      )

    gstep_kernel =
      """
      def #{gstep_kname}(
      #{Enum.join(gstep_params, "\n")}
      ):
      #{gstep_body}
      """
      |> String.trim_trailing()

    lmerge_swap_lines =
      emit_bitonic_swap_lines(
        st,
        axis_len,
        "_sval",
        "_sidx",
        "_lo",
        "_hi",
        "_asc",
        "        "
      )

    lmerge_body =
      """
          var _blk = Int(block_idx.x)
          var _s = _blk // #{chunks_per_row}
          var _chunk = _blk % #{chunks_per_row}
          var _t = Int(thread_idx.x)
          var _t1 = _t + #{half_b}
          var _gbase = _s * #{p} + _chunk * #{block_n}
          var _sval = stack_allocation[#{block_n}, #{in_sc}, address_space=AddressSpace.shared]()
          var _sidx = stack_allocation[#{block_n}, Int32, address_space=AddressSpace.shared]()
          _sval[unsafe_offset=_t] = b_vals[unsafe_offset=_gbase + _t]
          _sidx[unsafe_offset=_t] = b_idxs[unsafe_offset=_gbase + _t]
          _sval[unsafe_offset=_t1] = b_vals[unsafe_offset=_gbase + _t1]
          _sidx[unsafe_offset=_t1] = b_idxs[unsafe_offset=_gbase + _t1]
          barrier()
          var _asc = ((_chunk * #{block_n}) & Int(k_b)) == 0
          var _j = #{half_b}
          while _j >= 1:
              var _lo = ((_t & (-_j)) << 1) | (_t & (_j - 1))
              var _hi = _lo | _j
      #{lmerge_swap_lines}
              barrier()
              _j = _j // 2
          b_vals[unsafe_offset=_gbase + _t] = _sval[unsafe_offset=_t]
          b_idxs[unsafe_offset=_gbase + _t] = _sidx[unsafe_offset=_t]
          b_vals[unsafe_offset=_gbase + _t1] = _sval[unsafe_offset=_t1]
          b_idxs[unsafe_offset=_gbase + _t1] = _sidx[unsafe_offset=_t1]
      """
      |> String.trim_trailing()

    {lmerge_params, lmerge_args} =
      with_dim_params(
        [
          "    b_vals: Pointer[#{in_sc}, MutAnyOrigin],",
          "    b_idxs: Pointer[Int32, MutAnyOrigin],",
          "    k_b: Int64,"
        ],
        [vals_buf, idxs_buf, "Int64(_k_b_#{st.id})"],
        lmerge_body
      )

    lmerge_kernel =
      """
      def #{lmerge_kname}(
      #{Enum.join(lmerge_params, "\n")}
      ):
      #{lmerge_body}
      """
      |> String.trim_trailing()

    total_out = SymDim.mul(outer_size, axis_len)

    wb_write =
      case st.op do
        :sort ->
          "        b_out[unsafe_offset=_base + _col * #{stride_s}] = b_vals[unsafe_offset=_s * #{p} + _col]"

        :argsort ->
          "        b_out[unsafe_offset=_base + _col * #{stride_s}] = #{out_sc}(b_idxs[unsafe_offset=_s * #{p} + _col])"
      end

    wb_body =
      """
          var _tid = Int(block_idx.x * block_dim.x + thread_idx.x)
          if _tid < #{BufferPlan.to_mojo_int(total_out)}:
              var _s = _tid // #{axis_len}
              var _col = _tid % #{axis_len}
              var _base = #{base_expr}
      #{wb_write}
      """
      |> String.trim_trailing()

    {wb_params, wb_args} =
      case st.op do
        :sort ->
          with_dim_params(
            [
              "    b_vals: Pointer[#{in_sc}, MutAnyOrigin],",
              "    b_out: Pointer[#{out_sc}, MutAnyOrigin],"
            ],
            [vals_buf, "d_#{st.out_node}"],
            wb_body
          )

        :argsort ->
          with_dim_params(
            [
              "    b_idxs: Pointer[Int32, MutAnyOrigin],",
              "    b_out: Pointer[#{out_sc}, MutAnyOrigin],"
            ],
            [idxs_buf, "d_#{st.out_node}"],
            wb_body
          )
      end

    wb_kernel =
      """
      def #{wb_kname}(
      #{Enum.join(wb_params, "\n")}
      ):
      #{wb_body}
      """
      |> String.trim_trailing()

    chunk_grid = BufferPlan.to_mojo_int(SymDim.mul(outer_size, chunks_per_row))
    gstep_grid = BufferPlan.to_mojo_int(SymDim.ceil_div(total_pairs, @block_1d))
    wb_grid = BufferPlan.to_mojo_int(SymDim.ceil_div(total_out, @block_1d))

    loop_lines =
      """
              var #{vals_buf} = DeviceBuffer[#{in_dt}](ctx[], _sptr.unsafe_offset(#{vals_off}).unsafe_bitcast[#{in_sc}](), #{total_p_s}, owning=False)
              var #{idxs_buf} = DeviceBuffer[DType.int32](ctx[], _sptr.unsafe_offset(#{idxs_off}).unsafe_bitcast[Int32](), #{total_p_s}, owning=False)
              ctx[].enqueue_function[#{init_kname}](#{Enum.join(init_args, ", ")}, grid_dim=#{chunk_grid}, block_dim=#{half_b})
              var _k_b_#{st.id}: Int = #{block_n * 2}
              while _k_b_#{st.id} <= #{p}:
                  var _j_b_#{st.id}: Int = _k_b_#{st.id} // 2
                  while _j_b_#{st.id} >= #{block_n}:
                      ctx[].enqueue_function[#{gstep_kname}](#{Enum.join(gstep_args, ", ")}, grid_dim=#{gstep_grid}, block_dim=#{@block_1d})
                      _j_b_#{st.id} = _j_b_#{st.id} // 2
                  ctx[].enqueue_function[#{lmerge_kname}](#{Enum.join(lmerge_args, ", ")}, grid_dim=#{chunk_grid}, block_dim=#{half_b})
                  _k_b_#{st.id} = _k_b_#{st.id} * 2
              ctx[].enqueue_function[#{wb_kname}](#{Enum.join(wb_args, ", ")}, grid_dim=#{wb_grid}, block_dim=#{@block_1d})
      """
      |> String.trim_trailing()

    launch =
      if SymDim.always_positive?(outer_size) do
        loop_lines
      else
        indented =
          loop_lines
          |> String.split("\n")
          |> Enum.map_join("\n", &("    " <> &1))

        "        if #{BufferPlan.to_mojo_int(outer_size)} > 0:\n" <> indented
      end

    kernels = Enum.join([init_kernel, gstep_kernel, lmerge_kernel, wb_kernel], "\n\n")
    {kernels, launch}
  end

  defp scan_op_code(:sum), do: 0
  defp scan_op_code(:product), do: 1
  defp scan_op_code(:min), do: 2
  defp scan_op_code(:max), do: 3

  @doc false
  def emit_gpu_cumulative_scan(st) do
    dims = Tuple.to_list(st.input_shape)
    axis = st.axis
    outer = dims |> Enum.take(axis) |> Enum.reduce(1, &SymDim.mul(&2, &1))
    scan_len = Enum.at(dims, axis)
    inner = dims |> Enum.drop(axis + 1) |> Enum.reduce(1, &SymDim.mul(&2, &1))
    slices = SymDim.mul(outer, inner)
    dt = Types.mojo_dtype(st.type)
    op_code = scan_op_code(st.scan_op)
    rev_str = if st.reverse, do: "True", else: "False"
    outer_e = BufferPlan.to_mojo_int(outer)
    sl_e = BufferPlan.to_mojo_int(scan_len)
    inner_e = BufferPlan.to_mojo_int(inner)
    slices_e = BufferPlan.to_mojo_int(slices)

    exact_half_arith? =
      st.scan_op in [:sum, :product] and st.type in [{:f, 16}, {:bf, 16}]

    launch =
      cond do
        exact_half_arith? and SymDim.static_int?(slices) ->
          grid = div(slices + @block_1d - 1, @block_1d)

          "        ctx[].enqueue_function[_dfm_gpu_cumscan_serial[#{dt}, #{op_code}, #{rev_str}]](d_#{st.input}, d_#{st.out_node}, Int64(#{outer_e}), Int64(#{sl_e}), Int64(#{inner_e}), grid_dim=#{grid}, block_dim=#{@block_1d})"
          |> guard_launch([outer, scan_len, inner])

        exact_half_arith? ->
          """
                  var _cs_slc_#{st.id} = #{slices_e}
                  ctx[].enqueue_function[_dfm_gpu_cumscan_serial[#{dt}, #{op_code}, #{rev_str}]](d_#{st.input}, d_#{st.out_node}, Int64(#{outer_e}), Int64(#{sl_e}), Int64(#{inner_e}), grid_dim=(_cs_slc_#{st.id} + #{@block_1d - 1}) // #{@block_1d}, block_dim=#{@block_1d})
          """
          |> String.trim_trailing()
          |> guard_launch([outer, scan_len, inner])

        SymDim.static_int?(scan_len) and SymDim.static_int?(slices) and
          scan_len >= 256 and slices <= 4096 ->
          "        ctx[].enqueue_function[_dfm_gpu_cumscan_block[#{dt}, #{op_code}, #{rev_str}]](d_#{st.input}, d_#{st.out_node}, Int64(#{outer_e}), Int64(#{sl_e}), Int64(#{inner_e}), grid_dim=#{slices_e}, block_dim=256)"
          |> guard_launch([outer, scan_len, inner])

        SymDim.static_int?(scan_len) and SymDim.static_int?(slices) ->
          grid = div(slices + @block_1d - 1, @block_1d)

          "        ctx[].enqueue_function[_dfm_gpu_cumscan_serial[#{dt}, #{op_code}, #{rev_str}]](d_#{st.input}, d_#{st.out_node}, Int64(#{outer_e}), Int64(#{sl_e}), Int64(#{inner_e}), grid_dim=#{grid}, block_dim=#{@block_1d})"
          |> guard_launch([outer, scan_len, inner])

        true ->
          """
                  var _cs_sl_#{st.id} = #{sl_e}
                  var _cs_slc_#{st.id} = #{slices_e}
                  if _cs_sl_#{st.id} >= 256 and _cs_slc_#{st.id} <= 4096:
                      ctx[].enqueue_function[_dfm_gpu_cumscan_block[#{dt}, #{op_code}, #{rev_str}]](d_#{st.input}, d_#{st.out_node}, Int64(#{outer_e}), Int64(_cs_sl_#{st.id}), Int64(#{inner_e}), grid_dim=_cs_slc_#{st.id}, block_dim=256)
                  else:
                      ctx[].enqueue_function[_dfm_gpu_cumscan_serial[#{dt}, #{op_code}, #{rev_str}]](d_#{st.input}, d_#{st.out_node}, Int64(#{outer_e}), Int64(_cs_sl_#{st.id}), Int64(#{inner_e}), grid_dim=(_cs_slc_#{st.id} + #{@block_1d - 1}) // #{@block_1d}, block_dim=#{@block_1d})
          """
          |> String.trim_trailing()
          |> guard_launch([outer, scan_len, inner])
      end

    {"", launch}
  end

  defp emit_gpu_sort_serial(st) do
    kname = "_gpu_stage_#{st.id}"
    in_sc = Types.mojo_scalar(st.input_type)
    out_sc = Types.mojo_scalar(st.type)
    {_dims, axis_len, axis_stride, outer_size, base_expr} = sort_base_expr(st)

    sort_body =
      Ops.emit_heapsort_body(st, "b_in", "b_out", base_expr, axis_stride, axis_len, "        ")

    body =
      """
          var _s = Int(block_idx.x * block_dim.x + thread_idx.x)
          if _s < #{BufferPlan.to_mojo_int(outer_size)}:
      #{sort_body}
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

    grid = BufferPlan.to_mojo_int(SymDim.ceil_div(outer_size, @block_1d))

    launch =
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=#{@block_1d})"
      |> guard_launch([outer_size])

    {kernel, launch}
  end
end
