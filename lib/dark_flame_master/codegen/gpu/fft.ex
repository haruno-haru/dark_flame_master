defmodule DarkFlameMaster.Codegen.GPU.FFT do
  @moduledoc false

  alias DarkFlameMaster.{BufferPlan, SymDim, Types}
  alias DarkFlameMaster.Codegen.Ops

  import DarkFlameMaster.Codegen.GPU.Common

  @block_1d 256

  @doc false
  def collect_stage_fft_intervals({:fft, st}, idx) do
    if gpu_bluestein_fft?(st) do
      m = next_pow2(2 * st.fft_length - 1)
      bw = Types.byte_width(st.type)
      outer = fft_outer_size(st)
      a_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(SymDim.mul(outer, m)), bw), 256)
      b_bytes = SymDim.align_up(SymDim.mul(m, bw), 256)
      [{{:fft, st.id, :a}, idx, idx, a_bytes}, {{:fft, st.id, :b}, idx, idx, b_bytes}]
    else
      []
    end
  end

  def collect_stage_fft_intervals(_stage, _idx), do: []

  defp pow2?(n) when is_integer(n) and n > 0, do: Bitwise.band(n, n - 1) == 0
  defp pow2?(_), do: false

  defp int_log2(1), do: 0
  defp int_log2(n) when is_integer(n) and n > 1, do: 1 + int_log2(div(n, 2))

  @doc false
  def static_pow2_smem_fft?(st) do
    is_integer(st.fft_length) and st.fft_length >= 2 and st.fft_length <= 1024 and
      pow2?(st.fft_length) and not SymDim.static_eq?(st.size, 0)
  end

  defp static_pow2_global_fft?(st) do
    is_integer(st.fft_length) and st.fft_length > 1024 and pow2?(st.fft_length) and
      not SymDim.static_eq?(st.size, 0)
  end

  @doc false
  def gpu_bluestein_fft?(st) do
    is_integer(st.fft_length) and st.fft_length > 256 and not pow2?(st.fft_length) and
      not SymDim.static_eq?(st.size, 0)
  end

  defp fft_outer_size(st) do
    out_dims = Tuple.to_list(st.out_shape)
    rank = length(out_dims)
    other_axes = Enum.to_list(0..(rank - 1)//1) -- [st.axis]
    other_dims = Enum.map(other_axes, &Enum.at(out_dims, &1))
    Types.shape_size(List.to_tuple(other_dims))
  end

  defp fft_slice_indexing(st) do
    in_dims = Tuple.to_list(st.input_shape)
    out_dims = Tuple.to_list(st.out_shape)
    in_strides = Types.row_major_strides(st.input_shape)
    out_strides = Types.row_major_strides(st.out_shape)
    rank = length(in_dims)
    axis = st.axis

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

    %{
      in_axis_len: Enum.at(in_dims, axis),
      in_stride: Enum.at(in_strides, axis),
      out_stride: Enum.at(out_strides, axis),
      outer_size: outer_size,
      in_base_expr: if(in_base_terms == [], do: "0", else: Enum.join(in_base_terms, " + ")),
      out_base_expr: if(out_base_terms == [], do: "0", else: Enum.join(out_base_terms, " + "))
    }
  end

  @doc false
  def emit_gpu_fft(st, scratch) do
    cond do
      st.fft_length == 1 ->
        emit_gpu_fft_len1(st)

      static_pow2_smem_fft?(st) ->
        emit_gpu_fft_smem_radix2(st)

      static_pow2_global_fft?(st) ->
        emit_gpu_fft_global_radix2(st)

      gpu_bluestein_fft?(st) ->
        emit_gpu_fft_bluestein(st, scratch)

      true ->
        emit_gpu_fft_direct_dft(st)
    end
  end

  defp emit_gpu_fft_len1(st) do
    kname = "_gpu_stage_#{st.id}"
    in_sc = Types.mojo_scalar(st.input_type)
    out_sc = Types.mojo_scalar(st.type)
    comp_type = Types.complex_component_type(st.type)
    fsc = Types.mojo_scalar(comp_type)
    eps_lit = Types.format_literal(st.eps, comp_type)
    zero_c = Types.format_literal(0, st.type)
    idx = fft_slice_indexing(st)
    in_val = Types.cast_expr("b_in[unsafe_offset=_in_base]", st.input_type, st.type)

    body =
      """
          var _s = Int(block_idx.x * block_dim.x + thread_idx.x)
          if _s < #{BufferPlan.to_mojo_int(idx.outer_size)}:
              var _in_base = #{idx.in_base_expr}
              var _out_base = #{idx.out_base_expr}
              var _v = #{in_val} if #{BufferPlan.to_mojo_int(idx.in_axis_len)} > 0 else #{zero_c}
              if abs(_v.re) <= #{eps_lit}:
                  _v.re = #{fsc}(0.0)
              if abs(_v.im) <= #{eps_lit}:
                  _v.im = #{fsc}(0.0)
              b_out[unsafe_offset=_out_base] = _v
      """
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

    grid = BufferPlan.to_mojo_int(SymDim.ceil_div(idx.outer_size, @block_1d))

    launch =
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=#{@block_1d})"
      |> guard_launch([idx.outer_size])

    {kernel, launch}
  end

  defp emit_gpu_fft_smem_radix2(st) do
    kname = "_gpu_stage_#{st.id}"
    n = st.fft_length
    log_n = int_log2(n)
    tpb = min(256, n)
    half_n = div(n, 2)

    in_sc = Types.mojo_scalar(st.input_type)
    out_sc = Types.mojo_scalar(st.type)
    comp_type = Types.complex_component_type(st.type)
    fsc = Types.mojo_scalar(comp_type)
    eps_lit = Types.format_literal(st.eps, comp_type)
    zero_c = Types.format_literal(0, st.type)
    sign_val = if st.op == :ifft, do: 1.0, else: -1.0
    sign_lit = Types.format_literal(sign_val, comp_type)
    sign_two_pi = Types.format_literal(sign_val * 6.283185307179586476925286766559, comp_type)
    inv_n_lit = Types.format_literal(1.0 / n, comp_type)
    idx = fft_slice_indexing(st)

    in_stride_e = BufferPlan.to_mojo_int(idx.in_stride)
    out_stride_e = BufferPlan.to_mojo_int(idx.out_stride)
    in_len_e = BufferPlan.to_mojo_int(idx.in_axis_len)

    in_val =
      Types.cast_expr(
        "b_in[unsafe_offset=_in_base + _j * #{in_stride_e}]",
        st.input_type,
        st.type
      )

    inv_scale_line =
      if st.op == :ifft do
        "        _res = #{out_sc}(_res.re * #{inv_n_lit}, _res.im * #{inv_n_lit})"
      else
        nil
      end

    store_lines =
      [
        "    var _k = _tid",
        "    while _k < #{n}:",
        "        var _res = _smem[unsafe_offset=_k]",
        inv_scale_line,
        "        if abs(_res.re) <= #{eps_lit}:",
        "            _res.re = #{fsc}(0.0)",
        "        if abs(_res.im) <= #{eps_lit}:",
        "            _res.im = #{fsc}(0.0)",
        "        b_out[unsafe_offset=_out_base + _k * #{out_stride_e}] = _res",
        "        _k += #{tpb}"
      ]
      |> Enum.reject(&is_nil/1)
      |> Enum.join("\n")

    body =
      """
          var _s = Int(block_idx.x)
          var _tid = Int(thread_idx.x)
          var _in_base = #{idx.in_base_expr}
          var _out_base = #{idx.out_base_expr}
          var _smem = stack_allocation[#{n}, #{out_sc}, address_space=AddressSpace.shared]()
          var _j = _tid
          while _j < #{n}:
              var _rev = 0
              var _tmp = _j
              for _ in range(#{log_n}):
                  _rev = (_rev << 1) | (_tmp & 1)
                  _tmp >>= 1
              var _val = #{zero_c}
              if _j < #{in_len_e}:
                  _val = #{in_val}
              _smem[unsafe_offset=_rev] = _val
              _j += #{tpb}
          barrier()
          var _half = 1
          while _half < #{n}:
              var _step = _half << 1
              var _ang_step = #{sign_two_pi} / #{fsc}(_step)
              var _bf = _tid
              while _bf < #{half_n}:
                  var _blk = _bf // _half
                  var _kk = _bf % _half
                  var _w = #{out_sc}(#{fsc}(1.0), #{fsc}(0.0))
                  if _half == 2 and _kk == 1:
                      _w = #{out_sc}(#{fsc}(0.0), #{sign_lit})
                  elif _kk != 0:
                      var _a = _ang_step * #{fsc}(_kk)
                      _w = #{out_sc}(cos(_a), sin(_a))
                  var _i0 = _blk * _step + _kk
                  var _i1 = _i0 + _half
                  var _u = _smem[unsafe_offset=_i0]
                  var _v = _w * _smem[unsafe_offset=_i1]
                  _smem[unsafe_offset=_i0] = _u + _v
                  _smem[unsafe_offset=_i1] = _u - _v
                  _bf += #{tpb}
              barrier()
              _half = _step
      #{store_lines}
      """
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

    launch =
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{BufferPlan.to_mojo_int(idx.outer_size)}, block_dim=#{tpb})"
      |> guard_launch([idx.outer_size])

    {kernel, launch}
  end

  defp emit_gpu_fft_global_radix2(st) do
    n = st.fft_length
    log_n = int_log2(n)
    half_n = div(n, 2)
    k_rev = "_gpu_stage_#{st.id}_rev"
    k_bf = "_gpu_stage_#{st.id}_bf"
    k_fin = "_gpu_stage_#{st.id}_fin"

    in_sc = Types.mojo_scalar(st.input_type)
    out_sc = Types.mojo_scalar(st.type)
    comp_type = Types.complex_component_type(st.type)
    fsc = Types.mojo_scalar(comp_type)
    eps_lit = Types.format_literal(st.eps, comp_type)
    zero_c = Types.format_literal(0, st.type)
    sign_val = if st.op == :ifft, do: 1.0, else: -1.0
    sign_lit = Types.format_literal(sign_val, comp_type)
    sign_two_pi = Types.format_literal(sign_val * 6.283185307179586476925286766559, comp_type)
    inv_n_lit = Types.format_literal(1.0 / n, comp_type)
    idx = fft_slice_indexing(st)

    in_stride_e = BufferPlan.to_mojo_int(idx.in_stride)
    out_stride_e = BufferPlan.to_mojo_int(idx.out_stride)
    in_len_e = BufferPlan.to_mojo_int(idx.in_axis_len)
    total_e = BufferPlan.to_mojo_int(st.size)
    total_bf = SymDim.mul(idx.outer_size, half_n)
    total_bf_e = BufferPlan.to_mojo_int(total_bf)

    in_val =
      Types.cast_expr(
        "b_in[unsafe_offset=_in_base + _j * #{in_stride_e}]",
        st.input_type,
        st.type
      )

    rev_body =
      """
          var _t = Int(block_idx.x * block_dim.x + thread_idx.x)
          if _t < #{total_e}:
              var _s = _t // #{n}
              var _j = _t % #{n}
              var _in_base = #{idx.in_base_expr}
              var _out_base = #{idx.out_base_expr}
              var _rev = 0
              var _tmp = _j
              for _ in range(#{log_n}):
                  _rev = (_rev << 1) | (_tmp & 1)
                  _tmp >>= 1
              var _val = #{zero_c}
              if _j < #{in_len_e}:
                  _val = #{in_val}
              b_out[unsafe_offset=_out_base + _rev * #{out_stride_e}] = _val
      """
      |> String.trim_trailing()

    {rev_params, rev_args} =
      with_dim_params(
        [
          "    b_in: Pointer[#{in_sc}, MutAnyOrigin],",
          "    b_out: Pointer[#{out_sc}, MutAnyOrigin],"
        ],
        [dev_arg(st.input, st.input_type), dev_arg(st.out_node, st.type)],
        rev_body
      )

    bf_body =
      """
          var _t = Int(block_idx.x * block_dim.x + thread_idx.x)
          if _t < #{total_bf_e}:
              var _s = _t // #{half_n}
              var _bf = _t % #{half_n}
              var _out_base = #{idx.out_base_expr}
              var _half = Int(_half_i)
              var _step = _half << 1
              var _blk = _bf // _half
              var _kk = _bf % _half
              var _w = #{out_sc}(#{fsc}(1.0), #{fsc}(0.0))
              if _half == 2 and _kk == 1:
                  _w = #{out_sc}(#{fsc}(0.0), #{sign_lit})
              elif _kk != 0:
                  var _a = (#{sign_two_pi} / #{fsc}(_step)) * #{fsc}(_kk)
                  _w = #{out_sc}(cos(_a), sin(_a))
              var _i0 = _blk * _step + _kk
              var _i1 = _i0 + _half
              var _p0 = _out_base + _i0 * #{out_stride_e}
              var _p1 = _out_base + _i1 * #{out_stride_e}
              var _u = b_out[unsafe_offset=_p0]
              var _v = _w * b_out[unsafe_offset=_p1]
              b_out[unsafe_offset=_p0] = _u + _v
              b_out[unsafe_offset=_p1] = _u - _v
      """
      |> String.trim_trailing()

    {bf_params, bf_args} =
      with_dim_params(
        [
          "    b_out: Pointer[#{out_sc}, MutAnyOrigin],",
          "    _half_i: Int64,"
        ],
        [dev_arg(st.out_node, st.type), "Int64(_fh_#{st.id})"],
        bf_body
      )

    inv_scale_line =
      if st.op == :ifft do
        "        _res = #{out_sc}(_res.re * #{inv_n_lit}, _res.im * #{inv_n_lit})"
      else
        nil
      end

    fin_body =
      [
        "    var _t = Int(block_idx.x * block_dim.x + thread_idx.x)",
        "    if _t < #{total_e}:",
        "        var _res = b_out[unsafe_offset=_t]",
        inv_scale_line,
        "        if abs(_res.re) <= #{eps_lit}:",
        "            _res.re = #{fsc}(0.0)",
        "        if abs(_res.im) <= #{eps_lit}:",
        "            _res.im = #{fsc}(0.0)",
        "        b_out[unsafe_offset=_t] = _res"
      ]
      |> Enum.reject(&is_nil/1)
      |> Enum.join("\n")

    {fin_params, fin_args} =
      with_dim_params(
        ["    b_out: Pointer[#{out_sc}, MutAnyOrigin],"],
        [dev_arg(st.out_node, st.type)],
        fin_body
      )

    kernels =
      """
      def #{k_rev}(
      #{Enum.join(rev_params, "\n")}
      ):
      #{rev_body}

      def #{k_bf}(
      #{Enum.join(bf_params, "\n")}
      ):
      #{bf_body}

      def #{k_fin}(
      #{Enum.join(fin_params, "\n")}
      ):
      #{fin_body}
      """
      |> String.trim_trailing()

    grid_all = BufferPlan.to_mojo_int(SymDim.ceil_div(st.size, @block_1d))
    grid_bf = BufferPlan.to_mojo_int(SymDim.ceil_div(total_bf, @block_1d))

    launch =
      """
              ctx[].enqueue_function[#{k_rev}](#{Enum.join(rev_args, ", ")}, grid_dim=#{grid_all}, block_dim=#{@block_1d})
              var _fh_#{st.id} = 1
              while _fh_#{st.id} < #{n}:
                  ctx[].enqueue_function[#{k_bf}](#{Enum.join(bf_args, ", ")}, grid_dim=#{grid_bf}, block_dim=#{@block_1d})
                  _fh_#{st.id} <<= 1
              ctx[].enqueue_function[#{k_fin}](#{Enum.join(fin_args, ", ")}, grid_dim=#{grid_all}, block_dim=#{@block_1d})
      """
      |> String.trim_trailing()
      |> guard_launch([idx.outer_size])

    {kernels, launch}
  end

  defp emit_gpu_fft_bluestein(st, scratch) do
    {a_off, b_off, m} = Map.fetch!(scratch.fft_offsets, st.id)
    n = st.fft_length
    log_m = int_log2(m)
    half_m = div(m, 2)

    k_b_init = "_gpu_stage_#{st.id}_binit"
    k_a_init = "_gpu_stage_#{st.id}_ainit"
    k_bf = "_gpu_stage_#{st.id}_bf"
    k_mul = "_gpu_stage_#{st.id}_mul"
    k_swap = "_gpu_stage_#{st.id}_swap"
    k_fin = "_gpu_stage_#{st.id}_fin"

    in_sc = Types.mojo_scalar(st.input_type)
    out_sc = Types.mojo_scalar(st.type)
    buf_dt = Types.buffer_dtype(st.type)
    buf_sc = Types.buffer_scalar(st.type)
    comp_type = Types.complex_component_type(st.type)
    fsc = Types.mojo_scalar(comp_type)
    eps_lit = Types.format_literal(st.eps, comp_type)
    zero_c = Types.format_literal(0, st.type)
    sign_val = if st.op == :ifft, do: 1.0, else: -1.0
    sign_pi = Types.format_literal(sign_val * 3.1415926535897932384626433832795, comp_type)
    two_pi = Types.format_literal(6.283185307179586476925286766559, comp_type)
    scale_val = if st.op == :ifft, do: 1.0 / (m * n), else: 1.0 / m
    scale_lit = Types.format_literal(scale_val, comp_type)
    idx = fft_slice_indexing(st)

    in_stride_e = BufferPlan.to_mojo_int(idx.in_stride)
    out_stride_e = BufferPlan.to_mojo_int(idx.out_stride)
    in_len_e = BufferPlan.to_mojo_int(idx.in_axis_len)
    outer_e = BufferPlan.to_mojo_int(idx.outer_size)
    a_elems = SymDim.mul(idx.outer_size, m)
    a_elems_e = BufferPlan.to_mojo_int(a_elems)
    a_buf_cnt = BufferPlan.to_mojo_int(Types.buffer_elem_count(SymDim.max_one(a_elems), st.type))
    b_buf_cnt = BufferPlan.to_mojo_int(Types.buffer_elem_count(m, st.type))
    total_bf_a = SymDim.mul(idx.outer_size, half_m)

    in_val =
      Types.cast_expr(
        "b_in[unsafe_offset=_in_base + _j * #{in_stride_e}]",
        st.input_type,
        st.type
      )

    b_init_body =
      """
          var _j = Int(block_idx.x * block_dim.x + thread_idx.x)
          if _j < #{m}:
              var _rev = 0
              var _tmp = _j
              for _ in range(#{log_m}):
                  _rev = (_rev << 1) | (_tmp & 1)
                  _tmp >>= 1
              var _val = #{zero_c}
              var _d = _j if _j < #{n} else (#{m} - _j)
              if _d < #{n}:
                  var _d2 = (_d * _d) % #{2 * n}
                  var _ang = (#{sign_pi} * #{fsc}(_d2)) / #{fsc}(#{n})
                  _val = #{out_sc}(cos(_ang), -sin(_ang))
              b_b[unsafe_offset=_rev] = _val
      """
      |> String.trim_trailing()

    a_init_body =
      """
          var _t = Int(block_idx.x * block_dim.x + thread_idx.x)
          if _t < #{a_elems_e}:
              var _s = _t // #{m}
              var _j = _t % #{m}
              var _rev = 0
              var _tmp = _j
              for _ in range(#{log_m}):
                  _rev = (_rev << 1) | (_tmp & 1)
                  _tmp >>= 1
              var _val = #{zero_c}
              if _j < #{n} and _j < #{in_len_e}:
                  var _in_base = #{idx.in_base_expr}
                  var _j2 = (_j * _j) % #{2 * n}
                  var _ang = (#{sign_pi} * #{fsc}(_j2)) / #{fsc}(#{n})
                  var _w = #{out_sc}(cos(_ang), sin(_ang))
                  _val = #{in_val} * _w
              b_a[unsafe_offset=_s * #{m} + _rev] = _val
      """
      |> String.trim_trailing()

    {a_init_params, a_init_args} =
      with_dim_params(
        [
          "    b_in: Pointer[#{in_sc}, MutAnyOrigin],",
          "    b_a: Pointer[#{out_sc}, MutAnyOrigin],"
        ],
        [dev_arg(st.input, st.input_type), "_pa_#{st.id}"],
        a_init_body
      )

    bf_body =
      """
          var _t = Int(block_idx.x * block_dim.x + thread_idx.x)
          var _total_bf = Int(_slices_i) * #{half_m}
          if _t < _total_bf:
              var _s = _t // #{half_m}
              var _bf = _t % #{half_m}
              var _half = Int(_half_i)
              var _step = _half << 1
              var _blk = _bf // _half
              var _kk = _bf % _half
              var _sign = #{fsc}(_sign_i)
              var _w = #{out_sc}(#{fsc}(1.0), #{fsc}(0.0))
              if _half == 2 and _kk == 1:
                  _w = #{out_sc}(#{fsc}(0.0), _sign)
              elif _kk != 0:
                  var _a = ((_sign * #{two_pi}) / #{fsc}(_step)) * #{fsc}(_kk)
                  _w = #{out_sc}(cos(_a), sin(_a))
              var _base = _s * #{m}
              var _i0 = _base + _blk * _step + _kk
              var _i1 = _i0 + _half
              var _u = buf[unsafe_offset=_i0]
              var _v = _w * buf[unsafe_offset=_i1]
              buf[unsafe_offset=_i0] = _u + _v
              buf[unsafe_offset=_i1] = _u - _v
      """
      |> String.trim_trailing()

    mul_body =
      """
          var _t = Int(block_idx.x * block_dim.x + thread_idx.x)
          if _t < #{a_elems_e}:
              var _k = _t % #{m}
              b_a[unsafe_offset=_t] = b_a[unsafe_offset=_t] * b_b[unsafe_offset=_k]
      """
      |> String.trim_trailing()

    {mul_params, mul_args} =
      with_dim_params(
        [
          "    b_a: Pointer[#{out_sc}, MutAnyOrigin],",
          "    b_b: Pointer[#{out_sc}, MutAnyOrigin],"
        ],
        ["_pa_#{st.id}", "_pb_#{st.id}"],
        mul_body
      )

    swap_body =
      """
          var _t = Int(block_idx.x * block_dim.x + thread_idx.x)
          if _t < #{a_elems_e}:
              var _s = _t // #{m}
              var _j = _t % #{m}
              var _rev = 0
              var _tmp = _j
              for _ in range(#{log_m}):
                  _rev = (_rev << 1) | (_tmp & 1)
                  _tmp >>= 1
              if _j < _rev:
                  var _p0 = _s * #{m} + _j
                  var _p1 = _s * #{m} + _rev
                  var _tmp_v = b_a[unsafe_offset=_p0]
                  b_a[unsafe_offset=_p0] = b_a[unsafe_offset=_p1]
                  b_a[unsafe_offset=_p1] = _tmp_v
      """
      |> String.trim_trailing()

    {swap_params, swap_args} =
      with_dim_params(
        ["    b_a: Pointer[#{out_sc}, MutAnyOrigin],"],
        ["_pa_#{st.id}"],
        swap_body
      )

    fin_body =
      """
          var _t = Int(block_idx.x * block_dim.x + thread_idx.x)
          if _t < #{BufferPlan.to_mojo_int(st.size)}:
              var _s = _t // #{n}
              var _k = _t % #{n}
              var _out_base = #{idx.out_base_expr}
              var _k2 = (_k * _k) % #{2 * n}
              var _ang = (#{sign_pi} * #{fsc}(_k2)) / #{fsc}(#{n})
              var _w = #{out_sc}(cos(_ang), sin(_ang))
              var _c = b_a[unsafe_offset=_s * #{m} + _k] * _w
              var _res = #{out_sc}(_c.re * #{scale_lit}, _c.im * #{scale_lit})
              if abs(_res.re) <= #{eps_lit}:
                  _res.re = #{fsc}(0.0)
              if abs(_res.im) <= #{eps_lit}:
                  _res.im = #{fsc}(0.0)
              b_out[unsafe_offset=_out_base + _k * #{out_stride_e}] = _res
      """
      |> String.trim_trailing()

    {fin_params, fin_args} =
      with_dim_params(
        [
          "    b_a: Pointer[#{out_sc}, MutAnyOrigin],",
          "    b_out: Pointer[#{out_sc}, MutAnyOrigin],"
        ],
        ["_pa_#{st.id}", dev_arg(st.out_node, st.type)],
        fin_body
      )

    kernels =
      """
      def #{k_b_init}(
          b_b: Pointer[#{out_sc}, MutAnyOrigin],
      ):
      #{b_init_body}

      def #{k_a_init}(
      #{Enum.join(a_init_params, "\n")}
      ):
      #{a_init_body}

      def #{k_bf}(
          buf: Pointer[#{out_sc}, MutAnyOrigin],
          _slices_i: Int64,
          _half_i: Int64,
          _sign_i: Int64,
      ):
      #{bf_body}

      def #{k_mul}(
      #{Enum.join(mul_params, "\n")}
      ):
      #{mul_body}

      def #{k_swap}(
      #{Enum.join(swap_params, "\n")}
      ):
      #{swap_body}

      def #{k_fin}(
      #{Enum.join(fin_params, "\n")}
      ):
      #{fin_body}
      """
      |> String.trim_trailing()

    grid_b = BufferPlan.to_mojo_int(SymDim.ceil_div(m, @block_1d))
    grid_b_bf = BufferPlan.to_mojo_int(SymDim.ceil_div(half_m, @block_1d))
    grid_a = BufferPlan.to_mojo_int(SymDim.ceil_div(a_elems, @block_1d))
    grid_a_bf = BufferPlan.to_mojo_int(SymDim.ceil_div(total_bf_a, @block_1d))
    grid_fin = BufferPlan.to_mojo_int(SymDim.ceil_div(st.size, @block_1d))

    launch =
      """
              var _ffta_#{st.id} = DeviceBuffer[#{buf_dt}](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(a_off)}).unsafe_bitcast[#{buf_sc}](), #{a_buf_cnt}, owning=False)
              var _fftb_#{st.id} = DeviceBuffer[#{buf_dt}](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(b_off)}).unsafe_bitcast[#{buf_sc}](), #{b_buf_cnt}, owning=False)
              var _pa_#{st.id} = Pointer[#{out_sc}, MutAnyOrigin](unsafe_from_address=Int(_ffta_#{st.id}.unsafe_ptr()))
              var _pb_#{st.id} = Pointer[#{out_sc}, MutAnyOrigin](unsafe_from_address=Int(_fftb_#{st.id}.unsafe_ptr()))
              ctx[].enqueue_function[#{k_b_init}](_pb_#{st.id}, grid_dim=#{grid_b}, block_dim=#{@block_1d})
              var _hb_#{st.id} = 1
              while _hb_#{st.id} < #{m}:
                  ctx[].enqueue_function[#{k_bf}](_pb_#{st.id}, Int64(1), Int64(_hb_#{st.id}), Int64(-1), grid_dim=#{grid_b_bf}, block_dim=#{@block_1d})
                  _hb_#{st.id} <<= 1
              ctx[].enqueue_function[#{k_a_init}](#{Enum.join(a_init_args, ", ")}, grid_dim=#{grid_a}, block_dim=#{@block_1d})
              var _ha_#{st.id} = 1
              while _ha_#{st.id} < #{m}:
                  ctx[].enqueue_function[#{k_bf}](_pa_#{st.id}, Int64(#{outer_e}), Int64(_ha_#{st.id}), Int64(-1), grid_dim=#{grid_a_bf}, block_dim=#{@block_1d})
                  _ha_#{st.id} <<= 1
              ctx[].enqueue_function[#{k_mul}](#{Enum.join(mul_args, ", ")}, grid_dim=#{grid_a}, block_dim=#{@block_1d})
              ctx[].enqueue_function[#{k_swap}](#{Enum.join(swap_args, ", ")}, grid_dim=#{grid_a}, block_dim=#{@block_1d})
              var _hi_#{st.id} = 1
              while _hi_#{st.id} < #{m}:
                  ctx[].enqueue_function[#{k_bf}](_pa_#{st.id}, Int64(#{outer_e}), Int64(_hi_#{st.id}), Int64(1), grid_dim=#{grid_a_bf}, block_dim=#{@block_1d})
                  _hi_#{st.id} <<= 1
              ctx[].enqueue_function[#{k_fin}](#{Enum.join(fin_args, ", ")}, grid_dim=#{grid_fin}, block_dim=#{@block_1d})
      """
      |> String.trim_trailing()
      |> guard_launch([idx.outer_size])

    {kernels, launch}
  end

  defp emit_gpu_fft_direct_dft(st) do
    kname = "_gpu_stage_#{st.id}"
    in_sc = Types.mojo_scalar(st.input_type)
    out_sc = Types.mojo_scalar(st.type)
    comp_type = Types.complex_component_type(st.type)
    fsc = Types.mojo_scalar(comp_type)
    eps_lit = Types.format_literal(st.eps, comp_type)
    zero_c = Types.format_literal(0, st.type)
    sign_val = if st.op == :ifft, do: 1.0, else: -1.0
    sign_two_pi = Types.format_literal(sign_val * 6.283185307179586476925286766559, comp_type)
    idx = fft_slice_indexing(st)

    n_e = BufferPlan.to_mojo_int(st.fft_length)
    in_len_e = BufferPlan.to_mojo_int(idx.in_axis_len)
    in_stride_e = BufferPlan.to_mojo_int(idx.in_stride)
    out_stride_e = BufferPlan.to_mojo_int(idx.out_stride)

    in_val =
      Types.cast_expr(
        "b_in[unsafe_offset=_in_base + _j * #{in_stride_e}]",
        st.input_type,
        st.type
      )

    inv_scale_line =
      if st.op == :ifft do
        "        var _inv_n = #{fsc}(1.0) / #{fsc}(_n)\n        _acc = #{out_sc}(_acc.re * _inv_n, _acc.im * _inv_n)"
      else
        nil
      end

    body =
      [
        "    var _t = Int(block_idx.x * block_dim.x + thread_idx.x)",
        "    if _t < #{BufferPlan.to_mojo_int(st.size)}:",
        "        var _n = #{n_e}",
        "        var _s = _t // _n",
        "        var _k = _t % _n",
        "        var _in_base = #{idx.in_base_expr}",
        "        var _out_base = #{idx.out_base_expr}",
        "        var _copy_len = min(_n, #{in_len_e})",
        "        var _ang_base = #{sign_two_pi} / #{fsc}(_n)",
        "        var _acc = #{zero_c}",
        "        for _j in range(_copy_len):",
        "            var _xv = #{in_val}",
        "            var _jk = (_j * _k) % _n",
        "            if _jk == 0:",
        "                _acc = _acc + _xv",
        "            else:",
        "                var _a = _ang_base * #{fsc}(_jk)",
        "                _acc = _acc + _xv * #{out_sc}(cos(_a), sin(_a))",
        inv_scale_line,
        "        if abs(_acc.re) <= #{eps_lit}:",
        "            _acc.re = #{fsc}(0.0)",
        "        if abs(_acc.im) <= #{eps_lit}:",
        "            _acc.im = #{fsc}(0.0)",
        "        b_out[unsafe_offset=_out_base + _k * #{out_stride_e}] = _acc"
      ]
      |> Enum.reject(&is_nil/1)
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
end
