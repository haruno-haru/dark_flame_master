defmodule DarkFlameMaster.Codegen.GPU.Linalg do
  @moduledoc false

  alias DarkFlameMaster.{BufferPlan, SymDim, Types}

  import DarkFlameMaster.Codegen.GPU.Common

  @block_1d 256

  @doc false
  def collect_stage_linalg_intervals({:eigh, st}, idx) do
    if SymDim.static_eq?(st.size, 0) do
      []
    else
      dims = Tuple.to_list(st.input_shape)
      rank = length(dims)
      n = List.last(dims)
      num_batches = Types.shape_size(List.to_tuple(Enum.take(dims, rank - 2)))
      work_type = gpu_linalg_compute_type(st.evecs_type)

      comp_type =
        if Types.complex_type?(work_type),
          do: Types.complex_component_type(work_type),
          else: work_type

      nn = SymDim.mul(num_batches, SymDim.mul(n, n))
      wn = SymDim.mul(num_batches, n)

      mat_bytes =
        SymDim.align_up(SymDim.mul(SymDim.max_one(nn), Types.byte_width(work_type)), 256)

      w_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(wn), Types.byte_width(comp_type)), 256)

      [
        {{:linalg, st.id, :a}, idx, idx, mat_bytes},
        {{:linalg, st.id, :v}, idx, idx, mat_bytes},
        {{:linalg, st.id, :w}, idx, idx, w_bytes}
      ]
    end
  end

  def collect_stage_linalg_intervals({:svd, st}, idx) do
    if SymDim.static_eq?(st.size, 0) do
      []
    else
      {u_elems, v_elems, s_elems, hw_elems} = gpu_svd_work_counts(st)
      work_type = gpu_linalg_compute_type(st.type)
      bw = Types.byte_width(work_type)
      u_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(u_elems), bw), 256)
      v_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(v_elems), bw), 256)
      s_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(s_elems), bw), 256)
      hw_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(hw_elems), bw), 256)

      [
        {{:linalg, st.id, :u}, idx, idx, u_bytes},
        {{:linalg, st.id, :v}, idx, idx, v_bytes},
        {{:linalg, st.id, :s}, idx, idx, s_bytes},
        {{:linalg, st.id, :hw}, idx, idx, hw_bytes},
        {{:linalg, st.id, :ht}, idx, idx, s_bytes}
      ]
    end
  end

  def collect_stage_linalg_intervals({:cholesky, st}, idx) do
    if SymDim.static_eq?(st.size, 0) do
      []
    else
      work_type = gpu_linalg_compute_type(st.type)
      bw = Types.byte_width(work_type)
      a_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(st.size), bw), 256)
      [{{:linalg, st.id, :a}, idx, idx, a_bytes}]
    end
  end

  def collect_stage_linalg_intervals({:lu, st}, idx) do
    if SymDim.static_eq?(st.size, 0) do
      []
    else
      dims = Tuple.to_list(st.input_shape)
      rank = length(dims)
      n = List.last(dims)
      num_batches = Types.shape_size(List.to_tuple(Enum.take(dims, rank - 2)))
      work_type = gpu_linalg_compute_type(st.type)
      bw = Types.byte_width(work_type)
      w_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(st.size), bw), 256)
      p_elems = SymDim.mul(num_batches, n)
      p_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(p_elems), 4), 256)
      [{{:linalg, st.id, :w}, idx, idx, w_bytes}, {{:linalg, st.id, :p}, idx, idx, p_bytes}]
    end
  end

  def collect_stage_linalg_intervals({:solve, st}, idx) do
    if SymDim.static_eq?(st.size, 0) do
      []
    else
      a_dims = Tuple.to_list(st.a_shape)
      a_rank = length(a_dims)
      n = List.last(a_dims)
      num_batches = Types.shape_size(List.to_tuple(Enum.take(a_dims, a_rank - 2)))
      work_type = gpu_linalg_compute_type(st.type)
      bw = Types.byte_width(work_type)
      a_elems = Types.shape_size(st.a_shape)
      p_elems = SymDim.mul(num_batches, n)
      w_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(a_elems), bw), 256)
      p_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(p_elems), 4), 256)
      x_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(st.size), bw), 256)

      [
        {{:linalg, st.id, :w}, idx, idx, w_bytes},
        {{:linalg, st.id, :p}, idx, idx, p_bytes},
        {{:linalg, st.id, :x}, idx, idx, x_bytes}
      ]
    end
  end

  def collect_stage_linalg_intervals({:determinant, st}, idx) do
    if SymDim.static_eq?(st.size, 0) or gpu_det_small?(st) do
      []
    else
      work_type = gpu_linalg_compute_type(st.type)
      bw = Types.byte_width(work_type)
      a_elems = Types.shape_size(st.input_shape)
      w_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(a_elems), bw), 256)
      [{{:linalg, st.id, :w}, idx, idx, w_bytes}]
    end
  end

  def collect_stage_linalg_intervals({:qr, st}, idx) do
    if SymDim.static_eq?(st.size, 0) do
      []
    else
      {r_elems, q_elems, t_elems} = gpu_qr_work_counts(st)
      work_type = gpu_linalg_compute_type(st.type)
      bw = Types.byte_width(work_type)
      r_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(r_elems), bw), 256)
      q_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(q_elems), bw), 256)
      t_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(t_elems), bw), 256)

      [
        {{:linalg, st.id, :r}, idx, idx, r_bytes},
        {{:linalg, st.id, :q}, idx, idx, q_bytes},
        {{:linalg, st.id, :t}, idx, idx, t_bytes}
      ]
    end
  end

  def collect_stage_linalg_intervals(_stage, _idx), do: []

  @doc false
  def emit_gpu_triangular_solve(st) do
    kname = "_gpu_stage_#{st.id}"
    sc = Types.mojo_scalar(st.type)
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

    b_load = Types.to_compute("b_b[unsafe_offset=#{bx_off.("_i")}]", st.type)
    a_ij = Types.to_compute("b_a[unsafe_offset=#{a_off.("_i", "_j")}]", st.type)
    x_j = Types.to_compute("b_out[unsafe_offset=#{bx_off.("_j")}]", st.type)
    a_ii = Types.to_compute("b_a[unsafe_offset=#{a_off.("_i", "_i")}]", st.type)
    x_i = Types.from_compute("_sum / #{a_ii}", st.type)

    body =
      """
          var _bc = Int(block_idx.x * block_dim.x + thread_idx.x)
          if _bc < #{BufferPlan.to_mojo_int(total_cols)}:
              var _batch = _bc // #{n_s}
              var _col = _bc % #{n_s}
              var _a_base = _batch * #{m_s} * #{m_s}
              var _b_base = _batch * #{b_batch_stride}
              for _i in range(#{m_s}):
                  var _sum = #{b_load}
                  for _j in range(_i):
                      _sum = _sum - #{a_ij} * #{x_j}
                  b_out[unsafe_offset=#{bx_off.("_i")}] = #{x_i}
      """
      |> String.trim_trailing()

    {params, call_args} =
      with_dim_params(
        [
          "    b_a: Pointer[#{sc}, MutAnyOrigin],",
          "    b_b: Pointer[#{sc}, MutAnyOrigin],",
          "    b_out: Pointer[#{sc}, MutAnyOrigin],"
        ],
        [dev_arg(st.a, st.type), dev_arg(st.b, st.type), dev_arg(st.out_node, st.type)],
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

    grid = BufferPlan.to_mojo_int(SymDim.ceil_div(total_cols, @block_1d))

    launch =
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=#{@block_1d})"
      |> guard_launch([total_cols])

    {kernel, launch}
  end

  defp gpu_linalg_compute_type({:c, 64}), do: {:c, 64}
  defp gpu_linalg_compute_type({:c, 128}), do: {:c, 128}
  defp gpu_linalg_compute_type({:f, 64}), do: {:f, 64}
  defp gpu_linalg_compute_type(_), do: {:f, 32}

  defp gpu_svd_work_counts(st) do
    dims = Tuple.to_list(st.input_shape)
    rank = length(dims)
    m = Enum.at(dims, rank - 2)
    n = Enum.at(dims, rank - 1)
    num_batches = Types.shape_size(List.to_tuple(Enum.take(dims, rank - 2)))

    {u_per, v_per, s_per} =
      if is_integer(m) and is_integer(n) do
        rows = max(m, n)
        cols = min(m, n)
        uc = if st.full_matrices?, do: rows, else: cols
        {rows * uc, cols * cols, cols}
      else
        u_p =
          if st.full_matrices?,
            do: SymDim.add(SymDim.mul(m, m), SymDim.mul(n, n)),
            else: SymDim.mul(m, n)

        {u_p, SymDim.mul(m, n), SymDim.add(m, n)}
      end

    {SymDim.mul(num_batches, u_per), SymDim.mul(num_batches, v_per),
     SymDim.mul(num_batches, s_per), SymDim.mul(num_batches, SymDim.mul(m, n))}
  end

  @doc false
  def gpu_det_small?(st) do
    n = List.last(Tuple.to_list(st.input_shape))
    is_integer(n) and n <= 2
  end

  defp gpu_qr_work_counts(st) do
    dims = Tuple.to_list(st.input_shape)
    rank = length(dims)
    m = Enum.at(dims, rank - 2)
    n = Enum.at(dims, rank - 1)
    num_batches = Types.shape_size(List.to_tuple(Enum.take(dims, rank - 2)))
    q_cols = List.last(Tuple.to_list(st.q_shape))
    k_min = if is_integer(m) and is_integer(n), do: min(m, n), else: SymDim.add(m, n)

    {
      SymDim.mul(num_batches, SymDim.mul(m, n)),
      SymDim.mul(num_batches, SymDim.mul(m, q_cols)),
      SymDim.mul(num_batches, k_min)
    }
  end

  @doc false
  def emit_gpu_eigh(st, scratch) do
    {a_off, v_off, w_off} = Map.fetch!(scratch.linalg_offsets, st.id)
    kname = "_gpu_stage_#{st.id}"
    dims = Tuple.to_list(st.input_shape)
    rank = length(dims)
    n = List.last(dims)
    num_batches = Types.shape_size(List.to_tuple(Enum.take(dims, rank - 2)))

    n_e = BufferPlan.to_mojo_int(n)
    batches_e = BufferPlan.to_mojo_int(num_batches)
    tpb = if is_integer(n), do: max(32, min(256, next_pow2(n))), else: 128
    max_sweeps = min(max(st.max_iter, 1), 64)

    complex? = Types.complex_type?(st.evecs_type)
    work_type = gpu_linalg_compute_type(st.evecs_type)
    comp_type = if complex?, do: Types.complex_component_type(work_type), else: work_type

    in_sc = Types.mojo_scalar(st.input_type)
    w_sc = Types.mojo_scalar(st.evals_type)
    v_sc = Types.mojo_scalar(st.evecs_type)
    work_sc = Types.mojo_scalar(work_type)
    fsc = Types.mojo_scalar(comp_type)
    work_dt = Types.buffer_dtype(work_type)
    work_bsc = Types.buffer_scalar(work_type)
    comp_dt = Types.mojo_dtype(comp_type)
    work_zero = Types.format_literal(0, work_type)
    work_one = Types.format_literal(1, work_type)
    tiny_lit = if comp_type == {:f, 64}, do: "Float64(1.0e-15)", else: "Float32(1.0e-7)"

    in_cast = Types.cast_expr("b_in[unsafe_offset=_m_base + _idx]", st.input_type, work_type)
    w_cast = Types.cast_expr("s_w[unsafe_offset=_w_base + _i]", comp_type, st.evals_type)
    v_cast = Types.cast_expr("s_v[unsafe_offset=_m_base + _idx]", work_type, st.evecs_type)

    jacobi_inner =
      if complex? do
        """
                        if _tid == 0:
                            var _apq0 = s_a[unsafe_offset=_m_base + _p * _n + _q]
                            # Workaround for Mojo ComplexSIMD.norm() overflow on large entries:
                            # https://github.com/modular/modular/issues/7939
                            var _a0 = abs(_apq0.re)
                            var _b0 = abs(_apq0.im)
                            var _r0: #{fsc}
                            if _a0 != _a0 or _b0 != _b0:
                                _r0 = _a0 + _b0
                            else:
                                var _hi0 = max(_a0, _b0)
                                var _lo0 = min(_a0, _b0)
                                _r0 = #{fsc}(0.0) if _hi0 == #{fsc}(0.0) else (_hi0 if (_hi0 - _hi0) != #{fsc}(0.0) else _hi0 * sqrt(#{fsc}(1.0) + (_lo0 / _hi0) * (_lo0 / _hi0)))
                            var _app0 = s_a[unsafe_offset=_m_base + _p * _n + _p].re
                            var _aqq0 = s_a[unsafe_offset=_m_base + _q * _n + _q].re
                            var _abs_app0 = abs(_app0)
                            var _abs_aqq0 = abs(_aqq0)
                            var _thresh0: #{fsc}
                            if _abs_app0 != _abs_app0 or _abs_aqq0 != _abs_aqq0:
                                _thresh0 = _abs_app0 + _abs_aqq0
                            else:
                                var _dmax0 = max(_abs_app0, _abs_aqq0)
                                if _dmax0 == #{fsc}(0.0):
                                    _thresh0 = #{tiny_lit}
                                elif (_dmax0 - _dmax0) != #{fsc}(0.0):
                                    _thresh0 = _dmax0
                                else:
                                    var _dmin0 = min(_abs_app0, _abs_aqq0)
                                    var _sc0 = (#{tiny_lit} * _dmax0) * (#{fsc}(1.0) + _dmin0 / _dmax0)
                                    _thresh0 = _sc0 if _sc0 > #{tiny_lit} else #{tiny_lit}
                            _sflag[unsafe_offset=0] = Int32(0) if (_r0 == #{fsc}(0.0) or _r0 <= _thresh0) else Int32(1)
                        barrier()
                        var _do_rot = _sflag[unsafe_offset=0]
                        barrier()
                        if _do_rot == Int32(0):
                            continue
                        var _apq = s_a[unsafe_offset=_m_base + _p * _n + _q]
                        var _aa = abs(_apq.re)
                        var _bb = abs(_apq.im)
                        var _r: #{fsc}
                        if _aa != _aa or _bb != _bb:
                            _r = _aa + _bb
                        else:
                            var _hi = max(_aa, _bb)
                            var _lo = min(_aa, _bb)
                            _r = #{fsc}(0.0) if _hi == #{fsc}(0.0) else (_hi if (_hi - _hi) != #{fsc}(0.0) else _hi * sqrt(#{fsc}(1.0) + (_lo / _hi) * (_lo / _hi)))
                        var _app = s_a[unsafe_offset=_m_base + _p * _n + _p].re
                        var _aqq = s_a[unsafe_offset=_m_base + _q * _n + _q].re
                        _changed = True
                        var _u_re = _apq.re / _r
                        var _u_im = _apq.im / _r
                        var _tau = #{fsc}(0.5) * (_aqq / _r - _app / _r)
                        var _t = (
                            #{fsc}(1.0) / (_tau + sqrt(#{fsc}(1.0) + _tau * _tau))
                            if _tau >= #{fsc}(0.0)
                            else #{fsc}(-1.0) / (-_tau + sqrt(#{fsc}(1.0) + _tau * _tau))
                        )
                        var _c = #{fsc}(1.0) / sqrt(#{fsc}(1.0) + _t * _t)
                        var _s = _t * _c
                        var _cc = #{work_sc}(_c, #{fsc}(0.0))
                        var _su = #{work_sc}(_s * _u_re, _s * _u_im)
                        var _suc = #{work_sc}(_s * _u_re, -_s * _u_im)
                        var _k = _tid
                        while _k < _n:
                            if _k != _p and _k != _q:
                                var _akp = s_a[unsafe_offset=_m_base + _k * _n + _p]
                                var _akq = s_a[unsafe_offset=_m_base + _k * _n + _q]
                                var _nkp = _cc * _akp - _suc * _akq
                                var _nkq = _su * _akp + _cc * _akq
                                s_a[unsafe_offset=_m_base + _k * _n + _p] = _nkp
                                s_a[unsafe_offset=_m_base + _p * _n + _k] = _nkp.conj()
                                s_a[unsafe_offset=_m_base + _k * _n + _q] = _nkq
                                s_a[unsafe_offset=_m_base + _q * _n + _k] = _nkq.conj()
                            var _vkp = s_v[unsafe_offset=_m_base + _k * _n + _p]
                            var _vkq = s_v[unsafe_offset=_m_base + _k * _n + _q]
                            s_v[unsafe_offset=_m_base + _k * _n + _p] = _cc * _vkp - _suc * _vkq
                            s_v[unsafe_offset=_m_base + _k * _n + _q] = _su * _vkp + _cc * _vkq
                            _k += #{tpb}
                        _dfm_gpu_device_barrier()
                        if _tid == 0:
                            s_a[unsafe_offset=_m_base + _p * _n + _p] = #{work_sc}(_app - _t * _r, #{fsc}(0.0))
                            s_a[unsafe_offset=_m_base + _q * _n + _q] = #{work_sc}(_aqq + _t * _r, #{fsc}(0.0))
                            s_a[unsafe_offset=_m_base + _p * _n + _q] = #{work_zero}
                            s_a[unsafe_offset=_m_base + _q * _n + _p] = #{work_zero}
                        _dfm_gpu_device_barrier()
        """
        |> String.trim_trailing()
      else
        """
                        if _tid == 0:
                            var _apq0 = s_a[unsafe_offset=_m_base + _p * _n + _q]
                            var _abs_apq0 = abs(_apq0)
                            var _app0 = s_a[unsafe_offset=_m_base + _p * _n + _p]
                            var _aqq0 = s_a[unsafe_offset=_m_base + _q * _n + _q]
                            var _abs_app0 = abs(_app0)
                            var _abs_aqq0 = abs(_aqq0)
                            var _thresh0: #{fsc}
                            if _abs_app0 != _abs_app0 or _abs_aqq0 != _abs_aqq0:
                                _thresh0 = _abs_app0 + _abs_aqq0
                            else:
                                var _dmax0 = max(_abs_app0, _abs_aqq0)
                                if _dmax0 == #{fsc}(0.0):
                                    _thresh0 = #{tiny_lit}
                                elif (_dmax0 - _dmax0) != #{fsc}(0.0):
                                    _thresh0 = _dmax0
                                else:
                                    var _dmin0 = min(_abs_app0, _abs_aqq0)
                                    var _sc0 = (#{tiny_lit} * _dmax0) * (#{fsc}(1.0) + _dmin0 / _dmax0)
                                    _thresh0 = _sc0 if _sc0 > #{tiny_lit} else #{tiny_lit}
                            _sflag[unsafe_offset=0] = Int32(0) if (_abs_apq0 == #{fsc}(0.0) or _abs_apq0 <= _thresh0) else Int32(1)
                        barrier()
                        var _do_rot = _sflag[unsafe_offset=0]
                        barrier()
                        if _do_rot == Int32(0):
                            continue
                        var _apq = s_a[unsafe_offset=_m_base + _p * _n + _q]
                        var _app = s_a[unsafe_offset=_m_base + _p * _n + _p]
                        var _aqq = s_a[unsafe_offset=_m_base + _q * _n + _q]
                        _changed = True
                        var _tau = #{fsc}(0.5) * (_aqq / _apq - _app / _apq)
                        var _t = (
                            #{fsc}(1.0) / (_tau + sqrt(#{fsc}(1.0) + _tau * _tau))
                            if _tau >= #{fsc}(0.0)
                            else #{fsc}(-1.0) / (-_tau + sqrt(#{fsc}(1.0) + _tau * _tau))
                        )
                        var _c = #{fsc}(1.0) / sqrt(#{fsc}(1.0) + _t * _t)
                        var _s = _t * _c
                        var _k = _tid
                        while _k < _n:
                            if _k != _p and _k != _q:
                                var _akp = s_a[unsafe_offset=_m_base + _k * _n + _p]
                                var _akq = s_a[unsafe_offset=_m_base + _k * _n + _q]
                                var _nkp = _c * _akp - _s * _akq
                                var _nkq = _s * _akp + _c * _akq
                                s_a[unsafe_offset=_m_base + _k * _n + _p] = _nkp
                                s_a[unsafe_offset=_m_base + _p * _n + _k] = _nkp
                                s_a[unsafe_offset=_m_base + _k * _n + _q] = _nkq
                                s_a[unsafe_offset=_m_base + _q * _n + _k] = _nkq
                            var _vkp = s_v[unsafe_offset=_m_base + _k * _n + _p]
                            var _vkq = s_v[unsafe_offset=_m_base + _k * _n + _q]
                            s_v[unsafe_offset=_m_base + _k * _n + _p] = _c * _vkp - _s * _vkq
                            s_v[unsafe_offset=_m_base + _k * _n + _q] = _s * _vkp + _c * _vkq
                            _k += #{tpb}
                        _dfm_gpu_device_barrier()
                        if _tid == 0:
                            s_a[unsafe_offset=_m_base + _p * _n + _p] = _app - _t * _apq
                            s_a[unsafe_offset=_m_base + _q * _n + _q] = _aqq + _t * _apq
                            s_a[unsafe_offset=_m_base + _p * _n + _q] = #{fsc}(0.0)
                            s_a[unsafe_offset=_m_base + _q * _n + _p] = #{fsc}(0.0)
                        _dfm_gpu_device_barrier()
        """
        |> String.trim_trailing()
      end

    diag_read =
      if complex?,
        do: "s_a[unsafe_offset=_m_base + _i * _n + _i].re",
        else: "s_a[unsafe_offset=_m_base + _i * _n + _i]"

    col_renorm =
      if complex? do
        """
                var _vnorm2 = #{fsc}(0.0)
                for _k in range(_n):
                    var _vk = s_v[unsafe_offset=_m_base + _k * _n + _i]
                    _vnorm2 += _vk.re * _vk.re + _vk.im * _vk.im
                if _vnorm2 > #{fsc}(0.0):
                    var _inv_vn = #{fsc}(1.0) / sqrt(_vnorm2)
                    var _sc_vn = #{work_sc}(_inv_vn, #{fsc}(0.0))
                    for _k in range(_n):
                        s_v[unsafe_offset=_m_base + _k * _n + _i] = s_v[unsafe_offset=_m_base + _k * _n + _i] * _sc_vn
        """
        |> String.trim_trailing()
      else
        """
                var _vnorm2 = #{fsc}(0.0)
                for _k in range(_n):
                    var _vk = s_v[unsafe_offset=_m_base + _k * _n + _i]
                    _vnorm2 += _vk * _vk
                if _vnorm2 > #{fsc}(0.0):
                    var _inv_vn = #{fsc}(1.0) / sqrt(_vnorm2)
                    for _k in range(_n):
                        s_v[unsafe_offset=_m_base + _k * _n + _i] = s_v[unsafe_offset=_m_base + _k * _n + _i] * _inv_vn
        """
        |> String.trim_trailing()
      end

    body =
      """
          var _b = Int(block_idx.x)
          var _tid = Int(thread_idx.x)
          var _n = #{n_e}
          var _nn = _n * _n
          var _m_base = _b * _nn
          var _w_base = _b * _n
          var _sflag = stack_allocation[1, Int32, address_space=AddressSpace.shared]()
          var _idx = _tid
          while _idx < _nn:
              s_a[unsafe_offset=_m_base + _idx] = #{in_cast}
              var _r = _idx // _n
              var _c = _idx % _n
              s_v[unsafe_offset=_m_base + _idx] = #{work_one} if _r == _c else #{work_zero}
              _idx += #{tpb}
          _dfm_gpu_device_barrier()
          for _sweep in range(#{max_sweeps}):
              var _changed = False
              for _p in range(_n):
                  for _q in range(_p + 1, _n):
      #{jacobi_inner}
              if not _changed:
                  break
          var _i = _tid
          while _i < _n:
              s_w[unsafe_offset=_w_base + _i] = #{diag_read}
      #{col_renorm}
              _i += #{tpb}
          _dfm_gpu_device_barrier()
          for _ii in range(_n):
              var _best = _ii
              var _best_val = s_w[unsafe_offset=_w_base + _ii]
              var _best_abs = abs(_best_val)
              for _jj in range(_ii + 1, _n):
                  var _cv = s_w[unsafe_offset=_w_base + _jj]
                  var _ca = abs(_cv)
                  if _ca > _best_abs or (_ca == _best_abs and _cv > _best_val):
                      _best = _jj
                      _best_abs = _ca
                      _best_val = _cv
              _dfm_gpu_device_barrier()
              if _best != _ii:
                  if _tid == 0:
                      var _tw = s_w[unsafe_offset=_w_base + _ii]
                      s_w[unsafe_offset=_w_base + _ii] = s_w[unsafe_offset=_w_base + _best]
                      s_w[unsafe_offset=_w_base + _best] = _tw
                  var _k = _tid
                  while _k < _n:
                      var _tv = s_v[unsafe_offset=_m_base + _k * _n + _ii]
                      s_v[unsafe_offset=_m_base + _k * _n + _ii] = s_v[unsafe_offset=_m_base + _k * _n + _best]
                      s_v[unsafe_offset=_m_base + _k * _n + _best] = _tv
                      _k += #{tpb}
                  _dfm_gpu_device_barrier()
          _i = _tid
          while _i < _n:
              b_w[unsafe_offset=_w_base + _i] = #{w_cast}
              _i += #{tpb}
          _idx = _tid
          while _idx < _nn:
              b_v[unsafe_offset=_m_base + _idx] = #{v_cast}
              _idx += #{tpb}
      """
      |> String.trim_trailing()

    {params, call_args} =
      with_dim_params(
        [
          "    b_in: Pointer[#{in_sc}, MutAnyOrigin],",
          "    b_w: Pointer[#{w_sc}, MutAnyOrigin],",
          "    b_v: Pointer[#{v_sc}, MutAnyOrigin],",
          "    s_a: Pointer[#{work_sc}, MutAnyOrigin],",
          "    s_v: Pointer[#{work_sc}, MutAnyOrigin],",
          "    s_w: Pointer[#{fsc}, MutAnyOrigin],"
        ],
        [
          dev_arg(st.input, st.input_type),
          dev_arg(st.evals_node, st.evals_type),
          dev_arg(st.evecs_node, st.evecs_type),
          "_pa_#{st.id}",
          "_pv_#{st.id}",
          "_dw_#{st.id}"
        ],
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

    nn = SymDim.mul(num_batches, SymDim.mul(n, n))
    wn = SymDim.mul(num_batches, n)
    mat_cnt = BufferPlan.to_mojo_int(Types.buffer_elem_count(SymDim.max_one(nn), work_type))
    w_cnt = BufferPlan.to_mojo_int(SymDim.max_one(wn))

    ptr_a =
      if complex?,
        do:
          "Pointer[#{work_sc}, MutAnyOrigin](unsafe_from_address=Int(_da_#{st.id}.unsafe_ptr()))",
        else: "_da_#{st.id}"

    ptr_v =
      if complex?,
        do:
          "Pointer[#{work_sc}, MutAnyOrigin](unsafe_from_address=Int(_dv_#{st.id}.unsafe_ptr()))",
        else: "_dv_#{st.id}"

    launch =
      """
              var _da_#{st.id} = DeviceBuffer[#{work_dt}](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(a_off)}).unsafe_bitcast[#{work_bsc}](), #{mat_cnt}, owning=False)
              var _dv_#{st.id} = DeviceBuffer[#{work_dt}](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(v_off)}).unsafe_bitcast[#{work_bsc}](), #{mat_cnt}, owning=False)
              var _dw_#{st.id} = DeviceBuffer[#{comp_dt}](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(w_off)}).unsafe_bitcast[#{fsc}](), #{w_cnt}, owning=False)
              var _pa_#{st.id} = #{ptr_a}
              var _pv_#{st.id} = #{ptr_v}
              ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{batches_e}, block_dim=#{tpb})
      """
      |> String.trim_trailing()
      |> guard_launch([num_batches, n])

    {kernel, launch}
  end

  @doc false
  def emit_gpu_svd(st, scratch) do
    {u_off, v_off, s_off, hw_off, ht_off} = Map.fetch!(scratch.linalg_offsets, st.id)
    kname = "_gpu_stage_#{st.id}"
    dims = Tuple.to_list(st.input_shape)
    rank = length(dims)
    m = Enum.at(dims, rank - 2)
    n = Enum.at(dims, rank - 1)
    num_batches = Types.shape_size(List.to_tuple(Enum.take(dims, rank - 2)))

    m_e = BufferPlan.to_mojo_int(m)
    n_e = BufferPlan.to_mojo_int(n)
    batches_e = BufferPlan.to_mojo_int(num_batches)
    max_sweeps = min(max(st.max_iter, 1), 64)
    full_str = if st.full_matrices?, do: "True", else: "False"

    tpb =
      if is_integer(m) and is_integer(n) do
        max(32, min(256, next_pow2(max(1, max(m, n)))))
      else
        128
      end

    work_type = gpu_linalg_compute_type(st.type)
    in_sc = Types.mojo_scalar(st.input_type)
    out_sc = Types.mojo_scalar(st.type)
    fsc = Types.mojo_scalar(work_type)
    fdt = Types.mojo_dtype(work_type)
    out_one = Types.format_literal(1.0, st.type)
    out_zero = Types.format_literal(0.0, st.type)
    tol_lit = if work_type == {:f, 64}, do: "Float64(1.0e-14)", else: "Float32(1.0e-6)"
    zero_s_lit = if work_type == {:f, 64}, do: "Float64(1.0e-30)", else: "Float32(1.0e-12)"
    htol_lit = if work_type == {:f, 64}, do: "Float64(1.0e-30)", else: "Float32(1.0e-14)"

    rel_eps =
      if st.full_matrices? do
        0.0
      else
        case Map.get(st, :eps) do
          nil -> 0.0
          eps -> eps * 1.0
        end
      end

    rel_eps_lit = Types.format_literal(rel_eps, work_type)

    in_nt =
      Types.cast_expr("b_in[unsafe_offset=_a_base + _r * _n + _c]", st.input_type, work_type)

    in_t = Types.cast_expr("b_in[unsafe_offset=_a_base + _c * _n + _r]", st.input_type, work_type)
    s_cast = Types.cast_expr("s_s[unsafe_offset=_s_base + _i]", work_type, st.type)
    u_nt_cast = Types.cast_expr("s_u[unsafe_offset=_uw_base + _r * _uc + _c]", work_type, st.type)

    vt_nt_cast =
      Types.cast_expr("s_v[unsafe_offset=_vw_base + _c * _cols + _r]", work_type, st.type)

    u_t_cast =
      Types.cast_expr("s_v[unsafe_offset=_vw_base + _r * _cols + _c]", work_type, st.type)

    vt_t_cast = Types.cast_expr("s_u[unsafe_offset=_uw_base + _c * _uc + _r]", work_type, st.type)

    body =
      """
          var _b = Int(block_idx.x)
          var _tid = Int(thread_idx.x)
          var _m = #{m_e}
          var _n = #{n_e}
          var _trans = _m < _n
          var _rows = _n if _trans else _m
          var _cols = _m if _trans else _n
          var _uc = _rows if #{full_str} else _cols
          var _u_out_cols = _m if #{full_str} else _cols
          var _vt_out_rows = _n if #{full_str} else _cols
          var _a_base = _b * _m * _n
          var _uw_base = _b * _rows * _uc
          var _vw_base = _b * _cols * _cols
          var _sw_base = _b * _cols
          var _hw_base = _b * _rows * _cols
          var _ht_base = _b * _cols
          var _u_base = _b * _m * _u_out_cols
          var _s_base = _b * _cols
          var _vt_base = _b * _vt_out_rows * _n
          if _m == 0 or _n == 0:
              comptime if #{full_str}:
                  var _u_tot = _m * _m
                  var _zidx = _tid
                  while _zidx < _u_tot:
                      var _zr = _zidx // _m
                      var _zc = _zidx % _m
                      b_u[unsafe_offset=_u_base + _zidx] = #{out_one} if _zr == _zc else #{out_zero}
                      _zidx += #{tpb}
                  var _vt_tot = _n * _n
                  _zidx = _tid
                  while _zidx < _vt_tot:
                      var _zr = _zidx // _n
                      var _zc = _zidx % _n
                      b_vt[unsafe_offset=_vt_base + _zidx] = #{out_one} if _zr == _zc else #{out_zero}
                      _zidx += #{tpb}
              return
          var _sa = stack_allocation[#{tpb}, #{fsc}, address_space=AddressSpace.shared]()
          var _sb = stack_allocation[#{tpb}, #{fsc}, address_space=AddressSpace.shared]()
          var _sg = stack_allocation[#{tpb}, #{fsc}, address_space=AddressSpace.shared]()
          var _idx = _tid
          var _uw_total = _rows * _uc
          while _idx < _uw_total:
              var _r = _idx // _uc
              var _c = _idx % _uc
              var _v = #{fsc}(0.0)
              if _c < _cols:
                  _v = #{in_t} if _trans else #{in_nt}
              s_u[unsafe_offset=_uw_base + _idx] = _v
              _idx += #{tpb}
          _idx = _tid
          var _vw_total = _cols * _cols
          while _idx < _vw_total:
              var _r = _idx // _cols
              var _c = _idx % _cols
              s_v[unsafe_offset=_vw_base + _idx] = #{fsc}(1.0) if _r == _c else #{fsc}(0.0)
              _idx += #{tpb}
          _dfm_gpu_device_barrier()
          for _sweep in range(#{max_sweeps}):
              var _changed = False
              for _p in range(_cols):
                  for _q in range(_p + 1, _cols):
                      var _la = #{fsc}(0.0)
                      var _lb = #{fsc}(0.0)
                      var _lg = #{fsc}(0.0)
                      var _r = _tid
                      while _r < _rows:
                          var _wp = s_u[unsafe_offset=_uw_base + _r * _uc + _p]
                          var _wq = s_u[unsafe_offset=_uw_base + _r * _uc + _q]
                          _la += _wp * _wp
                          _lb += _wq * _wq
                          _lg += _wp * _wq
                          _r += #{tpb}
                      _sa[unsafe_offset=_tid] = _la
                      _sb[unsafe_offset=_tid] = _lb
                      _sg[unsafe_offset=_tid] = _lg
                      barrier()
                      var _st = #{div(tpb, 2)}
                      while _st > 0:
                          if _tid < _st:
                              _sa[unsafe_offset=_tid] = _sa[unsafe_offset=_tid] + _sa[unsafe_offset=_tid + _st]
                              _sb[unsafe_offset=_tid] = _sb[unsafe_offset=_tid] + _sb[unsafe_offset=_tid + _st]
                              _sg[unsafe_offset=_tid] = _sg[unsafe_offset=_tid] + _sg[unsafe_offset=_tid + _st]
                          barrier()
                          _st //= 2
                      var _alpha = _sa[unsafe_offset=0]
                      var _beta = _sb[unsafe_offset=0]
                      var _gamma = _sg[unsafe_offset=0]
                      barrier()
                      if _alpha == #{fsc}(0.0) or _beta == #{fsc}(0.0):
                          continue
                      if abs(_gamma) <= #{tol_lit} * sqrt(_alpha * _beta):
                          continue
                      _changed = True
                      var _zeta = (_beta - _alpha) / (#{fsc}(2.0) * _gamma)
                      var _t = (
                          #{fsc}(1.0) / (_zeta + sqrt(#{fsc}(1.0) + _zeta * _zeta))
                          if _zeta >= #{fsc}(0.0)
                          else #{fsc}(-1.0) / (-_zeta + sqrt(#{fsc}(1.0) + _zeta * _zeta))
                      )
                      var _cc = #{fsc}(1.0) / sqrt(#{fsc}(1.0) + _t * _t)
                      var _ss = _t * _cc
                      _r = _tid
                      while _r < _rows:
                          var _wp = s_u[unsafe_offset=_uw_base + _r * _uc + _p]
                          var _wq = s_u[unsafe_offset=_uw_base + _r * _uc + _q]
                          s_u[unsafe_offset=_uw_base + _r * _uc + _p] = _cc * _wp - _ss * _wq
                          s_u[unsafe_offset=_uw_base + _r * _uc + _q] = _ss * _wp + _cc * _wq
                          _r += #{tpb}
                      _r = _tid
                      while _r < _cols:
                          var _vp = s_v[unsafe_offset=_vw_base + _r * _cols + _p]
                          var _vq = s_v[unsafe_offset=_vw_base + _r * _cols + _q]
                          s_v[unsafe_offset=_vw_base + _r * _cols + _p] = _cc * _vp - _ss * _vq
                          s_v[unsafe_offset=_vw_base + _r * _cols + _q] = _ss * _vp + _cc * _vq
                          _r += #{tpb}
                      _dfm_gpu_device_barrier()
              if not _changed:
                  break
          for _c in range(_cols):
              var _lsq = #{fsc}(0.0)
              var _r = _tid
              while _r < _rows:
                  var _v = s_u[unsafe_offset=_uw_base + _r * _uc + _c]
                  _lsq += _v * _v
                  _r += #{tpb}
              _sa[unsafe_offset=_tid] = _lsq
              barrier()
              var _st = #{div(tpb, 2)}
              while _st > 0:
                  if _tid < _st:
                      _sa[unsafe_offset=_tid] = _sa[unsafe_offset=_tid] + _sa[unsafe_offset=_tid + _st]
                  barrier()
                  _st //= 2
              if _tid == 0:
                  s_s[unsafe_offset=_sw_base + _c] = sqrt(_sa[unsafe_offset=0])
              _dfm_gpu_device_barrier()
          for _i in range(_cols):
              var _best = _i
              var _best_s = s_s[unsafe_offset=_sw_base + _i]
              for _j in range(_i + 1, _cols):
                  var _sj = s_s[unsafe_offset=_sw_base + _j]
                  if _sj > _best_s:
                      _best = _j
                      _best_s = _sj
              _dfm_gpu_device_barrier()
              if _best != _i:
                  if _tid == 0:
                      var _ts = s_s[unsafe_offset=_sw_base + _i]
                      s_s[unsafe_offset=_sw_base + _i] = s_s[unsafe_offset=_sw_base + _best]
                      s_s[unsafe_offset=_sw_base + _best] = _ts
                  var _r = _tid
                  while _r < _rows:
                      var _tu = s_u[unsafe_offset=_uw_base + _r * _uc + _i]
                      s_u[unsafe_offset=_uw_base + _r * _uc + _i] = s_u[unsafe_offset=_uw_base + _r * _uc + _best]
                      s_u[unsafe_offset=_uw_base + _r * _uc + _best] = _tu
                      _r += #{tpb}
                  _r = _tid
                  while _r < _cols:
                      var _tv = s_v[unsafe_offset=_vw_base + _r * _cols + _i]
                      s_v[unsafe_offset=_vw_base + _r * _cols + _i] = s_v[unsafe_offset=_vw_base + _r * _cols + _best]
                      s_v[unsafe_offset=_vw_base + _r * _cols + _best] = _tv
                      _r += #{tpb}
                  _dfm_gpu_device_barrier()
          var _s_thresh = #{zero_s_lit}
          if _cols > 0 and #{rel_eps_lit} > #{fsc}(0.0):
              var _rel_cut = #{fsc}(_rows) * #{rel_eps_lit} * s_s[unsafe_offset=_sw_base]
              if _rel_cut > _s_thresh:
                  _s_thresh = _rel_cut
          var _r_rank = 0
          for _c in range(_cols):
              var _sc = s_s[unsafe_offset=_sw_base + _c]
              _dfm_gpu_device_barrier()
              if _sc > _s_thresh:
                  var _inv_s = #{fsc}(1.0) / _sc
                  var _r = _tid
                  while _r < _rows:
                      s_u[unsafe_offset=_uw_base + _r * _uc + _c] = s_u[unsafe_offset=_uw_base + _r * _uc + _c] * _inv_s
                      _r += #{tpb}
                  _r_rank += 1
              else:
                  if _tid == 0:
                      s_s[unsafe_offset=_sw_base + _c] = #{fsc}(0.0)
              _dfm_gpu_device_barrier()
          if _r_rank < _uc:
              if _r_rank == 0:
                  _idx = _tid
                  while _idx < _uw_total:
                      var _r = _idx // _uc
                      var _c = _idx % _uc
                      s_u[unsafe_offset=_uw_base + _idx] = #{fsc}(1.0) if _r == _c else #{fsc}(0.0)
                      _idx += #{tpb}
                  _dfm_gpu_device_barrier()
              else:
                  var _hw_total = _rows * _r_rank
                  _idx = _tid
                  while _idx < _hw_total:
                      var _r = _idx // _r_rank
                      var _c = _idx % _r_rank
                      s_hw[unsafe_offset=_hw_base + _idx] = s_u[unsafe_offset=_uw_base + _r * _uc + _c]
                      _idx += #{tpb}
                  _dfm_gpu_device_barrier()
                  for _k in range(_r_rank):
                      var _lsig = #{fsc}(0.0)
                      var _r = _k + 1 + _tid
                      while _r < _rows:
                          var _vr = s_hw[unsafe_offset=_hw_base + _r * _r_rank + _k]
                          _lsig += _vr * _vr
                          _r += #{tpb}
                      _sa[unsafe_offset=_tid] = _lsig
                      barrier()
                      var _st = #{div(tpb, 2)}
                      while _st > 0:
                          if _tid < _st:
                              _sa[unsafe_offset=_tid] = _sa[unsafe_offset=_tid] + _sa[unsafe_offset=_tid + _st]
                          barrier()
                          _st //= 2
                      if _tid == 0:
                          var _sig = _sa[unsafe_offset=0]
                          if _sig <= #{htol_lit}:
                              _sb[unsafe_offset=0] = #{fsc}(0.0)
                              _sg[unsafe_offset=0] = #{fsc}(0.0)
                              s_htau[unsafe_offset=_ht_base + _k] = #{fsc}(0.0)
                          else:
                              var _x0 = s_hw[unsafe_offset=_hw_base + _k * _r_rank + _k]
                              var _nx = sqrt(_x0 * _x0 + _sig)
                              var _beta = -_nx if _x0 >= #{fsc}(0.0) else _nx
                              var _v0 = _x0 - _beta
                              var _tau = -_v0 / _beta
                              s_hw[unsafe_offset=_hw_base + _k * _r_rank + _k] = _beta
                              _sb[unsafe_offset=0] = _tau
                              _sg[unsafe_offset=0] = #{fsc}(1.0) / _v0
                              s_htau[unsafe_offset=_ht_base + _k] = _tau
                      _dfm_gpu_device_barrier()
                      var _tau = _sb[unsafe_offset=0]
                      var _inv_v0 = _sg[unsafe_offset=0]
                      if _tau != #{fsc}(0.0):
                          _r = _k + 1 + _tid
                          while _r < _rows:
                              s_hw[unsafe_offset=_hw_base + _r * _r_rank + _k] = s_hw[unsafe_offset=_hw_base + _r * _r_rank + _k] * _inv_v0
                              _r += #{tpb}
                          _dfm_gpu_device_barrier()
                          var _c = _k + 1 + _tid
                          while _c < _r_rank:
                              var _dot = s_hw[unsafe_offset=_hw_base + _k * _r_rank + _c]
                              for _rr in range(_k + 1, _rows):
                                  _dot += s_hw[unsafe_offset=_hw_base + _rr * _r_rank + _k] * s_hw[unsafe_offset=_hw_base + _rr * _r_rank + _c]
                              var _sc = _tau * _dot
                              s_hw[unsafe_offset=_hw_base + _k * _r_rank + _c] = s_hw[unsafe_offset=_hw_base + _k * _r_rank + _c] - _sc
                              for _rr in range(_k + 1, _rows):
                                  s_hw[unsafe_offset=_hw_base + _rr * _r_rank + _c] = s_hw[unsafe_offset=_hw_base + _rr * _r_rank + _c] - _sc * s_hw[unsafe_offset=_hw_base + _rr * _r_rank + _k]
                              _c += #{tpb}
                          _dfm_gpu_device_barrier()
                  var _rem_cols = _uc - _r_rank
                  var _rem_total = _rows * _rem_cols
                  _idx = _tid
                  while _idx < _rem_total:
                      var _r = _idx // _rem_cols
                      var _c = _r_rank + (_idx % _rem_cols)
                      s_u[unsafe_offset=_uw_base + _r * _uc + _c] = #{fsc}(1.0) if _r == _c else #{fsc}(0.0)
                      _idx += #{tpb}
                  _dfm_gpu_device_barrier()
                  var _k = _r_rank - 1
                  while _k >= 0:
                      var _tau = s_htau[unsafe_offset=_ht_base + _k]
                      if _tau != #{fsc}(0.0):
                          var _c = _r_rank + _tid
                          while _c < _uc:
                              var _dot = s_u[unsafe_offset=_uw_base + _k * _uc + _c]
                              for _rr in range(_k + 1, _rows):
                                  _dot += s_hw[unsafe_offset=_hw_base + _rr * _r_rank + _k] * s_u[unsafe_offset=_uw_base + _rr * _uc + _c]
                              var _sc = _tau * _dot
                              s_u[unsafe_offset=_uw_base + _k * _uc + _c] = s_u[unsafe_offset=_uw_base + _k * _uc + _c] - _sc
                              for _rr in range(_k + 1, _rows):
                                  s_u[unsafe_offset=_uw_base + _rr * _uc + _c] = s_u[unsafe_offset=_uw_base + _rr * _uc + _c] - _sc * s_hw[unsafe_offset=_hw_base + _rr * _r_rank + _k]
                              _c += #{tpb}
                          _dfm_gpu_device_barrier()
                      _k -= 1
          var _i = _tid
          while _i < _cols:
              b_s[unsafe_offset=_s_base + _i] = #{s_cast}
              _i += #{tpb}
          var _u_out_total = _m * _u_out_cols
          _idx = _tid
          while _idx < _u_out_total:
              var _r = _idx // _u_out_cols
              var _c = _idx % _u_out_cols
              b_u[unsafe_offset=_u_base + _idx] = #{u_t_cast} if _trans else #{u_nt_cast}
              _idx += #{tpb}
          var _vt_out_total = _vt_out_rows * _n
          _idx = _tid
          while _idx < _vt_out_total:
              var _r = _idx // _n
              var _c = _idx % _n
              b_vt[unsafe_offset=_vt_base + _idx] = #{vt_t_cast} if _trans else #{vt_nt_cast}
              _idx += #{tpb}
      """
      |> String.trim_trailing()

    {params, call_args} =
      with_dim_params(
        [
          "    b_in: Pointer[#{in_sc}, MutAnyOrigin],",
          "    b_u: Pointer[#{out_sc}, MutAnyOrigin],",
          "    b_s: Pointer[#{out_sc}, MutAnyOrigin],",
          "    b_vt: Pointer[#{out_sc}, MutAnyOrigin],",
          "    s_u: Pointer[#{fsc}, MutAnyOrigin],",
          "    s_v: Pointer[#{fsc}, MutAnyOrigin],",
          "    s_s: Pointer[#{fsc}, MutAnyOrigin],",
          "    s_hw: Pointer[#{fsc}, MutAnyOrigin],",
          "    s_htau: Pointer[#{fsc}, MutAnyOrigin],"
        ],
        [
          "d_#{st.input}",
          "d_#{st.u_node}",
          "d_#{st.s_node}",
          "d_#{st.vt_node}",
          "_du_#{st.id}",
          "_dv_#{st.id}",
          "_ds_#{st.id}",
          "_dhw_#{st.id}",
          "_dht_#{st.id}"
        ],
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

    {u_elems, v_elems, s_elems, hw_elems} = gpu_svd_work_counts(st)
    u_cnt = BufferPlan.to_mojo_int(SymDim.max_one(u_elems))
    v_cnt = BufferPlan.to_mojo_int(SymDim.max_one(v_elems))
    s_cnt = BufferPlan.to_mojo_int(SymDim.max_one(s_elems))
    hw_cnt = BufferPlan.to_mojo_int(SymDim.max_one(hw_elems))

    svd_guard_dims = if st.full_matrices?, do: [num_batches], else: [num_batches, m, n]

    launch =
      """
              var _du_#{st.id} = DeviceBuffer[#{fdt}](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(u_off)}).unsafe_bitcast[#{fsc}](), #{u_cnt}, owning=False)
              var _dv_#{st.id} = DeviceBuffer[#{fdt}](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(v_off)}).unsafe_bitcast[#{fsc}](), #{v_cnt}, owning=False)
              var _ds_#{st.id} = DeviceBuffer[#{fdt}](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(s_off)}).unsafe_bitcast[#{fsc}](), #{s_cnt}, owning=False)
              var _dhw_#{st.id} = DeviceBuffer[#{fdt}](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(hw_off)}).unsafe_bitcast[#{fsc}](), #{hw_cnt}, owning=False)
              var _dht_#{st.id} = DeviceBuffer[#{fdt}](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(ht_off)}).unsafe_bitcast[#{fsc}](), #{s_cnt}, owning=False)
              ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{batches_e}, block_dim=#{tpb})
      """
      |> String.trim_trailing()
      |> guard_launch(svd_guard_dims)

    {kernel, launch}
  end

  @doc false
  def emit_gpu_cholesky(st, scratch) do
    a_off = Map.fetch!(scratch.linalg_offsets, st.id)
    kname = "_gpu_stage_#{st.id}"
    dims = Tuple.to_list(st.input_shape)
    rank = length(dims)
    n = List.last(dims)
    num_batches = Types.shape_size(List.to_tuple(Enum.take(dims, rank - 2)))

    n_e = BufferPlan.to_mojo_int(n)
    batches_e = BufferPlan.to_mojo_int(num_batches)
    tpb = if is_integer(n), do: max(32, min(256, next_pow2(n))), else: 128

    work_type = gpu_linalg_compute_type(st.type)
    in_sc = Types.mojo_scalar(st.input_type)
    out_sc = Types.mojo_scalar(st.type)
    fsc = Types.mojo_scalar(work_type)
    fdt = Types.mojo_dtype(work_type)

    in_cast = Types.cast_expr("b_in[unsafe_offset=_m_base + _idx]", st.input_type, work_type)
    out_cast = Types.cast_expr("s_l[unsafe_offset=_m_base + _idx]", work_type, st.type)

    body =
      """
          var _b = Int(block_idx.x)
          var _tid = Int(thread_idx.x)
          var _n = #{n_e}
          var _nn = _n * _n
          var _m_base = _b * _nn
          var _sd = stack_allocation[1, #{fsc}, address_space=AddressSpace.shared]()
          var _idx = _tid
          while _idx < _nn:
              var _r = _idx // _n
              var _c = _idx % _n
              s_l[unsafe_offset=_m_base + _idx] = #{in_cast} if _r >= _c else #{fsc}(0.0)
              _idx += #{tpb}
          _dfm_gpu_device_barrier()
          for _j in range(_n):
              if _tid == 0:
                  var _ljj = sqrt(s_l[unsafe_offset=_m_base + _j * _n + _j])
                  s_l[unsafe_offset=_m_base + _j * _n + _j] = _ljj
                  _sd[unsafe_offset=0] = _ljj
              _dfm_gpu_device_barrier()
              var _ljj = _sd[unsafe_offset=0]
              var _i = _j + 1 + _tid
              while _i < _n:
                  var _val = s_l[unsafe_offset=_m_base + _i * _n + _j]
                  if _ljj == #{fsc}(0.0) and _val == #{fsc}(0.0):
                      s_l[unsafe_offset=_m_base + _i * _n + _j] = #{fsc}(0.0)
                  else:
                      s_l[unsafe_offset=_m_base + _i * _n + _j] = _val / _ljj
                  _i += #{tpb}
              _dfm_gpu_device_barrier()
              var _rem = _n - 1 - _j
              if _rem > 0:
                  var _rem_sq = _rem * _rem
                  var _k = _tid
                  while _k < _rem_sq:
                      var _dr = _k // _rem
                      var _dc = _k % _rem
                      if _dc <= _dr:
                          var _r = _j + 1 + _dr
                          var _c = _j + 1 + _dc
                          s_l[unsafe_offset=_m_base + _r * _n + _c] = s_l[unsafe_offset=_m_base + _r * _n + _c] - s_l[unsafe_offset=_m_base + _r * _n + _j] * s_l[unsafe_offset=_m_base + _c * _n + _j]
                      _k += #{tpb}
                  _dfm_gpu_device_barrier()
          _idx = _tid
          while _idx < _nn:
              b_out[unsafe_offset=_m_base + _idx] = #{out_cast}
              _idx += #{tpb}
      """
      |> String.trim_trailing()

    {params, call_args} =
      with_dim_params(
        [
          "    b_in: Pointer[#{in_sc}, MutAnyOrigin],",
          "    b_out: Pointer[#{out_sc}, MutAnyOrigin],",
          "    s_l: Pointer[#{fsc}, MutAnyOrigin],"
        ],
        [dev_arg(st.input, st.input_type), dev_arg(st.out_node, st.type), "_dl_#{st.id}"],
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

    a_cnt = BufferPlan.to_mojo_int(SymDim.max_one(st.size))

    launch =
      """
              var _dl_#{st.id} = DeviceBuffer[#{fdt}](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(a_off)}).unsafe_bitcast[#{fsc}](), #{a_cnt}, owning=False)
              ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{batches_e}, block_dim=#{tpb})
      """
      |> String.trim_trailing()
      |> guard_launch([num_batches, n])

    {kernel, launch}
  end

  @doc false
  def emit_gpu_lu(st, scratch) do
    {w_off, p_off} = Map.fetch!(scratch.linalg_offsets, st.id)
    kname = "_gpu_stage_#{st.id}"
    dims = Tuple.to_list(st.input_shape)
    rank = length(dims)
    n = List.last(dims)
    num_batches = Types.shape_size(List.to_tuple(Enum.take(dims, rank - 2)))

    n_e = BufferPlan.to_mojo_int(n)
    batches_e = BufferPlan.to_mojo_int(num_batches)
    tpb = if is_integer(n), do: max(32, min(256, next_pow2(n))), else: 128

    work_type = gpu_linalg_compute_type(st.type)
    in_sc = Types.mojo_scalar(st.input_type)
    p_sc = Types.mojo_scalar(st.p_type)
    out_sc = Types.mojo_scalar(st.type)
    fsc = Types.mojo_scalar(work_type)
    fdt = Types.mojo_dtype(work_type)

    in_cast = Types.cast_expr("b_in[unsafe_offset=_w_base + _idx]", st.input_type, work_type)
    w_cast = Types.cast_expr("s_w[unsafe_offset=_w_base + _idx]", work_type, st.type)
    p_one = Types.format_literal(1, st.p_type)
    p_zero = Types.format_literal(0, st.p_type)
    lu_one = Types.format_literal(1.0, st.type)
    lu_zero = Types.format_literal(0.0, st.type)

    body =
      """
          var _b = Int(block_idx.x)
          var _tid = Int(thread_idx.x)
          var _n = #{n_e}
          var _nn = _n * _n
          var _w_base = _b * _nn
          var _p_base = _b * _n
          var _sa = stack_allocation[#{tpb}, #{fsc}, address_space=AddressSpace.shared]()
          var _si = stack_allocation[#{tpb}, Int64, address_space=AddressSpace.shared]()
          var _idx = _tid
          while _idx < _nn:
              s_w[unsafe_offset=_w_base + _idx] = #{in_cast}
              _idx += #{tpb}
          var _i = _tid
          while _i < _n:
              s_perm[unsafe_offset=_p_base + _i] = Int32(_i)
              _i += #{tpb}
          _dfm_gpu_device_barrier()
          for _k in range(_n):
              var _lmax = #{fsc}(-1.0)
              var _lidx = Int64(_n)
              var _r = _k + _tid
              while _r < _n:
                  var _av = abs(s_w[unsafe_offset=_w_base + _r * _n + _k])
                  if _av > _lmax:
                      _lmax = _av
                      _lidx = Int64(_r)
                  _r += #{tpb}
              _sa[unsafe_offset=_tid] = _lmax
              _si[unsafe_offset=_tid] = _lidx
              barrier()
              var _st = #{div(tpb, 2)}
              while _st > 0:
                  if _tid < _st:
                      var _v1 = _sa[unsafe_offset=_tid]
                      var _v2 = _sa[unsafe_offset=_tid + _st]
                      var _i1 = _si[unsafe_offset=_tid]
                      var _i2 = _si[unsafe_offset=_tid + _st]
                      if _v2 > _v1 or (_v2 == _v1 and _i2 < _i1):
                          _sa[unsafe_offset=_tid] = _v2
                          _si[unsafe_offset=_tid] = _i2
                  barrier()
                  _st //= 2
              var _piv = Int(_si[unsafe_offset=0])
              if _piv >= _n:
                  _piv = _k
              barrier()
              if _piv != _k:
                  var _c = _tid
                  while _c < _n:
                      var _tv = s_w[unsafe_offset=_w_base + _k * _n + _c]
                      s_w[unsafe_offset=_w_base + _k * _n + _c] = s_w[unsafe_offset=_w_base + _piv * _n + _c]
                      s_w[unsafe_offset=_w_base + _piv * _n + _c] = _tv
                      _c += #{tpb}
                  if _tid == 0:
                      var _tp = s_perm[unsafe_offset=_p_base + _k]
                      s_perm[unsafe_offset=_p_base + _k] = s_perm[unsafe_offset=_p_base + _piv]
                      s_perm[unsafe_offset=_p_base + _piv] = _tp
                  _dfm_gpu_device_barrier()
              var _diag = s_w[unsafe_offset=_w_base + _k * _n + _k]
              if _diag != #{fsc}(0.0) and _diag == _diag:
                  _r = _k + 1 + _tid
                  while _r < _n:
                      s_w[unsafe_offset=_w_base + _r * _n + _k] = s_w[unsafe_offset=_w_base + _r * _n + _k] / _diag
                      _r += #{tpb}
                  _dfm_gpu_device_barrier()
                  var _rem = _n - 1 - _k
                  if _rem > 0:
                      var _rem_sq = _rem * _rem
                      var _m = _tid
                      while _m < _rem_sq:
                          var _rr = _k + 1 + (_m // _rem)
                          var _cc = _k + 1 + (_m % _rem)
                          s_w[unsafe_offset=_w_base + _rr * _n + _cc] = s_w[unsafe_offset=_w_base + _rr * _n + _cc] - s_w[unsafe_offset=_w_base + _rr * _n + _k] * s_w[unsafe_offset=_w_base + _k * _n + _cc]
                          _m += #{tpb}
                      _dfm_gpu_device_barrier()
          _idx = _tid
          while _idx < _nn:
              var _r = _idx // _n
              var _c = _idx % _n
              b_p[unsafe_offset=_w_base + _idx] = #{p_one} if _r == Int(s_perm[unsafe_offset=_p_base + _c]) else #{p_zero}
              if _r == _c:
                  b_l[unsafe_offset=_w_base + _idx] = #{lu_one}
                  b_u[unsafe_offset=_w_base + _idx] = #{w_cast}
              elif _r > _c:
                  b_l[unsafe_offset=_w_base + _idx] = #{w_cast}
                  b_u[unsafe_offset=_w_base + _idx] = #{lu_zero}
              else:
                  b_l[unsafe_offset=_w_base + _idx] = #{lu_zero}
                  b_u[unsafe_offset=_w_base + _idx] = #{w_cast}
              _idx += #{tpb}
      """
      |> String.trim_trailing()

    {params, call_args} =
      with_dim_params(
        [
          "    b_in: Pointer[#{in_sc}, MutAnyOrigin],",
          "    b_p: Pointer[#{p_sc}, MutAnyOrigin],",
          "    b_l: Pointer[#{out_sc}, MutAnyOrigin],",
          "    b_u: Pointer[#{out_sc}, MutAnyOrigin],",
          "    s_w: Pointer[#{fsc}, MutAnyOrigin],",
          "    s_perm: Pointer[Int32, MutAnyOrigin],"
        ],
        [
          dev_arg(st.input, st.input_type),
          dev_arg(st.p_node, st.p_type),
          dev_arg(st.l_node, st.type),
          dev_arg(st.u_node, st.type),
          "_dw_#{st.id}",
          "_dp_#{st.id}"
        ],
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

    w_cnt = BufferPlan.to_mojo_int(SymDim.max_one(st.size))
    p_cnt = BufferPlan.to_mojo_int(SymDim.max_one(SymDim.mul(num_batches, n)))

    launch =
      """
              var _dw_#{st.id} = DeviceBuffer[#{fdt}](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(w_off)}).unsafe_bitcast[#{fsc}](), #{w_cnt}, owning=False)
              var _dp_#{st.id} = DeviceBuffer[DType.int32](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(p_off)}).unsafe_bitcast[Int32](), #{p_cnt}, owning=False)
              ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{batches_e}, block_dim=#{tpb})
      """
      |> String.trim_trailing()
      |> guard_launch([num_batches, n])

    {kernel, launch}
  end

  @doc false
  def emit_gpu_solve(st, scratch) do
    {w_off, p_off, x_off} = Map.fetch!(scratch.linalg_offsets, st.id)
    kname = "_gpu_stage_#{st.id}"
    a_dims = Tuple.to_list(st.a_shape)
    b_dims = Tuple.to_list(st.b_shape)
    a_rank = length(a_dims)
    b_rank = length(b_dims)
    n = List.last(a_dims)
    num_batches = Types.shape_size(List.to_tuple(Enum.take(a_dims, a_rank - 2)))
    k_cols = if b_rank == a_rank, do: List.last(b_dims), else: 1

    n_e = BufferPlan.to_mojo_int(n)
    k_e = BufferPlan.to_mojo_int(k_cols)
    batches_e = BufferPlan.to_mojo_int(num_batches)

    tpb =
      if is_integer(n) and is_integer(k_cols) do
        max(32, min(256, next_pow2(max(n, k_cols))))
      else
        128
      end

    work_type = gpu_linalg_compute_type(st.type)
    a_sc = Types.mojo_scalar(st.a_type)
    b_sc = Types.mojo_scalar(st.b_type)
    out_sc = Types.mojo_scalar(st.type)
    fsc = Types.mojo_scalar(work_type)
    fdt = Types.mojo_dtype(work_type)

    a_cast = Types.cast_expr("b_a[unsafe_offset=_w_base + _idx]", st.a_type, work_type)

    b_cast =
      Types.cast_expr("b_b[unsafe_offset=_x_base + _pr * _k_cols + _col]", st.b_type, work_type)

    x_cast = Types.cast_expr("s_x[unsafe_offset=_x_base + _idx]", work_type, st.type)

    body =
      """
          var _b = Int(block_idx.x)
          var _tid = Int(thread_idx.x)
          var _n = #{n_e}
          var _k_cols = #{k_e}
          var _nn = _n * _n
          var _nk = _n * _k_cols
          var _w_base = _b * _nn
          var _p_base = _b * _n
          var _x_base = _b * _nk
          var _sa = stack_allocation[#{tpb}, #{fsc}, address_space=AddressSpace.shared]()
          var _si = stack_allocation[#{tpb}, Int64, address_space=AddressSpace.shared]()
          var _idx = _tid
          while _idx < _nn:
              s_w[unsafe_offset=_w_base + _idx] = #{a_cast}
              _idx += #{tpb}
          var _i = _tid
          while _i < _n:
              s_perm[unsafe_offset=_p_base + _i] = Int32(_i)
              _i += #{tpb}
          _dfm_gpu_device_barrier()
          for _k in range(_n):
              var _lmax = #{fsc}(-1.0)
              var _lidx = Int64(_n)
              var _r = _k + _tid
              while _r < _n:
                  var _av = abs(s_w[unsafe_offset=_w_base + _r * _n + _k])
                  if _av > _lmax:
                      _lmax = _av
                      _lidx = Int64(_r)
                  _r += #{tpb}
              _sa[unsafe_offset=_tid] = _lmax
              _si[unsafe_offset=_tid] = _lidx
              barrier()
              var _st = #{div(tpb, 2)}
              while _st > 0:
                  if _tid < _st:
                      var _v1 = _sa[unsafe_offset=_tid]
                      var _v2 = _sa[unsafe_offset=_tid + _st]
                      var _i1 = _si[unsafe_offset=_tid]
                      var _i2 = _si[unsafe_offset=_tid + _st]
                      if _v2 > _v1 or (_v2 == _v1 and _i2 < _i1):
                          _sa[unsafe_offset=_tid] = _v2
                          _si[unsafe_offset=_tid] = _i2
                  barrier()
                  _st //= 2
              var _piv = Int(_si[unsafe_offset=0])
              if _piv >= _n:
                  _piv = _k
              barrier()
              if _piv != _k:
                  var _c = _tid
                  while _c < _n:
                      var _tv = s_w[unsafe_offset=_w_base + _k * _n + _c]
                      s_w[unsafe_offset=_w_base + _k * _n + _c] = s_w[unsafe_offset=_w_base + _piv * _n + _c]
                      s_w[unsafe_offset=_w_base + _piv * _n + _c] = _tv
                      _c += #{tpb}
                  if _tid == 0:
                      var _tp = s_perm[unsafe_offset=_p_base + _k]
                      s_perm[unsafe_offset=_p_base + _k] = s_perm[unsafe_offset=_p_base + _piv]
                      s_perm[unsafe_offset=_p_base + _piv] = _tp
                  _dfm_gpu_device_barrier()
              var _diag = s_w[unsafe_offset=_w_base + _k * _n + _k]
              if _diag != #{fsc}(0.0) and _diag == _diag:
                  _r = _k + 1 + _tid
                  while _r < _n:
                      s_w[unsafe_offset=_w_base + _r * _n + _k] = s_w[unsafe_offset=_w_base + _r * _n + _k] / _diag
                      _r += #{tpb}
                  _dfm_gpu_device_barrier()
                  var _rem = _n - 1 - _k
                  if _rem > 0:
                      var _rem_sq = _rem * _rem
                      var _m = _tid
                      while _m < _rem_sq:
                          var _rr = _k + 1 + (_m // _rem)
                          var _cc = _k + 1 + (_m % _rem)
                          s_w[unsafe_offset=_w_base + _rr * _n + _cc] = s_w[unsafe_offset=_w_base + _rr * _n + _cc] - s_w[unsafe_offset=_w_base + _rr * _n + _k] * s_w[unsafe_offset=_w_base + _k * _n + _cc]
                          _m += #{tpb}
                      _dfm_gpu_device_barrier()
          var _singular = False
          for _k in range(_n):
              var _ud = s_w[unsafe_offset=_w_base + _k * _n + _k]
              if _ud == #{fsc}(0.0) or _ud != _ud:
                  _singular = True
          if _singular:
              var _nan_out = #{Types.format_literal(:nan, st.type)}
              _idx = _tid
              while _idx < _nk:
                  b_out[unsafe_offset=_x_base + _idx] = _nan_out
                  _idx += #{tpb}
              return
          _idx = _tid
          while _idx < _nk:
              var _r = _idx // _k_cols
              var _col = _idx % _k_cols
              var _pr = Int(s_perm[unsafe_offset=_p_base + _r])
              s_x[unsafe_offset=_x_base + _idx] = #{b_cast}
              _idx += #{tpb}
          _dfm_gpu_device_barrier()
          for _j in range(_n):
              var _rem = _n - 1 - _j
              if _rem > 0:
                  var _rem_k = _rem * _k_cols
                  var _m = _tid
                  while _m < _rem_k:
                      var _rr = _j + 1 + (_m // _k_cols)
                      var _col = _m % _k_cols
                      s_x[unsafe_offset=_x_base + _rr * _k_cols + _col] = s_x[unsafe_offset=_x_base + _rr * _k_cols + _col] - s_w[unsafe_offset=_w_base + _rr * _n + _j] * s_x[unsafe_offset=_x_base + _j * _k_cols + _col]
                      _m += #{tpb}
                  _dfm_gpu_device_barrier()
          var _j = _n - 1
          while _j >= 0:
              var _ujj = s_w[unsafe_offset=_w_base + _j * _n + _j]
              var _col = _tid
              while _col < _k_cols:
                  s_x[unsafe_offset=_x_base + _j * _k_cols + _col] = s_x[unsafe_offset=_x_base + _j * _k_cols + _col] / _ujj
                  _col += #{tpb}
              _dfm_gpu_device_barrier()
              if _j > 0:
                  var _jk = _j * _k_cols
                  var _m = _tid
                  while _m < _jk:
                      var _rr = _m // _k_cols
                      var _c = _m % _k_cols
                      s_x[unsafe_offset=_x_base + _rr * _k_cols + _c] = s_x[unsafe_offset=_x_base + _rr * _k_cols + _c] - s_w[unsafe_offset=_w_base + _rr * _n + _j] * s_x[unsafe_offset=_x_base + _j * _k_cols + _c]
                      _m += #{tpb}
                  _dfm_gpu_device_barrier()
              _j -= 1
          _idx = _tid
          while _idx < _nk:
              b_out[unsafe_offset=_x_base + _idx] = #{x_cast}
              _idx += #{tpb}
      """
      |> String.trim_trailing()

    {params, call_args} =
      with_dim_params(
        [
          "    b_a: Pointer[#{a_sc}, MutAnyOrigin],",
          "    b_b: Pointer[#{b_sc}, MutAnyOrigin],",
          "    b_out: Pointer[#{out_sc}, MutAnyOrigin],",
          "    s_w: Pointer[#{fsc}, MutAnyOrigin],",
          "    s_perm: Pointer[Int32, MutAnyOrigin],",
          "    s_x: Pointer[#{fsc}, MutAnyOrigin],"
        ],
        [
          dev_arg(st.a, st.a_type),
          dev_arg(st.b, st.b_type),
          dev_arg(st.out_node, st.type),
          "_dw_#{st.id}",
          "_dp_#{st.id}",
          "_dx_#{st.id}"
        ],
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

    a_cnt = BufferPlan.to_mojo_int(SymDim.max_one(Types.shape_size(st.a_shape)))
    p_cnt = BufferPlan.to_mojo_int(SymDim.max_one(SymDim.mul(num_batches, n)))
    x_cnt = BufferPlan.to_mojo_int(SymDim.max_one(st.size))

    launch =
      """
              var _dw_#{st.id} = DeviceBuffer[#{fdt}](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(w_off)}).unsafe_bitcast[#{fsc}](), #{a_cnt}, owning=False)
              var _dp_#{st.id} = DeviceBuffer[DType.int32](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(p_off)}).unsafe_bitcast[Int32](), #{p_cnt}, owning=False)
              var _dx_#{st.id} = DeviceBuffer[#{fdt}](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(x_off)}).unsafe_bitcast[#{fsc}](), #{x_cnt}, owning=False)
              ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{batches_e}, block_dim=#{tpb})
      """
      |> String.trim_trailing()
      |> guard_launch([num_batches, n, k_cols])

    {kernel, launch}
  end

  @doc false
  def emit_gpu_determinant(st, scratch) do
    kname = "_gpu_stage_#{st.id}"
    dims = Tuple.to_list(st.input_shape)
    rank = length(dims)
    n = List.last(dims)
    num_batches = Types.shape_size(List.to_tuple(Enum.take(dims, rank - 2)))
    batches_e = BufferPlan.to_mojo_int(num_batches)

    work_type = gpu_linalg_compute_type(st.type)
    in_sc = Types.mojo_scalar(st.input_type)
    out_sc = Types.mojo_scalar(st.type)
    fsc = Types.mojo_scalar(work_type)
    fdt = Types.mojo_dtype(work_type)

    if gpu_det_small?(st) do
      in_at = fn off ->
        Types.cast_expr("b_in[unsafe_offset=_m_base + #{off}]", st.input_type, work_type)
      end

      det_cast = Types.cast_expr("_dv", work_type, st.type)

      formula =
        case n do
          0 ->
            "        var _dv = #{fsc}(1.0)"

          1 ->
            "        var _dv = #{in_at.(0)}"

          2 ->
            "        var _dv = #{in_at.(0)} * #{in_at.(3)} - #{in_at.(1)} * #{in_at.(2)}"
        end

      body =
        """
            var _b = Int(block_idx.x * block_dim.x + thread_idx.x)
            if _b < #{batches_e}:
                var _m_base = _b * #{n * n}
        #{formula}
                b_out[unsafe_offset=_b] = #{det_cast}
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

      grid = BufferPlan.to_mojo_int(SymDim.ceil_div(num_batches, @block_1d))

      launch =
        "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=#{@block_1d})"
        |> guard_launch([num_batches])

      {kernel, launch}
    else
      w_off = Map.fetch!(scratch.linalg_offsets, st.id)
      n_e = BufferPlan.to_mojo_int(n)
      tpb = if is_integer(n), do: max(32, min(256, next_pow2(n))), else: 128

      in_cast = Types.cast_expr("b_in[unsafe_offset=_w_base + _idx]", st.input_type, work_type)
      det_cast = Types.cast_expr("_prod", work_type, st.type)
      one_cast = Types.format_literal(1.0, st.type)
      zero_cast = Types.format_literal(0.0, st.type)

      body =
        """
            var _b = Int(block_idx.x)
            var _tid = Int(thread_idx.x)
            var _n = #{n_e}
            if _n == 0:
                if _tid == 0:
                    b_out[unsafe_offset=_b] = #{one_cast}
                return
            var _nn = _n * _n
            var _w_base = _b * _nn
            var _sa = stack_allocation[#{tpb}, #{fsc}, address_space=AddressSpace.shared]()
            var _si = stack_allocation[#{tpb}, Int64, address_space=AddressSpace.shared]()
            var _idx = _tid
            while _idx < _nn:
                s_w[unsafe_offset=_w_base + _idx] = #{in_cast}
                _idx += #{tpb}
            _dfm_gpu_device_barrier()
            var _sign = #{fsc}(1.0)
            for _k in range(_n):
                var _lmax = #{fsc}(-1.0)
                var _lidx = Int64(_n)
                var _r = _k + _tid
                while _r < _n:
                    var _av = abs(s_w[unsafe_offset=_w_base + _r * _n + _k])
                    if _av > _lmax:
                        _lmax = _av
                        _lidx = Int64(_r)
                    _r += #{tpb}
                _sa[unsafe_offset=_tid] = _lmax
                _si[unsafe_offset=_tid] = _lidx
                barrier()
                var _st = #{div(tpb, 2)}
                while _st > 0:
                    if _tid < _st:
                        var _v1 = _sa[unsafe_offset=_tid]
                        var _v2 = _sa[unsafe_offset=_tid + _st]
                        var _i1 = _si[unsafe_offset=_tid]
                        var _i2 = _si[unsafe_offset=_tid + _st]
                        if _v2 > _v1 or (_v2 == _v1 and _i2 < _i1):
                            _sa[unsafe_offset=_tid] = _v2
                            _si[unsafe_offset=_tid] = _i2
                    barrier()
                    _st //= 2
                var _piv = Int(_si[unsafe_offset=0])
                if _piv >= _n:
                    _piv = _k
                barrier()
                if _piv != _k:
                    _sign = -_sign
                    var _c = _tid
                    while _c < _n:
                        var _tv = s_w[unsafe_offset=_w_base + _k * _n + _c]
                        s_w[unsafe_offset=_w_base + _k * _n + _c] = s_w[unsafe_offset=_w_base + _piv * _n + _c]
                        s_w[unsafe_offset=_w_base + _piv * _n + _c] = _tv
                        _c += #{tpb}
                    _dfm_gpu_device_barrier()
                var _diag = s_w[unsafe_offset=_w_base + _k * _n + _k]
                if _diag != #{fsc}(0.0):
                    _r = _k + 1 + _tid
                    while _r < _n:
                        s_w[unsafe_offset=_w_base + _r * _n + _k] = s_w[unsafe_offset=_w_base + _r * _n + _k] / _diag
                        _r += #{tpb}
                    _dfm_gpu_device_barrier()
                    var _rem = _n - 1 - _k
                    if _rem > 0:
                        var _rem_sq = _rem * _rem
                        var _m = _tid
                        while _m < _rem_sq:
                            var _rr = _k + 1 + (_m // _rem)
                            var _cc = _k + 1 + (_m % _rem)
                            s_w[unsafe_offset=_w_base + _rr * _n + _cc] = s_w[unsafe_offset=_w_base + _rr * _n + _cc] - s_w[unsafe_offset=_w_base + _rr * _n + _k] * s_w[unsafe_offset=_w_base + _k * _n + _cc]
                            _m += #{tpb}
                        _dfm_gpu_device_barrier()
            if _tid == 0:
                var _s2 = #{fsc}(4294967296.0)
                var _big = _s2 * _s2
                var _step_exp = 64
                comptime if #{fdt} == DType.float64:
                    var _s128 = _big * _big
                    _big = _s128 * _s128
                    _step_exp = 256
                var _inv_big = #{fsc}(1.0) / _big
                var _mant = _sign
                var _exp = 0
                var _has_zero = False
                var _has_nan = False
                var _has_inf = False
                for _i in range(_n):
                    var _d = s_w[unsafe_offset=_w_base + _i * _n + _i]
                    if _d != _d:
                        _has_nan = True
                    elif _d == #{fsc}(0.0):
                        _has_zero = True
                    elif (_d - _d) != #{fsc}(0.0):
                        _has_inf = True
                        if _d < #{fsc}(0.0):
                            _mant = -_mant
                    else:
                        while abs(_d) >= _big:
                            _d = _d * _inv_big
                            _exp += _step_exp
                        while abs(_d) < _inv_big:
                            _d = _d * _big
                            _exp -= _step_exp
                        _mant = _mant * _d
                        while abs(_mant) >= _big:
                            _mant = _mant * _inv_big
                            _exp += _step_exp
                        while abs(_mant) < _inv_big and _mant != #{fsc}(0.0):
                            _mant = _mant * _big
                            _exp -= _step_exp
                var _prod = _mant
                if _has_nan or (_has_inf and _has_zero):
                    _prod = #{fsc}(0.0) / #{fsc}(0.0)
                elif _has_zero:
                    _prod = #{fsc}(0.0)
                elif _has_inf:
                    _prod = _mant * (#{fsc}(1.0) / #{fsc}(0.0))
                else:
                    while _exp >= _step_exp and _prod != #{fsc}(0.0) and (_prod - _prod) == #{fsc}(0.0):
                        _prod = _prod * _big
                        _exp -= _step_exp
                    while _exp <= -_step_exp and _prod != #{fsc}(0.0):
                        _prod = _prod * _inv_big
                        _exp += _step_exp
                if not _has_nan and not _has_inf and _has_zero:
                    b_out[unsafe_offset=_b] = #{zero_cast}
                else:
                    b_out[unsafe_offset=_b] = #{det_cast}
        """
        |> String.trim_trailing()

      {params, call_args} =
        with_dim_params(
          [
            "    b_in: Pointer[#{in_sc}, MutAnyOrigin],",
            "    b_out: Pointer[#{out_sc}, MutAnyOrigin],",
            "    s_w: Pointer[#{fsc}, MutAnyOrigin],"
          ],
          [dev_arg(st.input, st.input_type), dev_arg(st.out_node, st.type), "_dw_#{st.id}"],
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

      w_cnt = BufferPlan.to_mojo_int(SymDim.max_one(Types.shape_size(st.input_shape)))

      launch =
        """
                var _dw_#{st.id} = DeviceBuffer[#{fdt}](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(w_off)}).unsafe_bitcast[#{fsc}](), #{w_cnt}, owning=False)
                ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{batches_e}, block_dim=#{tpb})
        """
        |> String.trim_trailing()
        |> guard_launch([num_batches])

      {kernel, launch}
    end
  end

  @doc false
  def emit_gpu_qr(st, scratch) do
    {r_off, q_off, t_off} = Map.fetch!(scratch.linalg_offsets, st.id)
    kname = "_gpu_stage_#{st.id}"
    dims = Tuple.to_list(st.input_shape)
    rank = length(dims)
    m = Enum.at(dims, rank - 2)
    n = Enum.at(dims, rank - 1)
    num_batches = Types.shape_size(List.to_tuple(Enum.take(dims, rank - 2)))

    m_e = BufferPlan.to_mojo_int(m)
    n_e = BufferPlan.to_mojo_int(n)
    batches_e = BufferPlan.to_mojo_int(num_batches)
    complete_str = if st.mode == :complete, do: "True", else: "False"

    tpb =
      if is_integer(m) and is_integer(n) do
        max(32, min(256, next_pow2(max(1, max(m, n)))))
      else
        128
      end

    work_type = gpu_linalg_compute_type(st.type)
    in_sc = Types.mojo_scalar(st.input_type)
    out_sc = Types.mojo_scalar(st.type)
    fsc = Types.mojo_scalar(work_type)
    fdt = Types.mojo_dtype(work_type)

    min_normal =
      case st.type do
        {:f, 16} -> 6.103515625e-5
        {:f, 64} -> 2.2250738585072014e-308
        _ -> 1.1754943508222875e-38
      end

    raw_eps =
      case Map.get(st, :eps) do
        nil -> 1.0e-10
        eps -> eps * 1.0
      end

    explicit_eps_str = if raw_eps != 1.0e-10, do: "True", else: "False"
    eff_eps = max(raw_eps, min_normal)
    eps_lit = Types.format_literal(eff_eps, work_type)

    work_min_normal_lit =
      if work_type == {:f, 64},
        do: "Float64(2.2250738585072014e-308)",
        else: "Float32(1.1754943508222875e-38)"

    big_thresh_lit =
      if work_type == {:f, 64}, do: "Float64(1.0e140)", else: "Float32(1.0e16)"

    in_cast = Types.cast_expr("b_in[unsafe_offset=_a_base + _idx]", st.input_type, work_type)
    q_cast = Types.cast_expr("_qv", work_type, st.type)
    r_cast = Types.cast_expr("_rv", work_type, st.type)
    r_zero = Types.format_literal(0.0, st.type)

    body =
      """
          var _b = Int(block_idx.x)
          var _tid = Int(thread_idx.x)
          var _m = #{m_e}
          var _n = #{n_e}
          var _k_min = _m if _m < _n else _n
          var _q_cols = _m if #{complete_str} else _k_min
          var _r_rows = _m if #{complete_str} else _k_min
          var _steps = _n if _m > _n else (_m - 1 if _m > 1 else 0)
          var _mn = _m * _n
          var _mq = _m * _q_cols
          var _rn = _r_rows * _n
          var _a_base = _b * _mn
          var _q_base = _b * _mq
          var _r_out_base = _b * _rn
          var _t_base = _b * _k_min
          var _sa = stack_allocation[#{tpb}, #{fsc}, address_space=AddressSpace.shared]()
          var _sb = stack_allocation[4, #{fsc}, address_space=AddressSpace.shared]()
          var _lamax = #{fsc}(0.0)
          var _idx = _tid
          while _idx < _mn:
              var _val = #{in_cast}
              s_r[unsafe_offset=_a_base + _idx] = _val
              var _av = abs(_val)
              if _av > _lamax:
                  _lamax = _av
              _idx += #{tpb}
          _sa[unsafe_offset=_tid] = _lamax
          _dfm_gpu_device_barrier()
          var _st = #{div(tpb, 2)}
          while _st > 0:
              if _tid < _st:
                  var _v2 = _sa[unsafe_offset=_tid + _st]
                  if _v2 > _sa[unsafe_offset=_tid]:
                      _sa[unsafe_offset=_tid] = _v2
              barrier()
              _st //= 2
          var _amax = _sa[unsafe_offset=0]
          barrier()
          for _k in range(_steps):
              var _lsub = #{fsc}(0.0)
              var _r = _k + 1 + _tid
              while _r < _m:
                  var _av = abs(s_r[unsafe_offset=_a_base + _r * _n + _k])
                  if _av > _lsub:
                      _lsub = _av
                  _r += #{tpb}
              _sa[unsafe_offset=_tid] = _lsub
              barrier()
              _st = #{div(tpb, 2)}
              while _st > 0:
                  if _tid < _st:
                      var _v2 = _sa[unsafe_offset=_tid + _st]
                      if _v2 > _sa[unsafe_offset=_tid]:
                          _sa[unsafe_offset=_tid] = _v2
                  barrier()
                  _st //= 2
              var _sub_max = _sa[unsafe_offset=0]
              barrier()
              if _sub_max < #{work_min_normal_lit}:
                  if _tid == 0:
                      s_tau[unsafe_offset=_t_base + _k] = #{fsc}(0.0)
                  _dfm_gpu_device_barrier()
              else:
                  var _inv_sub = #{fsc}(1.0) / _sub_max
                  var _lsig = #{fsc}(0.0)
                  _r = _k + 1 + _tid
                  while _r < _m:
                      var _xs = s_r[unsafe_offset=_a_base + _r * _n + _k] * _inv_sub
                      _lsig += _xs * _xs
                      _r += #{tpb}
                  _sa[unsafe_offset=_tid] = _lsig
                  barrier()
                  _st = #{div(tpb, 2)}
                  while _st > 0:
                      if _tid < _st:
                          _sa[unsafe_offset=_tid] = _sa[unsafe_offset=_tid] + _sa[unsafe_offset=_tid + _st]
                      barrier()
                      _st //= 2
                  if _tid == 0:
                      var _sqrt_sub_sig = sqrt(_sa[unsafe_offset=0])
                      var _x0 = s_r[unsafe_offset=_a_base + _k * _n + _k]
                      var _ax0 = abs(_x0)
                      var _smax = _ax0 if _ax0 > _sub_max else _sub_max
                      var _ref_gate = #{eps_lit} if #{explicit_eps_str} else (#{eps_lit} * (_smax if _smax < #{fsc}(1.0) else #{fsc}(1.0)))
                      if _sub_max <= _ref_gate and _sub_max * _sqrt_sub_sig <= _ref_gate:
                          _sb[unsafe_offset=0] = #{fsc}(0.0)
                          _sb[unsafe_offset=1] = #{fsc}(0.0)
                          s_tau[unsafe_offset=_t_base + _k] = #{fsc}(0.0)
                      else:
                          var _inv_smax = #{fsc}(1.0) / _smax
                          var _x0_s = _x0 * _inv_smax
                          var _sub_s = (_sub_max * _inv_smax) * _sqrt_sub_sig
                          var _norm_s = sqrt(_x0_s * _x0_s + _sub_s * _sub_s)
                          var _u0 = #{fsc}(0.0)
                          var _u_scale = #{fsc}(0.0)
                          if _x0_s <= #{fsc}(0.0):
                              var _v0_s = _x0_s - _norm_s
                              var _t = _sub_s / (-_v0_s)
                              var _inv_vn = #{fsc}(1.0) / sqrt(#{fsc}(1.0) + _t * _t)
                              _u0 = -_inv_vn
                              _u_scale = (_t * _inv_vn) / _sqrt_sub_sig
                          else:
                              var _ratio = -_sub_s / (_x0_s + _norm_s)
                              var _inv_vn = #{fsc}(1.0) / sqrt(_ratio * _ratio + #{fsc}(1.0))
                              _u0 = _ratio * _inv_vn
                              _u_scale = _inv_vn / _sqrt_sub_sig
                          if _u0 == #{fsc}(0.0):
                              _sb[unsafe_offset=0] = #{fsc}(0.0)
                              _sb[unsafe_offset=1] = #{fsc}(0.0)
                              s_tau[unsafe_offset=_t_base + _k] = #{fsc}(0.0)
                          else:
                              s_r[unsafe_offset=_a_base + _k * _n + _k] = _norm_s * _smax
                              _sb[unsafe_offset=0] = _u0
                              _sb[unsafe_offset=1] = _u_scale
                              s_tau[unsafe_offset=_t_base + _k] = _u0
                  _dfm_gpu_device_barrier()
                  var _u0 = _sb[unsafe_offset=0]
                  var _u_scale = _sb[unsafe_offset=1]
                  if _u0 != #{fsc}(0.0):
                      _r = _k + 1 + _tid
                      while _r < _m:
                          s_r[unsafe_offset=_a_base + _r * _n + _k] = (s_r[unsafe_offset=_a_base + _r * _n + _k] * _inv_sub) * _u_scale
                          _r += #{tpb}
                      _dfm_gpu_device_barrier()
                      var _c = _tid
                      while _c < _n:
                          if _c > _k or (_c < _k and s_tau[unsafe_offset=_t_base + _c] == #{fsc}(0.0)):
                              if _amax > #{big_thresh_lit}:
                                  var _cmax = abs(_u0) * abs(s_r[unsafe_offset=_a_base + _k * _n + _c])
                                  for _rr in range(_k + 1, _m):
                                      var _avc = abs(s_r[unsafe_offset=_a_base + _rr * _n + _k]) * abs(s_r[unsafe_offset=_a_base + _rr * _n + _c])
                                      if _avc > _cmax:
                                          _cmax = _avc
                                  if _cmax > #{big_thresh_lit} and (_cmax - _cmax) == #{fsc}(0.0):
                                      var _inv_cm = #{fsc}(1.0) / _cmax
                                      var _dot_s = _u0 * (s_r[unsafe_offset=_a_base + _k * _n + _c] * _inv_cm)
                                      for _rr in range(_k + 1, _m):
                                          _dot_s += s_r[unsafe_offset=_a_base + _rr * _n + _k] * (s_r[unsafe_offset=_a_base + _rr * _n + _c] * _inv_cm)
                                      var _du0 = (_dot_s * _u0) * _cmax
                                      s_r[unsafe_offset=_a_base + _k * _n + _c] = (s_r[unsafe_offset=_a_base + _k * _n + _c] - _du0) - _du0
                                      for _rr in range(_k + 1, _m):
                                          var _dur = (_dot_s * s_r[unsafe_offset=_a_base + _rr * _n + _k]) * _cmax
                                          s_r[unsafe_offset=_a_base + _rr * _n + _c] = (s_r[unsafe_offset=_a_base + _rr * _n + _c] - _dur) - _dur
                                  else:
                                      var _dot = _u0 * s_r[unsafe_offset=_a_base + _k * _n + _c]
                                      for _rr in range(_k + 1, _m):
                                          _dot += s_r[unsafe_offset=_a_base + _rr * _n + _k] * s_r[unsafe_offset=_a_base + _rr * _n + _c]
                                      var _du0 = _dot * _u0
                                      s_r[unsafe_offset=_a_base + _k * _n + _c] = (s_r[unsafe_offset=_a_base + _k * _n + _c] - _du0) - _du0
                                      for _rr in range(_k + 1, _m):
                                          var _dur = _dot * s_r[unsafe_offset=_a_base + _rr * _n + _k]
                                          s_r[unsafe_offset=_a_base + _rr * _n + _c] = (s_r[unsafe_offset=_a_base + _rr * _n + _c] - _dur) - _dur
                              else:
                                  var _dot = _u0 * s_r[unsafe_offset=_a_base + _k * _n + _c]
                                  for _rr in range(_k + 1, _m):
                                      _dot += s_r[unsafe_offset=_a_base + _rr * _n + _k] * s_r[unsafe_offset=_a_base + _rr * _n + _c]
                                  var _du0 = _dot * _u0
                                  s_r[unsafe_offset=_a_base + _k * _n + _c] = (s_r[unsafe_offset=_a_base + _k * _n + _c] - _du0) - _du0
                                  for _rr in range(_k + 1, _m):
                                      var _dur = _dot * s_r[unsafe_offset=_a_base + _rr * _n + _k]
                                      s_r[unsafe_offset=_a_base + _rr * _n + _c] = (s_r[unsafe_offset=_a_base + _rr * _n + _c] - _dur) - _dur
                          _c += #{tpb}
                      _dfm_gpu_device_barrier()
          _idx = _tid
          while _idx < _mq:
              var _r = _idx // _q_cols
              var _c = _idx % _q_cols
              s_q[unsafe_offset=_q_base + _idx] = #{fsc}(1.0) if _r == _c else #{fsc}(0.0)
              _idx += #{tpb}
          _dfm_gpu_device_barrier()
          var _k = _steps - 1
          while _k >= 0:
              var _u0 = s_tau[unsafe_offset=_t_base + _k]
              if _u0 != #{fsc}(0.0) and _k < _q_cols:
                  var _c = _k + _tid
                  while _c < _q_cols:
                      var _dot = _u0 * s_q[unsafe_offset=_q_base + _k * _q_cols + _c]
                      for _rr in range(_k + 1, _m):
                          _dot += s_r[unsafe_offset=_a_base + _rr * _n + _k] * s_q[unsafe_offset=_q_base + _rr * _q_cols + _c]
                      var _du0 = _dot * _u0
                      s_q[unsafe_offset=_q_base + _k * _q_cols + _c] = (s_q[unsafe_offset=_q_base + _k * _q_cols + _c] - _du0) - _du0
                      for _rr in range(_k + 1, _m):
                          var _dur = _dot * s_r[unsafe_offset=_a_base + _rr * _n + _k]
                          s_q[unsafe_offset=_q_base + _rr * _q_cols + _c] = (s_q[unsafe_offset=_q_base + _rr * _q_cols + _c] - _dur) - _dur
                      _c += #{tpb}
                  _dfm_gpu_device_barrier()
              _k -= 1
          var _r_eps = #{eps_lit} if #{explicit_eps_str} else (#{eps_lit} * _amax if _amax < #{fsc}(1.0) else #{eps_lit})
          _idx = _tid
          while _idx < _mq:
              var _qv = s_q[unsafe_offset=_q_base + _idx]
              if abs(_qv) <= #{eps_lit}:
                  _qv = #{fsc}(0.0)
              b_q[unsafe_offset=_q_base + _idx] = #{q_cast}
              _idx += #{tpb}
          _idx = _tid
          while _idx < _rn:
              var _r = _idx // _n
              var _c = _idx % _n
              if _r < _m and (_r <= _c or (_c < _steps and s_tau[unsafe_offset=_t_base + _c] == #{fsc}(0.0))):
                  var _rv = s_r[unsafe_offset=_a_base + _r * _n + _c]
                  if abs(_rv) <= _r_eps:
                      _rv = #{fsc}(0.0)
                  b_r[unsafe_offset=_r_out_base + _idx] = #{r_cast}
              else:
                  b_r[unsafe_offset=_r_out_base + _idx] = #{r_zero}
              _idx += #{tpb}
      """
      |> String.trim_trailing()

    {params, call_args} =
      with_dim_params(
        [
          "    b_in: Pointer[#{in_sc}, MutAnyOrigin],",
          "    b_q: Pointer[#{out_sc}, MutAnyOrigin],",
          "    b_r: Pointer[#{out_sc}, MutAnyOrigin],",
          "    s_r: Pointer[#{fsc}, MutAnyOrigin],",
          "    s_q: Pointer[#{fsc}, MutAnyOrigin],",
          "    s_tau: Pointer[#{fsc}, MutAnyOrigin],"
        ],
        [
          dev_arg(st.input, st.input_type),
          dev_arg(st.q_node, st.type),
          dev_arg(st.r_node, st.type),
          "_dr_#{st.id}",
          "_dq_#{st.id}",
          "_dt_#{st.id}"
        ],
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

    {r_elems, q_elems, t_elems} = gpu_qr_work_counts(st)
    r_cnt = BufferPlan.to_mojo_int(SymDim.max_one(r_elems))
    q_cnt = BufferPlan.to_mojo_int(SymDim.max_one(q_elems))
    t_cnt = BufferPlan.to_mojo_int(SymDim.max_one(t_elems))

    launch =
      """
              var _dr_#{st.id} = DeviceBuffer[#{fdt}](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(r_off)}).unsafe_bitcast[#{fsc}](), #{r_cnt}, owning=False)
              var _dq_#{st.id} = DeviceBuffer[#{fdt}](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(q_off)}).unsafe_bitcast[#{fsc}](), #{q_cnt}, owning=False)
              var _dt_#{st.id} = DeviceBuffer[#{fdt}](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(t_off)}).unsafe_bitcast[#{fsc}](), #{t_cnt}, owning=False)
              ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{batches_e}, block_dim=#{tpb})
      """
      |> String.trim_trailing()
      |> guard_launch([num_batches, m])

    {kernel, launch}
  end
end
