defmodule DarkFlameMaster.Codegen.CPU.Linalg do
  @moduledoc false

  alias DarkFlameMaster.{BufferPlan, Graph, SymDim, Types}
  alias DarkFlameMaster.Codegen.CPU.LibLinalg
  alias DarkFlameMaster.Codegen.Ops

  import DarkFlameMaster.Codegen.CPU.Emit,
    only: [emit_inline_par_dispatch: 9, indent_cpu_lines: 2]

  @doc false
  def emit_cpu_linalg_helpers(graph) do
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

  @doc false
  def emit_triangular_solve(st) do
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

  @doc false
  def emit_fft(st, all_nodes) do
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

  @doc false
  def emit_eigh(st) do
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

  @doc false
  def emit_svd(st, all_nodes) do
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

      rel_eps =
        if st.full_matrices? do
          0.0
        else
          case Map.get(st, :eps) do
            nil -> 0.0
            eps -> eps * 1.0
          end
        end

      rel_eps_lit = Types.format_literal(rel_eps, {:f, 64})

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
            _dfm_cpu_svd_real(_sup, _ssp, _svp, _shwp, _shtp, _shdp, _rows_#{st.id}, _cols_#{st.id}, _uc_#{st.id}, #{max_sweeps}, #{rel_eps_lit})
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

  @doc false
  def emit_cholesky(st, all_nodes) do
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

  @doc false
  def emit_lu(st, all_nodes) do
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

  @doc false
  def emit_solve(st, all_nodes) do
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

  @doc false
  def emit_determinant(st, all_nodes) do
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

  @doc false
  def emit_qr(st, all_nodes) do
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

      raw_eps =
        case Map.get(st, :eps) do
          nil -> 1.0e-10
          eps -> eps * 1.0
        end

      explicit_eps_str = if raw_eps != 1.0e-10, do: "True", else: "False"
      eff_eps = max(raw_eps, min_normal)
      eps_lit = Types.format_literal(eff_eps, {:f, 64})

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
            _dfm_cpu_qr_matrix(_rp, _qp, _tp, _dp, _qm_#{st.id}, _qn_#{st.id}, _qcols_#{st.id}, #{eps_lit}, #{explicit_eps_str})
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
end
