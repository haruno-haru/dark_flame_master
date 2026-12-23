defmodule DarkFlameMaster.Codegen.CPU.FusedNN do
  @moduledoc false

  alias DarkFlameMaster.{BufferPlan, SymDim, Types}
  alias DarkFlameMaster.Codegen.Ops

  import DarkFlameMaster.Codegen.CPU.Emit,
    only: [emit_inline_par_dispatch: 9, indent_cpu_lines: 2]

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

  @doc false
  def emit_cpu_rms_norm(st, all_nodes) do
    rows_e = BufferPlan.to_mojo_int(st.rows)
    cols_e = BufferPlan.to_mojo_int(st.cols)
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
  defp cpu_ln_denom_f32_expr({:sym, expr}), do: "Float32(#{BufferPlan.to_mojo_int(expr)})"

  @doc false
  def emit_cpu_layer_norm(st, all_nodes) do
    rows_e = BufferPlan.to_mojo_int(st.rows)
    cols_e = BufferPlan.to_mojo_int(st.cols)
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

  @doc false
  def emit_cpu_cross_entropy_soft(st, all_nodes) do
    rows_e = BufferPlan.to_mojo_int(st.rows)
    cols_e = BufferPlan.to_mojo_int(st.cols)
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

    empty_lit =
      if Map.get(st, :outer_negate?, false) and Types.float_type?(t),
        do: Types.format_literal(-0.0, t),
        else: Types.format_literal(0, t)

    """
        # stage #{st.id}: fused CPU online soft Cross-Entropy
        var _rows_#{st.id} = #{rows_e}
        var _cols_#{st.id} = #{cols_e}
        if _rows_#{st.id} > 0 and _cols_#{st.id} > 0:
    #{ces_par_block}
        elif _rows_#{st.id} > 0:
            for _r in range(_rows_#{st.id}):
                b_#{st.out_node}[unsafe_offset=_r] = #{empty_lit}
    """
    |> String.trim_trailing()
  end

  @doc false
  def emit_cpu_cross_entropy_idx(st, all_nodes) do
    rows_e = BufferPlan.to_mojo_int(st.rows)
    cols_e = BufferPlan.to_mojo_int(st.cols)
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
        elif _rows_#{st.id} > 0:
            for _r in range(_rows_#{st.id}):
                b_#{st.out_node}[unsafe_offset=_r] = #{Types.format_literal(0, t)}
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
                else: ["((#{coord}) * #{BufferPlan.to_mojo_int(cs_st)})"]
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

  @doc false
  def emit_cpu_rope(st, all_nodes) do
    rows_e = BufferPlan.to_mojo_int(st.rows)
    half_e = BufferPlan.to_mojo_int(st.half)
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

  @doc false
  def emit_cpu_split_elem(st, all_nodes) do
    dst_last_e = BufferPlan.to_mojo_int(st.dst_last)
    src_last_e = BufferPlan.to_mojo_int(st.src_last)

    rows =
      st.shape
      |> Tuple.to_list()
      |> List.delete_at(tuple_size(st.shape) - 1)
      |> Enum.reduce(1, &SymDim.mul(&2, &1))

    rows_e = BufferPlan.to_mojo_int(rows)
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
                  else: "_sbase + #{BufferPlan.to_mojo_int(off)} + _c"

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

  @doc false
  def emit_cpu_softmax(st, all_nodes) do
    rows_e = BufferPlan.to_mojo_int(st.rows)
    cols_e = BufferPlan.to_mojo_int(st.cols)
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
            "        var _mbase = (_r // #{BufferPlan.to_mojo_int(per_batch)}) * _cols_#{st.id}"

          :batch_seq_col ->
            b = elem(in_shape, 0)
            seq_rows = elem(in_shape, tuple_size(in_shape) - 2)
            {:ok, per_batch} = SymDim.div_exact(st.rows, b)

            "        var _mbase = ((_r // #{BufferPlan.to_mojo_int(per_batch)}) * #{BufferPlan.to_mojo_int(seq_rows)} + (_r % #{BufferPlan.to_mojo_int(seq_rows)})) * _cols_#{st.id}"

          :head_seq_col ->
            b = elem(in_shape, 0)
            {:ok, per_batch} = SymDim.div_exact(st.rows, b)
            "        var _mbase = (_r % #{BufferPlan.to_mojo_int(per_batch)}) * _cols_#{st.id}"

          _ ->
            if st.mask_shape == in_shape do
              "        var _mbase = _base"
            else
              seq_rows = elem(in_shape, tuple_size(in_shape) - 2)
              "        var _mbase = (_r % #{BufferPlan.to_mojo_int(seq_rows)}) * _cols_#{st.id}"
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

  @doc false
  def emit_cpu_flash_attention(st) do
    dt = Types.mojo_dtype(st.type)
    scale_lit = Types.format_literal(st.scale, {:f, 32})
    b_e = BufferPlan.to_mojo_int(Map.get(st, :batch, 1))
    hq_e = BufferPlan.to_mojo_int(st.heads)
    hkv_e = BufferPlan.to_mojo_int(Map.get(st, :kv_heads, st.heads))
    s_q = st.seq
    s_kv = Map.get(st, :kv_seq, s_q)
    sq_e = BufferPlan.to_mojo_int(s_q)
    skv_e = BufferPlan.to_mojo_int(s_kv)
    d_e = BufferPlan.to_mojo_int(st.head_dim)
    q_bshd_str = if st.q_layout in [:shd, :bshd], do: "True", else: "False"
    k_bshd_str = if st.k_layout in [:shd, :bshd], do: "True", else: "False"
    v_bshd_str = if st.v_layout in [:shd, :bshd], do: "True", else: "False"
    o_bshd_str = if st.o_layout in [:shd, :bshd], do: "True", else: "False"
    k_tr_str = if st.k_layout in [:hds, :bhds], do: "True", else: "False"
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
        {BufferPlan.to_mojo_int(sb), BufferPlan.to_mojo_int(sh), BufferPlan.to_mojo_int(sqs)}
      else
        {"0", "0", "0"}
      end

    """
        # stage #{st.id}: fused CPU FlashAttention (q=#{st.q_layout}, k=#{st.k_layout}, v=#{st.v_layout}, o=#{st.o_layout}, mask=#{st.mask_kind})
        if _dfm_cpu_flash_attention[#{dt}, #{q_bshd_str}, #{k_bshd_str}, #{v_bshd_str}, #{o_bshd_str}, #{k_tr_str}, #{causal_str}, #{has_mask_str}, #{mask_batched_str}, #{has_bias_str}, #{bias_dt_str}](b_#{st.q}, b_#{st.k}, b_#{st.v}, #{mask_arg}, #{bias_arg}, b_#{st.out_node}, #{b_e}, #{hq_e}, #{hkv_e}, #{sq_e}, #{skv_e}, #{d_e}, #{scale_lit}, #{mb_s}, #{mh_s}, #{mq_s}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx) != 0:
            return -1
    """
    |> String.trim_trailing()
  end
end
