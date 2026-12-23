defmodule DarkFlameMaster.Codegen.GPU.RopeQKV do
  @moduledoc false

  alias DarkFlameMaster.{BufferPlan, SymDim, Types}
  alias DarkFlameMaster.Codegen.Ops

  import DarkFlameMaster.Codegen.GPU.Common

  @block_1d 256
  @vec_width 4

  defp rope_cs_index_spec(outer_dims, cs_shape, cs_axes, row_var) do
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
              od = Enum.at(outer_dims, ax)
              os = Enum.at(outer_strides, ax)

              coord =
                cond do
                  SymDim.static_eq?(os, 1) and SymDim.static_int?(od) and od > 0 and
                      Bitwise.band(od, od - 1) == 0 ->
                    "(#{row_var} & #{od - 1})"

                  SymDim.static_int?(os) and os > 0 and Bitwise.band(os, os - 1) == 0 and
                    SymDim.static_int?(od) and od > 0 and Bitwise.band(od, od - 1) == 0 ->
                    sh = trunc(:math.log2(os))
                    "((#{row_var} >> #{sh}) & #{od - 1})"

                  true ->
                    Ops.coord_expr(row_var, ax, outer_dims, outer_strides)
                end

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
  def emit_gpu_rope(%{norm_denom: norm_denom} = st) when norm_denom != nil do
    kname = "_gpu_stage_#{st.id}"
    sc = Types.mojo_scalar(st.type)
    half = st.half
    dim = 2 * half
    rows_e = BufferPlan.to_mojo_int(st.rows)
    denom_lit = Types.format_literal(norm_denom, {:f, 32})
    eps_lit = Types.format_literal(st.norm_eps, {:f, 32})
    gamma_id = Map.get(st, :norm_gamma)
    scatter_target = Map.get(st, :scatter_target)

    {cos_base_e, cos_last_unit?} =
      rope_cs_index_spec(st.outer_dims, st.cos_shape, st.cos_axes, "_row")

    {sin_base_e, sin_last_unit?} =
      rope_cs_index_spec(st.outer_dims, st.sin_shape, st.sin_axes, "_row")

    {dyn_params, dyn_args, tbase_lines, out_off1, out_off2} =
      if scatter_target != nil do
        out_dims = Tuple.to_list(st.out_shape)
        slice_dims = Tuple.to_list(st.scatter_slice_shape)
        out_strides = Types.row_major_strides(st.out_shape)
        dyn_ids = st.scatter_dyn_start_ids

        d_params =
          Enum.map(dyn_ids, fn sid ->
            ssc = Types.mojo_scalar(Map.fetch!(st.scatter_dyn_start_types, sid))
            "    b_s_#{sid}: Pointer[#{ssc}, MutAnyOrigin],"
          end)

        d_args = Enum.map(dyn_ids, &"d_#{&1}")

        start_terms =
          st.scatter_starts
          |> Enum.with_index()
          |> Enum.flat_map(fn {spec, ax} ->
            td = BufferPlan.to_mojo_int(Enum.at(out_dims, ax))
            sd = BufferPlan.to_mojo_int(Enum.at(slice_dims, ax))
            stride = BufferPlan.to_mojo_int(Enum.at(out_strides, ax))
            max_s = "max(0, #{td} - #{sd})"

            case spec do
              {:static, 0} ->
                []

              {:static, v} ->
                ["min(max(#{BufferPlan.to_mojo_int(v)}, 0), #{max_s}) * #{stride}"]

              {:dynamic, sid} ->
                st_type = Map.fetch!(st.scatter_dyn_start_types, sid)
                clamped = Ops.emit_clamped_index("b_s_#{sid}[unsafe_offset=0]", st_type, max_s)
                ["(#{clamped}) * #{stride}"]
            end
          end)

        tbase_expr = if start_terms == [], do: "0", else: Enum.join(start_terms, " + ")

        {d_params, d_args, "    var _tbase = #{tbase_expr}\n", "_tbase + _xbase + _c",
         "_tbase + _xbase + #{half} + _c"}
      else
        {[], [], "", "_xbase + _c", "_xbase + #{half} + _c"}
      end

    {base_params, base_args} =
      if gamma_id != nil do
        {[
           "    b_in: Pointer[#{sc}, MutAnyOrigin],",
           "    b_gamma: Pointer[#{sc}, MutAnyOrigin],",
           "    b_cos: Pointer[#{sc}, MutAnyOrigin],",
           "    b_sin: Pointer[#{sc}, MutAnyOrigin],",
           "    b_out: Pointer[#{sc}, MutAnyOrigin],"
         ] ++ dyn_params,
         ["d_#{st.input}", "d_#{gamma_id}", "d_#{st.cos}", "d_#{st.sin}", "d_#{st.out_node}"] ++
           dyn_args}
      else
        {[
           "    b_in: Pointer[#{sc}, MutAnyOrigin],",
           "    b_cos: Pointer[#{sc}, MutAnyOrigin],",
           "    b_sin: Pointer[#{sc}, MutAnyOrigin],",
           "    b_out: Pointer[#{sc}, MutAnyOrigin],"
         ] ++ dyn_params,
         ["d_#{st.input}", "d_#{st.cos}", "d_#{st.sin}", "d_#{st.out_node}"] ++ dyn_args}
      end

    sbase_expr = if sin_base_e == cos_base_e, do: "_cbase", else: sin_base_e

    c1_load =
      if cos_last_unit?,
        do: f32_load_scalar("b_cos", "_cbase", st.type),
        else: f32_load_scalar("b_cos", "_cbase + _c", st.type)

    s1_load =
      if sin_last_unit?,
        do: f32_load_scalar("b_sin", "_sbase", st.type),
        else: f32_load_scalar("b_sin", "_sbase + _c", st.type)

    c2_load =
      if st.cs_full? and not cos_last_unit?,
        do: f32_load_scalar("b_cos", "_cbase + #{half} + _c", st.type),
        else: "_c1"

    s2_load =
      if st.cs_full? and not sin_last_unit?,
        do: f32_load_scalar("b_sin", "_sbase + #{half} + _c", st.type),
        else: "_s1"

    norm_cbg? =
      Map.get(st, :norm_cast_before_gamma?, false) and st.type in [{:f, 16}, {:bf, 16}]

    n1_base = "#{f32_load_scalar("b_in", "_xbase + _c", st.type)} * _inv_rms"
    n2_base = "#{f32_load_scalar("b_in", "_xbase + #{half} + _c", st.type)} * _inv_rms"

    n1_expr =
      cond do
        gamma_id != nil and norm_cbg? ->
          "Float32(#{f32_to_out(n1_base, st.type)}) * #{f32_load_scalar("b_gamma", "_c", st.type)}"

        gamma_id != nil ->
          "#{n1_base} * #{f32_load_scalar("b_gamma", "_c", st.type)}"

        true ->
          n1_base
      end

    n2_expr =
      cond do
        gamma_id != nil and norm_cbg? ->
          "Float32(#{f32_to_out(n2_base, st.type)}) * #{f32_load_scalar("b_gamma", "#{half} + _c", st.type)}"

        gamma_id != nil ->
          "#{n2_base} * #{f32_load_scalar("b_gamma", "#{half} + _c", st.type)}"

        true ->
          n2_base
      end

    norm_rope_body =
      if half <= 128 do
        n1_reg =
          cond do
            gamma_id != nil and norm_cbg? ->
              "Float32(#{f32_to_out("_ra[_it] * _inv_rms", st.type)}) * #{f32_load_scalar("b_gamma", "_c", st.type)}"

            gamma_id != nil ->
              "_ra[_it] * _inv_rms * #{f32_load_scalar("b_gamma", "_c", st.type)}"

            true ->
              "_ra[_it] * _inv_rms"
          end

        n2_reg =
          cond do
            gamma_id != nil and norm_cbg? ->
              "Float32(#{f32_to_out("_rb[_it] * _inv_rms", st.type)}) * #{f32_load_scalar("b_gamma", "#{half} + _c", st.type)}"

            gamma_id != nil ->
              "_rb[_it] * _inv_rms * #{f32_load_scalar("b_gamma", "#{half} + _c", st.type)}"

            true ->
              "_rb[_it] * _inv_rms"
          end

        """
                    var _ra = SIMD[DType.float32, 4](0.0)
                    var _rb = SIMD[DType.float32, 4](0.0)
                    var _sq = Float32(0.0)
                    comptime for _it in range((#{half} + WARP_SIZE - 1) // WARP_SIZE):
                        var _c = _lane + _it * WARP_SIZE
                        if _c < #{half}:
                            var _a = #{f32_load_scalar("b_in", "_xbase + _c", st.type)}
                            var _b = #{f32_load_scalar("b_in", "_xbase + #{half} + _c", st.type)}
                            _ra[_it] = _a
                            _rb[_it] = _b
                            _sq += _a * _a + _b * _b
                    var _inv_rms = rsqrt(warp_sum(_sq) * (Float32(1.0) / #{denom_lit}) + #{eps_lit})
                    comptime for _it in range((#{half} + WARP_SIZE - 1) // WARP_SIZE):
                        var _c = _lane + _it * WARP_SIZE
                        if _c < #{half}:
                            var _x1 = Float32(#{f32_to_out(n1_reg, st.type)})
                            var _x2 = Float32(#{f32_to_out(n2_reg, st.type)})
                            var _c1 = #{c1_load}
                            var _s1 = #{s1_load}
                            var _c2 = #{c2_load}
                            var _s2 = #{s2_load}
                            var _o1 = _x1 * _c1 - _x2 * _s1
                            var _o2 = _x2 * _c2 + _x1 * _s2
                            b_out[unsafe_offset=#{out_off1}] = #{f32_to_out("_o1", st.type)}
                            b_out[unsafe_offset=#{out_off2}] = #{f32_to_out("_o2", st.type)}
        """
        |> String.trim_trailing()
      else
        """
                    var _sq = Float32(0.0)
                    var _c = _lane
                    while _c < #{half}:
                        var _a = #{f32_load_scalar("b_in", "_xbase + _c", st.type)}
                        var _b = #{f32_load_scalar("b_in", "_xbase + #{half} + _c", st.type)}
                        _sq += _a * _a + _b * _b
                        _c += WARP_SIZE
                    var _inv_rms = rsqrt(warp_sum(_sq) * (Float32(1.0) / #{denom_lit}) + #{eps_lit})
                    _c = _lane
                    while _c < #{half}:
                        var _x1 = Float32(#{f32_to_out(n1_expr, st.type)})
                        var _x2 = Float32(#{f32_to_out(n2_expr, st.type)})
                        var _c1 = #{c1_load}
                        var _s1 = #{s1_load}
                        var _c2 = #{c2_load}
                        var _s2 = #{s2_load}
                        var _o1 = _x1 * _c1 - _x2 * _s1
                        var _o2 = _x2 * _c2 + _x1 * _s2
                        b_out[unsafe_offset=#{out_off1}] = #{f32_to_out("_o1", st.type)}
                        b_out[unsafe_offset=#{out_off2}] = #{f32_to_out("_o2", st.type)}
                        _c += WARP_SIZE
        """
        |> String.trim_trailing()
      end

    body =
      """
          comptime _NWARPS = 128 // WARP_SIZE
          comptime _WARP_ITERS = 4 // _NWARPS
          var _tid = Int(thread_idx.x)
          var _wid = _tid // WARP_SIZE
          var _lane = _tid % WARP_SIZE
      #{tbase_lines}    comptime for _wi in range(_WARP_ITERS):
              var _row = Int(block_idx.x) * 4 + _wid + _wi * _NWARPS
              if _row < #{rows_e}:
                  var _xbase = _row * #{dim}
                  var _cbase = #{cos_base_e}
                  var _sbase = #{sbase_expr}
      #{norm_rope_body}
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

    grid = BufferPlan.to_mojo_int(SymDim.ceil_div(st.rows, 4))

    exec_guards = if scatter_target != nil, do: [st.rows, st.size], else: [st.rows]

    exec_line =
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=128)"
      |> guard_launch(exec_guards)

    launch =
      if scatter_target != nil do
        copy_line =
          """
                  if Int(d_#{st.out_node}.unsafe_ptr()) != Int(d_#{scatter_target}.unsafe_ptr()):
                      d_#{st.out_node}.enqueue_copy_from(d_#{scatter_target})
          """
          |> String.trim_trailing()
          |> guard_launch([st.size])

        copy_line <> "\n" <> exec_line
      else
        exec_line
      end

    {kernel, launch}
  end

  def emit_gpu_rope(st) do
    kname = "_gpu_stage_#{st.id}"
    sc = Types.mojo_scalar(st.type)
    half = st.half
    half_e = BufferPlan.to_mojo_int(half)
    dim_e = BufferPlan.to_mojo_int(SymDim.mul(2, half))
    total_pairs = SymDim.mul(st.rows, half)
    total_pairs_e = BufferPlan.to_mojo_int(total_pairs)

    {cos_base_e, cos_last_unit?} =
      rope_cs_index_spec(st.outer_dims, st.cos_shape, st.cos_axes, "_row")

    {sin_base_e, sin_last_unit?} =
      rope_cs_index_spec(st.outer_dims, st.sin_shape, st.sin_axes, "_row")

    base_params = [
      "    b_in: Pointer[#{sc}, MutAnyOrigin],",
      "    b_cos: Pointer[#{sc}, MutAnyOrigin],",
      "    b_sin: Pointer[#{sc}, MutAnyOrigin],",
      "    b_out: Pointer[#{sc}, MutAnyOrigin],"
    ]

    base_args = ["d_#{st.input}", "d_#{st.cos}", "d_#{st.sin}", "d_#{st.out_node}"]

    vec4_vecs =
      if st.mode == :half_split and SymDim.divisible_by?(half, @vec_width) do
        case SymDim.div_exact(total_pairs, @vec_width) do
          {:ok, n_vecs} -> n_vecs
          :error -> nil
        end
      else
        nil
      end

    cond do
      vec4_vecs != nil ->
        c1_load =
          if cos_last_unit?,
            do: "SIMD[DType.float32, 4](#{f32_load_scalar("b_cos", "_cbase", st.type)})",
            else: f32_load_vec4("b_cos", "_cbase + _col", st.type)

        s1_load =
          if sin_last_unit?,
            do: "SIMD[DType.float32, 4](#{f32_load_scalar("b_sin", "_sbase", st.type)})",
            else: f32_load_vec4("b_sin", "_sbase + _col", st.type)

        c2_load =
          if st.cs_full? and not cos_last_unit?,
            do: f32_load_vec4("b_cos", "_cbase + #{half_e} + _col", st.type),
            else: "_c1"

        s2_load =
          if st.cs_full? and not sin_last_unit?,
            do: f32_load_vec4("b_sin", "_sbase + #{half_e} + _col", st.type),
            else: "_s1"

        grid = BufferPlan.to_mojo_int(SymDim.ceil_div(vec4_vecs, @block_1d))

        sbase_line =
          if sin_base_e == cos_base_e,
            do: "        var _sbase = _cbase",
            else: "        var _sbase = #{sin_base_e}"

        {row_col_lines, p_var} =
          if SymDim.static_int?(half) and half > 0 and Bitwise.band(half, half - 1) == 0 do
            shift = trunc(:math.log2(half))

            {[
               "        var _row = _p >> #{shift}",
               "        var _col = _p & #{half - 1}"
             ], "_p"}
          else
            {[
               "        var _row = Int(UInt(_p) // UInt(#{half_e}))",
               "        var _col = Int(UInt(_p) % UInt(#{half_e}))"
             ], "_p"}
          end

        body =
          """
              var #{p_var} = Int(block_idx.x * block_dim.x + thread_idx.x) * #{@vec_width}
              if #{p_var} < #{total_pairs_e}:
          #{Enum.join(row_col_lines, "\n")}
                  var _xbase = _row * #{dim_e}
                  var _cbase = #{cos_base_e}
          #{sbase_line}
                  var _x1 = #{f32_load_vec4("b_in", "_xbase + _col", st.type)}
                  var _x2 = #{f32_load_vec4("b_in", "_xbase + #{half_e} + _col", st.type)}
                  var _c1 = #{c1_load}
                  var _s1 = #{s1_load}
                  var _c2 = #{c2_load}
                  var _s2 = #{s2_load}
                  var _o1 = _x1 * _c1 - _x2 * _s1
                  var _o2 = _x2 * _c2 + _x1 * _s2
                  #{emit_vec_store("b_out", "_xbase + _col", f32_to_out("_o1", st.type), st.type, 4)}
                  #{emit_vec_store("b_out", "_xbase + #{half_e} + _col", f32_to_out("_o2", st.type), st.type, 4)}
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
          "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=#{@block_1d})"
          |> guard_launch([total_pairs])

        {kernel, launch}

      true ->
        c1_load =
          if cos_last_unit?,
            do: f32_load_scalar("b_cos", "_cbase", st.type),
            else: f32_load_scalar("b_cos", "_cbase + _col", st.type)

        s1_load =
          if sin_last_unit?,
            do: f32_load_scalar("b_sin", "_sbase", st.type),
            else: f32_load_scalar("b_sin", "_sbase + _col", st.type)

        c2_load =
          if st.cs_full? and not cos_last_unit?,
            do: f32_load_scalar("b_cos", "_cbase + #{half_e} + _col", st.type),
            else: "_c1"

        s2_load =
          if st.cs_full? and not sin_last_unit?,
            do: f32_load_scalar("b_sin", "_sbase + #{half_e} + _col", st.type),
            else: "_s1"

        {off1_e, off2_e} =
          if st.mode == :interleaved do
            {"_xbase + _col * 2", "_xbase + _col * 2 + 1"}
          else
            {"_xbase + _col", "_xbase + #{half_e} + _col"}
          end

        grid = BufferPlan.to_mojo_int(SymDim.ceil_div(total_pairs, @block_1d))

        sbase_line_s =
          if sin_base_e == cos_base_e,
            do: "        var _sbase = _cbase",
            else: "        var _sbase = #{sin_base_e}"

        row_col_lines_s =
          if SymDim.static_int?(half) and half > 0 and Bitwise.band(half, half - 1) == 0 do
            shift = trunc(:math.log2(half))

            [
              "        var _row = _p >> #{shift}",
              "        var _col = _p & #{half - 1}"
            ]
          else
            [
              "        var _row = Int(UInt(_p) // UInt(#{half_e}))",
              "        var _col = Int(UInt(_p) % UInt(#{half_e}))"
            ]
          end

        body =
          """
              var _p = Int(block_idx.x * block_dim.x + thread_idx.x)
              if _p < #{total_pairs_e}:
          #{Enum.join(row_col_lines_s, "\n")}
                  var _xbase = _row * #{dim_e}
                  var _cbase = #{cos_base_e}
          #{sbase_line_s}
                  var _x1 = #{f32_load_scalar("b_in", off1_e, st.type)}
                  var _x2 = #{f32_load_scalar("b_in", off2_e, st.type)}
                  var _c1 = #{c1_load}
                  var _s1 = #{s1_load}
                  var _c2 = #{c2_load}
                  var _s2 = #{s2_load}
                  var _o1 = _x1 * _c1 - _x2 * _s1
                  var _o2 = _x2 * _c2 + _x1 * _s2
                  b_out[unsafe_offset=#{off1_e}] = #{f32_to_out("_o1", st.type)}
                  b_out[unsafe_offset=#{off2_e}] = #{f32_to_out("_o2", st.type)}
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
          "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=#{@block_1d})"
          |> guard_launch([total_pairs])

        {kernel, launch}
    end
  end

  defp qkv_in_base_expr(row_var, dim, nil, _off, _heads), do: "#{row_var} * #{dim}"

  defp qkv_in_base_expr(row_var, dim, stride, off, heads) do
    stride_e = BufferPlan.to_mojo_int(stride)
    off_str = if SymDim.static_eq?(off, 0), do: "", else: " + #{BufferPlan.to_mojo_int(off)}"

    cond do
      heads == 1 ->
        "#{row_var} * #{stride_e}#{off_str}"

      Bitwise.band(heads, heads - 1) == 0 ->
        sh = trunc(:math.log2(heads))
        "(#{row_var} >> #{sh}) * #{stride_e}#{off_str} + (#{row_var} & #{heads - 1}) * #{dim}"

      true ->
        "Int(UInt(#{row_var}) // UInt(#{heads})) * #{stride_e}#{off_str} + Int(UInt(#{row_var}) % UInt(#{heads})) * #{dim}"
    end
  end

  @doc false
  def emit_gpu_qkv_post(st) do
    kname = "_gpu_stage_#{st.id}"
    sc = Types.mojo_scalar(st.type)
    half = st.half
    dim = 2 * half
    q_rows_e = BufferPlan.to_mojo_int(st.q_rows)
    kv_rows_e = BufferPlan.to_mojo_int(st.k_rows)
    total_rows = SymDim.add(st.q_rows, SymDim.mul(2, st.k_rows))
    k_slice_out = Map.get(st, :k_slice_out)
    v_slice_out = Map.get(st, :v_slice_out)

    {q_cos_base_e, q_cos_last_unit?} =
      rope_cs_index_spec(st.q_outer_dims, st.cos_shape, st.cos_axes, "_row")

    {q_sin_base_e, q_sin_last_unit?} =
      rope_cs_index_spec(st.q_outer_dims, st.sin_shape, st.sin_axes, "_row")

    {k_cos_base_e, k_cos_last_unit?} =
      rope_cs_index_spec(st.k_outer_dims, st.cos_shape, st.cos_axes, "_krow")

    {k_sin_base_e, k_sin_last_unit?} =
      rope_cs_index_spec(st.k_outer_dims, st.sin_shape, st.sin_axes, "_krow")

    out_dims = Tuple.to_list(st.kv_out_shape)
    slice_dims = Tuple.to_list(st.scatter_slice_shape)
    out_strides = Types.row_major_strides(st.kv_out_shape)
    dyn_ids = st.scatter_dyn_start_ids

    dyn_params =
      Enum.map(dyn_ids, fn sid ->
        ssc = Types.mojo_scalar(Map.fetch!(st.scatter_dyn_start_types, sid))
        "    b_s_#{sid}: Pointer[#{ssc}, MutAnyOrigin],"
      end)

    dyn_args = Enum.map(dyn_ids, &"d_#{&1}")

    start_terms =
      st.scatter_starts
      |> Enum.with_index()
      |> Enum.flat_map(fn {spec, ax} ->
        td = BufferPlan.to_mojo_int(Enum.at(out_dims, ax))
        sd = BufferPlan.to_mojo_int(Enum.at(slice_dims, ax))
        stride = BufferPlan.to_mojo_int(Enum.at(out_strides, ax))
        max_s = "max(0, #{td} - #{sd})"

        case spec do
          {:static, 0} ->
            []

          {:static, v} ->
            ["min(max(#{BufferPlan.to_mojo_int(v)}, 0), #{max_s}) * #{stride}"]

          {:dynamic, sid} ->
            st_type = Map.fetch!(st.scatter_dyn_start_types, sid)
            clamped = Ops.emit_clamped_index("b_s_#{sid}[unsafe_offset=0]", st_type, max_s)
            ["(#{clamped}) * #{stride}"]
        end
      end)

    tbase_expr = if start_terms == [], do: "0", else: Enum.join(start_terms, " + ")

    {qg_params, qg_args} =
      if st.q_norm_gamma != nil,
        do: {["    b_qg: Pointer[#{sc}, MutAnyOrigin],"], ["d_#{st.q_norm_gamma}"]},
        else: {[], []}

    {kg_params, kg_args} =
      if st.k_norm_gamma != nil,
        do: {["    b_kg: Pointer[#{sc}, MutAnyOrigin],"], ["d_#{st.k_norm_gamma}"]},
        else: {[], []}

    {ksl_params, ksl_args} =
      if k_slice_out != nil,
        do: {["    b_kslice: Pointer[#{sc}, MutAnyOrigin],"], ["d_#{k_slice_out}"]},
        else: {[], []}

    {vsl_params, vsl_args} =
      if v_slice_out != nil,
        do: {["    b_vslice: Pointer[#{sc}, MutAnyOrigin],"], ["d_#{v_slice_out}"]},
        else: {[], []}

    base_params =
      [
        "    b_qin: Pointer[#{sc}, MutAnyOrigin],",
        "    b_kin: Pointer[#{sc}, MutAnyOrigin],",
        "    b_vin: Pointer[#{sc}, MutAnyOrigin],",
        "    b_cos: Pointer[#{sc}, MutAnyOrigin],",
        "    b_sin: Pointer[#{sc}, MutAnyOrigin],",
        "    b_qout: Pointer[#{sc}, MutAnyOrigin],",
        "    b_kout: Pointer[#{sc}, MutAnyOrigin],",
        "    b_vout: Pointer[#{sc}, MutAnyOrigin],"
      ] ++ qg_params ++ kg_params ++ ksl_params ++ vsl_params ++ dyn_params

    base_args =
      [
        "d_#{st.q_input}",
        "d_#{st.k_input}",
        "d_#{st.v_input}",
        "d_#{st.cos}",
        "d_#{st.sin}",
        "d_#{st.q_out}",
        "d_#{st.k_out}",
        "d_#{st.v_out}"
      ] ++ qg_args ++ kg_args ++ ksl_args ++ vsl_args ++ dyn_args

    emit_rope_branch = fn in_buf,
                          in_base_var,
                          out_buf,
                          out_prefix,
                          out_base_var,
                          extra_out_buf,
                          norm_denom,
                          norm_eps,
                          gamma_buf,
                          norm_cbg?,
                          cos_last_unit?,
                          sin_last_unit? ->
      c1_load =
        if cos_last_unit?,
          do: f32_load_scalar("b_cos", "_cbase", st.type),
          else: f32_load_scalar("b_cos", "_cbase + _c", st.type)

      s1_load =
        if sin_last_unit?,
          do: f32_load_scalar("b_sin", "_sbase", st.type),
          else: f32_load_scalar("b_sin", "_sbase + _c", st.type)

      c2_load =
        if st.cs_full? and not cos_last_unit?,
          do: f32_load_scalar("b_cos", "_cbase + #{half} + _c", st.type),
          else: "_c1"

      s2_load =
        if st.cs_full? and not sin_last_unit?,
          do: f32_load_scalar("b_sin", "_sbase + #{half} + _c", st.type),
          else: "_s1"

      store_extra_lines = fn ind ->
        if extra_out_buf != nil do
          "\n#{ind}#{extra_out_buf}[unsafe_offset=#{out_base_var} + _c] = _r1\n#{ind}#{extra_out_buf}[unsafe_offset=#{out_base_var} + #{half} + _c] = _r2"
        else
          ""
        end
      end

      cbg_half? = norm_cbg? and st.type in [{:f, 16}, {:bf, 16}]

      cond do
        norm_denom != nil and half <= 128 ->
          denom_lit = Types.format_literal(norm_denom, {:f, 32})
          eps_lit = Types.format_literal(norm_eps, {:f, 32})

          n1 =
            cond do
              gamma_buf != nil and cbg_half? ->
                "Float32(#{f32_to_out("_ra[_it] * _inv_rms", st.type)}) * #{f32_load_scalar(gamma_buf, "_c", st.type)}"

              gamma_buf != nil ->
                "_ra[_it] * _inv_rms * #{f32_load_scalar(gamma_buf, "_c", st.type)}"

              true ->
                "_ra[_it] * _inv_rms"
            end

          n2 =
            cond do
              gamma_buf != nil and cbg_half? ->
                "Float32(#{f32_to_out("_rb[_it] * _inv_rms", st.type)}) * #{f32_load_scalar(gamma_buf, "#{half} + _c", st.type)}"

              gamma_buf != nil ->
                "_rb[_it] * _inv_rms * #{f32_load_scalar(gamma_buf, "#{half} + _c", st.type)}"

              true ->
                "_rb[_it] * _inv_rms"
            end

          """
                      var _ra = SIMD[DType.float32, 4](0.0)
                      var _rb = SIMD[DType.float32, 4](0.0)
                      var _sq = Float32(0.0)
                      comptime for _it in range((#{half} + WARP_SIZE - 1) // WARP_SIZE):
                          var _c = _lane + _it * WARP_SIZE
                          if _c < #{half}:
                              var _a = #{f32_load_scalar(in_buf, "#{in_base_var} + _c", st.type)}
                              var _b = #{f32_load_scalar(in_buf, "#{in_base_var} + #{half} + _c", st.type)}
                              _ra[_it] = _a
                              _rb[_it] = _b
                              _sq += _a * _a + _b * _b
                      var _inv_rms = rsqrt(warp_sum(_sq) * (Float32(1.0) / #{denom_lit}) + #{eps_lit})
                      comptime for _it in range((#{half} + WARP_SIZE - 1) // WARP_SIZE):
                          var _c = _lane + _it * WARP_SIZE
                          if _c < #{half}:
                              var _x1 = Float32(#{f32_to_out(n1, st.type)})
                              var _x2 = Float32(#{f32_to_out(n2, st.type)})
                              var _c1 = #{c1_load}
                              var _s1 = #{s1_load}
                              var _c2 = #{c2_load}
                              var _s2 = #{s2_load}
                              var _r1 = #{f32_to_out("_x1 * _c1 - _x2 * _s1", st.type)}
                              var _r2 = #{f32_to_out("_x2 * _c2 + _x1 * _s2", st.type)}
                              #{out_buf}[unsafe_offset=#{out_prefix}#{out_base_var} + _c] = _r1
                              #{out_buf}[unsafe_offset=#{out_prefix}#{out_base_var} + #{half} + _c] = _r2#{store_extra_lines.("                    ")}
          """
          |> String.trim_trailing()

        norm_denom != nil ->
          denom_lit = Types.format_literal(norm_denom, {:f, 32})
          eps_lit = Types.format_literal(norm_eps, {:f, 32})
          q1_raw = "#{f32_load_scalar(in_buf, "#{in_base_var} + _c", st.type)} * _inv_rms"

          q2_raw =
            "#{f32_load_scalar(in_buf, "#{in_base_var} + #{half} + _c", st.type)} * _inv_rms"

          n1 =
            cond do
              gamma_buf != nil and cbg_half? ->
                "Float32(#{f32_to_out(q1_raw, st.type)}) * #{f32_load_scalar(gamma_buf, "_c", st.type)}"

              gamma_buf != nil ->
                "#{q1_raw} * #{f32_load_scalar(gamma_buf, "_c", st.type)}"

              true ->
                q1_raw
            end

          n2 =
            cond do
              gamma_buf != nil and cbg_half? ->
                "Float32(#{f32_to_out(q2_raw, st.type)}) * #{f32_load_scalar(gamma_buf, "#{half} + _c", st.type)}"

              gamma_buf != nil ->
                "#{q2_raw} * #{f32_load_scalar(gamma_buf, "#{half} + _c", st.type)}"

              true ->
                q2_raw
            end

          """
                      var _sq = Float32(0.0)
                      var _c = _lane
                      while _c < #{half}:
                          var _a = #{f32_load_scalar(in_buf, "#{in_base_var} + _c", st.type)}
                          var _b = #{f32_load_scalar(in_buf, "#{in_base_var} + #{half} + _c", st.type)}
                          _sq += _a * _a + _b * _b
                          _c += WARP_SIZE
                      var _inv_rms = rsqrt(warp_sum(_sq) * (Float32(1.0) / #{denom_lit}) + #{eps_lit})
                      _c = _lane
                      while _c < #{half}:
                          var _x1 = Float32(#{f32_to_out(n1, st.type)})
                          var _x2 = Float32(#{f32_to_out(n2, st.type)})
                          var _c1 = #{c1_load}
                          var _s1 = #{s1_load}
                          var _c2 = #{c2_load}
                          var _s2 = #{s2_load}
                          var _r1 = #{f32_to_out("_x1 * _c1 - _x2 * _s1", st.type)}
                          var _r2 = #{f32_to_out("_x2 * _c2 + _x1 * _s2", st.type)}
                          #{out_buf}[unsafe_offset=#{out_prefix}#{out_base_var} + _c] = _r1
                          #{out_buf}[unsafe_offset=#{out_prefix}#{out_base_var} + #{half} + _c] = _r2#{store_extra_lines.("                ")}
                          _c += WARP_SIZE
          """
          |> String.trim_trailing()

        true ->
          """
                      var _c = _lane
                      while _c < #{half}:
                          var _x1 = #{f32_load_scalar(in_buf, "#{in_base_var} + _c", st.type)}
                          var _x2 = #{f32_load_scalar(in_buf, "#{in_base_var} + #{half} + _c", st.type)}
                          var _c1 = #{c1_load}
                          var _s1 = #{s1_load}
                          var _c2 = #{c2_load}
                          var _s2 = #{s2_load}
                          var _r1 = #{f32_to_out("_x1 * _c1 - _x2 * _s1", st.type)}
                          var _r2 = #{f32_to_out("_x2 * _c2 + _x1 * _s2", st.type)}
                          #{out_buf}[unsafe_offset=#{out_prefix}#{out_base_var} + _c] = _r1
                          #{out_buf}[unsafe_offset=#{out_prefix}#{out_base_var} + #{half} + _c] = _r2#{store_extra_lines.("                ")}
                          _c += WARP_SIZE
          """
          |> String.trim_trailing()
      end
    end

    q_in_base_e =
      qkv_in_base_expr(
        "_row",
        dim,
        Map.get(st, :q_slice_stride),
        Map.get(st, :q_slice_off),
        Map.get(st, :q_slice_heads)
      )

    k_in_base_e =
      qkv_in_base_expr(
        "_krow",
        dim,
        Map.get(st, :k_slice_stride),
        Map.get(st, :k_slice_off),
        Map.get(st, :k_slice_heads)
      )

    v_in_base_e =
      qkv_in_base_expr(
        "_vrow",
        dim,
        Map.get(st, :v_slice_stride),
        Map.get(st, :v_slice_off),
        Map.get(st, :v_slice_heads)
      )

    q_branch =
      emit_rope_branch.(
        "b_qin",
        "_qin_base",
        "b_qout",
        "",
        "_xbase",
        nil,
        st.q_norm_denom,
        st.q_norm_eps,
        if(st.q_norm_gamma != nil, do: "b_qg", else: nil),
        Map.get(st, :q_norm_cast_before_gamma?, false),
        q_cos_last_unit?,
        q_sin_last_unit?
      )

    k_branch =
      emit_rope_branch.(
        "b_kin",
        "_kin_base",
        "b_kout",
        "_tbase + ",
        "_kbase",
        if(k_slice_out != nil, do: "b_kslice", else: nil),
        st.k_norm_denom,
        st.k_norm_eps,
        if(st.k_norm_gamma != nil, do: "b_kg", else: nil),
        Map.get(st, :k_norm_cast_before_gamma?, false),
        k_cos_last_unit?,
        k_sin_last_unit?
      )

    v_copy_body =
      if rem(dim, @vec_width) == 0 and not Types.complex_type?(st.type) do
        vsl_store =
          if v_slice_out != nil,
            do:
              "\n                #{emit_vec_store("b_vslice", "_vbase + _c", "_vv", st.type, @vec_width)}",
            else: ""

        """
                    var _c = _lane * #{@vec_width}
                    while _c < #{dim}:
                        var _vv = #{emit_vec_load("b_vin", "_vin_base + _c", st.type, @vec_width)}
                        #{emit_vec_store("b_vout", "_tbase + _vbase + _c", "_vv", st.type, @vec_width)}#{vsl_store}
                        _c += WARP_SIZE * #{@vec_width}
        """
        |> String.trim_trailing()
      else
        vsl_store =
          if v_slice_out != nil,
            do: "\n                b_vslice[unsafe_offset=_vbase + _c] = _vv",
            else: ""

        """
                    var _c = _lane
                    while _c < #{dim}:
                        var _vv = b_vin[unsafe_offset=_vin_base + _c]
                        b_vout[unsafe_offset=_tbase + _vbase + _c] = _vv#{vsl_store}
                        _c += WARP_SIZE
        """
        |> String.trim_trailing()
      end

    q_sbase_e = if q_sin_base_e == q_cos_base_e, do: "_cbase", else: q_sin_base_e
    k_sbase_e = if k_sin_base_e == k_cos_base_e, do: "_cbase", else: k_sin_base_e
    kv_size_e = BufferPlan.to_mojo_int(st.kv_size)

    kv_rows_init =
      if SymDim.static_gt?(st.kv_size, 0),
        do: kv_rows_e,
        else: "#{kv_rows_e} if #{kv_size_e} > 0 else 0"

    body =
      """
          comptime _NWARPS = 128 // WARP_SIZE
          comptime _WARP_ITERS = 4 // _NWARPS
          var _tid = Int(thread_idx.x)
          var _wid = _tid // WARP_SIZE
          var _lane = _tid % WARP_SIZE
          var _qrows = #{q_rows_e}
          var _kvrows = #{kv_rows_init}
          var _tbase = #{tbase_expr}
          comptime for _wi in range(_WARP_ITERS):
              var _row = Int(block_idx.x) * 4 + _wid + _wi * _NWARPS
              if _row < _qrows:
                  var _qin_base = #{q_in_base_e}
                  var _xbase = _row * #{dim}
                  var _cbase = #{q_cos_base_e}
                  var _sbase = #{q_sbase_e}
      #{q_branch}
              elif _row < _qrows + _kvrows:
                  var _krow = _row - _qrows
                  var _kin_base = #{k_in_base_e}
                  var _kbase = _krow * #{dim}
                  var _cbase = #{k_cos_base_e}
                  var _sbase = #{k_sbase_e}
      #{k_branch}
              elif _row < _qrows + _kvrows + _kvrows:
                  var _vrow = _row - _qrows - _kvrows
                  var _vin_base = #{v_in_base_e}
                  var _vbase = _vrow * #{dim}
      #{v_copy_body}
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

    grid = BufferPlan.to_mojo_int(SymDim.ceil_div(total_rows, 4))

    copy_k =
      """
              if Int(d_#{st.k_out}.unsafe_ptr()) != Int(d_#{st.k_target}.unsafe_ptr()):
                  d_#{st.k_out}.enqueue_copy_from(d_#{st.k_target})
      """
      |> String.trim_trailing()
      |> guard_launch([st.kv_size])

    copy_v =
      """
              if Int(d_#{st.v_out}.unsafe_ptr()) != Int(d_#{st.v_target}.unsafe_ptr()):
                  d_#{st.v_out}.enqueue_copy_from(d_#{st.v_target})
      """
      |> String.trim_trailing()
      |> guard_launch([st.kv_size])

    exec_line =
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=128)"
      |> guard_launch([total_rows])

    {kernel, copy_k <> "\n" <> copy_v <> "\n" <> exec_line}
  end
end
