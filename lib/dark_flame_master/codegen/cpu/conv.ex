defmodule DarkFlameMaster.Codegen.CPU.Conv do
  @moduledoc false

  alias DarkFlameMaster.{BufferPlan, SymDim, Types}
  alias DarkFlameMaster.Codegen.Ops

  import DarkFlameMaster.Codegen.CPU.Emit,
    only: [emit_inline_par_dispatch: 9, indent_cpu_lines: 2]

  import DarkFlameMaster.Codegen.CPU.MatMul, only: [cpu_matmul_call: 4]

  @doc false
  def cpu_conv_uses_matmul?(st) do
    case cpu_conv_strategy(st) do
      {kind, _} when kind in [:im2col_matmul, :dw_gemm, :dx_col2im] -> true
      _ -> false
    end
  end

  defp cpu_conv_strategy(st) do
    if st.type in [{:f, 32}, {:f, 16}, {:bf, 16}] and
         st.input_type == st.type and
         st.kernel_type == st.type and
         tuple_size(st.out_shape) == 4 and
         not SymDim.static_eq?(st.size, 0) do
      in_dims = Tuple.to_list(st.input_shape)
      ker_dims = Tuple.to_list(st.kernel_shape)
      out_dims = Tuple.to_list(st.out_shape)

      [_in_n_ax, in_c_ax | in_sp_axes] = st.input_permutation
      [ker_o_ax, ker_i_ax | ker_sp_axes] = st.kernel_permutation
      [out_n_ax, _out_c_ax | out_sp_axes] = st.output_permutation

      n_out = Enum.at(out_dims, out_n_ax)
      c_in_total = Enum.at(in_dims, in_c_ax)
      c_out = Enum.at(ker_dims, ker_o_ax)
      c_in_g = Enum.at(ker_dims, ker_i_ax)
      in_sp_dims = Enum.map(in_sp_axes, &Enum.at(in_dims, &1))
      ker_sp_dims = Enum.map(ker_sp_axes, &Enum.at(ker_dims, &1))
      out_sp_dims = Enum.map(out_sp_axes, &Enum.at(out_dims, &1))

      fg = st.feature_group_size
      bg = st.batch_group_size

      in_nchw? = st.input_permutation == [0, 1, 2, 3]
      in_nhwc? = st.input_permutation == [0, 3, 1, 2]
      in_iohw? = st.input_permutation == [1, 0, 2, 3]
      in_ihwo? = st.input_permutation == [3, 0, 1, 2]

      out_nchw? = st.output_permutation == [0, 1, 2, 3]
      out_nhwc? = st.output_permutation == [0, 3, 1, 2]
      out_iohw? = st.output_permutation == [1, 0, 2, 3]
      out_hwoi? = st.output_permutation == [2, 3, 0, 1]
      out_ihwo? = st.output_permutation == [3, 0, 1, 2]

      ker_layout =
        case st.kernel_permutation do
          [0, 1, 2, 3] -> :oihw
          [1, 0, 2, 3] -> :iohw
          [0, 3, 1, 2] -> :ohwi
          [3, 0, 1, 2] -> :ihwo
          [3, 2, 0, 1] -> :hwio
          [2, 3, 0, 1] -> :hwoi
          _ -> nil
        end

      depthwise_2d? =
        fg > 1 and bg == 1 and
          SymDim.static_eq?(c_in_g, 1) and SymDim.static_eq?(c_out, fg) and
          SymDim.static_eq?(c_in_total, fg) and
          ((in_nchw? and out_nchw?) or (in_nhwc? and out_nhwc?)) and
          ker_layout != nil

      depthwise_dw_2d? =
        fg == 1 and bg > 1 and
          SymDim.static_eq?(n_out, 1) and SymDim.static_eq?(c_out, bg) and
          st.input_dilation == [1, 1] and
          ((in_iohw? and ker_layout == :iohw and out_iohw?) or
             (in_ihwo? and ker_layout == :ihwo and (out_hwoi? or out_ihwo?)))

      dw_gemm? =
        fg == 1 and bg >= 1 and not depthwise_dw_2d? and
          st.input_dilation == [1, 1] and
          SymDim.static_int?(n_out) and n_out > 0 and
          SymDim.static_int?(c_out) and c_out > 0 and rem(c_out, bg) == 0 and
          ((in_iohw? and ker_layout == :iohw and out_iohw?) or
             (in_ihwo? and ker_layout == :ihwo and (out_hwoi? or out_ihwo?)))

      dx_col2im? =
        fg >= 1 and bg == 1 and not depthwise_2d? and
          st.strides == [1, 1] and st.input_dilation != [1, 1] and
          SymDim.static_int?(c_in_total) and c_in_total > 0 and
          SymDim.static_int?(c_out) and c_out > 0 and
          SymDim.static_int?(c_in_g) and c_in_g > 0 and
          rem(c_out, fg) == 0 and
          ((in_nchw? and out_nchw?) or (in_nhwc? and out_nhwc?)) and
          ker_layout != nil

      im2col_matmul? =
        fg >= 1 and bg == 1 and not depthwise_2d? and
          st.input_dilation == [1, 1] and
          (fg == 1 or
             (SymDim.static_int?(c_out) and c_out > 0 and rem(c_out, fg) == 0 and
                SymDim.static_int?(c_in_g) and c_in_g > 0)) and
          ((in_nchw? and out_nchw?) or (in_nhwc? and out_nhwc?)) and
          ker_layout != nil

      cond do
        depthwise_2d? ->
          [h_in, w_in] = in_sp_dims
          [r, s] = ker_sp_dims
          [oh, ow] = out_sp_dims
          [sh, sw] = st.strides
          [dh, dw] = st.kernel_dilation
          [id_h, id_w] = st.input_dilation
          [{ph, _}, {pw, _}] = st.padding

          {:depthwise_2d,
           %{
             n: n_out,
             c: c_out,
             h_in: h_in,
             w_in: w_in,
             r: r,
             s: s,
             oh: oh,
             ow: ow,
             sh: sh,
             sw: sw,
             dh: dh,
             dw: dw,
             id_h: id_h,
             id_w: id_w,
             ph: ph,
             pw: pw,
             in_nchw?: in_nchw?,
             ker_rs_c?: ker_layout in [:hwio, :hwoi, :ihwo]
           }}

        depthwise_dw_2d? ->
          [h_in, w_in] = in_sp_dims
          [h_g, w_g] = ker_sp_dims
          [r, s] = out_sp_dims
          [sh, sw] = st.strides
          [dh, dw] = st.kernel_dilation
          [{ph, _}, {pw, _}] = st.padding

          {:depthwise_dw_2d,
           %{
             n_batch: c_in_g,
             c: c_out,
             h_in: h_in,
             w_in: w_in,
             h_g: h_g,
             w_g: w_g,
             r: r,
             s: s,
             sh: sh,
             sw: sw,
             dh: dh,
             dw: dw,
             ph: ph,
             pw: pw,
             nhwc?: in_ihwo?,
             out_hwoi?: out_hwoi?
           }}

        dw_gemm? ->
          [h_in, w_in] = in_sp_dims
          [h_g, w_g] = ker_sp_dims
          [r, s] = out_sp_dims
          [sh, sw] = st.strides
          [dh, dw] = st.kernel_dilation
          [{ph, _}, {pw, _}] = st.padding
          g_cnt = bg
          c_in_g_w = n_out
          c_in_tot = g_cnt * c_in_g_w
          c_out_g = div(c_out, g_cnt)
          p_hw = SymDim.mul(h_g, w_g)
          k_col = SymDim.mul(c_in_g_w, SymDim.mul(r, s))

          is_1x1_direct? =
            SymDim.static_eq?(r, 1) and SymDim.static_eq?(s, 1) and dh == 1 and dw == 1 and
              ph == 0 and pw == 0 and h_in == h_g and w_in == w_g

          {:dw_gemm,
           %{
             n_batch: c_in_g,
             g_cnt: g_cnt,
             c_in_g_w: c_in_g_w,
             c_in_total: c_in_tot,
             c_out_total: c_out,
             c_out_g: c_out_g,
             h_in: h_in,
             w_in: w_in,
             h_g: h_g,
             w_g: w_g,
             p_hw: p_hw,
             r: r,
             s: s,
             k_col: k_col,
             sh: sh,
             sw: sw,
             dh: dh,
             dw: dw,
             ph: ph,
             pw: pw,
             nhwc?: in_ihwo?,
             out_hwoi?: out_hwoi?,
             is_1x1_direct?: is_1x1_direct?
           }}

        dx_col2im? ->
          [h_g, w_g] = in_sp_dims
          [r, s] = ker_sp_dims
          [oh, ow] = out_sp_dims
          [dh, dw] = st.kernel_dilation
          [id_h, id_w] = st.input_dilation
          [{ph, _}, {pw, _}] = st.padding
          c_out_g = div(c_out, fg)

          {:dx_col2im,
           %{
             n: n_out,
             fg: fg,
             c_in_total: c_in_total,
             c_in_g: c_in_g,
             c_out_total: c_out,
             c_out_g: c_out_g,
             h_g: h_g,
             w_g: w_g,
             r: r,
             s: s,
             oh: oh,
             ow: ow,
             dh: dh,
             dw: dw,
             id_h: id_h,
             id_w: id_w,
             ph: ph,
             pw: pw,
             nhwc?: in_nhwc?,
             ker_layout: ker_layout
           }}

        im2col_matmul? ->
          [h_in, w_in] = in_sp_dims
          [r, s] = ker_sp_dims
          [oh, ow] = out_sp_dims
          [sh, sw] = st.strides
          [dh, dw] = st.kernel_dilation
          [{ph, _}, {pw, _}] = st.padding
          c_out_g = if fg == 1, do: c_out, else: div(c_out, fg)

          is_1x1_direct? =
            SymDim.static_eq?(r, 1) and SymDim.static_eq?(s, 1) and sh == 1 and sw == 1 and
              dh == 1 and dw == 1 and ph == 0 and pw == 0 and h_in == oh and w_in == ow

          {:im2col_matmul,
           %{
             n: n_out,
             fg: fg,
             c_in_total: c_in_total,
             c_in_g: c_in_g,
             c_out_total: c_out,
             c_out_g: c_out_g,
             h_in: h_in,
             w_in: w_in,
             r: r,
             s: s,
             oh: oh,
             ow: ow,
             sh: sh,
             sw: sw,
             dh: dh,
             dw: dw,
             ph: ph,
             pw: pw,
             nhwc?: in_nhwc?,
             ker_layout: ker_layout,
             is_1x1_direct?: is_1x1_direct?
           }}

        true ->
          :general
      end
    else
      :general
    end
  end

  @doc false
  def emit_conv(st, all_nodes, standalone_gemm?) do
    in_dims = Tuple.to_list(st.input_shape)
    ker_dims = Tuple.to_list(st.kernel_shape)
    out_dims = Tuple.to_list(st.out_shape)
    in_strides = Types.row_major_strides(st.input_shape)
    ker_strides = Types.row_major_strides(st.kernel_shape)
    out_strides = Types.row_major_strides(st.out_shape)
    rank = length(out_dims)
    spatial = rank - 2
    acc_type = Types.compute_type(st.type)
    zero = Types.format_literal(0, acc_type)

    [in_n_ax, in_c_ax | in_sp_axes] = st.input_permutation
    [ker_o_ax, ker_i_ax | ker_sp_axes] = st.kernel_permutation
    [out_n_ax, out_c_ax | out_sp_axes] = st.output_permutation

    c_out = Enum.at(ker_dims, ker_o_ax)
    c_in_g = Enum.at(ker_dims, ker_i_ax)
    n_out = Enum.at(out_dims, out_n_ax)
    ker_sp_dims = Enum.map(ker_sp_axes, &Enum.at(ker_dims, &1))
    ker_sp_strides = Types.row_major_strides(List.to_tuple(ker_sp_dims))
    ker_sp_size = Enum.reduce(ker_sp_dims, 1, &SymDim.mul(&2, &1))

    fg = st.feature_group_size
    bg = st.batch_group_size

    n_out_coord = Ops.coord_expr("_o", out_n_ax, out_dims, out_strides)
    co_coord = Ops.coord_expr("_o", out_c_ax, out_dims, out_strides)

    group_lines =
      cond do
        bg > 1 ->
          [
            "        var _co_per_bg = #{BufferPlan.to_mojo_int(c_out)} // #{bg}",
            "        var _bg_idx = _co // _co_per_bg",
            "        var _n_in = _bg_idx * #{BufferPlan.to_mojo_int(n_out)} + _n_out",
            "        var _ci_base = 0"
          ]

        fg > 1 ->
          [
            "        var _co_per_fg = #{BufferPlan.to_mojo_int(c_out)} // #{fg}",
            "        var _fg_idx = _co // _co_per_fg",
            "        var _n_in = _n_out",
            "        var _ci_base = _fg_idx * #{BufferPlan.to_mojo_int(c_in_g)}"
          ]

        true ->
          [
            "        var _n_in = _n_out",
            "        var _ci_base = 0"
          ]
      end

    out_sp_decls =
      Enum.map(0..(spatial - 1)//1, fn d ->
        c = Ops.coord_expr("_o", Enum.at(out_sp_axes, d), out_dims, out_strides)
        stride = Enum.at(st.strides, d)
        {pad_lo, _pad_hi} = Enum.at(st.padding, d)
        "        var _ob_#{d} = (#{c}) * #{stride} - (#{pad_lo})"
      end)

    in_n_s = BufferPlan.to_mojo_int(Enum.at(in_strides, in_n_ax))
    in_c_s = BufferPlan.to_mojo_int(Enum.at(in_strides, in_c_ax))
    ker_o_s = BufferPlan.to_mojo_int(Enum.at(ker_strides, ker_o_ax))
    ker_i_s = BufferPlan.to_mojo_int(Enum.at(ker_strides, ker_i_ax))

    sp_loop_lines =
      Enum.flat_map(0..(spatial - 1)//1, fn d ->
        kc = Ops.coord_expr("_ks", d, ker_sp_dims, ker_sp_strides)
        kdil = Enum.at(st.kernel_dilation, d)
        idil = Enum.at(st.input_dilation, d)
        in_ax = Enum.at(in_sp_axes, d)
        ker_ax = Enum.at(ker_sp_axes, d)
        in_d = BufferPlan.to_mojo_int(Enum.at(in_dims, in_ax))
        in_s = BufferPlan.to_mojo_int(Enum.at(in_strides, in_ax))
        ker_s = BufferPlan.to_mojo_int(Enum.at(ker_strides, ker_ax))
        pos = if kdil == 1, do: "_ob_#{d} + _kc_#{d}", else: "_ob_#{d} + _kc_#{d} * #{kdil}"

        k_line = "            var _kc_#{d} = #{kc}"
        k_off = "            _k_sp += _kc_#{d} * #{ker_s}"

        if idil == 1 do
          [
            k_line,
            k_off,
            "            var _ip_#{d} = #{pos}",
            "            if _ip_#{d} < 0 or _ip_#{d} >= #{in_d}:",
            "                _in_b = False",
            "            else:",
            "                _i_sp += _ip_#{d} * #{in_s}"
          ]
        else
          [
            k_line,
            k_off,
            "            var _ip_#{d} = #{pos}",
            "            if _ip_#{d} < 0 or (_ip_#{d} % #{idil}) != 0 or (_ip_#{d} // #{idil}) >= #{in_d}:",
            "                _in_b = False",
            "            else:",
            "                _i_sp += (_ip_#{d} // #{idil}) * #{in_s}"
          ]
        end
      end)

    in_val =
      Types.cast_expr(
        "b_#{st.input}[unsafe_offset=_i_base + _i_sp + _ci * #{in_c_s}]",
        st.input_type,
        acc_type
      )

    ker_val =
      Types.cast_expr(
        "b_#{st.kernel}[unsafe_offset=_k_base + _k_sp + _ci_g * #{ker_i_s}]",
        st.kernel_type,
        acc_type
      )

    out_val = Types.from_compute("_acc", st.type)

    elem_body =
      ([
         "        var _n_out = #{n_out_coord}",
         "        var _co = #{co_coord}"
       ] ++
         group_lines ++
         out_sp_decls ++
         [
           "        var _i_base = _n_in * #{in_n_s} + _ci_base * #{in_c_s}",
           "        var _k_base = _co * #{ker_o_s}",
           "        var _acc = #{zero}",
           "        for _ks in range(#{BufferPlan.to_mojo_int(ker_sp_size)}):",
           "            var _in_b = True",
           "            var _i_sp = 0",
           "            var _k_sp = 0"
         ] ++
         sp_loop_lines ++
         [
           "            if _in_b:",
           "                for _ci_g in range(#{BufferPlan.to_mojo_int(c_in_g)}):",
           "                    var _ci = _ci_g",
           "                    _acc = _acc + #{in_val} * #{ker_val}",
           "        b_#{st.out_node}[unsafe_offset=_o] = #{out_val}"
         ])
      |> Enum.join("\n")

    size_e = BufferPlan.to_mojo_int(st.size)
    total_macs = SymDim.mul(st.size, SymDim.mul(c_in_g, ker_sp_size))

    general_conv =
      if SymDim.static_int?(st.size) and st.size < 16 do
        """
            for _o in range(#{size_e}):
        #{elem_body}
        """
        |> String.trim_trailing()
      else
        par_cond =
          if SymDim.static_int?(total_macs) and total_macs >= 32_768 do
            "_csz_#{st.id} >= 16"
          else
            "_csz_#{st.id} >= 1024"
          end

        conv_elem_clean =
          elem_body
          |> String.split("\n")
          |> Enum.map_join("\n", fn line ->
            "    " <> String.replace_prefix(line, "        ", "")
          end)

        conv_par_body =
          """
          for _o in range(_rs, _re):
          #{conv_elem_clean}
          """
          |> String.trim_trailing()

        conv_par_block =
          emit_inline_par_dispatch(
            "cv_#{st.id}",
            all_nodes,
            [],
            conv_par_body,
            "_csz_#{st.id}",
            "max(4, _csz_#{st.id} // (_nw_cv_#{st.id} * 8))",
            "min(_dfm_nw, max(1, _csz_#{st.id} // 4))",
            par_cond,
            "        "
          )

        """
            var _csz_#{st.id} = #{size_e}
            if _csz_#{st.id} > 0:
        #{conv_par_block}
        """
        |> String.trim_trailing()
      end

    case cpu_conv_strategy(st) do
      {:depthwise_2d, info} ->
        emit_cpu_conv_depthwise_2d(st, info, all_nodes)

      {:depthwise_dw_2d, info} ->
        emit_cpu_conv_depthwise_dw_2d(st, info, all_nodes)

      {:dw_gemm, info} ->
        emit_cpu_conv_dw_gemm(st, info, all_nodes, general_conv, standalone_gemm?)

      {:dx_col2im, info} ->
        emit_cpu_conv_dx_col2im(st, info, all_nodes, general_conv, standalone_gemm?)

      {:im2col_matmul, info} ->
        emit_cpu_conv_im2col_matmul(st, info, all_nodes, general_conv, standalone_gemm?)

      :general ->
        "    # stage #{st.id}: conv\n" <> general_conv
    end
  end

  defp emit_cpu_conv_matmul_block(
         tag,
         type,
         transpose_b?,
         a_ptr,
         b_ptr,
         c_ptr,
         m_var,
         n_var,
         k_var,
         m_dim,
         n_dim,
         k_dim,
         ind,
         standalone_gemm?
       ) do
    dt = Types.mojo_dtype(type)
    tb_flag = if transpose_b?, do: "True", else: "False"

    if standalone_gemm? do
      "#{ind}_dfm_cpu_standalone_gemm[#{dt}, #{tb_flag}](#{a_ptr}, #{b_ptr}, #{c_ptr}, #{m_var}, #{n_var}, #{k_var}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx)"
    else
      b_dims = if transpose_b?, do: [n_dim, k_dim], else: [k_dim, n_dim]
      mm_direct = cpu_matmul_call(transpose_b?, "_ctc_#{tag}", "_cta_#{tag}", "_ctb_#{tag}")

      direct_mm_lines = fn inner_ind ->
        """
        #{inner_ind}var _cta_#{tag} = TileTensor(#{a_ptr}, #{BufferPlan.to_mojo_row_major([m_dim, k_dim])})
        #{inner_ind}var _ctb_#{tag} = TileTensor(#{b_ptr}, #{BufferPlan.to_mojo_row_major(b_dims)})
        #{inner_ind}var _ctc_#{tag} = TileTensor(#{c_ptr}, #{BufferPlan.to_mojo_row_major([m_dim, n_dim])})
        #{inner_ind}#{mm_direct}
        """
        |> String.trim_trailing()
      end

      case type do
        {:bf, 16} ->
          f32_call = cpu_matmul_call(transpose_b?, "_ctcf_#{tag}", "_ctaf_#{tag}", "_ctbf_#{tag}")

          """
          #{ind}comptime if CompilationTarget.is_macos() and CompilationTarget.is_apple_silicon():
          #{ind}    var _caf_#{tag} = _DfmCpuBuf[Float32](#{m_var} * #{k_var}, False)
          #{ind}    if _caf_#{tag}.addr == 0:
          #{ind}        return -1
          #{ind}    var _cbf_#{tag} = _DfmCpuBuf[Float32](#{k_var} * #{n_var}, False)
          #{ind}    if _cbf_#{tag}.addr == 0:
          #{ind}        return -1
          #{ind}    var _ccf_#{tag} = _DfmCpuBuf[Float32](#{m_var} * #{n_var}, False)
          #{ind}    if _ccf_#{tag}.addr == 0:
          #{ind}        return -1
          #{ind}    var _cap_#{tag} = _caf_#{tag}.ptr()
          #{ind}    var _cbp_#{tag} = _cbf_#{tag}.ptr()
          #{ind}    var _ccp_#{tag} = _ccf_#{tag}.ptr()
          #{ind}    _dfm_cpu_cast_pair_to_f32[#{dt}](#{a_ptr}, _cap_#{tag}, #{m_var} * #{k_var}, #{b_ptr}, _cbp_#{tag}, #{k_var} * #{n_var}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx)
          #{ind}    var _ctaf_#{tag} = TileTensor(_cap_#{tag}, #{BufferPlan.to_mojo_row_major([m_dim, k_dim])})
          #{ind}    var _ctbf_#{tag} = TileTensor(_cbp_#{tag}, #{BufferPlan.to_mojo_row_major(b_dims)})
          #{ind}    var _ctcf_#{tag} = TileTensor(_ccp_#{tag}, #{BufferPlan.to_mojo_row_major([m_dim, n_dim])})
          #{ind}    #{f32_call}
          #{ind}    _dfm_cpu_cast_from_f32[#{dt}](_ccp_#{tag}, #{c_ptr}, #{m_var} * #{n_var}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx)
          #{ind}    _ = _caf_#{tag}^
          #{ind}    _ = _cbf_#{tag}^
          #{ind}    _ = _ccf_#{tag}^
          #{ind}elif CompilationTarget.has_neon() and not CompilationTarget.is_macos():
          #{ind}    comptime if CompilationTarget._has_feature["bf16"]():
          #{ind}        if #{m_var} >= 4:
          #{ind}            _dfm_cpu_bf16_mmla_matmul[#{tb_flag}](#{a_ptr}, #{b_ptr}, #{c_ptr}, #{m_var}, #{n_var}, #{k_var}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx)
          #{ind}        else:
          #{direct_mm_lines.(ind <> "            ")}
          #{ind}    else:
          #{direct_mm_lines.(ind <> "        ")}
          #{ind}else:
          #{direct_mm_lines.(ind <> "    ")}
          """
          |> String.trim_trailing()

        {:f, 16} ->
          f32_call = cpu_matmul_call(transpose_b?, "_ctcf_#{tag}", "_ctaf_#{tag}", "_ctbf_#{tag}")

          """
          #{ind}comptime if CompilationTarget.is_macos() and CompilationTarget.is_apple_silicon():
          #{ind}    var _caf_#{tag} = _DfmCpuBuf[Float32](#{m_var} * #{k_var}, False)
          #{ind}    if _caf_#{tag}.addr == 0:
          #{ind}        return -1
          #{ind}    var _cbf_#{tag} = _DfmCpuBuf[Float32](#{k_var} * #{n_var}, False)
          #{ind}    if _cbf_#{tag}.addr == 0:
          #{ind}        return -1
          #{ind}    var _ccf_#{tag} = _DfmCpuBuf[Float32](#{m_var} * #{n_var}, False)
          #{ind}    if _ccf_#{tag}.addr == 0:
          #{ind}        return -1
          #{ind}    var _cap_#{tag} = _caf_#{tag}.ptr()
          #{ind}    var _cbp_#{tag} = _cbf_#{tag}.ptr()
          #{ind}    var _ccp_#{tag} = _ccf_#{tag}.ptr()
          #{ind}    _dfm_cpu_cast_pair_to_f32[#{dt}](#{a_ptr}, _cap_#{tag}, #{m_var} * #{k_var}, #{b_ptr}, _cbp_#{tag}, #{k_var} * #{n_var}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx)
          #{ind}    var _ctaf_#{tag} = TileTensor(_cap_#{tag}, #{BufferPlan.to_mojo_row_major([m_dim, k_dim])})
          #{ind}    var _ctbf_#{tag} = TileTensor(_cbp_#{tag}, #{BufferPlan.to_mojo_row_major(b_dims)})
          #{ind}    var _ctcf_#{tag} = TileTensor(_ccp_#{tag}, #{BufferPlan.to_mojo_row_major([m_dim, n_dim])})
          #{ind}    #{f32_call}
          #{ind}    _dfm_cpu_cast_from_f32[#{dt}](_ccp_#{tag}, #{c_ptr}, #{m_var} * #{n_var}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx)
          #{ind}    _ = _caf_#{tag}^
          #{ind}    _ = _cbf_#{tag}^
          #{ind}    _ = _ccf_#{tag}^
          #{ind}else:
          #{direct_mm_lines.(ind <> "    ")}
          """
          |> String.trim_trailing()

        {:f, 32} ->
          direct_mm_lines.(ind)
      end
    end
  end

  defp emit_cpu_ker_repack(src_ptr, dst_ptr, ker_layout, target_layout, co_v, ci_v, r_v, s_v, ind) do
    src_off =
      case ker_layout do
        :oihw -> "((_co_i * #{ci_v} + _ci_i) * #{r_v} + _kr_i) * #{s_v} + _ks_i"
        :iohw -> "((_ci_i * #{co_v} + _co_i) * #{r_v} + _kr_i) * #{s_v} + _ks_i"
        :ohwi -> "((_co_i * #{r_v} + _kr_i) * #{s_v} + _ks_i) * #{ci_v} + _ci_i"
        :ihwo -> "((_ci_i * #{r_v} + _kr_i) * #{s_v} + _ks_i) * #{co_v} + _co_i"
        :hwio -> "((_kr_i * #{s_v} + _ks_i) * #{ci_v} + _ci_i) * #{co_v} + _co_i"
        :hwoi -> "((_kr_i * #{s_v} + _ks_i) * #{co_v} + _co_i) * #{ci_v} + _ci_i"
      end

    dst_off =
      case target_layout do
        :oihw -> "((_co_i * #{ci_v} + _ci_i) * #{r_v} + _kr_i) * #{s_v} + _ks_i"
        :ohwi -> "((_co_i * #{r_v} + _kr_i) * #{s_v} + _ks_i) * #{ci_v} + _ci_i"
        :hwio -> "((_kr_i * #{s_v} + _ks_i) * #{ci_v} + _ci_i) * #{co_v} + _co_i"
      end

    """
    #{ind}for _co_i in range(#{co_v}):
    #{ind}    for _ci_i in range(#{ci_v}):
    #{ind}        for _kr_i in range(#{r_v}):
    #{ind}            for _ks_i in range(#{s_v}):
    #{ind}                #{dst_ptr}[unsafe_offset=#{dst_off}] = #{src_ptr}[unsafe_offset=#{src_off}]
    """
    |> String.trim_trailing()
  end

  defp emit_cpu_nhwc_nchw_slice_par(
         tag,
         all_nodes,
         sc,
         src_ptr,
         dst_ptr,
         c_v,
         hw_v,
         to_nchw?,
         ind
       ) do
    {body, par_dim, min_chunk} =
      if to_nchw? do
        # Contiguous write along spatial p for each channel c in [rs, re)
        {
          """
          for _c in range(_rs, _re):
              var _db = _c * _thw_#{tag}
              for _p in range(_thw_#{tag}):
                  _tdst_#{tag}[unsafe_offset=_db + _p] = _tsrc_#{tag}[unsafe_offset=_p * _tc_#{tag} + _c]
          """
          |> String.trim_trailing(),
          "_tc_#{tag}",
          "2"
        }
      else
        # Contiguous write along channel c for each spatial position p in [rs, re)
        {
          """
          for _p in range(_rs, _re):
              var _dp = _p * _tc_#{tag}
              for _c in range(_tc_#{tag}):
                  _tdst_#{tag}[unsafe_offset=_dp + _c] = _tsrc_#{tag}[unsafe_offset=_c * _thw_#{tag} + _p]
          """
          |> String.trim_trailing(),
          "_thw_#{tag}",
          "16"
        }
      end

    emit_inline_par_dispatch(
      tag,
      all_nodes,
      [
        {"_tsrc_#{tag}", {:ptr, sc}},
        {"_tdst_#{tag}", {:ptr, sc}},
        {"_tc_#{tag}", :int},
        {"_thw_#{tag}", :int}
      ],
      body,
      par_dim,
      "max(#{min_chunk}, #{par_dim} // (_nw_#{tag} * 4))",
      "min(_dfm_nw, max(1, #{par_dim} // #{min_chunk}))",
      "#{par_dim} >= #{min_chunk} * 2 and _tc_#{tag} * _thw_#{tag} >= 16384",
      ind
    )
    |> then(fn par ->
      """
      #{ind}var _tsrc_#{tag} = #{src_ptr}
      #{ind}var _tdst_#{tag} = #{dst_ptr}
      #{ind}var _tc_#{tag} = #{c_v}
      #{ind}var _thw_#{tag} = #{hw_v}
      #{par}
      """
      |> String.trim_trailing()
    end)
  end

  defp emit_cpu_conv_depthwise_2d(st, info, all_nodes) do
    dt = Types.mojo_dtype(st.type)
    n_e = BufferPlan.to_mojo_int(info.n)
    c_e = BufferPlan.to_mojo_int(info.c)
    hin_e = BufferPlan.to_mojo_int(info.h_in)
    win_e = BufferPlan.to_mojo_int(info.w_in)
    r_e = BufferPlan.to_mojo_int(info.r)
    s_e = BufferPlan.to_mojo_int(info.s)
    oh_e = BufferPlan.to_mojo_int(info.oh)
    ow_e = BufferPlan.to_mojo_int(info.ow)

    ker_val = fn krs_expr ->
      off =
        if info.ker_rs_c?,
          do: "(#{krs_expr}) * _dwc_#{st.id} + _c",
          else: "_c * _dwrs_#{st.id} + (#{krs_expr})"

      Types.cast_expr("b_#{st.kernel}[unsafe_offset=#{off}]", st.type, {:f, 32})
    end

    if info.in_nchw? do
      inner_w =
        if info.sw == 1 and info.id_w == 1 do
          """
          var _iw0 = _ks * #{info.dw} - (#{info.pw})
          var _ow_lo = max(0, -_iw0)
          var _ow_hi = min(_dwow_#{st.id}, _dwwin_#{st.id} - _iw0)
          if _ow_lo < _ow_hi:
              var _w_f = #{ker_val.("_kr * _dws_#{st.id} + _ks")}
              var _w_v = SIMD[DType.float32, _VW](_w_f)
              var _in_row = _in_plane + _iy * _dwwin_#{st.id} + _iw0
              var _ox = _ow_lo
              while _ox + _VW <= _ow_hi:
                  var _iv = b_#{st.input}.unsafe_load[width=_VW](_in_row + _ox).cast[DType.float32]()
                  var _ov = _row_acc.unsafe_load[width=_VW](_ox)
                  _row_acc.unsafe_store[width=_VW](_ox, _ov + _iv * _w_v)
                  _ox += _VW
              while _ox < _ow_hi:
                  _row_acc[unsafe_offset=_ox] = _row_acc[unsafe_offset=_ox] + #{Types.cast_expr("b_#{st.input}[unsafe_offset=_in_row + _ox]", st.type, {:f, 32})} * _w_f
                  _ox += 1
          """
          |> String.trim_trailing()
        else
          w_cond =
            if info.id_w == 1 do
              """
              var _ix = _ox * #{info.sw} - (#{info.pw}) + _ks * #{info.dw}
              if _ix >= 0 and _ix < _dwwin_#{st.id}:
                  _row_acc[unsafe_offset=_ox] = _row_acc[unsafe_offset=_ox] + #{Types.cast_expr("b_#{st.input}[unsafe_offset=_in_row + _ix]", st.type, {:f, 32})} * _w_f
              """
              |> String.trim_trailing()
            else
              """
              var _pos_w = _ox * #{info.sw} - (#{info.pw}) + _ks * #{info.dw}
              if _pos_w >= 0 and (_pos_w % #{info.id_w}) == 0:
                  var _ix = _pos_w // #{info.id_w}
                  if _ix < _dwwin_#{st.id}:
                      _row_acc[unsafe_offset=_ox] = _row_acc[unsafe_offset=_ox] + #{Types.cast_expr("b_#{st.input}[unsafe_offset=_in_row + _ix]", st.type, {:f, 32})} * _w_f
              """
              |> String.trim_trailing()
            end

          """
          var _w_f = #{ker_val.("_kr * _dws_#{st.id} + _ks")}
          var _in_row = _in_plane + _iy * _dwwin_#{st.id}
          for _ox in range(_dwow_#{st.id}):
          #{indent_cpu_lines(w_cond, "    ")}
          """
          |> String.trim_trailing()
        end

      h_body =
        if info.id_h == 1 do
          """
          for _kr in range(_dwr_#{st.id}):
              var _iy = _oy * #{info.sh} - (#{info.ph}) + _kr * #{info.dh}
              if _iy >= 0 and _iy < _dwhin_#{st.id}:
                  for _ks in range(_dws_#{st.id}):
          #{indent_cpu_lines(inner_w, "            ")}
          """
          |> String.trim_trailing()
        else
          """
          for _kr in range(_dwr_#{st.id}):
              var _pos_h = _oy * #{info.sh} - (#{info.ph}) + _kr * #{info.dh}
              if _pos_h >= 0 and (_pos_h % #{info.id_h}) == 0:
                  var _iy = _pos_h // #{info.id_h}
                  if _iy < _dwhin_#{st.id}:
                      for _ks in range(_dws_#{st.id}):
          #{indent_cpu_lines(inner_w, "                ")}
          """
          |> String.trim_trailing()
        end

      par_body =
        """
        comptime _VW = simd_width_of[DType.float32]()
        var _acc_stk = stack_allocation[256, Float32]()
        var _acc_heap = _DfmCpuBuf[Float32]()
        var _row_acc = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(_acc_stk))
        if _dwow_#{st.id} > 256:
            _acc_heap = _DfmCpuBuf[Float32](_dwow_#{st.id}, False)
            if _acc_heap.addr == 0:
                _dwerr_p_#{st.id}[].store(Int64(1))
                return
            _row_acc = _acc_heap.ptr()
        for _nc in range(_rs, _re):
            var _c = _nc % _dwc_#{st.id}
            var _in_plane = _nc * _dwin_hw_#{st.id}
            var _out_plane = _nc * _dwout_hw_#{st.id}
            for _oy in range(_dwoh_#{st.id}):
                for _ox in range(_dwow_#{st.id}):
                    _row_acc[unsafe_offset=_ox] = Float32(0.0)
        #{indent_cpu_lines(h_body, "        ")}
                var _out_row = _out_plane + _oy * _dwow_#{st.id}
                var _ox = 0
                while _ox + _VW <= _dwow_#{st.id}:
                    b_#{st.out_node}.unsafe_store[width=_VW](_out_row + _ox, _row_acc.unsafe_load[width=_VW](_ox).cast[#{dt}]())
                    _ox += _VW
                while _ox < _dwow_#{st.id}:
                    b_#{st.out_node}[unsafe_offset=_out_row + _ox] = #{Types.cast_expr("_row_acc[unsafe_offset=_ox]", {:f, 32}, st.type)}
                    _ox += 1
        _ = _acc_heap^
        """
        |> String.trim_trailing()

      par_block =
        emit_inline_par_dispatch(
          "dw2d_#{st.id}",
          all_nodes,
          [
            {"_dwerr_p_#{st.id}", {:ptr, "Atomic[Int64]"}},
            {"_dwc_#{st.id}", :int},
            {"_dwhin_#{st.id}", :int},
            {"_dwwin_#{st.id}", :int},
            {"_dwr_#{st.id}", :int},
            {"_dws_#{st.id}", :int},
            {"_dwrs_#{st.id}", :int},
            {"_dwoh_#{st.id}", :int},
            {"_dwow_#{st.id}", :int},
            {"_dwin_hw_#{st.id}", :int},
            {"_dwout_hw_#{st.id}", :int}
          ],
          par_body,
          "_dwnc_#{st.id}",
          "max(1, _dwnc_#{st.id} // (_nw_dw2d_#{st.id} * 4))",
          "min(_dfm_nw, max(1, _dwnc_#{st.id}))",
          "_dwnc_#{st.id} >= 4 and _dwnc_#{st.id} * _dwout_hw_#{st.id} * _dwrs_#{st.id} >= 16384",
          "        "
        )

      """
          # stage #{st.id}: conv2d depthwise (parallel SIMD NCHW)
          var _dwn_#{st.id} = #{n_e}
          var _dwc_#{st.id} = #{c_e}
          var _dwhin_#{st.id} = #{hin_e}
          var _dwwin_#{st.id} = #{win_e}
          var _dwr_#{st.id} = #{r_e}
          var _dws_#{st.id} = #{s_e}
          var _dwrs_#{st.id} = _dwr_#{st.id} * _dws_#{st.id}
          var _dwoh_#{st.id} = #{oh_e}
          var _dwow_#{st.id} = #{ow_e}
          var _dwin_hw_#{st.id} = _dwhin_#{st.id} * _dwwin_#{st.id}
          var _dwout_hw_#{st.id} = _dwoh_#{st.id} * _dwow_#{st.id}
          var _dwnc_#{st.id} = _dwn_#{st.id} * _dwc_#{st.id}
          if _dwnc_#{st.id} > 0 and _dwout_hw_#{st.id} > 0:
              var _dwerr_#{st.id} = Atomic[Int64](0)
              var _dwerr_p_#{st.id} = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=Int(Pointer(to=_dwerr_#{st.id})))
      #{par_block}
              if _dwerr_#{st.id}.load() != 0:
                  return -1
      """
      |> String.trim_trailing()
    else
      # NHWC depthwise: parallel over N * OH * OW with FP32 accum across C
      w_loop =
        if info.id_w == 1 do
          """
          for _ks in range(_dws_#{st.id}):
              var _ix = _ox * #{info.sw} - (#{info.pw}) + _ks * #{info.dw}
              if _ix >= 0 and _ix < _dwwin_#{st.id}:
                  var _in_off = ((_n_i * _dwhin_#{st.id} + _iy) * _dwwin_#{st.id} + _ix) * _dwc_#{st.id}
                  var _krs = _kr * _dws_#{st.id} + _ks
                  for _c in range(_dwc_#{st.id}):
                      _c_acc[unsafe_offset=_c] = _c_acc[unsafe_offset=_c] + #{Types.cast_expr("b_#{st.input}[unsafe_offset=_in_off + _c]", st.type, {:f, 32})} * #{ker_val.("_krs")}
          """
          |> String.trim_trailing()
        else
          """
          for _ks in range(_dws_#{st.id}):
              var _pos_w = _ox * #{info.sw} - (#{info.pw}) + _ks * #{info.dw}
              if _pos_w >= 0 and (_pos_w % #{info.id_w}) == 0:
                  var _ix = _pos_w // #{info.id_w}
                  if _ix < _dwwin_#{st.id}:
                      var _in_off = ((_n_i * _dwhin_#{st.id} + _iy) * _dwwin_#{st.id} + _ix) * _dwc_#{st.id}
                      var _krs = _kr * _dws_#{st.id} + _ks
                      for _c in range(_dwc_#{st.id}):
                          _c_acc[unsafe_offset=_c] = _c_acc[unsafe_offset=_c] + #{Types.cast_expr("b_#{st.input}[unsafe_offset=_in_off + _c]", st.type, {:f, 32})} * #{ker_val.("_krs")}
          """
          |> String.trim_trailing()
        end

      h_body =
        if info.id_h == 1 do
          """
          for _kr in range(_dwr_#{st.id}):
              var _iy = _oy * #{info.sh} - (#{info.ph}) + _kr * #{info.dh}
              if _iy >= 0 and _iy < _dwhin_#{st.id}:
          #{indent_cpu_lines(w_loop, "        ")}
          """
          |> String.trim_trailing()
        else
          """
          for _kr in range(_dwr_#{st.id}):
              var _pos_h = _oy * #{info.sh} - (#{info.ph}) + _kr * #{info.dh}
              if _pos_h >= 0 and (_pos_h % #{info.id_h}) == 0:
                  var _iy = _pos_h // #{info.id_h}
                  if _iy < _dwhin_#{st.id}:
          #{indent_cpu_lines(w_loop, "            ")}
          """
          |> String.trim_trailing()
        end

      par_body =
        """
        var _acc_stk = stack_allocation[256, Float32]()
        var _acc_heap = _DfmCpuBuf[Float32]()
        var _c_acc = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(_acc_stk))
        if _dwc_#{st.id} > 256:
            _acc_heap = _DfmCpuBuf[Float32](_dwc_#{st.id}, False)
            if _acc_heap.addr == 0:
                _dwerr_p_#{st.id}[].store(Int64(1))
                return
            _c_acc = _acc_heap.ptr()
        for _nhw in range(_rs, _re):
            var _ox = _nhw % _dwow_#{st.id}
            var _t1 = _nhw // _dwow_#{st.id}
            var _oy = _t1 % _dwoh_#{st.id}
            var _n_i = _t1 // _dwoh_#{st.id}
            for _c in range(_dwc_#{st.id}):
                _c_acc[unsafe_offset=_c] = Float32(0.0)
        #{indent_cpu_lines(h_body, "    ")}
            var _out_off = _nhw * _dwc_#{st.id}
            for _c in range(_dwc_#{st.id}):
                b_#{st.out_node}[unsafe_offset=_out_off + _c] = #{Types.cast_expr("_c_acc[unsafe_offset=_c]", {:f, 32}, st.type)}
        _ = _acc_heap^
        """
        |> String.trim_trailing()

      par_block =
        emit_inline_par_dispatch(
          "dw2d_#{st.id}",
          all_nodes,
          [
            {"_dwerr_p_#{st.id}", {:ptr, "Atomic[Int64]"}},
            {"_dwc_#{st.id}", :int},
            {"_dwhin_#{st.id}", :int},
            {"_dwwin_#{st.id}", :int},
            {"_dwr_#{st.id}", :int},
            {"_dws_#{st.id}", :int},
            {"_dwrs_#{st.id}", :int},
            {"_dwoh_#{st.id}", :int},
            {"_dwow_#{st.id}", :int}
          ],
          par_body,
          "_dwnhw_#{st.id}",
          "max(8, _dwnhw_#{st.id} // (_nw_dw2d_#{st.id} * 8))",
          "min(_dfm_nw, max(1, _dwnhw_#{st.id} // 8))",
          "_dwnhw_#{st.id} >= 16 and _dwnhw_#{st.id} * _dwc_#{st.id} * _dwrs_#{st.id} >= 16384",
          "        "
        )

      """
          # stage #{st.id}: conv2d depthwise (parallel NHWC)
          var _dwn_#{st.id} = #{n_e}
          var _dwc_#{st.id} = #{c_e}
          var _dwhin_#{st.id} = #{hin_e}
          var _dwwin_#{st.id} = #{win_e}
          var _dwr_#{st.id} = #{r_e}
          var _dws_#{st.id} = #{s_e}
          var _dwrs_#{st.id} = _dwr_#{st.id} * _dws_#{st.id}
          var _dwoh_#{st.id} = #{oh_e}
          var _dwow_#{st.id} = #{ow_e}
          var _dwnhw_#{st.id} = _dwn_#{st.id} * _dwoh_#{st.id} * _dwow_#{st.id}
          if _dwnhw_#{st.id} > 0 and _dwc_#{st.id} > 0:
              var _dwerr_#{st.id} = Atomic[Int64](0)
              var _dwerr_p_#{st.id} = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=Int(Pointer(to=_dwerr_#{st.id})))
      #{par_block}
              if _dwerr_#{st.id}.load() != 0:
                  return -1
      """
      |> String.trim_trailing()
    end
  end

  defp emit_cpu_conv_depthwise_dw_2d(st, info, all_nodes) do
    n_e = BufferPlan.to_mojo_int(info.n_batch)
    c_e = BufferPlan.to_mojo_int(info.c)
    hin_e = BufferPlan.to_mojo_int(info.h_in)
    win_e = BufferPlan.to_mojo_int(info.w_in)
    hg_e = BufferPlan.to_mojo_int(info.h_g)
    wg_e = BufferPlan.to_mojo_int(info.w_g)
    r_e = BufferPlan.to_mojo_int(info.r)
    s_e = BufferPlan.to_mojo_int(info.s)

    out_off_expr =
      if info.out_hwoi?,
        do: "_krs * _dwdw_c_#{st.id} + _c",
        else: "_c * _dwdw_rs_#{st.id} + _krs"

    inner_dot =
      cond do
        not info.nhwc? and info.dw == 1 ->
          """
          var _in_row = (_n_i * _dwdw_c_#{st.id} + _c) * _dwdw_inhw_#{st.id} + _ih * _dwdw_win_#{st.id} + _base_w
          var _g_row = (_n_i * _dwdw_c_#{st.id} + _c) * _dwdw_ghw_#{st.id} + _gh * _dwdw_wg_#{st.id}
          var _gw = _gw_lo
          while _gw + _VW <= _gw_hi:
              var _xv = b_#{st.input}.unsafe_load[width=_VW](_in_row + _gw).cast[DType.float32]()
              var _gv = b_#{st.kernel}.unsafe_load[width=_VW](_g_row + _gw).cast[DType.float32]()
              _vacc = _vacc + _xv * _gv
              _gw += _VW
          while _gw < _gw_hi:
              _acc += #{Types.cast_expr("b_#{st.input}[unsafe_offset=_in_row + _gw]", st.type, {:f, 32})} * #{Types.cast_expr("b_#{st.kernel}[unsafe_offset=_g_row + _gw]", st.type, {:f, 32})}
              _gw += 1
          """
          |> String.trim_trailing()

        not info.nhwc? ->
          """
          var _in_row = (_n_i * _dwdw_c_#{st.id} + _c) * _dwdw_inhw_#{st.id} + _ih * _dwdw_win_#{st.id}
          var _g_row = (_n_i * _dwdw_c_#{st.id} + _c) * _dwdw_ghw_#{st.id} + _gh * _dwdw_wg_#{st.id}
          for _gw in range(_gw_lo, _gw_hi):
              var _iw = _base_w + _gw * #{info.dw}
              _acc += #{Types.cast_expr("b_#{st.input}[unsafe_offset=_in_row + _iw]", st.type, {:f, 32})} * #{Types.cast_expr("b_#{st.kernel}[unsafe_offset=_g_row + _gw]", st.type, {:f, 32})}
          """
          |> String.trim_trailing()

        true ->
          """
          var _in_row = (_n_i * _dwdw_hin_#{st.id} + _ih) * _dwdw_win_#{st.id} * _dwdw_c_#{st.id} + _c
          var _g_row = (_n_i * _dwdw_hg_#{st.id} + _gh) * _dwdw_wg_#{st.id} * _dwdw_c_#{st.id} + _c
          for _gw in range(_gw_lo, _gw_hi):
              var _iw = _base_w + _gw * #{info.dw}
              _acc += #{Types.cast_expr("b_#{st.input}[unsafe_offset=_in_row + _iw * _dwdw_c_#{st.id}]", st.type, {:f, 32})} * #{Types.cast_expr("b_#{st.kernel}[unsafe_offset=_g_row + _gw * _dwdw_c_#{st.id}]", st.type, {:f, 32})}
          """
          |> String.trim_trailing()
      end

    par_body =
      """
      comptime _VW = simd_width_of[DType.float32]()
      for _idx in range(_rs, _re):
          var _c = _idx // _dwdw_rs_#{st.id}
          var _krs = _idx % _dwdw_rs_#{st.id}
          var _kr = _krs // _dwdw_s_#{st.id}
          var _ks = _krs % _dwdw_s_#{st.id}
          var _base_h = _kr * #{info.sh} - (#{info.ph})
          var _base_w = _ks * #{info.sw} - (#{info.pw})
          var _gh_lo = 0
          if _base_h < 0:
              _gh_lo = (-_base_h + #{info.dh} - 1) // #{info.dh}
          var _gh_hi = _dwdw_hg_#{st.id}
          var _h_rem = _dwdw_hin_#{st.id} - _base_h
          if _h_rem <= 0:
              _gh_hi = 0
          else:
              var _h_cap = (_h_rem + #{info.dh} - 1) // #{info.dh}
              if _h_cap < _gh_hi:
                  _gh_hi = _h_cap
          var _gw_lo = 0
          if _base_w < 0:
              _gw_lo = (-_base_w + #{info.dw} - 1) // #{info.dw}
          var _gw_hi = _dwdw_wg_#{st.id}
          var _w_rem = _dwdw_win_#{st.id} - _base_w
          if _w_rem <= 0:
              _gw_hi = 0
          else:
              var _w_cap = (_w_rem + #{info.dw} - 1) // #{info.dw}
              if _w_cap < _gw_hi:
                  _gw_hi = _w_cap
          var _acc = Float32(0.0)
          var _vacc = SIMD[DType.float32, _VW](0.0)
          if _gh_hi > _gh_lo and _gw_hi > _gw_lo:
              for _n_i in range(_dwdw_n_#{st.id}):
                  for _gh in range(_gh_lo, _gh_hi):
                      var _ih = _base_h + _gh * #{info.dh}
      #{indent_cpu_lines(inner_dot, "                ")}
          _acc += _vacc.reduce_add()
          b_#{st.out_node}[unsafe_offset=#{out_off_expr}] = #{Types.cast_expr("_acc", {:f, 32}, st.type)}
      """
      |> String.trim_trailing()

    par_block =
      emit_inline_par_dispatch(
        "dwdw_#{st.id}",
        all_nodes,
        [
          {"_dwdw_n_#{st.id}", :int},
          {"_dwdw_c_#{st.id}", :int},
          {"_dwdw_hin_#{st.id}", :int},
          {"_dwdw_win_#{st.id}", :int},
          {"_dwdw_hg_#{st.id}", :int},
          {"_dwdw_wg_#{st.id}", :int},
          {"_dwdw_s_#{st.id}", :int},
          {"_dwdw_rs_#{st.id}", :int},
          {"_dwdw_inhw_#{st.id}", :int},
          {"_dwdw_ghw_#{st.id}", :int}
        ],
        par_body,
        "_dwdw_tot_#{st.id}",
        "max(1, _dwdw_tot_#{st.id} // (_nw_dwdw_#{st.id} * 4))",
        "min(_dfm_nw, max(1, _dwdw_tot_#{st.id}))",
        "_dwdw_tot_#{st.id} >= 8 and _dwdw_n_#{st.id} * _dwdw_ghw_#{st.id} >= 256",
        "        "
      )

    """
        # stage #{st.id}: conv2d depthwise dw (parallel SIMD)
        var _dwdw_n_#{st.id} = #{n_e}
        var _dwdw_c_#{st.id} = #{c_e}
        var _dwdw_hin_#{st.id} = #{hin_e}
        var _dwdw_win_#{st.id} = #{win_e}
        var _dwdw_hg_#{st.id} = #{hg_e}
        var _dwdw_wg_#{st.id} = #{wg_e}
        var _dwdw_r_#{st.id} = #{r_e}
        var _dwdw_s_#{st.id} = #{s_e}
        var _dwdw_rs_#{st.id} = _dwdw_r_#{st.id} * _dwdw_s_#{st.id}
        var _dwdw_inhw_#{st.id} = _dwdw_hin_#{st.id} * _dwdw_win_#{st.id}
        var _dwdw_ghw_#{st.id} = _dwdw_hg_#{st.id} * _dwdw_wg_#{st.id}
        var _dwdw_tot_#{st.id} = _dwdw_c_#{st.id} * _dwdw_rs_#{st.id}
        if _dwdw_tot_#{st.id} > 0:
    #{par_block}
    """
    |> String.trim_trailing()
  end

  defp emit_cpu_conv_dw_gemm(st, info, all_nodes, general_conv, standalone_gemm?) do
    sc = Types.mojo_scalar(st.type)
    dt = Types.mojo_dtype(st.type)
    bw = Types.byte_width(st.type)
    zero_sc = Types.format_literal(0, st.type)

    n_e = BufferPlan.to_mojo_int(info.n_batch)
    g_cnt = info.g_cnt
    ci_g_w = info.c_in_g_w
    ci_tot = info.c_in_total
    co_tot = info.c_out_total
    co_g = info.c_out_g
    hin_e = BufferPlan.to_mojo_int(info.h_in)
    win_e = BufferPlan.to_mojo_int(info.w_in)
    hg_e = BufferPlan.to_mojo_int(info.h_g)
    wg_e = BufferPlan.to_mojo_int(info.w_g)
    r_e = BufferPlan.to_mojo_int(info.r)
    s_e = BufferPlan.to_mojo_int(info.s)
    p_e = BufferPlan.to_mojo_int(info.p_hw)
    kcol_e = BufferPlan.to_mojo_int(info.k_col)

    x_ptr_var = if info.nhwc?, do: "_dwx_nchw_#{st.id}", else: "b_#{st.input}"
    g_ptr_var = if info.nhwc?, do: "_dwg_nchw_#{st.id}", else: "b_#{st.kernel}"
    out_oihw_var = if info.nhwc?, do: "_dwo_oihw_#{st.id}", else: "b_#{st.out_node}"

    im2col_block =
      if info.is_1x1_direct? do
        ""
      else
        gw_inner =
          if info.dw == 1 do
            """
            var _iw0 = _ks_i * #{info.sw} - (#{info.pw})
            var _gw_lo = max(0, -_iw0)
            var _gw_hi = min(_dwwg_#{st.id}, _dwwin_#{st.id} - _iw0)
            if _gw_lo > _dwwg_#{st.id}:
                _gw_lo = _dwwg_#{st.id}
            if _gw_hi < _gw_lo:
                _gw_hi = _gw_lo
            for _gw_i in range(0, _gw_lo):
                _dwcol_#{st.id}[unsafe_offset=_cdst + _gw_i] = #{zero_sc}
            var _src_base = _in_ch_base + _ih * _dwwin_#{st.id} + _iw0
            var _cnt_mid = _gw_hi - _gw_lo
            var _j = 0
            while _j + _VW_#{st.id} <= _cnt_mid:
                var _vv = _dwx_src_#{st.id}.unsafe_load[width=_VW_#{st.id}](_src_base + _gw_lo + _j)
                _dwcol_#{st.id}.unsafe_store[width=_VW_#{st.id}](_cdst + _gw_lo + _j, _vv)
                _j += _VW_#{st.id}
            while _j < _cnt_mid:
                _dwcol_#{st.id}[unsafe_offset=_cdst + _gw_lo + _j] = _dwx_src_#{st.id}[unsafe_offset=_src_base + _gw_lo + _j]
                _j += 1
            for _gw_i in range(_gw_hi, _dwwg_#{st.id}):
                _dwcol_#{st.id}[unsafe_offset=_cdst + _gw_i] = #{zero_sc}
            """
            |> String.trim_trailing()
          else
            """
            var _in_row = _in_ch_base + _ih * _dwwin_#{st.id}
            for _gw_i in range(_dwwg_#{st.id}):
                var _iw = _ks_i * #{info.sw} - (#{info.pw}) + _gw_i * #{info.dw}
                if _iw >= 0 and _iw < _dwwin_#{st.id}:
                    _dwcol_#{st.id}[unsafe_offset=_cdst + _gw_i] = _dwx_src_#{st.id}[unsafe_offset=_in_row + _iw]
                else:
                    _dwcol_#{st.id}[unsafe_offset=_cdst + _gw_i] = #{zero_sc}
            """
            |> String.trim_trailing()
          end

        im2col_par_body =
          """
          comptime _VW_#{st.id} = simd_width_of[#{dt}]()
          for _row in range(_rs, _re):
              var _ci_i = _row // _dwrs_#{st.id}
              var _krem = _row % _dwrs_#{st.id}
              var _kr_i = _krem // _dws_#{st.id}
              var _ks_i = _krem % _dws_#{st.id}
              var _in_ch_base = _bn_in_#{st.id} + _ci_i * _dwin_hw_#{st.id}
              var _col_row_base = _row * _dwp_#{st.id}
              for _gh_i in range(_dwhg_#{st.id}):
                  var _ih = _kr_i * #{info.sh} - (#{info.ph}) + _gh_i * #{info.dh}
                  var _cdst = _col_row_base + _gh_i * _dwwg_#{st.id}
                  if _ih < 0 or _ih >= _dwhin_#{st.id}:
                      for _gw_i in range(_dwwg_#{st.id}):
                          _dwcol_#{st.id}[unsafe_offset=_cdst + _gw_i] = #{zero_sc}
                  else:
          #{indent_cpu_lines(gw_inner, "            ")}
          """
          |> String.trim_trailing()

        emit_inline_par_dispatch(
          "dwic_#{st.id}",
          all_nodes,
          [
            {"_dwx_src_#{st.id}", {:ptr, sc}},
            {"_dwcol_#{st.id}", {:ptr, sc}},
            {"_bn_in_#{st.id}", :int},
            {"_dwrs_#{st.id}", :int},
            {"_dws_#{st.id}", :int},
            {"_dwin_hw_#{st.id}", :int},
            {"_dwp_#{st.id}", :int},
            {"_dwhg_#{st.id}", :int},
            {"_dwwg_#{st.id}", :int},
            {"_dwhin_#{st.id}", :int},
            {"_dwwin_#{st.id}", :int}
          ],
          im2col_par_body,
          "_dwrows_#{st.id}",
          "max(2, _dwrows_#{st.id} // (_nw_dwic_#{st.id} * 4))",
          "min(_dfm_nw, max(1, _dwrows_#{st.id} // 2))",
          "_dwrows_#{st.id} >= 8 and _dwrows_#{st.id} * _dwp_#{st.id} >= 16384",
          "            "
        )
      end

    mm_block =
      emit_cpu_conv_matmul_block(
        "dw_#{st.id}",
        st.type,
        true,
        "_dwg_ptr_#{st.id}",
        "_dwcol_g_#{st.id}",
        "_dwpart_g_#{st.id}",
        "_dwcog_#{st.id}",
        "_dwkcol_#{st.id}",
        "_dwp_#{st.id}",
        co_g,
        info.k_col,
        info.p_hw,
        "                ",
        standalone_gemm?
      )

    {nhwc_alloc, nhwc_per_batch, nhwc_post} =
      if info.nhwc? do
        post_perm =
          if info.out_hwoi? do
            emit_cpu_ker_repack(
              out_oihw_var,
              "b_#{st.out_node}",
              :oihw,
              :hwio,
              "#{co_tot}",
              "#{ci_g_w}",
              "_dwr_#{st.id}",
              "_dws_#{st.id}",
              "        "
            )
          else
            emit_cpu_ker_repack(
              out_oihw_var,
              "b_#{st.out_node}",
              :oihw,
              :ohwi,
              "#{co_tot}",
              "#{ci_g_w}",
              "_dwr_#{st.id}",
              "_dws_#{st.id}",
              "        "
            )
          end

        {
          """
                  var _dwx_buf_#{st.id} = _DfmCpuBuf[#{sc}](#{ci_tot} * _dwin_hw_#{st.id}, False)
                  if _dwx_buf_#{st.id}.addr == 0:
                      return -1
                  var _dwg_buf_#{st.id} = _DfmCpuBuf[#{sc}](#{co_tot} * _dwp_#{st.id}, False)
                  if _dwg_buf_#{st.id}.addr == 0:
                      return -1
                  var _dwo_buf_#{st.id} = _DfmCpuBuf[#{sc}](_dwelems_#{st.id}, False)
                  if _dwo_buf_#{st.id}.addr == 0:
                      return -1
                  var _dwx_nchw_#{st.id} = _dwx_buf_#{st.id}.ptr()
                  var _dwg_nchw_#{st.id} = _dwg_buf_#{st.id}.ptr()
                  var _dwo_oihw_#{st.id} = _dwo_buf_#{st.id}.ptr()
          """
          |> String.trim_trailing(),
          """
                      var _dwx_sl_in_#{st.id} = Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(b_#{st.input}) + _bn_#{st.id} * #{ci_tot} * _dwin_hw_#{st.id} * #{bw})
                      var _dwg_sl_in_#{st.id} = Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(b_#{st.kernel}) + _bn_#{st.id} * #{co_tot} * _dwp_#{st.id} * #{bw})
          """ <>
            emit_cpu_nhwc_nchw_slice_par(
              "dwxtr_#{st.id}",
              all_nodes,
              sc,
              "_dwx_sl_in_#{st.id}",
              "_dwx_nchw_#{st.id}",
              "#{ci_tot}",
              "_dwin_hw_#{st.id}",
              true,
              "            "
            ) <>
            "\n" <>
            emit_cpu_nhwc_nchw_slice_par(
              "dwgtr_#{st.id}",
              all_nodes,
              sc,
              "_dwg_sl_in_#{st.id}",
              "_dwg_nchw_#{st.id}",
              "#{co_tot}",
              "_dwp_#{st.id}",
              true,
              "            "
            ),
          post_perm
        }
      else
        {"", "", ""}
      end

    {col_alloc, col_ptr_setup} =
      if info.is_1x1_direct? do
        col_ptr_line =
          if info.nhwc? do
            "            var _dwcol_#{st.id} = #{x_ptr_var}"
          else
            "            var _dwcol_#{st.id} = Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(#{x_ptr_var}) + _bn_#{st.id} * #{ci_tot} * _dwp_#{st.id} * #{bw})"
          end

        {"", col_ptr_line}
      else
        bn_in_expr = if info.nhwc?, do: "0", else: "_bn_#{st.id} * #{ci_tot} * _dwin_hw_#{st.id}"

        {
          """
                  var _dwcol_buf_#{st.id} = _DfmCpuBuf[#{sc}](_dwrows_#{st.id} * _dwp_#{st.id}, False)
                  if _dwcol_buf_#{st.id}.addr == 0:
                      return -1
                  var _dwcol_#{st.id} = _dwcol_buf_#{st.id}.ptr()
          """
          |> String.trim_trailing(),
          "            var _bn_in_#{st.id} = #{bn_in_expr}\n" <> im2col_block
        }
      end

    g_ptr_off =
      if info.nhwc?,
        do: "_grp_#{st.id} * #{co_g} * _dwp_#{st.id} * #{bw}",
        else: "(_bn_#{st.id} * #{co_tot} + _grp_#{st.id} * #{co_g}) * _dwp_#{st.id} * #{bw}"

    """
        # stage #{st.id}: conv2d dw (parallel im2col + matmul[transpose_b=True] + FP32 batch accum)
        var _dwn_#{st.id} = #{n_e}
        var _dwhin_#{st.id} = #{hin_e}
        var _dwwin_#{st.id} = #{win_e}
        var _dwhg_#{st.id} = #{hg_e}
        var _dwwg_#{st.id} = #{wg_e}
        var _dwr_#{st.id} = #{r_e}
        var _dws_#{st.id} = #{s_e}
        var _dwrs_#{st.id} = _dwr_#{st.id} * _dws_#{st.id}
        var _dwin_hw_#{st.id} = _dwhin_#{st.id} * _dwwin_#{st.id}
        var _dwp_#{st.id} = #{p_e}
        var _dwkcol_#{st.id} = #{kcol_e}
        var _dwcog_#{st.id} = #{co_g}
        var _dwrows_#{st.id} = #{ci_tot} * _dwrs_#{st.id}
        var _dwelems_#{st.id} = #{co_tot} * _dwkcol_#{st.id}
        if _dwn_#{st.id} > 0 and _dwin_hw_#{st.id} > 0 and _dwp_#{st.id} > 0 and _dwelems_#{st.id} > 0 and (_dwrows_#{st.id} * _dwp_#{st.id} <= 8388608 or #{if info.is_1x1_direct?, do: "True", else: "False"}) and _dwn_#{st.id} * _dwelems_#{st.id} * _dwp_#{st.id} >= 32768:
            var _dwacc_buf_#{st.id} = _DfmCpuBuf[Float32](_dwelems_#{st.id}, True)
            if _dwacc_buf_#{st.id}.addr == 0:
                return -1
            var _dwacc_#{st.id} = _dwacc_buf_#{st.id}.ptr()
            var _dwpart_buf_#{st.id} = _DfmCpuBuf[#{sc}](_dwelems_#{st.id}, False)
            if _dwpart_buf_#{st.id}.addr == 0:
                return -1
            var _dwpart_#{st.id} = _dwpart_buf_#{st.id}.ptr()
    #{if nhwc_alloc != "", do: nhwc_alloc <> "\n", else: ""}#{if col_alloc != "", do: col_alloc <> "\n", else: ""}        var _dwx_src_#{st.id} = #{x_ptr_var}
            for _bn_#{st.id} in range(_dwn_#{st.id}):
    #{if nhwc_per_batch != "", do: nhwc_per_batch <> "\n", else: ""}#{col_ptr_setup}
                for _grp_#{st.id} in range(#{g_cnt}):
                    var _dwg_ptr_#{st.id} = Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(#{g_ptr_var}) + #{g_ptr_off})
                    var _dwcol_g_#{st.id} = Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(_dwcol_#{st.id}) + _grp_#{st.id} * _dwkcol_#{st.id} * _dwp_#{st.id} * #{bw})
                    var _dwpart_g_#{st.id} = Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(_dwpart_#{st.id}) + _grp_#{st.id} * #{co_g} * _dwkcol_#{st.id} * #{bw})
    #{mm_block}
                for _ai in range(_dwelems_#{st.id}):
                    _dwacc_#{st.id}[unsafe_offset=_ai] = _dwacc_#{st.id}[unsafe_offset=_ai] + #{Types.cast_expr("_dwpart_#{st.id}[unsafe_offset=_ai]", st.type, {:f, 32})}
            for _oi in range(_dwelems_#{st.id}):
                #{out_oihw_var}[unsafe_offset=_oi] = #{Types.cast_expr("_dwacc_#{st.id}[unsafe_offset=_oi]", {:f, 32}, st.type)}
    #{if nhwc_post != "", do: nhwc_post <> "\n", else: ""}        _ = _dwacc_buf_#{st.id}^
            _ = _dwpart_buf_#{st.id}^
    #{if info.nhwc?, do: "        _ = _dwx_buf_#{st.id}^\n        _ = _dwg_buf_#{st.id}^\n        _ = _dwo_buf_#{st.id}^\n", else: ""}#{if not info.is_1x1_direct?, do: "        _ = _dwcol_buf_#{st.id}^\n", else: ""}    else:
    #{indent_cpu_lines(general_conv, "    ")}
    """
    |> String.trim_trailing()
  end

  defp emit_cpu_conv_dx_col2im(st, info, all_nodes, general_conv, standalone_gemm?) do
    sc = Types.mojo_scalar(st.type)
    bw = Types.byte_width(st.type)
    n_e = BufferPlan.to_mojo_int(info.n)
    fg = info.fg
    ci_tot = info.c_in_total
    ci_g = info.c_in_g
    co_tot = info.c_out_total
    co_g = info.c_out_g
    hg_e = BufferPlan.to_mojo_int(info.h_g)
    wg_e = BufferPlan.to_mojo_int(info.w_g)
    r_e = BufferPlan.to_mojo_int(info.r)
    s_e = BufferPlan.to_mojo_int(info.s)
    oh_e = BufferPlan.to_mojo_int(info.oh)
    ow_e = BufferPlan.to_mojo_int(info.ow)
    in_hw = SymDim.mul(info.h_g, info.w_g)
    co_g_rs = SymDim.mul(co_g, SymDim.mul(info.r, info.s))

    x_ptr_var = if info.nhwc?, do: "_dxx_nchw_#{st.id}", else: "b_#{st.input}"
    y_ptr_var = if info.nhwc?, do: "_dxy_nchw_#{st.id}", else: "b_#{st.out_node}"
    k_ptr_var = if info.ker_layout == :ohwi, do: "b_#{st.kernel}", else: "_dxk_ohwi_#{st.id}"

    {k_alloc, k_prep} =
      if info.ker_layout == :ohwi do
        {"", ""}
      else
        {
          """
                  var _dxk_buf_#{st.id} = _DfmCpuBuf[#{sc}](#{co_tot} * #{ci_g} * _dxrs_#{st.id}, False)
                  if _dxk_buf_#{st.id}.addr == 0:
                      return -1
                  var _dxk_ohwi_#{st.id} = _dxk_buf_#{st.id}.ptr()
          """
          |> String.trim_trailing(),
          emit_cpu_ker_repack(
            "b_#{st.kernel}",
            "_dxk_ohwi_#{st.id}",
            info.ker_layout,
            :ohwi,
            "#{co_tot}",
            "#{ci_g}",
            "_dxr_#{st.id}",
            "_dxs_#{st.id}",
            "        "
          )
        }
      end

    {nhwc_alloc, nhwc_in_slice, nhwc_out_slice} =
      if info.nhwc? do
        {
          """
                  var _dxx_buf_#{st.id} = _DfmCpuBuf[#{sc}](#{ci_tot} * _dxin_hw_#{st.id}, False)
                  if _dxx_buf_#{st.id}.addr == 0:
                      return -1
                  var _dxy_buf_#{st.id} = _DfmCpuBuf[#{sc}](#{co_tot} * _dxout_hw_#{st.id}, False)
                  if _dxy_buf_#{st.id}.addr == 0:
                      return -1
                  var _dxx_nchw_#{st.id} = _dxx_buf_#{st.id}.ptr()
                  var _dxy_nchw_#{st.id} = _dxy_buf_#{st.id}.ptr()
          """
          |> String.trim_trailing(),
          """
                      var _dxx_sl_in_#{st.id} = Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(b_#{st.input}) + _bn_#{st.id} * #{ci_tot} * _dxin_hw_#{st.id} * #{bw})
          """ <>
            emit_cpu_nhwc_nchw_slice_par(
              "dxxtr_#{st.id}",
              all_nodes,
              sc,
              "_dxx_sl_in_#{st.id}",
              "_dxx_nchw_#{st.id}",
              "#{ci_tot}",
              "_dxin_hw_#{st.id}",
              true,
              "            "
            ),
          """
                      var _dxy_sl_out_#{st.id} = Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(b_#{st.out_node}) + _bn_#{st.id} * #{co_tot} * _dxout_hw_#{st.id} * #{bw})
          """ <>
            emit_cpu_nhwc_nchw_slice_par(
              "dxytr_#{st.id}",
              all_nodes,
              sc,
              "_dxy_nchw_#{st.id}",
              "_dxy_sl_out_#{st.id}",
              "#{co_tot}",
              "_dxout_hw_#{st.id}",
              false,
              "            "
            )
        }
      else
        {"", "", ""}
      end

    mm_block =
      emit_cpu_conv_matmul_block(
        "dx_#{st.id}",
        st.type,
        false,
        "_dxk_g_#{st.id}",
        "_dxx_g_#{st.id}",
        "_dxcol_g_#{st.id}",
        "_dxcogrs_#{st.id}",
        "_dxin_hw_#{st.id}",
        "_dxcig_#{st.id}",
        co_g_rs,
        in_hw,
        ci_g,
        "                ",
        standalone_gemm?
      )

    col2im_par_body =
      """
      for _coh in range(_rs, _re):
          var _co_i = _coh // _dxoh_#{st.id}
          var _oy = _coh % _dxoh_#{st.id}
          var _col_co_base = _co_i * _dxrs_#{st.id} * _dxin_hw_#{st.id}
          var _dst_row = _dx_out_bn_#{st.id} + (_co_i * _dxoh_#{st.id} + _oy) * _dxow_#{st.id}
          for _ox in range(_dxow_#{st.id}):
              var _acc = Float32(0.0)
              for _kr in range(_dxr_#{st.id}):
                  var _pos_h = _oy - (#{info.ph}) + _kr * #{info.dh}
                  if _pos_h >= 0 and (_pos_h % #{info.id_h}) == 0:
                      var _ih = _pos_h // #{info.id_h}
                      if _ih < _dxhg_#{st.id}:
                          var _row_base = _col_co_base + _ih * _dxwg_#{st.id}
                          var _kr_s = _kr * _dxs_#{st.id}
                          for _ks in range(_dxs_#{st.id}):
                              var _pos_w = _ox - (#{info.pw}) + _ks * #{info.dw}
                              if _pos_w >= 0 and (_pos_w % #{info.id_w}) == 0:
                                  var _iw = _pos_w // #{info.id_w}
                                  if _iw < _dxwg_#{st.id}:
                                      _acc += #{Types.cast_expr("_dxcol_#{st.id}[unsafe_offset=_row_base + (_kr_s + _ks) * _dxin_hw_#{st.id} + _iw]", st.type, {:f, 32})}
              _dxy_dst_#{st.id}[unsafe_offset=_dst_row + _ox] = #{Types.cast_expr("_acc", {:f, 32}, st.type)}
      """
      |> String.trim_trailing()

    col2im_par_block =
      emit_inline_par_dispatch(
        "dxc2_#{st.id}",
        all_nodes,
        [
          {"_dxcol_#{st.id}", {:ptr, sc}},
          {"_dxy_dst_#{st.id}", {:ptr, sc}},
          {"_dx_out_bn_#{st.id}", :int},
          {"_dxoh_#{st.id}", :int},
          {"_dxow_#{st.id}", :int},
          {"_dxr_#{st.id}", :int},
          {"_dxs_#{st.id}", :int},
          {"_dxrs_#{st.id}", :int},
          {"_dxhg_#{st.id}", :int},
          {"_dxwg_#{st.id}", :int},
          {"_dxin_hw_#{st.id}", :int}
        ],
        col2im_par_body,
        "_dxcoh_tot_#{st.id}",
        "max(4, _dxcoh_tot_#{st.id} // (_nw_dxc2_#{st.id} * 8))",
        "min(_dfm_nw, max(1, _dxcoh_tot_#{st.id} // 4))",
        "_dxcoh_tot_#{st.id} >= 16 and _dxcoh_tot_#{st.id} * _dxow_#{st.id} >= 4096",
        "            "
      )

    dxx_g_off =
      if info.nhwc?,
        do: "_grp_#{st.id} * #{ci_g} * _dxin_hw_#{st.id} * #{bw}",
        else: "(_bn_#{st.id} * #{ci_tot} + _grp_#{st.id} * #{ci_g}) * _dxin_hw_#{st.id} * #{bw}"

    dx_out_bn_expr = if info.nhwc?, do: "0", else: "_bn_#{st.id} * #{co_tot} * _dxout_hw_#{st.id}"

    """
        # stage #{st.id}: conv2d strided dx (matmul + parallel gather-col2im)
        var _dxn_#{st.id} = #{n_e}
        var _dxhg_#{st.id} = #{hg_e}
        var _dxwg_#{st.id} = #{wg_e}
        var _dxr_#{st.id} = #{r_e}
        var _dxs_#{st.id} = #{s_e}
        var _dxrs_#{st.id} = _dxr_#{st.id} * _dxs_#{st.id}
        var _dxoh_#{st.id} = #{oh_e}
        var _dxow_#{st.id} = #{ow_e}
        var _dxin_hw_#{st.id} = _dxhg_#{st.id} * _dxwg_#{st.id}
        var _dxout_hw_#{st.id} = _dxoh_#{st.id} * _dxow_#{st.id}
        var _dxcig_#{st.id} = #{ci_g}
        var _dxcogrs_#{st.id} = #{co_g} * _dxrs_#{st.id}
        var _dxcol_elems_#{st.id} = #{co_tot} * _dxrs_#{st.id} * _dxin_hw_#{st.id}
        var _dxcoh_tot_#{st.id} = #{co_tot} * _dxoh_#{st.id}
        if _dxn_#{st.id} > 0 and _dxin_hw_#{st.id} > 0 and _dxout_hw_#{st.id} > 0 and _dxcol_elems_#{st.id} <= 8388608 and _dxn_#{st.id} * _dxcol_elems_#{st.id} * #{ci_g} >= 32768:
            var _dxcol_buf_#{st.id} = _DfmCpuBuf[#{sc}](_dxcol_elems_#{st.id}, False)
            if _dxcol_buf_#{st.id}.addr == 0:
                return -1
            var _dxcol_#{st.id} = _dxcol_buf_#{st.id}.ptr()
    #{if k_alloc != "", do: k_alloc <> "\n", else: ""}#{if nhwc_alloc != "", do: nhwc_alloc <> "\n", else: ""}#{if k_prep != "", do: k_prep <> "\n", else: ""}        var _dxy_dst_#{st.id} = #{y_ptr_var}
            for _bn_#{st.id} in range(_dxn_#{st.id}):
    #{if nhwc_in_slice != "", do: nhwc_in_slice <> "\n", else: ""}            for _grp_#{st.id} in range(#{fg}):
                    var _dxk_g_#{st.id} = Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(#{k_ptr_var}) + _grp_#{st.id} * _dxcogrs_#{st.id} * #{ci_g} * #{bw})
                    var _dxx_g_#{st.id} = Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(#{x_ptr_var}) + #{dxx_g_off})
                    var _dxcol_g_#{st.id} = Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(_dxcol_#{st.id}) + _grp_#{st.id} * _dxcogrs_#{st.id} * _dxin_hw_#{st.id} * #{bw})
    #{mm_block}
                var _dx_out_bn_#{st.id} = #{dx_out_bn_expr}
    #{col2im_par_block}
    #{if nhwc_out_slice != "", do: nhwc_out_slice <> "\n", else: ""}        _ = _dxcol_buf_#{st.id}^
    #{if info.ker_layout != :ohwi, do: "        _ = _dxk_buf_#{st.id}^\n", else: ""}#{if info.nhwc?, do: "        _ = _dxx_buf_#{st.id}^\n        _ = _dxy_buf_#{st.id}^\n", else: ""}    else:
    #{indent_cpu_lines(general_conv, "    ")}
    """
    |> String.trim_trailing()
  end

  defp emit_cpu_conv_im2col_matmul(st, info, all_nodes, general_conv, standalone_gemm?) do
    sc = Types.mojo_scalar(st.type)
    dt = Types.mojo_dtype(st.type)
    bw = Types.byte_width(st.type)
    zero_sc = Types.format_literal(0, st.type)

    fg = info.fg
    k_dim_g = SymDim.mul(info.c_in_g, SymDim.mul(info.r, info.s))
    p_dim = SymDim.mul(info.oh, info.ow)

    n_e = BufferPlan.to_mojo_int(info.n)
    ci_e = BufferPlan.to_mojo_int(info.c_in_total)
    cig_e = BufferPlan.to_mojo_int(info.c_in_g)
    co_e = BufferPlan.to_mojo_int(info.c_out_total)
    cog_e = BufferPlan.to_mojo_int(info.c_out_g)
    hin_e = BufferPlan.to_mojo_int(info.h_in)
    win_e = BufferPlan.to_mojo_int(info.w_in)
    kh_e = BufferPlan.to_mojo_int(info.r)
    kw_e = BufferPlan.to_mojo_int(info.s)
    oh_e = BufferPlan.to_mojo_int(info.oh)
    ow_e = BufferPlan.to_mojo_int(info.ow)
    kd_e = BufferPlan.to_mojo_int(k_dim_g)
    p_e = BufferPlan.to_mojo_int(p_dim)

    x_ptr_var = if info.nhwc?, do: "_cx_nchw_#{st.id}", else: "b_#{st.input}"
    y_ptr_var = if info.nhwc?, do: "_cy_nchw_#{st.id}", else: "b_#{st.out_node}"
    k_ptr_var = if info.ker_layout == :oihw, do: "b_#{st.kernel}", else: "_ck_oihw_#{st.id}"

    {k_alloc, k_prep} =
      if info.ker_layout == :oihw do
        {"", ""}
      else
        {
          """
                  var _ck_buf_#{st.id} = _DfmCpuBuf[#{sc}](_co_#{st.id} * _kd_#{st.id}, False)
                  if _ck_buf_#{st.id}.addr == 0:
                      return -1
                  var _ck_oihw_#{st.id} = _ck_buf_#{st.id}.ptr()
          """
          |> String.trim_trailing(),
          emit_cpu_ker_repack(
            "b_#{st.kernel}",
            "_ck_oihw_#{st.id}",
            info.ker_layout,
            :oihw,
            "_co_#{st.id}",
            "_cig_#{st.id}",
            "_kh_#{st.id}",
            "_kw_#{st.id}",
            "        "
          )
        }
      end

    {nhwc_alloc, nhwc_in_slice, nhwc_out_slice} =
      if info.nhwc? do
        {
          """
                  var _cx_buf_#{st.id} = _DfmCpuBuf[#{sc}](_ci_#{st.id} * _in_hw_#{st.id}, False)
                  if _cx_buf_#{st.id}.addr == 0:
                      return -1
                  var _cy_buf_#{st.id} = _DfmCpuBuf[#{sc}](_co_#{st.id} * _p_#{st.id}, False)
                  if _cy_buf_#{st.id}.addr == 0:
                      return -1
                  var _cx_nchw_#{st.id} = _cx_buf_#{st.id}.ptr()
                  var _cy_nchw_#{st.id} = _cy_buf_#{st.id}.ptr()
          """
          |> String.trim_trailing(),
          """
                      var _cx_sl_in_#{st.id} = Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(b_#{st.input}) + _bn_#{st.id} * _in_chw_#{st.id} * #{bw})
          """ <>
            emit_cpu_nhwc_nchw_slice_par(
              "cxtr_#{st.id}",
              all_nodes,
              sc,
              "_cx_sl_in_#{st.id}",
              "_cx_nchw_#{st.id}",
              "_ci_#{st.id}",
              "_in_hw_#{st.id}",
              true,
              "            "
            ),
          """
                      var _cy_sl_out_#{st.id} = Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(b_#{st.out_node}) + _bn_#{st.id} * _out_cp_#{st.id} * #{bw})
          """ <>
            emit_cpu_nhwc_nchw_slice_par(
              "cytr_#{st.id}",
              all_nodes,
              sc,
              "_cy_nchw_#{st.id}",
              "_cy_sl_out_#{st.id}",
              "_co_#{st.id}",
              "_p_#{st.id}",
              false,
              "            "
            )
        }
      else
        {"", "", ""}
      end

    mm_block =
      emit_cpu_conv_matmul_block(
        "#{st.id}",
        st.type,
        false,
        "_ck_g_#{st.id}",
        "_col_g_#{st.id}",
        "_out_bg_#{st.id}",
        "_cog_#{st.id}",
        "_p_#{st.id}",
        "_kd_#{st.id}",
        info.c_out_g,
        p_dim,
        k_dim_g,
        "                ",
        standalone_gemm?
      )

    {col_alloc, col_per_batch} =
      if info.is_1x1_direct? do
        col_line =
          if info.nhwc?,
            do: "            var _col_#{st.id} = #{x_ptr_var}",
            else:
              "            var _col_#{st.id} = Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(#{x_ptr_var}) + _bn_#{st.id} * _in_chw_#{st.id} * #{bw})"

        {"", col_line}
      else
        im2col_ow_body =
          if info.sw == 1 do
            """
                        var _iw0 = _kw_i * #{info.dw} - (#{info.pw})
                        var _ow_lo = max(0, -_iw0)
                        var _ow_hi = min(_ow_#{st.id}, _win_#{st.id} - _iw0)
                        if _ow_lo > _ow_#{st.id}:
                            _ow_lo = _ow_#{st.id}
                        if _ow_hi < _ow_lo:
                            _ow_hi = _ow_lo
                        for _ow_i in range(0, _ow_lo):
                            _col_#{st.id}[unsafe_offset=_cdst + _ow_i] = #{zero_sc}
                        var _src_base = _in_ch_base + _ih * _win_#{st.id} + _iw0
                        var _cnt_mid = _ow_hi - _ow_lo
                        var _j = 0
                        while _j + _VW_#{st.id} <= _cnt_mid:
                            var _vv = _cx_src_#{st.id}.unsafe_load[width=_VW_#{st.id}](_src_base + _ow_lo + _j)
                            _col_#{st.id}.unsafe_store[width=_VW_#{st.id}](_cdst + _ow_lo + _j, _vv)
                            _j += _VW_#{st.id}
                        while _j < _cnt_mid:
                            _col_#{st.id}[unsafe_offset=_cdst + _ow_lo + _j] = _cx_src_#{st.id}[unsafe_offset=_src_base + _ow_lo + _j]
                            _j += 1
                        for _ow_i in range(_ow_hi, _ow_#{st.id}):
                            _col_#{st.id}[unsafe_offset=_cdst + _ow_i] = #{zero_sc}
            """
            |> String.trim_trailing()
          else
            """
                        var _in_row = _in_ch_base + _ih * _win_#{st.id}
                        for _ow_i in range(_ow_#{st.id}):
                            var _iw = _ow_i * #{info.sw} - (#{info.pw}) + _kw_i * #{info.dw}
                            if _iw >= 0 and _iw < _win_#{st.id}:
                                _col_#{st.id}[unsafe_offset=_cdst + _ow_i] = _cx_src_#{st.id}[unsafe_offset=_in_row + _iw]
                            else:
                                _col_#{st.id}[unsafe_offset=_cdst + _ow_i] = #{zero_sc}
            """
            |> String.trim_trailing()
          end

        im2col_par_body =
          """
          comptime _VW_#{st.id} = simd_width_of[#{dt}]()
          for _kr in range(_rs, _re):
              var _ci_i = _kr // _khw_#{st.id}
              var _krem = _kr % _khw_#{st.id}
              var _kh_i = _krem // _kw_#{st.id}
              var _kw_i = _krem % _kw_#{st.id}
              var _in_ch_base = _bn_in_#{st.id} + _ci_i * _in_hw_#{st.id}
              var _col_row_base = _kr * _p_#{st.id}
              for _oh_i in range(_oh_#{st.id}):
                  var _ih = _oh_i * #{info.sh} - (#{info.ph}) + _kh_i * #{info.dh}
                  var _cdst = _col_row_base + _oh_i * _ow_#{st.id}
                  if _ih < 0 or _ih >= _hin_#{st.id}:
                      for _ow_i in range(_ow_#{st.id}):
                          _col_#{st.id}[unsafe_offset=_cdst + _ow_i] = #{zero_sc}
                  else:
          #{im2col_ow_body}
          """
          |> String.trim_trailing()

        im2col_par_block =
          emit_inline_par_dispatch(
            "im2c_#{st.id}",
            all_nodes,
            [
              {"_cx_src_#{st.id}", {:ptr, sc}},
              {"_col_#{st.id}", {:ptr, sc}},
              {"_bn_in_#{st.id}", :int},
              {"_khw_#{st.id}", :int},
              {"_kw_#{st.id}", :int},
              {"_in_hw_#{st.id}", :int},
              {"_p_#{st.id}", :int},
              {"_oh_#{st.id}", :int},
              {"_ow_#{st.id}", :int},
              {"_hin_#{st.id}", :int},
              {"_win_#{st.id}", :int}
            ],
            im2col_par_body,
            "_kdtot_#{st.id}",
            "max(2, _kdtot_#{st.id} // (_nw_im2c_#{st.id} * 4))",
            "min(_dfm_nw, max(1, _kdtot_#{st.id} // 2))",
            "_kdtot_#{st.id} >= 8 and _kdtot_#{st.id} * _p_#{st.id} >= 16384",
            "            "
          )

        bn_in_expr = if info.nhwc?, do: "0", else: "_bn_#{st.id} * _in_chw_#{st.id}"

        {
          """
                  var _col_buf_#{st.id} = _DfmCpuBuf[#{sc}](_kdtot_#{st.id} * _p_#{st.id}, False)
                  if _col_buf_#{st.id}.addr == 0:
                      return -1
                  var _col_#{st.id} = _col_buf_#{st.id}.ptr()
          """
          |> String.trim_trailing(),
          "            var _bn_in_#{st.id} = #{bn_in_expr}\n" <> im2col_par_block
        }
      end

    out_bg_off =
      if info.nhwc?,
        do: "_grp_#{st.id} * _cog_#{st.id} * _p_#{st.id} * #{bw}",
        else:
          "(_bn_#{st.id} * _out_cp_#{st.id} + _grp_#{st.id} * _cog_#{st.id} * _p_#{st.id}) * #{bw}"

    """
        # stage #{st.id}: conv2d (parallel im2col + matmul with general fallback)
        var _n_#{st.id} = #{n_e}
        var _ci_#{st.id} = #{ci_e}
        var _cig_#{st.id} = #{cig_e}
        var _co_#{st.id} = #{co_e}
        var _cog_#{st.id} = #{cog_e}
        var _hin_#{st.id} = #{hin_e}
        var _win_#{st.id} = #{win_e}
        var _kh_#{st.id} = #{kh_e}
        var _kw_#{st.id} = #{kw_e}
        var _oh_#{st.id} = #{oh_e}
        var _ow_#{st.id} = #{ow_e}
        var _kd_#{st.id} = #{kd_e}
        var _kdtot_#{st.id} = _ci_#{st.id} * _kh_#{st.id} * _kw_#{st.id}
        var _in_hw_#{st.id} = _hin_#{st.id} * _win_#{st.id}
        var _p_#{st.id} = #{p_e}
        if _n_#{st.id} > 0 and _in_hw_#{st.id} > 0 and _co_#{st.id} > 0 and _p_#{st.id} > 0 and _kd_#{st.id} > 0 and (_kdtot_#{st.id} * _p_#{st.id} <= 8388608 or #{if info.is_1x1_direct?, do: "True", else: "False"}) and _co_#{st.id} * _kd_#{st.id} * _p_#{st.id} >= 32768:
            var _khw_#{st.id} = _kh_#{st.id} * _kw_#{st.id}
            var _in_chw_#{st.id} = _ci_#{st.id} * _in_hw_#{st.id}
            var _out_cp_#{st.id} = _co_#{st.id} * _p_#{st.id}
    #{if k_alloc != "", do: k_alloc <> "\n", else: ""}#{if nhwc_alloc != "", do: nhwc_alloc <> "\n", else: ""}#{if col_alloc != "", do: col_alloc <> "\n", else: ""}#{if k_prep != "", do: k_prep <> "\n", else: ""}        var _cx_src_#{st.id} = #{x_ptr_var}
            for _bn_#{st.id} in range(_n_#{st.id}):
    #{if nhwc_in_slice != "", do: nhwc_in_slice <> "\n", else: ""}#{col_per_batch}
                for _grp_#{st.id} in range(#{fg}):
                    var _ck_g_#{st.id} = Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(#{k_ptr_var}) + _grp_#{st.id} * _cog_#{st.id} * _kd_#{st.id} * #{bw})
                    var _col_g_#{st.id} = Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(_col_#{st.id}) + _grp_#{st.id} * _kd_#{st.id} * _p_#{st.id} * #{bw})
                    var _out_bg_#{st.id} = Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(#{y_ptr_var}) + #{out_bg_off})
    #{mm_block}
    #{if nhwc_out_slice != "", do: nhwc_out_slice <> "\n", else: ""}#{if info.ker_layout != :oihw, do: "        _ = _ck_buf_#{st.id}^\n", else: ""}#{if info.nhwc?, do: "        _ = _cx_buf_#{st.id}^\n        _ = _cy_buf_#{st.id}^\n", else: ""}#{if not info.is_1x1_direct?, do: "        _ = _col_buf_#{st.id}^\n", else: ""}    else:
    #{indent_cpu_lines(general_conv, "    ")}
    """
    |> String.trim_trailing()
  end
end
