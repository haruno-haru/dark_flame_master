defmodule DarkFlameMaster.Metal4Plan.Encode.GemmQuant do
  @moduledoc false

  import Bitwise
  import DarkFlameMaster.Metal4Plan.ABI
  import DarkFlameMaster.Metal4Plan.Liveness, only: [resolve_buf: 3]

  def encode_op({:qmm, s}, ctx) do
    m = eval_dim(s.m, ctx.dims)
    n = eval_dim(s.n, ctx.dims)
    k = eval_dim(s.k, ctx.dims)

    if m <= 0 or n <= 0 do
      []
    else
      k_align = if s.bits == 8, do: 16, else: 32

      if k < 0 or (k > 0 and (rem(k, s.group_size) != 0 or rem(k, k_align) != 0)) do
        throw(:metal4_encode_unsupported)
      end

      has_res? = s.res_id != nil
      x_arg = resolve_buf(s.x_id, arg_read(), ctx)
      res_arg = if(has_res?, do: resolve_buf(s.res_id, arg_read(), ctx), else: null_arg())
      out_arg = resolve_buf(s.out_id, if(has_res?, do: arg_rw(), else: arg_write()), ctx)

      x_aligned8? = rem(arg_offset(x_arg), 8) == 0

      case Map.get(ctx.qmm_splitk, s.out_id, {1, 0}) do
        {sk, part_len} when sk >= 2 and part_len > 0 ->
          {part_off, _cap} = Map.fetch!(ctx.scratch, {:qmm_splitk_tmp, s.out_id})
          part_w = make_arg(space_scratch(), arg_write(), 0, part_off, part_len)
          part_r = make_arg(space_scratch(), arg_read(), 0, part_off, part_len)

          part_kid =
            case s.type do
              {:bf, 16} -> k_qmm_w4_nax_staged64_part_bf16()
              {:f, 16} -> k_qmm_w4_nax_staged64_part_f16()
            end

          {red_kid, red_inpl} = select_splitk_reduce_kernel(s.type)

          part_args = [
            x_arg,
            resolve_buf(s.w_id, arg_read(), ctx),
            resolve_buf(s.s_id, arg_read(), ctx),
            resolve_buf(s.b_id, arg_read(), ctx),
            part_w
          ]

          part_params =
            <<u32!(m)::unsigned-little-32, u32!(n)::unsigned-little-32,
              u32!(k)::unsigned-little-32, 64::unsigned-little-32, 1::unsigned-little-32,
              0::unsigned-little-32, u32!(sk)::unsigned-little-32, 0::unsigned-little-32>>

          part_cmd =
            pack_cmd(
              part_kid,
              no_inplace(),
              no_alias(),
              no_alias(),
              0,
              {ceil_div(n, 64), ceil_div(m, 64), sk},
              {32, 4, 1},
              part_args,
              part_params
            )

          red_cmd =
            pack_splitk_reduce_cmd(
              red_kid,
              red_inpl,
              m,
              n,
              sk,
              has_res?,
              part_r,
              res_arg,
              out_arg
            )

          [part_cmd, red_cmd]

        _ ->
          staged_aligned8? =
            x_aligned8? and rem(arg_offset(out_arg), 8) == 0 and
              (not has_res? or rem(arg_offset(res_arg), 8) == 0)

          {kid, kid_inpl, grid, tg} =
            select_qmm_kernel(
              s.type,
              s.bits,
              m,
              n,
              k,
              s.group_size,
              s.has_bias?,
              has_res?,
              x_aligned8?,
              staged_aligned8?,
              ctx.staged_w4_ok?
            )

          if m > 8 or
               kid in [
                 k_qmm_w4_nax_32x64_bf16(),
                 k_qmm_w4_nax_32x64_f16(),
                 k_qmm_w3_nax_bf16(),
                 k_qmm_w3_nax_f16(),
                 k_qmm_w6_nax_bf16(),
                 k_qmm_w6_nax_f16()
               ] do
            _ = i32_nonneg!(m)
            _ = i32_nonneg!(n)
            _ = i32_nonneg!(k)
          end

          args = [
            x_arg,
            resolve_buf(s.w_id, arg_read(), ctx),
            resolve_buf(s.s_id, arg_read(), ctx),
            if(s.b_id, do: resolve_buf(s.b_id, arg_read(), ctx), else: null_arg()),
            res_arg,
            out_arg
          ]

          params =
            <<u32!(m)::unsigned-little-32, u32!(n)::unsigned-little-32,
              u32!(k)::unsigned-little-32, u32!(s.group_size)::unsigned-little-32,
              bool_u32(s.has_bias?)::unsigned-little-32, bool_u32(has_res?)::unsigned-little-32,
              0::unsigned-little-32, 0::unsigned-little-32>>

          if has_res? do
            [
              pack_cmd(
                kid,
                kid_inpl,
                4,
                5,
                flag_null_alias_a_on_inpl(),
                grid,
                tg,
                args,
                params
              )
            ]
          else
            [pack_cmd(kid, no_inplace(), no_alias(), no_alias(), 0, grid, tg, args, params)]
          end
      end
    end
  end

  def encode_op({:qmm_fused, s}, ctx) do
    n = eval_dim(s.n, ctx.dims)
    k = eval_dim(s.k, ctx.dims)
    w_rows = eval_dim(s.w_rows, ctx.dims)

    if n <= 0 or k <= 0 do
      []
    else
      x_arg = resolve_buf(s.x_id, arg_read(), ctx)
      has_gamma? = s.gamma_id != nil
      gamma_arg = if(has_gamma?, do: resolve_buf(s.gamma_id, arg_read(), ctx), else: null_arg())

      if rem(arg_offset(x_arg), 8) != 0 or (has_gamma? and rem(arg_offset(gamma_arg), 8) != 0) do
        throw(:metal4_encode_unsupported)
      end

      {kid, rpt} =
        case {s.mode, s.type} do
          {:rms, {:bf, 16}} -> {k_qmm_w4_gemv_g64_rms_bf16(), 2}
          {:rms, {:f, 16}} -> {k_qmm_w4_gemv_g64_rms_f16(), 2}
          {:swiglu, {:bf, 16}} -> {k_qmm_w4_gemv_g64_swiglu_bf16(), 1}
          {:swiglu, {:f, 16}} -> {k_qmm_w4_gemv_g64_swiglu_f16(), 1}
          {:rms_swiglu, {:bf, 16}} -> {k_qmm_w4_gemv_g64_rms_swiglu_bf16(), 1}
          {:rms_swiglu, {:f, 16}} -> {k_qmm_w4_gemv_g64_rms_swiglu_f16(), 1}
        end

      args = [
        x_arg,
        gamma_arg,
        resolve_buf(s.w_id, arg_read(), ctx),
        resolve_buf(s.s_id, arg_read(), ctx),
        if(s.b_id, do: resolve_buf(s.b_id, arg_read(), ctx), else: null_arg()),
        resolve_buf(s.out_id, arg_write(), ctx)
      ]

      flags =
        bit(s.silu_on_up?, 0) |||
          bit(has_gamma?, 1) |||
          bit(s.cast_before_gamma?, 2) |||
          bit(s.round_shift?, 3)

      {eps_u32, denom_u32, gshift_u32} =
        if s.mode == :swiglu do
          {0, 0, 0}
        else
          {f32_bits(s.eps), f32_bits(s.denom), f32_bits(s.gamma_shift)}
        end

      params =
        <<u32!(n)::unsigned-little-32, u32!(k)::unsigned-little-32,
          u32!(w_rows)::unsigned-little-32, bool_u32(s.has_bias?)::unsigned-little-32,
          u32!(s.gate_off)::unsigned-little-32, u32!(s.up_off)::unsigned-little-32,
          u32!(flags)::unsigned-little-32, eps_u32::unsigned-little-32,
          denom_u32::unsigned-little-32, gshift_u32::unsigned-little-32, 0::unsigned-little-32,
          0::unsigned-little-32>>

      gx = ceil_div(n, rpt)

      [
        pack_cmd(
          kid,
          no_inplace(),
          no_alias(),
          no_alias(),
          0,
          {gx, 1, 1},
          {128, 1, 1},
          args,
          params
        )
      ]
    end
  end

  def encode_op({:qmm_swiglu_aux, s}, ctx) do
    n_main = eval_dim(s.n_main, ctx.dims)
    n_aux = eval_dim(s.n_aux, ctx.dims)
    k = eval_dim(s.k, ctx.dims)
    w_rows = eval_dim(s.w_rows, ctx.dims)

    if n_main <= 0 or n_aux <= 0 or k <= 0 do
      []
    else
      x_arg = resolve_buf(s.x_id, arg_read(), ctx)
      wm_arg = resolve_buf(s.w_main_id, arg_read(), ctx)
      wa_arg = resolve_buf(s.w_aux_id, arg_read(), ctx)

      if rem(arg_offset(x_arg), 8) != 0 or rem(arg_offset(wm_arg), 16) != 0 or
           rem(arg_offset(wa_arg), 16) != 0 do
        throw(:metal4_encode_unsupported)
      end

      kid =
        case s.type do
          {:bf, 16} -> k_qmm_w4_gemv_g64_swiglu_aux_bf16()
          {:f, 16} -> k_qmm_w4_gemv_g64_swiglu_aux_f16()
        end

      args = [
        x_arg,
        wm_arg,
        resolve_buf(s.s_main_id, arg_read(), ctx),
        if(s.b_main_id, do: resolve_buf(s.b_main_id, arg_read(), ctx), else: null_arg()),
        wa_arg,
        resolve_buf(s.s_aux_id, arg_read(), ctx),
        if(s.b_aux_id, do: resolve_buf(s.b_aux_id, arg_read(), ctx), else: null_arg()),
        resolve_buf(s.out_id, arg_write(), ctx),
        resolve_buf(s.aux_out_id, arg_write(), ctx)
      ]

      flags =
        bit(s.silu_on_up?, 0) |||
          bit(s.main_has_bias?, 1) |||
          bit(s.aux_has_bias?, 2)

      params =
        <<u32!(n_main)::unsigned-little-32, u32!(n_aux)::unsigned-little-32,
          u32!(k)::unsigned-little-32, u32!(w_rows)::unsigned-little-32,
          u32!(s.gate_off)::unsigned-little-32, u32!(s.up_off)::unsigned-little-32,
          u32!(flags)::unsigned-little-32, 0::unsigned-little-32>>

      [
        pack_cmd(
          kid,
          no_inplace(),
          no_alias(),
          no_alias(),
          0,
          {u32!(n_main + n_aux), 1, 1},
          {128, 1, 1},
          args,
          params
        )
      ]
    end
  end

  def encode_op({:qmm_shortk8_gmix, s}, ctx) do
    n_out = eval_dim(s.n_out, ctx.dims)
    k = eval_dim(s.k, ctx.dims)
    g = eval_dim(s.g, ctx.dims)

    if n_out <= 0 or k <= 0 or g <= 0 do
      []
    else
      kid =
        case s.type do
          {:bf, 16} -> k_qmm_w4_gemv_shortk8_gmix_bf16()
          {:f, 16} -> k_qmm_w4_gemv_shortk8_gmix_f16()
        end

      w_arg = resolve_buf(s.w_id, arg_read(), ctx)

      if rem(arg_offset(w_arg), 16) != 0 do
        throw(:metal4_encode_unsupported)
      end

      flags =
        bit(s.pro_silu?, 0) |||
          bit(s.out_mean?, 1) |||
          bit(s.round_inter?, 2)

      pro_div_u32 = if s.pro_silu?, do: u32!(s.pro_div_bits), else: 0
      out_div_u32 = if s.out_mean?, do: f32_bits(g * 1.0), else: 0
      ch_per_tg = if g == 4, do: 4, else: 16
      gx = ceil_div(n_out, ch_per_tg)

      args = [
        resolve_buf(s.x_id, arg_read(), ctx),
        w_arg,
        resolve_buf(s.s_id, arg_read(), ctx),
        if(s.has_bias?, do: resolve_buf(s.b_id, arg_read(), ctx), else: null_arg()),
        resolve_buf(s.aux_id, arg_read(), ctx),
        resolve_buf(s.out_id, arg_write(), ctx)
      ]

      params =
        <<u32!(n_out)::unsigned-little-32, u32!(k)::unsigned-little-32,
          u32!(g)::unsigned-little-32, u32!(s.x_off)::unsigned-little-32,
          bool_u32(s.has_bias?)::unsigned-little-32, u32!(flags)::unsigned-little-32,
          pro_div_u32::unsigned-little-32, out_div_u32::unsigned-little-32>>

      [
        pack_cmd(
          kid,
          no_inplace(),
          no_alias(),
          no_alias(),
          0,
          {gx, 1, 1},
          {128, 1, 1},
          args,
          params
        )
      ]
    end
  end

  def encode_op({:qmm_nax_gmix, s}, ctx) do
    m = eval_dim(s.m, ctx.dims)
    d = eval_dim(s.d, ctx.dims)
    k = eval_dim(s.k, ctx.dims)
    g = eval_dim(s.g, ctx.dims)

    cond do
      m <= 0 or d <= 0 or k <= 0 or g <= 0 ->
        []

      m == 1 and s.bits == 4 and k <= 256 and g <= 8 ->
        encode_op(
          {:qmm_shortk8_gmix,
           %{
             type: s.type,
             x_id: s.x_id,
             x_off: 0,
             w_id: s.w_id,
             s_id: s.s_id,
             b_id: s.b_id,
             aux_id: s.aux_id,
             out_id: s.out_id,
             n_out: d,
             k: k,
             g: g,
             has_bias?: s.has_bias?,
             pro_silu?: false,
             pro_div_bits: 0,
             out_mean?: s.out_mean?,
             round_inter?: s.round_inter?
           }},
          ctx
        )

      true ->
        if not ctx.staged_w4_ok? or s.bits not in [4, 8] or k < 64 or rem(k, 64) != 0 or g > 8 do
          throw(:metal4_encode_unsupported)
        end

        _ = i32_nonneg!(m)
        _ = i32_nonneg!(d)
        _ = i32_nonneg!(k)
        _ = i32_nonneg!(g * d)

        x_arg = resolve_buf(s.x_id, arg_read(), ctx)
        w_arg = resolve_buf(s.w_id, arg_read(), ctx)

        if rem(arg_offset(x_arg), 8) != 0 or rem(arg_offset(w_arg), 16) != 0 do
          throw(:metal4_encode_unsupported)
        end

        kid =
          case {s.bits, s.type} do
            {4, {:bf, 16}} -> k_qmm_w4g64_nax_gmix_bf16()
            {4, {:f, 16}} -> k_qmm_w4g64_nax_gmix_f16()
            {8, {:bf, 16}} -> k_qmm_w8g64_nax_gmix_bf16()
            {8, {:f, 16}} -> k_qmm_w8g64_nax_gmix_f16()
          end

        flags = bit(s.round_inter?, 0) ||| bit(s.out_mean?, 1)
        out_div_u32 = if s.out_mean?, do: f32_bits(g * 1.0), else: 0
        gx = ceil_div(d, 64)
        gy = ceil_div(m, 32)

        args = [
          x_arg,
          w_arg,
          resolve_buf(s.s_id, arg_read(), ctx),
          if(s.has_bias?, do: resolve_buf(s.b_id, arg_read(), ctx), else: null_arg()),
          resolve_buf(s.aux_id, arg_read(), ctx),
          resolve_buf(s.out_id, arg_write(), ctx)
        ]

        params =
          <<u32!(m)::unsigned-little-32, u32!(d)::unsigned-little-32, u32!(k)::unsigned-little-32,
            u32!(g)::unsigned-little-32, bool_u32(s.has_bias?)::unsigned-little-32,
            u32!(flags)::unsigned-little-32, out_div_u32::unsigned-little-32,
            0::unsigned-little-32>>

        [
          pack_cmd(
            kid,
            no_inplace(),
            no_alias(),
            no_alias(),
            0,
            {gx, gy, 1},
            {128, 1, 1},
            args,
            params
          )
        ]
    end
  end

  def encode_op({:qmm_mxfp4, s}, ctx) do
    m = eval_dim(s.m, ctx.dims)
    n = eval_dim(s.n, ctx.dims)
    k = eval_dim(s.k, ctx.dims)

    if m <= 0 or n <= 0 do
      []
    else
      if k < 0 or (k > 0 and rem(k, 32) != 0) do
        throw(:metal4_encode_unsupported)
      end

      has_res? = s.res_id != nil
      x_arg = resolve_buf(s.x_id, arg_read(), ctx)
      w_arg = resolve_buf(s.w_id, arg_read(), ctx)
      res_arg = if(has_res?, do: resolve_buf(s.res_id, arg_read(), ctx), else: null_arg())
      out_arg = resolve_buf(s.out_id, if(has_res?, do: arg_rw(), else: arg_write()), ctx)

      hw_m_cut = if ctx.apple11?, do: 8, else: 128

      use_hw_tb? =
        s.type == {:f, 16} and ctx.metal41_ok? and k >= 32 and rem(k, 32) == 0 and
          rem(arg_offset(w_arg), 16) == 0 and m >= hw_m_cut

      {kid, kid_inpl, grid, tg} =
        cond do
          m <= 4 ->
            {k_id, k_inpl} =
              case s.type do
                {:bf, 16} -> {k_qmm_mxfp4_gemv_bf16(), k_qmm_mxfp4_gemv_bf16_inplace()}
                {:f, 16} -> {k_qmm_mxfp4_gemv_f16(), k_qmm_mxfp4_gemv_f16_inplace()}
                {:f, 32} -> {k_qmm_mxfp4_gemv_f32(), k_qmm_mxfp4_gemv_f32_inplace()}
              end

            {k_id, k_inpl, {ceil_div(n, 4), 1, 1}, {128, 1, 1}}

          use_hw_tb? ->
            _ = i32_nonneg!(m)
            _ = i32_nonneg!(n)
            _ = i32_nonneg!(k)

            {k_qmm_mxfp4_hw_f16(), k_qmm_mxfp4_hw_f16_inplace(),
             {ceil_div(n, 64), ceil_div(m, 64), 1}, {128, 1, 1}}

          true ->
            _ = i32_nonneg!(m)
            _ = i32_nonneg!(n)
            _ = i32_nonneg!(k)

            {k_id, k_inpl, tile} =
              case s.type do
                {:bf, 16} -> {k_qmm_mxfp4_nax_bf16(), k_qmm_mxfp4_nax_bf16_inplace(), 64}
                {:f, 16} -> {k_qmm_mxfp4_nax_f16(), k_qmm_mxfp4_nax_f16_inplace(), 64}
                {:f, 32} -> {k_qmm_mxfp4_nax_f32(), k_qmm_mxfp4_nax_f32_inplace(), 32}
              end

            {k_id, k_inpl, {ceil_div(n, tile), ceil_div(m, tile), 1}, {128, 1, 1}}
        end

      args = [
        x_arg,
        w_arg,
        resolve_buf(s.s_id, arg_read(), ctx),
        res_arg,
        out_arg
      ]

      params =
        <<u32!(m)::unsigned-little-32, u32!(n)::unsigned-little-32, u32!(k)::unsigned-little-32,
          32::unsigned-little-32, 0::unsigned-little-32, bool_u32(has_res?)::unsigned-little-32,
          0::unsigned-little-32, 0::unsigned-little-32>>

      if has_res? do
        [
          pack_cmd(
            kid,
            kid_inpl,
            3,
            4,
            flag_null_alias_a_on_inpl(),
            grid,
            tg,
            args,
            params
          )
        ]
      else
        [pack_cmd(kid, no_inplace(), no_alias(), no_alias(), 0, grid, tg, args, params)]
      end
    end
  end

  def encode_op({:quant_dequant_mxfp4, s}, ctx) do
    rows = eval_dim(s.rows, ctx.dims)
    k = eval_dim(s.k, ctx.dims)

    if rows <= 0 or k <= 0 do
      []
    else
      if rem(k, 32) != 0 do
        throw(:metal4_encode_unsupported)
      end

      kid =
        case s.type do
          {:bf, 16} -> k_quant_dequant_mxfp4_bf16()
          {:f, 16} -> k_quant_dequant_mxfp4_f16()
          {:f, 32} -> k_quant_dequant_mxfp4_f32()
        end

      total_chunks = u32!(rows * div(k, 16))
      gx = ceil_div(total_chunks, 256)

      args = [
        resolve_buf(s.w_id, arg_read(), ctx),
        resolve_buf(s.s_id, arg_read(), ctx),
        resolve_buf(s.out_id, arg_write(), ctx)
      ]

      params =
        <<u32!(rows)::unsigned-little-32, u32!(k)::unsigned-little-32, 4::unsigned-little-32,
          32::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32,
          0::unsigned-little-32, 0::unsigned-little-32>>

      [
        pack_cmd(
          kid,
          no_inplace(),
          no_alias(),
          no_alias(),
          0,
          {gx, 1, 1},
          {256, 1, 1},
          args,
          params
        )
      ]
    end
  end

  def encode_op({:hadamard32, s}, ctx) do
    num_blocks = eval_dim(s.num_blocks, ctx.dims)

    if num_blocks <= 0 do
      []
    else
      {kid, kid_inpl} =
        case s.type do
          {:bf, 16} -> {k_hadamard32_bf16(), k_hadamard32_bf16_inplace()}
          {:f, 16} -> {k_hadamard32_f16(), k_hadamard32_f16_inplace()}
          {:f, 32} -> {k_hadamard32_f32(), k_hadamard32_f32_inplace()}
        end

      gx = ceil_div(num_blocks, 4)

      args = [
        resolve_buf(s.in_id, arg_read(), ctx),
        resolve_buf(s.out_id, arg_rw(), ctx)
      ]

      params =
        <<u32!(num_blocks)::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32,
          0::unsigned-little-32>>

      [
        pack_cmd(
          kid,
          kid_inpl,
          0,
          1,
          flag_null_alias_a_on_inpl(),
          {gx, 1, 1},
          {128, 1, 1},
          args,
          params
        )
      ]
    end
  end

  def encode_op({:quant_dequant, s}, ctx) do
    rows = eval_dim(s.rows, ctx.dims)
    k = eval_dim(s.k, ctx.dims)

    if rows <= 0 or k <= 0 do
      []
    else
      k_align = if s.bits == 8, do: 16, else: 32

      if rem(k, s.group_size) != 0 or rem(k, k_align) != 0 do
        throw(:metal4_encode_unsupported)
      end

      kid =
        case s.type do
          {:bf, 16} -> k_quant_dequant_bf16()
          {:f, 16} -> k_quant_dequant_f16()
          {:f, 32} -> k_quant_dequant_f32()
        end

      total_chunks = u32!(rows * div(k, 16))
      gx = ceil_div(total_chunks, 256)

      args = [
        resolve_buf(s.w_id, arg_read(), ctx),
        resolve_buf(s.s_id, arg_read(), ctx),
        if(s.b_id, do: resolve_buf(s.b_id, arg_read(), ctx), else: null_arg()),
        resolve_buf(s.out_id, arg_write(), ctx)
      ]

      params =
        <<u32!(rows)::unsigned-little-32, u32!(k)::unsigned-little-32,
          u32!(s.bits)::unsigned-little-32, u32!(s.group_size)::unsigned-little-32,
          bool_u32(s.has_bias?)::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32,
          0::unsigned-little-32>>

      [
        pack_cmd(
          kid,
          no_inplace(),
          no_alias(),
          no_alias(),
          0,
          {gx, 1, 1},
          {256, 1, 1},
          args,
          params
        )
      ]
    end
  end

  def encode_op({:gemm, s}, ctx) do
    m = eval_dim(s.m, ctx.dims)
    n = eval_dim(s.n, ctx.dims)
    k = eval_dim(s.k, ctx.dims)
    batch = eval_dim(s.batch, ctx.dims)

    if m <= 0 or n <= 0 or batch <= 0 do
      []
    else
      has_res? = s.res_id != nil

      if s.type in [{:bf, 16}, {:f, 16}] and s.trans_b? and m <= 8 and not has_res? do
        encode_op(
          {:gemm_mixed,
           %{
             a_id: s.a_id,
             b_id: s.b_id,
             res_id: nil,
             out_id: s.out_id,
             lhs_type: s.type,
             rhs_type: s.type,
             type: s.type,
             m: m,
             n: n,
             k: k,
             trans_b?: true,
             batch: batch
           }},
          ctx
        )
      else
        _ = i32_nonneg!(m)
        _ = i32_nonneg!(n)
        _ = i32_nonneg!(k)

        case Map.get(ctx.gemm_splitk, s.out_id, {1, 0}) do
          {sk, part_len} when sk >= 2 and part_len > 0 ->
            {part_off, _cap} = Map.fetch!(ctx.scratch, {:gemm_splitk_tmp, s.out_id})
            a_arg = resolve_buf(s.a_id, arg_read(), ctx)
            b_arg = resolve_buf(s.b_id, arg_read(), ctx)
            res_arg = if(has_res?, do: resolve_buf(s.res_id, arg_read(), ctx), else: null_arg())
            out_arg = resolve_buf(s.out_id, if(has_res?, do: arg_rw(), else: arg_write()), ctx)

            part_kid = select_gemm_part_kernel(false, s.type, s.trans_b?)
            {red_kid, red_inpl} = select_splitk_reduce_kernel(s.type)

            encode_gemm_splitk_pair(
              part_kid,
              red_kid,
              red_inpl,
              64,
              64,
              m,
              n,
              k,
              sk,
              part_off,
              part_len,
              has_res?,
              a_arg,
              b_arg,
              res_arg,
              out_arg
            )

          _ ->
            wide? = wide_tile_ok?(m, n, batch, ctx)
            {kid, kid_inpl, bm, bn} = select_gemm_kernel(s.type, s.trans_b?, wide?)
            gx = ceil_div(n, bn)
            gy = ceil_div(m, bm)

            args = [
              resolve_buf(s.a_id, arg_read(), ctx),
              resolve_buf(s.b_id, arg_read(), ctx),
              if(has_res?, do: resolve_buf(s.res_id, arg_read(), ctx), else: null_arg()),
              resolve_buf(s.out_id, if(has_res?, do: arg_rw(), else: arg_write()), ctx)
            ]

            params =
              <<u32!(m)::unsigned-little-32, u32!(n)::unsigned-little-32,
                u32!(k)::unsigned-little-32, bool_u32(has_res?)::unsigned-little-32,
                u32!(batch)::unsigned-little-32, u32!(m * k)::unsigned-little-32,
                u32!(k * n)::unsigned-little-32, u32!(m * n)::unsigned-little-32>>

            if has_res? do
              [
                pack_cmd(
                  kid,
                  kid_inpl,
                  2,
                  3,
                  flag_null_alias_a_on_inpl(),
                  {gx, gy, batch},
                  {128, 1, 1},
                  args,
                  params
                )
              ]
            else
              [
                pack_cmd(
                  kid,
                  no_inplace(),
                  no_alias(),
                  no_alias(),
                  0,
                  {gx, gy, batch},
                  {128, 1, 1},
                  args,
                  params
                )
              ]
            end
        end
      end
    end
  end

  def encode_op({:gemm_mixed, s}, ctx) do
    m = eval_dim(s.m, ctx.dims)
    n = eval_dim(s.n, ctx.dims)
    k = eval_dim(s.k, ctx.dims)
    batch = eval_dim(s.batch, ctx.dims)

    if m <= 0 or n <= 0 or batch <= 0 do
      []
    else
      x_is_f32? = s.lhs_type == {:f, 32}
      w_is_f16? = s.rhs_type == {:f, 16}
      out_is_half? = s.type in [{:bf, 16}, {:f, 16}]
      has_res? = s.res_id != nil
      use_gemv? = m <= 8 and s.trans_b?

      case Map.get(ctx.gemm_mixed_splitk, s.out_id, {1, 0}) do
        {sk, part_len} when not use_gemv? and sk >= 2 and part_len > 0 ->
          _ = i32_nonneg!(m)
          _ = i32_nonneg!(n)
          _ = i32_nonneg!(k)
          {part_off, _cap} = Map.fetch!(ctx.scratch, {:gemm_mixed_splitk_tmp, s.out_id})
          a_arg = resolve_buf(s.a_id, arg_read(), ctx)
          b_arg = resolve_buf(s.b_id, arg_read(), ctx)
          res_arg = if(has_res?, do: resolve_buf(s.res_id, arg_read(), ctx), else: null_arg())
          out_arg = resolve_buf(s.out_id, if(has_res?, do: arg_rw(), else: arg_write()), ctx)

          part_kid = select_gemm_part_kernel(x_is_f32?, s.rhs_type, s.trans_b?)
          {red_kid, red_inpl} = select_splitk_reduce_kernel(s.type)
          {bm, bn} = if x_is_f32?, do: {32, 32}, else: {64, 64}

          encode_gemm_splitk_pair(
            part_kid,
            red_kid,
            red_inpl,
            bm,
            bn,
            m,
            n,
            k,
            sk,
            part_off,
            part_len,
            has_res?,
            a_arg,
            b_arg,
            res_arg,
            out_arg
          )

        _ ->
          flags =
            bit(x_is_f32?, 0) |||
              bit(s.trans_b?, 1) |||
              bit(has_res?, 2) |||
              bit(out_is_half?, 3) |||
              bit(w_is_f16?, 4)

          {kid, grid, tg} =
            if use_gemv? do
              if m == 1 and n <= 512 and k >= 1024 do
                {k_bf16_gemv_f32(), {n, 1, batch}, {128, 1, 1}}
              else
                {k_bf16_gemv_f32(), {ceil_div(n, 2), 1, batch}, {64, 1, 1}}
              end
            else
              _ = i32_nonneg!(m)
              _ = i32_nonneg!(n)
              _ = i32_nonneg!(k)
              {k_bf16_gemm_f32(), {ceil_div(n, 32), ceil_div(m, 32), batch}, {128, 1, 1}}
            end

          args = [
            if(k > 0, do: resolve_buf(s.a_id, arg_read(), ctx), else: null_arg()),
            if(k > 0, do: resolve_buf(s.b_id, arg_read(), ctx), else: null_arg()),
            if(has_res?, do: resolve_buf(s.res_id, arg_read(), ctx), else: null_arg()),
            resolve_buf(s.out_id, arg_write(), ctx)
          ]

          params =
            <<u32!(m)::unsigned-little-32, u32!(n)::unsigned-little-32,
              u32!(k)::unsigned-little-32, u32!(flags)::unsigned-little-32,
              u32!(batch)::unsigned-little-32, u32!(m * k)::unsigned-little-32,
              u32!(k * n)::unsigned-little-32, u32!(m * n)::unsigned-little-32>>

          [pack_cmd(kid, no_inplace(), no_alias(), no_alias(), 0, grid, tg, args, params)]
      end
    end
  end

  def encode_op({:gemm_v2, s}, ctx) do
    m = eval_dim(s.m, ctx.dims)
    n = eval_dim(s.n, ctx.dims)
    k = eval_dim(s.k, ctx.dims)
    batch = eval_dim(s.batch, ctx.dims)

    if m <= 0 or n <= 0 or batch <= 0 do
      []
    else
      if not ctx.metal41_ok? or k < 32 or rem(k, 32) != 0 or
           (not s.trans_b? and rem(n, 32) != 0) do
        throw(:metal4_encode_unsupported)
      end

      m_cut =
        case s.lhs_type do
          {:s, 8} -> 16
          _ -> if(ctx.apple11?, do: 16, else: 128)
        end

      if m < m_cut do
        throw(:metal4_encode_unsupported)
      end

      _ = i32_nonneg!(m)
      _ = i32_nonneg!(n)
      _ = i32_nonneg!(k)

      a_arg = resolve_buf(s.a_id, arg_read(), ctx)
      b_arg = resolve_buf(s.b_id, arg_read(), ctx)

      if rem(arg_offset(a_arg), 16) != 0 or rem(arg_offset(b_arg), 16) != 0 do
        throw(:metal4_encode_unsupported)
      end

      has_res? = s.res_id != nil
      res_arg = if(has_res?, do: resolve_buf(s.res_id, arg_read(), ctx), else: null_arg())
      out_arg = resolve_buf(s.out_id, if(has_res?, do: arg_rw(), else: arg_write()), ctx)

      out_dtype_code =
        case s.type do
          {:bf, 16} -> 0
          {:f, 16} -> 1
          {:f, 32} -> 2
          {:s, 32} -> 3
        end

      tiles_n = ceil_div(n, 64)
      tiles_m = ceil_div(m, 64)
      total_tiles = tiles_m * tiles_n * batch
      persist_env = System.get_env("DFM_M4_PERSISTENT")

      wide_ok? = wide_tile_ok?(m, n, batch, ctx)

      use_persist? =
        ctx.apple11? and ctx.persistent_tg_128 > 0 and
          s.lhs_type == {:f8_e4m3fn, 8} and s.trans_b? and not has_res? and
          persist_env != "0" and
          (persist_env == "1" or
             (not wide_ok? and m <= 128 and total_tiles <= ctx.persistent_tg_128 * 2))

      args = [a_arg, b_arg, res_arg, out_arg]

      if use_persist? do
        persist_tgs = min(ctx.persistent_tg_128, total_tiles)

        params =
          <<u32!(m)::unsigned-little-32, u32!(n)::unsigned-little-32, u32!(k)::unsigned-little-32,
            u32!(out_dtype_code)::unsigned-little-32, 0::unsigned-little-32,
            u32!(batch)::unsigned-little-32, u32!(m * k)::unsigned-little-32,
            u32!(k * n)::unsigned-little-32, u32!(m * n)::unsigned-little-32,
            u32!(persist_tgs)::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32>>

        [
          pack_cmd(
            k_gemm_fp8_e4m3_nt_persist(),
            no_inplace(),
            no_alias(),
            no_alias(),
            0,
            {persist_tgs, 1, 1},
            {128, 1, 1},
            args,
            params
          )
        ]
      else
        use_wide? =
          case {s.lhs_type, s.trans_b?} do
            {{:f8_e4m3fn, 8}, false} -> ctx.apple11? and wide_tile_ok?(m, n, batch, ctx)
            {{:f, 8}, false} -> ctx.apple11? and wide_tile_ok?(m, n, batch, ctx)
            _ -> wide_tile_ok?(m, n, batch, ctx)
          end

        {kid, kid_inpl, bn} = select_gemm_v2_kernel(s.lhs_type, s.trans_b?, use_wide?)
        grid_n = ceil_div(n, bn)

        params =
          <<u32!(m)::unsigned-little-32, u32!(n)::unsigned-little-32, u32!(k)::unsigned-little-32,
            u32!(out_dtype_code)::unsigned-little-32, bool_u32(has_res?)::unsigned-little-32,
            u32!(batch)::unsigned-little-32, u32!(m * k)::unsigned-little-32,
            u32!(k * n)::unsigned-little-32, u32!(m * n)::unsigned-little-32,
            0::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32>>

        if has_res? do
          [
            pack_cmd(
              kid,
              kid_inpl,
              2,
              3,
              flag_null_alias_a_on_inpl(),
              {grid_n, tiles_m, batch},
              {128, 1, 1},
              args,
              params
            )
          ]
        else
          [
            pack_cmd(
              kid,
              no_inplace(),
              no_alias(),
              no_alias(),
              0,
              {grid_n, tiles_m, batch},
              {128, 1, 1},
              args,
              params
            )
          ]
        end
      end
    end
  end

  def encode_op({:quant_gather_w4, s}, ctx) do
    n_tok = eval_dim(s.n_tok, ctx.dims)
    dim = eval_dim(s.dim, ctx.dims)
    table_rows = Enum.map(s.table_rows, &eval_dim(&1, ctx.dims))

    if n_tok <= 0 or dim <= 0 do
      []
    else
      kid =
        case s.type do
          {:bf, 16} -> k_quant_gather_w4_bf16()
          {:f, 16} -> k_quant_gather_w4_f16()
        end

      any_nonzero? = Enum.any?(table_rows, &(&1 > 0))

      ids_arg =
        if any_nonzero?, do: resolve_buf(s.ids_id, arg_read(), ctx), else: null_arg()

      out_arg = resolve_buf(s.out_id, arg_write(), ctx)

      data_args =
        if s.arena_mode? do
          s.data_ids
          |> Enum.with_index()
          |> Enum.map(fn {aid, a_idx} ->
            r0 = Enum.at(table_rows, a_idx * 2, 0)
            r1 = Enum.at(table_rows, a_idx * 2 + 1, 0)

            if r0 > 0 or r1 > 0 do
              arg = resolve_buf(aid, arg_read(), ctx)

              if rem(arg_offset(arg), 16) != 0 do
                throw(:metal4_encode_unsupported)
              end

              arg
            else
              null_arg()
            end
          end)
        else
          if any_nonzero? do
            Enum.map(s.data_ids, &resolve_buf(&1, arg_read(), ctx))
          else
            []
          end
        end

      padded_data_args = data_args ++ List.duplicate(null_arg(), 8 - length(data_args))
      args = [ids_arg, out_arg | padded_data_args]

      flags =
        bit(s.arena_mode?, 0) |||
          bit(s.has_bias?, 1) |||
          bit(s.zero_oob?, 2)

      params =
        IO.iodata_to_binary([
          <<u32!(n_tok)::unsigned-little-32, u32!(dim)::unsigned-little-32,
            u32!(s.group_size)::unsigned-little-32, u32!(s.n_tables)::unsigned-little-32,
            u32!(s.n_arenas)::unsigned-little-32, u32!(s.idx_dtype)::unsigned-little-32,
            u32!(flags)::unsigned-little-32, 0::unsigned-little-32>>,
          pack_u32_array!(table_rows, 16)
        ])

      k_words = div(dim, 8)
      tg_x = if k_words <= 32, do: 32, else: 256

      [
        pack_cmd(
          kid,
          no_inplace(),
          no_alias(),
          no_alias(),
          0,
          {u32!(s.n_tables), u32!(n_tok), 1},
          {tg_x, 1, 1},
          args,
          params
        )
      ]
    end
  end

  def encode_op({:q2_lm_head_argmax, s}, ctx) do
    n = eval_dim(s.n, ctx.dims)
    k = eval_dim(s.k, ctx.dims)
    rpsg = s.rows_per_sg
    top_k = s.top_k

    if n <= 0 or k < 64 or rem(k, 64) != 0 or rpsg < 1 or rpsg > 128 or top_k < 1 or top_k > 128 do
      throw(:metal4_encode_unsupported)
    end

    x_arg = resolve_buf(s.x_id, arg_read(), ctx)
    w_arg = resolve_buf(s.w_id, arg_read(), ctx)
    s_arg = resolve_buf(s.s_id, arg_read(), ctx)
    b_arg = resolve_buf(s.b_id, arg_read(), ctx)
    w2_arg = resolve_buf(s.w2_id, arg_read(), ctx)
    sb2_arg = resolve_buf(s.sb2_id, arg_read(), ctx)
    out_arg = resolve_buf(s.out_id, arg_write(), ctx)

    if rem(arg_offset(x_arg), 8) != 0 or rem(arg_offset(w2_arg), 16) != 0 do
      throw(:metal4_encode_unsupported)
    end

    {gx, num_cands, cand_len, cand_stride, _tot} = Map.fetch!(ctx.q2_shortlist, s.out_id)
    {base_off, _cap} = Map.fetch!(ctx.scratch, {:q2_shortlist_tmp, s.out_id})

    cand_val_w = make_arg(space_scratch(), arg_write(), 0, base_off, cand_len)
    cand_idx_w = make_arg(space_scratch(), arg_write(), 0, base_off + cand_stride, cand_len)
    cand_val_r = make_arg(space_scratch(), arg_read(), 0, base_off, cand_len)
    cand_idx_r = make_arg(space_scratch(), arg_read(), 0, base_off + cand_stride, cand_len)

    p1_kid =
      case s.type do
        {:bf, 16} -> k_q2_g64_pass1_top2_bf16()
        {:f, 16} -> k_q2_g64_pass1_top2_f16()
      end

    p2_kid =
      case {s.bits, s.type} do
        {6, {:bf, 16}} -> k_q2_pass2_rerank_w6g64_bf16()
        {6, {:f, 16}} -> k_q2_pass2_rerank_w6g64_f16()
        {4, {:bf, 16}} -> k_q2_pass2_rerank_w4g64_bf16()
        {4, {:f, 16}} -> k_q2_pass2_rerank_w4g64_f16()
      end

    p1_params =
      <<u32!(n)::unsigned-little-32, u32!(k)::unsigned-little-32, u32!(rpsg)::unsigned-little-32,
        0::unsigned-little-32, u32!(num_cands)::unsigned-little-32, 0::unsigned-little-32,
        0::unsigned-little-32, 0::unsigned-little-32>>

    p2_flags = bit(s.out_is_s64?, 0) ||| bit(s.round_score?, 1)

    p2_params =
      <<u32!(n)::unsigned-little-32, u32!(k)::unsigned-little-32, 0::unsigned-little-32,
        u32!(top_k)::unsigned-little-32, u32!(num_cands)::unsigned-little-32,
        u32!(p2_flags)::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32>>

    p1_cmd =
      pack_cmd(
        p1_kid,
        no_inplace(),
        no_alias(),
        no_alias(),
        0,
        {gx, 1, 1},
        {128, 1, 1},
        [x_arg, w2_arg, sb2_arg, cand_val_w, cand_idx_w],
        p1_params
      )

    p2_cmd =
      pack_cmd(
        p2_kid,
        no_inplace(),
        no_alias(),
        no_alias(),
        0,
        {1, 1, 1},
        {256, 1, 1},
        [x_arg, w_arg, s_arg, b_arg, cand_val_r, cand_idx_r, out_arg],
        p2_params
      )

    [p1_cmd, p2_cmd]
  end

  defp select_qmm_kernel(
         type,
         bits,
         m,
         n,
         k,
         group_size,
         has_bias?,
         has_res?,
         x_aligned8?,
         staged_aligned8?,
         staged_w4_ok?
       ) do
    cond do
      not has_res? and m == 1 and bits == 4 and type in [{:bf, 16}, {:f, 16}] and
        group_size == 64 and n >= 1 and n <= 32 and k >= 1024 and rem(k, 256) == 0 and
          x_aligned8? ->
        kid =
          case type do
            {:bf, 16} -> k_qmm_w4_gemv_g64_narrow_bf16()
            {:f, 16} -> k_qmm_w4_gemv_g64_narrow_f16()
          end

        {kid, no_inplace(), {n, 1, 1}, {256, 1, 1}}

      m == 1 and bits == 4 and type in [{:bf, 16}, {:f, 16}] and group_size == 64 and k >= 4096 and
        rem(k, 64) == 0 and x_aligned8? and ceil_div(n, 2) * 128 <= max_u32() ->
        {kid, inpl} =
          case type do
            {:bf, 16} -> {k_qmm_w4_gemv_g64x2_bf16(), k_qmm_w4_gemv_g64x2_bf16_inplace()}
            {:f, 16} -> {k_qmm_w4_gemv_g64x2_f16(), k_qmm_w4_gemv_g64x2_f16_inplace()}
          end

        {kid, inpl, {ceil_div(n, 2), 1, 1}, {128, 1, 1}}

      m == 1 and bits == 4 and type in [{:bf, 16}, {:f, 16}] and group_size == 64 and k > 0 and
        k <= 256 and rem(k, 64) == 0 and n >= 16 and x_aligned8? and
          ceil_div(n, 16) * 128 <= max_u32() ->
        {kid, inpl} =
          case type do
            {:bf, 16} -> {k_qmm_w4_gemv_shortk8_bf16(), k_qmm_w4_gemv_shortk8_bf16_inplace()}
            {:f, 16} -> {k_qmm_w4_gemv_shortk8_f16(), k_qmm_w4_gemv_shortk8_f16_inplace()}
          end

        {kid, inpl, {ceil_div(n, 16), 1, 1}, {128, 1, 1}}

      m == 1 and bits == 4 and type in [{:bf, 16}, {:f, 16}] and group_size == 64 and k == 512 and
        n >= 16 and x_aligned8? and ceil_div(n, 8) * 128 <= max_u32() ->
        {kid, inpl} =
          case type do
            {:bf, 16} -> {k_qmm_w4_gemv_shortk16_bf16(), k_qmm_w4_gemv_shortk16_bf16_inplace()}
            {:f, 16} -> {k_qmm_w4_gemv_shortk16_f16(), k_qmm_w4_gemv_shortk16_f16_inplace()}
          end

        {kid, inpl, {ceil_div(n, 8), 1, 1}, {128, 1, 1}}

      m == 1 and bits == 4 and type in [{:bf, 16}, {:f, 16}] and group_size == 64 and k > 0 and
        rem(k, 64) == 0 and x_aligned8? and ceil_div(n, 2) * 64 <= max_u32() ->
        {kid, inpl} =
          case type do
            {:bf, 16} -> {k_qmm_w4_gemv_g64_bf16(), k_qmm_w4_gemv_g64_bf16_inplace()}
            {:f, 16} -> {k_qmm_w4_gemv_g64_f16(), k_qmm_w4_gemv_g64_f16_inplace()}
          end

        {kid, inpl, {ceil_div(n, 2), 1, 1}, {64, 1, 1}}

      staged_w4_ok? and bits == 4 and type in [{:bf, 16}, {:f, 16}] and group_size == 64 and
        m >= 3 and m <= 32 and k > 0 and rem(k, 64) == 0 and x_aligned8? and n >= 1 and
        n <= max_i32() and k <= max_i32() ->
        {kid, inpl} =
          case type do
            {:bf, 16} -> {k_qmm_w4_nax_32x64_bf16(), k_qmm_w4_nax_32x64_bf16_inplace()}
            {:f, 16} -> {k_qmm_w4_nax_32x64_f16(), k_qmm_w4_nax_32x64_f16_inplace()}
          end

        bn = if m <= 16, do: 16, else: 32
        {kid, inpl, {ceil_div(n, bn), 1, 1}, {128, 1, 1}}

      bits in [3, 6] and
          ((type in [{:bf, 16}, {:f, 16}] and m <= 4) or (type == {:f, 32} and m <= 8)) ->
        {kid, inpl} =
          case {bits, type} do
            {3, {:bf, 16}} -> {k_qmm_w3_gemv_bf16(), k_qmm_w3_gemv_bf16_inplace()}
            {3, {:f, 16}} -> {k_qmm_w3_gemv_f16(), k_qmm_w3_gemv_f16_inplace()}
            {3, {:f, 32}} -> {k_qmm_w3_gemv_f32(), k_qmm_w3_gemv_f32_inplace()}
            {6, {:bf, 16}} -> {k_qmm_w6_gemv_bf16(), k_qmm_w6_gemv_bf16_inplace()}
            {6, {:f, 16}} -> {k_qmm_w6_gemv_f16(), k_qmm_w6_gemv_f16_inplace()}
            {6, {:f, 32}} -> {k_qmm_w6_gemv_f32(), k_qmm_w6_gemv_f32_inplace()}
          end

        {kid, inpl, {ceil_div(n, 4), 1, 1}, {128, 1, 1}}

      bits in [3, 6] ->
        {kid, inpl, bm} =
          case {bits, type} do
            {3, {:bf, 16}} -> {k_qmm_w3_nax_bf16(), k_qmm_w3_nax_bf16_inplace(), 64}
            {3, {:f, 16}} -> {k_qmm_w3_nax_f16(), k_qmm_w3_nax_f16_inplace(), 64}
            {3, {:f, 32}} -> {k_qmm_w3_nax_f32(), k_qmm_w3_nax_f32_inplace(), 32}
            {6, {:bf, 16}} -> {k_qmm_w6_nax_bf16(), k_qmm_w6_nax_bf16_inplace(), 64}
            {6, {:f, 16}} -> {k_qmm_w6_nax_f16(), k_qmm_w6_nax_f16_inplace(), 64}
            {6, {:f, 32}} -> {k_qmm_w6_nax_f32(), k_qmm_w6_nax_f32_inplace(), 32}
          end

        {kid, inpl, {ceil_div(n, 64), ceil_div(m, bm), 1}, {128, 1, 1}}

      m <= 8 ->
        {kid, inpl} =
          case {bits, type} do
            {4, {:bf, 16}} -> {k_qmm_w4_gemv_bf16(), k_qmm_w4_gemv_bf16_inplace()}
            {4, {:f, 16}} -> {k_qmm_w4_gemv_f16(), k_qmm_w4_gemv_f16_inplace()}
            {4, {:f, 32}} -> {k_qmm_w4_gemv_f32(), k_qmm_w4_gemv_f32_inplace()}
            {8, {:bf, 16}} -> {k_qmm_w8_gemv_bf16(), k_qmm_w8_gemv_bf16_inplace()}
            {8, {:f, 16}} -> {k_qmm_w8_gemv_f16(), k_qmm_w8_gemv_f16_inplace()}
            {8, {:f, 32}} -> {k_qmm_w8_gemv_f32(), k_qmm_w8_gemv_f32_inplace()}
          end

        rows_per_tg =
          cond do
            m == 1 and bits == 4 -> 4
            m == 1 -> 8
            true -> 4
          end

        {kid, inpl, {ceil_div(n, rows_per_tg), 1, 1}, {128, 1, 1}}

      staged_w4_ok? and bits == 4 and type in [{:bf, 16}, {:f, 16}] and group_size == 64 and
        has_bias? and k > 0 and staged_aligned8? and n >= 1 and rem(k, 64) == 0 ->
        {kid, inpl} =
          case type do
            {:bf, 16} -> {k_qmm_w4_nax_staged64_bf16(), k_qmm_w4_nax_staged64_bf16_inplace()}
            {:f, 16} -> {k_qmm_w4_nax_staged64_f16(), k_qmm_w4_nax_staged64_f16_inplace()}
          end

        {kid, inpl, {ceil_div(n, 64), ceil_div(m, 64), 1}, {32, 4, 1}}

      true ->
        {kid, inpl, bm, bn} =
          case {bits, type} do
            {4, {:bf, 16}} when m <= 64 and (staged_w4_ok? or m > 32 or n > 32) ->
              {k_qmm_w4_nax_32x64_bf16(), k_qmm_w4_nax_32x64_bf16_inplace(), 32, 64}

            {4, {:bf, 16}} when m <= 64 ->
              {k_qmm_w4_nax_128x64_bf16(), k_qmm_w4_nax_128x64_bf16_inplace(), 128, 64}

            {4, {:bf, 16}} when m >= 256 ->
              {k_qmm_w4_nax_128x64_bf16(), k_qmm_w4_nax_128x64_bf16_inplace(), 128, 64}

            {4, {:bf, 16}} ->
              {k_qmm_w4_nax_64x64_bf16(), k_qmm_w4_nax_64x64_bf16_inplace(), 64, 64}

            {4, {:f, 16}} when m <= 64 and (staged_w4_ok? or m > 32 or n > 32) ->
              {k_qmm_w4_nax_32x64_f16(), k_qmm_w4_nax_32x64_f16_inplace(), 32, 64}

            {4, {:f, 16}} when m <= 64 ->
              {k_qmm_w4_nax_128x64_f16(), k_qmm_w4_nax_128x64_f16_inplace(), 128, 64}

            {4, {:f, 16}} when m >= 256 ->
              {k_qmm_w4_nax_128x64_f16(), k_qmm_w4_nax_128x64_f16_inplace(), 128, 64}

            {4, {:f, 16}} ->
              {k_qmm_w4_nax_64x64_f16(), k_qmm_w4_nax_64x64_f16_inplace(), 64, 64}

            {8, {:bf, 16}} ->
              {k_qmm_w8_nax_64x64_bf16(), k_qmm_w8_nax_64x64_bf16_inplace(), 64, 64}

            {8, {:f, 16}} ->
              {k_qmm_w8_nax_64x64_f16(), k_qmm_w8_nax_64x64_f16_inplace(), 64, 64}

            {4, {:f, 32}} ->
              {k_qmm_w4_nax_32x64_f32(), k_qmm_w4_nax_32x64_f32_inplace(), 32, 64}

            {8, {:f, 32}} ->
              {k_qmm_w8_nax_32x64_f32(), k_qmm_w8_nax_32x64_f32_inplace(), 32, 64}
          end

        {kid, inpl, {ceil_div(n, bn), ceil_div(m, bm), 1}, {128, 1, 1}}
    end
  end

  defp encode_gemm_splitk_pair(
         part_kid,
         red_kid,
         red_inpl,
         bm,
         bn,
         m,
         n,
         k,
         sk,
         part_off,
         part_len,
         has_res?,
         a_arg,
         b_arg,
         res_arg,
         out_arg
       ) do
    part_w = make_arg(space_scratch(), arg_write(), 0, part_off, part_len)
    part_r = make_arg(space_scratch(), arg_read(), 0, part_off, part_len)

    part_params =
      <<u32!(m)::unsigned-little-32, u32!(n)::unsigned-little-32, u32!(k)::unsigned-little-32,
        u32!(sk)::unsigned-little-32, 1::unsigned-little-32, 0::unsigned-little-32,
        0::unsigned-little-32, 0::unsigned-little-32>>

    part_cmd =
      pack_cmd(
        part_kid,
        no_inplace(),
        no_alias(),
        no_alias(),
        0,
        {ceil_div(n, bn), ceil_div(m, bm), sk},
        {128, 1, 1},
        [a_arg, b_arg, part_w],
        part_params
      )

    red_cmd =
      pack_splitk_reduce_cmd(red_kid, red_inpl, m, n, sk, has_res?, part_r, res_arg, out_arg)

    [part_cmd, red_cmd]
  end

  defp pack_splitk_reduce_cmd(red_kid, red_inpl, m, n, sk, has_res?, part_r, res_arg, out_arg) do
    total_elems = u32!(m * n)
    red_gx = ceil_div(ceil_div(total_elems, 4), 256)
    red_args = [part_r, res_arg, out_arg]

    red_params =
      <<total_elems::unsigned-little-32, u32!(sk)::unsigned-little-32,
        bool_u32(has_res?)::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32,
        0::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32>>

    if has_res? do
      pack_cmd(
        red_kid,
        red_inpl,
        1,
        2,
        flag_null_alias_a_on_inpl(),
        {red_gx, 1, 1},
        {256, 1, 1},
        red_args,
        red_params
      )
    else
      pack_cmd(
        red_kid,
        no_inplace(),
        no_alias(),
        no_alias(),
        0,
        {red_gx, 1, 1},
        {256, 1, 1},
        red_args,
        red_params
      )
    end
  end

  defp select_gemm_part_kernel(false, {:bf, 16}, true), do: k_gemm_nt_bf16_part()
  defp select_gemm_part_kernel(false, {:bf, 16}, false), do: k_gemm_nn_bf16_part()
  defp select_gemm_part_kernel(false, {:f, 16}, true), do: k_gemm_nt_f16_part()
  defp select_gemm_part_kernel(false, {:f, 16}, false), do: k_gemm_nn_f16_part()
  defp select_gemm_part_kernel(true, {:bf, 16}, true), do: k_gemm_f32a_nt_bf16_part()
  defp select_gemm_part_kernel(true, {:bf, 16}, false), do: k_gemm_f32a_nn_bf16_part()
  defp select_gemm_part_kernel(true, {:f, 16}, true), do: k_gemm_f32a_nt_f16_part()
  defp select_gemm_part_kernel(true, {:f, 16}, false), do: k_gemm_f32a_nn_f16_part()

  defp select_splitk_reduce_kernel({:bf, 16}),
    do: {k_splitk_reduce_bf16(), k_splitk_reduce_bf16_inplace()}

  defp select_splitk_reduce_kernel({:f, 16}),
    do: {k_splitk_reduce_f16(), k_splitk_reduce_f16_inplace()}

  defp select_splitk_reduce_kernel({:f, 32}),
    do: {k_splitk_reduce_f32(), k_splitk_reduce_f32_inplace()}

  defp wide_tile_ok?(m, n, batch, ctx) do
    min_tgs = max(ctx.gpu_core_count * 2, 1)
    n >= 128 and ceil_div(m, 64) * ceil_div(n, 128) * batch >= min_tgs
  end

  defp select_gemm_kernel({:bf, 16}, true, true),
    do: {k_gemm_nt_bf16_64x128(), k_gemm_nt_bf16_64x128_inplace(), 64, 128}

  defp select_gemm_kernel({:bf, 16}, false, true),
    do: {k_gemm_nn_bf16_64x128(), k_gemm_nn_bf16_64x128_inplace(), 64, 128}

  defp select_gemm_kernel({:f, 16}, true, true),
    do: {k_gemm_nt_f16_64x128(), k_gemm_nt_f16_64x128_inplace(), 64, 128}

  defp select_gemm_kernel({:f, 16}, false, true),
    do: {k_gemm_nn_f16_64x128(), k_gemm_nn_f16_64x128_inplace(), 64, 128}

  defp select_gemm_kernel({:bf, 16}, true, _),
    do: {k_gemm_nt_bf16(), k_gemm_nt_bf16_inplace(), 64, 64}

  defp select_gemm_kernel({:bf, 16}, false, _),
    do: {k_gemm_nn_bf16(), k_gemm_nn_bf16_inplace(), 64, 64}

  defp select_gemm_kernel({:f, 16}, true, _),
    do: {k_gemm_nt_f16(), k_gemm_nt_f16_inplace(), 64, 64}

  defp select_gemm_kernel({:f, 16}, false, _),
    do: {k_gemm_nn_f16(), k_gemm_nn_f16_inplace(), 64, 64}

  defp select_gemm_kernel({:f, 32}, true, _),
    do: {k_gemm_nt_f32(), k_gemm_nt_f32_inplace(), 32, 32}

  defp select_gemm_kernel({:f, 32}, false, _),
    do: {k_gemm_nn_f32(), k_gemm_nn_f32_inplace(), 32, 32}

  defp select_gemm_v2_kernel({:f8_e4m3fn, 8}, true, true),
    do: {k_gemm_fp8_e4m3_nt_64x128(), k_gemm_fp8_e4m3_nt_64x128_inplace(), 128}

  defp select_gemm_v2_kernel({:f8_e4m3fn, 8}, false, true),
    do: {k_gemm_fp8_e4m3_nn_64x128(), k_gemm_fp8_e4m3_nn_64x128_inplace(), 128}

  defp select_gemm_v2_kernel({:f, 8}, true, true),
    do: {k_gemm_fp8_e5m2_nt_64x128(), k_gemm_fp8_e5m2_nt_64x128_inplace(), 128}

  defp select_gemm_v2_kernel({:f, 8}, false, true),
    do: {k_gemm_fp8_e5m2_nn_64x128(), k_gemm_fp8_e5m2_nn_64x128_inplace(), 128}

  defp select_gemm_v2_kernel({:s, 8}, true, true),
    do: {k_gemm_int8_nt_64x128(), k_gemm_int8_nt_64x128_inplace(), 128}

  defp select_gemm_v2_kernel({:s, 8}, false, true),
    do: {k_gemm_int8_nn_64x128(), k_gemm_int8_nn_64x128_inplace(), 128}

  defp select_gemm_v2_kernel({:f8_e4m3fn, 8}, true, false),
    do: {k_gemm_fp8_e4m3_nt(), k_gemm_fp8_e4m3_nt_inplace(), 64}

  defp select_gemm_v2_kernel({:f8_e4m3fn, 8}, false, false),
    do: {k_gemm_fp8_e4m3_nn(), k_gemm_fp8_e4m3_nn_inplace(), 64}

  defp select_gemm_v2_kernel({:f, 8}, true, false),
    do: {k_gemm_fp8_e5m2_nt(), k_gemm_fp8_e5m2_nt_inplace(), 64}

  defp select_gemm_v2_kernel({:f, 8}, false, false),
    do: {k_gemm_fp8_e5m2_nn(), k_gemm_fp8_e5m2_nn_inplace(), 64}

  defp select_gemm_v2_kernel({:s, 8}, true, false),
    do: {k_gemm_int8_nt(), k_gemm_int8_nt_inplace(), 64}

  defp select_gemm_v2_kernel({:s, 8}, false, false),
    do: {k_gemm_int8_nn(), k_gemm_int8_nn_inplace(), 64}
end
