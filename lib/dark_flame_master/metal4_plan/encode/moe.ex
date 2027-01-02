defmodule DarkFlameMaster.Metal4Plan.Encode.Moe do
  @moduledoc false

  import Bitwise
  import DarkFlameMaster.Metal4Plan.ABI
  import DarkFlameMaster.Metal4Plan.Liveness, only: [resolve_buf: 3]

  def encode_op({:top_k_norm, s}, ctx) do
    rows = eval_dim(s.rows, ctx.dims)
    cols = eval_dim(s.cols, ctx.dims)
    k = eval_dim(s.k, ctx.dims)

    if rows <= 0 or k <= 0 do
      []
    else
      if cols < k or k > 64 or rows > max_i32() or cols > max_i32() do
        throw(:metal4_encode_unsupported)
      end

      case Map.get(ctx.topk_radix, s.val_id) do
        {true, splits, cand_cap, hist_len, hist_stride, cnt_len, cnt_stride, cand_len,
         cand_stride, _tot} ->
          in_dtype =
            case s.in_type do
              {:bf, 16} -> 0
              {:f, 16} -> 1
              {:f, 32} -> 2
            end

          {tmp_base, _} = Map.fetch!(ctx.scratch, {:topk_radix_tmp, s.val_id})
          hist_off = tmp_base
          cnt_off = hist_off + hist_stride
          cv_off = cnt_off + cnt_stride
          ci_off = cv_off + cand_stride

          in_r = resolve_buf(s.in_id, arg_read(), ctx)
          val_w = resolve_buf(s.val_id, arg_write(), ctx)
          idx_w = resolve_buf(s.idx_id, arg_write(), ctx)

          hist_w = make_arg(space_scratch(), arg_write(), 0, hist_off, hist_len)
          hist_rw = make_arg(space_scratch(), arg_rw(), 0, hist_off, hist_len)
          hist_r = make_arg(space_scratch(), arg_read(), 0, hist_off, hist_len)
          cnt_w = make_arg(space_scratch(), arg_write(), 0, cnt_off, cnt_len)
          cnt_rw = make_arg(space_scratch(), arg_rw(), 0, cnt_off, cnt_len)
          cnt_r = make_arg(space_scratch(), arg_read(), 0, cnt_off, cnt_len)
          cv_w = make_arg(space_scratch(), arg_write(), 0, cv_off, cand_len)
          cv_r = make_arg(space_scratch(), arg_read(), 0, cv_off, cand_len)
          ci_w = make_arg(space_scratch(), arg_write(), 0, ci_off, cand_len)
          ci_r = make_arg(space_scratch(), arg_read(), 0, ci_off, cand_len)

          params =
            <<u32!(rows)::unsigned-little-32, u32!(cols)::unsigned-little-32,
              u32!(k)::unsigned-little-32, u32!(splits)::unsigned-little-32,
              u32!(in_dtype)::unsigned-little-32, u32!(s.norm_mode)::unsigned-little-32,
              u32!(s.val_dtype)::unsigned-little-32, u32!(s.idx_dtype)::unsigned-little-32,
              u32!(cand_cap)::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32,
              0::unsigned-little-32>>

          [
            pack_cmd(
              k_top_k_radix_zero(),
              no_inplace(),
              no_alias(),
              no_alias(),
              0,
              {rows * 8, 1, 1},
              {256, 1, 1},
              [hist_w, cnt_w],
              params
            ),
            pack_cmd(
              k_top_k_radix_hist(),
              no_inplace(),
              no_alias(),
              no_alias(),
              0,
              {splits, rows, 1},
              {256, 1, 1},
              [in_r, hist_rw],
              params
            ),
            pack_cmd(
              k_top_k_radix_compact(),
              no_inplace(),
              no_alias(),
              no_alias(),
              0,
              {splits, rows, 1},
              {256, 1, 1},
              [in_r, hist_r, cv_w, ci_w, cnt_rw],
              params
            ),
            pack_cmd(
              k_top_k_radix_sort(),
              no_inplace(),
              no_alias(),
              no_alias(),
              0,
              {rows, 1, 1},
              {256, 1, 1},
              [cv_r, ci_r, cnt_r, val_w, idx_w],
              params
            )
          ]

        _ ->
          if k > 32 do
            throw(:metal4_encode_unsupported)
          end

          kid =
            case s.in_type do
              {:f, 32} -> k_top_k_norm_f32()
              {:bf, 16} -> k_top_k_norm_bf16()
              {:f, 16} -> k_top_k_norm_f16()
            end

          {gx, tg_x} =
            if cols <= 256 do
              tx = if rows == 1, do: 32, else: 128
              nwarps = div(tx, 32)
              {min(ceil_div(rows, nwarps), 65_535), tx}
            else
              {min(rows, 65_535), 256}
            end

          args = [
            resolve_buf(s.in_id, arg_read(), ctx),
            resolve_buf(s.val_id, arg_write(), ctx),
            resolve_buf(s.idx_id, arg_write(), ctx)
          ]

          params =
            <<u32!(rows)::unsigned-little-32, u32!(cols)::unsigned-little-32,
              u32!(k)::unsigned-little-32, u32!(s.norm_mode)::unsigned-little-32,
              u32!(s.val_dtype)::unsigned-little-32, u32!(s.idx_dtype)::unsigned-little-32,
              0::unsigned-little-32, 0::unsigned-little-32>>

          [
            pack_cmd(
              kid,
              no_inplace(),
              no_alias(),
              no_alias(),
              0,
              {gx, 1, 1},
              {tg_x, 1, 1},
              args,
              params
            )
          ]
      end
    end
  end

  def encode_op({:weighted_combine, s}, ctx) do
    m_outer = eval_dim(s.m_outer, ctx.dims)
    k = eval_dim(s.k, ctx.dims)
    d = eval_dim(s.d, ctx.dims)

    if m_outer <= 0 or d <= 0 do
      []
    else
      if k < 0 or m_outer > max_i32() or k > max_i32() or d > max_i32() do
        throw(:metal4_encode_unsupported)
      end

      {kid, kid_inpl} =
        case s.type do
          {:bf, 16} -> {k_weighted_combine_bf16(), k_weighted_combine_bf16_inplace()}
          {:f, 16} -> {k_weighted_combine_f16(), k_weighted_combine_f16_inplace()}
          {:f, 32} -> {k_weighted_combine_f32(), k_weighted_combine_f32_inplace()}
        end

      has_res? = s.res_id != nil
      can_inplace? = has_res? and s.res_type == s.type
      rg_flags = pack_res_gate_flags(s)
      has_rg? = Map.get(s, :res_gate_mode, :none) != :none
      gx = ceil_div(ceil_div(d, 4), 128)
      gy = min(m_outer, 65_535)

      args = [
        if(k > 0, do: resolve_buf(s.x_id, arg_read(), ctx), else: null_arg()),
        if(k > 0, do: resolve_buf(s.w_id, arg_read(), ctx), else: null_arg()),
        if(has_res?, do: resolve_buf(s.res_id, arg_read(), ctx), else: null_arg()),
        resolve_buf(s.out_id, if(can_inplace?, do: arg_rw(), else: arg_write()), ctx),
        if(has_rg?, do: resolve_buf(s.res_gate_id, arg_read(), ctx), else: null_arg())
      ]

      params =
        <<u32!(m_outer)::unsigned-little-32, u32!(k)::unsigned-little-32,
          u32!(d)::unsigned-little-32, u32!(s.x_dtype)::unsigned-little-32,
          u32!(s.w_dtype)::unsigned-little-32, u32!(s.res_dtype)::unsigned-little-32,
          bool_u32(has_res?)::unsigned-little-32, u32!(rg_flags)::unsigned-little-32>>

      if can_inplace? do
        [
          pack_cmd(
            kid,
            kid_inpl,
            2,
            3,
            flag_null_alias_a_on_inpl(),
            {gx, gy, 1},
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
            {gx, gy, 1},
            {128, 1, 1},
            args,
            params
          )
        ]
      end
    end
  end

  def encode_op({:moe_route_plan, s}, ctx) do
    case Map.fetch!(ctx.moe_routes, s.id) do
      {false, _, _, _, _, _, _, _} ->
        []

      {true, bm, max_tiles, sp_len, sp_stride, td_len, td_stride, _tot} ->
        pairs = eval_dim(s.pairs, ctx.dims)
        e = eval_dim(s.e, ctx.dims)

        if max_tiles * 128 > 0xFFFF_FFFF do
          throw(:metal4_encode_unsupported)
        end

        {base, _} = Map.fetch!(ctx.scratch, {:moe_route_tmp, s.id})
        sp_w = make_arg(space_scratch(), arg_write(), 0, base, sp_len)
        td_w = make_arg(space_scratch(), arg_write(), 0, base + sp_stride, td_len)
        nt_w = make_arg(space_scratch(), arg_write(), 0, base + sp_stride + td_stride, 4)

        args = [
          resolve_buf(s.rhs_idx_id, arg_read(), ctx),
          sp_w,
          td_w,
          nt_w
        ]

        params =
          <<u32!(pairs)::unsigned-little-32, u32!(e)::unsigned-little-32,
            u32!(bm)::unsigned-little-32, u32!(max_tiles)::unsigned-little-32,
            bool_u32(s.rhs_idx_is_s32?)::unsigned-little-32, 0::unsigned-little-32,
            0::unsigned-little-32, 0::unsigned-little-32>>

        [
          pack_cmd(
            k_moe_route_plan(),
            no_inplace(),
            no_alias(),
            no_alias(),
            0,
            {1, 1, 1},
            {256, 1, 1},
            args,
            params
          )
        ]
    end
  end

  def encode_op({:gather_qmm, s}, ctx) do
    pairs = eval_dim(s.pairs, ctx.dims)
    e = eval_dim(s.e, ctx.dims)
    n = eval_dim(s.n, ctx.dims)
    k = eval_dim(s.k, ctx.dims)
    m_lhs = eval_dim(s.m_lhs, ctx.dims)
    t_dim = eval_dim(s.t_dim, ctx.dims)
    bits = Map.get(s, :bits, 4)
    gs = Map.get(s, :group_size, 64)
    k_align = if bits == 4, do: 64, else: 32
    w_align = if bits == 4, do: 16, else: 4
    pad0 = if bits == 4, do: 0, else: gs
    route_entry = Map.get(ctx.moe_routes, Map.get(s, :route_id))

    cond do
      pairs <= 0 or n <= 0 ->
        []

      e <= 0 or k <= 0 or rem(k, k_align) != 0 or rem(k, gs) != 0 or m_lhs <= 0 ->
        throw(:metal4_encode_unsupported)

      s.x_mode == :broadcast_t and t_dim <= 0 ->
        throw(:metal4_encode_unsupported)

      match?({true, _, _, _, _, _, _, _}, route_entry) ->
        {true, bm, max_tiles, sp_len, sp_stride, td_len, td_stride, _tot} = route_entry

        if max_tiles * 128 > 0xFFFF_FFFF do
          throw(:metal4_encode_unsupported)
        end

        kid =
          case {bits, s.type} do
            {4, {:bf, 16}} -> k_gather_qmm_w4g64_expert_bf16()
            {4, {:f, 16}} -> k_gather_qmm_w4g64_expert_f16()
            {3, {:bf, 16}} -> k_gather_qmm_w3_expert_bf16()
            {3, {:f, 16}} -> k_gather_qmm_w3_expert_f16()
            {6, {:bf, 16}} -> k_gather_qmm_w6_expert_bf16()
            {6, {:f, 16}} -> k_gather_qmm_w6_expert_f16()
          end

        w_arg = resolve_buf(s.w_id, arg_read(), ctx)

        if rem(arg_offset(w_arg), w_align) != 0 do
          throw(:metal4_encode_unsupported)
        end

        {base, _} = Map.fetch!(ctx.scratch, {:moe_route_tmp, s.route_id})
        sp_r = make_arg(space_scratch(), arg_read(), 0, base, sp_len)
        td_r = make_arg(space_scratch(), arg_read(), 0, base + sp_stride, td_len)
        nt_r = make_arg(space_scratch(), arg_read(), 0, base + sp_stride + td_stride, 4)

        x_mode_code =
          case s.x_mode do
            :broadcast_t -> 0
            :per_pair -> 1
            :lhs_indexed -> 2
          end

        args = [
          resolve_buf(s.x_id, arg_read(), ctx),
          w_arg,
          resolve_buf(s.s_id, arg_read(), ctx),
          if(s.has_bias?, do: resolve_buf(s.b_id, arg_read(), ctx), else: null_arg()),
          sp_r,
          td_r,
          nt_r,
          if(s.x_mode == :lhs_indexed,
            do: resolve_buf(s.lhs_idx_id, arg_read(), ctx),
            else: null_arg()
          ),
          resolve_buf(s.out_id, arg_write(), ctx)
        ]

        params =
          <<u32!(pairs)::unsigned-little-32, u32!(e)::unsigned-little-32,
            u32!(n)::unsigned-little-32, u32!(k)::unsigned-little-32,
            u32!(m_lhs)::unsigned-little-32, u32!(max(t_dim, 1))::unsigned-little-32,
            u32!(x_mode_code)::unsigned-little-32, bool_u32(s.has_bias?)::unsigned-little-32,
            bool_u32(s.lhs_idx_is_s32?)::unsigned-little-32, u32!(bm)::unsigned-little-32,
            u32!(max_tiles)::unsigned-little-32, u32!(pad0)::unsigned-little-32>>

        [
          pack_cmd(
            kid,
            no_inplace(),
            no_alias(),
            no_alias(),
            0,
            {max_tiles, ceil_div(n, 64), 1},
            {128, 1, 1},
            args,
            params
          )
        ]

      pairs > 256 ->
        throw(:metal4_encode_unsupported)

      s.x_mode == :broadcast_t and ceil_div(pairs, t_dim) > 8 ->
        throw(:metal4_encode_unsupported)

      true ->
        kid =
          case {bits, s.type} do
            {4, {:bf, 16}} -> k_gather_qmm_w4g64_dec_bf16()
            {4, {:f, 16}} -> k_gather_qmm_w4g64_dec_f16()
            {3, {:bf, 16}} -> k_gather_qmm_w3_dec_bf16()
            {3, {:f, 16}} -> k_gather_qmm_w3_dec_f16()
            {6, {:bf, 16}} -> k_gather_qmm_w6_dec_bf16()
            {6, {:f, 16}} -> k_gather_qmm_w6_dec_f16()
          end

        w_arg = resolve_buf(s.w_id, arg_read(), ctx)

        if rem(arg_offset(w_arg), w_align) != 0 do
          throw(:metal4_encode_unsupported)
        end

        x_mode_code =
          case s.x_mode do
            :broadcast_t -> 0
            :per_pair -> 1
            :lhs_indexed -> 2
          end

        {lanes_per_row, tg_x} = select_moe_decode_lanes(k, n)
        rows_per_tg = div(tg_x, lanes_per_row)
        gx = ceil_div(n, rows_per_tg)

        args = [
          resolve_buf(s.x_id, arg_read(), ctx),
          w_arg,
          resolve_buf(s.s_id, arg_read(), ctx),
          if(s.has_bias?, do: resolve_buf(s.b_id, arg_read(), ctx), else: null_arg()),
          resolve_buf(s.rhs_idx_id, arg_read(), ctx),
          if(s.x_mode == :lhs_indexed,
            do: resolve_buf(s.lhs_idx_id, arg_read(), ctx),
            else: null_arg()
          ),
          resolve_buf(s.out_id, arg_write(), ctx)
        ]

        params =
          <<u32!(pairs)::unsigned-little-32, u32!(e)::unsigned-little-32,
            u32!(n)::unsigned-little-32, u32!(k)::unsigned-little-32,
            u32!(m_lhs)::unsigned-little-32, u32!(max(t_dim, 1))::unsigned-little-32,
            u32!(x_mode_code)::unsigned-little-32, bool_u32(s.has_bias?)::unsigned-little-32,
            bool_u32(s.rhs_idx_is_s32?)::unsigned-little-32,
            bool_u32(s.lhs_idx_is_s32?)::unsigned-little-32,
            u32!(lanes_per_row)::unsigned-little-32, u32!(pad0)::unsigned-little-32>>

        [
          pack_cmd(
            kid,
            no_inplace(),
            no_alias(),
            no_alias(),
            0,
            {gx, pairs, 1},
            {tg_x, 1, 1},
            args,
            params
          )
        ]
    end
  end

  def encode_op({:gather_qmm_glu, s}, ctx) do
    m = eval_dim(s.m, ctx.dims)
    k_top = eval_dim(s.k_top, ctx.dims)
    e = eval_dim(s.e, ctx.dims)
    n = eval_dim(s.n, ctx.dims)
    k = eval_dim(s.k, ctx.dims)
    w_rows = eval_dim(s.w_rows, ctx.dims)
    bits = Map.get(s, :bits, 4)
    gs = Map.get(s, :group_size, 64)
    k_align = if bits == 4, do: 64, else: 32
    w_align = if bits == 4, do: 16, else: 4
    pad0 = if bits == 4, do: 0, else: gs
    route_entry = if bits == 4, do: Map.get(ctx.moe_routes, Map.get(s, :route_id)), else: nil

    cond do
      m <= 0 or k_top <= 0 or n <= 0 ->
        []

      e <= 0 or k <= 0 or rem(k, k_align) != 0 or rem(k, gs) != 0 ->
        throw(:metal4_encode_unsupported)

      match?({true, _, _, _, _, _, _, _}, route_entry) ->
        {true, bm, max_tiles, sp_len, sp_stride, td_len, td_stride, _tot} = route_entry

        if max_tiles * 128 > 0xFFFF_FFFF or m * k_top > max_i32() or k > max_i32() do
          throw(:metal4_encode_unsupported)
        end

        kid =
          case s.type do
            {:bf, 16} -> k_gather_qmm_w4g64_expert_glu_bf16()
            {:f, 16} -> k_gather_qmm_w4g64_expert_glu_f16()
          end

        gw_arg = resolve_buf(s.gate_w_id, arg_read(), ctx)

        if rem(arg_offset(gw_arg), 16) != 0 do
          throw(:metal4_encode_unsupported)
        end

        uw_arg =
          if s.paired? do
            arg = resolve_buf(s.up_w_id, arg_read(), ctx)

            if rem(arg_offset(arg), 16) != 0 do
              throw(:metal4_encode_unsupported)
            end

            arg
          else
            null_arg()
          end

        {base, _} = Map.fetch!(ctx.scratch, {:moe_route_tmp, s.route_id})
        sp_r = make_arg(space_scratch(), arg_read(), 0, base, sp_len)
        td_r = make_arg(space_scratch(), arg_read(), 0, base + sp_stride, td_len)
        nt_r = make_arg(space_scratch(), arg_read(), 0, base + sp_stride + td_stride, 4)

        case Map.get(ctx.moe_glu_split, s.id) do
          {true, buf_len, buf_stride, _tot} ->
            # On wide dies at bm=16 (M=9..383), concurrent 8-acc split gate/up NAX beats 16-acc fused GLU.
            {exp_kid, bin_kid} =
              case s.type do
                {:bf, 16} -> {k_gather_qmm_w4g64_expert_bf16(), k_elem_binary_bf16()}
                {:f, 16} -> {k_gather_qmm_w4g64_expert_f16(), k_elem_binary_f16()}
              end

            {tmp_base, _} = Map.fetch!(ctx.scratch, {:moe_glu_split_tmp, s.id})
            g_w = make_arg(space_scratch(), arg_write(), 0, tmp_base, buf_len)
            g_r = make_arg(space_scratch(), arg_read(), 0, tmp_base, buf_len)
            u_w = make_arg(space_scratch(), arg_write(), 0, tmp_base + buf_stride, buf_len)
            u_r = make_arg(space_scratch(), arg_read(), 0, tmp_base + buf_stride, buf_len)

            x_r = resolve_buf(s.x_id, arg_read(), ctx)
            gs_r = resolve_buf(s.gate_s_id, arg_read(), ctx)

            gb_r =
              if(s.has_bias?, do: resolve_buf(s.gate_b_id, arg_read(), ctx), else: null_arg())

            us_r = resolve_buf(s.up_s_id, arg_read(), ctx)
            ub_r = if(s.has_bias?, do: resolve_buf(s.up_b_id, arg_read(), ctx), else: null_arg())
            pairs = m * k_top

            exp_params =
              <<u32!(pairs)::unsigned-little-32, u32!(e)::unsigned-little-32,
                u32!(n)::unsigned-little-32, u32!(k)::unsigned-little-32,
                u32!(m)::unsigned-little-32, u32!(k_top)::unsigned-little-32,
                0::unsigned-little-32, bool_u32(s.has_bias?)::unsigned-little-32,
                0::unsigned-little-32, u32!(bm)::unsigned-little-32,
                u32!(max_tiles)::unsigned-little-32, 0::unsigned-little-32>>

            tot_elems = pairs * n

            bin_params =
              <<u32!(tot_elems)::unsigned-little-32, 6::unsigned-little-32, 0::unsigned-little-32,
                0::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32,
                0::unsigned-little-32, 0::unsigned-little-32>>

            {silu_a, silu_b} = if s.silu_on_up?, do: {u_r, g_r}, else: {g_r, u_r}

            [
              pack_cmd(
                exp_kid,
                no_inplace(),
                no_alias(),
                no_alias(),
                0,
                {max_tiles, ceil_div(n, 64), 1},
                {128, 1, 1},
                [x_r, gw_arg, gs_r, gb_r, sp_r, td_r, nt_r, null_arg(), g_w],
                exp_params
              ),
              pack_cmd(
                exp_kid,
                no_inplace(),
                no_alias(),
                no_alias(),
                0,
                {max_tiles, ceil_div(n, 64), 1},
                {128, 1, 1},
                [x_r, uw_arg, us_r, ub_r, sp_r, td_r, nt_r, null_arg(), u_w],
                exp_params
              ),
              pack_cmd(
                bin_kid,
                no_inplace(),
                no_alias(),
                no_alias(),
                0,
                {ceil_div(tot_elems, 256), 1, 1},
                {256, 1, 1},
                [silu_a, silu_b, resolve_buf(s.out_id, arg_write(), ctx)],
                bin_params
              )
            ]

          _ ->
            args = [
              resolve_buf(s.x_id, arg_read(), ctx),
              gw_arg,
              resolve_buf(s.gate_s_id, arg_read(), ctx),
              if(s.has_bias?, do: resolve_buf(s.gate_b_id, arg_read(), ctx), else: null_arg()),
              uw_arg,
              if(s.paired?, do: resolve_buf(s.up_s_id, arg_read(), ctx), else: null_arg()),
              if(s.paired? and s.has_bias?,
                do: resolve_buf(s.up_b_id, arg_read(), ctx),
                else: null_arg()
              ),
              sp_r,
              td_r,
              nt_r,
              resolve_buf(s.out_id, arg_write(), ctx)
            ]

            skip_gemv? = DarkFlameMaster.Metal4Plan.MoePeephole.wide_gpu_die?(ctx.gpu_core_count)
            nax_1x4? = skip_gemv? and bm == 16
            bn = if nax_1x4?, do: 64, else: 32

            flags =
              bit(s.silu_on_up?, 0) |||
                bit(Map.get(s, :round_step?, false), 1) |||
                bit(skip_gemv?, 2) |||
                bit(nax_1x4?, 3)

            params =
              <<u32!(m)::unsigned-little-32, u32!(k_top)::unsigned-little-32,
                u32!(e)::unsigned-little-32, u32!(n)::unsigned-little-32,
                u32!(k)::unsigned-little-32, u32!(w_rows)::unsigned-little-32,
                u32!(s.gate_off)::unsigned-little-32, u32!(s.up_off)::unsigned-little-32,
                bool_u32(s.has_bias?)::unsigned-little-32,
                bool_u32(s.paired?)::unsigned-little-32, u32!(flags)::unsigned-little-32,
                u32!(bm)::unsigned-little-32, u32!(max_tiles)::unsigned-little-32,
                0::unsigned-little-32>>

            [
              pack_cmd(
                kid,
                no_inplace(),
                no_alias(),
                no_alias(),
                0,
                {max_tiles, ceil_div(n, bn), 1},
                {128, 1, 1},
                args,
                params
              )
            ]
        end

      m > 8 ->
        throw(:metal4_encode_unsupported)

      true ->
        kid =
          case {bits, s.type} do
            {4, {:bf, 16}} -> k_gather_qmm_w4g64_glu_bf16()
            {4, {:f, 16}} -> k_gather_qmm_w4g64_glu_f16()
            {3, {:bf, 16}} -> k_gather_qmm_w3_glu_bf16()
            {3, {:f, 16}} -> k_gather_qmm_w3_glu_f16()
          end

        gw_arg = resolve_buf(s.gate_w_id, arg_read(), ctx)

        if rem(arg_offset(gw_arg), w_align) != 0 do
          throw(:metal4_encode_unsupported)
        end

        uw_arg =
          if s.paired? do
            arg = resolve_buf(s.up_w_id, arg_read(), ctx)

            if rem(arg_offset(arg), w_align) != 0 do
              throw(:metal4_encode_unsupported)
            end

            arg
          else
            null_arg()
          end

        {lanes_per_row, tg_x} = select_moe_decode_lanes(k, n)
        rows_per_tg = div(tg_x, lanes_per_row)
        gx = ceil_div(n, rows_per_tg)
        pairs = u32!(m * k_top)

        args = [
          resolve_buf(s.x_id, arg_read(), ctx),
          gw_arg,
          resolve_buf(s.gate_s_id, arg_read(), ctx),
          if(s.has_bias?, do: resolve_buf(s.gate_b_id, arg_read(), ctx), else: null_arg()),
          uw_arg,
          if(s.paired?, do: resolve_buf(s.up_s_id, arg_read(), ctx), else: null_arg()),
          if(s.paired? and s.has_bias?,
            do: resolve_buf(s.up_b_id, arg_read(), ctx),
            else: null_arg()
          ),
          resolve_buf(s.rhs_idx_id, arg_read(), ctx),
          resolve_buf(s.out_id, arg_write(), ctx)
        ]

        flags = bit(s.silu_on_up?, 0) ||| bit(Map.get(s, :round_step?, false), 1)

        params =
          <<u32!(m)::unsigned-little-32, u32!(k_top)::unsigned-little-32,
            u32!(e)::unsigned-little-32, u32!(n)::unsigned-little-32, u32!(k)::unsigned-little-32,
            u32!(w_rows)::unsigned-little-32, u32!(s.gate_off)::unsigned-little-32,
            u32!(s.up_off)::unsigned-little-32, bool_u32(s.has_bias?)::unsigned-little-32,
            bool_u32(s.paired?)::unsigned-little-32, bool_u32(s.idx_is_s32?)::unsigned-little-32,
            u32!(flags)::unsigned-little-32, u32!(lanes_per_row)::unsigned-little-32,
            u32!(pad0)::unsigned-little-32>>

        [
          pack_cmd(
            kid,
            no_inplace(),
            no_alias(),
            no_alias(),
            0,
            {gx, pairs, 1},
            {tg_x, 1, 1},
            args,
            params
          )
        ]
    end
  end

  def encode_op({:gather_qmm_combine, s}, ctx) do
    m = eval_dim(s.m, ctx.dims)
    k_top = eval_dim(s.k_top, ctx.dims)
    e = eval_dim(s.e, ctx.dims)
    n = eval_dim(s.n, ctx.dims)
    k = eval_dim(s.k, ctx.dims)
    bits = Map.get(s, :bits, 4)
    gs = Map.get(s, :group_size, 64)
    k_align = if bits == 4, do: 64, else: 32
    w_align = if bits == 4, do: 16, else: 4

    cond do
      m <= 0 or n <= 0 ->
        []

      m > 8 or k_top <= 0 or e <= 0 or k <= 0 or rem(k, k_align) != 0 or rem(k, gs) != 0 ->
        throw(:metal4_encode_unsupported)

      true ->
        {kid, kid_inpl_base} =
          case {bits, s.type} do
            {4, {:bf, 16}} ->
              {k_gather_qmm_w4g64_combine_bf16(), k_gather_qmm_w4g64_combine_bf16_inplace()}

            {4, {:f, 16}} ->
              {k_gather_qmm_w4g64_combine_f16(), k_gather_qmm_w4g64_combine_f16_inplace()}

            {3, {:bf, 16}} ->
              {k_gather_qmm_w3_combine_bf16(), k_gather_qmm_w3_combine_bf16_inplace()}

            {3, {:f, 16}} ->
              {k_gather_qmm_w3_combine_f16(), k_gather_qmm_w3_combine_f16_inplace()}
          end

        w_arg = resolve_buf(s.w_id, arg_read(), ctx)

        if rem(arg_offset(w_arg), w_align) != 0 do
          throw(:metal4_encode_unsupported)
        end

        has_res? = s.res_id != nil
        epilogue = if has_res?, do: 1, else: 0
        can_inpl? = has_res? and s.res_type == s.type
        rg_flags = pack_res_gate_flags(s)
        has_rg? = Map.get(s, :res_gate_mode, :none) != :none
        w_dtype = s.w_dtype
        res_dtype = if has_res?, do: cast_type_code(s.res_type), else: cast_type_code(s.type)

        if w_dtype not in [0, 1, 2] or res_dtype not in [0, 1, 2] do
          throw(:metal4_encode_unsupported)
        end

        {lanes_per_row, tg_x} = select_moe_decode_lanes(k, n)
        rows_per_tg = div(tg_x, lanes_per_row)
        gx = ceil_div(n, rows_per_tg)

        has_bias_field =
          if bits == 4,
            do: bool_u32(s.has_bias?),
            else: bool_u32(s.has_bias?) ||| encode_gsize_code(gs) <<< 1

        args = [
          resolve_buf(s.mid_id, arg_read(), ctx),
          w_arg,
          resolve_buf(s.s_id, arg_read(), ctx),
          if(s.has_bias?, do: resolve_buf(s.b_id, arg_read(), ctx), else: null_arg()),
          resolve_buf(s.rhs_idx_id, arg_read(), ctx),
          resolve_buf(s.w_route_id, arg_read(), ctx),
          if(has_res?, do: resolve_buf(s.res_id, arg_read(), ctx), else: null_arg()),
          resolve_buf(s.out_id, if(can_inpl?, do: arg_rw(), else: arg_write()), ctx),
          if(has_rg?, do: resolve_buf(s.res_gate_id, arg_read(), ctx), else: null_arg())
        ]

        params =
          <<u32!(m)::unsigned-little-32, u32!(k_top)::unsigned-little-32,
            u32!(e)::unsigned-little-32, u32!(n)::unsigned-little-32, u32!(k)::unsigned-little-32,
            u32!(has_bias_field)::unsigned-little-32, bool_u32(s.idx_is_s32?)::unsigned-little-32,
            u32!(w_dtype)::unsigned-little-32, u32!(res_dtype)::unsigned-little-32,
            u32!(epilogue)::unsigned-little-32, u32!(lanes_per_row)::unsigned-little-32,
            u32!(rg_flags)::unsigned-little-32>>

        [
          pack_cmd(
            kid,
            if(can_inpl?, do: kid_inpl_base, else: no_inplace()),
            if(can_inpl?, do: 6, else: no_alias()),
            if(can_inpl?, do: 7, else: no_alias()),
            if(can_inpl?, do: flag_null_alias_a_on_inpl(), else: 0),
            {gx, m, 1},
            {tg_x, 1, 1},
            args,
            params
          )
        ]
    end
  end

  def encode_op({:gather_qmm_combine_shared, s}, ctx) do
    m = eval_dim(s.m, ctx.dims)
    k_top = eval_dim(s.k_top, ctx.dims)
    e = eval_dim(s.e, ctx.dims)
    n = eval_dim(s.n, ctx.dims)
    k = eval_dim(s.k, ctx.dims)
    k_sh = eval_dim(s.k_sh, ctx.dims)
    bits = Map.get(s, :bits, 4)
    gs = Map.get(s, :group_size, 64)
    sh_bits = Map.get(s, :sh_bits, 4)
    sh_gs = Map.get(s, :sh_group_size, 64)
    k_align = if bits == 4, do: 64, else: 32
    w_align = if bits == 4, do: 16, else: 4
    has_hc? = Map.get(s, :has_hc?, false)
    hc_g = if has_hc?, do: eval_dim(s.hc_g, ctx.dims), else: 0

    cond do
      m <= 0 or n <= 0 ->
        []

      m > 8 or k_top <= 0 or e <= 0 or k <= 0 or rem(k, k_align) != 0 or rem(k, gs) != 0 or
        k_sh <= 0 or rem(k_sh, k_align) != 0 or rem(k_sh, sh_gs) != 0 ->
        throw(:metal4_encode_unsupported)

      has_hc? and (hc_g < 1 or hc_g > 64) ->
        throw(:metal4_encode_unsupported)

      true ->
        {kid, kid_inpl_base} =
          case {bits, s.type} do
            {4, {:bf, 16}} ->
              {k_gather_qmm_w4g64_combine_shared_bf16(),
               k_gather_qmm_w4g64_combine_shared_bf16_inplace()}

            {4, {:f, 16}} ->
              {k_gather_qmm_w4g64_combine_shared_f16(),
               k_gather_qmm_w4g64_combine_shared_f16_inplace()}

            {3, {:bf, 16}} ->
              {k_gather_qmm_w3_combine_shared_bf16(),
               k_gather_qmm_w3_combine_shared_bf16_inplace()}

            {3, {:f, 16}} ->
              {k_gather_qmm_w3_combine_shared_f16(), k_gather_qmm_w3_combine_shared_f16_inplace()}
          end

        w_arg = resolve_buf(s.w_id, arg_read(), ctx)
        sh_w_arg = resolve_buf(s.sh_w_id, arg_read(), ctx)

        if rem(arg_offset(w_arg), w_align) != 0 or rem(arg_offset(sh_w_arg), w_align) != 0 do
          throw(:metal4_encode_unsupported)
        end

        rg_flags = pack_res_gate_flags(Map.put(s, :res_id, :shared))
        has_rg? = Map.get(s, :res_gate_mode, :none) != :none
        w_dtype = s.w_dtype

        if w_dtype not in [0, 1, 2] do
          throw(:metal4_encode_unsupported)
        end

        {lanes_per_row, tg_x} = select_moe_decode_lanes(k, n)
        rows_per_tg = div(tg_x, lanes_per_row)
        gx = ceil_div(n, rows_per_tg)

        hc_act_mode = if has_hc?, do: s.hc_act_mode, else: 0
        hc_round_act? = has_hc? and s.hc_round_act?

        {hc_sdiv_u32, hc_smul_u32} =
          if has_hc? and hc_act_mode == 1 do
            {f32_bits(s.hc_scale_div), f32_bits(s.hc_scale_mul)}
          else
            {0, 0}
          end

        extra_flags =
          if bits == 4 do
            0
          else
            encode_gsize_code(gs) <<< 5 |||
              encode_bits_code(sh_bits) <<< 7 |||
              encode_gsize_code(sh_gs) <<< 9
          end

        flags =
          bit(s.has_bias?, 0) |||
            bit(s.sh_has_bias?, 1) |||
            bit(s.idx_is_s32?, 2) |||
            bit(has_hc?, 3) |||
            bit(hc_round_act?, 4) |||
            extra_flags

        args = [
          resolve_buf(s.mid_id, arg_read(), ctx),
          w_arg,
          resolve_buf(s.s_id, arg_read(), ctx),
          if(s.has_bias?, do: resolve_buf(s.b_id, arg_read(), ctx), else: null_arg()),
          resolve_buf(s.rhs_idx_id, arg_read(), ctx),
          resolve_buf(s.w_route_id, arg_read(), ctx),
          resolve_buf(s.sh_x_id, arg_read(), ctx),
          sh_w_arg,
          resolve_buf(s.sh_s_id, arg_read(), ctx),
          if(s.sh_has_bias?, do: resolve_buf(s.sh_b_id, arg_read(), ctx), else: null_arg()),
          if(has_rg?, do: resolve_buf(s.res_gate_id, arg_read(), ctx), else: null_arg()),
          if(has_hc?, do: resolve_buf(s.hc_base_id, arg_read(), ctx), else: null_arg()),
          if(has_hc?, do: resolve_buf(s.hc_scale_id, arg_read(), ctx), else: null_arg()),
          resolve_buf(s.out_id, if(has_hc?, do: arg_rw(), else: arg_write()), ctx)
        ]

        params =
          <<u32!(m)::unsigned-little-32, u32!(k_top)::unsigned-little-32,
            u32!(e)::unsigned-little-32, u32!(n)::unsigned-little-32, u32!(k)::unsigned-little-32,
            u32!(k_sh)::unsigned-little-32, u32!(flags)::unsigned-little-32,
            u32!(w_dtype)::unsigned-little-32, u32!(lanes_per_row)::unsigned-little-32,
            u32!(rg_flags)::unsigned-little-32, u32!(hc_g)::unsigned-little-32,
            u32!(if(has_hc?, do: s.hc_s_stride, else: 0))::unsigned-little-32,
            u32!(if(has_hc?, do: s.hc_s_off, else: 0))::unsigned-little-32,
            u32!(hc_act_mode)::unsigned-little-32, hc_sdiv_u32::unsigned-little-32,
            hc_smul_u32::unsigned-little-32>>

        [
          pack_cmd(
            kid,
            if(has_hc?, do: kid_inpl_base, else: no_inplace()),
            if(has_hc?, do: 11, else: no_alias()),
            if(has_hc?, do: 13, else: no_alias()),
            if(has_hc?, do: flag_null_alias_a_on_inpl(), else: 0),
            {gx, m, 1},
            {tg_x, 1, 1},
            args,
            params
          )
        ]
    end
  end

  defp encode_gsize_code(32), do: 0
  defp encode_gsize_code(64), do: 1
  defp encode_gsize_code(128), do: 2

  defp encode_bits_code(3), do: 0
  defp encode_bits_code(4), do: 1
  defp encode_bits_code(6), do: 2
  defp encode_bits_code(8), do: 3

  defp select_moe_decode_lanes(k, _n) do
    cond do
      k <= 256 -> {8, 64}
      k <= 512 -> {16, 64}
      true -> {32, 64}
    end
  end

  defp pack_res_gate_flags(s) do
    rg_mode =
      case Map.get(s, :res_gate_mode, :none) do
        :none -> 0
        :mul -> 1
        :sigmoid_mul -> 2
      end

    round_acc? = Map.get(s, :res_round_acc?, false)

    if round_acc? and is_nil(s.res_id) do
      throw(:metal4_encode_unsupported)
    end

    base_flags =
      if rg_mode == 0 do
        0
      else
        if is_nil(s.res_id) or is_nil(Map.get(s, :res_gate_id)) do
          throw(:metal4_encode_unsupported)
        end

        rg_dt = cast_type_code(Map.get(s, :res_gate_type))

        if rg_dt not in [0, 1, 2] do
          throw(:metal4_encode_unsupported)
        end

        rg_mode |||
          bit(Map.get(s, :res_gate_bcast?, false), 2) |||
          rg_dt <<< 3 |||
          bit(Map.get(s, :res_gate_round?, false), 5)
      end

    base_flags ||| bit(round_acc?, 6)
  end
end
