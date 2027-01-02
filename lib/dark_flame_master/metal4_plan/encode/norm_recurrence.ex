defmodule DarkFlameMaster.Metal4Plan.Encode.NormRecurrence do
  @moduledoc false

  import Bitwise
  import DarkFlameMaster.Metal4Plan.ABI

  import DarkFlameMaster.Metal4Plan.Liveness,
    only: [resolve_buf: 3, resolve_state_rw_arg: 2, encode_state_init_copies: 2]

  def encode_op({:rms_norm, s}, ctx) do
    rows = eval_dim(s.rows, ctx.dims)
    cols = eval_dim(s.cols, ctx.dims)

    if rows <= 0 or cols <= 0 do
      []
    else
      {kid, kid_inpl} =
        case s.type do
          {:bf, 16} -> {k_rms_norm_bf16(), k_rms_norm_bf16_inplace()}
          {:f, 16} -> {k_rms_norm_f16(), k_rms_norm_f16_inplace()}
          {:f, 32} -> {k_rms_norm_f32(), k_rms_norm_f32_inplace()}
        end

      args = [
        resolve_buf(s.in_id, arg_read(), ctx),
        if(s.gamma_id, do: resolve_buf(s.gamma_id, arg_read(), ctx), else: null_arg()),
        resolve_buf(s.out_id, arg_rw(), ctx)
      ]

      params =
        <<u32!(rows)::unsigned-little-32, u32!(cols)::unsigned-little-32,
          bool_u32(s.gamma_id != nil)::unsigned-little-32,
          bool_u32(s.cast_before_gamma?)::unsigned-little-32, f32_bits(s.eps)::unsigned-little-32,
          f32_bits(s.denom)::unsigned-little-32, f32_bits(s.gamma_shift)::unsigned-little-32,
          bool_u32(s.round_shift?)::unsigned-little-32>>

      [
        pack_cmd(
          kid,
          kid_inpl,
          0,
          2,
          flag_null_alias_a_on_inpl(),
          {rows, 1, 1},
          {256, 1, 1},
          args,
          params
        )
      ]
    end
  end

  def encode_op({:gated_group_mean, s}, ctx) do
    m = eval_dim(s.m, ctx.dims)
    g = eval_dim(s.g, ctx.dims)
    d = eval_dim(s.d, ctx.dims)

    if m <= 0 or g <= 0 or d <= 0 do
      []
    else
      kid =
        case s.type do
          {:bf, 16} -> k_gated_group_mean_bf16()
          {:f, 16} -> k_gated_group_mean_f16()
          {:f, 32} -> k_gated_group_mean_f32()
        end

      flags = bit(s.round_inter?, 0) ||| bit(s.out_mean?, 1)
      out_div_u32 = if s.out_mean?, do: f32_bits(g * 1.0), else: 0
      gx = ceil_div(ceil_div(d, 4), 128)
      gy = min(m, 65_535)

      args = [
        resolve_buf(s.w_id, arg_read(), ctx),
        resolve_buf(s.x_id, arg_read(), ctx),
        resolve_buf(s.out_id, arg_write(), ctx)
      ]

      params =
        <<u32!(m)::unsigned-little-32, u32!(g)::unsigned-little-32, u32!(d)::unsigned-little-32,
          u32!(flags)::unsigned-little-32, out_div_u32::unsigned-little-32, 0::unsigned-little-32,
          0::unsigned-little-32, 0::unsigned-little-32>>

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

  def encode_op({:bcast_gated_add, s}, ctx) do
    m = eval_dim(s.m, ctx.dims)
    g = eval_dim(s.g, ctx.dims)
    d = eval_dim(s.d, ctx.dims)

    if m <= 0 or g <= 0 or d <= 0 do
      []
    else
      {kid, kid_inpl} =
        case s.type do
          {:bf, 16} -> {k_bcast_gated_add_bf16(), k_bcast_gated_add_bf16_inplace()}
          {:f, 16} -> {k_bcast_gated_add_f16(), k_bcast_gated_add_f16_inplace()}
          {:f, 32} -> {k_bcast_gated_add_f32(), k_bcast_gated_add_f32_inplace()}
        end

      {sdiv_u32, smul_u32} =
        if s.act_mode == 1 do
          {f32_bits(s.scale_div), f32_bits(s.scale_mul)}
        else
          {0, 0}
        end

      flags = bit(s.round_act?, 0)
      gx = ceil_div(ceil_div(d, 4), 128)
      gy = min(m, 65_535)

      args = [
        resolve_buf(s.base_id, arg_read(), ctx),
        resolve_buf(s.src_id, arg_read(), ctx),
        resolve_buf(s.scale_id, arg_read(), ctx),
        resolve_buf(s.out_id, arg_rw(), ctx)
      ]

      params =
        <<u32!(m)::unsigned-little-32, u32!(g)::unsigned-little-32, u32!(d)::unsigned-little-32,
          u32!(s.s_stride)::unsigned-little-32, u32!(s.s_off)::unsigned-little-32,
          u32!(s.act_mode)::unsigned-little-32, sdiv_u32::unsigned-little-32,
          smul_u32::unsigned-little-32, u32!(flags)::unsigned-little-32, 0::unsigned-little-32,
          0::unsigned-little-32, 0::unsigned-little-32>>

      [
        pack_cmd(
          kid,
          kid_inpl,
          0,
          3,
          flag_null_alias_a_on_inpl(),
          {gx, gy, 1},
          {128, 1, 1},
          args,
          params
        )
      ]
    end
  end

  def encode_op({:bcast_gated_add_rms_norm, s}, ctx) do
    m = eval_dim(s.m, ctx.dims)
    g = eval_dim(s.g, ctx.dims)
    d = eval_dim(s.d, ctx.dims)

    cond do
      m <= 0 or g <= 0 or d <= 0 ->
        []

      m * g * 256 > max_u32() ->
        encode_op({:bcast_gated_add, s.orig_bga}, ctx) ++
          encode_op({:rms_norm_ex, s.orig_rne}, ctx)

      true ->
        {kid, kid_inpl} =
          case s.type do
            {:bf, 16} ->
              {k_bcast_gated_add_rms_norm_bf16(), k_bcast_gated_add_rms_norm_bf16_inplace()}

            {:f, 16} ->
              {k_bcast_gated_add_rms_norm_f16(), k_bcast_gated_add_rms_norm_f16_inplace()}

            {:f, 32} ->
              {k_bcast_gated_add_rms_norm_f32(), k_bcast_gated_add_rms_norm_f32_inplace()}
          end

        {sdiv_u32, smul_u32} =
          if s.act_mode == 1 do
            {f32_bits(s.scale_div), f32_bits(s.scale_mul)}
          else
            {0, 0}
          end

        has_gamma? = s.gamma_mode != :none

        gamma_groups =
          case s.gamma_mode do
            :none -> 0
            :per_group -> 1
            :full -> g
          end

        flags =
          bit(s.round_act?, 0) |||
            bit(has_gamma?, 1) |||
            bit(s.cast_before_gamma?, 2) |||
            bit(s.round_shift?, 3)

        args = [
          resolve_buf(s.base_id, arg_read(), ctx),
          resolve_buf(s.src_id, arg_read(), ctx),
          resolve_buf(s.scale_id, arg_read(), ctx),
          if(has_gamma?, do: resolve_buf(s.gamma_id, arg_read(), ctx), else: null_arg()),
          resolve_buf(s.h_out_id, arg_rw(), ctx),
          resolve_buf(s.norm_out_id, arg_write(), ctx)
        ]

        params =
          <<u32!(m)::unsigned-little-32, u32!(g)::unsigned-little-32, u32!(d)::unsigned-little-32,
            u32!(s.s_stride)::unsigned-little-32, u32!(s.s_off)::unsigned-little-32,
            u32!(s.act_mode)::unsigned-little-32, sdiv_u32::unsigned-little-32,
            smul_u32::unsigned-little-32, u32!(gamma_groups)::unsigned-little-32,
            f32_bits(s.eps)::unsigned-little-32, f32_bits(d * 1.0)::unsigned-little-32,
            f32_bits(s.gamma_shift)::unsigned-little-32, u32!(flags)::unsigned-little-32,
            0::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32>>

        [
          pack_cmd(
            kid,
            kid_inpl,
            0,
            4,
            flag_null_alias_a_on_inpl(),
            {u32!(m * g), 1, 1},
            {256, 1, 1},
            args,
            params
          )
        ]
    end
  end

  def encode_op({:causal_depthwise_conv1d, s}, ctx) do
    b = eval_dim(s.b, ctx.dims)
    t = eval_dim(s.t, ctx.dims)
    c = eval_dim(s.c, ctx.dims)
    tree_verify? = Map.get(s, :tree_verify_readonly?, false)
    commit_path? = Map.get(s, :commit_path_only?, false)

    copy_cmds =
      if not tree_verify? and s.state_rows > 0 do
        encode_state_init_copies([{s.state_in_id, s.state_out_id, s.state_bytes}], ctx)
      else
        []
      end

    if b <= 0 or t <= 0 or c <= 0 or (commit_path? and s.state_rows == 0) do
      copy_cmds
    else
      kid =
        case s.type do
          {:bf, 16} -> k_causal_depthwise_conv1d_bf16()
          {:f, 16} -> k_causal_depthwise_conv1d_f16()
          {:f, 32} -> k_causal_depthwise_conv1d_f32()
        end

      gx = ceil_div(u32!(b * c), 256)

      if commit_path? do
        max_accept = eval_dim(s.max_accept, ctx.dims)

        if s.state_rows > 1024 or max_accept <= 0 or max_accept > 32 do
          throw(:metal4_encode_unsupported)
        end

        args = [
          resolve_buf(s.x_id, arg_read(), ctx),
          null_arg(),
          null_arg(),
          resolve_buf(s.mask_id, arg_read(), ctx),
          resolve_state_rw_arg(s.state_out_id, ctx),
          null_arg()
        ]

        x_tok_stride = Map.get(s, :x_tok_stride, 0)
        x_off = Map.get(s, :x_off, 0)

        params =
          <<u32!(b)::unsigned-little-32, u32!(t)::unsigned-little-32, u32!(c)::unsigned-little-32,
            0::unsigned-little-32, 0::unsigned-little-32, 32::unsigned-little-32,
            u32!(x_tok_stride)::unsigned-little-32, u32!(x_off)::unsigned-little-32,
            0::unsigned-little-32, u32!(s.state_rows)::unsigned-little-32,
            u32!(max_accept)::unsigned-little-32, 0::unsigned-little-32>>

        conv_cmd =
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

        copy_cmds ++ [conv_cmd]
      else
        has_bias? = s.bias_id != nil
        has_mask? = not tree_verify? and s.mask_id != nil

        if has_mask? and (s.dil > 1024 or t * s.state_rows > 4_194_304) do
          throw(:metal4_encode_unsupported)
        end

        if tree_verify? and (t > 32 or s.dil > 1024) do
          throw(:metal4_encode_unsupported)
        end

        flags =
          bit(s.apply_silu?, 0) |||
            bit(has_bias?, 1) |||
            bit(has_mask?, 2) |||
            bit(s.round_conv?, 3) |||
            bit(tree_verify?, 4)

        state_arg =
          cond do
            s.state_rows == 0 -> null_arg()
            tree_verify? -> resolve_buf(s.state_in_id, arg_read(), ctx)
            true -> resolve_state_rw_arg(s.state_out_id, ctx)
          end

        args = [
          resolve_buf(s.x_id, arg_read(), ctx),
          resolve_buf(s.w_id, arg_read(), ctx),
          if(has_bias?, do: resolve_buf(s.bias_id, arg_read(), ctx), else: null_arg()),
          if(has_mask? or tree_verify?,
            do: resolve_buf(s.mask_id, arg_read(), ctx),
            else: null_arg()
          ),
          state_arg,
          resolve_buf(s.y_id, arg_write(), ctx)
        ]

        x_tok_stride = Map.get(s, :x_tok_stride, 0)
        x_off = Map.get(s, :x_off, 0)

        params =
          <<u32!(b)::unsigned-little-32, u32!(t)::unsigned-little-32, u32!(c)::unsigned-little-32,
            u32!(s.ksz)::unsigned-little-32, u32!(s.dil)::unsigned-little-32,
            u32!(flags)::unsigned-little-32, u32!(x_tok_stride)::unsigned-little-32,
            u32!(x_off)::unsigned-little-32, 0::unsigned-little-32,
            u32!(s.state_rows)::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32>>

        gy =
          if has_mask? or tree_verify? do
            1
          else
            min_tile = max(32, s.state_rows)
            max(1, div(t, min_tile))
          end

        conv_cmd =
          pack_cmd(
            kid,
            no_inplace(),
            no_alias(),
            no_alias(),
            0,
            {gx, gy, 1},
            {256, 1, 1},
            args,
            params
          )

        copy_cmds ++ [conv_cmd]
      end
    end
  end

  def encode_op({:rms_norm_ex, s}, ctx) do
    rows = eval_dim(s.rows, ctx.dims)
    cols = eval_dim(s.cols, ctx.dims)
    gsz = eval_dim(s.group_size, ctx.dims)

    if rows <= 0 or cols <= 0 do
      []
    else
      if gsz <= 0 or rem(cols, gsz) != 0 do
        throw(:metal4_encode_unsupported)
      end

      num_groups = div(cols, gsz)
      total_groups = u32!(rows * num_groups)

      gamma_groups =
        case s.gamma_mode do
          :none -> 0
          :per_group -> 1
          :full -> num_groups
        end

      has_gamma? = s.gamma_mode != :none
      has_gate? = s.gate_act != 0
      has_preadd? = s.has_preadd?

      {kid, kid_inpl} =
        case s.type do
          {:bf, 16} -> {k_rms_norm_ex_bf16(), k_rms_norm_ex_bf16_inplace()}
          {:f, 16} -> {k_rms_norm_ex_f16(), k_rms_norm_ex_f16_inplace()}
          {:f, 32} -> {k_rms_norm_ex_f32(), k_rms_norm_ex_f32_inplace()}
        end

      flags =
        bit(has_gamma?, 0) |||
          bit(s.cast_before_gamma?, 1) |||
          bit(s.round_shift?, 2) |||
          bit(has_preadd?, 3) |||
          bit(s.round_preadd?, 4) |||
          bit(s.round_before_gate?, 5)

      args = [
        resolve_buf(s.in_id, arg_read(), ctx),
        if(has_gamma?, do: resolve_buf(s.gamma_id, arg_read(), ctx), else: null_arg()),
        if(has_gate?, do: resolve_buf(s.gate_id, arg_read(), ctx), else: null_arg()),
        if(has_preadd?, do: resolve_buf(s.res_id, arg_read(), ctx), else: null_arg()),
        resolve_buf(s.out_id, arg_rw(), ctx)
      ]

      gate_row_stride = if has_gate?, do: Map.get(s, :gate_row_stride, 0), else: 0
      gate_off = if has_gate?, do: Map.get(s, :gate_off, 0), else: 0

      params =
        <<u32!(rows)::unsigned-little-32, u32!(cols)::unsigned-little-32,
          u32!(gsz)::unsigned-little-32, u32!(gamma_groups)::unsigned-little-32,
          u32!(flags)::unsigned-little-32, u32!(s.gate_act)::unsigned-little-32,
          f32_bits(s.eps)::unsigned-little-32, f32_bits(gsz * 1.0)::unsigned-little-32,
          f32_bits(s.gamma_shift)::unsigned-little-32, u32!(gate_row_stride)::unsigned-little-32,
          u32!(gate_off)::unsigned-little-32, 0::unsigned-little-32>>

      tg_x = if gsz <= 128, do: 32, else: 256

      [
        pack_cmd(
          kid,
          kid_inpl,
          0,
          4,
          flag_null_alias_a_on_inpl(),
          {total_groups, 1, 1},
          {tg_x, 1, 1},
          args,
          params
        )
      ]
    end
  end

  def encode_op({:gated_delta_step, s}, ctx) do
    b = eval_dim(s.b, ctx.dims)
    t = eval_dim(s.t, ctx.dims)
    hk = eval_dim(s.hk, ctx.dims)
    hv = eval_dim(s.hv, ctx.dims)
    dk = eval_dim(s.dk, ctx.dims)
    dv = eval_dim(s.dv, ctx.dims)

    copy_cmds = encode_state_init_copies([{s.state_in_id, s.state_out_id, s.state_bytes}], ctx)

    if b <= 0 or t <= 0 or hk <= 0 or hv <= 0 or dk <= 0 or dv <= 0 do
      copy_cmds
    else
      if rem(hv, hk) != 0 or dk < 32 or dk > 512 or rem(dk, 32) != 0 do
        throw(:metal4_encode_unsupported)
      end

      has_mask? = s.mask_id != nil
      gdn_2pass = Map.get(ctx.gdn_chunk, s.y_id, {false, 0, 0, 0, 0})

      {qk_rms_eps_u32, q_scale_u32, k_scale_u32} =
        if s.normalize_qk? do
          inv_scale = :math.pow(dk * 1.0, -0.5)

          {:ok, k_scale_bits} =
            case quantize_const_f32_bits(inv_scale, s.type) do
              {:ok, bits} -> {:ok, bits}
              :unsupported -> throw(:metal4_encode_unsupported)
            end

          {f32_bits(s.eps / (dk * 1.0)), f32_bits(1.0 / (dk * 1.0)), k_scale_bits}
        else
          {0, 0, 0}
        end

      base_flags =
        bit(s.normalize_qk?, 0) |||
          bit(s.decay_from_a?, 1) |||
          bit(s.beta_from_b?, 2) |||
          bit(s.beta_is_f32?, 3) |||
          bit(s.alog_is_f32?, 4)

      bhv = u32!(b * hv)

      case gdn_2pass do
        {true, num_chunks, kq_bytes, tm_bytes, _tot} ->
          {base_off, _cap} = Map.fetch!(ctx.scratch, {:gdn_chunk_tmp, s.y_id})
          kq_w = make_arg(space_scratch(), arg_write(), 0, base_off, kq_bytes)
          tm_w = make_arg(space_scratch(), arg_write(), 0, base_off + kq_bytes, tm_bytes)
          kq_r = make_arg(space_scratch(), arg_read(), 0, base_off, kq_bytes)
          tm_r = make_arg(space_scratch(), arg_read(), 0, base_off + kq_bytes, tm_bytes)

          {p1_kid, p2_kid} =
            case s.type do
              {:bf, 16} -> {k_gdn_precompute_bf16(), k_gdn_scan_bf16()}
              {:f, 16} -> {k_gdn_precompute_f16(), k_gdn_scan_f16()}
            end

          p1_args = [
            resolve_buf(s.q_id, arg_read(), ctx),
            resolve_buf(s.k_id, arg_read(), ctx),
            resolve_buf(s.g_or_a_id, arg_read(), ctx),
            resolve_buf(s.beta_or_b_id, arg_read(), ctx),
            if(s.a_log_id, do: resolve_buf(s.a_log_id, arg_read(), ctx), else: null_arg()),
            if(s.dt_bias_id, do: resolve_buf(s.dt_bias_id, arg_read(), ctx), else: null_arg()),
            kq_w,
            tm_w
          ]

          p1_params =
            <<u32!(b)::unsigned-little-32, u32!(t)::unsigned-little-32,
              u32!(hk)::unsigned-little-32, u32!(hv)::unsigned-little-32,
              u32!(dk)::unsigned-little-32, u32!(dv)::unsigned-little-32,
              u32!(base_flags)::unsigned-little-32, qk_rms_eps_u32::unsigned-little-32,
              q_scale_u32::unsigned-little-32, k_scale_u32::unsigned-little-32,
              u32!(Map.get(s, :q_tok_stride, 0))::unsigned-little-32,
              u32!(Map.get(s, :q_off, 0))::unsigned-little-32,
              u32!(Map.get(s, :k_tok_stride, 0))::unsigned-little-32,
              u32!(Map.get(s, :k_off, 0))::unsigned-little-32, 0::unsigned-little-32,
              0::unsigned-little-32, u32!(Map.get(s, :g_tok_stride, 0))::unsigned-little-32,
              u32!(Map.get(s, :g_off, 0))::unsigned-little-32,
              u32!(Map.get(s, :beta_tok_stride, 0))::unsigned-little-32,
              u32!(Map.get(s, :beta_off, 0))::unsigned-little-32>>

          p2_args = [
            kq_r,
            tm_r,
            resolve_buf(s.v_id, arg_read(), ctx),
            resolve_state_rw_arg(s.state_out_id, ctx),
            resolve_buf(s.y_id, arg_write(), ctx)
          ]

          p2_params =
            <<u32!(b)::unsigned-little-32, u32!(t)::unsigned-little-32,
              u32!(hk)::unsigned-little-32, u32!(hv)::unsigned-little-32,
              u32!(dk)::unsigned-little-32, u32!(dv)::unsigned-little-32, 0::unsigned-little-32,
              0::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32,
              0::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32,
              0::unsigned-little-32, u32!(Map.get(s, :v_tok_stride, 0))::unsigned-little-32,
              u32!(Map.get(s, :v_off, 0))::unsigned-little-32, 0::unsigned-little-32,
              0::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32>>

          p1_cmd =
            pack_cmd(
              p1_kid,
              no_inplace(),
              no_alias(),
              no_alias(),
              0,
              {u32!(num_chunks), u32!(b * hk), 1},
              {128, 1, 1},
              p1_args,
              p1_params
            )

          p2_cmd =
            pack_cmd(
              p2_kid,
              no_inplace(),
              no_alias(),
              no_alias(),
              0,
              {u32!(div(dv, 16)), bhv, 1},
              {64, 1, 1},
              p2_args,
              p2_params
            )

          copy_cmds ++ [p1_cmd, p2_cmd]

        _ ->
          # Single-token decode (T == 1) uses the 1-SG/row step kernel; multi-token
          # sequences (T >= 2, Dk == 128, Dv % 8 == 0, unmasked) use the packed kernel
          # (coalesced float4 8-row/SG for T < 16, chunked NAX block-solved for T >= 16).
          packed? = t >= 2 and dk == 128 and rem(dv, 8) == 0 and not has_mask?

          kid =
            case {packed?, s.type} do
              {true, {:bf, 16}} -> k_gated_delta_packed_bf16()
              {true, {:f, 16}} -> k_gated_delta_packed_f16()
              {true, {:f, 32}} -> k_gated_delta_packed_f32()
              {false, {:bf, 16}} -> k_gated_delta_step_bf16()
              {false, {:f, 16}} -> k_gated_delta_step_f16()
              {false, {:f, 32}} -> k_gated_delta_step_f32()
            end

          flags = base_flags ||| bit(has_mask?, 5) ||| bit(packed?, 6)

          args = [
            resolve_buf(s.q_id, arg_read(), ctx),
            resolve_buf(s.k_id, arg_read(), ctx),
            resolve_buf(s.v_id, arg_read(), ctx),
            resolve_buf(s.g_or_a_id, arg_read(), ctx),
            resolve_buf(s.beta_or_b_id, arg_read(), ctx),
            if(s.a_log_id, do: resolve_buf(s.a_log_id, arg_read(), ctx), else: null_arg()),
            if(s.dt_bias_id, do: resolve_buf(s.dt_bias_id, arg_read(), ctx), else: null_arg()),
            if(has_mask?, do: resolve_buf(s.mask_id, arg_read(), ctx), else: null_arg()),
            resolve_state_rw_arg(s.state_out_id, ctx),
            resolve_buf(s.y_id, arg_write(), ctx)
          ]

          params =
            <<u32!(b)::unsigned-little-32, u32!(t)::unsigned-little-32,
              u32!(hk)::unsigned-little-32, u32!(hv)::unsigned-little-32,
              u32!(dk)::unsigned-little-32, u32!(dv)::unsigned-little-32,
              u32!(flags)::unsigned-little-32, qk_rms_eps_u32::unsigned-little-32,
              q_scale_u32::unsigned-little-32, k_scale_u32::unsigned-little-32,
              u32!(Map.get(s, :q_tok_stride, 0))::unsigned-little-32,
              u32!(Map.get(s, :q_off, 0))::unsigned-little-32,
              u32!(Map.get(s, :k_tok_stride, 0))::unsigned-little-32,
              u32!(Map.get(s, :k_off, 0))::unsigned-little-32,
              u32!(Map.get(s, :v_tok_stride, 0))::unsigned-little-32,
              u32!(Map.get(s, :v_off, 0))::unsigned-little-32,
              u32!(Map.get(s, :g_tok_stride, 0))::unsigned-little-32,
              u32!(Map.get(s, :g_off, 0))::unsigned-little-32,
              u32!(Map.get(s, :beta_tok_stride, 0))::unsigned-little-32,
              u32!(Map.get(s, :beta_off, 0))::unsigned-little-32>>

          {gx, tg_x} =
            if packed? do
              {ceil_div(dv, 32), 128}
            else
              {ceil_div(dv, 4), 128}
            end

          gd_cmd =
            pack_cmd(
              kid,
              no_inplace(),
              no_alias(),
              no_alias(),
              0,
              {gx, bhv, 1},
              {tg_x, 1, 1},
              args,
              params
            )

          copy_cmds ++ [gd_cmd]
      end
    end
  end

  def encode_op({:gated_delta_step_norm, s}, ctx) do
    b = eval_dim(s.b, ctx.dims)
    hk = eval_dim(s.hk, ctx.dims)
    hv = eval_dim(s.hv, ctx.dims)
    dk = eval_dim(s.dk, ctx.dims)
    dv = eval_dim(s.dv, ctx.dims)

    copy_cmds = encode_state_init_copies([{s.state_in_id, s.state_out_id, s.state_bytes}], ctx)

    if b <= 0 or hk <= 0 or hv <= 0 or dk <= 0 or dv <= 0 do
      copy_cmds
    else
      if rem(hv, hk) != 0 or dk < 32 or dk > 256 or rem(dk, 32) != 0 or dv > 256 do
        throw(:metal4_encode_unsupported)
      end

      kid =
        case s.type do
          {:bf, 16} -> k_gated_delta_step_norm_bf16()
          {:f, 16} -> k_gated_delta_step_norm_f16()
          {:f, 32} -> k_gated_delta_step_norm_f32()
        end

      {qk_rms_eps_u32, q_scale_u32, k_scale_u32} =
        if s.normalize_qk? do
          inv_scale = :math.pow(dk * 1.0, -0.5)

          {:ok, k_scale_bits} =
            case quantize_const_f32_bits(inv_scale, s.type) do
              {:ok, bits} -> {:ok, bits}
              :unsupported -> throw(:metal4_encode_unsupported)
            end

          {f32_bits(s.gd_eps / (dk * 1.0)), f32_bits(1.0 / (dk * 1.0)), k_scale_bits}
        else
          {0, 0, 0}
        end

      gd_flags =
        bit(s.normalize_qk?, 0) |||
          bit(s.decay_from_a?, 1) |||
          bit(s.beta_from_b?, 2) |||
          bit(s.beta_is_f32?, 3) |||
          bit(s.alog_is_f32?, 4)

      has_gamma? = s.gamma_mode != :none
      has_gate? = s.gate_act != 0

      gamma_groups =
        case s.gamma_mode do
          :none -> 0
          :per_group -> 1
          :full -> hv
        end

      norm_flags =
        bit(has_gamma?, 0) |||
          bit(has_gamma? and s.cast_before_gamma?, 1) |||
          bit(has_gamma? and s.round_shift?, 2) |||
          bit(has_gate? and s.round_before_gate?, 3)

      args = [
        resolve_buf(s.q_id, arg_read(), ctx),
        resolve_buf(s.k_id, arg_read(), ctx),
        resolve_buf(s.v_id, arg_read(), ctx),
        resolve_buf(s.g_or_a_id, arg_read(), ctx),
        resolve_buf(s.beta_or_b_id, arg_read(), ctx),
        if(s.a_log_id, do: resolve_buf(s.a_log_id, arg_read(), ctx), else: null_arg()),
        if(s.dt_bias_id, do: resolve_buf(s.dt_bias_id, arg_read(), ctx), else: null_arg()),
        if(has_gamma?, do: resolve_buf(s.gamma_id, arg_read(), ctx), else: null_arg()),
        if(has_gate?, do: resolve_buf(s.gate_id, arg_read(), ctx), else: null_arg()),
        resolve_state_rw_arg(s.state_out_id, ctx),
        resolve_buf(s.out_id, arg_write(), ctx)
      ]

      gate_tok_stride = if has_gate?, do: Map.get(s, :gate_tok_stride, 0), else: 0
      gate_off = if has_gate?, do: Map.get(s, :gate_off, 0), else: 0

      params =
        <<u32!(b)::unsigned-little-32, u32!(hk)::unsigned-little-32, u32!(hv)::unsigned-little-32,
          u32!(dk)::unsigned-little-32, u32!(dv)::unsigned-little-32,
          u32!(gd_flags)::unsigned-little-32, qk_rms_eps_u32::unsigned-little-32,
          q_scale_u32::unsigned-little-32, k_scale_u32::unsigned-little-32,
          u32!(gamma_groups)::unsigned-little-32, u32!(norm_flags)::unsigned-little-32,
          u32!(s.gate_act)::unsigned-little-32, f32_bits(s.norm_eps)::unsigned-little-32,
          f32_bits(dv * 1.0)::unsigned-little-32,
          if(has_gamma?, do: f32_bits(s.gamma_shift), else: 0)::unsigned-little-32,
          u32!(Map.get(s, :q_tok_stride, 0))::unsigned-little-32,
          u32!(Map.get(s, :q_off, 0))::unsigned-little-32,
          u32!(Map.get(s, :k_tok_stride, 0))::unsigned-little-32,
          u32!(Map.get(s, :k_off, 0))::unsigned-little-32,
          u32!(Map.get(s, :v_tok_stride, 0))::unsigned-little-32,
          u32!(Map.get(s, :v_off, 0))::unsigned-little-32,
          u32!(Map.get(s, :g_tok_stride, 0))::unsigned-little-32,
          u32!(Map.get(s, :g_off, 0))::unsigned-little-32,
          u32!(Map.get(s, :beta_tok_stride, 0))::unsigned-little-32,
          u32!(Map.get(s, :beta_off, 0))::unsigned-little-32,
          u32!(gate_tok_stride)::unsigned-little-32, u32!(gate_off)::unsigned-little-32,
          0::unsigned-little-32>>

      bhv = u32!(b * hv)
      tg_x = if dv >= 64, do: 256, else: 128

      cmd =
        pack_cmd(
          kid,
          no_inplace(),
          no_alias(),
          no_alias(),
          0,
          {1, bhv, 1},
          {tg_x, 1, 1},
          args,
          params
        )

      copy_cmds ++ [cmd]
    end
  end

  def encode_op({:gated_delta_verify_tree, s}, ctx) do
    b = eval_dim(s.b, ctx.dims)
    m = eval_dim(s.m, ctx.dims)
    hk = eval_dim(s.hk, ctx.dims)
    hv = eval_dim(s.hv, ctx.dims)
    dk = eval_dim(s.dk, ctx.dims)
    dv = eval_dim(s.dv, ctx.dims)

    if b <= 0 or m <= 0 or hk <= 0 or hv <= 0 or dk <= 0 or dv <= 0 do
      []
    else
      if m > 32 or rem(hv, hk) != 0 or dk < 32 or dk > 512 or rem(dk, 32) != 0 do
        throw(:metal4_encode_unsupported)
      end

      kid =
        case s.type do
          {:bf, 16} -> k_gated_delta_verify_tree_bf16()
          {:f, 16} -> k_gated_delta_verify_tree_f16()
          {:f, 32} -> k_gated_delta_verify_tree_f32()
        end

      {qk_rms_eps_u32, q_scale_u32, k_scale_u32} =
        if s.normalize_qk? do
          inv_scale = :math.pow(dk * 1.0, -0.5)

          {:ok, k_scale_bits} =
            case quantize_const_f32_bits(inv_scale, s.type) do
              {:ok, bits} -> {:ok, bits}
              :unsupported -> throw(:metal4_encode_unsupported)
            end

          {f32_bits(s.eps / (dk * 1.0)), f32_bits(1.0 / (dk * 1.0)), k_scale_bits}
        else
          {0, 0, 0}
        end

      flags =
        bit(s.normalize_qk?, 0) |||
          bit(s.decay_from_a?, 1) |||
          bit(s.beta_from_b?, 2) |||
          bit(s.beta_is_f32?, 3) |||
          bit(s.alog_is_f32?, 4)

      args = [
        resolve_buf(s.q_id, arg_read(), ctx),
        resolve_buf(s.k_id, arg_read(), ctx),
        resolve_buf(s.v_id, arg_read(), ctx),
        resolve_buf(s.g_or_a_id, arg_read(), ctx),
        resolve_buf(s.beta_or_b_id, arg_read(), ctx),
        if(s.a_log_id, do: resolve_buf(s.a_log_id, arg_read(), ctx), else: null_arg()),
        if(s.dt_bias_id, do: resolve_buf(s.dt_bias_id, arg_read(), ctx), else: null_arg()),
        resolve_buf(s.parents_id, arg_read(), ctx),
        resolve_buf(s.state_in_id, arg_read(), ctx),
        resolve_buf(s.y_id, arg_write(), ctx),
        resolve_buf(s.delta_tape_id, arg_write(), ctx),
        resolve_buf(s.k_tape_id, arg_write(), ctx),
        resolve_buf(s.g_tape_id, arg_write(), ctx)
      ]

      params =
        <<u32!(b)::unsigned-little-32, u32!(m)::unsigned-little-32, u32!(hk)::unsigned-little-32,
          u32!(hv)::unsigned-little-32, u32!(dk)::unsigned-little-32,
          u32!(dv)::unsigned-little-32, u32!(flags)::unsigned-little-32,
          qk_rms_eps_u32::unsigned-little-32, q_scale_u32::unsigned-little-32,
          k_scale_u32::unsigned-little-32, u32!(Map.get(s, :q_tok_stride, 0))::unsigned-little-32,
          u32!(Map.get(s, :q_off, 0))::unsigned-little-32,
          u32!(Map.get(s, :k_tok_stride, 0))::unsigned-little-32,
          u32!(Map.get(s, :k_off, 0))::unsigned-little-32,
          u32!(Map.get(s, :v_tok_stride, 0))::unsigned-little-32,
          u32!(Map.get(s, :v_off, 0))::unsigned-little-32,
          u32!(Map.get(s, :g_tok_stride, 0))::unsigned-little-32,
          u32!(Map.get(s, :g_off, 0))::unsigned-little-32,
          u32!(Map.get(s, :beta_tok_stride, 0))::unsigned-little-32,
          u32!(Map.get(s, :beta_off, 0))::unsigned-little-32>>

      bhv = u32!(b * hv)
      dv_tile = if dk == 128 and m <= 16, do: 32, else: 4
      gx = ceil_div(dv, dv_tile)

      [
        pack_cmd(
          kid,
          no_inplace(),
          no_alias(),
          no_alias(),
          0,
          {gx, bhv, 1},
          {128, 1, 1},
          args,
          params
        )
      ]
    end
  end

  def encode_op({:gated_delta_commit_path, s}, ctx) do
    b = eval_dim(s.b, ctx.dims)
    m = eval_dim(s.m, ctx.dims)
    hk = eval_dim(s.hk, ctx.dims)
    hv = eval_dim(s.hv, ctx.dims)
    dk = eval_dim(s.dk, ctx.dims)
    dv = eval_dim(s.dv, ctx.dims)
    max_accept = eval_dim(s.max_accept, ctx.dims)

    copy_cmds = encode_state_init_copies([{s.state_in_id, s.state_out_id, s.state_bytes}], ctx)

    if b <= 0 or m <= 0 or hk <= 0 or hv <= 0 or dk <= 0 or dv <= 0 do
      copy_cmds
    else
      if m > 32 or max_accept <= 0 or max_accept > 32 or rem(hv, hk) != 0 or dk < 32 or dk > 512 or
           rem(dk, 32) != 0 do
        throw(:metal4_encode_unsupported)
      end

      kid =
        case s.type do
          {:bf, 16} -> k_gated_delta_commit_path_bf16()
          {:f, 16} -> k_gated_delta_commit_path_f16()
          {:f, 32} -> k_gated_delta_commit_path_f32()
        end

      args = [
        resolve_buf(s.k_tape_id, arg_read(), ctx),
        resolve_buf(s.delta_tape_id, arg_read(), ctx),
        resolve_buf(s.g_tape_id, arg_read(), ctx),
        resolve_buf(s.path_id, arg_read(), ctx),
        resolve_state_rw_arg(s.state_out_id, ctx)
      ]

      params =
        <<u32!(b)::unsigned-little-32, u32!(m)::unsigned-little-32, u32!(hk)::unsigned-little-32,
          u32!(hv)::unsigned-little-32, u32!(dk)::unsigned-little-32,
          u32!(dv)::unsigned-little-32, u32!(max_accept)::unsigned-little-32,
          0::unsigned-little-32>>

      bhv = u32!(b * hv)
      gx = ceil_div(dv, 4)

      cmd =
        pack_cmd(
          kid,
          no_inplace(),
          no_alias(),
          no_alias(),
          0,
          {gx, bhv, 1},
          {128, 1, 1},
          args,
          params
        )

      copy_cmds ++ [cmd]
    end
  end
end
