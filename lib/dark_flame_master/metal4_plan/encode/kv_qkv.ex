defmodule DarkFlameMaster.Metal4Plan.Encode.KvQkv do
  @moduledoc false

  import Bitwise
  import DarkFlameMaster.Metal4Plan.ABI

  import DarkFlameMaster.Metal4Plan.Liveness,
    only: [
      resolve_buf: 3,
      resolve_state_rw_arg: 2,
      encode_state_init_copies: 2,
      encode_copy_cmd: 3
    ]

  def encode_op({:qkv_post, s}, ctx) do
    q_rows = eval_dim(s.q_rows, ctx.dims)
    kv_size = eval_dim(s.kv_size, ctx.dims)
    kv_rows = if kv_size > 0, do: eval_dim(s.k_rows, ctx.dims), else: 0
    total_rows = q_rows + 2 * kv_rows
    kv_bytes = eval_dim(s.kv_bytes, ctx.dims)

    copy_cmds =
      if kv_bytes > 0 do
        [
          encode_copy_cmd(
            resolve_buf(s.k_target, arg_read(), ctx),
            resolve_buf(s.k_out, arg_write(), ctx),
            kv_bytes
          ),
          encode_copy_cmd(
            resolve_buf(s.v_target, arg_read(), ctx),
            resolve_buf(s.v_out, arg_write(), ctx),
            kv_bytes
          )
        ]
      else
        []
      end

    if total_rows <= 0 do
      copy_cmds
    else
      kid =
        case s.type do
          {:bf, 16} -> k_qkv_post_bf16()
          {:f, 16} -> k_qkv_post_f16()
          {:f, 32} -> k_qkv_post_f32()
        end

      static_tbase =
        Enum.reduce(s.scatter.statics, 0, fn {v_e, td_e, sd_e, st_e}, acc ->
          v = eval_dim(v_e, ctx.dims)
          td = eval_dim(td_e, ctx.dims)
          sd = eval_dim(sd_e, ctx.dims)
          st = eval_dim(st_e, ctx.dims)
          clamped = min(max(v, 0), max(0, td - sd))
          acc + clamped * st
        end)

      {has_dyn?, dyn_id, dyn_stride, dyn_max, dyn_s32?} =
        case s.scatter.dyn do
          nil ->
            {false, nil, 0, 0, false}

          d ->
            td = eval_dim(d.td, ctx.dims)
            sd = eval_dim(d.sd, ctx.dims)
            {true, d.id, eval_dim(d.stride, ctx.dims), max(0, td - sd), d.is_s32?}
        end

      flags =
        bit(s.q_norm_denom != nil, 0) |||
          bit(s.k_norm_denom != nil, 1) |||
          bit(s.q_norm_gamma != nil, 2) |||
          bit(s.k_norm_gamma != nil, 3) |||
          bit(s.q_cbg? and s.type in [{:f, 16}, {:bf, 16}], 4) |||
          bit(s.k_cbg? and s.type in [{:f, 16}, {:bf, 16}], 5) |||
          bit(s.cs_full?, 6) |||
          bit(s.cos_last_unit?, 7) |||
          bit(s.sin_last_unit?, 8) |||
          bit(s.k_slice_out != nil, 9) |||
          bit(s.v_slice_out != nil, 10) |||
          bit(has_dyn?, 11) |||
          bit(dyn_s32?, 12)

      q_inv_denom =
        if s.q_norm_denom != nil do
          if s.q_norm_denom == 0, do: throw(:metal4_encode_unsupported)
          1.0 / (s.q_norm_denom * 1.0)
        else
          1.0
        end

      k_inv_denom =
        if s.k_norm_denom != nil do
          if s.k_norm_denom == 0, do: throw(:metal4_encode_unsupported)
          1.0 / (s.k_norm_denom * 1.0)
        else
          1.0
        end

      q_eps = if s.q_norm_eps != nil, do: s.q_norm_eps * 1.0, else: 0.0
      k_eps = if s.k_norm_eps != nil, do: s.k_norm_eps * 1.0, else: 0.0

      args = [
        resolve_buf(s.q_input, arg_read(), ctx),
        resolve_buf(s.k_input, arg_read(), ctx),
        resolve_buf(s.v_input, arg_read(), ctx),
        resolve_buf(s.cos, arg_read(), ctx),
        resolve_buf(s.sin, arg_read(), ctx),
        resolve_buf(s.q_out, arg_write(), ctx),
        resolve_buf(s.k_out, arg_write(), ctx),
        resolve_buf(s.v_out, arg_write(), ctx),
        if(s.q_norm_gamma, do: resolve_buf(s.q_norm_gamma, arg_read(), ctx), else: null_arg()),
        if(s.k_norm_gamma, do: resolve_buf(s.k_norm_gamma, arg_read(), ctx), else: null_arg()),
        if(s.k_slice_out, do: resolve_buf(s.k_slice_out, arg_write(), ctx), else: null_arg()),
        if(s.v_slice_out, do: resolve_buf(s.v_slice_out, arg_write(), ctx), else: null_arg()),
        if(dyn_id, do: resolve_buf(dyn_id, arg_read(), ctx), else: null_arg())
      ]

      k_seq_dim = eval_dim(s.k_seq_dim, ctx.dims)

      params =
        <<u32!(s.half)::unsigned-little-32, u32!(q_rows)::unsigned-little-32,
          u32!(kv_rows)::unsigned-little-32, u32!(flags)::unsigned-little-32,
          u32!(eval_dim(s.q_slice_stride, ctx.dims))::unsigned-little-32,
          u32!(eval_dim(s.q_slice_off, ctx.dims))::unsigned-little-32,
          u32!(eval_dim(s.q_slice_heads, ctx.dims))::unsigned-little-32,
          u32!(eval_dim(s.k_slice_stride, ctx.dims))::unsigned-little-32,
          u32!(eval_dim(s.k_slice_off, ctx.dims))::unsigned-little-32,
          u32!(eval_dim(s.k_slice_heads, ctx.dims))::unsigned-little-32,
          u32!(eval_dim(s.v_slice_stride, ctx.dims))::unsigned-little-32,
          u32!(eval_dim(s.v_slice_off, ctx.dims))::unsigned-little-32,
          u32!(eval_dim(s.v_slice_heads, ctx.dims))::unsigned-little-32,
          f32_bits(q_eps)::unsigned-little-32, f32_bits(q_inv_denom)::unsigned-little-32,
          f32_bits(k_eps)::unsigned-little-32, f32_bits(k_inv_denom)::unsigned-little-32,
          u32!(eval_dim(s.seq_dim, ctx.dims))::unsigned-little-32,
          u32!(eval_dim(s.hq_dim, ctx.dims))::unsigned-little-32,
          u32!(eval_dim(s.hkv_dim, ctx.dims))::unsigned-little-32,
          u32!(eval_dim(s.cos_sb, ctx.dims))::unsigned-little-32,
          u32!(eval_dim(s.cos_ss, ctx.dims))::unsigned-little-32,
          u32!(eval_dim(s.cos_sh, ctx.dims))::unsigned-little-32,
          u32!(eval_dim(s.sin_sb, ctx.dims))::unsigned-little-32,
          u32!(eval_dim(s.sin_ss, ctx.dims))::unsigned-little-32,
          u32!(eval_dim(s.sin_sh, ctx.dims))::unsigned-little-32,
          u64!(static_tbase)::unsigned-little-64, u64!(dyn_stride)::unsigned-little-64,
          u32!(dyn_max)::unsigned-little-32, u32!(k_seq_dim)::unsigned-little-32>>

      gx = ceil_div(u32!(total_rows), 4)

      qkv_cmd =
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

      copy_cmds ++ [qkv_cmd]
    end
  end

  def encode_op({:qkv_post_ex, s}, ctx) do
    b = eval_dim(s.b, ctx.dims)
    t = eval_dim(s.t, ctx.dims)
    cap = eval_dim(s.capacity, ctx.dims)

    copy_cmds =
      encode_state_init_copies(
        [
          {s.k_cache_in_id, s.k_cache_out_id, s.kv_bytes},
          {s.v_cache_in_id, s.v_cache_out_id, s.kv_bytes}
        ],
        ctx
      )

    if b <= 0 or t <= 0 or cap <= 0 do
      copy_cmds
    else
      pos_static = eval_dim(s.pos_static, ctx.dims)
      pos_tree_depths? = Map.get(s, :pos_tree_depths?, false)

      if t > cap or (s.pos_id == nil and (pos_static < 0 or pos_static + t > cap)) or
           (pos_tree_depths? and eval_dim(s.pos_len, ctx.dims) != 1 + t) do
        throw(:metal4_encode_unsupported)
      end

      kid =
        case s.type do
          {:bf, 16} -> k_qkv_post_ex_bf16()
          {:f, 16} -> k_qkv_post_ex_f16()
          {:f, 32} -> k_qkv_post_ex_f32()
        end

      has_q_gam? = s.q_gam_id != nil
      has_k_gam? = s.k_gam_id != nil
      has_pos_buf? = s.pos_id != nil

      flags =
        bit(s.q_norm?, 0) |||
          bit(s.k_norm?, 1) |||
          bit(has_q_gam?, 2) |||
          bit(has_k_gam?, 3) |||
          bit(s.q_cbg? and has_q_gam?, 4) |||
          bit(s.k_cbg? and has_k_gam?, 5) |||
          bit(s.has_gate?, 6) |||
          bit(s.q_bshd?, 7) |||
          bit(s.kv_bshd?, 8) |||
          bit(has_pos_buf?, 9) |||
          bit(has_pos_buf? and s.pos_is_s32?, 10) |||
          bit(s.round_shift?, 11) |||
          bit(s.traditional?, 12) |||
          bit(has_pos_buf? and pos_tree_depths?, 13)

      log2_theta_bits = if s.rotary_dim > 0, do: f32_bits(:math.log2(s.rope_theta)), else: 0
      rope_scale_bits = if s.rotary_dim > 0, do: f32_bits(s.rope_scale), else: 0

      args = [
        resolve_buf(s.q_in_id, arg_read(), ctx),
        resolve_buf(s.k_in_id, arg_read(), ctx),
        resolve_buf(s.v_in_id, arg_read(), ctx),
        if(has_q_gam?, do: resolve_buf(s.q_gam_id, arg_read(), ctx), else: null_arg()),
        if(has_k_gam?, do: resolve_buf(s.k_gam_id, arg_read(), ctx), else: null_arg()),
        if(has_pos_buf?, do: resolve_buf(s.pos_id, arg_read(), ctx), else: null_arg()),
        resolve_buf(s.q_out_id, arg_write(), ctx),
        if(s.has_gate?, do: resolve_buf(s.gate_out_id, arg_write(), ctx), else: null_arg()),
        resolve_state_rw_arg(s.k_cache_out_id, ctx),
        resolve_state_rw_arg(s.v_cache_out_id, ctx)
      ]

      params =
        <<u32!(b)::unsigned-little-32, u32!(t)::unsigned-little-32,
          u32!(s.h_q)::unsigned-little-32, u32!(s.h_kv)::unsigned-little-32,
          u32!(s.d)::unsigned-little-32, u32!(s.rotary_dim)::unsigned-little-32,
          u32!(cap)::unsigned-little-32, u32!(pos_static)::unsigned-little-32,
          u32!(s.q_tok_stride)::unsigned-little-32, u32!(s.q_off)::unsigned-little-32,
          u32!(s.q_head_stride)::unsigned-little-32, u32!(s.k_tok_stride)::unsigned-little-32,
          u32!(s.k_off)::unsigned-little-32, u32!(s.v_tok_stride)::unsigned-little-32,
          u32!(s.v_off)::unsigned-little-32, u32!(flags)::unsigned-little-32,
          f32_bits(s.q_eps)::unsigned-little-32, f32_bits(s.k_eps)::unsigned-little-32,
          f32_bits(s.q_gamma_shift)::unsigned-little-32,
          f32_bits(s.k_gamma_shift)::unsigned-little-32, log2_theta_bits::unsigned-little-32,
          rope_scale_bits::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32>>

      tot_rows = u32!(b * t * (s.h_q + 2 * s.h_kv))
      gx = ceil_div(tot_rows, 4)

      cmd =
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

      copy_cmds ++ [cmd]
    end
  end

  def encode_op({:key_compress_append, s}, ctx) do
    b = eval_dim(s.b, ctx.dims)
    t = eval_dim(s.t, ctx.dims)
    cap = eval_dim(s.capacity, ctx.dims)

    copy_cmds =
      encode_state_init_copies(
        [
          {s.raw_cache_in_id, s.raw_cache_out_id, s.cache_bytes},
          {s.block_cache_in_id, s.block_cache_out_id, s.cache_bytes}
        ],
        ctx
      )

    if b <= 0 or t <= 0 or cap <= 0 do
      copy_cmds
    else
      pos_static = eval_dim(s.pos_static, ctx.dims)
      pos_tree_depths? = Map.get(s, :pos_tree_depths?, false)

      if t > cap or (s.pos_id == nil and (pos_static < 0 or pos_static + t > cap)) or
           (pos_tree_depths? and eval_dim(s.pos_len, ctx.dims) != 1 + t) do
        throw(:metal4_encode_unsupported)
      end

      kid =
        case s.type do
          {:bf, 16} -> k_key_compress_append_bf16()
          {:f, 16} -> k_key_compress_append_f16()
          {:f, 32} -> k_key_compress_append_f32()
        end

      has_gam? = s.k_gam_id != nil
      has_pos_buf? = s.pos_id != nil

      flags =
        bit(s.k_norm?, 0) |||
          bit(has_gam?, 1) |||
          bit(s.cbg? and has_gam?, 2) |||
          bit(has_pos_buf?, 3) |||
          bit(has_pos_buf? and s.pos_is_s32?, 4) |||
          bit(s.round_shift?, 5) |||
          bit(s.traditional?, 6) |||
          bit(has_pos_buf? and pos_tree_depths?, 7)

      eps_bits = if s.k_norm?, do: f32_bits(s.eps), else: 0
      gshift_bits = if s.k_norm?, do: f32_bits(s.gamma_shift), else: 0
      log2_theta_bits = if s.rotary_dim > 0, do: f32_bits(:math.log2(s.rope_theta)), else: 0
      rope_scale_bits = if s.rotary_dim > 0, do: f32_bits(s.rope_scale), else: 0

      args = [
        resolve_buf(s.raw_k_id, arg_read(), ctx),
        if(has_gam?, do: resolve_buf(s.k_gam_id, arg_read(), ctx), else: null_arg()),
        if(has_pos_buf?, do: resolve_buf(s.pos_id, arg_read(), ctx), else: null_arg()),
        resolve_state_rw_arg(s.raw_cache_out_id, ctx),
        resolve_state_rw_arg(s.block_cache_out_id, ctx)
      ]

      params =
        <<u32!(b)::unsigned-little-32, u32!(t)::unsigned-little-32, u32!(s.d)::unsigned-little-32,
          u32!(s.rotary_dim)::unsigned-little-32, u32!(s.compress_ratio)::unsigned-little-32,
          u32!(cap)::unsigned-little-32, u32!(pos_static)::unsigned-little-32,
          u32!(s.raw_tok_stride)::unsigned-little-32, u32!(s.raw_off)::unsigned-little-32,
          u32!(flags)::unsigned-little-32, eps_bits::unsigned-little-32,
          gshift_bits::unsigned-little-32, log2_theta_bits::unsigned-little-32,
          rope_scale_bits::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32>>

      bt = u32!(b * t)

      cmd =
        pack_cmd(
          kid,
          no_inplace(),
          no_alias(),
          no_alias(),
          0,
          {bt, 1, 1},
          {32, 1, 1},
          args,
          params
        )

      copy_cmds ++ [cmd]
    end
  end

  def encode_op({:block_sparse_select, s}, ctx) do
    b = eval_dim(s.b, ctx.dims)
    t = eval_dim(s.t, ctx.dims)
    cap = eval_dim(s.capacity, ctx.dims)
    pos_static = eval_dim(s.pos_static, ctx.dims)

    cond do
      b <= 0 or t <= 0 ->
        []

      cap < s.compress_ratio or (s.pos_id == nil and pos_static < 0) ->
        throw(:metal4_encode_unsupported)

      true ->
        {max_blocks, sc_len} = Map.fetch!(ctx.block_scores, s.out_id)
        if max_blocks <= 0, do: throw(:metal4_encode_unsupported)

        {sc_base, _} = Map.fetch!(ctx.scratch, {:block_score_tmp, s.out_id})
        sc_w = make_arg(space_scratch(), arg_write(), 0, sc_base, sc_len)
        sc_r = make_arg(space_scratch(), arg_read(), 0, sc_base, sc_len)

        score_kid =
          case s.type do
            {:bf, 16} -> k_block_score_relu_bf16()
            {:f, 16} -> k_block_score_relu_f16()
            {:f, 32} -> k_block_score_relu_f32()
          end

        has_gam? = s.q_gam_id != nil
        has_pos_buf? = s.pos_id != nil
        pos_arg = if(has_pos_buf?, do: resolve_buf(s.pos_id, arg_read(), ctx), else: null_arg())

        score_flags =
          bit(s.q_norm?, 0) |||
            bit(has_gam?, 1) |||
            bit(s.cbg? and has_gam?, 2) |||
            bit(has_pos_buf?, 3) |||
            bit(has_pos_buf? and s.pos_is_s32?, 4) |||
            bit(s.round_shift?, 5) |||
            bit(s.traditional?, 6)

        eps_bits = if s.q_norm?, do: f32_bits(s.eps), else: 0
        gshift_bits = if s.q_norm?, do: f32_bits(s.gamma_shift), else: 0
        log2_theta_bits = if s.rotary_dim > 0, do: f32_bits(:math.log2(s.rope_theta)), else: 0
        rope_scale_bits = if s.rotary_dim > 0, do: f32_bits(s.rope_scale), else: 0

        score_args = [
          resolve_buf(s.q_id, arg_read(), ctx),
          if(has_gam?, do: resolve_buf(s.q_gam_id, arg_read(), ctx), else: null_arg()),
          resolve_buf(s.block_cache_id, arg_read(), ctx),
          pos_arg,
          sc_w
        ]

        score_params =
          <<u32!(b)::unsigned-little-32, u32!(t)::unsigned-little-32,
            u32!(s.h_idx)::unsigned-little-32, u32!(s.d_idx)::unsigned-little-32,
            u32!(s.rotary_dim)::unsigned-little-32, u32!(s.compress_ratio)::unsigned-little-32,
            u32!(s.block_topk)::unsigned-little-32, u32!(s.budget)::unsigned-little-32,
            u32!(cap)::unsigned-little-32, u32!(max_blocks)::unsigned-little-32,
            u32!(pos_static)::unsigned-little-32, u32!(s.q_tok_stride)::unsigned-little-32,
            u32!(s.q_off)::unsigned-little-32, u32!(score_flags)::unsigned-little-32,
            eps_bits::unsigned-little-32, gshift_bits::unsigned-little-32,
            log2_theta_bits::unsigned-little-32, rope_scale_bits::unsigned-little-32,
            0::unsigned-little-32, 0::unsigned-little-32>>

        bt = u32!(b * t)
        gx_score = ceil_div(max_blocks, 32)

        topk_flags =
          bit(has_pos_buf?, 0) |||
            bit(has_pos_buf? and s.pos_is_s32?, 1)

        topk_args = [
          sc_r,
          pos_arg,
          resolve_buf(s.out_id, arg_write(), ctx)
        ]

        topk_params =
          <<u32!(b)::unsigned-little-32, u32!(t)::unsigned-little-32,
            u32!(s.compress_ratio)::unsigned-little-32, u32!(s.block_topk)::unsigned-little-32,
            u32!(s.budget)::unsigned-little-32, u32!(cap)::unsigned-little-32,
            u32!(max_blocks)::unsigned-little-32, u32!(pos_static)::unsigned-little-32,
            u32!(topk_flags)::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32,
            0::unsigned-little-32>>

        [
          pack_cmd(
            score_kid,
            no_inplace(),
            no_alias(),
            no_alias(),
            0,
            {gx_score, bt, 1},
            {128, 1, 1},
            score_args,
            score_params
          ),
          pack_cmd(
            k_topk_select_large_f32(),
            no_inplace(),
            no_alias(),
            no_alias(),
            0,
            {bt, 1, 1},
            {256, 1, 1},
            topk_args,
            topk_params
          )
        ]
    end
  end

  def encode_op({:kv_compact_path, s}, ctx) do
    b = eval_dim(s.b, ctx.dims)
    h_kv = eval_dim(s.h_kv, ctx.dims)
    cap = eval_dim(s.capacity, ctx.dims)
    d = eval_dim(s.d, ctx.dims)
    max_tree = eval_dim(s.max_tree, ctx.dims)

    copy_pairs =
      [{s.k_cache_in_id, s.k_cache_out_id, s.cache_bytes}] ++
        if(s.has_v?, do: [{s.v_cache_in_id, s.v_cache_out_id, s.cache_bytes}], else: [])

    copy_cmds = encode_state_init_copies(copy_pairs, ctx)

    if b <= 0 or h_kv <= 0 or cap <= 0 or d <= 0 do
      copy_cmds
    else
      pos_static = eval_dim(s.pos_static, ctx.dims)
      accept_static = eval_dim(s.accept_static, ctx.dims)

      if max_tree < 1 or max_tree > 32 or
           (s.pos_id == nil and pos_static < 0) or
           (s.len_id == nil and (accept_static < 0 or accept_static > max_tree)) do
        throw(:metal4_encode_unsupported)
      end

      if s.len_id == nil and accept_static == 0 do
        copy_cmds
      else
        kid =
          case s.type do
            {:bf, 16} -> k_kv_compact_path_bf16()
            {:f, 16} -> k_kv_compact_path_f16()
            {:f, 32} -> k_kv_compact_path_f32()
          end

        has_pos_buf? = s.pos_id != nil
        has_len_buf? = s.len_id != nil

        flags =
          bit(s.kv_bshd?, 0) |||
            bit(s.has_v?, 1) |||
            bit(has_pos_buf?, 2) |||
            bit(has_pos_buf? and s.pos_is_s32?, 3) |||
            bit(has_len_buf?, 4) |||
            bit(has_len_buf? and s.len_is_s32?, 5) |||
            bit(s.path_type == {:u, 32}, 6) |||
            bit(s.path_type == {:s, 64}, 7)

        args = [
          if(has_pos_buf?, do: resolve_buf(s.pos_id, arg_read(), ctx), else: null_arg()),
          resolve_buf(s.path_id, arg_read(), ctx),
          if(has_len_buf?, do: resolve_buf(s.len_id, arg_read(), ctx), else: null_arg()),
          resolve_state_rw_arg(s.k_cache_out_id, ctx),
          if(s.has_v?, do: resolve_state_rw_arg(s.v_cache_out_id, ctx), else: null_arg())
        ]

        params =
          <<u32!(b)::unsigned-little-32, u32!(h_kv)::unsigned-little-32,
            u32!(cap)::unsigned-little-32, u32!(d)::unsigned-little-32,
            u32!(max_tree)::unsigned-little-32, u32!(pos_static)::unsigned-little-32,
            u32!(accept_static)::unsigned-little-32, u32!(flags)::unsigned-little-32>>

        gx = ceil_div(u32!(d), 128)
        gy = u32!(b * h_kv * if(s.has_v?, do: 2, else: 1))

        cmd =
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

        copy_cmds ++ [cmd]
      end
    end
  end
end
