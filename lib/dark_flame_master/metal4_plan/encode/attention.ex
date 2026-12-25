defmodule DarkFlameMaster.Metal4Plan.Encode.Attention do
  @moduledoc false

  import Bitwise
  import DarkFlameMaster.Metal4Plan.ABI
  import DarkFlameMaster.Metal4Plan.Liveness, only: [resolve_buf: 3]

  def encode_op({:flash_gqa, s}, ctx) do
    b = eval_dim(s.b, ctx.dims)
    s_q = eval_dim(s.s_q, ctx.dims)
    cap = eval_dim(s.capacity, ctx.dims)
    sel_len = eval_dim(s.sel_len, ctx.dims)
    pos_static = eval_dim(s.pos_static, ctx.dims)

    cond do
      b <= 0 or s_q <= 0 ->
        []

      cap <= 0 or cap > max_i32() or (s.sparse? and (sel_len <= 0 or sel_len > max_i32())) or
        (s.tree_mask? and (s_q > 32 or (not s.has_pos_buf? and not s.has_vis_pos?))) or
          (not s.has_pos_buf? and pos_static < 0) ->
        throw(:metal4_encode_unsupported)

      true ->
        {use_prefill_d256?, splits, {po_len, po_stride, pml_len, _tot}} =
          Map.fetch!(ctx.fd_gqa_splits, s.out_id)

        flags =
          bit(s.q_bshd?, 0) |||
            bit(s.kv_bshd?, 1) |||
            bit(s.causal? and not s.tree_mask?, 2) |||
            bit(s.has_pos_buf?, 3) |||
            bit(s.has_pos_buf? and s.pos_is_s32?, 4) |||
            bit(s.sparse?, 5) |||
            bit(s.has_gate?, 6) |||
            bit(s.has_gate? and s.gate_native?, 7) |||
            bit(s.has_mask?, 8) |||
            bit(s.has_mask? and s.mask_batched?, 9) |||
            bit(s.zero_on_empty?, 10) |||
            bit(s.has_vis_pos?, 11) |||
            bit(s.tree_mask?, 12)

        pos_arg = if(s.has_pos_buf?, do: resolve_buf(s.pos_id, arg_read(), ctx), else: null_arg())

        sel_or_mask_arg =
          cond do
            s.sparse? -> resolve_buf(s.sel_id, arg_read(), ctx)
            s.has_mask? -> resolve_buf(s.mask_id, arg_read(), ctx)
            s.tree_mask? -> resolve_buf(s.tree_mask_id, arg_read(), ctx)
            true -> null_arg()
          end

        gate_arg = if(s.has_gate?, do: resolve_buf(s.gate_id, arg_read(), ctx), else: null_arg())

        if use_prefill_d256? do
          kid =
            case s.type do
              {:bf, 16} -> k_flash_prefill_d256_bf16()
              {:f, 16} -> k_flash_prefill_d256_f16()
            end

          args = [
            resolve_buf(s.q_id, arg_read(), ctx),
            resolve_buf(s.k_id, arg_read(), ctx),
            resolve_buf(s.v_id, arg_read(), ctx),
            pos_arg,
            sel_or_mask_arg,
            gate_arg,
            resolve_buf(s.out_id, arg_write(), ctx)
          ]

          params =
            <<u32!(b)::unsigned-little-32, u32!(s.h_q)::unsigned-little-32,
              u32!(s.h_kv)::unsigned-little-32, u32!(s_q)::unsigned-little-32,
              u32!(cap)::unsigned-little-32, u32!(pos_static)::unsigned-little-32,
              u32!(sel_len)::unsigned-little-32, f32_bits(s.scale)::unsigned-little-32,
              u32!(flags)::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32,
              0::unsigned-little-32>>

          grid =
            if s.sparse? do
              {u32!(s_q), u32!(b * s.h_kv), 1}
            else
              {ceil_div(s_q, 16), u32!(b * s.h_q), 1}
            end

          [
            pack_cmd(
              kid,
              no_inplace(),
              no_alias(),
              no_alias(),
              0,
              grid,
              {128, 1, 1},
              args,
              params
            )
          ]
        else
          {k_split, k_comb} =
            case s.type do
              {:bf, 16} -> {k_flash_decode_gqa_bf16(), k_flash_decode_gqa_combine_bf16()}
              {:f, 16} -> {k_flash_decode_gqa_f16(), k_flash_decode_gqa_combine_f16()}
              {:f, 32} -> {k_flash_decode_gqa_f32(), k_flash_decode_gqa_combine_f32()}
            end

          params =
            <<u32!(b)::unsigned-little-32, u32!(s.h_q)::unsigned-little-32,
              u32!(s.h_kv)::unsigned-little-32, u32!(s_q)::unsigned-little-32,
              u32!(cap)::unsigned-little-32, u32!(s.d)::unsigned-little-32,
              u32!(splits)::unsigned-little-32, u32!(pos_static)::unsigned-little-32,
              u32!(sel_len)::unsigned-little-32, f32_bits(s.scale)::unsigned-little-32,
              u32!(flags)::unsigned-little-32, 0::unsigned-little-32>>

          gx = u32!(b * s.h_kv * s_q)

          if splits == 1 do
            args = [
              resolve_buf(s.q_id, arg_read(), ctx),
              resolve_buf(s.k_id, arg_read(), ctx),
              resolve_buf(s.v_id, arg_read(), ctx),
              pos_arg,
              sel_or_mask_arg,
              gate_arg,
              null_arg(),
              null_arg(),
              resolve_buf(s.out_id, arg_write(), ctx)
            ]

            [
              pack_cmd(
                k_split,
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
          else
            {tmp_base, _} = Map.fetch!(ctx.scratch, {:fd_gqa_tmp, s.out_id})
            part_o_w = make_arg(space_scratch(), arg_write(), 0, tmp_base, po_len)
            part_ml_w = make_arg(space_scratch(), arg_write(), 0, tmp_base + po_stride, pml_len)
            part_o_r = make_arg(space_scratch(), arg_read(), 0, tmp_base, po_len)
            part_ml_r = make_arg(space_scratch(), arg_read(), 0, tmp_base + po_stride, pml_len)

            split_args = [
              resolve_buf(s.q_id, arg_read(), ctx),
              resolve_buf(s.k_id, arg_read(), ctx),
              resolve_buf(s.v_id, arg_read(), ctx),
              pos_arg,
              sel_or_mask_arg,
              null_arg(),
              part_o_w,
              part_ml_w,
              null_arg()
            ]

            comb_args = [
              part_o_r,
              part_ml_r,
              gate_arg,
              resolve_buf(s.out_id, arg_write(), ctx)
            ]

            total_rows = u32!(b * s.h_q * s_q)

            [
              pack_cmd(
                k_split,
                no_inplace(),
                no_alias(),
                no_alias(),
                0,
                {gx, splits, 1},
                {128, 1, 1},
                split_args,
                params
              ),
              pack_cmd(
                k_comb,
                no_inplace(),
                no_alias(),
                no_alias(),
                0,
                {total_rows, 1, 1},
                {128, 1, 1},
                comb_args,
                params
              )
            ]
          end
        end
    end
  end

  def encode_op({:flash_attention, s}, ctx) do
    b = eval_dim(s.b, ctx.dims)
    s_q = eval_dim(s.s_q, ctx.dims)
    s_kv = eval_dim(s.s_kv, ctx.dims)

    cond do
      b <= 0 or s_q <= 0 ->
        []

      s_kv <= 0 ->
        throw(:metal4_encode_unsupported)

      true ->
        {use_decode?, splits, {po_len, po_stride, pml_len, _tot}} =
          Map.fetch!(ctx.fa_splits, s.id)

        if use_decode? do
          encode_flash_decode(s, b, s_q, s_kv, splits, po_len, po_stride, pml_len, ctx)
        else
          encode_flash_prefill(s, b, s_q, s_kv, ctx)
        end
    end
  end

  ## FlashAttention Encoders

  def choose_fd_gqa_splits(s, b, s_q, cap, sel_len, pos_static) do
    tree_split? = Map.get(s, :tree_mask?, false) and b * s.h_kv * s_q <= 64

    if s_q > 8 and not tree_split? do
      1
    else
      eff_k =
        cond do
          s.sparse? -> sel_len
          not s.has_pos_buf? and s.causal? -> min(max(pos_static, 0) + s_q, cap)
          not s.has_pos_buf? and s.has_vis_pos? -> min(max(pos_static, 0) + s_q, cap)
          true -> cap
        end

      cond do
        eff_k < 128 -> 1
        s_q > 8 -> min(8, max(2, div(eff_k, 128)))
        b * s.h_kv * s_q <= 4 -> min(32, max(2, div(eff_k, 128)))
        true -> min(16, max(2, div(eff_k, 128)))
      end
    end
  end

  def choose_fd_splits(_s, s_kv) do
    if s_kv < 128 do
      1
    else
      min(8, max(2, div(s_kv, 64)))
    end
  end

  defp encode_flash_decode(s, b, s_q, s_kv, splits, po_len, po_stride, pml_len, ctx) do
    {k_split, k_comb} =
      case s.type do
        {:bf, 16} -> {k_flash_decode_split_bf16(), k_flash_decode_combine_bf16()}
        {:f, 16} -> {k_flash_decode_split_f16(), k_flash_decode_combine_f16()}
        {:f, 32} -> {k_flash_decode_split_f32(), k_flash_decode_combine_f32()}
      end

    flags =
      bit(s.bshd?, 0) |||
        bit(s.has_mask?, 1) |||
        bit(s.mask_batched?, 2) |||
        bit(s.causal?, 3)

    params =
      <<u32!(b)::unsigned-little-32, u32!(s.h_q)::unsigned-little-32,
        u32!(s.h_kv)::unsigned-little-32, u32!(s_q)::unsigned-little-32,
        u32!(s_kv)::unsigned-little-32, u32!(s.d)::unsigned-little-32,
        u32!(splits)::unsigned-little-32, f32_bits(s.scale)::unsigned-little-32,
        u32!(flags)::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32,
        0::unsigned-little-32>>

    gx = u32!(b * s.h_kv * s_q)

    if splits == 1 do
      args = [
        resolve_buf(s.q_id, arg_read(), ctx),
        resolve_buf(s.k_id, arg_read(), ctx),
        resolve_buf(s.v_id, arg_read(), ctx),
        if(s.mask_id, do: resolve_buf(s.mask_id, arg_read(), ctx), else: null_arg()),
        null_arg(),
        null_arg(),
        resolve_buf(s.out_id, arg_write(), ctx)
      ]

      [
        pack_cmd(
          k_split,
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
    else
      {tmp_base, _} = Map.fetch!(ctx.scratch, {:fd_tmp, s.id})
      part_o_w = make_arg(space_scratch(), arg_write(), 0, tmp_base, po_len)
      part_ml_w = make_arg(space_scratch(), arg_write(), 0, tmp_base + po_stride, pml_len)
      part_o_r = make_arg(space_scratch(), arg_read(), 0, tmp_base, po_len)
      part_ml_r = make_arg(space_scratch(), arg_read(), 0, tmp_base + po_stride, pml_len)

      split_args = [
        resolve_buf(s.q_id, arg_read(), ctx),
        resolve_buf(s.k_id, arg_read(), ctx),
        resolve_buf(s.v_id, arg_read(), ctx),
        if(s.mask_id, do: resolve_buf(s.mask_id, arg_read(), ctx), else: null_arg()),
        part_o_w,
        part_ml_w,
        null_arg()
      ]

      out_arg = resolve_buf(s.out_id, arg_write(), ctx)

      comb_args = [
        part_o_r,
        part_ml_r,
        out_arg
      ]

      total_rows = b * s.h_q * s_q

      comb_tg =
        if s.type in [{:bf, 16}, {:f, 16}] and s.d == 128 and splits <= 32 and
             rem(arg_offset(out_arg), 8) == 0 do
          {32, 1, 1}
        else
          {128, 1, 1}
        end

      [
        pack_cmd(
          k_split,
          no_inplace(),
          no_alias(),
          no_alias(),
          0,
          {gx, splits, 1},
          {128, 1, 1},
          split_args,
          params
        ),
        pack_cmd(
          k_comb,
          no_inplace(),
          no_alias(),
          no_alias(),
          0,
          {total_rows, 1, 1},
          comb_tg,
          comb_args,
          params
        )
      ]
    end
  end

  defp encode_flash_prefill(%{d: 256} = s, b, s_q, s_kv, ctx) do
    kid =
      case s.type do
        {:bf, 16} -> k_flash_prefill_d256_bf16()
        {:f, 16} -> k_flash_prefill_d256_f16()
      end

    pos_static = if s.causal?, do: s_kv - s_q, else: 0

    flags =
      bit(s.bshd?, 0) |||
        bit(s.bshd?, 1) |||
        bit(s.causal?, 2) |||
        bit(s.has_mask?, 8) |||
        bit(s.mask_batched?, 9)

    args = [
      resolve_buf(s.q_id, arg_read(), ctx),
      resolve_buf(s.k_id, arg_read(), ctx),
      resolve_buf(s.v_id, arg_read(), ctx),
      null_arg(),
      if(s.mask_id, do: resolve_buf(s.mask_id, arg_read(), ctx), else: null_arg()),
      null_arg(),
      resolve_buf(s.out_id, arg_write(), ctx)
    ]

    params =
      <<u32!(b)::unsigned-little-32, u32!(s.h_q)::unsigned-little-32,
        u32!(s.h_kv)::unsigned-little-32, u32!(s_q)::unsigned-little-32,
        u32!(s_kv)::unsigned-little-32, u32!(pos_static)::unsigned-little-32,
        0::unsigned-little-32, f32_bits(s.scale)::unsigned-little-32,
        u32!(flags)::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32,
        0::unsigned-little-32>>

    gx = ceil_div(s_q, 16)
    gy = u32!(b * s.h_q)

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

  defp encode_flash_prefill(s, b, s_q, s_kv, ctx) do
    {kid, bm, tpb} =
      case {s.type, s.d} do
        {{:bf, 16}, 64} -> {k_flash_prefill_d64_bf16(), 64, 128}
        {{:bf, 16}, 128} -> {k_flash_prefill_d128_bf16(), 64, 128}
        {{:f, 16}, 64} -> {k_flash_prefill_d64_f16(), 64, 128}
        {{:f, 16}, 128} -> {k_flash_prefill_d128_f16(), 64, 128}
        {{:f, 32}, 64} -> {k_flash_prefill_d64_f32(), 64, 128}
        {{:f, 32}, 128} -> {k_flash_prefill_d128_f32(), 64, 128}
      end

    flags =
      bit(s.bshd?, 0) |||
        bit(s.causal?, 1) |||
        bit(s.has_mask?, 2) |||
        bit(s.mask_batched?, 3)

    args = [
      resolve_buf(s.q_id, arg_read(), ctx),
      resolve_buf(s.k_id, arg_read(), ctx),
      resolve_buf(s.v_id, arg_read(), ctx),
      if(s.mask_id, do: resolve_buf(s.mask_id, arg_read(), ctx), else: null_arg()),
      resolve_buf(s.out_id, arg_write(), ctx)
    ]

    params =
      <<u32!(b)::unsigned-little-32, u32!(s.h_q)::unsigned-little-32,
        u32!(s.h_kv)::unsigned-little-32, u32!(s_q)::unsigned-little-32,
        u32!(s_kv)::unsigned-little-32, f32_bits(s.scale)::unsigned-little-32,
        u32!(flags)::unsigned-little-32, 0::unsigned-little-32>>

    gx = ceil_div(s_q, bm)
    gy = u32!(b * s.h_q)

    [
      pack_cmd(
        kid,
        no_inplace(),
        no_alias(),
        no_alias(),
        0,
        {gx, gy, 1},
        {tpb, 1, 1},
        args,
        params
      )
    ]
  end
end
