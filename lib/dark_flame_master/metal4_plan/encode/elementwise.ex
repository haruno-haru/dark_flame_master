defmodule DarkFlameMaster.Metal4Plan.Encode.Elementwise do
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

  def encode_op({:split_swiglu, s}, ctx) do
    rows = eval_dim(s.rows, ctx.dims)
    src_last = eval_dim(s.src_last, ctx.dims)
    dst_last = eval_dim(s.dst_last, ctx.dims)

    if rows <= 0 or dst_last <= 0 do
      []
    else
      kid =
        case s.type do
          {:bf, 16} -> k_split_swiglu_bf16()
          {:f, 16} -> k_split_swiglu_f16()
          {:f, 32} -> k_split_swiglu_f32()
        end

      gate_off = eval_dim(s.gate_off, ctx.dims)
      up_off = eval_dim(s.up_off, ctx.dims)

      if gate_off < 0 or up_off < 0 or gate_off + dst_last > src_last or
           up_off + dst_last > src_last do
        throw(:metal4_encode_unsupported)
      end

      src_arg = resolve_buf(s.src_id, arg_read(), ctx)
      out_arg = resolve_buf(s.out_id, arg_write(), ctx)

      vec4? =
        s.type in [{:bf, 16}, {:f, 16}] and rem(dst_last, 4) == 0 and rem(src_last, 4) == 0 and
          rem(gate_off, 4) == 0 and rem(up_off, 4) == 0 and
          rem(arg_offset(src_arg), 8) == 0 and rem(arg_offset(out_arg), 8) == 0

      gx = if vec4?, do: ceil_div(div(dst_last, 4), 256), else: ceil_div(dst_last, 256)
      gy = min(rows, 65_535)
      flags = bit(s.silu_on_up?, 0) ||| bit(vec4?, 1)

      args = [src_arg, out_arg]

      params =
        <<u32!(rows)::unsigned-little-32, u32!(src_last)::unsigned-little-32,
          u32!(dst_last)::unsigned-little-32, u32!(gate_off)::unsigned-little-32,
          u32!(up_off)::unsigned-little-32, u32!(flags)::unsigned-little-32,
          0::unsigned-little-32, 0::unsigned-little-32>>

      [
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
      ]
    end
  end

  def encode_op({:gather_1d, s}, ctx) do
    n_idx = eval_dim(s.num_indices, ctx.dims)
    rb = eval_dim(s.row_bytes, ctx.dims)
    trows = eval_dim(s.table_rows, ctx.dims)

    if n_idx <= 0 or rb <= 0 do
      []
    else
      # When table_rows == 0, dfm_m4_gather_1d zero-fills output without reading
      # table or indices; pass canonical null args so zero-row slices never alias or OOB.
      args =
        if trows == 0 do
          [null_arg(), null_arg(), resolve_buf(s.out_id, arg_write(), ctx)]
        else
          [
            resolve_buf(s.table_id, arg_read(), ctx),
            resolve_buf(s.indices_id, arg_read(), ctx),
            resolve_buf(s.out_id, arg_write(), ctx)
          ]
        end

      params =
        <<u32!(n_idx)::unsigned-little-32, u32!(rb)::unsigned-little-32,
          u32!(trows)::unsigned-little-32, bool_u32(s.idx_is_s32?)::unsigned-little-32>>

      [
        pack_cmd(
          k_gather_1d(),
          no_inplace(),
          no_alias(),
          no_alias(),
          0,
          {n_idx, 1, 1},
          {256, 1, 1},
          args,
          params
        )
      ]
    end
  end

  def encode_op({:slice_nd, s}, ctx) do
    tot = eval_dim(s.total_elems, ctx.dims)

    if tot <= 0 do
      []
    else
      out_dims = s.out_shape |> Tuple.to_list() |> Enum.map(&eval_dim(&1, ctx.dims))
      in_dims = s.in_shape |> Tuple.to_list() |> Enum.map(&eval_dim(&1, ctx.dims))
      in_strides = row_major_strides_int(in_dims)
      starts = Enum.map(s.starts, &eval_dim(&1, ctx.dims))
      ndim = length(out_dims)

      # Clamp static starts cleanly against input/output dimensions
      clamped_starts =
        Enum.zip([starts, in_dims, out_dims])
        |> Enum.map(fn {sv, id, od} -> min(max(sv, 0), max(0, id - od)) end)

      args = [
        resolve_buf(s.src_id, arg_read(), ctx),
        resolve_buf(s.out_id, arg_write(), ctx)
      ]

      params =
        IO.iodata_to_binary([
          <<u32!(ndim)::unsigned-little-32, u32!(s.elem_bytes)::unsigned-little-32,
            u32!(tot)::unsigned-little-32, 0::unsigned-little-32>>,
          pack_u32_array!(out_dims, 6),
          pack_u32_array!(in_strides, 6),
          pack_u32_array!(clamped_starts, 6)
        ])

      gx = ceil_div(tot, 256)

      [
        pack_cmd(
          k_slice_nd(),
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

  def encode_op({:put_slice_nd, s}, ctx) do
    out_bytes = eval_dim(s.out_bytes, ctx.dims)
    sl_elems = eval_dim(s.slice_elems, ctx.dims)

    copy_cmds =
      if out_bytes > 0 do
        [
          encode_copy_cmd(
            resolve_buf(s.target_id, arg_read(), ctx),
            resolve_buf(s.out_id, arg_write(), ctx),
            out_bytes
          )
        ]
      else
        []
      end

    if sl_elems <= 0 or out_bytes <= 0 do
      copy_cmds
    else
      out_dims = s.out_shape |> Tuple.to_list() |> Enum.map(&eval_dim(&1, ctx.dims))
      sl_dims = s.slice_shape |> Tuple.to_list() |> Enum.map(&eval_dim(&1, ctx.dims))
      dst_strides = row_major_strides_int(out_dims)
      ndim = length(out_dims)

      {starts, dyn_max} =
        s.starts
        |> Enum.with_index()
        |> Enum.map_reduce(0, fn {spec, ax}, dmax ->
          td = Enum.at(out_dims, ax)
          sd = Enum.at(sl_dims, ax)
          mx = max(0, td - sd)

          case spec do
            {tag, v} when tag in [:static, :clamped_static] ->
              {min(max(eval_dim(v, ctx.dims), 0), mx), dmax}

            {:dynamic, _} ->
              {0, mx}
          end
        end)

      args = [
        resolve_buf(s.out_id, arg_write(), ctx),
        resolve_buf(s.slice_id, arg_read(), ctx),
        if(s.dyn_id, do: resolve_buf(s.dyn_id, arg_read(), ctx), else: null_arg())
      ]

      params =
        IO.iodata_to_binary([
          <<u32!(ndim)::unsigned-little-32, u32!(s.elem_bytes)::unsigned-little-32,
            u32!(sl_elems)::unsigned-little-32, u32!(s.dyn_axis)::unsigned-little-32,
            u32!(dyn_max)::unsigned-little-32, bool_u32(s.dyn_is_s32?)::unsigned-little-32>>,
          pack_u32_array!(sl_dims, 6),
          pack_u32_array!(dst_strides, 6),
          pack_u32_array!(starts, 6)
        ])

      gx = ceil_div(sl_elems, 256)

      put_cmd =
        pack_cmd(
          k_put_slice_nd(),
          no_inplace(),
          no_alias(),
          no_alias(),
          0,
          {gx, 1, 1},
          {256, 1, 1},
          args,
          params
        )

      copy_cmds ++ [put_cmd]
    end
  end

  def encode_op({:arg_reduce, s}, ctx) do
    outer = eval_dim(s.outer_size, ctx.dims)
    red = eval_dim(s.red_size, ctx.dims)

    cond do
      outer <= 0 ->
        []

      red <= 0 or (s.out_dtype == 1 and red > max_i32()) ->
        throw(:metal4_encode_unsupported)

      true ->
        {splits, pv_len, pv_stride, pi_len, _tot} = Map.fetch!(ctx.arg_splits, s.id)

        if splits > 1 do
          {tmp_base, _} = Map.fetch!(ctx.scratch, {:arg_tmp, s.id})
          pv_w = make_arg(space_scratch(), arg_write(), 0, tmp_base, pv_len)
          pi_w = make_arg(space_scratch(), arg_write(), 0, tmp_base + pv_stride, pi_len)
          pv_r = make_arg(space_scratch(), arg_read(), 0, tmp_base, pv_len)
          pi_r = make_arg(space_scratch(), arg_read(), 0, tmp_base + pv_stride, pi_len)

          params =
            <<u32!(outer)::unsigned-little-32, u32!(red)::unsigned-little-32,
              u32!(s.in_dtype)::unsigned-little-32, u32!(s.out_dtype)::unsigned-little-32,
              bool_u32(s.is_min?)::unsigned-little-32, bool_u32(s.tie_high?)::unsigned-little-32,
              u32!(splits)::unsigned-little-32, 0::unsigned-little-32>>

          [
            pack_cmd(
              k_arg_reduce_part(),
              no_inplace(),
              no_alias(),
              no_alias(),
              0,
              {splits, outer, 1},
              {256, 1, 1},
              [resolve_buf(s.in_id, arg_read(), ctx), pv_w, pi_w],
              params
            ),
            pack_cmd(
              k_arg_reduce_final(),
              no_inplace(),
              no_alias(),
              no_alias(),
              0,
              {outer, 1, 1},
              {64, 1, 1},
              [pv_r, pi_r, resolve_buf(s.out_id, arg_write(), ctx)],
              params
            )
          ]
        else
          args = [
            resolve_buf(s.in_id, arg_read(), ctx),
            resolve_buf(s.out_id, arg_write(), ctx)
          ]

          params =
            <<u32!(outer)::unsigned-little-32, u32!(red)::unsigned-little-32,
              u32!(s.in_dtype)::unsigned-little-32, u32!(s.out_dtype)::unsigned-little-32,
              bool_u32(s.is_min?)::unsigned-little-32, bool_u32(s.tie_high?)::unsigned-little-32,
              0::unsigned-little-32, 0::unsigned-little-32>>

          [
            pack_cmd(
              k_arg_reduce(),
              no_inplace(),
              no_alias(),
              no_alias(),
              0,
              {outer, 1, 1},
              {256, 1, 1},
              args,
              params
            )
          ]
        end
    end
  end

  def encode_op({:copy_node, src_id, dst_id, bytes_expr}, ctx) do
    nb = eval_dim(bytes_expr, ctx.dims)

    if nb <= 0 do
      []
    else
      [
        encode_copy_cmd(
          resolve_buf(src_id, arg_read(), ctx),
          resolve_buf(dst_id, arg_write(), ctx),
          nb
        )
      ]
    end
  end

  def encode_op({:copy_to_out, src_id, out_slot, bytes_expr}, ctx) do
    nb = eval_dim(bytes_expr, ctx.dims)

    if nb <= 0 do
      []
    else
      [
        encode_copy_cmd(
          resolve_buf(src_id, arg_read(), ctx),
          make_arg(space_out(), arg_write(), out_slot, 0, nb),
          nb
        )
      ]
    end
  end

  def encode_op({:copy_out_to_out, src_slot, dst_slot, bytes_expr}, ctx) do
    nb = eval_dim(bytes_expr, ctx.dims)

    if nb <= 0 do
      []
    else
      [
        encode_copy_cmd(
          make_arg(space_out(), arg_read(), src_slot, 0, nb),
          make_arg(space_out(), arg_write(), dst_slot, 0, nb),
          nb
        )
      ]
    end
  end

  def encode_op({:iota_s64, s}, ctx) do
    tot = eval_dim(s.total_elems, ctx.dims)

    if tot <= 0 do
      []
    else
      args = [resolve_buf(s.out_id, arg_write(), ctx)]

      params =
        <<u32!(tot)::unsigned-little-32, u32!(eval_dim(s.axis_len, ctx.dims))::unsigned-little-32,
          u32!(eval_dim(s.inner_stride, ctx.dims))::unsigned-little-32, 0::unsigned-little-32>>

      gx = ceil_div(tot, 256)

      [
        pack_cmd(
          k_iota_s64(),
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

  def encode_op({:iota_le_mask, s}, ctx) do
    tot = eval_dim(s.total_elems, ctx.dims)

    if tot <= 0 do
      []
    else
      args = [
        resolve_buf(s.pos_id, arg_read(), ctx),
        resolve_buf(s.out_id, arg_write(), ctx)
      ]

      params =
        <<u32!(tot)::unsigned-little-32, u32!(eval_dim(s.axis_len, ctx.dims))::unsigned-little-32,
          u32!(eval_dim(s.inner_stride, ctx.dims))::unsigned-little-32,
          u32!(s.cmp_op)::unsigned-little-32, bool_u32(s.pos_is_s32?)::unsigned-little-32,
          0::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32>>

      gx = ceil_div(tot, 256)

      [
        pack_cmd(
          k_iota_le_mask_u8(),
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

  def encode_op({:cast, s}, ctx) do
    tot = eval_dim(s.total_elems, ctx.dims)

    if tot <= 0 do
      []
    else
      args = [
        resolve_buf(s.in_id, arg_read(), ctx),
        resolve_buf(s.out_id, arg_write(), ctx)
      ]

      params =
        <<u32!(tot)::unsigned-little-32, u32!(s.src_code)::unsigned-little-32,
          u32!(s.dst_code)::unsigned-little-32, 0::unsigned-little-32>>

      gx = ceil_div(tot, 256)

      [
        pack_cmd(
          k_cast(),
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

  def encode_op({:elem_binary, s}, ctx) do
    tot = eval_dim(s.total_elems, ctx.dims)

    if tot <= 0 do
      []
    else
      {kid, kid_inpl} =
        case s.type do
          {:bf, 16} -> {k_elem_binary_bf16(), k_elem_binary_bf16_inplace()}
          {:f, 16} -> {k_elem_binary_f16(), k_elem_binary_f16_inplace()}
          {:f, 32} -> {k_elem_binary_f32(), k_elem_binary_f32_inplace()}
        end

      const? = s.const_b_bits != nil

      args = [
        resolve_buf(s.a_id, arg_read(), ctx),
        if(s.b_id, do: resolve_buf(s.b_id, arg_read(), ctx), else: null_arg()),
        resolve_buf(s.out_id, if(s.a_is_scalar?, do: arg_write(), else: arg_rw()), ctx)
      ]

      params =
        <<u32!(tot)::unsigned-little-32, u32!(s.op)::unsigned-little-32,
          bool_u32(s.a_is_scalar?)::unsigned-little-32,
          bool_u32(s.b_is_scalar?)::unsigned-little-32,
          u32!(s.const_b_bits || 0)::unsigned-little-32, bool_u32(const?)::unsigned-little-32,
          0::unsigned-little-32, 0::unsigned-little-32>>

      gx = ceil_div(tot, 256)

      if s.a_is_scalar? do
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
      else
        [
          pack_cmd(
            kid,
            kid_inpl,
            0,
            2,
            flag_null_alias_a_on_inpl(),
            {gx, 1, 1},
            {256, 1, 1},
            args,
            params
          )
        ]
      end
    end
  end

  def encode_op({:elem_unary, s}, ctx) do
    tot = eval_dim(s.total_elems, ctx.dims)

    if tot <= 0 do
      []
    else
      {kid, kid_inpl} =
        case s.type do
          {:bf, 16} -> {k_elem_unary_bf16(), k_elem_unary_bf16_inplace()}
          {:f, 16} -> {k_elem_unary_f16(), k_elem_unary_f16_inplace()}
          {:f, 32} -> {k_elem_unary_f32(), k_elem_unary_f32_inplace()}
        end

      args = [
        resolve_buf(s.in_id, arg_read(), ctx),
        resolve_buf(s.out_id, arg_rw(), ctx)
      ]

      div_bits = if s.op == 10, do: u32!(s.div_bits), else: 0

      params =
        <<u32!(tot)::unsigned-little-32, u32!(s.op)::unsigned-little-32,
          div_bits::unsigned-little-32, 0::unsigned-little-32>>

      gx = ceil_div(tot, 256)

      [
        pack_cmd(
          kid,
          kid_inpl,
          0,
          1,
          flag_null_alias_a_on_inpl(),
          {gx, 1, 1},
          {256, 1, 1},
          args,
          params
        )
      ]
    end
  end

  def encode_op({:inplace_elem_binary_group, s}, ctx) do
    state_pairs =
      Enum.map(s.entries, fn e ->
        {e.state_in_id, e.out_id, e.bytes}
      end)

    copy_cmds = encode_state_init_copies(state_pairs, ctx)

    update_cmds =
      Enum.flat_map(s.entries, fn e ->
        tot = eval_dim(e.total_elems, ctx.dims)

        if tot <= 0 do
          []
        else
          kid_inpl =
            case e.type do
              {:bf, 16} -> k_elem_binary_bf16_inplace()
              {:f, 16} -> k_elem_binary_f16_inplace()
              {:f, 32} -> k_elem_binary_f32_inplace()
            end

          args = [
            null_arg(),
            resolve_buf(e.rhs_id, arg_read(), ctx),
            resolve_state_rw_arg(e.out_id, ctx)
          ]

          params =
            <<u32!(tot)::unsigned-little-32, u32!(e.op)::unsigned-little-32,
              0::unsigned-little-32, bool_u32(e.rhs_is_scalar?)::unsigned-little-32,
              0::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32,
              0::unsigned-little-32>>

          gx = ceil_div(tot, 256)

          [
            pack_cmd(
              kid_inpl,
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
      end)

    copy_cmds ++ update_cmds
  end
end
