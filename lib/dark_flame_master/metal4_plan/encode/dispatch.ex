defmodule DarkFlameMaster.Metal4Plan.Encode.Dispatch do
  @moduledoc false

  import DarkFlameMaster.Metal4Plan.ABI
  import DarkFlameMaster.Metal4Plan.Liveness, only: [resolve_buf: 3]

  alias DarkFlameMaster.GPU.JIT.Kernel, as: JitKernel

  alias DarkFlameMaster.Metal4Plan.Encode.{
    Attention,
    Elementwise,
    GemmQuant,
    KvQkv,
    Moe,
    NormRecurrence
  }

  def encode_op({tag, _} = op, ctx)
      when tag in [
             :qmm,
             :qmm_mxfp4,
             :qmm_fused,
             :qmm_swiglu_aux,
             :qmm_shortk8_gmix,
             :qmm_nax_gmix,
             :quant_dequant,
             :quant_dequant_mxfp4,
             :hadamard32,
             :gemm,
             :gemm_mixed,
             :gemm_v2,
             :quant_gather_w4,
             :q2_lm_head_argmax
           ],
      do: GemmQuant.encode_op(op, ctx)

  def encode_op({tag, _} = op, ctx)
      when tag in [:flash_attention, :flash_gqa],
      do: Attention.encode_op(op, ctx)

  def encode_op({tag, _} = op, ctx)
      when tag in [
             :qkv_post,
             :qkv_post_ex,
             :key_compress_append,
             :block_sparse_select,
             :kv_compact_path
           ],
      do: KvQkv.encode_op(op, ctx)

  def encode_op({tag, _} = op, ctx)
      when tag in [
             :top_k_norm,
             :weighted_combine,
             :moe_route_plan,
             :gather_qmm,
             :gather_qmm_glu,
             :gather_qmm_combine,
             :gather_qmm_combine_shared
           ],
      do: Moe.encode_op(op, ctx)

  def encode_op({tag, _} = op, ctx)
      when tag in [
             :rms_norm,
             :gated_group_mean,
             :bcast_gated_add,
             :bcast_gated_add_rms_norm,
             :causal_depthwise_conv1d,
             :rms_norm_ex,
             :gated_delta_step,
             :gated_delta_step_norm,
             :gated_delta_verify_tree,
             :gated_delta_commit_path
           ],
      do: NormRecurrence.encode_op(op, ctx)

  def encode_op({tag, _} = op, ctx)
      when tag in [
             :split_swiglu,
             :gather_1d,
             :slice_nd,
             :put_slice_nd,
             :arg_reduce,
             :iota_s64,
             :iota_le_mask,
             :cast,
             :elem_binary,
             :elem_unary,
             :inplace_elem_binary_group
           ],
      do: Elementwise.encode_op(op, ctx)

  def encode_op({tag, _, _, _} = op, ctx)
      when tag in [:copy_node, :copy_to_out, :copy_out_to_out],
      do: Elementwise.encode_op(op, ctx)

  def encode_op({:jit, s}, ctx) do
    kernel = s.kernel
    sig = kernel.sig
    dims = ctx.dims

    case resolve_jit_grid(s.grid_spec, kernel, s.jit_idx, ctx.plan.jit_metas, sig, dims) do
      :empty ->
        []

      {:ok, grid, tg} ->
        nin = length(s.in_ids)
        in_args = Enum.map(s.in_ids, &resolve_buf(&1, arg_read(), ctx))

        out_args =
          s.out_ids
          |> Enum.with_index(nin)
          |> Enum.map(fn {oid, arg_idx} ->
            flags = if arg_idx == s.alias_b, do: arg_rw(), else: arg_write()
            resolve_buf(oid, flags, ctx)
          end)

        params = encode_jit_params(s.params_layout, dims)

        kid = jit_base() + s.jit_idx

        {kid_inpl, alias_a, alias_b, cmd_flags} =
          if is_integer(s.alias_a) and is_integer(s.alias_b) and JitKernel.has_inplace?(kernel) do
            {kid, s.alias_a, s.alias_b, flag_null_alias_a_on_inpl()}
          else
            {no_inplace(), no_alias(), no_alias(), 0}
          end

        [
          pack_cmd(
            kid,
            kid_inpl,
            alias_a,
            alias_b,
            cmd_flags,
            grid,
            tg,
            in_args ++ out_args,
            params,
            kernel.key_tag
          )
        ]
    end
  end

  defp resolve_jit_grid({:grid_1d, elems_expr}, kernel, jit_idx, jit_metas, sig, dims) do
    n = eval_dim(elems_expr, dims)

    if n <= 0 do
      :empty
    else
      _ = if sig.idx32, do: u32!(n), else: u64!(n)
      tx = resolve_jit_tg_x(kernel, jit_idx, jit_metas)
      gx = min(ceil_div(n, tx), 65_535)
      {:ok, {gx, 1, 1}, {tx, 1, 1}}
    end
  end

  defp resolve_jit_grid({:rows, rows_expr}, kernel, jit_idx, jit_metas, _sig, dims) do
    rows = eval_dim(rows_expr, dims)

    if rows <= 0 do
      :empty
    else
      tx = resolve_jit_tg_x(kernel, jit_idx, jit_metas)
      gx = min(rows, 65_535)
      {:ok, {gx, 1, 1}, {tx, 1, 1}}
    end
  end

  defp resolve_jit_grid(
         {:rows_nonempty, rows_expr, cols_expr},
         kernel,
         jit_idx,
         jit_metas,
         _sig,
         dims
       ) do
    rows = eval_dim(rows_expr, dims)
    cols = eval_dim(cols_expr, dims)

    if rows <= 0 or cols <= 0 do
      :empty
    else
      tx = resolve_jit_tg_x(kernel, jit_idx, jit_metas)
      gx = min(rows, 65_535)
      {:ok, {gx, 1, 1}, {tx, 1, 1}}
    end
  end

  defp resolve_jit_grid(
         {:tiled_transpose_2d, b_expr, r_expr, c_expr},
         kernel,
         jit_idx,
         jit_metas,
         _sig,
         dims
       ) do
    b = eval_dim(b_expr, dims)
    r = eval_dim(r_expr, dims)
    c = eval_dim(c_expr, dims)

    if b <= 0 or r <= 0 or c <= 0 do
      :empty
    else
      tx = resolve_jit_tg_x(kernel, jit_idx, jit_metas)

      if tx < 1 or tx > 256 do
        throw(:metal4_encode_unsupported)
      end

      tiles = b * ceil_div(r, 16) * ceil_div(c, 16)
      gx = min(tiles, 65_535)
      {:ok, {gx, 1, 1}, {tx, 1, 1}}
    end
  end

  defp resolve_jit_grid(_other, _kernel, _jit_idx, _jit_metas, _sig, _dims) do
    throw(:metal4_encode_unsupported)
  end

  defp resolve_jit_tg_x(kernel, jit_idx, jit_metas) do
    sig = kernel.sig
    {req_tx, 1, 1} = kernel.tg
    mult = sig.tg_multiple
    meta = Enum.at(jit_metas || [], jit_idx)

    hw_cap =
      case meta do
        %{max_tg: m_oop, max_tg_inplace: m_ip} when is_integer(m_oop) and m_oop > 0 ->
          if JitKernel.has_inplace?(kernel) and is_integer(m_ip) and m_ip > 0 do
            min(m_oop, m_ip)
          else
            m_oop
          end

        %{max_tg: m_oop} when is_integer(m_oop) and m_oop > 0 ->
          m_oop

        _ ->
          sig.tg_max
      end

    capped = min(req_tx, min(sig.tg_max, hw_cap))
    tx = div(capped, mult) * mult

    if tx < mult do
      throw(:metal4_encode_unsupported)
    end

    tx
  end

  defp encode_jit_params(words, dims) when is_list(words) do
    words
    |> Enum.map(fn
      {:dim, expr} ->
        <<u32!(eval_dim(expr, dims))::unsigned-little-32>>

      {:sym_i64_lo, expr} ->
        v = i64!(eval_dim(expr, dims))
        <<lo::unsigned-little-32, _hi::unsigned-little-32>> = <<v::signed-little-64>>
        <<lo::unsigned-little-32>>

      {:sym_i64_hi, expr} ->
        v = i64!(eval_dim(expr, dims))
        <<_lo::unsigned-little-32, hi::unsigned-little-32>> = <<v::signed-little-64>>
        <<hi::unsigned-little-32>>

      {:const_u32, val} ->
        <<u32!(val)::unsigned-little-32>>

      {:f32_bits, :neg_infinity} ->
        <<0xFF800000::unsigned-little-32>>

      {:f32_bits, :infinity} ->
        <<0x7F800000::unsigned-little-32>>

      {:f32_bits, val} ->
        <<f32_bits(val)::unsigned-little-32>>

      _ ->
        throw(:metal4_encode_unsupported)
    end)
    |> IO.iodata_to_binary()
  end
end
