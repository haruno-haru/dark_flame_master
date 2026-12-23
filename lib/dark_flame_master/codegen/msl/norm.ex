defmodule DarkFlameMaster.Codegen.MSL.Norm do
  @moduledoc false

  alias DarkFlameMaster.Codegen.MSL.{Ops, Prelude}
  alias DarkFlameMaster.GPU.JIT.{IR, KernelSig}
  alias DarkFlameMaster.GPU.JIT.KernelSig.Arg
  alias DarkFlameMaster.{SymDim, Types}

  @float_types [{:f, 32}, {:f, 16}, {:bf, 16}]
  @max_param_words 32
  @tg_size 256
  @reg_cache_max_cols 8192
  @dyn_reg_cap 32

  @doc """
  Partitions a `:softmax` or `:layer_norm` IR, returning `{:ok, []}` for statically empty stages.
  """
  @spec partition_ir(IR.t()) :: {:ok, [IR.t()]} | {:unsupported, term()}
  def partition_ir(%IR{kind: kind, size: size, attrs: st} = ir)
      when kind in [:softmax, :layer_norm] do
    rows = Map.get(st, :rows, 1)
    cols = Map.get(st, :cols, 1)

    if SymDim.static_eq?(size, 0) or SymDim.static_eq?(rows, 0) or SymDim.static_eq?(cols, 0) do
      {:ok, []}
    else
      {:ok, [ir]}
    end
  end

  def partition_ir(%IR{kind: kind}), do: {:unsupported, {:not_norm, kind}}

  @doc """
  Lowers `:softmax` and `:layer_norm` IR stages into Metal MSL kernel specifications.
  """
  @spec emit(IR.t()) :: {:ok, map()} | {:unsupported, term()}
  def emit(%IR{kind: :softmax, attrs: st} = ir) when is_map(st), do: emit_softmax(ir, st)
  def emit(%IR{kind: :layer_norm, attrs: st} = ir) when is_map(st), do: emit_layer_norm(ir, st)
  def emit(%IR{kind: kind}), do: {:unsupported, {:not_norm, kind}}

  ## Softmax Lowering

  defp emit_softmax(%IR{} = ir, st) do
    in_type = Map.get(st, :input_type, st.type)
    out_type = st.type
    mask_id = Map.get(st, :mask)
    mask_fill = Map.get(st, :mask_fill)
    is_bias? = mask_id != nil and mask_fill in [:bias_binary, :bias_general]
    mask_additive? = Map.get(st, :mask_additive?, false)

    mask_type =
      if(mask_id != nil,
        do: Map.get(st, :mask_type) || if(is_bias?, do: in_type, else: {:u, 8}),
        else: nil
      )

    in_shape = Map.get(st, :in_shape, Map.get(st, :out_shape, ir.shape))

    with :ok <- check_softmax_types(in_type, out_type, mask_id, mask_type, is_bias?, mask_fill),
         :ok <- check_no_softmax_donation(ir, st),
         {:ok, w_rows, pst} <- alloc_fresh_word({:dim, st.rows}, new_param_state()),
         {:ok, w_cols, pst} <- alloc_fresh_word({:dim, st.cols}, pst),
         {:ok, scale_word, pst} <- maybe_alloc_f32_param(Map.get(st, :scale), pst),
         {:ok, fill_word, pst} <-
           if(mask_id != nil and not is_bias?,
             do: alloc_fresh_word({:f32_bits, mask_fill}, pst),
             else: {:ok, nil, pst}
           ),
         {:ok, mask_info, pst} <-
           build_mask_info(mask_id, mask_type, st, in_shape, w_rows, w_cols, pst) do
      in_t = Ops.msl_type!(in_type)
      out_t = Ops.msl_type!(out_type)
      in_eb = Types.byte_width(in_type)
      out_eb = Types.byte_width(out_type)

      {tx, reg_cap} = choose_row_cache_layout(st.cols)

      load_expr =
        build_softmax_load_expr(
          in_type,
          scale_word,
          mask_id,
          mask_type,
          is_bias?,
          mask_additive?,
          fill_word
        )

      store_conv = fn v -> from_f32(v, out_type) end

      {in_ids, in_args, in_params} =
        if mask_id != nil do
          m_t = Ops.msl_type!(mask_type)

          {[st.input, mask_id],
           [
             %Arg{
               access: :read,
               full_write: false,
               elem_bytes: in_eb,
               const_elems: 1,
               align: in_eb,
               dyn_words: [w_rows, w_cols]
             },
             mask_info.arg
           ],
           [
             "    const device #{in_t} *arg0 [[buffer(0)]]",
             "    const device #{m_t} *arg1 [[buffer(1)]]"
           ]}
        else
          {[st.input],
           [
             %Arg{
               access: :read,
               full_write: false,
               elem_bytes: in_eb,
               const_elems: 1,
               align: in_eb,
               dyn_words: [w_rows, w_cols]
             }
           ], ["    const device #{in_t} *arg0 [[buffer(0)]]"]}
        end

      out_arg = %Arg{
        access: :write,
        full_write: true,
        elem_bytes: out_eb,
        const_elems: 1,
        align: out_eb,
        dyn_words: [w_rows, w_cols]
      }

      out_buf_idx = length(in_ids)
      param_buf_idx = out_buf_idx + 1

      sig = %KernelSig{
        args: in_args ++ [out_arg],
        params_len: length(pst.words) * 4,
        tg_multiple: 32,
        tg_max: tx,
        grid_stride: true,
        idx32: false
      }

      mbase_decl =
        if mask_id != nil do
          "        const ulong mbase = #{mask_info.mbase_expr};\n"
        else
          ""
        end

      mask_guard =
        if mask_id != nil do
          Map.get(mask_info, :guard_stmt, "")
        else
          ""
        end

      prelude = Prelude.emit(MapSet.new([:fmax_fmin]))
      params_struct = emit_params_struct(pst.words)
      helpers = emit_softmax_helpers()
      row_body = emit_softmax_row_body(reg_cap, load_expr, store_conv)

      header_params =
        Enum.join(
          in_params ++
            [
              "    device #{out_t} *out0 [[buffer(#{out_buf_idx})]]",
              "    constant JitParams &p [[buffer(#{param_buf_idx})]]",
              "    uint tgpig [[threadgroup_position_in_grid]]",
              "    uint ntg [[threadgroups_per_grid]]",
              "    uint tid [[thread_index_in_threadgroup]]",
              "    uint tg_sz [[threads_per_threadgroup]]",
              "    uint lane [[thread_index_in_simdgroup]]",
              "    uint sg_id [[simdgroup_index_in_threadgroup]]",
              "    uint num_sg [[simdgroups_per_threadgroup]]"
            ],
          ",\n"
        )

      kernel_src = """
      kernel void dfm_jit_softmax(
      #{header_params}
      ) {
          const ulong rows = ulong(p.w#{w_rows});
          const ulong cols = ulong(p.w#{w_cols});
          if (rows == 0ul || cols == 0ul) return;
      #{mask_guard}    threadgroup float smem_max[32];
          threadgroup float smem_sum[32];
          for (ulong row = ulong(tgpig); row < rows; row += ulong(ntg)) {
              const ulong base = row * cols;
      #{mbase_decl}#{row_body}
              threadgroup_barrier(mem_flags::mem_threadgroup);
          }
      }
      """

      source = IO.iodata_to_binary([prelude, "\n", params_struct, "\n", helpers, kernel_src])

      {:ok,
       %{
         source: source,
         entry: "dfm_jit_softmax",
         entry_inplace: nil,
         sig: sig,
         tg: {tx, 1, 1},
         params_layout: pst.words,
         grid_spec: {:rows_nonempty, st.rows, st.cols},
         meta: %{
           in_ids: in_ids,
           out_ids: [st.out_node],
           alias_a: nil,
           alias_b: nil
         }
       }}
    end
  end

  defp emit_softmax_helpers do
    """
    static inline float dfm_simd_fmax(float v) {
        for (uint offset = 16u; offset > 0u; offset >>= 1u) {
            float other = simd_shuffle_down(v, offset);
            v = dfm_fmax_f32(v, other);
        }
        return v;
    }

    static inline void dfm_online_merge(float m1, float s1, float m2, float s2, thread float &om, thread float &os) {
        if (isnan(s1) || isnan(s2)) {
            om = NAN;
            os = NAN;
        } else if (s1 == 0.0f) {
            om = m2;
            os = s2;
        } else if (s2 == 0.0f) {
            om = m1;
            os = s1;
        } else {
            float m = fmax(m1, m2);
            om = m;
            os = s1 * exp(m1 - m) + s2 * exp(m2 - m);
        }
    }

    static inline void dfm_simd_online(thread float &m, thread float &s) {
        for (uint offset = 16u; offset > 0u; offset >>= 1u) {
            float om = simd_shuffle_down(m, offset);
            float os = simd_shuffle_down(s, offset);
            float nm;
            float ns;
            dfm_online_merge(m, s, om, os, nm, ns);
            m = nm;
            s = ns;
        }
    }

    """
  end

  defp emit_softmax_row_body(0, load_expr, store_conv) do
    emit_softmax_online_block("        ", load_expr, store_conv)
  end

  defp emit_softmax_row_body(reg_cap, load_expr, store_conv) when reg_cap > 0 do
    cached_block = emit_softmax_cached_block("            ", reg_cap, load_expr, store_conv)
    online_block = emit_softmax_online_block("            ", load_expr, store_conv)

    """
            if (cols <= ulong(tg_sz) * #{reg_cap}ul) {
    #{cached_block}
            } else {
    #{online_block}
            }
    """
    |> String.trim_trailing()
  end

  defp emit_softmax_cached_block(ind, reg_cap, load_expr, store_conv) do
    """
    #{ind}float cache[#{reg_cap}];
    #{ind}uint count = 0u;
    #{ind}float lmax = -INFINITY;
    #{ind}for (ulong c = ulong(tid); c < cols; c += ulong(tg_sz)) {
    #{ind}    float v = #{load_expr};
    #{ind}    cache[count++] = v;
    #{ind}    lmax = dfm_fmax_f32(lmax, v);
    #{ind}}
    #{ind}lmax = dfm_simd_fmax(lmax);
    #{ind}if (lane == 0u) {
    #{ind}    smem_max[sg_id] = lmax;
    #{ind}}
    #{ind}threadgroup_barrier(mem_flags::mem_threadgroup);
    #{ind}if (sg_id == 0u) {
    #{ind}    float m = (lane < num_sg) ? smem_max[lane] : -INFINITY;
    #{ind}    m = dfm_simd_fmax(m);
    #{ind}    if (lane == 0u) {
    #{ind}        smem_max[0] = m;
    #{ind}    }
    #{ind}}
    #{ind}threadgroup_barrier(mem_flags::mem_threadgroup);
    #{ind}const float row_max = smem_max[0];
    #{ind}float lsum = 0.0f;
    #{ind}for (uint j = 0u; j < count; j++) {
    #{ind}    float ev = exp(cache[j] - row_max);
    #{ind}    cache[j] = ev;
    #{ind}    lsum += ev;
    #{ind}}
    #{ind}lsum = simd_sum(lsum);
    #{ind}if (lane == 0u) {
    #{ind}    smem_sum[sg_id] = lsum;
    #{ind}}
    #{ind}threadgroup_barrier(mem_flags::mem_threadgroup);
    #{ind}if (sg_id == 0u) {
    #{ind}    float s = (lane < num_sg) ? smem_sum[lane] : 0.0f;
    #{ind}    s = simd_sum(s);
    #{ind}    if (lane == 0u) {
    #{ind}        smem_sum[0] = s;
    #{ind}    }
    #{ind}}
    #{ind}threadgroup_barrier(mem_flags::mem_threadgroup);
    #{ind}const float row_sum = smem_sum[0];
    #{ind}const bool bad_row = isnan(row_max) || isinf(row_max) || isnan(row_sum) || (row_sum == 0.0f);
    #{ind}const float inv_sum = bad_row ? NAN : (1.0f / row_sum);
    #{ind}uint idx_j = 0u;
    #{ind}for (ulong c = ulong(tid); c < cols; c += ulong(tg_sz)) {
    #{ind}    float out_f = bad_row ? NAN : (cache[idx_j++] * inv_sum);
    #{ind}    out0[base + c] = #{store_conv.("out_f")};
    #{ind}}
    """
    |> String.trim_trailing()
  end

  defp emit_softmax_online_block(ind, load_expr, store_conv) do
    """
    #{ind}float lmax = -INFINITY;
    #{ind}float lsum = 0.0f;
    #{ind}for (ulong c = ulong(tid); c < cols; c += ulong(tg_sz)) {
    #{ind}    float v = #{load_expr};
    #{ind}    if (v == -INFINITY) {
    #{ind}        continue;
    #{ind}    } else if (isnan(v) || isinf(v)) {
    #{ind}        lmax = NAN;
    #{ind}        lsum = NAN;
    #{ind}    } else if (isnan(lsum)) {
    #{ind}        continue;
    #{ind}    } else if (lsum == 0.0f) {
    #{ind}        lmax = v;
    #{ind}        lsum = 1.0f;
    #{ind}    } else if (v > lmax) {
    #{ind}        lsum = lsum * exp(lmax - v) + 1.0f;
    #{ind}        lmax = v;
    #{ind}    } else {
    #{ind}        lsum += exp(v - lmax);
    #{ind}    }
    #{ind}}
    #{ind}dfm_simd_online(lmax, lsum);
    #{ind}if (lane == 0u) {
    #{ind}    smem_max[sg_id] = lmax;
    #{ind}    smem_sum[sg_id] = lsum;
    #{ind}}
    #{ind}threadgroup_barrier(mem_flags::mem_threadgroup);
    #{ind}if (sg_id == 0u) {
    #{ind}    float m = (lane < num_sg) ? smem_max[lane] : -INFINITY;
    #{ind}    float s = (lane < num_sg) ? smem_sum[lane] : 0.0f;
    #{ind}    dfm_simd_online(m, s);
    #{ind}    if (lane == 0u) {
    #{ind}        smem_max[0] = m;
    #{ind}        smem_sum[0] = s;
    #{ind}    }
    #{ind}}
    #{ind}threadgroup_barrier(mem_flags::mem_threadgroup);
    #{ind}const float row_max = smem_max[0];
    #{ind}const float row_sum = smem_sum[0];
    #{ind}const bool bad_row = isnan(row_max) || isinf(row_max) || isnan(row_sum) || (row_sum == 0.0f);
    #{ind}const float inv_sum = bad_row ? NAN : (1.0f / row_sum);
    #{ind}for (ulong c = ulong(tid); c < cols; c += ulong(tg_sz)) {
    #{ind}    float v = #{load_expr};
    #{ind}    float out_f = bad_row ? NAN : (exp(v - row_max) * inv_sum);
    #{ind}    out0[base + c] = #{store_conv.("out_f")};
    #{ind}}
    """
    |> String.trim_trailing()
  end

  defp build_softmax_load_expr(
         in_type,
         scale_word,
         mask_id,
         mask_type,
         is_bias?,
         mask_additive?,
         fill_word
       ) do
    loaded = to_f32("arg0[base + c]", in_type)

    raw =
      if scale_word != nil do
        "(#{loaded} * as_type<float>(p.w#{scale_word}))"
      else
        loaded
      end

    cond do
      is_bias? ->
        "(#{raw} + #{to_f32("arg1[mbase + c]", mask_type)})"

      mask_id != nil and mask_additive? ->
        "(#{raw} + ((arg1[mbase + c] != uint8_t(0)) ? 0.0f : as_type<float>(p.w#{fill_word})))"

      mask_id != nil ->
        "((arg1[mbase + c] != uint8_t(0)) ? #{raw} : as_type<float>(p.w#{fill_word}))"

      true ->
        raw
    end
  end

  defp build_mask_info(nil, _mask_type, _st, _in_shape, _w_rows, _w_cols, pst) do
    {:ok, nil, pst}
  end

  defp build_mask_info(_mask_id, mask_type, st, in_shape, w_rows, w_cols, pst) do
    eb = Types.byte_width(mask_type)
    mode = Map.get(st, :mask_mode)

    case mode do
      :full ->
        arg = %Arg{
          access: :read,
          full_write: false,
          elem_bytes: eb,
          const_elems: 1,
          align: eb,
          dyn_words: [w_rows, w_cols]
        }

        {:ok, %{arg: arg, mbase_expr: "base"}, pst}

      :col ->
        arg = %Arg{
          access: :read,
          full_write: false,
          elem_bytes: eb,
          const_elems: 1,
          align: eb,
          dyn_words: [w_cols]
        }

        {:ok, %{arg: arg, mbase_expr: "0ul"}, pst}

      :batch_col ->
        b = elem(in_shape, 0)

        with {:ok, per_batch} <- safe_div_exact(st.rows, b),
             {:ok, w_b, pst} <- alloc_fresh_word({:dim, b}, pst),
             {:ok, w_pb, pst} <- alloc_fresh_word({:dim, per_batch}, pst) do
          arg = %Arg{
            access: :read,
            full_write: false,
            elem_bytes: eb,
            const_elems: 1,
            align: eb,
            dyn_words: [w_b, w_cols]
          }

          guard_stmt =
            "    const ulong m_b = ulong(p.w#{w_b});\n" <>
              "    const ulong m_pb = ulong(p.w#{w_pb});\n" <>
              "    if (m_b == 0ul || m_pb == 0ul || ((rows - 1ul) / m_pb) >= m_b) return;\n"

          {:ok, %{arg: arg, mbase_expr: "(row / m_pb) * cols", guard_stmt: guard_stmt}, pst}
        end

      :batch_seq_col ->
        b = elem(in_shape, 0)
        seq_rows = elem(in_shape, tuple_size(in_shape) - 2)

        with {:ok, per_batch} <- safe_div_exact(st.rows, b),
             {:ok, w_b, pst} <- alloc_fresh_word({:dim, b}, pst),
             {:ok, w_pb, pst} <- alloc_fresh_word({:dim, per_batch}, pst),
             {:ok, w_seq, pst} <- alloc_fresh_word({:dim, seq_rows}, pst) do
          arg = %Arg{
            access: :read,
            full_write: false,
            elem_bytes: eb,
            const_elems: 1,
            align: eb,
            dyn_words: [w_b, w_seq, w_cols]
          }

          guard_stmt =
            "    const ulong m_b = ulong(p.w#{w_b});\n" <>
              "    const ulong m_pb = ulong(p.w#{w_pb});\n" <>
              "    const ulong m_seq = ulong(p.w#{w_seq});\n" <>
              "    if (m_b == 0ul || m_pb == 0ul || m_seq == 0ul || ((rows - 1ul) / m_pb) >= m_b) return;\n"

          mbase = "((row / m_pb) * m_seq + (row % m_seq)) * cols"

          {:ok, %{arg: arg, mbase_expr: mbase, guard_stmt: guard_stmt}, pst}
        end

      :head_seq_col ->
        b = elem(in_shape, 0)

        with {:ok, per_batch} <- safe_div_exact(st.rows, b),
             {:ok, w_pb, pst} <- alloc_fresh_word({:dim, per_batch}, pst) do
          arg = %Arg{
            access: :read,
            full_write: false,
            elem_bytes: eb,
            const_elems: 1,
            align: eb,
            dyn_words: [w_pb, w_cols]
          }

          guard_stmt =
            "    const ulong m_pb = ulong(p.w#{w_pb});\n" <>
              "    if (m_pb == 0ul) return;\n"

          {:ok, %{arg: arg, mbase_expr: "(row % m_pb) * cols", guard_stmt: guard_stmt}, pst}
        end

      _ ->
        if Map.get(st, :mask_shape) == in_shape do
          arg = %Arg{
            access: :read,
            full_write: false,
            elem_bytes: eb,
            const_elems: 1,
            align: eb,
            dyn_words: [w_rows, w_cols]
          }

          {:ok, %{arg: arg, mbase_expr: "base"}, pst}
        else
          if tuple_size(in_shape) < 2 do
            {:unsupported, {:invalid_softmax_mask_mode, mode, in_shape}}
          else
            seq_rows = elem(in_shape, tuple_size(in_shape) - 2)

            with {:ok, w_seq, pst} <- alloc_fresh_word({:dim, seq_rows}, pst) do
              arg = %Arg{
                access: :read,
                full_write: false,
                elem_bytes: eb,
                const_elems: 1,
                align: eb,
                dyn_words: [w_seq, w_cols]
              }

              guard_stmt =
                "    const ulong m_seq = ulong(p.w#{w_seq});\n" <>
                  "    if (m_seq == 0ul) return;\n"

              {:ok, %{arg: arg, mbase_expr: "(row % m_seq) * cols", guard_stmt: guard_stmt}, pst}
            end
          end
        end
    end
  end

  defp check_softmax_types(in_type, out_type, mask_id, mask_type, is_bias?, mask_fill) do
    cond do
      in_type not in @float_types or out_type not in @float_types ->
        {:unsupported, {:unsupported_softmax_dtype, in_type, out_type}}

      mask_id != nil and is_bias? and mask_type not in @float_types ->
        {:unsupported, {:unsupported_softmax_bias_dtype, mask_type}}

      mask_id != nil and not is_bias? and mask_type != {:u, 8} ->
        {:unsupported, {:unsupported_softmax_mask_dtype, mask_type}}

      mask_id != nil and not is_bias? and mask_fill != :neg_infinity and not is_number(mask_fill) ->
        {:unsupported, {:unsupported_softmax_mask_fill, mask_fill}}

      true ->
        :ok
    end
  end

  defp check_no_softmax_donation(%IR{} = ir, st) do
    in_roots =
      Enum.reject([st.input, Map.get(st, :mask)], &is_nil/1)
      |> MapSet.new(&alias_root(&1, ir.aliases))

    conflict? =
      Enum.any?(ir.donations, fn {don_root, oid} ->
        oid == st.out_node and MapSet.member?(in_roots, don_root)
      end)

    if conflict?, do: {:unsupported, :softmax_donation_unsupported}, else: :ok
  end

  ## LayerNorm Lowering

  defp emit_layer_norm(%IR{} = ir, st) do
    in_type = Map.get(st, :input_type, st.type)
    out_type = st.type
    gamma_id = Map.get(st, :gamma)
    beta_id = Map.get(st, :beta)

    gamma_type =
      if gamma_id != nil,
        do: Map.get(st, :gamma_type) || Map.fetch!(ir.all_nodes, gamma_id).type,
        else: nil

    beta_type =
      if beta_id != nil,
        do: Map.get(st, :beta_type) || Map.fetch!(ir.all_nodes, beta_id).type,
        else: nil

    cast_before_gamma? =
      Map.get(st, :cast_before_gamma?, false) and gamma_id != nil and
        out_type in [{:f, 16}, {:bf, 16}]

    with :ok <- check_ln_types(in_type, out_type, gamma_type, beta_type),
         {:ok, inplace?} <- resolve_ln_donation(ir, st, in_type, out_type, gamma_id, beta_id),
         {:ok, w_rows, pst} <- alloc_fresh_word({:dim, st.rows}, new_param_state()),
         {:ok, w_cols, pst} <- alloc_fresh_word({:dim, st.cols}, pst),
         {:ok, w_eps, pst} <- alloc_fresh_word({:f32_bits, st.eps}, pst),
         {:ok, denom_mean_expr, pst} <- alloc_ln_denom(st.denom_mean, pst),
         {:ok, denom_var_expr, pst} <- alloc_ln_denom(st.denom_var, pst) do
      out_t = Ops.msl_type!(out_type)
      in_eb = Types.byte_width(in_type)
      out_eb = Types.byte_width(out_type)
      {tx, reg_cap} = choose_row_cache_layout(st.cols)

      {in_ids, in_args, in_params, gamma_ptr, beta_ptr} =
        build_ln_inputs(
          st.input,
          in_type,
          in_eb,
          gamma_id,
          gamma_type,
          beta_id,
          beta_type,
          w_rows,
          w_cols
        )

      nin = length(in_ids)

      out_arg = %Arg{
        access: :write,
        full_write: true,
        elem_bytes: out_eb,
        const_elems: 1,
        align: out_eb,
        dyn_words: [w_rows, w_cols]
      }

      {alias_a, alias_b, entry_inplace} =
        if inplace? do
          {0, nin, "dfm_jit_layer_norm_inplace"}
        else
          {nil, nil, nil}
        end

      sig = %KernelSig{
        args: in_args ++ [out_arg],
        params_len: length(pst.words) * 4,
        alias_a: alias_a,
        alias_b: alias_b,
        tg_multiple: 32,
        tg_max: tx,
        grid_stride: true,
        idx32: false
      }

      prelude = Prelude.emit(MapSet.new())
      params_struct = emit_params_struct(pst.words)

      oop_kernel =
        emit_ln_kernel(
          "dfm_jit_layer_norm",
          false,
          in_params,
          out_t,
          nin,
          w_rows,
          w_cols,
          w_eps,
          denom_mean_expr,
          denom_var_expr,
          in_type,
          out_type,
          gamma_ptr,
          gamma_type,
          beta_ptr,
          beta_type,
          cast_before_gamma?,
          reg_cap
        )

      ip_kernel =
        if inplace? do
          "\n" <>
            emit_ln_kernel(
              "dfm_jit_layer_norm_inplace",
              true,
              in_params,
              out_t,
              nin,
              w_rows,
              w_cols,
              w_eps,
              denom_mean_expr,
              denom_var_expr,
              in_type,
              out_type,
              gamma_ptr,
              gamma_type,
              beta_ptr,
              beta_type,
              cast_before_gamma?,
              reg_cap
            )
        else
          ""
        end

      source = IO.iodata_to_binary([prelude, "\n", params_struct, "\n", oop_kernel, ip_kernel])

      {:ok,
       %{
         source: source,
         entry: "dfm_jit_layer_norm",
         entry_inplace: entry_inplace,
         sig: sig,
         tg: {tx, 1, 1},
         params_layout: pst.words,
         grid_spec: {:rows_nonempty, st.rows, st.cols},
         meta: %{
           in_ids: in_ids,
           out_ids: [st.out_node],
           alias_a: alias_a,
           alias_b: alias_b
         }
       }}
    end
  end

  defp build_ln_inputs(
         in_id,
         in_type,
         in_eb,
         gamma_id,
         gamma_type,
         beta_id,
         beta_type,
         w_rows,
         w_cols
       ) do
    in_t = Ops.msl_type!(in_type)

    base_ids = [in_id]

    base_args = [
      %Arg{
        access: :read,
        full_write: false,
        elem_bytes: in_eb,
        const_elems: 1,
        align: in_eb,
        dyn_words: [w_rows, w_cols]
      }
    ]

    base_params = ["    const device #{in_t} *arg0 [[buffer(0)]]"]

    {ids, args, params, gamma_ptr} =
      if gamma_id != nil do
        idx = length(base_ids)
        g_t = Ops.msl_type!(gamma_type)
        g_eb = Types.byte_width(gamma_type)

        g_arg = %Arg{
          access: :read,
          full_write: false,
          elem_bytes: g_eb,
          const_elems: 1,
          align: g_eb,
          dyn_words: [w_cols]
        }

        {base_ids ++ [gamma_id], base_args ++ [g_arg],
         base_params ++ ["    const device #{g_t} *arg#{idx} [[buffer(#{idx})]]"], "arg#{idx}"}
      else
        {base_ids, base_args, base_params, nil}
      end

    {ids, args, params, beta_ptr} =
      if beta_id != nil do
        idx = length(ids)
        b_t = Ops.msl_type!(beta_type)
        b_eb = Types.byte_width(beta_type)

        b_arg = %Arg{
          access: :read,
          full_write: false,
          elem_bytes: b_eb,
          const_elems: 1,
          align: b_eb,
          dyn_words: [w_cols]
        }

        {ids ++ [beta_id], args ++ [b_arg],
         params ++ ["    const device #{b_t} *arg#{idx} [[buffer(#{idx})]]"], "arg#{idx}"}
      else
        {ids, args, params, nil}
      end

    {ids, args, params, gamma_ptr, beta_ptr}
  end

  defp emit_ln_kernel(
         name,
         inplace?,
         in_params,
         out_t,
         nin,
         w_rows,
         w_cols,
         w_eps,
         denom_mean_expr,
         denom_var_expr,
         in_type,
         out_type,
         gamma_ptr,
         gamma_type,
         beta_ptr,
         beta_type,
         cast_before_gamma?,
         reg_cap
       ) do
    in_ptr = if inplace?, do: "out0", else: "arg0"
    unused_stmt = if inplace?, do: "    (void)arg0;\n", else: ""

    affine_expr = fn d_expr ->
      norm0 = "(#{d_expr} * inv_std)"

      norm1 =
        if cast_before_gamma? do
          to_f32(from_f32(norm0, out_type), out_type)
        else
          norm0
        end

      norm2 =
        if gamma_ptr != nil do
          "(#{norm1} * #{to_f32("#{gamma_ptr}[c]", gamma_type)})"
        else
          norm1
        end

      norm3 =
        if beta_ptr != nil do
          "(#{norm2} + #{to_f32("#{beta_ptr}[c]", beta_type)})"
        else
          norm2
        end

      from_f32(norm3, out_type)
    end

    row_body =
      emit_ln_row_body(
        reg_cap,
        in_ptr,
        in_type,
        denom_mean_expr,
        denom_var_expr,
        w_eps,
        affine_expr
      )

    header_params =
      Enum.join(
        in_params ++
          [
            "    device #{out_t} *out0 [[buffer(#{nin})]]",
            "    constant JitParams &p [[buffer(#{nin + 1})]]",
            "    uint tgpig [[threadgroup_position_in_grid]]",
            "    uint ntg [[threadgroups_per_grid]]",
            "    uint tid [[thread_index_in_threadgroup]]",
            "    uint tg_sz [[threads_per_threadgroup]]",
            "    uint lane [[thread_index_in_simdgroup]]",
            "    uint sg_id [[simdgroup_index_in_threadgroup]]",
            "    uint num_sg [[simdgroups_per_threadgroup]]"
          ],
        ",\n"
      )

    """
    kernel void #{name}(
    #{header_params}
    ) {
    #{unused_stmt}    const ulong rows = ulong(p.w#{w_rows});
        const ulong cols = ulong(p.w#{w_cols});
        if (rows == 0ul || cols == 0ul) return;
        const float eps = as_type<float>(p.w#{w_eps});
        const float denom_mean = #{denom_mean_expr};
        const float denom_var = #{denom_var_expr};
        threadgroup float smem[32];
        for (ulong row = ulong(tgpig); row < rows; row += ulong(ntg)) {
            const ulong base = row * cols;
    #{row_body}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    """
  end

  defp emit_ln_row_body(0, in_ptr, in_type, _dm, _dv, _w_eps, affine_expr) do
    emit_ln_multipass_block("        ", in_ptr, in_type, affine_expr)
  end

  defp emit_ln_row_body(reg_cap, in_ptr, in_type, _dm, _dv, _w_eps, affine_expr)
       when reg_cap > 0 do
    cached = emit_ln_cached_block("            ", reg_cap, in_ptr, in_type, affine_expr)
    multi = emit_ln_multipass_block("            ", in_ptr, in_type, affine_expr)

    """
            if (cols <= ulong(tg_sz) * #{reg_cap}ul) {
    #{cached}
            } else {
    #{multi}
            }
    """
    |> String.trim_trailing()
  end

  defp emit_ln_cached_block(ind, reg_cap, in_ptr, in_type, affine_expr) do
    load_v = to_f32("#{in_ptr}[base + c]", in_type)

    """
    #{ind}float cache[#{reg_cap}];
    #{ind}uint count = 0u;
    #{ind}float lsum = 0.0f;
    #{ind}for (ulong c = ulong(tid); c < cols; c += ulong(tg_sz)) {
    #{ind}    float v = #{load_v};
    #{ind}    cache[count++] = v;
    #{ind}    lsum += v;
    #{ind}}
    #{ind}lsum = simd_sum(lsum);
    #{ind}if (lane == 0u) {
    #{ind}    smem[sg_id] = lsum;
    #{ind}}
    #{ind}threadgroup_barrier(mem_flags::mem_threadgroup);
    #{ind}if (sg_id == 0u) {
    #{ind}    float s = (lane < num_sg) ? smem[lane] : 0.0f;
    #{ind}    s = simd_sum(s);
    #{ind}    if (lane == 0u) {
    #{ind}        smem[0] = s / denom_mean;
    #{ind}    }
    #{ind}}
    #{ind}threadgroup_barrier(mem_flags::mem_threadgroup);
    #{ind}const float mean = smem[0];
    #{ind}threadgroup_barrier(mem_flags::mem_threadgroup);
    #{ind}float lsq = 0.0f;
    #{ind}for (uint j = 0u; j < count; j++) {
    #{ind}    float d = cache[j] - mean;
    #{ind}    cache[j] = d;
    #{ind}    lsq += d * d;
    #{ind}}
    #{ind}lsq = simd_sum(lsq);
    #{ind}if (lane == 0u) {
    #{ind}    smem[sg_id] = lsq;
    #{ind}}
    #{ind}threadgroup_barrier(mem_flags::mem_threadgroup);
    #{ind}if (sg_id == 0u) {
    #{ind}    float s = (lane < num_sg) ? smem[lane] : 0.0f;
    #{ind}    s = simd_sum(s);
    #{ind}    if (lane == 0u) {
    #{ind}        smem[0] = rsqrt(s / denom_var + eps);
    #{ind}    }
    #{ind}}
    #{ind}threadgroup_barrier(mem_flags::mem_threadgroup);
    #{ind}const float inv_std = smem[0];
    #{ind}uint idx_j = 0u;
    #{ind}for (ulong c = ulong(tid); c < cols; c += ulong(tg_sz)) {
    #{ind}    float d = cache[idx_j++];
    #{ind}    out0[base + c] = #{affine_expr.("d")};
    #{ind}}
    """
    |> String.trim_trailing()
  end

  defp emit_ln_multipass_block(ind, in_ptr, in_type, affine_expr) do
    load_v = to_f32("#{in_ptr}[base + c]", in_type)

    """
    #{ind}float lsum = 0.0f;
    #{ind}for (ulong c = ulong(tid); c < cols; c += ulong(tg_sz)) {
    #{ind}    lsum += #{load_v};
    #{ind}}
    #{ind}lsum = simd_sum(lsum);
    #{ind}if (lane == 0u) {
    #{ind}    smem[sg_id] = lsum;
    #{ind}}
    #{ind}threadgroup_barrier(mem_flags::mem_threadgroup);
    #{ind}if (sg_id == 0u) {
    #{ind}    float s = (lane < num_sg) ? smem[lane] : 0.0f;
    #{ind}    s = simd_sum(s);
    #{ind}    if (lane == 0u) {
    #{ind}        smem[0] = s / denom_mean;
    #{ind}    }
    #{ind}}
    #{ind}threadgroup_barrier(mem_flags::mem_threadgroup);
    #{ind}const float mean = smem[0];
    #{ind}threadgroup_barrier(mem_flags::mem_threadgroup);
    #{ind}float lsq = 0.0f;
    #{ind}for (ulong c = ulong(tid); c < cols; c += ulong(tg_sz)) {
    #{ind}    float d = #{load_v} - mean;
    #{ind}    lsq += d * d;
    #{ind}}
    #{ind}lsq = simd_sum(lsq);
    #{ind}if (lane == 0u) {
    #{ind}    smem[sg_id] = lsq;
    #{ind}}
    #{ind}threadgroup_barrier(mem_flags::mem_threadgroup);
    #{ind}if (sg_id == 0u) {
    #{ind}    float s = (lane < num_sg) ? smem[lane] : 0.0f;
    #{ind}    s = simd_sum(s);
    #{ind}    if (lane == 0u) {
    #{ind}        smem[0] = rsqrt(s / denom_var + eps);
    #{ind}    }
    #{ind}}
    #{ind}threadgroup_barrier(mem_flags::mem_threadgroup);
    #{ind}const float inv_std = smem[0];
    #{ind}for (ulong c = ulong(tid); c < cols; c += ulong(tg_sz)) {
    #{ind}    float d = #{load_v} - mean;
    #{ind}    out0[base + c] = #{affine_expr.("d")};
    #{ind}}
    """
    |> String.trim_trailing()
  end

  defp check_ln_types(in_type, out_type, gamma_type, beta_type) do
    cond do
      in_type not in @float_types or out_type not in @float_types ->
        {:unsupported, {:unsupported_layer_norm_dtype, in_type, out_type}}

      gamma_type != nil and gamma_type not in @float_types ->
        {:unsupported, {:unsupported_layer_norm_gamma_dtype, gamma_type}}

      beta_type != nil and beta_type not in @float_types ->
        {:unsupported, {:unsupported_layer_norm_beta_dtype, beta_type}}

      true ->
        :ok
    end
  end

  defp resolve_ln_donation(%IR{} = ir, st, in_type, out_type, gamma_id, beta_id) do
    relevant =
      Enum.filter(ir.donations, fn {_don_root, oid} -> oid == st.out_node end)

    case relevant do
      [] ->
        {:ok, false}

      [{don_root, _oid}] ->
        {in_root, in_off} = Map.get(ir.aliases, st.input, {st.input, 0})
        g_root = if gamma_id != nil, do: alias_root(gamma_id, ir.aliases), else: nil
        b_root = if beta_id != nil, do: alias_root(beta_id, ir.aliases), else: nil

        cond do
          in_root != don_root and g_root != don_root and b_root != don_root ->
            # Donated input is not read by this stage.
            {:ok, false}

          in_root == don_root and in_type == out_type and SymDim.static_eq?(in_off, 0) and
            g_root != don_root and b_root != don_root ->
            {:ok, true}

          true ->
            {:unsupported, :unsatisfiable_donation}
        end

      _multiple ->
        {:unsupported, :multiple_active_donations}
    end
  end

  defp alloc_ln_denom({:static, v}, pst) when is_number(v) do
    with {:ok, idx, pst} <- alloc_fresh_word({:f32_bits, v}, pst) do
      {:ok, "as_type<float>(p.w#{idx})", pst}
    end
  end

  defp alloc_ln_denom({:sym, expr}, pst) do
    with {:ok, idx, pst} <- alloc_fresh_word({:dim, expr}, pst) do
      {:ok, "float(p.w#{idx})", pst}
    end
  end

  defp alloc_ln_denom(v, pst) when is_number(v) do
    with {:ok, idx, pst} <- alloc_fresh_word({:f32_bits, v}, pst) do
      {:ok, "as_type<float>(p.w#{idx})", pst}
    end
  end

  defp alloc_ln_denom(other, _pst), do: {:unsupported, {:invalid_ln_denom, other}}

  ## Shared Helpers

  defp choose_row_cache_layout(cols) do
    if SymDim.static_int?(cols) do
      cond do
        cols > @reg_cache_max_cols -> {@tg_size, 0}
        cols <= 32 -> {32, 1}
        cols <= 64 -> {64, 1}
        cols <= 128 -> {128, 1}
        cols <= 256 -> {256, 1}
        true -> {@tg_size, div(cols + @tg_size - 1, @tg_size)}
      end
    else
      {@tg_size, @dyn_reg_cap}
    end
  end

  defp maybe_alloc_f32_param(nil, pst), do: {:ok, nil, pst}

  defp maybe_alloc_f32_param(val, pst) when is_number(val) do
    alloc_fresh_word({:f32_bits, val}, pst)
  end

  defp maybe_alloc_f32_param(other, _pst), do: {:unsupported, {:invalid_f32_param, other}}

  defp safe_div_exact(num, den) do
    case SymDim.div_exact(num, den) do
      {:ok, q} -> {:ok, q}
      :error -> {:unsupported, {:mask_div_exact, num, den}}
    end
  end

  defp to_f32(expr, {:f, 32}), do: expr
  defp to_f32(expr, {:f, 16}), do: "float(#{expr})"
  defp to_f32(expr, {:bf, 16}), do: "float(#{expr})"

  defp from_f32(expr, {:f, 32}), do: expr
  defp from_f32(expr, {:f, 16}), do: "half(#{expr})"
  defp from_f32(expr, {:bf, 16}), do: "bfloat(#{expr})"

  defp alias_root(nid, aliases) do
    case Map.fetch(aliases, nid) do
      {:ok, {root, _off}} -> root
      :error -> nid
    end
  end

  defp new_param_state, do: %{words: []}

  defp alloc_fresh_word(spec, %{words: words} = pst) do
    idx = length(words)

    if idx >= @max_param_words do
      {:unsupported, :params_overflow}
    else
      {:ok, idx, %{pst | words: words ++ [spec]}}
    end
  end

  defp emit_params_struct(words) do
    fields =
      words
      |> Enum.with_index()
      |> Enum.map(fn {_w, idx} -> "    uint w#{idx};" end)

    """
    struct JitParams {
    #{Enum.join(fields, "\n")}
    };
    """
  end
end
