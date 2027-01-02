defmodule DarkFlameMaster.Metal4Plan.Lower do
  @moduledoc false

  alias DarkFlameMaster.GPU.JIT
  alias DarkFlameMaster.{Metal4Plan, SymDim, Types}

  @float_types [{:bf, 16}, {:f, 16}, {:f, 32}]

  ## Stage Lowering (Graph IR -> Symbolic Metal 4 Ops)

  @doc false
  def lower_stages(stages, all_nodes, input_slots, opts \\ []) do
    gpu_jit = Keyword.get(opts, :gpu_jit, :auto)
    donated_by_out = Keyword.get(opts, :donated_by_out, %{})
    output_ids = Keyword.get(opts, :output_ids, MapSet.new())
    stages = fuse_gemm_v2_residual_stages(stages, all_nodes, output_ids)

    Enum.reduce_while(stages, {:ok, %{}, []}, fn stage, {:ok, aliases, ops_rev} ->
      lowered =
        case stage do
          {:fused_elem, st} ->
            lower_fused_elem_stage(st, all_nodes, aliases, donated_by_out)

          other ->
            lower_stage(other, all_nodes, aliases, input_slots)
        end

      case lowered do
        {:alias, out_id, src_id, byte_off_expr} ->
          {root_id, prev_off} = resolve_alias_chain(src_id, aliases)
          tot_off = SymDim.add(prev_off, byte_off_expr)
          {:cont, {:ok, Map.put(aliases, out_id, {root_id, tot_off}), ops_rev}}

        {:ops, new_ops} ->
          {:cont, {:ok, aliases, Enum.reverse(new_ops, ops_rev)}}

        :unsupported when gpu_jit != false ->
          case lower_stage_jit(stage, all_nodes, aliases, donated_by_out) do
            {:ok, new_ops} ->
              {:cont, {:ok, aliases, Enum.reverse(new_ops, ops_rev)}}

            :unsupported ->
              {:halt, :unsupported}
          end

        :unsupported ->
          {:halt, :unsupported}
      end
    end)
    |> case do
      {:ok, aliases, ops_rev} -> {:ok, aliases, Enum.reverse(ops_rev)}
      :unsupported -> :unsupported
    end
  end

  defp lower_stage_jit(stage, all_nodes, aliases, donated_by_out) do
    donations =
      Enum.map(donated_by_out, fn {out_id, in_root_id} -> {in_root_id, out_id} end)

    jit_ctx = %{
      backend: :metal,
      aliases: aliases,
      donations: donations
    }

    case JIT.lower_stage(stage, all_nodes, jit_ctx) do
      {:ok, kernels} ->
        ops =
          Enum.map(kernels, fn kernel ->
            {:jit,
             %{
               kernel: kernel,
               in_ids: Map.fetch!(kernel.meta, :in_ids),
               out_ids: Map.fetch!(kernel.meta, :out_ids),
               alias_a: Map.get(kernel.meta, :alias_a),
               alias_b: Map.get(kernel.meta, :alias_b),
               extra_node_bytes: Map.get(kernel.meta, :extra_node_bytes, %{}),
               params_layout: kernel.params_layout,
               grid_spec: kernel.grid_spec
             }}
          end)

        {:ok, ops}

      {:unsupported, _reason} ->
        :unsupported
    end
  end

  @doc false
  def resolve_alias_chain(nid, aliases) do
    case Map.fetch(aliases, nid) do
      {:ok, {root, off}} -> {root, off}
      :error -> {nid, 0}
    end
  end

  defp lower_stage({:view_alias, st}, _all_nodes, _aliases, _input_slots) do
    elem_off = Map.get(st, :elem_offset, 0)
    eb = Metal4Plan.elem_bytes(st.type)

    if eb > 0 do
      {:alias, st.out_node, st.src, SymDim.mul(elem_off, eb)}
    else
      :unsupported
    end
  end

  defp lower_stage({:rms_norm, st}, _all_nodes, _aliases, _input_slots) do
    in_type = Map.get(st, :input_type, st.type)
    gamma_type = Map.get(st, :gamma_type, st.type)

    if st.type in @float_types and in_type == st.type and
         (is_nil(st.gamma) or gamma_type == st.type) do
      {:ops,
       [
         {:rms_norm,
          %{
            in_id: st.input,
            gamma_id: st.gamma,
            out_id: st.out_node,
            type: st.type,
            rows: st.rows,
            cols: st.cols,
            eps: st.eps * 1.0,
            denom: st.denom * 1.0,
            gamma_shift: Map.get(st, :gamma_shift, 0.0) * 1.0,
            cast_before_gamma?:
              Map.get(st, :cast_before_gamma?, false) and st.type in [{:f, 16}, {:bf, 16}],
            round_shift?:
              Map.get(st, :gamma_shift, 0.0) != 0.0 and
                Map.get(st, :gamma_shift_type, st.type) in [{:f, 16}, {:bf, 16}]
          }}
       ]}
    else
      :unsupported
    end
  end

  defp lower_stage({:quant_matmul, st}, _all_nodes, _aliases, _input_slots) do
    cond do
      st.mode == :mxfp4 and st.bits == 4 and st.group_size == 32 and
        st.type in @float_types and st.x_type == st.type and st.scale_type == {:u, 8} ->
        {:ops,
         [
           {:qmm_mxfp4,
            %{
              x_id: st.x,
              w_id: st.packed,
              s_id: st.scales,
              res_id: Map.get(st, :residual),
              out_id: st.out_node,
              type: st.type,
              m: st.m,
              n: st.n,
              k: st.k
            }}
         ]}

      st.bits in [3, 4, 6, 8] and st.group_size in [32, 64, 128] and
        st.mode in [:affine, :symmetric] and
        st.type in @float_types and st.x_type == st.type and st.scale_type == st.type ->
        {:ops,
         [
           {:qmm,
            %{
              x_id: st.x,
              w_id: st.packed,
              s_id: st.scales,
              b_id: st.biases,
              res_id: Map.get(st, :residual),
              out_id: st.out_node,
              type: st.type,
              bits: st.bits,
              group_size: st.group_size,
              has_bias?: st.mode == :affine,
              m: st.m,
              n: st.n,
              k: st.k
            }}
         ]}

      true ->
        :unsupported
    end
  end

  defp lower_stage({:quant_dequantize, st}, _all_nodes, _aliases, _input_slots) do
    cond do
      st.mode == :mxfp4 and st.bits == 4 and st.group_size == 32 and st.type in @float_types ->
        {:ops,
         [
           {:quant_dequant_mxfp4,
            %{
              w_id: st.packed,
              s_id: st.scales,
              out_id: st.out_node,
              type: st.type,
              rows: st.rows,
              k: st.k
            }}
         ]}

      st.bits in [3, 4, 6, 8] and st.group_size in [32, 64, 128] and
        st.mode in [:affine, :symmetric] and st.type in @float_types ->
        {:ops,
         [
           {:quant_dequant,
            %{
              w_id: st.packed,
              s_id: st.scales,
              b_id: st.biases,
              out_id: st.out_node,
              type: st.type,
              bits: st.bits,
              group_size: st.group_size,
              has_bias?: st.mode == :affine,
              rows: st.rows,
              k: st.k
            }}
         ]}

      true ->
        :unsupported
    end
  end

  defp lower_stage({:gather_quant_matmul, st}, _all_nodes, _aliases, _input_slots) do
    bits_gs_ok? =
      (st.bits == 4 and st.group_size == 64) or
        (st.bits in [3, 6] and st.group_size in [32, 64, 128])

    if bits_gs_ok? and
         st.mode in [:affine, :symmetric] and
         st.type in [{:bf, 16}, {:f, 16}] and
         st.x_type == st.type and st.scale_type == st.type and
         st.rhs_idx_type in [{:s, 32}, {:s, 64}] and
         st.lhs_idx_type in [nil, {:s, 32}, {:s, 64}] and
         st.x_mode in [:broadcast_t, :per_pair, :lhs_indexed] do
      {:ops,
       [
         {:gather_qmm,
          %{
            id: st.id,
            x_id: st.x,
            w_id: st.packed,
            s_id: st.scales,
            b_id: st.biases,
            rhs_idx_id: st.rhs_indices,
            lhs_idx_id: st.lhs_indices,
            out_id: st.out_node,
            type: st.type,
            bits: st.bits,
            group_size: st.group_size,
            has_bias?: st.mode == :affine,
            rhs_idx_is_s32?: st.rhs_idx_type == {:s, 32},
            lhs_idx_is_s32?: st.lhs_idx_type == {:s, 32},
            e: st.e,
            n: st.n,
            k: st.k,
            pairs: st.pairs,
            m_lhs: st.m_lhs,
            t_dim: st.t_dim,
            x_mode: st.x_mode
          }}
       ]}
    else
      :unsupported
    end
  end

  defp lower_stage({:dot, st}, _all_nodes, _aliases, _input_slots) do
    case classify_dense_gemm(st) do
      {:ok, spec} ->
        {:ops, [{:gemm, Map.put(spec, :res_id, nil)}]}

      :unsupported ->
        case classify_mixed_gemm(st) do
          {:ok, spec} ->
            {:ops, [{:gemm_mixed, Map.put(spec, :res_id, nil)}]}

          :unsupported ->
            case classify_gemm_v2(st) do
              {:ok, spec} -> {:ops, [{:gemm_v2, Map.put(spec, :res_id, nil)}]}
              :unsupported -> :unsupported
            end
        end
    end
  end

  defp lower_stage({:dot_fused, st}, all_nodes, _aliases, _input_slots) do
    dot = st.dot

    case classify_dense_gemm(%{dot | out_node: st.out_node}) do
      {:ok, spec} ->
        case extract_simple_residual_add(st, all_nodes) do
          {:ok, res_id} ->
            {:ops, [{:gemm, spec |> Map.put(:res_id, res_id) |> Map.put(:out_id, st.out_node)}]}

          :unsupported ->
            :unsupported
        end

      :unsupported ->
        case classify_mixed_gemm(%{dot | out_node: st.out_node}) do
          {:ok, spec} ->
            case extract_simple_residual_add(st, all_nodes) do
              {:ok, res_id} ->
                {:ops,
                 [
                   {:gemm_mixed,
                    spec |> Map.put(:res_id, res_id) |> Map.put(:out_id, st.out_node)}
                 ]}

              :unsupported ->
                :unsupported
            end

          :unsupported ->
            with {:ok, spec} <- classify_gemm_v2(%{dot | out_node: st.out_node}),
                 {:ok, res_id} <- extract_simple_residual_add(st, all_nodes) do
              {:ops,
               [{:gemm_v2, spec |> Map.put(:res_id, res_id) |> Map.put(:out_id, st.out_node)}]}
            else
              _ -> :unsupported
            end
        end
    end
  end

  defp lower_stage({:qkv_post, st}, _all_nodes, _aliases, _input_slots) do
    dyn_ids = st.scatter_dyn_start_ids

    with true <- st.type in @float_types,
         true <- length(dyn_ids) <= 1,
         true <- length(st.q_outer_dims) in [2, 3],
         true <- length(st.k_outer_dims) in [2, 3],
         {:ok, q_cs} <- extract_rope_cs_strides(st.q_outer_dims, st.cos_shape, st.cos_axes),
         {:ok, k_cs} <- extract_rope_cs_strides(st.k_outer_dims, st.cos_shape, st.cos_axes),
         {:ok, q_ss} <- extract_rope_cs_strides(st.q_outer_dims, st.sin_shape, st.sin_axes),
         {:ok, k_ss} <- extract_rope_cs_strides(st.k_outer_dims, st.sin_shape, st.sin_axes),
         true <- q_cs.sb == k_cs.sb and q_cs.ss == k_cs.ss and q_cs.sh == k_cs.sh,
         true <- q_ss.sb == k_ss.sb and q_ss.ss == k_ss.ss and q_ss.sh == k_ss.sh,
         true <- q_cs.last_unit? == k_cs.last_unit? and q_ss.last_unit? == k_ss.last_unit?,
         {:ok, scatter_info} <- extract_qkv_scatter(st) do
      eb = Metal4Plan.elem_bytes(st.type)
      kv_bytes = SymDim.mul(st.kv_size, eb)

      {:ops,
       [
         {:qkv_post,
          %{
            type: st.type,
            half: st.half,
            q_rows: st.q_rows,
            k_rows: st.k_rows,
            kv_size: st.kv_size,
            kv_bytes: kv_bytes,
            q_input: st.q_input,
            k_input: st.k_input,
            v_input: st.v_input,
            cos: st.cos,
            sin: st.sin,
            q_out: st.q_out,
            k_target: st.k_target,
            v_target: st.v_target,
            k_out: st.k_out,
            v_out: st.v_out,
            k_slice_out: Map.get(st, :k_slice_out),
            v_slice_out: Map.get(st, :v_slice_out),
            q_norm_denom: st.q_norm_denom,
            q_norm_eps: st.q_norm_eps,
            q_norm_gamma: st.q_norm_gamma,
            q_cbg?: Map.get(st, :q_norm_cast_before_gamma?, false),
            k_norm_denom: st.k_norm_denom,
            k_norm_eps: st.k_norm_eps,
            k_norm_gamma: st.k_norm_gamma,
            k_cbg?: Map.get(st, :k_norm_cast_before_gamma?, false),
            cs_full?: st.cs_full?,
            cos_last_unit?: q_cs.last_unit?,
            sin_last_unit?: q_ss.last_unit?,
            q_slice_stride: Map.get(st, :q_slice_stride) || 0,
            q_slice_off: Map.get(st, :q_slice_off) || 0,
            q_slice_heads: Map.get(st, :q_slice_heads) || 1,
            k_slice_stride: Map.get(st, :k_slice_stride) || 0,
            k_slice_off: Map.get(st, :k_slice_off) || 0,
            k_slice_heads: Map.get(st, :k_slice_heads) || 1,
            v_slice_stride: Map.get(st, :v_slice_stride) || 0,
            v_slice_off: Map.get(st, :v_slice_off) || 0,
            v_slice_heads: Map.get(st, :v_slice_heads) || 1,
            seq_dim: q_cs.seq_dim,
            k_seq_dim: k_cs.seq_dim,
            hq_dim: q_cs.h_dim,
            hkv_dim: k_cs.h_dim,
            cos_sb: q_cs.sb,
            cos_ss: q_cs.ss,
            cos_sh: q_cs.sh,
            sin_sb: q_ss.sb,
            sin_ss: q_ss.ss,
            sin_sh: q_ss.sh,
            scatter: scatter_info
          }}
       ]}
    else
      _ -> :unsupported
    end
  end

  defp lower_stage({:flash_attention, st}, _all_nodes, _aliases, _input_slots) do
    h_q = st.heads
    h_kv = Map.get(st, :kv_heads, h_q)
    d = st.head_dim
    q_layout = Map.get(st, :q_layout) || Map.get(st, :layout)
    k_layout = Map.get(st, :k_layout, q_layout)
    v_layout = Map.get(st, :v_layout, q_layout)
    o_layout = Map.get(st, :o_layout, q_layout)
    mask_kind = st.mask_kind

    uniform_layout? =
      q_layout in [:bshd, :shd, :bhsd, :hsd] and
        k_layout == q_layout and
        v_layout == q_layout and
        o_layout == q_layout

    valid_basic? =
      st.type in @float_types and
        uniform_layout? and
        mask_kind in [:none, :causal, :kv_mask] and
        (mask_kind != :kv_mask or Map.get(st, :mask_type, {:u, 8}) == {:u, 8}) and
        is_integer(h_q) and is_integer(h_kv) and h_kv > 0 and rem(h_q, h_kv) == 0 and
        is_integer(d) and d > 0 and d <= 256

    can_prefill? = d in [64, 128] or (d == 256 and st.type in [{:bf, 16}, {:f, 16}])
    static_decode? = SymDim.static_int?(st.seq) and st.seq <= 8

    if valid_basic? and (can_prefill? or static_decode?) do
      {:ops,
       [
         {:flash_attention,
          %{
            id: st.id,
            q_id: st.q,
            k_id: st.k,
            v_id: st.v,
            mask_id: if(mask_kind == :kv_mask, do: Map.get(st, :mask), else: nil),
            out_id: st.out_node,
            type: st.type,
            b: Map.get(st, :batch, 1),
            h_q: h_q,
            h_kv: h_kv,
            s_q: st.seq,
            s_kv: Map.get(st, :kv_seq, st.seq),
            d: d,
            scale: st.scale * 1.0,
            bshd?: q_layout in [:shd, :bshd],
            causal?: mask_kind == :causal,
            has_mask?: mask_kind == :kv_mask and not is_nil(Map.get(st, :mask)),
            mask_batched?: Map.get(st, :mask_batched?, false)
          }}
       ]}
    else
      :unsupported
    end
  end

  defp lower_stage({:split_elem, st}, _all_nodes, _aliases, _input_slots) do
    out_nodes = Map.get(st, :out_nodes) || [st.out_node]

    with true <- st.type in @float_types,
         [out_id] <- out_nodes,
         [] <- st.extra_inputs,
         {:ok, gate_off, up_off, silu_on_up?} <-
           match_split_swiglu(st.nodes, st.slice_inputs, out_id) do
      rows =
        st.shape
        |> Tuple.to_list()
        |> Enum.drop(-1)
        |> Enum.reduce(1, &SymDim.mul(&2, &1))

      {:ops,
       [
         {:split_swiglu,
          %{
            src_id: st.src,
            out_id: out_id,
            type: st.type,
            rows: rows,
            src_last: st.src_last,
            dst_last: st.dst_last,
            gate_off: gate_off,
            up_off: up_off,
            silu_on_up?: silu_on_up?
          }}
       ]}
    else
      _ -> :unsupported
    end
  end

  defp lower_stage({:gather, st}, _all_nodes, _aliases, _input_slots) do
    eb = Metal4Plan.elem_bytes(st.type)

    if st.axes == [0] and st.indices_type in [{:s, 64}, {:s, 32}] and eb > 0 do
      in_dims = Tuple.to_list(st.input_shape)
      table_rows = hd(in_dims)
      row_elems = in_dims |> tl() |> Enum.reduce(1, &SymDim.mul(&2, &1))
      row_bytes = SymDim.mul(row_elems, eb)
      num_indices = Types.shape_size(st.indices_shape)

      {:ops,
       [
         {:gather_1d,
          %{
            table_id: st.input,
            indices_id: st.indices,
            out_id: st.out_node,
            num_indices: num_indices,
            row_bytes: row_bytes,
            table_rows: table_rows,
            idx_is_s32?: st.indices_type == {:s, 32}
          }}
       ]}
    else
      :unsupported
    end
  end

  defp lower_stage({:slice, st}, _all_nodes, _aliases, _input_slots) do
    eb = Metal4Plan.elem_bytes(st.type)
    rank = tuple_size(st.out_shape)

    unit_stride? = Enum.all?(st.strides, &SymDim.static_eq?(&1, 1))

    all_static_starts? =
      Enum.all?(st.starts, fn {tag, _} -> tag in [:static, :clamped_static] end)

    if eb in [1, 2, 4, 8] and rank >= 1 and rank <= 6 and unit_stride? and all_static_starts? do
      {:ops,
       [
         {:slice_nd,
          %{
            src_id: st.input,
            out_id: st.out_node,
            elem_bytes: eb,
            out_shape: st.out_shape,
            in_shape: st.input_shape,
            starts: Enum.map(st.starts, fn {_tag, v} -> v end),
            total_elems: st.size
          }}
       ]}
    else
      :unsupported
    end
  end

  defp lower_stage({:put_slice, st}, _all_nodes, _aliases, _input_slots) do
    eb = Metal4Plan.elem_bytes(st.type)
    rank = tuple_size(st.out_shape)

    dyn_axes =
      st.starts
      |> Enum.with_index()
      |> Enum.filter(&match?({{:dynamic, _}, _}, &1))

    if eb in [1, 2, 4, 8] and rank >= 1 and rank <= 6 and length(dyn_axes) <= 1 do
      {dyn_axis, dyn_id, dyn_is_s32?} =
        case dyn_axes do
          [] ->
            {0xFF, nil, false}

          [{{:dynamic, sid}, ax}] ->
            st_type = Map.fetch!(st.dyn_start_types, sid)
            {ax, sid, st_type == {:s, 32}}
        end

      if dyn_axis != 0xFF and Map.fetch!(st.dyn_start_types, dyn_id) not in [{:s, 64}, {:s, 32}] do
        :unsupported
      else
        {:ops,
         [
           {:put_slice_nd,
            %{
              target_id: st.target,
              slice_id: st.slice,
              out_id: st.out_node,
              dyn_id: dyn_id,
              dyn_axis: dyn_axis,
              dyn_is_s32?: dyn_is_s32?,
              elem_bytes: eb,
              out_shape: st.out_shape,
              slice_shape: st.slice_shape,
              starts: st.starts,
              out_bytes: SymDim.mul(st.size, eb),
              slice_elems: Types.shape_size(st.slice_shape)
            }}
         ]}
      end
    else
      :unsupported
    end
  end

  defp lower_stage({:arg_reduce, st}, _all_nodes, _aliases, _input_slots) do
    in_code = Metal4Plan.arg_reduce_in_code(st.input_type)
    out_code = Metal4Plan.arg_reduce_out_code(st.type)
    rank = tuple_size(st.input_shape)
    last_axes = Enum.to_list((rank - length(st.axes))..(rank - 1)//1)

    if in_code != nil and out_code != nil and st.op in [:argmax, :argmin] and
         st.tie_break in [:low, :high] and Enum.sort(st.axes) == last_axes do
      in_dims = Tuple.to_list(st.input_shape)
      red_size = st.axes |> Enum.map(&Enum.at(in_dims, &1)) |> Enum.reduce(1, &SymDim.mul(&2, &1))
      outer_size = st.size

      {:ops,
       [
         {:arg_reduce,
          %{
            id: st.id,
            in_id: st.input,
            out_id: st.out_node,
            outer_size: outer_size,
            red_size: red_size,
            in_dtype: in_code,
            out_dtype: out_code,
            is_min?: st.op == :argmin,
            tie_high?: st.tie_break == :high
          }}
       ]}
    else
      :unsupported
    end
  end

  defp lower_stage({:top_k, st}, _all_nodes, _aliases, _input_slots) do
    norm_mode =
      case st.norm do
        :none -> 0
        :softmax -> 1
        :sum -> 2
        _ -> nil
      end

    val_code = float_dtype_code(st.val_type)

    idx_code =
      case st.idx_type do
        {:s, 32} -> 0
        {:s, 64} -> 1
        _ -> nil
      end

    if st.input_type in @float_types and norm_mode != nil and val_code != nil and idx_code != nil and
         is_integer(st.k) and st.k >= 1 and st.k <= 64 do
      {:ops,
       [
         {:top_k_norm,
          %{
            in_id: st.input,
            val_id: st.val_node,
            idx_id: st.idx_node,
            in_type: st.input_type,
            val_dtype: val_code,
            idx_dtype: idx_code,
            norm_mode: norm_mode,
            rows: st.rows,
            cols: st.cols,
            k: st.k
          }}
       ]}
    else
      :unsupported
    end
  end

  defp lower_stage({:weighted_combine, st}, _all_nodes, _aliases, _input_slots) do
    x_code = float_dtype_code(st.x_type)
    w_code = float_dtype_code(st.weights_type)
    res_code = if st.residual != nil, do: float_dtype_code(st.res_type), else: 0
    rg_id = Map.get(st, :res_gate)
    rg_type = Map.get(st, :res_gate_type)
    rg_mode = Map.get(st, :res_gate_mode, :none)
    rg_code = if rg_id != nil, do: float_dtype_code(rg_type), else: 0

    if st.type in @float_types and x_code != nil and w_code != nil and
         (is_nil(st.residual) or res_code != nil) and
         (is_nil(rg_id) or rg_code != nil) do
      {:ops,
       [
         {:weighted_combine,
          %{
            x_id: st.x,
            w_id: st.weights,
            res_id: st.residual,
            res_gate_id: rg_id,
            out_id: st.out_node,
            type: st.type,
            res_type: st.res_type,
            res_gate_type: rg_type,
            res_gate_mode: rg_mode,
            res_gate_bcast?: Map.get(st, :res_gate_bcast?, false),
            res_gate_round?: Map.get(st, :res_gate_round?, false),
            res_round_acc?: Map.get(st, :res_round_acc?, false),
            x_dtype: x_code,
            w_dtype: w_code,
            res_dtype: res_code,
            m_outer: st.m_outer,
            k: st.k,
            d: st.d
          }}
       ]}
    else
      :unsupported
    end
  end

  defp lower_stage(
         {:custom_kernel, %{spec: %{builtin: {kind, attrs}}} = st},
         all_nodes,
         aliases,
         input_slots
       )
       when is_atom(kind) and is_map(attrs) do
    lower_builtin_stage(kind, attrs, st, all_nodes, aliases, input_slots)
  end

  defp lower_stage(_other, _all_nodes, _aliases, _input_slots), do: :unsupported

  defp lower_fused_elem_stage(st, all_nodes, aliases, donated_by_out) do
    out_nodes = Map.get(st, :out_nodes) || [st.out_node]

    # Multi-output fused stages share inputs across outputs; sequential lowering would
    # risk clobbering a donated input in-place before sibling outputs read it.
    case out_nodes do
      [oid] ->
        local_map = Map.new(st.nodes, fn n -> {n.id, n} end)

        case lower_fused_output(oid, local_map, all_nodes, aliases, donated_by_out) do
          {:ok, op} -> {:ops, [op]}
          :unsupported -> :unsupported
        end

      _ ->
        :unsupported
    end
  end

  ## Builtin Native Kernel Lowering

  defp lower_builtin_stage(
         :inplace_elem_binary_group,
         %{ops: ops},
         st,
         all_nodes,
         _aliases,
         _input_slots
       )
       when is_list(ops) and ops != [] do
    k = length(ops)
    expected_in_place = Enum.map(0..(k - 1), fn i -> {i, i, :strict} end)

    if length(st.outputs) == k and length(st.inputs) == 2 * k and
         Map.get(st, :scalar_inputs, []) == [] and
         Map.get(st.spec, :in_place, []) == expected_in_place do
      {state_in_ids, rhs_ids} = Enum.split(st.inputs, k)

      entries =
        Enum.zip([state_in_ids, rhs_ids, st.outputs, ops])
        |> Enum.reduce_while([], fn {s_id, r_id, o_id, op_name}, acc ->
          s_node = Map.fetch!(all_nodes, s_id)
          r_node = Map.fetch!(all_nodes, r_id)
          o_node = Map.fetch!(all_nodes, o_id)

          op_code =
            if op_name in [:add, :subtract, :multiply, :divide, :max, :min] do
              Metal4Plan.binary_op_code(op_name)
            else
              nil
            end

          rhs_is_scalar? =
            r_node.shape != o_node.shape and
              SymDim.static_eq?(Types.shape_size(r_node.shape), 1)

          valid? =
            op_code != nil and
              o_node.type in @float_types and
              s_node.type == o_node.type and
              r_node.type == o_node.type and
              s_node.shape == o_node.shape and
              (r_node.shape == o_node.shape or rhs_is_scalar?)

          if valid? do
            total_elems = Types.shape_size(o_node.shape)
            eb = Metal4Plan.elem_bytes(o_node.type)

            entry = %{
              state_in_id: s_id,
              rhs_id: r_id,
              out_id: o_id,
              type: o_node.type,
              op: op_code,
              total_elems: total_elems,
              bytes: SymDim.mul(total_elems, eb),
              rhs_is_scalar?: rhs_is_scalar?
            }

            {:cont, [entry | acc]}
          else
            {:halt, :unsupported}
          end
        end)

      case entries do
        :unsupported ->
          :unsupported

        rev_entries ->
          {:ops, [{:inplace_elem_binary_group, %{entries: Enum.reverse(rev_entries)}}]}
      end
    else
      :unsupported
    end
  end

  defp lower_builtin_stage(
         :causal_depthwise_conv1d,
         %{
           dilation: dil,
           activation: activation,
           has_bias?: has_bias?,
           has_mask?: has_mask?,
           round_conv?: round_conv?
         } = attrs,
         st,
         all_nodes,
         _aliases,
         _input_slots
       )
       when is_integer(dil) and dil >= 1 and activation in [nil, :silu] and
              is_boolean(has_bias?) and is_boolean(has_mask?) and is_boolean(round_conv?) do
    tree_verify? = Map.get(attrs, :tree_verify_readonly?, false)

    cond do
      not is_boolean(tree_verify?) ->
        :unsupported

      tree_verify? and has_mask? ->
        :unsupported

      tree_verify? ->
        expected_in = 4 + if(has_bias?, do: 1, else: 0)

        with true <- length(st.inputs) == expected_in,
             [y_id] <- st.outputs,
             [] <- Map.get(st, :scalar_inputs, []),
             [] <- Map.get(st.spec, :in_place, []),
             [x_id, w_id, st_in_id | rest] <- st.inputs do
          {bias_id, rest} = if has_bias?, do: {hd(rest), tl(rest)}, else: {nil, rest}
          [parents_id] = rest

          x_node = Map.fetch!(all_nodes, x_id)
          w_node = Map.fetch!(all_nodes, w_id)
          st_in_node = Map.fetch!(all_nodes, st_in_id)
          parents_node = Map.fetch!(all_nodes, parents_id)
          y_node = Map.fetch!(all_nodes, y_id)

          k_dim =
            case w_node.shape do
              {_wc, k} -> k
              {_wc, k, 1} -> k
              _ -> nil
            end

          valid_shapes? =
            x_node.type in @float_types and
              w_node.type == x_node.type and
              st_in_node.type == x_node.type and
              y_node.type == x_node.type and
              parents_node.type == {:s, 32} and
              tuple_size(x_node.shape) == 3 and
              tuple_size(st_in_node.shape) == 3 and
              tuple_size(parents_node.shape) == 1 and
              is_integer(k_dim) and k_dim >= 1 and k_dim <= 8 and
              y_node.shape == x_node.shape and
              (is_nil(bias_id) or Map.fetch!(all_nodes, bias_id).type == x_node.type)

          if valid_shapes? do
            {b_dim, t_dim, c_dim} = x_node.shape
            {p_dim} = parents_node.shape
            state_rows = (k_dim - 1) * dil

            tree_ok? =
              p_dim == t_dim and dil <= 1024 and
                (not SymDim.static_int?(t_dim) or (t_dim >= 1 and t_dim <= 32))

            if tree_ok? do
              eb = Metal4Plan.elem_bytes(x_node.type)
              state_bytes = SymDim.mul(Types.shape_size(st_in_node.shape), eb)

              {:ops,
               [
                 {:causal_depthwise_conv1d,
                  %{
                    x_id: x_id,
                    w_id: w_id,
                    bias_id: bias_id,
                    mask_id: parents_id,
                    state_in_id: st_in_id,
                    state_out_id: nil,
                    y_id: y_id,
                    type: x_node.type,
                    b: b_dim,
                    t: t_dim,
                    c: c_dim,
                    ksz: k_dim,
                    dil: dil,
                    state_rows: state_rows,
                    state_bytes: state_bytes,
                    apply_silu?: activation == :silu,
                    round_conv?: activation == :silu and round_conv?,
                    tree_verify_readonly?: true,
                    commit_path_only?: false,
                    max_accept: 0
                  }}
               ]}
            else
              :unsupported
            end
          else
            :unsupported
          end
        else
          _ -> :unsupported
        end

      true ->
        expected_in = 3 + if(has_bias?, do: 1, else: 0) + if(has_mask?, do: 1, else: 0)

        with true <- length(st.inputs) == expected_in,
             [y_id, st_out_id] <- st.outputs,
             [] <- Map.get(st, :scalar_inputs, []),
             [{1, 2, :strict}] <- Map.get(st.spec, :in_place, []),
             [x_id, w_id, st_in_id | rest] <- st.inputs do
          {bias_id, rest} = if has_bias?, do: {hd(rest), tl(rest)}, else: {nil, rest}
          mask_id = if has_mask?, do: hd(rest), else: nil

          x_node = Map.fetch!(all_nodes, x_id)
          w_node = Map.fetch!(all_nodes, w_id)
          st_in_node = Map.fetch!(all_nodes, st_in_id)
          y_node = Map.fetch!(all_nodes, y_id)
          st_out_node = Map.fetch!(all_nodes, st_out_id)

          k_dim =
            case w_node.shape do
              {_wc, k} -> k
              {_wc, k, 1} -> k
              _ -> nil
            end

          valid_shapes? =
            x_node.type in @float_types and
              w_node.type == x_node.type and
              st_in_node.type == x_node.type and
              y_node.type == x_node.type and
              st_out_node.type == x_node.type and
              tuple_size(x_node.shape) == 3 and
              tuple_size(st_in_node.shape) == 3 and
              is_integer(k_dim) and k_dim >= 1 and k_dim <= 8 and
              y_node.shape == x_node.shape and
              st_out_node.shape == st_in_node.shape and
              (is_nil(bias_id) or Map.fetch!(all_nodes, bias_id).type == x_node.type) and
              (is_nil(mask_id) or Map.fetch!(all_nodes, mask_id).type == {:u, 8})

          if valid_shapes? do
            {b_dim, t_dim, c_dim} = x_node.shape
            state_rows = (k_dim - 1) * dil

            mask_work_ok? =
              not has_mask? or
                (dil <= 1024 and
                   (not SymDim.static_int?(t_dim) or t_dim * state_rows <= 4_194_304))

            if mask_work_ok? do
              eb = Metal4Plan.elem_bytes(x_node.type)
              state_bytes = SymDim.mul(Types.shape_size(st_in_node.shape), eb)

              {:ops,
               [
                 {:causal_depthwise_conv1d,
                  %{
                    x_id: x_id,
                    w_id: w_id,
                    bias_id: bias_id,
                    mask_id: mask_id,
                    state_in_id: st_in_id,
                    state_out_id: st_out_id,
                    y_id: y_id,
                    type: x_node.type,
                    b: b_dim,
                    t: t_dim,
                    c: c_dim,
                    ksz: k_dim,
                    dil: dil,
                    state_rows: state_rows,
                    state_bytes: state_bytes,
                    apply_silu?: activation == :silu,
                    round_conv?: activation == :silu and round_conv?,
                    tree_verify_readonly?: false,
                    commit_path_only?: false,
                    max_accept: 0
                  }}
               ]}
            else
              :unsupported
            end
          else
            :unsupported
          end
        else
          _ -> :unsupported
        end
    end
  end

  defp lower_builtin_stage(
         :commit_conv1d_path,
         %{},
         st,
         all_nodes,
         _aliases,
         _input_slots
       ) do
    with [x_id, st_in_id, path_id] <- st.inputs,
         [st_out_id] <- st.outputs,
         [] <- Map.get(st, :scalar_inputs, []),
         [{0, 1, :strict}] <- Map.get(st.spec, :in_place, []) do
      x_node = Map.fetch!(all_nodes, x_id)
      st_in_node = Map.fetch!(all_nodes, st_in_id)
      path_node = Map.fetch!(all_nodes, path_id)
      st_out_node = Map.fetch!(all_nodes, st_out_id)

      valid? =
        x_node.type in @float_types and
          st_in_node.type == x_node.type and
          st_out_node.type == x_node.type and
          path_node.type == {:s, 32} and
          tuple_size(x_node.shape) == 3 and
          tuple_size(st_in_node.shape) == 3 and
          st_out_node.shape == st_in_node.shape and
          tuple_size(path_node.shape) == 1

      if valid? do
        {b_dim, t_dim, c_dim} = x_node.shape
        {sb_dim, s_dim, sc_dim} = st_in_node.shape
        {plen_dim} = path_node.shape
        max_accept_dim = SymDim.sub(plen_dim, 1)

        dims_ok? =
          sb_dim == b_dim and sc_dim == c_dim and
            is_integer(s_dim) and s_dim >= 0 and s_dim <= 1024 and
            (not SymDim.static_int?(max_accept_dim) or
               (max_accept_dim >= 1 and max_accept_dim <= 32))

        if dims_ok? do
          eb = Metal4Plan.elem_bytes(x_node.type)
          state_bytes = SymDim.mul(Types.shape_size(st_in_node.shape), eb)

          {:ops,
           [
             {:causal_depthwise_conv1d,
              %{
                x_id: x_id,
                w_id: nil,
                bias_id: nil,
                mask_id: path_id,
                state_in_id: st_in_id,
                state_out_id: st_out_id,
                y_id: nil,
                type: x_node.type,
                b: b_dim,
                t: t_dim,
                c: c_dim,
                ksz: 0,
                dil: 0,
                state_rows: s_dim,
                state_bytes: state_bytes,
                apply_silu?: false,
                round_conv?: false,
                tree_verify_readonly?: false,
                commit_path_only?: true,
                max_accept: max_accept_dim
              }}
           ]}
        else
          :unsupported
        end
      else
        :unsupported
      end
    else
      _ -> :unsupported
    end
  end

  defp lower_builtin_stage(
         :rms_norm_ex,
         %{
           group_size: group_size_attr,
           gamma_mode: gamma_mode,
           eps: eps,
           gamma_shift: gamma_shift,
           cast_before_gamma?: cbg?,
           round_shift?: round_shift?,
           gate_activation: gate_act,
           round_before_gate?: rbg?,
           has_preadd?: has_preadd?,
           round_preadd?: round_preadd?
         },
         st,
         all_nodes,
         _aliases,
         _input_slots
       )
       when gamma_mode in [:none, :per_group, :full] and
              gate_act in [:none, :sigmoid, :silu, :sigmoid_native] do
    has_gamma? = gamma_mode != :none
    has_gate? = gate_act != :none

    expected_in =
      1 + if(has_gamma?, do: 1, else: 0) + if(has_gate?, do: 1, else: 0) +
        if(has_preadd?, do: 1, else: 0)

    with true <- length(st.inputs) == expected_in,
         [out_id] <- st.outputs,
         [] <- Map.get(st, :scalar_inputs, []),
         [{0, 0, :strict}] <- Map.get(st.spec, :in_place, []),
         [x_id | rest] <- st.inputs do
      {gamma_id, rest} = if has_gamma?, do: {hd(rest), tl(rest)}, else: {nil, rest}
      {gate_id, rest} = if has_gate?, do: {hd(rest), tl(rest)}, else: {nil, rest}
      res_id = if has_preadd?, do: hd(rest), else: nil

      x_node = Map.fetch!(all_nodes, x_id)
      out_node = Map.fetch!(all_nodes, out_id)
      rank = tuple_size(x_node.shape)

      if rank >= 1 and x_node.type in @float_types and out_node.type == x_node.type and
           out_node.shape == x_node.shape and
           (is_nil(gamma_id) or Map.fetch!(all_nodes, gamma_id).type == x_node.type) and
           (is_nil(gate_id) or
              (Map.fetch!(all_nodes, gate_id).type == x_node.type and
                 Map.fetch!(all_nodes, gate_id).shape == x_node.shape)) and
           (is_nil(res_id) or
              (Map.fetch!(all_nodes, res_id).type == x_node.type and
                 Map.fetch!(all_nodes, res_id).shape == x_node.shape)) do
        dims = Tuple.to_list(x_node.shape)
        cols = List.last(dims)
        rows = dims |> Enum.drop(-1) |> Enum.reduce(1, &SymDim.mul(&2, &1))

        group_size = if group_size_attr == :full, do: cols, else: group_size_attr

        gate_act_code =
          case gate_act do
            :none -> 0
            :sigmoid -> 1
            :silu -> 2
            :sigmoid_native -> 3
          end

        {:ops,
         [
           {:rms_norm_ex,
            %{
              in_id: x_id,
              gamma_id: gamma_id,
              gate_id: gate_id,
              res_id: res_id,
              out_id: out_id,
              type: x_node.type,
              rows: rows,
              cols: cols,
              group_size: group_size,
              gamma_mode: gamma_mode,
              eps: eps * 1.0,
              gamma_shift: gamma_shift * 1.0,
              cast_before_gamma?: cbg? and x_node.type in [{:f, 16}, {:bf, 16}],
              round_shift?: round_shift? and x_node.type in [{:f, 16}, {:bf, 16}],
              gate_act: gate_act_code,
              round_before_gate?: rbg? and x_node.type in [{:f, 16}, {:bf, 16}],
              has_preadd?: has_preadd?,
              round_preadd?: round_preadd? and x_node.type in [{:f, 16}, {:bf, 16}]
            }}
         ]}
      else
        :unsupported
      end
    else
      _ -> :unsupported
    end
  end

  defp lower_builtin_stage(
         :gated_group_mean,
         %{groups: groups, out_mean?: out_mean?, round_inter?: round_inter?},
         st,
         all_nodes,
         _aliases,
         _input_slots
       )
       when is_integer(groups) and groups >= 1 and groups <= 64 and
              is_boolean(out_mean?) and is_boolean(round_inter?) do
    with [w_id, x_id] <- st.inputs,
         [out_id] <- st.outputs,
         [] <- Map.get(st, :scalar_inputs, []),
         [] <- Map.get(st.spec, :in_place, []) do
      w_node = Map.fetch!(all_nodes, w_id)
      x_node = Map.fetch!(all_nodes, x_id)
      out_node = Map.fetch!(all_nodes, out_id)
      rank = tuple_size(x_node.shape)

      if rank >= 1 and x_node.type in @float_types and w_node.type == x_node.type and
           out_node.type == x_node.type and w_node.shape == x_node.shape and
           tuple_size(out_node.shape) == rank do
        dims = Tuple.to_list(x_node.shape)
        cols = List.last(dims)
        d = elem(out_node.shape, rank - 1)
        m = dims |> Enum.drop(-1) |> Enum.reduce(1, &SymDim.mul(&2, &1))

        if is_integer(cols) and is_integer(d) and d > 0 and cols == groups * d do
          {:ops,
           [
             {:gated_group_mean,
              %{
                w_id: w_id,
                x_id: x_id,
                out_id: out_id,
                type: x_node.type,
                m: m,
                g: groups,
                d: d,
                out_mean?: out_mean?,
                round_inter?: round_inter? and x_node.type in [{:bf, 16}, {:f, 16}]
              }}
           ]}
        else
          :unsupported
        end
      else
        :unsupported
      end
    else
      _ -> :unsupported
    end
  end

  defp lower_builtin_stage(
         :bcast_gated_add,
         %{
           groups: groups,
           offset: offset,
           activation: act,
           scale_div: scale_div,
           scale_mul: scale_mul,
           round_act?: round_act?
         },
         st,
         all_nodes,
         _aliases,
         _input_slots
       )
       when is_integer(groups) and groups >= 1 and groups <= 64 and
              is_integer(offset) and offset >= 0 and
              act in [:none, :sigmoid_scale] and
              is_number(scale_div) and scale_div > 0 and is_number(scale_mul) and
              is_boolean(round_act?) do
    with [base_id, src_id, sc_id] <- st.inputs,
         [out_id] <- st.outputs,
         [] <- Map.get(st, :scalar_inputs, []),
         [{0, 0, :strict}] <- Map.get(st.spec, :in_place, []) do
      base_node = Map.fetch!(all_nodes, base_id)
      src_node = Map.fetch!(all_nodes, src_id)
      sc_node = Map.fetch!(all_nodes, sc_id)
      out_node = Map.fetch!(all_nodes, out_id)
      rank = tuple_size(base_node.shape)

      scale_ok? =
        if act == :sigmoid_scale do
          if base_node.type == {:f, 16} and round_act? do
            scale_div >= 6.103515625e-5 and scale_div <= 65_504.0 and abs(scale_mul) <= 65_504.0
          else
            scale_div >= 1.1754943508222875e-38 and scale_div <= 3.4028234663852886e38 and
              abs(scale_mul) <= 3.4028234663852886e38
          end
        else
          true
        end

      if rank >= 1 and base_node.type in @float_types and scale_ok? and
           src_node.type == base_node.type and sc_node.type == base_node.type and
           out_node.type == base_node.type and out_node.shape == base_node.shape and
           tuple_size(src_node.shape) == rank and tuple_size(sc_node.shape) == rank do
        dims = Tuple.to_list(base_node.shape)
        cols = List.last(dims)
        d = elem(src_node.shape, rank - 1)
        s_stride = elem(sc_node.shape, rank - 1)
        m = dims |> Enum.drop(-1) |> Enum.reduce(1, &SymDim.mul(&2, &1))

        if is_integer(cols) and is_integer(d) and d > 0 and cols == groups * d and
             is_integer(s_stride) and offset + groups <= s_stride do
          {:ops,
           [
             {:bcast_gated_add,
              %{
                base_id: base_id,
                src_id: src_id,
                scale_id: sc_id,
                out_id: out_id,
                type: base_node.type,
                m: m,
                g: groups,
                d: d,
                s_stride: s_stride,
                s_off: offset,
                act_mode: if(act == :sigmoid_scale, do: 1, else: 0),
                scale_div: scale_div * 1.0,
                scale_mul: scale_mul * 1.0,
                round_act?: round_act? and base_node.type in [{:bf, 16}, {:f, 16}]
              }}
           ]}
        else
          :unsupported
        end
      else
        :unsupported
      end
    else
      _ -> :unsupported
    end
  end

  defp lower_builtin_stage(
         :gated_delta,
         %{
           mode: mode,
           normalize_qk?: norm_qk?,
           eps: eps,
           beta_is_f32?: beta_is_f32?,
           alog_is_f32?: alog_is_f32?,
           has_mask?: has_mask?
         },
         st,
         all_nodes,
         _aliases,
         _input_slots
       )
       when mode in [:direct, :from_ab] and is_boolean(norm_qk?) and is_number(eps) and
              is_boolean(beta_is_f32?) and is_boolean(alog_is_f32?) and is_boolean(has_mask?) do
    {expected_in, state_in_idx} =
      case mode do
        :direct -> {6 + if(has_mask?, do: 1, else: 0), 5}
        :from_ab -> {8 + if(has_mask?, do: 1, else: 0), 7}
      end

    expected_in_place = [{1, state_in_idx, :strict}]

    with true <- length(st.inputs) == expected_in,
         [y_id, st_out_id] <- st.outputs,
         [] <- Map.get(st, :scalar_inputs, []),
         ^expected_in_place <- Map.get(st.spec, :in_place, []) do
      {q_id, k_id, v_id, g_or_a_id, beta_or_b_id, a_log_id, dt_bias_id, st_in_id, mask_id} =
        case {mode, st.inputs} do
          {:direct, [q, k, v, g, beta, st_in]} ->
            {q, k, v, g, beta, nil, nil, st_in, nil}

          {:direct, [q, k, v, g, beta, st_in, mask]} ->
            {q, k, v, g, beta, nil, nil, st_in, mask}

          {:from_ab, [q, k, v, a, b_in, a_log, dt_bias, st_in]} ->
            {q, k, v, a, b_in, a_log, dt_bias, st_in, nil}

          {:from_ab, [q, k, v, a, b_in, a_log, dt_bias, st_in, mask]} ->
            {q, k, v, a, b_in, a_log, dt_bias, st_in, mask}
        end

      q_node = Map.fetch!(all_nodes, q_id)
      k_node = Map.fetch!(all_nodes, k_id)
      v_node = Map.fetch!(all_nodes, v_id)
      st_in_node = Map.fetch!(all_nodes, st_in_id)
      y_node = Map.fetch!(all_nodes, y_id)
      st_out_node = Map.fetch!(all_nodes, st_out_id)

      valid? =
        q_node.type in @float_types and
          k_node.type == q_node.type and
          v_node.type == q_node.type and
          y_node.type == q_node.type and
          st_in_node.type == {:f, 32} and
          st_out_node.type == {:f, 32} and
          tuple_size(q_node.shape) == 4 and
          tuple_size(v_node.shape) == 4 and
          k_node.shape == q_node.shape and
          y_node.shape == v_node.shape and
          st_out_node.shape == st_in_node.shape and
          (is_nil(mask_id) or Map.fetch!(all_nodes, mask_id).type == {:u, 8})

      if valid? do
        {b_dim, t_dim, hk_dim, dk_dim} = q_node.shape
        {_bv, _tv, hv_dim, dv_dim} = v_node.shape
        state_bytes = SymDim.mul(Types.shape_size(st_in_node.shape), 4)

        {:ops,
         [
           {:gated_delta_step,
            %{
              q_id: q_id,
              k_id: k_id,
              v_id: v_id,
              g_or_a_id: g_or_a_id,
              beta_or_b_id: beta_or_b_id,
              a_log_id: a_log_id,
              dt_bias_id: dt_bias_id,
              mask_id: mask_id,
              state_in_id: st_in_id,
              state_out_id: st_out_id,
              y_id: y_id,
              type: q_node.type,
              b: b_dim,
              t: t_dim,
              hk: hk_dim,
              hv: hv_dim,
              dk: dk_dim,
              dv: dv_dim,
              state_bytes: state_bytes,
              normalize_qk?: norm_qk?,
              eps: eps * 1.0,
              decay_from_a?: mode == :from_ab,
              beta_from_b?: mode == :from_ab,
              beta_is_f32?: beta_is_f32?,
              alog_is_f32?: alog_is_f32?
            }}
         ]}
      else
        :unsupported
      end
    else
      _ -> :unsupported
    end
  end

  defp lower_builtin_stage(
         :gated_delta_verify_tree,
         %{
           mode: mode,
           normalize_qk?: norm_qk?,
           eps: eps,
           beta_is_f32?: beta_is_f32?,
           alog_is_f32?: alog_is_f32?
         },
         st,
         all_nodes,
         _aliases,
         _input_slots
       )
       when mode in [:direct, :from_ab] and is_boolean(norm_qk?) and is_number(eps) and
              is_boolean(beta_is_f32?) and is_boolean(alog_is_f32?) do
    expected_in = if(mode == :direct, do: 7, else: 9)

    with true <- length(st.inputs) == expected_in,
         [y_id, delta_tape_id, k_tape_id, g_tape_id] <- st.outputs,
         [] <- Map.get(st, :scalar_inputs, []),
         [] <- Map.get(st.spec, :in_place, []) do
      {q_id, k_id, v_id, g_or_a_id, beta_or_b_id, a_log_id, dt_bias_id, parents_id, st_in_id} =
        case {mode, st.inputs} do
          {:direct, [q, k, v, g, beta, parents, st_in]} ->
            {q, k, v, g, beta, nil, nil, parents, st_in}

          {:from_ab, [q, k, v, a, b_in, a_log, dt_bias, parents, st_in]} ->
            {q, k, v, a, b_in, a_log, dt_bias, parents, st_in}
        end

      q_node = Map.fetch!(all_nodes, q_id)
      k_node = Map.fetch!(all_nodes, k_id)
      v_node = Map.fetch!(all_nodes, v_id)
      parents_node = Map.fetch!(all_nodes, parents_id)
      st_in_node = Map.fetch!(all_nodes, st_in_id)
      y_node = Map.fetch!(all_nodes, y_id)
      dt_node = Map.fetch!(all_nodes, delta_tape_id)
      kt_node = Map.fetch!(all_nodes, k_tape_id)
      gt_node = Map.fetch!(all_nodes, g_tape_id)

      valid? =
        q_node.type in @float_types and
          k_node.type == q_node.type and
          v_node.type == q_node.type and
          y_node.type == q_node.type and
          dt_node.type == {:f, 32} and
          kt_node.type == q_node.type and
          gt_node.type == {:f, 32} and
          st_in_node.type == {:f, 32} and
          parents_node.type == {:s, 32} and
          tuple_size(q_node.shape) == 4 and
          tuple_size(v_node.shape) == 4 and
          tuple_size(parents_node.shape) == 1 and
          k_node.shape == q_node.shape and
          y_node.shape == v_node.shape and
          dt_node.shape == v_node.shape and
          kt_node.shape == q_node.shape

      if valid? do
        {b_dim, m_dim, hk_dim, dk_dim} = q_node.shape
        {_bv, _mv, hv_dim, dv_dim} = v_node.shape
        {p_dim} = parents_node.shape

        dims_ok? =
          p_dim == m_dim and
            gt_node.shape == {b_dim, m_dim, hv_dim} and
            (not SymDim.static_int?(m_dim) or (m_dim >= 1 and m_dim <= 32))

        if dims_ok? do
          {:ops,
           [
             {:gated_delta_verify_tree,
              %{
                q_id: q_id,
                k_id: k_id,
                v_id: v_id,
                g_or_a_id: g_or_a_id,
                beta_or_b_id: beta_or_b_id,
                a_log_id: a_log_id,
                dt_bias_id: dt_bias_id,
                parents_id: parents_id,
                state_in_id: st_in_id,
                y_id: y_id,
                delta_tape_id: delta_tape_id,
                k_tape_id: k_tape_id,
                g_tape_id: g_tape_id,
                type: q_node.type,
                b: b_dim,
                m: m_dim,
                hk: hk_dim,
                hv: hv_dim,
                dk: dk_dim,
                dv: dv_dim,
                normalize_qk?: norm_qk?,
                eps: eps * 1.0,
                decay_from_a?: mode == :from_ab,
                beta_from_b?: mode == :from_ab,
                beta_is_f32?: beta_is_f32?,
                alog_is_f32?: alog_is_f32?
              }}
           ]}
        else
          :unsupported
        end
      else
        :unsupported
      end
    else
      _ -> :unsupported
    end
  end

  defp lower_builtin_stage(
         :gated_delta_commit_path,
         %{},
         st,
         all_nodes,
         _aliases,
         _input_slots
       ) do
    with [k_tape_id, delta_tape_id, g_tape_id, path_id, st_in_id] <- st.inputs,
         [st_out_id] <- st.outputs,
         [] <- Map.get(st, :scalar_inputs, []),
         [{0, 4, :strict}] <- Map.get(st.spec, :in_place, []) do
      kt_node = Map.fetch!(all_nodes, k_tape_id)
      dt_node = Map.fetch!(all_nodes, delta_tape_id)
      gt_node = Map.fetch!(all_nodes, g_tape_id)
      path_node = Map.fetch!(all_nodes, path_id)
      st_in_node = Map.fetch!(all_nodes, st_in_id)
      st_out_node = Map.fetch!(all_nodes, st_out_id)

      valid? =
        kt_node.type in @float_types and
          dt_node.type == {:f, 32} and
          gt_node.type == {:f, 32} and
          path_node.type == {:s, 32} and
          st_in_node.type == {:f, 32} and
          st_out_node.type == {:f, 32} and
          tuple_size(kt_node.shape) == 4 and
          tuple_size(dt_node.shape) == 4 and
          tuple_size(gt_node.shape) == 3 and
          tuple_size(path_node.shape) == 1 and
          st_out_node.shape == st_in_node.shape

      if valid? do
        {b_dim, m_dim, hk_dim, dk_dim} = kt_node.shape
        {bd_dim, md_dim, hv_dim, dv_dim} = dt_node.shape
        {bg_dim, mg_dim, hvg_dim} = gt_node.shape
        {plen_dim} = path_node.shape
        max_accept_dim = SymDim.sub(plen_dim, 1)

        dims_ok? =
          bd_dim == b_dim and md_dim == m_dim and
            bg_dim == b_dim and mg_dim == m_dim and hvg_dim == hv_dim and
            st_in_node.shape == {b_dim, hv_dim, dv_dim, dk_dim} and
            (not SymDim.static_int?(m_dim) or (m_dim >= 1 and m_dim <= 32)) and
            (not SymDim.static_int?(max_accept_dim) or
               (max_accept_dim >= 1 and max_accept_dim <= 32))

        if dims_ok? do
          state_bytes = SymDim.mul(Types.shape_size(st_in_node.shape), 4)

          {:ops,
           [
             {:gated_delta_commit_path,
              %{
                k_tape_id: k_tape_id,
                delta_tape_id: delta_tape_id,
                g_tape_id: g_tape_id,
                path_id: path_id,
                state_in_id: st_in_id,
                state_out_id: st_out_id,
                type: kt_node.type,
                b: b_dim,
                m: m_dim,
                hk: hk_dim,
                hv: hv_dim,
                dk: dk_dim,
                dv: dv_dim,
                max_accept: max_accept_dim,
                state_bytes: state_bytes
              }}
           ]}
        else
          :unsupported
        end
      else
        :unsupported
      end
    else
      _ -> :unsupported
    end
  end

  defp lower_builtin_stage(
         :q2_lm_head_argmax,
         %{bits: bits, top_k: top_k, rows_per_sg: rows_per_sg, round_score?: round_score?},
         st,
         all_nodes,
         _aliases,
         _input_slots
       )
       when bits in [4, 6] and is_integer(top_k) and top_k >= 1 and top_k <= 128 and
              is_integer(rows_per_sg) and rows_per_sg >= 1 and rows_per_sg <= 128 and
              is_boolean(round_score?) do
    in_place = Map.get(st.spec, :in_place, [])

    valid_arity? =
      (length(st.inputs) == 6 and in_place == []) or
        (length(st.inputs) == 7 and in_place == [{0, 6, :strict}])

    with true <- valid_arity?,
         [out_id] <- st.outputs,
         [] <- Map.get(st, :scalar_inputs, []) do
      [x_id, w_id, s_id, b_id, w2_id, sb2_id | _rest] = st.inputs
      x_node = Map.fetch!(all_nodes, x_id)
      w_node = Map.fetch!(all_nodes, w_id)
      s_node = Map.fetch!(all_nodes, s_id)
      b_node = Map.fetch!(all_nodes, b_id)
      w2_node = Map.fetch!(all_nodes, w2_id)
      sb2_node = Map.fetch!(all_nodes, sb2_id)
      out_node = Map.fetch!(all_nodes, out_id)

      with true <- x_node.type in [{:bf, 16}, {:f, 16}],
           true <- s_node.type == x_node.type and b_node.type == x_node.type,
           true <- w_node.type == {:u, 32} and w2_node.type == {:u, 32},
           true <- sb2_node.type == {:f, 16},
           true <- out_node.type in [{:s, 64}, {:u, 32}] and out_node.shape == {},
           {1, k} <- x_node.shape,
           true <- SymDim.static_int?(k) and k >= 64 and rem(k, 64) == 0,
           {n, k_words} <- w_node.shape,
           true <- SymDim.static_int?(n) and n >= 1 do
        num_groups = div(k, 64)
        exp_k_words = if bits == 6, do: div(k * 6, 32), else: div(k, 8)

        if k_words == exp_k_words and
             s_node.shape == {n, num_groups} and
             b_node.shape == {n, num_groups} and
             w2_node.shape == {n, num_groups * 4} and
             sb2_node.shape == {n, num_groups * 2} do
          {:ops,
           [
             {:q2_lm_head_argmax,
              %{
                x_id: x_id,
                w_id: w_id,
                s_id: s_id,
                b_id: b_id,
                w2_id: w2_id,
                sb2_id: sb2_id,
                out_id: out_id,
                type: x_node.type,
                bits: bits,
                n: n,
                k: k,
                top_k: top_k,
                rows_per_sg: rows_per_sg,
                out_is_s64?: out_node.type == {:s, 64},
                round_score?: round_score?
              }}
           ]}
        else
          :unsupported
        end
      else
        _ -> :unsupported
      end
    else
      _ -> :unsupported
    end
  end

  defp lower_builtin_stage(
         :quant_gather_w4,
         %{group_size: group_size, mode: mode, zero_oob?: zero_oob?},
         st,
         all_nodes,
         _aliases,
         _input_slots
       )
       when group_size in [32, 64, 128] and mode in [:affine, :symmetric] and
              is_boolean(zero_oob?) do
    has_bias? = mode == :affine
    expected_in = if has_bias?, do: 4, else: 3

    with true <- length(st.inputs) == expected_in,
         [out_id] <- st.outputs,
         [] <- Map.get(st, :scalar_inputs, []),
         [] <- Map.get(st.spec, :in_place, []) do
      {ids_id, w_id, s_id, b_id} =
        case st.inputs do
          [i, w, s, b] -> {i, w, s, b}
          [i, w, s] -> {i, w, s, nil}
        end

      ids_node = Map.fetch!(all_nodes, ids_id)
      w_node = Map.fetch!(all_nodes, w_id)
      s_node = Map.fetch!(all_nodes, s_id)
      out_node = Map.fetch!(all_nodes, out_id)

      idx_dtype =
        case ids_node.type do
          {:s, 32} -> 0
          {:u, 32} -> 1
          {:s, 64} -> 2
          _ -> nil
        end

      with true <- idx_dtype != nil,
           true <- w_node.type == {:u, 32} and tuple_size(w_node.shape) == 2,
           true <- s_node.type in [{:bf, 16}, {:f, 16}] and tuple_size(s_node.shape) == 2,
           true <- out_node.type == s_node.type,
           true <-
             is_nil(b_id) or
               (Map.fetch!(all_nodes, b_id).type == s_node.type and
                  Map.fetch!(all_nodes, b_id).shape == s_node.shape),
           {v_rows, k_words} <- w_node.shape,
           true <- SymDim.static_int?(k_words) and k_words > 0 do
        dim = k_words * 8
        n_groups = div(dim, group_size)
        n_tok = Types.shape_size(ids_node.shape)

        if rem(dim, group_size) == 0 and rem(dim, 32) == 0 and
             s_node.shape == {v_rows, n_groups} and
             out_node.shape == Tuple.insert_at(ids_node.shape, tuple_size(ids_node.shape), dim) do
          {:ops,
           [
             {:quant_gather_w4,
              %{
                arena_mode?: false,
                ids_id: ids_id,
                data_ids: if(has_bias?, do: [w_id, s_id, b_id], else: [w_id, s_id]),
                out_id: out_id,
                type: out_node.type,
                n_tok: n_tok,
                dim: dim,
                group_size: group_size,
                n_tables: 1,
                n_arenas: 0,
                table_rows: [v_rows],
                idx_dtype: idx_dtype,
                has_bias?: has_bias?,
                zero_oob?: zero_oob?
              }}
           ]}
        else
          :unsupported
        end
      else
        _ -> :unsupported
      end
    else
      _ -> :unsupported
    end
  end

  defp lower_builtin_stage(
         :quant_gather_w4_arenas,
         %{
           dim: dim,
           group_size: group_size,
           mode: mode,
           zero_oob?: zero_oob?,
           table_rows: table_rows
         },
         st,
         all_nodes,
         _aliases,
         _input_slots
       )
       when is_integer(dim) and dim > 0 and group_size in [32, 64, 128] and
              rem(dim, group_size) == 0 and rem(dim, 32) == 0 and
              mode in [:affine, :symmetric] and is_boolean(zero_oob?) and
              is_list(table_rows) and length(table_rows) >= 1 and length(table_rows) <= 16 do
    n_tables = length(table_rows)
    n_arenas = div(n_tables + 1, 2)

    with [ids_id | arena_ids] <- st.inputs,
         true <- length(arena_ids) == n_arenas,
         [out_id] <- st.outputs,
         [] <- Map.get(st, :scalar_inputs, []),
         [] <- Map.get(st.spec, :in_place, []) do
      ids_node = Map.fetch!(all_nodes, ids_id)
      out_node = Map.fetch!(all_nodes, out_id)

      idx_dtype =
        case ids_node.type do
          {:s, 32} -> 0
          {:u, 32} -> 1
          {:s, 64} -> 2
          _ -> nil
        end

      arenas_ok? =
        Enum.all?(arena_ids, fn aid ->
          n = Map.fetch!(all_nodes, aid)
          n.type == {:u, 8} and tuple_size(n.shape) == 1
        end)

      ids_rank = tuple_size(ids_node.shape)

      if idx_dtype != nil and arenas_ok? and out_node.type in [{:bf, 16}, {:f, 16}] and
           ids_rank >= 1 and elem(ids_node.shape, ids_rank - 1) == n_tables and
           out_node.shape == Tuple.insert_at(ids_node.shape, tuple_size(ids_node.shape), dim) do
        n_tok =
          ids_node.shape
          |> Tuple.to_list()
          |> Enum.drop(-1)
          |> Enum.reduce(1, &SymDim.mul(&2, &1))

        {:ops,
         [
           {:quant_gather_w4,
            %{
              arena_mode?: true,
              ids_id: ids_id,
              data_ids: arena_ids,
              out_id: out_id,
              type: out_node.type,
              n_tok: n_tok,
              dim: dim,
              group_size: group_size,
              n_tables: n_tables,
              n_arenas: n_arenas,
              table_rows: table_rows,
              idx_dtype: idx_dtype,
              has_bias?: mode == :affine,
              zero_oob?: zero_oob?
            }}
         ]}
      else
        :unsupported
      end
    else
      _ -> :unsupported
    end
  end

  defp lower_builtin_stage(
         :qkv_post_ex,
         %{
           h_q: h_q,
           h_kv: h_kv,
           d: d,
           rotary_dim: rotary_dim,
           rope_theta: rope_theta,
           rope_scale: rope_scale,
           traditional?: traditional?,
           pos_static: pos_static,
           has_pos_buf?: has_pos_buf?,
           q_tok_stride: q_tok_stride,
           q_off: q_off,
           q_head_stride: q_head_stride,
           k_tok_stride: k_tok_stride,
           k_off: k_off,
           v_tok_stride: v_tok_stride,
           v_off: v_off,
           q_norm?: q_norm?,
           k_norm?: k_norm?,
           has_q_gamma?: has_q_gamma?,
           has_k_gamma?: has_k_gamma?,
           q_cbg?: q_cbg?,
           k_cbg?: k_cbg?,
           q_eps: q_eps,
           k_eps: k_eps,
           q_gamma_shift: q_gamma_shift,
           k_gamma_shift: k_gamma_shift,
           round_shift?: round_shift?,
           has_gate?: has_gate?,
           q_bshd?: q_bshd?,
           kv_bshd?: kv_bshd?
         } = attrs,
         st,
         all_nodes,
         _aliases,
         _input_slots
       )
       when is_integer(h_q) and h_q > 0 and is_integer(h_kv) and h_kv > 0 and
              is_integer(d) and d > 0 and d <= 512 and
              is_integer(rotary_dim) and rotary_dim >= 0 and rotary_dim <= d and
              rem(rotary_dim, 2) == 0 and is_number(rope_theta) and rope_theta > 0 and
              is_boolean(has_gate?) and is_boolean(has_pos_buf?) do
    pos_tree_depths? = Map.get(attrs, :pos_tree_depths?, false)

    expected_in =
      5 + if(has_q_gamma?, do: 1, else: 0) + if(has_k_gamma?, do: 1, else: 0) +
        if(has_pos_buf?, do: 1, else: 0)

    expected_in_place =
      if has_gate?,
        do: [{2, 3, :strict}, {3, 4, :strict}],
        else: [{1, 3, :strict}, {2, 4, :strict}]

    with true <- length(st.inputs) == expected_in,
         [] <- Map.get(st, :scalar_inputs, []),
         ^expected_in_place <- Map.get(st.spec, :in_place, []),
         {q_out_id, gate_out_id, k_out_id, v_out_id} <-
           (case {has_gate?, st.outputs} do
              {true, [qo, go, ko, vo]} -> {qo, go, ko, vo}
              {false, [qo, ko, vo]} -> {qo, nil, ko, vo}
              _ -> :bad_outs
            end),
         [q_in_id, k_in_id, v_in_id, k_cache_id, v_cache_id | rest] <- st.inputs do
      {q_gam_id, rest} = if has_q_gamma?, do: {hd(rest), tl(rest)}, else: {nil, rest}
      {k_gam_id, rest} = if has_k_gamma?, do: {hd(rest), tl(rest)}, else: {nil, rest}
      pos_id = if has_pos_buf?, do: hd(rest), else: nil

      q_in_node = Map.fetch!(all_nodes, q_in_id)
      k_in_node = Map.fetch!(all_nodes, k_in_id)
      v_in_node = Map.fetch!(all_nodes, v_in_id)
      kc_node = Map.fetch!(all_nodes, k_cache_id)
      vc_node = Map.fetch!(all_nodes, v_cache_id)
      qo_node = Map.fetch!(all_nodes, q_out_id)
      ko_node = Map.fetch!(all_nodes, k_out_id)
      vo_node = Map.fetch!(all_nodes, v_out_id)
      dtype = q_in_node.type

      pos_node = if pos_id != nil, do: Map.fetch!(all_nodes, pos_id), else: nil

      pos_type_ok? =
        cond do
          pos_tree_depths? ->
            pos_node != nil and pos_node.type in [{:s, 32}, {:s, 64}] and
              tuple_size(pos_node.shape) == 1

          pos_node != nil ->
            pos_node.type in [{:s, 32}, {:s, 64}] and pos_node.shape == {}

          true ->
            true
        end

      valid? =
        dtype in @float_types and
          k_in_node.type == dtype and v_in_node.type == dtype and
          kc_node.type == dtype and vc_node.type == dtype and
          qo_node.type == dtype and ko_node.type == dtype and vo_node.type == dtype and
          tuple_size(kc_node.shape) == 4 and vc_node.shape == kc_node.shape and
          ko_node.shape == kc_node.shape and vo_node.shape == kc_node.shape and
          (is_nil(gate_out_id) or
             (Map.fetch!(all_nodes, gate_out_id).type == dtype and
                Map.fetch!(all_nodes, gate_out_id).shape == qo_node.shape)) and
          (is_nil(q_gam_id) or Map.fetch!(all_nodes, q_gam_id).type == dtype) and
          (is_nil(k_gam_id) or Map.fetch!(all_nodes, k_gam_id).type == dtype) and
          pos_type_ok? and
          (pos_id != nil or is_integer(pos_static) or match?(%SymDim{}, pos_static))

      if valid? do
        b_dim = elem(kc_node.shape, 0)
        cap_dim = if kv_bshd?, do: elem(kc_node.shape, 1), else: elem(kc_node.shape, 2)
        t_dim = elem(q_in_node.shape, 1)

        cap_ok? =
          not SymDim.static_int?(cap_dim) or not SymDim.static_int?(t_dim) or
            (pos_id == nil and not SymDim.static_int?(pos_static)) or
            (t_dim <= cap_dim and
               (pos_id != nil or (pos_static >= 0 and pos_static + t_dim <= cap_dim)))

        if cap_ok? do
          eb = Metal4Plan.elem_bytes(dtype)
          kv_bytes = SymDim.mul(Types.shape_size(kc_node.shape), eb)
          pos_is_s32? = pos_id != nil and pos_node.type == {:s, 32}
          pos_len = if pos_tree_depths?, do: elem(pos_node.shape, 0), else: 1

          {:ops,
           [
             {:qkv_post_ex,
              %{
                q_in_id: q_in_id,
                k_in_id: k_in_id,
                v_in_id: v_in_id,
                k_cache_in_id: k_cache_id,
                v_cache_in_id: v_cache_id,
                q_gam_id: q_gam_id,
                k_gam_id: k_gam_id,
                pos_id: pos_id,
                q_out_id: q_out_id,
                gate_out_id: gate_out_id,
                k_cache_out_id: k_out_id,
                v_cache_out_id: v_out_id,
                type: dtype,
                b: b_dim,
                t: t_dim,
                h_q: h_q,
                h_kv: h_kv,
                d: d,
                rotary_dim: rotary_dim,
                rope_theta: rope_theta * 1.0,
                rope_scale: rope_scale * 1.0,
                traditional?: traditional?,
                capacity: cap_dim,
                kv_bytes: kv_bytes,
                pos_static: pos_static,
                pos_is_s32?: pos_is_s32?,
                pos_tree_depths?: pos_tree_depths?,
                pos_len: pos_len,
                q_tok_stride: q_tok_stride,
                q_off: q_off,
                q_head_stride: q_head_stride,
                k_tok_stride: k_tok_stride,
                k_off: k_off,
                v_tok_stride: v_tok_stride,
                v_off: v_off,
                q_norm?: q_norm?,
                k_norm?: k_norm?,
                q_cbg?: q_cbg? and dtype in [{:bf, 16}, {:f, 16}],
                k_cbg?: k_cbg? and dtype in [{:bf, 16}, {:f, 16}],
                q_eps: q_eps * 1.0,
                k_eps: k_eps * 1.0,
                q_gamma_shift: q_gamma_shift * 1.0,
                k_gamma_shift: k_gamma_shift * 1.0,
                round_shift?: round_shift?,
                has_gate?: has_gate?,
                q_bshd?: q_bshd?,
                kv_bshd?: kv_bshd?
              }}
           ]}
        else
          :unsupported
        end
      else
        :unsupported
      end
    else
      _ -> :unsupported
    end
  end

  defp lower_builtin_stage(
         :flash_gqa,
         %{
           h_q: h_q,
           h_kv: h_kv,
           d: d,
           scale: scale,
           q_bshd?: q_bshd?,
           kv_bshd?: kv_bshd?,
           causal?: causal?,
           pos_static: pos_static,
           has_pos_buf?: has_pos_buf?,
           has_vis_pos?: has_vis_pos?,
           sparse?: sparse?,
           has_mask?: has_mask?,
           mask_batched?: mask_batched?,
           has_gate?: has_gate?,
           gate_native?: gate_native?,
           zero_on_empty?: zero_on_empty?
         } = attrs,
         st,
         all_nodes,
         _aliases,
         _input_slots
       )
       when is_integer(h_q) and h_q > 0 and is_integer(h_kv) and h_kv > 0 and
              rem(h_q, h_kv) == 0 and div(h_q, h_kv) <= 16 and
              is_integer(d) and d > 0 and d <= 256 and
              not (sparse? and has_mask?) do
    tree_mask? = Map.get(attrs, :tree_mask?, false)

    expected_in =
      3 + if(has_pos_buf?, do: 1, else: 0) + if(sparse?, do: 1, else: 0) +
        if(has_mask?, do: 1, else: 0) + if(tree_mask?, do: 1, else: 0) +
        if(has_gate?, do: 1, else: 0)

    with true <- is_boolean(tree_mask?),
         false <- tree_mask? and (sparse? or has_mask? or (not has_pos_buf? and not has_vis_pos?)),
         true <- length(st.inputs) == expected_in,
         [out_id] <- st.outputs,
         [] <- Map.get(st, :scalar_inputs, []),
         [] <- Map.get(st.spec, :in_place, []),
         [q_id, k_id, v_id | rest] <- st.inputs do
      {pos_id, rest} = if has_pos_buf?, do: {hd(rest), tl(rest)}, else: {nil, rest}
      {sel_id, rest} = if sparse?, do: {hd(rest), tl(rest)}, else: {nil, rest}
      {mask_id, rest} = if has_mask?, do: {hd(rest), tl(rest)}, else: {nil, rest}
      {tree_mask_id, rest} = if tree_mask?, do: {hd(rest), tl(rest)}, else: {nil, rest}
      gate_id = if has_gate?, do: hd(rest), else: nil

      q_node = Map.fetch!(all_nodes, q_id)
      k_node = Map.fetch!(all_nodes, k_id)
      v_node = Map.fetch!(all_nodes, v_id)
      o_node = Map.fetch!(all_nodes, out_id)
      dtype = q_node.type

      valid? =
        dtype in @float_types and
          k_node.type == dtype and v_node.type == dtype and o_node.type == dtype and
          tuple_size(q_node.shape) == 4 and tuple_size(k_node.shape) == 4 and
          v_node.shape == k_node.shape and o_node.shape == q_node.shape and
          (is_nil(pos_id) or Map.fetch!(all_nodes, pos_id).type in [{:s, 32}, {:s, 64}]) and
          (is_nil(sel_id) or
             (Map.fetch!(all_nodes, sel_id).type in [{:u, 32}, {:s, 32}] and
                tuple_size(Map.fetch!(all_nodes, sel_id).shape) == 3)) and
          (is_nil(mask_id) or Map.fetch!(all_nodes, mask_id).type == {:u, 8}) and
          (is_nil(tree_mask_id) or
             (Map.fetch!(all_nodes, tree_mask_id).type == {:u, 32} and
                tuple_size(Map.fetch!(all_nodes, tree_mask_id).shape) == 1)) and
          (is_nil(gate_id) or
             (Map.fetch!(all_nodes, gate_id).type == dtype and
                Map.fetch!(all_nodes, gate_id).shape == q_node.shape)) and
          (pos_id != nil or is_integer(pos_static) or match?(%SymDim{}, pos_static))

      if valid? do
        b_dim = elem(q_node.shape, 0)
        s_q_dim = if q_bshd?, do: elem(q_node.shape, 1), else: elem(q_node.shape, 2)
        cap_dim = if kv_bshd?, do: elem(k_node.shape, 1), else: elem(k_node.shape, 2)
        sel_len_dim = if sel_id != nil, do: elem(Map.fetch!(all_nodes, sel_id).shape, 2), else: 0
        pos_is_s32? = pos_id != nil and Map.fetch!(all_nodes, pos_id).type == {:s, 32}

        {:ops,
         [
           {:flash_gqa,
            %{
              q_id: q_id,
              k_id: k_id,
              v_id: v_id,
              pos_id: pos_id,
              sel_id: sel_id,
              mask_id: mask_id,
              tree_mask_id: tree_mask_id,
              gate_id: gate_id,
              out_id: out_id,
              type: dtype,
              b: b_dim,
              h_q: h_q,
              h_kv: h_kv,
              s_q: s_q_dim,
              capacity: cap_dim,
              d: d,
              scale: scale * 1.0,
              q_bshd?: q_bshd?,
              kv_bshd?: kv_bshd?,
              causal?: causal?,
              pos_static: pos_static,
              has_pos_buf?: pos_id != nil,
              pos_is_s32?: pos_is_s32?,
              has_vis_pos?: has_vis_pos?,
              sparse?: sparse?,
              sel_len: sel_len_dim,
              has_mask?: has_mask?,
              mask_batched?: mask_batched?,
              tree_mask?: tree_mask?,
              has_gate?: has_gate?,
              gate_native?: gate_native?,
              zero_on_empty?: zero_on_empty?
            }}
         ]}
      else
        :unsupported
      end
    else
      _ -> :unsupported
    end
  end

  defp lower_builtin_stage(
         :key_compress_append,
         %{
           d: d,
           compress_ratio: r,
           rotary_dim: rotary_dim,
           rope_theta: rope_theta,
           rope_scale: rope_scale,
           traditional?: traditional?,
           pos_static: pos_static,
           has_pos_buf?: has_pos_buf?,
           raw_tok_stride: raw_tok_stride,
           raw_off: raw_off,
           k_norm?: k_norm?,
           has_k_gamma?: has_k_gamma?,
           cbg?: cbg?,
           eps: eps,
           gamma_shift: gamma_shift,
           round_shift?: round_shift?
         } = attrs,
         st,
         all_nodes,
         _aliases,
         _input_slots
       )
       when is_integer(d) and d > 0 and d <= 512 and
              is_integer(r) and r >= 1 and r <= 64 and
              is_integer(rotary_dim) and rotary_dim >= 0 and rotary_dim <= d and
              rem(rotary_dim, 2) == 0 and is_number(rope_theta) and rope_theta > 0 and
              is_boolean(has_pos_buf?) and is_boolean(has_k_gamma?) do
    pos_tree_depths? = Map.get(attrs, :pos_tree_depths?, false)
    expected_in = 3 + if(has_k_gamma?, do: 1, else: 0) + if(has_pos_buf?, do: 1, else: 0)

    with true <- is_boolean(pos_tree_depths?),
         true <- length(st.inputs) == expected_in,
         [raw_out_id, blk_out_id] <- st.outputs,
         [] <- Map.get(st, :scalar_inputs, []),
         [{0, 1, :strict}, {1, 2, :strict}] <- Map.get(st.spec, :in_place, []),
         [raw_k_id, raw_cache_id, blk_cache_id | rest] <- st.inputs do
      {k_gam_id, rest} = if has_k_gamma?, do: {hd(rest), tl(rest)}, else: {nil, rest}
      pos_id = if has_pos_buf?, do: hd(rest), else: nil

      rk_node = Map.fetch!(all_nodes, raw_k_id)
      rc_node = Map.fetch!(all_nodes, raw_cache_id)
      bc_node = Map.fetch!(all_nodes, blk_cache_id)
      ro_node = Map.fetch!(all_nodes, raw_out_id)
      bo_node = Map.fetch!(all_nodes, blk_out_id)
      dtype = rk_node.type
      pos_node = if pos_id != nil, do: Map.fetch!(all_nodes, pos_id), else: nil

      pos_ok? =
        cond do
          pos_tree_depths? ->
            pos_node != nil and pos_node.type in [{:s, 32}, {:s, 64}] and
              tuple_size(pos_node.shape) == 1

          pos_node != nil ->
            pos_node.type in [{:s, 32}, {:s, 64}] and pos_node.shape == {}

          true ->
            true
        end

      valid? =
        dtype in @float_types and
          rc_node.type == dtype and bc_node.type == dtype and
          ro_node.type == dtype and bo_node.type == dtype and
          tuple_size(rc_node.shape) == 3 and bc_node.shape == rc_node.shape and
          ro_node.shape == rc_node.shape and bo_node.shape == rc_node.shape and
          tuple_size(rk_node.shape) in [3, 4] and
          (is_nil(k_gam_id) or Map.fetch!(all_nodes, k_gam_id).type == dtype) and
          pos_ok? and
          (pos_id != nil or is_integer(pos_static) or match?(%SymDim{}, pos_static))

      if valid? do
        {b_dim, cap_dim, _d_dim} = rc_node.shape
        t_dim = elem(rk_node.shape, 1)
        eb = Metal4Plan.elem_bytes(dtype)
        cache_bytes = SymDim.mul(Types.shape_size(rc_node.shape), eb)
        pos_is_s32? = pos_id != nil and pos_node.type == {:s, 32}
        pos_len = if pos_tree_depths?, do: elem(pos_node.shape, 0), else: 1

        {:ops,
         [
           {:key_compress_append,
            %{
              raw_k_id: raw_k_id,
              k_gam_id: k_gam_id,
              pos_id: pos_id,
              raw_cache_in_id: raw_cache_id,
              block_cache_in_id: blk_cache_id,
              raw_cache_out_id: raw_out_id,
              block_cache_out_id: blk_out_id,
              type: dtype,
              b: b_dim,
              t: t_dim,
              d: d,
              capacity: cap_dim,
              cache_bytes: cache_bytes,
              compress_ratio: r,
              rotary_dim: rotary_dim,
              rope_theta: rope_theta * 1.0,
              rope_scale: rope_scale * 1.0,
              traditional?: traditional?,
              pos_static: pos_static,
              pos_is_s32?: pos_is_s32?,
              pos_tree_depths?: pos_tree_depths?,
              pos_len: pos_len,
              raw_tok_stride: raw_tok_stride,
              raw_off: raw_off,
              k_norm?: k_norm?,
              cbg?: cbg? and dtype in [{:bf, 16}, {:f, 16}],
              eps: eps * 1.0,
              gamma_shift: gamma_shift * 1.0,
              round_shift?: round_shift?
            }}
         ]}
      else
        :unsupported
      end
    else
      _ -> :unsupported
    end
  end

  defp lower_builtin_stage(
         :kv_compact_path,
         %{
           kv_bshd?: kv_bshd?,
           has_v?: has_v?,
           pos_static: pos_static,
           has_pos_buf?: has_pos_buf?,
           accept_static: accept_static,
           has_len_buf?: has_len_buf?
         },
         st,
         all_nodes,
         _aliases,
         _input_slots
       )
       when is_boolean(kv_bshd?) and is_boolean(has_v?) and is_boolean(has_pos_buf?) and
              is_boolean(has_len_buf?) do
    expected_in =
      1 + if(has_v?, do: 1, else: 0) + 1 + if(has_pos_buf?, do: 1, else: 0) +
        if(has_len_buf?, do: 1, else: 0)

    expected_out = if(has_v?, do: 2, else: 1)

    expected_in_place =
      if(has_v?, do: [{0, 0, :strict}, {1, 1, :strict}], else: [{0, 0, :strict}])

    with true <- length(st.inputs) == expected_in,
         true <- length(st.outputs) == expected_out,
         [] <- Map.get(st, :scalar_inputs, []),
         ^expected_in_place <- Map.get(st.spec, :in_place, []),
         [k_in_id | rest] <- st.inputs do
      {v_in_id, rest} = if has_v?, do: {hd(rest), tl(rest)}, else: {nil, rest}
      [path_id | rest] = rest
      {pos_id, rest} = if has_pos_buf?, do: {hd(rest), tl(rest)}, else: {nil, rest}
      len_id = if has_len_buf?, do: hd(rest), else: nil

      {k_out_id, v_out_id} =
        if has_v?,
          do: {Enum.at(st.outputs, 0), Enum.at(st.outputs, 1)},
          else: {hd(st.outputs), nil}

      kc_node = Map.fetch!(all_nodes, k_in_id)
      ko_node = Map.fetch!(all_nodes, k_out_id)
      path_node = Map.fetch!(all_nodes, path_id)
      pos_node = if pos_id != nil, do: Map.fetch!(all_nodes, pos_id), else: nil
      len_node = if len_id != nil, do: Map.fetch!(all_nodes, len_id), else: nil
      dtype = kc_node.type

      shape_parts =
        case kc_node.shape do
          {b_dim, cap_dim, h_kv_dim, d_dim} when kv_bshd? ->
            {:ok, b_dim, h_kv_dim, cap_dim, d_dim}

          {b_dim, h_kv_dim, cap_dim, d_dim} when not kv_bshd? ->
            {:ok, b_dim, h_kv_dim, cap_dim, d_dim}

          {b_dim, cap_dim, d_dim} when kv_bshd? ->
            {:ok, b_dim, 1, cap_dim, d_dim}

          _ ->
            :error
        end

      v_ok? =
        if has_v? do
          vc_node = Map.fetch!(all_nodes, v_in_id)
          vo_node = Map.fetch!(all_nodes, v_out_id)

          vc_node.type == dtype and vc_node.shape == kc_node.shape and
            vo_node.type == dtype and vo_node.shape == kc_node.shape
        else
          true
        end

      valid? =
        shape_parts != :error and dtype in @float_types and
          ko_node.type == dtype and ko_node.shape == kc_node.shape and
          v_ok? and
          path_node.type in [{:s, 32}, {:u, 32}, {:s, 64}] and
          tuple_size(path_node.shape) == 1 and
          (pos_node == nil or (pos_node.type in [{:s, 32}, {:s, 64}] and pos_node.shape == {})) and
          (len_node == nil or (len_node.type in [{:s, 32}, {:s, 64}] and len_node.shape == {})) and
          (pos_id != nil or is_integer(pos_static) or match?(%SymDim{}, pos_static)) and
          (len_id != nil or is_integer(accept_static) or match?(%SymDim{}, accept_static))

      if valid? do
        {:ok, b_dim, h_kv_dim, cap_dim, d_dim} = shape_parts
        max_tree_dim = elem(path_node.shape, 0)
        eb = Metal4Plan.elem_bytes(dtype)
        cache_bytes = SymDim.mul(Types.shape_size(kc_node.shape), eb)
        pos_is_s32? = pos_node != nil and pos_node.type == {:s, 32}
        len_is_s32? = len_node != nil and len_node.type == {:s, 32}

        {:ops,
         [
           {:kv_compact_path,
            %{
              k_cache_in_id: k_in_id,
              v_cache_in_id: v_in_id,
              k_cache_out_id: k_out_id,
              v_cache_out_id: v_out_id,
              path_id: path_id,
              pos_id: pos_id,
              len_id: len_id,
              type: dtype,
              b: b_dim,
              h_kv: h_kv_dim,
              capacity: cap_dim,
              d: d_dim,
              max_tree: max_tree_dim,
              cache_bytes: cache_bytes,
              kv_bshd?: kv_bshd?,
              has_v?: has_v?,
              pos_static: pos_static,
              pos_is_s32?: pos_is_s32?,
              accept_static: accept_static,
              len_is_s32?: len_is_s32?,
              path_type: path_node.type
            }}
         ]}
      else
        :unsupported
      end
    else
      _ -> :unsupported
    end
  end

  defp lower_builtin_stage(
         :block_sparse_select,
         %{
           h_idx: h_idx,
           d_idx: d_idx,
           compress_ratio: r,
           block_topk: block_topk,
           budget: budget,
           rotary_dim: rotary_dim,
           rope_theta: rope_theta,
           rope_scale: rope_scale,
           traditional?: traditional?,
           pos_static: pos_static,
           has_pos_buf?: has_pos_buf?,
           q_tok_stride: q_tok_stride,
           q_off: q_off,
           q_norm?: q_norm?,
           has_q_gamma?: has_q_gamma?,
           cbg?: cbg?,
           eps: eps,
           gamma_shift: gamma_shift,
           round_shift?: round_shift?
         },
         st,
         all_nodes,
         _aliases,
         _input_slots
       )
       when is_integer(h_idx) and h_idx >= 1 and h_idx <= 16 and
              is_integer(d_idx) and d_idx >= 1 and d_idx <= 256 and
              is_integer(r) and r >= 1 and r <= 64 and
              is_integer(block_topk) and block_topk >= 1 and
              is_integer(budget) and budget >= 0 and
              is_integer(rotary_dim) and rotary_dim >= 0 and rotary_dim <= d_idx and
              rem(rotary_dim, 2) == 0 and is_number(rope_theta) and rope_theta > 0 and
              is_boolean(has_pos_buf?) and is_boolean(has_q_gamma?) do
    expected_in = 2 + if(has_q_gamma?, do: 1, else: 0) + if(has_pos_buf?, do: 1, else: 0)

    with true <- length(st.inputs) == expected_in,
         [out_id] <- st.outputs,
         [] <- Map.get(st, :scalar_inputs, []),
         [] <- Map.get(st.spec, :in_place, []),
         [q_id, bc_id | rest] <- st.inputs do
      {q_gam_id, rest} = if has_q_gamma?, do: {hd(rest), tl(rest)}, else: {nil, rest}
      pos_id = if has_pos_buf?, do: hd(rest), else: nil

      q_node = Map.fetch!(all_nodes, q_id)
      bc_node = Map.fetch!(all_nodes, bc_id)
      out_node = Map.fetch!(all_nodes, out_id)
      dtype = q_node.type

      valid? =
        dtype in @float_types and
          bc_node.type == dtype and out_node.type == {:u, 32} and
          tuple_size(bc_node.shape) == 3 and tuple_size(out_node.shape) == 3 and
          tuple_size(q_node.shape) in [3, 4] and
          (is_nil(q_gam_id) or Map.fetch!(all_nodes, q_gam_id).type == dtype) and
          (is_nil(pos_id) or Map.fetch!(all_nodes, pos_id).type in [{:s, 32}, {:s, 64}]) and
          (pos_id != nil or is_integer(pos_static) or match?(%SymDim{}, pos_static))

      if valid? do
        {b_dim, cap_dim, _d} = bc_node.shape
        t_dim = elem(q_node.shape, 1)
        pos_is_s32? = pos_id != nil and Map.fetch!(all_nodes, pos_id).type == {:s, 32}

        {:ops,
         [
           {:block_sparse_select,
            %{
              q_id: q_id,
              q_gam_id: q_gam_id,
              block_cache_id: bc_id,
              pos_id: pos_id,
              out_id: out_id,
              type: dtype,
              b: b_dim,
              t: t_dim,
              h_idx: h_idx,
              d_idx: d_idx,
              capacity: cap_dim,
              compress_ratio: r,
              block_topk: block_topk,
              budget: budget,
              rotary_dim: rotary_dim,
              rope_theta: rope_theta * 1.0,
              rope_scale: rope_scale * 1.0,
              traditional?: traditional?,
              pos_static: pos_static,
              pos_is_s32?: pos_is_s32?,
              q_tok_stride: q_tok_stride,
              q_off: q_off,
              q_norm?: q_norm?,
              cbg?: cbg? and dtype in [{:bf, 16}, {:f, 16}],
              eps: eps * 1.0,
              gamma_shift: gamma_shift * 1.0,
              round_shift?: round_shift?
            }}
         ]}
      else
        :unsupported
      end
    else
      _ -> :unsupported
    end
  end

  defp lower_builtin_stage(_kind, _attrs, _st, _all_nodes, _aliases, _input_slots),
    do: :unsupported

  ## Subgraph Pattern Matchers

  defp match_split_swiglu(nodes, slice_inputs, out_id) do
    by_id = Map.new(nodes, fn n -> {n.id, n} end)

    with %{op: :multiply, args: [m_a, m_b]} <- Map.get(by_id, out_id),
         {:ok, gate_id, up_id, silu_on_up?} <- match_silu_mul_pair(m_a, m_b, by_id, slice_inputs),
         {:ok, gate_off} <- Map.fetch(slice_inputs, gate_id),
         {:ok, up_off} <- Map.fetch(slice_inputs, up_id) do
      {:ok, gate_off, up_off, silu_on_up?}
    else
      _ -> :unsupported
    end
  end

  defp match_silu_mul_pair(a, b, by_id, slice_inputs) do
    cond do
      Map.has_key?(slice_inputs, b) ->
        case match_silu_expr(a, by_id, slice_inputs) do
          {:ok, g_id} -> {:ok, g_id, b, false}
          :error -> :error
        end

      Map.has_key?(slice_inputs, a) ->
        case match_silu_expr(b, by_id, slice_inputs) do
          {:ok, u_id} -> {:ok, a, u_id, true}
          :error -> :error
        end

      true ->
        :error
    end
  end

  defp match_silu_expr(nid, by_id, slice_inputs) do
    case Map.get(by_id, nid) do
      %{op: :multiply, args: [x, y]} ->
        cond do
          Map.has_key?(slice_inputs, x) and match?(%{op: :sigmoid, args: [^x]}, Map.get(by_id, y)) ->
            {:ok, x}

          Map.has_key?(slice_inputs, y) and match?(%{op: :sigmoid, args: [^y]}, Map.get(by_id, x)) ->
            {:ok, y}

          true ->
            :error
        end

      _ ->
        :error
    end
  end

  defp unwrap_local_views(node, local_map) do
    case node do
      %{op: op, args: [inner_id], type: dtype} when op in [:reshape, :squeeze, :new_axis] ->
        case Map.get(local_map, inner_id) do
          %{type: ^dtype} = inner -> unwrap_local_views(inner, local_map)
          _ -> node
        end

      _ ->
        node
    end
  end

  defp lower_fused_output(oid, local_map, all_nodes, aliases, donated_by_out) do
    root_node = Map.fetch!(local_map, oid)
    node = unwrap_local_views(root_node, local_map)
    total_elems = Types.shape_size(root_node.shape)

    cond do
      # 1. Pure copy / reshape of external tensor with same element count & type
      node.op in [:reshape, :squeeze, :new_axis] and
        length(node.args) == 1 and not Map.has_key?(local_map, hd(node.args)) ->
        src_id = hd(node.args)
        src_node = Map.fetch!(all_nodes, src_id)

        if src_node.type == node.type and Metal4Plan.elem_bytes(node.type) > 0 do
          {:ok,
           {:copy_node, src_id, oid, SymDim.mul(total_elems, Metal4Plan.elem_bytes(node.type))}}
        else
          :unsupported
        end

      # 2. 1D/ND iota :s64
      node.op == :iota and node.type == {:s, 64} ->
        {axis_len, inner_stride} = iota_axis_params(node.shape, Map.get(node, :axis))

        {:ok,
         {:iota_s64,
          %{out_id: oid, total_elems: total_elems, axis_len: axis_len, inner_stride: inner_stride}}}

      # 3. iota <= broadcast(pos) or iota < broadcast(pos) -> :u8 mask
      node.op in [:less_equal, :less] and node.type == {:u, 8} ->
        match_iota_pos_mask(node, local_map, all_nodes, oid, total_elems)

      # 4. Cast (:as_type)
      node.op == :as_type and length(node.args) == 1 and
          not Map.has_key?(local_map, hd(node.args)) ->
        src_id = hd(node.args)
        src_code = Metal4Plan.cast_type_code(Map.fetch!(all_nodes, src_id).type)
        dst_code = Metal4Plan.cast_type_code(node.type)

        if src_code != nil and dst_code != nil do
          {:ok,
           {:cast,
            %{
              in_id: src_id,
              out_id: oid,
              total_elems: total_elems,
              src_code: src_code,
              dst_code: dst_code
            }}}
        else
          :unsupported
        end

      # 5. SiLU, scaled SiLU, or SiLU*Up fused inside fused_elem (x * sigmoid(x), silu(x/c), silu(g) * u)
      node.op == :multiply and node.type in @float_types ->
        case match_external_silu(node, local_map, all_nodes) do
          {:ok, src_id} ->
            {:ok,
             {:elem_unary,
              %{in_id: src_id, out_id: oid, type: node.type, op: 2, total_elems: total_elems}}}

          :error ->
            case match_external_scaled_silu(node, local_map, all_nodes) do
              {:ok, src_id, div_bits} ->
                {:ok,
                 {:elem_unary,
                  %{
                    in_id: src_id,
                    out_id: oid,
                    type: node.type,
                    op: 10,
                    div_bits: div_bits,
                    total_elems: total_elems
                  }}}

              :error ->
                case match_external_silu_mul(node, local_map, all_nodes, total_elems) do
                  {:ok, gate_id, up_id, g_sc?, u_sc?} ->
                    finalize_elem_binary(
                      %{
                        a_id: gate_id,
                        b_id: up_id,
                        out_id: oid,
                        type: node.type,
                        op: 6,
                        total_elems: total_elems,
                        a_is_scalar?: g_sc?,
                        b_is_scalar?: u_sc?,
                        const_b_bits: nil
                      },
                      aliases,
                      donated_by_out
                    )

                  :error ->
                    match_binary_elem(
                      node,
                      local_map,
                      all_nodes,
                      oid,
                      total_elems,
                      aliases,
                      donated_by_out
                    )
                end
            end
        end

      # 6. Binary elementwise op on bf16/f16/f32
      node.op in [:add, :subtract, :multiply, :divide, :max, :min] and node.type in @float_types ->
        match_binary_elem(node, local_map, all_nodes, oid, total_elems, aliases, donated_by_out)

      # 7. Unary elementwise op on bf16/f16/f32
      node.op in [:negate, :sigmoid, :exp, :rsqrt, :abs, :sqrt] and node.type in @float_types and
        length(node.args) == 1 and not Map.has_key?(local_map, hd(node.args)) ->
        src_id = hd(node.args)

        if Map.fetch!(all_nodes, src_id).type == node.type do
          {:ok,
           {:elem_unary,
            %{
              in_id: src_id,
              out_id: oid,
              type: node.type,
              op: Metal4Plan.unary_op_code(node.op),
              total_elems: total_elems
            }}}
        else
          :unsupported
        end

      true ->
        :unsupported
    end
  end

  defp iota_axis_params(shape, nil) do
    {Types.shape_size(shape), 1}
  end

  defp iota_axis_params(shape, axis) when is_integer(axis) do
    dims = Tuple.to_list(shape)
    axis_len = Enum.at(dims, axis)
    inner_stride = dims |> Enum.drop(axis + 1) |> Enum.reduce(1, &SymDim.mul(&2, &1))
    {axis_len, inner_stride}
  end

  defp match_iota_pos_mask(node, local_map, all_nodes, oid, total_elems) do
    with [lhs_id, rhs_id] <- node.args,
         %{op: :iota, type: {:s, 64}, shape: iota_shape} = iota_node <- Map.get(local_map, lhs_id),
         {:ok, pos_id, pos_type} <- unwrap_scalar_broadcast(rhs_id, local_map, all_nodes),
         true <- pos_type in [{:s, 64}, {:s, 32}] do
      {axis_len, inner_stride} = iota_axis_params(iota_shape, Map.get(iota_node, :axis))

      {:ok,
       {:iota_le_mask,
        %{
          pos_id: pos_id,
          out_id: oid,
          total_elems: total_elems,
          axis_len: axis_len,
          inner_stride: inner_stride,
          cmp_op: if(node.op == :less_equal, do: 0, else: 1),
          pos_is_s32?: pos_type == {:s, 32}
        }}}
    else
      _ -> :unsupported
    end
  end

  defp unwrap_scalar_broadcast(nid, local_map, all_nodes) do
    case Map.get(local_map, nid) do
      %{op: op, args: [inner]} when op in [:broadcast, :reshape, :squeeze, :new_axis] ->
        unwrap_scalar_broadcast(inner, local_map, all_nodes)

      nil ->
        ext = Map.fetch!(all_nodes, nid)

        if SymDim.static_eq?(Types.shape_size(ext.shape), 1) do
          {:ok, nid, ext.type}
        else
          :error
        end

      _ ->
        :error
    end
  end

  defp match_external_silu(%{args: [x, y]}, local_map, all_nodes) do
    cond do
      not Map.has_key?(local_map, x) and
        match?(%{op: :sigmoid, args: [^x]}, Map.get(local_map, y)) and
          Map.fetch!(all_nodes, x).type in @float_types ->
        {:ok, x}

      not Map.has_key?(local_map, y) and
        match?(%{op: :sigmoid, args: [^y]}, Map.get(local_map, x)) and
          Map.fetch!(all_nodes, y).type in @float_types ->
        {:ok, y}

      true ->
        :error
    end
  end

  defp match_external_scaled_silu(%{args: [x, y], type: dtype}, local_map, all_nodes) do
    div_id =
      cond do
        match?(%{op: :sigmoid, args: [^x], type: ^dtype}, Map.get(local_map, y)) -> x
        match?(%{op: :sigmoid, args: [^y], type: ^dtype}, Map.get(local_map, x)) -> y
        true -> nil
      end

    case div_id && Map.get(local_map, div_id) do
      %{op: :divide, args: [num_id, den_id], type: ^dtype} ->
        with false <- Map.has_key?(local_map, num_id),
             %{type: ^dtype} <- Map.fetch!(all_nodes, num_id),
             {:ok, {:const, val}} <- resolve_elem_operand(den_id, dtype, local_map, all_nodes),
             true <- val > 0,
             {:ok, cbits} <- Metal4Plan.quantize_const_f32_bits(val, dtype),
             true <-
               (if dtype == {:f, 16} do
                  Bitwise.band(cbits, 0x80000000) == 0 and cbits >= 0x38800000 and
                    cbits <= 0x477FE000
                else
                  exp = Bitwise.band(cbits, 0x7F800000)
                  Bitwise.band(cbits, 0x80000000) == 0 and exp != 0 and exp != 0x7F800000
                end) do
          {:ok, num_id, cbits}
        else
          _ -> :error
        end

      _ ->
        :error
    end
  end

  defp match_external_silu_mul(%{args: [x, y], type: dtype}, local_map, all_nodes, total_elems) do
    with {:ok, gate_id, up_id} <-
           (case {Map.get(local_map, x), Map.get(local_map, y)} do
              {%{op: :multiply, type: ^dtype} = sx, nil} ->
                case match_external_silu(sx, local_map, all_nodes) do
                  {:ok, g_id} -> {:ok, g_id, y}
                  :error -> :error
                end

              {nil, %{op: :multiply, type: ^dtype} = sy} ->
                case match_external_silu(sy, local_map, all_nodes) do
                  {:ok, g_id} -> {:ok, g_id, x}
                  :error -> :error
                end

              _ ->
                :error
            end),
         g_ext <- Map.fetch!(all_nodes, gate_id),
         u_ext <- Map.fetch!(all_nodes, up_id),
         true <- g_ext.type == dtype and u_ext.type == dtype do
      out_is_scalar? = SymDim.static_eq?(total_elems, 1)

      {:ok, gate_id, up_id,
       not out_is_scalar? and SymDim.static_eq?(Types.shape_size(g_ext.shape), 1),
       not out_is_scalar? and SymDim.static_eq?(Types.shape_size(u_ext.shape), 1)}
    else
      _ -> :error
    end
  end

  defp finalize_elem_binary(spec, aliases, donated_by_out) do
    {out_root, _} = resolve_alias_chain(spec.out_id, aliases)
    donated = Map.get(donated_by_out, out_root)

    if donated == nil do
      {:ok, {:elem_binary, spec}}
    else
      {a_root, _} = resolve_alias_chain(spec.a_id, aliases)

      b_root =
        if spec.b_id != nil,
          do: elem(resolve_alias_chain(spec.b_id, aliases), 0),
          else: nil

      cond do
        b_root != nil and donated == b_root ->
          if spec.op in [0, 2, 4, 5] and a_root != b_root and not spec.b_is_scalar? do
            {:ok,
             {:elem_binary,
              %{
                spec
                | a_id: spec.b_id,
                  b_id: spec.a_id,
                  a_is_scalar?: spec.b_is_scalar?,
                  b_is_scalar?: spec.a_is_scalar?
              }}}
          else
            :unsupported
          end

        donated == a_root and spec.a_is_scalar? ->
          :unsupported

        true ->
          {:ok, {:elem_binary, spec}}
      end
    end
  end

  defp match_binary_elem(
         %{op: op, args: [a_id, b_id], type: dtype},
         local_map,
         all_nodes,
         oid,
         total_elems,
         aliases,
         donated_by_out
       ) do
    with {:ok, a_src} <- resolve_elem_operand(a_id, dtype, local_map, all_nodes, total_elems),
         {:ok, b_src} <- resolve_elem_operand(b_id, dtype, local_map, all_nodes, total_elems) do
      case {a_src, b_src} do
        {{:const, _}, {:const, _}} ->
          :unsupported

        {{:const, val}, {:buf, b_nid, b_sc?}} when op in [:add, :multiply, :max, :min] ->
          case Metal4Plan.quantize_const_f32_bits(val, dtype) do
            {:ok, cbits} ->
              finalize_elem_binary(
                %{
                  a_id: b_nid,
                  b_id: nil,
                  out_id: oid,
                  type: dtype,
                  op: Metal4Plan.binary_op_code(op),
                  total_elems: total_elems,
                  a_is_scalar?: b_sc?,
                  b_is_scalar?: true,
                  const_b_bits: cbits
                },
                aliases,
                donated_by_out
              )

            :unsupported ->
              :unsupported
          end

        {{:buf, a_nid, a_sc?}, {:const, val}} ->
          case Metal4Plan.quantize_const_f32_bits(val, dtype) do
            {:ok, cbits} ->
              finalize_elem_binary(
                %{
                  a_id: a_nid,
                  b_id: nil,
                  out_id: oid,
                  type: dtype,
                  op: Metal4Plan.binary_op_code(op),
                  total_elems: total_elems,
                  a_is_scalar?: a_sc?,
                  b_is_scalar?: true,
                  const_b_bits: cbits
                },
                aliases,
                donated_by_out
              )

            :unsupported ->
              :unsupported
          end

        {{:buf, a_nid, a_sc?}, {:buf, b_nid, b_sc?}} ->
          finalize_elem_binary(
            %{
              a_id: a_nid,
              b_id: b_nid,
              out_id: oid,
              type: dtype,
              op: Metal4Plan.binary_op_code(op),
              total_elems: total_elems,
              a_is_scalar?: a_sc?,
              b_is_scalar?: b_sc?,
              const_b_bits: nil
            },
            aliases,
            donated_by_out
          )

        _ ->
          :unsupported
      end
    else
      _ -> :unsupported
    end
  end

  defp resolve_elem_operand(nid, dtype, local_map, all_nodes, total_elems \\ nil) do
    out_is_scalar? = total_elems != nil and SymDim.static_eq?(total_elems, 1)

    case Map.get(local_map, nid) do
      nil ->
        ext = Map.fetch!(all_nodes, nid)

        if ext.type == dtype do
          {:ok,
           {:buf, nid, not out_is_scalar? and SymDim.static_eq?(Types.shape_size(ext.shape), 1)}}
        else
          :error
        end

      %{op: :constant, value: v} when is_number(v) ->
        {:ok, {:const, v}}

      %{op: :broadcast, args: [inner]} ->
        case Map.get(local_map, inner) do
          %{op: :constant, value: v} when is_number(v) ->
            {:ok, {:const, v}}

          nil ->
            ext = Map.fetch!(all_nodes, inner)

            if ext.type == dtype and SymDim.static_eq?(Types.shape_size(ext.shape), 1) do
              {:ok, {:buf, inner, not out_is_scalar?}}
            else
              :error
            end

          _ ->
            :error
        end

      _ ->
        :error
    end
  end

  defp float_dtype_code({:bf, 16}), do: 0
  defp float_dtype_code({:f, 16}), do: 1
  defp float_dtype_code({:f, 32}), do: 2
  defp float_dtype_code(_), do: nil

  defp classify_mixed_gemm(st) do
    with true <-
           st.type == {:f, 32} and st.rhs_type in [{:bf, 16}, {:f, 16}] and
             st.lhs_type in [{:f, 32}, st.rhs_type],
         true <- length(st.c1) == 1 and length(st.c2) == 1,
         true <- length(st.b1) == length(st.b2) do
      dims1 = Tuple.to_list(st.lhs_shape)
      dims2 = Tuple.to_list(st.rhs_shape)
      r1 = length(dims1)
      r2 = length(dims2)
      nb = length(st.b1)
      c1 = hd(st.c1)
      c2 = hd(st.c2)

      cond do
        nb == 0 and r1 == 2 and r2 == 2 and c1 == 1 and c2 in [0, 1] ->
          m = Enum.at(dims1, 0)
          k = Enum.at(dims1, 1)
          trans_b? = c2 == 1
          n = if trans_b?, do: Enum.at(dims2, 0), else: Enum.at(dims2, 1)

          {:ok,
           %{
             a_id: st.lhs,
             b_id: st.rhs,
             out_id: st.out_node,
             lhs_type: st.lhs_type,
             rhs_type: st.rhs_type,
             type: st.type,
             m: m,
             n: n,
             k: k,
             trans_b?: trans_b?,
             batch: 1
           }}

        nb >= 1 and st.b1 == Enum.to_list(0..(nb - 1)//1) and st.b2 == st.b1 and
          r1 == nb + 2 and r2 == nb + 2 and c1 == nb + 1 and c2 in [nb, nb + 1] ->
          batch = dims1 |> Enum.take(nb) |> Enum.reduce(1, &SymDim.mul(&2, &1))
          m = Enum.at(dims1, nb)
          k = Enum.at(dims1, nb + 1)
          trans_b? = c2 == nb + 1
          n = if trans_b?, do: Enum.at(dims2, nb), else: Enum.at(dims2, nb + 1)

          {:ok,
           %{
             a_id: st.lhs,
             b_id: st.rhs,
             out_id: st.out_node,
             lhs_type: st.lhs_type,
             rhs_type: st.rhs_type,
             type: st.type,
             m: m,
             n: n,
             k: k,
             trans_b?: trans_b?,
             batch: batch
           }}

        true ->
          :unsupported
      end
    else
      _ -> :unsupported
    end
  end

  defp classify_dense_gemm(st) do
    with true <- st.type in @float_types and st.lhs_type == st.type and st.rhs_type == st.type,
         true <- length(st.c1) == 1 and length(st.c2) == 1,
         true <- length(st.b1) == length(st.b2) do
      dims1 = Tuple.to_list(st.lhs_shape)
      dims2 = Tuple.to_list(st.rhs_shape)
      r1 = length(dims1)
      r2 = length(dims2)
      nb = length(st.b1)
      c1 = hd(st.c1)
      c2 = hd(st.c2)

      cond do
        nb == 0 and r1 == 2 and r2 == 2 and c1 == 1 and c2 in [0, 1] ->
          m = Enum.at(dims1, 0)
          k = Enum.at(dims1, 1)
          trans_b? = c2 == 1
          n = if trans_b?, do: Enum.at(dims2, 0), else: Enum.at(dims2, 1)

          {:ok,
           %{
             a_id: st.lhs,
             b_id: st.rhs,
             out_id: st.out_node,
             type: st.type,
             m: m,
             n: n,
             k: k,
             trans_b?: trans_b?,
             batch: 1
           }}

        nb >= 1 and st.b1 == Enum.to_list(0..(nb - 1)//1) and st.b2 == st.b1 and
          r1 == nb + 2 and r2 == nb + 2 and c1 == nb + 1 and c2 in [nb, nb + 1] ->
          batch = dims1 |> Enum.take(nb) |> Enum.reduce(1, &SymDim.mul(&2, &1))
          m = Enum.at(dims1, nb)
          k = Enum.at(dims1, nb + 1)
          trans_b? = c2 == nb + 1
          n = if trans_b?, do: Enum.at(dims2, nb), else: Enum.at(dims2, nb + 1)

          {:ok,
           %{
             a_id: st.lhs,
             b_id: st.rhs,
             out_id: st.out_node,
             type: st.type,
             m: m,
             n: n,
             k: k,
             trans_b?: trans_b?,
             batch: batch
           }}

        true ->
          :unsupported
      end
    else
      _ -> :unsupported
    end
  end

  defp classify_gemm_v2(st) do
    fp8_ok? =
      st.lhs_type in [{:f8_e4m3fn, 8}, {:f, 8}] and st.rhs_type == st.lhs_type and
        st.type in @float_types

    int8_ok? = st.lhs_type == {:s, 8} and st.rhs_type == {:s, 8} and st.type == {:s, 32}

    with true <- fp8_ok? or int8_ok?,
         true <- length(st.c1) == 1 and length(st.c2) == 1,
         true <- length(st.b1) == length(st.b2) do
      dims1 = Tuple.to_list(st.lhs_shape)
      dims2 = Tuple.to_list(st.rhs_shape)
      r1 = length(dims1)
      r2 = length(dims2)
      nb = length(st.b1)
      c1 = hd(st.c1)
      c2 = hd(st.c2)

      cond do
        nb == 0 and r1 == 2 and r2 == 2 and c1 == 1 and c2 in [0, 1] ->
          m = Enum.at(dims1, 0)
          k = Enum.at(dims1, 1)
          trans_b? = c2 == 1
          n = if trans_b?, do: Enum.at(dims2, 0), else: Enum.at(dims2, 1)

          {:ok,
           %{
             a_id: st.lhs,
             b_id: st.rhs,
             out_id: st.out_node,
             lhs_type: st.lhs_type,
             rhs_type: st.rhs_type,
             type: st.type,
             m: m,
             n: n,
             k: k,
             trans_b?: trans_b?,
             batch: 1
           }}

        nb >= 1 and st.b1 == Enum.to_list(0..(nb - 1)//1) and st.b2 == st.b1 and
          r1 == nb + 2 and r2 == nb + 2 and c1 == nb + 1 and c2 in [nb, nb + 1] ->
          batch = dims1 |> Enum.take(nb) |> Enum.reduce(1, &SymDim.mul(&2, &1))
          m = Enum.at(dims1, nb)
          k = Enum.at(dims1, nb + 1)
          trans_b? = c2 == nb + 1
          n = if trans_b?, do: Enum.at(dims2, nb), else: Enum.at(dims2, nb + 1)

          {:ok,
           %{
             a_id: st.lhs,
             b_id: st.rhs,
             out_id: st.out_node,
             lhs_type: st.lhs_type,
             rhs_type: st.rhs_type,
             type: st.type,
             m: m,
             n: n,
             k: k,
             trans_b?: trans_b?,
             batch: batch
           }}

        true ->
          :unsupported
      end
    else
      _ -> :unsupported
    end
  end

  defp fuse_gemm_v2_residual_stages(stages, all_nodes, output_ids) do
    alias DarkFlameMaster.Graph.Stage
    consumers = Stage.count_stage_consumers(stages)
    indexed = Enum.with_index(stages)

    match =
      Enum.find_value(indexed, fn
        {{:dot, dot_st}, dot_idx} ->
          dot_out = dot_st.out_node

          if not MapSet.member?(output_ids, dot_out) and
               Map.get(consumers, dot_out, 0) == 1 and
               match?({:ok, _}, classify_gemm_v2(dot_st)) do
            Enum.find_value(indexed, fn
              {{:fused_elem, elem_st}, elem_idx} when elem_idx > dot_idx ->
                out_nodes = Map.get(elem_st, :out_nodes, [elem_st.out_node])

                with [out_id] <- out_nodes,
                     [%{id: ^out_id, op: :add, args: [a, b], shape: out_shape, type: out_type}] <-
                       elem_st.nodes,
                     true <- out_shape == dot_st.out_shape and out_type == dot_st.type,
                     res_id when is_integer(res_id) and res_id != dot_out <-
                       (cond do
                          a == dot_out and b != dot_out -> b
                          b == dot_out and a != dot_out -> a
                          true -> nil
                        end),
                     true <- res_id in elem_st.inputs,
                     %{shape: ^out_shape, type: ^out_type} <- Map.get(all_nodes, res_id) do
                  {dot_idx, elem_idx}
                else
                  _ -> nil
                end

              _ ->
                nil
            end)
          end

        _ ->
          nil
      end)

    case match do
      nil ->
        stages

      {dot_idx, elem_idx} ->
        {:dot, dot_st} = Enum.at(stages, dot_idx)
        {:fused_elem, elem_st} = Enum.at(stages, elem_idx)

        fused =
          {:dot_fused,
           %{
             id: elem_st.id,
             out_node: elem_st.out_node,
             dot: dot_st,
             epilogue: elem_st,
             out_shape: elem_st.shape,
             type: elem_st.type,
             size: elem_st.size
           }}

        stages
        |> Enum.with_index()
        |> Enum.flat_map(fn {st, idx} ->
          cond do
            idx == dot_idx -> []
            idx == elem_idx -> [fused]
            true -> [st]
          end
        end)
        |> fuse_gemm_v2_residual_stages(all_nodes, output_ids)
    end
  end

  defp extract_simple_residual_add(st, all_nodes) do
    dot_id = st.dot.out_node
    ep_nodes = get_in(st, [:epilogue, :nodes]) || Map.get(st, :epilogue_nodes, [])

    case ep_nodes do
      [%{id: oid, op: :add, args: [a, b], type: dtype}] when oid == st.out_node ->
        res_id =
          cond do
            a == dot_id and b != dot_id -> b
            b == dot_id and a != dot_id -> a
            true -> nil
          end

        case res_id && Map.get(all_nodes, res_id) do
          %{type: ^dtype, shape: shape} when shape == st.out_shape ->
            {:ok, res_id}

          _ ->
            :unsupported
        end

      _ ->
        :unsupported
    end
  end

  defp extract_rope_cs_strides(outer_dims, cs_shape, cs_axes) do
    # outer_dims is [B, S, H] (len 3) or [S, H] (len 2, treat B=1)
    {norm_outer, shift} =
      case outer_dims do
        [b, s, h] -> {[b, s, h], 0}
        [s, h] -> {[1, s, h], 1}
      end

    rank = length(outer_dims) + 1
    last_ax = rank - 1
    cs_dims = Tuple.to_list(cs_shape)
    cs_strides = Types.row_major_strides(cs_shape)
    axis_to_src = cs_axes |> Enum.with_index() |> Map.new()

    stride_for_ax = fn orig_ax ->
      if orig_ax < 0 do
        0
      else
        case Map.get(axis_to_src, orig_ax) do
          nil ->
            0

          src_ax ->
            if SymDim.static_eq?(Enum.at(cs_dims, src_ax), 1),
              do: 0,
              else: Enum.at(cs_strides, src_ax)
        end
      end
    end

    last_unit? =
      case Map.get(axis_to_src, last_ax) do
        nil -> true
        src_ax -> SymDim.static_eq?(Enum.at(cs_dims, src_ax), 1)
      end

    [_b, s_dim, h_dim] = norm_outer

    {:ok,
     %{
       seq_dim: s_dim,
       h_dim: h_dim,
       sb: stride_for_ax.(0 - shift),
       ss: stride_for_ax.(1 - shift),
       sh: stride_for_ax.(2 - shift),
       last_unit?: last_unit?
     }}
  end

  defp extract_qkv_scatter(st) do
    out_dims = Tuple.to_list(st.kv_out_shape)
    slice_dims = Tuple.to_list(st.scatter_slice_shape)
    out_strides = Types.row_major_strides(st.kv_out_shape)

    Enum.with_index(st.scatter_starts)
    |> Enum.reduce_while({:ok, [], nil}, fn {spec, ax}, {:ok, statics, dyn_acc} ->
      td = Enum.at(out_dims, ax)
      sd = Enum.at(slice_dims, ax)
      stride = Enum.at(out_strides, ax)

      case spec do
        {:static, 0} ->
          {:cont, {:ok, statics, dyn_acc}}

        {tag, v} when tag in [:static, :clamped_static] ->
          {:cont, {:ok, [{v, td, sd, stride} | statics], dyn_acc}}

        {:dynamic, sid} when is_nil(dyn_acc) ->
          st_type = Map.fetch!(st.scatter_dyn_start_types, sid)

          if st_type in [{:s, 64}, {:s, 32}] do
            {:cont,
             {:ok, statics,
              %{id: sid, td: td, sd: sd, stride: stride, is_s32?: st_type == {:s, 32}}}}
          else
            {:halt, :unsupported}
          end

        _ ->
          {:halt, :unsupported}
      end
    end)
    |> case do
      {:ok, statics, dyn} -> {:ok, %{statics: Enum.reverse(statics), dyn: dyn}}
      :unsupported -> :unsupported
    end
  end
end
