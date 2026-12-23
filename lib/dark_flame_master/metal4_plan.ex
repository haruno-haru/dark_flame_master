defmodule DarkFlameMaster.Metal4Plan do
  @moduledoc false

  import Bitwise

  alias DarkFlameMaster.{Graph, NIF, SymDim, Types}

  @plan_magic 0x344D4644
  @plan_abi 1
  @plan_flag_flush 1
  @max_args 14
  @max_params 128
  @max_cmds 4096
  @max_u16 0xFFFF
  @max_u32 0xFFFFFFFF
  @max_i32 0x7FFFFFFF
  @max_u64 0xFFFFFFFFFFFFFFFF

  @space_null 0
  @space_in 1
  @space_out 2
  @space_scratch 3

  @arg_read 1
  @arg_write 2
  @arg_rw 3

  @flag_skip_if_same_buf 1
  @flag_null_alias_a_on_inpl 2

  @no_inplace 0xFFFF
  @no_alias 0xFF

  # Kernel IDs matching c_src/dfm_metal4_bridge.h
  @k_qmm_w4_gemv_bf16 0
  @k_qmm_w4_gemv_bf16_inplace 1
  @k_qmm_w4_gemv_f16 2
  @k_qmm_w4_gemv_f16_inplace 3
  @k_qmm_w4_gemv_f32 4
  @k_qmm_w4_gemv_f32_inplace 5
  @k_qmm_w8_gemv_bf16 6
  @k_qmm_w8_gemv_bf16_inplace 7
  @k_qmm_w8_gemv_f16 8
  @k_qmm_w8_gemv_f16_inplace 9
  @k_qmm_w8_gemv_f32 10
  @k_qmm_w8_gemv_f32_inplace 11

  @k_qmm_w4_nax_64x64_bf16 12
  @k_qmm_w4_nax_64x64_bf16_inplace 13
  @k_qmm_w4_nax_128x64_bf16 14
  @k_qmm_w4_nax_128x64_bf16_inplace 15
  @k_qmm_w4_nax_32x64_bf16 16
  @k_qmm_w4_nax_32x64_bf16_inplace 17
  @k_qmm_w4_nax_64x64_f16 18
  @k_qmm_w4_nax_64x64_f16_inplace 19
  @k_qmm_w4_nax_128x64_f16 20
  @k_qmm_w4_nax_128x64_f16_inplace 21
  @k_qmm_w4_nax_32x64_f16 22
  @k_qmm_w4_nax_32x64_f16_inplace 23
  @k_qmm_w8_nax_64x64_bf16 24
  @k_qmm_w8_nax_64x64_bf16_inplace 25
  @k_qmm_w8_nax_64x64_f16 26
  @k_qmm_w8_nax_64x64_f16_inplace 27
  @k_qmm_w4_nax_32x64_f32 28
  @k_qmm_w4_nax_32x64_f32_inplace 29
  @k_qmm_w8_nax_32x64_f32 30
  @k_qmm_w8_nax_32x64_f32_inplace 31

  @k_gemm_nt_bf16 32
  @k_gemm_nt_bf16_inplace 33
  @k_gemm_nn_bf16 34
  @k_gemm_nn_bf16_inplace 35
  @k_gemm_nt_f16 36
  @k_gemm_nt_f16_inplace 37
  @k_gemm_nn_f16 38
  @k_gemm_nn_f16_inplace 39
  @k_gemm_nt_f32 40
  @k_gemm_nt_f32_inplace 41
  @k_gemm_nn_f32 42
  @k_gemm_nn_f32_inplace 43

  @k_rms_norm_bf16 44
  @k_rms_norm_f16 45
  @k_rms_norm_f32 46
  @k_qkv_post_bf16 47
  @k_qkv_post_f16 48
  @k_qkv_post_f32 49
  @k_flash_decode_split_bf16 50
  @k_flash_decode_split_f16 51
  @k_flash_decode_split_f32 52
  @k_flash_decode_combine_bf16 53
  @k_flash_decode_combine_f16 54
  @k_flash_decode_combine_f32 55
  @k_flash_prefill_d64_bf16 56
  @k_flash_prefill_d128_bf16 57
  @k_flash_prefill_d64_f16 58
  @k_flash_prefill_d128_f16 59
  @k_flash_prefill_d64_f32 60
  @k_flash_prefill_d128_f32 61

  @k_split_swiglu_bf16 62
  @k_split_swiglu_f16 63
  @k_split_swiglu_f32 64
  @k_quant_dequant_bf16 65
  @k_quant_dequant_f16 66
  @k_quant_dequant_f32 67
  @k_gather_1d 68
  @k_copy_bytes 69
  @k_slice_nd 70
  @k_put_slice_nd 71
  @k_iota_s64 72
  @k_iota_le_mask_u8 73
  @k_elem_binary_bf16 74
  @k_elem_binary_f16 75
  @k_elem_binary_f32 76
  @k_elem_unary_bf16 77
  @k_elem_unary_f16 78
  @k_elem_unary_f32 79
  @k_cast 80
  @k_arg_reduce 81

  @k_rms_norm_bf16_inplace 82
  @k_rms_norm_f16_inplace 83
  @k_rms_norm_f32_inplace 84
  @k_elem_binary_bf16_inplace 85
  @k_elem_binary_f16_inplace 86
  @k_elem_binary_f32_inplace 87
  @k_elem_unary_bf16_inplace 88
  @k_elem_unary_f16_inplace 89
  @k_elem_unary_f32_inplace 90

  @k_qmm_w4_nax_staged64_bf16 91
  @k_qmm_w4_nax_staged64_bf16_inplace 92
  @k_qmm_w4_nax_staged64_f16 93
  @k_qmm_w4_nax_staged64_f16_inplace 94
  @k_arg_reduce_part 95
  @k_arg_reduce_final 96
  @k_qmm_w4_gemv_g64_bf16 97
  @k_qmm_w4_gemv_g64_bf16_inplace 98
  @k_qmm_w4_gemv_g64_f16 99
  @k_qmm_w4_gemv_g64_f16_inplace 100

  @zero_arg <<0::unsigned-8, 0::unsigned-8, 0::unsigned-little-16, 0::unsigned-little-32,
              0::unsigned-little-64, 0::unsigned-little-64>>

  @float_types [{:bf, 16}, {:f, 16}, {:f, 32}]

  defstruct [
    :ops,
    :node_bytes,
    :input_slots,
    :output_primary,
    :output_bytes,
    :output_copies,
    :aliases,
    :scratch_intervals,
    :fast_nax_ok?,
    :staged_w4_ok?,
    :prefill_nax_ok?,
    :static_encoded
  ]

  @type t :: %__MODULE__{}

  @spec bridge_info() :: map()
  def bridge_info do
    try do
      case NIF.gpu_metal4_bridge_info() do
        info when is_map(info) -> info
        _ -> %{}
      end
    rescue
      _ -> %{}
    catch
      _, _ -> %{}
    end
  end

  @spec bridge_enabled?() :: boolean()
  def bridge_enabled? do
    Map.get(bridge_info(), :enabled, false) == true
  end

  @spec compile(Graph.t(), keyword()) :: {:ok, t()} | :unsupported
  def compile(%Graph{} = graph, opts \\ []) do
    input_slots =
      Map.new(graph.inputs, fn inp -> {inp.node_id, inp.slot} end)

    {output_primary, output_dups} =
      graph.outputs
      |> Enum.with_index()
      |> Enum.reduce({%{}, []}, fn {out, slot}, {prim, dups} ->
        case Map.fetch(prim, out.node_id) do
          :error -> {Map.put(prim, out.node_id, slot), dups}
          {:ok, first_slot} -> {prim, [{first_slot, slot, out.bytes} | dups]}
        end
      end)

    node_bytes =
      Map.new(graph.nodes, fn {nid, node} ->
        {nid, node_byte_size_expr(node)}
      end)

    with {:ok, aliases, ops} <- lower_stages(graph.stages, graph.nodes, input_slots) do
      # Outputs that are directly inputs or view_aliases need a copy (skipped if donated)
      producer_set =
        ops
        |> Enum.flat_map(&op_defs/1)
        |> MapSet.new()

      output_copies =
        graph.outputs
        |> Enum.with_index()
        |> Enum.flat_map(fn {out, out_slot} ->
          nid = out.node_id

          cond do
            Map.fetch!(output_primary, nid) != out_slot ->
              []

            MapSet.member?(producer_set, nid) ->
              []

            Map.has_key?(aliases, nid) or Map.has_key?(input_slots, nid) ->
              [{nid, out_slot, out.bytes}]

            true ->
              []
          end
        end)

      all_ops =
        ops ++
          Enum.map(output_copies, fn {src_nid, out_slot, bytes_expr} ->
            {:copy_to_out, src_nid, out_slot, bytes_expr}
          end) ++
          Enum.map(Enum.reverse(output_dups), fn {src_out_slot, dst_out_slot, bytes_expr} ->
            {:copy_out_to_out, src_out_slot, dst_out_slot, bytes_expr}
          end)

      # Verify every graph output is either produced or copied
      covered_outs =
        MapSet.union(
          producer_set,
          MapSet.new(output_copies, &elem(&1, 0))
        )

      all_outs_covered? =
        Enum.all?(Map.keys(output_primary), &MapSet.member?(covered_outs, &1))

      if not all_outs_covered? do
        :unsupported
      else
        scratch_intervals =
          compute_scratch_intervals(all_ops, input_slots, output_primary, aliases)

        info =
          if Keyword.has_key?(opts, :staged_w4_ok) and Keyword.has_key?(opts, :prefill_nax_ok) do
            nil
          else
            bridge_info()
          end

        default_cap = fn key ->
          if is_map(info) and Map.get(info, :context_ready, false) do
            Map.get(info, key, Map.get(info, :fast_nax_ok, false)) == true
          else
            true
          end
        end

        staged_w4_ok? =
          cond do
            Keyword.has_key?(opts, :staged_w4_ok) -> Keyword.get(opts, :staged_w4_ok) == true
            Keyword.has_key?(opts, :fast_nax_ok) -> Keyword.get(opts, :fast_nax_ok) == true
            true -> default_cap.(:staged_w4_ok)
          end

        prefill_nax_ok? =
          cond do
            Keyword.has_key?(opts, :prefill_nax_ok) -> Keyword.get(opts, :prefill_nax_ok) == true
            Keyword.has_key?(opts, :fast_nax_ok) -> Keyword.get(opts, :fast_nax_ok) == true
            true -> default_cap.(:prefill_nax_ok)
          end

        plan = %__MODULE__{
          ops: all_ops,
          node_bytes: node_bytes,
          input_slots: input_slots,
          output_primary: output_primary,
          output_bytes: Enum.map(graph.outputs, & &1.bytes),
          output_copies: output_copies,
          aliases: aliases,
          scratch_intervals: scratch_intervals,
          fast_nax_ok?: staged_w4_ok? and prefill_nax_ok?,
          staged_w4_ok?: staged_w4_ok?,
          prefill_nax_ok?: prefill_nax_ok?,
          static_encoded: nil
        }

        if graph.dynamic_dims == [] do
          case do_encode(plan, {}) do
            {:ok, bin, scr_bytes} ->
              # Slim static plan: drop symbolic IR/maps so cached plans stay compact.
              {:ok, %__MODULE__{static_encoded: {bin, scr_bytes}}}

            :unsupported ->
              :unsupported
          end
        else
          {:ok, plan}
        end
      end
    end
  end

  @spec encode(t(), tuple()) :: {:ok, binary(), non_neg_integer()} | :unsupported
  def encode(%__MODULE__{static_encoded: {bin, scr}}, _dims_tuple), do: {:ok, bin, scr}

  def encode(%__MODULE__{} = plan, dims_tuple) do
    do_encode(plan, dims_tuple)
  end

  ## Stage Lowering (Graph IR -> Symbolic Metal 4 Ops)

  defp lower_stages(stages, all_nodes, input_slots) do
    Enum.reduce_while(stages, {:ok, %{}, []}, fn stage, {:ok, aliases, ops_rev} ->
      case lower_stage(stage, all_nodes, aliases, input_slots) do
        {:alias, out_id, src_id, byte_off_expr} ->
          {root_id, prev_off} = resolve_alias_chain(src_id, aliases)
          tot_off = SymDim.add(prev_off, byte_off_expr)
          {:cont, {:ok, Map.put(aliases, out_id, {root_id, tot_off}), ops_rev}}

        {:ops, new_ops} ->
          {:cont, {:ok, aliases, Enum.reverse(new_ops, ops_rev)}}

        :unsupported ->
          {:halt, :unsupported}
      end
    end)
    |> case do
      {:ok, aliases, ops_rev} -> {:ok, aliases, Enum.reverse(ops_rev)}
      :unsupported -> :unsupported
    end
  end

  defp resolve_alias_chain(nid, aliases) do
    case Map.fetch(aliases, nid) do
      {:ok, {root, off}} -> {root, off}
      :error -> {nid, 0}
    end
  end

  defp lower_stage({:view_alias, st}, _all_nodes, _aliases, _input_slots) do
    elem_off = Map.get(st, :elem_offset, 0)
    eb = elem_bytes(st.type)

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
    if st.bits in [4, 8] and st.group_size in [32, 64, 128] and
         st.mode in [:affine, :symmetric] and
         st.type in @float_types and st.x_type == st.type and st.scale_type == st.type do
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
    else
      :unsupported
    end
  end

  defp lower_stage({:quant_dequantize, st}, _all_nodes, _aliases, _input_slots) do
    if st.bits in [4, 8] and st.group_size in [32, 64, 128] and
         st.mode in [:affine, :symmetric] and st.type in @float_types do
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
    else
      :unsupported
    end
  end

  defp lower_stage({:dot, st}, _all_nodes, _aliases, _input_slots) do
    case classify_dense_gemm(st) do
      {:ok, spec} -> {:ops, [{:gemm, Map.put(spec, :res_id, nil)}]}
      :unsupported -> :unsupported
    end
  end

  defp lower_stage({:dot_fused, st}, all_nodes, _aliases, _input_slots) do
    dot = st.dot

    with {:ok, spec} <- classify_dense_gemm(%{dot | out_node: st.out_node}),
         {:ok, res_id} <- extract_simple_residual_add(st, all_nodes) do
      {:ops, [{:gemm, spec |> Map.put(:res_id, res_id) |> Map.put(:out_id, st.out_node)}]}
    else
      _ -> :unsupported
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
      eb = elem_bytes(st.type)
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

    can_prefill? = d in [64, 128]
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
    out_nodes = Map.get(st, :out_nodes, [st.out_node])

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
    eb = elem_bytes(st.type)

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
    eb = elem_bytes(st.type)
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
    eb = elem_bytes(st.type)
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
    in_code = arg_reduce_in_code(st.input_type)
    out_code = arg_reduce_out_code(st.type)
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

  defp lower_stage({:fused_elem, st}, all_nodes, _aliases, _input_slots) do
    out_nodes = Map.get(st, :out_nodes, [st.out_node])

    # Multi-output fused stages share inputs across outputs; sequential lowering would
    # risk clobbering a donated input in-place before sibling outputs read it.
    case out_nodes do
      [oid] ->
        local_map = Map.new(st.nodes, fn n -> {n.id, n} end)

        case lower_fused_output(oid, local_map, all_nodes) do
          {:ok, op} -> {:ops, [op]}
          :unsupported -> :unsupported
        end

      _ ->
        :unsupported
    end
  end

  defp lower_stage(_other, _all_nodes, _aliases, _input_slots), do: :unsupported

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

  defp lower_fused_output(oid, local_map, all_nodes) do
    root_node = Map.fetch!(local_map, oid)
    node = unwrap_local_views(root_node, local_map)
    total_elems = Types.shape_size(root_node.shape)

    cond do
      # 1. Pure copy / reshape of external tensor with same element count & type
      node.op in [:reshape, :squeeze, :new_axis] and
        length(node.args) == 1 and not Map.has_key?(local_map, hd(node.args)) ->
        src_id = hd(node.args)
        src_node = Map.fetch!(all_nodes, src_id)

        if src_node.type == node.type and elem_bytes(node.type) > 0 do
          {:ok, {:copy_node, src_id, oid, SymDim.mul(total_elems, elem_bytes(node.type))}}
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
        src_code = cast_type_code(Map.fetch!(all_nodes, src_id).type)
        dst_code = cast_type_code(node.type)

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

      # 5. SiLU fused inside fused_elem (x * sigmoid(x))
      node.op == :multiply and node.type in @float_types ->
        case match_external_silu(node, local_map, all_nodes) do
          {:ok, src_id} ->
            {:ok,
             {:elem_unary,
              %{in_id: src_id, out_id: oid, type: node.type, op: 2, total_elems: total_elems}}}

          :error ->
            match_binary_elem(node, local_map, all_nodes, oid, total_elems)
        end

      # 6. Binary elementwise op on bf16/f16/f32
      node.op in [:add, :subtract, :multiply, :divide, :max, :min] and node.type in @float_types ->
        match_binary_elem(node, local_map, all_nodes, oid, total_elems)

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
              op: unary_op_code(node.op),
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

  defp match_binary_elem(
         %{op: op, args: [a_id, b_id], type: dtype},
         local_map,
         all_nodes,
         oid,
         total_elems
       ) do
    with {:ok, a_src} <- resolve_elem_operand(a_id, dtype, local_map, all_nodes),
         {:ok, b_src} <- resolve_elem_operand(b_id, dtype, local_map, all_nodes) do
      case {a_src, b_src} do
        {{:const, _}, {:const, _}} ->
          :unsupported

        {{:const, val}, {:buf, b_nid, b_sc?}} when op in [:add, :multiply, :max, :min] ->
          case quantize_const_f32_bits(val, dtype) do
            {:ok, cbits} ->
              {:ok,
               {:elem_binary,
                %{
                  a_id: b_nid,
                  b_id: nil,
                  out_id: oid,
                  type: dtype,
                  op: binary_op_code(op),
                  total_elems: total_elems,
                  a_is_scalar?: b_sc?,
                  b_is_scalar?: true,
                  const_b_bits: cbits
                }}}

            :unsupported ->
              :unsupported
          end

        {{:buf, a_nid, a_sc?}, {:const, val}} ->
          case quantize_const_f32_bits(val, dtype) do
            {:ok, cbits} ->
              {:ok,
               {:elem_binary,
                %{
                  a_id: a_nid,
                  b_id: nil,
                  out_id: oid,
                  type: dtype,
                  op: binary_op_code(op),
                  total_elems: total_elems,
                  a_is_scalar?: a_sc?,
                  b_is_scalar?: true,
                  const_b_bits: cbits
                }}}

            :unsupported ->
              :unsupported
          end

        {{:buf, a_nid, a_sc?}, {:buf, b_nid, b_sc?}} ->
          {:ok,
           {:elem_binary,
            %{
              a_id: a_nid,
              b_id: b_nid,
              out_id: oid,
              type: dtype,
              op: binary_op_code(op),
              total_elems: total_elems,
              a_is_scalar?: a_sc?,
              b_is_scalar?: b_sc?,
              const_b_bits: nil
            }}}

        _ ->
          :unsupported
      end
    else
      _ -> :unsupported
    end
  end

  defp resolve_elem_operand(nid, dtype, local_map, all_nodes) do
    case Map.get(local_map, nid) do
      nil ->
        ext = Map.fetch!(all_nodes, nid)

        if ext.type == dtype do
          {:ok, {:buf, nid, SymDim.static_eq?(Types.shape_size(ext.shape), 1)}}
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
              {:ok, {:buf, inner, true}}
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

  ## Liveness & Scratch Interval Analysis

  defp op_defs({:rms_norm, s}), do: [s.out_id]
  defp op_defs({:qmm, s}), do: [s.out_id]
  defp op_defs({:quant_dequant, s}), do: [s.out_id]
  defp op_defs({:gemm, s}), do: [s.out_id]

  defp op_defs({:qkv_post, s}) do
    [s.q_out, s.k_out, s.v_out, s.k_slice_out, s.v_slice_out] |> Enum.reject(&is_nil/1)
  end

  defp op_defs({:flash_attention, s}), do: [s.out_id]
  defp op_defs({:split_swiglu, s}), do: [s.out_id]
  defp op_defs({:gather_1d, s}), do: [s.out_id]
  defp op_defs({:slice_nd, s}), do: [s.out_id]
  defp op_defs({:put_slice_nd, s}), do: [s.out_id]
  defp op_defs({:arg_reduce, s}), do: [s.out_id]
  defp op_defs({:copy_node, _src, dst, _b}), do: [dst]
  defp op_defs({:iota_s64, s}), do: [s.out_id]
  defp op_defs({:iota_le_mask, s}), do: [s.out_id]
  defp op_defs({:cast, s}), do: [s.out_id]
  defp op_defs({:elem_binary, s}), do: [s.out_id]
  defp op_defs({:elem_unary, s}), do: [s.out_id]
  defp op_defs({:copy_to_out, _src, _slot, _b}), do: []
  defp op_defs({:copy_out_to_out, _s1, _s2, _b}), do: []

  defp op_uses({:rms_norm, s}), do: Enum.reject([s.in_id, s.gamma_id], &is_nil/1)
  defp op_uses({:qmm, s}), do: Enum.reject([s.x_id, s.w_id, s.s_id, s.b_id, s.res_id], &is_nil/1)
  defp op_uses({:quant_dequant, s}), do: Enum.reject([s.w_id, s.s_id, s.b_id], &is_nil/1)
  defp op_uses({:gemm, s}), do: Enum.reject([s.a_id, s.b_id, s.res_id], &is_nil/1)

  defp op_uses({:qkv_post, s}) do
    dyn_id = if s.scatter.dyn, do: s.scatter.dyn.id, else: nil

    [
      s.q_input,
      s.k_input,
      s.v_input,
      s.cos,
      s.sin,
      s.k_target,
      s.v_target,
      s.q_norm_gamma,
      s.k_norm_gamma,
      dyn_id
    ]
    |> Enum.reject(&is_nil/1)
  end

  defp op_uses({:flash_attention, s}),
    do: Enum.reject([s.q_id, s.k_id, s.v_id, s.mask_id], &is_nil/1)

  defp op_uses({:split_swiglu, s}), do: [s.src_id]
  defp op_uses({:gather_1d, s}), do: [s.table_id, s.indices_id]
  defp op_uses({:slice_nd, s}), do: [s.src_id]

  defp op_uses({:put_slice_nd, s}),
    do: Enum.reject([s.target_id, s.slice_id, s.dyn_id], &is_nil/1)

  defp op_uses({:arg_reduce, s}), do: [s.in_id]
  defp op_uses({:copy_node, src, _dst, _b}), do: [src]
  defp op_uses({:iota_s64, _s}), do: []
  defp op_uses({:iota_le_mask, s}), do: [s.pos_id]
  defp op_uses({:cast, s}), do: [s.in_id]
  defp op_uses({:elem_binary, s}), do: Enum.reject([s.a_id, s.b_id], &is_nil/1)
  defp op_uses({:elem_unary, s}), do: [s.in_id]
  defp op_uses({:copy_to_out, src, _slot, _b}), do: [src]
  defp op_uses({:copy_out_to_out, _s1, _s2, _b}), do: []

  defp compute_scratch_intervals(ops, input_slots, output_primary, aliases) do
    indexed = Enum.with_index(ops)

    # Record first definition index and last use index for every non-input, non-output, non-alias node
    {defs, uses} =
      Enum.reduce(indexed, {%{}, %{}}, fn {op, idx}, {d_acc, u_acc} ->
        d_acc =
          Enum.reduce(op_defs(op), d_acc, fn nid, acc ->
            if Map.has_key?(input_slots, nid) or Map.has_key?(output_primary, nid) or
                 Map.has_key?(aliases, nid) do
              acc
            else
              Map.put_new(acc, nid, idx)
            end
          end)

        u_acc =
          Enum.reduce(op_uses(op), u_acc, fn raw_nid, acc ->
            {root, _} = resolve_alias_chain(raw_nid, aliases)
            Map.update(acc, root, idx, &max(&1, idx))
          end)

        # Also reserve ephemeral split scratch for flash_attention and parallel arg_reduce at [idx, idx]
        d_acc =
          case op do
            {:flash_attention, s} -> Map.put(d_acc, {:fd_tmp, s.id}, idx)
            {:arg_reduce, s} -> Map.put(d_acc, {:arg_tmp, s.id}, idx)
            _ -> d_acc
          end

        {d_acc, u_acc}
      end)

    defs
    |> Enum.map(fn {key, def_idx} ->
      last_use =
        case key do
          {:fd_tmp, _} -> def_idx
          {:arg_tmp, _} -> def_idx
          nid -> max(def_idx, Map.get(uses, nid, def_idx))
        end

      {key, def_idx, last_use}
    end)
    |> Enum.sort_by(fn {_k, def_idx, _lu} -> def_idx end)
  end

  ## Concrete Per-Call Encoding -> Binary POD Buffer

  defp do_encode(%__MODULE__{} = plan, dims_tuple) do
    try do
      do_encode_checked(plan, dims_tuple)
    catch
      :throw, :metal4_encode_unsupported -> :unsupported
    end
  end

  defp do_encode_checked(%__MODULE__{} = plan, dims_tuple) do
    staged_w4_ok? = Map.get(plan, :staged_w4_ok?, Map.get(plan, :fast_nax_ok?, true))
    prefill_nax_ok? = Map.get(plan, :prefill_nax_ok?, Map.get(plan, :fast_nax_ok?, true))

    # 1. Pre-evaluate dynamic sizes for all scratch keys + FlashDecode/ArgReduce split counts
    {fa_splits, arg_splits} =
      Enum.reduce(plan.ops, {%{}, %{}}, fn
        {:flash_attention, s}, {fa_acc, arg_acc} ->
          s_q = eval_dim(s.s_q, dims_tuple)
          s_kv = eval_dim(s.s_kv, dims_tuple)
          b = eval_dim(s.b, dims_tuple)

          use_decode? =
            s_q <= 8 or s.d not in [64, 128] or
              (s.type in [{:bf, 16}, {:f, 16}] and not prefill_nax_ok?)

          splits = if use_decode?, do: choose_fd_splits(s, s_kv), else: 0

          tmp_bytes =
            if splits > 1 and b > 0 and s_q > 0 and s_kv > 0 do
              rows = b * s.h_q * s_q
              po_len = rows * splits * s.d * 4
              pml_len = rows * splits * 2 * 4
              po_stride = align256(po_len)
              pml_stride = align256(pml_len)
              {po_len, po_stride, pml_len, po_stride + pml_stride}
            else
              {0, 0, 0, 0}
            end

          {Map.put(fa_acc, s.id, {use_decode?, splits, tmp_bytes}), arg_acc}

        {:arg_reduce, s}, {fa_acc, arg_acc} ->
          outer = eval_dim(s.outer_size, dims_tuple)
          red = eval_dim(s.red_size, dims_tuple)

          entry =
            if outer > 0 and outer <= 16 and red >= 8192 do
              splits = min(64, max(2, ceil_div(red, 2048)))
              pv_len = outer * splits * 8
              pi_len = outer * splits * 8
              pv_stride = align256(pv_len)
              pi_stride = align256(pi_len)
              {splits, pv_len, pv_stride, pi_len, pv_stride + pi_stride}
            else
              {1, 0, 0, 0, 0}
            end

          {fa_acc, Map.put(arg_acc, s.id, entry)}

        _, acc ->
          acc
      end)

    # 2. Greedy first-fit liveness scratch packing (256-byte aligned)
    {scratch_map, total_scratch} =
      Enum.reduce(plan.scratch_intervals, {%{}, [], 0}, fn {key, def_i, last_i},
                                                           {smap, active, peak} ->
        sz =
          case key do
            {:fd_tmp, fid} ->
              {_, _, {_, _, _, tot}} = Map.fetch!(fa_splits, fid)
              tot

            {:arg_tmp, aid} ->
              {_, _, _, _, tot} = Map.fetch!(arg_splits, aid)
              tot

            nid ->
              eval_dim(Map.fetch!(plan.node_bytes, nid), dims_tuple)
          end

        if sz < 0, do: throw(:metal4_encode_unsupported)
        aligned_sz = align256(sz)

        if aligned_sz == 0 do
          {Map.put(smap, key, {0, 0}), active, peak}
        else
          live = Enum.filter(active, fn {_off, _end, end_i} -> end_i >= def_i end)
          off = find_free_gap(live, aligned_sz)
          new_end = off + aligned_sz
          new_active = Enum.sort_by([{off, new_end, last_i} | live], &elem(&1, 0))
          {Map.put(smap, key, {off, sz}), new_active, max(peak, new_end)}
        end
      end)
      |> then(fn {smap, _active, peak} -> {smap, u64!(peak)} end)

    ctx = %{
      plan: plan,
      dims: dims_tuple,
      scratch: scratch_map,
      fa_splits: fa_splits,
      arg_splits: arg_splits,
      staged_w4_ok?: staged_w4_ok?,
      prefill_nax_ok?: prefill_nax_ok?
    }

    cmds =
      plan.ops
      |> Enum.flat_map(&encode_op(&1, ctx))

    ncmd = length(cmds)

    any_nonempty_output? =
      Enum.any?(plan.output_bytes || [], fn bytes_expr -> eval_dim(bytes_expr, dims_tuple) > 0 end)

    if ncmd > @max_cmds or (ncmd == 0 and any_nonempty_output?) do
      throw(:metal4_encode_unsupported)
    end

    hdr_flags =
      if Enum.any?(plan.ops, &match?({:arg_reduce, _}, &1)), do: @plan_flag_flush, else: 0

    hdr =
      <<@plan_magic::unsigned-little-32, @plan_abi::unsigned-little-32,
        u32!(ncmd)::unsigned-little-32, u32!(hdr_flags)::unsigned-little-32,
        u64!(total_scratch)::unsigned-little-64>>

    {:ok, IO.iodata_to_binary([hdr | cmds]), total_scratch}
  end

  defp find_free_gap(sorted_live, needed) do
    find_free_gap(sorted_live, 0, needed)
  end

  defp find_free_gap([], cur, _needed), do: cur

  defp find_free_gap([{s, e, _} | rest], cur, needed) do
    if cur + needed <= s do
      cur
    else
      find_free_gap(rest, max(cur, e), needed)
    end
  end

  defp resolve_buf(nid, flags, %{plan: plan, dims: dims, scratch: scratch}) do
    {root, alias_off_expr} = resolve_alias_chain(nid, plan.aliases)
    alias_off = eval_dim(alias_off_expr, dims)
    len = eval_dim(Map.fetch!(plan.node_bytes, nid), dims)

    if len == 0 do
      null_arg()
    else
      cond do
        Map.has_key?(plan.input_slots, root) ->
          slot = Map.fetch!(plan.input_slots, root)
          make_arg(@space_in, flags, slot, alias_off, len)

        Map.has_key?(plan.output_primary, root) ->
          slot = Map.fetch!(plan.output_primary, root)
          make_arg(@space_out, flags, slot, alias_off, len)

        true ->
          {base_off, _cap} = Map.fetch!(scratch, root)
          make_arg(@space_scratch, flags, 0, base_off + alias_off, len)
      end
    end
  end

  defp null_arg, do: make_arg(@space_null, @arg_read, 0, 0, 0)

  defp arg_offset(<<_::binary-size(8), offset::unsigned-little-64, _::binary-size(8)>>),
    do: offset

  ## Individual Op Encoders

  defp encode_op({:rms_norm, s}, ctx) do
    rows = eval_dim(s.rows, ctx.dims)
    cols = eval_dim(s.cols, ctx.dims)

    if rows <= 0 or cols <= 0 do
      []
    else
      {kid, kid_inpl} =
        case s.type do
          {:bf, 16} -> {@k_rms_norm_bf16, @k_rms_norm_bf16_inplace}
          {:f, 16} -> {@k_rms_norm_f16, @k_rms_norm_f16_inplace}
          {:f, 32} -> {@k_rms_norm_f32, @k_rms_norm_f32_inplace}
        end

      args = [
        resolve_buf(s.in_id, @arg_read, ctx),
        if(s.gamma_id, do: resolve_buf(s.gamma_id, @arg_read, ctx), else: null_arg()),
        resolve_buf(s.out_id, @arg_rw, ctx)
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
          @flag_null_alias_a_on_inpl,
          {rows, 1, 1},
          {256, 1, 1},
          args,
          params
        )
      ]
    end
  end

  defp encode_op({:qmm, s}, ctx) do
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
      x_arg = resolve_buf(s.x_id, @arg_read, ctx)
      res_arg = if(has_res?, do: resolve_buf(s.res_id, @arg_read, ctx), else: null_arg())
      out_arg = resolve_buf(s.out_id, if(has_res?, do: @arg_rw, else: @arg_write), ctx)

      x_aligned8? = rem(arg_offset(x_arg), 8) == 0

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
          x_aligned8?,
          staged_aligned8?,
          ctx.staged_w4_ok?
        )

      if m > 8 do
        _ = i32_nonneg!(m)
        _ = i32_nonneg!(n)
        _ = i32_nonneg!(k)
      end

      args = [
        x_arg,
        resolve_buf(s.w_id, @arg_read, ctx),
        resolve_buf(s.s_id, @arg_read, ctx),
        if(s.b_id, do: resolve_buf(s.b_id, @arg_read, ctx), else: null_arg()),
        res_arg,
        out_arg
      ]

      params =
        <<u32!(m)::unsigned-little-32, u32!(n)::unsigned-little-32, u32!(k)::unsigned-little-32,
          u32!(s.group_size)::unsigned-little-32, bool_u32(s.has_bias?)::unsigned-little-32,
          bool_u32(has_res?)::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32>>

      if has_res? do
        [
          pack_cmd(
            kid,
            kid_inpl,
            4,
            5,
            @flag_null_alias_a_on_inpl,
            grid,
            tg,
            args,
            params
          )
        ]
      else
        [pack_cmd(kid, @no_inplace, @no_alias, @no_alias, 0, grid, tg, args, params)]
      end
    end
  end

  defp encode_op({:quant_dequant, s}, ctx) do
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
          {:bf, 16} -> @k_quant_dequant_bf16
          {:f, 16} -> @k_quant_dequant_f16
          {:f, 32} -> @k_quant_dequant_f32
        end

      total_chunks = u32!(rows * div(k, 16))
      gx = ceil_div(total_chunks, 256)

      args = [
        resolve_buf(s.w_id, @arg_read, ctx),
        resolve_buf(s.s_id, @arg_read, ctx),
        if(s.b_id, do: resolve_buf(s.b_id, @arg_read, ctx), else: null_arg()),
        resolve_buf(s.out_id, @arg_write, ctx)
      ]

      params =
        <<u32!(rows)::unsigned-little-32, u32!(k)::unsigned-little-32,
          u32!(s.bits)::unsigned-little-32, u32!(s.group_size)::unsigned-little-32,
          bool_u32(s.has_bias?)::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32,
          0::unsigned-little-32>>

      [pack_cmd(kid, @no_inplace, @no_alias, @no_alias, 0, {gx, 1, 1}, {256, 1, 1}, args, params)]
    end
  end

  defp encode_op({:gemm, s}, ctx) do
    m = eval_dim(s.m, ctx.dims)
    n = eval_dim(s.n, ctx.dims)
    k = eval_dim(s.k, ctx.dims)
    batch = eval_dim(s.batch, ctx.dims)

    if m <= 0 or n <= 0 or batch <= 0 do
      []
    else
      _ = i32_nonneg!(m)
      _ = i32_nonneg!(n)
      _ = i32_nonneg!(k)
      {kid, kid_inpl, bm, bn} = select_gemm_kernel(s.type, s.trans_b?)
      has_res? = s.res_id != nil
      gx = ceil_div(n, bn)
      gy = ceil_div(m, bm)

      args = [
        resolve_buf(s.a_id, @arg_read, ctx),
        resolve_buf(s.b_id, @arg_read, ctx),
        if(has_res?, do: resolve_buf(s.res_id, @arg_read, ctx), else: null_arg()),
        resolve_buf(s.out_id, if(has_res?, do: @arg_rw, else: @arg_write), ctx)
      ]

      params =
        <<u32!(m)::unsigned-little-32, u32!(n)::unsigned-little-32, u32!(k)::unsigned-little-32,
          bool_u32(has_res?)::unsigned-little-32, u32!(batch)::unsigned-little-32,
          u32!(m * k)::unsigned-little-32, u32!(k * n)::unsigned-little-32,
          u32!(m * n)::unsigned-little-32>>

      if has_res? do
        [
          pack_cmd(
            kid,
            kid_inpl,
            2,
            3,
            @flag_null_alias_a_on_inpl,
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
            @no_inplace,
            @no_alias,
            @no_alias,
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

  defp encode_op({:qkv_post, s}, ctx) do
    q_rows = eval_dim(s.q_rows, ctx.dims)
    kv_size = eval_dim(s.kv_size, ctx.dims)
    kv_rows = if kv_size > 0, do: eval_dim(s.k_rows, ctx.dims), else: 0
    total_rows = q_rows + 2 * kv_rows
    kv_bytes = eval_dim(s.kv_bytes, ctx.dims)

    copy_cmds =
      if kv_bytes > 0 do
        [
          encode_copy_cmd(
            resolve_buf(s.k_target, @arg_read, ctx),
            resolve_buf(s.k_out, @arg_write, ctx),
            kv_bytes
          ),
          encode_copy_cmd(
            resolve_buf(s.v_target, @arg_read, ctx),
            resolve_buf(s.v_out, @arg_write, ctx),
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
          {:bf, 16} -> @k_qkv_post_bf16
          {:f, 16} -> @k_qkv_post_f16
          {:f, 32} -> @k_qkv_post_f32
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
        resolve_buf(s.q_input, @arg_read, ctx),
        resolve_buf(s.k_input, @arg_read, ctx),
        resolve_buf(s.v_input, @arg_read, ctx),
        resolve_buf(s.cos, @arg_read, ctx),
        resolve_buf(s.sin, @arg_read, ctx),
        resolve_buf(s.q_out, @arg_write, ctx),
        resolve_buf(s.k_out, @arg_write, ctx),
        resolve_buf(s.v_out, @arg_write, ctx),
        if(s.q_norm_gamma, do: resolve_buf(s.q_norm_gamma, @arg_read, ctx), else: null_arg()),
        if(s.k_norm_gamma, do: resolve_buf(s.k_norm_gamma, @arg_read, ctx), else: null_arg()),
        if(s.k_slice_out, do: resolve_buf(s.k_slice_out, @arg_write, ctx), else: null_arg()),
        if(s.v_slice_out, do: resolve_buf(s.v_slice_out, @arg_write, ctx), else: null_arg()),
        if(dyn_id, do: resolve_buf(dyn_id, @arg_read, ctx), else: null_arg())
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
        pack_cmd(kid, @no_inplace, @no_alias, @no_alias, 0, {gx, 1, 1}, {128, 1, 1}, args, params)

      copy_cmds ++ [qkv_cmd]
    end
  end

  defp encode_op({:flash_attention, s}, ctx) do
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

  defp encode_op({:split_swiglu, s}, ctx) do
    rows = eval_dim(s.rows, ctx.dims)
    src_last = eval_dim(s.src_last, ctx.dims)
    dst_last = eval_dim(s.dst_last, ctx.dims)

    if rows <= 0 or dst_last <= 0 do
      []
    else
      kid =
        case s.type do
          {:bf, 16} -> @k_split_swiglu_bf16
          {:f, 16} -> @k_split_swiglu_f16
          {:f, 32} -> @k_split_swiglu_f32
        end

      gate_off = eval_dim(s.gate_off, ctx.dims)
      up_off = eval_dim(s.up_off, ctx.dims)

      if gate_off < 0 or up_off < 0 or gate_off + dst_last > src_last or
           up_off + dst_last > src_last do
        throw(:metal4_encode_unsupported)
      end

      src_arg = resolve_buf(s.src_id, @arg_read, ctx)
      out_arg = resolve_buf(s.out_id, @arg_write, ctx)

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
          @no_inplace,
          @no_alias,
          @no_alias,
          0,
          {gx, gy, 1},
          {256, 1, 1},
          args,
          params
        )
      ]
    end
  end

  defp encode_op({:gather_1d, s}, ctx) do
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
          [null_arg(), null_arg(), resolve_buf(s.out_id, @arg_write, ctx)]
        else
          [
            resolve_buf(s.table_id, @arg_read, ctx),
            resolve_buf(s.indices_id, @arg_read, ctx),
            resolve_buf(s.out_id, @arg_write, ctx)
          ]
        end

      params =
        <<u32!(n_idx)::unsigned-little-32, u32!(rb)::unsigned-little-32,
          u32!(trows)::unsigned-little-32, bool_u32(s.idx_is_s32?)::unsigned-little-32>>

      [
        pack_cmd(
          @k_gather_1d,
          @no_inplace,
          @no_alias,
          @no_alias,
          0,
          {n_idx, 1, 1},
          {256, 1, 1},
          args,
          params
        )
      ]
    end
  end

  defp encode_op({:slice_nd, s}, ctx) do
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
        resolve_buf(s.src_id, @arg_read, ctx),
        resolve_buf(s.out_id, @arg_write, ctx)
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
          @k_slice_nd,
          @no_inplace,
          @no_alias,
          @no_alias,
          0,
          {gx, 1, 1},
          {256, 1, 1},
          args,
          params
        )
      ]
    end
  end

  defp encode_op({:put_slice_nd, s}, ctx) do
    out_bytes = eval_dim(s.out_bytes, ctx.dims)
    sl_elems = eval_dim(s.slice_elems, ctx.dims)

    copy_cmds =
      if out_bytes > 0 do
        [
          encode_copy_cmd(
            resolve_buf(s.target_id, @arg_read, ctx),
            resolve_buf(s.out_id, @arg_write, ctx),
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
        resolve_buf(s.out_id, @arg_write, ctx),
        resolve_buf(s.slice_id, @arg_read, ctx),
        if(s.dyn_id, do: resolve_buf(s.dyn_id, @arg_read, ctx), else: null_arg())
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
          @k_put_slice_nd,
          @no_inplace,
          @no_alias,
          @no_alias,
          0,
          {gx, 1, 1},
          {256, 1, 1},
          args,
          params
        )

      copy_cmds ++ [put_cmd]
    end
  end

  defp encode_op({:arg_reduce, s}, ctx) do
    outer = eval_dim(s.outer_size, ctx.dims)
    red = eval_dim(s.red_size, ctx.dims)

    cond do
      outer <= 0 ->
        []

      red <= 0 or (s.out_dtype == 1 and red > @max_i32) ->
        throw(:metal4_encode_unsupported)

      true ->
        {splits, pv_len, pv_stride, pi_len, _tot} = Map.fetch!(ctx.arg_splits, s.id)

        if splits > 1 do
          {tmp_base, _} = Map.fetch!(ctx.scratch, {:arg_tmp, s.id})
          pv_w = make_arg(@space_scratch, @arg_write, 0, tmp_base, pv_len)
          pi_w = make_arg(@space_scratch, @arg_write, 0, tmp_base + pv_stride, pi_len)
          pv_r = make_arg(@space_scratch, @arg_read, 0, tmp_base, pv_len)
          pi_r = make_arg(@space_scratch, @arg_read, 0, tmp_base + pv_stride, pi_len)

          params =
            <<u32!(outer)::unsigned-little-32, u32!(red)::unsigned-little-32,
              u32!(s.in_dtype)::unsigned-little-32, u32!(s.out_dtype)::unsigned-little-32,
              bool_u32(s.is_min?)::unsigned-little-32, bool_u32(s.tie_high?)::unsigned-little-32,
              u32!(splits)::unsigned-little-32, 0::unsigned-little-32>>

          [
            pack_cmd(
              @k_arg_reduce_part,
              @no_inplace,
              @no_alias,
              @no_alias,
              0,
              {splits, outer, 1},
              {256, 1, 1},
              [resolve_buf(s.in_id, @arg_read, ctx), pv_w, pi_w],
              params
            ),
            pack_cmd(
              @k_arg_reduce_final,
              @no_inplace,
              @no_alias,
              @no_alias,
              0,
              {outer, 1, 1},
              {64, 1, 1},
              [pv_r, pi_r, resolve_buf(s.out_id, @arg_write, ctx)],
              params
            )
          ]
        else
          args = [
            resolve_buf(s.in_id, @arg_read, ctx),
            resolve_buf(s.out_id, @arg_write, ctx)
          ]

          params =
            <<u32!(outer)::unsigned-little-32, u32!(red)::unsigned-little-32,
              u32!(s.in_dtype)::unsigned-little-32, u32!(s.out_dtype)::unsigned-little-32,
              bool_u32(s.is_min?)::unsigned-little-32, bool_u32(s.tie_high?)::unsigned-little-32,
              0::unsigned-little-32, 0::unsigned-little-32>>

          [
            pack_cmd(
              @k_arg_reduce,
              @no_inplace,
              @no_alias,
              @no_alias,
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

  defp encode_op({:copy_node, src_id, dst_id, bytes_expr}, ctx) do
    nb = eval_dim(bytes_expr, ctx.dims)

    if nb <= 0 do
      []
    else
      [
        encode_copy_cmd(
          resolve_buf(src_id, @arg_read, ctx),
          resolve_buf(dst_id, @arg_write, ctx),
          nb
        )
      ]
    end
  end

  defp encode_op({:copy_to_out, src_id, out_slot, bytes_expr}, ctx) do
    nb = eval_dim(bytes_expr, ctx.dims)

    if nb <= 0 do
      []
    else
      [
        encode_copy_cmd(
          resolve_buf(src_id, @arg_read, ctx),
          make_arg(@space_out, @arg_write, out_slot, 0, nb),
          nb
        )
      ]
    end
  end

  defp encode_op({:copy_out_to_out, src_slot, dst_slot, bytes_expr}, ctx) do
    nb = eval_dim(bytes_expr, ctx.dims)

    if nb <= 0 do
      []
    else
      [
        encode_copy_cmd(
          make_arg(@space_out, @arg_read, src_slot, 0, nb),
          make_arg(@space_out, @arg_write, dst_slot, 0, nb),
          nb
        )
      ]
    end
  end

  defp encode_op({:iota_s64, s}, ctx) do
    tot = eval_dim(s.total_elems, ctx.dims)

    if tot <= 0 do
      []
    else
      args = [resolve_buf(s.out_id, @arg_write, ctx)]

      params =
        <<u32!(tot)::unsigned-little-32, u32!(eval_dim(s.axis_len, ctx.dims))::unsigned-little-32,
          u32!(eval_dim(s.inner_stride, ctx.dims))::unsigned-little-32, 0::unsigned-little-32>>

      gx = ceil_div(tot, 256)

      [
        pack_cmd(
          @k_iota_s64,
          @no_inplace,
          @no_alias,
          @no_alias,
          0,
          {gx, 1, 1},
          {256, 1, 1},
          args,
          params
        )
      ]
    end
  end

  defp encode_op({:iota_le_mask, s}, ctx) do
    tot = eval_dim(s.total_elems, ctx.dims)

    if tot <= 0 do
      []
    else
      args = [
        resolve_buf(s.pos_id, @arg_read, ctx),
        resolve_buf(s.out_id, @arg_write, ctx)
      ]

      params =
        <<u32!(tot)::unsigned-little-32, u32!(eval_dim(s.axis_len, ctx.dims))::unsigned-little-32,
          u32!(eval_dim(s.inner_stride, ctx.dims))::unsigned-little-32,
          u32!(s.cmp_op)::unsigned-little-32, bool_u32(s.pos_is_s32?)::unsigned-little-32,
          0::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32>>

      gx = ceil_div(tot, 256)

      [
        pack_cmd(
          @k_iota_le_mask_u8,
          @no_inplace,
          @no_alias,
          @no_alias,
          0,
          {gx, 1, 1},
          {256, 1, 1},
          args,
          params
        )
      ]
    end
  end

  defp encode_op({:cast, s}, ctx) do
    tot = eval_dim(s.total_elems, ctx.dims)

    if tot <= 0 do
      []
    else
      args = [
        resolve_buf(s.in_id, @arg_read, ctx),
        resolve_buf(s.out_id, @arg_write, ctx)
      ]

      params =
        <<u32!(tot)::unsigned-little-32, u32!(s.src_code)::unsigned-little-32,
          u32!(s.dst_code)::unsigned-little-32, 0::unsigned-little-32>>

      gx = ceil_div(tot, 256)

      [
        pack_cmd(
          @k_cast,
          @no_inplace,
          @no_alias,
          @no_alias,
          0,
          {gx, 1, 1},
          {256, 1, 1},
          args,
          params
        )
      ]
    end
  end

  defp encode_op({:elem_binary, s}, ctx) do
    tot = eval_dim(s.total_elems, ctx.dims)

    if tot <= 0 do
      []
    else
      {kid, kid_inpl} =
        case s.type do
          {:bf, 16} -> {@k_elem_binary_bf16, @k_elem_binary_bf16_inplace}
          {:f, 16} -> {@k_elem_binary_f16, @k_elem_binary_f16_inplace}
          {:f, 32} -> {@k_elem_binary_f32, @k_elem_binary_f32_inplace}
        end

      const? = s.const_b_bits != nil

      args = [
        resolve_buf(s.a_id, @arg_read, ctx),
        if(s.b_id, do: resolve_buf(s.b_id, @arg_read, ctx), else: null_arg()),
        resolve_buf(s.out_id, if(s.a_is_scalar?, do: @arg_write, else: @arg_rw), ctx)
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
            @no_inplace,
            @no_alias,
            @no_alias,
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
            @flag_null_alias_a_on_inpl,
            {gx, 1, 1},
            {256, 1, 1},
            args,
            params
          )
        ]
      end
    end
  end

  defp encode_op({:elem_unary, s}, ctx) do
    tot = eval_dim(s.total_elems, ctx.dims)

    if tot <= 0 do
      []
    else
      {kid, kid_inpl} =
        case s.type do
          {:bf, 16} -> {@k_elem_unary_bf16, @k_elem_unary_bf16_inplace}
          {:f, 16} -> {@k_elem_unary_f16, @k_elem_unary_f16_inplace}
          {:f, 32} -> {@k_elem_unary_f32, @k_elem_unary_f32_inplace}
        end

      args = [
        resolve_buf(s.in_id, @arg_read, ctx),
        resolve_buf(s.out_id, @arg_rw, ctx)
      ]

      params =
        <<u32!(tot)::unsigned-little-32, u32!(s.op)::unsigned-little-32, 0::unsigned-little-32,
          0::unsigned-little-32>>

      gx = ceil_div(tot, 256)

      [
        pack_cmd(
          kid,
          kid_inpl,
          0,
          1,
          @flag_null_alias_a_on_inpl,
          {gx, 1, 1},
          {256, 1, 1},
          args,
          params
        )
      ]
    end
  end

  ## FlashAttention Encoders

  defp choose_fd_splits(_s, s_kv) do
    if s_kv < 128 do
      1
    else
      min(8, max(2, div(s_kv, 64)))
    end
  end

  defp encode_flash_decode(s, b, s_q, s_kv, splits, po_len, po_stride, pml_len, ctx) do
    {k_split, k_comb} =
      case s.type do
        {:bf, 16} -> {@k_flash_decode_split_bf16, @k_flash_decode_combine_bf16}
        {:f, 16} -> {@k_flash_decode_split_f16, @k_flash_decode_combine_f16}
        {:f, 32} -> {@k_flash_decode_split_f32, @k_flash_decode_combine_f32}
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
        resolve_buf(s.q_id, @arg_read, ctx),
        resolve_buf(s.k_id, @arg_read, ctx),
        resolve_buf(s.v_id, @arg_read, ctx),
        if(s.mask_id, do: resolve_buf(s.mask_id, @arg_read, ctx), else: null_arg()),
        null_arg(),
        null_arg(),
        resolve_buf(s.out_id, @arg_write, ctx)
      ]

      [
        pack_cmd(
          k_split,
          @no_inplace,
          @no_alias,
          @no_alias,
          0,
          {gx, 1, 1},
          {128, 1, 1},
          args,
          params
        )
      ]
    else
      {tmp_base, _} = Map.fetch!(ctx.scratch, {:fd_tmp, s.id})
      part_o_w = make_arg(@space_scratch, @arg_write, 0, tmp_base, po_len)
      part_ml_w = make_arg(@space_scratch, @arg_write, 0, tmp_base + po_stride, pml_len)
      part_o_r = make_arg(@space_scratch, @arg_read, 0, tmp_base, po_len)
      part_ml_r = make_arg(@space_scratch, @arg_read, 0, tmp_base + po_stride, pml_len)

      split_args = [
        resolve_buf(s.q_id, @arg_read, ctx),
        resolve_buf(s.k_id, @arg_read, ctx),
        resolve_buf(s.v_id, @arg_read, ctx),
        if(s.mask_id, do: resolve_buf(s.mask_id, @arg_read, ctx), else: null_arg()),
        part_o_w,
        part_ml_w,
        null_arg()
      ]

      out_arg = resolve_buf(s.out_id, @arg_write, ctx)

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
          @no_inplace,
          @no_alias,
          @no_alias,
          0,
          {gx, splits, 1},
          {128, 1, 1},
          split_args,
          params
        ),
        pack_cmd(
          k_comb,
          @no_inplace,
          @no_alias,
          @no_alias,
          0,
          {total_rows, 1, 1},
          comb_tg,
          comb_args,
          params
        )
      ]
    end
  end

  defp encode_flash_prefill(s, b, s_q, s_kv, ctx) do
    {kid, bm, tpb} =
      case {s.type, s.d} do
        {{:bf, 16}, 64} -> {@k_flash_prefill_d64_bf16, 64, 128}
        {{:bf, 16}, 128} -> {@k_flash_prefill_d128_bf16, 64, 128}
        {{:f, 16}, 64} -> {@k_flash_prefill_d64_f16, 64, 128}
        {{:f, 16}, 128} -> {@k_flash_prefill_d128_f16, 64, 128}
        {{:f, 32}, 64} -> {@k_flash_prefill_d64_f32, 64, 128}
        {{:f, 32}, 128} -> {@k_flash_prefill_d128_f32, 64, 128}
      end

    flags =
      bit(s.bshd?, 0) |||
        bit(s.causal?, 1) |||
        bit(s.has_mask?, 2) |||
        bit(s.mask_batched?, 3)

    args = [
      resolve_buf(s.q_id, @arg_read, ctx),
      resolve_buf(s.k_id, @arg_read, ctx),
      resolve_buf(s.v_id, @arg_read, ctx),
      if(s.mask_id, do: resolve_buf(s.mask_id, @arg_read, ctx), else: null_arg()),
      resolve_buf(s.out_id, @arg_write, ctx)
    ]

    params =
      <<u32!(b)::unsigned-little-32, u32!(s.h_q)::unsigned-little-32,
        u32!(s.h_kv)::unsigned-little-32, u32!(s_q)::unsigned-little-32,
        u32!(s_kv)::unsigned-little-32, f32_bits(s.scale)::unsigned-little-32,
        u32!(flags)::unsigned-little-32, 0::unsigned-little-32>>

    gx = ceil_div(s_q, bm)
    gy = u32!(b * s.h_q)
    [pack_cmd(kid, @no_inplace, @no_alias, @no_alias, 0, {gx, gy, 1}, {tpb, 1, 1}, args, params)]
  end

  ## Kernel Selectors

  defp select_qmm_kernel(
         type,
         bits,
         m,
         n,
         k,
         group_size,
         has_bias?,
         x_aligned8?,
         staged_aligned8?,
         staged_w4_ok?
       ) do
    cond do
      m == 1 and bits == 4 and type in [{:bf, 16}, {:f, 16}] and group_size == 64 and k > 0 and
        rem(k, 64) == 0 and x_aligned8? ->
        {kid, inpl} =
          case type do
            {:bf, 16} -> {@k_qmm_w4_gemv_g64_bf16, @k_qmm_w4_gemv_g64_bf16_inplace}
            {:f, 16} -> {@k_qmm_w4_gemv_g64_f16, @k_qmm_w4_gemv_g64_f16_inplace}
          end

        {kid, inpl, {ceil_div(n, 2), 1, 1}, {64, 1, 1}}

      m <= 8 ->
        {kid, inpl} =
          case {bits, type} do
            {4, {:bf, 16}} -> {@k_qmm_w4_gemv_bf16, @k_qmm_w4_gemv_bf16_inplace}
            {4, {:f, 16}} -> {@k_qmm_w4_gemv_f16, @k_qmm_w4_gemv_f16_inplace}
            {4, {:f, 32}} -> {@k_qmm_w4_gemv_f32, @k_qmm_w4_gemv_f32_inplace}
            {8, {:bf, 16}} -> {@k_qmm_w8_gemv_bf16, @k_qmm_w8_gemv_bf16_inplace}
            {8, {:f, 16}} -> {@k_qmm_w8_gemv_f16, @k_qmm_w8_gemv_f16_inplace}
            {8, {:f, 32}} -> {@k_qmm_w8_gemv_f32, @k_qmm_w8_gemv_f32_inplace}
          end

        rows_per_tg =
          cond do
            m == 1 and bits == 4 -> 4
            m == 1 -> 8
            true -> 4
          end

        {kid, inpl, {ceil_div(n, rows_per_tg), 1, 1}, {128, 1, 1}}

      staged_w4_ok? and bits == 4 and type in [{:bf, 16}, {:f, 16}] and group_size == 64 and
        has_bias? and k > 0 and staged_aligned8? and n >= 64 and rem(n, 64) == 0 and
          rem(k, 64) == 0 ->
        {kid, inpl} =
          case type do
            {:bf, 16} -> {@k_qmm_w4_nax_staged64_bf16, @k_qmm_w4_nax_staged64_bf16_inplace}
            {:f, 16} -> {@k_qmm_w4_nax_staged64_f16, @k_qmm_w4_nax_staged64_f16_inplace}
          end

        {kid, inpl, {div(n, 64), ceil_div(m, 64), 1}, {32, 4, 1}}

      true ->
        {kid, inpl, bm, bn} =
          case {bits, type} do
            {4, {:bf, 16}} when m <= 64 ->
              {@k_qmm_w4_nax_32x64_bf16, @k_qmm_w4_nax_32x64_bf16_inplace, 32, 64}

            {4, {:bf, 16}} when m >= 256 ->
              {@k_qmm_w4_nax_128x64_bf16, @k_qmm_w4_nax_128x64_bf16_inplace, 128, 64}

            {4, {:bf, 16}} ->
              {@k_qmm_w4_nax_64x64_bf16, @k_qmm_w4_nax_64x64_bf16_inplace, 64, 64}

            {4, {:f, 16}} when m <= 64 ->
              {@k_qmm_w4_nax_32x64_f16, @k_qmm_w4_nax_32x64_f16_inplace, 32, 64}

            {4, {:f, 16}} when m >= 256 ->
              {@k_qmm_w4_nax_128x64_f16, @k_qmm_w4_nax_128x64_f16_inplace, 128, 64}

            {4, {:f, 16}} ->
              {@k_qmm_w4_nax_64x64_f16, @k_qmm_w4_nax_64x64_f16_inplace, 64, 64}

            {8, {:bf, 16}} ->
              {@k_qmm_w8_nax_64x64_bf16, @k_qmm_w8_nax_64x64_bf16_inplace, 64, 64}

            {8, {:f, 16}} ->
              {@k_qmm_w8_nax_64x64_f16, @k_qmm_w8_nax_64x64_f16_inplace, 64, 64}

            {4, {:f, 32}} ->
              {@k_qmm_w4_nax_32x64_f32, @k_qmm_w4_nax_32x64_f32_inplace, 32, 64}

            {8, {:f, 32}} ->
              {@k_qmm_w8_nax_32x64_f32, @k_qmm_w8_nax_32x64_f32_inplace, 32, 64}
          end

        {kid, inpl, {ceil_div(n, bn), ceil_div(m, bm), 1}, {128, 1, 1}}
    end
  end

  defp select_gemm_kernel({:bf, 16}, true), do: {@k_gemm_nt_bf16, @k_gemm_nt_bf16_inplace, 64, 64}

  defp select_gemm_kernel({:bf, 16}, false),
    do: {@k_gemm_nn_bf16, @k_gemm_nn_bf16_inplace, 64, 64}

  defp select_gemm_kernel({:f, 16}, true), do: {@k_gemm_nt_f16, @k_gemm_nt_f16_inplace, 64, 64}
  defp select_gemm_kernel({:f, 16}, false), do: {@k_gemm_nn_f16, @k_gemm_nn_f16_inplace, 64, 64}
  defp select_gemm_kernel({:f, 32}, true), do: {@k_gemm_nt_f32, @k_gemm_nt_f32_inplace, 32, 32}
  defp select_gemm_kernel({:f, 32}, false), do: {@k_gemm_nn_f32, @k_gemm_nn_f32_inplace, 32, 32}

  defp encode_copy_cmd(src_arg, dst_arg, nbytes) do
    items =
      cond do
        rem(nbytes, 16) == 0 -> div(nbytes, 16)
        rem(nbytes, 4) == 0 -> div(nbytes, 4)
        true -> nbytes
      end

    gx = min(ceil_div(items, 256), 65_535)
    params = <<nbytes::unsigned-little-64>>

    pack_cmd(
      @k_copy_bytes,
      @no_inplace,
      0,
      1,
      @flag_skip_if_same_buf,
      {gx, 1, 1},
      {256, 1, 1},
      [src_arg, dst_arg],
      params
    )
  end

  ## Binary POD Packing Helpers

  defp make_arg(space, flags, slot, offset, length) do
    <<space::unsigned-8, flags::unsigned-8, u16!(slot)::unsigned-little-16, 0::unsigned-little-32,
      u64!(offset)::unsigned-little-64, u64!(length)::unsigned-little-64>>
  end

  defp pack_cmd(
         kernel_id,
         kernel_inplace,
         alias_a,
         alias_b,
         cmd_flags,
         {gx, gy, gz},
         {tx, ty, tz},
         args,
         params
       ) do
    nargs = length(args)
    plen = byte_size(params)

    if nargs > @max_args or plen > @max_params do
      throw(:metal4_encode_unsupported)
    end

    gx = grid_dim!(gx)
    gy = grid_dim!(gy)
    gz = grid_dim!(gz)
    {tx, ty, tz} = tg_dims!({tx, ty, tz})
    _ = u32!(gx * tx)
    _ = u32!(gy * ty)
    _ = u32!(gz * tz)

    args_pad = :binary.copy(@zero_arg, @max_args - nargs)
    params_pad = :binary.copy(<<0>>, @max_params - plen)

    [
      <<kernel_id::unsigned-little-16, kernel_inplace::unsigned-little-16, nargs::unsigned-8,
        plen::unsigned-8, alias_a::unsigned-8, alias_b::unsigned-8,
        u32!(cmd_flags)::unsigned-little-32, 0::unsigned-little-32, gx::unsigned-little-32,
        gy::unsigned-little-32, gz::unsigned-little-32, tx::unsigned-little-32,
        ty::unsigned-little-32, tz::unsigned-little-32>>,
      args,
      args_pad,
      params,
      params_pad
    ]
  end

  defp pack_u32_array!(list, fixed_len) do
    padded = list ++ List.duplicate(0, max(0, fixed_len - length(list)))
    for v <- Enum.take(padded, fixed_len), into: <<>>, do: <<u32!(v)::unsigned-little-32>>
  end

  defp u16!(v) when is_integer(v) and v >= 0 and v <= @max_u16, do: v
  defp u16!(_), do: throw(:metal4_encode_unsupported)

  defp u32!(v) when is_integer(v) and v >= 0 and v <= @max_u32, do: v
  defp u32!(_), do: throw(:metal4_encode_unsupported)

  defp i32_nonneg!(v) when is_integer(v) and v >= 0 and v <= @max_i32, do: v
  defp i32_nonneg!(_), do: throw(:metal4_encode_unsupported)

  defp u64!(v) when is_integer(v) and v >= 0 and v <= @max_u64, do: v
  defp u64!(_), do: throw(:metal4_encode_unsupported)

  defp grid_dim!(v) when is_integer(v) and v >= 1 and v <= @max_u32, do: v
  defp grid_dim!(_), do: throw(:metal4_encode_unsupported)

  defp tg_dims!({tx, ty, tz})
       when is_integer(tx) and is_integer(ty) and is_integer(tz) and tx >= 1 and ty >= 1 and
              tz >= 1 and tx <= 1024 and ty <= 1024 and tz <= 1024 and tx * ty * tz <= 1024 do
    {tx, ty, tz}
  end

  defp tg_dims!(_), do: throw(:metal4_encode_unsupported)

  defp row_major_strides_int(dims) do
    {strides, _} =
      dims
      |> Enum.reverse()
      |> Enum.map_reduce(1, fn d, acc -> {acc, acc * max(d, 1)} end)

    Enum.reverse(strides)
  end

  defp node_byte_size_expr(%{shape: shape, type: type}) do
    SymDim.mul(Types.shape_size(shape), elem_bytes(type))
  end

  defp elem_bytes({_tag, bits}) when is_integer(bits) and rem(bits, 8) == 0, do: div(bits, 8)
  defp elem_bytes(_), do: 0

  defp cast_type_code({:bf, 16}), do: 0
  defp cast_type_code({:f, 16}), do: 1
  defp cast_type_code({:f, 32}), do: 2
  defp cast_type_code({:s, 32}), do: 3
  defp cast_type_code({:s, 64}), do: 4
  defp cast_type_code({:u, 8}), do: 5
  defp cast_type_code({:u, 32}), do: 6
  defp cast_type_code(_), do: nil

  defp arg_reduce_in_code({:bf, 16}), do: 0
  defp arg_reduce_in_code({:f, 16}), do: 1
  defp arg_reduce_in_code({:f, 32}), do: 2
  defp arg_reduce_in_code({:s, 32}), do: 3
  defp arg_reduce_in_code({:s, 64}), do: 4
  defp arg_reduce_in_code(_), do: nil

  defp arg_reduce_out_code({:s, 64}), do: 0
  defp arg_reduce_out_code({:s, 32}), do: 1
  defp arg_reduce_out_code(_), do: nil

  defp binary_op_code(:add), do: 0
  defp binary_op_code(:subtract), do: 1
  defp binary_op_code(:multiply), do: 2
  defp binary_op_code(:divide), do: 3
  defp binary_op_code(:max), do: 4
  defp binary_op_code(:min), do: 5

  defp unary_op_code(:negate), do: 1
  defp unary_op_code(:sigmoid), do: 3
  defp unary_op_code(:exp), do: 4
  defp unary_op_code(:rsqrt), do: 5
  defp unary_op_code(:abs), do: 8
  defp unary_op_code(:sqrt), do: 9

  defp eval_dim(v, _dims) when is_integer(v), do: v
  defp eval_dim(expr, dims), do: SymDim.eval(expr, dims)

  defp align256(0), do: 0
  defp align256(n), do: n + 255 &&& bnot(255)

  defp ceil_div(a, b) when a > 0, do: div(a + b - 1, b)
  defp ceil_div(_, _), do: 1

  defp bool_u32(true), do: 1
  defp bool_u32(false), do: 0

  defp bit(true, shift), do: 1 <<< shift
  defp bit(false, _shift), do: 0

  @f32_max 3.4028234663852886e38
  @f16_max 65504.0

  defp f32_bits(val) when is_number(val) do
    f =
      try do
        val * 1.0
      rescue
        ArithmeticError -> throw(:metal4_encode_unsupported)
      end

    if abs(f) > @f32_max do
      throw(:metal4_encode_unsupported)
    end

    <<bits::unsigned-little-32>> = <<f::float-little-32>>
    bits
  end

  defp f32_bits(_), do: throw(:metal4_encode_unsupported)

  defp quantize_const_f32_bits(val, {:bf, 16}) when is_integer(val), do: bf16_bits_from_int(val)
  defp quantize_const_f32_bits(val, {:bf, 16}) when is_float(val), do: bf16_bits_from_float(val)

  defp quantize_const_f32_bits(val, dtype) when is_number(val) do
    f =
      try do
        val * 1.0
      rescue
        ArithmeticError -> :overflow
      end

    cond do
      f == :overflow or abs(f) > @f32_max ->
        :unsupported

      dtype == {:f, 32} ->
        <<bits::unsigned-little-32>> = <<f::float-little-32>>
        {:ok, bits}

      dtype == {:f, 16} ->
        if abs(f) > @f16_max do
          :unsupported
        else
          <<h::float-little-16>> = <<f::float-little-16>>
          <<bits::unsigned-little-32>> = <<h::float-little-32>>
          {:ok, bits}
        end

      true ->
        :unsupported
    end
  end

  defp bf16_bits_from_int(0), do: {:ok, 0}

  defp bf16_bits_from_int(val) when is_integer(val) do
    sign = if val < 0, do: 1, else: 0
    mag = abs(val)
    e = int_msb_index(mag)

    {bf_exp, bf_frac} =
      if e <= 7 do
        sig8 = mag <<< (7 - e)
        {e + 127, sig8 &&& 0x7F}
      else
        shift = e - 7
        top8 = mag >>> shift
        rem_bits = mag &&& (1 <<< shift) - 1
        half = 1 <<< (shift - 1)
        inc = if rem_bits > half or (rem_bits == half and (top8 &&& 1) == 1), do: 1, else: 0
        rounded8 = top8 + inc

        if rounded8 == 256 do
          {e + 128, 0}
        else
          {e + 127, rounded8 &&& 0x7F}
        end
      end

    if bf_exp >= 255 do
      :unsupported
    else
      {:ok, (sign <<< 15 ||| bf_exp <<< 7 ||| bf_frac) <<< 16}
    end
  end

  defp bf16_bits_from_float(f) when is_float(f) do
    <<sign::1, exp64::11, frac64::52>> = <<f::float-big-64>>

    cond do
      exp64 == 2047 ->
        :unsupported

      exp64 == 0 ->
        {:ok, sign <<< 31}

      true ->
        e = exp64 - 1023
        sig53 = 1 <<< 52 ||| frac64

        cond do
          e < -134 ->
            {:ok, sign <<< 31}

          e < -126 ->
            shift = 45 + (-126 - e)
            top = sig53 >>> shift
            rem_bits = sig53 &&& (1 <<< shift) - 1
            half = 1 <<< (shift - 1)
            inc = if rem_bits > half or (rem_bits == half and (top &&& 1) == 1), do: 1, else: 0
            rounded = top + inc
            bf_exp = rounded >>> 7
            bf_frac = rounded &&& 0x7F
            {:ok, (sign <<< 15 ||| bf_exp <<< 7 ||| bf_frac) <<< 16}

          true ->
            top8 = sig53 >>> 45
            rem45 = sig53 &&& (1 <<< 45) - 1
            half45 = 1 <<< 44
            inc = if rem45 > half45 or (rem45 == half45 and (top8 &&& 1) == 1), do: 1, else: 0
            rounded8 = top8 + inc

            {bf_exp, bf_frac} =
              if rounded8 == 256 do
                {e + 128, 0}
              else
                {e + 127, rounded8 &&& 0x7F}
              end

            if bf_exp >= 255 do
              :unsupported
            else
              {:ok, (sign <<< 15 ||| bf_exp <<< 7 ||| bf_frac) <<< 16}
            end
        end
    end
  end

  defp int_msb_index(n) when n > 0 do
    bin = :binary.encode_unsigned(n)
    first = :binary.first(bin)
    (byte_size(bin) - 1) * 8 + byte_msb_index(first, 0)
  end

  defp byte_msb_index(1, acc), do: acc
  defp byte_msb_index(b, acc), do: byte_msb_index(b >>> 1, acc + 1)
end
