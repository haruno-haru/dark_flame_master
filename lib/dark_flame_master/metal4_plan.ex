defmodule DarkFlameMaster.Metal4Plan do
  @moduledoc false

  import Bitwise

  alias DarkFlameMaster.{Donation, GPU, Graph, NIF, SymDim, Types}
  alias DarkFlameMaster.GPU.JIT
  alias DarkFlameMaster.GPU.JIT.Kernel, as: JitKernel
  alias DarkFlameMaster.Metal4Plan.Lower

  @plan_magic 0x344D4644
  @plan_abi 2
  @plan_flag_flush 1
  @plan_flag_concurrent 2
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
  @jit_base 0x8000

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
  @k_qmm_w4_gemv_g64x2_bf16 101
  @k_qmm_w4_gemv_g64x2_bf16_inplace 102
  @k_qmm_w4_gemv_g64x2_f16 103
  @k_qmm_w4_gemv_g64x2_f16_inplace 104
  @k_qmm_w4_gemv_g64_rms_bf16 105
  @k_qmm_w4_gemv_g64_rms_f16 106
  @k_qmm_w4_gemv_g64_swiglu_bf16 107
  @k_qmm_w4_gemv_g64_swiglu_f16 108
  @k_qmm_w4_gemv_g64_rms_swiglu_bf16 109
  @k_qmm_w4_gemv_g64_rms_swiglu_f16 110
  @k_causal_depthwise_conv1d_bf16 111
  @k_causal_depthwise_conv1d_f16 112
  @k_causal_depthwise_conv1d_f32 113
  @k_rms_norm_ex_bf16 114
  @k_rms_norm_ex_bf16_inplace 115
  @k_rms_norm_ex_f16 116
  @k_rms_norm_ex_f16_inplace 117
  @k_rms_norm_ex_f32 118
  @k_rms_norm_ex_f32_inplace 119
  @k_gated_delta_step_bf16 120
  @k_gated_delta_step_f16 121
  @k_gated_delta_step_f32 122
  @k_gated_delta_packed_bf16 123
  @k_gated_delta_packed_f16 124
  @k_gated_delta_packed_f32 125
  @k_qmm_w4_gemv_shortk8_bf16 126
  @k_qmm_w4_gemv_shortk8_bf16_inplace 127
  @k_qmm_w4_gemv_shortk8_f16 128
  @k_qmm_w4_gemv_shortk8_f16_inplace 129
  @k_qmm_w4_gemv_shortk16_bf16 130
  @k_qmm_w4_gemv_shortk16_bf16_inplace 131
  @k_qmm_w4_gemv_shortk16_f16 132
  @k_qmm_w4_gemv_shortk16_f16_inplace 133
  @k_quant_gather_w4_bf16 134
  @k_quant_gather_w4_f16 135
  @k_top_k_norm_f32 136
  @k_top_k_norm_bf16 137
  @k_top_k_norm_f16 138
  @k_bf16_gemv_f32 139
  @k_bf16_gemm_f32 140
  @k_weighted_combine_bf16 141
  @k_weighted_combine_bf16_inplace 142
  @k_weighted_combine_f16 143
  @k_weighted_combine_f16_inplace 144
  @k_weighted_combine_f32 145
  @k_weighted_combine_f32_inplace 146
  @k_gather_qmm_w4g64_dec_bf16 147
  @k_gather_qmm_w4g64_dec_f16 148
  @k_gather_qmm_w4g64_glu_bf16 149
  @k_gather_qmm_w4g64_glu_f16 150
  @k_gather_qmm_w4g64_combine_bf16 151
  @k_gather_qmm_w4g64_combine_bf16_inplace 152
  @k_gather_qmm_w4g64_combine_f16 153
  @k_gather_qmm_w4g64_combine_f16_inplace 154
  @k_moe_route_plan 155
  @k_gather_qmm_w4g64_expert_bf16 156
  @k_gather_qmm_w4g64_expert_f16 157
  @k_qkv_post_ex_bf16 158
  @k_qkv_post_ex_f16 159
  @k_qkv_post_ex_f32 160
  @k_flash_decode_gqa_bf16 161
  @k_flash_decode_gqa_f16 162
  @k_flash_decode_gqa_f32 163
  @k_flash_decode_gqa_combine_bf16 164
  @k_flash_decode_gqa_combine_f16 165
  @k_flash_decode_gqa_combine_f32 166
  @k_flash_prefill_d256_bf16 167
  @k_flash_prefill_d256_f16 168
  @k_key_compress_append_bf16 169
  @k_key_compress_append_f16 170
  @k_key_compress_append_f32 171
  @k_block_score_relu_bf16 172
  @k_block_score_relu_f16 173
  @k_block_score_relu_f32 174
  @k_topk_select_large_f32 175
  @k_qmm_w4_gemv_shortk8_gmix_bf16 176
  @k_qmm_w4_gemv_shortk8_gmix_f16 177
  @k_gated_group_mean_bf16 178
  @k_gated_group_mean_f16 179
  @k_gated_group_mean_f32 180
  @k_bcast_gated_add_bf16 181
  @k_bcast_gated_add_bf16_inplace 182
  @k_bcast_gated_add_f16 183
  @k_bcast_gated_add_f16_inplace 184
  @k_bcast_gated_add_f32 185
  @k_bcast_gated_add_f32_inplace 186
  @k_qmm_w4_nax_staged64_part_bf16 187
  @k_qmm_w4_nax_staged64_part_f16 188
  @k_splitk_reduce_bf16 189
  @k_splitk_reduce_bf16_inplace 190
  @k_splitk_reduce_f16 191
  @k_splitk_reduce_f16_inplace 192
  @k_bcast_gated_add_rms_norm_bf16 193
  @k_bcast_gated_add_rms_norm_bf16_inplace 194
  @k_bcast_gated_add_rms_norm_f16 195
  @k_bcast_gated_add_rms_norm_f16_inplace 196
  @k_bcast_gated_add_rms_norm_f32 197
  @k_bcast_gated_add_rms_norm_f32_inplace 198

  @zero_arg <<0::unsigned-8, 0::unsigned-8, 0::unsigned-little-16, 0::unsigned-little-32,
              0::unsigned-little-64, 0::unsigned-little-64>>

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
    :static_encoded,
    jit_kernels: [],
    jit_metas: [],
    jit_refs: []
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

  @spec compile(Graph.t(), keyword()) ::
          {:ok, t()} | :unsupported | {:transient_error, term()}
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

    gpu_jit = Keyword.get(opts, :gpu_jit, :auto)
    donated_by_out = build_donated_by_out(graph)
    lower_opts = [gpu_jit: gpu_jit, donated_by_out: donated_by_out]

    with {:ok, aliases, ops} <-
           Lower.lower_stages(graph.stages, graph.nodes, input_slots, lower_opts) do
      node_bytes =
        Enum.reduce(ops, node_bytes, fn
          {:jit, %{extra_node_bytes: extra}}, acc when is_map(extra) and map_size(extra) > 0 ->
            Map.merge(acc, extra)

          _, acc ->
            acc
        end)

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

      # Verify every nonempty graph output is either produced or copied
      covered_outs =
        MapSet.union(
          producer_set,
          MapSet.new(output_copies, &elem(&1, 0))
        )

      all_outs_covered? =
        Enum.all?(Map.keys(output_primary), fn nid ->
          MapSet.member?(covered_outs, nid) or
            SymDim.static_eq?(Map.fetch!(node_bytes, nid), 0)
        end)

      if not all_outs_covered? do
        :unsupported
      else
        fused_ops =
          all_ops
          |> fuse_cast_gemm_ops(input_slots, output_primary, aliases, donated_by_out)
          |> fuse_gemv_ops(input_slots, output_primary, aliases, donated_by_out)
          |> fuse_moe_decode_ops(input_slots, output_primary, aliases, donated_by_out)
          |> fuse_bcast_gated_add_rms_norm_ops(
            input_slots,
            output_primary,
            aliases,
            donated_by_out
          )
          |> attach_moe_route_plans(input_slots, output_primary, aliases, donated_by_out)

        {indexed_ops, jit_kernels} = index_jit_ops(fused_ops)

        with {:ok, jit_refs, jit_metas} <- compile_jit_kernels(jit_kernels, opts, gpu_jit) do
          scratch_intervals =
            compute_scratch_intervals(indexed_ops, input_slots, output_primary, aliases)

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
              Keyword.has_key?(opts, :prefill_nax_ok) ->
                Keyword.get(opts, :prefill_nax_ok) == true

              Keyword.has_key?(opts, :fast_nax_ok) ->
                Keyword.get(opts, :fast_nax_ok) == true

              true ->
                default_cap.(:prefill_nax_ok)
            end

          plan = %__MODULE__{
            ops: indexed_ops,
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
            static_encoded: nil,
            jit_kernels: jit_kernels,
            jit_metas: jit_metas,
            jit_refs: jit_refs
          }

          if graph.dynamic_dims == [] do
            case do_encode(plan, {}) do
              {:ok, bin, scr_bytes} ->
                # Slim static plan: drop symbolic IR/maps while keeping strong jit_refs alive.
                {:ok,
                 %__MODULE__{
                   static_encoded: {bin, scr_bytes},
                   jit_kernels: jit_kernels,
                   jit_refs: jit_refs
                 }}

              :unsupported ->
                :unsupported
            end
          else
            {:ok, plan}
          end
        end
      end
    end
  end

  defp build_donated_by_out(%Graph{} = graph) do
    donations = Donation.plan(graph)
    input_node_by_slot = Map.new(graph.inputs, fn inp -> {inp.slot, inp.node_id} end)

    graph.outputs
    |> Enum.zip(donations)
    |> Enum.reduce(%{}, fn {out, slot}, acc ->
      if slot >= 0 do
        Map.put(acc, out.node_id, Map.fetch!(input_node_by_slot, slot))
      else
        acc
      end
    end)
  end

  ## General Cast-Into-GEMM Peephole (Eliminates Half-to-F32 Weight/Input Casts)

  defp fuse_cast_gemm_ops(ops, input_slots, output_primary, aliases, donated_by_out) do
    fctx = build_fuse_ctx(ops, input_slots, output_primary, aliases, donated_by_out)

    half_casts =
      ops
      |> Enum.with_index()
      |> Enum.reduce(%{}, fn
        {{:cast, %{src_code: sc, dst_code: 2} = c}, idx}, acc when sc in [0, 1] ->
          if scratch_single_use?(c.out_id, fctx) do
            Map.put(acc, c.out_id, {idx, c.in_id, if(sc == 0, do: {:bf, 16}, else: {:f, 16})})
          else
            acc
          end

        _, acc ->
          acc
      end)

    if map_size(half_casts) == 0 do
      ops
    else
      {rewritten_rev, dropped} =
        ops
        |> Enum.with_index()
        |> Enum.reduce({[], MapSet.new()}, fn
          {{:gemm, %{type: {:f, 32}} = g} = op, g_idx}, {acc, drop} ->
            {b_root, b_off} = Lower.resolve_alias_chain(g.b_id, aliases)

            case SymDim.static_eq?(b_off, 0) and Map.get(half_casts, b_root) do
              {b_idx, orig_b, rhs_type} when b_idx < g_idx ->
                {a_root, a_off} = Lower.resolve_alias_chain(g.a_id, aliases)

                {new_a, lhs_type, drop_a} =
                  case SymDim.static_eq?(a_off, 0) and Map.get(half_casts, a_root) do
                    {a_idx, orig_a, ^rhs_type} when a_idx < g_idx and a_root != b_root ->
                      if no_intervening_writes?(ops, a_idx, g_idx, [orig_a], fctx) do
                        {orig_a, rhs_type, [a_root]}
                      else
                        {g.a_id, {:f, 32}, []}
                      end

                    {a_idx, orig_a, ^rhs_type} when a_idx < g_idx and a_root == b_root ->
                      {orig_a, rhs_type, []}

                    _ ->
                      {g.a_id, {:f, 32}, []}
                  end

                b_ok? = no_intervening_writes?(ops, b_idx, g_idx, [orig_b], fctx)

                if not b_ok? or
                     donation_conflicts?(g.out_id, [new_a, orig_b, g.res_id], fctx) do
                  {[op | acc], drop}
                else
                  mixed =
                    {:gemm_mixed,
                     %{
                       a_id: new_a,
                       b_id: orig_b,
                       res_id: g.res_id,
                       out_id: g.out_id,
                       lhs_type: lhs_type,
                       rhs_type: rhs_type,
                       type: {:f, 32},
                       m: g.m,
                       n: g.n,
                       k: g.k,
                       trans_b?: g.trans_b?,
                       batch: g.batch
                     }}

                  new_drop = Enum.reduce([b_root | drop_a], drop, &MapSet.put(&2, &1))
                  {[mixed | acc], new_drop}
                end

              _ ->
                {[op | acc], drop}
            end

          {op, _idx}, {acc, drop} ->
            {[op | acc], drop}
        end)

      if MapSet.size(dropped) == 0 do
        ops
      else
        rewritten_rev
        |> Enum.reverse()
        |> Enum.reject(fn
          {:cast, %{out_id: oid}} -> MapSet.member?(dropped, oid)
          _ -> false
        end)
      end
    end
  end

  defp build_fuse_ctx(ops, input_slots, output_primary, aliases, donated_by_out) do
    output_roots =
      output_primary
      |> Map.keys()
      |> MapSet.new(fn nid -> elem(Lower.resolve_alias_chain(nid, aliases), 0) end)

    root_uses =
      Enum.reduce(ops, %{}, fn op, acc ->
        Enum.reduce(op_uses(op), acc, fn raw_nid, uacc ->
          {root, _} = Lower.resolve_alias_chain(raw_nid, aliases)
          Map.update(uacc, root, 1, &(&1 + 1))
        end)
      end)

    donated_by_out_root =
      Map.new(donated_by_out, fn {out_nid, in_root} ->
        {out_root, _} = Lower.resolve_alias_chain(out_nid, aliases)
        {out_root, in_root}
      end)

    %{
      input_slots: input_slots,
      output_primary: output_primary,
      output_roots: output_roots,
      root_uses: root_uses,
      aliases: aliases,
      donated_by_out: donated_by_out_root
    }
  end

  ## General Decode GEMV Peephole Fusion (RMSNorm Prologue & Split-SwiGLU Epilogue)

  defp fuse_gemv_ops(ops, input_slots, output_primary, aliases, donated_by_out) do
    fctx = build_fuse_ctx(ops, input_slots, output_primary, aliases, donated_by_out)
    do_fuse_gemv_ops(ops, fctx, [])
  end

  defp do_fuse_gemv_ops([], _fctx, acc), do: Enum.reverse(acc)

  defp do_fuse_gemv_ops([{:rms_norm, r}, {:qmm, q}, {:split_swiglu, sw} | rest], fctx, acc) do
    if eligible_qmm_g64_decode?(q) and
         eligible_rms_prologue?(r, q, fctx) and
         eligible_swiglu_epilogue?(q, sw, fctx) and
         not donation_conflicts?(sw.out_id, [r.in_id, r.gamma_id, q.w_id, q.s_id, q.b_id], fctx) do
      fused =
        {:qmm_fused,
         %{
           mode: :rms_swiglu,
           type: q.type,
           x_id: r.in_id,
           gamma_id: r.gamma_id,
           w_id: q.w_id,
           s_id: q.s_id,
           b_id: q.b_id,
           out_id: sw.out_id,
           n: sw.dst_last,
           k: q.k,
           w_rows: q.n,
           has_bias?: q.has_bias?,
           gate_off: sw.gate_off,
           up_off: sw.up_off,
           silu_on_up?: sw.silu_on_up?,
           cast_before_gamma?: r.cast_before_gamma?,
           round_shift?: r.round_shift?,
           eps: r.eps,
           denom: r.denom,
           gamma_shift: r.gamma_shift
         }}

      do_fuse_gemv_ops(rest, fctx, [fused | acc])
    else
      do_fuse_gemv_ops_pair_or_step(
        {:rms_norm, r},
        [{:qmm, q}, {:split_swiglu, sw} | rest],
        fctx,
        acc
      )
    end
  end

  defp do_fuse_gemv_ops([{:rms_norm, r}, {:qmm, q} | rest], fctx, acc) do
    do_fuse_gemv_ops_pair_or_step({:rms_norm, r}, [{:qmm, q} | rest], fctx, acc)
  end

  defp do_fuse_gemv_ops([{:qmm, q}, {:split_swiglu, sw} | rest], fctx, acc) do
    if eligible_qmm_g64_decode?(q) and
         eligible_swiglu_epilogue?(q, sw, fctx) and
         aligned8_static?(q.x_id, fctx.aliases) and
         not donation_conflicts?(sw.out_id, [q.x_id, q.w_id, q.s_id, q.b_id], fctx) do
      fused =
        {:qmm_fused,
         %{
           mode: :swiglu,
           type: q.type,
           x_id: q.x_id,
           gamma_id: nil,
           w_id: q.w_id,
           s_id: q.s_id,
           b_id: q.b_id,
           out_id: sw.out_id,
           n: sw.dst_last,
           k: q.k,
           w_rows: q.n,
           has_bias?: q.has_bias?,
           gate_off: sw.gate_off,
           up_off: sw.up_off,
           silu_on_up?: sw.silu_on_up?,
           cast_before_gamma?: false,
           round_shift?: false,
           eps: 0.0,
           denom: 0.0,
           gamma_shift: 0.0
         }}

      do_fuse_gemv_ops(rest, fctx, [fused | acc])
    else
      do_fuse_gemv_ops([{:split_swiglu, sw} | rest], fctx, [{:qmm, q} | acc])
    end
  end

  defp do_fuse_gemv_ops(
         [{:elem_unary, %{op: 10} = u}, {:qmm, q}, {:gated_group_mean, gm} | rest],
         fctx,
         acc
       ) do
    if eligible_shortk8_gmix?(q, gm, fctx) and
         u.type == q.type and
         SymDim.static_eq?(u.total_elems, q.k) and
         scratch_single_use?(u.out_id, fctx) and
         same_root_zero_off?(q.x_id, u.out_id, fctx.aliases) and
         not donation_conflicts?(gm.out_id, [u.in_id, q.w_id, q.s_id, q.b_id, gm.x_id], fctx) do
      fused =
        {:qmm_shortk8_gmix,
         %{
           type: q.type,
           x_id: u.in_id,
           x_off: 0,
           w_id: q.w_id,
           s_id: q.s_id,
           b_id: q.b_id,
           aux_id: gm.x_id,
           out_id: gm.out_id,
           n_out: gm.d,
           k: q.k,
           g: gm.g,
           has_bias?: q.has_bias?,
           pro_silu?: true,
           pro_div_bits: u.div_bits,
           out_mean?: gm.out_mean?,
           round_inter?: gm.round_inter?
         }}

      do_fuse_gemv_ops(rest, fctx, [fused | acc])
    else
      do_fuse_gemv_ops([{:qmm, q}, {:gated_group_mean, gm} | rest], fctx, [{:elem_unary, u} | acc])
    end
  end

  defp do_fuse_gemv_ops([{:qmm, q}, {:gated_group_mean, gm} | rest], fctx, acc) do
    if eligible_shortk8_gmix?(q, gm, fctx) and
         not donation_conflicts?(gm.out_id, [q.x_id, q.w_id, q.s_id, q.b_id, gm.x_id], fctx) do
      fused =
        {:qmm_shortk8_gmix,
         %{
           type: q.type,
           x_id: q.x_id,
           x_off: 0,
           w_id: q.w_id,
           s_id: q.s_id,
           b_id: q.b_id,
           aux_id: gm.x_id,
           out_id: gm.out_id,
           n_out: gm.d,
           k: q.k,
           g: gm.g,
           has_bias?: q.has_bias?,
           pro_silu?: false,
           pro_div_bits: 0,
           out_mean?: gm.out_mean?,
           round_inter?: gm.round_inter?
         }}

      do_fuse_gemv_ops(rest, fctx, [fused | acc])
    else
      do_fuse_gemv_ops([{:gated_group_mean, gm} | rest], fctx, [{:qmm, q} | acc])
    end
  end

  defp do_fuse_gemv_ops([op | rest], fctx, acc) do
    do_fuse_gemv_ops(rest, fctx, [op | acc])
  end

  defp do_fuse_gemv_ops_pair_or_step({:rms_norm, r}, [{:qmm, q} | rest], fctx, acc) do
    if eligible_qmm_g64_decode?(q) and
         ceil_div(q.n, 2) * 128 <= @max_u32 and
         eligible_rms_prologue?(r, q, fctx) and
         not donation_conflicts?(q.out_id, [r.in_id, r.gamma_id, q.w_id, q.s_id, q.b_id], fctx) do
      fused =
        {:qmm_fused,
         %{
           mode: :rms,
           type: q.type,
           x_id: r.in_id,
           gamma_id: r.gamma_id,
           w_id: q.w_id,
           s_id: q.s_id,
           b_id: q.b_id,
           out_id: q.out_id,
           n: q.n,
           k: q.k,
           w_rows: q.n,
           has_bias?: q.has_bias?,
           gate_off: 0,
           up_off: 0,
           silu_on_up?: false,
           cast_before_gamma?: r.cast_before_gamma?,
           round_shift?: r.round_shift?,
           eps: r.eps,
           denom: r.denom,
           gamma_shift: r.gamma_shift
         }}

      do_fuse_gemv_ops(rest, fctx, [fused | acc])
    else
      do_fuse_gemv_ops([{:qmm, q} | rest], fctx, [{:rms_norm, r} | acc])
    end
  end

  defp eligible_qmm_g64_decode?(q) do
    q.type in [{:bf, 16}, {:f, 16}] and
      q.bits == 4 and
      q.group_size == 64 and
      is_nil(q.res_id) and
      SymDim.static_eq?(q.m, 1) and
      SymDim.static_int?(q.k) and q.k > 0 and rem(q.k, 64) == 0 and
      SymDim.static_int?(q.n) and q.n > 0
  end

  defp eligible_rms_prologue?(r, q, fctx) do
    q.has_bias? and
      r.type == q.type and
      not is_nil(r.gamma_id) and
      not r.cast_before_gamma? and
      not r.round_shift? and
      is_number(r.gamma_shift) and
      r.gamma_shift == 0 and
      <<r.gamma_shift * 1.0::float-little-64>> == <<0::64>> and
      SymDim.static_eq?(r.rows, 1) and
      SymDim.static_int?(r.cols) and r.cols == q.k and r.cols <= 4096 and
      f32_pos_normal?(r.denom) and
      f32_nonneg_finite?(r.eps) and
      scratch_single_use?(r.out_id, fctx) and
      same_root_zero_off?(q.x_id, r.out_id, fctx.aliases) and
      aligned8_static?(r.in_id, fctx.aliases) and
      aligned8_static?(r.gamma_id, fctx.aliases)
  end

  defp eligible_swiglu_epilogue?(q, sw, fctx) do
    sw.type == q.type and
      SymDim.static_eq?(sw.rows, 1) and
      SymDim.static_int?(sw.src_last) and sw.src_last == q.n and
      SymDim.static_int?(sw.dst_last) and sw.dst_last > 0 and sw.dst_last * 128 <= @max_u32 and
      SymDim.static_int?(sw.gate_off) and sw.gate_off >= 0 and sw.gate_off + sw.dst_last <= q.n and
      SymDim.static_int?(sw.up_off) and sw.up_off >= 0 and sw.up_off + sw.dst_last <= q.n and
      scratch_single_use?(q.out_id, fctx) and
      same_root_zero_off?(sw.src_id, q.out_id, fctx.aliases)
  end

  defp scratch_single_use?(nid, fctx) do
    not Map.has_key?(fctx.input_slots, nid) and
      not Map.has_key?(fctx.output_primary, nid) and
      not MapSet.member?(fctx.output_roots, nid) and
      not Map.has_key?(fctx.aliases, nid) and
      Map.get(fctx.root_uses, nid, 0) == 1
  end

  defp same_root_zero_off?(consumer_nid, producer_out_id, aliases) do
    {root, off} = Lower.resolve_alias_chain(consumer_nid, aliases)
    root == producer_out_id and SymDim.static_eq?(off, 0)
  end

  defp aligned8_static?(nid, aliases) do
    {_root, off} = Lower.resolve_alias_chain(nid, aliases)
    SymDim.static_int?(off) and rem(off, 8) == 0
  end

  defp aligned16_static?(nid, aliases) do
    {_root, off} = Lower.resolve_alias_chain(nid, aliases)
    SymDim.static_int?(off) and rem(off, 16) == 0
  end

  defp eligible_shortk8_gmix?(q, gm, fctx) do
    q.type in [{:bf, 16}, {:f, 16}] and
      q.bits == 4 and
      q.group_size == 64 and
      is_nil(q.res_id) and
      SymDim.static_eq?(q.m, 1) and
      SymDim.static_int?(q.k) and q.k >= 64 and q.k <= 256 and rem(q.k, 64) == 0 and
      SymDim.static_int?(q.n) and q.n > 0 and
      gm.type == q.type and
      SymDim.static_eq?(gm.m, 1) and
      SymDim.static_int?(gm.g) and gm.g >= 1 and gm.g <= 8 and
      SymDim.static_int?(gm.d) and gm.d > 0 and gm.g * gm.d == q.n and
      aligned16_static?(q.w_id, fctx.aliases) and
      scratch_single_use?(q.out_id, fctx) and
      same_root_zero_off?(gm.w_id, q.out_id, fctx.aliases)
  end

  defp donation_conflicts?(out_id, read_ids, fctx) do
    {out_root, _} = Lower.resolve_alias_chain(out_id, fctx.aliases)

    case Map.get(fctx.donated_by_out, out_root) do
      nil ->
        false

      donated_in_root ->
        Enum.any?(read_ids, fn rid ->
          if is_nil(rid) do
            false
          else
            {rroot, _} = Lower.resolve_alias_chain(rid, fctx.aliases)
            rroot == donated_in_root
          end
        end)
    end
  end

  ## General MoE Decode Peephole Fusion (2-Dispatch Zero-SMEM Gate/Up GLU + Down/Combine)

  defp fuse_moe_decode_ops(ops, input_slots, output_primary, aliases, donated_by_out) do
    ops
    |> fuse_moe_glu_ops(input_slots, output_primary, aliases, donated_by_out)
    |> fuse_moe_combine_ops(input_slots, output_primary, aliases, donated_by_out)
  end

  defp fuse_moe_glu_ops(ops, input_slots, output_primary, aliases, donated_by_out) do
    fctx = build_fuse_ctx(ops, input_slots, output_primary, aliases, donated_by_out)

    # Index eligible decode broadcast_t gather_qmm producers by out_id -> {idx, spec}
    gqmms =
      ops
      |> Enum.with_index()
      |> Enum.reduce(%{}, fn
        {{:gather_qmm, q}, idx}, acc ->
          if eligible_moe_glu_gather?(q, fctx) do
            Map.put(acc, q.out_id, {idx, q})
          else
            acc
          end

        _, acc ->
          acc
      end)

    if map_size(gqmms) == 0 do
      ops
    else
      # Also index single-use SiLU unary ops for separated silu(g) * u graphs
      silus =
        ops
        |> Enum.with_index()
        |> Enum.reduce(%{}, fn
          {{:elem_unary, %{op: 2} = u}, idx}, acc ->
            if scratch_single_use?(u.out_id, fctx) do
              Map.put(acc, u.out_id, {idx, u})
            else
              acc
            end

          _, acc ->
            acc
        end)

      {rewritten_rev, dropped} =
        ops
        |> Enum.with_index()
        |> Enum.reduce({[], MapSet.new()}, fn {op, c_idx}, {acc, drop} ->
          case match_moe_glu_consumer(op, c_idx, ops, gqmms, silus, drop, fctx) do
            {:ok, fused, drop_indices} ->
              new_drop = Enum.reduce(drop_indices, drop, &MapSet.put(&2, &1))
              {[fused | acc], new_drop}

            :nomatch ->
              {[op | acc], drop}
          end
        end)

      if MapSet.size(dropped) == 0 do
        ops
      else
        rewritten_rev
        |> Enum.reverse()
        |> Enum.with_index()
        |> Enum.reject(fn {_op, idx} -> MapSet.member?(dropped, idx) end)
        |> Enum.map(&elem(&1, 0))
      end
    end
  end

  defp eligible_moe_glu_gather?(q, fctx) do
    q.x_mode == :broadcast_t and
      q.type in [{:bf, 16}, {:f, 16}] and
      SymDim.static_int?(q.m_lhs) and q.m_lhs >= 1 and q.m_lhs <= 8 and
      SymDim.static_int?(q.t_dim) and q.t_dim >= 1 and
      SymDim.static_eq?(q.pairs, q.m_lhs * q.t_dim) and
      SymDim.static_int?(q.e) and q.e > 0 and
      SymDim.static_int?(q.n) and q.n > 0 and
      SymDim.static_int?(q.k) and q.k > 0 and rem(q.k, 64) == 0 and
      scratch_single_use?(q.out_id, fctx)
  end

  defp match_moe_glu_consumer({:split_swiglu, sw}, c_idx, ops, gqmms, _silus, drop, fctx) do
    {src_root, src_off} = Lower.resolve_alias_chain(sw.src_id, fctx.aliases)

    with true <- SymDim.static_eq?(src_off, 0),
         {p_idx, q} <- Map.get(gqmms, src_root),
         true <- p_idx < c_idx and not MapSet.member?(drop, p_idx),
         true <- sw.type == q.type,
         true <- SymDim.static_eq?(sw.rows, q.pairs),
         true <- SymDim.static_int?(sw.src_last) and sw.src_last == q.n,
         true <- SymDim.static_int?(sw.dst_last) and sw.dst_last > 0,
         true <-
           SymDim.static_int?(sw.gate_off) and sw.gate_off >= 0 and
             sw.gate_off + sw.dst_last <= q.n,
         true <-
           SymDim.static_int?(sw.up_off) and sw.up_off >= 0 and sw.up_off + sw.dst_last <= q.n,
         read_ids <- [q.x_id, q.w_id, q.s_id, q.b_id, q.rhs_idx_id],
         true <- not donation_conflicts?(sw.out_id, read_ids, fctx),
         true <- no_intervening_writes?(ops, p_idx, c_idx, read_ids, fctx) do
      fused =
        {:gather_qmm_glu,
         %{
           type: q.type,
           x_id: q.x_id,
           gate_w_id: q.w_id,
           gate_s_id: q.s_id,
           gate_b_id: q.b_id,
           up_w_id: nil,
           up_s_id: nil,
           up_b_id: nil,
           rhs_idx_id: q.rhs_idx_id,
           out_id: sw.out_id,
           m: q.m_lhs,
           k_top: q.t_dim,
           e: q.e,
           n: sw.dst_last,
           k: q.k,
           w_rows: q.n,
           gate_off: sw.gate_off,
           up_off: sw.up_off,
           has_bias?: q.has_bias?,
           paired?: false,
           idx_is_s32?: q.rhs_idx_is_s32?,
           silu_on_up?: sw.silu_on_up?,
           round_step?: true
         }}

      {:ok, fused, [p_idx]}
    else
      _ -> :nomatch
    end
  end

  defp match_moe_glu_consumer(
         {:elem_binary,
          %{op: 6, a_is_scalar?: false, b_is_scalar?: false, const_b_bits: nil} = eb},
         c_idx,
         ops,
         gqmms,
         _silus,
         drop,
         fctx
       ) do
    match_paired_glu_operands(
      eb.a_id,
      eb.b_id,
      eb.out_id,
      eb.type,
      eb.total_elems,
      false,
      true,
      [],
      c_idx,
      ops,
      gqmms,
      drop,
      fctx
    )
  end

  defp match_moe_glu_consumer(
         {:elem_binary,
          %{op: 2, a_is_scalar?: false, b_is_scalar?: false, const_b_bits: nil} = eb},
         c_idx,
         ops,
         gqmms,
         silus,
         drop,
         fctx
       ) do
    {a_root, a_off} = Lower.resolve_alias_chain(eb.a_id, fctx.aliases)
    {b_root, b_off} = Lower.resolve_alias_chain(eb.b_id, fctx.aliases)

    cond do
      SymDim.static_eq?(a_off, 0) and Map.has_key?(silus, a_root) ->
        {s_idx, su} = Map.fetch!(silus, a_root)

        if s_idx < c_idx and not MapSet.member?(drop, s_idx) and su.type == eb.type do
          match_paired_glu_operands(
            su.in_id,
            eb.b_id,
            eb.out_id,
            eb.type,
            eb.total_elems,
            false,
            true,
            [s_idx],
            c_idx,
            ops,
            gqmms,
            drop,
            fctx
          )
        else
          :nomatch
        end

      SymDim.static_eq?(b_off, 0) and Map.has_key?(silus, b_root) ->
        {s_idx, su} = Map.fetch!(silus, b_root)

        if s_idx < c_idx and not MapSet.member?(drop, s_idx) and su.type == eb.type do
          match_paired_glu_operands(
            eb.a_id,
            su.in_id,
            eb.out_id,
            eb.type,
            eb.total_elems,
            true,
            true,
            [s_idx],
            c_idx,
            ops,
            gqmms,
            drop,
            fctx
          )
        else
          :nomatch
        end

      true ->
        :nomatch
    end
  end

  defp match_moe_glu_consumer(_op, _c_idx, _ops, _gqmms, _silus, _drop, _fctx), do: :nomatch

  defp match_paired_glu_operands(
         gate_src,
         up_src,
         out_id,
         dtype,
         total_elems,
         silu_on_up?,
         round_step?,
         extra_drops,
         c_idx,
         ops,
         gqmms,
         drop,
         fctx
       ) do
    {g_root, g_off} = Lower.resolve_alias_chain(gate_src, fctx.aliases)
    {u_root, u_off} = Lower.resolve_alias_chain(up_src, fctx.aliases)

    with true <- SymDim.static_eq?(g_off, 0) and SymDim.static_eq?(u_off, 0) and g_root != u_root,
         {g_idx, gq} <- Map.get(gqmms, g_root),
         {u_idx, uq} <- Map.get(gqmms, u_root),
         true <- g_idx < c_idx and u_idx < c_idx,
         true <- not MapSet.member?(drop, g_idx) and not MapSet.member?(drop, u_idx),
         true <- gq.type == dtype and uq.type == dtype,
         true <- gq.has_bias? == uq.has_bias? and gq.rhs_idx_is_s32? == uq.rhs_idx_is_s32?,
         true <- gq.e == uq.e and gq.n == uq.n and gq.k == uq.k,
         true <- gq.m_lhs == uq.m_lhs and gq.t_dim == uq.t_dim and gq.pairs == uq.pairs,
         true <-
           Lower.resolve_alias_chain(gq.x_id, fctx.aliases) ==
             Lower.resolve_alias_chain(uq.x_id, fctx.aliases),
         true <-
           Lower.resolve_alias_chain(gq.rhs_idx_id, fctx.aliases) ==
             Lower.resolve_alias_chain(uq.rhs_idx_id, fctx.aliases),
         true <- SymDim.static_eq?(total_elems, gq.pairs * gq.n),
         read_ids <- [
           gq.x_id,
           gq.w_id,
           gq.s_id,
           gq.b_id,
           uq.w_id,
           uq.s_id,
           uq.b_id,
           gq.rhs_idx_id
         ],
         true <- not donation_conflicts?(out_id, read_ids, fctx),
         true <- no_intervening_writes?(ops, min(g_idx, u_idx), c_idx, read_ids, fctx) do
      fused =
        {:gather_qmm_glu,
         %{
           type: gq.type,
           x_id: gq.x_id,
           gate_w_id: gq.w_id,
           gate_s_id: gq.s_id,
           gate_b_id: gq.b_id,
           up_w_id: uq.w_id,
           up_s_id: uq.s_id,
           up_b_id: uq.b_id,
           rhs_idx_id: gq.rhs_idx_id,
           out_id: out_id,
           m: gq.m_lhs,
           k_top: gq.t_dim,
           e: gq.e,
           n: gq.n,
           k: gq.k,
           w_rows: gq.n,
           gate_off: 0,
           up_off: 0,
           has_bias?: gq.has_bias?,
           paired?: true,
           idx_is_s32?: gq.rhs_idx_is_s32?,
           silu_on_up?: silu_on_up?,
           round_step?: round_step?
         }}

      {:ok, fused, [g_idx, u_idx | extra_drops]}
    else
      _ -> :nomatch
    end
  end

  defp fuse_moe_combine_ops(ops, input_slots, output_primary, aliases, donated_by_out) do
    fctx = build_fuse_ctx(ops, input_slots, output_primary, aliases, donated_by_out)

    downs =
      ops
      |> Enum.with_index()
      |> Enum.reduce(%{}, fn
        {{:gather_qmm, q}, idx}, acc ->
          if q.x_mode == :per_pair and q.type in [{:bf, 16}, {:f, 16}] and
               SymDim.static_int?(q.e) and q.e > 0 and
               SymDim.static_int?(q.n) and q.n > 0 and
               SymDim.static_int?(q.k) and q.k > 0 and rem(q.k, 64) == 0 and
               SymDim.static_int?(q.pairs) and q.pairs > 0 and
               SymDim.static_eq?(q.m_lhs, q.pairs) and
               scratch_single_use?(q.out_id, fctx) do
            Map.put(acc, q.out_id, {idx, q})
          else
            acc
          end

        _, acc ->
          acc
      end)

    if map_size(downs) == 0 do
      ops
    else
      {rewritten_rev, dropped} =
        ops
        |> Enum.with_index()
        |> Enum.reduce({[], MapSet.new()}, fn
          {{:weighted_combine, wc} = op, c_idx}, {acc, drop} ->
            {x_root, x_off} = Lower.resolve_alias_chain(wc.x_id, fctx.aliases)

            with true <- SymDim.static_eq?(x_off, 0),
                 {p_idx, dq} <- Map.get(downs, x_root),
                 true <- p_idx < c_idx and not MapSet.member?(drop, p_idx),
                 true <- wc.type == dq.type and wc.x_dtype == cast_type_code(dq.type),
                 true <- SymDim.static_int?(wc.m_outer) and wc.m_outer >= 1 and wc.m_outer <= 8,
                 true <- SymDim.static_int?(wc.k) and wc.k >= 1,
                 true <- SymDim.static_eq?(dq.pairs, wc.m_outer * wc.k),
                 true <- SymDim.static_eq?(wc.d, dq.n),
                 dq_read_ids <-
                   Enum.reject(
                     [dq.x_id, dq.w_id, dq.s_id, dq.b_id, dq.rhs_idx_id],
                     &is_nil/1
                   ),
                 read_ids <-
                   Enum.reject(
                     dq_read_ids ++ [wc.w_id, Map.get(wc, :res_gate_id)],
                     &is_nil/1
                   ),
                 conflict_ids <-
                   if(wc.res_id != nil and wc.res_type != wc.type,
                     do: [wc.res_id | read_ids],
                     else: read_ids
                   ),
                 true <- not donation_conflicts?(wc.out_id, conflict_ids, fctx),
                 true <- no_intervening_writes?(ops, p_idx, c_idx, dq_read_ids, fctx) do
              fused =
                {:gather_qmm_combine,
                 %{
                   type: dq.type,
                   mid_id: dq.x_id,
                   w_id: dq.w_id,
                   s_id: dq.s_id,
                   b_id: dq.b_id,
                   rhs_idx_id: dq.rhs_idx_id,
                   w_route_id: wc.w_id,
                   w_dtype: wc.w_dtype,
                   res_id: wc.res_id,
                   res_type: wc.res_type,
                   res_gate_id: Map.get(wc, :res_gate_id),
                   res_gate_type: Map.get(wc, :res_gate_type),
                   res_gate_mode: Map.get(wc, :res_gate_mode, :none),
                   res_gate_bcast?: Map.get(wc, :res_gate_bcast?, false),
                   res_gate_round?: Map.get(wc, :res_gate_round?, false),
                   res_round_acc?: Map.get(wc, :res_round_acc?, false),
                   out_id: wc.out_id,
                   m: wc.m_outer,
                   k_top: wc.k,
                   e: dq.e,
                   n: dq.n,
                   k: dq.k,
                   has_bias?: dq.has_bias?,
                   idx_is_s32?: dq.rhs_idx_is_s32?
                 }}

              {[fused | acc], MapSet.put(drop, p_idx)}
            else
              _ -> {[op | acc], drop}
            end

          {op, _c_idx}, {acc, drop} ->
            {[op | acc], drop}
        end)

      if MapSet.size(dropped) == 0 do
        ops
      else
        rewritten_rev
        |> Enum.reverse()
        |> Enum.with_index()
        |> Enum.reject(fn {_op, idx} -> MapSet.member?(dropped, idx) end)
        |> Enum.map(&elem(&1, 0))
      end
    end
  end

  defp no_intervening_writes?(ops, from_idx, to_idx, read_ids, fctx) do
    if from_idx + 1 >= to_idx do
      true
    else
      read_roots =
        read_ids
        |> Enum.reject(&is_nil/1)
        |> MapSet.new(fn nid -> elem(Lower.resolve_alias_chain(nid, fctx.aliases), 0) end)

      ops
      |> Enum.slice((from_idx + 1)..(to_idx - 1)//1)
      |> Enum.all?(fn mid_op ->
        mid_defs =
          op_defs(mid_op)
          |> Enum.flat_map(fn oid ->
            {oroot, _} = Lower.resolve_alias_chain(oid, fctx.aliases)

            case Map.get(fctx.donated_by_out, oroot) do
              nil -> [oroot]
              don_in -> [oroot, don_in]
            end
          end)

        not Enum.any?(mid_defs, &MapSet.member?(read_roots, &1))
      end)
    end
  end

  ## Fused Broadcast Gated Residual Add + Grouped RMSNorm (Single Pass Over h)

  defp fuse_bcast_gated_add_rms_norm_ops(
         ops,
         input_slots,
         output_primary,
         aliases,
         donated_by_out
       ) do
    has_bga? = Enum.any?(ops, &match?({:bcast_gated_add, _}, &1))
    has_rne? = Enum.any?(ops, &match?({:rms_norm_ex, _}, &1))

    if not (has_bga? and has_rne?) do
      ops
    else
      fctx = build_fuse_ctx(ops, input_slots, output_primary, aliases, donated_by_out)
      indexed = Enum.with_index(ops)

      rne_list =
        for {{:rms_norm_ex, r}, j} <- indexed do
          {j, r}
        end

      {rewritten_rev, dropped} =
        Enum.reduce(indexed, {[], MapSet.new()}, fn
          {{:bcast_gated_add, b} = op, i}, {acc, drop} ->
            case match_bga_rms_norm_consumer(b, i, ops, rne_list, drop, fctx) do
              {:ok, fused, r_idx} ->
                {[fused | acc], MapSet.put(drop, r_idx)}

              :nomatch ->
                {[op | acc], drop}
            end

          {op, _i}, {acc, drop} ->
            {[op | acc], drop}
        end)

      if MapSet.size(dropped) == 0 do
        ops
      else
        rewritten_rev
        |> Enum.reverse()
        |> Enum.with_index()
        |> Enum.reject(fn {_op, idx} -> MapSet.member?(dropped, idx) end)
        |> Enum.map(&elem(&1, 0))
      end
    end
  end

  defp match_bga_rms_norm_consumer(b, i, ops, rne_list, drop, fctx) do
    if b.type in [{:bf, 16}, {:f, 16}, {:f, 32}] and
         SymDim.static_int?(b.g) and b.g >= 1 and b.g <= 64 and
         SymDim.static_int?(b.d) and b.d > 0 and
         not Map.has_key?(fctx.aliases, b.out_id) do
      Enum.find_value(rne_list, :nomatch, fn {j, r} ->
        if j > i and not MapSet.member?(drop, j) do
          match_bga_rms_norm_pair(b, i, r, j, ops, fctx)
        else
          nil
        end
      end)
    else
      :nomatch
    end
  end

  defp match_bga_rms_norm_pair(b, i, r, j, ops, fctx) do
    {in_root, in_off} = Lower.resolve_alias_chain(r.in_id, fctx.aliases)

    gamma_mode =
      cond do
        SymDim.sub(r.rows, b.m) == 0 and
          SymDim.static_eq?(r.cols, b.g * b.d) and
            SymDim.static_eq?(r.group_size, b.d) ->
          r.gamma_mode

        SymDim.sub(r.rows, SymDim.mul(b.m, b.g)) == 0 and
          SymDim.static_eq?(r.cols, b.d) and
            SymDim.static_eq?(r.group_size, b.d) ->
          if(r.gamma_mode == :none, do: :none, else: :per_group)

        true ->
          nil
      end

    with true <- in_root == b.out_id and SymDim.static_eq?(in_off, 0),
         true <- gamma_mode in [:none, :per_group, :full],
         true <- r.type == b.type,
         true <- r.gate_act == 0 and not r.has_preadd?,
         true <- r.out_id != b.out_id and not Map.has_key?(fctx.aliases, r.out_id),
         true <- not Map.has_key?(fctx.donated_by_out, r.out_id),
         true <- not donation_conflicts?(b.out_id, [b.src_id, b.scale_id, r.gamma_id], fctx),
         true <- no_intervening_writes?(ops, i, j, [b.out_id], fctx),
         true <-
           is_nil(r.gamma_id) or no_intervening_writes?(ops, i - 1, j, [r.gamma_id], fctx) do
      fused =
        {:bcast_gated_add_rms_norm,
         %{
           base_id: b.base_id,
           src_id: b.src_id,
           scale_id: b.scale_id,
           gamma_id: r.gamma_id,
           h_out_id: b.out_id,
           norm_out_id: r.out_id,
           type: b.type,
           m: b.m,
           g: b.g,
           d: b.d,
           s_stride: b.s_stride,
           s_off: b.s_off,
           act_mode: b.act_mode,
           scale_div: b.scale_div,
           scale_mul: b.scale_mul,
           round_act?: b.round_act?,
           gamma_mode: gamma_mode,
           eps: r.eps,
           gamma_shift: r.gamma_shift,
           cast_before_gamma?: r.cast_before_gamma?,
           round_shift?: r.round_shift?,
           orig_bga: b,
           orig_rne: r
         }}

      {:ok, fused, j}
    else
      _ -> nil
    end
  end

  ## Shared GPU Routing Plan Attachment for MoE Prefill (1 Sort Reused Across Gate/Up/Down)

  defp attach_moe_route_plans(ops, input_slots, output_primary, aliases, donated_by_out) do
    has_gather? = Enum.any?(ops, &match?({:gather_qmm, _}, &1))

    if not has_gather? do
      ops
    else
      fctx = build_fuse_ctx(ops, input_slots, output_primary, aliases, donated_by_out)

      # Group gather_qmm ops sharing the same rhs_indices root/offset, dtype, E, and pairs
      # whenever no intervening op overwrites the rhs_indices buffer.
      {groups_rev, _active_by_key} =
        ops
        |> Enum.with_index()
        |> Enum.reduce({[], %{}}, fn {op, idx}, {groups, active} ->
          case op do
            {:gather_qmm, q} ->
              {rhs_root, rhs_off} = Lower.resolve_alias_chain(q.rhs_idx_id, aliases)
              key = {rhs_root, rhs_off, q.rhs_idx_is_s32?, q.e, q.pairs}

              case Map.get(active, key) do
                {g_idx, last_op_idx} ->
                  if no_intervening_writes?(ops, last_op_idx, idx, [q.rhs_idx_id], fctx) do
                    updated =
                      List.update_at(groups, length(groups) - 1 - g_idx, fn g ->
                        %{
                          g
                          | indices: g.indices ++ [idx],
                            t_dims:
                              if(q.x_mode == :broadcast_t and q.t_dim not in g.t_dims,
                                do: g.t_dims ++ [q.t_dim],
                                else: g.t_dims
                              )
                        }
                      end)

                    {updated, Map.put(active, key, {g_idx, idx})}
                  else
                    g_new = %{
                      route_id: q.id,
                      first_idx: idx,
                      indices: [idx],
                      rhs_idx_id: q.rhs_idx_id,
                      rhs_idx_is_s32?: q.rhs_idx_is_s32?,
                      e: q.e,
                      pairs: q.pairs,
                      t_dims: if(q.x_mode == :broadcast_t, do: [q.t_dim], else: []),
                      bm: 32
                    }

                    new_g_idx = length(groups)
                    {[g_new | groups], Map.put(active, key, {new_g_idx, idx})}
                  end

                nil ->
                  g_new = %{
                    route_id: q.id,
                    first_idx: idx,
                    indices: [idx],
                    rhs_idx_id: q.rhs_idx_id,
                    rhs_idx_is_s32?: q.rhs_idx_is_s32?,
                    e: q.e,
                    pairs: q.pairs,
                    t_dims: if(q.x_mode == :broadcast_t, do: [q.t_dim], else: []),
                    bm: 32
                  }

                  new_g_idx = length(groups)
                  {[g_new | groups], Map.put(active, key, {new_g_idx, idx})}
              end

            _ ->
              {groups, active}
          end
        end)

      groups = Enum.reverse(groups_rev)

      plan_before =
        Map.new(groups, fn g ->
          {g.first_idx,
           {:moe_route_plan,
            %{
              id: g.route_id,
              rhs_idx_id: g.rhs_idx_id,
              rhs_idx_is_s32?: g.rhs_idx_is_s32?,
              e: g.e,
              pairs: g.pairs,
              t_dims: g.t_dims,
              bm: g.bm
            }}}
        end)

      route_id_by_idx =
        Enum.reduce(groups, %{}, fn g, acc ->
          Enum.reduce(g.indices, acc, fn idx, iacc -> Map.put(iacc, idx, g.route_id) end)
        end)

      ops
      |> Enum.with_index()
      |> Enum.flat_map(fn {op, idx} ->
        op2 =
          case {op, Map.get(route_id_by_idx, idx)} do
            {{:gather_qmm, q}, rid} when rid != nil ->
              {:gather_qmm, Map.put(q, :route_id, rid)}

            _ ->
              op
          end

        case Map.get(plan_before, idx) do
          nil -> [op2]
          rp -> [rp, op2]
        end
      end)
    end
  end

  defp index_jit_ops(ops) do
    {ops_rev, kernels_rev, _key_to_idx} =
      Enum.reduce(ops, {[], [], %{}}, fn
        {:jit, %{kernel: %JitKernel{} = k} = s}, {ops_acc, k_acc, idx_map} ->
          k_id = {k.backend, k.key}

          case Map.fetch(idx_map, k_id) do
            {:ok, idx} ->
              {[{:jit, Map.put(s, :jit_idx, idx)} | ops_acc], k_acc, idx_map}

            :error ->
              idx = map_size(idx_map)

              {[{:jit, Map.put(s, :jit_idx, idx)} | ops_acc], [k | k_acc],
               Map.put(idx_map, k_id, idx)}
          end

        op, {ops_acc, k_acc, idx_map} ->
          {[op | ops_acc], k_acc, idx_map}
      end)

    {Enum.reverse(ops_rev), Enum.reverse(kernels_rev)}
  end

  defp compile_jit_kernels([], _opts, _gpu_jit), do: {:ok, [], []}

  defp compile_jit_kernels(kernels, opts, gpu_jit) do
    if Keyword.get(opts, :compile_jit, true) == false do
      {:ok, [], []}
    else
      case resolve_jit_gpu_ctx(opts) do
        {:ok, gpu_ctx} ->
          load_opts =
            opts
            |> Keyword.take([
              :device_id,
              :device_info,
              :cache_dir,
              :force,
              :disk_cache,
              :backend_module
            ])
            |> Keyword.put(:gpu_jit, gpu_jit)

          case JIT.load_all(kernels, gpu_ctx, load_opts) do
            {:ok, refs, metas} ->
              {:ok, refs, metas}

            {:error, reason} ->
              if JIT.cacheable_error?(reason) do
                :unsupported
              else
                {:transient_error, reason}
              end
          end

        :unavailable ->
          if gpu_jit == true do
            raise RuntimeError, "gpu_jit: true requested but GPU context is unavailable"
          else
            :unsupported
          end
      end
    end
  end

  defp resolve_jit_gpu_ctx(opts) do
    case Keyword.get(opts, :gpu_ctx) do
      ctx when is_reference(ctx) ->
        {:ok, ctx}

      _ ->
        info = bridge_info()

        if Map.get(info, :enabled, false) == true and Map.get(info, :available, false) == true do
          case GPU.context(opts) do
            {:ok, ctx} -> {:ok, ctx}
            _ -> :unavailable
          end
        else
          :unavailable
        end
    end
  end

  @spec encode(t(), tuple()) :: {:ok, binary(), non_neg_integer()} | :unsupported
  def encode(%__MODULE__{static_encoded: {bin, scr}}, _dims_tuple), do: {:ok, bin, scr}

  def encode(%__MODULE__{} = plan, dims_tuple) do
    do_encode(plan, dims_tuple)
  end

  ## Liveness & Scratch Interval Analysis

  defp op_defs({:rms_norm, s}), do: [s.out_id]
  defp op_defs({:qmm, s}), do: [s.out_id]
  defp op_defs({:qmm_fused, s}), do: [s.out_id]
  defp op_defs({:qmm_shortk8_gmix, s}), do: [s.out_id]
  defp op_defs({:gated_group_mean, s}), do: [s.out_id]
  defp op_defs({:bcast_gated_add, s}), do: [s.out_id]
  defp op_defs({:bcast_gated_add_rms_norm, s}), do: [s.h_out_id, s.norm_out_id]
  defp op_defs({:quant_dequant, s}), do: [s.out_id]
  defp op_defs({:gemm, s}), do: [s.out_id]
  defp op_defs({:gemm_mixed, s}), do: [s.out_id]
  defp op_defs({:top_k_norm, s}), do: [s.val_id, s.idx_id]
  defp op_defs({:weighted_combine, s}), do: [s.out_id]
  defp op_defs({:gather_qmm, s}), do: [s.out_id]
  defp op_defs({:gather_qmm_glu, s}), do: [s.out_id]
  defp op_defs({:gather_qmm_combine, s}), do: [s.out_id]
  defp op_defs({:moe_route_plan, _s}), do: []

  defp op_defs({:qkv_post, s}) do
    [s.q_out, s.k_out, s.v_out, s.k_slice_out, s.v_slice_out] |> Enum.reject(&is_nil/1)
  end

  defp op_defs({:qkv_post_ex, s}) do
    [s.q_out_id, s.gate_out_id, s.k_cache_out_id, s.v_cache_out_id] |> Enum.reject(&is_nil/1)
  end

  defp op_defs({:flash_attention, s}), do: [s.out_id]
  defp op_defs({:flash_gqa, s}), do: [s.out_id]
  defp op_defs({:key_compress_append, s}), do: [s.raw_cache_out_id, s.block_cache_out_id]
  defp op_defs({:block_sparse_select, s}), do: [s.out_id]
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
  defp op_defs({:inplace_elem_binary_group, s}), do: Enum.map(s.entries, & &1.out_id)
  defp op_defs({:causal_depthwise_conv1d, s}), do: [s.y_id, s.state_out_id]
  defp op_defs({:rms_norm_ex, s}), do: [s.out_id]
  defp op_defs({:gated_delta_step, s}), do: [s.y_id, s.state_out_id]
  defp op_defs({:quant_gather_w4, s}), do: [s.out_id]
  defp op_defs({:jit, s}), do: s.out_ids
  defp op_defs({:copy_to_out, _src, _slot, _b}), do: []
  defp op_defs({:copy_out_to_out, _s1, _s2, _b}), do: []

  defp op_uses({:rms_norm, s}), do: Enum.reject([s.in_id, s.gamma_id], &is_nil/1)
  defp op_uses({:qmm, s}), do: Enum.reject([s.x_id, s.w_id, s.s_id, s.b_id, s.res_id], &is_nil/1)

  defp op_uses({:qmm_fused, s}),
    do: Enum.reject([s.x_id, s.gamma_id, s.w_id, s.s_id, s.b_id], &is_nil/1)

  defp op_uses({:qmm_shortk8_gmix, s}),
    do: Enum.reject([s.x_id, s.w_id, s.s_id, s.b_id, s.aux_id], &is_nil/1)

  defp op_uses({:gated_group_mean, s}), do: [s.w_id, s.x_id]
  defp op_uses({:bcast_gated_add, s}), do: [s.base_id, s.src_id, s.scale_id]

  defp op_uses({:bcast_gated_add_rms_norm, s}),
    do: Enum.reject([s.base_id, s.src_id, s.scale_id, s.gamma_id], &is_nil/1)

  defp op_uses({:quant_dequant, s}), do: Enum.reject([s.w_id, s.s_id, s.b_id], &is_nil/1)
  defp op_uses({:gemm, s}), do: Enum.reject([s.a_id, s.b_id, s.res_id], &is_nil/1)
  defp op_uses({:gemm_mixed, s}), do: Enum.reject([s.a_id, s.b_id, s.res_id], &is_nil/1)
  defp op_uses({:top_k_norm, s}), do: [s.in_id]

  defp op_uses({:weighted_combine, s}),
    do: Enum.reject([s.x_id, s.w_id, s.res_id, Map.get(s, :res_gate_id)], &is_nil/1)

  defp op_uses({:gather_qmm, s}),
    do: Enum.reject([s.x_id, s.w_id, s.s_id, s.b_id, s.rhs_idx_id, s.lhs_idx_id], &is_nil/1)

  defp op_uses({:gather_qmm_glu, s}) do
    Enum.reject(
      [
        s.x_id,
        s.gate_w_id,
        s.gate_s_id,
        s.gate_b_id,
        s.up_w_id,
        s.up_s_id,
        s.up_b_id,
        s.rhs_idx_id
      ],
      &is_nil/1
    )
  end

  defp op_uses({:gather_qmm_combine, s}) do
    Enum.reject(
      [
        s.mid_id,
        s.w_id,
        s.s_id,
        s.b_id,
        s.rhs_idx_id,
        s.w_route_id,
        s.res_id,
        Map.get(s, :res_gate_id)
      ],
      &is_nil/1
    )
  end

  defp op_uses({:moe_route_plan, s}), do: [s.rhs_idx_id]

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

  defp op_uses({:qkv_post_ex, s}) do
    [
      s.q_in_id,
      s.k_in_id,
      s.v_in_id,
      s.k_cache_in_id,
      s.v_cache_in_id,
      s.q_gam_id,
      s.k_gam_id,
      s.pos_id
    ]
    |> Enum.reject(&is_nil/1)
  end

  defp op_uses({:flash_attention, s}),
    do: Enum.reject([s.q_id, s.k_id, s.v_id, s.mask_id], &is_nil/1)

  defp op_uses({:flash_gqa, s}),
    do: Enum.reject([s.q_id, s.k_id, s.v_id, s.pos_id, s.sel_id, s.mask_id, s.gate_id], &is_nil/1)

  defp op_uses({:key_compress_append, s}) do
    [s.raw_k_id, s.k_gam_id, s.pos_id, s.raw_cache_in_id, s.block_cache_in_id]
    |> Enum.reject(&is_nil/1)
  end

  defp op_uses({:block_sparse_select, s}) do
    [s.q_id, s.q_gam_id, s.block_cache_id, s.pos_id]
    |> Enum.reject(&is_nil/1)
  end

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

  defp op_uses({:inplace_elem_binary_group, s}),
    do: Enum.flat_map(s.entries, fn e -> [e.state_in_id, e.rhs_id] end)

  defp op_uses({:causal_depthwise_conv1d, s}),
    do: Enum.reject([s.x_id, s.w_id, s.bias_id, s.mask_id, s.state_in_id], &is_nil/1)

  defp op_uses({:rms_norm_ex, s}),
    do: Enum.reject([s.in_id, s.gamma_id, s.gate_id, s.res_id], &is_nil/1)

  defp op_uses({:gated_delta_step, s}),
    do:
      Enum.reject(
        [
          s.q_id,
          s.k_id,
          s.v_id,
          s.g_or_a_id,
          s.beta_or_b_id,
          s.a_log_id,
          s.dt_bias_id,
          s.mask_id,
          s.state_in_id
        ],
        &is_nil/1
      )

  defp op_uses({:quant_gather_w4, s}), do: [s.ids_id | s.data_ids]

  defp op_uses({:jit, s}), do: s.in_ids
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
            {root, _} = Lower.resolve_alias_chain(raw_nid, aliases)
            Map.update(acc, root, idx, &max(&1, idx))
          end)

        # Also reserve ephemeral split/routing scratch for flash_attention, flash_gqa, parallel arg_reduce, moe_route_plan, and split-K qmm
        d_acc =
          case op do
            {:flash_attention, s} -> Map.put(d_acc, {:fd_tmp, s.id}, idx)
            {:flash_gqa, s} -> Map.put(d_acc, {:fd_gqa_tmp, s.out_id}, idx)
            {:block_sparse_select, s} -> Map.put(d_acc, {:block_score_tmp, s.out_id}, idx)
            {:arg_reduce, s} -> Map.put(d_acc, {:arg_tmp, s.id}, idx)
            {:moe_route_plan, s} -> Map.put(d_acc, {:moe_route_tmp, s.id}, idx)
            {:qmm, s} -> Map.put(d_acc, {:qmm_splitk_tmp, s.out_id}, idx)
            _ -> d_acc
          end

        u_acc =
          case op do
            {:gather_qmm, %{route_id: rid}} when rid != nil ->
              Map.update(u_acc, {:moe_route_tmp, rid}, idx, &max(&1, idx))

            _ ->
              u_acc
          end

        {d_acc, u_acc}
      end)

    defs
    |> Enum.map(fn {key, def_idx} ->
      last_use =
        case key do
          {:fd_tmp, _} -> def_idx
          {:fd_gqa_tmp, _} -> def_idx
          {:block_score_tmp, _} -> def_idx
          {:arg_tmp, _} -> def_idx
          {:qmm_splitk_tmp, _} -> def_idx
          {:moe_route_tmp, _} -> max(def_idx, Map.get(uses, key, def_idx))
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

    # 1. Pre-evaluate dynamic sizes for all scratch keys + FlashDecode/ArgReduce/MoE/Indexer/SplitK plans
    {fa_splits, fd_gqa_splits, arg_splits, moe_routes, block_scores, qmm_splitk} =
      Enum.reduce(plan.ops, {%{}, %{}, %{}, %{}, %{}, %{}}, fn
        {:qmm, s}, {fa_acc, gqa_acc, arg_acc, moe_acc, bs_acc, sk_acc} ->
          m = eval_dim(s.m, dims_tuple)
          n = eval_dim(s.n, dims_tuple)
          k = eval_dim(s.k, dims_tuple)
          {_xr, x_off_expr} = Lower.resolve_alias_chain(s.x_id, plan.aliases)
          {_wr, w_off_expr} = Lower.resolve_alias_chain(s.w_id, plan.aliases)
          x_off = eval_dim(x_off_expr, dims_tuple)
          w_off = eval_dim(w_off_expr, dims_tuple)

          sk_entry =
            if staged_w4_ok? and s.bits == 4 and s.type in [{:bf, 16}, {:f, 16}] and
                 s.group_size == 64 and s.has_bias? and m > 8 and n >= 1 and k >= 2048 and
                 rem(k, 64) == 0 and rem(x_off, 8) == 0 and rem(w_off, 16) == 0 and
                 m <= @max_i32 and n <= @max_i32 and k <= @max_i32 and m * n <= 262_144 do
              base_tgs = ceil_div(n, 64) * ceil_div(m, 64)

              if base_tgs < 32 do
                k_tiles = div(k, 64)
                target_sk = ceil_div(40, max(base_tgs, 1))
                max_sk_k = div(k_tiles, 8)
                max_sk_mem = div(8_388_608, max(m * n * 4, 1))
                sk = min(min(target_sk, 16), min(max_sk_k, max_sk_mem))
                if sk >= 2, do: {sk, sk * m * n * 4}, else: {1, 0}
              else
                {1, 0}
              end
            else
              {1, 0}
            end

          {fa_acc, gqa_acc, arg_acc, moe_acc, bs_acc, Map.put(sk_acc, s.out_id, sk_entry)}

        {:flash_attention, s}, {fa_acc, gqa_acc, arg_acc, moe_acc, bs_acc, sk_acc} ->
          s_q = eval_dim(s.s_q, dims_tuple)
          s_kv = eval_dim(s.s_kv, dims_tuple)
          b = eval_dim(s.b, dims_tuple)

          can_prefill_d256? =
            s.d == 256 and s.type in [{:bf, 16}, {:f, 16}] and prefill_nax_ok? and
              (not s.causal? or s_kv >= s_q) and s_q <= @max_i32 and s_kv <= @max_i32

          use_decode? =
            s_q <= 8 or
              not (s.d in [64, 128] or can_prefill_d256?) or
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

          {Map.put(fa_acc, s.id, {use_decode?, splits, tmp_bytes}), gqa_acc, arg_acc, moe_acc,
           bs_acc, sk_acc}

        {:flash_gqa, s}, {fa_acc, gqa_acc, arg_acc, moe_acc, bs_acc, sk_acc} ->
          b = eval_dim(s.b, dims_tuple)
          s_q = eval_dim(s.s_q, dims_tuple)
          cap = eval_dim(s.capacity, dims_tuple)
          sel_len = eval_dim(s.sel_len, dims_tuple)

          use_prefill_d256? =
            s.d == 256 and s.type in [{:bf, 16}, {:f, 16}] and prefill_nax_ok? and
              not (s.has_mask? and not s.sparse?) and
              s_q > 8 and s_q <= @max_i32 and cap <= @max_i32

          pos_static = eval_dim(s.pos_static, dims_tuple)

          splits =
            if use_prefill_d256?,
              do: 0,
              else: choose_fd_gqa_splits(s, b, s_q, cap, sel_len, pos_static)

          tmp_bytes =
            if splits > 1 and b > 0 and s_q > 0 and cap > 0 do
              rows = b * s.h_q * s_q
              po_len = rows * splits * s.d * 4
              pml_len = rows * splits * 2 * 4
              po_stride = align256(po_len)
              pml_stride = align256(pml_len)
              {po_len, po_stride, pml_len, po_stride + pml_stride}
            else
              {0, 0, 0, 0}
            end

          {fa_acc, Map.put(gqa_acc, s.out_id, {use_prefill_d256?, splits, tmp_bytes}), arg_acc,
           moe_acc, bs_acc, sk_acc}

        {:block_sparse_select, s}, {fa_acc, gqa_acc, arg_acc, moe_acc, bs_acc, sk_acc} ->
          b = eval_dim(s.b, dims_tuple)
          t = eval_dim(s.t, dims_tuple)
          cap = eval_dim(s.capacity, dims_tuple)
          max_blocks = if cap >= s.compress_ratio, do: div(cap, s.compress_ratio), else: 0
          sc_len = if b > 0 and t > 0 and max_blocks > 0, do: b * t * max_blocks * 4, else: 0

          {fa_acc, gqa_acc, arg_acc, moe_acc, Map.put(bs_acc, s.out_id, {max_blocks, sc_len}),
           sk_acc}

        {:arg_reduce, s}, {fa_acc, gqa_acc, arg_acc, moe_acc, bs_acc, sk_acc} ->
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

          {fa_acc, gqa_acc, Map.put(arg_acc, s.id, entry), moe_acc, bs_acc, sk_acc}

        {:moe_route_plan, s}, {fa_acc, gqa_acc, arg_acc, moe_acc, bs_acc, sk_acc} ->
          pairs = eval_dim(s.pairs, dims_tuple)
          e = eval_dim(s.e, dims_tuple)

          eval_t_dims =
            s.t_dims
            |> Enum.map(&eval_dim(&1, dims_tuple))
            |> Enum.filter(&(&1 > 0))

          use_prefill? =
            staged_w4_ok? and e > 0 and e <= 1024 and pairs > 0 and
              if eval_t_dims != [] do
                pairs > 256 or Enum.any?(eval_t_dims, &(ceil_div(pairs, &1) > 8))
              else
                pairs > 64
              end

          entry =
            if use_prefill? do
              bm = s.bm
              max_tiles = div(pairs, bm) + e + 1
              sp_len = pairs * 4
              sp_stride = align256(sp_len)
              td_len = max_tiles * 16
              td_stride = align256(td_len)
              tot = sp_stride + td_stride + 256
              {true, max_tiles, sp_len, sp_stride, td_len, td_stride, tot}
            else
              {false, 0, 0, 0, 0, 0, 0}
            end

          {fa_acc, gqa_acc, arg_acc, Map.put(moe_acc, s.id, entry), bs_acc, sk_acc}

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

            {:fd_gqa_tmp, oid} ->
              {_, _, {_, _, _, tot}} = Map.fetch!(fd_gqa_splits, oid)
              tot

            {:block_score_tmp, oid} ->
              {_mb, sc_len} = Map.fetch!(block_scores, oid)
              sc_len

            {:arg_tmp, aid} ->
              {_, _, _, _, tot} = Map.fetch!(arg_splits, aid)
              tot

            {:moe_route_tmp, rid} ->
              {_, _, _, _, _, _, tot} = Map.fetch!(moe_routes, rid)
              tot

            {:qmm_splitk_tmp, oid} ->
              {_sk, tot} = Map.fetch!(qmm_splitk, oid)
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
      fd_gqa_splits: fd_gqa_splits,
      arg_splits: arg_splits,
      moe_routes: moe_routes,
      block_scores: block_scores,
      qmm_splitk: qmm_splitk,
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
      if(Enum.any?(plan.ops, &match?({:arg_reduce, _}, &1)), do: @plan_flag_flush, else: 0) |||
        if(plan_prefers_concurrent?(plan.ops, dims_tuple), do: @plan_flag_concurrent, else: 0)

    hdr =
      <<@plan_magic::unsigned-little-32, @plan_abi::unsigned-little-32,
        u32!(ncmd)::unsigned-little-32, u32!(hdr_flags)::unsigned-little-32,
        u64!(total_scratch)::unsigned-little-64>>

    {:ok, IO.iodata_to_binary([hdr | cmds]), total_scratch}
  end

  defp plan_prefers_concurrent?(ops, dims_tuple) do
    length(ops) >= 4 and
      Enum.any?(ops, fn
        {:qmm, s} -> eval_dim(s.m, dims_tuple) > 8
        {:gemm, s} -> eval_dim(s.m, dims_tuple) > 8
        {:gemm_mixed, s} -> eval_dim(s.m, dims_tuple) > 8
        {:gather_qmm, s} -> eval_dim(s.pairs, dims_tuple) > 8
        {:flash_attention, s} -> eval_dim(s.s_q, dims_tuple) > 8
        {:flash_gqa, s} -> eval_dim(s.s_q, dims_tuple) > 8
        {:gated_delta_step, s} -> eval_dim(s.t, dims_tuple) > 8
        _ -> false
      end)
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
    {root, alias_off_expr} = Lower.resolve_alias_chain(nid, plan.aliases)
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

      case Map.get(ctx.qmm_splitk, s.out_id, {1, 0}) do
        {sk, part_len} when sk >= 2 and part_len > 0 ->
          {part_off, _cap} = Map.fetch!(ctx.scratch, {:qmm_splitk_tmp, s.out_id})
          part_w = make_arg(@space_scratch, @arg_write, 0, part_off, part_len)
          part_r = make_arg(@space_scratch, @arg_read, 0, part_off, part_len)

          {part_kid, red_kid, red_inpl} =
            case s.type do
              {:bf, 16} ->
                {@k_qmm_w4_nax_staged64_part_bf16, @k_splitk_reduce_bf16,
                 @k_splitk_reduce_bf16_inplace}

              {:f, 16} ->
                {@k_qmm_w4_nax_staged64_part_f16, @k_splitk_reduce_f16,
                 @k_splitk_reduce_f16_inplace}
            end

          part_args = [
            x_arg,
            resolve_buf(s.w_id, @arg_read, ctx),
            resolve_buf(s.s_id, @arg_read, ctx),
            resolve_buf(s.b_id, @arg_read, ctx),
            part_w
          ]

          part_params =
            <<u32!(m)::unsigned-little-32, u32!(n)::unsigned-little-32,
              u32!(k)::unsigned-little-32, 64::unsigned-little-32, 1::unsigned-little-32,
              0::unsigned-little-32, u32!(sk)::unsigned-little-32, 0::unsigned-little-32>>

          part_cmd =
            pack_cmd(
              part_kid,
              @no_inplace,
              @no_alias,
              @no_alias,
              0,
              {ceil_div(n, 64), ceil_div(m, 64), sk},
              {32, 4, 1},
              part_args,
              part_params
            )

          total_elems = u32!(m * n)
          red_gx = ceil_div(ceil_div(total_elems, 4), 256)
          red_args = [part_r, res_arg, out_arg]

          red_params =
            <<total_elems::unsigned-little-32, u32!(sk)::unsigned-little-32,
              bool_u32(has_res?)::unsigned-little-32, 0::unsigned-little-32,
              0::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32,
              0::unsigned-little-32>>

          red_cmd =
            if has_res? do
              pack_cmd(
                red_kid,
                red_inpl,
                1,
                2,
                @flag_null_alias_a_on_inpl,
                {red_gx, 1, 1},
                {256, 1, 1},
                red_args,
                red_params
              )
            else
              pack_cmd(
                red_kid,
                @no_inplace,
                @no_alias,
                @no_alias,
                0,
                {red_gx, 1, 1},
                {256, 1, 1},
                red_args,
                red_params
              )
            end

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
  end

  defp encode_op({:qmm_fused, s}, ctx) do
    n = eval_dim(s.n, ctx.dims)
    k = eval_dim(s.k, ctx.dims)
    w_rows = eval_dim(s.w_rows, ctx.dims)

    if n <= 0 or k <= 0 do
      []
    else
      x_arg = resolve_buf(s.x_id, @arg_read, ctx)
      has_gamma? = s.gamma_id != nil
      gamma_arg = if(has_gamma?, do: resolve_buf(s.gamma_id, @arg_read, ctx), else: null_arg())

      if rem(arg_offset(x_arg), 8) != 0 or (has_gamma? and rem(arg_offset(gamma_arg), 8) != 0) do
        throw(:metal4_encode_unsupported)
      end

      {kid, rpt} =
        case {s.mode, s.type} do
          {:rms, {:bf, 16}} -> {@k_qmm_w4_gemv_g64_rms_bf16, 2}
          {:rms, {:f, 16}} -> {@k_qmm_w4_gemv_g64_rms_f16, 2}
          {:swiglu, {:bf, 16}} -> {@k_qmm_w4_gemv_g64_swiglu_bf16, 1}
          {:swiglu, {:f, 16}} -> {@k_qmm_w4_gemv_g64_swiglu_f16, 1}
          {:rms_swiglu, {:bf, 16}} -> {@k_qmm_w4_gemv_g64_rms_swiglu_bf16, 1}
          {:rms_swiglu, {:f, 16}} -> {@k_qmm_w4_gemv_g64_rms_swiglu_f16, 1}
        end

      args = [
        x_arg,
        gamma_arg,
        resolve_buf(s.w_id, @arg_read, ctx),
        resolve_buf(s.s_id, @arg_read, ctx),
        if(s.b_id, do: resolve_buf(s.b_id, @arg_read, ctx), else: null_arg()),
        resolve_buf(s.out_id, @arg_write, ctx)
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
    end
  end

  defp encode_op({:qmm_shortk8_gmix, s}, ctx) do
    n_out = eval_dim(s.n_out, ctx.dims)
    k = eval_dim(s.k, ctx.dims)
    g = eval_dim(s.g, ctx.dims)

    if n_out <= 0 or k <= 0 or g <= 0 do
      []
    else
      kid =
        case s.type do
          {:bf, 16} -> @k_qmm_w4_gemv_shortk8_gmix_bf16
          {:f, 16} -> @k_qmm_w4_gemv_shortk8_gmix_f16
        end

      w_arg = resolve_buf(s.w_id, @arg_read, ctx)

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
        resolve_buf(s.x_id, @arg_read, ctx),
        w_arg,
        resolve_buf(s.s_id, @arg_read, ctx),
        if(s.has_bias?, do: resolve_buf(s.b_id, @arg_read, ctx), else: null_arg()),
        resolve_buf(s.aux_id, @arg_read, ctx),
        resolve_buf(s.out_id, @arg_write, ctx)
      ]

      params =
        <<u32!(n_out)::unsigned-little-32, u32!(k)::unsigned-little-32,
          u32!(g)::unsigned-little-32, u32!(s.x_off)::unsigned-little-32,
          bool_u32(s.has_bias?)::unsigned-little-32, u32!(flags)::unsigned-little-32,
          pro_div_u32::unsigned-little-32, out_div_u32::unsigned-little-32>>

      [
        pack_cmd(
          kid,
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
    end
  end

  defp encode_op({:gated_group_mean, s}, ctx) do
    m = eval_dim(s.m, ctx.dims)
    g = eval_dim(s.g, ctx.dims)
    d = eval_dim(s.d, ctx.dims)

    if m <= 0 or g <= 0 or d <= 0 do
      []
    else
      kid =
        case s.type do
          {:bf, 16} -> @k_gated_group_mean_bf16
          {:f, 16} -> @k_gated_group_mean_f16
          {:f, 32} -> @k_gated_group_mean_f32
        end

      flags = bit(s.round_inter?, 0) ||| bit(s.out_mean?, 1)
      out_div_u32 = if s.out_mean?, do: f32_bits(g * 1.0), else: 0
      gx = ceil_div(ceil_div(d, 4), 128)
      gy = min(m, 65_535)

      args = [
        resolve_buf(s.w_id, @arg_read, ctx),
        resolve_buf(s.x_id, @arg_read, ctx),
        resolve_buf(s.out_id, @arg_write, ctx)
      ]

      params =
        <<u32!(m)::unsigned-little-32, u32!(g)::unsigned-little-32, u32!(d)::unsigned-little-32,
          u32!(flags)::unsigned-little-32, out_div_u32::unsigned-little-32, 0::unsigned-little-32,
          0::unsigned-little-32, 0::unsigned-little-32>>

      [
        pack_cmd(
          kid,
          @no_inplace,
          @no_alias,
          @no_alias,
          0,
          {gx, gy, 1},
          {128, 1, 1},
          args,
          params
        )
      ]
    end
  end

  defp encode_op({:bcast_gated_add, s}, ctx) do
    m = eval_dim(s.m, ctx.dims)
    g = eval_dim(s.g, ctx.dims)
    d = eval_dim(s.d, ctx.dims)

    if m <= 0 or g <= 0 or d <= 0 do
      []
    else
      {kid, kid_inpl} =
        case s.type do
          {:bf, 16} -> {@k_bcast_gated_add_bf16, @k_bcast_gated_add_bf16_inplace}
          {:f, 16} -> {@k_bcast_gated_add_f16, @k_bcast_gated_add_f16_inplace}
          {:f, 32} -> {@k_bcast_gated_add_f32, @k_bcast_gated_add_f32_inplace}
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
        resolve_buf(s.base_id, @arg_read, ctx),
        resolve_buf(s.src_id, @arg_read, ctx),
        resolve_buf(s.scale_id, @arg_read, ctx),
        resolve_buf(s.out_id, @arg_rw, ctx)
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
          @flag_null_alias_a_on_inpl,
          {gx, gy, 1},
          {128, 1, 1},
          args,
          params
        )
      ]
    end
  end

  defp encode_op({:bcast_gated_add_rms_norm, s}, ctx) do
    m = eval_dim(s.m, ctx.dims)
    g = eval_dim(s.g, ctx.dims)
    d = eval_dim(s.d, ctx.dims)

    cond do
      m <= 0 or g <= 0 or d <= 0 ->
        []

      m * g * 256 > @max_u32 ->
        encode_op({:bcast_gated_add, s.orig_bga}, ctx) ++
          encode_op({:rms_norm_ex, s.orig_rne}, ctx)

      true ->
        {kid, kid_inpl} =
          case s.type do
            {:bf, 16} ->
              {@k_bcast_gated_add_rms_norm_bf16, @k_bcast_gated_add_rms_norm_bf16_inplace}

            {:f, 16} ->
              {@k_bcast_gated_add_rms_norm_f16, @k_bcast_gated_add_rms_norm_f16_inplace}

            {:f, 32} ->
              {@k_bcast_gated_add_rms_norm_f32, @k_bcast_gated_add_rms_norm_f32_inplace}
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
          resolve_buf(s.base_id, @arg_read, ctx),
          resolve_buf(s.src_id, @arg_read, ctx),
          resolve_buf(s.scale_id, @arg_read, ctx),
          if(has_gamma?, do: resolve_buf(s.gamma_id, @arg_read, ctx), else: null_arg()),
          resolve_buf(s.h_out_id, @arg_rw, ctx),
          resolve_buf(s.norm_out_id, @arg_write, ctx)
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
            @flag_null_alias_a_on_inpl,
            {u32!(m * g), 1, 1},
            {256, 1, 1},
            args,
            params
          )
        ]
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
        {kid, kid_inpl, bm, bn} = select_gemm_kernel(s.type, s.trans_b?)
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
  end

  defp encode_op({:gemm_mixed, s}, ctx) do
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

      flags =
        bit(x_is_f32?, 0) |||
          bit(s.trans_b?, 1) |||
          bit(has_res?, 2) |||
          bit(out_is_half?, 3) |||
          bit(w_is_f16?, 4)

      {kid, grid, tg} =
        if use_gemv? do
          if m == 1 and n <= 512 and k >= 1024 do
            {@k_bf16_gemv_f32, {n, 1, batch}, {128, 1, 1}}
          else
            {@k_bf16_gemv_f32, {ceil_div(n, 2), 1, batch}, {64, 1, 1}}
          end
        else
          _ = i32_nonneg!(m)
          _ = i32_nonneg!(n)
          _ = i32_nonneg!(k)
          {@k_bf16_gemm_f32, {ceil_div(n, 32), ceil_div(m, 32), batch}, {128, 1, 1}}
        end

      args = [
        if(k > 0, do: resolve_buf(s.a_id, @arg_read, ctx), else: null_arg()),
        if(k > 0, do: resolve_buf(s.b_id, @arg_read, ctx), else: null_arg()),
        if(has_res?, do: resolve_buf(s.res_id, @arg_read, ctx), else: null_arg()),
        resolve_buf(s.out_id, @arg_write, ctx)
      ]

      params =
        <<u32!(m)::unsigned-little-32, u32!(n)::unsigned-little-32, u32!(k)::unsigned-little-32,
          u32!(flags)::unsigned-little-32, u32!(batch)::unsigned-little-32,
          u32!(m * k)::unsigned-little-32, u32!(k * n)::unsigned-little-32,
          u32!(m * n)::unsigned-little-32>>

      [pack_cmd(kid, @no_inplace, @no_alias, @no_alias, 0, grid, tg, args, params)]
    end
  end

  defp encode_op({:top_k_norm, s}, ctx) do
    rows = eval_dim(s.rows, ctx.dims)
    cols = eval_dim(s.cols, ctx.dims)
    k = eval_dim(s.k, ctx.dims)

    if rows <= 0 or k <= 0 do
      []
    else
      if cols < k or k > 32 or rows > @max_i32 or cols > @max_i32 do
        throw(:metal4_encode_unsupported)
      end

      kid =
        case s.in_type do
          {:f, 32} -> @k_top_k_norm_f32
          {:bf, 16} -> @k_top_k_norm_bf16
          {:f, 16} -> @k_top_k_norm_f16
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
        resolve_buf(s.in_id, @arg_read, ctx),
        resolve_buf(s.val_id, @arg_write, ctx),
        resolve_buf(s.idx_id, @arg_write, ctx)
      ]

      params =
        <<u32!(rows)::unsigned-little-32, u32!(cols)::unsigned-little-32,
          u32!(k)::unsigned-little-32, u32!(s.norm_mode)::unsigned-little-32,
          u32!(s.val_dtype)::unsigned-little-32, u32!(s.idx_dtype)::unsigned-little-32,
          0::unsigned-little-32, 0::unsigned-little-32>>

      [
        pack_cmd(
          kid,
          @no_inplace,
          @no_alias,
          @no_alias,
          0,
          {gx, 1, 1},
          {tg_x, 1, 1},
          args,
          params
        )
      ]
    end
  end

  defp encode_op({:weighted_combine, s}, ctx) do
    m_outer = eval_dim(s.m_outer, ctx.dims)
    k = eval_dim(s.k, ctx.dims)
    d = eval_dim(s.d, ctx.dims)

    if m_outer <= 0 or d <= 0 do
      []
    else
      if k < 0 or m_outer > @max_i32 or k > @max_i32 or d > @max_i32 do
        throw(:metal4_encode_unsupported)
      end

      {kid, kid_inpl} =
        case s.type do
          {:bf, 16} -> {@k_weighted_combine_bf16, @k_weighted_combine_bf16_inplace}
          {:f, 16} -> {@k_weighted_combine_f16, @k_weighted_combine_f16_inplace}
          {:f, 32} -> {@k_weighted_combine_f32, @k_weighted_combine_f32_inplace}
        end

      has_res? = s.res_id != nil
      can_inplace? = has_res? and s.res_type == s.type
      rg_flags = pack_res_gate_flags(s)
      has_rg? = Map.get(s, :res_gate_mode, :none) != :none
      gx = ceil_div(ceil_div(d, 4), 128)
      gy = min(m_outer, 65_535)

      args = [
        if(k > 0, do: resolve_buf(s.x_id, @arg_read, ctx), else: null_arg()),
        if(k > 0, do: resolve_buf(s.w_id, @arg_read, ctx), else: null_arg()),
        if(has_res?, do: resolve_buf(s.res_id, @arg_read, ctx), else: null_arg()),
        resolve_buf(s.out_id, if(can_inplace?, do: @arg_rw, else: @arg_write), ctx),
        if(has_rg?, do: resolve_buf(s.res_gate_id, @arg_read, ctx), else: null_arg())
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
            @flag_null_alias_a_on_inpl,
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
            @no_inplace,
            @no_alias,
            @no_alias,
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

  defp encode_op({:qkv_post_ex, s}, ctx) do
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

      if t > cap or (s.pos_id == nil and (pos_static < 0 or pos_static + t > cap)) do
        throw(:metal4_encode_unsupported)
      end

      kid =
        case s.type do
          {:bf, 16} -> @k_qkv_post_ex_bf16
          {:f, 16} -> @k_qkv_post_ex_f16
          {:f, 32} -> @k_qkv_post_ex_f32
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
          bit(s.traditional?, 12)

      log2_theta_bits = if s.rotary_dim > 0, do: f32_bits(:math.log2(s.rope_theta)), else: 0
      rope_scale_bits = if s.rotary_dim > 0, do: f32_bits(s.rope_scale), else: 0

      args = [
        resolve_buf(s.q_in_id, @arg_read, ctx),
        resolve_buf(s.k_in_id, @arg_read, ctx),
        resolve_buf(s.v_in_id, @arg_read, ctx),
        if(has_q_gam?, do: resolve_buf(s.q_gam_id, @arg_read, ctx), else: null_arg()),
        if(has_k_gam?, do: resolve_buf(s.k_gam_id, @arg_read, ctx), else: null_arg()),
        if(has_pos_buf?, do: resolve_buf(s.pos_id, @arg_read, ctx), else: null_arg()),
        resolve_buf(s.q_out_id, @arg_write, ctx),
        if(s.has_gate?, do: resolve_buf(s.gate_out_id, @arg_write, ctx), else: null_arg()),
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
        pack_cmd(kid, @no_inplace, @no_alias, @no_alias, 0, {gx, 1, 1}, {128, 1, 1}, args, params)

      copy_cmds ++ [cmd]
    end
  end

  defp encode_op({:key_compress_append, s}, ctx) do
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

      if t > cap or (s.pos_id == nil and (pos_static < 0 or pos_static + t > cap)) do
        throw(:metal4_encode_unsupported)
      end

      kid =
        case s.type do
          {:bf, 16} -> @k_key_compress_append_bf16
          {:f, 16} -> @k_key_compress_append_f16
          {:f, 32} -> @k_key_compress_append_f32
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
          bit(s.traditional?, 6)

      eps_bits = if s.k_norm?, do: f32_bits(s.eps), else: 0
      gshift_bits = if s.k_norm?, do: f32_bits(s.gamma_shift), else: 0
      log2_theta_bits = if s.rotary_dim > 0, do: f32_bits(:math.log2(s.rope_theta)), else: 0
      rope_scale_bits = if s.rotary_dim > 0, do: f32_bits(s.rope_scale), else: 0

      args = [
        resolve_buf(s.raw_k_id, @arg_read, ctx),
        if(has_gam?, do: resolve_buf(s.k_gam_id, @arg_read, ctx), else: null_arg()),
        if(has_pos_buf?, do: resolve_buf(s.pos_id, @arg_read, ctx), else: null_arg()),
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
        pack_cmd(kid, @no_inplace, @no_alias, @no_alias, 0, {bt, 1, 1}, {32, 1, 1}, args, params)

      copy_cmds ++ [cmd]
    end
  end

  defp encode_op({:block_sparse_select, s}, ctx) do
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
        sc_w = make_arg(@space_scratch, @arg_write, 0, sc_base, sc_len)
        sc_r = make_arg(@space_scratch, @arg_read, 0, sc_base, sc_len)

        score_kid =
          case s.type do
            {:bf, 16} -> @k_block_score_relu_bf16
            {:f, 16} -> @k_block_score_relu_f16
            {:f, 32} -> @k_block_score_relu_f32
          end

        has_gam? = s.q_gam_id != nil
        has_pos_buf? = s.pos_id != nil
        pos_arg = if(has_pos_buf?, do: resolve_buf(s.pos_id, @arg_read, ctx), else: null_arg())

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
          resolve_buf(s.q_id, @arg_read, ctx),
          if(has_gam?, do: resolve_buf(s.q_gam_id, @arg_read, ctx), else: null_arg()),
          resolve_buf(s.block_cache_id, @arg_read, ctx),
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
          resolve_buf(s.out_id, @arg_write, ctx)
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
            @no_inplace,
            @no_alias,
            @no_alias,
            0,
            {gx_score, bt, 1},
            {128, 1, 1},
            score_args,
            score_params
          ),
          pack_cmd(
            @k_topk_select_large_f32,
            @no_inplace,
            @no_alias,
            @no_alias,
            0,
            {bt, 1, 1},
            {256, 1, 1},
            topk_args,
            topk_params
          )
        ]
    end
  end

  defp encode_op({:flash_gqa, s}, ctx) do
    b = eval_dim(s.b, ctx.dims)
    s_q = eval_dim(s.s_q, ctx.dims)
    cap = eval_dim(s.capacity, ctx.dims)
    sel_len = eval_dim(s.sel_len, ctx.dims)
    pos_static = eval_dim(s.pos_static, ctx.dims)

    cond do
      b <= 0 or s_q <= 0 ->
        []

      cap <= 0 or cap > @max_i32 or (s.sparse? and (sel_len <= 0 or sel_len > @max_i32)) or
          (not s.has_pos_buf? and pos_static < 0) ->
        throw(:metal4_encode_unsupported)

      true ->
        {use_prefill_d256?, splits, {po_len, po_stride, pml_len, _tot}} =
          Map.fetch!(ctx.fd_gqa_splits, s.out_id)

        flags =
          bit(s.q_bshd?, 0) |||
            bit(s.kv_bshd?, 1) |||
            bit(s.causal?, 2) |||
            bit(s.has_pos_buf?, 3) |||
            bit(s.has_pos_buf? and s.pos_is_s32?, 4) |||
            bit(s.sparse?, 5) |||
            bit(s.has_gate?, 6) |||
            bit(s.has_gate? and s.gate_native?, 7) |||
            bit(s.has_mask?, 8) |||
            bit(s.has_mask? and s.mask_batched?, 9) |||
            bit(s.zero_on_empty?, 10) |||
            bit(s.has_vis_pos?, 11)

        pos_arg = if(s.has_pos_buf?, do: resolve_buf(s.pos_id, @arg_read, ctx), else: null_arg())

        sel_or_mask_arg =
          cond do
            s.sparse? -> resolve_buf(s.sel_id, @arg_read, ctx)
            s.has_mask? -> resolve_buf(s.mask_id, @arg_read, ctx)
            true -> null_arg()
          end

        gate_arg = if(s.has_gate?, do: resolve_buf(s.gate_id, @arg_read, ctx), else: null_arg())

        if use_prefill_d256? do
          kid =
            case s.type do
              {:bf, 16} -> @k_flash_prefill_d256_bf16
              {:f, 16} -> @k_flash_prefill_d256_f16
            end

          args = [
            resolve_buf(s.q_id, @arg_read, ctx),
            resolve_buf(s.k_id, @arg_read, ctx),
            resolve_buf(s.v_id, @arg_read, ctx),
            pos_arg,
            sel_or_mask_arg,
            gate_arg,
            resolve_buf(s.out_id, @arg_write, ctx)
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

          [pack_cmd(kid, @no_inplace, @no_alias, @no_alias, 0, grid, {128, 1, 1}, args, params)]
        else
          {k_split, k_comb} =
            case s.type do
              {:bf, 16} -> {@k_flash_decode_gqa_bf16, @k_flash_decode_gqa_combine_bf16}
              {:f, 16} -> {@k_flash_decode_gqa_f16, @k_flash_decode_gqa_combine_f16}
              {:f, 32} -> {@k_flash_decode_gqa_f32, @k_flash_decode_gqa_combine_f32}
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
              resolve_buf(s.q_id, @arg_read, ctx),
              resolve_buf(s.k_id, @arg_read, ctx),
              resolve_buf(s.v_id, @arg_read, ctx),
              pos_arg,
              sel_or_mask_arg,
              gate_arg,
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
            {tmp_base, _} = Map.fetch!(ctx.scratch, {:fd_gqa_tmp, s.out_id})
            part_o_w = make_arg(@space_scratch, @arg_write, 0, tmp_base, po_len)
            part_ml_w = make_arg(@space_scratch, @arg_write, 0, tmp_base + po_stride, pml_len)
            part_o_r = make_arg(@space_scratch, @arg_read, 0, tmp_base, po_len)
            part_ml_r = make_arg(@space_scratch, @arg_read, 0, tmp_base + po_stride, pml_len)

            split_args = [
              resolve_buf(s.q_id, @arg_read, ctx),
              resolve_buf(s.k_id, @arg_read, ctx),
              resolve_buf(s.v_id, @arg_read, ctx),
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
              resolve_buf(s.out_id, @arg_write, ctx)
            ]

            total_rows = u32!(b * s.h_q * s_q)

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
                {128, 1, 1},
                comb_args,
                params
              )
            ]
          end
        end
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
          @flag_null_alias_a_on_inpl,
          {gx, 1, 1},
          {256, 1, 1},
          args,
          params
        )
      ]
    end
  end

  defp encode_op({:inplace_elem_binary_group, s}, ctx) do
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
              {:bf, 16} -> @k_elem_binary_bf16_inplace
              {:f, 16} -> @k_elem_binary_f16_inplace
              {:f, 32} -> @k_elem_binary_f32_inplace
            end

          args = [
            null_arg(),
            resolve_buf(e.rhs_id, @arg_read, ctx),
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
      end)

    copy_cmds ++ update_cmds
  end

  defp encode_op({:causal_depthwise_conv1d, s}, ctx) do
    b = eval_dim(s.b, ctx.dims)
    t = eval_dim(s.t, ctx.dims)
    c = eval_dim(s.c, ctx.dims)

    copy_cmds =
      if s.state_rows > 0 do
        encode_state_init_copies([{s.state_in_id, s.state_out_id, s.state_bytes}], ctx)
      else
        []
      end

    if b <= 0 or t <= 0 or c <= 0 do
      copy_cmds
    else
      kid =
        case s.type do
          {:bf, 16} -> @k_causal_depthwise_conv1d_bf16
          {:f, 16} -> @k_causal_depthwise_conv1d_f16
          {:f, 32} -> @k_causal_depthwise_conv1d_f32
        end

      has_bias? = s.bias_id != nil
      has_mask? = s.mask_id != nil

      if has_mask? and (s.dil > 1024 or t * s.state_rows > 4_194_304) do
        throw(:metal4_encode_unsupported)
      end

      flags =
        bit(s.apply_silu?, 0) |||
          bit(has_bias?, 1) |||
          bit(has_mask?, 2) |||
          bit(s.round_conv?, 3)

      state_arg =
        if s.state_rows > 0 do
          resolve_state_rw_arg(s.state_out_id, ctx)
        else
          null_arg()
        end

      args = [
        resolve_buf(s.x_id, @arg_read, ctx),
        resolve_buf(s.w_id, @arg_read, ctx),
        if(has_bias?, do: resolve_buf(s.bias_id, @arg_read, ctx), else: null_arg()),
        if(has_mask?, do: resolve_buf(s.mask_id, @arg_read, ctx), else: null_arg()),
        state_arg,
        resolve_buf(s.y_id, @arg_write, ctx)
      ]

      params =
        <<u32!(b)::unsigned-little-32, u32!(t)::unsigned-little-32, u32!(c)::unsigned-little-32,
          u32!(s.ksz)::unsigned-little-32, u32!(s.dil)::unsigned-little-32,
          u32!(flags)::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32,
          0::unsigned-little-32, u32!(s.state_rows)::unsigned-little-32, 0::unsigned-little-32,
          0::unsigned-little-32>>

      gx = ceil_div(u32!(b * c), 256)

      conv_cmd =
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

      copy_cmds ++ [conv_cmd]
    end
  end

  defp encode_op({:rms_norm_ex, s}, ctx) do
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
          {:bf, 16} -> {@k_rms_norm_ex_bf16, @k_rms_norm_ex_bf16_inplace}
          {:f, 16} -> {@k_rms_norm_ex_f16, @k_rms_norm_ex_f16_inplace}
          {:f, 32} -> {@k_rms_norm_ex_f32, @k_rms_norm_ex_f32_inplace}
        end

      flags =
        bit(has_gamma?, 0) |||
          bit(s.cast_before_gamma?, 1) |||
          bit(s.round_shift?, 2) |||
          bit(has_preadd?, 3) |||
          bit(s.round_preadd?, 4) |||
          bit(s.round_before_gate?, 5)

      args = [
        resolve_buf(s.in_id, @arg_read, ctx),
        if(has_gamma?, do: resolve_buf(s.gamma_id, @arg_read, ctx), else: null_arg()),
        if(has_gate?, do: resolve_buf(s.gate_id, @arg_read, ctx), else: null_arg()),
        if(has_preadd?, do: resolve_buf(s.res_id, @arg_read, ctx), else: null_arg()),
        resolve_buf(s.out_id, @arg_rw, ctx)
      ]

      params =
        <<u32!(rows)::unsigned-little-32, u32!(cols)::unsigned-little-32,
          u32!(gsz)::unsigned-little-32, u32!(gamma_groups)::unsigned-little-32,
          u32!(flags)::unsigned-little-32, u32!(s.gate_act)::unsigned-little-32,
          f32_bits(s.eps)::unsigned-little-32, f32_bits(gsz * 1.0)::unsigned-little-32,
          f32_bits(s.gamma_shift)::unsigned-little-32, 0::unsigned-little-32,
          0::unsigned-little-32, 0::unsigned-little-32>>

      tg_x = if gsz <= 128, do: 32, else: 256

      [
        pack_cmd(
          kid,
          kid_inpl,
          0,
          4,
          @flag_null_alias_a_on_inpl,
          {total_groups, 1, 1},
          {tg_x, 1, 1},
          args,
          params
        )
      ]
    end
  end

  defp encode_op({:gated_delta_step, s}, ctx) do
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
      # Decode (T < 4) is DRAM-bandwidth bound on state_rw: 1 SG/row coalesced float4
      # reads 4 cache lines/SG instead of 32 strided lines. Prefill (T >= 4) is register-
      # compute bound and packs 8 rows/SG (32 f32 state regs/lane).
      packed? = t >= 4 and dk == 128 and rem(dv, 8) == 0 and not has_mask?

      kid =
        case {packed?, s.type} do
          {true, {:bf, 16}} -> @k_gated_delta_packed_bf16
          {true, {:f, 16}} -> @k_gated_delta_packed_f16
          {true, {:f, 32}} -> @k_gated_delta_packed_f32
          {false, {:bf, 16}} -> @k_gated_delta_step_bf16
          {false, {:f, 16}} -> @k_gated_delta_step_f16
          {false, {:f, 32}} -> @k_gated_delta_step_f32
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
          bit(s.alog_is_f32?, 4) |||
          bit(has_mask?, 5) |||
          bit(packed?, 6)

      args = [
        resolve_buf(s.q_id, @arg_read, ctx),
        resolve_buf(s.k_id, @arg_read, ctx),
        resolve_buf(s.v_id, @arg_read, ctx),
        resolve_buf(s.g_or_a_id, @arg_read, ctx),
        resolve_buf(s.beta_or_b_id, @arg_read, ctx),
        if(s.a_log_id, do: resolve_buf(s.a_log_id, @arg_read, ctx), else: null_arg()),
        if(s.dt_bias_id, do: resolve_buf(s.dt_bias_id, @arg_read, ctx), else: null_arg()),
        if(has_mask?, do: resolve_buf(s.mask_id, @arg_read, ctx), else: null_arg()),
        resolve_state_rw_arg(s.state_out_id, ctx),
        resolve_buf(s.y_id, @arg_write, ctx)
      ]

      params =
        <<u32!(b)::unsigned-little-32, u32!(t)::unsigned-little-32, u32!(hk)::unsigned-little-32,
          u32!(hv)::unsigned-little-32, u32!(dk)::unsigned-little-32,
          u32!(dv)::unsigned-little-32, u32!(flags)::unsigned-little-32,
          qk_rms_eps_u32::unsigned-little-32, q_scale_u32::unsigned-little-32,
          k_scale_u32::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32>>

      bhv = u32!(b * hv)

      {gx, tg_x} =
        if packed? do
          {ceil_div(div(dv, 8), 2), 64}
        else
          {ceil_div(dv, 4), 128}
        end

      gd_cmd =
        pack_cmd(
          kid,
          @no_inplace,
          @no_alias,
          @no_alias,
          0,
          {gx, bhv, 1},
          {tg_x, 1, 1},
          args,
          params
        )

      copy_cmds ++ [gd_cmd]
    end
  end

  defp encode_op({:moe_route_plan, s}, ctx) do
    case Map.fetch!(ctx.moe_routes, s.id) do
      {false, _, _, _, _, _, _} ->
        []

      {true, max_tiles, sp_len, sp_stride, td_len, td_stride, _tot} ->
        pairs = eval_dim(s.pairs, ctx.dims)
        e = eval_dim(s.e, ctx.dims)
        {base, _} = Map.fetch!(ctx.scratch, {:moe_route_tmp, s.id})
        sp_w = make_arg(@space_scratch, @arg_write, 0, base, sp_len)
        td_w = make_arg(@space_scratch, @arg_write, 0, base + sp_stride, td_len)
        nt_w = make_arg(@space_scratch, @arg_write, 0, base + sp_stride + td_stride, 4)

        args = [
          resolve_buf(s.rhs_idx_id, @arg_read, ctx),
          sp_w,
          td_w,
          nt_w
        ]

        params =
          <<u32!(pairs)::unsigned-little-32, u32!(e)::unsigned-little-32,
            u32!(s.bm)::unsigned-little-32, u32!(max_tiles)::unsigned-little-32,
            bool_u32(s.rhs_idx_is_s32?)::unsigned-little-32, 0::unsigned-little-32,
            0::unsigned-little-32, 0::unsigned-little-32>>

        [
          pack_cmd(
            @k_moe_route_plan,
            @no_inplace,
            @no_alias,
            @no_alias,
            0,
            {1, 1, 1},
            {256, 1, 1},
            args,
            params
          )
        ]
    end
  end

  defp encode_op({:gather_qmm, s}, ctx) do
    pairs = eval_dim(s.pairs, ctx.dims)
    e = eval_dim(s.e, ctx.dims)
    n = eval_dim(s.n, ctx.dims)
    k = eval_dim(s.k, ctx.dims)
    m_lhs = eval_dim(s.m_lhs, ctx.dims)
    t_dim = eval_dim(s.t_dim, ctx.dims)
    route_entry = Map.get(ctx.moe_routes, Map.get(s, :route_id))

    cond do
      pairs <= 0 or n <= 0 ->
        []

      e <= 0 or k <= 0 or rem(k, 64) != 0 or m_lhs <= 0 ->
        throw(:metal4_encode_unsupported)

      s.x_mode == :broadcast_t and t_dim <= 0 ->
        throw(:metal4_encode_unsupported)

      match?({true, _, _, _, _, _, _}, route_entry) ->
        {true, max_tiles, sp_len, sp_stride, td_len, td_stride, _tot} = route_entry

        kid =
          case s.type do
            {:bf, 16} -> @k_gather_qmm_w4g64_expert_bf16
            {:f, 16} -> @k_gather_qmm_w4g64_expert_f16
          end

        w_arg = resolve_buf(s.w_id, @arg_read, ctx)

        if rem(arg_offset(w_arg), 16) != 0 do
          throw(:metal4_encode_unsupported)
        end

        {base, _} = Map.fetch!(ctx.scratch, {:moe_route_tmp, s.route_id})
        sp_r = make_arg(@space_scratch, @arg_read, 0, base, sp_len)
        td_r = make_arg(@space_scratch, @arg_read, 0, base + sp_stride, td_len)
        nt_r = make_arg(@space_scratch, @arg_read, 0, base + sp_stride + td_stride, 4)

        x_mode_code =
          case s.x_mode do
            :broadcast_t -> 0
            :per_pair -> 1
            :lhs_indexed -> 2
          end

        args = [
          resolve_buf(s.x_id, @arg_read, ctx),
          w_arg,
          resolve_buf(s.s_id, @arg_read, ctx),
          if(s.has_bias?, do: resolve_buf(s.b_id, @arg_read, ctx), else: null_arg()),
          sp_r,
          td_r,
          nt_r,
          if(s.x_mode == :lhs_indexed,
            do: resolve_buf(s.lhs_idx_id, @arg_read, ctx),
            else: null_arg()
          ),
          resolve_buf(s.out_id, @arg_write, ctx)
        ]

        params =
          <<u32!(pairs)::unsigned-little-32, u32!(e)::unsigned-little-32,
            u32!(n)::unsigned-little-32, u32!(k)::unsigned-little-32,
            u32!(m_lhs)::unsigned-little-32, u32!(max(t_dim, 1))::unsigned-little-32,
            u32!(x_mode_code)::unsigned-little-32, bool_u32(s.has_bias?)::unsigned-little-32,
            bool_u32(s.lhs_idx_is_s32?)::unsigned-little-32, 32::unsigned-little-32,
            u32!(max_tiles)::unsigned-little-32, 0::unsigned-little-32>>

        [
          pack_cmd(
            kid,
            @no_inplace,
            @no_alias,
            @no_alias,
            0,
            {ceil_div(n, 64), max_tiles, 1},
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
          case s.type do
            {:bf, 16} -> @k_gather_qmm_w4g64_dec_bf16
            {:f, 16} -> @k_gather_qmm_w4g64_dec_f16
          end

        w_arg = resolve_buf(s.w_id, @arg_read, ctx)

        if rem(arg_offset(w_arg), 16) != 0 do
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
          resolve_buf(s.x_id, @arg_read, ctx),
          w_arg,
          resolve_buf(s.s_id, @arg_read, ctx),
          if(s.has_bias?, do: resolve_buf(s.b_id, @arg_read, ctx), else: null_arg()),
          resolve_buf(s.rhs_idx_id, @arg_read, ctx),
          if(s.x_mode == :lhs_indexed,
            do: resolve_buf(s.lhs_idx_id, @arg_read, ctx),
            else: null_arg()
          ),
          resolve_buf(s.out_id, @arg_write, ctx)
        ]

        params =
          <<u32!(pairs)::unsigned-little-32, u32!(e)::unsigned-little-32,
            u32!(n)::unsigned-little-32, u32!(k)::unsigned-little-32,
            u32!(m_lhs)::unsigned-little-32, u32!(max(t_dim, 1))::unsigned-little-32,
            u32!(x_mode_code)::unsigned-little-32, bool_u32(s.has_bias?)::unsigned-little-32,
            bool_u32(s.rhs_idx_is_s32?)::unsigned-little-32,
            bool_u32(s.lhs_idx_is_s32?)::unsigned-little-32,
            u32!(lanes_per_row)::unsigned-little-32, 0::unsigned-little-32>>

        [
          pack_cmd(
            kid,
            @no_inplace,
            @no_alias,
            @no_alias,
            0,
            {gx, pairs, 1},
            {tg_x, 1, 1},
            args,
            params
          )
        ]
    end
  end

  defp encode_op({:gather_qmm_glu, s}, ctx) do
    m = eval_dim(s.m, ctx.dims)
    k_top = eval_dim(s.k_top, ctx.dims)
    e = eval_dim(s.e, ctx.dims)
    n = eval_dim(s.n, ctx.dims)
    k = eval_dim(s.k, ctx.dims)
    w_rows = eval_dim(s.w_rows, ctx.dims)

    cond do
      m <= 0 or k_top <= 0 or n <= 0 ->
        []

      m > 8 or e <= 0 or k <= 0 or rem(k, 64) != 0 ->
        throw(:metal4_encode_unsupported)

      true ->
        kid =
          case s.type do
            {:bf, 16} -> @k_gather_qmm_w4g64_glu_bf16
            {:f, 16} -> @k_gather_qmm_w4g64_glu_f16
          end

        gw_arg = resolve_buf(s.gate_w_id, @arg_read, ctx)

        if rem(arg_offset(gw_arg), 16) != 0 do
          throw(:metal4_encode_unsupported)
        end

        uw_arg =
          if s.paired? do
            arg = resolve_buf(s.up_w_id, @arg_read, ctx)

            if rem(arg_offset(arg), 16) != 0 do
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
          resolve_buf(s.x_id, @arg_read, ctx),
          gw_arg,
          resolve_buf(s.gate_s_id, @arg_read, ctx),
          if(s.has_bias?, do: resolve_buf(s.gate_b_id, @arg_read, ctx), else: null_arg()),
          uw_arg,
          if(s.paired?, do: resolve_buf(s.up_s_id, @arg_read, ctx), else: null_arg()),
          if(s.paired? and s.has_bias?,
            do: resolve_buf(s.up_b_id, @arg_read, ctx),
            else: null_arg()
          ),
          resolve_buf(s.rhs_idx_id, @arg_read, ctx),
          resolve_buf(s.out_id, @arg_write, ctx)
        ]

        flags = bit(s.silu_on_up?, 0) ||| bit(Map.get(s, :round_step?, false), 1)

        params =
          <<u32!(m)::unsigned-little-32, u32!(k_top)::unsigned-little-32,
            u32!(e)::unsigned-little-32, u32!(n)::unsigned-little-32, u32!(k)::unsigned-little-32,
            u32!(w_rows)::unsigned-little-32, u32!(s.gate_off)::unsigned-little-32,
            u32!(s.up_off)::unsigned-little-32, bool_u32(s.has_bias?)::unsigned-little-32,
            bool_u32(s.paired?)::unsigned-little-32, bool_u32(s.idx_is_s32?)::unsigned-little-32,
            u32!(flags)::unsigned-little-32, u32!(lanes_per_row)::unsigned-little-32,
            0::unsigned-little-32>>

        [
          pack_cmd(
            kid,
            @no_inplace,
            @no_alias,
            @no_alias,
            0,
            {gx, pairs, 1},
            {tg_x, 1, 1},
            args,
            params
          )
        ]
    end
  end

  defp encode_op({:gather_qmm_combine, s}, ctx) do
    m = eval_dim(s.m, ctx.dims)
    k_top = eval_dim(s.k_top, ctx.dims)
    e = eval_dim(s.e, ctx.dims)
    n = eval_dim(s.n, ctx.dims)
    k = eval_dim(s.k, ctx.dims)

    cond do
      m <= 0 or n <= 0 ->
        []

      m > 8 or k_top <= 0 or e <= 0 or k <= 0 or rem(k, 64) != 0 ->
        throw(:metal4_encode_unsupported)

      true ->
        {kid, kid_inpl_base} =
          case s.type do
            {:bf, 16} ->
              {@k_gather_qmm_w4g64_combine_bf16, @k_gather_qmm_w4g64_combine_bf16_inplace}

            {:f, 16} ->
              {@k_gather_qmm_w4g64_combine_f16, @k_gather_qmm_w4g64_combine_f16_inplace}
          end

        w_arg = resolve_buf(s.w_id, @arg_read, ctx)

        if rem(arg_offset(w_arg), 16) != 0 do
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

        args = [
          resolve_buf(s.mid_id, @arg_read, ctx),
          w_arg,
          resolve_buf(s.s_id, @arg_read, ctx),
          if(s.has_bias?, do: resolve_buf(s.b_id, @arg_read, ctx), else: null_arg()),
          resolve_buf(s.rhs_idx_id, @arg_read, ctx),
          resolve_buf(s.w_route_id, @arg_read, ctx),
          if(has_res?, do: resolve_buf(s.res_id, @arg_read, ctx), else: null_arg()),
          resolve_buf(s.out_id, if(can_inpl?, do: @arg_rw, else: @arg_write), ctx),
          if(has_rg?, do: resolve_buf(s.res_gate_id, @arg_read, ctx), else: null_arg())
        ]

        params =
          <<u32!(m)::unsigned-little-32, u32!(k_top)::unsigned-little-32,
            u32!(e)::unsigned-little-32, u32!(n)::unsigned-little-32, u32!(k)::unsigned-little-32,
            bool_u32(s.has_bias?)::unsigned-little-32,
            bool_u32(s.idx_is_s32?)::unsigned-little-32, u32!(w_dtype)::unsigned-little-32,
            u32!(res_dtype)::unsigned-little-32, u32!(epilogue)::unsigned-little-32,
            u32!(lanes_per_row)::unsigned-little-32, u32!(rg_flags)::unsigned-little-32>>

        [
          pack_cmd(
            kid,
            if(can_inpl?, do: kid_inpl_base, else: @no_inplace),
            if(can_inpl?, do: 6, else: @no_alias),
            if(can_inpl?, do: 7, else: @no_alias),
            if(can_inpl?, do: @flag_null_alias_a_on_inpl, else: 0),
            {gx, m, 1},
            {tg_x, 1, 1},
            args,
            params
          )
        ]
    end
  end

  defp encode_op({:quant_gather_w4, s}, ctx) do
    n_tok = eval_dim(s.n_tok, ctx.dims)
    dim = eval_dim(s.dim, ctx.dims)
    table_rows = Enum.map(s.table_rows, &eval_dim(&1, ctx.dims))

    if n_tok <= 0 or dim <= 0 do
      []
    else
      kid =
        case s.type do
          {:bf, 16} -> @k_quant_gather_w4_bf16
          {:f, 16} -> @k_quant_gather_w4_f16
        end

      any_nonzero? = Enum.any?(table_rows, &(&1 > 0))

      ids_arg =
        if any_nonzero?, do: resolve_buf(s.ids_id, @arg_read, ctx), else: null_arg()

      out_arg = resolve_buf(s.out_id, @arg_write, ctx)

      data_args =
        if s.arena_mode? do
          s.data_ids
          |> Enum.with_index()
          |> Enum.map(fn {aid, a_idx} ->
            r0 = Enum.at(table_rows, a_idx * 2, 0)
            r1 = Enum.at(table_rows, a_idx * 2 + 1, 0)

            if r0 > 0 or r1 > 0 do
              arg = resolve_buf(aid, @arg_read, ctx)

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
            Enum.map(s.data_ids, &resolve_buf(&1, @arg_read, ctx))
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
          @no_inplace,
          @no_alias,
          @no_alias,
          0,
          {u32!(s.n_tables), u32!(n_tok), 1},
          {tg_x, 1, 1},
          args,
          params
        )
      ]
    end
  end

  defp encode_op({:jit, s}, ctx) do
    kernel = s.kernel
    sig = kernel.sig
    dims = ctx.dims

    case resolve_jit_grid(s.grid_spec, kernel, s.jit_idx, ctx.plan.jit_metas, sig, dims) do
      :empty ->
        []

      {:ok, grid, tg} ->
        nin = length(s.in_ids)
        in_args = Enum.map(s.in_ids, &resolve_buf(&1, @arg_read, ctx))

        out_args =
          s.out_ids
          |> Enum.with_index(nin)
          |> Enum.map(fn {oid, arg_idx} ->
            flags = if arg_idx == s.alias_b, do: @arg_rw, else: @arg_write
            resolve_buf(oid, flags, ctx)
          end)

        params = encode_jit_params(s.params_layout, dims)

        kid = @jit_base + s.jit_idx

        {kid_inpl, alias_a, alias_b, cmd_flags} =
          if is_integer(s.alias_a) and is_integer(s.alias_b) and JitKernel.has_inplace?(kernel) do
            {kid, s.alias_a, s.alias_b, @flag_null_alias_a_on_inpl}
          else
            {@no_inplace, @no_alias, @no_alias, 0}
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

  ## FlashAttention Encoders

  defp choose_fd_gqa_splits(s, b, s_q, cap, sel_len, pos_static) do
    if s_q > 8 do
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
        b * s.h_kv * s_q <= 4 -> min(32, max(2, div(eff_k, 128)))
        true -> min(16, max(2, div(eff_k, 128)))
      end
    end
  end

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

  defp encode_flash_prefill(%{d: 256} = s, b, s_q, s_kv, ctx) do
    kid =
      case s.type do
        {:bf, 16} -> @k_flash_prefill_d256_bf16
        {:f, 16} -> @k_flash_prefill_d256_f16
      end

    pos_static = if s.causal?, do: s_kv - s_q, else: 0

    flags =
      bit(s.bshd?, 0) |||
        bit(s.bshd?, 1) |||
        bit(s.causal?, 2) |||
        bit(s.has_mask?, 8) |||
        bit(s.mask_batched?, 9)

    args = [
      resolve_buf(s.q_id, @arg_read, ctx),
      resolve_buf(s.k_id, @arg_read, ctx),
      resolve_buf(s.v_id, @arg_read, ctx),
      null_arg(),
      if(s.mask_id, do: resolve_buf(s.mask_id, @arg_read, ctx), else: null_arg()),
      null_arg(),
      resolve_buf(s.out_id, @arg_write, ctx)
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
    [pack_cmd(kid, @no_inplace, @no_alias, @no_alias, 0, {gx, gy, 1}, {128, 1, 1}, args, params)]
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

  defp select_moe_decode_lanes(k, _n) do
    cond do
      k <= 256 -> {8, 64}
      k <= 512 -> {16, 64}
      true -> {32, 64}
    end
  end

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
      m == 1 and bits == 4 and type in [{:bf, 16}, {:f, 16}] and group_size == 64 and k >= 4096 and
        rem(k, 64) == 0 and x_aligned8? and ceil_div(n, 2) * 128 <= @max_u32 ->
        {kid, inpl} =
          case type do
            {:bf, 16} -> {@k_qmm_w4_gemv_g64x2_bf16, @k_qmm_w4_gemv_g64x2_bf16_inplace}
            {:f, 16} -> {@k_qmm_w4_gemv_g64x2_f16, @k_qmm_w4_gemv_g64x2_f16_inplace}
          end

        {kid, inpl, {ceil_div(n, 2), 1, 1}, {128, 1, 1}}

      m == 1 and bits == 4 and type in [{:bf, 16}, {:f, 16}] and group_size == 64 and k > 0 and
        k <= 256 and rem(k, 64) == 0 and n >= 16 and x_aligned8? and
          ceil_div(n, 16) * 128 <= @max_u32 ->
        {kid, inpl} =
          case type do
            {:bf, 16} -> {@k_qmm_w4_gemv_shortk8_bf16, @k_qmm_w4_gemv_shortk8_bf16_inplace}
            {:f, 16} -> {@k_qmm_w4_gemv_shortk8_f16, @k_qmm_w4_gemv_shortk8_f16_inplace}
          end

        {kid, inpl, {ceil_div(n, 16), 1, 1}, {128, 1, 1}}

      m == 1 and bits == 4 and type in [{:bf, 16}, {:f, 16}] and group_size == 64 and k == 512 and
        n >= 16 and x_aligned8? and ceil_div(n, 8) * 128 <= @max_u32 ->
        {kid, inpl} =
          case type do
            {:bf, 16} -> {@k_qmm_w4_gemv_shortk16_bf16, @k_qmm_w4_gemv_shortk16_bf16_inplace}
            {:f, 16} -> {@k_qmm_w4_gemv_shortk16_f16, @k_qmm_w4_gemv_shortk16_f16_inplace}
          end

        {kid, inpl, {ceil_div(n, 8), 1, 1}, {128, 1, 1}}

      m == 1 and bits == 4 and type in [{:bf, 16}, {:f, 16}] and group_size == 64 and k > 0 and
        rem(k, 64) == 0 and x_aligned8? and ceil_div(n, 2) * 64 <= @max_u32 ->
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
        has_bias? and k > 0 and staged_aligned8? and n >= 1 and rem(k, 64) == 0 ->
        {kid, inpl} =
          case type do
            {:bf, 16} -> {@k_qmm_w4_nax_staged64_bf16, @k_qmm_w4_nax_staged64_bf16_inplace}
            {:f, 16} -> {@k_qmm_w4_nax_staged64_f16, @k_qmm_w4_nax_staged64_f16_inplace}
          end

        {kid, inpl, {ceil_div(n, 64), ceil_div(m, 64), 1}, {32, 4, 1}}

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

  # Multi-state MSL Section 5.2 in-place helper: emits one SKIP_IF_SAME_BUF COPY_BYTES
  # per mutable state output before the stateful op binds each state output once as RW.
  defp encode_state_init_copies(state_pairs, ctx) when is_list(state_pairs) do
    Enum.flat_map(state_pairs, fn {in_id, out_id, bytes_expr} ->
      nb = eval_dim(bytes_expr, ctx.dims)

      if nb <= 0 do
        []
      else
        [
          encode_copy_cmd(
            resolve_buf(in_id, @arg_read, ctx),
            resolve_buf(out_id, @arg_write, ctx),
            nb
          )
        ]
      end
    end)
  end

  defp resolve_state_rw_arg(out_id, ctx) do
    resolve_buf(out_id, @arg_rw, ctx)
  end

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
         params,
         reserved \\ 0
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
        u32!(cmd_flags)::unsigned-little-32, u32!(reserved)::unsigned-little-32,
        gx::unsigned-little-32, gy::unsigned-little-32, gz::unsigned-little-32,
        tx::unsigned-little-32, ty::unsigned-little-32, tz::unsigned-little-32>>,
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

  defp i64!(v)
       when is_integer(v) and v >= -9_223_372_036_854_775_808 and v <= 9_223_372_036_854_775_807,
       do: v

  defp i64!(_), do: throw(:metal4_encode_unsupported)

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

  @doc false
  def elem_bytes({_tag, bits}) when is_integer(bits) and rem(bits, 8) == 0, do: div(bits, 8)
  def elem_bytes(_), do: 0

  @doc false
  def cast_type_code({:bf, 16}), do: 0
  def cast_type_code({:f, 16}), do: 1
  def cast_type_code({:f, 32}), do: 2
  def cast_type_code({:s, 32}), do: 3
  def cast_type_code({:s, 64}), do: 4
  def cast_type_code({:u, 8}), do: 5
  def cast_type_code({:u, 32}), do: 6
  def cast_type_code(_), do: nil

  @doc false
  def arg_reduce_in_code({:bf, 16}), do: 0
  def arg_reduce_in_code({:f, 16}), do: 1
  def arg_reduce_in_code({:f, 32}), do: 2
  def arg_reduce_in_code({:s, 32}), do: 3
  def arg_reduce_in_code({:s, 64}), do: 4
  def arg_reduce_in_code(_), do: nil

  @doc false
  def arg_reduce_out_code({:s, 64}), do: 0
  def arg_reduce_out_code({:s, 32}), do: 1
  def arg_reduce_out_code(_), do: nil

  @doc false
  def binary_op_code(:add), do: 0
  def binary_op_code(:subtract), do: 1
  def binary_op_code(:multiply), do: 2
  def binary_op_code(:divide), do: 3
  def binary_op_code(:max), do: 4
  def binary_op_code(:min), do: 5

  @doc false
  def unary_op_code(:negate), do: 1
  def unary_op_code(:sigmoid), do: 3
  def unary_op_code(:exp), do: 4
  def unary_op_code(:rsqrt), do: 5
  def unary_op_code(:abs), do: 8
  def unary_op_code(:sqrt), do: 9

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

  defp f32_pos_normal?(val) when is_number(val) do
    f = val * 1.0

    if abs(f) <= @f32_max do
      <<bits::unsigned-little-32>> = <<f::float-little-32>>
      (bits &&& 0x80000000) == 0 and (bits &&& 0x7F800000) not in [0, 0x7F800000]
    else
      false
    end
  rescue
    ArithmeticError -> false
  end

  defp f32_pos_normal?(_), do: false

  defp f32_nonneg_finite?(val) when is_number(val) do
    f = val * 1.0

    if f >= 0.0 and abs(f) <= @f32_max do
      <<bits::unsigned-little-32>> = <<f::float-little-32>>

      (bits &&& 0x7F800000) != 0x7F800000 and
        ((bits &&& 0x80000000) == 0 or (bits &&& 0x7FFFFFFF) == 0)
    else
      false
    end
  rescue
    ArithmeticError -> false
  end

  defp f32_nonneg_finite?(_), do: false

  @doc false
  def quantize_const_f32_bits(val, {:bf, 16}) when is_integer(val), do: bf16_bits_from_int(val)
  def quantize_const_f32_bits(val, {:bf, 16}) when is_float(val), do: bf16_bits_from_float(val)

  def quantize_const_f32_bits(val, dtype) when is_number(val) do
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
