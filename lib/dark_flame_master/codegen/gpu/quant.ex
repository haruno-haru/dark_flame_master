defmodule DarkFlameMaster.Codegen.GPU.Quant do
  @moduledoc false

  alias DarkFlameMaster.{BufferPlan, HardwarePolicy, SymDim, Types}

  import DarkFlameMaster.Codegen.GPU.Common

  import DarkFlameMaster.Codegen.GPU.LibCore,
    only: [arch_is_nvidia_expr: 0]

  @block_1d 256

  @quant_single_deq_max_bytes 268_435_456
  @quant_chunk_target_bytes 134_217_728

  defp gather_qmm_gpu_crossover(e) when is_integer(e), do: min(192, max(32, div(3 * e, 2)))

  defp gather_qmm_gpu_crossover_mojo(e) when is_integer(e),
    do: Integer.to_string(gather_qmm_gpu_crossover(e))

  defp gather_qmm_gpu_crossover_mojo(e),
    do: "min(192, max(32, (3 * (#{BufferPlan.to_mojo_int(e)})) // 2))"

  defp gather_quant_matmul_uses_grouped?(st) do
    st.mode != :mxfp4 and
      not SymDim.static_eq?(st.size, 0) and
      not SymDim.static_eq?(st.e, 0) and
      not SymDim.static_eq?(st.k, 0) and
      not SymDim.static_eq?(st.m_lhs, 0) and
      not (st.x_mode == :broadcast_t and SymDim.static_eq?(st.t_dim, 0)) and
      (not SymDim.static_int?(st.pairs) or not SymDim.static_int?(st.e) or
         st.pairs > gather_qmm_gpu_crossover(st.e))
  end

  defp gather_quant_matmul_uses_apple_m5_mma?(st, apple_m5_mma?) do
    apple_m5_mma? and
      st.mode != :mxfp4 and
      st.bits == 4 and
      st.group_size in [32, 64, 128] and
      st.x_type == st.type and
      st.type in [{:bf, 16}, {:f, 16}]
  end

  defp gather_quant_matmul_uses_cuda_mma?(st, cuda_sm80_mma?) do
    cuda_sm80_mma? and
      st.mode != :mxfp4 and
      st.bits == 4 and
      st.group_size in [32, 64, 128] and
      st.x_type == st.type and
      st.type in [{:bf, 16}, {:f, 16}]
  end

  defp moe_cuda_mma_bk_stages(st, bm) do
    bk =
      if SymDim.static_int?(st.k) do
        cond do
          bm <= 16 and rem(st.k, 128) == 0 -> 128
          bm <= 32 and st.k >= 1024 and rem(st.k, 128) == 0 -> 128
          rem(st.k, 64) == 0 -> 64
          true -> 32
        end
      else
        if st.group_size == 128 and bm <= 32, do: 128, else: min(st.group_size, 64)
      end

    {bk, 3}
  end

  defp quant_matmul_uses_dequant_mm?(st) do
    not SymDim.static_eq?(st.size, 0) and
      not SymDim.static_eq?(st.k, 0) and
      st.x_type == st.type and
      (not SymDim.static_int?(st.m) or st.m > 8)
  end

  defp quant_matmul_chunk_plan(st) do
    elem_bytes = Types.byte_width(st.type)

    cond do
      SymDim.static_int?(st.n) and SymDim.static_int?(st.k) and
          st.n * st.k * elem_bytes <= @quant_single_deq_max_bytes ->
        :single

      SymDim.static_int?(st.k) ->
        raw_chunk = div(@quant_chunk_target_bytes, max(1, st.k * elem_bytes))
        n_chunk = max(64, div(raw_chunk, 64) * 64)
        {:chunked, n_chunk}

      true ->
        :single
    end
  end

  defp quant_matmul_uses_apple_m5_mma?(st, apple_m5_mma?) do
    apple_m5_mma? and
      st.mode != :mxfp4 and
      st.bits == 4 and
      st.group_size in [32, 64, 128] and
      st.x_type == st.type and
      st.type in [{:bf, 16}, {:f, 16}]
  end

  defp quant_matmul_uses_cuda_mma?(st, %HardwarePolicy{} = policy) do
    policy.cuda_sm80_mma? and
      st.mode != :mxfp4 and
      st.bits == 4 and
      st.group_size in [32, 64, 128] and
      st.x_type == st.type and
      st.type in [{:bf, 16}, {:f, 16}] and
      quant_matmul_cuda_mma_m_ok?(st, policy)
  end

  defp quant_matmul_cuda_mma_m_ok?(st, %HardwarePolicy{} = policy) do
    if SymDim.static_int?(st.m) do
      nk_small? =
        SymDim.static_int?(st.n) and SymDim.static_int?(st.k) and st.n * st.k <= 20_971_520

      max_m = HardwarePolicy.w4_dense_mma_m_cap(policy, st.type, nk_small?)
      st.m <= max_m
    else
      true
    end
  end

  defp quant_matmul_cuda_mma_bk_stages(st, bm) do
    bk =
      if SymDim.static_int?(st.k) do
        cond do
          bm <= 32 and rem(st.k, 128) == 0 -> 128
          rem(st.k, 64) == 0 -> 64
          true -> 32
        end
      else
        if st.group_size == 128 and bm <= 32, do: 128, else: min(st.group_size, 64)
      end

    stages = if bm >= 128 and bk == 64, do: 2, else: 3
    {bk, stages}
  end

  defp quant_matmul_cuda_mma_plan(st) do
    if SymDim.static_int?(st.m) and SymDim.static_int?(st.n) and SymDim.static_int?(st.k) do
      wide_large_m? =
        st.m >= 384 and st.n >= 4096 and (st.n >= 8_192 or st.k >= 8_192)

      {bm, bn} =
        cond do
          st.m <= 16 -> {16, 64}
          st.m <= 32 -> {32, 64}
          st.m <= 128 -> {64, 64}
          wide_large_m? -> {128, 128}
          st.m <= 512 and st.n <= 8_192 -> {64, 64}
          true -> {128, 64}
        end

      {bk, stages} = quant_matmul_cuda_mma_bk_stages(st, bm)
      base_ctas = div(st.m + bm - 1, bm) * div(st.n + bn - 1, bn)
      k_tiles = div(st.k, bk)

      sk =
        cond do
          bn >= 128 ->
            1

          base_ctas < 160 and k_tiles >= 16 and st.m * st.n <= 1_048_576 ->
            raw_sk = min(4, max(1, div(256 + base_ctas - 1, base_ctas)))

            cond do
              raw_sk >= 3 and k_tiles >= 32 -> 4
              raw_sk >= 2 and k_tiles >= 16 -> 2
              true -> 1
            end

          base_ctas < 200 and k_tiles >= 32 and st.m * st.n <= 1_048_576 ->
            4

          true ->
            1
        end

      {:static, bm, bn, bk, stages, sk}
    else
      :dynamic
    end
  end

  @doc false
  def build_moe_sort_plan(graph, apple_m5_mma?, cuda_sm80_mma?) do
    slice_alias_map =
      for {:view_alias, st} <- graph.stages, into: %{} do
        {st.out_node, {st.src, Map.get(st, :elem_offset, 0)}}
      end

    grouped_entries =
      graph.stages
      |> Enum.with_index()
      |> Enum.filter(fn
        {{:gather_quant_matmul, st}, _idx} -> gather_quant_matmul_uses_grouped?(st)
        _ -> false
      end)

    groups =
      Enum.reduce(grouped_entries, %{}, fn {{:gather_quant_matmul, st}, idx}, acc ->
        key = moe_sort_key(st, slice_alias_map, graph.nodes)
        Map.update(acc, key, [{st, idx}], fn existing -> existing ++ [{st, idx}] end)
      end)

    Enum.reduce(groups, %{}, fn {_key, entries}, acc ->
      [{leader_st, first_idx} | _] = entries
      {_last_st, last_idx} = List.last(entries)

      uses_m5_tiles? =
        Enum.any?(entries, fn {s, _} ->
          gather_quant_matmul_uses_apple_m5_mma?(s, apple_m5_mma?)
        end)

      uses_cuda_tiles? =
        Enum.any?(entries, fn {s, _} ->
          not gather_quant_matmul_uses_apple_m5_mma?(s, apple_m5_mma?) and
            gather_quant_matmul_uses_cuda_mma?(s, cuda_sm80_mma?)
        end)

      needs_tiles? = uses_m5_tiles? or uses_cuda_tiles?

      Enum.reduce(entries, acc, fn {s, _}, m ->
        Map.put(m, s.id, %{
          leader_id: leader_st.id,
          is_leader?: s.id == leader_st.id,
          needs_tiles?: needs_tiles?,
          uses_cuda_tiles?: uses_cuda_tiles?,
          first_idx: first_idx,
          last_idx: last_idx
        })
      end)
    end)
  end

  defp resolve_alias_slice(id, slice_alias_map, nodes) do
    {root, elem_offset} = do_resolve_alias_slice(id, 0, slice_alias_map)

    total_elems =
      case Map.get(nodes, id) do
        %{shape: shape} -> Types.shape_size(shape)
        _ -> nil
      end

    {root, elem_offset, total_elems}
  end

  defp do_resolve_alias_slice(id, acc_off, slice_alias_map, visited \\ MapSet.new()) do
    if MapSet.member?(visited, id) do
      raise ArgumentError, "cyclic view_alias map detected in slice resolution at node #{id}"
    end

    case Map.get(slice_alias_map, id) do
      nil ->
        {id, acc_off}

      {src, off} ->
        do_resolve_alias_slice(
          src,
          SymDim.add(acc_off, off),
          slice_alias_map,
          MapSet.put(visited, id)
        )
    end
  end

  defp moe_sort_key(st, slice_alias_map, nodes) do
    rhs_slice = resolve_alias_slice(st.rhs_indices, slice_alias_map, nodes)

    lhs_slice =
      if st.lhs_indices,
        do: resolve_alias_slice(st.lhs_indices, slice_alias_map, nodes),
        else: nil

    m_lhs_k = if lhs_slice, do: st.m_lhs, else: :inbounds
    t_dim_k = if lhs_slice, do: st.t_dim, else: :inbounds
    x_mode_k = if lhs_slice, do: st.x_mode, else: :inbounds

    {rhs_slice, lhs_slice, st.rhs_idx_type, st.lhs_idx_type, st.e, st.pairs, st.sorted_indices,
     m_lhs_k, t_dim_k, x_mode_k}
  end

  defp moe_tile_sched_elems(e, pairs, min_bm) do
    max_tiles = SymDim.add(SymDim.add(e, 2), SymDim.floor_div(pairs, min_bm))
    SymDim.add(1, SymDim.mul(3, SymDim.max_one(max_tiles)))
  end

  @doc false
  def collect_stage_quant_intervals(
        {:quant_matmul, st},
        idx,
        %HardwarePolicy{} = policy,
        _moe_sort_plan
      ) do
    cond do
      not quant_matmul_uses_dequant_mm?(st) ->
        []

      quant_matmul_uses_apple_m5_mma?(st, policy.apple_m5_mma?) ->
        []

      quant_matmul_uses_cuda_mma?(st, policy) ->
        case quant_matmul_cuda_mma_plan(st) do
          {:static, _bm, _bn, _bk, _stages, sk} when sk > 1 ->
            part_bytes =
              st.m
              |> SymDim.mul(st.n)
              |> SymDim.mul(sk)
              |> SymDim.max_one()
              |> SymDim.mul(4)
              |> SymDim.align_up(256)

            [{{:quant, st.id, :sk_part}, idx, idx, part_bytes}]

          _ ->
            []
        end

      true ->
        elem_bytes = Types.byte_width(st.type)

        case quant_matmul_chunk_plan(st) do
          :single ->
            w_bytes =
              st.n
              |> SymDim.mul(st.k)
              |> SymDim.max_one()
              |> SymDim.mul(elem_bytes)
              |> SymDim.align_up(256)

            if Map.get(st, :residual) != nil do
              c_bytes =
                st.m
                |> SymDim.mul(st.n)
                |> SymDim.max_one()
                |> SymDim.mul(elem_bytes)
                |> SymDim.align_up(256)

              [
                {{:quant, st.id, :w_deq}, idx, idx, w_bytes},
                {{:quant, st.id, :c_tmp}, idx, idx, c_bytes}
              ]
            else
              [{{:quant, st.id, :w_deq}, idx, idx, w_bytes}]
            end

          {:chunked, n_chunk} ->
            w_bytes = SymDim.align_up(n_chunk * st.k * elem_bytes, 256)

            c_bytes =
              st.m
              |> SymDim.mul(n_chunk)
              |> SymDim.max_one()
              |> SymDim.mul(elem_bytes)
              |> SymDim.align_up(256)

            [
              {{:quant, st.id, :w_deq}, idx, idx, w_bytes},
              {{:quant, st.id, :c_tile}, idx, idx, c_bytes}
            ]
        end
    end
  end

  def collect_stage_quant_intervals(
        {:gather_quant_matmul, st},
        idx,
        %HardwarePolicy{apple_m5_mma?: apple_m5_mma?, cuda_sm80_mma?: cuda_sm80_mma?},
        moe_sort_plan
      ) do
    if gather_quant_matmul_uses_grouped?(st) do
      entry = Map.get(moe_sort_plan, st.id)

      if entry != nil and not entry.is_leader? do
        []
      else
        b_idx = if entry, do: entry.first_idx, else: idx
        d_idx = if entry, do: entry.last_idx, else: idx

        needs_tiles? =
          if entry,
            do: entry.needs_tiles?,
            else:
              gather_quant_matmul_uses_apple_m5_mma?(st, apple_m5_mma?) or
                gather_quant_matmul_uses_cuda_mma?(st, cuda_sm80_mma?)

        off_bytes =
          st.e
          |> SymDim.add(3)
          |> SymDim.max_one()
          |> SymDim.mul(4)
          |> SymDim.align_up(256)

        sp_bytes =
          st.pairs
          |> SymDim.max_one()
          |> SymDim.mul(4)
          |> SymDim.align_up(256)

        cnt_bytes =
          st.e
          |> SymDim.add(1)
          |> SymDim.max_one()
          |> SymDim.mul(4)
          |> SymDim.align_up(256)

        base = [
          {{:quant, st.id, :offsets}, b_idx, d_idx, off_bytes},
          {{:quant, st.id, :sorted_pairs}, b_idx, d_idx, sp_bytes},
          {{:quant, st.id, :counts}, b_idx, b_idx, cnt_bytes}
        ]

        if needs_tiles? do
          uses_cuda_tiles? =
            if entry,
              do: entry.uses_cuda_tiles?,
              else:
                not gather_quant_matmul_uses_apple_m5_mma?(st, apple_m5_mma?) and
                  gather_quant_matmul_uses_cuda_mma?(st, cuda_sm80_mma?)

          min_bm = if uses_cuda_tiles?, do: 16, else: 32

          ts_bytes =
            moe_tile_sched_elems(st.e, st.pairs, min_bm)
            |> SymDim.mul(4)
            |> SymDim.align_up(256)

          base ++ [{{:quant, st.id, :tile_sched}, b_idx, d_idx, ts_bytes}]
        else
          base
        end
      end
    else
      []
    end
  end

  def collect_stage_quant_intervals(_stage, _idx, _policy, _moe_sort_plan), do: []

  @doc false
  def emit_gpu_quant_quantize(st) do
    dt = Types.mojo_dtype(st.type)
    rows_e = BufferPlan.to_mojo_int(st.rows)
    k_e = BufferPlan.to_mojo_int(st.k)
    num_groups = SymDim.floor_div(st.k, st.group_size)
    total_groups = SymDim.mul(st.rows, num_groups)
    grid = BufferPlan.to_mojo_int(SymDim.ceil_div(total_groups, @block_1d))

    launch =
      if st.mode == :mxfp4 do
        "        ctx[].enqueue_function[_dfm_gpu_quant_quantize_mxfp4[#{dt}]](d_#{st.input}, d_#{st.packed_node}, d_#{st.scales_node}, Int32(#{rows_e}), Int32(#{k_e}), grid_dim=#{grid}, block_dim=#{@block_1d})"
        |> guard_launch([st.rows, st.k])
      else
        has_bias = if st.mode == :affine, do: "True", else: "False"
        b_buf = if st.biases_node, do: "d_#{st.biases_node}", else: "d_#{st.scales_node}"

        "        ctx[].enqueue_function[_dfm_gpu_quant_quantize[#{dt}, #{st.bits}, #{st.group_size}, #{has_bias}]](d_#{st.input}, d_#{st.packed_node}, d_#{st.scales_node}, #{b_buf}, Int32(#{rows_e}), Int32(#{k_e}), grid_dim=#{grid}, block_dim=#{@block_1d})"
        |> guard_launch([st.rows, st.k])
      end

    {"", launch}
  end

  @doc false
  def emit_gpu_quant_dequantize(st) do
    if st.bits not in [4, 8] do
      raise ArgumentError,
            "Mojo GPU codegen quant_dequantize requires bits in [4, 8], got #{inspect(st.bits)} (use Metal 4 native path for 3-bit/6-bit)"
    end

    dt = Types.mojo_dtype(st.type)
    rows_e = BufferPlan.to_mojo_int(st.rows)
    k_e = BufferPlan.to_mojo_int(st.k)
    k_chunks = SymDim.floor_div(st.k, 16)
    total_chunks = SymDim.mul(st.rows, k_chunks)
    grid = BufferPlan.to_mojo_int(SymDim.ceil_div(total_chunks, @block_1d))

    launch =
      if st.mode == :mxfp4 do
        "        ctx[].enqueue_function[_dfm_gpu_quant_dequantize_mxfp4[#{dt}]](d_#{st.packed}, d_#{st.scales}, d_#{st.out_node}, Int32(0), Int32(#{rows_e}), Int32(#{k_e}), grid_dim=#{grid}, block_dim=#{@block_1d})"
        |> guard_launch([st.rows, st.k])
      else
        has_bias = if st.mode == :affine, do: "True", else: "False"
        b_buf = if st.biases, do: "d_#{st.biases}", else: "d_#{st.scales}"

        "        ctx[].enqueue_function[_dfm_gpu_quant_dequantize[#{dt}, #{dt}, #{st.bits}, #{st.group_size}, #{has_bias}]](d_#{st.packed}, d_#{st.scales}, #{b_buf}, d_#{st.out_node}, Int32(0), Int32(#{rows_e}), Int32(#{k_e}), grid_dim=#{grid}, block_dim=#{@block_1d})"
        |> guard_launch([st.rows, st.k])
      end

    {"", launch}
  end

  @doc false
  def emit_gpu_quant_matmul(st, scratch, cg_ctx) do
    if st.bits not in [4, 8] do
      raise ArgumentError,
            "Mojo GPU codegen quant_matmul requires bits in [4, 8], got #{inspect(st.bits)} (use Metal 4 native path for 3-bit/6-bit)"
    end

    xt = Types.mojo_dtype(st.x_type)
    sct = Types.mojo_dtype(st.scale_type)
    ot = Types.mojo_dtype(st.type)
    has_bias = if st.mode == :affine, do: "True", else: "False"
    b_buf = if st.biases, do: "d_#{st.biases}", else: "d_#{st.scales}"
    res_id = Map.get(st, :residual)
    has_res = if res_id, do: "True", else: "False"
    res_buf = if res_id, do: "d_#{res_id}", else: "d_#{st.out_node}"
    gemv_fn = if st.bits == 4, do: "_dfm_gpu_qmm_gemv_w4", else: "_dfm_gpu_qmm_gemv_w8"
    m_e = BufferPlan.to_mojo_int(st.m)
    n_e = BufferPlan.to_mojo_int(st.n)
    k_e = BufferPlan.to_mojo_int(st.k)

    policy = Map.fetch!(cg_ctx, :policy)

    gemv_call = fn bm, m_expr, indent ->
      if st.mode == :mxfp4 do
        gx_e = "((#{n_e}) + 3) // 4"
        gy_e = if bm == 1, do: "1", else: "min(((#{m_expr}) + #{bm - 1}) // #{bm}, 65535)"

        "#{indent}ctx[].enqueue_function[_dfm_gpu_qmm_gemv_mxfp4[#{xt}, #{ot}, #{has_res}, #{bm}]](d_#{st.x}, d_#{st.packed}, d_#{st.scales}, #{res_buf}, d_#{st.out_node}, Int64(#{m_expr}), Int32(#{n_e}), Int32(#{k_e}), grid_dim=(#{gx_e}, #{gy_e}), block_dim=128)"
      else
        nr =
          HardwarePolicy.w4_gemv_nr(policy,
            bits: st.bits,
            bm: bm,
            has_residual?: not is_nil(res_id)
          )

        rpb = 4 * nr
        gx_e = "((#{n_e}) + #{rpb - 1}) // #{rpb}"
        gy_e = if bm == 1, do: "1", else: "min(((#{m_expr}) + #{bm - 1}) // #{bm}, 65535)"

        "#{indent}ctx[].enqueue_function[#{gemv_fn}[#{xt}, #{sct}, #{ot}, #{st.group_size}, #{has_bias}, #{has_res}, #{nr}, #{bm}]](d_#{st.x}, d_#{st.packed}, d_#{st.scales}, #{b_buf}, #{res_buf}, d_#{st.out_node}, Int64(#{m_expr}), Int32(#{n_e}), Int32(#{k_e}), grid_dim=(#{gx_e}, #{gy_e}), block_dim=128)"
      end
    end

    launch =
      cond do
        not quant_matmul_uses_dequant_mm?(st) ->
          bm = if SymDim.static_int?(st.m) and st.m == 1, do: 1, else: 4

          gemv_call.(bm, m_e, "        ")
          |> guard_launch([st.m, st.n])

        SymDim.static_int?(st.m) ->
          if SymDim.always_positive?(st.k) do
            emit_gpu_quant_matmul_prefill(st, scratch, cg_ctx, "        ")
            |> guard_launch([st.m, st.n])
          else
            prefill_lines = emit_gpu_quant_matmul_prefill(st, scratch, cg_ctx, "            ")

            """
                    if (#{k_e}) <= 0:
            #{gemv_call.(4, m_e, "            ")}
                    else:
            #{prefill_lines}
            """
            |> String.trim_trailing()
            |> guard_launch([st.m, st.n])
          end

        true ->
          prefill_lines = emit_gpu_quant_matmul_prefill(st, scratch, cg_ctx, "            ")

          gemv_cond =
            if SymDim.always_positive?(st.k),
              do: "_qm_#{st.id} <= 8",
              else: "_qm_#{st.id} <= 8 or (#{k_e}) <= 0"

          """
                  var _qm_#{st.id} = #{m_e}
                  if #{gemv_cond}:
                      if _qm_#{st.id} == 1:
          #{gemv_call.(1, "_qm_#{st.id}", "                ")}
                      else:
          #{gemv_call.(4, "_qm_#{st.id}", "                ")}
                  else:
          #{prefill_lines}
          """
          |> String.trim_trailing()
          |> guard_launch([st.m, st.n])
      end

    {"", launch}
  end

  defp emit_gpu_quant_matmul_prefill(
         st,
         scratch,
         %{
           policy: policy,
           apple_fb?: apple_fb?,
           apple_m5_mma?: apple_m5_mma?,
           allow_tf32?: allow_tf32?
         },
         indent
       ) do
    sct = Types.mojo_dtype(st.scale_type)
    ot = Types.mojo_dtype(st.type)
    out_sc = Types.mojo_scalar(st.type)
    has_bias = if st.mode == :affine, do: "True", else: "False"
    b_buf = if st.biases, do: "d_#{st.biases}", else: "d_#{st.scales}"
    res_id = Map.get(st, :residual)
    has_res = if res_id, do: "True", else: "False"
    res_buf = if res_id, do: "d_#{res_id}", else: "d_#{st.out_node}"
    m_e = BufferPlan.to_mojo_int(st.m)
    n_e = BufferPlan.to_mojo_int(st.n)
    k_e = BufferPlan.to_mojo_int(st.k)

    cond do
      quant_matmul_uses_apple_m5_mma?(st, apple_m5_mma?) ->
        gx_e = "((#{n_e}) + 63) // 64"
        gy_e = "((#{m_e}) + 63) // 64"

        "#{indent}ctx[].enqueue_function[_dfm_gpu_qmm_gemm_w4_apple_m5[#{ot}, #{sct}, #{st.group_size}, #{has_bias}, #{has_res}]](d_#{st.x}, d_#{st.packed}, d_#{st.scales}, #{b_buf}, #{res_buf}, d_#{st.out_node}, Int32(#{m_e}), Int32(#{n_e}), Int32(#{k_e}), grid_dim=(#{gx_e}, #{gy_e}), block_dim=128)"

      quant_matmul_uses_cuda_mma?(st, policy) ->
        case quant_matmul_cuda_mma_plan(st) do
          {:static, bm, bn, bk, stages, 1} ->
            gx_e = "((#{n_e}) + #{bn - 1}) // #{bn}"
            gy_e = "min(((#{m_e}) + #{bm - 1}) // #{bm}, 65535)"
            bdim = div(bn, 16) * 32

            "#{indent}ctx[].enqueue_function[_dfm_gpu_qmm_gemm_w4_cuda_mma[#{ot}, #{sct}, #{st.group_size}, #{has_bias}, #{has_res}, #{bm}, #{bn}, #{bk}, #{stages}, False]](d_#{st.x}, d_#{st.packed}, d_#{st.scales}, #{b_buf}, #{res_buf}, d_#{st.out_node}, d_#{st.packed}, Int32(#{m_e}), Int32(#{n_e}), Int32(#{k_e}), Int32(1), grid_dim=(#{gx_e}, #{gy_e}), block_dim=#{bdim})"

          {:static, bm, bn, bk, stages, sk} ->
            offs = Map.fetch!(scratch.quant_offsets, st.id)
            sk_off = BufferPlan.to_mojo_int(Map.fetch!(offs, :sk_part))
            mn = SymDim.mul(st.m, st.n)
            sk_cnt = BufferPlan.to_mojo_int(SymDim.max_one(SymDim.mul(mn, sk)))
            mn_e = BufferPlan.to_mojo_int(mn)
            gx_e = "((#{n_e}) + #{bn - 1}) // #{bn}"
            gy_e = "min(((#{m_e}) + #{bm - 1}) // #{bm}, 65535)"
            bdim = div(bn, 16) * 32
            red_grid = BufferPlan.to_mojo_int(SymDim.ceil_div(SymDim.ceil_div(mn, 4), @block_1d))

            """
            #{indent}var _qsk_#{st.id} = DeviceBuffer[DType.uint32](ctx[], _sptr.unsafe_offset(#{sk_off}).unsafe_bitcast[UInt32](), #{sk_cnt}, owning=False)
            #{indent}ctx[].enqueue_function[_dfm_gpu_qmm_gemm_w4_cuda_mma[#{ot}, #{sct}, #{st.group_size}, #{has_bias}, False, #{bm}, #{bn}, #{bk}, #{stages}, True]](d_#{st.x}, d_#{st.packed}, d_#{st.scales}, #{b_buf}, #{res_buf}, d_#{st.out_node}, _qsk_#{st.id}, Int32(#{m_e}), Int32(#{n_e}), Int32(#{k_e}), Int32(#{sk}), grid_dim=(#{gx_e}, #{gy_e}, #{sk}), block_dim=#{bdim})
            #{indent}ctx[].enqueue_function[_dfm_gpu_qmm_splitk_reduce[#{ot}, #{has_res}]](_qsk_#{st.id}, #{res_buf}, d_#{st.out_node}, Int64(#{mn_e}), Int32(#{sk}), grid_dim=#{red_grid}, block_dim=#{@block_1d})
            """
            |> String.trim_trailing()

          :dynamic ->
            gx_e = "((#{n_e}) + 63) // 64"
            {bk32, stg32} = quant_matmul_cuda_mma_bk_stages(st, 32)
            {bk64, stg64} = quant_matmul_cuda_mma_bk_stages(st, 64)
            {bk128, stg128} = quant_matmul_cuda_mma_bk_stages(st, 128)
            ind2 = indent <> "    "

            call = fn bm, bk, stages ->
              gy_e = "min(((#{m_e}) + #{bm - 1}) // #{bm}, 65535)"

              "#{ind2}ctx[].enqueue_function[_dfm_gpu_qmm_gemm_w4_cuda_mma[#{ot}, #{sct}, #{st.group_size}, #{has_bias}, #{has_res}, #{bm}, 64, #{bk}, #{stages}, False]](d_#{st.x}, d_#{st.packed}, d_#{st.scales}, #{b_buf}, #{res_buf}, d_#{st.out_node}, d_#{st.packed}, Int32(#{m_e}), Int32(#{n_e}), Int32(#{k_e}), Int32(1), grid_dim=(#{gx_e}, #{gy_e}), block_dim=128)"
            end

            """
            #{indent}if (#{m_e}) <= 32:
            #{call.(32, bk32, stg32)}
            #{indent}elif (#{m_e}) <= 128:
            #{call.(64, bk64, stg64)}
            #{indent}else:
            #{call.(128, bk128, stg128)}
            """
            |> String.trim_trailing()
        end

      true ->
        offs = Map.fetch!(scratch.quant_offsets, st.id)
        w_off = BufferPlan.to_mojo_int(Map.fetch!(offs, :w_deq))

        case quant_matmul_chunk_plan(st) do
          :single ->
            w_cnt = BufferPlan.to_mojo_int(SymDim.max_one(SymDim.mul(st.n, st.k)))
            k_chunks = SymDim.floor_div(st.k, 16)

            deq_grid =
              BufferPlan.to_mojo_int(SymDim.ceil_div(SymDim.mul(st.n, k_chunks), @block_1d))

            {mm_dst, c_decl, add_launch} =
              if res_id != nil do
                c_off = BufferPlan.to_mojo_int(Map.fetch!(offs, :c_tmp))
                mn = SymDim.mul(st.m, st.n)
                c_cnt = BufferPlan.to_mojo_int(SymDim.max_one(mn))
                mn_e = BufferPlan.to_mojo_int(mn)

                add_grid =
                  BufferPlan.to_mojo_int(SymDim.ceil_div(SymDim.ceil_div(mn, 4), @block_1d))

                {
                  "_qc_#{st.id}",
                  "\n#{indent}var _qc_#{st.id} = DeviceBuffer[#{ot}](ctx[], _sptr.unsafe_offset(#{c_off}).unsafe_bitcast[#{out_sc}](), #{c_cnt}, owning=False)",
                  "\n#{indent}ctx[].enqueue_function[_dfm_gpu_add_buffers[#{ot}]](_qc_#{st.id}, d_#{res_id}, d_#{st.out_node}, Int64(#{mn_e}), grid_dim=#{add_grid}, block_dim=#{@block_1d})"
                }
              else
                {"d_#{st.out_node}", "", ""}
              end

            mm_lines =
              emit_gpu_quant_prefill_mm_call(
                "#{st.id}_qmm",
                st.type,
                ot,
                out_sc,
                "d_#{st.x}",
                "_qw_#{st.id}",
                mm_dst,
                st.m,
                st.n,
                st.k,
                apple_fb?,
                allow_tf32?,
                indent
              )

            deq_call =
              if st.mode == :mxfp4 do
                "#{indent}ctx[].enqueue_function[_dfm_gpu_quant_dequantize_mxfp4[#{ot}]](d_#{st.packed}, d_#{st.scales}, _qw_#{st.id}, Int32(0), Int32(#{n_e}), Int32(#{k_e}), grid_dim=#{deq_grid}, block_dim=#{@block_1d})"
              else
                "#{indent}ctx[].enqueue_function[_dfm_gpu_quant_dequantize[#{sct}, #{ot}, #{st.bits}, #{st.group_size}, #{has_bias}]](d_#{st.packed}, d_#{st.scales}, #{b_buf}, _qw_#{st.id}, Int32(0), Int32(#{n_e}), Int32(#{k_e}), grid_dim=#{deq_grid}, block_dim=#{@block_1d})"
              end

            """
            #{indent}var _qw_#{st.id} = DeviceBuffer[#{ot}](ctx[], _sptr.unsafe_offset(#{w_off}).unsafe_bitcast[#{out_sc}](), #{w_cnt}, owning=False)#{c_decl}
            #{deq_call}
            #{mm_lines}#{add_launch}
            """
            |> String.trim_trailing()

          {:chunked, n_chunk} ->
            c_off = BufferPlan.to_mojo_int(Map.fetch!(offs, :c_tile))
            k_chunks = div(st.k, 16)
            m_coord = if is_integer(st.m), do: "Idx[#{st.m}]", else: m_e
            ind2 = indent <> "    "

            mm_lines =
              emit_gpu_quant_prefill_chunk_mm_call(
                "#{st.id}_qmc",
                st.type,
                ot,
                out_sc,
                "d_#{st.x}",
                "_qw_#{st.id}",
                "_qc_#{st.id}",
                m_e,
                m_coord,
                "_qcn_#{st.id}",
                st.k,
                apple_fb?,
                allow_tf32?,
                ind2
              )

            deq_chunk_call =
              if st.mode == :mxfp4 do
                "#{ind2}ctx[].enqueue_function[_dfm_gpu_quant_dequantize_mxfp4[#{ot}]](d_#{st.packed}, d_#{st.scales}, _qw_#{st.id}, Int32(_qn0_#{st.id}), Int32(_qcn_#{st.id}), Int32(#{k_e}), grid_dim=(_qcn_#{st.id} * #{k_chunks} + 255) // 256, block_dim=#{@block_1d})"
              else
                "#{ind2}ctx[].enqueue_function[_dfm_gpu_quant_dequantize[#{sct}, #{ot}, #{st.bits}, #{st.group_size}, #{has_bias}]](d_#{st.packed}, d_#{st.scales}, #{b_buf}, _qw_#{st.id}, Int32(_qn0_#{st.id}), Int32(_qcn_#{st.id}), Int32(#{k_e}), grid_dim=(_qcn_#{st.id} * #{k_chunks} + 255) // 256, block_dim=#{@block_1d})"
              end

            """
            #{indent}var _qn0_#{st.id} = 0
            #{indent}while _qn0_#{st.id} < #{n_e}:
            #{ind2}var _qcn_#{st.id} = min(#{n_chunk}, (#{n_e}) - _qn0_#{st.id})
            #{ind2}var _qw_#{st.id} = DeviceBuffer[#{ot}](ctx[], _sptr.unsafe_offset(#{w_off}).unsafe_bitcast[#{out_sc}](), _qcn_#{st.id} * #{k_e}, owning=False)
            #{ind2}var _qc_#{st.id} = DeviceBuffer[#{ot}](ctx[], _sptr.unsafe_offset(#{c_off}).unsafe_bitcast[#{out_sc}](), (#{m_e}) * _qcn_#{st.id}, owning=False)
            #{deq_chunk_call}
            #{mm_lines}
            #{ind2}ctx[].enqueue_function[_dfm_gpu_copy_cols_2d[#{ot}, #{has_res}]](_qc_#{st.id}, #{res_buf}, d_#{st.out_node}, Int32(#{m_e}), Int32(_qcn_#{st.id}), Int32(#{n_e}), Int32(_qn0_#{st.id}), grid_dim=((#{m_e}) * _qcn_#{st.id} + 255) // 256, block_dim=#{@block_1d})
            #{ind2}_qn0_#{st.id} += #{n_chunk}
            """
            |> String.trim_trailing()
        end
    end
  end

  defp emit_gpu_quant_prefill_mm_call(
         id,
         type,
         dt,
         sc,
         a_buf,
         b_buf,
         c_buf,
         m,
         n,
         k,
         apple_fb?,
         allow_tf32?,
         indent
       ) do
    cond do
      not allow_tf32? and type == {:f, 32} ->
        emit_strict_f32_matmul_call(
          id,
          a_buf,
          b_buf,
          c_buf,
          m,
          n,
          k,
          true,
          apple_fb?,
          indent
        )

      apple_fb? ->
        emit_apple_fallback_matmul_call(
          id,
          dt,
          sc,
          a_buf,
          b_buf,
          c_buf,
          m,
          n,
          k,
          true,
          indent
        )

      true ->
        mm_call = "matmul[transpose_b=True](_tc_#{id}, _ta_#{id}, _tb_#{id}, ctx[])"

        hw_mm =
          """
          #{indent}if ctx[].api() == "hip":
          #{indent}    ctx[].synchronize()
          #{indent}var _ta_#{id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(#{a_buf}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major([m, k])})
          #{indent}var _tb_#{id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(#{b_buf}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major([n, k])})
          #{indent}var _tc_#{id} = TileTensor(#{c_buf}, #{BufferPlan.to_mojo_row_major([m, n])})
          #{indent}#{mm_call}
          """
          |> String.trim_trailing()

        cond do
          type == {:bf, 16} ->
            m_e = BufferPlan.to_mojo_int(m)
            n_e = BufferPlan.to_mojo_int(n)
            k_e = BufferPlan.to_mojo_int(k)

            # Workaround for Mojo 1.3.0 CUDA bf16 linalg.matmul bugs (#7965, #7165, #6883)
            # and AMD gfx942 bf16 gemv_split_k LLVM fdot2 ISel crash:
            # https://github.com/modular/modular/issues/7965, #7165, #6883
            """
            #{indent}comptime if #{arch_is_gfx10_expr()}:
            #{indent}    ctx[].enqueue_function[_dfm_apple_gemm_fb[#{dt}, True]](#{a_buf}, #{b_buf}, #{c_buf}, Int64(#{m_e}), Int64(#{n_e}), Int64(#{k_e}), grid_dim=((#{m_e}) * (#{n_e}) + 255) // 256, block_dim=256)
            #{indent}elif #{arch_is_nvidia_expr()} or #{arch_is_amd_expr()}:
            #{indent}    if ctx[].api() == "hip":
            #{indent}        ctx[].synchronize()
            #{indent}    var _ta_#{id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(#{a_buf}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major([m, k])})
            #{indent}    var _tb_#{id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(#{b_buf}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major([n, k])})
            #{indent}    var _tc_#{id} = TileTensor(Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(#{c_buf}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major([m, n])})
            #{indent}    vendor_blas.matmul(ctx[], _tc_#{id}, _ta_#{id}, _tb_#{id}, c_row_major=True, transpose_b=True)
            #{indent}else:
            #{String.replace(hw_mm, "\n", "\n    ") |> then(&("    " <> &1))}
            """
            |> String.trim_trailing()

          type == {:f, 16} ->
            m_e = BufferPlan.to_mojo_int(m)
            n_e = BufferPlan.to_mojo_int(n)
            k_e = BufferPlan.to_mojo_int(k)

            """
            #{indent}comptime if #{arch_is_gfx10_expr()}:
            #{indent}    ctx[].enqueue_function[_dfm_apple_gemm_fb[#{dt}, True]](#{a_buf}, #{b_buf}, #{c_buf}, Int64(#{m_e}), Int64(#{n_e}), Int64(#{k_e}), grid_dim=((#{m_e}) * (#{n_e}) + 255) // 256, block_dim=256)
            #{indent}else:
            #{String.replace(hw_mm, "\n", "\n    ") |> then(&("    " <> &1))}
            """
            |> String.trim_trailing()

          type == {:f, 32} ->
            # Workaround for AMD RDNA4 stock f32 matmul 10-20x slowdown vs rocBLAS:
            # https://github.com/modular/modular/issues/7331
            """
            #{indent}comptime if #{arch_is_amd_expr()}:
            #{indent}    ctx[].synchronize()
            #{indent}    var _ta_#{id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(#{a_buf}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major([m, k])})
            #{indent}    var _tb_#{id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(#{b_buf}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major([n, k])})
            #{indent}    var _tc_#{id} = TileTensor(Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(#{c_buf}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major([m, n])})
            #{indent}    vendor_blas.matmul(ctx[], _tc_#{id}, _ta_#{id}, _tb_#{id}, c_row_major=True, transpose_b=True)
            #{indent}else:
            #{String.replace(hw_mm, "\n", "\n    ") |> then(&("    " <> &1))}
            """
            |> String.trim_trailing()

          true ->
            hw_mm
        end
    end
  end

  defp emit_gpu_quant_prefill_chunk_mm_call(
         id,
         type,
         dt,
         sc,
         a_buf,
         b_buf,
         c_buf,
         m_e,
         m_coord,
         n_var,
         k,
         apple_fb?,
         allow_tf32?,
         indent
       ) do
    a_rm = "row_major(Coord(#{m_coord}, Idx[#{k}]))"
    b_rm = "row_major(Coord(#{n_var}, Idx[#{k}]))"
    c_rm = "row_major(Coord(#{m_coord}, #{n_var}))"

    cond do
      apple_fb? ->
        """
        #{indent}var _ta_#{id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(#{a_buf}.unsafe_ptr())), #{a_rm})
        #{indent}var _tb_#{id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(#{b_buf}.unsafe_ptr())), #{b_rm})
        #{indent}var _tc_#{id} = TileTensor(#{c_buf}, #{c_rm})
        #{indent}if (#{m_e}) > 1 and #{n_var} > 1:
        #{indent}    enqueue_apple_matmul_8x8[transpose_b=True](_tc_#{id}, _ta_#{id}, _tb_#{id}, #{m_e}, #{n_var}, #{k}, ctx[])
        #{indent}else:
        #{indent}    ctx[].enqueue_function[_dfm_apple_gemm_fb[#{dt}, True]](#{a_buf}, #{b_buf}, #{c_buf}, Int64(#{m_e}), Int64(#{n_var}), Int64(#{k}), grid_dim=((#{m_e}) * #{n_var} + 255) // 256, block_dim=256)
        """
        |> String.trim_trailing()

      not allow_tf32? and type == {:f, 32} ->
        strict_mm =
          "matmul[transpose_b=True, use_tf32=False](_tc_#{id}, _ta_#{id}, _tb_#{id}, ctx[])"

        # Workaround for AMD RDNA4 stock f32 matmul 10-20x slowdown vs rocBLAS:
        # https://github.com/modular/modular/issues/7331
        """
        #{indent}var _ta_#{id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(#{a_buf}.unsafe_ptr())), #{a_rm})
        #{indent}var _tb_#{id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(#{b_buf}.unsafe_ptr())), #{b_rm})
        #{indent}var _tc_#{id} = TileTensor(Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(#{c_buf}.unsafe_ptr())), #{c_rm})
        #{indent}comptime if _accelerator_arch().startswith("metal") or _accelerator_arch().startswith("apple"):
        #{indent}    if (#{m_e}) > 1 and #{n_var} > 1:
        #{indent}        enqueue_apple_matmul_8x8[transpose_b=True](_tc_#{id}, _ta_#{id}, _tb_#{id}, #{m_e}, #{n_var}, #{k}, ctx[])
        #{indent}    else:
        #{indent}        ctx[].enqueue_function[_dfm_apple_gemm_fb[#{dt}, True]](#{a_buf}, #{b_buf}, #{c_buf}, Int64(#{m_e}), Int64(#{n_var}), Int64(#{k}), grid_dim=((#{m_e}) * #{n_var} + 255) // 256, block_dim=256)
        #{indent}elif #{arch_is_amd_expr()}:
        #{indent}    ctx[].synchronize()
        #{indent}    vendor_blas.matmul[use_tf32=False](ctx[], _tc_#{id}, _ta_#{id}, _tb_#{id}, c_row_major=True, transpose_b=True)
        #{indent}else:
        #{indent}    #{strict_mm}
        """
        |> String.trim_trailing()

      true ->
        mm_call = "matmul[transpose_b=True](_tc_#{id}, _ta_#{id}, _tb_#{id}, ctx[])"

        hw_mm =
          """
          #{indent}if ctx[].api() == "hip":
          #{indent}    ctx[].synchronize()
          #{indent}var _ta_#{id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(#{a_buf}.unsafe_ptr())), #{a_rm})
          #{indent}var _tb_#{id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(#{b_buf}.unsafe_ptr())), #{b_rm})
          #{indent}var _tc_#{id} = TileTensor(#{c_buf}, #{c_rm})
          #{indent}#{mm_call}
          """
          |> String.trim_trailing()

        cond do
          type == {:bf, 16} ->
            # Workaround for Mojo 1.3.0 CUDA bf16 linalg.matmul bugs (#7965, #7165, #6883)
            # and AMD gfx942 bf16 gemv_split_k LLVM fdot2 ISel crash:
            # https://github.com/modular/modular/issues/7965, #7165, #6883
            """
            #{indent}comptime if #{arch_is_gfx10_expr()}:
            #{indent}    ctx[].enqueue_function[_dfm_apple_gemm_fb[#{dt}, True]](#{a_buf}, #{b_buf}, #{c_buf}, Int64(#{m_e}), Int64(#{n_var}), Int64(#{k}), grid_dim=((#{m_e}) * #{n_var} + 255) // 256, block_dim=256)
            #{indent}elif #{arch_is_nvidia_expr()} or #{arch_is_amd_expr()}:
            #{indent}    if ctx[].api() == "hip":
            #{indent}        ctx[].synchronize()
            #{indent}    var _ta_#{id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(#{a_buf}.unsafe_ptr())), #{a_rm})
            #{indent}    var _tb_#{id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(#{b_buf}.unsafe_ptr())), #{b_rm})
            #{indent}    var _tc_#{id} = TileTensor(Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(#{c_buf}.unsafe_ptr())), #{c_rm})
            #{indent}    vendor_blas.matmul(ctx[], _tc_#{id}, _ta_#{id}, _tb_#{id}, c_row_major=True, transpose_b=True)
            #{indent}else:
            #{String.replace(hw_mm, "\n", "\n    ") |> then(&("    " <> &1))}
            """
            |> String.trim_trailing()

          type == {:f, 16} ->
            """
            #{indent}comptime if #{arch_is_gfx10_expr()}:
            #{indent}    ctx[].enqueue_function[_dfm_apple_gemm_fb[#{dt}, True]](#{a_buf}, #{b_buf}, #{c_buf}, Int64(#{m_e}), Int64(#{n_var}), Int64(#{k}), grid_dim=((#{m_e}) * #{n_var} + 255) // 256, block_dim=256)
            #{indent}else:
            #{String.replace(hw_mm, "\n", "\n    ") |> then(&("    " <> &1))}
            """
            |> String.trim_trailing()

          type == {:f, 32} ->
            # Workaround for AMD RDNA4 stock f32 matmul 10-20x slowdown vs rocBLAS:
            # https://github.com/modular/modular/issues/7331
            """
            #{indent}comptime if #{arch_is_amd_expr()}:
            #{indent}    ctx[].synchronize()
            #{indent}    var _ta_#{id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(#{a_buf}.unsafe_ptr())), #{a_rm})
            #{indent}    var _tb_#{id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(#{b_buf}.unsafe_ptr())), #{b_rm})
            #{indent}    var _tc_#{id} = TileTensor(Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(#{c_buf}.unsafe_ptr())), #{c_rm})
            #{indent}    vendor_blas.matmul(ctx[], _tc_#{id}, _ta_#{id}, _tb_#{id}, c_row_major=True, transpose_b=True)
            #{indent}else:
            #{String.replace(hw_mm, "\n", "\n    ") |> then(&("    " <> &1))}
            """
            |> String.trim_trailing()

          true ->
            hw_mm
        end
    end
  end

  ## MoE Grouped Quantized MatMul (GPU Multi-Regime Emitters & Kernels)

  @doc false
  def emit_gpu_gather_quant_matmul(st, scratch, %{
        apple_m5_mma?: apple_m5_mma?,
        cuda_sm80_mma?: cuda_sm80_mma?
      }) do
    xt = Types.mojo_dtype(st.x_type)
    sct = Types.mojo_dtype(st.scale_type)
    ot = Types.mojo_dtype(st.type)
    rit = Types.mojo_dtype(st.rhs_idx_type)
    has_lhs_idx = if st.lhs_indices, do: "True", else: "False"
    lit = if st.lhs_indices, do: Types.mojo_dtype(st.lhs_idx_type), else: rit
    has_bias = if st.mode == :affine, do: "True", else: "False"
    x_div_one = if st.x_mode == :per_pair, do: "True", else: "False"
    b_buf = if st.biases, do: "d_#{st.biases}", else: "d_#{st.scales}"
    l_buf = if st.lhs_indices, do: "d_#{st.lhs_indices}", else: "d_#{st.rhs_indices}"

    pairs_e = BufferPlan.to_mojo_int(st.pairs)
    e_e = BufferPlan.to_mojo_int(st.e)
    n_e = BufferPlan.to_mojo_int(st.n)
    k_e = BufferPlan.to_mojo_int(st.k)
    m_lhs_e = BufferPlan.to_mojo_int(st.m_lhs)
    t_dim_e = BufferPlan.to_mojo_int(st.t_dim)

    out_dims = [st.pairs, st.n]

    red_dims =
      [st.e, st.k, st.m_lhs] ++
        if(st.x_mode == :broadcast_t, do: [st.t_dim], else: [])

    if st.bits not in [4, 8] do
      raise ArgumentError,
            "Mojo GPU codegen gather_quant_matmul requires bits in [4, 8], got #{inspect(st.bits)} (use Metal 4 native path for 3-bit/6-bit)"
    end

    gemv_fn = if st.bits == 4, do: "_dfm_gpu_moe_gemv_w4", else: "_dfm_gpu_moe_gemv_w8"

    sort_entry = Map.get(Map.get(scratch, :moe_sort_plan, %{}), st.id)
    leader_id = if sort_entry, do: sort_entry.leader_id, else: st.id
    is_leader? = if sort_entry, do: sort_entry.is_leader?, else: true
    uses_m5? = gather_quant_matmul_uses_apple_m5_mma?(st, apple_m5_mma?)
    uses_cuda_mma? = not uses_m5? and gather_quant_matmul_uses_cuda_mma?(st, cuda_sm80_mma?)
    build_tiles? = if sort_entry, do: sort_entry.needs_tiles?, else: uses_m5? or uses_cuda_mma?
    uses_cuda_tiles? = if sort_entry, do: sort_entry.uses_cuda_tiles?, else: uses_cuda_mma?
    build_tiles_str = if build_tiles?, do: "True", else: "False"
    n_aligned = if SymDim.static_int?(st.n) and rem(st.n, 64) == 0, do: "True", else: "False"
    tile_min_bm = if uses_cuda_tiles?, do: 16, else: 32

    decode_call = fn p_expr, indent ->
      gx_e = "((#{n_e}) + 3) // 4"
      gy_e = "min(#{p_expr}, 65535)"

      if st.mode == :mxfp4 do
        "#{indent}ctx[].enqueue_function[_dfm_gpu_moe_gemv_mxfp4[#{xt}, #{ot}, #{rit}, #{lit}, #{has_lhs_idx}, #{x_div_one}]](d_#{st.x}, d_#{st.packed}, d_#{st.scales}, d_#{st.rhs_indices}, #{l_buf}, d_#{st.out_node}, Int32(#{p_expr}), Int32(#{e_e}), Int32(#{n_e}), Int32(#{k_e}), Int64(#{m_lhs_e}), Int32(#{t_dim_e}), grid_dim=(#{gx_e}, #{gy_e}), block_dim=128)"
      else
        "#{indent}ctx[].enqueue_function[#{gemv_fn}[#{xt}, #{sct}, #{ot}, #{rit}, #{lit}, #{st.group_size}, #{has_bias}, #{has_lhs_idx}, #{x_div_one}]](d_#{st.x}, d_#{st.packed}, d_#{st.scales}, #{b_buf}, d_#{st.rhs_indices}, #{l_buf}, d_#{st.out_node}, Int32(#{p_expr}), Int32(#{e_e}), Int32(#{n_e}), Int32(#{k_e}), Int64(#{m_lhs_e}), Int32(#{t_dim_e}), grid_dim=(#{gx_e}, #{gy_e}), block_dim=128)"
      end
    end

    sort_only_call = fn p_expr, indent ->
      offs = Map.fetch!(scratch.quant_offsets, leader_id)
      off_off = BufferPlan.to_mojo_int(Map.fetch!(offs, :offsets))
      sp_off = BufferPlan.to_mojo_int(Map.fetch!(offs, :sorted_pairs))
      cnt_off = BufferPlan.to_mojo_int(Map.fetch!(offs, :counts))
      off_cnt = BufferPlan.to_mojo_int(SymDim.max_one(SymDim.add(st.e, 3)))
      sp_cnt = BufferPlan.to_mojo_int(SymDim.max_one(st.pairs))
      cnt_cnt = BufferPlan.to_mojo_int(SymDim.max_one(SymDim.add(st.e, 1)))
      ind2 = indent <> "    "

      {ts_decl, ts_arg} =
        if build_tiles? do
          ts_off = BufferPlan.to_mojo_int(Map.fetch!(offs, :tile_sched))
          ts_cnt = BufferPlan.to_mojo_int(moe_tile_sched_elems(st.e, st.pairs, tile_min_bm))

          {"#{indent}var _gqt_s_#{st.id} = DeviceBuffer[DType.int32](ctx[], _sptr.unsafe_offset(#{ts_off}).unsafe_bitcast[Int32](), #{ts_cnt}, owning=False)\n",
           "_gqt_s_#{st.id}"}
        else
          {"", "_gqo_s_#{st.id}"}
        end

      bm_expr =
        cond do
          not build_tiles? ->
            "Int32(64)"

          uses_cuda_tiles? ->
            cond do
              SymDim.static_int?(st.pairs) and SymDim.static_int?(st.e) and st.pairs <= 12 * st.e ->
                "Int32(16)"

              SymDim.static_int?(st.pairs) and SymDim.static_int?(st.e) and st.pairs <= 48 * st.e ->
                "Int32(32)"

              SymDim.static_int?(st.pairs) and SymDim.static_int?(st.e) ->
                "Int32(64)"

              true ->
                "(Int32(16) if (#{p_expr}) <= 12 * (#{e_e}) else (Int32(32) if (#{p_expr}) <= 48 * (#{e_e}) else Int32(64)))"
            end

          true ->
            if SymDim.static_int?(st.pairs) and SymDim.static_int?(st.e) do
              if st.pairs <= 12 * st.e, do: "Int32(32)", else: "Int32(64)"
            else
              "(Int32(32) if (#{p_expr}) <= 12 * (#{e_e}) else Int32(64))"
            end
        end

      part_lines =
        if st.sorted_indices do
          "#{indent}ctx[].enqueue_function[_dfm_gpu_moe_sorted_scan[#{rit}, #{lit}, #{has_lhs_idx}, #{x_div_one}, #{build_tiles_str}]](d_#{st.rhs_indices}, #{l_buf}, _gqo_s_#{st.id}, _gqs_s_#{st.id}, _gqc_s_#{st.id}, #{ts_arg}, Int32(#{p_expr}), Int32(#{e_e}), Int64(#{m_lhs_e}), Int32(#{t_dim_e}), #{bm_expr}, grid_dim=1, block_dim=256)"
        else
          one_cta =
            "ctx[].enqueue_function[_dfm_gpu_moe_sort_1cta[#{rit}, #{lit}, #{has_lhs_idx}, #{x_div_one}, #{build_tiles_str}]](d_#{st.rhs_indices}, #{l_buf}, _gqo_s_#{st.id}, _gqs_s_#{st.id}, #{ts_arg}, Int32(#{p_expr}), Int32(#{e_e}), Int64(#{m_lhs_e}), Int32(#{t_dim_e}), #{bm_expr}, grid_dim=1, block_dim=256)"

          multi_cta = fn ind ->
            g_p = "min(((#{p_expr}) + 255) // 256, 65535)"

            """
            #{ind}ctx[].enqueue_memset(DeviceBuffer[DType.uint8](ctx[], _gqc_s_#{st.id}.unsafe_ptr().unsafe_bitcast[UInt8](), ((#{e_e}) + 1) * 4, owning=False), UInt8(0))
            #{ind}ctx[].enqueue_function[_dfm_gpu_moe_hist[#{rit}, #{lit}, #{has_lhs_idx}, #{x_div_one}]](d_#{st.rhs_indices}, #{l_buf}, _gqc_s_#{st.id}, Int32(#{p_expr}), Int32(#{e_e}), Int64(#{m_lhs_e}), Int32(#{t_dim_e}), grid_dim=#{g_p}, block_dim=256)
            #{ind}ctx[].enqueue_function[_dfm_gpu_moe_scan[#{build_tiles_str}]](_gqc_s_#{st.id}, _gqo_s_#{st.id}, #{ts_arg}, Int32(#{e_e}), #{bm_expr}, grid_dim=1, block_dim=1)
            #{ind}ctx[].enqueue_function[_dfm_gpu_moe_scatter[#{rit}, #{lit}, #{has_lhs_idx}, #{x_div_one}]](d_#{st.rhs_indices}, #{l_buf}, _gqc_s_#{st.id}, _gqs_s_#{st.id}, Int32(#{p_expr}), Int32(#{e_e}), Int64(#{m_lhs_e}), Int32(#{t_dim_e}), grid_dim=#{g_p}, block_dim=256)
            """
            |> String.trim_trailing()
          end

          cond do
            SymDim.static_int?(st.e) and SymDim.static_int?(st.pairs) and st.e <= 512 and
                st.pairs <= 16_384 ->
              "#{indent}#{one_cta}"

            SymDim.static_int?(st.e) and st.e > 512 ->
              multi_cta.(indent)

            SymDim.static_int?(st.pairs) and st.pairs > 16_384 ->
              multi_cta.(indent)

            SymDim.static_int?(st.e) and st.e <= 512 ->
              """
              #{indent}if (#{p_expr}) <= 16384:
              #{ind2}#{one_cta}
              #{indent}else:
              #{multi_cta.(ind2)}
              """
              |> String.trim_trailing()

            SymDim.static_int?(st.pairs) and st.pairs <= 16_384 ->
              """
              #{indent}if (#{e_e}) <= 512:
              #{ind2}#{one_cta}
              #{indent}else:
              #{multi_cta.(ind2)}
              """
              |> String.trim_trailing()

            true ->
              """
              #{indent}if (#{e_e}) <= 512 and (#{p_expr}) <= 16384:
              #{ind2}#{one_cta}
              #{indent}else:
              #{multi_cta.(ind2)}
              """
              |> String.trim_trailing()
          end
        end

      """
      #{indent}var _gqo_s_#{st.id} = DeviceBuffer[DType.int32](ctx[], _sptr.unsafe_offset(#{off_off}).unsafe_bitcast[Int32](), #{off_cnt}, owning=False)
      #{indent}var _gqs_s_#{st.id} = DeviceBuffer[DType.int32](ctx[], _sptr.unsafe_offset(#{sp_off}).unsafe_bitcast[Int32](), #{sp_cnt}, owning=False)
      #{indent}var _gqc_s_#{st.id} = DeviceBuffer[DType.int32](ctx[], _sptr.unsafe_offset(#{cnt_off}).unsafe_bitcast[Int32](), #{cnt_cnt}, owning=False)
      #{ts_decl}#{part_lines}
      """
      |> String.trim_trailing()
    end

    gemm_only_call = fn p_expr, indent ->
      offs = Map.fetch!(scratch.quant_offsets, leader_id)
      off_off = BufferPlan.to_mojo_int(Map.fetch!(offs, :offsets))
      sp_off = BufferPlan.to_mojo_int(Map.fetch!(offs, :sorted_pairs))
      off_cnt = BufferPlan.to_mojo_int(SymDim.max_one(SymDim.add(st.e, 3)))
      sp_cnt = BufferPlan.to_mojo_int(SymDim.max_one(st.pairs))
      ind2 = indent <> "    "

      cond do
        uses_m5? ->
          ts_off = BufferPlan.to_mojo_int(Map.fetch!(offs, :tile_sched))
          ts_cnt = BufferPlan.to_mojo_int(moe_tile_sched_elems(st.e, st.pairs, tile_min_bm))

          m5_call = fn kernel_name, bm_val, ind ->
            mt_e = "min(#{p_expr}, (#{e_e}) + 2 + ((#{p_expr}) // #{bm_val}))"

            "#{ind}ctx[].enqueue_function[#{kernel_name}[#{ot}, #{sct}, #{lit}, #{st.group_size}, #{has_bias}, #{has_lhs_idx}, #{x_div_one}, #{n_aligned}]](d_#{st.x}, d_#{st.packed}, d_#{st.scales}, #{b_buf}, #{l_buf}, _gqt_#{st.id}, _gqs_#{st.id}, d_#{st.out_node}, Int32(#{n_e}), Int32(#{k_e}), Int64(#{m_lhs_e}), Int32(#{t_dim_e}), grid_dim=(_gq_nt_#{st.id}, #{mt_e}), block_dim=128)"
          end

          dispatch_lines =
            cond do
              SymDim.static_int?(st.pairs) and SymDim.static_int?(st.e) and st.pairs <= 12 * st.e ->
                m5_call.("_dfm_gpu_moe_gemm_w4_apple_m5_bm32", 32, indent)

              SymDim.static_int?(st.pairs) and SymDim.static_int?(st.e) ->
                m5_call.("_dfm_gpu_moe_gemm_w4_apple_m5", 64, indent)

              true ->
                """
                #{indent}if (#{p_expr}) <= 12 * (#{e_e}):
                #{m5_call.("_dfm_gpu_moe_gemm_w4_apple_m5_bm32", 32, ind2)}
                #{indent}else:
                #{m5_call.("_dfm_gpu_moe_gemm_w4_apple_m5", 64, ind2)}
                """
                |> String.trim_trailing()
            end

          """
          #{indent}var _gqs_#{st.id} = DeviceBuffer[DType.int32](ctx[], _sptr.unsafe_offset(#{sp_off}).unsafe_bitcast[Int32](), #{sp_cnt}, owning=False)
          #{indent}var _gqt_#{st.id} = DeviceBuffer[DType.int32](ctx[], _sptr.unsafe_offset(#{ts_off}).unsafe_bitcast[Int32](), #{ts_cnt}, owning=False)
          #{indent}var _gq_nt_#{st.id} = ((#{n_e}) + 63) // 64
          #{dispatch_lines}
          """
          |> String.trim_trailing()

        uses_cuda_mma? ->
          ts_off = BufferPlan.to_mojo_int(Map.fetch!(offs, :tile_sched))
          ts_cnt = BufferPlan.to_mojo_int(moe_tile_sched_elems(st.e, st.pairs, tile_min_bm))

          cuda_call = fn bm_val, ind ->
            {bk_val, stg_val} = moe_cuda_mma_bk_stages(st, bm_val)
            mt_e = "min(min(#{p_expr}, (#{e_e}) + 2 + ((#{p_expr}) // #{bm_val})), 65535)"

            "#{ind}ctx[].enqueue_function[_dfm_gpu_moe_gemm_w4_cuda_mma[#{ot}, #{sct}, #{lit}, #{st.group_size}, #{has_bias}, #{has_lhs_idx}, #{x_div_one}, #{bm_val}, #{bk_val}, #{stg_val}]](d_#{st.x}, d_#{st.packed}, d_#{st.scales}, #{b_buf}, #{l_buf}, _gqt_#{st.id}, _gqs_#{st.id}, d_#{st.out_node}, Int32(#{n_e}), Int32(#{k_e}), Int64(#{m_lhs_e}), Int32(#{t_dim_e}), grid_dim=(_gq_nt_#{st.id}, #{mt_e}), block_dim=128)"
          end

          dispatch_lines =
            cond do
              SymDim.static_int?(st.pairs) and SymDim.static_int?(st.e) and st.pairs <= 12 * st.e ->
                cuda_call.(16, indent)

              SymDim.static_int?(st.pairs) and SymDim.static_int?(st.e) and st.pairs <= 48 * st.e ->
                cuda_call.(32, indent)

              SymDim.static_int?(st.pairs) and SymDim.static_int?(st.e) ->
                cuda_call.(64, indent)

              true ->
                """
                #{indent}if (#{p_expr}) <= 12 * (#{e_e}):
                #{cuda_call.(16, ind2)}
                #{indent}elif (#{p_expr}) <= 48 * (#{e_e}):
                #{cuda_call.(32, ind2)}
                #{indent}else:
                #{cuda_call.(64, ind2)}
                """
                |> String.trim_trailing()
            end

          """
          #{indent}var _gqs_#{st.id} = DeviceBuffer[DType.int32](ctx[], _sptr.unsafe_offset(#{sp_off}).unsafe_bitcast[Int32](), #{sp_cnt}, owning=False)
          #{indent}var _gqt_#{st.id} = DeviceBuffer[DType.int32](ctx[], _sptr.unsafe_offset(#{ts_off}).unsafe_bitcast[Int32](), #{ts_cnt}, owning=False)
          #{indent}var _gq_nt_#{st.id} = ((#{n_e}) + 63) // 64
          #{dispatch_lines}
          """
          |> String.trim_trailing()

        true ->
          gemm_fn = if st.bits == 4, do: "_dfm_gpu_moe_gemm_w4", else: "_dfm_gpu_moe_gemm_w8"

          ms_expr =
            cond do
              SymDim.static_int?(st.e) and st.e > 32 ->
                "1"

              SymDim.static_int?(st.e) ->
                "max(1, min(16, (#{p_expr}) // #{max(1, st.e * 16)}))"

              true ->
                "max(1, min(16, (#{p_expr}) // max(1, (#{e_e}) * 16))) if (#{e_e}) <= 32 else 1"
            end

          """
          #{indent}var _gqo_#{st.id} = DeviceBuffer[DType.int32](ctx[], _sptr.unsafe_offset(#{off_off}).unsafe_bitcast[Int32](), #{off_cnt}, owning=False)
          #{indent}var _gqs_#{st.id} = DeviceBuffer[DType.int32](ctx[], _sptr.unsafe_offset(#{sp_off}).unsafe_bitcast[Int32](), #{sp_cnt}, owning=False)
          #{indent}var _gq_nt_#{st.id} = ((#{n_e}) + 3) // 4
          #{indent}var _gq_ms_#{st.id} = #{ms_expr}
          #{indent}ctx[].enqueue_function[#{gemm_fn}[#{xt}, #{sct}, #{ot}, #{lit}, #{st.group_size}, #{has_bias}, #{has_lhs_idx}, #{x_div_one}]](d_#{st.x}, d_#{st.packed}, d_#{st.scales}, #{b_buf}, #{l_buf}, _gqo_#{st.id}, _gqs_#{st.id}, d_#{st.out_node}, Int32(#{p_expr}), Int32(#{e_e}), Int32(#{n_e}), Int32(#{k_e}), Int64(#{m_lhs_e}), Int32(#{t_dim_e}), Int32(_gq_ms_#{st.id}), grid_dim=(_gq_nt_#{st.id} * _gq_ms_#{st.id}, min((#{e_e}) + 1, 65535)), block_dim=128)
          """
          |> String.trim_trailing()
      end
    end

    sort_launch =
      if is_leader? and gather_quant_matmul_uses_grouped?(st) do
        sort_dims =
          [st.pairs, st.e] ++ if(st.lhs_indices, do: [st.m_lhs], else: [])

        if SymDim.static_int?(st.pairs) and SymDim.static_int?(st.e) do
          sort_only_call.(pairs_e, "        ")
          |> guard_launch(sort_dims)
        else
          xover_e = gather_qmm_gpu_crossover_mojo(st.e)

          """
                  var _gqps_#{st.id} = #{pairs_e}
                  if _gqps_#{st.id} > #{xover_e}:
          #{sort_only_call.("_gqps_#{st.id}", "            ")}
          """
          |> String.trim_trailing()
          |> guard_launch(sort_dims)
        end
      else
        ""
      end

    gemm_body =
      cond do
        not gather_quant_matmul_uses_grouped?(st) ->
          decode_call.(pairs_e, "        ")

        SymDim.static_int?(st.pairs) and SymDim.static_int?(st.e) ->
          gemm_only_call.(pairs_e, "        ")

        true ->
          xover_e = gather_qmm_gpu_crossover_mojo(st.e)

          """
                  var _gqp_#{st.id} = #{pairs_e}
                  if _gqp_#{st.id} <= #{xover_e}:
          #{decode_call.("_gqp_#{st.id}", "            ")}
                  else:
          #{gemm_only_call.("_gqp_#{st.id}", "            ")}
          """
          |> String.trim_trailing()
      end

    gemm_launch =
      guard_launch_or_zero(gemm_body, out_dims, red_dims, st.out_node, st.size, st.type)

    launch =
      if sort_launch == "",
        do: gemm_launch,
        else: sort_launch <> "\n" <> gemm_launch

    {"", launch}
  end

  defp topk_compute_dtype(t) do
    case t do
      {:f, 16} -> {:f, 32}
      {:bf, 16} -> {:f, 32}
      {:f, 32} -> {:f, 32}
      {:f, 64} -> {:f, 64}
      {:s, 8} -> {:s, 32}
      {:s, 16} -> {:s, 32}
      {:s, 32} -> {:s, 32}
      {:s, 64} -> {:s, 64}
      {:u, 8} -> {:u, 32}
      {:u, 16} -> {:u, 32}
      {:u, 32} -> {:u, 32}
      {:u, 64} -> {:u, 64}
    end
  end

  @doc false
  def emit_gpu_top_k(st) do
    it = Types.mojo_dtype(st.input_type)
    ct_nx = topk_compute_dtype(st.input_type)
    ct = Types.mojo_dtype(ct_nx)
    vt = Types.mojo_dtype(st.val_type)
    is_float = if Types.float_type?(st.input_type), do: "True", else: "False"

    norm_mode =
      case st.norm do
        :none -> 0
        :softmax -> 1
        :sum -> 2
      end

    rows_e = BufferPlan.to_mojo_int(st.rows)
    cols_e = BufferPlan.to_mojo_int(st.cols)

    warp_call = fn max_per_lane, ind ->
      gx = "min(((#{rows_e}) + (128 // WARP_SIZE) - 1) // (128 // WARP_SIZE), 65535)"

      "#{ind}ctx[].enqueue_function[_dfm_gpu_topk_warp[#{it}, #{ct}, #{vt}, #{is_float}, #{st.k}, #{norm_mode}, #{max_per_lane}]](d_#{st.input}, d_#{st.val_node}, d_#{st.idx_node}, Int64(#{rows_e}), Int32(#{cols_e}), grid_dim=#{gx}, block_dim=128)"
    end

    block_call = fn ind ->
      gx = "min(#{rows_e}, 65535)"

      "#{ind}ctx[].enqueue_function[_dfm_gpu_topk_block[#{it}, #{ct}, #{vt}, #{is_float}, #{st.k}, #{norm_mode}]](d_#{st.input}, d_#{st.val_node}, d_#{st.idx_node}, Int64(#{rows_e}), Int32(#{cols_e}), grid_dim=#{gx}, block_dim=256)"
    end

    body =
      cond do
        SymDim.static_int?(st.cols) and st.cols <= 64 ->
          warp_call.(2, "        ")

        SymDim.static_int?(st.cols) and st.cols <= 128 ->
          warp_call.(4, "        ")

        SymDim.static_int?(st.cols) and st.cols <= 256 ->
          warp_call.(8, "        ")

        SymDim.static_int?(st.cols) ->
          block_call.("        ")

        true ->
          """
                  if (#{cols_e}) <= 256:
          #{warp_call.(8, "            ")}
                  else:
          #{block_call.("            ")}
          """
          |> String.trim_trailing()
      end

    launch = guard_launch(body, [st.rows])
    {"", launch}
  end

  ## General Fused Zero-Temp vec4 Weighted Combine (+ Optional Residual Add + Cast)

  @doc false
  def emit_gpu_weighted_combine(st) do
    xt = Types.mojo_dtype(st.x_type)
    wt = Types.mojo_dtype(st.weights_type)
    has_res = if st.residual, do: "True", else: "False"
    rt = if st.residual, do: Types.mojo_dtype(st.res_type), else: xt
    ot = Types.mojo_dtype(st.type)
    res_buf = if st.residual, do: "d_#{st.residual}", else: "d_#{st.x}"

    rg_mode =
      case Map.get(st, :res_gate_mode, :none) do
        :none -> 0
        :mul -> 1
        :sigmoid_mul -> 2
      end

    gt = if rg_mode != 0, do: Types.mojo_dtype(st.res_gate_type), else: xt
    rg_buf = if rg_mode != 0, do: "d_#{st.res_gate}", else: "d_#{st.x}"
    rg_bcast = if Map.get(st, :res_gate_bcast?, false), do: "True", else: "False"
    rg_round = if Map.get(st, :res_gate_round?, false), do: "True", else: "False"
    round_acc = if Map.get(st, :res_round_acc?, false), do: "True", else: "False"
    m_e = BufferPlan.to_mojo_int(st.m_outer)
    k_e = BufferPlan.to_mojo_int(st.k)
    d_e = BufferPlan.to_mojo_int(st.d)
    gx = "((((#{d_e}) + 3) // 4) + 127) // 128"
    gy = "min(#{m_e}, 65535)"

    launch =
      "        ctx[].enqueue_function[_dfm_gpu_weighted_combine[#{xt}, #{wt}, #{rt}, #{ot}, #{gt}, #{has_res}, #{rg_mode}, #{rg_bcast}, #{rg_round}, #{round_acc}]](d_#{st.x}, d_#{st.weights}, #{res_buf}, #{rg_buf}, d_#{st.out_node}, Int32(#{m_e}), Int32(#{k_e}), Int32(#{d_e}), grid_dim=(#{gx}, #{gy}), block_dim=128)"
      |> guard_launch([st.m_outer, st.d])

    {"", launch}
  end
end
