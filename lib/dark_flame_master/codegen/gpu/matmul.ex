defmodule DarkFlameMaster.Codegen.GPU.MatMul do
  @moduledoc false

  alias DarkFlameMaster.{BufferPlan, HardwarePolicy, SymDim, Types}
  alias DarkFlameMaster.Codegen.Ops

  import DarkFlameMaster.Codegen.GPU.Common

  import DarkFlameMaster.Codegen.GPU.LibCore,
    only: [arch_is_nvidia_expr: 0]

  @block_1d 256
  @tile_2d 16
  @vec_width 4

  @doc false
  def collect_stage_fp8_intervals({:dot, st}, idx) do
    if (simple_fp8_gemm?(st) or batched_fp8_gemm?(st)) and not SymDim.static_eq?(st.size, 0) do
      work_bw = if st.type == {:f, 32}, do: 4, else: 2
      a_sz = Types.shape_size(st.lhs_shape)
      b_sz = Types.shape_size(st.rhs_shape)
      a_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(a_sz), work_bw), 256)
      b_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(b_sz), work_bw), 256)

      c_entry =
        if st.type in [{:f, 16}, {:f, 32}] do
          nil
        else
          c_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(st.size), 2), 256)
          {{:fp8, st.id, :c}, idx, idx, c_bytes}
        end

      [
        {{:fp8, st.id, :a}, idx, idx, a_bytes},
        {{:fp8, st.id, :b}, idx, idx, b_bytes},
        c_entry
      ]
      |> Enum.reject(&is_nil/1)
    else
      []
    end
  end

  def collect_stage_fp8_intervals(_stage, _idx), do: []

  @doc false
  def collect_stage_dot_intervals({:dot, st}, idx) do
    if SymDim.static_eq?(st.size, 0) or small_n_mixed_f32_gemm?(st) do
      []
    else
      case classify_float_dot(st) do
        {:gemm_2d, plan} ->
          if SymDim.static_eq?(plan.k, 0) do
            []
          else
            bw = Types.byte_width(st.type)

            a_bytes =
              SymDim.align_up(
                SymDim.mul(SymDim.max_one(Types.shape_size(st.lhs_shape)), bw),
                256
              )

            b_bytes =
              SymDim.align_up(
                SymDim.mul(SymDim.max_one(Types.shape_size(st.rhs_shape)), bw),
                256
              )

            c_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(st.size), bw), 256)

            [
              if(plan.a_trans, do: {{:dot, st.id, :a}, idx, idx, a_bytes}),
              if(plan.b_trans, do: {{:dot, st.id, :b}, idx, idx, b_bytes}),
              if(plan.out_trans, do: {{:dot, st.id, :c}, idx, idx, c_bytes})
            ]
            |> Enum.reject(&is_nil/1)
          end

        {:gemm_batched, plan} ->
          if SymDim.static_eq?(plan.k, 0) do
            []
          else
            bw = Types.byte_width(st.type)

            a_bytes =
              SymDim.align_up(
                SymDim.mul(SymDim.max_one(Types.shape_size(st.lhs_shape)), bw),
                256
              )

            b_bytes =
              SymDim.align_up(
                SymDim.mul(SymDim.max_one(Types.shape_size(st.rhs_shape)), bw),
                256
              )

            [
              if(plan.a_trans, do: {{:dot, st.id, :a}, idx, idx, a_bytes}),
              if(plan.b_trans, do: {{:dot, st.id, :b}, idx, idx, b_bytes})
            ]
            |> Enum.reject(&is_nil/1)
          end

        :general ->
          []
      end
    end
  end

  def collect_stage_dot_intervals(_stage, _idx), do: []

  defp dynamic_batch_float_gemm?(st, plan) do
    st.type != {:bf, 16} and not SymDim.static_int?(plan.batch)
  end

  defp fast_loop_batched_gemm?(st, plan) do
    if st.type != {:bf, 16} do
      mn = SymDim.mul(plan.m, plan.n)

      SymDim.static_int?(plan.batch) and plan.batch <= 64 and
        (not SymDim.static_int?(mn) or SymDim.static_gte?(mn, 16_384))
    else
      false
    end
  end

  defp contiguous_asc?([first | _] = list) do
    list == Enum.to_list(first..(first + length(list) - 1)//1)
  end

  defp contiguous_asc?(_), do: false

  @doc false
  def classify_float_dot(st) do
    if st.lhs_type == st.type and st.rhs_type == st.type and
         st.type in [{:f, 32}, {:f, 64}, {:f, 16}, {:bf, 16}] and
         length(st.c1) == length(st.c2) and
         length(st.b1) == length(st.b2) and
         contiguous_asc?(st.c1) and contiguous_asc?(st.c2) do
      dims1 = Tuple.to_list(st.lhs_shape)
      dims2 = Tuple.to_list(st.rhs_shape)
      r1 = length(dims1)
      r2 = length(dims2)
      nb = length(st.b1)
      c1_start = hd(st.c1)
      c1_end = List.last(st.c1)
      c2_start = hd(st.c2)
      c2_end = List.last(st.c2)
      free1_empty? = nb + length(st.c1) == r1
      free2_empty? = nb + length(st.c2) == r2

      cond do
        free1_empty? and free2_empty? ->
          :general

        nb == 0 ->
          l1 = dims1 |> Enum.take(c1_start) |> Enum.reduce(1, &SymDim.mul(&2, &1))
          k = st.c1 |> Enum.map(&Enum.at(dims1, &1)) |> Enum.reduce(1, &SymDim.mul(&2, &1))
          r1_sz = dims1 |> Enum.drop(c1_end + 1) |> Enum.reduce(1, &SymDim.mul(&2, &1))
          l2 = dims2 |> Enum.take(c2_start) |> Enum.reduce(1, &SymDim.mul(&2, &1))
          r2_sz = dims2 |> Enum.drop(c2_end + 1) |> Enum.reduce(1, &SymDim.mul(&2, &1))
          m = SymDim.mul(l1, r1_sz)
          n = SymDim.mul(l2, r2_sz)

          swap_ab? =
            SymDim.static_eq?(l1, 1) and not SymDim.static_eq?(r1_sz, 1) and
              SymDim.static_eq?(r2_sz, 1) and
              (SymDim.static_eq?(n, 1) or
                 (SymDim.static_int?(n) and SymDim.static_int?(k) and n < k))

          if swap_ab? do
            out_trans = if SymDim.static_eq?(n, 1), do: nil, else: {1, n, m}

            {:gemm_2d,
             %{
               m: m,
               n: n,
               k: k,
               swap_ab?: true,
               a_trans: nil,
               b_trans: nil,
               transpose_b?: false,
               out_trans: out_trans
             }}
          else
            a_trans = if SymDim.static_eq?(r1_sz, 1), do: nil, else: {l1, k, r1_sz}

            {b_trans, transpose_b?} =
              cond do
                SymDim.static_eq?(l2, 1) -> {nil, false}
                SymDim.static_eq?(r2_sz, 1) -> {nil, true}
                true -> {{l2, k, r2_sz}, true}
              end

            {:gemm_2d,
             %{
               m: m,
               n: n,
               k: k,
               swap_ab?: false,
               a_trans: a_trans,
               b_trans: b_trans,
               transpose_b?: transpose_b?,
               out_trans: nil
             }}
          end

        st.b1 == Enum.to_list(0..(nb - 1)//1) and st.b2 == st.b1 and
          c1_start >= nb and c2_start >= nb ->
          batch = dims1 |> Enum.take(nb) |> Enum.reduce(1, &SymDim.mul(&2, &1))
          l1 = dims1 |> Enum.slice(nb, c1_start - nb) |> Enum.reduce(1, &SymDim.mul(&2, &1))
          k = st.c1 |> Enum.map(&Enum.at(dims1, &1)) |> Enum.reduce(1, &SymDim.mul(&2, &1))
          r1_sz = dims1 |> Enum.drop(c1_end + 1) |> Enum.reduce(1, &SymDim.mul(&2, &1))
          l2 = dims2 |> Enum.slice(nb, c2_start - nb) |> Enum.reduce(1, &SymDim.mul(&2, &1))
          r2_sz = dims2 |> Enum.drop(c2_end + 1) |> Enum.reduce(1, &SymDim.mul(&2, &1))
          m = SymDim.mul(l1, r1_sz)
          n = SymDim.mul(l2, r2_sz)

          a_trans =
            if SymDim.static_eq?(r1_sz, 1), do: nil, else: {SymDim.mul(batch, l1), k, r1_sz}

          {b_trans, transpose_b?} =
            cond do
              SymDim.static_eq?(l2, 1) -> {nil, false}
              SymDim.static_eq?(r2_sz, 1) -> {nil, true}
              true -> {{SymDim.mul(batch, l2), k, r2_sz}, true}
            end

          {:gemm_batched,
           %{
             batch: batch,
             m: m,
             n: n,
             k: k,
             a_trans: a_trans,
             b_trans: b_trans,
             transpose_b?: transpose_b?
           }}

        true ->
          :general
      end
    else
      :general
    end
  end

  @doc false
  def simple_gemm?(st) do
    tuple_size(st.lhs_shape) == 2 and tuple_size(st.rhs_shape) == 2 and
      st.c1 == [1] and st.b1 == [] and st.c2 in [[0], [1]] and st.b2 == [] and
      st.lhs_type == st.type and st.rhs_type == st.type
  end

  defp simple_transpose_b?(st), do: st.c2 == [1]

  @doc false
  def batched_gemm?(st) do
    r1 = tuple_size(st.lhs_shape)
    r2 = tuple_size(st.rhs_shape)
    nb = length(st.b1)

    r1 >= 3 and r1 == r2 and nb == r1 - 2 and
      st.b1 == Enum.to_list(0..(nb - 1)//1) and
      st.b2 == st.b1 and
      st.c1 == [r1 - 1] and st.c2 in [[r2 - 2], [r2 - 1]] and
      st.lhs_type == st.type and st.rhs_type == st.type
  end

  defp batched_transpose_b?(st), do: st.c2 == [tuple_size(st.rhs_shape) - 1]

  @doc false
  def simple_fp8_gemm?(st) do
    tuple_size(st.lhs_shape) == 2 and tuple_size(st.rhs_shape) == 2 and
      st.c1 == [1] and st.b1 == [] and st.c2 in [[0], [1]] and st.b2 == [] and
      st.lhs_type in [{:f8_e4m3fn, 8}, {:f, 8}] and st.rhs_type == st.lhs_type and
      st.type in [st.lhs_type, {:f, 16}, {:bf, 16}, {:f, 32}]
  end

  @doc false
  def batched_fp8_gemm?(st) do
    r1 = tuple_size(st.lhs_shape)
    r2 = tuple_size(st.rhs_shape)
    nb = length(st.b1)

    r1 >= 3 and r1 == r2 and nb == r1 - 2 and
      st.b1 == Enum.to_list(0..(nb - 1)//1) and
      st.b2 == st.b1 and
      st.c1 == [r1 - 1] and st.c2 in [[r2 - 2], [r2 - 1]] and
      st.lhs_type in [{:f8_e4m3fn, 8}, {:f, 8}] and st.rhs_type == st.lhs_type and
      st.type in [st.lhs_type, {:f, 16}, {:bf, 16}, {:f, 32}]
  end

  @doc false
  def emit_linalg_gemm_2d(st, plan, scratch, %{apple_fb?: apple_fb?, allow_tf32?: allow_tf32?}) do
    if SymDim.static_eq?(plan.k, 0) do
      {"", guard_launch_or_zero("", [plan.m, plan.n], [0], st.out_node, st.size, st.type)}
    else
      dt = Types.mojo_dtype(st.type)
      sc = Types.mojo_scalar(st.type)
      dot_offs = Map.get(scratch.dot_offsets, st.id, %{})

      {m, n, k, transpose_b?, a_buf, b_buf, c_buf, prep_lines, post_lines} =
        if plan.swap_ab? do
          {c_prep, c_buf, c_post} =
            case plan.out_trans do
              {1, tr, tc} ->
                c_off = BufferPlan.to_mojo_int(Map.fetch!(dot_offs, :c))
                c_cnt = BufferPlan.to_mojo_int(SymDim.max_one(st.size))

                {
                  [
                    "        var _dc_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{c_off}).unsafe_bitcast[#{sc}](), #{c_cnt}, owning=False)"
                  ],
                  "_dc_#{st.id}",
                  [
                    emit_tiled_transpose_launch(
                      st.type,
                      "_dc_#{st.id}",
                      "d_#{st.out_node}",
                      1,
                      tr,
                      tc
                    )
                  ]
                }

              nil ->
                {[], "d_#{st.out_node}", []}
            end

          {plan.n, plan.m, plan.k, false, "d_#{st.rhs}", "d_#{st.lhs}", c_buf, c_prep, c_post}
        else
          {a_prep, a_buf} =
            case plan.a_trans do
              {tb, tr, tc} ->
                a_off = BufferPlan.to_mojo_int(Map.fetch!(dot_offs, :a))
                a_cnt = BufferPlan.to_mojo_int(SymDim.max_one(Types.shape_size(st.lhs_shape)))

                {
                  [
                    "        var _da_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{a_off}).unsafe_bitcast[#{sc}](), #{a_cnt}, owning=False)",
                    emit_tiled_transpose_launch(
                      st.type,
                      "d_#{st.lhs}",
                      "_da_#{st.id}",
                      tb,
                      tr,
                      tc
                    )
                  ],
                  "_da_#{st.id}"
                }

              nil ->
                {[], "d_#{st.lhs}"}
            end

          {b_prep, b_buf} =
            case plan.b_trans do
              {tb, tr, tc} ->
                b_off = BufferPlan.to_mojo_int(Map.fetch!(dot_offs, :b))
                b_cnt = BufferPlan.to_mojo_int(SymDim.max_one(Types.shape_size(st.rhs_shape)))

                {
                  [
                    "        var _db_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{b_off}).unsafe_bitcast[#{sc}](), #{b_cnt}, owning=False)",
                    emit_tiled_transpose_launch(
                      st.type,
                      "d_#{st.rhs}",
                      "_db_#{st.id}",
                      tb,
                      tr,
                      tc
                    )
                  ],
                  "_db_#{st.id}"
                }

              nil ->
                {[], "d_#{st.rhs}"}
            end

          {plan.m, plan.n, plan.k, plan.transpose_b?, a_buf, b_buf, "d_#{st.out_node}",
           a_prep ++ b_prep, []}
        end

      b_dims = if transpose_b?, do: [n, k], else: [k, n]

      core_launch =
        cond do
          not allow_tf32? and st.type == {:f, 32} ->
            emit_strict_f32_matmul_call(
              st.id,
              a_buf,
              b_buf,
              c_buf,
              m,
              n,
              k,
              transpose_b?,
              apple_fb?,
              "        "
            )

          apple_fb? ->
            emit_apple_fallback_matmul_call(
              st.id,
              dt,
              sc,
              a_buf,
              b_buf,
              c_buf,
              m,
              n,
              k,
              transpose_b?,
              "        "
            )

          true ->
            mm_call =
              if transpose_b?,
                do: "matmul[transpose_b=True](_tc_#{st.id}, _ta_#{st.id}, _tb_#{st.id}, ctx[])",
                else: "matmul(_tc_#{st.id}, _ta_#{st.id}, _tb_#{st.id}, ctx[])"

            tb_bool = if transpose_b?, do: "True", else: "False"
            dispatch_call = "        #{mm_call}"

            m_e = BufferPlan.to_mojo_int(m)
            n_e = BufferPlan.to_mojo_int(n)
            k_e = BufferPlan.to_mojo_int(k)

            hw_launch =
              """
                      var _ta_#{st.id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(#{a_buf}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major([m, k])})
                      var _tb_#{st.id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(#{b_buf}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major(b_dims)})
                      var _tc_#{st.id} = TileTensor(Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(#{c_buf}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major([m, n])})
                      if ctx[].api() == "hip":
                          ctx[].synchronize()
              #{dispatch_call}
              """
              |> String.trim_trailing()

            cond do
              st.type == {:bf, 16} ->
                # Workaround for Mojo 1.3.0 CUDA bf16 linalg.matmul bugs (#7965, #7165, #6883)
                # and AMD gfx942 bf16 gemv_split_k LLVM fdot2 ISel crash / gfx1201 bf16 corruption:
                # https://github.com/modular/modular/issues/7965
                # https://github.com/modular/modular/issues/7165
                # https://github.com/modular/modular/issues/6883
                """
                        comptime if #{arch_is_gfx10_expr()}:
                            ctx[].enqueue_function[_dfm_apple_gemm_fb[#{dt}, #{tb_bool}]](#{a_buf}.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), #{b_buf}.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), #{c_buf}.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), Int64(#{m_e}), Int64(#{n_e}), Int64(#{k_e}), grid_dim=((#{m_e}) * (#{n_e}) + 255) // 256, block_dim=256)
                        elif #{arch_is_nvidia_expr()} or #{arch_is_amd_expr()}:
                            if ctx[].api() == "hip":
                                ctx[].synchronize()
                            var _ta_#{st.id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(#{a_buf}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major([m, k])})
                            var _tb_#{st.id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(#{b_buf}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major(b_dims)})
                            var _tc_#{st.id} = TileTensor(Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(#{c_buf}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major([m, n])})
                            vendor_blas.matmul(ctx[], _tc_#{st.id}, _ta_#{st.id}, _tb_#{st.id}, c_row_major=True, transpose_b=#{tb_bool})
                        else:
                #{String.replace(hw_launch, "\n", "\n    ") |> then(&("    " <> &1))}
                """
                |> String.trim_trailing()

              st.type == {:f, 16} ->
                """
                        comptime if #{arch_is_gfx10_expr()}:
                            ctx[].enqueue_function[_dfm_apple_gemm_fb[#{dt}, #{tb_bool}]](#{a_buf}.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), #{b_buf}.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), #{c_buf}.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), Int64(#{m_e}), Int64(#{n_e}), Int64(#{k_e}), grid_dim=((#{m_e}) * (#{n_e}) + 255) // 256, block_dim=256)
                        else:
                #{String.replace(hw_launch, "\n", "\n    ") |> then(&("    " <> &1))}
                """
                |> String.trim_trailing()

              st.type == {:f, 32} ->
                # Workaround for AMD RDNA4 stock f32 matmul 10-20x slowdown vs rocBLAS:
                # https://github.com/modular/modular/issues/7331
                """
                        comptime if #{arch_is_amd_expr()}:
                            var _ta_#{st.id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(#{a_buf}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major([m, k])})
                            var _tb_#{st.id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(#{b_buf}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major(b_dims)})
                            var _tc_#{st.id} = TileTensor(Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(#{c_buf}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major([m, n])})
                            ctx[].synchronize()
                            vendor_blas.matmul(ctx[], _tc_#{st.id}, _ta_#{st.id}, _tb_#{st.id}, c_row_major=True, transpose_b=#{tb_bool})
                        else:
                #{String.replace(hw_launch, "\n", "\n    ") |> then(&("    " <> &1))}
                """
                |> String.trim_trailing()

              true ->
                hw_launch
            end
        end

      launch =
        (prep_lines ++ [core_launch] ++ post_lines)
        |> Enum.join("\n")
        |> guard_launch_or_zero([plan.m, plan.n], [plan.k], st.out_node, st.size, st.type)

      {"", launch}
    end
  end

  defp fp8_vendor_cublaslt_arch_cond(include_native_nt_archs? \\ true) do
    HardwarePolicy.mojo_cond(:fp8_e4m3_vendor_cublaslt,
      include_native_nt_archs?: include_native_nt_archs?
    )
  end

  defp fp8_native_arch_cond({:f8_e4m3fn, 8}, include_sm90?) do
    HardwarePolicy.mojo_cond(:fp8_e4m3_native_f16, include_sm90?: include_sm90?)
  end

  defp fp8_native_arch_cond({:f, 8}, _include_sm90?) do
    HardwarePolicy.mojo_cond(:fp8_e5m2_native)
  end

  defp sm89_fp8_alignment(n, k) do
    cond do
      SymDim.static_int?(n) and SymDim.static_int?(k) and rem(n, 16) == 0 and rem(k, 16) == 0 ->
        :aligned

      (SymDim.static_int?(n) and rem(n, 16) != 0) or (SymDim.static_int?(k) and rem(k, 16) != 0) ->
        :unaligned

      true ->
        :dynamic
    end
  end

  defp emit_sm89_fp8_vendor_lines(st, m, n, k, transpose_b?, b_off, b_cnt, out_buf, indent) do
    {b_prep, b_buf} =
      if transpose_b? do
        {[], "d_#{st.rhs}"}
      else
        {[
           "#{indent}var _fbt_#{st.id} = DeviceBuffer[DType.float8_e4m3fn](ctx[], _sptr.unsafe_offset(#{b_off}).unsafe_bitcast[Scalar[DType.float8_e4m3fn]](), #{b_cnt}, owning=False)",
           emit_tiled_transpose_launch(
             {:f8_e4m3fn, 8},
             "d_#{st.rhs}",
             "_fbt_#{st.id}",
             1,
             k,
             n,
             indent
           )
         ], "_fbt_#{st.id}"}
      end

    Enum.join(
      b_prep ++
        [
          "#{indent}var _tfa_#{st.id} = TileTensor(Pointer[Scalar[DType.float8_e4m3fn], ImmAnyOrigin](unsafe_from_address=Int(d_#{st.lhs}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major([m, k])})",
          "#{indent}var _tfb_#{st.id} = TileTensor(Pointer[Scalar[DType.float8_e4m3fn], ImmAnyOrigin](unsafe_from_address=Int(#{b_buf}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major([n, k])})",
          "#{indent}var _tfc_#{st.id} = TileTensor(#{out_buf}, #{BufferPlan.to_mojo_row_major([m, n])})",
          "#{indent}vendor_matmul[transpose_b=True](_tfc_#{st.id}, _tfa_#{st.id}, _tfb_#{st.id}, ctx[])"
        ],
      "\n"
    )
  end

  @doc false
  def emit_gpu_fp8_gemm_2d(st, scratch, %{apple_fb?: apple_fb?}) do
    {m, k} = st.lhs_shape
    transpose_b? = simple_transpose_b?(st)
    n = if transpose_b?, do: elem(st.rhs_shape, 0), else: elem(st.rhs_shape, 1)
    b_dims = if transpose_b?, do: [n, k], else: [k, n]
    in_dt = Types.mojo_dtype(st.lhs_type)
    in_sc = Types.mojo_scalar(st.lhs_type)
    out_dt = Types.mojo_dtype(st.type)
    offs = Map.fetch!(scratch.fp8_offsets, st.id)
    a_off = BufferPlan.to_mojo_int(Map.fetch!(offs, :a))
    b_off = BufferPlan.to_mojo_int(Map.fetch!(offs, :b))
    a_sz = Types.shape_size(st.lhs_shape)
    b_sz = Types.shape_size(st.rhs_shape)
    a_cnt = BufferPlan.to_mojo_int(SymDim.max_one(a_sz))
    b_cnt = BufferPlan.to_mojo_int(SymDim.max_one(b_sz))
    a_grid = BufferPlan.to_mojo_int(SymDim.ceil_div(SymDim.ceil_div(a_sz, 4), @block_1d))
    b_grid = BufferPlan.to_mojo_int(SymDim.ceil_div(SymDim.ceil_div(b_sz, 4), @block_1d))
    a_e = BufferPlan.to_mojo_int(a_sz)
    b_e = BufferPlan.to_mojo_int(b_sz)
    n_e = BufferPlan.to_mojo_int(n)
    k_e = BufferPlan.to_mojo_int(k)
    sm89_align = if st.lhs_type == {:f8_e4m3fn, 8}, do: sm89_fp8_alignment(n, k), else: :unaligned

    launch =
      if st.type == {:f, 32} do
        # Promote FP8 -> Float32 and compute directly into Float32 output buffer (zero saturation),
        # or dispatch cuBLASLt native FP8->Float32 Tensor Cores on sm_89 when N and K are 16-aligned.
        fallback_f32 =
          if apple_fb? do
            mm_lines =
              emit_apple_fallback_matmul_call(
                "#{st.id}_fp8",
                "DType.float32",
                "Float32",
                "_fa_#{st.id}",
                "_fb_#{st.id}",
                "d_#{st.out_node}",
                m,
                n,
                k,
                transpose_b?,
                "        "
              )

            """
                    var _fa_#{st.id} = DeviceBuffer[DType.float32](ctx[], _sptr.unsafe_offset(#{a_off}).unsafe_bitcast[Float32](), #{a_cnt}, owning=False)
                    var _fb_#{st.id} = DeviceBuffer[DType.float32](ctx[], _sptr.unsafe_offset(#{b_off}).unsafe_bitcast[Float32](), #{b_cnt}, owning=False)
                    ctx[].enqueue_function[_dfm_gpu_fp8_to_f32[#{in_dt}]](d_#{st.lhs}, _fa_#{st.id}, Int64(#{a_e}), grid_dim=#{a_grid}, block_dim=#{@block_1d})
                    ctx[].enqueue_function[_dfm_gpu_fp8_to_f32[#{in_dt}]](d_#{st.rhs}, _fb_#{st.id}, Int64(#{b_e}), grid_dim=#{b_grid}, block_dim=#{@block_1d})
            #{mm_lines}
            """
            |> String.trim_trailing()
          else
            mm_call =
              if transpose_b?,
                do:
                  "matmul[transpose_b=True](_tfc_#{st.id}, _tfa_#{st.id}, _tfb_#{st.id}, ctx[])",
                else: "matmul(_tfc_#{st.id}, _tfa_#{st.id}, _tfb_#{st.id}, ctx[])"

            tb_bool = if transpose_b?, do: "True", else: "False"

            # Route AMD f32 fallback matmul via rocBLAS (#7331):
            # https://github.com/modular/modular/issues/7331
            """
                    var _fa_#{st.id} = DeviceBuffer[DType.float32](ctx[], _sptr.unsafe_offset(#{a_off}).unsafe_bitcast[Float32](), #{a_cnt}, owning=False)
                    var _fb_#{st.id} = DeviceBuffer[DType.float32](ctx[], _sptr.unsafe_offset(#{b_off}).unsafe_bitcast[Float32](), #{b_cnt}, owning=False)
                    ctx[].enqueue_function[_dfm_gpu_fp8_to_f32[#{in_dt}]](d_#{st.lhs}, _fa_#{st.id}, Int64(#{a_e}), grid_dim=#{a_grid}, block_dim=#{@block_1d})
                    ctx[].enqueue_function[_dfm_gpu_fp8_to_f32[#{in_dt}]](d_#{st.rhs}, _fb_#{st.id}, Int64(#{b_e}), grid_dim=#{b_grid}, block_dim=#{@block_1d})
                    var _tfa_#{st.id} = TileTensor(Pointer[Float32, ImmAnyOrigin](unsafe_from_address=Int(_fa_#{st.id}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major([m, k])})
                    var _tfb_#{st.id} = TileTensor(Pointer[Float32, ImmAnyOrigin](unsafe_from_address=Int(_fb_#{st.id}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major(b_dims)})
                    var _tfc_#{st.id} = TileTensor(Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(d_#{st.out_node}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major([m, n])})
                    comptime if #{arch_is_amd_expr()}:
                        ctx[].synchronize()
                        vendor_blas.matmul(ctx[], _tfc_#{st.id}, _tfa_#{st.id}, _tfb_#{st.id}, c_row_major=True, transpose_b=#{tb_bool})
                    else:
                        #{mm_call}
            """
            |> String.trim_trailing()
          end

        cond do
          apple_fb? or sm89_align == :unaligned ->
            fallback_f32

          sm89_align == :aligned ->
            vendor_body =
              emit_sm89_fp8_vendor_lines(
                st,
                m,
                n,
                k,
                transpose_b?,
                b_off,
                b_cnt,
                "d_#{st.out_node}",
                "            "
              )

            """
                    comptime if #{fp8_vendor_cublaslt_arch_cond()}:
            #{vendor_body}
                    else:
            #{indent_gpu_block(fallback_f32, "    ")}
            """
            |> String.trim_trailing()

          true ->
            vendor_body =
              emit_sm89_fp8_vendor_lines(
                st,
                m,
                n,
                k,
                transpose_b?,
                b_off,
                b_cnt,
                "d_#{st.out_node}",
                "                "
              )

            """
                    comptime if #{fp8_vendor_cublaslt_arch_cond()}:
                        if ((#{n_e}) % 16 == 0) and ((#{k_e}) % 16 == 0):
            #{vendor_body}
                        else:
            #{indent_gpu_block(fallback_f32, "        ")}
                    else:
            #{indent_gpu_block(fallback_f32, "    ")}
            """
            |> String.trim_trailing()
        end
      else
        sm90_bf16_nt? =
          not apple_fb? and st.lhs_type == {:f8_e4m3fn, 8} and transpose_b? and
            st.type != {:f, 16}

        {c_decl, c_buf, c_post} =
          if st.type == {:f, 16} do
            {[], "d_#{st.out_node}", []}
          else
            c_off = BufferPlan.to_mojo_int(Map.fetch!(offs, :c))
            c_cnt = BufferPlan.to_mojo_int(SymDim.max_one(st.size))

            c_grid =
              BufferPlan.to_mojo_int(SymDim.ceil_div(SymDim.ceil_div(st.size, 4), @block_1d))

            c_e = BufferPlan.to_mojo_int(st.size)

            out_k =
              if st.type == {:f, 8},
                do: "_dfm_gpu_f16_to_e5m2",
                else: "_dfm_gpu_f16_to_out[#{out_dt}]"

            {
              [
                "        var _fc_#{st.id} = DeviceBuffer[DType.float16](ctx[], _sptr.unsafe_offset(#{c_off}).unsafe_bitcast[Float16](), #{c_cnt}, owning=False)"
              ],
              "_fc_#{st.id}",
              [
                "        ctx[].enqueue_function[#{out_k}](_fc_#{st.id}, d_#{st.out_node}, Int64(#{c_e}), grid_dim=#{c_grid}, block_dim=#{@block_1d})"
              ]
            }
          end

        cond do
          apple_fb? ->
            mm =
              emit_apple_fallback_matmul_call(
                "#{st.id}_fp8",
                "DType.float16",
                "Float16",
                "_fa_#{st.id}",
                "_fb_#{st.id}",
                c_buf,
                m,
                n,
                k,
                transpose_b?,
                "        "
              )

            core = [
              "        var _fa_#{st.id} = DeviceBuffer[DType.float16](ctx[], _sptr.unsafe_offset(#{a_off}).unsafe_bitcast[Float16](), #{a_cnt}, owning=False)",
              "        var _fb_#{st.id} = DeviceBuffer[DType.float16](ctx[], _sptr.unsafe_offset(#{b_off}).unsafe_bitcast[Float16](), #{b_cnt}, owning=False)",
              "        ctx[].enqueue_function[_dfm_gpu_fp8_to_f16[#{in_dt}]](d_#{st.lhs}, _fa_#{st.id}, Int64(#{a_e}), grid_dim=#{a_grid}, block_dim=#{@block_1d})",
              "        ctx[].enqueue_function[_dfm_gpu_fp8_to_f16[#{in_dt}]](d_#{st.rhs}, _fb_#{st.id}, Int64(#{b_e}), grid_dim=#{b_grid}, block_dim=#{@block_1d})",
              mm
            ]

            Enum.join(c_decl ++ core ++ c_post, "\n")

          sm90_bf16_nt? ->
            # On sm_90, MAX's e4m3fn transpose_b=True WGMMA tile writer rejects Float16
            # output (tile_io dtype constraint), while BFloat16 output compiles cleanly.
            # On sm_89, MAX matmul has no native FP8 dispatch; use cuBLASLt vendor_matmul directly.
            c_off = BufferPlan.to_mojo_int(Map.fetch!(offs, :c))
            c_cnt = BufferPlan.to_mojo_int(SymDim.max_one(st.size))

            c_grid =
              BufferPlan.to_mojo_int(SymDim.ceil_div(SymDim.ceil_div(st.size, 4), @block_1d))

            c_e = BufferPlan.to_mojo_int(st.size)

            out_k_f16 =
              if st.type == {:f, 8},
                do: "_dfm_gpu_f16_to_e5m2",
                else: "_dfm_gpu_f16_to_out[#{out_dt}]"

            out_k_bf16 =
              if st.type == {:f, 8},
                do: "_dfm_gpu_bf16_to_e5m2",
                else: "_dfm_gpu_bf16_to_out[#{out_dt}]"

            mm_call =
              "matmul[transpose_b=True](_tfc_#{st.id}, _tfa_#{st.id}, _tfb_#{st.id}, ctx[])"

            native_cond = fp8_native_arch_cond(st.lhs_type, false)

            upcast_else_body =
              """
                          var _fc_#{st.id} = DeviceBuffer[DType.float16](ctx[], _sptr.unsafe_offset(#{c_off}).unsafe_bitcast[Float16](), #{c_cnt}, owning=False)
                          var _fa_#{st.id} = DeviceBuffer[DType.float16](ctx[], _sptr.unsafe_offset(#{a_off}).unsafe_bitcast[Float16](), #{a_cnt}, owning=False)
                          var _fb_#{st.id} = DeviceBuffer[DType.float16](ctx[], _sptr.unsafe_offset(#{b_off}).unsafe_bitcast[Float16](), #{b_cnt}, owning=False)
                          ctx[].enqueue_function[_dfm_gpu_fp8_to_f16[#{in_dt}]](d_#{st.lhs}, _fa_#{st.id}, Int64(#{a_e}), grid_dim=#{a_grid}, block_dim=#{@block_1d})
                          ctx[].enqueue_function[_dfm_gpu_fp8_to_f16[#{in_dt}]](d_#{st.rhs}, _fb_#{st.id}, Int64(#{b_e}), grid_dim=#{b_grid}, block_dim=#{@block_1d})
                          comptime if #{arch_is_gfx10_expr()}:
                              ctx[].enqueue_function[_dfm_apple_gemm_fb[DType.float16, True]](_fa_#{st.id}, _fb_#{st.id}, _fc_#{st.id}, Int64(#{BufferPlan.to_mojo_int(m)}), Int64(#{BufferPlan.to_mojo_int(n)}), Int64(#{BufferPlan.to_mojo_int(k)}), grid_dim=((#{BufferPlan.to_mojo_int(m)}) * (#{BufferPlan.to_mojo_int(n)}) + 255) // 256, block_dim=256)
                          else:
                              var _tfa_#{st.id} = TileTensor(Pointer[Float16, ImmAnyOrigin](unsafe_from_address=Int(_fa_#{st.id}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major([m, k])})
                              var _tfb_#{st.id} = TileTensor(Pointer[Float16, ImmAnyOrigin](unsafe_from_address=Int(_fb_#{st.id}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major(b_dims)})
                              var _tfc_#{st.id} = TileTensor(_fc_#{st.id}, #{BufferPlan.to_mojo_row_major([m, n])})
                              if ctx[].api() == "hip":
                                  ctx[].synchronize()
                              #{mm_call}
                          ctx[].enqueue_function[#{out_k_f16}](_fc_#{st.id}, d_#{st.out_node}, Int64(#{c_e}), grid_dim=#{c_grid}, block_dim=#{@block_1d})
              """
              |> String.trim_trailing()

            sm89_branch =
              case sm89_align do
                :unaligned ->
                  ""

                :aligned ->
                  sm89_body =
                    if st.type == {:bf, 16} do
                      emit_sm89_fp8_vendor_lines(
                        st,
                        m,
                        n,
                        k,
                        true,
                        b_off,
                        b_cnt,
                        "d_#{st.out_node}",
                        "            "
                      )
                    else
                      """
                                  var _fc_#{st.id} = DeviceBuffer[DType.float16](ctx[], _sptr.unsafe_offset(#{c_off}).unsafe_bitcast[Float16](), #{c_cnt}, owning=False)
                      #{emit_sm89_fp8_vendor_lines(st, m, n, k, true, b_off, b_cnt, "_fc_#{st.id}", "            ")}
                                  ctx[].enqueue_function[#{out_k_f16}](_fc_#{st.id}, d_#{st.out_node}, Int64(#{c_e}), grid_dim=#{c_grid}, block_dim=#{@block_1d})
                      """
                      |> String.trim_trailing()
                    end

                  """
                          elif #{fp8_vendor_cublaslt_arch_cond(false)}:
                  #{sm89_body}
                  """

                :dynamic ->
                  sm89_body =
                    if st.type == {:bf, 16} do
                      emit_sm89_fp8_vendor_lines(
                        st,
                        m,
                        n,
                        k,
                        true,
                        b_off,
                        b_cnt,
                        "d_#{st.out_node}",
                        "                "
                      )
                    else
                      """
                                      var _fc_#{st.id} = DeviceBuffer[DType.float16](ctx[], _sptr.unsafe_offset(#{c_off}).unsafe_bitcast[Float16](), #{c_cnt}, owning=False)
                      #{emit_sm89_fp8_vendor_lines(st, m, n, k, true, b_off, b_cnt, "_fc_#{st.id}", "                ")}
                                      ctx[].enqueue_function[#{out_k_f16}](_fc_#{st.id}, d_#{st.out_node}, Int64(#{c_e}), grid_dim=#{c_grid}, block_dim=#{@block_1d})
                      """
                      |> String.trim_trailing()
                    end

                  """
                          elif #{fp8_vendor_cublaslt_arch_cond(false)}:
                              if ((#{n_e}) % 16 == 0) and ((#{k_e}) % 16 == 0):
                  #{sm89_body}
                              else:
                  #{indent_gpu_block(upcast_else_body, "    ")}
                  """
              end

            sm90_body =
              if st.type == {:bf, 16} do
                """
                            var _tfa_#{st.id} = TileTensor(Pointer[#{in_sc}, ImmAnyOrigin](unsafe_from_address=Int(d_#{st.lhs}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major([m, k])})
                            var _tfb_#{st.id} = TileTensor(Pointer[#{in_sc}, ImmAnyOrigin](unsafe_from_address=Int(d_#{st.rhs}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major(b_dims)})
                            var _tfc_#{st.id} = TileTensor(d_#{st.out_node}, #{BufferPlan.to_mojo_row_major([m, n])})
                            #{mm_call}
                """
                |> String.trim_trailing()
              else
                """
                            var _fc_#{st.id} = DeviceBuffer[DType.bfloat16](ctx[], _sptr.unsafe_offset(#{c_off}).unsafe_bitcast[BFloat16](), #{c_cnt}, owning=False)
                            var _tfa_#{st.id} = TileTensor(Pointer[#{in_sc}, ImmAnyOrigin](unsafe_from_address=Int(d_#{st.lhs}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major([m, k])})
                            var _tfb_#{st.id} = TileTensor(Pointer[#{in_sc}, ImmAnyOrigin](unsafe_from_address=Int(d_#{st.rhs}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major(b_dims)})
                            var _tfc_#{st.id} = TileTensor(_fc_#{st.id}, #{BufferPlan.to_mojo_row_major([m, n])})
                            #{mm_call}
                            ctx[].enqueue_function[#{out_k_bf16}](_fc_#{st.id}, d_#{st.out_node}, Int64(#{c_e}), grid_dim=#{c_grid}, block_dim=#{@block_1d})
                """
                |> String.trim_trailing()
              end

            """
                    comptime if #{native_cond}:
                        var _fc_#{st.id} = DeviceBuffer[DType.float16](ctx[], _sptr.unsafe_offset(#{c_off}).unsafe_bitcast[Float16](), #{c_cnt}, owning=False)
                        var _tfa_#{st.id} = TileTensor(Pointer[#{in_sc}, ImmAnyOrigin](unsafe_from_address=Int(d_#{st.lhs}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major([m, k])})
                        var _tfb_#{st.id} = TileTensor(Pointer[#{in_sc}, ImmAnyOrigin](unsafe_from_address=Int(d_#{st.rhs}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major(b_dims)})
                        var _tfc_#{st.id} = TileTensor(_fc_#{st.id}, #{BufferPlan.to_mojo_row_major([m, n])})
                        if ctx[].api() == "hip":
                            ctx[].synchronize()
                        #{mm_call}
                        ctx[].enqueue_function[#{out_k_f16}](_fc_#{st.id}, d_#{st.out_node}, Int64(#{c_e}), grid_dim=#{c_grid}, block_dim=#{@block_1d})
            #{sm89_branch}        elif #{HardwarePolicy.mojo_cond(:fp8_e4m3_native_bf16_nt)}:
            #{sm90_body}
                    else:
            #{upcast_else_body}
            """
            |> String.trim_trailing()

          true ->
            mm_call =
              if transpose_b?,
                do:
                  "matmul[transpose_b=True](_tfc_#{st.id}, _tfa_#{st.id}, _tfb_#{st.id}, ctx[])",
                else: "matmul(_tfc_#{st.id}, _tfa_#{st.id}, _tfb_#{st.id}, ctx[])"

            include_sm90? = false
            native_cond = fp8_native_arch_cond(st.lhs_type, include_sm90?)

            upcast_else_body =
              """
                          var _fa_#{st.id} = DeviceBuffer[DType.float16](ctx[], _sptr.unsafe_offset(#{a_off}).unsafe_bitcast[Float16](), #{a_cnt}, owning=False)
                          var _fb_#{st.id} = DeviceBuffer[DType.float16](ctx[], _sptr.unsafe_offset(#{b_off}).unsafe_bitcast[Float16](), #{b_cnt}, owning=False)
                          ctx[].enqueue_function[_dfm_gpu_fp8_to_f16[#{in_dt}]](d_#{st.lhs}, _fa_#{st.id}, Int64(#{a_e}), grid_dim=#{a_grid}, block_dim=#{@block_1d})
                          ctx[].enqueue_function[_dfm_gpu_fp8_to_f16[#{in_dt}]](d_#{st.rhs}, _fb_#{st.id}, Int64(#{b_e}), grid_dim=#{b_grid}, block_dim=#{@block_1d})
                          comptime if #{arch_is_gfx10_expr()}:
                              ctx[].enqueue_function[_dfm_apple_gemm_fb[DType.float16, #{if transpose_b?, do: "True", else: "False"}]](_fa_#{st.id}, _fb_#{st.id}, #{c_buf}, Int64(#{BufferPlan.to_mojo_int(m)}), Int64(#{BufferPlan.to_mojo_int(n)}), Int64(#{BufferPlan.to_mojo_int(k)}), grid_dim=((#{BufferPlan.to_mojo_int(m)}) * (#{BufferPlan.to_mojo_int(n)}) + 255) // 256, block_dim=256)
                          else:
                              var _tfa_#{st.id} = TileTensor(Pointer[Float16, ImmAnyOrigin](unsafe_from_address=Int(_fa_#{st.id}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major([m, k])})
                              var _tfb_#{st.id} = TileTensor(Pointer[Float16, ImmAnyOrigin](unsafe_from_address=Int(_fb_#{st.id}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major(b_dims)})
                              var _tfc_#{st.id} = TileTensor(#{c_buf}, #{BufferPlan.to_mojo_row_major([m, n])})
                              if ctx[].api() == "hip":
                                  ctx[].synchronize()
                              #{mm_call}
              """
              |> String.trim_trailing()

            sm89_branch =
              case sm89_align do
                :unaligned ->
                  ""

                :aligned ->
                  """
                          elif #{fp8_vendor_cublaslt_arch_cond()}:
                  #{emit_sm89_fp8_vendor_lines(st, m, n, k, transpose_b?, b_off, b_cnt, c_buf, "            ")}
                  """

                :dynamic ->
                  """
                          elif #{fp8_vendor_cublaslt_arch_cond()}:
                              if ((#{n_e}) % 16 == 0) and ((#{k_e}) % 16 == 0):
                  #{emit_sm89_fp8_vendor_lines(st, m, n, k, transpose_b?, b_off, b_cnt, c_buf, "                ")}
                              else:
                  #{indent_gpu_block(upcast_else_body, "    ")}
                  """
              end

            core = [
              """
                      comptime if #{native_cond}:
                          var _tfa_#{st.id} = TileTensor(Pointer[#{in_sc}, ImmAnyOrigin](unsafe_from_address=Int(d_#{st.lhs}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major([m, k])})
                          var _tfb_#{st.id} = TileTensor(Pointer[#{in_sc}, ImmAnyOrigin](unsafe_from_address=Int(d_#{st.rhs}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major(b_dims)})
                          var _tfc_#{st.id} = TileTensor(#{c_buf}, #{BufferPlan.to_mojo_row_major([m, n])})
                          if ctx[].api() == "hip":
                              ctx[].synchronize()
                          #{mm_call}
              #{sm89_branch}        else:
              #{upcast_else_body}
              """
              |> String.trim_trailing()
            ]

            Enum.join(c_decl ++ core ++ c_post, "\n")
        end
      end
      |> guard_launch_or_zero([m, n], [k], st.out_node, st.size, st.type)

    {"", launch}
  end

  @doc false
  def emit_gpu_fp8_batched_gemm(st, scratch, %{apple_fb?: apple_fb?}) do
    dims1 = Tuple.to_list(st.lhs_shape)
    dims2 = Tuple.to_list(st.rhs_shape)
    nb = length(st.b1)
    transpose_b? = batched_transpose_b?(st)
    batch_total = dims1 |> Enum.take(nb) |> Enum.reduce(1, &SymDim.mul(&2, &1))
    m = Enum.at(dims1, nb)
    k = Enum.at(dims1, nb + 1)
    n = if transpose_b?, do: Enum.at(dims2, nb), else: Enum.at(dims2, nb + 1)
    b_dims_2d = if transpose_b?, do: [n, k], else: [k, n]
    in_dt = Types.mojo_dtype(st.lhs_type)
    out_dt = Types.mojo_dtype(st.type)
    offs = Map.fetch!(scratch.fp8_offsets, st.id)
    a_off = BufferPlan.to_mojo_int(Map.fetch!(offs, :a))
    b_off = BufferPlan.to_mojo_int(Map.fetch!(offs, :b))
    a_sz = Types.shape_size(st.lhs_shape)
    b_sz = Types.shape_size(st.rhs_shape)
    a_cnt = BufferPlan.to_mojo_int(SymDim.max_one(a_sz))
    b_cnt = BufferPlan.to_mojo_int(SymDim.max_one(b_sz))
    a_grid = BufferPlan.to_mojo_int(SymDim.ceil_div(SymDim.ceil_div(a_sz, 4), @block_1d))
    b_grid = BufferPlan.to_mojo_int(SymDim.ceil_div(SymDim.ceil_div(b_sz, 4), @block_1d))
    a_e = BufferPlan.to_mojo_int(a_sz)
    b_e = BufferPlan.to_mojo_int(b_sz)
    batch_e = BufferPlan.to_mojo_int(batch_total)

    {work_dt, work_sc, work_bw, cast_fn} =
      if st.type == {:f, 32} do
        {"DType.float32", "Float32", 4, "_dfm_gpu_fp8_to_f32"}
      else
        {"DType.float16", "Float16", 2, "_dfm_gpu_fp8_to_f16"}
      end

    mk_cnt = BufferPlan.to_mojo_int(SymDim.max_one(SymDim.mul(m, k)))
    kn_cnt = BufferPlan.to_mojo_int(SymDim.max_one(SymDim.mul(k, n)))
    mn_cnt = BufferPlan.to_mojo_int(SymDim.max_one(SymDim.mul(m, n)))
    mk_bytes = BufferPlan.to_mojo_int(SymDim.mul(SymDim.mul(m, k), work_bw))
    kn_bytes = BufferPlan.to_mojo_int(SymDim.mul(SymDim.mul(k, n), work_bw))
    mn_bytes = BufferPlan.to_mojo_int(SymDim.mul(SymDim.mul(m, n), work_bw))

    {c_decl, c_buf, c_post} =
      if st.type in [{:f, 16}, {:f, 32}] do
        {[], "d_#{st.out_node}", []}
      else
        c_off = BufferPlan.to_mojo_int(Map.fetch!(offs, :c))
        c_cnt = BufferPlan.to_mojo_int(SymDim.max_one(st.size))
        c_grid = BufferPlan.to_mojo_int(SymDim.ceil_div(SymDim.ceil_div(st.size, 4), @block_1d))
        c_e = BufferPlan.to_mojo_int(st.size)

        out_k =
          if st.type == {:f, 8},
            do: "_dfm_gpu_f16_to_e5m2",
            else: "_dfm_gpu_f16_to_out[#{out_dt}]"

        {
          [
            "        var _fc_#{st.id} = DeviceBuffer[DType.float16](ctx[], _sptr.unsafe_offset(#{c_off}).unsafe_bitcast[Float16](), #{c_cnt}, owning=False)"
          ],
          "_fc_#{st.id}",
          [
            "        ctx[].enqueue_function[#{out_k}](_fc_#{st.id}, d_#{st.out_node}, Int64(#{c_e}), grid_dim=#{c_grid}, block_dim=#{@block_1d})"
          ]
        }
      end

    loop_lines =
      if apple_fb? do
        mm =
          emit_apple_fallback_matmul_call(
            "#{st.id}_fp8b",
            work_dt,
            work_sc,
            "_va_#{st.id}",
            "_vb_#{st.id}",
            "_vc_#{st.id}",
            m,
            n,
            k,
            transpose_b?,
            "            "
          )

        [
          "        var _ba_#{st.id} = Int(_fa_#{st.id}.unsafe_ptr())",
          "        var _bb_#{st.id} = Int(_fb_#{st.id}.unsafe_ptr())",
          "        var _bc_#{st.id} = Int(#{c_buf}.unsafe_ptr())",
          "        for _bi_#{st.id} in range(#{batch_e}):",
          "            var _va_#{st.id} = DeviceBuffer[#{work_dt}](ctx[], Pointer[#{work_sc}, MutAnyOrigin](unsafe_from_address=_ba_#{st.id} + _bi_#{st.id} * #{mk_bytes}), #{mk_cnt}, owning=False)",
          "            var _vb_#{st.id} = DeviceBuffer[#{work_dt}](ctx[], Pointer[#{work_sc}, MutAnyOrigin](unsafe_from_address=_bb_#{st.id} + _bi_#{st.id} * #{kn_bytes}), #{kn_cnt}, owning=False)",
          "            var _vc_#{st.id} = DeviceBuffer[#{work_dt}](ctx[], Pointer[#{work_sc}, MutAnyOrigin](unsafe_from_address=_bc_#{st.id} + _bi_#{st.id} * #{mn_bytes}), #{mn_cnt}, owning=False)",
          mm
        ]
      else
        mm_call =
          if transpose_b?,
            do: "matmul[transpose_b=True](_tc_#{st.id}, _ta_#{st.id}, _tb_#{st.id}, ctx[])",
            else: "matmul(_tc_#{st.id}, _ta_#{st.id}, _tb_#{st.id}, ctx[])"

        if work_dt == "DType.float16" do
          tb_bool = if transpose_b?, do: "True", else: "False"
          m_e = BufferPlan.to_mojo_int(m)
          n_e = BufferPlan.to_mojo_int(n)
          k_e = BufferPlan.to_mojo_int(k)

          [
            "        var _ba_#{st.id} = Int(_fa_#{st.id}.unsafe_ptr())",
            "        var _bb_#{st.id} = Int(_fb_#{st.id}.unsafe_ptr())",
            "        var _bc_#{st.id} = Int(#{c_buf}.unsafe_ptr())",
            "        comptime if #{arch_is_gfx10_expr()}:",
            "            for _bi_#{st.id} in range(#{batch_e}):",
            "                var _va_#{st.id} = DeviceBuffer[DType.float16](ctx[], Pointer[Float16, MutAnyOrigin](unsafe_from_address=_ba_#{st.id} + _bi_#{st.id} * #{mk_bytes}), #{mk_cnt}, owning=False)",
            "                var _vb_#{st.id} = DeviceBuffer[DType.float16](ctx[], Pointer[Float16, MutAnyOrigin](unsafe_from_address=_bb_#{st.id} + _bi_#{st.id} * #{kn_bytes}), #{kn_cnt}, owning=False)",
            "                var _vc_#{st.id} = DeviceBuffer[DType.float16](ctx[], Pointer[Float16, MutAnyOrigin](unsafe_from_address=_bc_#{st.id} + _bi_#{st.id} * #{mn_bytes}), #{mn_cnt}, owning=False)",
            "                ctx[].enqueue_function[_dfm_apple_gemm_fb[DType.float16, #{tb_bool}]](_va_#{st.id}, _vb_#{st.id}, _vc_#{st.id}, Int64(#{m_e}), Int64(#{n_e}), Int64(#{k_e}), grid_dim=((#{m_e}) * (#{n_e}) + 255) // 256, block_dim=256)",
            "        else:",
            "            if ctx[].api() == \"hip\":",
            "                ctx[].synchronize()",
            "            for _bi_#{st.id} in range(#{batch_e}):",
            "                var _ta_#{st.id} = TileTensor(Pointer[#{work_sc}, ImmAnyOrigin](unsafe_from_address=_ba_#{st.id} + _bi_#{st.id} * #{mk_bytes}), #{BufferPlan.to_mojo_row_major([m, k])})",
            "                var _tb_#{st.id} = TileTensor(Pointer[#{work_sc}, ImmAnyOrigin](unsafe_from_address=_bb_#{st.id} + _bi_#{st.id} * #{kn_bytes}), #{BufferPlan.to_mojo_row_major(b_dims_2d)})",
            "                var _vc_#{st.id} = DeviceBuffer[#{work_dt}](ctx[], Pointer[#{work_sc}, MutAnyOrigin](unsafe_from_address=_bc_#{st.id} + _bi_#{st.id} * #{mn_bytes}), #{mn_cnt}, owning=False)",
            "                var _tc_#{st.id} = TileTensor(_vc_#{st.id}, #{BufferPlan.to_mojo_row_major([m, n])})",
            "                #{mm_call}"
          ]
        else
          tb_bool = if transpose_b?, do: "True", else: "False"

          # Route AMD f32 fallback matmul via rocBLAS (#7331):
          # https://github.com/modular/modular/issues/7331
          [
            "        var _ba_#{st.id} = Int(_fa_#{st.id}.unsafe_ptr())",
            "        var _bb_#{st.id} = Int(_fb_#{st.id}.unsafe_ptr())",
            "        var _bc_#{st.id} = Int(#{c_buf}.unsafe_ptr())",
            "        comptime if #{arch_is_amd_expr()}:",
            "            ctx[].synchronize()",
            "            for _bi_#{st.id} in range(#{batch_e}):",
            "                var _ta_#{st.id} = TileTensor(Pointer[#{work_sc}, ImmAnyOrigin](unsafe_from_address=_ba_#{st.id} + _bi_#{st.id} * #{mk_bytes}), #{BufferPlan.to_mojo_row_major([m, k])})",
            "                var _tb_#{st.id} = TileTensor(Pointer[#{work_sc}, ImmAnyOrigin](unsafe_from_address=_bb_#{st.id} + _bi_#{st.id} * #{kn_bytes}), #{BufferPlan.to_mojo_row_major(b_dims_2d)})",
            "                var _vc_#{st.id} = DeviceBuffer[#{work_dt}](ctx[], Pointer[#{work_sc}, MutAnyOrigin](unsafe_from_address=_bc_#{st.id} + _bi_#{st.id} * #{mn_bytes}), #{mn_cnt}, owning=False)",
            "                var _tc_#{st.id} = TileTensor(_vc_#{st.id}, #{BufferPlan.to_mojo_row_major([m, n])})",
            "                vendor_blas.matmul(ctx[], _tc_#{st.id}, _ta_#{st.id}, _tb_#{st.id}, c_row_major=True, transpose_b=#{tb_bool})",
            "        else:",
            "            for _bi_#{st.id} in range(#{batch_e}):",
            "                var _ta_#{st.id} = TileTensor(Pointer[#{work_sc}, ImmAnyOrigin](unsafe_from_address=_ba_#{st.id} + _bi_#{st.id} * #{mk_bytes}), #{BufferPlan.to_mojo_row_major([m, k])})",
            "                var _tb_#{st.id} = TileTensor(Pointer[#{work_sc}, ImmAnyOrigin](unsafe_from_address=_bb_#{st.id} + _bi_#{st.id} * #{kn_bytes}), #{BufferPlan.to_mojo_row_major(b_dims_2d)})",
            "                var _vc_#{st.id} = DeviceBuffer[#{work_dt}](ctx[], Pointer[#{work_sc}, MutAnyOrigin](unsafe_from_address=_bc_#{st.id} + _bi_#{st.id} * #{mn_bytes}), #{mn_cnt}, owning=False)",
            "                var _tc_#{st.id} = TileTensor(_vc_#{st.id}, #{BufferPlan.to_mojo_row_major([m, n])})",
            "                #{mm_call}"
          ]
        end
      end

    launch =
      ([
         "        var _fa_#{st.id} = DeviceBuffer[#{work_dt}](ctx[], _sptr.unsafe_offset(#{a_off}).unsafe_bitcast[#{work_sc}](), #{a_cnt}, owning=False)",
         "        var _fb_#{st.id} = DeviceBuffer[#{work_dt}](ctx[], _sptr.unsafe_offset(#{b_off}).unsafe_bitcast[#{work_sc}](), #{b_cnt}, owning=False)",
         "        ctx[].enqueue_function[#{cast_fn}[#{in_dt}]](d_#{st.lhs}, _fa_#{st.id}, Int64(#{a_e}), grid_dim=#{a_grid}, block_dim=#{@block_1d})",
         "        ctx[].enqueue_function[#{cast_fn}[#{in_dt}]](d_#{st.rhs}, _fb_#{st.id}, Int64(#{b_e}), grid_dim=#{b_grid}, block_dim=#{@block_1d})"
       ] ++ c_decl ++ loop_lines ++ c_post)
      |> Enum.join("\n")
      |> guard_launch_or_zero([batch_total, m, n], [k], st.out_node, st.size, st.type)

    {"", launch}
  end

  @doc false
  def emit_linalg_gemm_2d_fused(
        st,
        all_nodes,
        %{apple_fb?: apple_fb?, apple_gpu?: apple_gpu?, allow_tf32?: allow_tf32?} = cg_ctx
      ) do
    dot = st.dot
    {m, k} = dot.lhs_shape
    transpose_b? = simple_transpose_b?(dot)
    n = if transpose_b?, do: elem(dot.rhs_shape, 0), else: elem(dot.rhs_shape, 1)
    b_dims = if transpose_b?, do: [n, k], else: [k, n]
    sc = Types.mojo_scalar(dot.type)

    ptr_fn = fn id -> "_ep#{st.id}_p_#{id}" end

    {captured_ids, ep_fn_code} =
      Ops.emit_matmul_epilogue_fn(st, all_nodes, ptr_fn, "        ")

    # On macOS Metal with Mojo >= 1.3, runtime host_args closures do not bind captured
    # external MTLBuffer pointers as resident resources. Fallback Apple Silicon GPUs and
    # strict-IEEE f32 mode (allow_tf32: false) also dispatch GEMM + in-place epilogue.
    if SymDim.static_eq?(k, 0) do
      emit_inplace_epilogue_kernel(st, all_nodes, zero_dot?: true)
    else
      {base_kernel, base_launch} =
        if apple_fb? or (not allow_tf32? and dot.type == {:f, 32}) or
             (apple_gpu? and captured_ids != []) do
          dot_plan = %{
            m: m,
            n: n,
            k: k,
            swap_ab?: false,
            a_trans: nil,
            b_trans: nil,
            transpose_b?: transpose_b?,
            out_trans: nil
          }

          {_, mm_launch} =
            emit_linalg_gemm_2d(
              %{dot | id: st.id, out_node: st.out_node},
              dot_plan,
              %{dot_offsets: %{}},
              cg_ctx
            )

          {ep_kernel, ep_launch} = emit_inplace_epilogue_kernel(st, all_nodes)
          {ep_kernel, mm_launch <> "\n" <> ep_launch}
        else
          ptr_binds =
            Enum.map_join(captured_ids, "\n", fn id ->
              "        var #{ptr_fn.(id)} = d_#{id}.unsafe_ptr()"
            end)

          mm_call =
            if transpose_b?,
              do:
                "matmul[transpose_b=True](_tc_#{st.id}, _ta_#{st.id}, _tb_#{st.id}, _ep_#{st.id}, ctx[])",
              else: "matmul(_tc_#{st.id}, _ta_#{st.id}, _tb_#{st.id}, _ep_#{st.id}, ctx[])"

          call_block =
            """
                    var _ta_#{st.id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(d_#{dot.lhs}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major([m, k])})
                    var _tb_#{st.id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(d_#{dot.rhs}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major(b_dims)})
                    var _tc_#{st.id} = TileTensor(Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(d_#{st.out_node}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major([m, n])})
                    if ctx[].api() == "hip":
                        ctx[].synchronize()
                    #{mm_call}
            """
            |> String.trim_trailing()

          fused_block =
            [ptr_binds, ep_fn_code, call_block]
            |> Enum.reject(&(&1 == ""))
            |> Enum.join("\n")

          cond do
            dot.type == {:bf, 16} ->
              dt = Types.mojo_dtype(dot.type)
              tb_bool = if transpose_b?, do: "True", else: "False"
              m_e = BufferPlan.to_mojo_int(m)
              n_e = BufferPlan.to_mojo_int(n)
              k_e = BufferPlan.to_mojo_int(k)
              {ep_kernel, ep_launch} = emit_inplace_epilogue_kernel(st, all_nodes)

              indented_ep =
                ep_launch
                |> String.split("\n")
                |> Enum.map_join("\n", &("    " <> &1))

              indented_fused =
                fused_block
                |> String.split("\n")
                |> Enum.map_join("\n", &("    " <> &1))

              # Workaround for Mojo 1.3.0 CUDA bf16 linalg.matmul bugs (#7965, #7165, #6883)
              # and AMD gfx942 bf16 gemv_split_k LLVM fdot2 ISel crash:
              # https://github.com/modular/modular/issues/7965, #7165, #6883
              launch =
                """
                        comptime if #{arch_is_gfx10_expr()}:
                            ctx[].enqueue_function[_dfm_apple_gemm_fb[#{dt}, #{tb_bool}]](d_#{dot.lhs}, d_#{dot.rhs}, d_#{st.out_node}, Int64(#{m_e}), Int64(#{n_e}), Int64(#{k_e}), grid_dim=((#{m_e}) * (#{n_e}) + 255) // 256, block_dim=256)
                #{indented_ep}
                        elif #{arch_is_nvidia_expr()} or #{arch_is_amd_expr()}:
                            if ctx[].api() == "hip":
                                ctx[].synchronize()
                            var _ta_#{st.id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(d_#{dot.lhs}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major([m, k])})
                            var _tb_#{st.id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(d_#{dot.rhs}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major(b_dims)})
                            var _tc_#{st.id} = TileTensor(Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(d_#{st.out_node}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major([m, n])})
                            vendor_blas.matmul(ctx[], _tc_#{st.id}, _ta_#{st.id}, _tb_#{st.id}, c_row_major=True, transpose_b=#{tb_bool})
                #{indented_ep}
                        else:
                #{indented_fused}
                """
                |> String.trim_trailing()

              {ep_kernel, launch}

            dot.type == {:f, 16} ->
              dt = Types.mojo_dtype(dot.type)
              tb_bool = if transpose_b?, do: "True", else: "False"
              m_e = BufferPlan.to_mojo_int(m)
              n_e = BufferPlan.to_mojo_int(n)
              k_e = BufferPlan.to_mojo_int(k)
              {ep_kernel, ep_launch} = emit_inplace_epilogue_kernel(st, all_nodes)

              indented_ep =
                ep_launch
                |> String.split("\n")
                |> Enum.map_join("\n", &("    " <> &1))

              indented_fused =
                fused_block
                |> String.split("\n")
                |> Enum.map_join("\n", &("    " <> &1))

              launch =
                """
                        comptime if #{arch_is_gfx10_expr()}:
                            ctx[].enqueue_function[_dfm_apple_gemm_fb[#{dt}, #{tb_bool}]](d_#{dot.lhs}, d_#{dot.rhs}, d_#{st.out_node}, Int64(#{m_e}), Int64(#{n_e}), Int64(#{k_e}), grid_dim=((#{m_e}) * (#{n_e}) + 255) // 256, block_dim=256)
                #{indented_ep}
                        else:
                #{indented_fused}
                """
                |> String.trim_trailing()

              {ep_kernel, launch}

            dot.type == {:f, 32} ->
              tb_bool = if transpose_b?, do: "True", else: "False"
              {ep_kernel, ep_launch} = emit_inplace_epilogue_kernel(st, all_nodes)

              indented_ep =
                ep_launch
                |> String.split("\n")
                |> Enum.map_join("\n", &("    " <> &1))

              indented_fused =
                fused_block
                |> String.split("\n")
                |> Enum.map_join("\n", &("    " <> &1))

              # Workaround for AMD RDNA4 stock f32 matmul 10-20x slowdown vs rocBLAS:
              # https://github.com/modular/modular/issues/7331
              launch =
                """
                        comptime if #{arch_is_amd_expr()}:
                            var _ta_#{st.id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(d_#{dot.lhs}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major([m, k])})
                            var _tb_#{st.id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(d_#{dot.rhs}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major(b_dims)})
                            var _tc_#{st.id} = TileTensor(Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(d_#{st.out_node}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major([m, n])})
                            ctx[].synchronize()
                            vendor_blas.matmul(ctx[], _tc_#{st.id}, _ta_#{st.id}, _tb_#{st.id}, c_row_major=True, transpose_b=#{tb_bool})
                #{indented_ep}
                        else:
                #{indented_fused}
                """
                |> String.trim_trailing()

              {ep_kernel, launch}

            true ->
              {"", fused_block}
          end
        end

      if SymDim.always_positive?(k) do
        {base_kernel, guard_launch(base_launch, [m, n])}
      else
        {ep0_kernel, ep0_launch} = emit_inplace_epilogue_kernel(st, all_nodes, zero_dot?: true)
        k_e = BufferPlan.to_mojo_int(k)

        combined_kernel =
          [base_kernel, ep0_kernel]
          |> Enum.reject(&(&1 == ""))
          |> Enum.join("\n\n")

        combined_launch =
          """
                  if #{k_e} > 0:
          #{indent_gpu_block(base_launch, "    ")}
                  else:
          #{indent_gpu_block(ep0_launch, "    ")}
          """
          |> String.trim_trailing()
          |> guard_launch([m, n])

        {combined_kernel, combined_launch}
      end
    end
  end

  defp emit_inplace_epilogue_kernel(st, all_nodes, opts \\ []) do
    zero_dot? = Keyword.get(opts, :zero_dot?, false)
    dot_out = st.dot.out_node
    ep = st.epilogue
    kname = if zero_dot?, do: "_gpu_stage_#{st.id}_ep0", else: "_gpu_stage_#{st.id}_ep"
    ext_inputs = order_inputs_by_appearance(ep.nodes, Enum.reject(ep.inputs, &(&1 == dot_out)))

    base_params =
      Enum.map(ext_inputs, fn id ->
        sc = Types.mojo_scalar(Map.fetch!(all_nodes, id).type)
        "    b_#{id}: Pointer[#{sc}, MutAnyOrigin],"
      end) ++
        ["    b_#{st.out_node}: Pointer[#{Types.mojo_scalar(st.type)}, MutAnyOrigin],"]

    scope_ids = MapSet.new(ep.nodes, & &1.id)
    buf_fn = fn id -> if id == dot_out, do: "b_#{st.out_node}", else: "b_#{id}" end
    ref_fn = fn id -> "v_#{id}" end

    direct_ext =
      ep.nodes
      |> Enum.flat_map(fn node ->
        if node.op == :broadcast, do: [], else: node.args
      end)
      |> Enum.filter(&(not MapSet.member?(scope_ids, &1)))
      |> Enum.uniq()

    vec4? =
      ep.simd? and SymDim.divisible_by?(ep.size, @vec_width) and
        (not SymDim.static_int?(ep.size) or SymDim.static_gte?(ep.size, @vec_width))

    {w_str, step_expr, grid, ext_loads, store_stmt} =
      if vec4? do
        w = Integer.to_string(@vec_width)
        {:ok, n_vecs} = SymDim.div_exact(ep.size, @vec_width)

        loads =
          Enum.map(direct_ext, fn eid ->
            node = Map.fetch!(all_nodes, eid)
            p = buf_fn.(eid)

            expr =
              cond do
                zero_dot? and eid == dot_out ->
                  "SIMD[#{Types.mojo_dtype(node.type)}, #{w}](#{Types.format_literal(0, node.type)})"

                SymDim.static_eq?(Types.shape_size(node.shape), 1) ->
                  "SIMD[#{Types.mojo_dtype(node.type)}, #{w}](#{p}[unsafe_offset=0])"

                true ->
                  emit_vec_load(p, "idx", node.type, @vec_width)
              end

            "        var v_#{eid} = #{expr}"
          end)

        out_type = Map.fetch!(all_nodes, st.out_node).type

        {w, " * #{@vec_width}", BufferPlan.to_mojo_int(SymDim.ceil_div(n_vecs, @block_1d)), loads,
         "        #{emit_vec_store("b_#{st.out_node}", "idx", "v_#{st.out_node}", out_type, @vec_width)}"}
      else
        loads =
          Enum.map(direct_ext, fn eid ->
            node = Map.fetch!(all_nodes, eid)
            p = buf_fn.(eid)

            expr =
              cond do
                zero_dot? and eid == dot_out ->
                  Types.format_literal(0, node.type)

                SymDim.static_eq?(Types.shape_size(node.shape), 1) ->
                  "#{p}[unsafe_offset=0]"

                true ->
                  "#{p}[unsafe_offset=idx]"
              end

            "        var v_#{eid} = #{expr}"
          end)

        {nil, "", BufferPlan.to_mojo_int(SymDim.ceil_div(ep.size, @block_1d)), loads,
         "        b_#{st.out_node}[unsafe_offset=idx] = v_#{st.out_node}"}
      end

    node_stmts =
      Enum.map(ep.nodes, fn node ->
        expr = Ops.emit_node_expr(node, all_nodes, w_str, "idx", ref_fn, buf_fn)
        "        var v_#{node.id} = #{expr}"
      end)

    body =
      """
          var idx = Int(block_idx.x * block_dim.x + thread_idx.x)#{step_expr}
          if idx < #{BufferPlan.to_mojo_int(ep.size)}:
      #{Enum.join(ext_loads ++ node_stmts, "\n")}
      #{store_stmt}
      """
      |> String.trim_trailing()

    {params, call_args} =
      with_dim_params(base_params, Enum.map(ext_inputs ++ [st.out_node], &"d_#{&1}"), body)

    kernel =
      """
      def #{kname}(
      #{Enum.join(params, "\n")}
      ):
      #{body}
      """
      |> String.trim_trailing()

    launch =
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=#{@block_1d})"
      |> guard_launch([ep.size])

    {kernel, launch}
  end

  @doc false
  def emit_linalg_batched_gemm(
        st,
        plan,
        scratch,
        %{apple_fb?: apple_fb?, allow_tf32?: allow_tf32?}
      ) do
    if SymDim.static_eq?(plan.k, 0) do
      {"",
       guard_launch_or_zero(
         "",
         [plan.batch, plan.m, plan.n],
         [0],
         st.out_node,
         st.size,
         st.type
       )}
    else
      batch_total = plan.batch
      m = plan.m
      n = plan.n
      k = plan.k
      transpose_b? = plan.transpose_b?
      b_dims_2d = if transpose_b?, do: [n, k], else: [k, n]
      b_dims_3d = if transpose_b?, do: [batch_total, n, k], else: [batch_total, k, n]
      dt = Types.mojo_dtype(st.type)
      sc = Types.mojo_scalar(st.type)
      bw = Types.byte_width(st.type)
      dot_offs = Map.get(scratch.dot_offsets, st.id, %{})

      {a_prep, a_buf} =
        case plan.a_trans do
          {tb, tr, tc} ->
            a_off = BufferPlan.to_mojo_int(Map.fetch!(dot_offs, :a))
            a_cnt = BufferPlan.to_mojo_int(SymDim.max_one(Types.shape_size(st.lhs_shape)))

            {
              [
                "        var _da_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{a_off}).unsafe_bitcast[#{sc}](), #{a_cnt}, owning=False)",
                emit_tiled_transpose_launch(st.type, "d_#{st.lhs}", "_da_#{st.id}", tb, tr, tc)
              ],
              "_da_#{st.id}"
            }

          nil ->
            {[], "d_#{st.lhs}"}
        end

      {b_prep, b_buf} =
        case plan.b_trans do
          {tb, tr, tc} ->
            b_off = BufferPlan.to_mojo_int(Map.fetch!(dot_offs, :b))
            b_cnt = BufferPlan.to_mojo_int(SymDim.max_one(Types.shape_size(st.rhs_shape)))

            {
              [
                "        var _db_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{b_off}).unsafe_bitcast[#{sc}](), #{b_cnt}, owning=False)",
                emit_tiled_transpose_launch(st.type, "d_#{st.rhs}", "_db_#{st.id}", tb, tr, tc)
              ],
              "_db_#{st.id}"
            }

          nil ->
            {[], "d_#{st.rhs}"}
        end

      mk = SymDim.mul(m, k)
      kn = SymDim.mul(k, n)
      mn = SymDim.mul(m, n)
      mk_bytes = BufferPlan.to_mojo_int(SymDim.mul(mk, bw))
      kn_bytes = BufferPlan.to_mojo_int(SymDim.mul(kn, bw))
      mn_bytes = BufferPlan.to_mojo_int(SymDim.mul(mn, bw))
      mk_cnt = BufferPlan.to_mojo_int(SymDim.max_one(mk))
      kn_cnt = BufferPlan.to_mojo_int(SymDim.max_one(kn))
      mn_cnt = BufferPlan.to_mojo_int(SymDim.max_one(mn))
      b_e = BufferPlan.to_mojo_int(batch_total)

      apple_loop_block = fn indent ->
        mm_call =
          emit_apple_fallback_matmul_call(
            "#{st.id}_b",
            dt,
            sc,
            "_va_#{st.id}",
            "_vb_#{st.id}",
            "_vc_#{st.id}",
            m,
            n,
            k,
            transpose_b?,
            indent <> "    "
          )

        """
        #{indent}var _ba_#{st.id} = Int(#{a_buf}.unsafe_ptr())
        #{indent}var _bb_#{st.id} = Int(#{b_buf}.unsafe_ptr())
        #{indent}var _bc_#{st.id} = Int(d_#{st.out_node}.unsafe_ptr())
        #{indent}for _bi_#{st.id} in range(#{b_e}):
        #{indent}    var _va_#{st.id} = DeviceBuffer[#{dt}](ctx[], Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_ba_#{st.id} + _bi_#{st.id} * #{mk_bytes}), #{mk_cnt}, owning=False)
        #{indent}    var _vb_#{st.id} = DeviceBuffer[#{dt}](ctx[], Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_bb_#{st.id} + _bi_#{st.id} * #{kn_bytes}), #{kn_cnt}, owning=False)
        #{indent}    var _vc_#{st.id} = DeviceBuffer[#{dt}](ctx[], Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_bc_#{st.id} + _bi_#{st.id} * #{mn_bytes}), #{mn_cnt}, owning=False)
        #{mm_call}
        """
        |> String.trim_trailing()
      end

      loop_mm_call =
        if transpose_b?,
          do:
            "matmul[transpose_b=True](TileTensor(_vc_#{st.id}, #{BufferPlan.to_mojo_row_major([m, n])}), TileTensor(_va_#{st.id}, #{BufferPlan.to_mojo_row_major([m, k])}), TileTensor(_vb_#{st.id}, #{BufferPlan.to_mojo_row_major(b_dims_2d)}), ctx[])",
          else:
            "matmul(TileTensor(_vc_#{st.id}, #{BufferPlan.to_mojo_row_major([m, n])}), TileTensor(_va_#{st.id}, #{BufferPlan.to_mojo_row_major([m, k])}), TileTensor(_vb_#{st.id}, #{BufferPlan.to_mojo_row_major(b_dims_2d)}), ctx[])"

      loop_block = fn indent ->
        """
        #{indent}if ctx[].api() == "hip":
        #{indent}    ctx[].synchronize()
        #{indent}var _ba_#{st.id} = Int(#{a_buf}.unsafe_ptr())
        #{indent}var _bb_#{st.id} = Int(#{b_buf}.unsafe_ptr())
        #{indent}var _bc_#{st.id} = Int(d_#{st.out_node}.unsafe_ptr())
        #{indent}for _bi_#{st.id} in range(#{b_e}):
        #{indent}    var _va_#{st.id} = Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=_ba_#{st.id} + _bi_#{st.id} * #{mk_bytes})
        #{indent}    var _vb_#{st.id} = Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=_bb_#{st.id} + _bi_#{st.id} * #{kn_bytes})
        #{indent}    var _vc_#{st.id} = DeviceBuffer[#{dt}](ctx[], Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_bc_#{st.id} + _bi_#{st.id} * #{mn_bytes}), #{mn_cnt}, owning=False)
        #{indent}    #{loop_mm_call}
        """
        |> String.trim_trailing()
      end

      bmm_call =
        if transpose_b?,
          do:
            "batched_matmul[transpose_b=True](_tc_#{st.id}, _ta_#{st.id}, _tb_#{st.id}, context=ctx[])",
          else: "batched_matmul(_tc_#{st.id}, _ta_#{st.id}, _tb_#{st.id}, context=ctx[])"

      bmm_block = fn indent ->
        """
        #{indent}if ctx[].api() == "hip":
        #{indent}    ctx[].synchronize()
        #{indent}var _ta_#{st.id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(#{a_buf}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major([batch_total, m, k])})
        #{indent}var _tb_#{st.id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(#{b_buf}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major(b_dims_3d)})
        #{indent}var _tc_#{st.id} = TileTensor(Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(d_#{st.out_node}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major([batch_total, m, n])})
        #{indent}#{bmm_call}
        """
        |> String.trim_trailing()
      end

      strict_f32_loop_block = fn indent ->
        mm =
          emit_strict_f32_matmul_call(
            "#{st.id}_sf32",
            "_va_#{st.id}",
            "_vb_#{st.id}",
            "_vc_#{st.id}",
            m,
            n,
            k,
            transpose_b?,
            apple_fb?,
            indent <> "    "
          )

        """
        #{indent}var _ba_#{st.id} = Int(#{a_buf}.unsafe_ptr())
        #{indent}var _bb_#{st.id} = Int(#{b_buf}.unsafe_ptr())
        #{indent}var _bc_#{st.id} = Int(d_#{st.out_node}.unsafe_ptr())
        #{indent}for _bi_#{st.id} in range(#{b_e}):
        #{indent}    var _va_#{st.id} = DeviceBuffer[DType.float32](ctx[], Pointer[Float32, MutAnyOrigin](unsafe_from_address=_ba_#{st.id} + _bi_#{st.id} * #{mk_bytes}), #{mk_cnt}, owning=False)
        #{indent}    var _vb_#{st.id} = DeviceBuffer[DType.float32](ctx[], Pointer[Float32, MutAnyOrigin](unsafe_from_address=_bb_#{st.id} + _bi_#{st.id} * #{kn_bytes}), #{kn_cnt}, owning=False)
        #{indent}    var _vc_#{st.id} = DeviceBuffer[DType.float32](ctx[], Pointer[Float32, MutAnyOrigin](unsafe_from_address=_bc_#{st.id} + _bi_#{st.id} * #{mn_bytes}), #{mn_cnt}, owning=False)
        #{mm}
        """
        |> String.trim_trailing()
      end

      gfx10_loop_block = fn indent ->
        if st.type in [{:f, 16}, {:bf, 16}] do
          m_e = BufferPlan.to_mojo_int(m)
          n_e = BufferPlan.to_mojo_int(n)
          k_e = BufferPlan.to_mojo_int(k)
          tb_str = if transpose_b?, do: "True", else: "False"

          """
          #{indent}var _ba_#{st.id} = Int(#{a_buf}.unsafe_ptr())
          #{indent}var _bb_#{st.id} = Int(#{b_buf}.unsafe_ptr())
          #{indent}var _bc_#{st.id} = Int(d_#{st.out_node}.unsafe_ptr())
          #{indent}for _bi_#{st.id} in range(#{b_e}):
          #{indent}    var _va_#{st.id} = DeviceBuffer[#{dt}](ctx[], Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_ba_#{st.id} + _bi_#{st.id} * #{mk_bytes}), #{mk_cnt}, owning=False)
          #{indent}    var _vb_#{st.id} = DeviceBuffer[#{dt}](ctx[], Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_bb_#{st.id} + _bi_#{st.id} * #{kn_bytes}), #{kn_cnt}, owning=False)
          #{indent}    var _vc_#{st.id} = DeviceBuffer[#{dt}](ctx[], Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_bc_#{st.id} + _bi_#{st.id} * #{mn_bytes}), #{mn_cnt}, owning=False)
          #{indent}    ctx[].enqueue_function[_dfm_apple_gemm_fb[#{dt}, #{tb_str}]](_va_#{st.id}, _vb_#{st.id}, _vc_#{st.id}, Int64(#{m_e}), Int64(#{n_e}), Int64(#{k_e}), grid_dim=((#{m_e}) * (#{n_e}) + 255) // 256, block_dim=256)
          """
          |> String.trim_trailing()
        else
          loop_block.(indent)
        end
      end

      tb_bool = if transpose_b?, do: "True", else: "False"

      vendor_blas_loop_block = fn indent, hip_sync? ->
        sync_line = if hip_sync?, do: "#{indent}ctx[].synchronize()\n", else: ""

        """
        #{sync_line}#{indent}var _ba_#{st.id} = Int(#{a_buf}.unsafe_ptr())
        #{indent}var _bb_#{st.id} = Int(#{b_buf}.unsafe_ptr())
        #{indent}var _bc_#{st.id} = Int(d_#{st.out_node}.unsafe_ptr())
        #{indent}for _bi_#{st.id} in range(#{b_e}):
        #{indent}    var _va_#{st.id} = Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=_ba_#{st.id} + _bi_#{st.id} * #{mk_bytes})
        #{indent}    var _vb_#{st.id} = Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=_bb_#{st.id} + _bi_#{st.id} * #{kn_bytes})
        #{indent}    var _vc_#{st.id} = Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_bc_#{st.id} + _bi_#{st.id} * #{mn_bytes})
        #{indent}    vendor_blas.matmul(ctx[], TileTensor(_vc_#{st.id}, #{BufferPlan.to_mojo_row_major([m, n])}), TileTensor(_va_#{st.id}, #{BufferPlan.to_mojo_row_major([m, k])}), TileTensor(_vb_#{st.id}, #{BufferPlan.to_mojo_row_major(b_dims_2d)}), c_row_major=True, transpose_b=#{tb_bool})
        """
        |> String.trim_trailing()
      end

      wrap_gfx10 = fn regular_block ->
        cond do
          st.type == {:bf, 16} ->
            # Workaround for Mojo 1.3.0 CUDA bf16 linalg.matmul bugs (#7965, #7165, #6883)
            # and AMD gfx942 bf16 gemv_split_k LLVM fdot2 ISel crash:
            # https://github.com/modular/modular/issues/7965, #7165, #6883
            """
                    comptime if #{arch_is_gfx10_expr()}:
            #{gfx10_loop_block.("            ")}
                    elif #{arch_is_nvidia_expr()}:
            #{vendor_blas_loop_block.("            ", false)}
                    elif #{arch_is_amd_expr()}:
            #{vendor_blas_loop_block.("            ", true)}
                    else:
            #{String.replace(regular_block, "\n", "\n    ") |> then(&("    " <> &1))}
            """
            |> String.trim_trailing()

          st.type == {:f, 32} ->
            # Workaround for AMD RDNA4 stock f32 matmul 10-20x slowdown vs rocBLAS:
            # https://github.com/modular/modular/issues/7331
            """
                    comptime if #{arch_is_amd_expr()}:
            #{vendor_blas_loop_block.("            ", true)}
                    else:
            #{String.replace(regular_block, "\n", "\n    ") |> then(&("    " <> &1))}
            """
            |> String.trim_trailing()

          true ->
            """
                    comptime if #{arch_is_gfx10_expr()}:
            #{gfx10_loop_block.("            ")}
                    else:
            #{String.replace(regular_block, "\n", "\n    ") |> then(&("    " <> &1))}
            """
            |> String.trim_trailing()
        end
      end

      core_launch =
        cond do
          not allow_tf32? and st.type == {:f, 32} ->
            strict_f32_loop_block.("        ")

          apple_fb? ->
            apple_loop_block.("        ")

          dynamic_batch_float_gemm?(st, plan) ->
            wrap_gfx10.(
              """
                      if #{b_e} <= 64:
              #{loop_block.("            ")}
                      else:
              #{bmm_block.("            ")}
              """
              |> String.trim_trailing()
            )

          fast_loop_batched_gemm?(st, plan) ->
            wrap_gfx10.(loop_block.("        "))

          true ->
            wrap_gfx10.(bmm_block.("        "))
        end

      launch =
        (a_prep ++ b_prep ++ [core_launch])
        |> Enum.join("\n")
        |> guard_launch_or_zero([batch_total, m, n], [k], st.out_node, st.size, st.type)

      {"", launch}
    end
  end

  @doc false
  def emit_gpu_gemm_2d_fallback(st) do
    {m, k} = st.lhs_shape
    transpose_b? = simple_transpose_b?(st)
    n = if transpose_b?, do: elem(st.rhs_shape, 0), else: elem(st.rhs_shape, 1)
    kname = "_gpu_stage_#{st.id}"
    sc = Types.mojo_scalar(st.type)
    acc_type = Types.compute_type(st.type)
    zero = Types.format_literal(0, acc_type)
    m_e = BufferPlan.to_mojo_int(m)
    k_e = BufferPlan.to_mojo_int(k)
    n_e = BufferPlan.to_mojo_int(n)
    a_val = Types.to_compute("a[unsafe_offset=a_row + kk]", st.type)

    b_off = if transpose_b?, do: "col * #{k_e} + kk", else: "kk * #{n_e} + col"
    b_val = Types.to_compute("b[unsafe_offset=#{b_off}]", st.type)
    c_val = Types.from_compute("acc", st.type)

    body =
      """
          var col = Int(block_idx.x * block_dim.x + thread_idx.x)
          if col < #{n_e}:
              var row = Int(block_idx.y * block_dim.y + thread_idx.y)
              var row_stride = Int(grid_dim.y * block_dim.y)
              while row < #{m_e}:
                  var acc = #{zero}
                  var a_row = row * #{k_e}
                  for kk in range(#{k_e}):
                      acc = acc + #{a_val} * #{b_val}
                  c[unsafe_offset=row * #{n_e} + col] = #{c_val}
                  row += row_stride
      """
      |> String.trim_trailing()

    {params, call_args} =
      with_dim_params(
        [
          "    a: Pointer[#{sc}, MutAnyOrigin],",
          "    b: Pointer[#{sc}, MutAnyOrigin],",
          "    c: Pointer[#{sc}, MutAnyOrigin],"
        ],
        [dev_arg(st.lhs, st.type), dev_arg(st.rhs, st.type), dev_arg(st.out_node, st.type)],
        body
      )

    kernel =
      """
      def #{kname}(
      #{Enum.join(params, "\n")}
      ):
      #{body}
      """
      |> String.trim_trailing()

    gx = BufferPlan.to_mojo_int(SymDim.ceil_div(n, @tile_2d))
    gy = "min(#{BufferPlan.to_mojo_int(SymDim.ceil_div(m, @tile_2d))}, 65535)"

    launch =
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=(#{gx}, #{gy}), block_dim=(#{@tile_2d}, #{@tile_2d}))"
      |> guard_launch([m, n])

    {kernel, launch}
  end

  @doc false
  def emit_gpu_batched_gemm_fallback(st) do
    dims1 = Tuple.to_list(st.lhs_shape)
    dims2 = Tuple.to_list(st.rhs_shape)
    nb = length(st.b1)
    transpose_b? = batched_transpose_b?(st)
    batch_total = dims1 |> Enum.take(nb) |> Enum.reduce(1, &SymDim.mul(&2, &1))
    m = Enum.at(dims1, nb)
    k = Enum.at(dims1, nb + 1)
    n = if transpose_b?, do: Enum.at(dims2, nb), else: Enum.at(dims2, nb + 1)
    kname = "_gpu_stage_#{st.id}"
    sc = Types.mojo_scalar(st.type)
    acc_type = Types.compute_type(st.type)
    zero = Types.format_literal(0, acc_type)
    b_e = BufferPlan.to_mojo_int(batch_total)
    m_e = BufferPlan.to_mojo_int(m)
    k_e = BufferPlan.to_mojo_int(k)
    n_e = BufferPlan.to_mojo_int(n)
    mk_e = BufferPlan.to_mojo_int(SymDim.mul(m, k))
    kn_e = BufferPlan.to_mojo_int(SymDim.mul(k, n))
    mn_e = BufferPlan.to_mojo_int(SymDim.mul(m, n))
    a_val = Types.to_compute("a[unsafe_offset=a_row + kk]", st.type)

    b_off = if transpose_b?, do: "b_base + col * #{k_e} + kk", else: "b_base + kk * #{n_e} + col"
    b_val = Types.to_compute("b[unsafe_offset=#{b_off}]", st.type)
    c_val = Types.from_compute("acc", st.type)

    body =
      """
          var col = Int(block_idx.x * block_dim.x + thread_idx.x)
          if col < #{n_e}:
              var batch = Int(block_idx.z)
              var batch_stride = Int(grid_dim.z)
              var row_stride = Int(grid_dim.y * block_dim.y)
              while batch < #{b_e}:
                  var b_base = batch * #{kn_e}
                  var row = Int(block_idx.y * block_dim.y + thread_idx.y)
                  while row < #{m_e}:
                      var acc = #{zero}
                      var a_row = batch * #{mk_e} + row * #{k_e}
                      for kk in range(#{k_e}):
                          acc = acc + #{a_val} * #{b_val}
                      c[unsafe_offset=batch * #{mn_e} + row * #{n_e} + col] = #{c_val}
                      row += row_stride
                  batch += batch_stride
      """
      |> String.trim_trailing()

    {params, call_args} =
      with_dim_params(
        [
          "    a: Pointer[#{sc}, MutAnyOrigin],",
          "    b: Pointer[#{sc}, MutAnyOrigin],",
          "    c: Pointer[#{sc}, MutAnyOrigin],"
        ],
        [dev_arg(st.lhs, st.type), dev_arg(st.rhs, st.type), dev_arg(st.out_node, st.type)],
        body
      )

    kernel =
      """
      def #{kname}(
      #{Enum.join(params, "\n")}
      ):
      #{body}
      """
      |> String.trim_trailing()

    gx = BufferPlan.to_mojo_int(SymDim.ceil_div(n, @tile_2d))
    gy = "min(#{BufferPlan.to_mojo_int(SymDim.ceil_div(m, @tile_2d))}, 65535)"
    gz = "min(#{b_e}, 65535)"

    launch =
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=(#{gx}, #{gy}, #{gz}), block_dim=(#{@tile_2d}, #{@tile_2d}, 1))"
      |> guard_launch([batch_total, m, n])

    {kernel, launch}
  end

  @doc false
  def emit_gpu_general_dot(st) do
    kname = "_gpu_stage_#{st.id}"
    dims1 = Tuple.to_list(st.lhs_shape)
    dims2 = Tuple.to_list(st.rhs_shape)
    strides1 = Types.row_major_strides(st.lhs_shape)
    strides2 = Types.row_major_strides(st.rhs_shape)
    out_dims = Tuple.to_list(st.out_shape)
    out_strides = Types.row_major_strides(st.out_shape)

    free1 = Enum.to_list(0..(length(dims1) - 1)//1) -- (st.b1 ++ st.c1)
    free2 = Enum.to_list(0..(length(dims2) - 1)//1) -- (st.b2 ++ st.c2)
    nb = length(st.b1)
    nf1 = length(free1)

    c_dims = Enum.map(st.c1, &Enum.at(dims1, &1))
    c_strides = Types.row_major_strides(List.to_tuple(c_dims))
    c_size = Enum.reduce(c_dims, 1, &SymDim.mul(&2, &1))

    term = fn idx_var, ax, dims, strides, ts ->
      c = Ops.coord_expr(idx_var, ax, dims, strides)
      if SymDim.static_eq?(ts, 1), do: c, else: "(#{c}) * #{BufferPlan.to_mojo_int(ts)}"
    end

    lhs_base_terms =
      Enum.with_index(st.b1, &term.("_o", &2, out_dims, out_strides, Enum.at(strides1, &1))) ++
        Enum.with_index(
          free1,
          &term.("_o", nb + &2, out_dims, out_strides, Enum.at(strides1, &1))
        )

    rhs_base_terms =
      Enum.with_index(st.b2, &term.("_o", &2, out_dims, out_strides, Enum.at(strides2, &1))) ++
        Enum.with_index(
          free2,
          &term.("_o", nb + nf1 + &2, out_dims, out_strides, Enum.at(strides2, &1))
        )

    lhs_k_terms =
      Enum.with_index(st.c1, &term.("_k", &2, c_dims, c_strides, Enum.at(strides1, &1)))

    rhs_k_terms =
      Enum.with_index(st.c2, &term.("_k", &2, c_dims, c_strides, Enum.at(strides2, &1)))

    join = fn
      [] -> "0"
      l -> Enum.join(l, " + ")
    end

    acc_type = Types.compute_type(st.type)
    zero = Types.format_literal(0, acc_type)
    l_sc = Types.mojo_scalar(st.lhs_type)
    r_sc = Types.mojo_scalar(st.rhs_type)
    o_sc = Types.mojo_scalar(st.type)

    l_val =
      Types.cast_expr("a[unsafe_offset=_l_base + #{join.(lhs_k_terms)}]", st.lhs_type, acc_type)

    r_val =
      Types.cast_expr("b[unsafe_offset=_r_base + #{join.(rhs_k_terms)}]", st.rhs_type, acc_type)

    c_val = Types.from_compute("_acc", st.type)

    body =
      """
          var _o = Int(block_idx.x * block_dim.x + thread_idx.x)
          if _o < #{BufferPlan.to_mojo_int(st.size)}:
              var _l_base = #{join.(lhs_base_terms)}
              var _r_base = #{join.(rhs_base_terms)}
              var _acc = #{zero}
              for _k in range(#{BufferPlan.to_mojo_int(c_size)}):
                  _acc = _acc + #{l_val} * #{r_val}
              c[unsafe_offset=_o] = #{c_val}
      """
      |> String.trim_trailing()

    {params, call_args} =
      with_dim_params(
        [
          "    a: Pointer[#{l_sc}, MutAnyOrigin],",
          "    b: Pointer[#{r_sc}, MutAnyOrigin],",
          "    c: Pointer[#{o_sc}, MutAnyOrigin],"
        ],
        [
          dev_arg(st.lhs, st.lhs_type),
          dev_arg(st.rhs, st.rhs_type),
          dev_arg(st.out_node, st.type)
        ],
        body
      )

    kernel =
      """
      def #{kname}(
      #{Enum.join(params, "\n")}
      ):
      #{body}
      """
      |> String.trim_trailing()

    grid = BufferPlan.to_mojo_int(SymDim.ceil_div(st.size, @block_1d))

    launch =
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=#{@block_1d})"
      |> guard_launch([st.size])

    {kernel, launch}
  end

  @doc false
  def small_n_mixed_f32_gemm?(st) do
    if tuple_size(st.lhs_shape) == 2 and tuple_size(st.rhs_shape) == 2 and
         st.c1 == [1] and st.b1 == [] and st.c2 in [[0], [1]] and st.b2 == [] and
         st.type == {:f, 32} and
         st.lhs_type in [{:f, 32}, {:f, 16}, {:bf, 16}] and
         st.rhs_type in [{:f, 32}, {:f, 16}, {:bf, 16}] do
      transpose_b? = st.c2 == [1]
      n = if transpose_b?, do: elem(st.rhs_shape, 0), else: elem(st.rhs_shape, 1)

      st.lhs_type != {:f, 32} or st.rhs_type != {:f, 32} or
        (transpose_b? and SymDim.static_int?(n) and n <= 512)
    else
      false
    end
  end

  @doc false
  def emit_gpu_small_n_gemm(st, %{apple_m5_mma?: apple_m5_mma?}) do
    {m, k} = st.lhs_shape
    transpose_b? = st.c2 == [1]
    n = if transpose_b?, do: elem(st.rhs_shape, 0), else: elem(st.rhs_shape, 1)
    lt = Types.mojo_dtype(st.lhs_type)
    rt = Types.mojo_dtype(st.rhs_type)
    tb = if transpose_b?, do: "True", else: "False"
    m_e = BufferPlan.to_mojo_int(m)
    n_e = BufferPlan.to_mojo_int(n)
    k_e = BufferPlan.to_mojo_int(k)

    use_m5_mma? =
      apple_m5_mma? and st.lhs_type == st.rhs_type and st.lhs_type in [{:bf, 16}, {:f, 16}]

    gemv_call = fn ind ->
      gx = "((#{n_e}) + (128 // WARP_SIZE) - 1) // (128 // WARP_SIZE)"
      gy = "min(((#{m_e}) + 3) // 4, 65535)"

      "#{ind}ctx[].enqueue_function[_dfm_gpu_small_n_gemv_nt[#{lt}, #{rt}]](d_#{st.lhs}, d_#{st.rhs}, d_#{st.out_node}, Int64(#{m_e}), Int32(#{n_e}), Int64(#{k_e}), grid_dim=(#{gx}, #{gy}), block_dim=128)"
    end

    gemm_call = fn ind ->
      if use_m5_mma? do
        gx = "((#{n_e}) + 31) // 32"
        gy = "min(((#{m_e}) + 31) // 32, 65535)"

        "#{ind}ctx[].enqueue_function[_dfm_gpu_small_n_gemm_apple_m5[#{lt}, #{tb}]](d_#{st.lhs}, d_#{st.rhs}, d_#{st.out_node}, Int64(#{m_e}), Int32(#{n_e}), Int64(#{k_e}), grid_dim=(#{gx}, #{gy}), block_dim=128)"
      else
        gx = "((#{n_e}) + 31) // 32"
        gy = "min(((#{m_e}) + 15) // 16, 65535)"

        "#{ind}ctx[].enqueue_function[_dfm_gpu_small_n_gemm[#{lt}, #{rt}, #{tb}]](d_#{st.lhs}, d_#{st.rhs}, d_#{st.out_node}, Int64(#{m_e}), Int32(#{n_e}), Int64(#{k_e}), grid_dim=(#{gx}, #{gy}), block_dim=128)"
      end
    end

    body =
      cond do
        transpose_b? and SymDim.static_int?(m) and m <= 8 ->
          gemv_call.("        ")

        not transpose_b? or (SymDim.static_int?(m) and m > 8) ->
          gemm_call.("        ")

        true ->
          """
                  if (#{m_e}) <= 8:
          #{gemv_call.("            ")}
                  else:
          #{gemm_call.("            ")}
          """
          |> String.trim_trailing()
      end

    launch = guard_launch_or_zero(body, [m, n], [k], st.out_node, st.size, st.type)
    {"", launch}
  end
end
