defmodule DarkFlameMaster.Codegen.CPU.MatMul do
  @moduledoc false

  alias DarkFlameMaster.{BufferPlan, SymDim, Types}
  alias DarkFlameMaster.Codegen.Ops

  import DarkFlameMaster.Codegen.CPU.Emit,
    only: [emit_inline_par_dispatch: 9, indent_cpu_lines: 2, term_for_coord: 5]

  ## Dot / MatMul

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

          tiny_static? =
            SymDim.static_int?(m) and SymDim.static_int?(n) and SymDim.static_int?(k) and
              m * n * k < 512

          if tiny_static? do
            :general
          else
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

          tiny_static? =
            SymDim.static_int?(batch) and SymDim.static_int?(m) and SymDim.static_int?(n) and
              SymDim.static_int?(k) and batch * m * n * k < 512

          if tiny_static? do
            :general
          else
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
          end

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
      st.c1 == [1] and st.b1 == [] and st.c2 == [0] and st.b2 == [] and
      st.lhs_type == st.type and st.rhs_type == st.type and
      not Types.fp8_type?(st.type) and not Types.complex_type?(st.type)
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
      st.c1 == [r1 - 1] and st.c2 == [r2 - 2] and
      st.lhs_type == st.type and st.rhs_type == st.type and
      not Types.fp8_type?(st.type) and not Types.complex_type?(st.type)
  end

  defp guard_cpu_block(block, exprs) do
    needed =
      exprs
      |> Enum.reject(&SymDim.static_gt?(&1, 0))
      |> Enum.uniq()

    case needed do
      [] ->
        block

      list ->
        cond_str = Enum.map_join(list, " and ", fn e -> "#{BufferPlan.to_mojo_int(e)} > 0" end)

        indented =
          block
          |> String.split("\n")
          |> Enum.map_join("\n", &("    " <> &1))

        "    if #{cond_str}:\n#{indented}"
    end
  end

  defp guard_cpu_block_or_zero(block, out_dims, red_dims, out_node, out_size, out_type) do
    if Enum.any?(out_dims, &SymDim.static_eq?(&1, 0)) do
      "    pass"
    else
      red_needed =
        red_dims
        |> Enum.reject(&SymDim.static_gt?(&1, 0))
        |> Enum.uniq()

      nbytes = SymDim.mul(out_size, Types.byte_width(out_type))

      memset_line =
        "_ = external_call[\"memset\", Pointer[UInt8, MutAnyOrigin]](b_#{out_node}.unsafe_bitcast[UInt8](), c_int(0), #{BufferPlan.to_mojo_int(nbytes)})"

      inner =
        cond do
          Enum.any?(red_needed, &SymDim.static_eq?(&1, 0)) ->
            "    " <> memset_line

          red_needed == [] ->
            block

          true ->
            cond_str =
              Enum.map_join(red_needed, " and ", fn e -> "#{BufferPlan.to_mojo_int(e)} > 0" end)

            indented = indent_cpu_lines(block, "    ")
            "    if #{cond_str}:\n#{indented}\n    else:\n        #{memset_line}"
        end

      guard_cpu_block(inner, out_dims)
    end
  end

  @doc false
  def cpu_matmul_call(transpose_b?, tc, ta, tb, ep_fn \\ nil) do
    cond do
      transpose_b? and ep_fn ->
        "matmul[transpose_b=True](#{tc}, #{ta}, #{tb}, #{ep_fn}, _cpu_ctx[])"

      ep_fn ->
        "matmul(#{tc}, #{ta}, #{tb}, #{ep_fn}, _cpu_ctx[])"

      transpose_b? ->
        "matmul[transpose_b=True](#{tc}, #{ta}, #{tb}, _cpu_ctx[])"

      true ->
        "matmul(#{tc}, #{ta}, #{tb}, _cpu_ctx[])"
    end
  end

  defp static_apple_amx_choice(dims) do
    if Enum.all?(dims, &is_integer/1) do
      macs = Enum.reduce(dims, 1, &(&1 * &2))
      if macs >= 262_144, do: :amx_only, else: :direct_only
    else
      :runtime_dispatch
    end
  end

  @doc false
  def emit_linalg_gemm_2d(st, plan, standalone_gemm?) do
    if SymDim.static_eq?(plan.k, 0) do
      header =
        if standalone_gemm?,
          do: "    # stage #{st.id}: standalone blocked GEMM CPU (zero-K)\n",
          else: "    # stage #{st.id}: MAX linalg.matmul CPU (zero-K)\n"

      header <>
        guard_cpu_block_or_zero("", [plan.m, plan.n], [0], st.out_node, st.size, st.type)
    else
      dt = Types.mojo_dtype(st.type)
      sc = Types.mojo_scalar(st.type)

      {eff_m, eff_n, eff_k, transpose_b?, a_ptr, b_ptr, c_ptr, prep_lines, post_lines} =
        if plan.swap_ab? do
          {c_prep, c_ptr, c_post} =
            case plan.out_trans do
              {1, tr, tc} ->
                mn_e = BufferPlan.to_mojo_int(SymDim.max_one(st.size))
                tr_e = BufferPlan.to_mojo_int(tr)
                tc_e = BufferPlan.to_mojo_int(tc)

                {
                  [
                    "    var _dc_buf_#{st.id} = _DfmCpuBuf[#{sc}](#{mn_e}, False)",
                    "    if _dc_buf_#{st.id}.addr == 0:",
                    "        return c_int(-1)",
                    "    var _dc_#{st.id} = _dc_buf_#{st.id}.ptr()"
                  ],
                  "_dc_#{st.id}",
                  [
                    "    _dfm_cpu_transpose_3d[#{dt}](_dc_#{st.id}, b_#{st.out_node}, 1, #{tr_e}, #{tc_e}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx)",
                    "    _ = _dc_buf_#{st.id}^"
                  ]
                }

              nil ->
                {[], "b_#{st.out_node}", []}
            end

          {plan.n, plan.m, plan.k, false, "b_#{st.rhs}", "b_#{st.lhs}", c_ptr, c_prep, c_post}
        else
          {a_prep, a_ptr, a_post} =
            case plan.a_trans do
              {tb, tr, tc} ->
                a_sz_e = BufferPlan.to_mojo_int(SymDim.max_one(Types.shape_size(st.lhs_shape)))
                tb_e = BufferPlan.to_mojo_int(tb)
                tr_e = BufferPlan.to_mojo_int(tr)
                tc_e = BufferPlan.to_mojo_int(tc)

                {
                  [
                    "    var _da_buf_#{st.id} = _DfmCpuBuf[#{sc}](#{a_sz_e}, False)",
                    "    if _da_buf_#{st.id}.addr == 0:",
                    "        return c_int(-1)",
                    "    var _da_#{st.id} = _da_buf_#{st.id}.ptr()",
                    "    _dfm_cpu_transpose_3d[#{dt}](b_#{st.lhs}, _da_#{st.id}, #{tb_e}, #{tr_e}, #{tc_e}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx)"
                  ],
                  "_da_#{st.id}",
                  ["    _ = _da_buf_#{st.id}^"]
                }

              nil ->
                {[], "b_#{st.lhs}", []}
            end

          {b_prep, b_ptr, b_post} =
            case plan.b_trans do
              {tb, tr, tc} ->
                b_sz_e = BufferPlan.to_mojo_int(SymDim.max_one(Types.shape_size(st.rhs_shape)))
                tb_e = BufferPlan.to_mojo_int(tb)
                tr_e = BufferPlan.to_mojo_int(tr)
                tc_e = BufferPlan.to_mojo_int(tc)

                {
                  [
                    "    var _db_buf_#{st.id} = _DfmCpuBuf[#{sc}](#{b_sz_e}, False)",
                    "    if _db_buf_#{st.id}.addr == 0:",
                    "        return c_int(-1)",
                    "    var _db_#{st.id} = _db_buf_#{st.id}.ptr()",
                    "    _dfm_cpu_transpose_3d[#{dt}](b_#{st.rhs}, _db_#{st.id}, #{tb_e}, #{tr_e}, #{tc_e}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx)"
                  ],
                  "_db_#{st.id}",
                  ["    _ = _db_buf_#{st.id}^"]
                }

              nil ->
                {[], "b_#{st.rhs}", []}
            end

          {plan.m, plan.n, plan.k, plan.transpose_b?, a_ptr, b_ptr, "b_#{st.out_node}",
           a_prep ++ b_prep, a_post ++ b_post}
        end

      m = eff_m
      n = eff_n
      k = eff_k
      b_dims = if transpose_b?, do: [n, k], else: [k, n]

      direct_call =
        cpu_matmul_call(transpose_b?, "_tc_#{st.id}", "_ta_#{st.id}", "_tb_#{st.id}")

      direct_body = fn ind ->
        """
        #{ind}var _ta_#{st.id} = TileTensor(#{a_ptr}, #{BufferPlan.to_mojo_row_major([m, k])})
        #{ind}var _tb_#{st.id} = TileTensor(#{b_ptr}, #{BufferPlan.to_mojo_row_major(b_dims)})
        #{ind}var _tc_#{st.id} = TileTensor(#{c_ptr}, #{BufferPlan.to_mojo_row_major([m, n])})
        #{ind}#{direct_call}
        """
        |> String.trim_trailing()
      end

      core_block =
        if standalone_gemm? do
          tb_flag = if transpose_b?, do: "True", else: "False"
          m_e = BufferPlan.to_mojo_int(m)
          n_e = BufferPlan.to_mojo_int(n)
          k_e = BufferPlan.to_mojo_int(k)

          "    _dfm_cpu_standalone_gemm[#{dt}, #{tb_flag}](#{a_ptr}, #{b_ptr}, #{c_ptr}, #{m_e}, #{n_e}, #{k_e}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx)"
        else
          if st.type in [{:f, 16}, {:bf, 16}] do
            m_e = BufferPlan.to_mojo_int(m)
            n_e = BufferPlan.to_mojo_int(n)
            k_e = BufferPlan.to_mojo_int(k)
            mk_e = BufferPlan.to_mojo_int(SymDim.mul(m, k))
            kn_e = BufferPlan.to_mojo_int(SymDim.mul(k, n))
            mn_e = BufferPlan.to_mojo_int(SymDim.mul(m, n))

            f32_call =
              cpu_matmul_call(transpose_b?, "_tcf_#{st.id}", "_taf_#{st.id}", "_tbf_#{st.id}")

            amx_body = fn ind ->
              """
              #{ind}var _af_#{st.id} = alloc(Layout[Float32](length=#{mk_e})).unsafe_leak()
              #{ind}var _bf_#{st.id} = alloc(Layout[Float32](length=#{kn_e})).unsafe_leak()
              #{ind}var _cf_#{st.id} = alloc(Layout[Float32](length=#{mn_e})).unsafe_leak()
              #{ind}try:
              #{ind}    var _ap_#{st.id} = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(_af_#{st.id}))
              #{ind}    var _bp_#{st.id} = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(_bf_#{st.id}))
              #{ind}    var _cp_#{st.id} = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(_cf_#{st.id}))
              #{ind}    _dfm_cpu_cast_pair_to_f32[#{dt}](#{a_ptr}, _ap_#{st.id}, #{mk_e}, #{b_ptr}, _bp_#{st.id}, #{kn_e}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx)
              #{ind}    var _taf_#{st.id} = TileTensor(_ap_#{st.id}, #{BufferPlan.to_mojo_row_major([m, k])})
              #{ind}    var _tbf_#{st.id} = TileTensor(_bp_#{st.id}, #{BufferPlan.to_mojo_row_major(b_dims)})
              #{ind}    var _tcf_#{st.id} = TileTensor(_cp_#{st.id}, #{BufferPlan.to_mojo_row_major([m, n])})
              #{ind}    #{f32_call}
              #{ind}    _dfm_cpu_cast_from_f32[#{dt}](_cp_#{st.id}, #{c_ptr}, #{mn_e}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx)
              #{ind}finally:
              #{ind}    _af_#{st.id}.unsafe_free()
              #{ind}    _bf_#{st.id}.unsafe_free()
              #{ind}    _cf_#{st.id}.unsafe_free()
              """
              |> String.trim_trailing()
            end

            tb_flag = if transpose_b?, do: "True", else: "False"

            bf16_dispatch = fn ind ->
              """
              #{ind}comptime if CompilationTarget.is_macos() and CompilationTarget.is_apple_silicon():
              #{amx_body.(ind <> "    ")}
              #{ind}elif CompilationTarget.has_neon() and not CompilationTarget.is_macos():
              #{ind}    comptime if CompilationTarget._has_feature["bf16"]():
              #{ind}        if (#{m_e}) >= 4:
              #{ind}            _dfm_cpu_bf16_mmla_matmul[#{tb_flag}](#{a_ptr}, #{b_ptr}, #{c_ptr}, #{m_e}, #{n_e}, #{k_e}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx)
              #{ind}        else:
              #{direct_body.(ind <> "            ")}
              #{ind}    else:
              #{direct_body.(ind <> "        ")}
              #{ind}else:
              #{direct_body.(ind <> "    ")}
              """
              |> String.trim_trailing()
            end

            f16_dispatch = fn ind ->
              """
              #{ind}comptime if CompilationTarget.is_macos() and CompilationTarget.is_apple_silicon():
              #{amx_body.(ind <> "    ")}
              #{ind}else:
              #{direct_body.(ind <> "    ")}
              """
              |> String.trim_trailing()
            end

            dispatch_body = if st.type == {:bf, 16}, do: bf16_dispatch, else: f16_dispatch

            case static_apple_amx_choice([m, n, k]) do
              :direct_only ->
                direct_body.("    ")

              :amx_only ->
                dispatch_body.("    ")

              :runtime_dispatch ->
                """
                    if (#{m_e}) * (#{n_e}) * (#{k_e}) >= 262144:
                #{dispatch_body.("        ")}
                    else:
                #{direct_body.("        ")}
                """
                |> String.trim_trailing()
            end
          else
            direct_body.("    ")
          end
        end

      full_block =
        (prep_lines ++ [core_block] ++ post_lines)
        |> Enum.join("\n")
        |> guard_cpu_block_or_zero([plan.m, plan.n], [plan.k], st.out_node, st.size, st.type)

      header =
        if standalone_gemm?,
          do: "    # stage #{st.id}: standalone blocked GEMM CPU\n",
          else: "    # stage #{st.id}: MAX linalg.matmul CPU\n"

      header <> full_block
    end
  end

  @doc false
  def emit_linalg_gemm_2d_fused(st, all_nodes, standalone_gemm?) do
    dot = st.dot
    {m, k} = dot.lhs_shape
    transpose_b? = simple_transpose_b?(dot)
    n = if transpose_b?, do: elem(dot.rhs_shape, 0), else: elem(dot.rhs_shape, 1)
    b_dims = if transpose_b?, do: [n, k], else: [k, n]

    ptr_fn = fn id -> "b_#{id}" end
    {_captured_ids, ep_fn_code} = Ops.emit_matmul_epilogue_fn(st, all_nodes, ptr_fn, "    ")

    direct_call =
      cpu_matmul_call(
        transpose_b?,
        "_tc_#{st.id}",
        "_ta_#{st.id}",
        "_tb_#{st.id}",
        "_ep_#{st.id}"
      )

    direct_body = fn ind ->
      """
      #{ind}var _ta_#{st.id} = TileTensor(b_#{dot.lhs}, #{BufferPlan.to_mojo_row_major([m, k])})
      #{ind}var _tb_#{st.id} = TileTensor(b_#{dot.rhs}, #{BufferPlan.to_mojo_row_major(b_dims)})
      #{ind}var _tc_#{st.id} = TileTensor(b_#{st.out_node}, #{BufferPlan.to_mojo_row_major([m, n])})
      #{ind}#{direct_call}
      """
      |> String.trim_trailing()
    end

    header =
      if standalone_gemm?,
        do: "    # stage #{st.id}: standalone blocked GEMM + fused epilogue CPU",
        else: "    # stage #{st.id}: MAX linalg.matmul + fused epilogue CPU"

    dt_out = Types.mojo_dtype(dot.type)
    m_e0 = BufferPlan.to_mojo_int(m)
    n_e0 = BufferPlan.to_mojo_int(n)
    k_e0 = BufferPlan.to_mojo_int(k)

    zero_k_ep_block =
      """
          var _zm_#{st.id} = #{m_e0}
          var _zn_#{st.id} = #{n_e0}
          for _zr in range(_zm_#{st.id}):
              for _zc in range(_zn_#{st.id}):
                  b_#{st.out_node}[unsafe_offset=_zr * _zn_#{st.id} + _zc] = _ep_#{st.id}[#{dt_out}, 1](Coord(_zr, _zc), SIMD[#{dt_out}, 1](0.0))[0]
      """
      |> String.trim_trailing()

    core_call =
      if standalone_gemm? do
        tb_flag = if transpose_b?, do: "True", else: "False"

        ep_width =
          if dot.type in [{:f, 16}, {:bf, 16}],
            do: "simd_width_of[DType.float32]()",
            else: "simd_width_of[#{dt_out}]()"

        """
            _dfm_cpu_standalone_gemm[#{dt_out}, #{tb_flag}](b_#{dot.lhs}, b_#{dot.rhs}, b_#{st.out_node}, #{m_e0}, #{n_e0}, #{k_e0}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx)
            comptime _ep_nelts_#{st.id} = #{ep_width}
            var _ep_m_#{st.id} = #{m_e0}
            var _ep_n_#{st.id} = #{n_e0}
            for _er_#{st.id} in range(_ep_m_#{st.id}):
                var _er_off_#{st.id} = _er_#{st.id} * _ep_n_#{st.id}
                def _ep_apply_#{st.id}[width: Int](_ec: Int) {imm}:
                    var _v = b_#{st.out_node}.unsafe_load[width=width](_er_off_#{st.id} + _ec)
                    b_#{st.out_node}.unsafe_store[width=width](_er_off_#{st.id} + _ec, _ep_#{st.id}[#{dt_out}, width](Coord(_er_#{st.id}, _ec), _v))
                vectorize[_ep_nelts_#{st.id}](_ep_n_#{st.id}, _ep_apply_#{st.id})
        """
        |> String.trim_trailing()
      else
        if dot.type in [{:f, 16}, {:bf, 16}] do
          dt = Types.mojo_dtype(dot.type)
          m_e = m_e0
          n_e = n_e0
          k_e = k_e0
          mk_e = BufferPlan.to_mojo_int(SymDim.mul(m, k))
          kn_e = BufferPlan.to_mojo_int(SymDim.mul(k, n))
          mn_e = BufferPlan.to_mojo_int(SymDim.mul(m, n))

          f32_call =
            cpu_matmul_call(
              transpose_b?,
              "_tcf_#{st.id}",
              "_taf_#{st.id}",
              "_tbf_#{st.id}",
              "_ep_#{st.id}"
            )

          amx_body = fn ind ->
            """
            #{ind}var _af_#{st.id} = alloc(Layout[Float32](length=#{mk_e})).unsafe_leak()
            #{ind}var _bf_#{st.id} = alloc(Layout[Float32](length=#{kn_e})).unsafe_leak()
            #{ind}var _cf_#{st.id} = alloc(Layout[Float32](length=#{mn_e})).unsafe_leak()
            #{ind}try:
            #{ind}    var _ap_#{st.id} = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(_af_#{st.id}))
            #{ind}    var _bp_#{st.id} = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(_bf_#{st.id}))
            #{ind}    var _cp_#{st.id} = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(_cf_#{st.id}))
            #{ind}    _dfm_cpu_cast_pair_to_f32[#{dt}](b_#{dot.lhs}, _ap_#{st.id}, #{mk_e}, b_#{dot.rhs}, _bp_#{st.id}, #{kn_e}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx)
            #{ind}    var _taf_#{st.id} = TileTensor(_ap_#{st.id}, #{BufferPlan.to_mojo_row_major([m, k])})
            #{ind}    var _tbf_#{st.id} = TileTensor(_bp_#{st.id}, #{BufferPlan.to_mojo_row_major(b_dims)})
            #{ind}    var _tcf_#{st.id} = TileTensor(_cp_#{st.id}, #{BufferPlan.to_mojo_row_major([m, n])})
            #{ind}    #{f32_call}
            #{ind}    _dfm_cpu_cast_from_f32[#{dt}](_cp_#{st.id}, b_#{st.out_node}, #{mn_e}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx)
            #{ind}finally:
            #{ind}    _af_#{st.id}.unsafe_free()
            #{ind}    _bf_#{st.id}.unsafe_free()
            #{ind}    _cf_#{st.id}.unsafe_free()
            """
            |> String.trim_trailing()
          end

          fused_cond = "CompilationTarget.is_macos() and CompilationTarget.is_apple_silicon()"

          case static_apple_amx_choice([m, n, k]) do
            :direct_only ->
              direct_body.("    ")

            :amx_only ->
              """
                  comptime if #{fused_cond}:
              #{amx_body.("        ")}
                  else:
              #{direct_body.("        ")}
              """
              |> String.trim_trailing()

            :runtime_dispatch ->
              """
                  comptime if #{fused_cond}:
                      if (#{m_e}) * (#{n_e}) * (#{k_e}) >= 262144:
              #{amx_body.("            ")}
                      else:
              #{direct_body.("            ")}
                  else:
              #{direct_body.("        ")}
              """
              |> String.trim_trailing()
          end
        else
          direct_body.("    ")
        end
      end

    call_block =
      cond do
        SymDim.static_eq?(m, 0) or SymDim.static_eq?(n, 0) ->
          "    pass"

        SymDim.static_eq?(k, 0) ->
          zero_k_ep_block
          |> guard_cpu_block([m, n])

        SymDim.static_gt?(k, 0) ->
          core_call
          |> guard_cpu_block([m, n])

        true ->
          """
              if #{k_e0} > 0:
          #{indent_cpu_lines(core_call, "    ")}
              else:
          #{indent_cpu_lines(zero_k_ep_block, "    ")}
          """
          |> String.trim_trailing()
          |> guard_cpu_block([m, n])
      end

    Enum.join([header, ep_fn_code, call_block], "\n")
  end

  @doc false
  def emit_linalg_batched_gemm(st, plan, standalone_gemm?) do
    if SymDim.static_eq?(plan.k, 0) do
      header =
        if standalone_gemm?,
          do: "    # stage #{st.id}: standalone blocked BMM CPU (zero-K)\n",
          else: "    # stage #{st.id}: MAX linalg.bmm CPU (zero-K)\n"

      header <>
        guard_cpu_block_or_zero(
          "",
          [plan.batch, plan.m, plan.n],
          [0],
          st.out_node,
          st.size,
          st.type
        )
    else
      batch_total = plan.batch
      m = plan.m
      n = plan.n
      k = plan.k
      transpose_b? = plan.transpose_b?
      b_dims = if transpose_b?, do: [batch_total, n, k], else: [batch_total, k, n]
      dt = Types.mojo_dtype(st.type)
      sc = Types.mojo_scalar(st.type)

      {a_prep, a_ptr, a_post} =
        case plan.a_trans do
          {tb, tr, tc} ->
            a_sz_e = BufferPlan.to_mojo_int(SymDim.max_one(Types.shape_size(st.lhs_shape)))
            tb_e = BufferPlan.to_mojo_int(tb)
            tr_e = BufferPlan.to_mojo_int(tr)
            tc_e = BufferPlan.to_mojo_int(tc)

            {
              [
                "    var _da_buf_#{st.id} = _DfmCpuBuf[#{sc}](#{a_sz_e}, False)",
                "    if _da_buf_#{st.id}.addr == 0:",
                "        return c_int(-1)",
                "    var _da_#{st.id} = _da_buf_#{st.id}.ptr()",
                "    _dfm_cpu_transpose_3d[#{dt}](b_#{st.lhs}, _da_#{st.id}, #{tb_e}, #{tr_e}, #{tc_e}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx)"
              ],
              "_da_#{st.id}",
              ["    _ = _da_buf_#{st.id}^"]
            }

          nil ->
            {[], "b_#{st.lhs}", []}
        end

      {b_prep, b_ptr, b_post} =
        case plan.b_trans do
          {tb, tr, tc} ->
            b_sz_e = BufferPlan.to_mojo_int(SymDim.max_one(Types.shape_size(st.rhs_shape)))
            tb_e = BufferPlan.to_mojo_int(tb)
            tr_e = BufferPlan.to_mojo_int(tr)
            tc_e = BufferPlan.to_mojo_int(tc)

            {
              [
                "    var _db_buf_#{st.id} = _DfmCpuBuf[#{sc}](#{b_sz_e}, False)",
                "    if _db_buf_#{st.id}.addr == 0:",
                "        return c_int(-1)",
                "    var _db_#{st.id} = _db_buf_#{st.id}.ptr()",
                "    _dfm_cpu_transpose_3d[#{dt}](b_#{st.rhs}, _db_#{st.id}, #{tb_e}, #{tr_e}, #{tc_e}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx)"
              ],
              "_db_#{st.id}",
              ["    _ = _db_buf_#{st.id}^"]
            }

          nil ->
            {[], "b_#{st.rhs}", []}
        end

      bmm_call =
        if transpose_b?,
          do:
            "batched_matmul[transpose_b=True](_tc_#{st.id}, _ta_#{st.id}, _tb_#{st.id}, context=_cpu_ctx[])",
          else: "batched_matmul(_tc_#{st.id}, _ta_#{st.id}, _tb_#{st.id}, context=_cpu_ctx[])"

      direct_body = fn ind ->
        """
        #{ind}var _ta_#{st.id} = TileTensor(#{a_ptr}, #{BufferPlan.to_mojo_row_major([batch_total, m, k])})
        #{ind}var _tb_#{st.id} = TileTensor(#{b_ptr}, #{BufferPlan.to_mojo_row_major(b_dims)})
        #{ind}var _tc_#{st.id} = TileTensor(b_#{st.out_node}, #{BufferPlan.to_mojo_row_major([batch_total, m, n])})
        #{ind}#{bmm_call}
        """
        |> String.trim_trailing()
      end

      core_block =
        if standalone_gemm? do
          tb_flag = if transpose_b?, do: "True", else: "False"
          b_e = BufferPlan.to_mojo_int(batch_total)
          m_e = BufferPlan.to_mojo_int(m)
          n_e = BufferPlan.to_mojo_int(n)
          k_e = BufferPlan.to_mojo_int(k)

          "    _dfm_cpu_standalone_bmm[#{dt}, #{tb_flag}](#{a_ptr}, #{b_ptr}, b_#{st.out_node}, #{b_e}, #{m_e}, #{n_e}, #{k_e}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx)"
        else
          if st.type in [{:f, 16}, {:bf, 16}] do
            b_e = BufferPlan.to_mojo_int(batch_total)
            m_e = BufferPlan.to_mojo_int(m)
            n_e = BufferPlan.to_mojo_int(n)
            k_e = BufferPlan.to_mojo_int(k)
            mk_e = BufferPlan.to_mojo_int(SymDim.mul(m, k))
            kn_e = BufferPlan.to_mojo_int(SymDim.mul(k, n))
            mn_e = BufferPlan.to_mojo_int(SymDim.mul(m, n))
            b_dims_2d = if transpose_b?, do: [n, k], else: [k, n]

            mm_no_ctx =
              if transpose_b?,
                do: "matmul[transpose_b=True](_tcf, _taf, _tbf)",
                else: "matmul(_tcf, _taf, _tbf)"

            mm_with_ctx =
              cpu_matmul_call(transpose_b?, "_tcf_#{st.id}", "_taf_#{st.id}", "_tbf_#{st.id}")

            amx_par_body = fn ind ->
              bmm_worker_body =
                """
                var _af = alloc(Layout[Float32](length=#{mk_e})).unsafe_leak()
                var _bf = alloc(Layout[Float32](length=#{kn_e})).unsafe_leak()
                var _cf = alloc(Layout[Float32](length=#{mn_e})).unsafe_leak()
                var _ap = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(_af))
                var _bp = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(_bf))
                var _cp = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(_cf))
                for _bi in range(_rs, _re):
                    _dfm_cpu_cast_to_f32_serial[#{dt}](Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_pa_#{st.id} + _bi * (#{mk_e}) * 2), _ap, #{mk_e})
                    _dfm_cpu_cast_to_f32_serial[#{dt}](Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_pb_#{st.id} + _bi * (#{kn_e}) * 2), _bp, #{kn_e})
                    var _taf = TileTensor(_ap, #{BufferPlan.to_mojo_row_major([m, k])})
                    var _tbf = TileTensor(_bp, #{BufferPlan.to_mojo_row_major(b_dims_2d)})
                    var _tcf = TileTensor(_cp, #{BufferPlan.to_mojo_row_major([m, n])})
                    var _bmm_ok = True
                    try:
                        #{mm_no_ctx}
                    except:
                        _ = _err_#{st.id}[].fetch_add(1)
                        _bmm_ok = False
                    if _bmm_ok:
                        _dfm_cpu_cast_from_f32_serial[#{dt}](_cp, Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_pc_#{st.id} + _bi * (#{mn_e}) * 2), #{mn_e})
                _af.unsafe_free()
                _bf.unsafe_free()
                _cf.unsafe_free()
                """
                |> String.trim_trailing()

              bmm_par_block =
                emit_inline_par_dispatch(
                  "bmm_#{st.id}",
                  %{},
                  [
                    {"_pa_#{st.id}", :int},
                    {"_pb_#{st.id}", :int},
                    {"_pc_#{st.id}", :int},
                    {"_err_#{st.id}", {:ptr, "Atomic[Int64]"}}
                  ],
                  bmm_worker_body,
                  "#{b_e}",
                  "max(1, (#{b_e}) // _nw_bmm_#{st.id})",
                  "min(_dfm_nw, min(#{b_e}, 8))",
                  nil,
                  ind
                )

              """
              #{ind}var _pa_#{st.id} = Int(#{a_ptr})
              #{ind}var _pb_#{st.id} = Int(#{b_ptr})
              #{ind}var _pc_#{st.id} = Int(b_#{st.out_node})
              #{ind}var _err_raw_#{st.id} = alloc(Layout[Atomic[Int64]](length=1)).unsafe_leak()
              #{ind}_err_raw_#{st.id}.unsafe_write(Atomic[Int64](0))
              #{ind}var _err_#{st.id} = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=Int(_err_raw_#{st.id}))
              #{bmm_par_block}
              #{ind}var _failed_#{st.id} = Int(_err_#{st.id}[].load())
              #{ind}_err_raw_#{st.id}.unsafe_free()
              #{ind}if _failed_#{st.id} != 0:
              #{ind}    raise Error("CPU batched matmul failed")
              """
              |> String.trim_trailing()
            end

            amx_seq_body = fn ind ->
              """
              #{ind}var _pa_#{st.id} = Int(#{a_ptr})
              #{ind}var _pb_#{st.id} = Int(#{b_ptr})
              #{ind}var _pc_#{st.id} = Int(b_#{st.out_node})
              #{ind}var _af_#{st.id} = alloc(Layout[Float32](length=#{mk_e})).unsafe_leak()
              #{ind}var _bf_#{st.id} = alloc(Layout[Float32](length=#{kn_e})).unsafe_leak()
              #{ind}var _cf_#{st.id} = alloc(Layout[Float32](length=#{mn_e})).unsafe_leak()
              #{ind}try:
              #{ind}    var _ap_#{st.id} = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(_af_#{st.id}))
              #{ind}    var _bp_#{st.id} = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(_bf_#{st.id}))
              #{ind}    var _cp_#{st.id} = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(_cf_#{st.id}))
              #{ind}    var _taf_#{st.id} = TileTensor(_ap_#{st.id}, #{BufferPlan.to_mojo_row_major([m, k])})
              #{ind}    var _tbf_#{st.id} = TileTensor(_bp_#{st.id}, #{BufferPlan.to_mojo_row_major(b_dims_2d)})
              #{ind}    var _tcf_#{st.id} = TileTensor(_cp_#{st.id}, #{BufferPlan.to_mojo_row_major([m, n])})
              #{ind}    for _bi_#{st.id} in range(#{b_e}):
              #{ind}        _dfm_cpu_cast_pair_to_f32[#{dt}](Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_pa_#{st.id} + _bi_#{st.id} * (#{mk_e}) * 2), _ap_#{st.id}, #{mk_e}, Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_pb_#{st.id} + _bi_#{st.id} * (#{kn_e}) * 2), _bp_#{st.id}, #{kn_e}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx)
              #{ind}        #{mm_with_ctx}
              #{ind}        _dfm_cpu_cast_from_f32[#{dt}](_cp_#{st.id}, Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_pc_#{st.id} + _bi_#{st.id} * (#{mn_e}) * 2), #{mn_e}, _dfm_nw, _dfm_par_fn, _dfm_par_ctx)
              #{ind}finally:
              #{ind}    _af_#{st.id}.unsafe_free()
              #{ind}    _bf_#{st.id}.unsafe_free()
              #{ind}    _cf_#{st.id}.unsafe_free()
              """
              |> String.trim_trailing()
            end

            amx_body = fn ind ->
              cond do
                is_integer(batch_total) and batch_total >= 4 ->
                  amx_par_body.(ind)

                is_integer(batch_total) ->
                  amx_seq_body.(ind)

                true ->
                  """
                  #{ind}if (#{b_e}) >= 4:
                  #{amx_par_body.(ind <> "    ")}
                  #{ind}else:
                  #{amx_seq_body.(ind <> "    ")}
                  """
                  |> String.trim_trailing()
              end
            end

            case static_apple_amx_choice([batch_total, m, n, k]) do
              :direct_only ->
                direct_body.("    ")

              :amx_only ->
                """
                    comptime if CompilationTarget.is_macos() and CompilationTarget.is_apple_silicon():
                #{amx_body.("        ")}
                    else:
                #{direct_body.("        ")}
                """
                |> String.trim_trailing()

              :runtime_dispatch ->
                """
                    comptime if CompilationTarget.is_macos() and CompilationTarget.is_apple_silicon():
                        if (#{b_e}) * (#{m_e}) * (#{n_e}) * (#{k_e}) >= 262144:
                #{amx_body.("            ")}
                        else:
                #{direct_body.("            ")}
                    else:
                #{direct_body.("        ")}
                """
                |> String.trim_trailing()
            end
          else
            direct_body.("    ")
          end
        end

      full_block =
        (a_prep ++ b_prep ++ [core_block] ++ a_post ++ b_post)
        |> Enum.join("\n")
        |> guard_cpu_block_or_zero(
          [batch_total, m, n],
          [k],
          st.out_node,
          st.size,
          st.type
        )

      header =
        if standalone_gemm?,
          do: "    # stage #{st.id}: standalone blocked BMM CPU\n",
          else: "    # stage #{st.id}: MAX linalg.bmm CPU\n"

      header <> full_block
    end
  end

  @doc false
  def emit_gemm_2d(st) do
    {m, k} = st.lhs_shape
    {_k, n} = st.rhs_shape
    dtype = Types.mojo_dtype(st.type)
    zero = Types.format_literal(0, st.type)
    m_e = BufferPlan.to_mojo_int(m)
    k_e = BufferPlan.to_mojo_int(k)
    n_e = BufferPlan.to_mojo_int(n)
    mn_e = BufferPlan.to_mojo_int(SymDim.mul(m, n))

    if st.type in [{:f, 16}, {:bf, 16}] do
      """
          # stage #{st.id}: 2D SIMD GEMM (f32 accum)
          comptime nelts_#{st.id} = simd_width_of[DType.float32]()
          if #{m_e} > 0 and #{n_e} > 0:
              for _i in range(#{m_e}):
                  var _c_row = _i * #{n_e}
                  var _a_row = _i * #{k_e}
                  def _gemm_#{st.id}[width: Int](_j: Int) {imm}:
                      var _acc = SIMD[DType.float32, width](0.0)
                      for _k in range(#{k_e}):
                          var _a_ik = Float32(b_#{st.lhs}[unsafe_offset=_a_row + _k])
                          var _b = b_#{st.rhs}.unsafe_load[width=width](_k * #{n_e} + _j).cast[DType.float32]()
                          _acc += _a_ik * _b
                      b_#{st.out_node}.unsafe_store[width=width](_c_row + _j, _acc.cast[#{dtype}]())
                  vectorize[nelts_#{st.id}](#{n_e}, _gemm_#{st.id})
      """
      |> String.trim_trailing()
    else
      """
          # stage #{st.id}: 2D SIMD GEMM
          comptime nelts_#{st.id} = simd_width_of[#{dtype}]()
          for _idx in range(#{mn_e}):
              b_#{st.out_node}[unsafe_offset=_idx] = #{zero}
          if #{n_e} > 0:
              for _i in range(#{m_e}):
                  var _c_row = _i * #{n_e}
                  var _a_row = _i * #{k_e}
                  for _k in range(#{k_e}):
                      var _a_ik = b_#{st.lhs}[unsafe_offset=_a_row + _k]
                      var _b_row = _k * #{n_e}
                      def _gemm_#{st.id}[width: Int](_j: Int) {imm}:
                          var _c = b_#{st.out_node}.unsafe_load[width=width](_c_row + _j)
                          var _b = b_#{st.rhs}.unsafe_load[width=width](_b_row + _j)
                          b_#{st.out_node}.unsafe_store[width=width](_c_row + _j, _c + _a_ik * _b)
                      vectorize[nelts_#{st.id}](#{n_e}, _gemm_#{st.id})
      """
      |> String.trim_trailing()
    end
  end

  @doc false
  def emit_batched_gemm(st) do
    dims1 = Tuple.to_list(st.lhs_shape)
    dims2 = Tuple.to_list(st.rhs_shape)
    nb = length(st.b1)
    batch_total = dims1 |> Enum.take(nb) |> Enum.reduce(1, &SymDim.mul(&2, &1))
    m = Enum.at(dims1, nb)
    k = Enum.at(dims1, nb + 1)
    n = Enum.at(dims2, nb + 1)
    dtype = Types.mojo_dtype(st.type)
    zero = Types.format_literal(0, st.type)
    b_e = BufferPlan.to_mojo_int(batch_total)
    m_e = BufferPlan.to_mojo_int(m)
    k_e = BufferPlan.to_mojo_int(k)
    n_e = BufferPlan.to_mojo_int(n)
    mk_e = BufferPlan.to_mojo_int(SymDim.mul(m, k))
    kn_e = BufferPlan.to_mojo_int(SymDim.mul(k, n))
    mn_e = BufferPlan.to_mojo_int(SymDim.mul(m, n))
    bmn_e = BufferPlan.to_mojo_int(SymDim.mul(batch_total, SymDim.mul(m, n)))

    if st.type in [{:f, 16}, {:bf, 16}] do
      """
          # stage #{st.id}: Batched SIMD GEMM (f32 accum)
          comptime nelts_#{st.id} = simd_width_of[DType.float32]()
          if #{b_e} > 0 and #{m_e} > 0 and #{n_e} > 0:
              for _b in range(#{b_e}):
                  var _a_base = _b * #{mk_e}
                  var _b_base = _b * #{kn_e}
                  var _c_base = _b * #{mn_e}
                  for _i in range(#{m_e}):
                      var _c_row = _c_base + _i * #{n_e}
                      var _a_row = _a_base + _i * #{k_e}
                      def _bgemm_#{st.id}[width: Int](_j: Int) {imm}:
                          var _acc = SIMD[DType.float32, width](0.0)
                          for _k in range(#{k_e}):
                              var _a_ik = Float32(b_#{st.lhs}[unsafe_offset=_a_row + _k])
                              var _bv = b_#{st.rhs}.unsafe_load[width=width](_b_base + _k * #{n_e} + _j).cast[DType.float32]()
                              _acc += _a_ik * _bv
                          b_#{st.out_node}.unsafe_store[width=width](_c_row + _j, _acc.cast[#{dtype}]())
                      vectorize[nelts_#{st.id}](#{n_e}, _bgemm_#{st.id})
      """
      |> String.trim_trailing()
    else
      """
          # stage #{st.id}: Batched SIMD GEMM
          comptime nelts_#{st.id} = simd_width_of[#{dtype}]()
          for _idx in range(#{bmn_e}):
              b_#{st.out_node}[unsafe_offset=_idx] = #{zero}
          if #{n_e} > 0:
              for _b in range(#{b_e}):
                  var _a_base = _b * #{mk_e}
                  var _b_base = _b * #{kn_e}
                  var _c_base = _b * #{mn_e}
                  for _i in range(#{m_e}):
                      var _c_row = _c_base + _i * #{n_e}
                      var _a_row = _a_base + _i * #{k_e}
                      for _k in range(#{k_e}):
                          var _a_ik = b_#{st.lhs}[unsafe_offset=_a_row + _k]
                          var _b_row = _b_base + _k * #{n_e}
                          def _bgemm_#{st.id}[width: Int](_j: Int) {imm}:
                              var _c = b_#{st.out_node}.unsafe_load[width=width](_c_row + _j)
                              var _bv = b_#{st.rhs}.unsafe_load[width=width](_b_row + _j)
                              b_#{st.out_node}.unsafe_store[width=width](_c_row + _j, _c + _a_ik * _bv)
                          vectorize[nelts_#{st.id}](#{n_e}, _bgemm_#{st.id})
      """
      |> String.trim_trailing()
    end
  end

  @doc false
  def emit_general_dot(st, all_nodes) do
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

    lhs_base_terms =
      Enum.with_index(st.b1, fn ax, out_ax ->
        term_for_coord("_o", out_ax, out_dims, out_strides, Enum.at(strides1, ax))
      end) ++
        Enum.with_index(free1, fn ax, idx ->
          term_for_coord("_o", nb + idx, out_dims, out_strides, Enum.at(strides1, ax))
        end)

    rhs_base_terms =
      Enum.with_index(st.b2, fn ax, out_ax ->
        term_for_coord("_o", out_ax, out_dims, out_strides, Enum.at(strides2, ax))
      end) ++
        Enum.with_index(free2, fn ax, idx ->
          term_for_coord("_o", nb + nf1 + idx, out_dims, out_strides, Enum.at(strides2, ax))
        end)

    lhs_k_terms =
      Enum.with_index(st.c1, fn ax, k_pos ->
        term_for_coord("_k", k_pos, c_dims, c_strides, Enum.at(strides1, ax))
      end)

    rhs_k_terms =
      Enum.with_index(st.c2, fn ax, k_pos ->
        term_for_coord("_k", k_pos, c_dims, c_strides, Enum.at(strides2, ax))
      end)

    join_terms = fn
      [] -> "0"
      list -> Enum.join(list, " + ")
    end

    acc_type =
      if st.type in [{:f, 16}, {:bf, 16}], do: {:f, 32}, else: Types.compute_type(st.type)

    zero = Types.format_literal(0, acc_type)

    lhs_val =
      Types.cast_expr(
        "b_#{st.lhs}[unsafe_offset=_l_base + #{join_terms.(lhs_k_terms)}]",
        st.lhs_type,
        acc_type
      )

    rhs_val =
      Types.cast_expr(
        "b_#{st.rhs}[unsafe_offset=_r_base + #{join_terms.(rhs_k_terms)}]",
        st.rhs_type,
        acc_type
      )

    out_val =
      if st.type in [{:f, 16}, {:bf, 16}] do
        Types.cast_expr("_acc", acc_type, st.type)
      else
        Types.from_compute("_acc", st.type)
      end

    size_e = BufferPlan.to_mojo_int(st.size)
    c_size_e = BufferPlan.to_mojo_int(c_size)

    static_small? =
      SymDim.static_int?(st.size) and SymDim.static_int?(c_size) and
        (st.size < 8 or st.size * max(1, c_size) < 16_384)

    if static_small? do
      """
          # stage #{st.id}: General dot contraction
          for _o in range(#{size_e}):
              var _l_base = #{join_terms.(lhs_base_terms)}
              var _r_base = #{join_terms.(rhs_base_terms)}
              var _acc = #{zero}
              for _k in range(#{c_size_e}):
                  _acc = _acc + #{lhs_val} * #{rhs_val}
              b_#{st.out_node}[unsafe_offset=_o] = #{out_val}
      """
      |> String.trim_trailing()
    else
      par_body =
        """
        for _o in range(_rs, _re):
            var _l_base = #{join_terms.(lhs_base_terms)}
            var _r_base = #{join_terms.(rhs_base_terms)}
            var _acc = #{zero}
            for _k in range(_gk_#{st.id}):
                _acc = _acc + #{lhs_val} * #{rhs_val}
            b_#{st.out_node}[unsafe_offset=_o] = #{out_val}
        """
        |> String.trim_trailing()

      par_block =
        emit_inline_par_dispatch(
          "gdot_#{st.id}",
          all_nodes,
          [{"_gk_#{st.id}", :int}],
          par_body,
          "_go_#{st.id}",
          "max(1, _go_#{st.id} // (_nw_gdot_#{st.id} * 4))",
          "min(_dfm_nw, max(1, _go_#{st.id} // 4))",
          "_go_#{st.id} >= 8 and _go_#{st.id} * max(1, _gk_#{st.id}) >= 16384",
          "        "
        )

      """
          # stage #{st.id}: Parallel general dot contraction
          var _go_#{st.id} = #{size_e}
          var _gk_#{st.id} = #{c_size_e}
          if _go_#{st.id} > 0:
      #{par_block}
      """
      |> String.trim_trailing()
    end
  end
end
