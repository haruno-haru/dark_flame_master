defmodule DarkFlameMaster.Codegen.GPU.Conv do
  @moduledoc false

  alias DarkFlameMaster.{BufferPlan, SymDim, Types}
  alias DarkFlameMaster.Codegen.Ops

  import DarkFlameMaster.Codegen.GPU.Common

  import DarkFlameMaster.Codegen.GPU.LibCore,
    only: [arch_is_apple_expr: 0, arch_is_nvidia_expr: 0]

  @block_1d 256

  @doc false
  def collect_stage_conv_intervals({:conv, st}, idx, apple_fb?, allow_tf32?) do
    case conv_strategy(st, apple_fb?, allow_tf32?) do
      {:pointwise_1x1, info} ->
        bw = Types.byte_width(st.type)

        if info.in_nchw? and info.out_nchw? and SymDim.static_int?(info.n_out) and
             info.n_out <= 64 do
          if info.ker_co_ci? do
            []
          else
            k_sz = Types.shape_size(st.kernel_shape)
            k_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(k_sz), bw), 256)
            [{{:conv, st.id, :k}, idx, idx, k_bytes}]
          end
        else
          x_sz = Types.shape_size(st.input_shape)
          y_sz = st.size
          x_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(x_sz), bw), 256)
          y_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(y_sz), bw), 256)

          [
            if(info.in_nchw?, do: {{:conv, st.id, :x}, idx, idx, x_bytes}),
            if(info.out_nchw?, do: {{:conv, st.id, :y}, idx, idx, y_bytes})
          ]
          |> Enum.reject(&is_nil/1)
        end

      {:conv_dw_gemm, info} ->
        bw = Types.byte_width(st.type)
        x_sz = Types.shape_size(st.input_shape)
        k_sz = Types.shape_size(st.kernel_shape)
        y_sz = st.size
        x_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(x_sz), bw), 256)
        k_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(k_sz), bw), 256)
        y_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(y_sz), bw), 256)

        col_entry =
          if info.needs_col? do
            col_n = if info.col_batched?, do: info.n_batch, else: 1

            col_elems =
              SymDim.mul(SymDim.mul(col_n, info.c_in_total * info.r * info.s), info.p_hw)

            col_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(col_elems), bw), 256)
            {{:conv, st.id, :col}, idx, idx, col_bytes}
          end

        part_entry =
          if info.needs_part? do
            part_n = if info.col_batched?, do: info.n_batch, else: 1
            part_elems = SymDim.mul(part_n, info.c_out_total * info.k_col)
            part_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(part_elems), bw), 256)
            {{:conv, st.id, :part}, idx, idx, part_bytes}
          end

        acc_entry =
          if info.needs_acc? do
            acc_elems = info.c_out_total * info.k_col
            acc_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(acc_elems), 4), 256)
            {{:conv, st.id, :acc}, idx, idx, acc_bytes}
          end

        [
          if(info.nhwc?, do: {{:conv, st.id, :x}, idx, idx, x_bytes}),
          if(info.nhwc?, do: {{:conv, st.id, :k}, idx, idx, k_bytes}),
          if(info.nhwc?, do: {{:conv, st.id, :y}, idx, idx, y_bytes}),
          col_entry,
          part_entry,
          acc_entry
        ]
        |> Enum.reject(&is_nil/1)

      {:conv_dx_col2im, info} ->
        bw = Types.byte_width(st.type)
        x_sz = Types.shape_size(st.input_shape)
        k_sz = Types.shape_size(st.kernel_shape)
        y_sz = st.size
        x_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(x_sz), bw), 256)
        k_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(k_sz), bw), 256)
        y_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(y_sz), bw), 256)

        col_n = if info.col_batched?, do: info.n_out, else: 1
        col_elems = SymDim.mul(SymDim.mul(col_n, info.c_out * info.r * info.s), info.in_hw)
        col_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(col_elems), bw), 256)

        [
          if(info.needs_x_scratch?, do: {{:conv, st.id, :x}, idx, idx, x_bytes}),
          if(info.needs_k_scratch?, do: {{:conv, st.id, :k}, idx, idx, k_bytes}),
          if(info.needs_y_scratch?, do: {{:conv, st.id, :y}, idx, idx, y_bytes}),
          {{:conv, st.id, :col}, idx, idx, col_bytes}
        ]
        |> Enum.reject(&is_nil/1)

      {:grouped_im2col_gemm, info} ->
        bw = Types.byte_width(st.type)
        x_sz = Types.shape_size(st.input_shape)
        k_sz = Types.shape_size(st.kernel_shape)
        y_sz = st.size
        x_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(x_sz), bw), 256)
        k_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(k_sz), bw), 256)
        y_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(y_sz), bw), 256)

        col_n = if info.col_batched?, do: info.n_out, else: 1
        col_elems = SymDim.mul(SymDim.mul(col_n, info.c_in * info.r * info.s), info.out_hw)
        col_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(col_elems), bw), 256)

        yg_entry =
          if info.needs_yg? do
            yg_elems = SymDim.mul(SymDim.mul(col_n, info.c_out), info.out_hw)
            yg_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(yg_elems), bw), 256)
            {{:conv, st.id, :yg}, idx, idx, yg_bytes}
          end

        [
          if(info.in_nhwc?, do: {{:conv, st.id, :x}, idx, idx, x_bytes}),
          if(info.needs_k_scratch?, do: {{:conv, st.id, :k}, idx, idx, k_bytes}),
          if(info.out_nhwc?, do: {{:conv, st.id, :y}, idx, idx, y_bytes}),
          {{:conv, st.id, :col}, idx, idx, col_bytes},
          yg_entry
        ]
        |> Enum.reject(&is_nil/1)

      {kind, info} when kind in [:implicit_gemm, :apple_fb_im2col] ->
        bw = Types.byte_width(st.type)
        x_sz = Types.shape_size(st.input_shape)
        k_sz = Types.shape_size(st.kernel_shape)
        y_sz = st.size
        x_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(x_sz), bw), 256)
        k_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(k_sz), bw), 256)
        y_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(y_sz), bw), 256)

        col_elems =
          if info.col_batched? do
            SymDim.mul(SymDim.mul(info.n_out, info.out_hw), info.k_dim)
          else
            SymDim.mul(info.out_hw, info.k_dim)
          end

        col_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(col_elems), bw), 256)
        col_entry = {{:conv, st.id, :col}, idx, idx, col_bytes}

        [
          if(info.in_nchw?, do: {{:conv, st.id, :x}, idx, idx, x_bytes}),
          if(info.needs_k_scratch?, do: {{:conv, st.id, :k}, idx, idx, k_bytes}),
          if(info.out_nchw?, do: {{:conv, st.id, :y}, idx, idx, y_bytes}),
          col_entry
        ]
        |> Enum.reject(&is_nil/1)

      _ ->
        []
    end
  end

  def collect_stage_conv_intervals(_stage, _idx, _apple_fb?, _allow_tf32?), do: []

  defp emit_gpu_conv_matmul_call(
         mm_id,
         type,
         a_buf,
         b_buf,
         c_buf,
         m_dim,
         n_dim,
         k_dim,
         transpose_b?,
         apple_fb?,
         allow_tf32?,
         ind
       ) do
    dt = Types.mojo_dtype(type)
    sc = Types.mojo_scalar(type)
    strict_f32? = not allow_tf32? and type == {:f, 32}

    cond do
      strict_f32? ->
        emit_strict_f32_matmul_call(
          mm_id,
          a_buf,
          b_buf,
          c_buf,
          m_dim,
          n_dim,
          k_dim,
          transpose_b?,
          apple_fb?,
          ind
        )

      apple_fb? ->
        emit_apple_fallback_matmul_call(
          mm_id,
          dt,
          sc,
          a_buf,
          b_buf,
          c_buf,
          m_dim,
          n_dim,
          k_dim,
          transpose_b?,
          ind
        )

      true ->
        m_e = BufferPlan.to_mojo_int(m_dim)
        n_e = BufferPlan.to_mojo_int(n_dim)
        k_e = BufferPlan.to_mojo_int(k_dim)
        tb_str = if transpose_b?, do: "True", else: "False"
        b_dims = if transpose_b?, do: [n_dim, k_dim], else: [k_dim, n_dim]

        hw_mm =
          if transpose_b?,
            do: "matmul[transpose_b=True](_tc_#{mm_id}, _ta_#{mm_id}, _tb_#{mm_id}, ctx[])",
            else: "matmul(_tc_#{mm_id}, _ta_#{mm_id}, _tb_#{mm_id}, ctx[])"

        hw_block =
          """
          #{ind}if ctx[].api() == "hip":
          #{ind}    ctx[].synchronize()
          #{ind}var _ta_#{mm_id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(#{a_buf}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major([m_dim, k_dim])})
          #{ind}var _tb_#{mm_id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(#{b_buf}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major(b_dims)})
          #{ind}var _tc_#{mm_id} = TileTensor(#{c_buf}, #{BufferPlan.to_mojo_row_major([m_dim, n_dim])})
          #{ind}#{hw_mm}
          """
          |> String.trim_trailing()

        cond do
          type == {:bf, 16} ->
            # Workaround for Mojo 1.3.0 CUDA bf16 linalg.matmul bugs (#7965, #7165, #6883)
            # and AMD gfx942 bf16 gemv_split_k LLVM fdot2 ISel crash / gfx1201 bf16 corruption:
            # https://github.com/modular/modular/issues/7965
            # https://github.com/modular/modular/issues/7165
            # https://github.com/modular/modular/issues/6883
            """
            #{ind}comptime if #{arch_is_gfx10_expr()}:
            #{ind}    ctx[].enqueue_function[_dfm_apple_gemm_fb[#{dt}, #{tb_str}]](#{a_buf}, #{b_buf}, #{c_buf}, Int64(#{m_e}), Int64(#{n_e}), Int64(#{k_e}), grid_dim=((#{m_e}) * (#{n_e}) + 255) // 256, block_dim=256)
            #{ind}elif #{arch_is_nvidia_expr()} or #{arch_is_amd_expr()}:
            #{ind}    if ctx[].api() == "hip":
            #{ind}        ctx[].synchronize()
            #{ind}    var _ta_#{mm_id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(#{a_buf}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major([m_dim, k_dim])})
            #{ind}    var _tb_#{mm_id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(#{b_buf}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major(b_dims)})
            #{ind}    var _tc_#{mm_id} = TileTensor(Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(#{c_buf}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major([m_dim, n_dim])})
            #{ind}    vendor_blas.matmul(ctx[], _tc_#{mm_id}, _ta_#{mm_id}, _tb_#{mm_id}, c_row_major=True, transpose_b=#{tb_str})
            #{ind}else:
            #{String.replace(hw_block, "\n", "\n    ") |> then(&("    " <> &1))}
            """
            |> String.trim_trailing()

          type == {:f, 16} ->
            """
            #{ind}comptime if #{arch_is_gfx10_expr()}:
            #{ind}    ctx[].enqueue_function[_dfm_apple_gemm_fb[#{dt}, #{tb_str}]](#{a_buf}, #{b_buf}, #{c_buf}, Int64(#{m_e}), Int64(#{n_e}), Int64(#{k_e}), grid_dim=((#{m_e}) * (#{n_e}) + 255) // 256, block_dim=256)
            #{ind}else:
            #{String.replace(hw_block, "\n", "\n    ") |> then(&("    " <> &1))}
            """
            |> String.trim_trailing()

          type == {:f, 32} ->
            # Workaround for AMD RDNA4 stock f32 matmul 10-20x slowdown vs rocBLAS:
            # https://github.com/modular/modular/issues/7331
            """
            #{ind}comptime if #{arch_is_amd_expr()}:
            #{ind}    ctx[].synchronize()
            #{ind}    var _ta_#{mm_id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(#{a_buf}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major([m_dim, k_dim])})
            #{ind}    var _tb_#{mm_id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(#{b_buf}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major(b_dims)})
            #{ind}    var _tc_#{mm_id} = TileTensor(Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(#{c_buf}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major([m_dim, n_dim])})
            #{ind}    vendor_blas.matmul(ctx[], _tc_#{mm_id}, _ta_#{mm_id}, _tb_#{mm_id}, c_row_major=True, transpose_b=#{tb_str})
            #{ind}else:
            #{String.replace(hw_block, "\n", "\n    ") |> then(&("    " <> &1))}
            """
            |> String.trim_trailing()

          true ->
            hw_block
        end
    end
  end

  defp emit_gpu_conv_bmm_call(
         mm_id,
         type,
         a_buf,
         b_buf,
         c_buf,
         batch_dim,
         m_dim,
         n_dim,
         k_dim,
         transpose_b?,
         apple_fb?,
         allow_tf32?,
         ind
       ) do
    dt = Types.mojo_dtype(type)
    sc = Types.mojo_scalar(type)
    bw = Types.byte_width(type)
    strict_f32? = not allow_tf32? and type == {:f, 32}

    mk = SymDim.mul(m_dim, k_dim)
    kn = SymDim.mul(k_dim, n_dim)
    mn = SymDim.mul(m_dim, n_dim)
    mk_cnt = BufferPlan.to_mojo_int(SymDim.max_one(mk))
    kn_cnt = BufferPlan.to_mojo_int(SymDim.max_one(kn))
    mn_cnt = BufferPlan.to_mojo_int(SymDim.max_one(mn))
    mk_bytes = BufferPlan.to_mojo_int(SymDim.mul(mk, bw))
    kn_bytes = BufferPlan.to_mojo_int(SymDim.mul(kn, bw))
    mn_bytes = BufferPlan.to_mojo_int(SymDim.mul(mn, bw))
    b_e = BufferPlan.to_mojo_int(batch_dim)

    emit_loop = fn inner_ind ->
      mm =
        emit_gpu_conv_matmul_call(
          "#{mm_id}_s",
          type,
          "_bva_#{mm_id}",
          "_bvb_#{mm_id}",
          "_bvc_#{mm_id}",
          m_dim,
          n_dim,
          k_dim,
          transpose_b?,
          apple_fb?,
          allow_tf32?,
          inner_ind <> "    "
        )

      """
      #{inner_ind}var _ba_#{mm_id} = Int(#{a_buf}.unsafe_ptr())
      #{inner_ind}var _bb_#{mm_id} = Int(#{b_buf}.unsafe_ptr())
      #{inner_ind}var _bc_#{mm_id} = Int(#{c_buf}.unsafe_ptr())
      #{inner_ind}for _bi_#{mm_id} in range(#{b_e}):
      #{inner_ind}    var _bva_#{mm_id} = DeviceBuffer[#{dt}](ctx[], Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_ba_#{mm_id} + _bi_#{mm_id} * #{mk_bytes}), #{mk_cnt}, owning=False)
      #{inner_ind}    var _bvb_#{mm_id} = DeviceBuffer[#{dt}](ctx[], Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_bb_#{mm_id} + _bi_#{mm_id} * #{kn_bytes}), #{kn_cnt}, owning=False)
      #{inner_ind}    var _bvc_#{mm_id} = DeviceBuffer[#{dt}](ctx[], Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_bc_#{mm_id} + _bi_#{mm_id} * #{mn_bytes}), #{mn_cnt}, owning=False)
      #{mm}
      """
      |> String.trim_trailing()
    end

    use_loop? =
      strict_f32? or apple_fb? or
        SymDim.static_eq?(batch_dim, 1) or
        (type != {:bf, 16} and SymDim.static_int?(batch_dim) and batch_dim <= 64 and
           (not SymDim.static_int?(mn) or SymDim.static_gte?(mn, 16_384)))

    cond do
      SymDim.static_eq?(batch_dim, 1) ->
        emit_gpu_conv_matmul_call(
          mm_id,
          type,
          a_buf,
          b_buf,
          c_buf,
          m_dim,
          n_dim,
          k_dim,
          transpose_b?,
          apple_fb?,
          allow_tf32?,
          ind
        )

      use_loop? ->
        emit_loop.(ind)

      true ->
        b_dims_3d =
          if transpose_b?, do: [batch_dim, n_dim, k_dim], else: [batch_dim, k_dim, n_dim]

        bmm_call =
          if transpose_b?,
            do:
              "batched_matmul[transpose_b=True](_btc_#{mm_id}, _bta_#{mm_id}, _btb_#{mm_id}, context=ctx[])",
            else: "batched_matmul(_btc_#{mm_id}, _bta_#{mm_id}, _btb_#{mm_id}, context=ctx[])"

        hw_bmm =
          """
          #{ind}if ctx[].api() == "hip":
          #{ind}    ctx[].synchronize()
          #{ind}var _bta_#{mm_id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(#{a_buf}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major([batch_dim, m_dim, k_dim])})
          #{ind}var _btb_#{mm_id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(#{b_buf}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major(b_dims_3d)})
          #{ind}var _btc_#{mm_id} = TileTensor(#{c_buf}, #{BufferPlan.to_mojo_row_major([batch_dim, m_dim, n_dim])})
          #{ind}#{bmm_call}
          """
          |> String.trim_trailing()

        cond do
          type == {:bf, 16} ->
            m_e = BufferPlan.to_mojo_int(m_dim)
            n_e = BufferPlan.to_mojo_int(n_dim)
            k_e = BufferPlan.to_mojo_int(k_dim)
            tb_str = if transpose_b?, do: "True", else: "False"

            # Route NVIDIA & AMD non-gfx10 bf16 conv BMM through vendor_blas.matmul loop:
            # https://github.com/modular/modular/issues/7965, #7165, #6883
            """
            #{ind}comptime if #{arch_is_gfx10_expr()}:
            #{ind}    var _ba_#{mm_id} = Int(#{a_buf}.unsafe_ptr())
            #{ind}    var _bb_#{mm_id} = Int(#{b_buf}.unsafe_ptr())
            #{ind}    var _bc_#{mm_id} = Int(#{c_buf}.unsafe_ptr())
            #{ind}    for _bi_#{mm_id} in range(#{b_e}):
            #{ind}        var _bva_#{mm_id} = DeviceBuffer[#{dt}](ctx[], Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_ba_#{mm_id} + _bi_#{mm_id} * #{mk_bytes}), #{mk_cnt}, owning=False)
            #{ind}        var _bvb_#{mm_id} = DeviceBuffer[#{dt}](ctx[], Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_bb_#{mm_id} + _bi_#{mm_id} * #{kn_bytes}), #{kn_cnt}, owning=False)
            #{ind}        var _bvc_#{mm_id} = DeviceBuffer[#{dt}](ctx[], Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_bc_#{mm_id} + _bi_#{mm_id} * #{mn_bytes}), #{mn_cnt}, owning=False)
            #{ind}        ctx[].enqueue_function[_dfm_apple_gemm_fb[#{dt}, #{tb_str}]](_bva_#{mm_id}, _bvb_#{mm_id}, _bvc_#{mm_id}, Int64(#{m_e}), Int64(#{n_e}), Int64(#{k_e}), grid_dim=((#{m_e}) * (#{n_e}) + 255) // 256, block_dim=256)
            #{ind}elif #{arch_is_nvidia_expr()} or #{arch_is_amd_expr()}:
            #{emit_loop.(ind <> "    ")}
            #{ind}else:
            #{String.replace(hw_bmm, "\n", "\n    ") |> then(&("    " <> &1))}
            """
            |> String.trim_trailing()

          type == {:f, 16} ->
            m_e = BufferPlan.to_mojo_int(m_dim)
            n_e = BufferPlan.to_mojo_int(n_dim)
            k_e = BufferPlan.to_mojo_int(k_dim)
            tb_str = if transpose_b?, do: "True", else: "False"

            """
            #{ind}comptime if #{arch_is_gfx10_expr()}:
            #{ind}    var _ba_#{mm_id} = Int(#{a_buf}.unsafe_ptr())
            #{ind}    var _bb_#{mm_id} = Int(#{b_buf}.unsafe_ptr())
            #{ind}    var _bc_#{mm_id} = Int(#{c_buf}.unsafe_ptr())
            #{ind}    for _bi_#{mm_id} in range(#{b_e}):
            #{ind}        var _bva_#{mm_id} = DeviceBuffer[#{dt}](ctx[], Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_ba_#{mm_id} + _bi_#{mm_id} * #{mk_bytes}), #{mk_cnt}, owning=False)
            #{ind}        var _bvb_#{mm_id} = DeviceBuffer[#{dt}](ctx[], Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_bb_#{mm_id} + _bi_#{mm_id} * #{kn_bytes}), #{kn_cnt}, owning=False)
            #{ind}        var _bvc_#{mm_id} = DeviceBuffer[#{dt}](ctx[], Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_bc_#{mm_id} + _bi_#{mm_id} * #{mn_bytes}), #{mn_cnt}, owning=False)
            #{ind}        ctx[].enqueue_function[_dfm_apple_gemm_fb[#{dt}, #{tb_str}]](_bva_#{mm_id}, _bvb_#{mm_id}, _bvc_#{mm_id}, Int64(#{m_e}), Int64(#{n_e}), Int64(#{k_e}), grid_dim=((#{m_e}) * (#{n_e}) + 255) // 256, block_dim=256)
            #{ind}else:
            #{String.replace(hw_bmm, "\n", "\n    ") |> then(&("    " <> &1))}
            """
            |> String.trim_trailing()

          type == {:f, 32} ->
            # Route AMD f32 conv BMM through rocBLAS vendor_blas.matmul loop:
            # https://github.com/modular/modular/issues/7331
            """
            #{ind}comptime if #{arch_is_amd_expr()}:
            #{emit_loop.(ind <> "    ")}
            #{ind}else:
            #{String.replace(hw_bmm, "\n", "\n    ") |> then(&("    " <> &1))}
            """
            |> String.trim_trailing()

          true ->
            hw_bmm
        end
    end
  end

  defp emit_ker_to_ohwi_prep(st_id, type, src_buf, dst_buf, ker_layout, co, ci, r, s, ind) do
    dt = Types.mojo_dtype(type)
    rs = r * s
    k_dim = rs * ci
    total = co * ci * rs
    grid = div(total + 255, 256)

    case ker_layout do
      :ohwi ->
        ""

      :oihw ->
        emit_tiled_transpose_launch(type, src_buf, dst_buf, co, ci, rs, ind)

      :iohw ->
        emit_tiled_transpose_launch(type, src_buf, dst_buf, 1, ci, co * rs, ind)

      :hwio ->
        emit_tiled_transpose_launch(type, src_buf, dst_buf, 1, k_dim, co, ind)

      :hwoi ->
        "#{ind}ctx[].enqueue_function[_dfm_gpu_ker_permute[#{dt}]](#{src_buf}, #{dst_buf}, Int32(#{co}), Int32(#{ci}), Int32(#{r}), Int32(#{s}), Int32(0), grid_dim=#{min(grid, 65_535)}, block_dim=256)"

      :ihwo ->
        "#{ind}ctx[].enqueue_function[_dfm_gpu_ker_permute[#{dt}]](#{src_buf}, #{dst_buf}, Int32(#{co}), Int32(#{ci}), Int32(#{r}), Int32(#{s}), Int32(1), grid_dim=#{min(grid, 65_535)}, block_dim=256)"
    end
    |> then(fn s_out ->
      _ = st_id
      s_out
    end)
  end

  defp emit_ker_to_oihw_prep(type, src_buf, dst_buf, ker_layout, co, ci, r, s, ind) do
    dt = Types.mojo_dtype(type)
    rs = r * s
    total = co * ci * rs
    grid = min(div(total + 255, 256), 65_535)

    case ker_layout do
      :oihw ->
        ""

      :ohwi ->
        emit_tiled_transpose_launch(type, src_buf, dst_buf, co, rs, ci, ind)

      :iohw ->
        "#{ind}ctx[].enqueue_function[_dfm_gpu_ker_permute[#{dt}]](#{src_buf}, #{dst_buf}, Int32(#{co}), Int32(#{ci}), Int32(#{r}), Int32(#{s}), Int32(2), grid_dim=#{grid}, block_dim=256)"

      :hwio ->
        "#{ind}ctx[].enqueue_function[_dfm_gpu_ker_permute[#{dt}]](#{src_buf}, #{dst_buf}, Int32(#{co}), Int32(#{ci}), Int32(#{r}), Int32(#{s}), Int32(3), grid_dim=#{grid}, block_dim=256)"

      :hwoi ->
        "#{ind}ctx[].enqueue_function[_dfm_gpu_ker_permute[#{dt}]](#{src_buf}, #{dst_buf}, Int32(#{co}), Int32(#{ci}), Int32(#{r}), Int32(#{s}), Int32(4), grid_dim=#{grid}, block_dim=256)"

      :ihwo ->
        "#{ind}ctx[].enqueue_function[_dfm_gpu_ker_permute[#{dt}]](#{src_buf}, #{dst_buf}, Int32(#{co}), Int32(#{ci}), Int32(#{r}), Int32(#{s}), Int32(5), grid_dim=#{grid}, block_dim=256)"
    end
  end

  defp conv_strategy(st, apple_fb?, allow_tf32?) do
    in_dims = Tuple.to_list(st.input_shape)
    ker_dims = Tuple.to_list(st.kernel_shape)
    out_dims = Tuple.to_list(st.out_shape)
    rank = length(out_dims)
    spatial = rank - 2

    [_in_n_ax, in_c_ax | in_sp_axes] = st.input_permutation
    [ker_o_ax, ker_i_ax | ker_sp_axes] = st.kernel_permutation
    [out_n_ax, _out_c_ax | out_sp_axes] = st.output_permutation

    n_out = Enum.at(out_dims, out_n_ax)
    c_in_total = Enum.at(in_dims, in_c_ax)
    c_out = Enum.at(ker_dims, ker_o_ax)
    c_in_g = Enum.at(ker_dims, ker_i_ax)
    in_sp_dims = Enum.map(in_sp_axes, &Enum.at(in_dims, &1))
    ker_sp_dims = Enum.map(ker_sp_axes, &Enum.at(ker_dims, &1))
    out_sp_dims = Enum.map(out_sp_axes, &Enum.at(out_dims, &1))

    fg = st.feature_group_size
    bg = st.batch_group_size

    nchw_perm = Enum.to_list(0..(rank - 1)//1)
    nhwc_perm = [0, rank - 1 | Enum.to_list(1..(rank - 2)//1)]
    iohw_perm = [1, 0 | Enum.to_list(2..(rank - 1)//1)]
    hwio_perm = [rank - 1, rank - 2 | Enum.to_list(0..(rank - 3)//1)]
    hwoi_perm = [rank - 2, rank - 1 | Enum.to_list(0..(rank - 3)//1)]
    ihwo_perm = [rank - 1, 0 | Enum.to_list(1..(rank - 2)//1)]

    in_nchw? = st.input_permutation == nchw_perm
    in_nhwc? = st.input_permutation == nhwc_perm
    in_iohw? = st.input_permutation == iohw_perm
    in_ihwo? = st.input_permutation == ihwo_perm

    out_nchw? = st.output_permutation == nchw_perm
    out_nhwc? = st.output_permutation == nhwc_perm
    out_iohw? = st.output_permutation == iohw_perm
    out_hwoi? = st.output_permutation == hwoi_perm
    out_ihwo? = st.output_permutation == ihwo_perm

    ker_oihw? = st.kernel_permutation == nchw_perm
    ker_ohwi? = st.kernel_permutation == nhwc_perm
    ker_iohw? = st.kernel_permutation == iohw_perm
    ker_hwio? = st.kernel_permutation == hwio_perm
    ker_hwoi? = st.kernel_permutation == hwoi_perm
    ker_ihwo? = st.kernel_permutation == ihwo_perm

    ker_layout =
      cond do
        ker_ohwi? -> :ohwi
        ker_oihw? -> :oihw
        ker_iohw? -> :iohw
        ker_hwio? -> :hwio
        ker_hwoi? -> :hwoi
        ker_ihwo? -> :ihwo
        true -> nil
      end

    fast_float? =
      st.type in [{:f, 32}, {:f, 16}, {:bf, 16}] and
        st.input_type == st.type and st.kernel_type == st.type and
        not SymDim.static_eq?(st.size, 0)

    ker_sp_prod = Enum.reduce(ker_sp_dims, 1, &SymDim.mul(&2, &1))
    total_macs = SymDim.mul(st.size, SymDim.mul(c_in_g, ker_sp_prod))

    # Keep tiny f32 convolutions on the exact single-kernel IEEE Float32 path
    tiny_f32_conv? =
      st.type == {:f, 32} and SymDim.static_int?(total_macs) and total_macs < 65_536

    pointwise_1x1? =
      fast_float? and not tiny_f32_conv? and spatial in [1, 2, 3] and fg == 1 and bg == 1 and
        not SymDim.static_eq?(c_in_total, 0) and
        Enum.all?(ker_sp_dims, &SymDim.static_eq?(&1, 1)) and
        Enum.all?(st.strides, &(&1 == 1)) and
        Enum.all?(st.padding, &(&1 == {0, 0})) and
        Enum.all?(st.kernel_dilation, &(&1 == 1)) and
        Enum.all?(st.input_dilation, &(&1 == 1)) and
        (in_nchw? or in_nhwc?) and (out_nchw? or out_nhwc?)

    depthwise_2d? =
      fast_float? and spatial == 2 and fg > 1 and bg == 1 and
        SymDim.static_eq?(c_in_g, 1) and SymDim.static_eq?(c_out, fg) and
        SymDim.static_eq?(c_in_total, fg) and
        ((in_nchw? and out_nchw?) or (in_nhwc? and out_nhwc?)) and
        ker_layout != nil and
        Enum.all?(ker_sp_dims, &(SymDim.static_int?(&1) and &1 > 0))

    depthwise_dw_2d? =
      fast_float? and spatial == 2 and fg == 1 and bg > 1 and
        SymDim.static_eq?(n_out, 1) and SymDim.static_eq?(c_out, bg) and
        st.input_dilation == [1, 1] and
        ((in_iohw? and ker_iohw? and out_iohw?) or
           (in_ihwo? and ker_ihwo? and (out_hwoi? or out_ihwo?)))

    conv_dw_gemm? =
      fast_float? and not tiny_f32_conv? and spatial == 2 and fg == 1 and bg >= 1 and
        not depthwise_dw_2d? and
        st.input_dilation == [1, 1] and
        SymDim.static_int?(n_out) and n_out > 0 and
        SymDim.static_int?(c_out) and c_out > 0 and rem(c_out, bg) == 0 and
        Enum.all?(out_sp_dims, &(SymDim.static_int?(&1) and &1 > 0)) and
        ((in_iohw? and ker_iohw? and out_iohw?) or
           (in_ihwo? and ker_ihwo? and (out_hwoi? or out_ihwo?)))

    conv_dx_col2im? =
      fast_float? and not tiny_f32_conv? and spatial == 2 and fg >= 1 and bg == 1 and
        not depthwise_2d? and
        st.strides == [1, 1] and
        st.input_dilation != [1, 1] and
        SymDim.static_int?(c_in_total) and c_in_total > 0 and
        SymDim.static_int?(c_out) and c_out > 0 and
        SymDim.static_int?(c_in_g) and c_in_g > 0 and
        rem(c_out, fg) == 0 and
        Enum.all?(ker_sp_dims, &(SymDim.static_int?(&1) and &1 > 0)) and
        ((in_nchw? and out_nchw?) or (in_nhwc? and out_nhwc?)) and
        ker_layout != nil

    grouped_im2col_gemm? =
      fast_float? and not tiny_f32_conv? and spatial == 2 and fg > 1 and bg == 1 and
        not depthwise_2d? and
        st.input_dilation == [1, 1] and
        SymDim.static_int?(c_in_total) and c_in_total > 0 and
        SymDim.static_int?(c_out) and c_out > 0 and
        SymDim.static_int?(c_in_g) and c_in_g > 0 and
        rem(c_out, fg) == 0 and
        Enum.all?(ker_sp_dims, &(SymDim.static_int?(&1) and &1 > 0)) and
        (in_nchw? or in_nhwc?) and (out_nchw? or out_nhwc?) and
        ker_layout != nil

    implicit_ok? =
      fast_float? and not tiny_f32_conv? and (allow_tf32? or st.type != {:f, 32}) and
        spatial in [1, 2] and fg == 1 and bg == 1 and
        Enum.all?(st.input_dilation, &(&1 == 1)) and
        Enum.all?(ker_sp_dims, &(SymDim.static_int?(&1) and &1 > 0)) and
        SymDim.static_int?(c_in_total) and c_in_total > 0 and
        SymDim.static_int?(c_out) and c_out > 0 and
        (in_nchw? or in_nhwc?) and (out_nchw? or out_nhwc?) and
        ker_layout != nil

    cond do
      pointwise_1x1? ->
        sp_size = Enum.reduce(out_sp_dims, 1, &SymDim.mul(&2, &1))

        {:pointwise_1x1,
         %{
           n_out: n_out,
           c_in: c_in_total,
           c_out: c_out,
           sp_size: sp_size,
           in_nchw?: in_nchw?,
           out_nchw?: out_nchw?,
           ker_co_ci?: ker_o_ax < ker_i_ax
         }}

      depthwise_2d? ->
        [h_in, w_in] = in_sp_dims
        [r, s] = ker_sp_dims
        [oh, ow] = out_sp_dims
        [sh, sw] = st.strides
        [dh, dw] = st.kernel_dilation
        [id_h, id_w] = st.input_dilation
        [{ph, _}, {pw, _}] = st.padding
        tile_in_h = 7 * sh + (r - 1) * dh + 1
        tile_in_w = 31 * sw + (s - 1) * dw + 1

        use_smem_tile? =
          in_nchw? and id_h == 1 and id_w == 1 and r * s <= 64 and tile_in_h * tile_in_w <= 4096

        ker_rs_c? = ker_layout in [:hwio, :hwoi, :ihwo]

        {:depthwise_2d,
         %{
           n_out: n_out,
           c: c_out,
           h_in: h_in,
           w_in: w_in,
           r: r,
           s: s,
           oh: oh,
           ow: ow,
           sh: sh,
           sw: sw,
           dh: dh,
           dw: dw,
           id_h: id_h,
           id_w: id_w,
           ph: ph,
           pw: pw,
           in_nchw?: in_nchw?,
           ker_rs_c?: ker_rs_c?,
           use_smem_tile?: use_smem_tile?
         }}

      depthwise_dw_2d? ->
        [h_in, w_in] = in_sp_dims
        [h_g, w_g] = ker_sp_dims
        [r, s] = out_sp_dims
        [sh, sw] = st.strides
        [dh, dw] = st.kernel_dilation
        [{ph, _}, {pw, _}] = st.padding

        {:depthwise_dw_2d,
         %{
           n_batch: c_in_g,
           c: c_out,
           h_in: h_in,
           w_in: w_in,
           h_g: h_g,
           w_g: w_g,
           r: r,
           s: s,
           sh: sh,
           sw: sw,
           dh: dh,
           dw: dw,
           ph: ph,
           pw: pw,
           nhwc?: in_ihwo?,
           out_hwoi?: out_hwoi?
         }}

      conv_dw_gemm? ->
        [h_in, w_in] = in_sp_dims
        [h_g, w_g] = ker_sp_dims
        [r, s] = out_sp_dims
        [sh, sw] = st.strides
        [dh, dw] = st.kernel_dilation
        [{ph, _}, {pw, _}] = st.padding
        g_cnt = bg
        c_in_g_w = n_out
        c_in_tot = g_cnt * c_in_g_w
        c_out_g = div(c_out, g_cnt)
        p_hw = SymDim.mul(h_g, w_g)
        k_col = c_in_g_w * r * s
        n_batch = c_in_g

        is_1x1_direct? =
          r == 1 and s == 1 and dh == 1 and dw == 1 and ph == 0 and pw == 0 and
            h_in == h_g and w_in == w_g

        fits_col? =
          is_1x1_direct? or
            (SymDim.static_int?(n_batch) and SymDim.static_int?(p_hw) and
               n_batch * c_in_tot * r * s * p_hw <= 33_554_432)

        fits_part? =
          SymDim.static_int?(n_batch) and n_batch * c_out * k_col <= 16_777_216

        col_batched? = fits_col? and fits_part?
        single_batch? = SymDim.static_eq?(n_batch, 1)
        needs_col? = not is_1x1_direct?
        needs_part? = not single_batch?
        needs_acc? = not single_batch? and not col_batched?

        {:conv_dw_gemm,
         %{
           n_batch: n_batch,
           g_cnt: g_cnt,
           c_in_g_w: c_in_g_w,
           c_in_total: c_in_tot,
           c_out_total: c_out,
           c_out_g: c_out_g,
           h_in: h_in,
           w_in: w_in,
           h_g: h_g,
           w_g: w_g,
           p_hw: p_hw,
           r: r,
           s: s,
           k_col: k_col,
           sh: sh,
           sw: sw,
           dh: dh,
           dw: dw,
           ph: ph,
           pw: pw,
           nhwc?: in_ihwo?,
           out_hwoi?: out_hwoi?,
           out_ihwo?: out_ihwo?,
           is_1x1_direct?: is_1x1_direct?,
           col_batched?: col_batched?,
           single_batch?: single_batch?,
           needs_col?: needs_col?,
           needs_part?: needs_part?,
           needs_acc?: needs_acc?
         }}

      conv_dx_col2im? ->
        [h_g, w_g] = in_sp_dims
        [r, s] = ker_sp_dims
        [oh, ow] = out_sp_dims
        [dh, dw] = st.kernel_dilation
        [id_h, id_w] = st.input_dilation
        [{ph, _}, {pw, _}] = st.padding
        in_hw = SymDim.mul(h_g, w_g)
        c_out_g = div(c_out, fg)
        nhwc_direct? = in_nhwc? and out_nhwc? and fg == 1

        col_batched? =
          SymDim.static_int?(n_out) and SymDim.static_int?(in_hw) and
            n_out * c_out * r * s * in_hw <= 33_554_432

        {:conv_dx_col2im,
         %{
           n_out: n_out,
           fg: fg,
           c_in: c_in_total,
           c_in_g: c_in_g,
           c_out: c_out,
           c_out_g: c_out_g,
           h_g: h_g,
           w_g: w_g,
           in_hw: in_hw,
           r: r,
           s: s,
           oh: oh,
           ow: ow,
           dh: dh,
           dw: dw,
           id_h: id_h,
           id_w: id_w,
           ph: ph,
           pw: pw,
           nhwc_direct?: nhwc_direct?,
           in_nhwc?: in_nhwc?,
           out_nhwc?: out_nhwc?,
           needs_x_scratch?: in_nhwc? and not nhwc_direct?,
           needs_y_scratch?: out_nhwc? and not nhwc_direct?,
           ker_layout: ker_layout,
           needs_k_scratch?: ker_layout != :ohwi,
           col_batched?: col_batched?
         }}

      grouped_im2col_gemm? ->
        [h_in, w_in] = in_sp_dims
        [r, s] = ker_sp_dims
        [oh, ow] = out_sp_dims
        [sh, sw] = st.strides
        [dh, dw] = st.kernel_dilation
        [{ph, _}, {pw, _}] = st.padding
        in_hw = SymDim.mul(h_in, w_in)
        out_hw = SymDim.mul(oh, ow)
        c_out_g = div(c_out, fg)
        k_dim_g = c_in_g * r * s

        col_batched? =
          SymDim.static_int?(n_out) and SymDim.static_int?(out_hw) and
            n_out * c_in_total * r * s * out_hw <= 33_554_432

        single_batch? = SymDim.static_eq?(n_out, 1)
        needs_yg? = col_batched? and not single_batch?

        {:grouped_im2col_gemm,
         %{
           n_out: n_out,
           fg: fg,
           c_in: c_in_total,
           c_in_g: c_in_g,
           c_out: c_out,
           c_out_g: c_out_g,
           h_in: h_in,
           w_in: w_in,
           in_hw: in_hw,
           r: r,
           s: s,
           oh: oh,
           ow: ow,
           out_hw: out_hw,
           k_dim_g: k_dim_g,
           sh: sh,
           sw: sw,
           dh: dh,
           dw: dw,
           ph: ph,
           pw: pw,
           in_nhwc?: in_nhwc?,
           out_nhwc?: out_nhwc?,
           ker_layout: ker_layout,
           needs_k_scratch?: ker_layout != :oihw,
           col_batched?: col_batched?,
           single_batch?: single_batch?,
           needs_yg?: needs_yg?
         }}

      implicit_ok? ->
        {h_in, w_in, r, s, oh, ow, sh, sw, dh, dw, ph, pw} =
          if spatial == 1 do
            [w] = in_sp_dims
            [ks] = ker_sp_dims
            [o_w] = out_sp_dims
            [s_w] = st.strides
            [d_w] = st.kernel_dilation
            [{p_w, _}] = st.padding
            {1, w, 1, ks, 1, o_w, 1, s_w, 1, d_w, 0, p_w}
          else
            [h, w] = in_sp_dims
            [kr, ks] = ker_sp_dims
            [o_h, o_w] = out_sp_dims
            [s_h, s_w] = st.strides
            [d_h, d_w] = st.kernel_dilation
            [{p_h, _}, {p_w, _}] = st.padding
            {h, w, kr, ks, o_h, o_w, s_h, s_w, d_h, d_w, p_h, p_w}
          end

        in_hw = SymDim.mul(h_in, w_in)
        out_hw = SymDim.mul(oh, ow)
        k_dim = r * s * c_in_total

        col_batched? =
          SymDim.static_int?(n_out) and SymDim.static_int?(out_hw) and
            n_out * out_hw * k_dim <= 33_554_432

        can_apple_conv2d? =
          not apple_fb? and dh == 1 and dw == 1 and ph >= 0 and pw >= 0 and
            (allow_tf32? or st.type != {:f, 32})

        info = %{
          n_out: n_out,
          c_in: c_in_total,
          c_out: c_out,
          h_in: h_in,
          w_in: w_in,
          r: r,
          s: s,
          oh: oh,
          ow: ow,
          sh: sh,
          sw: sw,
          dh: dh,
          dw: dw,
          ph: ph,
          pw: pw,
          in_hw: in_hw,
          out_hw: out_hw,
          k_dim: k_dim,
          in_nchw?: in_nchw?,
          out_nchw?: out_nchw?,
          ker_layout: ker_layout,
          needs_k_scratch?: ker_layout != :ohwi,
          col_batched?: col_batched?,
          can_apple_conv2d?: can_apple_conv2d?
        }

        if apple_fb?, do: {:apple_fb_im2col, info}, else: {:implicit_gemm, info}

      true ->
        :fallback
    end
  end

  @doc false
  def emit_gpu_conv(st, scratch, %{apple_fb?: apple_fb?, allow_tf32?: allow_tf32?} = cg_ctx) do
    case conv_strategy(st, apple_fb?, allow_tf32?) do
      {:pointwise_1x1, info} -> emit_gpu_conv_pointwise_1x1(st, info, scratch, cg_ctx)
      {:depthwise_2d, info} -> emit_gpu_conv_depthwise_2d(st, info)
      {:depthwise_dw_2d, info} -> emit_gpu_conv_depthwise_dw_2d(st, info)
      {:conv_dw_gemm, info} -> emit_gpu_conv_dw_gemm(st, info, scratch, cg_ctx)
      {:conv_dx_col2im, info} -> emit_gpu_conv_dx_col2im(st, info, scratch, cg_ctx)
      {:grouped_im2col_gemm, info} -> emit_gpu_conv_grouped_im2col_gemm(st, info, scratch, cg_ctx)
      {:implicit_gemm, info} -> emit_gpu_conv_implicit_gemm(st, info, scratch, cg_ctx)
      {:apple_fb_im2col, info} -> emit_gpu_conv_apple_fb_im2col(st, info, scratch)
      :fallback -> emit_gpu_conv_fallback(st)
    end
  end

  defp emit_gpu_conv_pointwise_1x1(
         st,
         info,
         scratch,
         %{apple_fb?: apple_fb?, allow_tf32?: allow_tf32?}
       ) do
    dt = Types.mojo_dtype(st.type)
    sc = Types.mojo_scalar(st.type)
    bw = Types.byte_width(st.type)
    n = info.n_out
    ci = info.c_in
    co = info.c_out
    sp = info.sp_size
    offs = Map.get(scratch.conv_offsets, st.id, %{})

    if info.in_nchw? and info.out_nchw? and SymDim.static_int?(n) and n <= 64 do
      # Zero-X/Y-transpose NCHW 1x1 conv: per-batch ker[CO, CI] @ x_n[CI, SP] -> out_n[CO, SP]
      {k_prep_lines, k_buf} =
        if info.ker_co_ci? do
          {[], "d_#{st.kernel}"}
        else
          k_off = BufferPlan.to_mojo_int(Map.fetch!(offs, :k))
          k_tot = BufferPlan.to_mojo_int(SymDim.max_one(Types.shape_size(st.kernel_shape)))

          {[
             "        var _ck_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{k_off}).unsafe_bitcast[#{sc}](), #{k_tot}, owning=False)",
             emit_tiled_transpose_launch(st.type, "d_#{st.kernel}", "_ck_#{st.id}", 1, ci, co)
           ], "_ck_#{st.id}"}
        end

      x_stride_bytes = BufferPlan.to_mojo_int(SymDim.mul(SymDim.mul(ci, sp), bw))
      y_stride_bytes = BufferPlan.to_mojo_int(SymDim.mul(SymDim.mul(co, sp), bw))
      x_cnt = BufferPlan.to_mojo_int(SymDim.max_one(SymDim.mul(ci, sp)))
      y_cnt = BufferPlan.to_mojo_int(SymDim.max_one(SymDim.mul(co, sp)))

      mm =
        emit_gpu_conv_matmul_call(
          "#{st.id}_1x1",
          st.type,
          k_buf,
          "_cx_#{st.id}",
          "_cy_#{st.id}",
          co,
          sp,
          ci,
          false,
          apple_fb?,
          allow_tf32?,
          "            "
        )

      loop_body =
        (k_prep_lines ++
           [
             "        var _cxb_#{st.id} = Int(d_#{st.input}.unsafe_ptr())",
             "        var _cyb_#{st.id} = Int(d_#{st.out_node}.unsafe_ptr())",
             "        for _cn_#{st.id} in range(#{n}):",
             "            var _cx_#{st.id} = DeviceBuffer[#{dt}](ctx[], Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_cxb_#{st.id} + _cn_#{st.id} * #{x_stride_bytes}), #{x_cnt}, owning=False)",
             "            var _cy_#{st.id} = DeviceBuffer[#{dt}](ctx[], Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_cyb_#{st.id} + _cn_#{st.id} * #{y_stride_bytes}), #{y_cnt}, owning=False)",
             mm
           ])
        |> Enum.join("\n")

      {"", guard_launch_or_zero(loop_body, [n, co, sp], [ci], st.out_node, st.size, st.type)}
    else
      # Single GEMM in NHWC: x[N*SP, CI] @ ker -> y[N*SP, CO] (zero kernel transpose for both fwd and dx)
      nsp = SymDim.mul(n, sp)
      x_tot = BufferPlan.to_mojo_int(SymDim.max_one(Types.shape_size(st.input_shape)))
      y_tot = BufferPlan.to_mojo_int(SymDim.max_one(st.size))

      {pre_lines, x_buf} =
        if info.in_nchw? do
          x_off = BufferPlan.to_mojo_int(Map.fetch!(offs, :x))

          lines = [
            "        var _cx_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{x_off}).unsafe_bitcast[#{sc}](), #{x_tot}, owning=False)",
            emit_tiled_transpose_launch(st.type, "d_#{st.input}", "_cx_#{st.id}", n, ci, sp)
          ]

          {lines, "_cx_#{st.id}"}
        else
          {[], "d_#{st.input}"}
        end

      {y_decl, y_buf, post_lines} =
        if info.out_nchw? do
          y_off = BufferPlan.to_mojo_int(Map.fetch!(offs, :y))

          {
            [
              "        var _cy_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{y_off}).unsafe_bitcast[#{sc}](), #{y_tot}, owning=False)"
            ],
            "_cy_#{st.id}",
            [emit_tiled_transpose_launch(st.type, "_cy_#{st.id}", "d_#{st.out_node}", n, sp, co)]
          }
        else
          {[], "d_#{st.out_node}", []}
        end

      mm =
        emit_gpu_conv_matmul_call(
          "#{st.id}_1x1",
          st.type,
          x_buf,
          "d_#{st.kernel}",
          y_buf,
          nsp,
          co,
          ci,
          info.ker_co_ci?,
          apple_fb?,
          allow_tf32?,
          "        "
        )

      launch =
        (pre_lines ++ y_decl ++ [mm] ++ post_lines)
        |> Enum.join("\n")
        |> guard_launch_or_zero([n, co, sp], [ci], st.out_node, st.size, st.type)

      {"", launch}
    end
  end

  defp emit_gpu_conv_depthwise_2d(st, info) do
    kname = "_gpu_stage_#{st.id}_dw"
    sc = Types.mojo_scalar(st.type)
    r = info.r
    s = info.s
    rs = r * s
    sh = info.sh
    sw = info.sw
    dh = info.dh
    dw = info.dw
    id_h = info.id_h
    id_w = info.id_w
    ph = info.ph
    pw = info.pw

    c_e = BufferPlan.to_mojo_int(info.c)
    h_in_e = BufferPlan.to_mojo_int(info.h_in)
    w_in_e = BufferPlan.to_mojo_int(info.w_in)
    oh_e = BufferPlan.to_mojo_int(info.oh)
    ow_e = BufferPlan.to_mojo_int(info.ow)

    ker_load_expr = fn krs_expr ->
      off =
        if info.ker_rs_c?,
          do: "(#{krs_expr}) * #{c_e} + _c",
          else: "_c * #{rs} + (#{krs_expr})"

      Types.cast_expr("b_ker[unsafe_offset=#{off}]", st.type, {:f, 32})
    end

    cond do
      info.use_smem_tile? ->
        tile_in_h = 7 * sh + (r - 1) * dh + 1
        tile_in_w = 31 * sw + (s - 1) * dw + 1
        smem_elems = tile_in_h * tile_in_w
        nc = SymDim.mul(info.n_out, info.c)
        gx = BufferPlan.to_mojo_int(SymDim.ceil_div(info.ow, 32))
        gy_raw = BufferPlan.to_mojo_int(SymDim.ceil_div(info.oh, 8))
        nc_e = BufferPlan.to_mojo_int(nc)
        grid_expr = "(#{gx}, min(#{gy_raw}, 65535), min(#{nc_e}, 65535))"

        body =
          """
              var _smem = stack_allocation[#{smem_elems}, Float32, address_space=AddressSpace.shared]()
              var _kw = stack_allocation[#{rs}, Float32, address_space=AddressSpace.shared]()
              var _bx = Int(block_idx.x)
              var _tx = Int(thread_idx.x)
              var _ty = Int(thread_idx.y)
              var _tid = _ty * 32 + _tx
              var _h_lim = #{h_in_e}
              var _w_lim = #{w_in_e}
              var _oh_lim = #{oh_e}
              var _ow_lim = #{ow_e}
              var _nc_tot = #{nc_e}
              var _gy_tot = #{gy_raw}
              var _z_stride = Int(grid_dim.z)
              var _y_stride = Int(grid_dim.y)
              var _nc = Int(block_idx.z)
              while _nc < _nc_tot:
                  var _c = _nc % #{c_e}
                  if _tid < #{rs}:
                      _kw[unsafe_offset=_tid] = #{ker_load_expr.("_tid")}
                  var _in_plane = _nc * _h_lim * _w_lim
                  var _by = Int(block_idx.y)
                  while _by < _gy_tot:
                      var _h0 = _by * #{8 * sh} - (#{ph})
                      var _w0 = _bx * #{32 * sw} - (#{pw})
                      var _idx = _tid
                      while _idx < #{smem_elems}:
                          var _sy = _idx // #{tile_in_w}
                          var _sx = _idx % #{tile_in_w}
                          var _iy = _h0 + _sy
                          var _ix = _w0 + _sx
                          var _v = Float32(0.0)
                          if _iy >= 0 and _iy < _h_lim and _ix >= 0 and _ix < _w_lim:
                              _v = #{Types.cast_expr("b_in[unsafe_offset=_in_plane + _iy * _w_lim + _ix]", st.type, {:f, 32})}
                          _smem[unsafe_offset=_idx] = _v
                          _idx += 256
                      barrier()
                      var _oy = _by * 8 + _ty
                      var _ox = _bx * 32 + _tx
                      if _oy < _oh_lim and _ox < _ow_lim:
                          var _acc = Float32(0.0)
                          for _kr in range(#{r}):
                              for _ks in range(#{s}):
                                  _acc += _smem[unsafe_offset=(_ty * #{sh} + _kr * #{dh}) * #{tile_in_w} + (_tx * #{sw} + _ks * #{dw})] * _kw[unsafe_offset=_kr * #{s} + _ks]
                          b_out[unsafe_offset=_nc * _oh_lim * _ow_lim + _oy * _ow_lim + _ox] = #{Types.cast_expr("_acc", {:f, 32}, st.type)}
                      barrier()
                      _by += _y_stride
                  _nc += _z_stride
          """
          |> String.trim_trailing()

        {params, call_args} =
          with_dim_params(
            [
              "    b_in: Pointer[#{sc}, MutAnyOrigin],",
              "    b_ker: Pointer[#{sc}, MutAnyOrigin],",
              "    b_out: Pointer[#{sc}, MutAnyOrigin],"
            ],
            ["d_#{st.input}", "d_#{st.kernel}", "d_#{st.out_node}"],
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

        launch =
          "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid_expr}, block_dim=(32, 8))"
          |> guard_launch_or_zero(
            [info.n_out, info.c, info.oh, info.ow],
            [info.h_in, info.w_in],
            st.out_node,
            st.size,
            st.type
          )

        {kernel, launch}

      info.in_nchw? ->
        # Direct coalesced NCHW depthwise (handles strided dx id_h/id_w > 1 and large tiles)
        nc = SymDim.mul(info.n_out, info.c)
        gx = BufferPlan.to_mojo_int(SymDim.ceil_div(info.ow, 32))
        gy_raw = BufferPlan.to_mojo_int(SymDim.ceil_div(info.oh, 8))
        nc_e = BufferPlan.to_mojo_int(nc)
        cache_kw? = rs <= 128
        grid_expr = "(#{gx}, min(#{gy_raw}, 65535), min(#{nc_e}, 65535))"

        kw_decl =
          if cache_kw? do
            "    var _kw = stack_allocation[#{rs}, Float32, address_space=AddressSpace.shared]()"
          else
            ""
          end

        kw_load =
          if cache_kw? do
            """
                    if _tid < #{rs}:
                        _kw[unsafe_offset=_tid] = #{ker_load_expr.("_tid")}
                    barrier()
            """
            |> String.trim_trailing()
          else
            ""
          end

        kw_trail_barrier = if cache_kw?, do: "        barrier()", else: ""

        w_expr = fn krs_expr ->
          if cache_kw?,
            do: "_kw[unsafe_offset=#{krs_expr}]",
            else: ker_load_expr.(krs_expr)
        end

        h_loop_head =
          if id_h == 1 do
            """
                            for _kr in range(#{r}):
                                var _iy = _oy * #{sh} - (#{ph}) + _kr * #{dh}
                                if _iy >= 0 and _iy < _h_lim:
            """
            |> String.trim_trailing()
          else
            """
                            for _kr in range(#{r}):
                                var _pos_h = _oy * #{sh} - (#{ph}) + _kr * #{dh}
                                if _pos_h >= 0 and (_pos_h % #{id_h}) == 0:
                                    var _iy = _pos_h // #{id_h}
                                    if _iy < _h_lim:
            """
            |> String.trim_trailing()
          end

        w_indent =
          if id_h == 1, do: "                        ", else: "                            "

        w_loop =
          if id_w == 1 do
            """
            #{w_indent}for _ks in range(#{s}):
            #{w_indent}    var _ix = _ox * #{sw} - (#{pw}) + _ks * #{dw}
            #{w_indent}    if _ix >= 0 and _ix < _w_lim:
            #{w_indent}        _acc += #{Types.cast_expr("b_in[unsafe_offset=_in_plane + _iy * _w_lim + _ix]", st.type, {:f, 32})} * #{w_expr.("_kr * #{s} + _ks")}
            """
            |> String.trim_trailing()
          else
            """
            #{w_indent}for _ks in range(#{s}):
            #{w_indent}    var _pos_w = _ox * #{sw} - (#{pw}) + _ks * #{dw}
            #{w_indent}    if _pos_w >= 0 and (_pos_w % #{id_w}) == 0:
            #{w_indent}        var _ix = _pos_w // #{id_w}
            #{w_indent}        if _ix < _w_lim:
            #{w_indent}            _acc += #{Types.cast_expr("b_in[unsafe_offset=_in_plane + _iy * _w_lim + _ix]", st.type, {:f, 32})} * #{w_expr.("_kr * #{s} + _ks")}
            """
            |> String.trim_trailing()
          end

        body =
          """
          #{if kw_decl != "", do: kw_decl <> "\n", else: ""}    var _bx = Int(block_idx.x)
              var _tx = Int(thread_idx.x)
              var _ty = Int(thread_idx.y)
              var _tid = _ty * 32 + _tx
              var _h_lim = #{h_in_e}
              var _w_lim = #{w_in_e}
              var _oh_lim = #{oh_e}
              var _ow_lim = #{ow_e}
              var _nc_tot = #{nc_e}
              var _gy_tot = #{gy_raw}
              var _z_stride = Int(grid_dim.z)
              var _y_stride = Int(grid_dim.y)
              var _ox = _bx * 32 + _tx
              var _nc = Int(block_idx.z)
              while _nc < _nc_tot:
                  var _c = _nc % #{c_e}
          #{if kw_load != "", do: kw_load <> "\n", else: ""}        var _in_plane = _nc * _h_lim * _w_lim
                  var _by = Int(block_idx.y)
                  while _by < _gy_tot:
                      var _oy = _by * 8 + _ty
                      if _oy < _oh_lim and _ox < _ow_lim:
                          var _acc = Float32(0.0)
          #{h_loop_head}
          #{w_loop}
                          b_out[unsafe_offset=_nc * _oh_lim * _ow_lim + _oy * _ow_lim + _ox] = #{Types.cast_expr("_acc", {:f, 32}, st.type)}
                      _by += _y_stride
          #{if kw_trail_barrier != "", do: kw_trail_barrier <> "\n", else: ""}        _nc += _z_stride
          """
          |> String.trim_trailing()

        {params, call_args} =
          with_dim_params(
            [
              "    b_in: Pointer[#{sc}, MutAnyOrigin],",
              "    b_ker: Pointer[#{sc}, MutAnyOrigin],",
              "    b_out: Pointer[#{sc}, MutAnyOrigin],"
            ],
            ["d_#{st.input}", "d_#{st.kernel}", "d_#{st.out_node}"],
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

        launch =
          "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid_expr}, block_dim=(32, 8))"
          |> guard_launch_or_zero(
            [info.n_out, info.c, info.oh, info.ow],
            [info.h_in, info.w_in],
            st.out_node,
            st.size,
            st.type
          )

        {kernel, launch}

      true ->
        # Direct coalesced NHWC depthwise (fwd & dx, arbitrary strides/dilations/padding)
        total_e = BufferPlan.to_mojo_int(st.size)

        h_cond =
          if id_h == 1 do
            """
                        var _iy = _oy * #{sh} - (#{ph}) + _kr * #{dh}
                        if _iy >= 0 and _iy < _h_lim:
            """
            |> String.trim_trailing()
          else
            """
                        var _pos_h = _oy * #{sh} - (#{ph}) + _kr * #{dh}
                        if _pos_h >= 0 and (_pos_h % #{id_h}) == 0:
                            var _iy = _pos_h // #{id_h}
                            if _iy < _h_lim:
            """
            |> String.trim_trailing()
          end

        w_ind = if id_h == 1, do: "                ", else: "                    "

        w_loop =
          if id_w == 1 do
            """
            #{w_ind}for _ks in range(#{s}):
            #{w_ind}    var _ix = _ox * #{sw} - (#{pw}) + _ks * #{dw}
            #{w_ind}    if _ix >= 0 and _ix < _w_lim:
            #{w_ind}        _acc += #{Types.cast_expr("b_in[unsafe_offset=((_n * _h_lim + _iy) * _w_lim + _ix) * _c_tot + _c]", st.type, {:f, 32})} * #{ker_load_expr.("_kr * #{s} + _ks")}
            """
            |> String.trim_trailing()
          else
            """
            #{w_ind}for _ks in range(#{s}):
            #{w_ind}    var _pos_w = _ox * #{sw} - (#{pw}) + _ks * #{dw}
            #{w_ind}    if _pos_w >= 0 and (_pos_w % #{id_w}) == 0:
            #{w_ind}        var _ix = _pos_w // #{id_w}
            #{w_ind}        if _ix < _w_lim:
            #{w_ind}            _acc += #{Types.cast_expr("b_in[unsafe_offset=((_n * _h_lim + _iy) * _w_lim + _ix) * _c_tot + _c]", st.type, {:f, 32})} * #{ker_load_expr.("_kr * #{s} + _ks")}
            """
            |> String.trim_trailing()
          end

        body =
          """
              var _tot = #{total_e}
              var _c_tot = #{c_e}
              var _h_lim = #{h_in_e}
              var _w_lim = #{w_in_e}
              var _oh_lim = #{oh_e}
              var _ow_lim = #{ow_e}
              var _idx = Int(block_idx.x * block_dim.x + thread_idx.x)
              var _stride = Int(grid_dim.x * block_dim.x)
              while _idx < _tot:
                  var _c = _idx % _c_tot
                  var _t1 = _idx // _c_tot
                  var _ox = _t1 % _ow_lim
                  var _t2 = _t1 // _ow_lim
                  var _oy = _t2 % _oh_lim
                  var _n = _t2 // _oh_lim
                  var _acc = Float32(0.0)
                  for _kr in range(#{r}):
          #{h_cond}
          #{w_loop}
                  b_out[unsafe_offset=_idx] = #{Types.cast_expr("_acc", {:f, 32}, st.type)}
                  _idx += _stride
          """
          |> String.trim_trailing()

        {params, call_args} =
          with_dim_params(
            [
              "    b_in: Pointer[#{sc}, MutAnyOrigin],",
              "    b_ker: Pointer[#{sc}, MutAnyOrigin],",
              "    b_out: Pointer[#{sc}, MutAnyOrigin],"
            ],
            ["d_#{st.input}", "d_#{st.kernel}", "d_#{st.out_node}"],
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

        grid_e = "min((#{total_e} + 255) // 256, 65535)"

        launch =
          "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid_e}, block_dim=256)"
          |> guard_launch_or_zero(
            [info.n_out, info.c, info.oh, info.ow],
            [info.h_in, info.w_in],
            st.out_node,
            st.size,
            st.type
          )

        {kernel, launch}
    end
  end

  defp emit_gpu_conv_depthwise_dw_2d(st, info) do
    kname = "_gpu_stage_#{st.id}_dwdw"
    sc = Types.mojo_scalar(st.type)
    n_e = BufferPlan.to_mojo_int(info.n_batch)
    c_e = BufferPlan.to_mojo_int(info.c)
    hin_e = BufferPlan.to_mojo_int(info.h_in)
    win_e = BufferPlan.to_mojo_int(info.w_in)
    hg_e = BufferPlan.to_mojo_int(info.h_g)
    wg_e = BufferPlan.to_mojo_int(info.w_g)
    r_e = BufferPlan.to_mojo_int(info.r)
    s_e = BufferPlan.to_mojo_int(info.s)
    rs_e = BufferPlan.to_mojo_int(SymDim.mul(info.r, info.s))
    nblocks_e = BufferPlan.to_mojo_int(SymDim.mul(info.c, SymDim.mul(info.r, info.s)))

    {x_row_expr, x_elem_expr, g_row_expr, g_elem_expr} =
      if info.nhwc? do
        {"((_n_i * _hin + _ih) * _win) * _c_tot + _c", "_x_row + _iw * _c_tot",
         "((_n_i * _hg + _gh) * _wg) * _c_tot + _c", "_g_row + _gw * _c_tot"}
      else
        {"(_n_i * _c_tot + _c) * _in_hw + _ih * _win", "_x_row + _iw",
         "(_n_i * _c_tot + _c) * _g_hw + _gh * _wg", "_g_row + _gw"}
      end

    out_off_expr =
      if info.out_hwoi?, do: "_krs * _c_tot + _c", else: "_c * _rs + _krs"

    body =
      """
          var _smem = stack_allocation[256, Float32, address_space=AddressSpace.shared]()
          var _tx = Int(thread_idx.x)
          var _ty = Int(thread_idx.y)
          var _tid = _ty * 32 + _tx
          var _bid = Int32(block_idx.x)
          var _c_tot = Int(#{c_e})
          var _rs = Int(#{rs_e})
          var _s_k = Int32(#{s_e})
          var _c = Int(_bid // Int32(_rs))
          var _krs = Int(_bid % Int32(_rs))
          var _kr = Int(Int32(_krs) // _s_k)
          var _ks = Int(Int32(_krs) % _s_k)
          var _n = Int(#{n_e})
          var _hin = Int(#{hin_e})
          var _win = Int(#{win_e})
          var _hg = Int(#{hg_e})
          var _wg = Int(#{wg_e})
          var _in_hw = _hin * _win
          var _g_hw = _hg * _wg
          var _base_h = _kr * #{info.sh} - (#{info.ph})
          var _base_w = _ks * #{info.sw} - (#{info.pw})
          var _gh_lo = 0
          if _base_h < 0:
              _gh_lo = (-_base_h + #{info.dh} - 1) // #{info.dh}
          var _gh_hi = _hg
          var _h_rem = _hin - _base_h
          if _h_rem <= 0:
              _gh_hi = 0
          else:
              var _h_cap = (_h_rem + #{info.dh} - 1) // #{info.dh}
              if _h_cap < _gh_hi:
                  _gh_hi = _h_cap
          var _gw_lo = 0
          if _base_w < 0:
              _gw_lo = (-_base_w + #{info.dw} - 1) // #{info.dw}
          var _gw_hi = _wg
          var _w_rem = _win - _base_w
          if _w_rem <= 0:
              _gw_hi = 0
          else:
              var _w_cap = (_w_rem + #{info.dw} - 1) // #{info.dw}
              if _w_cap < _gw_hi:
                  _gw_hi = _w_cap
          var _vh = _gh_hi - _gh_lo
          var _acc = Float32(0.0)
          if _vh > 0 and _gw_hi > _gw_lo:
              var _n_i = 0
              var _gh_off = _ty
              while _gh_off >= _vh:
                  _gh_off -= _vh
                  _n_i += 1
              while _n_i < _n:
                  var _gh = _gh_lo + _gh_off
                  var _ih = _base_h + _gh * #{info.dh}
                  var _x_row = #{x_row_expr}
                  var _g_row = #{g_row_expr}
                  var _gw = _gw_lo + _tx
                  while _gw < _gw_hi:
                      var _iw = _base_w + _gw * #{info.dw}
                      _acc += #{Types.cast_expr("b_in[unsafe_offset=#{x_elem_expr}]", st.type, {:f, 32})} * #{Types.cast_expr("b_ker[unsafe_offset=#{g_elem_expr}]", st.type, {:f, 32})}
                      _gw += 32
                  _gh_off += 8
                  while _gh_off >= _vh:
                      _gh_off -= _vh
                      _n_i += 1
          _smem[unsafe_offset=_tid] = _acc
          barrier()
          var _step = 128
          while _step > 0:
              if _tid < _step:
                  _smem[unsafe_offset=_tid] = _smem[unsafe_offset=_tid] + _smem[unsafe_offset=_tid + _step]
              barrier()
              _step >>= 1
          if _tid == 0:
              b_out[unsafe_offset=#{out_off_expr}] = #{Types.cast_expr("_smem[unsafe_offset=0]", {:f, 32}, st.type)}
      """
      |> String.trim_trailing()

    {params, call_args} =
      with_dim_params(
        [
          "    b_in: Pointer[#{sc}, MutAnyOrigin],",
          "    b_ker: Pointer[#{sc}, MutAnyOrigin],",
          "    b_out: Pointer[#{sc}, MutAnyOrigin],"
        ],
        ["d_#{st.input}", "d_#{st.kernel}", "d_#{st.out_node}"],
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

    _ = r_e

    launch =
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{nblocks_e}, block_dim=(32, 8))"
      |> guard_launch_or_zero(
        [info.c, info.r, info.s],
        [info.n_batch, info.h_in, info.w_in, info.h_g, info.w_g],
        st.out_node,
        st.size,
        st.type
      )

    {kernel, launch}
  end

  defp emit_gpu_conv_dw_gemm(
         st,
         info,
         scratch,
         %{apple_fb?: apple_fb?, allow_tf32?: allow_tf32?}
       ) do
    dt = Types.mojo_dtype(st.type)
    sc = Types.mojo_scalar(st.type)
    bw = Types.byte_width(st.type)
    offs = Map.get(scratch.conv_offsets, st.id, %{})

    n_b = info.n_batch
    n_e = BufferPlan.to_mojo_int(n_b)
    g_cnt = info.g_cnt
    ci_tot = info.c_in_total
    co_tot = info.c_out_total
    co_g = info.c_out_g
    r = info.r
    s = info.s
    k_col = info.k_col
    p_hw = info.p_hw
    hin_e = BufferPlan.to_mojo_int(info.h_in)
    win_e = BufferPlan.to_mojo_int(info.w_in)
    hg_e = BufferPlan.to_mojo_int(info.h_g)
    wg_e = BufferPlan.to_mojo_int(info.w_g)
    dw_elems = co_tot * k_col
    dw_grid = min(div(dw_elems + 255, 256), 65_535)

    {x_pre, x_nchw_buf} =
      if info.nhwc? do
        x_off = BufferPlan.to_mojo_int(Map.fetch!(offs, :x))
        x_tot = BufferPlan.to_mojo_int(SymDim.max_one(Types.shape_size(st.input_shape)))
        in_hw = SymDim.mul(info.h_in, info.w_in)

        {[
           "        var _dwx_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{x_off}).unsafe_bitcast[#{sc}](), #{x_tot}, owning=False)",
           emit_tiled_transpose_launch(
             st.type,
             "d_#{st.input}",
             "_dwx_#{st.id}",
             n_b,
             in_hw,
             ci_tot
           )
         ], "_dwx_#{st.id}"}
      else
        {[], "d_#{st.input}"}
      end

    {g_pre, g_nchw_buf} =
      if info.nhwc? do
        k_off = BufferPlan.to_mojo_int(Map.fetch!(offs, :k))
        k_tot = BufferPlan.to_mojo_int(SymDim.max_one(Types.shape_size(st.kernel_shape)))

        {[
           "        var _dwg_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{k_off}).unsafe_bitcast[#{sc}](), #{k_tot}, owning=False)",
           emit_tiled_transpose_launch(
             st.type,
             "d_#{st.kernel}",
             "_dwg_#{st.id}",
             n_b,
             p_hw,
             co_tot
           )
         ], "_dwg_#{st.id}"}
      else
        {[], "d_#{st.kernel}"}
      end

    {y_decl, dw_oihw_buf, y_post} =
      if info.nhwc? do
        y_off = BufferPlan.to_mojo_int(Map.fetch!(offs, :y))
        y_tot = BufferPlan.to_mojo_int(SymDim.max_one(st.size))

        post =
          if info.out_hwoi? do
            [
              "        ctx[].enqueue_function[_dfm_gpu_ker_permute[#{dt}]](_dwy_#{st.id}, d_#{st.out_node}, Int32(#{co_tot}), Int32(#{info.c_in_g_w}), Int32(#{r}), Int32(#{s}), Int32(6), grid_dim=#{dw_grid}, block_dim=256)"
            ]
          else
            [
              emit_tiled_transpose_launch(
                st.type,
                "_dwy_#{st.id}",
                "d_#{st.out_node}",
                co_tot,
                info.c_in_g_w,
                r * s
              )
            ]
          end

        {
          [
            "        var _dwy_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{y_off}).unsafe_bitcast[#{sc}](), #{y_tot}, owning=False)"
          ],
          "_dwy_#{st.id}",
          post
        }
      else
        {[], "d_#{st.out_node}", []}
      end

    core_lines =
      if info.col_batched? do
        # Batched GEMM across B = N * G -> single hardware dispatch (or fast matmul loop)
        {col_lines, col_buf} =
          if info.is_1x1_direct? do
            {[], x_nchw_buf}
          else
            col_off = BufferPlan.to_mojo_int(Map.fetch!(offs, :col))
            col_elems = SymDim.mul(SymDim.mul(n_b, ci_tot * r * s), p_hw)
            col_cnt = BufferPlan.to_mojo_int(SymDim.max_one(col_elems))
            nci = SymDim.mul(n_b, ci_tot)
            nci_e = BufferPlan.to_mojo_int(nci)
            gx_e = BufferPlan.to_mojo_int(SymDim.ceil_div(info.w_g, 32))
            gy_e = BufferPlan.to_mojo_int(SymDim.ceil_div(info.h_g, 8))
            g_expr = "(#{gx_e}, min(#{gy_e}, 65535), min(#{nci_e}, 65535))"

            {[
               "        var _dwcol_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{col_off}).unsafe_bitcast[#{sc}](), #{col_cnt}, owning=False)",
               "        ctx[].enqueue_function[_dfm_gpu_conv_dw_im2col[#{dt}]](#{x_nchw_buf}, _dwcol_#{st.id}, Int64(0), Int64(#{n_e}), Int64(#{ci_tot}), Int32(#{hin_e}), Int32(#{win_e}), Int32(#{r}), Int32(#{s}), Int32(#{hg_e}), Int32(#{wg_e}), Int32(#{info.sh}), Int32(#{info.sw}), Int32(#{info.ph}), Int32(#{info.pw}), Int32(#{info.dh}), Int32(#{info.dw}), grid_dim=#{g_expr}, block_dim=(32, 8))"
             ], "_dwcol_#{st.id}"}
          end

        {part_decl, gemm_dst, reduce_lines} =
          if info.single_batch? do
            {[], dw_oihw_buf, []}
          else
            part_off = BufferPlan.to_mojo_int(Map.fetch!(offs, :part))
            part_elems = SymDim.mul(n_b, dw_elems)
            part_cnt = BufferPlan.to_mojo_int(SymDim.max_one(part_elems))

            {
              [
                "        var _dwpart_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{part_off}).unsafe_bitcast[#{sc}](), #{part_cnt}, owning=False)"
              ],
              "_dwpart_#{st.id}",
              [
                "        ctx[].enqueue_function[_dfm_gpu_dw_reduce_n[#{dt}]](_dwpart_#{st.id}, #{dw_oihw_buf}, Int32(#{n_e}), Int32(#{dw_elems}), grid_dim=#{dw_grid}, block_dim=256)"
              ]
            }
          end

        bmm =
          emit_gpu_conv_bmm_call(
            "#{st.id}_dw",
            st.type,
            g_nchw_buf,
            col_buf,
            gemm_dst,
            SymDim.mul(n_b, g_cnt),
            co_g,
            k_col,
            p_hw,
            true,
            apple_fb?,
            allow_tf32?,
            "        "
          )

        col_lines ++ part_decl ++ [bmm] ++ reduce_lines
      else
        # Per-batch bounded-scratch path (works for arbitrarily large or dynamic N)
        col_off =
          if info.needs_col?, do: BufferPlan.to_mojo_int(Map.fetch!(offs, :col)), else: "0"

        col_elems = SymDim.mul(ci_tot * r * s, p_hw)
        col_cnt = BufferPlan.to_mojo_int(SymDim.max_one(col_elems))
        x_slice_bytes = BufferPlan.to_mojo_int(SymDim.mul(SymDim.mul(ci_tot, p_hw), bw))
        g_slice_elems = SymDim.mul(co_tot, p_hw)
        g_slice_cnt = BufferPlan.to_mojo_int(SymDim.max_one(g_slice_elems))
        g_slice_bytes = BufferPlan.to_mojo_int(SymDim.mul(g_slice_elems, bw))

        col_decl =
          if info.needs_col? do
            [
              "        var _dwcol_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{col_off}).unsafe_bitcast[#{sc}](), #{col_cnt}, owning=False)"
            ]
          else
            ["        var _dwxb_#{st.id} = Int(#{x_nchw_buf}.unsafe_ptr())"]
          end

        {part_acc_decls, gemm_dst, accum_in_loop, finish_lines} =
          if info.single_batch? do
            {[], dw_oihw_buf, [], []}
          else
            part_off = BufferPlan.to_mojo_int(Map.fetch!(offs, :part))
            acc_off = BufferPlan.to_mojo_int(Map.fetch!(offs, :acc))

            {
              [
                "        var _dwpart_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{part_off}).unsafe_bitcast[#{sc}](), #{max(1, dw_elems)}, owning=False)",
                "        var _dwacc_#{st.id} = DeviceBuffer[DType.float32](ctx[], _sptr.unsafe_offset(#{acc_off}).unsafe_bitcast[Float32](), #{max(1, dw_elems)}, owning=False)"
              ],
              "_dwpart_#{st.id}",
              [
                "            ctx[].enqueue_function[_dfm_gpu_dw_accum_f32[#{dt}]](_dwpart_#{st.id}, _dwacc_#{st.id}, Int32(#{dw_elems}), Int32(1 if _dwn_#{st.id} == 0 else 0), grid_dim=#{dw_grid}, block_dim=256)"
              ],
              [
                "        ctx[].enqueue_function[_dfm_gpu_cast_f32_to[#{dt}]](_dwacc_#{st.id}, #{dw_oihw_buf}, Int32(#{dw_elems}), grid_dim=#{dw_grid}, block_dim=256)"
              ]
            }
          end

        per_batch_col =
          if info.needs_col? do
            gx_e = BufferPlan.to_mojo_int(SymDim.ceil_div(info.w_g, 32))
            gy_e = BufferPlan.to_mojo_int(SymDim.ceil_div(info.h_g, 8))
            g_expr = "(#{gx_e}, min(#{gy_e}, 65535), min(#{ci_tot}, 65535))"

            [
              "            ctx[].enqueue_function[_dfm_gpu_conv_dw_im2col[#{dt}]](#{x_nchw_buf}, _dwcol_#{st.id}, Int64(_dwn_#{st.id}), Int64(1), Int64(#{ci_tot}), Int32(#{hin_e}), Int32(#{win_e}), Int32(#{r}), Int32(#{s}), Int32(#{hg_e}), Int32(#{wg_e}), Int32(#{info.sh}), Int32(#{info.sw}), Int32(#{info.ph}), Int32(#{info.pw}), Int32(#{info.dh}), Int32(#{info.dw}), grid_dim=#{g_expr}, block_dim=(32, 8))"
            ]
          else
            [
              "            var _dwcol_#{st.id} = DeviceBuffer[#{dt}](ctx[], Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_dwxb_#{st.id} + _dwn_#{st.id} * #{x_slice_bytes}), #{col_cnt}, owning=False)"
            ]
          end

        bmm =
          emit_gpu_conv_bmm_call(
            "#{st.id}_dwb",
            st.type,
            "_dwg_sl_#{st.id}",
            "_dwcol_#{st.id}",
            gemm_dst,
            g_cnt,
            co_g,
            k_col,
            p_hw,
            true,
            apple_fb?,
            allow_tf32?,
            "            "
          )

        col_decl ++
          part_acc_decls ++
          [
            "        var _dwgb_#{st.id} = Int(#{g_nchw_buf}.unsafe_ptr())",
            "        for _dwn_#{st.id} in range(#{n_e}):"
          ] ++
          per_batch_col ++
          [
            "            var _dwg_sl_#{st.id} = DeviceBuffer[#{dt}](ctx[], Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_dwgb_#{st.id} + _dwn_#{st.id} * #{g_slice_bytes}), #{g_slice_cnt}, owning=False)",
            bmm
          ] ++ accum_in_loop ++ finish_lines
      end

    launch =
      (x_pre ++ g_pre ++ y_decl ++ core_lines ++ y_post)
      |> Enum.join("\n")
      |> guard_launch_or_zero(
        Tuple.to_list(st.out_shape),
        [n_b, info.h_g, info.w_g, info.h_in, info.w_in],
        st.out_node,
        st.size,
        st.type
      )

    {"", launch}
  end

  defp emit_gpu_conv_dx_col2im(
         st,
         info,
         scratch,
         %{apple_fb?: apple_fb?, allow_tf32?: allow_tf32?}
       ) do
    dt = Types.mojo_dtype(st.type)
    sc = Types.mojo_scalar(st.type)
    bw = Types.byte_width(st.type)
    offs = Map.get(scratch.conv_offsets, st.id, %{})

    n = info.n_out
    n_e = BufferPlan.to_mojo_int(n)
    fg = info.fg
    ci_tot = info.c_in
    ci_g = info.c_in_g
    co_tot = info.c_out
    co_g = info.c_out_g
    r = info.r
    s = info.s
    rs = r * s
    hg_e = BufferPlan.to_mojo_int(info.h_g)
    wg_e = BufferPlan.to_mojo_int(info.w_g)
    oh_e = BufferPlan.to_mojo_int(info.oh)
    ow_e = BufferPlan.to_mojo_int(info.ow)
    in_hw = info.in_hw

    {k_pre, k_ohwi_buf} =
      if info.needs_k_scratch? do
        k_off = BufferPlan.to_mojo_int(Map.fetch!(offs, :k))
        k_tot = BufferPlan.to_mojo_int(SymDim.max_one(Types.shape_size(st.kernel_shape)))

        {[
           "        var _dxk_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{k_off}).unsafe_bitcast[#{sc}](), #{k_tot}, owning=False)",
           emit_ker_to_ohwi_prep(
             st.id,
             st.type,
             "d_#{st.kernel}",
             "_dxk_#{st.id}",
             info.ker_layout,
             co_tot,
             ci_g,
             r,
             s,
             "        "
           )
         ], "_dxk_#{st.id}"}
      else
        {[], "d_#{st.kernel}"}
      end

    col_off = BufferPlan.to_mojo_int(Map.fetch!(offs, :col))

    if info.nhwc_direct? do
      # Direct NHWC GEMM + gather-col2im (fg == 1, zero X/Y transpose!)
      core_lines =
        if info.col_batched? do
          m_all = SymDim.mul(n, in_hw)
          col_elems = SymDim.mul(m_all, co_tot * rs)
          col_cnt = BufferPlan.to_mojo_int(SymDim.max_one(col_elems))
          out_tot_e = BufferPlan.to_mojo_int(st.size)

          mm =
            emit_gpu_conv_matmul_call(
              "#{st.id}_dxnhwc",
              st.type,
              "d_#{st.input}",
              k_ohwi_buf,
              "_dxcol_#{st.id}",
              m_all,
              co_tot * rs,
              ci_g,
              true,
              apple_fb?,
              allow_tf32?,
              "        "
            )

          [
            "        var _dxcol_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{col_off}).unsafe_bitcast[#{sc}](), #{col_cnt}, owning=False)",
            mm,
            "        var _dxc2g_#{st.id} = min(((#{out_tot_e}) + 255) // 256, 65535)",
            "        ctx[].enqueue_function[_dfm_gpu_conv_dx_col2im_nhwc[#{dt}]](_dxcol_#{st.id}, d_#{st.out_node}, Int32(0), Int32(#{n_e}), Int32(#{co_tot}), Int32(#{r}), Int32(#{s}), Int32(#{hg_e}), Int32(#{wg_e}), Int32(#{oh_e}), Int32(#{ow_e}), Int32(#{info.ph}), Int32(#{info.pw}), Int32(#{info.dh}), Int32(#{info.dw}), Int32(#{info.id_h}), Int32(#{info.id_w}), grid_dim=_dxc2g_#{st.id}, block_dim=256)"
          ]
        else
          col_elems = SymDim.mul(in_hw, co_tot * rs)
          col_cnt = BufferPlan.to_mojo_int(SymDim.max_one(col_elems))
          x_sl_elems = SymDim.mul(in_hw, ci_tot)
          x_sl_cnt = BufferPlan.to_mojo_int(SymDim.max_one(x_sl_elems))
          x_sl_bytes = BufferPlan.to_mojo_int(SymDim.mul(x_sl_elems, bw))
          out_sl_e = BufferPlan.to_mojo_int(SymDim.mul(SymDim.mul(info.oh, info.ow), co_tot))

          mm =
            emit_gpu_conv_matmul_call(
              "#{st.id}_dxnhwc",
              st.type,
              "_dxx_sl_#{st.id}",
              k_ohwi_buf,
              "_dxcol_#{st.id}",
              in_hw,
              co_tot * rs,
              ci_g,
              true,
              apple_fb?,
              allow_tf32?,
              "            "
            )

          [
            "        var _dxcol_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{col_off}).unsafe_bitcast[#{sc}](), #{col_cnt}, owning=False)",
            "        var _dxxb_#{st.id} = Int(d_#{st.input}.unsafe_ptr())",
            "        var _dxc2g_#{st.id} = min(((#{out_sl_e}) + 255) // 256, 65535)",
            "        for _dxn_#{st.id} in range(#{n_e}):",
            "            var _dxx_sl_#{st.id} = DeviceBuffer[#{dt}](ctx[], Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_dxxb_#{st.id} + _dxn_#{st.id} * #{x_sl_bytes}), #{x_sl_cnt}, owning=False)",
            mm,
            "            ctx[].enqueue_function[_dfm_gpu_conv_dx_col2im_nhwc[#{dt}]](_dxcol_#{st.id}, d_#{st.out_node}, Int32(_dxn_#{st.id}), Int32(1), Int32(#{co_tot}), Int32(#{r}), Int32(#{s}), Int32(#{hg_e}), Int32(#{wg_e}), Int32(#{oh_e}), Int32(#{ow_e}), Int32(#{info.ph}), Int32(#{info.pw}), Int32(#{info.dh}), Int32(#{info.dw}), Int32(#{info.id_h}), Int32(#{info.id_w}), grid_dim=_dxc2g_#{st.id}, block_dim=256)"
          ]
        end

      launch =
        (k_pre ++ core_lines)
        |> Enum.join("\n")
        |> guard_launch_or_zero(
          [n, co_tot, info.oh, info.ow],
          [ci_tot, info.h_g, info.w_g],
          st.out_node,
          st.size,
          st.type
        )

      {"", launch}
    else
      # NCHW (direct for NCHW, or via transpose for grouped NHWC)
      {x_pre, x_nchw_buf} =
        if info.needs_x_scratch? do
          x_off = BufferPlan.to_mojo_int(Map.fetch!(offs, :x))
          x_tot = BufferPlan.to_mojo_int(SymDim.max_one(Types.shape_size(st.input_shape)))

          {[
             "        var _dxx_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{x_off}).unsafe_bitcast[#{sc}](), #{x_tot}, owning=False)",
             emit_tiled_transpose_launch(
               st.type,
               "d_#{st.input}",
               "_dxx_#{st.id}",
               n,
               in_hw,
               ci_tot
             )
           ], "_dxx_#{st.id}"}
        else
          {[], "d_#{st.input}"}
        end

      {y_decl, y_nchw_buf, y_post} =
        if info.needs_y_scratch? do
          y_off = BufferPlan.to_mojo_int(Map.fetch!(offs, :y))
          y_tot = BufferPlan.to_mojo_int(SymDim.max_one(st.size))
          out_hw = SymDim.mul(info.oh, info.ow)

          {
            [
              "        var _dxy_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{y_off}).unsafe_bitcast[#{sc}](), #{y_tot}, owning=False)"
            ],
            "_dxy_#{st.id}",
            [
              emit_tiled_transpose_launch(
                st.type,
                "_dxy_#{st.id}",
                "d_#{st.out_node}",
                n,
                co_tot,
                out_hw
              )
            ]
          }
        else
          {[], "d_#{st.out_node}", []}
        end

      x_sl_elems = SymDim.mul(ci_tot, in_hw)
      x_sl_cnt = BufferPlan.to_mojo_int(SymDim.max_one(x_sl_elems))
      x_sl_bytes = BufferPlan.to_mojo_int(SymDim.mul(x_sl_elems, bw))
      col_n_elems = SymDim.mul(co_tot * rs, in_hw)
      col_n_cnt = BufferPlan.to_mojo_int(SymDim.max_one(col_n_elems))
      col_n_bytes = BufferPlan.to_mojo_int(SymDim.mul(col_n_elems, bw))

      core_lines =
        if info.col_batched? do
          col_all_elems = SymDim.mul(n, col_n_elems)
          col_all_cnt = BufferPlan.to_mojo_int(SymDim.max_one(col_all_elems))
          nco = SymDim.mul(n, co_tot)
          nco_e = BufferPlan.to_mojo_int(nco)
          gx_e = BufferPlan.to_mojo_int(SymDim.ceil_div(info.ow, 32))
          gy_e = BufferPlan.to_mojo_int(SymDim.ceil_div(info.oh, 8))
          c2_gexpr = "(#{gx_e}, min(#{gy_e}, 65535), min(#{nco_e}, 65535))"

          bmm_per_n =
            emit_gpu_conv_bmm_call(
              "#{st.id}_dxn",
              st.type,
              k_ohwi_buf,
              "_dxx_sl_#{st.id}",
              "_dxcol_sl_#{st.id}",
              fg,
              co_g * rs,
              in_hw,
              ci_g,
              false,
              apple_fb?,
              allow_tf32?,
              "            "
            )

          [
            "        var _dxcol_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{col_off}).unsafe_bitcast[#{sc}](), #{col_all_cnt}, owning=False)",
            "        var _dxxb_#{st.id} = Int(#{x_nchw_buf}.unsafe_ptr())",
            "        var _dxcolb_#{st.id} = Int(_dxcol_#{st.id}.unsafe_ptr())",
            "        for _dxn_#{st.id} in range(#{n_e}):",
            "            var _dxx_sl_#{st.id} = DeviceBuffer[#{dt}](ctx[], Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_dxxb_#{st.id} + _dxn_#{st.id} * #{x_sl_bytes}), #{x_sl_cnt}, owning=False)",
            "            var _dxcol_sl_#{st.id} = DeviceBuffer[#{dt}](ctx[], Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_dxcolb_#{st.id} + _dxn_#{st.id} * #{col_n_bytes}), #{col_n_cnt}, owning=False)",
            bmm_per_n,
            "        ctx[].enqueue_function[_dfm_gpu_conv_dx_col2im_nchw[#{dt}]](_dxcol_#{st.id}, #{y_nchw_buf}, Int64(0), Int64(#{n_e}), Int64(#{co_tot}), Int32(#{r}), Int32(#{s}), Int32(#{hg_e}), Int32(#{wg_e}), Int32(#{oh_e}), Int32(#{ow_e}), Int32(#{info.ph}), Int32(#{info.pw}), Int32(#{info.dh}), Int32(#{info.dw}), Int32(#{info.id_h}), Int32(#{info.id_w}), grid_dim=#{c2_gexpr}, block_dim=(32, 8))"
          ]
        else
          gx_e = BufferPlan.to_mojo_int(SymDim.ceil_div(info.ow, 32))
          gy_e = BufferPlan.to_mojo_int(SymDim.ceil_div(info.oh, 8))
          c2_gexpr = "(#{gx_e}, min(#{gy_e}, 65535), min(#{co_tot}, 65535))"

          bmm_per_n =
            emit_gpu_conv_bmm_call(
              "#{st.id}_dxn",
              st.type,
              k_ohwi_buf,
              "_dxx_sl_#{st.id}",
              "_dxcol_#{st.id}",
              fg,
              co_g * rs,
              in_hw,
              ci_g,
              false,
              apple_fb?,
              allow_tf32?,
              "            "
            )

          [
            "        var _dxcol_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{col_off}).unsafe_bitcast[#{sc}](), #{col_n_cnt}, owning=False)",
            "        var _dxxb_#{st.id} = Int(#{x_nchw_buf}.unsafe_ptr())",
            "        for _dxn_#{st.id} in range(#{n_e}):",
            "            var _dxx_sl_#{st.id} = DeviceBuffer[#{dt}](ctx[], Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_dxxb_#{st.id} + _dxn_#{st.id} * #{x_sl_bytes}), #{x_sl_cnt}, owning=False)",
            bmm_per_n,
            "            ctx[].enqueue_function[_dfm_gpu_conv_dx_col2im_nchw[#{dt}]](_dxcol_#{st.id}, #{y_nchw_buf}, Int64(_dxn_#{st.id}), Int64(1), Int64(#{co_tot}), Int32(#{r}), Int32(#{s}), Int32(#{hg_e}), Int32(#{wg_e}), Int32(#{oh_e}), Int32(#{ow_e}), Int32(#{info.ph}), Int32(#{info.pw}), Int32(#{info.dh}), Int32(#{info.dw}), Int32(#{info.id_h}), Int32(#{info.id_w}), grid_dim=#{c2_gexpr}, block_dim=(32, 8))"
          ]
        end

      launch =
        (x_pre ++ k_pre ++ y_decl ++ core_lines ++ y_post)
        |> Enum.join("\n")
        |> guard_launch_or_zero(
          [n, co_tot, info.oh, info.ow],
          [ci_tot, info.h_g, info.w_g],
          st.out_node,
          st.size,
          st.type
        )

      {"", launch}
    end
  end

  defp emit_gpu_conv_grouped_im2col_gemm(
         st,
         info,
         scratch,
         %{apple_fb?: apple_fb?, allow_tf32?: allow_tf32?}
       ) do
    dt = Types.mojo_dtype(st.type)
    sc = Types.mojo_scalar(st.type)
    bw = Types.byte_width(st.type)
    offs = Map.get(scratch.conv_offsets, st.id, %{})

    n = info.n_out
    n_e = BufferPlan.to_mojo_int(n)
    fg = info.fg
    ci_tot = info.c_in
    ci_g = info.c_in_g
    co_tot = info.c_out
    co_g = info.c_out_g
    r = info.r
    s = info.s
    k_dim_g = info.k_dim_g
    hin_e = BufferPlan.to_mojo_int(info.h_in)
    win_e = BufferPlan.to_mojo_int(info.w_in)
    oh_e = BufferPlan.to_mojo_int(info.oh)
    ow_e = BufferPlan.to_mojo_int(info.ow)
    out_hw = info.out_hw
    p_e = BufferPlan.to_mojo_int(out_hw)

    {x_pre, x_nchw_buf} =
      if info.in_nhwc? do
        x_off = BufferPlan.to_mojo_int(Map.fetch!(offs, :x))
        x_tot = BufferPlan.to_mojo_int(SymDim.max_one(Types.shape_size(st.input_shape)))

        {[
           "        var _grx_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{x_off}).unsafe_bitcast[#{sc}](), #{x_tot}, owning=False)",
           emit_tiled_transpose_launch(
             st.type,
             "d_#{st.input}",
             "_grx_#{st.id}",
             n,
             info.in_hw,
             ci_tot
           )
         ], "_grx_#{st.id}"}
      else
        {[], "d_#{st.input}"}
      end

    {k_pre, k_oihw_buf} =
      if info.needs_k_scratch? do
        k_off = BufferPlan.to_mojo_int(Map.fetch!(offs, :k))
        k_tot = BufferPlan.to_mojo_int(SymDim.max_one(Types.shape_size(st.kernel_shape)))

        {[
           "        var _grk_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{k_off}).unsafe_bitcast[#{sc}](), #{k_tot}, owning=False)",
           emit_ker_to_oihw_prep(
             st.type,
             "d_#{st.kernel}",
             "_grk_#{st.id}",
             info.ker_layout,
             co_tot,
             ci_g,
             r,
             s,
             "        "
           )
         ], "_grk_#{st.id}"}
      else
        {[], "d_#{st.kernel}"}
      end

    {y_decl, y_nchw_buf, y_post} =
      if info.out_nhwc? do
        y_off = BufferPlan.to_mojo_int(Map.fetch!(offs, :y))
        y_tot = BufferPlan.to_mojo_int(SymDim.max_one(st.size))

        {
          [
            "        var _gry_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{y_off}).unsafe_bitcast[#{sc}](), #{y_tot}, owning=False)"
          ],
          "_gry_#{st.id}",
          [
            emit_tiled_transpose_launch(
              st.type,
              "_gry_#{st.id}",
              "d_#{st.out_node}",
              n,
              co_tot,
              out_hw
            )
          ]
        }
      else
        {[], "d_#{st.out_node}", []}
      end

    col_off = BufferPlan.to_mojo_int(Map.fetch!(offs, :col))
    rows_tot = ci_tot * r * s

    core_lines =
      if info.col_batched? do
        np = SymDim.mul(n, out_hw)
        col_elems = SymDim.mul(rows_tot, np)
        col_cnt = BufferPlan.to_mojo_int(SymDim.max_one(col_elems))
        nci = SymDim.mul(n, ci_tot)
        nci_e = BufferPlan.to_mojo_int(nci)
        gx_e = BufferPlan.to_mojo_int(SymDim.ceil_div(info.ow, 32))
        gy_e = BufferPlan.to_mojo_int(SymDim.ceil_div(info.oh, 8))
        g_expr = "(#{gx_e}, min(#{gy_e}, 65535), min(#{nci_e}, 65535))"

        {yg_decl, gemm_dst, scatter_lines} =
          if info.needs_yg? do
            yg_off = BufferPlan.to_mojo_int(Map.fetch!(offs, :yg))
            yg_elems = SymDim.mul(co_tot, np)
            yg_cnt = BufferPlan.to_mojo_int(SymDim.max_one(yg_elems))
            nco_e = BufferPlan.to_mojo_int(SymDim.mul(n, co_tot))

            {
              [
                "        var _gryg_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{yg_off}).unsafe_bitcast[#{sc}](), #{yg_cnt}, owning=False)"
              ],
              "_gryg_#{st.id}",
              [
                "        var _grsx_#{st.id} = ((#{p_e}) + 255) // 256",
                "        var _grsy_#{st.id} = min(#{nco_e}, 65535)",
                "        ctx[].enqueue_function[_dfm_gpu_conv_grp_scatter[#{dt}]](_gryg_#{st.id}, #{y_nchw_buf}, Int64(0), Int64(#{n_e}), Int64(#{co_tot}), Int64(#{p_e}), grid_dim=(_grsx_#{st.id}, _grsy_#{st.id}), block_dim=256)"
              ]
            }
          else
            {[], y_nchw_buf, []}
          end

        bmm =
          emit_gpu_conv_bmm_call(
            "#{st.id}_grp",
            st.type,
            k_oihw_buf,
            "_grcol_#{st.id}",
            gemm_dst,
            fg,
            co_g,
            np,
            k_dim_g,
            false,
            apple_fb?,
            allow_tf32?,
            "        "
          )

        [
          "        var _grcol_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{col_off}).unsafe_bitcast[#{sc}](), #{col_cnt}, owning=False)",
          "        ctx[].enqueue_function[_dfm_gpu_conv_grp_im2col[#{dt}]](#{x_nchw_buf}, _grcol_#{st.id}, Int64(0), Int64(#{n_e}), Int64(#{ci_tot}), Int32(#{hin_e}), Int32(#{win_e}), Int32(#{r}), Int32(#{s}), Int32(#{oh_e}), Int32(#{ow_e}), Int32(#{info.sh}), Int32(#{info.sw}), Int32(#{info.ph}), Int32(#{info.pw}), Int32(#{info.dh}), Int32(#{info.dw}), grid_dim=#{g_expr}, block_dim=(32, 8))"
        ] ++ yg_decl ++ [bmm] ++ scatter_lines
      else
        col_elems = SymDim.mul(rows_tot, out_hw)
        col_cnt = BufferPlan.to_mojo_int(SymDim.max_one(col_elems))
        y_sl_elems = SymDim.mul(co_tot, out_hw)
        y_sl_cnt = BufferPlan.to_mojo_int(SymDim.max_one(y_sl_elems))
        y_sl_bytes = BufferPlan.to_mojo_int(SymDim.mul(y_sl_elems, bw))
        gx_e = BufferPlan.to_mojo_int(SymDim.ceil_div(info.ow, 32))
        gy_e = BufferPlan.to_mojo_int(SymDim.ceil_div(info.oh, 8))
        g_expr = "(#{gx_e}, min(#{gy_e}, 65535), min(#{ci_tot}, 65535))"

        bmm =
          emit_gpu_conv_bmm_call(
            "#{st.id}_grp",
            st.type,
            k_oihw_buf,
            "_grcol_#{st.id}",
            "_gry_sl_#{st.id}",
            fg,
            co_g,
            out_hw,
            k_dim_g,
            false,
            apple_fb?,
            allow_tf32?,
            "            "
          )

        [
          "        var _grcol_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{col_off}).unsafe_bitcast[#{sc}](), #{col_cnt}, owning=False)",
          "        var _gryb_#{st.id} = Int(#{y_nchw_buf}.unsafe_ptr())",
          "        for _grn_#{st.id} in range(#{n_e}):",
          "            ctx[].enqueue_function[_dfm_gpu_conv_grp_im2col[#{dt}]](#{x_nchw_buf}, _grcol_#{st.id}, Int64(_grn_#{st.id}), Int64(1), Int64(#{ci_tot}), Int32(#{hin_e}), Int32(#{win_e}), Int32(#{r}), Int32(#{s}), Int32(#{oh_e}), Int32(#{ow_e}), Int32(#{info.sh}), Int32(#{info.sw}), Int32(#{info.ph}), Int32(#{info.pw}), Int32(#{info.dh}), Int32(#{info.dw}), grid_dim=#{g_expr}, block_dim=(32, 8))",
          "            var _gry_sl_#{st.id} = DeviceBuffer[#{dt}](ctx[], Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_gryb_#{st.id} + _grn_#{st.id} * #{y_sl_bytes}), #{y_sl_cnt}, owning=False)",
          bmm
        ]
      end

    launch =
      (x_pre ++ k_pre ++ y_decl ++ core_lines ++ y_post)
      |> Enum.join("\n")
      |> guard_launch_or_zero(
        [n, co_tot, info.oh, info.ow],
        [ci_tot, info.h_in, info.w_in],
        st.out_node,
        st.size,
        st.type
      )

    {"", launch}
  end

  defp emit_gpu_conv_implicit_gemm(
         st,
         info,
         scratch,
         %{apple_fb?: apple_fb?, allow_tf32?: allow_tf32?}
       ) do
    dt = Types.mojo_dtype(st.type)
    sc = Types.mojo_scalar(st.type)
    bw = Types.byte_width(st.type)
    offs = Map.get(scratch.conv_offsets, st.id, %{})
    n = info.n_out
    ci = info.c_in
    co = info.c_out
    r = info.r
    s = info.s
    k_dim = info.k_dim
    x_tot = BufferPlan.to_mojo_int(SymDim.max_one(Types.shape_size(st.input_shape)))
    k_tot = BufferPlan.to_mojo_int(SymDim.max_one(Types.shape_size(st.kernel_shape)))
    y_tot = BufferPlan.to_mojo_int(SymDim.max_one(st.size))
    n_out_hw = SymDim.mul(n, info.out_hw)

    {x_pre, x_nhwc_buf} =
      if info.in_nchw? do
        x_off = BufferPlan.to_mojo_int(Map.fetch!(offs, :x))

        lines = [
          "        var _cx_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{x_off}).unsafe_bitcast[#{sc}](), #{x_tot}, owning=False)",
          emit_tiled_transpose_launch(st.type, "d_#{st.input}", "_cx_#{st.id}", n, ci, info.in_hw)
        ]

        {lines, "_cx_#{st.id}"}
      else
        {[], "d_#{st.input}"}
      end

    {y_decl, y_nhwc_buf, y_post} =
      if info.out_nchw? do
        y_off = BufferPlan.to_mojo_int(Map.fetch!(offs, :y))

        {
          [
            "        var _cy_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{y_off}).unsafe_bitcast[#{sc}](), #{y_tot}, owning=False)"
          ],
          "_cy_#{st.id}",
          [
            emit_tiled_transpose_launch(
              st.type,
              "_cy_#{st.id}",
              "d_#{st.out_node}",
              n,
              info.out_hw,
              co
            )
          ]
        }
      else
        {[], "d_#{st.out_node}", []}
      end

    k_off =
      if info.needs_k_scratch?,
        do: BufferPlan.to_mojo_int(Map.fetch!(offs, :k)),
        else: "0"

    make_ohwi_k = fn ind ->
      if info.needs_k_scratch? do
        k_decl =
          "#{ind}var _ck_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{k_off}).unsafe_bitcast[#{sc}](), #{k_tot}, owning=False)"

        k_prep =
          emit_ker_to_ohwi_prep(
            st.id,
            st.type,
            "d_#{st.kernel}",
            "_ck_#{st.id}",
            info.ker_layout,
            co,
            ci,
            r,
            s,
            ind
          )

        {k_decl <> "\n" <> k_prep, "_ck_#{st.id}"}
      else
        {"", "d_#{st.kernel}"}
      end
    end

    h_in_e = BufferPlan.to_mojo_int(info.h_in)
    w_in_e = BufferPlan.to_mojo_int(info.w_in)
    oh_e = BufferPlan.to_mojo_int(info.oh)
    ow_e = BufferPlan.to_mojo_int(info.ow)
    col_off = BufferPlan.to_mojo_int(Map.fetch!(offs, :col))
    max_vec = max(1, div(16, bw))

    vec_w =
      cond do
        is_integer(ci) and rem(ci, max_vec) == 0 -> max_vec
        is_integer(ci) and rem(ci, 4) == 0 -> 4
        is_integer(ci) and rem(ci, 2) == 0 -> 2
        true -> 1
      end

    aln = vec_align(st.type, vec_w)

    im2col_grid = fn n_cnt_e, ind ->
      [
        "#{ind}var _cth_#{st.id} = (#{BufferPlan.to_mojo_int(ci)}) // #{vec_w}",
        "#{ind}var _bdx_#{st.id} = _cth_#{st.id} if _cth_#{st.id} < 128 else 128",
        "#{ind}if _bdx_#{st.id} < 1: _bdx_#{st.id} = 1",
        "#{ind}var _gdx_#{st.id} = (_cth_#{st.id} + _bdx_#{st.id} - 1) // _bdx_#{st.id}",
        "#{ind}var _bdy_cap_#{st.id} = 128 // _bdx_#{st.id}",
        "#{ind}var _ow_i_#{st.id} = #{ow_e}",
        "#{ind}var _bdy_#{st.id} = _bdy_cap_#{st.id} if _bdy_cap_#{st.id} < _ow_i_#{st.id} else _ow_i_#{st.id}",
        "#{ind}if _bdy_#{st.id} < 1: _bdy_#{st.id} = 1",
        "#{ind}var _gdy_#{st.id} = (_ow_i_#{st.id} + _bdy_#{st.id} - 1) // _bdy_#{st.id}",
        "#{ind}if _gdy_#{st.id} > 65535: _gdy_#{st.id} = 65535",
        "#{ind}var _gdz_#{st.id} = (#{n_cnt_e}) * (#{oh_e})",
        "#{ind}if _gdz_#{st.id} > 65535: _gdz_#{st.id} = 65535"
      ]
    end

    make_im2col_core = fn ohwi_k_buf, ind ->
      if info.col_batched? do
        m_all = SymDim.mul(n, info.out_hw)
        col_elems = SymDim.mul(m_all, k_dim)
        col_cnt = BufferPlan.to_mojo_int(SymDim.max_one(col_elems))
        n_e = BufferPlan.to_mojo_int(n)

        [
          "#{ind}var _ccol_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{col_off}).unsafe_bitcast[#{sc}](), #{col_cnt}, owning=False)"
        ] ++
          im2col_grid.(n_e, ind) ++
          [
            "#{ind}ctx[].enqueue_function[_dfm_gpu_conv_nhwc_im2col[#{dt}, #{vec_w}, #{aln}]](#{x_nhwc_buf}, _ccol_#{st.id}, Int32(0), Int32(#{n_e}), Int32(#{h_in_e}), Int32(#{w_in_e}), Int32(#{BufferPlan.to_mojo_int(ci)}), Int32(#{r}), Int32(#{s}), Int32(#{oh_e}), Int32(#{ow_e}), Int32(#{info.sh}), Int32(#{info.sw}), Int32(#{info.ph}), Int32(#{info.pw}), Int32(#{info.dh}), Int32(#{info.dw}), grid_dim=(_gdx_#{st.id}, _gdy_#{st.id}, _gdz_#{st.id}), block_dim=(_bdx_#{st.id}, _bdy_#{st.id}))",
            emit_gpu_conv_matmul_call(
              "#{st.id}_im2col",
              st.type,
              "_ccol_#{st.id}",
              ohwi_k_buf,
              y_nhwc_buf,
              m_all,
              co,
              k_dim,
              true,
              apple_fb?,
              allow_tf32?,
              ind
            )
          ]
      else
        col_elems = SymDim.mul(info.out_hw, k_dim)
        col_cnt = BufferPlan.to_mojo_int(SymDim.max_one(col_elems))
        y_slice_elems = SymDim.mul(info.out_hw, co)
        y_slice_cnt = BufferPlan.to_mojo_int(SymDim.max_one(y_slice_elems))
        y_slice_bytes = BufferPlan.to_mojo_int(SymDim.mul(y_slice_elems, bw))

        [
          "#{ind}var _ccol_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{col_off}).unsafe_bitcast[#{sc}](), #{col_cnt}, owning=False)",
          "#{ind}var _cyb_#{st.id} = Int(#{y_nhwc_buf}.unsafe_ptr())"
        ] ++
          im2col_grid.("1", ind) ++
          [
            "#{ind}for _cn_#{st.id} in range(#{BufferPlan.to_mojo_int(n)}):",
            "#{ind}    ctx[].enqueue_function[_dfm_gpu_conv_nhwc_im2col[#{dt}, #{vec_w}, #{aln}]](#{x_nhwc_buf}, _ccol_#{st.id}, Int32(_cn_#{st.id}), Int32(1), Int32(#{h_in_e}), Int32(#{w_in_e}), Int32(#{BufferPlan.to_mojo_int(ci)}), Int32(#{r}), Int32(#{s}), Int32(#{oh_e}), Int32(#{ow_e}), Int32(#{info.sh}), Int32(#{info.sw}), Int32(#{info.ph}), Int32(#{info.pw}), Int32(#{info.dh}), Int32(#{info.dw}), grid_dim=(_gdx_#{st.id}, _gdy_#{st.id}, _gdz_#{st.id}), block_dim=(_bdx_#{st.id}, _bdy_#{st.id}))",
            "#{ind}    var _cy_sl_#{st.id} = DeviceBuffer[#{dt}](ctx[], Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_cyb_#{st.id} + _cn_#{st.id} * #{y_slice_bytes}), #{y_slice_cnt}, owning=False)",
            emit_gpu_conv_matmul_call(
              "#{st.id}_im2col",
              st.type,
              "_ccol_#{st.id}",
              ohwi_k_buf,
              "_cy_sl_#{st.id}",
              info.out_hw,
              co,
              k_dim,
              true,
              apple_fb?,
              allow_tf32?,
              ind <> "    "
            )
          ]
      end
    end

    dispatch_block =
      if info.can_apple_conv2d? do
        {ohwi_k_prep, ohwi_k_buf} = make_ohwi_k.("            ")
        im2col_core_lines = make_im2col_core.(ohwi_k_buf, "            ")

        """
                comptime if #{arch_is_apple_expr()}:
        #{if ohwi_k_prep != "", do: ohwi_k_prep <> "\n", else: ""}            var _cp_#{st.id} = ConvIm2colParams(Int32(#{h_in_e}), Int32(#{w_in_e}), Int32(#{ci}), Int32(#{r}), Int32(#{s}), Int32(#{oh_e}), Int32(#{ow_e}), Int32(#{info.ph}), Int32(#{info.pw}), Int32(#{info.sh}), Int32(#{info.sw}))
                    var _ctx_#{st.id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(#{x_nhwc_buf}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major([n, info.h_in, info.w_in, ci])})
                    var _ctk_#{st.id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(#{ohwi_k_buf}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major([co, k_dim])})
                    var _cty_#{st.id} = TileTensor(#{y_nhwc_buf}, #{BufferPlan.to_mojo_row_major([n_out_hw, co])})
                    enqueue_apple_conv2d[in_type=#{dt}, c_type=#{dt}](_cty_#{st.id}, _ctx_#{st.id}, _ctk_#{st.id}, _cp_#{st.id}, ctx[])
                else:
        #{if ohwi_k_prep != "", do: ohwi_k_prep <> "\n", else: ""}#{Enum.join(im2col_core_lines, "\n")}
        """
        |> String.trim_trailing()
      else
        {ohwi_k_prep, ohwi_k_buf} = make_ohwi_k.("        ")
        im2col_core_lines = make_im2col_core.(ohwi_k_buf, "        ")

        ([ohwi_k_prep] ++ im2col_core_lines)
        |> Enum.reject(&(&1 == ""))
        |> Enum.join("\n")
      end

    launch =
      (x_pre ++ y_decl ++ [dispatch_block] ++ y_post)
      |> Enum.join("\n")
      |> guard_launch_or_zero(
        [n, co, info.oh, info.ow],
        [ci, info.h_in, info.w_in],
        st.out_node,
        st.size,
        st.type
      )

    {"", launch}
  end

  defp emit_gpu_conv_apple_fb_im2col(st, info, scratch) do
    dt = Types.mojo_dtype(st.type)
    sc = Types.mojo_scalar(st.type)
    bw = Types.byte_width(st.type)
    offs = Map.get(scratch.conv_offsets, st.id, %{})
    n = info.n_out
    ci = info.c_in
    co = info.c_out
    r = info.r
    s = info.s
    k_dim = info.k_dim
    x_tot = BufferPlan.to_mojo_int(SymDim.max_one(Types.shape_size(st.input_shape)))
    k_tot = BufferPlan.to_mojo_int(SymDim.max_one(Types.shape_size(st.kernel_shape)))
    y_tot = BufferPlan.to_mojo_int(SymDim.max_one(st.size))
    h_in_e = BufferPlan.to_mojo_int(info.h_in)
    w_in_e = BufferPlan.to_mojo_int(info.w_in)
    oh_e = BufferPlan.to_mojo_int(info.oh)
    ow_e = BufferPlan.to_mojo_int(info.ow)

    {x_pre, x_nhwc_buf} =
      if info.in_nchw? do
        x_off = BufferPlan.to_mojo_int(Map.fetch!(offs, :x))

        lines = [
          "        var _cx_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{x_off}).unsafe_bitcast[#{sc}](), #{x_tot}, owning=False)",
          emit_tiled_transpose_launch(st.type, "d_#{st.input}", "_cx_#{st.id}", n, ci, info.in_hw)
        ]

        {lines, "_cx_#{st.id}"}
      else
        {[], "d_#{st.input}"}
      end

    {k_pre, k_ohwi_buf} =
      if info.needs_k_scratch? do
        k_off = BufferPlan.to_mojo_int(Map.fetch!(offs, :k))

        lines = [
          "        var _ck_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{k_off}).unsafe_bitcast[#{sc}](), #{k_tot}, owning=False)",
          emit_ker_to_ohwi_prep(
            st.id,
            st.type,
            "d_#{st.kernel}",
            "_ck_#{st.id}",
            info.ker_layout,
            co,
            ci,
            r,
            s,
            "        "
          )
        ]

        {lines, "_ck_#{st.id}"}
      else
        {[], "d_#{st.kernel}"}
      end

    {y_decl, y_nhwc_buf, y_post} =
      if info.out_nchw? do
        y_off = BufferPlan.to_mojo_int(Map.fetch!(offs, :y))

        {
          [
            "        var _cy_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{y_off}).unsafe_bitcast[#{sc}](), #{y_tot}, owning=False)"
          ],
          "_cy_#{st.id}",
          [
            emit_tiled_transpose_launch(
              st.type,
              "_cy_#{st.id}",
              "d_#{st.out_node}",
              n,
              info.out_hw,
              co
            )
          ]
        }
      else
        {[], "d_#{st.out_node}", []}
      end

    col_off = BufferPlan.to_mojo_int(Map.fetch!(offs, :col))
    max_vec = max(1, div(16, bw))

    vec_w =
      cond do
        is_integer(ci) and rem(ci, max_vec) == 0 -> max_vec
        is_integer(ci) and rem(ci, 4) == 0 -> 4
        is_integer(ci) and rem(ci, 2) == 0 -> 2
        true -> 1
      end

    aln = vec_align(st.type, vec_w)

    im2col_grid_setup = fn n_cnt_e, ind ->
      [
        "#{ind}var _cth_#{st.id} = (#{BufferPlan.to_mojo_int(ci)}) // #{vec_w}",
        "#{ind}var _bdx_#{st.id} = _cth_#{st.id} if _cth_#{st.id} < 128 else 128",
        "#{ind}if _bdx_#{st.id} < 1: _bdx_#{st.id} = 1",
        "#{ind}var _gdx_#{st.id} = (_cth_#{st.id} + _bdx_#{st.id} - 1) // _bdx_#{st.id}",
        "#{ind}var _bdy_cap_#{st.id} = 128 // _bdx_#{st.id}",
        "#{ind}var _ow_i_#{st.id} = #{ow_e}",
        "#{ind}var _bdy_#{st.id} = _bdy_cap_#{st.id} if _bdy_cap_#{st.id} < _ow_i_#{st.id} else _ow_i_#{st.id}",
        "#{ind}if _bdy_#{st.id} < 1: _bdy_#{st.id} = 1",
        "#{ind}var _gdy_#{st.id} = (_ow_i_#{st.id} + _bdy_#{st.id} - 1) // _bdy_#{st.id}",
        "#{ind}if _gdy_#{st.id} > 65535: _gdy_#{st.id} = 65535",
        "#{ind}var _gdz_#{st.id} = (#{n_cnt_e}) * (#{oh_e})",
        "#{ind}if _gdz_#{st.id} > 65535: _gdz_#{st.id} = 65535"
      ]
    end

    core_lines =
      if info.col_batched? do
        m_all = SymDim.mul(n, info.out_hw)
        col_elems = SymDim.mul(m_all, k_dim)
        col_cnt = BufferPlan.to_mojo_int(SymDim.max_one(col_elems))
        n_e = BufferPlan.to_mojo_int(n)

        mm =
          emit_apple_fallback_matmul_call(
            "#{st.id}_im2col",
            dt,
            sc,
            "_ccol_#{st.id}",
            k_ohwi_buf,
            y_nhwc_buf,
            m_all,
            co,
            k_dim,
            true,
            "        "
          )

        [
          "        var _ccol_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{col_off}).unsafe_bitcast[#{sc}](), #{col_cnt}, owning=False)"
        ] ++
          im2col_grid_setup.(n_e, "        ") ++
          [
            "        ctx[].enqueue_function[_dfm_gpu_conv_nhwc_im2col[#{dt}, #{vec_w}, #{aln}]](#{x_nhwc_buf}, _ccol_#{st.id}, Int32(0), Int32(#{n_e}), Int32(#{h_in_e}), Int32(#{w_in_e}), Int32(#{BufferPlan.to_mojo_int(ci)}), Int32(#{r}), Int32(#{s}), Int32(#{oh_e}), Int32(#{ow_e}), Int32(#{info.sh}), Int32(#{info.sw}), Int32(#{info.ph}), Int32(#{info.pw}), Int32(#{info.dh}), Int32(#{info.dw}), grid_dim=(_gdx_#{st.id}, _gdy_#{st.id}, _gdz_#{st.id}), block_dim=(_bdx_#{st.id}, _bdy_#{st.id}))",
            mm
          ]
      else
        col_elems = SymDim.mul(info.out_hw, k_dim)
        col_cnt = BufferPlan.to_mojo_int(SymDim.max_one(col_elems))
        y_slice_elems = SymDim.mul(info.out_hw, co)
        y_slice_cnt = BufferPlan.to_mojo_int(SymDim.max_one(y_slice_elems))
        y_slice_bytes = BufferPlan.to_mojo_int(SymDim.mul(y_slice_elems, bw))

        mm =
          emit_apple_fallback_matmul_call(
            "#{st.id}_im2col",
            dt,
            sc,
            "_ccol_#{st.id}",
            k_ohwi_buf,
            "_cy_sl_#{st.id}",
            info.out_hw,
            co,
            k_dim,
            true,
            "            "
          )

        [
          "        var _ccol_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{col_off}).unsafe_bitcast[#{sc}](), #{col_cnt}, owning=False)",
          "        var _cyb_#{st.id} = Int(#{y_nhwc_buf}.unsafe_ptr())"
        ] ++
          im2col_grid_setup.("1", "        ") ++
          [
            "        for _cn_#{st.id} in range(#{BufferPlan.to_mojo_int(n)}):",
            "            ctx[].enqueue_function[_dfm_gpu_conv_nhwc_im2col[#{dt}, #{vec_w}, #{aln}]](#{x_nhwc_buf}, _ccol_#{st.id}, Int32(_cn_#{st.id}), Int32(1), Int32(#{h_in_e}), Int32(#{w_in_e}), Int32(#{BufferPlan.to_mojo_int(ci)}), Int32(#{r}), Int32(#{s}), Int32(#{oh_e}), Int32(#{ow_e}), Int32(#{info.sh}), Int32(#{info.sw}), Int32(#{info.ph}), Int32(#{info.pw}), Int32(#{info.dh}), Int32(#{info.dw}), grid_dim=(_gdx_#{st.id}, _gdy_#{st.id}, _gdz_#{st.id}), block_dim=(_bdx_#{st.id}, _bdy_#{st.id}))",
            "            var _cy_sl_#{st.id} = DeviceBuffer[#{dt}](ctx[], Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_cyb_#{st.id} + _cn_#{st.id} * #{y_slice_bytes}), #{y_slice_cnt}, owning=False)",
            mm
          ]
      end

    launch =
      (x_pre ++ k_pre ++ y_decl ++ core_lines ++ y_post)
      |> Enum.join("\n")
      |> guard_launch_or_zero(
        [n, co, info.oh, info.ow],
        [ci, info.h_in, info.w_in],
        st.out_node,
        st.size,
        st.type
      )

    {"", launch}
  end

  defp emit_gpu_conv_fallback(st) do
    kname = "_gpu_stage_#{st.id}"
    in_sc = Types.mojo_scalar(st.input_type)
    ker_sc = Types.mojo_scalar(st.kernel_type)
    out_sc = Types.mojo_scalar(st.type)

    acc_type =
      if st.type in [{:f, 16}, {:bf, 16}], do: {:f, 32}, else: Types.compute_type(st.type)

    zero = Types.format_literal(0, acc_type)

    in_dims = Tuple.to_list(st.input_shape)
    ker_dims = Tuple.to_list(st.kernel_shape)
    out_dims = Tuple.to_list(st.out_shape)
    in_strides = Types.row_major_strides(st.input_shape)
    ker_strides = Types.row_major_strides(st.kernel_shape)
    out_strides = Types.row_major_strides(st.out_shape)
    rank = length(out_dims)
    spatial = rank - 2

    [in_n_ax, in_c_ax | in_sp_axes] = st.input_permutation
    [ker_o_ax, ker_i_ax | ker_sp_axes] = st.kernel_permutation
    [out_n_ax, out_c_ax | out_sp_axes] = st.output_permutation

    c_out = Enum.at(ker_dims, ker_o_ax)
    c_in_g = Enum.at(ker_dims, ker_i_ax)
    n_out = Enum.at(out_dims, out_n_ax)
    ker_sp_dims = Enum.map(ker_sp_axes, &Enum.at(ker_dims, &1))
    ker_sp_strides = Types.row_major_strides(List.to_tuple(ker_sp_dims))
    ker_sp_size = Enum.reduce(ker_sp_dims, 1, &SymDim.mul(&2, &1))

    fg = st.feature_group_size
    bg = st.batch_group_size

    n_out_coord = Ops.coord_expr("_o", out_n_ax, out_dims, out_strides)
    co_coord = Ops.coord_expr("_o", out_c_ax, out_dims, out_strides)

    group_lines =
      cond do
        bg > 1 ->
          [
            "        var _co_per_bg = #{BufferPlan.to_mojo_int(c_out)} // #{bg}",
            "        var _bg_idx = _co // _co_per_bg",
            "        var _n_in = _bg_idx * #{BufferPlan.to_mojo_int(n_out)} + _n_out",
            "        var _ci_base = 0"
          ]

        fg > 1 ->
          [
            "        var _co_per_fg = #{BufferPlan.to_mojo_int(c_out)} // #{fg}",
            "        var _fg_idx = _co // _co_per_fg",
            "        var _n_in = _n_out",
            "        var _ci_base = _fg_idx * #{BufferPlan.to_mojo_int(c_in_g)}"
          ]

        true ->
          [
            "        var _n_in = _n_out",
            "        var _ci_base = 0"
          ]
      end

    out_sp_decls =
      Enum.map(0..(spatial - 1)//1, fn d ->
        c = Ops.coord_expr("_o", Enum.at(out_sp_axes, d), out_dims, out_strides)
        stride = Enum.at(st.strides, d)
        {pad_lo, _pad_hi} = Enum.at(st.padding, d)
        "        var _ob_#{d} = (#{c}) * #{stride} - (#{pad_lo})"
      end)

    in_n_s = BufferPlan.to_mojo_int(Enum.at(in_strides, in_n_ax))
    in_c_s = BufferPlan.to_mojo_int(Enum.at(in_strides, in_c_ax))
    ker_o_s = BufferPlan.to_mojo_int(Enum.at(ker_strides, ker_o_ax))
    ker_i_s = BufferPlan.to_mojo_int(Enum.at(ker_strides, ker_i_ax))

    sp_loop_lines =
      Enum.flat_map(0..(spatial - 1)//1, fn d ->
        kc = Ops.coord_expr("_ks", d, ker_sp_dims, ker_sp_strides)
        kdil = Enum.at(st.kernel_dilation, d)
        idil = Enum.at(st.input_dilation, d)
        in_ax = Enum.at(in_sp_axes, d)
        ker_ax = Enum.at(ker_sp_axes, d)
        in_d = BufferPlan.to_mojo_int(Enum.at(in_dims, in_ax))
        in_s = BufferPlan.to_mojo_int(Enum.at(in_strides, in_ax))
        ker_s = BufferPlan.to_mojo_int(Enum.at(ker_strides, ker_ax))
        pos = if kdil == 1, do: "_ob_#{d} + _kc_#{d}", else: "_ob_#{d} + _kc_#{d} * #{kdil}"

        k_line = "            var _kc_#{d} = #{kc}"
        k_off = "            _k_sp += _kc_#{d} * #{ker_s}"

        if idil == 1 do
          [
            k_line,
            k_off,
            "            var _ip_#{d} = #{pos}",
            "            if _ip_#{d} < 0 or _ip_#{d} >= #{in_d}:",
            "                _in_b = False",
            "            else:",
            "                _i_sp += _ip_#{d} * #{in_s}"
          ]
        else
          [
            k_line,
            k_off,
            "            var _ip_#{d} = #{pos}",
            "            if _ip_#{d} < 0 or (_ip_#{d} % #{idil}) != 0 or (_ip_#{d} // #{idil}) >= #{in_d}:",
            "                _in_b = False",
            "            else:",
            "                _i_sp += (_ip_#{d} // #{idil}) * #{in_s}"
          ]
        end
      end)

    in_val =
      Types.cast_expr(
        "b_in[unsafe_offset=_i_base + _i_sp + _ci_g * #{in_c_s}]",
        st.input_type,
        acc_type
      )

    ker_val =
      Types.cast_expr(
        "b_ker[unsafe_offset=_k_base + _k_sp + _ci_g * #{ker_i_s}]",
        st.kernel_type,
        acc_type
      )

    out_val = Types.cast_expr("_acc", acc_type, st.type)

    body =
      ([
         "    var _o = Int(block_idx.x * block_dim.x + thread_idx.x)",
         "    if _o < #{BufferPlan.to_mojo_int(st.size)}:",
         "        var _n_out = #{n_out_coord}",
         "        var _co = #{co_coord}"
       ] ++
         group_lines ++
         out_sp_decls ++
         [
           "        var _i_base = _n_in * #{in_n_s} + _ci_base * #{in_c_s}",
           "        var _k_base = _co * #{ker_o_s}",
           "        var _acc = #{zero}",
           "        for _ks in range(#{BufferPlan.to_mojo_int(ker_sp_size)}):",
           "            var _in_b = True",
           "            var _i_sp = 0",
           "            var _k_sp = 0"
         ] ++
         sp_loop_lines ++
         [
           "            if _in_b:",
           "                for _ci_g in range(#{BufferPlan.to_mojo_int(c_in_g)}):",
           "                    _acc = _acc + #{in_val} * #{ker_val}",
           "        b_out[unsafe_offset=_o] = #{out_val}"
         ])
      |> Enum.join("\n")

    {params, call_args} =
      with_dim_params(
        [
          "    b_in: Pointer[#{in_sc}, MutAnyOrigin],",
          "    b_ker: Pointer[#{ker_sc}, MutAnyOrigin],",
          "    b_out: Pointer[#{out_sc}, MutAnyOrigin],"
        ],
        [
          dev_arg(st.input, st.input_type),
          dev_arg(st.kernel, st.kernel_type),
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
end
