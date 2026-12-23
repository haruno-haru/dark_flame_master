defmodule DarkFlameMaster.Codegen.GPU.Norm do
  @moduledoc false

  alias DarkFlameMaster.{BufferPlan, SymDim, Types}
  alias DarkFlameMaster.Codegen.Ops

  import DarkFlameMaster.Codegen.GPU.Common

  @doc false
  def emit_gpu_rms_norm(st) do
    kname = "_gpu_stage_#{st.id}"
    rows = st.rows
    cols = st.cols
    cols_e = BufferPlan.to_mojo_int(cols)
    in_type = Map.get(st, :input_type, st.type)
    gamma_type = Map.get(st, :gamma_type, st.type)
    gamma_shift = Map.get(st, :gamma_shift, 0.0)
    in_sc = Types.mojo_scalar(in_type)
    gamma_sc = Types.mojo_scalar(gamma_type)
    out_sc = Types.mojo_scalar(st.type)
    denom_lit = Types.format_literal(st.denom, {:f, 32})
    eps_lit = Types.format_literal(st.eps, {:f, 32})

    {base_params, base_args} =
      if st.gamma do
        {[
           "    b_in: Pointer[#{in_sc}, MutAnyOrigin],",
           "    b_gamma: Pointer[#{gamma_sc}, MutAnyOrigin],",
           "    b_out: Pointer[#{out_sc}, MutAnyOrigin],"
         ], ["d_#{st.input}", "d_#{st.gamma}", "d_#{st.out_node}"]}
      else
        {[
           "    b_in: Pointer[#{in_sc}, MutAnyOrigin],",
           "    b_out: Pointer[#{out_sc}, MutAnyOrigin],"
         ], ["d_#{st.input}", "d_#{st.out_node}"]}
      end

    cast_before_gamma? =
      Map.get(st, :cast_before_gamma?, false) and st.type in [{:f, 16}, {:bf, 16}]

    gamma_shift_type = Map.get(st, :gamma_shift_type, st.type)
    round_shift? = gamma_shift != 0.0 and gamma_shift_type in [{:f, 16}, {:bf, 16}]

    apply_shift_vec4 = fn g_expr ->
      shifted =
        if gamma_shift != 0.0,
          do: "(#{g_expr} + #{Types.format_literal(gamma_shift, {:f, 32})})",
          else: g_expr

      if round_shift? do
        "(#{f32_to_out(shifted, gamma_shift_type)}).cast[DType.float32]()"
      else
        shifted
      end
    end

    apply_shift_scalar = fn g_expr ->
      shifted =
        if gamma_shift != 0.0,
          do: "(#{g_expr} + #{Types.format_literal(gamma_shift, {:f, 32})})",
          else: g_expr

      if round_shift? do
        "(#{f32_to_out(shifted, gamma_shift_type)}).cast[DType.float32]()"
      else
        shifted
      end
    end

    scale_vec4 = fn v_expr, col_expr ->
      norm_expr =
        if st.gamma != nil and cast_before_gamma? do
          "(#{f32_to_out("(#{v_expr}) * _inv_rms", st.type)}).cast[DType.float32]()"
        else
          "((#{v_expr}) * _inv_rms)"
        end

      res =
        if st.gamma do
          g = apply_shift_vec4.(f32_load_vec4("b_gamma", col_expr, gamma_type))
          "#{norm_expr} * #{g}"
        else
          norm_expr
        end

      f32_to_out(res, st.type)
    end

    scale_scalar = fn v_expr, col_expr ->
      norm_expr =
        if st.gamma != nil and cast_before_gamma? do
          "(#{f32_to_out("(#{v_expr}) * _inv_rms", st.type)}).cast[DType.float32]()"
        else
          "((#{v_expr}) * _inv_rms)"
        end

      res =
        if st.gamma do
          g = apply_shift_scalar.(f32_load_scalar("b_gamma", col_expr, gamma_type))
          "#{norm_expr} * #{g}"
        else
          norm_expr
        end

      f32_to_out(res, st.type)
    end

    sq_red = emit_gpu_warp_reduce_sum("_sq", "0", "_sq_tot")

    cond do
      SymDim.static_int?(cols) and rem(cols, 4) == 0 and cols <= 1024 ->
        tpb = max(64, next_pow2(div(cols, 4)))

        body =
          """
              comptime _NWARPS = #{tpb} // WARP_SIZE
              var _row = Int(block_idx.x)
              var _tid = Int(thread_idx.x)
              var _lane = _tid % WARP_SIZE
              var _wid = _tid // WARP_SIZE
              var _base = _row * #{cols}
              var _col = _tid * 4
              var _smem = stack_allocation[_NWARPS, Float32, address_space=AddressSpace.shared]()
              var _v = SIMD[DType.float32, 4](0.0)
              var _sq = Float32(0.0)
              if _col < #{cols}:
                  _v = #{f32_load_vec4("b_in", "_base + _col", in_type)}
                  _sq = (_v * _v).reduce_add()
          #{sq_red}
              var _inv_rms = rsqrt(_sq_tot / #{denom_lit} + #{eps_lit})
              if _col < #{cols}:
                  #{emit_vec_store("b_out", "_base + _col", scale_vec4.("_v", "_col"), st.type, 4)}
          """
          |> String.trim_trailing()

        {params, call_args} = with_dim_params(base_params, base_args, body)

        kernel =
          """
          def #{kname}(
          #{Enum.join(params, "\n")}
          ):
          #{body}
          """
          |> String.trim_trailing()

        launch =
          "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{BufferPlan.to_mojo_int(rows)}, block_dim=#{tpb})"
          |> guard_launch([rows])

        {kernel, launch}

      SymDim.static_int?(cols) and rem(cols, 4) == 0 and cols <= 2048 ->
        tpb = 256

        body =
          """
              comptime _NWARPS = #{tpb} // WARP_SIZE
              var _row = Int(block_idx.x)
              var _tid = Int(thread_idx.x)
              var _lane = _tid % WARP_SIZE
              var _wid = _tid // WARP_SIZE
              var _base = _row * #{cols}
              var _c0 = _tid * 4
              var _c1 = _c0 + #{tpb * 4}
              var _smem = stack_allocation[_NWARPS, Float32, address_space=AddressSpace.shared]()
              var _v0 = SIMD[DType.float32, 4](0.0)
              var _v1 = SIMD[DType.float32, 4](0.0)
              var _sq = Float32(0.0)
              if _c0 < #{cols}:
                  _v0 = #{f32_load_vec4("b_in", "_base + _c0", in_type)}
                  _sq += (_v0 * _v0).reduce_add()
              if _c1 < #{cols}:
                  _v1 = #{f32_load_vec4("b_in", "_base + _c1", in_type)}
                  _sq += (_v1 * _v1).reduce_add()
          #{sq_red}
              var _inv_rms = rsqrt(_sq_tot / #{denom_lit} + #{eps_lit})
              if _c0 < #{cols}:
                  #{emit_vec_store("b_out", "_base + _c0", scale_vec4.("_v0", "_c0"), st.type, 4)}
              if _c1 < #{cols}:
                  #{emit_vec_store("b_out", "_base + _c1", scale_vec4.("_v1", "_c1"), st.type, 4)}
          """
          |> String.trim_trailing()

        {params, call_args} = with_dim_params(base_params, base_args, body)

        kernel =
          """
          def #{kname}(
          #{Enum.join(params, "\n")}
          ):
          #{body}
          """
          |> String.trim_trailing()

        launch =
          "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{BufferPlan.to_mojo_int(rows)}, block_dim=#{tpb})"
          |> guard_launch([rows])

        {kernel, launch}

      SymDim.static_int?(cols) and rem(cols, 4) == 0 and cols <= 8192 ->
        tpb = if cols <= 4096, do: 256, else: 512
        stride = tpb * 4

        body =
          """
              comptime _NWARPS = #{tpb} // WARP_SIZE
              var _row = Int(block_idx.x)
              var _tid = Int(thread_idx.x)
              var _lane = _tid % WARP_SIZE
              var _wid = _tid // WARP_SIZE
              var _base = _row * #{cols}
              var _c0 = _tid * 4
              var _c1 = _c0 + #{stride}
              var _c2 = _c0 + #{stride * 2}
              var _c3 = _c0 + #{stride * 3}
              var _smem = stack_allocation[_NWARPS, Float32, address_space=AddressSpace.shared]()
              var _v0 = SIMD[DType.float32, 4](0.0)
              var _v1 = SIMD[DType.float32, 4](0.0)
              var _v2 = SIMD[DType.float32, 4](0.0)
              var _v3 = SIMD[DType.float32, 4](0.0)
              var _sq = Float32(0.0)
              if _c0 < #{cols}:
                  _v0 = #{f32_load_vec4("b_in", "_base + _c0", in_type)}
                  _sq += (_v0 * _v0).reduce_add()
              if _c1 < #{cols}:
                  _v1 = #{f32_load_vec4("b_in", "_base + _c1", in_type)}
                  _sq += (_v1 * _v1).reduce_add()
              if _c2 < #{cols}:
                  _v2 = #{f32_load_vec4("b_in", "_base + _c2", in_type)}
                  _sq += (_v2 * _v2).reduce_add()
              if _c3 < #{cols}:
                  _v3 = #{f32_load_vec4("b_in", "_base + _c3", in_type)}
                  _sq += (_v3 * _v3).reduce_add()
          #{sq_red}
              var _inv_rms = rsqrt(_sq_tot / #{denom_lit} + #{eps_lit})
              if _c0 < #{cols}:
                  #{emit_vec_store("b_out", "_base + _c0", scale_vec4.("_v0", "_c0"), st.type, 4)}
              if _c1 < #{cols}:
                  #{emit_vec_store("b_out", "_base + _c1", scale_vec4.("_v1", "_c1"), st.type, 4)}
              if _c2 < #{cols}:
                  #{emit_vec_store("b_out", "_base + _c2", scale_vec4.("_v2", "_c2"), st.type, 4)}
              if _c3 < #{cols}:
                  #{emit_vec_store("b_out", "_base + _c3", scale_vec4.("_v3", "_c3"), st.type, 4)}
          """
          |> String.trim_trailing()

        {params, call_args} = with_dim_params(base_params, base_args, body)

        kernel =
          """
          def #{kname}(
          #{Enum.join(params, "\n")}
          ):
          #{body}
          """
          |> String.trim_trailing()

        launch =
          "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{BufferPlan.to_mojo_int(rows)}, block_dim=#{tpb})"
          |> guard_launch([rows])

        {kernel, launch}

      SymDim.static_int?(cols) and rem(cols, 4) == 0 ->
        tpb = 256

        body =
          """
              comptime _NWARPS = #{tpb} // WARP_SIZE
              var _row = Int(block_idx.x)
              var _tid = Int(thread_idx.x)
              var _lane = _tid % WARP_SIZE
              var _wid = _tid // WARP_SIZE
              var _base = _row * #{cols}
              var _smem = stack_allocation[_NWARPS, Float32, address_space=AddressSpace.shared]()
              var _sq = Float32(0.0)
              var _c = _tid * 4
              while _c < #{cols}:
                  var _v = #{f32_load_vec4("b_in", "_base + _c", in_type)}
                  _sq += (_v * _v).reduce_add()
                  _c += #{tpb * 4}
          #{sq_red}
              var _inv_rms = rsqrt(_sq_tot / #{denom_lit} + #{eps_lit})
              _c = _tid * 4
              while _c < #{cols}:
                  var _v = #{f32_load_vec4("b_in", "_base + _c", in_type)}
                  #{emit_vec_store("b_out", "_base + _c", scale_vec4.("_v", "_c"), st.type, 4)}
                  _c += #{tpb * 4}
          """
          |> String.trim_trailing()

        {params, call_args} = with_dim_params(base_params, base_args, body)

        kernel =
          """
          def #{kname}(
          #{Enum.join(params, "\n")}
          ):
          #{body}
          """
          |> String.trim_trailing()

        launch =
          "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{BufferPlan.to_mojo_int(rows)}, block_dim=#{tpb})"
          |> guard_launch([rows])

        {kernel, launch}

      true ->
        tpb = 256

        body =
          """
              comptime _NWARPS = #{tpb} // WARP_SIZE
              var _row = Int(block_idx.x)
              var _tid = Int(thread_idx.x)
              var _lane = _tid % WARP_SIZE
              var _wid = _tid // WARP_SIZE
              var _base = _row * #{cols_e}
              var _smem = stack_allocation[_NWARPS, Float32, address_space=AddressSpace.shared]()
              var _sq = Float32(0.0)
              var _c = _tid
              while _c < #{cols_e}:
                  var _v = #{f32_load_scalar("b_in", "_base + _c", in_type)}
                  _sq += _v * _v
                  _c += #{tpb}
          #{sq_red}
              var _inv_rms = rsqrt(_sq_tot / #{denom_lit} + #{eps_lit})
              _c = _tid
              while _c < #{cols_e}:
                  var _v = #{f32_load_scalar("b_in", "_base + _c", in_type)}
                  b_out[unsafe_offset=_base + _c] = #{scale_scalar.("_v", "_c")}
                  _c += #{tpb}
          """
          |> String.trim_trailing()

        {params, call_args} = with_dim_params(base_params, base_args, body)

        kernel =
          """
          def #{kname}(
          #{Enum.join(params, "\n")}
          ):
          #{body}
          """
          |> String.trim_trailing()

        launch =
          "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{BufferPlan.to_mojo_int(rows)}, block_dim=#{tpb})"
          |> guard_launch([rows, cols])

        {kernel, launch}
    end
  end

  defp ln_denom_f32_expr({:static, v}), do: Types.format_literal(v, {:f, 32})
  defp ln_denom_f32_expr({:sym, expr}), do: "Float32(#{BufferPlan.to_mojo_int(expr)})"

  defp emit_gpu_warp_reduce_sum(val_expr, slot_off, out_var) do
    """
        var _w_#{out_var} = warp_sum(#{val_expr})
        var #{out_var} = _w_#{out_var}
        comptime if _NWARPS > 1:
            if _lane == 0:
                _smem[unsafe_offset=#{slot_off} + _wid] = _w_#{out_var}
            barrier()
            #{out_var} = warp_sum(_smem[unsafe_offset=#{slot_off} + _lane] if _lane < _NWARPS else Float32(0.0))
    """
    |> String.trim_trailing()
  end

  @doc false
  def emit_gpu_layer_norm(st, all_nodes) do
    kname = "_gpu_stage_#{st.id}"
    rows = st.rows
    cols = st.cols
    cols_e = BufferPlan.to_mojo_int(cols)
    in_type = Map.get(st, :input_type, st.type)
    in_sc = Types.mojo_scalar(in_type)
    out_sc = Types.mojo_scalar(st.type)
    gamma_type = if st.gamma, do: Map.fetch!(all_nodes, st.gamma).type, else: nil
    beta_type = if st.beta, do: Map.fetch!(all_nodes, st.beta).type, else: nil
    denom_mean_e = ln_denom_f32_expr(st.denom_mean)
    denom_var_e = ln_denom_f32_expr(st.denom_var)
    eps_lit = Types.format_literal(st.eps, {:f, 32})

    base_params =
      ["    b_in: Pointer[#{in_sc}, MutAnyOrigin],"] ++
        if(st.gamma,
          do: ["    b_gamma: Pointer[#{Types.mojo_scalar(gamma_type)}, MutAnyOrigin],"],
          else: []
        ) ++
        if(st.beta,
          do: ["    b_beta: Pointer[#{Types.mojo_scalar(beta_type)}, MutAnyOrigin],"],
          else: []
        ) ++
        ["    b_out: Pointer[#{out_sc}, MutAnyOrigin],"]

    base_args =
      ["d_#{st.input}"] ++
        if(st.gamma, do: ["d_#{st.gamma}"], else: []) ++
        if(st.beta, do: ["d_#{st.beta}"], else: []) ++
        ["d_#{st.out_node}"]

    affine_vec4 = fn d_expr, col_expr ->
      s1 = "(#{d_expr}) * _inv_std"

      s2 =
        if st.gamma do
          "(#{s1}) * #{f32_load_vec4("b_gamma", col_expr, gamma_type)}"
        else
          s1
        end

      s3 =
        if st.beta do
          "(#{s2}) + #{f32_load_vec4("b_beta", col_expr, beta_type)}"
        else
          s2
        end

      f32_to_out(s3, st.type)
    end

    affine_scalar = fn d_expr, col_expr ->
      s1 = "(#{d_expr}) * _inv_std"

      s2 =
        if st.gamma do
          "(#{s1}) * #{f32_load_scalar("b_gamma", col_expr, gamma_type)}"
        else
          s1
        end

      s3 =
        if st.beta do
          "(#{s2}) + #{f32_load_scalar("b_beta", col_expr, beta_type)}"
        else
          s2
        end

      f32_to_out(s3, st.type)
    end

    sum_red = emit_gpu_warp_reduce_sum("_sum", "0", "_sum_tot")
    sq_red = emit_gpu_warp_reduce_sum("_sq", "_NWARPS", "_sq_tot")

    cond do
      SymDim.static_int?(cols) and rem(cols, 4) == 0 and cols <= 1024 ->
        tpb = max(64, next_pow2(div(cols, 4)))

        body =
          """
              comptime _NWARPS = #{tpb} // WARP_SIZE
              var _row = Int(block_idx.x)
              var _tid = Int(thread_idx.x)
              var _lane = _tid % WARP_SIZE
              var _wid = _tid // WARP_SIZE
              var _base = _row * #{cols}
              var _col = _tid * 4
              var _smem = stack_allocation[_NWARPS * 2, Float32, address_space=AddressSpace.shared]()
              var _v = SIMD[DType.float32, 4](0.0)
              var _sum = Float32(0.0)
              if _col < #{cols}:
                  _v = #{f32_load_vec4("b_in", "_base + _col", in_type)}
                  _sum = _v.reduce_add()
          #{sum_red}
              var _mean = _sum_tot / #{denom_mean_e}
              var _d = _v - _mean
              var _sq = Float32(0.0)
              if _col < #{cols}:
                  _sq = (_d * _d).reduce_add()
          #{sq_red}
              var _inv_std = rsqrt(_sq_tot / #{denom_var_e} + #{eps_lit})
              if _col < #{cols}:
                  #{emit_vec_store("b_out", "_base + _col", affine_vec4.("_d", "_col"), st.type, 4)}
          """
          |> String.trim_trailing()

        {params, call_args} = with_dim_params(base_params, base_args, body)

        kernel =
          """
          def #{kname}(
          #{Enum.join(params, "\n")}
          ):
          #{body}
          """
          |> String.trim_trailing()

        launch =
          "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{BufferPlan.to_mojo_int(rows)}, block_dim=#{tpb})"
          |> guard_launch([rows])

        {kernel, launch}

      SymDim.static_int?(cols) and rem(cols, 4) == 0 and cols <= 2048 ->
        tpb = 256

        body =
          """
              comptime _NWARPS = #{tpb} // WARP_SIZE
              var _row = Int(block_idx.x)
              var _tid = Int(thread_idx.x)
              var _lane = _tid % WARP_SIZE
              var _wid = _tid // WARP_SIZE
              var _base = _row * #{cols}
              var _c0 = _tid * 4
              var _c1 = _c0 + #{tpb * 4}
              var _smem = stack_allocation[_NWARPS * 2, Float32, address_space=AddressSpace.shared]()
              var _v0 = SIMD[DType.float32, 4](0.0)
              var _v1 = SIMD[DType.float32, 4](0.0)
              var _sum = Float32(0.0)
              if _c0 < #{cols}:
                  _v0 = #{f32_load_vec4("b_in", "_base + _c0", in_type)}
                  _sum += _v0.reduce_add()
              if _c1 < #{cols}:
                  _v1 = #{f32_load_vec4("b_in", "_base + _c1", in_type)}
                  _sum += _v1.reduce_add()
          #{sum_red}
              var _mean = _sum_tot / #{denom_mean_e}
              var _d0 = _v0 - _mean
              var _d1 = _v1 - _mean
              var _sq = Float32(0.0)
              if _c0 < #{cols}:
                  _sq += (_d0 * _d0).reduce_add()
              if _c1 < #{cols}:
                  _sq += (_d1 * _d1).reduce_add()
          #{sq_red}
              var _inv_std = rsqrt(_sq_tot / #{denom_var_e} + #{eps_lit})
              if _c0 < #{cols}:
                  #{emit_vec_store("b_out", "_base + _c0", affine_vec4.("_d0", "_c0"), st.type, 4)}
              if _c1 < #{cols}:
                  #{emit_vec_store("b_out", "_base + _c1", affine_vec4.("_d1", "_c1"), st.type, 4)}
          """
          |> String.trim_trailing()

        {params, call_args} = with_dim_params(base_params, base_args, body)

        kernel =
          """
          def #{kname}(
          #{Enum.join(params, "\n")}
          ):
          #{body}
          """
          |> String.trim_trailing()

        launch =
          "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{BufferPlan.to_mojo_int(rows)}, block_dim=#{tpb})"
          |> guard_launch([rows])

        {kernel, launch}

      SymDim.static_int?(cols) and rem(cols, 4) == 0 and cols <= 8192 ->
        # Register-cached 4-vec4/thread single-read path (tpb=256 up to 4096, tpb=512 up to 8192)
        tpb = if cols <= 4096, do: 256, else: 512
        stride = tpb * 4

        body =
          """
              comptime _NWARPS = #{tpb} // WARP_SIZE
              var _row = Int(block_idx.x)
              var _tid = Int(thread_idx.x)
              var _lane = _tid % WARP_SIZE
              var _wid = _tid // WARP_SIZE
              var _base = _row * #{cols}
              var _c0 = _tid * 4
              var _c1 = _c0 + #{stride}
              var _c2 = _c0 + #{stride * 2}
              var _c3 = _c0 + #{stride * 3}
              var _smem = stack_allocation[_NWARPS * 2, Float32, address_space=AddressSpace.shared]()
              var _v0 = SIMD[DType.float32, 4](0.0)
              var _v1 = SIMD[DType.float32, 4](0.0)
              var _v2 = SIMD[DType.float32, 4](0.0)
              var _v3 = SIMD[DType.float32, 4](0.0)
              var _sum = Float32(0.0)
              if _c0 < #{cols}:
                  _v0 = #{f32_load_vec4("b_in", "_base + _c0", in_type)}
                  _sum += _v0.reduce_add()
              if _c1 < #{cols}:
                  _v1 = #{f32_load_vec4("b_in", "_base + _c1", in_type)}
                  _sum += _v1.reduce_add()
              if _c2 < #{cols}:
                  _v2 = #{f32_load_vec4("b_in", "_base + _c2", in_type)}
                  _sum += _v2.reduce_add()
              if _c3 < #{cols}:
                  _v3 = #{f32_load_vec4("b_in", "_base + _c3", in_type)}
                  _sum += _v3.reduce_add()
          #{sum_red}
              var _mean = _sum_tot / #{denom_mean_e}
              var _d0 = _v0 - _mean
              var _d1 = _v1 - _mean
              var _d2 = _v2 - _mean
              var _d3 = _v3 - _mean
              var _sq = Float32(0.0)
              if _c0 < #{cols}:
                  _sq += (_d0 * _d0).reduce_add()
              if _c1 < #{cols}:
                  _sq += (_d1 * _d1).reduce_add()
              if _c2 < #{cols}:
                  _sq += (_d2 * _d2).reduce_add()
              if _c3 < #{cols}:
                  _sq += (_d3 * _d3).reduce_add()
          #{sq_red}
              var _inv_std = rsqrt(_sq_tot / #{denom_var_e} + #{eps_lit})
              if _c0 < #{cols}:
                  #{emit_vec_store("b_out", "_base + _c0", affine_vec4.("_d0", "_c0"), st.type, 4)}
              if _c1 < #{cols}:
                  #{emit_vec_store("b_out", "_base + _c1", affine_vec4.("_d1", "_c1"), st.type, 4)}
              if _c2 < #{cols}:
                  #{emit_vec_store("b_out", "_base + _c2", affine_vec4.("_d2", "_c2"), st.type, 4)}
              if _c3 < #{cols}:
                  #{emit_vec_store("b_out", "_base + _c3", affine_vec4.("_d3", "_c3"), st.type, 4)}
          """
          |> String.trim_trailing()

        {params, call_args} = with_dim_params(base_params, base_args, body)

        kernel =
          """
          def #{kname}(
          #{Enum.join(params, "\n")}
          ):
          #{body}
          """
          |> String.trim_trailing()

        launch =
          "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{BufferPlan.to_mojo_int(rows)}, block_dim=#{tpb})"
          |> guard_launch([rows])

        {kernel, launch}

      SymDim.static_int?(cols) and rem(cols, 4) == 0 ->
        # Large cols > 8192: division-free vectorized 3-pass with warp reduction
        tpb = 256

        body =
          """
              comptime _NWARPS = #{tpb} // WARP_SIZE
              var _row = Int(block_idx.x)
              var _tid = Int(thread_idx.x)
              var _lane = _tid % WARP_SIZE
              var _wid = _tid // WARP_SIZE
              var _base = _row * #{cols}
              var _smem = stack_allocation[_NWARPS * 2, Float32, address_space=AddressSpace.shared]()
              var _sum = Float32(0.0)
              var _c = _tid * 4
              while _c < #{cols}:
                  var _v = #{f32_load_vec4("b_in", "_base + _c", in_type)}
                  _sum += _v.reduce_add()
                  _c += #{tpb * 4}
          #{sum_red}
              var _mean = _sum_tot / #{denom_mean_e}
              var _sq = Float32(0.0)
              _c = _tid * 4
              while _c < #{cols}:
                  var _d = #{f32_load_vec4("b_in", "_base + _c", in_type)} - _mean
                  _sq += (_d * _d).reduce_add()
                  _c += #{tpb * 4}
          #{sq_red}
              var _inv_std = rsqrt(_sq_tot / #{denom_var_e} + #{eps_lit})
              _c = _tid * 4
              while _c < #{cols}:
                  var _d = #{f32_load_vec4("b_in", "_base + _c", in_type)} - _mean
                  #{emit_vec_store("b_out", "_base + _c", affine_vec4.("_d", "_c"), st.type, 4)}
                  _c += #{tpb * 4}
          """
          |> String.trim_trailing()

        {params, call_args} = with_dim_params(base_params, base_args, body)

        kernel =
          """
          def #{kname}(
          #{Enum.join(params, "\n")}
          ):
          #{body}
          """
          |> String.trim_trailing()

        launch =
          "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{BufferPlan.to_mojo_int(rows)}, block_dim=#{tpb})"
          |> guard_launch([rows])

        {kernel, launch}

      true ->
        tpb = 256

        body =
          """
              comptime _NWARPS = #{tpb} // WARP_SIZE
              var _row = Int(block_idx.x)
              var _tid = Int(thread_idx.x)
              var _lane = _tid % WARP_SIZE
              var _wid = _tid // WARP_SIZE
              var _base = _row * #{cols_e}
              var _smem = stack_allocation[_NWARPS * 2, Float32, address_space=AddressSpace.shared]()
              var _sum = Float32(0.0)
              var _c = _tid
              while _c < #{cols_e}:
                  _sum += #{f32_load_scalar("b_in", "_base + _c", in_type)}
                  _c += #{tpb}
          #{sum_red}
              var _mean = _sum_tot / #{denom_mean_e}
              var _sq = Float32(0.0)
              _c = _tid
              while _c < #{cols_e}:
                  var _d = #{f32_load_scalar("b_in", "_base + _c", in_type)} - _mean
                  _sq += _d * _d
                  _c += #{tpb}
          #{sq_red}
              var _inv_std = rsqrt(_sq_tot / #{denom_var_e} + #{eps_lit})
              _c = _tid
              while _c < #{cols_e}:
                  var _d = #{f32_load_scalar("b_in", "_base + _c", in_type)} - _mean
                  b_out[unsafe_offset=_base + _c] = #{affine_scalar.("_d", "_c")}
                  _c += #{tpb}
          """
          |> String.trim_trailing()

        {params, call_args} = with_dim_params(base_params, base_args, body)

        kernel =
          """
          def #{kname}(
          #{Enum.join(params, "\n")}
          ):
          #{body}
          """
          |> String.trim_trailing()

        launch =
          "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{BufferPlan.to_mojo_int(rows)}, block_dim=#{tpb})"
          |> guard_launch([rows, cols])

        {kernel, launch}
    end
  end

  @doc false
  def emit_gpu_cross_entropy_soft(st) do
    kname = "_gpu_stage_#{st.id}"
    rows = st.rows
    cols = st.cols
    cols_e = BufferPlan.to_mojo_int(cols)
    in_sc = Types.mojo_scalar(st.input_type)
    tgt_sc = Types.mojo_scalar(st.target_type)
    out_sc = Types.mojo_scalar(st.type)
    vec4? = SymDim.static_int?(cols) and rem(cols, 4) == 0

    tpb =
      if vec4? and cols <= 1024,
        do: max(32, next_pow2(div(cols, 4))),
        else: 256

    base_params = [
      "    b_logits: Pointer[#{in_sc}, MutAnyOrigin],",
      "    b_targets: Pointer[#{tgt_sc}, MutAnyOrigin],",
      "    b_out: Pointer[#{out_sc}, MutAnyOrigin],"
    ]

    base_args = ["d_#{st.logits}", "d_#{st.targets}", "d_#{st.out_node}"]

    loop_body =
      if vec4? do
        """
            var _all_ord = SIMD[DType.bool, 4](fill=True)
            var _c = _tid * 4
            while _c < #{cols}:
                var _x = #{f32_load_vec4("b_logits", "_base + _c", st.input_type)}
                var _t = #{f32_load_vec4("b_targets", "_base + _c", st.target_type)}
                _all_ord &= _x.lt(_posinf)
                if not _x.eq(_neginf).reduce_and():
                    var _cm = _x.reduce_max()
                    if _has == Int32(0):
                        _m = _cm
                        _has = Int32(1)
                    elif _cm > _m:
                        _s = _s * exp(_m - _cm)
                        if not (_st == Float32(0.0)):
                            _dot = _dot + _st * (_m - _cm)
                        _m = _cm
                    var _dx = _x - _m
                    _s = _s + exp(_dx).reduce_add()
                    _st = _st + _t.reduce_add()
                    _dot = _dot + (~_t.eq(Float32(0.0))).select(_t * _dx, SIMD[DType.float32, 4](0.0)).reduce_add()
                else:
                    _st = _st + _t.reduce_add()
                    _dot = _dot + (~_t.eq(Float32(0.0))).select(_t * _x, SIMD[DType.float32, 4](0.0)).reduce_add()
                _c += #{tpb * 4}
            if not _all_ord.reduce_and():
                _m = Float32(0.0)
                _s = Float32(0.0) / Float32(0.0)
                _dot = Float32(0.0) / Float32(0.0)
                _has = Int32(1)
        """
        |> String.trim_trailing()
      else
        """
            var _all_ord = True
            var _c = _tid
            while _c < #{cols_e}:
                var _x = #{f32_load_scalar("b_logits", "_base + _c", st.input_type)}
                var _t = #{f32_load_scalar("b_targets", "_base + _c", st.target_type)}
                _all_ord = _all_ord and (_x < _posinf)
                if not (_x == _neginf):
                    if _has == Int32(0):
                        _m = _x
                        _has = Int32(1)
                    elif _x > _m:
                        _s = _s * exp(_m - _x)
                        if not (_st == Float32(0.0)):
                            _dot = _dot + _st * (_m - _x)
                        _m = _x
                    var _dx = _x - _m
                    _s = _s + exp(_dx)
                    _st = _st + _t
                    if not (_t == Float32(0.0)):
                        _dot = _dot + _t * _dx
                else:
                    _st = _st + _t
                    if not (_t == Float32(0.0)):
                        _dot = _dot + _t * _x
                _c += #{tpb}
            if not _all_ord:
                _m = Float32(0.0)
                _s = Float32(0.0) / Float32(0.0)
                _dot = Float32(0.0) / Float32(0.0)
                _has = Int32(1)
        """
        |> String.trim_trailing()
      end

    final_expr =
      if st.negate? do
        "(_st0 * log(_s0) - _dot0) if not (_st0 == Float32(0.0)) else (-_dot0)"
      else
        "(_dot0 - _st0 * log(_s0)) if not (_st0 == Float32(0.0)) else _dot0"
      end

    body =
      """
          var _row = Int(block_idx.x)
          var _tid = Int(thread_idx.x)
          var _base = _row * #{cols_e}
          var _neginf = Float32(-1.0) / Float32(0.0)
          var _posinf = Float32(1.0) / Float32(0.0)
          var _sm = stack_allocation[#{tpb}, Float32, address_space=AddressSpace.shared]()
          var _ss = stack_allocation[#{tpb}, Float32, address_space=AddressSpace.shared]()
          var _sst = stack_allocation[#{tpb}, Float32, address_space=AddressSpace.shared]()
          var _sdot = stack_allocation[#{tpb}, Float32, address_space=AddressSpace.shared]()
          var _shas = stack_allocation[#{tpb}, Int32, address_space=AddressSpace.shared]()
          var _m = Float32(-3.4028234e38)
          var _s = Float32(0.0)
          var _st = Float32(0.0)
          var _dot = Float32(0.0)
          var _has = Int32(0)
      #{loop_body}
          _sm[unsafe_offset=_tid] = _m
          _ss[unsafe_offset=_tid] = _s
          _sst[unsafe_offset=_tid] = _st
          _sdot[unsafe_offset=_tid] = _dot
          _shas[unsafe_offset=_tid] = _has
          barrier()
          var _step = #{div(tpb, 2)}
          while _step > 0:
              if _tid < _step:
                  var _ha = _shas[unsafe_offset=_tid]
                  var _hb = _shas[unsafe_offset=_tid + _step]
                  var _sta = _sst[unsafe_offset=_tid]
                  var _stb = _sst[unsafe_offset=_tid + _step]
                  var _da = _sdot[unsafe_offset=_tid]
                  var _db = _sdot[unsafe_offset=_tid + _step]
                  if _hb != Int32(0):
                      if _ha == Int32(0):
                          _sm[unsafe_offset=_tid] = _sm[unsafe_offset=_tid + _step]
                          _ss[unsafe_offset=_tid] = _ss[unsafe_offset=_tid + _step]
                          _sst[unsafe_offset=_tid] = _sta + _stb
                          _sdot[unsafe_offset=_tid] = _da + _db
                          _shas[unsafe_offset=_tid] = Int32(1)
                      else:
                          var _ma = _sm[unsafe_offset=_tid]
                          var _mb = _sm[unsafe_offset=_tid + _step]
                          var _nm = max(_ma, _mb)
                          var _sa = _ss[unsafe_offset=_tid]
                          var _sb = _ss[unsafe_offset=_tid + _step]
                          var _sa_s = _sa if _ma == _nm else _sa * exp(_ma - _nm)
                          var _sb_s = _sb if _mb == _nm else _sb * exp(_mb - _nm)
                          var _da_s = _da if (_ma == _nm or _sta == Float32(0.0)) else _da + _sta * (_ma - _nm)
                          var _db_s = _db if (_mb == _nm or _stb == Float32(0.0)) else _db + _stb * (_mb - _nm)
                          _sm[unsafe_offset=_tid] = _nm
                          _ss[unsafe_offset=_tid] = _sa_s + _sb_s
                          _sst[unsafe_offset=_tid] = _sta + _stb
                          _sdot[unsafe_offset=_tid] = _da_s + _db_s
                  else:
                      _sst[unsafe_offset=_tid] = _sta + _stb
                      _sdot[unsafe_offset=_tid] = _da + _db
              barrier()
              _step //= 2
          if _tid == 0:
              var _res = Float32(0.0) / Float32(0.0)
              if _shas[unsafe_offset=0] != Int32(0):
                  var _s0 = _ss[unsafe_offset=0]
                  var _st0 = _sst[unsafe_offset=0]
                  var _dot0 = _sdot[unsafe_offset=0]
                  _res = #{final_expr}
              b_out[unsafe_offset=_row] = #{f32_to_out("_res", st.type)}
      """
      |> String.trim_trailing()

    {params, call_args} = with_dim_params(base_params, base_args, body)

    kernel =
      """
      def #{kname}(
      #{Enum.join(params, "\n")}
      ):
      #{body}
      """
      |> String.trim_trailing()

    launch =
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{BufferPlan.to_mojo_int(rows)}, block_dim=#{tpb})"
      |> guard_launch([rows, cols])

    {kernel, launch}
  end

  @doc false
  def emit_gpu_cross_entropy_idx(st) do
    kname = "_gpu_stage_#{st.id}"
    rows = st.rows
    cols = st.cols
    cols_e = BufferPlan.to_mojo_int(cols)
    in_sc = Types.mojo_scalar(st.input_type)
    idx_sc = Types.mojo_scalar(st.indices_type)
    out_sc = Types.mojo_scalar(st.type)
    vec4? = SymDim.static_int?(cols) and rem(cols, 4) == 0

    tpb =
      cond do
        vec4? and cols <= 1024 -> max(32, next_pow2(div(cols, 4)))
        vec4? and cols >= 16_384 -> 512
        true -> 256
      end

    base_params = [
      "    b_logits: Pointer[#{in_sc}, MutAnyOrigin],",
      "    b_idx: Pointer[#{idx_sc}, MutAnyOrigin],",
      "    b_out: Pointer[#{out_sc}, MutAnyOrigin],"
    ]

    base_args = ["d_#{st.logits}", "d_#{st.indices}", "d_#{st.out_node}"]

    loop_body =
      if vec4? do
        """
            var _all_ord = SIMD[DType.bool, 4](fill=True)
            var _c = _tid * 4
            while _c < #{cols}:
                var _x = #{f32_load_vec4("b_logits", "_base + _c", st.input_type)}
                _all_ord &= _x.lt(_posinf)
                if not _x.eq(_neginf).reduce_and():
                    var _cm = _x.reduce_max()
                    if _has == Int32(0):
                        _m = _cm
                        _has = Int32(1)
                    elif _cm > _m:
                        _s = _s * exp(_m - _cm)
                        _m = _cm
                    _s = _s + exp(_x - _m).reduce_add()
                _c += #{tpb * 4}
            if not _all_ord.reduce_and():
                _m = Float32(0.0)
                _s = Float32(0.0) / Float32(0.0)
                _has = Int32(1)
        """
        |> String.trim_trailing()
      else
        """
            var _all_ord = True
            var _c = _tid
            while _c < #{cols_e}:
                var _x = #{f32_load_scalar("b_logits", "_base + _c", st.input_type)}
                _all_ord = _all_ord and (_x < _posinf)
                if not (_x == _neginf):
                    if _has == Int32(0):
                        _m = _x
                        _has = Int32(1)
                    elif _x > _m:
                        _s = _s * exp(_m - _x)
                        _m = _x
                    _s = _s + exp(_x - _m)
                _c += #{tpb}
            if not _all_ord:
                _m = Float32(0.0)
                _s = Float32(0.0) / Float32(0.0)
                _has = Int32(1)
        """
        |> String.trim_trailing()
      end

    clamped_idx =
      Ops.emit_clamped_index(
        "b_idx[unsafe_offset=_row]",
        st.indices_type,
        "max(0, #{cols_e} - 1)"
      )

    final_expr = if st.negate?, do: "_lse - _tl", else: "_tl - _lse"

    body =
      """
          var _row = Int(block_idx.x)
          var _tid = Int(thread_idx.x)
          var _base = _row * #{cols_e}
          var _neginf = Float32(-1.0) / Float32(0.0)
          var _posinf = Float32(1.0) / Float32(0.0)
          var _sm = stack_allocation[#{tpb}, Float32, address_space=AddressSpace.shared]()
          var _ss = stack_allocation[#{tpb}, Float32, address_space=AddressSpace.shared]()
          var _shas = stack_allocation[#{tpb}, Int32, address_space=AddressSpace.shared]()
          var _m = Float32(-3.4028234e38)
          var _s = Float32(0.0)
          var _has = Int32(0)
      #{loop_body}
          _sm[unsafe_offset=_tid] = _m
          _ss[unsafe_offset=_tid] = _s
          _shas[unsafe_offset=_tid] = _has
          barrier()
          var _step = #{div(tpb, 2)}
          while _step > 0:
              if _tid < _step:
                  var _ha = _shas[unsafe_offset=_tid]
                  var _hb = _shas[unsafe_offset=_tid + _step]
                  if _hb != Int32(0):
                      if _ha == Int32(0):
                          _sm[unsafe_offset=_tid] = _sm[unsafe_offset=_tid + _step]
                          _ss[unsafe_offset=_tid] = _ss[unsafe_offset=_tid + _step]
                          _shas[unsafe_offset=_tid] = Int32(1)
                      else:
                          var _ma = _sm[unsafe_offset=_tid]
                          var _mb = _sm[unsafe_offset=_tid + _step]
                          var _nm = max(_ma, _mb)
                          var _sa = _ss[unsafe_offset=_tid]
                          var _sb = _ss[unsafe_offset=_tid + _step]
                          var _sa_s = _sa if _ma == _nm else _sa * exp(_ma - _nm)
                          var _sb_s = _sb if _mb == _nm else _sb * exp(_mb - _nm)
                          _sm[unsafe_offset=_tid] = _nm
                          _ss[unsafe_offset=_tid] = _sa_s + _sb_s
              barrier()
              _step //= 2
          if _tid == 0:
              var _res = Float32(0.0) / Float32(0.0)
              if _shas[unsafe_offset=0] != Int32(0):
                  var _ti = #{clamped_idx}
                  var _tl = #{f32_load_scalar("b_logits", "_base + _ti", st.input_type)}
                  var _lse = _sm[unsafe_offset=0] + log(_ss[unsafe_offset=0])
                  _res = #{final_expr}
              b_out[unsafe_offset=_row] = #{f32_to_out("_res", st.type)}
      """
      |> String.trim_trailing()

    {params, call_args} = with_dim_params(base_params, base_args, body)

    kernel =
      """
      def #{kname}(
      #{Enum.join(params, "\n")}
      ):
      #{body}
      """
      |> String.trim_trailing()

    launch =
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{BufferPlan.to_mojo_int(rows)}, block_dim=#{tpb})"
      |> guard_launch([rows, cols])

    {kernel, launch}
  end

  @doc false
  def emit_gpu_softmax(st) do
    kname = "_gpu_stage_#{st.id}"
    rows = st.rows
    cols = st.cols
    cols_e = BufferPlan.to_mojo_int(cols)
    in_shape = Map.get(st, :in_shape, st.out_shape)
    in_type = Map.get(st, :input_type, st.type)
    in_sc = Types.mojo_scalar(in_type)
    out_sc = Types.mojo_scalar(st.type)
    is_bias? = st.mask != nil and st.mask_fill in [:bias_binary, :bias_general]
    mask_additive? = Map.get(st, :mask_additive?, false)
    mask_type = Map.get(st, :mask_type) || if(is_bias?, do: in_type, else: {:u, 8})
    mask_sc = Types.mojo_scalar(mask_type)

    {base_params, base_args} =
      if st.mask do
        {[
           "    b_in: Pointer[#{in_sc}, MutAnyOrigin],",
           "    b_mask: Pointer[#{mask_sc}, MutAnyOrigin],",
           "    b_out: Pointer[#{out_sc}, MutAnyOrigin],"
         ], ["d_#{st.input}", "d_#{st.mask}", "d_#{st.out_node}"]}
      else
        {[
           "    b_in: Pointer[#{in_sc}, MutAnyOrigin],",
           "    b_out: Pointer[#{out_sc}, MutAnyOrigin],"
         ], ["d_#{st.input}", "d_#{st.out_node}"]}
      end

    mask_base_line =
      if st.mask do
        case Map.get(st, :mask_mode) do
          :full ->
            "    var _mbase = _base"

          :col ->
            "    var _mbase = 0"

          :batch_col ->
            b = elem(in_shape, 0)
            {:ok, per_batch} = SymDim.div_exact(st.rows, b)
            "    var _mbase = (_row // #{BufferPlan.to_mojo_int(per_batch)}) * #{cols_e}"

          :batch_seq_col ->
            b = elem(in_shape, 0)
            seq_rows = elem(in_shape, tuple_size(in_shape) - 2)
            {:ok, per_batch} = SymDim.div_exact(st.rows, b)

            "    var _mbase = ((_row // #{BufferPlan.to_mojo_int(per_batch)}) * #{BufferPlan.to_mojo_int(seq_rows)} + (_row % #{BufferPlan.to_mojo_int(seq_rows)})) * #{cols_e}"

          :head_seq_col ->
            b = elem(in_shape, 0)
            {:ok, per_batch} = SymDim.div_exact(st.rows, b)
            "    var _mbase = (_row % #{BufferPlan.to_mojo_int(per_batch)}) * #{cols_e}"

          _ ->
            if st.mask_shape == in_shape do
              "    var _mbase = _base"
            else
              seq_rows = elem(in_shape, tuple_size(in_shape) - 2)
              "    var _mbase = (_row % #{BufferPlan.to_mojo_int(seq_rows)}) * #{cols_e}"
            end
        end
      else
        nil
      end

    load_vec4 = fn col_expr ->
      loaded = f32_load_vec4("b_in", "_base + #{col_expr}", in_type)

      raw =
        if st.scale do
          "(#{loaded} * #{Types.format_literal(st.scale, {:f, 32})})"
        else
          loaded
        end

      cond do
        is_bias? ->
          "(#{raw} + #{f32_load_vec4("b_mask", "_mbase + #{col_expr}", mask_type)})"

        st.mask != nil and mask_additive? ->
          fill = Types.format_simd_literal(st.mask_fill, {:f, 32}, "4")

          "(#{raw} + #{emit_vec_load("b_mask", "_mbase + #{col_expr}", {:u, 8}, 4)}.ne(UInt8(0)).select(SIMD[DType.float32, 4](0.0), #{fill}))"

        st.mask != nil ->
          fill = Types.format_simd_literal(st.mask_fill, {:f, 32}, "4")

          "#{emit_vec_load("b_mask", "_mbase + #{col_expr}", {:u, 8}, 4)}.ne(UInt8(0)).select(#{raw}, #{fill})"

        true ->
          raw
      end
    end

    load_scalar = fn col_expr ->
      loaded = f32_load_scalar("b_in", "_base + #{col_expr}", in_type)

      raw =
        if st.scale do
          "(#{loaded} * #{Types.format_literal(st.scale, {:f, 32})})"
        else
          loaded
        end

      cond do
        is_bias? ->
          "(#{raw} + #{f32_load_scalar("b_mask", "_mbase + #{col_expr}", mask_type)})"

        st.mask != nil and mask_additive? ->
          fill = Types.format_literal(st.mask_fill, {:f, 32})

          "(#{raw} + (Float32(0.0) if b_mask[unsafe_offset=_mbase + #{col_expr}] != UInt8(0) else #{fill}))"

        st.mask != nil ->
          fill = Types.format_literal(st.mask_fill, {:f, 32})
          "(#{raw} if b_mask[unsafe_offset=_mbase + #{col_expr}] != UInt8(0) else #{fill})"

        true ->
          raw
      end
    end

    cond do
      SymDim.static_int?(cols) and rem(cols, 4) == 0 and cols <= 1024 ->
        # Register-cached softmax path (single global load and store per element)
        tpb = max(32, next_pow2(div(cols, 4)))

        header_lines =
          [
            "    comptime _LOG2E = Float32(1.4426950408889634)",
            "    var _row = Int(block_idx.x)",
            "    var _tid = Int(thread_idx.x)",
            "    var _base = _row * #{cols}",
            mask_base_line,
            "    var _col = _tid * 4"
          ]
          |> Enum.reject(&is_nil/1)
          |> Enum.join("\n")

        body =
          """
          #{header_lines}
              var _neg_inf = Float32(-1.0) / Float32(0.0)
              var _smem = stack_allocation[#{tpb}, Float32, address_space=AddressSpace.shared]()
              var _v = SIMD[DType.float32, 4](_neg_inf)
              var _lmax = _neg_inf
              if _col < #{cols}:
                  _v = #{load_vec4.("_col")}
                  _lmax = _v.reduce_max()
              _smem[unsafe_offset=_tid] = _lmax
              barrier()
              var _s = #{div(tpb, 2)}
              while _s > 0:
                  if _tid < _s:
                      _smem[unsafe_offset=_tid] = max(_smem[unsafe_offset=_tid], _smem[unsafe_offset=_tid + _s])
                  barrier()
                  _s //= 2
              var _row_max = _smem[unsafe_offset=0]
              barrier()
              var _ev = SIMD[DType.float32, 4](0.0)
              var _lsum = Float32(0.0)
              if _col < #{cols}:
                  var _nan_f = Float32(0.0) / Float32(0.0)
                  _ev = _v.ne(_v).select(SIMD[DType.float32, 4](_nan_f), exp2((_v - _row_max) * _LOG2E))
                  _lsum = _ev.reduce_add()
              _smem[unsafe_offset=_tid] = _lsum
              barrier()
              _s = #{div(tpb, 2)}
              while _s > 0:
                  if _tid < _s:
                      _smem[unsafe_offset=_tid] = _smem[unsafe_offset=_tid] + _smem[unsafe_offset=_tid + _s]
                  barrier()
                  _s //= 2
              var _row_sum = _smem[unsafe_offset=0]
              var _bad_row = (_row_max - _row_max) != Float32(0.0) or _row_sum != _row_sum or _row_sum == Float32(0.0)
              var _inv_sum = (Float32(0.0) / Float32(0.0)) if _bad_row else (Float32(1.0) / _row_sum)
              if _col < #{cols}:
                  var _out_v = SIMD[DType.float32, 4](_inv_sum) if _bad_row else (_ev * _inv_sum)
                  #{emit_vec_store("b_out", "_base + _col", f32_to_out("_out_v", st.type), st.type, 4)}
          """
          |> String.trim_trailing()

        {params, call_args} = with_dim_params(base_params, base_args, body)

        kernel =
          """
          def #{kname}(
          #{Enum.join(params, "\n")}
          ):
          #{body}
          """
          |> String.trim_trailing()

        launch =
          "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{BufferPlan.to_mojo_int(rows)}, block_dim=#{tpb})"
          |> guard_launch([rows])

        {kernel, launch}

      SymDim.static_int?(cols) and rem(cols, 4) == 0 ->
        tpb = if cols >= 8192, do: 512, else: 256

        header_lines =
          [
            "    comptime _LOG2E = Float32(1.4426950408889634)",
            "    var _row = Int(block_idx.x)",
            "    var _tid = Int(thread_idx.x)",
            "    var _base = _row * #{cols}",
            mask_base_line
          ]
          |> Enum.reject(&is_nil/1)
          |> Enum.join("\n")

        body =
          """
          #{header_lines}
              var _neg_inf = Float32(-1.0) / Float32(0.0)
              var _smem_max = stack_allocation[#{tpb}, Float32, address_space=AddressSpace.shared]()
              var _smem_sum = stack_allocation[#{tpb}, Float32, address_space=AddressSpace.shared]()
              var _lmax = _neg_inf
              var _lsum = Float32(0.0)
              var _c = _tid * 4
              while _c < #{cols}:
                  var _v = #{load_vec4.("_c")}
                  var _vmax = _v.reduce_max()
                  var _v_has_nan = _v.ne(_v).reduce_or()
                  if _v_has_nan or (_vmax != _neg_inf and (_vmax - _vmax) != Float32(0.0)):
                      var _nan_f = Float32(0.0) / Float32(0.0)
                      _lmax = _nan_f
                      _lsum = _nan_f
                  elif _vmax == _neg_inf:
                      pass
                  elif _lsum != _lsum:
                      pass
                  elif _lsum == Float32(0.0):
                      _lmax = _vmax
                      _lsum = exp2((_v - _vmax) * _LOG2E).reduce_add()
                  elif _vmax > _lmax:
                      _lsum = _lsum * exp2((_lmax - _vmax) * _LOG2E) + exp2((_v - _vmax) * _LOG2E).reduce_add()
                      _lmax = _vmax
                  else:
                      _lsum += exp2((_v - _lmax) * _LOG2E).reduce_add()
                  _c += #{tpb * 4}
              _smem_max[unsafe_offset=_tid] = _lmax
              _smem_sum[unsafe_offset=_tid] = _lsum
              barrier()
              var _s = #{div(tpb, 2)}
              while _s > 0:
                  if _tid < _s:
                      var _m1 = _smem_max[unsafe_offset=_tid]
                      var _s1 = _smem_sum[unsafe_offset=_tid]
                      var _m2 = _smem_max[unsafe_offset=_tid + _s]
                      var _s2 = _smem_sum[unsafe_offset=_tid + _s]
                      if _s1 != _s1 or _s2 != _s2:
                          var _nan_f = Float32(0.0) / Float32(0.0)
                          _smem_max[unsafe_offset=_tid] = _nan_f
                          _smem_sum[unsafe_offset=_tid] = _nan_f
                      elif _s1 == Float32(0.0):
                          _smem_max[unsafe_offset=_tid] = _m2
                          _smem_sum[unsafe_offset=_tid] = _s2
                      elif _s2 == Float32(0.0):
                          _smem_max[unsafe_offset=_tid] = _m1
                          _smem_sum[unsafe_offset=_tid] = _s1
                      else:
                          var _m = max(_m1, _m2)
                          _smem_max[unsafe_offset=_tid] = _m
                          _smem_sum[unsafe_offset=_tid] = _s1 * exp2((_m1 - _m) * _LOG2E) + _s2 * exp2((_m2 - _m) * _LOG2E)
                  barrier()
                  _s //= 2
              var _row_max = _smem_max[unsafe_offset=0]
              var _row_sum = _smem_sum[unsafe_offset=0]
              var _bad_row = (_row_max - _row_max) != Float32(0.0) or _row_sum != _row_sum or _row_sum == Float32(0.0)
              var _inv_sum = (Float32(0.0) / Float32(0.0)) if _bad_row else (Float32(1.0) / _row_sum)
              _c = _tid * 4
              while _c < #{cols}:
                  var _v = #{load_vec4.("_c")}
                  var _out_v = SIMD[DType.float32, 4](_inv_sum) if _bad_row else (exp2((_v - _row_max) * _LOG2E) * _inv_sum)
                  #{emit_vec_store("b_out", "_base + _c", f32_to_out("_out_v", st.type), st.type, 4)}
                  _c += #{tpb * 4}
          """
          |> String.trim_trailing()

        {params, call_args} = with_dim_params(base_params, base_args, body)

        kernel =
          """
          def #{kname}(
          #{Enum.join(params, "\n")}
          ):
          #{body}
          """
          |> String.trim_trailing()

        launch =
          "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{BufferPlan.to_mojo_int(rows)}, block_dim=#{tpb})"
          |> guard_launch([rows])

        {kernel, launch}

      true ->
        # General coalesced scalar Online Softmax for dynamic or non-multiple-of-4 row widths
        tpb = if SymDim.static_int?(cols) and cols <= 32, do: 32, else: 256

        header_lines =
          [
            "    comptime _LOG2E = Float32(1.4426950408889634)",
            "    var _row = Int(block_idx.x)",
            "    var _tid = Int(thread_idx.x)",
            "    var _base = _row * #{cols_e}",
            mask_base_line
          ]
          |> Enum.reject(&is_nil/1)
          |> Enum.join("\n")

        body =
          """
          #{header_lines}
              var _neg_inf = Float32(-1.0) / Float32(0.0)
              var _smem_max = stack_allocation[#{tpb}, Float32, address_space=AddressSpace.shared]()
              var _smem_sum = stack_allocation[#{tpb}, Float32, address_space=AddressSpace.shared]()
              var _lmax = _neg_inf
              var _lsum = Float32(0.0)
              var _c = _tid
              while _c < #{cols_e}:
                  var _v = #{load_scalar.("_c")}
                  if _v == _neg_inf:
                      pass
                  elif (_v - _v) != Float32(0.0):
                      var _nan_f = Float32(0.0) / Float32(0.0)
                      _lmax = _nan_f
                      _lsum = _nan_f
                  elif _lsum != _lsum:
                      pass
                  elif _lsum == Float32(0.0):
                      _lmax = _v
                      _lsum = Float32(1.0)
                  elif _v > _lmax:
                      _lsum = _lsum * exp2((_lmax - _v) * _LOG2E) + Float32(1.0)
                      _lmax = _v
                  else:
                      _lsum += exp2((_v - _lmax) * _LOG2E)
                  _c += #{tpb}
              _smem_max[unsafe_offset=_tid] = _lmax
              _smem_sum[unsafe_offset=_tid] = _lsum
              barrier()
              var _s = #{div(tpb, 2)}
              while _s > 0:
                  if _tid < _s:
                      var _m1 = _smem_max[unsafe_offset=_tid]
                      var _s1 = _smem_sum[unsafe_offset=_tid]
                      var _m2 = _smem_max[unsafe_offset=_tid + _s]
                      var _s2 = _smem_sum[unsafe_offset=_tid + _s]
                      if _s1 != _s1 or _s2 != _s2:
                          var _nan_f = Float32(0.0) / Float32(0.0)
                          _smem_max[unsafe_offset=_tid] = _nan_f
                          _smem_sum[unsafe_offset=_tid] = _nan_f
                      elif _s1 == Float32(0.0):
                          _smem_max[unsafe_offset=_tid] = _m2
                          _smem_sum[unsafe_offset=_tid] = _s2
                      elif _s2 == Float32(0.0):
                          _smem_max[unsafe_offset=_tid] = _m1
                          _smem_sum[unsafe_offset=_tid] = _s1
                      else:
                          var _m = max(_m1, _m2)
                          _smem_max[unsafe_offset=_tid] = _m
                          _smem_sum[unsafe_offset=_tid] = _s1 * exp2((_m1 - _m) * _LOG2E) + _s2 * exp2((_m2 - _m) * _LOG2E)
                  barrier()
                  _s //= 2
              var _row_max = _smem_max[unsafe_offset=0]
              var _row_sum = _smem_sum[unsafe_offset=0]
              var _bad_row = (_row_max - _row_max) != Float32(0.0) or _row_sum != _row_sum or _row_sum == Float32(0.0)
              var _inv_sum = (Float32(0.0) / Float32(0.0)) if _bad_row else (Float32(1.0) / _row_sum)
              _c = _tid
              while _c < #{cols_e}:
                  var _v = #{load_scalar.("_c")}
                  var _out_s = _inv_sum if _bad_row else (exp2((_v - _row_max) * _LOG2E) * _inv_sum)
                  b_out[unsafe_offset=_base + _c] = #{f32_to_out("_out_s", st.type)}
                  _c += #{tpb}
          """
          |> String.trim_trailing()

        {params, call_args} = with_dim_params(base_params, base_args, body)

        kernel =
          """
          def #{kname}(
          #{Enum.join(params, "\n")}
          ):
          #{body}
          """
          |> String.trim_trailing()

        launch =
          "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{BufferPlan.to_mojo_int(rows)}, block_dim=#{tpb})"
          |> guard_launch([rows, cols])

        {kernel, launch}
    end
  end
end
