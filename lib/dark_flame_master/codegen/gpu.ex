defmodule DarkFlameMaster.Codegen.GPU do
  @moduledoc false

  alias DarkFlameMaster.{CustomKernel, Graph, SymDim, Types}
  alias DarkFlameMaster.Codegen.Ops

  @block_1d 256
  @tile_2d 16
  @vec_width 4

  @spec generate(Graph.t(), keyword()) :: String.t()
  def generate(%Graph{} = graph, opts \\ []) do
    math_imports = Ops.required_math_imports(graph)
    bit_imports = Ops.required_bit_imports(graph)
    complex_imports = Ops.required_complex_imports(graph)
    uses_bitcast? = Ops.uses_bitcast?(graph)
    helper_defs = Ops.helper_definitions(graph, device: :gpu)
    apple_fb? = DarkFlameMaster.Toolchain.apple_fallback_gpu?(opts)
    apple_m5_mma? = DarkFlameMaster.Toolchain.apple_metal4_mma_gpu?(opts)
    allow_tf32? = Keyword.get(opts, :allow_tf32, true)

    scalar_only_ids = scalar_only_input_ids(graph)

    cg_ctx = %{
      apple_fb?: apple_fb?,
      apple_m5_mma?: apple_m5_mma?,
      allow_tf32?: allow_tf32?,
      scalar_only_ids: scalar_only_ids
    }

    uses_smem? = uses_shared_memory?(graph)
    uses_atomic? = uses_atomic?(graph)

    scratch = scratch_layout(graph, opts)

    {kernel_defs, launch_stmts} =
      graph.stages
      |> Enum.map(&emit_stage_kernel(&1, graph.nodes, scratch, cg_ctx))
      |> Enum.unzip()

    {kernel_defs, launch_stmts} = deduplicate_gpu_kernels(kernel_defs, launch_stmts)
    {launch_stmts, dispatch_dedup_defs} = deduplicate_gpu_host_launches(launch_stmts, graph.nodes)

    rendered_launches = Enum.map_join(launch_stmts, "\n", &render_launch_doc/1)

    launches_blob =
      if dispatch_dedup_defs == "",
        do: rendered_launches,
        else: rendered_launches <> "\n" <> dispatch_dedup_defs

    rendered_compiler_launches =
      launch_stmts
      |> Enum.map(&render_compiler_launch_doc/1)
      |> Enum.reject(&(&1 == ""))
      |> Enum.join("\n")

    compiler_launches_blob =
      if dispatch_dedup_defs == "",
        do: rendered_compiler_launches,
        else: rendered_compiler_launches <> "\n" <> dispatch_dedup_defs

    helper_kernels =
      [
        if(String.contains?(compiler_launches_blob, "_dfm_apple_gemm_fb["),
          do: emit_apple_gemm_fb_kernel()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_transpose_tiled["),
          do: emit_gpu_transpose_tiled_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_transpose_skinny["),
          do: emit_gpu_transpose_skinny_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_bhsd_to_bshd["),
          do: emit_gpu_bhsd_to_bshd_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_bshd_to_bhsd["),
          do: emit_gpu_bshd_to_bhsd_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_bhds_to_bshd["),
          do: emit_gpu_bhds_to_bshd_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_flash_decode_split["),
          do: emit_gpu_flash_decode_split_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_flash_decode_combine["),
          do: emit_gpu_flash_decode_combine_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_flash_prefill_apple_m5["),
          do: emit_gpu_flash_prefill_apple_m5_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_conv_nhwc_im2col["),
          do: emit_gpu_conv_nhwc_im2col_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_ker_permute["),
          do: emit_gpu_ker_permute_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_conv_dw_im2col["),
          do: emit_gpu_conv_dw_im2col_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_conv_grp_im2col["),
          do: emit_gpu_conv_grp_im2col_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_conv_grp_scatter["),
          do: emit_gpu_conv_grp_scatter_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_dw_reduce_n["),
          do: emit_gpu_dw_reduce_n_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_dw_accum_f32["),
          do: emit_gpu_dw_accum_f32_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_cast_f32_to["),
          do: emit_gpu_cast_f32_to_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_conv_dx_col2im_nchw["),
          do: emit_gpu_conv_dx_col2im_nchw_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_conv_dx_col2im_nhwc["),
          do: emit_gpu_conv_dx_col2im_nhwc_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_fp8_to_f16["),
          do: emit_gpu_fp8_to_f16_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_fp8_to_f32["),
          do: emit_gpu_fp8_to_f32_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_f16_to_out["),
          do: emit_gpu_f16_to_out_helper()
        ),
        if(Regex.match?(~r/(?<![A-Za-z0-9_])_dfm_gpu_f16_to_e5m2\]/, compiler_launches_blob),
          do: emit_gpu_f16_to_e5m2_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_bf16_to_out["),
          do: emit_gpu_bf16_to_out_helper()
        ),
        if(Regex.match?(~r/(?<![A-Za-z0-9_])_dfm_gpu_bf16_to_e5m2\]/, compiler_launches_blob),
          do: emit_gpu_bf16_to_e5m2_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_quant_quantize["),
          do: emit_gpu_quant_quantize_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_quant_dequantize["),
          do: emit_gpu_quant_dequantize_helper()
        ),
        if(
          String.contains?(compiler_launches_blob, "_dfm_gpu_qmm_gemv_w4[") or
            String.contains?(compiler_launches_blob, "_dfm_gpu_moe_gemv_w4["),
          do: emit_gpu_qmm_gemv_w4_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_qmm_gemm_w4_apple_m5["),
          do: emit_gpu_qmm_gemm_w4_apple_m5_helper()
        ),
        if(
          String.contains?(compiler_launches_blob, "_dfm_gpu_qmm_gemv_w8[") or
            String.contains?(compiler_launches_blob, "_dfm_gpu_moe_gemv_w8["),
          do: emit_gpu_qmm_gemv_w8_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_moe_gemv_w4["),
          do: emit_gpu_moe_gemv_w4_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_moe_gemv_w8["),
          do: emit_gpu_moe_gemv_w8_helper()
        ),
        if(
          String.contains?(compiler_launches_blob, "_dfm_gpu_moe_sort_1cta[") or
            String.contains?(compiler_launches_blob, "_dfm_gpu_moe_hist[") or
            String.contains?(compiler_launches_blob, "_dfm_gpu_moe_sorted_scan["),
          do: emit_gpu_moe_partition_helpers()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_moe_gemm_w4["),
          do: emit_gpu_moe_gemm_w4_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_moe_gemm_w8["),
          do: emit_gpu_moe_gemm_w8_helper()
        ),
        if(
          String.contains?(compiler_launches_blob, "_dfm_gpu_moe_gemm_w4_apple_m5[") or
            String.contains?(compiler_launches_blob, "_dfm_gpu_moe_gemm_w4_apple_m5_bm32["),
          do: emit_gpu_moe_m5_store_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_moe_gemm_w4_apple_m5["),
          do: emit_gpu_moe_gemm_w4_apple_m5_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_moe_gemm_w4_apple_m5_bm32["),
          do: emit_gpu_moe_gemm_w4_apple_m5_bm32_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_small_n_gemv_nt["),
          do: emit_gpu_small_n_gemv_nt_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_small_n_gemm["),
          do: emit_gpu_small_n_gemm_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_small_n_gemm_apple_m5["),
          do: emit_gpu_small_n_gemm_apple_m5_helper()
        ),
        if(
          String.contains?(compiler_launches_blob, "_dfm_gpu_topk_warp[") or
            String.contains?(compiler_launches_blob, "_dfm_gpu_topk_block["),
          do: emit_gpu_topk_helpers()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_weighted_combine["),
          do: emit_gpu_weighted_combine_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_copy_cols_2d["),
          do: emit_gpu_copy_cols_2d_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_add_buffers["),
          do: emit_gpu_add_buffers_helper()
        ),
        if(
          String.contains?(compiler_launches_blob, "_dfm_gpu_cumscan_serial[") or
            String.contains?(compiler_launches_blob, "_dfm_gpu_cumscan_block["),
          do: emit_gpu_cumscan_helpers()
        )
      ]
      |> Enum.reject(&is_nil/1)

    compiler_kernel_defs = Enum.reject(kernel_defs, &match?({:custom_def, _}, &1))

    all_kernel_defs =
      Enum.map(kernel_defs, fn
        {:custom_def, raw} -> raw
        src -> src
      end)

    compiler_kernels_code =
      (helper_kernels ++ compiler_kernel_defs)
      |> Enum.reject(&(&1 == ""))
      |> Enum.join("\n\n")

    kernels_code =
      (helper_kernels ++ all_kernel_defs)
      |> Enum.reject(&(&1 == ""))
      |> Enum.join("\n\n")

    prepend_helpers =
      [
        if(String.contains?(compiler_kernels_code, "_dfm_gpu_device_barrier()"),
          do: emit_gpu_device_barrier_helper()
        ),
        if(
          String.contains?(compiler_kernels_code, "_dfm_load_vec[") or
            String.contains?(compiler_kernels_code, "_dfm_store_vec["),
          do: emit_gpu_aligned_vec_io_helpers()
        ),
        if(Regex.match?(~r/(?<![A-Za-z0-9_])_dfm_unpack_w4_one8\(/, compiler_kernels_code),
          do: emit_gpu_unpack_w4_helper()
        ),
        if(
          String.contains?(compiler_kernels_code, "_dfm_moe_idx_valid[") or
            String.contains?(compiler_kernels_code, "_dfm_moe_sort_key[") or
            String.contains?(compiler_kernels_code, "_dfm_moe_x_row["),
          do: emit_gpu_moe_idx_helpers()
        )
      ]
      |> Enum.reject(&is_nil/1)

    compiler_kernels_code =
      (prepend_helpers ++ [compiler_kernels_code])
      |> Enum.reject(&(&1 == ""))
      |> Enum.join("\n\n")

    kernels_code =
      (prepend_helpers ++ [kernels_code])
      |> Enum.reject(&(&1 == ""))
      |> Enum.join("\n\n")

    uses_apple_8x8? = String.contains?(launches_blob, "enqueue_apple_matmul_8x8[")
    uses_apple_conv2d? = String.contains?(launches_blob, "enqueue_apple_conv2d[")
    uses_conv_im2col_params? = String.contains?(launches_blob, "ConvIm2colParams(")
    uses_index_list? = String.contains?(launches_blob, "IndexList[")

    uses_static_tuple? =
      String.contains?(kernels_code, "StaticTuple[") or
        String.contains?(launches_blob, "StaticTuple[")

    uses_fa_builtin? = String.contains?(launches_blob, "flash_attention(")
    uses_mha_naive? = String.contains?(launches_blob, "mha_gpu_naive(")
    uses_warp_sum? = String.contains?(kernels_code, "warp_sum(")
    uses_warp_shfl? = Regex.match?(~r/(?<![A-Za-z0-9_])shuffle_down\(/, compiler_kernels_code)
    uses_warp_xor? = Regex.match?(~r/(?<![A-Za-z0-9_])shuffle_xor\(/, compiler_kernels_code)
    uses_warp_bcast? = Regex.match?(~r/(?<![A-Za-z0-9_])warp_broadcast\(/, compiler_kernels_code)

    warp_imports =
      [
        if(uses_warp_sum?, do: "sum as warp_sum"),
        if(uses_warp_shfl?, do: "shuffle_down"),
        if(uses_warp_xor?, do: "shuffle_xor"),
        if(uses_warp_bcast?, do: "broadcast as warp_broadcast")
      ]
      |> Enum.reject(&is_nil/1)

    uses_warp_size? =
      warp_imports != [] or String.contains?(kernels_code, "WARP_SIZE") or
        String.contains?(launches_blob, "WARP_SIZE")

    uses_accel_arch? =
      String.contains?(launches_blob, "_accelerator_arch()") or
        String.contains?(kernels_code, "_accelerator_arch()") or
        String.contains?(helper_defs, "_accelerator_arch()")

    uses_is_apple_gpu? =
      Regex.match?(~r/(?<![A-Za-z0-9_])is_apple_gpu\(\)/, compiler_launches_blob) or
        Regex.match?(~r/(?<![A-Za-z0-9_])is_apple_gpu\(\)/, compiler_kernels_code)

    uses_bitcast? =
      uses_bitcast? or MapSet.size(scalar_only_ids) > 0 or
        Regex.match?(~r/(?<![A-Za-z0-9_])bitcast\[/, kernels_code) or
        Regex.match?(~r/(?<![A-Za-z0-9_])bitcast\[/, launches_blob)

    uses_atomic? =
      uses_atomic? or String.contains?(kernels_code, "Atomic[") or
        String.contains?(kernels_code, "Atomic.") or
        Regex.match?(~r/(?<![A-Za-z0-9_])_fa_warmed_\d+\b/, compiler_launches_blob) or
        Regex.match?(~r/(?<![A-Za-z0-9_])Atomic\[/, compiler_launches_blob)

    uses_fence? = Regex.match?(~r/(?<![A-Za-z0-9_])fence\(\)/, compiler_kernels_code)

    uses_ext_mem? = String.contains?(kernels_code, "external_memory[")
    uses_stack_alloc? = uses_smem? or String.contains?(kernels_code, "stack_allocation[")

    uses_barrier? =
      uses_stack_alloc? or uses_ext_mem? or String.contains?(kernels_code, "barrier()")

    uses_addr_space? =
      uses_stack_alloc? or uses_ext_mem? or String.contains?(kernels_code, "AddressSpace.")

    uses_tile_tensor? = String.contains?(launches_blob, "TileTensor(")

    fa_masks =
      [
        if(String.contains?(launches_blob, "CausalMask()"), do: "CausalMask"),
        if(String.contains?(launches_blob, "NullMask()"), do: "NullMask"),
        if(Regex.match?(~r/(?<![A-Za-z0-9_])MaterializedMask\(/, compiler_launches_blob),
          do: "MaterializedMask"
        )
      ]
      |> Enum.reject(&is_nil/1)

    uses_matmul_fn? = Regex.match?(~r/(?<![A-Za-z0-9_.])matmul[\[(]/, launches_blob)
    uses_bmm_fn? = String.contains?(launches_blob, "batched_matmul")
    uses_vendor_blas? = String.contains?(launches_blob, "vendor_blas.")
    uses_vendor_matmul? = String.contains?(launches_blob, "vendor_matmul[")

    math_imports =
      (math_imports ++
         if(String.contains?(kernels_code, "exp("), do: ["exp"], else: []) ++
         if(String.contains?(kernels_code, "exp2("), do: ["exp2"], else: []) ++
         if(String.contains?(kernels_code, "rsqrt("), do: ["rsqrt"], else: []) ++
         if(Regex.match?(~r/(?<![A-Za-z0-9_])isnan\(/, compiler_kernels_code),
           do: ["isnan"],
           else: []
         ) ++
         if(String.contains?(kernels_code, "iota["), do: ["iota"], else: []))
      |> Enum.uniq()
      |> Enum.sort()

    uses_tile_layout? = Regex.match?(~r/(?<![A-Za-z0-9_])TileLayout\(/, compiler_launches_blob)

    tile_layout_import =
      if uses_tile_layout?, do: "from layout.tile_tensor import Layout as TileLayout", else: nil

    uses_coord? = Regex.match?(~r/\bCoord\b/, launches_blob)

    uses_idx? = String.contains?(launches_blob, "Idx[") or String.contains?(launches_blob, "Idx(")

    layout_import =
      cond do
        uses_tile_tensor? and uses_coord? and uses_idx? ->
          "from layout import TileTensor, row_major, Coord, Idx"

        uses_tile_tensor? and uses_coord? ->
          "from layout import TileTensor, row_major, Coord"

        uses_tile_tensor? ->
          "from layout import TileTensor, row_major"

        true ->
          nil
      end

    apple_mm_syms =
      [
        if(uses_apple_8x8?, do: "enqueue_apple_matmul_8x8"),
        if(uses_apple_conv2d?, do: "enqueue_apple_conv2d"),
        if(uses_conv_im2col_params?, do: "ConvIm2colParams")
      ]
      |> Enum.reject(&is_nil/1)

    apple_mm_import =
      if apple_mm_syms != [],
        do: "from linalg.matmul.gpu.apple import #{Enum.join(apple_mm_syms, ", ")}",
        else: nil

    memory_import =
      if uses_stack_alloc?,
        do: "from std.memory import alloc, Layout, stack_allocation",
        else: "from std.memory import alloc, Layout"

    gpu_syms =
      ["block_idx", "block_dim", "thread_idx"] ++
        if(String.contains?(kernels_code, "grid_dim."), do: ["grid_dim"], else: []) ++
        if(String.contains?(kernels_code, "lane_id()"), do: ["lane_id"], else: []) ++
        if(uses_barrier?, do: ["barrier"], else: [])

    gpu_mem_syms =
      [
        if(uses_addr_space?, do: "AddressSpace"),
        if(uses_ext_mem?, do: "external_memory")
      ]
      |> Enum.reject(&is_nil/1)

    uses_apple_mma_op? = String.contains?(kernels_code, "_mma_apple_transposable(")

    gpu_import = "from max.gpu import #{Enum.join(gpu_syms, ", ")}"

    custom_imports =
      Graph.all_stages(graph)
      |> Enum.flat_map(fn
        {:custom_kernel, %{spec: spec}} -> spec.imports
        _ -> []
      end)

    mha_import =
      cond do
        uses_fa_builtin? and uses_mha_naive? ->
          "from nn.attention.gpu.mha import flash_attention, mha_gpu_naive"

        uses_fa_builtin? ->
          "from nn.attention.gpu.mha import flash_attention"

        uses_mha_naive? ->
          "from nn.attention.gpu.mha import mha_gpu_naive"

        true ->
          nil
      end

    utils_syms =
      [
        if(uses_index_list?, do: "IndexList"),
        if(uses_static_tuple?, do: "StaticTuple")
      ]
      |> Enum.reject(&is_nil/1)

    sys_info_syms =
      [
        if(uses_accel_arch?, do: "_accelerator_arch"),
        if(uses_is_apple_gpu?, do: "is_apple_gpu")
      ]
      |> Enum.reject(&is_nil/1)

    atomic_syms =
      [
        if(uses_atomic?, do: "Atomic"),
        if(uses_fence?, do: "fence")
      ]
      |> Enum.reject(&is_nil/1)

    imports =
      Ops.merge_mojo_imports(
        [
          "from std.ffi import c_int",
          memory_import,
          "from max.gpu.host import DeviceContext, DeviceBuffer",
          gpu_import,
          if(uses_apple_mma_op?,
            do: "from max.gpu.compute.arch.mma_apple import _mma_apple_transposable"
          ),
          if(uses_warp_size?, do: "from max.gpu.globals import WARP_SIZE"),
          if(warp_imports != [],
            do: "from max.gpu.primitives.warp import #{Enum.join(warp_imports, ", ")}"
          ),
          if(gpu_mem_syms != [],
            do: "from max.gpu.memory import #{Enum.join(gpu_mem_syms, ", ")}"
          ),
          if(sys_info_syms != [],
            do: "from std.sys.info import #{Enum.join(sys_info_syms, ", ")}"
          ),
          if(utils_syms != [], do: "from std.utils import #{Enum.join(utils_syms, ", ")}"),
          layout_import,
          tile_layout_import,
          apple_mm_import,
          if(uses_matmul_fn?, do: "from linalg.matmul import matmul"),
          if(uses_bmm_fn?, do: "from linalg.bmm import batched_matmul"),
          if(uses_vendor_blas?, do: "from linalg.matmul.vendor import blas as vendor_blas"),
          if(uses_vendor_matmul?, do: "from linalg.matmul.vendor import matmul as vendor_matmul"),
          mha_import,
          if(fa_masks != [],
            do: "from nn.attention.mha_mask import #{Enum.join(fa_masks, ", ")}"
          ),
          if(uses_bitcast?, do: "from std.memory import bitcast"),
          if(atomic_syms != [], do: "from std.atomic import #{Enum.join(atomic_syms, ", ")}"),
          if(bit_imports != [], do: "from std.bit import #{Enum.join(bit_imports, ", ")}"),
          if(complex_imports != [],
            do: "from std.complex import #{Enum.join(complex_imports, ", ")}"
          ),
          if(math_imports != [], do: "from std.math import #{Enum.join(math_imports, ", ")}")
        ] ++ custom_imports
      )

    {cached_kernels, hip_custom_kernels} =
      extract_launch_kernels(compiler_launches_blob, kernels_code)

    used_fa_ids =
      Regex.scan(~r/\b_fa_warmed_(\d+)\b/, compiler_launches_blob)
      |> MapSet.new(fn [_, id_str] -> String.to_integer(id_str) end)

    fa_stage_ids =
      flash_attention_stage_ids(graph)
      |> Enum.filter(&MapSet.member?(used_fa_ids, &1))

    state_struct = emit_state_struct(cached_kernels, hip_custom_kernels, fa_stage_ids)

    lifecycle_fns =
      emit_lifecycle_entry(graph, launch_stmts, scratch, cached_kernels, scalar_only_ids)

    [imports, helper_defs, kernels_code, state_struct, dispatch_dedup_defs, lifecycle_fns]
    |> Enum.reject(&(&1 == ""))
    |> Enum.join("\n\n")
  end

  @doc false
  @spec scalar_only_input_ids(Graph.t()) :: MapSet.t(integer())
  def scalar_only_input_ids(%Graph{} = graph) do
    output_ids = MapSet.new(graph.outputs, & &1.node_id)
    supported = CustomKernel.supported_scalar_types()

    candidate_ids =
      graph.inputs
      |> Enum.filter(fn inp ->
        inp.shape == {} and inp.type in supported and not MapSet.member?(output_ids, inp.node_id)
      end)
      |> MapSet.new(& &1.node_id)

    if MapSet.size(candidate_ids) == 0 do
      MapSet.new()
    else
      all_stages = Graph.all_stages(graph)

      {scalar_used, non_scalar_used} =
        Enum.reduce(all_stages, {MapSet.new(), output_ids}, fn stage, {sc_acc, ns_acc} ->
          case stage do
            {:custom_kernel, st} ->
              sc_acc = Enum.reduce(Map.get(st, :scalar_inputs, []), sc_acc, &MapSet.put(&2, &1))
              ns_acc = Enum.reduce(st.inputs, ns_acc, &MapSet.put(&2, &1))
              {sc_acc, ns_acc}

            {:cond, st} ->
              out_refs =
                Enum.flat_map(st.clauses, fn c ->
                  c.pred_sub.output_ids ++ c.branch_sub.output_ids
                end) ++ st.else_sub.output_ids

              ns_acc = Enum.reduce(out_refs, ns_acc, &MapSet.put(&2, &1))
              {sc_acc, ns_acc}

            {:while, st} ->
              out_refs = st.init_ids ++ st.cond_sub.output_ids ++ st.body_sub.output_ids
              ns_acc = Enum.reduce(out_refs, ns_acc, &MapSet.put(&2, &1))
              {sc_acc, ns_acc}

            other ->
              ns_acc = Enum.reduce(stage_reads(other), ns_acc, &MapSet.put(&2, &1))
              {sc_acc, ns_acc}
          end
        end)

      candidate_ids
      |> MapSet.intersection(scalar_used)
      |> MapSet.difference(non_scalar_used)
    end
  end

  @doc """
  Computes the minimum 256-byte-aligned scratch arena byte size (integer or `SymDim.t()`)
  required to execute `graph` using stage-level liveness aliasing across intermediate temp
  buffers and FlashAttention scratch.
  """
  @spec scratch_bytes(Graph.t(), keyword()) :: SymDim.t()
  def scratch_bytes(%Graph{} = graph, opts \\ []) do
    scratch_layout(graph, opts).total_bytes
  end

  @doc false
  @spec scratch_layout(Graph.t(), keyword()) :: %{
          temp_offsets: %{optional(integer()) => SymDim.t()},
          fa_offsets: %{optional(integer()) => %{optional(atom()) => SymDim.t()}},
          fft_offsets: %{optional(integer()) => {SymDim.t(), SymDim.t(), pos_integer()}},
          linalg_offsets: %{optional(integer()) => {SymDim.t(), SymDim.t(), SymDim.t()}},
          conv_offsets: %{optional(integer()) => %{optional(atom()) => SymDim.t()}},
          fp8_offsets: %{optional(integer()) => %{optional(atom()) => SymDim.t()}},
          quant_offsets: %{optional(integer()) => %{optional(atom()) => SymDim.t()}},
          scatter_offsets: %{optional(integer()) => SymDim.t()},
          sort_offsets: %{optional(integer()) => %{optional(atom()) => SymDim.t()}},
          dot_offsets: %{optional(integer()) => %{optional(atom()) => SymDim.t()}},
          moe_sort_plan: %{optional(integer()) => map()},
          total_bytes: SymDim.t()
        }
  def scratch_layout(%Graph{} = graph, opts \\ []) do
    apple_fb? = DarkFlameMaster.Toolchain.apple_fallback_gpu?(opts)
    apple_m5_mma? = DarkFlameMaster.Toolchain.apple_metal4_mma_gpu?(opts)
    allow_tf32? = Keyword.get(opts, :allow_tf32, true)

    alias_map =
      for {:view_alias, st} <- graph.stages, into: %{} do
        {st.out_node, st.src}
      end

    root_of = fn id -> resolve_alias_root(id, alias_map) end
    temp_ids = MapSet.new(graph.temp_buffers, & &1.node_id)
    num_stages = length(graph.stages)

    {births, deaths} =
      graph.stages
      |> Enum.with_index()
      |> Enum.reduce({%{}, %{}}, fn {stage, idx}, {b_acc, d_acc} ->
        writes = stage_writes(stage)
        reads = stage_reads(stage)

        b_acc =
          Enum.reduce(writes, b_acc, fn nid, acc ->
            if MapSet.member?(temp_ids, nid),
              do: Map.update(acc, nid, idx, &min(&1, idx)),
              else: acc
          end)

        d_acc =
          Enum.reduce(reads ++ writes, d_acc, fn nid, acc ->
            root = root_of.(nid)

            if MapSet.member?(temp_ids, root),
              do: Map.update(acc, root, idx, &max(&1, idx)),
              else: acc
          end)

        {b_acc, d_acc}
      end)

    deaths =
      Enum.reduce(graph.outputs, deaths, fn out, acc ->
        root = root_of.(out.node_id)
        if MapSet.member?(temp_ids, root), do: Map.put(acc, root, num_stages), else: acc
      end)

    temp_intervals =
      Enum.map(graph.temp_buffers, fn tmp ->
        b = Map.get(births, tmp.node_id, 0)
        d = Map.get(deaths, tmp.node_id, b)
        raw_bytes = SymDim.mul(SymDim.max_one(tmp.size), Types.byte_width(tmp.type))
        bytes = SymDim.align_up(raw_bytes, 256)
        {{:temp, tmp.node_id}, b, max(b, d), bytes}
      end)

    nested_intervals =
      graph.stages
      |> Enum.with_index()
      |> Enum.flat_map(fn {stage, idx} ->
        stage
        |> collect_stage_nested_buffers()
        |> Enum.map(fn buf ->
          raw_bytes = SymDim.mul(SymDim.max_one(buf.size), Types.byte_width(buf.type))
          bytes = SymDim.align_up(raw_bytes, 256)
          {{:temp, buf.node_id}, idx, idx, bytes}
        end)
      end)

    fa_intervals =
      graph.stages
      |> Enum.with_index()
      |> Enum.flat_map(fn
        {{:flash_attention, st}, idx} ->
          bw = Types.byte_width(st.type)
          b = Map.get(st, :batch, 1)
          h_kv = Map.get(st, :kv_heads, st.heads)
          s_kv = Map.get(st, :kv_seq, st.seq)

          cond do
            use_flash_decode?(st) ->
              if flash_decode_single_split?(st) do
                []
              else
                rows = SymDim.mul(SymDim.mul(b, st.heads), st.seq)

                max_splits =
                  if SymDim.static_int?(s_kv), do: min(16, max(1, div(s_kv + 63, 64))), else: 16

                slots = SymDim.mul(rows, max_splits)

                po_bytes =
                  SymDim.align_up(
                    SymDim.mul(SymDim.mul(SymDim.max_one(slots), st.head_dim), 4),
                    256
                  )

                pml_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(slots), 8), 256)

                [
                  {{:fa, st.id, :part_o}, idx, idx, po_bytes},
                  {{:fa, st.id, :part_ml}, idx, idx, pml_bytes}
                ]
              end

            apple_fb? ->
              bh = SymDim.mul(b, st.heads)
              bhkv = SymDim.mul(b, h_kv)
              hss_size = SymDim.mul(SymDim.mul(bh, st.seq), s_kv)
              hss_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(hss_size), bw), 256)

              qkv_intervals =
                if st.layout in [:shd, :bshd] do
                  qo_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(st.size), bw), 256)
                  kv_size = SymDim.mul(SymDim.mul(bhkv, s_kv), st.head_dim)
                  kv_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(kv_size), bw), 256)

                  [
                    {{:fa, st.id, :q}, idx, idx, qo_bytes},
                    {{:fa, st.id, :k}, idx, idx, kv_bytes},
                    {{:fa, st.id, :v}, idx, idx, kv_bytes},
                    {{:fa, st.id, :o}, idx, idx, qo_bytes}
                  ]
                else
                  []
                end

              qkv_intervals ++
                [
                  {{:fa, st.id, :scores}, idx, idx, hss_bytes},
                  {{:fa, st.id, :probs}, idx, idx, hss_bytes}
                ]

            use_apple_m5_flash_prefill?(st, apple_m5_mma?) ->
              []

            st.layout in [:hsd, :bhsd] ->
              qo_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(st.size), bw), 256)
              bhkv = SymDim.mul(b, h_kv)
              kv_size = SymDim.mul(SymDim.mul(bhkv, s_kv), st.head_dim)
              kv_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(kv_size), bw), 256)

              [
                {{:fa, st.id, :q}, idx, idx, qo_bytes},
                {{:fa, st.id, :k}, idx, idx, kv_bytes},
                {{:fa, st.id, :v}, idx, idx, kv_bytes},
                {{:fa, st.id, :o}, idx, idx, qo_bytes}
              ]

            true ->
              []
          end

        _ ->
          []
      end)

    fft_intervals =
      graph.stages
      |> Enum.with_index()
      |> Enum.flat_map(fn {stage, idx} -> collect_stage_fft_intervals(stage, idx) end)

    linalg_intervals =
      graph.stages
      |> Enum.with_index()
      |> Enum.flat_map(fn {stage, idx} -> collect_stage_linalg_intervals(stage, idx) end)

    conv_intervals =
      graph.stages
      |> Enum.with_index()
      |> Enum.flat_map(fn {stage, idx} ->
        collect_stage_conv_intervals(stage, idx, apple_fb?, allow_tf32?)
      end)

    fp8_intervals =
      graph.stages
      |> Enum.with_index()
      |> Enum.flat_map(fn {stage, idx} -> collect_stage_fp8_intervals(stage, idx) end)

    moe_sort_plan = build_moe_sort_plan(graph, apple_m5_mma?)

    quant_intervals =
      graph.stages
      |> Enum.with_index()
      |> Enum.flat_map(fn {stage, idx} ->
        collect_stage_quant_intervals(stage, idx, apple_m5_mma?, moe_sort_plan)
      end)

    scatter_intervals =
      graph.stages
      |> Enum.with_index()
      |> Enum.flat_map(fn {stage, idx} -> collect_stage_scatter_intervals(stage, idx) end)

    sort_intervals =
      graph.stages
      |> Enum.with_index()
      |> Enum.flat_map(fn {stage, idx} -> collect_stage_sort_intervals(stage, idx) end)

    dot_intervals =
      graph.stages
      |> Enum.with_index()
      |> Enum.flat_map(fn {stage, idx} -> collect_stage_dot_intervals(stage, idx) end)

    all_intervals =
      temp_intervals ++
        nested_intervals ++
        fa_intervals ++
        fft_intervals ++
        linalg_intervals ++
        conv_intervals ++
        fp8_intervals ++
        quant_intervals ++ scatter_intervals ++ sort_intervals ++ dot_intervals

    all_static? =
      Enum.all?(all_intervals, fn {_k, _b, _d, bytes} -> SymDim.static_int?(bytes) end)

    {placed, total_bytes} =
      if all_static? do
        intervals = Enum.sort_by(all_intervals, fn {_key, b, _d, bytes} -> {b, -bytes} end)

        Enum.reduce(intervals, {[], 0}, fn {key, b, d, bytes}, {acc, peak} ->
          active =
            for({_k, ob, od, off, sz} <- acc, ob <= d and od >= b, do: {off, off + sz})
            |> Enum.sort()

          off = find_free_offset(active, 0, bytes)
          {[{key, b, d, off, bytes} | acc], max(peak, off + bytes)}
        end)
      else
        pack_symbolic_intervals(all_intervals)
      end

    temp_offsets =
      for {{:temp, nid}, _b, _d, off, _sz} <- placed, into: %{} do
        {nid, off}
      end

    fa_map =
      for {{:fa, sid, tag}, _b, _d, off, _sz} <- placed, into: %{} do
        {{sid, tag}, off}
      end

    fa_offsets =
      Enum.reduce(fa_map, %{}, fn {{sid, tag}, off}, acc ->
        Map.update(acc, sid, %{tag => off}, &Map.put(&1, tag, off))
      end)

    fft_map =
      for {{:fft, sid, tag}, _b, _d, off, _sz} <- placed, into: %{} do
        {{sid, tag}, off}
      end

    fft_offsets =
      Graph.all_stages(graph)
      |> Enum.flat_map(fn
        {:fft, st} ->
          if gpu_bluestein_fft?(st) do
            m = next_pow2(2 * st.fft_length - 1)
            [{st.id, {Map.fetch!(fft_map, {st.id, :a}), Map.fetch!(fft_map, {st.id, :b}), m}}]
          else
            []
          end

        _ ->
          []
      end)
      |> Map.new()

    linalg_map =
      for {{:linalg, sid, tag}, _b, _d, off, _sz} <- placed, into: %{} do
        {{sid, tag}, off}
      end

    linalg_offsets =
      Graph.all_stages(graph)
      |> Enum.flat_map(fn
        {:eigh, st} ->
          if not SymDim.static_eq?(st.size, 0) do
            [
              {st.id,
               {Map.fetch!(linalg_map, {st.id, :a}), Map.fetch!(linalg_map, {st.id, :v}),
                Map.fetch!(linalg_map, {st.id, :w})}}
            ]
          else
            []
          end

        {:svd, st} ->
          if not SymDim.static_eq?(st.size, 0) do
            [
              {st.id,
               {Map.fetch!(linalg_map, {st.id, :u}), Map.fetch!(linalg_map, {st.id, :v}),
                Map.fetch!(linalg_map, {st.id, :s}), Map.fetch!(linalg_map, {st.id, :hw}),
                Map.fetch!(linalg_map, {st.id, :ht})}}
            ]
          else
            []
          end

        {:cholesky, st} ->
          if not SymDim.static_eq?(st.size, 0) do
            [{st.id, Map.fetch!(linalg_map, {st.id, :a})}]
          else
            []
          end

        {:lu, st} ->
          if not SymDim.static_eq?(st.size, 0) do
            [
              {st.id, {Map.fetch!(linalg_map, {st.id, :w}), Map.fetch!(linalg_map, {st.id, :p})}}
            ]
          else
            []
          end

        {:solve, st} ->
          if not SymDim.static_eq?(st.size, 0) do
            [
              {st.id,
               {Map.fetch!(linalg_map, {st.id, :w}), Map.fetch!(linalg_map, {st.id, :p}),
                Map.fetch!(linalg_map, {st.id, :x})}}
            ]
          else
            []
          end

        {:determinant, st} ->
          if not SymDim.static_eq?(st.size, 0) and not gpu_det_small?(st) do
            [{st.id, Map.fetch!(linalg_map, {st.id, :w})}]
          else
            []
          end

        {:qr, st} ->
          if not SymDim.static_eq?(st.size, 0) do
            [
              {st.id,
               {Map.fetch!(linalg_map, {st.id, :r}), Map.fetch!(linalg_map, {st.id, :q}),
                Map.fetch!(linalg_map, {st.id, :t})}}
            ]
          else
            []
          end

        _ ->
          []
      end)
      |> Map.new()

    conv_offsets =
      for {{:conv, sid, tag}, _b, _d, off, _sz} <- placed, reduce: %{} do
        acc -> Map.update(acc, sid, %{tag => off}, &Map.put(&1, tag, off))
      end

    fp8_offsets =
      for {{:fp8, sid, tag}, _b, _d, off, _sz} <- placed, reduce: %{} do
        acc -> Map.update(acc, sid, %{tag => off}, &Map.put(&1, tag, off))
      end

    quant_offsets =
      for {{:quant, sid, tag}, _b, _d, off, _sz} <- placed, reduce: %{} do
        acc -> Map.update(acc, sid, %{tag => off}, &Map.put(&1, tag, off))
      end

    scatter_offsets =
      for {{:scatter, sid, :acc}, _b, _d, off, _sz} <- placed, into: %{} do
        {sid, off}
      end

    sort_offsets =
      for {{:sort, sid, tag}, _b, _d, off, _sz} <- placed, reduce: %{} do
        acc -> Map.update(acc, sid, %{tag => off}, &Map.put(&1, tag, off))
      end

    dot_offsets =
      for {{:dot, sid, tag}, _b, _d, off, _sz} <- placed, reduce: %{} do
        acc -> Map.update(acc, sid, %{tag => off}, &Map.put(&1, tag, off))
      end

    %{
      temp_offsets: temp_offsets,
      fa_offsets: fa_offsets,
      fft_offsets: fft_offsets,
      linalg_offsets: linalg_offsets,
      conv_offsets: conv_offsets,
      fp8_offsets: fp8_offsets,
      quant_offsets: quant_offsets,
      scatter_offsets: scatter_offsets,
      sort_offsets: sort_offsets,
      dot_offsets: dot_offsets,
      moe_sort_plan: moe_sort_plan,
      total_bytes: total_bytes
    }
  end

  defp collect_stage_conv_intervals({:conv, st}, idx, apple_fb?, allow_tf32?) do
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

  defp collect_stage_conv_intervals({:cond, st}, idx, apple_fb?, allow_tf32?) do
    subs = Enum.flat_map(st.clauses, fn c -> [c.pred_sub, c.branch_sub] end) ++ [st.else_sub]

    Enum.flat_map(subs, fn sub ->
      Enum.flat_map(sub.stages, &collect_stage_conv_intervals(&1, idx, apple_fb?, allow_tf32?))
    end)
  end

  defp collect_stage_conv_intervals({:while, st}, idx, apple_fb?, allow_tf32?) do
    Enum.flat_map(
      st.cond_sub.stages ++ st.body_sub.stages,
      &collect_stage_conv_intervals(&1, idx, apple_fb?, allow_tf32?)
    )
  end

  defp collect_stage_conv_intervals(_stage, _idx, _apple_fb?, _allow_tf32?), do: []

  defp collect_stage_fp8_intervals({:dot, st}, idx) do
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

  defp collect_stage_fp8_intervals({:cond, st}, idx) do
    subs = Enum.flat_map(st.clauses, fn c -> [c.pred_sub, c.branch_sub] end) ++ [st.else_sub]

    Enum.flat_map(subs, fn sub ->
      Enum.flat_map(sub.stages, &collect_stage_fp8_intervals(&1, idx))
    end)
  end

  defp collect_stage_fp8_intervals({:while, st}, idx) do
    Enum.flat_map(
      st.cond_sub.stages ++ st.body_sub.stages,
      &collect_stage_fp8_intervals(&1, idx)
    )
  end

  defp collect_stage_fp8_intervals(_stage, _idx), do: []

  defp collect_stage_dot_intervals({:dot, st}, idx) do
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

  defp collect_stage_dot_intervals({:cond, st}, idx) do
    subs = Enum.flat_map(st.clauses, fn c -> [c.pred_sub, c.branch_sub] end) ++ [st.else_sub]

    Enum.flat_map(subs, fn sub ->
      Enum.flat_map(sub.stages, &collect_stage_dot_intervals(&1, idx))
    end)
  end

  defp collect_stage_dot_intervals({:while, st}, idx) do
    Enum.flat_map(
      st.cond_sub.stages ++ st.body_sub.stages,
      &collect_stage_dot_intervals(&1, idx)
    )
  end

  defp collect_stage_dot_intervals(_stage, _idx), do: []

  defp scatter_f32_atomic?(type), do: type in [{:f, 16}, {:bf, 16}]

  defp collect_stage_scatter_intervals({:window_scatter, st}, idx) do
    if not SymDim.static_eq?(st.size, 0) and scatter_f32_atomic?(st.type) do
      bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(st.size), 4), 256)
      [{{:scatter, st.id, :acc}, idx, idx, bytes}]
    else
      []
    end
  end

  defp collect_stage_scatter_intervals({:indexed_scatter, st}, idx) do
    if not SymDim.static_eq?(st.size, 0) and st.op == :indexed_add and
         scatter_f32_atomic?(st.type) do
      bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(st.size), 4), 256)
      [{{:scatter, st.id, :acc}, idx, idx, bytes}]
    else
      []
    end
  end

  defp collect_stage_scatter_intervals({:cond, st}, idx) do
    subs = Enum.flat_map(st.clauses, fn c -> [c.pred_sub, c.branch_sub] end) ++ [st.else_sub]

    Enum.flat_map(subs, fn sub ->
      Enum.flat_map(sub.stages, &collect_stage_scatter_intervals(&1, idx))
    end)
  end

  defp collect_stage_scatter_intervals({:while, st}, idx) do
    Enum.flat_map(
      st.cond_sub.stages ++ st.body_sub.stages,
      &collect_stage_scatter_intervals(&1, idx)
    )
  end

  defp collect_stage_scatter_intervals(_stage, _idx), do: []

  defp sort_dims_info(st) do
    dims = Tuple.to_list(st.input_shape)
    axis_len = Enum.at(dims, st.axis)
    other_axes = Enum.to_list(0..(length(dims) - 1)//1) -- [st.axis]
    other_dims = Enum.map(other_axes, &Enum.at(dims, &1))
    outer_size = Types.shape_size(List.to_tuple(other_dims))
    {dims, axis_len, other_axes, other_dims, outer_size}
  end

  defp gpu_sort_strategy(st) do
    {_dims, axis_len, _other_axes, _other_dims, outer_size} = sort_dims_info(st)

    cond do
      SymDim.static_int?(axis_len) and axis_len <= 1 ->
        :trivial

      SymDim.static_int?(axis_len) and axis_len <= 1024 and
          (axis_len > 32 or (SymDim.static_int?(outer_size) and outer_size < 64)) ->
        {:smem_bitonic, next_pow2(axis_len)}

      SymDim.static_int?(axis_len) and axis_len > 1024 ->
        {:global_bitonic, next_pow2(axis_len)}

      true ->
        :serial
    end
  end

  defp collect_stage_sort_intervals({:sort, st}, idx) do
    if SymDim.static_eq?(st.size, 0) do
      []
    else
      case gpu_sort_strategy(st) do
        {:global_bitonic, p} ->
          {_dims, _axis_len, _other_axes, _other_dims, outer_size} = sort_dims_info(st)
          total_p = SymDim.mul(SymDim.max_one(outer_size), p)
          val_bytes = SymDim.align_up(SymDim.mul(total_p, Types.byte_width(st.input_type)), 256)
          idx_bytes = SymDim.align_up(SymDim.mul(total_p, 4), 256)

          [
            {{:sort, st.id, :vals}, idx, idx, val_bytes},
            {{:sort, st.id, :idxs}, idx, idx, idx_bytes}
          ]

        _ ->
          []
      end
    end
  end

  defp collect_stage_sort_intervals({:cond, st}, idx) do
    subs = Enum.flat_map(st.clauses, fn c -> [c.pred_sub, c.branch_sub] end) ++ [st.else_sub]

    Enum.flat_map(subs, fn sub ->
      Enum.flat_map(sub.stages, &collect_stage_sort_intervals(&1, idx))
    end)
  end

  defp collect_stage_sort_intervals({:while, st}, idx) do
    Enum.flat_map(
      st.cond_sub.stages ++ st.body_sub.stages,
      &collect_stage_sort_intervals(&1, idx)
    )
  end

  defp collect_stage_sort_intervals(_stage, _idx), do: []

  defp collect_stage_linalg_intervals({:eigh, st}, idx) do
    if SymDim.static_eq?(st.size, 0) do
      []
    else
      dims = Tuple.to_list(st.input_shape)
      rank = length(dims)
      n = List.last(dims)
      num_batches = Types.shape_size(List.to_tuple(Enum.take(dims, rank - 2)))
      work_type = gpu_linalg_compute_type(st.evecs_type)

      comp_type =
        if Types.complex_type?(work_type),
          do: Types.complex_component_type(work_type),
          else: work_type

      nn = SymDim.mul(num_batches, SymDim.mul(n, n))
      wn = SymDim.mul(num_batches, n)

      mat_bytes =
        SymDim.align_up(SymDim.mul(SymDim.max_one(nn), Types.byte_width(work_type)), 256)

      w_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(wn), Types.byte_width(comp_type)), 256)

      [
        {{:linalg, st.id, :a}, idx, idx, mat_bytes},
        {{:linalg, st.id, :v}, idx, idx, mat_bytes},
        {{:linalg, st.id, :w}, idx, idx, w_bytes}
      ]
    end
  end

  defp collect_stage_linalg_intervals({:svd, st}, idx) do
    if SymDim.static_eq?(st.size, 0) do
      []
    else
      {u_elems, v_elems, s_elems, hw_elems} = gpu_svd_work_counts(st)
      work_type = gpu_linalg_compute_type(st.type)
      bw = Types.byte_width(work_type)
      u_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(u_elems), bw), 256)
      v_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(v_elems), bw), 256)
      s_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(s_elems), bw), 256)
      hw_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(hw_elems), bw), 256)

      [
        {{:linalg, st.id, :u}, idx, idx, u_bytes},
        {{:linalg, st.id, :v}, idx, idx, v_bytes},
        {{:linalg, st.id, :s}, idx, idx, s_bytes},
        {{:linalg, st.id, :hw}, idx, idx, hw_bytes},
        {{:linalg, st.id, :ht}, idx, idx, s_bytes}
      ]
    end
  end

  defp collect_stage_linalg_intervals({:cholesky, st}, idx) do
    if SymDim.static_eq?(st.size, 0) do
      []
    else
      work_type = gpu_linalg_compute_type(st.type)
      bw = Types.byte_width(work_type)
      a_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(st.size), bw), 256)
      [{{:linalg, st.id, :a}, idx, idx, a_bytes}]
    end
  end

  defp collect_stage_linalg_intervals({:lu, st}, idx) do
    if SymDim.static_eq?(st.size, 0) do
      []
    else
      dims = Tuple.to_list(st.input_shape)
      rank = length(dims)
      n = List.last(dims)
      num_batches = Types.shape_size(List.to_tuple(Enum.take(dims, rank - 2)))
      work_type = gpu_linalg_compute_type(st.type)
      bw = Types.byte_width(work_type)
      w_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(st.size), bw), 256)
      p_elems = SymDim.mul(num_batches, n)
      p_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(p_elems), 4), 256)
      [{{:linalg, st.id, :w}, idx, idx, w_bytes}, {{:linalg, st.id, :p}, idx, idx, p_bytes}]
    end
  end

  defp collect_stage_linalg_intervals({:solve, st}, idx) do
    if SymDim.static_eq?(st.size, 0) do
      []
    else
      a_dims = Tuple.to_list(st.a_shape)
      a_rank = length(a_dims)
      n = List.last(a_dims)
      num_batches = Types.shape_size(List.to_tuple(Enum.take(a_dims, a_rank - 2)))
      work_type = gpu_linalg_compute_type(st.type)
      bw = Types.byte_width(work_type)
      a_elems = Types.shape_size(st.a_shape)
      p_elems = SymDim.mul(num_batches, n)
      w_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(a_elems), bw), 256)
      p_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(p_elems), 4), 256)
      x_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(st.size), bw), 256)

      [
        {{:linalg, st.id, :w}, idx, idx, w_bytes},
        {{:linalg, st.id, :p}, idx, idx, p_bytes},
        {{:linalg, st.id, :x}, idx, idx, x_bytes}
      ]
    end
  end

  defp collect_stage_linalg_intervals({:determinant, st}, idx) do
    if SymDim.static_eq?(st.size, 0) or gpu_det_small?(st) do
      []
    else
      work_type = gpu_linalg_compute_type(st.type)
      bw = Types.byte_width(work_type)
      a_elems = Types.shape_size(st.input_shape)
      w_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(a_elems), bw), 256)
      [{{:linalg, st.id, :w}, idx, idx, w_bytes}]
    end
  end

  defp collect_stage_linalg_intervals({:qr, st}, idx) do
    if SymDim.static_eq?(st.size, 0) do
      []
    else
      {r_elems, q_elems, t_elems} = gpu_qr_work_counts(st)
      work_type = gpu_linalg_compute_type(st.type)
      bw = Types.byte_width(work_type)
      r_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(r_elems), bw), 256)
      q_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(q_elems), bw), 256)
      t_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(t_elems), bw), 256)

      [
        {{:linalg, st.id, :r}, idx, idx, r_bytes},
        {{:linalg, st.id, :q}, idx, idx, q_bytes},
        {{:linalg, st.id, :t}, idx, idx, t_bytes}
      ]
    end
  end

  defp collect_stage_linalg_intervals({:cond, st}, idx) do
    subs = Enum.flat_map(st.clauses, fn c -> [c.pred_sub, c.branch_sub] end) ++ [st.else_sub]

    Enum.flat_map(subs, fn sub ->
      Enum.flat_map(sub.stages, &collect_stage_linalg_intervals(&1, idx))
    end)
  end

  defp collect_stage_linalg_intervals({:while, st}, idx) do
    Enum.flat_map(
      st.cond_sub.stages ++ st.body_sub.stages,
      &collect_stage_linalg_intervals(&1, idx)
    )
  end

  defp collect_stage_linalg_intervals(_stage, _idx), do: []

  defp collect_stage_fft_intervals({:fft, st}, idx) do
    if gpu_bluestein_fft?(st) do
      m = next_pow2(2 * st.fft_length - 1)
      bw = Types.byte_width(st.type)
      outer = fft_outer_size(st)
      a_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(SymDim.mul(outer, m)), bw), 256)
      b_bytes = SymDim.align_up(SymDim.mul(m, bw), 256)
      [{{:fft, st.id, :a}, idx, idx, a_bytes}, {{:fft, st.id, :b}, idx, idx, b_bytes}]
    else
      []
    end
  end

  defp collect_stage_fft_intervals({:cond, st}, idx) do
    subs = Enum.flat_map(st.clauses, fn c -> [c.pred_sub, c.branch_sub] end) ++ [st.else_sub]

    Enum.flat_map(subs, fn sub ->
      Enum.flat_map(sub.stages, &collect_stage_fft_intervals(&1, idx))
    end)
  end

  defp collect_stage_fft_intervals({:while, st}, idx) do
    Enum.flat_map(st.cond_sub.stages ++ st.body_sub.stages, &collect_stage_fft_intervals(&1, idx))
  end

  defp collect_stage_fft_intervals(_stage, _idx), do: []

  # Exact-size liveness slot reuse for symbolic scratch buffers: two intervals share a slot iff
  # their lifetimes [b, d] are disjoint AND their canonical SymDim byte sizes are identical.
  defp pack_symbolic_intervals(intervals) do
    sorted = Enum.sort_by(intervals, fn {_key, b, d, _bytes} -> {b, d} end)

    {placed, _slots, total_bytes} =
      Enum.reduce(sorted, {[], [], 0}, fn {key, b, d, bytes}, {placed_acc, slots, cursor} ->
        case find_reusable_slot(slots, b, d, bytes) do
          {:ok, slot_idx} ->
            slot = Enum.at(slots, slot_idx)
            updated_slot = %{slot | busy: [{b, d} | slot.busy]}
            new_slots = List.replace_at(slots, slot_idx, updated_slot)
            {[{key, b, d, slot.offset, bytes} | placed_acc], new_slots, cursor}

          :none ->
            new_slot = %{offset: cursor, size: bytes, busy: [{b, d}]}
            new_cursor = SymDim.add(cursor, bytes)
            {[{key, b, d, cursor, bytes} | placed_acc], slots ++ [new_slot], new_cursor}
        end
      end)

    {placed, total_bytes}
  end

  defp find_reusable_slot(slots, b, d, bytes) do
    slots
    |> Enum.with_index()
    |> Enum.find_value(:none, fn {slot, idx} ->
      if slot.size == bytes and
           not Enum.any?(slot.busy, fn {ob, od} -> ob <= d and od >= b end) do
        {:ok, idx}
      end
    end)
  end

  defp resolve_alias_root(id, alias_map) do
    case Map.get(alias_map, id) do
      nil -> id
      src -> resolve_alias_root(src, alias_map)
    end
  end

  defp find_free_offset([], cursor, _bytes), do: cursor

  defp find_free_offset([{s, e} | rest], cursor, bytes) do
    if cursor + bytes <= s do
      cursor
    else
      find_free_offset(rest, max(cursor, e), bytes)
    end
  end

  defp stage_writes({:fused_elem, st}), do: Map.get(st, :out_nodes, [st.out_node])
  defp stage_writes({:view_alias, _st}), do: []
  defp stage_writes({:rms_norm, st}), do: [st.out_node]
  defp stage_writes({:layer_norm, st}), do: [st.out_node]
  defp stage_writes({:cross_entropy_soft, st}), do: [st.out_node]
  defp stage_writes({:cross_entropy_idx, st}), do: [st.out_node]
  defp stage_writes({:rope, st}), do: [st.out_node]
  defp stage_writes({:qkv_post, st}), do: st.outputs
  defp stage_writes({:split_elem, st}), do: Map.get(st, :out_nodes, [st.out_node])
  defp stage_writes({:softmax, st}), do: [st.out_node]
  defp stage_writes({:flash_attention, st}), do: [st.out_node]
  defp stage_writes({:reduce, st}), do: [st.out_node]
  defp stage_writes({:arg_reduce, st}), do: [st.out_node]
  defp stage_writes({:custom_reduce, st}), do: [st.out_node]
  defp stage_writes({:window_reduce, st}), do: [st.out_node]
  defp stage_writes({:custom_window_reduce, st}), do: [st.out_node]
  defp stage_writes({:window_scatter, st}), do: [st.out_node]
  defp stage_writes({:sort, st}), do: [st.out_node]
  defp stage_writes({:cumulative_scan, st}), do: [st.out_node]
  defp stage_writes({:conv, st}), do: [st.out_node]
  defp stage_writes({:triangular_solve, st}), do: [st.out_node]
  defp stage_writes({:fft, st}), do: [st.out_node]
  defp stage_writes({:eigh, st}), do: st.outputs
  defp stage_writes({:svd, st}), do: st.outputs
  defp stage_writes({:cholesky, st}), do: [st.out_node]
  defp stage_writes({:lu, st}), do: st.outputs
  defp stage_writes({:solve, st}), do: [st.out_node]
  defp stage_writes({:determinant, st}), do: [st.out_node]
  defp stage_writes({:qr, st}), do: st.outputs
  defp stage_writes({:top_k, st}), do: st.outputs
  defp stage_writes({:weighted_combine, st}), do: [st.out_node]
  defp stage_writes({:quant_quantize, st}), do: st.outputs
  defp stage_writes({:quant_dequantize, st}), do: [st.out_node]
  defp stage_writes({:quant_matmul, st}), do: [st.out_node]
  defp stage_writes({:gather_quant_matmul, st}), do: [st.out_node]
  defp stage_writes({:dot, st}), do: [st.out_node]
  defp stage_writes({:dot_fused, st}), do: [st.out_node]
  defp stage_writes({:transpose, st}), do: [st.out_node]
  defp stage_writes({:slice, st}), do: [st.out_node]
  defp stage_writes({:put_slice, st}), do: [st.out_node]
  defp stage_writes({:reverse, st}), do: [st.out_node]
  defp stage_writes({:pad, st}), do: [st.out_node]
  defp stage_writes({:gather, st}), do: [st.out_node]
  defp stage_writes({:indexed_scatter, st}), do: [st.out_node]
  defp stage_writes({:concatenate, st}), do: [st.out_node]
  defp stage_writes({:cond, st}), do: st.outputs
  defp stage_writes({:while, st}), do: st.outputs
  defp stage_writes({:custom_kernel, st}), do: st.outputs

  defp stage_reads({:fused_elem, st}), do: st.inputs
  defp stage_reads({:view_alias, st}), do: [st.src]
  defp stage_reads({:rms_norm, st}), do: [st.input | if(st.gamma, do: [st.gamma], else: [])]

  defp stage_reads({:layer_norm, st}) do
    [st.input] ++
      if(st.gamma, do: [st.gamma], else: []) ++
      if(st.beta, do: [st.beta], else: [])
  end

  defp stage_reads({:cross_entropy_soft, st}), do: [st.logits, st.targets]
  defp stage_reads({:cross_entropy_idx, st}), do: [st.logits, st.indices]

  defp stage_reads({:rope, st}) do
    [st.input, st.cos, st.sin] ++
      if(Map.get(st, :norm_gamma), do: [st.norm_gamma], else: []) ++
      if(Map.get(st, :scatter_target), do: [st.scatter_target], else: []) ++
      Map.get(st, :scatter_dyn_start_ids, [])
  end

  defp stage_reads({:qkv_post, st}) do
    [st.q_input, st.k_input, st.v_input, st.cos, st.sin, st.k_target, st.v_target] ++
      if(st.q_norm_gamma, do: [st.q_norm_gamma], else: []) ++
      if(st.k_norm_gamma, do: [st.k_norm_gamma], else: []) ++
      st.scatter_dyn_start_ids
  end

  defp stage_reads({:split_elem, st}), do: [st.src | st.extra_inputs]
  defp stage_reads({:softmax, st}), do: [st.input | if(st.mask, do: [st.mask], else: [])]

  defp stage_reads({:flash_attention, st}),
    do: if(Map.get(st, :mask), do: [st.q, st.k, st.v, st.mask], else: [st.q, st.k, st.v])

  defp stage_reads({:reduce, st}), do: [st.input]
  defp stage_reads({:arg_reduce, st}), do: [st.input]
  defp stage_reads({:custom_reduce, st}), do: [st.input, st.acc]
  defp stage_reads({:window_reduce, st}), do: [st.input]
  defp stage_reads({:custom_window_reduce, st}), do: [st.input, st.acc]
  defp stage_reads({:window_scatter, st}), do: [st.input, st.source, st.init_value]
  defp stage_reads({:sort, st}), do: [st.input]
  defp stage_reads({:cumulative_scan, st}), do: [st.input]
  defp stage_reads({:conv, st}), do: [st.input, st.kernel]
  defp stage_reads({:triangular_solve, st}), do: [st.a, st.b]
  defp stage_reads({:fft, st}), do: [st.input]
  defp stage_reads({:eigh, st}), do: [st.input]
  defp stage_reads({:svd, st}), do: [st.input]
  defp stage_reads({:cholesky, st}), do: [st.input]
  defp stage_reads({:lu, st}), do: [st.input]
  defp stage_reads({:solve, st}), do: [st.a, st.b]
  defp stage_reads({:determinant, st}), do: [st.input]
  defp stage_reads({:qr, st}), do: [st.input]
  defp stage_reads({:top_k, st}), do: [st.input]

  defp stage_reads({:weighted_combine, st}) do
    [st.x, st.weights] ++ if(st.residual, do: [st.residual], else: [])
  end

  defp stage_reads({:quant_quantize, st}), do: [st.input]

  defp stage_reads({:quant_dequantize, st}),
    do: if(st.biases, do: [st.packed, st.scales, st.biases], else: [st.packed, st.scales])

  defp stage_reads({:quant_matmul, st}) do
    [st.x, st.packed, st.scales] ++
      if(st.biases, do: [st.biases], else: []) ++
      if(Map.get(st, :residual), do: [st.residual], else: [])
  end

  defp stage_reads({:gather_quant_matmul, st}) do
    [st.x, st.packed, st.scales, st.rhs_indices] ++
      if(st.biases, do: [st.biases], else: []) ++
      if(st.lhs_indices, do: [st.lhs_indices], else: [])
  end

  defp stage_reads({:dot, st}), do: [st.lhs, st.rhs]

  defp stage_reads({:dot_fused, st}) do
    extra = Enum.reject(st.epilogue.inputs, &(&1 == st.dot.out_node))
    [st.dot.lhs, st.dot.rhs | extra]
  end

  defp stage_reads({:transpose, st}), do: [st.input]
  defp stage_reads({:slice, st}), do: [st.input | st.dyn_start_ids]
  defp stage_reads({:put_slice, st}), do: [st.target, st.slice | st.dyn_start_ids]
  defp stage_reads({:reverse, st}), do: [st.input]
  defp stage_reads({:pad, st}), do: [st.input, st.pad_value]
  defp stage_reads({:gather, st}), do: [st.input, st.indices]
  defp stage_reads({:indexed_scatter, st}), do: [st.target, st.indices, st.updates]
  defp stage_reads({:concatenate, st}), do: Enum.map(st.inputs, & &1.id)
  defp stage_reads({:cond, st}), do: st.inputs
  defp stage_reads({:while, st}), do: st.inputs

  defp stage_reads({:custom_kernel, st}),
    do: st.inputs ++ Map.get(st, :scalar_inputs, [])

  defp collect_stage_nested_buffers({:cond, st}) do
    subs =
      Enum.flat_map(st.clauses, fn c -> [c.pred_sub, c.branch_sub] end) ++ [st.else_sub]

    subs
    |> Enum.flat_map(&collect_sub_buffers/1)
    |> Enum.uniq_by(& &1.node_id)
  end

  defp collect_stage_nested_buffers({:while, st}) do
    (st.state_buffers ++ collect_sub_buffers(st.cond_sub) ++ collect_sub_buffers(st.body_sub))
    |> Enum.uniq_by(& &1.node_id)
  end

  defp collect_stage_nested_buffers(_), do: []

  defp collect_sub_buffers(sub) do
    sub.local_buffers ++ Enum.flat_map(sub.stages, &collect_stage_nested_buffers/1)
  end

  defp decode_min_vec(d) when is_integer(d) do
    cond do
      d <= 32 -> 1
      d <= 64 -> 2
      d <= 128 -> 4
      true -> 8
    end
  end

  defp use_flash_decode?(st) do
    d = st.head_dim

    Map.get(st, :mask_kind) == :kv_mask or
      (SymDim.static_int?(st.seq) and st.seq >= 1 and st.seq <= 8 and
         is_integer(d) and d >= 8 and d <= 256 and rem(d, decode_min_vec(d)) == 0)
  end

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

  defp uses_shared_memory?(graph) do
    Enum.any?(Graph.all_stages(graph), fn
      {:softmax, _} ->
        true

      {:rms_norm, _} ->
        true

      {:layer_norm, _} ->
        true

      {:cross_entropy_soft, _} ->
        true

      {:cross_entropy_idx, _} ->
        true

      {:reduce, st} ->
        block_parallel_reduce?(st)

      {:arg_reduce, st} ->
        block_parallel_arg_reduce?(st)

      {:fft, st} ->
        static_pow2_smem_fft?(st)

      {:sort, st} ->
        match?({kind, _} when kind in [:smem_bitonic, :global_bitonic], gpu_sort_strategy(st))

      {:eigh, _} ->
        true

      {:svd, _} ->
        true

      {:cholesky, _} ->
        true

      {:lu, _} ->
        true

      {:solve, _} ->
        true

      {:determinant, st} ->
        not gpu_det_small?(st)

      {:qr, _} ->
        true

      _ ->
        false
    end)
  end

  defp uses_atomic?(graph) do
    Enum.any?(Graph.all_stages(graph), fn
      {:indexed_scatter, %{op: :indexed_add, type: type}} ->
        type in [{:f, 32}, {:s, 32}, {:u, 32}, {:c, 64}] or scatter_f32_atomic?(type)

      {:window_scatter, %{type: type}} ->
        type in [{:f, 32}, {:s, 32}, {:u, 32}] or scatter_f32_atomic?(type)

      _ ->
        false
    end)
  end

  defp block_parallel_reduce?(st) do
    in_dims = Tuple.to_list(st.input_shape)
    rank = length(in_dims)
    red_axes = st.axes
    contiguous_suffix? = red_axes == Enum.to_list((rank - length(red_axes))..(rank - 1)//1)
    red_size = red_axes |> Enum.map(&Enum.at(in_dims, &1)) |> Enum.reduce(1, &SymDim.mul(&2, &1))
    not SymDim.static_eq?(st.size, 0) and contiguous_suffix? and SymDim.static_gte?(red_size, 32)
  end

  defp block_parallel_arg_reduce?(st) do
    in_dims = Tuple.to_list(st.input_shape)
    rank = length(in_dims)
    red_axes = st.axes

    contiguous_suffix? =
      red_axes != [] and red_axes == Enum.to_list((rank - length(red_axes))..(rank - 1)//1)

    red_size = red_axes |> Enum.map(&Enum.at(in_dims, &1)) |> Enum.reduce(1, &SymDim.mul(&2, &1))

    not SymDim.static_eq?(st.size, 0) and
      not SymDim.static_eq?(red_size, 0) and
      contiguous_suffix? and
      (not SymDim.static_int?(red_size) or red_size >= 64)
  end

  defp flash_attention_stage_ids(graph) do
    Graph.all_stages(graph)
    |> Enum.flat_map(fn
      {:flash_attention, st} -> [st.id]
      _ -> []
    end)
    |> Enum.uniq()
  end

  defp strip_comptime_if_blocks(blob) do
    {kept_rev, _skip} =
      blob
      |> String.split("\n")
      |> Enum.reduce({[], nil}, fn line, {acc, skip_indent} ->
        trimmed = String.trim_leading(line)

        if trimmed == "" or String.starts_with?(trimmed, "#") do
          {acc, skip_indent}
        else
          indent = byte_size(line) - byte_size(trimmed)

          cond do
            skip_indent != nil and indent > skip_indent ->
              {acc, skip_indent}

            skip_indent != nil and indent == skip_indent and
                (String.starts_with?(trimmed, "elif ") or String.starts_with?(trimmed, "else:") or
                   String.starts_with?(trimmed, "comptime elif ") or
                   String.starts_with?(trimmed, "comptime else:")) ->
              {acc, skip_indent}

            String.starts_with?(trimmed, "comptime if ") ->
              {acc, indent}

            true ->
              {[line | acc], nil}
          end
        end
      end)

    kept_rev |> Enum.reverse() |> Enum.join("\n")
  end

  defp strip_mojo_comments(src) do
    src
    |> String.split("\n")
    |> Enum.map_join("\n", fn line ->
      Regex.replace(~r/"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|#.*$/, line, fn
        <<"#", _::binary>> -> ""
        str -> str
      end)
    end)
  end

  defp order_inputs_by_appearance(nodes, input_ids) do
    input_set = MapSet.new(input_ids)

    seen_in_order =
      nodes
      |> Enum.flat_map(& &1.args)
      |> Enum.filter(&MapSet.member?(input_set, &1))
      |> Enum.uniq()

    seen_set = MapSet.new(seen_in_order)
    remaining = Enum.reject(input_ids, &MapSet.member?(seen_set, &1))
    seen_in_order ++ remaining
  end

  defp deduplicate_gpu_kernels(kernel_defs, launch_stmts) do
    blocks =
      kernel_defs
      |> flatten_gpu_kernel_defs()
      |> Enum.flat_map(fn
        {:custom_def, raw} -> [{:custom_def, raw}]
        src -> split_top_level_gpu_defs(src)
      end)

    {kept_rev, _seen, rename_map} =
      Enum.reduce(blocks, {[], %{}, %{}}, fn
        {:custom_def, raw}, {kept, seen, renames} ->
          {[{:custom_def, raw} | kept], seen, renames}

        block, {kept, seen, renames} ->
          case canonicalize_gpu_kernel_def(block) do
            {:ok, kname, hash} ->
              case Map.fetch(seen, hash) do
                {:ok, canon_kname} ->
                  {kept, seen, Map.put(renames, kname, canon_kname)}

                :error ->
                  {[block | kept], Map.put(seen, hash, kname), renames}
              end

            :skip ->
              {[block | kept], seen, renames}
          end
      end)

    kept_defs = Enum.reverse(kept_rev)

    if map_size(rename_map) == 0 do
      {kept_defs, launch_stmts}
    else
      rewritten_launches =
        Enum.map(
          launch_stmts,
          &map_compiler_chunks(&1, fn s -> rewrite_gpu_kernel_names(s, rename_map) end)
        )

      {kept_defs, rewritten_launches}
    end
  end

  defp flatten_gpu_kernel_defs(defs) when is_list(defs) do
    Enum.flat_map(defs, &flatten_gpu_kernel_defs/1)
  end

  defp flatten_gpu_kernel_defs(""), do: []
  defp flatten_gpu_kernel_defs({:custom_def, ""}), do: []
  defp flatten_gpu_kernel_defs({:custom_def, raw}) when is_binary(raw), do: [{:custom_def, raw}]
  defp flatten_gpu_kernel_defs(src) when is_binary(src), do: [src]

  defp split_top_level_gpu_defs(""), do: []

  defp split_top_level_gpu_defs(src) do
    src
    |> String.trim()
    |> case do
      "" ->
        []

      trimmed ->
        Regex.split(~r/\n\n(?=(?:def |struct |@|comptime ))/, trimmed)
        |> Enum.map(&String.trim/1)
        |> Enum.reject(&(&1 == ""))
    end
  end

  defp canonicalize_gpu_kernel_def(block) do
    case Regex.run(
           ~r/\Adef\s+((?:_gpu_stage_|_gpu_fa_sm_)[A-Za-z0-9_]+)\((.*?)\):\n(.*)\z/s,
           block
         ) do
      [_, kname, params_str, body_str] ->
        param_lines =
          params_str
          |> String.split("\n")
          |> Enum.map(&String.trim/1)
          |> Enum.reject(&(&1 == ""))

        parsed_params =
          Enum.reduce_while(param_lines, [], fn line, acc ->
            case Regex.run(~r/\A([A-Za-z_][A-Za-z0-9_]*)\s*:\s*(.+?)\s*,?\z/, line) do
              [_, pname, ptype] -> {:cont, [{pname, ptype} | acc]}
              _ -> {:halt, :error}
            end
          end)

        case parsed_params do
          :error ->
            :skip

          rev_params ->
            params = Enum.reverse(rev_params)
            stripped_body = strip_mojo_comments(body_str)

            kwarg_names =
              Regex.scan(~r/[(\[,]\s*([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)/, stripped_body)
              |> MapSet.new(fn [_, k] -> k end)

            param_map =
              params
              |> Enum.with_index()
              |> Enum.reduce(%{}, fn {{pname, _ptype}, idx}, acc ->
                if pname == "_" or MapSet.member?(kwarg_names, pname),
                  do: acc,
                  else: Map.put(acc, pname, "_p#{idx}")
              end)

            canon_params =
              Enum.map_join(params, "\n", fn {pname, ptype} ->
                "    #{Map.get(param_map, pname, pname)}: #{ptype},"
              end)

            local_names =
              Regex.scan(
                ~r/\b(?:var|comptime|def|for)\s+(?!if\b|for\b)([A-Za-z_][A-Za-z0-9_]*)\b/,
                stripped_body
              )
              |> Enum.map(fn [_, lname] -> lname end)
              |> Enum.uniq()
              |> Enum.reject(
                &(&1 == "_" or Map.has_key?(param_map, &1) or MapSet.member?(kwarg_names, &1))
              )

            local_map =
              local_names
              |> Enum.with_index()
              |> Map.new(fn {lname, idx} -> {lname, "_l#{idx}"} end)

            rename_map = Map.merge(local_map, param_map)

            canon_body =
              Regex.replace(
                ~r/"(?:\\.|[^"\\])*"|(?<![A-Za-z0-9_.])([A-Za-z_][A-Za-z0-9_]*)(?![A-Za-z0-9_])/,
                stripped_body,
                fn
                  full, "" -> full
                  full, ident -> Map.get(rename_map, ident, full)
                end
              )

            hash = :crypto.hash(:sha256, canon_params <> "\n---\n" <> canon_body)
            {:ok, kname, hash}
        end

      _ ->
        :skip
    end
  end

  defp rewrite_gpu_kernel_names(stmt, rename_map) do
    Regex.replace(
      ~r/(?<![A-Za-z0-9_])((?:_gpu_stage_|_gpu_fa_sm_)[A-Za-z0-9_]+)(?![A-Za-z0-9_])/,
      stmt,
      fn full, name -> Map.get(rename_map, name, full) end
    )
  end

  defp deduplicate_gpu_host_launches(launch_stmts, all_nodes) do
    analyzed =
      Enum.map(launch_stmts, fn stmt ->
        case analyze_gpu_host_launch(stmt, all_nodes) do
          {:ok, info} -> {:cand, stmt, info}
          :skip -> {:raw, stmt}
        end
      end)

    counts =
      Enum.reduce(analyzed, %{}, fn
        {:cand, _stmt, %{hash: h}}, acc -> Map.update(acc, h, 1, &(&1 + 1))
        _, acc -> acc
      end)

    {rewritten_stmts, {helpers_rev, _assigned}} =
      Enum.map_reduce(analyzed, {[], %{}}, fn
        {:raw, stmt}, acc ->
          {stmt, acc}

        {:cand, stmt, info}, {helpers, assigned} = acc ->
          if Map.get(counts, info.hash, 0) < 2 do
            {stmt, acc}
          else
            {fn_name, new_acc} =
              case Map.fetch(assigned, info.hash) do
                {:ok, existing} ->
                  {existing, acc}

                :error ->
                  idx = map_size(assigned)
                  name = "_gpu_dispatch_dedup_#{idx}"
                  helper = emit_gpu_dispatch_dedup_helper(name, info)
                  {name, {[helper | helpers], Map.put(assigned, info.hash, name)}}
              end

            call = "        #{fn_name}(#{Enum.join(info.call_args, ", ")})"
            {call, new_acc}
          end
      end)

    dispatch_defs =
      helpers_rev
      |> Enum.reverse()
      |> Enum.join("\n\n")

    {rewritten_stmts, dispatch_defs}
  end

  defp analyze_gpu_host_launch(stmt, _all_nodes) when is_list(stmt), do: :skip

  defp analyze_gpu_host_launch(stmt, all_nodes) do
    heavy? =
      String.contains?(stmt, "flash_attention(") or
        String.contains?(stmt, "mha_gpu_naive(") or
        String.contains?(stmt, "matmul[") or
        String.contains?(stmt, "matmul(") or
        String.contains?(stmt, "batched_matmul(") or
        String.contains?(stmt, "enqueue_apple_matmul_8x8[") or
        String.contains?(stmt, "vendor_blas.") or
        String.contains?(stmt, "vendor_matmul[")

    unsafe? =
      String.contains?(strip_comptime_if_blocks(stmt), "enqueue_function") or
        String.contains?(stmt, "DeviceBuffer") or
        String.contains?(stmt, "while ") or
        String.contains?(stmt, "if _gpred_") or
        String.contains?(stmt, "if _cpred_") or
        String.contains?(stmt, "_sc_on_dev_") or
        String.contains?(stmt, "_sptr") or
        Regex.match?(~r/\bvar\s+d_\d+\b/, stmt)

    if not heavy? or unsafe? do
      :skip
    else
      # Ensure every d_<id> is only used via d_<id>.unsafe_ptr()
      bare_d? = Regex.match?(~r/(?<![A-Za-z0-9_.])d_\d+\b(?!\.unsafe_ptr\(\))/, stmt)

      buf_ids =
        Regex.scan(~r/(?<![A-Za-z0-9_.])d_(\d+)\.unsafe_ptr\(\)/, stmt)
        |> Enum.map(fn [_, id_str] -> String.to_integer(id_str) end)
        |> Enum.uniq()

      if bare_d? or buf_ids == [] or not Enum.all?(buf_ids, &Map.has_key?(all_nodes, &1)) do
        :skip
      else
        dim_ids =
          Regex.scan(~r/(?<![A-Za-z0-9_.])_dim_(\d+)(?![A-Za-z0-9_])/, stmt)
          |> Enum.map(fn [_, id_str] -> String.to_integer(id_str) end)
          |> Enum.uniq()

        warmed_ids =
          Regex.scan(~r/\bst\[\]\._fa_warmed_(\d+)\b/, stmt)
          |> Enum.map(fn [_, id_str] -> String.to_integer(id_str) end)
          |> Enum.uniq()

        uses_st? = length(warmed_ids) == 1
        first_warmed = List.first(warmed_ids)

        stmt_without_warmed =
          if uses_st?,
            do: String.replace(stmt, "st[]._fa_warmed_#{first_warmed}", "_fa_w"),
            else: stmt

        if length(warmed_ids) > 1 or
             Regex.match?(~r/(?<![A-Za-z0-9_.])st\b/, stmt_without_warmed) do
          :skip
        else
          # Dedent 4 spaces (8 -> 4)
          lines = String.split(stmt, "\n")

          if Enum.all?(lines, fn l -> l == "" or String.starts_with?(l, "        ") end) do
            dedented =
              Enum.map_join(lines, "\n", fn
                "" -> ""
                <<"    ", rest::binary>> -> rest
              end)
              |> then(fn s ->
                if uses_st?,
                  do: String.replace(s, "st[]._fa_warmed_#{first_warmed}", "_fa_w"),
                  else: s
              end)
              |> strip_mojo_comments()

            buf_ren =
              buf_ids
              |> Enum.with_index()
              |> Map.new(fn {id, idx} -> {id, "_p#{idx}"} end)

            dim_ren =
              dim_ids
              |> Enum.with_index()
              |> Map.new(fn {id, idx} -> {"_dim_#{id}", "_d#{idx}"} end)

            kwarg_names =
              Regex.scan(~r/[(\[,]\s*([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)/, dedented)
              |> MapSet.new(fn [_, k] -> k end)

            local_names =
              Regex.scan(
                ~r/\b(?:var|comptime|for)\s+(?!if\b|for\b)([A-Za-z_][A-Za-z0-9_]*)\b/,
                dedented
              )
              |> Enum.map(fn [_, lname] -> lname end)
              |> Enum.uniq()
              |> Enum.reject(&(&1 in ["_", "_fa_w"] or MapSet.member?(kwarg_names, &1)))

            local_ren =
              local_names
              |> Enum.with_index()
              |> Map.new(fn {lname, idx} -> {lname, "_l#{idx}"} end)

            body_bufs =
              Regex.replace(
                ~r/(?<![A-Za-z0-9_.])d_(\d+)\.unsafe_ptr\(\)/,
                dedented,
                fn _full, id_str -> Map.fetch!(buf_ren, String.to_integer(id_str)) end
              )

            id_ren = Map.merge(local_ren, dim_ren)

            body_canon =
              Regex.replace(
                ~r/"(?:\\.|[^"\\])*"|(?<![A-Za-z0-9_.])([A-Za-z_][A-Za-z0-9_]*)(?![A-Za-z0-9_])/,
                body_bufs,
                fn
                  full, "" -> full
                  full, ident -> Map.get(id_ren, ident, full)
                end
              )

            params =
              ["    ctx: Pointer[DeviceContext[], MutAnyOrigin],"] ++
                if(uses_st?, do: ["    mut _fa_w: Atomic[Int32],"], else: []) ++
                Enum.with_index(buf_ids, fn id, idx ->
                  sc = Types.buffer_scalar(Map.fetch!(all_nodes, id).type)
                  "    _p#{idx}: Pointer[#{sc}, MutAnyOrigin],"
                end) ++
                Enum.with_index(dim_ids, fn _id, idx ->
                  "    _d#{idx}: Int64,"
                end)

            call_args =
              ["ctx"] ++
                if(uses_st?, do: ["st[]._fa_warmed_#{first_warmed}"], else: []) ++
                Enum.map(buf_ids, &"d_#{&1}.unsafe_ptr()") ++
                Enum.map(dim_ids, &"_dim_#{&1}")

            sig = Enum.join(params, "\n") <> "\n---\n" <> body_canon

            {:ok,
             %{
               hash: :crypto.hash(:sha256, sig),
               params: params,
               call_args: call_args,
               body: body_canon
             }}
          else
            :skip
          end
        end
      end
    end
  end

  defp emit_gpu_dispatch_dedup_helper(name, info) do
    """
    @no_inline
    def #{name}(
    #{Enum.join(info.params, "\n")}
    ) raises:
    #{info.body}
    """
    |> String.trim_trailing()
  end

  defp extract_launch_kernels(launches_blob, kernels_code) do
    defined_names =
      Regex.scan(~r/^def\s+([A-Za-z_][A-Za-z0-9_]*)\s*[\[(]/m, kernels_code)
      |> MapSet.new(fn [_, name] -> name end)

    unconditional_blob = strip_comptime_if_blocks(launches_blob)

    all_kernels =
      Regex.scan(
        ~r/enqueue_function\[([A-Za-z_][A-Za-z0-9_]*(?:\[[^\]]+\])?)\]\(/,
        unconditional_blob
      )
      |> Enum.map(fn [_, expr] -> expr end)
      |> Enum.uniq()
      |> Enum.filter(fn expr ->
        base = expr |> String.split("[", parts: 2) |> hd()
        MapSet.member?(defined_names, base)
      end)

    {cached, hip_custom} =
      Enum.split_with(all_kernels, fn expr ->
        base = expr |> String.split("[", parts: 2) |> hd()

        String.starts_with?(base, "_gpu_stage_") or
          String.starts_with?(base, "_gpu_fa_sm_") or
          String.starts_with?(base, "_dfm_gpu_") or
          String.starts_with?(base, "_dfm_apple_")
      end)

    {cached, hip_custom}
  end

  defp emit_state_struct(cached_kernels, hip_custom_kernels, fa_stage_ids) do
    fn_fields =
      cached_kernels
      |> Enum.with_index()
      |> Enum.map_join("\n", fn {_k, idx} -> "    var _fn_#{idx}: UInt64" end)

    fn_zero_inits =
      cached_kernels
      |> Enum.with_index()
      |> Enum.map_join("\n", fn {_k, idx} -> "        self._fn_#{idx} = 0" end)

    fn_compile_inits =
      cached_kernels
      |> Enum.with_index()
      |> Enum.map_join("\n", fn {k, idx} ->
        """
                    var _f_#{idx} = ctx.compile_function[#{k}]()
                    var _p_#{idx} = alloc(Layout[type_of(_f_#{idx})](length=1)).unsafe_leak()
                    _p_#{idx}.unsafe_write(_f_#{idx}^)
                    self._fn_#{idx} = UInt64(Int(_p_#{idx}))
        """
        |> String.trim_trailing()
      end)

    hip_precompile_lines =
      case hip_custom_kernels do
        [] ->
          ""

        kernels ->
          indent = if cached_kernels == [], do: "        ", else: "            "

          "#{indent}if ctx.api() == \"hip\":\n" <>
            Enum.map_join(kernels, "\n", fn k ->
              "#{indent}    _ = ctx.compile_function[#{k}]()"
            end)
      end

    ctx_touch =
      if cached_kernels == [] and hip_custom_kernels == [], do: "        _ = ctx", else: ""

    fa_fields =
      Enum.map_join(fa_stage_ids, "\n", fn id ->
        "    var _fa_warmed_#{id}: Atomic[Int32]"
      end)

    fa_inits =
      Enum.map_join(fa_stage_ids, "\n", fn id ->
        "        self._fa_warmed_#{id} = Atomic[Int32](Int32(0))"
      end)

    fields_block =
      ["    var _dummy: Int64", fn_fields, fa_fields]
      |> Enum.reject(&(&1 == ""))
      |> Enum.join("\n")

    compile_body =
      [fn_compile_inits, hip_precompile_lines]
      |> Enum.reject(&(&1 == ""))
      |> Enum.join("\n")

    guarded_compile =
      cond do
        cached_kernels != [] and compile_body != "" ->
          """
                  try:
          #{compile_body}
                  except e:
                      self._free_fns()
                      raise e^
          """
          |> String.trim_trailing()

        compile_body != "" ->
          compile_body

        true ->
          ""
      end

    init_block =
      [
        ctx_touch,
        "        self._dummy = 0",
        fn_zero_inits,
        fa_inits,
        guarded_compile
      ]
      |> Enum.reject(&(&1 == ""))
      |> Enum.join("\n")

    deinit_block =
      if cached_kernels == [] do
        ""
      else
        free_stmts =
          cached_kernels
          |> Enum.with_index()
          |> Enum.map_join("\n", fn {k, idx} ->
            """
                    if self._fn_#{idx} != 0:
                        var _d_#{idx} = Pointer[DeviceContext[], MutAnyOrigin](unsafe_from_address=Int(self._fn_#{idx}))
                        var _fp_#{idx} = Pointer[type_of(_d_#{idx}[].compile_function[#{k}]()), MutAnyOrigin](unsafe_from_address=Int(self._fn_#{idx}))
                        _fp_#{idx}.unsafe_deinit_pointee()
                        _fp_#{idx}.unsafe_free()
                        self._fn_#{idx} = 0
            """
            |> String.trim_trailing()
          end)

        "\n\n    def _free_fns(mut self):\n#{free_stmts}\n\n    def __deinit__(deinit self):\n        self._free_fns()"
      end

    """
    struct _DfmGpuState(Movable):
    #{fields_block}

        def __init__(out self, ctx: DeviceContext[]) raises:
    #{init_block}#{deinit_block}
    """
    |> String.trim_trailing()
  end

  defp emit_lifecycle_entry(graph, launch_stmts, scratch, cached_kernels, scalar_only_ids) do
    needs_sptr? =
      not SymDim.static_eq?(scratch.total_bytes, 0) or MapSet.size(scalar_only_ids) > 0

    scratch_bind =
      if needs_sptr? do
        """
                var _raw_scratch = Pointer[DeviceBuffer[DType.uint8], MutAnyOrigin](unsafe_from_address=Int(scratch_addr))
                var _sptr = _raw_scratch[].unsafe_ptr()
        """
        |> String.trim_trailing()
      else
        "        _ = scratch_addr"
      end

    in_views =
      Enum.map_join(graph.inputs, "\n", fn inp ->
        if MapSet.member?(scalar_only_ids, inp.node_id) do
          sc = Types.mojo_scalar(inp.type)

          """
                  var _sc_on_dev_#{inp.node_id}: UInt64 = UInt64(0)
                  var _sc_bits_#{inp.node_id}: UInt64 = scalars_ptr[unsafe_offset=#{inp.slot}]
                  var _sc_ptr_#{inp.node_id} = Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(_sptr))
                  if dev_ins[unsafe_offset=#{inp.slot}] != 0:
                      var _raw_in_#{inp.node_id} = Pointer[DeviceBuffer[DType.uint8], MutAnyOrigin](unsafe_from_address=Int(dev_ins[unsafe_offset=#{inp.slot}]))
                      _sc_on_dev_#{inp.node_id} = UInt64(1)
                      _sc_ptr_#{inp.node_id} = Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(_raw_in_#{inp.node_id}[].unsafe_ptr()))
          """
          |> String.trim_trailing()
        else
          dt = Types.buffer_dtype(inp.type)
          sc = Types.buffer_scalar(inp.type)
          cnt = SymDim.to_mojo_int(Types.buffer_elem_count(SymDim.max_one(inp.size), inp.type))

          """
                  var _raw_in_#{inp.node_id} = Pointer[DeviceBuffer[DType.uint8], MutAnyOrigin](unsafe_from_address=Int(dev_ins[unsafe_offset=#{inp.slot}]))
                  var d_#{inp.node_id} = DeviceBuffer[#{dt}](ctx[], _raw_in_#{inp.node_id}[].unsafe_ptr().unsafe_bitcast[#{sc}](), #{cnt}, owning=False)
          """
          |> String.trim_trailing()
        end
      end)

    out_views =
      Enum.map_join(graph.outputs, "\n", fn out ->
        dt = Types.buffer_dtype(out.type)
        sc = Types.buffer_scalar(out.type)
        cnt = SymDim.to_mojo_int(Types.buffer_elem_count(SymDim.max_one(out.size), out.type))

        """
                var _raw_out_#{out.slot} = Pointer[DeviceBuffer[DType.uint8], MutAnyOrigin](unsafe_from_address=Int(dev_outs[unsafe_offset=#{out.slot}]))
                var out_#{out.slot} = DeviceBuffer[#{dt}](ctx[], _raw_out_#{out.slot}[].unsafe_ptr().unsafe_bitcast[#{sc}](), #{cnt}, owning=False)
        """
        |> String.trim_trailing()
      end)

    primary_out_aliases =
      graph.outputs
      |> Enum.uniq_by(& &1.node_id)
      |> Enum.reject(fn out -> Enum.any?(graph.inputs, &(&1.node_id == out.node_id)) end)
      |> Enum.map_join("\n", fn out ->
        dt = Types.buffer_dtype(out.type)
        sc = Types.buffer_scalar(out.type)
        cnt = SymDim.to_mojo_int(Types.buffer_elem_count(SymDim.max_one(out.size), out.type))

        "        var d_#{out.node_id} = DeviceBuffer[#{dt}](ctx[], _raw_out_#{out.slot}[].unsafe_ptr().unsafe_bitcast[#{sc}](), #{cnt}, owning=False)"
      end)

    all_scratch_bufs =
      (graph.temp_buffers ++ Enum.flat_map(graph.stages, &collect_stage_nested_buffers/1))
      |> Enum.uniq_by(& &1.node_id)

    temp_views =
      Enum.map_join(all_scratch_bufs, "\n", fn tmp ->
        dt = Types.buffer_dtype(tmp.type)
        sc = Types.buffer_scalar(tmp.type)
        cnt = SymDim.to_mojo_int(Types.buffer_elem_count(SymDim.max_one(tmp.size), tmp.type))
        off = SymDim.to_mojo_int(Map.fetch!(scratch.temp_offsets, tmp.node_id))

        "        var d_#{tmp.node_id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{off}).unsafe_bitcast[#{sc}](), #{cnt}, owning=False)"
      end)

    raw_launch_chunks =
      launch_stmts
      |> join_launch_docs("\n")
      |> launch_chunks()

    compiler_launch_blob =
      raw_launch_chunks
      |> Enum.flat_map(fn
        {:compiler, text} -> [text]
        {:user_launch, _} -> []
      end)
      |> Enum.join("\n")

    buf_decl_blob =
      [in_views, out_views, primary_out_aliases, temp_views, compiler_launch_blob]
      |> Enum.join("\n")

    device_buf_vars =
      Regex.scan(~r/\bvar\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*DeviceBuffer\[/, buf_decl_blob)
      |> MapSet.new(fn [_, name] -> name end)

    fn_binds =
      cached_kernels
      |> Enum.with_index()
      |> Enum.map_join("\n", fn {k, idx} ->
        "        var _fp_#{idx} = Pointer[type_of(ctx[].compile_function[#{k}]()), MutAnyOrigin](unsafe_from_address=Int(st[]._fn_#{idx}))"
      end)

    launch_chunks_rewritten =
      Enum.map(raw_launch_chunks, fn
        {:compiler, text} ->
          {:compiler, rewrite_cached_launches(text, cached_kernels, device_buf_vars)}

        {:user_launch, raw} ->
          {:user_launch, raw}
      end)

    extra_d2d_copies =
      graph.outputs
      |> Enum.with_index()
      |> Enum.flat_map(fn {out, idx} ->
        is_input? = Enum.any?(graph.inputs, &(&1.node_id == out.node_id))
        earlier_same? = Enum.any?(Enum.take(graph.outputs, idx), &(&1.node_id == out.node_id))

        cond do
          not (is_input? or earlier_same?) or SymDim.static_eq?(out.size, 0) ->
            []

          SymDim.always_positive?(out.size) ->
            [
              "        if Int(out_#{out.slot}.unsafe_ptr()) != Int(d_#{out.node_id}.unsafe_ptr()):\n            out_#{out.slot}.enqueue_copy_from(d_#{out.node_id})"
            ]

          true ->
            [
              "        if #{SymDim.to_mojo_int(out.size)} > 0 and Int(out_#{out.slot}.unsafe_ptr()) != Int(d_#{out.node_id}.unsafe_ptr()):\n            out_#{out.slot}.enqueue_copy_from(d_#{out.node_id})"
            ]
        end
      end)
      |> Enum.join("\n")

    {in_views, primary_out_aliases, temp_views, launches} =
      eliminate_unneeded_device_buffers(
        in_views,
        primary_out_aliases,
        temp_views,
        launch_chunks_rewritten,
        extra_d2d_copies
      )

    body_sections =
      [
        scratch_bind,
        in_views,
        out_views,
        primary_out_aliases,
        temp_views,
        fn_binds,
        launches,
        extra_d2d_copies,
        "        if do_sync != 0:\n            ctx[].synchronize()"
      ]
      |> Enum.reject(&(&1 == ""))

    max_dims = length(graph.dynamic_dims)

    used_dims =
      body_sections
      |> Enum.join("\n")
      |> Ops.used_dim_indices()
      |> Enum.filter(&(&1 < max_dims))

    dim_header =
      case used_dims do
        [] ->
          ["        _ = dims_ptr", "        _ = num_dims"]

        idxs ->
          ["        _ = num_dims"] ++
            Enum.map(idxs, fn i -> "        var _dim_#{i} = dims_ptr[unsafe_offset=#{i}]" end)
      end

    exec_body =
      (["        _ = st", "        _ = scalars_ptr"] ++ dim_header ++ body_sections)
      |> Enum.join("\n")

    """
    @export("dfm_gpu_init")
    def dfm_gpu_init(ctx_addr: UInt64) abi("C") -> UInt64:
        try:
            var ctx = Pointer[DeviceContext[], MutAnyOrigin](unsafe_from_address=Int(ctx_addr))
            var state = _DfmGpuState(ctx[])
            var p = alloc(Layout[_DfmGpuState](length=1)).unsafe_leak()
            p.unsafe_write(state^)
            return UInt64(Int(p))
        except:
            return UInt64(0)

    @export("dfm_gpu_exec")
    def dfm_gpu_exec(
        ctx_addr: UInt64,
        state_addr: UInt64,
        scratch_addr: UInt64,
        dev_ins: Pointer[UInt64, MutAnyOrigin],
        dev_outs: Pointer[UInt64, MutAnyOrigin],
        scalars_ptr: Pointer[UInt64, MutAnyOrigin],
        dims_ptr: Pointer[Int64, MutAnyOrigin],
        num_dims: Int64,
        do_sync: c_int,
    ) abi("C") -> c_int:
        try:
            var ctx = Pointer[DeviceContext[], MutAnyOrigin](unsafe_from_address=Int(ctx_addr))
            var st = Pointer[_DfmGpuState, MutAnyOrigin](unsafe_from_address=Int(state_addr))
    #{exec_body}
            return 0
        except:
            return -1

    @export("dfm_gpu_destroy")
    def dfm_gpu_destroy(state_addr: UInt64) abi("C") -> c_int:
        if state_addr == 0:
            return 0
        var p = Pointer[_DfmGpuState, MutAnyOrigin](unsafe_from_address=Int(state_addr))
        p.unsafe_deinit_pointee()
        p.unsafe_free()
        return 0
    """
  end

  defp launch_chunks(""), do: []
  defp launch_chunks(str) when is_binary(str), do: [{:compiler, str}]
  defp launch_chunks(chunks) when is_list(chunks), do: chunks

  defp launch_doc_empty?(""), do: true
  defp launch_doc_empty?([]), do: true
  defp launch_doc_empty?(_), do: false

  defp has_user_launch?(chunks) when is_list(chunks),
    do: Enum.any?(chunks, &match?({:user_launch, _}, &1))

  defp has_user_launch?(_), do: false

  defp render_launch_doc(str) when is_binary(str), do: str

  defp render_launch_doc(chunks) when is_list(chunks) do
    chunks
    |> Enum.map(fn {_tag, text} -> text end)
    |> IO.iodata_to_binary()
  end

  defp render_compiler_launch_doc(str) when is_binary(str), do: str

  defp render_compiler_launch_doc(chunks) when is_list(chunks) do
    chunks
    |> Enum.flat_map(fn
      {:compiler, text} -> [text]
      {:user_launch, _} -> []
    end)
    |> IO.iodata_to_binary()
  end

  defp map_compiler_chunks(str, fun) when is_binary(str), do: fun.(str)

  defp map_compiler_chunks(chunks, fun) when is_list(chunks) do
    Enum.map(chunks, fn
      {:compiler, text} -> {:compiler, fun.(text)}
      {:user_launch, raw} -> {:user_launch, raw}
    end)
  end

  defp join_launch_docs(docs, sep) do
    non_empty = Enum.reject(docs, &launch_doc_empty?/1)

    if Enum.any?(non_empty, &has_user_launch?/1) do
      non_empty
      |> Enum.map(&launch_chunks/1)
      |> Enum.intersperse([{:compiler, sep}])
      |> List.flatten()
      |> coalesce_launch_chunks()
    else
      Enum.map_join(non_empty, sep, &render_launch_doc/1)
    end
  end

  defp coalesce_launch_chunks(chunks) do
    chunks
    |> Enum.reject(fn {_tag, text} -> text == "" end)
    |> Enum.reduce([], fn
      {:compiler, b}, [{:compiler, a} | rest] -> [{:compiler, a <> b} | rest]
      chunk, acc -> [chunk | acc]
    end)
    |> Enum.reverse()
  end

  defp eliminate_unneeded_device_buffers(
         in_views,
         primary_out_aliases,
         temp_views,
         launch_chunks,
         extra_d2d_copies
       ) do
    # Match only compiler-emitted `var d_<id> = DeviceBuffer[...](ctx[], ptr, cnt, owning=False)`
    # lines. Raw user `gpu_launch` chunks (`{:user_launch, raw}`) are never rewritten and instead
    # conservatively pin every `d_<id>` identifier they reference in `needs_dbuf`.
    decl_re =
      ~r/"""(?:\\[\s\S]|(?!""")[^\\])*"""|'''(?:\\[\s\S]|(?!''')[^\\])*'''|"(?:\\(?:\r\n|[\s\S])|[^"\\\n])*"|'(?:\\(?:\r\n|[\s\S])|[^'\\\n])*'|#[^\n]*|^([ \t]*var[ \t]+)(d_\d+)[ \t]*=[ \t]*DeviceBuffer\[[^\]]+\]\(ctx\[\],[ \t]*([^\n\r#"']+?),[ \t]*owning=False\)([ \t]*(?:#[^\n\r]*)?\r?)$/m

    strip_decl_lhs = fn src ->
      matches = Regex.scan(decl_re, src, return: :index)

      {chunks, pos} =
        Enum.reduce(matches, {[], 0}, fn
          [{full_s, full_l}, {p_s, _p_l}, {n_s, n_l}, {a_s, a_l}, {_t_s, _t_l}], {acc, pos}
          when p_s >= 0 and n_s >= 0 and a_s >= 0 ->
            args_str = binary_part(src, a_s, a_l)

            case split_first_top_level_arg(args_str) do
              {:ok, _ptr_expr} ->
                before = binary_part(src, pos, n_s - pos)
                after_name = binary_part(src, n_s + n_l, full_s + full_l - (n_s + n_l))
                {[after_name, "__DECL__", before | acc], full_s + full_l}

              :error ->
                {acc, pos}
            end

          _non_decl, state ->
            state
        end)

      if chunks == [] do
        src
      else
        tail = binary_part(src, pos, byte_size(src) - pos)
        [tail | chunks] |> Enum.reverse() |> IO.iodata_to_binary()
      end
    end

    compiler_launch_parts =
      for {:compiler, text} <- launch_chunks, do: text

    user_launch_dbufs =
      launch_chunks
      |> Enum.flat_map(fn
        {:user_launch, raw} ->
          Regex.scan(~r/\bd_\d+\b/, raw) |> Enum.map(fn [name] -> name end)

        {:compiler, _} ->
          []
      end)
      |> MapSet.new()

    use_blob =
      ([
         strip_decl_lhs.(in_views),
         strip_decl_lhs.(primary_out_aliases),
         strip_decl_lhs.(temp_views)
       ] ++
         Enum.map(compiler_launch_parts, strip_decl_lhs) ++
         [extra_d2d_copies])
      |> Enum.join("\n")

    compiler_launch_blob = Enum.join(compiler_launch_parts, "\n")

    needs_dbuf =
      Regex.scan(~r/(?<![A-Za-z0-9_.])(d_\d+)\b(?!\.unsafe_ptr\(\))/, use_blob)
      |> MapSet.new(fn [_, name] -> name end)
      |> MapSet.union(user_launch_dbufs)
      |> MapSet.union(
        Regex.scan(
          ~r/Int\((d_\d+)\.unsafe_ptr\(\)\)\s*(?:==|!=)\s*Int\((d_\d+)\.unsafe_ptr\(\)\)/,
          compiler_launch_blob
        )
        |> Enum.flat_map(fn [_, a, b] -> [a, b] end)
        |> MapSet.new()
      )

    rewrite_decl = fn src, converted_acc, unconverted_acc ->
      matches = Regex.scan(decl_re, src, return: :index)

      {chunks, pos, converted, unconverted} =
        Enum.reduce(matches, {[], 0, converted_acc, unconverted_acc}, fn
          [{full_s, full_l}, {p_s, p_l}, {n_s, n_l}, {a_s, a_l}, {t_s, t_l}],
          {acc, pos, conv, unconv}
          when p_s >= 0 and n_s >= 0 and a_s >= 0 ->
            name = binary_part(src, n_s, n_l)

            if MapSet.member?(needs_dbuf, name) do
              {acc, pos, conv, MapSet.put(unconv, name)}
            else
              args_str = binary_part(src, a_s, a_l)

              case split_first_top_level_arg(args_str) do
                {:ok, ptr_expr} ->
                  prefix = binary_part(src, p_s, p_l)
                  trailing = if t_s >= 0 and t_l > 0, do: binary_part(src, t_s, t_l), else: ""
                  before = binary_part(src, pos, full_s - pos)
                  repl = "#{prefix}#{name} = #{ptr_expr}#{trailing}"
                  {[repl, before | acc], full_s + full_l, MapSet.put(conv, name), unconv}

                :error ->
                  {acc, pos, conv, MapSet.put(unconv, name)}
              end
            end

          _non_decl, state ->
            state
        end)

      if chunks == [] do
        {src, converted, unconverted}
      else
        tail = binary_part(src, pos, byte_size(src) - pos)
        {[tail | chunks] |> Enum.reverse() |> IO.iodata_to_binary(), converted, unconverted}
      end
    end

    strip_unsafe_ptr = fn src, safe_converted ->
      Regex.replace(
        ~r/"""(?:\\[\s\S]|(?!""")[^\\])*"""|'''(?:\\[\s\S]|(?!''')[^\\])*'''|"(?:\\(?:\r\n|[\s\S])|[^"\\\n])*"|'(?:\\(?:\r\n|[\s\S])|[^'\\\n])*'|#[^\n]*|(?<![A-Za-z0-9_.])(d_\d+)\.unsafe_ptr\(\)/,
        src,
        fn
          full, "" -> full
          full, name -> if MapSet.member?(safe_converted, name), do: name, else: full
        end
      )
    end

    {in_views, converted, unconverted} = rewrite_decl.(in_views, MapSet.new(), MapSet.new())

    {primary_out_aliases, converted, unconverted} =
      rewrite_decl.(primary_out_aliases, converted, unconverted)

    {temp_views, converted, unconverted} = rewrite_decl.(temp_views, converted, unconverted)

    {launch_chunks, {converted, unconverted}} =
      Enum.map_reduce(launch_chunks, {converted, unconverted}, fn
        {:compiler, text}, {conv, unconv} ->
          {rewritten, conv2, unconv2} = rewrite_decl.(text, conv, unconv)
          {{:compiler, rewritten}, {conv2, unconv2}}

        {:user_launch, raw}, acc ->
          {{:user_launch, raw}, acc}
      end)

    safe_converted = MapSet.difference(converted, unconverted)

    in_views = strip_unsafe_ptr.(in_views, safe_converted)
    primary_out_aliases = strip_unsafe_ptr.(primary_out_aliases, safe_converted)
    temp_views = strip_unsafe_ptr.(temp_views, safe_converted)

    launches =
      launch_chunks
      |> Enum.map(fn
        {:compiler, text} -> strip_unsafe_ptr.(text, safe_converted)
        {:user_launch, raw} -> raw
      end)
      |> IO.iodata_to_binary()

    {in_views, primary_out_aliases, temp_views, launches}
  end

  defp split_first_top_level_arg(str) do
    do_split_first_arg(str, 0, 0, 0, nil, [])
  end

  defp do_split_first_arg(<<>>, 0, 0, 0, first, acc) when is_binary(first) do
    second = acc |> Enum.reverse() |> IO.iodata_to_binary() |> String.trim()

    if first != "" and second != "" do
      {:ok, first}
    else
      :error
    end
  end

  defp do_split_first_arg(<<>>, _p, _b, _br, _first, _acc), do: :error

  defp do_split_first_arg(<<",", rest::binary>>, 0, 0, 0, nil, acc) do
    first = acc |> Enum.reverse() |> IO.iodata_to_binary() |> String.trim()
    do_split_first_arg(rest, 0, 0, 0, first, [])
  end

  defp do_split_first_arg(<<",", _rest::binary>>, 0, 0, 0, _first, _acc), do: :error
  defp do_split_first_arg(<<";", _rest::binary>>, 0, 0, 0, _first, _acc), do: :error
  defp do_split_first_arg(<<"=", _rest::binary>>, 0, 0, 0, _first, _acc), do: :error

  defp do_split_first_arg(<<"(", rest::binary>>, p, b, br, first, acc),
    do: do_split_first_arg(rest, p + 1, b, br, first, ["(" | acc])

  defp do_split_first_arg(<<")", rest::binary>>, p, b, br, first, acc) when p > 0,
    do: do_split_first_arg(rest, p - 1, b, br, first, [")" | acc])

  defp do_split_first_arg(<<")", _rest::binary>>, 0, _b, _br, _first, _acc), do: :error

  defp do_split_first_arg(<<"[", rest::binary>>, p, b, br, first, acc),
    do: do_split_first_arg(rest, p, b + 1, br, first, ["[" | acc])

  defp do_split_first_arg(<<"]", rest::binary>>, p, b, br, first, acc) when b > 0,
    do: do_split_first_arg(rest, p, b - 1, br, first, ["]" | acc])

  defp do_split_first_arg(<<"]", _rest::binary>>, _p, 0, _br, _first, _acc), do: :error

  defp do_split_first_arg(<<"{", rest::binary>>, p, b, br, first, acc),
    do: do_split_first_arg(rest, p, b, br + 1, first, ["{" | acc])

  defp do_split_first_arg(<<"}", rest::binary>>, p, b, br, first, acc) when br > 0,
    do: do_split_first_arg(rest, p, b, br - 1, first, ["}" | acc])

  defp do_split_first_arg(<<"}", _rest::binary>>, _p, _b, 0, _first, _acc), do: :error

  defp do_split_first_arg(<<c::utf8, rest::binary>>, p, b, br, first, acc),
    do: do_split_first_arg(rest, p, b, br, first, [<<c::utf8>> | acc])

  defp rewrite_cached_launches(launches, [], _device_buf_vars), do: launches

  defp rewrite_cached_launches(launches, cached_kernels, device_buf_vars) do
    fn_index = cached_kernels |> Enum.with_index() |> Map.new()
    do_rewrite_launches(launches, fn_index, device_buf_vars, [])
  end

  defp do_rewrite_launches(bin, fn_index, buf_vars, acc) do
    case :binary.match(bin, "ctx[].enqueue_function[") do
      :nomatch ->
        IO.iodata_to_binary(Enum.reverse([bin | acc]))

      {pos, len} ->
        prefix = binary_part(bin, 0, pos)
        rest = binary_part(bin, pos + len, byte_size(bin) - pos - len)

        case extract_bracket_and_call(rest) do
          {:ok, k_expr, raw_args, tail} ->
            case Map.fetch(fn_index, k_expr) do
              {:ok, idx} ->
                new_args = rewrite_call_args(raw_args, buf_vars)
                rewritten = "ctx[].enqueue_function(_fp_#{idx}[], #{new_args})"
                do_rewrite_launches(tail, fn_index, buf_vars, [rewritten, prefix | acc])

              :error ->
                orig = binary_part(bin, pos, len)
                do_rewrite_launches(rest, fn_index, buf_vars, [orig, prefix | acc])
            end

          :error ->
            orig = binary_part(bin, pos, len)
            do_rewrite_launches(rest, fn_index, buf_vars, [orig, prefix | acc])
        end
    end
  end

  defp extract_bracket_and_call(bin) do
    with {:ok, k_expr, after_bracket} <- scan_until_balanced(bin, ?[, ?], 1, 0),
         <<"(", args_rest::binary>> <- after_bracket,
         {:ok, raw_args, tail} <- scan_until_balanced(args_rest, ?(, ?), 1, 0) do
      {:ok, k_expr, raw_args, tail}
    else
      _ -> :error
    end
  end

  defp scan_until_balanced(bin, _open, _close, _depth, idx) when idx >= byte_size(bin),
    do: :error

  defp scan_until_balanced(bin, open, close, depth, idx) do
    ch = :binary.at(bin, idx)

    cond do
      ch == open ->
        scan_until_balanced(bin, open, close, depth + 1, idx + 1)

      ch == close and depth == 1 ->
        {:ok, binary_part(bin, 0, idx), binary_part(bin, idx + 1, byte_size(bin) - idx - 1)}

      ch == close ->
        scan_until_balanced(bin, open, close, depth - 1, idx + 1)

      true ->
        scan_until_balanced(bin, open, close, depth, idx + 1)
    end
  end

  defp rewrite_call_args(raw_args, buf_vars) do
    raw_args
    |> split_top_level_commas(0, 0, 0, 0, [])
    |> Enum.map_join(", ", fn arg ->
      trimmed = String.trim(arg)

      if not String.contains?(trimmed, "=") and MapSet.member?(buf_vars, trimmed) do
        "#{trimmed}.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()"
      else
        trimmed
      end
    end)
  end

  defp split_top_level_commas(bin, start, idx, _p, _b, acc) when idx >= byte_size(bin) do
    Enum.reverse([binary_part(bin, start, byte_size(bin) - start) | acc])
  end

  defp split_top_level_commas(bin, start, idx, p, b, acc) do
    case :binary.at(bin, idx) do
      ?( ->
        split_top_level_commas(bin, start, idx + 1, p + 1, b, acc)

      ?) ->
        split_top_level_commas(bin, start, idx + 1, max(p - 1, 0), b, acc)

      ?[ ->
        split_top_level_commas(bin, start, idx + 1, p, b + 1, acc)

      ?] ->
        split_top_level_commas(bin, start, idx + 1, p, max(b - 1, 0), acc)

      ?, when p == 0 and b == 0 ->
        piece = binary_part(bin, start, idx - start)
        split_top_level_commas(bin, idx + 1, idx + 1, 0, 0, [piece | acc])

      _ ->
        split_top_level_commas(bin, start, idx + 1, p, b, acc)
    end
  end

  ## Stage Kernel Emitters

  defp emit_stage_kernel({:fused_elem, st}, all_nodes, _scratch, _cg_ctx) do
    cond do
      SymDim.static_eq?(st.size, 0) ->
        {"", ""}

      st.simd? and SymDim.divisible_by?(st.size, @vec_width) and
          (not SymDim.static_int?(st.size) or SymDim.static_gte?(st.size, @vec_width)) ->
        emit_fused_elem_vec4(st, all_nodes)

      true ->
        emit_fused_elem_scalar(st, all_nodes)
    end
  end

  defp emit_stage_kernel({:view_alias, st}, _all_nodes, _scratch, _cg_ctx) do
    dt = Types.buffer_dtype(st.type)
    cnt = SymDim.to_mojo_int(Types.buffer_elem_count(SymDim.max_one(st.size), st.type))
    elem_off = Map.get(st, :elem_offset, 0)

    ptr_expr =
      if SymDim.static_eq?(elem_off, 0) do
        "d_#{st.src}.unsafe_ptr()"
      else
        buf_off = SymDim.to_mojo_int(Types.buffer_elem_count(elem_off, st.type))
        "d_#{st.src}.unsafe_ptr().unsafe_offset(#{buf_off})"
      end

    launch =
      "        var d_#{st.out_node} = DeviceBuffer[#{dt}](ctx[], #{ptr_expr}, #{cnt}, owning=False)"

    {"", launch}
  end

  defp emit_stage_kernel({:rms_norm, st}, _all_nodes, _scratch, _cg_ctx) do
    emit_gpu_rms_norm(st)
  end

  defp emit_stage_kernel({:layer_norm, st}, all_nodes, _scratch, _cg_ctx) do
    emit_gpu_layer_norm(st, all_nodes)
  end

  defp emit_stage_kernel({:cross_entropy_soft, st}, _all_nodes, _scratch, _cg_ctx) do
    emit_gpu_cross_entropy_soft(st)
  end

  defp emit_stage_kernel({:cross_entropy_idx, st}, _all_nodes, _scratch, _cg_ctx) do
    emit_gpu_cross_entropy_idx(st)
  end

  defp emit_stage_kernel({:rope, st}, _all_nodes, _scratch, _cg_ctx) do
    emit_gpu_rope(st)
  end

  defp emit_stage_kernel({:qkv_post, st}, _all_nodes, _scratch, _cg_ctx) do
    emit_gpu_qkv_post(st)
  end

  defp emit_stage_kernel({:split_elem, st}, all_nodes, _scratch, _cg_ctx) do
    emit_gpu_split_elem(st, all_nodes)
  end

  defp emit_stage_kernel({:softmax, st}, _all_nodes, _scratch, _cg_ctx) do
    emit_gpu_softmax(st)
  end

  defp emit_stage_kernel({:flash_attention, st}, _all_nodes, scratch, cg_ctx) do
    emit_gpu_flash_attention(st, scratch, cg_ctx)
  end

  defp emit_stage_kernel({:reduce, st}, _all_nodes, _scratch, _cg_ctx) do
    in_dims = Tuple.to_list(st.input_shape)
    red_size = st.axes |> Enum.map(&Enum.at(in_dims, &1)) |> Enum.reduce(1, &SymDim.mul(&2, &1))

    cond do
      SymDim.static_eq?(st.size, 0) ->
        {"", ""}

      SymDim.static_eq?(red_size, 0) ->
        emit_gpu_reduce_empty(st)

      block_parallel_reduce?(st) ->
        emit_gpu_reduce_block(st)

      true ->
        emit_gpu_reduce_scalar(st)
    end
  end

  defp emit_stage_kernel({:arg_reduce, st}, _all_nodes, _scratch, _cg_ctx) do
    if SymDim.static_eq?(st.size, 0), do: {"", ""}, else: emit_gpu_arg_reduce(st)
  end

  defp emit_stage_kernel({:custom_reduce, st}, _all_nodes, _scratch, _cg_ctx) do
    if SymDim.static_eq?(st.size, 0), do: {"", ""}, else: emit_gpu_custom_reduce(st)
  end

  defp emit_stage_kernel({:window_reduce, st}, _all_nodes, _scratch, _cg_ctx) do
    if SymDim.static_eq?(st.size, 0), do: {"", ""}, else: emit_gpu_window_reduce(st)
  end

  defp emit_stage_kernel({:custom_window_reduce, st}, _all_nodes, _scratch, _cg_ctx) do
    if SymDim.static_eq?(st.size, 0), do: {"", ""}, else: emit_gpu_custom_window_reduce(st)
  end

  defp emit_stage_kernel({:window_scatter, st}, _all_nodes, scratch, _cg_ctx) do
    if SymDim.static_eq?(st.size, 0), do: {"", ""}, else: emit_gpu_window_scatter(st, scratch)
  end

  defp emit_stage_kernel({:sort, st}, _all_nodes, scratch, _cg_ctx) do
    if SymDim.static_eq?(st.size, 0), do: {"", ""}, else: emit_gpu_sort(st, scratch)
  end

  defp emit_stage_kernel({:cumulative_scan, st}, _all_nodes, _scratch, _cg_ctx) do
    if SymDim.static_eq?(st.size, 0), do: {"", ""}, else: emit_gpu_cumulative_scan(st)
  end

  defp emit_stage_kernel({:conv, st}, _all_nodes, scratch, cg_ctx) do
    if SymDim.static_eq?(st.size, 0), do: {"", ""}, else: emit_gpu_conv(st, scratch, cg_ctx)
  end

  defp emit_stage_kernel({:triangular_solve, st}, _all_nodes, _scratch, _cg_ctx) do
    if SymDim.static_eq?(st.size, 0), do: {"", ""}, else: emit_gpu_triangular_solve(st)
  end

  defp emit_stage_kernel({:fft, st}, _all_nodes, scratch, _cg_ctx) do
    if SymDim.static_eq?(st.size, 0), do: {"", ""}, else: emit_gpu_fft(st, scratch)
  end

  defp emit_stage_kernel({:eigh, st}, _all_nodes, scratch, _cg_ctx) do
    if SymDim.static_eq?(st.size, 0), do: {"", ""}, else: emit_gpu_eigh(st, scratch)
  end

  defp emit_stage_kernel({:svd, st}, _all_nodes, scratch, _cg_ctx) do
    if SymDim.static_eq?(st.size, 0), do: {"", ""}, else: emit_gpu_svd(st, scratch)
  end

  defp emit_stage_kernel({:cholesky, st}, _all_nodes, scratch, _cg_ctx) do
    if SymDim.static_eq?(st.size, 0), do: {"", ""}, else: emit_gpu_cholesky(st, scratch)
  end

  defp emit_stage_kernel({:lu, st}, _all_nodes, scratch, _cg_ctx) do
    if SymDim.static_eq?(st.size, 0), do: {"", ""}, else: emit_gpu_lu(st, scratch)
  end

  defp emit_stage_kernel({:solve, st}, _all_nodes, scratch, _cg_ctx) do
    if SymDim.static_eq?(st.size, 0), do: {"", ""}, else: emit_gpu_solve(st, scratch)
  end

  defp emit_stage_kernel({:determinant, st}, _all_nodes, scratch, _cg_ctx) do
    if SymDim.static_eq?(st.size, 0), do: {"", ""}, else: emit_gpu_determinant(st, scratch)
  end

  defp emit_stage_kernel({:qr, st}, _all_nodes, scratch, _cg_ctx) do
    if SymDim.static_eq?(st.size, 0), do: {"", ""}, else: emit_gpu_qr(st, scratch)
  end

  defp emit_stage_kernel({:top_k, st}, _all_nodes, _scratch, _cg_ctx) do
    if SymDim.static_eq?(st.size, 0), do: {"", ""}, else: emit_gpu_top_k(st)
  end

  defp emit_stage_kernel({:weighted_combine, st}, _all_nodes, _scratch, _cg_ctx) do
    if SymDim.static_eq?(st.size, 0), do: {"", ""}, else: emit_gpu_weighted_combine(st)
  end

  defp emit_stage_kernel({:quant_quantize, st}, _all_nodes, _scratch, _cg_ctx) do
    if SymDim.static_eq?(st.size, 0), do: {"", ""}, else: emit_gpu_quant_quantize(st)
  end

  defp emit_stage_kernel({:quant_dequantize, st}, _all_nodes, _scratch, _cg_ctx) do
    if SymDim.static_eq?(st.size, 0), do: {"", ""}, else: emit_gpu_quant_dequantize(st)
  end

  defp emit_stage_kernel({:quant_matmul, st}, _all_nodes, scratch, cg_ctx) do
    if SymDim.static_eq?(st.size, 0),
      do: {"", ""},
      else: emit_gpu_quant_matmul(st, scratch, cg_ctx)
  end

  defp emit_stage_kernel({:gather_quant_matmul, st}, _all_nodes, scratch, cg_ctx) do
    if SymDim.static_eq?(st.size, 0),
      do: {"", ""},
      else: emit_gpu_gather_quant_matmul(st, scratch, cg_ctx)
  end

  defp emit_stage_kernel({:dot, st}, _all_nodes, scratch, cg_ctx) do
    cond do
      SymDim.static_eq?(st.size, 0) ->
        {"", ""}

      small_n_mixed_f32_gemm?(st) ->
        emit_gpu_small_n_gemm(st, cg_ctx)

      true ->
        case classify_float_dot(st) do
          {:gemm_2d, plan} ->
            emit_linalg_gemm_2d(st, plan, scratch, cg_ctx)

          {:gemm_batched, plan} ->
            emit_linalg_batched_gemm(st, plan, scratch, cg_ctx)

          :general ->
            cond do
              simple_fp8_gemm?(st) -> emit_gpu_fp8_gemm_2d(st, scratch, cg_ctx)
              batched_fp8_gemm?(st) -> emit_gpu_fp8_batched_gemm(st, scratch, cg_ctx)
              simple_gemm?(st) -> emit_gpu_gemm_2d_fallback(st)
              batched_gemm?(st) -> emit_gpu_batched_gemm_fallback(st)
              true -> emit_gpu_general_dot(st)
            end
        end
    end
  end

  defp emit_stage_kernel({:dot_fused, st}, all_nodes, _scratch, cg_ctx) do
    emit_linalg_gemm_2d_fused(st, all_nodes, cg_ctx)
  end

  defp emit_stage_kernel({:transpose, st}, _all_nodes, _scratch, _cg_ctx) do
    emit_gpu_transpose(st)
  end

  defp emit_stage_kernel({:slice, st}, _all_nodes, _scratch, _cg_ctx) do
    if SymDim.static_eq?(st.size, 0), do: {"", ""}, else: emit_gpu_slice(st)
  end

  defp emit_stage_kernel({:put_slice, st}, _all_nodes, _scratch, _cg_ctx) do
    if SymDim.static_eq?(st.size, 0), do: {"", ""}, else: emit_gpu_put_slice(st)
  end

  defp emit_stage_kernel({:reverse, st}, _all_nodes, _scratch, _cg_ctx) do
    if SymDim.static_eq?(st.size, 0), do: {"", ""}, else: emit_gpu_reverse(st)
  end

  defp emit_stage_kernel({:pad, st}, _all_nodes, _scratch, _cg_ctx) do
    if SymDim.static_eq?(st.size, 0), do: {"", ""}, else: emit_gpu_pad(st)
  end

  defp emit_stage_kernel({:gather, st}, _all_nodes, _scratch, _cg_ctx) do
    if SymDim.static_eq?(st.size, 0), do: {"", ""}, else: emit_gpu_gather(st)
  end

  defp emit_stage_kernel({:indexed_scatter, st}, _all_nodes, scratch, _cg_ctx) do
    if SymDim.static_eq?(st.size, 0), do: {"", ""}, else: emit_gpu_indexed_scatter(st, scratch)
  end

  defp emit_stage_kernel({:concatenate, st}, _all_nodes, _scratch, _cg_ctx) do
    emit_gpu_concatenate(st)
  end

  defp emit_stage_kernel({:cond, st}, all_nodes, scratch, cg_ctx) do
    emit_gpu_cond(st, all_nodes, scratch, cg_ctx)
  end

  defp emit_stage_kernel({:while, st}, all_nodes, scratch, cg_ctx) do
    emit_gpu_while(st, all_nodes, scratch, cg_ctx)
  end

  defp emit_stage_kernel({:custom_kernel, st}, all_nodes, _scratch, cg_ctx) do
    emit_gpu_custom_kernel(st, all_nodes, cg_ctx)
  end

  defp dev_arg(id, type) do
    if Types.complex_type?(type) do
      sc = Types.mojo_scalar(type)
      "Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(d_#{id}.unsafe_ptr()))"
    else
      "d_#{id}"
    end
  end

  defp with_dim_params(base_params, base_args, body_code) do
    dims = Ops.used_dim_indices(body_code)
    dim_params = Enum.map(dims, fn i -> "    _dim_#{i}: Int64," end)
    dim_args = Enum.map(dims, fn i -> "_dim_#{i}" end)
    {base_params ++ dim_params, base_args ++ dim_args}
  end

  defp guard_launch(launch, exprs) when is_list(exprs) do
    needed =
      exprs
      |> Enum.reject(&SymDim.always_positive?/1)
      |> Enum.uniq()

    case needed do
      [] ->
        launch

      list ->
        cond_str = Enum.map_join(list, " and ", fn e -> "#{SymDim.to_mojo_int(e)} > 0" end)

        indented =
          launch
          |> String.split("\n")
          |> Enum.map_join("\n", &("    " <> &1))

        "        if #{cond_str}:\n#{indented}"
    end
  end

  defp guard_launch_or_zero(launch, out_dims, red_dims, out_node, out_size, out_type)
       when is_list(out_dims) and is_list(red_dims) do
    if Enum.any?(out_dims, &(&1 == 0)) do
      "        pass"
    else
      red_needed =
        red_dims
        |> Enum.reject(&SymDim.always_positive?/1)
        |> Enum.uniq()

      nbytes = SymDim.mul(out_size, Types.byte_width(out_type))

      memset_line =
        "ctx[].enqueue_memset(DeviceBuffer[DType.uint8](ctx[], d_#{out_node}.unsafe_ptr().unsafe_bitcast[UInt8](), #{SymDim.to_mojo_int(nbytes)}, owning=False), UInt8(0))"

      inner =
        cond do
          Enum.any?(red_needed, &(&1 == 0)) ->
            "        " <> memset_line

          red_needed == [] ->
            launch

          true ->
            cond_str =
              Enum.map_join(red_needed, " and ", fn e -> "#{SymDim.to_mojo_int(e)} > 0" end)

            indented =
              launch
              |> String.split("\n")
              |> Enum.map_join("\n", &("    " <> &1))

            "        if #{cond_str}:\n#{indented}\n        else:\n            #{memset_line}"
        end

      guard_launch(inner, out_dims)
    end
  end

  defp reduce_acc_type(op, type)
       when op in [:sum, :product] and type in [{:f, 16}, {:bf, 16}],
       do: {:f, 32}

  defp reduce_acc_type(_op, type), do: Types.compute_type(type)

  defp emit_gpu_reduce_block(st) do
    kname = "_gpu_stage_#{st.id}"
    in_dims = Tuple.to_list(st.input_shape)
    red_size = st.axes |> Enum.map(&Enum.at(in_dims, &1)) |> Enum.reduce(1, &SymDim.mul(&2, &1))
    tpb = prev_pow2(min(256, red_size))

    acc_type = reduce_acc_type(st.op, st.type)
    in_ct = Types.compute_type(st.input_type)
    in_sc = Types.mojo_scalar(st.input_type)
    out_sc = Types.mojo_scalar(st.type)
    acc_sc = Types.mojo_scalar(acc_type)
    zero_in = Types.format_literal(0, in_ct)

    cast_elem = fn expr ->
      cond do
        st.op in [:all, :any] and Types.complex_type?(st.input_type) ->
          cz = Types.format_literal(0, Types.complex_component_type(st.input_type))
          "(UInt8(1) if ((#{expr}).re != #{cz} or (#{expr}).im != #{cz}) else UInt8(0))"

        st.op in [:all, :any] ->
          "(UInt8(1) if (#{Types.to_compute(expr, st.input_type)}) != #{zero_in} else UInt8(0))"

        true ->
          Types.cast_expr(expr, st.input_type, acc_type)
      end
    end

    first_val = cast_elem.("b_in[unsafe_offset=_base + _tid]")
    next_val = cast_elem.("b_in[unsafe_offset=_base + _r]")
    out_val = Types.cast_expr("_smem[unsafe_offset=0]", acc_type, st.type)

    update =
      case st.op do
        :sum ->
          "_acc = _acc + #{next_val}"

        :product ->
          "_acc = _acc * #{next_val}"

        :all ->
          "_acc = _acc & #{next_val}"

        :any ->
          "_acc = _acc | #{next_val}"

        :reduce_max ->
          if Types.float_type?(st.type),
            do: "_acc = _dfm_fmax(_acc, #{next_val})",
            else: "_acc = max(_acc, #{next_val})"

        :reduce_min ->
          if Types.float_type?(st.type),
            do: "_acc = _dfm_fmin(_acc, #{next_val})",
            else: "_acc = min(_acc, #{next_val})"
      end

    combine =
      case st.op do
        :sum ->
          "_smem[unsafe_offset=_tid] = _smem[unsafe_offset=_tid] + _smem[unsafe_offset=_tid + _s]"

        :product ->
          "_smem[unsafe_offset=_tid] = _smem[unsafe_offset=_tid] * _smem[unsafe_offset=_tid + _s]"

        :all ->
          "_smem[unsafe_offset=_tid] = _smem[unsafe_offset=_tid] & _smem[unsafe_offset=_tid + _s]"

        :any ->
          "_smem[unsafe_offset=_tid] = _smem[unsafe_offset=_tid] | _smem[unsafe_offset=_tid + _s]"

        :reduce_max ->
          if Types.float_type?(st.type) do
            "_smem[unsafe_offset=_tid] = _dfm_fmax(_smem[unsafe_offset=_tid], _smem[unsafe_offset=_tid + _s])"
          else
            "_smem[unsafe_offset=_tid] = max(_smem[unsafe_offset=_tid], _smem[unsafe_offset=_tid + _s])"
          end

        :reduce_min ->
          if Types.float_type?(st.type) do
            "_smem[unsafe_offset=_tid] = _dfm_fmin(_smem[unsafe_offset=_tid], _smem[unsafe_offset=_tid + _s])"
          else
            "_smem[unsafe_offset=_tid] = min(_smem[unsafe_offset=_tid], _smem[unsafe_offset=_tid + _s])"
          end
      end

    kernel =
      """
      def #{kname}(
          b_in: Pointer[#{in_sc}, MutAnyOrigin],
          b_out: Pointer[#{out_sc}, MutAnyOrigin],
      ):
          var _o = Int(block_idx.x)
          var _tid = Int(thread_idx.x)
          var _base = _o * #{red_size}
          var _smem = stack_allocation[#{tpb}, #{acc_sc}, address_space=AddressSpace.shared]()
          var _acc = #{first_val}
          var _r = _tid + #{tpb}
          while _r < #{red_size}:
              #{update}
              _r += #{tpb}
          _smem[unsafe_offset=_tid] = _acc
          barrier()
          var _s = #{div(tpb, 2)}
          while _s > 0:
              if _tid < _s:
                  #{combine}
              barrier()
              _s //= 2
          if _tid == 0:
              b_out[unsafe_offset=_o] = #{out_val}
      """
      |> String.trim_trailing()

    launch =
      "        ctx[].enqueue_function[#{kname}](#{dev_arg(st.input, st.input_type)}, #{dev_arg(st.out_node, st.type)}, grid_dim=#{SymDim.to_mojo_int(st.size)}, block_dim=#{tpb})"
      |> guard_launch([st.size])

    {kernel, launch}
  end

  defp emit_gpu_reduce_scalar(st) do
    kname = "_gpu_stage_#{st.id}"
    in_dims = Tuple.to_list(st.input_shape)
    rank = length(in_dims)
    in_strides = Types.row_major_strides(st.input_shape)
    red_axes = st.axes
    kept_axes = Enum.to_list(0..(rank - 1)//1) -- red_axes

    kept_dims = Enum.map(kept_axes, &Enum.at(in_dims, &1))
    kept_strides = Types.row_major_strides(List.to_tuple(kept_dims))
    red_dims = Enum.map(red_axes, &Enum.at(in_dims, &1))
    red_strides = Types.row_major_strides(List.to_tuple(red_dims))
    red_size = Enum.reduce(red_dims, 1, &SymDim.mul(&2, &1))

    acc_type = reduce_acc_type(st.op, st.type)
    in_ct = Types.compute_type(st.input_type)
    in_sc = Types.mojo_scalar(st.input_type)
    out_sc = Types.mojo_scalar(st.type)
    zero_in = Types.format_literal(0, in_ct)

    cast_elem = fn expr ->
      cond do
        st.op in [:all, :any] and Types.complex_type?(st.input_type) ->
          cz = Types.format_literal(0, Types.complex_component_type(st.input_type))
          "(UInt8(1) if ((#{expr}).re != #{cz} or (#{expr}).im != #{cz}) else UInt8(0))"

        st.op in [:all, :any] ->
          "(UInt8(1) if (#{Types.to_compute(expr, st.input_type)}) != #{zero_in} else UInt8(0))"

        true ->
          Types.cast_expr(expr, st.input_type, acc_type)
      end
    end

    contiguous_suffix? =
      red_axes == Enum.to_list((rank - length(red_axes))..(rank - 1)//1)

    {base_expr, elem_idx_expr} =
      if contiguous_suffix? do
        {"_o * #{SymDim.to_mojo_int(red_size)}", "_base + _r"}
      else
        base_terms =
          kept_axes
          |> Enum.with_index()
          |> Enum.map(fn {ax, k_pos} ->
            c = Ops.coord_expr("_o", k_pos, kept_dims, kept_strides)
            s = Enum.at(in_strides, ax)
            if SymDim.static_eq?(s, 1), do: c, else: "(#{c}) * #{SymDim.to_mojo_int(s)}"
          end)

        base = if base_terms == [], do: "0", else: Enum.join(base_terms, " + ")

        red_terms =
          red_axes
          |> Enum.with_index()
          |> Enum.map(fn {ax, r_pos} ->
            c = Ops.coord_expr("_r", r_pos, red_dims, red_strides)
            s = Enum.at(in_strides, ax)
            if SymDim.static_eq?(s, 1), do: c, else: "(#{c}) * #{SymDim.to_mojo_int(s)}"
          end)

        red_off = if red_terms == [], do: "0", else: Enum.join(red_terms, " + ")
        {base, "_base + #{red_off}"}
      end

    first_val = cast_elem.("b_in[unsafe_offset=_base]")
    next_val = cast_elem.("b_in[unsafe_offset=#{elem_idx_expr}]")

    update =
      case st.op do
        :sum ->
          "_acc = _acc + #{next_val}"

        :product ->
          "_acc = _acc * #{next_val}"

        :all ->
          "_acc = _acc & #{next_val}"

        :any ->
          "_acc = _acc | #{next_val}"

        :reduce_max ->
          if Types.float_type?(st.type),
            do: "_acc = _dfm_fmax(_acc, #{next_val})",
            else: "_acc = max(_acc, #{next_val})"

        :reduce_min ->
          if Types.float_type?(st.type),
            do: "_acc = _dfm_fmin(_acc, #{next_val})",
            else: "_acc = min(_acc, #{next_val})"
      end

    out_val = Types.cast_expr("_acc", acc_type, st.type)

    body =
      """
          var _o = Int(block_idx.x * block_dim.x + thread_idx.x)
          if _o < #{SymDim.to_mojo_int(st.size)}:
              var _base = #{base_expr}
              var _acc = #{first_val}
              for _r in range(1, #{SymDim.to_mojo_int(red_size)}):
                  #{update}
              b_out[unsafe_offset=_o] = #{out_val}
      """
      |> String.trim_trailing()

    {params, call_args} =
      with_dim_params(
        [
          "    b_in: Pointer[#{in_sc}, MutAnyOrigin],",
          "    b_out: Pointer[#{out_sc}, MutAnyOrigin],"
        ],
        [dev_arg(st.input, st.input_type), dev_arg(st.out_node, st.type)],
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

    grid = SymDim.to_mojo_int(SymDim.ceil_div(st.size, @block_1d))

    launch =
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=#{@block_1d})"
      |> guard_launch([st.size])

    {kernel, launch}
  end

  defp emit_gpu_reduce_empty(st) do
    kname = "_gpu_stage_#{st.id}"
    out_sc = Types.mojo_scalar(st.type)
    init = gpu_reduce_identity(st.op, st.type)

    body =
      """
          var _o = Int(block_idx.x * block_dim.x + thread_idx.x)
          if _o < #{SymDim.to_mojo_int(st.size)}:
              b_out[unsafe_offset=_o] = #{init}
      """
      |> String.trim_trailing()

    {params, call_args} =
      with_dim_params(
        ["    b_out: Pointer[#{out_sc}, MutAnyOrigin],"],
        [dev_arg(st.out_node, st.type)],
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

    grid = SymDim.to_mojo_int(SymDim.ceil_div(st.size, @block_1d))

    launch =
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=#{@block_1d})"
      |> guard_launch([st.size])

    {kernel, launch}
  end

  defp gpu_reduce_identity(:sum, type), do: Types.format_literal(0, type)
  defp gpu_reduce_identity(:product, type), do: Types.format_literal(1, type)
  defp gpu_reduce_identity(:all, _type), do: "UInt8(1)"
  defp gpu_reduce_identity(:any, _type), do: "UInt8(0)"

  defp gpu_reduce_identity(:reduce_max, {kind, _} = type) when kind in [:f, :bf, :f8_e4m3fn],
    do: Types.format_literal(:neg_infinity, type)

  defp gpu_reduce_identity(:reduce_max, {:u, bits}), do: Types.format_literal(0, {:u, bits})
  defp gpu_reduce_identity(:reduce_max, {:s, 8}), do: "Int8(-128)"
  defp gpu_reduce_identity(:reduce_max, {:s, 16}), do: "Int16(-32768)"
  defp gpu_reduce_identity(:reduce_max, {:s, 32}), do: "Int32(-2147483648)"
  defp gpu_reduce_identity(:reduce_max, {:s, 64}), do: "Int64(-9223372036854775807)"

  defp gpu_reduce_identity(:reduce_min, {kind, _} = type) when kind in [:f, :bf, :f8_e4m3fn],
    do: Types.format_literal(:infinity, type)

  defp gpu_reduce_identity(:reduce_min, {:u, 8}), do: "UInt8(255)"
  defp gpu_reduce_identity(:reduce_min, {:u, 16}), do: "UInt16(65535)"
  defp gpu_reduce_identity(:reduce_min, {:u, 32}), do: "UInt32(4294967295)"
  defp gpu_reduce_identity(:reduce_min, {:u, 64}), do: "UInt64(18446744073709551615)"
  defp gpu_reduce_identity(:reduce_min, {:s, 8}), do: "Int8(127)"
  defp gpu_reduce_identity(:reduce_min, {:s, 16}), do: "Int16(32767)"
  defp gpu_reduce_identity(:reduce_min, {:s, 32}), do: "Int32(2147483647)"
  defp gpu_reduce_identity(:reduce_min, {:s, 64}), do: "Int64(9223372036854775807)"

  defp emit_gpu_arg_reduce(st) do
    if block_parallel_arg_reduce?(st) do
      emit_gpu_arg_reduce_block(st)
    else
      emit_gpu_arg_reduce_scalar(st)
    end
  end

  defp emit_gpu_arg_reduce_block(st) do
    kname = "_gpu_stage_#{st.id}"
    tpb = 256
    in_dims = Tuple.to_list(st.input_shape)
    red_size = st.axes |> Enum.map(&Enum.at(in_dims, &1)) |> Enum.reduce(1, &SymDim.mul(&2, &1))

    val_type =
      case st.input_type do
        t when t in [{:f, 16}, {:bf, 16}, {:f, 8}, {:f8_e4m3fn, 8}] -> {:f, 32}
        t -> Types.compute_type(t)
      end

    in_sc = Types.mojo_scalar(st.input_type)
    val_sc = Types.mojo_scalar(val_type)
    out_sc = Types.mojo_scalar(st.type)
    val_zero = Types.format_literal(0, val_type)
    is_float? = Types.float_type?(st.input_type)
    vec4_ok? = st.input_type in [{:f, 16}, {:bf, 16}, {:f, 32}, {:s, 32}, {:u, 32}]
    vec4_aln = vec_align(st.input_type, 4)

    load_val = fn offset_expr ->
      Types.cast_expr("b_in[unsafe_offset=#{offset_expr}]", st.input_type, val_type)
    end

    load_vec4 =
      if val_type == st.input_type do
        "b_in.unsafe_load[width=4, alignment=#{vec4_aln}](_base + _r)"
      else
        "b_in.unsafe_load[width=4, alignment=#{vec4_aln}](_base + _r).cast[#{Types.mojo_dtype(val_type)}]()"
      end

    scan_rel =
      case {st.op, st.tie_break} do
        {:argmax, :low} -> "_v > _best_val"
        {:argmax, :high} -> "_v >= _best_val"
        {:argmin, :low} -> "_v < _best_val"
        {:argmin, :high} -> "_v <= _best_val"
      end

    update_best_lines = fn indent, v_expr, idx_expr ->
      if is_float? do
        """
        #{indent}var _v = #{v_expr}
        #{indent}var _vn = isnan(_v)
        #{indent}if _vn or (not _best_nan and #{scan_rel}):
        #{indent}    _best_val = _v
        #{indent}    _best_idx = #{idx_expr}
        #{indent}    _best_nan = _vn
        """
        |> String.trim_trailing()
      else
        """
        #{indent}var _v = #{v_expr}
        #{indent}if #{scan_rel}:
        #{indent}    _best_val = _v
        #{indent}    _best_idx = #{idx_expr}
        """
        |> String.trim_trailing()
      end
    end

    init_nan_decl = if is_float?, do: "\n    var _best_nan = False", else: ""

    init_nan_set = fn indent ->
      if is_float?, do: "\n#{indent}_best_nan = isnan(_best_val)", else: ""
    end

    scan_body =
      if vec4_ok? do
        """
            if (_base & 3) == 0 and (Int(b_in) & #{vec4_aln - 1}) == 0 and _red_size >= 4:
                var _vec_end = (_red_size // 4) * 4
                var _r = _tid * 4
                if _r < _vec_end:
                    var _v0 = #{load_vec4}
                    _best_val = _v0[0]
                    _best_idx = Int64(_r)#{init_nan_set.("            ")}
                    comptime for _j in range(1, 4):
        #{update_best_lines.("                ", "_v0[_j]", "Int64(_r + _j)")}
                    _r += #{tpb * 4}
                    while _r < _vec_end:
                        var _vec = #{load_vec4}
                        comptime for _j in range(4):
        #{update_best_lines.("                    ", "_vec[_j]", "Int64(_r + _j)")}
                        _r += #{tpb * 4}
                var _tr = _vec_end + _tid
                if _tr < _red_size:
                    var _tv = #{load_val.("_base + _tr")}
                    if _best_idx < 0:
                        _best_val = _tv
                        _best_idx = Int64(_tr)#{init_nan_set.("                ")}
                    else:
        #{update_best_lines.("                ", "_tv", "Int64(_tr)")}
            else:
                if _tid < _red_size:
                    _best_val = #{load_val.("_base + _tid")}
                    _best_idx = Int64(_tid)#{init_nan_set.("            ")}
                    var _r = _tid + #{tpb}
                    while _r < _red_size:
        #{update_best_lines.("                ", load_val.("_base + _r"), "Int64(_r)")}
                        _r += #{tpb}
        """
        |> String.trim_trailing()
      else
        """
            if _tid < _red_size:
                _best_val = #{load_val.("_base + _tid")}
                _best_idx = Int64(_tid)#{init_nan_set.("        ")}
                var _r = _tid + #{tpb}
                while _r < _red_size:
        #{update_best_lines.("            ", load_val.("_base + _r"), "Int64(_r)")}
                    _r += #{tpb}
        """
        |> String.trim_trailing()
      end

    strict_rel = if st.op == :argmax, do: "_rv > _lv", else: "_rv < _lv"
    idx_tie_rel = if st.tie_break == :low, do: "_ri < _li", else: "_ri > _li"

    tree_cmp_lines =
      if is_float? do
        """
                            var _rnan = isnan(_rv)
                            var _lnan = isnan(_lv)
                            if (_rnan and ((not _lnan) or (_ri > _li))) or ((not _rnan) and (not _lnan) and ((#{strict_rel}) or (_rv == _lv and #{idx_tie_rel}))):
                                _sval[unsafe_offset=_tid] = _rv
                                _sidx[unsafe_offset=_tid] = _ri
        """
        |> String.trim_trailing()
      else
        """
                            if (#{strict_rel}) or (_rv == _lv and #{idx_tie_rel}):
                                _sval[unsafe_offset=_tid] = _rv
                                _sidx[unsafe_offset=_tid] = _ri
        """
        |> String.trim_trailing()
      end

    body =
      """
          var _o = Int(block_idx.x)
          var _tid = Int(thread_idx.x)
          var _red_size = #{SymDim.to_mojo_int(red_size)}
          var _base = _o * _red_size
          var _sval = stack_allocation[#{tpb}, #{val_sc}, address_space=AddressSpace.shared]()
          var _sidx = stack_allocation[#{tpb}, Int64, address_space=AddressSpace.shared]()
          var _best_val = #{val_zero}
          var _best_idx = Int64(-1)#{init_nan_decl}
      #{scan_body}
          _sval[unsafe_offset=_tid] = _best_val
          _sidx[unsafe_offset=_tid] = _best_idx
          barrier()
          var _s = #{div(tpb, 2)}
          while _s > 0:
              if _tid < _s:
                  var _ri = _sidx[unsafe_offset=_tid + _s]
                  if _ri >= 0:
                      var _rv = _sval[unsafe_offset=_tid + _s]
                      var _li = _sidx[unsafe_offset=_tid]
                      if _li < 0:
                          _sval[unsafe_offset=_tid] = _rv
                          _sidx[unsafe_offset=_tid] = _ri
                      else:
                          var _lv = _sval[unsafe_offset=_tid]
      #{tree_cmp_lines}
              barrier()
              _s //= 2
          if _tid == 0:
              var _ans = _sidx[unsafe_offset=0]
              b_out[unsafe_offset=_o] = #{Types.cast_expr("(_ans if _ans >= 0 else Int64(0))", {:s, 64}, st.type)}
      """
      |> String.trim_trailing()

    {params, call_args} =
      with_dim_params(
        [
          "    b_in: Pointer[#{in_sc}, MutAnyOrigin],",
          "    b_out: Pointer[#{out_sc}, MutAnyOrigin],"
        ],
        ["d_#{st.input}", "d_#{st.out_node}"],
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
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{SymDim.to_mojo_int(st.size)}, block_dim=#{tpb})"
      |> guard_launch([st.size])

    {kernel, launch}
  end

  defp emit_gpu_arg_reduce_scalar(st) do
    kname = "_gpu_stage_#{st.id}"
    in_dims = Tuple.to_list(st.input_shape)
    rank = length(in_dims)
    in_strides = Types.row_major_strides(st.input_shape)
    red_axes = st.axes
    kept_axes = Enum.to_list(0..(rank - 1)//1) -- red_axes

    kept_dims = Enum.map(kept_axes, &Enum.at(in_dims, &1))
    kept_strides = Types.row_major_strides(List.to_tuple(kept_dims))
    red_dims = Enum.map(red_axes, &Enum.at(in_dims, &1))
    red_strides = Types.row_major_strides(List.to_tuple(red_dims))
    red_size = Enum.reduce(red_dims, 1, &SymDim.mul(&2, &1))

    in_sc = Types.mojo_scalar(st.input_type)
    out_sc = Types.mojo_scalar(st.type)

    body =
      if SymDim.static_eq?(red_size, 0) do
        """
            var _o = Int(block_idx.x * block_dim.x + thread_idx.x)
            if _o < #{SymDim.to_mojo_int(st.size)}:
                b_out[unsafe_offset=_o] = #{out_sc}(0)
        """
        |> String.trim_trailing()
      else
        contiguous_suffix? =
          red_axes == Enum.to_list((rank - length(red_axes))..(rank - 1)//1)

        {base_expr, elem_idx_expr} =
          if contiguous_suffix? do
            {"_o * #{SymDim.to_mojo_int(red_size)}", "_base + _r"}
          else
            base_terms =
              kept_axes
              |> Enum.with_index()
              |> Enum.map(fn {ax, k_pos} ->
                c = Ops.coord_expr("_o", k_pos, kept_dims, kept_strides)
                s = Enum.at(in_strides, ax)
                if SymDim.static_eq?(s, 1), do: c, else: "(#{c}) * #{SymDim.to_mojo_int(s)}"
              end)

            base = if base_terms == [], do: "0", else: Enum.join(base_terms, " + ")

            red_terms =
              red_axes
              |> Enum.with_index()
              |> Enum.map(fn {ax, r_pos} ->
                c = Ops.coord_expr("_r", r_pos, red_dims, red_strides)
                s = Enum.at(in_strides, ax)
                if SymDim.static_eq?(s, 1), do: c, else: "(#{c}) * #{SymDim.to_mojo_int(s)}"
              end)

            red_off = if red_terms == [], do: "0", else: Enum.join(red_terms, " + ")
            {base, "_base + #{red_off}"}
          end

        rel =
          case {st.op, st.tie_break} do
            {:argmax, :low} -> "_v > _best_val"
            {:argmax, :high} -> "_v >= _best_val"
            {:argmin, :low} -> "_v < _best_val"
            {:argmin, :high} -> "_v <= _best_val"
          end

        cmp_cond =
          if Types.float_type?(st.input_type),
            do: "isnan(_v) or (not isnan(_best_val) and #{rel})",
            else: rel

        first_arg = Types.to_compute("b_in[unsafe_offset=_base]", st.input_type)
        next_arg = Types.to_compute("b_in[unsafe_offset=#{elem_idx_expr}]", st.input_type)

        """
            var _o = Int(block_idx.x * block_dim.x + thread_idx.x)
            if _o < #{SymDim.to_mojo_int(st.size)}:
                var _base = #{base_expr}
                var _best_val = #{first_arg}
                var _best_idx = 0
                for _r in range(1, #{SymDim.to_mojo_int(red_size)}):
                    var _v = #{next_arg}
                    if #{cmp_cond}:
                        _best_val = _v
                        _best_idx = _r
                b_out[unsafe_offset=_o] = #{out_sc}(_best_idx)
        """
        |> String.trim_trailing()
      end

    {params, call_args} =
      with_dim_params(
        [
          "    b_in: Pointer[#{in_sc}, MutAnyOrigin],",
          "    b_out: Pointer[#{out_sc}, MutAnyOrigin],"
        ],
        ["d_#{st.input}", "d_#{st.out_node}"],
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

    grid = SymDim.to_mojo_int(SymDim.ceil_div(st.size, @block_1d))

    launch =
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=#{@block_1d})"
      |> guard_launch([st.size])

    {kernel, launch}
  end

  defp emit_gpu_custom_reduce(st) do
    kname = "_gpu_stage_#{st.id}"
    sc = Types.mojo_scalar(st.type)
    in_dims = Tuple.to_list(st.input_shape)
    rank = length(in_dims)
    in_strides = Types.row_major_strides(st.input_shape)
    red_axes = st.axes
    kept_axes = Enum.to_list(0..(rank - 1)//1) -- red_axes

    kept_dims = Enum.map(kept_axes, &Enum.at(in_dims, &1))
    kept_strides = Types.row_major_strides(List.to_tuple(kept_dims))
    red_dims = Enum.map(red_axes, &Enum.at(in_dims, &1))
    red_strides = Types.row_major_strides(List.to_tuple(red_dims))
    red_size = Enum.reduce(red_dims, 1, &SymDim.mul(&2, &1))

    contiguous_suffix? =
      red_axes == Enum.to_list((rank - length(red_axes))..(rank - 1)//1)

    {base_expr, elem_idx_expr} =
      if contiguous_suffix? do
        {"_o * #{SymDim.to_mojo_int(red_size)}", "_base + _r"}
      else
        base_terms =
          kept_axes
          |> Enum.with_index()
          |> Enum.map(fn {ax, k_pos} ->
            c = Ops.coord_expr("_o", k_pos, kept_dims, kept_strides)
            s = Enum.at(in_strides, ax)
            if SymDim.static_eq?(s, 1), do: c, else: "(#{c}) * #{SymDim.to_mojo_int(s)}"
          end)

        base = if base_terms == [], do: "0", else: Enum.join(base_terms, " + ")

        red_terms =
          red_axes
          |> Enum.with_index()
          |> Enum.map(fn {ax, r_pos} ->
            c = Ops.coord_expr("_r", r_pos, red_dims, red_strides)
            s = Enum.at(in_strides, ax)
            if SymDim.static_eq?(s, 1), do: c, else: "(#{c}) * #{SymDim.to_mojo_int(s)}"
          end)

        red_off = if red_terms == [], do: "0", else: Enum.join(red_terms, " + ")
        {base, "_base + #{red_off}"}
      end

    {red_stmts, out_var} = Ops.emit_reducer_stmts(st.reducer, "_elem", "_acc", "            ")

    body =
      """
          var _o = Int(block_idx.x * block_dim.x + thread_idx.x)
          if _o < #{SymDim.to_mojo_int(st.size)}:
              var _base = #{base_expr}
              var _acc = b_acc[unsafe_offset=0]
              for _r in range(#{SymDim.to_mojo_int(red_size)}):
                  var _elem = b_in[unsafe_offset=#{elem_idx_expr}]
      #{red_stmts}
                  _acc = #{out_var}
              b_out[unsafe_offset=_o] = _acc
      """
      |> String.trim_trailing()

    {params, call_args} =
      with_dim_params(
        [
          "    b_in: Pointer[#{sc}, MutAnyOrigin],",
          "    b_acc: Pointer[#{sc}, MutAnyOrigin],",
          "    b_out: Pointer[#{sc}, MutAnyOrigin],"
        ],
        [dev_arg(st.input, st.type), dev_arg(st.acc, st.type), dev_arg(st.out_node, st.type)],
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

    grid = SymDim.to_mojo_int(SymDim.ceil_div(st.size, @block_1d))

    launch =
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=#{@block_1d})"
      |> guard_launch([st.size])

    {kernel, launch}
  end

  defp emit_gpu_window_reduce(st) do
    kname = "_gpu_stage_#{st.id}"
    in_sc = Types.mojo_scalar(st.input_type)
    out_sc = Types.mojo_scalar(st.type)
    acc_type = Types.compute_type(st.type)
    in_dims = Tuple.to_list(st.input_shape)
    out_dims = Tuple.to_list(st.out_shape)
    in_strides = Types.row_major_strides(st.input_shape)
    out_strides = Types.row_major_strides(st.out_shape)
    win_dims = st.window_dims
    win_strides = Types.row_major_strides(List.to_tuple(win_dims))
    win_size = Enum.reduce(win_dims, 1, &(&1 * &2))
    rank = length(out_dims)

    base_op =
      case st.op do
        :window_sum -> :sum
        :window_product -> :product
        :window_max -> :reduce_max
        :window_min -> :reduce_min
      end

    init = gpu_reduce_identity(base_op, acc_type)

    coord_decls =
      Enum.map(0..(rank - 1)//1, fn ax ->
        c = Ops.coord_expr("_o", ax, out_dims, out_strides)
        stride = Enum.at(st.strides, ax)
        {pad_lo, _pad_hi} = Enum.at(st.padding, ax)
        "        var _wb_#{ax} = (#{c}) * #{stride} - (#{pad_lo})"
      end)

    win_lines =
      Enum.flat_map(0..(rank - 1)//1, fn ax ->
        wc = Ops.coord_expr("_w", ax, win_dims, win_strides)
        dil = Enum.at(st.window_dilations, ax)
        in_d = SymDim.to_mojo_int(Enum.at(in_dims, ax))
        in_s = SymDim.to_mojo_int(Enum.at(in_strides, ax))
        pos_expr = if dil == 1, do: "_wb_#{ax} + (#{wc})", else: "_wb_#{ax} + (#{wc}) * #{dil}"

        [
          "            var _ip_#{ax} = #{pos_expr}",
          "            if _ip_#{ax} < 0 or _ip_#{ax} >= #{in_d}:",
          "                _in_b = False",
          "            else:",
          "                _src += _ip_#{ax} * #{in_s}"
        ]
      end)

    val_expr = Types.cast_expr("b_in[unsafe_offset=_src]", st.input_type, acc_type)
    out_val = Types.cast_expr("_acc", acc_type, st.type)

    update_stmt =
      case base_op do
        :sum ->
          "_acc = _acc + _wval"

        :product ->
          "_acc = _acc * _wval"

        :reduce_max ->
          if(Types.float_type?(acc_type),
            do: "_acc = _dfm_fmax(_acc, _wval)",
            else: "_acc = max(_acc, _wval)"
          )

        :reduce_min ->
          if(Types.float_type?(acc_type),
            do: "_acc = _dfm_fmin(_acc, _wval)",
            else: "_acc = min(_acc, _wval)"
          )
      end

    body =
      ([
         "    var _o = Int(block_idx.x * block_dim.x + thread_idx.x)",
         "    if _o < #{SymDim.to_mojo_int(st.size)}:"
       ] ++
         coord_decls ++
         [
           "        var _acc = #{init}",
           "        for _w in range(#{win_size}):",
           "            var _in_b = True",
           "            var _src = 0"
         ] ++
         win_lines ++
         [
           "            var _wval = #{val_expr} if _in_b else #{init}",
           "            #{update_stmt}",
           "        b_out[unsafe_offset=_o] = #{out_val}"
         ])
      |> Enum.join("\n")

    {params, call_args} =
      with_dim_params(
        [
          "    b_in: Pointer[#{in_sc}, MutAnyOrigin],",
          "    b_out: Pointer[#{out_sc}, MutAnyOrigin],"
        ],
        [dev_arg(st.input, st.input_type), dev_arg(st.out_node, st.type)],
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

    grid = SymDim.to_mojo_int(SymDim.ceil_div(st.size, @block_1d))

    launch =
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=#{@block_1d})"
      |> guard_launch([st.size])

    {kernel, launch}
  end

  defp emit_gpu_custom_window_reduce(st) do
    kname = "_gpu_stage_#{st.id}"
    sc = Types.mojo_scalar(st.type)
    in_dims = Tuple.to_list(st.input_shape)
    out_dims = Tuple.to_list(st.out_shape)
    in_strides = Types.row_major_strides(st.input_shape)
    out_strides = Types.row_major_strides(st.out_shape)
    win_dims = st.window_dims
    win_strides = Types.row_major_strides(List.to_tuple(win_dims))
    win_size = Enum.reduce(win_dims, 1, &(&1 * &2))
    rank = length(out_dims)

    coord_decls =
      Enum.map(0..(rank - 1)//1, fn ax ->
        c = Ops.coord_expr("_o", ax, out_dims, out_strides)
        stride = Enum.at(st.strides, ax)
        {pad_lo, _pad_hi} = Enum.at(st.padding, ax)
        "        var _wb_#{ax} = (#{c}) * #{stride} - (#{pad_lo})"
      end)

    win_lines =
      Enum.flat_map(0..(rank - 1)//1, fn ax ->
        wc = Ops.coord_expr("_w", ax, win_dims, win_strides)
        dil = Enum.at(st.window_dilations, ax)
        in_d = SymDim.to_mojo_int(Enum.at(in_dims, ax))
        in_s = SymDim.to_mojo_int(Enum.at(in_strides, ax))
        pos_expr = if dil == 1, do: "_wb_#{ax} + (#{wc})", else: "_wb_#{ax} + (#{wc}) * #{dil}"

        [
          "            var _ip_#{ax} = #{pos_expr}",
          "            if _ip_#{ax} < 0 or _ip_#{ax} >= #{in_d}:",
          "                _in_b = False",
          "            else:",
          "                _src += _ip_#{ax} * #{in_s}"
        ]
      end)

    {red_stmts, out_var} = Ops.emit_reducer_stmts(st.reducer, "_elem", "_acc", "            ")

    body =
      ([
         "    var _o = Int(block_idx.x * block_dim.x + thread_idx.x)",
         "    if _o < #{SymDim.to_mojo_int(st.size)}:",
         "        var _init = b_acc[unsafe_offset=0]"
       ] ++
         coord_decls ++
         [
           "        var _acc = _init",
           "        for _w in range(#{win_size}):",
           "            var _in_b = True",
           "            var _src = 0"
         ] ++
         win_lines ++
         [
           "            var _elem = b_in[unsafe_offset=_src] if _in_b else _init",
           red_stmts,
           "            _acc = #{out_var}",
           "        b_out[unsafe_offset=_o] = _acc"
         ])
      |> Enum.join("\n")

    {params, call_args} =
      with_dim_params(
        [
          "    b_in: Pointer[#{sc}, MutAnyOrigin],",
          "    b_acc: Pointer[#{sc}, MutAnyOrigin],",
          "    b_out: Pointer[#{sc}, MutAnyOrigin],"
        ],
        [dev_arg(st.input, st.type), dev_arg(st.acc, st.type), dev_arg(st.out_node, st.type)],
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

    grid = SymDim.to_mojo_int(SymDim.ceil_div(st.size, @block_1d))

    launch =
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=#{@block_1d})"
      |> guard_launch([st.size])

    {kernel, launch}
  end

  defp emit_gpu_window_scatter(st, scratch) do
    fill_kname = "_gpu_stage_#{st.id}_fill"
    scat_kname = "_gpu_stage_#{st.id}_wscat"
    in_sc = Types.mojo_scalar(st.input_type)
    out_sc = Types.mojo_scalar(st.type)
    in_ct = Types.compute_type(st.input_type)
    out_dims = Tuple.to_list(st.out_shape)
    src_dims = Tuple.to_list(st.source_shape)
    out_strides = Types.row_major_strides(st.out_shape)
    src_strides = Types.row_major_strides(st.source_shape)
    src_size = Types.shape_size(st.source_shape)
    win_dims = st.window_dims
    win_strides = Types.row_major_strides(List.to_tuple(win_dims))
    win_size = Enum.reduce(win_dims, 1, &(&1 * &2))
    rank = length(out_dims)

    f32_atomic? = scatter_f32_atomic?(st.type)
    acc_sc = if f32_atomic?, do: "Float32", else: out_sc
    acc_buf = if f32_atomic?, do: "_sacc_#{st.id}", else: dev_arg(st.out_node, st.type)

    acc_bind =
      if f32_atomic? do
        acc_off = SymDim.to_mojo_int(Map.fetch!(scratch.scatter_offsets, st.id))
        cnt = SymDim.to_mojo_int(SymDim.max_one(st.size))

        "        var #{acc_buf} = DeviceBuffer[DType.float32](ctx[], _sptr.unsafe_offset(#{acc_off}).unsafe_bitcast[Float32](), #{cnt}, owning=False)"
      else
        nil
      end

    fill_val =
      if f32_atomic?, do: "Float32(b_init[unsafe_offset=0])", else: "b_init[unsafe_offset=0]"

    fill_body =
      """
          var _o = Int(block_idx.x * block_dim.x + thread_idx.x)
          if _o < #{SymDim.to_mojo_int(st.size)}:
              b_out[unsafe_offset=_o] = #{fill_val}
      """
      |> String.trim_trailing()

    {fill_params, fill_args} =
      with_dim_params(
        [
          "    b_init: Pointer[#{out_sc}, MutAnyOrigin],",
          "    b_out: Pointer[#{acc_sc}, MutAnyOrigin],"
        ],
        [dev_arg(st.init_value, st.type), acc_buf],
        fill_body
      )

    fill_kernel =
      """
      def #{fill_kname}(
      #{Enum.join(fill_params, "\n")}
      ):
      #{fill_body}
      """
      |> String.trim_trailing()

    fill_grid = SymDim.to_mojo_int(SymDim.ceil_div(st.size, @block_1d))

    fill_launch =
      "        ctx[].enqueue_function[#{fill_kname}](#{Enum.join(fill_args, ", ")}, grid_dim=#{fill_grid}, block_dim=#{@block_1d})"
      |> guard_launch([st.size])

    init_as_in = Types.cast_expr("b_init[unsafe_offset=0]", st.type, in_ct)
    in_elem = Types.to_compute("b_in[unsafe_offset=_flat]", st.input_type)

    wscat_add =
      if Types.fp8_type?(st.type) do
        sum_e =
          "(#{Types.to_compute("b_out[unsafe_offset=_best_flat]", st.type)} + #{Types.to_compute("b_src[unsafe_offset=_s]", st.type)})"

        "                b_out[unsafe_offset=_best_flat] = #{Types.from_compute(sum_e, st.type)}"
      else
        "                b_out[unsafe_offset=_best_flat] = b_out[unsafe_offset=_best_flat] + b_src[unsafe_offset=_s]"
      end

    cmp_op = if st.op == :window_scatter_max, do: ">=", else: "<="
    use_atomic? = st.type in [{:f, 32}, {:s, 32}, {:u, 32}] or f32_atomic?

    atomic_src_val =
      if f32_atomic?, do: "Float32(b_src[unsafe_offset=_s])", else: "b_src[unsafe_offset=_s]"

    {scat_body, scat_grid, scat_block, scat_guards} =
      if use_atomic? do
        anchor_decls =
          Enum.map(0..(rank - 1)//1, fn ax ->
            c = Ops.coord_expr("_s", ax, src_dims, src_strides)
            stride = Enum.at(st.strides, ax)
            {pad_lo, _pad_hi} = Enum.at(st.padding, ax)
            "        var _wb_#{ax} = (#{c}) * #{stride} - (#{pad_lo})"
          end)

        win_lines =
          Enum.flat_map(0..(rank - 1)//1, fn ax ->
            wc = Ops.coord_expr("_w", ax, win_dims, win_strides)
            out_d = SymDim.to_mojo_int(Enum.at(out_dims, ax))
            out_s = SymDim.to_mojo_int(Enum.at(out_strides, ax))

            [
              "            var _ip_#{ax} = _wb_#{ax} + (#{wc})",
              "            if _ip_#{ax} < 0 or _ip_#{ax} >= #{out_d}:",
              "                _in_b = False",
              "            else:",
              "                _flat += _ip_#{ax} * #{out_s}"
            ]
          end)

        body =
          ([
             "    var _s = Int(block_idx.x * block_dim.x + thread_idx.x)",
             "    if _s < #{SymDim.to_mojo_int(src_size)}:",
             "        var _init_in = #{init_as_in}"
           ] ++
             anchor_decls ++
             [
               "        var _best_val = _init_in",
               "        var _best_flat = 0",
               "        var _best_in_b = False",
               "        for _w in range(#{win_size}):",
               "            var _in_b = True",
               "            var _flat = 0"
             ] ++
             win_lines ++
             [
               "            var _v = #{in_elem} if _in_b else _init_in",
               "            if _w == 0 or _v #{cmp_op} _best_val:",
               "                _best_val = _v",
               "                _best_flat = _flat",
               "                _best_in_b = _in_b",
               "        if _best_in_b:",
               "            _ = Atomic.fetch_add(b_out.unsafe_offset(_best_flat), #{atomic_src_val})"
             ])
          |> Enum.join("\n")

        {body, SymDim.to_mojo_int(SymDim.ceil_div(src_size, @block_1d)), @block_1d, [src_size]}
      else
        anchor_decls =
          Enum.map(0..(rank - 1)//1, fn ax ->
            c = Ops.coord_expr("_s", ax, src_dims, src_strides)
            stride = Enum.at(st.strides, ax)
            {pad_lo, _pad_hi} = Enum.at(st.padding, ax)
            "            var _wb_#{ax} = (#{c}) * #{stride} - (#{pad_lo})"
          end)

        win_lines =
          Enum.flat_map(0..(rank - 1)//1, fn ax ->
            wc = Ops.coord_expr("_w", ax, win_dims, win_strides)
            out_d = SymDim.to_mojo_int(Enum.at(out_dims, ax))
            out_s = SymDim.to_mojo_int(Enum.at(out_strides, ax))

            [
              "                var _ip_#{ax} = _wb_#{ax} + (#{wc})",
              "                if _ip_#{ax} < 0 or _ip_#{ax} >= #{out_d}:",
              "                    _in_b = False",
              "                else:",
              "                    _flat += _ip_#{ax} * #{out_s}"
            ]
          end)

        body =
          ([
             "    if Int(block_idx.x * block_dim.x + thread_idx.x) == 0:",
             "        var _init_in = #{init_as_in}",
             "        for _s in range(#{SymDim.to_mojo_int(src_size)}):"
           ] ++
             anchor_decls ++
             [
               "            var _best_val = _init_in",
               "            var _best_flat = 0",
               "            var _best_in_b = False",
               "            for _w in range(#{win_size}):",
               "                var _in_b = True",
               "                var _flat = 0"
             ] ++
             win_lines ++
             [
               "                var _v = #{in_elem} if _in_b else _init_in",
               "                if _w == 0 or _v #{cmp_op} _best_val:",
               "                    _best_val = _v",
               "                    _best_flat = _flat",
               "                    _best_in_b = _in_b",
               "            if _best_in_b:",
               wscat_add
             ])
          |> Enum.join("\n")

        {body, "1", 1, [src_size]}
      end

    {scat_params, scat_args} =
      with_dim_params(
        [
          "    b_in: Pointer[#{in_sc}, MutAnyOrigin],",
          "    b_src: Pointer[#{out_sc}, MutAnyOrigin],",
          "    b_init: Pointer[#{out_sc}, MutAnyOrigin],",
          "    b_out: Pointer[#{acc_sc}, MutAnyOrigin],"
        ],
        [
          dev_arg(st.input, st.input_type),
          dev_arg(st.source, st.type),
          dev_arg(st.init_value, st.type),
          acc_buf
        ],
        scat_body
      )

    scat_kernel =
      """
      def #{scat_kname}(
      #{Enum.join(scat_params, "\n")}
      ):
      #{scat_body}
      """
      |> String.trim_trailing()

    scat_launch =
      "        ctx[].enqueue_function[#{scat_kname}](#{Enum.join(scat_args, ", ")}, grid_dim=#{scat_grid}, block_dim=#{scat_block})"
      |> guard_launch(scat_guards)

    {cast_kernel, cast_launch} =
      if f32_atomic? do
        emit_gpu_scatter_f32_cast_back(
          st.id,
          st.size,
          out_sc,
          acc_buf,
          dev_arg(st.out_node, st.type)
        )
      else
        {nil, nil}
      end

    kernels =
      [fill_kernel, scat_kernel, cast_kernel] |> Enum.reject(&is_nil/1) |> Enum.join("\n\n")

    launches =
      [acc_bind, fill_launch, scat_launch, cast_launch]
      |> Enum.reject(&is_nil/1)
      |> Enum.join("\n")

    {kernels, launches}
  end

  defp emit_gpu_scatter_f32_cast_back(stage_id, size, out_sc, acc_buf, out_buf) do
    cast_kname = "_gpu_stage_#{stage_id}_cast"

    cast_body =
      """
          var _o = Int(block_idx.x * block_dim.x + thread_idx.x)
          if _o < #{SymDim.to_mojo_int(size)}:
              b_out[unsafe_offset=_o] = #{out_sc}(b_acc[unsafe_offset=_o])
      """
      |> String.trim_trailing()

    {cast_params, cast_args} =
      with_dim_params(
        [
          "    b_acc: Pointer[Float32, MutAnyOrigin],",
          "    b_out: Pointer[#{out_sc}, MutAnyOrigin],"
        ],
        [acc_buf, out_buf],
        cast_body
      )

    cast_kernel =
      """
      def #{cast_kname}(
      #{Enum.join(cast_params, "\n")}
      ):
      #{cast_body}
      """
      |> String.trim_trailing()

    cast_grid = SymDim.to_mojo_int(SymDim.ceil_div(size, @block_1d))

    cast_launch =
      "        ctx[].enqueue_function[#{cast_kname}](#{Enum.join(cast_args, ", ")}, grid_dim=#{cast_grid}, block_dim=#{@block_1d})"
      |> guard_launch([size])

    {cast_kernel, cast_launch}
  end

  defp emit_gpu_sort(st, scratch) do
    case gpu_sort_strategy(st) do
      :trivial -> emit_gpu_sort_trivial(st)
      {:smem_bitonic, p} -> emit_gpu_sort_smem_bitonic(st, p)
      {:global_bitonic, p} -> emit_gpu_sort_global_bitonic(st, p, scratch)
      :serial -> emit_gpu_sort_serial(st)
    end
  end

  defp sort_zero_val_expr(input_type) do
    if Types.fp8_type?(input_type) do
      Types.format_literal(0.0, input_type)
    else
      "#{Types.mojo_scalar(input_type)}(0)"
    end
  end

  defp sort_base_expr(st) do
    {dims, axis_len, other_axes, other_dims, outer_size} = sort_dims_info(st)
    strides = Types.row_major_strides(st.input_shape)
    axis_stride = Enum.at(strides, st.axis)
    other_strides = Types.row_major_strides(List.to_tuple(other_dims))

    base_terms =
      other_axes
      |> Enum.with_index()
      |> Enum.map(fn {ax, pos} ->
        c = Ops.coord_expr("_s", pos, other_dims, other_strides)
        s = Enum.at(strides, ax)
        if SymDim.static_eq?(s, 1), do: c, else: "(#{c}) * #{SymDim.to_mojo_int(s)}"
      end)

    base_expr = if base_terms == [], do: "0", else: Enum.join(base_terms, " + ")
    {dims, axis_len, axis_stride, outer_size, base_expr}
  end

  defp emit_bitonic_swap_lines(st, axis_len, val_buf, idx_buf, lo_var, hi_var, asc_expr, indent) do
    is_float? = Types.float_type?(st.input_type)

    val_lt = fn a, b ->
      case {is_float?, st.direction} do
        {true, :asc} ->
          "((not isnan(#{a})) and (isnan(#{b}) or (#{a} < #{b})))"

        {true, :desc} ->
          "((isnan(#{a}) and (not isnan(#{b}))) or ((not isnan(#{a})) and (not isnan(#{b})) and (#{a} > #{b})))"

        {false, :asc} ->
          "(#{a} < #{b})"

        {false, :desc} ->
          "(#{a} > #{b})"
      end
    end

    val_eq = fn a, b ->
      if is_float?,
        do: "((isnan(#{a}) and isnan(#{b})) or (#{a} == #{b}))",
        else: "(#{a} == #{b})"
    end

    va_cmp = Types.to_compute("_vlo", st.input_type)
    vb_cmp = Types.to_compute("_vhi", st.input_type)

    """
    #{indent}var _vlo = #{val_buf}[unsafe_offset=#{lo_var}]
    #{indent}var _vhi = #{val_buf}[unsafe_offset=#{hi_var}]
    #{indent}var _ilo = #{idx_buf}[unsafe_offset=#{lo_var}]
    #{indent}var _ihi = #{idx_buf}[unsafe_offset=#{hi_var}]
    #{indent}var _lo_pad = _ilo >= Int32(#{axis_len})
    #{indent}var _hi_pad = _ihi >= Int32(#{axis_len})
    #{indent}var _swap = False
    #{indent}if not (_lo_pad and _hi_pad):
    #{indent}    var _clo = #{va_cmp}
    #{indent}    var _chi = #{vb_cmp}
    #{indent}    var _lo_before_hi = (not _lo_pad) and (_hi_pad or (#{val_lt.("_clo", "_chi")} or (#{val_eq.("_clo", "_chi")} and (_ilo < _ihi))))
    #{indent}    _swap = (not _lo_before_hi) if (#{asc_expr}) else _lo_before_hi
    #{indent}if _swap:
    #{indent}    #{val_buf}[unsafe_offset=#{lo_var}] = _vhi
    #{indent}    #{val_buf}[unsafe_offset=#{hi_var}] = _vlo
    #{indent}    #{idx_buf}[unsafe_offset=#{lo_var}] = _ihi
    #{indent}    #{idx_buf}[unsafe_offset=#{hi_var}] = _ilo
    """
    |> String.trim_trailing()
  end

  defp emit_gpu_sort_trivial(st) do
    kname = "_gpu_stage_#{st.id}"
    in_sc = Types.mojo_scalar(st.input_type)
    out_sc = Types.mojo_scalar(st.type)
    {_dims, _axis_len, _axis_stride, outer_size, base_expr} = sort_base_expr(st)

    write_line =
      case st.op do
        :sort -> "        b_out[unsafe_offset=_base] = b_in[unsafe_offset=_base]"
        :argsort -> "        b_out[unsafe_offset=_base] = #{out_sc}(0)"
      end

    body =
      """
          var _s = Int(block_idx.x * block_dim.x + thread_idx.x)
          if _s < #{SymDim.to_mojo_int(outer_size)}:
              var _base = #{base_expr}
      #{write_line}
      """
      |> String.trim_trailing()

    {params, call_args} =
      case st.op do
        :sort ->
          with_dim_params(
            [
              "    b_in: Pointer[#{in_sc}, MutAnyOrigin],",
              "    b_out: Pointer[#{out_sc}, MutAnyOrigin],"
            ],
            ["d_#{st.input}", "d_#{st.out_node}"],
            body
          )

        :argsort ->
          with_dim_params(
            ["    b_out: Pointer[#{out_sc}, MutAnyOrigin],"],
            ["d_#{st.out_node}"],
            body
          )
      end

    kernel =
      """
      def #{kname}(
      #{Enum.join(params, "\n")}
      ):
      #{body}
      """
      |> String.trim_trailing()

    grid = SymDim.to_mojo_int(SymDim.ceil_div(outer_size, @block_1d))

    launch =
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=#{@block_1d})"
      |> guard_launch([outer_size])

    {kernel, launch}
  end

  defp emit_gpu_sort_smem_bitonic(st, p) do
    kname = "_gpu_stage_#{st.id}"
    in_sc = Types.mojo_scalar(st.input_type)
    out_sc = Types.mojo_scalar(st.type)
    zero_val = sort_zero_val_expr(st.input_type)
    {_dims, axis_len, axis_stride, outer_size, base_expr} = sort_base_expr(st)
    stride_s = "(#{SymDim.to_mojo_int(axis_stride)})"
    half_p = div(p, 2)

    swap_lines =
      emit_bitonic_swap_lines(
        st,
        axis_len,
        "_sval",
        "_sidx",
        "_lo",
        "_hi",
        "(_lo & _k) == 0",
        "            "
      )

    write0 =
      case st.op do
        :sort ->
          "        b_out[unsafe_offset=_base + _t * #{stride_s}] = _sval[unsafe_offset=_t]"

        :argsort ->
          "        b_out[unsafe_offset=_base + _t * #{stride_s}] = #{out_sc}(_sidx[unsafe_offset=_t])"
      end

    write1 =
      case st.op do
        :sort ->
          "        b_out[unsafe_offset=_base + _t1 * #{stride_s}] = _sval[unsafe_offset=_t1]"

        :argsort ->
          "        b_out[unsafe_offset=_base + _t1 * #{stride_s}] = #{out_sc}(_sidx[unsafe_offset=_t1])"
      end

    body =
      """
          var _s = Int(block_idx.x)
          var _t = Int(thread_idx.x)
          var _t1 = _t + #{half_p}
          var _base = #{base_expr}
          var _sval = stack_allocation[#{p}, #{in_sc}, address_space=AddressSpace.shared]()
          var _sidx = stack_allocation[#{p}, Int32, address_space=AddressSpace.shared]()
          if _t < #{axis_len}:
              _sval[unsafe_offset=_t] = b_in[unsafe_offset=_base + _t * #{stride_s}]
              _sidx[unsafe_offset=_t] = Int32(_t)
          else:
              _sval[unsafe_offset=_t] = #{zero_val}
              _sidx[unsafe_offset=_t] = Int32(#{axis_len})
          if _t1 < #{axis_len}:
              _sval[unsafe_offset=_t1] = b_in[unsafe_offset=_base + _t1 * #{stride_s}]
              _sidx[unsafe_offset=_t1] = Int32(_t1)
          else:
              _sval[unsafe_offset=_t1] = #{zero_val}
              _sidx[unsafe_offset=_t1] = Int32(#{axis_len})
          barrier()
          var _k = 2
          while _k <= #{p}:
              var _j = _k // 2
              while _j >= 1:
                  var _lo = ((_t & (-_j)) << 1) | (_t & (_j - 1))
                  var _hi = _lo | _j
      #{swap_lines}
                  barrier()
                  _j = _j // 2
              _k = _k * 2
          if _t < #{axis_len}:
      #{write0}
          if _t1 < #{axis_len}:
      #{write1}
      """
      |> String.trim_trailing()

    {params, call_args} =
      with_dim_params(
        [
          "    b_in: Pointer[#{in_sc}, MutAnyOrigin],",
          "    b_out: Pointer[#{out_sc}, MutAnyOrigin],"
        ],
        ["d_#{st.input}", "d_#{st.out_node}"],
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

    grid = SymDim.to_mojo_int(outer_size)

    launch =
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=#{half_p})"
      |> guard_launch([outer_size])

    {kernel, launch}
  end

  defp emit_gpu_sort_global_bitonic(st, p, scratch) do
    init_kname = "_gpu_stage_#{st.id}_sinit"
    gstep_kname = "_gpu_stage_#{st.id}_sgstep"
    lmerge_kname = "_gpu_stage_#{st.id}_slmerge"
    wb_kname = "_gpu_stage_#{st.id}_swb"

    in_dt = Types.mojo_dtype(st.input_type)
    in_sc = Types.mojo_scalar(st.input_type)
    out_sc = Types.mojo_scalar(st.type)
    zero_val = sort_zero_val_expr(st.input_type)
    {_dims, axis_len, axis_stride, outer_size, base_expr} = sort_base_expr(st)
    stride_s = "(#{SymDim.to_mojo_int(axis_stride)})"

    block_n = 1024
    half_b = 512
    chunks_per_row = div(p, block_n)
    half_p = div(p, 2)

    so = Map.fetch!(scratch.sort_offsets, st.id)
    vals_off = SymDim.to_mojo_int(Map.fetch!(so, :vals))
    idxs_off = SymDim.to_mojo_int(Map.fetch!(so, :idxs))
    total_p = SymDim.mul(SymDim.max_one(outer_size), p)
    total_p_s = SymDim.to_mojo_int(total_p)
    vals_buf = "_svals_#{st.id}"
    idxs_buf = "_sidxs_#{st.id}"

    init_swap_lines =
      emit_bitonic_swap_lines(
        st,
        axis_len,
        "_sval",
        "_sidx",
        "_lo",
        "_hi",
        "((_chunk & 1) == 0) if _k == #{block_n} else ((_lo & _k) == 0)",
        "            "
      )

    init_body =
      """
          var _blk = Int(block_idx.x)
          var _s = _blk // #{chunks_per_row}
          var _chunk = _blk % #{chunks_per_row}
          var _t = Int(thread_idx.x)
          var _t1 = _t + #{half_b}
          var _col0 = _chunk * #{block_n} + _t
          var _col1 = _col0 + #{half_b}
          var _base = #{base_expr}
          var _sval = stack_allocation[#{block_n}, #{in_sc}, address_space=AddressSpace.shared]()
          var _sidx = stack_allocation[#{block_n}, Int32, address_space=AddressSpace.shared]()
          if _col0 < #{axis_len}:
              _sval[unsafe_offset=_t] = b_in[unsafe_offset=_base + _col0 * #{stride_s}]
              _sidx[unsafe_offset=_t] = Int32(_col0)
          else:
              _sval[unsafe_offset=_t] = #{zero_val}
              _sidx[unsafe_offset=_t] = Int32(#{axis_len})
          if _col1 < #{axis_len}:
              _sval[unsafe_offset=_t1] = b_in[unsafe_offset=_base + _col1 * #{stride_s}]
              _sidx[unsafe_offset=_t1] = Int32(_col1)
          else:
              _sval[unsafe_offset=_t1] = #{zero_val}
              _sidx[unsafe_offset=_t1] = Int32(#{axis_len})
          barrier()
          var _k = 2
          while _k <= #{block_n}:
              var _j = _k // 2
              while _j >= 1:
                  var _lo = ((_t & (-_j)) << 1) | (_t & (_j - 1))
                  var _hi = _lo | _j
      #{init_swap_lines}
                  barrier()
                  _j = _j // 2
              _k = _k * 2
          var _gbase = _s * #{p} + _chunk * #{block_n}
          b_vals[unsafe_offset=_gbase + _t] = _sval[unsafe_offset=_t]
          b_idxs[unsafe_offset=_gbase + _t] = _sidx[unsafe_offset=_t]
          b_vals[unsafe_offset=_gbase + _t1] = _sval[unsafe_offset=_t1]
          b_idxs[unsafe_offset=_gbase + _t1] = _sidx[unsafe_offset=_t1]
      """
      |> String.trim_trailing()

    {init_params, init_args} =
      with_dim_params(
        [
          "    b_in: Pointer[#{in_sc}, MutAnyOrigin],",
          "    b_vals: Pointer[#{in_sc}, MutAnyOrigin],",
          "    b_idxs: Pointer[Int32, MutAnyOrigin],"
        ],
        ["d_#{st.input}", vals_buf, idxs_buf],
        init_body
      )

    init_kernel =
      """
      def #{init_kname}(
      #{Enum.join(init_params, "\n")}
      ):
      #{init_body}
      """
      |> String.trim_trailing()

    total_pairs = SymDim.mul(outer_size, half_p)

    gstep_swap_lines =
      emit_bitonic_swap_lines(
        st,
        axis_len,
        "b_vals",
        "b_idxs",
        "_glo",
        "_ghi",
        "(_lo & _k) == 0",
        "        "
      )

    gstep_body =
      """
          var _tid = Int(block_idx.x * block_dim.x + thread_idx.x)
          if _tid < #{SymDim.to_mojo_int(total_pairs)}:
              var _k = Int(k_b)
              var _j = Int(j_b)
              var _s = _tid // #{half_p}
              var _pair = _tid % #{half_p}
              var _lo = ((_pair & (-_j)) << 1) | (_pair & (_j - 1))
              var _hi = _lo | _j
              var _glo = _s * #{p} + _lo
              var _ghi = _s * #{p} + _hi
      #{gstep_swap_lines}
      """
      |> String.trim_trailing()

    {gstep_params, gstep_args} =
      with_dim_params(
        [
          "    b_vals: Pointer[#{in_sc}, MutAnyOrigin],",
          "    b_idxs: Pointer[Int32, MutAnyOrigin],",
          "    k_b: Int64,",
          "    j_b: Int64,"
        ],
        [vals_buf, idxs_buf, "Int64(_k_b_#{st.id})", "Int64(_j_b_#{st.id})"],
        gstep_body
      )

    gstep_kernel =
      """
      def #{gstep_kname}(
      #{Enum.join(gstep_params, "\n")}
      ):
      #{gstep_body}
      """
      |> String.trim_trailing()

    lmerge_swap_lines =
      emit_bitonic_swap_lines(
        st,
        axis_len,
        "_sval",
        "_sidx",
        "_lo",
        "_hi",
        "_asc",
        "        "
      )

    lmerge_body =
      """
          var _blk = Int(block_idx.x)
          var _s = _blk // #{chunks_per_row}
          var _chunk = _blk % #{chunks_per_row}
          var _t = Int(thread_idx.x)
          var _t1 = _t + #{half_b}
          var _gbase = _s * #{p} + _chunk * #{block_n}
          var _sval = stack_allocation[#{block_n}, #{in_sc}, address_space=AddressSpace.shared]()
          var _sidx = stack_allocation[#{block_n}, Int32, address_space=AddressSpace.shared]()
          _sval[unsafe_offset=_t] = b_vals[unsafe_offset=_gbase + _t]
          _sidx[unsafe_offset=_t] = b_idxs[unsafe_offset=_gbase + _t]
          _sval[unsafe_offset=_t1] = b_vals[unsafe_offset=_gbase + _t1]
          _sidx[unsafe_offset=_t1] = b_idxs[unsafe_offset=_gbase + _t1]
          barrier()
          var _asc = ((_chunk * #{block_n}) & Int(k_b)) == 0
          var _j = #{half_b}
          while _j >= 1:
              var _lo = ((_t & (-_j)) << 1) | (_t & (_j - 1))
              var _hi = _lo | _j
      #{lmerge_swap_lines}
              barrier()
              _j = _j // 2
          b_vals[unsafe_offset=_gbase + _t] = _sval[unsafe_offset=_t]
          b_idxs[unsafe_offset=_gbase + _t] = _sidx[unsafe_offset=_t]
          b_vals[unsafe_offset=_gbase + _t1] = _sval[unsafe_offset=_t1]
          b_idxs[unsafe_offset=_gbase + _t1] = _sidx[unsafe_offset=_t1]
      """
      |> String.trim_trailing()

    {lmerge_params, lmerge_args} =
      with_dim_params(
        [
          "    b_vals: Pointer[#{in_sc}, MutAnyOrigin],",
          "    b_idxs: Pointer[Int32, MutAnyOrigin],",
          "    k_b: Int64,"
        ],
        [vals_buf, idxs_buf, "Int64(_k_b_#{st.id})"],
        lmerge_body
      )

    lmerge_kernel =
      """
      def #{lmerge_kname}(
      #{Enum.join(lmerge_params, "\n")}
      ):
      #{lmerge_body}
      """
      |> String.trim_trailing()

    total_out = SymDim.mul(outer_size, axis_len)

    wb_write =
      case st.op do
        :sort ->
          "        b_out[unsafe_offset=_base + _col * #{stride_s}] = b_vals[unsafe_offset=_s * #{p} + _col]"

        :argsort ->
          "        b_out[unsafe_offset=_base + _col * #{stride_s}] = #{out_sc}(b_idxs[unsafe_offset=_s * #{p} + _col])"
      end

    wb_body =
      """
          var _tid = Int(block_idx.x * block_dim.x + thread_idx.x)
          if _tid < #{SymDim.to_mojo_int(total_out)}:
              var _s = _tid // #{axis_len}
              var _col = _tid % #{axis_len}
              var _base = #{base_expr}
      #{wb_write}
      """
      |> String.trim_trailing()

    {wb_params, wb_args} =
      case st.op do
        :sort ->
          with_dim_params(
            [
              "    b_vals: Pointer[#{in_sc}, MutAnyOrigin],",
              "    b_out: Pointer[#{out_sc}, MutAnyOrigin],"
            ],
            [vals_buf, "d_#{st.out_node}"],
            wb_body
          )

        :argsort ->
          with_dim_params(
            [
              "    b_idxs: Pointer[Int32, MutAnyOrigin],",
              "    b_out: Pointer[#{out_sc}, MutAnyOrigin],"
            ],
            [idxs_buf, "d_#{st.out_node}"],
            wb_body
          )
      end

    wb_kernel =
      """
      def #{wb_kname}(
      #{Enum.join(wb_params, "\n")}
      ):
      #{wb_body}
      """
      |> String.trim_trailing()

    chunk_grid = SymDim.to_mojo_int(SymDim.mul(outer_size, chunks_per_row))
    gstep_grid = SymDim.to_mojo_int(SymDim.ceil_div(total_pairs, @block_1d))
    wb_grid = SymDim.to_mojo_int(SymDim.ceil_div(total_out, @block_1d))

    loop_lines =
      """
              var #{vals_buf} = DeviceBuffer[#{in_dt}](ctx[], _sptr.unsafe_offset(#{vals_off}).unsafe_bitcast[#{in_sc}](), #{total_p_s}, owning=False)
              var #{idxs_buf} = DeviceBuffer[DType.int32](ctx[], _sptr.unsafe_offset(#{idxs_off}).unsafe_bitcast[Int32](), #{total_p_s}, owning=False)
              ctx[].enqueue_function[#{init_kname}](#{Enum.join(init_args, ", ")}, grid_dim=#{chunk_grid}, block_dim=#{half_b})
              var _k_b_#{st.id}: Int = #{block_n * 2}
              while _k_b_#{st.id} <= #{p}:
                  var _j_b_#{st.id}: Int = _k_b_#{st.id} // 2
                  while _j_b_#{st.id} >= #{block_n}:
                      ctx[].enqueue_function[#{gstep_kname}](#{Enum.join(gstep_args, ", ")}, grid_dim=#{gstep_grid}, block_dim=#{@block_1d})
                      _j_b_#{st.id} = _j_b_#{st.id} // 2
                  ctx[].enqueue_function[#{lmerge_kname}](#{Enum.join(lmerge_args, ", ")}, grid_dim=#{chunk_grid}, block_dim=#{half_b})
                  _k_b_#{st.id} = _k_b_#{st.id} * 2
              ctx[].enqueue_function[#{wb_kname}](#{Enum.join(wb_args, ", ")}, grid_dim=#{wb_grid}, block_dim=#{@block_1d})
      """
      |> String.trim_trailing()

    launch =
      if SymDim.always_positive?(outer_size) do
        loop_lines
      else
        indented =
          loop_lines
          |> String.split("\n")
          |> Enum.map_join("\n", &("    " <> &1))

        "        if #{SymDim.to_mojo_int(outer_size)} > 0:\n" <> indented
      end

    kernels = Enum.join([init_kernel, gstep_kernel, lmerge_kernel, wb_kernel], "\n\n")
    {kernels, launch}
  end

  defp scan_op_code(:sum), do: 0
  defp scan_op_code(:product), do: 1
  defp scan_op_code(:min), do: 2
  defp scan_op_code(:max), do: 3

  defp emit_gpu_cumulative_scan(st) do
    dims = Tuple.to_list(st.input_shape)
    axis = st.axis
    outer = dims |> Enum.take(axis) |> Enum.reduce(1, &SymDim.mul(&2, &1))
    scan_len = Enum.at(dims, axis)
    inner = dims |> Enum.drop(axis + 1) |> Enum.reduce(1, &SymDim.mul(&2, &1))
    slices = SymDim.mul(outer, inner)
    dt = Types.mojo_dtype(st.type)
    op_code = scan_op_code(st.scan_op)
    rev_str = if st.reverse, do: "True", else: "False"
    outer_e = SymDim.to_mojo_int(outer)
    sl_e = SymDim.to_mojo_int(scan_len)
    inner_e = SymDim.to_mojo_int(inner)
    slices_e = SymDim.to_mojo_int(slices)

    exact_half_arith? =
      st.scan_op in [:sum, :product] and st.type in [{:f, 16}, {:bf, 16}]

    launch =
      cond do
        exact_half_arith? and SymDim.static_int?(slices) ->
          grid = div(slices + @block_1d - 1, @block_1d)

          "        ctx[].enqueue_function[_dfm_gpu_cumscan_serial[#{dt}, #{op_code}, #{rev_str}]](d_#{st.input}, d_#{st.out_node}, Int64(#{outer_e}), Int64(#{sl_e}), Int64(#{inner_e}), grid_dim=#{grid}, block_dim=#{@block_1d})"
          |> guard_launch([outer, scan_len, inner])

        exact_half_arith? ->
          """
                  var _cs_slc_#{st.id} = #{slices_e}
                  ctx[].enqueue_function[_dfm_gpu_cumscan_serial[#{dt}, #{op_code}, #{rev_str}]](d_#{st.input}, d_#{st.out_node}, Int64(#{outer_e}), Int64(#{sl_e}), Int64(#{inner_e}), grid_dim=(_cs_slc_#{st.id} + #{@block_1d - 1}) // #{@block_1d}, block_dim=#{@block_1d})
          """
          |> String.trim_trailing()
          |> guard_launch([outer, scan_len, inner])

        SymDim.static_int?(scan_len) and SymDim.static_int?(slices) and
          scan_len >= 256 and slices <= 4096 ->
          "        ctx[].enqueue_function[_dfm_gpu_cumscan_block[#{dt}, #{op_code}, #{rev_str}]](d_#{st.input}, d_#{st.out_node}, Int64(#{outer_e}), Int64(#{sl_e}), Int64(#{inner_e}), grid_dim=#{slices_e}, block_dim=256)"
          |> guard_launch([outer, scan_len, inner])

        SymDim.static_int?(scan_len) and SymDim.static_int?(slices) ->
          grid = div(slices + @block_1d - 1, @block_1d)

          "        ctx[].enqueue_function[_dfm_gpu_cumscan_serial[#{dt}, #{op_code}, #{rev_str}]](d_#{st.input}, d_#{st.out_node}, Int64(#{outer_e}), Int64(#{sl_e}), Int64(#{inner_e}), grid_dim=#{grid}, block_dim=#{@block_1d})"
          |> guard_launch([outer, scan_len, inner])

        true ->
          """
                  var _cs_sl_#{st.id} = #{sl_e}
                  var _cs_slc_#{st.id} = #{slices_e}
                  if _cs_sl_#{st.id} >= 256 and _cs_slc_#{st.id} <= 4096:
                      ctx[].enqueue_function[_dfm_gpu_cumscan_block[#{dt}, #{op_code}, #{rev_str}]](d_#{st.input}, d_#{st.out_node}, Int64(#{outer_e}), Int64(_cs_sl_#{st.id}), Int64(#{inner_e}), grid_dim=_cs_slc_#{st.id}, block_dim=256)
                  else:
                      ctx[].enqueue_function[_dfm_gpu_cumscan_serial[#{dt}, #{op_code}, #{rev_str}]](d_#{st.input}, d_#{st.out_node}, Int64(#{outer_e}), Int64(_cs_sl_#{st.id}), Int64(#{inner_e}), grid_dim=(_cs_slc_#{st.id} + #{@block_1d - 1}) // #{@block_1d}, block_dim=#{@block_1d})
          """
          |> String.trim_trailing()
          |> guard_launch([outer, scan_len, inner])
      end

    {"", launch}
  end

  defp emit_gpu_cumscan_helpers do
    """
    @inline(.always)
    def _dfm_gpu_scan_comb[dt: DType, out_dt: DType, scan_op: Int, step_round: Bool = True](a: Scalar[dt], b: Scalar[dt]) -> Scalar[dt]:
        comptime if scan_op == 0:
            var r = a + b
            comptime if dt != out_dt and step_round and (out_dt == DType.float16 or out_dt == DType.bfloat16):
                return r.cast[out_dt]().cast[dt]()
            elif dt != out_dt and out_dt.is_floating_point():
                var ov = r.cast[out_dt]()
                if (ov - ov) != Scalar[out_dt](0):
                    return ov.cast[dt]()
            return r
        elif scan_op == 1:
            var r = a * b
            comptime if dt != out_dt and step_round and (out_dt == DType.float16 or out_dt == DType.bfloat16):
                return r.cast[out_dt]().cast[dt]()
            elif dt != out_dt and out_dt.is_floating_point():
                var ov = r.cast[out_dt]()
                if (ov - ov) != Scalar[out_dt](0) or ov == Scalar[out_dt](0):
                    return ov.cast[dt]()
            return r
        elif scan_op == 2:
            comptime if dt.is_floating_point():
                return (isnan(a) | isnan(b)).select(a + b, min(a, b))
            else:
                return min(a, b)
        else:
            comptime if dt.is_floating_point():
                return (isnan(a) | isnan(b)).select(a + b, max(a, b))
            else:
                return max(a, b)

    def _dfm_gpu_cumscan_serial[dtype: DType, scan_op: Int, reverse: Bool](
        in_ptr: Pointer[Scalar[dtype], MutAnyOrigin],
        out_ptr: Pointer[Scalar[dtype], MutAnyOrigin],
        outer: Int64,
        scan_len: Int64,
        inner: Int64,
    ):
        var slice_id = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
        var inn = Int(inner)
        var sl = Int(scan_len)
        var total_slices = Int(outer) * inn
        if slice_id >= total_slices or sl <= 0:
            return
        comptime acc_dt = DType.float32 if (dtype == DType.float16 or dtype == DType.bfloat16) else dtype
        var o = slice_id // inn
        var j = slice_id % inn
        var base = o * sl * inn + j
        comptime if reverse:
            var first = base + (sl - 1) * inn
            var acc = in_ptr[unsafe_offset=first].cast[acc_dt]()
            out_ptr[unsafe_offset=first] = acc.cast[dtype]()
            for step in range(1, sl):
                var pos = base + (sl - 1 - step) * inn
                var v = in_ptr[unsafe_offset=pos].cast[acc_dt]()
                acc = _dfm_gpu_scan_comb[acc_dt, dtype, scan_op](acc, v)
                out_ptr[unsafe_offset=pos] = acc.cast[dtype]()
        else:
            var acc = in_ptr[unsafe_offset=base].cast[acc_dt]()
            out_ptr[unsafe_offset=base] = acc.cast[dtype]()
            for step in range(1, sl):
                var pos = base + step * inn
                var v = in_ptr[unsafe_offset=pos].cast[acc_dt]()
                acc = _dfm_gpu_scan_comb[acc_dt, dtype, scan_op](acc, v)
                out_ptr[unsafe_offset=pos] = acc.cast[dtype]()

    def _dfm_gpu_cumscan_block[dtype: DType, scan_op: Int, reverse: Bool](
        in_ptr: Pointer[Scalar[dtype], MutAnyOrigin],
        out_ptr: Pointer[Scalar[dtype], MutAnyOrigin],
        outer: Int64,
        scan_len: Int64,
        inner: Int64,
    ):
        var slice_id = Int(block_idx.x)
        var inn = Int(inner)
        var sl = Int(scan_len)
        if slice_id >= Int(outer) * inn or sl <= 0:
            return
        comptime acc_dt = DType.float32 if (dtype == DType.float16 or dtype == DType.bfloat16) else dtype
        comptime need_check = dtype.is_floating_point() and (scan_op == 0 or scan_op == 1)
        comptime bad_smem_n = 256 if need_check else 1
        var tid = Int(thread_idx.x)
        var o = slice_id // inn
        var j = slice_id % inn
        var base = o * sl * inn + j
        var smem_a = stack_allocation[256, Scalar[acc_dt], address_space=AddressSpace.shared]()
        var smem_b = stack_allocation[256, Scalar[acc_dt], address_space=AddressSpace.shared]()
        var smem_bad = stack_allocation[bad_smem_n, Int32, address_space=AddressSpace.shared]()
        var has_carry = False
        var carry = Scalar[acc_dt](0)
        var tile_start = 0
        while tile_start < sl:
            var rem = sl - tile_start
            var tile_n = 1024 if rem >= 1024 else rem
            var active = (tile_n + 3) // 4
            var p0 = tile_start + tid * 4
            var cnt = 0
            if p0 < sl:
                var r = sl - p0
                cnt = 4 if r >= 4 else r
            var v0 = Scalar[acc_dt](0)
            var v1 = Scalar[acc_dt](0)
            var v2 = Scalar[acc_dt](0)
            var v3 = Scalar[acc_dt](0)
            var s0 = Scalar[acc_dt](0)
            var s1 = Scalar[acc_dt](0)
            var s2 = Scalar[acc_dt](0)
            var s3 = Scalar[acc_dt](0)
            var local_bad = False
            if cnt > 0:
                comptime if reverse:
                    v0 = in_ptr[unsafe_offset=base + (sl - 1 - p0) * inn].cast[acc_dt]()
                else:
                    v0 = in_ptr[unsafe_offset=base + p0 * inn].cast[acc_dt]()
                s0 = v0
                var tot = s0
                if cnt > 1:
                    comptime if reverse:
                        v1 = in_ptr[unsafe_offset=base + (sl - 2 - p0) * inn].cast[acc_dt]()
                    else:
                        v1 = in_ptr[unsafe_offset=base + (p0 + 1) * inn].cast[acc_dt]()
                    s1 = _dfm_gpu_scan_comb[acc_dt, dtype, scan_op, False](s0, v1)
                    tot = s1
                if cnt > 2:
                    comptime if reverse:
                        v2 = in_ptr[unsafe_offset=base + (sl - 3 - p0) * inn].cast[acc_dt]()
                    else:
                        v2 = in_ptr[unsafe_offset=base + (p0 + 2) * inn].cast[acc_dt]()
                    s2 = _dfm_gpu_scan_comb[acc_dt, dtype, scan_op, False](s1, v2)
                    tot = s2
                if cnt > 3:
                    comptime if reverse:
                        v3 = in_ptr[unsafe_offset=base + (sl - 4 - p0) * inn].cast[acc_dt]()
                    else:
                        v3 = in_ptr[unsafe_offset=base + (p0 + 3) * inn].cast[acc_dt]()
                    s3 = _dfm_gpu_scan_comb[acc_dt, dtype, scan_op, False](s2, v3)
                    tot = s3
                comptime if need_check:
                    if (s0 - s0) != Scalar[acc_dt](0):
                        local_bad = True
                    if cnt > 1 and (s1 - s1) != Scalar[acc_dt](0):
                        local_bad = True
                    if cnt > 2 and (s2 - s2) != Scalar[acc_dt](0):
                        local_bad = True
                    if cnt > 3 and (s3 - s3) != Scalar[acc_dt](0):
                        local_bad = True
                    comptime if scan_op == 1:
                        if cnt > 1 and s1 == Scalar[acc_dt](0) and v1 != Scalar[acc_dt](0) and s0 != Scalar[acc_dt](0):
                            local_bad = True
                        if cnt > 2 and s2 == Scalar[acc_dt](0) and v2 != Scalar[acc_dt](0) and s1 != Scalar[acc_dt](0):
                            local_bad = True
                        if cnt > 3 and s3 == Scalar[acc_dt](0) and v3 != Scalar[acc_dt](0) and s2 != Scalar[acc_dt](0):
                            local_bad = True
                smem_a[unsafe_offset=tid] = tot
            barrier()
            var src_a = True
            var off = 1
            while off < active:
                if tid < active:
                    if src_a:
                        var prev_cur = smem_a[unsafe_offset=tid]
                        var cur = prev_cur
                        if tid >= off:
                            var left = smem_a[unsafe_offset=tid - off]
                            cur = _dfm_gpu_scan_comb[acc_dt, dtype, scan_op, False](left, prev_cur)
                            comptime if need_check:
                                if (cur - cur) != Scalar[acc_dt](0):
                                    local_bad = True
                                comptime if scan_op == 1:
                                    if cur == Scalar[acc_dt](0) and left != Scalar[acc_dt](0) and prev_cur != Scalar[acc_dt](0):
                                        local_bad = True
                        smem_b[unsafe_offset=tid] = cur
                    else:
                        var prev_cur = smem_b[unsafe_offset=tid]
                        var cur = prev_cur
                        if tid >= off:
                            var left = smem_b[unsafe_offset=tid - off]
                            cur = _dfm_gpu_scan_comb[acc_dt, dtype, scan_op, False](left, prev_cur)
                            comptime if need_check:
                                if (cur - cur) != Scalar[acc_dt](0):
                                    local_bad = True
                                comptime if scan_op == 1:
                                    if cur == Scalar[acc_dt](0) and left != Scalar[acc_dt](0) and prev_cur != Scalar[acc_dt](0):
                                        local_bad = True
                        smem_a[unsafe_offset=tid] = cur
                barrier()
                src_a = not src_a
                off <<= 1
            var bad_tile = local_bad
            if cnt > 0:
                var has_pref = has_carry or tid > 0
                var pref = carry
                if tid > 0:
                    var prev = smem_a[unsafe_offset=tid - 1] if src_a else smem_b[unsafe_offset=tid - 1]
                    if has_carry:
                        pref = _dfm_gpu_scan_comb[acc_dt, dtype, scan_op, False](carry, prev)
                        comptime if need_check:
                            if (pref - pref) != Scalar[acc_dt](0):
                                bad_tile = True
                            comptime if scan_op == 1:
                                if pref == Scalar[acc_dt](0) and carry != Scalar[acc_dt](0) and prev != Scalar[acc_dt](0):
                                    bad_tile = True
                    else:
                        pref = prev
                if has_pref:
                    s0 = _dfm_gpu_scan_comb[acc_dt, dtype, scan_op, False](pref, v0)
                    if cnt > 1:
                        s1 = _dfm_gpu_scan_comb[acc_dt, dtype, scan_op, False](s0, v1)
                    if cnt > 2:
                        s2 = _dfm_gpu_scan_comb[acc_dt, dtype, scan_op, False](s1, v2)
                    if cnt > 3:
                        s3 = _dfm_gpu_scan_comb[acc_dt, dtype, scan_op, False](s2, v3)
                comptime if need_check:
                    var inc_tot = smem_a[unsafe_offset=tid] if src_a else smem_b[unsafe_offset=tid]
                    if (inc_tot - inc_tot) != Scalar[acc_dt](0):
                        bad_tile = True
                    if has_carry and tid == active - 1:
                        var next_c = _dfm_gpu_scan_comb[acc_dt, dtype, scan_op, False](carry, inc_tot)
                        if (next_c - next_c) != Scalar[acc_dt](0):
                            bad_tile = True
                        comptime if scan_op == 1:
                            if next_c == Scalar[acc_dt](0) and carry != Scalar[acc_dt](0) and inc_tot != Scalar[acc_dt](0):
                                bad_tile = True
                    if has_pref and (pref - pref) != Scalar[acc_dt](0):
                        bad_tile = True
                    if (s0 - s0) != Scalar[acc_dt](0):
                        bad_tile = True
                    if cnt > 1 and (s1 - s1) != Scalar[acc_dt](0):
                        bad_tile = True
                    if cnt > 2 and (s2 - s2) != Scalar[acc_dt](0):
                        bad_tile = True
                    if cnt > 3 and (s3 - s3) != Scalar[acc_dt](0):
                        bad_tile = True
                    comptime if scan_op == 1:
                        if s0 == Scalar[acc_dt](0) and v0 != Scalar[acc_dt](0) and (not has_pref or pref != Scalar[acc_dt](0)):
                            bad_tile = True
                        if cnt > 1 and s1 == Scalar[acc_dt](0) and v1 != Scalar[acc_dt](0) and s0 != Scalar[acc_dt](0):
                            bad_tile = True
                        if cnt > 2 and s2 == Scalar[acc_dt](0) and v2 != Scalar[acc_dt](0) and s1 != Scalar[acc_dt](0):
                            bad_tile = True
                        if cnt > 3 and s3 == Scalar[acc_dt](0) and v3 != Scalar[acc_dt](0) and s2 != Scalar[acc_dt](0):
                            bad_tile = True
            comptime if need_check:
                smem_bad[unsafe_offset=tid] = Int32(1) if bad_tile else Int32(0)
                barrier()
                var bs = 128
                while bs > 0:
                    if tid < bs:
                        smem_bad[unsafe_offset=tid] = smem_bad[unsafe_offset=tid] | smem_bad[unsafe_offset=tid + bs]
                    barrier()
                    bs //= 2
                var do_serial = smem_bad[unsafe_offset=0] != Int32(0)
                if do_serial:
                    if tid == 0:
                        var sacc = carry.cast[dtype]().cast[acc_dt]()
                        var s_has = has_carry
                        for tp in range(tile_n):
                            var pos_i = (sl - 1 - (tile_start + tp)) if reverse else (tile_start + tp)
                            var tv = in_ptr[unsafe_offset=base + pos_i * inn].cast[acc_dt]()
                            sacc = _dfm_gpu_scan_comb[acc_dt, dtype, scan_op, True](sacc, tv) if s_has else tv
                            s_has = True
                            out_ptr[unsafe_offset=base + pos_i * inn] = sacc.cast[dtype]()
                        smem_a[unsafe_offset=0] = sacc
                    barrier()
                    carry = smem_a[unsafe_offset=0]
                    has_carry = True
                    barrier()
                else:
                    if cnt > 0:
                        comptime if reverse:
                            out_ptr[unsafe_offset=base + (sl - 1 - p0) * inn] = s0.cast[dtype]()
                            if cnt > 1:
                                out_ptr[unsafe_offset=base + (sl - 2 - p0) * inn] = s1.cast[dtype]()
                            if cnt > 2:
                                out_ptr[unsafe_offset=base + (sl - 3 - p0) * inn] = s2.cast[dtype]()
                            if cnt > 3:
                                out_ptr[unsafe_offset=base + (sl - 4 - p0) * inn] = s3.cast[dtype]()
                        else:
                            out_ptr[unsafe_offset=base + p0 * inn] = s0.cast[dtype]()
                            if cnt > 1:
                                out_ptr[unsafe_offset=base + (p0 + 1) * inn] = s1.cast[dtype]()
                            if cnt > 2:
                                out_ptr[unsafe_offset=base + (p0 + 2) * inn] = s2.cast[dtype]()
                            if cnt > 3:
                                out_ptr[unsafe_offset=base + (p0 + 3) * inn] = s3.cast[dtype]()
                    barrier()
                    if tid == active - 1:
                        var last_s = s0
                        if cnt > 1:
                            last_s = s1
                        if cnt > 2:
                            last_s = s2
                        if cnt > 3:
                            last_s = s3
                        smem_a[unsafe_offset=0] = last_s
                    barrier()
                    carry = smem_a[unsafe_offset=0]
                    has_carry = True
                    barrier()
            else:
                if cnt > 0:
                    comptime if reverse:
                        out_ptr[unsafe_offset=base + (sl - 1 - p0) * inn] = s0.cast[dtype]()
                        if cnt > 1:
                            out_ptr[unsafe_offset=base + (sl - 2 - p0) * inn] = s1.cast[dtype]()
                        if cnt > 2:
                            out_ptr[unsafe_offset=base + (sl - 3 - p0) * inn] = s2.cast[dtype]()
                        if cnt > 3:
                            out_ptr[unsafe_offset=base + (sl - 4 - p0) * inn] = s3.cast[dtype]()
                    else:
                        out_ptr[unsafe_offset=base + p0 * inn] = s0.cast[dtype]()
                        if cnt > 1:
                            out_ptr[unsafe_offset=base + (p0 + 1) * inn] = s1.cast[dtype]()
                        if cnt > 2:
                            out_ptr[unsafe_offset=base + (p0 + 2) * inn] = s2.cast[dtype]()
                        if cnt > 3:
                            out_ptr[unsafe_offset=base + (p0 + 3) * inn] = s3.cast[dtype]()
                barrier()
                if tid == active - 1:
                    var last_s = s0
                    if cnt > 1:
                        last_s = s1
                    if cnt > 2:
                        last_s = s2
                    if cnt > 3:
                        last_s = s3
                    smem_a[unsafe_offset=0] = last_s
                barrier()
                carry = smem_a[unsafe_offset=0]
                has_carry = True
                barrier()
            tile_start += 1024
    """
    |> String.trim_trailing()
  end

  defp emit_gpu_sort_serial(st) do
    kname = "_gpu_stage_#{st.id}"
    in_sc = Types.mojo_scalar(st.input_type)
    out_sc = Types.mojo_scalar(st.type)
    {_dims, axis_len, axis_stride, outer_size, base_expr} = sort_base_expr(st)

    sort_body =
      Ops.emit_heapsort_body(st, "b_in", "b_out", base_expr, axis_stride, axis_len, "        ")

    body =
      """
          var _s = Int(block_idx.x * block_dim.x + thread_idx.x)
          if _s < #{SymDim.to_mojo_int(outer_size)}:
      #{sort_body}
      """
      |> String.trim_trailing()

    {params, call_args} =
      with_dim_params(
        [
          "    b_in: Pointer[#{in_sc}, MutAnyOrigin],",
          "    b_out: Pointer[#{out_sc}, MutAnyOrigin],"
        ],
        ["d_#{st.input}", "d_#{st.out_node}"],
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

    grid = SymDim.to_mojo_int(SymDim.ceil_div(outer_size, @block_1d))

    launch =
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=#{@block_1d})"
      |> guard_launch([outer_size])

    {kernel, launch}
  end

  defp emit_gpu_conv_nhwc_im2col_helper do
    """
    def _dfm_gpu_conv_nhwc_im2col[dtype: DType, vec_w: Int, aln: Int](
        inp: Pointer[Scalar[dtype], MutAnyOrigin],
        col: Pointer[Scalar[dtype], MutAnyOrigin],
        n_start: Int32,
        n_cnt: Int32,
        h_in: Int32,
        w_in: Int32,
        ci: Int32,
        r_k: Int32,
        s_k: Int32,
        oh: Int32,
        ow: Int32,
        sh: Int32,
        sw: Int32,
        ph: Int32,
        pw: Int32,
        dh: Int32,
        dw: Int32,
    ):
        var c_vec = (Int32(block_idx.x) * Int32(block_dim.x) + Int32(thread_idx.x)) * Int32(vec_w)
        if c_vec >= ci:
            return
        var cw0 = Int32(block_idx.y) * Int32(block_dim.y) + Int32(thread_idx.y)
        var cw_stride = Int32(grid_dim.y) * Int32(block_dim.y)
        var total_nh = n_cnt * oh
        var nh_stride = Int32(grid_dim.z)
        var rs_ci = Int(r_k * s_k * ci)
        var zvec = SIMD[dtype, vec_w](0)

        var nh = Int32(block_idx.z)
        while nh < total_nh:
            var o_h = nh % oh
            var n = n_start + nh // oh
            var in_n_base = Int(n) * Int(h_in) * Int(w_in)
            var col_nh_base = Int(nh) * Int(ow)

            var cw = cw0
            while cw < ow:
                var col_row = (col_nh_base + Int(cw)) * rs_ci + Int(c_vec)
                var k_off = 0
                for kr in range(Int(r_k)):
                    var ih = o_h * sh - ph + Int32(kr) * dh
                    var valid_h = ih >= 0 and ih < h_in
                    var in_row = in_n_base + Int(ih) * Int(w_in)
                    for ks in range(Int(s_k)):
                        var iw = cw * sw - pw + Int32(ks) * dw
                        if valid_h and iw >= 0 and iw < w_in:
                            var v = _dfm_load_vec[dtype, vec_w, aln](inp, (in_row + Int(iw)) * Int(ci) + Int(c_vec))
                            _dfm_store_vec[dtype, vec_w, aln](col, col_row + k_off, v)
                        else:
                            _dfm_store_vec[dtype, vec_w, aln](col, col_row + k_off, zvec)
                        k_off += Int(ci)
                cw += cw_stride
            nh += nh_stride
    """
    |> String.trim_trailing()
  end

  defp emit_gpu_ker_permute_helper do
    """
    def _dfm_gpu_ker_permute[dtype: DType](
        src: Pointer[Scalar[dtype], MutAnyOrigin],
        dst: Pointer[Scalar[dtype], MutAnyOrigin],
        co: Int32,
        ci: Int32,
        r_k: Int32,
        s_k: Int32,
        mode: Int32,
    ):
        var total = Int(co) * Int(ci) * Int(r_k) * Int(s_k)
        var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
        var stride = Int(grid_dim.x * block_dim.x)
        var co_i = Int(co)
        var ci_i = Int(ci)
        var r_i = Int(r_k)
        var s_i = Int(s_k)
        while idx < total:
            if mode == 0 or mode == 1:
                # Target OHWI: [CO, R, S, CI]
                var c_in = idx % ci_i
                var t1 = idx // ci_i
                var ks = t1 % s_i
                var t2 = t1 // s_i
                var kr = t2 % r_i
                var c_out = t2 // r_i
                var s_off = 0
                if mode == 0:
                    # HWOI: [R, S, CO, CI]
                    s_off = ((kr * s_i + ks) * co_i + c_out) * ci_i + c_in
                else:
                    # IHWO: [CI, R, S, CO]
                    s_off = ((c_in * r_i + kr) * s_i + ks) * co_i + c_out
                dst[unsafe_offset=idx] = src[unsafe_offset=s_off]
            elif mode == 6:
                # OIHW [CO, CI, R, S] -> HWIO [R, S, CI, CO]
                var c_out = idx % co_i
                var t1 = idx // co_i
                var c_in = t1 % ci_i
                var t2 = t1 // ci_i
                var ks = t2 % s_i
                var kr = t2 // s_i
                dst[unsafe_offset=idx] = src[unsafe_offset=((c_out * ci_i + c_in) * r_i + kr) * s_i + ks]
            else:
                # Target OIHW: [CO, CI, R, S]
                var ks = idx % s_i
                var t1 = idx // s_i
                var kr = t1 % r_i
                var t2 = t1 // r_i
                var c_in = t2 % ci_i
                var c_out = t2 // ci_i
                var s_off = 0
                if mode == 2:
                    # IOHW: [CI, CO, R, S]
                    s_off = ((c_in * co_i + c_out) * r_i + kr) * s_i + ks
                elif mode == 3:
                    # HWIO: [R, S, CI, CO]
                    s_off = ((kr * s_i + ks) * ci_i + c_in) * co_i + c_out
                elif mode == 4:
                    # HWOI: [R, S, CO, CI]
                    s_off = ((kr * s_i + ks) * co_i + c_out) * ci_i + c_in
                else:
                    # IHWO: [CI, R, S, CO]
                    s_off = ((c_in * r_i + kr) * s_i + ks) * co_i + c_out
                dst[unsafe_offset=idx] = src[unsafe_offset=s_off]
            idx += stride
    """
    |> String.trim_trailing()
  end

  defp emit_gpu_conv_dw_im2col_helper do
    """
    def _dfm_gpu_conv_dw_im2col[dtype: DType](
        inp: Pointer[Scalar[dtype], MutAnyOrigin],
        col: Pointer[Scalar[dtype], MutAnyOrigin],
        n_start: Int64,
        n_cnt: Int64,
        ci_tot: Int64,
        h_in: Int32,
        w_in: Int32,
        r_k: Int32,
        s_k: Int32,
        h_g: Int32,
        w_g: Int32,
        sh: Int32,
        sw: Int32,
        ph: Int32,
        pw: Int32,
        dh: Int32,
        dw: Int32,
    ):
        var gw = Int(block_idx.x) * 32 + Int(thread_idx.x)
        var wg_i = Int(w_g)
        if gw >= wg_i:
            return
        var hg_i = Int(h_g)
        var hin_i = Int(h_in)
        var win_i = Int(w_in)
        var in_hw = hin_i * win_i
        var p_hw = hg_i * wg_i
        var rs = Int(r_k) * Int(s_k)
        var ci_i = Int(ci_tot)
        var total_nci = Int(n_cnt) * ci_i
        var n_start_ci = Int(n_start) * ci_i
        var zval = Scalar[dtype](0)
        var gw_dw = gw * Int(dw) - Int(pw)
        var dh_i = Int(dh)
        var ph_i = Int(ph)
        var sh_i = Int(sh)
        var sw_i = Int(sw)
        var z_stride = Int(grid_dim.z)
        var y_stride = Int(grid_dim.y) * 8
        var gh0 = Int(block_idx.y) * 8 + Int(thread_idx.y)
        var nci = Int(block_idx.z)
        while nci < total_nci:
            var in_base = (n_start_ci + nci) * in_hw
            var col_nci_base = nci * rs * p_hw
            var gh = gh0
            while gh < hg_i:
                var col_base = col_nci_base + gh * wg_i + gw
                var gh_dh = gh * dh_i - ph_i
                var k_idx = 0
                for kr in range(Int(r_k)):
                    var ih = gh_dh + kr * sh_i
                    var valid_h = ih >= 0 and ih < hin_i
                    var in_row = in_base + ih * win_i
                    for ks in range(Int(s_k)):
                        var iw = gw_dw + ks * sw_i
                        if valid_h and iw >= 0 and iw < win_i:
                            col[unsafe_offset=col_base + k_idx * p_hw] = inp[unsafe_offset=in_row + iw]
                        else:
                            col[unsafe_offset=col_base + k_idx * p_hw] = zval
                        k_idx += 1
                gh += y_stride
            nci += z_stride
    """
    |> String.trim_trailing()
  end

  defp emit_gpu_conv_grp_im2col_helper do
    """
    def _dfm_gpu_conv_grp_im2col[dtype: DType](
        inp: Pointer[Scalar[dtype], MutAnyOrigin],
        col: Pointer[Scalar[dtype], MutAnyOrigin],
        n_start: Int64,
        n_cnt: Int64,
        ci_tot: Int64,
        h_in: Int32,
        w_in: Int32,
        r_k: Int32,
        s_k: Int32,
        oh: Int32,
        ow: Int32,
        sh: Int32,
        sw: Int32,
        ph: Int32,
        pw: Int32,
        dh: Int32,
        dw: Int32,
    ):
        var ox = Int(block_idx.x) * 32 + Int(thread_idx.x)
        var ow_i = Int(ow)
        if ox >= ow_i:
            return
        var oh_i = Int(oh)
        var hin_i = Int(h_in)
        var win_i = Int(w_in)
        var in_hw = hin_i * win_i
        var p_hw = oh_i * ow_i
        var np = Int(n_cnt) * p_hw
        var rs = Int(r_k) * Int(s_k)
        var ci_i = Int(ci_tot)
        var total_nci = Int(n_cnt) * ci_i
        var zval = Scalar[dtype](0)
        var ox_sw = ox * Int(sw) - Int(pw)
        var sh_i = Int(sh)
        var ph_i = Int(ph)
        var dh_i = Int(dh)
        var dw_i = Int(dw)
        var z_stride = Int(grid_dim.z)
        var y_stride = Int(grid_dim.y) * 8
        var oy0 = Int(block_idx.y) * 8 + Int(thread_idx.y)
        var nci = Int(block_idx.z)
        while nci < total_nci:
            var n_rel: Int
            var ci: Int
            if total_nci <= 2147483647:
                n_rel = Int(Int32(nci) // Int32(ci_i))
                ci = Int(Int32(nci) % Int32(ci_i))
            else:
                n_rel = nci // ci_i
                ci = nci % ci_i
            var in_base = ((Int(n_start) + n_rel) * ci_i + ci) * in_hw
            var col_nci_base = ci * rs * np + n_rel * p_hw
            var oy = oy0
            while oy < oh_i:
                var col_base = col_nci_base + oy * ow_i + ox
                var oy_sh = oy * sh_i - ph_i
                var k_idx = 0
                for kr in range(Int(r_k)):
                    var ih = oy_sh + kr * dh_i
                    var valid_h = ih >= 0 and ih < hin_i
                    var in_row = in_base + ih * win_i
                    for ks in range(Int(s_k)):
                        var iw = ox_sw + ks * dw_i
                        if valid_h and iw >= 0 and iw < win_i:
                            col[unsafe_offset=col_base + k_idx * np] = inp[unsafe_offset=in_row + iw]
                        else:
                            col[unsafe_offset=col_base + k_idx * np] = zval
                        k_idx += 1
                oy += y_stride
            nci += z_stride
    """
    |> String.trim_trailing()
  end

  defp emit_gpu_conv_grp_scatter_helper do
    """
    def _dfm_gpu_conv_grp_scatter[dtype: DType](
        src: Pointer[Scalar[dtype], MutAnyOrigin],
        dst: Pointer[Scalar[dtype], MutAnyOrigin],
        n_start: Int64,
        n_cnt: Int64,
        co: Int64,
        p_hw: Int64,
    ):
        var p_i = Int(p_hw)
        var co_i = Int(co)
        var n_i = Int(n_cnt)
        var p = Int(block_idx.x * block_dim.x + thread_idx.x)
        if p >= p_i:
            return
        var nc = Int(block_idx.y)
        var nc_stride = Int(grid_dim.y)
        var total_nc = n_i * co_i
        while nc < total_nc:
            var n_rel: Int
            var c: Int
            if total_nc <= 2147483647:
                n_rel = Int(Int32(nc) // Int32(co_i))
                c = Int(Int32(nc) % Int32(co_i))
            else:
                n_rel = nc // co_i
                c = nc % co_i
            var dst_off = ((Int(n_start) + n_rel) * co_i + c) * p_i + p
            var src_off = (c * n_i + n_rel) * p_i + p
            dst[unsafe_offset=dst_off] = src[unsafe_offset=src_off]
            nc += nc_stride
    """
    |> String.trim_trailing()
  end

  defp emit_gpu_dw_reduce_n_helper do
    """
    def _dfm_gpu_dw_reduce_n[dtype: DType](
        part: Pointer[Scalar[dtype], MutAnyOrigin],
        dst: Pointer[Scalar[dtype], MutAnyOrigin],
        n_cnt: Int32,
        elems: Int32,
    ):
        var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
        var e_i = Int(elems)
        var stride = Int(grid_dim.x * block_dim.x)
        while idx < e_i:
            var acc = Float32(0.0)
            for n in range(Int(n_cnt)):
                acc += Float32(part[unsafe_offset=n * e_i + idx])
            dst[unsafe_offset=idx] = Scalar[dtype](acc)
            idx += stride
    """
    |> String.trim_trailing()
  end

  defp emit_gpu_dw_accum_f32_helper do
    """
    def _dfm_gpu_dw_accum_f32[dtype: DType](
        part: Pointer[Scalar[dtype], MutAnyOrigin],
        acc: Pointer[Float32, MutAnyOrigin],
        elems: Int32,
        first_iter: Int32,
    ):
        var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
        var e_i = Int(elems)
        var stride = Int(grid_dim.x * block_dim.x)
        while idx < e_i:
            var v = Float32(part[unsafe_offset=idx])
            if first_iter != 0:
                acc[unsafe_offset=idx] = v
            else:
                acc[unsafe_offset=idx] = acc[unsafe_offset=idx] + v
            idx += stride
    """
    |> String.trim_trailing()
  end

  defp emit_gpu_cast_f32_to_helper do
    """
    def _dfm_gpu_cast_f32_to[dtype: DType](
        src: Pointer[Float32, MutAnyOrigin],
        dst: Pointer[Scalar[dtype], MutAnyOrigin],
        elems: Int32,
    ):
        var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
        var e_i = Int(elems)
        var stride = Int(grid_dim.x * block_dim.x)
        while idx < e_i:
            dst[unsafe_offset=idx] = Scalar[dtype](src[unsafe_offset=idx])
            idx += stride
    """
    |> String.trim_trailing()
  end

  defp emit_gpu_conv_dx_col2im_nchw_helper do
    """
    def _dfm_gpu_conv_dx_col2im_nchw[dtype: DType](
        col: Pointer[Scalar[dtype], MutAnyOrigin],
        dst: Pointer[Scalar[dtype], MutAnyOrigin],
        n_start: Int64,
        n_cnt: Int64,
        co: Int64,
        r_k: Int32,
        s_k: Int32,
        h_g: Int32,
        w_g: Int32,
        oh: Int32,
        ow: Int32,
        ph: Int32,
        pw: Int32,
        dh: Int32,
        dw: Int32,
        id_h: Int32,
        id_w: Int32,
    ):
        var ox = Int(block_idx.x) * 32 + Int(thread_idx.x)
        var ow_i = Int(ow)
        if ox >= ow_i:
            return
        var oh_i = Int(oh)
        var hg_i = Int(h_g)
        var wg_i = Int(w_g)
        var p_g = hg_i * wg_i
        var rs = Int(r_k) * Int(s_k)
        var co_i = Int(co)
        var total_nco = Int(n_cnt) * co_i
        var n_start_co = Int(n_start) * co_i
        var out_hw = oh_i * ow_i
        var ox32 = Int32(ox)
        var z_stride = Int(grid_dim.z)
        var y_stride = Int(grid_dim.y) * 8
        var oy0 = Int(block_idx.y) * 8 + Int(thread_idx.y)
        var nco = Int(block_idx.z)
        while nco < total_nco:
            var col_nco_base = nco * rs * p_g
            var dst_nco_base = (n_start_co + nco) * out_hw
            var oy = oy0
            while oy < oh_i:
                var oy32 = Int32(oy)
                var acc = Float32(0.0)
                for kr in range(Int(r_k)):
                    var pos_h = oy32 - ph + Int32(kr) * dh
                    if pos_h >= 0 and (pos_h % id_h) == 0:
                        var ih = Int(pos_h // id_h)
                        if ih < hg_i:
                            var row_base = col_nco_base + ih * wg_i
                            var kr_s = kr * Int(s_k)
                            for ks in range(Int(s_k)):
                                var pos_w = ox32 - pw + Int32(ks) * dw
                                if pos_w >= 0 and (pos_w % id_w) == 0:
                                    var iw = Int(pos_w // id_w)
                                    if iw < wg_i:
                                        acc += Float32(col[unsafe_offset=row_base + (kr_s + ks) * p_g + iw])
                dst[unsafe_offset=dst_nco_base + oy * ow_i + ox] = Scalar[dtype](acc)
                oy += y_stride
            nco += z_stride
    """
    |> String.trim_trailing()
  end

  defp emit_gpu_conv_dx_col2im_nhwc_helper do
    """
    def _dfm_gpu_conv_dx_col2im_nhwc[dtype: DType](
        col: Pointer[Scalar[dtype], MutAnyOrigin],
        dst: Pointer[Scalar[dtype], MutAnyOrigin],
        n_start: Int32,
        n_cnt: Int32,
        co: Int32,
        r_k: Int32,
        s_k: Int32,
        h_g: Int32,
        w_g: Int32,
        oh: Int32,
        ow: Int32,
        ph: Int32,
        pw: Int32,
        dh: Int32,
        dw: Int32,
        id_h: Int32,
        id_w: Int32,
    ):
        var co_i = Int(co)
        var oh_i = Int(oh)
        var ow_i = Int(ow)
        var hg_i = Int(h_g)
        var wg_i = Int(w_g)
        var rs = Int(r_k) * Int(s_k)
        var co_rs = co_i * rs
        var total = Int(n_cnt) * oh_i * ow_i * co_i
        var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
        var stride = Int(grid_dim.x * block_dim.x)
        var dst_base = Int(n_start) * oh_i * ow_i * co_i
        while idx < total:
            var c = idx % co_i
            var t1 = idx // co_i
            var ox = Int32(t1 % ow_i)
            var t2 = t1 // ow_i
            var oy = Int32(t2 % oh_i)
            var n_rel = t2 // oh_i
            var n_g_base = n_rel * hg_i * wg_i
            var acc = Float32(0.0)
            for kr in range(Int(r_k)):
                var pos_h = oy - ph + Int32(kr) * dh
                if pos_h >= 0 and (pos_h % id_h) == 0:
                    var ih = Int(pos_h // id_h)
                    if ih < hg_i:
                        for ks in range(Int(s_k)):
                            var pos_w = ox - pw + Int32(ks) * dw
                            if pos_w >= 0 and (pos_w % id_w) == 0:
                                var iw = Int(pos_w // id_w)
                                if iw < wg_i:
                                    var col_off = (n_g_base + ih * wg_i + iw) * co_rs + c * rs + kr * Int(s_k) + ks
                                    acc += Float32(col[unsafe_offset=col_off])
            dst[unsafe_offset=dst_base + idx] = Scalar[dtype](acc)
            idx += stride
    """
    |> String.trim_trailing()
  end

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
        m_e = SymDim.to_mojo_int(m_dim)
        n_e = SymDim.to_mojo_int(n_dim)
        k_e = SymDim.to_mojo_int(k_dim)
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
          #{ind}var _ta_#{mm_id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(#{a_buf}.unsafe_ptr())), #{SymDim.to_mojo_row_major([m_dim, k_dim])})
          #{ind}var _tb_#{mm_id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(#{b_buf}.unsafe_ptr())), #{SymDim.to_mojo_row_major(b_dims)})
          #{ind}var _tc_#{mm_id} = TileTensor(#{c_buf}, #{SymDim.to_mojo_row_major([m_dim, n_dim])})
          #{ind}#{hw_mm}
          """
          |> String.trim_trailing()

        if type in [{:f, 16}, {:bf, 16}] do
          """
          #{ind}comptime if #{arch_is_gfx10_expr()}:
          #{ind}    ctx[].enqueue_function[_dfm_apple_gemm_fb[#{dt}, #{tb_str}]](#{a_buf}, #{b_buf}, #{c_buf}, Int64(#{m_e}), Int64(#{n_e}), Int64(#{k_e}), grid_dim=((#{m_e}) * (#{n_e}) + 255) // 256, block_dim=256)
          #{ind}else:
          #{String.replace(hw_block, "\n", "\n    ") |> then(&("    " <> &1))}
          """
          |> String.trim_trailing()
        else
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
    mk_cnt = SymDim.to_mojo_int(SymDim.max_one(mk))
    kn_cnt = SymDim.to_mojo_int(SymDim.max_one(kn))
    mn_cnt = SymDim.to_mojo_int(SymDim.max_one(mn))
    mk_bytes = SymDim.to_mojo_int(SymDim.mul(mk, bw))
    kn_bytes = SymDim.to_mojo_int(SymDim.mul(kn, bw))
    mn_bytes = SymDim.to_mojo_int(SymDim.mul(mn, bw))
    b_e = SymDim.to_mojo_int(batch_dim)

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
          #{ind}var _bta_#{mm_id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(#{a_buf}.unsafe_ptr())), #{SymDim.to_mojo_row_major([batch_dim, m_dim, k_dim])})
          #{ind}var _btb_#{mm_id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(#{b_buf}.unsafe_ptr())), #{SymDim.to_mojo_row_major(b_dims_3d)})
          #{ind}var _btc_#{mm_id} = TileTensor(#{c_buf}, #{SymDim.to_mojo_row_major([batch_dim, m_dim, n_dim])})
          #{ind}#{bmm_call}
          """
          |> String.trim_trailing()

        if type in [{:f, 16}, {:bf, 16}] do
          m_e = SymDim.to_mojo_int(m_dim)
          n_e = SymDim.to_mojo_int(n_dim)
          k_e = SymDim.to_mojo_int(k_dim)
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
        else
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

  defp emit_gpu_conv(st, scratch, %{apple_fb?: apple_fb?, allow_tf32?: allow_tf32?} = cg_ctx) do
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
          k_off = SymDim.to_mojo_int(Map.fetch!(offs, :k))
          k_tot = SymDim.to_mojo_int(SymDim.max_one(Types.shape_size(st.kernel_shape)))

          {[
             "        var _ck_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{k_off}).unsafe_bitcast[#{sc}](), #{k_tot}, owning=False)",
             emit_tiled_transpose_launch(st.type, "d_#{st.kernel}", "_ck_#{st.id}", 1, ci, co)
           ], "_ck_#{st.id}"}
        end

      x_stride_bytes = SymDim.to_mojo_int(SymDim.mul(SymDim.mul(ci, sp), bw))
      y_stride_bytes = SymDim.to_mojo_int(SymDim.mul(SymDim.mul(co, sp), bw))
      x_cnt = SymDim.to_mojo_int(SymDim.max_one(SymDim.mul(ci, sp)))
      y_cnt = SymDim.to_mojo_int(SymDim.max_one(SymDim.mul(co, sp)))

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
      x_tot = SymDim.to_mojo_int(SymDim.max_one(Types.shape_size(st.input_shape)))
      y_tot = SymDim.to_mojo_int(SymDim.max_one(st.size))

      {pre_lines, x_buf} =
        if info.in_nchw? do
          x_off = SymDim.to_mojo_int(Map.fetch!(offs, :x))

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
          y_off = SymDim.to_mojo_int(Map.fetch!(offs, :y))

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

    c_e = SymDim.to_mojo_int(info.c)
    h_in_e = SymDim.to_mojo_int(info.h_in)
    w_in_e = SymDim.to_mojo_int(info.w_in)
    oh_e = SymDim.to_mojo_int(info.oh)
    ow_e = SymDim.to_mojo_int(info.ow)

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
        gx = SymDim.to_mojo_int(SymDim.ceil_div(info.ow, 32))
        gy_raw = SymDim.to_mojo_int(SymDim.ceil_div(info.oh, 8))
        nc_e = SymDim.to_mojo_int(nc)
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
        gx = SymDim.to_mojo_int(SymDim.ceil_div(info.ow, 32))
        gy_raw = SymDim.to_mojo_int(SymDim.ceil_div(info.oh, 8))
        nc_e = SymDim.to_mojo_int(nc)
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
        total_e = SymDim.to_mojo_int(st.size)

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
    n_e = SymDim.to_mojo_int(info.n_batch)
    c_e = SymDim.to_mojo_int(info.c)
    hin_e = SymDim.to_mojo_int(info.h_in)
    win_e = SymDim.to_mojo_int(info.w_in)
    hg_e = SymDim.to_mojo_int(info.h_g)
    wg_e = SymDim.to_mojo_int(info.w_g)
    r_e = SymDim.to_mojo_int(info.r)
    s_e = SymDim.to_mojo_int(info.s)
    rs_e = SymDim.to_mojo_int(SymDim.mul(info.r, info.s))
    nblocks_e = SymDim.to_mojo_int(SymDim.mul(info.c, SymDim.mul(info.r, info.s)))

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
    n_e = SymDim.to_mojo_int(n_b)
    g_cnt = info.g_cnt
    ci_tot = info.c_in_total
    co_tot = info.c_out_total
    co_g = info.c_out_g
    r = info.r
    s = info.s
    k_col = info.k_col
    p_hw = info.p_hw
    hin_e = SymDim.to_mojo_int(info.h_in)
    win_e = SymDim.to_mojo_int(info.w_in)
    hg_e = SymDim.to_mojo_int(info.h_g)
    wg_e = SymDim.to_mojo_int(info.w_g)
    dw_elems = co_tot * k_col
    dw_grid = min(div(dw_elems + 255, 256), 65_535)

    {x_pre, x_nchw_buf} =
      if info.nhwc? do
        x_off = SymDim.to_mojo_int(Map.fetch!(offs, :x))
        x_tot = SymDim.to_mojo_int(SymDim.max_one(Types.shape_size(st.input_shape)))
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
        k_off = SymDim.to_mojo_int(Map.fetch!(offs, :k))
        k_tot = SymDim.to_mojo_int(SymDim.max_one(Types.shape_size(st.kernel_shape)))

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
        y_off = SymDim.to_mojo_int(Map.fetch!(offs, :y))
        y_tot = SymDim.to_mojo_int(SymDim.max_one(st.size))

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
            col_off = SymDim.to_mojo_int(Map.fetch!(offs, :col))
            col_elems = SymDim.mul(SymDim.mul(n_b, ci_tot * r * s), p_hw)
            col_cnt = SymDim.to_mojo_int(SymDim.max_one(col_elems))
            nci = SymDim.mul(n_b, ci_tot)
            nci_e = SymDim.to_mojo_int(nci)
            gx_e = SymDim.to_mojo_int(SymDim.ceil_div(info.w_g, 32))
            gy_e = SymDim.to_mojo_int(SymDim.ceil_div(info.h_g, 8))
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
            part_off = SymDim.to_mojo_int(Map.fetch!(offs, :part))
            part_elems = SymDim.mul(n_b, dw_elems)
            part_cnt = SymDim.to_mojo_int(SymDim.max_one(part_elems))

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
        col_off = if info.needs_col?, do: SymDim.to_mojo_int(Map.fetch!(offs, :col)), else: "0"
        col_elems = SymDim.mul(ci_tot * r * s, p_hw)
        col_cnt = SymDim.to_mojo_int(SymDim.max_one(col_elems))
        x_slice_bytes = SymDim.to_mojo_int(SymDim.mul(SymDim.mul(ci_tot, p_hw), bw))
        g_slice_elems = SymDim.mul(co_tot, p_hw)
        g_slice_cnt = SymDim.to_mojo_int(SymDim.max_one(g_slice_elems))
        g_slice_bytes = SymDim.to_mojo_int(SymDim.mul(g_slice_elems, bw))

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
            part_off = SymDim.to_mojo_int(Map.fetch!(offs, :part))
            acc_off = SymDim.to_mojo_int(Map.fetch!(offs, :acc))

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
            gx_e = SymDim.to_mojo_int(SymDim.ceil_div(info.w_g, 32))
            gy_e = SymDim.to_mojo_int(SymDim.ceil_div(info.h_g, 8))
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
    n_e = SymDim.to_mojo_int(n)
    fg = info.fg
    ci_tot = info.c_in
    ci_g = info.c_in_g
    co_tot = info.c_out
    co_g = info.c_out_g
    r = info.r
    s = info.s
    rs = r * s
    hg_e = SymDim.to_mojo_int(info.h_g)
    wg_e = SymDim.to_mojo_int(info.w_g)
    oh_e = SymDim.to_mojo_int(info.oh)
    ow_e = SymDim.to_mojo_int(info.ow)
    in_hw = info.in_hw

    {k_pre, k_ohwi_buf} =
      if info.needs_k_scratch? do
        k_off = SymDim.to_mojo_int(Map.fetch!(offs, :k))
        k_tot = SymDim.to_mojo_int(SymDim.max_one(Types.shape_size(st.kernel_shape)))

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

    col_off = SymDim.to_mojo_int(Map.fetch!(offs, :col))

    if info.nhwc_direct? do
      # Direct NHWC GEMM + gather-col2im (fg == 1, zero X/Y transpose!)
      core_lines =
        if info.col_batched? do
          m_all = SymDim.mul(n, in_hw)
          col_elems = SymDim.mul(m_all, co_tot * rs)
          col_cnt = SymDim.to_mojo_int(SymDim.max_one(col_elems))
          out_tot_e = SymDim.to_mojo_int(st.size)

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
          col_cnt = SymDim.to_mojo_int(SymDim.max_one(col_elems))
          x_sl_elems = SymDim.mul(in_hw, ci_tot)
          x_sl_cnt = SymDim.to_mojo_int(SymDim.max_one(x_sl_elems))
          x_sl_bytes = SymDim.to_mojo_int(SymDim.mul(x_sl_elems, bw))
          out_sl_e = SymDim.to_mojo_int(SymDim.mul(SymDim.mul(info.oh, info.ow), co_tot))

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
          x_off = SymDim.to_mojo_int(Map.fetch!(offs, :x))
          x_tot = SymDim.to_mojo_int(SymDim.max_one(Types.shape_size(st.input_shape)))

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
          y_off = SymDim.to_mojo_int(Map.fetch!(offs, :y))
          y_tot = SymDim.to_mojo_int(SymDim.max_one(st.size))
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
      x_sl_cnt = SymDim.to_mojo_int(SymDim.max_one(x_sl_elems))
      x_sl_bytes = SymDim.to_mojo_int(SymDim.mul(x_sl_elems, bw))
      col_n_elems = SymDim.mul(co_tot * rs, in_hw)
      col_n_cnt = SymDim.to_mojo_int(SymDim.max_one(col_n_elems))
      col_n_bytes = SymDim.to_mojo_int(SymDim.mul(col_n_elems, bw))

      core_lines =
        if info.col_batched? do
          col_all_elems = SymDim.mul(n, col_n_elems)
          col_all_cnt = SymDim.to_mojo_int(SymDim.max_one(col_all_elems))
          nco = SymDim.mul(n, co_tot)
          nco_e = SymDim.to_mojo_int(nco)
          gx_e = SymDim.to_mojo_int(SymDim.ceil_div(info.ow, 32))
          gy_e = SymDim.to_mojo_int(SymDim.ceil_div(info.oh, 8))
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
          gx_e = SymDim.to_mojo_int(SymDim.ceil_div(info.ow, 32))
          gy_e = SymDim.to_mojo_int(SymDim.ceil_div(info.oh, 8))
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
    n_e = SymDim.to_mojo_int(n)
    fg = info.fg
    ci_tot = info.c_in
    ci_g = info.c_in_g
    co_tot = info.c_out
    co_g = info.c_out_g
    r = info.r
    s = info.s
    k_dim_g = info.k_dim_g
    hin_e = SymDim.to_mojo_int(info.h_in)
    win_e = SymDim.to_mojo_int(info.w_in)
    oh_e = SymDim.to_mojo_int(info.oh)
    ow_e = SymDim.to_mojo_int(info.ow)
    out_hw = info.out_hw
    p_e = SymDim.to_mojo_int(out_hw)

    {x_pre, x_nchw_buf} =
      if info.in_nhwc? do
        x_off = SymDim.to_mojo_int(Map.fetch!(offs, :x))
        x_tot = SymDim.to_mojo_int(SymDim.max_one(Types.shape_size(st.input_shape)))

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
        k_off = SymDim.to_mojo_int(Map.fetch!(offs, :k))
        k_tot = SymDim.to_mojo_int(SymDim.max_one(Types.shape_size(st.kernel_shape)))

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
        y_off = SymDim.to_mojo_int(Map.fetch!(offs, :y))
        y_tot = SymDim.to_mojo_int(SymDim.max_one(st.size))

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

    col_off = SymDim.to_mojo_int(Map.fetch!(offs, :col))
    rows_tot = ci_tot * r * s

    core_lines =
      if info.col_batched? do
        np = SymDim.mul(n, out_hw)
        col_elems = SymDim.mul(rows_tot, np)
        col_cnt = SymDim.to_mojo_int(SymDim.max_one(col_elems))
        nci = SymDim.mul(n, ci_tot)
        nci_e = SymDim.to_mojo_int(nci)
        gx_e = SymDim.to_mojo_int(SymDim.ceil_div(info.ow, 32))
        gy_e = SymDim.to_mojo_int(SymDim.ceil_div(info.oh, 8))
        g_expr = "(#{gx_e}, min(#{gy_e}, 65535), min(#{nci_e}, 65535))"

        {yg_decl, gemm_dst, scatter_lines} =
          if info.needs_yg? do
            yg_off = SymDim.to_mojo_int(Map.fetch!(offs, :yg))
            yg_elems = SymDim.mul(co_tot, np)
            yg_cnt = SymDim.to_mojo_int(SymDim.max_one(yg_elems))
            nco_e = SymDim.to_mojo_int(SymDim.mul(n, co_tot))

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
        col_cnt = SymDim.to_mojo_int(SymDim.max_one(col_elems))
        y_sl_elems = SymDim.mul(co_tot, out_hw)
        y_sl_cnt = SymDim.to_mojo_int(SymDim.max_one(y_sl_elems))
        y_sl_bytes = SymDim.to_mojo_int(SymDim.mul(y_sl_elems, bw))
        gx_e = SymDim.to_mojo_int(SymDim.ceil_div(info.ow, 32))
        gy_e = SymDim.to_mojo_int(SymDim.ceil_div(info.oh, 8))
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
    x_tot = SymDim.to_mojo_int(SymDim.max_one(Types.shape_size(st.input_shape)))
    k_tot = SymDim.to_mojo_int(SymDim.max_one(Types.shape_size(st.kernel_shape)))
    y_tot = SymDim.to_mojo_int(SymDim.max_one(st.size))
    n_out_hw = SymDim.mul(n, info.out_hw)

    {x_pre, x_nhwc_buf} =
      if info.in_nchw? do
        x_off = SymDim.to_mojo_int(Map.fetch!(offs, :x))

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
        y_off = SymDim.to_mojo_int(Map.fetch!(offs, :y))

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
        do: SymDim.to_mojo_int(Map.fetch!(offs, :k)),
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

    h_in_e = SymDim.to_mojo_int(info.h_in)
    w_in_e = SymDim.to_mojo_int(info.w_in)
    oh_e = SymDim.to_mojo_int(info.oh)
    ow_e = SymDim.to_mojo_int(info.ow)
    col_off = SymDim.to_mojo_int(Map.fetch!(offs, :col))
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
        "#{ind}var _cth_#{st.id} = (#{SymDim.to_mojo_int(ci)}) // #{vec_w}",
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
        col_cnt = SymDim.to_mojo_int(SymDim.max_one(col_elems))
        n_e = SymDim.to_mojo_int(n)

        [
          "#{ind}var _ccol_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{col_off}).unsafe_bitcast[#{sc}](), #{col_cnt}, owning=False)"
        ] ++
          im2col_grid.(n_e, ind) ++
          [
            "#{ind}ctx[].enqueue_function[_dfm_gpu_conv_nhwc_im2col[#{dt}, #{vec_w}, #{aln}]](#{x_nhwc_buf}, _ccol_#{st.id}, Int32(0), Int32(#{n_e}), Int32(#{h_in_e}), Int32(#{w_in_e}), Int32(#{SymDim.to_mojo_int(ci)}), Int32(#{r}), Int32(#{s}), Int32(#{oh_e}), Int32(#{ow_e}), Int32(#{info.sh}), Int32(#{info.sw}), Int32(#{info.ph}), Int32(#{info.pw}), Int32(#{info.dh}), Int32(#{info.dw}), grid_dim=(_gdx_#{st.id}, _gdy_#{st.id}, _gdz_#{st.id}), block_dim=(_bdx_#{st.id}, _bdy_#{st.id}))",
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
        col_cnt = SymDim.to_mojo_int(SymDim.max_one(col_elems))
        y_slice_elems = SymDim.mul(info.out_hw, co)
        y_slice_cnt = SymDim.to_mojo_int(SymDim.max_one(y_slice_elems))
        y_slice_bytes = SymDim.to_mojo_int(SymDim.mul(y_slice_elems, bw))

        [
          "#{ind}var _ccol_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{col_off}).unsafe_bitcast[#{sc}](), #{col_cnt}, owning=False)",
          "#{ind}var _cyb_#{st.id} = Int(#{y_nhwc_buf}.unsafe_ptr())"
        ] ++
          im2col_grid.("1", ind) ++
          [
            "#{ind}for _cn_#{st.id} in range(#{SymDim.to_mojo_int(n)}):",
            "#{ind}    ctx[].enqueue_function[_dfm_gpu_conv_nhwc_im2col[#{dt}, #{vec_w}, #{aln}]](#{x_nhwc_buf}, _ccol_#{st.id}, Int32(_cn_#{st.id}), Int32(1), Int32(#{h_in_e}), Int32(#{w_in_e}), Int32(#{SymDim.to_mojo_int(ci)}), Int32(#{r}), Int32(#{s}), Int32(#{oh_e}), Int32(#{ow_e}), Int32(#{info.sh}), Int32(#{info.sw}), Int32(#{info.ph}), Int32(#{info.pw}), Int32(#{info.dh}), Int32(#{info.dw}), grid_dim=(_gdx_#{st.id}, _gdy_#{st.id}, _gdz_#{st.id}), block_dim=(_bdx_#{st.id}, _bdy_#{st.id}))",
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
                    var _ctx_#{st.id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(#{x_nhwc_buf}.unsafe_ptr())), #{SymDim.to_mojo_row_major([n, info.h_in, info.w_in, ci])})
                    var _ctk_#{st.id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(#{ohwi_k_buf}.unsafe_ptr())), #{SymDim.to_mojo_row_major([co, k_dim])})
                    var _cty_#{st.id} = TileTensor(#{y_nhwc_buf}, #{SymDim.to_mojo_row_major([n_out_hw, co])})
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
    x_tot = SymDim.to_mojo_int(SymDim.max_one(Types.shape_size(st.input_shape)))
    k_tot = SymDim.to_mojo_int(SymDim.max_one(Types.shape_size(st.kernel_shape)))
    y_tot = SymDim.to_mojo_int(SymDim.max_one(st.size))
    h_in_e = SymDim.to_mojo_int(info.h_in)
    w_in_e = SymDim.to_mojo_int(info.w_in)
    oh_e = SymDim.to_mojo_int(info.oh)
    ow_e = SymDim.to_mojo_int(info.ow)

    {x_pre, x_nhwc_buf} =
      if info.in_nchw? do
        x_off = SymDim.to_mojo_int(Map.fetch!(offs, :x))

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
        k_off = SymDim.to_mojo_int(Map.fetch!(offs, :k))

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
        y_off = SymDim.to_mojo_int(Map.fetch!(offs, :y))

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

    col_off = SymDim.to_mojo_int(Map.fetch!(offs, :col))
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
        "#{ind}var _cth_#{st.id} = (#{SymDim.to_mojo_int(ci)}) // #{vec_w}",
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
        col_cnt = SymDim.to_mojo_int(SymDim.max_one(col_elems))
        n_e = SymDim.to_mojo_int(n)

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
            "        ctx[].enqueue_function[_dfm_gpu_conv_nhwc_im2col[#{dt}, #{vec_w}, #{aln}]](#{x_nhwc_buf}, _ccol_#{st.id}, Int32(0), Int32(#{n_e}), Int32(#{h_in_e}), Int32(#{w_in_e}), Int32(#{SymDim.to_mojo_int(ci)}), Int32(#{r}), Int32(#{s}), Int32(#{oh_e}), Int32(#{ow_e}), Int32(#{info.sh}), Int32(#{info.sw}), Int32(#{info.ph}), Int32(#{info.pw}), Int32(#{info.dh}), Int32(#{info.dw}), grid_dim=(_gdx_#{st.id}, _gdy_#{st.id}, _gdz_#{st.id}), block_dim=(_bdx_#{st.id}, _bdy_#{st.id}))",
            mm
          ]
      else
        col_elems = SymDim.mul(info.out_hw, k_dim)
        col_cnt = SymDim.to_mojo_int(SymDim.max_one(col_elems))
        y_slice_elems = SymDim.mul(info.out_hw, co)
        y_slice_cnt = SymDim.to_mojo_int(SymDim.max_one(y_slice_elems))
        y_slice_bytes = SymDim.to_mojo_int(SymDim.mul(y_slice_elems, bw))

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
            "        for _cn_#{st.id} in range(#{SymDim.to_mojo_int(n)}):",
            "            ctx[].enqueue_function[_dfm_gpu_conv_nhwc_im2col[#{dt}, #{vec_w}, #{aln}]](#{x_nhwc_buf}, _ccol_#{st.id}, Int32(_cn_#{st.id}), Int32(1), Int32(#{h_in_e}), Int32(#{w_in_e}), Int32(#{SymDim.to_mojo_int(ci)}), Int32(#{r}), Int32(#{s}), Int32(#{oh_e}), Int32(#{ow_e}), Int32(#{info.sh}), Int32(#{info.sw}), Int32(#{info.ph}), Int32(#{info.pw}), Int32(#{info.dh}), Int32(#{info.dw}), grid_dim=(_gdx_#{st.id}, _gdy_#{st.id}, _gdz_#{st.id}), block_dim=(_bdx_#{st.id}, _bdy_#{st.id}))",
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
            "        var _co_per_bg = #{SymDim.to_mojo_int(c_out)} // #{bg}",
            "        var _bg_idx = _co // _co_per_bg",
            "        var _n_in = _bg_idx * #{SymDim.to_mojo_int(n_out)} + _n_out",
            "        var _ci_base = 0"
          ]

        fg > 1 ->
          [
            "        var _co_per_fg = #{SymDim.to_mojo_int(c_out)} // #{fg}",
            "        var _fg_idx = _co // _co_per_fg",
            "        var _n_in = _n_out",
            "        var _ci_base = _fg_idx * #{SymDim.to_mojo_int(c_in_g)}"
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

    in_n_s = SymDim.to_mojo_int(Enum.at(in_strides, in_n_ax))
    in_c_s = SymDim.to_mojo_int(Enum.at(in_strides, in_c_ax))
    ker_o_s = SymDim.to_mojo_int(Enum.at(ker_strides, ker_o_ax))
    ker_i_s = SymDim.to_mojo_int(Enum.at(ker_strides, ker_i_ax))

    sp_loop_lines =
      Enum.flat_map(0..(spatial - 1)//1, fn d ->
        kc = Ops.coord_expr("_ks", d, ker_sp_dims, ker_sp_strides)
        kdil = Enum.at(st.kernel_dilation, d)
        idil = Enum.at(st.input_dilation, d)
        in_ax = Enum.at(in_sp_axes, d)
        ker_ax = Enum.at(ker_sp_axes, d)
        in_d = SymDim.to_mojo_int(Enum.at(in_dims, in_ax))
        in_s = SymDim.to_mojo_int(Enum.at(in_strides, in_ax))
        ker_s = SymDim.to_mojo_int(Enum.at(ker_strides, ker_ax))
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
         "    if _o < #{SymDim.to_mojo_int(st.size)}:",
         "        var _n_out = #{n_out_coord}",
         "        var _co = #{co_coord}"
       ] ++
         group_lines ++
         out_sp_decls ++
         [
           "        var _i_base = _n_in * #{in_n_s} + _ci_base * #{in_c_s}",
           "        var _k_base = _co * #{ker_o_s}",
           "        var _acc = #{zero}",
           "        for _ks in range(#{SymDim.to_mojo_int(ker_sp_size)}):",
           "            var _in_b = True",
           "            var _i_sp = 0",
           "            var _k_sp = 0"
         ] ++
         sp_loop_lines ++
         [
           "            if _in_b:",
           "                for _ci_g in range(#{SymDim.to_mojo_int(c_in_g)}):",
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

    grid = SymDim.to_mojo_int(SymDim.ceil_div(st.size, @block_1d))

    launch =
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=#{@block_1d})"
      |> guard_launch([st.size])

    {kernel, launch}
  end

  defp emit_gpu_triangular_solve(st) do
    kname = "_gpu_stage_#{st.id}"
    sc = Types.mojo_scalar(st.type)
    a_dims = Tuple.to_list(st.a_shape)
    b_dims = Tuple.to_list(st.b_shape)
    a_rank = length(a_dims)
    b_rank = length(b_dims)
    m = List.last(a_dims)
    batch_dims = Enum.take(a_dims, a_rank - 2)
    num_batches = Types.shape_size(List.to_tuple(batch_dims))
    b_is_2d? = b_rank == a_rank

    opt_left = st.left_side
    opt_lower = st.lower
    opt_trans_a = st.transform_a == :transpose

    transpose_a? = opt_left == opt_trans_a
    reverse_a? = opt_left == (opt_lower == opt_trans_a)
    transpose_b? = not opt_left and b_is_2d?
    reverse_b? = reverse_a?

    n_cols =
      cond do
        not b_is_2d? -> 1
        opt_left -> List.last(b_dims)
        true -> Enum.at(b_dims, b_rank - 2)
      end

    total_cols = SymDim.mul(num_batches, n_cols)
    m_s = SymDim.to_mojo_int(m)
    n_s = SymDim.to_mojo_int(n_cols)

    ri = fn var -> if reverse_a?, do: "(#{m_s} - 1 - #{var})", else: var end

    a_off = fn i_var, j_var ->
      if transpose_a?,
        do: "_a_base + #{ri.(j_var)} * #{m_s} + #{ri.(i_var)}",
        else: "_a_base + #{ri.(i_var)} * #{m_s} + #{ri.(j_var)}"
    end

    ri_b = fn var -> if reverse_b?, do: "(#{m_s} - 1 - #{var})", else: var end

    bx_off = fn i_var ->
      cond do
        not b_is_2d? -> "_b_base + #{ri_b.(i_var)}"
        transpose_b? -> "_b_base + _col * #{m_s} + #{ri_b.(i_var)}"
        true -> "_b_base + #{ri_b.(i_var)} * #{n_s} + _col"
      end
    end

    b_batch_stride =
      if b_is_2d?, do: SymDim.to_mojo_int(SymDim.mul(m, n_cols)), else: m_s

    b_load = Types.to_compute("b_b[unsafe_offset=#{bx_off.("_i")}]", st.type)
    a_ij = Types.to_compute("b_a[unsafe_offset=#{a_off.("_i", "_j")}]", st.type)
    x_j = Types.to_compute("b_out[unsafe_offset=#{bx_off.("_j")}]", st.type)
    a_ii = Types.to_compute("b_a[unsafe_offset=#{a_off.("_i", "_i")}]", st.type)
    x_i = Types.from_compute("_sum / #{a_ii}", st.type)

    body =
      """
          var _bc = Int(block_idx.x * block_dim.x + thread_idx.x)
          if _bc < #{SymDim.to_mojo_int(total_cols)}:
              var _batch = _bc // #{n_s}
              var _col = _bc % #{n_s}
              var _a_base = _batch * #{m_s} * #{m_s}
              var _b_base = _batch * #{b_batch_stride}
              for _i in range(#{m_s}):
                  var _sum = #{b_load}
                  for _j in range(_i):
                      _sum = _sum - #{a_ij} * #{x_j}
                  b_out[unsafe_offset=#{bx_off.("_i")}] = #{x_i}
      """
      |> String.trim_trailing()

    {params, call_args} =
      with_dim_params(
        [
          "    b_a: Pointer[#{sc}, MutAnyOrigin],",
          "    b_b: Pointer[#{sc}, MutAnyOrigin],",
          "    b_out: Pointer[#{sc}, MutAnyOrigin],"
        ],
        [dev_arg(st.a, st.type), dev_arg(st.b, st.type), dev_arg(st.out_node, st.type)],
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

    grid = SymDim.to_mojo_int(SymDim.ceil_div(total_cols, @block_1d))

    launch =
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=#{@block_1d})"
      |> guard_launch([total_cols])

    {kernel, launch}
  end

  ## Native GPU 1D FFT / IFFT (Shared-Memory Radix-2, Global Radix-2, Bluestein, Direct DFT)

  defp pow2?(n) when is_integer(n) and n > 0, do: Bitwise.band(n, n - 1) == 0
  defp pow2?(_), do: false

  defp int_log2(1), do: 0
  defp int_log2(n) when is_integer(n) and n > 1, do: 1 + int_log2(div(n, 2))

  defp static_pow2_smem_fft?(st) do
    is_integer(st.fft_length) and st.fft_length >= 2 and st.fft_length <= 1024 and
      pow2?(st.fft_length) and not SymDim.static_eq?(st.size, 0)
  end

  defp static_pow2_global_fft?(st) do
    is_integer(st.fft_length) and st.fft_length > 1024 and pow2?(st.fft_length) and
      not SymDim.static_eq?(st.size, 0)
  end

  defp gpu_bluestein_fft?(st) do
    is_integer(st.fft_length) and st.fft_length > 256 and not pow2?(st.fft_length) and
      not SymDim.static_eq?(st.size, 0)
  end

  defp fft_outer_size(st) do
    out_dims = Tuple.to_list(st.out_shape)
    rank = length(out_dims)
    other_axes = Enum.to_list(0..(rank - 1)//1) -- [st.axis]
    other_dims = Enum.map(other_axes, &Enum.at(out_dims, &1))
    Types.shape_size(List.to_tuple(other_dims))
  end

  defp fft_slice_indexing(st) do
    in_dims = Tuple.to_list(st.input_shape)
    out_dims = Tuple.to_list(st.out_shape)
    in_strides = Types.row_major_strides(st.input_shape)
    out_strides = Types.row_major_strides(st.out_shape)
    rank = length(in_dims)
    axis = st.axis

    other_axes = Enum.to_list(0..(rank - 1)//1) -- [axis]
    other_dims = Enum.map(other_axes, &Enum.at(out_dims, &1))
    other_strides = Types.row_major_strides(List.to_tuple(other_dims))
    outer_size = Types.shape_size(List.to_tuple(other_dims))

    in_base_terms =
      other_axes
      |> Enum.with_index()
      |> Enum.map(fn {ax, pos} ->
        c = Ops.coord_expr("_s", pos, other_dims, other_strides)
        s = Enum.at(in_strides, ax)
        if SymDim.static_eq?(s, 1), do: c, else: "(#{c}) * #{SymDim.to_mojo_int(s)}"
      end)

    out_base_terms =
      other_axes
      |> Enum.with_index()
      |> Enum.map(fn {ax, pos} ->
        c = Ops.coord_expr("_s", pos, other_dims, other_strides)
        s = Enum.at(out_strides, ax)
        if SymDim.static_eq?(s, 1), do: c, else: "(#{c}) * #{SymDim.to_mojo_int(s)}"
      end)

    %{
      in_axis_len: Enum.at(in_dims, axis),
      in_stride: Enum.at(in_strides, axis),
      out_stride: Enum.at(out_strides, axis),
      outer_size: outer_size,
      in_base_expr: if(in_base_terms == [], do: "0", else: Enum.join(in_base_terms, " + ")),
      out_base_expr: if(out_base_terms == [], do: "0", else: Enum.join(out_base_terms, " + "))
    }
  end

  defp emit_gpu_fft(st, scratch) do
    cond do
      st.fft_length == 1 ->
        emit_gpu_fft_len1(st)

      static_pow2_smem_fft?(st) ->
        emit_gpu_fft_smem_radix2(st)

      static_pow2_global_fft?(st) ->
        emit_gpu_fft_global_radix2(st)

      gpu_bluestein_fft?(st) ->
        emit_gpu_fft_bluestein(st, scratch)

      true ->
        emit_gpu_fft_direct_dft(st)
    end
  end

  defp emit_gpu_fft_len1(st) do
    kname = "_gpu_stage_#{st.id}"
    in_sc = Types.mojo_scalar(st.input_type)
    out_sc = Types.mojo_scalar(st.type)
    comp_type = Types.complex_component_type(st.type)
    fsc = Types.mojo_scalar(comp_type)
    eps_lit = Types.format_literal(st.eps, comp_type)
    zero_c = Types.format_literal(0, st.type)
    idx = fft_slice_indexing(st)
    in_val = Types.cast_expr("b_in[unsafe_offset=_in_base]", st.input_type, st.type)

    body =
      """
          var _s = Int(block_idx.x * block_dim.x + thread_idx.x)
          if _s < #{SymDim.to_mojo_int(idx.outer_size)}:
              var _in_base = #{idx.in_base_expr}
              var _out_base = #{idx.out_base_expr}
              var _v = #{in_val} if #{SymDim.to_mojo_int(idx.in_axis_len)} > 0 else #{zero_c}
              if abs(_v.re) <= #{eps_lit}:
                  _v.re = #{fsc}(0.0)
              if abs(_v.im) <= #{eps_lit}:
                  _v.im = #{fsc}(0.0)
              b_out[unsafe_offset=_out_base] = _v
      """
      |> String.trim_trailing()

    {params, call_args} =
      with_dim_params(
        [
          "    b_in: Pointer[#{in_sc}, MutAnyOrigin],",
          "    b_out: Pointer[#{out_sc}, MutAnyOrigin],"
        ],
        [dev_arg(st.input, st.input_type), dev_arg(st.out_node, st.type)],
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

    grid = SymDim.to_mojo_int(SymDim.ceil_div(idx.outer_size, @block_1d))

    launch =
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=#{@block_1d})"
      |> guard_launch([idx.outer_size])

    {kernel, launch}
  end

  defp emit_gpu_fft_smem_radix2(st) do
    kname = "_gpu_stage_#{st.id}"
    n = st.fft_length
    log_n = int_log2(n)
    tpb = min(256, n)
    half_n = div(n, 2)

    in_sc = Types.mojo_scalar(st.input_type)
    out_sc = Types.mojo_scalar(st.type)
    comp_type = Types.complex_component_type(st.type)
    fsc = Types.mojo_scalar(comp_type)
    eps_lit = Types.format_literal(st.eps, comp_type)
    zero_c = Types.format_literal(0, st.type)
    sign_val = if st.op == :ifft, do: 1.0, else: -1.0
    sign_lit = Types.format_literal(sign_val, comp_type)
    sign_two_pi = Types.format_literal(sign_val * 6.283185307179586476925286766559, comp_type)
    inv_n_lit = Types.format_literal(1.0 / n, comp_type)
    idx = fft_slice_indexing(st)

    in_stride_e = SymDim.to_mojo_int(idx.in_stride)
    out_stride_e = SymDim.to_mojo_int(idx.out_stride)
    in_len_e = SymDim.to_mojo_int(idx.in_axis_len)

    in_val =
      Types.cast_expr(
        "b_in[unsafe_offset=_in_base + _j * #{in_stride_e}]",
        st.input_type,
        st.type
      )

    inv_scale_line =
      if st.op == :ifft do
        "        _res = #{out_sc}(_res.re * #{inv_n_lit}, _res.im * #{inv_n_lit})"
      else
        nil
      end

    store_lines =
      [
        "    var _k = _tid",
        "    while _k < #{n}:",
        "        var _res = _smem[unsafe_offset=_k]",
        inv_scale_line,
        "        if abs(_res.re) <= #{eps_lit}:",
        "            _res.re = #{fsc}(0.0)",
        "        if abs(_res.im) <= #{eps_lit}:",
        "            _res.im = #{fsc}(0.0)",
        "        b_out[unsafe_offset=_out_base + _k * #{out_stride_e}] = _res",
        "        _k += #{tpb}"
      ]
      |> Enum.reject(&is_nil/1)
      |> Enum.join("\n")

    body =
      """
          var _s = Int(block_idx.x)
          var _tid = Int(thread_idx.x)
          var _in_base = #{idx.in_base_expr}
          var _out_base = #{idx.out_base_expr}
          var _smem = stack_allocation[#{n}, #{out_sc}, address_space=AddressSpace.shared]()
          var _j = _tid
          while _j < #{n}:
              var _rev = 0
              var _tmp = _j
              for _ in range(#{log_n}):
                  _rev = (_rev << 1) | (_tmp & 1)
                  _tmp >>= 1
              var _val = #{zero_c}
              if _j < #{in_len_e}:
                  _val = #{in_val}
              _smem[unsafe_offset=_rev] = _val
              _j += #{tpb}
          barrier()
          var _half = 1
          while _half < #{n}:
              var _step = _half << 1
              var _ang_step = #{sign_two_pi} / #{fsc}(_step)
              var _bf = _tid
              while _bf < #{half_n}:
                  var _blk = _bf // _half
                  var _kk = _bf % _half
                  var _w = #{out_sc}(#{fsc}(1.0), #{fsc}(0.0))
                  if _half == 2 and _kk == 1:
                      _w = #{out_sc}(#{fsc}(0.0), #{sign_lit})
                  elif _kk != 0:
                      var _a = _ang_step * #{fsc}(_kk)
                      _w = #{out_sc}(cos(_a), sin(_a))
                  var _i0 = _blk * _step + _kk
                  var _i1 = _i0 + _half
                  var _u = _smem[unsafe_offset=_i0]
                  var _v = _w * _smem[unsafe_offset=_i1]
                  _smem[unsafe_offset=_i0] = _u + _v
                  _smem[unsafe_offset=_i1] = _u - _v
                  _bf += #{tpb}
              barrier()
              _half = _step
      #{store_lines}
      """
      |> String.trim_trailing()

    {params, call_args} =
      with_dim_params(
        [
          "    b_in: Pointer[#{in_sc}, MutAnyOrigin],",
          "    b_out: Pointer[#{out_sc}, MutAnyOrigin],"
        ],
        [dev_arg(st.input, st.input_type), dev_arg(st.out_node, st.type)],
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
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{SymDim.to_mojo_int(idx.outer_size)}, block_dim=#{tpb})"
      |> guard_launch([idx.outer_size])

    {kernel, launch}
  end

  defp emit_gpu_fft_global_radix2(st) do
    n = st.fft_length
    log_n = int_log2(n)
    half_n = div(n, 2)
    k_rev = "_gpu_stage_#{st.id}_rev"
    k_bf = "_gpu_stage_#{st.id}_bf"
    k_fin = "_gpu_stage_#{st.id}_fin"

    in_sc = Types.mojo_scalar(st.input_type)
    out_sc = Types.mojo_scalar(st.type)
    comp_type = Types.complex_component_type(st.type)
    fsc = Types.mojo_scalar(comp_type)
    eps_lit = Types.format_literal(st.eps, comp_type)
    zero_c = Types.format_literal(0, st.type)
    sign_val = if st.op == :ifft, do: 1.0, else: -1.0
    sign_lit = Types.format_literal(sign_val, comp_type)
    sign_two_pi = Types.format_literal(sign_val * 6.283185307179586476925286766559, comp_type)
    inv_n_lit = Types.format_literal(1.0 / n, comp_type)
    idx = fft_slice_indexing(st)

    in_stride_e = SymDim.to_mojo_int(idx.in_stride)
    out_stride_e = SymDim.to_mojo_int(idx.out_stride)
    in_len_e = SymDim.to_mojo_int(idx.in_axis_len)
    total_e = SymDim.to_mojo_int(st.size)
    total_bf = SymDim.mul(idx.outer_size, half_n)
    total_bf_e = SymDim.to_mojo_int(total_bf)

    in_val =
      Types.cast_expr(
        "b_in[unsafe_offset=_in_base + _j * #{in_stride_e}]",
        st.input_type,
        st.type
      )

    rev_body =
      """
          var _t = Int(block_idx.x * block_dim.x + thread_idx.x)
          if _t < #{total_e}:
              var _s = _t // #{n}
              var _j = _t % #{n}
              var _in_base = #{idx.in_base_expr}
              var _out_base = #{idx.out_base_expr}
              var _rev = 0
              var _tmp = _j
              for _ in range(#{log_n}):
                  _rev = (_rev << 1) | (_tmp & 1)
                  _tmp >>= 1
              var _val = #{zero_c}
              if _j < #{in_len_e}:
                  _val = #{in_val}
              b_out[unsafe_offset=_out_base + _rev * #{out_stride_e}] = _val
      """
      |> String.trim_trailing()

    {rev_params, rev_args} =
      with_dim_params(
        [
          "    b_in: Pointer[#{in_sc}, MutAnyOrigin],",
          "    b_out: Pointer[#{out_sc}, MutAnyOrigin],"
        ],
        [dev_arg(st.input, st.input_type), dev_arg(st.out_node, st.type)],
        rev_body
      )

    bf_body =
      """
          var _t = Int(block_idx.x * block_dim.x + thread_idx.x)
          if _t < #{total_bf_e}:
              var _s = _t // #{half_n}
              var _bf = _t % #{half_n}
              var _out_base = #{idx.out_base_expr}
              var _half = Int(_half_i)
              var _step = _half << 1
              var _blk = _bf // _half
              var _kk = _bf % _half
              var _w = #{out_sc}(#{fsc}(1.0), #{fsc}(0.0))
              if _half == 2 and _kk == 1:
                  _w = #{out_sc}(#{fsc}(0.0), #{sign_lit})
              elif _kk != 0:
                  var _a = (#{sign_two_pi} / #{fsc}(_step)) * #{fsc}(_kk)
                  _w = #{out_sc}(cos(_a), sin(_a))
              var _i0 = _blk * _step + _kk
              var _i1 = _i0 + _half
              var _p0 = _out_base + _i0 * #{out_stride_e}
              var _p1 = _out_base + _i1 * #{out_stride_e}
              var _u = b_out[unsafe_offset=_p0]
              var _v = _w * b_out[unsafe_offset=_p1]
              b_out[unsafe_offset=_p0] = _u + _v
              b_out[unsafe_offset=_p1] = _u - _v
      """
      |> String.trim_trailing()

    {bf_params, bf_args} =
      with_dim_params(
        [
          "    b_out: Pointer[#{out_sc}, MutAnyOrigin],",
          "    _half_i: Int64,"
        ],
        [dev_arg(st.out_node, st.type), "Int64(_fh_#{st.id})"],
        bf_body
      )

    inv_scale_line =
      if st.op == :ifft do
        "        _res = #{out_sc}(_res.re * #{inv_n_lit}, _res.im * #{inv_n_lit})"
      else
        nil
      end

    fin_body =
      [
        "    var _t = Int(block_idx.x * block_dim.x + thread_idx.x)",
        "    if _t < #{total_e}:",
        "        var _res = b_out[unsafe_offset=_t]",
        inv_scale_line,
        "        if abs(_res.re) <= #{eps_lit}:",
        "            _res.re = #{fsc}(0.0)",
        "        if abs(_res.im) <= #{eps_lit}:",
        "            _res.im = #{fsc}(0.0)",
        "        b_out[unsafe_offset=_t] = _res"
      ]
      |> Enum.reject(&is_nil/1)
      |> Enum.join("\n")

    {fin_params, fin_args} =
      with_dim_params(
        ["    b_out: Pointer[#{out_sc}, MutAnyOrigin],"],
        [dev_arg(st.out_node, st.type)],
        fin_body
      )

    kernels =
      """
      def #{k_rev}(
      #{Enum.join(rev_params, "\n")}
      ):
      #{rev_body}

      def #{k_bf}(
      #{Enum.join(bf_params, "\n")}
      ):
      #{bf_body}

      def #{k_fin}(
      #{Enum.join(fin_params, "\n")}
      ):
      #{fin_body}
      """
      |> String.trim_trailing()

    grid_all = SymDim.to_mojo_int(SymDim.ceil_div(st.size, @block_1d))
    grid_bf = SymDim.to_mojo_int(SymDim.ceil_div(total_bf, @block_1d))

    launch =
      """
              ctx[].enqueue_function[#{k_rev}](#{Enum.join(rev_args, ", ")}, grid_dim=#{grid_all}, block_dim=#{@block_1d})
              var _fh_#{st.id} = 1
              while _fh_#{st.id} < #{n}:
                  ctx[].enqueue_function[#{k_bf}](#{Enum.join(bf_args, ", ")}, grid_dim=#{grid_bf}, block_dim=#{@block_1d})
                  _fh_#{st.id} <<= 1
              ctx[].enqueue_function[#{k_fin}](#{Enum.join(fin_args, ", ")}, grid_dim=#{grid_all}, block_dim=#{@block_1d})
      """
      |> String.trim_trailing()
      |> guard_launch([idx.outer_size])

    {kernels, launch}
  end

  defp emit_gpu_fft_bluestein(st, scratch) do
    {a_off, b_off, m} = Map.fetch!(scratch.fft_offsets, st.id)
    n = st.fft_length
    log_m = int_log2(m)
    half_m = div(m, 2)

    k_b_init = "_gpu_stage_#{st.id}_binit"
    k_a_init = "_gpu_stage_#{st.id}_ainit"
    k_bf = "_gpu_stage_#{st.id}_bf"
    k_mul = "_gpu_stage_#{st.id}_mul"
    k_swap = "_gpu_stage_#{st.id}_swap"
    k_fin = "_gpu_stage_#{st.id}_fin"

    in_sc = Types.mojo_scalar(st.input_type)
    out_sc = Types.mojo_scalar(st.type)
    buf_dt = Types.buffer_dtype(st.type)
    buf_sc = Types.buffer_scalar(st.type)
    comp_type = Types.complex_component_type(st.type)
    fsc = Types.mojo_scalar(comp_type)
    eps_lit = Types.format_literal(st.eps, comp_type)
    zero_c = Types.format_literal(0, st.type)
    sign_val = if st.op == :ifft, do: 1.0, else: -1.0
    sign_pi = Types.format_literal(sign_val * 3.1415926535897932384626433832795, comp_type)
    two_pi = Types.format_literal(6.283185307179586476925286766559, comp_type)
    scale_val = if st.op == :ifft, do: 1.0 / (m * n), else: 1.0 / m
    scale_lit = Types.format_literal(scale_val, comp_type)
    idx = fft_slice_indexing(st)

    in_stride_e = SymDim.to_mojo_int(idx.in_stride)
    out_stride_e = SymDim.to_mojo_int(idx.out_stride)
    in_len_e = SymDim.to_mojo_int(idx.in_axis_len)
    outer_e = SymDim.to_mojo_int(idx.outer_size)
    a_elems = SymDim.mul(idx.outer_size, m)
    a_elems_e = SymDim.to_mojo_int(a_elems)
    a_buf_cnt = SymDim.to_mojo_int(Types.buffer_elem_count(SymDim.max_one(a_elems), st.type))
    b_buf_cnt = SymDim.to_mojo_int(Types.buffer_elem_count(m, st.type))
    total_bf_a = SymDim.mul(idx.outer_size, half_m)

    in_val =
      Types.cast_expr(
        "b_in[unsafe_offset=_in_base + _j * #{in_stride_e}]",
        st.input_type,
        st.type
      )

    b_init_body =
      """
          var _j = Int(block_idx.x * block_dim.x + thread_idx.x)
          if _j < #{m}:
              var _rev = 0
              var _tmp = _j
              for _ in range(#{log_m}):
                  _rev = (_rev << 1) | (_tmp & 1)
                  _tmp >>= 1
              var _val = #{zero_c}
              var _d = _j if _j < #{n} else (#{m} - _j)
              if _d < #{n}:
                  var _d2 = (_d * _d) % #{2 * n}
                  var _ang = (#{sign_pi} * #{fsc}(_d2)) / #{fsc}(#{n})
                  _val = #{out_sc}(cos(_ang), -sin(_ang))
              b_b[unsafe_offset=_rev] = _val
      """
      |> String.trim_trailing()

    a_init_body =
      """
          var _t = Int(block_idx.x * block_dim.x + thread_idx.x)
          if _t < #{a_elems_e}:
              var _s = _t // #{m}
              var _j = _t % #{m}
              var _rev = 0
              var _tmp = _j
              for _ in range(#{log_m}):
                  _rev = (_rev << 1) | (_tmp & 1)
                  _tmp >>= 1
              var _val = #{zero_c}
              if _j < #{n} and _j < #{in_len_e}:
                  var _in_base = #{idx.in_base_expr}
                  var _j2 = (_j * _j) % #{2 * n}
                  var _ang = (#{sign_pi} * #{fsc}(_j2)) / #{fsc}(#{n})
                  var _w = #{out_sc}(cos(_ang), sin(_ang))
                  _val = #{in_val} * _w
              b_a[unsafe_offset=_s * #{m} + _rev] = _val
      """
      |> String.trim_trailing()

    {a_init_params, a_init_args} =
      with_dim_params(
        [
          "    b_in: Pointer[#{in_sc}, MutAnyOrigin],",
          "    b_a: Pointer[#{out_sc}, MutAnyOrigin],"
        ],
        [dev_arg(st.input, st.input_type), "_pa_#{st.id}"],
        a_init_body
      )

    bf_body =
      """
          var _t = Int(block_idx.x * block_dim.x + thread_idx.x)
          var _total_bf = Int(_slices_i) * #{half_m}
          if _t < _total_bf:
              var _s = _t // #{half_m}
              var _bf = _t % #{half_m}
              var _half = Int(_half_i)
              var _step = _half << 1
              var _blk = _bf // _half
              var _kk = _bf % _half
              var _sign = #{fsc}(_sign_i)
              var _w = #{out_sc}(#{fsc}(1.0), #{fsc}(0.0))
              if _half == 2 and _kk == 1:
                  _w = #{out_sc}(#{fsc}(0.0), _sign)
              elif _kk != 0:
                  var _a = ((_sign * #{two_pi}) / #{fsc}(_step)) * #{fsc}(_kk)
                  _w = #{out_sc}(cos(_a), sin(_a))
              var _base = _s * #{m}
              var _i0 = _base + _blk * _step + _kk
              var _i1 = _i0 + _half
              var _u = buf[unsafe_offset=_i0]
              var _v = _w * buf[unsafe_offset=_i1]
              buf[unsafe_offset=_i0] = _u + _v
              buf[unsafe_offset=_i1] = _u - _v
      """
      |> String.trim_trailing()

    mul_body =
      """
          var _t = Int(block_idx.x * block_dim.x + thread_idx.x)
          if _t < #{a_elems_e}:
              var _k = _t % #{m}
              b_a[unsafe_offset=_t] = b_a[unsafe_offset=_t] * b_b[unsafe_offset=_k]
      """
      |> String.trim_trailing()

    {mul_params, mul_args} =
      with_dim_params(
        [
          "    b_a: Pointer[#{out_sc}, MutAnyOrigin],",
          "    b_b: Pointer[#{out_sc}, MutAnyOrigin],"
        ],
        ["_pa_#{st.id}", "_pb_#{st.id}"],
        mul_body
      )

    swap_body =
      """
          var _t = Int(block_idx.x * block_dim.x + thread_idx.x)
          if _t < #{a_elems_e}:
              var _s = _t // #{m}
              var _j = _t % #{m}
              var _rev = 0
              var _tmp = _j
              for _ in range(#{log_m}):
                  _rev = (_rev << 1) | (_tmp & 1)
                  _tmp >>= 1
              if _j < _rev:
                  var _p0 = _s * #{m} + _j
                  var _p1 = _s * #{m} + _rev
                  var _tmp_v = b_a[unsafe_offset=_p0]
                  b_a[unsafe_offset=_p0] = b_a[unsafe_offset=_p1]
                  b_a[unsafe_offset=_p1] = _tmp_v
      """
      |> String.trim_trailing()

    {swap_params, swap_args} =
      with_dim_params(
        ["    b_a: Pointer[#{out_sc}, MutAnyOrigin],"],
        ["_pa_#{st.id}"],
        swap_body
      )

    fin_body =
      """
          var _t = Int(block_idx.x * block_dim.x + thread_idx.x)
          if _t < #{SymDim.to_mojo_int(st.size)}:
              var _s = _t // #{n}
              var _k = _t % #{n}
              var _out_base = #{idx.out_base_expr}
              var _k2 = (_k * _k) % #{2 * n}
              var _ang = (#{sign_pi} * #{fsc}(_k2)) / #{fsc}(#{n})
              var _w = #{out_sc}(cos(_ang), sin(_ang))
              var _c = b_a[unsafe_offset=_s * #{m} + _k] * _w
              var _res = #{out_sc}(_c.re * #{scale_lit}, _c.im * #{scale_lit})
              if abs(_res.re) <= #{eps_lit}:
                  _res.re = #{fsc}(0.0)
              if abs(_res.im) <= #{eps_lit}:
                  _res.im = #{fsc}(0.0)
              b_out[unsafe_offset=_out_base + _k * #{out_stride_e}] = _res
      """
      |> String.trim_trailing()

    {fin_params, fin_args} =
      with_dim_params(
        [
          "    b_a: Pointer[#{out_sc}, MutAnyOrigin],",
          "    b_out: Pointer[#{out_sc}, MutAnyOrigin],"
        ],
        ["_pa_#{st.id}", dev_arg(st.out_node, st.type)],
        fin_body
      )

    kernels =
      """
      def #{k_b_init}(
          b_b: Pointer[#{out_sc}, MutAnyOrigin],
      ):
      #{b_init_body}

      def #{k_a_init}(
      #{Enum.join(a_init_params, "\n")}
      ):
      #{a_init_body}

      def #{k_bf}(
          buf: Pointer[#{out_sc}, MutAnyOrigin],
          _slices_i: Int64,
          _half_i: Int64,
          _sign_i: Int64,
      ):
      #{bf_body}

      def #{k_mul}(
      #{Enum.join(mul_params, "\n")}
      ):
      #{mul_body}

      def #{k_swap}(
      #{Enum.join(swap_params, "\n")}
      ):
      #{swap_body}

      def #{k_fin}(
      #{Enum.join(fin_params, "\n")}
      ):
      #{fin_body}
      """
      |> String.trim_trailing()

    grid_b = SymDim.to_mojo_int(SymDim.ceil_div(m, @block_1d))
    grid_b_bf = SymDim.to_mojo_int(SymDim.ceil_div(half_m, @block_1d))
    grid_a = SymDim.to_mojo_int(SymDim.ceil_div(a_elems, @block_1d))
    grid_a_bf = SymDim.to_mojo_int(SymDim.ceil_div(total_bf_a, @block_1d))
    grid_fin = SymDim.to_mojo_int(SymDim.ceil_div(st.size, @block_1d))

    launch =
      """
              var _ffta_#{st.id} = DeviceBuffer[#{buf_dt}](ctx[], _sptr.unsafe_offset(#{SymDim.to_mojo_int(a_off)}).unsafe_bitcast[#{buf_sc}](), #{a_buf_cnt}, owning=False)
              var _fftb_#{st.id} = DeviceBuffer[#{buf_dt}](ctx[], _sptr.unsafe_offset(#{SymDim.to_mojo_int(b_off)}).unsafe_bitcast[#{buf_sc}](), #{b_buf_cnt}, owning=False)
              var _pa_#{st.id} = Pointer[#{out_sc}, MutAnyOrigin](unsafe_from_address=Int(_ffta_#{st.id}.unsafe_ptr()))
              var _pb_#{st.id} = Pointer[#{out_sc}, MutAnyOrigin](unsafe_from_address=Int(_fftb_#{st.id}.unsafe_ptr()))
              ctx[].enqueue_function[#{k_b_init}](_pb_#{st.id}, grid_dim=#{grid_b}, block_dim=#{@block_1d})
              var _hb_#{st.id} = 1
              while _hb_#{st.id} < #{m}:
                  ctx[].enqueue_function[#{k_bf}](_pb_#{st.id}, Int64(1), Int64(_hb_#{st.id}), Int64(-1), grid_dim=#{grid_b_bf}, block_dim=#{@block_1d})
                  _hb_#{st.id} <<= 1
              ctx[].enqueue_function[#{k_a_init}](#{Enum.join(a_init_args, ", ")}, grid_dim=#{grid_a}, block_dim=#{@block_1d})
              var _ha_#{st.id} = 1
              while _ha_#{st.id} < #{m}:
                  ctx[].enqueue_function[#{k_bf}](_pa_#{st.id}, Int64(#{outer_e}), Int64(_ha_#{st.id}), Int64(-1), grid_dim=#{grid_a_bf}, block_dim=#{@block_1d})
                  _ha_#{st.id} <<= 1
              ctx[].enqueue_function[#{k_mul}](#{Enum.join(mul_args, ", ")}, grid_dim=#{grid_a}, block_dim=#{@block_1d})
              ctx[].enqueue_function[#{k_swap}](#{Enum.join(swap_args, ", ")}, grid_dim=#{grid_a}, block_dim=#{@block_1d})
              var _hi_#{st.id} = 1
              while _hi_#{st.id} < #{m}:
                  ctx[].enqueue_function[#{k_bf}](_pa_#{st.id}, Int64(#{outer_e}), Int64(_hi_#{st.id}), Int64(1), grid_dim=#{grid_a_bf}, block_dim=#{@block_1d})
                  _hi_#{st.id} <<= 1
              ctx[].enqueue_function[#{k_fin}](#{Enum.join(fin_args, ", ")}, grid_dim=#{grid_fin}, block_dim=#{@block_1d})
      """
      |> String.trim_trailing()
      |> guard_launch([idx.outer_size])

    {kernels, launch}
  end

  defp emit_gpu_fft_direct_dft(st) do
    kname = "_gpu_stage_#{st.id}"
    in_sc = Types.mojo_scalar(st.input_type)
    out_sc = Types.mojo_scalar(st.type)
    comp_type = Types.complex_component_type(st.type)
    fsc = Types.mojo_scalar(comp_type)
    eps_lit = Types.format_literal(st.eps, comp_type)
    zero_c = Types.format_literal(0, st.type)
    sign_val = if st.op == :ifft, do: 1.0, else: -1.0
    sign_two_pi = Types.format_literal(sign_val * 6.283185307179586476925286766559, comp_type)
    idx = fft_slice_indexing(st)

    n_e = SymDim.to_mojo_int(st.fft_length)
    in_len_e = SymDim.to_mojo_int(idx.in_axis_len)
    in_stride_e = SymDim.to_mojo_int(idx.in_stride)
    out_stride_e = SymDim.to_mojo_int(idx.out_stride)

    in_val =
      Types.cast_expr(
        "b_in[unsafe_offset=_in_base + _j * #{in_stride_e}]",
        st.input_type,
        st.type
      )

    inv_scale_line =
      if st.op == :ifft do
        "        var _inv_n = #{fsc}(1.0) / #{fsc}(_n)\n        _acc = #{out_sc}(_acc.re * _inv_n, _acc.im * _inv_n)"
      else
        nil
      end

    body =
      [
        "    var _t = Int(block_idx.x * block_dim.x + thread_idx.x)",
        "    if _t < #{SymDim.to_mojo_int(st.size)}:",
        "        var _n = #{n_e}",
        "        var _s = _t // _n",
        "        var _k = _t % _n",
        "        var _in_base = #{idx.in_base_expr}",
        "        var _out_base = #{idx.out_base_expr}",
        "        var _copy_len = min(_n, #{in_len_e})",
        "        var _ang_base = #{sign_two_pi} / #{fsc}(_n)",
        "        var _acc = #{zero_c}",
        "        for _j in range(_copy_len):",
        "            var _xv = #{in_val}",
        "            var _jk = (_j * _k) % _n",
        "            if _jk == 0:",
        "                _acc = _acc + _xv",
        "            else:",
        "                var _a = _ang_base * #{fsc}(_jk)",
        "                _acc = _acc + _xv * #{out_sc}(cos(_a), sin(_a))",
        inv_scale_line,
        "        if abs(_acc.re) <= #{eps_lit}:",
        "            _acc.re = #{fsc}(0.0)",
        "        if abs(_acc.im) <= #{eps_lit}:",
        "            _acc.im = #{fsc}(0.0)",
        "        b_out[unsafe_offset=_out_base + _k * #{out_stride_e}] = _acc"
      ]
      |> Enum.reject(&is_nil/1)
      |> Enum.join("\n")

    {params, call_args} =
      with_dim_params(
        [
          "    b_in: Pointer[#{in_sc}, MutAnyOrigin],",
          "    b_out: Pointer[#{out_sc}, MutAnyOrigin],"
        ],
        [dev_arg(st.input, st.input_type), dev_arg(st.out_node, st.type)],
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

    grid = SymDim.to_mojo_int(SymDim.ceil_div(st.size, @block_1d))

    launch =
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=#{@block_1d})"
      |> guard_launch([st.size])

    {kernel, launch}
  end

  ## Native GPU LinAlg Kernels (Block-Parallel Cyclic Jacobi Eigh & One-Sided Jacobi SVD)

  defp gpu_linalg_compute_type({:c, 64}), do: {:c, 64}
  defp gpu_linalg_compute_type({:c, 128}), do: {:c, 128}
  defp gpu_linalg_compute_type({:f, 64}), do: {:f, 64}
  defp gpu_linalg_compute_type(_), do: {:f, 32}

  defp gpu_svd_work_counts(st) do
    dims = Tuple.to_list(st.input_shape)
    rank = length(dims)
    m = Enum.at(dims, rank - 2)
    n = Enum.at(dims, rank - 1)
    num_batches = Types.shape_size(List.to_tuple(Enum.take(dims, rank - 2)))

    {u_per, v_per, s_per} =
      if is_integer(m) and is_integer(n) do
        rows = max(m, n)
        cols = min(m, n)
        uc = if st.full_matrices?, do: rows, else: cols
        {rows * uc, cols * cols, cols}
      else
        u_p =
          if st.full_matrices?,
            do: SymDim.add(SymDim.mul(m, m), SymDim.mul(n, n)),
            else: SymDim.mul(m, n)

        {u_p, SymDim.mul(m, n), SymDim.add(m, n)}
      end

    {SymDim.mul(num_batches, u_per), SymDim.mul(num_batches, v_per),
     SymDim.mul(num_batches, s_per), SymDim.mul(num_batches, SymDim.mul(m, n))}
  end

  defp gpu_det_small?(st) do
    n = List.last(Tuple.to_list(st.input_shape))
    is_integer(n) and n <= 2
  end

  defp gpu_qr_work_counts(st) do
    dims = Tuple.to_list(st.input_shape)
    rank = length(dims)
    m = Enum.at(dims, rank - 2)
    n = Enum.at(dims, rank - 1)
    num_batches = Types.shape_size(List.to_tuple(Enum.take(dims, rank - 2)))
    q_cols = List.last(Tuple.to_list(st.q_shape))
    k_min = if is_integer(m) and is_integer(n), do: min(m, n), else: SymDim.add(m, n)

    {
      SymDim.mul(num_batches, SymDim.mul(m, n)),
      SymDim.mul(num_batches, SymDim.mul(m, q_cols)),
      SymDim.mul(num_batches, k_min)
    }
  end

  defp emit_gpu_eigh(st, scratch) do
    {a_off, v_off, w_off} = Map.fetch!(scratch.linalg_offsets, st.id)
    kname = "_gpu_stage_#{st.id}"
    dims = Tuple.to_list(st.input_shape)
    rank = length(dims)
    n = List.last(dims)
    num_batches = Types.shape_size(List.to_tuple(Enum.take(dims, rank - 2)))

    n_e = SymDim.to_mojo_int(n)
    batches_e = SymDim.to_mojo_int(num_batches)
    tpb = if is_integer(n), do: max(32, min(256, next_pow2(n))), else: 128
    max_sweeps = min(max(st.max_iter, 1), 64)

    complex? = Types.complex_type?(st.evecs_type)
    work_type = gpu_linalg_compute_type(st.evecs_type)
    comp_type = if complex?, do: Types.complex_component_type(work_type), else: work_type

    in_sc = Types.mojo_scalar(st.input_type)
    w_sc = Types.mojo_scalar(st.evals_type)
    v_sc = Types.mojo_scalar(st.evecs_type)
    work_sc = Types.mojo_scalar(work_type)
    fsc = Types.mojo_scalar(comp_type)
    work_dt = Types.buffer_dtype(work_type)
    work_bsc = Types.buffer_scalar(work_type)
    comp_dt = Types.mojo_dtype(comp_type)
    work_zero = Types.format_literal(0, work_type)
    work_one = Types.format_literal(1, work_type)
    tiny_lit = if comp_type == {:f, 64}, do: "Float64(1.0e-15)", else: "Float32(1.0e-7)"

    in_cast = Types.cast_expr("b_in[unsafe_offset=_m_base + _idx]", st.input_type, work_type)
    w_cast = Types.cast_expr("s_w[unsafe_offset=_w_base + _i]", comp_type, st.evals_type)
    v_cast = Types.cast_expr("s_v[unsafe_offset=_m_base + _idx]", work_type, st.evecs_type)

    jacobi_inner =
      if complex? do
        """
                        if _tid == 0:
                            var _apq0 = s_a[unsafe_offset=_m_base + _p * _n + _q]
                            var _r0 = _apq0.norm()
                            var _app0 = s_a[unsafe_offset=_m_base + _p * _n + _p].re
                            var _aqq0 = s_a[unsafe_offset=_m_base + _q * _n + _q].re
                            var _scale0 = abs(_app0) + abs(_aqq0)
                            _sflag[unsafe_offset=0] = Int32(0) if _r0 <= #{tiny_lit} * (_scale0 if _scale0 > #{fsc}(1.0) else #{fsc}(1.0)) else Int32(1)
                        barrier()
                        var _do_rot = _sflag[unsafe_offset=0]
                        barrier()
                        if _do_rot == Int32(0):
                            continue
                        var _apq = s_a[unsafe_offset=_m_base + _p * _n + _q]
                        var _r = _apq.norm()
                        var _app = s_a[unsafe_offset=_m_base + _p * _n + _p].re
                        var _aqq = s_a[unsafe_offset=_m_base + _q * _n + _q].re
                        _changed = True
                        var _u_re = _apq.re / _r
                        var _u_im = _apq.im / _r
                        var _tau = (_aqq - _app) / (#{fsc}(2.0) * _r)
                        var _t = (
                            #{fsc}(1.0) / (_tau + sqrt(#{fsc}(1.0) + _tau * _tau))
                            if _tau >= #{fsc}(0.0)
                            else #{fsc}(-1.0) / (-_tau + sqrt(#{fsc}(1.0) + _tau * _tau))
                        )
                        var _c = #{fsc}(1.0) / sqrt(#{fsc}(1.0) + _t * _t)
                        var _s = _t * _c
                        var _cc = #{work_sc}(_c, #{fsc}(0.0))
                        var _su = #{work_sc}(_s * _u_re, _s * _u_im)
                        var _suc = #{work_sc}(_s * _u_re, -_s * _u_im)
                        var _k = _tid
                        while _k < _n:
                            if _k != _p and _k != _q:
                                var _akp = s_a[unsafe_offset=_m_base + _k * _n + _p]
                                var _akq = s_a[unsafe_offset=_m_base + _k * _n + _q]
                                var _nkp = _cc * _akp - _suc * _akq
                                var _nkq = _su * _akp + _cc * _akq
                                s_a[unsafe_offset=_m_base + _k * _n + _p] = _nkp
                                s_a[unsafe_offset=_m_base + _p * _n + _k] = _nkp.conj()
                                s_a[unsafe_offset=_m_base + _k * _n + _q] = _nkq
                                s_a[unsafe_offset=_m_base + _q * _n + _k] = _nkq.conj()
                            var _vkp = s_v[unsafe_offset=_m_base + _k * _n + _p]
                            var _vkq = s_v[unsafe_offset=_m_base + _k * _n + _q]
                            s_v[unsafe_offset=_m_base + _k * _n + _p] = _cc * _vkp - _suc * _vkq
                            s_v[unsafe_offset=_m_base + _k * _n + _q] = _su * _vkp + _cc * _vkq
                            _k += #{tpb}
                        _dfm_gpu_device_barrier()
                        if _tid == 0:
                            s_a[unsafe_offset=_m_base + _p * _n + _p] = #{work_sc}(_app - _t * _r, #{fsc}(0.0))
                            s_a[unsafe_offset=_m_base + _q * _n + _q] = #{work_sc}(_aqq + _t * _r, #{fsc}(0.0))
                            s_a[unsafe_offset=_m_base + _p * _n + _q] = #{work_zero}
                            s_a[unsafe_offset=_m_base + _q * _n + _p] = #{work_zero}
                        _dfm_gpu_device_barrier()
        """
        |> String.trim_trailing()
      else
        """
                        if _tid == 0:
                            var _apq0 = s_a[unsafe_offset=_m_base + _p * _n + _q]
                            var _abs_apq0 = abs(_apq0)
                            var _app0 = s_a[unsafe_offset=_m_base + _p * _n + _p]
                            var _aqq0 = s_a[unsafe_offset=_m_base + _q * _n + _q]
                            var _scale0 = abs(_app0) + abs(_aqq0)
                            _sflag[unsafe_offset=0] = Int32(0) if _abs_apq0 <= #{tiny_lit} * (_scale0 if _scale0 > #{fsc}(1.0) else #{fsc}(1.0)) else Int32(1)
                        barrier()
                        var _do_rot = _sflag[unsafe_offset=0]
                        barrier()
                        if _do_rot == Int32(0):
                            continue
                        var _apq = s_a[unsafe_offset=_m_base + _p * _n + _q]
                        var _app = s_a[unsafe_offset=_m_base + _p * _n + _p]
                        var _aqq = s_a[unsafe_offset=_m_base + _q * _n + _q]
                        _changed = True
                        var _tau = (_aqq - _app) / (#{fsc}(2.0) * _apq)
                        var _t = (
                            #{fsc}(1.0) / (_tau + sqrt(#{fsc}(1.0) + _tau * _tau))
                            if _tau >= #{fsc}(0.0)
                            else #{fsc}(-1.0) / (-_tau + sqrt(#{fsc}(1.0) + _tau * _tau))
                        )
                        var _c = #{fsc}(1.0) / sqrt(#{fsc}(1.0) + _t * _t)
                        var _s = _t * _c
                        var _k = _tid
                        while _k < _n:
                            if _k != _p and _k != _q:
                                var _akp = s_a[unsafe_offset=_m_base + _k * _n + _p]
                                var _akq = s_a[unsafe_offset=_m_base + _k * _n + _q]
                                var _nkp = _c * _akp - _s * _akq
                                var _nkq = _s * _akp + _c * _akq
                                s_a[unsafe_offset=_m_base + _k * _n + _p] = _nkp
                                s_a[unsafe_offset=_m_base + _p * _n + _k] = _nkp
                                s_a[unsafe_offset=_m_base + _k * _n + _q] = _nkq
                                s_a[unsafe_offset=_m_base + _q * _n + _k] = _nkq
                            var _vkp = s_v[unsafe_offset=_m_base + _k * _n + _p]
                            var _vkq = s_v[unsafe_offset=_m_base + _k * _n + _q]
                            s_v[unsafe_offset=_m_base + _k * _n + _p] = _c * _vkp - _s * _vkq
                            s_v[unsafe_offset=_m_base + _k * _n + _q] = _s * _vkp + _c * _vkq
                            _k += #{tpb}
                        _dfm_gpu_device_barrier()
                        if _tid == 0:
                            s_a[unsafe_offset=_m_base + _p * _n + _p] = _app - _t * _apq
                            s_a[unsafe_offset=_m_base + _q * _n + _q] = _aqq + _t * _apq
                            s_a[unsafe_offset=_m_base + _p * _n + _q] = #{fsc}(0.0)
                            s_a[unsafe_offset=_m_base + _q * _n + _p] = #{fsc}(0.0)
                        _dfm_gpu_device_barrier()
        """
        |> String.trim_trailing()
      end

    diag_read =
      if complex?,
        do: "s_a[unsafe_offset=_m_base + _i * _n + _i].re",
        else: "s_a[unsafe_offset=_m_base + _i * _n + _i]"

    body =
      """
          var _b = Int(block_idx.x)
          var _tid = Int(thread_idx.x)
          var _n = #{n_e}
          var _nn = _n * _n
          var _m_base = _b * _nn
          var _w_base = _b * _n
          var _sflag = stack_allocation[1, Int32, address_space=AddressSpace.shared]()
          var _idx = _tid
          while _idx < _nn:
              s_a[unsafe_offset=_m_base + _idx] = #{in_cast}
              var _r = _idx // _n
              var _c = _idx % _n
              s_v[unsafe_offset=_m_base + _idx] = #{work_one} if _r == _c else #{work_zero}
              _idx += #{tpb}
          _dfm_gpu_device_barrier()
          for _sweep in range(#{max_sweeps}):
              var _changed = False
              for _p in range(_n):
                  for _q in range(_p + 1, _n):
      #{jacobi_inner}
              if not _changed:
                  break
          var _i = _tid
          while _i < _n:
              s_w[unsafe_offset=_w_base + _i] = #{diag_read}
              _i += #{tpb}
          _dfm_gpu_device_barrier()
          for _ii in range(_n):
              var _best = _ii
              var _best_val = s_w[unsafe_offset=_w_base + _ii]
              var _best_abs = abs(_best_val)
              for _jj in range(_ii + 1, _n):
                  var _cv = s_w[unsafe_offset=_w_base + _jj]
                  var _ca = abs(_cv)
                  if _ca > _best_abs or (_ca == _best_abs and _cv > _best_val):
                      _best = _jj
                      _best_abs = _ca
                      _best_val = _cv
              _dfm_gpu_device_barrier()
              if _best != _ii:
                  if _tid == 0:
                      var _tw = s_w[unsafe_offset=_w_base + _ii]
                      s_w[unsafe_offset=_w_base + _ii] = s_w[unsafe_offset=_w_base + _best]
                      s_w[unsafe_offset=_w_base + _best] = _tw
                  var _k = _tid
                  while _k < _n:
                      var _tv = s_v[unsafe_offset=_m_base + _k * _n + _ii]
                      s_v[unsafe_offset=_m_base + _k * _n + _ii] = s_v[unsafe_offset=_m_base + _k * _n + _best]
                      s_v[unsafe_offset=_m_base + _k * _n + _best] = _tv
                      _k += #{tpb}
                  _dfm_gpu_device_barrier()
          _i = _tid
          while _i < _n:
              b_w[unsafe_offset=_w_base + _i] = #{w_cast}
              _i += #{tpb}
          _idx = _tid
          while _idx < _nn:
              b_v[unsafe_offset=_m_base + _idx] = #{v_cast}
              _idx += #{tpb}
      """
      |> String.trim_trailing()

    {params, call_args} =
      with_dim_params(
        [
          "    b_in: Pointer[#{in_sc}, MutAnyOrigin],",
          "    b_w: Pointer[#{w_sc}, MutAnyOrigin],",
          "    b_v: Pointer[#{v_sc}, MutAnyOrigin],",
          "    s_a: Pointer[#{work_sc}, MutAnyOrigin],",
          "    s_v: Pointer[#{work_sc}, MutAnyOrigin],",
          "    s_w: Pointer[#{fsc}, MutAnyOrigin],"
        ],
        [
          dev_arg(st.input, st.input_type),
          dev_arg(st.evals_node, st.evals_type),
          dev_arg(st.evecs_node, st.evecs_type),
          "_pa_#{st.id}",
          "_pv_#{st.id}",
          "_dw_#{st.id}"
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

    nn = SymDim.mul(num_batches, SymDim.mul(n, n))
    wn = SymDim.mul(num_batches, n)
    mat_cnt = SymDim.to_mojo_int(Types.buffer_elem_count(SymDim.max_one(nn), work_type))
    w_cnt = SymDim.to_mojo_int(SymDim.max_one(wn))

    ptr_a =
      if complex?,
        do:
          "Pointer[#{work_sc}, MutAnyOrigin](unsafe_from_address=Int(_da_#{st.id}.unsafe_ptr()))",
        else: "_da_#{st.id}"

    ptr_v =
      if complex?,
        do:
          "Pointer[#{work_sc}, MutAnyOrigin](unsafe_from_address=Int(_dv_#{st.id}.unsafe_ptr()))",
        else: "_dv_#{st.id}"

    launch =
      """
              var _da_#{st.id} = DeviceBuffer[#{work_dt}](ctx[], _sptr.unsafe_offset(#{SymDim.to_mojo_int(a_off)}).unsafe_bitcast[#{work_bsc}](), #{mat_cnt}, owning=False)
              var _dv_#{st.id} = DeviceBuffer[#{work_dt}](ctx[], _sptr.unsafe_offset(#{SymDim.to_mojo_int(v_off)}).unsafe_bitcast[#{work_bsc}](), #{mat_cnt}, owning=False)
              var _dw_#{st.id} = DeviceBuffer[#{comp_dt}](ctx[], _sptr.unsafe_offset(#{SymDim.to_mojo_int(w_off)}).unsafe_bitcast[#{fsc}](), #{w_cnt}, owning=False)
              var _pa_#{st.id} = #{ptr_a}
              var _pv_#{st.id} = #{ptr_v}
              ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{batches_e}, block_dim=#{tpb})
      """
      |> String.trim_trailing()
      |> guard_launch([num_batches, n])

    {kernel, launch}
  end

  defp emit_gpu_svd(st, scratch) do
    {u_off, v_off, s_off, hw_off, ht_off} = Map.fetch!(scratch.linalg_offsets, st.id)
    kname = "_gpu_stage_#{st.id}"
    dims = Tuple.to_list(st.input_shape)
    rank = length(dims)
    m = Enum.at(dims, rank - 2)
    n = Enum.at(dims, rank - 1)
    num_batches = Types.shape_size(List.to_tuple(Enum.take(dims, rank - 2)))

    m_e = SymDim.to_mojo_int(m)
    n_e = SymDim.to_mojo_int(n)
    batches_e = SymDim.to_mojo_int(num_batches)
    max_sweeps = min(max(st.max_iter, 1), 64)
    full_str = if st.full_matrices?, do: "True", else: "False"

    tpb =
      if is_integer(m) and is_integer(n) do
        max(32, min(256, next_pow2(max(1, max(m, n)))))
      else
        128
      end

    work_type = gpu_linalg_compute_type(st.type)
    in_sc = Types.mojo_scalar(st.input_type)
    out_sc = Types.mojo_scalar(st.type)
    fsc = Types.mojo_scalar(work_type)
    fdt = Types.mojo_dtype(work_type)
    out_one = Types.format_literal(1.0, st.type)
    out_zero = Types.format_literal(0.0, st.type)
    tol_lit = if work_type == {:f, 64}, do: "Float64(1.0e-14)", else: "Float32(1.0e-6)"
    zero_s_lit = if work_type == {:f, 64}, do: "Float64(1.0e-30)", else: "Float32(1.0e-12)"
    htol_lit = if work_type == {:f, 64}, do: "Float64(1.0e-30)", else: "Float32(1.0e-14)"

    in_nt =
      Types.cast_expr("b_in[unsafe_offset=_a_base + _r * _n + _c]", st.input_type, work_type)

    in_t = Types.cast_expr("b_in[unsafe_offset=_a_base + _c * _n + _r]", st.input_type, work_type)
    s_cast = Types.cast_expr("s_s[unsafe_offset=_s_base + _i]", work_type, st.type)
    u_nt_cast = Types.cast_expr("s_u[unsafe_offset=_uw_base + _r * _uc + _c]", work_type, st.type)

    vt_nt_cast =
      Types.cast_expr("s_v[unsafe_offset=_vw_base + _c * _cols + _r]", work_type, st.type)

    u_t_cast =
      Types.cast_expr("s_v[unsafe_offset=_vw_base + _r * _cols + _c]", work_type, st.type)

    vt_t_cast = Types.cast_expr("s_u[unsafe_offset=_uw_base + _c * _uc + _r]", work_type, st.type)

    body =
      """
          var _b = Int(block_idx.x)
          var _tid = Int(thread_idx.x)
          var _m = #{m_e}
          var _n = #{n_e}
          var _trans = _m < _n
          var _rows = _n if _trans else _m
          var _cols = _m if _trans else _n
          var _uc = _rows if #{full_str} else _cols
          var _u_out_cols = _m if #{full_str} else _cols
          var _vt_out_rows = _n if #{full_str} else _cols
          var _a_base = _b * _m * _n
          var _uw_base = _b * _rows * _uc
          var _vw_base = _b * _cols * _cols
          var _sw_base = _b * _cols
          var _hw_base = _b * _rows * _cols
          var _ht_base = _b * _cols
          var _u_base = _b * _m * _u_out_cols
          var _s_base = _b * _cols
          var _vt_base = _b * _vt_out_rows * _n
          if _m == 0 or _n == 0:
              comptime if #{full_str}:
                  var _u_tot = _m * _m
                  var _zidx = _tid
                  while _zidx < _u_tot:
                      var _zr = _zidx // _m
                      var _zc = _zidx % _m
                      b_u[unsafe_offset=_u_base + _zidx] = #{out_one} if _zr == _zc else #{out_zero}
                      _zidx += #{tpb}
                  var _vt_tot = _n * _n
                  _zidx = _tid
                  while _zidx < _vt_tot:
                      var _zr = _zidx // _n
                      var _zc = _zidx % _n
                      b_vt[unsafe_offset=_vt_base + _zidx] = #{out_one} if _zr == _zc else #{out_zero}
                      _zidx += #{tpb}
              return
          var _sa = stack_allocation[#{tpb}, #{fsc}, address_space=AddressSpace.shared]()
          var _sb = stack_allocation[#{tpb}, #{fsc}, address_space=AddressSpace.shared]()
          var _sg = stack_allocation[#{tpb}, #{fsc}, address_space=AddressSpace.shared]()
          var _idx = _tid
          var _uw_total = _rows * _uc
          while _idx < _uw_total:
              var _r = _idx // _uc
              var _c = _idx % _uc
              var _v = #{fsc}(0.0)
              if _c < _cols:
                  _v = #{in_t} if _trans else #{in_nt}
              s_u[unsafe_offset=_uw_base + _idx] = _v
              _idx += #{tpb}
          _idx = _tid
          var _vw_total = _cols * _cols
          while _idx < _vw_total:
              var _r = _idx // _cols
              var _c = _idx % _cols
              s_v[unsafe_offset=_vw_base + _idx] = #{fsc}(1.0) if _r == _c else #{fsc}(0.0)
              _idx += #{tpb}
          _dfm_gpu_device_barrier()
          for _sweep in range(#{max_sweeps}):
              var _changed = False
              for _p in range(_cols):
                  for _q in range(_p + 1, _cols):
                      var _la = #{fsc}(0.0)
                      var _lb = #{fsc}(0.0)
                      var _lg = #{fsc}(0.0)
                      var _r = _tid
                      while _r < _rows:
                          var _wp = s_u[unsafe_offset=_uw_base + _r * _uc + _p]
                          var _wq = s_u[unsafe_offset=_uw_base + _r * _uc + _q]
                          _la += _wp * _wp
                          _lb += _wq * _wq
                          _lg += _wp * _wq
                          _r += #{tpb}
                      _sa[unsafe_offset=_tid] = _la
                      _sb[unsafe_offset=_tid] = _lb
                      _sg[unsafe_offset=_tid] = _lg
                      barrier()
                      var _st = #{div(tpb, 2)}
                      while _st > 0:
                          if _tid < _st:
                              _sa[unsafe_offset=_tid] = _sa[unsafe_offset=_tid] + _sa[unsafe_offset=_tid + _st]
                              _sb[unsafe_offset=_tid] = _sb[unsafe_offset=_tid] + _sb[unsafe_offset=_tid + _st]
                              _sg[unsafe_offset=_tid] = _sg[unsafe_offset=_tid] + _sg[unsafe_offset=_tid + _st]
                          barrier()
                          _st //= 2
                      var _alpha = _sa[unsafe_offset=0]
                      var _beta = _sb[unsafe_offset=0]
                      var _gamma = _sg[unsafe_offset=0]
                      barrier()
                      if _alpha == #{fsc}(0.0) or _beta == #{fsc}(0.0):
                          continue
                      if abs(_gamma) <= #{tol_lit} * sqrt(_alpha * _beta):
                          continue
                      _changed = True
                      var _zeta = (_beta - _alpha) / (#{fsc}(2.0) * _gamma)
                      var _t = (
                          #{fsc}(1.0) / (_zeta + sqrt(#{fsc}(1.0) + _zeta * _zeta))
                          if _zeta >= #{fsc}(0.0)
                          else #{fsc}(-1.0) / (-_zeta + sqrt(#{fsc}(1.0) + _zeta * _zeta))
                      )
                      var _cc = #{fsc}(1.0) / sqrt(#{fsc}(1.0) + _t * _t)
                      var _ss = _t * _cc
                      _r = _tid
                      while _r < _rows:
                          var _wp = s_u[unsafe_offset=_uw_base + _r * _uc + _p]
                          var _wq = s_u[unsafe_offset=_uw_base + _r * _uc + _q]
                          s_u[unsafe_offset=_uw_base + _r * _uc + _p] = _cc * _wp - _ss * _wq
                          s_u[unsafe_offset=_uw_base + _r * _uc + _q] = _ss * _wp + _cc * _wq
                          _r += #{tpb}
                      _r = _tid
                      while _r < _cols:
                          var _vp = s_v[unsafe_offset=_vw_base + _r * _cols + _p]
                          var _vq = s_v[unsafe_offset=_vw_base + _r * _cols + _q]
                          s_v[unsafe_offset=_vw_base + _r * _cols + _p] = _cc * _vp - _ss * _vq
                          s_v[unsafe_offset=_vw_base + _r * _cols + _q] = _ss * _vp + _cc * _vq
                          _r += #{tpb}
                      _dfm_gpu_device_barrier()
              if not _changed:
                  break
          for _c in range(_cols):
              var _lsq = #{fsc}(0.0)
              var _r = _tid
              while _r < _rows:
                  var _v = s_u[unsafe_offset=_uw_base + _r * _uc + _c]
                  _lsq += _v * _v
                  _r += #{tpb}
              _sa[unsafe_offset=_tid] = _lsq
              barrier()
              var _st = #{div(tpb, 2)}
              while _st > 0:
                  if _tid < _st:
                      _sa[unsafe_offset=_tid] = _sa[unsafe_offset=_tid] + _sa[unsafe_offset=_tid + _st]
                  barrier()
                  _st //= 2
              if _tid == 0:
                  s_s[unsafe_offset=_sw_base + _c] = sqrt(_sa[unsafe_offset=0])
              _dfm_gpu_device_barrier()
          for _i in range(_cols):
              var _best = _i
              var _best_s = s_s[unsafe_offset=_sw_base + _i]
              for _j in range(_i + 1, _cols):
                  var _sj = s_s[unsafe_offset=_sw_base + _j]
                  if _sj > _best_s:
                      _best = _j
                      _best_s = _sj
              _dfm_gpu_device_barrier()
              if _best != _i:
                  if _tid == 0:
                      var _ts = s_s[unsafe_offset=_sw_base + _i]
                      s_s[unsafe_offset=_sw_base + _i] = s_s[unsafe_offset=_sw_base + _best]
                      s_s[unsafe_offset=_sw_base + _best] = _ts
                  var _r = _tid
                  while _r < _rows:
                      var _tu = s_u[unsafe_offset=_uw_base + _r * _uc + _i]
                      s_u[unsafe_offset=_uw_base + _r * _uc + _i] = s_u[unsafe_offset=_uw_base + _r * _uc + _best]
                      s_u[unsafe_offset=_uw_base + _r * _uc + _best] = _tu
                      _r += #{tpb}
                  _r = _tid
                  while _r < _cols:
                      var _tv = s_v[unsafe_offset=_vw_base + _r * _cols + _i]
                      s_v[unsafe_offset=_vw_base + _r * _cols + _i] = s_v[unsafe_offset=_vw_base + _r * _cols + _best]
                      s_v[unsafe_offset=_vw_base + _r * _cols + _best] = _tv
                      _r += #{tpb}
                  _dfm_gpu_device_barrier()
          var _r_rank = 0
          for _c in range(_cols):
              var _sc = s_s[unsafe_offset=_sw_base + _c]
              _dfm_gpu_device_barrier()
              if _sc > #{zero_s_lit}:
                  var _inv_s = #{fsc}(1.0) / _sc
                  var _r = _tid
                  while _r < _rows:
                      s_u[unsafe_offset=_uw_base + _r * _uc + _c] = s_u[unsafe_offset=_uw_base + _r * _uc + _c] * _inv_s
                      _r += #{tpb}
                  _r_rank += 1
              else:
                  if _tid == 0:
                      s_s[unsafe_offset=_sw_base + _c] = #{fsc}(0.0)
              _dfm_gpu_device_barrier()
          if _r_rank < _uc:
              if _r_rank == 0:
                  _idx = _tid
                  while _idx < _uw_total:
                      var _r = _idx // _uc
                      var _c = _idx % _uc
                      s_u[unsafe_offset=_uw_base + _idx] = #{fsc}(1.0) if _r == _c else #{fsc}(0.0)
                      _idx += #{tpb}
                  _dfm_gpu_device_barrier()
              else:
                  var _hw_total = _rows * _r_rank
                  _idx = _tid
                  while _idx < _hw_total:
                      var _r = _idx // _r_rank
                      var _c = _idx % _r_rank
                      s_hw[unsafe_offset=_hw_base + _idx] = s_u[unsafe_offset=_uw_base + _r * _uc + _c]
                      _idx += #{tpb}
                  _dfm_gpu_device_barrier()
                  for _k in range(_r_rank):
                      var _lsig = #{fsc}(0.0)
                      var _r = _k + 1 + _tid
                      while _r < _rows:
                          var _vr = s_hw[unsafe_offset=_hw_base + _r * _r_rank + _k]
                          _lsig += _vr * _vr
                          _r += #{tpb}
                      _sa[unsafe_offset=_tid] = _lsig
                      barrier()
                      var _st = #{div(tpb, 2)}
                      while _st > 0:
                          if _tid < _st:
                              _sa[unsafe_offset=_tid] = _sa[unsafe_offset=_tid] + _sa[unsafe_offset=_tid + _st]
                          barrier()
                          _st //= 2
                      if _tid == 0:
                          var _sig = _sa[unsafe_offset=0]
                          if _sig <= #{htol_lit}:
                              _sb[unsafe_offset=0] = #{fsc}(0.0)
                              _sg[unsafe_offset=0] = #{fsc}(0.0)
                              s_htau[unsafe_offset=_ht_base + _k] = #{fsc}(0.0)
                          else:
                              var _x0 = s_hw[unsafe_offset=_hw_base + _k * _r_rank + _k]
                              var _nx = sqrt(_x0 * _x0 + _sig)
                              var _beta = -_nx if _x0 >= #{fsc}(0.0) else _nx
                              var _v0 = _x0 - _beta
                              var _tau = -_v0 / _beta
                              s_hw[unsafe_offset=_hw_base + _k * _r_rank + _k] = _beta
                              _sb[unsafe_offset=0] = _tau
                              _sg[unsafe_offset=0] = #{fsc}(1.0) / _v0
                              s_htau[unsafe_offset=_ht_base + _k] = _tau
                      _dfm_gpu_device_barrier()
                      var _tau = _sb[unsafe_offset=0]
                      var _inv_v0 = _sg[unsafe_offset=0]
                      if _tau != #{fsc}(0.0):
                          _r = _k + 1 + _tid
                          while _r < _rows:
                              s_hw[unsafe_offset=_hw_base + _r * _r_rank + _k] = s_hw[unsafe_offset=_hw_base + _r * _r_rank + _k] * _inv_v0
                              _r += #{tpb}
                          _dfm_gpu_device_barrier()
                          var _c = _k + 1 + _tid
                          while _c < _r_rank:
                              var _dot = s_hw[unsafe_offset=_hw_base + _k * _r_rank + _c]
                              for _rr in range(_k + 1, _rows):
                                  _dot += s_hw[unsafe_offset=_hw_base + _rr * _r_rank + _k] * s_hw[unsafe_offset=_hw_base + _rr * _r_rank + _c]
                              var _sc = _tau * _dot
                              s_hw[unsafe_offset=_hw_base + _k * _r_rank + _c] = s_hw[unsafe_offset=_hw_base + _k * _r_rank + _c] - _sc
                              for _rr in range(_k + 1, _rows):
                                  s_hw[unsafe_offset=_hw_base + _rr * _r_rank + _c] = s_hw[unsafe_offset=_hw_base + _rr * _r_rank + _c] - _sc * s_hw[unsafe_offset=_hw_base + _rr * _r_rank + _k]
                              _c += #{tpb}
                          _dfm_gpu_device_barrier()
                  var _rem_cols = _uc - _r_rank
                  var _rem_total = _rows * _rem_cols
                  _idx = _tid
                  while _idx < _rem_total:
                      var _r = _idx // _rem_cols
                      var _c = _r_rank + (_idx % _rem_cols)
                      s_u[unsafe_offset=_uw_base + _r * _uc + _c] = #{fsc}(1.0) if _r == _c else #{fsc}(0.0)
                      _idx += #{tpb}
                  _dfm_gpu_device_barrier()
                  var _k = _r_rank - 1
                  while _k >= 0:
                      var _tau = s_htau[unsafe_offset=_ht_base + _k]
                      if _tau != #{fsc}(0.0):
                          var _c = _r_rank + _tid
                          while _c < _uc:
                              var _dot = s_u[unsafe_offset=_uw_base + _k * _uc + _c]
                              for _rr in range(_k + 1, _rows):
                                  _dot += s_hw[unsafe_offset=_hw_base + _rr * _r_rank + _k] * s_u[unsafe_offset=_uw_base + _rr * _uc + _c]
                              var _sc = _tau * _dot
                              s_u[unsafe_offset=_uw_base + _k * _uc + _c] = s_u[unsafe_offset=_uw_base + _k * _uc + _c] - _sc
                              for _rr in range(_k + 1, _rows):
                                  s_u[unsafe_offset=_uw_base + _rr * _uc + _c] = s_u[unsafe_offset=_uw_base + _rr * _uc + _c] - _sc * s_hw[unsafe_offset=_hw_base + _rr * _r_rank + _k]
                              _c += #{tpb}
                          _dfm_gpu_device_barrier()
                      _k -= 1
          var _i = _tid
          while _i < _cols:
              b_s[unsafe_offset=_s_base + _i] = #{s_cast}
              _i += #{tpb}
          var _u_out_total = _m * _u_out_cols
          _idx = _tid
          while _idx < _u_out_total:
              var _r = _idx // _u_out_cols
              var _c = _idx % _u_out_cols
              b_u[unsafe_offset=_u_base + _idx] = #{u_t_cast} if _trans else #{u_nt_cast}
              _idx += #{tpb}
          var _vt_out_total = _vt_out_rows * _n
          _idx = _tid
          while _idx < _vt_out_total:
              var _r = _idx // _n
              var _c = _idx % _n
              b_vt[unsafe_offset=_vt_base + _idx] = #{vt_t_cast} if _trans else #{vt_nt_cast}
              _idx += #{tpb}
      """
      |> String.trim_trailing()

    {params, call_args} =
      with_dim_params(
        [
          "    b_in: Pointer[#{in_sc}, MutAnyOrigin],",
          "    b_u: Pointer[#{out_sc}, MutAnyOrigin],",
          "    b_s: Pointer[#{out_sc}, MutAnyOrigin],",
          "    b_vt: Pointer[#{out_sc}, MutAnyOrigin],",
          "    s_u: Pointer[#{fsc}, MutAnyOrigin],",
          "    s_v: Pointer[#{fsc}, MutAnyOrigin],",
          "    s_s: Pointer[#{fsc}, MutAnyOrigin],",
          "    s_hw: Pointer[#{fsc}, MutAnyOrigin],",
          "    s_htau: Pointer[#{fsc}, MutAnyOrigin],"
        ],
        [
          "d_#{st.input}",
          "d_#{st.u_node}",
          "d_#{st.s_node}",
          "d_#{st.vt_node}",
          "_du_#{st.id}",
          "_dv_#{st.id}",
          "_ds_#{st.id}",
          "_dhw_#{st.id}",
          "_dht_#{st.id}"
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

    {u_elems, v_elems, s_elems, hw_elems} = gpu_svd_work_counts(st)
    u_cnt = SymDim.to_mojo_int(SymDim.max_one(u_elems))
    v_cnt = SymDim.to_mojo_int(SymDim.max_one(v_elems))
    s_cnt = SymDim.to_mojo_int(SymDim.max_one(s_elems))
    hw_cnt = SymDim.to_mojo_int(SymDim.max_one(hw_elems))

    svd_guard_dims = if st.full_matrices?, do: [num_batches], else: [num_batches, m, n]

    launch =
      """
              var _du_#{st.id} = DeviceBuffer[#{fdt}](ctx[], _sptr.unsafe_offset(#{SymDim.to_mojo_int(u_off)}).unsafe_bitcast[#{fsc}](), #{u_cnt}, owning=False)
              var _dv_#{st.id} = DeviceBuffer[#{fdt}](ctx[], _sptr.unsafe_offset(#{SymDim.to_mojo_int(v_off)}).unsafe_bitcast[#{fsc}](), #{v_cnt}, owning=False)
              var _ds_#{st.id} = DeviceBuffer[#{fdt}](ctx[], _sptr.unsafe_offset(#{SymDim.to_mojo_int(s_off)}).unsafe_bitcast[#{fsc}](), #{s_cnt}, owning=False)
              var _dhw_#{st.id} = DeviceBuffer[#{fdt}](ctx[], _sptr.unsafe_offset(#{SymDim.to_mojo_int(hw_off)}).unsafe_bitcast[#{fsc}](), #{hw_cnt}, owning=False)
              var _dht_#{st.id} = DeviceBuffer[#{fdt}](ctx[], _sptr.unsafe_offset(#{SymDim.to_mojo_int(ht_off)}).unsafe_bitcast[#{fsc}](), #{s_cnt}, owning=False)
              ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{batches_e}, block_dim=#{tpb})
      """
      |> String.trim_trailing()
      |> guard_launch(svd_guard_dims)

    {kernel, launch}
  end

  defp emit_gpu_cholesky(st, scratch) do
    a_off = Map.fetch!(scratch.linalg_offsets, st.id)
    kname = "_gpu_stage_#{st.id}"
    dims = Tuple.to_list(st.input_shape)
    rank = length(dims)
    n = List.last(dims)
    num_batches = Types.shape_size(List.to_tuple(Enum.take(dims, rank - 2)))

    n_e = SymDim.to_mojo_int(n)
    batches_e = SymDim.to_mojo_int(num_batches)
    tpb = if is_integer(n), do: max(32, min(256, next_pow2(n))), else: 128

    work_type = gpu_linalg_compute_type(st.type)
    in_sc = Types.mojo_scalar(st.input_type)
    out_sc = Types.mojo_scalar(st.type)
    fsc = Types.mojo_scalar(work_type)
    fdt = Types.mojo_dtype(work_type)

    in_cast = Types.cast_expr("b_in[unsafe_offset=_m_base + _idx]", st.input_type, work_type)
    out_cast = Types.cast_expr("s_l[unsafe_offset=_m_base + _idx]", work_type, st.type)

    body =
      """
          var _b = Int(block_idx.x)
          var _tid = Int(thread_idx.x)
          var _n = #{n_e}
          var _nn = _n * _n
          var _m_base = _b * _nn
          var _sd = stack_allocation[1, #{fsc}, address_space=AddressSpace.shared]()
          var _idx = _tid
          while _idx < _nn:
              var _r = _idx // _n
              var _c = _idx % _n
              s_l[unsafe_offset=_m_base + _idx] = #{in_cast} if _r >= _c else #{fsc}(0.0)
              _idx += #{tpb}
          _dfm_gpu_device_barrier()
          for _j in range(_n):
              if _tid == 0:
                  var _ljj = sqrt(s_l[unsafe_offset=_m_base + _j * _n + _j])
                  s_l[unsafe_offset=_m_base + _j * _n + _j] = _ljj
                  _sd[unsafe_offset=0] = _ljj
              _dfm_gpu_device_barrier()
              var _ljj = _sd[unsafe_offset=0]
              var _i = _j + 1 + _tid
              while _i < _n:
                  var _val = s_l[unsafe_offset=_m_base + _i * _n + _j]
                  if _ljj == #{fsc}(0.0) and _val == #{fsc}(0.0):
                      s_l[unsafe_offset=_m_base + _i * _n + _j] = #{fsc}(0.0)
                  else:
                      s_l[unsafe_offset=_m_base + _i * _n + _j] = _val / _ljj
                  _i += #{tpb}
              _dfm_gpu_device_barrier()
              var _rem = _n - 1 - _j
              if _rem > 0:
                  var _rem_sq = _rem * _rem
                  var _k = _tid
                  while _k < _rem_sq:
                      var _dr = _k // _rem
                      var _dc = _k % _rem
                      if _dc <= _dr:
                          var _r = _j + 1 + _dr
                          var _c = _j + 1 + _dc
                          s_l[unsafe_offset=_m_base + _r * _n + _c] = s_l[unsafe_offset=_m_base + _r * _n + _c] - s_l[unsafe_offset=_m_base + _r * _n + _j] * s_l[unsafe_offset=_m_base + _c * _n + _j]
                      _k += #{tpb}
                  _dfm_gpu_device_barrier()
          _idx = _tid
          while _idx < _nn:
              b_out[unsafe_offset=_m_base + _idx] = #{out_cast}
              _idx += #{tpb}
      """
      |> String.trim_trailing()

    {params, call_args} =
      with_dim_params(
        [
          "    b_in: Pointer[#{in_sc}, MutAnyOrigin],",
          "    b_out: Pointer[#{out_sc}, MutAnyOrigin],",
          "    s_l: Pointer[#{fsc}, MutAnyOrigin],"
        ],
        [dev_arg(st.input, st.input_type), dev_arg(st.out_node, st.type), "_dl_#{st.id}"],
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

    a_cnt = SymDim.to_mojo_int(SymDim.max_one(st.size))

    launch =
      """
              var _dl_#{st.id} = DeviceBuffer[#{fdt}](ctx[], _sptr.unsafe_offset(#{SymDim.to_mojo_int(a_off)}).unsafe_bitcast[#{fsc}](), #{a_cnt}, owning=False)
              ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{batches_e}, block_dim=#{tpb})
      """
      |> String.trim_trailing()
      |> guard_launch([num_batches, n])

    {kernel, launch}
  end

  defp emit_gpu_lu(st, scratch) do
    {w_off, p_off} = Map.fetch!(scratch.linalg_offsets, st.id)
    kname = "_gpu_stage_#{st.id}"
    dims = Tuple.to_list(st.input_shape)
    rank = length(dims)
    n = List.last(dims)
    num_batches = Types.shape_size(List.to_tuple(Enum.take(dims, rank - 2)))

    n_e = SymDim.to_mojo_int(n)
    batches_e = SymDim.to_mojo_int(num_batches)
    tpb = if is_integer(n), do: max(32, min(256, next_pow2(n))), else: 128

    work_type = gpu_linalg_compute_type(st.type)
    in_sc = Types.mojo_scalar(st.input_type)
    p_sc = Types.mojo_scalar(st.p_type)
    out_sc = Types.mojo_scalar(st.type)
    fsc = Types.mojo_scalar(work_type)
    fdt = Types.mojo_dtype(work_type)

    in_cast = Types.cast_expr("b_in[unsafe_offset=_w_base + _idx]", st.input_type, work_type)
    w_cast = Types.cast_expr("s_w[unsafe_offset=_w_base + _idx]", work_type, st.type)
    p_one = Types.format_literal(1, st.p_type)
    p_zero = Types.format_literal(0, st.p_type)
    lu_one = Types.format_literal(1.0, st.type)
    lu_zero = Types.format_literal(0.0, st.type)

    body =
      """
          var _b = Int(block_idx.x)
          var _tid = Int(thread_idx.x)
          var _n = #{n_e}
          var _nn = _n * _n
          var _w_base = _b * _nn
          var _p_base = _b * _n
          var _sa = stack_allocation[#{tpb}, #{fsc}, address_space=AddressSpace.shared]()
          var _si = stack_allocation[#{tpb}, Int64, address_space=AddressSpace.shared]()
          var _idx = _tid
          while _idx < _nn:
              s_w[unsafe_offset=_w_base + _idx] = #{in_cast}
              _idx += #{tpb}
          var _i = _tid
          while _i < _n:
              s_perm[unsafe_offset=_p_base + _i] = Int32(_i)
              _i += #{tpb}
          _dfm_gpu_device_barrier()
          for _k in range(_n):
              var _lmax = #{fsc}(-1.0)
              var _lidx = Int64(_n)
              var _r = _k + _tid
              while _r < _n:
                  var _av = abs(s_w[unsafe_offset=_w_base + _r * _n + _k])
                  if _av > _lmax:
                      _lmax = _av
                      _lidx = Int64(_r)
                  _r += #{tpb}
              _sa[unsafe_offset=_tid] = _lmax
              _si[unsafe_offset=_tid] = _lidx
              barrier()
              var _st = #{div(tpb, 2)}
              while _st > 0:
                  if _tid < _st:
                      var _v1 = _sa[unsafe_offset=_tid]
                      var _v2 = _sa[unsafe_offset=_tid + _st]
                      var _i1 = _si[unsafe_offset=_tid]
                      var _i2 = _si[unsafe_offset=_tid + _st]
                      if _v2 > _v1 or (_v2 == _v1 and _i2 < _i1):
                          _sa[unsafe_offset=_tid] = _v2
                          _si[unsafe_offset=_tid] = _i2
                  barrier()
                  _st //= 2
              var _piv = Int(_si[unsafe_offset=0])
              if _piv >= _n:
                  _piv = _k
              barrier()
              if _piv != _k:
                  var _c = _tid
                  while _c < _n:
                      var _tv = s_w[unsafe_offset=_w_base + _k * _n + _c]
                      s_w[unsafe_offset=_w_base + _k * _n + _c] = s_w[unsafe_offset=_w_base + _piv * _n + _c]
                      s_w[unsafe_offset=_w_base + _piv * _n + _c] = _tv
                      _c += #{tpb}
                  if _tid == 0:
                      var _tp = s_perm[unsafe_offset=_p_base + _k]
                      s_perm[unsafe_offset=_p_base + _k] = s_perm[unsafe_offset=_p_base + _piv]
                      s_perm[unsafe_offset=_p_base + _piv] = _tp
                  _dfm_gpu_device_barrier()
              var _diag = s_w[unsafe_offset=_w_base + _k * _n + _k]
              if _diag != #{fsc}(0.0) and _diag == _diag:
                  _r = _k + 1 + _tid
                  while _r < _n:
                      s_w[unsafe_offset=_w_base + _r * _n + _k] = s_w[unsafe_offset=_w_base + _r * _n + _k] / _diag
                      _r += #{tpb}
                  _dfm_gpu_device_barrier()
                  var _rem = _n - 1 - _k
                  if _rem > 0:
                      var _rem_sq = _rem * _rem
                      var _m = _tid
                      while _m < _rem_sq:
                          var _rr = _k + 1 + (_m // _rem)
                          var _cc = _k + 1 + (_m % _rem)
                          s_w[unsafe_offset=_w_base + _rr * _n + _cc] = s_w[unsafe_offset=_w_base + _rr * _n + _cc] - s_w[unsafe_offset=_w_base + _rr * _n + _k] * s_w[unsafe_offset=_w_base + _k * _n + _cc]
                          _m += #{tpb}
                      _dfm_gpu_device_barrier()
          _idx = _tid
          while _idx < _nn:
              var _r = _idx // _n
              var _c = _idx % _n
              b_p[unsafe_offset=_w_base + _idx] = #{p_one} if _r == Int(s_perm[unsafe_offset=_p_base + _c]) else #{p_zero}
              if _r == _c:
                  b_l[unsafe_offset=_w_base + _idx] = #{lu_one}
                  b_u[unsafe_offset=_w_base + _idx] = #{w_cast}
              elif _r > _c:
                  b_l[unsafe_offset=_w_base + _idx] = #{w_cast}
                  b_u[unsafe_offset=_w_base + _idx] = #{lu_zero}
              else:
                  b_l[unsafe_offset=_w_base + _idx] = #{lu_zero}
                  b_u[unsafe_offset=_w_base + _idx] = #{w_cast}
              _idx += #{tpb}
      """
      |> String.trim_trailing()

    {params, call_args} =
      with_dim_params(
        [
          "    b_in: Pointer[#{in_sc}, MutAnyOrigin],",
          "    b_p: Pointer[#{p_sc}, MutAnyOrigin],",
          "    b_l: Pointer[#{out_sc}, MutAnyOrigin],",
          "    b_u: Pointer[#{out_sc}, MutAnyOrigin],",
          "    s_w: Pointer[#{fsc}, MutAnyOrigin],",
          "    s_perm: Pointer[Int32, MutAnyOrigin],"
        ],
        [
          dev_arg(st.input, st.input_type),
          dev_arg(st.p_node, st.p_type),
          dev_arg(st.l_node, st.type),
          dev_arg(st.u_node, st.type),
          "_dw_#{st.id}",
          "_dp_#{st.id}"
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

    w_cnt = SymDim.to_mojo_int(SymDim.max_one(st.size))
    p_cnt = SymDim.to_mojo_int(SymDim.max_one(SymDim.mul(num_batches, n)))

    launch =
      """
              var _dw_#{st.id} = DeviceBuffer[#{fdt}](ctx[], _sptr.unsafe_offset(#{SymDim.to_mojo_int(w_off)}).unsafe_bitcast[#{fsc}](), #{w_cnt}, owning=False)
              var _dp_#{st.id} = DeviceBuffer[DType.int32](ctx[], _sptr.unsafe_offset(#{SymDim.to_mojo_int(p_off)}).unsafe_bitcast[Int32](), #{p_cnt}, owning=False)
              ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{batches_e}, block_dim=#{tpb})
      """
      |> String.trim_trailing()
      |> guard_launch([num_batches, n])

    {kernel, launch}
  end

  defp emit_gpu_solve(st, scratch) do
    {w_off, p_off, x_off} = Map.fetch!(scratch.linalg_offsets, st.id)
    kname = "_gpu_stage_#{st.id}"
    a_dims = Tuple.to_list(st.a_shape)
    b_dims = Tuple.to_list(st.b_shape)
    a_rank = length(a_dims)
    b_rank = length(b_dims)
    n = List.last(a_dims)
    num_batches = Types.shape_size(List.to_tuple(Enum.take(a_dims, a_rank - 2)))
    k_cols = if b_rank == a_rank, do: List.last(b_dims), else: 1

    n_e = SymDim.to_mojo_int(n)
    k_e = SymDim.to_mojo_int(k_cols)
    batches_e = SymDim.to_mojo_int(num_batches)

    tpb =
      if is_integer(n) and is_integer(k_cols) do
        max(32, min(256, next_pow2(max(n, k_cols))))
      else
        128
      end

    work_type = gpu_linalg_compute_type(st.type)
    a_sc = Types.mojo_scalar(st.a_type)
    b_sc = Types.mojo_scalar(st.b_type)
    out_sc = Types.mojo_scalar(st.type)
    fsc = Types.mojo_scalar(work_type)
    fdt = Types.mojo_dtype(work_type)

    a_cast = Types.cast_expr("b_a[unsafe_offset=_w_base + _idx]", st.a_type, work_type)

    b_cast =
      Types.cast_expr("b_b[unsafe_offset=_x_base + _pr * _k_cols + _col]", st.b_type, work_type)

    x_cast = Types.cast_expr("s_x[unsafe_offset=_x_base + _idx]", work_type, st.type)

    body =
      """
          var _b = Int(block_idx.x)
          var _tid = Int(thread_idx.x)
          var _n = #{n_e}
          var _k_cols = #{k_e}
          var _nn = _n * _n
          var _nk = _n * _k_cols
          var _w_base = _b * _nn
          var _p_base = _b * _n
          var _x_base = _b * _nk
          var _sa = stack_allocation[#{tpb}, #{fsc}, address_space=AddressSpace.shared]()
          var _si = stack_allocation[#{tpb}, Int64, address_space=AddressSpace.shared]()
          var _idx = _tid
          while _idx < _nn:
              s_w[unsafe_offset=_w_base + _idx] = #{a_cast}
              _idx += #{tpb}
          var _i = _tid
          while _i < _n:
              s_perm[unsafe_offset=_p_base + _i] = Int32(_i)
              _i += #{tpb}
          _dfm_gpu_device_barrier()
          for _k in range(_n):
              var _lmax = #{fsc}(-1.0)
              var _lidx = Int64(_n)
              var _r = _k + _tid
              while _r < _n:
                  var _av = abs(s_w[unsafe_offset=_w_base + _r * _n + _k])
                  if _av > _lmax:
                      _lmax = _av
                      _lidx = Int64(_r)
                  _r += #{tpb}
              _sa[unsafe_offset=_tid] = _lmax
              _si[unsafe_offset=_tid] = _lidx
              barrier()
              var _st = #{div(tpb, 2)}
              while _st > 0:
                  if _tid < _st:
                      var _v1 = _sa[unsafe_offset=_tid]
                      var _v2 = _sa[unsafe_offset=_tid + _st]
                      var _i1 = _si[unsafe_offset=_tid]
                      var _i2 = _si[unsafe_offset=_tid + _st]
                      if _v2 > _v1 or (_v2 == _v1 and _i2 < _i1):
                          _sa[unsafe_offset=_tid] = _v2
                          _si[unsafe_offset=_tid] = _i2
                  barrier()
                  _st //= 2
              var _piv = Int(_si[unsafe_offset=0])
              if _piv >= _n:
                  _piv = _k
              barrier()
              if _piv != _k:
                  var _c = _tid
                  while _c < _n:
                      var _tv = s_w[unsafe_offset=_w_base + _k * _n + _c]
                      s_w[unsafe_offset=_w_base + _k * _n + _c] = s_w[unsafe_offset=_w_base + _piv * _n + _c]
                      s_w[unsafe_offset=_w_base + _piv * _n + _c] = _tv
                      _c += #{tpb}
                  if _tid == 0:
                      var _tp = s_perm[unsafe_offset=_p_base + _k]
                      s_perm[unsafe_offset=_p_base + _k] = s_perm[unsafe_offset=_p_base + _piv]
                      s_perm[unsafe_offset=_p_base + _piv] = _tp
                  _dfm_gpu_device_barrier()
              var _diag = s_w[unsafe_offset=_w_base + _k * _n + _k]
              if _diag != #{fsc}(0.0) and _diag == _diag:
                  _r = _k + 1 + _tid
                  while _r < _n:
                      s_w[unsafe_offset=_w_base + _r * _n + _k] = s_w[unsafe_offset=_w_base + _r * _n + _k] / _diag
                      _r += #{tpb}
                  _dfm_gpu_device_barrier()
                  var _rem = _n - 1 - _k
                  if _rem > 0:
                      var _rem_sq = _rem * _rem
                      var _m = _tid
                      while _m < _rem_sq:
                          var _rr = _k + 1 + (_m // _rem)
                          var _cc = _k + 1 + (_m % _rem)
                          s_w[unsafe_offset=_w_base + _rr * _n + _cc] = s_w[unsafe_offset=_w_base + _rr * _n + _cc] - s_w[unsafe_offset=_w_base + _rr * _n + _k] * s_w[unsafe_offset=_w_base + _k * _n + _cc]
                          _m += #{tpb}
                      _dfm_gpu_device_barrier()
          var _singular = False
          for _k in range(_n):
              var _ud = s_w[unsafe_offset=_w_base + _k * _n + _k]
              if _ud == #{fsc}(0.0) or _ud != _ud:
                  _singular = True
          if _singular:
              var _nan_out = #{Types.format_literal(:nan, st.type)}
              _idx = _tid
              while _idx < _nk:
                  b_out[unsafe_offset=_x_base + _idx] = _nan_out
                  _idx += #{tpb}
              return
          _idx = _tid
          while _idx < _nk:
              var _r = _idx // _k_cols
              var _col = _idx % _k_cols
              var _pr = Int(s_perm[unsafe_offset=_p_base + _r])
              s_x[unsafe_offset=_x_base + _idx] = #{b_cast}
              _idx += #{tpb}
          _dfm_gpu_device_barrier()
          for _j in range(_n):
              var _rem = _n - 1 - _j
              if _rem > 0:
                  var _rem_k = _rem * _k_cols
                  var _m = _tid
                  while _m < _rem_k:
                      var _rr = _j + 1 + (_m // _k_cols)
                      var _col = _m % _k_cols
                      s_x[unsafe_offset=_x_base + _rr * _k_cols + _col] = s_x[unsafe_offset=_x_base + _rr * _k_cols + _col] - s_w[unsafe_offset=_w_base + _rr * _n + _j] * s_x[unsafe_offset=_x_base + _j * _k_cols + _col]
                      _m += #{tpb}
                  _dfm_gpu_device_barrier()
          var _j = _n - 1
          while _j >= 0:
              var _ujj = s_w[unsafe_offset=_w_base + _j * _n + _j]
              var _col = _tid
              while _col < _k_cols:
                  s_x[unsafe_offset=_x_base + _j * _k_cols + _col] = s_x[unsafe_offset=_x_base + _j * _k_cols + _col] / _ujj
                  _col += #{tpb}
              _dfm_gpu_device_barrier()
              if _j > 0:
                  var _jk = _j * _k_cols
                  var _m = _tid
                  while _m < _jk:
                      var _rr = _m // _k_cols
                      var _c = _m % _k_cols
                      s_x[unsafe_offset=_x_base + _rr * _k_cols + _c] = s_x[unsafe_offset=_x_base + _rr * _k_cols + _c] - s_w[unsafe_offset=_w_base + _rr * _n + _j] * s_x[unsafe_offset=_x_base + _j * _k_cols + _c]
                      _m += #{tpb}
                  _dfm_gpu_device_barrier()
              _j -= 1
          _idx = _tid
          while _idx < _nk:
              b_out[unsafe_offset=_x_base + _idx] = #{x_cast}
              _idx += #{tpb}
      """
      |> String.trim_trailing()

    {params, call_args} =
      with_dim_params(
        [
          "    b_a: Pointer[#{a_sc}, MutAnyOrigin],",
          "    b_b: Pointer[#{b_sc}, MutAnyOrigin],",
          "    b_out: Pointer[#{out_sc}, MutAnyOrigin],",
          "    s_w: Pointer[#{fsc}, MutAnyOrigin],",
          "    s_perm: Pointer[Int32, MutAnyOrigin],",
          "    s_x: Pointer[#{fsc}, MutAnyOrigin],"
        ],
        [
          dev_arg(st.a, st.a_type),
          dev_arg(st.b, st.b_type),
          dev_arg(st.out_node, st.type),
          "_dw_#{st.id}",
          "_dp_#{st.id}",
          "_dx_#{st.id}"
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

    a_cnt = SymDim.to_mojo_int(SymDim.max_one(Types.shape_size(st.a_shape)))
    p_cnt = SymDim.to_mojo_int(SymDim.max_one(SymDim.mul(num_batches, n)))
    x_cnt = SymDim.to_mojo_int(SymDim.max_one(st.size))

    launch =
      """
              var _dw_#{st.id} = DeviceBuffer[#{fdt}](ctx[], _sptr.unsafe_offset(#{SymDim.to_mojo_int(w_off)}).unsafe_bitcast[#{fsc}](), #{a_cnt}, owning=False)
              var _dp_#{st.id} = DeviceBuffer[DType.int32](ctx[], _sptr.unsafe_offset(#{SymDim.to_mojo_int(p_off)}).unsafe_bitcast[Int32](), #{p_cnt}, owning=False)
              var _dx_#{st.id} = DeviceBuffer[#{fdt}](ctx[], _sptr.unsafe_offset(#{SymDim.to_mojo_int(x_off)}).unsafe_bitcast[#{fsc}](), #{x_cnt}, owning=False)
              ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{batches_e}, block_dim=#{tpb})
      """
      |> String.trim_trailing()
      |> guard_launch([num_batches, n, k_cols])

    {kernel, launch}
  end

  defp emit_gpu_determinant(st, scratch) do
    kname = "_gpu_stage_#{st.id}"
    dims = Tuple.to_list(st.input_shape)
    rank = length(dims)
    n = List.last(dims)
    num_batches = Types.shape_size(List.to_tuple(Enum.take(dims, rank - 2)))
    batches_e = SymDim.to_mojo_int(num_batches)

    work_type = gpu_linalg_compute_type(st.type)
    in_sc = Types.mojo_scalar(st.input_type)
    out_sc = Types.mojo_scalar(st.type)
    fsc = Types.mojo_scalar(work_type)
    fdt = Types.mojo_dtype(work_type)

    if gpu_det_small?(st) do
      in_at = fn off ->
        Types.cast_expr("b_in[unsafe_offset=_m_base + #{off}]", st.input_type, work_type)
      end

      det_cast = Types.cast_expr("_dv", work_type, st.type)

      formula =
        case n do
          0 ->
            "        var _dv = #{fsc}(1.0)"

          1 ->
            "        var _dv = #{in_at.(0)}"

          2 ->
            "        var _dv = #{in_at.(0)} * #{in_at.(3)} - #{in_at.(1)} * #{in_at.(2)}"
        end

      body =
        """
            var _b = Int(block_idx.x * block_dim.x + thread_idx.x)
            if _b < #{batches_e}:
                var _m_base = _b * #{n * n}
        #{formula}
                b_out[unsafe_offset=_b] = #{det_cast}
        """
        |> String.trim_trailing()

      {params, call_args} =
        with_dim_params(
          [
            "    b_in: Pointer[#{in_sc}, MutAnyOrigin],",
            "    b_out: Pointer[#{out_sc}, MutAnyOrigin],"
          ],
          [dev_arg(st.input, st.input_type), dev_arg(st.out_node, st.type)],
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

      grid = SymDim.to_mojo_int(SymDim.ceil_div(num_batches, @block_1d))

      launch =
        "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=#{@block_1d})"
        |> guard_launch([num_batches])

      {kernel, launch}
    else
      w_off = Map.fetch!(scratch.linalg_offsets, st.id)
      n_e = SymDim.to_mojo_int(n)
      tpb = if is_integer(n), do: max(32, min(256, next_pow2(n))), else: 128

      in_cast = Types.cast_expr("b_in[unsafe_offset=_w_base + _idx]", st.input_type, work_type)
      det_cast = Types.cast_expr("_prod", work_type, st.type)
      one_cast = Types.format_literal(1.0, st.type)
      zero_cast = Types.format_literal(0.0, st.type)

      body =
        """
            var _b = Int(block_idx.x)
            var _tid = Int(thread_idx.x)
            var _n = #{n_e}
            if _n == 0:
                if _tid == 0:
                    b_out[unsafe_offset=_b] = #{one_cast}
                return
            var _nn = _n * _n
            var _w_base = _b * _nn
            var _sa = stack_allocation[#{tpb}, #{fsc}, address_space=AddressSpace.shared]()
            var _si = stack_allocation[#{tpb}, Int64, address_space=AddressSpace.shared]()
            var _idx = _tid
            while _idx < _nn:
                s_w[unsafe_offset=_w_base + _idx] = #{in_cast}
                _idx += #{tpb}
            _dfm_gpu_device_barrier()
            var _sign = #{fsc}(1.0)
            for _k in range(_n):
                var _lmax = #{fsc}(-1.0)
                var _lidx = Int64(_n)
                var _r = _k + _tid
                while _r < _n:
                    var _av = abs(s_w[unsafe_offset=_w_base + _r * _n + _k])
                    if _av > _lmax:
                        _lmax = _av
                        _lidx = Int64(_r)
                    _r += #{tpb}
                _sa[unsafe_offset=_tid] = _lmax
                _si[unsafe_offset=_tid] = _lidx
                barrier()
                var _st = #{div(tpb, 2)}
                while _st > 0:
                    if _tid < _st:
                        var _v1 = _sa[unsafe_offset=_tid]
                        var _v2 = _sa[unsafe_offset=_tid + _st]
                        var _i1 = _si[unsafe_offset=_tid]
                        var _i2 = _si[unsafe_offset=_tid + _st]
                        if _v2 > _v1 or (_v2 == _v1 and _i2 < _i1):
                            _sa[unsafe_offset=_tid] = _v2
                            _si[unsafe_offset=_tid] = _i2
                    barrier()
                    _st //= 2
                var _piv = Int(_si[unsafe_offset=0])
                if _piv >= _n:
                    _piv = _k
                barrier()
                if _piv != _k:
                    _sign = -_sign
                    var _c = _tid
                    while _c < _n:
                        var _tv = s_w[unsafe_offset=_w_base + _k * _n + _c]
                        s_w[unsafe_offset=_w_base + _k * _n + _c] = s_w[unsafe_offset=_w_base + _piv * _n + _c]
                        s_w[unsafe_offset=_w_base + _piv * _n + _c] = _tv
                        _c += #{tpb}
                    _dfm_gpu_device_barrier()
                var _diag = s_w[unsafe_offset=_w_base + _k * _n + _k]
                if _diag != #{fsc}(0.0):
                    _r = _k + 1 + _tid
                    while _r < _n:
                        s_w[unsafe_offset=_w_base + _r * _n + _k] = s_w[unsafe_offset=_w_base + _r * _n + _k] / _diag
                        _r += #{tpb}
                    _dfm_gpu_device_barrier()
                    var _rem = _n - 1 - _k
                    if _rem > 0:
                        var _rem_sq = _rem * _rem
                        var _m = _tid
                        while _m < _rem_sq:
                            var _rr = _k + 1 + (_m // _rem)
                            var _cc = _k + 1 + (_m % _rem)
                            s_w[unsafe_offset=_w_base + _rr * _n + _cc] = s_w[unsafe_offset=_w_base + _rr * _n + _cc] - s_w[unsafe_offset=_w_base + _rr * _n + _k] * s_w[unsafe_offset=_w_base + _k * _n + _cc]
                            _m += #{tpb}
                        _dfm_gpu_device_barrier()
            if _tid == 0:
                var _s2 = #{fsc}(4294967296.0)
                var _big = _s2 * _s2
                var _step_exp = 64
                comptime if #{fdt} == DType.float64:
                    var _s128 = _big * _big
                    _big = _s128 * _s128
                    _step_exp = 256
                var _inv_big = #{fsc}(1.0) / _big
                var _mant = _sign
                var _exp = 0
                var _has_zero = False
                var _has_nan = False
                var _has_inf = False
                for _i in range(_n):
                    var _d = s_w[unsafe_offset=_w_base + _i * _n + _i]
                    if _d != _d:
                        _has_nan = True
                    elif _d == #{fsc}(0.0):
                        _has_zero = True
                    elif (_d - _d) != #{fsc}(0.0):
                        _has_inf = True
                        if _d < #{fsc}(0.0):
                            _mant = -_mant
                    else:
                        while abs(_d) >= _big:
                            _d = _d * _inv_big
                            _exp += _step_exp
                        while abs(_d) < _inv_big:
                            _d = _d * _big
                            _exp -= _step_exp
                        _mant = _mant * _d
                        while abs(_mant) >= _big:
                            _mant = _mant * _inv_big
                            _exp += _step_exp
                        while abs(_mant) < _inv_big and _mant != #{fsc}(0.0):
                            _mant = _mant * _big
                            _exp -= _step_exp
                var _prod = _mant
                if _has_nan or (_has_inf and _has_zero):
                    _prod = #{fsc}(0.0) / #{fsc}(0.0)
                elif _has_zero:
                    _prod = #{fsc}(0.0)
                elif _has_inf:
                    _prod = _mant * (#{fsc}(1.0) / #{fsc}(0.0))
                else:
                    while _exp >= _step_exp and _prod != #{fsc}(0.0) and (_prod - _prod) == #{fsc}(0.0):
                        _prod = _prod * _big
                        _exp -= _step_exp
                    while _exp <= -_step_exp and _prod != #{fsc}(0.0):
                        _prod = _prod * _inv_big
                        _exp += _step_exp
                if not _has_nan and not _has_inf and _has_zero:
                    b_out[unsafe_offset=_b] = #{zero_cast}
                else:
                    b_out[unsafe_offset=_b] = #{det_cast}
        """
        |> String.trim_trailing()

      {params, call_args} =
        with_dim_params(
          [
            "    b_in: Pointer[#{in_sc}, MutAnyOrigin],",
            "    b_out: Pointer[#{out_sc}, MutAnyOrigin],",
            "    s_w: Pointer[#{fsc}, MutAnyOrigin],"
          ],
          [dev_arg(st.input, st.input_type), dev_arg(st.out_node, st.type), "_dw_#{st.id}"],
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

      w_cnt = SymDim.to_mojo_int(SymDim.max_one(Types.shape_size(st.input_shape)))

      launch =
        """
                var _dw_#{st.id} = DeviceBuffer[#{fdt}](ctx[], _sptr.unsafe_offset(#{SymDim.to_mojo_int(w_off)}).unsafe_bitcast[#{fsc}](), #{w_cnt}, owning=False)
                ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{batches_e}, block_dim=#{tpb})
        """
        |> String.trim_trailing()
        |> guard_launch([num_batches])

      {kernel, launch}
    end
  end

  defp emit_gpu_qr(st, scratch) do
    {r_off, q_off, t_off} = Map.fetch!(scratch.linalg_offsets, st.id)
    kname = "_gpu_stage_#{st.id}"
    dims = Tuple.to_list(st.input_shape)
    rank = length(dims)
    m = Enum.at(dims, rank - 2)
    n = Enum.at(dims, rank - 1)
    num_batches = Types.shape_size(List.to_tuple(Enum.take(dims, rank - 2)))

    m_e = SymDim.to_mojo_int(m)
    n_e = SymDim.to_mojo_int(n)
    batches_e = SymDim.to_mojo_int(num_batches)
    complete_str = if st.mode == :complete, do: "True", else: "False"

    tpb =
      if is_integer(m) and is_integer(n) do
        max(32, min(256, next_pow2(max(1, max(m, n)))))
      else
        128
      end

    work_type = gpu_linalg_compute_type(st.type)
    in_sc = Types.mojo_scalar(st.input_type)
    out_sc = Types.mojo_scalar(st.type)
    fsc = Types.mojo_scalar(work_type)
    fdt = Types.mojo_dtype(work_type)

    min_normal =
      case st.type do
        {:f, 16} -> 6.103515625e-5
        {:f, 64} -> 2.2250738585072014e-308
        _ -> 1.1754943508222875e-38
      end

    raw_eps = Map.get(st, :eps, 1.0e-10) * 1.0
    explicit_eps_str = if raw_eps != 1.0e-10, do: "True", else: "False"
    eff_eps = max(raw_eps, min_normal)
    sqrt_eps = :math.sqrt(eff_eps)
    eps_lit = Types.format_literal(eff_eps, work_type)
    sqrt_eps_lit = Types.format_literal(sqrt_eps, work_type)

    work_min_normal_lit =
      if work_type == {:f, 64},
        do: "Float64(2.2250738585072014e-308)",
        else: "Float32(1.1754943508222875e-38)"

    big_thresh_lit =
      if work_type == {:f, 64}, do: "Float64(1.0e140)", else: "Float32(1.0e16)"

    in_cast = Types.cast_expr("b_in[unsafe_offset=_a_base + _idx]", st.input_type, work_type)
    q_cast = Types.cast_expr("_qv", work_type, st.type)
    r_cast = Types.cast_expr("_rv", work_type, st.type)
    r_zero = Types.format_literal(0.0, st.type)

    body =
      """
          var _b = Int(block_idx.x)
          var _tid = Int(thread_idx.x)
          var _m = #{m_e}
          var _n = #{n_e}
          var _k_min = _m if _m < _n else _n
          var _q_cols = _m if #{complete_str} else _k_min
          var _r_rows = _m if #{complete_str} else _k_min
          var _steps = _n if _m > _n else (_m - 1 if _m > 1 else 0)
          var _mn = _m * _n
          var _mq = _m * _q_cols
          var _rn = _r_rows * _n
          var _a_base = _b * _mn
          var _q_base = _b * _mq
          var _r_out_base = _b * _rn
          var _t_base = _b * _k_min
          var _sa = stack_allocation[#{tpb}, #{fsc}, address_space=AddressSpace.shared]()
          var _sb = stack_allocation[4, #{fsc}, address_space=AddressSpace.shared]()
          var _lamax = #{fsc}(0.0)
          var _idx = _tid
          while _idx < _mn:
              var _val = #{in_cast}
              s_r[unsafe_offset=_a_base + _idx] = _val
              var _av = abs(_val)
              if _av > _lamax:
                  _lamax = _av
              _idx += #{tpb}
          _sa[unsafe_offset=_tid] = _lamax
          _dfm_gpu_device_barrier()
          var _st = #{div(tpb, 2)}
          while _st > 0:
              if _tid < _st:
                  var _v2 = _sa[unsafe_offset=_tid + _st]
                  if _v2 > _sa[unsafe_offset=_tid]:
                      _sa[unsafe_offset=_tid] = _v2
              barrier()
              _st //= 2
          var _amax = _sa[unsafe_offset=0]
          barrier()
          for _k in range(_steps):
              var _lsub = #{fsc}(0.0)
              var _r = _k + 1 + _tid
              while _r < _m:
                  var _av = abs(s_r[unsafe_offset=_a_base + _r * _n + _k])
                  if _av > _lsub:
                      _lsub = _av
                  _r += #{tpb}
              _sa[unsafe_offset=_tid] = _lsub
              barrier()
              _st = #{div(tpb, 2)}
              while _st > 0:
                  if _tid < _st:
                      var _v2 = _sa[unsafe_offset=_tid + _st]
                      if _v2 > _sa[unsafe_offset=_tid]:
                          _sa[unsafe_offset=_tid] = _v2
                  barrier()
                  _st //= 2
              var _sub_max = _sa[unsafe_offset=0]
              barrier()
              if _sub_max < #{work_min_normal_lit}:
                  if _tid == 0:
                      s_tau[unsafe_offset=_t_base + _k] = #{fsc}(0.0)
                  _dfm_gpu_device_barrier()
              else:
                  var _inv_sub = #{fsc}(1.0) / _sub_max
                  var _lsig = #{fsc}(0.0)
                  _r = _k + 1 + _tid
                  while _r < _m:
                      var _xs = s_r[unsafe_offset=_a_base + _r * _n + _k] * _inv_sub
                      _lsig += _xs * _xs
                      _r += #{tpb}
                  _sa[unsafe_offset=_tid] = _lsig
                  barrier()
                  _st = #{div(tpb, 2)}
                  while _st > 0:
                      if _tid < _st:
                          _sa[unsafe_offset=_tid] = _sa[unsafe_offset=_tid] + _sa[unsafe_offset=_tid + _st]
                      barrier()
                      _st //= 2
                  if _tid == 0:
                      var _sqrt_sub_sig = sqrt(_sa[unsafe_offset=0])
                      var _x0 = s_r[unsafe_offset=_a_base + _k * _n + _k]
                      var _ax0 = abs(_x0)
                      var _smax = _ax0 if _ax0 > _sub_max else _sub_max
                      var _ref_gate = #{sqrt_eps_lit} if #{explicit_eps_str} else (#{sqrt_eps_lit} * (_smax if _smax < #{fsc}(1.0) else #{fsc}(1.0)))
                      if _sub_max < _ref_gate and _sub_max * _sqrt_sub_sig < _ref_gate:
                          _sb[unsafe_offset=0] = #{fsc}(0.0)
                          _sb[unsafe_offset=1] = #{fsc}(0.0)
                          s_tau[unsafe_offset=_t_base + _k] = #{fsc}(0.0)
                      else:
                          var _inv_smax = #{fsc}(1.0) / _smax
                          var _x0_s = _x0 * _inv_smax
                          var _sub_s = (_sub_max * _inv_smax) * _sqrt_sub_sig
                          var _norm_s = sqrt(_x0_s * _x0_s + _sub_s * _sub_s)
                          var _u0 = #{fsc}(0.0)
                          var _u_scale = #{fsc}(0.0)
                          if _x0_s <= #{fsc}(0.0):
                              var _v0_s = _x0_s - _norm_s
                              var _t = _sub_s / (-_v0_s)
                              var _inv_vn = #{fsc}(1.0) / sqrt(#{fsc}(1.0) + _t * _t)
                              _u0 = -_inv_vn
                              _u_scale = (_t * _inv_vn) / _sqrt_sub_sig
                          else:
                              var _ratio = -_sub_s / (_x0_s + _norm_s)
                              var _inv_vn = #{fsc}(1.0) / sqrt(_ratio * _ratio + #{fsc}(1.0))
                              _u0 = _ratio * _inv_vn
                              _u_scale = _inv_vn / _sqrt_sub_sig
                          if _u0 == #{fsc}(0.0):
                              _sb[unsafe_offset=0] = #{fsc}(0.0)
                              _sb[unsafe_offset=1] = #{fsc}(0.0)
                              s_tau[unsafe_offset=_t_base + _k] = #{fsc}(0.0)
                          else:
                              s_r[unsafe_offset=_a_base + _k * _n + _k] = _norm_s * _smax
                              _sb[unsafe_offset=0] = _u0
                              _sb[unsafe_offset=1] = _u_scale
                              s_tau[unsafe_offset=_t_base + _k] = _u0
                  _dfm_gpu_device_barrier()
                  var _u0 = _sb[unsafe_offset=0]
                  var _u_scale = _sb[unsafe_offset=1]
                  if _u0 != #{fsc}(0.0):
                      _r = _k + 1 + _tid
                      while _r < _m:
                          s_r[unsafe_offset=_a_base + _r * _n + _k] = (s_r[unsafe_offset=_a_base + _r * _n + _k] * _inv_sub) * _u_scale
                          _r += #{tpb}
                      _dfm_gpu_device_barrier()
                      var _c = _tid
                      while _c < _n:
                          if _c > _k or (_c < _k and s_tau[unsafe_offset=_t_base + _c] == #{fsc}(0.0)):
                              if _amax > #{big_thresh_lit}:
                                  var _cmax = abs(_u0) * abs(s_r[unsafe_offset=_a_base + _k * _n + _c])
                                  for _rr in range(_k + 1, _m):
                                      var _avc = abs(s_r[unsafe_offset=_a_base + _rr * _n + _k]) * abs(s_r[unsafe_offset=_a_base + _rr * _n + _c])
                                      if _avc > _cmax:
                                          _cmax = _avc
                                  if _cmax > #{big_thresh_lit} and (_cmax - _cmax) == #{fsc}(0.0):
                                      var _inv_cm = #{fsc}(1.0) / _cmax
                                      var _dot_s = _u0 * (s_r[unsafe_offset=_a_base + _k * _n + _c] * _inv_cm)
                                      for _rr in range(_k + 1, _m):
                                          _dot_s += s_r[unsafe_offset=_a_base + _rr * _n + _k] * (s_r[unsafe_offset=_a_base + _rr * _n + _c] * _inv_cm)
                                      var _du0 = (_dot_s * _u0) * _cmax
                                      s_r[unsafe_offset=_a_base + _k * _n + _c] = (s_r[unsafe_offset=_a_base + _k * _n + _c] - _du0) - _du0
                                      for _rr in range(_k + 1, _m):
                                          var _dur = (_dot_s * s_r[unsafe_offset=_a_base + _rr * _n + _k]) * _cmax
                                          s_r[unsafe_offset=_a_base + _rr * _n + _c] = (s_r[unsafe_offset=_a_base + _rr * _n + _c] - _dur) - _dur
                                  else:
                                      var _dot = _u0 * s_r[unsafe_offset=_a_base + _k * _n + _c]
                                      for _rr in range(_k + 1, _m):
                                          _dot += s_r[unsafe_offset=_a_base + _rr * _n + _k] * s_r[unsafe_offset=_a_base + _rr * _n + _c]
                                      var _du0 = _dot * _u0
                                      s_r[unsafe_offset=_a_base + _k * _n + _c] = (s_r[unsafe_offset=_a_base + _k * _n + _c] - _du0) - _du0
                                      for _rr in range(_k + 1, _m):
                                          var _dur = _dot * s_r[unsafe_offset=_a_base + _rr * _n + _k]
                                          s_r[unsafe_offset=_a_base + _rr * _n + _c] = (s_r[unsafe_offset=_a_base + _rr * _n + _c] - _dur) - _dur
                              else:
                                  var _dot = _u0 * s_r[unsafe_offset=_a_base + _k * _n + _c]
                                  for _rr in range(_k + 1, _m):
                                      _dot += s_r[unsafe_offset=_a_base + _rr * _n + _k] * s_r[unsafe_offset=_a_base + _rr * _n + _c]
                                  var _du0 = _dot * _u0
                                  s_r[unsafe_offset=_a_base + _k * _n + _c] = (s_r[unsafe_offset=_a_base + _k * _n + _c] - _du0) - _du0
                                  for _rr in range(_k + 1, _m):
                                      var _dur = _dot * s_r[unsafe_offset=_a_base + _rr * _n + _k]
                                      s_r[unsafe_offset=_a_base + _rr * _n + _c] = (s_r[unsafe_offset=_a_base + _rr * _n + _c] - _dur) - _dur
                          _c += #{tpb}
                      _dfm_gpu_device_barrier()
          _idx = _tid
          while _idx < _mq:
              var _r = _idx // _q_cols
              var _c = _idx % _q_cols
              s_q[unsafe_offset=_q_base + _idx] = #{fsc}(1.0) if _r == _c else #{fsc}(0.0)
              _idx += #{tpb}
          _dfm_gpu_device_barrier()
          var _k = _steps - 1
          while _k >= 0:
              var _u0 = s_tau[unsafe_offset=_t_base + _k]
              if _u0 != #{fsc}(0.0) and _k < _q_cols:
                  var _c = _k + _tid
                  while _c < _q_cols:
                      var _dot = _u0 * s_q[unsafe_offset=_q_base + _k * _q_cols + _c]
                      for _rr in range(_k + 1, _m):
                          _dot += s_r[unsafe_offset=_a_base + _rr * _n + _k] * s_q[unsafe_offset=_q_base + _rr * _q_cols + _c]
                      var _du0 = _dot * _u0
                      s_q[unsafe_offset=_q_base + _k * _q_cols + _c] = (s_q[unsafe_offset=_q_base + _k * _q_cols + _c] - _du0) - _du0
                      for _rr in range(_k + 1, _m):
                          var _dur = _dot * s_r[unsafe_offset=_a_base + _rr * _n + _k]
                          s_q[unsafe_offset=_q_base + _rr * _q_cols + _c] = (s_q[unsafe_offset=_q_base + _rr * _q_cols + _c] - _dur) - _dur
                      _c += #{tpb}
                  _dfm_gpu_device_barrier()
              _k -= 1
          var _r_eps = #{eps_lit} if #{explicit_eps_str} else (#{eps_lit} * _amax if _amax < #{fsc}(1.0) else #{eps_lit})
          _idx = _tid
          while _idx < _mq:
              var _qv = s_q[unsafe_offset=_q_base + _idx]
              if abs(_qv) <= #{eps_lit}:
                  _qv = #{fsc}(0.0)
              b_q[unsafe_offset=_q_base + _idx] = #{q_cast}
              _idx += #{tpb}
          _idx = _tid
          while _idx < _rn:
              var _r = _idx // _n
              var _c = _idx % _n
              if _r < _m and (_r <= _c or (_c < _steps and s_tau[unsafe_offset=_t_base + _c] == #{fsc}(0.0))):
                  var _rv = s_r[unsafe_offset=_a_base + _r * _n + _c]
                  if abs(_rv) <= _r_eps:
                      _rv = #{fsc}(0.0)
                  b_r[unsafe_offset=_r_out_base + _idx] = #{r_cast}
              else:
                  b_r[unsafe_offset=_r_out_base + _idx] = #{r_zero}
              _idx += #{tpb}
      """
      |> String.trim_trailing()

    {params, call_args} =
      with_dim_params(
        [
          "    b_in: Pointer[#{in_sc}, MutAnyOrigin],",
          "    b_q: Pointer[#{out_sc}, MutAnyOrigin],",
          "    b_r: Pointer[#{out_sc}, MutAnyOrigin],",
          "    s_r: Pointer[#{fsc}, MutAnyOrigin],",
          "    s_q: Pointer[#{fsc}, MutAnyOrigin],",
          "    s_tau: Pointer[#{fsc}, MutAnyOrigin],"
        ],
        [
          dev_arg(st.input, st.input_type),
          dev_arg(st.q_node, st.type),
          dev_arg(st.r_node, st.type),
          "_dr_#{st.id}",
          "_dq_#{st.id}",
          "_dt_#{st.id}"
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

    {r_elems, q_elems, t_elems} = gpu_qr_work_counts(st)
    r_cnt = SymDim.to_mojo_int(SymDim.max_one(r_elems))
    q_cnt = SymDim.to_mojo_int(SymDim.max_one(q_elems))
    t_cnt = SymDim.to_mojo_int(SymDim.max_one(t_elems))

    launch =
      """
              var _dr_#{st.id} = DeviceBuffer[#{fdt}](ctx[], _sptr.unsafe_offset(#{SymDim.to_mojo_int(r_off)}).unsafe_bitcast[#{fsc}](), #{r_cnt}, owning=False)
              var _dq_#{st.id} = DeviceBuffer[#{fdt}](ctx[], _sptr.unsafe_offset(#{SymDim.to_mojo_int(q_off)}).unsafe_bitcast[#{fsc}](), #{q_cnt}, owning=False)
              var _dt_#{st.id} = DeviceBuffer[#{fdt}](ctx[], _sptr.unsafe_offset(#{SymDim.to_mojo_int(t_off)}).unsafe_bitcast[#{fsc}](), #{t_cnt}, owning=False)
              ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{batches_e}, block_dim=#{tpb})
      """
      |> String.trim_trailing()
      |> guard_launch([num_batches, m])

    {kernel, launch}
  end

  defp emit_gpu_transpose_tiled_helper do
    """
    def _dfm_gpu_transpose_tiled[dtype: DType](
        src: Pointer[Scalar[dtype], MutAnyOrigin],
        dst: Pointer[Scalar[dtype], MutAnyOrigin],
        rows: Int64,
        cols: Int64,
        gy_fold: Int64,
        total_by: Int64,
    ):
        comptime TILE = 32
        comptime BLOCK_ROWS = 8
        var smem = stack_allocation[TILE * (TILE + 1), Scalar[dtype], address_space=AddressSpace.shared]()
        var bx = Int(block_idx.x) * TILE
        var tx = Int(thread_idx.x)
        var ty = Int(thread_idx.y)
        var r_lim = Int(rows)
        var c_lim = Int(cols)
        var x = bx + tx
        var by_lim = Int(total_by)
        var by_stride = Int(grid_dim.y)
        var by_cur = Int(block_idx.y)
        while by_cur < by_lim:
            var b: Int
            var by: Int
            if gy_fold > 0:
                b = by_cur // Int(gy_fold)
                by = (by_cur % Int(gy_fold)) * TILE
            else:
                b = Int(block_idx.z)
                by = by_cur * TILE
            var base = b * r_lim * c_lim
            for j in range(0, TILE, BLOCK_ROWS):
                var y = by + ty + j
                if x < c_lim and y < r_lim:
                    smem[unsafe_offset=(ty + j) * (TILE + 1) + tx] = src[unsafe_offset=base + y * c_lim + x]
            barrier()
            var ox = by + tx
            for j in range(0, TILE, BLOCK_ROWS):
                var oy = bx + ty + j
                if ox < r_lim and oy < c_lim:
                    dst[unsafe_offset=base + oy * r_lim + ox] = smem[unsafe_offset=tx * (TILE + 1) + (ty + j)]
            barrier()
            by_cur += by_stride
    """
    |> String.trim_trailing()
  end

  defp emit_gpu_transpose_skinny_helper do
    """
    def _dfm_gpu_transpose_skinny[dtype: DType](
        src: Pointer[Scalar[dtype], MutAnyOrigin],
        dst: Pointer[Scalar[dtype], MutAnyOrigin],
        b_sz: Int64,
        rows: Int64,
        cols: Int64,
    ):
        var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
        var r_lim = Int(rows)
        var c_lim = Int(cols)
        var mn = r_lim * c_lim
        var total = Int(b_sz) * mn
        if idx < total:
            var b = idx // mn
            var rem = idx % mn
            var r = rem // c_lim
            var c = rem % c_lim
            dst[unsafe_offset=b * mn + c * r_lim + r] = src[unsafe_offset=idx]
    """
    |> String.trim_trailing()
  end

  defp emit_tiled_transpose_launch(
         type,
         src_buf,
         dst_buf,
         b_dim,
         r_dim,
         c_dim,
         indent \\ "        "
       ) do
    dt = Types.mojo_dtype(type)
    r_e = SymDim.to_mojo_int(r_dim)
    c_e = SymDim.to_mojo_int(c_dim)
    b_e = SymDim.to_mojo_int(b_dim)

    skinny? =
      (SymDim.static_int?(r_dim) and r_dim <= 8) or (SymDim.static_int?(c_dim) and c_dim <= 8)

    if skinny? do
      tot = SymDim.mul(b_dim, SymDim.mul(r_dim, c_dim))
      grid = SymDim.to_mojo_int(SymDim.ceil_div(tot, @block_1d))

      "#{indent}ctx[].enqueue_function[_dfm_gpu_transpose_skinny[#{dt}]](#{src_buf}, #{dst_buf}, Int64(#{b_e}), Int64(#{r_e}), Int64(#{c_e}), grid_dim=#{grid}, block_dim=#{@block_1d})"
    else
      gx = SymDim.to_mojo_int(SymDim.ceil_div(c_dim, 32))
      gy_sym = SymDim.ceil_div(r_dim, 32)
      gy = SymDim.to_mojo_int(gy_sym)

      if SymDim.static_int?(b_dim) and b_dim <= 65_535 do
        gy_grid =
          if SymDim.static_int?(gy_sym),
            do: Integer.to_string(min(gy_sym, 65_535)),
            else: "min(#{gy}, 65535)"

        "#{indent}ctx[].enqueue_function[_dfm_gpu_transpose_tiled[#{dt}]](#{src_buf}, #{dst_buf}, Int64(#{r_e}), Int64(#{c_e}), Int64(0), Int64(#{gy}), grid_dim=(#{gx}, #{gy_grid}, #{b_e}), block_dim=(32, 8))"
      else
        total_by_sym = SymDim.mul(gy_sym, b_dim)

        gy_grid =
          if SymDim.static_int?(total_by_sym),
            do: Integer.to_string(min(total_by_sym, 65_535)),
            else: "min((#{gy}) * (#{b_e}), 65535)"

        "#{indent}ctx[].enqueue_function[_dfm_gpu_transpose_tiled[#{dt}]](#{src_buf}, #{dst_buf}, Int64(#{r_e}), Int64(#{c_e}), Int64(#{gy}), Int64((#{gy}) * (#{b_e})), grid_dim=(#{gx}, #{gy_grid}), block_dim=(32, 8))"
      end
    end
  end

  defp collapse_transpose(input_shape, axes) do
    in_dims = Tuple.to_list(input_shape)

    non_one =
      in_dims
      |> Enum.with_index()
      |> Enum.reject(fn {d, _i} -> SymDim.static_eq?(d, 1) end)

    old_to_new =
      non_one
      |> Enum.with_index()
      |> Map.new(fn {{_d, old_i}, new_i} -> {old_i, new_i} end)

    dims1 = Enum.map(non_one, &elem(&1, 0))
    axes1 = for a <- axes, Map.has_key?(old_to_new, a), do: Map.fetch!(old_to_new, a)

    runs =
      Enum.reduce(axes1, [], fn ax, acc ->
        case acc do
          [[prev | _] = run | rest] when ax == prev + 1 -> [[ax | run] | rest]
          _ -> [[ax] | acc]
        end
      end)
      |> Enum.map(&Enum.reverse/1)
      |> Enum.reverse()

    sorted_runs = Enum.sort_by(runs, &hd/1)
    run_to_id = sorted_runs |> Enum.with_index() |> Map.new()

    merged_dims =
      Enum.map(sorted_runs, fn run ->
        Enum.reduce(run, 1, fn ax, prod -> SymDim.mul(prod, Enum.at(dims1, ax)) end)
      end)

    merged_axes = Enum.map(runs, &Map.fetch!(run_to_id, &1))
    {merged_dims, merged_axes}
  end

  defp emit_gpu_transpose(st) do
    kname = "_gpu_stage_#{st.id}"
    sc = Types.mojo_scalar(st.type)
    {c_in_dims, c_axes} = collapse_transpose(st.input_shape, st.axes)
    c_rank = length(c_axes)

    cond do
      SymDim.static_eq?(st.size, 0) ->
        {"", ""}

      not Types.complex_type?(st.type) and c_axes in [[1, 0], [0, 2, 1]] ->
        {b_dim, r_dim, c_dim} =
          case c_axes do
            [1, 0] -> {1, Enum.at(c_in_dims, 0), Enum.at(c_in_dims, 1)}
            [0, 2, 1] -> {Enum.at(c_in_dims, 0), Enum.at(c_in_dims, 1), Enum.at(c_in_dims, 2)}
          end

        launch =
          emit_tiled_transpose_launch(
            st.type,
            "d_#{st.input}",
            "d_#{st.out_node}",
            b_dim,
            r_dim,
            c_dim
          )
          |> guard_launch([b_dim, r_dim, c_dim])

        {"", launch}

      true ->
        out_dims = Tuple.to_list(st.out_shape)
        out_strides = Types.row_major_strides(st.out_shape)
        in_strides = Types.row_major_strides(st.input_shape)

        src_terms =
          st.axes
          |> Enum.with_index()
          |> Enum.map(fn {in_ax, out_ax} ->
            c = Ops.coord_expr("_o", out_ax, out_dims, out_strides)
            s = Enum.at(in_strides, in_ax)
            if SymDim.static_eq?(s, 1), do: c, else: "(#{c}) * #{SymDim.to_mojo_int(s)}"
          end)

        src_expr = if src_terms == [], do: "0", else: Enum.join(src_terms, " + ")

        # Vectorize 128-bit copy whenever the collapsed innermost axis stays contiguous and divisible.
        last_inner = if c_rank >= 1, do: Enum.at(c_in_dims, c_rank - 1), else: 1
        max_w = max(1, div(16, Types.byte_width(st.type)))

        vec_w =
          if not Types.complex_type?(st.type) and c_rank >= 1 and
               List.last(c_axes) == c_rank - 1 and SymDim.static_int?(last_inner) do
            [max_w, 8, 4, 2]
            |> Enum.uniq()
            |> Enum.filter(&(&1 <= max_w and &1 >= 2))
            |> Enum.find(fn w ->
              rem(last_inner, w) == 0 and SymDim.divisible_by?(st.size, w)
            end)
          else
            nil
          end

        if vec_w do
          {:ok, n_vecs} = SymDim.div_exact(st.size, vec_w)
          grid = SymDim.to_mojo_int(SymDim.ceil_div(n_vecs, @block_1d))

          body =
            """
                var _o = Int(block_idx.x * block_dim.x + thread_idx.x) * #{vec_w}
                if _o < #{SymDim.to_mojo_int(st.size)}:
                    b_out.unsafe_store[width=#{vec_w}](_o, b_in.unsafe_load[width=#{vec_w}](#{src_expr}))
            """
            |> String.trim_trailing()

          {params, call_args} =
            with_dim_params(
              [
                "    b_in: Pointer[#{sc}, MutAnyOrigin],",
                "    b_out: Pointer[#{sc}, MutAnyOrigin],"
              ],
              ["d_#{st.input}", "d_#{st.out_node}"],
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
            "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=#{@block_1d})"
            |> guard_launch([st.size])

          {kernel, launch}
        else
          body =
            """
                var _o = Int(block_idx.x * block_dim.x + thread_idx.x)
                if _o < #{SymDim.to_mojo_int(st.size)}:
                    b_out[unsafe_offset=_o] = b_in[unsafe_offset=#{src_expr}]
            """
            |> String.trim_trailing()

          {params, call_args} =
            with_dim_params(
              [
                "    b_in: Pointer[#{sc}, MutAnyOrigin],",
                "    b_out: Pointer[#{sc}, MutAnyOrigin],"
              ],
              [dev_arg(st.input, st.type), dev_arg(st.out_node, st.type)],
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

          grid = SymDim.to_mojo_int(SymDim.ceil_div(st.size, @block_1d))

          launch =
            "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=#{@block_1d})"
            |> guard_launch([st.size])

          {kernel, launch}
        end
    end
  end

  defp emit_gpu_slice(st) do
    kname = "_gpu_stage_#{st.id}"
    sc = Types.mojo_scalar(st.type)
    out_dims = Tuple.to_list(st.out_shape)
    in_dims = Tuple.to_list(st.input_shape)
    out_strides = Types.row_major_strides(st.out_shape)
    in_strides = Types.row_major_strides(st.input_shape)
    rank = length(out_dims)

    unit_stride? = rank >= 1 and Enum.all?(st.strides, &SymDim.static_eq?(&1, 1))

    slab_info =
      if unit_stride? do
        split_ax =
          0..(rank - 1)//1
          |> Enum.reverse()
          |> Enum.find(0, fn ax ->
            not (Enum.at(st.starts, ax) == {:static, 0} and
                   Enum.at(st.lengths, ax) == Enum.at(in_dims, ax))
          end)

        inner_dims = Enum.drop(out_dims, split_ax)
        outer_dims = Enum.take(out_dims, split_ax)
        inner_size = Enum.reduce(inner_dims, 1, &SymDim.mul(&2, &1))
        outer_rows = Enum.reduce(outer_dims, 1, &SymDim.mul(&2, &1))

        vec4_cols =
          if not Types.complex_type?(st.type) and SymDim.divisible_by?(inner_size, @vec_width) do
            case SymDim.div_exact(inner_size, @vec_width) do
              {:ok, n_vecs} -> n_vecs
              :error -> nil
            end
          else
            nil
          end

        use_slab? =
          SymDim.static_eq?(outer_rows, 1) or
            vec4_cols != nil or
            not SymDim.static_int?(inner_size) or
            inner_size >= 16

        if use_slab? do
          {split_ax, outer_dims, outer_rows, inner_size, vec4_cols}
        else
          nil
        end
      else
        nil
      end

    {body, grid, tpb, launch_guards} =
      case slab_info do
        {split_ax, outer_dims, outer_rows, inner_size, vec4_cols} ->
          col_items = if vec4_cols != nil, do: vec4_cols, else: inner_size

          tpb =
            if SymDim.static_int?(col_items) and col_items > 0 do
              min(@block_1d, max(32, next_pow2(col_items)))
            else
              @block_1d
            end

          grid_x = SymDim.to_mojo_int(SymDim.ceil_div(col_items, tpb))
          inner_e = SymDim.to_mojo_int(inner_size)

          col_decl =
            if vec4_cols != nil,
              do: "    var _col = Int(block_idx.x * block_dim.x + thread_idx.x) * #{@vec_width}",
              else: "    var _col = Int(block_idx.x * block_dim.x + thread_idx.x)"

          {start_decls, start_vals} =
            0..split_ax//1
            |> Enum.map(fn ax ->
              in_d = SymDim.to_mojo_int(Enum.at(in_dims, ax))
              len = SymDim.to_mojo_int(Enum.at(st.lengths, ax))
              max_s = "max(0, #{in_d} - #{len})"

              case Enum.at(st.starts, ax) do
                {:static, s} ->
                  {nil, {:static, s}}

                {:clamped_static, v} ->
                  var = "_sl_#{ax}"

                  {"        var #{var} = min(max(#{SymDim.to_mojo_int(v)}, 0), #{max_s})",
                   {:var, var}}

                {:dynamic, sid} ->
                  var = "_sl_#{ax}"
                  st_type = Map.fetch!(st.dyn_start_types, sid)
                  clamped = Ops.emit_clamped_index("b_s_#{sid}[unsafe_offset=0]", st_type, max_s)
                  {"        var #{var} = #{clamped}", {:var, var}}
              end
            end)
            |> Enum.unzip()

          decls = Enum.reject(start_decls, &is_nil/1)

          emit_copy = fn dst_off, src_off, ind ->
            if vec4_cols != nil do
              load_e = emit_vec_load("b_in", src_off, st.type, @vec_width)
              "#{ind}#{emit_vec_store("b_out", dst_off, load_e, st.type, @vec_width)}"
            else
              "#{ind}b_out[unsafe_offset=#{dst_off}] = b_in[unsafe_offset=#{src_off}]"
            end
          end

          if SymDim.static_eq?(outer_rows, 1) do
            base_terms =
              0..split_ax//1
              |> Enum.flat_map(fn ax ->
                in_st = Enum.at(in_strides, ax)

                case Enum.at(start_vals, ax) do
                  {:static, s} ->
                    cond do
                      SymDim.static_eq?(s, 0) -> []
                      SymDim.static_eq?(in_st, 1) -> [SymDim.to_mojo_int(s)]
                      true -> ["(#{SymDim.to_mojo_int(s)}) * #{SymDim.to_mojo_int(in_st)}"]
                    end

                  {:var, var} ->
                    if SymDim.static_eq?(in_st, 1),
                      do: [var],
                      else: ["(#{var}) * #{SymDim.to_mojo_int(in_st)}"]
                end
              end)

            {base_lines, src_off} =
              case base_terms do
                [] -> {[], "_col"}
                terms -> {["        var _sbase = #{Enum.join(terms, " + ")}"], "_sbase + _col"}
              end

            b =
              ([col_decl, "    if _col < #{inner_e}:"] ++
                 decls ++ base_lines ++ [emit_copy.("_col", src_off, "        ")])
              |> Enum.join("\n")

            {b, grid_x, tpb, [inner_size]}
          else
            outer_strides_out = Types.row_major_strides(List.to_tuple(outer_dims))
            rows_e = SymDim.to_mojo_int(outer_rows)
            split_in_st = Enum.at(in_strides, split_ax)

            split_off_expr =
              case Enum.at(start_vals, split_ax) do
                {:static, s} ->
                  cond do
                    SymDim.static_eq?(s, 0) -> nil
                    SymDim.static_eq?(split_in_st, 1) -> SymDim.to_mojo_int(s)
                    true -> "(#{SymDim.to_mojo_int(s)}) * #{SymDim.to_mojo_int(split_in_st)}"
                  end

                {:var, var} ->
                  if SymDim.static_eq?(split_in_st, 1),
                    do: var,
                    else: "(#{var}) * #{SymDim.to_mojo_int(split_in_st)}"
              end

            split_decl =
              if split_off_expr != nil,
                do: ["        var _koff = #{split_off_expr}"],
                else: []

            row_in_terms =
              0..(split_ax - 1)//1
              |> Enum.flat_map(fn ax ->
                c = Ops.coord_expr("_row", ax, outer_dims, outer_strides_out)
                in_st = Enum.at(in_strides, ax)

                coord =
                  case Enum.at(start_vals, ax) do
                    {:static, s} ->
                      cond do
                        SymDim.static_eq?(s, 0) and c == "0" -> nil
                        SymDim.static_eq?(s, 0) -> c
                        c == "0" -> SymDim.to_mojo_int(s)
                        true -> "(#{SymDim.to_mojo_int(s)} + (#{c}))"
                      end

                    {:var, var} ->
                      if c == "0", do: var, else: "(#{var} + (#{c}))"
                  end

                case coord do
                  nil ->
                    []

                  expr ->
                    if SymDim.static_eq?(in_st, 1),
                      do: [expr],
                      else: ["(#{expr}) * #{SymDim.to_mojo_int(in_st)}"]
                end
              end)

            row_in_expr =
              case row_in_terms do
                [] -> "0"
                terms -> Enum.join(terms, " + ")
              end

            src_off =
              if split_off_expr != nil,
                do: "_rin + _koff + _col",
                else: "_rin + _col"

            if SymDim.static_int?(outer_rows) and outer_rows <= 65_535 do
              b =
                ([col_decl, "    if _col < #{inner_e}:"] ++
                   decls ++
                   split_decl ++
                   [
                     "        var _row = Int(block_idx.y)",
                     "        var _rin = #{row_in_expr}",
                     emit_copy.("_row * #{inner_e} + _col", src_off, "        ")
                   ])
                |> Enum.join("\n")

              {b, "(#{grid_x}, #{outer_rows})", tpb, [outer_rows, inner_size]}
            else
              grid_y =
                if SymDim.static_int?(outer_rows),
                  do: "65535",
                  else: "min(#{rows_e}, 65535)"

              b =
                ([col_decl, "    if _col < #{inner_e}:"] ++
                   decls ++
                   split_decl ++
                   [
                     "        var _row = Int(block_idx.y)",
                     "        var _ystride = Int(grid_dim.y)",
                     "        while _row < #{rows_e}:",
                     "            var _rin = #{row_in_expr}",
                     emit_copy.("_row * #{inner_e} + _col", src_off, "            "),
                     "            _row += _ystride"
                   ])
                |> Enum.join("\n")

              {b, "(#{grid_x}, #{grid_y})", tpb, [outer_rows, inner_size]}
            end
          end

        nil ->
          {start_decls, start_exprs} =
            st.starts
            |> Enum.with_index()
            |> Enum.map(fn {spec, ax} ->
              in_d = SymDim.to_mojo_int(Enum.at(in_dims, ax))
              len = SymDim.to_mojo_int(Enum.at(st.lengths, ax))
              max_s = "max(0, #{in_d} - #{len})"

              case spec do
                {:static, s} ->
                  {nil, {:static, s}}

                {:clamped_static, v} ->
                  var = "_sl_#{ax}"

                  {"        var #{var} = min(max(#{SymDim.to_mojo_int(v)}, 0), #{max_s})",
                   {:var, var}}

                {:dynamic, sid} ->
                  var = "_sl_#{ax}"
                  st_type = Map.fetch!(st.dyn_start_types, sid)
                  clamped = Ops.emit_clamped_index("b_s_#{sid}[unsafe_offset=0]", st_type, max_s)
                  {"        var #{var} = #{clamped}", {:var, var}}
              end
            end)
            |> Enum.unzip()

          src_terms =
            Enum.with_index(out_dims, fn _dim, ax ->
              c = Ops.coord_expr("_o", ax, out_dims, out_strides)
              step = Enum.at(st.strides, ax)
              in_stride = Enum.at(in_strides, ax)

              coord =
                case Enum.at(start_exprs, ax) do
                  {:static, s} ->
                    cond do
                      SymDim.static_eq?(s, 0) and SymDim.static_eq?(step, 1) -> c
                      SymDim.static_eq?(s, 0) -> "(#{c}) * #{SymDim.to_mojo_int(step)}"
                      SymDim.static_eq?(step, 1) -> "(#{SymDim.to_mojo_int(s)} + (#{c}))"
                      true -> "(#{SymDim.to_mojo_int(s)} + (#{c}) * #{SymDim.to_mojo_int(step)})"
                    end

                  {:var, var} ->
                    if SymDim.static_eq?(step, 1),
                      do: "(#{var} + (#{c}))",
                      else: "(#{var} + (#{c}) * #{SymDim.to_mojo_int(step)})"
                end

              if SymDim.static_eq?(in_stride, 1),
                do: coord,
                else: "(#{coord}) * #{SymDim.to_mojo_int(in_stride)}"
            end)

          src_expr = if src_terms == [], do: "0", else: Enum.join(src_terms, " + ")
          decls = Enum.reject(start_decls, &is_nil/1)

          b =
            ([
               "    var _o = Int(block_idx.x * block_dim.x + thread_idx.x)",
               "    if _o < #{SymDim.to_mojo_int(st.size)}:"
             ] ++
               decls ++
               ["        b_out[unsafe_offset=_o] = b_in[unsafe_offset=#{src_expr}]"])
            |> Enum.join("\n")

          {b, SymDim.to_mojo_int(SymDim.ceil_div(st.size, @block_1d)), @block_1d, [st.size]}
      end

    dyn_params =
      Enum.map(st.dyn_start_ids, fn sid ->
        ssc = Types.mojo_scalar(Map.fetch!(st.dyn_start_types, sid))
        "    b_s_#{sid}: Pointer[#{ssc}, MutAnyOrigin],"
      end)

    dyn_args = Enum.map(st.dyn_start_ids, &"d_#{&1}")

    {params, call_args} =
      with_dim_params(
        [
          "    b_in: Pointer[#{sc}, MutAnyOrigin],",
          "    b_out: Pointer[#{sc}, MutAnyOrigin],"
        ] ++ dyn_params,
        [dev_arg(st.input, st.type), dev_arg(st.out_node, st.type)] ++ dyn_args,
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
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=#{tpb})"
      |> guard_launch(launch_guards)

    {kernel, launch}
  end

  defp emit_gpu_put_slice(st) do
    kname = "_gpu_stage_#{st.id}"
    sc = Types.mojo_scalar(st.type)
    out_dims = Tuple.to_list(st.out_shape)
    slice_dims = Tuple.to_list(st.slice_shape)
    out_strides = Types.row_major_strides(st.out_shape)
    slice_strides = Types.row_major_strides(st.slice_shape)
    rank = length(out_dims)

    body =
      if rank == 0 do
        """
            var _o = Int(block_idx.x * block_dim.x + thread_idx.x)
            if _o == 0:
                b_out[unsafe_offset=0] = b_slice[unsafe_offset=0]
        """
        |> String.trim_trailing()
      else
        start_decls =
          st.starts
          |> Enum.with_index()
          |> Enum.map(fn {spec, ax} ->
            td = SymDim.to_mojo_int(Enum.at(out_dims, ax))
            sd = SymDim.to_mojo_int(Enum.at(slice_dims, ax))
            max_s = "max(0, #{td} - #{sd})"

            case spec do
              {:static, v} ->
                "        var _ps_#{ax} = min(max(#{SymDim.to_mojo_int(v)}, 0), #{max_s})"

              {:dynamic, sid} ->
                st_type = Map.fetch!(st.dyn_start_types, sid)
                clamped = Ops.emit_clamped_index("b_s_#{sid}[unsafe_offset=0]", st_type, max_s)
                "        var _ps_#{ax} = #{clamped}"
            end
          end)

        coord_decls =
          Enum.map(0..(rank - 1)//1, fn ax ->
            c = Ops.coord_expr("_o", ax, out_dims, out_strides)
            "        var _c_#{ax} = #{c}"
          end)

        in_cond =
          Enum.map_join(0..(rank - 1)//1, " and ", fn ax ->
            sd = SymDim.to_mojo_int(Enum.at(slice_dims, ax))
            "(_c_#{ax} >= _ps_#{ax} and _c_#{ax} < _ps_#{ax} + #{sd})"
          end)

        sl_terms =
          Enum.map(0..(rank - 1)//1, fn ax ->
            ss = Enum.at(slice_strides, ax)
            diff = "(_c_#{ax} - _ps_#{ax})"
            if SymDim.static_eq?(ss, 1), do: diff, else: "#{diff} * #{SymDim.to_mojo_int(ss)}"
          end)

        sl_expr = Enum.join(sl_terms, " + ")

        ([
           "    var _o = Int(block_idx.x * block_dim.x + thread_idx.x)",
           "    if _o < #{SymDim.to_mojo_int(st.size)}:"
         ] ++
           start_decls ++
           coord_decls ++
           [
             "        if #{in_cond}:",
             "            b_out[unsafe_offset=_o] = b_slice[unsafe_offset=#{sl_expr}]",
             "        else:",
             "            b_out[unsafe_offset=_o] = b_target[unsafe_offset=_o]"
           ])
        |> Enum.join("\n")
      end

    dyn_params =
      Enum.map(st.dyn_start_ids, fn sid ->
        ssc = Types.mojo_scalar(Map.fetch!(st.dyn_start_types, sid))
        "    b_s_#{sid}: Pointer[#{ssc}, MutAnyOrigin],"
      end)

    dyn_args = Enum.map(st.dyn_start_ids, &"d_#{&1}")

    {params, call_args} =
      with_dim_params(
        [
          "    b_target: Pointer[#{sc}, MutAnyOrigin],",
          "    b_slice: Pointer[#{sc}, MutAnyOrigin],",
          "    b_out: Pointer[#{sc}, MutAnyOrigin],"
        ] ++ dyn_params,
        [
          dev_arg(st.target, st.type),
          dev_arg(st.slice, st.type),
          dev_arg(st.out_node, st.type)
        ] ++ dyn_args,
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

    grid = SymDim.to_mojo_int(SymDim.ceil_div(st.size, @block_1d))

    out_of_place_launch =
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=#{@block_1d})"
      |> guard_launch([st.size])

    slice_size = Types.shape_size(st.slice_shape)

    {inplace_kernel, launch} =
      cond do
        rank == 0 ->
          {nil, out_of_place_launch}

        SymDim.static_eq?(slice_size, 0) ->
          guarded =
            "        if Int(d_#{st.out_node}.unsafe_ptr()) != Int(d_#{st.target}.unsafe_ptr()):\n" <>
              indent_gpu_block(out_of_place_launch, "    ")

          {nil, guarded}

        true ->
          ip_kname = "_gpu_stage_#{st.id}_inplace"

          split_ax =
            0..(rank - 1)//1
            |> Enum.reverse()
            |> Enum.find(0, fn ax ->
              Enum.at(slice_dims, ax) != Enum.at(out_dims, ax)
            end)

          inner_dims = Enum.drop(slice_dims, split_ax)
          outer_dims = Enum.take(slice_dims, split_ax)
          inner_size = Enum.reduce(inner_dims, 1, &SymDim.mul(&2, &1))
          outer_rows = Enum.reduce(outer_dims, 1, &SymDim.mul(&2, &1))

          slab_vec4_cols =
            if not Types.complex_type?(st.type) and SymDim.divisible_by?(inner_size, @vec_width) do
              case SymDim.div_exact(inner_size, @vec_width) do
                {:ok, n_vecs} -> n_vecs
                :error -> nil
              end
            else
              nil
            end

          use_slab? =
            SymDim.static_eq?(outer_rows, 1) or
              slab_vec4_cols != nil or
              not SymDim.static_int?(inner_size) or
              inner_size >= 16

          {ip_body, ip_grid, ip_tpb, ip_guards} =
            if use_slab? do
              col_items = if slab_vec4_cols != nil, do: slab_vec4_cols, else: inner_size

              tpb =
                if SymDim.static_int?(col_items) and col_items > 0 do
                  min(@block_1d, max(32, next_pow2(col_items)))
                else
                  @block_1d
                end

              grid_x = SymDim.to_mojo_int(SymDim.ceil_div(col_items, tpb))
              inner_e = SymDim.to_mojo_int(inner_size)

              col_decl =
                if slab_vec4_cols != nil,
                  do:
                    "    var _col = Int(block_idx.x * block_dim.x + thread_idx.x) * #{@vec_width}",
                  else: "    var _col = Int(block_idx.x * block_dim.x + thread_idx.x)"

              {ip_sdecls, ip_svals} =
                0..split_ax//1
                |> Enum.map(fn ax ->
                  od = Enum.at(out_dims, ax)
                  sd = Enum.at(slice_dims, ax)
                  spec = Enum.at(st.starts, ax)

                  cond do
                    sd == od or spec == {:static, 0} ->
                      {nil, :zero}

                    true ->
                      td_e = SymDim.to_mojo_int(od)
                      sd_e = SymDim.to_mojo_int(sd)
                      max_s = "max(0, #{td_e} - #{sd_e})"
                      var = "_ps_#{ax}"

                      decl =
                        case spec do
                          {:static, v} ->
                            "        var #{var} = min(max(#{SymDim.to_mojo_int(v)}, 0), #{max_s})"

                          {:dynamic, sid} ->
                            st_type = Map.fetch!(st.dyn_start_types, sid)

                            clamped =
                              Ops.emit_clamped_index(
                                "b_s_#{sid}[unsafe_offset=0]",
                                st_type,
                                max_s
                              )

                            "        var #{var} = #{clamped}"
                        end

                      {decl, {:var, var}}
                  end
                end)
                |> Enum.unzip()

              decls = Enum.reject(ip_sdecls, &is_nil/1)

              dst_aligned_vec4? =
                slab_vec4_cols != nil and
                  Enum.all?(0..split_ax//1, fn ax ->
                    os = Enum.at(out_strides, ax)
                    val = Enum.at(ip_svals, ax)
                    sd = Enum.at(slice_dims, ax)

                    SymDim.divisible_by?(os, @vec_width) or
                      (val == :zero and (ax == split_ax or SymDim.static_eq?(sd, 1)))
                  end)

              emit_ip_copy = fn dst_off, src_off, ind ->
                cond do
                  dst_aligned_vec4? ->
                    "#{ind}b_out.unsafe_store[width=#{@vec_width}](#{dst_off}, b_slice.unsafe_load[width=#{@vec_width}](#{src_off}))"

                  slab_vec4_cols != nil ->
                    load_e = emit_vec_load("b_slice", src_off, st.type, @vec_width)
                    "#{ind}#{emit_vec_store("b_out", dst_off, load_e, st.type, @vec_width)}"

                  true ->
                    "#{ind}b_out[unsafe_offset=#{dst_off}] = b_slice[unsafe_offset=#{src_off}]"
                end
              end

              if SymDim.static_eq?(outer_rows, 1) do
                base_terms =
                  0..split_ax//1
                  |> Enum.flat_map(fn ax ->
                    os = Enum.at(out_strides, ax)

                    case Enum.at(ip_svals, ax) do
                      :zero ->
                        []

                      {:var, var} ->
                        if SymDim.static_eq?(os, 1),
                          do: [var],
                          else: ["(#{var}) * #{SymDim.to_mojo_int(os)}"]
                    end
                  end)

                {base_lines, dst_off} =
                  case base_terms do
                    [] ->
                      {[], "_col"}

                    terms ->
                      {["        var _tbase = #{Enum.join(terms, " + ")}"], "_tbase + _col"}
                  end

                b =
                  ([col_decl, "    if _col < #{inner_e}:"] ++
                     decls ++ base_lines ++ [emit_ip_copy.(dst_off, "_col", "        ")])
                  |> Enum.join("\n")

                {b, grid_x, tpb, [inner_size]}
              else
                outer_strides_sl = Types.row_major_strides(List.to_tuple(outer_dims))
                rows_e = SymDim.to_mojo_int(outer_rows)
                split_os = Enum.at(out_strides, split_ax)

                split_off_expr =
                  case Enum.at(ip_svals, split_ax) do
                    :zero ->
                      nil

                    {:var, var} ->
                      if SymDim.static_eq?(split_os, 1),
                        do: var,
                        else: "(#{var}) * #{SymDim.to_mojo_int(split_os)}"
                  end

                split_decl =
                  if split_off_expr != nil,
                    do: ["        var _koff = #{split_off_expr}"],
                    else: []

                row_dst_terms =
                  0..(split_ax - 1)//1
                  |> Enum.flat_map(fn ax ->
                    c = Ops.coord_expr("_row", ax, outer_dims, outer_strides_sl)
                    os = Enum.at(out_strides, ax)

                    coord =
                      case Enum.at(ip_svals, ax) do
                        :zero ->
                          if c == "0", do: nil, else: c

                        {:var, var} ->
                          if c == "0", do: var, else: "(#{var} + (#{c}))"
                      end

                    case coord do
                      nil ->
                        []

                      expr ->
                        if SymDim.static_eq?(os, 1),
                          do: [expr],
                          else: ["(#{expr}) * #{SymDim.to_mojo_int(os)}"]
                    end
                  end)

                row_dst_expr =
                  case row_dst_terms do
                    [] -> "0"
                    terms -> Enum.join(terms, " + ")
                  end

                dst_off =
                  if split_off_expr != nil,
                    do: "_rdst + _koff + _col",
                    else: "_rdst + _col"

                if SymDim.static_int?(outer_rows) and outer_rows <= 65_535 do
                  b =
                    ([col_decl, "    if _col < #{inner_e}:"] ++
                       decls ++
                       split_decl ++
                       [
                         "        var _row = Int(block_idx.y)",
                         "        var _rdst = #{row_dst_expr}",
                         emit_ip_copy.(dst_off, "_row * #{inner_e} + _col", "        ")
                       ])
                    |> Enum.join("\n")

                  {b, "(#{grid_x}, #{outer_rows})", tpb, [outer_rows, inner_size]}
                else
                  grid_y =
                    if SymDim.static_int?(outer_rows),
                      do: "65535",
                      else: "min(#{rows_e}, 65535)"

                  b =
                    ([col_decl, "    if _col < #{inner_e}:"] ++
                       decls ++
                       split_decl ++
                       [
                         "        var _row = Int(block_idx.y)",
                         "        var _ystride = Int(grid_dim.y)",
                         "        while _row < #{rows_e}:",
                         "            var _rdst = #{row_dst_expr}",
                         emit_ip_copy.(dst_off, "_row * #{inner_e} + _col", "            "),
                         "            _row += _ystride"
                       ])
                    |> Enum.join("\n")

                  {b, "(#{grid_x}, #{grid_y})", tpb, [outer_rows, inner_size]}
                end
              end
            else
              last_ax = rank - 1
              last_sl_dim = Enum.at(slice_dims, last_ax)
              last_out_dim = Enum.at(out_dims, last_ax)

              last_start_zero? =
                Enum.at(st.starts, last_ax) == {:static, 0} or last_sl_dim == last_out_dim

              ip_vec4_vecs =
                if not Types.complex_type?(st.type) and
                     last_start_zero? and
                     SymDim.divisible_by?(last_sl_dim, @vec_width) and
                     SymDim.divisible_by?(last_out_dim, @vec_width) do
                  case SymDim.div_exact(slice_size, @vec_width) do
                    {:ok, n_vecs} -> n_vecs
                    :error -> nil
                  end
                else
                  nil
                end

              ip_start_decls =
                st.starts
                |> Enum.with_index()
                |> Enum.map(fn {spec, ax} ->
                  td = SymDim.to_mojo_int(Enum.at(out_dims, ax))
                  sd = SymDim.to_mojo_int(Enum.at(slice_dims, ax))
                  max_s = "max(0, #{td} - #{sd})"

                  case spec do
                    {:static, v} ->
                      "        var _ps_#{ax} = min(max(#{SymDim.to_mojo_int(v)}, 0), #{max_s})"

                    {:dynamic, sid} ->
                      st_type = Map.fetch!(st.dyn_start_types, sid)

                      clamped =
                        Ops.emit_clamped_index("b_s_#{sid}[unsafe_offset=0]", st_type, max_s)

                      "        var _ps_#{ax} = #{clamped}"
                  end
                end)

              ip_coord_decls =
                Enum.map(0..(rank - 1)//1, fn ax ->
                  c = Ops.coord_expr("_s", ax, slice_dims, slice_strides)
                  "        var _sc_#{ax} = #{c}"
                end)

              dst_terms =
                Enum.map(0..(rank - 1)//1, fn ax ->
                  os = Enum.at(out_strides, ax)
                  coord = "(_ps_#{ax} + _sc_#{ax})"

                  if SymDim.static_eq?(os, 1),
                    do: coord,
                    else: "#{coord} * #{SymDim.to_mojo_int(os)}"
                end)

              dst_expr = Enum.join(dst_terms, " + ")

              {ip_idx_stmt, ip_copy_stmt, ip_work_items} =
                if ip_vec4_vecs != nil do
                  {
                    "    var _s = Int(block_idx.x * block_dim.x + thread_idx.x) * #{@vec_width}",
                    "        b_out.unsafe_store[width=#{@vec_width}](#{dst_expr}, b_slice.unsafe_load[width=#{@vec_width}](_s))",
                    ip_vec4_vecs
                  }
                else
                  {
                    "    var _s = Int(block_idx.x * block_dim.x + thread_idx.x)",
                    "        b_out[unsafe_offset=#{dst_expr}] = b_slice[unsafe_offset=_s]",
                    slice_size
                  }
                end

              b =
                ([
                   ip_idx_stmt,
                   "    if _s < #{SymDim.to_mojo_int(slice_size)}:"
                 ] ++
                   ip_start_decls ++
                   ip_coord_decls ++
                   [ip_copy_stmt])
                |> Enum.join("\n")

              {b, SymDim.to_mojo_int(SymDim.ceil_div(ip_work_items, @block_1d)), @block_1d,
               [slice_size]}
            end

          {ip_params, ip_call_args} =
            with_dim_params(
              [
                "    b_slice: Pointer[#{sc}, MutAnyOrigin],",
                "    b_out: Pointer[#{sc}, MutAnyOrigin],"
              ] ++ dyn_params,
              [
                dev_arg(st.slice, st.type),
                dev_arg(st.out_node, st.type)
              ] ++ dyn_args,
              ip_body
            )

          ip_kernel =
            """
            def #{ip_kname}(
            #{Enum.join(ip_params, "\n")}
            ):
            #{ip_body}
            """
            |> String.trim_trailing()

          ip_launch =
            "        ctx[].enqueue_function[#{ip_kname}](#{Enum.join(ip_call_args, ", ")}, grid_dim=#{ip_grid}, block_dim=#{ip_tpb})"
            |> guard_launch(ip_guards)

          branched =
            """
                    if Int(d_#{st.out_node}.unsafe_ptr()) == Int(d_#{st.target}.unsafe_ptr()):
            #{indent_gpu_block(ip_launch, "    ")}
                    else:
            #{indent_gpu_block(out_of_place_launch, "    ")}
            """
            |> String.trim_trailing()

          {ip_kernel, branched}
      end

    kernels =
      [kernel, inplace_kernel]
      |> Enum.reject(&is_nil/1)
      |> Enum.join("\n\n")

    {kernels, launch}
  end

  defp emit_gpu_reverse(st) do
    kname = "_gpu_stage_#{st.id}"
    sc = Types.mojo_scalar(st.type)
    dims = Tuple.to_list(st.out_shape)
    strides = Types.row_major_strides(st.out_shape)
    rev_set = MapSet.new(st.axes)

    src_terms =
      dims
      |> Enum.with_index()
      |> Enum.map(fn {d, ax} ->
        c = Ops.coord_expr("_o", ax, dims, strides)

        coord =
          if MapSet.member?(rev_set, ax), do: "(#{SymDim.to_mojo_int(d)} - 1 - (#{c}))", else: c

        s = Enum.at(strides, ax)
        if SymDim.static_eq?(s, 1), do: coord, else: "(#{coord}) * #{SymDim.to_mojo_int(s)}"
      end)

    src_expr = if src_terms == [], do: "0", else: Enum.join(src_terms, " + ")

    body =
      """
          var _o = Int(block_idx.x * block_dim.x + thread_idx.x)
          if _o < #{SymDim.to_mojo_int(st.size)}:
              b_out[unsafe_offset=_o] = b_in[unsafe_offset=#{src_expr}]
      """
      |> String.trim_trailing()

    {params, call_args} =
      with_dim_params(
        [
          "    b_in: Pointer[#{sc}, MutAnyOrigin],",
          "    b_out: Pointer[#{sc}, MutAnyOrigin],"
        ],
        [dev_arg(st.input, st.type), dev_arg(st.out_node, st.type)],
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

    grid = SymDim.to_mojo_int(SymDim.ceil_div(st.size, @block_1d))

    launch =
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=#{@block_1d})"
      |> guard_launch([st.size])

    {kernel, launch}
  end

  defp emit_gpu_pad(st) do
    kname = "_gpu_stage_#{st.id}"
    sc = Types.mojo_scalar(st.type)
    out_dims = Tuple.to_list(st.out_shape)
    in_dims = Tuple.to_list(st.input_shape)
    out_strides = Types.row_major_strides(st.out_shape)
    in_strides = Types.row_major_strides(st.input_shape)
    rank = length(out_dims)

    body =
      if rank == 0 do
        """
            var _o = Int(block_idx.x * block_dim.x + thread_idx.x)
            if _o == 0:
                b_out[unsafe_offset=0] = b_in[unsafe_offset=0]
        """
        |> String.trim_trailing()
      else
        axis_lines =
          st.padding_config
          |> Enum.with_index()
          |> Enum.flat_map(fn {{low, _high, interior}, ax} ->
            c = Ops.coord_expr("_o", ax, out_dims, out_strides)
            in_d = SymDim.to_mojo_int(Enum.at(in_dims, ax))
            in_s = SymDim.to_mojo_int(Enum.at(in_strides, ax))

            if interior == 0 do
              [
                "        var _pd_#{ax} = (#{c}) - (#{low})",
                "        if _pd_#{ax} < 0 or _pd_#{ax} >= #{in_d}:",
                "            _in_bounds = False",
                "        else:",
                "            _src_flat += _pd_#{ax} * #{in_s}"
              ]
            else
              step = interior + 1

              [
                "        var _pd_#{ax} = (#{c}) - (#{low})",
                "        if _pd_#{ax} < 0 or (_pd_#{ax} % #{step}) != 0 or (_pd_#{ax} // #{step}) >= #{in_d}:",
                "            _in_bounds = False",
                "        else:",
                "            _src_flat += (_pd_#{ax} // #{step}) * #{in_s}"
              ]
            end
          end)

        ([
           "    var _o = Int(block_idx.x * block_dim.x + thread_idx.x)",
           "    if _o < #{SymDim.to_mojo_int(st.size)}:",
           "        var _in_bounds = True",
           "        var _src_flat = 0"
         ] ++
           axis_lines ++
           [
             "        if _in_bounds:",
             "            b_out[unsafe_offset=_o] = b_in[unsafe_offset=_src_flat]",
             "        else:",
             "            b_out[unsafe_offset=_o] = b_pad[unsafe_offset=0]"
           ])
        |> Enum.join("\n")
      end

    {params, call_args} =
      with_dim_params(
        [
          "    b_in: Pointer[#{sc}, MutAnyOrigin],",
          "    b_pad: Pointer[#{sc}, MutAnyOrigin],",
          "    b_out: Pointer[#{sc}, MutAnyOrigin],"
        ],
        [
          dev_arg(st.input, st.type),
          dev_arg(st.pad_value, st.type),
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

    grid = SymDim.to_mojo_int(SymDim.ceil_div(st.size, @block_1d))

    launch =
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=#{@block_1d})"
      |> guard_launch([st.size])

    {kernel, launch}
  end

  defp emit_gpu_gather(st) do
    kname = "_gpu_stage_#{st.id}"
    sc = Types.mojo_scalar(st.type)
    idx_sc = Types.mojo_scalar(st.indices_type)
    in_dims = Tuple.to_list(st.input_shape)
    in_strides = Types.row_major_strides(st.input_shape)
    k = length(st.axes)
    rem_axes = Enum.to_list(0..(length(in_dims) - 1)//1) -- st.axes
    rem_dims = Enum.map(rem_axes, &Enum.at(in_dims, &1))
    rem_strides = Types.row_major_strides(List.to_tuple(rem_dims))
    slice_elems = Types.shape_size(List.to_tuple(rem_dims))

    batch_expr =
      if SymDim.static_eq?(slice_elems, 1),
        do: "_o",
        else: "_o // #{SymDim.to_mojo_int(slice_elems)}"

    rem_expr =
      if rem_axes == [],
        do: nil,
        else: "_o % #{SymDim.to_mojo_int(slice_elems)}"

    idx_lines =
      st.axes
      |> Enum.with_index()
      |> Enum.map(fn {ax, j} ->
        in_d = SymDim.to_mojo_int(Enum.at(in_dims, ax))
        in_s = SymDim.to_mojo_int(Enum.at(in_strides, ax))

        clamped =
          Ops.emit_clamped_index(
            "b_idx[unsafe_offset=_batch * #{k} + #{j}]",
            st.indices_type,
            "max(0, #{in_d} - 1)"
          )

        "        var _gi_#{j} = #{clamped}\n        _src_flat += _gi_#{j} * #{in_s}"
      end)

    rem_lines =
      rem_axes
      |> Enum.with_index()
      |> Enum.map(fn {ax, r_pos} ->
        c = Ops.coord_expr("_rem", r_pos, rem_dims, rem_strides)
        in_s = Enum.at(in_strides, ax)

        if SymDim.static_eq?(in_s, 1),
          do: "        _src_flat += #{c}",
          else: "        _src_flat += (#{c}) * #{SymDim.to_mojo_int(in_s)}"
      end)

    body =
      ([
         "    var _o = Int(block_idx.x * block_dim.x + thread_idx.x)",
         "    if _o < #{SymDim.to_mojo_int(st.size)}:",
         "        var _batch = #{batch_expr}",
         if(rem_expr, do: "        var _rem = #{rem_expr}"),
         "        var _src_flat = 0"
       ] ++
         idx_lines ++
         rem_lines ++
         ["        b_out[unsafe_offset=_o] = b_in[unsafe_offset=_src_flat]"])
      |> Enum.reject(&is_nil/1)
      |> Enum.join("\n")

    {params, call_args} =
      with_dim_params(
        [
          "    b_in: Pointer[#{sc}, MutAnyOrigin],",
          "    b_idx: Pointer[#{idx_sc}, MutAnyOrigin],",
          "    b_out: Pointer[#{sc}, MutAnyOrigin],"
        ],
        [dev_arg(st.input, st.type), "d_#{st.indices}", dev_arg(st.out_node, st.type)],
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

    grid = SymDim.to_mojo_int(SymDim.ceil_div(st.size, @block_1d))

    launch =
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=#{@block_1d})"
      |> guard_launch([st.size])

    {kernel, launch}
  end

  defp emit_gpu_indexed_scatter(st, scratch) do
    copy_kname = "_gpu_stage_#{st.id}_copy"
    scat_kname = "_gpu_stage_#{st.id}_scat"
    sc = Types.mojo_scalar(st.type)
    idx_sc = Types.mojo_scalar(st.indices_type)
    out_dims = Tuple.to_list(st.out_shape)
    out_strides = Types.row_major_strides(st.out_shape)
    k = length(st.axes)
    n_updates = elem(st.indices_shape, 0)
    rem_axes = Enum.to_list(0..(length(out_dims) - 1)//1) -- st.axes
    rem_dims = Enum.map(rem_axes, &Enum.at(out_dims, &1))
    rem_strides = Types.row_major_strides(List.to_tuple(rem_dims))
    slice_elems = Types.shape_size(List.to_tuple(rem_dims))
    total_updates = SymDim.mul(n_updates, slice_elems)

    f32_atomic? = st.op == :indexed_add and scatter_f32_atomic?(st.type)
    c64_atomic? = st.op == :indexed_add and st.type == {:c, 64}
    acc_sc = if f32_atomic?, do: "Float32", else: sc
    acc_buf = if f32_atomic?, do: "_sacc_#{st.id}", else: dev_arg(st.out_node, st.type)

    acc_bind =
      if f32_atomic? do
        acc_off = SymDim.to_mojo_int(Map.fetch!(scratch.scatter_offsets, st.id))
        cnt = SymDim.to_mojo_int(SymDim.max_one(st.size))

        "        var #{acc_buf} = DeviceBuffer[DType.float32](ctx[], _sptr.unsafe_offset(#{acc_off}).unsafe_bitcast[Float32](), #{cnt}, owning=False)"
      else
        nil
      end

    copy_val =
      if f32_atomic?,
        do: "Float32(b_target[unsafe_offset=_o])",
        else: "b_target[unsafe_offset=_o]"

    copy_body =
      """
          var _o = Int(block_idx.x * block_dim.x + thread_idx.x)
          if _o < #{SymDim.to_mojo_int(st.size)}:
              b_out[unsafe_offset=_o] = #{copy_val}
      """
      |> String.trim_trailing()

    {copy_params, copy_args} =
      with_dim_params(
        [
          "    b_target: Pointer[#{sc}, MutAnyOrigin],",
          "    b_out: Pointer[#{acc_sc}, MutAnyOrigin],"
        ],
        [dev_arg(st.target, st.type), acc_buf],
        copy_body
      )

    copy_kernel =
      """
      def #{copy_kname}(
      #{Enum.join(copy_params, "\n")}
      ):
      #{copy_body}
      """
      |> String.trim_trailing()

    copy_grid = SymDim.to_mojo_int(SymDim.ceil_div(st.size, @block_1d))

    copy_launch_raw =
      "        ctx[].enqueue_function[#{copy_kname}](#{Enum.join(copy_args, ", ")}, grid_dim=#{copy_grid}, block_dim=#{@block_1d})"
      |> guard_launch([st.size])

    copy_launch =
      if f32_atomic? do
        copy_launch_raw
      else
        "        if Int(d_#{st.out_node}.unsafe_ptr()) != Int(d_#{st.target}.unsafe_ptr()):\n" <>
          indent_gpu_block(copy_launch_raw, "    ")
      end

    rem_terms =
      rem_axes
      |> Enum.with_index()
      |> Enum.map(fn {ax, r_pos} ->
        c = Ops.coord_expr("_r", r_pos, rem_dims, rem_strides)
        s = Enum.at(out_strides, ax)
        if SymDim.static_eq?(s, 1), do: c, else: "(#{c}) * #{SymDim.to_mojo_int(s)}"
      end)

    rem_off = if rem_terms == [], do: "0", else: Enum.join(rem_terms, " + ")

    use_atomic? =
      st.op == :indexed_add and
        (st.type in [{:f, 32}, {:s, 32}, {:u, 32}] or f32_atomic? or c64_atomic?)

    atomic_upd_val =
      if f32_atomic?, do: "Float32(b_upd[unsafe_offset=_t])", else: "b_upd[unsafe_offset=_t]"

    {scat_body, scat_grid, scat_guards} =
      if use_atomic? do
        u_expr =
          if SymDim.static_eq?(slice_elems, 1),
            do: "_t",
            else: "_t // #{SymDim.to_mojo_int(slice_elems)}"

        r_expr =
          if SymDim.static_eq?(slice_elems, 1),
            do: "0",
            else: "_t % #{SymDim.to_mojo_int(slice_elems)}"

        idx_lines =
          st.axes
          |> Enum.with_index()
          |> Enum.flat_map(fn {ax, j} ->
            out_d = SymDim.to_mojo_int(Enum.at(out_dims, ax))
            out_s = SymDim.to_mojo_int(Enum.at(out_strides, ax))

            {decl, oob_cond} =
              Ops.emit_scatter_index_guard(
                "b_idx[unsafe_offset=_u * #{k} + #{j}]",
                st.indices_type,
                out_d,
                "_si_#{j}",
                "        "
              )

            [
              "        #{decl}",
              "        if #{oob_cond}:",
              "            _ok = False",
              "        else:",
              "            _base += _si_#{j} * #{out_s}"
            ]
          end)

        atomic_lines =
          if c64_atomic? do
            [
              "        if _ok:",
              "            var _dst = _base + #{rem_off}",
              "            var _uv = b_upd[unsafe_offset=_t]",
              "            _ = Atomic.fetch_add(b_out.unsafe_offset(_dst * 2), _uv.re)",
              "            _ = Atomic.fetch_add(b_out.unsafe_offset(_dst * 2 + 1), _uv.im)"
            ]
          else
            [
              "        if _ok:",
              "            var _dst = _base + #{rem_off}",
              "            _ = Atomic.fetch_add(b_out.unsafe_offset(_dst), #{atomic_upd_val})"
            ]
          end

        body =
          ([
             "    var _t = Int(block_idx.x * block_dim.x + thread_idx.x)",
             "    if _t < #{SymDim.to_mojo_int(total_updates)}:",
             "        var _u = #{u_expr}",
             "        var _r = #{r_expr}",
             "        var _ok = True",
             "        var _base = 0"
           ] ++
             idx_lines ++
             atomic_lines)
          |> Enum.join("\n")

        {body, SymDim.to_mojo_int(SymDim.ceil_div(total_updates, @block_1d)), [total_updates]}
      else
        idx_lines =
          st.axes
          |> Enum.with_index()
          |> Enum.flat_map(fn {ax, j} ->
            out_d = SymDim.to_mojo_int(Enum.at(out_dims, ax))
            out_s = SymDim.to_mojo_int(Enum.at(out_strides, ax))

            {decl, oob_cond} =
              Ops.emit_scatter_index_guard(
                "b_idx[unsafe_offset=_u * #{k} + #{j}]",
                st.indices_type,
                out_d,
                "_si_#{j}",
                "            "
              )

            [
              "            #{decl}",
              "            if #{oob_cond}:",
              "                _ok = False",
              "            else:",
              "                _base += _si_#{j} * #{out_s}"
            ]
          end)

        upd_idx =
          if SymDim.static_eq?(slice_elems, 1),
            do: "_u",
            else: "_u * #{SymDim.to_mojo_int(slice_elems)} + _r"

        write_stmt =
          case st.op do
            :indexed_add ->
              if Types.fp8_type?(st.type) do
                sum_e =
                  "(#{Types.to_compute("b_out[unsafe_offset=_base + _rem_off]", st.type)} + #{Types.to_compute("b_upd[unsafe_offset=#{upd_idx}]", st.type)})"

                "                b_out[unsafe_offset=_base + _rem_off] = #{Types.from_compute(sum_e, st.type)}"
              else
                "                b_out[unsafe_offset=_base + _rem_off] = b_out[unsafe_offset=_base + _rem_off] + b_upd[unsafe_offset=#{upd_idx}]"
              end

            :indexed_put ->
              "                b_out[unsafe_offset=_base + _rem_off] = b_upd[unsafe_offset=#{upd_idx}]"
          end

        body =
          ([
             "    var _r = Int(block_idx.x * block_dim.x + thread_idx.x)",
             "    if _r < #{SymDim.to_mojo_int(slice_elems)}:",
             "        var _rem_off = #{rem_off}",
             "        for _u in range(#{SymDim.to_mojo_int(n_updates)}):",
             "            var _ok = True",
             "            var _base = 0"
           ] ++
             idx_lines ++
             [
               "            if _ok:",
               write_stmt
             ])
          |> Enum.join("\n")

        {body, SymDim.to_mojo_int(SymDim.ceil_div(slice_elems, @block_1d)),
         [n_updates, slice_elems]}
      end

    scat_out_sc = if c64_atomic?, do: "Float32", else: acc_sc
    scat_out_arg = if c64_atomic?, do: "d_#{st.out_node}", else: acc_buf

    {scat_params, scat_args} =
      with_dim_params(
        [
          "    b_idx: Pointer[#{idx_sc}, MutAnyOrigin],",
          "    b_upd: Pointer[#{sc}, MutAnyOrigin],",
          "    b_out: Pointer[#{scat_out_sc}, MutAnyOrigin],"
        ],
        ["d_#{st.indices}", dev_arg(st.updates, st.type), scat_out_arg],
        scat_body
      )

    scat_kernel =
      """
      def #{scat_kname}(
      #{Enum.join(scat_params, "\n")}
      ):
      #{scat_body}
      """
      |> String.trim_trailing()

    scat_launch =
      "        ctx[].enqueue_function[#{scat_kname}](#{Enum.join(scat_args, ", ")}, grid_dim=#{scat_grid}, block_dim=#{@block_1d})"
      |> guard_launch(scat_guards)

    {cast_kernel, cast_launch} =
      if f32_atomic? do
        emit_gpu_scatter_f32_cast_back(st.id, st.size, sc, acc_buf, dev_arg(st.out_node, st.type))
      else
        {nil, nil}
      end

    kernels =
      [copy_kernel, scat_kernel, cast_kernel] |> Enum.reject(&is_nil/1) |> Enum.join("\n\n")

    launches =
      [acc_bind, copy_launch, scat_launch, cast_launch]
      |> Enum.reject(&is_nil/1)
      |> Enum.join("\n")

    {kernels, launches}
  end

  defp emit_gpu_concatenate(st) do
    out_strides = Types.row_major_strides(st.out_shape)
    axis = st.axis
    out_sc = Types.mojo_scalar(st.type)

    {pairs, _} =
      st.inputs
      |> Enum.with_index()
      |> Enum.map_reduce(0, fn {inp, part_idx}, axis_offset ->
        kname = "_gpu_stage_#{st.id}_p#{part_idx}"
        in_dims = Tuple.to_list(inp.shape)
        in_strides = Types.row_major_strides(inp.shape)
        in_size = Types.shape_size(inp.shape)
        axis_len = Enum.at(in_dims, axis)
        in_sc = Types.mojo_scalar(inp.type)

        dst_terms =
          Enum.with_index(in_dims, fn _d, ax ->
            c = Ops.coord_expr("_i", ax, in_dims, in_strides)

            shifted =
              if ax == axis and not SymDim.static_eq?(axis_offset, 0),
                do: "(#{c} + #{SymDim.to_mojo_int(axis_offset)})",
                else: c

            os = Enum.at(out_strides, ax)

            if SymDim.static_eq?(os, 1),
              do: shifted,
              else: "(#{shifted}) * #{SymDim.to_mojo_int(os)}"
          end)

        dst_expr = if dst_terms == [], do: "0", else: Enum.join(dst_terms, " + ")
        val_expr = Types.cast_expr("b_in[unsafe_offset=_i]", inp.type, st.type)

        body =
          """
              var _i = Int(block_idx.x * block_dim.x + thread_idx.x)
              if _i < #{SymDim.to_mojo_int(in_size)}:
                  b_out[unsafe_offset=#{dst_expr}] = #{val_expr}
          """
          |> String.trim_trailing()

        {params, call_args} =
          with_dim_params(
            [
              "    b_in: Pointer[#{in_sc}, MutAnyOrigin],",
              "    b_out: Pointer[#{out_sc}, MutAnyOrigin],"
            ],
            [dev_arg(inp.id, inp.type), dev_arg(st.out_node, st.type)],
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

        grid = SymDim.to_mojo_int(SymDim.ceil_div(in_size, @block_1d))

        launch =
          "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=#{@block_1d})"
          |> guard_launch([in_size])

        {{kernel, launch}, SymDim.add(axis_offset, axis_len)}
      end)

    {ks, ls} = Enum.unzip(pairs)
    {Enum.join(ks, "\n\n"), Enum.join(ls, "\n")}
  end

  ## Fused Block-Parallel GPU RMSNorm / L2Norm & Masked Softmax Kernels

  defp vec_align(type, width) do
    min(16, width * Types.byte_width(type))
  end

  defp emit_vec_load(ptr, offset_expr, type, width) do
    "_dfm_load_vec[#{Types.mojo_dtype(type)}, #{width}, #{vec_align(type, width)}](#{ptr}, #{offset_expr})"
  end

  defp emit_vec_store(ptr, offset_expr, val_expr, type, width) do
    "_dfm_store_vec[#{Types.mojo_dtype(type)}, #{width}, #{vec_align(type, width)}](#{ptr}, #{offset_expr}, #{val_expr})"
  end

  defp emit_gpu_device_barrier_helper do
    """
    @always_inline
    def _dfm_gpu_device_barrier():
        comptime if is_apple_gpu():
            fence()
            barrier()
            fence()
        else:
            barrier()
    """
    |> String.trim_trailing()
  end

  defp emit_gpu_aligned_vec_io_helpers do
    """
    @always_inline
    def _dfm_load_vec[
        T: DType,
        W: Int,
        ALN: Int,
    ](p: Pointer[Scalar[T], MutAnyOrigin], off: Int) -> SIMD[T, W]:
        comptime if (#{arch_is_apple_expr()}) or W <= 1 or ALN <= 1 or (ALN & (ALN - 1)) != 0:
            return p.unsafe_load[width=W](off)
        else:
            if (Int(p.unsafe_offset(off)) & (ALN - 1)) == 0:
                return p.unsafe_load[width=W, alignment=ALN](off)
            return p.unsafe_load[width=W](off)

    @always_inline
    def _dfm_store_vec[
        T: DType,
        W: Int,
        ALN: Int,
    ](p: Pointer[Scalar[T], MutAnyOrigin], off: Int, val: SIMD[T, W]):
        comptime if (#{arch_is_apple_expr()}) or W <= 1 or ALN <= 1 or (ALN & (ALN - 1)) != 0:
            p.unsafe_store[width=W](off, val)
        else:
            if (Int(p.unsafe_offset(off)) & (ALN - 1)) == 0:
                p.unsafe_store[width=W, alignment=ALN](off, val)
            else:
                p.unsafe_store[width=W](off, val)
    """
    |> String.trim_trailing()
  end

  defp f32_load_vec4(ptr, offset_expr, {:f, 32}),
    do: emit_vec_load(ptr, offset_expr, {:f, 32}, 4)

  defp f32_load_vec4(ptr, offset_expr, type),
    do: Types.cast_expr(emit_vec_load(ptr, offset_expr, type, 4), type, {:f, 32})

  defp f32_load_scalar(ptr, offset_expr, {:f, 32}),
    do: "#{ptr}[unsafe_offset=#{offset_expr}]"

  defp f32_load_scalar(ptr, offset_expr, type),
    do: Types.cast_expr("#{ptr}[unsafe_offset=#{offset_expr}]", type, {:f, 32})

  defp f32_to_out(expr, {:f, 32}), do: expr
  defp f32_to_out(expr, type), do: Types.cast_expr(expr, {:f, 32}, type)

  defp emit_gpu_rms_norm(st) do
    kname = "_gpu_stage_#{st.id}"
    rows = st.rows
    cols = st.cols
    cols_e = SymDim.to_mojo_int(cols)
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
          "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{SymDim.to_mojo_int(rows)}, block_dim=#{tpb})"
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
          "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{SymDim.to_mojo_int(rows)}, block_dim=#{tpb})"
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
          "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{SymDim.to_mojo_int(rows)}, block_dim=#{tpb})"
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
          "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{SymDim.to_mojo_int(rows)}, block_dim=#{tpb})"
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
          "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{SymDim.to_mojo_int(rows)}, block_dim=#{tpb})"
          |> guard_launch([rows, cols])

        {kernel, launch}
    end
  end

  defp ln_denom_f32_expr({:static, v}), do: Types.format_literal(v, {:f, 32})
  defp ln_denom_f32_expr({:sym, expr}), do: "Float32(#{SymDim.to_mojo_int(expr)})"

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

  defp emit_gpu_layer_norm(st, all_nodes) do
    kname = "_gpu_stage_#{st.id}"
    rows = st.rows
    cols = st.cols
    cols_e = SymDim.to_mojo_int(cols)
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
          "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{SymDim.to_mojo_int(rows)}, block_dim=#{tpb})"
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
          "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{SymDim.to_mojo_int(rows)}, block_dim=#{tpb})"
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
          "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{SymDim.to_mojo_int(rows)}, block_dim=#{tpb})"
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
          "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{SymDim.to_mojo_int(rows)}, block_dim=#{tpb})"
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
          "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{SymDim.to_mojo_int(rows)}, block_dim=#{tpb})"
          |> guard_launch([rows, cols])

        {kernel, launch}
    end
  end

  defp emit_gpu_cross_entropy_soft(st) do
    kname = "_gpu_stage_#{st.id}"
    rows = st.rows
    cols = st.cols
    cols_e = SymDim.to_mojo_int(cols)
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
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{SymDim.to_mojo_int(rows)}, block_dim=#{tpb})"
      |> guard_launch([rows, cols])

    {kernel, launch}
  end

  defp emit_gpu_cross_entropy_idx(st) do
    kname = "_gpu_stage_#{st.id}"
    rows = st.rows
    cols = st.cols
    cols_e = SymDim.to_mojo_int(cols)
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
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{SymDim.to_mojo_int(rows)}, block_dim=#{tpb})"
      |> guard_launch([rows, cols])

    {kernel, launch}
  end

  defp rope_cs_index_spec(outer_dims, cs_shape, cs_axes, row_var) do
    rank = length(outer_dims) + 1
    last_ax = rank - 1
    outer_strides = Types.row_major_strides(List.to_tuple(outer_dims))
    cs_dims = Tuple.to_list(cs_shape)
    cs_strides = Types.row_major_strides(cs_shape)
    axis_to_src = cs_axes |> Enum.with_index() |> Map.new()

    base_terms =
      outer_dims
      |> Enum.with_index()
      |> Enum.flat_map(fn {_od, ax} ->
        case Map.get(axis_to_src, ax) do
          nil ->
            []

          src_ax ->
            cd = Enum.at(cs_dims, src_ax)

            if SymDim.static_eq?(cd, 1) do
              []
            else
              od = Enum.at(outer_dims, ax)
              os = Enum.at(outer_strides, ax)

              coord =
                cond do
                  SymDim.static_eq?(os, 1) and SymDim.static_int?(od) and od > 0 and
                      Bitwise.band(od, od - 1) == 0 ->
                    "(#{row_var} & #{od - 1})"

                  SymDim.static_int?(os) and os > 0 and Bitwise.band(os, os - 1) == 0 and
                    SymDim.static_int?(od) and od > 0 and Bitwise.band(od, od - 1) == 0 ->
                    sh = trunc(:math.log2(os))
                    "((#{row_var} >> #{sh}) & #{od - 1})"

                  true ->
                    Ops.coord_expr(row_var, ax, outer_dims, outer_strides)
                end

              cs_st = Enum.at(cs_strides, src_ax)

              if SymDim.static_eq?(cs_st, 1),
                do: ["(#{coord})"],
                else: ["((#{coord}) * #{SymDim.to_mojo_int(cs_st)})"]
            end
        end
      end)

    base_expr = if base_terms == [], do: "0", else: Enum.join(base_terms, " + ")

    last_unit? =
      case Map.get(axis_to_src, last_ax) do
        nil -> true
        src_ax -> SymDim.static_eq?(Enum.at(cs_dims, src_ax), 1)
      end

    {base_expr, last_unit?}
  end

  defp emit_gpu_rope(%{norm_denom: norm_denom} = st) when norm_denom != nil do
    kname = "_gpu_stage_#{st.id}"
    sc = Types.mojo_scalar(st.type)
    half = st.half
    dim = 2 * half
    rows_e = SymDim.to_mojo_int(st.rows)
    denom_lit = Types.format_literal(norm_denom, {:f, 32})
    eps_lit = Types.format_literal(st.norm_eps, {:f, 32})
    gamma_id = Map.get(st, :norm_gamma)
    scatter_target = Map.get(st, :scatter_target)

    {cos_base_e, cos_last_unit?} =
      rope_cs_index_spec(st.outer_dims, st.cos_shape, st.cos_axes, "_row")

    {sin_base_e, sin_last_unit?} =
      rope_cs_index_spec(st.outer_dims, st.sin_shape, st.sin_axes, "_row")

    {dyn_params, dyn_args, tbase_lines, out_off1, out_off2} =
      if scatter_target != nil do
        out_dims = Tuple.to_list(st.out_shape)
        slice_dims = Tuple.to_list(st.scatter_slice_shape)
        out_strides = Types.row_major_strides(st.out_shape)
        dyn_ids = st.scatter_dyn_start_ids

        d_params =
          Enum.map(dyn_ids, fn sid ->
            ssc = Types.mojo_scalar(Map.fetch!(st.scatter_dyn_start_types, sid))
            "    b_s_#{sid}: Pointer[#{ssc}, MutAnyOrigin],"
          end)

        d_args = Enum.map(dyn_ids, &"d_#{&1}")

        start_terms =
          st.scatter_starts
          |> Enum.with_index()
          |> Enum.flat_map(fn {spec, ax} ->
            td = SymDim.to_mojo_int(Enum.at(out_dims, ax))
            sd = SymDim.to_mojo_int(Enum.at(slice_dims, ax))
            stride = SymDim.to_mojo_int(Enum.at(out_strides, ax))
            max_s = "max(0, #{td} - #{sd})"

            case spec do
              {:static, 0} ->
                []

              {:static, v} ->
                ["min(max(#{SymDim.to_mojo_int(v)}, 0), #{max_s}) * #{stride}"]

              {:dynamic, sid} ->
                st_type = Map.fetch!(st.scatter_dyn_start_types, sid)
                clamped = Ops.emit_clamped_index("b_s_#{sid}[unsafe_offset=0]", st_type, max_s)
                ["(#{clamped}) * #{stride}"]
            end
          end)

        tbase_expr = if start_terms == [], do: "0", else: Enum.join(start_terms, " + ")

        {d_params, d_args, "    var _tbase = #{tbase_expr}\n", "_tbase + _xbase + _c",
         "_tbase + _xbase + #{half} + _c"}
      else
        {[], [], "", "_xbase + _c", "_xbase + #{half} + _c"}
      end

    {base_params, base_args} =
      if gamma_id != nil do
        {[
           "    b_in: Pointer[#{sc}, MutAnyOrigin],",
           "    b_gamma: Pointer[#{sc}, MutAnyOrigin],",
           "    b_cos: Pointer[#{sc}, MutAnyOrigin],",
           "    b_sin: Pointer[#{sc}, MutAnyOrigin],",
           "    b_out: Pointer[#{sc}, MutAnyOrigin],"
         ] ++ dyn_params,
         ["d_#{st.input}", "d_#{gamma_id}", "d_#{st.cos}", "d_#{st.sin}", "d_#{st.out_node}"] ++
           dyn_args}
      else
        {[
           "    b_in: Pointer[#{sc}, MutAnyOrigin],",
           "    b_cos: Pointer[#{sc}, MutAnyOrigin],",
           "    b_sin: Pointer[#{sc}, MutAnyOrigin],",
           "    b_out: Pointer[#{sc}, MutAnyOrigin],"
         ] ++ dyn_params,
         ["d_#{st.input}", "d_#{st.cos}", "d_#{st.sin}", "d_#{st.out_node}"] ++ dyn_args}
      end

    sbase_expr = if sin_base_e == cos_base_e, do: "_cbase", else: sin_base_e

    c1_load =
      if cos_last_unit?,
        do: f32_load_scalar("b_cos", "_cbase", st.type),
        else: f32_load_scalar("b_cos", "_cbase + _c", st.type)

    s1_load =
      if sin_last_unit?,
        do: f32_load_scalar("b_sin", "_sbase", st.type),
        else: f32_load_scalar("b_sin", "_sbase + _c", st.type)

    c2_load =
      if st.cs_full? and not cos_last_unit?,
        do: f32_load_scalar("b_cos", "_cbase + #{half} + _c", st.type),
        else: "_c1"

    s2_load =
      if st.cs_full? and not sin_last_unit?,
        do: f32_load_scalar("b_sin", "_sbase + #{half} + _c", st.type),
        else: "_s1"

    norm_cbg? =
      Map.get(st, :norm_cast_before_gamma?, false) and st.type in [{:f, 16}, {:bf, 16}]

    n1_base = "#{f32_load_scalar("b_in", "_xbase + _c", st.type)} * _inv_rms"
    n2_base = "#{f32_load_scalar("b_in", "_xbase + #{half} + _c", st.type)} * _inv_rms"

    n1_expr =
      cond do
        gamma_id != nil and norm_cbg? ->
          "Float32(#{f32_to_out(n1_base, st.type)}) * #{f32_load_scalar("b_gamma", "_c", st.type)}"

        gamma_id != nil ->
          "#{n1_base} * #{f32_load_scalar("b_gamma", "_c", st.type)}"

        true ->
          n1_base
      end

    n2_expr =
      cond do
        gamma_id != nil and norm_cbg? ->
          "Float32(#{f32_to_out(n2_base, st.type)}) * #{f32_load_scalar("b_gamma", "#{half} + _c", st.type)}"

        gamma_id != nil ->
          "#{n2_base} * #{f32_load_scalar("b_gamma", "#{half} + _c", st.type)}"

        true ->
          n2_base
      end

    norm_rope_body =
      if half <= 128 do
        n1_reg =
          cond do
            gamma_id != nil and norm_cbg? ->
              "Float32(#{f32_to_out("_ra[_it] * _inv_rms", st.type)}) * #{f32_load_scalar("b_gamma", "_c", st.type)}"

            gamma_id != nil ->
              "_ra[_it] * _inv_rms * #{f32_load_scalar("b_gamma", "_c", st.type)}"

            true ->
              "_ra[_it] * _inv_rms"
          end

        n2_reg =
          cond do
            gamma_id != nil and norm_cbg? ->
              "Float32(#{f32_to_out("_rb[_it] * _inv_rms", st.type)}) * #{f32_load_scalar("b_gamma", "#{half} + _c", st.type)}"

            gamma_id != nil ->
              "_rb[_it] * _inv_rms * #{f32_load_scalar("b_gamma", "#{half} + _c", st.type)}"

            true ->
              "_rb[_it] * _inv_rms"
          end

        """
                    var _ra = SIMD[DType.float32, 4](0.0)
                    var _rb = SIMD[DType.float32, 4](0.0)
                    var _sq = Float32(0.0)
                    comptime for _it in range((#{half} + WARP_SIZE - 1) // WARP_SIZE):
                        var _c = _lane + _it * WARP_SIZE
                        if _c < #{half}:
                            var _a = #{f32_load_scalar("b_in", "_xbase + _c", st.type)}
                            var _b = #{f32_load_scalar("b_in", "_xbase + #{half} + _c", st.type)}
                            _ra[_it] = _a
                            _rb[_it] = _b
                            _sq += _a * _a + _b * _b
                    var _inv_rms = rsqrt(warp_sum(_sq) * (Float32(1.0) / #{denom_lit}) + #{eps_lit})
                    comptime for _it in range((#{half} + WARP_SIZE - 1) // WARP_SIZE):
                        var _c = _lane + _it * WARP_SIZE
                        if _c < #{half}:
                            var _x1 = Float32(#{f32_to_out(n1_reg, st.type)})
                            var _x2 = Float32(#{f32_to_out(n2_reg, st.type)})
                            var _c1 = #{c1_load}
                            var _s1 = #{s1_load}
                            var _c2 = #{c2_load}
                            var _s2 = #{s2_load}
                            var _o1 = _x1 * _c1 - _x2 * _s1
                            var _o2 = _x2 * _c2 + _x1 * _s2
                            b_out[unsafe_offset=#{out_off1}] = #{f32_to_out("_o1", st.type)}
                            b_out[unsafe_offset=#{out_off2}] = #{f32_to_out("_o2", st.type)}
        """
        |> String.trim_trailing()
      else
        """
                    var _sq = Float32(0.0)
                    var _c = _lane
                    while _c < #{half}:
                        var _a = #{f32_load_scalar("b_in", "_xbase + _c", st.type)}
                        var _b = #{f32_load_scalar("b_in", "_xbase + #{half} + _c", st.type)}
                        _sq += _a * _a + _b * _b
                        _c += WARP_SIZE
                    var _inv_rms = rsqrt(warp_sum(_sq) * (Float32(1.0) / #{denom_lit}) + #{eps_lit})
                    _c = _lane
                    while _c < #{half}:
                        var _x1 = Float32(#{f32_to_out(n1_expr, st.type)})
                        var _x2 = Float32(#{f32_to_out(n2_expr, st.type)})
                        var _c1 = #{c1_load}
                        var _s1 = #{s1_load}
                        var _c2 = #{c2_load}
                        var _s2 = #{s2_load}
                        var _o1 = _x1 * _c1 - _x2 * _s1
                        var _o2 = _x2 * _c2 + _x1 * _s2
                        b_out[unsafe_offset=#{out_off1}] = #{f32_to_out("_o1", st.type)}
                        b_out[unsafe_offset=#{out_off2}] = #{f32_to_out("_o2", st.type)}
                        _c += WARP_SIZE
        """
        |> String.trim_trailing()
      end

    body =
      """
          comptime _NWARPS = 128 // WARP_SIZE
          comptime _WARP_ITERS = 4 // _NWARPS
          var _tid = Int(thread_idx.x)
          var _wid = _tid // WARP_SIZE
          var _lane = _tid % WARP_SIZE
      #{tbase_lines}    comptime for _wi in range(_WARP_ITERS):
              var _row = Int(block_idx.x) * 4 + _wid + _wi * _NWARPS
              if _row < #{rows_e}:
                  var _xbase = _row * #{dim}
                  var _cbase = #{cos_base_e}
                  var _sbase = #{sbase_expr}
      #{norm_rope_body}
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

    grid = SymDim.to_mojo_int(SymDim.ceil_div(st.rows, 4))

    exec_guards = if scatter_target != nil, do: [st.rows, st.size], else: [st.rows]

    exec_line =
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=128)"
      |> guard_launch(exec_guards)

    launch =
      if scatter_target != nil do
        copy_line =
          """
                  if Int(d_#{st.out_node}.unsafe_ptr()) != Int(d_#{scatter_target}.unsafe_ptr()):
                      d_#{st.out_node}.enqueue_copy_from(d_#{scatter_target})
          """
          |> String.trim_trailing()
          |> guard_launch([st.size])

        copy_line <> "\n" <> exec_line
      else
        exec_line
      end

    {kernel, launch}
  end

  defp emit_gpu_rope(st) do
    kname = "_gpu_stage_#{st.id}"
    sc = Types.mojo_scalar(st.type)
    half = st.half
    half_e = SymDim.to_mojo_int(half)
    dim_e = SymDim.to_mojo_int(SymDim.mul(2, half))
    total_pairs = SymDim.mul(st.rows, half)
    total_pairs_e = SymDim.to_mojo_int(total_pairs)

    {cos_base_e, cos_last_unit?} =
      rope_cs_index_spec(st.outer_dims, st.cos_shape, st.cos_axes, "_row")

    {sin_base_e, sin_last_unit?} =
      rope_cs_index_spec(st.outer_dims, st.sin_shape, st.sin_axes, "_row")

    base_params = [
      "    b_in: Pointer[#{sc}, MutAnyOrigin],",
      "    b_cos: Pointer[#{sc}, MutAnyOrigin],",
      "    b_sin: Pointer[#{sc}, MutAnyOrigin],",
      "    b_out: Pointer[#{sc}, MutAnyOrigin],"
    ]

    base_args = ["d_#{st.input}", "d_#{st.cos}", "d_#{st.sin}", "d_#{st.out_node}"]

    vec4_vecs =
      if st.mode == :half_split and SymDim.divisible_by?(half, @vec_width) do
        case SymDim.div_exact(total_pairs, @vec_width) do
          {:ok, n_vecs} -> n_vecs
          :error -> nil
        end
      else
        nil
      end

    cond do
      vec4_vecs != nil ->
        c1_load =
          if cos_last_unit?,
            do: "SIMD[DType.float32, 4](#{f32_load_scalar("b_cos", "_cbase", st.type)})",
            else: f32_load_vec4("b_cos", "_cbase + _col", st.type)

        s1_load =
          if sin_last_unit?,
            do: "SIMD[DType.float32, 4](#{f32_load_scalar("b_sin", "_sbase", st.type)})",
            else: f32_load_vec4("b_sin", "_sbase + _col", st.type)

        c2_load =
          if st.cs_full? and not cos_last_unit?,
            do: f32_load_vec4("b_cos", "_cbase + #{half_e} + _col", st.type),
            else: "_c1"

        s2_load =
          if st.cs_full? and not sin_last_unit?,
            do: f32_load_vec4("b_sin", "_sbase + #{half_e} + _col", st.type),
            else: "_s1"

        grid = SymDim.to_mojo_int(SymDim.ceil_div(vec4_vecs, @block_1d))

        sbase_line =
          if sin_base_e == cos_base_e,
            do: "        var _sbase = _cbase",
            else: "        var _sbase = #{sin_base_e}"

        {row_col_lines, p_var} =
          if SymDim.static_int?(half) and half > 0 and Bitwise.band(half, half - 1) == 0 do
            shift = trunc(:math.log2(half))

            {[
               "        var _row = _p >> #{shift}",
               "        var _col = _p & #{half - 1}"
             ], "_p"}
          else
            {[
               "        var _row = Int(UInt(_p) // UInt(#{half_e}))",
               "        var _col = Int(UInt(_p) % UInt(#{half_e}))"
             ], "_p"}
          end

        body =
          """
              var #{p_var} = Int(block_idx.x * block_dim.x + thread_idx.x) * #{@vec_width}
              if #{p_var} < #{total_pairs_e}:
          #{Enum.join(row_col_lines, "\n")}
                  var _xbase = _row * #{dim_e}
                  var _cbase = #{cos_base_e}
          #{sbase_line}
                  var _x1 = #{f32_load_vec4("b_in", "_xbase + _col", st.type)}
                  var _x2 = #{f32_load_vec4("b_in", "_xbase + #{half_e} + _col", st.type)}
                  var _c1 = #{c1_load}
                  var _s1 = #{s1_load}
                  var _c2 = #{c2_load}
                  var _s2 = #{s2_load}
                  var _o1 = _x1 * _c1 - _x2 * _s1
                  var _o2 = _x2 * _c2 + _x1 * _s2
                  #{emit_vec_store("b_out", "_xbase + _col", f32_to_out("_o1", st.type), st.type, 4)}
                  #{emit_vec_store("b_out", "_xbase + #{half_e} + _col", f32_to_out("_o2", st.type), st.type, 4)}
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
          "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=#{@block_1d})"
          |> guard_launch([total_pairs])

        {kernel, launch}

      true ->
        c1_load =
          if cos_last_unit?,
            do: f32_load_scalar("b_cos", "_cbase", st.type),
            else: f32_load_scalar("b_cos", "_cbase + _col", st.type)

        s1_load =
          if sin_last_unit?,
            do: f32_load_scalar("b_sin", "_sbase", st.type),
            else: f32_load_scalar("b_sin", "_sbase + _col", st.type)

        c2_load =
          if st.cs_full? and not cos_last_unit?,
            do: f32_load_scalar("b_cos", "_cbase + #{half_e} + _col", st.type),
            else: "_c1"

        s2_load =
          if st.cs_full? and not sin_last_unit?,
            do: f32_load_scalar("b_sin", "_sbase + #{half_e} + _col", st.type),
            else: "_s1"

        {off1_e, off2_e} =
          if st.mode == :interleaved do
            {"_xbase + _col * 2", "_xbase + _col * 2 + 1"}
          else
            {"_xbase + _col", "_xbase + #{half_e} + _col"}
          end

        grid = SymDim.to_mojo_int(SymDim.ceil_div(total_pairs, @block_1d))

        sbase_line_s =
          if sin_base_e == cos_base_e,
            do: "        var _sbase = _cbase",
            else: "        var _sbase = #{sin_base_e}"

        row_col_lines_s =
          if SymDim.static_int?(half) and half > 0 and Bitwise.band(half, half - 1) == 0 do
            shift = trunc(:math.log2(half))

            [
              "        var _row = _p >> #{shift}",
              "        var _col = _p & #{half - 1}"
            ]
          else
            [
              "        var _row = Int(UInt(_p) // UInt(#{half_e}))",
              "        var _col = Int(UInt(_p) % UInt(#{half_e}))"
            ]
          end

        body =
          """
              var _p = Int(block_idx.x * block_dim.x + thread_idx.x)
              if _p < #{total_pairs_e}:
          #{Enum.join(row_col_lines_s, "\n")}
                  var _xbase = _row * #{dim_e}
                  var _cbase = #{cos_base_e}
          #{sbase_line_s}
                  var _x1 = #{f32_load_scalar("b_in", off1_e, st.type)}
                  var _x2 = #{f32_load_scalar("b_in", off2_e, st.type)}
                  var _c1 = #{c1_load}
                  var _s1 = #{s1_load}
                  var _c2 = #{c2_load}
                  var _s2 = #{s2_load}
                  var _o1 = _x1 * _c1 - _x2 * _s1
                  var _o2 = _x2 * _c2 + _x1 * _s2
                  b_out[unsafe_offset=#{off1_e}] = #{f32_to_out("_o1", st.type)}
                  b_out[unsafe_offset=#{off2_e}] = #{f32_to_out("_o2", st.type)}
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
          "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=#{@block_1d})"
          |> guard_launch([total_pairs])

        {kernel, launch}
    end
  end

  defp qkv_in_base_expr(row_var, dim, nil, _off, _heads), do: "#{row_var} * #{dim}"

  defp qkv_in_base_expr(row_var, dim, stride, off, heads) do
    stride_e = SymDim.to_mojo_int(stride)
    off_str = if SymDim.static_eq?(off, 0), do: "", else: " + #{SymDim.to_mojo_int(off)}"

    cond do
      heads == 1 ->
        "#{row_var} * #{stride_e}#{off_str}"

      Bitwise.band(heads, heads - 1) == 0 ->
        sh = trunc(:math.log2(heads))
        "(#{row_var} >> #{sh}) * #{stride_e}#{off_str} + (#{row_var} & #{heads - 1}) * #{dim}"

      true ->
        "Int(UInt(#{row_var}) // UInt(#{heads})) * #{stride_e}#{off_str} + Int(UInt(#{row_var}) % UInt(#{heads})) * #{dim}"
    end
  end

  defp emit_gpu_qkv_post(st) do
    kname = "_gpu_stage_#{st.id}"
    sc = Types.mojo_scalar(st.type)
    half = st.half
    dim = 2 * half
    q_rows_e = SymDim.to_mojo_int(st.q_rows)
    kv_rows_e = SymDim.to_mojo_int(st.k_rows)
    total_rows = SymDim.add(st.q_rows, SymDim.mul(2, st.k_rows))
    k_slice_out = Map.get(st, :k_slice_out)
    v_slice_out = Map.get(st, :v_slice_out)

    {q_cos_base_e, q_cos_last_unit?} =
      rope_cs_index_spec(st.q_outer_dims, st.cos_shape, st.cos_axes, "_row")

    {q_sin_base_e, q_sin_last_unit?} =
      rope_cs_index_spec(st.q_outer_dims, st.sin_shape, st.sin_axes, "_row")

    {k_cos_base_e, k_cos_last_unit?} =
      rope_cs_index_spec(st.k_outer_dims, st.cos_shape, st.cos_axes, "_krow")

    {k_sin_base_e, k_sin_last_unit?} =
      rope_cs_index_spec(st.k_outer_dims, st.sin_shape, st.sin_axes, "_krow")

    out_dims = Tuple.to_list(st.kv_out_shape)
    slice_dims = Tuple.to_list(st.scatter_slice_shape)
    out_strides = Types.row_major_strides(st.kv_out_shape)
    dyn_ids = st.scatter_dyn_start_ids

    dyn_params =
      Enum.map(dyn_ids, fn sid ->
        ssc = Types.mojo_scalar(Map.fetch!(st.scatter_dyn_start_types, sid))
        "    b_s_#{sid}: Pointer[#{ssc}, MutAnyOrigin],"
      end)

    dyn_args = Enum.map(dyn_ids, &"d_#{&1}")

    start_terms =
      st.scatter_starts
      |> Enum.with_index()
      |> Enum.flat_map(fn {spec, ax} ->
        td = SymDim.to_mojo_int(Enum.at(out_dims, ax))
        sd = SymDim.to_mojo_int(Enum.at(slice_dims, ax))
        stride = SymDim.to_mojo_int(Enum.at(out_strides, ax))
        max_s = "max(0, #{td} - #{sd})"

        case spec do
          {:static, 0} ->
            []

          {:static, v} ->
            ["min(max(#{SymDim.to_mojo_int(v)}, 0), #{max_s}) * #{stride}"]

          {:dynamic, sid} ->
            st_type = Map.fetch!(st.scatter_dyn_start_types, sid)
            clamped = Ops.emit_clamped_index("b_s_#{sid}[unsafe_offset=0]", st_type, max_s)
            ["(#{clamped}) * #{stride}"]
        end
      end)

    tbase_expr = if start_terms == [], do: "0", else: Enum.join(start_terms, " + ")

    {qg_params, qg_args} =
      if st.q_norm_gamma != nil,
        do: {["    b_qg: Pointer[#{sc}, MutAnyOrigin],"], ["d_#{st.q_norm_gamma}"]},
        else: {[], []}

    {kg_params, kg_args} =
      if st.k_norm_gamma != nil,
        do: {["    b_kg: Pointer[#{sc}, MutAnyOrigin],"], ["d_#{st.k_norm_gamma}"]},
        else: {[], []}

    {ksl_params, ksl_args} =
      if k_slice_out != nil,
        do: {["    b_kslice: Pointer[#{sc}, MutAnyOrigin],"], ["d_#{k_slice_out}"]},
        else: {[], []}

    {vsl_params, vsl_args} =
      if v_slice_out != nil,
        do: {["    b_vslice: Pointer[#{sc}, MutAnyOrigin],"], ["d_#{v_slice_out}"]},
        else: {[], []}

    base_params =
      [
        "    b_qin: Pointer[#{sc}, MutAnyOrigin],",
        "    b_kin: Pointer[#{sc}, MutAnyOrigin],",
        "    b_vin: Pointer[#{sc}, MutAnyOrigin],",
        "    b_cos: Pointer[#{sc}, MutAnyOrigin],",
        "    b_sin: Pointer[#{sc}, MutAnyOrigin],",
        "    b_qout: Pointer[#{sc}, MutAnyOrigin],",
        "    b_kout: Pointer[#{sc}, MutAnyOrigin],",
        "    b_vout: Pointer[#{sc}, MutAnyOrigin],"
      ] ++ qg_params ++ kg_params ++ ksl_params ++ vsl_params ++ dyn_params

    base_args =
      [
        "d_#{st.q_input}",
        "d_#{st.k_input}",
        "d_#{st.v_input}",
        "d_#{st.cos}",
        "d_#{st.sin}",
        "d_#{st.q_out}",
        "d_#{st.k_out}",
        "d_#{st.v_out}"
      ] ++ qg_args ++ kg_args ++ ksl_args ++ vsl_args ++ dyn_args

    emit_rope_branch = fn in_buf,
                          in_base_var,
                          out_buf,
                          out_prefix,
                          out_base_var,
                          extra_out_buf,
                          norm_denom,
                          norm_eps,
                          gamma_buf,
                          norm_cbg?,
                          cos_last_unit?,
                          sin_last_unit? ->
      c1_load =
        if cos_last_unit?,
          do: f32_load_scalar("b_cos", "_cbase", st.type),
          else: f32_load_scalar("b_cos", "_cbase + _c", st.type)

      s1_load =
        if sin_last_unit?,
          do: f32_load_scalar("b_sin", "_sbase", st.type),
          else: f32_load_scalar("b_sin", "_sbase + _c", st.type)

      c2_load =
        if st.cs_full? and not cos_last_unit?,
          do: f32_load_scalar("b_cos", "_cbase + #{half} + _c", st.type),
          else: "_c1"

      s2_load =
        if st.cs_full? and not sin_last_unit?,
          do: f32_load_scalar("b_sin", "_sbase + #{half} + _c", st.type),
          else: "_s1"

      store_extra_lines = fn ind ->
        if extra_out_buf != nil do
          "\n#{ind}#{extra_out_buf}[unsafe_offset=#{out_base_var} + _c] = _r1\n#{ind}#{extra_out_buf}[unsafe_offset=#{out_base_var} + #{half} + _c] = _r2"
        else
          ""
        end
      end

      cbg_half? = norm_cbg? and st.type in [{:f, 16}, {:bf, 16}]

      cond do
        norm_denom != nil and half <= 128 ->
          denom_lit = Types.format_literal(norm_denom, {:f, 32})
          eps_lit = Types.format_literal(norm_eps, {:f, 32})

          n1 =
            cond do
              gamma_buf != nil and cbg_half? ->
                "Float32(#{f32_to_out("_ra[_it] * _inv_rms", st.type)}) * #{f32_load_scalar(gamma_buf, "_c", st.type)}"

              gamma_buf != nil ->
                "_ra[_it] * _inv_rms * #{f32_load_scalar(gamma_buf, "_c", st.type)}"

              true ->
                "_ra[_it] * _inv_rms"
            end

          n2 =
            cond do
              gamma_buf != nil and cbg_half? ->
                "Float32(#{f32_to_out("_rb[_it] * _inv_rms", st.type)}) * #{f32_load_scalar(gamma_buf, "#{half} + _c", st.type)}"

              gamma_buf != nil ->
                "_rb[_it] * _inv_rms * #{f32_load_scalar(gamma_buf, "#{half} + _c", st.type)}"

              true ->
                "_rb[_it] * _inv_rms"
            end

          """
                      var _ra = SIMD[DType.float32, 4](0.0)
                      var _rb = SIMD[DType.float32, 4](0.0)
                      var _sq = Float32(0.0)
                      comptime for _it in range((#{half} + WARP_SIZE - 1) // WARP_SIZE):
                          var _c = _lane + _it * WARP_SIZE
                          if _c < #{half}:
                              var _a = #{f32_load_scalar(in_buf, "#{in_base_var} + _c", st.type)}
                              var _b = #{f32_load_scalar(in_buf, "#{in_base_var} + #{half} + _c", st.type)}
                              _ra[_it] = _a
                              _rb[_it] = _b
                              _sq += _a * _a + _b * _b
                      var _inv_rms = rsqrt(warp_sum(_sq) * (Float32(1.0) / #{denom_lit}) + #{eps_lit})
                      comptime for _it in range((#{half} + WARP_SIZE - 1) // WARP_SIZE):
                          var _c = _lane + _it * WARP_SIZE
                          if _c < #{half}:
                              var _x1 = Float32(#{f32_to_out(n1, st.type)})
                              var _x2 = Float32(#{f32_to_out(n2, st.type)})
                              var _c1 = #{c1_load}
                              var _s1 = #{s1_load}
                              var _c2 = #{c2_load}
                              var _s2 = #{s2_load}
                              var _r1 = #{f32_to_out("_x1 * _c1 - _x2 * _s1", st.type)}
                              var _r2 = #{f32_to_out("_x2 * _c2 + _x1 * _s2", st.type)}
                              #{out_buf}[unsafe_offset=#{out_prefix}#{out_base_var} + _c] = _r1
                              #{out_buf}[unsafe_offset=#{out_prefix}#{out_base_var} + #{half} + _c] = _r2#{store_extra_lines.("                    ")}
          """
          |> String.trim_trailing()

        norm_denom != nil ->
          denom_lit = Types.format_literal(norm_denom, {:f, 32})
          eps_lit = Types.format_literal(norm_eps, {:f, 32})
          q1_raw = "#{f32_load_scalar(in_buf, "#{in_base_var} + _c", st.type)} * _inv_rms"

          q2_raw =
            "#{f32_load_scalar(in_buf, "#{in_base_var} + #{half} + _c", st.type)} * _inv_rms"

          n1 =
            cond do
              gamma_buf != nil and cbg_half? ->
                "Float32(#{f32_to_out(q1_raw, st.type)}) * #{f32_load_scalar(gamma_buf, "_c", st.type)}"

              gamma_buf != nil ->
                "#{q1_raw} * #{f32_load_scalar(gamma_buf, "_c", st.type)}"

              true ->
                q1_raw
            end

          n2 =
            cond do
              gamma_buf != nil and cbg_half? ->
                "Float32(#{f32_to_out(q2_raw, st.type)}) * #{f32_load_scalar(gamma_buf, "#{half} + _c", st.type)}"

              gamma_buf != nil ->
                "#{q2_raw} * #{f32_load_scalar(gamma_buf, "#{half} + _c", st.type)}"

              true ->
                q2_raw
            end

          """
                      var _sq = Float32(0.0)
                      var _c = _lane
                      while _c < #{half}:
                          var _a = #{f32_load_scalar(in_buf, "#{in_base_var} + _c", st.type)}
                          var _b = #{f32_load_scalar(in_buf, "#{in_base_var} + #{half} + _c", st.type)}
                          _sq += _a * _a + _b * _b
                          _c += WARP_SIZE
                      var _inv_rms = rsqrt(warp_sum(_sq) * (Float32(1.0) / #{denom_lit}) + #{eps_lit})
                      _c = _lane
                      while _c < #{half}:
                          var _x1 = Float32(#{f32_to_out(n1, st.type)})
                          var _x2 = Float32(#{f32_to_out(n2, st.type)})
                          var _c1 = #{c1_load}
                          var _s1 = #{s1_load}
                          var _c2 = #{c2_load}
                          var _s2 = #{s2_load}
                          var _r1 = #{f32_to_out("_x1 * _c1 - _x2 * _s1", st.type)}
                          var _r2 = #{f32_to_out("_x2 * _c2 + _x1 * _s2", st.type)}
                          #{out_buf}[unsafe_offset=#{out_prefix}#{out_base_var} + _c] = _r1
                          #{out_buf}[unsafe_offset=#{out_prefix}#{out_base_var} + #{half} + _c] = _r2#{store_extra_lines.("                ")}
                          _c += WARP_SIZE
          """
          |> String.trim_trailing()

        true ->
          """
                      var _c = _lane
                      while _c < #{half}:
                          var _x1 = #{f32_load_scalar(in_buf, "#{in_base_var} + _c", st.type)}
                          var _x2 = #{f32_load_scalar(in_buf, "#{in_base_var} + #{half} + _c", st.type)}
                          var _c1 = #{c1_load}
                          var _s1 = #{s1_load}
                          var _c2 = #{c2_load}
                          var _s2 = #{s2_load}
                          var _r1 = #{f32_to_out("_x1 * _c1 - _x2 * _s1", st.type)}
                          var _r2 = #{f32_to_out("_x2 * _c2 + _x1 * _s2", st.type)}
                          #{out_buf}[unsafe_offset=#{out_prefix}#{out_base_var} + _c] = _r1
                          #{out_buf}[unsafe_offset=#{out_prefix}#{out_base_var} + #{half} + _c] = _r2#{store_extra_lines.("                ")}
                          _c += WARP_SIZE
          """
          |> String.trim_trailing()
      end
    end

    q_in_base_e =
      qkv_in_base_expr(
        "_row",
        dim,
        Map.get(st, :q_slice_stride),
        Map.get(st, :q_slice_off),
        Map.get(st, :q_slice_heads)
      )

    k_in_base_e =
      qkv_in_base_expr(
        "_krow",
        dim,
        Map.get(st, :k_slice_stride),
        Map.get(st, :k_slice_off),
        Map.get(st, :k_slice_heads)
      )

    v_in_base_e =
      qkv_in_base_expr(
        "_vrow",
        dim,
        Map.get(st, :v_slice_stride),
        Map.get(st, :v_slice_off),
        Map.get(st, :v_slice_heads)
      )

    q_branch =
      emit_rope_branch.(
        "b_qin",
        "_qin_base",
        "b_qout",
        "",
        "_xbase",
        nil,
        st.q_norm_denom,
        st.q_norm_eps,
        if(st.q_norm_gamma != nil, do: "b_qg", else: nil),
        Map.get(st, :q_norm_cast_before_gamma?, false),
        q_cos_last_unit?,
        q_sin_last_unit?
      )

    k_branch =
      emit_rope_branch.(
        "b_kin",
        "_kin_base",
        "b_kout",
        "_tbase + ",
        "_kbase",
        if(k_slice_out != nil, do: "b_kslice", else: nil),
        st.k_norm_denom,
        st.k_norm_eps,
        if(st.k_norm_gamma != nil, do: "b_kg", else: nil),
        Map.get(st, :k_norm_cast_before_gamma?, false),
        k_cos_last_unit?,
        k_sin_last_unit?
      )

    v_copy_body =
      if rem(dim, @vec_width) == 0 and not Types.complex_type?(st.type) do
        vsl_store =
          if v_slice_out != nil,
            do:
              "\n                #{emit_vec_store("b_vslice", "_vbase + _c", "_vv", st.type, @vec_width)}",
            else: ""

        """
                    var _c = _lane * #{@vec_width}
                    while _c < #{dim}:
                        var _vv = #{emit_vec_load("b_vin", "_vin_base + _c", st.type, @vec_width)}
                        #{emit_vec_store("b_vout", "_tbase + _vbase + _c", "_vv", st.type, @vec_width)}#{vsl_store}
                        _c += WARP_SIZE * #{@vec_width}
        """
        |> String.trim_trailing()
      else
        vsl_store =
          if v_slice_out != nil,
            do: "\n                b_vslice[unsafe_offset=_vbase + _c] = _vv",
            else: ""

        """
                    var _c = _lane
                    while _c < #{dim}:
                        var _vv = b_vin[unsafe_offset=_vin_base + _c]
                        b_vout[unsafe_offset=_tbase + _vbase + _c] = _vv#{vsl_store}
                        _c += WARP_SIZE
        """
        |> String.trim_trailing()
      end

    q_sbase_e = if q_sin_base_e == q_cos_base_e, do: "_cbase", else: q_sin_base_e
    k_sbase_e = if k_sin_base_e == k_cos_base_e, do: "_cbase", else: k_sin_base_e
    kv_size_e = SymDim.to_mojo_int(st.kv_size)

    kv_rows_init =
      if SymDim.static_gt?(st.kv_size, 0),
        do: kv_rows_e,
        else: "#{kv_rows_e} if #{kv_size_e} > 0 else 0"

    body =
      """
          comptime _NWARPS = 128 // WARP_SIZE
          comptime _WARP_ITERS = 4 // _NWARPS
          var _tid = Int(thread_idx.x)
          var _wid = _tid // WARP_SIZE
          var _lane = _tid % WARP_SIZE
          var _qrows = #{q_rows_e}
          var _kvrows = #{kv_rows_init}
          var _tbase = #{tbase_expr}
          comptime for _wi in range(_WARP_ITERS):
              var _row = Int(block_idx.x) * 4 + _wid + _wi * _NWARPS
              if _row < _qrows:
                  var _qin_base = #{q_in_base_e}
                  var _xbase = _row * #{dim}
                  var _cbase = #{q_cos_base_e}
                  var _sbase = #{q_sbase_e}
      #{q_branch}
              elif _row < _qrows + _kvrows:
                  var _krow = _row - _qrows
                  var _kin_base = #{k_in_base_e}
                  var _kbase = _krow * #{dim}
                  var _cbase = #{k_cos_base_e}
                  var _sbase = #{k_sbase_e}
      #{k_branch}
              elif _row < _qrows + _kvrows + _kvrows:
                  var _vrow = _row - _qrows - _kvrows
                  var _vin_base = #{v_in_base_e}
                  var _vbase = _vrow * #{dim}
      #{v_copy_body}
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

    grid = SymDim.to_mojo_int(SymDim.ceil_div(total_rows, 4))

    copy_k =
      """
              if Int(d_#{st.k_out}.unsafe_ptr()) != Int(d_#{st.k_target}.unsafe_ptr()):
                  d_#{st.k_out}.enqueue_copy_from(d_#{st.k_target})
      """
      |> String.trim_trailing()
      |> guard_launch([st.kv_size])

    copy_v =
      """
              if Int(d_#{st.v_out}.unsafe_ptr()) != Int(d_#{st.v_target}.unsafe_ptr()):
                  d_#{st.v_out}.enqueue_copy_from(d_#{st.v_target})
      """
      |> String.trim_trailing()
      |> guard_launch([st.kv_size])

    exec_line =
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=128)"
      |> guard_launch([total_rows])

    {kernel, copy_k <> "\n" <> copy_v <> "\n" <> exec_line}
  end

  defp emit_gpu_split_elem(st, all_nodes) do
    kname = "_gpu_stage_#{st.id}"
    out_nodes = Map.get(st, :out_nodes, [st.out_node])
    in_ids = [st.src | order_inputs_by_appearance(st.nodes, st.extra_inputs)]
    dims = Tuple.to_list(st.shape)
    rows = dims |> Enum.drop(-1) |> Enum.reduce(1, &SymDim.mul(&2, &1))
    rows_e = SymDim.to_mojo_int(rows)
    dst_last_e = SymDim.to_mojo_int(st.dst_last)
    src_last_e = SymDim.to_mojo_int(st.src_last)

    vec4_cols =
      if st.simd? and
           SymDim.divisible_by?(st.dst_last, @vec_width) and
           SymDim.divisible_by?(st.src_last, @vec_width) and
           Enum.all?(Map.values(st.slice_inputs), &SymDim.divisible_by?(&1, @vec_width)) do
        case SymDim.div_exact(st.dst_last, @vec_width) do
          {:ok, n_vecs} -> n_vecs
          :error -> nil
        end
      else
        nil
      end

    w_str = if vec4_cols != nil, do: Integer.to_string(@vec_width), else: nil
    col_items = if vec4_cols != nil, do: vec4_cols, else: st.dst_last

    tpb =
      if SymDim.static_int?(col_items) and col_items > 0 do
        min(@block_1d, max(32, next_pow2(col_items)))
      else
        @block_1d
      end

    grid_x = SymDim.to_mojo_int(SymDim.ceil_div(col_items, tpb))

    base_params =
      Enum.map(in_ids ++ out_nodes, fn id ->
        sc = Types.mojo_scalar(Map.fetch!(all_nodes, id).type)
        "    b_#{id}: Pointer[#{sc}, MutAnyOrigin],"
      end)

    scope_ids = MapSet.new(st.nodes, & &1.id)
    buf_fn = fn id -> "b_#{id}" end
    ref_fn = fn id -> "v_#{id}" end

    direct_ext =
      st.nodes
      |> Enum.flat_map(fn node ->
        if node.op == :broadcast, do: [], else: node.args
      end)
      |> Enum.filter(&(not MapSet.member?(scope_ids, &1)))
      |> Enum.uniq()

    need_row_loop? = not (SymDim.static_int?(rows) and rows <= 65_535)
    inner_ind = if need_row_loop?, do: "            ", else: "        "

    ext_loads =
      Enum.map(direct_ext, fn eid ->
        case Map.fetch(st.slice_inputs, eid) do
          {:ok, off} ->
            off_expr =
              if SymDim.static_eq?(off, 0),
                do: "_sbase",
                else: "_sbase + #{SymDim.to_mojo_int(off)}"

            if w_str != nil do
              src_type = Map.fetch!(all_nodes, st.src).type

              "#{inner_ind}var v_#{eid} = #{emit_vec_load("b_#{st.src}", off_expr, src_type, @vec_width)}"
            else
              "#{inner_ind}var v_#{eid} = b_#{st.src}[unsafe_offset=#{off_expr}]"
            end

          :error ->
            node = Map.fetch!(all_nodes, eid)

            expr =
              cond do
                w_str != nil and SymDim.static_eq?(Types.shape_size(node.shape), 1) ->
                  "SIMD[#{Types.mojo_dtype(node.type)}, #{w_str}](b_#{eid}[unsafe_offset=0])"

                w_str != nil ->
                  emit_vec_load("b_#{eid}", "idx", node.type, @vec_width)

                SymDim.static_eq?(Types.shape_size(node.shape), 1) ->
                  "b_#{eid}[unsafe_offset=0]"

                true ->
                  "b_#{eid}[unsafe_offset=idx]"
              end

            "#{inner_ind}var v_#{eid} = #{expr}"
        end
      end)

    node_stmts =
      Enum.map(st.nodes, fn node ->
        expr = Ops.emit_node_expr(node, all_nodes, w_str, "idx", ref_fn, buf_fn)
        "#{inner_ind}var v_#{node.id} = #{expr}"
      end)

    store_stmts =
      Enum.map(out_nodes, fn oid ->
        if w_str != nil do
          out_type = Map.fetch!(all_nodes, oid).type
          "#{inner_ind}#{emit_vec_store("b_#{oid}", "idx", "v_#{oid}", out_type, @vec_width)}"
        else
          "#{inner_ind}b_#{oid}[unsafe_offset=idx] = v_#{oid}"
        end
      end)

    col_line =
      if vec4_cols != nil,
        do: "    var _scol = Int(block_idx.x * block_dim.x + thread_idx.x) * #{@vec_width}",
        else: "    var _scol = Int(block_idx.x * block_dim.x + thread_idx.x)"

    {grid, row_header, row_footer} =
      cond do
        SymDim.static_eq?(rows, 1) ->
          {
            grid_x,
            [
              "        var idx = _scol",
              "        var _sbase = _scol"
            ],
            []
          }

        not need_row_loop? ->
          {
            "(#{grid_x}, #{rows})",
            [
              "        var _srow = Int(block_idx.y)",
              "        var idx = _srow * #{dst_last_e} + _scol",
              "        var _sbase = _srow * #{src_last_e} + _scol"
            ],
            []
          }

        true ->
          grid_y = if SymDim.static_int?(rows), do: "65535", else: "min(#{rows_e}, 65535)"

          {
            "(#{grid_x}, #{grid_y})",
            [
              "        var _srow = Int(block_idx.y)",
              "        var _ystride = Int(grid_dim.y)",
              "        while _srow < #{rows_e}:",
              "            var idx = _srow * #{dst_last_e} + _scol",
              "            var _sbase = _srow * #{src_last_e} + _scol"
            ],
            ["            _srow += _ystride"]
          }
      end

    body =
      ([
         col_line,
         "    if _scol < #{dst_last_e}:"
       ] ++ row_header ++ ext_loads ++ node_stmts ++ store_stmts ++ row_footer)
      |> Enum.join("\n")

    {params, call_args} =
      with_dim_params(
        base_params,
        Enum.map(in_ids ++ out_nodes, &dev_arg(&1, Map.fetch!(all_nodes, &1).type)),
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
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=#{tpb})"
      |> guard_launch([rows, st.dst_last])

    {kernel, launch}
  end

  defp emit_gpu_softmax(st) do
    kname = "_gpu_stage_#{st.id}"
    rows = st.rows
    cols = st.cols
    cols_e = SymDim.to_mojo_int(cols)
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
            "    var _mbase = (_row // #{SymDim.to_mojo_int(per_batch)}) * #{cols_e}"

          :batch_seq_col ->
            b = elem(in_shape, 0)
            seq_rows = elem(in_shape, tuple_size(in_shape) - 2)
            {:ok, per_batch} = SymDim.div_exact(st.rows, b)

            "    var _mbase = ((_row // #{SymDim.to_mojo_int(per_batch)}) * #{SymDim.to_mojo_int(seq_rows)} + (_row % #{SymDim.to_mojo_int(seq_rows)})) * #{cols_e}"

          :head_seq_col ->
            b = elem(in_shape, 0)
            {:ok, per_batch} = SymDim.div_exact(st.rows, b)
            "    var _mbase = (_row % #{SymDim.to_mojo_int(per_batch)}) * #{cols_e}"

          _ ->
            if st.mask_shape == in_shape do
              "    var _mbase = _base"
            else
              seq_rows = elem(in_shape, tuple_size(in_shape) - 2)
              "    var _mbase = (_row % #{SymDim.to_mojo_int(seq_rows)}) * #{cols_e}"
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
          "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{SymDim.to_mojo_int(rows)}, block_dim=#{tpb})"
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
          "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{SymDim.to_mojo_int(rows)}, block_dim=#{tpb})"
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
          "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{SymDim.to_mojo_int(rows)}, block_dim=#{tpb})"
          |> guard_launch([rows, cols])

        {kernel, launch}
    end
  end

  defp emit_gpu_bhsd_to_bshd_helper do
    """
    def _dfm_gpu_bhsd_to_bshd[dtype: DType, vec_w: Int](
        src: Pointer[Scalar[dtype], MutAnyOrigin],
        dst: Pointer[Scalar[dtype], MutAnyOrigin],
        b_cnt: Int32,
        h_cnt: Int32,
        s_cnt: Int32,
        d_cnt: Int32,
    ):
        var _vid = Int32(block_idx.x) * Int32(block_dim.x) + Int32(thread_idx.x)
        var _dv = d_cnt // Int32(vec_w)
        var _total_v = b_cnt * h_cnt * s_cnt * _dv
        if _vid < _total_v:
            var _di = (_vid % _dv) * Int32(vec_w)
            var _t1 = _vid // _dv
            var _hi = _t1 % h_cnt
            var _t2 = _t1 // h_cnt
            var _si = _t2 % s_cnt
            var _bi = _t2 // s_cnt
            var _o = Int(_vid) * vec_w
            var _src_off = ((Int(_bi) * Int(h_cnt) + Int(_hi)) * Int(s_cnt) + Int(_si)) * Int(d_cnt) + Int(_di)
            dst.unsafe_store[width=vec_w](_o, src.unsafe_load[width=vec_w](_src_off))
    """
    |> String.trim_trailing()
  end

  defp emit_gpu_bshd_to_bhsd_helper do
    """
    def _dfm_gpu_bshd_to_bhsd[dtype: DType, vec_w: Int](
        src: Pointer[Scalar[dtype], MutAnyOrigin],
        dst: Pointer[Scalar[dtype], MutAnyOrigin],
        b_cnt: Int32,
        h_cnt: Int32,
        s_cnt: Int32,
        d_cnt: Int32,
    ):
        var _vid = Int32(block_idx.x) * Int32(block_dim.x) + Int32(thread_idx.x)
        var _dv = d_cnt // Int32(vec_w)
        var _total_v = b_cnt * h_cnt * s_cnt * _dv
        if _vid < _total_v:
            var _di = (_vid % _dv) * Int32(vec_w)
            var _t1 = _vid // _dv
            var _si = _t1 % s_cnt
            var _t2 = _t1 // s_cnt
            var _hi = _t2 % h_cnt
            var _bi = _t2 // h_cnt
            var _o = Int(_vid) * vec_w
            var _src_off = ((Int(_bi) * Int(s_cnt) + Int(_si)) * Int(h_cnt) + Int(_hi)) * Int(d_cnt) + Int(_di)
            dst.unsafe_store[width=vec_w](_o, src.unsafe_load[width=vec_w](_src_off))
    """
    |> String.trim_trailing()
  end

  defp emit_gpu_bhds_to_bshd_helper do
    """
    def _dfm_gpu_bhds_to_bshd[dtype: DType](
        src: Pointer[Scalar[dtype], MutAnyOrigin],
        dst: Pointer[Scalar[dtype], MutAnyOrigin],
        b_cnt: Int32,
        h_cnt: Int32,
        s_cnt: Int32,
        d_cnt: Int32,
    ):
        var _o32 = Int32(block_idx.x) * Int32(block_dim.x) + Int32(thread_idx.x)
        var _total = b_cnt * h_cnt * s_cnt * d_cnt
        if _o32 < _total:
            var _di = _o32 % d_cnt
            var _t1 = _o32 // d_cnt
            var _hi = _t1 % h_cnt
            var _t2 = _t1 // h_cnt
            var _si = _t2 % s_cnt
            var _bi = _t2 // s_cnt
            var _src_off = ((Int(_bi) * Int(h_cnt) + Int(_hi)) * Int(d_cnt) + Int(_di)) * Int(s_cnt) + Int(_si)
            dst[unsafe_offset=Int(_o32)] = src[unsafe_offset=_src_off]
    """
    |> String.trim_trailing()
  end

  defp emit_gpu_flash_decode_split_helper do
    """
    def _dfm_gpu_flash_decode_split[
        dtype: DType,
        D: Int,
        bshd: Bool,
        k_transposed: Bool,
        has_mask: Bool,
        mask_batched: Bool,
        causal: Bool,
        BLOCK: Int,
        has_bias: Bool = False,
        bias_dt: DType = DType.float32,
    ](
        q_ptr: Pointer[Scalar[dtype], MutAnyOrigin],
        k_ptr: Pointer[Scalar[dtype], MutAnyOrigin],
        v_ptr: Pointer[Scalar[dtype], MutAnyOrigin],
        mask_ptr: Pointer[UInt8, MutAnyOrigin],
        bias_ptr: Pointer[Scalar[bias_dt], MutAnyOrigin],
        part_o: Pointer[Float32, MutAnyOrigin],
        part_ml: Pointer[Float32, MutAnyOrigin],
        out_ptr: Pointer[Scalar[dtype], MutAnyOrigin],
        h_q: Int32,
        h_kv: Int32,
        s_q: Int32,
        s_kv: Int32,
        num_splits: Int32,
        scale: Float32,
        mb_s: Int32,
        mh_s: Int32,
        mq_s: Int32,
    ):
        comptime NWARPS = BLOCK // WARP_SIZE
        comptime VEC = 8 if (D % 8 == 0 and D > 128) else (4 if (D % 4 == 0 and D > 64) else (2 if (D % 2 == 0 and D > 32) else 1))
        comptime ELEM_B = 8 if dtype == DType.float64 else (4 if dtype == DType.float32 else (2 if (dtype == DType.float16 or dtype == DType.bfloat16) else 1))
        comptime KV_ALN = 16 if (VEC * ELEM_B >= 16) else (8 if (VEC * ELEM_B >= 8) else (4 if (VEC * ELEM_B >= 4) else 1))
        comptime LOG2E = Float32(1.4426950408889634)

        var row_id = Int(block_idx.x)
        var split_id = Int(block_idx.y)
        var sq = row_id % Int(s_q)
        var bh = row_id // Int(s_q)
        var b = bh // Int(h_q)
        var hq = bh % Int(h_q)
        var group = Int(h_q) // Int(h_kv)
        var hkv = hq // group

        var tid = Int(thread_idx.x)
        var wid = tid // WARP_SIZE
        var lane = tid % WARP_SIZE
        var d_off = lane * VEC

        var q_base: Int
        comptime if bshd:
            q_base = ((b * Int(s_q) + sq) * Int(h_q) + hq) * D
        else:
            q_base = row_id * D

        var q_vec = SIMD[DType.float32, VEC](0.0)
        if lane < 32 and d_off < D:
            q_vec = _dfm_load_vec[dtype, VEC, KV_ALN](q_ptr, q_base + d_off).cast[DType.float32]() * scale

        var kv_stride: Int
        var kv_base: Int
        comptime if bshd:
            kv_stride = Int(h_kv) * D
            kv_base = (b * Int(s_kv) * Int(h_kv) + hkv) * D
        else:
            kv_stride = D
            kv_base = (b * Int(h_kv) + hkv) * Int(s_kv) * D

        var m_base = b * Int(s_kv) if mask_batched else 0
        var max_k = Int(s_kv)
        comptime if causal:
            var c_lim = sq + (Int(s_kv) - Int(s_q)) + 1
            if c_lim < max_k:
                max_k = c_lim

        var chunk = (Int(s_kv) + Int(num_splits) - 1) // Int(num_splits)
        var k_start = split_id * chunk
        var k_end = k_start + chunk
        if k_end > max_k:
            k_end = max_k

        var m_i = Float32(-3.4028234e38)
        var l_i = Float32(0.0)
        var acc = SIMD[DType.float32, VEC](0.0)

        comptime if has_mask:
            if k_start < k_end and (Int(mask_ptr) & 7) == 0 and (m_base & 7) == 0 and (k_start & 7) == 0:
                var k_aligned_end = k_end & (~7)
                if k_aligned_end < k_start:
                    k_aligned_end = k_start
                var mask64 = mask_ptr.unsafe_bitcast[UInt64]()
                var base = k_start + wid * 8
                var step = NWARPS * 8
                while base < k_aligned_end:
                    var m8 = mask64[unsafe_offset=(m_base + base) >> 3]
                    if m8 != UInt64(0):
                        for j in range(8):
                            if ((m8 >> UInt64(j * 8)) & UInt64(0xFF)) != UInt64(0):
                                var k_pos = base + j
                                var dot = Float32(0.0)
                                if lane < 32 and d_off < D:
                                    var kv = SIMD[DType.float32, VEC](0.0)
                                    comptime if k_transposed:
                                        comptime for vi in range(VEC):
                                            kv[vi] = Float32(k_ptr[unsafe_offset=kv_base + (d_off + vi) * Int(s_kv) + k_pos])
                                    else:
                                        kv = _dfm_load_vec[dtype, VEC, KV_ALN](k_ptr, kv_base + k_pos * kv_stride + d_off).cast[DType.float32]()
                                    dot = (q_vec * kv).reduce_add()
                                var score = warp_sum(dot)
                                var neg_inf = Float32(-1.0) / Float32(0.0)
                                if score != neg_inf:
                                    if (score - score) != Float32(0.0):
                                        var nan_f = Float32(0.0) / Float32(0.0)
                                        m_i = nan_f
                                        l_i = nan_f
                                        acc = SIMD[DType.float32, VEC](nan_f)
                                    elif l_i == l_i:
                                        var m_new = score if l_i == Float32(0.0) else max(m_i, score)
                                        var alpha = exp2((m_i - m_new) * LOG2E) if l_i > Float32(0.0) else Float32(0.0)
                                        var p = Float32(1.0) if l_i == Float32(0.0) else exp2((score - m_new) * LOG2E)
                                        l_i = l_i * alpha + p
                                        if lane < 32 and d_off < D:
                                            var vv = _dfm_load_vec[dtype, VEC, KV_ALN](v_ptr, kv_base + k_pos * kv_stride + d_off).cast[DType.float32]()
                                            acc = acc * alpha + vv * p
                                        m_i = m_new
                    base += step
                var kt = k_aligned_end + wid
                while kt < k_end:
                    if mask_ptr[unsafe_offset=m_base + kt] != UInt8(0):
                        var dot = Float32(0.0)
                        if lane < 32 and d_off < D:
                            var kv = SIMD[DType.float32, VEC](0.0)
                            comptime if k_transposed:
                                comptime for vi in range(VEC):
                                    kv[vi] = Float32(k_ptr[unsafe_offset=kv_base + (d_off + vi) * Int(s_kv) + kt])
                            else:
                                kv = _dfm_load_vec[dtype, VEC, KV_ALN](k_ptr, kv_base + kt * kv_stride + d_off).cast[DType.float32]()
                            dot = (q_vec * kv).reduce_add()
                        var score = warp_sum(dot)
                        var neg_inf = Float32(-1.0) / Float32(0.0)
                        if score != neg_inf:
                            if (score - score) != Float32(0.0):
                                var nan_f = Float32(0.0) / Float32(0.0)
                                m_i = nan_f
                                l_i = nan_f
                                acc = SIMD[DType.float32, VEC](nan_f)
                            elif l_i == l_i:
                                var m_new = score if l_i == Float32(0.0) else max(m_i, score)
                                var alpha = exp2((m_i - m_new) * LOG2E) if l_i > Float32(0.0) else Float32(0.0)
                                var p = Float32(1.0) if l_i == Float32(0.0) else exp2((score - m_new) * LOG2E)
                                l_i = l_i * alpha + p
                                if lane < 32 and d_off < D:
                                    var vv = _dfm_load_vec[dtype, VEC, KV_ALN](v_ptr, kv_base + kt * kv_stride + d_off).cast[DType.float32]()
                                    acc = acc * alpha + vv * p
                                m_i = m_new
                    kt += NWARPS
            else:
                var k_pos = k_start + wid
                while k_pos < k_end:
                    if mask_ptr[unsafe_offset=m_base + k_pos] != UInt8(0):
                        var dot = Float32(0.0)
                        if lane < 32 and d_off < D:
                            var kv = SIMD[DType.float32, VEC](0.0)
                            comptime if k_transposed:
                                comptime for vi in range(VEC):
                                    kv[vi] = Float32(k_ptr[unsafe_offset=kv_base + (d_off + vi) * Int(s_kv) + k_pos])
                            else:
                                kv = _dfm_load_vec[dtype, VEC, KV_ALN](k_ptr, kv_base + k_pos * kv_stride + d_off).cast[DType.float32]()
                            dot = (q_vec * kv).reduce_add()
                        var score = warp_sum(dot)
                        var neg_inf = Float32(-1.0) / Float32(0.0)
                        if score != neg_inf:
                            if (score - score) != Float32(0.0):
                                var nan_f = Float32(0.0) / Float32(0.0)
                                m_i = nan_f
                                l_i = nan_f
                                acc = SIMD[DType.float32, VEC](nan_f)
                            elif l_i == l_i:
                                var m_new = score if l_i == Float32(0.0) else max(m_i, score)
                                var alpha = exp2((m_i - m_new) * LOG2E) if l_i > Float32(0.0) else Float32(0.0)
                                var p = Float32(1.0) if l_i == Float32(0.0) else exp2((score - m_new) * LOG2E)
                                l_i = l_i * alpha + p
                                if lane < 32 and d_off < D:
                                    var vv = _dfm_load_vec[dtype, VEC, KV_ALN](v_ptr, kv_base + k_pos * kv_stride + d_off).cast[DType.float32]()
                                    acc = acc * alpha + vv * p
                                m_i = m_new
                    k_pos += NWARPS
        else:
            var bias_base = b * Int(mb_s) + hq * Int(mh_s) + sq * Int(mq_s)
            var k_pos = k_start + wid
            while k_pos < k_end:
                var dot = Float32(0.0)
                if lane < 32 and d_off < D:
                    var kv = SIMD[DType.float32, VEC](0.0)
                    comptime if k_transposed:
                        comptime for vi in range(VEC):
                            kv[vi] = Float32(k_ptr[unsafe_offset=kv_base + (d_off + vi) * Int(s_kv) + k_pos])
                    else:
                        kv = _dfm_load_vec[dtype, VEC, KV_ALN](k_ptr, kv_base + k_pos * kv_stride + d_off).cast[DType.float32]()
                    dot = (q_vec * kv).reduce_add()
                var score = warp_sum(dot)
                var neg_inf = Float32(-1.0) / Float32(0.0)
                comptime if has_bias:
                    score += Float32(bias_ptr[unsafe_offset=bias_base + k_pos])
                if score != neg_inf:
                    if (score - score) != Float32(0.0):
                        var nan_f = Float32(0.0) / Float32(0.0)
                        m_i = nan_f
                        l_i = nan_f
                        acc = SIMD[DType.float32, VEC](nan_f)
                    elif l_i == l_i:
                        var m_new = score if l_i == Float32(0.0) else max(m_i, score)
                        var alpha = exp2((m_i - m_new) * LOG2E) if l_i > Float32(0.0) else Float32(0.0)
                        var p = Float32(1.0) if l_i == Float32(0.0) else exp2((score - m_new) * LOG2E)
                        l_i = l_i * alpha + p
                        if lane < 32 and d_off < D:
                            var vv = _dfm_load_vec[dtype, VEC, KV_ALN](v_ptr, kv_base + k_pos * kv_stride + d_off).cast[DType.float32]()
                            acc = acc * alpha + vv * p
                        m_i = m_new
                k_pos += NWARPS

        var sm_m = stack_allocation[NWARPS, Float32, address_space=AddressSpace.shared]()
        var sm_l = stack_allocation[NWARPS, Float32, address_space=AddressSpace.shared]()
        var sm_o = stack_allocation[NWARPS * D, Float32, address_space=AddressSpace.shared]()
        if lane == 0:
            sm_m[unsafe_offset=wid] = m_i
            sm_l[unsafe_offset=wid] = l_i
        if lane < 32 and d_off < D:
            sm_o.unsafe_store[width=VEC](wid * D + d_off, acc)
        barrier()

        if wid == 0:
            var has_gm = False
            var gm = Float32(0.0)
            for w in range(NWARPS):
                var wl = sm_l[unsafe_offset=w]
                if wl > Float32(0.0) or wl != wl:
                    if not has_gm:
                        gm = sm_m[unsafe_offset=w]
                        has_gm = True
                    else:
                        gm = max(gm, sm_m[unsafe_offset=w])
            var gl = Float32(0.0)
            var vsum = SIMD[DType.float32, VEC](0.0)
            for w in range(NWARPS):
                var wl = sm_l[unsafe_offset=w]
                if wl > Float32(0.0) or wl != wl:
                    var sc = exp2((sm_m[unsafe_offset=w] - gm) * LOG2E)
                    gl += wl * sc
                    if lane < 32 and d_off < D:
                        vsum += sm_o.unsafe_load[width=VEC](w * D + d_off) * sc

            if Int(num_splits) == 1:
                var out_v = (vsum * (Float32(1.0) / gl)) if (gl > Float32(0.0) and (gl - gl) == Float32(0.0)) else SIMD[DType.float32, VEC](Float32(0.0) / Float32(0.0))
                if lane < 32 and d_off < D:
                    _dfm_store_vec[dtype, VEC, KV_ALN](out_ptr, q_base + d_off, out_v.cast[dtype]())
            else:
                var slot = row_id * Int(num_splits) + split_id
                if lane == 0:
                    part_ml[unsafe_offset=slot * 2] = gm
                    part_ml[unsafe_offset=slot * 2 + 1] = gl
                if lane < 32 and d_off < D:
                    part_o.unsafe_store[width=VEC](slot * D + d_off, vsum)
    """
    |> String.trim_trailing()
  end

  defp emit_gpu_flash_decode_combine_helper do
    """
    def _dfm_gpu_flash_decode_combine[dtype: DType, D: Int, bshd: Bool](
        part_o: Pointer[Float32, MutAnyOrigin],
        part_ml: Pointer[Float32, MutAnyOrigin],
        out_ptr: Pointer[Scalar[dtype], MutAnyOrigin],
        h_q: Int32,
        s_q: Int32,
        num_splits: Int32,
    ):
        comptime LOG2E = Float32(1.4426950408889634)
        var row_id = Int(block_idx.x)
        var d_idx = Int(thread_idx.x)
        if d_idx >= D:
            return
        var base_slot = row_id * Int(num_splits)
        var has_gm = False
        var gm = Float32(0.0)
        for s in range(Int(num_splits)):
            var sl = part_ml[unsafe_offset=(base_slot + s) * 2 + 1]
            if sl > Float32(0.0) or sl != sl:
                if not has_gm:
                    gm = part_ml[unsafe_offset=(base_slot + s) * 2]
                    has_gm = True
                else:
                    gm = max(gm, part_ml[unsafe_offset=(base_slot + s) * 2])
        var gl = Float32(0.0)
        var acc = Float32(0.0)
        for s in range(Int(num_splits)):
            var sl = part_ml[unsafe_offset=(base_slot + s) * 2 + 1]
            if sl > Float32(0.0) or sl != sl:
                var sc = exp2((part_ml[unsafe_offset=(base_slot + s) * 2] - gm) * LOG2E)
                gl += sl * sc
                acc += part_o[unsafe_offset=(base_slot + s) * D + d_idx] * sc
        var out_val = (acc * (Float32(1.0) / gl)) if (gl > Float32(0.0) and (gl - gl) == Float32(0.0)) else (Float32(0.0) / Float32(0.0))
        var out_base: Int
        comptime if bshd:
            var sq = row_id % Int(s_q)
            var bh = row_id // Int(s_q)
            var b = bh // Int(h_q)
            var hq = bh % Int(h_q)
            out_base = ((b * Int(s_q) + sq) * Int(h_q) + hq) * D
        else:
            out_base = row_id * D
        out_ptr[unsafe_offset=out_base + d_idx] = Scalar[dtype](out_val)
    """
    |> String.trim_trailing()
  end

  defp emit_flash_attention_call(st, mask_ctor, scale_lit, b_e, sq_e, skv_e, hq_e, d_e, group_e) do
    fa_call =
      "flash_attention(_fao_#{st.id}, _faq_#{st.id}, _fak_#{st.id}, _fav_#{st.id}, #{mask_ctor}, #{scale_lit}, ctx[])"

    naive_call =
      "mha_gpu_naive(_faq_#{st.id}, _fak_#{st.id}, _fav_#{st.id}, #{mask_ctor}, _fao_#{st.id}, #{scale_lit}, #{b_e}, #{sq_e}, #{skv_e}, #{hq_e}, #{d_e}, #{group_e}, ctx[])"

    fa_exec = wrap_hip_fa_exec(st.id, fa_call)
    naive_exec = wrap_hip_fa_exec(st.id, naive_call)

    case st.type do
      {:f, 16} ->
        """
        comptime if #{arch_eq_expr("nvidia", "sm_90")}:
                    #{String.replace(naive_exec, "\n", "\n    ")}
                else:
                    #{String.replace(fa_exec, "\n", "\n    ")}
        """
        |> String.trim_trailing()

      {:bf, 16} ->
        """
        comptime if #{arch_eq_expr("amdgpu", "mi300x")} or #{arch_eq_expr("amdgpu", "gfx942")} or #{arch_is_gfx10_expr()}:
                    #{String.replace(naive_exec, "\n", "\n    ")}
                else:
                    #{String.replace(fa_exec, "\n", "\n    ")}
        """
        |> String.trim_trailing()

      _ ->
        fa_exec
    end
  end

  defp wrap_hip_fa_exec(st_id, call_str) do
    """
    if ctx[].api() == "hip":
                ctx[].synchronize()
                if st[]._fa_warmed_#{st_id}.load() == Int32(0):
                    #{call_str}
                    ctx[].synchronize()
                    st[]._fa_warmed_#{st_id}.store(Int32(1))
            #{call_str}
            if ctx[].api() == "hip":
                ctx[].synchronize()
    """
    |> String.trim_trailing()
  end

  defp use_apple_m5_flash_prefill?(st, apple_m5_mma?) do
    apple_m5_mma? and
      not use_flash_decode?(st) and
      st.type in [{:bf, 16}, {:f, 16}, {:f, 32}] and
      st.head_dim in [64, 128] and
      st.mask_kind in [:causal, :none] and
      Map.get(st, :mask) == nil and
      (st.layout in [:shd, :bshd] or
         (st.layout in [:hsd, :bhsd] and Map.get(st, :k_layout, :hds) in [:hsd, :bhsd]))
  end

  defp emit_gpu_flash_attention(st, scratch, cg_ctx) do
    cond do
      use_flash_decode?(st) ->
        emit_gpu_flash_decode(st, scratch)

      cg_ctx.apple_fb? ->
        emit_gpu_flash_attention_apple_fb(st, scratch)

      use_apple_m5_flash_prefill?(st, cg_ctx.apple_m5_mma?) ->
        emit_gpu_flash_attention_apple_m5(st)

      st.layout in [:shd, :bshd] ->
        emit_gpu_flash_attention_bshd(st)

      true ->
        emit_gpu_flash_attention_bhsd(st, scratch)
    end
  end

  defp emit_gpu_flash_attention_apple_m5(st) do
    dt = Types.mojo_dtype(st.type)
    scale_lit = Types.format_literal(st.scale, {:f, 32})
    b = Map.get(st, :batch, 1)
    h_q = st.heads
    h_kv = Map.get(st, :kv_heads, h_q)
    s_q = st.seq
    s_kv = Map.get(st, :kv_seq, s_q)
    d = st.head_dim
    group = div(h_q, h_kv)

    g_warps =
      cond do
        rem(group, 4) == 0 -> 4
        rem(group, 2) == 0 -> 2
        true -> 1
      end

    bm = div(4, g_warps) * 16
    hq_groups = div(h_q, g_warps)
    bh_groups = SymDim.mul(b, hq_groups)

    gx_e = SymDim.to_mojo_int(SymDim.ceil_div(s_q, bm))

    gy_e =
      if SymDim.static_int?(bh_groups) do
        Integer.to_string(min(bh_groups, 65_535))
      else
        "min(#{SymDim.to_mojo_int(bh_groups)}, 65535)"
      end

    b_e = SymDim.to_mojo_int(b)
    sq_e = SymDim.to_mojo_int(s_q)
    skv_e = SymDim.to_mojo_int(s_kv)
    bshd_str = if st.layout in [:shd, :bshd], do: "True", else: "False"
    causal_str = if st.mask_kind == :causal, do: "True", else: "False"

    launch =
      "        ctx[].enqueue_function[_dfm_gpu_flash_prefill_apple_m5[#{dt}, #{d}, #{g_warps}, #{bshd_str}, #{causal_str}]](d_#{st.q}, d_#{st.k}, d_#{st.v}, d_#{st.out_node}, Int32(#{b_e}), Int32(#{h_q}), Int32(#{h_kv}), Int32(#{sq_e}), Int32(#{skv_e}), #{scale_lit}, grid_dim=(#{gx_e}, #{gy_e}), block_dim=128)"
      |> guard_launch([b, s_q, s_kv])

    {"", launch}
  end

  defp emit_gpu_flash_prefill_apple_m5_helper do
    """
    @always_inline
    def _dfm_m5_fa_row_max4(v: Float32) -> Float32:
        var m = max(v, shuffle_xor(v, UInt32(1)))
        return max(m, shuffle_xor(m, UInt32(8)))

    @always_inline
    def _dfm_m5_fa_row_sum4(v: Float32) -> Float32:
        var s = v + shuffle_xor(v, UInt32(1))
        return s + shuffle_xor(s, UInt32(8))

    def _dfm_gpu_flash_prefill_apple_m5[
        DT: DType,
        D: Int,
        G_WARPS: Int,
        BSHD: Bool,
        CAUSAL: Bool,
    ](
        q_ptr: Pointer[Scalar[DT], MutAnyOrigin],
        k_ptr: Pointer[Scalar[DT], MutAnyOrigin],
        v_ptr: Pointer[Scalar[DT], MutAnyOrigin],
        o_ptr: Pointer[Scalar[DT], MutAnyOrigin],
        b_total: Int32,
        h_q: Int32,
        h_kv: Int32,
        s_q: Int32,
        s_kv: Int32,
        scale: Float32,
    ):
        comptime QM_WARPS = 4 // G_WARPS
        comptime BM = QM_WARPS * 16
        comptime BN = 16
        comptime TPB = 128
        comptime STRIDE = D + 8
        comptime LOG2E = Float32(1.4426950408889634)
        var neg_inf = Float32(-1.0) / Float32(0.0)
        comptime ELEMS_PER_T = (BN * D) // TPB
        comptime V_W = 4 if DT == DType.float32 else 8
        comptime V_PER_T = ELEMS_PER_T // V_W
        comptime T_PER_ROW = D // ELEMS_PER_T
        comptime V_OFF = BN * STRIDE

        var smem = stack_allocation[(2 * BN) * STRIDE, DT, address_space=AddressSpace.shared]()

        var tid = Int(thread_idx.x)
        var wid = tid >> 5
        var lid = Int(lane_id())
        var rb = ((lid & 7) >> 1) + ((lid & 16) >> 2)
        var cb = ((lid & 1) << 2) + (lid & 8)

        var sq_i = Int(s_q)
        var skv_i = Int(s_kv)
        var hq_i = Int(h_q)
        var hkv_i = Int(h_kv)
        var num_q_tiles = (sq_i + BM - 1) // BM

        var q_tile = (num_q_tiles - 1 - Int(block_idx.x)) if CAUSAL else Int(block_idx.x)
        var q_blk = q_tile * BM
        if q_blk >= sq_i:
            return

        var gw = wid % G_WARPS
        var qw = wid // G_WARPS
        var q_row_lo = q_blk + qw * 16 + rb
        var q_row_hi = q_row_lo + 8
        var q_lo_ok = q_row_lo < sq_i
        var q_hi_ok = q_row_hi < sq_i
        var diag_shift = skv_i - sq_i

        var k_limit = skv_i
        var k_unmasked = (skv_i // BN) * BN
        comptime if CAUSAL:
            var max_q_cta = min(sq_i - 1, q_blk + BM - 1)
            k_limit = max(0, min(skv_i, max_q_cta + diag_shift + 1))
            k_unmasked = (max(0, min(skv_i, q_blk + diag_shift + 1)) // BN) * BN

        var group = hq_i // hkv_i
        var hq_groups = hq_i // G_WARPS
        var total_bh_g = Int(b_total) * hq_groups
        var q_row_stride = (hq_i * D) if BSHD else D
        var kv_row_stride = (hkv_i * D) if BSHD else D

        var lr = tid // T_PER_ROW
        var lcol = (tid % T_PER_ROW) * ELEMS_PER_T
        var sm_w_k = lr * STRIDE + lcol
        var sm_w_v = (BN + lr) * STRIDE + lcol
        var sr0 = rb * STRIDE + cb
        var sr1 = (rb + 8) * STRIDE + cb

        var lim_lo = SIMD[DType.int32, 4](Int32(min(skv_i - 1, (q_row_lo + diag_shift) if CAUSAL else (skv_i - 1))))
        var lim_hi = SIMD[DType.int32, 4](Int32(min(skv_i - 1, (q_row_hi + diag_shift) if CAUSAL else (skv_i - 1))))
        var nv = SIMD[DType.float32, 4](neg_inf)

        var bh_g = Int(block_idx.y)
        var bh_g_stride = Int(grid_dim.y)
        while bh_g < total_bh_g:
            var b = bh_g // hq_groups
            var hg = bh_g % hq_groups
            var hq = hg * G_WARPS + gw
            var hkv = hq // group

            var q_base = ((b * sq_i) * q_row_stride + hq * D) if BSHD else ((b * hq_i + hq) * (sq_i * D))
            var kv_base = ((b * skv_i) * kv_row_stride + hkv * D) if BSHD else ((b * hkv_i + hkv) * (skv_i * D))
            var q_off_lo = q_base + q_row_lo * q_row_stride + cb
            var q_off_hi = q_base + q_row_hi * q_row_stride + cb

            var q0 = SIMD[DT, 8](0.0)
            var q1 = SIMD[DT, 8](0.0)
            var q2 = SIMD[DT, 8](0.0)
            var q3 = SIMD[DT, 8](0.0)
            var q4 = SIMD[DT, 8](0.0)
            var q5 = SIMD[DT, 8](0.0)
            var q6 = SIMD[DT, 8](0.0)
            var q7 = SIMD[DT, 8](0.0)
            if q_lo_ok and q_hi_ok:
                q0 = q_ptr.unsafe_load[width=4](q_off_lo + 0).join(q_ptr.unsafe_load[width=4](q_off_hi + 0))
                q1 = q_ptr.unsafe_load[width=4](q_off_lo + 16).join(q_ptr.unsafe_load[width=4](q_off_hi + 16))
                q2 = q_ptr.unsafe_load[width=4](q_off_lo + 32).join(q_ptr.unsafe_load[width=4](q_off_hi + 32))
                q3 = q_ptr.unsafe_load[width=4](q_off_lo + 48).join(q_ptr.unsafe_load[width=4](q_off_hi + 48))
                comptime if D == 128:
                    q4 = q_ptr.unsafe_load[width=4](q_off_lo + 64).join(q_ptr.unsafe_load[width=4](q_off_hi + 64))
                    q5 = q_ptr.unsafe_load[width=4](q_off_lo + 80).join(q_ptr.unsafe_load[width=4](q_off_hi + 80))
                    q6 = q_ptr.unsafe_load[width=4](q_off_lo + 96).join(q_ptr.unsafe_load[width=4](q_off_hi + 96))
                    q7 = q_ptr.unsafe_load[width=4](q_off_lo + 112).join(q_ptr.unsafe_load[width=4](q_off_hi + 112))
            else:
                q0 = (q_ptr.unsafe_load[width=4](q_off_lo + 0) if q_lo_ok else SIMD[DT, 4](0.0)).join(q_ptr.unsafe_load[width=4](q_off_hi + 0) if q_hi_ok else SIMD[DT, 4](0.0))
                q1 = (q_ptr.unsafe_load[width=4](q_off_lo + 16) if q_lo_ok else SIMD[DT, 4](0.0)).join(q_ptr.unsafe_load[width=4](q_off_hi + 16) if q_hi_ok else SIMD[DT, 4](0.0))
                q2 = (q_ptr.unsafe_load[width=4](q_off_lo + 32) if q_lo_ok else SIMD[DT, 4](0.0)).join(q_ptr.unsafe_load[width=4](q_off_hi + 32) if q_hi_ok else SIMD[DT, 4](0.0))
                q3 = (q_ptr.unsafe_load[width=4](q_off_lo + 48) if q_lo_ok else SIMD[DT, 4](0.0)).join(q_ptr.unsafe_load[width=4](q_off_hi + 48) if q_hi_ok else SIMD[DT, 4](0.0))
                comptime if D == 128:
                    q4 = (q_ptr.unsafe_load[width=4](q_off_lo + 64) if q_lo_ok else SIMD[DT, 4](0.0)).join(q_ptr.unsafe_load[width=4](q_off_hi + 64) if q_hi_ok else SIMD[DT, 4](0.0))
                    q5 = (q_ptr.unsafe_load[width=4](q_off_lo + 80) if q_lo_ok else SIMD[DT, 4](0.0)).join(q_ptr.unsafe_load[width=4](q_off_hi + 80) if q_hi_ok else SIMD[DT, 4](0.0))
                    q6 = (q_ptr.unsafe_load[width=4](q_off_lo + 96) if q_lo_ok else SIMD[DT, 4](0.0)).join(q_ptr.unsafe_load[width=4](q_off_hi + 96) if q_hi_ok else SIMD[DT, 4](0.0))
                    q7 = (q_ptr.unsafe_load[width=4](q_off_lo + 112) if q_lo_ok else SIMD[DT, 4](0.0)).join(q_ptr.unsafe_load[width=4](q_off_hi + 112) if q_hi_ok else SIMD[DT, 4](0.0))

            var o0 = SIMD[DType.float32, 8](0.0)
            var o1 = SIMD[DType.float32, 8](0.0)
            var o2 = SIMD[DType.float32, 8](0.0)
            var o3 = SIMD[DType.float32, 8](0.0)
            var o4 = SIMD[DType.float32, 8](0.0)
            var o5 = SIMD[DType.float32, 8](0.0)
            var o6 = SIMD[DType.float32, 8](0.0)
            var o7 = SIMD[DType.float32, 8](0.0)
            var m_lo = neg_inf
            var m_hi = neg_inf
            var l_lo = Float32(0.0)
            var l_hi = Float32(0.0)

            var k_blk = 0
            while k_blk < k_unmasked:
                var kg_off = kv_base + (k_blk + lr) * kv_row_stride + lcol
                comptime for ci in range(V_PER_T):
                    smem.unsafe_store[width=V_W](sm_w_k + ci * V_W, k_ptr.unsafe_load[width=V_W](kg_off + ci * V_W))
                comptime for ci in range(V_PER_T):
                    smem.unsafe_store[width=V_W](sm_w_v + ci * V_W, v_ptr.unsafe_load[width=V_W](kg_off + ci * V_W))
                barrier()

                var s0 = SIMD[DType.float32, 8](0.0)
                _mma_apple_transposable(s0, q0, smem.unsafe_load[width=4](sr0 + 0).join(smem.unsafe_load[width=4](sr1 + 0)), s0, False, True)
                _mma_apple_transposable(s0, q1, smem.unsafe_load[width=4](sr0 + 16).join(smem.unsafe_load[width=4](sr1 + 16)), s0, False, True)
                _mma_apple_transposable(s0, q2, smem.unsafe_load[width=4](sr0 + 32).join(smem.unsafe_load[width=4](sr1 + 32)), s0, False, True)
                _mma_apple_transposable(s0, q3, smem.unsafe_load[width=4](sr0 + 48).join(smem.unsafe_load[width=4](sr1 + 48)), s0, False, True)
                comptime if D == 128:
                    _mma_apple_transposable(s0, q4, smem.unsafe_load[width=4](sr0 + 64).join(smem.unsafe_load[width=4](sr1 + 64)), s0, False, True)
                    _mma_apple_transposable(s0, q5, smem.unsafe_load[width=4](sr0 + 80).join(smem.unsafe_load[width=4](sr1 + 80)), s0, False, True)
                    _mma_apple_transposable(s0, q6, smem.unsafe_load[width=4](sr0 + 96).join(smem.unsafe_load[width=4](sr1 + 96)), s0, False, True)
                    _mma_apple_transposable(s0, q7, smem.unsafe_load[width=4](sr0 + 112).join(smem.unsafe_load[width=4](sr1 + 112)), s0, False, True)

                s0 = s0 * scale
                var s0_lo = s0.slice[4, offset=0]()
                var s0_hi = s0.slice[4, offset=4]()
                var bmax_lo = _dfm_m5_fa_row_max4(s0_lo.reduce_max())
                var bmax_hi = _dfm_m5_fa_row_max4(s0_hi.reduce_max())
                var m_new_lo = max(m_lo, bmax_lo)
                var m_new_hi = max(m_hi, bmax_hi)
                var alpha_lo = exp2((m_lo - m_new_lo) * LOG2E) if (m_lo != neg_inf and m_new_lo != neg_inf) else Float32(0.0)
                var alpha_hi = exp2((m_hi - m_new_hi) * LOG2E) if (m_hi != neg_inf and m_new_hi != neg_inf) else Float32(0.0)
                var alpha_v = SIMD[DType.float32, 4](alpha_lo).join(SIMD[DType.float32, 4](alpha_hi))
                o0 = o0 * alpha_v
                o1 = o1 * alpha_v
                o2 = o2 * alpha_v
                o3 = o3 * alpha_v
                comptime if D == 128:
                    o4 = o4 * alpha_v
                    o5 = o5 * alpha_v
                    o6 = o6 * alpha_v
                    o7 = o7 * alpha_v
                var p_lo = exp2((s0_lo - m_new_lo) * LOG2E) if m_new_lo != neg_inf else s0_lo.eq(s0_lo).select(SIMD[DType.float32, 4](0.0), s0_lo)
                var p_hi = exp2((s0_hi - m_new_hi) * LOG2E) if m_new_hi != neg_inf else s0_hi.eq(s0_hi).select(SIMD[DType.float32, 4](0.0), s0_hi)
                l_lo = l_lo * alpha_lo + _dfm_m5_fa_row_sum4(p_lo.reduce_add())
                l_hi = l_hi * alpha_hi + _dfm_m5_fa_row_sum4(p_hi.reduce_add())
                m_lo = m_new_lo
                m_hi = m_new_hi
                var p0 = p_lo.join(p_hi).cast[DT]()

                _mma_apple_transposable(o0, p0, smem.unsafe_load[width=4](V_OFF + sr0 + 0).join(smem.unsafe_load[width=4](V_OFF + sr1 + 0)), o0, False, False)
                _mma_apple_transposable(o1, p0, smem.unsafe_load[width=4](V_OFF + sr0 + 16).join(smem.unsafe_load[width=4](V_OFF + sr1 + 16)), o1, False, False)
                _mma_apple_transposable(o2, p0, smem.unsafe_load[width=4](V_OFF + sr0 + 32).join(smem.unsafe_load[width=4](V_OFF + sr1 + 32)), o2, False, False)
                _mma_apple_transposable(o3, p0, smem.unsafe_load[width=4](V_OFF + sr0 + 48).join(smem.unsafe_load[width=4](V_OFF + sr1 + 48)), o3, False, False)
                comptime if D == 128:
                    _mma_apple_transposable(o4, p0, smem.unsafe_load[width=4](V_OFF + sr0 + 64).join(smem.unsafe_load[width=4](V_OFF + sr1 + 64)), o4, False, False)
                    _mma_apple_transposable(o5, p0, smem.unsafe_load[width=4](V_OFF + sr0 + 80).join(smem.unsafe_load[width=4](V_OFF + sr1 + 80)), o5, False, False)
                    _mma_apple_transposable(o6, p0, smem.unsafe_load[width=4](V_OFF + sr0 + 96).join(smem.unsafe_load[width=4](V_OFF + sr1 + 96)), o6, False, False)
                    _mma_apple_transposable(o7, p0, smem.unsafe_load[width=4](V_OFF + sr0 + 112).join(smem.unsafe_load[width=4](V_OFF + sr1 + 112)), o7, False, False)
                barrier()
                k_blk += BN

            while k_blk < k_limit:
                var kg = k_blk + lr
                var kg_off = kv_base + kg * kv_row_stride + lcol
                if kg < skv_i:
                    comptime for ci in range(V_PER_T):
                        smem.unsafe_store[width=V_W](sm_w_k + ci * V_W, k_ptr.unsafe_load[width=V_W](kg_off + ci * V_W))
                    comptime for ci in range(V_PER_T):
                        smem.unsafe_store[width=V_W](sm_w_v + ci * V_W, v_ptr.unsafe_load[width=V_W](kg_off + ci * V_W))
                else:
                    comptime for ci in range(V_PER_T):
                        smem.unsafe_store[width=V_W](sm_w_k + ci * V_W, SIMD[DT, V_W](0.0))
                    comptime for ci in range(V_PER_T):
                        smem.unsafe_store[width=V_W](sm_w_v + ci * V_W, SIMD[DT, V_W](0.0))
                barrier()

                var s0 = SIMD[DType.float32, 8](0.0)
                _mma_apple_transposable(s0, q0, smem.unsafe_load[width=4](sr0 + 0).join(smem.unsafe_load[width=4](sr1 + 0)), s0, False, True)
                _mma_apple_transposable(s0, q1, smem.unsafe_load[width=4](sr0 + 16).join(smem.unsafe_load[width=4](sr1 + 16)), s0, False, True)
                _mma_apple_transposable(s0, q2, smem.unsafe_load[width=4](sr0 + 32).join(smem.unsafe_load[width=4](sr1 + 32)), s0, False, True)
                _mma_apple_transposable(s0, q3, smem.unsafe_load[width=4](sr0 + 48).join(smem.unsafe_load[width=4](sr1 + 48)), s0, False, True)
                comptime if D == 128:
                    _mma_apple_transposable(s0, q4, smem.unsafe_load[width=4](sr0 + 64).join(smem.unsafe_load[width=4](sr1 + 64)), s0, False, True)
                    _mma_apple_transposable(s0, q5, smem.unsafe_load[width=4](sr0 + 80).join(smem.unsafe_load[width=4](sr1 + 80)), s0, False, True)
                    _mma_apple_transposable(s0, q6, smem.unsafe_load[width=4](sr0 + 96).join(smem.unsafe_load[width=4](sr1 + 96)), s0, False, True)
                    _mma_apple_transposable(s0, q7, smem.unsafe_load[width=4](sr0 + 112).join(smem.unsafe_load[width=4](sr1 + 112)), s0, False, True)

                s0 = s0 * scale
                var kv = SIMD[DType.int32, 4](Int32(k_blk + cb), Int32(k_blk + cb + 1), Int32(k_blk + cb + 2), Int32(k_blk + cb + 3))
                s0 = kv.le(lim_lo).select(s0.slice[4, offset=0](), nv).join(kv.le(lim_hi).select(s0.slice[4, offset=4](), nv))

                var s0_lo = s0.slice[4, offset=0]()
                var s0_hi = s0.slice[4, offset=4]()
                var bmax_lo = _dfm_m5_fa_row_max4(s0_lo.reduce_max())
                var bmax_hi = _dfm_m5_fa_row_max4(s0_hi.reduce_max())
                var m_new_lo = max(m_lo, bmax_lo)
                var m_new_hi = max(m_hi, bmax_hi)
                var alpha_lo = exp2((m_lo - m_new_lo) * LOG2E) if (m_lo != neg_inf and m_new_lo != neg_inf) else Float32(0.0)
                var alpha_hi = exp2((m_hi - m_new_hi) * LOG2E) if (m_hi != neg_inf and m_new_hi != neg_inf) else Float32(0.0)
                var alpha_v = SIMD[DType.float32, 4](alpha_lo).join(SIMD[DType.float32, 4](alpha_hi))
                o0 = o0 * alpha_v
                o1 = o1 * alpha_v
                o2 = o2 * alpha_v
                o3 = o3 * alpha_v
                comptime if D == 128:
                    o4 = o4 * alpha_v
                    o5 = o5 * alpha_v
                    o6 = o6 * alpha_v
                    o7 = o7 * alpha_v
                var p_lo = exp2((s0_lo - m_new_lo) * LOG2E) if m_new_lo != neg_inf else s0_lo.eq(s0_lo).select(SIMD[DType.float32, 4](0.0), s0_lo)
                var p_hi = exp2((s0_hi - m_new_hi) * LOG2E) if m_new_hi != neg_inf else s0_hi.eq(s0_hi).select(SIMD[DType.float32, 4](0.0), s0_hi)
                l_lo = l_lo * alpha_lo + _dfm_m5_fa_row_sum4(p_lo.reduce_add())
                l_hi = l_hi * alpha_hi + _dfm_m5_fa_row_sum4(p_hi.reduce_add())
                m_lo = m_new_lo
                m_hi = m_new_hi
                var p0 = p_lo.join(p_hi).cast[DT]()

                _mma_apple_transposable(o0, p0, smem.unsafe_load[width=4](V_OFF + sr0 + 0).join(smem.unsafe_load[width=4](V_OFF + sr1 + 0)), o0, False, False)
                _mma_apple_transposable(o1, p0, smem.unsafe_load[width=4](V_OFF + sr0 + 16).join(smem.unsafe_load[width=4](V_OFF + sr1 + 16)), o1, False, False)
                _mma_apple_transposable(o2, p0, smem.unsafe_load[width=4](V_OFF + sr0 + 32).join(smem.unsafe_load[width=4](V_OFF + sr1 + 32)), o2, False, False)
                _mma_apple_transposable(o3, p0, smem.unsafe_load[width=4](V_OFF + sr0 + 48).join(smem.unsafe_load[width=4](V_OFF + sr1 + 48)), o3, False, False)
                comptime if D == 128:
                    _mma_apple_transposable(o4, p0, smem.unsafe_load[width=4](V_OFF + sr0 + 64).join(smem.unsafe_load[width=4](V_OFF + sr1 + 64)), o4, False, False)
                    _mma_apple_transposable(o5, p0, smem.unsafe_load[width=4](V_OFF + sr0 + 80).join(smem.unsafe_load[width=4](V_OFF + sr1 + 80)), o5, False, False)
                    _mma_apple_transposable(o6, p0, smem.unsafe_load[width=4](V_OFF + sr0 + 96).join(smem.unsafe_load[width=4](V_OFF + sr1 + 96)), o6, False, False)
                    _mma_apple_transposable(o7, p0, smem.unsafe_load[width=4](V_OFF + sr0 + 112).join(smem.unsafe_load[width=4](V_OFF + sr1 + 112)), o7, False, False)
                barrier()
                k_blk += BN

            var inv_lo = (Float32(1.0) / l_lo) if (l_lo > Float32(0.0) and (l_lo - l_lo) == Float32(0.0)) else (Float32(0.0) / Float32(0.0))
            var inv_hi = (Float32(1.0) / l_hi) if (l_hi > Float32(0.0) and (l_hi - l_hi) == Float32(0.0)) else (Float32(0.0) / Float32(0.0))
            var inv_v = SIMD[DType.float32, 4](inv_lo).join(SIMD[DType.float32, 4](inv_hi))
            if q_lo_ok:
                o_ptr.unsafe_store[width=4](q_off_lo + 0, (o0 * inv_v).cast[DT]().slice[4, offset=0]())
                o_ptr.unsafe_store[width=4](q_off_lo + 16, (o1 * inv_v).cast[DT]().slice[4, offset=0]())
                o_ptr.unsafe_store[width=4](q_off_lo + 32, (o2 * inv_v).cast[DT]().slice[4, offset=0]())
                o_ptr.unsafe_store[width=4](q_off_lo + 48, (o3 * inv_v).cast[DT]().slice[4, offset=0]())
                comptime if D == 128:
                    o_ptr.unsafe_store[width=4](q_off_lo + 64, (o4 * inv_v).cast[DT]().slice[4, offset=0]())
                    o_ptr.unsafe_store[width=4](q_off_lo + 80, (o5 * inv_v).cast[DT]().slice[4, offset=0]())
                    o_ptr.unsafe_store[width=4](q_off_lo + 96, (o6 * inv_v).cast[DT]().slice[4, offset=0]())
                    o_ptr.unsafe_store[width=4](q_off_lo + 112, (o7 * inv_v).cast[DT]().slice[4, offset=0]())
            if q_hi_ok:
                o_ptr.unsafe_store[width=4](q_off_hi + 0, (o0 * inv_v).cast[DT]().slice[4, offset=4]())
                o_ptr.unsafe_store[width=4](q_off_hi + 16, (o1 * inv_v).cast[DT]().slice[4, offset=4]())
                o_ptr.unsafe_store[width=4](q_off_hi + 32, (o2 * inv_v).cast[DT]().slice[4, offset=4]())
                o_ptr.unsafe_store[width=4](q_off_hi + 48, (o3 * inv_v).cast[DT]().slice[4, offset=4]())
                comptime if D == 128:
                    o_ptr.unsafe_store[width=4](q_off_hi + 64, (o4 * inv_v).cast[DT]().slice[4, offset=4]())
                    o_ptr.unsafe_store[width=4](q_off_hi + 80, (o5 * inv_v).cast[DT]().slice[4, offset=4]())
                    o_ptr.unsafe_store[width=4](q_off_hi + 96, (o6 * inv_v).cast[DT]().slice[4, offset=4]())
                    o_ptr.unsafe_store[width=4](q_off_hi + 112, (o7 * inv_v).cast[DT]().slice[4, offset=4]())

            bh_g += bh_g_stride
    """
    |> String.trim_trailing()
  end

  defp flash_decode_single_split?(st) do
    s_kv = Map.get(st, :kv_seq, st.seq)
    has_mask? = st.mask_kind == :kv_mask and not is_nil(Map.get(st, :mask))

    SymDim.static_int?(s_kv) and
      (s_kv < 128 or (has_mask? and s_kv <= 2048 and st.head_dim <= 256))
  end

  defp fa_bias_strides(mask_mode, h_q, s_q, s_kv) do
    sq_skv = SymDim.mul(s_q, s_kv)

    case mask_mode do
      :full -> {SymDim.mul(h_q, sq_skv), sq_skv, s_kv, h_q}
      :col -> {0, 0, 0, 1}
      :head_col -> {0, s_kv, 0, h_q}
      :seq_col -> {0, 0, s_kv, 1}
      :batch_col -> {s_kv, 0, 0, 1}
      :batch_seq_col -> {sq_skv, 0, s_kv, 1}
      :head_seq_col -> {0, sq_skv, s_kv, h_q}
      _ -> {SymDim.mul(h_q, sq_skv), sq_skv, s_kv, h_q}
    end
  end

  defp fa_coord_elem(d) when is_integer(d), do: "Idx[#{d}]"
  defp fa_coord_elem(d), do: SymDim.to_mojo_int(d)

  defp fa_mask_setup(st, b, h_q, s_q, s_kv) do
    case st.mask_kind do
      :causal ->
        {"", "CausalMask()"}

      :bias_mask ->
        mask_type = Map.get(st, :mask_type) || st.type
        mask_sc = Types.mojo_scalar(mask_type)
        mask_mode = Map.get(st, :mask_mode, :full)
        {sb, sh, sq, h_dim} = fa_bias_strides(mask_mode, h_q, s_q, s_kv)

        m_layout =
          "TileLayout(Coord(#{fa_coord_elem(b)}, #{fa_coord_elem(h_dim)}, #{fa_coord_elem(s_q)}, #{fa_coord_elem(s_kv)}), Coord(#{fa_coord_elem(sb)}, #{fa_coord_elem(sh)}, #{fa_coord_elem(sq)}, Idx[1]))"

        decl =
          "        var _fam_#{st.id} = TileTensor(Pointer[#{mask_sc}, ImmAnyOrigin](unsafe_from_address=Int(d_#{st.mask}.unsafe_ptr())), #{m_layout})"

        {decl, "MaterializedMask(_fam_#{st.id})"}

      _ ->
        {"", "NullMask()"}
    end
  end

  defp emit_gpu_flash_decode(st, scratch) do
    dt = Types.mojo_dtype(st.type)
    scale_lit = Types.format_literal(st.scale, {:f, 32})
    b = Map.get(st, :batch, 1)
    h_q = st.heads
    h_kv = Map.get(st, :kv_heads, h_q)
    s_q = st.seq
    s_kv = Map.get(st, :kv_seq, s_q)
    d = st.head_dim
    rows = SymDim.mul(SymDim.mul(b, h_q), s_q)
    rows_e = SymDim.to_mojo_int(rows)
    skv_e = SymDim.to_mojo_int(s_kv)
    bshd_str = if st.layout in [:shd, :bshd], do: "True", else: "False"
    k_tr_str = if Map.get(st, :k_layout) in [:hds, :bhds], do: "True", else: "False"
    has_mask? = st.mask_kind == :kv_mask and not is_nil(Map.get(st, :mask))
    has_bias? = st.mask_kind == :bias_mask and not is_nil(Map.get(st, :mask))
    has_mask_str = if has_mask?, do: "True", else: "False"
    has_bias_str = if has_bias?, do: "True", else: "False"
    bias_type = if has_bias?, do: Map.get(st, :mask_type) || st.type, else: {:f, 32}
    bias_dt_str = Types.mojo_dtype(bias_type)
    bias_sc = Types.mojo_scalar(bias_type)

    mask_batched_str =
      if has_mask? and Map.get(st, :mask_batched?, false), do: "True", else: "False"

    causal_str = if st.mask_kind == :causal, do: "True", else: "False"

    mask_arg =
      if has_mask?,
        do: "d_#{st.mask}",
        else: "Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(d_#{st.q}.unsafe_ptr()))"

    bias_arg =
      if has_bias?,
        do: "d_#{st.mask}",
        else: "Pointer[#{bias_sc}, MutAnyOrigin](unsafe_from_address=Int(d_#{st.q}.unsafe_ptr()))"

    {mb_s, mh_s, mq_s} =
      if has_bias? do
        {sb, sh, sq, _hd} = fa_bias_strides(Map.get(st, :mask_mode, :full), h_q, s_q, s_kv)
        {SymDim.to_mojo_int(sb), SymDim.to_mojo_int(sh), SymDim.to_mojo_int(sq)}
      else
        {"0", "0", "0"}
      end

    single_split? = flash_decode_single_split?(st)

    split_block =
      if single_split? and SymDim.static_int?(s_kv) and s_kv >= 128, do: 512, else: 128

    {scratch_decls, split_expr_lines, po_arg, pml_arg, combine_lines} =
      if single_split? do
        dummy_f32 =
          "Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(d_#{st.out_node}.unsafe_ptr()))"

        {[], ["        var _ns_#{st.id} = 1"], dummy_f32, dummy_f32, []}
      else
        %{part_o: po_off, part_ml: pml_off} = Map.fetch!(scratch.fa_offsets, st.id)

        max_splits =
          if SymDim.static_int?(s_kv), do: min(16, max(1, div(s_kv + 63, 64))), else: 16

        slots = SymDim.mul(rows, max_splits)
        po_cnt = SymDim.to_mojo_int(SymDim.mul(SymDim.max_one(slots), d))
        pml_cnt = SymDim.to_mojo_int(SymDim.mul(SymDim.max_one(slots), 2))
        comb_bd = min(256, max(32, d))

        decls = [
          "        var _fapo_#{st.id} = DeviceBuffer[DType.float32](ctx[], _sptr.unsafe_offset(#{SymDim.to_mojo_int(po_off)}).unsafe_bitcast[Float32](), #{po_cnt}, owning=False)",
          "        var _fapml_#{st.id} = DeviceBuffer[DType.float32](ctx[], _sptr.unsafe_offset(#{SymDim.to_mojo_int(pml_off)}).unsafe_bitcast[Float32](), #{pml_cnt}, owning=False)"
        ]

        ns_lines = [
          "        var _rows_#{st.id} = #{rows_e}",
          "        var _skv_#{st.id} = #{skv_e}",
          "        var _ns_#{st.id} = (_skv_#{st.id} + 63) // 64",
          "        var _nscap_#{st.id} = (512 + _rows_#{st.id} - 1) // _rows_#{st.id}",
          "        if _skv_#{st.id} >= 1024 and _rows_#{st.id} <= 64 and _nscap_#{st.id} < 16:",
          "            _nscap_#{st.id} = 16",
          "        if _ns_#{st.id} > _nscap_#{st.id}:",
          "            _ns_#{st.id} = _nscap_#{st.id}",
          "        if _ns_#{st.id} > #{max_splits}:",
          "            _ns_#{st.id} = #{max_splits}",
          "        if _skv_#{st.id} < 128 or _ns_#{st.id} < 1:",
          "            _ns_#{st.id} = 1"
        ]

        comb = [
          "        if _ns_#{st.id} > 1:",
          "            ctx[].enqueue_function[_dfm_gpu_flash_decode_combine[#{dt}, #{d}, #{bshd_str}]](_fapo_#{st.id}, _fapml_#{st.id}, d_#{st.out_node}, Int32(#{h_q}), Int32(#{s_q}), Int32(_ns_#{st.id}), grid_dim=_rows_#{st.id}, block_dim=#{comb_bd})"
        ]

        {decls, ns_lines, "_fapo_#{st.id}", "_fapml_#{st.id}", comb}
      end

    split_launch =
      "        ctx[].enqueue_function[_dfm_gpu_flash_decode_split[#{dt}, #{d}, #{bshd_str}, #{k_tr_str}, #{has_mask_str}, #{mask_batched_str}, #{causal_str}, #{split_block}, #{has_bias_str}, #{bias_dt_str}]](d_#{st.q}, d_#{st.k}, d_#{st.v}, #{mask_arg}, #{bias_arg}, #{po_arg}, #{pml_arg}, d_#{st.out_node}, Int32(#{h_q}), Int32(#{h_kv}), Int32(#{s_q}), Int32(#{skv_e}), Int32(_ns_#{st.id}), #{scale_lit}, Int32(#{mb_s}), Int32(#{mh_s}), Int32(#{mq_s}), grid_dim=(#{rows_e}, _ns_#{st.id}), block_dim=#{split_block})"

    launch =
      (scratch_decls ++ split_expr_lines ++ [split_launch] ++ combine_lines)
      |> Enum.join("\n")
      |> guard_launch([b, s_q, s_kv])

    {"", launch}
  end

  defp emit_gpu_flash_attention_bshd(st) do
    scale_lit = Types.format_literal(st.scale, {:f, 32})
    sc = Types.mojo_scalar(st.type)
    b = Map.get(st, :batch, 1)
    h_q = st.heads
    h_kv = Map.get(st, :kv_heads, h_q)
    s_q = st.seq
    s_kv = Map.get(st, :kv_seq, s_q)
    d = st.head_dim
    {mask_decl, mask_ctor} = fa_mask_setup(st, b, h_q, s_q, s_kv)
    qo_layout = SymDim.to_mojo_row_major([b, s_q, h_q, d])
    kv_layout = SymDim.to_mojo_row_major([b, s_kv, h_kv, d])
    b_e = SymDim.to_mojo_int(b)
    sq_e = SymDim.to_mojo_int(s_q)
    skv_e = SymDim.to_mojo_int(s_kv)
    hq_e = SymDim.to_mojo_int(h_q)
    d_e = SymDim.to_mojo_int(d)
    group_e = Integer.to_string(div(h_q, h_kv))

    fa_call =
      emit_flash_attention_call(st, mask_ctor, scale_lit, b_e, sq_e, skv_e, hq_e, d_e, group_e)

    launch =
      [
        "        var _faq_#{st.id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(d_#{st.q}.unsafe_ptr())), #{qo_layout})",
        "        var _fak_#{st.id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(d_#{st.k}.unsafe_ptr())), #{kv_layout})",
        "        var _fav_#{st.id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(d_#{st.v}.unsafe_ptr())), #{kv_layout})",
        "        var _fao_#{st.id} = TileTensor(Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(d_#{st.out_node}.unsafe_ptr())), #{qo_layout})",
        mask_decl,
        "        #{fa_call}"
      ]
      |> Enum.reject(&(&1 == ""))
      |> Enum.join("\n")
      |> guard_launch([b, s_q, s_kv])

    {"", launch}
  end

  defp emit_gpu_flash_attention_bhsd(st, scratch) do
    %{q: q_off, k: k_off, v: v_off, o: o_off} = Map.fetch!(scratch.fa_offsets, st.id)
    scale_lit = Types.format_literal(st.scale, {:f, 32})
    dt = Types.mojo_dtype(st.type)
    sc = Types.mojo_scalar(st.type)
    bw = Types.byte_width(st.type)
    k_layout = Map.get(st, :k_layout, :hds)
    b = Map.get(st, :batch, 1)
    h_q = st.heads
    h_kv = Map.get(st, :kv_heads, h_q)
    s_q = st.seq
    s_kv = Map.get(st, :kv_seq, s_q)
    d = st.head_dim
    {mask_decl, mask_ctor} = fa_mask_setup(st, b, h_q, s_q, s_kv)
    vec_w = if rem(d, div(16, bw)) == 0, do: div(16, bw), else: 4

    qo_total = st.size
    kv_total = SymDim.mul(SymDim.mul(SymDim.mul(b, h_kv), s_kv), d)
    {:ok, qo_vecs} = SymDim.div_exact(qo_total, vec_w)
    {:ok, kv_vecs} = SymDim.div_exact(kv_total, vec_w)
    qo_grid = SymDim.to_mojo_int(SymDim.ceil_div(qo_vecs, @block_1d))
    kv_grid_vec = SymDim.to_mojo_int(SymDim.ceil_div(kv_vecs, @block_1d))
    kv_grid_sc = SymDim.to_mojo_int(SymDim.ceil_div(kv_total, @block_1d))

    qo_cnt = SymDim.to_mojo_int(SymDim.max_one(qo_total))
    kv_cnt = SymDim.to_mojo_int(SymDim.max_one(kv_total))
    b_e = SymDim.to_mojo_int(b)
    sq_e = SymDim.to_mojo_int(s_q)
    skv_e = SymDim.to_mojo_int(s_kv)
    hq_e = SymDim.to_mojo_int(h_q)
    hkv_e = SymDim.to_mojo_int(h_kv)
    d_e = SymDim.to_mojo_int(d)
    group_e = Integer.to_string(div(h_q, h_kv))

    qo_layout = SymDim.to_mojo_row_major([b, s_q, h_q, d])
    kv_layout = SymDim.to_mojo_row_major([b, s_kv, h_kv, d])

    k_launch =
      if k_layout in [:hsd, :bhsd] do
        "        ctx[].enqueue_function[_dfm_gpu_bhsd_to_bshd[#{dt}, #{vec_w}]](d_#{st.k}, _dfak_#{st.id}, Int32(#{b_e}), Int32(#{hkv_e}), Int32(#{skv_e}), Int32(#{d_e}), grid_dim=#{kv_grid_vec}, block_dim=#{@block_1d})"
      else
        "        ctx[].enqueue_function[_dfm_gpu_bhds_to_bshd[#{dt}]](d_#{st.k}, _dfak_#{st.id}, Int32(#{b_e}), Int32(#{hkv_e}), Int32(#{skv_e}), Int32(#{d_e}), grid_dim=#{kv_grid_sc}, block_dim=#{@block_1d})"
      end

    fa_call =
      emit_flash_attention_call(st, mask_ctor, scale_lit, b_e, sq_e, skv_e, hq_e, d_e, group_e)

    launch =
      [
        "        var _dfaq_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{SymDim.to_mojo_int(q_off)}).unsafe_bitcast[#{sc}](), #{qo_cnt}, owning=False)",
        "        var _dfak_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{SymDim.to_mojo_int(k_off)}).unsafe_bitcast[#{sc}](), #{kv_cnt}, owning=False)",
        "        var _dfav_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{SymDim.to_mojo_int(v_off)}).unsafe_bitcast[#{sc}](), #{kv_cnt}, owning=False)",
        "        var _dfao_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{SymDim.to_mojo_int(o_off)}).unsafe_bitcast[#{sc}](), #{qo_cnt}, owning=False)",
        "        ctx[].enqueue_function[_dfm_gpu_bhsd_to_bshd[#{dt}, #{vec_w}]](d_#{st.q}, _dfaq_#{st.id}, Int32(#{b_e}), Int32(#{hq_e}), Int32(#{sq_e}), Int32(#{d_e}), grid_dim=#{qo_grid}, block_dim=#{@block_1d})",
        k_launch,
        "        ctx[].enqueue_function[_dfm_gpu_bhsd_to_bshd[#{dt}, #{vec_w}]](d_#{st.v}, _dfav_#{st.id}, Int32(#{b_e}), Int32(#{hkv_e}), Int32(#{skv_e}), Int32(#{d_e}), grid_dim=#{kv_grid_vec}, block_dim=#{@block_1d})",
        "        var _faq_#{st.id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(_dfaq_#{st.id}.unsafe_ptr())), #{qo_layout})",
        "        var _fak_#{st.id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(_dfak_#{st.id}.unsafe_ptr())), #{kv_layout})",
        "        var _fav_#{st.id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(_dfav_#{st.id}.unsafe_ptr())), #{kv_layout})",
        "        var _fao_#{st.id} = TileTensor(_dfao_#{st.id}, #{qo_layout})",
        mask_decl,
        "        #{fa_call}",
        "        ctx[].enqueue_function[_dfm_gpu_bshd_to_bhsd[#{dt}, #{vec_w}]](_dfao_#{st.id}, d_#{st.out_node}, Int32(#{b_e}), Int32(#{hq_e}), Int32(#{sq_e}), Int32(#{d_e}), grid_dim=#{qo_grid}, block_dim=#{@block_1d})"
      ]
      |> Enum.reject(&(&1 == ""))
      |> Enum.join("\n")
      |> guard_launch([b, s_q, s_kv])

    {"", launch}
  end

  defp emit_gpu_flash_attention_apple_fb(st, scratch) do
    fa_offs = Map.fetch!(scratch.fa_offsets, st.id)
    dt = Types.mojo_dtype(st.type)
    sc = Types.mojo_scalar(st.type)
    bw = Types.byte_width(st.type)
    scale_lit = Types.format_literal(st.scale, {:f, 32})
    b = Map.get(st, :batch, 1)
    h_q = st.heads
    h_kv = Map.get(st, :kv_heads, h_q)
    group = div(h_q, h_kv)
    s_q = st.seq
    s_kv = Map.get(st, :kv_seq, s_q)
    d = st.head_dim
    bh = SymDim.mul(b, h_q)
    bhkv = SymDim.mul(b, h_kv)
    qo_total = st.size
    kv_total = SymDim.mul(SymDim.mul(bhkv, s_kv), d)
    hss = SymDim.mul(SymDim.mul(bh, s_q), s_kv)
    ss = SymDim.mul(s_q, s_kv)
    sqd = SymDim.mul(s_q, d)
    skvd = SymDim.mul(s_kv, d)
    b_e = SymDim.to_mojo_int(b)
    bh_e = SymDim.to_mojo_int(bh)
    sq_e = SymDim.to_mojo_int(s_q)
    skv_e = SymDim.to_mojo_int(s_kv)
    sqd_bytes = SymDim.to_mojo_int(SymDim.mul(sqd, bw))
    skvd_bytes = SymDim.to_mojo_int(SymDim.mul(skvd, bw))
    ss_bytes = SymDim.to_mojo_int(SymDim.mul(ss, bw))
    sqd_cnt = SymDim.to_mojo_int(SymDim.max_one(sqd))
    skvd_cnt = SymDim.to_mojo_int(SymDim.max_one(skvd))
    ss_cnt = SymDim.to_mojo_int(SymDim.max_one(ss))
    hss_cnt = SymDim.to_mojo_int(SymDim.max_one(hss))
    qo_cnt = SymDim.to_mojo_int(SymDim.max_one(qo_total))
    kv_cnt = SymDim.to_mojo_int(SymDim.max_one(kv_total))
    vec_w = if rem(d, div(16, bw)) == 0, do: div(16, bw), else: 4

    {sm_kernel, sm_launch} =
      emit_apple_fa_softmax_kernel(
        st,
        bh,
        s_q,
        s_kv,
        scale_lit,
        "_dfasc_#{st.id}",
        "_dfapr_#{st.id}"
      )

    {pre_tr_launch, post_tr_launch, q_buf, k_buf, v_buf, o_buf, qk_tb?} =
      if st.layout in [:shd, :bshd] do
        %{q: q_off, k: k_off, v: v_off, o: o_off} = fa_offs
        {:ok, qo_vecs} = SymDim.div_exact(qo_total, vec_w)
        {:ok, kv_vecs} = SymDim.div_exact(kv_total, vec_w)
        qo_grid = SymDim.to_mojo_int(SymDim.ceil_div(qo_vecs, @block_1d))
        kv_grid = SymDim.to_mojo_int(SymDim.ceil_div(kv_vecs, @block_1d))

        pre =
          """
                  var _dfaq_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{SymDim.to_mojo_int(q_off)}).unsafe_bitcast[#{sc}](), #{qo_cnt}, owning=False)
                  var _dfak_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{SymDim.to_mojo_int(k_off)}).unsafe_bitcast[#{sc}](), #{kv_cnt}, owning=False)
                  var _dfav_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{SymDim.to_mojo_int(v_off)}).unsafe_bitcast[#{sc}](), #{kv_cnt}, owning=False)
                  var _dfao_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{SymDim.to_mojo_int(o_off)}).unsafe_bitcast[#{sc}](), #{qo_cnt}, owning=False)
                  ctx[].enqueue_function[_dfm_gpu_bshd_to_bhsd[#{dt}, #{vec_w}]](d_#{st.q}, _dfaq_#{st.id}, Int32(#{b_e}), Int32(#{h_q}), Int32(#{sq_e}), Int32(#{d}), grid_dim=#{qo_grid}, block_dim=#{@block_1d})
                  ctx[].enqueue_function[_dfm_gpu_bshd_to_bhsd[#{dt}, #{vec_w}]](d_#{st.k}, _dfak_#{st.id}, Int32(#{b_e}), Int32(#{h_kv}), Int32(#{skv_e}), Int32(#{d}), grid_dim=#{kv_grid}, block_dim=#{@block_1d})
                  ctx[].enqueue_function[_dfm_gpu_bshd_to_bhsd[#{dt}, #{vec_w}]](d_#{st.v}, _dfav_#{st.id}, Int32(#{b_e}), Int32(#{h_kv}), Int32(#{skv_e}), Int32(#{d}), grid_dim=#{kv_grid}, block_dim=#{@block_1d})
          """
          |> String.trim_trailing()

        post =
          "        ctx[].enqueue_function[_dfm_gpu_bhsd_to_bshd[#{dt}, #{vec_w}]](_dfao_#{st.id}, d_#{st.out_node}, Int32(#{b_e}), Int32(#{h_q}), Int32(#{sq_e}), Int32(#{d}), grid_dim=#{qo_grid}, block_dim=#{@block_1d})"

        {pre, post, "_dfaq_#{st.id}", "_dfak_#{st.id}", "_dfav_#{st.id}", "_dfao_#{st.id}", true}
      else
        tb? = Map.get(st, :k_layout, :hds) in [:hsd, :bhsd]
        {"", "", "d_#{st.q}", "d_#{st.k}", "d_#{st.v}", "d_#{st.out_node}", tb?}
      end

    qk_call =
      emit_apple_fallback_matmul_call(
        "#{st.id}_qk",
        dt,
        sc,
        "_vqk_a_#{st.id}",
        "_vqk_b_#{st.id}",
        "_vqk_c_#{st.id}",
        s_q,
        s_kv,
        d,
        qk_tb?,
        "            "
      )

    pv_call =
      emit_apple_fallback_matmul_call(
        "#{st.id}_pv",
        dt,
        sc,
        "_vpv_a_#{st.id}",
        "_vpv_b_#{st.id}",
        "_vpv_c_#{st.id}",
        s_q,
        d,
        s_kv,
        false,
        "            "
      )

    kv_idx_expr =
      if group == 1 do
        "_fh_#{st.id}"
      else
        "(_fh_#{st.id} // #{h_q}) * #{h_kv} + ((_fh_#{st.id} % #{h_q}) // #{group})"
      end

    %{scores: sc_off, probs: pr_off} = fa_offs

    launch =
      [
        pre_tr_launch,
        """
                var _dfasc_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{SymDim.to_mojo_int(sc_off)}).unsafe_bitcast[#{sc}](), #{hss_cnt}, owning=False)
                var _dfapr_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{SymDim.to_mojo_int(pr_off)}).unsafe_bitcast[#{sc}](), #{hss_cnt}, owning=False)
                var _faq_base_#{st.id} = Int(#{q_buf}.unsafe_ptr())
                var _fak_base_#{st.id} = Int(#{k_buf}.unsafe_ptr())
                var _fav_base_#{st.id} = Int(#{v_buf}.unsafe_ptr())
                var _fasc_base_#{st.id} = Int(_dfasc_#{st.id}.unsafe_ptr())
                var _fapr_base_#{st.id} = Int(_dfapr_#{st.id}.unsafe_ptr())
                var _fao_base_#{st.id} = Int(#{o_buf}.unsafe_ptr())
                for _fh_#{st.id} in range(#{bh_e}):
                    var _fkv_#{st.id} = #{kv_idx_expr}
                    var _vqk_a_#{st.id} = DeviceBuffer[#{dt}](ctx[], Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_faq_base_#{st.id} + _fh_#{st.id} * #{sqd_bytes}), #{sqd_cnt}, owning=False)
                    var _vqk_b_#{st.id} = DeviceBuffer[#{dt}](ctx[], Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_fak_base_#{st.id} + _fkv_#{st.id} * #{skvd_bytes}), #{skvd_cnt}, owning=False)
                    var _vqk_c_#{st.id} = DeviceBuffer[#{dt}](ctx[], Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_fasc_base_#{st.id} + _fh_#{st.id} * #{ss_bytes}), #{ss_cnt}, owning=False)
        #{qk_call}
        #{sm_launch}
                for _fh_#{st.id} in range(#{bh_e}):
                    var _fkv_#{st.id} = #{kv_idx_expr}
                    var _vpv_a_#{st.id} = DeviceBuffer[#{dt}](ctx[], Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_fapr_base_#{st.id} + _fh_#{st.id} * #{ss_bytes}), #{ss_cnt}, owning=False)
                    var _vpv_b_#{st.id} = DeviceBuffer[#{dt}](ctx[], Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_fav_base_#{st.id} + _fkv_#{st.id} * #{skvd_bytes}), #{skvd_cnt}, owning=False)
                    var _vpv_c_#{st.id} = DeviceBuffer[#{dt}](ctx[], Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_fao_base_#{st.id} + _fh_#{st.id} * #{sqd_bytes}), #{sqd_cnt}, owning=False)
        #{pv_call}
        """
        |> String.trim_trailing(),
        post_tr_launch
      ]
      |> Enum.reject(&(&1 == ""))
      |> Enum.join("\n")
      |> guard_launch([b, s_q, s_kv])

    {sm_kernel, launch}
  end

  defp emit_apple_fa_softmax_kernel(st, bh, s_q, s_kv, scale_lit, in_buf, out_buf) do
    id = st.id
    type = st.type
    causal? = st.mask_kind == :causal
    has_bias? = st.mask_kind == :bias_mask and not is_nil(Map.get(st, :mask))
    bias_type = if has_bias?, do: Map.get(st, :mask_type) || type, else: type
    bias_sc = Types.mojo_scalar(bias_type)
    kname = "_gpu_fa_sm_#{id}"
    sc = Types.mojo_scalar(type)
    rows = SymDim.mul(bh, s_q)
    sq_e = SymDim.to_mojo_int(s_q)
    skv_e = SymDim.to_mojo_int(s_kv)

    {base_params, base_args} =
      if has_bias? do
        {[
           "    b_in: Pointer[#{sc}, MutAnyOrigin],",
           "    b_mask: Pointer[#{bias_sc}, MutAnyOrigin],",
           "    b_out: Pointer[#{sc}, MutAnyOrigin],"
         ], [in_buf, "d_#{st.mask}", out_buf]}
      else
        {[
           "    b_in: Pointer[#{sc}, MutAnyOrigin],",
           "    b_out: Pointer[#{sc}, MutAnyOrigin],"
         ], [in_buf, out_buf]}
      end

    mbase_line =
      if has_bias? do
        {sb, sh, sq_s, _hd} = fa_bias_strides(Map.get(st, :mask_mode, :full), st.heads, s_q, s_kv)
        sb_e = SymDim.to_mojo_int(sb)
        sh_e = SymDim.to_mojo_int(sh)
        sqs_e = SymDim.to_mojo_int(sq_s)

        "    var _mbase = ((_row // #{sq_e}) // #{st.heads}) * #{sb_e} + ((_row // #{sq_e}) % #{st.heads}) * #{sh_e} + (_row % #{sq_e}) * #{sqs_e}"
      else
        nil
      end

    load_vec4 = fn col_expr ->
      raw = "(#{f32_load_vec4("b_in", "_base + #{col_expr}", type)} * #{scale_lit})"

      cond do
        has_bias? ->
          "(#{raw} + #{f32_load_vec4("b_mask", "_mbase + #{col_expr}", bias_type)})"

        causal? ->
          "iota[DType.int32, 4](Int32(#{col_expr})).le(SIMD[DType.int32, 4](Int32(_q_lim))).select(#{raw}, SIMD[DType.float32, 4](-3.4028234e38))"

        true ->
          raw
      end
    end

    load_scalar = fn col_expr ->
      raw = "(#{f32_load_scalar("b_in", "_base + #{col_expr}", type)} * #{scale_lit})"

      cond do
        has_bias? ->
          "(#{raw} + #{f32_load_scalar("b_mask", "_mbase + #{col_expr}", bias_type)})"

        causal? ->
          "(#{raw} if #{col_expr} <= _q_lim else Float32(-3.4028234e38))"

        true ->
          raw
      end
    end

    q_lim_line =
      cond do
        has_bias? ->
          mbase_line

        causal? ->
          if s_q == s_kv do
            "    var _q_lim = _row % #{sq_e}"
          else
            "    var _q_lim = (_row % #{sq_e}) + (#{skv_e} - #{sq_e})"
          end

        true ->
          nil
      end

    {tpb, body} =
      cond do
        SymDim.static_int?(s_kv) and rem(s_kv, 4) == 0 and s_kv <= 1024 ->
          tpb = max(32, next_pow2(div(s_kv, 4)))

          hdr =
            [
              "    comptime _LOG2E = Float32(1.4426950408889634)",
              "    var _row = Int(block_idx.x)",
              q_lim_line,
              "    var _tid = Int(thread_idx.x)",
              "    var _base = _row * #{s_kv}",
              "    var _col = _tid * 4"
            ]
            |> Enum.reject(&is_nil/1)
            |> Enum.join("\n")

          b =
            """
            #{hdr}
                var _smem = stack_allocation[#{tpb}, Float32, address_space=AddressSpace.shared]()
                var _v = SIMD[DType.float32, 4](-3.4028234e38)
                var _lmax = Float32(-3.4028234e38)
                if _col < #{s_kv}:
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
                if _col < #{s_kv}:
                    _ev = exp2((_v - _row_max) * _LOG2E)
                    _lsum = _ev.reduce_add()
                _smem[unsafe_offset=_tid] = _lsum
                barrier()
                _s = #{div(tpb, 2)}
                while _s > 0:
                    if _tid < _s:
                        _smem[unsafe_offset=_tid] = _smem[unsafe_offset=_tid] + _smem[unsafe_offset=_tid + _s]
                    barrier()
                    _s //= 2
                var _inv_sum = Float32(1.0) / _smem[unsafe_offset=0]
                if _col < #{s_kv}:
                    #{emit_vec_store("b_out", "_base + _col", f32_to_out("_ev * _inv_sum", type), type, 4)}
            """
            |> String.trim_trailing()

          {tpb, b}

        SymDim.static_int?(s_kv) and rem(s_kv, 4) == 0 ->
          tpb = 256

          hdr =
            [
              "    comptime _LOG2E = Float32(1.4426950408889634)",
              "    var _row = Int(block_idx.x)",
              q_lim_line,
              "    var _tid = Int(thread_idx.x)",
              "    var _base = _row * #{s_kv}"
            ]
            |> Enum.reject(&is_nil/1)
            |> Enum.join("\n")

          b =
            """
            #{hdr}
                var _smem_max = stack_allocation[#{tpb}, Float32, address_space=AddressSpace.shared]()
                var _smem_sum = stack_allocation[#{tpb}, Float32, address_space=AddressSpace.shared]()
                var _lmax = Float32(-3.4028234e38)
                var _lsum = Float32(0.0)
                var _c = _tid * 4
                while _c < #{s_kv}:
                    var _v = #{load_vec4.("_c")}
                    var _vmax = _v.reduce_max()
                    if _vmax > _lmax:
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
                        var _m = max(_m1, _m2)
                        _smem_max[unsafe_offset=_tid] = _m
                        _smem_sum[unsafe_offset=_tid] = _s1 * exp2((_m1 - _m) * _LOG2E) + _s2 * exp2((_m2 - _m) * _LOG2E)
                    barrier()
                    _s //= 2
                var _row_max = _smem_max[unsafe_offset=0]
                var _inv_sum = Float32(1.0) / _smem_sum[unsafe_offset=0]
                _c = _tid * 4
                while _c < #{s_kv}:
                    var _v = #{load_vec4.("_c")}
                    #{emit_vec_store("b_out", "_base + _c", f32_to_out("exp2((_v - _row_max) * _LOG2E) * _inv_sum", type), type, 4)}
                    _c += #{tpb * 4}
            """
            |> String.trim_trailing()

          {tpb, b}

        true ->
          tpb = 256

          hdr =
            [
              "    comptime _LOG2E = Float32(1.4426950408889634)",
              "    var _row = Int(block_idx.x)",
              q_lim_line,
              "    var _tid = Int(thread_idx.x)",
              "    var _base = _row * #{skv_e}"
            ]
            |> Enum.reject(&is_nil/1)
            |> Enum.join("\n")

          b =
            """
            #{hdr}
                var _smem_max = stack_allocation[#{tpb}, Float32, address_space=AddressSpace.shared]()
                var _smem_sum = stack_allocation[#{tpb}, Float32, address_space=AddressSpace.shared]()
                var _lmax = Float32(-3.4028234e38)
                var _lsum = Float32(0.0)
                var _c = _tid
                while _c < #{skv_e}:
                    var _v = #{load_scalar.("_c")}
                    if _v > _lmax:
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
                        var _m = max(_m1, _m2)
                        _smem_max[unsafe_offset=_tid] = _m
                        _smem_sum[unsafe_offset=_tid] = _s1 * exp2((_m1 - _m) * _LOG2E) + _s2 * exp2((_m2 - _m) * _LOG2E)
                    barrier()
                    _s //= 2
                var _row_max = _smem_max[unsafe_offset=0]
                var _inv_sum = Float32(1.0) / _smem_sum[unsafe_offset=0]
                _c = _tid
                while _c < #{skv_e}:
                    var _v = #{load_scalar.("_c")}
                    b_out[unsafe_offset=_base + _c] = #{f32_to_out("exp2((_v - _row_max) * _LOG2E) * _inv_sum", type)}
                    _c += #{tpb}
            """
            |> String.trim_trailing()

          {tpb, b}
      end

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
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{SymDim.to_mojo_int(rows)}, block_dim=#{tpb})"

    {kernel, launch}
  end

  defp decode_scalar_bits(bits_expr, {:f, 32}),
    do: "bitcast[DType.float32, 1](UInt32(#{bits_expr}))"

  defp decode_scalar_bits(bits_expr, {:f, 64}), do: "bitcast[DType.float64, 1](#{bits_expr})"

  defp decode_scalar_bits(bits_expr, {:f, 16}),
    do: "bitcast[DType.float16, 1](UInt16(#{bits_expr}))"

  defp decode_scalar_bits(bits_expr, {:bf, 16}),
    do: "bitcast[DType.bfloat16, 1](UInt16(#{bits_expr}))"

  defp decode_scalar_bits(bits_expr, {:s, 8}), do: "bitcast[DType.int8, 1](UInt8(#{bits_expr}))"

  defp decode_scalar_bits(bits_expr, {:s, 16}),
    do: "bitcast[DType.int16, 1](UInt16(#{bits_expr}))"

  defp decode_scalar_bits(bits_expr, {:s, 32}),
    do: "bitcast[DType.int32, 1](UInt32(#{bits_expr}))"

  defp decode_scalar_bits(bits_expr, {:s, 64}), do: "bitcast[DType.int64, 1](#{bits_expr})"
  defp decode_scalar_bits(bits_expr, {:u, 8}), do: "UInt8(#{bits_expr})"
  defp decode_scalar_bits(bits_expr, {:u, 16}), do: "UInt16(#{bits_expr})"
  defp decode_scalar_bits(bits_expr, {:u, 32}), do: "UInt32(#{bits_expr})"
  defp decode_scalar_bits(bits_expr, {:u, 64}), do: bits_expr

  defp emit_gpu_custom_kernel(st, all_nodes, cg_ctx) do
    spec = st.spec
    scalar_inputs = Map.get(st, :scalar_inputs, [])
    scalar_only_ids = Map.get(cg_ctx, :scalar_only_ids, MapSet.new())

    {kernel_def, kname} =
      if is_binary(spec.gpu) do
        kn = "_dfm_custom_gpu_#{st.id}_#{spec.gpu_symbol}"
        {{:custom_def, Ops.rename_mojo_def(spec.gpu, spec.gpu_symbol, kn)}, kn}
      else
        {"", nil}
      end

    zero_stmts =
      Map.get(spec, :zero_outputs, [])
      |> Enum.flat_map(fn out_idx ->
        oid = Enum.at(st.outputs, out_idx)
        out_node = Map.fetch!(all_nodes, oid)
        nbytes = Types.byte_size(out_node.shape, out_node.type)

        cond do
          SymDim.static_eq?(nbytes, 0) ->
            []

          SymDim.always_positive?(nbytes) ->
            [
              "        ctx[].enqueue_memset(DeviceBuffer[DType.uint8](ctx[], d_#{oid}.unsafe_ptr().unsafe_bitcast[UInt8](), #{SymDim.to_mojo_int(nbytes)}, owning=False), UInt8(0))"
            ]

          true ->
            [
              "        if #{SymDim.to_mojo_int(nbytes)} > 0:\n            ctx[].enqueue_memset(DeviceBuffer[DType.uint8](ctx[], d_#{oid}.unsafe_ptr().unsafe_bitcast[UInt8](), #{SymDim.to_mojo_int(nbytes)}, owning=False), UInt8(0))"
            ]
        end
      end)

    {full_kernel_def, launch_core} =
      if is_binary(spec.gpu_launch) do
        view_bind = fn var_name, nid ->
          node = Map.fetch!(all_nodes, nid)
          dt = Types.buffer_dtype(node.type)

          cnt =
            SymDim.to_mojo_int(
              Types.buffer_elem_count(SymDim.max_one(Types.shape_size(node.shape)), node.type)
            )

          "            var #{var_name} = DeviceBuffer[#{dt}](ctx[], d_#{nid}.unsafe_ptr(), #{cnt}, owning=False)"
        end

        in_binds =
          st.inputs
          |> Enum.with_index()
          |> Enum.map(fn {nid, idx} -> view_bind.("in_#{idx}", nid) end)

        out_binds =
          st.outputs
          |> Enum.with_index()
          |> Enum.map(fn {nid, idx} -> view_bind.("out_#{idx}", nid) end)

        scalar_binds =
          scalar_inputs
          |> Enum.with_index()
          |> Enum.map(fn {sid, idx} ->
            snode = Map.fetch!(all_nodes, sid)
            sc = Types.mojo_scalar(snode.type)
            dt = Types.buffer_dtype(snode.type)

            if MapSet.member?(scalar_only_ids, sid) do
              decoded = decode_scalar_bits("_sc_bits_#{sid}", snode.type)

              """
                          var scalar_#{idx}: #{sc} = #{decoded}
                          if _sc_on_dev_#{sid} != 0:
                              var _h_sc_#{st.id}_#{idx} = alloc(Layout[#{sc}](length=1)).unsafe_leak()
                              try:
                                  ctx[].enqueue_copy(_h_sc_#{st.id}_#{idx}, DeviceBuffer[#{dt}](ctx[], _sc_ptr_#{sid}.unsafe_mut_cast[True](), 1, owning=False))
                                  ctx[].synchronize()
                                  scalar_#{idx} = _h_sc_#{st.id}_#{idx}[unsafe_offset=0]
                              finally:
                                  _h_sc_#{st.id}_#{idx}.unsafe_free()
              """
              |> String.trim_trailing()
            else
              """
                          var scalar_#{idx}: #{sc} = #{sc}(0)
                          var _h_sc_#{st.id}_#{idx} = alloc(Layout[#{sc}](length=1)).unsafe_leak()
                          try:
                              ctx[].enqueue_copy(_h_sc_#{st.id}_#{idx}, d_#{sid})
                              ctx[].synchronize()
                              scalar_#{idx} = _h_sc_#{st.id}_#{idx}[unsafe_offset=0]
                          finally:
                              _h_sc_#{st.id}_#{idx}.unsafe_free()
              """
              |> String.trim_trailing()
            end
          end)

        dyn_binds =
          spec.dynamic_args
          |> Enum.with_index()
          |> Enum.map(fn {arg, idx} ->
            "            var dyn_#{idx}: Int64 = #{SymDim.to_mojo_i64(arg)}"
          end)

        raw_launch =
          if is_binary(kname) do
            Regex.replace(~r/\b#{Regex.escape(spec.gpu_symbol)}\b/, spec.gpu_launch, kname)
          else
            spec.gpu_launch
          end

        header =
          Enum.join(
            ["        if True:"] ++ in_binds ++ out_binds ++ scalar_binds ++ dyn_binds,
            "\n"
          )

        indented_user = raw_launch |> String.trim() |> indent_mojo_block("            ")

        body =
          if indented_user == "" do
            header
          else
            [{:compiler, header <> "\n"}, {:user_launch, indented_user}]
          end

        {kernel_def, body}
      else
        dyn_args = Enum.map(spec.dynamic_args, &SymDim.to_mojo_i64/1)

        buf_args =
          Enum.map(st.inputs ++ st.outputs, fn nid ->
            dev_arg(nid, Map.fetch!(all_nodes, nid).type)
          end)

        {grid_str, grid_exprs} = format_gpu_dim(spec.grid_dim)
        {block_str, block_exprs} = format_gpu_dim(spec.block_dim)
        launch_dim_exprs = grid_exprs ++ block_exprs

        smem_opt =
          cond do
            is_nil(spec.shared_mem_bytes) or SymDim.static_eq?(spec.shared_mem_bytes, 0) ->
              ""

            true ->
              ", shared_mem_bytes=#{SymDim.to_mojo_int(spec.shared_mem_bytes)}"
          end

        if scalar_inputs == [] do
          dev_args = Enum.join(buf_args ++ dyn_args, ", ")

          launch_line =
            "        ctx[].enqueue_function[#{kname}](#{dev_args}, grid_dim=#{grid_str}, block_dim=#{block_str}#{smem_opt})"
            |> guard_launch(launch_dim_exprs)

          {kernel_def, launch_line}
        else
          thunk_name = "_dfm_custom_gpu_thunk_#{st.id}"
          num_scalars = length(scalar_inputs)
          pack_size = num_scalars + 1

          in_params =
            st.inputs
            |> Enum.with_index()
            |> Enum.map(fn {nid, idx} ->
              sc = Types.mojo_scalar(Map.fetch!(all_nodes, nid).type)
              "    _in_#{idx}: Pointer[#{sc}, MutAnyOrigin],"
            end)

          out_params =
            st.outputs
            |> Enum.with_index()
            |> Enum.map(fn {nid, idx} ->
              sc = Types.mojo_scalar(Map.fetch!(all_nodes, nid).type)
              "    _out_#{idx}: Pointer[#{sc}, MutAnyOrigin],"
            end)

          pack_param = ["    _sc_pack: StaticTuple[UInt64, #{pack_size}],"]

          scalar_ptr_params =
            scalar_inputs
            |> Enum.with_index()
            |> Enum.map(fn {sid, idx} ->
              sc = Types.mojo_scalar(Map.fetch!(all_nodes, sid).type)
              "    _sc_ptr_#{idx}: Pointer[#{sc}, ImmAnyOrigin],"
            end)

          dyn_params =
            spec.dynamic_args
            |> Enum.with_index()
            |> Enum.map(fn {_arg, idx} -> "    _dyn_#{idx}: Int64," end)

          scalar_selects =
            scalar_inputs
            |> Enum.with_index()
            |> Enum.map(fn {sid, idx} ->
              snode = Map.fetch!(all_nodes, sid)
              bit = Bitwise.bsl(1, idx)
              decoded = decode_scalar_bits("_sc_pack[#{idx + 1}]", snode.type)

              "    var _s_#{idx} = _sc_ptr_#{idx}[unsafe_offset=0] if (_sc_pack[0] & UInt64(#{bit})) != 0 else #{decoded}"
            end)

          fwd_args =
            Enum.map(0..(length(st.inputs) - 1)//1, &"_in_#{&1}") ++
              Enum.map(0..(length(st.outputs) - 1)//1, &"_out_#{&1}") ++
              Enum.map(0..(num_scalars - 1)//1, &"_s_#{&1}") ++
              Enum.map(0..(length(spec.dynamic_args) - 1)//1, &"_dyn_#{&1}")

          thunk_def =
            """
            def #{thunk_name}(
            #{Enum.join(in_params ++ out_params ++ pack_param ++ scalar_ptr_params ++ dyn_params, "\n")}
            ):
            #{Enum.join(scalar_selects, "\n")}
                #{kname}(#{Enum.join(fwd_args, ", ")})
            """
            |> String.trim_trailing()

          mask_terms =
            scalar_inputs
            |> Enum.with_index()
            |> Enum.map(fn {sid, idx} ->
              if MapSet.member?(scalar_only_ids, sid) do
                "(_sc_on_dev_#{sid} << UInt64(#{idx}))"
              else
                "UInt64(#{Bitwise.bsl(1, idx)})"
              end
            end)

          mask_expr = Enum.join(mask_terms, " | ")

          bits_elems =
            Enum.map(scalar_inputs, fn sid ->
              if MapSet.member?(scalar_only_ids, sid), do: "_sc_bits_#{sid}", else: "UInt64(0)"
            end)

          pack_var = "_sc_pack_#{st.id}"

          pack_init =
            "        var #{pack_var} = StaticTuple[UInt64, #{pack_size}](#{Enum.join([mask_expr | bits_elems], ", ")})"

          scalar_ptr_args =
            Enum.map(scalar_inputs, fn sid ->
              snode = Map.fetch!(all_nodes, sid)
              sc = Types.mojo_scalar(snode.type)

              if MapSet.member?(scalar_only_ids, sid) do
                "_sc_ptr_#{sid}"
              else
                "Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(d_#{sid}.unsafe_ptr()))"
              end
            end)

          dev_args = Enum.join(buf_args ++ [pack_var] ++ scalar_ptr_args ++ dyn_args, ", ")

          launch_line =
            pack_init <>
              "\n" <>
              ("        ctx[].enqueue_function[#{thunk_name}](#{dev_args}, grid_dim=#{grid_str}, block_dim=#{block_str}#{smem_opt})"
               |> guard_launch(launch_dim_exprs))

          {[kernel_def, thunk_def], launch_line}
        end
      end

    launch = join_launch_docs(zero_stmts ++ [launch_core], "\n")

    {full_kernel_def, launch}
  end

  defp format_gpu_dim({:ceil_div, n, d}) do
    expr = SymDim.ceil_div(n, d)
    {SymDim.to_mojo_int(expr), [expr]}
  end

  defp format_gpu_dim({x, y}) do
    ex = normalize_gpu_dim_elem(x)
    ey = normalize_gpu_dim_elem(y)
    {"(#{SymDim.to_mojo_int(ex)}, #{SymDim.to_mojo_int(ey)})", [ex, ey]}
  end

  defp format_gpu_dim({x, y, z}) do
    ex = normalize_gpu_dim_elem(x)
    ey = normalize_gpu_dim_elem(y)
    ez = normalize_gpu_dim_elem(z)

    {"(#{SymDim.to_mojo_int(ex)}, #{SymDim.to_mojo_int(ey)}, #{SymDim.to_mojo_int(ez)})",
     [ex, ey, ez]}
  end

  defp format_gpu_dim(elem) do
    ex = normalize_gpu_dim_elem(elem)
    {SymDim.to_mojo_int(ex), [ex]}
  end

  defp normalize_gpu_dim_elem({:ceil_div, n, d}), do: SymDim.ceil_div(n, d)
  defp normalize_gpu_dim_elem(other), do: other

  defp next_pow2(n) when n <= 1, do: 1
  defp next_pow2(n), do: do_next_pow2(1, n)
  defp do_next_pow2(p, n) when p >= n, do: p
  defp do_next_pow2(p, n), do: do_next_pow2(p * 2, n)

  defp prev_pow2(n) when n <= 1, do: 1
  defp prev_pow2(n), do: do_prev_pow2(1, n)
  defp do_prev_pow2(p, n) when p * 2 > n, do: p
  defp do_prev_pow2(p, n), do: do_prev_pow2(p * 2, n)

  ## Fused Elementwise GPU Kernels (Vectorized float4 & Scalar)

  defp emit_fused_elem_vec4(st, all_nodes) do
    kname = "_gpu_stage_#{st.id}"
    w_str = Integer.to_string(@vec_width)
    out_nodes = Map.get(st, :out_nodes, [st.out_node])
    ordered_inputs = order_inputs_by_appearance(st.nodes, st.inputs)

    base_params =
      Enum.map(ordered_inputs ++ out_nodes, fn id ->
        sc = Types.mojo_scalar(Map.fetch!(all_nodes, id).type)
        "    b_#{id}: Pointer[#{sc}, MutAnyOrigin],"
      end)

    scope_ids = MapSet.new(st.nodes, & &1.id)
    buf_fn = fn id -> "b_#{id}" end
    ref_fn = fn id -> "v_#{id}" end

    direct_ext =
      st.nodes
      |> Enum.flat_map(fn node ->
        if node.op == :broadcast, do: [], else: node.args
      end)
      |> Enum.filter(&(not MapSet.member?(scope_ids, &1)))
      |> Enum.uniq()

    ext_loads =
      Enum.map(direct_ext, fn eid ->
        node = Map.fetch!(all_nodes, eid)

        expr =
          if SymDim.static_eq?(Types.shape_size(node.shape), 1) do
            "SIMD[#{Types.mojo_dtype(node.type)}, #{w_str}](b_#{eid}[unsafe_offset=0])"
          else
            emit_vec_load("b_#{eid}", "idx", node.type, @vec_width)
          end

        "        var v_#{eid} = #{expr}"
      end)

    node_stmts =
      Enum.map(st.nodes, fn node ->
        expr = Ops.emit_node_expr(node, all_nodes, w_str, "idx", ref_fn, buf_fn)
        "        var v_#{node.id} = #{expr}"
      end)

    store_stmts =
      Enum.map(out_nodes, fn oid ->
        out_type = Map.fetch!(all_nodes, oid).type
        "        #{emit_vec_store("b_#{oid}", "idx", "v_#{oid}", out_type, @vec_width)}"
      end)

    {:ok, n_vecs} = SymDim.div_exact(st.size, @vec_width)
    grid = SymDim.to_mojo_int(SymDim.ceil_div(n_vecs, @block_1d))

    body =
      """
          var idx = Int(block_idx.x * block_dim.x + thread_idx.x) * #{@vec_width}
          if idx < #{SymDim.to_mojo_int(st.size)}:
      #{Enum.join(ext_loads ++ node_stmts ++ store_stmts, "\n")}
      """
      |> String.trim_trailing()

    {params, call_args} =
      with_dim_params(base_params, Enum.map(ordered_inputs ++ out_nodes, &"d_#{&1}"), body)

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
      |> guard_launch([st.size])

    {kernel, launch}
  end

  defp emit_fused_elem_scalar(st, all_nodes) do
    kname = "_gpu_stage_#{st.id}"
    out_nodes = Map.get(st, :out_nodes, [st.out_node])
    ordered_inputs = order_inputs_by_appearance(st.nodes, st.inputs)

    base_params =
      Enum.map(ordered_inputs ++ out_nodes, fn id ->
        sc = Types.mojo_scalar(Map.fetch!(all_nodes, id).type)
        "    b_#{id}: Pointer[#{sc}, MutAnyOrigin],"
      end)

    scope_ids = MapSet.new(st.nodes, & &1.id)
    buf_fn = fn id -> "b_#{id}" end
    ref_fn = fn id -> "v_#{id}" end

    direct_ext =
      st.nodes
      |> Enum.flat_map(fn node ->
        if node.op == :broadcast, do: [], else: node.args
      end)
      |> Enum.filter(&(not MapSet.member?(scope_ids, &1)))
      |> Enum.uniq()

    ext_loads =
      Enum.map(direct_ext, fn eid ->
        node = Map.fetch!(all_nodes, eid)

        expr =
          if SymDim.static_eq?(Types.shape_size(node.shape), 1) do
            "b_#{eid}[unsafe_offset=0]"
          else
            "b_#{eid}[unsafe_offset=idx]"
          end

        "        var v_#{eid} = #{expr}"
      end)

    node_stmts =
      Enum.map(st.nodes, fn node ->
        expr = Ops.emit_node_expr(node, all_nodes, nil, "idx", ref_fn, buf_fn)
        "        var v_#{node.id} = #{expr}"
      end)

    store_stmts =
      Enum.map(out_nodes, fn oid ->
        "        b_#{oid}[unsafe_offset=idx] = v_#{oid}"
      end)

    grid = SymDim.to_mojo_int(SymDim.ceil_div(st.size, @block_1d))

    body =
      """
          var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
          if idx < #{SymDim.to_mojo_int(st.size)}:
      #{Enum.join(ext_loads ++ node_stmts ++ store_stmts, "\n")}
      """
      |> String.trim_trailing()

    {params, call_args} =
      with_dim_params(
        base_params,
        Enum.map(ordered_inputs ++ out_nodes, &dev_arg(&1, Map.fetch!(all_nodes, &1).type)),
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
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=#{@block_1d})"
      |> guard_launch([st.size])

    {kernel, launch}
  end

  ## GPU MatMul / Dot (Hardware-tuned MAX linalg.matmul + Fallbacks)

  defp contiguous_asc?([first | _] = list) do
    list == Enum.to_list(first..(first + length(list) - 1)//1)
  end

  defp contiguous_asc?(_), do: false

  defp classify_float_dot(st) do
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

  defp simple_gemm?(st) do
    tuple_size(st.lhs_shape) == 2 and tuple_size(st.rhs_shape) == 2 and
      st.c1 == [1] and st.b1 == [] and st.c2 in [[0], [1]] and st.b2 == [] and
      st.lhs_type == st.type and st.rhs_type == st.type
  end

  defp simple_transpose_b?(st), do: st.c2 == [1]

  defp batched_gemm?(st) do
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

  defp simple_fp8_gemm?(st) do
    tuple_size(st.lhs_shape) == 2 and tuple_size(st.rhs_shape) == 2 and
      st.c1 == [1] and st.b1 == [] and st.c2 in [[0], [1]] and st.b2 == [] and
      st.lhs_type in [{:f8_e4m3fn, 8}, {:f, 8}] and st.rhs_type == st.lhs_type and
      st.type in [st.lhs_type, {:f, 16}, {:bf, 16}, {:f, 32}]
  end

  defp batched_fp8_gemm?(st) do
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

  defp emit_gpu_fp8_to_f16_helper do
    """
    def _dfm_gpu_fp8_to_f16[in_dt: DType](
        src: Pointer[Scalar[in_dt], MutAnyOrigin],
        dst: Pointer[Float16, MutAnyOrigin],
        n: Int64,
    ):
        var idx = Int(block_idx.x * block_dim.x + thread_idx.x) * 4
        var lim = Int(n)
        if idx + 4 <= lim:
            dst.unsafe_store[width=4](idx, _dfm_fp8_to_f32(src.unsafe_load[width=4](idx)).cast[DType.float16]())
        else:
            var i = idx
            while i < lim:
                dst[unsafe_offset=i] = _dfm_fp8_to_f32(src[unsafe_offset=i]).cast[DType.float16]()
                i += 1
    """
    |> String.trim_trailing()
  end

  defp emit_gpu_fp8_to_f32_helper do
    """
    def _dfm_gpu_fp8_to_f32[in_dt: DType](
        src: Pointer[Scalar[in_dt], MutAnyOrigin],
        dst: Pointer[Float32, MutAnyOrigin],
        n: Int64,
    ):
        var idx = Int(block_idx.x * block_dim.x + thread_idx.x) * 4
        var lim = Int(n)
        if idx + 4 <= lim:
            dst.unsafe_store[width=4](idx, _dfm_fp8_to_f32(src.unsafe_load[width=4](idx)))
        else:
            var i = idx
            while i < lim:
                dst[unsafe_offset=i] = _dfm_fp8_to_f32(src[unsafe_offset=i])
                i += 1
    """
    |> String.trim_trailing()
  end

  defp emit_gpu_f16_to_out_helper do
    """
    def _dfm_gpu_f16_to_out[out_dt: DType](
        src: Pointer[Float16, MutAnyOrigin],
        dst: Pointer[Scalar[out_dt], MutAnyOrigin],
        n: Int64,
    ):
        var idx = Int(block_idx.x * block_dim.x + thread_idx.x) * 4
        var lim = Int(n)
        if idx + 4 <= lim:
            var vf = src.unsafe_load[width=4](idx).cast[DType.float32]()
            comptime if out_dt == DType.float8_e4m3fn:
                dst.unsafe_store[width=4](idx, bitcast[out_dt, 4](_dfm_f32_to_e4m3(vf)))
            elif out_dt == DType.float8_e5m2:
                dst.unsafe_store[width=4](idx, bitcast[out_dt, 4](_dfm_f32_to_e5m2(vf)))
            else:
                dst.unsafe_store[width=4](idx, vf.cast[out_dt]())
        else:
            var i = idx
            while i < lim:
                var sf = src[unsafe_offset=i].cast[DType.float32]()
                comptime if out_dt == DType.float8_e4m3fn:
                    dst[unsafe_offset=i] = bitcast[out_dt, 1](_dfm_f32_to_e4m3(sf))
                elif out_dt == DType.float8_e5m2:
                    dst[unsafe_offset=i] = bitcast[out_dt, 1](_dfm_f32_to_e5m2(sf))
                else:
                    dst[unsafe_offset=i] = sf.cast[out_dt]()
                i += 1
    """
    |> String.trim_trailing()
  end

  defp emit_gpu_f16_to_e5m2_helper do
    """
    def _dfm_gpu_f16_to_e5m2(
        src: Pointer[Float16, MutAnyOrigin],
        dst: Pointer[Float8_e5m2, MutAnyOrigin],
        n: Int64,
    ):
        var idx = Int(block_idx.x * block_dim.x + thread_idx.x) * 4
        var lim = Int(n)
        if idx + 4 <= lim:
            dst.unsafe_store[width=4](idx, _dfm_f32_to_e5m2(src.unsafe_load[width=4](idx).cast[DType.float32]()))
        else:
            var i = idx
            while i < lim:
                dst[unsafe_offset=i] = _dfm_f32_to_e5m2(SIMD[DType.float32, 1](src[unsafe_offset=i].cast[DType.float32]()))[0]
                i += 1
    """
    |> String.trim_trailing()
  end

  defp emit_gpu_bf16_to_out_helper do
    """
    def _dfm_gpu_bf16_to_out[out_dt: DType](
        src: Pointer[BFloat16, MutAnyOrigin],
        dst: Pointer[Scalar[out_dt], MutAnyOrigin],
        n: Int64,
    ):
        var idx = Int(block_idx.x * block_dim.x + thread_idx.x) * 4
        var lim = Int(n)
        if idx + 4 <= lim:
            var vf = src.unsafe_load[width=4](idx).cast[DType.float32]()
            comptime if out_dt == DType.float8_e4m3fn:
                dst.unsafe_store[width=4](idx, bitcast[out_dt, 4](_dfm_f32_to_e4m3(vf)))
            elif out_dt == DType.float8_e5m2:
                dst.unsafe_store[width=4](idx, bitcast[out_dt, 4](_dfm_f32_to_e5m2(vf)))
            else:
                dst.unsafe_store[width=4](idx, vf.cast[out_dt]())
        else:
            var i = idx
            while i < lim:
                var sf = src[unsafe_offset=i].cast[DType.float32]()
                comptime if out_dt == DType.float8_e4m3fn:
                    dst[unsafe_offset=i] = bitcast[out_dt, 1](_dfm_f32_to_e4m3(sf))
                elif out_dt == DType.float8_e5m2:
                    dst[unsafe_offset=i] = bitcast[out_dt, 1](_dfm_f32_to_e5m2(sf))
                else:
                    dst[unsafe_offset=i] = sf.cast[out_dt]()
                i += 1
    """
    |> String.trim_trailing()
  end

  defp emit_gpu_bf16_to_e5m2_helper do
    """
    def _dfm_gpu_bf16_to_e5m2(
        src: Pointer[BFloat16, MutAnyOrigin],
        dst: Pointer[Float8_e5m2, MutAnyOrigin],
        n: Int64,
    ):
        var idx = Int(block_idx.x * block_dim.x + thread_idx.x) * 4
        var lim = Int(n)
        if idx + 4 <= lim:
            dst.unsafe_store[width=4](idx, _dfm_f32_to_e5m2(src.unsafe_load[width=4](idx).cast[DType.float32]()))
        else:
            var i = idx
            while i < lim:
                dst[unsafe_offset=i] = _dfm_f32_to_e5m2(SIMD[DType.float32, 1](src[unsafe_offset=i].cast[DType.float32]()))[0]
                i += 1
    """
    |> String.trim_trailing()
  end

  defp emit_apple_gemm_fb_kernel do
    """
    def _dfm_apple_gemm_fb[dtype: DType, transpose_b: Bool = False](
        a: Pointer[Scalar[dtype], MutAnyOrigin],
        b: Pointer[Scalar[dtype], MutAnyOrigin],
        c: Pointer[Scalar[dtype], MutAnyOrigin],
        m: Int64,
        n: Int64,
        k: Int64,
    ):
        var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
        var total = Int(m) * Int(n)
        if idx < total:
            var row = idx // Int(n)
            var col = idx % Int(n)
            comptime acc_dt = DType.float32 if (dtype == DType.float16 or dtype == DType.bfloat16) else dtype
            var acc = Scalar[acc_dt](0)
            var a_base = row * Int(k)
            comptime if transpose_b:
                var b_base = col * Int(k)
                for kk in range(Int(k)):
                    acc += a[unsafe_offset=a_base + kk].cast[acc_dt]() * b[unsafe_offset=b_base + kk].cast[acc_dt]()
            else:
                for kk in range(Int(k)):
                    acc += a[unsafe_offset=a_base + kk].cast[acc_dt]() * b[unsafe_offset=kk * Int(n) + col].cast[acc_dt]()
            c[unsafe_offset=idx] = acc.cast[dtype]()
    """
    |> String.trim_trailing()
  end

  defp emit_apple_fallback_matmul_call(
         id,
         dt,
         sc,
         a_buf,
         b_buf,
         c_buf,
         m,
         n,
         k,
         transpose_b?,
         indent
       ) do
    m_e = SymDim.to_mojo_int(m)
    n_e = SymDim.to_mojo_int(n)
    k_e = SymDim.to_mojo_int(k)
    tb_str = if transpose_b?, do: "True", else: "False"
    b_dims = if transpose_b?, do: [n, k], else: [k, n]

    call_8x8 = fn ind ->
      """
      #{ind}var _ta_#{id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(#{a_buf}.unsafe_ptr())), #{SymDim.to_mojo_row_major([m, k])})
      #{ind}var _tb_#{id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(#{b_buf}.unsafe_ptr())), #{SymDim.to_mojo_row_major(b_dims)})
      #{ind}var _tc_#{id} = TileTensor(Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(#{c_buf}.unsafe_ptr())), #{SymDim.to_mojo_row_major([m, n])})
      #{ind}enqueue_apple_matmul_8x8[transpose_b=#{tb_str}](_tc_#{id}, _ta_#{id}, _tb_#{id}, #{m_e}, #{n_e}, #{k_e}, ctx[])
      """
      |> String.trim_trailing()
    end

    call_fb = fn ind ->
      "#{ind}ctx[].enqueue_function[_dfm_apple_gemm_fb[#{dt}, #{tb_str}]](#{a_buf}, #{b_buf}, #{c_buf}, Int64(#{m_e}), Int64(#{n_e}), Int64(#{k_e}), grid_dim=((#{m_e}) * (#{n_e}) + 255) // 256, block_dim=256)"
    end

    cond do
      is_integer(m) and is_integer(n) and is_integer(k) ->
        if m > 1 and n > 1 and k >= 16 and rem(k, 16) == 0 do
          call_8x8.(indent)
        else
          call_fb.(indent)
        end

      true ->
        """
        #{indent}if (#{m_e}) > 1 and (#{n_e}) > 1 and (#{k_e}) >= 16 and ((#{k_e}) % 16 == 0):
        #{call_8x8.(indent <> "    ")}
        #{indent}else:
        #{call_fb.(indent <> "    ")}
        """
        |> String.trim_trailing()
    end
  end

  defp emit_strict_f32_matmul_call(
         id,
         a_buf,
         b_buf,
         c_buf,
         m,
         n,
         k,
         transpose_b?,
         apple_fb?,
         indent
       ) do
    if apple_fb? do
      emit_apple_fallback_matmul_call(
        id,
        "DType.float32",
        "Float32",
        a_buf,
        b_buf,
        c_buf,
        m,
        n,
        k,
        transpose_b?,
        indent
      )
    else
      m_e = SymDim.to_mojo_int(m)
      n_e = SymDim.to_mojo_int(n)
      k_e = SymDim.to_mojo_int(k)
      tb_str = if transpose_b?, do: "True", else: "False"
      b_dims = if transpose_b?, do: [n, k], else: [k, n]

      apple_8x8_body =
        emit_apple_fallback_matmul_call(
          id,
          "DType.float32",
          "Float32",
          a_buf,
          b_buf,
          c_buf,
          m,
          n,
          k,
          transpose_b?,
          indent <> "    "
        )

      amd_call =
        if transpose_b?,
          do: "matmul[transpose_b=True](_tc_#{id}, _ta_#{id}, _tb_#{id}, ctx[])",
          else: "matmul(_tc_#{id}, _ta_#{id}, _tb_#{id}, ctx[])"

      """
      #{indent}comptime if #{arch_is_apple_expr()}:
      #{apple_8x8_body}
      #{indent}elif #{arch_is_nvidia_expr()}:
      #{indent}    var _ta_#{id} = TileTensor(Pointer[Float32, ImmAnyOrigin](unsafe_from_address=Int(#{a_buf}.unsafe_ptr())), #{SymDim.to_mojo_row_major([m, k])})
      #{indent}    var _tb_#{id} = TileTensor(Pointer[Float32, ImmAnyOrigin](unsafe_from_address=Int(#{b_buf}.unsafe_ptr())), #{SymDim.to_mojo_row_major(b_dims)})
      #{indent}    var _tc_#{id} = TileTensor(Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(#{c_buf}.unsafe_ptr())), #{SymDim.to_mojo_row_major([m, n])})
      #{indent}    vendor_blas.matmul[use_tf32=False](ctx[], _tc_#{id}, _ta_#{id}, _tb_#{id}, c_row_major=True, transpose_b=#{tb_str})
      #{indent}elif #{arch_is_amd_expr()}:
      #{indent}    var _ta_#{id} = TileTensor(Pointer[Float32, ImmAnyOrigin](unsafe_from_address=Int(#{a_buf}.unsafe_ptr())), #{SymDim.to_mojo_row_major([m, k])})
      #{indent}    var _tb_#{id} = TileTensor(Pointer[Float32, ImmAnyOrigin](unsafe_from_address=Int(#{b_buf}.unsafe_ptr())), #{SymDim.to_mojo_row_major(b_dims)})
      #{indent}    var _tc_#{id} = TileTensor(Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(#{c_buf}.unsafe_ptr())), #{SymDim.to_mojo_row_major([m, n])})
      #{indent}    ctx[].synchronize()
      #{indent}    #{amd_call}
      #{indent}else:
      #{indent}    ctx[].enqueue_function[_dfm_apple_gemm_fb[DType.float32, #{tb_str}]](#{a_buf}.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), #{b_buf}.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), #{c_buf}.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), Int64(#{m_e}), Int64(#{n_e}), Int64(#{k_e}), grid_dim=((#{m_e}) * (#{n_e}) + 255) // 256, block_dim=256)
      """
      |> String.trim_trailing()
    end
  end

  defp emit_linalg_gemm_2d(st, plan, scratch, %{apple_fb?: apple_fb?, allow_tf32?: allow_tf32?}) do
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
                c_off = SymDim.to_mojo_int(Map.fetch!(dot_offs, :c))
                c_cnt = SymDim.to_mojo_int(SymDim.max_one(st.size))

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
                a_off = SymDim.to_mojo_int(Map.fetch!(dot_offs, :a))
                a_cnt = SymDim.to_mojo_int(SymDim.max_one(Types.shape_size(st.lhs_shape)))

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
                b_off = SymDim.to_mojo_int(Map.fetch!(dot_offs, :b))
                b_cnt = SymDim.to_mojo_int(SymDim.max_one(Types.shape_size(st.rhs_shape)))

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

            m_e = SymDim.to_mojo_int(m)
            n_e = SymDim.to_mojo_int(n)
            k_e = SymDim.to_mojo_int(k)

            hw_launch =
              """
                      var _ta_#{st.id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(#{a_buf}.unsafe_ptr())), #{SymDim.to_mojo_row_major([m, k])})
                      var _tb_#{st.id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(#{b_buf}.unsafe_ptr())), #{SymDim.to_mojo_row_major(b_dims)})
                      var _tc_#{st.id} = TileTensor(Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(#{c_buf}.unsafe_ptr())), #{SymDim.to_mojo_row_major([m, n])})
                      if ctx[].api() == "hip":
                          ctx[].synchronize()
              #{dispatch_call}
              """
              |> String.trim_trailing()

            if st.type in [{:f, 16}, {:bf, 16}] do
              """
                      comptime if #{arch_is_gfx10_expr()}:
                          ctx[].enqueue_function[_dfm_apple_gemm_fb[#{dt}, #{tb_bool}]](#{a_buf}.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), #{b_buf}.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), #{c_buf}.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), Int64(#{m_e}), Int64(#{n_e}), Int64(#{k_e}), grid_dim=((#{m_e}) * (#{n_e}) + 255) // 256, block_dim=256)
                      else:
              #{String.replace(hw_launch, "\n", "\n    ") |> then(&("    " <> &1))}
              """
              |> String.trim_trailing()
            else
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

  defp arch_is_apple_expr do
    ~s|_accelerator_arch().startswith("metal") or _accelerator_arch().startswith("apple")|
  end

  defp arch_is_nvidia_expr do
    ~s|_accelerator_arch().startswith("nvidia:") or _accelerator_arch().startswith("sm_")|
  end

  defp arch_is_amd_expr do
    ~s|_accelerator_arch().startswith("amdgpu:") or _accelerator_arch().startswith("gfx") or _accelerator_arch().startswith("mi")|
  end

  defp arch_is_gfx10_expr do
    ~s|_accelerator_arch().startswith("amdgpu:gfx10") or _accelerator_arch().startswith("gfx10")|
  end

  defp arch_eq_expr("nvidia", short) do
    ~s|(_accelerator_arch() == "nvidia:#{short}" or _accelerator_arch() == "nvidia:#{short}a" or _accelerator_arch() == "#{short}" or _accelerator_arch() == "#{short}a")|
  end

  defp arch_eq_expr(vendor, short) do
    ~s|(_accelerator_arch() == "#{vendor}:#{short}" or _accelerator_arch() == "#{short}")|
  end

  defp fp8_vendor_cublaslt_arch_cond do
    [
      arch_eq_expr("nvidia", "sm_89"),
      arch_eq_expr("nvidia", "sm_120"),
      arch_eq_expr("nvidia", "sm_121")
    ]
    |> Enum.join(" or ")
  end

  defp fp8_native_arch_cond({:f8_e4m3fn, 8}, include_sm90?) do
    if include_sm90? do
      [
        arch_eq_expr("nvidia", "sm_90"),
        arch_eq_expr("nvidia", "sm_100"),
        arch_eq_expr("amdgpu", "mi355x")
      ]
      |> Enum.join(" or ")
    else
      [
        arch_eq_expr("nvidia", "sm_100"),
        arch_eq_expr("amdgpu", "mi355x")
      ]
      |> Enum.join(" or ")
    end
  end

  defp fp8_native_arch_cond({:f, 8}, _include_sm90?) do
    [
      arch_eq_expr("nvidia", "sm_90"),
      arch_eq_expr("amdgpu", "mi355x")
    ]
    |> Enum.join(" or ")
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
          "#{indent}var _tfa_#{st.id} = TileTensor(Pointer[Scalar[DType.float8_e4m3fn], ImmAnyOrigin](unsafe_from_address=Int(d_#{st.lhs}.unsafe_ptr())), #{SymDim.to_mojo_row_major([m, k])})",
          "#{indent}var _tfb_#{st.id} = TileTensor(Pointer[Scalar[DType.float8_e4m3fn], ImmAnyOrigin](unsafe_from_address=Int(#{b_buf}.unsafe_ptr())), #{SymDim.to_mojo_row_major([n, k])})",
          "#{indent}var _tfc_#{st.id} = TileTensor(#{out_buf}, #{SymDim.to_mojo_row_major([m, n])})",
          "#{indent}vendor_matmul[transpose_b=True](_tfc_#{st.id}, _tfa_#{st.id}, _tfb_#{st.id}, ctx[])"
        ],
      "\n"
    )
  end

  defp emit_gpu_fp8_gemm_2d(st, scratch, %{apple_fb?: apple_fb?}) do
    {m, k} = st.lhs_shape
    transpose_b? = simple_transpose_b?(st)
    n = if transpose_b?, do: elem(st.rhs_shape, 0), else: elem(st.rhs_shape, 1)
    b_dims = if transpose_b?, do: [n, k], else: [k, n]
    in_dt = Types.mojo_dtype(st.lhs_type)
    in_sc = Types.mojo_scalar(st.lhs_type)
    out_dt = Types.mojo_dtype(st.type)
    offs = Map.fetch!(scratch.fp8_offsets, st.id)
    a_off = SymDim.to_mojo_int(Map.fetch!(offs, :a))
    b_off = SymDim.to_mojo_int(Map.fetch!(offs, :b))
    a_sz = Types.shape_size(st.lhs_shape)
    b_sz = Types.shape_size(st.rhs_shape)
    a_cnt = SymDim.to_mojo_int(SymDim.max_one(a_sz))
    b_cnt = SymDim.to_mojo_int(SymDim.max_one(b_sz))
    a_grid = SymDim.to_mojo_int(SymDim.ceil_div(SymDim.ceil_div(a_sz, 4), @block_1d))
    b_grid = SymDim.to_mojo_int(SymDim.ceil_div(SymDim.ceil_div(b_sz, 4), @block_1d))
    a_e = SymDim.to_mojo_int(a_sz)
    b_e = SymDim.to_mojo_int(b_sz)
    n_e = SymDim.to_mojo_int(n)
    k_e = SymDim.to_mojo_int(k)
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

            """
                    var _fa_#{st.id} = DeviceBuffer[DType.float32](ctx[], _sptr.unsafe_offset(#{a_off}).unsafe_bitcast[Float32](), #{a_cnt}, owning=False)
                    var _fb_#{st.id} = DeviceBuffer[DType.float32](ctx[], _sptr.unsafe_offset(#{b_off}).unsafe_bitcast[Float32](), #{b_cnt}, owning=False)
                    ctx[].enqueue_function[_dfm_gpu_fp8_to_f32[#{in_dt}]](d_#{st.lhs}, _fa_#{st.id}, Int64(#{a_e}), grid_dim=#{a_grid}, block_dim=#{@block_1d})
                    ctx[].enqueue_function[_dfm_gpu_fp8_to_f32[#{in_dt}]](d_#{st.rhs}, _fb_#{st.id}, Int64(#{b_e}), grid_dim=#{b_grid}, block_dim=#{@block_1d})
                    var _tfa_#{st.id} = TileTensor(Pointer[Float32, ImmAnyOrigin](unsafe_from_address=Int(_fa_#{st.id}.unsafe_ptr())), #{SymDim.to_mojo_row_major([m, k])})
                    var _tfb_#{st.id} = TileTensor(Pointer[Float32, ImmAnyOrigin](unsafe_from_address=Int(_fb_#{st.id}.unsafe_ptr())), #{SymDim.to_mojo_row_major(b_dims)})
                    var _tfc_#{st.id} = TileTensor(d_#{st.out_node}, #{SymDim.to_mojo_row_major([m, n])})
                    if ctx[].api() == "hip":
                        ctx[].synchronize()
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
            c_off = SymDim.to_mojo_int(Map.fetch!(offs, :c))
            c_cnt = SymDim.to_mojo_int(SymDim.max_one(st.size))
            c_grid = SymDim.to_mojo_int(SymDim.ceil_div(SymDim.ceil_div(st.size, 4), @block_1d))
            c_e = SymDim.to_mojo_int(st.size)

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
            c_off = SymDim.to_mojo_int(Map.fetch!(offs, :c))
            c_cnt = SymDim.to_mojo_int(SymDim.max_one(st.size))
            c_grid = SymDim.to_mojo_int(SymDim.ceil_div(SymDim.ceil_div(st.size, 4), @block_1d))
            c_e = SymDim.to_mojo_int(st.size)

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
                              ctx[].enqueue_function[_dfm_apple_gemm_fb[DType.float16, True]](_fa_#{st.id}, _fb_#{st.id}, _fc_#{st.id}, Int64(#{SymDim.to_mojo_int(m)}), Int64(#{SymDim.to_mojo_int(n)}), Int64(#{SymDim.to_mojo_int(k)}), grid_dim=((#{SymDim.to_mojo_int(m)}) * (#{SymDim.to_mojo_int(n)}) + 255) // 256, block_dim=256)
                          else:
                              var _tfa_#{st.id} = TileTensor(Pointer[Float16, ImmAnyOrigin](unsafe_from_address=Int(_fa_#{st.id}.unsafe_ptr())), #{SymDim.to_mojo_row_major([m, k])})
                              var _tfb_#{st.id} = TileTensor(Pointer[Float16, ImmAnyOrigin](unsafe_from_address=Int(_fb_#{st.id}.unsafe_ptr())), #{SymDim.to_mojo_row_major(b_dims)})
                              var _tfc_#{st.id} = TileTensor(_fc_#{st.id}, #{SymDim.to_mojo_row_major([m, n])})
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
                          elif #{fp8_vendor_cublaslt_arch_cond()}:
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
                          elif #{fp8_vendor_cublaslt_arch_cond()}:
                              if ((#{n_e}) % 16 == 0) and ((#{k_e}) % 16 == 0):
                  #{sm89_body}
                              else:
                  #{indent_gpu_block(upcast_else_body, "    ")}
                  """
              end

            sm90_body =
              if st.type == {:bf, 16} do
                """
                            var _tfa_#{st.id} = TileTensor(Pointer[#{in_sc}, ImmAnyOrigin](unsafe_from_address=Int(d_#{st.lhs}.unsafe_ptr())), #{SymDim.to_mojo_row_major([m, k])})
                            var _tfb_#{st.id} = TileTensor(Pointer[#{in_sc}, ImmAnyOrigin](unsafe_from_address=Int(d_#{st.rhs}.unsafe_ptr())), #{SymDim.to_mojo_row_major(b_dims)})
                            var _tfc_#{st.id} = TileTensor(d_#{st.out_node}, #{SymDim.to_mojo_row_major([m, n])})
                            #{mm_call}
                """
                |> String.trim_trailing()
              else
                """
                            var _fc_#{st.id} = DeviceBuffer[DType.bfloat16](ctx[], _sptr.unsafe_offset(#{c_off}).unsafe_bitcast[BFloat16](), #{c_cnt}, owning=False)
                            var _tfa_#{st.id} = TileTensor(Pointer[#{in_sc}, ImmAnyOrigin](unsafe_from_address=Int(d_#{st.lhs}.unsafe_ptr())), #{SymDim.to_mojo_row_major([m, k])})
                            var _tfb_#{st.id} = TileTensor(Pointer[#{in_sc}, ImmAnyOrigin](unsafe_from_address=Int(d_#{st.rhs}.unsafe_ptr())), #{SymDim.to_mojo_row_major(b_dims)})
                            var _tfc_#{st.id} = TileTensor(_fc_#{st.id}, #{SymDim.to_mojo_row_major([m, n])})
                            #{mm_call}
                            ctx[].enqueue_function[#{out_k_bf16}](_fc_#{st.id}, d_#{st.out_node}, Int64(#{c_e}), grid_dim=#{c_grid}, block_dim=#{@block_1d})
                """
                |> String.trim_trailing()
              end

            """
                    comptime if #{native_cond}:
                        var _fc_#{st.id} = DeviceBuffer[DType.float16](ctx[], _sptr.unsafe_offset(#{c_off}).unsafe_bitcast[Float16](), #{c_cnt}, owning=False)
                        var _tfa_#{st.id} = TileTensor(Pointer[#{in_sc}, ImmAnyOrigin](unsafe_from_address=Int(d_#{st.lhs}.unsafe_ptr())), #{SymDim.to_mojo_row_major([m, k])})
                        var _tfb_#{st.id} = TileTensor(Pointer[#{in_sc}, ImmAnyOrigin](unsafe_from_address=Int(d_#{st.rhs}.unsafe_ptr())), #{SymDim.to_mojo_row_major(b_dims)})
                        var _tfc_#{st.id} = TileTensor(_fc_#{st.id}, #{SymDim.to_mojo_row_major([m, n])})
                        if ctx[].api() == "hip":
                            ctx[].synchronize()
                        #{mm_call}
                        ctx[].enqueue_function[#{out_k_f16}](_fc_#{st.id}, d_#{st.out_node}, Int64(#{c_e}), grid_dim=#{c_grid}, block_dim=#{@block_1d})
            #{sm89_branch}        elif #{arch_eq_expr("nvidia", "sm_90")}:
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

            include_sm90? = not (st.lhs_type == {:f8_e4m3fn, 8} and transpose_b?)
            native_cond = fp8_native_arch_cond(st.lhs_type, include_sm90?)

            upcast_else_body =
              """
                          var _fa_#{st.id} = DeviceBuffer[DType.float16](ctx[], _sptr.unsafe_offset(#{a_off}).unsafe_bitcast[Float16](), #{a_cnt}, owning=False)
                          var _fb_#{st.id} = DeviceBuffer[DType.float16](ctx[], _sptr.unsafe_offset(#{b_off}).unsafe_bitcast[Float16](), #{b_cnt}, owning=False)
                          ctx[].enqueue_function[_dfm_gpu_fp8_to_f16[#{in_dt}]](d_#{st.lhs}, _fa_#{st.id}, Int64(#{a_e}), grid_dim=#{a_grid}, block_dim=#{@block_1d})
                          ctx[].enqueue_function[_dfm_gpu_fp8_to_f16[#{in_dt}]](d_#{st.rhs}, _fb_#{st.id}, Int64(#{b_e}), grid_dim=#{b_grid}, block_dim=#{@block_1d})
                          comptime if #{arch_is_gfx10_expr()}:
                              ctx[].enqueue_function[_dfm_apple_gemm_fb[DType.float16, #{if transpose_b?, do: "True", else: "False"}]](_fa_#{st.id}, _fb_#{st.id}, #{c_buf}, Int64(#{SymDim.to_mojo_int(m)}), Int64(#{SymDim.to_mojo_int(n)}), Int64(#{SymDim.to_mojo_int(k)}), grid_dim=((#{SymDim.to_mojo_int(m)}) * (#{SymDim.to_mojo_int(n)}) + 255) // 256, block_dim=256)
                          else:
                              var _tfa_#{st.id} = TileTensor(Pointer[Float16, ImmAnyOrigin](unsafe_from_address=Int(_fa_#{st.id}.unsafe_ptr())), #{SymDim.to_mojo_row_major([m, k])})
                              var _tfb_#{st.id} = TileTensor(Pointer[Float16, ImmAnyOrigin](unsafe_from_address=Int(_fb_#{st.id}.unsafe_ptr())), #{SymDim.to_mojo_row_major(b_dims)})
                              var _tfc_#{st.id} = TileTensor(#{c_buf}, #{SymDim.to_mojo_row_major([m, n])})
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
                          var _tfa_#{st.id} = TileTensor(Pointer[#{in_sc}, ImmAnyOrigin](unsafe_from_address=Int(d_#{st.lhs}.unsafe_ptr())), #{SymDim.to_mojo_row_major([m, k])})
                          var _tfb_#{st.id} = TileTensor(Pointer[#{in_sc}, ImmAnyOrigin](unsafe_from_address=Int(d_#{st.rhs}.unsafe_ptr())), #{SymDim.to_mojo_row_major(b_dims)})
                          var _tfc_#{st.id} = TileTensor(#{c_buf}, #{SymDim.to_mojo_row_major([m, n])})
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
      |> guard_launch([m, k, n])

    {"", launch}
  end

  defp emit_gpu_fp8_batched_gemm(st, scratch, %{apple_fb?: apple_fb?}) do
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
    a_off = SymDim.to_mojo_int(Map.fetch!(offs, :a))
    b_off = SymDim.to_mojo_int(Map.fetch!(offs, :b))
    a_sz = Types.shape_size(st.lhs_shape)
    b_sz = Types.shape_size(st.rhs_shape)
    a_cnt = SymDim.to_mojo_int(SymDim.max_one(a_sz))
    b_cnt = SymDim.to_mojo_int(SymDim.max_one(b_sz))
    a_grid = SymDim.to_mojo_int(SymDim.ceil_div(SymDim.ceil_div(a_sz, 4), @block_1d))
    b_grid = SymDim.to_mojo_int(SymDim.ceil_div(SymDim.ceil_div(b_sz, 4), @block_1d))
    a_e = SymDim.to_mojo_int(a_sz)
    b_e = SymDim.to_mojo_int(b_sz)
    batch_e = SymDim.to_mojo_int(batch_total)

    {work_dt, work_sc, work_bw, cast_fn} =
      if st.type == {:f, 32} do
        {"DType.float32", "Float32", 4, "_dfm_gpu_fp8_to_f32"}
      else
        {"DType.float16", "Float16", 2, "_dfm_gpu_fp8_to_f16"}
      end

    mk_cnt = SymDim.to_mojo_int(SymDim.max_one(SymDim.mul(m, k)))
    kn_cnt = SymDim.to_mojo_int(SymDim.max_one(SymDim.mul(k, n)))
    mn_cnt = SymDim.to_mojo_int(SymDim.max_one(SymDim.mul(m, n)))
    mk_bytes = SymDim.to_mojo_int(SymDim.mul(SymDim.mul(m, k), work_bw))
    kn_bytes = SymDim.to_mojo_int(SymDim.mul(SymDim.mul(k, n), work_bw))
    mn_bytes = SymDim.to_mojo_int(SymDim.mul(SymDim.mul(m, n), work_bw))

    {c_decl, c_buf, c_post} =
      if st.type in [{:f, 16}, {:f, 32}] do
        {[], "d_#{st.out_node}", []}
      else
        c_off = SymDim.to_mojo_int(Map.fetch!(offs, :c))
        c_cnt = SymDim.to_mojo_int(SymDim.max_one(st.size))
        c_grid = SymDim.to_mojo_int(SymDim.ceil_div(SymDim.ceil_div(st.size, 4), @block_1d))
        c_e = SymDim.to_mojo_int(st.size)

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
          m_e = SymDim.to_mojo_int(m)
          n_e = SymDim.to_mojo_int(n)
          k_e = SymDim.to_mojo_int(k)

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
            "                var _ta_#{st.id} = TileTensor(Pointer[#{work_sc}, ImmAnyOrigin](unsafe_from_address=_ba_#{st.id} + _bi_#{st.id} * #{mk_bytes}), #{SymDim.to_mojo_row_major([m, k])})",
            "                var _tb_#{st.id} = TileTensor(Pointer[#{work_sc}, ImmAnyOrigin](unsafe_from_address=_bb_#{st.id} + _bi_#{st.id} * #{kn_bytes}), #{SymDim.to_mojo_row_major(b_dims_2d)})",
            "                var _vc_#{st.id} = DeviceBuffer[#{work_dt}](ctx[], Pointer[#{work_sc}, MutAnyOrigin](unsafe_from_address=_bc_#{st.id} + _bi_#{st.id} * #{mn_bytes}), #{mn_cnt}, owning=False)",
            "                var _tc_#{st.id} = TileTensor(_vc_#{st.id}, #{SymDim.to_mojo_row_major([m, n])})",
            "                #{mm_call}"
          ]
        else
          [
            "        var _ba_#{st.id} = Int(_fa_#{st.id}.unsafe_ptr())",
            "        var _bb_#{st.id} = Int(_fb_#{st.id}.unsafe_ptr())",
            "        var _bc_#{st.id} = Int(#{c_buf}.unsafe_ptr())",
            "        if ctx[].api() == \"hip\":",
            "            ctx[].synchronize()",
            "        for _bi_#{st.id} in range(#{batch_e}):",
            "            var _ta_#{st.id} = TileTensor(Pointer[#{work_sc}, ImmAnyOrigin](unsafe_from_address=_ba_#{st.id} + _bi_#{st.id} * #{mk_bytes}), #{SymDim.to_mojo_row_major([m, k])})",
            "            var _tb_#{st.id} = TileTensor(Pointer[#{work_sc}, ImmAnyOrigin](unsafe_from_address=_bb_#{st.id} + _bi_#{st.id} * #{kn_bytes}), #{SymDim.to_mojo_row_major(b_dims_2d)})",
            "            var _vc_#{st.id} = DeviceBuffer[#{work_dt}](ctx[], Pointer[#{work_sc}, MutAnyOrigin](unsafe_from_address=_bc_#{st.id} + _bi_#{st.id} * #{mn_bytes}), #{mn_cnt}, owning=False)",
            "            var _tc_#{st.id} = TileTensor(_vc_#{st.id}, #{SymDim.to_mojo_row_major([m, n])})",
            "            #{mm_call}"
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
      |> guard_launch([batch_total, m, k, n])

    {"", launch}
  end

  defp emit_linalg_gemm_2d_fused(
         st,
         all_nodes,
         %{apple_fb?: apple_fb?, allow_tf32?: allow_tf32?} = cg_ctx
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
    if apple_fb? or (not allow_tf32? and dot.type == {:f, 32}) or
         (:os.type() == {:unix, :darwin} and captured_ids != []) do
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
                var _ta_#{st.id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(d_#{dot.lhs}.unsafe_ptr())), #{SymDim.to_mojo_row_major([m, k])})
                var _tb_#{st.id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(d_#{dot.rhs}.unsafe_ptr())), #{SymDim.to_mojo_row_major(b_dims)})
                var _tc_#{st.id} = TileTensor(Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(d_#{st.out_node}.unsafe_ptr())), #{SymDim.to_mojo_row_major([m, n])})
                if ctx[].api() == "hip":
                    ctx[].synchronize()
                #{mm_call}
        """
        |> String.trim_trailing()

      fused_block =
        [ptr_binds, ep_fn_code, call_block]
        |> Enum.reject(&(&1 == ""))
        |> Enum.join("\n")

      if dot.type in [{:f, 16}, {:bf, 16}] do
        dt = Types.mojo_dtype(dot.type)
        tb_bool = if transpose_b?, do: "True", else: "False"
        m_e = SymDim.to_mojo_int(m)
        n_e = SymDim.to_mojo_int(n)
        k_e = SymDim.to_mojo_int(k)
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
          |> guard_launch([m, k, n])

        {ep_kernel, launch}
      else
        launch = guard_launch(fused_block, [m, k, n])
        {"", launch}
      end
    end
  end

  defp emit_inplace_epilogue_kernel(st, all_nodes) do
    dot_out = st.dot.out_node
    ep = st.epilogue
    kname = "_gpu_stage_#{st.id}_ep"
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
              if SymDim.static_eq?(Types.shape_size(node.shape), 1) do
                "SIMD[#{Types.mojo_dtype(node.type)}, #{w}](#{p}[unsafe_offset=0])"
              else
                emit_vec_load(p, "idx", node.type, @vec_width)
              end

            "        var v_#{eid} = #{expr}"
          end)

        out_type = Map.fetch!(all_nodes, st.out_node).type

        {w, " * #{@vec_width}", SymDim.to_mojo_int(SymDim.ceil_div(n_vecs, @block_1d)), loads,
         "        #{emit_vec_store("b_#{st.out_node}", "idx", "v_#{st.out_node}", out_type, @vec_width)}"}
      else
        loads =
          Enum.map(direct_ext, fn eid ->
            node = Map.fetch!(all_nodes, eid)
            p = buf_fn.(eid)

            expr =
              if SymDim.static_eq?(Types.shape_size(node.shape), 1) do
                "#{p}[unsafe_offset=0]"
              else
                "#{p}[unsafe_offset=idx]"
              end

            "        var v_#{eid} = #{expr}"
          end)

        {nil, "", SymDim.to_mojo_int(SymDim.ceil_div(ep.size, @block_1d)), loads,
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
          if idx < #{SymDim.to_mojo_int(ep.size)}:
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

  defp emit_linalg_batched_gemm(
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
            a_off = SymDim.to_mojo_int(Map.fetch!(dot_offs, :a))
            a_cnt = SymDim.to_mojo_int(SymDim.max_one(Types.shape_size(st.lhs_shape)))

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
            b_off = SymDim.to_mojo_int(Map.fetch!(dot_offs, :b))
            b_cnt = SymDim.to_mojo_int(SymDim.max_one(Types.shape_size(st.rhs_shape)))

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
      mk_bytes = SymDim.to_mojo_int(SymDim.mul(mk, bw))
      kn_bytes = SymDim.to_mojo_int(SymDim.mul(kn, bw))
      mn_bytes = SymDim.to_mojo_int(SymDim.mul(mn, bw))
      mk_cnt = SymDim.to_mojo_int(SymDim.max_one(mk))
      kn_cnt = SymDim.to_mojo_int(SymDim.max_one(kn))
      mn_cnt = SymDim.to_mojo_int(SymDim.max_one(mn))
      b_e = SymDim.to_mojo_int(batch_total)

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
            "matmul[transpose_b=True](TileTensor(_vc_#{st.id}, #{SymDim.to_mojo_row_major([m, n])}), TileTensor(_va_#{st.id}, #{SymDim.to_mojo_row_major([m, k])}), TileTensor(_vb_#{st.id}, #{SymDim.to_mojo_row_major(b_dims_2d)}), ctx[])",
          else:
            "matmul(TileTensor(_vc_#{st.id}, #{SymDim.to_mojo_row_major([m, n])}), TileTensor(_va_#{st.id}, #{SymDim.to_mojo_row_major([m, k])}), TileTensor(_vb_#{st.id}, #{SymDim.to_mojo_row_major(b_dims_2d)}), ctx[])"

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
        #{indent}var _ta_#{st.id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(#{a_buf}.unsafe_ptr())), #{SymDim.to_mojo_row_major([batch_total, m, k])})
        #{indent}var _tb_#{st.id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(#{b_buf}.unsafe_ptr())), #{SymDim.to_mojo_row_major(b_dims_3d)})
        #{indent}var _tc_#{st.id} = TileTensor(Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(d_#{st.out_node}.unsafe_ptr())), #{SymDim.to_mojo_row_major([batch_total, m, n])})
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
          m_e = SymDim.to_mojo_int(m)
          n_e = SymDim.to_mojo_int(n)
          k_e = SymDim.to_mojo_int(k)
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

      wrap_gfx10 = fn regular_block ->
        """
                comptime if #{arch_is_gfx10_expr()}:
        #{gfx10_loop_block.("            ")}
                else:
        #{String.replace(regular_block, "\n", "\n    ") |> then(&("    " <> &1))}
        """
        |> String.trim_trailing()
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

  defp emit_gpu_gemm_2d_fallback(st) do
    {m, k} = st.lhs_shape
    transpose_b? = simple_transpose_b?(st)
    n = if transpose_b?, do: elem(st.rhs_shape, 0), else: elem(st.rhs_shape, 1)
    kname = "_gpu_stage_#{st.id}"
    sc = Types.mojo_scalar(st.type)
    acc_type = Types.compute_type(st.type)
    zero = Types.format_literal(0, acc_type)
    m_e = SymDim.to_mojo_int(m)
    k_e = SymDim.to_mojo_int(k)
    n_e = SymDim.to_mojo_int(n)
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

    gx = SymDim.to_mojo_int(SymDim.ceil_div(n, @tile_2d))
    gy = "min(#{SymDim.to_mojo_int(SymDim.ceil_div(m, @tile_2d))}, 65535)"

    launch =
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=(#{gx}, #{gy}), block_dim=(#{@tile_2d}, #{@tile_2d}))"
      |> guard_launch([m, n])

    {kernel, launch}
  end

  defp emit_gpu_batched_gemm_fallback(st) do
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
    b_e = SymDim.to_mojo_int(batch_total)
    m_e = SymDim.to_mojo_int(m)
    k_e = SymDim.to_mojo_int(k)
    n_e = SymDim.to_mojo_int(n)
    mk_e = SymDim.to_mojo_int(SymDim.mul(m, k))
    kn_e = SymDim.to_mojo_int(SymDim.mul(k, n))
    mn_e = SymDim.to_mojo_int(SymDim.mul(m, n))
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

    gx = SymDim.to_mojo_int(SymDim.ceil_div(n, @tile_2d))
    gy = "min(#{SymDim.to_mojo_int(SymDim.ceil_div(m, @tile_2d))}, 65535)"
    gz = "min(#{b_e}, 65535)"

    launch =
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=(#{gx}, #{gy}, #{gz}), block_dim=(#{@tile_2d}, #{@tile_2d}, 1))"
      |> guard_launch([batch_total, m, n])

    {kernel, launch}
  end

  defp emit_gpu_general_dot(st) do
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
      if SymDim.static_eq?(ts, 1), do: c, else: "(#{c}) * #{SymDim.to_mojo_int(ts)}"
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
          if _o < #{SymDim.to_mojo_int(st.size)}:
              var _l_base = #{join.(lhs_base_terms)}
              var _r_base = #{join.(rhs_base_terms)}
              var _acc = #{zero}
              for _k in range(#{SymDim.to_mojo_int(c_size)}):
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

    grid = SymDim.to_mojo_int(SymDim.ceil_div(st.size, @block_1d))

    launch =
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=#{@block_1d})"
      |> guard_launch([st.size])

    {kernel, launch}
  end

  ## GPU Control Flow (:cond and :while)

  defp emit_gpu_cond(st, all_nodes, scratch, cg_ctx) do
    {kernels, launch} =
      emit_gpu_cond_chain(st.clauses, st.else_sub, st.outputs, all_nodes, scratch, cg_ctx, 0)

    {flatten_gpu_kernel_defs(kernels), launch}
  end

  defp emit_gpu_cond_chain([], else_sub, out_ids, all_nodes, scratch, cg_ctx, depth) do
    pad = String.duplicate("    ", depth)
    {k_list, branch_launch} = emit_gpu_subgraph(else_sub, out_ids, all_nodes, scratch, cg_ctx)
    {k_list, indent_gpu_block(branch_launch, pad)}
  end

  defp emit_gpu_cond_chain([clause | rest], else_sub, out_ids, all_nodes, scratch, cg_ctx, depth) do
    pad = String.duplicate("    ", depth)
    [pred_id] = clause.pred_sub.output_ids
    pred_node = Map.fetch!(all_nodes, pred_id)

    {pred_read, truthy_cond, _falsy_cond} =
      emit_gpu_pred_read("_gpred_#{pred_id}", pred_id, pred_node.type, "        ")

    {pk_list, p_launch} = emit_gpu_stage_list(clause.pred_sub.stages, all_nodes, scratch, cg_ctx)

    {bk_list, b_launch} =
      emit_gpu_subgraph(clause.branch_sub, out_ids, all_nodes, scratch, cg_ctx)

    {ek_list, e_launch} =
      emit_gpu_cond_chain(rest, else_sub, out_ids, all_nodes, scratch, cg_ctx, depth + 1)

    launch =
      join_launch_docs(
        [
          indent_gpu_block(p_launch, pad),
          indent_gpu_block(pred_read, pad),
          "#{pad}        if #{truthy_cond}:",
          indent_gpu_block(b_launch, pad <> "    "),
          "#{pad}        else:",
          e_launch
        ],
        "\n"
      )

    {pk_list ++ bk_list ++ ek_list, launch}
  end

  defp emit_gpu_while(st, all_nodes, scratch, cg_ctx) do
    [cond_out_id] = st.cond_sub.output_ids
    cond_node = Map.fetch!(all_nodes, cond_out_id)

    {cond_read_lines, _truthy_cond, falsy_cond} =
      emit_gpu_pred_read("_wcond_#{st.id}", cond_out_id, cond_node.type, "            ")

    {ck_list, cond_launch} = emit_gpu_stage_list(st.cond_sub.stages, all_nodes, scratch, cg_ctx)
    {bk_list, body_launch} = emit_gpu_stage_list(st.body_sub.stages, all_nodes, scratch, cg_ctx)

    init_copies =
      Enum.zip(st.init_ids, st.state_ids)
      |> Enum.map(fn {init_id, sid} ->
        node = Map.fetch!(all_nodes, sid)
        emit_gpu_d2d_copy(init_id, sid, Types.shape_size(node.shape))
      end)
      |> Enum.reject(&(&1 == ""))
      |> Enum.join("\n")

    step_copies =
      Enum.zip(st.body_sub.output_ids, st.state_ids)
      |> Enum.map(fn {bout_id, sid} ->
        node = Map.fetch!(all_nodes, sid)
        emit_gpu_d2d_copy(bout_id, sid, Types.shape_size(node.shape))
      end)
      |> Enum.reject(&(&1 == ""))
      |> Enum.join("\n")

    out_copies =
      Enum.zip(st.state_ids, st.outputs)
      |> Enum.map(fn {sid, oid} ->
        node = Map.fetch!(all_nodes, oid)
        emit_gpu_d2d_copy(sid, oid, Types.shape_size(node.shape))
      end)
      |> Enum.reject(&(&1 == ""))
      |> Enum.join("\n")

    cond_read =
      """
      #{cond_read_lines}
                  if #{falsy_cond}:
                      break
      """
      |> String.trim_trailing()

    loop_body =
      join_launch_docs(
        [
          indent_gpu_block(cond_launch, "    "),
          cond_read,
          indent_gpu_block(body_launch, "    "),
          indent_gpu_block(step_copies, "    ")
        ],
        "\n"
      )

    launch =
      join_launch_docs(
        [
          init_copies,
          "        while True:",
          loop_body,
          out_copies
        ],
        "\n"
      )

    kernels = flatten_gpu_kernel_defs(ck_list ++ bk_list)
    {kernels, launch}
  end

  defp emit_gpu_pred_read(var_name, buf_id, type, indent) do
    zero = Types.format_literal(0, type)

    if Types.complex_type?(type) do
      comp_type = Types.complex_component_type(type)
      comp_sc = Types.mojo_scalar(comp_type)
      comp_zero = Types.format_literal(0, comp_type)

      read =
        """
        #{indent}var #{var_name} = #{zero}
        #{indent}d_#{buf_id}.enqueue_copy_to(Pointer[#{comp_sc}, MutAnyOrigin](unsafe_from_address=Int(Pointer(to=#{var_name}))))
        #{indent}ctx[].synchronize()
        """
        |> String.trim_trailing()

      {read, "(#{var_name}.re != #{comp_zero} or #{var_name}.im != #{comp_zero})",
       "(#{var_name}.re == #{comp_zero} and #{var_name}.im == #{comp_zero})"}
    else
      ct = Types.compute_type(type)
      cmp_zero = Types.format_literal(0, ct)
      cmp_val = Types.to_compute(var_name, type)

      read =
        """
        #{indent}var #{var_name} = #{zero}
        #{indent}d_#{buf_id}.enqueue_copy_to(Pointer(to=#{var_name}))
        #{indent}ctx[].synchronize()
        """
        |> String.trim_trailing()

      {read, "#{cmp_val} != #{cmp_zero}", "#{cmp_val} == #{cmp_zero}"}
    end
  end

  defp emit_gpu_subgraph(sub, target_out_ids, all_nodes, scratch, cg_ctx) do
    {k_list, stage_launch} = emit_gpu_stage_list(sub.stages, all_nodes, scratch, cg_ctx)

    copies =
      Enum.zip(sub.output_ids, target_out_ids)
      |> Enum.map(fn {src_id, dst_id} ->
        node = Map.fetch!(all_nodes, dst_id)
        emit_gpu_d2d_copy(src_id, dst_id, Types.shape_size(node.shape))
      end)
      |> Enum.reject(&(&1 == ""))
      |> Enum.join("\n")

    launch =
      case join_launch_docs([stage_launch, copies], "\n") do
        "" -> "        pass"
        [] -> "        pass"
        code -> code
      end

    {k_list, launch}
  end

  defp emit_gpu_stage_list(stages, all_nodes, scratch, cg_ctx) do
    {k_list, l_list} =
      stages
      |> Enum.map(&emit_stage_kernel(&1, all_nodes, scratch, cg_ctx))
      |> Enum.unzip()

    {k_list, join_launch_docs(l_list, "\n")}
  end

  defp emit_gpu_d2d_copy(same_id, same_id, _size), do: ""

  defp emit_gpu_d2d_copy(src_id, dst_id, size) do
    if SymDim.static_eq?(size, 0) do
      ""
    else
      "        d_#{dst_id}.enqueue_copy_from(d_#{src_id})"
      |> guard_launch([size])
    end
  end

  defp indent_gpu_block("", _prefix), do: ""
  defp indent_gpu_block([], _prefix), do: []
  defp indent_gpu_block(code, ""), do: code

  defp indent_gpu_block(chunks, prefix) when is_list(chunks) do
    Enum.map(chunks, fn
      {:compiler, text} -> {:compiler, indent_gpu_block_compiler(text, prefix)}
      {:user_launch, text} -> {:user_launch, indent_mojo_block(text, prefix)}
    end)
  end

  defp indent_gpu_block(code, prefix) when is_binary(code) do
    indent_gpu_block_compiler(code, prefix)
  end

  defp indent_gpu_block_compiler(code, prefix) do
    code
    |> String.split("\n")
    |> Enum.map_join("\n", fn
      "" -> ""
      line -> prefix <> line
    end)
  end

  defp indent_mojo_block("", _indent), do: ""
  defp indent_mojo_block(code, ""), do: code

  defp indent_mojo_block(code, indent) when is_binary(code) and is_binary(indent) do
    do_indent_mojo(code, :code, indent, true, [])
  end

  defp do_indent_mojo(<<>>, _state, _indent, _line_start?, acc) do
    acc |> Enum.reverse() |> IO.iodata_to_binary()
  end

  defp do_indent_mojo(<<"\r\n", rest::binary>>, :code, indent, true, acc) do
    do_indent_mojo(rest, :code, indent, true, ["\r\n" | acc])
  end

  defp do_indent_mojo(<<"\n", rest::binary>>, :code, indent, true, acc) do
    do_indent_mojo(rest, :code, indent, true, ["\n" | acc])
  end

  defp do_indent_mojo(<<"\r", rest::binary>>, :code, indent, true, acc) do
    do_indent_mojo(rest, :code, indent, true, ["\r" | acc])
  end

  defp do_indent_mojo(bin, :code, indent, true, acc) do
    do_indent_mojo(bin, :code, indent, false, [indent | acc])
  end

  defp do_indent_mojo(<<"\r\n", rest::binary>>, :code, indent, false, acc) do
    do_indent_mojo(rest, :code, indent, true, ["\r\n" | acc])
  end

  defp do_indent_mojo(<<"\n", rest::binary>>, :code, indent, false, acc) do
    do_indent_mojo(rest, :code, indent, true, ["\n" | acc])
  end

  defp do_indent_mojo(<<"\r", rest::binary>>, :code, indent, false, acc) do
    do_indent_mojo(rest, :code, indent, true, ["\r" | acc])
  end

  defp do_indent_mojo(<<"#", rest::binary>>, :code, indent, false, acc) do
    do_indent_mojo(rest, :comment, indent, false, ["#" | acc])
  end

  defp do_indent_mojo(<<"`", rest::binary>>, :code, indent, false, acc) do
    do_indent_mojo(rest, :backtick, indent, false, ["`" | acc])
  end

  defp do_indent_mojo(<<"\"\"\"", rest::binary>>, :code, indent, false, acc) do
    do_indent_mojo(rest, :triple_double, indent, false, ["\"\"\"" | acc])
  end

  defp do_indent_mojo(<<"'''", rest::binary>>, :code, indent, false, acc) do
    do_indent_mojo(rest, :triple_single, indent, false, ["'''" | acc])
  end

  defp do_indent_mojo(<<"\"", rest::binary>>, :code, indent, false, acc) do
    do_indent_mojo(rest, :double_quote, indent, false, ["\"" | acc])
  end

  defp do_indent_mojo(<<"'", rest::binary>>, :code, indent, false, acc) do
    do_indent_mojo(rest, :single_quote, indent, false, ["'" | acc])
  end

  defp do_indent_mojo(<<ch, rest::binary>>, :code, indent, false, acc) do
    do_indent_mojo(rest, :code, indent, false, [<<ch>> | acc])
  end

  defp do_indent_mojo(<<"\r\n", rest::binary>>, :comment, indent, false, acc) do
    do_indent_mojo(rest, :code, indent, true, ["\r\n" | acc])
  end

  defp do_indent_mojo(<<"\n", rest::binary>>, :comment, indent, false, acc) do
    do_indent_mojo(rest, :code, indent, true, ["\n" | acc])
  end

  defp do_indent_mojo(<<"\r", rest::binary>>, :comment, indent, false, acc) do
    do_indent_mojo(rest, :code, indent, true, ["\r" | acc])
  end

  defp do_indent_mojo(<<ch, rest::binary>>, :comment, indent, false, acc) do
    do_indent_mojo(rest, :comment, indent, false, [<<ch>> | acc])
  end

  defp do_indent_mojo(<<"`", rest::binary>>, :backtick, indent, false, acc) do
    do_indent_mojo(rest, :code, indent, false, ["`" | acc])
  end

  defp do_indent_mojo(<<"\r\n", rest::binary>>, :backtick, indent, false, acc) do
    do_indent_mojo(rest, :code, indent, true, ["\r\n" | acc])
  end

  defp do_indent_mojo(<<"\n", rest::binary>>, :backtick, indent, false, acc) do
    do_indent_mojo(rest, :code, indent, true, ["\n" | acc])
  end

  defp do_indent_mojo(<<"\r", rest::binary>>, :backtick, indent, false, acc) do
    do_indent_mojo(rest, :code, indent, true, ["\r" | acc])
  end

  defp do_indent_mojo(<<ch, rest::binary>>, :backtick, indent, false, acc) do
    do_indent_mojo(rest, :backtick, indent, false, [<<ch>> | acc])
  end

  defp do_indent_mojo(<<"\\\r\n", rest::binary>>, :double_quote, indent, false, acc) do
    do_indent_mojo(rest, :double_quote, indent, false, ["\\\r\n" | acc])
  end

  defp do_indent_mojo(<<"\\\n", rest::binary>>, :double_quote, indent, false, acc) do
    do_indent_mojo(rest, :double_quote, indent, false, ["\\\n" | acc])
  end

  defp do_indent_mojo(<<"\\", ch, rest::binary>>, :double_quote, indent, false, acc) do
    do_indent_mojo(rest, :double_quote, indent, false, [<<"\\", ch>> | acc])
  end

  defp do_indent_mojo(<<"\"", rest::binary>>, :double_quote, indent, false, acc) do
    do_indent_mojo(rest, :code, indent, false, ["\"" | acc])
  end

  defp do_indent_mojo(<<ch, rest::binary>>, :double_quote, indent, false, acc) do
    do_indent_mojo(rest, :double_quote, indent, false, [<<ch>> | acc])
  end

  defp do_indent_mojo(<<"\\\r\n", rest::binary>>, :single_quote, indent, false, acc) do
    do_indent_mojo(rest, :single_quote, indent, false, ["\\\r\n" | acc])
  end

  defp do_indent_mojo(<<"\\\n", rest::binary>>, :single_quote, indent, false, acc) do
    do_indent_mojo(rest, :single_quote, indent, false, ["\\\n" | acc])
  end

  defp do_indent_mojo(<<"\\", ch, rest::binary>>, :single_quote, indent, false, acc) do
    do_indent_mojo(rest, :single_quote, indent, false, [<<"\\", ch>> | acc])
  end

  defp do_indent_mojo(<<"'", rest::binary>>, :single_quote, indent, false, acc) do
    do_indent_mojo(rest, :code, indent, false, ["'" | acc])
  end

  defp do_indent_mojo(<<ch, rest::binary>>, :single_quote, indent, false, acc) do
    do_indent_mojo(rest, :single_quote, indent, false, [<<ch>> | acc])
  end

  defp do_indent_mojo(<<"\\\r\n", rest::binary>>, :triple_double, indent, false, acc) do
    do_indent_mojo(rest, :triple_double, indent, false, ["\\\r\n" | acc])
  end

  defp do_indent_mojo(<<"\\\n", rest::binary>>, :triple_double, indent, false, acc) do
    do_indent_mojo(rest, :triple_double, indent, false, ["\\\n" | acc])
  end

  defp do_indent_mojo(<<"\\", ch, rest::binary>>, :triple_double, indent, false, acc) do
    do_indent_mojo(rest, :triple_double, indent, false, [<<"\\", ch>> | acc])
  end

  defp do_indent_mojo(<<"\"\"\"", rest::binary>>, :triple_double, indent, false, acc) do
    do_indent_mojo(rest, :code, indent, false, ["\"\"\"" | acc])
  end

  defp do_indent_mojo(<<ch, rest::binary>>, :triple_double, indent, false, acc) do
    do_indent_mojo(rest, :triple_double, indent, false, [<<ch>> | acc])
  end

  defp do_indent_mojo(<<"\\\r\n", rest::binary>>, :triple_single, indent, false, acc) do
    do_indent_mojo(rest, :triple_single, indent, false, ["\\\r\n" | acc])
  end

  defp do_indent_mojo(<<"\\\n", rest::binary>>, :triple_single, indent, false, acc) do
    do_indent_mojo(rest, :triple_single, indent, false, ["\\\n" | acc])
  end

  defp do_indent_mojo(<<"\\", ch, rest::binary>>, :triple_single, indent, false, acc) do
    do_indent_mojo(rest, :triple_single, indent, false, [<<"\\", ch>> | acc])
  end

  defp do_indent_mojo(<<"'''", rest::binary>>, :triple_single, indent, false, acc) do
    do_indent_mojo(rest, :code, indent, false, ["'''" | acc])
  end

  defp do_indent_mojo(<<ch, rest::binary>>, :triple_single, indent, false, acc) do
    do_indent_mojo(rest, :triple_single, indent, false, [<<ch>> | acc])
  end

  ## Group-Wise W4A16 / W8A16 Quantization (GPU Scratch, Emitters & Kernels)

  @quant_single_deq_max_bytes 268_435_456
  @quant_chunk_target_bytes 134_217_728

  defp gather_qmm_gpu_crossover(e) when is_integer(e), do: min(192, max(32, div(3 * e, 2)))

  defp gather_qmm_gpu_crossover_mojo(e) when is_integer(e),
    do: Integer.to_string(gather_qmm_gpu_crossover(e))

  defp gather_qmm_gpu_crossover_mojo(e),
    do: "min(192, max(32, (3 * (#{SymDim.to_mojo_int(e)})) // 2))"

  defp gather_quant_matmul_uses_grouped?(st) do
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
      st.bits == 4 and
      st.group_size in [32, 64, 128] and
      st.x_type == st.type and
      st.type in [{:bf, 16}, {:f, 16}]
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
      st.bits == 4 and
      st.group_size in [32, 64, 128] and
      st.x_type == st.type and
      st.type in [{:bf, 16}, {:f, 16}]
  end

  defp build_moe_sort_plan(graph, apple_m5_mma?) do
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

      needs_tiles? =
        Enum.any?(entries, fn {s, _} ->
          gather_quant_matmul_uses_apple_m5_mma?(s, apple_m5_mma?)
        end)

      Enum.reduce(entries, acc, fn {s, _}, m ->
        Map.put(m, s.id, %{
          leader_id: leader_st.id,
          is_leader?: s.id == leader_st.id,
          needs_tiles?: needs_tiles?,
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

  defp do_resolve_alias_slice(id, acc_off, slice_alias_map) do
    case Map.get(slice_alias_map, id) do
      nil -> {id, acc_off}
      {src, off} -> do_resolve_alias_slice(src, SymDim.add(acc_off, off), slice_alias_map)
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

  defp moe_tile_sched_elems(e, pairs) do
    max_tiles = SymDim.add(SymDim.add(e, 2), SymDim.floor_div(pairs, 32))
    SymDim.add(1, SymDim.mul(3, SymDim.max_one(max_tiles)))
  end

  defp collect_stage_quant_intervals({:quant_matmul, st}, idx, apple_m5_mma?, _moe_sort_plan) do
    if quant_matmul_uses_dequant_mm?(st) and
         not quant_matmul_uses_apple_m5_mma?(st, apple_m5_mma?) do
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
    else
      []
    end
  end

  defp collect_stage_quant_intervals(
         {:gather_quant_matmul, st},
         idx,
         apple_m5_mma?,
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
            else: gather_quant_matmul_uses_apple_m5_mma?(st, apple_m5_mma?)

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
          ts_bytes =
            moe_tile_sched_elems(st.e, st.pairs)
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

  defp collect_stage_quant_intervals({:cond, st}, idx, apple_m5_mma?, _moe_sort_plan) do
    subs = Enum.flat_map(st.clauses, fn c -> [c.pred_sub, c.branch_sub] end) ++ [st.else_sub]

    Enum.flat_map(subs, fn sub ->
      Enum.flat_map(sub.stages, &collect_stage_quant_intervals(&1, idx, apple_m5_mma?, %{}))
    end)
  end

  defp collect_stage_quant_intervals({:while, st}, idx, apple_m5_mma?, _moe_sort_plan) do
    Enum.flat_map(
      st.cond_sub.stages ++ st.body_sub.stages,
      &collect_stage_quant_intervals(&1, idx, apple_m5_mma?, %{})
    )
  end

  defp collect_stage_quant_intervals(_stage, _idx, _apple_m5_mma?, _moe_sort_plan), do: []

  defp emit_gpu_quant_quantize(st) do
    dt = Types.mojo_dtype(st.type)
    has_bias = if st.mode == :affine, do: "True", else: "False"
    b_buf = if st.biases_node, do: "d_#{st.biases_node}", else: "d_#{st.scales_node}"
    rows_e = SymDim.to_mojo_int(st.rows)
    k_e = SymDim.to_mojo_int(st.k)
    num_groups = SymDim.floor_div(st.k, st.group_size)
    total_groups = SymDim.mul(st.rows, num_groups)
    grid = SymDim.to_mojo_int(SymDim.ceil_div(total_groups, @block_1d))

    launch =
      "        ctx[].enqueue_function[_dfm_gpu_quant_quantize[#{dt}, #{st.bits}, #{st.group_size}, #{has_bias}]](d_#{st.input}, d_#{st.packed_node}, d_#{st.scales_node}, #{b_buf}, Int32(#{rows_e}), Int32(#{k_e}), grid_dim=#{grid}, block_dim=#{@block_1d})"
      |> guard_launch([st.rows, st.k])

    {"", launch}
  end

  defp emit_gpu_quant_dequantize(st) do
    dt = Types.mojo_dtype(st.type)
    has_bias = if st.mode == :affine, do: "True", else: "False"
    b_buf = if st.biases, do: "d_#{st.biases}", else: "d_#{st.scales}"
    rows_e = SymDim.to_mojo_int(st.rows)
    k_e = SymDim.to_mojo_int(st.k)
    k_chunks = SymDim.floor_div(st.k, 16)
    total_chunks = SymDim.mul(st.rows, k_chunks)
    grid = SymDim.to_mojo_int(SymDim.ceil_div(total_chunks, @block_1d))

    launch =
      "        ctx[].enqueue_function[_dfm_gpu_quant_dequantize[#{dt}, #{dt}, #{st.bits}, #{st.group_size}, #{has_bias}]](d_#{st.packed}, d_#{st.scales}, #{b_buf}, d_#{st.out_node}, Int32(0), Int32(#{rows_e}), Int32(#{k_e}), grid_dim=#{grid}, block_dim=#{@block_1d})"
      |> guard_launch([st.rows, st.k])

    {"", launch}
  end

  defp emit_gpu_quant_matmul(st, scratch, cg_ctx) do
    xt = Types.mojo_dtype(st.x_type)
    sct = Types.mojo_dtype(st.scale_type)
    ot = Types.mojo_dtype(st.type)
    has_bias = if st.mode == :affine, do: "True", else: "False"
    b_buf = if st.biases, do: "d_#{st.biases}", else: "d_#{st.scales}"
    res_id = Map.get(st, :residual)
    has_res = if res_id, do: "True", else: "False"
    res_buf = if res_id, do: "d_#{res_id}", else: "d_#{st.out_node}"
    gemv_fn = if st.bits == 4, do: "_dfm_gpu_qmm_gemv_w4", else: "_dfm_gpu_qmm_gemv_w8"
    m_e = SymDim.to_mojo_int(st.m)
    n_e = SymDim.to_mojo_int(st.n)
    k_e = SymDim.to_mojo_int(st.k)

    gemv_call = fn bm, m_expr, indent ->
      nr =
        cond do
          bm > 1 -> 1
          st.bits == 4 -> 1
          true -> 2
        end

      rpb = 4 * nr
      gx_e = "((#{n_e}) + #{rpb - 1}) // #{rpb}"
      gy_e = if bm == 1, do: "1", else: "min(((#{m_expr}) + #{bm - 1}) // #{bm}, 65535)"

      "#{indent}ctx[].enqueue_function[#{gemv_fn}[#{xt}, #{sct}, #{ot}, #{st.group_size}, #{has_bias}, #{has_res}, #{nr}, #{bm}]](d_#{st.x}, d_#{st.packed}, d_#{st.scales}, #{b_buf}, #{res_buf}, d_#{st.out_node}, Int64(#{m_expr}), Int32(#{n_e}), Int32(#{k_e}), grid_dim=(#{gx_e}, #{gy_e}), block_dim=128)"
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
    m_e = SymDim.to_mojo_int(st.m)
    n_e = SymDim.to_mojo_int(st.n)
    k_e = SymDim.to_mojo_int(st.k)

    if quant_matmul_uses_apple_m5_mma?(st, apple_m5_mma?) do
      gx_e = "((#{n_e}) + 63) // 64"
      gy_e = "((#{m_e}) + 63) // 64"

      "#{indent}ctx[].enqueue_function[_dfm_gpu_qmm_gemm_w4_apple_m5[#{ot}, #{sct}, #{st.group_size}, #{has_bias}, #{has_res}]](d_#{st.x}, d_#{st.packed}, d_#{st.scales}, #{b_buf}, #{res_buf}, d_#{st.out_node}, Int32(#{m_e}), Int32(#{n_e}), Int32(#{k_e}), grid_dim=(#{gx_e}, #{gy_e}), block_dim=128)"
    else
      offs = Map.fetch!(scratch.quant_offsets, st.id)
      w_off = SymDim.to_mojo_int(Map.fetch!(offs, :w_deq))

      case quant_matmul_chunk_plan(st) do
        :single ->
          w_cnt = SymDim.to_mojo_int(SymDim.max_one(SymDim.mul(st.n, st.k)))
          k_chunks = SymDim.floor_div(st.k, 16)
          deq_grid = SymDim.to_mojo_int(SymDim.ceil_div(SymDim.mul(st.n, k_chunks), @block_1d))

          {mm_dst, c_decl, add_launch} =
            if res_id != nil do
              c_off = SymDim.to_mojo_int(Map.fetch!(offs, :c_tmp))
              mn = SymDim.mul(st.m, st.n)
              c_cnt = SymDim.to_mojo_int(SymDim.max_one(mn))
              mn_e = SymDim.to_mojo_int(mn)
              add_grid = SymDim.to_mojo_int(SymDim.ceil_div(SymDim.ceil_div(mn, 4), @block_1d))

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

          """
          #{indent}var _qw_#{st.id} = DeviceBuffer[#{ot}](ctx[], _sptr.unsafe_offset(#{w_off}).unsafe_bitcast[#{out_sc}](), #{w_cnt}, owning=False)#{c_decl}
          #{indent}ctx[].enqueue_function[_dfm_gpu_quant_dequantize[#{sct}, #{ot}, #{st.bits}, #{st.group_size}, #{has_bias}]](d_#{st.packed}, d_#{st.scales}, #{b_buf}, _qw_#{st.id}, Int32(0), Int32(#{n_e}), Int32(#{k_e}), grid_dim=#{deq_grid}, block_dim=#{@block_1d})
          #{mm_lines}#{add_launch}
          """
          |> String.trim_trailing()

        {:chunked, n_chunk} ->
          c_off = SymDim.to_mojo_int(Map.fetch!(offs, :c_tile))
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

          """
          #{indent}var _qn0_#{st.id} = 0
          #{indent}while _qn0_#{st.id} < #{n_e}:
          #{ind2}var _qcn_#{st.id} = min(#{n_chunk}, (#{n_e}) - _qn0_#{st.id})
          #{ind2}var _qw_#{st.id} = DeviceBuffer[#{ot}](ctx[], _sptr.unsafe_offset(#{w_off}).unsafe_bitcast[#{out_sc}](), _qcn_#{st.id} * #{k_e}, owning=False)
          #{ind2}var _qc_#{st.id} = DeviceBuffer[#{ot}](ctx[], _sptr.unsafe_offset(#{c_off}).unsafe_bitcast[#{out_sc}](), (#{m_e}) * _qcn_#{st.id}, owning=False)
          #{ind2}ctx[].enqueue_function[_dfm_gpu_quant_dequantize[#{sct}, #{ot}, #{st.bits}, #{st.group_size}, #{has_bias}]](d_#{st.packed}, d_#{st.scales}, #{b_buf}, _qw_#{st.id}, Int32(_qn0_#{st.id}), Int32(_qcn_#{st.id}), Int32(#{k_e}), grid_dim=(_qcn_#{st.id} * #{k_chunks} + 255) // 256, block_dim=#{@block_1d})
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
          #{indent}var _ta_#{id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(#{a_buf}.unsafe_ptr())), #{SymDim.to_mojo_row_major([m, k])})
          #{indent}var _tb_#{id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(#{b_buf}.unsafe_ptr())), #{SymDim.to_mojo_row_major([n, k])})
          #{indent}var _tc_#{id} = TileTensor(#{c_buf}, #{SymDim.to_mojo_row_major([m, n])})
          #{indent}#{mm_call}
          """
          |> String.trim_trailing()

        if type in [{:f, 16}, {:bf, 16}] do
          m_e = SymDim.to_mojo_int(m)
          n_e = SymDim.to_mojo_int(n)
          k_e = SymDim.to_mojo_int(k)

          """
          #{indent}comptime if #{arch_is_gfx10_expr()}:
          #{indent}    ctx[].enqueue_function[_dfm_apple_gemm_fb[#{dt}, True]](#{a_buf}, #{b_buf}, #{c_buf}, Int64(#{m_e}), Int64(#{n_e}), Int64(#{k_e}), grid_dim=((#{m_e}) * (#{n_e}) + 255) // 256, block_dim=256)
          #{indent}else:
          #{String.replace(hw_mm, "\n", "\n    ") |> then(&("    " <> &1))}
          """
          |> String.trim_trailing()
        else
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

        """
        #{indent}var _ta_#{id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(#{a_buf}.unsafe_ptr())), #{a_rm})
        #{indent}var _tb_#{id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(#{b_buf}.unsafe_ptr())), #{b_rm})
        #{indent}var _tc_#{id} = TileTensor(#{c_buf}, #{c_rm})
        #{indent}comptime if _accelerator_arch().startswith("metal") or _accelerator_arch().startswith("apple"):
        #{indent}    if (#{m_e}) > 1 and #{n_var} > 1:
        #{indent}        enqueue_apple_matmul_8x8[transpose_b=True](_tc_#{id}, _ta_#{id}, _tb_#{id}, #{m_e}, #{n_var}, #{k}, ctx[])
        #{indent}    else:
        #{indent}        ctx[].enqueue_function[_dfm_apple_gemm_fb[#{dt}, True]](#{a_buf}, #{b_buf}, #{c_buf}, Int64(#{m_e}), Int64(#{n_var}), Int64(#{k}), grid_dim=((#{m_e}) * #{n_var} + 255) // 256, block_dim=256)
        #{indent}else:
        #{indent}    if ctx[].api() == "hip":
        #{indent}        ctx[].synchronize()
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

        if type in [{:f, 16}, {:bf, 16}] do
          """
          #{indent}comptime if #{arch_is_gfx10_expr()}:
          #{indent}    ctx[].enqueue_function[_dfm_apple_gemm_fb[#{dt}, True]](#{a_buf}, #{b_buf}, #{c_buf}, Int64(#{m_e}), Int64(#{n_var}), Int64(#{k}), grid_dim=((#{m_e}) * #{n_var} + 255) // 256, block_dim=256)
          #{indent}else:
          #{String.replace(hw_mm, "\n", "\n    ") |> then(&("    " <> &1))}
          """
          |> String.trim_trailing()
        else
          hw_mm
        end
    end
  end

  defp emit_gpu_quant_quantize_helper do
    """
    def _dfm_gpu_quant_quantize[
        T: DType,
        BITS: Int,
        GROUP_SIZE: Int,
        HAS_BIAS: Bool,
    ](
        w_ptr: Pointer[Scalar[T], MutAnyOrigin],
        packed_ptr: Pointer[UInt32, MutAnyOrigin],
        s_ptr: Pointer[Scalar[T], MutAnyOrigin],
        b_ptr: Pointer[Scalar[T], MutAnyOrigin],
        rows: Int32,
        k: Int32,
    ):
        comptime PACK_FACTOR = 32 // BITS
        comptime Q_MAX = (1 << BITS) - 1
        comptime HALF = 1 << (BITS - 1)
        comptime Q_POS_MAX = HALF - 1
        comptime WORDS_PER_GROUP = GROUP_SIZE // PACK_FACTOR
        var g_global = Int32(block_idx.x * block_dim.x + thread_idx.x)
        var num_groups = k // Int32(GROUP_SIZE)
        if g_global >= rows * num_groups:
            return
        var row = g_global // num_groups
        var g = g_global - row * num_groups
        var g_start = Int(row * k + g * Int32(GROUP_SIZE))
        var g_off = Int(g_global)

        var sc_eff = Float32(1.0)
        var bi_eff = Float32(0.0)
        comptime if HAS_BIAS:
            var w_min = Float32(w_ptr[unsafe_offset=g_start])
            var w_max = w_min
            for i in range(1, GROUP_SIZE):
                var v = Float32(w_ptr[unsafe_offset=g_start + i])
                if v < w_min:
                    w_min = v
                if v > w_max:
                    w_max = v
            var raw_s = (w_max - w_min) / Float32(Q_MAX)
            var sc_t = Scalar[T](Float32(1.0) if raw_s == Float32(0.0) else raw_s)
            var bi_t = Scalar[T](w_min)
            s_ptr[unsafe_offset=g_off] = sc_t
            b_ptr[unsafe_offset=g_off] = bi_t
            var sc_f = Float32(sc_t)
            sc_eff = Float32(1.0) if sc_f == Float32(0.0) else sc_f
            bi_eff = Float32(bi_t)
        else:
            var max_abs = Float32(0.0)
            for i in range(GROUP_SIZE):
                var av = abs(Float32(w_ptr[unsafe_offset=g_start + i]))
                if av > max_abs:
                    max_abs = av
            var raw_s = max_abs / Float32(Q_POS_MAX)
            var sc_t = Scalar[T](Float32(1.0) if raw_s == Float32(0.0) else raw_s)
            s_ptr[unsafe_offset=g_off] = sc_t
            var sc_f = Float32(sc_t)
            sc_eff = Float32(1.0) if sc_f == Float32(0.0) else sc_f

        var p_base = Int(g_global * Int32(WORDS_PER_GROUP))
        for w_i in range(WORDS_PER_GROUP):
            var word = UInt32(0)
            var elem_base = g_start + w_i * PACK_FACTOR
            for j in range(PACK_FACTOR):
                var fv = Float32(w_ptr[unsafe_offset=elem_base + j])
                var q_int: Int
                comptime if HAS_BIAS:
                    var scaled = (fv - bi_eff) / sc_eff
                    q_int = Int(scaled + Float32(0.5)) if scaled >= Float32(0.0) else -Int(-scaled + Float32(0.5))
                else:
                    var scaled = fv / sc_eff
                    var r_int = Int(scaled + Float32(0.5)) if scaled >= Float32(0.0) else -Int(-scaled + Float32(0.5))
                    q_int = r_int + HALF
                if q_int < 0:
                    q_int = 0
                elif q_int > Q_MAX:
                    q_int = Q_MAX
                word |= UInt32(q_int) << UInt32(j * BITS)
            packed_ptr[unsafe_offset=p_base + w_i] = word
    """
    |> String.trim_trailing()
  end

  defp emit_gpu_quant_dequantize_helper do
    """
    @always_inline
    def _dfm_gpu_deq_store16[
        OT: DType,
    ](
        dst_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        dst_off: Int,
        dst_aln16: Bool,
        o0: SIMD[OT, 4],
        o1: SIMD[OT, 4],
        o2: SIMD[OT, 4],
        o3: SIMD[OT, 4],
    ):
        comptime if #{arch_is_apple_expr()}:
            dst_ptr.unsafe_store[width=4](dst_off, o0)
            dst_ptr.unsafe_store[width=4](dst_off + 4, o1)
            dst_ptr.unsafe_store[width=4](dst_off + 8, o2)
            dst_ptr.unsafe_store[width=4](dst_off + 12, o3)
        else:
            if dst_aln16:
                comptime if OT == DType.float32 or OT == DType.float64:
                    dst_ptr.unsafe_store[width=4, alignment=16](dst_off, o0)
                    dst_ptr.unsafe_store[width=4, alignment=16](dst_off + 4, o1)
                    dst_ptr.unsafe_store[width=4, alignment=16](dst_off + 8, o2)
                    dst_ptr.unsafe_store[width=4, alignment=16](dst_off + 12, o3)
                elif OT == DType.float16 or OT == DType.bfloat16:
                    dst_ptr.unsafe_store[width=8, alignment=16](dst_off, o0.join(o1))
                    dst_ptr.unsafe_store[width=8, alignment=16](dst_off + 8, o2.join(o3))
                else:
                    dst_ptr.unsafe_store[width=8, alignment=8](dst_off, o0.join(o1))
                    dst_ptr.unsafe_store[width=8, alignment=8](dst_off + 8, o2.join(o3))
            else:
                dst_ptr.unsafe_store[width=4](dst_off, o0)
                dst_ptr.unsafe_store[width=4](dst_off + 4, o1)
                dst_ptr.unsafe_store[width=4](dst_off + 8, o2)
                dst_ptr.unsafe_store[width=4](dst_off + 12, o3)

    def _dfm_gpu_quant_dequantize[
        ST: DType,
        OT: DType,
        BITS: Int,
        GROUP_SIZE: Int,
        HAS_BIAS: Bool,
    ](
        packed_ptr: Pointer[UInt32, MutAnyOrigin],
        s_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        b_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        dst_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        row_offset: Int32,
        chunk_rows: Int32,
        k_in: Int32,
    ):
        comptime HALF = Float32(1 << (BITS - 1))
        comptime C_SHIFT = Int32(1) if GROUP_SIZE == 32 else (Int32(2) if GROUP_SIZE == 64 else Int32(3))
        comptime G_SHIFT = Int32(5) if GROUP_SIZE == 32 else (Int32(6) if GROUP_SIZE == 64 else Int32(7))
        comptime SH4_0 = SIMD[DType.uint32, 4](0, 4, 8, 12)
        comptime SH4_1 = SIMD[DType.uint32, 4](16, 20, 24, 28)
        comptime M4 = SIMD[DType.uint32, 4](0xF)
        comptime SH8 = SIMD[DType.uint32, 4](0, 8, 16, 24)
        comptime M8 = SIMD[DType.uint32, 4](0xFF)
        var idx = Int32(block_idx.x * block_dim.x + thread_idx.x)
        var k_chunks = k_in >> Int32(4)
        if idx >= chunk_rows * k_chunks:
            return
        var local_row = idx // k_chunks
        var c_idx = idx - local_row * k_chunks
        var src_row = row_offset + local_row
        var num_groups = k_in >> G_SHIFT
        var g_idx = c_idx >> C_SHIFT
        var g_off = Int(src_row) * Int(num_groups) + Int(g_idx)
        var sc = Float32(s_ptr[unsafe_offset=g_off])
        var bi = Float32(0.0)
        comptime if HAS_BIAS:
            bi = Float32(b_ptr[unsafe_offset=g_off])
        var dst_off = Int(local_row) * Int(k_in) + Int(c_idx << Int32(4))
        var dst_aln16 = ((Int(dst_ptr) & 15) == 0) and ((Int(k_in) & 15) == 0)

        comptime if BITS == 4:
            var k_words = k_in >> Int32(3)
            var w_off = Int(src_row) * Int(k_words) + Int(c_idx << Int32(1))
            var w0: UInt32
            var w1: UInt32
            comptime if #{arch_is_apple_expr()}:
                w0 = packed_ptr[unsafe_offset=w_off]
                w1 = packed_ptr[unsafe_offset=w_off + 1]
            else:
                if ((Int(packed_ptr) & 7) == 0) and ((Int(k_words) & 1) == 0):
                    var wp = packed_ptr.unsafe_load[width=2, alignment=8](w_off)
                    w0 = wp[0]
                    w1 = wp[1]
                else:
                    w0 = packed_ptr[unsafe_offset=w_off]
                    w1 = packed_ptr[unsafe_offset=w_off + 1]
            var q0 = ((SIMD[DType.uint32, 4](w0) >> SH4_0) & M4).cast[DType.float32]()
            var q1 = ((SIMD[DType.uint32, 4](w0) >> SH4_1) & M4).cast[DType.float32]()
            var q2 = ((SIMD[DType.uint32, 4](w1) >> SH4_0) & M4).cast[DType.float32]()
            var q3 = ((SIMD[DType.uint32, 4](w1) >> SH4_1) & M4).cast[DType.float32]()
            var o0: SIMD[OT, 4]
            var o1: SIMD[OT, 4]
            var o2: SIMD[OT, 4]
            var o3: SIMD[OT, 4]
            comptime if HAS_BIAS:
                o0 = (q0 * sc + bi).cast[OT]()
                o1 = (q1 * sc + bi).cast[OT]()
                o2 = (q2 * sc + bi).cast[OT]()
                o3 = (q3 * sc + bi).cast[OT]()
            else:
                o0 = ((q0 - HALF) * sc).cast[OT]()
                o1 = ((q1 - HALF) * sc).cast[OT]()
                o2 = ((q2 - HALF) * sc).cast[OT]()
                o3 = ((q3 - HALF) * sc).cast[OT]()
            _dfm_gpu_deq_store16[OT](dst_ptr, dst_off, dst_aln16, o0, o1, o2, o3)
        else:
            var k_words = k_in >> Int32(2)
            var w_off = Int(src_row) * Int(k_words) + Int(c_idx << Int32(2))
            var w0: UInt32
            var w1: UInt32
            var w2: UInt32
            var w3: UInt32
            comptime if #{arch_is_apple_expr()}:
                w0 = packed_ptr[unsafe_offset=w_off]
                w1 = packed_ptr[unsafe_offset=w_off + 1]
                w2 = packed_ptr[unsafe_offset=w_off + 2]
                w3 = packed_ptr[unsafe_offset=w_off + 3]
            else:
                if ((Int(packed_ptr) & 15) == 0) and ((Int(k_words) & 3) == 0):
                    var wq = packed_ptr.unsafe_load[width=4, alignment=16](w_off)
                    w0 = wq[0]
                    w1 = wq[1]
                    w2 = wq[2]
                    w3 = wq[3]
                else:
                    w0 = packed_ptr[unsafe_offset=w_off]
                    w1 = packed_ptr[unsafe_offset=w_off + 1]
                    w2 = packed_ptr[unsafe_offset=w_off + 2]
                    w3 = packed_ptr[unsafe_offset=w_off + 3]
            var q0 = ((SIMD[DType.uint32, 4](w0) >> SH8) & M8).cast[DType.float32]()
            var q1 = ((SIMD[DType.uint32, 4](w1) >> SH8) & M8).cast[DType.float32]()
            var q2 = ((SIMD[DType.uint32, 4](w2) >> SH8) & M8).cast[DType.float32]()
            var q3 = ((SIMD[DType.uint32, 4](w3) >> SH8) & M8).cast[DType.float32]()
            var o0: SIMD[OT, 4]
            var o1: SIMD[OT, 4]
            var o2: SIMD[OT, 4]
            var o3: SIMD[OT, 4]
            comptime if HAS_BIAS:
                o0 = (q0 * sc + bi).cast[OT]()
                o1 = (q1 * sc + bi).cast[OT]()
                o2 = (q2 * sc + bi).cast[OT]()
                o3 = (q3 * sc + bi).cast[OT]()
            else:
                o0 = ((q0 - HALF) * sc).cast[OT]()
                o1 = ((q1 - HALF) * sc).cast[OT]()
                o2 = ((q2 - HALF) * sc).cast[OT]()
                o3 = ((q3 - HALF) * sc).cast[OT]()
            _dfm_gpu_deq_store16[OT](dst_ptr, dst_off, dst_aln16, o0, o1, o2, o3)
    """
    |> String.trim_trailing()
  end

  defp emit_gpu_unpack_w4_helper do
    """
    @always_inline
    def _dfm_unpack_w4_one8(word: UInt32) -> SIMD[DType.float32, 8]:
        var p04 = bitcast[DType.float16, 2]((word & UInt32(0x000F000F)) | UInt32(0x64006400)) - SIMD[DType.float16, 2](1024.0)
        var p15 = bitcast[DType.float16, 2](((word >> UInt32(4)) & UInt32(0x000F000F)) | UInt32(0x64006400)) - SIMD[DType.float16, 2](1024.0)
        var p26 = bitcast[DType.float16, 2](((word >> UInt32(8)) & UInt32(0x000F000F)) | UInt32(0x64006400)) - SIMD[DType.float16, 2](1024.0)
        var p37 = bitcast[DType.float16, 2](((word >> UInt32(12)) & UInt32(0x000F000F)) | UInt32(0x64006400)) - SIMD[DType.float16, 2](1024.0)
        return SIMD[DType.float16, 8](p04[0], p15[0], p26[0], p37[0], p04[1], p15[1], p26[1], p37[1]).cast[DType.float32]()
    """
    |> String.trim_trailing()
  end

  defp emit_gpu_qmm_gemv_w4_helper do
    """
    @always_inline
    def _dfm_w4_gemv_bm1_nv[
        XT: DType,
        ST: DType,
        OT: DType,
        GROUP_SIZE: Int,
        HAS_BIAS: Bool,
        HAS_RES: Bool,
        NR: Int,
        ALIGNED: Bool,
    ](
        x_ptr: Pointer[Scalar[XT], MutAnyOrigin],
        w_ptr: Pointer[UInt32, MutAnyOrigin],
        s_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        b_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        res_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        out_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        row_base: Int32,
        lane: Int32,
        n_out: Int32,
        k_words: Int32,
        k_pairs: Int32,
        num_groups: Int32,
    ):
        comptime PG_SHIFT = Int32(1) if GROUP_SIZE == 32 else (Int32(2) if GROUP_SIZE == 64 else Int32(3))
        comptime X_ALN = 8 if (XT == DType.int8 or XT == DType.uint8 or XT == DType.float8_e4m3fn or XT == DType.float8_e5m2) else 16
        var a0 = Float32(0.0)
        var a1 = Float32(0.0)
        var a2 = Float32(0.0)
        var a3 = Float32(0.0)
        var p_idx = lane
        while p_idx < k_pairs:
            var w_off = p_idx << Int32(1)
            var k_off = Int(p_idx << Int32(4))
            var g_idx = p_idx >> PG_SHIFT
            var x0: SIMD[DType.float32, 8]
            var x1: SIMD[DType.float32, 8]
            comptime if ALIGNED:
                x0 = x_ptr.unsafe_load[width=8, alignment=X_ALN](k_off).cast[DType.float32]()
                x1 = x_ptr.unsafe_load[width=8, alignment=X_ALN](k_off + 8).cast[DType.float32]()
            else:
                x0 = x_ptr.unsafe_load[width=8](k_off).cast[DType.float32]()
                x1 = x_ptr.unsafe_load[width=8](k_off + 8).cast[DType.float32]()
            var xsum = (x0 + x1).reduce_add()

            comptime for r in range(NR):
                var row = row_base + Int32(r)
                if row < n_out:
                    var w_base = Int(row) * Int(k_words) + Int(w_off)
                    var w0: UInt32
                    var w1: UInt32
                    comptime if ALIGNED:
                        var wd = w_ptr.unsafe_load[width=2, alignment=8](w_base)
                        w0 = wd[0]
                        w1 = wd[1]
                    else:
                        w0 = w_ptr[unsafe_offset=w_base]
                        w1 = w_ptr[unsafe_offset=w_base + 1]
                    var d0 = x0 * _dfm_unpack_w4_one8(w0) + x1 * _dfm_unpack_w4_one8(w1)
                    var qdot = d0.reduce_add()
                    var g = Int(row) * Int(num_groups) + Int(g_idx)
                    var s = Float32(s_ptr[unsafe_offset=g])
                    var contrib: Float32
                    comptime if HAS_BIAS:
                        contrib = s * qdot + Float32(b_ptr[unsafe_offset=g]) * xsum
                    else:
                        contrib = s * (qdot - Float32(8.0) * xsum)
                    comptime if r == 0:
                        a0 += contrib
                    elif r == 1:
                        a1 += contrib
                    elif r == 2:
                        a2 += contrib
                    else:
                        a3 += contrib

            p_idx += Int32(WARP_SIZE)

        var t0 = warp_sum(a0)
        if lane == 0:
            var o0 = Int(row_base)
            comptime if HAS_RES:
                out_ptr[unsafe_offset=o0] = Scalar[OT](t0 + Float32(res_ptr[unsafe_offset=o0]))
            else:
                out_ptr[unsafe_offset=o0] = Scalar[OT](t0)
        comptime if NR >= 2:
            var t1 = warp_sum(a1)
            if lane == 0 and row_base + Int32(1) < n_out:
                var o1 = Int(row_base + Int32(1))
                comptime if HAS_RES:
                    out_ptr[unsafe_offset=o1] = Scalar[OT](t1 + Float32(res_ptr[unsafe_offset=o1]))
                else:
                    out_ptr[unsafe_offset=o1] = Scalar[OT](t1)
        comptime if NR >= 4:
            var t2 = warp_sum(a2)
            var t3 = warp_sum(a3)
            if lane == 0 and row_base + Int32(2) < n_out:
                var o2 = Int(row_base + Int32(2))
                comptime if HAS_RES:
                    out_ptr[unsafe_offset=o2] = Scalar[OT](t2 + Float32(res_ptr[unsafe_offset=o2]))
                else:
                    out_ptr[unsafe_offset=o2] = Scalar[OT](t2)
            if lane == 0 and row_base + Int32(3) < n_out:
                var o3 = Int(row_base + Int32(3))
                comptime if HAS_RES:
                    out_ptr[unsafe_offset=o3] = Scalar[OT](t3 + Float32(res_ptr[unsafe_offset=o3]))
                else:
                    out_ptr[unsafe_offset=o3] = Scalar[OT](t3)

    @always_inline
    def _dfm_w4_gemv_bm1_w4[
        XT: DType,
        ST: DType,
        OT: DType,
        GROUP_SIZE: Int,
        HAS_BIAS: Bool,
        HAS_RES: Bool,
        NR: Int,
        ALIGNED: Bool,
    ](
        x_ptr: Pointer[Scalar[XT], MutAnyOrigin],
        w_ptr: Pointer[UInt32, MutAnyOrigin],
        s_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        b_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        res_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        out_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        row_base: Int32,
        lane: Int32,
        n_out: Int32,
        k_words: Int32,
        k_quads: Int32,
        num_groups: Int32,
    ):
        comptime QG_SHIFT = Int32(0) if GROUP_SIZE == 32 else (Int32(1) if GROUP_SIZE == 64 else Int32(2))
        comptime X_ALN = 8 if (XT == DType.int8 or XT == DType.uint8 or XT == DType.float8_e4m3fn or XT == DType.float8_e5m2) else 16
        comptime SH0 = SIMD[DType.uint32, 4](0, 4, 8, 12)
        comptime SH1 = SIMD[DType.uint32, 4](16, 20, 24, 28)
        comptime M4 = SIMD[DType.uint32, 4](0xF)
        var a0 = Float32(0.0)
        var a1 = Float32(0.0)
        var a2 = Float32(0.0)
        var a3 = Float32(0.0)
        var q_idx = lane
        while q_idx < k_quads:
            var w_off = q_idx << Int32(2)
            var k_off = Int(q_idx << Int32(5))
            var g_idx = q_idx >> QG_SHIFT
            var x0: SIMD[DType.float32, 8]
            var x1: SIMD[DType.float32, 8]
            var x2: SIMD[DType.float32, 8]
            var x3: SIMD[DType.float32, 8]
            comptime if ALIGNED:
                x0 = x_ptr.unsafe_load[width=8, alignment=X_ALN](k_off).cast[DType.float32]()
                x1 = x_ptr.unsafe_load[width=8, alignment=X_ALN](k_off + 8).cast[DType.float32]()
                x2 = x_ptr.unsafe_load[width=8, alignment=X_ALN](k_off + 16).cast[DType.float32]()
                x3 = x_ptr.unsafe_load[width=8, alignment=X_ALN](k_off + 24).cast[DType.float32]()
            else:
                x0 = x_ptr.unsafe_load[width=8](k_off).cast[DType.float32]()
                x1 = x_ptr.unsafe_load[width=8](k_off + 8).cast[DType.float32]()
                x2 = x_ptr.unsafe_load[width=8](k_off + 16).cast[DType.float32]()
                x3 = x_ptr.unsafe_load[width=8](k_off + 24).cast[DType.float32]()
            var xsum = ((x0 + x1) + (x2 + x3)).reduce_add()
            var x0a = x0.slice[4, offset=0]()
            var x0b = x0.slice[4, offset=4]()
            var x1a = x1.slice[4, offset=0]()
            var x1b = x1.slice[4, offset=4]()
            var x2a = x2.slice[4, offset=0]()
            var x2b = x2.slice[4, offset=4]()
            var x3a = x3.slice[4, offset=0]()
            var x3b = x3.slice[4, offset=4]()

            comptime for r in range(NR):
                var row = row_base + Int32(r)
                if row < n_out:
                    var w_base = Int(row) * Int(k_words) + Int(w_off)
                    var wd: SIMD[DType.uint32, 4]
                    comptime if ALIGNED:
                        wd = w_ptr.unsafe_load[width=4, alignment=16](w_base)
                    else:
                        wd = w_ptr.unsafe_load[width=4](w_base)
                    var d0 = x0a * ((SIMD[DType.uint32, 4](wd[0]) >> SH0) & M4).cast[DType.float32]()
                    d0 += x0b * ((SIMD[DType.uint32, 4](wd[0]) >> SH1) & M4).cast[DType.float32]()
                    d0 += x1a * ((SIMD[DType.uint32, 4](wd[1]) >> SH0) & M4).cast[DType.float32]()
                    d0 += x1b * ((SIMD[DType.uint32, 4](wd[1]) >> SH1) & M4).cast[DType.float32]()
                    d0 += x2a * ((SIMD[DType.uint32, 4](wd[2]) >> SH0) & M4).cast[DType.float32]()
                    d0 += x2b * ((SIMD[DType.uint32, 4](wd[2]) >> SH1) & M4).cast[DType.float32]()
                    d0 += x3a * ((SIMD[DType.uint32, 4](wd[3]) >> SH0) & M4).cast[DType.float32]()
                    d0 += x3b * ((SIMD[DType.uint32, 4](wd[3]) >> SH1) & M4).cast[DType.float32]()
                    var g = Int(row) * Int(num_groups) + Int(g_idx)
                    var s = Float32(s_ptr[unsafe_offset=g])
                    var contrib: Float32
                    comptime if HAS_BIAS:
                        contrib = s * d0.reduce_add() + Float32(b_ptr[unsafe_offset=g]) * xsum
                    else:
                        contrib = s * (d0.reduce_add() - Float32(8.0) * xsum)
                    comptime if r == 0:
                        a0 += contrib
                    elif r == 1:
                        a1 += contrib
                    elif r == 2:
                        a2 += contrib
                    else:
                        a3 += contrib

            q_idx += Int32(WARP_SIZE)

        var t0 = warp_sum(a0)
        if lane == 0:
            var o0 = Int(row_base)
            comptime if HAS_RES:
                out_ptr[unsafe_offset=o0] = Scalar[OT](t0 + Float32(res_ptr[unsafe_offset=o0]))
            else:
                out_ptr[unsafe_offset=o0] = Scalar[OT](t0)
        comptime if NR >= 2:
            var t1 = warp_sum(a1)
            if lane == 0 and row_base + Int32(1) < n_out:
                var o1 = Int(row_base + Int32(1))
                comptime if HAS_RES:
                    out_ptr[unsafe_offset=o1] = Scalar[OT](t1 + Float32(res_ptr[unsafe_offset=o1]))
                else:
                    out_ptr[unsafe_offset=o1] = Scalar[OT](t1)
        comptime if NR >= 4:
            var t2 = warp_sum(a2)
            var t3 = warp_sum(a3)
            if lane == 0 and row_base + Int32(2) < n_out:
                var o2 = Int(row_base + Int32(2))
                comptime if HAS_RES:
                    out_ptr[unsafe_offset=o2] = Scalar[OT](t2 + Float32(res_ptr[unsafe_offset=o2]))
                else:
                    out_ptr[unsafe_offset=o2] = Scalar[OT](t2)
            if lane == 0 and row_base + Int32(3) < n_out:
                var o3 = Int(row_base + Int32(3))
                comptime if HAS_RES:
                    out_ptr[unsafe_offset=o3] = Scalar[OT](t3 + Float32(res_ptr[unsafe_offset=o3]))
                else:
                    out_ptr[unsafe_offset=o3] = Scalar[OT](t3)

    @always_inline
    def _dfm_w4_gemv_bm4_warp[
        XT: DType,
        ST: DType,
        OT: DType,
        GROUP_SIZE: Int,
        HAS_BIAS: Bool,
        HAS_RES: Bool,
        ALIGNED: Bool,
    ](
        x_ptr: Pointer[Scalar[XT], MutAnyOrigin],
        w_ptr: Pointer[UInt32, MutAnyOrigin],
        s_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        b_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        res_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        out_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        m_base: Int,
        m_total: Int,
        row: Int32,
        lane: Int32,
        n_out: Int32,
        k_in: Int32,
        k_words: Int32,
        k_pairs: Int32,
        num_groups: Int32,
    ):
        comptime PG_SHIFT = Int32(1) if GROUP_SIZE == 32 else (Int32(2) if GROUP_SIZE == 64 else Int32(3))
        comptime X_ALN = 8 if (XT == DType.int8 or XT == DType.uint8 or XT == DType.float8_e4m3fn or XT == DType.float8_e5m2) else 16
        comptime SH0 = SIMD[DType.uint32, 4](0, 4, 8, 12)
        comptime SH1 = SIMD[DType.uint32, 4](16, 20, 24, 28)
        comptime M4 = SIMD[DType.uint32, 4](0xF)
        var a0 = Float32(0.0)
        var a1 = Float32(0.0)
        var a2 = Float32(0.0)
        var a3 = Float32(0.0)
        var p_idx = lane
        while p_idx < k_pairs:
            var w_off = p_idx << Int32(1)
            var k_off = p_idx << Int32(4)
            var g_idx = p_idx >> PG_SHIFT
            var w_base = Int(row) * Int(k_words) + Int(w_off)
            var wda: UInt32
            var wdb: UInt32
            comptime if ALIGNED:
                var wd = w_ptr.unsafe_load[width=2, alignment=8](w_base)
                wda = wd[0]
                wdb = wd[1]
            else:
                wda = w_ptr[unsafe_offset=w_base]
                wdb = w_ptr[unsafe_offset=w_base + 1]
            var g_off = Int(row) * Int(num_groups) + Int(g_idx)
            var sc = Float32(s_ptr[unsafe_offset=g_off])
            var q0 = ((SIMD[DType.uint32, 4](wda) >> SH0) & M4).cast[DType.float32]()
            var q1 = ((SIMD[DType.uint32, 4](wda) >> SH1) & M4).cast[DType.float32]()
            var q2 = ((SIMD[DType.uint32, 4](wdb) >> SH0) & M4).cast[DType.float32]()
            var q3 = ((SIMD[DType.uint32, 4](wdb) >> SH1) & M4).cast[DType.float32]()
            var w0: SIMD[DType.float32, 8]
            var w1: SIMD[DType.float32, 8]
            comptime if HAS_BIAS:
                var bi = Float32(b_ptr[unsafe_offset=g_off])
                w0 = q0.join(q1) * sc + bi
                w1 = q2.join(q3) * sc + bi
            else:
                w0 = (q0.join(q1) - Float32(8.0)) * sc
                w1 = (q2.join(q3) - Float32(8.0)) * sc

            comptime for mi in range(4):
                if m_base + mi < m_total:
                    var bx = (m_base + mi) * Int(k_in) + Int(k_off)
                    var xv0: SIMD[DType.float32, 8]
                    var xv1: SIMD[DType.float32, 8]
                    comptime if ALIGNED:
                        xv0 = x_ptr.unsafe_load[width=8, alignment=X_ALN](bx).cast[DType.float32]()
                        xv1 = x_ptr.unsafe_load[width=8, alignment=X_ALN](bx + 8).cast[DType.float32]()
                    else:
                        xv0 = x_ptr.unsafe_load[width=8](bx).cast[DType.float32]()
                        xv1 = x_ptr.unsafe_load[width=8](bx + 8).cast[DType.float32]()
                    var dot_m = (xv0 * w0 + xv1 * w1).reduce_add()
                    comptime if mi == 0:
                        a0 += dot_m
                    elif mi == 1:
                        a1 += dot_m
                    elif mi == 2:
                        a2 += dot_m
                    else:
                        a3 += dot_m
            p_idx += Int32(WARP_SIZE)

        var t0 = warp_sum(a0)
        var t1 = warp_sum(a1)
        var t2 = warp_sum(a2)
        var t3 = warp_sum(a3)
        if lane == 0:
            if m_base < m_total:
                var om0 = m_base * Int(n_out) + Int(row)
                comptime if HAS_RES:
                    out_ptr[unsafe_offset=om0] = Scalar[OT](t0 + Float32(res_ptr[unsafe_offset=om0]))
                else:
                    out_ptr[unsafe_offset=om0] = Scalar[OT](t0)
            if m_base + 1 < m_total:
                var om1 = (m_base + 1) * Int(n_out) + Int(row)
                comptime if HAS_RES:
                    out_ptr[unsafe_offset=om1] = Scalar[OT](t1 + Float32(res_ptr[unsafe_offset=om1]))
                else:
                    out_ptr[unsafe_offset=om1] = Scalar[OT](t1)
            if m_base + 2 < m_total:
                var om2 = (m_base + 2) * Int(n_out) + Int(row)
                comptime if HAS_RES:
                    out_ptr[unsafe_offset=om2] = Scalar[OT](t2 + Float32(res_ptr[unsafe_offset=om2]))
                else:
                    out_ptr[unsafe_offset=om2] = Scalar[OT](t2)
            if m_base + 3 < m_total:
                var om3 = (m_base + 3) * Int(n_out) + Int(row)
                comptime if HAS_RES:
                    out_ptr[unsafe_offset=om3] = Scalar[OT](t3 + Float32(res_ptr[unsafe_offset=om3]))
                else:
                    out_ptr[unsafe_offset=om3] = Scalar[OT](t3)

    def _dfm_gpu_qmm_gemv_w4[
        XT: DType,
        ST: DType,
        OT: DType,
        GROUP_SIZE: Int,
        HAS_BIAS: Bool,
        HAS_RES: Bool,
        NR: Int,
        BM: Int,
    ](
        x_ptr: Pointer[Scalar[XT], MutAnyOrigin],
        w_ptr: Pointer[UInt32, MutAnyOrigin],
        s_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        b_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        res_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        out_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        m_total: Int64,
        n_out: Int32,
        k_in: Int32,
    ):
        comptime BLOCK = 128
        comptime NWARPS = BLOCK // WARP_SIZE
        comptime WARP_ITERS = 4 // NWARPS
        comptime G_SHIFT = Int32(5) if GROUP_SIZE == 32 else (Int32(6) if GROUP_SIZE == 64 else Int32(7))
        comptime X_ALN = 8 if (XT == DType.int8 or XT == DType.uint8 or XT == DType.float8_e4m3fn or XT == DType.float8_e5m2) else 16

        var tid = Int32(thread_idx.x)
        var lane = tid % Int32(WARP_SIZE)
        var warp_id = tid // Int32(WARP_SIZE)
        var k_words = k_in >> Int32(3)
        var k_pairs = k_words >> Int32(1)
        var k_quads = k_words >> Int32(2)
        var num_groups = k_in >> G_SHIFT

        comptime if BM == 1:
            comptime if #{arch_is_nvidia_expr()}:
                var aln = ((Int(x_ptr) & (X_ALN - 1)) == 0) and ((Int(w_ptr) & 7) == 0) and ((Int(k_words) & 1) == 0)
                if aln:
                    comptime for w_iter in range(WARP_ITERS):
                        var warp_slot = warp_id + Int32(w_iter * NWARPS)
                        var row_base = (Int32(block_idx.x) * Int32(4) + warp_slot) * Int32(NR)
                        if row_base < n_out:
                            _dfm_w4_gemv_bm1_nv[XT, ST, OT, GROUP_SIZE, HAS_BIAS, HAS_RES, NR, True](
                                x_ptr, w_ptr, s_ptr, b_ptr, res_ptr, out_ptr, row_base, lane, n_out, k_words, k_pairs, num_groups
                            )
                else:
                    comptime for w_iter in range(WARP_ITERS):
                        var warp_slot = warp_id + Int32(w_iter * NWARPS)
                        var row_base = (Int32(block_idx.x) * Int32(4) + warp_slot) * Int32(NR)
                        if row_base < n_out:
                            _dfm_w4_gemv_bm1_nv[XT, ST, OT, GROUP_SIZE, HAS_BIAS, HAS_RES, NR, False](
                                x_ptr, w_ptr, s_ptr, b_ptr, res_ptr, out_ptr, row_base, lane, n_out, k_words, k_pairs, num_groups
                            )
            elif #{arch_is_apple_expr()}:
                comptime for w_iter in range(WARP_ITERS):
                    var warp_slot = warp_id + Int32(w_iter * NWARPS)
                    var row_base = (Int32(block_idx.x) * Int32(4) + warp_slot) * Int32(NR)
                    if row_base < n_out:
                        _dfm_w4_gemv_bm1_w4[XT, ST, OT, GROUP_SIZE, HAS_BIAS, HAS_RES, NR, False](
                            x_ptr, w_ptr, s_ptr, b_ptr, res_ptr, out_ptr, row_base, lane, n_out, k_words, k_quads, num_groups
                        )
            else:
                var aln = ((Int(x_ptr) & (X_ALN - 1)) == 0) and ((Int(w_ptr) & 15) == 0) and ((Int(k_words) & 3) == 0)
                if aln:
                    comptime for w_iter in range(WARP_ITERS):
                        var warp_slot = warp_id + Int32(w_iter * NWARPS)
                        var row_base = (Int32(block_idx.x) * Int32(4) + warp_slot) * Int32(NR)
                        if row_base < n_out:
                            _dfm_w4_gemv_bm1_w4[XT, ST, OT, GROUP_SIZE, HAS_BIAS, HAS_RES, NR, True](
                                x_ptr, w_ptr, s_ptr, b_ptr, res_ptr, out_ptr, row_base, lane, n_out, k_words, k_quads, num_groups
                            )
                else:
                    comptime for w_iter in range(WARP_ITERS):
                        var warp_slot = warp_id + Int32(w_iter * NWARPS)
                        var row_base = (Int32(block_idx.x) * Int32(4) + warp_slot) * Int32(NR)
                        if row_base < n_out:
                            _dfm_w4_gemv_bm1_w4[XT, ST, OT, GROUP_SIZE, HAS_BIAS, HAS_RES, NR, False](
                                x_ptr, w_ptr, s_ptr, b_ptr, res_ptr, out_ptr, row_base, lane, n_out, k_words, k_quads, num_groups
                            )
        else:
            var m_base = Int(block_idx.y) * 4
            var m_stride = Int(grid_dim.y) * 4
            var m_limit = Int(m_total)
            comptime if #{arch_is_apple_expr()}:
                while m_base < m_limit:
                    comptime for w_iter in range(WARP_ITERS):
                        var warp_slot = warp_id + Int32(w_iter * NWARPS)
                        var row = Int32(block_idx.x) * Int32(4) + warp_slot
                        if row < n_out:
                            _dfm_w4_gemv_bm4_warp[XT, ST, OT, GROUP_SIZE, HAS_BIAS, HAS_RES, False](
                                x_ptr, w_ptr, s_ptr, b_ptr, res_ptr, out_ptr, m_base, m_limit, row, lane, n_out, k_in, k_words, k_pairs, num_groups
                            )
                    m_base += m_stride
            else:
                var aln = ((Int(x_ptr) & (X_ALN - 1)) == 0) and ((Int(w_ptr) & 7) == 0) and ((Int(k_words) & 1) == 0) and ((Int(k_in) & 15) == 0)
                while m_base < m_limit:
                    if aln:
                        comptime for w_iter in range(WARP_ITERS):
                            var warp_slot = warp_id + Int32(w_iter * NWARPS)
                            var row = Int32(block_idx.x) * Int32(4) + warp_slot
                            if row < n_out:
                                _dfm_w4_gemv_bm4_warp[XT, ST, OT, GROUP_SIZE, HAS_BIAS, HAS_RES, True](
                                    x_ptr, w_ptr, s_ptr, b_ptr, res_ptr, out_ptr, m_base, m_limit, row, lane, n_out, k_in, k_words, k_pairs, num_groups
                                )
                    else:
                        comptime for w_iter in range(WARP_ITERS):
                            var warp_slot = warp_id + Int32(w_iter * NWARPS)
                            var row = Int32(block_idx.x) * Int32(4) + warp_slot
                            if row < n_out:
                                _dfm_w4_gemv_bm4_warp[XT, ST, OT, GROUP_SIZE, HAS_BIAS, HAS_RES, False](
                                    x_ptr, w_ptr, s_ptr, b_ptr, res_ptr, out_ptr, m_base, m_limit, row, lane, n_out, k_in, k_words, k_pairs, num_groups
                                )
                    m_base += m_stride
    """
    |> String.trim_trailing()
  end

  defp emit_gpu_qmm_gemv_w8_helper do
    """
    @always_inline
    def _dfm_w8_gemv_bm1_warp[
        XT: DType,
        ST: DType,
        OT: DType,
        GROUP_SIZE: Int,
        HAS_BIAS: Bool,
        HAS_RES: Bool,
        NR: Int,
        ALIGNED: Bool,
    ](
        x_ptr: Pointer[Scalar[XT], MutAnyOrigin],
        w_ptr: Pointer[UInt32, MutAnyOrigin],
        s_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        b_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        res_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        out_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        row_base: Int32,
        lane: Int32,
        n_out: Int32,
        k_words: Int32,
        k_pairs: Int32,
        num_groups: Int32,
    ):
        comptime PG_SHIFT = Int32(2) if GROUP_SIZE == 32 else (Int32(3) if GROUP_SIZE == 64 else Int32(4))
        comptime X_ALN = 8 if (XT == DType.int8 or XT == DType.uint8 or XT == DType.float8_e4m3fn or XT == DType.float8_e5m2) else 16
        comptime SH8 = SIMD[DType.uint32, 4](0, 8, 16, 24)
        comptime M8 = SIMD[DType.uint32, 4](0xFF)
        var a0 = Float32(0.0)
        var a1 = Float32(0.0)
        var p_idx = lane
        while p_idx < k_pairs:
            var w_off = p_idx << Int32(1)
            var k_off = Int(p_idx << Int32(3))
            var g_idx = p_idx >> PG_SHIFT
            var xv: SIMD[DType.float32, 8]
            comptime if ALIGNED:
                xv = x_ptr.unsafe_load[width=8, alignment=X_ALN](k_off).cast[DType.float32]()
            else:
                xv = x_ptr.unsafe_load[width=8](k_off).cast[DType.float32]()
            var xsum = xv.reduce_add()
            var x0 = xv.slice[4, offset=0]()
            var x1 = xv.slice[4, offset=4]()

            comptime for r in range(NR):
                var row = row_base + Int32(r)
                if row < n_out:
                    var w_base = Int(row) * Int(k_words) + Int(w_off)
                    var w0: UInt32
                    var w1: UInt32
                    comptime if ALIGNED:
                        var wd = w_ptr.unsafe_load[width=2, alignment=8](w_base)
                        w0 = wd[0]
                        w1 = wd[1]
                    else:
                        w0 = w_ptr[unsafe_offset=w_base]
                        w1 = w_ptr[unsafe_offset=w_base + 1]
                    var q0 = ((SIMD[DType.uint32, 4](w0) >> SH8) & M8).cast[DType.float32]()
                    var q1 = ((SIMD[DType.uint32, 4](w1) >> SH8) & M8).cast[DType.float32]()
                    var g = Int(row) * Int(num_groups) + Int(g_idx)
                    var s = Float32(s_ptr[unsafe_offset=g])
                    var dot = (x0 * q0 + x1 * q1).reduce_add()
                    var contrib: Float32
                    comptime if HAS_BIAS:
                        contrib = s * dot + Float32(b_ptr[unsafe_offset=g]) * xsum
                    else:
                        contrib = s * (dot - Float32(128.0) * xsum)
                    comptime if r == 0:
                        a0 += contrib
                    else:
                        a1 += contrib

            p_idx += Int32(WARP_SIZE)

        var t0 = warp_sum(a0)
        if lane == 0:
            var o0 = Int(row_base)
            comptime if HAS_RES:
                out_ptr[unsafe_offset=o0] = Scalar[OT](t0 + Float32(res_ptr[unsafe_offset=o0]))
            else:
                out_ptr[unsafe_offset=o0] = Scalar[OT](t0)
        comptime if NR >= 2:
            var t1 = warp_sum(a1)
            if lane == 0 and row_base + Int32(1) < n_out:
                var o1 = Int(row_base + Int32(1))
                comptime if HAS_RES:
                    out_ptr[unsafe_offset=o1] = Scalar[OT](t1 + Float32(res_ptr[unsafe_offset=o1]))
                else:
                    out_ptr[unsafe_offset=o1] = Scalar[OT](t1)

    @always_inline
    def _dfm_w8_gemv_bm4_warp[
        XT: DType,
        ST: DType,
        OT: DType,
        GROUP_SIZE: Int,
        HAS_BIAS: Bool,
        HAS_RES: Bool,
        ALIGNED: Bool,
    ](
        x_ptr: Pointer[Scalar[XT], MutAnyOrigin],
        w_ptr: Pointer[UInt32, MutAnyOrigin],
        s_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        b_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        res_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        out_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        m_base: Int,
        m_total: Int,
        row: Int32,
        lane: Int32,
        n_out: Int32,
        k_in: Int32,
        k_words: Int32,
        k_pairs: Int32,
        num_groups: Int32,
    ):
        comptime PG_SHIFT = Int32(2) if GROUP_SIZE == 32 else (Int32(3) if GROUP_SIZE == 64 else Int32(4))
        comptime X_ALN = 8 if (XT == DType.int8 or XT == DType.uint8 or XT == DType.float8_e4m3fn or XT == DType.float8_e5m2) else 16
        comptime SH8 = SIMD[DType.uint32, 4](0, 8, 16, 24)
        comptime M8 = SIMD[DType.uint32, 4](0xFF)
        var a0 = Float32(0.0)
        var a1 = Float32(0.0)
        var a2 = Float32(0.0)
        var a3 = Float32(0.0)
        var p_idx = lane
        while p_idx < k_pairs:
            var w_off = p_idx << Int32(1)
            var k_off = p_idx << Int32(3)
            var g_idx = p_idx >> PG_SHIFT
            var g_off = Int(row) * Int(num_groups) + Int(g_idx)
            var sc = Float32(s_ptr[unsafe_offset=g_off])
            var w_base = Int(row) * Int(k_words) + Int(w_off)
            var wda: UInt32
            var wdb: UInt32
            comptime if ALIGNED:
                var wd = w_ptr.unsafe_load[width=2, alignment=8](w_base)
                wda = wd[0]
                wdb = wd[1]
            else:
                wda = w_ptr[unsafe_offset=w_base]
                wdb = w_ptr[unsafe_offset=w_base + 1]
            var q0 = ((SIMD[DType.uint32, 4](wda) >> SH8) & M8).cast[DType.float32]()
            var q1 = ((SIMD[DType.uint32, 4](wdb) >> SH8) & M8).cast[DType.float32]()
            var wv: SIMD[DType.float32, 8]
            comptime if HAS_BIAS:
                var bi = Float32(b_ptr[unsafe_offset=g_off])
                wv = q0.join(q1) * sc + bi
            else:
                wv = (q0.join(q1) - Float32(128.0)) * sc

            comptime for mi in range(4):
                if m_base + mi < m_total:
                    var bx = (m_base + mi) * Int(k_in) + Int(k_off)
                    var xv: SIMD[DType.float32, 8]
                    comptime if ALIGNED:
                        xv = x_ptr.unsafe_load[width=8, alignment=X_ALN](bx).cast[DType.float32]()
                    else:
                        xv = x_ptr.unsafe_load[width=8](bx).cast[DType.float32]()
                    var dot_m = (xv * wv).reduce_add()
                    comptime if mi == 0:
                        a0 += dot_m
                    elif mi == 1:
                        a1 += dot_m
                    elif mi == 2:
                        a2 += dot_m
                    else:
                        a3 += dot_m
            p_idx += Int32(WARP_SIZE)

        var t0 = warp_sum(a0)
        var t1 = warp_sum(a1)
        var t2 = warp_sum(a2)
        var t3 = warp_sum(a3)
        if lane == 0:
            if m_base < m_total:
                var om0 = m_base * Int(n_out) + Int(row)
                comptime if HAS_RES:
                    out_ptr[unsafe_offset=om0] = Scalar[OT](t0 + Float32(res_ptr[unsafe_offset=om0]))
                else:
                    out_ptr[unsafe_offset=om0] = Scalar[OT](t0)
            if m_base + 1 < m_total:
                var om1 = (m_base + 1) * Int(n_out) + Int(row)
                comptime if HAS_RES:
                    out_ptr[unsafe_offset=om1] = Scalar[OT](t1 + Float32(res_ptr[unsafe_offset=om1]))
                else:
                    out_ptr[unsafe_offset=om1] = Scalar[OT](t1)
            if m_base + 2 < m_total:
                var om2 = (m_base + 2) * Int(n_out) + Int(row)
                comptime if HAS_RES:
                    out_ptr[unsafe_offset=om2] = Scalar[OT](t2 + Float32(res_ptr[unsafe_offset=om2]))
                else:
                    out_ptr[unsafe_offset=om2] = Scalar[OT](t2)
            if m_base + 3 < m_total:
                var om3 = (m_base + 3) * Int(n_out) + Int(row)
                comptime if HAS_RES:
                    out_ptr[unsafe_offset=om3] = Scalar[OT](t3 + Float32(res_ptr[unsafe_offset=om3]))
                else:
                    out_ptr[unsafe_offset=om3] = Scalar[OT](t3)

    def _dfm_gpu_qmm_gemv_w8[
        XT: DType,
        ST: DType,
        OT: DType,
        GROUP_SIZE: Int,
        HAS_BIAS: Bool,
        HAS_RES: Bool,
        NR: Int,
        BM: Int,
    ](
        x_ptr: Pointer[Scalar[XT], MutAnyOrigin],
        w_ptr: Pointer[UInt32, MutAnyOrigin],
        s_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        b_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        res_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        out_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        m_total: Int64,
        n_out: Int32,
        k_in: Int32,
    ):
        comptime BLOCK = 128
        comptime NWARPS = BLOCK // WARP_SIZE
        comptime WARP_ITERS = 4 // NWARPS
        comptime G_SHIFT = Int32(5) if GROUP_SIZE == 32 else (Int32(6) if GROUP_SIZE == 64 else Int32(7))
        comptime X_ALN = 8 if (XT == DType.int8 or XT == DType.uint8 or XT == DType.float8_e4m3fn or XT == DType.float8_e5m2) else 16
        var tid = Int32(thread_idx.x)
        var lane = tid % Int32(WARP_SIZE)
        var warp_id = tid // Int32(WARP_SIZE)
        var k_words = k_in >> Int32(2)
        var k_pairs = k_words >> Int32(1)
        var num_groups = k_in >> G_SHIFT

        comptime if BM == 1:
            comptime if #{arch_is_apple_expr()}:
                comptime for w_iter in range(WARP_ITERS):
                    var warp_slot = warp_id + Int32(w_iter * NWARPS)
                    var row_base = (Int32(block_idx.x) * Int32(4) + warp_slot) * Int32(NR)
                    if row_base < n_out:
                        _dfm_w8_gemv_bm1_warp[XT, ST, OT, GROUP_SIZE, HAS_BIAS, HAS_RES, NR, False](
                            x_ptr, w_ptr, s_ptr, b_ptr, res_ptr, out_ptr, row_base, lane, n_out, k_words, k_pairs, num_groups
                        )
            else:
                var aln = ((Int(x_ptr) & (X_ALN - 1)) == 0) and ((Int(w_ptr) & 7) == 0) and ((Int(k_words) & 1) == 0)
                if aln:
                    comptime for w_iter in range(WARP_ITERS):
                        var warp_slot = warp_id + Int32(w_iter * NWARPS)
                        var row_base = (Int32(block_idx.x) * Int32(4) + warp_slot) * Int32(NR)
                        if row_base < n_out:
                            _dfm_w8_gemv_bm1_warp[XT, ST, OT, GROUP_SIZE, HAS_BIAS, HAS_RES, NR, True](
                                x_ptr, w_ptr, s_ptr, b_ptr, res_ptr, out_ptr, row_base, lane, n_out, k_words, k_pairs, num_groups
                            )
                else:
                    comptime for w_iter in range(WARP_ITERS):
                        var warp_slot = warp_id + Int32(w_iter * NWARPS)
                        var row_base = (Int32(block_idx.x) * Int32(4) + warp_slot) * Int32(NR)
                        if row_base < n_out:
                            _dfm_w8_gemv_bm1_warp[XT, ST, OT, GROUP_SIZE, HAS_BIAS, HAS_RES, NR, False](
                                x_ptr, w_ptr, s_ptr, b_ptr, res_ptr, out_ptr, row_base, lane, n_out, k_words, k_pairs, num_groups
                            )
        else:
            var m_base = Int(block_idx.y) * 4
            var m_stride = Int(grid_dim.y) * 4
            var m_limit = Int(m_total)
            comptime if #{arch_is_apple_expr()}:
                while m_base < m_limit:
                    comptime for w_iter in range(WARP_ITERS):
                        var warp_slot = warp_id + Int32(w_iter * NWARPS)
                        var row = Int32(block_idx.x) * Int32(4) + warp_slot
                        if row < n_out:
                            _dfm_w8_gemv_bm4_warp[XT, ST, OT, GROUP_SIZE, HAS_BIAS, HAS_RES, False](
                                x_ptr, w_ptr, s_ptr, b_ptr, res_ptr, out_ptr, m_base, m_limit, row, lane, n_out, k_in, k_words, k_pairs, num_groups
                            )
                    m_base += m_stride
            else:
                var aln = ((Int(x_ptr) & (X_ALN - 1)) == 0) and ((Int(w_ptr) & 7) == 0) and ((Int(k_words) & 1) == 0) and ((Int(k_in) & 7) == 0)
                while m_base < m_limit:
                    if aln:
                        comptime for w_iter in range(WARP_ITERS):
                            var warp_slot = warp_id + Int32(w_iter * NWARPS)
                            var row = Int32(block_idx.x) * Int32(4) + warp_slot
                            if row < n_out:
                                _dfm_w8_gemv_bm4_warp[XT, ST, OT, GROUP_SIZE, HAS_BIAS, HAS_RES, True](
                                    x_ptr, w_ptr, s_ptr, b_ptr, res_ptr, out_ptr, m_base, m_limit, row, lane, n_out, k_in, k_words, k_pairs, num_groups
                                )
                    else:
                        comptime for w_iter in range(WARP_ITERS):
                            var warp_slot = warp_id + Int32(w_iter * NWARPS)
                            var row = Int32(block_idx.x) * Int32(4) + warp_slot
                            if row < n_out:
                                _dfm_w8_gemv_bm4_warp[XT, ST, OT, GROUP_SIZE, HAS_BIAS, HAS_RES, False](
                                    x_ptr, w_ptr, s_ptr, b_ptr, res_ptr, out_ptr, m_base, m_limit, row, lane, n_out, k_in, k_words, k_pairs, num_groups
                                )
                    m_base += m_stride
    """
    |> String.trim_trailing()
  end

  defp emit_gpu_copy_cols_2d_helper do
    """
    def _dfm_gpu_copy_cols_2d[
        T: DType,
        HAS_RES: Bool,
    ](
        src: Pointer[Scalar[T], MutAnyOrigin],
        res: Pointer[Scalar[T], MutAnyOrigin],
        dst: Pointer[Scalar[T], MutAnyOrigin],
        m_total: Int32,
        cur_n: Int32,
        n_total: Int32,
        n_offset: Int32,
    ):
        var idx = Int32(block_idx.x * block_dim.x + thread_idx.x)
        if idx >= m_total * cur_n:
            return
        var row = idx // cur_n
        var col = idx - row * cur_n
        var out_off = Int(row) * Int(n_total) + Int(n_offset) + Int(col)
        comptime if HAS_RES:
            dst[unsafe_offset=out_off] = Scalar[T](Float32(src[unsafe_offset=Int(idx)]) + Float32(res[unsafe_offset=out_off]))
        else:
            dst[unsafe_offset=out_off] = src[unsafe_offset=Int(idx)]
    """
    |> String.trim_trailing()
  end

  defp emit_gpu_add_buffers_helper do
    """
    def _dfm_gpu_add_buffers[
        T: DType,
    ](
        a: Pointer[Scalar[T], MutAnyOrigin],
        b: Pointer[Scalar[T], MutAnyOrigin],
        dst: Pointer[Scalar[T], MutAnyOrigin],
        total: Int64,
    ):
        comptime ALN = 16 if (T == DType.float32 or T == DType.float64) else (8 if (T == DType.float16 or T == DType.bfloat16) else 4)
        var idx = Int64(block_idx.x * block_dim.x + thread_idx.x)
        var base = idx * Int64(4)
        if base + Int64(4) <= total:
            var off = Int(base)
            var va = _dfm_load_vec[T, 4, ALN](a, off).cast[DType.float32]()
            var vb = _dfm_load_vec[T, 4, ALN](b, off).cast[DType.float32]()
            _dfm_store_vec[T, 4, ALN](dst, off, (va + vb).cast[T]())
        elif base < total:
            var rem = Int(total - base)
            var off = Int(base)
            for j in range(rem):
                dst[unsafe_offset=off + j] = Scalar[T](Float32(a[unsafe_offset=off + j]) + Float32(b[unsafe_offset=off + j]))
    """
    |> String.trim_trailing()
  end

  defp emit_gpu_qmm_gemm_w4_apple_m5_helper do
    """
    @always_inline
    def _dfm_qmm_m5_store_sub[DT: DType, HAS_RES: Bool](
        res_ptr: Pointer[Scalar[DT], MutAnyOrigin],
        out_ptr: Pointer[Scalar[DT], MutAnyOrigin],
        m_i: Int,
        n_i: Int,
        cb: Int,
        r_lo: Int,
        r_hi: Int,
        c_base: Int,
        frag: SIMD[DType.float32, 8],
    ):
        var col = c_base + cb
        if r_lo < m_i:
            var off = r_lo * n_i + col
            if (off & 3) == 0 and col + 3 < n_i:
                var v = frag.slice[4, offset=0]()
                comptime if HAS_RES:
                    v = v + res_ptr.unsafe_load[width=4](off).cast[DType.float32]()
                out_ptr.unsafe_store[width=4](off, v.cast[DT]())
            else:
                for j in range(4):
                    if col + j < n_i:
                        var v = frag[j]
                        comptime if HAS_RES:
                            v = v + Float32(res_ptr[unsafe_offset=off + j])
                        out_ptr[unsafe_offset=off + j] = Scalar[DT](v)
        if r_hi < m_i:
            var off = r_hi * n_i + col
            if (off & 3) == 0 and col + 3 < n_i:
                var v = frag.slice[4, offset=4]()
                comptime if HAS_RES:
                    v = v + res_ptr.unsafe_load[width=4](off).cast[DType.float32]()
                out_ptr.unsafe_store[width=4](off, v.cast[DT]())
            else:
                for j in range(4):
                    if col + j < n_i:
                        var v = frag[4 + j]
                        comptime if HAS_RES:
                            v = v + Float32(res_ptr[unsafe_offset=off + j])
                        out_ptr[unsafe_offset=off + j] = Scalar[DT](v)

    def _dfm_gpu_qmm_gemm_w4_apple_m5[
        DT: DType,
        ST: DType,
        GROUP_SIZE: Int,
        HAS_BIAS: Bool,
        HAS_RES: Bool,
    ](
        x_ptr: Pointer[Scalar[DT], MutAnyOrigin],
        w_ptr: Pointer[UInt32, MutAnyOrigin],
        s_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        b_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        res_ptr: Pointer[Scalar[DT], MutAnyOrigin],
        out_ptr: Pointer[Scalar[DT], MutAnyOrigin],
        m_total: Int32,
        n_out: Int32,
        k_in: Int32,
    ):
        comptime SH0 = SIMD[DType.uint32, 4](0, 4, 8, 12)
        comptime SH1 = SIMD[DType.uint32, 4](16, 20, 24, 28)
        comptime M4 = SIMD[DType.uint32, 4](0xF)
        comptime BK = 32 if GROUP_SIZE == 32 else 64
        comptime STRIDE = BK + 8
        comptime SUB_GROUPS = 2 if GROUP_SIZE == 128 else 1
        comptime STEPS_PER_SUB = 2 if GROUP_SIZE == 32 else 4
        comptime WORDS_PER_GROUP = GROUP_SIZE // 8
        comptime HALF_BK = BK // 2
        comptime HALF_WORDS = BK // 16

        var b_smem = stack_allocation[
            64 * STRIDE, DT, address_space=AddressSpace.shared
        ]()

        var tid = Int(thread_idx.x)
        var wid = tid >> 5
        var lid = Int(lane_id())
        var rb = ((lid & 7) >> 1) + ((lid & 16) >> 2)
        var cb = ((lid & 1) << 2) + (lid & 8)

        var m_blk = Int(block_idx.y) * 64
        var n_blk = Int(block_idx.x) * 64
        var m_i = Int(m_total)
        var n_i = Int(n_out)
        var k_i = Int(k_in)
        if m_blk >= m_i or n_blk >= n_i:
            return

        var m_base = m_blk + wid * 16
        var k_words = k_i >> 3
        var num_groups = k_i // GROUP_SIZE

        var c0 = SIMD[DType.float32, 8](0.0)
        var c1 = SIMD[DType.float32, 8](0.0)
        var c2 = SIMD[DType.float32, 8](0.0)
        var c3 = SIMD[DType.float32, 8](0.0)

        var mr0 = m_base + rb
        var mr1 = mr0 + 8

        var dn_loc = tid >> 1
        var dwp = tid & 1
        var dn_glob = n_blk + dn_loc
        var dsm_base = dn_loc * STRIDE + dwp * HALF_BK
        var d_word_off = dwp * HALF_WORDS

        var sn0 = rb * STRIDE + cb
        var sn1 = (rb + 8) * STRIDE + cb
        var sn2 = (rb + 16) * STRIDE + cb
        var sn3 = (rb + 24) * STRIDE + cb
        var sn4 = (rb + 32) * STRIDE + cb
        var sn5 = (rb + 40) * STRIDE + cb
        var sn6 = (rb + 48) * STRIDE + cb
        var sn7 = (rb + 56) * STRIDE + cb

        if (m_blk + 64 <= m_i) and (n_blk + 64 <= n_i):
            var g = 0
            while g < num_groups:
                var go = dn_glob * num_groups + g
                var s = Float32(s_ptr[unsafe_offset=go])
                var b: Float32
                comptime if HAS_BIAS:
                    b = Float32(b_ptr[unsafe_offset=go])
                else:
                    b = Float32(-8.0) * s

                comptime for sb in range(SUB_GROUPS):
                    var wg = g * WORDS_PER_GROUP + sb * 8
                    comptime if GROUP_SIZE == 32:
                        var w2 = w_ptr.unsafe_load[width=2](dn_glob * k_words + wg + d_word_off)
                        comptime for wi in range(2):
                            var d0 = (((SIMD[DType.uint32, 4](w2[wi]) >> SH0) & M4).cast[DType.float32]() * s + b).cast[DT]()
                            var d1 = (((SIMD[DType.uint32, 4](w2[wi]) >> SH1) & M4).cast[DType.float32]() * s + b).cast[DT]()
                            b_smem.unsafe_store[width=4](dsm_base + wi * 8 + 0, d0)
                            b_smem.unsafe_store[width=4](dsm_base + wi * 8 + 4, d1)
                    else:
                        var w4 = w_ptr.unsafe_load[width=4](dn_glob * k_words + wg + d_word_off)
                        comptime for wi in range(4):
                            var d0 = (((SIMD[DType.uint32, 4](w4[wi]) >> SH0) & M4).cast[DType.float32]() * s + b).cast[DT]()
                            var d1 = (((SIMD[DType.uint32, 4](w4[wi]) >> SH1) & M4).cast[DType.float32]() * s + b).cast[DT]()
                            b_smem.unsafe_store[width=4](dsm_base + wi * 8 + 0, d0)
                            b_smem.unsafe_store[width=4](dsm_base + wi * 8 + 4, d1)
                    barrier()

                    var k_sub = g * GROUP_SIZE + sb * 64
                    comptime for ks in range(STEPS_PER_SUB):
                        var k = k_sub + ks * 16
                        var ko = ks * 16
                        var af = x_ptr.unsafe_load[width=4](mr0 * k_i + k + cb).join(
                                 x_ptr.unsafe_load[width=4](mr1 * k_i + k + cb))
                        var bf0 = b_smem.unsafe_load[width=4](sn0 + ko).join(
                                  b_smem.unsafe_load[width=4](sn1 + ko))
                        var bf1 = b_smem.unsafe_load[width=4](sn2 + ko).join(
                                  b_smem.unsafe_load[width=4](sn3 + ko))
                        _mma_apple_transposable(c0, af, bf0, c0, False, True)
                        _mma_apple_transposable(c1, af, bf1, c1, False, True)
                        var bf2 = b_smem.unsafe_load[width=4](sn4 + ko).join(
                                  b_smem.unsafe_load[width=4](sn5 + ko))
                        var bf3 = b_smem.unsafe_load[width=4](sn6 + ko).join(
                                  b_smem.unsafe_load[width=4](sn7 + ko))
                        _mma_apple_transposable(c2, af, bf2, c2, False, True)
                        _mma_apple_transposable(c3, af, bf3, c3, False, True)
                    barrier()
                g += 1
        else:
            var g = 0
            while g < num_groups:
                var s = Float32(0.0)
                var b = Float32(0.0)
                if dn_glob < n_i:
                    var go = dn_glob * num_groups + g
                    s = Float32(s_ptr[unsafe_offset=go])
                    comptime if HAS_BIAS:
                        b = Float32(b_ptr[unsafe_offset=go])
                    else:
                        b = Float32(-8.0) * s

                comptime for sb in range(SUB_GROUPS):
                    var wg = g * WORDS_PER_GROUP + sb * 8
                    comptime if GROUP_SIZE == 32:
                        if dn_glob < n_i:
                            var w2 = w_ptr.unsafe_load[width=2](dn_glob * k_words + wg + d_word_off)
                            comptime for wi in range(2):
                                var d0 = (((SIMD[DType.uint32, 4](w2[wi]) >> SH0) & M4).cast[DType.float32]() * s + b).cast[DT]()
                                var d1 = (((SIMD[DType.uint32, 4](w2[wi]) >> SH1) & M4).cast[DType.float32]() * s + b).cast[DT]()
                                b_smem.unsafe_store[width=4](dsm_base + wi * 8 + 0, d0)
                                b_smem.unsafe_store[width=4](dsm_base + wi * 8 + 4, d1)
                        else:
                            comptime for wi in range(2):
                                b_smem.unsafe_store[width=4](dsm_base + wi * 8 + 0, SIMD[DT, 4](0.0))
                                b_smem.unsafe_store[width=4](dsm_base + wi * 8 + 4, SIMD[DT, 4](0.0))
                    else:
                        if dn_glob < n_i:
                            var w4 = w_ptr.unsafe_load[width=4](dn_glob * k_words + wg + d_word_off)
                            comptime for wi in range(4):
                                var d0 = (((SIMD[DType.uint32, 4](w4[wi]) >> SH0) & M4).cast[DType.float32]() * s + b).cast[DT]()
                                var d1 = (((SIMD[DType.uint32, 4](w4[wi]) >> SH1) & M4).cast[DType.float32]() * s + b).cast[DT]()
                                b_smem.unsafe_store[width=4](dsm_base + wi * 8 + 0, d0)
                                b_smem.unsafe_store[width=4](dsm_base + wi * 8 + 4, d1)
                        else:
                            comptime for wi in range(4):
                                b_smem.unsafe_store[width=4](dsm_base + wi * 8 + 0, SIMD[DT, 4](0.0))
                                b_smem.unsafe_store[width=4](dsm_base + wi * 8 + 4, SIMD[DT, 4](0.0))
                    barrier()

                    var k_sub = g * GROUP_SIZE + sb * 64
                    comptime for ks in range(STEPS_PER_SUB):
                        var k = k_sub + ks * 16
                        var ko = ks * 16
                        var al0 = x_ptr.unsafe_load[width=4](mr0 * k_i + k + cb) if mr0 < m_i else SIMD[DT, 4](0.0)
                        var al1 = x_ptr.unsafe_load[width=4](mr1 * k_i + k + cb) if mr1 < m_i else SIMD[DT, 4](0.0)
                        var af = al0.join(al1)
                        var bf0 = b_smem.unsafe_load[width=4](sn0 + ko).join(
                                  b_smem.unsafe_load[width=4](sn1 + ko))
                        var bf1 = b_smem.unsafe_load[width=4](sn2 + ko).join(
                                  b_smem.unsafe_load[width=4](sn3 + ko))
                        _mma_apple_transposable(c0, af, bf0, c0, False, True)
                        _mma_apple_transposable(c1, af, bf1, c1, False, True)
                        var bf2 = b_smem.unsafe_load[width=4](sn4 + ko).join(
                                  b_smem.unsafe_load[width=4](sn5 + ko))
                        var bf3 = b_smem.unsafe_load[width=4](sn6 + ko).join(
                                  b_smem.unsafe_load[width=4](sn7 + ko))
                        _mma_apple_transposable(c2, af, bf2, c2, False, True)
                        _mma_apple_transposable(c3, af, bf3, c3, False, True)
                    barrier()
                g += 1

        _dfm_qmm_m5_store_sub[DT, HAS_RES](res_ptr, out_ptr, m_i, n_i, cb, mr0, mr1, n_blk, c0)
        _dfm_qmm_m5_store_sub[DT, HAS_RES](res_ptr, out_ptr, m_i, n_i, cb, mr0, mr1, n_blk + 16, c1)
        _dfm_qmm_m5_store_sub[DT, HAS_RES](res_ptr, out_ptr, m_i, n_i, cb, mr0, mr1, n_blk + 32, c2)
        _dfm_qmm_m5_store_sub[DT, HAS_RES](res_ptr, out_ptr, m_i, n_i, cb, mr0, mr1, n_blk + 48, c3)
    """
    |> String.trim_trailing()
  end

  ## MoE Grouped Quantized MatMul (GPU Multi-Regime Emitters & Kernels)

  defp emit_gpu_gather_quant_matmul(st, scratch, %{apple_m5_mma?: apple_m5_mma?}) do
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

    pairs_e = SymDim.to_mojo_int(st.pairs)
    e_e = SymDim.to_mojo_int(st.e)
    n_e = SymDim.to_mojo_int(st.n)
    k_e = SymDim.to_mojo_int(st.k)
    m_lhs_e = SymDim.to_mojo_int(st.m_lhs)
    t_dim_e = SymDim.to_mojo_int(st.t_dim)

    out_dims = [st.pairs, st.n]

    red_dims =
      [st.e, st.k, st.m_lhs] ++
        if(st.x_mode == :broadcast_t, do: [st.t_dim], else: [])

    gemv_fn = if st.bits == 4, do: "_dfm_gpu_moe_gemv_w4", else: "_dfm_gpu_moe_gemv_w8"

    sort_entry = Map.get(Map.get(scratch, :moe_sort_plan, %{}), st.id)
    leader_id = if sort_entry, do: sort_entry.leader_id, else: st.id
    is_leader? = if sort_entry, do: sort_entry.is_leader?, else: true
    uses_m5? = gather_quant_matmul_uses_apple_m5_mma?(st, apple_m5_mma?)
    build_tiles? = if sort_entry, do: sort_entry.needs_tiles?, else: uses_m5?
    build_tiles_str = if build_tiles?, do: "True", else: "False"
    n_aligned = if SymDim.static_int?(st.n) and rem(st.n, 64) == 0, do: "True", else: "False"

    decode_call = fn p_expr, indent ->
      gx_e = "((#{n_e}) + 3) // 4"
      gy_e = "min(#{p_expr}, 65535)"

      "#{indent}ctx[].enqueue_function[#{gemv_fn}[#{xt}, #{sct}, #{ot}, #{rit}, #{lit}, #{st.group_size}, #{has_bias}, #{has_lhs_idx}, #{x_div_one}]](d_#{st.x}, d_#{st.packed}, d_#{st.scales}, #{b_buf}, d_#{st.rhs_indices}, #{l_buf}, d_#{st.out_node}, Int32(#{p_expr}), Int32(#{e_e}), Int32(#{n_e}), Int32(#{k_e}), Int64(#{m_lhs_e}), Int32(#{t_dim_e}), grid_dim=(#{gx_e}, #{gy_e}), block_dim=128)"
    end

    sort_only_call = fn p_expr, indent ->
      offs = Map.fetch!(scratch.quant_offsets, leader_id)
      off_off = SymDim.to_mojo_int(Map.fetch!(offs, :offsets))
      sp_off = SymDim.to_mojo_int(Map.fetch!(offs, :sorted_pairs))
      cnt_off = SymDim.to_mojo_int(Map.fetch!(offs, :counts))
      off_cnt = SymDim.to_mojo_int(SymDim.max_one(SymDim.add(st.e, 3)))
      sp_cnt = SymDim.to_mojo_int(SymDim.max_one(st.pairs))
      cnt_cnt = SymDim.to_mojo_int(SymDim.max_one(SymDim.add(st.e, 1)))
      ind2 = indent <> "    "

      {ts_decl, ts_arg} =
        if build_tiles? do
          ts_off = SymDim.to_mojo_int(Map.fetch!(offs, :tile_sched))
          ts_cnt = SymDim.to_mojo_int(moe_tile_sched_elems(st.e, st.pairs))

          {"#{indent}var _gqt_s_#{st.id} = DeviceBuffer[DType.int32](ctx[], _sptr.unsafe_offset(#{ts_off}).unsafe_bitcast[Int32](), #{ts_cnt}, owning=False)\n",
           "_gqt_s_#{st.id}"}
        else
          {"", "_gqo_s_#{st.id}"}
        end

      bm_expr =
        if build_tiles? do
          if SymDim.static_int?(st.pairs) and SymDim.static_int?(st.e) do
            if st.pairs <= 12 * st.e, do: "Int32(32)", else: "Int32(64)"
          else
            "(Int32(32) if (#{p_expr}) <= 12 * (#{e_e}) else Int32(64))"
          end
        else
          "Int32(64)"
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
      off_off = SymDim.to_mojo_int(Map.fetch!(offs, :offsets))
      sp_off = SymDim.to_mojo_int(Map.fetch!(offs, :sorted_pairs))
      off_cnt = SymDim.to_mojo_int(SymDim.max_one(SymDim.add(st.e, 3)))
      sp_cnt = SymDim.to_mojo_int(SymDim.max_one(st.pairs))
      ind2 = indent <> "    "

      if uses_m5? do
        ts_off = SymDim.to_mojo_int(Map.fetch!(offs, :tile_sched))
        ts_cnt = SymDim.to_mojo_int(moe_tile_sched_elems(st.e, st.pairs))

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
      else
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

  defp emit_gpu_moe_idx_helpers do
    """
    @always_inline
    def _dfm_moe_idx_valid[IT: DType](raw: Scalar[IT], limit: Int64) -> Int64:
        comptime if IT == DType.uint64:
            if limit <= Int64(0) or UInt64(raw) >= UInt64(limit):
                return Int64(-1)
            return Int64(UInt64(raw))
        else:
            var v = Int64(raw)
            if v < Int64(0) or v >= limit:
                return Int64(-1)
            return v

    @always_inline
    def _dfm_moe_sort_key[IT: DType](raw: Scalar[IT], e_total: Int64) -> Int32:
        comptime if IT == DType.uint64:
            if e_total <= Int64(0) or UInt64(raw) >= UInt64(e_total):
                return Int32(e_total)
            return Int32(UInt64(raw))
        else:
            var v = Int64(raw)
            if v < Int64(0):
                return Int32(-1)
            if v >= e_total:
                return Int32(e_total)
            return Int32(v)

    @always_inline
    def _dfm_moe_x_row[
        LIT: DType,
        HAS_LHS_IDX: Bool,
        X_DIV_ONE: Bool,
    ](
        lhs_idx_ptr: Pointer[Scalar[LIT], MutAnyOrigin],
        p: Int32,
        t_dim: Int32,
        m_lhs: Int64,
    ) -> Int64:
        comptime if HAS_LHS_IDX:
            return _dfm_moe_idx_valid[LIT](lhs_idx_ptr[unsafe_offset=Int(p)], m_lhs)
        elif X_DIV_ONE:
            var r = Int64(p)
            return r if (r >= Int64(0) and r < m_lhs) else Int64(-1)
        else:
            var r = Int64(p // t_dim)
            return r if (r >= Int64(0) and r < m_lhs) else Int64(-1)
    """
    |> String.trim_trailing()
  end

  defp emit_gpu_moe_gemv_w4_helper do
    """
    def _dfm_gpu_moe_gemv_w4[
        XT: DType,
        ST: DType,
        OT: DType,
        RIT: DType,
        LIT: DType,
        GROUP_SIZE: Int,
        HAS_BIAS: Bool,
        HAS_LHS_IDX: Bool,
        X_DIV_ONE: Bool,
    ](
        x_ptr: Pointer[Scalar[XT], MutAnyOrigin],
        w_ptr: Pointer[UInt32, MutAnyOrigin],
        s_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        b_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        rhs_idx_ptr: Pointer[Scalar[RIT], MutAnyOrigin],
        lhs_idx_ptr: Pointer[Scalar[LIT], MutAnyOrigin],
        out_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        pairs: Int32,
        e_total: Int32,
        n_out: Int32,
        k_in: Int32,
        m_lhs: Int64,
        t_dim: Int32,
    ):
        comptime BLOCK = 128
        comptime NWARPS = BLOCK // WARP_SIZE
        comptime WARP_ITERS = 4 // NWARPS
        comptime G_SHIFT = Int32(5) if GROUP_SIZE == 32 else (Int32(6) if GROUP_SIZE == 64 else Int32(7))
        comptime X_ALN = 16

        var tid = Int32(thread_idx.x)
        var lane = tid % Int32(WARP_SIZE)
        var warp_id = tid // Int32(WARP_SIZE)
        var k_words = k_in >> Int32(3)
        var k_pairs = k_words >> Int32(1)
        var k_quads = k_words >> Int32(2)
        var num_groups = k_in >> G_SHIFT
        var w_exp_stride = Int(n_out) * Int(k_words)
        var s_exp_stride = Int(n_out) * Int(num_groups)

        var p = Int32(block_idx.y)
        while p < pairs:
            var e_idx = _dfm_moe_idx_valid[RIT](rhs_idx_ptr[unsafe_offset=Int(p)], Int64(e_total))
            var x_row = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, p, t_dim, m_lhs)
            var out_row_ptr = out_ptr.unsafe_offset(Int(p) * Int(n_out))
            if e_idx < Int64(0) or x_row < Int64(0):
                comptime for w_iter in range(WARP_ITERS):
                    var warp_slot = warp_id + Int32(w_iter * NWARPS)
                    var row = Int32(block_idx.x) * Int32(4) + warp_slot
                    if lane == 0 and row < n_out:
                        out_row_ptr[unsafe_offset=Int(row)] = Scalar[OT](0.0)
            else:
                var x_row_ptr = x_ptr.unsafe_offset(Int(x_row) * Int(k_in))
                var w_exp_ptr = w_ptr.unsafe_offset(Int(e_idx) * w_exp_stride)
                var s_exp_ptr = s_ptr.unsafe_offset(Int(e_idx) * s_exp_stride)
                var b_exp_ptr = b_ptr.unsafe_offset(Int(e_idx) * s_exp_stride)
                comptime if #{arch_is_nvidia_expr()}:
                    var aln = ((Int(x_row_ptr) & (X_ALN - 1)) == 0) and ((Int(w_exp_ptr) & 7) == 0) and ((Int(k_words) & 1) == 0)
                    if aln:
                        comptime for w_iter in range(WARP_ITERS):
                            var warp_slot = warp_id + Int32(w_iter * NWARPS)
                            var row = Int32(block_idx.x) * Int32(4) + warp_slot
                            if row < n_out:
                                _dfm_w4_gemv_bm1_nv[XT, ST, OT, GROUP_SIZE, HAS_BIAS, False, 1, True](
                                    x_row_ptr, w_exp_ptr, s_exp_ptr, b_exp_ptr, out_row_ptr, out_row_ptr, row, lane, n_out, k_words, k_pairs, num_groups
                                )
                    else:
                        comptime for w_iter in range(WARP_ITERS):
                            var warp_slot = warp_id + Int32(w_iter * NWARPS)
                            var row = Int32(block_idx.x) * Int32(4) + warp_slot
                            if row < n_out:
                                _dfm_w4_gemv_bm1_nv[XT, ST, OT, GROUP_SIZE, HAS_BIAS, False, 1, False](
                                    x_row_ptr, w_exp_ptr, s_exp_ptr, b_exp_ptr, out_row_ptr, out_row_ptr, row, lane, n_out, k_words, k_pairs, num_groups
                                )
                elif #{arch_is_apple_expr()}:
                    comptime for w_iter in range(WARP_ITERS):
                        var warp_slot = warp_id + Int32(w_iter * NWARPS)
                        var row = Int32(block_idx.x) * Int32(4) + warp_slot
                        if row < n_out:
                            _dfm_w4_gemv_bm1_w4[XT, ST, OT, GROUP_SIZE, HAS_BIAS, False, 1, False](
                                x_row_ptr, w_exp_ptr, s_exp_ptr, b_exp_ptr, out_row_ptr, out_row_ptr, row, lane, n_out, k_words, k_quads, num_groups
                            )
                else:
                    var aln = ((Int(x_row_ptr) & (X_ALN - 1)) == 0) and ((Int(w_exp_ptr) & 15) == 0) and ((Int(k_words) & 3) == 0)
                    if aln:
                        comptime for w_iter in range(WARP_ITERS):
                            var warp_slot = warp_id + Int32(w_iter * NWARPS)
                            var row = Int32(block_idx.x) * Int32(4) + warp_slot
                            if row < n_out:
                                _dfm_w4_gemv_bm1_w4[XT, ST, OT, GROUP_SIZE, HAS_BIAS, False, 1, True](
                                    x_row_ptr, w_exp_ptr, s_exp_ptr, b_exp_ptr, out_row_ptr, out_row_ptr, row, lane, n_out, k_words, k_quads, num_groups
                                )
                    else:
                        comptime for w_iter in range(WARP_ITERS):
                            var warp_slot = warp_id + Int32(w_iter * NWARPS)
                            var row = Int32(block_idx.x) * Int32(4) + warp_slot
                            if row < n_out:
                                _dfm_w4_gemv_bm1_w4[XT, ST, OT, GROUP_SIZE, HAS_BIAS, False, 1, False](
                                    x_row_ptr, w_exp_ptr, s_exp_ptr, b_exp_ptr, out_row_ptr, out_row_ptr, row, lane, n_out, k_words, k_quads, num_groups
                                )
            p += Int32(grid_dim.y)
    """
    |> String.trim_trailing()
  end

  defp emit_gpu_moe_gemv_w8_helper do
    """
    def _dfm_gpu_moe_gemv_w8[
        XT: DType,
        ST: DType,
        OT: DType,
        RIT: DType,
        LIT: DType,
        GROUP_SIZE: Int,
        HAS_BIAS: Bool,
        HAS_LHS_IDX: Bool,
        X_DIV_ONE: Bool,
    ](
        x_ptr: Pointer[Scalar[XT], MutAnyOrigin],
        w_ptr: Pointer[UInt32, MutAnyOrigin],
        s_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        b_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        rhs_idx_ptr: Pointer[Scalar[RIT], MutAnyOrigin],
        lhs_idx_ptr: Pointer[Scalar[LIT], MutAnyOrigin],
        out_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        pairs: Int32,
        e_total: Int32,
        n_out: Int32,
        k_in: Int32,
        m_lhs: Int64,
        t_dim: Int32,
    ):
        comptime BLOCK = 128
        comptime NWARPS = BLOCK // WARP_SIZE
        comptime WARP_ITERS = 4 // NWARPS
        comptime G_SHIFT = Int32(5) if GROUP_SIZE == 32 else (Int32(6) if GROUP_SIZE == 64 else Int32(7))
        comptime X_ALN = 16

        var tid = Int32(thread_idx.x)
        var lane = tid % Int32(WARP_SIZE)
        var warp_id = tid // Int32(WARP_SIZE)
        var k_words = k_in >> Int32(2)
        var k_pairs = k_words >> Int32(1)
        var num_groups = k_in >> G_SHIFT
        var w_exp_stride = Int(n_out) * Int(k_words)
        var s_exp_stride = Int(n_out) * Int(num_groups)

        var p = Int32(block_idx.y)
        while p < pairs:
            var e_idx = _dfm_moe_idx_valid[RIT](rhs_idx_ptr[unsafe_offset=Int(p)], Int64(e_total))
            var x_row = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, p, t_dim, m_lhs)
            var out_row_ptr = out_ptr.unsafe_offset(Int(p) * Int(n_out))
            if e_idx < Int64(0) or x_row < Int64(0):
                comptime for w_iter in range(WARP_ITERS):
                    var warp_slot = warp_id + Int32(w_iter * NWARPS)
                    var row = Int32(block_idx.x) * Int32(4) + warp_slot
                    if lane == 0 and row < n_out:
                        out_row_ptr[unsafe_offset=Int(row)] = Scalar[OT](0.0)
            else:
                var x_row_ptr = x_ptr.unsafe_offset(Int(x_row) * Int(k_in))
                var w_exp_ptr = w_ptr.unsafe_offset(Int(e_idx) * w_exp_stride)
                var s_exp_ptr = s_ptr.unsafe_offset(Int(e_idx) * s_exp_stride)
                var b_exp_ptr = b_ptr.unsafe_offset(Int(e_idx) * s_exp_stride)
                comptime if #{arch_is_apple_expr()}:
                    comptime for w_iter in range(WARP_ITERS):
                        var warp_slot = warp_id + Int32(w_iter * NWARPS)
                        var row = Int32(block_idx.x) * Int32(4) + warp_slot
                        if row < n_out:
                            _dfm_w8_gemv_bm1_warp[XT, ST, OT, GROUP_SIZE, HAS_BIAS, False, 1, False](
                                x_row_ptr, w_exp_ptr, s_exp_ptr, b_exp_ptr, out_row_ptr, out_row_ptr, row, lane, n_out, k_words, k_pairs, num_groups
                            )
                else:
                    var aln = ((Int(x_row_ptr) & (X_ALN - 1)) == 0) and ((Int(w_exp_ptr) & 7) == 0) and ((Int(k_words) & 1) == 0)
                    if aln:
                        comptime for w_iter in range(WARP_ITERS):
                            var warp_slot = warp_id + Int32(w_iter * NWARPS)
                            var row = Int32(block_idx.x) * Int32(4) + warp_slot
                            if row < n_out:
                                _dfm_w8_gemv_bm1_warp[XT, ST, OT, GROUP_SIZE, HAS_BIAS, False, 1, True](
                                    x_row_ptr, w_exp_ptr, s_exp_ptr, b_exp_ptr, out_row_ptr, out_row_ptr, row, lane, n_out, k_words, k_pairs, num_groups
                                )
                    else:
                        comptime for w_iter in range(WARP_ITERS):
                            var warp_slot = warp_id + Int32(w_iter * NWARPS)
                            var row = Int32(block_idx.x) * Int32(4) + warp_slot
                            if row < n_out:
                                _dfm_w8_gemv_bm1_warp[XT, ST, OT, GROUP_SIZE, HAS_BIAS, False, 1, False](
                                    x_row_ptr, w_exp_ptr, s_exp_ptr, b_exp_ptr, out_row_ptr, out_row_ptr, row, lane, n_out, k_words, k_pairs, num_groups
                                )
            p += Int32(grid_dim.y)
    """
    |> String.trim_trailing()
  end

  defp emit_gpu_moe_partition_helpers do
    """
    @always_inline
    def _dfm_moe_append_tiles(
        tile_sched_ptr: Pointer[Int32, MutAnyOrigin],
        nt_in: Int32,
        exp_id: Int32,
        start: Int32,
        count: Int32,
        bm: Int32,
    ) -> Int32:
        var nt = nt_in
        var off = Int32(0)
        while off < count:
            var c = min(bm, count - off)
            var base = Int(nt) * 3 + 1
            tile_sched_ptr[unsafe_offset=base] = exp_id
            tile_sched_ptr[unsafe_offset=base + 1] = start + off
            tile_sched_ptr[unsafe_offset=base + 2] = c
            nt += Int32(1)
            off += bm
        return nt

    def _dfm_gpu_moe_sort_1cta[
        RIT: DType,
        LIT: DType,
        HAS_LHS_IDX: Bool,
        X_DIV_ONE: Bool,
        BUILD_TILES: Bool,
    ](
        rhs_idx_ptr: Pointer[Scalar[RIT], MutAnyOrigin],
        lhs_idx_ptr: Pointer[Scalar[LIT], MutAnyOrigin],
        off_ptr: Pointer[Int32, MutAnyOrigin],
        sorted_pairs_ptr: Pointer[Int32, MutAnyOrigin],
        tile_sched_ptr: Pointer[Int32, MutAnyOrigin],
        pairs: Int32,
        e_total: Int32,
        m_lhs: Int64,
        t_dim: Int32,
        bm: Int32,
    ):
        var smem = stack_allocation[513, Int32, address_space=AddressSpace.shared]()
        var tid = Int(thread_idx.x)
        var ei = Int(e_total)
        var pi = Int(pairs)

        var b = tid
        while b <= ei:
            smem[unsafe_offset=b] = Int32(0)
            b += 256
        barrier()

        var p = tid
        while p < pi:
            var e_idx = _dfm_moe_idx_valid[RIT](rhs_idx_ptr[unsafe_offset=p], Int64(e_total))
            var x_row = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, Int32(p), t_dim, m_lhs)
            var bin = Int(e_idx) if (e_idx >= Int64(0) and x_row >= Int64(0)) else ei
            _ = Atomic.fetch_add(smem.unsafe_offset(bin), Int32(1))
            p += 256
        barrier()

        if tid == 0:
            var acc = Int32(0)
            var nt = Int32(0)
            for k in range(ei + 1):
                var c = smem[unsafe_offset=k]
                off_ptr[unsafe_offset=k] = acc
                smem[unsafe_offset=k] = acc
                comptime if BUILD_TILES:
                    if c > Int32(0):
                        var eid = Int32(k) if k < ei else Int32(-1)
                        nt = _dfm_moe_append_tiles(tile_sched_ptr, nt, eid, acc, c, bm)
                acc += c
            off_ptr[unsafe_offset=ei + 1] = acc
            off_ptr[unsafe_offset=ei + 2] = Int32(0)
            comptime if BUILD_TILES:
                tile_sched_ptr[unsafe_offset=0] = nt
        barrier()

        p = tid
        while p < pi:
            var e_idx = _dfm_moe_idx_valid[RIT](rhs_idx_ptr[unsafe_offset=p], Int64(e_total))
            var x_row = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, Int32(p), t_dim, m_lhs)
            var bin = Int(e_idx) if (e_idx >= Int64(0) and x_row >= Int64(0)) else ei
            var pos = Atomic.fetch_add(smem.unsafe_offset(bin), Int32(1))
            sorted_pairs_ptr[unsafe_offset=Int(pos)] = Int32(p)
            p += 256

    def _dfm_gpu_moe_hist[
        RIT: DType,
        LIT: DType,
        HAS_LHS_IDX: Bool,
        X_DIV_ONE: Bool,
    ](
        rhs_idx_ptr: Pointer[Scalar[RIT], MutAnyOrigin],
        lhs_idx_ptr: Pointer[Scalar[LIT], MutAnyOrigin],
        counts_ptr: Pointer[Int32, MutAnyOrigin],
        pairs: Int32,
        e_total: Int32,
        m_lhs: Int64,
        t_dim: Int32,
    ):
        var ei = Int(e_total)
        var pi = Int(pairs)
        var stride = Int(grid_dim.x) * Int(block_dim.x)
        var p = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
        while p < pi:
            var e_idx = _dfm_moe_idx_valid[RIT](rhs_idx_ptr[unsafe_offset=p], Int64(e_total))
            var x_row = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, Int32(p), t_dim, m_lhs)
            var bin = Int(e_idx) if (e_idx >= Int64(0) and x_row >= Int64(0)) else ei
            _ = Atomic.fetch_add(counts_ptr.unsafe_offset(bin), Int32(1))
            p += stride

    def _dfm_gpu_moe_scan[BUILD_TILES: Bool](
        counts_ptr: Pointer[Int32, MutAnyOrigin],
        off_ptr: Pointer[Int32, MutAnyOrigin],
        tile_sched_ptr: Pointer[Int32, MutAnyOrigin],
        e_total: Int32,
        bm: Int32,
    ):
        if Int(block_idx.x) == 0 and Int(thread_idx.x) == 0:
            var ei = Int(e_total)
            var acc = Int32(0)
            var nt = Int32(0)
            for k in range(ei + 1):
                var c = counts_ptr[unsafe_offset=k]
                off_ptr[unsafe_offset=k] = acc
                counts_ptr[unsafe_offset=k] = acc
                comptime if BUILD_TILES:
                    if c > Int32(0):
                        var eid = Int32(k) if k < ei else Int32(-1)
                        nt = _dfm_moe_append_tiles(tile_sched_ptr, nt, eid, acc, c, bm)
                acc += c
            off_ptr[unsafe_offset=ei + 1] = acc
            off_ptr[unsafe_offset=ei + 2] = Int32(0)
            comptime if BUILD_TILES:
                tile_sched_ptr[unsafe_offset=0] = nt

    def _dfm_gpu_moe_scatter[
        RIT: DType,
        LIT: DType,
        HAS_LHS_IDX: Bool,
        X_DIV_ONE: Bool,
    ](
        rhs_idx_ptr: Pointer[Scalar[RIT], MutAnyOrigin],
        lhs_idx_ptr: Pointer[Scalar[LIT], MutAnyOrigin],
        cursor_ptr: Pointer[Int32, MutAnyOrigin],
        sorted_pairs_ptr: Pointer[Int32, MutAnyOrigin],
        pairs: Int32,
        e_total: Int32,
        m_lhs: Int64,
        t_dim: Int32,
    ):
        var ei = Int(e_total)
        var pi = Int(pairs)
        var stride = Int(grid_dim.x) * Int(block_dim.x)
        var p = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
        while p < pi:
            var e_idx = _dfm_moe_idx_valid[RIT](rhs_idx_ptr[unsafe_offset=p], Int64(e_total))
            var x_row = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, Int32(p), t_dim, m_lhs)
            var bin = Int(e_idx) if (e_idx >= Int64(0) and x_row >= Int64(0)) else ei
            var pos = Atomic.fetch_add(cursor_ptr.unsafe_offset(bin), Int32(1))
            sorted_pairs_ptr[unsafe_offset=Int(pos)] = Int32(p)
            p += stride

    def _dfm_gpu_moe_sorted_scan[
        RIT: DType,
        LIT: DType,
        HAS_LHS_IDX: Bool,
        X_DIV_ONE: Bool,
        BUILD_TILES: Bool,
    ](
        rhs_idx_ptr: Pointer[Scalar[RIT], MutAnyOrigin],
        lhs_idx_ptr: Pointer[Scalar[LIT], MutAnyOrigin],
        off_ptr: Pointer[Int32, MutAnyOrigin],
        sorted_pairs_ptr: Pointer[Int32, MutAnyOrigin],
        counts_ptr: Pointer[Int32, MutAnyOrigin],
        tile_sched_ptr: Pointer[Int32, MutAnyOrigin],
        pairs: Int32,
        e_total: Int32,
        m_lhs: Int64,
        t_dim: Int32,
        bm: Int32,
    ):
        var unsorted = stack_allocation[1, Int32, address_space=AddressSpace.shared]()
        var s_off = stack_allocation[513, Int32, address_space=AddressSpace.shared]()
        var tid = Int(thread_idx.x)
        var ei = Int(e_total)
        var pi = Int(pairs)

        if tid == 0:
            unsorted[unsafe_offset=0] = Int32(0)
        barrier()

        var p = tid + 1
        while p < pi:
            var kp = _dfm_moe_sort_key[RIT](rhs_idx_ptr[unsafe_offset=p - 1], Int64(e_total))
            var kc = _dfm_moe_sort_key[RIT](rhs_idx_ptr[unsafe_offset=p], Int64(e_total))
            if kp > kc:
                _ = Atomic.fetch_add(unsorted, Int32(1))
                break
            p += 256
        comptime if HAS_LHS_IDX and BUILD_TILES:
            var q = tid
            while q < pi:
                var xr = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, Int32(q), t_dim, m_lhs)
                if xr < Int64(0):
                    _ = Atomic.fetch_add(unsorted, Int32(1))
                    break
                q += 256
        barrier()

        if unsorted[unsafe_offset=0] == Int32(0):
            if ei <= 512:
                var e = tid
                while e <= ei:
                    var lo = 0
                    var hi = pi
                    while lo < hi:
                        var mid = (lo + hi) >> 1
                        var km = _dfm_moe_sort_key[RIT](rhs_idx_ptr[unsafe_offset=mid], Int64(e_total))
                        if km < Int32(e):
                            lo = mid + 1
                        else:
                            hi = mid
                    var lo_i32 = Int32(lo)
                    off_ptr[unsafe_offset=e] = lo_i32
                    s_off[unsafe_offset=e] = lo_i32
                    e += 256
                comptime if BUILD_TILES:
                    var sp = tid
                    while sp < pi:
                        sorted_pairs_ptr[unsafe_offset=sp] = Int32(sp)
                        sp += 256
                barrier()
                if tid == 0:
                    off_ptr[unsafe_offset=ei + 1] = pairs
                    off_ptr[unsafe_offset=ei + 2] = Int32(1)
                    comptime if BUILD_TILES:
                        var nt = Int32(0)
                        for k in range(ei):
                            var s = s_off[unsafe_offset=k]
                            var c = s_off[unsafe_offset=k + 1] - s
                            if c > Int32(0):
                                nt = _dfm_moe_append_tiles(tile_sched_ptr, nt, Int32(k), s, c, bm)
                        var neg_end = s_off[unsafe_offset=0]
                        if neg_end > Int32(0):
                            nt = _dfm_moe_append_tiles(tile_sched_ptr, nt, Int32(-1), Int32(0), neg_end, bm)
                        var hi_s = s_off[unsafe_offset=ei]
                        var hi_c = pairs - hi_s
                        if hi_c > Int32(0):
                            nt = _dfm_moe_append_tiles(tile_sched_ptr, nt, Int32(-1), hi_s, hi_c, bm)
                        tile_sched_ptr[unsafe_offset=0] = nt
            else:
                var e = tid
                while e <= ei:
                    var lo = 0
                    var hi = pi
                    while lo < hi:
                        var mid = (lo + hi) >> 1
                        var km = _dfm_moe_sort_key[RIT](rhs_idx_ptr[unsafe_offset=mid], Int64(e_total))
                        if km < Int32(e):
                            lo = mid + 1
                        else:
                            hi = mid
                    off_ptr[unsafe_offset=e] = Int32(lo)
                    e += 256
                comptime if BUILD_TILES:
                    var sp = tid
                    while sp < pi:
                        sorted_pairs_ptr[unsafe_offset=sp] = Int32(sp)
                        sp += 256
                _dfm_gpu_device_barrier()
                if tid == 0:
                    off_ptr[unsafe_offset=ei + 1] = pairs
                    off_ptr[unsafe_offset=ei + 2] = Int32(1)
                    comptime if BUILD_TILES:
                        var nt = Int32(0)
                        for k in range(ei):
                            var s = off_ptr[unsafe_offset=k]
                            var c = off_ptr[unsafe_offset=k + 1] - s
                            if c > Int32(0):
                                nt = _dfm_moe_append_tiles(tile_sched_ptr, nt, Int32(k), s, c, bm)
                        var neg_end = off_ptr[unsafe_offset=0]
                        if neg_end > Int32(0):
                            nt = _dfm_moe_append_tiles(tile_sched_ptr, nt, Int32(-1), Int32(0), neg_end, bm)
                        var hi_s = off_ptr[unsafe_offset=ei]
                        var hi_c = pairs - hi_s
                        if hi_c > Int32(0):
                            nt = _dfm_moe_append_tiles(tile_sched_ptr, nt, Int32(-1), hi_s, hi_c, bm)
                        tile_sched_ptr[unsafe_offset=0] = nt
        else:
            if tid == 0:
                for k in range(ei + 1):
                    counts_ptr[unsafe_offset=k] = Int32(0)
                for j in range(pi):
                    var e_idx = _dfm_moe_idx_valid[RIT](rhs_idx_ptr[unsafe_offset=j], Int64(e_total))
                    var x_row = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, Int32(j), t_dim, m_lhs)
                    var bin = Int(e_idx) if (e_idx >= Int64(0) and x_row >= Int64(0)) else ei
                    counts_ptr[unsafe_offset=bin] = counts_ptr[unsafe_offset=bin] + Int32(1)
                var acc = Int32(0)
                var nt = Int32(0)
                for k in range(ei + 1):
                    var c = counts_ptr[unsafe_offset=k]
                    off_ptr[unsafe_offset=k] = acc
                    counts_ptr[unsafe_offset=k] = acc
                    comptime if BUILD_TILES:
                        if c > Int32(0):
                            var eid = Int32(k) if k < ei else Int32(-1)
                            nt = _dfm_moe_append_tiles(tile_sched_ptr, nt, eid, acc, c, bm)
                    acc += c
                off_ptr[unsafe_offset=ei + 1] = acc
                off_ptr[unsafe_offset=ei + 2] = Int32(0)
                comptime if BUILD_TILES:
                    tile_sched_ptr[unsafe_offset=0] = nt
                for j in range(pi):
                    var e_idx = _dfm_moe_idx_valid[RIT](rhs_idx_ptr[unsafe_offset=j], Int64(e_total))
                    var x_row = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, Int32(j), t_dim, m_lhs)
                    var bin = Int(e_idx) if (e_idx >= Int64(0) and x_row >= Int64(0)) else ei
                    var pos = counts_ptr[unsafe_offset=bin]
                    counts_ptr[unsafe_offset=bin] = pos + Int32(1)
                    sorted_pairs_ptr[unsafe_offset=Int(pos)] = Int32(j)
    """
    |> String.trim_trailing()
  end

  defp emit_gpu_moe_gemm_w4_helper do
    """
    @always_inline
    def _dfm_moe_gemm_w4_warp[
        XT: DType,
        ST: DType,
        OT: DType,
        GROUP_SIZE: Int,
        HAS_BIAS: Bool,
        ALIGNED: Bool,
    ](
        x_ptr: Pointer[Scalar[XT], MutAnyOrigin],
        w_ptr: Pointer[UInt32, MutAnyOrigin],
        s_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        b_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        out_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        row: Int32,
        lane: Int32,
        n_out: Int32,
        k_in: Int32,
        k_words: Int32,
        k_pairs: Int32,
        num_groups: Int32,
        p0: Int32, p1: Int32, p2: Int32, p3: Int32, p4: Int32, p5: Int32, p6: Int32, p7: Int32,
        xr0: Int64, xr1: Int64, xr2: Int64, xr3: Int64, xr4: Int64, xr5: Int64, xr6: Int64, xr7: Int64,
    ):
        comptime PG_SHIFT = Int32(1) if GROUP_SIZE == 32 else (Int32(2) if GROUP_SIZE == 64 else Int32(3))
        comptime X_ALN = 16
        comptime SH0 = SIMD[DType.uint32, 4](0, 4, 8, 12)
        comptime SH1 = SIMD[DType.uint32, 4](16, 20, 24, 28)
        comptime M4 = SIMD[DType.uint32, 4](0xF)

        var a0 = Float32(0.0)
        var a1 = Float32(0.0)
        var a2 = Float32(0.0)
        var a3 = Float32(0.0)
        var a4 = Float32(0.0)
        var a5 = Float32(0.0)
        var a6 = Float32(0.0)
        var a7 = Float32(0.0)

        var k_i = Int(k_in)
        var p_idx = lane
        while p_idx < k_pairs:
            var w_off = p_idx << Int32(1)
            var k_off = Int(p_idx << Int32(4))
            var g_idx = p_idx >> PG_SHIFT
            var w_base = Int(row) * Int(k_words) + Int(w_off)
            var wda: UInt32
            var wdb: UInt32
            comptime if ALIGNED:
                var wd = w_ptr.unsafe_load[width=2, alignment=8](w_base)
                wda = wd[0]
                wdb = wd[1]
            else:
                wda = w_ptr[unsafe_offset=w_base]
                wdb = w_ptr[unsafe_offset=w_base + 1]
            var g_off = Int(row) * Int(num_groups) + Int(g_idx)
            var sc = Float32(s_ptr[unsafe_offset=g_off])
            var q01: SIMD[DType.float32, 8]
            var q23: SIMD[DType.float32, 8]
            comptime if #{arch_is_nvidia_expr()}:
                q01 = _dfm_unpack_w4_one8(wda)
                q23 = _dfm_unpack_w4_one8(wdb)
            else:
                var q0 = ((SIMD[DType.uint32, 4](wda) >> SH0) & M4).cast[DType.float32]()
                var q1 = ((SIMD[DType.uint32, 4](wda) >> SH1) & M4).cast[DType.float32]()
                var q2 = ((SIMD[DType.uint32, 4](wdb) >> SH0) & M4).cast[DType.float32]()
                var q3 = ((SIMD[DType.uint32, 4](wdb) >> SH1) & M4).cast[DType.float32]()
                q01 = q0.join(q1)
                q23 = q2.join(q3)
            var w0: SIMD[DType.float32, 8]
            var w1: SIMD[DType.float32, 8]
            comptime if HAS_BIAS:
                var bi = Float32(b_ptr[unsafe_offset=g_off])
                w0 = q01 * sc + bi
                w1 = q23 * sc + bi
            else:
                w0 = (q01 - Float32(8.0)) * sc
                w1 = (q23 - Float32(8.0)) * sc

            if xr0 >= Int64(0):
                var bx = Int(xr0) * k_i + k_off
                comptime if ALIGNED:
                    a0 += (x_ptr.unsafe_load[width=8, alignment=X_ALN](bx).cast[DType.float32]() * w0 + x_ptr.unsafe_load[width=8, alignment=X_ALN](bx + 8).cast[DType.float32]() * w1).reduce_add()
                else:
                    a0 += (x_ptr.unsafe_load[width=8](bx).cast[DType.float32]() * w0 + x_ptr.unsafe_load[width=8](bx + 8).cast[DType.float32]() * w1).reduce_add()
            if xr1 >= Int64(0):
                var bx = Int(xr1) * k_i + k_off
                comptime if ALIGNED:
                    a1 += (x_ptr.unsafe_load[width=8, alignment=X_ALN](bx).cast[DType.float32]() * w0 + x_ptr.unsafe_load[width=8, alignment=X_ALN](bx + 8).cast[DType.float32]() * w1).reduce_add()
                else:
                    a1 += (x_ptr.unsafe_load[width=8](bx).cast[DType.float32]() * w0 + x_ptr.unsafe_load[width=8](bx + 8).cast[DType.float32]() * w1).reduce_add()
            if xr2 >= Int64(0):
                var bx = Int(xr2) * k_i + k_off
                comptime if ALIGNED:
                    a2 += (x_ptr.unsafe_load[width=8, alignment=X_ALN](bx).cast[DType.float32]() * w0 + x_ptr.unsafe_load[width=8, alignment=X_ALN](bx + 8).cast[DType.float32]() * w1).reduce_add()
                else:
                    a2 += (x_ptr.unsafe_load[width=8](bx).cast[DType.float32]() * w0 + x_ptr.unsafe_load[width=8](bx + 8).cast[DType.float32]() * w1).reduce_add()
            if xr3 >= Int64(0):
                var bx = Int(xr3) * k_i + k_off
                comptime if ALIGNED:
                    a3 += (x_ptr.unsafe_load[width=8, alignment=X_ALN](bx).cast[DType.float32]() * w0 + x_ptr.unsafe_load[width=8, alignment=X_ALN](bx + 8).cast[DType.float32]() * w1).reduce_add()
                else:
                    a3 += (x_ptr.unsafe_load[width=8](bx).cast[DType.float32]() * w0 + x_ptr.unsafe_load[width=8](bx + 8).cast[DType.float32]() * w1).reduce_add()
            if xr4 >= Int64(0):
                var bx = Int(xr4) * k_i + k_off
                comptime if ALIGNED:
                    a4 += (x_ptr.unsafe_load[width=8, alignment=X_ALN](bx).cast[DType.float32]() * w0 + x_ptr.unsafe_load[width=8, alignment=X_ALN](bx + 8).cast[DType.float32]() * w1).reduce_add()
                else:
                    a4 += (x_ptr.unsafe_load[width=8](bx).cast[DType.float32]() * w0 + x_ptr.unsafe_load[width=8](bx + 8).cast[DType.float32]() * w1).reduce_add()
            if xr5 >= Int64(0):
                var bx = Int(xr5) * k_i + k_off
                comptime if ALIGNED:
                    a5 += (x_ptr.unsafe_load[width=8, alignment=X_ALN](bx).cast[DType.float32]() * w0 + x_ptr.unsafe_load[width=8, alignment=X_ALN](bx + 8).cast[DType.float32]() * w1).reduce_add()
                else:
                    a5 += (x_ptr.unsafe_load[width=8](bx).cast[DType.float32]() * w0 + x_ptr.unsafe_load[width=8](bx + 8).cast[DType.float32]() * w1).reduce_add()
            if xr6 >= Int64(0):
                var bx = Int(xr6) * k_i + k_off
                comptime if ALIGNED:
                    a6 += (x_ptr.unsafe_load[width=8, alignment=X_ALN](bx).cast[DType.float32]() * w0 + x_ptr.unsafe_load[width=8, alignment=X_ALN](bx + 8).cast[DType.float32]() * w1).reduce_add()
                else:
                    a6 += (x_ptr.unsafe_load[width=8](bx).cast[DType.float32]() * w0 + x_ptr.unsafe_load[width=8](bx + 8).cast[DType.float32]() * w1).reduce_add()
            if xr7 >= Int64(0):
                var bx = Int(xr7) * k_i + k_off
                comptime if ALIGNED:
                    a7 += (x_ptr.unsafe_load[width=8, alignment=X_ALN](bx).cast[DType.float32]() * w0 + x_ptr.unsafe_load[width=8, alignment=X_ALN](bx + 8).cast[DType.float32]() * w1).reduce_add()
                else:
                    a7 += (x_ptr.unsafe_load[width=8](bx).cast[DType.float32]() * w0 + x_ptr.unsafe_load[width=8](bx + 8).cast[DType.float32]() * w1).reduce_add()
            p_idx += Int32(WARP_SIZE)

        var t0 = warp_sum(a0)
        var t1 = warp_sum(a1)
        var t2 = warp_sum(a2)
        var t3 = warp_sum(a3)
        var t4 = warp_sum(a4)
        var t5 = warp_sum(a5)
        var t6 = warp_sum(a6)
        var t7 = warp_sum(a7)
        if lane == 0:
            var n_i = Int(n_out)
            var r_i = Int(row)
            if p0 >= Int32(0):
                out_ptr[unsafe_offset=Int(p0) * n_i + r_i] = Scalar[OT](t0) if xr0 >= Int64(0) else Scalar[OT](0.0)
            if p1 >= Int32(0):
                out_ptr[unsafe_offset=Int(p1) * n_i + r_i] = Scalar[OT](t1) if xr1 >= Int64(0) else Scalar[OT](0.0)
            if p2 >= Int32(0):
                out_ptr[unsafe_offset=Int(p2) * n_i + r_i] = Scalar[OT](t2) if xr2 >= Int64(0) else Scalar[OT](0.0)
            if p3 >= Int32(0):
                out_ptr[unsafe_offset=Int(p3) * n_i + r_i] = Scalar[OT](t3) if xr3 >= Int64(0) else Scalar[OT](0.0)
            if p4 >= Int32(0):
                out_ptr[unsafe_offset=Int(p4) * n_i + r_i] = Scalar[OT](t4) if xr4 >= Int64(0) else Scalar[OT](0.0)
            if p5 >= Int32(0):
                out_ptr[unsafe_offset=Int(p5) * n_i + r_i] = Scalar[OT](t5) if xr5 >= Int64(0) else Scalar[OT](0.0)
            if p6 >= Int32(0):
                out_ptr[unsafe_offset=Int(p6) * n_i + r_i] = Scalar[OT](t6) if xr6 >= Int64(0) else Scalar[OT](0.0)
            if p7 >= Int32(0):
                out_ptr[unsafe_offset=Int(p7) * n_i + r_i] = Scalar[OT](t7) if xr7 >= Int64(0) else Scalar[OT](0.0)

    def _dfm_gpu_moe_gemm_w4[
        XT: DType,
        ST: DType,
        OT: DType,
        LIT: DType,
        GROUP_SIZE: Int,
        HAS_BIAS: Bool,
        HAS_LHS_IDX: Bool,
        X_DIV_ONE: Bool,
    ](
        x_ptr: Pointer[Scalar[XT], MutAnyOrigin],
        w_ptr: Pointer[UInt32, MutAnyOrigin],
        s_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        b_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        lhs_idx_ptr: Pointer[Scalar[LIT], MutAnyOrigin],
        off_ptr: Pointer[Int32, MutAnyOrigin],
        sorted_pairs_ptr: Pointer[Int32, MutAnyOrigin],
        out_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        pairs: Int32,
        e_total: Int32,
        n_out: Int32,
        k_in: Int32,
        m_lhs: Int64,
        t_dim: Int32,
        m_splits: Int32,
    ):
        comptime BLOCK = 128
        comptime NWARPS = BLOCK // WARP_SIZE
        comptime WARP_ITERS = 4 // NWARPS
        comptime G_SHIFT = Int32(5) if GROUP_SIZE == 32 else (Int32(6) if GROUP_SIZE == 64 else Int32(7))

        var tid = Int32(thread_idx.x)
        var lane = tid % Int32(WARP_SIZE)
        var warp_id = tid // Int32(WARP_SIZE)
        var n_tile = Int32(block_idx.x) // m_splits
        var m_split = Int32(block_idx.x) - n_tile * m_splits
        var k_words = k_in >> Int32(3)
        var k_pairs = k_words >> Int32(1)
        var num_groups = k_in >> G_SHIFT
        var w_exp_stride = Int(n_out) * Int(k_words)
        var s_exp_stride = Int(n_out) * Int(num_groups)
        var mode_flag = off_ptr[unsafe_offset=Int(e_total) + 2]

        var e_cur = Int32(block_idx.y)
        while e_cur <= e_total:
            if e_cur == e_total:
                if m_split == Int32(0) and lane == Int32(0):
                    var n_i = Int(n_out)
                    if mode_flag == Int32(0):
                        var s0 = Int(off_ptr[unsafe_offset=Int(e_total)])
                        var s1 = Int(off_ptr[unsafe_offset=Int(e_total) + 1])
                        for sl in range(s0, s1):
                            var pid = Int(sorted_pairs_ptr[unsafe_offset=sl])
                            comptime for w_iter in range(WARP_ITERS):
                                var row = n_tile * Int32(4) + warp_id + Int32(w_iter * NWARPS)
                                if row < n_out:
                                    out_ptr[unsafe_offset=pid * n_i + Int(row)] = Scalar[OT](0.0)
                    else:
                        var neg_end = Int(off_ptr[unsafe_offset=0])
                        for sl in range(0, neg_end):
                            comptime for w_iter in range(WARP_ITERS):
                                var row = n_tile * Int32(4) + warp_id + Int32(w_iter * NWARPS)
                                if row < n_out:
                                    out_ptr[unsafe_offset=sl * n_i + Int(row)] = Scalar[OT](0.0)
                        var hi_start = Int(off_ptr[unsafe_offset=Int(e_total)])
                        for sl in range(hi_start, Int(pairs)):
                            comptime for w_iter in range(WARP_ITERS):
                                var row = n_tile * Int32(4) + warp_id + Int32(w_iter * NWARPS)
                                if row < n_out:
                                    out_ptr[unsafe_offset=sl * n_i + Int(row)] = Scalar[OT](0.0)
            else:
                var start = off_ptr[unsafe_offset=Int(e_cur)]
                var end = off_ptr[unsafe_offset=Int(e_cur) + 1]
                var count = end - start
                if count > Int32(0):
                    var w_exp_ptr = w_ptr.unsafe_offset(Int(e_cur) * w_exp_stride)
                    var s_exp_ptr = s_ptr.unsafe_offset(Int(e_cur) * s_exp_stride)
                    var b_exp_ptr = b_ptr.unsafe_offset(Int(e_cur) * s_exp_stride)
                    var aln = ((Int(x_ptr) & 15) == 0) and ((Int(w_exp_ptr) & 7) == 0) and ((Int(k_words) & 1) == 0) and ((Int(k_in) & 15) == 0)
                    var m_off = m_split * Int32(8)
                    while m_off < count:
                        var p0 = Int32(-1)
                        var p1 = Int32(-1)
                        var p2 = Int32(-1)
                        var p3 = Int32(-1)
                        var p4 = Int32(-1)
                        var p5 = Int32(-1)
                        var p6 = Int32(-1)
                        var p7 = Int32(-1)
                        var xr0 = Int64(-1)
                        var xr1 = Int64(-1)
                        var xr2 = Int64(-1)
                        var xr3 = Int64(-1)
                        var xr4 = Int64(-1)
                        var xr5 = Int64(-1)
                        var xr6 = Int64(-1)
                        var xr7 = Int64(-1)
                        if m_off < count:
                            p0 = (start + m_off) if mode_flag == Int32(1) else sorted_pairs_ptr[unsafe_offset=Int(start + m_off)]
                            xr0 = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, p0, t_dim, m_lhs)
                        if m_off + Int32(1) < count:
                            p1 = (start + m_off + Int32(1)) if mode_flag == Int32(1) else sorted_pairs_ptr[unsafe_offset=Int(start + m_off + Int32(1))]
                            xr1 = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, p1, t_dim, m_lhs)
                        if m_off + Int32(2) < count:
                            p2 = (start + m_off + Int32(2)) if mode_flag == Int32(1) else sorted_pairs_ptr[unsafe_offset=Int(start + m_off + Int32(2))]
                            xr2 = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, p2, t_dim, m_lhs)
                        if m_off + Int32(3) < count:
                            p3 = (start + m_off + Int32(3)) if mode_flag == Int32(1) else sorted_pairs_ptr[unsafe_offset=Int(start + m_off + Int32(3))]
                            xr3 = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, p3, t_dim, m_lhs)
                        if m_off + Int32(4) < count:
                            p4 = (start + m_off + Int32(4)) if mode_flag == Int32(1) else sorted_pairs_ptr[unsafe_offset=Int(start + m_off + Int32(4))]
                            xr4 = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, p4, t_dim, m_lhs)
                        if m_off + Int32(5) < count:
                            p5 = (start + m_off + Int32(5)) if mode_flag == Int32(1) else sorted_pairs_ptr[unsafe_offset=Int(start + m_off + Int32(5))]
                            xr5 = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, p5, t_dim, m_lhs)
                        if m_off + Int32(6) < count:
                            p6 = (start + m_off + Int32(6)) if mode_flag == Int32(1) else sorted_pairs_ptr[unsafe_offset=Int(start + m_off + Int32(6))]
                            xr6 = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, p6, t_dim, m_lhs)
                        if m_off + Int32(7) < count:
                            p7 = (start + m_off + Int32(7)) if mode_flag == Int32(1) else sorted_pairs_ptr[unsafe_offset=Int(start + m_off + Int32(7))]
                            xr7 = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, p7, t_dim, m_lhs)

                        comptime if #{arch_is_apple_expr()}:
                            comptime for w_iter in range(WARP_ITERS):
                                var row = n_tile * Int32(4) + warp_id + Int32(w_iter * NWARPS)
                                if row < n_out:
                                    _dfm_moe_gemm_w4_warp[XT, ST, OT, GROUP_SIZE, HAS_BIAS, False](
                                        x_ptr, w_exp_ptr, s_exp_ptr, b_exp_ptr, out_ptr, row, lane, n_out, k_in, k_words, k_pairs, num_groups,
                                        p0, p1, p2, p3, p4, p5, p6, p7, xr0, xr1, xr2, xr3, xr4, xr5, xr6, xr7
                                    )
                        else:
                            if aln:
                                comptime for w_iter in range(WARP_ITERS):
                                    var row = n_tile * Int32(4) + warp_id + Int32(w_iter * NWARPS)
                                    if row < n_out:
                                        _dfm_moe_gemm_w4_warp[XT, ST, OT, GROUP_SIZE, HAS_BIAS, True](
                                            x_ptr, w_exp_ptr, s_exp_ptr, b_exp_ptr, out_ptr, row, lane, n_out, k_in, k_words, k_pairs, num_groups,
                                            p0, p1, p2, p3, p4, p5, p6, p7, xr0, xr1, xr2, xr3, xr4, xr5, xr6, xr7
                                        )
                            else:
                                comptime for w_iter in range(WARP_ITERS):
                                    var row = n_tile * Int32(4) + warp_id + Int32(w_iter * NWARPS)
                                    if row < n_out:
                                        _dfm_moe_gemm_w4_warp[XT, ST, OT, GROUP_SIZE, HAS_BIAS, False](
                                            x_ptr, w_exp_ptr, s_exp_ptr, b_exp_ptr, out_ptr, row, lane, n_out, k_in, k_words, k_pairs, num_groups,
                                            p0, p1, p2, p3, p4, p5, p6, p7, xr0, xr1, xr2, xr3, xr4, xr5, xr6, xr7
                                        )
                        m_off += m_splits * Int32(8)
            e_cur += Int32(grid_dim.y)
    """
    |> String.trim_trailing()
  end

  defp emit_gpu_moe_gemm_w8_helper do
    """
    @always_inline
    def _dfm_moe_gemm_w8_warp[
        XT: DType,
        ST: DType,
        OT: DType,
        GROUP_SIZE: Int,
        HAS_BIAS: Bool,
        ALIGNED: Bool,
    ](
        x_ptr: Pointer[Scalar[XT], MutAnyOrigin],
        w_ptr: Pointer[UInt32, MutAnyOrigin],
        s_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        b_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        out_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        row: Int32,
        lane: Int32,
        n_out: Int32,
        k_in: Int32,
        k_words: Int32,
        k_pairs: Int32,
        num_groups: Int32,
        p0: Int32, p1: Int32, p2: Int32, p3: Int32, p4: Int32, p5: Int32, p6: Int32, p7: Int32,
        xr0: Int64, xr1: Int64, xr2: Int64, xr3: Int64, xr4: Int64, xr5: Int64, xr6: Int64, xr7: Int64,
    ):
        comptime PG_SHIFT = Int32(2) if GROUP_SIZE == 32 else (Int32(3) if GROUP_SIZE == 64 else Int32(4))
        comptime X_ALN = 16
        comptime SH8 = SIMD[DType.uint32, 4](0, 8, 16, 24)
        comptime M8 = SIMD[DType.uint32, 4](0xFF)

        var a0 = Float32(0.0)
        var a1 = Float32(0.0)
        var a2 = Float32(0.0)
        var a3 = Float32(0.0)
        var a4 = Float32(0.0)
        var a5 = Float32(0.0)
        var a6 = Float32(0.0)
        var a7 = Float32(0.0)

        var k_i = Int(k_in)
        var p_idx = lane
        while p_idx < k_pairs:
            var w_off = p_idx << Int32(1)
            var k_off = Int(p_idx << Int32(3))
            var g_idx = p_idx >> PG_SHIFT
            var g_off = Int(row) * Int(num_groups) + Int(g_idx)
            var sc = Float32(s_ptr[unsafe_offset=g_off])
            var w_base = Int(row) * Int(k_words) + Int(w_off)
            var wda: UInt32
            var wdb: UInt32
            comptime if ALIGNED:
                var wd = w_ptr.unsafe_load[width=2, alignment=8](w_base)
                wda = wd[0]
                wdb = wd[1]
            else:
                wda = w_ptr[unsafe_offset=w_base]
                wdb = w_ptr[unsafe_offset=w_base + 1]
            var q0 = ((SIMD[DType.uint32, 4](wda) >> SH8) & M8).cast[DType.float32]()
            var q1 = ((SIMD[DType.uint32, 4](wdb) >> SH8) & M8).cast[DType.float32]()
            var wv: SIMD[DType.float32, 8]
            comptime if HAS_BIAS:
                var bi = Float32(b_ptr[unsafe_offset=g_off])
                wv = q0.join(q1) * sc + bi
            else:
                wv = (q0.join(q1) - Float32(128.0)) * sc

            if xr0 >= Int64(0):
                var bx = Int(xr0) * k_i + k_off
                comptime if ALIGNED:
                    a0 += (x_ptr.unsafe_load[width=8, alignment=X_ALN](bx).cast[DType.float32]() * wv).reduce_add()
                else:
                    a0 += (x_ptr.unsafe_load[width=8](bx).cast[DType.float32]() * wv).reduce_add()
            if xr1 >= Int64(0):
                var bx = Int(xr1) * k_i + k_off
                comptime if ALIGNED:
                    a1 += (x_ptr.unsafe_load[width=8, alignment=X_ALN](bx).cast[DType.float32]() * wv).reduce_add()
                else:
                    a1 += (x_ptr.unsafe_load[width=8](bx).cast[DType.float32]() * wv).reduce_add()
            if xr2 >= Int64(0):
                var bx = Int(xr2) * k_i + k_off
                comptime if ALIGNED:
                    a2 += (x_ptr.unsafe_load[width=8, alignment=X_ALN](bx).cast[DType.float32]() * wv).reduce_add()
                else:
                    a2 += (x_ptr.unsafe_load[width=8](bx).cast[DType.float32]() * wv).reduce_add()
            if xr3 >= Int64(0):
                var bx = Int(xr3) * k_i + k_off
                comptime if ALIGNED:
                    a3 += (x_ptr.unsafe_load[width=8, alignment=X_ALN](bx).cast[DType.float32]() * wv).reduce_add()
                else:
                    a3 += (x_ptr.unsafe_load[width=8](bx).cast[DType.float32]() * wv).reduce_add()
            if xr4 >= Int64(0):
                var bx = Int(xr4) * k_i + k_off
                comptime if ALIGNED:
                    a4 += (x_ptr.unsafe_load[width=8, alignment=X_ALN](bx).cast[DType.float32]() * wv).reduce_add()
                else:
                    a4 += (x_ptr.unsafe_load[width=8](bx).cast[DType.float32]() * wv).reduce_add()
            if xr5 >= Int64(0):
                var bx = Int(xr5) * k_i + k_off
                comptime if ALIGNED:
                    a5 += (x_ptr.unsafe_load[width=8, alignment=X_ALN](bx).cast[DType.float32]() * wv).reduce_add()
                else:
                    a5 += (x_ptr.unsafe_load[width=8](bx).cast[DType.float32]() * wv).reduce_add()
            if xr6 >= Int64(0):
                var bx = Int(xr6) * k_i + k_off
                comptime if ALIGNED:
                    a6 += (x_ptr.unsafe_load[width=8, alignment=X_ALN](bx).cast[DType.float32]() * wv).reduce_add()
                else:
                    a6 += (x_ptr.unsafe_load[width=8](bx).cast[DType.float32]() * wv).reduce_add()
            if xr7 >= Int64(0):
                var bx = Int(xr7) * k_i + k_off
                comptime if ALIGNED:
                    a7 += (x_ptr.unsafe_load[width=8, alignment=X_ALN](bx).cast[DType.float32]() * wv).reduce_add()
                else:
                    a7 += (x_ptr.unsafe_load[width=8](bx).cast[DType.float32]() * wv).reduce_add()
            p_idx += Int32(WARP_SIZE)

        var t0 = warp_sum(a0)
        var t1 = warp_sum(a1)
        var t2 = warp_sum(a2)
        var t3 = warp_sum(a3)
        var t4 = warp_sum(a4)
        var t5 = warp_sum(a5)
        var t6 = warp_sum(a6)
        var t7 = warp_sum(a7)
        if lane == 0:
            var n_i = Int(n_out)
            var r_i = Int(row)
            if p0 >= Int32(0):
                out_ptr[unsafe_offset=Int(p0) * n_i + r_i] = Scalar[OT](t0) if xr0 >= Int64(0) else Scalar[OT](0.0)
            if p1 >= Int32(0):
                out_ptr[unsafe_offset=Int(p1) * n_i + r_i] = Scalar[OT](t1) if xr1 >= Int64(0) else Scalar[OT](0.0)
            if p2 >= Int32(0):
                out_ptr[unsafe_offset=Int(p2) * n_i + r_i] = Scalar[OT](t2) if xr2 >= Int64(0) else Scalar[OT](0.0)
            if p3 >= Int32(0):
                out_ptr[unsafe_offset=Int(p3) * n_i + r_i] = Scalar[OT](t3) if xr3 >= Int64(0) else Scalar[OT](0.0)
            if p4 >= Int32(0):
                out_ptr[unsafe_offset=Int(p4) * n_i + r_i] = Scalar[OT](t4) if xr4 >= Int64(0) else Scalar[OT](0.0)
            if p5 >= Int32(0):
                out_ptr[unsafe_offset=Int(p5) * n_i + r_i] = Scalar[OT](t5) if xr5 >= Int64(0) else Scalar[OT](0.0)
            if p6 >= Int32(0):
                out_ptr[unsafe_offset=Int(p6) * n_i + r_i] = Scalar[OT](t6) if xr6 >= Int64(0) else Scalar[OT](0.0)
            if p7 >= Int32(0):
                out_ptr[unsafe_offset=Int(p7) * n_i + r_i] = Scalar[OT](t7) if xr7 >= Int64(0) else Scalar[OT](0.0)

    def _dfm_gpu_moe_gemm_w8[
        XT: DType,
        ST: DType,
        OT: DType,
        LIT: DType,
        GROUP_SIZE: Int,
        HAS_BIAS: Bool,
        HAS_LHS_IDX: Bool,
        X_DIV_ONE: Bool,
    ](
        x_ptr: Pointer[Scalar[XT], MutAnyOrigin],
        w_ptr: Pointer[UInt32, MutAnyOrigin],
        s_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        b_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        lhs_idx_ptr: Pointer[Scalar[LIT], MutAnyOrigin],
        off_ptr: Pointer[Int32, MutAnyOrigin],
        sorted_pairs_ptr: Pointer[Int32, MutAnyOrigin],
        out_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        pairs: Int32,
        e_total: Int32,
        n_out: Int32,
        k_in: Int32,
        m_lhs: Int64,
        t_dim: Int32,
        m_splits: Int32,
    ):
        comptime BLOCK = 128
        comptime NWARPS = BLOCK // WARP_SIZE
        comptime WARP_ITERS = 4 // NWARPS
        comptime G_SHIFT = Int32(5) if GROUP_SIZE == 32 else (Int32(6) if GROUP_SIZE == 64 else Int32(7))

        var tid = Int32(thread_idx.x)
        var lane = tid % Int32(WARP_SIZE)
        var warp_id = tid // Int32(WARP_SIZE)
        var n_tile = Int32(block_idx.x) // m_splits
        var m_split = Int32(block_idx.x) - n_tile * m_splits
        var k_words = k_in >> Int32(2)
        var k_pairs = k_words >> Int32(1)
        var num_groups = k_in >> G_SHIFT
        var w_exp_stride = Int(n_out) * Int(k_words)
        var s_exp_stride = Int(n_out) * Int(num_groups)
        var mode_flag = off_ptr[unsafe_offset=Int(e_total) + 2]

        var e_cur = Int32(block_idx.y)
        while e_cur <= e_total:
            if e_cur == e_total:
                if m_split == Int32(0) and lane == Int32(0):
                    var n_i = Int(n_out)
                    if mode_flag == Int32(0):
                        var s0 = Int(off_ptr[unsafe_offset=Int(e_total)])
                        var s1 = Int(off_ptr[unsafe_offset=Int(e_total) + 1])
                        for sl in range(s0, s1):
                            var pid = Int(sorted_pairs_ptr[unsafe_offset=sl])
                            comptime for w_iter in range(WARP_ITERS):
                                var row = n_tile * Int32(4) + warp_id + Int32(w_iter * NWARPS)
                                if row < n_out:
                                    out_ptr[unsafe_offset=pid * n_i + Int(row)] = Scalar[OT](0.0)
                    else:
                        var neg_end = Int(off_ptr[unsafe_offset=0])
                        for sl in range(0, neg_end):
                            comptime for w_iter in range(WARP_ITERS):
                                var row = n_tile * Int32(4) + warp_id + Int32(w_iter * NWARPS)
                                if row < n_out:
                                    out_ptr[unsafe_offset=sl * n_i + Int(row)] = Scalar[OT](0.0)
                        var hi_start = Int(off_ptr[unsafe_offset=Int(e_total)])
                        for sl in range(hi_start, Int(pairs)):
                            comptime for w_iter in range(WARP_ITERS):
                                var row = n_tile * Int32(4) + warp_id + Int32(w_iter * NWARPS)
                                if row < n_out:
                                    out_ptr[unsafe_offset=sl * n_i + Int(row)] = Scalar[OT](0.0)
            else:
                var start = off_ptr[unsafe_offset=Int(e_cur)]
                var end = off_ptr[unsafe_offset=Int(e_cur) + 1]
                var count = end - start
                if count > Int32(0):
                    var w_exp_ptr = w_ptr.unsafe_offset(Int(e_cur) * w_exp_stride)
                    var s_exp_ptr = s_ptr.unsafe_offset(Int(e_cur) * s_exp_stride)
                    var b_exp_ptr = b_ptr.unsafe_offset(Int(e_cur) * s_exp_stride)
                    var aln = ((Int(x_ptr) & 15) == 0) and ((Int(w_exp_ptr) & 7) == 0) and ((Int(k_words) & 1) == 0) and ((Int(k_in) & 7) == 0)
                    var m_off = m_split * Int32(8)
                    while m_off < count:
                        var p0 = Int32(-1)
                        var p1 = Int32(-1)
                        var p2 = Int32(-1)
                        var p3 = Int32(-1)
                        var p4 = Int32(-1)
                        var p5 = Int32(-1)
                        var p6 = Int32(-1)
                        var p7 = Int32(-1)
                        var xr0 = Int64(-1)
                        var xr1 = Int64(-1)
                        var xr2 = Int64(-1)
                        var xr3 = Int64(-1)
                        var xr4 = Int64(-1)
                        var xr5 = Int64(-1)
                        var xr6 = Int64(-1)
                        var xr7 = Int64(-1)
                        if m_off < count:
                            p0 = (start + m_off) if mode_flag == Int32(1) else sorted_pairs_ptr[unsafe_offset=Int(start + m_off)]
                            xr0 = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, p0, t_dim, m_lhs)
                        if m_off + Int32(1) < count:
                            p1 = (start + m_off + Int32(1)) if mode_flag == Int32(1) else sorted_pairs_ptr[unsafe_offset=Int(start + m_off + Int32(1))]
                            xr1 = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, p1, t_dim, m_lhs)
                        if m_off + Int32(2) < count:
                            p2 = (start + m_off + Int32(2)) if mode_flag == Int32(1) else sorted_pairs_ptr[unsafe_offset=Int(start + m_off + Int32(2))]
                            xr2 = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, p2, t_dim, m_lhs)
                        if m_off + Int32(3) < count:
                            p3 = (start + m_off + Int32(3)) if mode_flag == Int32(1) else sorted_pairs_ptr[unsafe_offset=Int(start + m_off + Int32(3))]
                            xr3 = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, p3, t_dim, m_lhs)
                        if m_off + Int32(4) < count:
                            p4 = (start + m_off + Int32(4)) if mode_flag == Int32(1) else sorted_pairs_ptr[unsafe_offset=Int(start + m_off + Int32(4))]
                            xr4 = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, p4, t_dim, m_lhs)
                        if m_off + Int32(5) < count:
                            p5 = (start + m_off + Int32(5)) if mode_flag == Int32(1) else sorted_pairs_ptr[unsafe_offset=Int(start + m_off + Int32(5))]
                            xr5 = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, p5, t_dim, m_lhs)
                        if m_off + Int32(6) < count:
                            p6 = (start + m_off + Int32(6)) if mode_flag == Int32(1) else sorted_pairs_ptr[unsafe_offset=Int(start + m_off + Int32(6))]
                            xr6 = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, p6, t_dim, m_lhs)
                        if m_off + Int32(7) < count:
                            p7 = (start + m_off + Int32(7)) if mode_flag == Int32(1) else sorted_pairs_ptr[unsafe_offset=Int(start + m_off + Int32(7))]
                            xr7 = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, p7, t_dim, m_lhs)

                        comptime if #{arch_is_apple_expr()}:
                            comptime for w_iter in range(WARP_ITERS):
                                var row = n_tile * Int32(4) + warp_id + Int32(w_iter * NWARPS)
                                if row < n_out:
                                    _dfm_moe_gemm_w8_warp[XT, ST, OT, GROUP_SIZE, HAS_BIAS, False](
                                        x_ptr, w_exp_ptr, s_exp_ptr, b_exp_ptr, out_ptr, row, lane, n_out, k_in, k_words, k_pairs, num_groups,
                                        p0, p1, p2, p3, p4, p5, p6, p7, xr0, xr1, xr2, xr3, xr4, xr5, xr6, xr7
                                    )
                        else:
                            if aln:
                                comptime for w_iter in range(WARP_ITERS):
                                    var row = n_tile * Int32(4) + warp_id + Int32(w_iter * NWARPS)
                                    if row < n_out:
                                        _dfm_moe_gemm_w8_warp[XT, ST, OT, GROUP_SIZE, HAS_BIAS, True](
                                            x_ptr, w_exp_ptr, s_exp_ptr, b_exp_ptr, out_ptr, row, lane, n_out, k_in, k_words, k_pairs, num_groups,
                                            p0, p1, p2, p3, p4, p5, p6, p7, xr0, xr1, xr2, xr3, xr4, xr5, xr6, xr7
                                        )
                            else:
                                comptime for w_iter in range(WARP_ITERS):
                                    var row = n_tile * Int32(4) + warp_id + Int32(w_iter * NWARPS)
                                    if row < n_out:
                                        _dfm_moe_gemm_w8_warp[XT, ST, OT, GROUP_SIZE, HAS_BIAS, False](
                                            x_ptr, w_exp_ptr, s_exp_ptr, b_exp_ptr, out_ptr, row, lane, n_out, k_in, k_words, k_pairs, num_groups,
                                            p0, p1, p2, p3, p4, p5, p6, p7, xr0, xr1, xr2, xr3, xr4, xr5, xr6, xr7
                                        )
                        m_off += m_splits * Int32(8)
            e_cur += Int32(grid_dim.y)
    """
    |> String.trim_trailing()
  end

  defp emit_gpu_moe_m5_store_helper do
    """
    @always_inline
    def _dfm_moe_m5_store_sub[DT: DType, N_ALIGNED: Bool](
        out_ptr: Pointer[Scalar[DT], MutAnyOrigin],
        n_i: Int,
        cb: Int,
        p0: Int,
        p1: Int,
        c_base: Int,
        frag: SIMD[DType.float32, 8],
    ):
        var col = c_base + cb
        if p0 >= 0:
            var off = p0 * n_i + col
            var v = frag.slice[4, offset=0]()
            comptime if N_ALIGNED:
                out_ptr.unsafe_store[width=4](off, v.cast[DT]())
            else:
                if (off & 3) == 0 and col + 3 < n_i:
                    out_ptr.unsafe_store[width=4](off, v.cast[DT]())
                else:
                    for j in range(4):
                        if col + j < n_i:
                            out_ptr[unsafe_offset=off + j] = Scalar[DT](v[j])
        if p1 >= 0:
            var off = p1 * n_i + col
            var v = frag.slice[4, offset=4]()
            comptime if N_ALIGNED:
                out_ptr.unsafe_store[width=4](off, v.cast[DT]())
            else:
                if (off & 3) == 0 and col + 3 < n_i:
                    out_ptr.unsafe_store[width=4](off, v.cast[DT]())
                else:
                    for j in range(4):
                        if col + j < n_i:
                            out_ptr[unsafe_offset=off + j] = Scalar[DT](v[j])

    @no_inline
    def _dfm_moe_m5_f16_overflow_fallback[
        DT: DType,
        ST: DType,
        LIT: DType,
        GROUP_SIZE: Int,
        HAS_BIAS: Bool,
        HAS_LHS_IDX: Bool,
        X_DIV_ONE: Bool,
        N_ALIGNED: Bool,
    ](
        x_ptr: Pointer[Scalar[DT], MutAnyOrigin],
        w_ptr: Pointer[UInt32, MutAnyOrigin],
        s_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        b_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        lhs_idx_ptr: Pointer[Scalar[LIT], MutAnyOrigin],
        sorted_pairs_ptr: Pointer[Int32, MutAnyOrigin],
        out_ptr: Pointer[Scalar[DT], MutAnyOrigin],
        e_cur: Int,
        start: Int,
        count: Int,
        n_blk: Int,
        n_i: Int,
        k_i: Int,
        m_lhs: Int64,
        t_dim: Int32,
    ):
        comptime WORDS_PER_GROUP = GROUP_SIZE // 8
        var tid = Int(thread_idx.x)
        var col = n_blk + (tid & 63)
        if not N_ALIGNED and col >= n_i:
            return
        var k_words = k_i >> 3
        var num_groups = k_i // GROUP_SIZE
        var w_row = e_cur * n_i + col
        var r = tid >> 6
        while r < count:
            var pid = Int(sorted_pairs_ptr[unsafe_offset=start + r])
            var xr = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, Int32(pid), t_dim, m_lhs)
            var x_row_off = Int(xr) * k_i
            var acc = Float32(0.0)
            for gg in range(num_groups):
                var go = w_row * num_groups + gg
                var sg = Float32(s_ptr[unsafe_offset=go])
                var bg = Float32(b_ptr[unsafe_offset=go]) if HAS_BIAS else (Float32(-8.0) * sg)
                var w_base = w_row * k_words + gg * WORDS_PER_GROUP
                var x_gbase = x_row_off + gg * GROUP_SIZE
                for wi in range(WORDS_PER_GROUP):
                    var word = w_ptr[unsafe_offset=w_base + wi]
                    comptime for ni in range(8):
                        var qv = Float32((word >> UInt32(ni * 4)) & UInt32(0xF))
                        var wv = qv * sg + bg
                        var xv = Float32(x_ptr[unsafe_offset=x_gbase + wi * 8 + ni])
                        acc += xv * wv
            out_ptr[unsafe_offset=pid * n_i + col] = Scalar[DT](acc)
            r += 2
    """
    |> String.trim_trailing()
  end

  defp emit_gpu_moe_gemm_w4_apple_m5_helper do
    """
    def _dfm_gpu_moe_gemm_w4_apple_m5[
        DT: DType,
        ST: DType,
        LIT: DType,
        GROUP_SIZE: Int,
        HAS_BIAS: Bool,
        HAS_LHS_IDX: Bool,
        X_DIV_ONE: Bool,
        N_ALIGNED: Bool,
    ](
        x_ptr: Pointer[Scalar[DT], MutAnyOrigin],
        w_ptr: Pointer[UInt32, MutAnyOrigin],
        s_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        b_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        lhs_idx_ptr: Pointer[Scalar[LIT], MutAnyOrigin],
        tile_sched_ptr: Pointer[Int32, MutAnyOrigin],
        sorted_pairs_ptr: Pointer[Int32, MutAnyOrigin],
        out_ptr: Pointer[Scalar[DT], MutAnyOrigin],
        n_out: Int32,
        k_in: Int32,
        m_lhs: Int64,
        t_dim: Int32,
    ):
        comptime SH0 = SIMD[DType.uint32, 4](0, 4, 8, 12)
        comptime SH1 = SIMD[DType.uint32, 4](16, 20, 24, 28)
        comptime M4 = SIMD[DType.uint32, 4](0xF)
        comptime BK = 32 if GROUP_SIZE == 32 else 64
        comptime STRIDE = BK + 8
        comptime SUB_GROUPS = 2 if GROUP_SIZE == 128 else 1
        comptime STEPS_PER_SUB = 2 if GROUP_SIZE == 32 else 4
        comptime WORDS_PER_GROUP = GROUP_SIZE // 8
        comptime HALF_BK = BK // 2
        comptime HALF_WORDS = BK // 16

        var n_blk = Int(block_idx.x) * 64
        var n_i = Int(n_out)
        comptime if not N_ALIGNED:
            if n_blk >= n_i:
                return

        var t_id = Int(block_idx.y)
        var num_tiles = Int(tile_sched_ptr[unsafe_offset=0])
        if t_id >= num_tiles:
            return

        var t_base = t_id * 3 + 1
        var e_cur = Int(tile_sched_ptr[unsafe_offset=t_base])
        var start = Int(tile_sched_ptr[unsafe_offset=t_base + 1])
        var count = Int(tile_sched_ptr[unsafe_offset=t_base + 2])
        var tid = Int(thread_idx.x)

        if e_cur < 0:
            if tid < 64:
                var col = n_blk + tid
                comptime if N_ALIGNED:
                    for r in range(count):
                        var pid = Int(sorted_pairs_ptr[unsafe_offset=start + r])
                        out_ptr[unsafe_offset=pid * n_i + col] = Scalar[DT](0.0)
                else:
                    if col < n_i:
                        for r in range(count):
                            var pid = Int(sorted_pairs_ptr[unsafe_offset=start + r])
                            out_ptr[unsafe_offset=pid * n_i + col] = Scalar[DT](0.0)
            return

        var b_smem = stack_allocation[
            64 * STRIDE, DT, address_space=AddressSpace.shared
        ]()
        var ovf_flag = stack_allocation[1, Int32, address_space=AddressSpace.shared]()
        comptime if DT == DType.float16:
            if tid == 0:
                ovf_flag[unsafe_offset=0] = Int32(0)
            barrier()

        var wid = tid >> 5
        var lid = Int(lane_id())
        var rb = ((lid & 7) >> 1) + ((lid & 16) >> 2)
        var cb = ((lid & 1) << 2) + (lid & 8)

        var k_i = Int(k_in)
        var k_words = k_i >> 3
        var num_groups = k_i // GROUP_SIZE

        var m_base = wid * 16
        var mr0 = m_base + rb
        var mr1 = mr0 + 8
        var xb0 = -1
        var xb1 = -1
        if mr0 < count:
            var p0_init = Int32(sorted_pairs_ptr[unsafe_offset=start + mr0])
            var xr0 = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, p0_init, t_dim, m_lhs)
            xb0 = Int(xr0) * k_i + cb
        if mr1 < count:
            var p1_init = Int32(sorted_pairs_ptr[unsafe_offset=start + mr1])
            var xr1 = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, p1_init, t_dim, m_lhs)
            xb1 = Int(xr1) * k_i + cb

        var warp_full = m_base + 16 <= count
        var warp_active = m_base < count

        var dn_loc = tid >> 1
        var dwp = tid & 1
        var dn_glob = n_blk + dn_loc
        var dn_row = e_cur * n_i + dn_glob
        var dsm_base = dn_loc * STRIDE + dwp * HALF_BK
        var d_word_off = dwp * HALF_WORDS

        var sn0 = rb * STRIDE + cb
        var sn1 = (rb + 8) * STRIDE + cb
        var sn2 = (rb + 16) * STRIDE + cb
        var sn3 = (rb + 24) * STRIDE + cb
        var sn4 = (rb + 32) * STRIDE + cb
        var sn5 = (rb + 40) * STRIDE + cb
        var sn6 = (rb + 48) * STRIDE + cb
        var sn7 = (rb + 56) * STRIDE + cb

        var c0 = SIMD[DType.float32, 8](0.0)
        var c1 = SIMD[DType.float32, 8](0.0)
        var c2 = SIMD[DType.float32, 8](0.0)
        var c3 = SIMD[DType.float32, 8](0.0)
        var local_ovf = False

        var g = 0
        while g < num_groups:
            var s = Float32(0.0)
            var b = Float32(0.0)
            comptime if N_ALIGNED:
                var go = dn_row * num_groups + g
                s = Float32(s_ptr[unsafe_offset=go])
                comptime if HAS_BIAS:
                    b = Float32(b_ptr[unsafe_offset=go])
                else:
                    b = Float32(-8.0) * s
            else:
                if dn_glob < n_i:
                    var go = dn_row * num_groups + g
                    s = Float32(s_ptr[unsafe_offset=go])
                    comptime if HAS_BIAS:
                        b = Float32(b_ptr[unsafe_offset=go])
                    else:
                        b = Float32(-8.0) * s
            comptime if DT == DType.float16:
                if abs(b) > Float32(65504.0) or abs(Float32(15.0) * s + b) > Float32(65504.0):
                    local_ovf = True

            comptime for sb in range(SUB_GROUPS):
                var wg = g * WORDS_PER_GROUP + sb * 8
                comptime if GROUP_SIZE == 32:
                    comptime if N_ALIGNED:
                        var w2 = w_ptr.unsafe_load[width=2](dn_row * k_words + wg + d_word_off)
                        comptime for wi in range(2):
                            var d0 = (((SIMD[DType.uint32, 4](w2[wi]) >> SH0) & M4).cast[DType.float32]() * s + b).cast[DT]()
                            var d1 = (((SIMD[DType.uint32, 4](w2[wi]) >> SH1) & M4).cast[DType.float32]() * s + b).cast[DT]()
                            b_smem.unsafe_store[width=4](dsm_base + wi * 8 + 0, d0)
                            b_smem.unsafe_store[width=4](dsm_base + wi * 8 + 4, d1)
                    else:
                        if dn_glob < n_i:
                            var w2 = w_ptr.unsafe_load[width=2](dn_row * k_words + wg + d_word_off)
                            comptime for wi in range(2):
                                var d0 = (((SIMD[DType.uint32, 4](w2[wi]) >> SH0) & M4).cast[DType.float32]() * s + b).cast[DT]()
                                var d1 = (((SIMD[DType.uint32, 4](w2[wi]) >> SH1) & M4).cast[DType.float32]() * s + b).cast[DT]()
                                b_smem.unsafe_store[width=4](dsm_base + wi * 8 + 0, d0)
                                b_smem.unsafe_store[width=4](dsm_base + wi * 8 + 4, d1)
                        else:
                            comptime for wi in range(2):
                                b_smem.unsafe_store[width=4](dsm_base + wi * 8 + 0, SIMD[DT, 4](0.0))
                                b_smem.unsafe_store[width=4](dsm_base + wi * 8 + 4, SIMD[DT, 4](0.0))
                else:
                    comptime if N_ALIGNED:
                        var w4 = w_ptr.unsafe_load[width=4](dn_row * k_words + wg + d_word_off)
                        comptime for wi in range(4):
                            var d0 = (((SIMD[DType.uint32, 4](w4[wi]) >> SH0) & M4).cast[DType.float32]() * s + b).cast[DT]()
                            var d1 = (((SIMD[DType.uint32, 4](w4[wi]) >> SH1) & M4).cast[DType.float32]() * s + b).cast[DT]()
                            b_smem.unsafe_store[width=4](dsm_base + wi * 8 + 0, d0)
                            b_smem.unsafe_store[width=4](dsm_base + wi * 8 + 4, d1)
                    else:
                        if dn_glob < n_i:
                            var w4 = w_ptr.unsafe_load[width=4](dn_row * k_words + wg + d_word_off)
                            comptime for wi in range(4):
                                var d0 = (((SIMD[DType.uint32, 4](w4[wi]) >> SH0) & M4).cast[DType.float32]() * s + b).cast[DT]()
                                var d1 = (((SIMD[DType.uint32, 4](w4[wi]) >> SH1) & M4).cast[DType.float32]() * s + b).cast[DT]()
                                b_smem.unsafe_store[width=4](dsm_base + wi * 8 + 0, d0)
                                b_smem.unsafe_store[width=4](dsm_base + wi * 8 + 4, d1)
                        else:
                            comptime for wi in range(4):
                                b_smem.unsafe_store[width=4](dsm_base + wi * 8 + 0, SIMD[DT, 4](0.0))
                                b_smem.unsafe_store[width=4](dsm_base + wi * 8 + 4, SIMD[DT, 4](0.0))
                barrier()

                var k_sub = g * GROUP_SIZE + sb * 64
                if warp_full:
                    comptime for ks in range(STEPS_PER_SUB):
                        var k = k_sub + ks * 16
                        var ko = ks * 16
                        var af = x_ptr.unsafe_load[width=4](xb0 + k).join(
                                 x_ptr.unsafe_load[width=4](xb1 + k))
                        var bf0 = b_smem.unsafe_load[width=4](sn0 + ko).join(
                                  b_smem.unsafe_load[width=4](sn1 + ko))
                        var bf1 = b_smem.unsafe_load[width=4](sn2 + ko).join(
                                  b_smem.unsafe_load[width=4](sn3 + ko))
                        _mma_apple_transposable(c0, af, bf0, c0, False, True)
                        _mma_apple_transposable(c1, af, bf1, c1, False, True)
                        var bf2 = b_smem.unsafe_load[width=4](sn4 + ko).join(
                                  b_smem.unsafe_load[width=4](sn5 + ko))
                        var bf3 = b_smem.unsafe_load[width=4](sn6 + ko).join(
                                  b_smem.unsafe_load[width=4](sn7 + ko))
                        _mma_apple_transposable(c2, af, bf2, c2, False, True)
                        _mma_apple_transposable(c3, af, bf3, c3, False, True)
                elif warp_active:
                    comptime for ks in range(STEPS_PER_SUB):
                        var k = k_sub + ks * 16
                        var ko = ks * 16
                        var al0 = x_ptr.unsafe_load[width=4](xb0 + k) if xb0 >= 0 else SIMD[DT, 4](0.0)
                        var al1 = x_ptr.unsafe_load[width=4](xb1 + k) if xb1 >= 0 else SIMD[DT, 4](0.0)
                        var af = al0.join(al1)
                        var bf0 = b_smem.unsafe_load[width=4](sn0 + ko).join(
                                  b_smem.unsafe_load[width=4](sn1 + ko))
                        var bf1 = b_smem.unsafe_load[width=4](sn2 + ko).join(
                                  b_smem.unsafe_load[width=4](sn3 + ko))
                        _mma_apple_transposable(c0, af, bf0, c0, False, True)
                        _mma_apple_transposable(c1, af, bf1, c1, False, True)
                        var bf2 = b_smem.unsafe_load[width=4](sn4 + ko).join(
                                  b_smem.unsafe_load[width=4](sn5 + ko))
                        var bf3 = b_smem.unsafe_load[width=4](sn6 + ko).join(
                                  b_smem.unsafe_load[width=4](sn7 + ko))
                        _mma_apple_transposable(c2, af, bf2, c2, False, True)
                        _mma_apple_transposable(c3, af, bf3, c3, False, True)
                barrier()
            g += 1

        comptime if DT == DType.float16:
            if local_ovf:
                _ = Atomic.fetch_add(ovf_flag, Int32(1))
            barrier()
            if ovf_flag[unsafe_offset=0] != Int32(0):
                _dfm_moe_m5_f16_overflow_fallback[DT, ST, LIT, GROUP_SIZE, HAS_BIAS, HAS_LHS_IDX, X_DIV_ONE, N_ALIGNED](
                    x_ptr, w_ptr, s_ptr, b_ptr, lhs_idx_ptr, sorted_pairs_ptr, out_ptr,
                    e_cur, start, count, n_blk, n_i, k_i, m_lhs, t_dim
                )
                return

        if warp_active:
            var st_s = Int(tile_sched_ptr[unsafe_offset=t_id * 3 + 2])
            var st_c = Int(tile_sched_ptr[unsafe_offset=t_id * 3 + 3])
            var p0 = Int(sorted_pairs_ptr[unsafe_offset=st_s + mr0]) if mr0 < st_c else -1
            var p1 = Int(sorted_pairs_ptr[unsafe_offset=st_s + mr1]) if mr1 < st_c else -1
            _dfm_moe_m5_store_sub[DT, N_ALIGNED](out_ptr, n_i, cb, p0, p1, n_blk, c0)
            _dfm_moe_m5_store_sub[DT, N_ALIGNED](out_ptr, n_i, cb, p0, p1, n_blk + 16, c1)
            _dfm_moe_m5_store_sub[DT, N_ALIGNED](out_ptr, n_i, cb, p0, p1, n_blk + 32, c2)
            _dfm_moe_m5_store_sub[DT, N_ALIGNED](out_ptr, n_i, cb, p0, p1, n_blk + 48, c3)
    """
    |> String.trim_trailing()
  end

  defp emit_gpu_moe_gemm_w4_apple_m5_bm32_helper do
    """
    def _dfm_gpu_moe_gemm_w4_apple_m5_bm32[
        DT: DType,
        ST: DType,
        LIT: DType,
        GROUP_SIZE: Int,
        HAS_BIAS: Bool,
        HAS_LHS_IDX: Bool,
        X_DIV_ONE: Bool,
        N_ALIGNED: Bool,
    ](
        x_ptr: Pointer[Scalar[DT], MutAnyOrigin],
        w_ptr: Pointer[UInt32, MutAnyOrigin],
        s_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        b_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        lhs_idx_ptr: Pointer[Scalar[LIT], MutAnyOrigin],
        tile_sched_ptr: Pointer[Int32, MutAnyOrigin],
        sorted_pairs_ptr: Pointer[Int32, MutAnyOrigin],
        out_ptr: Pointer[Scalar[DT], MutAnyOrigin],
        n_out: Int32,
        k_in: Int32,
        m_lhs: Int64,
        t_dim: Int32,
    ):
        comptime SH0 = SIMD[DType.uint32, 4](0, 4, 8, 12)
        comptime SH1 = SIMD[DType.uint32, 4](16, 20, 24, 28)
        comptime M4 = SIMD[DType.uint32, 4](0xF)
        comptime BK = 32 if GROUP_SIZE == 32 else 64
        comptime STRIDE = BK + 8
        comptime SUB_GROUPS = 2 if GROUP_SIZE == 128 else 1
        comptime STEPS_PER_SUB = 2 if GROUP_SIZE == 32 else 4
        comptime WORDS_PER_GROUP = GROUP_SIZE // 8
        comptime HALF_BK = BK // 2
        comptime HALF_WORDS = BK // 16

        var n_blk = Int(block_idx.x) * 64
        var n_i = Int(n_out)
        comptime if not N_ALIGNED:
            if n_blk >= n_i:
                return

        var t_id = Int(block_idx.y)
        var num_tiles = Int(tile_sched_ptr[unsafe_offset=0])
        if t_id >= num_tiles:
            return

        var t_base = t_id * 3 + 1
        var e_cur = Int(tile_sched_ptr[unsafe_offset=t_base])
        var start = Int(tile_sched_ptr[unsafe_offset=t_base + 1])
        var count = Int(tile_sched_ptr[unsafe_offset=t_base + 2])
        var tid = Int(thread_idx.x)

        if e_cur < 0:
            if tid < 64:
                var col = n_blk + tid
                comptime if N_ALIGNED:
                    for r in range(count):
                        var pid = Int(sorted_pairs_ptr[unsafe_offset=start + r])
                        out_ptr[unsafe_offset=pid * n_i + col] = Scalar[DT](0.0)
                else:
                    if col < n_i:
                        for r in range(count):
                            var pid = Int(sorted_pairs_ptr[unsafe_offset=start + r])
                            out_ptr[unsafe_offset=pid * n_i + col] = Scalar[DT](0.0)
            return

        var b_smem = stack_allocation[
            64 * STRIDE, DT, address_space=AddressSpace.shared
        ]()
        var ovf_flag = stack_allocation[1, Int32, address_space=AddressSpace.shared]()
        comptime if DT == DType.float16:
            if tid == 0:
                ovf_flag[unsafe_offset=0] = Int32(0)
            barrier()

        var wid = tid >> 5
        var wm = wid >> 1
        var wn = wid & 1
        var lid = Int(lane_id())
        var rb = ((lid & 7) >> 1) + ((lid & 16) >> 2)
        var cb = ((lid & 1) << 2) + (lid & 8)

        var k_i = Int(k_in)
        var k_words = k_i >> 3
        var num_groups = k_i // GROUP_SIZE

        var m_base = wm * 16
        var n_sub = wn * 32
        var mr0 = m_base + rb
        var mr1 = mr0 + 8
        var xb0 = -1
        var xb1 = -1
        if mr0 < count:
            var p0_init = Int32(sorted_pairs_ptr[unsafe_offset=start + mr0])
            var xr0 = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, p0_init, t_dim, m_lhs)
            xb0 = Int(xr0) * k_i + cb
        if mr1 < count:
            var p1_init = Int32(sorted_pairs_ptr[unsafe_offset=start + mr1])
            var xr1 = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, p1_init, t_dim, m_lhs)
            xb1 = Int(xr1) * k_i + cb

        var warp_full = m_base + 16 <= count
        var warp_active = m_base < count

        var dn_loc = tid >> 1
        var dwp = tid & 1
        var dn_glob = n_blk + dn_loc
        var dn_row = e_cur * n_i + dn_glob
        var dsm_base = dn_loc * STRIDE + dwp * HALF_BK
        var d_word_off = dwp * HALF_WORDS

        var sn0 = (n_sub + rb) * STRIDE + cb
        var sn1 = (n_sub + rb + 8) * STRIDE + cb
        var sn2 = (n_sub + rb + 16) * STRIDE + cb
        var sn3 = (n_sub + rb + 24) * STRIDE + cb

        var c0 = SIMD[DType.float32, 8](0.0)
        var c1 = SIMD[DType.float32, 8](0.0)
        var local_ovf = False

        var g = 0
        while g < num_groups:
            var s = Float32(0.0)
            var b = Float32(0.0)
            comptime if N_ALIGNED:
                var go = dn_row * num_groups + g
                s = Float32(s_ptr[unsafe_offset=go])
                comptime if HAS_BIAS:
                    b = Float32(b_ptr[unsafe_offset=go])
                else:
                    b = Float32(-8.0) * s
            else:
                if dn_glob < n_i:
                    var go = dn_row * num_groups + g
                    s = Float32(s_ptr[unsafe_offset=go])
                    comptime if HAS_BIAS:
                        b = Float32(b_ptr[unsafe_offset=go])
                    else:
                        b = Float32(-8.0) * s
            comptime if DT == DType.float16:
                if abs(b) > Float32(65504.0) or abs(Float32(15.0) * s + b) > Float32(65504.0):
                    local_ovf = True

            comptime for sb in range(SUB_GROUPS):
                var wg = g * WORDS_PER_GROUP + sb * 8
                comptime if GROUP_SIZE == 32:
                    comptime if N_ALIGNED:
                        var w2 = w_ptr.unsafe_load[width=2](dn_row * k_words + wg + d_word_off)
                        comptime for wi in range(2):
                            var d0 = (((SIMD[DType.uint32, 4](w2[wi]) >> SH0) & M4).cast[DType.float32]() * s + b).cast[DT]()
                            var d1 = (((SIMD[DType.uint32, 4](w2[wi]) >> SH1) & M4).cast[DType.float32]() * s + b).cast[DT]()
                            b_smem.unsafe_store[width=4](dsm_base + wi * 8 + 0, d0)
                            b_smem.unsafe_store[width=4](dsm_base + wi * 8 + 4, d1)
                    else:
                        if dn_glob < n_i:
                            var w2 = w_ptr.unsafe_load[width=2](dn_row * k_words + wg + d_word_off)
                            comptime for wi in range(2):
                                var d0 = (((SIMD[DType.uint32, 4](w2[wi]) >> SH0) & M4).cast[DType.float32]() * s + b).cast[DT]()
                                var d1 = (((SIMD[DType.uint32, 4](w2[wi]) >> SH1) & M4).cast[DType.float32]() * s + b).cast[DT]()
                                b_smem.unsafe_store[width=4](dsm_base + wi * 8 + 0, d0)
                                b_smem.unsafe_store[width=4](dsm_base + wi * 8 + 4, d1)
                        else:
                            comptime for wi in range(2):
                                b_smem.unsafe_store[width=4](dsm_base + wi * 8 + 0, SIMD[DT, 4](0.0))
                                b_smem.unsafe_store[width=4](dsm_base + wi * 8 + 4, SIMD[DT, 4](0.0))
                else:
                    comptime if N_ALIGNED:
                        var w4 = w_ptr.unsafe_load[width=4](dn_row * k_words + wg + d_word_off)
                        comptime for wi in range(4):
                            var d0 = (((SIMD[DType.uint32, 4](w4[wi]) >> SH0) & M4).cast[DType.float32]() * s + b).cast[DT]()
                            var d1 = (((SIMD[DType.uint32, 4](w4[wi]) >> SH1) & M4).cast[DType.float32]() * s + b).cast[DT]()
                            b_smem.unsafe_store[width=4](dsm_base + wi * 8 + 0, d0)
                            b_smem.unsafe_store[width=4](dsm_base + wi * 8 + 4, d1)
                    else:
                        if dn_glob < n_i:
                            var w4 = w_ptr.unsafe_load[width=4](dn_row * k_words + wg + d_word_off)
                            comptime for wi in range(4):
                                var d0 = (((SIMD[DType.uint32, 4](w4[wi]) >> SH0) & M4).cast[DType.float32]() * s + b).cast[DT]()
                                var d1 = (((SIMD[DType.uint32, 4](w4[wi]) >> SH1) & M4).cast[DType.float32]() * s + b).cast[DT]()
                                b_smem.unsafe_store[width=4](dsm_base + wi * 8 + 0, d0)
                                b_smem.unsafe_store[width=4](dsm_base + wi * 8 + 4, d1)
                        else:
                            comptime for wi in range(4):
                                b_smem.unsafe_store[width=4](dsm_base + wi * 8 + 0, SIMD[DT, 4](0.0))
                                b_smem.unsafe_store[width=4](dsm_base + wi * 8 + 4, SIMD[DT, 4](0.0))
                barrier()

                var k_sub = g * GROUP_SIZE + sb * 64
                if warp_full:
                    comptime for ks in range(STEPS_PER_SUB):
                        var k = k_sub + ks * 16
                        var ko = ks * 16
                        var af = x_ptr.unsafe_load[width=4](xb0 + k).join(
                                 x_ptr.unsafe_load[width=4](xb1 + k))
                        var bf0 = b_smem.unsafe_load[width=4](sn0 + ko).join(
                                  b_smem.unsafe_load[width=4](sn1 + ko))
                        var bf1 = b_smem.unsafe_load[width=4](sn2 + ko).join(
                                  b_smem.unsafe_load[width=4](sn3 + ko))
                        _mma_apple_transposable(c0, af, bf0, c0, False, True)
                        _mma_apple_transposable(c1, af, bf1, c1, False, True)
                elif warp_active:
                    comptime for ks in range(STEPS_PER_SUB):
                        var k = k_sub + ks * 16
                        var ko = ks * 16
                        var al0 = x_ptr.unsafe_load[width=4](xb0 + k) if xb0 >= 0 else SIMD[DT, 4](0.0)
                        var al1 = x_ptr.unsafe_load[width=4](xb1 + k) if xb1 >= 0 else SIMD[DT, 4](0.0)
                        var af = al0.join(al1)
                        var bf0 = b_smem.unsafe_load[width=4](sn0 + ko).join(
                                  b_smem.unsafe_load[width=4](sn1 + ko))
                        var bf1 = b_smem.unsafe_load[width=4](sn2 + ko).join(
                                  b_smem.unsafe_load[width=4](sn3 + ko))
                        _mma_apple_transposable(c0, af, bf0, c0, False, True)
                        _mma_apple_transposable(c1, af, bf1, c1, False, True)
                barrier()
            g += 1

        comptime if DT == DType.float16:
            if local_ovf:
                _ = Atomic.fetch_add(ovf_flag, Int32(1))
            barrier()
            if ovf_flag[unsafe_offset=0] != Int32(0):
                _dfm_moe_m5_f16_overflow_fallback[DT, ST, LIT, GROUP_SIZE, HAS_BIAS, HAS_LHS_IDX, X_DIV_ONE, N_ALIGNED](
                    x_ptr, w_ptr, s_ptr, b_ptr, lhs_idx_ptr, sorted_pairs_ptr, out_ptr,
                    e_cur, start, count, n_blk, n_i, k_i, m_lhs, t_dim
                )
                return

        if warp_active:
            var st_s = Int(tile_sched_ptr[unsafe_offset=t_id * 3 + 2])
            var st_c = Int(tile_sched_ptr[unsafe_offset=t_id * 3 + 3])
            var p0 = Int(sorted_pairs_ptr[unsafe_offset=st_s + mr0]) if mr0 < st_c else -1
            var p1 = Int(sorted_pairs_ptr[unsafe_offset=st_s + mr1]) if mr1 < st_c else -1
            _dfm_moe_m5_store_sub[DT, N_ALIGNED](out_ptr, n_i, cb, p0, p1, n_blk + n_sub, c0)
            _dfm_moe_m5_store_sub[DT, N_ALIGNED](out_ptr, n_i, cb, p0, p1, n_blk + n_sub + 16, c1)
    """
    |> String.trim_trailing()
  end

  ## Small-N Mixed-Precision / F32 Router GEMV & Tiled GEMM

  defp small_n_mixed_f32_gemm?(st) do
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

  defp emit_gpu_small_n_gemm(st, %{apple_m5_mma?: apple_m5_mma?}) do
    {m, k} = st.lhs_shape
    transpose_b? = st.c2 == [1]
    n = if transpose_b?, do: elem(st.rhs_shape, 0), else: elem(st.rhs_shape, 1)
    lt = Types.mojo_dtype(st.lhs_type)
    rt = Types.mojo_dtype(st.rhs_type)
    tb = if transpose_b?, do: "True", else: "False"
    m_e = SymDim.to_mojo_int(m)
    n_e = SymDim.to_mojo_int(n)
    k_e = SymDim.to_mojo_int(k)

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

  defp emit_gpu_small_n_gemv_nt_helper do
    """
    def _dfm_gpu_small_n_gemv_nt[LT: DType, RT: DType](
        x_ptr: Pointer[Scalar[LT], MutAnyOrigin],
        w_ptr: Pointer[Scalar[RT], MutAnyOrigin],
        out_ptr: Pointer[Float32, MutAnyOrigin],
        m_total: Int64,
        n_out: Int32,
        k_in: Int64,
    ):
        comptime NWARPS = 128 // WARP_SIZE
        var tid = Int(thread_idx.x)
        var wid = tid // WARP_SIZE
        var lid = Int(lane_id())
        var n_idx = Int(block_idx.x) * NWARPS + wid
        var m_i = Int(m_total)
        var n_i = Int(n_out)
        if n_idx >= n_i:
            return
        var k_i = Int(k_in)
        var w_base = n_idx * k_i
        var m_base = Int(block_idx.y) * 4
        var m_stride = Int(grid_dim.y) * 4
        while m_base < m_i:
            var r1 = m_base + 1 < m_i
            var r2 = m_base + 2 < m_i
            var r3 = m_base + 3 < m_i
            var x0_base = m_base * k_i
            var x1_base = (m_base + 1) * k_i
            var x2_base = (m_base + 2) * k_i
            var x3_base = (m_base + 3) * k_i
            var a0 = Float32(0.0)
            var a1 = Float32(0.0)
            var a2 = Float32(0.0)
            var a3 = Float32(0.0)
            if (k_i & 3) == 0:
                var k = lid * 4
                while k < k_i:
                    var wv = w_ptr.unsafe_load[width=4](w_base + k).cast[DType.float32]()
                    a0 += (x_ptr.unsafe_load[width=4](x0_base + k).cast[DType.float32]() * wv).reduce_add()
                    if r1:
                        a1 += (x_ptr.unsafe_load[width=4](x1_base + k).cast[DType.float32]() * wv).reduce_add()
                    if r2:
                        a2 += (x_ptr.unsafe_load[width=4](x2_base + k).cast[DType.float32]() * wv).reduce_add()
                    if r3:
                        a3 += (x_ptr.unsafe_load[width=4](x3_base + k).cast[DType.float32]() * wv).reduce_add()
                    k += WARP_SIZE * 4
            else:
                var k = lid
                while k < k_i:
                    var wv = Float32(w_ptr[unsafe_offset=w_base + k])
                    a0 += Float32(x_ptr[unsafe_offset=x0_base + k]) * wv
                    if r1:
                        a1 += Float32(x_ptr[unsafe_offset=x1_base + k]) * wv
                    if r2:
                        a2 += Float32(x_ptr[unsafe_offset=x2_base + k]) * wv
                    if r3:
                        a3 += Float32(x_ptr[unsafe_offset=x3_base + k]) * wv
                    k += WARP_SIZE
            var s0 = warp_sum(a0)
            if lid == 0:
                out_ptr[unsafe_offset=m_base * n_i + n_idx] = s0
            if r1:
                var s1 = warp_sum(a1)
                if lid == 0:
                    out_ptr[unsafe_offset=(m_base + 1) * n_i + n_idx] = s1
            if r2:
                var s2 = warp_sum(a2)
                if lid == 0:
                    out_ptr[unsafe_offset=(m_base + 2) * n_i + n_idx] = s2
            if r3:
                var s3 = warp_sum(a3)
                if lid == 0:
                    out_ptr[unsafe_offset=(m_base + 3) * n_i + n_idx] = s3
            m_base += m_stride
    """
    |> String.trim_trailing()
  end

  defp emit_gpu_small_n_gemm_helper do
    """
    def _dfm_gpu_small_n_gemm[LT: DType, RT: DType, TB: Bool](
        x_ptr: Pointer[Scalar[LT], MutAnyOrigin],
        w_ptr: Pointer[Scalar[RT], MutAnyOrigin],
        out_ptr: Pointer[Float32, MutAnyOrigin],
        m_total: Int64,
        n_out: Int32,
        k_in: Int64,
    ):
        comptime BM = 16
        comptime BN = 32
        comptime BK = 32
        comptime S_STRIDE = 33
        var sa = stack_allocation[BM * S_STRIDE, Float32, address_space=AddressSpace.shared]()
        var sb = stack_allocation[BN * S_STRIDE, Float32, address_space=AddressSpace.shared]()

        var tid = Int(thread_idx.x)
        var n_blk = Int(block_idx.x) * BN
        var m_i = Int(m_total)
        var n_i = Int(n_out)
        var k_i = Int(k_in)
        if n_blk >= n_i:
            return

        var ar = tid >> 3
        var ac = (tid & 7) * 4
        var tm = tid >> 4
        var tn = tid & 15
        var k_vec_ok = (k_i & 3) == 0

        var m_blk = Int(block_idx.y) * BM
        var m_stride = Int(grid_dim.y) * BM
        while m_blk < m_i:
            var c00 = Float32(0.0)
            var c01 = Float32(0.0)
            var c10 = Float32(0.0)
            var c11 = Float32(0.0)

            var k0 = 0
            while k0 < k_i:
                var gm = m_blk + ar
                var sa_off = ar * S_STRIDE + ac
                if gm < m_i and k_vec_ok and k0 + ac + 4 <= k_i:
                    var av = x_ptr.unsafe_load[width=4](gm * k_i + k0 + ac).cast[DType.float32]()
                    comptime for j in range(4):
                        sa[unsafe_offset=sa_off + j] = av[j]
                else:
                    comptime for j in range(4):
                        var gk = k0 + ac + j
                        sa[unsafe_offset=sa_off + j] = Float32(x_ptr[unsafe_offset=gm * k_i + gk]) if (gm < m_i and gk < k_i) else Float32(0.0)

                comptime for bi in range(2):
                    var br = ar + bi * 16
                    var gn = n_blk + br
                    var sb_off = br * S_STRIDE + ac
                    comptime if TB:
                        if gn < n_i and k_vec_ok and k0 + ac + 4 <= k_i:
                            var bv = w_ptr.unsafe_load[width=4](gn * k_i + k0 + ac).cast[DType.float32]()
                            comptime for j in range(4):
                                sb[unsafe_offset=sb_off + j] = bv[j]
                        else:
                            comptime for j in range(4):
                                var gk = k0 + ac + j
                                sb[unsafe_offset=sb_off + j] = Float32(w_ptr[unsafe_offset=gn * k_i + gk]) if (gn < n_i and gk < k_i) else Float32(0.0)
                    else:
                        comptime for j in range(4):
                            var gk = k0 + ac + j
                            sb[unsafe_offset=sb_off + j] = Float32(w_ptr[unsafe_offset=gk * n_i + gn]) if (gn < n_i and gk < k_i) else Float32(0.0)

                barrier()

                var a0_row = tm * S_STRIDE
                var a1_row = (tm + 8) * S_STRIDE
                var b0_row = tn * S_STRIDE
                var b1_row = (tn + 16) * S_STRIDE
                for kk in range(BK):
                    var a0 = sa[unsafe_offset=a0_row + kk]
                    var a1 = sa[unsafe_offset=a1_row + kk]
                    var b0 = sb[unsafe_offset=b0_row + kk]
                    var b1 = sb[unsafe_offset=b1_row + kk]
                    c00 += a0 * b0
                    c01 += a0 * b1
                    c10 += a1 * b0
                    c11 += a1 * b1
                barrier()
                k0 += BK

            var r0 = m_blk + tm
            var r1 = r0 + 8
            var col0 = n_blk + tn
            var col1 = col0 + 16
            if r0 < m_i:
                if col0 < n_i:
                    out_ptr[unsafe_offset=r0 * n_i + col0] = c00
                if col1 < n_i:
                    out_ptr[unsafe_offset=r0 * n_i + col1] = c01
            if r1 < m_i:
                if col0 < n_i:
                    out_ptr[unsafe_offset=r1 * n_i + col0] = c10
                if col1 < n_i:
                    out_ptr[unsafe_offset=r1 * n_i + col1] = c11
            m_blk += m_stride
    """
    |> String.trim_trailing()
  end

  defp emit_gpu_small_n_gemm_apple_m5_helper do
    """
    def _dfm_gpu_small_n_gemm_apple_m5[DT: DType, TB: Bool](
        x_ptr: Pointer[Scalar[DT], MutAnyOrigin],
        w_ptr: Pointer[Scalar[DT], MutAnyOrigin],
        out_ptr: Pointer[Float32, MutAnyOrigin],
        m_total: Int64,
        n_out: Int32,
        k_in: Int64,
    ):
        comptime STRIDE = 40
        var sa = stack_allocation[32 * STRIDE, DT, address_space=AddressSpace.shared]()
        var sb = stack_allocation[32 * STRIDE, DT, address_space=AddressSpace.shared]()

        var tid = Int(thread_idx.x)
        var wid = tid >> 5
        var wm = wid >> 1
        var wn = wid & 1
        var lid = Int(lane_id())
        var rb = ((lid & 7) >> 1) + ((lid & 16) >> 2)
        var cb = ((lid & 1) << 2) + (lid & 8)

        var n_blk = Int(block_idx.x) * 32
        var m_i = Int(m_total)
        var n_i = Int(n_out)
        var k_i = Int(k_in)
        if n_blk >= n_i:
            return

        var ar = tid >> 2
        var ac = (tid & 3) * 8
        var gn = n_blk + ar
        var sm_off = ar * STRIDE + ac
        var k_vec_ok = (k_i & 3) == 0

        var sa_r0 = (wm * 16 + rb) * STRIDE + cb
        var sa_r1 = (wm * 16 + rb + 8) * STRIDE + cb
        var sb_r0 = (wn * 16 + rb) * STRIDE + cb
        var sb_r1 = (wn * 16 + rb + 8) * STRIDE + cb

        var m_blk = Int(block_idx.y) * 32
        var m_stride = Int(grid_dim.y) * 32
        while m_blk < m_i:
            var gm = m_blk + ar
            var c0 = SIMD[DType.float32, 8](0.0)
            var k0 = 0
            while k0 < k_i:
                if gm < m_i and k_vec_ok and k0 + ac + 8 <= k_i:
                    var a_base = gm * k_i + k0 + ac
                    sa.unsafe_store[width=4](sm_off, x_ptr.unsafe_load[width=4](a_base))
                    sa.unsafe_store[width=4](sm_off + 4, x_ptr.unsafe_load[width=4](a_base + 4))
                else:
                    comptime for j in range(8):
                        var gk = k0 + ac + j
                        sa[unsafe_offset=sm_off + j] = x_ptr[unsafe_offset=gm * k_i + gk] if (gm < m_i and gk < k_i) else Scalar[DT](0.0)

                comptime if TB:
                    if gn < n_i and k_vec_ok and k0 + ac + 8 <= k_i:
                        var b_base = gn * k_i + k0 + ac
                        sb.unsafe_store[width=4](sm_off, w_ptr.unsafe_load[width=4](b_base))
                        sb.unsafe_store[width=4](sm_off + 4, w_ptr.unsafe_load[width=4](b_base + 4))
                    else:
                        comptime for j in range(8):
                            var gk = k0 + ac + j
                            sb[unsafe_offset=sm_off + j] = w_ptr[unsafe_offset=gn * k_i + gk] if (gn < n_i and gk < k_i) else Scalar[DT](0.0)
                else:
                    comptime for j in range(8):
                        var gk = k0 + ac + j
                        sb[unsafe_offset=sm_off + j] = w_ptr[unsafe_offset=gk * n_i + gn] if (gn < n_i and gk < k_i) else Scalar[DT](0.0)

                barrier()

                comptime for ks in range(2):
                    var ko = ks * 16
                    var af = sa.unsafe_load[width=4](sa_r0 + ko).join(
                             sa.unsafe_load[width=4](sa_r1 + ko))
                    var bf = sb.unsafe_load[width=4](sb_r0 + ko).join(
                             sb.unsafe_load[width=4](sb_r1 + ko))
                    _mma_apple_transposable(c0, af, bf, c0, False, True)
                barrier()
                k0 += 32

            var r0 = m_blk + wm * 16 + rb
            var r1 = r0 + 8
            var col = n_blk + wn * 16 + cb
            if r0 < m_i:
                var off = r0 * n_i + col
                if (off & 3) == 0 and col + 3 < n_i:
                    out_ptr.unsafe_store[width=4](off, c0.slice[4, offset=0]())
                else:
                    for j in range(4):
                        if col + j < n_i:
                            out_ptr[unsafe_offset=off + j] = c0[j]
            if r1 < m_i:
                var off = r1 * n_i + col
                if (off & 3) == 0 and col + 3 < n_i:
                    out_ptr.unsafe_store[width=4](off, c0.slice[4, offset=4]())
                else:
                    for j in range(4):
                        if col + j < n_i:
                            out_ptr[unsafe_offset=off + j] = c0[4 + j]
            m_blk += m_stride
    """
    |> String.trim_trailing()
  end

  ## General Fused GPU Top-K (+ Optional Softmax / Sum Normalization)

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

  defp emit_gpu_top_k(st) do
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

    rows_e = SymDim.to_mojo_int(st.rows)
    cols_e = SymDim.to_mojo_int(st.cols)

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

  defp emit_gpu_topk_helpers do
    """
    @always_inline
    def _dfm_topk_better[CT: DType, IS_FLOAT: Bool](
        va: Scalar[CT], ia: Int32, vb: Scalar[CT], ib: Int32
    ) -> Bool:
        if ib < Int32(0):
            return ia >= Int32(0)
        if ia < Int32(0):
            return False
        comptime if IS_FLOAT:
            var an = isnan(va)
            var bn = isnan(vb)
            if an != bn:
                return an
            if an:
                return ia < ib
        if va != vb:
            return va > vb
        return ia < ib

    def _dfm_gpu_topk_warp[
        IT: DType,
        CT: DType,
        VT: DType,
        IS_FLOAT: Bool,
        K_VAL: Int,
        NORM_MODE: Int,
        MAX_PER_LANE: Int,
    ](
        in_ptr: Pointer[Scalar[IT], MutAnyOrigin],
        out_v_ptr: Pointer[Scalar[VT], MutAnyOrigin],
        out_i_ptr: Pointer[Int32, MutAnyOrigin],
        rows: Int64,
        cols: Int32,
    ):
        comptime NWARPS = 128 // WARP_SIZE
        var tid = Int(thread_idx.x)
        var wid = tid // WARP_SIZE
        var lid = Int(lane_id())
        var rows_i = Int(rows)
        var cols_i = Int(cols)
        var row = Int(block_idx.x) * NWARPS + wid
        var row_stride = Int(grid_dim.x) * NWARPS
        while row < rows_i:
            var base = row * cols_i

            var v0 = Scalar[CT](0)
            var v1 = Scalar[CT](0)
            var v2 = Scalar[CT](0)
            var v3 = Scalar[CT](0)
            var v4 = Scalar[CT](0)
            var v5 = Scalar[CT](0)
            var v6 = Scalar[CT](0)
            var v7 = Scalar[CT](0)
            var mask = UInt32(0)

            if lid < cols_i:
                v0 = Scalar[CT](in_ptr[unsafe_offset=base + lid])
                mask |= UInt32(1)
            comptime if MAX_PER_LANE >= 2:
                if lid + WARP_SIZE < cols_i:
                    v1 = Scalar[CT](in_ptr[unsafe_offset=base + lid + WARP_SIZE])
                    mask |= UInt32(2)
            comptime if MAX_PER_LANE >= 3:
                if lid + 2 * WARP_SIZE < cols_i:
                    v2 = Scalar[CT](in_ptr[unsafe_offset=base + lid + 2 * WARP_SIZE])
                    mask |= UInt32(4)
            comptime if MAX_PER_LANE >= 4:
                if lid + 3 * WARP_SIZE < cols_i:
                    v3 = Scalar[CT](in_ptr[unsafe_offset=base + lid + 3 * WARP_SIZE])
                    mask |= UInt32(8)
            comptime if MAX_PER_LANE >= 5:
                if lid + 4 * WARP_SIZE < cols_i:
                    v4 = Scalar[CT](in_ptr[unsafe_offset=base + lid + 4 * WARP_SIZE])
                    mask |= UInt32(16)
            comptime if MAX_PER_LANE >= 6:
                if lid + 5 * WARP_SIZE < cols_i:
                    v5 = Scalar[CT](in_ptr[unsafe_offset=base + lid + 5 * WARP_SIZE])
                    mask |= UInt32(32)
            comptime if MAX_PER_LANE >= 7:
                if lid + 6 * WARP_SIZE < cols_i:
                    v6 = Scalar[CT](in_ptr[unsafe_offset=base + lid + 6 * WARP_SIZE])
                    mask |= UInt32(64)
            comptime if MAX_PER_LANE >= 8:
                if lid + 7 * WARP_SIZE < cols_i:
                    v7 = Scalar[CT](in_ptr[unsafe_offset=base + lid + 7 * WARP_SIZE])
                    mask |= UInt32(128)

            var my_val = Scalar[CT](0)
            var my_idx = Int32(0)

            for r in range(K_VAL):
                var bv = Scalar[CT](0)
                var bi = Int32(-1)
                if (mask & UInt32(1)) != UInt32(0):
                    bv = v0
                    bi = Int32(lid)
                comptime if MAX_PER_LANE >= 2:
                    if (mask & UInt32(2)) != UInt32(0):
                        var c1 = Int32(lid + WARP_SIZE)
                        if _dfm_topk_better[CT, IS_FLOAT](v1, c1, bv, bi):
                            bv = v1
                            bi = c1
                comptime if MAX_PER_LANE >= 3:
                    if (mask & UInt32(4)) != UInt32(0):
                        var c2 = Int32(lid + 2 * WARP_SIZE)
                        if _dfm_topk_better[CT, IS_FLOAT](v2, c2, bv, bi):
                            bv = v2
                            bi = c2
                comptime if MAX_PER_LANE >= 4:
                    if (mask & UInt32(8)) != UInt32(0):
                        var c3 = Int32(lid + 3 * WARP_SIZE)
                        if _dfm_topk_better[CT, IS_FLOAT](v3, c3, bv, bi):
                            bv = v3
                            bi = c3
                comptime if MAX_PER_LANE >= 5:
                    if (mask & UInt32(16)) != UInt32(0):
                        var c4 = Int32(lid + 4 * WARP_SIZE)
                        if _dfm_topk_better[CT, IS_FLOAT](v4, c4, bv, bi):
                            bv = v4
                            bi = c4
                comptime if MAX_PER_LANE >= 6:
                    if (mask & UInt32(32)) != UInt32(0):
                        var c5 = Int32(lid + 5 * WARP_SIZE)
                        if _dfm_topk_better[CT, IS_FLOAT](v5, c5, bv, bi):
                            bv = v5
                            bi = c5
                comptime if MAX_PER_LANE >= 7:
                    if (mask & UInt32(64)) != UInt32(0):
                        var c6 = Int32(lid + 6 * WARP_SIZE)
                        if _dfm_topk_better[CT, IS_FLOAT](v6, c6, bv, bi):
                            bv = v6
                            bi = c6
                comptime if MAX_PER_LANE >= 8:
                    if (mask & UInt32(128)) != UInt32(0):
                        var c7 = Int32(lid + 7 * WARP_SIZE)
                        if _dfm_topk_better[CT, IS_FLOAT](v7, c7, bv, bi):
                            bv = v7
                            bi = c7

                comptime if WARP_SIZE >= 64:
                    var ov32 = shuffle_down(bv, UInt32(32))
                    var oi32 = shuffle_down(bi, UInt32(32))
                    if _dfm_topk_better[CT, IS_FLOAT](ov32, oi32, bv, bi):
                        bv = ov32
                        bi = oi32
                var ov16 = shuffle_down(bv, UInt32(16))
                var oi16 = shuffle_down(bi, UInt32(16))
                if _dfm_topk_better[CT, IS_FLOAT](ov16, oi16, bv, bi):
                    bv = ov16
                    bi = oi16
                var ov8 = shuffle_down(bv, UInt32(8))
                var oi8 = shuffle_down(bi, UInt32(8))
                if _dfm_topk_better[CT, IS_FLOAT](ov8, oi8, bv, bi):
                    bv = ov8
                    bi = oi8
                var ov4 = shuffle_down(bv, UInt32(4))
                var oi4 = shuffle_down(bi, UInt32(4))
                if _dfm_topk_better[CT, IS_FLOAT](ov4, oi4, bv, bi):
                    bv = ov4
                    bi = oi4
                var ov2 = shuffle_down(bv, UInt32(2))
                var oi2 = shuffle_down(bi, UInt32(2))
                if _dfm_topk_better[CT, IS_FLOAT](ov2, oi2, bv, bi):
                    bv = ov2
                    bi = oi2
                var ov1 = shuffle_down(bv, UInt32(1))
                var oi1 = shuffle_down(bi, UInt32(1))
                if _dfm_topk_better[CT, IS_FLOAT](ov1, oi1, bv, bi):
                    bv = ov1
                    bi = oi1

                var win_v = warp_broadcast(bv)
                var win_i = warp_broadcast(bi)
                if lid == r:
                    my_val = win_v
                    my_idx = win_i
                var diff = win_i - Int32(lid)
                if diff >= Int32(0) and (diff & Int32(WARP_SIZE - 1)) == Int32(0):
                    var slot = UInt32(diff // Int32(WARP_SIZE))
                    mask &= ~(UInt32(1) << slot)

            var out_base = row * K_VAL
            comptime if NORM_MODE == 0:
                if lid < K_VAL:
                    out_v_ptr[unsafe_offset=out_base + lid] = Scalar[VT](my_val)
                    out_i_ptr[unsafe_offset=out_base + lid] = my_idx
            elif NORM_MODE == 1:
                var row_max = Float32(warp_broadcast(my_val))
                var ev = exp(Float32(my_val) - row_max) if lid < K_VAL else Float32(0.0)
                var sum_e = warp_sum(ev)
                if lid < K_VAL:
                    out_v_ptr[unsafe_offset=out_base + lid] = Scalar[VT](ev / sum_e)
                    out_i_ptr[unsafe_offset=out_base + lid] = my_idx
            else:
                var fv = Float32(my_val) if lid < K_VAL else Float32(0.0)
                var sum_v = warp_sum(fv)
                if lid < K_VAL:
                    out_v_ptr[unsafe_offset=out_base + lid] = Scalar[VT](fv / sum_v)
                    out_i_ptr[unsafe_offset=out_base + lid] = my_idx
            row += row_stride

    def _dfm_gpu_topk_block[
        IT: DType,
        CT: DType,
        VT: DType,
        IS_FLOAT: Bool,
        K_VAL: Int,
        NORM_MODE: Int,
    ](
        in_ptr: Pointer[Scalar[IT], MutAnyOrigin],
        out_v_ptr: Pointer[Scalar[VT], MutAnyOrigin],
        out_i_ptr: Pointer[Int32, MutAnyOrigin],
        rows: Int64,
        cols: Int32,
    ):
        var s_val = stack_allocation[256, CT, address_space=AddressSpace.shared]()
        var s_idx = stack_allocation[256, Int32, address_space=AddressSpace.shared]()
        var s_ov = stack_allocation[16, CT, address_space=AddressSpace.shared]()
        var s_oi = stack_allocation[16, Int32, address_space=AddressSpace.shared]()

        var rows_i = Int(rows)
        var tid = Int(thread_idx.x)
        var cols_i = Int(cols)
        var row = Int(block_idx.x)
        var row_stride = Int(grid_dim.x)
        while row < rows_i:
            var base = row * cols_i

            var prev_v = Scalar[CT](0)
            var prev_i = Int32(-1)

            for r in range(K_VAL):
                var bv = Scalar[CT](0)
                var bi = Int32(-1)
                var c = tid
                while c < cols_i:
                    var v = Scalar[CT](in_ptr[unsafe_offset=base + c])
                    var ci = Int32(c)
                    if r == 0 or _dfm_topk_better[CT, IS_FLOAT](prev_v, prev_i, v, ci):
                        if _dfm_topk_better[CT, IS_FLOAT](v, ci, bv, bi):
                            bv = v
                            bi = ci
                    c += 256
                s_val[unsafe_offset=tid] = bv
                s_idx[unsafe_offset=tid] = bi
                barrier()

                var step = 128
                while step > 0:
                    if tid < step:
                        var ov = s_val[unsafe_offset=tid + step]
                        var oi = s_idx[unsafe_offset=tid + step]
                        if _dfm_topk_better[CT, IS_FLOAT](ov, oi, s_val[unsafe_offset=tid], s_idx[unsafe_offset=tid]):
                            s_val[unsafe_offset=tid] = ov
                            s_idx[unsafe_offset=tid] = oi
                    barrier()
                    step >>= 1

                prev_v = s_val[unsafe_offset=0]
                prev_i = s_idx[unsafe_offset=0]
                if tid == 0:
                    s_ov[unsafe_offset=r] = prev_v
                    s_oi[unsafe_offset=r] = prev_i
                barrier()

            var out_base = row * K_VAL
            comptime if NORM_MODE == 0:
                if tid < K_VAL:
                    out_v_ptr[unsafe_offset=out_base + tid] = Scalar[VT](s_ov[unsafe_offset=tid])
                    out_i_ptr[unsafe_offset=out_base + tid] = s_oi[unsafe_offset=tid]
            elif NORM_MODE == 1:
                if tid == 0:
                    var row_max = Float32(s_ov[unsafe_offset=0])
                    var sum_e = Float32(0.0)
                    for r in range(K_VAL):
                        var ev = exp(Float32(s_ov[unsafe_offset=r]) - row_max)
                        s_val[unsafe_offset=r] = Scalar[CT](ev)
                        sum_e += ev
                    for r in range(K_VAL):
                        out_v_ptr[unsafe_offset=out_base + r] = Scalar[VT](Float32(s_val[unsafe_offset=r]) / sum_e)
                        out_i_ptr[unsafe_offset=out_base + r] = s_oi[unsafe_offset=r]
            else:
                if tid == 0:
                    var sum_v = Float32(0.0)
                    for r in range(K_VAL):
                        sum_v += Float32(s_ov[unsafe_offset=r])
                    for r in range(K_VAL):
                        out_v_ptr[unsafe_offset=out_base + r] = Scalar[VT](Float32(s_ov[unsafe_offset=r]) / sum_v)
                        out_i_ptr[unsafe_offset=out_base + r] = s_oi[unsafe_offset=r]
            barrier()
            row += row_stride
    """
    |> String.trim_trailing()
  end

  ## General Fused Zero-Temp vec4 Weighted Combine (+ Optional Residual Add + Cast)

  defp emit_gpu_weighted_combine(st) do
    xt = Types.mojo_dtype(st.x_type)
    wt = Types.mojo_dtype(st.weights_type)
    has_res = if st.residual, do: "True", else: "False"
    rt = if st.residual, do: Types.mojo_dtype(st.res_type), else: xt
    ot = Types.mojo_dtype(st.type)
    res_buf = if st.residual, do: "d_#{st.residual}", else: "d_#{st.x}"
    m_e = SymDim.to_mojo_int(st.m_outer)
    k_e = SymDim.to_mojo_int(st.k)
    d_e = SymDim.to_mojo_int(st.d)
    gx = "((((#{d_e}) + 3) // 4) + 127) // 128"
    gy = "min(#{m_e}, 65535)"

    launch =
      "        ctx[].enqueue_function[_dfm_gpu_weighted_combine[#{xt}, #{wt}, #{rt}, #{ot}, #{has_res}]](d_#{st.x}, d_#{st.weights}, #{res_buf}, d_#{st.out_node}, Int32(#{m_e}), Int32(#{k_e}), Int32(#{d_e}), grid_dim=(#{gx}, #{gy}), block_dim=128)"
      |> guard_launch([st.m_outer, st.d])

    {"", launch}
  end

  defp emit_gpu_weighted_combine_helper do
    """
    def _dfm_gpu_weighted_combine[
        XT: DType,
        WT: DType,
        RT: DType,
        OT: DType,
        HAS_RES: Bool,
    ](
        x_ptr: Pointer[Scalar[XT], MutAnyOrigin],
        w_ptr: Pointer[Scalar[WT], MutAnyOrigin],
        res_ptr: Pointer[Scalar[RT], MutAnyOrigin],
        out_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        m_outer: Int32,
        k_dim: Int32,
        d_dim: Int32,
    ):
        var col = (Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)) * 4
        var d_i = Int(d_dim)
        if col >= d_i:
            return
        var m_i = Int(m_outer)
        var k_i = Int(k_dim)
        var m = Int(block_idx.y)
        var vec_ok = (d_i & 3) == 0 and col + 4 <= d_i
        while m < m_i:
            var w_base = m * k_i
            var x_base = w_base * d_i + col
            var o_off = m * d_i + col
            if vec_ok:
                var acc = SIMD[DType.float32, 4](0.0)
                for k in range(k_i):
                    var wv = Float32(w_ptr[unsafe_offset=w_base + k])
                    acc += x_ptr.unsafe_load[width=4](x_base + k * d_i).cast[DType.float32]() * wv
                comptime if HAS_RES:
                    acc += res_ptr.unsafe_load[width=4](o_off).cast[DType.float32]()
                out_ptr.unsafe_store[width=4](o_off, acc.cast[OT]())
            else:
                for j in range(4):
                    var c = col + j
                    if c < d_i:
                        var acc = Float32(0.0)
                        for k in range(k_i):
                            var wv = Float32(w_ptr[unsafe_offset=w_base + k])
                            acc += Float32(x_ptr[unsafe_offset=x_base + k * d_i + j]) * wv
                        comptime if HAS_RES:
                            acc += Float32(res_ptr[unsafe_offset=o_off + j])
                        out_ptr[unsafe_offset=o_off + j] = Scalar[OT](acc)
            m += Int(grid_dim.y)
    """
    |> String.trim_trailing()
  end
end
