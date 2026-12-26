defmodule DarkFlameMaster.Codegen.GPU do
  @moduledoc false

  alias DarkFlameMaster.{BufferPlan, CustomKernel, Graph, HardwarePolicy, SymDim, Types}

  alias DarkFlameMaster.Codegen.GPU.{
    Attention,
    Conv,
    CudaGraph,
    Custom,
    Dedup,
    Elementwise,
    FFT,
    Indexing,
    LibAttention,
    LibCore,
    LibMoE,
    LibQuant,
    Lifecycle,
    Linalg,
    MatMul,
    Norm,
    Quant,
    Reduce,
    RopeQKV,
    Sort
  }

  import DarkFlameMaster.Codegen.GPU.Common
  alias DarkFlameMaster.Codegen.Ops
  alias DarkFlameMaster.Graph.StageSpec

  @vec_width 4

  @spec generate(Graph.t(), keyword()) :: String.t()
  def generate(%Graph{} = graph, opts \\ []) do
    math_imports = Ops.required_math_imports(graph)
    bit_imports = Ops.required_bit_imports(graph)
    complex_imports = Ops.required_complex_imports(graph)
    uses_bitcast? = Ops.uses_bitcast?(graph)
    helper_defs = Ops.helper_definitions(graph, device: :gpu)
    policy = HardwarePolicy.resolve(opts)
    scalar_only_ids = scalar_only_input_ids(graph)

    cg_ctx = %{
      policy: policy,
      apple_fb?: policy.apple_fb?,
      apple_m5_mma?: policy.apple_m5_mma?,
      cuda_sm80_mma?: policy.cuda_sm80_mma?,
      cuda_sm90?: policy.cuda_sm90?,
      apple_gpu?: policy.apple_gpu?,
      allow_tf32?: policy.allow_tf32?,
      scalar_only_ids: scalar_only_ids
    }

    uses_smem? = uses_shared_memory?(graph)
    uses_atomic? = uses_atomic?(graph)

    scratch = scratch_layout_for_policy(graph, policy)

    {kernel_defs, launch_stmts} =
      graph.stages
      |> Enum.map(&emit_stage_kernel(&1, graph.nodes, scratch, cg_ctx))
      |> Enum.unzip()

    {kernel_defs, launch_stmts} = Dedup.deduplicate_gpu_kernels(kernel_defs, launch_stmts)

    {launch_stmts, dispatch_dedup_defs} =
      Dedup.deduplicate_gpu_host_launches(launch_stmts, graph.nodes)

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
          do: LibCore.emit_apple_gemm_fb_kernel()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_transpose_tiled["),
          do: LibCore.emit_gpu_transpose_tiled_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_transpose_skinny["),
          do: LibCore.emit_gpu_transpose_skinny_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_bhsd_to_bshd["),
          do: LibCore.emit_gpu_bhsd_to_bshd_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_bshd_to_bhsd["),
          do: LibCore.emit_gpu_bshd_to_bhsd_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_bhds_to_bshd["),
          do: LibCore.emit_gpu_bhds_to_bshd_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_flash_decode_split["),
          do: LibAttention.emit_gpu_flash_decode_split_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_flash_decode_gqa_split["),
          do: LibAttention.emit_gpu_flash_decode_gqa_split_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_flash_decode_combine["),
          do: LibAttention.emit_gpu_flash_decode_combine_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_flash_prefill_apple_m5["),
          do: LibAttention.emit_gpu_flash_prefill_apple_m5_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_conv_nhwc_im2col["),
          do: LibCore.emit_gpu_conv_nhwc_im2col_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_ker_permute["),
          do: LibCore.emit_gpu_ker_permute_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_conv_dw_im2col["),
          do: LibCore.emit_gpu_conv_dw_im2col_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_conv_grp_im2col["),
          do: LibCore.emit_gpu_conv_grp_im2col_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_conv_grp_scatter["),
          do: LibCore.emit_gpu_conv_grp_scatter_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_dw_reduce_n["),
          do: LibCore.emit_gpu_dw_reduce_n_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_dw_accum_f32["),
          do: LibCore.emit_gpu_dw_accum_f32_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_cast_f32_to["),
          do: LibCore.emit_gpu_cast_f32_to_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_conv_dx_col2im_nchw["),
          do: LibCore.emit_gpu_conv_dx_col2im_nchw_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_conv_dx_col2im_nhwc["),
          do: LibCore.emit_gpu_conv_dx_col2im_nhwc_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_fp8_to_f16["),
          do: LibCore.emit_gpu_fp8_to_f16_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_fp8_to_f32["),
          do: LibCore.emit_gpu_fp8_to_f32_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_f16_to_out["),
          do: LibCore.emit_gpu_f16_to_out_helper()
        ),
        if(Regex.match?(~r/(?<![A-Za-z0-9_])_dfm_gpu_f16_to_e5m2\]/, compiler_launches_blob),
          do: LibCore.emit_gpu_f16_to_e5m2_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_bf16_to_out["),
          do: LibCore.emit_gpu_bf16_to_out_helper()
        ),
        if(Regex.match?(~r/(?<![A-Za-z0-9_])_dfm_gpu_bf16_to_e5m2\]/, compiler_launches_blob),
          do: LibCore.emit_gpu_bf16_to_e5m2_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_quant_quantize["),
          do: LibQuant.emit_gpu_quant_quantize_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_quant_dequantize["),
          do: LibQuant.emit_gpu_quant_dequantize_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_quant_quantize_mxfp4["),
          do: LibQuant.emit_gpu_quant_quantize_mxfp4_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_quant_dequantize_mxfp4["),
          do: LibQuant.emit_gpu_quant_dequantize_mxfp4_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_qmm_gemv_mxfp4["),
          do: LibQuant.emit_gpu_qmm_gemv_mxfp4_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_moe_gemv_mxfp4["),
          do: LibQuant.emit_gpu_moe_gemv_mxfp4_helper()
        ),
        if(
          String.contains?(compiler_launches_blob, "_dfm_gpu_qmm_gemv_w4[") or
            String.contains?(compiler_launches_blob, "_dfm_gpu_moe_gemv_w4["),
          do: LibQuant.emit_gpu_qmm_gemv_w4_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_qmm_gemm_w4_apple_m5["),
          do: LibQuant.emit_gpu_qmm_gemm_w4_apple_m5_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_qmm_gemm_w4_cuda_mma["),
          do: LibQuant.emit_gpu_qmm_gemm_w4_cuda_mma_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_qmm_splitk_reduce["),
          do: LibQuant.emit_gpu_qmm_splitk_reduce_helper()
        ),
        if(
          String.contains?(compiler_launches_blob, "_dfm_gpu_qmm_gemv_w8[") or
            String.contains?(compiler_launches_blob, "_dfm_gpu_moe_gemv_w8["),
          do: LibQuant.emit_gpu_qmm_gemv_w8_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_moe_gemv_w4["),
          do: LibMoE.emit_gpu_moe_gemv_w4_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_moe_gemv_w8["),
          do: LibMoE.emit_gpu_moe_gemv_w8_helper()
        ),
        if(
          String.contains?(compiler_launches_blob, "_dfm_gpu_moe_sort_1cta[") or
            String.contains?(compiler_launches_blob, "_dfm_gpu_moe_hist[") or
            String.contains?(compiler_launches_blob, "_dfm_gpu_moe_sorted_scan["),
          do: LibMoE.emit_gpu_moe_partition_helpers()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_moe_gemm_w4["),
          do: LibMoE.emit_gpu_moe_gemm_w4_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_moe_gemm_w8["),
          do: LibMoE.emit_gpu_moe_gemm_w8_helper()
        ),
        if(
          String.contains?(compiler_launches_blob, "_dfm_gpu_moe_gemm_w4_apple_m5[") or
            String.contains?(compiler_launches_blob, "_dfm_gpu_moe_gemm_w4_apple_m5_bm32[") or
            String.contains?(compiler_launches_blob, "_dfm_gpu_moe_gemm_w4_cuda_mma["),
          do: LibMoE.emit_gpu_moe_m5_store_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_moe_gemm_w4_apple_m5["),
          do: LibMoE.emit_gpu_moe_gemm_w4_apple_m5_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_moe_gemm_w4_apple_m5_bm32["),
          do: LibMoE.emit_gpu_moe_gemm_w4_apple_m5_bm32_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_moe_gemm_w4_cuda_mma["),
          do: LibMoE.emit_gpu_moe_gemm_w4_cuda_mma_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_small_n_gemv_nt["),
          do: LibCore.emit_gpu_small_n_gemv_nt_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_small_n_gemm["),
          do: LibCore.emit_gpu_small_n_gemm_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_small_n_gemm_apple_m5["),
          do: LibCore.emit_gpu_small_n_gemm_apple_m5_helper()
        ),
        if(
          String.contains?(compiler_launches_blob, "_dfm_gpu_topk_warp[") or
            String.contains?(compiler_launches_blob, "_dfm_gpu_topk_block["),
          do: LibCore.emit_gpu_topk_helpers()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_weighted_combine["),
          do: LibCore.emit_gpu_weighted_combine_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_copy_cols_2d["),
          do: LibQuant.emit_gpu_copy_cols_2d_helper()
        ),
        if(String.contains?(compiler_launches_blob, "_dfm_gpu_add_buffers["),
          do: LibQuant.emit_gpu_add_buffers_helper()
        ),
        if(
          String.contains?(compiler_launches_blob, "_dfm_gpu_cumscan_serial[") or
            String.contains?(compiler_launches_blob, "_dfm_gpu_cumscan_block["),
          do: LibCore.emit_gpu_cumscan_helpers()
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
          do: LibCore.emit_gpu_device_barrier_helper()
        ),
        if(
          String.contains?(compiler_kernels_code, "_dfm_load_vec[") or
            String.contains?(compiler_kernels_code, "_dfm_store_vec["),
          do: LibCore.emit_gpu_aligned_vec_io_helpers()
        ),
        if(Regex.match?(~r/(?<![A-Za-z0-9_])_dfm_unpack_w4_one8[\(\[]/, compiler_kernels_code),
          do: LibQuant.emit_gpu_unpack_w4_helper()
        ),
        if(
          Regex.match?(~r/(?<![A-Za-z0-9_])_dfm_unpack_w4_mma_pair\[/, compiler_kernels_code),
          do: LibQuant.emit_gpu_unpack_w4_mma_helper()
        ),
        if(
          String.contains?(compiler_kernels_code, "_dfm_gpu_mxfp4_s1(") or
            String.contains?(compiler_kernels_code, "_dfm_gpu_mxfp4_nibble_to_f32["),
          do: LibQuant.emit_gpu_mxfp4_common_helpers()
        ),
        if(
          String.contains?(compiler_kernels_code, "_dfm_moe_idx_valid[") or
            String.contains?(compiler_kernels_code, "_dfm_moe_sort_key[") or
            String.contains?(compiler_kernels_code, "_dfm_moe_x_row["),
          do: LibMoE.emit_gpu_moe_idx_helpers()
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
    uses_warp_max? = String.contains?(kernels_code, "warp_max(")
    uses_warp_shfl? = Regex.match?(~r/(?<![A-Za-z0-9_])shuffle_down\(/, compiler_kernels_code)
    uses_warp_shfl_up? = Regex.match?(~r/(?<![A-Za-z0-9_])shuffle_up\(/, compiler_kernels_code)
    uses_warp_xor? = Regex.match?(~r/(?<![A-Za-z0-9_])shuffle_xor\(/, compiler_kernels_code)
    uses_warp_bcast? = Regex.match?(~r/(?<![A-Za-z0-9_])warp_broadcast\(/, compiler_kernels_code)

    warp_imports =
      [
        if(uses_warp_sum?, do: "sum as warp_sum"),
        if(uses_warp_max?, do: "max as warp_max"),
        if(uses_warp_shfl?, do: "shuffle_down"),
        if(uses_warp_shfl_up?, do: "shuffle_up"),
        if(uses_warp_xor?, do: "shuffle_xor"),
        if(uses_warp_bcast?, do: "broadcast as warp_broadcast")
      ]
      |> Enum.reject(&is_nil/1)

    uses_warp_size? =
      warp_imports != [] or String.contains?(kernels_code, "WARP_SIZE") or
        String.contains?(launches_blob, "WARP_SIZE")

    cuda_graph? =
      HardwarePolicy.cuda_graph_enabled?(policy) and
        CudaGraph.cuda_graph_eligible?(graph, launch_stmts, compiler_launches_blob)

    uses_accel_arch? =
      cuda_graph? or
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
      uses_atomic? or cuda_graph? or String.contains?(kernels_code, "Atomic[") or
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
        if(uses_ext_mem?, do: "external_memory"),
        if(String.contains?(compiler_kernels_code, "async_copy["), do: "async_copy"),
        if(String.contains?(compiler_kernels_code, "async_copy_commit_group("),
          do: "async_copy_commit_group"
        ),
        if(String.contains?(compiler_kernels_code, "async_copy_wait_group("),
          do: "async_copy_wait_group"
        )
      ]
      |> Enum.reject(&is_nil/1)

    uses_apple_mma_op? = String.contains?(kernels_code, "_mma_apple_transposable(")

    cuda_mma_syms =
      [
        if(Regex.match?(~r/(?<![A-Za-z0-9_])mma\(/, compiler_kernels_code), do: "mma"),
        if(String.contains?(compiler_kernels_code, "ld_matrix["), do: "ld_matrix")
      ]
      |> Enum.reject(&is_nil/1)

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

    gpu_host_import =
      if cuda_graph?,
        do:
          "from max.gpu.host import DeviceContext, DeviceBuffer, DeviceGraph, DeviceGraphBuilder",
        else: "from max.gpu.host import DeviceContext, DeviceBuffer"

    imports =
      Ops.merge_mojo_imports(
        [
          "from std.ffi import c_int",
          if(cuda_graph?, do: "from std.collections import Optional"),
          if(cuda_graph?, do: "from std.os import getenv"),
          memory_import,
          gpu_host_import,
          gpu_import,
          if(uses_apple_mma_op?,
            do: "from max.gpu.compute.arch.mma_apple import _mma_apple_transposable"
          ),
          if(cuda_mma_syms != [],
            do: "from max.gpu.compute.mma import #{Enum.join(cuda_mma_syms, ", ")}"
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
      Dedup.extract_launch_kernels(compiler_launches_blob, kernels_code)

    used_fa_ids =
      Regex.scan(~r/\b_fa_warmed_(\d+)\b/, compiler_launches_blob)
      |> MapSet.new(fn [_, id_str] -> String.to_integer(id_str) end)

    fa_stage_ids =
      flash_attention_stage_ids(graph)
      |> Enum.filter(&MapSet.member?(used_fa_ids, &1))

    state_struct =
      Lifecycle.emit_state_struct(
        cached_kernels,
        hip_custom_kernels,
        fa_stage_ids,
        cuda_graph?,
        graph,
        scalar_only_ids
      )

    lifecycle_fns =
      Lifecycle.emit_lifecycle_entry(
        graph,
        launch_stmts,
        scratch,
        cached_kernels,
        scalar_only_ids,
        cuda_graph?
      )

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
              ns_acc = Enum.reduce(StageSpec.reads(other), ns_acc, &MapSet.put(&2, &1))
              {sc_acc, ns_acc}
          end
        end)

      candidate_ids
      |> MapSet.intersection(scalar_used)
      |> MapSet.difference(non_scalar_used)
    end
  end

  @doc """
  Computes the minimum 256-byte-aligned scratch arena byte size (integer or `BufferPlan.size_expr()`)
  required to execute `graph` using verified hierarchical liveness aliasing across intermediate temp
  buffers, control-flow regions, and stage scratch.
  """
  @spec scratch_bytes(Graph.t(), keyword()) :: BufferPlan.size_expr()
  def scratch_bytes(%Graph{} = graph, opts \\ []) do
    scratch_layout(graph, opts).total_bytes
  end

  @doc false
  @spec scratch_layout(Graph.t(), keyword()) :: %{
          temp_offsets: %{optional(integer()) => BufferPlan.size_expr()},
          fa_offsets: %{optional(integer()) => %{optional(atom()) => BufferPlan.size_expr()}},
          fft_offsets: %{
            optional(integer()) => {BufferPlan.size_expr(), BufferPlan.size_expr(), pos_integer()}
          },
          linalg_offsets: %{optional(integer()) => term()},
          conv_offsets: %{optional(integer()) => %{optional(atom()) => BufferPlan.size_expr()}},
          fp8_offsets: %{optional(integer()) => %{optional(atom()) => BufferPlan.size_expr()}},
          quant_offsets: %{optional(integer()) => %{optional(atom()) => BufferPlan.size_expr()}},
          scatter_offsets: %{optional(integer()) => BufferPlan.size_expr()},
          sort_offsets: %{optional(integer()) => %{optional(atom()) => BufferPlan.size_expr()}},
          dot_offsets: %{optional(integer()) => %{optional(atom()) => BufferPlan.size_expr()}},
          while_swap_offsets: %{optional({integer(), integer()}) => BufferPlan.size_expr()},
          alias_map: %{optional(integer()) => integer()},
          moe_sort_plan: %{optional(integer()) => map()},
          total_bytes: BufferPlan.size_expr()
        }
  def scratch_layout(%Graph{} = graph, opts \\ []) do
    policy = HardwarePolicy.resolve(opts)
    scratch_layout_for_policy(graph, policy)
  end

  defp scratch_layout_for_policy(%Graph{} = graph, %HardwarePolicy{} = policy) do
    apple_fb? = policy.apple_fb?
    apple_m5_mma? = policy.apple_m5_mma?
    cuda_sm80_mma? = policy.cuda_sm80_mma?
    apple_gpu? = policy.apple_gpu?
    allow_tf32? = policy.allow_tf32?

    full_alias_map = BufferPlan.collect_alias_map(graph.stages)
    moe_sort_plan = Quant.build_moe_sort_plan(graph, apple_m5_mma?, cuda_sm80_mma?)

    extra_stage_fn = fn stage, idx ->
      Attention.collect_stage_fa_intervals(stage, idx, apple_fb?, apple_m5_mma?, apple_gpu?) ++
        FFT.collect_stage_fft_intervals(stage, idx) ++
        Linalg.collect_stage_linalg_intervals(stage, idx) ++
        Conv.collect_stage_conv_intervals(stage, idx, apple_fb?, allow_tf32?) ++
        MatMul.collect_stage_fp8_intervals(stage, idx) ++
        Quant.collect_stage_quant_intervals(stage, idx, policy, moe_sort_plan) ++
        Indexing.collect_stage_scatter_intervals(stage, idx) ++
        Sort.collect_stage_sort_intervals(stage, idx) ++
        MatMul.collect_stage_dot_intervals(stage, idx)
    end

    extra_while_fn = fn st, _idx ->
      st
      |> BufferPlan.while_war_conflicts(full_alias_map)
      |> Enum.flat_map(fn src_id ->
        node = Map.fetch!(graph.nodes, src_id)
        size = Types.shape_size(node.shape)

        if SymDim.static_eq?(size, 0) do
          []
        else
          raw_bytes = SymDim.mul(SymDim.max_one(size), Types.byte_width(node.type))
          bytes = BufferPlan.size_align(raw_bytes, 256)
          [{{:while_swap, st.id, src_id}, 0, 0, bytes}]
        end
      end)
    end

    output_ids = Enum.map(graph.outputs, & &1.node_id)

    spec =
      BufferPlan.build_region_spec(
        graph.stages,
        graph.temp_buffers,
        output_ids,
        256,
        alias_map: full_alias_map,
        stage_reads_fn: &StageSpec.reads/1,
        stage_writes_fn: &StageSpec.writes/1,
        extra_stage_intervals_fn: extra_stage_fn,
        extra_while_state_fn: extra_while_fn
      )

    {offsets_map, total_bytes} = BufferPlan.plan_hierarchical(spec, 256)

    temp_offsets =
      for {{:temp, nid}, off} <- offsets_map, into: %{} do
        {nid, off}
      end

    fa_offsets =
      for {{:fa, sid, tag}, off} <- offsets_map, reduce: %{} do
        acc -> Map.update(acc, sid, %{tag => off}, &Map.put(&1, tag, off))
      end

    fft_map =
      for {{:fft, sid, tag}, off} <- offsets_map, into: %{} do
        {{sid, tag}, off}
      end

    fft_offsets =
      Graph.all_stages(graph)
      |> Enum.flat_map(fn
        {:fft, st} ->
          if FFT.gpu_bluestein_fft?(st) do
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
      for {{:linalg, sid, tag}, off} <- offsets_map, into: %{} do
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
          if not SymDim.static_eq?(st.size, 0) and not Linalg.gpu_det_small?(st) do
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
      for {{:conv, sid, tag}, off} <- offsets_map, reduce: %{} do
        acc -> Map.update(acc, sid, %{tag => off}, &Map.put(&1, tag, off))
      end

    fp8_offsets =
      for {{:fp8, sid, tag}, off} <- offsets_map, reduce: %{} do
        acc -> Map.update(acc, sid, %{tag => off}, &Map.put(&1, tag, off))
      end

    quant_offsets =
      for {{:quant, sid, tag}, off} <- offsets_map, reduce: %{} do
        acc -> Map.update(acc, sid, %{tag => off}, &Map.put(&1, tag, off))
      end

    scatter_offsets =
      for {{:scatter, sid, :acc}, off} <- offsets_map, into: %{} do
        {sid, off}
      end

    sort_offsets =
      for {{:sort, sid, tag}, off} <- offsets_map, reduce: %{} do
        acc -> Map.update(acc, sid, %{tag => off}, &Map.put(&1, tag, off))
      end

    dot_offsets =
      for {{:dot, sid, tag}, off} <- offsets_map, reduce: %{} do
        acc -> Map.update(acc, sid, %{tag => off}, &Map.put(&1, tag, off))
      end

    while_swap_offsets =
      for {{:while_swap, sid, src_id}, off} <- offsets_map, into: %{} do
        {{sid, src_id}, off}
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
      while_swap_offsets: while_swap_offsets,
      alias_map: full_alias_map,
      moe_sort_plan: moe_sort_plan,
      total_bytes: total_bytes
    }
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
        Reduce.block_parallel_reduce?(st)

      {:arg_reduce, st} ->
        Reduce.block_parallel_arg_reduce?(st)

      {:fft, st} ->
        FFT.static_pow2_smem_fft?(st)

      {:sort, st} ->
        match?(
          {kind, _} when kind in [:smem_bitonic, :global_bitonic],
          Sort.gpu_sort_strategy(st)
        )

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
        not Linalg.gpu_det_small?(st)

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

  defp flash_attention_stage_ids(graph) do
    Graph.all_stages(graph)
    |> Enum.flat_map(fn
      {:flash_attention, st} -> [st.id]
      _ -> []
    end)
    |> Enum.uniq()
  end

  ## Stage Kernel Emitters

  defp emit_stage_kernel({:fused_elem, st}, all_nodes, _scratch, _cg_ctx) do
    cond do
      SymDim.static_eq?(st.size, 0) ->
        {"", ""}

      st.simd? and SymDim.divisible_by?(st.size, @vec_width) and
          (not SymDim.static_int?(st.size) or SymDim.static_gte?(st.size, @vec_width)) ->
        Elementwise.emit_fused_elem_vec4(st, all_nodes)

      true ->
        Elementwise.emit_fused_elem_scalar(st, all_nodes)
    end
  end

  defp emit_stage_kernel({:view_alias, st}, _all_nodes, _scratch, _cg_ctx) do
    dt = Types.buffer_dtype(st.type)
    cnt = BufferPlan.to_mojo_int(Types.buffer_elem_count(SymDim.max_one(st.size), st.type))
    elem_off = Map.get(st, :elem_offset, 0)

    ptr_expr =
      if SymDim.static_eq?(elem_off, 0) do
        "d_#{st.src}.unsafe_ptr()"
      else
        buf_off = BufferPlan.to_mojo_int(Types.buffer_elem_count(elem_off, st.type))
        "d_#{st.src}.unsafe_ptr().unsafe_offset(#{buf_off})"
      end

    launch =
      "        var d_#{st.out_node} = DeviceBuffer[#{dt}](ctx[], #{ptr_expr}, #{cnt}, owning=False)"

    {"", launch}
  end

  defp emit_stage_kernel({:rms_norm, st}, _all_nodes, _scratch, _cg_ctx) do
    Norm.emit_gpu_rms_norm(st)
  end

  defp emit_stage_kernel({:layer_norm, st}, all_nodes, _scratch, _cg_ctx) do
    Norm.emit_gpu_layer_norm(st, all_nodes)
  end

  defp emit_stage_kernel({:cross_entropy_soft, st}, _all_nodes, _scratch, _cg_ctx) do
    Norm.emit_gpu_cross_entropy_soft(st)
  end

  defp emit_stage_kernel({:cross_entropy_idx, st}, _all_nodes, _scratch, _cg_ctx) do
    Norm.emit_gpu_cross_entropy_idx(st)
  end

  defp emit_stage_kernel({:rope, st}, _all_nodes, _scratch, _cg_ctx) do
    RopeQKV.emit_gpu_rope(st)
  end

  defp emit_stage_kernel({:qkv_post, st}, _all_nodes, _scratch, _cg_ctx) do
    RopeQKV.emit_gpu_qkv_post(st)
  end

  defp emit_stage_kernel({:split_elem, st}, all_nodes, _scratch, _cg_ctx) do
    Elementwise.emit_gpu_split_elem(st, all_nodes)
  end

  defp emit_stage_kernel({:softmax, st}, _all_nodes, _scratch, _cg_ctx) do
    Norm.emit_gpu_softmax(st)
  end

  defp emit_stage_kernel({:flash_attention, st}, _all_nodes, scratch, cg_ctx) do
    Attention.emit_gpu_flash_attention(st, scratch, cg_ctx)
  end

  defp emit_stage_kernel({:reduce, st}, all_nodes, _scratch, _cg_ctx) do
    in_dims = Tuple.to_list(st.input_shape)
    red_size = st.axes |> Enum.map(&Enum.at(in_dims, &1)) |> Enum.reduce(1, &SymDim.mul(&2, &1))

    cond do
      SymDim.static_eq?(st.size, 0) ->
        {"", ""}

      SymDim.static_eq?(red_size, 0) ->
        Reduce.emit_gpu_reduce_empty(st, all_nodes)

      Reduce.block_parallel_reduce?(st) ->
        Reduce.emit_gpu_reduce_block(st, all_nodes)

      true ->
        Reduce.emit_gpu_reduce_scalar(st, all_nodes)
    end
  end

  defp emit_stage_kernel({:arg_reduce, st}, _all_nodes, _scratch, _cg_ctx) do
    if SymDim.static_eq?(st.size, 0), do: {"", ""}, else: Reduce.emit_gpu_arg_reduce(st)
  end

  defp emit_stage_kernel({:custom_reduce, st}, _all_nodes, _scratch, _cg_ctx) do
    if SymDim.static_eq?(st.size, 0), do: {"", ""}, else: Reduce.emit_gpu_custom_reduce(st)
  end

  defp emit_stage_kernel({:window_reduce, st}, _all_nodes, _scratch, _cg_ctx) do
    if SymDim.static_eq?(st.size, 0), do: {"", ""}, else: Reduce.emit_gpu_window_reduce(st)
  end

  defp emit_stage_kernel({:custom_window_reduce, st}, _all_nodes, _scratch, _cg_ctx) do
    if SymDim.static_eq?(st.size, 0), do: {"", ""}, else: Reduce.emit_gpu_custom_window_reduce(st)
  end

  defp emit_stage_kernel({:window_scatter, st}, _all_nodes, scratch, _cg_ctx) do
    if SymDim.static_eq?(st.size, 0),
      do: {"", ""},
      else: Reduce.emit_gpu_window_scatter(st, scratch)
  end

  defp emit_stage_kernel({:sort, st}, _all_nodes, scratch, _cg_ctx) do
    if SymDim.static_eq?(st.size, 0), do: {"", ""}, else: Sort.emit_gpu_sort(st, scratch)
  end

  defp emit_stage_kernel({:cumulative_scan, st}, _all_nodes, _scratch, _cg_ctx) do
    if SymDim.static_eq?(st.size, 0), do: {"", ""}, else: Sort.emit_gpu_cumulative_scan(st)
  end

  defp emit_stage_kernel({:conv, st}, _all_nodes, scratch, cg_ctx) do
    if SymDim.static_eq?(st.size, 0), do: {"", ""}, else: Conv.emit_gpu_conv(st, scratch, cg_ctx)
  end

  defp emit_stage_kernel({:triangular_solve, st}, _all_nodes, _scratch, _cg_ctx) do
    if SymDim.static_eq?(st.size, 0), do: {"", ""}, else: Linalg.emit_gpu_triangular_solve(st)
  end

  defp emit_stage_kernel({:fft, st}, _all_nodes, scratch, _cg_ctx) do
    if SymDim.static_eq?(st.size, 0), do: {"", ""}, else: FFT.emit_gpu_fft(st, scratch)
  end

  defp emit_stage_kernel({:eigh, st}, _all_nodes, scratch, _cg_ctx) do
    if SymDim.static_eq?(st.size, 0), do: {"", ""}, else: Linalg.emit_gpu_eigh(st, scratch)
  end

  defp emit_stage_kernel({:svd, st}, _all_nodes, scratch, _cg_ctx) do
    if SymDim.static_eq?(st.size, 0), do: {"", ""}, else: Linalg.emit_gpu_svd(st, scratch)
  end

  defp emit_stage_kernel({:cholesky, st}, _all_nodes, scratch, _cg_ctx) do
    if SymDim.static_eq?(st.size, 0), do: {"", ""}, else: Linalg.emit_gpu_cholesky(st, scratch)
  end

  defp emit_stage_kernel({:lu, st}, _all_nodes, scratch, _cg_ctx) do
    if SymDim.static_eq?(st.size, 0), do: {"", ""}, else: Linalg.emit_gpu_lu(st, scratch)
  end

  defp emit_stage_kernel({:solve, st}, _all_nodes, scratch, _cg_ctx) do
    if SymDim.static_eq?(st.size, 0), do: {"", ""}, else: Linalg.emit_gpu_solve(st, scratch)
  end

  defp emit_stage_kernel({:determinant, st}, _all_nodes, scratch, _cg_ctx) do
    if SymDim.static_eq?(st.size, 0), do: {"", ""}, else: Linalg.emit_gpu_determinant(st, scratch)
  end

  defp emit_stage_kernel({:qr, st}, _all_nodes, scratch, _cg_ctx) do
    if SymDim.static_eq?(st.size, 0), do: {"", ""}, else: Linalg.emit_gpu_qr(st, scratch)
  end

  defp emit_stage_kernel({:top_k, st}, _all_nodes, _scratch, _cg_ctx) do
    if SymDim.static_eq?(st.size, 0), do: {"", ""}, else: Quant.emit_gpu_top_k(st)
  end

  defp emit_stage_kernel({:weighted_combine, st}, _all_nodes, _scratch, _cg_ctx) do
    if SymDim.static_eq?(st.size, 0), do: {"", ""}, else: Quant.emit_gpu_weighted_combine(st)
  end

  defp emit_stage_kernel({:quant_quantize, st}, _all_nodes, _scratch, _cg_ctx) do
    if SymDim.static_eq?(st.size, 0), do: {"", ""}, else: Quant.emit_gpu_quant_quantize(st)
  end

  defp emit_stage_kernel({:quant_dequantize, st}, _all_nodes, _scratch, _cg_ctx) do
    if SymDim.static_eq?(st.size, 0), do: {"", ""}, else: Quant.emit_gpu_quant_dequantize(st)
  end

  defp emit_stage_kernel({:quant_matmul, st}, _all_nodes, scratch, cg_ctx) do
    if SymDim.static_eq?(st.size, 0),
      do: {"", ""},
      else: Quant.emit_gpu_quant_matmul(st, scratch, cg_ctx)
  end

  defp emit_stage_kernel({:gather_quant_matmul, st}, _all_nodes, scratch, cg_ctx) do
    if SymDim.static_eq?(st.size, 0),
      do: {"", ""},
      else: Quant.emit_gpu_gather_quant_matmul(st, scratch, cg_ctx)
  end

  defp emit_stage_kernel({:dot, st}, _all_nodes, scratch, cg_ctx) do
    cond do
      SymDim.static_eq?(st.size, 0) ->
        {"", ""}

      MatMul.small_n_mixed_f32_gemm?(st) ->
        MatMul.emit_gpu_small_n_gemm(st, cg_ctx)

      true ->
        case MatMul.classify_float_dot(st) do
          {:gemm_2d, plan} ->
            MatMul.emit_linalg_gemm_2d(st, plan, scratch, cg_ctx)

          {:gemm_batched, plan} ->
            MatMul.emit_linalg_batched_gemm(st, plan, scratch, cg_ctx)

          :general ->
            cond do
              MatMul.simple_fp8_gemm?(st) ->
                MatMul.emit_gpu_fp8_gemm_2d(st, scratch, cg_ctx)

              MatMul.batched_fp8_gemm?(st) ->
                MatMul.emit_gpu_fp8_batched_gemm(st, scratch, cg_ctx)

              MatMul.simple_gemm?(st) ->
                MatMul.emit_gpu_gemm_2d_fallback(st)

              MatMul.batched_gemm?(st) ->
                MatMul.emit_gpu_batched_gemm_fallback(st)

              true ->
                MatMul.emit_gpu_general_dot(st)
            end
        end
    end
  end

  defp emit_stage_kernel({:dot_fused, st}, all_nodes, _scratch, cg_ctx) do
    MatMul.emit_linalg_gemm_2d_fused(st, all_nodes, cg_ctx)
  end

  defp emit_stage_kernel({:transpose, st}, _all_nodes, _scratch, _cg_ctx) do
    Indexing.emit_gpu_transpose(st)
  end

  defp emit_stage_kernel({:slice, st}, _all_nodes, _scratch, _cg_ctx) do
    if SymDim.static_eq?(st.size, 0), do: {"", ""}, else: Indexing.emit_gpu_slice(st)
  end

  defp emit_stage_kernel({:put_slice, st}, _all_nodes, _scratch, _cg_ctx) do
    if SymDim.static_eq?(st.size, 0), do: {"", ""}, else: Indexing.emit_gpu_put_slice(st)
  end

  defp emit_stage_kernel({:reverse, st}, _all_nodes, _scratch, _cg_ctx) do
    if SymDim.static_eq?(st.size, 0), do: {"", ""}, else: Indexing.emit_gpu_reverse(st)
  end

  defp emit_stage_kernel({:pad, st}, _all_nodes, _scratch, _cg_ctx) do
    if SymDim.static_eq?(st.size, 0), do: {"", ""}, else: Indexing.emit_gpu_pad(st)
  end

  defp emit_stage_kernel({:gather, st}, _all_nodes, _scratch, _cg_ctx) do
    if SymDim.static_eq?(st.size, 0), do: {"", ""}, else: Indexing.emit_gpu_gather(st)
  end

  defp emit_stage_kernel({:indexed_scatter, st}, _all_nodes, scratch, _cg_ctx) do
    if SymDim.static_eq?(st.size, 0),
      do: {"", ""},
      else: Indexing.emit_gpu_indexed_scatter(st, scratch)
  end

  defp emit_stage_kernel({:concatenate, st}, _all_nodes, _scratch, _cg_ctx) do
    Indexing.emit_gpu_concatenate(st)
  end

  defp emit_stage_kernel({:cond, st}, all_nodes, scratch, cg_ctx) do
    emit_gpu_cond(st, all_nodes, scratch, cg_ctx)
  end

  defp emit_stage_kernel({:while, st}, all_nodes, scratch, cg_ctx) do
    emit_gpu_while(st, all_nodes, scratch, cg_ctx)
  end

  defp emit_stage_kernel({:custom_kernel, st}, all_nodes, _scratch, cg_ctx) do
    Custom.emit_gpu_custom_kernel(st, all_nodes, cg_ctx)
  end

  ## GPU Control Flow (:cond and :while)

  defp emit_gpu_cond(st, all_nodes, scratch, cg_ctx) do
    {kernels, launch} =
      emit_gpu_cond_chain(st.clauses, st.else_sub, st.outputs, all_nodes, scratch, cg_ctx, 0)

    {Dedup.flatten_gpu_kernel_defs(kernels), launch}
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

    alias_map = Map.fetch!(scratch, :alias_map)
    swap_offsets = Map.fetch!(scratch, :while_swap_offsets)

    war_srcs =
      st
      |> BufferPlan.while_war_conflicts(alias_map)
      |> Enum.reject(fn src_id ->
        node = Map.fetch!(all_nodes, src_id)
        SymDim.static_eq?(Types.shape_size(node.shape), 0)
      end)

    war_set = MapSet.new(war_srcs)

    stage_decls =
      Enum.map(war_srcs, fn src_id ->
        node = Map.fetch!(all_nodes, src_id)
        size = Types.shape_size(node.shape)
        dt = Types.buffer_dtype(node.type)
        sc = Types.buffer_scalar(node.type)
        cnt = BufferPlan.to_mojo_int(Types.buffer_elem_count(SymDim.max_one(size), node.type))
        off = BufferPlan.to_mojo_int(Map.fetch!(swap_offsets, {st.id, src_id}))
        buf = "_wswap_#{st.id}_#{src_id}"

        decl =
          "        var #{buf} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{off}).unsafe_bitcast[#{sc}](), #{cnt}, owning=False)"

        copy = emit_gpu_d2d_copy_vars("d_#{src_id}", buf, size)
        decl <> "\n" <> copy
      end)

    step_copy_lines =
      Enum.zip(st.body_sub.output_ids, st.state_ids)
      |> Enum.map(fn {bout_id, sid} ->
        node = Map.fetch!(all_nodes, sid)
        size = Types.shape_size(node.shape)

        cond do
          bout_id == sid ->
            ""

          MapSet.member?(war_set, bout_id) ->
            emit_gpu_d2d_copy_vars("_wswap_#{st.id}_#{bout_id}", "d_#{sid}", size)

          true ->
            emit_gpu_d2d_copy(bout_id, sid, size)
        end
      end)

    step_copies =
      (stage_decls ++ step_copy_lines)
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

    kernels = Dedup.flatten_gpu_kernel_defs(ck_list ++ bk_list)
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
    emit_gpu_d2d_copy_vars("d_#{src_id}", "d_#{dst_id}", size)
  end

  defp emit_gpu_d2d_copy_vars(same, same, _size), do: ""

  defp emit_gpu_d2d_copy_vars(src_var, dst_var, size) do
    if SymDim.static_eq?(size, 0) do
      ""
    else
      "        #{dst_var}.enqueue_copy_from(#{src_var})"
      |> guard_launch([size])
    end
  end
end
