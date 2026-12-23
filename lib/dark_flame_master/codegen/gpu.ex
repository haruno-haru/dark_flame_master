defmodule DarkFlameMaster.Codegen.GPU do
  @moduledoc false

  alias DarkFlameMaster.{BufferPlan, CustomKernel, Graph, HardwarePolicy, SymDim, Types}

  alias DarkFlameMaster.Codegen.GPU.{
    Conv,
    CudaGraph,
    Dedup,
    Elementwise,
    Indexing,
    LibAttention,
    LibCore,
    LibMoE,
    LibQuant,
    Lifecycle,
    Reduce,
    Sort
  }

  import DarkFlameMaster.Codegen.GPU.Common
  alias DarkFlameMaster.Codegen.Ops
  alias DarkFlameMaster.Graph.StageSpec

  import DarkFlameMaster.Codegen.GPU.LibCore,
    only: [arch_is_apple_expr: 0, arch_is_nvidia_expr: 0]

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
    moe_sort_plan = build_moe_sort_plan(graph, apple_m5_mma?, cuda_sm80_mma?)

    extra_stage_fn = fn stage, idx ->
      collect_stage_fa_intervals(stage, idx, apple_fb?, apple_m5_mma?, apple_gpu?) ++
        collect_stage_fft_intervals(stage, idx) ++
        collect_stage_linalg_intervals(stage, idx) ++
        Conv.collect_stage_conv_intervals(stage, idx, apple_fb?, allow_tf32?) ++
        collect_stage_fp8_intervals(stage, idx) ++
        collect_stage_quant_intervals(stage, idx, policy, moe_sort_plan) ++
        Indexing.collect_stage_scatter_intervals(stage, idx) ++
        Sort.collect_stage_sort_intervals(stage, idx) ++
        collect_stage_dot_intervals(stage, idx)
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

  defp collect_stage_fa_intervals(
         {:flash_attention, st},
         idx,
         apple_fb?,
         apple_m5_mma?,
         apple_gpu?
       ) do
    bw = Types.byte_width(st.type)
    b = Map.get(st, :batch, 1)
    h_kv = Map.get(st, :kv_heads, st.heads)
    s_kv = Map.get(st, :kv_seq, st.seq)

    cond do
      use_flash_decode?(st) ->
        gqa_grouped? = use_flash_decode_gqa?(st, apple_gpu?)

        if flash_decode_single_split?(st, apple_gpu?, gqa_grouped?) do
          []
        else
          rows = SymDim.mul(SymDim.mul(b, st.heads), st.seq)
          max_splits = flash_decode_max_splits(st, apple_gpu?, gqa_grouped?)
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

      true ->
        prefill_intervals =
          cond do
            apple_fb? ->
              bh = SymDim.mul(b, st.heads)
              bhkv = SymDim.mul(b, h_kv)
              hss_size = SymDim.mul(SymDim.mul(bh, st.seq), s_kv)
              hss_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(hss_size), bw), 256)
              qo_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(st.size), bw), 256)
              kv_size = SymDim.mul(SymDim.mul(bhkv, s_kv), st.head_dim)
              kv_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(kv_size), bw), 256)

              qkv_intervals =
                [
                  if(fa_bshd_layout?(st.q_layout), do: {{:fa, st.id, :q}, idx, idx, qo_bytes}),
                  if(fa_bshd_layout?(st.k_layout), do: {{:fa, st.id, :k}, idx, idx, kv_bytes}),
                  if(fa_bshd_layout?(st.v_layout), do: {{:fa, st.id, :v}, idx, idx, kv_bytes}),
                  if(fa_bshd_layout?(st.o_layout), do: {{:fa, st.id, :o}, idx, idx, qo_bytes})
                ]
                |> Enum.reject(&is_nil/1)

              qkv_intervals ++
                [
                  {{:fa, st.id, :scores}, idx, idx, hss_bytes},
                  {{:fa, st.id, :probs}, idx, idx, hss_bytes}
                ]

            use_apple_m5_flash_prefill?(st, apple_m5_mma?) ->
              []

            true ->
              qo_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(st.size), bw), 256)
              bhkv = SymDim.mul(b, h_kv)
              kv_size = SymDim.mul(SymDim.mul(bhkv, s_kv), st.head_dim)
              kv_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(kv_size), bw), 256)

              [
                if(not fa_bshd_layout?(st.q_layout), do: {{:fa, st.id, :q}, idx, idx, qo_bytes}),
                if(not fa_bshd_layout?(st.k_layout), do: {{:fa, st.id, :k}, idx, idx, kv_bytes}),
                if(not fa_bshd_layout?(st.v_layout), do: {{:fa, st.id, :v}, idx, idx, kv_bytes}),
                if(not fa_bshd_layout?(st.o_layout), do: {{:fa, st.id, :o}, idx, idx, qo_bytes})
              ]
              |> Enum.reject(&is_nil/1)
          end

        # Workaround for NVIDIA FA2 split-K dynamic s_q decode bug (#7324):
        # https://github.com/modular/modular/issues/7324
        # Size split-K decode scratch for s_q <= 8 so dynamic decode uses FlashDecode.
        dyn_decode_intervals =
          if dynamic_flash_decode_guard?(st, apple_fb?, apple_m5_mma?) and
               not flash_decode_single_split?(st, apple_gpu?, false) do
            decode_rows = SymDim.mul(SymDim.mul(b, st.heads), 8)
            max_splits = flash_decode_max_splits(st, apple_gpu?, false)
            slots = SymDim.mul(decode_rows, max_splits)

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
          else
            []
          end

        prefill_intervals ++ dyn_decode_intervals
    end
  end

  defp collect_stage_fa_intervals(_stage, _idx, _apple_fb?, _apple_m5_mma?, _apple_gpu?), do: []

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

  defp collect_stage_dot_intervals(_stage, _idx), do: []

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

  defp collect_stage_fft_intervals(_stage, _idx), do: []

  defp decode_min_vec(d) when is_integer(d) do
    cond do
      d <= 32 -> 1
      d <= 64 -> 2
      d <= 128 -> 4
      true -> 8
    end
  end

  defp flash_decode_d_eligible?(st) do
    d = st.head_dim
    is_integer(d) and d >= 8 and d <= 256 and rem(d, decode_min_vec(d)) == 0
  end

  defp use_flash_decode?(st) do
    Map.get(st, :mask_kind) == :kv_mask or
      (SymDim.static_int?(st.seq) and st.seq >= 1 and st.seq <= 8 and
         flash_decode_d_eligible?(st))
  end

  # Workaround for NVIDIA FA2 split-K decode applying exp() to log2-domain qk_max:
  # https://github.com/modular/modular/issues/7324
  defp dynamic_flash_decode_guard?(st, apple_fb?, apple_m5_mma?) do
    not apple_fb? and not use_apple_m5_flash_prefill?(st, apple_m5_mma?) and
      not use_flash_decode?(st) and not SymDim.static_int?(st.seq) and
      flash_decode_d_eligible?(st)
  end

  # Workaround for Apple Metal flash_attention leaking masked V mean on fully-masked rows:
  # https://github.com/modular/modular/issues/8134
  defp apple_masked_fa_guard?(st) do
    st.mask_kind == :bias_mask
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
        Reduce.block_parallel_reduce?(st)

      {:arg_reduce, st} ->
        Reduce.block_parallel_arg_reduce?(st)

      {:fft, st} ->
        static_pow2_smem_fft?(st)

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
    Elementwise.emit_gpu_split_elem(st, all_nodes)
  end

  defp emit_stage_kernel({:softmax, st}, _all_nodes, _scratch, _cg_ctx) do
    emit_gpu_softmax(st)
  end

  defp emit_stage_kernel({:flash_attention, st}, _all_nodes, scratch, cg_ctx) do
    emit_gpu_flash_attention(st, scratch, cg_ctx)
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
    emit_gpu_custom_kernel(st, all_nodes, cg_ctx)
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
    m_s = BufferPlan.to_mojo_int(m)
    n_s = BufferPlan.to_mojo_int(n_cols)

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
      if b_is_2d?, do: BufferPlan.to_mojo_int(SymDim.mul(m, n_cols)), else: m_s

    b_load = Types.to_compute("b_b[unsafe_offset=#{bx_off.("_i")}]", st.type)
    a_ij = Types.to_compute("b_a[unsafe_offset=#{a_off.("_i", "_j")}]", st.type)
    x_j = Types.to_compute("b_out[unsafe_offset=#{bx_off.("_j")}]", st.type)
    a_ii = Types.to_compute("b_a[unsafe_offset=#{a_off.("_i", "_i")}]", st.type)
    x_i = Types.from_compute("_sum / #{a_ii}", st.type)

    body =
      """
          var _bc = Int(block_idx.x * block_dim.x + thread_idx.x)
          if _bc < #{BufferPlan.to_mojo_int(total_cols)}:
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

    grid = BufferPlan.to_mojo_int(SymDim.ceil_div(total_cols, @block_1d))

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
        if SymDim.static_eq?(s, 1), do: c, else: "(#{c}) * #{BufferPlan.to_mojo_int(s)}"
      end)

    out_base_terms =
      other_axes
      |> Enum.with_index()
      |> Enum.map(fn {ax, pos} ->
        c = Ops.coord_expr("_s", pos, other_dims, other_strides)
        s = Enum.at(out_strides, ax)
        if SymDim.static_eq?(s, 1), do: c, else: "(#{c}) * #{BufferPlan.to_mojo_int(s)}"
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
          if _s < #{BufferPlan.to_mojo_int(idx.outer_size)}:
              var _in_base = #{idx.in_base_expr}
              var _out_base = #{idx.out_base_expr}
              var _v = #{in_val} if #{BufferPlan.to_mojo_int(idx.in_axis_len)} > 0 else #{zero_c}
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

    grid = BufferPlan.to_mojo_int(SymDim.ceil_div(idx.outer_size, @block_1d))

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

    in_stride_e = BufferPlan.to_mojo_int(idx.in_stride)
    out_stride_e = BufferPlan.to_mojo_int(idx.out_stride)
    in_len_e = BufferPlan.to_mojo_int(idx.in_axis_len)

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
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{BufferPlan.to_mojo_int(idx.outer_size)}, block_dim=#{tpb})"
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

    in_stride_e = BufferPlan.to_mojo_int(idx.in_stride)
    out_stride_e = BufferPlan.to_mojo_int(idx.out_stride)
    in_len_e = BufferPlan.to_mojo_int(idx.in_axis_len)
    total_e = BufferPlan.to_mojo_int(st.size)
    total_bf = SymDim.mul(idx.outer_size, half_n)
    total_bf_e = BufferPlan.to_mojo_int(total_bf)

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

    grid_all = BufferPlan.to_mojo_int(SymDim.ceil_div(st.size, @block_1d))
    grid_bf = BufferPlan.to_mojo_int(SymDim.ceil_div(total_bf, @block_1d))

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

    in_stride_e = BufferPlan.to_mojo_int(idx.in_stride)
    out_stride_e = BufferPlan.to_mojo_int(idx.out_stride)
    in_len_e = BufferPlan.to_mojo_int(idx.in_axis_len)
    outer_e = BufferPlan.to_mojo_int(idx.outer_size)
    a_elems = SymDim.mul(idx.outer_size, m)
    a_elems_e = BufferPlan.to_mojo_int(a_elems)
    a_buf_cnt = BufferPlan.to_mojo_int(Types.buffer_elem_count(SymDim.max_one(a_elems), st.type))
    b_buf_cnt = BufferPlan.to_mojo_int(Types.buffer_elem_count(m, st.type))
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
          if _t < #{BufferPlan.to_mojo_int(st.size)}:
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

    grid_b = BufferPlan.to_mojo_int(SymDim.ceil_div(m, @block_1d))
    grid_b_bf = BufferPlan.to_mojo_int(SymDim.ceil_div(half_m, @block_1d))
    grid_a = BufferPlan.to_mojo_int(SymDim.ceil_div(a_elems, @block_1d))
    grid_a_bf = BufferPlan.to_mojo_int(SymDim.ceil_div(total_bf_a, @block_1d))
    grid_fin = BufferPlan.to_mojo_int(SymDim.ceil_div(st.size, @block_1d))

    launch =
      """
              var _ffta_#{st.id} = DeviceBuffer[#{buf_dt}](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(a_off)}).unsafe_bitcast[#{buf_sc}](), #{a_buf_cnt}, owning=False)
              var _fftb_#{st.id} = DeviceBuffer[#{buf_dt}](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(b_off)}).unsafe_bitcast[#{buf_sc}](), #{b_buf_cnt}, owning=False)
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

    n_e = BufferPlan.to_mojo_int(st.fft_length)
    in_len_e = BufferPlan.to_mojo_int(idx.in_axis_len)
    in_stride_e = BufferPlan.to_mojo_int(idx.in_stride)
    out_stride_e = BufferPlan.to_mojo_int(idx.out_stride)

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
        "    if _t < #{BufferPlan.to_mojo_int(st.size)}:",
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

    grid = BufferPlan.to_mojo_int(SymDim.ceil_div(st.size, @block_1d))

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

    n_e = BufferPlan.to_mojo_int(n)
    batches_e = BufferPlan.to_mojo_int(num_batches)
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
                            # Workaround for Mojo ComplexSIMD.norm() overflow on large entries:
                            # https://github.com/modular/modular/issues/7939
                            var _a0 = abs(_apq0.re)
                            var _b0 = abs(_apq0.im)
                            var _r0: #{fsc}
                            if _a0 != _a0 or _b0 != _b0:
                                _r0 = _a0 + _b0
                            else:
                                var _hi0 = max(_a0, _b0)
                                var _lo0 = min(_a0, _b0)
                                _r0 = #{fsc}(0.0) if _hi0 == #{fsc}(0.0) else (_hi0 if (_hi0 - _hi0) != #{fsc}(0.0) else _hi0 * sqrt(#{fsc}(1.0) + (_lo0 / _hi0) * (_lo0 / _hi0)))
                            var _app0 = s_a[unsafe_offset=_m_base + _p * _n + _p].re
                            var _aqq0 = s_a[unsafe_offset=_m_base + _q * _n + _q].re
                            var _abs_app0 = abs(_app0)
                            var _abs_aqq0 = abs(_aqq0)
                            var _thresh0: #{fsc}
                            if _abs_app0 != _abs_app0 or _abs_aqq0 != _abs_aqq0:
                                _thresh0 = _abs_app0 + _abs_aqq0
                            else:
                                var _dmax0 = max(_abs_app0, _abs_aqq0)
                                if _dmax0 == #{fsc}(0.0):
                                    _thresh0 = #{tiny_lit}
                                elif (_dmax0 - _dmax0) != #{fsc}(0.0):
                                    _thresh0 = _dmax0
                                else:
                                    var _dmin0 = min(_abs_app0, _abs_aqq0)
                                    var _sc0 = (#{tiny_lit} * _dmax0) * (#{fsc}(1.0) + _dmin0 / _dmax0)
                                    _thresh0 = _sc0 if _sc0 > #{tiny_lit} else #{tiny_lit}
                            _sflag[unsafe_offset=0] = Int32(0) if (_r0 == #{fsc}(0.0) or _r0 <= _thresh0) else Int32(1)
                        barrier()
                        var _do_rot = _sflag[unsafe_offset=0]
                        barrier()
                        if _do_rot == Int32(0):
                            continue
                        var _apq = s_a[unsafe_offset=_m_base + _p * _n + _q]
                        var _aa = abs(_apq.re)
                        var _bb = abs(_apq.im)
                        var _r: #{fsc}
                        if _aa != _aa or _bb != _bb:
                            _r = _aa + _bb
                        else:
                            var _hi = max(_aa, _bb)
                            var _lo = min(_aa, _bb)
                            _r = #{fsc}(0.0) if _hi == #{fsc}(0.0) else (_hi if (_hi - _hi) != #{fsc}(0.0) else _hi * sqrt(#{fsc}(1.0) + (_lo / _hi) * (_lo / _hi)))
                        var _app = s_a[unsafe_offset=_m_base + _p * _n + _p].re
                        var _aqq = s_a[unsafe_offset=_m_base + _q * _n + _q].re
                        _changed = True
                        var _u_re = _apq.re / _r
                        var _u_im = _apq.im / _r
                        var _tau = #{fsc}(0.5) * (_aqq / _r - _app / _r)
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
                            var _abs_app0 = abs(_app0)
                            var _abs_aqq0 = abs(_aqq0)
                            var _thresh0: #{fsc}
                            if _abs_app0 != _abs_app0 or _abs_aqq0 != _abs_aqq0:
                                _thresh0 = _abs_app0 + _abs_aqq0
                            else:
                                var _dmax0 = max(_abs_app0, _abs_aqq0)
                                if _dmax0 == #{fsc}(0.0):
                                    _thresh0 = #{tiny_lit}
                                elif (_dmax0 - _dmax0) != #{fsc}(0.0):
                                    _thresh0 = _dmax0
                                else:
                                    var _dmin0 = min(_abs_app0, _abs_aqq0)
                                    var _sc0 = (#{tiny_lit} * _dmax0) * (#{fsc}(1.0) + _dmin0 / _dmax0)
                                    _thresh0 = _sc0 if _sc0 > #{tiny_lit} else #{tiny_lit}
                            _sflag[unsafe_offset=0] = Int32(0) if (_abs_apq0 == #{fsc}(0.0) or _abs_apq0 <= _thresh0) else Int32(1)
                        barrier()
                        var _do_rot = _sflag[unsafe_offset=0]
                        barrier()
                        if _do_rot == Int32(0):
                            continue
                        var _apq = s_a[unsafe_offset=_m_base + _p * _n + _q]
                        var _app = s_a[unsafe_offset=_m_base + _p * _n + _p]
                        var _aqq = s_a[unsafe_offset=_m_base + _q * _n + _q]
                        _changed = True
                        var _tau = #{fsc}(0.5) * (_aqq / _apq - _app / _apq)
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
    mat_cnt = BufferPlan.to_mojo_int(Types.buffer_elem_count(SymDim.max_one(nn), work_type))
    w_cnt = BufferPlan.to_mojo_int(SymDim.max_one(wn))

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
              var _da_#{st.id} = DeviceBuffer[#{work_dt}](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(a_off)}).unsafe_bitcast[#{work_bsc}](), #{mat_cnt}, owning=False)
              var _dv_#{st.id} = DeviceBuffer[#{work_dt}](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(v_off)}).unsafe_bitcast[#{work_bsc}](), #{mat_cnt}, owning=False)
              var _dw_#{st.id} = DeviceBuffer[#{comp_dt}](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(w_off)}).unsafe_bitcast[#{fsc}](), #{w_cnt}, owning=False)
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

    m_e = BufferPlan.to_mojo_int(m)
    n_e = BufferPlan.to_mojo_int(n)
    batches_e = BufferPlan.to_mojo_int(num_batches)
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
    u_cnt = BufferPlan.to_mojo_int(SymDim.max_one(u_elems))
    v_cnt = BufferPlan.to_mojo_int(SymDim.max_one(v_elems))
    s_cnt = BufferPlan.to_mojo_int(SymDim.max_one(s_elems))
    hw_cnt = BufferPlan.to_mojo_int(SymDim.max_one(hw_elems))

    svd_guard_dims = if st.full_matrices?, do: [num_batches], else: [num_batches, m, n]

    launch =
      """
              var _du_#{st.id} = DeviceBuffer[#{fdt}](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(u_off)}).unsafe_bitcast[#{fsc}](), #{u_cnt}, owning=False)
              var _dv_#{st.id} = DeviceBuffer[#{fdt}](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(v_off)}).unsafe_bitcast[#{fsc}](), #{v_cnt}, owning=False)
              var _ds_#{st.id} = DeviceBuffer[#{fdt}](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(s_off)}).unsafe_bitcast[#{fsc}](), #{s_cnt}, owning=False)
              var _dhw_#{st.id} = DeviceBuffer[#{fdt}](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(hw_off)}).unsafe_bitcast[#{fsc}](), #{hw_cnt}, owning=False)
              var _dht_#{st.id} = DeviceBuffer[#{fdt}](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(ht_off)}).unsafe_bitcast[#{fsc}](), #{s_cnt}, owning=False)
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

    n_e = BufferPlan.to_mojo_int(n)
    batches_e = BufferPlan.to_mojo_int(num_batches)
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

    a_cnt = BufferPlan.to_mojo_int(SymDim.max_one(st.size))

    launch =
      """
              var _dl_#{st.id} = DeviceBuffer[#{fdt}](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(a_off)}).unsafe_bitcast[#{fsc}](), #{a_cnt}, owning=False)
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

    n_e = BufferPlan.to_mojo_int(n)
    batches_e = BufferPlan.to_mojo_int(num_batches)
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

    w_cnt = BufferPlan.to_mojo_int(SymDim.max_one(st.size))
    p_cnt = BufferPlan.to_mojo_int(SymDim.max_one(SymDim.mul(num_batches, n)))

    launch =
      """
              var _dw_#{st.id} = DeviceBuffer[#{fdt}](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(w_off)}).unsafe_bitcast[#{fsc}](), #{w_cnt}, owning=False)
              var _dp_#{st.id} = DeviceBuffer[DType.int32](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(p_off)}).unsafe_bitcast[Int32](), #{p_cnt}, owning=False)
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

    n_e = BufferPlan.to_mojo_int(n)
    k_e = BufferPlan.to_mojo_int(k_cols)
    batches_e = BufferPlan.to_mojo_int(num_batches)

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

    a_cnt = BufferPlan.to_mojo_int(SymDim.max_one(Types.shape_size(st.a_shape)))
    p_cnt = BufferPlan.to_mojo_int(SymDim.max_one(SymDim.mul(num_batches, n)))
    x_cnt = BufferPlan.to_mojo_int(SymDim.max_one(st.size))

    launch =
      """
              var _dw_#{st.id} = DeviceBuffer[#{fdt}](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(w_off)}).unsafe_bitcast[#{fsc}](), #{a_cnt}, owning=False)
              var _dp_#{st.id} = DeviceBuffer[DType.int32](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(p_off)}).unsafe_bitcast[Int32](), #{p_cnt}, owning=False)
              var _dx_#{st.id} = DeviceBuffer[#{fdt}](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(x_off)}).unsafe_bitcast[#{fsc}](), #{x_cnt}, owning=False)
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
    batches_e = BufferPlan.to_mojo_int(num_batches)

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

      grid = BufferPlan.to_mojo_int(SymDim.ceil_div(num_batches, @block_1d))

      launch =
        "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{grid}, block_dim=#{@block_1d})"
        |> guard_launch([num_batches])

      {kernel, launch}
    else
      w_off = Map.fetch!(scratch.linalg_offsets, st.id)
      n_e = BufferPlan.to_mojo_int(n)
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

      w_cnt = BufferPlan.to_mojo_int(SymDim.max_one(Types.shape_size(st.input_shape)))

      launch =
        """
                var _dw_#{st.id} = DeviceBuffer[#{fdt}](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(w_off)}).unsafe_bitcast[#{fsc}](), #{w_cnt}, owning=False)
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

    m_e = BufferPlan.to_mojo_int(m)
    n_e = BufferPlan.to_mojo_int(n)
    batches_e = BufferPlan.to_mojo_int(num_batches)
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
    r_cnt = BufferPlan.to_mojo_int(SymDim.max_one(r_elems))
    q_cnt = BufferPlan.to_mojo_int(SymDim.max_one(q_elems))
    t_cnt = BufferPlan.to_mojo_int(SymDim.max_one(t_elems))

    launch =
      """
              var _dr_#{st.id} = DeviceBuffer[#{fdt}](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(r_off)}).unsafe_bitcast[#{fsc}](), #{r_cnt}, owning=False)
              var _dq_#{st.id} = DeviceBuffer[#{fdt}](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(q_off)}).unsafe_bitcast[#{fsc}](), #{q_cnt}, owning=False)
              var _dt_#{st.id} = DeviceBuffer[#{fdt}](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(t_off)}).unsafe_bitcast[#{fsc}](), #{t_cnt}, owning=False)
              ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{batches_e}, block_dim=#{tpb})
      """
      |> String.trim_trailing()
      |> guard_launch([num_batches, m])

    {kernel, launch}
  end

  ## Fused Block-Parallel GPU RMSNorm / L2Norm & Masked Softmax Kernels

  defp emit_gpu_rms_norm(st) do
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

  defp emit_gpu_layer_norm(st, all_nodes) do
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

  defp emit_gpu_cross_entropy_soft(st) do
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

  defp emit_gpu_cross_entropy_idx(st) do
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
                else: ["((#{coord}) * #{BufferPlan.to_mojo_int(cs_st)})"]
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
    rows_e = BufferPlan.to_mojo_int(st.rows)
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
            td = BufferPlan.to_mojo_int(Enum.at(out_dims, ax))
            sd = BufferPlan.to_mojo_int(Enum.at(slice_dims, ax))
            stride = BufferPlan.to_mojo_int(Enum.at(out_strides, ax))
            max_s = "max(0, #{td} - #{sd})"

            case spec do
              {:static, 0} ->
                []

              {:static, v} ->
                ["min(max(#{BufferPlan.to_mojo_int(v)}, 0), #{max_s}) * #{stride}"]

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

    grid = BufferPlan.to_mojo_int(SymDim.ceil_div(st.rows, 4))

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
    half_e = BufferPlan.to_mojo_int(half)
    dim_e = BufferPlan.to_mojo_int(SymDim.mul(2, half))
    total_pairs = SymDim.mul(st.rows, half)
    total_pairs_e = BufferPlan.to_mojo_int(total_pairs)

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

        grid = BufferPlan.to_mojo_int(SymDim.ceil_div(vec4_vecs, @block_1d))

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

        grid = BufferPlan.to_mojo_int(SymDim.ceil_div(total_pairs, @block_1d))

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
    stride_e = BufferPlan.to_mojo_int(stride)
    off_str = if SymDim.static_eq?(off, 0), do: "", else: " + #{BufferPlan.to_mojo_int(off)}"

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
    q_rows_e = BufferPlan.to_mojo_int(st.q_rows)
    kv_rows_e = BufferPlan.to_mojo_int(st.k_rows)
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
        td = BufferPlan.to_mojo_int(Enum.at(out_dims, ax))
        sd = BufferPlan.to_mojo_int(Enum.at(slice_dims, ax))
        stride = BufferPlan.to_mojo_int(Enum.at(out_strides, ax))
        max_s = "max(0, #{td} - #{sd})"

        case spec do
          {:static, 0} ->
            []

          {:static, v} ->
            ["min(max(#{BufferPlan.to_mojo_int(v)}, 0), #{max_s}) * #{stride}"]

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
    kv_size_e = BufferPlan.to_mojo_int(st.kv_size)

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

    grid = BufferPlan.to_mojo_int(SymDim.ceil_div(total_rows, 4))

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

  defp emit_gpu_softmax(st) do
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

  defp emit_flash_attention_call(st, mask_ctor, scale_lit, b_e, sq_e, skv_e, hq_e, d_e, group_e) do
    fa_call =
      "flash_attention(_fao_#{st.id}, _faq_#{st.id}, _fak_#{st.id}, _fav_#{st.id}, #{mask_ctor}, #{scale_lit}, ctx[])"

    naive_call =
      "mha_gpu_naive(_faq_#{st.id}, _fak_#{st.id}, _fav_#{st.id}, #{mask_ctor}, _fao_#{st.id}, #{scale_lit}, #{b_e}, #{sq_e}, #{skv_e}, #{hq_e}, #{d_e}, #{group_e}, ctx[])"

    fa_exec = wrap_hip_fa_exec(st.id, fa_call)
    naive_exec = wrap_hip_fa_exec(st.id, naive_call)

    base_dispatch =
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

    # Fallback guard for non-decode-eligible head_dim on Apple Metal with :bias_mask (#8134):
    # https://github.com/modular/modular/issues/8134
    if st.mask_kind == :bias_mask and not flash_decode_d_eligible?(st) do
      """
      comptime if #{arch_is_apple_expr()}:
                  #{String.replace(naive_exec, "\n", "\n    ")}
              else:
                  #{String.replace(base_dispatch, "\n", "\n    ")}
      """
      |> String.trim_trailing()
    else
      base_dispatch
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

  defp fa_bshd_layout?(layout), do: layout in [:shd, :bshd]

  defp use_apple_m5_flash_prefill?(st, apple_m5_mma?) do
    apple_m5_mma? and
      not use_flash_decode?(st) and
      st.type in [{:bf, 16}, {:f, 16}, {:f, 32}] and
      st.head_dim in [64, 128] and
      st.mask_kind in [:causal, :none] and
      Map.get(st, :mask) == nil and
      st.k_layout not in [:hds, :bhds]
  end

  defp emit_gpu_flash_attention(st, scratch, cg_ctx) do
    if use_flash_decode?(st) do
      emit_gpu_flash_decode(st, scratch, cg_ctx)
    else
      {prefill_kernel, prefill_launch} =
        cond do
          cg_ctx.apple_fb? ->
            emit_gpu_flash_attention_apple_fb(st, scratch)

          use_apple_m5_flash_prefill?(st, cg_ctx.apple_m5_mma?) ->
            emit_gpu_flash_attention_apple_m5(st)

          true ->
            emit_gpu_flash_attention_max(st, scratch)
        end

      # Workaround for NVIDIA FA2 split-K dynamic s_q decode applying exp() to log2-domain qk_max:
      # https://github.com/modular/modular/issues/7324
      if dynamic_flash_decode_guard?(st, cg_ctx.apple_fb?, cg_ctx.apple_m5_mma?) do
        {_, decode_launch} = emit_gpu_flash_decode(st, scratch, cg_ctx, max_sq_cap: 8)
        sq_e = BufferPlan.to_mojo_int(st.seq)

        launch =
          """
                  if #{sq_e} <= 8:
          #{indent_gpu_block(decode_launch, "    ")}
                  else:
          #{indent_gpu_block(prefill_launch, "    ")}
          """
          |> String.trim_trailing()

        {prefill_kernel, launch}
      else
        {prefill_kernel, prefill_launch}
      end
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

    gx_e = BufferPlan.to_mojo_int(SymDim.ceil_div(s_q, bm))

    gy_e =
      if SymDim.static_int?(bh_groups) do
        Integer.to_string(min(bh_groups, 65_535))
      else
        "min(#{BufferPlan.to_mojo_int(bh_groups)}, 65535)"
      end

    b_e = BufferPlan.to_mojo_int(b)
    sq_e = BufferPlan.to_mojo_int(s_q)
    skv_e = BufferPlan.to_mojo_int(s_kv)
    q_bshd_str = if fa_bshd_layout?(st.q_layout), do: "True", else: "False"
    k_bshd_str = if fa_bshd_layout?(st.k_layout), do: "True", else: "False"
    v_bshd_str = if fa_bshd_layout?(st.v_layout), do: "True", else: "False"
    o_bshd_str = if fa_bshd_layout?(st.o_layout), do: "True", else: "False"
    causal_str = if st.mask_kind == :causal, do: "True", else: "False"

    launch =
      "        ctx[].enqueue_function[_dfm_gpu_flash_prefill_apple_m5[#{dt}, #{d}, #{g_warps}, #{q_bshd_str}, #{k_bshd_str}, #{v_bshd_str}, #{o_bshd_str}, #{causal_str}]](d_#{st.q}, d_#{st.k}, d_#{st.v}, d_#{st.out_node}, Int32(#{b_e}), Int32(#{h_q}), Int32(#{h_kv}), Int32(#{sq_e}), Int32(#{skv_e}), #{scale_lit}, grid_dim=(#{gx_e}, #{gy_e}), block_dim=128)"
      |> guard_launch([b, s_q, s_kv])

    {"", launch}
  end

  defp use_flash_decode_gqa?(st, apple_gpu?) do
    h_q = st.heads
    h_kv = Map.get(st, :kv_heads, h_q)
    s_kv = Map.get(st, :kv_seq, st.seq)
    k_tr? = Map.get(st, :k_layout) in [:hds, :bhds]
    has_bias? = st.mask_kind == :bias_mask and not is_nil(Map.get(st, :mask))

    not apple_gpu? and
      not (SymDim.static_int?(s_kv) and s_kv <= 128) and
      SymDim.static_eq?(st.seq, 1) and
      is_integer(h_q) and is_integer(h_kv) and h_kv > 0 and rem(h_q, h_kv) == 0 and
      div(h_q, h_kv) >= 2 and div(h_q, h_kv) <= 8 and
      not k_tr? and not has_bias? and
      is_integer(st.head_dim) and st.head_dim >= 8 and st.head_dim <= 256 and
      rem(st.head_dim, decode_min_vec(st.head_dim)) == 0
  end

  defp flash_decode_single_split?(st, apple_gpu?, gqa_grouped?) do
    s_kv = Map.get(st, :kv_seq, st.seq)
    has_mask? = st.mask_kind == :kv_mask and not is_nil(Map.get(st, :mask))

    base_single? =
      if apple_gpu? do
        SymDim.static_int?(s_kv) and
          (s_kv < 128 or (has_mask? and s_kv <= 2048 and st.head_dim <= 256))
      else
        SymDim.static_int?(s_kv) and s_kv <= 128
      end

    base_single? or flash_decode_max_splits(st, apple_gpu?, gqa_grouped?) <= 1
  end

  defp flash_decode_max_splits(st, apple_gpu?, gqa_grouped?) do
    s_kv = Map.get(st, :kv_seq, st.seq)

    if apple_gpu? do
      if SymDim.static_int?(s_kv), do: min(16, max(1, div(s_kv + 63, 64))), else: 16
    else
      b = Map.get(st, :batch, 1)
      h_q = st.heads
      h_kv = Map.get(st, :kv_heads, h_q)
      s_q = st.seq

      if gqa_grouped? do
        cta_x = SymDim.mul(b, h_kv)

        cta_cap =
          if SymDim.static_int?(cta_x), do: min(64, max(1, div(512 + cta_x - 1, cta_x))), else: 64

        kv_cap =
          if SymDim.static_int?(s_kv) do
            mc = if s_kv < 2048, do: 32, else: 64
            max(1, div(s_kv + mc - 1, mc))
          else
            64
          end

        min(cta_cap, kv_cap)
      else
        bh = SymDim.mul(b, h_q)
        cta_x = SymDim.mul(bh, s_q)

        cta_cap =
          cond do
            SymDim.static_int?(cta_x) -> min(32, max(1, div(512 + cta_x - 1, cta_x)))
            SymDim.static_int?(bh) -> min(32, max(1, div(512 + bh - 1, bh)))
            true -> 32
          end

        kv_cap = if SymDim.static_int?(s_kv), do: max(1, div(s_kv + 63, 64)), else: 32
        min(cta_cap, kv_cap)
      end
    end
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
  defp fa_coord_elem(d), do: BufferPlan.to_mojo_int(d)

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

  defp emit_gpu_flash_decode(st, scratch, cg_ctx, opts \\ []) do
    apple_gpu? = Map.get(cg_ctx, :apple_gpu?, false)
    dt = Types.mojo_dtype(st.type)
    scale_lit = Types.format_literal(st.scale, {:f, 32})
    b = Map.get(st, :batch, 1)
    h_q = st.heads
    h_kv = Map.get(st, :kv_heads, h_q)
    s_q = st.seq
    s_kv = Map.get(st, :kv_seq, s_q)
    d = st.head_dim
    rows = SymDim.mul(SymDim.mul(b, h_q), s_q)
    rows_e = BufferPlan.to_mojo_int(rows)
    sq_e = BufferPlan.to_mojo_int(s_q)
    skv_e = BufferPlan.to_mojo_int(s_kv)
    q_bshd_str = if fa_bshd_layout?(st.q_layout), do: "True", else: "False"
    k_bshd_str = if fa_bshd_layout?(st.k_layout), do: "True", else: "False"
    v_bshd_str = if fa_bshd_layout?(st.v_layout), do: "True", else: "False"
    o_bshd_str = if fa_bshd_layout?(st.o_layout), do: "True", else: "False"
    k_tr_str = if st.k_layout in [:hds, :bhds], do: "True", else: "False"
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

    force_single_split? = Keyword.get(opts, :force_single_split, false)
    max_sq_cap = Keyword.get(opts, :max_sq_cap)
    gqa_grouped? = not force_single_split? and use_flash_decode_gqa?(st, apple_gpu?)

    single_split? =
      force_single_split? or flash_decode_single_split?(st, apple_gpu?, gqa_grouped?)

    buf_arg =
      if force_single_split? do
        fn id -> "d_#{id}.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()" end
      else
        fn id -> "d_#{id}" end
      end

    mask_arg =
      if has_mask?,
        do: buf_arg.(st.mask),
        else: "Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(d_#{st.q}.unsafe_ptr()))"

    bias_arg =
      if has_bias?,
        do: buf_arg.(st.mask),
        else: "Pointer[#{bias_sc}, MutAnyOrigin](unsafe_from_address=Int(d_#{st.q}.unsafe_ptr()))"

    {mb_s, mh_s, mq_s} =
      if has_bias? do
        {sb, sh, sq, _hd} = fa_bias_strides(Map.get(st, :mask_mode, :full), h_q, s_q, s_kv)
        {BufferPlan.to_mojo_int(sb), BufferPlan.to_mojo_int(sh), BufferPlan.to_mojo_int(sq)}
      else
        {"0", "0", "0"}
      end

    split_block =
      if not force_single_split? and apple_gpu? and single_split? and SymDim.static_int?(s_kv) and
           s_kv >= 128,
         do: 512,
         else: 128

    {scratch_decls, split_expr_lines, po_arg, pml_arg, combine_lines} =
      if single_split? do
        dummy_f32 =
          "Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(d_#{st.out_node}.unsafe_ptr()))"

        {[], ["        var _ns_#{st.id} = 1"], dummy_f32, dummy_f32, []}
      else
        %{part_o: po_off, part_ml: pml_off} = Map.fetch!(scratch.fa_offsets, st.id)
        max_splits = flash_decode_max_splits(st, apple_gpu?, gqa_grouped?)

        alloc_rows =
          if is_integer(max_sq_cap),
            do: SymDim.mul(SymDim.mul(b, h_q), max_sq_cap),
            else: rows

        slots = SymDim.mul(alloc_rows, max_splits)
        po_cnt = BufferPlan.to_mojo_int(SymDim.mul(SymDim.max_one(slots), d))
        pml_cnt = BufferPlan.to_mojo_int(SymDim.mul(SymDim.max_one(slots), 2))
        comb_bd = 256

        decls = [
          "        var _fapo_#{st.id} = DeviceBuffer[DType.float32](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(po_off)}).unsafe_bitcast[Float32](), #{po_cnt}, owning=False)",
          "        var _fapml_#{st.id} = DeviceBuffer[DType.float32](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(pml_off)}).unsafe_bitcast[Float32](), #{pml_cnt}, owning=False)"
        ]

        ns_lines =
          cond do
            apple_gpu? ->
              [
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

            gqa_grouped? ->
              bhkv_e = BufferPlan.to_mojo_int(SymDim.mul(b, h_kv))

              [
                "        var _rows_#{st.id} = #{rows_e}",
                "        var _ctax_#{st.id} = #{bhkv_e}",
                "        var _skv_#{st.id} = #{skv_e}",
                "        var _mc_#{st.id} = 32 if _skv_#{st.id} < 2048 else 64",
                "        var _ns_#{st.id} = (_skv_#{st.id} + _mc_#{st.id} - 1) // _mc_#{st.id}",
                "        var _nscap_#{st.id} = (512 + _ctax_#{st.id} - 1) // _ctax_#{st.id}",
                "        if _ns_#{st.id} > _nscap_#{st.id}:",
                "            _ns_#{st.id} = _nscap_#{st.id}",
                "        if _ns_#{st.id} > #{max_splits}:",
                "            _ns_#{st.id} = #{max_splits}",
                "        if _skv_#{st.id} <= 128 or _ns_#{st.id} < 1:",
                "            _ns_#{st.id} = 1"
              ]

            true ->
              [
                "        var _rows_#{st.id} = #{rows_e}",
                "        var _skv_#{st.id} = #{skv_e}",
                "        var _ns_#{st.id} = (_skv_#{st.id} + 63) // 64",
                "        var _nscap_#{st.id} = (512 + _rows_#{st.id} - 1) // _rows_#{st.id}",
                "        if _ns_#{st.id} > _nscap_#{st.id}:",
                "            _ns_#{st.id} = _nscap_#{st.id}",
                "        if _ns_#{st.id} > #{max_splits}:",
                "            _ns_#{st.id} = #{max_splits}",
                "        if _skv_#{st.id} <= 128 or _ns_#{st.id} < 1:",
                "            _ns_#{st.id} = 1"
              ]
          end

        comb = [
          "        if _ns_#{st.id} > 1:",
          "            ctx[].enqueue_function[_dfm_gpu_flash_decode_combine[#{dt}, #{d}, #{o_bshd_str}]](_fapo_#{st.id}, _fapml_#{st.id}, d_#{st.out_node}, Int32(#{h_q}), Int32(#{sq_e}), Int32(_ns_#{st.id}), grid_dim=_rows_#{st.id}, block_dim=#{comb_bd})"
        ]

        {decls, ns_lines, "_fapo_#{st.id}", "_fapml_#{st.id}", comb}
      end

    split_launch =
      if gqa_grouped? do
        group = div(h_q, h_kv)
        bhkv_e = BufferPlan.to_mojo_int(SymDim.mul(b, h_kv))

        "        ctx[].enqueue_function[_dfm_gpu_flash_decode_gqa_split[#{dt}, #{d}, #{group}, #{k_bshd_str}, #{v_bshd_str}, #{has_mask_str}, #{mask_batched_str}, #{causal_str}, #{split_block}]](d_#{st.q}, d_#{st.k}, d_#{st.v}, #{mask_arg}, #{po_arg}, #{pml_arg}, d_#{st.out_node}, Int32(#{h_q}), Int32(#{h_kv}), Int32(#{skv_e}), Int32(_ns_#{st.id}), #{scale_lit}, grid_dim=(#{bhkv_e}, _ns_#{st.id}), block_dim=#{split_block})"
      else
        "        ctx[].enqueue_function[_dfm_gpu_flash_decode_split[#{dt}, #{d}, #{q_bshd_str}, #{k_bshd_str}, #{v_bshd_str}, #{o_bshd_str}, #{k_tr_str}, #{has_mask_str}, #{mask_batched_str}, #{causal_str}, #{split_block}, #{has_bias_str}, #{bias_dt_str}]](#{buf_arg.(st.q)}, #{buf_arg.(st.k)}, #{buf_arg.(st.v)}, #{mask_arg}, #{bias_arg}, #{po_arg}, #{pml_arg}, #{buf_arg.(st.out_node)}, Int32(#{h_q}), Int32(#{h_kv}), Int32(#{sq_e}), Int32(#{skv_e}), Int32(_ns_#{st.id}), #{scale_lit}, Int32(#{mb_s}), Int32(#{mh_s}), Int32(#{mq_s}), grid_dim=(#{rows_e}, _ns_#{st.id}), block_dim=#{split_block})"
      end

    launch =
      (scratch_decls ++ split_expr_lines ++ [split_launch] ++ combine_lines)
      |> Enum.join("\n")
      |> guard_launch([b, s_q, s_kv])

    {"", launch}
  end

  defp emit_gpu_flash_attention_max(st, scratch) do
    fa_offs = Map.get(scratch.fa_offsets, st.id, %{})
    scale_lit = Types.format_literal(st.scale, {:f, 32})
    dt = Types.mojo_dtype(st.type)
    sc = Types.mojo_scalar(st.type)
    bw = Types.byte_width(st.type)
    b = Map.get(st, :batch, 1)
    h_q = st.heads
    h_kv = Map.get(st, :kv_heads, h_q)
    s_q = st.seq
    s_kv = Map.get(st, :kv_seq, s_q)
    d = st.head_dim
    {mask_decl, mask_ctor} = fa_mask_setup(st, b, h_q, s_q, s_kv)

    vec_w =
      cond do
        rem(d, div(16, bw)) == 0 -> div(16, bw)
        rem(d, 4) == 0 -> 4
        true -> 1
      end

    qo_total = st.size
    kv_total = SymDim.mul(SymDim.mul(SymDim.mul(b, h_kv), s_kv), d)

    qo_grid =
      if not fa_bshd_layout?(st.q_layout) or not fa_bshd_layout?(st.o_layout) do
        {:ok, qo_vecs} = SymDim.div_exact(qo_total, vec_w)
        BufferPlan.to_mojo_int(SymDim.ceil_div(qo_vecs, @block_1d))
      else
        "0"
      end

    kv_grid_vec =
      if (not fa_bshd_layout?(st.k_layout) and st.k_layout in [:hsd, :bhsd]) or
           not fa_bshd_layout?(st.v_layout) do
        {:ok, kv_vecs} = SymDim.div_exact(kv_total, vec_w)
        BufferPlan.to_mojo_int(SymDim.ceil_div(kv_vecs, @block_1d))
      else
        "0"
      end

    kv_grid_sc = BufferPlan.to_mojo_int(SymDim.ceil_div(kv_total, @block_1d))

    qo_cnt = BufferPlan.to_mojo_int(SymDim.max_one(qo_total))
    kv_cnt = BufferPlan.to_mojo_int(SymDim.max_one(kv_total))
    b_e = BufferPlan.to_mojo_int(b)
    sq_e = BufferPlan.to_mojo_int(s_q)
    skv_e = BufferPlan.to_mojo_int(s_kv)
    hq_e = BufferPlan.to_mojo_int(h_q)
    hkv_e = BufferPlan.to_mojo_int(h_kv)
    d_e = BufferPlan.to_mojo_int(d)
    group_e = Integer.to_string(div(h_q, h_kv))

    qo_layout = BufferPlan.to_mojo_row_major([b, s_q, h_q, d])
    kv_layout = BufferPlan.to_mojo_row_major([b, s_kv, h_kv, d])

    {q_prep, q_buf} =
      if fa_bshd_layout?(st.q_layout) do
        {[], "d_#{st.q}"}
      else
        q_off = Map.fetch!(fa_offs, :q)

        {[
           "        var _dfaq_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(q_off)}).unsafe_bitcast[#{sc}](), #{qo_cnt}, owning=False)",
           "        ctx[].enqueue_function[_dfm_gpu_bhsd_to_bshd[#{dt}, #{vec_w}]](d_#{st.q}, _dfaq_#{st.id}, Int32(#{b_e}), Int32(#{hq_e}), Int32(#{sq_e}), Int32(#{d_e}), grid_dim=#{qo_grid}, block_dim=#{@block_1d})"
         ], "_dfaq_#{st.id}"}
      end

    {k_prep, k_buf} =
      if fa_bshd_layout?(st.k_layout) do
        {[], "d_#{st.k}"}
      else
        k_off = Map.fetch!(fa_offs, :k)

        k_tr_line =
          if st.k_layout in [:hsd, :bhsd] do
            "        ctx[].enqueue_function[_dfm_gpu_bhsd_to_bshd[#{dt}, #{vec_w}]](d_#{st.k}, _dfak_#{st.id}, Int32(#{b_e}), Int32(#{hkv_e}), Int32(#{skv_e}), Int32(#{d_e}), grid_dim=#{kv_grid_vec}, block_dim=#{@block_1d})"
          else
            "        ctx[].enqueue_function[_dfm_gpu_bhds_to_bshd[#{dt}]](d_#{st.k}, _dfak_#{st.id}, Int32(#{b_e}), Int32(#{hkv_e}), Int32(#{skv_e}), Int32(#{d_e}), grid_dim=#{kv_grid_sc}, block_dim=#{@block_1d})"
          end

        {[
           "        var _dfak_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(k_off)}).unsafe_bitcast[#{sc}](), #{kv_cnt}, owning=False)",
           k_tr_line
         ], "_dfak_#{st.id}"}
      end

    {v_prep, v_buf} =
      if fa_bshd_layout?(st.v_layout) do
        {[], "d_#{st.v}"}
      else
        v_off = Map.fetch!(fa_offs, :v)

        {[
           "        var _dfav_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(v_off)}).unsafe_bitcast[#{sc}](), #{kv_cnt}, owning=False)",
           "        ctx[].enqueue_function[_dfm_gpu_bhsd_to_bshd[#{dt}, #{vec_w}]](d_#{st.v}, _dfav_#{st.id}, Int32(#{b_e}), Int32(#{hkv_e}), Int32(#{skv_e}), Int32(#{d_e}), grid_dim=#{kv_grid_vec}, block_dim=#{@block_1d})"
         ], "_dfav_#{st.id}"}
      end

    {o_decl, o_tensor_line, o_post} =
      if fa_bshd_layout?(st.o_layout) do
        {[],
         "        var _fao_#{st.id} = TileTensor(Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(d_#{st.out_node}.unsafe_ptr())), #{qo_layout})",
         []}
      else
        o_off = Map.fetch!(fa_offs, :o)

        {
          [
            "        var _dfao_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(o_off)}).unsafe_bitcast[#{sc}](), #{qo_cnt}, owning=False)"
          ],
          "        var _fao_#{st.id} = TileTensor(_dfao_#{st.id}, #{qo_layout})",
          [
            "        ctx[].enqueue_function[_dfm_gpu_bshd_to_bhsd[#{dt}, #{vec_w}]](_dfao_#{st.id}, d_#{st.out_node}, Int32(#{b_e}), Int32(#{hq_e}), Int32(#{sq_e}), Int32(#{d_e}), grid_dim=#{qo_grid}, block_dim=#{@block_1d})"
          ]
        }
      end

    fa_call =
      emit_flash_attention_call(st, mask_ctor, scale_lit, b_e, sq_e, skv_e, hq_e, d_e, group_e)

    default_launch =
      (q_prep ++
         k_prep ++
         v_prep ++
         o_decl ++
         [
           "        var _faq_#{st.id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(#{q_buf}.unsafe_ptr())), #{qo_layout})",
           "        var _fak_#{st.id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(#{k_buf}.unsafe_ptr())), #{kv_layout})",
           "        var _fav_#{st.id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(#{v_buf}.unsafe_ptr())), #{kv_layout})",
           o_tensor_line,
           mask_decl,
           "        #{fa_call}"
         ] ++ o_post)
      |> Enum.reject(&(&1 == ""))
      |> Enum.join("\n")
      |> guard_launch([b, s_q, s_kv])

    # Workaround for Apple Metal flash_attention leaking masked V mean on fully-masked rows:
    # https://github.com/modular/modular/issues/8134
    launch =
      if apple_masked_fa_guard?(st) and flash_decode_d_eligible?(st) do
        {_, apple_safe_launch} =
          emit_gpu_flash_decode(st, %{fa_offsets: %{}}, %{apple_gpu?: true},
            force_single_split: true
          )

        """
                comptime if #{arch_is_apple_expr()}:
        #{indent_gpu_block(apple_safe_launch, "    ")}
                else:
        #{indent_gpu_block(default_launch, "    ")}
        """
        |> String.trim_trailing()
      else
        default_launch
      end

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
    b_e = BufferPlan.to_mojo_int(b)
    bh_e = BufferPlan.to_mojo_int(bh)
    sq_e = BufferPlan.to_mojo_int(s_q)
    skv_e = BufferPlan.to_mojo_int(s_kv)
    sqd_bytes = BufferPlan.to_mojo_int(SymDim.mul(sqd, bw))
    skvd_bytes = BufferPlan.to_mojo_int(SymDim.mul(skvd, bw))
    ss_bytes = BufferPlan.to_mojo_int(SymDim.mul(ss, bw))
    sqd_cnt = BufferPlan.to_mojo_int(SymDim.max_one(sqd))
    skvd_cnt = BufferPlan.to_mojo_int(SymDim.max_one(skvd))
    ss_cnt = BufferPlan.to_mojo_int(SymDim.max_one(ss))
    hss_cnt = BufferPlan.to_mojo_int(SymDim.max_one(hss))
    qo_cnt = BufferPlan.to_mojo_int(SymDim.max_one(qo_total))
    kv_cnt = BufferPlan.to_mojo_int(SymDim.max_one(kv_total))

    vec_w =
      cond do
        rem(d, div(16, bw)) == 0 -> div(16, bw)
        rem(d, 4) == 0 -> 4
        true -> 1
      end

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

    qo_grid =
      if fa_bshd_layout?(st.q_layout) or fa_bshd_layout?(st.o_layout) do
        {:ok, qo_vecs} = SymDim.div_exact(qo_total, vec_w)
        BufferPlan.to_mojo_int(SymDim.ceil_div(qo_vecs, @block_1d))
      else
        "0"
      end

    kv_grid =
      if fa_bshd_layout?(st.k_layout) or fa_bshd_layout?(st.v_layout) do
        {:ok, kv_vecs} = SymDim.div_exact(kv_total, vec_w)
        BufferPlan.to_mojo_int(SymDim.ceil_div(kv_vecs, @block_1d))
      else
        "0"
      end

    {q_pre, q_buf} =
      if fa_bshd_layout?(st.q_layout) do
        q_off = Map.fetch!(fa_offs, :q)

        {[
           "        var _dfaq_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(q_off)}).unsafe_bitcast[#{sc}](), #{qo_cnt}, owning=False)",
           "        ctx[].enqueue_function[_dfm_gpu_bshd_to_bhsd[#{dt}, #{vec_w}]](d_#{st.q}, _dfaq_#{st.id}, Int32(#{b_e}), Int32(#{h_q}), Int32(#{sq_e}), Int32(#{d}), grid_dim=#{qo_grid}, block_dim=#{@block_1d})"
         ], "_dfaq_#{st.id}"}
      else
        {[], "d_#{st.q}"}
      end

    {k_pre, k_buf} =
      if fa_bshd_layout?(st.k_layout) do
        k_off = Map.fetch!(fa_offs, :k)

        {[
           "        var _dfak_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(k_off)}).unsafe_bitcast[#{sc}](), #{kv_cnt}, owning=False)",
           "        ctx[].enqueue_function[_dfm_gpu_bshd_to_bhsd[#{dt}, #{vec_w}]](d_#{st.k}, _dfak_#{st.id}, Int32(#{b_e}), Int32(#{h_kv}), Int32(#{skv_e}), Int32(#{d}), grid_dim=#{kv_grid}, block_dim=#{@block_1d})"
         ], "_dfak_#{st.id}"}
      else
        {[], "d_#{st.k}"}
      end

    {v_pre, v_buf} =
      if fa_bshd_layout?(st.v_layout) do
        v_off = Map.fetch!(fa_offs, :v)

        {[
           "        var _dfav_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(v_off)}).unsafe_bitcast[#{sc}](), #{kv_cnt}, owning=False)",
           "        ctx[].enqueue_function[_dfm_gpu_bshd_to_bhsd[#{dt}, #{vec_w}]](d_#{st.v}, _dfav_#{st.id}, Int32(#{b_e}), Int32(#{h_kv}), Int32(#{skv_e}), Int32(#{d}), grid_dim=#{kv_grid}, block_dim=#{@block_1d})"
         ], "_dfav_#{st.id}"}
      else
        {[], "d_#{st.v}"}
      end

    {o_pre, o_post, o_buf} =
      if fa_bshd_layout?(st.o_layout) do
        o_off = Map.fetch!(fa_offs, :o)

        {
          [
            "        var _dfao_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(o_off)}).unsafe_bitcast[#{sc}](), #{qo_cnt}, owning=False)"
          ],
          "        ctx[].enqueue_function[_dfm_gpu_bhsd_to_bshd[#{dt}, #{vec_w}]](_dfao_#{st.id}, d_#{st.out_node}, Int32(#{b_e}), Int32(#{h_q}), Int32(#{sq_e}), Int32(#{d}), grid_dim=#{qo_grid}, block_dim=#{@block_1d})",
          "_dfao_#{st.id}"
        }
      else
        {[], "", "d_#{st.out_node}"}
      end

    pre_tr_launch = Enum.join(q_pre ++ k_pre ++ v_pre ++ o_pre, "\n")
    post_tr_launch = o_post
    qk_tb? = st.k_layout not in [:hds, :bhds]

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
                var _dfasc_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(sc_off)}).unsafe_bitcast[#{sc}](), #{hss_cnt}, owning=False)
                var _dfapr_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(pr_off)}).unsafe_bitcast[#{sc}](), #{hss_cnt}, owning=False)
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
    sq_e = BufferPlan.to_mojo_int(s_q)
    skv_e = BufferPlan.to_mojo_int(s_kv)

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
        sb_e = BufferPlan.to_mojo_int(sb)
        sh_e = BufferPlan.to_mojo_int(sh)
        sqs_e = BufferPlan.to_mojo_int(sq_s)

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
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{BufferPlan.to_mojo_int(rows)}, block_dim=#{tpb})"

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
              "        ctx[].enqueue_memset(DeviceBuffer[DType.uint8](ctx[], d_#{oid}.unsafe_ptr().unsafe_bitcast[UInt8](), #{BufferPlan.to_mojo_int(nbytes)}, owning=False), UInt8(0))"
            ]

          true ->
            [
              "        if #{BufferPlan.to_mojo_int(nbytes)} > 0:\n            ctx[].enqueue_memset(DeviceBuffer[DType.uint8](ctx[], d_#{oid}.unsafe_ptr().unsafe_bitcast[UInt8](), #{BufferPlan.to_mojo_int(nbytes)}, owning=False), UInt8(0))"
            ]
        end
      end)

    {full_kernel_def, launch_core} =
      if is_binary(spec.gpu_launch) do
        view_bind = fn var_name, nid ->
          node = Map.fetch!(all_nodes, nid)
          dt = Types.buffer_dtype(node.type)

          cnt =
            BufferPlan.to_mojo_int(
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
            "            var dyn_#{idx}: Int64 = #{BufferPlan.to_mojo_i64(arg)}"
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
        dyn_args = Enum.map(spec.dynamic_args, &BufferPlan.to_mojo_i64/1)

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
              ", shared_mem_bytes=#{BufferPlan.to_mojo_int(spec.shared_mem_bytes)}"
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

  defp emit_gpu_fp8_gemm_2d(st, scratch, %{apple_fb?: apple_fb?}) do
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

  defp emit_linalg_gemm_2d_fused(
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

  defp emit_gpu_gemm_2d_fallback(st) do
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

  ## Group-Wise W4A16 / W8A16 Quantization (GPU Scratch, Emitters & Kernels)

  @quant_single_deq_max_bytes 268_435_456
  @quant_chunk_target_bytes 134_217_728

  defp gather_qmm_gpu_crossover(e) when is_integer(e), do: min(192, max(32, div(3 * e, 2)))

  defp gather_qmm_gpu_crossover_mojo(e) when is_integer(e),
    do: Integer.to_string(gather_qmm_gpu_crossover(e))

  defp gather_qmm_gpu_crossover_mojo(e),
    do: "min(192, max(32, (3 * (#{BufferPlan.to_mojo_int(e)})) // 2))"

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

  defp gather_quant_matmul_uses_cuda_mma?(st, cuda_sm80_mma?) do
    cuda_sm80_mma? and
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
      st.bits == 4 and
      st.group_size in [32, 64, 128] and
      st.x_type == st.type and
      st.type in [{:bf, 16}, {:f, 16}]
  end

  defp quant_matmul_uses_cuda_mma?(st, %HardwarePolicy{} = policy) do
    policy.cuda_sm80_mma? and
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

  defp build_moe_sort_plan(graph, apple_m5_mma?, cuda_sm80_mma?) do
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

  defp collect_stage_quant_intervals(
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

  defp collect_stage_quant_intervals(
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

  defp collect_stage_quant_intervals(_stage, _idx, _policy, _moe_sort_plan), do: []

  defp emit_gpu_quant_quantize(st) do
    dt = Types.mojo_dtype(st.type)
    has_bias = if st.mode == :affine, do: "True", else: "False"
    b_buf = if st.biases_node, do: "d_#{st.biases_node}", else: "d_#{st.scales_node}"
    rows_e = BufferPlan.to_mojo_int(st.rows)
    k_e = BufferPlan.to_mojo_int(st.k)
    num_groups = SymDim.floor_div(st.k, st.group_size)
    total_groups = SymDim.mul(st.rows, num_groups)
    grid = BufferPlan.to_mojo_int(SymDim.ceil_div(total_groups, @block_1d))

    launch =
      "        ctx[].enqueue_function[_dfm_gpu_quant_quantize[#{dt}, #{st.bits}, #{st.group_size}, #{has_bias}]](d_#{st.input}, d_#{st.packed_node}, d_#{st.scales_node}, #{b_buf}, Int32(#{rows_e}), Int32(#{k_e}), grid_dim=#{grid}, block_dim=#{@block_1d})"
      |> guard_launch([st.rows, st.k])

    {"", launch}
  end

  defp emit_gpu_quant_dequantize(st) do
    dt = Types.mojo_dtype(st.type)
    has_bias = if st.mode == :affine, do: "True", else: "False"
    b_buf = if st.biases, do: "d_#{st.biases}", else: "d_#{st.scales}"
    rows_e = BufferPlan.to_mojo_int(st.rows)
    k_e = BufferPlan.to_mojo_int(st.k)
    k_chunks = SymDim.floor_div(st.k, 16)
    total_chunks = SymDim.mul(st.rows, k_chunks)
    grid = BufferPlan.to_mojo_int(SymDim.ceil_div(total_chunks, @block_1d))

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
    m_e = BufferPlan.to_mojo_int(st.m)
    n_e = BufferPlan.to_mojo_int(st.n)
    k_e = BufferPlan.to_mojo_int(st.k)

    policy = Map.fetch!(cg_ctx, :policy)

    gemv_call = fn bm, m_expr, indent ->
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

            """
            #{indent}var _qw_#{st.id} = DeviceBuffer[#{ot}](ctx[], _sptr.unsafe_offset(#{w_off}).unsafe_bitcast[#{out_sc}](), #{w_cnt}, owning=False)#{c_decl}
            #{indent}ctx[].enqueue_function[_dfm_gpu_quant_dequantize[#{sct}, #{ot}, #{st.bits}, #{st.group_size}, #{has_bias}]](d_#{st.packed}, d_#{st.scales}, #{b_buf}, _qw_#{st.id}, Int32(0), Int32(#{n_e}), Int32(#{k_e}), grid_dim=#{deq_grid}, block_dim=#{@block_1d})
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

  defp emit_gpu_gather_quant_matmul(st, scratch, %{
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

      "#{indent}ctx[].enqueue_function[#{gemv_fn}[#{xt}, #{sct}, #{ot}, #{rit}, #{lit}, #{st.group_size}, #{has_bias}, #{has_lhs_idx}, #{x_div_one}]](d_#{st.x}, d_#{st.packed}, d_#{st.scales}, #{b_buf}, d_#{st.rhs_indices}, #{l_buf}, d_#{st.out_node}, Int32(#{p_expr}), Int32(#{e_e}), Int32(#{n_e}), Int32(#{k_e}), Int64(#{m_lhs_e}), Int32(#{t_dim_e}), grid_dim=(#{gx_e}, #{gy_e}), block_dim=128)"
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

  defp emit_gpu_weighted_combine(st) do
    xt = Types.mojo_dtype(st.x_type)
    wt = Types.mojo_dtype(st.weights_type)
    has_res = if st.residual, do: "True", else: "False"
    rt = if st.residual, do: Types.mojo_dtype(st.res_type), else: xt
    ot = Types.mojo_dtype(st.type)
    res_buf = if st.residual, do: "d_#{st.residual}", else: "d_#{st.x}"
    m_e = BufferPlan.to_mojo_int(st.m_outer)
    k_e = BufferPlan.to_mojo_int(st.k)
    d_e = BufferPlan.to_mojo_int(st.d)
    gx = "((((#{d_e}) + 3) // 4) + 127) // 128"
    gy = "min(#{m_e}, 65535)"

    launch =
      "        ctx[].enqueue_function[_dfm_gpu_weighted_combine[#{xt}, #{wt}, #{rt}, #{ot}, #{has_res}]](d_#{st.x}, d_#{st.weights}, #{res_buf}, d_#{st.out_node}, Int32(#{m_e}), Int32(#{k_e}), Int32(#{d_e}), grid_dim=(#{gx}, #{gy}), block_dim=128)"
      |> guard_launch([st.m_outer, st.d])

    {"", launch}
  end
end
