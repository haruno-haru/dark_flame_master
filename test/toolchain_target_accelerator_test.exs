defmodule DarkFlameMaster.ToolchainTargetAcceleratorTest do
  use ExUnit.Case, async: false

  import Nx.Defn

  alias DarkFlameMaster.{Codegen, Quantization, Toolchain}

  defnp mlp_fused_epilogue(x, w, bias) do
    Nx.add(Nx.dot(x, w), bias) |> Nx.tanh()
  end

  defnp qmm_prefill(x, qw) do
    Quantization.matmul(x, qw)
  end

  defnp multi_op_chain(x, w1, w2) do
    h = Nx.dot(x, w1)
    h2 = Nx.multiply(h, Nx.sigmoid(h))
    Nx.dot(h2, w2)
  end

  setup do
    prev_w4 = System.get_env("DFM_CUDA_W4_MMA")
    System.delete_env("DFM_CUDA_W4_MMA")

    on_exit(fn ->
      if prev_w4 == nil,
        do: System.delete_env("DFM_CUDA_W4_MMA"),
        else: System.put_env("DFM_CUDA_W4_MMA", prev_w4)
    end)

    :ok
  end

  describe "explicit :target_accelerator precedence over host probes" do
    test "NVIDIA targets override Darwin/host probes without consulting local mojo" do
      for {accel, expect_sm90?} <- [
            {"nvidia:sm_90a", true},
            {"sm_90", true},
            {"nvidia:sm_103a", false},
            {"nvidia:sm_103f", false},
            {"nvidia:sm_120a", false},
            {"nvidia:sm_121a", false},
            {"sm_80", false}
          ] do
        opts = [target_accelerator: accel, mojo_path: :disabled]

        assert Toolchain.apple_fallback_gpu?(opts) == false
        assert Toolchain.apple_fallback_gpu?([{:apple_fallback_gpu, true} | opts]) == true
        assert Toolchain.apple_metal4_mma_gpu?(opts) == false
        assert Toolchain.cuda_sm80_mma_gpu?(opts) == true
        assert Toolchain.cuda_sm90_gpu?(opts) == expect_sm90?
      end

      assert Toolchain.parse_nvidia_sm_version("sm_103f") == 103
      assert Toolchain.parse_nvidia_sm_version("nvidia:sm_121f") == 121
      assert Toolchain.parse_nvidia_sm_version("sm_1030") == nil
      assert Toolchain.parse_nvidia_sm_version("sm_00") == nil
    end

    test "AMD and Apple explicit targets resolve deterministically without host fallback leakage" do
      for accel <- ["amd:gfx942", "amdgpu:gfx942", "amd:gfx1100", "gfx1100"] do
        opts = [target_accelerator: accel, mojo_path: :disabled]

        assert Toolchain.apple_fallback_gpu?(opts) == false
        assert Toolchain.apple_metal4_mma_gpu?(opts) == false
        assert Toolchain.cuda_sm80_mma_gpu?(opts) == false
        assert Toolchain.cuda_sm90_gpu?(opts) == false
      end

      for accel <- ["apple:m1", "apple-m1", "apple-m4", "apple-m4-metal4"] do
        opts = [target_accelerator: accel, mojo_path: :disabled]

        assert Toolchain.apple_fallback_gpu?(opts) == false
        assert Toolchain.apple_metal4_mma_gpu?(opts) == false
        assert Toolchain.cuda_sm80_mma_gpu?(opts) == false
        assert Toolchain.cuda_sm90_gpu?(opts) == false
      end

      for accel <- ["apple:m5-metal4", "apple-m5-metal4", "apple-m6-metal4", "applegpu_g17s"] do
        opts = [target_accelerator: accel, mojo_path: :disabled]

        assert Toolchain.apple_fallback_gpu?(opts) == false
        assert Toolchain.apple_fallback_gpu?([{:apple_fallback_gpu, true} | opts]) == true
        assert Toolchain.apple_metal4_mma_gpu?(opts) == true
        assert Toolchain.cuda_sm80_mma_gpu?(opts) == false
        assert Toolchain.cuda_sm90_gpu?(opts) == false
      end
    end

    test "DFM_TARGET_ACCELERATOR env var overrides host probes and honors explicit opt overrides" do
      prev = System.get_env("DFM_TARGET_ACCELERATOR")

      try do
        System.put_env("DFM_TARGET_ACCELERATOR", "nvidia:sm_90a")

        assert Toolchain.apple_fallback_gpu?(mojo_path: :disabled) == false
        assert Toolchain.apple_metal4_mma_gpu?(mojo_path: :disabled) == false
        assert Toolchain.cuda_sm80_mma_gpu?(mojo_path: :disabled) == true
        assert Toolchain.cuda_sm90_gpu?(mojo_path: :disabled) == true

        # Whitespace-only option falls through to DFM_TARGET_ACCELERATOR env var
        assert Toolchain.explicit_target_accelerator(target_accelerator: "   ") == "nvidia:sm_90a"
        assert Toolchain.cuda_sm90_gpu?(target_accelerator: "   ", mojo_path: :disabled) == true

        # Explicit opts override env-provided target_accelerator
        assert Toolchain.cuda_sm80_mma_gpu?(cuda_w4_mma: false) == false
        assert Toolchain.cuda_sm90_gpu?(target_accelerator: "nvidia:sm_103a") == false
        assert Toolchain.apple_metal4_mma_gpu?(apple_metal4_mma: true) == true
        assert Toolchain.apple_fallback_gpu?(apple_fallback_gpu: true) == true
      after
        if prev == nil,
          do: System.delete_env("DFM_TARGET_ACCELERATOR"),
          else: System.put_env("DFM_TARGET_ACCELERATOR", prev)
      end
    end

    test "explicit target_accelerator produces host-independent GPU codegen across 8 targets" do
      x = Nx.template({32, 128}, :f32)
      w = Nx.template({128, 128}, :f32)
      b = Nx.template({128}, :f32)

      g_ep = DarkFlameMaster.to_graph(&mlp_fused_epilogue/3, [x, w, b], device: :gpu)
      g_chain = DarkFlameMaster.to_graph(&multi_op_chain/3, [x, w, w], device: :gpu)

      {raw_w, _} = Nx.Random.normal(Nx.Random.key(17), 0.0, 0.2, shape: {128, 128}, type: :f32)
      qw = Quantization.quantize(Nx.as_type(raw_w, :bf16), bits: 4, group_size: 64, mode: :affine)

      g_qmm =
        DarkFlameMaster.to_graph(&qmm_prefill/2, [Nx.template({32, 128}, :bf16), qw],
          device: :gpu
        )

      nvidia_targets = ["nvidia:sm_90a", "nvidia:sm_103a", "nvidia:sm_120a", "nvidia:sm_121a"]
      amd_targets = ["amd:gfx942", "amd:gfx1100"]
      apple_targets = ["apple:m1", "apple:m5-metal4"]

      for accel <- nvidia_targets do
        opts = [target_accelerator: accel, mojo_path: :disabled]
        src_ep = Codegen.GPU.generate(g_ep, opts)
        src_chain = Codegen.GPU.generate(g_chain, opts)
        src_qmm = Codegen.GPU.generate(g_qmm, opts)

        # Explicit apple_fallback_gpu: false keeps native NVIDIA path deterministic
        assert src_ep == Codegen.GPU.generate(g_ep, [{:apple_fallback_gpu, false} | opts])
        assert src_ep =~ "_ep_0, ctx[]"
        refute src_ep =~ "enqueue_apple_matmul_8x8["
        assert src_chain =~ "struct _DfmCgCache(Movable):"
        assert src_qmm =~ "_dfm_gpu_qmm_gemm_w4_cuda_mma["
        refute src_qmm =~ "_dfm_gpu_qmm_gemm_w4_apple_m5["
      end

      for accel <- amd_targets do
        opts = [target_accelerator: accel, mojo_path: :disabled]
        src_ep = Codegen.GPU.generate(g_ep, opts)
        src_qmm = Codegen.GPU.generate(g_qmm, opts)

        assert src_ep =~ "_ep_0, ctx[]"
        refute src_ep =~ "enqueue_apple_matmul_8x8["
        refute src_qmm =~ "_dfm_gpu_qmm_gemm_w4_cuda_mma["
        refute src_qmm =~ "_dfm_gpu_qmm_gemm_w4_apple_m5["
      end

      for accel <- apple_targets do
        opts = [target_accelerator: accel, mojo_path: :disabled]
        src_ep = Codegen.GPU.generate(g_ep, opts)
        src_chain = Codegen.GPU.generate(g_chain, opts)
        src_qmm = Codegen.GPU.generate(g_qmm, opts)

        assert src_ep =~ "def _gpu_stage_0_ep("
        refute src_ep =~ "enqueue_apple_matmul_8x8["
        refute src_chain =~ "struct _DfmCgCache(Movable):"

        if accel == "apple:m5-metal4" do
          assert src_qmm =~ "_dfm_gpu_qmm_gemm_w4_apple_m5["
        else
          refute src_qmm =~ "_dfm_gpu_qmm_gemm_w4_apple_m5["
        end

        refute src_qmm =~ "_dfm_gpu_qmm_gemm_w4_cuda_mma["
      end
    end
  end
end
