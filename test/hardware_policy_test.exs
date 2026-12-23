defmodule DarkFlameMaster.HardwarePolicyTest do
  use ExUnit.Case, async: false

  import Nx.Defn

  alias DarkFlameMaster.{
    Codegen,
    DeviceGeometry,
    HardwarePolicy,
    Quantization,
    QuantizedWeight,
    Toolchain
  }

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

  defnp(qmm_plain(x, qw), do: Quantization.matmul(x, qw))
  defnp(qmm_res(x, qw, r), do: Nx.add(Quantization.matmul(x, qw), r))
  defnp(fp8_nt_bf16(a, b), do: Nx.dot(a, [1], b, [1]) |> Nx.as_type(:bf16))
  defnp(fp8_nn_bf16(a, b), do: Nx.dot(a, [1], b, [0]) |> Nx.as_type(:bf16))
  defnp(fp8_nn_f32(a, b), do: Nx.dot(a, [1], b, [0]) |> Nx.as_type(:f32))
  defnp(f32_gemm(a, b), do: Nx.dot(a, b))

  defp qw_template(n, k, dtype) do
    %QuantizedWeight{
      packed: Nx.template({n, div(k, 8)}, :u32),
      scales: Nx.template({n, div(k, 64)}, dtype),
      biases: Nx.template({n, div(k, 64)}, dtype),
      shape: {n, k},
      type: Nx.Type.normalize!(dtype),
      bits: 4,
      group_size: 64,
      mode: :affine
    }
  end

  describe "DeviceGeometry reference profiles and analytical roofline model" do
    test "reproduces measured CUDA B (bytes per CU-cycle), W4 MMA M caps, and W4 GEMV NR" do
      expected = [
        {"nvidia:sm_103a", "sm_103", "sm_103a", 25.51, 64, 2, false, false, :blackwell_tcgen05},
        {"nvidia:sm_90a", "sm_90", "sm_90a", 12.82, 128, 2, false, false, :hopper_wgmma},
        {"nvidia:sm_120a", "sm_120", "sm_120a", 3.35, 512, 1, false, false, :blackwell_mma},
        {"nvidia:sm_121a", "sm_121", "sm_121a", 1.89, 512, 1, true, false, :blackwell_mma}
      ]

      for {accel, arch, variant, exp_b, exp_m_cap, exp_nr, exp_uma, exp_hw, exp_mma} <- expected do
        geom = DeviceGeometry.reference(accel)
        assert geom.source == :reference
        assert geom.vendor == :nvidia
        assert geom.arch == arch
        assert geom.arch_variant == variant
        assert geom.unified_mem == exp_uma
        assert geom.supports_host_wrap == exp_hw
        assert geom.mma_gen == exp_mma

        b = DeviceGeometry.bytes_per_cu_cycle(geom)
        assert_in_delta b, exp_b, 0.02
        assert DeviceGeometry.analytical_w4_mma_m_cap(geom) == exp_m_cap
        assert DeviceGeometry.analytical_w4_gemv_nr(geom) == exp_nr

        # Calibrated override rows agree with the analytical roofline model on bf16 large weights
        policy = HardwarePolicy.resolve(target_accelerator: accel, mojo_path: :disabled)
        assert HardwarePolicy.w4_dense_mma_m_cap(policy, {:bf, 16}, false) == exp_m_cap
        assert HardwarePolicy.w4_gemv_nr(policy, bits: 4, bm: 1, has_residual?: false) == exp_nr
      end
    end

    test "normalizes reference AMD/Apple targets, falls back conservatively, and supports refine/2" do
      g_942 = DeviceGeometry.reference("amd:gfx942")
      assert g_942.source == :reference
      assert g_942.vendor == :amd
      assert g_942.arch == "gfx942"
      assert g_942.simd_width == 64
      assert g_942.mma_gen == :amd_mfma
      assert DeviceGeometry.bytes_per_cu_cycle(g_942) == nil

      g_1100 = DeviceGeometry.reference("amd:gfx1100")
      assert g_1100.source == :reference
      assert g_1100.vendor == :amd
      assert g_1100.simd_width == 32

      g_m5 = DeviceGeometry.reference("apple:m5-metal4")
      assert g_m5.source == :reference
      assert g_m5.vendor == :apple
      assert g_m5.arch == "apple-m5-metal4"
      assert g_m5.unified_mem == true
      assert g_m5.supports_host_wrap == true
      assert g_m5.mma_gen == :apple_metal4_nax

      g_fb = DeviceGeometry.reference("sm_80")
      assert g_fb.source == :fallback
      assert g_fb.vendor == :nvidia
      assert g_fb.mma_gen == :ampere_mma
      assert DeviceGeometry.analytical_w4_mma_m_cap(g_fb) == nil

      # refine/2 overlays live runtime telemetry and activates analytical policy for unknown arches
      g_refined =
        DeviceGeometry.refine(g_fb, %{
          compute_units: 108,
          max_freq_khz: 1_410_000,
          mem_bw_gbps: 2039.0
        })

      assert g_refined.source == :refined
      assert g_refined.compute_units == 108
      assert_in_delta g_refined.cu_clock_mhz, 1410.0, 0.01
      assert_in_delta DeviceGeometry.bytes_per_cu_cycle(g_refined), 13.39, 0.02
      assert DeviceGeometry.analytical_w4_mma_m_cap(g_refined) == 128
      assert DeviceGeometry.analytical_w4_gemv_nr(g_refined) == 2

      policy_refined =
        HardwarePolicy.resolve(
          target_accelerator: "sm_80",
          mojo_path: :disabled,
          device_geometry_facts: %{
            compute_units: 108,
            cu_clock_mhz: 1410,
            mem_bw_gbps: 2039.0
          }
        )

      assert policy_refined.geometry.source == :refined
      assert HardwarePolicy.w4_dense_mma_m_cap(policy_refined, {:bf, 16}, false) == 128
      assert HardwarePolicy.w4_gemv_nr(policy_refined, bits: 4, bm: 1, has_residual?: false) == 2

      # refine/2 also reads :host_wrap from GPU.memory_info/1 maps
      g_hw = DeviceGeometry.refine(DeviceGeometry.reference("sm_121a"), %{host_wrap: false})
      assert g_hw.supports_host_wrap == false
      g_hw2 = DeviceGeometry.refine(DeviceGeometry.reference("apple:m1"), %{host_wrap: true})
      assert g_hw2.supports_host_wrap == true
    end

    test "re-resolves conflicting injected hardware_policy, aligns FP8 E5M2->F32, and isolates compile_opts_key" do
      m5_policy =
        HardwarePolicy.resolve(target_accelerator: "apple-m5-metal4", mojo_path: :disabled)

      assert m5_policy.apple_m5_mma? == true
      assert HardwarePolicy.decide(m5_policy, :w4_prefill, %{}) == :apple_m5_mma

      # Conflicting target_accelerator or allow_tf32 must re-resolve instead of returning stale policy
      re_sm103 =
        HardwarePolicy.resolve(
          hardware_policy: m5_policy,
          target_accelerator: "nvidia:sm_103a",
          allow_tf32: false,
          mojo_path: :disabled
        )

      assert re_sm103.arch == "sm_103"
      assert re_sm103.apple_m5_mma? == false
      assert re_sm103.allow_tf32? == false

      # Disabling apple_metal4_mma disables :w4_prefill MMA decision too
      m5_disabled =
        HardwarePolicy.resolve(
          target_accelerator: "apple-m5-metal4",
          apple_metal4_mma: false,
          mojo_path: :disabled
        )

      assert m5_disabled.apple_m5_mma? == false
      assert HardwarePolicy.decide(m5_disabled, :w4_prefill, %{}) == nil

      # E5M2 -> F32 always upcasts (matching GPU matmul emitter)
      sm90_policy =
        HardwarePolicy.resolve(target_accelerator: "nvidia:sm_90a", mojo_path: :disabled)

      assert HardwarePolicy.fp8_route(sm90_policy, %{
               lhs_type: {:f, 8},
               out_type: {:f, 32},
               transpose_b?: true,
               aligned?: true
             }) == :upcast_fallback

      assert HardwarePolicy.fp8_route(sm90_policy, %{
               lhs_type: {:f, 8},
               out_type: {:f, 16},
               transpose_b?: true,
               aligned?: true
             }) == :native_f16

      # compile_opts_key isolates custom geometry facts, apple_fallback_gpu, and hardware_policy
      base_key = Toolchain.compile_opts_key(target_accelerator: "sm_80", mojo_path: :disabled)

      facts_key =
        Toolchain.compile_opts_key(
          target_accelerator: "sm_80",
          mojo_path: :disabled,
          device_geometry_facts: %{compute_units: 108, cu_clock_mhz: 1410, mem_bw_gbps: 2039.0}
        )

      fb_key =
        Toolchain.compile_opts_key(
          target_accelerator: "sm_80",
          mojo_path: :disabled,
          apple_fallback_gpu: true
        )

      assert base_key != facts_key
      assert base_key != fb_key

      # Omitting :target_accelerator (or passing blank whitespace) must validate against host
      # default rather than silently reusing a stale cross-target policy
      sm103_strict =
        HardwarePolicy.resolve(
          target_accelerator: "nvidia:sm_103a",
          allow_tf32: false,
          mojo_path: :disabled
        )

      host_resolved = HardwarePolicy.resolve(mojo_path: :disabled)

      assert HardwarePolicy.resolve(hardware_policy: sm103_strict, mojo_path: :disabled) ==
               host_resolved

      assert HardwarePolicy.resolve(
               hardware_policy: sm103_strict,
               target_accelerator: "   ",
               mojo_path: :disabled
             ) == host_resolved

      # Overriding one setting on a matching target preserves unrelated settings (allow_tf32: false)
      sm103_no_cg =
        HardwarePolicy.resolve(
          hardware_policy: sm103_strict,
          target_accelerator: "nvidia:sm_103a",
          cuda_graph: false,
          mojo_path: :disabled
        )

      assert sm103_no_cg.arch == "sm_103"
      assert sm103_no_cg.allow_tf32? == false
      assert sm103_no_cg.cuda_graph_opt? == false

      # Blank target_accelerator on a matching host policy is treated as absent (preserves allow_tf32)
      host_strict = HardwarePolicy.resolve(allow_tf32: false, mojo_path: :disabled)

      host_strict_blank =
        HardwarePolicy.resolve(
          hardware_policy: host_strict,
          target_accelerator: "   ",
          cuda_graph: false,
          mojo_path: :disabled
        )

      assert host_strict_blank.allow_tf32? == false
      assert host_strict_blank.cuda_graph_opt? == false

      # Every accepted NVIDIA/AMD arch alias matches both normalization and emitted Mojo predicates
      for {spelling, expected_arch} <- [
            {"nvidia:sm_103f", "sm_103"},
            {"nvidia:103f", "sm_103"},
            {"sm_103f", "sm_103"},
            {"nvidia:90a", "sm_90"}
          ] do
        assert {:nvidia, ^expected_arch, _} = DeviceGeometry.normalize_arch(spelling)

        assert HardwarePolicy.mojo_cond(:arch_eq, vendor: "nvidia", arch: expected_arch) =~
                 ~s|_accelerator_arch() == "#{spelling}"|
      end

      assert HardwarePolicy.mojo_cond(:amd_gpu) =~ ~s|_accelerator_arch().startswith("amd:")|

      assert HardwarePolicy.mojo_cond(:amd_gfx10) =~
               ~s|_accelerator_arch().startswith("amd:gfx10")|

      assert HardwarePolicy.mojo_cond(:arch_eq, vendor: "amdgpu", arch: "mi355x") =~
               ~s|_accelerator_arch() == "amd:mi355x"|

      # Public Nx.Defn callback path rejects internal :hardware_policy consistently with compile/3
      assert_raise ArgumentError, ~r/unknown DarkFlameMaster option/, fn ->
        DarkFlameMaster.Dynamic.normalize_opts!(
          [device: :gpu, hardware_policy: sm103_strict],
          allow_nx_opts?: true
        )
      end
    end
  end

  describe "explicit B300 (sm_103a) and GB10 (sm_121a) policy and codegen" do
    test "B300 sm_103a routes FP8 NT native tcgen05, FP8 NN cuBLASLt, W4 MMA M<=64, and W4 GEMV NR=2" do
      opts = [target_accelerator: "nvidia:sm_103a", mojo_path: :disabled]
      policy = HardwarePolicy.resolve(opts)

      assert policy.arch == "sm_103"
      assert policy.cuda_sm80_mma? == true
      assert policy.cuda_sm103? == true
      assert policy.cuda_sm90? == false
      assert policy.apple_gpu? == false

      assert HardwarePolicy.decide(policy, :fp8_gemm, %{
               lhs_type: {:f8_e4m3fn, 8},
               out_type: {:bf, 16},
               transpose_b?: true,
               aligned?: true
             }) == :native_bf16

      assert HardwarePolicy.decide(policy, :fp8_gemm, %{
               lhs_type: {:f8_e4m3fn, 8},
               out_type: {:bf, 16},
               transpose_b?: false,
               aligned?: true
             }) == :vendor_cublaslt

      fa = Nx.template({64, 64}, :f8_e4m3fn)
      fb = Nx.template({64, 64}, :f8_e4m3fn)

      # FP8 NT -> bf16 emits native tcgen05 matmul[transpose_b=True] for sm_103 and excludes sm_103 from vendor_matmul elif
      src_nt =
        DarkFlameMaster.to_graph(&fp8_nt_bf16/2, [fa, fb], device: :gpu)
        |> Codegen.GPU.generate(opts)

      assert src_nt =~ "matmul[transpose_b=True]"
      [elif_native | _] = Regex.run(~r/elif[^\n]*sm_90[^\n]*/, src_nt)
      assert elif_native =~ ~s|_accelerator_arch() == "nvidia:sm_103"|
      [elif_vendor_nt | _] = Regex.run(~r/elif[^\n]*sm_89[^\n]*/, src_nt)
      refute elif_vendor_nt =~ "sm_103"

      # FP8 NN -> bf16 and f32 route sm_103 to cuBLASLt vendor_matmul (never native sm_100 fallback)
      for fun <- [&fp8_nn_bf16/2, &fp8_nn_f32/2] do
        src_nn =
          DarkFlameMaster.to_graph(fun, [fa, fb], device: :gpu)
          |> Codegen.GPU.generate(opts)

        assert src_nn =~ "vendor_matmul[transpose_b=True]"
        [vendor_cond | _] = Regex.run(~r/(?:comptime if|elif)[^\n]*sm_89[^\n]*/, src_nn)
        assert vendor_cond =~ ~s|_accelerator_arch() == "nvidia:sm_103"|

        if fun == (&fp8_nn_bf16/2) do
          [native_f16_cond | _] = Regex.run(~r/comptime if[^\n]*sm_100[^\n]*/, src_nn)
          refute native_f16_cond =~ "sm_103"
        end
      end

      # Dense W4 MMA caps at M <= 64 on sm_103a (M=64 uses MMA, M=128 falls through to dequant + vendor_blas)
      qw = qw_template(12288, 4096, :bf16)

      g_64 =
        DarkFlameMaster.to_graph(&qmm_plain/2, [Nx.template({64, 4096}, :bf16), qw], device: :gpu)

      g_128 =
        DarkFlameMaster.to_graph(&qmm_plain/2, [Nx.template({128, 4096}, :bf16), qw],
          device: :gpu
        )

      assert Codegen.GPU.generate(g_64, opts) =~ "_dfm_gpu_qmm_gemm_w4_cuda_mma["
      refute Codegen.GPU.generate(g_64, opts) =~ "_dfm_gpu_quant_dequantize["
      assert Codegen.GPU.generate(g_128, opts) =~ "_dfm_gpu_quant_dequantize["
      refute Codegen.GPU.generate(g_128, opts) =~ "_dfm_gpu_qmm_gemm_w4_cuda_mma["

      # W4 GEMV uses NR=2 without residual and NR=1 with residual
      g_1 =
        DarkFlameMaster.to_graph(&qmm_plain/2, [Nx.template({1, 4096}, :bf16), qw], device: :gpu)

      g_1_res =
        DarkFlameMaster.to_graph(
          &qmm_res/3,
          [Nx.template({1, 4096}, :bf16), qw, Nx.template({1, 12288}, :bf16)],
          device: :gpu
        )

      assert Codegen.GPU.generate(g_1, opts) =~
               "_dfm_gpu_qmm_gemv_w4[DType.bfloat16, DType.bfloat16, DType.bfloat16, 64, True, False, 2, 1]"

      assert Codegen.GPU.generate(g_1_res, opts) =~
               "_dfm_gpu_qmm_gemv_w4[DType.bfloat16, DType.bfloat16, DType.bfloat16, 64, True, True, 1, 1]"
    end

    test "GB10 sm_121a allows W4 MMA through M<=512, uses W4 GEMV NR=1, and preserves f32 TF32 route" do
      opts = [target_accelerator: "nvidia:sm_121a", mojo_path: :disabled]
      policy = HardwarePolicy.resolve(opts)

      assert policy.arch == "sm_121"
      assert policy.geometry.unified_mem == true
      assert policy.geometry.supports_host_wrap == false
      assert policy.cuda_sm80_mma? == true

      qw = qw_template(12288, 4096, :bf16)

      g_512 =
        DarkFlameMaster.to_graph(&qmm_plain/2, [Nx.template({512, 4096}, :bf16), qw],
          device: :gpu
        )

      g_1024 =
        DarkFlameMaster.to_graph(&qmm_plain/2, [Nx.template({1024, 4096}, :bf16), qw],
          device: :gpu
        )

      g_1 =
        DarkFlameMaster.to_graph(&qmm_plain/2, [Nx.template({1, 4096}, :bf16), qw], device: :gpu)

      assert Codegen.GPU.generate(g_512, opts) =~ "_dfm_gpu_qmm_gemm_w4_cuda_mma["
      refute Codegen.GPU.generate(g_512, opts) =~ "_dfm_gpu_quant_dequantize["
      assert Codegen.GPU.generate(g_1024, opts) =~ "_dfm_gpu_quant_dequantize["
      refute Codegen.GPU.generate(g_1024, opts) =~ "_dfm_gpu_qmm_gemm_w4_cuda_mma["

      assert Codegen.GPU.generate(g_1, opts) =~
               "_dfm_gpu_qmm_gemv_w4[DType.bfloat16, DType.bfloat16, DType.bfloat16, 64, True, False, 1, 1]"

      # GB10 f32 TF32 stays on linalg.matmul (not vendor_blas[use_tf32=True]) until measured on device
      g_f32 =
        DarkFlameMaster.to_graph(
          &f32_gemm/2,
          [Nx.template({64, 64}, :f32), Nx.template({64, 64}, :f32)],
          device: :gpu
        )

      src_f32 = Codegen.GPU.generate(g_f32, opts)
      assert src_f32 =~ "matmul("
      refute src_f32 =~ "use_tf32=True"
    end
  end

  describe "generate/2 and scratch_layout/2 policy parity and multi-target coverage" do
    test "generate/2 and scratch_layout/2 agree across every target and M crossover" do
      qw = qw_template(12288, 4096, :bf16)

      graphs = %{
        64 =>
          DarkFlameMaster.to_graph(&qmm_plain/2, [Nx.template({64, 4096}, :bf16), qw],
            device: :gpu
          ),
        128 =>
          DarkFlameMaster.to_graph(&qmm_plain/2, [Nx.template({128, 4096}, :bf16), qw],
            device: :gpu
          ),
        256 =>
          DarkFlameMaster.to_graph(&qmm_plain/2, [Nx.template({256, 4096}, :bf16), qw],
            device: :gpu
          ),
        512 =>
          DarkFlameMaster.to_graph(&qmm_plain/2, [Nx.template({512, 4096}, :bf16), qw],
            device: :gpu
          )
      }

      targets = [
        {"sm_80", %{64 => :mma, 128 => :mma, 256 => :mma, 512 => :mma}},
        {"sm_90a", %{64 => :mma, 128 => :mma, 256 => :deq, 512 => :deq}},
        {"sm_103a", %{64 => :mma, 128 => :deq, 256 => :deq, 512 => :deq}},
        {"sm_120a", %{64 => :mma, 128 => :mma, 256 => :mma, 512 => :mma}},
        {"sm_121a", %{64 => :mma, 128 => :mma, 256 => :mma, 512 => :mma}},
        {"gfx942", %{64 => :deq, 128 => :deq, 256 => :deq, 512 => :deq}},
        {"gfx1100", %{64 => :deq, 128 => :deq, 256 => :deq, 512 => :deq}},
        {"apple-m5-metal4", %{64 => :m5, 128 => :m5, 256 => :m5, 512 => :m5}}
      ]

      for {accel, expectations} <- targets, {m, mode} <- expectations do
        opts = [target_accelerator: accel, mojo_path: :disabled]
        g = Map.fetch!(graphs, m)
        layout = Codegen.GPU.scratch_layout(g, opts)
        src = Codegen.GPU.generate(g, opts)

        case mode do
          :mma ->
            assert src =~ "_dfm_gpu_qmm_gemm_w4_cuda_mma["
            refute src =~ "_dfm_gpu_quant_dequantize["

            assert layout.quant_offsets == %{} or
                     not Map.has_key?(Map.values(layout.quant_offsets) |> hd(), :w_deq)

          :m5 ->
            assert src =~ "_dfm_gpu_qmm_gemm_w4_apple_m5["
            refute src =~ "_dfm_gpu_quant_dequantize["
            assert layout.total_bytes == 0

          :deq ->
            assert src =~ "_dfm_gpu_quant_dequantize["
            refute src =~ "_dfm_gpu_qmm_gemm_w4_cuda_mma["
            assert layout.total_bytes > 0
            assert Enum.any?(Map.values(layout.quant_offsets), &Map.has_key?(&1, :w_deq))
        end
      end
    end

    test "cross-target codegen emits valid self-contained Mojo for all 8 GPU architectures" do
      fa = Nx.template({64, 64}, :f8_e4m3fn)
      fb = Nx.template({64, 64}, :f8_e4m3fn)
      g_fp8_nt = DarkFlameMaster.to_graph(&fp8_nt_bf16/2, [fa, fb], device: :gpu)
      g_fp8_nn = DarkFlameMaster.to_graph(&fp8_nn_bf16/2, [fa, fb], device: :gpu)
      qw = qw_template(128, 128, :bf16)

      g_qmm =
        DarkFlameMaster.to_graph(&qmm_plain/2, [Nx.template({32, 128}, :bf16), qw], device: :gpu)

      for accel <- [
            "sm_80",
            "sm_90a",
            "sm_103a",
            "sm_120a",
            "sm_121a",
            "gfx942",
            "gfx1100",
            "apple-m5-metal4"
          ] do
        opts = [target_accelerator: accel, mojo_path: :disabled]

        for g <- [g_fp8_nt, g_fp8_nn, g_qmm] do
          src = Codegen.GPU.generate(g, opts)
          assert src =~ ~s|@export("dfm_gpu_exec")|
          assert src =~ ~s|@export("dfm_gpu_init")|
          assert src =~ ~s|@export("dfm_gpu_destroy")|
        end
      end
    end
  end
end
