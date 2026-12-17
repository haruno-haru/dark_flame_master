defmodule DarkFlameMaster.HardwareIntegrationTest do
  use ExUnit.Case, async: true

  alias DarkFlameMaster.{AOT, Hardware, Toolchain}
  alias Silico.GPU.Types.Device, as: GPUDevice

  describe "extract_required_cpu_features/1" do
    test "parses x86_64 psABI levels, aliases, transitive negations, and many-to-one tokens" do
      v2 = """
      --target-triple x86_64-unknown-linux-gnu
      --target-cpu x86-64-v2
      --target-features +cmov,+crc32,+cx16,+cx8,+fxsr,+mmx,+popcnt,+sahf,+sse,+sse2,+sse3,+sse4.1,+sse4.2,+ssse3,+x87
      """

      assert Hardware.extract_required_cpu_features(v2) == [
               :cx16,
               :lahf_lm,
               :popcnt,
               :sse,
               :sse2,
               :sse3,
               :sse4_1,
               :sse4_2,
               :ssse3
             ]

      # Negating parent feature -avx512f transitively disables avx512bw/cd/dq/vl/vnni/bf16/fp16/avx10
      v4_neg_parent = """
      --target-triple = x86_64-unknown-linux-gnu
      --target-cpu x86-64-v4
      --target-features=+avx,+avx2,+bmi,+bmi2,+f16c,+fma,+lzcnt,+movbe,+xsave,+avx512f,+avx512bw,+avx512cd,+avx512dq,+avx512vl,+avx512vnni,+avx10.1-512,+amx-tile,+amx-bf16,-avx512f,-amx-tile
      """

      feats = Hardware.extract_required_cpu_features(v4_neg_parent)
      assert :avx2 in feats
      assert :bmi1 in feats
      refute :avx512f in feats
      refute :avx512bw in feats
      refute :avx512_vnni in feats
      refute :avx10 in feats
      refute :amx_tile in feats
      refute :amx_bf16 in feats

      # Disabling one AVX10 sub-width must not erase another enabled AVX10 token
      avx10_partial = """
      --target-triple x86_64-unknown-linux-gnu
      --target-features +avx10.1-256,+avx10.1-512,-avx10.1-512
      """

      assert Hardware.extract_required_cpu_features(avx10_partial) == [:avx10]
    end

    test "parses aarch64 features, excludes kernel-gated hints, and propagates transitive negations" do
      a720 = """
      --target-triple aarch64-unknown-linux-gnu
      --target-cpu cortex-a720
      --target-features +bf16,+complxnum,+crc,+dotprod,+fp-armv8,+fp16fml,+fullfp16,+i8mm,+jsconv,+lse,+mte,+neon,+pauth,+rcpc,+sb,+ssbs,+sve,+sve2,+bti
      """

      assert Hardware.extract_required_cpu_features(a720) == [
               :bf16,
               :crc32,
               :dotprod,
               :fcma,
               :fhm,
               :fp16,
               :i8mm,
               :jscvt,
               :lse,
               :neon,
               :rcpc,
               :sve,
               :sve2
             ]

      # Negating -sve disables sve2; negating -sme disables sme2/sme2p1/sme_*
      neg_matrix = """
      --target-triple arm64-apple-darwin24.0.0
      --target-features +neon,+bf16,+i8mm,+sve,+sve2,+sme,+sme2,+sme2p1,+sme-b16b16,+sme-f16f16,+sme-f64f64,+sme-i16i64,-sve,-sme
      """

      assert Hardware.extract_required_cpu_features(neg_matrix) == [:bf16, :i8mm, :neon]

      # Re-enabling after disable works left-to-right
      re_enabled = """
      --target-triple arm64-apple-darwin24.0.0
      --target-features +neon,+sme,+sme2,-sme2,+sme2
      """

      assert Hardware.extract_required_cpu_features(re_enabled) == [:neon, :sme, :sme2]
    end
  end

  describe "check_cpu_features_against_topology/2" do
    test "reports missing ISA features and handles degraded or partial topologies safely" do
      topo = %{
        probe: %{method: :nif},
        isa: %{features: [:neon, :lse, :fp16, :dotprod]}
      }

      assert :ok == Hardware.check_cpu_features_against_topology([:neon, :fp16], topo)

      assert {:error, [:bf16, :i8mm]} ==
               Hardware.check_cpu_features_against_topology([:neon, :i8mm, :bf16, :bf16], topo)

      beam_topo = %{probe: %{method: :beam}, isa: %{features: []}}
      assert :ok == Hardware.check_cpu_features_against_topology([:neon, :bf16], beam_topo)

      assert :ok == Hardware.check_cpu_features_against_topology([:neon], %{probe: nil, isa: nil})
    end
  end

  describe "compute_default_cpu_threads/2" do
    test "caps to physical cores on SMT hosts, affinity masks, and float or integer cgroup quotas" do
      smt_cpus =
        for c <- 0..15, sib <- [0, 1] do
          %{
            id: c + sib * 16,
            online: true,
            package_id: 0,
            die_id: 0,
            cluster_id: div(c, 8),
            core_id: c
          }
        end

      smt_topo = %{
        physical_cores: 16,
        logical_cpus: 32,
        cpus: smt_cpus,
        affinity: %{cpu_ids: Enum.to_list(0..31), cgroup_cpu_quota: nil}
      }

      assert Hardware.compute_default_cpu_threads(smt_topo, 32) == 16
      assert Hardware.compute_default_cpu_threads(smt_topo, 8) == 8

      # Pinned to 2 SMT siblings of the same physical core (0 and 16)
      pinned_one_core = put_in(smt_topo, [:affinity, :cpu_ids], [0, 16])
      assert Hardware.compute_default_cpu_threads(pinned_one_core, 32) == 1

      # Pinned to 4 distinct physical cores
      pinned_four = put_in(smt_topo, [:affinity, :cpu_ids], [0, 1, 2, 3])
      assert Hardware.compute_default_cpu_threads(pinned_four, 32) == 4

      # Float cgroup CPU quota
      throttled_float =
        put_in(smt_topo, [:affinity, :cgroup_cpu_quota], %{
          quota_us: 250_000,
          period_us: 100_000,
          effective_cpus: 2.5
        })

      assert Hardware.compute_default_cpu_threads(throttled_float, 32) == 3

      # Integer cgroup CPU quota (must not crash with FunctionClauseError)
      throttled_int =
        put_in(smt_topo, [:affinity, :cgroup_cpu_quota], %{
          quota_us: 200_000,
          period_us: 100_000,
          effective_cpus: 2
        })

      assert Hardware.compute_default_cpu_threads(throttled_int, 32) == 2

      # Partial map without :affinity does not crash
      assert Hardware.compute_default_cpu_threads(%{physical_cores: 6}, 12) == 6

      # Live call returns a sane positive count bounded by online schedulers
      live = Hardware.default_cpu_threads()
      assert is_integer(live) and live >= 1 and live <= System.schedulers_online()
    end
  end

  describe "Linux unified-memory GPU auto detection" do
    test "matches real Silico.GPU Device structs with string vendors and strict :ready state" do
      amd_apu = %GPUDevice{
        name: "AMD Integrated Graphics",
        kind: :integrated,
        bus: :pci,
        vendor: "AMD",
        state: :ready,
        roles: [:compute, :graphics],
        memory_model: :unified
      }

      amd_dgpu = %GPUDevice{
        name: "AMD Discrete GPU",
        kind: :discrete,
        bus: :pci,
        vendor: "AMD",
        state: :ready,
        roles: [:compute, :graphics],
        memory_model: :dedicated
      }

      amd_passthrough = %GPUDevice{
        name: "AMD Passthrough GPU",
        kind: :discrete,
        bus: :pci,
        vendor: "AMD",
        state: :passthrough,
        roles: [:compute],
        memory_model: :dedicated
      }

      amd_unbound = %GPUDevice{
        name: "AMD Unbound GPU",
        kind: :discrete,
        bus: :pci,
        vendor: "AMD",
        state: :unbound,
        roles: [:compute],
        memory_model: :dedicated
      }

      nv_dgpu = %GPUDevice{
        name: "NVIDIA Discrete GPU",
        kind: :discrete,
        bus: :pci,
        vendor: "NVIDIA",
        state: :ready,
        roles: [:compute],
        memory_model: :dedicated
      }

      nv_offline = %GPUDevice{
        name: "NVIDIA Offline GPU",
        kind: :discrete,
        bus: :pci,
        vendor: "NVIDIA",
        state: :offline,
        roles: [:compute],
        memory_model: :dedicated
      }

      nv_jetson = %GPUDevice{
        name: "NVIDIA Integrated GPU",
        kind: :integrated,
        bus: :soc,
        vendor: "NVIDIA",
        state: :ready,
        roles: [:compute, :graphics],
        memory_model: :unified
      }

      display_only = %GPUDevice{
        name: "AMD Display GPU",
        kind: :integrated,
        bus: :pci,
        vendor: "AMD",
        state: :ready,
        roles: [:graphics],
        memory_model: :unified
      }

      assert Hardware.has_unified_linux_compute_gpu?([amd_apu]) == true
      assert Hardware.has_unified_linux_compute_gpu?([nv_jetson]) == true
      assert Hardware.has_unified_linux_compute_gpu?([nv_dgpu]) == false
      assert Hardware.has_unified_linux_compute_gpu?([display_only]) == false

      # Passthrough, unbound, and offline GPUs are ignored so ready APU stays unambiguous
      assert Hardware.linux_gpu_unambiguously_unified?(
               [amd_apu, amd_passthrough, amd_unbound, nv_offline],
               "hip"
             ) == true

      # Hybrid AMD APU + NVIDIA dGPU: API-scoped matching works cleanly
      hybrid_cross = [amd_apu, nv_dgpu]
      assert Hardware.has_unified_linux_compute_gpu?(hybrid_cross) == true
      assert Hardware.linux_gpu_unambiguously_unified?(hybrid_cross, "hip") == true
      assert Hardware.linux_gpu_unambiguously_unified?(hybrid_cross, "cuda") == false

      # Same-vendor AMD APU + ready AMD dGPU: conservatively stay discrete
      hybrid_same = [amd_apu, amd_dgpu]
      assert Hardware.linux_gpu_unambiguously_unified?(hybrid_same, "hip") == false
    end
  end

  describe "offline AOT manifest ISA validation" do
    test "records required_cpu_features and rejects missing, tampered, or invalid metadata offline" do
      dir =
        Path.join(
          System.tmp_dir!(),
          "dfm_isa_aot_#{System.unique_integer([:positive, :monotonic])}"
        )

      on_exit(fn -> File.rm_rf(dir) end)

      src = """
      from std.ffi import c_int

      @export("dfm_isa_probe_add")
      def dfm_isa_probe_add(
          inputs: Pointer[UInt64, MutAnyOrigin],
          outputs: Pointer[UInt64, MutAnyOrigin],
      ) abi("C") -> c_int:
          var a = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(inputs[unsafe_offset=0]))
          var dst = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(outputs[unsafe_offset=0]))
          dst[unsafe_offset=0] = a[unsafe_offset=0] + Float32(1.0)
          return 0
      """

      {:ok, _summary} =
        AOT.precompile([{:mojo, src, symbol: "dfm_isa_probe_add"}], output_dir: dir)

      manifest = Toolchain.read_manifest(dir)
      key = Toolchain.source_key(:cpu, src)
      meta = manifest.target_meta[key]
      assert is_list(meta.required_cpu_features)
      assert Enum.all?(meta.required_cpu_features, &Hardware.valid_feature_atom?/1)

      # Offline load succeeds on this host with mojo disabled
      assert {:ok, hit} =
               Toolchain.compile_shared_lib(src,
                 device: :cpu,
                 precompiled_dir: dir,
                 mojo_path: :disabled
               )

      assert hit.precompiled == true

      missing_feat =
        case :erlang.system_info(:system_architecture) |> List.to_string() do
          arch ->
            if String.contains?(arch, "aarch64") or String.contains?(arch, "arm64"),
              do: :avx512f,
              else: :sve2
        end

      missing_eff =
        if missing_feat == :avx512f do
          "--target-triple x86_64-unknown-linux-gnu\n--target-features +avx512f"
        else
          "--target-triple aarch64-unknown-linux-gnu\n--target-features +sve2"
        end

      manifest_path = Path.join(dir, "manifest.etf")

      # 1. Explicit unsupported required_cpu_features rejected even with allow_native_precompiled
      tampered =
        put_in(manifest, [:target_meta, key, :required_cpu_features], [missing_feat])

      File.write!(manifest_path, :erlang.term_to_binary(tampered))
      DarkFlameMaster.Coordinator.clear_cache_tag(:manifest_cache)

      assert {:error, msg} =
               Toolchain.compile_shared_lib(src,
                 device: :cpu,
                 precompiled_dir: dir,
                 mojo_path: :disabled,
                 allow_native_precompiled: true
               )

      assert msg =~ "requires CPU ISA features"
      assert msg =~ inspect(missing_feat)

      # 2. Tampered empty required_cpu_features cannot bypass effective_target ISA requirements
      tampered_empty =
        put_in(manifest, [:target_meta, key], %{
          meta
          | required_cpu_features: [],
            effective_target: missing_eff
        })

      File.write!(manifest_path, :erlang.term_to_binary(tampered_empty))
      DarkFlameMaster.Coordinator.clear_cache_tag(:manifest_cache)

      assert {:error, empty_msg} =
               Toolchain.compile_shared_lib(src,
                 device: :cpu,
                 precompiled_dir: dir,
                 mojo_path: :disabled
               )

      assert empty_msg =~ "requires CPU ISA features"

      # 3. Legacy v2 entry omitting required_cpu_features derives from effective_target
      legacy_meta =
        meta
        |> Map.delete(:required_cpu_features)
        |> Map.put(:effective_target, missing_eff)

      legacy_manifest = put_in(manifest, [:target_meta, key], legacy_meta)
      File.write!(manifest_path, :erlang.term_to_binary(legacy_manifest))
      DarkFlameMaster.Coordinator.clear_cache_tag(:manifest_cache)

      assert {:error, legacy_msg} =
               Toolchain.compile_shared_lib(src,
                 device: :cpu,
                 precompiled_dir: dir,
                 mojo_path: :disabled
               )

      assert legacy_msg =~ "requires CPU ISA features"

      # 4. Invalid metadata values (strings, nil, booleans) rejected cleanly
      for bad_val <- [["not_an_atom"], [nil], [true], nil] do
        bad_manifest =
          put_in(manifest, [:target_meta, key, :required_cpu_features], bad_val)

        File.write!(manifest_path, :erlang.term_to_binary(bad_manifest))
        DarkFlameMaster.Coordinator.clear_cache_tag(:manifest_cache)

        assert {:error, bad_msg} =
                 Toolchain.compile_shared_lib(src,
                   device: :cpu,
                   precompiled_dir: dir,
                   mojo_path: :disabled
                 )

        assert bad_msg =~ "invalid required_cpu_features metadata"
      end
    end
  end
end
