defmodule DarkFlameMaster.HardwareIntegrationTest do
  use ExUnit.Case, async: false

  alias DarkFlameMaster.{AOT, Hardware, Kernel, NIF, Toolchain}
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

      # Disabling one AVX10 sub-width must not erase another enabled AVX10 token,
      # and enabling AVX10 retains its implied AVX-512/AVX2/AVX/SSE prerequisites.
      avx10_partial = """
      --target-triple x86_64-unknown-linux-gnu
      --target-features +avx10.1-256,+avx10.1-512,-avx10.1-512
      """

      avx10_feats = Hardware.extract_required_cpu_features(avx10_partial)
      assert :avx10 in avx10_feats

      assert avx10_feats == [
               :avx,
               :avx10,
               :avx2,
               :avx512_bf16,
               :avx512_fp16,
               :avx512_vnni,
               :avx512bw,
               :avx512cd,
               :avx512dq,
               :avx512f,
               :avx512vl,
               :f16c,
               :fma,
               :sse,
               :sse2,
               :sse3,
               :sse4_1,
               :sse4_2,
               :ssse3
             ]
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

      # Negating -sve disables sve2; negating -sme disables sme2/sme2p1/sme_* while
      # preserving LLVM-implied fullfp16 (:fp16) from prior +sve/+sme enables.
      neg_matrix = """
      --target-triple arm64-apple-darwin24.0.0
      --target-features +neon,+bf16,+i8mm,+sve,+sve2,+sme,+sme2,+sme2p1,+sme-b16b16,+sme-f16f16,+sme-f64f64,+sme-i16i64,-sve,-sme
      """

      assert Hardware.extract_required_cpu_features(neg_matrix) == [:bf16, :fp16, :i8mm, :neon]

      # Re-enabling after disable works left-to-right (sme implies bf16 and fullfp16)
      re_enabled = """
      --target-triple arm64-apple-darwin24.0.0
      --target-features +neon,+sme,+sme2,-sme2,+sme2
      """

      assert Hardware.extract_required_cpu_features(re_enabled) == [
               :bf16,
               :fp16,
               :neon,
               :sme,
               :sme2
             ]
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

  describe "heterogeneous CPU scheduling and affinity plan" do
    test "auto pins marginal asymmetric efficiency tails on Linux while preserving balanced big.LITTLE and dual-CCD" do
      # 12c asymmetric big.LITTLE (8x big cap 866..1024 + 4x little cap 279 -> little is 12.9% of compute, 27.2% per-core)
      asym_cpus =
        for id <- 0..11 do
          %{id: id, online: true, package_id: 0, die_id: 0, cluster_id: div(id, 4), core_id: id}
        end

      asym_topo = %{
        host: %{os: :linux, arch: :aarch64},
        physical_cores: 12,
        logical_cpus: 12,
        cpus: asym_cpus,
        affinity: %{cpu_ids: Enum.to_list(0..11), cgroup_cpu_quota: nil},
        perf_levels: [
          %{rank: 0, role: :super, microarch: "Cortex-A720", capacity: 1024, cpu_ids: [0, 1]},
          %{
            rank: 1,
            role: :performance,
            microarch: "Cortex-A720",
            capacity: 984,
            cpu_ids: [10, 11]
          },
          %{
            rank: 2,
            role: :performance,
            microarch: "Cortex-A720",
            capacity: 905,
            cpu_ids: [6, 7]
          },
          %{
            rank: 3,
            role: :performance,
            microarch: "Cortex-A720",
            capacity: 866,
            cpu_ids: [8, 9]
          },
          %{
            rank: 4,
            role: :efficiency,
            microarch: "Cortex-A520",
            capacity: 279,
            cpu_ids: [2, 3, 4, 5]
          }
        ]
      }

      big8_bin = Hardware.encode_cpu_ids([0, 1, 6, 7, 8, 9, 10, 11])

      assert Hardware.compute_cpu_execution_plan(asym_topo, 12, :auto) == %{
               threads: 8,
               cpu_ids_bin: big8_bin
             }

      assert Hardware.compute_cpu_execution_plan(asym_topo, 12, :performance) == %{
               threads: 8,
               cpu_ids_bin: big8_bin
             }

      assert Hardware.compute_cpu_execution_plan(asym_topo, 12, :all) == %{
               threads: 12,
               cpu_ids_bin: nil
             }

      # Already taskset to big8 -> no redundant affinity mask needed
      already_big8 = put_in(asym_topo, [:affinity, :cpu_ids], [0, 1, 6, 7, 8, 9, 10, 11])

      assert Hardware.compute_cpu_execution_plan(already_big8, 8, :auto) == %{
               threads: 8,
               cpu_ids_bin: nil
             }

      # Explicitly taskset to little4 -> honor user taskset instead of dropping all CPUs
      only_little4 = put_in(asym_topo, [:affinity, :cpu_ids], [2, 3, 4, 5])

      assert Hardware.compute_cpu_execution_plan(only_little4, 4, :auto) == %{
               threads: 4,
               cpu_ids_bin: nil
             }

      # 8c balanced big.LITTLE (4x cap 1024 + 4x cap 397 -> little is 27.9% of compute, 38.8% per-core)
      balanced_cpus =
        for id <- 0..7 do
          %{id: id, online: true, package_id: 0, die_id: 0, cluster_id: div(id, 4), core_id: id}
        end

      balanced_topo = %{
        host: %{os: :linux, arch: :aarch64},
        physical_cores: 8,
        logical_cpus: 8,
        cpus: balanced_cpus,
        affinity: %{cpu_ids: Enum.to_list(0..7), cgroup_cpu_quota: nil},
        perf_levels: [
          %{
            rank: 0,
            role: :performance,
            microarch: "Cortex-A76",
            capacity: 1024,
            cpu_ids: [4, 5, 6, 7]
          },
          %{
            rank: 1,
            role: :efficiency,
            microarch: "Cortex-A55",
            capacity: 397,
            cpu_ids: [0, 1, 2, 3]
          }
        ]
      }

      big4_bin = Hardware.encode_cpu_ids([4, 5, 6, 7])

      assert Hardware.compute_cpu_execution_plan(balanced_topo, 8, :auto) == %{
               threads: 8,
               cpu_ids_bin: nil
             }

      assert Hardware.compute_cpu_execution_plan(balanced_topo, 8, :performance) == %{
               threads: 4,
               cpu_ids_bin: big4_bin
             }

      # Dual-CCD X3D (identical microarch & L1, near-identical clocks, capacity: nil) keeps all 16 cores
      ccd_cpus =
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

      ccd_topo = %{
        host: %{os: :linux, arch: :x86_64},
        physical_cores: 16,
        logical_cpus: 32,
        cpus: ccd_cpus,
        affinity: %{cpu_ids: Enum.to_list(0..31), cgroup_cpu_quota: nil},
        perf_levels: [
          %{
            rank: 0,
            role: :performance,
            microarch: nil,
            capacity: nil,
            l1d_bytes: 32_768,
            l1i_bytes: 32_768,
            max_freq_khz: 5_450_000,
            cpu_ids: Enum.to_list(0..7) ++ Enum.to_list(16..23)
          },
          %{
            rank: 1,
            role: :efficiency,
            microarch: nil,
            capacity: nil,
            l1d_bytes: 32_768,
            l1i_bytes: 32_768,
            max_freq_khz: 5_250_000,
            cpu_ids: Enum.to_list(8..15) ++ Enum.to_list(24..31)
          }
        ]
      }

      assert Hardware.compute_cpu_execution_plan(ccd_topo, 32, :auto) == %{
               threads: 16,
               cpu_ids_bin: nil
             }

      assert Hardware.compute_cpu_execution_plan(ccd_topo, 32, :performance) == %{
               threads: 16,
               cpu_ids_bin: nil
             }

      # Intel hybrid P+E (L1 and frequency asymmetry) keeps all in :auto, pins P-cores in :performance
      intel_cpus =
        for c <- 0..15 do
          %{id: c, online: true, package_id: 0, die_id: 0, cluster_id: div(c, 8), core_id: c}
        end

      intel_topo = %{
        host: %{os: :linux, arch: :x86_64},
        physical_cores: 16,
        logical_cpus: 16,
        cpus: intel_cpus,
        affinity: %{cpu_ids: Enum.to_list(0..15), cgroup_cpu_quota: nil},
        perf_levels: [
          %{
            rank: 0,
            role: :performance,
            microarch: nil,
            capacity: 1024,
            l1d_bytes: 49_152,
            l1i_bytes: 32_768,
            max_freq_khz: 5_500_000,
            cpu_ids: Enum.to_list(0..7)
          },
          %{
            rank: 1,
            role: :efficiency,
            microarch: nil,
            capacity: 1024,
            l1d_bytes: 32_768,
            l1i_bytes: 65_536,
            max_freq_khz: 4_100_000,
            cpu_ids: Enum.to_list(8..15)
          }
        ]
      }

      assert Hardware.compute_cpu_execution_plan(intel_topo, 16, :auto) == %{
               threads: 16,
               cpu_ids_bin: nil
             }

      assert Hardware.compute_cpu_execution_plan(intel_topo, 16, :performance) == %{
               threads: 8,
               cpu_ids_bin: Hardware.encode_cpu_ids(Enum.to_list(0..7))
             }

      # macOS 2P+4E: :auto uses all 6 (with QoS), :performance caps to 2 without Linux cpu_ids_bin
      mac_topo = %{
        host: %{os: :macos, arch: :aarch64},
        physical_cores: 6,
        logical_cpus: 6,
        cpus:
          for(
            id <- 0..5,
            do: %{
              id: id,
              online: true,
              package_id: 0,
              die_id: 0,
              cluster_id: div(id, 4),
              core_id: id
            }
          ),
        affinity: %{cpu_ids: Enum.to_list(0..5), cgroup_cpu_quota: nil},
        perf_levels: [
          %{rank: 0, role: :performance, name: "Performance", cpu_ids: [4, 5]},
          %{rank: 1, role: :efficiency, name: "Efficiency", cpu_ids: [0, 1, 2, 3]}
        ]
      }

      assert Hardware.compute_cpu_execution_plan(mac_topo, 6, :auto) == %{
               threads: 6,
               cpu_ids_bin: nil
             }

      assert Hardware.compute_cpu_execution_plan(mac_topo, 6, :performance) == %{
               threads: 2,
               cpu_ids_bin: nil
             }

      assert Hardware.compute_cpu_execution_plan(mac_topo, 6, :all) == %{
               threads: 6,
               cpu_ids_bin: nil
             }
    end

    test "validates :cpu_scheduling options and rejects malformed cpu_ids_bin in NIF" do
      assert Hardware.cpu_scheduling_mode(cpu_scheduling: :auto) == :auto
      assert Hardware.cpu_scheduling_mode(cpu_scheduling: "performance") == :performance
      assert Hardware.cpu_scheduling_mode(cpu_scheduling: "ALL") == :all
      assert Hardware.cpu_scheduling_mode(cpu_scheduling: "") == :auto
      assert Hardware.cpu_scheduling_mode(cpu_scheduling: nil) == :auto

      assert_raise ArgumentError, ~r/invalid :cpu_scheduling/, fn ->
        Hardware.cpu_scheduling_mode(cpu_scheduling: :bogus)
      end

      assert Hardware.encode_cpu_ids([]) == nil
      assert Hardware.encode_cpu_ids([6, 0, 6, 1]) == <<0::little-32, 1::little-32, 6::little-32>>

      src = """
      from std.ffi import c_int

      @export("dfm_aff_check")
      def dfm_aff_check(
          inputs: Pointer[UInt64, MutAnyOrigin],
          outputs: Pointer[UInt64, MutAnyOrigin],
      ) abi("C") -> c_int:
          var a = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(inputs[unsafe_offset=0]))
          var dst = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(outputs[unsafe_offset=0]))
          dst[unsafe_offset=0] = a[unsafe_offset=0] + Float32(2.0)
          return 0
      """

      {:ok, k} = Kernel.compile(src, symbol: "dfm_aff_check", abi: :raw)
      in_bin = <<1.5::float-32-native>>

      assert {:ok, [<<3.5::float-32-native>>]} =
               NIF.cpu_invoke(nil, k.ref, [in_bin], [4], {}, 0, 1, nil)

      assert {:ok, [<<3.5::float-32-native>>]} =
               NIF.cpu_invoke(nil, k.ref, [in_bin], [4], {}, 0, 1, <<0::little-32>>)

      for bad_aff <- [<<1, 2, 3>>, :bad, <<70_000::little-32>>] do
        assert_raise ArgumentError, fn ->
          NIF.cpu_invoke(nil, k.ref, [in_bin], [4], {}, 0, 1, bad_aff)
        end
      end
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

      # Only CUDA Linux unified-memory platforms opt into :auto_unified host-register;
      # AMD HIP APUs already share system RAM natively via KFD GTT under :discrete.
      assert Hardware.auto_unified_eligible_api?("cuda") == true
      assert Hardware.auto_unified_eligible_api?("CUDA") == true
      assert Hardware.auto_unified_eligible_api?("hip") == false
      assert Hardware.auto_unified_eligible_api?("HIP") == false
      assert Hardware.auto_unified_eligible_api?("metal") == false
      assert Hardware.auto_unified_eligible_api?("") == false
      assert Hardware.linux_device_unified?("hip") == false
    end

    test "masks GPU discovery environment variables for CPU compilation on Linux" do
      cpu_env = Toolchain.build_env(:cpu)
      assert is_list(cpu_env)

      case :os.type() do
        {:unix, :linux} ->
          env_map = Map.new(cpu_env)
          assert env_map["ROCR_VISIBLE_DEVICES"] == ""
          assert env_map["HIP_VISIBLE_DEVICES"] == ""
          assert env_map["CUDA_VISIBLE_DEVICES"] == ""

        _ ->
          :ok
      end

      {:ok, mojo} = Toolchain.find_mojo()
      assert {:ok, eff_cpu} = Toolchain.effective_target(mojo, [], :cpu)
      assert is_binary(eff_cpu) and eff_cpu != ""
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

  describe "CPU thread pool propagation, concurrent callers, and fast put_slice" do
    test "DFM_CPU_THREADS controls multi-stage CPU kernels and handles concurrent callers safely" do
      key = Nx.Random.key(7701)
      {w_f32, key} = Nx.Random.normal(key, 0.0, 0.25, shape: {128, 128}, type: :f32)
      {x_f32, _key} = Nx.Random.normal(key, 0.0, 0.5, shape: {1, 128}, type: :f32)

      qw =
        DarkFlameMaster.Quantization.quantize(Nx.as_type(w_f32, :bf16), bits: 4, group_size: 64)

      x = Nx.as_type(x_f32, :bf16)

      fun = fn a, q ->
        y = DarkFlameMaster.Quantization.matmul(a, q)
        Nx.add(y, Nx.reduce_max(y, axes: [-1], keep_axes: true))
      end

      compiled = DarkFlameMaster.compile(fun, [x, qw], device: :cpu)
      prev_env = System.get_env("DFM_CPU_THREADS")

      try do
        outs =
          for n <- [1, 2, 4] do
            System.put_env("DFM_CPU_THREADS", Integer.to_string(n))
            assert Hardware.cpu_execution_plan().threads == n
            compiled.(x, qw) |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.as_type(:f32)
          end

        System.put_env("DFM_CPU_THREADS", "0")

        assert_raise ArgumentError, ~r/invalid :cpu_threads/, fn ->
          Hardware.cpu_execution_plan()
        end

        System.put_env("DFM_CPU_THREADS", "invalid")

        assert_raise ArgumentError, ~r/invalid :cpu_threads/, fn ->
          Hardware.cpu_execution_plan()
        end

        [base | rest] = outs

        for o <- rest do
          diff = base |> Nx.subtract(o) |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number()
          assert diff == 0.0
        end

        # 8 concurrent BEAM tasks hammer persistent DfmCpuPool + local work-stealing fallback
        System.put_env("DFM_CPU_THREADS", "4")

        results =
          1..8
          |> Task.async_stream(
            fn _ ->
              Enum.each(1..12, fn _ ->
                got = compiled.(x, qw) |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.as_type(:f32)
                diff = base |> Nx.subtract(got) |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number()
                assert diff == 0.0
              end)

              :ok
            end,
            max_concurrency: 8,
            timeout: 60_000
          )
          |> Enum.to_list()

        assert Enum.all?(results, &(&1 == {:ok, :ok}))
      after
        if prev_env == nil do
          System.delete_env("DFM_CPU_THREADS")
        else
          System.put_env("DFM_CPU_THREADS", prev_env)
        end
      end
    end

    test "CPU put_slice memmove fast path matches Evaluator for contiguous, dynamic, clamped, and non-contiguous slices" do
      # 1. Contiguous 4D KV-cache update with dynamic pos (including negative & OOB clamping)
      cache = Nx.iota({1, 16, 4, 32}, type: :bf16)
      patch = Nx.broadcast(Nx.tensor(42.5, type: :bf16), {1, 1, 4, 32})
      pos_tpl = Nx.template({}, :s64)

      kv_fun = fn c, p, s -> Nx.put_slice(c, [0, p, 0, 0], s) end
      kv_src = DarkFlameMaster.to_mojo(kv_fun, [cache, pos_tpl, patch], device: :cpu)
      assert kv_src =~ "memmove"

      compiled_kv = DarkFlameMaster.compile(kv_fun, [cache, pos_tpl, patch], device: :cpu)

      for pos <- [-5, 0, 7, 15, 99] do
        p = Nx.tensor(pos, type: :s64)
        got = compiled_kv.(cache, p, patch) |> Nx.as_type(:f32)

        ref =
          Nx.Defn.jit_apply(kv_fun, [cache, p, patch], compiler: Nx.Defn.Evaluator)
          |> Nx.as_type(:f32)

        diff = got |> Nx.subtract(ref) |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number()
        assert diff == 0.0
      end

      # 2. Non-contiguous 2D interior patch
      mat = Nx.iota({8, 8}, type: :f32)
      sub = Nx.tensor([[100.0, 101.0], [102.0, 103.0]], type: :f32)
      patch_fun = fn m, s -> Nx.put_slice(m, [2, 3], s) end
      got_nc = Nx.Defn.jit_apply(patch_fun, [mat, sub], compiler: DarkFlameMaster, device: :cpu)
      ref_nc = Nx.Defn.jit_apply(patch_fun, [mat, sub], compiler: Nx.Defn.Evaluator)
      assert Nx.to_number(Nx.reduce_max(Nx.abs(Nx.subtract(got_nc, ref_nc)))) == 0.0
    end
  end
end
