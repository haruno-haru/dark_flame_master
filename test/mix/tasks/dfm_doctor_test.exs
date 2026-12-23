defmodule Mix.Tasks.Dfm.DoctorTest do
  use ExUnit.Case, async: false

  import ExUnit.CaptureIO

  alias DarkFlameMaster.Toolchain
  alias Mix.Tasks.Dfm.Doctor

  defp fresh_tmp_dir(prefix) do
    dir =
      Path.join(
        System.tmp_dir!(),
        "#{prefix}_#{System.unique_integer([:positive, :monotonic])}"
      )

    File.mkdir_p!(dir)
    on_exit(fn -> File.rm_rf(dir) end)
    dir
  end

  defp with_os_env(overrides, fun) when is_map(overrides) and is_function(fun, 0) do
    prev = Map.new(overrides, fn {k, _} -> {k, System.get_env(k)} end)

    try do
      Enum.each(overrides, fn
        {k, nil} -> System.delete_env(k)
        {k, v} -> System.put_env(k, v)
      end)

      fun.()
    after
      Enum.each(prev, fn
        {k, nil} -> System.delete_env(k)
        {k, v} -> System.put_env(k, v)
      end)
    end
  end

  defp with_app_env(overrides, fun) when is_list(overrides) and is_function(fun, 0) do
    prev =
      Enum.map(overrides, fn {k, _} ->
        {k, Application.fetch_env(:dark_flame_master, k)}
      end)

    try do
      Enum.each(overrides, fn
        {k, :delete} -> Application.delete_env(:dark_flame_master, k)
        {k, v} -> Application.put_env(:dark_flame_master, k, v)
      end)

      fun.()
    after
      Enum.each(prev, fn
        {k, :error} -> Application.delete_env(:dark_flame_master, k)
        {k, {:ok, v}} -> Application.put_env(:dark_flame_master, k, v)
      end)
    end
  end

  defp write_standalone_stub_lib!(path) do
    cc =
      System.find_executable("cc") || System.find_executable("clang") ||
        System.find_executable("gcc")

    src = path <> ".c"
    File.write!(src, "int dfm_doctor_stub(void) { return 0; }\n")

    try do
      args =
        case :os.type() do
          {:unix, :darwin} -> ["-dynamiclib", "-O1", "-o", path, src]
          _ -> ["-shared", "-fPIC", "-O1", "-o", path, src]
        end

      {out, 0} = System.cmd(cc, args, stderr_to_stdout: true)
      _ = out
      :ok
    after
      File.rm(src)
    end
  end

  defp host_effective_target do
    case String.split(Toolchain.host_os_arch_abi(), "-", parts: 3) do
      ["darwin", arch, _] -> "--target-triple #{arch}-apple-darwin"
      ["linux", arch, "musl"] -> "--target-triple #{arch}-unknown-linux-musl"
      ["linux", arch, _] -> "--target-triple #{arch}-unknown-linux-gnu"
      _ -> "--target-triple aarch64-unknown-linux-gnu"
    end
  end

  defp write_standalone_manifest!(dir, overrides \\ %{}, opts \\ []) do
    lib_name =
      case :os.type() do
        {:unix, :darwin} -> "libdfm_sample.dylib"
        _ -> "libdfm_sample.so"
      end

    manifest =
      Map.merge(
        %{
          version: 2,
          cache_schema: Toolchain.cache_schema(),
          nif_abi: Toolchain.nif_abi(),
          os_arch_abi: Toolchain.host_os_arch_abi(),
          mojo_semver: {1, 3},
          runtime_required: false,
          apple_fallback_gpu: false,
          apple_metal4_mma: false,
          entries: %{"sample_key" => lib_name},
          target_meta: %{
            "sample_key" => %{
              device: :cpu,
              standalone: true,
              effective_target: host_effective_target(),
              target_flags: [],
              native_host_cpu: false,
              apple_metal4_mma: false,
              required_cpu_features: []
            }
          }
        },
        overrides
      )

    if Keyword.get(opts, :write_artifact, true) do
      write_standalone_stub_lib!(Path.join(dir, lib_name))
    end

    File.write!(Path.join(dir, "manifest.etf"), :erlang.term_to_binary(manifest))
    manifest
  end

  describe "CLI argument validation" do
    test "rejects unknown options and unexpected positional arguments" do
      assert_raise Mix.Error, ~r/invalid options for mix dfm\.doctor/, fn ->
        Doctor.run(["--unknown-flag"])
      end

      assert_raise Mix.Error, ~r/unexpected positional arguments for mix dfm\.doctor/, fn ->
        Doctor.run(["unexpected_arg"])
      end
    end
  end

  describe "live diagnostics" do
    test "runs all diagnostic sections cleanly with --no-gpu and --strict" do
      output =
        capture_io(fn ->
          assert :ok == Doctor.run(["--no-gpu", "--strict"])
        end)

      assert output =~ "DarkFlameMaster Doctor"
      assert output =~ "Elixir / OTP & NIF"
      assert output =~ "[ok] Elixir #{System.version()} / Erlang/OTP #{System.otp_release()}"
      assert output =~ "[ok] NIF loaded (ABI v#{Toolchain.nif_abi()}, libc: "
      assert output =~ "Mojo / MAX Toolchain"
      assert output =~ "[ok] Mojo: "
      assert output =~ "[>= 1.3.0]"
      assert output =~ "Standalone CPU AOT linker:"
      assert output =~ "CPU Topology & ISA"
      assert output =~ "Host CPU:"
      assert output =~ "CPU thread plan:"
      assert output =~ "Compute ISA:"
      assert output =~ "GPU Discovery"
      assert output =~ "Hardware GPUs (Silico.GPU):"
      assert output =~ "[ok] GPU runtime: skipped (--no-gpu)"
      assert output =~ "Cache & Precompiled AOT"
      assert output =~ "Cache directory:"
      assert output =~ "Precompiled AOT:"
      assert output =~ "0 fail"
    end

    @tag :gpu
    test "runs live GPU runtime discovery cleanly with --strict" do
      output =
        capture_io(fn ->
          assert :ok == Doctor.run(["--strict"])
        end)

      assert output =~ "GPU Discovery"
      assert output =~ "[ok] GPU runtime:"
      refute output =~ "skipped (--no-gpu)"

      if output =~ "GPU 0:" do
        assert output =~ "api:"
        assert output =~ "memory:"
        assert output =~ "VRAM:"
        assert output =~ "max_streams:"
      end

      assert output =~ "0 fail"
    end
  end

  describe "missing and outdated Mojo fallback behavior" do
    test "missing Mojo without precompiled_dir reports failure and fails --strict" do
      missing_mojo = Path.join(fresh_tmp_dir("dfm_doc_missing_mojo"), "no_such_mojo")

      with_os_env(
        %{"DFM_MOJO_PATH" => missing_mojo, "DFM_PRECOMPILED_DIR" => nil},
        fn ->
          with_app_env([mojo_path: :delete, precompiled_dir: :delete], fn ->
            output =
              capture_io(fn ->
                assert :ok == Doctor.run(["--no-gpu"])
              end)

            assert output =~ "[fail] Mojo:"
            assert output =~ "Hint: install Mojo >= 1.3.0"
            assert output =~ "1 fail"

            strict_out =
              capture_io(fn ->
                assert_raise Mix.Error, ~r/mix dfm\.doctor --strict failed/, fn ->
                  Doctor.run(["--no-gpu", "--strict"])
                end
              end)

            assert strict_out =~ "[fail] Mojo:"
          end)
        end
      )
    end

    test "disabled Mojo with valid standalone precompiled_dir downgrades to warning and passes --strict" do
      precompiled = fresh_tmp_dir("dfm_doc_precompiled")
      write_standalone_manifest!(precompiled)

      with_os_env(
        %{"DFM_MOJO_PATH" => nil, "DFM_PRECOMPILED_DIR" => precompiled},
        fn ->
          with_app_env([mojo_path: :disabled, precompiled_dir: :delete], fn ->
            output =
              capture_io(fn ->
                assert :ok == Doctor.run(["--strict"])
              end)

            assert output =~ "[warn] Mojo: not available"
            assert output =~ "using precompiled AOT artifacts"
            assert output =~ "[ok] GPU runtime: not bundled (standalone CPU-only precompiled AOT)"
            assert output =~ "[ok] Precompiled AOT: #{precompiled}"
            assert output =~ "manifest.etf v2, 1 kernel(s)"
            assert output =~ "standalone zero-runtime CPU"
            assert output =~ "0 fail"
          end)
        end
      )
    end

    test "outdated Mojo binary reports failure with upgrade hint and fails --strict" do
      bin_dir = fresh_tmp_dir("dfm_doc_old_mojo")
      fake_mojo = Path.join(bin_dir, "mojo")
      File.write!(fake_mojo, "#!/bin/sh\necho 'mojo 1.2.0 (00000000)'\n")
      File.chmod!(fake_mojo, 0o755)

      with_os_env(%{"DFM_MOJO_PATH" => fake_mojo}, fn ->
        with_app_env([mojo_path: :delete], fn ->
          output =
            capture_io(fn ->
              assert_raise Mix.Error, ~r/mix dfm\.doctor --strict failed/, fn ->
                Doctor.run(["--no-gpu", "--strict"])
              end
            end)

          assert output =~ "[fail] Mojo: mojo 1.2.0 (00000000) (#{fake_mojo})"
          assert output =~ "does not meet >= 1.3.0 requirement"
          assert output =~ "Hint: upgrade Mojo/MAX"
        end)
      end)
    end

    test "outdated Mojo downgrades to warning and passes --strict when verified precompiled AOT is ready" do
      bin_dir = fresh_tmp_dir("dfm_doc_old_mojo_aot")
      fake_mojo = Path.join(bin_dir, "mojo")
      File.write!(fake_mojo, "#!/bin/sh\necho 'mojo 1.2.0 (00000000)'\n")
      File.chmod!(fake_mojo, 0o755)

      precompiled = fresh_tmp_dir("dfm_doc_precompiled_with_old_mojo")
      write_standalone_manifest!(precompiled)

      with_os_env(
        %{"DFM_MOJO_PATH" => fake_mojo, "DFM_PRECOMPILED_DIR" => precompiled},
        fn ->
          with_app_env([mojo_path: :delete, precompiled_dir: :delete], fn ->
            output =
              capture_io(fn ->
                assert :ok == Doctor.run(["--no-gpu", "--strict"])
              end)

            assert output =~ "[warn] Mojo: mojo 1.2.0 (00000000) (#{fake_mojo})"
            assert output =~ "using precompiled AOT artifacts"
            assert output =~ "[ok] Precompiled AOT: #{precompiled}"
            assert output =~ "0 fail"
          end)
        end
      )
    end

    test "missing AOT artifact, corrupt AOT binary, and nil target_meta fail --strict cleanly" do
      base = fresh_tmp_dir("dfm_doc_aot_integrity")
      missing_file_dir = Path.join(base, "missing_artifact")
      corrupt_file_dir = Path.join(base, "corrupt_artifact")
      nil_meta_dir = Path.join(base, "nil_target_meta")
      File.mkdir_p!(missing_file_dir)
      File.mkdir_p!(corrupt_file_dir)
      File.mkdir_p!(nil_meta_dir)

      write_standalone_manifest!(missing_file_dir, %{}, write_artifact: false)

      m_corrupt = write_standalone_manifest!(corrupt_file_dir, %{}, write_artifact: false)
      [%{"sample_key" => fname}] = [m_corrupt.entries]
      File.write!(Path.join(corrupt_file_dir, fname), "not a shared library binary")

      write_standalone_manifest!(nil_meta_dir, %{target_meta: nil})

      for {dir, expected_msg} <- [
            {missing_file_dir, "missing precompiled kernel artifact"},
            {corrupt_file_dir, "invalid shared library artifact"},
            {nil_meta_dir, "invalid target_meta metadata"}
          ] do
        with_os_env(%{"DFM_PRECOMPILED_DIR" => dir}, fn ->
          with_app_env([mojo_path: :disabled, precompiled_dir: :delete], fn ->
            out =
              capture_io(fn ->
                assert_raise Mix.Error, ~r/mix dfm\.doctor --strict failed/, fn ->
                  Doctor.run(["--no-gpu", "--strict"])
                end
              end)

            assert out =~ "[fail] Precompiled AOT: #{dir}"
            assert out =~ expected_msg
          end)
        end)
      end
    end
  end

  describe "custom cache, precompiled AOT, and CPU scheduling configuration" do
    test "reports non-existent cache directory under writable parent and CPU env overrides" do
      parent = fresh_tmp_dir("dfm_doc_cache_parent")
      future_cache = Path.join(parent, "nested/cache_root")

      with_os_env(
        %{
          "DFM_CACHE_DIR" => future_cache,
          "DFM_CPU_THREADS" => "2",
          "DFM_CPU_SCHEDULING" => "all"
        },
        fn ->
          with_app_env([cache_dir: :delete, cpu_threads: :delete, cpu_scheduling: :delete], fn ->
            output =
              capture_io(fn ->
                assert :ok == Doctor.run(["--no-gpu", "--strict"])
              end)

            assert output =~ "[ok] Cache directory: #{future_cache} (does not exist yet;"
            assert output =~ "is writable)"
            assert output =~ "[ok] CPU thread plan: 2 thread(s) (scheduling: all"
            assert output =~ "override: 2"
            refute File.exists?(future_cache)
          end)
        end
      )
    end

    test "reports failure when cache path is a regular file or CPU scheduling is invalid" do
      base = fresh_tmp_dir("dfm_doc_bad_cache")
      file_path = Path.join(base, "not_a_dir")
      File.write!(file_path, "conflict")

      with_os_env(
        %{
          "DFM_CACHE_DIR" => file_path,
          "DFM_CPU_SCHEDULING" => "invalid_policy",
          "DFM_PRECOMPILED_DIR" => nil
        },
        fn ->
          with_app_env(
            [cache_dir: :delete, cpu_scheduling: :delete, precompiled_dir: :delete],
            fn ->
              output =
                capture_io(fn ->
                  assert_raise Mix.Error, ~r/mix dfm\.doctor --strict failed/, fn ->
                    Doctor.run(["--no-gpu", "--strict"])
                  end
                end)

              assert output =~
                       "[fail] Cache directory: #{file_path} (expected directory, got regular)"

              assert output =~ "[fail] CPU thread plan: invalid :cpu_scheduling"
            end
          )
        end
      )
    end

    test "reports missing, corrupt, and incompatible precompiled AOT manifests accurately" do
      base = fresh_tmp_dir("dfm_doc_manifests")
      missing_dir = Path.join(base, "missing")
      empty_dir = Path.join(base, "empty")
      corrupt_dir = Path.join(base, "corrupt")
      wrong_abi_dir = Path.join(base, "wrong_abi")

      File.mkdir_p!(empty_dir)
      File.mkdir_p!(corrupt_dir)
      File.mkdir_p!(wrong_abi_dir)
      File.write!(Path.join(corrupt_dir, "manifest.etf"), "not-an-etf-term")
      write_standalone_manifest!(wrong_abi_dir, %{os_arch_abi: "freebsd-riscv64-unknown"})

      # Missing directory warns when Mojo is available
      with_os_env(%{"DFM_PRECOMPILED_DIR" => missing_dir}, fn ->
        with_app_env([precompiled_dir: :delete], fn ->
          out =
            capture_io(fn ->
              assert :ok == Doctor.run(["--no-gpu", "--strict"])
            end)

          assert out =~ "[warn] Precompiled AOT: #{missing_dir} (directory does not exist)"
        end)
      end)

      # Empty directory (no manifest.etf) fails when Mojo is disabled
      with_os_env(%{"DFM_PRECOMPILED_DIR" => empty_dir}, fn ->
        with_app_env([mojo_path: :disabled, precompiled_dir: :delete], fn ->
          out =
            capture_io(fn ->
              assert_raise Mix.Error, ~r/mix dfm\.doctor --strict failed/, fn ->
                Doctor.run(["--no-gpu", "--strict"])
              end
            end)

          assert out =~ "[fail] Precompiled AOT: #{empty_dir} (manifest.etf missing)"
          assert out =~ "[fail] Mojo:"
        end)
      end)

      # Corrupt manifest.etf always fails --strict
      with_os_env(%{"DFM_PRECOMPILED_DIR" => corrupt_dir}, fn ->
        with_app_env([precompiled_dir: :delete], fn ->
          out =
            capture_io(fn ->
              assert_raise Mix.Error, ~r/mix dfm\.doctor --strict failed/, fn ->
                Doctor.run(["--no-gpu", "--strict"])
              end
            end)

          assert out =~
                   "[fail] Precompiled AOT: #{corrupt_dir} (manifest.etf unreadable or corrupted)"
        end)
      end)

      # Incompatible host ABI fails --strict
      with_os_env(%{"DFM_PRECOMPILED_DIR" => wrong_abi_dir}, fn ->
        with_app_env([precompiled_dir: :delete], fn ->
          out =
            capture_io(fn ->
              assert_raise Mix.Error, ~r/mix dfm\.doctor --strict failed/, fn ->
                Doctor.run(["--no-gpu", "--strict"])
              end
            end)

          assert out =~ "[fail] Precompiled AOT: #{wrong_abi_dir}"
          assert out =~ "incompatible with host"
        end)
      end)

      # Runtime-required manifest missing staged Mojo runtime libraries fails --strict
      missing_rt_dir = Path.join(base, "missing_runtime")
      File.mkdir_p!(missing_rt_dir)
      write_standalone_manifest!(missing_rt_dir, %{runtime_required: true})

      with_os_env(%{"DFM_PRECOMPILED_DIR" => missing_rt_dir}, fn ->
        with_app_env([precompiled_dir: :delete], fn ->
          out =
            capture_io(fn ->
              assert_raise Mix.Error, ~r/mix dfm\.doctor --strict failed/, fn ->
                Doctor.run(["--no-gpu", "--strict"])
              end
            end)

          assert out =~ "[fail] Precompiled AOT: #{missing_rt_dir}"
          assert out =~ "missing required staged Mojo runtime libraries"
        end)
      end)
    end

    test "read-only cache directory fails without precompiled AOT and warns with valid precompiled AOT" do
      ro_cache = fresh_tmp_dir("dfm_doc_ro_cache")
      File.chmod!(ro_cache, 0o500)
      on_exit(fn -> File.chmod(ro_cache, 0o700) end)

      if File.stat!(ro_cache).access == :read do
        with_os_env(%{"DFM_CACHE_DIR" => ro_cache, "DFM_PRECOMPILED_DIR" => nil}, fn ->
          with_app_env([cache_dir: :delete, precompiled_dir: :delete], fn ->
            out =
              capture_io(fn ->
                assert_raise Mix.Error, ~r/mix dfm\.doctor --strict failed/, fn ->
                  Doctor.run(["--no-gpu", "--strict"])
                end
              end)

            assert out =~ "[fail] Cache directory: #{ro_cache} (exists, not writable)"
          end)
        end)

        precompiled = fresh_tmp_dir("dfm_doc_ro_precompiled")
        write_standalone_manifest!(precompiled)

        with_os_env(%{"DFM_CACHE_DIR" => ro_cache, "DFM_PRECOMPILED_DIR" => precompiled}, fn ->
          with_app_env([cache_dir: :delete, precompiled_dir: :delete], fn ->
            out =
              capture_io(fn ->
                assert :ok == Doctor.run(["--no-gpu", "--strict"])
              end)

            assert out =~ "[warn] Cache directory: #{ro_cache} (exists, not writable)"
            assert out =~ "0 fail"
          end)
        end)
      end
    end

    test "failing Mojo version invocation is reported cleanly without crashing" do
      bin_dir = fresh_tmp_dir("dfm_doc_broken_mojo")
      fake_mojo = Path.join(bin_dir, "mojo")
      File.write!(fake_mojo, "#!/bin/sh\necho 'runtime loader error' >&2\nexit 1\n")
      File.chmod!(fake_mojo, 0o755)

      with_os_env(%{"DFM_MOJO_PATH" => fake_mojo}, fn ->
        with_app_env([mojo_path: :delete], fn ->
          out =
            capture_io(fn ->
              assert_raise Mix.Error, ~r/mix dfm\.doctor --strict failed/, fn ->
                Doctor.run(["--no-gpu", "--strict"])
              end
            end)

          assert out =~ "[fail] Mojo: found at #{fake_mojo} but version check failed"
          assert out =~ "Hint:"
        end)
      end)
    end
  end

  describe "diagnostic edge cases via injected probes" do
    test "missing NIF fails --strict with rebuild hint and skips live GPU probe" do
      output =
        capture_io(fn ->
          assert_raise Mix.Error, ~r/mix dfm\.doctor --strict failed/, fn ->
            Doctor.run(["--strict"], nif_check: fn -> {:error, :nif_not_loaded} end)
          end
        end)

      assert output =~ "[fail] NIF not loaded (:nif_not_loaded)"
      assert output =~ "Hint: rebuild the NIF with DFM_BUILD=1"
      assert output =~ "[warn] GPU runtime: skipped (NIF not loaded)"
    end

    test "missing NIF with standalone precompiled_dir does not crash with :nif_not_loaded" do
      precompiled = fresh_tmp_dir("dfm_doc_nif_missing_aot")
      write_standalone_manifest!(precompiled)

      with_os_env(%{"DFM_PRECOMPILED_DIR" => precompiled}, fn ->
        with_app_env([mojo_path: :disabled, precompiled_dir: :delete], fn ->
          output =
            capture_io(fn ->
              assert_raise Mix.Error, ~r/mix dfm\.doctor --strict failed/, fn ->
                Doctor.run(["--no-gpu", "--strict"],
                  nif_check: fn -> {:error, :nif_not_loaded} end
                )
              end
            end)

          assert output =~ "[fail] NIF not loaded (:nif_not_loaded)"
          assert output =~ "[warn] Precompiled AOT: #{precompiled}"
          assert output =~ "skipped because NIF is not loaded"
        end)
      end)
    end

    test "strict precompiled readiness rejects runtime SHA mismatch, standalone runtime_sha, native CPU, and missing target_meta" do
      base = fresh_tmp_dir("dfm_doc_strict_manifest")

      # 1. Standalone manifest with unexpected runtime_sha256 fails --strict
      bad_sa_sha = Path.join(base, "standalone_with_sha")
      File.mkdir_p!(bad_sa_sha)

      write_standalone_manifest!(bad_sa_sha, %{
        runtime_sha8: "deadbeef",
        runtime_sha256: String.duplicate("a", 64)
      })

      # 2. Native-host-CPU manifest fails --strict when Mojo disabled and DFM_ALLOW_NATIVE_PRECOMPILED unset
      native_dir = Path.join(base, "native_cpu")
      File.mkdir_p!(native_dir)

      write_standalone_manifest!(native_dir, %{
        target_meta: %{
          "sample_key" => %{
            device: :cpu,
            standalone: true,
            effective_target: host_effective_target(),
            target_flags: [],
            native_host_cpu: true,
            apple_metal4_mma: false,
            required_cpu_features: []
          }
        }
      })

      # 3. Missing per-entry target_meta fails --strict
      missing_meta_dir = Path.join(base, "missing_entry_meta")
      File.mkdir_p!(missing_meta_dir)
      write_standalone_manifest!(missing_meta_dir, %{target_meta: %{}})

      # 4. Standalone entry with invalid target_meta (missing effective_target) fails target check
      bad_target_dir = Path.join(base, "bad_target_meta")
      File.mkdir_p!(bad_target_dir)

      write_standalone_manifest!(bad_target_dir, %{
        target_meta: %{
          "sample_key" => %{
            device: :cpu,
            standalone: true,
            effective_target: nil,
            target_flags: [],
            native_host_cpu: false,
            apple_metal4_mma: false,
            required_cpu_features: []
          }
        }
      })

      # 5. Runtime-required manifest with mismatched runtime_sha256 fails --strict
      rt_mismatch_dir = Path.join(base, "rt_sha_mismatch")
      File.mkdir_p!(rt_mismatch_dir)

      ext = if match?({:unix, :darwin}, :os.type()), do: ".dylib", else: ".so"

      for stem <- [
            "libMSupportGlobals",
            "libAsyncRTRuntimeGlobals",
            "libKGENCompilerRTShared",
            "libAsyncRTMojoBindings"
          ] do
        write_standalone_stub_lib!(Path.join(rt_mismatch_dir, "#{stem}#{ext}"))
      end

      write_standalone_manifest!(rt_mismatch_dir, %{
        runtime_required: true,
        runtime_sha8: "00000000",
        runtime_sha256: String.duplicate("0", 64)
      })

      for {dir, expected_msg} <- [
            {bad_sa_sha, "unexpected runtime_sha metadata"},
            {native_dir, "native host CPU"},
            {missing_meta_dir, "missing standalone metadata"},
            {bad_target_dir, "missing valid target metadata"},
            {rt_mismatch_dir, "does not match manifest runtime_sha8=00000000"}
          ] do
        with_os_env(
          %{"DFM_PRECOMPILED_DIR" => dir, "DFM_ALLOW_NATIVE_PRECOMPILED" => nil},
          fn ->
            with_app_env(
              [mojo_path: :disabled, precompiled_dir: :delete, allow_native_precompiled: :delete],
              fn ->
                out =
                  capture_io(fn ->
                    assert_raise Mix.Error, ~r/mix dfm\.doctor --strict failed/, fn ->
                      Doctor.run(["--no-gpu", "--strict"])
                    end
                  end)

                assert out =~ "[fail] Precompiled AOT: #{dir}"
                assert out =~ expected_msg
              end
            )
          end
        )
      end
    end

    test "CPU-only host with missing cc warns on linker and passes --strict" do
      output =
        capture_io(fn ->
          assert :ok ==
                   Doctor.run(["--strict"],
                     find_cc: fn -> nil end,
                     silico_gpu_probe: fn ->
                       {:ok, %{devices: [], probe: %{complete: true}}}
                     end,
                     gpu_device_count: fn -> {:ok, 0} end
                   )
        end)

      assert output =~ "[warn] Standalone CPU AOT linker: no C compiler"
      assert output =~ "[ok] Hardware GPUs (Silico.GPU): none detected"
      assert output =~ "[ok] GPU runtime: 0 device(s) available (running CPU-only)"
      assert output =~ "0 fail"
    end

    test "discrete multi-GPU host formats VRAM, memory mode, and max_streams cleanly" do
      output =
        capture_io(fn ->
          assert :ok ==
                   Doctor.run(["--strict"],
                     silico_gpu_probe: fn ->
                       {:ok,
                        %{
                          probe: %{complete: true},
                          devices: [
                            %{
                              model: "Generic Discrete GPU",
                              name: "gpu0",
                              kind: :discrete,
                              memory_model: :dedicated,
                              state: :ready,
                              vram_bytes: 25_769_803_776
                            }
                          ]
                        }}
                     end,
                     gpu_device_count: fn -> {:ok, 2} end,
                     gpu_device_info: fn 0 ->
                       {:ok,
                        %{
                          id: 0,
                          name: "Generic Discrete GPU",
                          api: "cuda",
                          unified_memory: false,
                          total_vram: 25_769_803_776
                        }}
                     end,
                     gpu_max_streams: fn 0 -> {:ok, 8} end
                   )
        end)

      assert output =~
               "[ok] Hardware GPUs (Silico.GPU): 1 device(s) - Generic Discrete GPU (discrete, dedicated, ready, VRAM: 24.0 GiB)"

      assert output =~ "[ok] GPU runtime: 2 device(s) available"

      assert output =~
               "[ok] GPU 0: Generic Discrete GPU (api: cuda, memory: discrete, VRAM: 24.0 GiB, max_streams: 8)"

      assert output =~ "0 fail"
    end

    test "prints host_wrap boolean when present and ignores non-boolean values" do
      for {hw, expected_suffix} <- [
            {true, ", host_wrap: true"},
            {false, ", host_wrap: false"},
            {:unknown, ""}
          ] do
        output =
          capture_io(fn ->
            assert :ok ==
                     Doctor.run([],
                       silico_gpu_probe: fn -> {:ok, %{probe: %{complete: true}, devices: []}} end,
                       gpu_device_count: fn -> {:ok, 1} end,
                       gpu_device_info: fn 0 ->
                         {:ok,
                          %{
                            id: 0,
                            name: "Test GPU",
                            api: "metal",
                            unified_memory: true,
                            host_wrap: hw,
                            total_vram: 8_589_934_592
                          }}
                       end,
                       gpu_max_streams: fn 0 -> {:ok, 1} end
                     )
          end)

        assert output =~
                 "[ok] GPU 0: Test GPU (api: metal, memory: unified#{expected_suffix}, VRAM: 8.0 GiB, max_streams: 1)"
      end
    end

    test "degraded beam CPU probe emits warning without failing --strict" do
      output =
        capture_io(fn ->
          assert :ok ==
                   Doctor.run(["--no-gpu", "--strict"],
                     cpu_topology: fn ->
                       {:ok,
                        %{
                          probe: %{method: :beam},
                          host: %{arch: :x86_64, brand: nil},
                          isa: %{profile: nil, features: [], vlen_bits: nil, sme_svl_bits: nil},
                          physical_cores: 4,
                          logical_cpus: 8,
                          is_hybrid: false,
                          perf_levels: []
                        }}
                     end
                   )
        end)

      assert output =~ "[ok] Host CPU: x86_64, 4 physical / 8 logical cores, probe: beam"
      assert output =~ "[warn] Compute ISA: feature details unavailable (probe: beam)"
      assert output =~ "0 fail"
    end

    test "GPU runtime probe exceptions and partial device info maps do not crash doctor" do
      out_crash =
        capture_io(fn ->
          assert :ok ==
                   Doctor.run(["--strict"],
                     gpu_device_count: fn -> raise "gpu driver init boom" end
                   )
        end)

      assert out_crash =~ "[warn] GPU runtime: probe failed (gpu driver init boom)"
      assert out_crash =~ "0 fail"

      out_partial =
        capture_io(fn ->
          assert :ok ==
                   Doctor.run(["--strict"],
                     gpu_device_count: fn -> {:ok, 1} end,
                     gpu_device_info: fn 0 -> {:ok, %{}} end,
                     gpu_max_streams: fn 0 -> raise "stream query failed" end
                   )
        end)

      assert out_partial =~ "[ok] GPU 0: unknown (api: unknown"
      assert out_partial =~ "max_streams: unavailable (stream query failed)"
      assert out_partial =~ "0 fail"
    end

    test "NIF :undef rescue and malformed target_meta do not raise KeyError, BadBooleanError, or Protocol.UndefinedError" do
      # Exercise the exact rescue clauses backing default_nif_check/0 and check_standalone_shared_lib/1
      assert {:error, :nif_not_loaded} ==
               Doctor.safe_nif_check(fn ->
                 apply(:dfm_unloaded_nif_mod_for_test, :libc_abi, [])
               end)

      assert {:error, :nif_not_loaded} ==
               Doctor.safe_nif_check(fn -> :erlang.nif_error(:nif_not_loaded) end)

      assert {:error, "probe boom"} ==
               Doctor.safe_nif_check(fn -> raise "probe boom" end)

      assert :nif_not_loaded ==
               DarkFlameMaster.Toolchain.check_standalone_with(fn ->
                 apply(:dfm_unloaded_nif_mod_for_test, :standalone_shared_lib, ["a.so"])
               end)

      assert :nif_not_loaded ==
               DarkFlameMaster.Toolchain.check_standalone_with(fn ->
                 :erlang.nif_error(:nif_not_loaded)
               end)

      # End-to-end Doctor.run with :undef raised from both NIF check and Mojo version check
      out_undef =
        capture_io(fn ->
          assert_raise Mix.Error, ~r/mix dfm\.doctor --strict failed/, fn ->
            Doctor.run(["--no-gpu", "--strict"],
              nif_check: fn ->
                Doctor.safe_nif_check(fn ->
                  apply(:dfm_unloaded_nif_mod_for_test, :libc_abi, [])
                end)
              end,
              find_mojo: fn -> {:ok, "/fake/mojo"} end,
              mojo_version: fn _ -> apply(:dfm_unloaded_mojo_mod_for_test, :vsn, []) end
            )
          end
        end)

      assert out_undef =~ "[fail] NIF not loaded (:nif_not_loaded)"
      assert out_undef =~ "[fail] Mojo: found at /fake/mojo but version check failed"

      # Malformed target_meta: non-boolean apple_metal4_mma and non-string tuple entry keys
      base = fresh_tmp_dir("dfm_doc_malformed_target_meta")

      assert {:error, msg_bool} =
               DarkFlameMaster.Toolchain.validate_precompiled_entries_target(
                 %{
                   entries: %{"sample_key" => "libdfm_sample.so"},
                   target_meta: %{
                     "sample_key" => %{
                       device: :gpu,
                       effective_target: "--target-triple aarch64-apple-darwin",
                       target_flags: [],
                       native_host_cpu: false,
                       apple_metal4_mma: "yes",
                       required_cpu_features: []
                     }
                   }
                 },
                 base
               )

      assert msg_bool =~ "invalid apple_metal4_mma metadata"

      assert {:error, msg_tuple_missing} =
               DarkFlameMaster.Toolchain.validate_precompiled_entries_target(
                 %{
                   entries: %{{:cpu, "sample"} => "libdfm_sample.so"},
                   target_meta: %{}
                 },
                 base
               )

      assert msg_tuple_missing =~ ~s|{:cpu, "sample"}|

      assert {:error, msg_tuple_bool} =
               DarkFlameMaster.Toolchain.validate_precompiled_entries_target(
                 %{
                   entries: %{{:cpu, "sample"} => "libdfm_sample.so"},
                   target_meta: %{
                     {:cpu, "sample"} => %{
                       device: :cpu,
                       effective_target: "--target-triple aarch64-unknown-linux-gnu",
                       target_flags: [],
                       native_host_cpu: false,
                       apple_metal4_mma: "yes",
                       required_cpu_features: []
                     }
                   }
                 },
                 base
               )

      assert msg_tuple_bool =~ "invalid apple_metal4_mma metadata"
      assert msg_tuple_bool =~ ~s|{:cpu, "sample"}|

      assert {:error, "invalid runtime_required metadata"} ==
               DarkFlameMaster.Toolchain.validate_precompiled_entries(
                 %{entries: %{}, target_meta: %{}, runtime_required: "no"},
                 base
               )

      # Verify Doctor.run reports malformed target_meta cleanly via --strict without crashing
      bad_tuple_dir = Path.join(base, "bad_tuple_key")
      File.mkdir_p!(bad_tuple_dir)
      ext = if match?({:unix, :darwin}, :os.type()), do: ".dylib", else: ".so"
      sample_lib = "libdfm_sample#{ext}"

      write_standalone_manifest!(bad_tuple_dir, %{
        entries: %{{:cpu, "sample"} => sample_lib},
        target_meta: %{
          {:cpu, "sample"} => %{
            device: :cpu,
            standalone: true,
            effective_target: host_effective_target(),
            target_flags: [],
            native_host_cpu: false,
            apple_metal4_mma: "yes",
            required_cpu_features: []
          }
        }
      })

      with_os_env(%{"DFM_PRECOMPILED_DIR" => bad_tuple_dir}, fn ->
        with_app_env([mojo_path: :disabled, precompiled_dir: :delete], fn ->
          out_meta =
            capture_io(fn ->
              assert_raise Mix.Error, ~r/mix dfm\.doctor --strict failed/, fn ->
                Doctor.run(["--no-gpu", "--strict"])
              end
            end)

          assert out_meta =~ "[fail] Precompiled AOT: #{bad_tuple_dir}"
          assert out_meta =~ "invalid apple_metal4_mma metadata"
          assert out_meta =~ ~s|{:cpu, "sample"}|
        end)
      end)

      # Improper list required_cpu_features and target_flags, struct entries/target_meta, non-boolean standalone,
      # and non-map scalar target_meta must return clean errors without raising
      assert {:error, msg_imp_feats} =
               DarkFlameMaster.Toolchain.validate_precompiled_entries_target(
                 %{
                   entries: %{"k" => "libdfm_k.so"},
                   target_meta: %{
                     "k" => %{
                       device: :cpu,
                       effective_target: "--target-triple aarch64-unknown-linux-gnu",
                       target_flags: [],
                       native_host_cpu: false,
                       apple_metal4_mma: false,
                       required_cpu_features: [:avx | :invalid]
                     }
                   }
                 },
                 base
               )

      assert msg_imp_feats =~ "invalid required_cpu_features metadata"

      assert {:error, msg_imp_flags} =
               DarkFlameMaster.Toolchain.validate_precompiled_entries_target(
                 %{
                   entries: %{"k" => "libdfm_k.so"},
                   target_meta: %{
                     "k" => %{
                       device: :cpu,
                       effective_target: "--target-triple aarch64-unknown-linux-gnu",
                       target_flags: ["--target-cpu" | :invalid],
                       native_host_cpu: false,
                       apple_metal4_mma: false,
                       required_cpu_features: []
                     }
                   }
                 },
                 base
               )

      assert msg_imp_flags =~ "invalid target_flags metadata"

      assert {:error, msg_bad_sa} =
               DarkFlameMaster.Toolchain.validate_precompiled_entries_target(
                 %{
                   entries: %{"k" => "libdfm_k.so"},
                   target_meta: %{
                     "k" => %{
                       device: :cpu,
                       standalone: "yes",
                       effective_target: "--target-triple aarch64-unknown-linux-gnu",
                       target_flags: [],
                       native_host_cpu: false,
                       apple_metal4_mma: false,
                       required_cpu_features: []
                     }
                   }
                 },
                 base
               )

      assert msg_bad_sa =~ "invalid standalone metadata"

      assert {:error, "invalid entries metadata"} ==
               DarkFlameMaster.Toolchain.validate_precompiled_entries(
                 %{entries: %URI{}, target_meta: %{}},
                 base
               )

      assert {:error, "invalid entries metadata"} ==
               DarkFlameMaster.Toolchain.validate_precompiled_entries_target(
                 %{entries: %URI{}, target_meta: %{}},
                 base
               )

      assert {:error, "invalid target_meta metadata"} ==
               DarkFlameMaster.Toolchain.validate_precompiled_entries(
                 %{entries: %{}, target_meta: %URI{}},
                 base
               )

      # Non-map scalar target_meta entry in a standalone manifest must not crash get_in/2
      scalar_meta_dir = Path.join(base, "scalar_target_meta")
      File.mkdir_p!(scalar_meta_dir)
      dummy_src = "// dummy standalone lookup source\n"
      src_key = DarkFlameMaster.Toolchain.source_key(:cpu, dummy_src)

      write_standalone_manifest!(scalar_meta_dir, %{
        entries: %{src_key => sample_lib},
        target_meta: %{src_key => "not_a_map_scalar"}
      })

      assert {:error, msg_scalar} =
               DarkFlameMaster.Toolchain.lookup_precompiled(:cpu, dummy_src,
                 precompiled_dir: scalar_meta_dir
               )

      assert msg_scalar =~ "non-standalone entries"

      # Struct entries manifest on disk is rejected by read_manifest/1 as invalid_manifest
      struct_entries_dir = Path.join(base, "struct_entries")
      File.mkdir_p!(struct_entries_dir)

      File.write!(
        Path.join(struct_entries_dir, "manifest.etf"),
        :erlang.term_to_binary(%{
          version: 2,
          cache_schema: DarkFlameMaster.Toolchain.cache_schema(),
          nif_abi: DarkFlameMaster.Toolchain.nif_abi(),
          os_arch_abi: DarkFlameMaster.Toolchain.host_os_arch_abi(),
          runtime_required: false,
          entries: %URI{},
          target_meta: %{}
        })
      )

      assert DarkFlameMaster.Toolchain.read_manifest(struct_entries_dir) == nil

      # write_manifest_batch! over on-disk malformed manifests (corrupted top-level or per-entry
      # target_meta, non-binary runtime_sha256, non-boolean flags) must reset cleanly to
      # base_manifest() while valid matching manifests preserve existing entries
      stale_entry_meta = %{
        device: :cpu,
        standalone: true,
        effective_target: "--target-triple aarch64-unknown-linux-gnu",
        target_flags: [],
        native_host_cpu: false,
        apple_metal4_mma: false,
        required_cpu_features: []
      }

      base_valid_standalone = %{
        version: 2,
        cache_schema: DarkFlameMaster.Toolchain.cache_schema(),
        nif_abi: DarkFlameMaster.Toolchain.nif_abi(),
        os_arch_abi: DarkFlameMaster.Toolchain.host_os_arch_abi(),
        runtime_required: false,
        entries: %{"stale" => "libstale.so"},
        target_meta: %{"stale" => stale_entry_meta}
      }

      fresh_standalone_entry = %{
        key: "fresh_key",
        filename: sample_lib,
        device: :cpu,
        semver: {1, 3, 0},
        apple_fallback_gpu: false,
        meta: %{
          os_arch_abi: DarkFlameMaster.Toolchain.host_os_arch_abi(),
          standalone: true,
          effective_target: "--target-triple aarch64-unknown-linux-gnu",
          target_flags: [],
          native_host_cpu: false,
          apple_metal4_mma: false,
          required_cpu_features: []
        }
      }

      # Positive control: valid standalone manifest preserves "stale" alongside "fresh_key"
      valid_sa_dir = Path.join(base, "batch_valid_standalone")
      File.mkdir_p!(valid_sa_dir)

      File.write!(
        Path.join(valid_sa_dir, "manifest.etf"),
        :erlang.term_to_binary(base_valid_standalone)
      )

      assert :ok ==
               DarkFlameMaster.Toolchain.write_manifest_batch!(valid_sa_dir, [
                 fresh_standalone_entry
               ])

      preserved_sa = DarkFlameMaster.Toolchain.read_manifest(valid_sa_dir)
      assert preserved_sa.entries == %{"stale" => "libstale.so", "fresh_key" => sample_lib}

      for {label, bad_fields} <- [
            {"bad_target_meta", %{target_meta: :invalid}},
            {"bad_per_entry_target_meta",
             %{entries: %{"old" => "old.so"}, target_meta: %{"old" => :invalid}}},
            {"bad_entry_dot",
             %{entries: %{"old" => "."}, target_meta: %{"old" => stale_entry_meta}}},
            {"bad_entry_dotdot",
             %{entries: %{"old" => ".."}, target_meta: %{"old" => stale_entry_meta}}},
            {"bad_entry_backslash",
             %{entries: %{"old" => "sub\\old.so"}, target_meta: %{"old" => stale_entry_meta}}},
            {"bad_entry_nul",
             %{entries: %{"old" => "old\0.so"}, target_meta: %{"old" => stale_entry_meta}}},
            {"bad_entry_target_flags_minimal",
             %{entries: %{"old" => "old.so"}, target_meta: %{"old" => %{target_flags: :invalid}}}},
            {"bad_entry_target_flags_full",
             %{target_meta: %{"stale" => Map.put(stale_entry_meta, :target_flags, :invalid)}}},
            {"bad_entry_req_cpu_features_improper",
             %{
               target_meta: %{
                 "stale" => Map.put(stale_entry_meta, :required_cpu_features, [:avx | :bad])
               }
             }},
            {"bad_runtime_sha256", %{runtime_sha256: :invalid}},
            {"bad_runtime_required_true_nil_sha",
             %{runtime_required: true, runtime_sha256: nil, runtime_sha8: nil}},
            {"bad_runtime_required_nil", %{runtime_required: nil}},
            {"bad_runtime_required_str", %{runtime_required: "yes"}},
            {"bad_native_cpu", %{native_host_cpu: "yes"}},
            {"bad_metal4_mma", %{apple_metal4_mma: "yes"}}
          ] do
        malformed_dir = Path.join(base, "batch_#{label}")
        File.mkdir_p!(malformed_dir)

        File.write!(
          Path.join(malformed_dir, "manifest.etf"),
          :erlang.term_to_binary(Map.merge(base_valid_standalone, bad_fields))
        )

        assert :ok ==
                 DarkFlameMaster.Toolchain.write_manifest_batch!(malformed_dir, [
                   fresh_standalone_entry
                 ])

        written = DarkFlameMaster.Toolchain.read_manifest(malformed_dir)
        assert written.entries == %{"fresh_key" => sample_lib}
        assert is_map(written.target_meta) and not is_struct(written.target_meta)
        assert written.target_meta["fresh_key"].standalone == true
        assert is_boolean(written.runtime_required)
        assert is_boolean(written.native_host_cpu)
        assert is_boolean(written.apple_metal4_mma)
      end

      # Matching runtime_sha256 directly discriminates the is_boolean(runtime_required) guard:
      # runtime_required: true preserves "stale", whereas "yes", nil, mismatched runtime_sha8,
      # nil runtime_sha256, "."/".." filenames, and malformed per-entry target_meta reset cleanly.
      matched_rt_sha256 = String.duplicate("b", 64)
      matched_rt_sha8 = binary_part(matched_rt_sha256, 0, 8)

      fresh_rt_entry = %{
        key: "fresh_rt_key",
        filename: sample_lib,
        device: :cpu,
        semver: {1, 3, 0},
        apple_fallback_gpu: false,
        meta: %{
          os_arch_abi: DarkFlameMaster.Toolchain.host_os_arch_abi(),
          standalone: false,
          runtime_sha256: matched_rt_sha256,
          runtime_sha8: matched_rt_sha8,
          effective_target: "--target-triple aarch64-unknown-linux-gnu",
          target_flags: [],
          native_host_cpu: false,
          apple_metal4_mma: false,
          required_cpu_features: []
        }
      }

      base_rt_manifest =
        Map.merge(base_valid_standalone, %{
          runtime_required: true,
          runtime_sha256: matched_rt_sha256,
          runtime_sha8: matched_rt_sha8
        })

      valid_rt_dir = Path.join(base, "batch_valid_rt_sha")
      File.mkdir_p!(valid_rt_dir)

      File.write!(
        Path.join(valid_rt_dir, "manifest.etf"),
        :erlang.term_to_binary(base_rt_manifest)
      )

      assert :ok ==
               DarkFlameMaster.Toolchain.write_manifest_batch!(valid_rt_dir, [fresh_rt_entry])

      preserved_rt = DarkFlameMaster.Toolchain.read_manifest(valid_rt_dir)
      assert preserved_rt.entries == %{"stale" => "libstale.so", "fresh_rt_key" => sample_lib}

      for {label, bad_rt_fields} <- [
            {"req_str", %{runtime_required: "yes"}},
            {"req_nil", %{runtime_required: nil}},
            {"nil_sha256", %{runtime_sha256: nil, runtime_sha8: nil}},
            {"mismatched_sha8", %{runtime_sha8: "00000000"}},
            {"short_sha256", %{runtime_sha256: "bbbbbbbb", runtime_sha8: "bbbbbbbb"}},
            {"dot_entry", %{entries: %{"old" => "."}, target_meta: %{"old" => stale_entry_meta}}},
            {"dotdot_entry",
             %{entries: %{"old" => ".."}, target_meta: %{"old" => stale_entry_meta}}},
            {"backslash_entry",
             %{entries: %{"old" => "sub\\old.so"}, target_meta: %{"old" => stale_entry_meta}}},
            {"nul_entry",
             %{entries: %{"old" => "old\0.so"}, target_meta: %{"old" => stale_entry_meta}}},
            {"bad_entry_target_flags_minimal",
             %{entries: %{"old" => "old.so"}, target_meta: %{"old" => %{target_flags: :invalid}}}},
            {"bad_entry_empty_meta",
             %{entries: %{"old" => "old.so"}, target_meta: %{"old" => %{}}}},
            {"bad_entry_target_flags_full",
             %{target_meta: %{"stale" => Map.put(stale_entry_meta, :target_flags, :invalid)}}}
          ] do
        bad_rt_dir = Path.join(base, "batch_rt_#{label}")
        File.mkdir_p!(bad_rt_dir)

        File.write!(
          Path.join(bad_rt_dir, "manifest.etf"),
          :erlang.term_to_binary(Map.merge(base_rt_manifest, bad_rt_fields))
        )

        assert :ok ==
                 DarkFlameMaster.Toolchain.write_manifest_batch!(bad_rt_dir, [fresh_rt_entry])

        written_rt = DarkFlameMaster.Toolchain.read_manifest(bad_rt_dir)
        assert written_rt.entries == %{"fresh_rt_key" => sample_lib}
        assert written_rt.runtime_required == true
        assert written_rt.runtime_sha256 == matched_rt_sha256
        assert written_rt.runtime_sha8 == matched_rt_sha8
      end

      # Merging a standalone entry over a runtime_required: true manifest with a real staged
      # runtime directory must preserve "stale" when runtime_sha8 matches and reset cleanly when
      # runtime_sha8 is mismatched (directly discriminating the runtime_sha8 prefix check).
      stage_fake_runtime_dir! = fn dir ->
        File.mkdir_p!(dir)

        magic =
          if match?({:unix, :darwin}, :os.type()),
            do: <<0xCF, 0xFA, 0xED, 0xFE, 0, 0, 0, 0>>,
            else: <<0x7F, ?E, ?L, ?F, 0, 0, 0, 0>>

        core_stems = [
          "libMSupportGlobals",
          "libAsyncRTRuntimeGlobals",
          "libKGENCompilerRTShared",
          "libAsyncRTMojoBindings"
        ]

        ctx =
          Enum.reduce(core_stems, :crypto.hash_init(:sha256), fn stem, acc ->
            fname = "#{stem}#{ext}"
            bin = magic <> stem
            File.write!(Path.join(dir, fname), bin)

            acc
            |> :crypto.hash_update(fname)
            |> :crypto.hash_update(<<0>>)
            |> :crypto.hash_update(bin)
          end)

        ctx |> :crypto.hash_final() |> Base.encode16(case: :lower)
      end

      matched_sha8_sa_dir = Path.join(base, "batch_rt_matched_sha8_sa")
      staged_rt_sha256 = stage_fake_runtime_dir!.(matched_sha8_sa_dir)
      staged_rt_sha8 = binary_part(staged_rt_sha256, 0, 8)
      bad_rt_sha8 = if staged_rt_sha8 == "00000000", do: "11111111", else: "00000000"

      staged_rt_manifest =
        Map.merge(base_rt_manifest, %{
          runtime_sha256: staged_rt_sha256,
          runtime_sha8: staged_rt_sha8
        })

      File.write!(
        Path.join(matched_sha8_sa_dir, "manifest.etf"),
        :erlang.term_to_binary(staged_rt_manifest)
      )

      assert :ok ==
               DarkFlameMaster.Toolchain.write_manifest_batch!(matched_sha8_sa_dir, [
                 fresh_standalone_entry
               ])

      written_matched_sa = DarkFlameMaster.Toolchain.read_manifest(matched_sha8_sa_dir)
      assert written_matched_sa.entries == %{"stale" => "libstale.so", "fresh_key" => sample_lib}
      assert written_matched_sa.runtime_required == true
      assert written_matched_sa.runtime_sha256 == staged_rt_sha256
      assert written_matched_sa.runtime_sha8 == staged_rt_sha8

      mismatched_sha8_sa_dir = Path.join(base, "batch_rt_mismatched_sha8_sa")
      ^staged_rt_sha256 = stage_fake_runtime_dir!.(mismatched_sha8_sa_dir)

      File.write!(
        Path.join(mismatched_sha8_sa_dir, "manifest.etf"),
        :erlang.term_to_binary(Map.put(staged_rt_manifest, :runtime_sha8, bad_rt_sha8))
      )

      assert :ok ==
               DarkFlameMaster.Toolchain.write_manifest_batch!(mismatched_sha8_sa_dir, [
                 fresh_standalone_entry
               ])

      written_mismatched_sa = DarkFlameMaster.Toolchain.read_manifest(mismatched_sha8_sa_dir)
      assert written_mismatched_sa.entries == %{"fresh_key" => sample_lib}
      assert written_mismatched_sa.runtime_required == true
      assert written_mismatched_sa.runtime_sha256 == staged_rt_sha256
      assert written_mismatched_sa.runtime_sha8 == staged_rt_sha8
      refute written_mismatched_sa.runtime_sha8 == bad_rt_sha8

      # validate_precompiled_entries and lookup_precompiled must also reject backslash and NUL filenames
      for bad_name <- ["sub\\lib.so", "lib\0.so"] do
        assert {:error, msg_bad_entry} =
                 DarkFlameMaster.Toolchain.validate_precompiled_entries(
                   %{entries: %{"k" => bad_name}, target_meta: %{"k" => stale_entry_meta}},
                   base
                 )

        assert msg_bad_entry =~ "invalid entry filename"

        bad_lookup_dir = Path.join(base, "bad_name_lookup_#{:erlang.phash2(bad_name)}")
        File.mkdir_p!(bad_lookup_dir)
        bad_src = "// bad entry filename #{:erlang.phash2(bad_name)}\n"
        bad_key = DarkFlameMaster.Toolchain.source_key(:cpu, bad_src)

        write_standalone_manifest!(bad_lookup_dir, %{
          entries: %{bad_key => bad_name},
          target_meta: %{bad_key => stale_entry_meta}
        })

        assert {:error, msg_bad_lookup} =
                 DarkFlameMaster.Toolchain.lookup_precompiled(:cpu, bad_src,
                   precompiled_dir: bad_lookup_dir
                 )

        assert msg_bad_lookup =~ "invalid entry filename"
      end

      # lookup_precompiled/3 with unloaded NIF must return {:error, ...} instead of raising
      # on both standalone verification and Linux host libc ABI detection
      unloaded_lookup_dir = Path.join(base, "unloaded_nif_lookup")
      File.mkdir_p!(unloaded_lookup_dir)
      lookup_src = "// standalone unloaded-nif lookup source\n"
      lookup_key = DarkFlameMaster.Toolchain.source_key(:cpu, lookup_src)

      write_standalone_manifest!(unloaded_lookup_dir, %{
        entries: %{lookup_key => sample_lib},
        target_meta: %{
          lookup_key => %{
            device: :cpu,
            standalone: true,
            effective_target: host_effective_target(),
            target_flags: [],
            native_host_cpu: false,
            apple_metal4_mma: false,
            required_cpu_features: []
          }
        }
      })

      for checker <- [
            fn _ -> :erlang.nif_error(:nif_not_loaded) end,
            fn path -> apply(:dfm_unloaded_nif_mod_for_test, :standalone_shared_lib?, [path]) end
          ] do
        assert {:error, msg_unloaded} =
                 DarkFlameMaster.Toolchain.lookup_precompiled(:cpu, lookup_src,
                   precompiled_dir: unloaded_lookup_dir,
                   standalone_checker: checker
                 )

        assert msg_unloaded =~ "NIF not loaded"
      end

      host_abi_before = DarkFlameMaster.Toolchain.host_os_arch_abi()

      for libc_probe <- [
            fn -> :erlang.nif_error(:nif_not_loaded) end,
            fn -> apply(:dfm_unloaded_nif_mod_for_test, :libc_abi, []) end
          ] do
        assert {:error, :nif_not_loaded} ==
                 DarkFlameMaster.Toolchain.fetch_host_os_arch_abi(
                   os_type: {:unix, :linux},
                   libc_abi: libc_probe
                 )

        assert {:error, msg_linux_abi} =
                 DarkFlameMaster.Toolchain.lookup_precompiled(:cpu, lookup_src,
                   precompiled_dir: unloaded_lookup_dir,
                   os_type: {:unix, :linux},
                   libc_abi: libc_probe
                 )

        assert msg_linux_abi =~ "NIF not loaded"
      end

      assert DarkFlameMaster.Toolchain.host_os_arch_abi() == host_abi_before

      # resolve_dir_spec/1 catch-all returns nil for invalid non-string/non-tuple specs
      assert DarkFlameMaster.Toolchain.precompiled_dir(precompiled_dir: 123) == nil

      # Unset HOME/XDG_CACHE_HOME + unloaded NIF geteuid must not crash cache_root or Doctor.run
      with_os_env(
        %{"HOME" => nil, "XDG_CACHE_HOME" => nil, "DFM_CACHE_DIR" => nil},
        fn ->
          with_app_env([cache_dir: :delete, mojo_path: :disabled], fn ->
            undef_uid = fn -> apply(:dfm_unloaded_nif_mod_for_test, :geteuid, []) end
            nif_err_uid = fn -> :erlang.nif_error(:nif_not_loaded) end

            assert String.ends_with?(
                     DarkFlameMaster.Toolchain.cache_root(geteuid: undef_uid),
                     "dfm_cache_uid_unknown"
                   )

            assert String.ends_with?(
                     DarkFlameMaster.Toolchain.cache_root(geteuid: nif_err_uid),
                     "dfm_cache_uid_unknown"
                   )

            out_no_home =
              capture_io(fn ->
                assert_raise Mix.Error, ~r/mix dfm\.doctor --strict failed/, fn ->
                  Doctor.run(["--no-gpu", "--strict"],
                    nif_check: fn -> {:error, :nif_not_loaded} end,
                    probe_opts: [geteuid: undef_uid]
                  )
                end
              end)

            assert out_no_home =~ "[fail] NIF not loaded (:nif_not_loaded)"
            assert out_no_home =~ "dfm_cache_uid_unknown"
          end)
        end
      )

      # Malformed target environment variables MUST report as incompatible in Doctor.run/1
      # rather than crashing with an uncaught ArgumentError.
      env_err_dir = Path.join(base, "doctor_malformed_target_env")
      File.mkdir_p!(env_err_dir)

      write_standalone_manifest!(env_err_dir, %{
        entries: %{"k_env" => sample_lib},
        target_meta: %{
          "k_env" => %{
            device: :cpu,
            standalone: true,
            effective_target: host_effective_target(),
            target_flags: [],
            native_host_cpu: false,
            apple_metal4_mma: false,
            required_cpu_features: []
          }
        }
      })

      with_os_env(
        %{"DFM_PRECOMPILED_DIR" => env_err_dir, "DFM_TARGET_CPU" => "--target-abi=lp64"},
        fn ->
          with_app_env([mojo_path: :disabled, precompiled_dir: :delete], fn ->
            out_env_err =
              capture_io(fn ->
                assert_raise Mix.Error, ~r/mix dfm\.doctor --strict failed/, fn ->
                  Doctor.run(["--no-gpu", "--strict"])
                end
              end)

            assert out_env_err =~ "[fail] Precompiled AOT: #{env_err_dir}"
            assert out_env_err =~ "invalid :target_cpu"
          end)
        end
      )
    end
  end
end
