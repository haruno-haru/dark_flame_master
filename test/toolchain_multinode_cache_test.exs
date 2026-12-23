defmodule DarkFlameMaster.ToolchainMultinodeCacheTest do
  @moduledoc """
  Verifies multi-node cache isolation, user-private directory security checks, compiler
  effective-target hashing, write-once immutable publishing under OS-level concurrency,
  corrupt-artifact non-destructive fallback, read-only cache hits, single-runtime process
  locking, AOT manifest validation, pure-data ETS plans, bounded slice caching, distributed
  tensor serialization boundaries, and offline cache pruning.
  """

  use DarkFlameMaster.Case, async: false

  import Bitwise

  alias DarkFlameMaster.{AOT, Backend, Kernel, Mojo, NIF, Toolchain}

  @cache_table :dark_flame_master_kernel_cache

  defp fresh_dir(prefix) do
    nonce = :crypto.strong_rand_bytes(8) |> Base.encode16(case: :lower)
    dir = Path.join(System.tmp_dir!(), "#{prefix}_#{nonce}")
    File.mkdir_p!(dir)
    on_exit(fn -> restore_and_rm(dir) end)
    dir
  end

  defp restore_and_rm(dir) do
    if File.exists?(dir) do
      for p <- [dir | Path.wildcard(Path.join([dir, "**", "*"]), match_dot: true)] do
        File.chmod(p, 0o755)
      end

      File.rm_rf(dir)
    end
  end

  defp sample_add_source(tag) do
    """
    from std.ffi import c_int

    @export("add_#{tag}")
    def add_#{tag}(
        inputs: Pointer[UInt64, ImmAnyOrigin],
        outputs: Pointer[UInt64, MutAnyOrigin],
    ) abi("C") -> c_int:
        var a = Pointer[Float32, ImmAnyOrigin](unsafe_from_address=Int(inputs[unsafe_offset=0]))
        var b = Pointer[Float32, ImmAnyOrigin](unsafe_from_address=Int(inputs[unsafe_offset=1]))
        var out = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(outputs[unsafe_offset=0]))
        out[unsafe_offset=0] = a[unsafe_offset=0] + b[unsafe_offset=0]
        return 0
    """
  end

  # Allocates via Mojo List[Float32] so it references KGEN_CompilerRT_AlignedAlloc/Free
  # and exercises the Modular runtime-linked shared-lib + runtime-staging path.
  defp sample_runtime_add_source(tag) do
    """
    from std.ffi import c_int

    @export("add_#{tag}")
    def add_#{tag}(
        inputs: Pointer[UInt64, ImmAnyOrigin],
        outputs: Pointer[UInt64, MutAnyOrigin],
    ) abi("C") -> c_int:
        var a = Pointer[Float32, ImmAnyOrigin](unsafe_from_address=Int(inputs[unsafe_offset=0]))
        var b = Pointer[Float32, ImmAnyOrigin](unsafe_from_address=Int(inputs[unsafe_offset=1]))
        var out = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(outputs[unsafe_offset=0]))
        var tmp = List[Float32](length=4, fill=Float32(0.0))
        tmp[0] = a[unsafe_offset=0] + b[unsafe_offset=0]
        out[unsafe_offset=0] = tmp[0]
        return 0
    """
  end

  defp contains_function?(term) when is_function(term), do: true
  defp contains_function?(term) when is_list(term), do: Enum.any?(term, &contains_function?/1)

  defp contains_function?(term) when is_tuple(term) do
    term |> Tuple.to_list() |> Enum.any?(&contains_function?/1)
  end

  defp contains_function?(term) when is_map(term) do
    term
    |> Map.to_list()
    |> Enum.any?(fn {k, v} -> contains_function?(k) or contains_function?(v) end)
  end

  defp contains_function?(_), do: false

  defp fake_shared_lib_bytes(tag) do
    magic =
      case :os.type() do
        {:unix, :darwin} -> <<0xCF, 0xFA, 0xED, 0xFE>>
        _ -> <<0x7F, ?E, ?L, ?F>>
      end

    payload = IO.iodata_to_binary([magic, tag, :binary.copy(<<0>>, 2048)])
    binary_part(payload, 0, 2048)
  end

  defp write_fake_runtime_set(dir, tag) do
    ext = Toolchain.shared_lib_ext()

    for base <- [
          "libMSupportGlobals",
          "libAsyncRTRuntimeGlobals",
          "libKGENCompilerRTShared",
          "libAsyncRTMojoBindings"
        ] do
      File.write!(Path.join(dir, "#{base}#{ext}"), fake_shared_lib_bytes("#{tag}-#{base}"))
    end
  end

  test "default cache_root is user-private and validate_private_dir! rejects symlinks and loose perms" do
    root = Toolchain.cache_root()
    refute root == Path.join(System.tmp_dir!(), "dfm_cache")
    assert is_integer(NIF.geteuid()) and NIF.geteuid() >= 0

    base = fresh_dir("dfm_priv_check")
    good = Path.join(base, "good")
    assert :ok == NIF.mkdir_private(good)
    assert {:error, :eexist} == NIF.mkdir_private(good)
    {:ok, %File.Stat{mode: good_mode}} = File.stat(good)
    assert band(good_mode, 0o777) == 0o700
    assert :ok == Toolchain.validate_private_dir!(good)

    link = Path.join(base, "hijack_link")
    File.ln_s!(good, link)
    assert {:error, :eexist} == NIF.mkdir_private(link)

    assert_raise RuntimeError, ~r/possible symlink hijack/, fn ->
      Toolchain.validate_private_dir!(link)
    end

    loose = Path.join(base, "loose")
    File.mkdir_p!(loose)
    File.chmod!(loose, 0o777)

    assert_raise RuntimeError, ~r/group\/other write bits set/, fn ->
      Toolchain.validate_private_dir!(loose)
    end
  end

  test "host libc ABI NIF and precompiled ABI compatibility enforce forward-compatible version rules" do
    libc = NIF.libc_abi()
    assert is_binary(libc) and libc != ""

    case :os.type() do
      {:unix, :darwin} -> assert libc == "macos"
      {:unix, :linux} -> assert libc == "musl" or String.starts_with?(libc, "gnu")
      _ -> :ok
    end

    # Forward-compatible glibc and macOS versions are accepted
    assert Toolchain.abi_compatible?("linux-x86_64-gnu2.35", "linux-x86_64-gnu2.39")
    assert Toolchain.abi_compatible?("linux-x86_64-gnu2.39", "linux-x86_64-gnu2.39")
    assert Toolchain.abi_compatible?("darwin-aarch64-macos15", "darwin-aarch64-macos26")
    assert Toolchain.abi_compatible?("linux-aarch64-musl", "linux-aarch64-musl")

    # Newer built ABI on older host, mismatched libc family, arch, OS, or unknown version fail closed
    refute Toolchain.abi_compatible?("linux-x86_64-gnu2.39", "linux-x86_64-gnu2.35")
    refute Toolchain.abi_compatible?("darwin-aarch64-macos26", "darwin-aarch64-macos15")
    refute Toolchain.abi_compatible?("linux-x86_64-gnu2.39", "linux-aarch64-gnu2.39")
    refute Toolchain.abi_compatible?("linux-x86_64-gnu2.39", "linux-x86_64-musl")
    refute Toolchain.abi_compatible?("linux-x86_64-gnu2.39", "linux-x86_64-gnu")
    refute Toolchain.abi_compatible?("darwin-aarch64-macos26", "linux-aarch64-gnu2.39")
  end

  test "published artifacts are mode 0555, embed relocatable install_name, and hash effective targets" do
    cache = fresh_dir("dfm_meta_cache")
    src = sample_runtime_add_source("meta")

    {:ok, build} = Toolchain.compile_shared_lib(src, device: :cpu, cache_dir: cache)
    assert File.regular?(build.path)
    assert Toolchain.valid_shared_lib_binary?(build.path)
    assert build.standalone == false
    refute Toolchain.standalone_shared_lib?(build.path)
    assert Toolchain.runtime_libs_present?(build.runtime_dir)

    # Published artifact is read-only + executable (0555)
    {:ok, %File.Stat{mode: mode}} = File.stat(build.path)
    assert band(mode, 0o777) == 0o555

    # Env directory includes schema, host os-arch-abi, mojo version, and runtime sha8
    assert String.contains?(build.env_key, "v#{Toolchain.cache_schema()}/")
    assert String.contains?(build.env_key, Toolchain.host_os_arch_abi())

    # Effective target comes directly from mojo build --print-effective-target
    {:ok, mojo} = Toolchain.find_mojo()
    {:ok, eff} = Toolchain.effective_target(mojo, [])
    assert eff =~ "--target-triple"
    assert eff =~ "--target-cpu"

    # macOS LC_ID_DYLIB uses deterministic @loader_path/<filename> and passes codesign
    if :os.type() == {:unix, :darwin} do
      {id_out, 0} = System.cmd("otool", ["-D", build.path], stderr_to_stdout: true)
      assert id_out =~ "@loader_path/#{Path.basename(build.path)}"
      {_, 0} = System.cmd("codesign", ["--verify", build.path], stderr_to_stdout: true)
    end

    # force: true compiles into node-private dir without overwriting the live shared inode
    {:ok, %File.Stat{inode: orig_inode}} = File.stat(build.path)
    {:ok, forced} = Toolchain.compile_shared_lib(src, device: :cpu, cache_dir: cache, force: true)
    refute forced.path == build.path
    assert String.starts_with?(forced.path, Toolchain.node_private_cache_dir())
    {:ok, %File.Stat{inode: after_inode}} = File.stat(build.path)
    assert orig_inode == after_inode
  end

  test "multiple concurrent OS processes publish the same kernel immutably with zero races" do
    cache = fresh_dir("dfm_mp_race")
    nonce = :crypto.strong_rand_bytes(6) |> Base.encode16(case: :lower)
    src = sample_add_source("mp_#{nonce}")
    src_file = Path.join(cache, "input.mojo")
    File.write!(src_file, src)

    mix_bin = System.find_executable("mix")
    assert is_binary(mix_bin)

    script = """
    src = File.read!(#{inspect(src_file)})
    {:ok, k} = DarkFlameMaster.Kernel.compile(src, device: :cpu, symbol: "add_mp_#{nonce}", abi: :raw, cache_dir: #{inspect(cache)})
    a = <<3.5::float-native-32>>
    b = <<4.25::float-native-32>>
    {:ok, [<<out::float-native-32>>]} = DarkFlameMaster.Kernel.invoke(k, [a, b], [4])
    IO.puts("OK:" <> k.path <> ":" <> Float.to_string(out))
    """

    results =
      1..3
      |> Task.async_stream(
        fn _ ->
          System.cmd(mix_bin, ["run", "--no-compile", "-e", script],
            cd: File.cwd!(),
            env: [{"MIX_ENV", Atom.to_string(Mix.env())}],
            stderr_to_stdout: true
          )
        end,
        max_concurrency: 3,
        timeout: 120_000
      )
      |> Enum.map(fn {:ok, res} -> res end)

    paths =
      Enum.map(results, fn {out, status} ->
        assert status == 0, "concurrent OS process failed (status #{status}):\n#{out}"
        line = out |> String.split("\n", trim: true) |> Enum.find(&String.starts_with?(&1, "OK:"))
        assert is_binary(line), "missing OK line in output:\n#{out}"
        ["OK", path, val] = String.split(line, ":")
        assert val == "7.75"
        path
      end)

    assert length(Enum.uniq(paths)) == 1,
           "expected all concurrent processes to share one published path, got #{inspect(paths)}:\n" <>
             Enum.map_join(results, "\n---\n", fn {out, st} -> "[status=#{st}]\n#{out}" end)

    [published] = Enum.uniq(paths)
    assert Toolchain.valid_shared_lib_binary?(published)

    # No leftover .tmp staging subdirectories after clean completion
    tmp_dir = Path.join(Path.dirname(published), ".tmp")
    assert not File.dir?(tmp_dir) or File.ls!(tmp_dir) == []
  end

  test "corrupt or truncated shared cache artifact recovers into cached private dir without recompile storm" do
    cache = fresh_dir("dfm_corrupt_cache")
    nonce = :crypto.strong_rand_bytes(6) |> Base.encode16(case: :lower)
    src = sample_add_source("corrupt_#{nonce}")

    # Case A: 0-byte truncated file caught at Toolchain level
    {:ok, build} = Toolchain.compile_shared_lib(src, device: :cpu, cache_dir: cache)
    shared_path = build.path
    File.chmod!(shared_path, 0o644)
    File.write!(shared_path, <<>>)
    File.chmod!(shared_path, 0o555)
    assert File.stat!(shared_path).size == 0

    {:ok, kernel1} =
      Kernel.compile(src,
        device: :cpu,
        symbol: "add_corrupt_#{nonce}",
        abi: :raw,
        cache_dir: cache
      )

    refute kernel1.path == shared_path
    assert String.starts_with?(kernel1.path, Toolchain.node_private_cache_dir())
    assert File.regular?(shared_path)
    assert File.stat!(shared_path).size == 0

    # Repeat call must hit ETS + cached private fallback with zero recompilation or new path
    {:ok, kernel2} =
      Kernel.compile(src,
        device: :cpu,
        symbol: "add_corrupt_#{nonce}",
        abi: :raw,
        cache_dir: cache
      )

    assert kernel2.path == kernel1.path
    assert kernel2.ref == kernel1.ref
    assert kernel2.cached == true

    {:ok, [<<out::float-native-32>>]} =
      Kernel.invoke(kernel2, [<<1.5::float-native-32>>, <<2.25::float-native-32>>], [4])

    assert_in_delta out, 3.75, 1.0e-5

    # Case B: Valid 4-byte binary header with corrupt payload (passes magic check, fails dlopen)
    nonce_b = :crypto.strong_rand_bytes(6) |> Base.encode16(case: :lower)
    src_b = sample_add_source("dlopen_bad_#{nonce_b}")
    {:ok, build_b} = Toolchain.compile_shared_lib(src_b, device: :cpu, cache_dir: cache)
    bad_path = build_b.path
    File.chmod!(bad_path, 0o644)
    File.write!(bad_path, fake_shared_lib_bytes("corrupt-payload-#{nonce_b}"))
    File.chmod!(bad_path, 0o555)
    assert Toolchain.valid_shared_lib_binary?(bad_path)

    {:ok, kb1} =
      Kernel.compile(src_b,
        device: :cpu,
        symbol: "add_dlopen_bad_#{nonce_b}",
        abi: :raw,
        cache_dir: cache
      )

    refute kb1.path == bad_path
    assert String.starts_with?(kb1.path, Toolchain.node_private_cache_dir())

    # Second call hits ETS directly under original shared path key (zero dlopen retry / recompile)
    {:ok, kb2} =
      Kernel.compile(src_b,
        device: :cpu,
        symbol: "add_dlopen_bad_#{nonce_b}",
        abi: :raw,
        cache_dir: cache
      )

    assert kb2.path == kb1.path
    assert kb2.ref == kb1.ref
    assert kb2.cached == true

    # Even after ETS clear, private fallback reuses the exact deterministic file on disk
    DarkFlameMaster.Coordinator.clear_cache()

    {:ok, kb3} =
      Kernel.compile(src_b,
        device: :cpu,
        symbol: "add_dlopen_bad_#{nonce_b}",
        abi: :raw,
        cache_dir: cache
      )

    assert kb3.path == kb1.path

    {:ok, [<<out_b::float-native-32>>]} =
      Kernel.invoke(kb3, [<<5.0::float-native-32>>, <<6.5::float-native-32>>], [4])

    assert_in_delta out_b, 11.5, 1.0e-5

    # Case C: Corrupt runtime library in shared cache on cold MISS falls back cleanly to private cache
    corrupt_rt_cache = fresh_dir("dfm_corrupt_rt_miss")
    nonce_c = :crypto.strong_rand_bytes(6) |> Base.encode16(case: :lower)
    warm_src = sample_runtime_add_source("rt_warm_#{nonce_c}")

    {:ok, warm_build} =
      Toolchain.compile_shared_lib(warm_src, device: :cpu, cache_dir: corrupt_rt_cache)

    rt_lib = Path.join(warm_build.runtime_dir, "libMSupportGlobals#{Toolchain.shared_lib_ext()}")
    File.chmod!(rt_lib, 0o644)
    File.write!(rt_lib, <<>>)
    File.chmod!(rt_lib, 0o555)

    cold_src = sample_runtime_add_source("rt_miss_#{nonce_c}")

    {:ok, kc} =
      Kernel.compile(cold_src,
        device: :cpu,
        symbol: "add_rt_miss_#{nonce_c}",
        abi: :raw,
        cache_dir: corrupt_rt_cache
      )

    assert String.starts_with?(kc.path, Toolchain.node_private_cache_dir())
    assert File.stat!(rt_lib).size == 0

    {:ok, [<<out_c::float-native-32>>]} =
      Kernel.invoke(kc, [<<4.0::float-native-32>>, <<7.5::float-native-32>>], [4])

    assert_in_delta out_c, 11.5, 1.0e-5
  end

  test "read-only shared cache serves hits with zero writes and falls back cleanly on miss" do
    cache = fresh_dir("dfm_ro_cache")
    nonce = :crypto.strong_rand_bytes(6) |> Base.encode16(case: :lower)
    src = sample_add_source("ro_#{nonce}")
    mojo = %Mojo{code: "def ro_check_#{nonce}(x: Int) -> Int:\n    return x + 1\n"}

    {:ok, build} = Toolchain.compile_shared_lib(src, device: :cpu, cache_dir: cache)

    assert :ok ==
             Toolchain.check_source(mojo, :standalone,
               cache_dir: cache,
               env_check: nil,
               mojo_sigils: [check: [:cpu], cache: true]
             )

    env_dir = Path.dirname(build.path)
    checks_dir = Path.join(env_dir, "checks")

    # Lock entire cache tree read-only (0555), including .tmp
    for d <- [
          checks_dir,
          Path.join(env_dir, ".tmp"),
          env_dir,
          Path.dirname(env_dir),
          Path.dirname(Path.dirname(env_dir)),
          cache
        ] do
      if File.dir?(d), do: File.chmod!(d, 0o555)
    end

    {:ok, hit} = Toolchain.compile_shared_lib(src, device: :cpu, cache_dir: cache)
    assert hit.cached == true
    assert hit.path == build.path

    assert :ok ==
             Toolchain.check_source(mojo, :standalone,
               cache_dir: cache,
               env_check: nil,
               mojo_sigils: [check: [:cpu], cache: true]
             )

    # Cold MISS against read-only explicit shared cache falls back to node-private cache cleanly.
    # POSIX 0555 directory permissions are bypassed when running as root (CAP_DAC_OVERRIDE),
    # so probe enforcement before asserting the :eacces private-fallback path.
    ro_probe = Path.join(env_dir, ".ro_probe_#{nonce}")

    ro_enforced? =
      case File.write(ro_probe, "x") do
        :ok ->
          File.rm(ro_probe)
          false

        {:error, reason} when reason in [:eacces, :erofs, :eperm] ->
          true

        _ ->
          false
      end

    miss_nonce = :crypto.strong_rand_bytes(6) |> Base.encode16(case: :lower)
    miss_src = sample_add_source("ro_miss_#{miss_nonce}")

    {:ok, k_miss1} =
      Kernel.compile(miss_src,
        device: :cpu,
        symbol: "add_ro_miss_#{miss_nonce}",
        abi: :raw,
        cache_dir: cache
      )

    if ro_enforced? do
      assert String.starts_with?(k_miss1.path, Toolchain.node_private_cache_dir())
    end

    {:ok, k_miss2} =
      Kernel.compile(miss_src,
        device: :cpu,
        symbol: "add_ro_miss_#{miss_nonce}",
        abi: :raw,
        cache_dir: cache
      )

    assert k_miss2.path == k_miss1.path
    assert k_miss2.ref == k_miss1.ref

    {:ok, [<<sum::float-native-32>>]} =
      Kernel.invoke(k_miss2, [<<2.0::float-native-32>>, <<9.0::float-native-32>>], [4])

    assert_in_delta sum, 11.0, 1.0e-5
  end

  test "AOT manifest defaults to portable CPU baseline and rejects version, schema, ABI, target, native, and runtime mismatches" do
    out_dir = fresh_dir("dfm_aot_manifest_check")
    src = sample_runtime_add_source("aot_v2")
    default_cpu = Toolchain.default_aot_target_cpu()

    {:ok, _summary} =
      AOT.precompile([{:mojo, src, symbol: "add_aot_v2"}], output_dir: out_dir)

    manifest = Toolchain.read_manifest(out_dir)
    assert manifest.version == 2
    assert manifest.cache_schema == Toolchain.cache_schema()
    assert manifest.os_arch_abi == Toolchain.host_os_arch_abi()
    assert manifest.nif_abi == Toolchain.nif_abi()
    assert manifest.native_host_cpu == false
    assert manifest.runtime_required == true
    assert is_binary(manifest.env_key)
    assert is_binary(manifest.runtime_sha8) and byte_size(manifest.runtime_sha8) == 8
    assert is_binary(manifest.runtime_sha256) and byte_size(manifest.runtime_sha256) == 64
    assert String.starts_with?(manifest.runtime_sha256, manifest.runtime_sha8)

    key = Toolchain.source_key(:cpu, src)

    if default_cpu do
      assert ["--target-cpu", default_cpu] == manifest.target_meta[key].target_flags
    end

    # Explicit mismatched runtime --target-cpu must be rejected
    assert {:error, cpu_msg} =
             Toolchain.compile_shared_lib(src,
               device: :cpu,
               target_cpu: "nonexistent-cpu-baseline",
               precompiled_dir: out_dir,
               mojo_path: :disabled
             )

    assert cpu_msg =~ "was not built with requested --target-cpu"

    # Missing target_meta entry must fail closed (never silently pass)
    no_meta_dir = fresh_dir("dfm_aot_no_meta")
    File.cp_r!(out_dir, no_meta_dir)
    no_meta_manifest = Map.put(manifest, :target_meta, %{})
    File.write!(Path.join(no_meta_dir, "manifest.etf"), :erlang.term_to_binary(no_meta_manifest))

    assert {:error, meta_msg} =
             Toolchain.compile_shared_lib(src,
               device: :cpu,
               precompiled_dir: no_meta_dir,
               mojo_path: :disabled
             )

    assert meta_msg =~ "missing valid target metadata"

    # Explicitly building with target_cpu: "native" flags native_host_cpu and blocks blind offline loads
    native_dir = fresh_dir("dfm_aot_native_cpu")
    native_src = sample_add_source("aot_native")

    {:ok, _} =
      AOT.precompile([{:mojo, native_src, symbol: "add_aot_native"}],
        output_dir: native_dir,
        target_cpu: "native"
      )

    native_manifest = Toolchain.read_manifest(native_dir)
    assert native_manifest.native_host_cpu == true

    assert {:error, native_msg} =
             Toolchain.compile_shared_lib(native_src,
               device: :cpu,
               precompiled_dir: native_dir,
               mojo_path: :disabled
             )

    assert native_msg =~ "built for native host CPU"

    assert {:ok, native_hit} =
             Toolchain.compile_shared_lib(native_src,
               device: :cpu,
               precompiled_dir: native_dir,
               mojo_path: :disabled,
               allow_native_precompiled: true
             )

    assert native_hit.precompiled == true

    # Reject legacy v1 manifest (must not silently bypass ABI checks)
    v1_dir = fresh_dir("dfm_aot_v1")
    v1_manifest = %{version: 1, entries: manifest.entries, mojo_semver: manifest.mojo_semver}
    File.write!(Path.join(v1_dir, "manifest.etf"), :erlang.term_to_binary(v1_manifest))

    assert {:error, msg} =
             Toolchain.compile_shared_lib(src,
               device: :cpu,
               precompiled_dir: v1_dir,
               mojo_path: :disabled
             )

    assert msg =~ "unsupported version"

    # Reject wrong cache_schema
    bad_schema_dir = fresh_dir("dfm_aot_bad_schema")
    bad_schema = Map.put(manifest, :cache_schema, 999)
    File.write!(Path.join(bad_schema_dir, "manifest.etf"), :erlang.term_to_binary(bad_schema))

    assert {:error, msg} =
             Toolchain.compile_shared_lib(src,
               device: :cpu,
               precompiled_dir: bad_schema_dir,
               mojo_path: :disabled
             )

    assert msg =~ "cache schema"

    # Reject incompatible os_arch_abi
    bad_dir = fresh_dir("dfm_aot_bad_abi")
    bad_manifest = Map.put(manifest, :os_arch_abi, "linux-riscv64-gnu")
    File.write!(Path.join(bad_dir, "manifest.etf"), :erlang.term_to_binary(bad_manifest))

    assert {:error, msg} =
             Toolchain.compile_shared_lib(src,
               device: :cpu,
               precompiled_dir: bad_dir,
               mojo_path: :disabled
             )

    assert msg =~ "incompatible with host"

    # Reject mismatched staged runtime_sha8 on load AND stale runtime dir on AOT rebuild without --clean
    stale_dir = fresh_dir("dfm_aot_stale_rt")
    File.cp_r!(out_dir, stale_dir)
    rt_file = Path.join(stale_dir, "libMSupportGlobals#{Toolchain.shared_lib_ext()}")
    File.chmod!(rt_file, 0o644)
    File.write!(rt_file, fake_shared_lib_bytes("stale-old-mojo-runtime"))
    File.chmod!(rt_file, 0o555)

    assert {:error, load_msg} =
             Toolchain.compile_shared_lib(src,
               device: :cpu,
               precompiled_dir: stale_dir,
               mojo_path: :disabled
             )

    assert load_msg =~ "does not match manifest runtime_sha8"

    assert {:error, rebuild_msg} =
             AOT.precompile(
               [{:mojo, sample_add_source("aot_v2_new"), symbol: "add_aot_v2_new"}],
               output_dir: stale_dir
             )

    assert rebuild_msg =~ "stale Mojo runtime libraries"
    assert rebuild_msg =~ "mix dfm.compile --clean"
  end

  test "dlsym missing symbol on cached kernel fails without triggering private recompile" do
    cache = fresh_dir("dfm_dlsym_no_fallback")
    nonce = :crypto.strong_rand_bytes(6) |> Base.encode16(case: :lower)
    src = sample_add_source("dlsym_#{nonce}")

    # Warm valid shared cache artifact
    {:ok, build} = Toolchain.compile_shared_lib(src, device: :cpu, cache_dir: cache)
    priv_before = Path.wildcard(Path.join([Toolchain.node_private_cache_dir(), "**", "libdfm_*"]))

    # Missing symbol is a caller/symbol error, NOT a dlopen/corrupt-binary error
    assert {:error, msg} =
             Kernel.compile(src,
               device: :cpu,
               symbol: "nonexistent_symbol_#{nonce}",
               abi: :raw,
               cache_dir: cache
             )

    assert msg =~ "nonexistent_symbol_#{nonce}"
    priv_after = Path.wildcard(Path.join([Toolchain.node_private_cache_dir(), "**", "libdfm_*"]))
    assert priv_after == priv_before
    assert File.regular?(build.path)
  end

  @tag :gpu
  test "invalid GPU device_id fails without triggering pointless private runtime recompile" do
    # Warm valid GPU runtime cache first
    assert {:ok, _ctx} = DarkFlameMaster.GPU.context(device_id: 0)
    priv_before = Path.wildcard(Path.join([Toolchain.node_private_cache_dir(), "**", "libdfm_*"]))

    assert {:error, msg} = DarkFlameMaster.GPU.context(device_id: 999)
    assert is_binary(msg)
    priv_after = Path.wildcard(Path.join([Toolchain.node_private_cache_dir(), "**", "libdfm_*"]))
    assert priv_after == priv_before
  end

  test "process-lifetime NIF runtime lock rejects incomplete runtime dirs and survives Coordinator cache clear" do
    # Ensure the real runtime is loaded and locked first
    src = sample_add_source("rt_lock")
    {:ok, _k} = Kernel.compile(src, device: :cpu, symbol: "add_rt_lock", abi: :raw)

    ext = Toolchain.shared_lib_ext()

    # Incomplete runtime dir (only 3 of 4 runtime libs) must fail closed
    incomplete_rt = fresh_dir("dfm_incomplete_rt")
    write_fake_runtime_set(incomplete_rt, "inc")
    File.rm!(Path.join(incomplete_rt, "libAsyncRTMojoBindings#{ext}"))

    assert {:error, inc_msg} = Toolchain.prepare_load(incomplete_rt)
    assert inc_msg =~ "incomplete or invalid Mojo runtime libraries"

    # Clear ETS cache; native C NIF runtime lock must remain active and reject different runtime
    DarkFlameMaster.Coordinator.clear_cache()
    fake_rt = fresh_dir("dfm_fake_second_venv")
    write_fake_runtime_set(fake_rt, "second-venv")

    assert {:error, msg} = Toolchain.prepare_load(fake_rt)
    assert msg =~ "refusing to mix two different Mojo runtimes in one BEAM process"
  end

  test "runtime_libs_present? accepts mixed .dylib/.so runtime sets on macOS and rejects corrupt files" do
    mixed_dir = fresh_dir("dfm_mixed_rt_ext")
    ext = Toolchain.shared_lib_ext()

    for {base, lib_ext} <- [
          {"libLLVMSupport", ext},
          {"libMSupportGlobals", ext},
          {"libAsyncRTRuntimeGlobals", ".so"},
          {"libKGENCompilerRTShared", ext},
          {"libMDriverCompilation", ext},
          {"libMDriver", ext},
          {"libAsyncRTMojoBindings", ext}
        ] do
      File.write!(Path.join(mixed_dir, "#{base}#{lib_ext}"), fake_shared_lib_bytes("mix-#{base}"))
    end

    assert Toolchain.runtime_libs_present?(mixed_dir)

    File.write!(Path.join(mixed_dir, "libAsyncRTRuntimeGlobals.so"), "not-a-binary")
    refute Toolchain.runtime_libs_present?(mixed_dir)
  end

  test "partial runtime preload failure taints native lock against loading a different runtime" do
    # Obtain a real staged runtime dir so lib #0 loads cleanly while lib #1 fails dlopen
    cache = fresh_dir("dfm_partial_taint_src")

    {:ok, build} =
      Toolchain.compile_shared_lib(sample_runtime_add_source("taint_src"),
        device: :cpu,
        cache_dir: cache
      )

    ext = Toolchain.shared_lib_ext()

    partial_dir = fresh_dir("dfm_partial_rt")
    write_fake_runtime_set(partial_dir, "partial-corrupt")

    for stem <- ["libLLVMSupport", "libMSupportGlobals"] do
      src_lib = Path.join(build.runtime_dir, "#{stem}#{ext}")
      if File.exists?(src_lib), do: File.cp!(src_lib, Path.join(partial_dir, "#{stem}#{ext}"))
    end

    other_dir = fresh_dir("dfm_other_rt")
    write_fake_runtime_set(other_dir, "other-runtime")

    mix_bin = System.find_executable("mix")
    assert is_binary(mix_bin)

    script = """
    alias DarkFlameMaster.Toolchain
    {:error, err1} = Toolchain.prepare_load(#{inspect(partial_dir)})
    {:error, err2} = Toolchain.prepare_load(#{inspect(other_dir)})
    if String.contains?(err1, "failed to load shared library") and
         String.contains?(err2, "refusing to mix two different Mojo runtimes") do
      IO.puts("TAINT_OK")
    else
      IO.puts("TAINT_FAIL:" <> inspect({err1, err2}))
      System.halt(1)
    end
    """

    {out, status} =
      System.cmd(mix_bin, ["run", "--no-compile", "-e", script],
        cd: File.cwd!(),
        env: [{"MIX_ENV", Atom.to_string(Mix.env())}],
        stderr_to_stdout: true
      )

    assert status == 0, "partial runtime taint test failed (status #{status}):\n#{out}"
    assert out =~ "TAINT_OK"
  end

  test "optional Mojo 1.3+ split runtime libraries are validated and reject corrupt files or dangling symlinks" do
    ext = Toolchain.shared_lib_ext()

    # 4-lib core runtime layout is valid
    rt_core = fresh_dir("dfm_rt_core")
    write_fake_runtime_set(rt_core, "core")
    assert Toolchain.runtime_libs_present?(rt_core)

    # 7-lib split runtime layout with LLVM and MDriver libs is valid
    rt_split = fresh_dir("dfm_rt_split")
    write_fake_runtime_set(rt_split, "split")

    for base <- ["libLLVMSupport", "libMDriverCompilation", "libMDriver"] do
      File.write!(Path.join(rt_split, "#{base}#{ext}"), fake_shared_lib_bytes("split-#{base}"))
    end

    assert Toolchain.runtime_libs_present?(rt_split)

    # Corrupt optional 1.3+ library must fail validation and prepare_load
    corrupt_opt = fresh_dir("dfm_rt_v13_corrupt_opt")
    write_fake_runtime_set(corrupt_opt, "v13-bad")
    File.write!(Path.join(corrupt_opt, "libLLVMSupport#{ext}"), "not-a-shared-lib")
    refute Toolchain.runtime_libs_present?(corrupt_opt)
    assert {:error, corrupt_msg} = Toolchain.prepare_load(corrupt_opt)
    assert corrupt_msg =~ "libLLVMSupport#{ext}"

    # Dangling symlink on optional 1.3+ library must also fail validation
    dangling_opt = fresh_dir("dfm_rt_v13_dangling_opt")
    write_fake_runtime_set(dangling_opt, "v13-dangle")

    File.ln_s!(
      "/nonexistent/dfm_missing_driver#{ext}",
      Path.join(dangling_opt, "libMDriver#{ext}")
    )

    refute Toolchain.runtime_libs_present?(dangling_opt)
    assert {:error, dangle_msg} = Toolchain.prepare_load(dangling_opt)
    assert dangle_msg =~ "libMDriver#{ext}"
  end

  test "NIF rejects dlopen before runtime lock, rejects non-SHA-256 runtime ids, and reloads via on_upgrade" do
    refute function_exported?(NIF, :preload_lib, 1)

    # Truncated 8-char SHA and non-hex 64-char strings must be rejected with ArgumentError
    assert_raise ArgumentError, fn ->
      NIF.lock_and_preload_runtime("deadbeef", ["/tmp/libMSupportGlobals.so"])
    end

    assert_raise ArgumentError, fn ->
      NIF.lock_and_preload_runtime(String.duplicate("g", 64), [
        "/tmp/libMSupportGlobals.so"
      ])
    end

    assert_raise ArgumentError, fn ->
      NIF.lock_and_preload_runtime(
        <<0>> <> String.duplicate("a", 63),
        ["/tmp/libMSupportGlobals.so"]
      )
    end

    mix_bin = System.find_executable("mix")
    assert is_binary(mix_bin)

    tmp_dir = fresh_dir("dfm_nif_upgrade")

    orig_nif_so = Application.app_dir(:dark_flame_master, "priv/dfm_nif.so")
    v2_base = Path.join(tmp_dir, "dfm_nif_v2")
    File.cp!(orig_nif_so, v2_base <> ".so")

    # Fresh BEAM process:
    # 1. Both dlopen entry points fail closed in C before runtime lock.
    # 2. Same-image hot reload invokes on_upgrade and succeeds cleanly.
    # 3. Cross-image hot upgrade (copy of dfm_nif.so at a distinct path, matching ABI tag)
    #    takes over live resources, adopts shared g_rt lock state, and survives :code.purge.
    script = """
    alias DarkFlameMaster.{NIF, Toolchain}
    {:error, :runtime_not_locked} = NIF.load_kernel("/tmp/nonexistent.so", "sym", :raw)
    {:error, :runtime_not_locked} = NIF.runtime_open("/tmp/nonexistent.so")

    # Same-image reload
    {NIF, beam_bin, beam_path} = :code.get_object_code(NIF)
    {:module, NIF} = :code.load_binary(NIF, beam_path, beam_bin)
    euid1 = NIF.geteuid()

    # Lock Mojo runtime, compile & load a live runtime-linked CPU kernel resource on image 1
    {:ok, build} =
      Toolchain.compile_shared_lib(
        #{inspect(sample_runtime_add_source("nif_upgrade"))},
        device: :cpu,
        cache_dir: #{inspect(tmp_dir)}
      )

    false = build.standalone
    # Runtime-linked binary MUST fail closed before runtime lock in C NIF
    {:error, :runtime_not_locked} = NIF.load_kernel(build.path, "add_nif_upgrade", :raw)

    :ok = Toolchain.prepare_load(build.runtime_dir)
    {:ok, k1} = NIF.load_kernel(build.path, "add_nif_upgrade", :raw)

    # Cross-image hot upgrade to a distinct .so path with matching ABI tag
    nif_src = File.read!("lib/dark_flame_master/nif.ex")
    v2_src =
      String.replace(
        nif_src,
        ~s|:filename.join(:code.priv_dir(:dark_flame_master), ~c"dfm_nif")|,
        "~c" <> #{inspect(inspect(v2_base))}
      )

    true = v2_src != nif_src
    true = String.contains?(v2_src, #{inspect(v2_base)})

    Code.compiler_options(ignore_module_conflict: true)
    [{NIF, _v2_beam}] = Code.compile_string(v2_src)
    true = :erlang.check_old_code(NIF)
    true = :code.soft_purge(NIF)
    false = :erlang.check_old_code(NIF)
    euid2 = NIF.geteuid()

    # Live CPU kernel resource allocated by image 1 must keep working under image 2 after purge
    a = <<1.0::float-native-32>>
    b = <<10.0::float-native-32>>
    {:ok, [out_bin]} = NIF.cpu_invoke(nil, k1, [a, b], [4], {}, 1, 1)
    expected = <<11.0::float-native-32>>
    ^expected = out_bin

    # Image 2 must inherit the locked g_rt state from image 1 (reaches dlopen, NOT runtime-lock error)
    {:error, {:dlopen_failed, _}} = NIF.load_kernel("/tmp/nonexistent_after_upgrade.so", "sym", :raw)

    if is_integer(euid1) and euid1 >= 0 and euid1 == euid2 do
      IO.puts("NIF_ENFORCE_AND_UPGRADE_OK")
    else
      IO.puts("NIF_FAIL:" <> inspect({euid1, euid2}))
      System.halt(1)
    end
    """

    {out, status} =
      System.cmd(mix_bin, ["run", "--no-compile", "-e", script],
        cd: File.cwd!(),
        env: [{"MIX_ENV", Atom.to_string(Mix.env())}],
        stderr_to_stdout: true
      )

    assert status == 0, "NIF enforcement/upgrade test failed (status #{status}):\n#{out}"
    assert out =~ "NIF_ENFORCE_AND_UPGRADE_OK"
  end

  test "NIF on_upgrade refuses incompatible previous image lacking matching ABI tag" do
    cc = System.find_executable("cc")
    elixir_bin = System.find_executable("elixir")
    assert is_binary(cc) and is_binary(elixir_bin)

    tmp_dir = fresh_dir("dfm_abi_refuse")

    stub_c = Path.join(tmp_dir, "old_dfm_nif.c")
    stub_base = Path.join(tmp_dir, "old_dfm_nif")
    stub_so = stub_base <> ".so"

    File.write!(stub_c, """
    #include <erl_nif.h>
    static int old_on_load(ErlNifEnv *env, void **priv_data, ERL_NIF_TERM load_info) {
        (void)env; (void)load_info;
        *priv_data = NULL;
        return 0;
    }
    static ERL_NIF_TERM stub_cpu_count(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
        (void)argc; (void)argv;
        return enif_make_int(env, 1);
    }
    static ErlNifFunc funcs[] = { {"cpu_count", 0, stub_cpu_count, 0} };
    ERL_NIF_INIT(Elixir.DarkFlameMaster.NIF, funcs, old_on_load, NULL, NULL, NULL)
    """)

    erts_inc =
      Path.join([
        to_string(:code.root_dir()),
        "erts-#{:erlang.system_info(:version)}",
        "include"
      ])

    cc_args =
      case :os.type() do
        {:unix, :darwin} ->
          [
            "-dynamiclib",
            "-fPIC",
            "-undefined",
            "dynamic_lookup",
            "-I",
            erts_inc,
            "-o",
            stub_so,
            stub_c
          ]

        _ ->
          ["-shared", "-fPIC", "-I", erts_inc, "-o", stub_so, stub_c]
      end

    {cc_out, cc_status} = System.cmd(cc, cc_args, stderr_to_stdout: true)
    assert cc_status == 0, "failed to compile ABI stub NIF: #{cc_out}"

    ebin_dir = Mix.Project.compile_path()
    real_beam_path = Path.join(ebin_dir, "Elixir.DarkFlameMaster.NIF.beam")
    assert File.regular?(real_beam_path)

    script = """
    real_beam = File.read!(#{inspect(real_beam_path)})
    Code.compiler_options(ignore_module_conflict: true)

    [{DarkFlameMaster.NIF, _}] =
      Code.compile_string(\"\"\"
      defmodule DarkFlameMaster.NIF do
        @on_load :load_nif
        def load_nif, do: :erlang.load_nif(#{inspect(String.to_charlist(stub_base))}, 0)
        def cpu_count, do: :erlang.nif_error(:nif_not_loaded)
      end
      \"\"\")

    1 = DarkFlameMaster.NIF.cpu_count()

    # Add project ebin AFTER stub NIF is loaded so :code.priv_dir finds real priv/dfm_nif.so
    true = :code.add_patha(#{inspect(String.to_charlist(ebin_dir))})
    :ok = :application.load(:dark_flame_master)

    # 1. Loading the compiled real NIF beam must fail with :on_load_failure and leave old NIF intact
    {:error, :on_load_failure} =
      :code.load_binary(DarkFlameMaster.NIF, ~c"Elixir.DarkFlameMaster.NIF.beam", real_beam)

    1 = DarkFlameMaster.NIF.cpu_count()

    # 2. Capture the exact :erlang.load_nif/2 return value from the full NIF module to verify :upgrade
    :ets.new(:dfm_abi_probe, [:named_table, :public])
    nif_src = File.read!("lib/dark_flame_master/nif.ex")

    probe_src =
      String.replace(
        nif_src,
        ":erlang.load_nif(path, 0)",
        "(res = :erlang.load_nif(path, 0); :ets.insert(:dfm_abi_probe, {:res, res}); res)"
      )

    true = probe_src != nif_src

    try do
      Code.compile_string(probe_src)
    rescue
      e in [MatchError, ErlangError] -> {:ignored, e}
    end

    case :ets.lookup(:dfm_abi_probe, :res) do
      [{:res, {:error, {:upgrade, reason}}}] ->
        reason_str = to_string(reason)
        true = String.contains?(reason_str, "unsuccessful")
        1 = DarkFlameMaster.NIF.cpu_count()
        IO.puts("ABI_UPGRADE_REFUSED_OK:" <> reason_str)

      other ->
        IO.puts("ABI_UPGRADE_UNEXPECTED:" <> inspect(other))
        System.halt(1)
    end
    """

    {out, status} =
      System.cmd(elixir_bin, ["-e", script],
        cd: File.cwd!(),
        stderr_to_stdout: true
      )

    assert status == 0, "ABI refusal test failed (status #{status}):\n#{out}"
    assert out =~ "ABI_UPGRADE_REFUSED_OK:"
  end

  test "NIF OS loader scan detects mismatched and in-place replaced Mojo runtime images" do
    cc = System.find_executable("cc")
    mix_bin = System.find_executable("mix")
    assert is_binary(cc) and is_binary(mix_bin)

    tmp_dir = fresh_dir("dfm_loader_scan")
    dir_x = Path.join(tmp_dir, "dir_x")
    dir_y = Path.join(tmp_dir, "dir_y")
    File.mkdir_p!(dir_x)
    File.mkdir_p!(dir_y)

    ext = Toolchain.shared_lib_ext()
    lib_x = Path.join(dir_x, "libMSupportGlobals#{ext}")
    lib_y = Path.join(dir_y, "libMSupportGlobals#{ext}")
    src_x = Path.join(tmp_dir, "lib_x.c")
    src_y = Path.join(tmp_dir, "lib_y.c")

    File.write!(src_x, "int dfm_probe_version_x(void) { return 101; }\n")
    File.write!(src_y, "int dfm_probe_version_y(void) { return 202; }\n")

    shared_flags =
      case :os.type() do
        {:unix, :darwin} -> ["-dynamiclib", "-fPIC"]
        _ -> ["-shared", "-fPIC", "-Wl,--build-id=sha1"]
      end

    {o1, s1} = System.cmd(cc, shared_flags ++ ["-o", lib_x, src_x], stderr_to_stdout: true)
    assert s1 == 0, "cc lib_x failed: #{o1}"
    {o2, s2} = System.cmd(cc, shared_flags ++ ["-o", lib_y, src_y], stderr_to_stdout: true)
    assert s2 == 0, "cc lib_y failed: #{o2}"

    script = """
    alias DarkFlameMaster.{NIF, Toolchain}
    sha_s = String.duplicate("a", 64)
    lib_x = #{inspect(lib_x)}
    lib_y = #{inspect(lib_y)}
    dir_x = #{inspect(dir_x)}
    dir_y = #{inspect(dir_y)}
    bad_second = Path.join(dir_x, "libAsyncRTRuntimeGlobals" <> Toolchain.shared_lib_ext())

    # 1. Load lib_x permanently and fail on missing second lib -> taints lock with sha_s
    {:error, {:dlopen_failed, {_, _}}} =
      NIF.lock_and_preload_runtime(sha_s, [lib_x, bad_second])

    # 2. Retry with same sha_s but different lib_y -> OS loader scan catches mismatched realpath
    {:error, {:foreign_runtime, conflict1}} =
      NIF.lock_and_preload_runtime(sha_s, [lib_y, bad_second])

    # 3. Atomically replace lib_x at the SAME path with lib_y (rename over old inode, matching
    #    real package/deploy upgrades without corrupting mapped pages) -> dev/ino check catches it
    lib_x_new = lib_x <> ".new"
    File.cp!(lib_y, lib_x_new)
    File.rename!(lib_x_new, lib_x)

    {:error, {:foreign_runtime, conflict2}} =
      NIF.lock_and_preload_runtime(sha_s, [lib_x, bad_second])

    expected_suffix = Path.join("dir_x", Path.basename(lib_x))

    if String.ends_with?(conflict1, expected_suffix) and
         String.ends_with?(conflict2, expected_suffix) do
      IO.puts("LOADER_CONFLICT_AND_INPLACE_OK")
    else
      IO.puts("LOADER_CONFLICT_UNEXPECTED:" <> inspect({conflict1, conflict2}))
      System.halt(1)
    end
    """

    {out, status} =
      System.cmd(mix_bin, ["run", "--no-compile", "-e", script],
        cd: File.cwd!(),
        env: [{"MIX_ENV", Atom.to_string(Mix.env())}],
        stderr_to_stdout: true
      )

    assert status == 0, "loader conflict test failed (status #{status}):\n#{out}"
    assert out =~ "LOADER_CONFLICT_AND_INPLACE_OK"
  end

  test "AOT runtime freshness check handles missing runtime dir without raising ArgumentError" do
    tmp_dir = fresh_dir("dfm_nort_freshness")
    seed_dir = fresh_dir("dfm_nort_seed")

    # Stage real runtime libraries into tmp_dir via a real runtime-linked CPU build
    {:ok, seed_build} =
      Toolchain.compile_shared_lib(sample_runtime_add_source("nort_seed"),
        device: :cpu,
        cache_dir: seed_dir
      )

    for stem <- Toolchain.runtime_lib_stems(),
        ext <- [".dylib", ".so"],
        src = Path.join(seed_build.runtime_dir, "#{stem}#{ext}"),
        File.regular?(src) do
      File.cp!(src, Path.join(tmp_dir, "#{stem}#{ext}"))
    end

    # Synthetic mojo wrapper with no sibling runtime lib/ so compute_env_key_with_sha falls back to "nort"
    fake_bin_dir = Path.join(tmp_dir, "fake_bin")
    File.mkdir_p!(fake_bin_dir)
    fake_mojo = Path.join(fake_bin_dir, "mojo")

    File.write!(fake_mojo, """
    #!/bin/sh
    if [ "$1" = "--version" ]; then
      echo "Mojo 1.3.0 (421b1046)"
      exit 0
    fi
    echo "--target-cpu=generic"
    exit 0
    """)

    File.chmod!(fake_mojo, 0o755)

    res =
      Toolchain.compile_shared_lib(
        sample_add_source("nort_check"),
        device: :cpu,
        mojo_path: fake_mojo,
        aot_build: %{output_dir: tmp_dir}
      )

    assert {:error, msg} = res
    assert msg =~ "stale Mojo runtime libraries"
    assert msg =~ "active toolchain sha8=nort"
  end

  @tag :gpu
  test "GPU kernel and context destructors retire cleanly without stalling normal schedulers" do
    # 1. Compile and execute a Mojo GPU kernel, drop it via clear_cache + GC, then verify retirement + drain counts
    t = Nx.tensor([1.0, 2.0, 3.0, 4.0], type: :f32, backend: {Backend, device: :gpu})

    add_mojo_gpu =
      DarkFlameMaster.compile(&Nx.add(&1, 5.0), [t], device: :gpu, metal4_native: false)

    out1 = add_mojo_gpu.(t)

    assert_all_close(
      Nx.backend_copy(out1, Nx.BinaryBackend),
      Nx.tensor([6.0, 7.0, 8.0, 9.0], type: :f32),
      atol: 1.0e-5
    )

    {:ok, info_before} = DarkFlameMaster.GPU.memory_info()
    destroyed_before = info_before.destroyed_kernels
    DarkFlameMaster.Coordinator.clear_cache()

    for pid <- [self(), Process.whereis(DarkFlameMaster.Coordinator)] do
      if is_pid(pid), do: :erlang.garbage_collect(pid)
    end

    assert :ok == DarkFlameMaster.GPU.sync()
    {:ok, info} = DarkFlameMaster.GPU.memory_info()
    assert info.retired_kernels == 0
    assert info.pending_retire_kernels == 0
    assert info.destroyed_kernels > destroyed_before

    out2 = Nx.multiply(t, 3.0)

    assert_all_close(
      Nx.backend_copy(out2, Nx.BinaryBackend),
      Nx.tensor([3.0, 6.0, 9.0, 12.0], type: :f32),
      atol: 1.0e-5
    )

    # 2. Isolated GPU child process:
    #    - creates live GPU ctx, buffer, and kernel
    #    - performs cross-image hot upgrade + :code.purge while concurrently executing GPU kernels
    #    - garbage-collects isolated GPU ctx right before VM exit (exercises detached teardown + atexit drain)
    mix_bin = System.find_executable("mix")
    assert is_binary(mix_bin)

    tmp_dir = fresh_dir("dfm_gpu_upgrade_dtor")

    orig_nif_so = Application.app_dir(:dark_flame_master, "priv/dfm_nif.so")
    v2_base = Path.join(tmp_dir, "dfm_nif_gpu_v2")
    File.cp!(orig_nif_so, v2_base <> ".so")

    script = """
    alias DarkFlameMaster.{Backend, GPU, NIF, Toolchain}
    t = Nx.tensor([1.0, 2.0, 3.0, 4.0], type: :f32, backend: {Backend, device: :gpu})
    out0 = Nx.add(t, 2.0)
    [3.0, 4.0, 5.0, 6.0] = out0 |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_flat_list()

    # Concurrent GPU kernel loop active BEFORE upgrade, DURING upgrade, and AFTER :code.soft_purge
    parent = self()
    state = :atomics.new(2, [])

    worker =
      Task.async(fn ->
        loop = fn loop_fn, iter ->
          r = Nx.add(t, rem(iter, 7) * 1.0 + 1.0)
          [first | _] = r |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_flat_list()
          true = abs(first - (2.0 + rem(iter, 7))) < 1.0e-4
          :atomics.put(state, 2, iter)
          if iter == 1, do: send(parent, :worker_running)

          if :atomics.get(state, 1) == 0 or iter < 5 do
            loop_fn.(loop_fn, iter + 1)
          else
            iter
          end
        end

        loop.(loop, 1)
      end)

    receive do
      :worker_running -> :ok
    after
      30_000 -> raise "GPU worker did not start"
    end

    nif_src = File.read!("lib/dark_flame_master/nif.ex")
    v2_src =
      String.replace(
        nif_src,
        ~s|:filename.join(:code.priv_dir(:dark_flame_master), ~c"dfm_nif")|,
        "~c" <> #{inspect(inspect(v2_base))}
      )

    true = v2_src != nif_src
    true = String.contains?(v2_src, #{inspect(v2_base)})

    Code.compiler_options(ignore_module_conflict: true)
    [{NIF, _}] = Code.compile_string(v2_src)
    true = :erlang.check_old_code(NIF)

    purge_loop = fn purge_fn, attempts ->
      cond do
        :code.soft_purge(NIF) -> :ok
        attempts > 0 ->
          :erlang.yield()
          purge_fn.(purge_fn, attempts - 1)
        true ->
          raise "soft_purge did not succeed under active GPU worker"
      end
    end

    :ok = purge_loop.(purge_loop, 2000)
    false = :erlang.check_old_code(NIF)

    # Confirm the worker executes at least 2 more iterations through v2 AFTER soft_purge
    after_purge_iters = :atomics.get(state, 2)
    wait_v2 = fn wait_fn, spins ->
      cond do
        :atomics.get(state, 2) >= after_purge_iters + 2 -> :ok
        spins > 0 ->
          :erlang.yield()
          wait_fn.(wait_fn, spins - 1)
        true ->
          raise "GPU worker did not advance after soft_purge"
      end
    end

    :ok = wait_v2.(wait_v2, 200_000)
    :atomics.put(state, 1, 1)
    iters = Task.await(worker, 60_000)
    true = iters >= after_purge_iters + 2

    # Live GPU resources continue working after purge
    out_after = Nx.multiply(t, 4.0)
    [4.0, 8.0, 12.0, 16.0] = out_after |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_flat_list()

    # Verify GPU runtime handle + buffer creation & readback continue working after hot upgrade
    {:ok, rt_build} = GPU.precompile_runtime([])
    :ok = Toolchain.prepare_load(rt_build.runtime_dir)

    Task.async(fn ->
      {:ok, rt_handle} = NIF.runtime_open(rt_build.path)
      {:ok, ctx, _status} = NIF.gpu_init_runtime(rt_handle, 0, :auto)
      payload = <<1.0::float-native-32, 2.0::float-native-32>>
      {:ok, buf} = NIF.gpu_from_binary(ctx, payload)
      {:ok, ^payload} = NIF.gpu_to_binary(buf, :all)
      :ok
    end)
    |> Task.await(30_000)

    :erlang.garbage_collect()
    IO.puts("GPU_UPGRADE_AND_CTX_DTOR_OK")
    """

    {out, status} =
      System.cmd(mix_bin, ["run", "--no-compile", "-e", script],
        cd: File.cwd!(),
        env: [{"MIX_ENV", Atom.to_string(Mix.env())}],
        stderr_to_stdout: true
      )

    assert status == 0, "GPU upgrade & ctx dtor test failed (status #{status}):\n#{out}"
    assert out =~ "GPU_UPGRADE_AND_CTX_DTOR_OK"
  end

  test "format_dlopen_error emits actionable noexec hint" do
    msg =
      Toolchain.format_dlopen_error(
        "/tmp/dfm/libdfm_abc.so",
        "failed to map segment from shared object: Operation not permitted"
      )

    assert msg =~ "noexec"
    assert msg =~ "DFM_CACHE_DIR"
  end

  test "slice_3d reuses a single compiled kernel across arbitrary slice lengths and batch sizes" do
    base_ref = Nx.iota({2, 20, 3}, type: :f32, backend: Nx.BinaryBackend)
    base = Nx.backend_copy(base_ref, {Backend, device: :cpu})

    # Warm up once with len = 1
    _ = Nx.slice_along_axis(base, 0, 1, axis: 1)

    ets_before = :ets.info(@cache_table, :size)

    disk_before =
      Path.wildcard(Path.join([Toolchain.cache_root(), "**", "libdfm_*.{dylib,so}"])) |> length()

    for {start, len} <- [{0, 2}, {3, 5}, {7, 7}, {1, 11}, {4, 13}] do
      got = Nx.slice_along_axis(base, start, len, axis: 1)
      ref = Nx.slice_along_axis(base_ref, start, len, axis: 1)
      assert_equal(Nx.backend_copy(got, Nx.BinaryBackend), ref)
    end

    assert :ets.info(@cache_table, :size) == ets_before

    disk_after =
      Path.wildcard(Path.join([Toolchain.cache_root(), "**", "libdfm_*.{dylib,so}"])) |> length()

    assert disk_after == disk_before
  end

  @tag :gpu
  test "GPU slice_3d and to_batched reuse one single kernel across arbitrary lengths and batch sizes" do
    base_ref = Nx.iota({12, 17, 3}, type: :f32, backend: Nx.BinaryBackend)
    base = Nx.backend_copy(base_ref, {Backend, device: :gpu})

    _ = Nx.slice_along_axis(base, 0, 1, axis: 1)

    ets_before = :ets.info(@cache_table, :size)

    disk_before =
      Path.wildcard(Path.join([Toolchain.cache_root(), "**", "libdfm_*.{dylib,so}"])) |> length()

    for {start, len} <- [{0, 2}, {2, 5}, {5, 9}, {1, 13}] do
      got = Nx.slice_along_axis(base, start, len, axis: 1)
      ref = Nx.slice_along_axis(base_ref, start, len, axis: 1)
      assert_all_close(Nx.backend_copy(got, Nx.BinaryBackend), ref, atol: 1.0e-5)
    end

    for bs <- [2, 3, 4, 6] do
      got_batches = base |> Nx.to_batched(bs) |> Enum.to_list()
      ref_batches = base_ref |> Nx.to_batched(bs) |> Enum.to_list()
      assert length(got_batches) == div(12, bs)

      Enum.zip(got_batches, ref_batches)
      |> Enum.each(fn {g, r} ->
        assert_all_close(Nx.backend_copy(g, Nx.BinaryBackend), r, atol: 1.0e-5)
      end)
    end

    assert :ets.info(@cache_table, :size) == ets_before

    disk_after =
      Path.wildcard(Path.join([Toolchain.cache_root(), "**", "libdfm_*.{dylib,so}"])) |> length()

    assert disk_after == disk_before
  end

  test "ETS cache stores pure data plans with zero anonymous closures and deterministic Mojo source" do
    # Populate both Backend eager plans and Dynamic.jit plans
    t =
      Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], type: :f32, backend: {Backend, device: :cpu})

    _ = Nx.add(t, 1.0)
    _ = Nx.sum(t, axes: [1])
    jit_fn = DarkFlameMaster.jit(fn x -> Nx.multiply(x, 2.0) end, device: :cpu)
    _ = jit_fn.(t)

    # Closures capturing tensors must execute cleanly without pinning tensors or closures in ETS
    captured = Nx.tensor([[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]], type: :f32)
    cap_jit = DarkFlameMaster.jit(fn x -> Nx.add(x, captured) end, device: :cpu)
    cap_out = cap_jit.(t)

    assert_all_close(
      Nx.backend_copy(cap_out, Nx.BinaryBackend),
      Nx.add(Nx.backend_copy(t, Nx.BinaryBackend), captured),
      atol: 1.0e-5
    )

    for {key, val} <- :ets.tab2list(@cache_table) do
      if is_tuple(key) and elem(key, 0) in [:dfm_eager_plan, :dfm_jit] do
        refute contains_function?(key),
               "ETS key #{inspect(key)} contains an anonymous closure (unsafe for hot code reload / GC)"

        refute contains_function?(val),
               "ETS value for #{inspect(key)} contains an anonymous closure (unsafe for hot code reload)"
      end
    end

    # Property check: identical canonical eager spec always generates byte-identical Mojo source
    specs = [
      {:unary, :sin, {:f, 32}, {:f, 32}},
      {:binary, :add, :bcast3d_rhs, {:f, 32}, {:f, 32}, {:f, 32}},
      {:clip, {:f, 32}, {:f, 32}, {:f, 32}, {:f, 32}},
      {:select, {:vec, :vec, :scalar}, {:u, 8}, {:f, 32}, {:f, 32}, {:f, 32}},
      {:slice_3d, {:f, 32}},
      {:concat_3d, {:f, 32}},
      {:reverse_3d, {:f, 32}},
      {:transpose, [2, 0, 1], {:f, 32}},
      {:reduce_1d, :sum, {:f, 32}, {:f, 32}},
      {:reduce_3d, :sum, {:f, 32}, {:f, 32}},
      {:arg_reduce_3d, :argmax, {:f, 32}, {:s, 64}, :low},
      {:sort_3d, :sort, {:f, 32}, {:f, 32}, :desc, false},
      {:dot, :dot_2d_nn, {:f, 32}},
      {:fft, :fft, {:f, 32}, {:c, 64}, 1.0e-10},
      {:eigh, {:f, 32}, {:f, 32}, {:f, 32}, 100, 1.0e-6}
    ]

    for spec <- specs do
      s1 = Backend.eager_spec_to_mojo(spec, :cpu)
      s2 = Backend.eager_spec_to_mojo(spec, :cpu)
      assert s1 == s2
      assert byte_size(s1) > 100
    end
  end

  test "distributed wire serialization works for CPU tensors and fails safely for remote GPU refs" do
    cpu_t = Nx.tensor([1.0, 2.0, 3.0], type: :f32, backend: {Backend, device: :cpu})
    wire_cpu = cpu_t |> :erlang.term_to_binary() |> :erlang.binary_to_term()
    assert Nx.to_flat_list(Nx.add(wire_cpu, 10.0)) == [11.0, 12.0, 13.0]

    # Simulate a GPU tensor ref deserialized on a remote node (plain Erlang ref, not a NIF resource)
    fake_remote_gpu = %Nx.Tensor{
      type: {:f, 32},
      shape: {3},
      names: [nil],
      data: %Backend{ref: make_ref(), device: :gpu, device_id: 0}
    }

    assert_raise ArgumentError, fn ->
      NIF.gpu_to_binary(fake_remote_gpu.data.ref, :all)
    end
  end

  test "mix dfm.cache.prune supports --dry-run, --tmp-only, --older-than-days (scoping --private-cache-dir strictly to node_private), and --all" do
    dir = fresh_dir("dfm_prune_test")
    ext_priv = fresh_dir("dfm_prune_ext_priv")
    tmp_entry = Path.join([dir, "v2", "env", ".tmp", "orphan"])
    art = Path.join([dir, "v2", "env", "libdfm_deadbeef.so"])
    old_priv = Path.join([dir, "node_private", "stale_node"])
    fresh_priv = Path.join([dir, "node_private", "active_node"])
    ext_old_priv = Path.join([ext_priv, "node_private", "stale_ext_node"])
    ext_fresh_priv = Path.join([ext_priv, "node_private", "fresh_ext_node"])
    ext_sibling_file = Path.join(ext_priv, "unrelated_app.txt")
    ext_sibling_tmp = Path.join([ext_priv, "other_app", ".tmp", "keep_me"])

    File.mkdir_p!(tmp_entry)
    File.mkdir_p!(old_priv)
    File.mkdir_p!(fresh_priv)
    File.mkdir_p!(ext_old_priv)
    File.mkdir_p!(ext_fresh_priv)
    File.mkdir_p!(ext_sibling_tmp)
    File.write!(Path.join(tmp_entry, "kernel.mojo"), "")
    File.write!(art, "stub")
    File.write!(Path.join(old_priv, "libMSupportGlobals.so"), "old")
    File.write!(Path.join(fresh_priv, "libMSupportGlobals.so"), "new")
    File.write!(Path.join(ext_old_priv, "libMSupportGlobals.so"), "old_ext")
    File.write!(Path.join(ext_fresh_priv, "libMSupportGlobals.so"), "fresh_ext")
    File.write!(ext_sibling_file, "do-not-delete")
    File.write!(Path.join(ext_sibling_tmp, "keep.txt"), "do-not-delete")
    File.touch!(old_priv, {{2020, 1, 1}, {0, 0, 0}})
    File.touch!(ext_old_priv, {{2020, 1, 1}, {0, 0, 0}})
    File.touch!(ext_sibling_file, {{2020, 1, 1}, {0, 0, 0}})
    File.touch!(ext_sibling_tmp, {{2020, 1, 1}, {0, 0, 0}})

    Mix.Tasks.Dfm.Cache.Prune.run([
      "--cache-dir",
      dir,
      "--private-cache-dir",
      ext_priv,
      "--tmp-only",
      "--dry-run"
    ])

    assert File.dir?(tmp_entry)
    assert File.dir?(ext_sibling_tmp)

    Mix.Tasks.Dfm.Cache.Prune.run([
      "--cache-dir",
      dir,
      "--private-cache-dir",
      ext_priv,
      "--tmp-only"
    ])

    refute File.dir?(tmp_entry)
    assert File.regular?(art)
    # Unrelated sibling .tmp outside ext_priv/node_private must NEVER be touched
    assert File.dir?(ext_sibling_tmp)

    Mix.Tasks.Dfm.Cache.Prune.run([
      "--cache-dir",
      dir,
      "--private-cache-dir",
      ext_priv,
      "--older-than-days",
      "7"
    ])

    refute File.dir?(old_priv)
    assert File.dir?(fresh_priv)
    refute File.dir?(ext_old_priv)
    assert File.dir?(ext_fresh_priv)
    assert File.regular?(ext_sibling_file)
    assert File.dir?(ext_sibling_tmp)

    Mix.Tasks.Dfm.Cache.Prune.run([
      "--cache-dir",
      dir,
      "--private-cache-dir",
      ext_priv,
      "--all"
    ])

    assert File.ls!(dir) == []
    assert File.ls!(Path.join(ext_priv, "node_private")) == []
    # Even under --all, sibling files/dirs outside ext_priv/node_private MUST remain intact
    assert File.regular?(ext_sibling_file)
    assert File.dir?(ext_sibling_tmp)
  end

  test "inspect_shared_lib_binary distinguishes missing, valid, corrupt, and broken symlinks" do
    dir = fresh_dir("dfm_inspect_bin")

    missing = Path.join(dir, "absent.so")
    assert Toolchain.inspect_shared_lib_binary(missing) == :missing
    refute Toolchain.valid_shared_lib_binary?(missing)

    elf_path = Path.join(dir, "ok.so")
    File.write!(elf_path, <<0x7F, ?E, ?L, ?F, 2, 1, 1, 0>>)
    assert Toolchain.inspect_shared_lib_binary(elf_path) == :valid
    assert Toolchain.valid_shared_lib_binary?(elf_path)

    macho_path = Path.join(dir, "ok.dylib")
    File.write!(macho_path, <<0xCF, 0xFA, 0xED, 0xFE, 0, 0, 0, 0>>)
    assert Toolchain.inspect_shared_lib_binary(macho_path) == :valid

    empty_path = Path.join(dir, "empty.so")
    File.write!(empty_path, <<>>)
    assert Toolchain.inspect_shared_lib_binary(empty_path) == :invalid

    bad_path = Path.join(dir, "corrupt.so")
    File.write!(bad_path, "not-an-elf")
    assert Toolchain.inspect_shared_lib_binary(bad_path) == :invalid

    subdir = Path.join(dir, "subdir.so")
    File.mkdir_p!(subdir)
    assert Toolchain.inspect_shared_lib_binary(subdir) == :invalid

    broken_link = Path.join(dir, "broken.so")
    :ok = File.ln_s(Path.join(dir, "does_not_exist.so"), broken_link)
    assert Toolchain.inspect_shared_lib_binary(broken_link) == :invalid
  end
end
