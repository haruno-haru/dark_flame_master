defmodule DarkFlameMaster.AotAndPortableTest do
  use ExUnit.Case, async: true

  alias DarkFlameMaster.{AOT, Toolchain}

  defmodule AotSampleModel do
    import Nx.Defn
    use DarkFlameMaster

    @raw_add_two ~MOJO"""
    from std.ffi import c_int

    @export("aot_add_two")
    def aot_add_two(
        inputs: Pointer[UInt64, MutAnyOrigin],
        outputs: Pointer[UInt64, MutAnyOrigin],
    ) abi("C") -> c_int:
        var x = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(inputs[unsafe_offset=0]))
        var dst = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(outputs[unsafe_offset=0]))
        for i in range(4):
            dst[unsafe_offset=i] = x[unsafe_offset=i] + Float32(2.0)
        return 0
    """c

    @raw_rt_add_two ~MOJO"""
    from std.ffi import c_int

    @export("aot_rt_add_two")
    def aot_rt_add_two(
        inputs: Pointer[UInt64, MutAnyOrigin],
        outputs: Pointer[UInt64, MutAnyOrigin],
    ) abi("C") -> c_int:
        var x = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(inputs[unsafe_offset=0]))
        var dst = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(outputs[unsafe_offset=0]))
        var buf = List[Float32](length=4, fill=Float32(0.0))
        for i in range(4):
            buf[i] = x[unsafe_offset=i] + Float32(2.0)
            dst[unsafe_offset=i] = buf[i]
        return 0
    """c

    @dfm_aot {:dyn_bias_relu, [DarkFlameMaster.dyn({:seq, 8}, :f32), Nx.template({8}, :f32)],
              device: :gpu}
    @dfm_aot {:cpu_silu, [Nx.template({16}, :f32)], device: :cpu}
    @dfm_aot {:mojo, @raw_add_two, symbol: "aot_add_two"}

    def raw_add_two_source, do: @raw_add_two
    def raw_rt_add_two_source, do: @raw_rt_add_two

    defn dyn_bias_relu(x, bias) do
      n = Nx.size(x)
      cols = Nx.axis_size(x, -1)

      mojo_kernel([x, bias],
        name: "aot_dyn_bias_relu",
        output: Nx.template(Nx.shape(x), :f32),
        grid_dim: {:ceil_div, n, 256},
        block_dim: 256,
        dynamic_args: [n, cols],
        gpu: ~MOJO"""
        def aot_dyn_bias_relu_gpu(
            inp: Pointer[Float32, MutAnyOrigin],
            b: Pointer[Float32, MutAnyOrigin],
            dst: Pointer[Float32, MutAnyOrigin],
            n: Int64,
            cols: Int64,
        ):
            var i = Int(block_idx.x * block_dim.x + thread_idx.x)
            if i < Int(n):
                dst[unsafe_offset=i] = max(inp[unsafe_offset=i] + b[unsafe_offset=i % Int(cols)], Float32(0.0))
        """g,
        fallback: fn a, b_in -> Nx.max(Nx.add(a, b_in), 0.0) end
      )
    end

    defn cpu_silu(x) do
      x * Nx.sigmoid(x)
    end

    defn cpu_temp_buf_norm(x) do
      t = Nx.transpose(x)
      s = Nx.sum(t, axes: [-1], keep_axes: true)
      Nx.add(t, s)
    end

    defn cpu_linalg_dot(a, b) do
      Nx.dot(a, b)
    end
  end

  defp fresh_temp_dir(prefix) do
    dir = Path.join(System.tmp_dir!(), "#{prefix}_#{:erlang.unique_integer([:positive])}")
    File.mkdir_p!(dir)
    on_exit(fn -> File.rm_rf(dir) end)
    dir
  end

  test "pure CPU shared libraries link zero Modular runtime dependencies and skip runtime staging" do
    dir = fresh_temp_dir("dfm_standalone_cpu_test")

    {:ok, build} =
      Toolchain.compile_shared_lib(AotSampleModel.raw_add_two_source(),
        device: :cpu,
        cache_dir: dir
      )

    assert File.regular?(build.path)
    assert build.standalone == true
    assert Toolchain.standalone_shared_lib?(build.path)

    rt_dir = Path.dirname(build.path)

    for stem <- Toolchain.runtime_lib_stems() do
      refute Enum.any?([".dylib", ".so"], &File.regular?(Path.join(rt_dir, stem <> &1))),
             "standalone CPU build unexpectedly staged runtime lib #{stem}"
    end

    case :os.type() do
      {:unix, :darwin} ->
        {otool_out, 0} = System.cmd("otool", ["-L", build.path], stderr_to_stdout: true)
        dep_lines = otool_out |> String.split("\n", trim: true) |> Enum.drop(2)
        assert Enum.all?(dep_lines, &String.contains?(&1, "/usr/lib/libSystem."))
        refute otool_out =~ "KGEN"
        refute otool_out =~ "AsyncRT"

        {id_out, 0} = System.cmd("otool", ["-D", build.path], stderr_to_stdout: true)
        assert id_out =~ "@loader_path/#{Path.basename(build.path)}"

        {_sign_out, sign_status} =
          System.cmd("codesign", ["--verify", build.path], stderr_to_stdout: true)

        assert sign_status == 0

      {:unix, :linux} ->
        if readelf = System.find_executable("readelf") do
          {dyn_out, 0} = System.cmd(readelf, ["-d", build.path], stderr_to_stdout: true)
          refute dyn_out =~ "KGEN"
          refute dyn_out =~ "AsyncRT"
          refute dyn_out =~ "MSupport"
          refute dyn_out =~ "MDriver"
        end

      _ ->
        :ok
    end
  end

  test "runtime-linked shared libraries fall back to relative rpath and staged Modular runtime libs" do
    dir = fresh_temp_dir("dfm_portable_test")

    {:ok, build} =
      Toolchain.compile_shared_lib(AotSampleModel.raw_rt_add_two_source(),
        device: :cpu,
        cache_dir: dir
      )

    assert File.regular?(build.path)
    assert build.standalone == false
    refute Toolchain.standalone_shared_lib?(build.path)

    case :os.type() do
      {:unix, :darwin} ->
        {rpath_out, 0} = System.cmd("otool", ["-l", build.path], stderr_to_stdout: true)
        assert rpath_out =~ "@loader_path"

        {_sign_out, sign_status} =
          System.cmd("codesign", ["--verify", build.path], stderr_to_stdout: true)

        assert sign_status == 0

        rt_dir = Path.dirname(build.path)

        for stem <- [
              "libKGENCompilerRTShared",
              "libAsyncRTMojoBindings",
              "libAsyncRTRuntimeGlobals",
              "libMSupportGlobals"
            ] do
          assert Enum.any?([".dylib", ".so"], &File.regular?(Path.join(rt_dir, stem <> &1))),
                 "missing staged runtime lib #{stem}"
        end

      {:unix, :linux} ->
        if readelf = System.find_executable("readelf") do
          {out, 0} = System.cmd(readelf, ["-d", build.path], stderr_to_stdout: true)
          assert out =~ "$ORIGIN"
        end

      _ ->
        :ok
    end
  end

  test "AOT.precompile pure CPU bundle stages zero Modular runtime libs and runs offline in a fresh BEAM without locking Modular runtime" do
    out_dir = fresh_temp_dir("dfm_aot_zero_rt_cpu")

    specs = [
      {AotSampleModel, :cpu_silu, [Nx.template({16}, :f32)], [device: :cpu]},
      {AotSampleModel, :cpu_temp_buf_norm, [Nx.template({8, 16}, :f32)], [device: :cpu]},
      {:mojo, AotSampleModel.raw_add_two_source(), [symbol: "aot_add_two"]}
    ]

    {:ok, summary} = AOT.precompile(specs, output_dir: out_dir)
    assert summary.compiled == 3
    assert summary.cached == 0

    manifest = Toolchain.read_manifest(out_dir)
    assert manifest.runtime_required == false
    refute Map.has_key?(manifest, :runtime_sha256)
    refute Map.has_key?(manifest, :runtime_sha8)
    assert Enum.all?(Map.values(manifest.target_meta), &(&1.standalone == true))

    # Zero Modular runtime libraries staged in output_dir
    staged_rt =
      for stem <- Toolchain.runtime_lib_stems(),
          ext <- [".dylib", ".so"],
          path = Path.join(out_dir, stem <> ext),
          File.regular?(path),
          do: path

    assert staged_rt == []

    # Fresh BEAM process with zero Modular runtime locked must execute all 3 kernels offline
    mix_bin = System.find_executable("mix")
    assert is_binary(mix_bin)

    script = """
    defmodule ZeroRtFreshModel do
      import Nx.Defn

      defn cpu_silu(x) do
        x * Nx.sigmoid(x)
      end

      defn cpu_temp_buf_norm(x) do
        t = Nx.transpose(x)
        s = Nx.sum(t, axes: [-1], keep_axes: true)
        Nx.add(t, s)
      end
    end

    opts = [mojo_path: :disabled, precompiled_dir: #{inspect(out_dir)}]
    x16 = Nx.linspace(-2.0, 2.0, n: 16, type: :f32)
    y16 = Nx.Defn.jit_apply(&ZeroRtFreshModel.cpu_silu/1, [x16], [compiler: DarkFlameMaster, device: :cpu] ++ opts)
    exp16 = Nx.Defn.jit_apply(&ZeroRtFreshModel.cpu_silu/1, [x16])
    1 = Nx.all_close(y16, exp16, atol: 1.0e-5) |> Nx.to_number()

    x8x16 = Nx.iota({8, 16}, type: :f32)
    y_norm = Nx.Defn.jit_apply(&ZeroRtFreshModel.cpu_temp_buf_norm/1, [x8x16], [compiler: DarkFlameMaster, device: :cpu] ++ opts)
    exp_norm = Nx.Defn.jit_apply(&ZeroRtFreshModel.cpu_temp_buf_norm/1, [x8x16])
    1 = Nx.all_close(y_norm, exp_norm, atol: 1.0e-4) |> Nx.to_number()

    {:ok, raw_build} =
      DarkFlameMaster.Toolchain.compile_shared_lib(#{inspect(AotSampleModel.raw_add_two_source())},
        device: :cpu,
        precompiled_dir: #{inspect(out_dir)},
        mojo_path: :disabled
      )

    {:ok, kernel} = DarkFlameMaster.NIF.load_kernel(raw_build.path, "aot_add_two", :raw)
    inp = <<1.0::float-native-32, 2.0::float-native-32, 3.0::float-native-32, 4.0::float-native-32>>
    {:ok, [out]} = DarkFlameMaster.NIF.cpu_invoke(nil, kernel, [inp], [16], {}, 0, 1)
    <<3.0::float-native-32, 4.0::float-native-32, 5.0::float-native-32, 6.0::float-native-32>> = out

    IO.puts("ZERO_RUNTIME_OFFLINE_OK")
    """

    {out, status} =
      System.cmd(mix_bin, ["run", "--no-compile", "-e", script],
        cd: File.cwd!(),
        env: [{"MIX_ENV", Atom.to_string(Mix.env())}],
        stderr_to_stdout: true
      )

    assert status == 0, "fresh BEAM zero-runtime offline test failed (status #{status}):\n#{out}"
    assert out =~ "ZERO_RUNTIME_OFFLINE_OK"

    # Tampering check: replacing a standalone binary in the bundle with a runtime-linked binary must fail closed
    rt_dir = fresh_temp_dir("dfm_aot_rt_tamper_src")

    {:ok, rt_build} =
      Toolchain.compile_shared_lib(AotSampleModel.raw_rt_add_two_source(),
        device: :cpu,
        cache_dir: rt_dir
      )

    tampered_dir = fresh_temp_dir("dfm_aot_tampered_standalone")
    File.cp_r!(out_dir, tampered_dir)
    raw_key = Toolchain.source_key(:cpu, AotSampleModel.raw_add_two_source().code)
    target_lib = Path.join(tampered_dir, manifest.entries[raw_key])
    File.chmod!(target_lib, 0o644)
    File.cp!(rt_build.path, target_lib)
    File.chmod!(target_lib, 0o555)

    assert {:error, tamper_msg} =
             Toolchain.compile_shared_lib(AotSampleModel.raw_add_two_source(),
               device: :cpu,
               precompiled_dir: tampered_dir,
               mojo_path: :disabled
             )

    assert tamper_msg =~ "unexpected non-system dynamic library dependencies"
  end

  test "AOT.precompile falls back to Modular runtime staging for CPU linalg.matmul kernels" do
    out_dir = fresh_temp_dir("dfm_aot_cpu_linalg_fallback")

    specs = [
      {AotSampleModel, :cpu_silu, [Nx.template({16}, :f32)], [device: :cpu]},
      {AotSampleModel, :cpu_linalg_dot, [Nx.template({8, 16}, :f32), Nx.template({16, 8}, :f32)],
       [device: :cpu]}
    ]

    {:ok, summary} = AOT.precompile(specs, output_dir: out_dir)
    # 2 kernels + CPU DeviceContext runtime library
    assert length(summary.artifacts) == 3

    manifest = Toolchain.read_manifest(out_dir)
    assert manifest.runtime_required == true
    assert is_binary(manifest.runtime_sha256) and byte_size(manifest.runtime_sha256) == 64
    assert Toolchain.runtime_libs_present?(out_dir)

    offline_opts = [mojo_path: :disabled, precompiled_dir: out_dir]
    a = Nx.iota({8, 16}, type: :f32)
    b = Nx.iota({16, 8}, type: :f32)

    got =
      Nx.Defn.jit_apply(
        &AotSampleModel.cpu_linalg_dot/2,
        [a, b],
        [compiler: DarkFlameMaster, device: :cpu] ++ offline_opts
      )

    expected = Nx.Defn.jit_apply(&AotSampleModel.cpu_linalg_dot/2, [a, b])
    assert Nx.all_close(got, expected, atol: 1.0e-3) |> Nx.to_number() == 1
  end

  test "AOT.precompile builds portable CPU and raw ~MOJO artifacts and executes without mojo installed" do
    out_dir = fresh_temp_dir("dfm_aot_cpu_prebuilt")

    specs = [
      {AotSampleModel, :cpu_silu, [Nx.template({16}, :f32)], [device: :cpu]},
      {:mojo, AotSampleModel.raw_add_two_source(), [symbol: "aot_add_two"]}
    ]

    {:ok, summary} = AOT.precompile(specs, output_dir: out_dir)
    assert summary.output_dir == out_dir
    assert length(summary.artifacts) == 2
    assert summary.compiled == 2
    assert summary.cached == 0

    manifest = Toolchain.read_manifest(out_dir)
    assert is_map(manifest)
    assert map_size(manifest.entries) == 2
    assert Path.wildcard(Path.join(out_dir, "*.mojo")) == []

    {:ok, warm_summary} = AOT.precompile(specs, output_dir: out_dir)
    assert warm_summary.compiled == 0
    assert warm_summary.cached == 2

    empty_cache = fresh_temp_dir("dfm_empty_cpu_cache")
    offline_opts = [mojo_path: :disabled, precompiled_dir: out_dir, cache_dir: empty_cache]

    assert {:error, _} = Toolchain.find_mojo(offline_opts)

    {:ok, raw_k} =
      DarkFlameMaster.compile_mojo(
        AotSampleModel.raw_add_two_source(),
        Keyword.put(offline_opts, :symbol, "aot_add_two")
      )

    x4 = Nx.tensor([1.0, 2.0, -3.0, 4.5], type: :f32)
    {:ok, [raw_out]} = DarkFlameMaster.run_mojo(raw_k, [x4], [{{4}, :f32}])
    assert Nx.all_close(raw_out, Nx.add(x4, 2.0), atol: 1.0e-5) |> Nx.to_number() == 1

    x16 = Nx.linspace(-2.0, 2.0, n: 16, type: :f32)

    cpu_out =
      Nx.Defn.jit_apply(
        &AotSampleModel.cpu_silu/1,
        [x16],
        [compiler: DarkFlameMaster, device: :cpu] ++ offline_opts
      )

    expected_cpu = Nx.Defn.jit_apply(&AotSampleModel.cpu_silu/1, [x16])
    assert Nx.all_close(cpu_out, expected_cpu, atol: 1.0e-5) |> Nx.to_number() == 1
  end

  @tag :gpu
  test "AOT.precompile builds portable priv artifacts including GPU kernels and executes without mojo installed" do
    out_dir = fresh_temp_dir("dfm_aot_prebuilt")
    specs = AotSampleModel.__dfm_aot__()
    assert length(specs) == 3

    {:ok, summary} = AOT.precompile(specs, output_dir: out_dir)
    assert summary.output_dir == out_dir
    # 3 declared kernels + GPU runtime library
    assert length(summary.artifacts) == 4
    assert summary.compiled == 4
    assert summary.cached == 0

    # Manifest exists, runtime libs are staged, and no generated .mojo files clutter output_dir.
    manifest = Toolchain.read_manifest(out_dir)
    assert is_map(manifest)
    assert map_size(manifest.entries) == 4
    assert Path.wildcard(Path.join(out_dir, "*.mojo")) == []

    # Repeat precompile hits cache completely.
    {:ok, warm_summary} = AOT.precompile(specs, output_dir: out_dir)
    assert warm_summary.compiled == 0
    assert warm_summary.cached == 4

    # Simulate a Mojo-less production environment via explicit options (zero global env mutation).
    empty_cache = fresh_temp_dir("dfm_empty_cache")
    offline_opts = [mojo_path: :disabled, precompiled_dir: out_dir, cache_dir: empty_cache]

    assert {:error, _} = Toolchain.find_mojo(offline_opts)

    # 1. Raw standalone ~MOJO kernel without mojo installed
    {:ok, raw_k} =
      DarkFlameMaster.compile_mojo(
        AotSampleModel.raw_add_two_source(),
        Keyword.put(offline_opts, :symbol, "aot_add_two")
      )

    x4 = Nx.tensor([1.0, 2.0, -3.0, 4.5], type: :f32)
    {:ok, [raw_out]} = DarkFlameMaster.run_mojo(raw_k, [x4], [{{4}, :f32}])
    assert Nx.all_close(raw_out, Nx.add(x4, 2.0), atol: 1.0e-5) |> Nx.to_number() == 1

    # 2. Static CPU Nx.defn without mojo installed
    x16 = Nx.linspace(-2.0, 2.0, n: 16, type: :f32)

    cpu_out =
      Nx.Defn.jit_apply(
        &AotSampleModel.cpu_silu/1,
        [x16],
        [compiler: DarkFlameMaster, device: :cpu] ++ offline_opts
      )

    expected_cpu = Nx.Defn.jit_apply(&AotSampleModel.cpu_silu/1, [x16])
    assert Nx.all_close(cpu_out, expected_cpu, atol: 1.0e-5) |> Nx.to_number() == 1

    # 3. Dynamic GPU Nx.defn with inline ~MOJO kernel across multiple unseen seq lengths
    compiled_gpu =
      DarkFlameMaster.compile(
        &AotSampleModel.dyn_bias_relu/2,
        [DarkFlameMaster.dyn({:seq, 8}, :f32), Nx.template({8}, :f32)],
        [device: :gpu] ++ offline_opts
      )

    bias = Nx.tensor([-1.0, 0.5, -0.25, 2.0, 0.0, -3.0, 1.5, 0.25], type: :f32)

    for seq <- [3, 11] do
      x_seq = Nx.linspace(-2.0, 2.0, n: seq * 8, type: :f32) |> Nx.reshape({seq, 8})
      got = compiled_gpu.(x_seq, bias)
      expected = Nx.Defn.jit_apply(&AotSampleModel.dyn_bias_relu/2, [x_seq, bias])
      assert Nx.all_close(got, expected, atol: 1.0e-5) |> Nx.to_number() == 1
    end
  end

  test "standalone manifest validation rejects post-cache manifest tampering and stray runtime libraries" do
    out_dir = fresh_temp_dir("dfm_aot_standalone_tamper_cache")

    specs = [
      {:mojo, AotSampleModel.raw_add_two_source(), [symbol: "aot_add_two"]}
    ]

    {:ok, _summary} = AOT.precompile(specs, output_dir: out_dir)

    # 1. Warm the manifest validation ETS cache with a valid offline standalone lookup for K1
    assert {:ok, build1} =
             Toolchain.compile_shared_lib(AotSampleModel.raw_add_two_source(),
               device: :cpu,
               precompiled_dir: out_dir,
               mojo_path: :disabled
             )

    assert build1.standalone == true

    # 2. Drop a stray Modular runtime library into the standalone directory without clearing ETS
    stray_rt = Path.join(out_dir, "libMSupportGlobals#{Toolchain.shared_lib_ext()}")
    File.write!(stray_rt, "stray-runtime-payload")

    assert {:error, stray_msg} =
             Toolchain.compile_shared_lib(AotSampleModel.raw_add_two_source(),
               device: :cpu,
               precompiled_dir: out_dir,
               mojo_path: :disabled
             )

    assert stray_msg =~ "unexpected Mojo runtime libraries"
    File.rm!(stray_rt)

    # 3. Overwrite manifest.etf keeping identical header metadata (runtime_required: false)
    #    while adding a K2 entry marked standalone: false -> must reject despite warmed cache!
    k2_src = AotSampleModel.raw_rt_add_two_source()
    k2_key = Toolchain.source_key(:cpu, k2_src.code)
    manifest_file = Path.join(out_dir, "manifest.etf")
    manifest = Toolchain.read_manifest(out_dir)
    k1_key = Toolchain.source_key(:cpu, AotSampleModel.raw_add_two_source().code)
    k1_meta = Map.fetch!(manifest.target_meta, k1_key)

    tampered_manifest =
      manifest
      |> Map.put(:entries, Map.put(manifest.entries, k2_key, manifest.entries[k1_key]))
      |> Map.put(
        :target_meta,
        Map.put(manifest.target_meta, k2_key, Map.put(k1_meta, :standalone, false))
      )

    File.write!(manifest_file, :erlang.term_to_binary(tampered_manifest))

    assert {:error, manifest_msg} =
             Toolchain.compile_shared_lib(k2_src,
               device: :cpu,
               precompiled_dir: out_dir,
               mojo_path: :disabled
             )

    assert manifest_msg =~ "non-standalone"
  end

  test "mix dfm.compile task precompiles configured AOT specs into --out directory" do
    out_dir = fresh_temp_dir("dfm_mix_task_out")

    Mix.Tasks.Dfm.Compile.run(
      ["--out", out_dir, "--clean"],
      aot: [{:mojo, AotSampleModel.raw_add_two_source(), symbol: "aot_add_two"}]
    )

    manifest = Toolchain.read_manifest(out_dir)
    assert is_map(manifest)
    assert map_size(manifest.entries) == 1
  end
end
