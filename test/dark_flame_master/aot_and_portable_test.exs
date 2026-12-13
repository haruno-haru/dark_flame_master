defmodule DarkFlameMaster.AotAndPortableTest do
  use ExUnit.Case, async: false

  alias DarkFlameMaster.{AOT, Application, Toolchain}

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

    @dfm_aot {:dyn_bias_relu,
              [DarkFlameMaster.dyn({{:dyn, :seq}, 8}, :f32), Nx.template({8}, :f32)],
              target: :gpu}
    @dfm_aot {:cpu_silu, [Nx.template({16}, :f32)], target: :cpu}
    @dfm_aot {:mojo, @raw_add_two, symbol: "aot_add_two"}

    def raw_add_two_source, do: @raw_add_two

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
  end

  defp fresh_temp_dir(prefix) do
    dir = Path.join(System.tmp_dir!(), "#{prefix}_#{:erlang.unique_integer([:positive])}")
    File.mkdir_p!(dir)
    on_exit(fn -> File.rm_rf(dir) end)
    dir
  end

  test "all compiled shared libraries are portable with relative rpath and staged runtime libs" do
    dir = fresh_temp_dir("dfm_portable_test")

    {:ok, build} =
      Toolchain.compile_shared_lib(AotSampleModel.raw_add_two_source(),
        target: :cpu,
        cache_dir: dir
      )

    assert File.regular?(build.path)

    case :os.type() do
      {:unix, :darwin} ->
        {rpath_out, 0} = System.cmd("otool", ["-l", build.path], stderr_to_stdout: true)
        assert rpath_out =~ "@loader_path"

        {_sign_out, sign_status} =
          System.cmd("codesign", ["--verify", build.path], stderr_to_stdout: true)

        assert sign_status == 0

        for rt_lib <- [
              "libKGENCompilerRTShared.dylib",
              "libAsyncRTMojoBindings.dylib",
              "libAsyncRTRuntimeGlobals.dylib",
              "libMSupportGlobals.dylib"
            ] do
          assert File.regular?(Path.join(dir, rt_lib)), "missing staged runtime lib #{rt_lib}"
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

  test "AOT.precompile builds portable CPU and raw ~MOJO artifacts and executes without mojo installed" do
    out_dir = fresh_temp_dir("dfm_aot_cpu_prebuilt")

    specs = [
      {AotSampleModel, :cpu_silu, [Nx.template({16}, :f32)], [target: :cpu]},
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

    prev_mojo = get_env(:mojo_path)
    prev_pre = get_env(:precompiled_dir)
    prev_cache = get_env(:cache_dir)
    empty_cache = fresh_temp_dir("dfm_empty_cpu_cache")

    put_env(:mojo_path, :disabled)
    put_env(:precompiled_dir, out_dir)
    put_env(:cache_dir, empty_cache)

    table = Application.cache_table()
    if :ets.whereis(table) != :undefined, do: :ets.delete_all_objects(table)

    try do
      assert {:error, _} = Toolchain.find_mojo()

      {:ok, raw_k} =
        DarkFlameMaster.compile_mojo(AotSampleModel.raw_add_two_source(), symbol: "aot_add_two")

      x4 = Nx.tensor([1.0, 2.0, -3.0, 4.5], type: :f32)
      {:ok, [raw_out]} = DarkFlameMaster.run_mojo(raw_k, [x4], [{{4}, :f32}])
      assert Nx.all_close(raw_out, Nx.add(x4, 2.0), atol: 1.0e-5) |> Nx.to_number() == 1

      x16 = Nx.linspace(-2.0, 2.0, n: 16, type: :f32)

      cpu_out =
        Nx.Defn.jit_apply(&AotSampleModel.cpu_silu/1, [x16],
          compiler: DarkFlameMaster,
          target: :cpu
        )

      expected_cpu = Nx.Defn.jit_apply(&AotSampleModel.cpu_silu/1, [x16])
      assert Nx.all_close(cpu_out, expected_cpu, atol: 1.0e-5) |> Nx.to_number() == 1
    after
      restore_env(:mojo_path, prev_mojo)
      restore_env(:precompiled_dir, prev_pre)
      restore_env(:cache_dir, prev_cache)
    end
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

    # Simulate a Mojo-less production environment: disable mojo executable, point precompiled_dir
    # at out_dir, clear loaded kernel ETS cache, and execute CPU, dynamic GPU, and raw kernels!
    prev_mojo = get_env(:mojo_path)
    prev_pre = get_env(:precompiled_dir)
    prev_cache = get_env(:cache_dir)
    empty_cache = fresh_temp_dir("dfm_empty_cache")

    put_env(:mojo_path, :disabled)
    put_env(:precompiled_dir, out_dir)
    put_env(:cache_dir, empty_cache)

    table = Application.cache_table()
    if :ets.whereis(table) != :undefined, do: :ets.delete_all_objects(table)

    try do
      assert {:error, _} = Toolchain.find_mojo()

      # 1. Raw standalone ~MOJO kernel without mojo installed
      {:ok, raw_k} =
        DarkFlameMaster.compile_mojo(AotSampleModel.raw_add_two_source(), symbol: "aot_add_two")

      x4 = Nx.tensor([1.0, 2.0, -3.0, 4.5], type: :f32)
      {:ok, [raw_out]} = DarkFlameMaster.run_mojo(raw_k, [x4], [{{4}, :f32}])
      assert Nx.all_close(raw_out, Nx.add(x4, 2.0), atol: 1.0e-5) |> Nx.to_number() == 1

      # 2. Static CPU Nx.defn without mojo installed
      x16 = Nx.linspace(-2.0, 2.0, n: 16, type: :f32)

      cpu_out =
        Nx.Defn.jit_apply(&AotSampleModel.cpu_silu/1, [x16],
          compiler: DarkFlameMaster,
          target: :cpu
        )

      expected_cpu = Nx.Defn.jit_apply(&AotSampleModel.cpu_silu/1, [x16])
      assert Nx.all_close(cpu_out, expected_cpu, atol: 1.0e-5) |> Nx.to_number() == 1

      # 3. Dynamic GPU Nx.defn with inline ~MOJO kernel across multiple unseen seq lengths
      compiled_gpu =
        DarkFlameMaster.compile(
          &AotSampleModel.dyn_bias_relu/2,
          [DarkFlameMaster.dyn({{:dyn, :seq}, 8}, :f32), Nx.template({8}, :f32)],
          target: :gpu
        )

      bias = Nx.tensor([-1.0, 0.5, -0.25, 2.0, 0.0, -3.0, 1.5, 0.25], type: :f32)

      for seq <- [3, 11] do
        x_seq = Nx.linspace(-2.0, 2.0, n: seq * 8, type: :f32) |> Nx.reshape({seq, 8})
        got = compiled_gpu.(x_seq, bias)
        expected = Nx.Defn.jit_apply(&AotSampleModel.dyn_bias_relu/2, [x_seq, bias])
        assert Nx.all_close(got, expected, atol: 1.0e-5) |> Nx.to_number() == 1
      end
    after
      restore_env(:mojo_path, prev_mojo)
      restore_env(:precompiled_dir, prev_pre)
      restore_env(:cache_dir, prev_cache)
    end
  end

  test "mix dfm.compile task precompiles configured AOT specs into --out directory" do
    out_dir = fresh_temp_dir("dfm_mix_task_out")
    prev_aot = get_env(:aot)

    put_env(:aot, [
      {:mojo, AotSampleModel.raw_add_two_source(), symbol: "aot_add_two"}
    ])

    try do
      Mix.Tasks.Dfm.Compile.run(["--out", out_dir, "--clean"])
      manifest = Toolchain.read_manifest(out_dir)
      assert is_map(manifest)
      assert map_size(manifest.entries) == 1
    after
      restore_env(:aot, prev_aot)
    end
  end

  defp get_env(key), do: Elixir.Application.get_env(:dark_flame_master, key, :__unset__)
  defp put_env(key, val), do: Elixir.Application.put_env(:dark_flame_master, key, val)

  defp restore_env(key, :__unset__), do: Elixir.Application.delete_env(:dark_flame_master, key)
  defp restore_env(key, val), do: Elixir.Application.put_env(:dark_flame_master, key, val)
end
