defmodule DarkFlameMaster.SigilTest do
  use ExUnit.Case, async: true

  import ExUnit.CaptureIO
  import DarkFlameMaster.Sigil

  alias DarkFlameMaster.{Mojo, Sigil, Toolchain}

  defmodule UsingModuleOps do
    import Nx.Defn
    use DarkFlameMaster

    defn scale_relu(x, bias) do
      n = Nx.size(x)
      cols = Nx.axis_size(x, -1)

      mojo_kernel([x, bias],
        name: "scale_relu_sigil",
        output: Nx.template(Nx.shape(x), :f32),
        grid_dim: {:ceil_div, n, 256},
        block_dim: 256,
        dynamic_args: [n, cols],
        gpu: ~MOJO"""
        def scale_relu_gpu(
            inp: Pointer[Float32, MutAnyOrigin],
            b: Pointer[Float32, MutAnyOrigin],
            dst: Pointer[Float32, MutAnyOrigin],
            n: Int64,
            cols: Int64,
        ):
            # Mojo comment and raw literal token #{not_interpolated}
            var i = Int(block_idx.x * block_dim.x + thread_idx.x)
            if i < Int(n):
                dst[unsafe_offset=i] = max(inp[unsafe_offset=i] + b[unsafe_offset=i % Int(cols)], Float32(0.0))
        """,
        cpu: ~MOJO"""
        def scale_relu_cpu(
            inp: Pointer[Float32, MutAnyOrigin],
            b: Pointer[Float32, MutAnyOrigin],
            dst: Pointer[Float32, MutAnyOrigin],
            n: Int64,
            cols: Int64,
        ):
            for i in range(Int(n)):
                dst[unsafe_offset=i] = max(inp[unsafe_offset=i] + b[unsafe_offset=i % Int(cols)], Float32(0.0))
        """,
        fallback: fn a, b_in -> Nx.max(Nx.add(a, b_in), 0.0) end
      )
    end

    defn broken_inline_gpu(x) do
      n = Nx.size(x)

      mojo_kernel([x],
        name: "broken_inline_gpu",
        output: Nx.template(Nx.shape(x), :f32),
        grid_dim: {:ceil_div, n, 256},
        block_dim: 256,
        dynamic_args: [n],
        gpu: ~MOJO"""
        def broken_inline_gpu(
            inp: Pointer[Float32, MutAnyOrigin],
            dst: Pointer[Float32, MutAnyOrigin],
            n: Int64,
        ):
            var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
            var mismatch: Int = "inline_gpu_compile_error_marker"
            if idx < Int(n):
                dst[unsafe_offset=idx] = inp[unsafe_offset=idx] + Float32(mismatch)
        """
      )
    end

    defn broken_inline_cpu(x) do
      n = Nx.size(x)

      mojo_kernel([x],
        name: "broken_inline_cpu",
        output: Nx.template(Nx.shape(x), :f32),
        dynamic_args: [n],
        cpu: ~MOJO"""
        def broken_inline_cpu(
            inp: Pointer[Float32, MutAnyOrigin],
            dst: Pointer[Float32, MutAnyOrigin],
            n: Int64,
        ):
            var mismatch: Int = "inline_cpu_compile_error_marker"
            for idx in range(Int(n)):
                dst[unsafe_offset=idx] = inp[unsafe_offset=idx] + Float32(mismatch)
        """
      )
    end

    defn broken_inline_gpu_launch(x) do
      n = Nx.size(x)

      mojo_kernel([x],
        name: "broken_inline_gpu_launch",
        output: Nx.template(Nx.shape(x), :f32),
        dynamic_args: [n],
        gpu: ~MOJO"""
        def ok_gpu_body(
            inp: Pointer[Float32, MutAnyOrigin],
            dst: Pointer[Float32, MutAnyOrigin],
            n: Int64,
        ):
            var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
            if idx < Int(n):
                dst[unsafe_offset=idx] = inp[unsafe_offset=idx]
        """,
        gpu_launch: ~MOJO"""
        var launch_err: Int = "inline_gpu_launch_error_marker"
        ctx[].enqueue_function[ok_gpu_body](in_0, out_0, dyn_0, grid_dim=1, block_dim=32)
        """
      )
    end

    defn broken_leading_blank_line_cpu(x) do
      n = Nx.size(x)

      mojo_kernel([x],
        name: "broken_leading_blank_cpu",
        output: Nx.template(Nx.shape(x), :f32),
        dynamic_args: [n],
        cpu: ~MOJO"""

        def broken_leading_blank_cpu(
            inp: Pointer[Float32, MutAnyOrigin],
            dst: Pointer[Float32, MutAnyOrigin],
            n: Int64,
        ):
            var bad: Int = "leading_blank_cpu_error_marker"
            for idx in range(Int(n)):
                dst[unsafe_offset=idx] = inp[unsafe_offset=idx] + Float32(bad)
        """
      )
    end
  end

  defp line_of_marker!(marker) do
    __ENV__.file
    |> File.read!()
    |> String.split("\n")
    |> Enum.with_index(1)
    |> Enum.find_value(fn {line, idx} ->
      if String.contains?(line, marker) and not String.contains?(line, "line_of_marker!") do
        idx
      end
    end)
  end

  test "~MOJO heredoc preserves raw comments, interpolation syntax, and backslashes verbatim" do
    mojo = ~MOJO"""
    # Mojo comment with #{not_interpolated}
    var escaped = "line1\nline2\\path"
    """

    assert %Mojo{} = mojo

    assert mojo.code ==
             "# Mojo comment with \#{not_interpolated}\nvar escaped = \"line1\\nline2\\\\path\"\n"

    assert Mojo.to_code(mojo) == mojo.code
    assert Mojo.to_code("plain mojo") == "plain mojo"
    assert to_string(mojo) == mojo.code
  end

  test "~MOJO captures exact file and starting line for heredoc and single-line delimiters" do
    heredoc = ~MOJO"""
    # sigil_heredoc_first_line_marker
    var x = 1
    """

    single_line = ~MOJO(var y = 2 # sigil_single_line_marker)

    assert heredoc.file == __ENV__.file
    assert heredoc.line == line_of_marker!("sigil_heredoc_first_line_marker")

    assert single_line.file == __ENV__.file
    assert single_line.line == line_of_marker!("sigil_single_line_marker")
    assert to_string(single_line) == "var y = 2 # sigil_single_line_marker"
  end

  test "~MOJO raises ArgumentError when given unsupported modifiers" do
    assert_raise ArgumentError, ~r/invalid ~MOJO modifier/, fn ->
      Code.eval_string("""
      import DarkFlameMaster.Sigil
      ~MOJO(var x = 1)i
      """)
    end

    assert_raise ArgumentError, ~r/invalid ~MOJO modifier/, fn ->
      Code.eval_string("""
      import DarkFlameMaster.Sigil
      ~MOJO\"\"\"
      var x = 1
      \"\"\"abc
      """)
    end
  end

  test "~MOJO c and g modifiers perform compile-time native checks and map errors to Elixir file:line" do
    checked_standalone = ~MOJO"""
    from std.ffi import c_int

    @export("checked_ok")
    def checked_ok(x: c_int) abi("C") -> c_int:
        return x + 1
    """c

    assert %Mojo{code: code, file: file} = checked_standalone
    assert file == __ENV__.file
    assert code =~ "checked_ok"

    checked_gpu = ~MOJO"""
    def checked_gpu_kernel(
        inp: Pointer[Float32, MutAnyOrigin],
        dst: Pointer[Float32, MutAnyOrigin],
        n: Int64,
    ):
        var i = Int(block_idx.x * block_dim.x + thread_idx.x)
        if i < Int(n):
            dst[unsafe_offset=i] = inp[unsafe_offset=i] + Float32(1.0)
    """g

    assert %Mojo{code: gpu_code} = checked_gpu
    assert gpu_code =~ "checked_gpu_kernel"

    assert_raise ArgumentError, ~r/invalid ~MOJO modifier/, fn ->
      Code.eval_string(
        """
        import DarkFlameMaster.Sigil
        ~MOJO\"\"\"
        def checked_cg_kernel(dst: Pointer[Float32, MutAnyOrigin]):
            var i = Int(block_idx.x * block_dim.x + thread_idx.x)
            dst[unsafe_offset=i] = Float32(0.0)
        \"\"\"cg
        """,
        [],
        file: "lib/check_cg_fixture.ex",
        line: 1
      )
    end

    err_c =
      assert_raise CompileError, fn ->
        Code.eval_string(
          """
          import DarkFlameMaster.Sigil
          ~MOJO\"\"\"
          def bad_standalone(x: Int) -> Int:
              return "wrong_type"
          \"\"\"c
          """,
          [],
          file: "lib/check_standalone_fixture.ex",
          line: 10
        )
      end

    assert err_c.file == "lib/check_standalone_fixture.ex"
    assert err_c.line == 13
    assert err_c.description =~ "lib/check_standalone_fixture.ex:13"

    err_g =
      assert_raise CompileError, fn ->
        Code.eval_string(
          """
          import DarkFlameMaster.Sigil
          ~MOJO\"\"\"
          def bad_gpu_kernel(dst: Pointer[Float32, MutAnyOrigin]):
              var i = Int(block_idx.x * block_dim.x + thread_idx.x)
              dst[unsafe_offset=i] = missing_symbol_xyz
          \"\"\"g
          """,
          [],
          file: "lib/check_gpu_fixture.ex",
          line: 20
        )
      end

    assert err_g.file == "lib/check_gpu_fixture.ex"
    assert err_g.line == 24
    assert err_g.description =~ "lib/check_gpu_fixture.ex:24"

    # Disabling compile-time checks skips invalid snippets cleanly (via env override and config).
    unchecked_code = """
    def unchecked_bad() -> Int:
        return "ignored_when_disabled"
    """

    unchecked_mojo = %Mojo{
      code: unchecked_code,
      file: "lib/check_disabled_fixture.ex",
      line: 1
    }

    assert :ok == Toolchain.check_source(unchecked_mojo, :standalone, env_check: "0")

    val =
      expand_heredoc(unchecked_code, ~c"c", "lib/check_disabled_fixture.ex", 1,
        env_check: nil,
        mojo_sigils: [check: false]
      )

    assert %Mojo{code: c_str} = val
    assert c_str =~ "unchecked_bad"
  end

  test "Mojo.map_error_lines rewrites mapped lines and leaves unmapped lines intact" do
    snippet = %Mojo{
      code: "def foo():\n    var x: Int = \"bad\"\n",
      file: "lib/example.ex",
      line: 40
    }

    generated =
      "from std.ffi import c_int\n\ndef foo():\n    var x: Int = \"bad\"\n\ndef bar():\n    pass\n"

    src_path = Path.join(System.tmp_dir!(), "unit_test_fixture.mojo")

    error_msg = """
    #{src_path}:1:1: error: boilerplate error
    #{src_path}:4:18: error: cannot convert string to Int
    #{src_path}:3: error: header note
    #{src_path}:6:5: error: after snippet
    """

    mapped = Mojo.map_error_lines(error_msg, generated, src_path, [{snippet, 3}])

    assert mapped =~ "#{src_path}:1:1: error: boilerplate error"
    assert mapped =~ "lib/example.ex:41 (mojo:4:18): error: cannot convert string to Int"
    assert mapped =~ "lib/example.ex:40 (mojo:3): error: header note"
    assert mapped =~ "#{src_path}:6:5: error: after snippet"
  end

  test "compile_mojo accepts ~MOJO and executes accurately on CPU" do
    source = ~MOJO"""
    from std.ffi import c_int

    @export("sigil_scale_add")
    def sigil_scale_add(
        inputs: Pointer[UInt64, MutAnyOrigin],
        outputs: Pointer[UInt64, MutAnyOrigin],
    ) abi("C") -> c_int:
        var x = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(inputs[unsafe_offset=0]))
        var dst = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(outputs[unsafe_offset=0]))
        for i in range(8):
            dst[unsafe_offset=i] = x[unsafe_offset=i] * Float32(3.0) + Float32(1.5)
        return 0
    """

    assert {:ok, kernel} = DarkFlameMaster.compile_mojo(source, symbol: "sigil_scale_add")
    x = Nx.tensor([0.0, 1.0, -2.0, 3.5, 4.0, -0.5, 2.0, 10.0], type: :f32)
    assert {:ok, [out]} = DarkFlameMaster.run_mojo(kernel, [x], [{{8}, :f32}])

    expected = Nx.add(Nx.multiply(x, 3.0), 1.5)
    assert Nx.all_close(out, expected, atol: 1.0e-5) |> Nx.to_number() == 1
  end

  test "use DarkFlameMaster imports ~MOJO and mojo_kernel and runs accurately on CPU" do
    x = Nx.tensor([[-2.0, -0.5, 1.0, 3.0], [0.25, -4.0, 2.5, -1.0]], type: :f32)
    bias = Nx.tensor([1.0, 0.5, -2.0, 0.25], type: :f32)

    expected = Nx.Defn.jit_apply(&UsingModuleOps.scale_relu/2, [x, bias])

    cpu_out =
      Nx.Defn.jit_apply(&UsingModuleOps.scale_relu/2, [x, bias],
        compiler: DarkFlameMaster,
        device: :cpu
      )

    assert Nx.all_close(cpu_out, expected, atol: 1.0e-5) |> Nx.to_number() == 1

    compiled_cpu =
      DarkFlameMaster.compile(
        &UsingModuleOps.scale_relu/2,
        [DarkFlameMaster.dyn({:rows, 4}, :f32), Nx.template({4}, :f32)],
        device: :cpu
      )

    x_dyn = Nx.linspace(-3.0, 3.0, n: 28, type: :f32) |> Nx.reshape({7, 4})
    dyn_expected = Nx.Defn.jit_apply(&UsingModuleOps.scale_relu/2, [x_dyn, bias])
    dyn_out = compiled_cpu.(x_dyn, bias)

    assert Nx.all_close(dyn_out, dyn_expected, atol: 1.0e-5) |> Nx.to_number() == 1
  end

  @tag :gpu
  test "use DarkFlameMaster imports ~MOJO and mojo_kernel and runs accurately on GPU" do
    x = Nx.tensor([[-2.0, -0.5, 1.0, 3.0], [0.25, -4.0, 2.5, -1.0]], type: :f32)
    bias = Nx.tensor([1.0, 0.5, -2.0, 0.25], type: :f32)

    expected = Nx.Defn.jit_apply(&UsingModuleOps.scale_relu/2, [x, bias])

    gpu_out =
      Nx.Defn.jit_apply(&UsingModuleOps.scale_relu/2, [x, bias],
        compiler: DarkFlameMaster,
        device: :gpu
      )

    assert Nx.all_close(gpu_out, expected, atol: 1.0e-5) |> Nx.to_number() == 1

    compiled_gpu =
      DarkFlameMaster.compile(
        &UsingModuleOps.scale_relu/2,
        [DarkFlameMaster.dyn({:rows, 4}, :f32), Nx.template({4}, :f32)],
        device: :gpu
      )

    x_dyn = Nx.linspace(-3.0, 3.0, n: 28, type: :f32) |> Nx.reshape({7, 4})
    dyn_expected = Nx.Defn.jit_apply(&UsingModuleOps.scale_relu/2, [x_dyn, bias])
    dyn_out = compiled_gpu.(x_dyn, bias)

    assert Nx.all_close(dyn_out, dyn_expected, atol: 1.0e-5) |> Nx.to_number() == 1
  end

  test "direct compile_mojo maps Mojo compiler error line back to exact Elixir file:line" do
    broken = ~MOJO"""
    from std.ffi import c_int

    @export("broken_direct_sigil")
    def broken_direct_sigil() abi("C") -> c_int:
        var bad: Int = "direct_compile_error_marker"
        return c_int(bad)
    """

    expected_line = line_of_marker!("direct_compile_error_marker")
    assert {:error, msg} = DarkFlameMaster.compile_mojo(broken, symbol: "broken_direct_sigil")
    assert msg =~ "sigil_test.exs:#{expected_line}"
  end

  test "inline mojo_kernel maps CPU Mojo build error to exact Elixir file:line" do
    x = Nx.iota({16}, type: :f32)
    cpu_expected_line = line_of_marker!("inline_cpu_compile_error_marker")

    cpu_err =
      assert_raise RuntimeError, fn ->
        Nx.Defn.jit_apply(&UsingModuleOps.broken_inline_cpu/1, [x],
          compiler: DarkFlameMaster,
          device: :cpu
        )
      end

    assert Exception.message(cpu_err) =~ "sigil_test.exs:#{cpu_expected_line}"
  end

  @tag :gpu
  test "inline mojo_kernel maps GPU and gpu_launch Mojo build errors to exact Elixir file:line" do
    x = Nx.iota({16}, type: :f32)

    gpu_expected_line = line_of_marker!("inline_gpu_compile_error_marker")

    gpu_err =
      assert_raise RuntimeError, fn ->
        Nx.Defn.jit_apply(&UsingModuleOps.broken_inline_gpu/1, [x],
          compiler: DarkFlameMaster,
          device: :gpu
        )
      end

    assert Exception.message(gpu_err) =~ "sigil_test.exs:#{gpu_expected_line}"

    launch_expected_line = line_of_marker!("inline_gpu_launch_error_marker")

    launch_err =
      assert_raise RuntimeError, fn ->
        Nx.Defn.jit_apply(&UsingModuleOps.broken_inline_gpu_launch/1, [x],
          compiler: DarkFlameMaster,
          device: :gpu
        )
      end

    assert Exception.message(launch_err) =~ "sigil_test.exs:#{launch_expected_line}"
  end

  @tag :gpu
  test "dynamic compile maps inline mojo_kernel GPU build error to exact Elixir file:line" do
    gpu_expected_line = line_of_marker!("inline_gpu_compile_error_marker")

    err =
      assert_raise RuntimeError, fn ->
        DarkFlameMaster.compile(
          &UsingModuleOps.broken_inline_gpu/1,
          [DarkFlameMaster.dyn({:n}, :f32)],
          device: :gpu
        )
      end

    assert Exception.message(err) =~ "sigil_test.exs:#{gpu_expected_line}"
  end

  test "leading blank lines inside ~MOJO still map inline kernel build errors accurately" do
    x = Nx.iota({8}, type: :f32)
    expected_line = line_of_marker!("leading_blank_cpu_error_marker")

    err =
      assert_raise RuntimeError, fn ->
        Nx.Defn.jit_apply(&UsingModuleOps.broken_leading_blank_line_cpu/1, [x],
          compiler: DarkFlameMaster,
          device: :cpu
        )
      end

    assert Exception.message(err) =~ "sigil_test.exs:#{expected_line}"
  end

  test "mojo_kernel rejects invalid source option types and use DarkFlameMaster composes cleanly with import" do
    assert_raise ArgumentError, ~r/must be a String or %DarkFlameMaster\.Mojo\{\}/, fn ->
      DarkFlameMaster.CustomKernel.do_mojo_kernel([Nx.template({4}, :f32)],
        output: Nx.template({4}, :f32),
        gpu: 123
      )
    end

    {result, _bindings} =
      Code.eval_string("""
      defmodule DarkFlameMaster.SigilTest.CombinedImports do
        use DarkFlameMaster
        import DarkFlameMaster.Sigil

        def sample, do: ~MOJO(var ok = 1)
      end

      DarkFlameMaster.SigilTest.CombinedImports.sample()
      """)

    assert %Mojo{code: "var ok = 1"} = result
  end

  defp expand_heredoc(code, modifiers, file, line, opts) do
    caller = %{__ENV__ | file: file, line: line}
    ast = Sigil.expand_mojo(code, [delimiter: "\"\"\""], modifiers, caller, opts)
    {val, _} = Code.eval_quoted(ast)
    val
  end

  test "Sigil.config normalizes options and rejects invalid configuration" do
    assert Sigil.config(env_check: nil) == %{
             check: [:cpu, :gpu],
             on_error: :raise,
             on_missing_mojo: :raise,
             prelude: %{cpu: [], gpu: []},
             cache: true
           }

    assert Sigil.config(
             env_check: nil,
             mojo_sigils: [
               check: :cpu,
               on_error: :warn,
               on_missing_mojo: :ignore,
               prelude: "from std.math import exp\n",
               cache: false
             ]
           ) == %{
             check: [:cpu],
             on_error: :warn,
             on_missing_mojo: :ignore,
             prelude: %{cpu: ["from std.math import exp"], gpu: ["from std.math import exp"]},
             cache: false
           }

    assert Sigil.config(
             env_check: nil,
             mojo_sigils: [
               check: false,
               prelude: [gpu: ["from std.math import exp"]]
             ]
           ) == %{
             check: [],
             on_error: :raise,
             on_missing_mojo: :raise,
             prelude: %{cpu: [], gpu: ["from std.math import exp"]},
             cache: true
           }

    assert_raise ArgumentError, ~r/unknown :mojo_sigils option/, fn ->
      Sigil.config(env_check: nil, mojo_sigils: [bogus: true])
    end

    assert_raise ArgumentError, ~r/invalid :mojo_sigils :check target/, fn ->
      Sigil.config(env_check: nil, mojo_sigils: [check: [:tpu]])
    end

    assert_raise ArgumentError, ~r/invalid :mojo_sigils :on_error/, fn ->
      Sigil.config(env_check: nil, mojo_sigils: [on_error: :ignore])
    end

    assert_raise ArgumentError, ~r/invalid :mojo_sigils :on_missing_mojo/, fn ->
      Sigil.config(env_check: nil, mojo_sigils: [on_missing_mojo: :crash])
    end

    assert_raise ArgumentError, ~r/invalid :mojo_sigils :cache/, fn ->
      Sigil.config(env_check: nil, mojo_sigils: [cache: :yes])
    end

    assert_raise ArgumentError, ~r/invalid :mojo_sigils :prelude key/, fn ->
      Sigil.config(env_check: nil, mojo_sigils: [prelude: [tpu: ["import foo"]]])
    end

    assert_raise ArgumentError, ~r/invalid DFM_CHECK_MOJO target/, fn ->
      Sigil.config(env_check: "bogus_target")
    end
  end

  test "mojo_sigils :check scopes compile-time checks by target and DFM_CHECK_MOJO overrides it" do
    broken_c_code = """
    def broken_scoped_c() -> Int:
        return "not_an_int"
    """

    broken_g_code = """
    def broken_scoped_g(dst: Pointer[Float32, MutAnyOrigin]):
        var i = Int(block_idx.x * block_dim.x + thread_idx.x)
        dst[unsafe_offset=i] = undefined_gpu_ident
    """

    assert_raise CompileError, fn ->
      expand_heredoc(broken_c_code, ~c"c", "lib/scoped_c.ex", 1,
        env_check: nil,
        mojo_sigils: [check: [:cpu]]
      )
    end

    assert %Mojo{} =
             expand_heredoc(broken_g_code, ~c"g", "lib/scoped_g.ex", 1,
               env_check: nil,
               mojo_sigils: [check: [:cpu]]
             )

    assert %Mojo{} =
             expand_heredoc(broken_c_code, ~c"c", "lib/scoped_c.ex", 1,
               env_check: nil,
               mojo_sigils: [check: [:gpu]]
             )

    assert_raise CompileError, fn ->
      expand_heredoc(broken_g_code, ~c"g", "lib/scoped_g.ex", 1,
        env_check: nil,
        mojo_sigils: [check: [:gpu]]
      )
    end

    assert %Mojo{} =
             expand_heredoc(broken_c_code, ~c"c", "lib/scoped_c.ex", 1,
               env_check: nil,
               mojo_sigils: [check: false]
             )

    assert %Mojo{} =
             expand_heredoc(broken_g_code, ~c"g", "lib/scoped_g.ex", 1,
               env_check: nil,
               mojo_sigils: [check: false]
             )

    # DFM_CHECK_MOJO overrides :mojo_sigils :check configuration.
    broken_c_mojo = %Mojo{code: broken_c_code, file: "lib/check_override_c.ex", line: 1}
    broken_g_mojo = %Mojo{code: broken_g_code, file: "lib/check_override_g.ex", line: 1}

    assert Sigil.config(mojo_sigils: [check: [:cpu]], env_check: "gpu").check == [
             :gpu
           ]

    assert Sigil.config(mojo_sigils: [check: [:cpu]], env_check: "0").check == []

    assert Sigil.config(mojo_sigils: [check: [:cpu]], env_check: "all").check == [
             :cpu,
             :gpu
           ]

    assert Sigil.config(mojo_sigils: [check: [:cpu]], env_check: "cpu,gpu").check ==
             [:cpu, :gpu]

    assert :ok ==
             Toolchain.check_source(broken_c_mojo, :standalone,
               mojo_sigils: [check: [:cpu]],
               env_check: "gpu"
             )

    assert {:error, _} =
             Toolchain.check_source(broken_g_mojo, :gpu_kernel,
               mojo_sigils: [check: [:cpu]],
               env_check: "gpu"
             )

    assert :ok ==
             Toolchain.check_source(broken_c_mojo, :standalone,
               mojo_sigils: [check: [:cpu]],
               env_check: "0"
             )

    assert :ok ==
             Toolchain.check_source(broken_g_mojo, :gpu_kernel,
               mojo_sigils: [check: [:cpu]],
               env_check: "0"
             )
  end

  test "mojo_sigils :on_error :warn emits warning with mapped Elixir file:line instead of raising" do
    warn_code = """
    def warn_only_broken() -> Int:
        return "wrong_type_warn"
    """

    stderr =
      capture_io(:stderr, fn ->
        val =
          expand_heredoc(warn_code, ~c"c", "lib/warn_fixture.ex", 31,
            env_check: nil,
            mojo_sigils: [check: [:cpu], on_error: :warn]
          )

        assert %Mojo{code: code} = val
        assert code =~ "warn_only_broken"
      end)

    assert stderr =~ "Mojo compile-time check warning:"
    assert stderr =~ "lib/warn_fixture.ex:33"
  end

  test "mojo_sigils :on_missing_mojo supports :ignore, :warn, and :raise when mojo is unavailable" do
    code = """
    def missing_toolchain_test() -> Int:
        return 1
    """

    stderr_ignore =
      capture_io(:stderr, fn ->
        %Mojo{code: out} =
          expand_heredoc(code, ~c"c", "lib/missing_mojo.ex", 1,
            env_check: nil,
            mojo_path: :disabled,
            mojo_sigils: [check: [:cpu], on_missing_mojo: :ignore, cache: false]
          )

        assert out =~ "missing_toolchain_test"
      end)

    assert stderr_ignore == ""

    stderr_warn =
      capture_io(:stderr, fn ->
        %Mojo{code: out} =
          expand_heredoc(code, ~c"c", "lib/missing_mojo.ex", 1,
            env_check: nil,
            mojo_path: :disabled,
            mojo_sigils: [check: [:cpu], on_missing_mojo: :warn, cache: false]
          )

        assert out =~ "missing_toolchain_test"
      end)

    assert stderr_warn =~ "Mojo compile-time check warning:"
    assert stderr_warn =~ "mojo toolchain disabled"

    err =
      assert_raise CompileError, fn ->
        expand_heredoc(code, ~c"c", "lib/missing_mojo.ex", 1,
          env_check: nil,
          mojo_path: :disabled,
          mojo_sigils: [check: [:cpu], on_missing_mojo: :raise, cache: false]
        )
      end

    assert err.description =~ "mojo toolchain disabled"
  end

  test "mojo_sigils :prelude injects target-specific imports and preserves exact Elixir line mapping" do
    prelude_opts = [
      env_check: nil,
      mojo_sigils: [
        check: [:cpu, :gpu],
        prelude: [
          cpu: ["from std.math import sqrt"],
          gpu: ["from std.math import exp"]
        ]
      ]
    ]

    gpu_code_in = """
    def prelude_exp_kernel(dst: Pointer[Float32, MutAnyOrigin]):
        var i = Int(block_idx.x * block_dim.x + thread_idx.x)
        dst[unsafe_offset=i] = exp(Float32(1.0))
    """

    gpu_mojo = expand_heredoc(gpu_code_in, ~c"g", "lib/prelude_ok.ex", 1, prelude_opts)
    assert %Mojo{code: gpu_code} = gpu_mojo
    assert gpu_code =~ "prelude_exp_kernel"

    cpu_code_in = """
    def prelude_sqrt_fn(x: Float32) -> Float32:
        return sqrt(x)
    """

    cpu_mojo = expand_heredoc(cpu_code_in, ~c"c", "lib/prelude_ok.ex", 1, prelude_opts)
    assert %Mojo{code: cpu_code} = cpu_mojo
    assert cpu_code =~ "prelude_sqrt_fn"

    # Verify error line mapping accounts for the extra prelude line offset.
    err_code_in = """
    def prelude_err_kernel(dst: Pointer[Float32, MutAnyOrigin]):
        var i = Int(block_idx.x * block_dim.x + thread_idx.x)
        dst[unsafe_offset=i] = exp(missing_prelude_arg)
    """

    err =
      assert_raise CompileError, fn ->
        expand_heredoc(err_code_in, ~c"g", "lib/prelude_err_fixture.ex", 51, prelude_opts)
      end

    assert err.file == "lib/prelude_err_fixture.ex"
    assert err.line == 54
    assert err.description =~ "lib/prelude_err_fixture.ex:54"
  end

  test "mojo_sigils :cache controls whether SHA-256 pass stamps are persisted" do
    tmp_dir =
      Path.join(
        System.tmp_dir!(),
        "dfm_sigil_cache_test_#{:erlang.unique_integer([:positive])}"
      )

    File.mkdir_p!(tmp_dir)

    try do
      mojo = %Mojo{
        code: "def cache_test_fn(x: Int) -> Int:\n    return x + 1\n",
        file: "lib/cache_test.ex",
        line: 1
      }

      checks_dir = Path.join(Toolchain.env_dir(cache_dir: tmp_dir), "checks")

      assert :ok ==
               Toolchain.check_source(mojo, :standalone,
                 cache_dir: tmp_dir,
                 env_check: nil,
                 mojo_sigils: [check: [:cpu], cache: false]
               )

      stamps_disabled =
        if File.dir?(checks_dir),
          do: File.ls!(checks_dir) |> Enum.filter(&String.starts_with?(&1, "ok_")),
          else: []

      assert stamps_disabled == []

      assert :ok ==
               Toolchain.check_source(mojo, :standalone,
                 cache_dir: tmp_dir,
                 env_check: nil,
                 mojo_sigils: [check: [:cpu], cache: true]
               )

      stamps = File.ls!(checks_dir)
      assert Enum.any?(stamps, &String.starts_with?(&1, "ok_"))
    after
      File.rm_rf(tmp_dir)
    end
  end
end
