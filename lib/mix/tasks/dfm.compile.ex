defmodule Mix.Tasks.Dfm.Compile do
  @shortdoc "Precompiles DarkFlameMaster AOT kernels into priv/dfm_kernels"

  @moduledoc """
  Precompiles declared `DarkFlameMaster` `Nx.defn` graphs and optional standalone `~MOJO` kernels
  into a self-contained, portable artifact directory (default: `priv/dfm_kernels`) containing
  relative-rpath shared libraries, required runtime libraries, and `manifest.etf`.

  At runtime, setting `config :dark_flame_master, precompiled_dir: {:my_app, "priv/dfm_kernels"}`
  (or `DFM_PRECOMPILED_DIR`) allows `DarkFlameMaster` to load and execute precompiled CPU and
  GPU kernels without requiring any build-time compiler toolchain to be installed.

  ## Declaring AOT Targets

  Modules that `use DarkFlameMaster` may declare `@dfm_aot` entries:

      defmodule MyModel do
        use DarkFlameMaster
        import Nx.Defn

        @dfm_aot {:forward, [DarkFlameMaster.dyn({:seq, 2048}, :f32)], device: :gpu}

        defn forward(x), do: Nx.sigmoid(x)
      end

  Standalone `~MOJO` kernels can also be declared:

      @dfm_aot {:mojo, @scale_add_source, symbol: "scale_add"}

  Global targets can also be configured in `config/config.exs` using plain-data template specs
  (`{:dyn, shape, type}`, `{:dyn, shape, type, opts}`, `{:template, shape, type}`) since config
  files are evaluated before dependencies are compiled:

      config :dark_flame_master,
        precompiled_dir: {:my_app, "priv/dfm_kernels"},
        aot: [
          {MyModel, :forward, [{:dyn, {:seq, 2048}, :f32}], device: :gpu}
        ]

  ## Command-Line Options

    * `--out PATH` - override output directory (defaults to configured `:precompiled_dir` or `priv/dfm_kernels`)
    * `--target-accelerator ARCH` - pass explicit `--target-accelerator ARCH` to `mojo build`
    * `--target-triple TRIPLE` - pass explicit `--target-triple TRIPLE` (for example `riscv64-unknown-linux-gnu` or `aarch64-unknown-linux-gnu`) for standalone Linux ELF CPU cross-AOT
    * `--target-cpu CPU` - pass explicit `--target-cpu CPU` (defaults to portable baseline: `x86-64-v2`, `apple-m1`, `generic`, or `generic-rv64`; pass `native` for build-host native CPU)
    * `--target-features FEATURES` - pass explicit `--target-features FEATURES` to `mojo build`
    * `--target-abi ABI` - pass explicit `--target-abi ABI` (defaults to `lp64d` on `riscv64`; supported RISC-V ABIs: `lp64`, `lp64f`, `lp64d`)
    * `--cross-cc PATH` - optional cross-C compiler or ELF linker override for cross-AOT shared libraries (auto-resolution order: `--cross-cc` / `DFM_CROSS_CC`, target cross-GCC, `zig cc`, `ld.lld`, Mojo bundled `lld -flavor gnu`)
    * `--standalone-gemm` / `--no-standalone-gemm` - enable or disable zero-Modular-runtime pure-Mojo blocked GEMM/BMM/Conv2D codegen (enabled automatically for `riscv64` and cross-AOT targets)
    * `--force` - recompile all targets even when already present in the output directory
    * `--clean` - remove previously built DarkFlameMaster artifacts from the output directory before compiling (preserves unrelated files and refuses non-empty directories without `manifest.etf` or DarkFlameMaster libraries)

  ## Examples

      mix dfm.compile
      mix dfm.compile --clean --target-accelerator sm_90a
      mix dfm.compile --out priv/dfm_kernels
  """

  use Mix.Task

  alias DarkFlameMaster.{AOT, Toolchain}

  @switches [
    out: :string,
    target_accelerator: :string,
    target_triple: :string,
    target_cpu: :string,
    target_features: :string,
    target_abi: :string,
    cross_cc: :string,
    standalone_gemm: :boolean,
    force: :boolean,
    clean: :boolean
  ]

  @impl Mix.Task
  def run(argv), do: run(argv, [])

  @doc false
  def run(argv, opts) when is_list(opts) do
    {parsed, rest, invalid} = OptionParser.parse(argv, strict: @switches)

    if invalid != [] do
      Mix.raise("invalid options for mix dfm.compile: #{inspect(invalid)}")
    end

    if rest != [] do
      Mix.raise("unexpected positional arguments for mix dfm.compile: #{inspect(rest)}")
    end

    # Compile project modules without booting the user's OTP application tree
    # (databases, HTTP endpoints, background workers). Start only :dark_flame_master itself.
    Mix.Task.run("compile")

    case Application.ensure_all_started(:dark_flame_master) do
      {:ok, _} -> :ok
      {:error, reason} -> Mix.raise("failed to start :dark_flame_master: #{inspect(reason)}")
    end

    app = Mix.Project.config()[:app]

    if is_atom(app) and not is_nil(app) do
      _ = :application.load(app)
    end

    specs = AOT.discover_specs(app, opts)

    out_opt =
      case Keyword.fetch(parsed, :out) do
        {:ok, dir} ->
          trimmed = String.trim(dir)
          if trimmed == "", do: Mix.raise("--out requires a non-empty directory path")
          trimmed

        :error ->
          nil
      end

    output_dir =
      out_opt ||
        resolve_project_precompiled_dir(app) ||
        Toolchain.precompiled_dir() ||
        Path.join(File.cwd!(), "priv/dfm_kernels")

    if specs == [] do
      Mix.shell().info(
        "No DarkFlameMaster AOT targets found (declare @dfm_aot or config :dark_flame_master, aot: [...])."
      )
    else
      precompile_opts =
        [
          output_dir: output_dir,
          force: Keyword.get(parsed, :force, false),
          clean: Keyword.get(parsed, :clean, false),
          target_accelerator: parsed[:target_accelerator],
          target_triple: parsed[:target_triple],
          target_cpu: parsed[:target_cpu],
          target_features: parsed[:target_features],
          target_abi: parsed[:target_abi],
          cross_cc: parsed[:cross_cc]
        ]
        |> then(fn o ->
          case Keyword.fetch(parsed, :standalone_gemm) do
            {:ok, v} -> Keyword.put(o, :standalone_gemm, v)
            :error -> o
          end
        end)

      case AOT.precompile(specs, precompile_opts) do
        {:ok, summary} ->
          priv_prefix = Path.expand(Path.join(File.cwd!(), "priv")) <> "/"

          if String.starts_with?(Path.expand(output_dir), priv_prefix) do
            Mix.Project.build_structure()
          end

          Mix.shell().info(
            "DarkFlameMaster AOT: #{summary.compiled} compiled, #{summary.cached} cached in #{summary.output_dir}"
          )

          for art <- summary.artifacts do
            status = if art.cached, do: "cached", else: "built"

            Mix.shell().info(
              "  [#{status}] #{art.label} (#{art.device}) -> #{Path.basename(art.path)}"
            )
          end

        {:error, reason} ->
          Mix.raise("mix dfm.compile failed: #{inspect(reason)}")
      end
    end
  end

  # When configured as `{app, "priv/<subdir>"}` for the current Mix project before `./priv` exists,
  # write into the project's source `priv/` subdirectory so `Mix.Project.build_structure/0` can
  # symlink `_build/.../priv -> ./priv` cleanly rather than writing directly into `_build`.
  defp resolve_project_precompiled_dir(app) when is_atom(app) and not is_nil(app) do
    case Application.get_env(:dark_flame_master, :precompiled_dir) do
      {^app, rel} when is_binary(rel) ->
        if String.starts_with?(rel, "priv/") and String.trim_trailing(rel, "/") != "priv" do
          Path.join(File.cwd!(), rel)
        else
          nil
        end

      _ ->
        nil
    end
  end

  defp resolve_project_precompiled_dir(_app), do: nil
end
