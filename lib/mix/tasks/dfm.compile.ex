defmodule Mix.Tasks.Dfm.Compile do
  @shortdoc "Precompiles DarkFlameMaster Mojo kernels into priv/dfm_kernels"

  @moduledoc """
  Precompiles declared `DarkFlameMaster` `Nx.defn` graphs and standalone `~MOJO` kernels into
  a self-contained, portable artifact directory (default: `priv/dfm_kernels`) containing
  relative-rpath shared libraries, Mojo runtime libraries, and `manifest.etf`.

  Discovers all `@dfm_aot` entries from modules in the current Mix project plus any entries
  configured under `config :dark_flame_master, aot: [...]`.

  ## Command-Line Options

    * `--out PATH` - override output directory (defaults to configured `:precompiled_dir` or `priv/dfm_kernels`)
    * `--target-accelerator ARCH` - pass explicit `--target-accelerator ARCH` to `mojo build`
    * `--force` - recompile all targets even when already present in the output directory
    * `--clean` - remove the output directory before compiling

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
    force: :boolean,
    clean: :boolean
  ]

  @impl Mix.Task
  def run(argv), do: run(argv, [])

  @doc false
  def run(argv, opts) when is_list(opts) do
    {parsed, _rest, invalid} = OptionParser.parse(argv, strict: @switches)

    if invalid != [] do
      Mix.raise("invalid options for mix dfm.compile: #{inspect(invalid)}")
    end

    Mix.Task.run("app.start")

    app = Mix.Project.config()[:app]
    specs = AOT.discover_specs(app, opts)

    output_dir =
      parsed[:out] ||
        Toolchain.precompiled_dir() ||
        Path.join(File.cwd!(), "priv/dfm_kernels")

    if specs == [] do
      Mix.shell().info(
        "No DarkFlameMaster AOT targets found (declare @dfm_aot or config :dark_flame_master, aot: [...])."
      )
    else
      opts = [
        output_dir: output_dir,
        force: Keyword.get(parsed, :force, false),
        clean: Keyword.get(parsed, :clean, false),
        target_accelerator: parsed[:target_accelerator]
      ]

      case AOT.precompile(specs, opts) do
        {:ok, summary} ->
          if Path.expand(output_dir) == Path.expand(Path.join(File.cwd!(), "priv/dfm_kernels")) do
            Mix.Project.build_structure()
          end

          Mix.shell().info(
            "DarkFlameMaster AOT: #{summary.compiled} compiled, #{summary.cached} cached in #{summary.output_dir}"
          )

          for art <- summary.artifacts do
            status = if art.cached, do: "cached", else: "built"

            Mix.shell().info(
              "  [#{status}] #{art.label} (#{art.target}) -> #{Path.basename(art.path)}"
            )
          end

        {:error, reason} ->
          Mix.raise("mix dfm.compile failed: #{inspect(reason)}")
      end
    end
  end
end
