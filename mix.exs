defmodule DarkFlameMaster.MixProject do
  use Mix.Project

  @version "0.2.1"

  def project do
    [
      app: :dark_flame_master,
      version: @version,
      elixir: "~> 1.17",
      elixirc_paths: elixirc_paths(Mix.env()),
      start_permanent: Mix.env() == :prod,
      description: "Native GPU/CPU tensor compiler and Nx.Defn.Compiler for Elixir.",
      source_url: "https://github.com/haruno-haru/dark_flame_master",
      homepage_url: "https://github.com/haruno-haru/dark_flame_master",
      docs: docs(),
      compilers: [:elixir_make] ++ Mix.compilers(),
      make_targets: ["all"],
      make_clean: ["clean"],
      make_precompiler: {:nif, CCPrecompiler},
      make_precompiler_url:
        "https://github.com/haruno-haru/dark_flame_master/releases/download/v#{@version}/@{artefact_filename}",
      make_precompiler_filename: "dfm_nif",
      make_precompiler_priv_paths: ["dfm_nif.*"],
      make_precompiler_nif_versions: [versions: ["2.16"]],
      make_force_build: force_build?(),
      cc_precompiler: [
        cleanup: "clean",
        compilers: %{
          {:unix, :linux} => %{
            "x86_64-linux-gnu" => "x86_64-linux-gnu-",
            "aarch64-linux-gnu" => "aarch64-linux-gnu-"
          },
          {:unix, :darwin} => %{
            "aarch64-apple-darwin" =>
              {"gcc", "g++", "<%= cc %> -arch arm64", "<%= cxx %> -arch arm64"}
          }
        }
      ],
      package: package(),
      deps: deps(),
      aliases: [formal: ["cmd --cd formal mix test"]]
    ]
  end

  def application do
    [
      extra_applications: [:logger, :crypto],
      mod: {DarkFlameMaster.Application, []}
    ]
  end

  defp elixirc_paths(:test), do: ["lib", "test/support"]
  defp elixirc_paths(_), do: ["lib"]

  defp force_build? do
    System.get_env("DFM_BUILD") in ["1", "true"] or
      not File.exists?(Path.join(__DIR__, "checksum.exs"))
  end

  defp package do
    [
      name: "dark_flame_master",
      licenses: ["Apache-2.0"],
      files: ~w(
        lib
        c_src
        Makefile
        mix.exs
        README.md
        BENCHMARKS.md
        CHANGELOG.md
        LICENSE
        checksum.exs
      ),
      links: %{
        "GitHub" => "https://github.com/haruno-haru/dark_flame_master",
        "Changelog" => "https://github.com/haruno-haru/dark_flame_master/blob/main/CHANGELOG.md"
      }
    ]
  end

  defp docs do
    [
      main: "readme",
      source_ref: "v#{@version}",
      source_url: "https://github.com/haruno-haru/dark_flame_master",
      assets: %{"benchmarks/results" => "benchmarks/results"},
      extras: [
        "README.md": [title: "Overview"],
        "BENCHMARKS.md": [title: "Benchmarks"],
        "CHANGELOG.md": [title: "Changelog"],
        LICENSE: [title: "License"]
      ],
      groups_for_modules: [
        "Core API": [
          DarkFlameMaster,
          DarkFlameMaster.Backend,
          DarkFlameMaster.DLPack,
          DarkFlameMaster.Quantization,
          DarkFlameMaster.QuantizedWeight
        ],
        "GPU & Runtime": [
          DarkFlameMaster.GPU,
          DarkFlameMaster.GPU.OutOfMemoryError
        ],
        "Mix Tasks & Optional Mojo Interop": [
          Mix.Tasks.Dfm.Compile,
          Mix.Tasks.Dfm.Cache.Prune,
          Mix.Tasks.Dfm.Doctor,
          DarkFlameMaster.Sigil,
          DarkFlameMaster.Mojo
        ]
      ]
    ]
  end

  defp deps do
    [
      {:nx, "~> 1.1"},
      {:silico_cpu, "~> 0.1.2"},
      {:silico_gpu, "~> 0.1.1"},
      {:elixir_make, "~> 0.10", runtime: false},
      {:cc_precompiler, "~> 0.1.11", runtime: false},
      {:ex_doc, ">= 0.0.0", only: :dev, runtime: false}
    ]
  end
end
