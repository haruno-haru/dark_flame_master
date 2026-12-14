defmodule DarkFlameMaster.MixProject do
  use Mix.Project

  def project do
    [
      app: :dark_flame_master,
      version: "0.1.0",
      elixir: "~> 1.17",
      elixirc_paths: elixirc_paths(Mix.env()),
      start_permanent: Mix.env() == :prod,
      description: "An AOT Mojo compiler and Nx.Defn.Compiler for Elixir.",
      source_url: "https://github.com/haruno-haru/dark_flame_master",
      homepage_url: "https://github.com/haruno-haru/dark_flame_master",
      docs: docs(),
      compilers: [:elixir_make] ++ Mix.compilers(),
      make_targets: ["all"],
      make_clean: ["clean"],
      make_precompiler: {:nif, CCPrecompiler},
      make_precompiler_url: "https://github.com/haruno-haru/dark_flame_master/releases/download/v0.1.0/@{artefact_filename}",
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
      deps: deps()
    ]
  end

  # Run "mix help compile.app" to learn about applications.
  def application do
    [
      extra_applications: [:logger, :crypto],
      mod: {DarkFlameMaster.Application, []}
    ]
  end

  # Run "mix help deps" to learn about dependencies.
  defp elixirc_paths(:test), do: ["lib", "test/support"]
  defp elixirc_paths(_), do: ["lib"]

  defp force_build? do
    System.get_env("DFM_BUILD") in ["1", "true"] or
      not File.exists?(Path.join(__DIR__, "checksum.exs"))
  end

  defp package do
    [
      licenses: ["Apache-2.0"],
      files: [
        "lib",
        "c_src/dfm_nif.c",
        "Makefile",
        "mix.exs",
        "README.md",
        "BENCHMARKS.md",
        "CHANGELOG.md",
        "LICENSE",
        "checksum.exs"
      ],
      links: %{
        "GitHub" => "https://github.com/haruno-haru/dark_flame_master",
        "Changelog" => "https://github.com/haruno-haru/dark_flame_master/blob/main/CHANGELOG.md"
      }
    ]
  end

  defp docs do
    [
      main: "readme",
      source_ref: "v0.1.0",
      source_url: "https://github.com/haruno-haru/dark_flame_master",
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
          DarkFlameMaster.Compiler,
          DarkFlameMaster.Dynamic,
          DarkFlameMaster.DynamicTemplate,
          DarkFlameMaster.Quantization,
          DarkFlameMaster.QuantizedWeight
        ],
        "GPU & Runtime": [
          DarkFlameMaster.GPU,
          DarkFlameMaster.GPU.OutOfMemoryError,
          DarkFlameMaster.Kernel,
          DarkFlameMaster.NIF
        ],
        "Custom Mojo & AOT": [
          DarkFlameMaster.Sigil,
          DarkFlameMaster.Mojo,
          DarkFlameMaster.CustomKernel,
          DarkFlameMaster.AOT,
          DarkFlameMaster.Toolchain,
          Mix.Tasks.Dfm.Compile
        ],
        "IR & Codegen": [
          DarkFlameMaster.Graph,
          DarkFlameMaster.SymDim,
          DarkFlameMaster.Types,
          DarkFlameMaster.Codegen,
          DarkFlameMaster.Codegen.CPU,
          DarkFlameMaster.Codegen.GPU,
          DarkFlameMaster.Codegen.Ops
        ]
      ]
    ]
  end

  defp deps do
    [
      {:nx, "~> 1.1"},
      {:elixir_make, "~> 0.10", runtime: false},
      {:cc_precompiler, "~> 0.1.11", runtime: false},
      {:ex_doc, ">= 0.0.0", only: :dev, runtime: false}
    ]
  end
end
