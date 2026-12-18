defmodule DarkFlameMasterFormal.MixProject do
  use Mix.Project

  def project do
    [
      app: :dark_flame_master_formal,
      version: "0.1.0",
      elixir: "~> 1.18",
      start_permanent: false,
      deps: deps()
    ]
  end

  def application do
    [
      extra_applications: [:logger]
    ]
  end

  defp deps do
    [
      {:dark_flame_master, path: ".."},
      {:lynx, "~> 0.4.0"}
    ]
  end
end
