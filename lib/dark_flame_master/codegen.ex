defmodule DarkFlameMaster.Codegen do
  @moduledoc false

  alias DarkFlameMaster.Graph
  alias DarkFlameMaster.Codegen.{CPU, GPU}

  @spec generate(Graph.t(), keyword()) :: String.t()
  def generate(graph, opts \\ [])

  def generate(%Graph{target: target} = graph, opts) when target in [:cpu, :gpu] do
    if Graph.has_host_callbacks?(graph) do
      raise ArgumentError,
            "cannot generate standalone Mojo source for a graph containing Elixir host callbacks " <>
              "(io_call / print_value / runtime_call); execute via Nx.Defn.jit/compile or DarkFlameMaster.jit/compile"
    end

    case target do
      :cpu -> CPU.generate(graph, opts)
      :gpu -> GPU.generate(graph, opts)
    end
  end

  def generate(%Graph{target: other}, _opts) do
    raise ArgumentError,
          "unsupported DarkFlameMaster device #{inspect(other)}; expected :cpu or :gpu"
  end
end
