defmodule DarkFlameMaster.Codegen do
  @moduledoc false

  alias DarkFlameMaster.Graph
  alias DarkFlameMaster.Codegen.{CPU, GPU}

  @spec generate(Graph.t(), keyword()) :: String.t()
  def generate(graph, opts \\ [])
  def generate(%Graph{target: :cpu} = graph, opts), do: CPU.generate(graph, opts)
  def generate(%Graph{target: :gpu} = graph, opts), do: GPU.generate(graph, opts)

  def generate(%Graph{target: other}, _opts) do
    raise ArgumentError,
          "unsupported DarkFlameMaster device #{inspect(other)}; expected :cpu or :gpu"
  end
end
