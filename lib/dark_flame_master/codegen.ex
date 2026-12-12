defmodule DarkFlameMaster.Codegen do
  @moduledoc """
  Dispatches `DarkFlameMaster.Graph` code generation to the target Mojo 1.2 backend
  (`:cpu` SIMD or `:gpu` Metal/CUDA/ROCm).
  """

  alias DarkFlameMaster.Graph
  alias DarkFlameMaster.Codegen.{CPU, GPU}

  @spec generate(Graph.t()) :: String.t()
  def generate(%Graph{target: :cpu} = graph), do: CPU.generate(graph)
  def generate(%Graph{target: :gpu} = graph), do: GPU.generate(graph)

  def generate(%Graph{target: other}) do
    raise ArgumentError,
          "unsupported DarkFlameMaster target #{inspect(other)}; expected :cpu or :gpu"
  end
end
