defmodule DarkFlameMaster.TestSupport.ScaledWeight do
  @moduledoc false
  @enforce_keys [:weight, :scale]
  defstruct [:weight, :scale]
end

defimpl Nx.Container, for: DarkFlameMaster.TestSupport.ScaledWeight do
  alias DarkFlameMaster.TestSupport.ScaledWeight

  def traverse(%ScaledWeight{weight: w} = s, acc, fun) do
    {w, acc} = fun.(w, acc)
    {%{s | weight: w}, acc}
  end

  def reduce(%ScaledWeight{weight: w}, acc, fun), do: fun.(w, acc)

  def serialize(%ScaledWeight{weight: w, scale: scale}) do
    {ScaledWeight, [weight: w], %{scale: scale}}
  end

  def deserialize([weight: w], %{scale: scale}) do
    %ScaledWeight{weight: w, scale: scale}
  end
end

defmodule DarkFlameMaster.TestSupport.LazyOnlyTensor do
  @moduledoc false
  @enforce_keys [:tensor]
  defstruct [:tensor]
end

defimpl Nx.LazyContainer, for: DarkFlameMaster.TestSupport.LazyOnlyTensor do
  alias DarkFlameMaster.TestSupport.LazyOnlyTensor

  def traverse(%LazyOnlyTensor{tensor: t}, acc, fun) do
    fun.(Nx.to_template(t), fn -> t end, acc)
  end
end
