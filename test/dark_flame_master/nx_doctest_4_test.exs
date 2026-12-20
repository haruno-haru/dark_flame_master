defmodule DarkFlameMaster.NxDoctest4Test do
  @moduledoc """
  Shard 4 of 4 running `Nx`'s official doctest suite against `DarkFlameMaster.Backend`
  (Mojo CPU) and `DarkFlameMaster` (`Nx.Defn.Compiler`).
  """

  use DarkFlameMaster.NxDoctestCase, shard: 4, shards: 4
end
