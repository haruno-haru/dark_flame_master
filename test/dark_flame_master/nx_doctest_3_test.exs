defmodule DarkFlameMaster.NxDoctest3Test do
  @moduledoc """
  Shard 3 of 4 running `Nx`'s official doctest suite against `DarkFlameMaster.Backend`
  (Mojo CPU) and `DarkFlameMaster` (`Nx.Defn.Compiler`).
  """

  use DarkFlameMaster.NxDoctestCase, shard: 3, shards: 4
end
