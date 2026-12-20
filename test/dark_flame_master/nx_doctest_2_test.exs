defmodule DarkFlameMaster.NxDoctest2Test do
  @moduledoc """
  Shard 2 of 4 running `Nx`'s official doctest suite against `DarkFlameMaster.Backend`
  (Mojo CPU) and `DarkFlameMaster` (`Nx.Defn.Compiler`).
  """

  use DarkFlameMaster.NxDoctestCase, shard: 2, shards: 4
end
