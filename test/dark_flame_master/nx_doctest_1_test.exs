defmodule DarkFlameMaster.NxDoctest1Test do
  @moduledoc """
  Shard 1 of 4 running `Nx`'s official doctest suite against `DarkFlameMaster.Backend`
  (Mojo CPU) and `DarkFlameMaster` (`Nx.Defn.Compiler`).
  """

  use DarkFlameMaster.NxDoctestCase, shard: 1, shards: 4
end
