defmodule DarkFlameMaster.Application do
  @moduledoc false
  use Application

  @cache_table :dark_flame_master_kernel_cache

  def cache_table, do: @cache_table

  @impl true
  def start(_type, _args) do
    :ets.new(@cache_table, [:named_table, :public, :set, read_concurrency: true])

    children = [
      DarkFlameMaster.Coordinator
    ]

    Supervisor.start_link(children, strategy: :one_for_one, name: DarkFlameMaster.Supervisor)
  end
end
