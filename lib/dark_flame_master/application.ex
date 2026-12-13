defmodule DarkFlameMaster.Application do
  @moduledoc false
  use Application

  @impl true
  def start(_type, _args) do
    children = [
      DarkFlameMaster.Coordinator
    ]

    Supervisor.start_link(children, strategy: :one_for_one, name: DarkFlameMaster.Supervisor)
  end
end
