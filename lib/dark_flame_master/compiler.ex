defmodule DarkFlameMaster.Compiler do
  @moduledoc false

  @behaviour Nx.Defn.Compiler

  alias DarkFlameMaster.{Backend, Dynamic}

  @impl true
  def __partitions_options__(opts) do
    List.duplicate(opts, Keyword.get(opts, :max_concurrency, 1))
  end

  @impl true
  def __to_backend__(opts) do
    norm = Dynamic.normalize_opts!(opts, allow_nx_opts?: true)

    case {Keyword.fetch!(norm, :device), Keyword.fetch!(norm, :output_backend)} do
      {_, Nx.BinaryBackend} -> {Nx.BinaryBackend, []}
      {:gpu, _} -> {Backend, [device: :gpu, device_id: Keyword.fetch!(norm, :device_id)]}
      {:cpu, Backend} -> {Backend, [device: :cpu]}
      {:cpu, :auto} -> {Nx.BinaryBackend, []}
    end
  end

  @impl true
  def __jit__(key, vars, fun, args_list, opts) do
    __compile__(key, vars, fun, opts).(args_list)
  end

  @impl true
  def __compile__(key, vars, fun, opts) do
    plan = Dynamic.fetch_or_compile_defn_plan(key, vars, fun, opts)
    runtime_hooks = Keyword.get(opts, :hooks, %{})

    fn args_list ->
      Enum.map(args_list, fn lazy_params ->
        Dynamic.execute_lazy_params(plan, lazy_params, runtime_hooks)
      end)
    end
  end
end
