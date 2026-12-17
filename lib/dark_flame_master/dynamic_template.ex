defmodule DarkFlameMaster.DynamicTemplate do
  @moduledoc false

  @enforce_keys [:shape, :type]
  defstruct [:shape, :type, names: nil]

  @type axis :: pos_integer() | atom()
  @type t :: %__MODULE__{
          shape: tuple(),
          type: DarkFlameMaster.Types.nx_type(),
          names: [atom() | nil] | nil
        }

  @spec new(tuple(), term(), keyword()) :: t()
  def new(shape, type, opts \\ []) when is_tuple(shape) and is_list(opts) do
    opts = Keyword.validate!(opts, names: nil)
    nx_type = Nx.Type.normalize!(type)
    axes = Tuple.to_list(shape)

    Enum.each(axes, fn
      d when is_integer(d) and d >= 1 ->
        :ok

      name when is_atom(name) and name not in [nil, true, false] ->
        :ok

      other ->
        raise ArgumentError,
              "invalid axis in dynamic template #{inspect(shape)}: expected a positive integer or atom symbol name (e.g. {:seq, 2048}), got #{inspect(other)}"
    end)

    names = Keyword.get(opts, :names)

    if names != nil and length(names) != tuple_size(shape) do
      raise ArgumentError,
            "expected :names length #{tuple_size(shape)}, got #{length(names)}"
    end

    %__MODULE__{shape: shape, type: nx_type, names: names}
  end

  @spec instantiate(t(), %{optional(atom()) => pos_integer()}) :: Nx.Tensor.t()
  def instantiate(%__MODULE__{shape: shape, type: type, names: names}, bindings) do
    concrete_shape =
      shape
      |> Tuple.to_list()
      |> Enum.map(fn
        name when is_atom(name) -> Map.fetch!(bindings, name)
        d when is_integer(d) -> d
      end)
      |> List.to_tuple()

    opts = if names, do: [names: names], else: []
    Nx.template(concrete_shape, type, opts)
  end
end
