defmodule DarkFlameMaster.DynamicTemplate do
  @moduledoc """
  Describes a tensor argument template with one or more runtime dynamic dimensions (e.g.
  `DarkFlameMaster.dyn({{:dyn, :seq}, 2048}, :f32)`) for semi-dynamic compilation via
  `DarkFlameMaster.compile/3`.

  Dynamic templates can be placed anywhere inside nested `Nx.Container` argument structures
  (lists, tuples, maps, structs) alongside concrete `%Nx.Tensor{}` weights or static
  `Nx.template/2` tensors.
  """

  @enforce_keys [:shape, :type]
  defstruct [:shape, :type, names: nil]

  @type axis :: pos_integer() | {:dyn, atom()}
  @type t :: %__MODULE__{
          shape: tuple(),
          type: DarkFlameMaster.Types.nx_type(),
          names: [atom() | nil] | nil
        }

  @doc """
  Creates a dynamic tensor template.

  ## Examples

      DarkFlameMaster.dyn({{:dyn, :seq}, 2048}, :f32)
      DarkFlameMaster.dyn({{:dyn, :batch}, {:dyn, :seq}, 16, 128}, :f32)
  """
  @spec new(tuple(), term(), keyword()) :: t()
  def new(shape, type, opts \\ []) when is_tuple(shape) and is_list(opts) do
    nx_type = Nx.Type.normalize!(type)
    axes = Tuple.to_list(shape)

    Enum.each(axes, fn
      d when is_integer(d) and d >= 1 ->
        :ok

      {:dyn, name} when is_atom(name) ->
        :ok

      other ->
        raise ArgumentError,
              "invalid axis in dynamic template #{inspect(shape)}: expected positive integer or {:dyn, atom}, got #{inspect(other)}"
    end)

    names = Keyword.get(opts, :names)

    if names != nil and length(names) != tuple_size(shape) do
      raise ArgumentError,
            "expected :names length #{tuple_size(shape)}, got #{length(names)}"
    end

    %__MODULE__{shape: shape, type: nx_type, names: names}
  end

  @doc "Instantiates a concrete `Nx.template/2` by substituting symbol names from `bindings`."
  @spec instantiate(t(), %{optional(atom()) => pos_integer()}) :: Nx.Tensor.t()
  def instantiate(%__MODULE__{shape: shape, type: type, names: names}, bindings) do
    concrete_shape =
      shape
      |> Tuple.to_list()
      |> Enum.map(fn
        {:dyn, name} -> Map.fetch!(bindings, name)
        d when is_integer(d) -> d
      end)
      |> List.to_tuple()

    opts = if names, do: [names: names], else: []
    Nx.template(concrete_shape, type, opts)
  end

  @doc "Converts a dynamic template's shape into a symbolic `SymDim` shape tuple using `sym_index`."
  @spec to_sym_shape(t(), %{optional(atom()) => non_neg_integer()}) :: tuple()
  def to_sym_shape(%__MODULE__{shape: shape}, sym_index) do
    shape
    |> Tuple.to_list()
    |> Enum.map(fn
      {:dyn, name} -> DarkFlameMaster.SymDim.sym(Map.fetch!(sym_index, name))
      d when is_integer(d) -> d
    end)
    |> List.to_tuple()
  end
end
