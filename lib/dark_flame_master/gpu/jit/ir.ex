defmodule DarkFlameMaster.GPU.JIT.IR do
  @moduledoc false

  @supported_kinds [
    :fused_elem,
    :split_elem,
    :reduce,
    :softmax,
    :layer_norm,
    :transpose,
    :concatenate
  ]

  @enforce_keys [:kind, :inputs, :outputs]
  defstruct [
    :kind,
    :stage_id,
    :inputs,
    :outputs,
    :shape,
    :size,
    :type,
    nodes: [],
    all_nodes: %{},
    attrs: %{},
    donations: [],
    aliases: %{}
  ]

  @type kind ::
          :fused_elem
          | :split_elem
          | :reduce
          | :softmax
          | :layer_norm
          | :transpose
          | :concatenate
          | :raw

  @type t :: %__MODULE__{
          kind: kind(),
          stage_id: integer() | nil,
          inputs: [integer()],
          outputs: [integer()],
          shape: tuple() | nil,
          size: term(),
          type: tuple() | nil,
          nodes: [map()],
          all_nodes: %{optional(integer()) => map()},
          attrs: map(),
          donations: [{integer(), integer()}],
          aliases: %{optional(integer()) => {integer(), term()}}
        }

  @spec supported_kinds() :: [kind()]
  def supported_kinds, do: @supported_kinds

  @doc """
  Converts a fused graph stage tuple into a backend-neutral `IR` struct.
  """
  @spec from_stage(tuple(), map(), map()) :: {:ok, t()} | {:unsupported, term()}
  def from_stage(stage, all_nodes \\ %{}, ctx \\ %{})

  def from_stage({:raw, attrs}, all_nodes, ctx) when is_map(attrs) do
    {:ok,
     %__MODULE__{
       kind: :raw,
       stage_id: Map.get(attrs, :stage_id),
       inputs: Map.get(attrs, :inputs, []),
       outputs: Map.get(attrs, :outputs, []),
       shape: Map.get(attrs, :shape),
       size: Map.get(attrs, :size),
       type: Map.get(attrs, :type),
       nodes: Map.get(attrs, :nodes, []),
       all_nodes: all_nodes,
       attrs: attrs,
       donations: Map.get(ctx, :donations, []),
       aliases: Map.get(ctx, :aliases, %{})
     }}
  end

  def from_stage({:fused_elem, st}, all_nodes, ctx) when is_map(st) do
    out_nodes = Map.get(st, :out_nodes) || [st.out_node]

    {:ok,
     %__MODULE__{
       kind: :fused_elem,
       stage_id: Map.get(st, :id),
       inputs: Map.fetch!(st, :inputs),
       outputs: out_nodes,
       shape: Map.fetch!(st, :shape),
       size: Map.fetch!(st, :size),
       type: Map.fetch!(st, :type),
       nodes: Map.fetch!(st, :nodes),
       all_nodes: all_nodes,
       attrs: %{simd?: Map.get(st, :simd?, false)},
       donations: filter_stage_donations(ctx, out_nodes),
       aliases: Map.get(ctx, :aliases, %{})
     }}
  end

  def from_stage({:split_elem, st}, all_nodes, ctx) when is_map(st) do
    out_nodes = Map.get(st, :out_nodes) || [st.out_node]
    extra_inputs = Map.get(st, :extra_inputs, [])

    {:ok,
     %__MODULE__{
       kind: :split_elem,
       stage_id: Map.get(st, :id),
       inputs: [st.src | extra_inputs],
       outputs: out_nodes,
       shape: Map.fetch!(st, :shape),
       size: Map.fetch!(st, :size),
       type: Map.fetch!(st, :type),
       nodes: Map.fetch!(st, :nodes),
       all_nodes: all_nodes,
       attrs: %{
         src: st.src,
         src_last: st.src_last,
         dst_last: st.dst_last,
         slice_inputs: st.slice_inputs,
         extra_inputs: extra_inputs,
         simd?: Map.get(st, :simd?, false)
       },
       donations: filter_stage_donations(ctx, out_nodes),
       aliases: Map.get(ctx, :aliases, %{})
     }}
  end

  def from_stage({:reduce, st}, all_nodes, ctx) when is_map(st) do
    out_nodes = [st.out_node]

    {:ok,
     %__MODULE__{
       kind: :reduce,
       stage_id: Map.get(st, :id),
       inputs: [st.input],
       outputs: out_nodes,
       shape: Map.get(st, :out_shape),
       size: Map.get(st, :size),
       type: Map.get(st, :type),
       nodes: [],
       all_nodes: all_nodes,
       attrs: st,
       donations: filter_stage_donations(ctx, out_nodes),
       aliases: Map.get(ctx, :aliases, %{})
     }}
  end

  def from_stage({:softmax, st}, all_nodes, ctx) when is_map(st) do
    out_nodes = [st.out_node]
    inputs = Enum.reject([st.input, Map.get(st, :mask)], &is_nil/1)

    {:ok,
     %__MODULE__{
       kind: :softmax,
       stage_id: Map.get(st, :id),
       inputs: inputs,
       outputs: out_nodes,
       shape: Map.get(st, :out_shape) || Map.get(st, :shape),
       size: Map.get(st, :size),
       type: Map.get(st, :type),
       nodes: [],
       all_nodes: all_nodes,
       attrs: st,
       donations: filter_stage_donations(ctx, out_nodes),
       aliases: Map.get(ctx, :aliases, %{})
     }}
  end

  def from_stage({:layer_norm, st}, all_nodes, ctx) when is_map(st) do
    out_nodes = [st.out_node]
    inputs = Enum.reject([st.input, Map.get(st, :gamma), Map.get(st, :beta)], &is_nil/1)

    {:ok,
     %__MODULE__{
       kind: :layer_norm,
       stage_id: Map.get(st, :id),
       inputs: inputs,
       outputs: out_nodes,
       shape: Map.get(st, :out_shape) || Map.get(st, :shape),
       size: Map.get(st, :size),
       type: Map.get(st, :type),
       nodes: [],
       all_nodes: all_nodes,
       attrs: st,
       donations: filter_stage_donations(ctx, out_nodes),
       aliases: Map.get(ctx, :aliases, %{})
     }}
  end

  def from_stage({:transpose, st}, all_nodes, ctx) when is_map(st) do
    out_nodes = [st.out_node]

    {:ok,
     %__MODULE__{
       kind: :transpose,
       stage_id: Map.get(st, :id),
       inputs: [st.input],
       outputs: out_nodes,
       shape: Map.get(st, :out_shape),
       size: Map.get(st, :size),
       type: Map.get(st, :type),
       nodes: [],
       all_nodes: all_nodes,
       attrs: st,
       donations: filter_stage_donations(ctx, out_nodes),
       aliases: Map.get(ctx, :aliases, %{})
     }}
  end

  def from_stage({:concatenate, st}, all_nodes, ctx) when is_map(st) do
    out_nodes = [st.out_node]

    input_ids =
      st
      |> Map.get(:inputs, [])
      |> Enum.map(fn
        %{id: id} -> id
        id when is_integer(id) -> id
      end)

    {:ok,
     %__MODULE__{
       kind: :concatenate,
       stage_id: Map.get(st, :id),
       inputs: input_ids,
       outputs: out_nodes,
       shape: Map.get(st, :out_shape),
       size: Map.get(st, :size),
       type: Map.get(st, :type),
       nodes: [],
       all_nodes: all_nodes,
       attrs: st,
       donations: filter_stage_donations(ctx, out_nodes),
       aliases: Map.get(ctx, :aliases, %{})
     }}
  end

  def from_stage({kind, _st}, _all_nodes, _ctx) do
    {:unsupported, {:unsupported_stage_kind, kind}}
  end

  def from_stage(other, _all_nodes, _ctx) do
    {:unsupported, {:invalid_stage, other}}
  end

  defp filter_stage_donations(ctx, out_nodes) when is_map(ctx) do
    case Map.get(ctx, :donations, []) do
      pairs when is_list(pairs) ->
        out_set = MapSet.new(out_nodes)

        Enum.filter(pairs, fn
          {_in_id, out_id} -> MapSet.member?(out_set, out_id)
          _ -> false
        end)

      _ ->
        []
    end
  end
end
