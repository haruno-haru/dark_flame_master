defmodule DarkFlameMaster.Speculative.VerifyTree do
  @moduledoc """
  Model-agnostic speculative verification tree representation (`1 <= M <= 32` nodes).

  Nodes are stored in topological order with root index `0` (`parents[0] == -1`) and
  `0 <= parents[i] < i` for every draft node `i >= 1`. Each node `i` carries:

    * `tokens[i]` - token identifier at node `i` (`tokens[0]` is the already-committed root)
    * `parents[i]` - parent node index (`-1` for root)
    * `depths[i]` - distance from root (`depths[0] == 0`)
    * `tree_mask[i]` - 32-bit unsigned ancestor bitmask where bit `j` is `1` iff
      node `j` is an ancestor of or equal to node `i`
    * `children[i]` - list of direct child node indices in ascending index order

  The tensor conversion helpers emit the exact layouts expected by tree-aware
  attention, recurrence, and KV-compaction primitives:

    * `to_pos_and_depths/3` -> `{1 + M}` `[base_pos | depths]` (`:s32` by default)
    * `to_tree_mask_tensor/1` -> `{M}` `:u32` ancestor bitmasks
    * `to_parents_tensor/1` -> `{M}` `:s32` parent indices
    * `to_path_tensor/2` -> `{A}` (or `{pad_to}` with `-1` tail sentinel) `:s32` path indices
  """

  import Bitwise, only: [band: 2, bor: 2, bsl: 2, bsr: 2]

  @max_nodes 32
  @s32_max 0x7FFFFFFF
  @u32_max 0xFFFFFFFF

  @enforce_keys [:tokens, :parents, :depths, :tree_mask, :children, :size, :max_depth]
  defstruct [:tokens, :parents, :depths, :tree_mask, :children, :size, :max_depth]

  @type t :: %__MODULE__{
          tokens: [non_neg_integer()],
          parents: [integer()],
          depths: [non_neg_integer()],
          tree_mask: [non_neg_integer()],
          children: %{optional(non_neg_integer()) => [non_neg_integer()]},
          size: pos_integer(),
          max_depth: non_neg_integer()
        }

  @doc """
  Returns the maximum supported node count (`32`), matching 32-bit ancestor masks.
  """
  @spec max_nodes() :: pos_integer()
  def max_nodes, do: @max_nodes

  @doc """
  Constructs a linear-chain verification tree from a root token and zero or more
  draft continuation tokens (`1 + length(draft_tokens) <= 32`).
  """
  @spec from_chain(non_neg_integer(), [non_neg_integer()]) :: t()
  def from_chain(root_token, draft_tokens \\ [])

  def from_chain(root_token, draft_tokens)
      when is_integer(root_token) and root_token >= 0 and is_list(draft_tokens) do
    tokens = [root_token | draft_tokens]
    size = length(tokens)

    if size > @max_nodes do
      raise ArgumentError,
            "VerifyTree.from_chain/2 supports at most #{@max_nodes} nodes, got #{size}"
    end

    validate_tokens!(tokens, "VerifyTree.from_chain/2")

    parents =
      case size do
        1 -> [-1]
        _ -> [-1 | Enum.to_list(0..(size - 2))]
      end

    depths = Enum.to_list(0..(size - 1))
    tree_mask = for i <- 0..(size - 1), do: bsl(1, i + 1) - 1

    children =
      for i <- 0..(size - 1), into: %{} do
        {i, if(i + 1 < size, do: [i + 1], else: [])}
      end

    %__MODULE__{
      tokens: tokens,
      parents: parents,
      depths: depths,
      tree_mask: tree_mask,
      children: children,
      size: size,
      max_depth: size - 1
    }
  end

  def from_chain(root_token, draft_tokens) do
    raise ArgumentError,
          "VerifyTree.from_chain/2 requires a non-negative integer root_token and a list of draft_tokens, got #{inspect(root_token)} and #{inspect(draft_tokens)}"
  end

  @doc """
  Constructs a general verification tree from parallel `tokens` and `parents` lists.

  Validates:

    * `1 <= M <= 32` with `length(tokens) == length(parents)`
    * every token is a non-negative integer
    * `parents[0] == -1`
    * topological ordering `0 <= parents[i] < i` for every `i >= 1`
  """
  @spec new([non_neg_integer()], [integer()]) :: t()
  def new(tokens, parents) when is_list(tokens) and is_list(parents) do
    size = length(tokens)

    if size < 1 or size > @max_nodes do
      raise ArgumentError,
            "VerifyTree.new/2 requires 1..#{@max_nodes} nodes, got #{size}"
    end

    if length(parents) != size do
      raise ArgumentError,
            "VerifyTree.new/2 requires tokens and parents of equal length, got #{size} and #{length(parents)}"
    end

    validate_tokens!(tokens, "VerifyTree.new/2")

    [root_parent | rest_parents] = parents

    if root_parent != -1 do
      raise ArgumentError,
            "VerifyTree.new/2 requires parents[0] == -1, got #{inspect(root_parent)}"
    end

    empty_children = for i <- 0..(size - 1), into: %{}, do: {i, []}

    {depths_map, masks_map, children_rev, max_depth} =
      rest_parents
      |> Enum.with_index(1)
      |> Enum.reduce({%{0 => 0}, %{0 => 1}, empty_children, 0}, fn {parent, idx},
                                                                   {d_acc, m_acc, c_acc, max_d} ->
        unless is_integer(parent) and parent >= 0 and parent < idx do
          raise ArgumentError,
                "VerifyTree.new/2 requires topological parents[#{idx}] in 0..#{idx - 1}, got #{inspect(parent)}"
        end

        depth = Map.fetch!(d_acc, parent) + 1
        mask = bor(Map.fetch!(m_acc, parent), bsl(1, idx))
        c_next = Map.update!(c_acc, parent, fn kids -> [idx | kids] end)

        {
          Map.put(d_acc, idx, depth),
          Map.put(m_acc, idx, mask),
          c_next,
          max(max_d, depth)
        }
      end)

    depths = for i <- 0..(size - 1), do: Map.fetch!(depths_map, i)
    tree_mask = for i <- 0..(size - 1), do: Map.fetch!(masks_map, i)

    children =
      for i <- 0..(size - 1), into: %{} do
        {i, Enum.reverse(Map.fetch!(children_rev, i))}
      end

    %__MODULE__{
      tokens: tokens,
      parents: parents,
      depths: depths,
      tree_mask: tree_mask,
      children: children,
      size: size,
      max_depth: max_depth
    }
  end

  def new(tokens, parents) do
    raise ArgumentError,
          "VerifyTree.new/2 requires list arguments for tokens and parents, got #{inspect(tokens)} and #{inspect(parents)}"
  end

  @doc """
  Returns the root-to-node index path `[0, ..., node_idx]` for a node in `tree`.
  """
  @spec ancestors(t(), non_neg_integer()) :: [non_neg_integer()]
  def ancestors(%__MODULE__{size: size, parents: parents}, node_idx)
      when is_integer(node_idx) and node_idx >= 0 and node_idx < size do
    parents_tuple = List.to_tuple(parents)
    walk_ancestors(parents_tuple, node_idx, [])
  end

  def ancestors(%__MODULE__{size: size}, node_idx) do
    raise ArgumentError,
          "VerifyTree.ancestors/2 node_idx must be in 0..#{size - 1}, got #{inspect(node_idx)}"
  end

  @doc """
  Returns the token list corresponding to an index path in `tree`.
  """
  @spec path_tokens(t(), [non_neg_integer()]) :: [non_neg_integer()]
  def path_tokens(%__MODULE__{size: size, tokens: tokens}, path) when is_list(path) do
    tokens_tuple = List.to_tuple(tokens)

    Enum.map(path, fn idx ->
      unless is_integer(idx) and idx >= 0 and idx < size do
        raise ArgumentError,
              "VerifyTree.path_tokens/2 index must be in 0..#{size - 1}, got #{inspect(idx)}"
      end

      elem(tokens_tuple, idx)
    end)
  end

  @doc """
  Builds the `{1 + M}` packed `[base_pos | depths]` tensor (`:s32` by default).

  Supported integer types: `:s32`, `:s64`, `:u32`, `:u64`.
  """
  @spec to_pos_and_depths(t(), non_neg_integer(), Nx.Type.t() | atom()) :: Nx.Tensor.t()
  def to_pos_and_depths(%__MODULE__{} = tree, base_pos, type \\ :s32) do
    unless is_integer(base_pos) and base_pos >= 0 do
      raise ArgumentError,
            "VerifyTree.to_pos_and_depths/3 requires a non-negative integer base_pos, got #{inspect(base_pos)}"
    end

    norm_type = normalize_pos_type!(type)
    max_pos = base_pos + tree.max_depth

    case norm_type do
      {:s, 32} when max_pos > @s32_max ->
        raise ArgumentError,
              "VerifyTree.to_pos_and_depths/3 base_pos + max_depth (#{max_pos}) exceeds :s32 range"

      {:u, 32} when max_pos > @u32_max ->
        raise ArgumentError,
              "VerifyTree.to_pos_and_depths/3 base_pos + max_depth (#{max_pos}) exceeds :u32 range"

      _ ->
        :ok
    end

    Nx.tensor([base_pos | tree.depths], type: norm_type)
  end

  @doc """
  Builds the `{M}` `:u32` ancestor bitmask tensor.
  """
  @spec to_tree_mask_tensor(t()) :: Nx.Tensor.t()
  def to_tree_mask_tensor(%__MODULE__{tree_mask: tree_mask}) do
    Nx.tensor(tree_mask, type: :u32)
  end

  @doc """
  Builds the `{M}` `:s32` parent index tensor (`-1` for root).
  """
  @spec to_parents_tensor(t()) :: Nx.Tensor.t()
  def to_parents_tensor(%__MODULE__{parents: parents}) do
    Nx.tensor(parents, type: :s32)
  end

  @doc """
  Builds the `{M}` token tensor (`:s32` by default).
  """
  @spec to_tokens_tensor(t(), Nx.Type.t() | atom()) :: Nx.Tensor.t()
  def to_tokens_tensor(%__MODULE__{tokens: tokens}, type \\ :s32) do
    norm_type = normalize_pos_type!(type)
    Nx.tensor(tokens, type: norm_type)
  end

  @doc """
  Builds the `{A}` `:s32` tensor of accepted node indices (`0..M-1`).

  When `pad_to` is provided as an integer `>= length(accept_path)`, pads the
  tail with `-1` sentinels to produce a static `{pad_to}` `:s32` tensor.
  """
  @spec to_path_tensor([non_neg_integer()], pos_integer() | nil) :: Nx.Tensor.t()
  def to_path_tensor(accept_path, pad_to \\ nil)

  def to_path_tensor(accept_path, pad_to) when is_list(accept_path) do
    len = length(accept_path)

    if len == 0 do
      raise ArgumentError,
            "VerifyTree.to_path_tensor/2 requires a non-empty accept_path"
    end

    Enum.each(accept_path, fn idx ->
      unless is_integer(idx) and idx >= 0 and idx < @max_nodes do
        raise ArgumentError,
              "VerifyTree.to_path_tensor/2 requires node indices in 0..#{@max_nodes - 1}, got #{inspect(idx)}"
      end
    end)

    padded =
      case pad_to do
        nil ->
          accept_path

        n when is_integer(n) and n >= len and n <= @max_nodes ->
          accept_path ++ List.duplicate(-1, n - len)

        n ->
          raise ArgumentError,
                "VerifyTree.to_path_tensor/2 pad_to must be nil or an integer in #{len}..#{@max_nodes}, got #{inspect(n)}"
      end

    Nx.tensor(padded, type: :s32)
  end

  def to_path_tensor(accept_path, _pad_to) do
    raise ArgumentError,
          "VerifyTree.to_path_tensor/2 requires a list accept_path, got #{inspect(accept_path)}"
  end

  @doc """
  Returns whether node `ancestor_idx` is an ancestor of (or equal to) `node_idx`
  according to `tree.tree_mask`.
  """
  @spec ancestor?(t(), non_neg_integer(), non_neg_integer()) :: boolean()
  def ancestor?(%__MODULE__{size: size, tree_mask: masks}, ancestor_idx, node_idx)
      when is_integer(ancestor_idx) and ancestor_idx >= 0 and ancestor_idx < size and
             is_integer(node_idx) and node_idx >= 0 and node_idx < size do
    mask = Enum.at(masks, node_idx)
    band(bsr(mask, ancestor_idx), 1) == 1
  end

  def ancestor?(%__MODULE__{size: size}, ancestor_idx, node_idx) do
    raise ArgumentError,
          "VerifyTree.ancestor?/3 requires indices in 0..#{size - 1}, got #{inspect(ancestor_idx)} and #{inspect(node_idx)}"
  end

  defp validate_tokens!(tokens, caller) do
    Enum.each(tokens, fn tok ->
      unless is_integer(tok) and tok >= 0 do
        raise ArgumentError,
              "#{caller} requires non-negative integer tokens, got #{inspect(tok)}"
      end
    end)
  end

  defp walk_ancestors(_parents_tuple, -1, acc), do: acc

  defp walk_ancestors(parents_tuple, node_idx, acc) do
    walk_ancestors(parents_tuple, elem(parents_tuple, node_idx), [node_idx | acc])
  end

  defp normalize_pos_type!(type) do
    case Nx.Type.normalize!(type) do
      {:s, 32} = t ->
        t

      {:s, 64} = t ->
        t

      {:u, 32} = t ->
        t

      {:u, 64} = t ->
        t

      other ->
        raise ArgumentError,
              "VerifyTree integer tensor type must be :s32, :s64, :u32, or :u64, got #{inspect(other)}"
    end
  end
end
