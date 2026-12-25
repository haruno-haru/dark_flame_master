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
  @default_mass_nodes 16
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

  @type position_dist ::
          [number()]
          | [{non_neg_integer(), number()}]
          | %{optional(non_neg_integer()) => number()}
          | Nx.Tensor.t()
  @type mass_source ::
          [position_dist()]
          | Nx.Tensor.t()
          | ([non_neg_integer()] -> position_dist() | nil)
          | ([non_neg_integer()], pos_integer() -> position_dist() | nil)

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
  Builds a mass-calibrated `%VerifyTree{}` (`1 <= M <= 32`) by greedily expanding
  the highest cumulative probability (`parent_mass * token_prob`) frontier up to
  `:max_nodes` (default `16`).

  Because every token probability satisfies `p in [0.0, 1.0]`, cumulative path
  masses are monotonically non-increasing along every root-to-leaf path, so
  best-first expansion selects a prefix-closed tree maximizing total expected
  accepted token mass `sum_{i=1..M-1} mass(i)` within the node budget.

  `distributions` may be:

    * a list of per-depth candidate distributions (index `0` expands children of
      root at depth `1`, index `d` expands children at depth `d + 1`), where each
      element is a dense list of probabilities/logits, a 1D float `Nx.Tensor`, a
      sparse list of `{token_id, value}` tuples, or a `%{token_id => value}` map
    * a 2D float `Nx.Tensor` of shape `{D, V}` (row `d` gives depth `d + 1`)
    * a path-conditioned expansion function `fn path_tokens -> dist end` or
      `fn path_tokens, depth -> dist end` returning any single-position
      distribution format (or `nil` / `[]` to stop expanding a branch)

  ## Options

    * `:max_nodes` - maximum total nodes including root (`1..32`, default `16`)
    * `:max_depth` - optional depth cap (`0..31`, default `max_nodes - 1`)
    * `:top_k` - optional per-node branching cap (`pos_integer() | nil`, default `nil`)
    * `:min_mass` - minimum cumulative path mass to expand (`[0.0, 1.0]`, default `0.0`)
    * `:input` - `:probs` (default) or `:logits` (applies numerically stable softmax)
    * `:temperature` - positive temperature used when `input: :logits` (default `1.0`)
  """
  @spec from_mass(non_neg_integer(), mass_source(), keyword()) :: t()
  def from_mass(root_token, distributions, opts \\ [])

  def from_mass(root_token, distributions, opts)
      when is_integer(root_token) and root_token >= 0 and is_list(opts) do
    opts =
      Keyword.validate!(opts,
        max_nodes: @default_mass_nodes,
        max_depth: nil,
        top_k: nil,
        min_mass: 0.0,
        input: :probs,
        temperature: 1.0
      )

    max_nodes =
      validate_int_range!(opts[:max_nodes], 1, @max_nodes, "VerifyTree.from_mass/3 :max_nodes")

    max_depth =
      case opts[:max_depth] do
        nil ->
          max_nodes - 1

        d ->
          validate_int_range!(d, 0, @max_nodes - 1, "VerifyTree.from_mass/3 :max_depth")
      end

    top_k =
      case opts[:top_k] do
        nil -> nil
        k -> validate_pos_int!(k, "VerifyTree.from_mass/3 :top_k")
      end

    min_mass = validate_unit_float!(opts[:min_mass], "VerifyTree.from_mass/3 :min_mass")

    input_mode = opts[:input]

    unless input_mode in [:probs, :logits] do
      raise ArgumentError,
            "VerifyTree.from_mass/3 :input must be :probs or :logits, got #{inspect(input_mode)}"
    end

    temperature = validate_pos_float!(opts[:temperature], "VerifyTree.from_mass/3 :temperature")

    cfg = %{
      max_nodes: max_nodes,
      max_depth: max_depth,
      top_k: top_k,
      min_mass: min_mass,
      input: input_mode,
      temperature: temperature
    }

    source = normalize_mass_source!(distributions, cfg)

    if max_nodes == 1 or max_depth == 0 do
      from_chain(root_token, [])
    else
      root_children = candidates_for_node(source, [root_token], 1, 1.0, 0, cfg)

      {tokens_rev, parents_rev} =
        expand_mass_frontier(
          root_children,
          [root_token],
          [-1],
          %{0 => [root_token]},
          1,
          source,
          cfg
        )

      new(Enum.reverse(tokens_rev), Enum.reverse(parents_rev))
    end
  end

  def from_mass(root_token, _distributions, opts) do
    raise ArgumentError,
          "VerifyTree.from_mass/3 requires a non-negative integer root_token and keyword opts, got #{inspect(root_token)} and #{inspect(opts)}"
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

  ## Mass-calibrated best-first tree builder helpers

  defp normalize_mass_source!(%Nx.Tensor{shape: {d, v}, type: {kind, _}} = tensor, cfg)
       when kind in [:f, :bf] and d >= 0 and v >= 1 do
    rows =
      tensor
      |> Nx.to_list()
      |> Enum.map(&normalize_position_dist!(&1, cfg))

    {:depth_tuple, List.to_tuple(rows)}
  end

  defp normalize_mass_source!(%Nx.Tensor{} = tensor, _cfg) do
    raise ArgumentError,
          "VerifyTree.from_mass/3 tensor distributions must be a 2D float tensor {D, V} with V >= 1, got shape #{inspect(tensor.shape)} type #{inspect(tensor.type)}"
  end

  defp normalize_mass_source!(dists, cfg) when is_list(dists) do
    rows = Enum.map(dists, &normalize_position_dist!(&1, cfg))
    {:depth_tuple, List.to_tuple(rows)}
  end

  defp normalize_mass_source!(fun, _cfg) when is_function(fun, 1) or is_function(fun, 2) do
    {:expand_fn, fun}
  end

  defp normalize_mass_source!(other, _cfg) do
    raise ArgumentError,
          "VerifyTree.from_mass/3 distributions must be a list, 2D float tensor, or arity-1/2 function, got #{inspect(other)}"
  end

  defp candidates_for_node(_source, _path_tokens, depth, _parent_mass, _parent_idx, %{
         max_depth: max_depth
       })
       when depth > max_depth do
    []
  end

  defp candidates_for_node(
         {:depth_tuple, tuple},
         _path_tokens,
         depth,
         parent_mass,
         parent_idx,
         cfg
       ) do
    if depth <= tuple_size(tuple) do
      tuple
      |> elem(depth - 1)
      |> build_frontier_items(parent_mass, parent_idx, depth, cfg)
    else
      []
    end
  end

  defp candidates_for_node({:expand_fn, fun}, path_tokens, depth, parent_mass, parent_idx, cfg) do
    raw =
      case :erlang.fun_info(fun, :arity) do
        {:arity, 1} -> fun.(path_tokens)
        {:arity, 2} -> fun.(path_tokens, depth)
      end

    case raw do
      nil ->
        []

      [] ->
        []

      dist ->
        dist
        |> normalize_position_dist!(cfg)
        |> build_frontier_items(parent_mass, parent_idx, depth, cfg)
    end
  end

  defp build_frontier_items(pairs, parent_mass, parent_idx, depth, cfg) do
    cap =
      case cfg.top_k do
        nil -> cfg.max_nodes - 1
        k -> min(k, cfg.max_nodes - 1)
      end

    pairs
    |> Enum.take(cap)
    |> Enum.reduce([], fn {tok, p}, acc ->
      cum_mass = parent_mass * p

      if cum_mass > cfg.min_mass and cum_mass > 0.0 do
        [{cum_mass, -depth, -parent_idx, -tok, parent_idx, depth, tok} | acc]
      else
        acc
      end
    end)
  end

  defp expand_mass_frontier([], tokens_rev, parents_rev, _paths, _count, _source, _cfg) do
    {tokens_rev, parents_rev}
  end

  defp expand_mass_frontier(_frontier, tokens_rev, parents_rev, _paths, count, _source, %{
         max_nodes: max_nodes
       })
       when count >= max_nodes do
    {tokens_rev, parents_rev}
  end

  defp expand_mass_frontier(frontier, tokens_rev, parents_rev, paths, count, source, cfg) do
    [{cum_mass, _neg_d, _neg_p, _neg_t, parent_idx, depth, tok} | rest] =
      Enum.sort(frontier, :desc)

    new_idx = count
    next_count = count + 1
    node_path = Map.fetch!(paths, parent_idx) ++ [tok]

    child_items =
      if next_count < cfg.max_nodes and depth < cfg.max_depth do
        candidates_for_node(source, node_path, depth + 1, cum_mass, new_idx, cfg)
      else
        []
      end

    expand_mass_frontier(
      child_items ++ rest,
      [tok | tokens_rev],
      [parent_idx | parents_rev],
      Map.put(paths, new_idx, node_path),
      next_count,
      source,
      cfg
    )
  end

  defp normalize_position_dist!(%Nx.Tensor{shape: {_v}, type: {kind, _}} = tensor, cfg)
       when kind in [:f, :bf] do
    tensor |> Nx.to_flat_list() |> normalize_dense_dist!(cfg)
  end

  defp normalize_position_dist!(%Nx.Tensor{} = tensor, _cfg) do
    raise ArgumentError,
          "VerifyTree.from_mass/3 per-position tensor must be a 1D float tensor, got shape #{inspect(tensor.shape)} type #{inspect(tensor.type)}"
  end

  defp normalize_position_dist!(map, cfg) when is_map(map) do
    map |> Map.to_list() |> normalize_sparse_dist!(cfg)
  end

  defp normalize_position_dist!([], _cfg), do: []

  defp normalize_position_dist!([{_tok, _val} | _] = pairs, cfg) do
    normalize_sparse_dist!(pairs, cfg)
  end

  defp normalize_position_dist!(vals, cfg) when is_list(vals) do
    normalize_dense_dist!(vals, cfg)
  end

  defp normalize_position_dist!(other, _cfg) do
    raise ArgumentError,
          "VerifyTree.from_mass/3 unsupported position distribution: #{inspect(other)}"
  end

  defp normalize_dense_dist!([], _cfg), do: []

  defp normalize_dense_dist!(vals, %{input: :logits, temperature: temp}) do
    floats =
      Enum.map(vals, fn v ->
        unless is_number(v) do
          raise ArgumentError,
                "VerifyTree.from_mass/3 logits must be finite numbers, got #{inspect(v)}"
        end

        v * 1.0 / temp
      end)

    max_v = Enum.max(floats)
    exps = Enum.map(floats, &:math.exp(&1 - max_v))
    sum = Enum.sum(exps)

    exps
    |> Enum.with_index()
    |> Enum.map(fn {e, tok} -> {tok, e / sum} end)
    |> Enum.sort_by(fn {tok, p} -> {p, -tok} end, :desc)
  end

  defp normalize_dense_dist!(vals, %{input: :probs}) do
    {pairs_rev, sum} =
      vals
      |> Enum.with_index()
      |> Enum.reduce({[], 0.0}, fn {v, tok}, {acc, s} ->
        unless is_number(v) and v >= 0.0 do
          raise ArgumentError,
                "VerifyTree.from_mass/3 probabilities must be non-negative numbers, got #{inspect(v)}"
        end

        f = v * 1.0
        if f > 0.0, do: {[{tok, f} | acc], s + f}, else: {acc, s}
      end)

    if sum <= 0.0 do
      []
    else
      pairs_rev
      |> Enum.map(fn {tok, p} -> {tok, p / sum} end)
      |> Enum.sort_by(fn {tok, p} -> {p, -tok} end, :desc)
    end
  end

  defp normalize_sparse_dist!([], _cfg), do: []

  defp normalize_sparse_dist!(pairs, %{input: :logits, temperature: temp}) do
    dedup =
      Enum.reduce(pairs, %{}, fn
        {tok, v}, acc when is_integer(tok) and tok >= 0 and is_number(v) ->
          scaled = v * 1.0 / temp
          Map.update(acc, tok, scaled, &max(&1, scaled))

        other, _acc ->
          raise ArgumentError,
                "VerifyTree.from_mass/3 sparse logit entries must be {non_neg_integer, number}, got #{inspect(other)}"
      end)

    max_v = dedup |> Map.values() |> Enum.max()

    {exps_list, sum} =
      Enum.reduce(dedup, {[], 0.0}, fn {tok, v}, {acc, s} ->
        e = :math.exp(v - max_v)
        {[{tok, e} | acc], s + e}
      end)

    exps_list
    |> Enum.map(fn {tok, e} -> {tok, e / sum} end)
    |> Enum.sort_by(fn {tok, p} -> {p, -tok} end, :desc)
  end

  defp normalize_sparse_dist!(pairs, %{input: :probs}) do
    dedup =
      Enum.reduce(pairs, %{}, fn
        {tok, v}, acc when is_integer(tok) and tok >= 0 and is_number(v) and v >= 0.0 ->
          f = v * 1.0
          Map.update(acc, tok, f, &(&1 + f))

        other, _acc ->
          raise ArgumentError,
                "VerifyTree.from_mass/3 sparse probability entries must be {non_neg_integer, non_neg_number}, got #{inspect(other)}"
      end)

    sum = dedup |> Map.values() |> Enum.sum()

    cond do
      sum <= 0.0 ->
        []

      sum > 1.0 + 1.0e-6 ->
        dedup
        |> Enum.filter(fn {_tok, p} -> p > 0.0 end)
        |> Enum.map(fn {tok, p} -> {tok, p / sum} end)
        |> Enum.sort_by(fn {tok, p} -> {p, -tok} end, :desc)

      true ->
        dedup
        |> Enum.filter(fn {_tok, p} -> p > 0.0 end)
        |> Enum.sort_by(fn {tok, p} -> {p, -tok} end, :desc)
    end
  end

  defp validate_pos_int!(val, label) do
    unless is_integer(val) and val >= 1 do
      raise ArgumentError, "#{label} must be a positive integer, got #{inspect(val)}"
    end

    val
  end

  defp validate_int_range!(val, lo, hi, label) do
    unless is_integer(val) and val >= lo and val <= hi do
      raise ArgumentError, "#{label} must be an integer in #{lo}..#{hi}, got #{inspect(val)}"
    end

    val
  end

  defp validate_unit_float!(val, label) do
    unless is_number(val) and val >= 0.0 and val <= 1.0 do
      raise ArgumentError, "#{label} must be a number in [0.0, 1.0], got #{inspect(val)}"
    end

    val * 1.0
  end

  defp validate_pos_float!(val, label) do
    unless is_number(val) and val > 0.0 do
      raise ArgumentError, "#{label} must be a positive number, got #{inspect(val)}"
    end

    val * 1.0
  end
end
