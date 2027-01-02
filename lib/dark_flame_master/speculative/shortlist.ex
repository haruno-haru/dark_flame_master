defmodule DarkFlameMaster.Speculative.Shortlist do
  @moduledoc """
  Lossless draft `lm_head` token shortlisting (FR-Spec style) combining static
  frequency-ranked multilingual/code hot tokens with active prompt tokens.

  Builds a strictly sorted, deduplicated active token list and O(1) forward/inverse
  bijection maps between shortlist indices (`0..(S - 1)`) and full target vocabulary
  indices (`0..(V - 1)`).

  Because target verification always runs on the full vocabulary (or scatters draft
  probabilities back onto the full vocabulary via `scatter_probs/2`), shortlisting
  the draft `lm_head` is mathematically lossless while cutting draft `lm_head`
  memory bandwidth by `~75%` or more on large vocabularies (`V >= 100K`).
  """

  alias DarkFlameMaster.QuantizedWeight

  @enforce_keys [
    :vocab_size,
    :active_ids,
    :size,
    :hot_count,
    :prompt_added_count,
    :full_to_short,
    :short_to_full
  ]
  defstruct [
    :vocab_size,
    :active_ids,
    :size,
    :hot_count,
    :prompt_added_count,
    :full_to_short,
    :short_to_full
  ]

  @type token_source :: [non_neg_integer()] | Nx.Tensor.t()

  @type t :: %__MODULE__{
          vocab_size: pos_integer(),
          active_ids: [non_neg_integer()],
          size: pos_integer(),
          hot_count: non_neg_integer(),
          prompt_added_count: non_neg_integer(),
          full_to_short: %{optional(non_neg_integer()) => non_neg_integer()},
          short_to_full: tuple()
        }

  @doc """
  Builds a sorted, unique `%Shortlist{}` by unioning `hot_ids` (static Zipf-ranked
  token IDs) with `prompt_ids` (active context token IDs).

  When `:max_size` is smaller than the total unique union, active `prompt_ids` are
  always preserved first (up to `:max_size`) and remaining capacity is filled from
  `hot_ids` in order, preventing rare domain, code, or CJK prompt tokens from being
  evicted.

  ## Options

    * `:vocab_size` - full target vocabulary size `V` (optional; when omitted,
      inferred as `max(active_ids) + 1`)
    * `:max_size` - optional upper bound on active shortlist size (`>= 1`)
    * `:align_to` - optional alignment multiple for GPU tile alignment (`>= 1`,
      default `1`); when `size` is not a multiple of `:align_to`, pads with the
      lowest unused token IDs in `0..(vocab_size - 1)` without exceeding `vocab_size`
  """
  @spec build(token_source(), token_source(), keyword()) :: t()
  def build(hot_ids, prompt_ids \\ [], opts \\ []) when is_list(opts) do
    opts =
      Keyword.validate!(opts,
        vocab_size: nil,
        max_size: nil,
        align_to: 1
      )

    hot_list = normalize_id_source!(hot_ids, "Shortlist.build/3 hot_ids")
    prompt_list = normalize_id_source!(prompt_ids, "Shortlist.build/3 prompt_ids")

    vocab_size = resolve_vocab_size!(opts[:vocab_size], hot_list, prompt_list)
    align_to = validate_pos_int!(opts[:align_to], "Shortlist.build/3 :align_to")

    max_size =
      case opts[:max_size] do
        nil ->
          nil

        n ->
          v = validate_pos_int!(n, "Shortlist.build/3 :max_size")
          min(v, vocab_size)
      end

    validate_id_bounds!(hot_list, vocab_size, "Shortlist.build/3 hot_ids")
    validate_id_bounds!(prompt_list, vocab_size, "Shortlist.build/3 prompt_ids")

    hot_unique = uniq_preserve_order(hot_list)
    prompt_unique = uniq_preserve_order(prompt_list)

    if hot_unique == [] and prompt_unique == [] do
      raise ArgumentError,
            "Shortlist.build/3 requires at least one token in hot_ids or prompt_ids"
    end

    {selected_ids, hot_kept, prompt_added} =
      select_union(hot_unique, prompt_unique, max_size)

    padded_ids = pad_to_alignment(selected_ids, align_to, vocab_size)
    sorted_ids = Enum.sort(padded_ids)
    build_struct(vocab_size, sorted_ids, hot_kept, prompt_added)
  end

  @doc """
  Unions additional `new_prompt_ids` into an existing `%Shortlist{}`, returning
  an updated sorted, deduplicated shortlist.

  ## Options

    * `:max_size` - optional cap on resulting shortlist size (prioritizing
      `new_prompt_ids` before existing active IDs)
    * `:align_to` - optional alignment multiple (default `1`)
  """
  @spec update_prompt(t(), token_source(), keyword()) :: t()
  def update_prompt(%__MODULE__{} = shortlist, new_prompt_ids, opts \\ []) when is_list(opts) do
    opts = Keyword.validate!(opts, max_size: nil, align_to: 1)
    prompt_list = normalize_id_source!(new_prompt_ids, "Shortlist.update_prompt/3 new_prompt_ids")
    validate_id_bounds!(prompt_list, shortlist.vocab_size, "Shortlist.update_prompt/3")
    align_to = validate_pos_int!(opts[:align_to], "Shortlist.update_prompt/3 :align_to")

    max_size =
      case opts[:max_size] do
        nil ->
          nil

        n ->
          min(validate_pos_int!(n, "Shortlist.update_prompt/3 :max_size"), shortlist.vocab_size)
      end

    new_unique = Enum.reject(uniq_preserve_order(prompt_list), &member?(shortlist, &1))

    if new_unique == [] and align_to == 1 and
         (max_size == nil or shortlist.size <= max_size) do
      shortlist
    else
      {selected_ids, _kept_existing, added_count} =
        select_union(shortlist.active_ids, uniq_preserve_order(prompt_list), max_size)

      padded_ids = pad_to_alignment(selected_ids, align_to, shortlist.vocab_size)
      sorted_ids = Enum.sort(padded_ids)

      build_struct(
        shortlist.vocab_size,
        sorted_ids,
        min(shortlist.hot_count, length(sorted_ids)),
        shortlist.prompt_added_count + added_count
      )
    end
  end

  @doc """
  Returns whether full-vocabulary `full_id` is included in `shortlist`.
  """
  @spec member?(t(), non_neg_integer()) :: boolean()
  def member?(%__MODULE__{full_to_short: f2s}, full_id) when is_integer(full_id) do
    Map.has_key?(f2s, full_id)
  end

  @doc """
  Maps a shortlist index (`0..(size - 1)`) to its full-vocabulary token ID.
  """
  @spec to_full_id(t(), non_neg_integer()) :: non_neg_integer()
  def to_full_id(%__MODULE__{size: size, short_to_full: s2f}, short_id)
      when is_integer(short_id) and short_id >= 0 and short_id < size do
    elem(s2f, short_id)
  end

  def to_full_id(%__MODULE__{size: size}, short_id) do
    raise ArgumentError,
          "Shortlist.to_full_id/2 short_id must be in 0..#{size - 1}, got #{inspect(short_id)}"
  end

  @doc """
  Maps a list or integer `Nx.Tensor` of shortlist indices back to full-vocabulary
  token IDs, preserving list length or tensor shape.
  """
  @spec to_full_ids(t(), [non_neg_integer()] | Nx.Tensor.t()) ::
          [non_neg_integer()] | Nx.Tensor.t()
  def to_full_ids(%__MODULE__{size: size} = shortlist, %Nx.Tensor{type: {kind, _}} = tensor)
      when kind in [:s, :u] do
    flat = Nx.to_flat_list(tensor)
    validate_short_ids!(flat, size, "Shortlist.to_full_ids/2")
    idx_tensor = to_index_tensor(shortlist, tensor.type)
    Nx.take(idx_tensor, tensor)
  end

  def to_full_ids(%__MODULE__{}, %Nx.Tensor{} = tensor) do
    raise ArgumentError,
          "Shortlist.to_full_ids/2 tensor must have an integer type, got #{inspect(tensor.type)}"
  end

  def to_full_ids(%__MODULE__{size: size, short_to_full: s2f}, short_ids)
      when is_list(short_ids) do
    validate_short_ids!(short_ids, size, "Shortlist.to_full_ids/2")
    Enum.map(short_ids, &elem(s2f, &1))
  end

  def to_full_ids(%__MODULE__{}, other) do
    raise ArgumentError,
          "Shortlist.to_full_ids/2 requires a list or integer Nx.Tensor, got #{inspect(other)}"
  end

  @doc """
  Maps a full-vocabulary token ID to `{:ok, short_id}` or `:error` if absent.
  """
  @spec to_short_id(t(), non_neg_integer()) :: {:ok, non_neg_integer()} | :error
  def to_short_id(%__MODULE__{full_to_short: f2s}, full_id)
      when is_integer(full_id) and full_id >= 0 do
    Map.fetch(f2s, full_id)
  end

  def to_short_id(%__MODULE__{}, full_id) do
    raise ArgumentError,
          "Shortlist.to_short_id/2 requires a non-negative integer full_id, got #{inspect(full_id)}"
  end

  @doc """
  Returns the `{S}` sorted active-token index tensor (`:s32` by default).
  """
  @spec to_index_tensor(t(), Nx.Type.t() | atom()) :: Nx.Tensor.t()
  def to_index_tensor(%__MODULE__{active_ids: active_ids}, type \\ :s32) do
    norm_type = normalize_index_type!(type)
    Nx.tensor(active_ids, type: norm_type)
  end

  @doc """
  Gathers the active shortlist rows `{S, ...}` from a full-vocabulary tensor or
  `DarkFlameMaster.QuantizedWeight` `{V, ...}` along axis `0`.
  """
  @spec gather_rows(Nx.Tensor.t() | QuantizedWeight.t(), t()) ::
          Nx.Tensor.t() | QuantizedWeight.t()
  def gather_rows(%Nx.Tensor{} = matrix, %__MODULE__{vocab_size: vocab_size} = shortlist) do
    if tuple_size(matrix.shape) < 1 or elem(matrix.shape, 0) != vocab_size do
      raise ArgumentError,
            "Shortlist.gather_rows/2 expected axis 0 size #{vocab_size}, got shape #{inspect(matrix.shape)}"
    end

    Nx.take(matrix, to_index_tensor(shortlist, :s32), axis: 0)
  end

  def gather_rows(%QuantizedWeight{} = qw, %__MODULE__{vocab_size: vocab_size} = shortlist) do
    if tuple_size(qw.shape) < 1 or elem(qw.shape, 0) != vocab_size do
      raise ArgumentError,
            "Shortlist.gather_rows/2 expected axis 0 size #{vocab_size}, got shape #{inspect(qw.shape)}"
    end

    idx = to_index_tensor(shortlist, :s32)
    packed = Nx.take(qw.packed, idx, axis: 0)
    scales = Nx.take(qw.scales, idx, axis: 0)
    biases = if qw.biases != nil, do: Nx.take(qw.biases, idx, axis: 0), else: nil

    %{
      qw
      | packed: packed,
        scales: scales,
        biases: biases,
        shape: put_elem(qw.shape, 0, shortlist.size)
    }
  end

  @doc """
  Scatters draft shortlist probabilities (`{S}` or `{M, S}` float tensor or nested list)
  onto full-vocabulary `{V}` or `{M, V}` probability distributions with zeros outside
  the active shortlist, enabling lossless full-vocab target verification.
  """
  @spec scatter_probs(Nx.Tensor.t() | [number()] | [[number()]], t()) :: Nx.Tensor.t()
  def scatter_probs(
        %Nx.Tensor{shape: {s}, type: {kind, _}} = probs,
        %__MODULE__{size: size, vocab_size: vocab_size} = shortlist
      )
      when kind in [:f, :bf] do
    if s != size do
      raise ArgumentError,
            "Shortlist.scatter_probs/2 expected length #{size}, got shape #{inspect(probs.shape)}"
    end

    zeros = Nx.broadcast(Nx.tensor(0.0, type: probs.type), {vocab_size})
    indices = shortlist |> to_index_tensor(:s32) |> Nx.reshape({size, 1})
    Nx.indexed_put(zeros, indices, probs)
  end

  def scatter_probs(
        %Nx.Tensor{shape: {m, s}, type: {kind, _}} = probs,
        %__MODULE__{size: size, vocab_size: vocab_size} = shortlist
      )
      when kind in [:f, :bf] do
    if s != size do
      raise ArgumentError,
            "Shortlist.scatter_probs/2 expected last axis #{size}, got shape #{inspect(probs.shape)}"
    end

    zeros = Nx.broadcast(Nx.tensor(0.0, type: probs.type), {m, vocab_size})

    row_idx =
      Nx.iota({m, size}, axis: 0, type: :s32)
      |> Nx.reshape({m * size, 1})

    col_idx =
      shortlist
      |> to_index_tensor(:s32)
      |> Nx.reshape({1, size})
      |> Nx.broadcast({m, size})
      |> Nx.reshape({m * size, 1})

    indices = Nx.concatenate([row_idx, col_idx], axis: 1)
    updates = Nx.reshape(probs, {m * size})
    Nx.indexed_put(zeros, indices, updates)
  end

  def scatter_probs(%Nx.Tensor{} = tensor, %__MODULE__{}) do
    raise ArgumentError,
          "Shortlist.scatter_probs/2 requires a 1D {S} or 2D {M, S} float tensor, got shape #{inspect(tensor.shape)} type #{inspect(tensor.type)}"
  end

  def scatter_probs(probs, %__MODULE__{} = shortlist) when is_list(probs) do
    scatter_probs(Nx.tensor(probs, type: :f32), shortlist)
  end

  @doc """
  Reports the theoretical `lm_head` row-read bandwidth reduction achieved by `shortlist`.
  """
  @spec bandwidth_reduction(t()) :: %{
          vocab_size: pos_integer(),
          shortlist_size: pos_integer(),
          retained_fraction: float(),
          reduction_fraction: float()
        }
  def bandwidth_reduction(%__MODULE__{vocab_size: v, size: s}) do
    retained = s / v

    %{
      vocab_size: v,
      shortlist_size: s,
      retained_fraction: retained,
      reduction_fraction: 1.0 - retained
    }
  end

  ## Private helpers

  defp build_struct(vocab_size, sorted_ids, hot_count, prompt_added_count) do
    full_to_short =
      sorted_ids
      |> Enum.with_index()
      |> Map.new()

    %__MODULE__{
      vocab_size: vocab_size,
      active_ids: sorted_ids,
      size: length(sorted_ids),
      hot_count: hot_count,
      prompt_added_count: prompt_added_count,
      full_to_short: full_to_short,
      short_to_full: List.to_tuple(sorted_ids)
    }
  end

  defp select_union(hot_unique, prompt_unique, nil) do
    hot_set = MapSet.new(hot_unique)
    prompt_only = Enum.reject(prompt_unique, &MapSet.member?(hot_set, &1))
    {hot_unique ++ prompt_only, length(hot_unique), length(prompt_only)}
  end

  defp select_union(hot_unique, prompt_unique, max_size) do
    # Always prioritize active prompt tokens first, then fill remaining capacity from hot_unique.
    prompt_kept = Enum.take(prompt_unique, max_size)
    prompt_set = MapSet.new(prompt_kept)
    remaining = max_size - length(prompt_kept)

    hot_only =
      hot_unique
      |> Enum.reject(&MapSet.member?(prompt_set, &1))
      |> Enum.take(remaining)

    hot_set = MapSet.new(hot_unique)
    prompt_added = Enum.count(prompt_kept, &(not MapSet.member?(hot_set, &1)))
    hot_kept = length(hot_only) + Enum.count(prompt_kept, &MapSet.member?(hot_set, &1))

    {prompt_kept ++ hot_only, hot_kept, prompt_added}
  end

  defp pad_to_alignment(ids, 1, _vocab_size), do: ids

  defp pad_to_alignment(ids, align_to, vocab_size) do
    len = length(ids)
    rem_len = rem(len, align_to)

    if rem_len == 0 or len >= vocab_size do
      ids
    else
      target = min(vocab_size, len + (align_to - rem_len))
      need = target - len
      present = MapSet.new(ids)
      fill = find_unused_ids(0, vocab_size, need, present, [])
      ids ++ fill
    end
  end

  defp find_unused_ids(_cand, _vocab_size, 0, _present, acc), do: Enum.reverse(acc)

  defp find_unused_ids(cand, vocab_size, _need, _present, acc) when cand >= vocab_size,
    do: Enum.reverse(acc)

  defp find_unused_ids(cand, vocab_size, need, present, acc) do
    if MapSet.member?(present, cand) do
      find_unused_ids(cand + 1, vocab_size, need, present, acc)
    else
      find_unused_ids(cand + 1, vocab_size, need - 1, present, [cand | acc])
    end
  end

  defp uniq_preserve_order(list) do
    {rev, _seen} =
      Enum.reduce(list, {[], MapSet.new()}, fn id, {acc, seen} ->
        if MapSet.member?(seen, id), do: {acc, seen}, else: {[id | acc], MapSet.put(seen, id)}
      end)

    Enum.reverse(rev)
  end

  defp resolve_vocab_size!(nil, hot_list, prompt_list) do
    all = hot_list ++ prompt_list

    if all == [] do
      raise ArgumentError, "Shortlist.build/3 requires at least one token or explicit :vocab_size"
    end

    Enum.max(all) + 1
  end

  defp resolve_vocab_size!(v, _hot_list, _prompt_list) do
    validate_pos_int!(v, "Shortlist.build/3 :vocab_size")
  end

  defp normalize_id_source!(%Nx.Tensor{shape: {_}, type: {kind, _}} = tensor, caller)
       when kind in [:s, :u] do
    list = Nx.to_flat_list(tensor)
    validate_non_neg_ints!(list, caller)
    list
  end

  defp normalize_id_source!(%Nx.Tensor{} = tensor, caller) do
    raise ArgumentError,
          "#{caller} tensor must be a 1D integer tensor, got shape #{inspect(tensor.shape)} type #{inspect(tensor.type)}"
  end

  defp normalize_id_source!(list, caller) when is_list(list) do
    validate_non_neg_ints!(list, caller)
    list
  end

  defp normalize_id_source!(other, caller) do
    raise ArgumentError, "#{caller} requires a list or 1D integer tensor, got #{inspect(other)}"
  end

  defp validate_non_neg_ints!(list, caller) do
    Enum.each(list, fn id ->
      unless is_integer(id) and id >= 0 do
        raise ArgumentError,
              "#{caller} requires non-negative integer token IDs, got #{inspect(id)}"
      end
    end)
  end

  defp validate_id_bounds!(list, vocab_size, caller) do
    Enum.each(list, fn id ->
      if id >= vocab_size do
        raise ArgumentError,
              "#{caller} token ID #{id} out of range for vocab_size #{vocab_size}"
      end
    end)
  end

  defp validate_short_ids!(list, size, caller) do
    Enum.each(list, fn id ->
      unless is_integer(id) and id >= 0 and id < size do
        raise ArgumentError,
              "#{caller} short_id must be in 0..#{size - 1}, got #{inspect(id)}"
      end
    end)
  end

  defp validate_pos_int!(val, label) do
    unless is_integer(val) and val >= 1 do
      raise ArgumentError, "#{label} must be a positive integer, got #{inspect(val)}"
    end

    val
  end

  defp normalize_index_type!(type) do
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
              "Shortlist index tensor type must be :s32, :s64, :u32, or :u64, got #{inspect(other)}"
    end
  end
end
