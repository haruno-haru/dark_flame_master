defmodule DarkFlameMaster.Speculative.PromptLookup do
  @moduledoc """
  Strictly opt-in, zero-model-dependency suffix-matching n-gram drafter.

  Searches the recent token history for occurrences of the current suffix
  (`min_ngram..max_ngram`) and proposes observed historical continuations as
  either a linear chain (`draft_chain/2`) or a deduplicated prefix-trie
  `DarkFlameMaster.Speculative.VerifyTree` (`draft_tree/2`).

  Because prompt lookup relies purely on lexical repetition in the context
  window, callers should enable it only when explicitly desired rather than
  assuming it as a default drafter for generic generation workloads.
  """

  alias DarkFlameMaster.Speculative.VerifyTree

  @default_max_ngram 4
  @default_min_ngram 1
  @default_draft_len 8
  @default_max_nodes 16
  @default_max_branches 4
  @default_max_window 4096

  @doc """
  Proposes a linear draft continuation token list matching the longest and most
  recent historical occurrence of the trailing suffix of `context_tokens`.

  Returns `[]` when no historical match exists or `draft_len == 0`.

  ## Options

    * `:max_ngram` - longest suffix length to probe (default `4`)
    * `:min_ngram` - shortest suffix length to probe (default `1`)
    * `:draft_len` - maximum number of draft tokens to propose (`0..31`, default `8`)
    * `:max_window` - maximum trailing context tokens searched (default `4096`)
  """
  @spec draft_chain([non_neg_integer()] | Nx.Tensor.t(), keyword()) :: [non_neg_integer()]
  def draft_chain(context_tokens, opts \\ []) when is_list(opts) do
    opts =
      Keyword.validate!(opts,
        max_ngram: @default_max_ngram,
        min_ngram: @default_min_ngram,
        draft_len: @default_draft_len,
        max_window: @default_max_window
      )

    max_ngram = validate_pos_int!(opts[:max_ngram], "PromptLookup.draft_chain/2 :max_ngram")
    min_ngram = validate_pos_int!(opts[:min_ngram], "PromptLookup.draft_chain/2 :min_ngram")

    if min_ngram > max_ngram do
      raise ArgumentError,
            "PromptLookup.draft_chain/2 requires :min_ngram (#{min_ngram}) <= :max_ngram (#{max_ngram})"
    end

    draft_len =
      validate_int_range!(
        opts[:draft_len],
        0,
        VerifyTree.max_nodes() - 1,
        "PromptLookup.draft_chain/2 :draft_len"
      )

    max_window = validate_pos_int!(opts[:max_window], "PromptLookup.draft_chain/2 :max_window")

    tokens = normalize_context_tokens!(context_tokens, "PromptLookup.draft_chain/2")
    window = tail_window(tokens, max_window)
    n = length(window)

    if draft_len == 0 or n <= min_ngram do
      []
    else
      seq = List.to_tuple(window)
      upper_ngram = min(max_ngram, n - 1)

      case find_most_recent_match(seq, n, upper_ngram, min_ngram) do
        nil ->
          []

        start_idx ->
          extract_slice(seq, start_idx, min(draft_len, n - start_idx))
      end
    end
  end

  @doc """
  Builds a branching `%VerifyTree{}` rooted at the final token of `context_tokens`
  by merging the top historical continuation candidates into a shared-prefix trie.

  When only a single continuation matches, the resulting tree is a linear chain.
  When no continuation matches (or `draft_len == 0` or `max_nodes == 1`), returns
  a single-node root tree.

  ## Options

    * `:max_ngram` - longest suffix length to probe (default `4`)
    * `:min_ngram` - shortest suffix length to probe (default `1`)
    * `:draft_len` - maximum continuation depth per branch (`0..31`, default `8`)
    * `:max_nodes` - total node cap including root (`1..32`, default `16`)
    * `:max_branches` - maximum distinct historical continuations considered (default `4`)
    * `:max_window` - maximum trailing context tokens searched (default `4096`)
  """
  @spec draft_tree([non_neg_integer()] | Nx.Tensor.t(), keyword()) :: VerifyTree.t()
  def draft_tree(context_tokens, opts \\ []) when is_list(opts) do
    opts =
      Keyword.validate!(opts,
        max_ngram: @default_max_ngram,
        min_ngram: @default_min_ngram,
        draft_len: @default_draft_len,
        max_nodes: @default_max_nodes,
        max_branches: @default_max_branches,
        max_window: @default_max_window
      )

    max_ngram = validate_pos_int!(opts[:max_ngram], "PromptLookup.draft_tree/2 :max_ngram")
    min_ngram = validate_pos_int!(opts[:min_ngram], "PromptLookup.draft_tree/2 :min_ngram")

    if min_ngram > max_ngram do
      raise ArgumentError,
            "PromptLookup.draft_tree/2 requires :min_ngram (#{min_ngram}) <= :max_ngram (#{max_ngram})"
    end

    max_nodes =
      validate_int_range!(
        opts[:max_nodes],
        1,
        VerifyTree.max_nodes(),
        "PromptLookup.draft_tree/2 :max_nodes"
      )

    draft_len =
      validate_int_range!(
        opts[:draft_len],
        0,
        VerifyTree.max_nodes() - 1,
        "PromptLookup.draft_tree/2 :draft_len"
      )

    max_branches =
      validate_pos_int!(opts[:max_branches], "PromptLookup.draft_tree/2 :max_branches")

    max_window = validate_pos_int!(opts[:max_window], "PromptLookup.draft_tree/2 :max_window")

    tokens = normalize_context_tokens!(context_tokens, "PromptLookup.draft_tree/2")

    if tokens == [] do
      raise ArgumentError, "PromptLookup.draft_tree/2 requires non-empty context_tokens"
    end

    window = tail_window(tokens, max_window)
    n = length(window)
    seq = List.to_tuple(window)
    root_token = elem(seq, n - 1)

    if draft_len == 0 or max_nodes == 1 or n <= min_ngram do
      VerifyTree.from_chain(root_token, [])
    else
      upper_ngram = min(max_ngram, n - 1)
      candidates = collect_candidates(seq, n, upper_ngram, min_ngram, draft_len, max_branches)

      case candidates do
        [] ->
          VerifyTree.from_chain(root_token, [])

        [{cont, _ngram, _count, _pos}] ->
          VerifyTree.from_chain(root_token, Enum.take(cont, max_nodes - 1))

        many ->
          trie = build_prefix_trie(many)
          expand_trie_to_verify_tree(root_token, trie, max_nodes)
      end
    end
  end

  defp find_most_recent_match(_seq, _n, ngram, min_ngram) when ngram < min_ngram, do: nil

  defp find_most_recent_match(seq, n, ngram, min_ngram) do
    case scan_most_recent_for_ngram(seq, n, ngram, n - ngram - 1) do
      nil -> find_most_recent_match(seq, n, ngram - 1, min_ngram)
      start_idx -> start_idx
    end
  end

  defp scan_most_recent_for_ngram(_seq, _n, _ngram, pos) when pos < 0, do: nil

  defp scan_most_recent_for_ngram(seq, n, ngram, pos) do
    if suffix_matches?(seq, n, pos, ngram) do
      pos + ngram
    else
      scan_most_recent_for_ngram(seq, n, ngram, pos - 1)
    end
  end

  defp suffix_matches?(seq, n, pos, ngram) do
    # Check trailing token first for O(1) rejection on mismatches.
    if elem(seq, pos + ngram - 1) != elem(seq, n - 1) do
      false
    else
      suffix_matches_rest?(seq, pos, n - ngram, ngram - 1)
    end
  end

  defp suffix_matches_rest?(_seq, _pos, _suf_start, 0), do: true

  defp suffix_matches_rest?(seq, pos, suf_start, remaining) do
    idx = remaining - 1

    if elem(seq, pos + idx) == elem(seq, suf_start + idx) do
      suffix_matches_rest?(seq, pos, suf_start, idx)
    else
      false
    end
  end

  defp collect_candidates(seq, n, upper_ngram, min_ngram, draft_len, max_branches) do
    # Credit each historical continuation start once with its longest matching n-gram.
    {grouped, _seen_starts} =
      Enum.reduce(upper_ngram..min_ngram//-1, {%{}, MapSet.new()}, fn ngram, acc ->
        scan_all_for_ngram(seq, n, ngram, n - ngram - 1, draft_len, acc)
      end)

    grouped
    |> Enum.map(fn {cont, {best_ngram, count, best_pos}} ->
      {cont, best_ngram, count, best_pos}
    end)
    |> Enum.sort_by(
      fn {_cont, best_ngram, count, best_pos} -> {best_ngram, count, best_pos} end,
      :desc
    )
    |> Enum.take(max_branches)
  end

  defp scan_all_for_ngram(_seq, _n, _ngram, pos, _draft_len, acc) when pos < 0, do: acc

  defp scan_all_for_ngram(seq, n, ngram, pos, draft_len, {grouped, seen_starts}) do
    start_idx = pos + ngram

    next_acc =
      if not MapSet.member?(seen_starts, start_idx) and suffix_matches?(seq, n, pos, ngram) do
        cont = extract_slice(seq, start_idx, min(draft_len, n - start_idx))

        grouped_next =
          Map.update(grouped, cont, {ngram, 1, start_idx}, fn {old_ngram, count, old_pos} ->
            {max(old_ngram, ngram), count + 1, max(old_pos, start_idx)}
          end)

        {grouped_next, MapSet.put(seen_starts, start_idx)}
      else
        {grouped, seen_starts}
      end

    scan_all_for_ngram(seq, n, ngram, pos - 1, draft_len, next_acc)
  end

  # Trie node representation: %{token => %{ngram: int, count: int, pos: int, children: trie}}
  defp build_prefix_trie(candidates) do
    Enum.reduce(candidates, %{}, fn {cont, ngram, count, pos}, trie ->
      insert_trie_path(trie, cont, ngram, count, pos)
    end)
  end

  defp insert_trie_path(trie, [], _ngram, _count, _pos), do: trie

  defp insert_trie_path(trie, [tok | rest], ngram, count, pos) do
    entry =
      case Map.fetch(trie, tok) do
        {:ok, existing} ->
          %{
            ngram: max(existing.ngram, ngram),
            count: existing.count + count,
            pos: max(existing.pos, pos),
            children: insert_trie_path(existing.children, rest, ngram, count, pos)
          }

        :error ->
          %{
            ngram: ngram,
            count: count,
            pos: pos,
            children: insert_trie_path(%{}, rest, ngram, count, pos)
          }
      end

    Map.put(trie, tok, entry)
  end

  defp expand_trie_to_verify_tree(root_token, root_children, max_nodes) do
    initial_frontier =
      Enum.map(root_children, fn {tok, entry} ->
        {score_frontier(entry, 1, tok), 0, 1, tok, entry}
      end)

    {tokens_rev, parents_rev} =
      expand_frontier(initial_frontier, [root_token], [-1], 1, max_nodes)

    VerifyTree.new(Enum.reverse(tokens_rev), Enum.reverse(parents_rev))
  end

  defp expand_frontier([], tokens_rev, parents_rev, _count, _max_nodes) do
    {tokens_rev, parents_rev}
  end

  defp expand_frontier(_frontier, tokens_rev, parents_rev, count, max_nodes)
       when count >= max_nodes do
    {tokens_rev, parents_rev}
  end

  defp expand_frontier(frontier, tokens_rev, parents_rev, count, max_nodes) do
    [{_score, parent_idx, depth, tok, entry} | rest] =
      Enum.sort_by(frontier, &elem(&1, 0), :desc)

    new_idx = count
    next_depth = depth + 1

    child_items =
      Enum.map(entry.children, fn {child_tok, child_entry} ->
        {score_frontier(child_entry, next_depth, child_tok), new_idx, next_depth, child_tok,
         child_entry}
      end)

    expand_frontier(
      child_items ++ rest,
      [tok | tokens_rev],
      [parent_idx | parents_rev],
      count + 1,
      max_nodes
    )
  end

  # Prioritize higher n-gram specificity, shared-prefix support count, shallower depth,
  # more recent occurrence, and deterministic token tie-break.
  defp score_frontier(entry, depth, tok) do
    {entry.ngram, entry.count, -depth, entry.pos, -tok}
  end

  defp extract_slice(_seq, _start, 0), do: []

  defp extract_slice(seq, start, len) do
    for offset <- 0..(len - 1), do: elem(seq, start + offset)
  end

  defp tail_window(tokens, max_window) do
    len = length(tokens)
    if len > max_window, do: Enum.drop(tokens, len - max_window), else: tokens
  end

  defp normalize_context_tokens!(%Nx.Tensor{shape: {_}, type: {kind, _}} = tensor, caller)
       when kind in [:s, :u] do
    tokens = Nx.to_flat_list(tensor)
    validate_token_list!(tokens, caller)
    tokens
  end

  defp normalize_context_tokens!(%Nx.Tensor{} = tensor, caller) do
    raise ArgumentError,
          "#{caller} tensor context_tokens must be a 1D integer tensor, got shape #{inspect(tensor.shape)} type #{inspect(tensor.type)}"
  end

  defp normalize_context_tokens!(tokens, caller) when is_list(tokens) do
    validate_token_list!(tokens, caller)
    tokens
  end

  defp normalize_context_tokens!(other, caller) do
    raise ArgumentError,
          "#{caller} requires a list or 1D integer tensor for context_tokens, got #{inspect(other)}"
  end

  defp validate_token_list!(tokens, caller) do
    Enum.each(tokens, fn tok ->
      unless is_integer(tok) and tok >= 0 do
        raise ArgumentError,
              "#{caller} requires non-negative integer tokens, got #{inspect(tok)}"
      end
    end)
  end

  defp validate_pos_int!(val, label) do
    unless is_integer(val) and val >= 1 do
      raise ArgumentError, "#{label} must be a positive integer, got #{inspect(val)}"
    end

    val
  end

  defp validate_int_range!(val, lo, hi, label) do
    unless is_integer(val) and val >= lo and val <= hi do
      raise ArgumentError,
            "#{label} must be an integer in #{lo}..#{hi}, got #{inspect(val)}"
    end

    val
  end
end
