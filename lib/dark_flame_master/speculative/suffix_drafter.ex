defmodule DarkFlameMaster.Speculative.SuffixDrafter do
  @moduledoc """
  Fixed-capacity 2/4-gram hash ring suffix drafter with O(1) incremental append,
  O(1) hash lookup, backward longest-match extension, and frequency voting.

  Stores recent tokens in an immutable fixed-capacity `:array` ring buffer
  (`65_536` default, up to `1_048_576`) paired with bounded 2-gram and 4-gram
  hash indexes. Ring overwrites evict expired start positions in O(1), keeping
  memory and per-step latency strictly bounded regardless of stream length.

  `propose/3` returns both linear draft `:tokens` and a weighted `%VerifyTree{}`
  with per-node empirical probability, margin, and entropy statistics. Implements
  `DarkFlameMaster.Speculative.NeuralDrafter` (`draft/3`, `commit_path/3`,
  `advance/2`) for direct integration with `DraftAhead` via `to_drafter/1`.
  """

  @behaviour DarkFlameMaster.Speculative.NeuralDrafter

  import Bitwise, only: [bor: 2, bsl: 2]

  alias DarkFlameMaster.Speculative.VerifyTree

  @default_capacity 65_536
  @min_capacity 16
  @max_capacity 1_048_576
  @pack_limit 536_870_912

  @enforce_keys [
    :capacity,
    :max_bucket_size,
    :max_match_len,
    :default_draft_len,
    :default_max_nodes,
    :draft_ahead_branches,
    :total_written,
    :ring,
    :index2,
    :index4
  ]
  defstruct @enforce_keys

  @type t :: %__MODULE__{
          capacity: pos_integer(),
          max_bucket_size: pos_integer(),
          max_match_len: pos_integer(),
          default_draft_len: non_neg_integer(),
          default_max_nodes: pos_integer(),
          draft_ahead_branches: pos_integer(),
          total_written: non_neg_integer(),
          ring: :array.array(non_neg_integer()),
          index2: %{optional(term()) => [non_neg_integer()]},
          index4: %{optional(term()) => [non_neg_integer()]}
        }

  @type proposal :: %{
          tokens: [non_neg_integer()],
          tree: VerifyTree.t() | nil,
          node_probs: [float()],
          node_margins: [float()],
          node_entropies: [float()],
          matched_ngram: non_neg_integer(),
          match_count: non_neg_integer()
        }

  @doc """
  Creates an empty fixed-capacity `%SuffixDrafter{}`.

  Options: `:capacity` (`16..1_048_576`, default `65_536`), `:max_bucket_size`
  (`1..64`, default `16`), `:max_match_len` (`4..128`, default `32`),
  `:draft_len` (`0..31`, default `8`), `:max_nodes` (`1..32`, default `16`),
  `:draft_ahead_branches` (`1..4`, default `1`).
  """
  @spec new(keyword()) :: t()
  def new(opts \\ []) when is_list(opts) do
    opts =
      Keyword.validate!(opts,
        capacity: @default_capacity,
        max_bucket_size: 16,
        max_match_len: 32,
        draft_len: 8,
        max_nodes: 16,
        draft_ahead_branches: 1
      )

    cap = check_range!(opts[:capacity], @min_capacity, @max_capacity, ":capacity")
    bucket = check_range!(opts[:max_bucket_size], 1, 64, ":max_bucket_size")
    match_len = check_range!(opts[:max_match_len], 4, 128, ":max_match_len")
    draft_len = check_range!(opts[:draft_len], 0, VerifyTree.max_nodes() - 1, ":draft_len")
    max_nodes = check_range!(opts[:max_nodes], 1, VerifyTree.max_nodes(), ":max_nodes")
    branches = check_range!(opts[:draft_ahead_branches], 1, 4, ":draft_ahead_branches")

    %__MODULE__{
      capacity: cap,
      max_bucket_size: bucket,
      max_match_len: match_len,
      default_draft_len: draft_len,
      default_max_nodes: max_nodes,
      draft_ahead_branches: branches,
      total_written: 0,
      ring: :array.new(cap, fixed: true, default: 0),
      index2: %{},
      index4: %{}
    }
  end

  @doc "Creates a `%SuffixDrafter{}` pre-populated with `tokens`."
  @spec from_tokens([non_neg_integer()] | Nx.Tensor.t(), keyword()) :: t()
  def from_tokens(tokens, opts \\ []) when is_list(opts), do: opts |> new() |> append(tokens)

  @doc "Returns `{SuffixDrafter, drafter}` for `DraftAhead.new/2`."
  @spec to_drafter(t()) :: {module(), t()}
  def to_drafter(%__MODULE__{} = drafter), do: {__MODULE__, drafter}

  @doc "Incrementally appends one token, a token list, or a 1D integer tensor in O(1)/token."
  @spec append(t(), non_neg_integer() | [non_neg_integer()] | Nx.Tensor.t()) :: t()
  def append(%__MODULE__{} = d, token) when is_integer(token) and token >= 0,
    do: append_one(d, token)

  def append(%__MODULE__{} = d, []), do: d

  def append(%__MODULE__{} = d, tokens) when is_list(tokens) do
    Enum.reduce(tokens, d, fn tok, acc ->
      unless is_integer(tok) and tok >= 0 do
        raise ArgumentError,
              "SuffixDrafter.append/2 requires non-negative ints, got #{inspect(tok)}"
      end

      append_one(acc, tok)
    end)
  end

  def append(%__MODULE__{} = d, %Nx.Tensor{shape: {_}, type: {k, _}} = t) when k in [:s, :u],
    do: append(d, Nx.to_flat_list(t))

  def append(%__MODULE__{}, other) do
    raise ArgumentError, "SuffixDrafter.append/2 invalid input: #{inspect(other)}"
  end

  @doc "Returns live ring occupancy (`<= capacity`)."
  @spec size(t()) :: non_neg_integer()
  def size(%__MODULE__{total_written: total, capacity: cap}), do: min(total, cap)

  @doc "Returns bounded occupancy and BEAM heap memory statistics."
  @spec stats(t()) :: map()
  def stats(%__MODULE__{} = d) do
    %{
      size: size(d),
      capacity: d.capacity,
      total_written: d.total_written,
      index2_keys: map_size(d.index2),
      index4_keys: map_size(d.index4),
      memory_bytes: :erts_debug.flat_size(d) * :erlang.system_info(:wordsize)
    }
  end

  @doc """
  Proposes linear draft tokens and a weighted `%VerifyTree{}` matching the
  current suffix (or an uncommitted `root_token` / explicit suffix query).

  Options: `:draft_len` (`0..31`), `:max_nodes` (`1..32`), `:max_match_len`
  (`4..128`), `:min_ngram` (`2` or `4`, default `2`), `:mode` (`:tree` or `:chain`).
  """
  @spec propose(t()) :: proposal()
  def propose(%__MODULE__{} = d), do: propose_tail(d, [])

  @spec propose(t(), non_neg_integer() | [non_neg_integer()] | Nx.Tensor.t() | keyword()) ::
          proposal()
  def propose(%__MODULE__{} = d, root) when is_integer(root) and root >= 0,
    do: propose_with_root(d, root, [])

  def propose(%__MODULE__{} = d, %Nx.Tensor{} = t), do: propose(d, t, [])

  def propose(%__MODULE__{} = d, list) when is_list(list) do
    if Keyword.keyword?(list), do: propose_tail(d, list), else: propose_explicit(d, list, [])
  end

  def propose(%__MODULE__{}, other),
    do: raise(ArgumentError, "SuffixDrafter.propose/2 invalid argument: #{inspect(other)}")

  @spec propose(t(), non_neg_integer() | [non_neg_integer()] | Nx.Tensor.t(), keyword()) ::
          proposal()
  def propose(%__MODULE__{} = d, root, opts)
      when is_integer(root) and root >= 0 and is_list(opts),
      do: propose_with_root(d, root, opts)

  def propose(%__MODULE__{} = d, %Nx.Tensor{shape: {_}, type: {k, _}} = t, opts)
      when k in [:s, :u] and is_list(opts),
      do: propose_explicit(d, Nx.to_flat_list(t), opts)

  def propose(%__MODULE__{} = d, tokens, opts) when is_list(tokens) and is_list(opts),
    do: propose_explicit(d, tokens, opts)

  def propose(%__MODULE__{}, q, opts) do
    raise ArgumentError, "SuffixDrafter.propose/3 invalid args: #{inspect(q)}, #{inspect(opts)}"
  end

  ## NeuralDrafter behaviour

  @impl true
  def draft(%__MODULE__{} = state, root_token, opts \\ [])
      when is_integer(root_token) and root_token >= 0 and is_list(opts) do
    max_nodes = Keyword.get(opts, :max_nodes, state.default_max_nodes)
    max_depth = Keyword.get(opts, :max_depth, max_nodes - 1)
    branches = Keyword.get(opts, :draft_ahead_branches, state.draft_ahead_branches)

    prop =
      propose_with_root(state, root_token,
        draft_len: min(max_depth, max_nodes - 1),
        max_nodes: max_nodes
      )

    continuations = predict_continuations(state, prop.tree, branches)

    {:ok, %{tree: prop.tree, draft_probs: nil, shortlist: nil, continuations: continuations},
     state}
  end

  @impl true
  def commit_path(%__MODULE__{} = state, _accept_path, accepted_tokens)
      when is_list(accepted_tokens),
      do: {:ok, append(state, accepted_tokens)}

  @impl true
  def advance(%__MODULE__{} = state, committed_tokens) when is_list(committed_tokens),
    do: {:ok, append(state, committed_tokens)}

  ## O(1) ring append & eviction

  defp append_one(%__MODULE__{} = d, token) do
    cap = d.capacity
    pos = d.total_written
    ring0 = d.ring

    {idx2_1, idx4_1} =
      if pos >= cap do
        evict_at(ring0, cap, pos - cap, d.index2, d.index4)
      else
        {d.index2, d.index4}
      end

    ring1 = :array.set(rem(pos, cap), token, ring0)

    idx2_2 =
      if pos >= 1 do
        t0 = ring_get(ring1, cap, pos - 1)
        insert_bucket(idx2_1, key2(t0, token), pos - 1, d.max_bucket_size)
      else
        idx2_1
      end

    idx4_2 =
      if pos >= 3 do
        t0 = ring_get(ring1, cap, pos - 3)
        t1 = ring_get(ring1, cap, pos - 2)
        t2 = ring_get(ring1, cap, pos - 1)
        insert_bucket(idx4_1, key4(t0, t1, t2, token), pos - 3, d.max_bucket_size)
      else
        idx4_1
      end

    %{d | total_written: pos + 1, ring: ring1, index2: idx2_2, index4: idx4_2}
  end

  defp evict_at(ring, cap, evict_pos, idx2, idx4) do
    t0 = ring_get(ring, cap, evict_pos)
    t1 = ring_get(ring, cap, evict_pos + 1)
    t2 = ring_get(ring, cap, evict_pos + 2)
    t3 = ring_get(ring, cap, evict_pos + 3)

    {delete_from_bucket(idx2, key2(t0, t1), evict_pos),
     delete_from_bucket(idx4, key4(t0, t1, t2, t3), evict_pos)}
  end

  defp insert_bucket(index, key, pos, max_size) do
    case Map.fetch(index, key) do
      :error -> Map.put(index, key, [pos])
      {:ok, bucket} -> Map.put(index, key, prepend_capped(bucket, pos, max_size))
    end
  end

  defp prepend_capped(_bucket, pos, 1), do: [pos]
  defp prepend_capped(bucket, pos, max_size), do: [pos | take_at_most(bucket, max_size - 1)]

  defp take_at_most([], _n), do: []
  defp take_at_most(_list, 0), do: []
  defp take_at_most([h | t], n), do: [h | take_at_most(t, n - 1)]

  defp delete_from_bucket(index, key, pos) do
    case Map.fetch(index, key) do
      :error ->
        index

      {:ok, bucket} ->
        case List.delete(bucket, pos) do
          [] -> Map.delete(index, key)
          rest -> Map.put(index, key, rest)
        end
    end
  end

  ## Query & weighted voting

  defp propose_tail(%__MODULE__{total_written: 0} = d, opts) do
    _ = validate_propose_opts!(opts, d)
    empty_proposal(nil)
  end

  defp propose_tail(%__MODULE__{} = d, opts) do
    cfg = validate_propose_opts!(opts, d)
    root = ring_get(d.ring, d.capacity, d.total_written - 1)
    q_len = min(size(d), cfg.max_match_len)

    if cfg.draft_len == 0 or q_len < cfg.min_ngram do
      empty_proposal(root)
    else
      query =
        extract_ring_list(d.ring, d.capacity, d.total_written - q_len, q_len) |> List.to_tuple()

      run_lookup(d, query, root, cfg)
    end
  end

  defp propose_with_root(%__MODULE__{} = d, root, opts) do
    cfg = validate_propose_opts!(opts, d)
    hist_len = min(size(d), cfg.max_match_len - 1)

    if cfg.draft_len == 0 or hist_len + 1 < cfg.min_ngram or d.total_written < cfg.min_ngram do
      empty_proposal(root)
    else
      hist = extract_ring_list(d.ring, d.capacity, d.total_written - hist_len, hist_len)
      run_lookup(d, List.to_tuple(hist ++ [root]), root, cfg)
    end
  end

  defp propose_explicit(%__MODULE__{} = d, tokens, opts) do
    cfg = validate_propose_opts!(opts, d)
    validate_token_list!(tokens)

    case tokens do
      [] ->
        empty_proposal(nil)

      _ ->
        len = length(tokens)

        tail =
          if len > cfg.max_match_len, do: Enum.drop(tokens, len - cfg.max_match_len), else: tokens

        query = List.to_tuple(tail)
        root = elem(query, tuple_size(query) - 1)

        if cfg.draft_len == 0 or tuple_size(query) < cfg.min_ngram or
             d.total_written < cfg.min_ngram do
          empty_proposal(root)
        else
          run_lookup(d, query, root, cfg)
        end
    end
  end

  defp run_lookup(d, query, root, cfg) do
    q_len = tuple_size(query)
    total = d.total_written
    oldest = max(0, total - d.capacity)

    hits4 =
      if q_len >= 4 do
        k4 =
          key4(
            elem(query, q_len - 4),
            elem(query, q_len - 3),
            elem(query, q_len - 2),
            elem(query, q_len - 1)
          )

        case Map.fetch(d.index4, k4) do
          {:ok, starts} ->
            score_4gram_hits(
              starts,
              d.ring,
              d.capacity,
              total,
              oldest,
              query,
              q_len,
              cfg.max_match_len
            )

          :error ->
            []
        end
      else
        []
      end

    hits =
      cond do
        hits4 != [] ->
          hits4

        cfg.min_ngram <= 2 and q_len >= 2 ->
          k2 = key2(elem(query, q_len - 2), elem(query, q_len - 1))

          case Map.fetch(d.index2, k2) do
            {:ok, starts} ->
              score_2gram_hits(starts, d.ring, d.capacity, total, oldest, query, q_len)

            :error ->
              []
          end

        true ->
          []
      end

    if hits == [], do: empty_proposal(root), else: build_proposal(d, root, hits, cfg)
  end

  defp score_4gram_hits(starts, ring, cap, total, oldest, query, q_len, max_len) do
    Enum.reduce(starts, [], fn start_pos, acc ->
      cont = start_pos + 4

      if cont < total do
        [
          {cont, extend_backward(ring, cap, start_pos, oldest, query, q_len - 4, 4, max_len)}
          | acc
        ]
      else
        acc
      end
    end)
  end

  defp score_2gram_hits(starts, ring, cap, total, oldest, query, q_len) do
    Enum.reduce(starts, [], fn start_pos, acc ->
      cont = start_pos + 2

      if cont < total do
        ml =
          if q_len >= 3 and start_pos > oldest and
               ring_get(ring, cap, start_pos - 1) == elem(query, q_len - 3),
             do: 3,
             else: 2

        [{cont, ml} | acc]
      else
        acc
      end
    end)
  end

  defp extend_backward(_ring, _cap, sp, oldest, _q, qi, ml, max_len)
       when ml >= max_len or sp <= oldest or qi <= 0,
       do: ml

  defp extend_backward(ring, cap, sp, oldest, q, qi, ml, max_len) do
    if ring_get(ring, cap, sp - 1) == elem(q, qi - 1) do
      extend_backward(ring, cap, sp - 1, oldest, q, qi - 1, ml + 1, max_len)
    else
      ml
    end
  end

  defp build_proposal(d, root, matched, cfg) do
    {trie, max_ng, count} =
      Enum.reduce(matched, {%{}, 0, 0}, fn {cont_start, ml}, {t_acc, best_ng, cnt} ->
        len = min(cfg.draft_len, d.total_written - cont_start)

        if len <= 0 do
          {t_acc, best_ng, cnt}
        else
          cont = extract_ring_list(d.ring, d.capacity, cont_start, len)
          {insert_vote(t_acc, cont, ml, ml * ml * 1.0, cont_start), max(best_ng, ml), cnt + 1}
        end
      end)

    if count == 0 do
      empty_proposal(root)
    else
      linear = extract_linear(trie, cfg.draft_len)

      {tree, probs, margins, entropies} =
        case cfg.mode do
          :chain ->
            chain = Enum.take(linear, max(cfg.max_nodes - 1, 0))
            {ps, ms, es} = compute_chain_stats(trie, chain)
            {VerifyTree.from_chain(root, chain), ps, ms, es}

          :tree ->
            expand_voted_trie(root, trie, cfg.max_nodes)
        end

      %{
        tokens: linear,
        tree: tree,
        node_probs: probs,
        node_margins: margins,
        node_entropies: entropies,
        matched_ngram: max_ng,
        match_count: count
      }
    end
  end

  defp insert_vote(trie, [], _ml, _w, _pos), do: trie

  defp insert_vote(trie, [tok | rest], ml, w, pos) do
    entry =
      case Map.fetch(trie, tok) do
        {:ok, cur} ->
          %{
            ngram: max(cur.ngram, ml),
            weight: cur.weight + w,
            count: cur.count + 1,
            pos: max(cur.pos, pos),
            children: insert_vote(cur.children, rest, ml, w, pos)
          }

        :error ->
          %{
            ngram: ml,
            weight: w,
            count: 1,
            pos: pos,
            children: insert_vote(%{}, rest, ml, w, pos)
          }
      end

    Map.put(trie, tok, entry)
  end

  defp extract_linear(_trie, 0), do: []
  defp extract_linear(trie, _rem) when map_size(trie) == 0, do: []

  defp extract_linear(trie, rem) do
    {tok, entry} = Enum.max_by(trie, fn {t, e} -> {e.weight, e.ngram, e.count, e.pos, -t} end)
    [tok | extract_linear(entry.children, rem - 1)]
  end

  defp compute_chain_stats(trie, chain) do
    {ps, ms, es, _} =
      Enum.reduce(chain, {[1.0], [0.0], [0.0], trie}, fn tok, {p_acc, m_acc, e_acc, cmap} ->
        {total_w, top1, top2, ent} = dist_stats(cmap)
        entry = Map.fetch!(cmap, tok)
        cp = entry.weight / total_w
        mg = if cp >= top1 - 1.0e-12, do: max(0.0, top1 - top2), else: cp - top1
        {[cp | p_acc], [mg | m_acc], [ent | e_acc], entry.children}
      end)

    {Enum.reverse(ps), Enum.reverse(ms), Enum.reverse(es)}
  end

  defp expand_voted_trie(root, _children, 1),
    do: {VerifyTree.from_chain(root, []), [1.0], [0.0], [0.0]}

  defp expand_voted_trie(root, root_children, max_nodes) do
    frontier = frontier_items(root_children, 0, 1, 1.0)
    {ts, ps, prs, ms, es} = expand_loop(frontier, [root], [-1], [1.0], [0.0], [0.0], 1, max_nodes)

    {VerifyTree.new(Enum.reverse(ts), Enum.reverse(ps)), Enum.reverse(prs), Enum.reverse(ms),
     Enum.reverse(es)}
  end

  defp frontier_items(cmap, _par, _depth, _pmass) when map_size(cmap) == 0, do: []

  defp frontier_items(cmap, par, depth, pmass) do
    {total_w, top1, top2, ent} = dist_stats(cmap)

    Enum.map(cmap, fn {tok, e} ->
      cp = e.weight / total_w
      cm = pmass * cp
      mg = if cp >= top1 - 1.0e-12, do: max(0.0, top1 - top2), else: cp - top1
      {{cm, e.weight, e.ngram, -depth, e.pos, -tok}, par, depth, tok, e, cp, cm, mg, ent}
    end)
  end

  defp expand_loop([], ts, ps, prs, ms, es, _cnt, _max), do: {ts, ps, prs, ms, es}
  defp expand_loop(_f, ts, ps, prs, ms, es, cnt, max) when cnt >= max, do: {ts, ps, prs, ms, es}

  defp expand_loop(frontier, ts, ps, prs, ms, es, cnt, max) do
    [{_sc, par, depth, tok, entry, cp, cm, mg, ent} | rest] =
      Enum.sort_by(frontier, &elem(&1, 0), :desc)

    kids = frontier_items(entry.children, cnt, depth + 1, cm)

    expand_loop(
      kids ++ rest,
      [tok | ts],
      [par | ps],
      [cp | prs],
      [mg | ms],
      [ent | es],
      cnt + 1,
      max
    )
  end

  defp dist_stats(cmap) do
    weights = Enum.map(cmap, fn {_t, e} -> e.weight end)
    total_w = max(Enum.sum(weights), 1.0e-12)

    {t1, t2, ent} =
      Enum.reduce(weights, {0.0, 0.0, 0.0}, fn w, {a1, a2, h} ->
        p = w / total_w
        hn = if p > 1.0e-12, do: h - p * :math.log(p), else: h

        cond do
          p >= a1 -> {p, a1, hn}
          p > a2 -> {a1, p, hn}
          true -> {a1, a2, hn}
        end
      end)

    {total_w, t1, t2, ent}
  end

  defp predict_continuations(_state, %VerifyTree{size: 1}, _branches), do: []

  defp predict_continuations(state, %VerifyTree{size: sz} = tree, branches) do
    0..(sz - 1)
    |> Enum.filter(&(Map.get(tree.children, &1, []) == []))
    |> Enum.sort_by(&{Enum.at(tree.depths, &1), -&1}, :desc)
    |> Enum.reduce_while([], fn leaf, acc ->
      if length(acc) >= branches do
        {:halt, acc}
      else
        path = VerifyTree.ancestors(tree, leaf)
        ptoks = VerifyTree.path_tokens(tree, path)
        hlen = min(size(state), max(state.max_match_len - length(ptoks), 0))
        hist = extract_ring_list(state.ring, state.capacity, state.total_written - hlen, hlen)

        case propose_explicit(state, hist ++ ptoks, draft_len: 1, mode: :chain) do
          %{tokens: [bonus]} -> {:cont, [{path, bonus} | acc]}
          _ -> {:cont, acc}
        end
      end
    end)
    |> Enum.reverse()
  end

  defp empty_proposal(nil),
    do: %{
      tokens: [],
      tree: nil,
      node_probs: [],
      node_margins: [],
      node_entropies: [],
      matched_ngram: 0,
      match_count: 0
    }

  defp empty_proposal(root),
    do: %{
      tokens: [],
      tree: VerifyTree.from_chain(root, []),
      node_probs: [1.0],
      node_margins: [0.0],
      node_entropies: [0.0],
      matched_ngram: 0,
      match_count: 0
    }

  ## Ring, key & validation helpers

  defp ring_get(ring, cap, abs_pos), do: :array.get(rem(abs_pos, cap), ring)
  defp extract_ring_list(_ring, _cap, _start, len) when len <= 0, do: []

  defp extract_ring_list(ring, cap, start, len),
    do: for(i <- 0..(len - 1), do: ring_get(ring, cap, start + i))

  defp key2(t0, t1) when t0 < @pack_limit and t1 < @pack_limit, do: bor(bsl(t0, 29), t1)
  defp key2(t0, t1), do: {t0, t1}

  defp key4(t0, t1, t2, t3)
       when t0 < @pack_limit and t1 < @pack_limit and t2 < @pack_limit and t3 < @pack_limit,
       do: {bor(bsl(t0, 29), t1), bor(bsl(t2, 29), t3)}

  defp key4(t0, t1, t2, t3), do: {t0, t1, t2, t3}

  defp validate_propose_opts!(opts, d) do
    opts =
      Keyword.validate!(opts,
        draft_len: d.default_draft_len,
        max_nodes: d.default_max_nodes,
        max_match_len: d.max_match_len,
        min_ngram: 2,
        mode: :tree
      )

    unless opts[:min_ngram] in [2, 4] do
      raise ArgumentError,
            "SuffixDrafter.propose :min_ngram must be 2 or 4, got #{inspect(opts[:min_ngram])}"
    end

    unless opts[:mode] in [:tree, :chain] do
      raise ArgumentError,
            "SuffixDrafter.propose :mode must be :tree or :chain, got #{inspect(opts[:mode])}"
    end

    %{
      draft_len: check_range!(opts[:draft_len], 0, VerifyTree.max_nodes() - 1, ":draft_len"),
      max_nodes: check_range!(opts[:max_nodes], 1, VerifyTree.max_nodes(), ":max_nodes"),
      max_match_len: check_range!(opts[:max_match_len], 4, 128, ":max_match_len"),
      min_ngram: opts[:min_ngram],
      mode: opts[:mode]
    }
  end

  defp validate_token_list!(tokens) do
    Enum.each(tokens, fn tok ->
      unless is_integer(tok) and tok >= 0 do
        raise ArgumentError,
              "SuffixDrafter requires non-negative integer tokens, got #{inspect(tok)}"
      end
    end)
  end

  defp check_range!(val, lo, hi, label) do
    unless is_integer(val) and val >= lo and val <= hi do
      raise ArgumentError, "SuffixDrafter #{label} must be in #{lo}..#{hi}, got #{inspect(val)}"
    end

    val
  end
end
