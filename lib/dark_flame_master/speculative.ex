defmodule DarkFlameMaster.Speculative do
  @moduledoc """
  Model-agnostic speculative verification core for linear chains and general
  branching trees (`M <= 32` nodes).

  Provides:

    * `verify_greedy/2` - lossless deterministic tree acceptance guaranteeing
      exact token-for-token equivalence with single-token greedy decoding
    * `verify_stochastic/5` - lossless speculative rejection sampling along a
      tree with residual distribution adjustment across rejected siblings
    * `DarkFlameMaster.Speculative.VerifyBudget` - adaptive cost controller
      balancing EMA acceptance rate against measured decode/verify/draft latencies
    * `DarkFlameMaster.Speculative.VerifyTree` - topological tree builder and
      tensor ABI adapters
    * `DarkFlameMaster.Speculative.PromptLookup` - opt-in suffix-matching drafter
  """

  alias DarkFlameMaster.Speculative.{VerifyBudget, VerifyTree}

  @default_eps 1.0e-12

  @type greedy_result :: %{
          accept_path: [non_neg_integer()],
          committed_tokens: [non_neg_integer()],
          bonus_token: non_neg_integer(),
          accepted_drafts: non_neg_integer(),
          total_emitted: pos_integer()
        }

  @type stochastic_result :: %{
          accept_path: [non_neg_integer()],
          committed_tokens: [non_neg_integer()],
          bonus_token: non_neg_integer(),
          accepted_drafts: non_neg_integer(),
          total_emitted: pos_integer(),
          rng_state: term()
        }

  @type probs_input :: Nx.Tensor.t() | [[number()]]
  @type rng_input :: [float()] | Nx.Tensor.t() | :rand.state() | integer()

  @doc """
  Performs lossless greedy verification over `tree` given `target_next_tokens`
  (a length-`M` list or 1D integer `Nx.Tensor` where index `i` is the target's
  `argmax(logits[i])` predicted after node `i`).

  Always commits root node `0` into `accept_path`. Starting from `node = 0` with
  `next = target_next_tokens[0]`, repeatedly transitions to a direct child `c`
  of `node` whenever `tree.tokens[c] == next`, advancing `next = target_next_tokens[c]`.

  Returns:

    * `:accept_path` - accepted node indices starting at `0` (length `a >= 1`)
    * `:committed_tokens` - `a - 1` accepted draft tokens followed by `:bonus_token`
    * `:bonus_token` - target prediction after the last accepted node
    * `:accepted_drafts` - `a - 1`
    * `:total_emitted` - `a`
  """
  @spec verify_greedy(VerifyTree.t(), [non_neg_integer()] | Nx.Tensor.t()) :: greedy_result()
  def verify_greedy(%VerifyTree{size: size} = tree, target_next_tokens) do
    targets = normalize_target_tokens!(target_next_tokens, size)
    tokens_tuple = List.to_tuple(tree.tokens)
    targets_tuple = List.to_tuple(targets)

    walk_greedy(
      0,
      elem(targets_tuple, 0),
      [0],
      [],
      tree.children,
      tokens_tuple,
      targets_tuple
    )
  end

  @doc """
  Performs lossless stochastic speculative rejection sampling over `tree`.

  For each visited node `node` (starting at root `0`), initializes the residual
  target distribution `p_res = target_probs[node]` and sequentially tests each
  child `c` in `tree.children[node]`:

    1. Draw `u ~ Uniform(0, 1)`.
    2. Accept `c` when `p_res(tok_c) > 0` and
       `u < min(1.0, p_res(tok_c) / max(p_draft(tok_c), eps))`.
    3. On acceptance, append `c` to `accept_path` and continue at `c` with
       `p_res = target_probs[c]`.
    4. On rejection, update `p_res = norm(max(0, p_res - p_draft))` and test
       the next sibling.
    5. When all children of `node` are rejected (or `node` is a leaf), sample
       `bonus_token` from `p_res` via inverse CDF and stop.

  ## Arguments

    * `tree` - `%VerifyTree{}` of size `M`
    * `target_probs` - `{M, V}` float `Nx.Tensor` or list of `M` probability rows
      of length `V`, where row `i` is the target next-token distribution after node `i`
    * `draft_probs` - `{M, V}` float `Nx.Tensor` or list of `M` probability rows
      of length `V` (aligned with `target_probs` by parent node by default)
    * `rng_state_or_uniforms` - one of:
      * a list of pre-generated uniform floats in `[0.0, 1.0)`
      * a 1D float `Nx.Tensor` of pre-generated uniform floats
      * an `Nx.Random.key` (`{2}` `:u32` tensor)
      * an Erlang `:rand.state()` tuple
      * an integer seed (seeded via `:rand.seed_s(:exsss, seed)`)

  ## Options

    * `:eps` - positive denominator and mass floor (default `1.0e-12`)
    * `:sibling_sampling` - `:independent` (default, i.i.d. draws from `draft_probs[node]`)
      or `:without_replacement` (conditions subsequent sibling draft distributions on
      excluding previously rejected sibling tokens)
    * `:draft_indexing` - `:parent` (default, row `node` gives the draft distribution
      for children of `node`) or `:child` (row `child` gives the draft distribution
      from which `tree.tokens[child]` was sampled; row `0` is unused)
  """
  @spec verify_stochastic(VerifyTree.t(), probs_input(), probs_input(), rng_input(), keyword()) ::
          stochastic_result()
  def verify_stochastic(
        %VerifyTree{size: size} = tree,
        target_probs,
        draft_probs,
        rng_state_or_uniforms,
        opts \\ []
      )
      when is_list(opts) do
    opts =
      Keyword.validate!(opts,
        eps: @default_eps,
        sibling_sampling: :independent,
        draft_indexing: :parent
      )

    eps = opts[:eps]
    sibling_sampling = opts[:sibling_sampling]
    draft_indexing = opts[:draft_indexing]

    unless is_number(eps) and eps > 0 do
      raise ArgumentError,
            "Speculative.verify_stochastic/5 :eps must be a positive number, got #{inspect(eps)}"
    end

    unless sibling_sampling in [:independent, :without_replacement] do
      raise ArgumentError,
            "Speculative.verify_stochastic/5 :sibling_sampling must be :independent or :without_replacement, got #{inspect(sibling_sampling)}"
    end

    unless draft_indexing in [:parent, :child] do
      raise ArgumentError,
            "Speculative.verify_stochastic/5 :draft_indexing must be :parent or :child, got #{inspect(draft_indexing)}"
    end

    {t_rows, vocab} = normalize_prob_matrix!(target_probs, size, :target, eps)
    {d_rows, d_vocab} = normalize_prob_matrix!(draft_probs, size, :draft, eps)

    if d_vocab != vocab do
      raise ArgumentError,
            "Speculative.verify_stochastic/5 vocab mismatch between target_probs (#{vocab}) and draft_probs (#{d_vocab})"
    end

    validate_tree_vocab!(tree, vocab)

    tokens_tuple = List.to_tuple(tree.tokens)
    t_tuple = List.to_tuple(t_rows)
    d_tuple = List.to_tuple(d_rows)
    rng = init_rng!(rng_state_or_uniforms, size)

    walk_stochastic(
      0,
      [0],
      [],
      tree.children,
      tokens_tuple,
      t_tuple,
      d_tuple,
      rng,
      %{eps: eps * 1.0, sibling_sampling: sibling_sampling, draft_indexing: draft_indexing}
    )
  end

  @doc """
  Delegates to `DarkFlameMaster.Speculative.VerifyBudget.recommend_draft_len/1`.
  """
  @spec recommend_draft_len(VerifyBudget.t()) :: non_neg_integer()
  defdelegate recommend_draft_len(budget), to: VerifyBudget

  ## Greedy walk

  defp walk_greedy(
         node,
         next_tok,
         accept_path_rev,
         committed_rev,
         children,
         tokens_tuple,
         targets_tuple
       ) do
    kids = Map.get(children, node, [])

    case Enum.find(kids, fn child -> elem(tokens_tuple, child) == next_tok end) do
      nil ->
        accept_path = Enum.reverse(accept_path_rev)
        committed_tokens = Enum.reverse([next_tok | committed_rev])
        total = length(accept_path)

        %{
          accept_path: accept_path,
          committed_tokens: committed_tokens,
          bonus_token: next_tok,
          accepted_drafts: total - 1,
          total_emitted: total
        }

      child ->
        walk_greedy(
          child,
          elem(targets_tuple, child),
          [child | accept_path_rev],
          [next_tok | committed_rev],
          children,
          tokens_tuple,
          targets_tuple
        )
    end
  end

  ## Stochastic walk

  defp walk_stochastic(
         node,
         accept_path_rev,
         committed_rev,
         children,
         tokens_tuple,
         t_tuple,
         d_tuple,
         rng,
         cfg
       ) do
    p_res = elem(t_tuple, node)
    kids = Map.get(children, node, [])

    case test_siblings(kids, node, p_res, MapSet.new(), tokens_tuple, d_tuple, rng, cfg) do
      {:accepted, child, tok, rng_next} ->
        walk_stochastic(
          child,
          [child | accept_path_rev],
          [tok | committed_rev],
          children,
          tokens_tuple,
          t_tuple,
          d_tuple,
          rng_next,
          cfg
        )

      {:rejected, final_p_res, rng_next} ->
        {u_bonus, rng_final} = draw_uniform!(rng_next)
        bonus_tok = sample_categorical(final_p_res, u_bonus)
        accept_path = Enum.reverse(accept_path_rev)
        committed_tokens = Enum.reverse([bonus_tok | committed_rev])
        total = length(accept_path)

        %{
          accept_path: accept_path,
          committed_tokens: committed_tokens,
          bonus_token: bonus_tok,
          accepted_drafts: total - 1,
          total_emitted: total,
          rng_state: finalize_rng(rng_final)
        }
    end
  end

  defp test_siblings([], _node, p_res, _excluded, _tokens_tuple, _d_tuple, rng, _cfg) do
    {:rejected, p_res, rng}
  end

  defp test_siblings(
         [child | rest],
         node,
         p_res,
         excluded,
         tokens_tuple,
         d_tuple,
         rng,
         cfg
       ) do
    tok = elem(tokens_tuple, child)
    raw_q = if cfg.draft_indexing == :child, do: elem(d_tuple, child), else: elem(d_tuple, node)

    q_dist =
      case cfg.sibling_sampling do
        :independent ->
          raw_q

        :without_replacement ->
          condition_excluding(raw_q, excluded, cfg.eps)
      end

    p_tok = elem(p_res, tok)
    q_tok = elem(q_dist, tok)

    accept_prob =
      if p_tok <= 0.0 do
        0.0
      else
        min(1.0, p_tok / max(q_tok, cfg.eps))
      end

    {u, rng_next} = draw_uniform!(rng)

    if u < accept_prob do
      {:accepted, child, tok, rng_next}
    else
      p_next = residual_distribution(p_res, q_dist, cfg.eps)
      excluded_next = MapSet.put(excluded, tok)
      test_siblings(rest, node, p_next, excluded_next, tokens_tuple, d_tuple, rng_next, cfg)
    end
  end

  defp condition_excluding(q_tuple, excluded, eps) do
    if MapSet.size(excluded) == 0 do
      q_tuple
    else
      vocab = tuple_size(q_tuple)

      {vals_rev, sum} =
        Enum.reduce(0..(vocab - 1), {[], 0.0}, fn v, {acc, s} ->
          val = if MapSet.member?(excluded, v), do: 0.0, else: elem(q_tuple, v)
          {[val | acc], s + val}
        end)

      if sum > eps do
        vals_rev |> Enum.reverse() |> Enum.map(&(&1 / sum)) |> List.to_tuple()
      else
        List.duplicate(0.0, vocab) |> List.to_tuple()
      end
    end
  end

  defp residual_distribution(p_tuple, q_tuple, eps) do
    vocab = tuple_size(p_tuple)

    {diffs_rev, sum} =
      Enum.reduce(0..(vocab - 1), {[], 0.0}, fn v, {acc, s} ->
        d = max(0.0, elem(p_tuple, v) - elem(q_tuple, v))
        {[d | acc], s + d}
      end)

    if sum > eps do
      diffs_rev |> Enum.reverse() |> Enum.map(&(&1 / sum)) |> List.to_tuple()
    else
      p_tuple
    end
  end

  defp sample_categorical(prob_tuple, u) do
    vocab = tuple_size(prob_tuple)
    sample_categorical_loop(prob_tuple, 0, vocab, 0.0, u, 0)
  end

  defp sample_categorical_loop(_prob_tuple, idx, vocab, _cum, _u, last_pos) when idx >= vocab do
    last_pos
  end

  defp sample_categorical_loop(prob_tuple, idx, vocab, cum, u, last_pos) do
    p = elem(prob_tuple, idx)
    next_cum = cum + p
    next_last_pos = if p > 0.0, do: idx, else: last_pos

    if next_cum > u and p > 0.0 do
      idx
    else
      sample_categorical_loop(prob_tuple, idx + 1, vocab, next_cum, u, next_last_pos)
    end
  end

  ## RNG handling

  defp init_rng!(%Nx.Tensor{shape: {2}, type: {:u, 32}} = key, tree_size) do
    # Use :f32 so Nx.Random.uniform works uniformly across CPU and GPU backends.
    {uniforms_t, next_key} = Nx.Random.uniform(key, shape: {tree_size}, type: :f32)
    {:nx_key, Nx.to_flat_list(uniforms_t), next_key}
  end

  defp init_rng!(%Nx.Tensor{shape: {_}, type: {kind, _}} = tensor, _tree_size)
       when kind in [:f, :bf] do
    uniforms = Nx.to_flat_list(tensor)
    validate_uniform_list!(uniforms)
    {:uniforms, uniforms}
  end

  defp init_rng!(%Nx.Tensor{} = tensor, _tree_size) do
    raise ArgumentError,
          "Speculative.verify_stochastic/5 tensor rng must be a 1D float tensor of uniforms or an Nx.Random.key ({2} :u32), got shape #{inspect(tensor.shape)} type #{inspect(tensor.type)}"
  end

  defp init_rng!(uniforms, _tree_size) when is_list(uniforms) do
    validate_uniform_list!(uniforms)
    {:uniforms, uniforms}
  end

  defp init_rng!(seed, _tree_size) when is_integer(seed) do
    {:rand, :rand.seed_s(:exsss, seed)}
  end

  defp init_rng!(rand_state, _tree_size) when is_tuple(rand_state) do
    {:rand, rand_state}
  end

  defp init_rng!(other, _tree_size) do
    raise ArgumentError,
          "Speculative.verify_stochastic/5 unsupported rng_state_or_uniforms: #{inspect(other)}"
  end

  defp draw_uniform!({:uniforms, [u | rest]}), do: {u * 1.0, {:uniforms, rest}}

  defp draw_uniform!({:uniforms, []}) do
    raise ArgumentError,
          "Speculative.verify_stochastic/5 exhausted provided uniforms before finishing tree verification"
  end

  defp draw_uniform!({:nx_key, [u | rest], next_key}), do: {u * 1.0, {:nx_key, rest, next_key}}

  defp draw_uniform!({:nx_key, [], next_key}) do
    {u_t, next_key2} = Nx.Random.uniform(next_key, type: :f32)
    {Nx.to_number(u_t) * 1.0, {:nx_key, [], next_key2}}
  end

  defp draw_uniform!({:rand, state}) do
    {u, next_state} = :rand.uniform_s(state)
    {u, {:rand, next_state}}
  end

  defp finalize_rng({:uniforms, rest}), do: rest
  defp finalize_rng({:nx_key, _rest, next_key}), do: next_key
  defp finalize_rng({:rand, state}), do: state

  defp validate_uniform_list!(uniforms) do
    Enum.each(uniforms, fn u ->
      unless is_number(u) and u >= 0.0 and u < 1.0 do
        raise ArgumentError,
              "Speculative.verify_stochastic/5 uniforms must be numbers in [0.0, 1.0), got #{inspect(u)}"
      end
    end)
  end

  ## Input normalization

  defp normalize_target_tokens!(%Nx.Tensor{shape: {m}, type: {kind, _}} = tensor, expected_m)
       when kind in [:s, :u] do
    if m != expected_m do
      raise ArgumentError,
            "Speculative.verify_greedy/2 expected #{expected_m} target_next_tokens, got tensor shape #{inspect(tensor.shape)}"
    end

    tokens = Nx.to_flat_list(tensor)
    validate_non_neg_ints!(tokens, "Speculative.verify_greedy/2")
    tokens
  end

  defp normalize_target_tokens!(%Nx.Tensor{} = tensor, _expected_m) do
    raise ArgumentError,
          "Speculative.verify_greedy/2 tensor target_next_tokens must be a 1D integer tensor, got shape #{inspect(tensor.shape)} type #{inspect(tensor.type)}"
  end

  defp normalize_target_tokens!(tokens, expected_m) when is_list(tokens) do
    if length(tokens) != expected_m do
      raise ArgumentError,
            "Speculative.verify_greedy/2 expected #{expected_m} target_next_tokens, got #{length(tokens)}"
    end

    validate_non_neg_ints!(tokens, "Speculative.verify_greedy/2")
    tokens
  end

  defp normalize_target_tokens!(other, _expected_m) do
    raise ArgumentError,
          "Speculative.verify_greedy/2 requires a list or 1D integer tensor, got #{inspect(other)}"
  end

  defp validate_non_neg_ints!(list, caller) do
    Enum.each(list, fn tok ->
      unless is_integer(tok) and tok >= 0 do
        raise ArgumentError,
              "#{caller} requires non-negative integer tokens, got #{inspect(tok)}"
      end
    end)
  end

  defp normalize_prob_matrix!(
         %Nx.Tensor{shape: {m, v}, type: {kind, _}} = tensor,
         exp_m,
         role,
         eps
       )
       when kind in [:f, :bf] do
    if m != exp_m or v < 1 do
      raise ArgumentError,
            "Speculative.verify_stochastic/5 #{role}_probs shape must be {#{exp_m}, V} with V >= 1, got #{inspect(tensor.shape)}"
    end

    rows =
      tensor
      |> Nx.to_list()
      |> Enum.with_index()
      |> Enum.map(fn {row, idx} -> normalize_prob_row!(row, v, role, idx, eps) end)

    {rows, v}
  end

  defp normalize_prob_matrix!(%Nx.Tensor{} = tensor, exp_m, role, _eps) do
    raise ArgumentError,
          "Speculative.verify_stochastic/5 #{role}_probs tensor must be a 2D float tensor of shape {#{exp_m}, V}, got shape #{inspect(tensor.shape)} type #{inspect(tensor.type)}"
  end

  defp normalize_prob_matrix!(rows, exp_m, role, eps) when is_list(rows) do
    if length(rows) != exp_m do
      raise ArgumentError,
            "Speculative.verify_stochastic/5 expected #{exp_m} rows in #{role}_probs, got #{length(rows)}"
    end

    first_row = hd(rows)

    unless is_list(first_row) and first_row != [] do
      raise ArgumentError,
            "Speculative.verify_stochastic/5 #{role}_probs rows must be non-empty lists"
    end

    v = length(first_row)

    norm_rows =
      rows
      |> Enum.with_index()
      |> Enum.map(fn {row, idx} -> normalize_prob_row!(row, v, role, idx, eps) end)

    {norm_rows, v}
  end

  defp normalize_prob_matrix!(other, _exp_m, role, _eps) do
    raise ArgumentError,
          "Speculative.verify_stochastic/5 invalid #{role}_probs: #{inspect(other)}"
  end

  defp normalize_prob_row!(row, expected_v, role, row_idx, eps) when is_list(row) do
    if length(row) != expected_v do
      raise ArgumentError,
            "Speculative.verify_stochastic/5 #{role}_probs row #{row_idx} expected length #{expected_v}, got #{length(row)}"
    end

    {vals_rev, sum} =
      Enum.reduce(row, {[], 0.0}, fn val, {acc, s} ->
        unless is_number(val) and val >= 0.0 do
          raise ArgumentError,
                "Speculative.verify_stochastic/5 #{role}_probs[#{row_idx}] entries must be finite non-negative numbers, got #{inspect(val)}"
        end

        f = val * 1.0
        {[f | acc], s + f}
      end)

    cond do
      sum > eps ->
        vals_rev |> Enum.reverse() |> Enum.map(&(&1 / sum)) |> List.to_tuple()

      role == :draft ->
        # Leaf nodes have no children and may carry zeroed placeholder draft rows.
        List.duplicate(0.0, expected_v) |> List.to_tuple()

      true ->
        raise ArgumentError,
              "Speculative.verify_stochastic/5 target_probs row #{row_idx} must have positive probability mass"
    end
  end

  defp normalize_prob_row!(row, _expected_v, role, row_idx, _eps) do
    raise ArgumentError,
          "Speculative.verify_stochastic/5 #{role}_probs row #{row_idx} must be a list, got #{inspect(row)}"
  end

  defp validate_tree_vocab!(%VerifyTree{tokens: tokens}, vocab) do
    # Draft tokens (indices 1..M-1) index directly into the probability rows.
    tokens
    |> tl()
    |> Enum.with_index(1)
    |> Enum.each(fn {tok, idx} ->
      if tok >= vocab do
        raise ArgumentError,
              "Speculative.verify_stochastic/5 draft token #{tok} at node #{idx} is out of range for vocab size #{vocab}"
      end
    end)
  end
end

defmodule DarkFlameMaster.Speculative.VerifyBudget do
  @moduledoc """
  Adaptive speculative draft-length controller driven by runtime acceptance and
  latency measurements.

  Tracks an exponentially weighted geometric estimate of the per-token acceptance
  rate `alpha` alongside measured baseline single-token decode latency
  `t_decode_ms`, per-draft overhead `t_draft_ms`, and measured batch verification
  latencies `verify_costs_ms` (`m => latency_ms`).

  `recommend_draft_len/1` selects `k in 0..max_draft_len` maximizing:

      expected_tokens(alpha, k) / (verify_cost_ms(budget, k + 1) + k * t_draft_ms)

  and returns `0` (disabling speculation) whenever the best expected throughput
  gain over baseline `1.0 / t_decode_ms` is `<= min_gain` (default `1.0`),
  bounding worst-case slowdown when draft acceptance is low or verify cost rises.
  """

  alias DarkFlameMaster.Speculative.VerifyTree

  @default_alpha 0.5
  @default_ema_weight 0.2
  @default_t_decode_ms 1.0
  @default_t_draft_ms 0.0
  @default_max_draft_len 15
  @default_min_gain 1.0
  @gain_eps 1.0e-12

  @enforce_keys [
    :alpha,
    :ema_weight,
    :t_decode_ms,
    :t_draft_ms,
    :verify_costs_ms,
    :max_draft_len,
    :min_gain,
    :ema_successes,
    :ema_trials,
    :observations
  ]
  defstruct [
    :alpha,
    :ema_weight,
    :t_decode_ms,
    :t_draft_ms,
    :verify_costs_ms,
    :max_draft_len,
    :min_gain,
    :ema_successes,
    :ema_trials,
    :observations
  ]

  @type t :: %__MODULE__{
          alpha: float(),
          ema_weight: float(),
          t_decode_ms: float(),
          t_draft_ms: float(),
          verify_costs_ms: %{optional(pos_integer()) => float()},
          max_draft_len: non_neg_integer(),
          min_gain: float(),
          ema_successes: float(),
          ema_trials: float(),
          observations: non_neg_integer()
        }

  @doc """
  Creates a new `%VerifyBudget{}` cost controller.

  ## Options

    * `:alpha` - initial per-token acceptance rate in `[0.0, 1.0]` (default `0.5`)
    * `:ema_weight` - EMA smoothing weight in `(0.0, 1.0]` applied to new observations
      (default `0.2`)
    * `:t_decode_ms` - baseline single-token (`M = 1`) decode latency in ms (`> 0.0`,
      default `1.0`)
    * `:t_draft_ms` - per-draft-token latency in ms (`>= 0.0`, default `0.0`)
    * `:verify_costs_ms` - map `%{m => latency_ms}` of measured batch verify
      latencies (`m in 1..32`, `latency_ms > 0.0`, default `%{}`)
    * `:max_draft_len` - maximum draft length `k` considered (`0..31`, default `15`)
    * `:min_gain` - minimum throughput multiplier required to enable speculation
      (`>= 1.0`, default `1.0`)
  """
  @spec new(keyword()) :: t()
  def new(opts \\ []) when is_list(opts) do
    opts =
      Keyword.validate!(opts,
        alpha: @default_alpha,
        ema_weight: @default_ema_weight,
        t_decode_ms: @default_t_decode_ms,
        t_draft_ms: @default_t_draft_ms,
        verify_costs_ms: %{},
        max_draft_len: @default_max_draft_len,
        min_gain: @default_min_gain
      )

    alpha = validate_unit_float!(opts[:alpha], "VerifyBudget.new/1 :alpha")
    ema_weight = validate_ema_weight!(opts[:ema_weight])
    t_decode_ms = validate_pos_float!(opts[:t_decode_ms], "VerifyBudget.new/1 :t_decode_ms")
    t_draft_ms = validate_non_neg_float!(opts[:t_draft_ms], "VerifyBudget.new/1 :t_draft_ms")

    max_draft_len =
      validate_int_range!(
        opts[:max_draft_len],
        0,
        VerifyTree.max_nodes() - 1,
        "VerifyBudget.new/1 :max_draft_len"
      )

    min_gain = validate_min_gain!(opts[:min_gain])
    raw_costs = validate_verify_costs!(opts[:verify_costs_ms])

    t_decode_synced = Map.get(raw_costs, 1, t_decode_ms)
    costs = Map.put(raw_costs, 1, t_decode_synced)

    %__MODULE__{
      alpha: alpha,
      ema_weight: ema_weight,
      t_decode_ms: t_decode_synced,
      t_draft_ms: t_draft_ms,
      verify_costs_ms: costs,
      max_draft_len: max_draft_len,
      min_gain: min_gain,
      ema_successes: alpha,
      ema_trials: 1.0,
      observations: 0
    }
  end

  @doc """
  Computes the expected number of tokens emitted per verification cycle for
  acceptance rate `alpha` and draft length `k` (`m = k + 1` nodes):

      expected_tokens(alpha, k) = sum_{j=0..k} alpha^j
  """
  @spec expected_tokens(number(), non_neg_integer()) :: float()
  def expected_tokens(alpha, k) when is_number(alpha) and is_integer(k) and k >= 0 do
    a = validate_unit_float!(alpha, "VerifyBudget.expected_tokens/2 alpha")

    cond do
      k == 0 -> 1.0
      a <= 0.0 -> 1.0
      abs(1.0 - a) < 1.0e-9 -> (k + 1) * 1.0
      true -> (1.0 - :math.pow(a, k + 1)) / (1.0 - a)
    end
  end

  def expected_tokens(alpha, k) do
    raise ArgumentError,
          "VerifyBudget.expected_tokens/2 requires alpha in [0.0, 1.0] and k >= 0, got #{inspect(alpha)} and #{inspect(k)}"
  end

  @doc """
  Updates the EMA acceptance rate from one verification observation (`accepted_drafts`
  out of `draft_len` proposed drafts).

  Uses the unbiased truncated-geometric trial count `min(draft_len, accepted_drafts + 1)`
  so stopping early on the first mismatch does not bias `alpha` downward at larger
  draft lengths. Calls with `draft_len == 0` leave `alpha` unchanged.
  """
  @spec record_acceptance(t(), non_neg_integer(), non_neg_integer()) :: t()
  def record_acceptance(%__MODULE__{} = budget, accepted_drafts, draft_len)
      when is_integer(accepted_drafts) and is_integer(draft_len) and draft_len >= 0 and
             accepted_drafts >= 0 and accepted_drafts <= draft_len do
    if draft_len == 0 do
      budget
    else
      trials = min(draft_len, accepted_drafts + 1) * 1.0
      successes = accepted_drafts * 1.0
      w = budget.ema_weight
      keep = 1.0 - w

      next_successes = keep * budget.ema_successes + w * successes
      next_trials = keep * budget.ema_trials + w * trials
      next_alpha = clamp_unit(next_successes / next_trials)

      %{
        budget
        | alpha: next_alpha,
          ema_successes: next_successes,
          ema_trials: next_trials,
          observations: budget.observations + 1
      }
    end
  end

  def record_acceptance(%__MODULE__{}, accepted_drafts, draft_len) do
    raise ArgumentError,
          "VerifyBudget.record_acceptance/3 requires 0 <= accepted_drafts <= draft_len, got #{inspect(accepted_drafts)} and #{inspect(draft_len)}"
  end

  @doc """
  Records a measured verification latency `verify_ms` for batch size `m` (`1..32`),
  updating `verify_costs_ms[m]` via EMA (and syncing `t_decode_ms` when `m == 1`).

  Optional `:draft_ms` updates `t_draft_ms` (per-draft-token latency) via EMA.
  """
  @spec record_timing(t(), pos_integer(), number(), keyword()) :: t()
  def record_timing(%__MODULE__{} = budget, m, verify_ms, opts \\ []) when is_list(opts) do
    opts = Keyword.validate!(opts, draft_ms: nil)
    max_m = VerifyTree.max_nodes()

    unless is_integer(m) and m >= 1 and m <= max_m do
      raise ArgumentError,
            "VerifyBudget.record_timing/4 requires m in 1..#{max_m}, got #{inspect(m)}"
    end

    v_ms = validate_pos_float!(verify_ms, "VerifyBudget.record_timing/4 verify_ms")
    w = budget.ema_weight

    updated_v =
      case Map.fetch(budget.verify_costs_ms, m) do
        {:ok, prev} -> (1.0 - w) * prev + w * v_ms
        :error -> v_ms
      end

    costs = Map.put(budget.verify_costs_ms, m, updated_v)
    t_decode = if m == 1, do: updated_v, else: budget.t_decode_ms

    t_draft =
      case opts[:draft_ms] do
        nil ->
          budget.t_draft_ms

        raw_d ->
          d_ms = validate_non_neg_float!(raw_d, "VerifyBudget.record_timing/4 :draft_ms")

          if budget.t_draft_ms == 0.0 do
            d_ms
          else
            (1.0 - w) * budget.t_draft_ms + w * d_ms
          end
      end

    %{budget | verify_costs_ms: costs, t_decode_ms: t_decode, t_draft_ms: t_draft}
  end

  @doc """
  Estimates verification latency in ms for batch size `m` (`1..32`) from measured
  costs using exact lookup, piecewise linear interpolation between nearest measured
  points, or non-negative linear extrapolation above the largest measured point.
  """
  @spec t_verify_ms(t(), pos_integer()) :: float()
  def t_verify_ms(%__MODULE__{} = budget, m) when is_integer(m) and m >= 1 do
    case Map.fetch(budget.verify_costs_ms, m) do
      {:ok, cost} ->
        cost

      :error ->
        points =
          budget.verify_costs_ms
          |> Map.put_new(1, budget.t_decode_ms)
          |> Enum.sort_by(&elem(&1, 0))

        interpolate_cost(points, m)
    end
  end

  def t_verify_ms(%__MODULE__{}, m) do
    raise ArgumentError, "VerifyBudget.t_verify_ms/2 requires m >= 1, got #{inspect(m)}"
  end

  @doc """
  Alias for `t_verify_ms/2`.
  """
  @spec verify_cost_ms(t(), pos_integer()) :: float()
  def verify_cost_ms(%__MODULE__{} = budget, m), do: t_verify_ms(budget, m)

  @doc """
  Computes expected throughput multiplier for draft length `k` relative to baseline
  single-token decoding (`1.0 / t_decode_ms`).
  """
  @spec expected_speedup(t(), non_neg_integer()) :: float()
  def expected_speedup(%__MODULE__{} = budget, 0) do
    _ = budget
    1.0
  end

  def expected_speedup(%__MODULE__{} = budget, k) when is_integer(k) and k >= 1 do
    exp_toks = expected_tokens(budget.alpha, k)
    cycle_ms = verify_cost_ms(budget, k + 1) + k * budget.t_draft_ms
    exp_toks * budget.t_decode_ms / cycle_ms
  end

  def expected_speedup(%__MODULE__{}, k) do
    raise ArgumentError,
          "VerifyBudget.expected_speedup/2 requires non-negative integer k, got #{inspect(k)}"
  end

  @doc """
  Recommends the draft length `k in 0..budget.max_draft_len` maximizing expected
  tokens per millisecond `expected_tokens(alpha, k) / (t_verify(k + 1) + k * t_draft)`.

  Returns `0` to disable speculation whenever no `k >= 1` achieves a throughput
  gain strictly above `budget.min_gain` (default `1.0`).
  """
  @spec recommend_draft_len(t()) :: non_neg_integer()
  def recommend_draft_len(%__MODULE__{max_draft_len: 0}), do: 0

  def recommend_draft_len(%__MODULE__{} = budget) do
    {best_k, best_gain} =
      Enum.reduce(1..budget.max_draft_len, {0, budget.min_gain}, fn k, {acc_k, acc_gain} ->
        gain = expected_speedup(budget, k)

        if gain > acc_gain + @gain_eps do
          {k, gain}
        else
          {acc_k, acc_gain}
        end
      end)

    if best_gain > budget.min_gain + @gain_eps, do: best_k, else: 0
  end

  defp interpolate_cost([{_m0, t0}], _m), do: t0

  defp interpolate_cost(points, m) do
    lower = Enum.filter(points, fn {pm, _t} -> pm < m end)
    upper = Enum.filter(points, fn {pm, _t} -> pm > m end)

    case {List.last(lower), List.first(upper)} do
      {{m_lo, t_lo}, {m_hi, t_hi}} ->
        frac = (m - m_lo) / (m_hi - m_lo)
        max(t_lo + frac * (t_hi - t_lo), @gain_eps)

      {{m_hi, t_hi}, nil} ->
        {m_prev, t_prev} = Enum.at(lower, -2)
        slope = max(0.0, (t_hi - t_prev) / (m_hi - m_prev))
        max(t_hi + slope * (m - m_hi), @gain_eps)

      {nil, {_m_hi, t_hi}} ->
        t_hi
    end
  end

  defp clamp_unit(v), do: v |> max(0.0) |> min(1.0)

  defp validate_unit_float!(val, label) do
    unless is_number(val) and val >= 0.0 and val <= 1.0 do
      raise ArgumentError, "#{label} must be a number in [0.0, 1.0], got #{inspect(val)}"
    end

    val * 1.0
  end

  defp validate_ema_weight!(val) do
    unless is_number(val) and val > 0.0 and val <= 1.0 do
      raise ArgumentError,
            "VerifyBudget.new/1 :ema_weight must be a number in (0.0, 1.0], got #{inspect(val)}"
    end

    val * 1.0
  end

  defp validate_pos_float!(val, label) do
    unless is_number(val) and val > 0.0 do
      raise ArgumentError, "#{label} must be a positive number, got #{inspect(val)}"
    end

    val * 1.0
  end

  defp validate_non_neg_float!(val, label) do
    unless is_number(val) and val >= 0.0 do
      raise ArgumentError, "#{label} must be a non-negative number, got #{inspect(val)}"
    end

    val * 1.0
  end

  defp validate_min_gain!(val) do
    unless is_number(val) and val >= 1.0 do
      raise ArgumentError,
            "VerifyBudget.new/1 :min_gain must be a number >= 1.0, got #{inspect(val)}"
    end

    val * 1.0
  end

  defp validate_int_range!(val, lo, hi, label) do
    unless is_integer(val) and val >= lo and val <= hi do
      raise ArgumentError, "#{label} must be an integer in #{lo}..#{hi}, got #{inspect(val)}"
    end

    val
  end

  defp validate_verify_costs!(costs) when is_map(costs) do
    max_m = VerifyTree.max_nodes()

    Map.new(costs, fn {m, ms} ->
      unless is_integer(m) and m >= 1 and m <= max_m do
        raise ArgumentError,
              "VerifyBudget.new/1 :verify_costs_ms keys must be integers in 1..#{max_m}, got #{inspect(m)}"
      end

      {m, validate_pos_float!(ms, "VerifyBudget.new/1 :verify_costs_ms[#{m}]")}
    end)
  end

  defp validate_verify_costs!(other) do
    raise ArgumentError,
          "VerifyBudget.new/1 :verify_costs_ms must be a map, got #{inspect(other)}"
  end
end
